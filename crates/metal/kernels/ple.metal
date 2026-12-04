// Per-layer n-gram embedding (PLE) kernels (`qwen4exp`, gpu::ple):
//
//   ple_gate  per (token, stream): RMSNorm(key) . RMSNorm(x) -> gate -> gv, ngv
//   ple_conv  causal depthwise 4-tap dilation-3 conv + SiLU + stream add + ring update
//
// Layouts (token-major):
//   key, x, out, gv, ngv: [m][streams][hidden] (channel c = s * hidden + d)
//   value:                [m][hidden]
//   key_gain, q_gain, conv_gain: [streams][hidden]
//   conv_w:               [streams * hidden][TAPS]  (tap k of channel c at c * TAPS + k)
//   ring:                 [RING_ROWS][streams * hidden]
//
// This file comes after fault.metal (raise) and norm.metal (rms_scale, rms_usable).

#pragma METAL fp contract(off)

#define PLE_GATE_THREADS 256u
#define PLE_GATE_SG (PLE_GATE_THREADS / 32u)
#define PLE_TAPS 4u
#define PLE_DILATION 3u
#define PLE_HIST ((PLE_TAPS - 1u) * PLE_DILATION)
#define PLE_RING_ROWS 17u
#define PLE_CLAMP_MIN 1e-6f

struct PleGateArgs {
    uint hidden;
    uint streams;
    uint m;
    uint layer;
    float eps;
    float inv_sqrt_hidden;
};

static_assert(sizeof(PleGateArgs) == 24, "PleGateArgs is 6 words");

// One threadgroup per (token t, stream s): grid = (m * streams, 1, 1), block = 256.
kernel void ple_gate(device const float *key [[buffer(0)]],
                     device const float *value [[buffer(1)]],
                     device const float *x [[buffer(2)]],
                     device const float *key_gain [[buffer(3)]],
                     device const float *q_gain [[buffer(4)]],
                     device const float *conv_gain [[buffer(5)]],
                     device float *gv [[buffer(6)]],
                     device float *ngv [[buffer(7)]],
                     constant PleGateArgs &args [[buffer(8)]],
                     device atomic_uint *faults [[buffer(9)]],
                     uint tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_k[PLE_GATE_SG];
    threadgroup float tg_q[PLE_GATE_SG];
    threadgroup float tg_dot[PLE_GATE_SG];
    threadgroup float tg_gv[PLE_GATE_SG];
    threadgroup float tg_scalar[4]; // [0]=k_scale, [1]=q_scale, [2]=gate, [3]=gv_scale

    const uint hidden = args.hidden;
    const uint streams = args.streams;
    const uint t = tg / streams;
    const uint s = tg % streams;
    if (t >= args.m) {
        return;
    }

    const ulong row_base = ((ulong)t * (ulong)streams + (ulong)s) * (ulong)hidden;
    const ulong val_base = (ulong)t * (ulong)hidden;
    const ulong gain_base = (ulong)s * (ulong)hidden;

    float k_sq = 0.0f;
    float q_sq = 0.0f;
    for (uint d = tid; d < hidden; d += PLE_GATE_THREADS) {
        const float kv = key[row_base + d];
        const float qv = x[row_base + d];
        k_sq += kv * kv;
        q_sq += qv * qv;
    }
    k_sq = simd_sum(k_sq);
    q_sq = simd_sum(q_sq);
    if (lane == 0u) {
        tg_k[sg] = k_sq;
        tg_q[sg] = q_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float ks = 0.0f;
        float qs = 0.0f;
        for (uint i = 0u; i < PLE_GATE_SG; ++i) {
            ks += tg_k[i];
            qs += tg_q[i];
        }
        const float k_sc = rms_scale(ks, hidden, args.eps);
        const float q_sc = rms_scale(qs, hidden, args.eps);
        const bool ok = rms_usable(ks, k_sc) && rms_usable(qs, q_sc);
        tg_scalar[0] = ok ? k_sc : NAN;
        tg_scalar[1] = ok ? q_sc : NAN;
        if (!ok) {
            raise(faults, args.layer, BLOOMERY_FAULT_SITE_NORM_QUANT);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float k_sc = tg_scalar[0];
    const float q_sc = tg_scalar[1];
    float dot = 0.0f;
    for (uint d = tid; d < hidden; d += PLE_GATE_THREADS) {
        const float kn = (key[row_base + d] * k_sc) * key_gain[gain_base + d];
        const float qn = (x[row_base + d] * q_sc) * q_gain[gain_base + d];
        dot += kn * qn;
    }
    dot = simd_sum(dot);
    if (lane == 0u) {
        tg_dot[sg] = dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total_dot = 0.0f;
        for (uint i = 0u; i < PLE_GATE_SG; ++i) {
            total_dot += tg_dot[i];
        }
        if (!isfinite(total_dot)) {
            raise(faults, args.layer, BLOOMERY_FAULT_SITE_NORM_QUANT);
            tg_scalar[2] = NAN;
        } else {
            const float sv = total_dot * args.inv_sqrt_hidden;
            const float abs_s = fabs(sv);
            const float mag = sqrt(abs_s > PLE_CLAMP_MIN ? abs_s : PLE_CLAMP_MIN);
            const float sgn = (sv > 0.0f) ? 1.0f : ((sv < 0.0f) ? -1.0f : 0.0f);
            const float m = sgn * mag;
            tg_scalar[2] = 1.0f / (1.0f + exp(-m));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g = tg_scalar[2];
    float gv_sq = 0.0f;
    for (uint d = tid; d < hidden; d += PLE_GATE_THREADS) {
        const float v = value[val_base + d] * g;
        gv[row_base + d] = v;
        gv_sq += v * v;
    }
    gv_sq = simd_sum(gv_sq);
    if (lane == 0u) {
        tg_gv[sg] = gv_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gs = 0.0f;
        for (uint i = 0u; i < PLE_GATE_SG; ++i) {
            gs += tg_gv[i];
        }
        const float gv_sc = rms_scale(gs, hidden, args.eps);
        tg_scalar[3] = rms_usable(gs, gv_sc) ? gv_sc : NAN;
        if (!rms_usable(gs, gv_sc)) {
            raise(faults, args.layer, BLOOMERY_FAULT_SITE_NORM_QUANT);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gv_sc = tg_scalar[3];
    for (uint d = tid; d < hidden; d += PLE_GATE_THREADS) {
        ngv[row_base + d] = (gv[row_base + d] * gv_sc) * conv_gain[gain_base + d];
    }
}

struct PleConvArgs {
    uint channels; // streams * hidden
    uint m;
    uint pos0;
    uint layer;
};

static_assert(sizeof(PleConvArgs) == 16, "PleConvArgs is 4 words");

// One thread per channel `c` (0..streams*hidden), iterating tokens 0..m in
// order so the ring read-before-write is conflict-free per channel.
// Grid = (ceil(channels / 128), 1, 1), block = 128.
kernel void ple_conv(device const float *x [[buffer(0)]],
                     device const float *gv [[buffer(1)]],
                     device const float *ngv [[buffer(2)]],
                     device const float *conv_w [[buffer(3)]],
                     device float *ring [[buffer(4)]],
                     device float *out [[buffer(5)]],
                     constant PleConvArgs &args [[buffer(6)]],
                     device atomic_uint *faults [[buffer(7)]],
                     uint c [[thread_position_in_grid]])
{
    const uint ch = args.channels;
    if (c >= ch) {
        return;
    }
    const float w0 = conv_w[(ulong)c * PLE_TAPS + 0u];
    const float w1 = conv_w[(ulong)c * PLE_TAPS + 1u];
    const float w2 = conv_w[(ulong)c * PLE_TAPS + 2u];
    const float w3 = conv_w[(ulong)c * PLE_TAPS + 3u];
    const float ws[PLE_TAPS] = {w0, w1, w2, w3};

    // Snapshot the ring slots this call might read (before writing the ring).
    // For any token t < m, tap k looks back d = (3 - k) * 3 <= 9 positions.
    // Whenever d > t, we read ring slot (pos0 + t - d) % PLE_RING_ROWS.
    // Because we compute all outputs before updating the ring slots of the
    // last min(m, PLE_RING_ROWS) tokens, reads never alias writes!
    for (uint t = 0u; t < args.m; ++t) {
        const uint p = args.pos0 + t;
        float sum = 0.0f;
        for (uint k = 0u; k < PLE_TAPS; ++k) {
            const uint back = (PLE_TAPS - 1u - k) * PLE_DILATION;
            float tap = 0.0f;
            if (back <= t) {
                tap = ngv[(ulong)(t - back) * (ulong)ch + (ulong)c];
            } else if (p >= back) {
                const uint slot = (p - back) % PLE_RING_ROWS;
                tap = ring[(ulong)slot * (ulong)ch + (ulong)c];
            }
            sum += tap * ws[k];
        }
        const float conv = sum / (1.0f + exp(-sum));
        const ulong idx = (ulong)t * (ulong)ch + (ulong)c;
        const float y = x[idx] + (gv[idx] + conv);
        if (!isfinite(y)) {
            raise(faults, args.layer, BLOOMERY_FAULT_SITE_NORM_QUANT);
        }
        out[idx] = y;
    }

    // Commit the last min(m, PLE_RING_ROWS) tokens' ngv into the ring.
    const uint keep = (args.m < PLE_RING_ROWS) ? args.m : PLE_RING_ROWS;
    const uint t_start = args.m - keep;
    for (uint t = t_start; t < args.m; ++t) {
        const uint slot = (args.pos0 + t) % PLE_RING_ROWS;
        ring[(ulong)slot * (ulong)ch + (ulong)c] = ngv[(ulong)t * (ulong)ch + (ulong)c];
    }
}
