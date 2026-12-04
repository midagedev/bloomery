// Four-stream gated hyper-connections (`qwen4exp`, runtime::hc_gated):
//
//   hc_gated_norm     per-stream RMSNorm with optional fused combine/init
//   hc_gated_lo       bottleneck SiLU(down / S) + optional inject 2*sigmoid(inj / S)
//   hc_gated_mix      stream mix mean_s(xn[s] * sigmoid(g[s]))
//   hc_gated_combine  standalone res[s] = fma(wgt[s], y, res[s])
//
// The down, inject and up projections reuse the backend's shared quantized /
// F32 matvec and GEMM pipelines, so every weight format (Q4_K, Q5_K, Q6_K,
// Q8_0, MLX_A4, MLX_A8, F32) works without duplicating dequantization logic.
//
// This file comes after fault.metal (raise) and norm.metal (rms_scale,
// rms_usable).

#pragma METAL fp contract(off)

#define HC_NORM_THREADS 256u
#define HC_NORM_SG (HC_NORM_THREADS / 32u)

struct HcNormArgs {
    uint hidden;
    uint streams;
    uint m;
    uint mode;   // 0 = Plain, 1 = Init (broadcast y), 2 = Combine (res += wgt * y)
    uint layer;
    float eps;
};

static_assert(sizeof(HcNormArgs) == 24, "HcNormArgs is 6 words");

// One threadgroup per (token t, stream s): grid = (streams * m, 1, 1), block = 256.
kernel void hc_gated_norm(device float *res [[buffer(0)]],
                          device const float *y [[buffer(1)]],
                          device const float *wgt [[buffer(2)]],
                          device const float *gamma [[buffer(3)]],
                          device float *xn [[buffer(4)]],
                          constant HcNormArgs &args [[buffer(5)]],
                          device atomic_uint *faults [[buffer(6)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_sums[HC_NORM_SG];
    threadgroup float tg_scale[1];

    const uint hidden = args.hidden;
    const uint streams = args.streams;
    const uint t = tg / streams;
    const uint s = tg % streams;
    if (t >= args.m) {
        return;
    }

    const ulong base = ((ulong)t * (ulong)streams + (ulong)s) * (ulong)hidden;
    const ulong y_base = (ulong)t * (ulong)hidden;
    const ulong g_base = (ulong)s * (ulong)hidden;
    const float w = (args.mode == 2u) ? wgt[(ulong)t * (ulong)streams + (ulong)s] : 0.0f;

    float sum_sq = 0.0f;
    for (uint d = tid; d < hidden; d += HC_NORM_THREADS) {
        float v;
        if (args.mode == 1u) {
            v = y[y_base + d];
            res[base + d] = v;
        } else if (args.mode == 2u) {
            v = fma(w, y[y_base + d], res[base + d]);
            res[base + d] = v;
        } else {
            v = res[base + d];
        }
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) {
        tg_sums[sg] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < HC_NORM_SG; ++i) {
            total += tg_sums[i];
        }
        const float sc = rms_scale(total, hidden, args.eps);
        tg_scale[0] = rms_usable(total, sc) ? sc : NAN;
        if (!rms_usable(total, sc)) {
            raise(faults, args.layer, BLOOMERY_FAULT_SITE_NORM_QUANT);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sc = tg_scale[0];
    for (uint d = tid; d < hidden; d += HC_NORM_THREADS) {
        const float v = res[base + d];
        xn[base + d] = (v * sc) * gamma[g_base + d];
    }
}

struct HcLoArgs {
    uint rank;
    uint streams;
    uint m;
    uint down_stride;
    uint inj_stride;
    uint has_inject;
    uint layer;
};

static_assert(sizeof(HcLoArgs) == 28, "HcLoArgs is 7 words");

// One thread per (t, elem): elem in 0..(rank + has_inject * streams).
kernel void hc_gated_lo(device const float *down_raw [[buffer(0)]],
                        device const float *inj_raw [[buffer(1)]],
                        device float *lo [[buffer(2)]],
                        device float *wgt [[buffer(3)]],
                        constant HcLoArgs &args [[buffer(4)]],
                        device atomic_uint *faults [[buffer(5)]],
                        uint gid [[thread_position_in_grid]])
{
    const uint per_tok = args.rank + (args.has_inject != 0u ? args.streams : 0u);
    const uint total = args.m * per_tok;
    if (gid >= total) {
        return;
    }
    const uint t = gid / per_tok;
    const uint idx = gid % per_tok;
    const float inv_s = 1.0f / float(args.streams);
    if (idx < args.rank) {
        const float v = down_raw[(ulong)t * (ulong)args.down_stride + (ulong)idx] * inv_s;
        const float out = v / (1.0f + exp(-v));
        if (!isfinite(out)) {
            raise(faults, args.layer, BLOOMERY_FAULT_SITE_NORM_QUANT);
        }
        lo[(ulong)t * (ulong)args.rank + (ulong)idx] = out;
    } else {
        const uint s = idx - args.rank;
        const float v = inj_raw[(ulong)t * (ulong)args.inj_stride + (ulong)s] * inv_s;
        const float out = 2.0f / (1.0f + exp(-v));
        if (!isfinite(out)) {
            raise(faults, args.layer, BLOOMERY_FAULT_SITE_NORM_QUANT);
        }
        wgt[(ulong)t * (ulong)args.streams + (ulong)s] = out;
    }
}

struct HcMixArgs {
    uint hidden;
    uint streams;
    uint m;
    uint layer;
};

static_assert(sizeof(HcMixArgs) == 16, "HcMixArgs is 4 words");

// One thread per (t, d): mixed[t, d] = mean_s(xn[t, s, d] * sigmoid(g[t, s, d])).
kernel void hc_gated_mix(device const float *xn [[buffer(0)]],
                         device const float *g [[buffer(1)]],
                         device float *mixed [[buffer(2)]],
                         constant HcMixArgs &args [[buffer(3)]],
                         device atomic_uint *faults [[buffer(4)]],
                         uint gid [[thread_position_in_grid]])
{
    const uint total = args.m * args.hidden;
    if (gid >= total) {
        return;
    }
    const uint t = gid / args.hidden;
    const uint d = gid % args.hidden;
    const ulong row_base = (ulong)t * (ulong)args.streams * (ulong)args.hidden + (ulong)d;
    float acc = 0.0f;
    for (uint s = 0u; s < args.streams; ++s) {
        const ulong off = row_base + (ulong)s * (ulong)args.hidden;
        const float gv = g[off];
        const float sig = 1.0f / (1.0f + exp(-gv));
        acc += xn[off] * sig;
    }
    const float out = acc / float(args.streams);
    if (!isfinite(out)) {
        raise(faults, args.layer, BLOOMERY_FAULT_SITE_NORM_QUANT);
    }
    mixed[(ulong)t * (ulong)args.hidden + (ulong)d] = out;
}

// Standalone combine: res[t, s, d] = fma(wgt[t, s], y[t, d], res[t, s, d]).
kernel void hc_gated_combine(device float *res [[buffer(0)]],
                             device const float *y [[buffer(1)]],
                             device const float *wgt [[buffer(2)]],
                             constant HcMixArgs &args [[buffer(3)]],
                             device atomic_uint *faults [[buffer(4)]],
                             uint gid [[thread_position_in_grid]])
{
    const uint wide = args.streams * args.hidden;
    const uint total = args.m * wide;
    if (gid >= total) {
        return;
    }
    const uint t = gid / wide;
    const uint rem = gid % wide;
    const uint s = rem / args.hidden;
    const uint d = rem % args.hidden;
    const float w = wgt[(ulong)t * (ulong)args.streams + (ulong)s];
    const float yv = y[(ulong)t * (ulong)args.hidden + (ulong)d];
    const float out = fma(w, yv, res[gid]);
    if (!isfinite(out)) {
        raise(faults, args.layer, BLOOMERY_FAULT_SITE_NORM_QUANT);
    }
    res[gid] = out;
}

kernel void hc_gated_zero(device float* dst [[buffer(0)]],
                          constant uint& len [[buffer(1)]],
                          uint gid [[thread_position_in_grid]])
{
    if (gid < len) {
        dst[gid] = 0.0f;
    }
}
