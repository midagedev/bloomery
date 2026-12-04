// The block attention residual's normed mix of Inkling 2: the vector a
// sublayer reads is a softmax-weighted sum of the banked block inputs and
// the running stream, every state RMS-normed at a fixed 1e-6 and the output
// summing the normed states — two dispatches over up to
// BLOOMERY_INK2_MIX_VECS vectors and BLOOMERY_INK2_MIX_NQ query rows:
// res_mix_scores, a threadgroup a (vector, mix point) writing the vector's
// raw query dots and sum of squares, and res_mix_apply, a threadgroup a slab
// of columns of a mix point reading them, taking the softmax and writing the
// weighted sum. A decode token's one mix point is nine vectors on one core of
// the GPU in one threadgroup; the split puts a vector on a core.
//
// For a row t, the V = n_banks + 1 vectors are the bank rows bank_i[t] and
// the stream row cur[t]. Each vector v is scored, a query row q, by
// s = (rstd(v) · dot(v, q)) · scale — rstd the shared RMS scale
// 1/sqrt(mean(v²) + eps), scale the launch word 1/sqrt(hidden) the caller
// derives — and each query row's scores go through one softmax over the V
// vectors; the output row q is Σ_i p_i · (v_i · rstd_i), the normed value
// rounding on its own before the fused multiply-add, as the reference's
// materialized normed states do.
//
// Layout: bank i's row t is banks[i * stride + t * n ..][..n], the stream's
// and the outputs' row t is cur[t * n ..] and y[t * nq * n + q * n ..];
// stride >= m * n, so a threadgroup never reads another row.
//
// Numeric order: a vector's accumulators are each one SIMD group's lanes,
// every lane taking the values lane, lane + 32, ... in index order — a query
// row's dot has its own SIMD group, the sum of squares the one after the
// last query row — each accumulated in f32 (fma), the group summing its
// lanes (simd_sum, the norm's own order in norm.metal). The accumulators
// are independent chains, so a group a chain is the order one group a
// vector walked them in. The reference's threads walk the whole row and
// reduce eight warps in a fixed tree; this order is the named band term
// between the two. The softmax is exp(s - max) in f32, summed in vector
// order, each divided by the sum; every threadgroup of the apply takes it
// whole, so a column's weights are the same in every slab.
//
// Latency: a lane loads MIX_PREFETCH of its values (and their query values)
// before it adds the first, and an apply thread loads its column of every
// vector before the scores arrive, so a row's loads are in flight together
// instead of one after another; thread v takes vector v's RMS scale and
// thread q query row q's softmax. The loads moved, not the sums: every
// accumulation above keeps its order.
// The loops over those arrays unroll in full (FOR_UNROLL, quant.metal): an
// array indexed by a rolled loop's variable does not stay in registers.
//
// No silent failure: a vector whose sum of squares is not usable
// (rms_usable, norm.metal) raises the norm site and the query row's output
// is NaN, never a plausible mix. A score that is not finite over usable
// vectors makes the output NaN without a raise.
//
// This file comes after fault.metal (raise) and norm.metal (rms_scale,
// rms_usable).

#pragma METAL fp contract(off)

// The apply's threadgroup: a slab of this many columns of one mix point.
#define MIX_APPLY_THREADS BLOOMERY_INK2_MIX_APPLY_THREADS
// A lane's values loaded at once in the scores: the Mini's 72 a lane in two.
#define MIX_PREFETCH 36u
// The scores' row of one mix point: a query row's dot a vector, then the sums
// of squares, MIX_VECS values each.
#define MIX_SCORE_ROW ((BLOOMERY_INK2_MIX_NQ + 1u) * BLOOMERY_INK2_MIX_VECS)

// The launch's argument block, bound by value.
struct ResMixArgs {
    uint n;        // values a vector
    uint nq;       // query rows the launch scores, 1..BLOOMERY_INK2_MIX_NQ
    uint m;        // mix points (rows)
    uint n_banks;  // the banks; the stream is their last vector
    uint stride;   // floats between banks' rows
    uint layer;
    float eps;
    float scale;   // the softmax's score scale, 1/sqrt(n) the caller derives
};

static_assert(sizeof(ResMixArgs) == 32, "ResMixArgs is 32 bytes: the host packs eight words");

// One apply threadgroup's staging: the probabilities, a row a query, and the
// vectors' shared RMS scales.
struct ResMixShared {
    float prob[BLOOMERY_INK2_MIX_NQ][BLOOMERY_INK2_MIX_VECS];
    float rstd[BLOOMERY_INK2_MIX_VECS];
};

// Vector v of mix point t: bank v's row t, or the stream's row for the last.
inline device const float *res_mix_vector(device const float *banks,
                                          device const float *cur,
                                          constant ResMixArgs &args,
                                          uint v,
                                          uint t)
{
    return v < args.n_banks ? banks + v * args.stride + t * args.n : cur + t * args.n;
}

// A vector's dots against the query rows and its sum of squares, the raw
// scores: threadgroup x = the vector, y = the mix point, one SIMD group an
// accumulator (query row s < nq: the dot; s = nq: the sum of squares). The
// result lands at scores[t * MIX_SCORE_ROW + slot * MIX_VECS + v], slot the
// query row, or BLOOMERY_INK2_MIX_NQ for the squares.
[[max_total_threads_per_threadgroup(32u * (BLOOMERY_INK2_MIX_NQ + 1u))]]
kernel void res_mix_scores(device const float *banks [[buffer(0)]],
                           device const float *cur [[buffer(1)]],
                           device const float *queries [[buffer(2)]],
                           device float *scores [[buffer(3)]],
                           constant ResMixArgs &args [[buffer(4)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]])
{
    const uint v = group.x;
    const uint t = group.y;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    if (t >= args.m || v > args.n_banks || sg > args.nq) {
        return;
    }
    const uint n = args.n;
    const bool squares = sg == args.nq;
    device const float *src = res_mix_vector(banks, cur, args, v, t);
    device const float *query = queries + (squares ? 0u : sg) * n;
    float acc = 0.f;
    for (uint j0 = lane; j0 < n; j0 += 32u * MIX_PREFETCH) {
        float value[MIX_PREFETCH];
        float other[MIX_PREFETCH];
        FOR_UNROLL(uint u = 0u; u < MIX_PREFETCH; ++u) {
            const uint j = j0 + 32u * u;
            value[u] = 0.f;
            other[u] = 0.f;
            if (j < n) {
                value[u] = src[j];
                if (!squares) {
                    other[u] = query[j];
                }
            }
        }
        FOR_UNROLL(uint u = 0u; u < MIX_PREFETCH; ++u) {
            if (j0 + 32u * u < n) {
                acc = fma(value[u], squares ? value[u] : other[u], acc);
            }
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        scores[t * MIX_SCORE_ROW + (squares ? BLOOMERY_INK2_MIX_NQ : sg) * BLOOMERY_INK2_MIX_VECS + v] =
            acc;
    }
}

// The softmax of every query row over the scores and the weighted sum of the
// normed states for a slab of MIX_APPLY_THREADS columns: threadgroup x = the
// slab, y = the mix point, a thread a column.
[[max_total_threads_per_threadgroup(MIX_APPLY_THREADS)]]
kernel void res_mix_apply(device const float *banks [[buffer(0)]],
                          device const float *cur [[buffer(1)]],
                          device const float *scores [[buffer(2)]],
                          device float *y [[buffer(3)]],
                          constant ResMixArgs &args [[buffer(4)]],
                          device atomic_uint *faults [[buffer(5)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]])
{
    const uint t = group.y;
    if (t >= args.m) {
        return;
    }
    const uint n = args.n;
    const uint nq = args.nq;
    const uint vecs = args.n_banks + 1u;
    const uint j = group.x * MIX_APPLY_THREADS + tid;
    device const float *mine = scores + t * MIX_SCORE_ROW;
    threadgroup ResMixShared shared;
    // The column's states first, so their loads fly while the scores arrive.
    float state[BLOOMERY_INK2_MIX_VECS];
    FOR_UNROLL(uint v = 0u; v < BLOOMERY_INK2_MIX_VECS; ++v) {
        state[v] = 0.f;
        if (j < n && v < vecs) {
            state[v] = res_mix_vector(banks, cur, args, v, t)[j];
        }
    }
    for (uint e = tid; e < nq * vecs; e += MIX_APPLY_THREADS) {
        const uint q = e / vecs;
        const uint v = e - q * vecs;
        shared.prob[q][v] = mine[q * BLOOMERY_INK2_MIX_VECS + v];
    }
    // A vector's scale, NaN where its sum of squares is not usable: a
    // usable scale is finite, so a NaN names the vector to every thread.
    if (tid < vecs) {
        const uint v = tid;
        const float squares = mine[BLOOMERY_INK2_MIX_NQ * BLOOMERY_INK2_MIX_VECS + v];
        const float scale = rms_scale(squares, n, args.eps);
        shared.rstd[v] = rms_usable(squares, scale) ? scale : NAN;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool usable = true;
    for (uint v = 0u; v < vecs; ++v) {
        usable = usable && !isnan(shared.rstd[v]);
    }
    if (tid < nq) {
        const uint q = tid;
        float mx = -INFINITY;
        for (uint v = 0u; v < vecs; ++v) {
            // The dot rounds, then the rstd, then the scale (the
            // reference's mul_mat, then its soft_max's in-place scale);
            // this order is the gate.
            const float s = shared.rstd[v] * shared.prob[q][v] * args.scale;
            shared.prob[q][v] = s;
            mx = max(mx, s);
        }
        float total = 0.f;
        for (uint v = 0u; v < vecs; ++v) {
            const float e = exp(shared.prob[q][v] - mx);
            shared.prob[q][v] = e;
            total += e;
        }
        const float p = 1.f / total;
        for (uint v = 0u; v < vecs; ++v) {
            shared.prob[q][v] = usable ? shared.prob[q][v] * p : NAN;
        }
    }
    if (tid == 0u && group.x == 0u && !usable) {
        raise(faults, uint(args.layer), BLOOMERY_FAULT_SITE_NORM_QUANT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The weighted sum of the normed states, a query row an output row.
    if (j < n) {
        for (uint q = 0u; q < nq; ++q) {
            float acc = 0.f;
            FOR_UNROLL(uint v = 0u; v < BLOOMERY_INK2_MIX_VECS; ++v) {
                if (v < vecs) {
                    const float normed = state[v] * shared.rstd[v];
                    acc = fma(shared.prob[q][v], normed, acc);
                }
            }
            y[t * nq * n + q * n + j] = acc;
        }
    }
}
