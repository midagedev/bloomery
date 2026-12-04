// Token-pool selector (QSA) kernels (`qwen4exp`, runtime::qsa / gpu::qsa):
//
//   qsa_pool        pool 4 consecutive raw indexer keys -> mean -> RMSNorm -> NEOX RoPE -> f16
//   qsa_key_append  store last min(m, RING_ROWS) raw indexer keys (f16) into ring
//   qsa_score       per query row: 4 indexer query heads RMSNorm + NEOX RoPE, score sum_h relu(q_h . k_p)
//   qsa_topk        per query row: select top `kept` pools (tie -> lower pool) + tail into ascending token list
//
// Geometry: HEADS = 4, DIM = 128, ROT = 64, POOL = 4, RING_ROWS = 11 (POOL - 1 + 8).
//
// This file comes after fault.metal (raise) and attention.metal (attn_half, attn_f32_to_f16).

#pragma METAL fp contract(off)

#define QSA_HEADS 4u
#define QSA_DIM 128u
#define QSA_ROT 64u
#define QSA_POOL 4u
#define QSA_RING_ROWS 11u

struct QsaPoolArgs {
    uint m;
    uint pos0;
    uint ctx;
    uint layer;
    float eps;
};

static_assert(sizeof(QsaPoolArgs) == 20, "QsaPoolArgs is 5 words");

// Helper: normalize a 128-dim head in threadgroup scratch (32 lanes, 4 dims/lane)
// and apply NEOX RoPE on dims 0..64 using `rope_row` (64 floats = 32 (cos, sin) pairs).
// Lane `l` owns dims: l, l+32 (NEOX pair l), l+64, l+96.
inline void qsa_norm_turn(float x0, float x1, float x2, float x3,
                          float g0, float g1, float g2, float g3,
                          float c, float s, float eps,
                          thread float &y0, thread float &y1,
                          thread float &y2, thread float &y3)
{
    float sq = (x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3);
    sq = simd_sum(sq);
    float mean = sq / float(QSA_DIM);
    float sc = rsqrt(mean + eps);
    if (!(sc > 0.0f) || !isfinite(sc)) {
        sc = NAN;
    }
    float n0 = (sc * g0) * x0;
    float n1 = (sc * g1) * x1;
    y0 = fma(n0, c, -(n1 * s));
    y1 = fma(n0, s, n1 * c);
    y2 = (sc * g2) * x2;
    y3 = (sc * g3) * x3;
}

inline uint qsa_order_key(float v)
{
    uint b = as_type<uint>(v);
    if (b == 0x80000000u) {
        b = 0u;
    }
    return ((b & 0x80000000u) != 0u) ? ~b : (b | 0x80000000u);
}

// One SIMD group (32 threads) per query row `t` in 0..m.
// If `(pos0 + t + 1) % 4 == 0`, computes pool `(pos0 + t + 1) / 4 - 1`.
// Grid = (m, 1, 1), block = 32.
kernel void qsa_pool(device const float *raw_k [[buffer(0)]],
                     device const ushort *ring [[buffer(1)]],
                     device const float *k_gain [[buffer(2)]],
                     device const float *rope [[buffer(3)]],
                     device ushort *pooled_k [[buffer(4)]],
                     constant QsaPoolArgs &args [[buffer(5)]],
                     device atomic_uint *faults [[buffer(6)]],
                     uint t [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]])
{
    if (t >= args.m) {
        return;
    }
    const uint p_end = args.pos0 + t;
    const uint live = p_end + 1u;
    if ((live & 3u) != 0u) {
        return;
    }
    if (p_end >= args.ctx) {
        if (lane == 0u) {
            raise(faults, args.layer, BLOOMERY_FAULT_SITE_CACHE_POS);
        }
        return;
    }
    const uint pool_id = (live >> 2) - 1u;
    const uint p_first = pool_id * QSA_POOL;
    const uint d[4] = {lane, lane + 32u, lane + 64u, lane + 96u};
    float avg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < QSA_POOL; ++k) {
        const uint p = p_first + k;
        for (uint j = 0u; j < 4u; ++j) {
            float v;
            if (p >= args.pos0) {
                const uint rt = p - args.pos0;
                const ushort h = attn_f32_to_f16(raw_k[(ulong)rt * QSA_DIM + d[j]]);
                v = attn_half(h);
            } else {
                const uint slot = p % QSA_RING_ROWS;
                v = attn_half(ring[(ulong)slot * QSA_DIM + d[j]]);
            }
            avg[j] += v;
        }
    }
    for (uint j = 0u; j < 4u; ++j) {
        avg[j] *= 0.25f;
    }
    const device float *rrow = rope + (ulong)p_first * QSA_ROT;
    float y0, y1, y2, y3;
    qsa_norm_turn(avg[0], avg[1], avg[2], avg[3],
                  k_gain[d[0]], k_gain[d[1]], k_gain[d[2]], k_gain[d[3]],
                  rrow[2u * lane], rrow[2u * lane + 1u], args.eps,
                  y0, y1, y2, y3);
    const float ys[4] = {y0, y1, y2, y3};
    device ushort *dst = pooled_k + (ulong)pool_id * QSA_DIM;
    for (uint j = 0u; j < 4u; ++j) {
        if (!isfinite(ys[j])) {
            raise(faults, args.layer, BLOOMERY_FAULT_SITE_NORM_QUANT);
        }
        dst[d[j]] = attn_f32_to_f16(ys[j]);
    }
}

struct QsaAppendArgs {
    uint m;
    uint pos0;
    uint layer;
};

static_assert(sizeof(QsaAppendArgs) == 12, "QsaAppendArgs is 3 words");

// Store the last min(m, RING_ROWS) raw keys (rounded to f16) into `ring`.
// Grid = (ceil(keep * 128 / 256), 1, 1), block = 256.
kernel void qsa_key_append(device const float *raw_k [[buffer(0)]],
                           device ushort *ring [[buffer(1)]],
                           constant QsaAppendArgs &args [[buffer(2)]],
                           device atomic_uint *faults [[buffer(3)]],
                           uint gid [[thread_position_in_grid]])
{
    const uint keep = (args.m < QSA_RING_ROWS) ? args.m : QSA_RING_ROWS;
    const uint total = keep * QSA_DIM;
    if (gid >= total) {
        return;
    }
    const uint k = gid / QSA_DIM;
    const uint d = gid % QSA_DIM;
    const uint t = (args.m - keep) + k;
    const uint slot = (args.pos0 + t) % QSA_RING_ROWS;
    const float v = raw_k[(ulong)t * QSA_DIM + d];
    if (!isfinite(v)) {
        raise(faults, args.layer, BLOOMERY_FAULT_SITE_NORM_QUANT);
    }
    ring[(ulong)slot * QSA_DIM + d] = attn_f32_to_f16(v);
}

struct QsaScoreArgs {
    uint m;
    uint pos0;
    uint ctx;
    uint kept;
    uint score_stride; // pools capacity per row (>= (pos0 + m) / 4)
    uint layer;
    float eps;
};

static_assert(sizeof(QsaScoreArgs) == 28, "QsaScoreArgs is 7 words");

// One threadgroup (128 threads = 4 SIMD groups, one per indexer head) per (token t, pool_tile pt).
// First tile of each row (actually every tile) computes normed+roped Q for its 4 heads in TG memory,
// then scores up to 32 pools (one thread per pool? Better: each SG handles one head across 32 pools,
// or 128 threads each handle 1 pool across all 4 heads!).
// Here: TG = 128 threads.
//   Step 1: 4 SIMD groups (sg 0..3) norm+rope the 4 query heads of token `t` into `tg_q[4][128]`.
//   Step 2: Each thread `tid` (0..127) scores pool `p = pt * 128 + tid` (if `p < complete`)
//           computing `sum_{h=0..3} relu(dot(tg_q[h], pooled_k[p]))`.
// Grid = (max_tiles, m, 1), block = 128.
kernel void qsa_score(device const float *raw_q [[buffer(0)]],
                      device const float *q_gain [[buffer(1)]],
                      device const float *rope [[buffer(2)]],
                      device const ushort *pooled_k [[buffer(3)]],
                      device float *scores [[buffer(4)]],
                      constant QsaScoreArgs &args [[buffer(5)]],
                      device atomic_uint *faults [[buffer(6)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_q[QSA_HEADS * QSA_DIM];

    const uint pt = tg.x;
    const uint t = tg.y;
    if (t >= args.m) {
        return;
    }
    const uint pos = args.pos0 + t;
    const uint live = pos + 1u;
    const uint complete = live >> 2;
    if (live == 0u || live > args.ctx || complete <= args.kept) {
        return;
    }

    // Step 1: sg 0..3 norm & rope the 4 query heads of token t.
    if (sg < QSA_HEADS) {
        const ulong q_base = ((ulong)t * QSA_HEADS + (ulong)sg) * QSA_DIM;
        const uint d0 = lane;
        const uint d1 = lane + 32u;
        const uint d2 = lane + 64u;
        const uint d3 = lane + 96u;
        const device float *rrow = rope + (ulong)pos * QSA_ROT;
        float y0, y1, y2, y3;
        qsa_norm_turn(raw_q[q_base + d0], raw_q[q_base + d1],
                      raw_q[q_base + d2], raw_q[q_base + d3],
                      q_gain[d0], q_gain[d1], q_gain[d2], q_gain[d3],
                      rrow[2u * lane], rrow[2u * lane + 1u], args.eps,
                      y0, y1, y2, y3);
        const uint qoff = sg * QSA_DIM;
        tg_q[qoff + d0] = y0;
        tg_q[qoff + d1] = y1;
        tg_q[qoff + d2] = y2;
        tg_q[qoff + d3] = y3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: thread `tid` scores pool `p = pt * 128 + tid`.
    const uint p = pt * 128u + tid;
    if (p >= complete) {
        return;
    }
    const device ushort *kp = pooled_k + (ulong)p * QSA_DIM;
    float h0 = 0.0f;
    float h1 = 0.0f;
    float h2 = 0.0f;
    float h3 = 0.0f;
    for (uint d = 0u; d < QSA_DIM; ++d) {
        const float kv = attn_half(kp[d]);
        h0 = fma(tg_q[0u * QSA_DIM + d], kv, h0);
        h1 = fma(tg_q[1u * QSA_DIM + d], kv, h1);
        h2 = fma(tg_q[2u * QSA_DIM + d], kv, h2);
        h3 = fma(tg_q[3u * QSA_DIM + d], kv, h3);
    }
    if (!isfinite(h0) || !isfinite(h1) || !isfinite(h2) || !isfinite(h3)) {
        raise(faults, args.layer, BLOOMERY_FAULT_SITE_NORM_QUANT);
    }
    const float r0 = h0 > 0.0f ? h0 : 0.0f;
    const float r1 = h1 > 0.0f ? h1 : 0.0f;
    const float r2 = h2 > 0.0f ? h2 : 0.0f;
    const float r3 = h3 > 0.0f ? h3 : 0.0f;
    scores[(ulong)t * (ulong)args.score_stride + (ulong)p] = ((r0 + r1) + r2) + r3;
}

struct QsaTopkArgs {
    uint m;
    uint pos0;
    uint ctx;
    uint kept;
    uint score_stride;
    uint list_stride; // >= kept * 4 + 3
    uint layer;
};

static_assert(sizeof(QsaTopkArgs) == 28, "QsaTopkArgs is 7 words");

// One threadgroup (256 threads) per query row `t` in 0..m.
// Uses exact 3-pass radix histogram (10 + 11 + 11 bits of qsa_order_key) to find
// the `kept`-th largest key, then writes every pool > thresh plus the first `eq_take`
// pools == thresh in ascending pool order, followed by the tail tokens, and writes
// the row's visible token count to `vis_len[t]`.
// Grid = (m, 1, 1), block = 256.
#define QSA_TOPK_THREADS 256u
#define QSA_HIST_BINS 2048u

kernel void qsa_topk(device const float *scores [[buffer(0)]],
                     device uint *token_list [[buffer(1)]],
                     device uint *vis_len [[buffer(2)]],
                     constant QsaTopkArgs &args [[buffer(3)]],
                     device atomic_uint *faults [[buffer(4)]],
                     uint t [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]])
{
    threadgroup atomic_uint hist[QSA_HIST_BINS];
    threadgroup uint shared_state[4]; // [0]=prefix, [1]=remaining, [2]=gt_count, [3]=write_cursor

    if (t >= args.m) {
        return;
    }
    const uint pos = args.pos0 + t;
    const uint live = pos + 1u;
    device uint *out = token_list + (ulong)t * (ulong)args.list_stride;

    if (live == 0u || live > args.ctx) {
        if (tid == 0u) {
            vis_len[t] = 0u;
            raise(faults, args.layer, BLOOMERY_FAULT_SITE_CACHE_POS);
        }
        return;
    }

    const uint complete = live >> 2;
    const uint tail = live & 3u;
    if (complete <= args.kept) {
        // Dense: write identity 0..live.
        for (uint i = tid; i < live; i += QSA_TOPK_THREADS) {
            out[i] = i;
        }
        if (tid == 0u) {
            vis_len[t] = live;
        }
        return;
    }

    const device float *row = scores + (ulong)t * (ulong)args.score_stride;

    if (tid == 0u) {
        shared_state[0] = 0u;          // prefix built so far
        shared_state[1] = args.kept;   // remaining ranks to skip (1-indexed target = kept)
        shared_state[2] = 0u;          // strictly-greater count
        shared_state[3] = 0u;          // write cursor
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Three radix passes: (shift=22, bits=10), (shift=11, bits=11), (shift=0, bits=11).
    const uint shifts[3] = {22u, 11u, 0u};
    const uint bins_n[3] = {1024u, 2048u, 2048u};
    const uint masks[3] = {0u, 0xFFC00000u, 0xFFFFF800u};

    for (uint pass = 0u; pass < 3u; ++pass) {
        const uint nb = bins_n[pass];
        const uint sh = shifts[pass];
        const uint pmask = masks[pass];
        const uint pval = shared_state[0];
        const uint bmask = nb - 1u;

        for (uint b = tid; b < nb; b += QSA_TOPK_THREADS) {
            atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p = tid; p < complete; p += QSA_TOPK_THREADS) {
            const uint k = qsa_order_key(row[p]);
            if ((k & pmask) == pval) {
                const uint bin = (k >> sh) & bmask;
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint rem = shared_state[1];
            uint gt = shared_state[2];
            uint chosen = 0u;
            for (int b = int(nb) - 1; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
                if (c >= rem) {
                    chosen = uint(b);
                    break;
                }
                rem -= c;
                gt += c;
            }
            shared_state[0] = pval | (chosen << sh);
            shared_state[1] = rem;
            shared_state[2] = gt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thresh = shared_state[0];
    const uint eq_take = args.kept - shared_state[2];

    // Emit kept pools in ascending pool order (serial on tid 0: complete is small
    // on Mac contexts <= 32K -> <= 8K pools, ~4us; and guarantees ascending order
    // and exact lower-pool tie-breaking!).
    if (tid == 0u) {
        uint eq_seen = 0u;
        uint w = 0u;
        for (uint p = 0u; p < complete; ++p) {
            const uint k = qsa_order_key(row[p]);
            bool keep = false;
            if (k > thresh) {
                keep = true;
            } else if (k == thresh && eq_seen < eq_take) {
                keep = true;
                eq_seen += 1u;
            }
            if (keep) {
                const uint base = p * QSA_POOL;
                out[w + 0u] = base + 0u;
                out[w + 1u] = base + 1u;
                out[w + 2u] = base + 2u;
                out[w + 3u] = base + 3u;
                w += 4u;
            }
        }
        const uint tail_base = complete * QSA_POOL;
        for (uint i = 0u; i < tail; ++i) {
            out[w + i] = tail_base + i;
        }
        vis_len[t] = w + tail;
    }
}
