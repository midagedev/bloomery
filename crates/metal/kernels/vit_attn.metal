// The vision tower's attention: `softmax(q k^T * scale) v` over the n patches
// of one image, every row seeing every key (no mask, no window), in one pass
// with the scores never stored. A tower block's q, k and v are f16 rows of
// `heads * D` values, a head's D values contiguous, so a row's head is
// `D / 8` sixteen-byte words and `stride` (elements between rows) may be
// the fused projection's `3 * heads * D`.
//
// A threadgroup is VIT_ATTN_SGS SIMD groups over one head. It takes
// VIT_ATTN_BLOCK_ROWS consecutive rows, each SIMD group VIT_ATTN_RF
// fragments of 8 of them, so every key of a tile serves all of the
// group's rows. The 8x8 fragments of the score matrix are (rows x keys):
// a lane holds two keys of one row, a row's four lanes meet in the two
// shuffles of the max and of the weight sum. The queries stay in registers as
// f16 fragments for the whole loop; a tile of VIT_ATTN_KT keys of K and of V
// sits in threadgroup memory, loaded by all threads and read by all SIMD
// groups. The score is the fragment product of f16 operands accumulated in
// f32; the softmax is online in f32 over tiles, in base 2 with `scale *
// log2(e)` folded into one fma a score; the weights are rounded to f16 for the
// value product (accumulated in f32) and the weight sum is the f32 weights'.
// So the output differs from the exact attention of its f16 inputs by f16's
// rounding of each weight and of the stored value, not by more.
//
// A row past n loads zeros and stores nothing; a key past n loads zeros and
// weighs exactly 0. A key row that is not finite makes the rows NaN: a NaN
// score reaches the weight sum, and the maximum skips it, so the output is
// never a plausible number made from it.
//
// Every loop over the fragments is unrolled in full: a fragment array indexed
// by a run-time value lives in memory, and the products then run at a
// fraction of the matrix unit's rate. The head dimension D is a template
// parameter, an entry per D below.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// The geometry the host launches by (`src/kernels/vit_attn.rs`
// `ROWS_PER_GROUP`) and the probe's variants edit.
#ifndef VIT_ATTN_KT
#define VIT_ATTN_KT 32u
#endif
#ifndef VIT_ATTN_RF
#define VIT_ATTN_RF 2u
#endif
#ifndef VIT_ATTN_PAD
#define VIT_ATTN_PAD 0u
#endif
#define VIT_ATTN_SGS 4u
#define VIT_ATTN_THREADS (VIT_ATTN_SGS * 32u)
#define VIT_ATTN_SG_ROWS (8u * VIT_ATTN_RF)
#define VIT_ATTN_BLOCK_ROWS (VIT_ATTN_SGS * VIT_ATTN_SG_ROWS)

// A threadgroup's memory in halves: the K and V tiles, or the query stage of
// the block's rows, whichever is larger (the stage is read into fragments
// before the first tile is loaded over it).
#define VIT_ATTN_ROWS_STORED (2u * VIT_ATTN_KT > VIT_ATTN_BLOCK_ROWS ? 2u * VIT_ATTN_KT : VIT_ATTN_BLOCK_ROWS)
#define VIT_ATTN_SHARED_HALVES(D) (VIT_ATTN_ROWS_STORED * ((D) + VIT_ATTN_PAD))

struct VitAttnArgs {
    // Rows of q, k, v and out.
    uint n;
    // Elements between rows of q, k and v: a multiple of 8.
    uint stride;
    // Elements between rows of out: even.
    uint out_stride;
    // scale * log2(e), positive.
    float scale_log2e;
};

static_assert(sizeof(VitAttnArgs) == 16, "VitAttnArgs is 4 words");
static_assert(VIT_ATTN_KT % 8u == 0u, "a tile is whole key fragments");

template <uint D>
static void vit_attn_run(device const half *q,
                         device const half *k,
                         device const half *v,
                         device half *out,
                         constant VitAttnArgs &args,
                         threadgroup half *shared,
                         uint tid,
                         uint sg,
                         uint lane,
                         uint2 group) {
    static_assert(D % 8u == 0u, "a head is whole 16-byte words");
    constexpr uint STRIDE = D + VIT_ATTN_PAD;
    static_assert(STRIDE % 8u == 0u, "a tile row starts on a 16-byte boundary");
    constexpr uint DC = D / 8u;
    constexpr uint WORDS = D / 8u;
    constexpr uint KT = VIT_ATTN_KT;
    constexpr uint KF = KT / 8u;
    constexpr uint RF = VIT_ATTN_RF;

    threadgroup half *tile_k = shared;
    threadgroup half *tile_v = shared + KT * STRIDE;

    // Where this lane sits in a fragment: row `fm` of eight, columns `fn` and
    // `fn + 1`.
    const ushort qid = ushort(lane / 4u);
    const ushort fm = (qid & 4u) + ((lane / 2u) % 4u);
    const ushort fn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    const uint n = args.n;
    const uint head = group.y;
    const uint row0 = group.x * VIT_ATTN_BLOCK_ROWS;

    // The block's queries into the stage, zeros past the last row.
    for (uint i = tid; i < VIT_ATTN_BLOCK_ROWS * WORDS; i += VIT_ATTN_THREADS) {
        const uint r = i / WORDS;
        const uint c = i % WORDS;
        const uint row = row0 + r;
        uint4 w = uint4(0u);
        if (row < n) {
            w = *((device const uint4 *)(q + (ulong)row * args.stride + head * D + c * 8u));
        }
        *((threadgroup uint4 *)(shared + r * STRIDE + c * 8u)) = w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 qf[RF][DC];
    _Pragma("clang loop unroll(full)")
    for (uint rf = 0u; rf < RF; ++rf) {
        _Pragma("clang loop unroll(full)")
        for (uint c = 0u; c < DC; ++c) {
            simdgroup_load(qf[rf][c], shared + (sg * VIT_ATTN_SG_ROWS + rf * 8u) * STRIDE + c * 8u,
                           STRIDE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[RF][DC];
    float run_m[RF];
    float run_l[RF];
    _Pragma("clang loop unroll(full)")
    for (uint rf = 0u; rf < RF; ++rf) {
        _Pragma("clang loop unroll(full)")
        for (uint c = 0u; c < DC; ++c) {
            acc[rf][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        run_m[rf] = -INFINITY;
        run_l[rf] = 0.0f;
    }
    const float scale = args.scale_log2e;

    const uint tiles = (n + KT - 1u) / KT;
    for (uint t = 0u; t < tiles; ++t) {
        const uint k0 = t * KT;
        for (uint i = tid; i < KT * WORDS; i += VIT_ATTN_THREADS) {
            const uint kr = i / WORDS;
            const uint c = i % WORDS;
            const uint key = k0 + kr;
            uint4 wk = uint4(0u);
            uint4 wv = uint4(0u);
            if (key < n) {
                const ulong at = (ulong)key * args.stride + head * D + c * 8u;
                wk = *((device const uint4 *)(k + at));
                wv = *((device const uint4 *)(v + at));
            }
            *((threadgroup uint4 *)(tile_k + kr * STRIDE + c * 8u)) = wk;
            *((threadgroup uint4 *)(tile_v + kr * STRIDE + c * 8u)) = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s[RF][KF];
        _Pragma("clang loop unroll(full)")
        for (uint rf = 0u; rf < RF; ++rf) {
            _Pragma("clang loop unroll(full)")
            for (uint kf = 0u; kf < KF; ++kf) {
                s[rf][kf] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint c = 0u; c < DC; ++c) {
            _Pragma("clang loop unroll(full)")
            for (uint kf = 0u; kf < KF; ++kf) {
                simdgroup_half8x8 kfrag;
                simdgroup_load(kfrag, tile_k + kf * 8u * STRIDE + c * 8u, STRIDE, ulong2(0, 0), true);
                _Pragma("clang loop unroll(full)")
                for (uint rf = 0u; rf < RF; ++rf) {
                    simdgroup_multiply_accumulate(s[rf][kf], qf[rf][c], kfrag, s[rf][kf]);
                }
            }
        }

        simdgroup_half8x8 p[RF][KF];
        _Pragma("clang loop unroll(full)")
        for (uint rf = 0u; rf < RF; ++rf) {
            float raw[2u * KF];
            bool live[2u * KF];
            float tile_max = -INFINITY;
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 2u * KF; ++j) {
                raw[j] = s[rf][j / 2u].thread_elements()[j % 2u];
                live[j] = k0 + (j / 2u) * 8u + fn + (j % 2u) < n;
                if (live[j]) {
                    tile_max = max(tile_max, raw[j]);
                }
            }
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
            const float old_m = run_m[rf];
            const float new_m = max(old_m, tile_max);
            const float factor = old_m > -INFINITY ? fast::exp2((old_m - new_m) * scale) : 0.0f;
            const float bias = -new_m * scale;
            float weights = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 2u * KF; ++j) {
                const float w = live[j] ? fast::exp2(fma(raw[j], scale, bias)) : 0.0f;
                weights += w;
                p[rf][j / 2u].thread_elements()[j % 2u] = half(w);
            }
            run_l[rf] = fma(run_l[rf], factor, weights);
            run_m[rf] = new_m;
            _Pragma("clang loop unroll(full)")
            for (uint c = 0u; c < DC; ++c) {
                acc[rf][c].thread_elements()[0] *= factor;
                acc[rf][c].thread_elements()[1] *= factor;
            }
        }

        _Pragma("clang loop unroll(full)")
        for (uint c = 0u; c < DC; ++c) {
            _Pragma("clang loop unroll(full)")
            for (uint kf = 0u; kf < KF; ++kf) {
                simdgroup_half8x8 vfrag;
                simdgroup_load(vfrag, tile_v + kf * 8u * STRIDE + c * 8u, STRIDE);
                _Pragma("clang loop unroll(full)")
                for (uint rf = 0u; rf < RF; ++rf) {
                    simdgroup_multiply_accumulate(acc[rf][c], p[rf][kf], vfrag, acc[rf][c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("clang loop unroll(full)")
    for (uint rf = 0u; rf < RF; ++rf) {
        float l = run_l[rf];
        l += simd_shuffle_xor(l, ushort(1));
        l += simd_shuffle_xor(l, ushort(8));
        const uint row = row0 + sg * VIT_ATTN_SG_ROWS + rf * 8u + fm;
        if (row < n) {
            const float inv = 1.0f / l;
            _Pragma("clang loop unroll(full)")
            for (uint c = 0u; c < DC; ++c) {
                const half2 o = half2(float2(acc[rf][c].thread_elements()[0],
                                             acc[rf][c].thread_elements()[1]) * inv);
                *((device half2 *)(out + (ulong)row * args.out_stride + head * D + c * 8u + fn)) = o;
            }
        }
    }
}

// The entry of head D: the grid is (row blocks, heads), VIT_ATTN_THREADS
// threads a group.
#define VIT_ATTN_ENTRY(D)                                                                       \
    [[kernel, max_total_threads_per_threadgroup(VIT_ATTN_THREADS)]]                             \
    void vit_attn_h##D##_f16(device const half *q [[buffer(0)]],                                \
                             device const half *k [[buffer(1)]],                                \
                             device const half *v [[buffer(2)]],                                \
                             device half *out [[buffer(3)]],                                    \
                             constant VitAttnArgs &args [[buffer(4)]],                          \
                             uint tid [[thread_index_in_threadgroup]],                          \
                             uint sg [[simdgroup_index_in_threadgroup]],                        \
                             uint lane [[thread_index_in_simdgroup]],                           \
                             uint2 group [[threadgroup_position_in_grid]]) {                    \
        threadgroup half shared[VIT_ATTN_SHARED_HALVES(D)];                                     \
        vit_attn_run<D>(q, k, v, out, args, shared, tid, sg, lane, group);                      \
    }

VIT_ATTN_ENTRY(72)
VIT_ATTN_ENTRY(64)
