// The vision tower's pointwise kernels: the passes between its GEMMs and
// attention. The residual stream and every GEMM output are f32 rows; a pass
// that feeds a GEMM or the attention writes f16 rows, each value through the
// GEMM staging's checked cast (`gemm_half4`, gemm_shared.metal): a value that
// is not finite or past the half range raises the activation quantizer's
// fault site and is stored as NaN, so a row never carries a silent inf.
//
//   vit_layer_norm_f16   LayerNorm with gain and bias over f32 rows -> f16
//   vit_layer_norm_f32   the same LayerNorm, f32 rows out
//   vit_gelu_tanh_f16    the tanh GELU over f32 rows -> f16
//   vit_gelu_erf_f16     the exact (erf) GELU over f32 rows -> f16
//   vit_scaled_residual  x += scale * (t + bias) over f32 rows (LayerScale)
//   vit_rope_convert     the fused qkv rows f32 -> f16: q and k turned by the
//   vit_rope_convert_h64 patch's 2D rotary table (heads of 72, of 64), v
//                        converted as it is
//   vit_positions        the learned position rows resized to the image's
//   vit_positions_half   patch grid, bilinear (align-corners, half-pixel
//                        centres), in the tower's merge order
//
// The numeric rules are the CUDA towers' (`gpu-vision`: layer_norm.rs,
// gelu_tanh.rs, rope2d.rs, pos_bilinear.rs, pos_half.rs) in f32, every op rounded on its
// own: `fp contract(off)`, restated here so the file does not lean on another
// file's pragma. Only the order of a sum differs where a reduction is not the
// CUDA kernel's tree, and the gate bounds that against exact arithmetic.

#include <metal_stdlib>

using namespace metal;

#pragma METAL fp contract(off)

// ---------------------------------------------------------------- LayerNorm

struct VitNormArgs {
    uint dim;      // values in a row, a multiple of four
    uint rows;
    uint x_stride; // f32 elements between rows of x
    uint y_stride; // half elements between rows of y
    uint eps_bits; // the epsilon, as f32 bits
    uint layer;    // the layer a raise is recorded in
};

static_assert(sizeof(VitNormArgs) == 24, "VitNormArgs is six words");

#define VIT_NORM_THREADS 256u
#define VIT_NORM_SGS (VIT_NORM_THREADS / 32u)

// The threadgroup's sum of one value a thread: the SIMD sum, then the eight
// partials added in order by every thread (the same sum in every thread).
static inline float vit_block_sum(float v,
                                  threadgroup float * part,
                                  uint sg,
                                  uint lane) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        part[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = part[0];
    for (uint i = 1u; i < VIT_NORM_SGS; ++i) {
        t += part[i];
    }
    return t;
}

// A row's mean and `1 / sqrt(var + eps)`: the mean first, then the centred
// sum of squares, each a threadgroup sum. The row is read twice (the second
// read is a cache hit).
static inline float2 vit_norm_moments(device const float4 * xr,
                                      uint words,
                                      float dim,
                                      float eps,
                                      threadgroup float * part,
                                      uint tid,
                                      uint sg,
                                      uint lane) {
    float sum = 0.0f;
    for (uint q = tid; q < words; q += VIT_NORM_THREADS) {
        const float4 v = xr[q];
        sum = (((sum + v.x) + v.y) + v.z) + v.w;
    }
    const float mean = vit_block_sum(sum, part, sg, lane) / dim;

    float sq = 0.0f;
    for (uint q = tid; q < words; q += VIT_NORM_THREADS) {
        const float4 d = xr[q] - float4(mean);
        sq = fma(d.x, d.x, sq);
        sq = fma(d.y, d.y, sq);
        sq = fma(d.z, d.z, sq);
        sq = fma(d.w, d.w, sq);
    }
    const float var = vit_block_sum(sq, part, sg, lane) / dim;
    return float2(mean, 1.0f / sqrt(var + eps));
}

// One threadgroup a row: the moments, then `y = ((x - mean) * rstd) * gain +
// bias`, each multiply and add rounded on its own, the result through the
// checked cast. The row is read three times (the second and third reads are
// cache hits).
[[kernel, max_total_threads_per_threadgroup(VIT_NORM_THREADS)]]
void vit_layer_norm_f16(device const float * x [[buffer(0)]],
                        device const float * gain [[buffer(1)]],
                        device const float * bias [[buffer(2)]],
                        device half * y [[buffer(3)]],
                        constant VitNormArgs & args [[buffer(4)]],
                        device atomic_uint * faults [[buffer(5)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[VIT_NORM_SGS];
    const uint words = args.dim / 4u;
    device const float4 * xr = (device const float4 *)(x + (ulong)row * args.x_stride);
    const float2 m = vit_norm_moments(xr, words, (float)args.dim,
                                      as_type<float>(args.eps_bits), part, tid, sg, lane);
    const float mean = m.x;
    const float rstd = m.y;

    device const float4 * g = (device const float4 *)gain;
    device const float4 * b = (device const float4 *)bias;
    device half4 * yr = (device half4 *)(y + (ulong)row * args.y_stride);
    for (uint q = tid; q < words; q += VIT_NORM_THREADS) {
        const float4 centred = xr[q] - float4(mean);
        const float4 scaled = centred * float4(rstd);
        const float4 gained = scaled * g[q];
        yr[q] = gemm_half4(gained + b[q], faults, args.layer);
    }
}

// The same LayerNorm with an f32 store: a norm whose output is the residual
// stream (the Inkling 2 tower's front norm). `y_stride` counts floats; `x`
// and `y` are separate rows (the third read of a row would see its own
// stores otherwise). A row that is not finite stays so: the next norm's
// checked cast raises it.
[[kernel, max_total_threads_per_threadgroup(VIT_NORM_THREADS)]]
void vit_layer_norm_f32(device const float * x [[buffer(0)]],
                        device const float * gain [[buffer(1)]],
                        device const float * bias [[buffer(2)]],
                        device float * y [[buffer(3)]],
                        constant VitNormArgs & args [[buffer(4)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[VIT_NORM_SGS];
    const uint words = args.dim / 4u;
    device const float4 * xr = (device const float4 *)(x + (ulong)row * args.x_stride);
    const float2 m = vit_norm_moments(xr, words, (float)args.dim,
                                      as_type<float>(args.eps_bits), part, tid, sg, lane);
    device const float4 * g = (device const float4 *)gain;
    device const float4 * b = (device const float4 *)bias;
    device float4 * yr = (device float4 *)(y + (ulong)row * args.y_stride);
    for (uint q = tid; q < words; q += VIT_NORM_THREADS) {
        const float4 centred = xr[q] - float4(m.x);
        const float4 scaled = centred * float4(m.y);
        const float4 gained = scaled * g[q];
        yr[q] = gained + b[q];
    }
}

// --------------------------------------------------------------------- GELU

struct VitGeluArgs {
    uint cols;     // values in a row, a multiple of four
    uint rows;
    uint x_stride; // f32 elements between rows of x
    uint y_stride; // half elements between rows of y
    uint layer;
};

static_assert(sizeof(VitGeluArgs) == 20, "VitGeluArgs is five words");

#define VIT_POINT_THREADS 128u

// `0.5 x (1 + tanh(sqrt(2/pi) x (1 + 0.044715 x x)))`, ggml's gelu with its
// operation order.
static inline float vit_gelu_tanh(float x) {
    const float inner = 0.79788456080286535588f * x * (1.0f + 0.044715f * x * x);
    return 0.5f * x * (1.0f + tanh(inner));
}

// A thread a float4 of a row; the grid is the row's 512-value runs across x
// and the rows down y.
[[kernel, max_total_threads_per_threadgroup(VIT_POINT_THREADS)]]
void vit_gelu_tanh_f16(device const float * x [[buffer(0)]],
                       device half * y [[buffer(1)]],
                       constant VitGeluArgs & args [[buffer(2)]],
                       device atomic_uint * faults [[buffer(3)]],
                       uint3 tgpig [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    const uint c = 4u * (tgpig.x * VIT_POINT_THREADS + tid);
    if (c >= args.cols || tgpig.y >= args.rows) {
        return;
    }
    device const float * gelu_in = x + (ulong)tgpig.y * args.x_stride + c;
    const float4 v = float4(gelu_in[0], gelu_in[1], gelu_in[2], gelu_in[3]);
    const float4 g = float4(vit_gelu_tanh(v.x), vit_gelu_tanh(v.y),
                            vit_gelu_tanh(v.z), vit_gelu_tanh(v.w));
    *(device half4 *)(y + (ulong)tgpig.y * args.y_stride + c) =
        gemm_half4(g, faults, args.layer);
}

// erf by Abramowitz and Stegun 7.1.26 (|error| at most 1.5e-7, MSL has no
// erf): `1 - (a1 t + .. + a5 t^5) exp(-x^2)`, `t = 1 / (1 + p |x|)`, odd.
static inline float vit_erf(float x) {
    const float ax = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly =
        ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t +
         0.254829592f) * t;
    return copysign(1.0f - poly * exp(-(ax * ax)), x);
}

// The exact GELU `0.5 x (1 + erf(x / sqrt(2)))` over f32 rows into f16
// rows, the tanh GELU's grid and cast.
[[kernel, max_total_threads_per_threadgroup(VIT_POINT_THREADS)]]
void vit_gelu_erf_f16(device const float * x [[buffer(0)]],
                      device half * y [[buffer(1)]],
                      constant VitGeluArgs & args [[buffer(2)]],
                      device atomic_uint * faults [[buffer(3)]],
                      uint3 tgpig [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    const uint c = 4u * (tgpig.x * VIT_POINT_THREADS + tid);
    if (c >= args.cols || tgpig.y >= args.rows) {
        return;
    }
    device const float * gelu_in = x + (ulong)tgpig.y * args.x_stride + c;
    float4 g;
    for (uint i = 0u; i < 4u; ++i) {
        const float v = gelu_in[i];
        g[i] = 0.5f * v * (1.0f + vit_erf(v * 0.70710678118654752440f));
    }
    *(device half4 *)(y + (ulong)tgpig.y * args.y_stride + c) =
        gemm_half4(g, faults, args.layer);
}

// ---------------------------------------------------------- scaled residual

struct VitScaledArgs {
    uint cols;     // values in a row, a multiple of four
    uint rows;
    uint t_stride; // f32 elements between rows of t
    uint x_stride; // f32 elements between rows of x
};

static_assert(sizeof(VitScaledArgs) == 16, "VitScaledArgs is four words");

// A residual branch closed with its per-channel scale (LayerScale): `x +=
// scale * (t + bias)` over f32 rows, the add, the multiply and the add each
// rounded on their own. A thread a float4; the grid is the row's 512-value
// runs across x and the rows down y.
[[kernel, max_total_threads_per_threadgroup(VIT_POINT_THREADS)]]
void vit_scaled_residual(device const float * t [[buffer(0)]],
                         device const float * bias [[buffer(1)]],
                         device const float * scale [[buffer(2)]],
                         device float * x [[buffer(3)]],
                         constant VitScaledArgs & args [[buffer(4)]],
                         uint3 tgpig [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    const uint c = 4u * (tgpig.x * VIT_POINT_THREADS + tid);
    if (c >= args.cols || tgpig.y >= args.rows) {
        return;
    }
    const float4 tv = *(device const float4 *)(t + (ulong)tgpig.y * args.t_stride + c);
    const float4 b = *(device const float4 *)(bias + c);
    const float4 s = *(device const float4 *)(scale + c);
    device float4 * xr = (device float4 *)(x + (ulong)tgpig.y * args.x_stride + c);
    const float4 branch = s * (tv + b);
    *xr = *xr + branch;
}

// ------------------------------------------------------------- rope + convert

struct VitRopeArgs {
    uint n;        // patches
    uint heads;
    uint x_stride; // f32 elements between rows of x (a fused q|k|v row)
    uint y_stride; // half elements between rows of y
    uint layer;
};

static_assert(sizeof(VitRopeArgs) == 20, "VitRopeArgs is five words");

#define VIT_HEAD 72u

// The fused qkv rows of the projection, f32, into the f16 rows of the
// attention, for heads of HEAD values. A thread a pair `(x[j], x[j + HEAD/2])`
// of one head of q, k or v: the rotation `y1 = x1 c - x2 s`, `y2 = x2 c + x1
// s` of q and k by the patch's `(c, s)` of pair j (`cs`: patch p, pair j at
// `2 (p HEAD/2 + j)`), each product and sum rounded on its own; v's pair is
// not turned. Both results go through the checked cast. The grid is one
// thread a pair of every head of q, k and v of every patch.
template <uint HEAD>
static inline void vit_rope_run(device const float * x,
                                device const float * cs,
                                device half * y,
                                constant VitRopeArgs & args,
                                device atomic_uint * faults,
                                uint i) {
    constexpr uint PAIRS = HEAD / 2u;
    const uint per_part = args.heads * PAIRS;
    const uint per_patch = 3u * per_part;
    if (i >= args.n * per_patch) {
        return;
    }
    const uint p = i / per_patch;
    const uint r = i - p * per_patch;
    const uint which = r / per_part;       // 0 query, 1 key, 2 value
    const uint s = r - which * per_part;
    const uint h = s / PAIRS;
    const uint j = s - h * PAIRS;
    const uint col = which * args.heads * HEAD + h * HEAD + j;
    const float x1 = x[(ulong)p * args.x_stride + col];
    const float x2 = x[(ulong)p * args.x_stride + col + PAIRS];
    float y1 = x1;
    float y2 = x2;
    if (which < 2u) {
        const float c = cs[2u * (p * PAIRS + j)];
        const float sn = cs[2u * (p * PAIRS + j) + 1u];
        const float a = x1 * c;
        const float b = x2 * sn;
        const float d = x2 * c;
        const float e = x1 * sn;
        y1 = a - b;
        y2 = d + e;
    }
    // The checked cast is a four-value one: the pair rides in two lanes, the
    // others zero (a zero is never a raise).
    const half4 out = gemm_half4(float4(y1, y2, 0.0f, 0.0f), faults, args.layer);
    device half * yr = y + (ulong)p * args.y_stride + col;
    yr[0] = out.x;
    yr[PAIRS] = out.y;
}

// Heads of 72 (the Qwen3-VL tower).
[[kernel, max_total_threads_per_threadgroup(256)]]
void vit_rope_convert(device const float * x [[buffer(0)]],
                      device const float * cs [[buffer(1)]],
                      device half * y [[buffer(2)]],
                      constant VitRopeArgs & args [[buffer(3)]],
                      device atomic_uint * faults [[buffer(4)]],
                      uint i [[thread_position_in_grid]]) {
    vit_rope_run<VIT_HEAD>(x, cs, y, args, faults, i);
}

// Heads of 64 (the Inkling 2 tower, its q and k rows permuted at load so the
// file's adjacent pairs are `(j, j + 32)`).
[[kernel, max_total_threads_per_threadgroup(256)]]
void vit_rope_convert_h64(device const float * x [[buffer(0)]],
                          device const float * cs [[buffer(1)]],
                          device half * y [[buffer(2)]],
                          constant VitRopeArgs & args [[buffer(3)]],
                          device atomic_uint * faults [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
    vit_rope_run<64u>(x, cs, y, args, faults, i);
}

// ----------------------------------------------------------------- positions

struct VitPosArgs {
    uint side;       // the table's side: side * side rows of dim values
    uint dim;
    uint n_y;        // the image's patch grid, both even
    uint n_x;
    uint y_stride;   // f32 elements between rows of y
    uint round_bf16; // 1: every value rounded to bf16 (the CUDA tower's rows)
};

static_assert(sizeof(VitPosArgs) == 24, "VitPosArgs is six words");

struct VitAxis {
    uint lo;
    uint hi;
    float d;
};

// One axis of ggml's bilinear resize with align-corners: the scale
// `(dst - 1) / (src - 1)` (`dst / src` when either is one wide), the source
// coordinate `i / scale`, its floor and the next, both clamped to the table,
// and the weight of the second.
static inline VitAxis vit_axis(uint i, uint dst, uint src) {
    float scale = (float)dst / (float)src;
    if (dst > 1u && src > 1u) {
        scale = (float)(dst - 1u) / (float)(src - 1u);
    }
    const float u = (float)i / scale;
    const int last = (int)src - 1;
    const int f = (int)floor(u);
    const int lo = max(0, min(f, last));
    const int hi = max(0, min(f + 1, last));
    VitAxis a;
    a.lo = (uint)lo;
    a.hi = (uint)hi;
    a.d = max(0.0f, min(u - (float)lo, 1.0f));
    return a;
}

// One axis of ggml's bilinear resize with half-pixel centres and no
// align-corners (`GGML_SCALE_MODE_BILINEAR` alone, the RADIO and Inkling 2
// towers' rule): the scale `dst / src`, the source coordinate `(i + 0.5) /
// scale - 0.5`, its floor and the next, both clamped to the table, and the
// weight of the second against the clamped floor.
static inline VitAxis vit_axis_half(uint i, uint dst, uint src) {
    const float scale = (float)dst / (float)src;
    const float u = ((float)i + 0.5f) / scale - 0.5f;
    const int last = (int)src - 1;
    const int f = (int)floor(u);
    const int lo = max(0, min(f, last));
    const int hi = max(0, min(f + 1, last));
    VitAxis a;
    a.lo = (uint)lo;
    a.hi = (uint)hi;
    a.d = max(0.0f, min(u - (float)lo, 1.0f));
    return a;
}

// bf16 by round-to-nearest-even, widened back to f32; a NaN stays NaN.
static inline float vit_round_bf16(float v) {
    uint b = as_type<uint>(v);
    if ((b & 0x7fffffffu) > 0x7f800000u) {
        return v;
    }
    b += 0x7fffu + ((b >> 16) & 1u);
    return as_type<float>(b & 0xffff0000u);
}

// A thread a value of the output: `n_y * n_x` rows of `dim`, the rows in the
// tower's merge order (merge groups of 2 x 2 patches in raster order, the
// patches of a group in raster order). `v = a (1-dx) (1-dy) + b dx (1-dy) +
// c (1-dx) dy + d dx dy`, each product left to right and the four terms added
// left to right, every op rounded on its own.
template <bool HALF>
static inline void vit_positions_run(device const float * table,
                                     device float * y,
                                     constant VitPosArgs & args,
                                     uint i) {
    const uint rows = args.n_y * args.n_x;
    if (i >= rows * args.dim) {
        return;
    }
    const uint m = i / args.dim;
    const uint c = i - m * args.dim;
    const uint groups_x = args.n_x / 2u;
    const uint g = m / 4u;
    const uint q = m - g * 4u;
    const uint py = 2u * (g / groups_x) + q / 2u;
    const uint px = 2u * (g % groups_x) + q % 2u;
    const VitAxis ay = HALF ? vit_axis_half(py, args.n_y, args.side) : vit_axis(py, args.n_y, args.side);
    const VitAxis ax = HALF ? vit_axis_half(px, args.n_x, args.side) : vit_axis(px, args.n_x, args.side);
    const ulong stride = (ulong)args.dim;
    const float a = table[((ulong)ay.lo * args.side + ax.lo) * stride + c];
    const float b = table[((ulong)ay.lo * args.side + ax.hi) * stride + c];
    const float cc = table[((ulong)ay.hi * args.side + ax.lo) * stride + c];
    const float d = table[((ulong)ay.hi * args.side + ax.hi) * stride + c];
    const float wx = ax.d;
    const float wy = ay.d;
    const float t0 = a * (1.0f - wx) * (1.0f - wy);
    const float t1 = b * wx * (1.0f - wy);
    const float t2 = cc * (1.0f - wx) * wy;
    const float t3 = d * wx * wy;
    const float v = t0 + t1 + t2 + t3;
    y[(ulong)m * args.y_stride + c] = args.round_bf16 != 0u ? vit_round_bf16(v) : v;
}

// Align-corners (the Qwen3-VL tower).
[[kernel, max_total_threads_per_threadgroup(256)]]
void vit_positions(device const float * table [[buffer(0)]],
                   device float * y [[buffer(1)]],
                   constant VitPosArgs & args [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    vit_positions_run<false>(table, y, args, i);
}

// Half-pixel centres (the Inkling 2 tower).
[[kernel, max_total_threads_per_threadgroup(256)]]
void vit_positions_half(device const float * table [[buffer(0)]],
                        device float * y [[buffer(1)]],
                        constant VitPosArgs & args [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    vit_positions_run<true>(table, y, args, i);
}
