// What every mat-vec of the quantized kernels shares on the activation side:
// the argument block, the RMS norm a mat-vec applies as it loads its input,
// and the SIMD groups in a mat-vec's threadgroup.
//
// The norm is not a pass of its own. Every SIMD group of a mat-vec loads the
// whole input vector once (each lane its own disjoint values), so the same
// loads give the sum of squares: the lane adds the squares of what it loaded,
// the SIMD group sums them, and the scale `1 / sqrt(mean + eps)` multiplies
// the finished dot product. The gain is applied to each value as it is
// loaded, the scale once at the end: the dot product is linear in the input,
// so `W . (x * gain * scale) == scale * (W . (x * gain))`.
//
// This file comes before the mat-vec files in the concatenated source; it
// needs the fault site's table and `raise` (fault.metal).

#pragma METAL fp contract(off)

// The argument block of a mat-vec, bound by value at slot 3.
struct MatvecArgs {
    uint  rows;     // output rows
    uint  nblocks;  // input columns / the type's block values
    uint  layer;    // the layer a raise is recorded in (BLOOMERY_LAYER_NONE for a direct launch)
    float eps;      // the norm's epsilon (read by the norm variants only)
};

static_assert(sizeof(MatvecArgs) == 16, "MatvecArgs is 16 bytes: the host packs four words");

// One segment of a segmented mat-vec: the rows of one tensor, and where they
// sit in the weights and in the output.
struct MatvecSeg {
    uint rows;         // the segment's output rows
    uint wblocks;      // the segment's first row's block offset in the weights
    uint out;          // the segment's first row's element offset in the output
    uint first_group;  // the first threadgroup of the segment
};

// The argument block of a segmented mat-vec, bound by value at slot 3.
struct SegArgs {
    uint nblocks;   // input columns / the type's block values
    uint layer;     // the layer a raise is recorded in
    float eps;      // the norm's epsilon
    uint nseg;      // how many segments the dispatch runs
    MatvecSeg segs[BLOOMERY_MATVEC_MAX_SEGMENTS];
};

static_assert(sizeof(SegArgs) == 16 + 16 * BLOOMERY_MATVEC_MAX_SEGMENTS,
              "SegArgs is the header's four words and the segments' tables");

// The SIMD groups in a mat-vec's threadgroup: a function constant, so the
// count is a value the compiler knows (two rows per SIMD group, so a
// threadgroup of eight owns sixteen rows) and each count is its own pipeline.
// The host sets it on every mat-vec pipeline; a function that uses a function
// constant has no pipeline without it.
constant uint BLOOMERY_MATVEC_SIMD_GROUPS [[function_constant(0)]];

// The scale a norm multiplies the input by, from the sum of squares of the
// whole input.
inline float rms_scale(float sum_squares, uint count, float eps)
{
    return rsqrt(sum_squares / float(count) + eps);
}

// Whether a norm's sum of squares and scale are usable: a non-finite value in
// the input, or a scale that is not finite and positive (a zero mean with a
// zero epsilon, or an infinite epsilon), is undefined input.
inline bool rms_usable(float sum_squares, float scale)
{
    return isfinite(sum_squares) && isfinite(scale) && scale > 0.0f;
}

// The RMS norm of a chunk of rows: y = (x · gain) · scale, scale =
// 1 / sqrt(mean(x²) + eps), one threadgroup a row. The decode has no norm of
// its own to compare with: each mat-vec norms as it loads, in its own lane
// order. The router's is the one that keeps the gained input as an f32 vector
// (its threadgroup copy), so this kernel is the router's: the same threads
// (the router's SIMD-group count), the same float4 each thread takes
// (f4 = tid + threads · i, in i order), the four squares of a float4 added
// left to right, the SIMD-group sum, the groups' shares added in group order,
// and the same `rms_scale`. The gained value x · gain is rounded before the
// scale multiplies, as the router's dot sees it, so a row of this kernel is
// the router's normed input bit for bit.
//
// A row whose sum of squares or scale is unusable (`rms_usable`: a non-finite
// input, a zero mean with a zero epsilon, an infinite epsilon) raises the norm
// site and is NaN, and the other rows are unaffected. A value that is not
// finite beyond that (a gain that is not finite, a product past the range)
// raises the norm site too and stays what it is.
//
// Output: f32 rows. `norm_rows_value` is the one place a row's value is final;
// a narrower operand arm converts from it.
//
// The sandwich residual is this norm with a different store: norm_add_rows
// runs the same sums and adds the row's value into the residual stream, y +=
// add · ((x · gain) · scale), in place (x is the sub-layer's output, y the
// stream). Its sums are norm_rows' in the same order, so the value added is
// the bits norm_rows writes; the multiply by `add` and the add each round
// once. A row the norm cannot take poisons the stream's row with NaN, as it
// poisons the plain norm's output. norm_rows itself is not touched by it: its
// program is the plain norm's alone.

#define NORM_ROWS_SG BLOOMERY_ROUTER_SG
#define NORM_ROWS_THREADS (BLOOMERY_ROUTER_LANES * BLOOMERY_ROUTER_SG)

// The argument block, bound by value: the columns, the layer a raise is
// recorded in, the epsilon, and the strides in floats between rows of the
// input and of the output.
struct NormRowsArgs {
    uint cols;
    uint layer;
    float eps;
    uint x_stride;
    uint y_stride;
};

static_assert(sizeof(NormRowsArgs) == 20, "NormRowsArgs is 20 bytes: the host packs five words");

// The sandwich entry's argument block: the norm's, then the residual's scale.
struct NormAddArgs {
    NormRowsArgs norm;
    float add;
};

static_assert(sizeof(NormAddArgs) == 24, "NormAddArgs is 24 bytes: the host packs six words");

inline float4 norm_rows_load4(device const float *p, uint f4)
{
    return *((device const float4 *)(p + f4 * 4u));
}

inline float4 norm_rows_value(float4 x, float4 gain, float scale)
{
    return (x * gain) * scale;
}

// The norm site, raised by a row the norm cannot take.
inline void norm_rows_raise(device atomic_uint *word, uint layer)
{
    raise(word, layer, BLOOMERY_FAULT_SITE_NORM_QUANT);
}

kernel void norm_rows(device const float *x [[buffer(0)]],
                      device const float *gain [[buffer(1)]],
                      device float *y [[buffer(2)]],
                      constant NormRowsArgs &args [[buffer(3)]],
                      device atomic_uint *faults [[buffer(4)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_sums[NORM_ROWS_SG];
    device const float *xr = x + row * args.x_stride;
    device float *yr = y + row * args.y_stride;
    const uint f4s = args.cols / 4u;

    float sum_sq = 0.f;
    for (uint f4 = tid; f4 < f4s; f4 += NORM_ROWS_THREADS) {
        float4 xv = norm_rows_load4(xr, f4);
        sum_sq += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) {
        tg_sums[sg] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.f;
    for (uint g = 0u; g < NORM_ROWS_SG; ++g) {
        total += tg_sums[g];
    }
    const float scale = rms_scale(total, args.cols, args.eps);

    if (!rms_usable(total, scale)) {
        if (tid == 0u) {
            norm_rows_raise(faults, args.layer);
        }
        for (uint f4 = tid; f4 < f4s; f4 += NORM_ROWS_THREADS) {
            *((device float4 *)(yr + f4 * 4u)) = float4(NAN);
        }
        return;
    }
    bool bad = false;
    for (uint f4 = tid; f4 < f4s; f4 += NORM_ROWS_THREADS) {
        float4 value = norm_rows_value(norm_rows_load4(xr, f4), norm_rows_load4(gain, f4), scale);
        bad = bad || !all(isfinite(value));
        *((device float4 *)(yr + f4 * 4u)) = value;
    }
    if (bad) {
        norm_rows_raise(faults, args.layer);
    }
}

// The sandwich residual: the norm's row, added into the residual stream, y +=
// add · value, in place. The sums are norm_rows' in the same order (the same
// loads, the same simd_sum, the groups' shares in group order, the same
// `rms_scale`), so `value` is the bits norm_rows writes; the sandwich clause
// holds the two equal. One row, `xr` the sub-layer's output and `yr` the
// stream's row. `xg`, when not null, also receives the stream's new row times
// `next_gain`, each product rounded once: the input of the launch after the
// join, which norm_add_next_kernel (matvec_q4k.metal) hands it normed.
inline void norm_add_row(device const float *xr,
                         device const float *gain,
                         device float *yr,
                         constant NormAddArgs &args,
                         device atomic_uint *faults,
                         device const float *next_gain,
                         device float *xg,
                         uint tid,
                         uint lane,
                         uint sg,
                         threadgroup float *tg_sums)
{
    const uint f4s = args.norm.cols / 4u;

    float sum_sq = 0.f;
    for (uint f4 = tid; f4 < f4s; f4 += NORM_ROWS_THREADS) {
        float4 xv = norm_rows_load4(xr, f4);
        sum_sq += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) {
        tg_sums[sg] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.f;
    for (uint g = 0u; g < NORM_ROWS_SG; ++g) {
        total += tg_sums[g];
    }
    const float scale = rms_scale(total, args.norm.cols, args.norm.eps);

    if (!rms_usable(total, scale)) {
        if (tid == 0u) {
            norm_rows_raise(faults, args.norm.layer);
        }
        for (uint f4 = tid; f4 < f4s; f4 += NORM_ROWS_THREADS) {
            *((device float4 *)(yr + f4 * 4u)) = float4(NAN);
            if (xg != nullptr) {
                *((device float4 *)(xg + f4 * 4u)) = float4(NAN);
            }
        }
        return;
    }
    bool bad = false;
    for (uint f4 = tid; f4 < f4s; f4 += NORM_ROWS_THREADS) {
        float4 value = norm_rows_value(norm_rows_load4(xr, f4), norm_rows_load4(gain, f4), scale);
        bad = bad || !all(isfinite(value));
        const float4 joined = norm_rows_load4(yr, f4) + args.add * value;
        *((device float4 *)(yr + f4 * 4u)) = joined;
        if (xg != nullptr) {
            *((device float4 *)(xg + f4 * 4u)) = joined * norm_rows_load4(next_gain, f4);
        }
    }
    if (bad) {
        norm_rows_raise(faults, args.norm.layer);
    }
}

kernel void norm_add_rows(device const float *x [[buffer(0)]],
                          device const float *gain [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          constant NormAddArgs &args [[buffer(3)]],
                          device atomic_uint *faults [[buffer(4)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_sums[NORM_ROWS_SG];
    norm_add_row(x + row * args.norm.x_stride, gain, y + row * args.norm.y_stride, args, faults,
                 nullptr, nullptr, tid, lane, sg, tg_sums);
}

// The MTP draft's input join, one threadgroup: the two halves of the fusion
// projection's input, `y = [ (e · ge) · s_e | (h' · gh) · s_h ]`, `e` the
// embedding row of the draft's token and `h'` the hidden row of the position
// before it, each half normed by its own gain. With `post` set the hidden row
// is first normed by the target's output norm, `h' = (h · go) · s_o`; with
// it clear `h' = h`. Every sum is `norm_rows`' (the same float4s a thread, the
// same SIMD-group sum, the groups' shares in group order, the same
// `rms_scale`), and `h'` is the f32 value `norm_rows` would have written, so
// the join is the bits of the norms it replaces launched one after the other.
// The `post` hidden row is held in the output's second half until its own
// norm reads it: a thread reads only the float4s it wrote.
//
// A half whose sum or scale is unusable (`rms_usable`) raises the norm site
// and is NaN; the other half is unaffected.
struct MtpJoinArgs {
    uint cols;
    uint layer;
    float eps;
    uint post;
};

static_assert(sizeof(MtpJoinArgs) == 16, "MtpJoinArgs is 16 bytes: the host packs four words");

// The sum of squares of `cols / 4` float4s at `p`, `norm_rows`' order.
inline float mtp_join_sum(device const float *p,
                          uint f4s,
                          uint tid,
                          uint lane,
                          uint sg,
                          threadgroup float *tg_sums)
{
    float sum_sq = 0.f;
    for (uint f4 = tid; f4 < f4s; f4 += NORM_ROWS_THREADS) {
        float4 xv = norm_rows_load4(p, f4);
        sum_sq += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) {
        tg_sums[sg] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.f;
    for (uint g = 0u; g < NORM_ROWS_SG; ++g) {
        total += tg_sums[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

kernel void mtp_join(device const float *emb [[buffer(0)]],
                     device const float *hid [[buffer(1)]],
                     device const float *gain_e [[buffer(2)]],
                     device const float *gain_h [[buffer(3)]],
                     device const float *gain_o [[buffer(4)]],
                     device float *y [[buffer(5)]],
                     constant MtpJoinArgs &args [[buffer(6)]],
                     device atomic_uint *faults [[buffer(7)]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_sums[NORM_ROWS_SG];
    const uint f4s = args.cols / 4u;
    device float *ye = y;
    device float *yh = y + args.cols;

    const float total_e = mtp_join_sum(emb, f4s, tid, lane, sg, tg_sums);
    const float scale_e = rms_scale(total_e, args.cols, args.eps);
    const bool ok_e = rms_usable(total_e, scale_e);

    bool ok_o = true;
    float total_h;
    if (args.post != 0u) {
        const float total_o = mtp_join_sum(hid, f4s, tid, lane, sg, tg_sums);
        const float scale_o = rms_scale(total_o, args.cols, args.eps);
        ok_o = rms_usable(total_o, scale_o);
        for (uint f4 = tid; f4 < f4s; f4 += NORM_ROWS_THREADS) {
            *((device float4 *)(yh + f4 * 4u)) =
                ok_o ? norm_rows_value(norm_rows_load4(hid, f4), norm_rows_load4(gain_o, f4), scale_o)
                     : float4(NAN);
        }
        total_h = mtp_join_sum(yh, f4s, tid, lane, sg, tg_sums);
    } else {
        total_h = mtp_join_sum(hid, f4s, tid, lane, sg, tg_sums);
    }
    const float scale_h = rms_scale(total_h, args.cols, args.eps);
    const bool ok_h = rms_usable(total_h, scale_h);

    bool bad = !ok_e || !ok_h || !ok_o;
    for (uint f4 = tid; f4 < f4s; f4 += NORM_ROWS_THREADS) {
        const float4 value_e =
            ok_e ? norm_rows_value(norm_rows_load4(emb, f4), norm_rows_load4(gain_e, f4), scale_e)
                 : float4(NAN);
        const float4 held = (args.post != 0u) ? norm_rows_load4(yh, f4) : norm_rows_load4(hid, f4);
        const float4 value_h =
            ok_h ? norm_rows_value(held, norm_rows_load4(gain_h, f4), scale_h) : float4(NAN);
        bad = bad || !all(isfinite(value_e)) || !all(isfinite(value_h));
        *((device float4 *)(ye + f4 * 4u)) = value_e;
        *((device float4 *)(yh + f4 * 4u)) = value_h;
    }
    if (bad) {
        norm_rows_raise(faults, args.layer);
    }
}

struct MtpPackStreamsArgs {
    uint cols;
    uint streams;
    uint rows;
    uint layer;
    float eps;
};

static_assert(sizeof(MtpPackStreamsArgs) == 20, "MtpPackStreamsArgs is 5 words");

// Multi-stream MTP input pack (`qwen4exp`): one threadgroup per row `t` (`0..rows`).
// Norms `emb[t]` over `cols` with `gain_e` and `hid[t]` over all `streams * cols`
// with `gain_h`, then packs `[e_norm | h_norm[s]]` at `(t * streams + s) * (2 * cols)`.
kernel void mtp_pack_streams(device const float *emb [[buffer(0)]],
                             device const float *hid [[buffer(1)]],
                             device const float *gain_e [[buffer(2)]],
                             device const float *gain_h [[buffer(3)]],
                             device float *y [[buffer(4)]],
                             constant MtpPackStreamsArgs &args [[buffer(5)]],
                             device atomic_uint *faults [[buffer(6)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= args.rows) {
        return;
    }
    threadgroup float tg_sums[NORM_ROWS_SG];
    const uint cols = args.cols;
    const uint streams = args.streams;
    const uint wide = streams * cols;
    const uint f4s_e = cols / 4u;
    const uint f4s_h = wide / 4u;
    device const float *erow = emb + (ulong)row * (ulong)cols;
    device const float *hrow = hid + (ulong)row * (ulong)wide;

    const float total_e = mtp_join_sum(erow, f4s_e, tid, lane, sg, tg_sums);
    const float scale_e = rms_scale(total_e, cols, args.eps);
    const bool ok_e = rms_usable(total_e, scale_e);

    const float total_h = mtp_join_sum(hrow, f4s_h, tid, lane, sg, tg_sums);
    const float scale_h = rms_scale(total_h, wide, args.eps);
    const bool ok_h = rms_usable(total_h, scale_h);

    bool bad = !ok_e || !ok_h;
    const ulong pitch = (ulong)(2u * cols);
    const ulong row_out = (ulong)row * (ulong)streams * pitch;
    for (uint f4 = tid; f4 < f4s_e; f4 += NORM_ROWS_THREADS) {
        const float4 ve =
            ok_e ? norm_rows_value(norm_rows_load4(erow, f4), norm_rows_load4(gain_e, f4), scale_e)
                 : float4(NAN);
        bad = bad || !all(isfinite(ve));
        for (uint s = 0u; s < streams; ++s) {
            const uint hf4 = s * f4s_e + f4;
            const float4 vh =
                ok_h ? norm_rows_value(norm_rows_load4(hrow, hf4), norm_rows_load4(gain_h, hf4), scale_h)
                     : float4(NAN);
            bad = bad || !all(isfinite(vh));
            device float *dst = y + row_out + (ulong)s * pitch;
            *((device float4 *)(dst + (ulong)f4 * 4u)) = ve;
            *((device float4 *)(dst + (ulong)cols + (ulong)f4 * 4u)) = vh;
        }
    }
    if (bad) {
        norm_rows_raise(faults, args.layer);
    }
}
