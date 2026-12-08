//! Forward pass encoding for Qwen4 (`qwen4exp`) on Metal: both single-token
//! decode (`m = 1`) and batched prefill (`1..=PASS_ROWS`).

use bloomery_device::fault::LAYER_HEAD;
use bloomery_device::{Buffer, DeviceError, Elem, Elems, Window, WindowMut};

use super::arena::{
    Arena, GdnBufs, HcBufs, MixerBufs, MoeBufs, PleBufs, ProjBuf, QsaBufs, Scratch, VerifyBufs,
};
use super::check::{Checked, EmbedKind, PASS_ROWS, STREAMS, VERIFY_ROWS};
use super::session::{SessionError, refuse};
use crate::buffer::MetalBuffer;
use crate::device::MetalDevice;
use crate::encode::{ComputeEncoder, EncodeCount};
use crate::fault::MetalFaultWord;
use crate::kernels::router::RouterPlainParams;
use crate::kernels::{
    AttentionSelRowsParams, AttnCache, CombineParams, DeltaParams, DeltaRowStrides,
    DeltaRowsParams, EmbedParams, F32GemmParams, FoldParams, GemmMode, GemmParams, GemmX,
    GemmXParams, HEAD_SIMD_GROUPS, HcCombineParams, HcLoParams, HcMixParams, HcNormMode,
    HcNormParams, HeadMap, HeadNormRowsParams, HeadParams, Kernels, LoadNorm, MatvecParams, Mode,
    Operand, PairParams, PleConvParams, PleGateParams, QSA_DIM, QSA_HEADS, QsaAppendParams,
    QsaPoolParams, QsaScoreParams, QsaTopkParams, Quant, RouteSelectParams, RouteTableParams,
    RoutedKind, RoutedParams, SharedPlan, route_tiles,
};
use crate::session::media::Splice;
use crate::stream::MetalStream;

pub(super) fn all<T: Elem>(b: &MetalBuffer<T>) -> Result<Window<'_, T, MetalDevice>, DeviceError> {
    b.window(Elems(0), b.len())
}

pub(super) fn win<T: Elem>(
    b: &MetalBuffer<T>,
    at: usize,
    len: usize,
) -> Result<Window<'_, T, MetalDevice>, DeviceError> {
    b.window(Elems(at), Elems(len))
}

pub(super) fn win_mut<T: Elem>(
    b: &mut MetalBuffer<T>,
    at: usize,
    len: usize,
) -> Result<WindowMut<'_, T, MetalDevice>, DeviceError> {
    b.window_mut(Elems(at), Elems(len))
}

/// Cast `x` (`m * cols` f32s) into `gemm_f16` once for a group of projections
/// sharing the same input matrix when `m > 1`. `k.gemm_x` emits the barrier
/// between the cast and the following GEMM dispatches.
#[allow(clippy::too_many_arguments)]
fn cast_proj_x<'w>(
    enc: &mut ComputeEncoder<'_>,
    k: &Kernels,
    x: &'w MetalBuffer<f32>,
    cols: usize,
    m: usize,
    gemm_f16: &'w mut MetalBuffer<u16>,
    fault: &'w MetalFaultWord,
    layer: u32,
) -> Result<Option<GemmX<'w>>, SessionError> {
    if m <= 1 {
        return Ok(None);
    }
    Ok(Some(k.gemm_x(
        enc,
        GemmXParams {
            x: win(x, 0, m * cols)?,
            x_stride: cols,
            cols,
            acts: m,
            operand: Operand::F16,
            half: gemm_f16,
            fault,
            layer,
        },
    )?))
}

/// Encode `y[0..m, 0..proj.rows] = W * x[0..m, 0..proj.cols]`, reusing an
/// already-cast `gx` when multiple projections share `x` at `m > 1`.
#[allow(clippy::too_many_arguments)]
fn encode_proj_with_x(
    enc: &mut ComputeEncoder<'_>,
    k: &Kernels,
    proj: &ProjBuf,
    x: &MetalBuffer<f32>,
    gx: Option<GemmX<'_>>,
    y: &mut MetalBuffer<f32>,
    y_stride: usize,
    m: usize,
    fault: &MetalFaultWord,
    layer: u32,
) -> Result<(), SessionError> {
    if proj.quant == Quant::F32 {
        let w_f32 = proj
            .data
            .window(Elems(0), Elems(proj.rows * proj.cols * 4))?
            .cast::<f32>()?;
        let stride = if m == 1 {
            proj.rows.next_multiple_of(4)
        } else {
            y_stride
        };
        k.gemm_f32(
            enc,
            F32GemmParams {
                rows: proj.rows,
                cols: proj.cols,
                acts: m,
                weights: w_f32,
                x: win(x, 0, m * proj.cols)?,
                x_stride: proj.cols,
                y: win_mut(y, 0, m * stride)?,
                y_stride: stride,
                fault,
                layer,
            },
        )?;
    } else if m == 1 {
        k.matvec(
            enc,
            MatvecParams {
                quant: proj.quant,
                rows: proj.rows,
                cols: proj.cols,
                weights: all(&proj.data)?,
                x: win(x, 0, proj.cols)?,
                y: win_mut(y, 0, proj.rows)?,
                mode: Mode::Store,
            },
        )?;
    } else {
        let gx = gx.ok_or_else(|| refuse("encode_proj_with_x missing pre-cast gemm_x"))?;
        k.gemm(
            enc,
            GemmParams {
                quant: proj.quant,
                rows: proj.rows,
                cols: proj.cols,
                acts: m,
                weights: all(&proj.data)?,
                x: gx,
                y: win_mut(y, 0, m * y_stride)?,
                y_stride,
                mode: GemmMode::Store,
                operand: Operand::F16,
                fault,
                layer,
            },
        )?;
    }
    Ok(())
}

/// Encode `y[0..m, 0..proj.rows] = W * x[0..m, 0..proj.cols]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_proj(
    enc: &mut ComputeEncoder<'_>,
    k: &Kernels,
    proj: &ProjBuf,
    x: &MetalBuffer<f32>,
    y: &mut MetalBuffer<f32>,
    y_stride: usize,
    m: usize,
    _one_scale: &MetalBuffer<f32>,
    gemm_f16: &mut MetalBuffer<u16>,
    fault: &MetalFaultWord,
    layer: u32,
) -> Result<(), SessionError> {
    let gx = if proj.quant != Quant::F32 {
        cast_proj_x(enc, k, x, proj.cols, m, gemm_f16, fault, layer)?
    } else {
        None
    };
    encode_proj_with_x(enc, k, proj, x, gx, y, y_stride, m, fault, layer)
}

/// Encode HC down (+ optional inject) -> lo -> up -> mix.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_hc_body(
    enc: &mut ComputeEncoder<'_>,
    k: &Kernels,
    c: &Checked,
    hc: &HcBufs,
    s: &mut Scratch,
    m: usize,
    layer: u32,
) -> Result<(), SessionError> {
    let r = c.hc_rank;
    let wide = c.wide;
    let has_inj = hc.down_inject.is_some() || hc.inject.is_some();

    if let Some(di) = &hc.down_inject {
        let stride = r + STREAMS;
        encode_proj(
            enc,
            k,
            di,
            &s.xn,
            &mut s.hc_down,
            stride,
            m,
            &s.one_scale,
            &mut s.gemm_f16,
            &s.fault,
            layer,
        )?;
        enc.memory_barrier();
        k.hc_gated_lo(
            enc,
            HcLoParams {
                rank: r,
                streams: STREAMS,
                m,
                down_stride: stride,
                inj_stride: stride,
                down_raw: win(&s.hc_down, 0, m * stride)?,
                inj_raw: Some(win(&s.hc_down, r, m * stride - r)?),
                lo: win_mut(&mut s.hc_lo, 0, m * r)?,
                wgt: Some(win_mut(&mut s.hc_wgt, 0, m * STREAMS)?),
                layer,
                fault: &s.fault,
            },
        )?;
    } else {
        let down = hc
            .down
            .as_ref()
            .ok_or_else(|| refuse("HC missing down projection"))?;
        let needs_cast =
            down.quant != Quant::F32 || hc.inject.as_ref().is_some_and(|p| p.quant != Quant::F32);
        let gx = if needs_cast {
            cast_proj_x(
                enc,
                k,
                &s.xn,
                down.cols,
                m,
                &mut s.gemm_f16,
                &s.fault,
                layer,
            )?
        } else {
            None
        };
        encode_proj_with_x(
            enc,
            k,
            down,
            &s.xn,
            gx,
            &mut s.hc_down,
            r,
            m,
            &s.fault,
            layer,
        )?;
        if let Some(inj) = &hc.inject {
            encode_proj_with_x(
                enc,
                k,
                inj,
                &s.xn,
                gx,
                &mut s.hc_inj,
                STREAMS,
                m,
                &s.fault,
                layer,
            )?;
        }
        enc.memory_barrier();
        k.hc_gated_lo(
            enc,
            HcLoParams {
                rank: r,
                streams: STREAMS,
                m,
                down_stride: r,
                inj_stride: STREAMS,
                down_raw: win(&s.hc_down, 0, m * r)?,
                inj_raw: if has_inj {
                    Some(win(&s.hc_inj, 0, m * STREAMS)?)
                } else {
                    None
                },
                lo: win_mut(&mut s.hc_lo, 0, m * r)?,
                wgt: if has_inj {
                    Some(win_mut(&mut s.hc_wgt, 0, m * STREAMS)?)
                } else {
                    None
                },
                layer,
                fault: &s.fault,
            },
        )?;
    }
    enc.memory_barrier();

    encode_proj(
        enc,
        k,
        &hc.up,
        &s.hc_lo,
        &mut s.hc_g,
        wide,
        m,
        &s.one_scale,
        &mut s.gemm_f16,
        &s.fault,
        layer,
    )?;
    enc.memory_barrier();

    k.hc_gated_mix(
        enc,
        HcMixParams {
            hidden: c.hidden,
            streams: STREAMS,
            m,
            xn: win(&s.xn, 0, m * wide)?,
            g: win(&s.hc_g, 0, m * wide)?,
            mixed: win_mut(&mut s.mixed, 0, m * c.hidden)?,
            layer,
            fault: &s.fault,
        },
    )?;
    enc.memory_barrier();
    Ok(())
}

/// Encode PLE site at `ple_layer`. Reads `s.res[cur]`, writes `s.res[1 - cur]`.
#[allow(clippy::too_many_arguments)]
fn encode_ple(
    enc: &mut ComputeEncoder<'_>,
    k: &Kernels,
    c: &Checked,
    ple: &PleBufs,
    ple_ring: &mut MetalBuffer<f32>,
    s: &mut Scratch,
    cur: usize,
    m: usize,
    pos0: u32,
    layer: u32,
) -> Result<(), SessionError> {
    let wide = c.wide;
    let h = c.hidden;
    let gx = if ple.key.quant != Quant::F32 || ple.value.quant != Quant::F32 {
        cast_proj_x(
            enc,
            k,
            &s.ple_e,
            ple.key.cols,
            m,
            &mut s.gemm_f16,
            &s.fault,
            layer,
        )?
    } else {
        None
    };
    encode_proj_with_x(
        enc,
        k,
        &ple.key,
        &s.ple_e,
        gx,
        &mut s.ple_key,
        wide,
        m,
        &s.fault,
        layer,
    )?;
    encode_proj_with_x(
        enc,
        k,
        &ple.value,
        &s.ple_e,
        gx,
        &mut s.ple_val,
        h,
        m,
        &s.fault,
        layer,
    )?;
    enc.memory_barrier();

    k.ple_gate(
        enc,
        PleGateParams {
            hidden: h,
            streams: STREAMS,
            m,
            key: win(&s.ple_key, 0, m * wide)?,
            value: win(&s.ple_val, 0, m * h)?,
            x: win(&s.res[cur], 0, m * wide)?,
            key_gain: all(&ple.norm_key)?,
            q_gain: all(&ple.norm_query)?,
            conv_gain: all(&ple.norm_conv)?,
            gv: win_mut(&mut s.ple_gv, 0, m * wide)?,
            ngv: win_mut(&mut s.ple_ngv, 0, m * wide)?,
            eps: c.eps,
            layer,
            fault: &s.fault,
        },
    )?;
    enc.memory_barrier();

    let (res_in, res_out) = if cur == 0 {
        let (r0, r1) = s.res.split_at_mut(1);
        (&r0[0], &mut r1[0])
    } else {
        let (r0, r1) = s.res.split_at_mut(1);
        (&r1[0], &mut r0[0])
    };
    k.ple_conv(
        enc,
        PleConvParams {
            channels: wide,
            m,
            pos0,
            x: win(res_in, 0, m * wide)?,
            gv: win(&s.ple_gv, 0, m * wide)?,
            ngv: win(&s.ple_ngv, 0, m * wide)?,
            conv_w: all(&ple.conv1d)?,
            ring: all_mut(ple_ring)?,
            out: win_mut(res_out, 0, m * wide)?,
            layer,
            fault: &s.fault,
        },
    )?;
    enc.memory_barrier();
    Ok(())
}

pub(super) fn all_mut<T: Elem>(
    b: &mut MetalBuffer<T>,
) -> Result<WindowMut<'_, T, MetalDevice>, DeviceError> {
    let len = b.len();
    b.window_mut(Elems(0), len)
}

/// Encode GDN mixer (`m = 1` or `m > 1`). Writes `s.y`.
/// When `verify_ring` is `Some((ring_state, lane_words))`, copies `g.state` into
/// lane 0 of `ring_state` and runs `delta_rows_ring` so row `r`'s end state lands
/// in lane `(r + 1) % VERIFY_ROWS` (leaving `g.state` untouched until commit).
#[allow(clippy::too_many_arguments)]
fn encode_gdn(
    enc: &mut ComputeEncoder<'_>,
    k: &Kernels,
    c: &Checked,
    g: &mut GdnBufs,
    s: &mut Scratch,
    m: usize,
    pos0: u32,
    layer: u32,
    verify_ring: Option<(&mut MetalBuffer<f32>, &MetalBuffer<u32>)>,
) -> Result<(), SessionError> {
    let ch = c.gdn_channels();
    let v_dim = c.gdn_v_dim();
    let qkv_z_stride = ch + v_dim;
    let ba_stride = 2 * c.gdn_n_v;
    let partials_stride = k.geom().delta.partials_stride;

    let merged_qkv = g.qkv_gate.is_some();
    let merged_ba = g.beta_alpha.is_some();
    let needs_cast = [
        g.qkv_gate.as_ref(),
        g.qkv.as_ref(),
        g.gate.as_ref(),
        g.beta_alpha.as_ref(),
        g.beta.as_ref(),
        g.alpha.as_ref(),
    ]
    .into_iter()
    .flatten()
    .any(|p| p.quant != Quant::F32);
    let gx = if needs_cast {
        cast_proj_x(
            enc,
            k,
            &s.mixed,
            c.hidden,
            m,
            &mut s.gemm_f16,
            &s.fault,
            layer,
        )?
    } else {
        None
    };
    if let Some(qg) = &g.qkv_gate {
        encode_proj_with_x(
            enc,
            k,
            qg,
            &s.mixed,
            gx,
            &mut s.gdn_qkv_z,
            qkv_z_stride,
            m,
            &s.fault,
            layer,
        )?;
    } else {
        let qkv = g.qkv.as_ref().ok_or_else(|| refuse("GDN missing qkv"))?;
        let gate = g.gate.as_ref().ok_or_else(|| refuse("GDN missing gate"))?;
        encode_proj_with_x(
            enc,
            k,
            qkv,
            &s.mixed,
            gx,
            &mut s.gdn_qkv,
            ch,
            m,
            &s.fault,
            layer,
        )?;
        encode_proj_with_x(
            enc,
            k,
            gate,
            &s.mixed,
            gx,
            &mut s.gdn_z,
            v_dim,
            m,
            &s.fault,
            layer,
        )?;
    }

    if let Some(ba) = &g.beta_alpha {
        encode_proj_with_x(
            enc,
            k,
            ba,
            &s.mixed,
            gx,
            &mut s.gdn_ba,
            ba_stride,
            m,
            &s.fault,
            layer,
        )?;
    } else {
        let beta = g.beta.as_ref().ok_or_else(|| refuse("GDN missing beta"))?;
        let alpha = g
            .alpha
            .as_ref()
            .ok_or_else(|| refuse("GDN missing alpha"))?;
        encode_proj_with_x(
            enc,
            k,
            beta,
            &s.mixed,
            gx,
            &mut s.gdn_beta,
            c.gdn_n_v,
            m,
            &s.fault,
            layer,
        )?;
        encode_proj_with_x(
            enc,
            k,
            alpha,
            &s.mixed,
            gx,
            &mut s.gdn_alpha,
            c.gdn_n_v,
            m,
            &s.fault,
            layer,
        )?;
    }
    enc.memory_barrier();

    if m == 1 {
        let pos_arr = [pos0];
        let (x_win, z_win) = if merged_qkv {
            (win(&s.gdn_qkv_z, 0, ch)?, win(&s.gdn_qkv_z, ch, v_dim)?)
        } else {
            (win(&s.gdn_qkv, 0, ch)?, win(&s.gdn_z, 0, v_dim)?)
        };
        let (b_win, a_win) = if merged_ba {
            (
                win(&s.gdn_ba, 0, c.gdn_n_v)?,
                win(&s.gdn_ba, c.gdn_n_v, c.gdn_n_v)?,
            )
        } else {
            (
                win(&s.gdn_beta, 0, c.gdn_n_v)?,
                win(&s.gdn_alpha, 0, c.gdn_n_v)?,
            )
        };
        k.delta(
            enc,
            DeltaParams {
                x: x_win,
                conv_w: all(&g.conv1d)?,
                b_raw: b_win,
                a_raw: a_win,
                dt_bias: all(&g.dt_bias)?,
                ssm_a: all(&g.ssm_a)?,
                z: z_win,
                norm_w: all(&g.norm)?,
                lane: win(&s.lane_zero, 0, 1)?,
                state: all_mut(&mut g.state)?,
                ring: all_mut(&mut g.ring)?,
                partials: win_mut(&mut s.gdn_partials, 0, partials_stride)?,
                g: win_mut(&mut s.gdn_g, 0, v_dim)?,
                faults: &s.fault,
                n_v: c.gdn_n_v,
                head: c.gdn_head,
                taps: c.gdn_conv_taps,
                n_k: c.gdn_n_k,
                map: HeadMap::Tiled,
                lanes: 1,
                lane_at: 0,
                lane_to: 0,
                layer,
                pos: &pos_arr,
                eps: c.eps,
            },
        )?;
    } else {
        let (x_win, z_win, x_stride, z_stride) = if merged_qkv {
            (
                win(&s.gdn_qkv_z, 0, m * qkv_z_stride)?,
                win(&s.gdn_qkv_z, ch, m * qkv_z_stride - ch)?,
                qkv_z_stride,
                qkv_z_stride,
            )
        } else {
            (
                win(&s.gdn_qkv, 0, m * ch)?,
                win(&s.gdn_z, 0, m * v_dim)?,
                ch,
                v_dim,
            )
        };
        let (b_win, a_win, b_stride, a_stride) = if merged_ba {
            (
                win(&s.gdn_ba, 0, m * ba_stride)?,
                win(&s.gdn_ba, c.gdn_n_v, m * ba_stride - c.gdn_n_v)?,
                ba_stride,
                ba_stride,
            )
        } else {
            (
                win(&s.gdn_beta, 0, m * c.gdn_n_v)?,
                win(&s.gdn_alpha, 0, m * c.gdn_n_v)?,
                c.gdn_n_v,
                c.gdn_n_v,
            )
        };
        let prep_row = k
            .geom()
            .delta
            .prepared_elems(c.gdn_n_k)
            .ok_or_else(|| refuse("delta prep layout"))?;
        if let Some((ring_state, lane_words)) = verify_ring {
            let state_elems = c.gdn_n_v * c.gdn_head * c.gdn_head;
            k.copy_f32(enc, all(&g.state)?, win_mut(ring_state, 0, state_elems)?)?;
            enc.memory_barrier();
            k.delta_rows_ring(
                enc,
                DeltaRowsParams {
                    x: x_win,
                    conv_w: all(&g.conv1d)?,
                    b_raw: b_win,
                    a_raw: a_win,
                    dt_bias: all(&g.dt_bias)?,
                    ssm_a: all(&g.ssm_a)?,
                    z: z_win,
                    norm_w: all(&g.norm)?,
                    lane: all(lane_words)?,
                    state: all_mut(ring_state)?,
                    ring: all_mut(&mut g.ring)?,
                    partials: win_mut(&mut s.gdn_partials, 0, m * partials_stride)?,
                    g: win_mut(&mut s.gdn_g, 0, m * v_dim)?,
                    prep: win_mut(&mut s.gdn_prep, 0, m * prep_row)?,
                    faults: &s.fault,
                    n_v: c.gdn_n_v,
                    head: c.gdn_head,
                    taps: c.gdn_conv_taps,
                    n_k: c.gdn_n_k,
                    map: HeadMap::Tiled,
                    lanes: VERIFY_ROWS,
                    lane_at: 0,
                    lane_to: m % VERIFY_ROWS,
                    layer,
                    rows: m,
                    pos: pos0,
                    strides: DeltaRowStrides {
                        x: x_stride,
                        z: z_stride,
                        b: b_stride,
                        a: a_stride,
                        g: v_dim,
                        partials: partials_stride,
                    },
                    eps: c.eps,
                    snaps: None,
                },
            )?;
        } else {
            k.delta_rows(
                enc,
                DeltaRowsParams {
                    x: x_win,
                    conv_w: all(&g.conv1d)?,
                    b_raw: b_win,
                    a_raw: a_win,
                    dt_bias: all(&g.dt_bias)?,
                    ssm_a: all(&g.ssm_a)?,
                    z: z_win,
                    norm_w: all(&g.norm)?,
                    lane: win(&s.lane_zero, 0, 1)?,
                    state: all_mut(&mut g.state)?,
                    ring: all_mut(&mut g.ring)?,
                    partials: win_mut(&mut s.gdn_partials, 0, m * partials_stride)?,
                    g: win_mut(&mut s.gdn_g, 0, m * v_dim)?,
                    prep: win_mut(&mut s.gdn_prep, 0, m * prep_row)?,
                    faults: &s.fault,
                    n_v: c.gdn_n_v,
                    head: c.gdn_head,
                    taps: c.gdn_conv_taps,
                    n_k: c.gdn_n_k,
                    map: HeadMap::Tiled,
                    lanes: 1,
                    lane_at: 0,
                    lane_to: 0,
                    layer,
                    rows: m,
                    pos: pos0,
                    strides: DeltaRowStrides {
                        x: x_stride,
                        z: z_stride,
                        b: b_stride,
                        a: a_stride,
                        g: v_dim,
                        partials: partials_stride,
                    },
                    eps: c.eps,
                    snaps: None,
                },
            )?;
        }
    }
    enc.memory_barrier();

    k.headnorm_rows(
        enc,
        HeadNormRowsParams {
            rows: m,
            g: win_mut(&mut s.gdn_g, 0, m * v_dim)?,
            g_stride: v_dim,
            partials: win(&s.gdn_partials, 0, m * partials_stride)?,
            partials_stride,
            eps: c.eps,
            fault: &s.fault,
            layer,
        },
    )?;
    enc.memory_barrier();

    encode_proj(
        enc,
        k,
        &g.out,
        &s.gdn_g,
        &mut s.y,
        c.hidden,
        m,
        &s.one_scale,
        &mut s.gemm_f16,
        &s.fault,
        layer,
    )?;
    enc.memory_barrier();
    Ok(())
}

/// Encode QSA selecting-attention mixer (`m = 1` or `m > 1`). Writes `s.y`.
#[allow(clippy::too_many_arguments)]
fn encode_qsa(
    enc: &mut ComputeEncoder<'_>,
    k: &Kernels,
    c: &Checked,
    q: &mut QsaBufs,
    rope: &MetalBuffer<f32>,
    s: &mut Scratch,
    m: usize,
    pos0: u32,
    layer: u32,
) -> Result<(), SessionError> {
    let q_stride = c.n_head * c.head_dim * 2;
    let kv_stride = c.n_kv * c.head_dim;
    let out_stride = c.n_head * c.head_dim;

    let needs_cast = [&q.q, &q.k, &q.v, &q.idx_q, &q.idx_k]
        .into_iter()
        .any(|p| p.quant != Quant::F32);
    let gx = if needs_cast {
        cast_proj_x(
            enc,
            k,
            &s.mixed,
            c.hidden,
            m,
            &mut s.gemm_f16,
            &s.fault,
            layer,
        )?
    } else {
        None
    };
    encode_proj_with_x(
        enc,
        k,
        &q.q,
        &s.mixed,
        gx,
        &mut s.qsa_q,
        q_stride,
        m,
        &s.fault,
        layer,
    )?;
    encode_proj_with_x(
        enc,
        k,
        &q.k,
        &s.mixed,
        gx,
        &mut s.qsa_k,
        kv_stride,
        m,
        &s.fault,
        layer,
    )?;
    encode_proj_with_x(
        enc,
        k,
        &q.v,
        &s.mixed,
        gx,
        &mut s.qsa_v,
        kv_stride,
        m,
        &s.fault,
        layer,
    )?;
    encode_proj_with_x(
        enc,
        k,
        &q.idx_q,
        &s.mixed,
        gx,
        &mut s.qsa_idx_q,
        QSA_HEADS * QSA_DIM,
        m,
        &s.fault,
        layer,
    )?;
    encode_proj_with_x(
        enc,
        k,
        &q.idx_k,
        &s.mixed,
        gx,
        &mut s.qsa_idx_k,
        QSA_DIM,
        m,
        &s.fault,
        layer,
    )?;
    enc.memory_barrier();

    k.qsa_pool(
        enc,
        QsaPoolParams {
            m,
            pos0,
            ctx: c.ctx,
            raw_k: win(&s.qsa_idx_k, 0, m * QSA_DIM)?,
            ring: all(&q.idx_ring)?,
            k_gain: all(&q.idx_k_norm)?,
            rope: all(rope)?,
            pooled_k: all_mut(&mut q.pooled_k)?,
            eps: c.eps,
            layer,
            fault: &s.fault,
        },
    )?;
    enc.memory_barrier();

    k.qsa_key_append(
        enc,
        QsaAppendParams {
            m,
            pos0,
            raw_k: win(&s.qsa_idx_k, 0, m * QSA_DIM)?,
            ring: all_mut(&mut q.idx_ring)?,
            layer,
            fault: &s.fault,
        },
    )?;
    k.qsa_score(
        enc,
        QsaScoreParams {
            m,
            pos0,
            ctx: c.ctx,
            kept: c.qsa_kept,
            score_stride: s.qsa_score_stride,
            raw_q: win(&s.qsa_idx_q, 0, m * QSA_HEADS * QSA_DIM)?,
            q_gain: all(&q.idx_q_norm)?,
            rope: all(rope)?,
            pooled_k: all(&q.pooled_k)?,
            scores: win_mut(&mut s.qsa_scores, 0, m * s.qsa_score_stride)?,
            eps: c.eps,
            layer,
            fault: &s.fault,
        },
    )?;
    enc.memory_barrier();

    k.qsa_topk(
        enc,
        QsaTopkParams {
            m,
            pos0,
            ctx: c.ctx,
            kept: c.qsa_kept,
            score_stride: s.qsa_score_stride,
            list_stride: s.qsa_list_stride,
            scores: win(&s.qsa_scores, 0, m * s.qsa_score_stride)?,
            token_list: win_mut(&mut s.qsa_list, 0, m * s.qsa_list_stride)?,
            vis_len: win_mut(&mut s.qsa_vis, 0, m)?,
            layer,
            fault: &s.fault,
        },
    )?;
    enc.memory_barrier();

    k.attention_sel_rows(
        enc,
        AttentionSelRowsParams {
            head_dim: c.head_dim,
            query_heads: c.n_head,
            kv_heads: c.n_kv,
            ctx: c.ctx,
            eps: c.eps,
            layer,
            from: pos0,
            rows: m,
            q: win(&s.qsa_q, 0, m * q_stride)?,
            q_stride,
            k: win(&s.qsa_k, 0, m * kv_stride)?,
            k_stride: kv_stride,
            v: win(&s.qsa_v, 0, m * kv_stride)?,
            v_stride: kv_stride,
            q_gain: Some(all(&q.q_norm)?),
            k_gain: Some(all(&q.k_norm)?),
            rope: all(rope)?,
            cache: AttnCache::F16 {
                k: all_mut(&mut q.k_cache)?,
                v: all_mut(&mut q.v_cache)?,
            },
            token_list: win(&s.qsa_list, 0, m * s.qsa_list_stride)?,
            list_stride: s.qsa_list_stride,
            vis_len: win(&s.qsa_vis, 0, m)?,
            out: win_mut(&mut s.qsa_out, 0, m * out_stride)?,
            out_stride,
            fault: &s.fault,
        },
    )?;
    enc.memory_barrier();

    encode_proj(
        enc,
        k,
        &q.out,
        &s.qsa_out,
        &mut s.y,
        c.hidden,
        m,
        &s.one_scale,
        &mut s.gemm_f16,
        &s.fault,
        layer,
    )?;
    enc.memory_barrier();
    Ok(())
}

/// Encode MoE FFN (`m = 1` decode or `m > 1` batched prefill). Writes `s.y`.
pub(super) fn encode_moe(
    enc: &mut ComputeEncoder<'_>,
    k: &Kernels,
    c: &Checked,
    moe: &MoeBufs,
    s: &mut Scratch,
    m: usize,
    layer: u32,
) -> Result<(), SessionError> {
    let slots = c.n_used + 1;
    let h = c.hidden;

    if m == 1 {
        k.router_plain(
            enc,
            RouterPlainParams {
                rows: c.n_experts + 1,
                k: h,
                top_k: c.n_used,
                routed: all(&moe.router)?,
                shared: Some(all(&moe.shared_gate_inp)?),
                x: win(&s.mixed, 0, h)?,
                partials: all_mut(&mut s.route_partials)?,
                ticket: all_mut(&mut s.route_ticket)?,
                logits: all_mut(&mut s.route_logits)?,
                ids: all_mut(&mut s.route_ids)?,
                weights: all_mut(&mut s.route_w)?,
                fault: &s.fault,
                layer,
            },
        )?;
        // Zero `y` concurrently with `router_plain` or before `fold`.
        k.zero_f32(enc, win_mut(&mut s.y, 0, h)?)?;
        enc.memory_barrier();

        let ids_i32 = s
            .route_ids
            .window(Elems(0), Elems(c.n_used))?
            .cast::<i32>()?;
        k.pair(
            enc,
            PairParams {
                quant: moe.gate_exps.quant,
                slots,
                k: c.ff_expert,
                cols: h,
                n_experts: c.n_experts,
                ids: ids_i32,
                gate: all(&moe.gate_exps.data)?,
                up: all(&moe.up_exps.data)?,
                shared_quant: moe.shared_gate.quant,
                shared_gate: Some(all(&moe.shared_gate.data)?),
                shared_up: Some(all(&moe.shared_up.data)?),
                x: win(&s.mixed, 0, h)?,
                norm: LoadNorm::Scaled {
                    scale: win(&s.one_scale, 0, 1)?,
                },
                y: win_mut(&mut s.expert_h, 0, slots * c.ff_expert)?,
                out_stride: c.ff_expert,
                fault: &s.fault,
                layer,
            },
        )?;
        enc.memory_barrier();

        let shared = if moe.shared_down.quant == moe.down_exps.quant {
            SharedPlan::Same(all(&moe.shared_down.data)?)
        } else {
            SharedPlan::Apart {
                quant: moe.shared_down.quant,
                weights: all(&moe.shared_down.data)?,
            }
        };
        let ids_i32 = s
            .route_ids
            .window(Elems(0), Elems(c.n_used))?
            .cast::<i32>()?;
        let y_win = win_mut(&mut s.y, 0, h)?;
        k.fold(
            enc,
            FoldParams {
                quant: moe.down_exps.quant,
                shared,
                rows: h,
                slots,
                k: c.ff_expert,
                n_experts: c.n_experts,
                ids: ids_i32,
                down: all(&moe.down_exps.data)?,
                h: win(&s.expert_h, 0, slots * c.ff_expert)?,
                w: win(&s.route_w, 0, slots)?,
                y: &y_win,
                fault: &s.fault,
                layer,
            },
        )?;
        enc.memory_barrier();
    } else {
        let r_rows = c.n_experts + 1;
        let logit_stride = r_rows.next_multiple_of(4);
        let pass_slots = m * slots;
        k.gemm_f32(
            enc,
            F32GemmParams {
                rows: r_rows,
                cols: h,
                acts: m,
                weights: all(&moe.router_plus_shared)?,
                x: win(&s.mixed, 0, m * h)?,
                x_stride: h,
                y: win_mut(&mut s.pass_route_logits, 0, m * logit_stride)?,
                y_stride: logit_stride,
                fault: &s.fault,
                layer,
            },
        )?;
        k.zero_f32(enc, win_mut(&mut s.y, 0, m * h)?)?;
        enc.memory_barrier();

        k.route_rows_select(
            enc,
            RouteSelectParams {
                rows: m,
                top_k: c.n_used,
                logits: win(&s.pass_route_logits, 0, m * logit_stride)?,
                logit_stride,
                ids: win_mut(&mut s.pass_route_ids, 0, pass_slots)?,
                weights: win_mut(&mut s.pass_route_w, 0, pass_slots)?,
                fault: &s.fault,
                layer,
            },
        )?;
        enc.memory_barrier();

        let tiles_words = crate::kernels::route_table_words(pass_slots, c.n_experts + 1);
        k.route_table(
            enc,
            RouteTableParams {
                slots: pass_slots,
                per_row: slots,
                experts: c.n_experts,
                ids: win(&s.pass_route_ids, 0, pass_slots)?,
                sorted: win_mut(&mut s.pass_sorted, 0, pass_slots)?,
                inv: win_mut(&mut s.pass_inv, 0, pass_slots)?,
                tiles: win_mut(&mut s.pass_tiles, 0, tiles_words)?,
                fault: &s.fault,
                layer,
            },
        )?;
        enc.memory_barrier();

        let max_tiles = route_tiles(pass_slots, c.n_experts + 1);
        k.gemm_routed(
            enc,
            RoutedParams {
                quant: moe.gate_exps.quant,
                shared_quant: moe.shared_gate.quant,
                kind: RoutedKind::Pair,
                operand: Operand::F16,
                cols: h,
                rows: c.ff_expert,
                experts: c.n_experts,
                stack: all(&moe.gate_exps.data)?,
                stack_up: Some(all(&moe.up_exps.data)?),
                shared: Some(all(&moe.shared_gate.data)?),
                shared_up: Some(all(&moe.shared_up.data)?),
                x: win(&s.mixed, 0, m * h)?,
                x_rows: m,
                x_stride: h,
                gather: true,
                y: win_mut(&mut s.pass_expert_h, 0, pass_slots * c.ff_expert)?,
                y_stride: c.ff_expert,
                slots: pass_slots,
                max_tiles,
                sorted: win(&s.pass_sorted, 0, pass_slots)?,
                route_w: win(&s.pass_route_w, 0, pass_slots)?,
                tiles: win(&s.pass_tiles, 0, tiles_words)?,
                fault: &s.fault,
                layer,
            },
        )?;
        enc.memory_barrier();

        k.gemm_routed(
            enc,
            RoutedParams {
                quant: moe.down_exps.quant,
                shared_quant: moe.shared_down.quant,
                kind: RoutedKind::Plain,
                operand: Operand::F16,
                cols: c.ff_expert,
                rows: h,
                experts: c.n_experts,
                stack: all(&moe.down_exps.data)?,
                stack_up: None,
                shared: Some(all(&moe.shared_down.data)?),
                shared_up: None,
                x: win(&s.pass_expert_h, 0, pass_slots * c.ff_expert)?,
                x_rows: pass_slots,
                x_stride: c.ff_expert,
                gather: false,
                y: win_mut(&mut s.pass_expert_y, 0, pass_slots * h)?,
                y_stride: h,
                slots: pass_slots,
                max_tiles,
                sorted: win(&s.pass_sorted, 0, pass_slots)?,
                route_w: win(&s.pass_route_w, 0, pass_slots)?,
                tiles: win(&s.pass_tiles, 0, tiles_words)?,
                fault: &s.fault,
                layer,
            },
        )?;
        enc.memory_barrier();

        k.combine_rows(
            enc,
            CombineParams {
                rows: m,
                per_row: slots,
                cols: h,
                y: win(&s.pass_expert_y, 0, pass_slots * h)?,
                y_rows: pass_slots,
                y_stride: h,
                inv: win(&s.pass_inv, 0, pass_slots)?,
                x: win_mut(&mut s.y, 0, m * h)?,
                x_stride: h,
            },
        )?;
        enc.memory_barrier();
    }
    Ok(())
}

/// The images a run of tokens meets: the copies of its window (`session::media::Splice`, one
/// per image the window meets) and the rows of the window an image's span holds, where the PLE
/// hash takes the image token. A text run meets none.
#[derive(Default)]
pub struct RunMedia<'a> {
    pub splices: Vec<Splice<'a>>,
    pub ple: Vec<std::ops::Range<usize>>,
}

/// What `run_tokens` writes at the end of the target layers.
pub enum RunKind<'a> {
    /// Single-token decode step: saves `res_hc` to `arena.step_res`, runs head on row 0.
    Step,
    /// Prompt pass: saves `res_hc[0..m]` to `arena.rows_res`, optionally runs head on row `m - 1`.
    Pass { want_head: bool },
    /// Speculative verify (`2..=VERIFY_ROWS` rows): saves `res_hc[0..m]` to `arena.rows_res`,
    /// preserves each GDN layer's state after every row in `verify.gdn_rings`, and runs the
    /// head on all `m` rows writing `verify.picks[0..m]`.
    Verify(&'a mut VerifyBufs),
}

/// Run `tokens` (1..=PASS_ROWS) from `pos0`.
/// `media`'s copies put each image row over the embedding row of its position, right after the
/// embedding kernel and before the first layer reads them.
#[allow(
    clippy::too_many_arguments,
    reason = "one run's inputs, each named (model, arena, kernels, stream, window, kind, images)"
)]
pub fn run_tokens(
    c: &Checked,
    arena: &mut Arena,
    k: &Kernels,
    stream: &MetalStream,
    tokens: &[u32],
    pos0: u32,
    mut kind: RunKind<'_>,
    save_res: bool,
    media: &RunMedia<'_>,
) -> Result<(Option<u32>, EncodeCount), SessionError> {
    let m = tokens.len();
    if m == 0 || m > PASS_ROWS {
        return Err(refuse(format!("tokens len {m} outside 1..={PASS_ROWS}")));
    }
    if let Some(sp) = media.splices.iter().find(|sp| sp.row + sp.count > m) {
        return Err(refuse(format!(
            "an image copy over rows {}..{} of a run of {m}",
            sp.row,
            sp.row + sp.count
        )));
    }

    // 1. Host-side PLE n-gram gather & upload into `scratch.ple_e` + upload token ids.
    let ple_vals = arena.ple_host.gather(pos0, tokens, &media.ple)?;
    arena.scratch.ple_e.write_at(Elems(0), ple_vals)?;
    arena.scratch.token_ids.write_at(Elems(0), tokens)?;

    let mut rec = stream.begin()?.open_token_encoder()?;
    let wide = c.wide;
    let h = c.hidden;

    // 2. Token embedding.
    rec.encoder(|enc| -> Result<(), SessionError> {
        let s = &mut arena.scratch;
        match c.embed_kind {
            EmbedKind::Iq4Nl => k.embed_iq4_nl(
                enc,
                all(&arena.embed)?,
                c.vocab,
                h,
                win(&s.token_ids, 0, m)?,
                win_mut(&mut s.emb, 0, m * h)?,
                &s.fault,
                0,
            )?,
            EmbedKind::Quant(q) => k.embed(
                enc,
                EmbedParams {
                    quant: q,
                    table: all(&arena.embed)?,
                    vocab: c.vocab,
                    cols: h,
                    ids: win(&s.token_ids, 0, m)?,
                    out: win_mut(&mut s.emb, 0, m * h)?,
                    fault: &s.fault,
                    layer: 0,
                },
            )?,
        }
        enc.memory_barrier();
        // The image rows over their positions' embedding rows.
        for sp in &media.splices {
            k.copy_f32(enc, sp.src, win_mut(&mut s.emb, sp.row * h, sp.count * h)?)?;
        }
        if !media.splices.is_empty() {
            enc.memory_barrier();
        }
        Ok(())
    })?;

    // 3. Layers 0..n_layer.
    let mut cur: usize = 0;
    let mut gdn_idx: usize = 0;
    for l in 0..c.n_layer {
        let layer_u32 = l as u32;
        let is_gdn = matches!(arena.layers[l].mixer, MixerBufs::Gdn(_));
        let cur_gdn = gdn_idx;
        if is_gdn {
            gdn_idx += 1;
        }
        rec.encoder(|enc| -> Result<(), SessionError> {
            let lb = &mut arena.layers[l];
            let s = &mut arena.scratch;

            if l == 0 {
                k.hc_gated_norm(
                    enc,
                    HcNormParams {
                        hidden: h,
                        streams: STREAMS,
                        m,
                        mode: HcNormMode::Init,
                        res: win_mut(&mut s.res[cur], 0, m * wide)?,
                        y: Some(win(&s.emb, 0, m * h)?),
                        wgt: None,
                        gamma: all(&lb.hc_attn.norm)?,
                        xn: win_mut(&mut s.xn, 0, m * wide)?,
                        eps: c.eps,
                        layer: layer_u32,
                        fault: &s.fault,
                    },
                )?;
                enc.memory_barrier();
            } else if let Some(ple) = &lb.ple {
                k.hc_gated_combine(
                    enc,
                    HcCombineParams {
                        hidden: h,
                        streams: STREAMS,
                        m,
                        res: win_mut(&mut s.res[cur], 0, m * wide)?,
                        y: win(&s.y, 0, m * h)?,
                        wgt: win(&s.hc_wgt, 0, m * STREAMS)?,
                        layer: layer_u32,
                        fault: &s.fault,
                    },
                )?;
                enc.memory_barrier();
                encode_ple(
                    enc,
                    k,
                    c,
                    ple,
                    &mut arena.ple_ring,
                    s,
                    cur,
                    m,
                    pos0,
                    layer_u32,
                )?;
                cur = 1 - cur;
                k.hc_gated_norm(
                    enc,
                    HcNormParams {
                        hidden: h,
                        streams: STREAMS,
                        m,
                        mode: HcNormMode::Plain,
                        res: win_mut(&mut s.res[cur], 0, m * wide)?,
                        y: None,
                        wgt: None,
                        gamma: all(&lb.hc_attn.norm)?,
                        xn: win_mut(&mut s.xn, 0, m * wide)?,
                        eps: c.eps,
                        layer: layer_u32,
                        fault: &s.fault,
                    },
                )?;
                enc.memory_barrier();
            } else {
                k.hc_gated_norm(
                    enc,
                    HcNormParams {
                        hidden: h,
                        streams: STREAMS,
                        m,
                        mode: HcNormMode::Combine,
                        res: win_mut(&mut s.res[cur], 0, m * wide)?,
                        y: Some(win(&s.y, 0, m * h)?),
                        wgt: Some(win(&s.hc_wgt, 0, m * STREAMS)?),
                        gamma: all(&lb.hc_attn.norm)?,
                        xn: win_mut(&mut s.xn, 0, m * wide)?,
                        eps: c.eps,
                        layer: layer_u32,
                        fault: &s.fault,
                    },
                )?;
                enc.memory_barrier();
            }

            // Attn HC mix -> s.mixed
            encode_hc_body(enc, k, c, &lb.hc_attn, s, m, layer_u32)?;

            // Mixer -> s.y
            match &mut lb.mixer {
                MixerBufs::Gdn(g) => {
                    let verify_ring = match &mut kind {
                        RunKind::Verify(vb) => Some((&mut vb.gdn_rings[cur_gdn], &vb.lane_words)),
                        _ => None,
                    };
                    encode_gdn(enc, k, c, g, s, m, pos0, layer_u32, verify_ring)?
                }
                MixerBufs::Qsa(q) => encode_qsa(enc, k, c, q, &arena.rope, s, m, pos0, layer_u32)?,
            }

            // FFN HC combine + norm -> s.xn
            k.hc_gated_norm(
                enc,
                HcNormParams {
                    hidden: h,
                    streams: STREAMS,
                    m,
                    mode: HcNormMode::Combine,
                    res: win_mut(&mut s.res[cur], 0, m * wide)?,
                    y: Some(win(&s.y, 0, m * h)?),
                    wgt: Some(win(&s.hc_wgt, 0, m * STREAMS)?),
                    gamma: all(&lb.hc_ffn.norm)?,
                    xn: win_mut(&mut s.xn, 0, m * wide)?,
                    eps: c.eps,
                    layer: layer_u32,
                    fault: &s.fault,
                },
            )?;
            enc.memory_barrier();

            // FFN HC mix -> s.mixed
            encode_hc_body(enc, k, c, &lb.hc_ffn, s, m, layer_u32)?;

            // MoE FFN -> s.y
            encode_moe(enc, k, c, &lb.moe, s, m, layer_u32)?;
            Ok(())
        })?;
    }

    // 4. Final combine (when running the head, or when `save_res` snapshots `res_hc` for MTP)
    //    + output head (last row for Step / Pass{want_head: true}, all m rows for Verify).
    let want_head = match &kind {
        RunKind::Step | RunKind::Verify(_) => true,
        RunKind::Pass { want_head } => *want_head,
    };
    if want_head || save_res {
        rec.encoder(|enc| -> Result<(), SessionError> {
            let s = &mut arena.scratch;
            if want_head {
                // Combine last layer's FFN y into res[cur] and norm with output_hc_norm.
                k.hc_gated_norm(
                    enc,
                    HcNormParams {
                        hidden: h,
                        streams: STREAMS,
                        m,
                        mode: HcNormMode::Combine,
                        res: win_mut(&mut s.res[cur], 0, m * wide)?,
                        y: Some(win(&s.y, 0, m * h)?),
                        wgt: Some(win(&s.hc_wgt, 0, m * STREAMS)?),
                        gamma: all(&arena.out_hc_norm)?,
                        xn: win_mut(&mut s.xn, 0, m * wide)?,
                        eps: c.eps,
                        layer: LAYER_HEAD,
                        fault: &s.fault,
                    },
                )?;
            } else {
                k.hc_gated_combine(
                    enc,
                    HcCombineParams {
                        hidden: h,
                        streams: STREAMS,
                        m,
                        res: win_mut(&mut s.res[cur], 0, m * wide)?,
                        y: win(&s.y, 0, m * h)?,
                        wgt: win(&s.hc_wgt, 0, m * STREAMS)?,
                        layer: LAYER_HEAD,
                        fault: &s.fault,
                    },
                )?;
            }
            enc.memory_barrier();

            // Snapshot final combined `res_hc` only when MTP is open (adds zero launches on plain
            // decode and lookup).
            if save_res {
                match &kind {
                    RunKind::Step => {
                        k.copy_f32(
                            enc,
                            win(&s.res[cur], 0, wide)?,
                            win_mut(&mut arena.step_res, 0, wide)?,
                        )?;
                    }
                    RunKind::Pass { .. } | RunKind::Verify(_) => {
                        k.copy_f32(
                            enc,
                            win(&s.res[cur], 0, m * wide)?,
                            win_mut(&mut arena.rows_res, 0, m * wide)?,
                        )?;
                    }
                }
            }

            if want_head {
                // Output HC mix (no inject) on all m rows.
                let r = c.hc_rank;
                encode_proj(
                    enc,
                    k,
                    &arena.out_hc_down,
                    &s.xn,
                    &mut s.hc_down,
                    r,
                    m,
                    &s.one_scale,
                    &mut s.gemm_f16,
                    &s.fault,
                    LAYER_HEAD,
                )?;
                enc.memory_barrier();
                k.hc_gated_lo(
                    enc,
                    HcLoParams {
                        rank: r,
                        streams: STREAMS,
                        m,
                        down_stride: r,
                        inj_stride: STREAMS,
                        down_raw: win(&s.hc_down, 0, m * r)?,
                        inj_raw: None,
                        lo: win_mut(&mut s.hc_lo, 0, m * r)?,
                        wgt: None,
                        layer: LAYER_HEAD,
                        fault: &s.fault,
                    },
                )?;
                enc.memory_barrier();
                encode_proj(
                    enc,
                    k,
                    &arena.out_hc_up,
                    &s.hc_lo,
                    &mut s.hc_g,
                    wide,
                    m,
                    &s.one_scale,
                    &mut s.gemm_f16,
                    &s.fault,
                    LAYER_HEAD,
                )?;
                enc.memory_barrier();
                k.hc_gated_mix(
                    enc,
                    HcMixParams {
                        hidden: h,
                        streams: STREAMS,
                        m,
                        xn: win(&s.xn, 0, m * wide)?,
                        g: win(&s.hc_g, 0, m * wide)?,
                        mixed: win_mut(&mut s.mixed, 0, m * h)?,
                        layer: LAYER_HEAD,
                        fault: &s.fault,
                    },
                )?;
                enc.memory_barrier();

                match &mut kind {
                    RunKind::Verify(vb) => {
                        for row in 0..m {
                            k.head(
                                enc,
                                HeadParams {
                                    quant: arena.head.quant,
                                    rows: c.vocab,
                                    k: h,
                                    simdgroups: HEAD_SIMD_GROUPS,
                                    weights: all(&arena.head.data)?,
                                    x: win(&s.mixed, row * h, h)?,
                                    norm: LoadNorm::Scaled {
                                        scale: win(&s.one_scale, 0, 1)?,
                                    },
                                    logits: all_mut(&mut s.logits)?,
                                    step_id: win_mut(&mut vb.picks, row, 1)?,
                                    fault: &s.fault,
                                    layer: LAYER_HEAD,
                                },
                            )?;
                            if row + 1 < m {
                                enc.memory_barrier();
                            }
                        }
                    }
                    RunKind::Step | RunKind::Pass { .. } => {
                        k.head(
                            enc,
                            HeadParams {
                                quant: arena.head.quant,
                                rows: c.vocab,
                                k: h,
                                simdgroups: HEAD_SIMD_GROUPS,
                                weights: all(&arena.head.data)?,
                                x: win(&s.mixed, (m - 1) * h, h)?,
                                norm: LoadNorm::Scaled {
                                    scale: win(&s.one_scale, 0, 1)?,
                                },
                                logits: all_mut(&mut s.logits)?,
                                step_id: win_mut(&mut s.step_id, 0, 1)?,
                                fault: &s.fault,
                                layer: LAYER_HEAD,
                            },
                        )?;
                    }
                }
            }
            Ok(())
        })?;
    }

    let (recording, count) = rec.finish();
    let signalled = stream.submit_signalled(recording)?;
    let settled = stream.settle(signalled)?;

    if let Some(f) = arena.scratch.fault.read_settled(&settled)? {
        return Err(SessionError::Fault(f));
    }

    let pick = match &kind {
        RunKind::Step | RunKind::Pass { want_head: true } => {
            let mut id = [0u32; 1];
            arena.scratch.step_id.pages().read_at(Elems(0), &mut id)?;
            Some(id[0])
        }
        RunKind::Pass { want_head: false } | RunKind::Verify(_) => None,
    };

    Ok((pick, count))
}

/// Commit a pending verify by copying the `accepted`-th GDN state lane
/// (`accepted % VERIFY_ROWS`) from `verify.gdn_rings` into each GDN layer's
/// resident `g.state`.
pub fn commit_verify_gdn(
    c: &Checked,
    arena: &mut Arena,
    verify: &VerifyBufs,
    k: &Kernels,
    stream: &MetalStream,
    accepted: usize,
) -> Result<(), SessionError> {
    let state_elems = c.gdn_n_v * c.gdn_head * c.gdn_head;
    let lane = accepted % VERIFY_ROWS;
    let src_off = lane * state_elems;
    let mut rec = stream.begin()?.open_token_encoder()?;
    rec.encoder(|enc| -> Result<(), SessionError> {
        let mut gdn_idx = 0usize;
        for lb in &mut arena.layers {
            if let MixerBufs::Gdn(g) = &mut lb.mixer {
                k.copy_f32(
                    enc,
                    win(&verify.gdn_rings[gdn_idx], src_off, state_elems)?,
                    win_mut(&mut g.state, 0, state_elems)?,
                )?;
                gdn_idx += 1;
            }
        }
        Ok(())
    })?;
    let (recording, _) = rec.finish();
    let signalled = stream.submit_signalled(recording)?;
    let _settled = stream.settle(signalled)?;
    Ok(())
}
