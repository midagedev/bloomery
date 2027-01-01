//! The gated-delta-rule mixer of a Qwen3.6 layer at `m` rows: `x` in,
//! `ffn_inp = x + W_out · (RMSNorm(o) ⊙ SiLU(z))` out, the layer's
//! recurrent store read and written in place.
//!
//! The launches, in order:
//! 1. the fused norm and q8_1 quantizer of `x` (`attn_norm`);
//! 2. the four input projections into the arena's `[x | z | b | a]`
//!    blocks: with Q4_K `attn_gate`, β and α — at one row over the
//!    one-row arena (the decode graph) one three-matrix launch over
//!    `attn_qkv`, `attn_gate` and the joined β·α stack, elsewhere two,
//!    `attn_qkv` beside `attn_gate` in one and β with α in another; a Q6_K
//!    `attn_qkv` at one column on the plain entries folded into the z·β·α
//!    launch's first rows over the arena's one allocation, elsewhere in
//!    its own gemv (and at more than one row its token-major copy) with
//!    `attn_gate`, β and α in one launch — and with
//!    any other types each projection by its type
//!    (`dispatch::site_gemv`): β and α beside `attn_qkv` on the arena's second
//!    stream, in one launch where the load holds them as one stack
//!    ([`beta_alpha_stack`]), and `attn_gate` beside 3 and 4 ([`gate_beside`]);
//!    past [`GEMV_COLS`] rows `attn_gate` waits for 5;
//! 3. the conv and prep ([`crate::linear::conv`]) over the layer's conv ring
//!    by the rows' positions;
//! 4. the delta step over the store's lane the record's lane word names
//!    (`linear::seqs::enqueue_gdn`): in place for a step, a pass and a
//!    pass-path prompt unit, the chunked prompt form for a wide prompt unit
//!    (past [`GEMV_COLS`] rows, its work in the q·k·v rows the conv read, its
//!    last chunk kept in the carry on a closing call's last unit,
//!    `Arena::keep_last`), a
//!    verify recorded into the store's record on a pass of a load
//!    that verifies ([`GdnArena::verify`](super::scratch::GdnArena));
//! 5. the gated norm ([`crate::linear::norm_gate`]) into the arena's
//!    attention rows; past [`GEMV_COLS`] rows with `attn_gate` before it and
//!    the rows' forms `ssm_out` reads, through the shared site owner
//!    (`wide::delta_gate`): a norm whose reader takes one q8 form writes it;
//! 6. a Q4_K output projection: the rows' q8_1 quantizer and the
//!    projection with the residual add; another K-quant: the quantizer, the
//!    projection and the add; any other type: the projection on the f32 rows
//!    and the add (`dispatch::out_resid`).
//!
//! Every launch computes each row the way its one-row launch does — the
//! projections take the one-column body per column, the conv and the delta
//! step walk the rows in order through the ring and the state — so a pass
//! of `m` rows leaves the state, the ring and the outputs of `m` one-row
//! steps.
//!
//! The chain's walk runs them as three ops: [`delta_in`] (1–2),
//! [`delta_core`] (3–5) and [`delta_out`] (6).
//!
//! Past [`GEMV_COLS`] rows the input half (1–2) and the output half (6) are
//! the wide arm's (`wide::delta_in`, `wide::delta_out`: the norm and the
//! quantizer, each projection a GEMM, the residual add a launch of its own);
//! the conv and the delta step (3–4) are the same launches, and the gated
//! norm (5) follows the gate projection (`wide::delta_gate`).

use super::dispatch::{self, Ctx, SiteIn, site_launches};
use super::plan::{
    DeltaPlan, SiteTy, beta_alpha, beta_alpha_fold, beta_alpha_stack, input_fused, out_fused,
};
use super::program38::beta_alpha_rows;
use super::proj::{OResidArgs, QkvArgs, QkvQ6kArgs};
use super::scratch::{Arena, Beside, Io, RecStore, Tile, TileAt};
use super::wide::{self, GEMV_COLS};
use crate::GpuError;
use crate::linear;
use crate::linear::conv::{ConvArgs, ConvRows};
use crate::linear::norm_gate::{GdnGate, NormGateArgs, NormGateTail};
use crate::linear::seqs::{GdnCall, GdnRun, enqueue_gdn};
use crate::model::lookup::{f32_gain, kq_weight};
use crate::tensor::{Q8Act, Window, WindowMut};
use cuda_core::DeviceBuffer;

/// The launches [`delta`] makes at `m` rows of an arena cut for
/// `arena_rows`: eight — seven at one row (the decode graph, whose input
/// half is one launch: a Q4_K q·k·v's over the joined β·α stack on a
/// one-row arena only, or a Q6_K q·k·v's own gemv folded into the z·β·α
/// launch's first rows, whatever the arena) — plus a Q6_K q·k·v
/// projection's token-major copy at more than one row; projections of other
/// types each their own ([`site_launches`]); an output projection not of
/// Q4_K its quantizer (a K-quant), the projection and the add. Past
/// [`GEMV_COLS`] rows: the norm, one quantizer for each form the four
/// projections read, the four, the five middle launches (the conv, the
/// prompt form's three and the gated norm writing the one q8 form the output
/// projection reads; an FP8 one's form is a launch of its own), the output
/// projection and the residual add — thirteen for K-quants. `hidden` and
/// `tile` are [`dispatch::pass_launches_on`]'s: with a site of a group on the
/// BF16 tile the group's rows are packed first, and the site is one launch.
pub(super) fn launches(
    d: &DeltaPlan,
    m: usize,
    arena_rows: usize,
    (hidden, tile): (usize, Option<TileAt>),
) -> usize {
    if m > GEMV_COLS {
        return 1 + dispatch::wide_quants(&[d.qkv_ty, d.gate_ty, d.beta_ty, d.alpha_ty]) + 4
            - usize::from(beta_alpha_stack(d))
            + 5
            + usize::from(d.out_ty == SiteTy::Fp8B128 && crate::NATIVE_FP4)
            + 2;
    }
    let packs = |tys: &[SiteTy], k: usize| tile.is_some_and(|at| at.takes(m, tys, k));
    let site = |ty: SiteTy| {
        if packs(&[ty], hidden) {
            1
        } else {
            site_launches(ty, m)
        }
    };
    let input = if input_fused(d) {
        if beta_alpha_fold(d) && m == 1 && arena_rows == 1 {
            1
        } else if d.qkv_ty == SiteTy::Q6K && m == 1 {
            // The Q6_K q·k·v's own gemv folded into the z·β·α launch as its
            // first rows, the plain entries' path; an integrated device's
            // `_prefetch` gemvs keep it, and its graph sits one node above
            // this count a folded layer.
            1
        } else {
            2 + usize::from(d.qkv_ty == SiteTy::Q6K && m > 1)
        }
    } else {
        let ba = if beta_alpha_stack(d) {
            site(d.beta_ty)
        } else {
            site(d.beta_ty) + site(d.alpha_ty)
        };
        usize::from(packs(&input_tys(d), hidden)) + site(d.qkv_ty) + site(d.gate_ty) + ba
    };
    let output = if out_fused(d) {
        2
    } else if packs(&[d.out_ty], d.shape.n_v * linear::HEAD) {
        // The pairs, the projection and the add.
        3
    } else {
        usize::from(dispatch::reads_q8_1(d.out_ty)) + dispatch::out_resid_launches(d.out_ty, m)
    };
    1 + input + 3 + output
}

/// The types of the four input projections, which read one set of rows.
fn input_tys(d: &DeltaPlan) -> [SiteTy; 4] {
    [d.qkv_ty, d.gate_ty, d.beta_ty, d.alpha_ty]
}

/// How many of the projections of `d` the passes of `at.from` rows on run on the BF16 tile
/// ([`dispatch::tile_sites`]).
pub(super) fn tile_sites(d: &DeltaPlan, at: TileAt, hidden: usize) -> usize {
    let takes = |ty: SiteTy, k: usize| usize::from(at.takes(at.from, &[ty], k));
    let input = if input_fused(d) {
        0
    } else {
        input_tys(d).into_iter().map(|t| takes(t, hidden)).sum()
    };
    input + usize::from(!out_fused(d)) * takes(d.out_ty, d.shape.n_v * linear::HEAD)
}

/// The `m` normed rows of `hidden` values as the input projections read them, once [`project`] has
/// run: their q8_1 and f32 forms, and the pairs it packed where one of them runs on the tile.
pub(super) fn input_rows<'a>(
    d: &DeltaPlan,
    (act, x): (&'a Q8Act, &'a DeviceBuffer<f32>),
    tile: Option<&'a Tile>,
    m: usize,
    hidden: usize,
) -> SiteIn<'a> {
    let tile = tile.and_then(|t| t.rows(m, &input_tys(d), hidden));
    SiteIn {
        act,
        x,
        tile,
        side: None,
    }
}

/// The mixer's input half at `m` rows (module doc, 1–2): the arena checked
/// against the plan's shape, then the wide arm's or the gemv arm's.
pub(super) fn delta_in(
    c: &Ctx<'_>,
    d: &DeltaPlan,
    s: &mut Arena,
    m: usize,
) -> Result<(), GpuError> {
    const WHAT: &str = "qwen3moe::delta";
    // The load's Qwen3.6 kernels, which the mixer's three parts launch: a
    // load without them is refused here by name, ahead of any launch.
    c.k.q35(WHAT)?;
    let g = s
        .gdn
        .as_ref()
        .ok_or(GpuError::state(WHAT, "the arena's delta intermediates"))?;
    if g.shape != d.shape {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "layer {}: the arena is cut for {:?}, the plan runs {:?}",
                c.layer, g.shape, d.shape
            ),
        ));
    }
    if m > GEMV_COLS {
        wide::delta_in(c, d, s, m)
    } else {
        project(c, d, s, m)
    }
}

/// The mixer's middle at `m` rows (module doc, 3–5), the same launches at
/// every `m`: the conv and prep over the layer's ring by the rows' positions
/// (the arena's `pos`, which the embedding launch wrote), the delta step over
/// the store's lane the word `io.lane` names, in place, in the prompt form
/// on an arena with the prompt rule's work, or a verify (`GdnArena::verify`),
/// the gated norm into the arena's attention rows.
pub(super) fn delta_core(
    c: &Ctx<'_>,
    d: &DeltaPlan,
    r: &mut RecStore,
    s: &mut Arena,
    io: &Io<'_>,
    m: usize,
) -> Result<(), GpuError> {
    const WHAT: &str = "qwen3moe::delta";
    let (gpu, w, k) = (c.gpu, c.w, c.k);
    let q35 = k.q35(WHAT)?;
    let stream = gpu.stream();
    let i = s.col(m.min(GEMV_COLS))?;
    let hidden = s.dims.hidden;
    let Arena {
        pos,
        attn,
        gdn,
        normed,
        act_x,
        cols,
        beside,
        tile,
        wide,
        ..
    } = s;
    let g = gdn
        .as_mut()
        .ok_or(GpuError::state(WHAT, "the arena's delta intermediates"))?;
    let lin = &q35.linear;
    let mut core = || {
        let (b_raw, a_raw, ba_pitch) = raw_rows(d, (&g.from_b, &g.b, &g.a), m)?;
        lin.conv.enqueue_conv_prep(
            stream,
            ConvArgs {
                x: ConvRows::F32(&g.x),
                b_raw: &b_raw,
                a_raw: &a_raw,
                ba_pitch,
                w: f32_gain(w, &d.conv)?,
                dt_bias: f32_gain(w, &d.dt_bias)?,
                ssm_a: f32_gain(w, &d.ssm_a)?,
                pos,
                shape: d.shape,
                eps: c.eps,
                m,
                fault: c.sink,
                y: &mut g.conv,
                beta: &mut g.beta,
                decay: &mut g.decay,
                ring: &mut r.ring,
            },
        )?;
        let lane = io.lane.ok_or(GpuError::state(
            WHAT,
            "the record's lane word (a chain with delta layers carries one)",
        ))?;
        // A wide unit (past `GEMV_COLS` rows) runs the chunked prompt form, its
        // chunk records in the q·k·v rows the conv has read; a pass-path unit and
        // a step keep the step's sequential bits.
        let len = g.x.len();
        let mut work;
        let run = if g.verify {
            GdnRun::Verify
        } else if m > GEMV_COLS {
            work = WindowMut::<u32>::of_mut(&mut *g.x, 0, len)?;
            GdnRun::Prompt {
                work: &mut work,
                keep: g.keep,
            }
        } else {
            GdnRun::Step
        };
        enqueue_gdn(
            lin,
            stream,
            GdnCall {
                qkv: &g.conv,
                beta: &g.beta,
                decay: &g.decay,
                lane,
                pos,
                shape: d.shape,
                m,
                fault: c.sink,
                o: &mut g.o,
            },
            r,
            run,
        )
    };
    if m > GEMV_COLS || input_fused(d) {
        core()?;
    } else {
        let to = (cols.as_mut(), &mut *g.z);
        let x = input_rows(d, (&act_x[i], normed), tile.as_ref(), m, hidden);
        gate_beside(c, d, beside.as_mut(), x, m, to, core)?;
    }
    let gain = f32_gain(w, &d.ssm_norm)?;
    if m > GEMV_COLS {
        let tail = NormGateTail {
            o: &g.o,
            w: gain,
            gate: GdnGate::Silu,
            eps: c.eps,
            fault: c.sink,
            y: attn,
        };
        return wide::delta_gate(c, d, (normed, wide), (&lin.norm_gate, &mut g.z, tail), m);
    }
    lin.norm_gate.enqueue_norm_gate(
        stream,
        NormGateArgs {
            o: &g.o,
            z: &g.z,
            w: gain,
            gate: GdnGate::Silu,
            eps: c.eps,
            n_v: d.shape.n_v,
            m,
            fault: c.sink,
            y: attn,
        },
    )
}

/// The conv and the delta step (`core`) with `attn_gate`'s projection beside them, at `m <=
/// GEMV_COLS` rows of a layer whose projections launch alone: the gated norm is `z`'s first reader,
/// so its bytes are read while the two short launches run (`dispatch::beside`). The input is the
/// normed rows [`project`] left.
pub(super) fn gate_beside(
    c: &Ctx<'_>,
    d: &DeltaPlan,
    b: Option<&mut Beside>,
    x: SiteIn<'_>,
    m: usize,
    (cols, z): (Option<&mut DeviceBuffer<f32>>, &mut DeviceBuffer<f32>),
    core: impl FnOnce() -> Result<(), GpuError>,
) -> Result<(), GpuError> {
    let site = (d.gate_ty, d.gate.as_str());
    let rows = d.shape.n_v * linear::HEAD;
    dispatch::beside(
        c,
        b,
        cols,
        |_| core(),
        |on, cols| dispatch::site_gemv_on(c, on, site, rows, x, m, cols, z),
    )
}

/// β's and α's raw rows of `m` rows as the conv reads them, with the values between two rows of
/// one: the joined site's token-major `[β | α]` rows in the arena's tail from `b` on a layer that
/// holds one stack ([`beta_alpha_stack`]), else each part's own block.
pub(super) fn raw_rows<'a>(
    d: &DeltaPlan,
    (from_b, b, a): (
        &'a DeviceBuffer<f32>,
        &'a DeviceBuffer<f32>,
        &'a DeviceBuffer<f32>,
    ),
    m: usize,
) -> Result<(Window<'a, f32>, Window<'a, f32>, usize), GpuError> {
    let nv = d.shape.n_v;
    if beta_alpha_stack(d) {
        let (b, a) = beta_alpha_rows(from_b, nv, m)?;
        return Ok((b, a, 2 * nv));
    }
    Ok((Window::of(b, 0, b.len())?, Window::of(a, 0, a.len())?, nv))
}

/// The mixer's output half at `m` rows (module doc, 6): the wide arm's or
/// the gemv arm's.
pub(super) fn delta_out(
    c: &Ctx<'_>,
    d: &DeltaPlan,
    s: &mut Arena,
    m: usize,
) -> Result<(), GpuError> {
    if m > GEMV_COLS {
        wide::delta_out(c, d, s, m)
    } else {
        output(c, d, s, m)
    }
}

/// The gemv arm's input half at `m <= GEMV_COLS` rows: the fused norm and
/// q8_1 quantizer of `x`, then the four input projections in two launches, or
/// all but `attn_gate`'s where each launches alone (module doc, 1–2).
pub(super) fn project(c: &Ctx<'_>, d: &DeltaPlan, s: &mut Arena, m: usize) -> Result<(), GpuError> {
    const WHAT: &str = "qwen3moe::delta::project";
    let (gpu, w, k) = (c.gpu, c.w, c.k);
    let stream = gpu.stream();
    let i = s.col(m)?;
    let hidden = s.dims.hidden;
    let Arena {
        x,
        normed,
        act_x,
        gdn,
        cols,
        beside,
        tile,
        ..
    } = s;
    let g = gdn
        .as_mut()
        .ok_or(GpuError::state(WHAT, "the arena's delta intermediates"))?;
    gpu.fused().enqueue_norm_quant(
        stream,
        x,
        f32_gain(w, &d.attn_norm)?,
        c.eps,
        &mut act_x[i],
        normed,
        c.sink,
    )?;
    let act = &act_x[i];
    if !input_fused(d) {
        let (ch, nv) = (d.shape.channels(), d.shape.n_v);
        let x = SiteIn {
            act,
            x: normed,
            tile: dispatch::pack_rows(c, tile.as_mut(), normed, (m, hidden), &input_tys(d))?,
            side: None,
        };
        return dispatch::beside(
            c,
            beside.as_mut(),
            cols.as_mut(),
            |cols| dispatch::site_gemv(c, (d.qkv_ty, &d.qkv), ch, x, m, cols, &mut g.x),
            |on, mut cols| {
                if beta_alpha_stack(d) {
                    let ba = beta_alpha(c.layer);
                    let to = &mut g.from_b;
                    return dispatch::site_gemv_on(c, on, (d.beta_ty, &ba), 2 * nv, x, m, cols, to);
                }
                let b = (d.beta_ty, d.beta.as_str());
                dispatch::site_gemv_on(c, on, b, nv, x, m, cols.as_deref_mut(), &mut g.b)?;
                dispatch::site_gemv_on(c, on, (d.alpha_ty, &d.alpha), nv, x, m, cols, &mut g.a)
            },
        );
    }
    let (wqkv, wz) = (kq_weight(w, &d.qkv)?, kq_weight(w, &d.gate)?);
    let (wb, wa) = (kq_weight(w, &d.beta)?, kq_weight(w, &d.alpha)?);
    let (b_in_z, a_in_z, a_in_b) = g.tail_offsets();
    let (x_len, z_len, a_len) = (g.x.len(), g.z.len(), g.a.len());
    if d.qkv_ty == SiteTy::Q4K {
        // One row over a one-row arena folds β and α in as the same
        // launch's v rows over their joined stack ([`beta_alpha`]): the
        // arena's `[x | z | b | a]` holds that v block exactly, and the
        // stack's row `r` is β's, then α's, own — the bits the two launches
        // below write. A wider arena's `b` and `a` blocks hold more rows
        // than the call (`a_in_b` past one β), so the v block would land in
        // `b`'s tail short of `a`, and past one row it interleaves the
        // parts' columns: the two launches stand in both.
        if m == 1 && a_in_b == d.shape.n_v {
            let wba = kq_weight(w, &beta_alpha(c.layer))?;
            return k.proj.enqueue_qkv(
                stream,
                QkvArgs {
                    wq: wqkv,
                    wk: wz,
                    wv: Some(wba),
                    act,
                    y: &mut g.proj,
                    off_k: x_len,
                    off_v: x_len + z_len,
                },
            );
        }
        k.proj.enqueue_qkv(
            stream,
            QkvArgs {
                wq: wqkv,
                wk: wz,
                wv: None,
                act,
                y: &mut g.proj,
                off_k: x_len,
                off_v: x_len + z_len,
            },
        )?;
        return k.proj.enqueue_qkv(
            stream,
            QkvArgs {
                wq: wb,
                wk: wa,
                wv: None,
                act,
                y: &mut g.from_b,
                off_k: a_in_b,
                off_v: a_in_b + a_len,
            },
        );
    }
    // A Q6_K q·k·v at one column on the plain entries folds into the z·β·α
    // launch as its first rows over the arena's one allocation — the
    // `[x | z | b | a]` blocks at their own offsets, no copy — one launch
    // fewer a layer; an integrated device's `_prefetch` gemvs keep the two.
    if m == 1 && !gpu.row_prefetch() {
        return k.proj.enqueue_qkv_q6k(
            stream,
            QkvQ6kArgs {
                w6: wqkv,
                wq: wz,
                wk: wb,
                wv: Some(wa),
                act,
                y: &mut g.proj,
                off6: 0,
                off_q: x_len,
                off_k: x_len + b_in_z,
                off_v: x_len + a_in_z,
            },
        );
    }
    match g.x_cols.as_mut().filter(|_| m > 1) {
        Some(cols) => {
            gpu.enqueue_gemv_q6k(wqkv, act, cols)?;
            k.proj
                .token_major
                .enqueue(stream, cols, d.shape.channels(), m, &mut g.x)?;
        }
        None => gpu.enqueue_gemv_q6k(wqkv, act, &mut g.x)?,
    }
    k.proj.enqueue_qkv(
        stream,
        QkvArgs {
            wq: wz,
            wk: wb,
            wv: Some(wa),
            act,
            y: &mut g.from_z,
            off_k: b_in_z,
            off_v: a_in_z,
        },
    )
}

/// The gemv arm's output half at `m <= GEMV_COLS` rows (module doc, 6): a
/// Q4_K projection with the residual add folded in, any other through
/// `dispatch::out_resid` — a K-quant on the gated norm's rows quantized, any
/// other type on them as f32.
pub(super) fn output(c: &Ctx<'_>, d: &DeltaPlan, s: &mut Arena, m: usize) -> Result<(), GpuError> {
    let (gpu, w, k) = (c.gpu, c.w, c.k);
    let i = s.col(m)?;
    let (hidden, values) = (s.dims.hidden, d.shape.n_v * linear::HEAD);
    let tiled = !out_fused(d) && s.tiles(m, d.out_ty, values);
    let Arena {
        x,
        normed,
        attn,
        act_attn,
        ffn_inp,
        cols,
        tile,
        ..
    } = s;
    if dispatch::reads_q8_1(d.out_ty) && !tiled {
        gpu.enqueue_quantize_q8_1_layer(attn, &mut act_attn[i], c.layer)?;
    }
    if out_fused(d) {
        return k.proj.enqueue_o_resid(
            gpu.stream(),
            OResidArgs {
                w: kq_weight(w, &d.ssm_out)?,
                act: &act_attn[i],
                x,
                y: ffn_inp,
            },
        );
    }
    dispatch::out_resid(
        c,
        (d.out_ty, &d.ssm_out),
        hidden,
        SiteIn {
            act: &act_attn[i],
            x: attn,
            tile: dispatch::pack_rows(c, tile.as_mut(), attn, (m, values), &[d.out_ty])?,
            side: None,
        },
        m,
        (x, normed, cols.as_mut()),
        ffn_inp,
    )
}
