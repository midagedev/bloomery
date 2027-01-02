//! The Inkling 2 `ChainBody`: one card holds the model, its stores one set a visit, and the step
//! walks [`models::visits`](model::arch::models::visits) — the stored layers before the loop's
//! core once, the core's passes one after another, the layers after it once — running each
//! visit's stored layer from the weights the layer's visits share, over the visit's own stores
//! (llama.cpp PR #32695's `src/models/inkling2.cpp`, the graph's layer loop).
//!
//! A visit, in the reference's order:
//!
//! 1. at the first core visit of a pass: on pass 0 the prelude's blocks and stream are kept; on a
//!    later pass the blocks the previous pass banked past its first become the message bank, its
//!    last output the bank's last row, and the blocks and stream go back to the prelude's;
//! 2. on a core visit of a pass past the first, the message mix: four queries over the bank,
//!    rows q, ffn, k, v, the first job of the attention mix's launch pair (`attn_res_step`);
//! 3. the attention input: the normed mix of the banked blocks and the stream (one query
//!    windowed, three windowless; layer 0 reads the stream), the q, k and v controllers on it as
//!    one launch pair (`loop_control::enqueue_attn`) where the messages run, then the input norms
//!    (a windowed visit's one norm, three times where the messages ran; a windowless visit's q,
//!    k and v norms);
//! 4. the projections of q, k, v, the relative rows, the sink logits and the output gate (and a
//!    windowless visit's conv taps), one launch with the input norms (`norm_proj`) where q, k, v,
//!    rel and gate are Q8_0 and the sinks and taps F32, then one launch (`qk_clip`) for the k and
//!    v short convs on the visit's ring, the epilogues and the f16 append, the rel-bias attention
//!    with the per-query sink (`rel_bias`), the sigmoid output gate, the output projection and
//!    its post conv (one launch where the projection is Q8_0, `conv_tail`);
//! 5. the block join: a visit of a block's first layer banks the stream and the attention output
//!    is the new stream; any other adds the two (the add is in the output projection's launch
//!    where that runs the post conv);
//! 6. the feed-forward block in the three parts a placed body attaches its host tier between:
//!    the front ([`Walk::ffn_front`]: the mix, the ffn controller where the messages run, the
//!    ffn norm and the router), the shadow ([`Walk::ffn_shadow`]: the card's slots, every expert
//!    resident, and in the sum's launch the post conv and the stream's sum) and the back
//!    ([`Walk::ffn_back`], where the host tier made the sum: the post conv and the stream's sum).
//!
//! After the last visit the head's mix of the banked blocks and the stream is the output head's
//! input; the head softcaps the logits and writes the padded columns past the unpadded
//! vocabulary at [`PAD_LOGIT`], so the argmax reads the vocabulary alone.
//!
//! LoopCD-Hidden (`BLOOMERY_INK2_LOOPCD`, [`GpuModel::set_loopcd`]) touches two points of the walk:
//! the end of the reference pass, where the stream is kept ([`Walk::pass_edge`]), and the
//! loop→coda boundary, where the stream past the last pass becomes `h + ω (h − h_b)` before the
//! coda's first layer reads it, its mix and the block it banks alike ([`Walk::loop_boundary`]).
//! Off, nothing of it launches.
//!
//! A layer of other site types, and a step under the imatrix collector (which reads each site's
//! normed input), runs a launch an input (the norm, and the q8_1 form its K-quant and i-quant sites
//! share: [`StepSites`]) and a launch a projection. Every mix of the step
//! is the step mix's launch pair. A prompt runs as the rows pass ([`pass`]): the same walk over
//! up to [`place::PASS_ROWS`] rows a launch, the stores left where that many steps leave them.

use super::route::{self, N_USED, Route, RouteOut};
use super::seat::Media;
use super::state::{self, StepIn, VisitStore, WORD_POS, WORD_RING, WORD_TOKEN};
use crate::arch::hybrid::{Acts, DecodeInput, GqaCx, Site};
use crate::arch::site_rows::{SiteOut, SiteRows, StepSites};
use crate::attn_res::{AttnResKernels, AttnResNormedArgs, MAX_NQ, MAX_VECS};
use crate::attn_res_step::{AttnResStepKernels, MixStepScratch};
use crate::card_leg::{CardLeg, LegBufs, LegRun, LegShape, LegStacks, QuantRun};
use crate::checkpoint::{self, Checkpoints};
use crate::draft_taps::DraftTaps;
use crate::flash_gqa::{FlashGqaKernels, window_segments};
use crate::folder::Model;
use crate::fused::FusedKernels;
use crate::gemm::Gemm32Kernels;
use crate::head::Head;
use crate::host::StepLeg;
use crate::host::placed::PlacedHost;
use crate::host::swap::Residency;
use crate::host::swap_source::{DEADLINE, LIVE_DELAY, ResidencySpec, hosted_stacks_named};
use crate::kquant::Act;
use crate::linear::conv_res::{ConvResArgs, ConvResKernels};
use crate::linear::conv_tail::{CardAccConvArgs, ConvTailKernels, GemvConvArgs, TailConvArgs};
use crate::linear::out_gate::{OutGateArgs, OutGateKernels};
use crate::loop_control::{LoopControlArgs, LoopControlKernels, MAX_MODULES, scratch_len};
use crate::model::{
    ChainBody, GpuModel, HostServed, block_count, refuse_reserve_past, refuse_scratch_past,
    stage_run,
};
use crate::norm_proj::{self, F32Site, NormProjArgs, NormProjKernels, Q8Site};
use crate::norm_proj_bf16::{self, Bf16Site, NormProjBf16Args, NormProjBf16Kernels};
use crate::q38::{EmbedIo, Q38Kernels};
use crate::qk_clip::{CONV_TAPS, QkClipArgs, QkClipConv, QkClipKernels};
use crate::rel_bias::{REL, RelBiasArgs, RelBiasKernels};
use crate::route_norm::{self, RouteNormArgs, RouteNormKernels, RouteNormOut};
use crate::routed_block::RouteIn;
use crate::site::{self, ByNameKernels, SiteTy};
use crate::tensor::{PartedBuffer, Q8Act, Window, WindowMut, copy_row};
use crate::weights::Weights;
use crate::{Gpu, GpuError};
use bloomery_levers::{
    ChurnHosting, HostCfg, INK2_LOOPCD, INK2_LOOPCD_MAX, INK2_LOOPCD_REF, INK2_PASSES, Ink2PassAct,
    ResidencyHold,
};
use chain::linear::Ring;
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::{Split, TensorInfo};
use model::arch::Arch;
use model::arch::inkling2::hparams::{Dialect, Hparams, Loop};
use model::arch::inkling2::names::{self, Ctrl, CtrlPart, Inp};
use model::arch::inkling2::place::{self, Inputs};
use model::arch::models::{LoopSpec, OutGate, Visit, visits};
use model::placement::accepts::{self, Program};
use model::placement::kernels::DownForms;
use model::placement::{CardFormat, Plan};
use placed::{LOAD_ROWS, Open, Placed, PlacedPass, StepWalk, placed_map};
use runtime::layer::hosted;
use runtime::seqstate::{Floors, Kept, Price, Take};
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

#[path = "loop_cd.rs"]
mod loop_cd;
#[path = "pass.rs"]
pub(super) mod pass;
#[path = "placed.rs"]
pub(super) mod placed;
#[path = "rooms.rs"]
pub(super) mod rooms;
use loop_cd::{LoopCdArgs, LoopCdKernels};

/// What a placed load is made from, and its stage card: `None` on the whole-card load.
type PlacedOpen<'a> = Option<(Open<'a>, usize)>;

const WHAT: &str = "inkling2::Body::load";
const STEP: &str = "inkling2 step";
const OPEN: &str = "inkling2 GpuModel::open";
const ROLLBACK: &str = "inkling2::Body::rollback";

/// The spacing of a prompt call's inner checkpoints: none. A call takes a checkpoint at its start
/// and at its end ([`Checkpoints::marks`]), and the sequence holds the two newest
/// ([`runtime::seqstate::Price::budget`] of a ledger with no spacing): the prefix mark a prompt
/// call is cut at ([`bloomery_gpu::checkpoint::Marked`]) and the call's end. A point is the conv
/// rings and the windowed visits' last `window - 1` keys ([`Body::checkpoint`]), so it restores
/// however far the stores were written past it.
pub const CHECKPOINT_EVERY: u32 = 0;

/// The visits a file of `hp` walks, in run order ([`visits`] over its loop).
fn visits_of(hp: &Hparams) -> Vec<Visit> {
    visits(
        hp.n_layer,
        hp.loop_.map(|lp| LoopSpec {
            core_start: lp.core_start as u32,
            core_end: lp.core_end as u32,
            passes: lp.passes as u32,
            gate_rank: Some(lp.gate_rank as u32),
            damp: false,
            later_window: None,
        }),
    )
}

/// Every visit's stores as a load of `hp` at `ctx` positions sizes them ([`state::shapes`]), the
/// conv rings built for `window` (the verify window; `None` the captured verify's): the one
/// place the stores and a checkpoint's price are sized, so a plan that reserves the host for the
/// sequence's checkpoints ([`checkpoint_price`]) and the load that makes them cannot differ.
fn store_shapes(
    hp: &Hparams,
    visits: &[Visit],
    ctx: usize,
    window: Option<place::WideVerify>,
) -> Vec<state::StoreShape> {
    let pass = window.map_or(runtime::stores::PASS_ROWS, place::WideVerify::rows);
    let kvw = hp.n_head_kv[0] * HEAD;
    state::shapes(
        visits.iter().map(|v| hp.windowed[v.layer as usize]),
        (hp.n_head_kv[0], HEAD),
        (hp.swa, ctx),
        (Ring::with_pass(hp.conv, pass), 2 * kvw + 2 * hp.n_embd),
    )
}

/// What one checkpoint of a load of `hp` at `ctx` positions costs on the host and how a prompt
/// call spaces them ([`CHECKPOINT_EVERY`]): the conv rings of every visit and, where a visit's
/// planes ring, the window rows of each ([`state::ring_window`]). The figure every sequence's
/// `Checkpoints` is made with ([`Body::open`]) and a plan's host reserve prices
/// (`residency38::reserve_checkpoints`), so the two cannot differ. Refused by name for a file
/// whose window the point's copy does not hold ([`checkpoint::RingWindow`]).
pub fn checkpoint_price(
    hp: &Hparams,
    ctx: usize,
    window: Option<place::WideVerify>,
) -> Result<Price, GpuError> {
    let shapes = store_shapes(hp, &visits_of(hp), ctx, window);
    let lens: Vec<usize> = shapes.iter().map(|s| s.conv).collect();
    match state::ring_window(&shapes, hp.swa) {
        Some(win) => {
            win.check()?;
            Ok(checkpoint::price_windowed(&lens, &win, CHECKPOINT_EVERY))
        }
        None => Ok(checkpoint::price(&lens, CHECKPOINT_EVERY)),
    }
}

/// The mixes' and the controllers' fixed epsilon (`inkling2.cpp`'s `mix` and `control`).
const MIX_EPS: f32 = 1e-6;
/// A head's values: the query, key and value rows'.
const HEAD: usize = 128;
/// The query heads a key head the rel-bias entries take: the Mini's three or the Small's six.
const GROUPS: [usize; 2] = [3, 6];
/// The types the dense sites launch: the files' Q8_0 projections, the K-quant and IQ4_XS ones of the
/// dynamic mixes and their f32 and BF16 ones (`model::arch::coverage` pins the attention matrices to
/// them).
pub(super) const DENSE_TYPES: &[SiteTy] = &[
    SiteTy::Q8_0,
    SiteTy::Q4K,
    SiteTy::Q5K,
    SiteTy::Q6K,
    SiteTy::Iq4Xs,
    SiteTy::F32,
    SiteTy::Bf16,
];
// The shadow's sum is the eight-slot entry's.
const _: () = assert!(N_USED == crate::card_slots::SLOTS_8);
/// The logit the head writes at a padded column: far under any softcapped logit, finite, so the
/// argmax reads the unpadded vocabulary and the finite argmax's check holds.
pub const PAD_LOGIT: f32 = -1.0e30;
/// What a refusal of a gate or up stack names.
const GATE_UP_ROLE: &str = "a resident fused-w13 half of NVFP4 planes, MXFP8 planes, Q8_0 \
     blocks or an i-quant or K-quant stack the common card leg's gate·up arm reads";
/// What a refusal of a down stack names.
const DOWN_ROLE: &str = "a resident down stack of NVFP4 planes, MXFP8 planes, Q8_0 blocks or a \
     type the common card leg's down arm reads (the 32-value blocks of Q2_0, IQ4_NL and Q5_1, the \
     128-value blocks of the K-quants and the i-quants)";
/// A layer's attention projections a BF16 file tensor of the name loads in its stored words for
/// ([`dense_card`], which names the token embedding and the head beside them).
const RAW_SITES: &[&str] = &[
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_rel.weight",
    "attn_gate.weight",
    "attn_output.weight",
];

/// The stages [`Body::arm_taps`] keeps of every visit, in this order, each named as the reference
/// names that visit's node (`<stage>-<slot>`): the q, k and v rows and the relative rows after
/// their epilogue, the attention's output before its gate, the attention block's output after
/// its post conv, the feed-forward's input, the routed sum, the feed-forward's output after its
/// post conv and the visit's output. A stage is [`Body::tap_widths`] values wide.
pub const TAP_STAGES: [&str; 10] = [
    "Qcur",
    "Kcur",
    "Vcur",
    "Rcur",
    "kqv_out",
    "attn_out",
    "ffn_inp",
    "ffn_moe_out",
    "ffn_out",
    "l_out",
];

/// The message rows of the four-query message mix: the reference's `(attn, mlp)` and `(k, v)`
/// row pairs in that order, so the q, ffn, k and v messages.
const MSG_Q: usize = 0;
const MSG_FFN: usize = 1;
const MSG_K: usize = 2;
const MSG_V: usize = 3;
/// The message row of each attention module (q, k, v).
const MSG_ATTN: [usize; MAX_MODULES] = [MSG_Q, MSG_K, MSG_V];

/// A core layer's message controllers: each module's down, gain and forget rows (q, k, v, ffn),
/// and the layer's four message queries, staged at load in
/// the order [`MSG_Q`], [`MSG_FFN`], [`MSG_K`], [`MSG_V`].
struct Controls {
    w: [[String; 3]; 4],
    queries: DeviceBuffer<f32>,
}

/// One stored layer's resident pieces; its visits share them.
struct Layer {
    windowed: bool,
    q: Site,
    k: Site,
    v: Site,
    rel: Site,
    sink: Site,
    gate: Site,
    o: Site,
    /// A windowless layer's k and v conv-tap projections.
    taps: Option<[Site; 2]>,
    /// The q, k and v input norms: the windowed layer's one norm three times.
    norms: [String; 3],
    /// The attention mix's query rows and their count; layer 0 reads the stream.
    attn_query: Option<(String, usize)>,
    ffn_query: String,
    ffn_norm: String,
    q_clip: String,
    rel_clip: String,
    /// The bias table as the rel-bias entries read it, `[REL][extent]`.
    bias: DeviceBuffer<f32>,
    extent: usize,
    /// The k, v, attention-post and ffn-post conv filters.
    convs: [String; 4],
    router: String,
    probs_b: String,
    /// The routed stacks on the card (gate half, up half, down): every expert of the layer on the
    /// whole-card load, the plan's card share of them (the id prefix `[0, n_card)`) on a placed
    /// load's layer that holds one, and `None` on a load whose experts are all the host's
    /// ([`placed`]).
    stacks: Option<[String; 3]>,
    ctrl: Option<Controls>,
    /// The input norms and the projections run as one launch ([`norm_proj_fits`]).
    norm_proj: bool,
}

impl Layer {
    fn sites(&self) -> Vec<&Site> {
        let mut out = vec![
            &self.q, &self.k, &self.v, &self.rel, &self.sink, &self.gate, &self.o,
        ];
        if let Some(t) = &self.taps {
            out.extend(t.iter());
        }
        out
    }
}

/// The widths of a visit: the model's and the attention's, every layer's the same (refused at
/// load otherwise).
#[derive(Clone, Copy)]
struct Dims {
    n: usize,
    n_head: usize,
    n_kv: usize,
    taps: usize,
    /// The visits' conv ring: `taps` taps over the verify window the load was built for. Every
    /// launch that reads or writes a ring, every store's size and [`Body::rollback_reach`] take it
    /// from here, so the ring's rows are one value.
    ring: Ring,
    window: usize,
    ff: usize,
    n_expert: usize,
    rank: usize,
    /// The conv ring's channels and the four convs' bases in it.
    ch: usize,
    bases: [usize; 4],
}

/// The kernels the step launches beside the `Gpu`'s own.
struct Kernels {
    /// A dense site's gemv by its type: a step's row, and a verify's rows ([`site::ByName`]).
    by: ByNameKernels,
    g32: Gemm32Kernels,
    /// An input's norm and its q8_1 form in one launch, for a layer whose projections run a site at a
    /// time ([`StepSites`]).
    fused: FusedKernels,
    flash: FlashGqaKernels,
    q38: Q38Kernels,
    mix: AttnResKernels,
    step_mix: AttnResStepKernels,
    proj: NormProjKernels,
    proj_bf16: NormProjBf16Kernels,
    ctrl: LoopControlKernels,
    conv: ConvResKernels,
    /// The post convs run in the tails of the output projection and the card sum.
    tail: ConvTailKernels,
    clip: QkClipKernels,
    rel: RelBiasKernels,
    out_gate: OutGateKernels,
    router: Route,
    /// The feed-forward norm, its q8_1 form and the router in one launch, where the router is the
    /// 128-expert instance and the model's width is one the launch takes
    /// ([`route_norm::takes_width`]); `None` runs the norm, the router and the card leg's
    /// quantize as three launches.
    route_norm: Option<RouteNormKernels>,
    leg: CardLeg,
    /// The LoopCD-Hidden boundary step ([`loop_cd`]).
    loop_cd: LoopCdKernels,
}

impl Kernels {
    /// The kernels for `n_expert` experts and a model `n` wide.
    fn load(gpu: &Gpu, n_expert: usize, n: usize) -> Result<Kernels, GpuError> {
        let ctx = gpu.context();
        let router = Route::load(ctx, n_expert)?;
        Ok(Kernels {
            by: ByNameKernels::load(gpu)?,
            g32: Gemm32Kernels::load(ctx)?,
            fused: FusedKernels::load(ctx)?,
            flash: FlashGqaKernels::load(ctx)?,
            q38: Q38Kernels::load(ctx)?,
            mix: AttnResKernels::load(ctx)?,
            step_mix: AttnResStepKernels::load(ctx)?,
            proj: NormProjKernels::load(ctx)?,
            proj_bf16: NormProjBf16Kernels::load(ctx)?,
            ctrl: LoopControlKernels::load(ctx)?,
            conv: ConvResKernels::load(ctx)?,
            tail: ConvTailKernels::load(ctx)?,
            clip: QkClipKernels::load(ctx)?,
            rel: RelBiasKernels::load(ctx)?,
            out_gate: OutGateKernels::load(ctx)?,
            // The three-launch front is the one the 384-expert router always runs, and any width
            // the fused entry refuses runs the same: selected here, once, never at a step.
            route_norm: match &router {
                Route::E128(_) if route_norm::takes_width(n) => Some(RouteNormKernels::load(ctx)?),
                Route::E128(_) | Route::E384(_) => None,
            },
            router,
            leg: CardLeg::load(gpu)?,
            loop_cd: LoopCdKernels::load(ctx)?,
        })
    }
}

/// What the fused feed-forward front ([`RouteNormKernels`]) and the card leg behind it keep beside
/// the step's rows.
struct FrontBufs {
    /// The normed row's q8_1 planes, which the fused launch writes for the card leg.
    act: Q8Act,
    /// The fused launch's block ticket, zero between launches.
    ticket: DeviceBuffer<u32>,
    /// The card leg's down rows where it reads `act`.
    down: DeviceBuffer<f32>,
}

impl FrontBufs {
    /// The buffers for a model `n` wide. Load-time only.
    fn new(stream: &CudaStream, n: usize) -> Result<FrontBufs, GpuError> {
        Ok(FrontBufs {
            act: Q8Act::with_k(stream, 1, n)?,
            ticket: DeviceBuffer::zeroed(stream, 1)?,
            down: DeviceBuffer::zeroed(stream, N_USED * n)?,
        })
    }

    fn bytes(&self) -> usize {
        self.act.device_bytes() + self.ticket.num_bytes() + self.down.num_bytes()
    }
}

/// The step's row buffers, one row each.
struct Scratch {
    emb: DeviceBuffer<f32>,
    /// The running stream.
    x: DeviceBuffer<f32>,
    /// The attention mix's rows (three on a windowless visit).
    mix: PartedBuffer<f32, 3>,
    /// The message mix's four rows.
    msg: PartedBuffer<f32, MAX_NQ>,
    /// The q, k and v controllers' outputs, and the controllers' down rows.
    ctl: [DeviceBuffer<f32>; MAX_MODULES],
    h: DeviceBuffer<f32>,
    /// The q, k and v inputs normed.
    xn: [DeviceBuffer<f32>; 3],
    q: DeviceBuffer<f32>,
    r: DeviceBuffer<f32>,
    sinks: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    k_raw: DeviceBuffer<f32>,
    v_raw: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    k_taps: DeviceBuffer<f32>,
    v_taps: DeviceBuffer<f32>,
    attn: DeviceBuffer<f32>,
    part_v: DeviceBuffer<f32>,
    part_ms: DeviceBuffer<f32>,
    gated: DeviceBuffer<f32>,
    o: DeviceBuffer<f32>,
    attn_out: DeviceBuffer<f32>,
    ffn_inp: DeviceBuffer<f32>,
    fmix: DeviceBuffer<f32>,
    fctl: DeviceBuffer<f32>,
    fxn: DeviceBuffer<f32>,
    /// The fused feed-forward front's own buffers, where the body loaded it.
    front: Option<FrontBufs>,
    moe: DeviceBuffer<f32>,
    /// A placed layer's card slots' weighted sum, which the host's joins to make `moe`.
    cacc: DeviceBuffer<f32>,
    ffn_out: DeviceBuffer<f32>,
    /// The banked block inputs, `n` apart, and the message bank and its last row.
    banks: DeviceBuffer<f32>,
    msg_bank: DeviceBuffer<f32>,
    bank_last: DeviceBuffer<f32>,
    /// The prelude's stream, which every pass past the first restarts from.
    prelude: DeviceBuffer<f32>,
    /// The stream saved at the end of LoopCD-Hidden's reference pass ([`LoopCd`]), read at the
    /// loop→coda boundary.
    h_ref: DeviceBuffer<f32>,
    /// The head's padded columns' constant.
    pad: DeviceBuffer<f32>,
    route: RouteOut,
    leg: LegBufs,
    /// The step mixes' statistics and tickets.
    mix_step: MixStepScratch,
}

impl Scratch {
    /// The step's buffers for `router`'s instance, with the fused front's own (`fused`) where the
    /// body runs that launch, the card leg's buffers holding the slots' columns in each form of
    /// `downs` (the forms the load's down stacks read, [`leg_down_forms`]). Load-time only.
    fn new(
        stream: &CudaStream,
        d: &Dims,
        pad: usize,
        router: &Route,
        (fused, downs): (bool, DownForms),
    ) -> Result<Scratch, GpuError> {
        let z = |len: usize| -> Result<DeviceBuffer<f32>, GpuError> {
            Ok(DeviceBuffer::zeroed(stream, len.max(1))?)
        };
        let n = d.n;
        let (q, kv, r) = (d.n_head * HEAD, d.n_kv * HEAD, d.n_head * REL);
        let segs = window_segments(d.window).max(window_segments(0));
        let leg = LegShape {
            cap: 1,
            slots_per_col: N_USED,
            n,
            ff: d.ff,
        };
        Ok(Scratch {
            emb: z(n)?,
            x: z(n)?,
            mix: PartedBuffer::zeroed(stream, [n; 3])?,
            msg: PartedBuffer::zeroed(stream, [n; MAX_NQ])?,
            ctl: [z(n)?, z(n)?, z(n)?],
            h: z(scratch_len(MAX_MODULES, 1, d.rank.max(1)))?,
            xn: [z(n)?, z(n)?, z(n)?],
            q: z(q)?,
            r: z(r)?,
            sinks: z(d.n_head)?,
            gate: z(q)?,
            k_raw: z(kv)?,
            v_raw: z(kv)?,
            k: z(kv)?,
            v: z(kv)?,
            k_taps: z(d.n_kv * d.taps)?,
            v_taps: z(d.n_kv * d.taps)?,
            attn: z(q)?,
            part_v: z(d.n_head * segs * HEAD)?,
            part_ms: z(d.n_head * segs * 2)?,
            gated: z(q)?,
            o: z(n)?,
            attn_out: z(n)?,
            ffn_inp: z(n)?,
            fmix: z(n)?,
            fctl: z(n)?,
            fxn: z(n)?,
            front: fused.then(|| FrontBufs::new(stream, n)).transpose()?,
            moe: z(n)?,
            cacc: z(n)?,
            ffn_out: z(n)?,
            banks: z(MAX_VECS * n)?,
            msg_bank: z(MAX_VECS * n)?,
            bank_last: z(n)?,
            prelude: z(n)?,
            h_ref: z(n)?,
            pad: DeviceBuffer::from_host(
                stream,
                &vec![PAD_LOGIT; (pad * pass::rows::VERIFY_ROWS).max(1)],
            )?,
            route: router.new_out(stream)?,
            leg: LegBufs::for_downs(stream, leg, downs)?,
            mix_step: MixStepScratch::new(stream, n)?,
        })
    }

    fn bytes(&self) -> usize {
        let bufs = [
            &self.emb,
            &self.x,
            &self.h,
            &self.q,
            &self.r,
            &self.sinks,
            &self.gate,
            &self.k_raw,
            &self.v_raw,
            &self.k,
            &self.v,
            &self.k_taps,
            &self.v_taps,
            &self.attn,
            &self.part_v,
            &self.part_ms,
            &self.gated,
            &self.o,
            &self.attn_out,
            &self.ffn_inp,
            &self.fmix,
            &self.fctl,
            &self.fxn,
            &self.moe,
            &self.cacc,
            &self.ffn_out,
            &self.banks,
            &self.msg_bank,
            &self.bank_last,
            &self.prelude,
            &self.h_ref,
            &self.pad,
        ];
        bufs.iter().map(|b| b.num_bytes()).sum::<usize>()
            + self.mix.whole().num_bytes()
            + self.msg.whole().num_bytes()
            + self
                .ctl
                .iter()
                .chain(&self.xn)
                .map(DeviceBuffer::num_bytes)
                .sum::<usize>()
            + self.leg.bytes()
            + self.mix_step.bytes()
            + self.route.bytes()
            + self.front.as_ref().map_or(0, FrontBufs::bytes)
    }
}

/// LoopCD-Hidden on a loaded body ([`GpuModel::set_loopcd`]): the stream past the core's last pass
/// becomes `h + ω (h − h_b)`, `h_b` the core's output after pass `reference`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopCd {
    /// ω, the strength: finite, not negative.
    pub omega: f32,
    /// The reference pass `b`, 1 or 2.
    pub reference: u32,
}

/// The Inkling 2 chain over one or more resident sequences on one card.
pub struct Body {
    pub(super) hp: Hparams,
    d: Dims,
    pub(super) visits: Vec<Visit>,
    layers: Vec<Layer>,
    pub(super) stores: Vec<VisitStore>,
    pub(super) shapes: Vec<state::StoreShape>,
    k: Kernels,
    acts: Acts,
    s: Scratch,
    step_in: StepIn,
    /// The rows of the windowed visits' rings, 0 when none rings.
    ring: u32,
    /// Whether the visits of a pass past the first run their messages: always on a serving
    /// load; [`Body::set_messages`] turns them off for a gate's clause.
    messages: bool,
    /// LoopCD-Hidden at the loop→coda boundary ([`GpuModel::set_loopcd`]): `None` off.
    loopcd: Option<LoopCd>,
    /// Each visit's [`TAP_STAGES`] at the step's position, armed by [`Body::arm_taps`].
    taps: Option<DeviceBuffer<f32>>,
    /// A block draft's taps ([`GpuModel::set_draft_taps`]): the rows entering the visits it
    /// names, and the visit count for the final normed row.
    draft: Option<DraftTaps>,
    /// Each visit's routed ids and weights from the host, armed by [`Body::force_picks`].
    forced: Option<Forced>,
    /// The position the stores stand at: the next step's or pass's.
    pub(super) held: u32,
    /// One past the highest position any step or pass wrote to the windowed visits' K/V rings
    /// since the last reset or restore. A rollback leaves it where it is, so the depth of a later
    /// one is measured from it ([`runtime::stores::ring_floor`]); a restore puts a checkpoint's
    /// window rows back, so the rings stand at that position and `end` is
    /// [`runtime::stores::ring_written_end`] of it.
    pub(super) end: u32,
    /// One past the highest position written to the conv rings since the last reset or restore.
    /// It is `end` until a restore puts a checkpoint's rings back: they stand at that position,
    /// so [`Body::rollback_floor`] measures the conv ring's depth from here and the window
    /// rings' from `end`.
    pub(super) conv_end: u32,
    /// Each visit's conv ring and each ring visit's K and V rows of the keys below the point,
    /// copied to the host at a prompt call's start and end ([`Checkpoints`]). A windowless
    /// visit's K/V planes hold every position, so a point needs none of them.
    pub(super) ckpt: Checkpoints,
    pub(super) ctx: usize,
    /// The prompt pass's buffers and kernels ([`pass`]).
    pass: Option<pass::Pass>,
    /// A verify's own buffers beside the pass's ([`pass::rows`]).
    verify: Option<pass::rows::VerifyBufs>,
    /// The host tier and the host embedding of a placed load ([`placed`]); `None` on the
    /// whole-card load.
    placed: Option<Placed>,
    /// The windowless visits' K/V rooms of a load whose plan spreads its experts at a floor
    /// ([`rooms`]); `None` where the planes are flat.
    pub(super) kv_rooms: Option<rooms::KvRooms>,
    /// What a reset restores of the experts a sequence past the floor demoted, and its counters
    /// ([`rooms::KvGiveback`]); off at the load.
    giveback: rooms::GiveBackState,
    /// A media load's staging of a call's rows and its record of the images the sequence holds
    /// ([`GpuModel::enable_media`], [`super::seat`]); `None` on a text load.
    pub(super) media: Option<Media>,
}

impl GpuModel<Body> {
    /// Tap the rows entering `visits` (strictly rising, each at most the visit count; the visit
    /// count is the final normed row) from the next walk on, one row a tap: the step's row, a
    /// verify's rows, a prompt pass's ([`GpuModel::draft_taps_rows`]). The taps hold a prompt
    /// pass's rows ([`Body::pass_rows`]), a verify's at the most. The captured step is dropped
    /// first, so the next one records the copies. The host memory a prompt pass's reads land in is
    /// sized and written here ([`DraftTaps::warm_host`]), before the load says ready. Refused by
    /// name on a placed load: its step walk carries no taps.
    pub fn set_draft_taps(&mut self, visits: &[usize]) -> Result<(), GpuError> {
        const WHAT_S: &str = "inkling2::set_draft_taps";
        self.drop_captures();
        let (gpu, _, body) = self.body_parts(WHAT_S)?;
        if body.placed.is_some() && !visits.is_empty() {
            return Err(GpuError::state(
                WHAT_S,
                "a whole-card load (a placed step carries no taps)",
            ));
        }
        if body.media.is_some() && !visits.is_empty() {
            return Err(GpuError::state(
                WHAT_S,
                "a text load (an image with a draft is refused: a media load takes no draft's taps)",
            ));
        }
        body.draft = None;
        if visits.is_empty() {
            return Ok(());
        }
        let free = gpu.alloc_room()?;
        let rows = body.pass_rows().max(pass::rows::VERIFY_ROWS).max(1);
        let mut t = DraftTaps::new(
            gpu.stream(),
            visits,
            body.visits.len() + 1,
            (body.d.n, rows),
            free,
        )?;
        t.plan(1);
        t.warm_host(rows)?;
        body.draft = Some(t);
        Ok(())
    }

    /// The last step's tapped row, the taps in the order they were named. Blocking; refused by
    /// name with no taps set.
    pub fn draft_taps(&mut self) -> Result<&[f32], GpuError> {
        self.draft_taps_rows(1)
    }

    /// The first `rows` rows of the last walk's draft taps, each [`GpuModel::draft_tap_width`]
    /// values (the taps in the order they were named): a verify's rows, a prompt pass's, a
    /// step's one, borrowed from the taps' pinned readback buffer. Blocking; refused by name
    /// with no taps set, and past the rows the last walk laid in.
    pub fn draft_taps_rows(&mut self, rows: usize) -> Result<&[f32], GpuError> {
        const WHAT_T: &str = "inkling2::draft_taps_rows";
        let (gpu, _, body) = self.body_parts(WHAT_T)?;
        body.draft
            .as_mut()
            .ok_or(GpuError::state(WHAT_T, "taps set (set_draft_taps)"))?
            .read_into(gpu.stream(), 0, rows)
    }

    /// The values of one position's draft tap row; 0 with no taps set.
    pub fn draft_tap_width(&self) -> Result<usize, GpuError> {
        const WHAT_W: &str = "inkling2::draft_tap_width";
        Ok(self
            .body(WHAT_W)?
            .draft
            .as_ref()
            .map_or(0, DraftTaps::width))
    }

    /// The visits the draft's taps read, as [`GpuModel::set_draft_taps`] named them; `None` with
    /// none set.
    pub fn draft_layers(&self) -> Result<Option<&[usize]>, GpuError> {
        const WHAT_L: &str = "inkling2::draft_layers";
        Ok(self.body(WHAT_L)?.draft.as_ref().map(DraftTaps::layers))
    }

    /// LoopCD-Hidden from the next step, prompt pass or verify on ([`LoopCd`]): before the coda's
    /// first layer reads the stream past the core's last pass, the stream becomes
    /// `h + ω (h − h_b)`, `h_b` the core's output after pass `reference`. An ω of 0 turns it off, and
    /// a load starts off. The captured chains are dropped first, so the next graph run records the
    /// rule's copy and launch, or neither. Refused by name, nothing changed: an ω that is negative,
    /// not finite or past the lever's range, a reference that is not 1 or 2, a trunk that does not
    /// loop, and a reference pass with no pass after it (the rule would read the last pass's own
    /// output).
    pub fn set_loopcd(&mut self, omega: f32, reference: u32) -> Result<(), GpuError> {
        const WHAT_S: &str = "inkling2::set_loopcd";
        self.body_parts(WHAT_S)?.2.refuse_loopcd(omega, reference)?;
        self.drop_captures();
        self.body_parts(WHAT_S)?.2.loopcd = (omega != 0.0).then_some(LoopCd { omega, reference });
        Ok(())
    }

    /// The rows the prompt pass's routed GEMMs read from the next prompt call on
    /// (`BLOOMERY_INK2_PASS_ACT`): FP4 planes for both roles (`full`, how a load starts), for the
    /// gate·up alone, or q8 blocks for both (`exact`), on the layers whose experts are NVFP4. A
    /// decode step and a verify read none of them. A load with no prompt pass has nothing to set
    /// and takes any word.
    pub fn set_pass_act(&mut self, act: Ink2PassAct) -> Result<(), GpuError> {
        const WHAT_S: &str = "inkling2::set_pass_act";
        if let Some(pass) = self.body_parts(WHAT_S)?.2.pass.as_mut() {
            pass.set_act(act);
        }
        Ok(())
    }

    /// The whole model of `file` (a GGUF split, or a checkpoint folder's header and part source)
    /// resident on `gpu`, plus the output head: the dense sites and the f32 tables as the file holds
    /// them, a BF16 attention projection, token embedding and head in their stored words
    /// ([`dense_card`]), each routed layer's fused gate·up stack split at upload into its gate and
    /// up halves (a Q8_0 layer's stacks loaded in the leg's blocks), the visits' stores of `ctx`
    /// positions (a windowed visit's ring of its window), the step scratch. The model takes the
    /// file and closes it once the weights are resident.
    ///
    /// Refused by name: a file of llama.cpp master's loop dialect, a router other than 128
    /// experts and the top 8, layers whose widths differ, a group other than three query heads a
    /// key head, a file whose tensors and prompt pass ([`place::pass_bytes`]) exceed the card's
    /// free bytes.
    pub fn open(gpu: Gpu, file: impl Into<Model>, ctx: usize) -> Result<GpuModel<Body>, GpuError> {
        GpuModel::<Body>::open_with(gpu, file, ctx, None)
    }

    /// [`GpuModel::<Body>::open`] with the visits' conv rings built for the verify window
    /// `window` (`BLOOMERY_RECALL_WIDE`) where one is given, so a rollback of up to that many
    /// positions below the written end finds every input its next step reads
    /// ([`Body::rollback_reach`]); `None` builds the captured verify's ring.
    pub fn open_with(
        gpu: Gpu,
        file: impl Into<Model>,
        ctx: usize,
        window: Option<place::WideVerify>,
    ) -> Result<GpuModel<Body>, GpuError> {
        let (file, origin) = file.into().into_whole();
        let n_layers = block_count(&file, OPEN)?;
        let hp = Hparams::read(&file).map_err(|e| GpuError::plan(WHAT, e))?;
        let reserve = place::pass_bytes(
            &pass::shape_of(&hp, &file)?,
            place::pass_rows(ctx),
            crate::NATIVE_FP4,
        );
        let (free, total) = gpu.mem_info()?;
        let bytes: u64 = file.iter_tensors().map(|(_, t)| t.nbytes).sum();
        if usize::try_from(bytes + reserve).map_or(true, |b| b > free) {
            return Err(GpuError::shape(
                OPEN,
                format!(
                    "the file's tensors are {bytes} B and the prompt pass {reserve} B; the card \
                     has {free} of {total} B free: the body holds the whole model on one card"
                ),
            ));
        }
        GpuModel::load_blocks_from(
            gpu,
            &file,
            (origin.bytes(), &dense_card),
            ctx,
            0..n_layers,
            true,
            |stream, w| prepare_stacks(stream, w, &hp),
            |gpu, w, stacks| {
                Body::load(
                    gpu,
                    &file,
                    w,
                    (hp.clone(), ctx, window),
                    (Some(stacks), None),
                )
            },
        )
    }
}

impl GpuModel<Body> {
    /// Card `card` of `plan`, which `inputs` made, resident: the dense trunk, the stores at the
    /// plan's `ctx_max`, each layer's card share of the routed experts (the id prefix
    /// `[0, n_card)`, its fused gate·up stack split into the halves the card leg reads; none on a
    /// file whose stacks the card leg does not run), the host tier over every routed layer and the
    /// embedding as a host row ([`placed`]). The step walks the file's visits, a looped trunk's
    /// included: a layer's host service is asked once a visit. The load runs no residency
    /// machine ([`GpuModel::<Body>::open_placed_with`] runs one). The prompt runs as the prompt
    /// pass over the host tier's batch ([`placed`]) when the card has room for the pass's buffers
    /// beside the load; a load with none steps its prompt one id at a time
    /// ([`Body::pass_rows`] is 0). Refused by name: a plan of other than one
    /// stage card running every layer, a plan whose head is on no card, an expert tier card, a
    /// layer whose experts the card holds whole, a card share of a stack the card leg does not
    /// run, pass buffers past the plan's reserve for them, and scratch past the plan's term for it.
    pub fn open_placed(
        file: Split,
        plan: &Plan<'_>,
        inputs: &Inputs,
        card: usize,
        host: HostCfg,
    ) -> Result<GpuModel<Body>, GpuError> {
        GpuModel::<Body>::open_placed_with(file, plan, inputs, card, host, Residency::Off)
    }

    /// The bytes the prompt pass takes on the stage card beside the load's own, at `rows` rows
    /// of `shape` over the hosted layers' card counts `counts`: the pass's own buffers
    /// ([`place::pass_bytes`], the bytes a plan of the file keeps for them,
    /// [`Inputs::pass_reserve`]) and the placed side's ([`PlacedPass::bytes_at`]), which no plan
    /// term counts. [`Body::attach_pass`] holds the card's room at the load to this figure and
    /// makes no pass under it; [`GpuModel::<Body>::residency_hold`] reads it over a plan's.
    #[must_use]
    pub fn pass_need(
        shape: &place::PassShape,
        rows: usize,
        counts: impl IntoIterator<Item = usize>,
    ) -> u64 {
        place::pass_bytes(shape, rows, crate::NATIVE_FP4)
            + PlacedPass::bytes_at(shape, rows, counts) as u64
    }

    /// The first fact of the mixed load of `plan`, made from `inputs` for the stage card, that
    /// keeps the residency machine off it; `None` on a load the machine runs over, a looped trunk
    /// among them ([`Placed::count_visits`]). A card share of a stack the machine moves no expert of
    /// ([`Inputs::fixed_stack`], [`ResidencyHold::FixedStacks`]); a host tier that does not read
    /// its set in (`host`'s populate off, [`ResidencyHold::HostUnpopulated`]: the machine's source
    /// refuses a set that was not populated, at the load); a plan whose stage card, by the plan's
    /// own figures, holds no room for the prompt pass's buffers beside the load
    /// ([`ResidencyHold::NoPassBuffers`]: a headroom under
    /// [`GpuModel::<Body>::pass_need`], so the load would step its prompt one id at a time, each
    /// id a pass the rule counts). A seat reads it over the plan, before any load; the load keeps
    /// its own reading of the card ([`Body::attach_pass`]). Plan-time only: nothing here opens
    /// the card. Refused by name: a plan of other than one stage card running every layer, and a
    /// routed layer the plan holds no card count for.
    pub fn residency_hold(
        inputs: &Inputs,
        plan: &Plan<'_>,
        host: &HostCfg,
    ) -> Result<Option<ResidencyHold>, GpuError> {
        const WHAT: &str = "inkling2 GpuModel::residency_hold";
        let hp = &inputs.hp;
        if !host.populate {
            return Ok(Some(ResidencyHold::HostUnpopulated));
        }
        if inputs.fixed_stack(&plan.n_l).is_some() {
            return Ok(Some(ResidencyHold::FixedStacks));
        }
        let (_, ctx) = stage_run(WHAT, plan, 0, hp.n_layer)?;
        let shape = place::pass_shape(hp, |name| {
            inputs
                .model
                .tensors
                .iter()
                .find(|t| t.name == name)
                .map(|t| t.ty)
        })
        .map_err(|e| GpuError::plan(WHAT, e))?;
        let run = hosted(&inputs.spec.layers)
            .map_err(|e| GpuError::shape(WHAT, format!("the routed layers: {e}")))?;
        // The hosted layers, as the load's side counts them: a routed layer whose card count
        // is under the file's experts.
        let n_expert = hp.n_expert as u64;
        let mut counts = Vec::with_capacity(run.len());
        for l in run {
            let n = plan.n_l.get(l).copied().ok_or_else(|| {
                GpuError::shape(WHAT, format!("layer {l}: the plan holds no card count"))
            })?;
            if n < n_expert {
                counts.push(usize::try_from(n).map_err(|e| {
                    GpuError::shape(WHAT, format!("layer {l}: {n} experts on the card: {e}"))
                })?);
            }
        }
        // The plan counts the pass's own buffers as the card's prompt term, out of its headroom
        // ([`Inputs::plan`]): the room the pass has is the headroom with that term given back.
        let stage = plan
            .cards
            .first()
            .ok_or_else(|| GpuError::shape(WHAT, "a plan that holds no card"))?;
        let room = stage.headroom_bytes + i128::from(stage.prompt_bytes);
        let need = i128::from(Self::pass_need(&shape, place::pass_rows(ctx), counts));
        Ok((room < need).then_some(ResidencyHold::NoPassBuffers))
    }

    /// [`GpuModel::<Body>::open_placed`] under `residency`: a `mid` word runs the common machine
    /// over the stage card's routed stacks and the slot map's card copy the step and the pass
    /// read ([`crate::host::placed`]), its churn pool hosted beside the plan's host set. The
    /// fused gate·up stack the card holds as two halves ([`split_card_shares`]) moves as its two
    /// halves and the down as one part ([`PlanStacks::with_fused_gate_up`]); each routed layer
    /// has a host share the machine moves experts through ([`PlacedHost::new`]). The prompt is
    /// one residency pass ([`GpuModel::prompt_pass`]) that keeps no row: only decode steps train
    /// the rule. Refused by name as `open_placed` refuses, a machine on a plan that holds no
    /// expert on the card (no stack to move into), a machine beside a layer the card holds
    /// whole, and a machine on a card that holds no room for the prompt pass's buffers at the
    /// load (a seat settles that over the plan first,
    /// [`GpuModel::<Body>::residency_hold`]).
    pub fn open_placed_with(
        file: Split,
        plan: &Plan<'_>,
        inputs: &Inputs,
        card: usize,
        host: HostCfg,
        residency: Residency,
    ) -> Result<GpuModel<Body>, GpuError> {
        const PLAN: &str = "inkling2::Body::open_placed";
        let hp = &inputs.hp;
        let (_, ctx) = stage_run(PLAN, plan, card, hp.n_layer)?;
        plan.head_site(card).map_err(|e| GpuError::plan(PLAN, e))?;
        if matches!(residency, Residency::Mid { .. })
            && let Some(t) = inputs.fixed_stack(&plan.n_l)
        {
            return Err(GpuError::shape(
                PLAN,
                format!(
                    "a residency machine on a card holding {}: MXFP8 planes or blocks a `.scale` \
                     beside them folds into cannot move (set BLOOMERY_RESIDENCY=off)",
                    t.name
                ),
            ));
        }
        let run = hosted(&inputs.spec.layers)
            .map_err(|e| GpuError::shape(PLAN, format!("the routed layers: {e}")))?;
        let spec = ResidencySpec {
            lever: residency,
            pool: ChurnHosting::Hosted,
            delay: LIVE_DELAY,
            deadline: DEADLINE,
            top_k: hp.n_used[0],
            max_rows: LOAD_ROWS,
            stacks: Arc::new(
                hosted_stacks_named(&inputs.model, PLAN, (run.len(), true), fused_stack_names)?
                    .with_fused_gate_up(),
            ),
        };
        GpuModel::load_placed_with(
            file,
            plan,
            card,
            host,
            spec,
            |stream, _, layers, w| split_card_shares(stream, w, layers, hp.expert_ff[0]),
            |gpu, file, w, set, glue| {
                let open = Open {
                    file,
                    plan,
                    inputs,
                    host,
                    set,
                    glue,
                };
                let halves = (0..hp.n_layer).map(split_stack_names).collect();
                let mut body = Body::load(
                    gpu,
                    file,
                    w,
                    (hp.clone(), ctx, inputs.verify_window),
                    (Some(halves), Some((open, card))),
                )?;
                let reserve = inputs
                    .pass_reserve(plan.ctx_max, crate::NATIVE_FP4)
                    .map_err(|e| GpuError::plan(PLAN, e))?;
                let shape = pass::shape_of(hp, file)?;
                body.attach_pass(gpu, (&shape, place::pass_rows(ctx)), reserve)?;
                if body.pass.is_none() {
                    // A load with no pass buffers steps its prompt one id at a time: each id
                    // would end a decode pass the residency rule counts, where a prompt call
                    // keeps 0 rows ([`crate::host::served::prompt_pass`]). A seat settles this
                    // over the plan before any load
                    // ([`GpuModel::<Body>::residency_hold`]); the card's reading here stands
                    // where it has less room than its plan.
                    if matches!(residency, Residency::Mid { .. }) {
                        return Err(GpuError::shape(
                            PLAN,
                            "a residency machine on a load with no pass buffers: its prompt \
                             steps one id at a time and each id would end a pass the rule counts \
                             (give the pass its room, or BLOOMERY_RESIDENCY=off)",
                        ));
                    }
                    let p = body.placed.as_mut().ok_or(GpuError::shape(
                        PLAN,
                        "a placed load without its placed side",
                    ))?;
                    p.prepare_step_union()?;
                }
                refuse_scratch_past(
                    PLAN,
                    plan,
                    card,
                    body.scratch_beside_pass(),
                    "the step's buffers, the host boundary, the slot map's copy, the placed \
                     pass's sums, places and route tables",
                )?;
                let p = body.placed.as_mut().ok_or(GpuError::shape(
                    PLAN,
                    "a placed load without its placed side",
                ))?;
                p.start_residency(gpu)?;
                p.count_visits(&inputs.spec)?;
                Ok(body)
            },
        )
    }
}

/// Layer `l`'s (gate half, up half, down) names after the fused stack's split
/// ([`Weights::split_fused_w13`]): the derived names the split files, which a layer the card
/// holds no experts of has no weight under.
fn split_stack_names(l: usize) -> [String; 3] {
    let fused = names::ffn_gate_up_exps(l);
    [
        crate::w13_split::gate_of(&fused),
        crate::w13_split::up_of(&fused),
        names::ffn_down_exps(l),
    ]
}

/// Each layer's card share of the fused gate·up stack (resident when the plan gives the layer
/// experts on the card) split into its gate and up halves, in its own resident form: the card
/// leg reads the halves. A layer with no card share has no stack to split.
fn split_card_shares(
    stream: &CudaStream,
    w: &mut Weights,
    layers: Range<usize>,
    ff: usize,
) -> Result<(), GpuError> {
    for l in layers {
        let fused = names::ffn_gate_up_exps(l);
        if w.get(&fused).is_some() {
            w.split_fused_w13(stream, &fused, ff)?;
        }
    }
    Ok(())
}

/// Layer `l`'s (gate, up, down) file names: the fused gate·up tensor twice (its two halves), the
/// down stack.
fn fused_stack_names(l: usize) -> [String; 3] {
    let fused = names::ffn_gate_up_exps(l);
    [fused.clone(), fused, names::ffn_down_exps(l)]
}

/// The card format of the file tensor `t`: a BF16 attention projection ([`RAW_SITES`]), token
/// embedding or head in its stored words (`Bf16Raw`, two bytes a weight, which the BF16 site,
/// `norm_proj_bf16`, embedding and head kernels read); every other tensor in its type's own (the
/// BF16 sink and conv projections widened to the F32 the fused launch reads).
fn dense_card(t: &TensorInfo) -> Option<CardFormat> {
    // A routed stack of a type with no default layout (the i-quants IQ3_XXS and IQ3_S, IQ4_NL, Q2_0,
    // MXFP4) loads in the file's blocks, the form the common leg reads every such stack in.
    if t.name.ends_with("_exps.weight") && CardFormat::of(t.ty).is_none() {
        return Some(accepts::leg_card_format(t.ty));
    }
    // A Q8_0 routed stack loads in the leg's blocks at once: the planes its type's own layout
    // makes would be written, freed and written again. The plan's rule gives every routed stack
    // the leg's format by its own type, so the type of the layer's other stack does not matter.
    if t.name.ends_with("_exps.weight") && t.ty == gguf::GgmlType::Q8_0 {
        return Some(CardFormat::KQuant);
    }
    let raw = t.name == "token_embd.weight"
        || t.name == "output.weight"
        || t.name
            .strip_prefix("blk.")
            .and_then(|r| r.split_once('.'))
            .is_some_and(|(_, site)| RAW_SITES.contains(&site));
    (raw && t.ty == gguf::GgmlType::BF16).then_some(CardFormat::Bf16Raw)
}

/// `name`'s site of `rows` rows of `k`, its type the resident weight's (one of [`DENSE_TYPES`]).
fn site_of(w: &Weights, name: String, (rows, k): (usize, usize)) -> Result<Site, GpuError> {
    let ty = site::resident_site(w, WHAT, &name, (rows, k), DENSE_TYPES)?;
    Ok(Site::new(name, ty, k))
}

/// Whether `layer`'s input norms and projections run as one fused launch: q, k, v, rel and gate
/// all Q8_0 (`norm_proj`) or all BF16 words (`norm_proj_bf16`), the sinks and the taps F32, the
/// input a width the entry takes and every site's rows a multiple of its block's.
fn norm_proj_fits(layer: &Layer, d: &Dims) -> bool {
    let five = [&layer.q, &layer.k, &layer.v, &layer.rel, &layer.gate];
    let (max_k, block) = match five[0].ty {
        SiteTy::Q8_0 => (norm_proj::MAX_K, norm_proj::ROWS),
        SiteTy::Bf16 => (norm_proj_bf16::MAX_K, norm_proj_bf16::ROWS),
        _ => return false,
    };
    let same = five.iter().all(|s| s.ty == five[0].ty);
    let f32 = std::iter::once(&layer.sink)
        .chain(layer.taps.iter().flatten())
        .all(|s| s.ty == SiteTy::F32);
    let rows = [
        d.n_head * HEAD,
        d.n_kv * HEAD,
        d.n_head * REL,
        d.n_head,
        d.n_kv * d.taps,
    ];
    same && f32
        && d.n.is_multiple_of(32)
        && d.n <= max_k
        && rows.iter().all(|r| r.is_multiple_of(block))
}

/// Site `site`'s Q8_0 planes and its output `y`, for a `norm_proj` launch.
fn q8_site<'a>(
    w: &'a Weights,
    site: &Site,
    y: &'a mut DeviceBuffer<f32>,
) -> Result<Q8Site<'a>, GpuError> {
    let (qs, d) = w.q8_planes(STEP, &site.name)?;
    Ok(Q8Site { qs, d, y })
}

/// Site `site`'s BF16 words and its output `y`, for a `norm_proj_bf16` launch.
fn bf16_site<'a>(
    w: &'a Weights,
    site: &Site,
    y: &'a mut DeviceBuffer<f32>,
) -> Result<Bf16Site<'a>, GpuError> {
    Ok(Bf16Site {
        w: w.bf16(STEP, &site.name)?,
        y,
    })
}

/// `name`, an f32 vector of `len` values the weights hold, or a named refusal.
fn vector(w: &Weights, name: String, len: usize) -> Result<String, GpuError> {
    let got = w.f32_buf(WHAT, &name)?.len();
    if got != len {
        return Err(GpuError::shape(
            WHAT,
            format!("{name} holds {got} values; the step reads {len}"),
        ));
    }
    Ok(name)
}

/// Layer `l`'s bias table `[extent][REL]` as the file lays it (`{REL, extent}` in ggml's order),
/// transposed to the rel-bias entries' `[REL][extent]`. Load-time only (one readback).
fn bias_table(
    stream: &CudaStream,
    w: &Weights,
    l: usize,
    extent: usize,
) -> Result<DeviceBuffer<f32>, GpuError> {
    let name = names::attn_rel_bias(l);
    let file = w.f32_buf(WHAT, &name)?.to_host_vec(stream)?;
    if file.len() != extent * REL {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "{name} holds {} values; the bias bank is {REL} x {extent}",
                file.len()
            ),
        ));
    }
    let mut t = vec![0.0f32; extent * REL];
    for (j, row) in file.as_chunks::<REL>().0.iter().enumerate() {
        for (dd, v) in row.iter().enumerate() {
            t[dd * extent + j] = *v;
        }
    }
    Ok(DeviceBuffer::from_host(stream, &t)?)
}

/// Core layer `l`'s controllers and its four message queries, by the names and the rows the file's
/// dialect holds them in ([`Dialect::controller`], [`Dialect::query`]).
fn controls(
    stream: &CudaStream,
    w: &Weights,
    dialect: Dialect,
    (l, lp, n): (usize, Loop, usize),
) -> Result<Controls, GpuError> {
    let module = |c: Ctrl| -> Result<[String; 3], GpuError> {
        let [d, g, f] =
            [CtrlPart::Down, CtrlPart::Gain, CtrlPart::Forget].map(|p| dialect.controller(l, c, p));
        Ok([
            vector(w, d, lp.gate_rank * 2 * n)?,
            vector(w, g, n * lp.gate_rank)?,
            vector(w, f, n * lp.gate_rank)?,
        ])
    };
    let mut queries = DeviceBuffer::<f32>::zeroed(stream, MAX_NQ * n)?;
    for (at, module) in [
        (MSG_Q, Ctrl::Attn),
        (MSG_FFN, Ctrl::Ffn),
        (MSG_K, Ctrl::K),
        (MSG_V, Ctrl::V),
    ] {
        let q = dialect.query(l, lp, module);
        let table = vector(w, q.tensor, q.rows * n)?;
        let src = Window::<f32>::of(w.f32_buf(WHAT, &table)?, q.row * n * 4, n)?;
        let mut dst = WindowMut::<f32>::of_mut(&mut queries, at * n * 4, n)?;
        copy_row(stream, &src, &mut dst, n)?;
    }
    Ok(Controls {
        w: [
            module(Ctrl::Attn)?,
            module(Ctrl::K)?,
            module(Ctrl::V)?,
            module(Ctrl::Ffn)?,
        ],
        queries,
    })
}

/// Each layer's routed stacks as the card leg reads them, the whole-card load's: the fused
/// gate·up split into its halves (the per-expert scale shared, the split exact), a Q8_0 layer's
/// stacks having loaded in the leg's blocks ([`dense_card`]). The names of (gate half, up half,
/// down) a layer, each checked against the card leg's arms.
fn prepare_stacks(
    stream: &CudaStream,
    w: &mut Weights,
    hp: &Hparams,
) -> Result<Vec<[String; 3]>, GpuError> {
    let arms = accepts::leg_arms(Program::Inkling2Body)
        .ok_or_else(|| GpuError::shape(WHAT, "the inkling2 program names no card leg"))?;
    let ff = hp.expert_ff[0];
    let mut out = Vec::with_capacity(hp.n_layer);
    for l in 0..hp.n_layer {
        let fused = names::ffn_gate_up_exps(l);
        let down = format!("blk.{l}.ffn_down_exps.weight");
        let (gate_half, up_half) = w.split_fused_w13(stream, &fused, ff)?;
        LegStacks::of_arms(
            w,
            [gate_half.as_str(), up_half.as_str(), down.as_str()],
            arms,
            (GATE_UP_ROLE, DOWN_ROLE),
        )?;
        out.push([gate_half, up_half, down]);
    }
    Ok(out)
}

/// `layer`'s card stacks as the card leg reads them, each checked against the leg's arms: the
/// names a layer that holds experts on the card carries, refused by name when it has none or a
/// stack is resident in a form the leg does not read.
fn layer_card_stacks<'w>(w: &'w Weights, layer: &'w Layer) -> Result<LegStacks<'w>, GpuError> {
    let arms = accepts::leg_arms(Program::Inkling2Body)
        .ok_or_else(|| GpuError::state(STEP, "the inkling2 program's card leg"))?;
    let names = layer
        .stacks
        .as_ref()
        .ok_or(GpuError::state(
            STEP,
            "the card's routed stacks of a layer with experts on the card",
        ))?
        .each_ref()
        .map(String::as_str);
    LegStacks::of_arms(w, names, arms, (GATE_UP_ROLE, DOWN_ROLE))
}

/// The down activation forms the card leg's buffers hold for the layers `layers`, each a layer
/// that holds experts on the card: every layer's stacks checked against the leg's arms (as
/// [`layer_card_stacks`] checks one) and the form its down reads at its row width folded in
/// ([`LegStacks::down_act`]). `NONE` for no layer, a load whose experts are all the host's.
fn leg_down_forms<'w>(
    w: &'w Weights,
    layers: impl Iterator<Item = &'w Layer>,
) -> Result<DownForms, GpuError> {
    let mut forms = DownForms::NONE;
    for layer in layers {
        forms = forms.with(layer_card_stacks(w, layer)?.down_act().ok_or_else(|| {
            GpuError::state(STEP, "a down stack the kernel table names no down for")
        })?);
    }
    Ok(forms)
}

impl Body {
    #[allow(
        clippy::too_many_lines,
        reason = "one load: the refusals, then each stored layer's resident pieces in file order"
    )]
    fn load(
        gpu: &Gpu,
        file: &Split,
        w: &Weights,
        (hp, ctx, window): (Hparams, usize, Option<place::WideVerify>),
        (stacks, placed): (Option<Vec<[String; 3]>>, PlacedOpen<'_>),
    ) -> Result<Body, GpuError> {
        let stream = gpu.stream();
        let pass = window.map_or(runtime::stores::PASS_ROWS, place::WideVerify::rows);
        let n = hp.n_embd;
        let (n_head, n_kv) = (hp.n_head[0], hp.n_head_kv[0]);
        let same = |v: &[usize]| v.iter().all(|x| *x == v[0]);
        if !(same(&hp.n_head) && same(&hp.n_head_kv) && same(&hp.expert_ff) && same(&hp.n_used)) {
            return Err(GpuError::shape(
                WHAT,
                "layers of differing head counts, expert widths or picks: one step shape serves \
                 every visit",
            ));
        }
        let group_ok = n_kv > 0 && GROUPS.iter().any(|g| n_head == g * n_kv);
        if hp.head_dim != HEAD || !group_ok || hp.d_rel != REL {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "heads {n_head} over {n_kv} of {} with relative rows of {}: the rel-bias \
                     entries take {GROUPS:?} query heads a key head of {HEAD} and rows of {REL}",
                    hp.head_dim, hp.d_rel
                ),
            ));
        }
        if hp.n_used[0] != N_USED {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "the top {} of {} experts: the body's routers take the top {N_USED}",
                    hp.n_used[0], hp.n_expert
                ),
            ));
        }
        let k = Kernels::load(gpu, hp.n_expert, n)?;
        let core = hp.loop_.filter(|lp| lp.passes > 1);
        let visits = visits_of(&hp);
        if visits.len() >= crate::fault::LAYER_HEAD as usize {
            return Err(GpuError::shape(
                WHAT,
                format!("{} visits: the fault word names fewer", visits.len()),
            ));
        }
        let most = place::banked_most(&hp);
        if most + 1 > MAX_VECS {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{most} banked blocks and the stream: the mixes take at most {MAX_VECS} vectors"
                ),
            ));
        }
        if hp.conv != CONV_TAPS {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} conv taps: the step's k and v convs run inside the epilogue launch, \
                     built for {CONV_TAPS}",
                    hp.conv
                ),
            ));
        }
        let kvw = n_kv * HEAD;
        let d = Dims {
            n,
            n_head,
            n_kv,
            taps: hp.conv,
            ring: Ring::with_pass(hp.conv, pass),
            window: hp.swa,
            ff: hp.expert_ff[0],
            n_expert: hp.n_expert,
            rank: hp.loop_.map_or(0, |lp| lp.gate_rank),
            ch: 2 * kvw + 2 * n,
            bases: [0, kvw, 2 * kvw, 2 * kvw + n],
        };
        let mut stacks = stacks.map(Vec::into_iter);
        let mut layers = Vec::with_capacity(hp.n_layer);
        for l in 0..hp.n_layer {
            let windowed = hp.windowed[l];
            let blk = |s: &str| format!("blk.{l}.{s}");
            let stacks = match stacks.as_mut() {
                None => None,
                Some(it) => Some(
                    it.next()
                        .ok_or_else(|| GpuError::shape(WHAT, "fewer stack triples than layers"))?,
                ),
            };
            let extent = if windowed { hp.swa } else { hp.extent };
            let norms = if windowed {
                let norm = vector(w, blk("attn_norm.weight"), n)?;
                [norm.clone(), norm.clone(), norm]
            } else {
                [Inp::NormQ, Inp::NormK, Inp::NormV].map(|p| names::inp(l, p))
            };
            for norm in &norms {
                vector(w, norm.clone(), n)?;
            }
            let taps = if windowed {
                None
            } else {
                Some([
                    site_of(w, names::inp(l, Inp::ConvK), (n_kv * d.taps, n))?,
                    site_of(w, names::inp(l, Inp::ConvV), (n_kv * d.taps, n))?,
                ])
            };
            let ctrl = core
                .filter(|lp| (lp.core_start..lp.core_end).contains(&l))
                .map(|lp| controls(stream, w, hp.dialect, (l, lp, n)))
                .transpose()?;
            let mut layer = Layer {
                windowed,
                q: site_of(w, blk("attn_q.weight"), (n_head * HEAD, n))?,
                k: site_of(w, blk("attn_k.weight"), (kvw, n))?,
                v: site_of(w, blk("attn_v.weight"), (kvw, n))?,
                rel: site_of(w, names::attn_rel(l), (n_head * REL, n))?,
                sink: site_of(w, names::attn_sink_proj(l), (n_head, n))?,
                gate: site_of(w, blk("attn_gate.weight"), (n_head * HEAD, n))?,
                o: site_of(w, blk("attn_output.weight"), (n, n_head * HEAD))?,
                taps,
                norms,
                attn_query: if l == 0 {
                    None
                } else {
                    let nq = if windowed { 1 } else { 3 };
                    Some((vector(w, names::attn_res_query(l), nq * n)?, nq))
                },
                ffn_query: vector(w, names::ffn_res_query(l), n)?,
                ffn_norm: vector(w, blk("ffn_norm.weight"), n)?,
                q_clip: vector(w, names::attn_q_clip(l), n_head * HEAD)?,
                rel_clip: vector(w, names::attn_rel_clip(l), n_head * REL)?,
                bias: bias_table(stream, w, l, extent)?,
                extent,
                convs: [
                    vector(w, names::attn_k_conv(l), kvw * d.taps)?,
                    vector(w, names::attn_v_conv(l), kvw * d.taps)?,
                    vector(w, names::attn_post_conv(l), n * d.taps)?,
                    vector(w, names::ffn_post_conv(l), n * d.taps)?,
                ],
                router: blk("ffn_gate_inp.weight"),
                probs_b: vector(w, blk("exp_probs_b.bias"), hp.n_expert)?,
                stacks,
                ctrl,
                norm_proj: false,
            };
            layer.norm_proj = norm_proj_fits(&layer, &d);
            layers.push(layer);
            w.f32_tensor(WHAT, &layers[l].router)?;
        }
        vector(w, names::TOKEN_EMBD_NORM.to_owned(), n)?;
        vector(w, names::OUTPUT_RES_QUERY.to_owned(), n)?;
        let shapes = store_shapes(&hp, &visits, ctx, window);
        let floor = placed
            .as_ref()
            .and_then(|(open, _)| open.plan.kv_floor)
            .map(|f| {
                usize::try_from(f).map_err(|e| GpuError::shape(WHAT, format!("the K/V floor: {e}")))
            })
            .transpose()?;
        let (stores, kv_rooms) = rooms::KvRooms::stores(
            &gpu.stream_handle(),
            &shapes,
            visits.iter().map(|v| hp.windowed[v.layer as usize]),
            floor,
        )?;
        let ring = match stores.iter().find(|s| s.shape.ring) {
            Some(s) => {
                u32::try_from(s.shape.rows).map_err(|e| GpuError::shape(WHAT, e.to_string()))?
            }
            None => 0,
        };
        let lens = stores.iter().map(|s| s.shape.conv).collect();
        let ckpt = match state::ring_window(&shapes, hp.swa) {
            Some(win) => {
                Checkpoints::sequence_windowed(gpu.context(), lens, win, ctx, CHECKPOINT_EVERY)?
            }
            None => Checkpoints::sequence(gpu.context(), lens, ctx, CHECKPOINT_EVERY)?,
        };
        // The plan reserved the host for the price [`checkpoint_price`] says; the sequence made is
        // that point, or the host holds bytes the plan did not count.
        let priced = checkpoint_price(&hp, ctx, window)?;
        if ckpt.bytes() != priced.point_bytes {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a checkpoint of {} B where the plan priced {} B (checkpoint_price)",
                    ckpt.bytes(),
                    priced.point_bytes
                ),
            ));
        }
        let acts = Acts::new(stream, layers.iter().flat_map(Layer::sites))?;
        let pad = hp.n_vocab - hp.n_vocab_unpadded;
        let placed = placed
            .map(|(open, card)| {
                let map = placed_map(&open, card, &hp)?;
                Placed::new(gpu, map, open)
            })
            .transpose()?;
        // Each layer the card holds experts of (every layer on the whole-card load, the card share's
        // on a placed one) is one whose stacks the leg runs, and the leg's buffers hold the forms
        // those stacks' downs read ([`leg_down_forms`]): the verify's and the step's alike.
        let on_card = |l: usize| placed.as_ref().is_none_or(|p| p.n_card(l) > 0);
        let downs = leg_down_forms(
            w,
            layers
                .iter()
                .enumerate()
                .filter(|(l, _)| on_card(*l))
                .map(|(_, layer)| layer),
        )?;
        // The pass of a placed load is attached after the load ([`Body::attach_pass`]), once the
        // card's room is known; its verify runs on the card's own experts, which a placed load has
        // none of (its drafts are steps).
        let (pass, verify) = if placed.is_some() {
            (None, None)
        } else {
            (
                Some(pass::Pass::new(
                    gpu,
                    (&pass::shape_of(&hp, file)?, place::pass_rows(ctx)),
                    &layers,
                )?),
                Some(pass::rows::VerifyBufs::new(
                    gpu,
                    w,
                    (&d, downs),
                    layers.iter().flat_map(Layer::sites),
                )?),
            )
        };
        Ok(Body {
            pass,
            verify,
            s: Scratch::new(stream, &d, pad, &k.router, (k.route_norm.is_some(), downs))?,
            k,
            placed,
            step_in: StepIn::new(stream)?,
            ring,
            messages: true,
            loopcd: None,
            taps: None,
            draft: None,
            forced: None,
            held: 0,
            end: 0,
            conv_end: 0,
            ckpt,
            ctx,
            d,
            visits,
            layers,
            stores,
            shapes,
            kv_rooms,
            giveback: rooms::GiveBackState::default(),
            acts,
            hp,
            media: None,
        })
    }

    /// The placed side of the load, `None` on the whole-card load ([`GpuModel::open_placed`]).
    #[must_use]
    pub fn placed(&self) -> Option<&Placed> {
        self.placed.as_ref()
    }

    /// The placed side of the load, for a gate's instrument that attaches a route trace to the
    /// host tier or detaches one; `None` on the whole-card load.
    pub fn placed_mut(&mut self) -> Option<&mut Placed> {
        self.placed.as_mut()
    }

    /// The prompt pass for a placed body: its buffers and kernels at `rows` rows of `shape`, the
    /// placed side's buffers beside them and the host tier's batch sets, when the card has room
    /// for all of them now ([`GpuModel::<Body>::pass_need`], the card's own reading at the load);
    /// a body with none steps its prompt. Load-time only. Refused by name: pass buffers past the
    /// plan's `reserve` for them, and a body with no placed side.
    fn attach_pass(
        &mut self,
        gpu: &Gpu,
        (shape, rows): (&place::PassShape, usize),
        reserve: u64,
    ) -> Result<(), GpuError> {
        const WHAT_A: &str = "inkling2::Body::attach_pass";
        let placed = self
            .placed
            .as_mut()
            .ok_or(GpuError::state(WHAT_A, "a placed load"))?;
        let side = &placed.host.side;
        let counts = side.hosted_set().into_iter().map(|l| side.n_card(l));
        let need = GpuModel::<Body>::pass_need(shape, rows, counts);
        if (gpu.alloc_room()? as u64) < need {
            return Ok(());
        }
        let pass = pass::Pass::new(gpu, (shape, rows), &self.layers)?;
        refuse_reserve_past(
            WHAT_A,
            "prompt pass buffers",
            reserve,
            pass.bytes() as u64,
            "the row buffers, the activation forms, the routes and the scratch",
        )?;
        placed.attach_pass(gpu, PlacedPass::new(gpu, &placed.host.side, shape, rows)?)?;
        self.pass = Some(pass);
        Ok(())
    }

    /// The `(rows, window)` of the windowed visits' K/V rings, the rings alone: a visit that
    /// holds a plane of every position takes any cut.
    fn window_rings(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        let window = self.hp.swa as u64;
        self.stores
            .iter()
            .filter(|s| s.shape.ring)
            .map(move |s| (s.shape.rows as u64, window))
    }

    /// The positions a rollback takes back, from the written end: every store is positional, so
    /// the least of the conv ring's reach and each windowed visit ring's slack
    /// ([`runtime::stores::rollback_reach_for`] at the verify window the ring was built for:
    /// [`runtime::stores::PASS_ROWS`] unless the load was given a wider one).
    #[must_use]
    pub fn rollback_reach(&self) -> u32 {
        runtime::stores::rollback_reach_for(self.d.taps, self.d.ring.pass(), self.window_rings())
    }

    /// The positions the conv ring alone takes back from its written end
    /// ([`runtime::stores::conv_cut_reach_for`]).
    fn conv_reach(&self) -> u32 {
        u32::try_from(runtime::stores::conv_cut_reach_for(
            self.d.taps,
            self.d.ring.pass(),
        ))
        .unwrap_or(u32::MAX)
    }

    /// The lowest position a rollback takes back to by position, with no copy: the conv ring's
    /// reach below its written end ([`Body::conv_end`], `end` unless a restore put a checkpoint's
    /// rings back) and the window rings' below theirs ([`runtime::stores::ring_floor`] of `end`),
    /// whichever is higher. Nothing at all after a call that failed part-way, until a reset.
    #[must_use]
    pub fn rollback_floor(&self) -> u32 {
        if self.held == u32::MAX {
            return u32::MAX;
        }
        runtime::stores::rollback_floor(self.conv_end, self.conv_reach())
            .max(runtime::stores::ring_floor(self.end, self.window_rings()))
    }

    /// What a cut to at most `n` of the `pos` positions the model stands at keeps, and why: every
    /// position, the empty model, `n` itself from [`Body::rollback_floor`] up, else the nearest
    /// checkpoint at or below `n`: every one restores, since a point holds the conv rings and the
    /// rows of the keys a pass at it reads in each windowed visit's K/V ring
    /// ([`Body::checkpoint`]) whatever was written past it, so [`Why::Overrun`] (a point the
    /// stores were written on past) is never the answer here; nothing when none lies there. A
    /// call that failed part-way left the stores between positions, which no floor describes:
    /// only a cut to the end or to 0.
    ///
    /// [`Why::Overrun`]: runtime::seqstate::Why::Overrun
    ///
    /// On a media load a grant strictly inside an image is asked again at the image's first row,
    /// until the grant stands outside every image: an image is kept whole or not at all.
    #[must_use]
    pub fn kept(&self, n: u32, pos: u32) -> Kept {
        let mut kept = self.kept_by_rule(n, pos);
        while let Some(image) = self.image_around(kept.at) {
            kept = Kept {
                asked: n,
                ..self.kept_by_rule(image.start, pos)
            };
        }
        kept
    }

    /// How far past the checkpoint a cut to at most `n` of the `pos` positions the model stands at
    /// restores the window rings were written ([`Kept::past`] of the written end,
    /// [`Body::end`]): the number of keys a restore puts back that a later write had taken. `None`
    /// where the cut restores no checkpoint (every position, the empty model, a cut by position,
    /// or nothing kept). The server's `cache reuse` record says it, so a restore after a long
    /// answer reads apart from one after a short one.
    #[must_use]
    pub fn past(&self, n: u32, pos: u32) -> Option<u32> {
        self.kept(n, pos).past(self.end)
    }

    /// [`Body::kept`] before the images' record is held against it.
    fn kept_by_rule(&self, n: u32, pos: u32) -> Kept {
        if self.held != pos {
            return Kept::rule(n, pos, if n >= pos { pos } else { 0 });
        }
        self.ckpt.kept_floored(
            n,
            pos,
            Floors {
                by_position: self.rollback_floor(),
                restore: 0,
            },
        )
    }

    /// The values of a row of the stream: the model's width.
    pub(super) fn width(&self) -> usize {
        self.d.n
    }

    /// Whether a draft's taps are set ([`GpuModel::set_draft_taps`]).
    pub(super) fn draft_set(&self) -> bool {
        self.draft.is_some()
    }

    /// The checkpoints: their positions, their slots, what they have done.
    #[must_use]
    pub fn checkpoints(&self) -> &Checkpoints {
        &self.ckpt
    }

    /// A checkpoint at `pos`, the position the model stands at, after any waiting cut: each
    /// visit's conv ring and each ring visit's K and V rows of the `window - 1` keys below `pos`
    /// ([`runtime::stores::window_keep_runs`], every key head) copied to a host slot, or nothing
    /// where one stands. Refused by name when the stores hold another position. The conv rings'
    /// copies are on the engine stream behind the pass; the window rows are enqueued on the
    /// checkpoints' lane at the next launch's fence ([`Body::fence`]), where they drain beside
    /// that launch, which waits for them only where it would write a row the point keeps.
    pub(super) fn checkpoint(&mut self, gpu: &Gpu, pos: u32) -> Result<Take, GpuError> {
        if self.held != pos {
            return Err(GpuError::shape(
                ROLLBACK,
                format!(
                    "a checkpoint at position {pos} on stores that hold {} (a call failed \
                     part-way: cut back to a checkpoint or reset first)",
                    self.held
                ),
            ));
        }
        let Body { stores, ckpt, .. } = self;
        let (mut rings, mut planes) = state::lend(stores);
        ckpt.take_with(gpu.stream(), pos, &mut rings, &mut planes)
    }

    /// The waiting cut carried out: each conv ring and each ring visit's window rows from the
    /// checkpoint's slot, or the conv rings zeroed for the empty model. Nothing, and no
    /// allocation, when no cut waits. Waits for the copies; the first device call after a cut runs
    /// it (a step's refresh, a pass, a verify).
    pub(super) fn apply_cut(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        if !self.ckpt.pending() {
            return Ok(());
        }
        let Body { stores, ckpt, .. } = self;
        let (mut rings, mut planes) = state::lend(stores);
        ckpt.apply_with(stream, &mut rings, &mut planes)
    }

    /// Before a step, a pass or a verify that writes the K/V rows of positions below `end`: the
    /// window rows a take left waiting are enqueued on the lane ([`Checkpoints::kick`]), so the
    /// call that took the point has read its logits before the copy engine is busy with them; the
    /// copy on the lane is waited for when the launch would take a row it reads, and left running
    /// beside the launch when not ([`Checkpoints::fence`]: a point at `at` keeps its rows through
    /// every write below `at + reach`, [`runtime::stores::ring_cut_reach`]).
    pub(super) fn fence(&mut self, end: u32) -> Result<(), GpuError> {
        if self.ckpt.deferred().is_some() {
            // The window rows a take left waiting go to the lane now: after the readbacks the
            // call that took the point made (a prompt's logits row), and before this launch.
            let Body { stores, ckpt, .. } = self;
            let (_, planes) = state::lend(stores);
            ckpt.kick(&planes)?;
        }
        self.ckpt.fence(end)
    }

    /// The stores written up to `held`: both written ends move.
    fn wrote_to(&mut self, held: u32) {
        self.end = self.end.max(held);
        self.conv_end = self.conv_end.max(held);
    }

    /// Back to `pos`, the model's position the caller's ([`GpuModel::rollback`] stands it): by
    /// position from [`Body::rollback_floor`] up, no device work, the checkpoints past `pos`
    /// dropped as another branch's; below it the checkpoint at `pos`, its conv rings and window
    /// rows copied back at the next device call. Any other position is refused by name, nothing
    /// moved ([`Body::kept`] says what a cut keeps). A restore stands the conv rings and the
    /// window rings at the point: the rows below it that a pass at it reads are the checkpoint's,
    /// whatever was written since.
    ///
    /// On a media load a position strictly inside an image is refused by name, nothing moved:
    /// the stores hold the image whole ([`Body::kept`] grants none inside one). The images that
    /// start at or past `pos` go from the record.
    pub(super) fn cut_to(&mut self, pos: u32) -> Result<(), GpuError> {
        if self.held != u32::MAX
            && let Some(image) = self.image_around(pos)
        {
            return Err(GpuError::shape(
                ROLLBACK,
                format!(
                    "a rollback to position {pos} inside the image at rows {}..{}: the stores \
                     hold the image whole; cut back to {} or reset first",
                    image.start, image.end, image.start
                ),
            ));
        }
        self.cut_stores_to(pos)?;
        if let Some(media) = self.media.as_mut() {
            media.images.cut(pos);
        }
        Ok(())
    }

    /// [`Body::cut_to`] over the stores alone.
    fn cut_stores_to(&mut self, pos: u32) -> Result<(), GpuError> {
        if self.held == u32::MAX {
            return Err(GpuError::shape(
                ROLLBACK,
                format!(
                    "a rollback to position {pos}: the stores stand nowhere (a call that failed \
                     part-way: reset)"
                ),
            ));
        }
        if pos > self.held {
            return Err(GpuError::shape(
                ROLLBACK,
                format!(
                    "a rollback to position {pos} past the {} the stores stand at",
                    self.held
                ),
            ));
        }
        let floor = self.rollback_floor();
        if pos >= floor || pos == self.held {
            self.ckpt.by_position(pos, self.held)?;
            self.held = pos;
            return Ok(());
        }
        if !self.ckpt.positions().contains(&pos) {
            return Err(GpuError::shape(
                ROLLBACK,
                format!(
                    "a rollback to position {pos} from {}: the conv ring holds {} positions \
                     below the written end, down to {floor}, and no checkpoint stands at {pos} \
                     (the points are {:?})",
                    self.held,
                    self.rollback_reach(),
                    self.ckpt.positions()
                ),
            ));
        }
        self.ckpt.cut(pos, self.held)?;
        self.held = pos;
        self.conv_end = pos.saturating_add(self.conv_reach());
        self.end = runtime::stores::ring_written_end(pos, self.window_rings());
        Ok(())
    }

    /// The visits the step walks, in run order: `(stored layer, pass)` each.
    #[must_use]
    pub fn visit_table(&self) -> Vec<(u32, u32)> {
        self.visits.iter().map(|v| (v.layer, v.pass)).collect()
    }

    /// The passes the core runs, 1 where the trunk has no loop.
    #[must_use]
    pub fn passes(&self) -> usize {
        self.hp.loop_.map_or(1, |lp| lp.passes)
    }

    /// Whether stored layer `l`'s input norms and projections run as one launch (`norm_proj`) on
    /// a step without the imatrix collector.
    #[must_use]
    pub fn norm_proj(&self, l: usize) -> bool {
        self.layers.get(l).is_some_and(|x| x.norm_proj)
    }

    /// Whether stored layer `l`'s output projection runs its post conv and join in its own launch
    /// (a Q8_0 projection) on a step without the imatrix collector.
    #[must_use]
    pub fn o_tail(&self, l: usize) -> bool {
        self.layers.get(l).is_some_and(|x| x.o.ty == SiteTy::Q8_0)
    }

    /// Whether the feed-forward's norm and the router run as one launch (the 128-expert router) on
    /// a step without the imatrix collector.
    #[must_use]
    pub fn route_norm(&self) -> bool {
        self.k.route_norm.is_some()
    }

    /// Whether the card leg reads the q8_1 planes that launch writes, on a step without the
    /// imatrix collector: the whole-card body, which runs the leg itself.
    #[must_use]
    pub fn leg_prequant(&self) -> bool {
        self.route_norm() && self.placed.is_none()
    }

    /// The stored layers the visits run.
    #[must_use]
    pub fn stored_layers(&self) -> usize {
        self.layers.len()
    }

    /// Device bytes of the visits' stores.
    #[must_use]
    pub fn store_bytes(&self) -> usize {
        self.stores.iter().map(VisitStore::bytes).sum()
    }

    /// Every visit's stores as the card holds them, in run order: a gate's read of what a prompt
    /// left. Synchronizes `stream`.
    pub fn stores_to_host(&self, stream: &CudaStream) -> Result<Vec<state::StoreHost>, GpuError> {
        self.stores.iter().map(|s| s.to_host(stream)).collect()
    }

    /// Whether the visits of a pass past the first run their message mixes and controllers. Off,
    /// every such visit reads its sublayers' inputs as the controllers leave them when their down
    /// rows are zero (the input itself: `tanh(0) = 0`), so a gate holds the message path live. A
    /// captured chain is the mode it was captured in: set it before the capture.
    pub fn set_messages(&mut self, on: bool) {
        self.messages = on;
    }

    /// The values of each of [`TAP_STAGES`] a visit.
    #[must_use]
    pub fn tap_widths(&self) -> [usize; TAP_STAGES.len()] {
        tap_widths(&self.d)
    }

    /// [`GpuModel::set_loopcd`]'s refusals, before anything changes: the two levers named, and
    /// the file's loop read for what it holds.
    fn refuse_loopcd(&self, omega: f32, reference: u32) -> Result<(), GpuError> {
        const WHAT_S: &str = "inkling2::set_loopcd";
        let pair = format!("{INK2_LOOPCD}={omega} with {INK2_LOOPCD_REF}={reference}");
        let most = INK2_LOOPCD_MAX as f32 / 10f32.powi(bloomery_levers::INK2_LOOPCD_PLACES as i32);
        if !omega.is_finite() || omega < 0.0 || omega > most {
            return Err(GpuError::shape(
                WHAT_S,
                format!("{pair}: the strength is a decimal number from 0 to {most}"),
            ));
        }
        if !(1..=2).contains(&reference) {
            return Err(GpuError::shape(
                WHAT_S,
                format!("{pair}: the reference pass is 1 or 2"),
            ));
        }
        let Some(lp) = self.hp.loop_.filter(|lp| lp.passes > 1) else {
            return Err(GpuError::shape(
                WHAT_S,
                format!(
                    "{pair}: a trunk of {} stored layers run once, no loop: no core pass to \
                     extrapolate from",
                    self.hp.n_layer
                ),
            ));
        };
        if u32::try_from(lp.passes).is_ok_and(|passes| passes <= reference) {
            return Err(GpuError::shape(
                WHAT_S,
                format!(
                    "{pair}: the core runs {} passes, so pass {reference} has none after it: the \
                     reference is a pass before the last ({INK2_PASSES} names the count)",
                    lp.passes
                ),
            ));
        }
        Ok(())
    }

    /// Keep every visit's [`TAP_STAGES`] at each step's position from now on ([`Body::taps`]).
    /// Load-time work: before any capture.
    pub fn arm_taps(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        if self.placed.is_some() {
            return Err(GpuError::state(
                "inkling2::Body::arm_taps",
                "a whole-card load (a placed step carries no taps)",
            ));
        }
        let block: usize = self.tap_widths().iter().sum();
        self.taps = Some(DeviceBuffer::zeroed(
            gpu.stream(),
            self.visits.len() * block,
        )?);
        Ok(())
    }

    /// Stop keeping the visits' outputs ([`Body::arm_taps`]); a capture after it holds no tap's
    /// copy.
    pub fn disarm_taps(&mut self) {
        self.taps = None;
    }

    /// Every visit's [`TAP_STAGES`] at the last step's position, visit-major and the stages in
    /// order within a visit; refused by name when the taps are not armed. Synchronizes `stream`.
    pub fn taps(&self, stream: &CudaStream) -> Result<Vec<f32>, GpuError> {
        let t = self
            .taps
            .as_ref()
            .ok_or(GpuError::state(STEP, "the armed taps"))?;
        stream.synchronize()?;
        Ok(t.to_host_vec(stream)?)
    }

    /// Route every visit's feed-forward block by `ids` and `weights` (visit-major, the router's
    /// top count a visit, the weights as the router leaves them: normalized and scaled) instead
    /// of the router's picks, from the next step on, until [`Body::unforce_picks`]: a gate's
    /// teacher-forced chain. The first call allocates. Eager steps only: a capture reads the
    /// buffers it was captured over. Refused by name: other lengths, an id past the experts.
    pub fn force_picks(
        &mut self,
        gpu: &Gpu,
        (ids, weights): (&[u32], &[f32]),
    ) -> Result<(), GpuError> {
        const WHAT: &str = "inkling2::Body::force_picks";
        let len = self.visits.len() * N_USED;
        if ids.len() != len || weights.len() != len {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} ids and {} weights; the visits take {len} each",
                    ids.len(),
                    weights.len()
                ),
            ));
        }
        if let Some(bad) = ids.iter().find(|&&id| id as usize >= self.d.n_expert) {
            return Err(GpuError::shape(
                WHAT,
                format!("expert {bad} of {}", self.d.n_expert),
            ));
        }
        let stream = gpu.stream();
        let f = match &mut self.forced {
            Some(f) => f,
            slot @ None => slot.insert(Forced {
                ids: DeviceBuffer::zeroed(stream, len)?,
                weights: DeviceBuffer::zeroed(stream, len)?,
            }),
        };
        f.ids.copy_from_host(stream, ids)?;
        f.weights.copy_from_host(stream, weights)?;
        Ok(())
    }

    /// Route by the router's picks again ([`Body::force_picks`]).
    pub fn unforce_picks(&mut self) {
        self.forced = None;
    }

    fn scratch_bytes(&self) -> usize {
        self.scratch_beside_pass() + self.pass.as_ref().map_or(0, pass::Pass::bytes)
    }

    /// The scratch the plan's scratch term holds: every buffer but the prompt pass's, which the
    /// plan reserves by its own formula ([`place::pass_bytes`]).
    fn scratch_beside_pass(&self) -> usize {
        self.s.bytes()
            + self
                .verify
                .as_ref()
                .map_or(0, pass::rows::VerifyBufs::bytes)
            + self.placed.as_ref().map_or(0, Placed::device_bytes)
            + self.acts.bytes()
            + self.step_in.bytes()
            + self.k.by.device_bytes()
            + self.taps.as_ref().map_or(0, DeviceBuffer::num_bytes)
            + self.draft.as_ref().map_or(0, DraftTaps::bytes)
            + self
                .layers
                .iter()
                .map(|l| l.bias.num_bytes() + l.ctrl.as_ref().map_or(0, |c| c.queries.num_bytes()))
                .sum::<usize>()
    }

    fn walk(&mut self, gpu: &Gpu, w: &Weights, head: &mut Head) -> Result<(), GpuError> {
        let Body {
            hp,
            d,
            visits,
            layers,
            stores,
            k,
            acts,
            s,
            step_in,
            messages,
            loopcd,
            taps,
            draft,
            forced,
            ctx,
            placed,
            ..
        } = self;
        let cx = GqaCx {
            what: STEP,
            gpu,
            w,
            kgemv: k.by.kgemv(),
            g32: &k.g32,
            flash: &k.flash,
            mma: false,
            out_gate: None,
            hidden: d.n,
            eps: hp.rms_eps,
            n_kv: d.n_kv,
            ctx: *ctx,
        };
        let mut walk = Walk {
            cx,
            k,
            acts,
            s,
            step_in,
            forced: forced.as_ref(),
            d: *d,
            eps: hp.rms_eps,
            clips: (hp.qk_clip, hp.rel_clip),
            act: Act::Situ {
                beta: hp.situ.gate_beta,
                linear_beta: hp.situ.value_beta,
            },
            route_scale: hp.weights_scale,
            mix_scale: 1.0 / (d.n as f32).sqrt(),
            block: hp.block,
            pushed: 0,
            prelude: 0,
            n_msg: 0,
            banked: false,
            loopcd: *loopcd,
            route_norm: k
                .route_norm
                .as_ref()
                .filter(|_| crate::imatrix::collector().is_none()),
            prequant: false,
        };
        walk.prequant = walk.route_norm.is_some() && placed.is_none();
        let core = hp.loop_.filter(|lp| lp.passes > 1);
        match placed.as_mut() {
            Some(Placed {
                host: PlacedHost { shell, side, .. },
                ..
            }) => {
                walk.embed_norm()?;
                let mut leg = StepLeg::new(gpu.stream(), &mut shell.hybrid);
                let mut step = StepWalk {
                    walk,
                    visits: &visits[..],
                    core,
                    messages: *messages,
                    layers: &layers[..],
                    stores: &mut stores[..],
                    placed: side,
                };
                step.run(&mut leg)?;
                walk = step.walk;
            }
            None => {
                walk.embed()?;
                for (slot, v) in visits.iter().enumerate() {
                    let l = v.layer as usize;
                    let layer = &layers[l];
                    if let Some(lp) = core
                        && l == lp.core_start
                    {
                        walk.pass_edge(v.pass)?;
                    }
                    if core.is_some_and(|lp| l == lp.core_end) {
                        walk.loop_boundary()?;
                    }
                    if let Some(t) = draft.as_mut()
                        && let Some(i) = t.slot(slot)
                    {
                        t.enter(gpu.stream(), i, &walk.s.x, 1)?;
                    }
                    let msg = *messages && v.pass > 0 && layer.ctrl.is_some();
                    walk.attn_half(slot, (l, layer), &mut stores[slot], msg)?;
                    walk.ffn_front(slot, layer, msg)?;
                    walk.ffn_shadow(slot, layer, &mut stores[slot])?;
                    if let Some(t) = taps.as_mut() {
                        walk.tap(t, slot)?;
                    }
                }
            }
        }
        walk.finish(
            visits.len(),
            head,
            (hp.softcap, hp.n_vocab_unpadded, hp.n_vocab),
        )?;
        if let Some(t) = draft.as_mut()
            && let Some(i) = t.slot(visits.len())
        {
            t.enter(gpu.stream(), i, head.normed(), 1)?;
        }
        Ok(())
    }
}

/// Teacher-forced picks: every visit's routed ids and their weights, visit-major, the router's
/// top count a visit.
struct Forced {
    ids: DeviceBuffer<u32>,
    weights: DeviceBuffer<f32>,
}

/// One visit's forced ids and weights as windows over the forced buffers.
type ForcedPicks<'a> = (Window<'a, u32>, Window<'a, f32>);

/// The step's borrowed parts and the walk's counters.
struct Walk<'a> {
    cx: GqaCx<'a>,
    k: &'a Kernels,
    acts: &'a mut Acts,
    s: &'a mut Scratch,
    step_in: &'a mut StepIn,
    forced: Option<&'a Forced>,
    d: Dims,
    eps: f32,
    /// The q/k and the relative rows' clip thresholds.
    clips: (f32, f32),
    act: Act,
    route_scale: f32,
    /// The mixes' score scale, `1 / √n`.
    mix_scale: f32,
    /// The layers a residual block spans.
    block: usize,
    /// Block inputs banked so far this step.
    pushed: usize,
    /// The prelude's banked blocks.
    prelude: usize,
    /// The message bank's rows past its last.
    n_msg: usize,
    /// Whether this visit banked the stream: its attention output is the feed-forward input.
    banked: bool,
    /// LoopCD-Hidden at the loop→coda boundary ([`Walk::pass_edge`], [`Walk::loop_boundary`]);
    /// `None` off.
    loopcd: Option<LoopCd>,
    /// The fused feed-forward norm and router ([`RouteNormKernels`]) where the router is the
    /// 128-expert instance and no collector reads the norm's input.
    route_norm: Option<&'a RouteNormKernels>,
    /// The card leg reads the fused launch's q8_1 planes: the whole-card step, where the walk's
    /// own shadow runs the leg (a placed layer's leg quantizes the normed row itself).
    prequant: bool,
}

/// `src`'s `rows` rows of `n` from row `from` into `dst` from row `to`, one copy; nothing for no
/// row.
fn copy_rows(
    stream: &CudaStream,
    (src, from): (&DeviceBuffer<f32>, usize),
    (dst, to): (&mut DeviceBuffer<f32>, usize),
    (rows, n): (usize, usize),
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let src = Window::<f32>::of(src, from * n * 4, rows * n)?;
    let mut dst = WindowMut::<f32>::of_mut(dst, to * n * 4, rows * n)?;
    copy_row(stream, &src, &mut dst, rows * n)
}

/// The values of each of [`TAP_STAGES`] a visit of widths `d`.
fn tap_widths(d: &Dims) -> [usize; TAP_STAGES.len()] {
    let (q, kv, r) = (d.n_head * HEAD, d.n_kv * HEAD, d.n_head * REL);
    [q, kv, kv, r, q, d.n, d.n, d.n, d.n, d.n]
}

/// The residual short conv's output scale: `1 / √(taps + 1)`, twice the taps for a dynamic
/// conv (`inkling2.cpp`'s `convolve`, f32).
fn conv_scale(taps: usize, dynamic: bool) -> f32 {
    let k = if dynamic { 2 * taps } else { taps };
    1.0 / ((k + 1) as f32).sqrt()
}

/// The attention input `j` (q, k, v) of a visit before its norm: the attention mix's row (row 0
/// of a windowed visit's one query), or the stream itself where the layer mixes none.
fn attn_input<'b>(
    (mix, x): (&'b PartedBuffer<f32, 3>, &'b DeviceBuffer<f32>),
    layer: &Layer,
    j: usize,
) -> &'b DeviceBuffer<f32> {
    match layer.attn_query {
        Some(_) => mix.part(if layer.windowed { 0 } else { j }),
        None => x,
    }
}

impl<'a> Walk<'a> {
    /// Visit `slot`'s [`TAP_STAGES`] into its block of `t`.
    fn tap(&mut self, t: &mut DeviceBuffer<f32>, slot: usize) -> Result<(), GpuError> {
        let stream = self.cx.gpu.stream();
        let s = &*self.s;
        let ffn_inp = if self.banked { &s.attn_out } else { &s.ffn_inp };
        let rows = [
            &s.q,
            &s.k,
            &s.v,
            &s.r,
            &s.attn,
            &s.attn_out,
            ffn_inp,
            &s.moe,
            &s.ffn_out,
            &s.x,
        ];
        let widths = tap_widths(&self.d);
        let block: usize = widths.iter().sum();
        let mut at = slot * block;
        for (src, w) in rows.into_iter().zip(widths) {
            let mut dst = WindowMut::<f32>::of_mut(t, at * 4, w)?;
            copy_row(stream, src, &mut dst, w)?;
            at += w;
        }
        Ok(())
    }

    /// The token's embedding row, normed by the embedding norm into the stream; the row's
    /// position and live key count beside it.
    fn embed(&mut self) -> Result<(), GpuError> {
        let (gpu, w) = (self.cx.gpu, self.cx.w);
        let StepIn {
            words, pos, n_keys, ..
        } = &mut *self.step_in;
        {
            let ids = Window::<u32>::of(words, WORD_TOKEN * 4, 1)?;
            let pos0 = Window::<u32>::of(words, WORD_POS * 4, 1)?;
            self.k.q38.enqueue_embed_lookup(
                gpu,
                STEP,
                (w, "token_embd.weight"),
                EmbedIo {
                    ids: &ids,
                    pos0: &pos0,
                    first: 0,
                    width: self.d.n,
                    y: &mut self.s.emb,
                    pos,
                    n_keys,
                },
            )?;
        }
        self.embed_norm()
    }

    /// The embedding row's norm into the stream: the step's first block input. A placed load's
    /// row arrives from the host ([`Placed::refresh`]), so it starts here.
    fn embed_norm(&mut self) -> Result<(), GpuError> {
        let (gpu, w) = (self.cx.gpu, self.cx.w);
        gpu.elem().enqueue_rms_norm(
            gpu.stream(),
            &self.s.emb,
            w.f32_buf(STEP, names::TOKEN_EMBD_NORM)?,
            self.eps,
            self.d.n,
            1,
            &mut self.s.x,
        )
    }

    /// The first core visit of `pass`: pass 0 keeps the prelude's blocks and stream; a later pass
    /// takes the blocks the previous pass banked past its first as the message bank (copied out:
    /// this pass's banks land on their rows), the stream as the bank's last row, and restarts
    /// from the prelude.
    fn pass_edge(&mut self, pass: u32) -> Result<(), GpuError> {
        let stream = self.cx.gpu.stream();
        let n = self.d.n;
        let s = &mut *self.s;
        if pass == 0 {
            self.prelude = self.pushed;
            return copy_row(stream, &s.x, &mut s.prelude, n);
        }
        let first = self.prelude + 1;
        if self.pushed < first {
            return Err(GpuError::shape(
                STEP,
                format!(
                    "pass {pass} after {} banked blocks over a prelude of {}: a pass banks its \
                     first layer's input",
                    self.pushed, self.prelude
                ),
            ));
        }
        // The stream here is the core's output after `pass` passes (this edge opens pass `pass`,
        // counted from 0): the rule's reference when `pass` is the reference pass `b`, kept until
        // the boundary.
        if self.loopcd.is_some_and(|cd| cd.reference == pass) {
            copy_row(stream, &s.x, &mut s.h_ref, n)?;
        }
        self.n_msg = self.pushed - first;
        copy_rows(
            stream,
            (&s.banks, first),
            (&mut s.msg_bank, 0),
            (self.n_msg, n),
        )?;
        copy_row(stream, &s.x, &mut s.bank_last, n)?;
        self.pushed = self.prelude;
        copy_row(stream, &s.prelude, &mut s.x, n)
    }

    /// LoopCD-Hidden at the loop→coda boundary, before the first visit past the core reads the
    /// stream: the stream past the core's last pass becomes `h + ω (h − h_b)` over the row
    /// ([`crate::arch::inkling2::loop_cd`]), `h_b` the stream [`Walk::pass_edge`] saved; nothing
    /// off.
    fn loop_boundary(&mut self) -> Result<(), GpuError> {
        let Some(cd) = self.loopcd else {
            return Ok(());
        };
        let s = &mut *self.s;
        self.k.loop_cd.enqueue(
            self.cx.gpu.stream(),
            LoopCdArgs {
                h_b: &s.h_ref,
                omega: cd.omega,
                n: self.d.n,
                m: 1,
            },
            &mut s.x,
        )
    }

    /// The visit's attention half (module doc, steps 2 to 5), the stream joined.
    #[allow(
        clippy::too_many_lines,
        reason = "one sublayer in the reference's order: the messages, the inputs, the \
                  projections, the convs, the epilogue, the attention and the join"
    )]
    fn attn_half(
        &mut self,
        slot: usize,
        (l, layer): (usize, &Layer),
        store: &mut VisitStore,
        msg: bool,
    ) -> Result<(), GpuError> {
        let (gpu, w) = (self.cx.gpu, self.cx.w);
        let stream = gpu.stream();
        let d = self.d;
        let n = d.n;
        let fault = gpu.layer_sink(slot)?;
        let ctrl = match (msg, layer.ctrl.as_ref()) {
            (true, Some(c)) => Some(c),
            (true, None) => {
                return Err(GpuError::state(STEP, "a core layer's controllers"));
            }
            (false, _) => None,
        };
        let mix_args = |banks, n_banks, cur, queries, nq| AttnResNormedArgs {
            banks,
            n_banks,
            stride: n,
            cur,
            queries,
            nq,
            scale: self.mix_scale,
            eps: MIX_EPS,
            n,
            m: 1,
            fault,
        };
        {
            let Scratch {
                msg_bank,
                bank_last,
                banks,
                x,
                msg,
                mix,
                mix_step,
                ..
            } = &mut *self.s;
            // The message mix and the attention mix read nothing the other writes: one pair.
            let msgs = ctrl.map(|c| {
                (
                    mix_args(msg_bank, self.n_msg, bank_last, &c.queries, MAX_NQ),
                    msg.whole_mut(),
                )
            });
            let attn = match &layer.attn_query {
                Some((query, nq)) => Some((
                    mix_args(banks, self.pushed, x, w.f32_buf(STEP, query)?, *nq),
                    mix.whole_mut(),
                )),
                None => None,
            };
            let (first, second) = match (msgs, attn) {
                (Some(m), a) => (Some(m), a),
                (None, a) => (a, None),
            };
            if let Some(first) = first {
                self.k.step_mix.enqueue(stream, first, second, mix_step)?;
            }
        }
        let n_in = if layer.windowed && ctrl.is_none() {
            1
        } else {
            3
        };
        let fused = layer.norm_proj && crate::imatrix::collector().is_none();
        {
            let Scratch {
                mix,
                msg: msgs,
                x,
                ctl,
                h,
                ..
            } = &mut *self.s;
            if let Some(c) = ctrl {
                let args = |j: usize| -> Result<LoopControlArgs<'_>, GpuError> {
                    let [down, gain, forget] = &c.w[j];
                    Ok(LoopControlArgs {
                        cur: attn_input((mix, x), layer, j),
                        msg: msgs.part(MSG_ATTN[j]),
                        down: w.f32_buf(STEP, down)?,
                        gain: w.f32_buf(STEP, gain)?,
                        forget: w.f32_buf(STEP, forget)?,
                        n,
                        rank: d.rank,
                        m: 1,
                        eps: MIX_EPS,
                        fault,
                    })
                };
                let [c0, c1, c2] = ctl;
                self.k.ctrl.enqueue_attn(
                    stream,
                    [args(0)?, args(1)?, args(2)?],
                    h,
                    [c0, c1, c2],
                )?;
            }
        }
        // The inputs' norms and their projections: q, the relative rows, the sinks and the gate read
        // the q input, k and its taps the k input, v and its taps the v input.
        if fused {
            let (ik, iv) = if n_in == 1 { (0, 0) } else { (1, 2) };
            let Scratch {
                mix,
                x,
                ctl,
                q,
                k_raw,
                v_raw,
                r,
                sinks,
                gate,
                k_taps,
                v_taps,
                ..
            } = &mut *self.s;
            let (mix, x, ctl) = (&*mix, &*x, &*ctl);
            // Inputs past the visit's count repeat input 0 and are not read.
            let at = |i: usize| if i < n_in { i } else { 0 };
            let src: [&DeviceBuffer<f32>; 3] = std::array::from_fn(|i| {
                if ctrl.is_some() {
                    &ctl[at(i)]
                } else {
                    attn_input((mix, x), layer, at(i))
                }
            });
            let gain = [
                w.f32_buf(STEP, &layer.norms[at(0)])?,
                w.f32_buf(STEP, &layer.norms[at(1)])?,
                w.f32_buf(STEP, &layer.norms[at(2)])?,
            ];
            let sink = w.f32_tensor(STEP, &layer.sink.name)?;
            // A windowed layer has no taps: the sink rows stand in, unread.
            let (kt, vt) = match &layer.taps {
                Some([tk, tv]) => (w.f32_tensor(STEP, &tk.name)?, w.f32_tensor(STEP, &tv.name)?),
                None => (sink, sink),
            };
            if layer.q.ty == SiteTy::Bf16 {
                self.k.proj_bf16.enqueue(
                    stream,
                    NormProjBf16Args {
                        x: src,
                        gain,
                        ik,
                        iv,
                        eps: self.eps,
                        k: n,
                        m: 1,
                        fault,
                        bf16: [
                            bf16_site(w, &layer.q, q)?,
                            bf16_site(w, &layer.k, k_raw)?,
                            bf16_site(w, &layer.v, v_raw)?,
                            bf16_site(w, &layer.rel, r)?,
                            bf16_site(w, &layer.gate, gate)?,
                        ],
                        sink: F32Site { w: sink, y: sinks },
                        kt: F32Site { w: kt, y: k_taps },
                        vt: F32Site { w: vt, y: v_taps },
                        taps: layer.taps.is_some(),
                    },
                )?;
            } else {
                self.k.proj.enqueue(
                    stream,
                    NormProjArgs {
                        x: src,
                        gain,
                        ik,
                        iv,
                        eps: self.eps,
                        k: n,
                        fault,
                        q8: [
                            q8_site(w, &layer.q, q)?,
                            q8_site(w, &layer.k, k_raw)?,
                            q8_site(w, &layer.v, v_raw)?,
                            q8_site(w, &layer.rel, r)?,
                            q8_site(w, &layer.gate, gate)?,
                        ],
                        sink: F32Site { w: sink, y: sinks },
                        kt: F32Site { w: kt, y: k_taps },
                        vt: F32Site { w: vt, y: v_taps },
                        taps: layer.taps.is_some(),
                    },
                )?;
            }
        } else {
            // A site at a time: an input is normed and quantized in one launch where a site reads its
            // q8_1 form, which every such site of the input then reads.
            let Scratch {
                mix,
                x,
                ctl,
                xn,
                q,
                k_raw,
                v_raw,
                r,
                sinks,
                gate,
                k_taps,
                v_taps,
                ..
            } = &mut *self.s;
            let (mix, x, ctl) = (&*mix, &*x, &*ctl);
            let (qw, kvw, tw) = (d.n_head * HEAD, d.n_kv * HEAD, d.n_kv * d.taps);
            let mut qs: Vec<SiteOut<'_, '_>> = vec![
                (&layer.q, qw, q),
                (&layer.rel, d.n_head * REL, r),
                (&layer.sink, d.n_head, sinks),
                (&layer.gate, qw, gate),
            ];
            let mut ks: Vec<SiteOut<'_, '_>> = vec![(&layer.k, kvw, k_raw)];
            let mut vs: Vec<SiteOut<'_, '_>> = vec![(&layer.v, kvw, v_raw)];
            if let Some([tk, tv]) = &layer.taps {
                ks.push((tk, tw, k_taps));
                vs.push((tv, tw, v_taps));
            }
            if n_in == 1 {
                qs.append(&mut ks);
                qs.append(&mut vs);
            }
            let mut rows = StepSites {
                cx: self.cx,
                acts: &mut *self.acts,
                fused: &self.k.fused,
            };
            let inputs = xn.iter_mut().zip([&mut qs, &mut ks, &mut vs]);
            for (j, (y, sites)) in inputs.enumerate().take(n_in) {
                let src = if ctrl.is_some() {
                    &ctl[j]
                } else {
                    attn_input((mix, x), layer, j)
                };
                rows.normed((slot, 1), src, &layer.norms[j], y, sites)?;
            }
        }
        // The k and v short convs on the visit's ring run inside the epilogue's launch, which
        // appends the key and value rows.
        let ring = d.ring;
        let (heads, dynamic) = if layer.windowed {
            (0, false)
        } else {
            (d.n_kv, true)
        };
        {
            let (s, step_in) = (&mut *self.s, &*self.step_in);
            let word = if store.shape.ring {
                WORD_RING
            } else {
                WORD_POS
            };
            let at = Window::<u32>::of(&step_in.words, word * 4, 1)?;
            self.k.clip.enqueue_conv(
                stream,
                QkClipArgs {
                    q: &mut s.q,
                    k: &mut s.k,
                    v: &mut s.v,
                    r: &mut s.r,
                    gq: w.f32_buf(STEP, &layer.q_clip)?,
                    gr: w.f32_buf(STEP, &layer.rel_clip)?,
                    tau: if layer.windowed {
                        &step_in.one
                    } else {
                        &step_in.tau
                    },
                    pos: &at,
                    v_eps: self.eps,
                    qk_thresh: self.clips.0,
                    r_thresh: self.clips.1,
                    n_head: d.n_head,
                    n_kv: d.n_kv,
                    ctx: store.shape.rows,
                    m: 1,
                    fault,
                    cache_k: &mut store.kc,
                    cache_v: &mut store.vc,
                },
                QkClipConv {
                    ring,
                    ch: d.ch,
                    base: [d.bases[0], d.bases[1]],
                    heads,
                    scale: conv_scale(d.taps, dynamic),
                    x: [&s.k_raw, &s.v_raw],
                    weights: [
                        w.f32_buf(STEP, &layer.convs[0])?,
                        w.f32_buf(STEP, &layer.convs[1])?,
                    ],
                    dynamic: [&s.k_taps, &s.v_taps],
                    pos: &step_in.pos,
                    state: &mut store.conv,
                },
            )?;
            self.k.rel.enqueue(
                stream,
                RelBiasArgs {
                    q: &s.q,
                    kc: &store.kc,
                    vc: &store.vc,
                    n_keys: &step_in.n_keys,
                    r: &s.r,
                    bias: &layer.bias,
                    extent: layer.extent,
                    scale: 1.0 / (HEAD as f32).sqrt(),
                    n_kv: d.n_kv,
                    ctx: self.cx.ctx,
                    ring_rows: store.shape.ring.then_some(store.shape.rows),
                    m: 1,
                    window: if layer.windowed { d.window } else { 0 },
                    sinks: &s.sinks,
                    part_v: &mut s.part_v,
                    part_ms: &mut s.part_ms,
                    fault,
                    y: &mut s.attn,
                },
                d.n_head,
            )?;
            self.k.out_gate.enqueue_out_gate(
                stream,
                OutGateArgs {
                    kind: OutGate::Proj,
                    attn: &s.attn,
                    gate: &s.gate,
                    n_head: d.n_head,
                    m: 1,
                    fault,
                    y: &mut s.gated,
                },
            )?;
        }
        // The block join: a block's first layer banks the stream and its attention output is the
        // new stream; any other adds the two.
        let banked = l % self.block == 0;
        if banked && self.pushed + 1 >= MAX_VECS {
            return Err(GpuError::shape(
                STEP,
                format!("a bank past {} blocks at visit {slot}", self.pushed),
            ));
        }
        // A Q8_0 output projection runs its post conv and the add of the join in its own launch,
        // unless the imatrix collector reads the projection's input.
        let in_tail = layer.o.ty == SiteTy::Q8_0 && crate::imatrix::collector().is_none();
        if in_tail {
            let (qs, planes) = w.q8_planes(STEP, &layer.o.name)?;
            let s = &mut *self.s;
            self.k.tail.enqueue_gemv_conv(
                stream,
                GemvConvArgs {
                    qs,
                    d: planes,
                    x: &s.gated,
                    conv: TailConvArgs {
                        ring,
                        ch: d.ch,
                        base: d.bases[2],
                        scale: conv_scale(d.taps, false),
                        weights: w.f32_buf(STEP, &layer.convs[2])?,
                        pos: &self.step_in.pos,
                        state: &mut store.conv,
                    },
                    join: !banked,
                    stream: &s.x,
                    fault,
                    out: &mut s.attn_out,
                    joined: &mut s.ffn_inp,
                },
            )?;
        } else {
            let (cx, acts, s) = (&self.cx, &mut *self.acts, &mut *self.s);
            layer.o.project(cx, acts, slot, &s.gated, &mut s.o)?;
            self.k.conv.enqueue(
                stream,
                ConvResArgs {
                    ring,
                    d: n,
                    base: d.bases[2],
                    ch: d.ch,
                    heads: 0,
                    m: 1,
                    x: &s.o,
                    weights: w.f32_buf(STEP, &layer.convs[2])?,
                    dynamic: &s.k_taps,
                    pos: &self.step_in.pos,
                    fault,
                    scale: conv_scale(d.taps, false),
                    y: &mut s.attn_out,
                    state: &mut store.conv,
                },
            )?;
        }
        let s = &mut *self.s;
        self.banked = banked;
        if banked {
            let mut row = WindowMut::<f32>::of_mut(&mut s.banks, self.pushed * n * 4, n)?;
            copy_row(stream, &s.x, &mut row, n)?;
            self.pushed += 1;
            Ok(())
        } else if in_tail {
            Ok(())
        } else {
            gpu.elem()
                .enqueue_add(stream, &s.x, &s.attn_out, n, &mut s.ffn_inp)
        }
    }

    /// The feed-forward block's front: the mix of the banked blocks and the joined stream, the
    /// ffn controller where the messages run, the ffn norm and the router.
    fn ffn_front(&mut self, slot: usize, layer: &Layer, msg: bool) -> Result<(), GpuError> {
        let (gpu, w) = (self.cx.gpu, self.cx.w);
        let stream = gpu.stream();
        let n = self.d.n;
        let fault = gpu.layer_sink(slot)?;
        let s = &mut *self.s;
        let cur = if self.banked { &s.attn_out } else { &s.ffn_inp };
        self.k.step_mix.enqueue(
            stream,
            (
                AttnResNormedArgs {
                    banks: &s.banks,
                    n_banks: self.pushed,
                    stride: n,
                    cur,
                    queries: w.f32_buf(STEP, &layer.ffn_query)?,
                    nq: 1,
                    scale: self.mix_scale,
                    eps: MIX_EPS,
                    n,
                    m: 1,
                    fault,
                },
                &mut s.fmix,
            ),
            None,
            &mut s.mix_step,
        )?;
        let normed_in = match (msg, layer.ctrl.as_ref()) {
            (true, Some(c)) => {
                let [down, gain, forget] = &c.w[3];
                self.k.ctrl.enqueue(
                    stream,
                    LoopControlArgs {
                        cur: &s.fmix,
                        msg: s.msg.part(MSG_FFN),
                        down: w.f32_buf(STEP, down)?,
                        gain: w.f32_buf(STEP, gain)?,
                        forget: w.f32_buf(STEP, forget)?,
                        n,
                        rank: self.d.rank,
                        m: 1,
                        eps: MIX_EPS,
                        fault,
                    },
                    &mut s.h,
                    &mut s.fctl,
                )?;
                &s.fctl
            }
            (true, None) => return Err(GpuError::state(STEP, "a core layer's controllers")),
            (false, _) => &s.fmix,
        };
        let rin = RouteIn {
            w: w.f32_tensor(STEP, &layer.router)?,
            bias: Some(w.f32_buf(STEP, &layer.probs_b)?),
            scale: self.route_scale,
            fault,
        };
        if let (Some(fused), RouteOut::E128(out)) = (self.route_norm, &mut s.route) {
            // The norm, its q8_1 form and the router in one launch.
            let front = s
                .front
                .as_mut()
                .ok_or(GpuError::state(STEP, "the fused front's buffers"))?;
            return fused.enqueue(
                stream,
                RouteNormArgs {
                    w: rin.w,
                    x: normed_in,
                    gain: w.f32_buf(STEP, &layer.ffn_norm)?,
                    bias: w.f32_buf(STEP, &layer.probs_b)?,
                    eps: self.eps,
                    scale: self.route_scale,
                    fault,
                },
                RouteNormOut {
                    y: &mut s.fxn,
                    act: &mut front.act,
                    route: out,
                    ticket: &mut front.ticket,
                },
            );
        }
        gpu.elem().enqueue_rms_norm(
            stream,
            normed_in,
            w.f32_buf(STEP, &layer.ffn_norm)?,
            self.eps,
            n,
            1,
            &mut s.fxn,
        )?;
        self.k.router.route(stream, &s.fxn, &rin, &mut s.route)
    }

    /// The forced picks of visit `slot`: its ids and weights as windows over the forced buffers
    /// ([`Body::force_picks`]), `None` when the router's own picks run.
    fn forced_picks(&self, slot: usize) -> Result<Option<ForcedPicks<'a>>, GpuError> {
        self.forced
            .map(|f| {
                let at = slot * N_USED * 4;
                Ok((
                    Window::<u32>::of(&f.ids, at, N_USED)?,
                    Window::<f32>::of(&f.weights, at, N_USED)?,
                ))
            })
            .transpose()
    }

    /// The feed-forward block's shadow and back where every expert is resident: every pick on the
    /// card's slots (every expert resident, so a pick's id is its place), then one launch for the
    /// slots' weighted sum, the post conv of the sum and the stream's add. A placed layer's host
    /// tier makes the sum another way and runs [`Walk::ffn_back`].
    fn ffn_shadow(
        &mut self,
        slot: usize,
        layer: &Layer,
        store: &mut VisitStore,
    ) -> Result<(), GpuError> {
        let (gpu, w) = (self.cx.gpu, self.cx.w);
        let stream = gpu.stream();
        let d = self.d;
        let stacks = layer_card_stacks(w, layer)?;
        let forced = self.forced_picks(slot)?;
        let s = &mut *self.s;
        let (sel, weights): (&DeviceBuffer<u32>, &DeviceBuffer<f32>) = match &forced {
            Some((ids, ws)) => (ids, ws),
            None => (s.route.ids(), s.route.weights()),
        };
        let down: &DeviceBuffer<f32> = if self.prequant {
            // The fused launch wrote the normed row's q8_1 planes: the leg's other launches.
            let front = s
                .front
                .as_mut()
                .ok_or(GpuError::state(STEP, "the fused front's buffers"))?;
            let quant = QuantRun {
                layer: slot,
                stacks: &stacks,
                act: &front.act,
                m: 1,
                sel,
                n_card: d.n_expert,
                rule: self.act,
            };
            self.k
                .leg
                .enqueue_rows_quantized(gpu, &mut s.leg, &quant, &mut front.down)?;
            &front.down
        } else {
            let run = LegRun {
                layer: slot,
                stacks: &stacks,
                normed: &s.fxn,
                m: 1,
                sel,
                n_card: d.n_expert,
                rule: self.act,
            };
            self.k.leg.enqueue(gpu, &mut s.leg, &run, None)?;
            s.leg.down()
        };
        let inp = if self.banked { &s.attn_out } else { &s.ffn_inp };
        self.k.tail.enqueue_card_acc_conv(
            stream,
            CardAccConvArgs {
                down,
                w: weights,
                sel,
                n_card: d.n_expert,
                n: d.n,
                conv: TailConvArgs {
                    ring: d.ring,
                    ch: d.ch,
                    base: d.bases[3],
                    scale: conv_scale(d.taps, false),
                    weights: w.f32_buf(STEP, &layer.convs[3])?,
                    pos: &self.step_in.pos,
                    state: &mut store.conv,
                },
                inp,
                fault: gpu.layer_sink(slot)?,
                acc: &mut s.moe,
                conv_out: &mut s.ffn_out,
                y: &mut s.x,
            },
        )
    }

    /// The feed-forward block's back where the host tier made the routed sum: its post conv and
    /// the stream's sum.
    fn ffn_back(
        &mut self,
        slot: usize,
        layer: &Layer,
        store: &mut VisitStore,
    ) -> Result<(), GpuError> {
        let (gpu, w) = (self.cx.gpu, self.cx.w);
        let stream = gpu.stream();
        let d = self.d;
        let s = &mut *self.s;
        self.k.conv.enqueue(
            stream,
            ConvResArgs {
                ring: d.ring,
                d: d.n,
                base: d.bases[3],
                ch: d.ch,
                heads: 0,
                m: 1,
                x: &s.moe,
                weights: w.f32_buf(STEP, &layer.convs[3])?,
                dynamic: &s.k_taps,
                pos: &self.step_in.pos,
                fault: gpu.layer_sink(slot)?,
                scale: conv_scale(d.taps, false),
                y: &mut s.ffn_out,
                state: &mut store.conv,
            },
        )?;
        let ffn_inp = if self.banked { &s.attn_out } else { &s.ffn_inp };
        gpu.elem()
            .enqueue_add(stream, ffn_inp, &s.ffn_out, d.n, &mut s.x)
    }

    /// The head: the mix of the banked blocks and the stream into the head's input, then the
    /// head's norm, projection, softcap, the padded columns at [`PAD_LOGIT`] and the argmax.
    fn finish(
        &mut self,
        n_visits: usize,
        head: &mut Head,
        (cap, unpadded, padded): (f32, usize, usize),
    ) -> Result<(), GpuError> {
        let (gpu, w) = (self.cx.gpu, self.cx.w);
        let stream = gpu.stream();
        let n = self.d.n;
        let s = &mut *self.s;
        self.k.step_mix.enqueue(
            stream,
            (
                AttnResNormedArgs {
                    banks: &s.banks,
                    n_banks: self.pushed,
                    stride: n,
                    cur: &s.x,
                    queries: w.f32_buf(STEP, names::OUTPUT_RES_QUERY)?,
                    nq: 1,
                    scale: self.mix_scale,
                    eps: MIX_EPS,
                    n,
                    m: 1,
                    fault: gpu.layer_sink(n_visits)?,
                },
                head.input_mut(),
            ),
            None,
            &mut s.mix_step,
        )?;
        head_logits((gpu, w), head, &s.pad, (cap, unpadded, padded), 1)
    }
}

/// The head over its `m` input rows: the norm, the projection, the softcap at `cap`, the padded
/// columns past `unpadded` at [`PAD_LOGIT`] (`pad`'s, at least `m` rows of them), the argmax over
/// the `padded` columns. The rows lie column by column (`logits[v · m + r]`), so the padded
/// columns of every row are one tail.
fn head_logits(
    (gpu, w): (&Gpu, &Weights),
    head: &mut Head,
    pad: &DeviceBuffer<f32>,
    (cap, unpadded, padded): (f32, usize, usize),
    m: usize,
) -> Result<(), GpuError> {
    let stream = gpu.stream();
    let n_pad = (padded - unpadded) * m;
    head.enqueue_with_epilogue(gpu, w, |logits: &mut DeviceBuffer<f32>| {
        gpu.elem()
            .enqueue_softcap_rows(stream, logits, padded * m, cap)?;
        if n_pad > 0 {
            let mut tail = WindowMut::<f32>::of_mut(logits, unpadded * m * 4, n_pad)?;
            copy_row(stream, pad, &mut tail, n_pad)?;
        }
        Ok(())
    })
}

impl ChainBody for Body {
    type Input = DecodeInput;
    type Host = Placed;
    const UNHOSTED_POOL: bloomery_levers::UnhostedPool = bloomery_levers::UnhostedPool::NotCarried;

    fn card_taps(
        m: &mut GpuModel<Self>,
        rows: usize,
    ) -> Result<Option<crate::draft_taps::CardTaps<'_>>, GpuError> {
        let (gpu, _, body) = m.body_parts("card_taps")?;
        match body.draft.as_mut() {
            Some(t) => t.on_card(gpu.stream(), rows).map(Some),
            None => Ok(None),
        }
    }

    fn arch() -> Arch {
        Arch::Inkling2
    }

    /// The step at `pos`; a position past the stores is refused by name.
    fn decode_input(&mut self, token: u32, pos: u32) -> Result<DecodeInput, GpuError> {
        if pos as usize >= self.ctx {
            return Err(GpuError::shape(
                "inkling2::Body::decode_input",
                format!("a step at position {pos} in stores of {}", self.ctx),
            ));
        }
        Ok(DecodeInput { token, pos })
    }

    /// The words and the global visits' factor: two copies. Refused by name, before either, off
    /// the position the stores stand at.
    fn refresh(&mut self, stream: &CudaStream, input: &DecodeInput) -> Result<(), GpuError> {
        if input.pos != self.held {
            return Err(GpuError::shape(
                STEP,
                format!(
                    "a step at position {}; the stores stand at {} (a call that failed \
                     part-way: reset)",
                    input.pos, self.held
                ),
            ));
        }
        self.apply_cut(stream)?;
        self.fit(input.pos as usize, 1)?;
        self.fence(input.pos + 1)?;
        let tau = state::tau_of(input.pos, self.hp.log_floor, self.hp.log_alpha);
        self.step_in
            .refresh(stream, (input.token, input.pos), (self.ring, tau))?;
        // A step lays one row into the draft's taps, whatever the walk before it laid.
        if let Some(t) = self.draft.as_mut() {
            t.plan(1);
        }
        if let Some(p) = self.placed.as_mut() {
            p.refresh(
                stream,
                input.token,
                (
                    &mut self.s.emb,
                    &mut self.step_in.pos,
                    &mut self.step_in.n_keys,
                ),
                input.pos,
            )?;
        }
        self.held = input.pos + 1;
        self.wrote_to(self.held);
        Ok(())
    }

    fn enqueue_chain(&mut self, gpu: &Gpu, w: &Weights, head: &mut Head) -> Result<(), GpuError> {
        self.walk(gpu, w, head)
    }

    /// Every conv ring back to zero in place (a captured chain keeps their addresses), and the
    /// K/V rooms' pages past the ended sequence's reach given back ([`Body::settle_rooms`]). The
    /// K and V planes need nothing else: no row at or past the live count is read, and every row
    /// below it is written by its own step first. With the give-back on
    /// ([`rooms::KvGiveback::Reset`]) the pages past the plan's floor go back whatever the
    /// sequence reached; the experts the sequence demoted for them are restored by the tail
    /// ([`Body::reset_tail`]), which runs once this has emptied the sequence. Off, a reset leaves
    /// the pool as the sequence left it.
    fn reset(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let t0 = Instant::now();
        let stream = gpu.stream();
        self.giveback.phases = rooms::GivePhases::default();
        for store in &mut self.stores {
            store.clear(stream)?;
        }
        self.giveback.phases.clear = t0.elapsed();
        self.settle_rooms()?;
        if let Some(p) = self.placed.as_mut() {
            let t = Instant::now();
            p.reset(stream)?;
            self.giveback.phases.settle = t.elapsed();
        }
        self.held = 0;
        self.end = 0;
        self.conv_end = 0;
        self.ckpt.clear();
        if let Some(media) = self.media.as_mut() {
            media.images.clear();
            media.stage.end();
        }
        self.giveback.phases.body = t0.elapsed();
        Ok(())
    }

    /// The experts the ended sequence demoted for its K/V pages, restored and seeded
    /// ([`Body::give_back_at_reset`]; nothing with the give-back off). A body whose sequence is
    /// empty and a model that stands at 0 when this runs ([`crate::GpuModel::reset`]): a failure
    /// here (the card's free bytes unreadable, the seed's failure after a restore, which breaks
    /// the residency machine) is the reset's error and leaves no half reset sequence behind.
    fn reset_tail(&mut self, gpu: &Gpu, parked_keep: u64) -> Result<(), GpuError> {
        let t = Instant::now();
        let done = self.give_back_at_reset(gpu, parked_keep);
        self.giveback.phases.body += t.elapsed();
        done
    }

    fn free_card_room(&mut self, site: &'static str, want: u64) -> Result<bool, GpuError> {
        self.free_card_room_elastic(site, want)
    }

    /// `attention.layer_norm_rms_epsilon`: every norm's, the head's included.
    fn head_eps(&self) -> f32 {
        self.hp.rms_eps
    }

    fn resident_bytes(&self) -> usize {
        self.store_bytes() + self.scratch_bytes()
    }

    /// The stored layers: a visit's stores are its own, its weights its layer's.
    fn layers(&self) -> Range<usize> {
        0..self.layers.len()
    }

    fn host(&mut self) -> Option<&mut Placed> {
        self.placed.as_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CHECKPOINT_EVERY, CardFormat, Program, accepts, checkpoint_price, conv_scale, dense_card,
    };
    use chain::linear::Ring;
    use gguf::{GgmlType, TensorInfo};
    use model::arch::delta_mla::Situ;
    use model::arch::inkling2::hparams::{Dialect, Hparams, Loop};
    use model::placement::{ModelTensor, Role};

    /// A looped file of three stored layers (windowed, windowless, windowed) whose last two run
    /// twice: five visits (layers 0, 1, 2, 1, 2), three of them windowed (0, 2, 2). Two key heads
    /// of 128 values under a window of 1,024.
    fn looped() -> Hparams {
        Hparams {
            dialect: Dialect::Unsloth,
            n_blocks: 5,
            n_layer: 3,
            n_embd: 256,
            n_head: vec![8; 3],
            n_head_kv: vec![2; 3],
            head_dim: 128,
            rms_eps: 1e-6,
            n_ctx_train: 8192,
            n_vocab: 512,
            n_vocab_unpadded: 500,
            n_expert: 8,
            n_used: vec![4; 3],
            expert_ff: vec![64; 3],
            weights_scale: 1.0,
            softcap: 30.0,
            situ: Situ {
                gate_beta: 1.0,
                value_beta: 1.0,
            },
            d_rel: 8,
            extent: 4096,
            qk_clip: 100.0,
            rel_clip: 100.0,
            log_floor: 8192,
            log_alpha: 0.1,
            conv: 4,
            swa: 1024,
            windowed: vec![true, false, true],
            block: 4,
            loop_: Some(Loop {
                core_start: 1,
                core_end: 3,
                passes: 2,
                gate_rank: 4,
            }),
            defaults: Vec::new(),
        }
    }

    /// A point's host bytes are the conv rings of every visit (f32) and the window rows of each
    /// ringing visit's K and V planes (u16, `window - 1` keys of every key head).
    /// Mutants: the planes of every visit (not only the windowed ones) change the window term;
    /// the stores' rows in place of `window - 1` keys change it too; the conv ring at the reach
    /// alone drops `pass` rows from the conv term.
    #[test]
    fn a_point_prices_the_conv_rings_and_the_ringing_visits_window_rows() {
        let hp = looped();
        let price = checkpoint_price(&hp, 4096, None).expect("a price");
        let ch = 2 * 2 * 128 + 2 * 256;
        let conv_per_visit = Ring::with_pass(4, runtime::stores::PASS_ROWS).values(ch) as u64 * 4;
        let windowed_visits = 3u64;
        let window = windowed_visits * 2 * 2 * 1023 * 128 * 2;
        assert_eq!(price.point_bytes, 5 * conv_per_visit + window);
        assert_eq!(price.every, CHECKPOINT_EVERY);
        // Under the ring's rows nothing rings: the planes hold every position, a point is the conv
        // rings alone.
        let short = checkpoint_price(&hp, 1536, None).expect("a price");
        assert_eq!(short.point_bytes, 5 * conv_per_visit);
    }

    fn tensor(name: &str, ty: GgmlType) -> TensorInfo {
        TensorInfo {
            name: name.to_owned(),
            dims: vec![256, 4, 2],
            ty,
            offset: 0,
            nbytes: 0,
        }
    }

    /// A Q8_0 routed stack loads in the leg's blocks at once (not as planes to be freed and
    /// written again), a Q8_0 dense matrix and an NVFP4 stack keep their types' own layouts.
    #[test]
    fn a_q8_0_routed_stack_loads_in_the_legs_blocks() {
        let card = |name: &str, ty| dense_card(&tensor(name, ty));
        assert_eq!(
            card("blk.20.ffn_gate_up_exps.weight", GgmlType::Q8_0),
            Some(CardFormat::KQuant)
        );
        assert_eq!(
            card("blk.20.ffn_down_exps.weight", GgmlType::Q8_0),
            Some(CardFormat::KQuant)
        );
        assert_eq!(card("blk.20.attn_q.weight", GgmlType::Q8_0), None);
        assert_eq!(card("blk.0.ffn_gate_up_exps.weight", GgmlType::NVFP4), None);
    }

    /// A routed stack loads in the format the plan's rule gives its own type, whatever the type of
    /// its layer's other stack: a layer of a K-quant, i-quant or NVFP4 fused stack and a Q8_0 down
    /// is one the plan admits (`leg_runs`) and loads as the stacks the leg reads by their own
    /// types, the Q8_0 down in the leg's blocks as an all-Q8_0 layer's is, and no stack of it is
    /// left in a form the leg refuses.
    #[test]
    fn a_routed_stack_loads_in_the_plans_format_beside_any_other_stack() {
        const FUSED: &str = "blk.20.ffn_gate_up_exps.weight";
        const DOWN: &str = "blk.20.ffn_down_exps.weight";
        let rule = accepts::routed_rule(Program::Inkling2Body);
        let planned = |name: &str, ty| {
            let stack = ModelTensor {
                name: name.to_owned(),
                shard: 0,
                layer: Some(20),
                role: Role::RoutedExperts,
                ty,
                dims: vec![256, 4, 2],
                file_bytes: 0,
                gathered_rows: None,
            };
            rule.format(&stack).expect("a stack of a named part")
        };
        let loaded = |name: &str, ty| dense_card(&tensor(name, ty)).or(CardFormat::of(ty));
        for fused in [
            GgmlType::Q8_0,
            GgmlType::Q4_K,
            GgmlType::IQ3_S,
            GgmlType::NVFP4,
        ] {
            let layer = [fused, fused, GgmlType::Q8_0];
            assert_eq!(accepts::leg_runs(Program::Inkling2Body, layer), Some(true));
            for (name, ty) in [(FUSED, fused), (DOWN, GgmlType::Q8_0)] {
                assert!(planned(name, ty).is_some(), "{name} {ty}: no plan format");
                assert_eq!(loaded(name, ty), planned(name, ty), "{name} {ty}");
            }
        }
    }

    /// The conv scales are the reference's `1 / √(taps + 1)` and `1 / √(2·taps + 1)`.
    #[test]
    fn the_conv_scales_count_the_taps() {
        assert_eq!(
            conv_scale(4, false).to_bits(),
            (1.0f32 / 5.0f32.sqrt()).to_bits()
        );
        assert_eq!(conv_scale(4, true).to_bits(), (1.0f32 / 3.0f32).to_bits());
    }
}
