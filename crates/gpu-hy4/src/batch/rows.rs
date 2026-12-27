//! The verify: `m` consecutive positions ([`MAX_ROWS`] at most) as one captured pass, each row bit
//! for bit the decode step's at its position, and the take-back of the rows a caller refuses.
//!
//! The walk is the prompt batch's at `m` rows with the step's own launches in the two places the
//! batch runs a wide GEMM: a projection is the step's gemv over the rows as columns
//! ([`super::Arms::Cols`]), and the routed experts are the step's card leg over `m · 16` slots. On a
//! placed load a hosted layer hands its rows to the host tier as the columns of one image: one go,
//! one union serve and one wait a layer ([`Chain::Cols`]), so an expert two rows pick is read once.
//!
//! What a pass writes and how a refused row leaves it ([`Body::settle_verify`]):
//! - a **window ring** is not written by the pass. The rows stay in a stage a layer, the flash
//!   reads ring then stage, and the commit writes the accepted rows alone, so no row a refused one
//!   would have overwritten is ever lost;
//! - a **sparse layer's cache row, index row and pooled key** sit at their position. A row past the
//!   position is written again before any launch reads it: the cache by its own step, the index row
//!   before the pool that holds it is formed, a pooled key when its pool closes again. The index
//!   ring holds [`super::INDEX_RING`] rows, so the slots a refused row took are of positions no open
//!   pool holds. The count of live keys is the position's word, laid anew each call;
//! - the **engram history** goes back to its copy from before the pass and takes the accepted ids.
//!
//! Where the step runs work beside its chain ([`crate::body::Side`]) the pass does too, the same two
//! parts on a stream of its own ([`ColSide`]).
//!
//! The pass's buffers exist only on a load whose plan reserves them
//! (`PlanInputs::verify_reserve`) or that [`arm_verify`] gave them; the step and the prompt pass
//! are the same with and without them.

use bloomery_gpu::card_leg::{LegBufs, LegRun, LegShape, LegStacks, LegSum};
use bloomery_gpu::flash::RingCommitArgs;
use bloomery_gpu::hc_ident::{HC, HeadArgs};
use bloomery_gpu::head::Head;
use bloomery_gpu::host::StepLeg;
use bloomery_gpu::host::placed::{PlacedHost, PlacedSide};
use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::hybrid::{Chain, Hybrid};
use bloomery_gpu::kquant::Act;
use bloomery_gpu::latent::{INDEX_HEAD, INDEX_ROW, POOL};
use bloomery_gpu::model::{RowHeads, Rows};
use bloomery_gpu::routed_block::{RouteIn, RoutedRows, RouterEntry};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Branch, DeviceTensor, Gpu, GpuError, GpuModel, Q8Act, WindowMut, copy_row};
use bloomery_levers::PromptAttention;
use cuda_core::{CudaStream, DeviceBuffer};
use engram::hash::History;
use model::arch::hy4::hparams::Hparams;
use model::arch::hy4::names::{self, Sub};
use model::placement::kernels::DownForms;
use runtime::sched::{self, At, LayerProgram, Overlap, PortKind};

use super::pass::site_widths;
use super::{
    Arms, Buf, Cfg, ColForms, ColHeads, Env, Experts, FFN_NORM, FFN_OUT, INDEX_RING, L_OUT,
    N_EXPERT, N_USED, PassShape, Proj, Prompt, Span, Turn, WalkTaps, attention, engram, ffn, io,
    post, pre_norm, project, project_cols, stage, tap, tap_words, win, winu,
};
use crate::body::{Body, Ffn, Glu, Layer, ROW, Shape, Store};
use crate::draft_tap::DraftTap;

/// The most rows one verify runs.
pub const MAX_ROWS: usize = bloomery_gpu::model::MAX_PASS_ROWS;

/// What this file's refusals name.
const WHAT: &str = "hy4 verify";

/// The pass's geometry: one chunk and one unit of the most rows.
const CFG: Cfg = Cfg {
    cap: MAX_ROWS,
    q_rows: MAX_ROWS,
    ffn_rows: MAX_ROWS,
    attention: PromptAttention::Segments,
};

/// A store the take-back leaves as the refused rows would: a gate's instrument, which shows that
/// the gate reads that store. Nothing but a gate sets one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaveOut {
    /// Every row of the pass goes into the window rings, the refused ones over the rows they
    /// overwrite.
    Ring,
    /// The index rows go back by whole pools: the accepted rows of the pool left open are cleared
    /// with the refused ones.
    Pool,
    /// The engram history keeps the refused ids.
    History,
}

/// The verify's second stream, as a gate or a bench sets it ([`Body::set_verify_stream`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecondStream {
    /// One stream, on any device.
    Off,
    /// The second stream, on any device. A load has it where its step has one.
    On,
    /// [`SecondStream::On`], each fork behind [`LATE_COPIES`] copies that outlast what the chain runs
    /// beside it: a launch of the chain that reads the fork's rows before the join reads old ones. It
    /// cannot show a fork that reads the chain's rows too early: the copies only put that read off.
    Late,
}

/// The copies a late fork runs first, and the values of each: past the longest chain a gate puts
/// beside a fork, the attention of [`MAX_ROWS`] rows launched one by one.
const LATE_COPIES: usize = 64;
const LATE_VALUES: usize = 1 << 25;

/// What a pass runs beside its chain, on a stream behind the chain's: the output gate's projection
/// beside the launches from the query to the heads' values, and the shared expert beside the router
/// and the routed experts. Its forms and its stage are its own, and no launch of the chain writes
/// them: the chain fills the form the latent up reads while the fork fills the one the shared
/// expert's down reads, and the released model has the two at one width.
pub(super) struct ColSide {
    branch: Branch,
    forms: ColForms,
    /// Whether the layer being walked forks. One with a host share keeps one stream: its shared
    /// expert already runs beside the host's experts.
    pub(super) lent: bool,
    /// The forks of the last walk.
    forks: usize,
    late: Option<[DeviceBuffer<f32>; 2]>,
}

impl ColSide {
    /// The second stream of passes over `layers`. Load-time only.
    fn new(gpu: &Gpu, w: &Weights, layers: &[Layer], late: bool) -> Result<ColSide, GpuError> {
        let stream = gpu.stream();
        let sites: Vec<&super::Site> = layers.iter().flat_map(ColSide::sites).collect();
        let copy = || DeviceBuffer::zeroed(stream, LATE_VALUES);
        Ok(ColSide {
            branch: Branch::behind(gpu.stream_handle())?,
            forms: ColForms::new(stream, w, &sites, MAX_ROWS)?,
            lent: false,
            forks: 0,
            late: if late { Some([copy()?, copy()?]) } else { None },
        })
    }

    /// The sites whose launches a fork holds.
    fn sites(layer: &Layer) -> Vec<&super::Site> {
        let mut sites = vec![&layer.gate];
        if let Ffn::Routed { shared, .. } = &layer.ffn {
            sites.extend([&shared.gate, &shared.up, &shared.down]);
        }
        sites
    }

    /// The device bytes of [`ColSide::new`], whatever the sites' types.
    fn bytes_at(hp: &Hparams, sh: &Shape) -> usize {
        let ins = [sh.hidden, hp.experts.shared_width];
        let one_row: usize = ins.iter().map(|&k| Q8Act::bytes_at(1, k)).sum();
        let widest = (sh.max_heads * sh.head_v)
            .max(sh.hidden)
            .max(hp.experts.shared_width);
        one_row + ColForms::bytes_at(&ins, widest, MAX_ROWS)
    }

    /// Run `launches` beside the chain from here to [`ColSide::rejoin`]. The rows they write are the
    /// chain's to read only after it.
    pub(super) fn fork(
        &mut self,
        launches: impl FnOnce(&CudaStream, &mut ColForms) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let fork = self.branch.fork()?;
        if let Some([from, to]) = self.late.as_mut() {
            for _ in 0..LATE_COPIES {
                copy_row(fork.stream(), from, to, LATE_VALUES)?;
            }
        }
        launches(fork.stream(), &mut self.forms)?;
        fork.leave();
        self.forks += 1;
        Ok(())
    }

    /// Have the chain wait for the fork's launches.
    pub(super) fn rejoin(&mut self) -> Result<(), GpuError> {
        self.branch.rejoin()
    }
}

/// A verify whose rows wait for their commit.
#[derive(Clone, Copy, Debug)]
struct Pending {
    pos0: u32,
    m: usize,
    toks: [u32; MAX_ROWS],
}

/// The verify's buffers and the state of the pass that waits for its commit.
pub struct RowsPass {
    /// The prompt batch's rows at [`CFG`], its projections the step's.
    p: Prompt,
    leg: LegBufs,
    /// The places of the rows' routed slots in the card's stacks, on a placed load.
    sel: DeviceBuffer<u32>,
    /// A window layer's rows until the commit; `None` on a sparse layer.
    stages: Vec<Option<DeviceTensor<u16>>>,
    /// The engram history from before the pass.
    before: Option<History>,
    pending: Option<Pending>,
    leave_out: Option<LeaveOut>,
    /// A pass was enqueued: a graph may address the second stream's forms.
    walked: bool,
    /// The bytes beside the second stream's.
    bytes: usize,
}

/// The device bytes the verify holds on a load of `ctx` positions, never below what
/// [`RowsPass::new`] makes: the prompt batch's buffers at [`MAX_ROWS`] rows
/// ([`super::pass_bytes`], whose wide forms and routed GEMM rows, which the verify does not make,
/// stand for its one-row forms and its card leg), the forms a K-quant site reads several rows in
/// ([`ColForms::bytes_at`]), the step's per-head launches' ([`ColHeads`]), a stage a window layer and
/// the second stream's forms ([`ColSide`]), which a load on a card with its own memory leaves out. A
/// plan counts them as `PlanInputs::verify_reserve`, and the load holds the made bytes to it.
///
/// # Errors
/// [`GpuError`] by name for a shape the body is not built for.
pub fn verify_bytes(hp: &Hparams, ctx: usize) -> Result<u64, GpuError> {
    // The verify's attention is the step's, whose rows `ColHeads` holds: none of a chunk's beside them.
    let shape = PassShape::of(MAX_ROWS).attending(PromptAttention::Rows);
    let batch = super::pass_bytes(hp, ctx, shape)?;
    let stages = hp.n_layer * MAX_ROWS * ROW * size_of::<u16>();
    let counts: Vec<usize> = (0..hp.n_layer).map(|l| hp.heads(l)).collect();
    let sh = Shape::of(hp, ctx)?;
    let heads = ColHeads::bytes_at(&sh, &counts, MAX_ROWS);
    // The widest output of a site: a layer's queries, the index's or the engram's.
    let widest = (sh.max_heads * sh.head_k.max(sh.head_v))
        .max(sh.idx_heads * INDEX_HEAD)
        .max((HC + 1) * sh.hidden)
        .max(hp.dense_ff);
    let cols = ColForms::bytes_at(&site_widths(hp, &sh), widest, MAX_ROWS);
    let side = ColSide::bytes_at(hp, &sh);
    Ok(batch + (stages + heads + cols + side) as u64)
}

impl RowsPass {
    /// The verify's buffers over `body`'s layers. Load-time only.
    pub(crate) fn new(gpu: &Gpu, w: &Weights, body: &Body) -> Result<RowsPass, GpuError> {
        let stream = gpu.stream();
        let mut p = Prompt::of_step(gpu, w, body, CFG)?;
        p.hold_ring = true;
        if body.side.is_some()
            && let Arms::Cols(_, side) = &mut p.wide
        {
            *side = Some(Box::new(ColSide::new(gpu, w, &body.layers, false)?));
        }
        let mut downs = DownForms::NONE;
        for layer in &body.layers {
            if let Ffn::Routed { stacks, .. } = &layer.ffn
                && w.get(&stacks[2]).is_some()
            {
                let st = LegStacks::of(w, stacks.each_ref().map(String::as_str))?;
                let act = st.down_act().ok_or_else(|| {
                    GpuError::tensor(WHAT, stacks[2].clone(), "a down stack the card leg reads")
                })?;
                downs = downs.with(act);
            }
        }
        let shape = LegShape {
            cap: MAX_ROWS,
            slots_per_col: N_USED,
            n: body.sh.latent,
            ff: body.sh.expert_ff,
        };
        let leg = LegBufs::for_downs(stream, shape, downs)?;
        let sel = DeviceBuffer::zeroed(stream, MAX_ROWS * N_USED)?;
        let stages = body
            .layers
            .iter()
            .map(|l| {
                (!l.dsa)
                    .then(|| DeviceTensor::zeroed(stream, MAX_ROWS, ROW))
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let bytes = p.bytes()
            + leg.bytes()
            + sel.num_bytes()
            + stages
                .iter()
                .flatten()
                .map(|s| s.buf().num_bytes())
                .sum::<usize>();
        Ok(RowsPass {
            p,
            leg,
            sel,
            stages,
            before: None,
            pending: None,
            leave_out: None,
            walked: false,
            bytes,
        })
    }

    /// The device bytes the verify holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        let side = match &self.p.wide {
            Arms::Cols(_, Some(side)) => side.forms.bytes(),
            _ => 0,
        };
        self.bytes + side
    }

    /// The forks of the last pass enqueued (a graph's, when it was captured); 0 on one stream. Two a
    /// routed layer with no host share, one a dense layer, none a layer with one.
    #[must_use]
    pub fn forks(&self) -> usize {
        match &self.p.wide {
            Arms::Cols(_, Some(side)) => side.forks,
            _ => 0,
        }
    }

    /// Join a fork that a failed pass left open; nothing when none is.
    pub(crate) fn join(&mut self) {
        if let Arms::Cols(_, Some(side)) = &mut self.p.wide {
            drop(side.branch.walk());
        }
    }

    /// Have every later take-back leave a store out ([`LeaveOut`]), or none. A gate's instrument.
    pub fn leave_out(&mut self, store: Option<LeaveOut>) {
        self.leave_out = store;
    }

    /// Arm the taps of the passes captured after ([`Prompt::arm_taps`]).
    pub fn arm_taps(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        self.p.arm_taps(gpu)
    }

    /// The last pass's taps for its first `rows` rows ([`Prompt::taps`]).
    pub fn taps(&self, stream: &CudaStream, rows: usize) -> Result<WalkTaps, GpuError> {
        self.p.taps(stream, rows)
    }
}

/// Make the verify's buffers on the whole-card load `model`, whose passes [`GpuModel::step_rows`]
/// then captures. A placed load is refused by name: its host boundary's columns are made with the
/// load (`PlanInputs::verify_reserve`). So is a second call: a captured pass addresses the first
/// one's buffers.
pub fn arm_verify(model: &mut GpuModel<Body>) -> Result<(), GpuError> {
    let (gpu, w, body) = model.body_parts(WHAT)?;
    if body.placed.is_some() {
        return Err(GpuError::shape(
            WHAT,
            "a placed load opened without its verify: its host page holds one column a row \
             (a plan with a verify_reserve makes both)",
        ));
    }
    if body.rows.is_some() {
        return Err(GpuError::shape(
            WHAT,
            "a load whose verify is armed: its captured passes address the buffers it holds",
        ));
    }
    body.rows = Some(Box::new(RowsPass::new(gpu, w, body)?));
    Ok(())
}

/// The walk of one pass of `m` rows: each layer's attention sub-layer, then its feed-forward block
/// up to the host's go (the front), the card's work under the host's (the shadow) and the join on
/// (the back). A layer the card holds whole runs the three parts in turn.
struct RowsWalk<'a> {
    env: Env<'a>,
    stores: &'a mut [Store],
    p: &'a mut Prompt,
    leg: &'a mut LegBufs,
    sel: &'a mut DeviceBuffer<u32>,
    stages: &'a mut [Option<DeviceTensor<u16>>],
    tap: Option<&'a mut DraftTap>,
    side: Option<&'a mut PlacedSide>,
    m: usize,
    /// The streams' buffer that holds the next sub-layer's input.
    cur: usize,
}

/// Layer `l`'s routed block, or a named refusal.
struct Routed<'a> {
    down_lat: &'a super::Site,
    up_lat: &'a super::Site,
    stacks: &'a [String; 3],
    shared: &'a Glu,
    clamp: f32,
}

fn routed(layers: &[Layer], l: usize) -> Result<Routed<'_>, GpuError> {
    match &layers[l].ffn {
        Ffn::Routed {
            down_lat,
            up_lat,
            stacks,
            shared,
            clamp,
        } => Ok(Routed {
            down_lat,
            up_lat,
            stacks,
            shared,
            clamp: *clamp,
        }),
        Ffn::Dense(_) => Err(GpuError::shape(
            WHAT,
            format!("layer {l}: a routed part of a dense block"),
        )),
    }
}

/// The shared expert `glu` over `m` rows of `xn` into `shared` by way of `fg`, `fu` and `fa`, on `stream`
/// through `forms`.
fn shared_expert(
    at: (&Env<'_>, &CudaStream),
    forms: &mut ColForms,
    (l, m, glu): (usize, usize, &Glu),
    xn: &DeviceBuffer<f32>,
    [fg, fu, fa, shared]: [&mut DeviceBuffer<f32>; 4],
) -> Result<(), GpuError> {
    let (env, stream) = at;
    let (ff, hidden) = (glu.ff, env.sh.hidden);
    let halves = &mut [(&glu.gate, ff, &mut *fg), (&glu.up, ff, &mut *fu)];
    project_cols(at, forms, (l, m), xn, halves)?;
    env.gpu.elem().enqueue_swiglu(stream, fg, fu, m * ff, fa)?;
    project_cols(at, forms, (l, m), fa, &mut [(&glu.down, hidden, shared)])
}

impl RowsWalk<'_> {
    fn span(&self) -> Span {
        Span {
            cur: self.cur,
            r0: 0,
            index: 0,
            n: self.m,
        }
    }

    fn hosted(&self, l: usize) -> bool {
        self.side.as_ref().is_some_and(|s| s.hosted(l))
    }

    /// Layer `l`'s engram site and attention sub-layer, a window layer's rows left in its stage. From
    /// here on the layer's launches take the second stream or not.
    fn attention_half(&mut self, l: usize) -> Result<(), GpuError> {
        let lent = !self.hosted(l);
        if let Arms::Cols(_, Some(side)) = &mut self.p.wide {
            side.lent = lent;
        }
        if self.env.layers[l].engram.is_some() {
            engram(&self.env, self.p, l, self.span())?;
            self.cur ^= 1;
        }
        let sp = self.span();
        if let Some(held) = self.stages[l].as_mut() {
            std::mem::swap(&mut self.p.buf.stage, held);
        }
        let done = attention(&self.env, self.stores, self.p, l, sp, Turn::default());
        if let Some(held) = self.stages[l].as_mut() {
            std::mem::swap(&mut self.p.buf.stage, held);
        }
        done?;
        self.cur ^= 1;
        if let Some(t) = self.tap.as_deref_mut() {
            let list = (&self.p.buf.list, &self.p.buf.n_sel);
            t.keep_list(self.env.gpu, l, list, self.m)?;
        }
        Ok(())
    }

    /// A routed layer's block from the feed-forward norm to the experts' input: the router over the
    /// rows and the latent down, into the boundary on a hosted layer (`hy`), whose handoff and go
    /// follow. The shared expert starts beside them where the layer takes the second stream.
    fn routed_front(&mut self, l: usize, hy: Option<&mut Hybrid<HostRun>>) -> Result<(), GpuError> {
        let env = self.env;
        let Env { gpu, w, sh, k, .. } = env;
        let (sp, m) = (self.span(), self.m);
        let Routed {
            down_lat,
            shared: glu,
            ..
        } = routed(env.layers, l)?;
        let Prompt {
            gemm,
            dense,
            wide,
            buf,
            taps,
            ..
        } = &mut *self.p;
        let pr = Proj::open(&env, (&*gemm, dense), wide, (l, m))?;
        let Buf {
            hs,
            mix,
            y,
            xn,
            lat,
            probs,
            ids,
            weights,
            fg,
            fu,
            fa,
            shared,
            ..
        } = buf;
        pre_norm(
            &env,
            (l, Sub::Ffn),
            sp,
            (&hs[sp.cur], mix, y, xn),
            &names::ffn_norm(l),
        )?;
        tap(gpu, taps, (l, FFN_NORM), (&*xn, 0), (0, m, sh.hidden))?;
        if let Some(side) = wide.side() {
            side.fork(|stream, forms| {
                shared_expert((&env, stream), forms, (l, m, glu), xn, [fg, fu, fa, shared])
            })?;
        }
        let r = RouteIn {
            w: w.f32_tensor(WHAT, &names::ffn_gate_inp(l))?,
            bias: Some(w.f32_buf(WHAT, &names::exp_probs_b(l))?),
            scale: sh.weights_scale,
            fault: gpu.layer_sink(l)?,
        };
        k.router.route_rows(
            (gpu.stream(), gpu, &k.g32),
            xn,
            &r,
            m,
            RoutedRows {
                probs,
                logits: None,
                ids,
                weights,
            },
        )?;
        if let Some(t) = taps.as_mut() {
            tap_words(gpu, &mut t.picks[l], ids, (0, 0, m * N_USED))?;
        }
        let (Some(hy), Some(side)) = (hy, self.side.as_deref_mut()) else {
            return project(&pr, wide, l, m, xn, &mut [(down_lat, sh.latent, lat)]);
        };
        let normed = hy.boundary_mut().normed_mut();
        project(&pr, wide, l, m, xn, &mut [(down_lat, sh.latent, normed)])?;
        side.go_cols(gpu, (&*ids, &*weights), hy, (l, m), self.sel)
    }

    /// The card's work of a routed layer: the shared expert over the rows, unless the second stream
    /// has it, and the card's slots over the latent rows (the boundary's on a hosted layer), summed in
    /// slot order.
    fn routed_shadow(&mut self, l: usize, hy: Option<&Hybrid<HostRun>>) -> Result<(), GpuError> {
        let env = self.env;
        let Env { gpu, w, k, .. } = env;
        let m = self.m;
        let Routed {
            stacks,
            shared: glu,
            clamp,
            ..
        } = routed(env.layers, l)?;
        let Prompt { wide, buf, .. } = &mut *self.p;
        let Buf {
            xn,
            fg,
            fu,
            fa,
            lat,
            routed: acc,
            shared,
            ids,
            weights,
            ..
        } = buf;
        match wide {
            // On the second stream since the router.
            Arms::Cols(_, Some(side)) if side.lent => {}
            Arms::Cols(forms, _) => {
                let at = (&env, gpu.stream());
                shared_expert(at, forms, (l, m, glu), xn, [fg, fu, fa, shared])?;
            }
            Arms::Wide(_) => {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "layer {l}: the shared expert of a verify over a prompt pass's wide forms \
                         (the verify's rows are the step's launches)"
                    ),
                ));
            }
        }
        let (normed, sel, n_card) = match (hy, self.side.as_deref()) {
            (Some(hy), Some(side)) => (hy.boundary().normed(), &*self.sel, side.n_card(l)),
            _ => (&*lat, &*ids, N_EXPERT),
        };
        if n_card == 0 {
            return Ok(());
        }
        let st = LegStacks::of(w, stacks.each_ref().map(String::as_str))?;
        k.leg.enqueue(
            gpu,
            self.leg,
            &LegRun {
                layer: l,
                stacks: &st,
                normed,
                m,
                sel,
                n_card,
                rule: Act::SwigluGateClamp { limit: clamp },
            },
            Some(LegSum { w: weights, acc }),
        )
    }

    /// A routed layer from its sums on: the card's and the host's added on a hosted layer, the
    /// latent up, the shared expert, the sandwich norm and the identity mix's post.
    fn routed_back(&mut self, l: usize, hsum: Option<&DeviceBuffer<f32>>) -> Result<(), GpuError> {
        let env = self.env;
        let Env { gpu, w, sh, .. } = env;
        let (stream, elem) = (gpu.stream(), gpu.elem());
        let (sp, m, hid) = (self.span(), self.m, sh.hidden);
        let up_lat = routed(env.layers, l)?.up_lat;
        let on_card = self.side.as_ref().map_or(N_EXPERT, |s| s.n_card(l)) > 0;
        let Prompt {
            gemm,
            dense,
            wide,
            buf,
            taps,
            ..
        } = &mut *self.p;
        let pr = Proj::open(&env, (&*gemm, dense), wide, (l, m))?;
        let Buf {
            hs,
            mix,
            lat,
            routed: acc,
            lat_up,
            shared,
            f,
            out,
            ..
        } = buf;
        let sum: &DeviceBuffer<f32> = match hsum {
            None => &*acc,
            Some(hsum) if on_card => {
                elem.enqueue_add(stream, acc, hsum, m * sh.latent, lat)?;
                &*lat
            }
            Some(hsum) => hsum,
        };
        project(&pr, wide, l, m, sum, &mut [(up_lat, hid, lat_up)])?;
        if let Some(side) = wide.side() {
            side.rejoin()?;
        }
        elem.enqueue_add(stream, lat_up, shared, m * hid, f)?;
        let gain = w.f32_buf(WHAT, &names::post_ffw_norm(l))?;
        elem.enqueue_rms_norm(stream, f, gain, sh.eps, hid, m, out)?;
        tap(gpu, taps, (l, FFN_OUT), (&*out, 0), (0, m, hid))?;
        post(&env, hs, sp, (out, mix))?;
        let (_, after) = io(hs, sp.cur);
        tap(gpu, taps, (l, L_OUT), (after, 0), (0, m, HC * hid))?;
        self.cur ^= 1;
        Ok(())
    }

    /// Layer `l` with no host share, whole.
    fn whole(&mut self, l: usize) -> Result<(), GpuError> {
        self.attention_half(l)?;
        if let Ffn::Dense(_) = &self.env.layers[l].ffn {
            ffn(
                &self.env,
                self.p,
                l,
                self.span(),
                Turn::default(),
                Experts::Stacks,
            )?;
            self.cur ^= 1;
            return Ok(());
        }
        self.routed_front(l, None)?;
        self.routed_shadow(l, None)?;
        self.routed_back(l, None)
    }
}

impl<'a> LayerProgram for RowsWalk<'a> {
    type Port = StepLeg<'a, HostRun>;

    fn host_leg(&self, at: At) -> bool {
        self.hosted(at.layer)
    }

    fn front(&mut self, leg: &mut StepLeg<'a, HostRun>, at: At) -> Result<(), GpuError> {
        let l = at.layer;
        if !self.hosted(l) {
            return self.whole(l);
        }
        self.attention_half(l)?;
        self.routed_front(l, Some(leg.hybrid()))
    }

    fn shadow(&mut self, leg: &mut StepLeg<'a, HostRun>, at: At) -> Result<(), GpuError> {
        if !self.hosted(at.layer) {
            return Ok(());
        }
        self.routed_shadow(at.layer, Some(&*leg.hybrid()))
    }

    fn back(&mut self, leg: &mut StepLeg<'a, HostRun>, at: At) -> Result<(), GpuError> {
        let l = at.layer;
        if !self.hosted(l) {
            return Ok(());
        }
        let hy = leg.hybrid();
        hy.boundary().enqueue_back_of(self.env.gpu.stream(), 0, l)?;
        self.routed_back(l, Some(hy.boundary().hsum_of(0)?))?;
        hy.row_enqueued(l, 0)
    }
}

/// Enqueue the staged pass of `head`'s rows: the walk, the head's fold of every row and the head.
fn enqueue(gpu: &Gpu, w: &Weights, body: &mut Body, head: &mut Head) -> Result<(), GpuError> {
    let m = head.m();
    let Body {
        sh,
        layers,
        k,
        stores,
        rope_rows,
        placed,
        rows,
        tap,
        ..
    } = body;
    let RowsPass {
        p,
        leg,
        sel,
        stages,
        walked,
        ..
    } = rows.as_deref_mut().ok_or(NO_VERIFY)?;
    *walked = true;
    if let Arms::Cols(_, Some(side)) = &mut p.wide {
        side.forks = 0;
    }
    let env = Env {
        gpu,
        w,
        sh: *sh,
        layers,
        k,
        rope_rows,
        pos0: None,
    };
    let n_layers = layers.len();
    let cur = match placed.as_mut() {
        None => {
            let mut prog = RowsWalk {
                env,
                stores,
                p: &mut *p,
                leg,
                sel,
                stages,
                tap: tap.as_mut(),
                side: None,
                m,
                cur: 0,
            };
            for l in 0..n_layers {
                prog.whole(l)?;
            }
            prog.cur
        }
        Some(PlacedHost { shell, side, .. }) => {
            let mut port = StepLeg::new(gpu.stream(), &mut shell.hybrid);
            let mut prog = RowsWalk {
                env,
                stores,
                p: &mut *p,
                leg,
                sel,
                stages,
                tap: tap.as_mut(),
                side: Some(side),
                m,
                cur: 0,
            };
            let walk = Overlap {
                units: 1,
                cols: m,
                port: PortKind::Step,
            };
            sched::walk(walk, n_layers, &mut port, &mut prog)?;
            prog.cur
        }
    };
    let n = sh.hidden;
    let x = win(&p.buf.hs[cur], 0, m, HC * n)?;
    k.hc.enqueue_head(
        gpu.stream(),
        HeadArgs {
            x: &x,
            w: w.f32_buf(WHAT, names::OUTPUT_HC_FN)?,
            scale: w.f32_buf(WHAT, names::OUTPUT_HC_SCALE)?,
            base: w.f32_buf(WHAT, names::OUTPUT_HC_BASE)?,
            eps_norm: sh.eps,
            eps_hc: sh.hc_eps,
            n,
            m,
            y: head.input_mut(),
            fault: gpu.unlabelled_sink(),
        },
    )?;
    if let Some(t) = tap.as_mut() {
        t.keep_hidden(gpu, head.input(), m)?;
    }
    head.enqueue(gpu, w)
}

/// The refusal of a verify on a load made without one.
const NO_VERIFY: GpuError = GpuError::State {
    what: WHAT,
    missing: "the verify's buffers (a load opened with its verify)",
};

impl Rows for Body {
    const MAX_ROWS: usize = self::MAX_ROWS;
    /// Unread: the pass's chain is its rows' ([`Rows::chain_of`]).
    const CHAIN: Chain = Chain::Step;
    const HEADS: RowHeads = RowHeads::One;

    /// One go a hosted layer, its image the pass's rows as columns.
    fn chain_of(m: usize) -> Chain {
        Chain::Cols(m)
    }

    /// The rows' host inputs, one upload each, after a waiting cut and a verify that waits for its
    /// commit (all of its rows kept: the model stands past them) and with the cache rooms fitted
    /// through the last row. Refused by name: a load without its verify, a position the stores do
    /// not stand at.
    fn plan_rows(&mut self, stream: &CudaStream, tokens: &[u32], pos: u32) -> Result<(), GpuError> {
        if self.rows.is_none() {
            return Err(NO_VERIFY);
        }
        let m = tokens.len();
        if pos != self.held || m == 0 || m > self::MAX_ROWS || pos as usize + m > self.sh.ctx {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{m} rows from position {pos}: the stores stand at {} of {} positions and a \
                     pass holds {} rows",
                    self.held,
                    self.sh.ctx,
                    self::MAX_ROWS
                ),
            ));
        }
        self.apply_cut(stream)?;
        self.fit(pos as usize, m)?;
        let Body {
            sh,
            host,
            rows,
            tap,
            held,
            ..
        } = self;
        let rows = rows.as_deref_mut().ok_or(NO_VERIFY)?;
        if let Some((_, hist)) = host.hash.as_ref() {
            match rows.before.as_mut() {
                Some(b) => b.clone_from(hist),
                None => rows.before = Some(hist.clone()),
            }
        }
        stage(host, &mut rows.p, stream, sh, (tokens, pos), None)?;
        let mut toks = [0; self::MAX_ROWS];
        toks[..m].copy_from_slice(tokens);
        rows.pending = Some(Pending { pos0: pos, m, toks });
        // `m` is at most MAX_ROWS.
        *held = pos + m as u32;
        if let Some(t) = tap.as_mut() {
            t.stand(pos, m);
        }
        Ok(())
    }

    fn enqueue_rows(&mut self, gpu: &Gpu, w: &Weights, heads: &mut [Head]) -> Result<(), GpuError> {
        let [head] = heads else {
            return Err(GpuError::shape(
                WHAT,
                format!("a pass into {} heads: one of its rows", heads.len()),
            ));
        };
        if self.taps.is_some() {
            return Err(GpuError::shape(
                WHAT,
                "the step's taps are armed: a verify taps through its own (RowsPass::arm_taps)",
            ));
        }
        enqueue(gpu, w, self, head)
    }
}

impl Body {
    /// The load's verify, for a gate that arms its taps or leaves a store out of the take-back.
    pub fn verify_mut(&mut self) -> Option<&mut RowsPass> {
        self.rows.as_deref_mut()
    }

    /// Set the verify's second stream, before its first pass: a gate runs it on a card whose step has
    /// none, a bench times the pass without it. Refused by name once a pass ran, whose graph
    /// addresses the forms this would drop, and on a load made without a verify. Load-time only.
    pub fn set_verify_stream(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        how: SecondStream,
    ) -> Result<(), GpuError> {
        let Body { layers, rows, .. } = self;
        let rows = rows.as_deref_mut().ok_or(NO_VERIFY)?;
        if rows.walked {
            return Err(GpuError::shape(
                WHAT,
                "a second stream set after a pass: the graphs address the first one's forms",
            ));
        }
        if let Arms::Cols(_, side) = &mut rows.p.wide {
            *side = match how {
                SecondStream::Off => None,
                SecondStream::On => Some(Box::new(ColSide::new(gpu, w, layers, false)?)),
                SecondStream::Late => Some(Box::new(ColSide::new(gpu, w, layers, true)?)),
            };
        }
        Ok(())
    }

    /// The load's verify, for an instrument that reads its taps.
    #[must_use]
    pub fn verify(&self) -> Option<&RowsPass> {
        self.rows.as_deref()
    }

    /// The device bytes the verify holds; 0 on a load made without it.
    #[must_use]
    pub fn verify_device_bytes(&self) -> usize {
        self.rows.as_deref().map_or(0, RowsPass::bytes)
    }

    /// The first position and the rows of the verify that waits for its commit.
    pub(crate) fn verify_waits(&self) -> Option<(u32, usize)> {
        self.rows
            .as_deref()
            .and_then(|r| r.pending)
            .map(|v| (v.pos0, v.m))
    }

    /// The verify that waits is of a sequence that is gone (a reset, a cut below it).
    pub(crate) fn drop_verify(&mut self) {
        if let Some(r) = self.rows.as_deref_mut() {
            r.pending = None;
        }
    }

    /// Commit the first `kept` rows of the verify that waits and take the others back (module doc);
    /// nothing when none waits. The stores then hold what `kept` steps from the pass's position
    /// leave. A commit that fails part-way leaves the stores at no position: a reset or a cut to a
    /// checkpoint follows.
    pub(crate) fn settle_verify(
        &mut self,
        stream: &CudaStream,
        kept: usize,
    ) -> Result<(), GpuError> {
        let Body {
            k,
            stores,
            host,
            rows,
            held,
            tap,
            ..
        } = self;
        let Some(rows) = rows.as_deref_mut() else {
            return Ok(());
        };
        let Some(v) = rows.pending else {
            return Ok(());
        };
        if kept > v.m {
            return Err(GpuError::shape(
                WHAT,
                format!("{kept} rows kept of a verify of {}", v.m),
            ));
        }
        rows.pending = None;
        *held = u32::MAX;
        let to_ring = match rows.leave_out {
            Some(LeaveOut::Ring) => v.m,
            _ => kept,
        };
        if to_ring > 0 {
            let base = winu(&rows.p.buf.bases, 0, 1)?;
            for (store, stage) in stores.iter_mut().zip(&rows.stages) {
                if let (Store::Swa { ring }, Some(stage)) = (store, stage) {
                    k.flash.enqueue_kv_ring_commit(
                        stream,
                        RingCommitArgs {
                            stage,
                            base: &base,
                            tokens: to_ring,
                            ring,
                        },
                    )?;
                }
            }
        }
        // `kept` is at most `m`, which is at most MAX_ROWS.
        let pos = v.pos0 + kept as u32;
        if kept < v.m && rows.leave_out == Some(LeaveOut::Pool) {
            clear_open_pool(stream, stores, pos)?;
        }
        if kept < v.m
            && rows.leave_out != Some(LeaveOut::History)
            && let Some((hash, hist)) = host.hash.as_mut()
        {
            let before = rows.before.as_ref().ok_or(GpuError::State {
                what: WHAT,
                missing: "the engram history from before the pass",
            })?;
            hist.clone_from(before);
            if kept > 0 {
                let toks: Vec<Option<u32>> = v.toks[..kept].iter().map(|&t| Some(t)).collect();
                let ids = rows.p.buf.e_rows.len() * kept * rows.p.cols;
                let h = &mut rows.p.host;
                hash.mapped_rows_into(
                    hist,
                    u64::from(v.pos0),
                    &toks,
                    &mut h.ids[..ids],
                    &mut h.live[..kept],
                )
                .map_err(|e| GpuError::plan(WHAT, e))?;
            }
        }
        *held = pos;
        if let Some(t) = tap.as_mut() {
            t.keep(kept);
        }
        Ok(())
    }
}

/// [`LeaveOut::Pool`]: the index rows of the pool open at `pos` cleared in every sparse layer.
fn clear_open_pool(stream: &CudaStream, stores: &mut [Store], pos: u32) -> Result<(), GpuError> {
    let zeros = [0u16; INDEX_ROW];
    let pos = pos as usize;
    for store in stores {
        if let Store::Dsa(d) = store {
            for p in pos - pos % POOL..pos {
                let at = (p % INDEX_RING) * INDEX_ROW * size_of::<u16>();
                WindowMut::<u16>::of_mut(d.index.buf_mut(), at, INDEX_ROW)?
                    .copy_from_host(stream, &zeros)?;
            }
        }
    }
    Ok(())
}

// A pass's appends never reach an index row its own pools read.
const _: () = assert!(INDEX_RING >= MAX_ROWS + POOL - 1);
