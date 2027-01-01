//! The Inkling 2 verify: the step widened to `m` rows ([`Rows`]), 2 to [`VERIFY_ROWS`] a call.
//! A verify walks the prompt pass's rows ([`super`]) from the held position with the step's
//! kernel at every node: the mixes as the step's launch pair over the rows ([`MixAt::mix_step`], a
//! query a job), the controllers as the step's launch pair at the rows (a block one row's), the
//! input norms and projections as the step's `norm_proj` launch over the rows (its rows entry) or,
//! for a layer the step projects a site at a time, the norms and each site's own gemv over the rows
//! by its resident type ([`ByName`]: its weights read once, an input's sites over one quantization of
//! it), the convs on the visit's conv ring (a row reads the rows before it, this call's too), the
//! epilogue's append of every row's keys before the step's rel-bias flash reads each row's live
//! keys, the router's rows, the routed rows on the step's card leg (a run's slots naming one
//! expert read it once) and the head once over every row ([`RowHeads::One`]). Each row is the
//! step's bits at its position, so a verify of `m` rows is `m` steps in turn, and it leaves every
//! store, the held position and the written end where they leave them; a rollback after it is the
//! step's.
//!
//! A verify takes no forced picks, no armed stage taps ([`Body::arm_taps`]) and no importance
//! collector: each is refused by name. A block draft's taps it lays ([`super::pass`]).
//!
//! A wide verify ([`WideRows`], 9 to [`place::WIDE_VERIFY_ROWS`] rows, a load whose conv rings were
//! built for the window, `BLOOMERY_RECALL_WIDE`) is the other way round: the prompt pass's kernels
//! at every node, so each row is the row the same ids keep through [`GpuModel::prompt_pass_scored`]
//! and the stores are the pass's, and the pass's head runs over the rows in groups of the head's
//! eight ([`RowWalk::finish_wide`]), every row's argmax read back. It takes no forced picks, no
//! armed taps and no block draft's taps, and a placed load has none: each is refused by name.

use super::super::route::N_USED;
use super::super::{Body, DOWN_ROLE, Dims, GATE_UP_ROLE, HEAD, Layer, MIX_EPS, head_logits};
use super::{Bufs, MixAt, RowWalk, Tail, copy_span};
use crate::arch::hybrid::Site;
use crate::attn_res::AttnResNormedArgs;
use crate::attn_res_step::MixStepScratch;
use crate::card_leg::{LegBufs, LegRun, LegShape, LegStacks, LegSum};
use crate::flash_gqa::window_segments;
use crate::head::Head;
use crate::hybrid::Chain;
use crate::model::{GpuModel, MAX_PASS_ROWS, RowHeads, Rows, WideRows};
use crate::site::{ByName, Form};
use crate::tensor::Window;
use crate::weights::Weights;
use crate::{Gpu, GpuError, launch_u32};
use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::inkling2::{names, place};
use model::placement::accepts::{self, Program};
use model::placement::kernels::DownForms;

const WHAT: &str = "inkling2 verify";
const WIDE: &str = "inkling2 wide verify";

/// The most rows a verify walks: a draft block, its anchor and the drafted ids.
pub(in crate::arch::inkling2) const VERIFY_ROWS: usize = MAX_PASS_ROWS;
// `GpuModel::capture_verify` names each row count.
const _: () = assert!(VERIFY_ROWS == 8);

/// A verify's own buffers beside the prompt pass's, whose rows it walks: the step's flash
/// partials and card leg at [`VERIFY_ROWS`] rows, the quantized forms its projections read of them,
/// and its mixes' statistics and tickets at as many (at the small pass's rows when those are more:
/// the pass's mixes run the step's pair on them too).
pub(in crate::arch::inkling2) struct VerifyBufs {
    pub(super) part_v: DeviceBuffer<f32>,
    pub(super) part_ms: DeviceBuffer<f32>,
    pub(super) mix: MixStepScratch,
    /// The output projections of every layer, and the others of a layer `norm_proj` does not run.
    pub(super) by: ByName,
    leg: LegBufs,
}

impl VerifyBufs {
    /// The buffers of a load of dims `d`, its card leg's holding the slots' columns in each form
    /// of `downs` (the forms the load's down stacks read, `super::super::leg_down_forms`), its
    /// projections' the forms of those of `sites` that read q8_1 rows. Load-time only.
    pub(in crate::arch::inkling2) fn new<'s>(
        gpu: &Gpu,
        w: &Weights,
        (d, downs): (&Dims, DownForms),
        sites: impl Iterator<Item = &'s Site>,
    ) -> Result<VerifyBufs, GpuError> {
        let stream = gpu.stream();
        let segs = window_segments(d.window).max(window_segments(0));
        let z = |len: usize| -> Result<DeviceBuffer<f32>, GpuError> {
            Ok(DeviceBuffer::zeroed(stream, len)?)
        };
        let shape = LegShape {
            cap: VERIFY_ROWS,
            slots_per_col: N_USED,
            n: d.n,
            ff: d.ff,
        };
        Ok(VerifyBufs {
            part_v: z(VERIFY_ROWS * d.n_head * segs * HEAD)?,
            part_ms: z(VERIFY_ROWS * d.n_head * segs * 2)?,
            mix: MixStepScratch::rows(stream, (d.n, VERIFY_ROWS.max(super::SMALL_ROWS)))?,
            by: ByName::for_sites(
                gpu,
                w,
                sites.filter(|s| s.reads() == Form::Q8x128).map(Site::name),
                VERIFY_ROWS,
            )?,
            leg: LegBufs::for_downs(stream, shape, downs)?,
        })
    }

    /// Device bytes the buffers take.
    pub(in crate::arch::inkling2) fn bytes(&self) -> usize {
        self.part_v.num_bytes()
            + self.part_ms.num_bytes()
            + self.mix.bytes()
            + self.by.bytes()
            + self.leg.bytes()
    }
}

impl Body {
    /// A verify of `m` rows on this load now, or why not by name: a count outside 2 to the rows
    /// a verify and the pass hold, forced picks, armed taps, an importance collector.
    fn verify_refusal(&self, m: usize) -> Result<(), GpuError> {
        let pass = self.pass.as_ref().ok_or(GpuError::state(
            WHAT,
            "a whole-card load (a placed load has no verify: its prompt and drafts are steps)",
        ))?;
        let most = VERIFY_ROWS.min(pass.rows);
        if !(2..=most).contains(&m) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a verify of {m} rows: 2 to {most} (a draft block's {VERIFY_ROWS}, the \
                     pass's {} at this context)",
                    pass.rows
                ),
            ));
        }
        if self.forced.is_some() || pass.forced.is_some() {
            return Err(GpuError::state(
                WHAT,
                "a verify under forced picks: unforce them first",
            ));
        }
        if self.taps.is_some() {
            return Err(GpuError::state(
                WHAT,
                "a verify with the taps armed: disarm them first",
            ));
        }
        if crate::imatrix::collector().is_some() {
            return Err(GpuError::state(
                WHAT,
                "a verify under an importance collector, which reads the step's sites",
            ));
        }
        Ok(())
    }
}

impl Rows for Body {
    const MAX_ROWS: usize = VERIFY_ROWS;
    /// The wide window ([`WideRows`]) is a window the runtime names.
    const WINDOW_ROWS: usize = <Body as WideRows>::WIDE_ROWS;

    /// [`GpuModel::step_wide`].
    fn verify_wide(model: &mut GpuModel<Body>, tokens: &[u32]) -> Result<Vec<u32>, GpuError> {
        model.step_wide(tokens)
    }
    /// No host tier serves an Inkling 2 replay; the verify is the step's one-token layout at `m`
    /// rows.
    const CHAIN: Chain = Chain::Step;
    /// The head's rows are independent: one read of `output` for the verify.
    const HEADS: RowHeads = RowHeads::One;

    /// The verify's ids, ring slots, first position and global factors staged as a prompt
    /// pass's, a draft's taps told the rows the walk lays, and the held position and the written
    /// end moved as `tokens.len()` steps move them. Refused by name off the held position and as
    /// [`Body::verify_refusal`] says.
    fn plan_rows(&mut self, stream: &CudaStream, tokens: &[u32], pos: u32) -> Result<(), GpuError> {
        self.verify_refusal(tokens.len())?;
        if pos != self.held {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a verify at position {pos}; the stores stand at {}",
                    self.held
                ),
            ));
        }
        self.apply_cut(stream)?;
        self.fit(pos as usize, tokens.len())?;
        self.fence(pos + launch_u32(WHAT, "rows", tokens.len())?)?;
        if let Some(t) = self.draft.as_mut() {
            t.plan(tokens.len());
        }
        let pass = self
            .pass
            .as_mut()
            .ok_or(GpuError::state(WHAT, "a whole-card load"))?;
        let (rows, ring) = (pass.rows, self.ring);
        let (floor, alpha) = (self.hp.log_floor, self.hp.log_alpha);
        pass.b
            .stage(stream, (tokens, pos, rows), (ring, floor, alpha))?;
        self.held = pos + launch_u32(WHAT, "rows", tokens.len())?;
        self.wrote_to(self.held);
        Ok(())
    }

    /// The walk of the staged rows into `heads[0]`, the head of the verify's rows.
    fn enqueue_rows(&mut self, gpu: &Gpu, w: &Weights, heads: &mut [Head]) -> Result<(), GpuError> {
        let head = heads
            .first_mut()
            .ok_or(GpuError::state(WHAT, "the verify's head of its rows"))?;
        let m = head.m();
        self.verify_refusal(m)?;
        self.walk_rows(gpu, w, head, (m, Tail::Verify))
    }
}

impl Body {
    /// A wide verify of `m` rows on this load now, or why not by name: a count the captured verify
    /// takes, a window the conv rings were not built for (the lever off builds them for the
    /// captured verify's rows, and a rollback of the rows past those would find inputs the window
    /// overwrote) or the pass's rows at this context, forced picks, armed taps, a block draft's
    /// taps, an importance collector, a placed load.
    fn wide_refusal(&self, m: usize) -> Result<(), GpuError> {
        if self.placed.is_some() {
            return Err(GpuError::state(
                WIDE,
                "a whole-card load (a placed load has no verify: its prompt and drafts are steps)",
            ));
        }
        let pass = self
            .pass
            .as_ref()
            .ok_or(GpuError::state(WIDE, "a load with the pass's buffers"))?;
        if m <= MAX_PASS_ROWS {
            return Err(GpuError::shape(
                WIDE,
                format!(
                    "a wide verify of {m} rows: more than the captured verify's \
                     {MAX_PASS_ROWS} (`step_rows` takes up to those)"
                ),
            ));
        }
        let ring = self.d.ring.pass();
        if m > ring {
            return Err(GpuError::shape(
                WIDE,
                format!(
                    "a wide verify of {m} rows: this load's conv rings take back {ring} \
                     positions below the written end, so a rollback inside the window would \
                     find inputs it overwrote (BLOOMERY_RECALL_WIDE=24 or 32 builds them for the \
                     window; `off` builds them for the captured verify's {MAX_PASS_ROWS})"
                ),
            ));
        }
        let most = pass.rows.min(place::WIDE_VERIFY_ROWS);
        if m > most {
            return Err(GpuError::shape(
                WIDE,
                format!(
                    "a wide verify of {m} rows: at most {most} (the widest window \
                     {}, the pass's {} rows at this context)",
                    place::WIDE_VERIFY_ROWS,
                    pass.rows
                ),
            ));
        }
        if self.forced.is_some() || pass.forced.is_some() {
            return Err(GpuError::state(
                WIDE,
                "a wide verify under forced picks: unforce them first",
            ));
        }
        if self.taps.is_some() {
            return Err(GpuError::state(
                WIDE,
                "a wide verify with the taps armed: disarm them first",
            ));
        }
        if self.draft.is_some() {
            return Err(GpuError::state(
                WIDE,
                "a wide verify with a block draft's taps set: the walk lays no taps for a window \
                 past the draft's block",
            ));
        }
        if crate::imatrix::collector().is_some() {
            return Err(GpuError::state(
                WIDE,
                "a wide verify under an importance collector, which would take the rejected rows",
            ));
        }
        Ok(())
    }
}

impl WideRows for Body {
    const WIDE_ROWS: usize = place::WIDE_VERIFY_ROWS;

    /// The window's ids, ring slots, first position and global factors staged as a prompt pass's,
    /// the pass walked over its rows ([`Tail::Wide`]), and the held position and the written end
    /// moved as the pass moves them (the held position nowhere while the walk runs: a call that
    /// fails part-way leaves the stores to a reset). Refused by name before any launch as
    /// [`Body::wide_refusal`] says, and off the held position.
    fn walk_wide(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        head: &mut Head,
        tokens: &[u32],
        pos: u32,
    ) -> Result<Vec<u32>, GpuError> {
        let m = tokens.len();
        self.wide_refusal(m)?;
        if pos != self.held {
            return Err(GpuError::shape(
                WIDE,
                format!(
                    "a wide verify at position {pos}; the stores stand at {} (reset after a call \
                     that failed part-way)",
                    self.held
                ),
            ));
        }
        let end = pos
            .checked_add(launch_u32(WIDE, "rows", m)?)
            .ok_or_else(|| GpuError::shape(WIDE, "the window's positions pass u32"))?;
        self.apply_cut(gpu.stream())?;
        self.fit(pos as usize, m)?;
        self.fence(end)?;
        let pass = self
            .pass
            .as_mut()
            .ok_or(GpuError::state(WIDE, "a load with the pass's buffers"))?;
        let (rows, ring) = (pass.rows, self.ring);
        let (floor, alpha) = (self.hp.log_floor, self.hp.log_alpha);
        pass.b
            .stage(gpu.stream(), (tokens, pos, rows), (ring, floor, alpha))?;
        self.held = u32::MAX;
        let mut ids = Vec::with_capacity(m);
        self.walk_rows(gpu, w, head, (m, Tail::Wide(&mut ids)))?;
        if ids.len() != m {
            return Err(GpuError::shape(
                WIDE,
                format!("{} argmax ids for a window of {m} rows", ids.len()),
            ));
        }
        self.held = end;
        self.wrote_to(end);
        Ok(ids)
    }
}

impl GpuModel<Body> {
    /// Capture the verify of every row count, 2 to [`VERIFY_ROWS`], each into its own graph
    /// beside the step's, and return their node counts in that order: a load that serves a
    /// draft captures them once, after the step's.
    pub fn capture_verify(&mut self) -> Result<[usize; VERIFY_ROWS - 1], GpuError> {
        Ok([
            self.capture_rows::<2>()?,
            self.capture_rows::<3>()?,
            self.capture_rows::<4>()?,
            self.capture_rows::<5>()?,
            self.capture_rows::<6>()?,
            self.capture_rows::<7>()?,
            self.capture_rows::<8>()?,
        ])
    }
}

/// One mix of the step's pair over the verify's rows: the banked blocks and the stream, the query
/// row (`j` of its table) and the rows it writes. A job is one query, so each query's rows land
/// in their own buffer, as the controllers and the norms read them.
pub(super) struct StepMix<'a> {
    banks: (&'a DeviceBuffer<f32>, usize),
    cur: &'a DeviceBuffer<f32>,
    query: (&'a DeviceBuffer<f32>, usize),
    y: &'a mut DeviceBuffer<f32>,
}

impl<'a> StepMix<'a> {
    /// The mix over `banks` and the stream by query row `j` of the query table, into `y`'s rows.
    pub(super) fn new(
        banks: (&'a DeviceBuffer<f32>, usize),
        cur: &'a DeviceBuffer<f32>,
        query: (&'a DeviceBuffer<f32>, usize),
        y: &'a mut DeviceBuffer<f32>,
    ) -> StepMix<'a> {
        StepMix {
            banks,
            cur,
            query,
            y,
        }
    }
}

/// Query row `j` of a query table: its `n` values.
fn query_row(buf: &DeviceBuffer<f32>, (j, n): (usize, usize)) -> Result<Window<'_, f32>, GpuError> {
    Window::<f32>::of(buf, j * n * 4, n)
}

/// `m`'s mix at the one query row `query`: the visit's pitch, row count, scale and epsilon and
/// its fault sink.
fn step_args<'a>(
    m: &StepMix<'a>,
    query: &'a DeviceBuffer<f32>,
    at: &MixAt<'_>,
) -> AttnResNormedArgs<'a> {
    AttnResNormedArgs {
        banks: m.banks.0,
        n_banks: m.banks.1,
        stride: at.pitch,
        cur: m.cur,
        queries: query,
        nq: 1,
        scale: at.scale,
        eps: MIX_EPS,
        n: at.n,
        m: at.m,
        fault: at.fault,
    }
}

impl MixAt<'_> {
    /// The step's launch pair over the rows ([`crate::attn_res_step`]): the mix `a` and, beside
    /// it, the independent mix `b` into their outputs, each row of an output the step mix's bits
    /// at that row ([`MixAt::mix`] writes the same row, a query a launch). The banks are the
    /// pass's pitch apart, the statistics and tickets `scratch`'s, a row each.
    pub(super) fn mix_step(
        &self,
        (scratch, a, b): (&mut MixStepScratch, StepMix<'_>, Option<StepMix<'_>>),
    ) -> Result<(), GpuError> {
        let qa = query_row(a.query.0, (a.query.1, self.n))?;
        let a_args = step_args(&a, &qa, self);
        let StepMix { y: y_a, .. } = a;
        let Some(b) = b else {
            return self
                .step
                .enqueue_rows(self.stream, (a_args, y_a), None, scratch);
        };
        let qb = query_row(b.query.0, (b.query.1, self.n))?;
        let b_args = step_args(&b, &qb, self);
        let StepMix { y: y_b, .. } = b;
        self.step
            .enqueue_rows(self.stream, (a_args, y_a), Some((b_args, y_b)), scratch)
    }
}

impl RowWalk<'_> {
    /// The verify's routed rows on the step's card leg: every row's slots at the router's picks
    /// (a run's slots naming one expert read it once), each row's weighted sum into `moe`.
    pub(super) fn shadow_rows(&mut self, slot: usize, layer: &Layer) -> Result<(), GpuError> {
        let (gpu, w, k, m, rule) = (self.gpu, self.w, self.k, self.m, self.act);
        let arms = accepts::leg_arms(Program::Inkling2Body)
            .ok_or_else(|| GpuError::state(WHAT, "the inkling2 program's card leg"))?;
        let names = layer
            .stacks
            .as_ref()
            .ok_or(GpuError::state(WHAT, "the card's routed stacks"))?
            .each_ref()
            .map(String::as_str);
        let stacks = LegStacks::of_arms(w, names, arms, (GATE_UP_ROLE, DOWN_ROLE))?;
        let v = self
            .verify
            .as_deref_mut()
            .ok_or(GpuError::state(WHAT, "a verify's buffers"))?;
        let Bufs {
            fxn,
            picks,
            weights,
            moe,
            ..
        } = &mut *self.b;
        let run = LegRun {
            layer: slot,
            stacks: &stacks,
            normed: fxn,
            m,
            sel: picks,
            n_card: self.d.n_expert,
            rule,
        };
        k.leg.enqueue(
            gpu,
            &mut v.leg,
            &run,
            Some(LegSum {
                w: weights,
                acc: moe,
            }),
        )
    }

    /// The head's mix of the banked blocks and the stream over every row into the head's rows
    /// (the step's pair), then the head over them ([`head_logits`]).
    pub(super) fn finish_rows(
        &mut self,
        (n_visits, pad): (usize, &DeviceBuffer<f32>),
        head: &mut Head,
        logits: (f32, usize, usize),
    ) -> Result<(), GpuError> {
        let (gpu, w) = (self.gpu, self.w);
        let mx = self.mixes(gpu.layer_sink(n_visits)?);
        let b = &*self.b;
        let v = self
            .verify
            .as_deref_mut()
            .ok_or(GpuError::state(WHAT, "a verify's buffers"))?;
        mx.mix_step((
            &mut v.mix,
            StepMix::new(
                (&b.banks, self.pushed),
                &b.x,
                (w.f32_buf(WHAT, names::OUTPUT_RES_QUERY)?, 0),
                head.input_mut(),
            ),
            None,
        ))?;
        head_logits((gpu, w), head, pad, logits, self.m)
    }

    /// The head's mix of the banked blocks and the stream over the rows as the prompt pass mixes
    /// them ([`RowWalk::finish`]), then the head over every row in groups of the head's rows: a
    /// group's rows of the mix copied into the head, its argmax read back before the next group
    /// reuses the head's buffers, the ids pushed in row order. The last group is the head's rows
    /// ending at the last row, so every row the head reads is a row of the pass; the rows it shares
    /// with the group before are those group's ids again (a head's rows are independent) and are
    /// not pushed twice.
    pub(super) fn finish_wide(
        &mut self,
        (n_visits, pad): (usize, &DeviceBuffer<f32>),
        head: &mut Head,
        logits: (f32, usize, usize),
        ids: &mut Vec<u32>,
    ) -> Result<(), GpuError> {
        let (gpu, w) = (self.gpu, self.w);
        let (n, m, group) = (self.d.n, self.m, head.m());
        if m <= group || !ids.is_empty() {
            return Err(GpuError::shape(
                WIDE,
                format!(
                    "a head of {group} rows over {m} rows with {} ids taken: a wide head reads \
                     more rows than one group, from the first",
                    ids.len()
                ),
            ));
        }
        let mx = self.mixes(gpu.layer_sink(n_visits)?);
        let b = &mut *self.b;
        mx.mix(
            (&b.banks, self.pushed),
            &b.x,
            (w.f32_buf(WIDE, names::OUTPUT_RES_QUERY)?, 0),
            &mut b.fmix,
        )?;
        let mut done = 0;
        while done < m {
            let from = done.min(m - group);
            copy_span(
                gpu.stream(),
                (&b.fmix, from * n),
                (head.input_mut(), 0),
                group * n,
            )?;
            head_logits((gpu, w), head, pad, logits, group)?;
            let read = head.tokens(gpu)?;
            let fresh = read
                .get(done - from..)
                .filter(|_| read.len() == group)
                .ok_or_else(|| {
                    GpuError::shape(
                        WIDE,
                        format!("{} argmax ids from a head of {group} rows", read.len()),
                    )
                })?;
            ids.extend_from_slice(fresh);
            done = from + group;
        }
        Ok(())
    }
}
