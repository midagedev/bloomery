//! The verify: `m` consecutive positions, 2 to [`MAX_ROWS`], as one captured pass whose every row is the
//! step's bits at its position ([`Rows`]), and the take-back of the rows a caller refuses.
//!
//! The rows walk as [`UNITS`] units one layer apart, the earlier positions first ([`split`]): the host
//! serves a unit's layer while the card runs the other's, and a unit's rows are the columns of one launch
//! and of one host image, so a trunk weight and an expert two of its rows pick are read once
//! ([`Chain::Units`]). A row reads what the rows before it left at the same layer: they are of its unit, in
//! position order, or of the unit before, whose front at the layer ran first.
//!
//! What a pass leaves and how a refused row is taken back:
//!
//! - a **delta layer's state** stays at the last position known to stand. Each row is a record beside it
//!   ([`kda_records`](bloomery_gpu::linear::kda_records)), [`KdaRecords::bytes_at`] a layer; the next pass's
//!   first unit folds those that stood into the state and writes it back ([`Pass::pending`] counts them), and
//!   a call of another kind folds them first ([`Body::settle`]). A take-back lowers the count;
//! - its **conv ring** and a latent layer's **raw index rows** ring by position over more rows than a pass
//!   and the taps or the pool behind it, so a refused row overwrote none a later one reads;
//! - a latent layer's **cached rows** and **pooled keys** sit at their positions, each written again before a
//!   launch reads it.
//!
//! So [`Rollback`](bloomery_gpu::model::Rollback) takes the pass's rows back by position with no launch.
//!
//! The pass's buffers exist only on a load whose plan reserves them: a drafted one's
//! (`PlanInputs::verify_reserve`, [`verify_bytes`]), and without the records one of several sequences', whose
//! rows run together over the same units ([`crate::slots`]). The step and the prompt pass run the same launches
//! with and without them.

use std::ops::Range;

use bloomery_gpu::arch::hybrid::{Acts, Site};
use bloomery_gpu::arch::rows_kit::RowKernels;
use bloomery_gpu::head::Head;
use bloomery_gpu::hybrid::Chain;
use bloomery_gpu::linear::kda_records::{KdaRecords, RecordKernels};
use bloomery_gpu::linear::kda_sites;
use bloomery_gpu::model::{RowHeads, Rows};
use bloomery_gpu::qsa::pools_for;
use bloomery_gpu::rope_table::{Direction, RopeTable};
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::site::Form;
use bloomery_gpu::tier_rooms::TierRooms;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, PinnedStage, Window};
use bloomery_gpu_deepseek41::shared_routed::cols::ColShape;
use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::ling33::batch;
use model::arch::ling33::hparams::{Hparams, Kind};
use model::arch::ling33::place::PlanInputs;
use model::arch::place_hybrid::routed_batch;
use model::embed::EmbedTable;
use model::placement::kernels::ffn::card_batch_bytes;
use runtime::prompt::call_end;

use super::walk::Of;
use crate::body::Body;
use crate::index;
use crate::mix::{Dims, RunRows, Scratch, Store};
use crate::tensors::{self, Mixer};

/// What this file's refusals name.
pub(super) const WHAT: &str = "ling33 verify";

/// The units a pass walks, one layer apart.
pub const UNITS: usize = 2;
/// The most rows of a unit.
pub const UNIT_ROWS: usize = 2;
/// The most rows of a pass.
pub const MAX_ROWS: usize = UNITS * UNIT_ROWS;

const _: () = assert!(UNITS == 2 && MAX_ROWS <= bloomery_gpu::model::MAX_PASS_ROWS);
// The rows a pass may take back and the next pass's own.
const _: () = assert!(2 * MAX_ROWS <= bloomery_gpu::linear::kda_records::RECORD_ROWS);
const _: () = assert!(UNIT_ROWS <= batch::ATTN_ROWS && UNIT_ROWS <= batch::IDX_ROWS);

const WORD: usize = size_of::<u32>();

/// The rows of each unit in a pass of `m`: the later unit takes the odd one, so the first, whose rows are the
/// likeliest to stand, is never the wider.
#[must_use]
pub const fn split(m: usize) -> [usize; UNITS] {
    [m / 2, m - m / 2]
}

/// [`split`] of a pass of `m` rows; refused by name outside 2 to [`MAX_ROWS`].
pub(super) fn widths(m: usize) -> Result<[usize; UNITS], GpuError> {
    if (2..=MAX_ROWS).contains(&m) {
        return Ok(split(m));
    }
    Err(GpuError::shape(
        WHAT,
        format!("{m} rows; a pass runs 2 to {MAX_ROWS}"),
    ))
}

/// A unit's own rows and words: what outlives its layer's front while the other unit runs its own.
pub(super) struct UnitBufs {
    /// The running rows.
    pub x: DeviceBuffer<f32>,
    /// The rows' rope rows.
    pub cs: DeviceBuffer<f32>,
    words: DeviceBuffer<u32>,
    stage_x: PinnedStage<f32>,
    stage_cs: PinnedStage<f32>,
    stage_words: PinnedStage<u32>,
}

/// The words of a unit, one buffer: the rows' positions, their live key counts, their lists' cells, and the
/// position the delta layers' states stand at when the unit runs.
struct Word;

impl Word {
    const POS: usize = 0;
    const KEYS: usize = UNIT_ROWS;
    const LISTED: usize = 2 * UNIT_ROWS;
    const FROM: usize = 3 * UNIT_ROWS;
    const ALL: usize = 3 * UNIT_ROWS + 1;
}

/// The windows of a unit's words over some of its rows.
pub(super) struct Words<'a> {
    pub pos: Window<'a, u32>,
    pub n_keys: Window<'a, u32>,
    pub listed: Window<'a, u32>,
    pub from: Window<'a, u32>,
}

impl Words<'_> {
    /// The mixer's run of these `m` rows, `x` their inputs and `cs` their rope rows, each score pass over
    /// `keys` positions.
    pub(super) fn run<'r>(
        &'r self,
        x: &'r DeviceBuffer<f32>,
        cs: &'r DeviceBuffer<f32>,
        (keys, m): (usize, usize),
    ) -> RunRows<'r> {
        RunRows {
            x,
            at: index::At {
                pos: &self.pos,
                n_keys: &self.n_keys,
                keys,
                m,
            },
            counts: &self.listed,
            cs,
        }
    }
}

impl UnitBufs {
    fn new(gpu: &Gpu, (hidden, rope): (usize, usize)) -> Result<UnitBufs, GpuError> {
        let (stream, ctx) = (gpu.stream(), gpu.context());
        Ok(UnitBufs {
            x: DeviceBuffer::zeroed(stream, UNIT_ROWS * hidden)?,
            cs: DeviceBuffer::zeroed(stream, UNIT_ROWS * rope)?,
            words: DeviceBuffer::zeroed(stream, Word::ALL)?,
            stage_x: PinnedStage::new(ctx, UNIT_ROWS * hidden)?,
            stage_cs: PinnedStage::new(ctx, UNIT_ROWS * rope)?,
            stage_words: PinnedStage::new(ctx, Word::ALL)?,
        })
    }

    const fn bytes_at((hidden, rope): (usize, usize)) -> usize {
        WORD * (UNIT_ROWS * (hidden + rope) + Word::ALL)
    }

    pub(super) fn words(&self, rows: Range<usize>) -> Result<Words<'_>, GpuError> {
        let of = |at: usize, n: usize| Window::of(&self.words, at * WORD, n);
        let (at, m) = (rows.start, rows.len());
        Ok(Words {
            pos: of(Word::POS + at, m)?,
            n_keys: of(Word::KEYS + at, m)?,
            listed: of(Word::LISTED + at, m)?,
            from: of(Word::FROM, 1)?,
        })
    }
}

/// The buffers of a load's verify and what its last pass left to settle ([module doc](self)).
pub(crate) struct Pass {
    pub(super) units: [UnitBufs; UNITS],
    /// A unit's rows between its mixer's launches, and between the mixer and the block.
    pub(super) s: Scratch,
    pub(super) mixed: DeviceBuffer<f32>,
    pub(super) ffn_inp: DeviceBuffer<f32>,
    pub(super) acts: Acts,
    pub(super) rows: RowKernels,
    /// Where a K-quant site's columns land before their copy into rows.
    pub(super) stage: DeviceBuffer<f32>,
    /// Every pool's score of a unit's rows.
    pub(super) scores: DeviceBuffer<f32>,
    pub(super) kernels: RecordKernels,
    /// Per layer: a delta layer's records; none on a load that verifies no draft.
    pub(super) records: Vec<Option<KdaRecords>>,
    /// Whether the load verifies a draft.
    verifies: bool,
    host_cs: Vec<f32>,
    /// The rows recorded past the position the delta layers' states stand at, those taken back not among
    /// them: the states stand at the body's `held` less these.
    pending: u32,
}

/// The values the stage holds a row: a delta layer's joined rows, or a latent layer's widest output.
fn stage_values(d: &Dims) -> usize {
    let r = &d.roped;
    [
        kda_sites::stage_len(&d.kda) / bloomery_gpu::linear::PASS_ROWS,
        r.hidden,
        r.heads * (r.head_k + r.rope),
        r.heads * r.head_v,
        r.q_lora,
        r.latent + r.rope,
        d.index.heads * d.index.d,
    ]
    .into_iter()
    .fold(0, usize::max)
}

impl Pass {
    /// The buffers over the body's `mixers` in a load of `d`'s context, the records with them where it
    /// `verifies` a draft. Load-time only.
    pub(crate) fn new(
        gpu: &Gpu,
        d: &Dims,
        mixers: &[Mixer],
        verifies: bool,
    ) -> Result<Pass, GpuError> {
        let stream = gpu.stream();
        let row = (d.roped.hidden, d.roped.rope);
        let rows = |n: usize| DeviceBuffer::zeroed(stream, UNIT_ROWS * n);
        let sites = || mixers.iter().flat_map(Mixer::sites);
        let mut acts = Acts::new(stream, sites())?;
        for s in sites().filter(|s: &&Site| s.ty().reads() == Form::Q8x128) {
            for m in 2..=UNIT_ROWS {
                acts.add_q8_1(stream, s.k(), m)?;
            }
        }
        let records = mixers.iter().map(|mixer| match mixer {
            Mixer::Kda(_) if verifies => KdaRecords::new(stream, d.kda.shape).map(Some),
            Mixer::Kda(_) | Mixer::Csa(_) => Ok(None),
        });
        Ok(Pass {
            units: [UnitBufs::new(gpu, row)?, UnitBufs::new(gpu, row)?],
            s: Scratch::new(stream, d, UNIT_ROWS)?,
            mixed: rows(d.roped.hidden)?,
            ffn_inp: rows(d.roped.hidden)?,
            acts,
            rows: RowKernels::load(gpu.context())?,
            stage: rows(stage_values(d))?,
            scores: rows(pools_for(d.index.ctx))?,
            kernels: RecordKernels::load(gpu)?,
            records: records.collect::<Result<_, GpuError>>()?,
            verifies,
            host_cs: Vec::with_capacity(UNIT_ROWS * d.roped.rope),
            pending: 0,
        })
    }

    /// The pass's card bytes beside the routed block's
    /// ([`Routed::cols_bytes`](bloomery_gpu_deepseek41::shared_routed::Routed::cols_bytes)).
    pub(crate) fn bytes(&self) -> usize {
        let units = self.units.iter();
        units
            .map(|u| u.x.num_bytes() + u.cs.num_bytes() + u.words.num_bytes())
            .sum::<usize>()
            + self.s.bytes()
            + self.mixed.num_bytes()
            + self.ffn_inp.num_bytes()
            + self.acts.bytes()
            + self.stage.num_bytes()
            + self.scores.num_bytes()
            + self
                .records
                .iter()
                .flatten()
                .map(KdaRecords::bytes)
                .sum::<usize>()
    }

    /// Each unit's embedding rows, rope rows and words of a pass of `rows`, a token and its position each in
    /// pass order, staged and copied ahead of it. `from` is where the delta layers' states stand as each unit
    /// runs, which a pass of several sequences does not read. Never inside a capture.
    pub(crate) fn stage_rows(
        &mut self,
        stream: &CudaStream,
        rows: &[(u32, u32)],
        from: [u32; UNITS],
        (embed, table, hp): (&EmbedTable, &RopeTable, &Hparams),
    ) -> Result<(), GpuError> {
        let widths = widths(rows.len())?;
        let hidden = hp.n_embd;
        let mut rest = rows;
        for ((unit, n), from) in self.units.iter_mut().zip(widths).zip(from) {
            let (own, later) = rest.split_at(n);
            rest = later;
            let x = unit.stage_x.host_mut()?;
            let words = unit.stage_words.host_mut()?;
            self.host_cs.clear();
            for (c, (&(token, p), row)) in own.iter().zip(x.chunks_exact_mut(hidden)).enumerate() {
                embed.row_into(token, row)?;
                table.push(p, Direction::Forward, &mut self.host_cs);
                words[Word::POS + c] = p;
                words[Word::KEYS + c] = p + 1;
                words[Word::LISTED + c] = hp.listed_at(p as usize + 1) as u32;
            }
            words[Word::FROM] = from;
            let cs = self.host_cs.len();
            unit.stage_cs.host_mut()?[..cs].copy_from_slice(&self.host_cs);
            unit.stage_x.upload_into(stream, &mut unit.x, n * hidden)?;
            unit.stage_words
                .upload_into(stream, &mut unit.words, Word::ALL)?;
            unit.stage_cs.upload_into(stream, &mut unit.cs, cs)?;
        }
        Ok(())
    }

    /// The rows recorded past the states' position.
    pub(crate) fn pending(&self) -> u32 {
        self.pending
    }

    /// `back` of the recorded rows taken back, or every one of them.
    pub(crate) fn take_back(&mut self, back: u32) {
        self.pending = self.pending.saturating_sub(back);
    }
}

/// The card bytes a load of `inputs` keeps for its verify, never below what the load makes: what
/// `PlanInputs::verify_reserve` holds beside the pass's heads. The mixers' rows, forms and stage are the
/// prompt run's at one row more than a unit's (a form of one column and one of [`UNIT_ROWS`]), whose raw index
/// rows, which the pass does not make again, stand over.
///
/// # Errors
/// By name: a tensor no launch reads, and bytes past a u64.
pub fn verify_bytes(inputs: &PlanInputs) -> Result<u64, GpuError> {
    let hp = &inputs.hp;
    let deltas = (0..hp.n_layer).filter(|&l| hp.kind(l) == Kind::Kda).count();
    let records = deltas * KdaRecords::bytes_at(tensors::kda_dims(hp)?.shape);
    pass_bytes(inputs)?
        .checked_add(records as u64)
        .ok_or_else(|| GpuError::shape(WHAT, "the verify's bytes pass a u64"))
}

/// [`verify_bytes`] less the records: what a pass of several sequences' rows takes beside its heads.
///
/// # Errors
/// As [`verify_bytes`].
pub(crate) fn pass_bytes(inputs: &PlanInputs) -> Result<u64, GpuError> {
    let hp: &Hparams = &inputs.hp;
    let plan = |e| GpuError::plan(WHAT, e);
    let rows = UNIT_ROWS as u64;
    let mixers = batch::mixer_bytes(hp, &inputs.model, rows + 1).map_err(plan)?;
    let block = routed_batch(&inputs.spec, &inputs.model, rows, false).map_err(plan)?;
    let shape = ColShape {
        units: UNITS,
        cols: UNIT_ROWS,
        embd: hp.n_embd,
        ff: block.shared.ff.max(block.dense.map_or(0, |d| d.ff)) as usize,
    };
    let card = block.card.map_or(Some(0), card_batch_bytes);
    let own = shape.bytes((hp.experts.n_expert, hp.experts.n_used), false)
        + UNITS * UnitBufs::bytes_at((hp.n_embd, hp.mla.pe))
        + WORD * UNIT_ROWS * (hp.n_embd + pools_for(hp.n_ctx_train));
    card.and_then(|c| c.checked_mul(UNITS as u64))
        .and_then(|c| c.checked_add(mixers))
        .and_then(|c| c.checked_add(own as u64))
        .ok_or_else(|| GpuError::shape(WHAT, "a pass's bytes pass a u64"))
}

impl<R: RouterEntry> Body<R> {
    /// Fold the rows of the last verify that stood into the delta layers' states and write them back, ahead
    /// of a launch that reads or copies the states alone: a step, a prompt call, a checkpoint. Nothing when
    /// the last call was none.
    pub(crate) fn settle(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        let Some(pass) = self.pass.as_deref_mut().filter(|p| p.pending > 0) else {
            return Ok(());
        };
        let rows = (self.held - pass.pending, self.held);
        let shape = self.d.kda.shape;
        for (l, (store, kept)) in self.stores.iter_mut().zip(&pass.records).enumerate() {
            if let (Store::Kda(k), Some(kept)) = (store, kept) {
                let (state, _) = k.stamped()?;
                pass.kernels
                    .enqueue_settle(stream, (shape, l), state, kept, rows)?;
            }
        }
        pass.pending = 0;
        Ok(())
    }

    /// Whether the load made the verify's buffers.
    #[must_use]
    pub fn verifies(&self) -> bool {
        self.pass.as_deref().is_some_and(|p| p.verifies)
    }

    /// Refused by name: a load without the verify's buffers, and [`Body::plain_rows`]'s.
    fn verify_ready(&self) -> Result<(), GpuError> {
        if !self.verifies() {
            return Err(GpuError::state(
                WHAT,
                "the verify's buffers: a load of a plan with a verify_reserve makes them",
            ));
        }
        self.plain_rows(WHAT)
    }

    /// A pass of several rows under an instrument that reads the step's one refused by name: a gate's taps and
    /// the importance collector.
    pub(crate) fn plain_rows(&self, what: &'static str) -> Result<(), GpuError> {
        if self.taps.is_some() || bloomery_gpu::imatrix::collector().is_some() {
            return Err(GpuError::shape(
                what,
                "a pass of several rows with the step's taps armed or the importance collector attached: \
                 both read the step's one row",
            ));
        }
        Ok(())
    }
}

impl<R: RouterEntry> Rows for Body<R> {
    const MAX_ROWS: usize = MAX_ROWS;
    const CHAIN: Chain = Chain::Units(1, 1);
    const HEADS: RowHeads = RowHeads::One;

    fn chain_of(m: usize) -> Chain {
        let [a, b] = split(m);
        Chain::Units(a, b)
    }

    /// Each unit's embedding rows, rope rows and words, staged and copied ahead of the pass.
    fn plan_rows(&mut self, stream: &CudaStream, tokens: &[u32], pos: u32) -> Result<(), GpuError> {
        self.verify_ready()?;
        let m = tokens.len();
        widths(m)?;
        let end = call_end(pos, m, self.ctx).map_err(|r| GpuError::shape(WHAT, r.to_string()))?;
        self.text(tokens)?;
        self.stands_at(pos)?;
        self.apply_cut(stream)?;
        self.fence(end)?;
        self.fit(pos as usize, m)?;
        let pass = self
            .pass
            .as_deref_mut()
            .ok_or(GpuError::state(WHAT, "the verify's buffers"))?;
        let rows: Vec<(u32, u32)> = tokens.iter().copied().zip(pos..).collect();
        // The first unit folds the last pass's standing rows and writes the states at `pos`, where the second
        // then finds them.
        let from = [pos - pass.pending, pos];
        pass.stage_rows(stream, &rows, from, (&self.embed, &self.table, &self.hp))?;
        pass.pending = m as u32;
        self.held = end;
        if let Some(f) = self.feat.as_mut() {
            f.step.plan(m);
        }
        Ok(())
    }

    fn enqueue_rows(&mut self, gpu: &Gpu, w: &Weights, heads: &mut [Head]) -> Result<(), GpuError> {
        self.verify_ready()?;
        let [head] = heads else {
            return Err(GpuError::shape(
                WHAT,
                format!("{} heads; a pass runs one of its rows", heads.len()),
            ));
        };
        super::walk::enqueue(gpu, w, self, head, Of::Verify)
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_ROWS, UNIT_ROWS, split};

    #[test]
    fn a_pass_splits_into_units_the_boundary_holds_the_later_the_wider() {
        for m in 2..=MAX_ROWS {
            let [a, b] = split(m);
            assert_eq!(a + b, m);
            assert!(a >= 1 && a <= b && b <= UNIT_ROWS, "{m}: {a} and {b}");
        }
    }
}
