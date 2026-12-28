//! A pass over the next rows of several resident sequences ([`SlotRows`]): the busy slots' rows as
//! one walk of the prompt pass's launches over its buffers ([`crate::pass::walk_unit`]).
//!
//! The embedding, the norms, the projections, the gate, the joins, the dense block and the head run
//! once over every row, each weight read once. What reads or writes a sequence's stores, the append
//! and the attention, runs once a sequence over its own rows and stores
//! ([`bloomery_gpu::attention_h128::LayerCaches`]). The rows stand at their own positions, so each
//! row's position and key count is staged on the host before the walk ([`SlotWords`]); a captured
//! pass reads the staged words, and one capture serves every pass of the same slots and counts.
//!
//! The rows take the arms a verify of as many rows takes ([`crate::rows`]), whose rounding differs from
//! the step's; under [`crate::body::set_slots_exact`] (or [`crate::body::set_rows_exact`]) a row is the
//! step's row. A pass of one row is the step's own walk over its sequence's stores.
//!
//! Every row is kept: the seat commits what it stepped, so no row of a pass is taken back
//! (`SlotRows::SETTLES_PARTIAL_KEEP` stays `false`).
//!
//! What a load of several makes for the pass is in its plan before anything is made
//! ([`price_slots`]): the words here and the heads of 1 to [`MAX_ROWS`] rows and the graphs held. The walk's buffers are
//! the prompt pass's, which the prompt reserve counts.

use std::mem::size_of;
use std::num::NonZeroUsize;

use bloomery_gpu::attention_h128::{Cache, SeqCaches};
use bloomery_gpu::head::Head;
use bloomery_gpu::hybrid::Chain;
use bloomery_gpu::model::{ChainBody, MAX_PASS_ROWS, RowHeads, SlotRange, SlotRowOrder, SlotRows};
use bloomery_gpu::site::BY_NAME_COLS;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, PinnedStage};
use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::glimmer::place::PlanInputs;
use model::arch::place_hybrid::{PassGraphs, SlotReserve};
use model::placement::heads::{HeadLayout, model_row_heads};
use runtime::prompt::call_end;

use crate::body::{GlimmerBody, Seq};
use crate::pass::Of;
use crate::prefill::refuse_past_vocab;

const WHAT: &str = "glimmer::slots";
/// What a pass's refusals name.
const PASS: &str = "glimmer pass of several slots";

/// The rows a pass holds, and so the slots: the captured pass's bound.
const MAX_ROWS: usize = MAX_PASS_ROWS;
const _: () = assert!(
    MAX_ROWS <= BY_NAME_COLS,
    "a pass's rows held to the step's arms are one by-name launch's columns"
);

/// The captured passes a load holds ([`SlotRows::HELD_PASSES`]). Eight slots have 247 sets of two or more; without a bound
/// chats joining and leaving a `--parallel 8` server took 834 MiB of the card in 45 s, still growing [measured, one
/// RTX 5090, NVFP4].
const HELD_PASSES: usize = 16;

/// The captured passes the plan of a load of `layers` layers counts: at most nine launches a layer and three more a slot, and the
/// embedding, the head and what surrounds them, on the default arms of a file whose every site is NVFP4 or every one Q4_K. A pass
/// under [`crate::body::set_slots_exact`], or of a file of mixed types, runs more, which the card's margin takes.
#[must_use]
pub const fn pass_graphs(layers: usize) -> PassGraphs {
    PassGraphs {
        held: HELD_PASSES as u64,
        slots: MAX_ROWS as u64,
        nodes: (9 * layers + 8) as u64,
        nodes_a_slot: (3 * layers) as u64,
    }
}

/// The device bytes of [`SlotWords`].
const WORDS_BYTES: usize = 2 * MAX_ROWS * size_of::<u32>();

/// Price what a load of `inputs` makes for a pass of several slots' rows: the pass's words, the
/// head of each count of rows it captures and the graphs it holds ([`pass_graphs`]). A sequence itself
/// takes its stores alone, which `PlanInputs::plan_with_slots` counts. A plan of one sequence counts nothing of it.
///
/// # Errors
/// By name: a file with no head a card's reads.
pub fn price_slots(inputs: &mut PlanInputs) -> Result<(), GpuError> {
    let heads = model_row_heads(&inputs.model, true, HeadLayout::One, 1..=MAX_ROWS)
        .map_err(|e| GpuError::plan(WHAT, format!("the pass's heads: {e}")))?;
    inputs.slot_reserve = SlotReserve {
        pass: WORDS_BYTES as u64 + heads.bytes(),
        each: 0,
        graphs: pass_graphs(inputs.model.layers),
    };
    Ok(())
}

/// The position and the key count of each row of a pass of several slots: a slot's rows are at
/// consecutive positions, and two slots' are not, so the embedding lookup's consecutive ones do not
/// serve them. Staged by the host before the walk, never inside a capture.
pub(crate) struct SlotWords {
    pos: DeviceBuffer<u32>,
    n_keys: DeviceBuffer<u32>,
    pos_h: PinnedStage<u32>,
    keys_h: PinnedStage<u32>,
}

impl SlotWords {
    /// The words of a load of `planned` sequences whose plan reserved the pass ([`price_slots`]);
    /// `None` on any other, whose [`SlotRows::plan_slots`] refuses by name. Load-time allocation.
    pub(crate) fn reserved(
        gpu: &Gpu,
        inputs: &PlanInputs,
        planned: usize,
    ) -> Result<Option<SlotWords>, GpuError> {
        if planned < 2 || inputs.slot_reserve.pass == 0 {
            return Ok(None);
        }
        let stream = gpu.stream();
        Ok(Some(SlotWords {
            pos: DeviceBuffer::zeroed(stream, MAX_ROWS)?,
            n_keys: DeviceBuffer::zeroed(stream, MAX_ROWS)?,
            pos_h: PinnedStage::new(gpu.context(), MAX_ROWS)?,
            keys_h: PinnedStage::new(gpu.context(), MAX_ROWS)?,
        }))
    }

    pub(crate) fn bytes(&self) -> usize {
        self.pos.num_bytes() + self.n_keys.num_bytes()
    }

    /// The positions and the key counts the launches read.
    pub(crate) fn on_card(&self) -> (&DeviceBuffer<u32>, &DeviceBuffer<u32>) {
        (&self.pos, &self.n_keys)
    }

    /// Each row's position and key count for the pass of `rows`, `total` of them.
    fn stage(
        &mut self,
        stream: &CudaStream,
        rows: &[SlotRange],
        total: usize,
    ) -> Result<(), GpuError> {
        if total > MAX_ROWS {
            return Err(GpuError::shape(
                PASS,
                format!("{total} rows; a pass holds {MAX_ROWS}"),
            ));
        }
        let (pos, keys) = (self.pos_h.host_mut()?, self.keys_h.host_mut()?);
        for ((pos, keys), at) in pos.iter_mut().zip(keys).zip(positions(rows)) {
            (*pos, *keys) = (at, at + 1);
        }
        self.pos_h.upload_into(stream, &mut self.pos, total)?;
        self.keys_h.upload_into(stream, &mut self.n_keys, total)
    }
}

/// Each row's position, in the pass's order. Every range's end was held to the context first.
fn positions(rows: &[SlotRange]) -> impl Iterator<Item = u32> {
    rows.iter().flat_map(|r| (r.pos0..).take(r.rows.len()))
}

/// The refusal of a load that made no [`SlotWords`].
pub(crate) fn no_slot_words() -> GpuError {
    GpuError::State {
        what: PASS,
        missing: "the pass's words: a load planned for several sequences whose plan reserved the \
                  pass (slots::price_slots) makes them",
    }
}

/// The caches of each range of `rows`: slot 0's are `live`, every other's the next of `parked`.
pub(crate) fn seq_caches<'a>(
    live: &'a mut [Cache],
    parked: &'a mut [&mut Seq],
    rows: &[SlotRange],
) -> Result<Vec<SeqCaches<'a>>, GpuError> {
    let mut live = Some(live);
    let mut parked = parked.iter_mut();
    rows.iter()
        .map(|r| {
            let caches = if r.slot == 0 {
                live.take()
            } else {
                parked.next().map(|seq| seq.stores.as_mut_slice())
            };
            Ok(SeqCaches {
                rows: r.rows.clone(),
                caches: caches.ok_or_else(|| r.no_parked(PASS))?,
            })
        })
        .collect()
}

/// The position after the last row of `r` on stores of `ctx` positions; refused by name past them.
fn end_of(r: &SlotRange, ctx: usize) -> Result<u32, GpuError> {
    call_end(r.pos0, r.rows.len(), ctx)
        .map_err(|e| GpuError::shape(PASS, format!("slot {}: {e}", r.slot)))
}

impl GlimmerBody {
    /// Run `f` with the sequence of `r` live: slot 0's already is, another's the next of `parked`,
    /// exchanged in and back out whatever `f` returns.
    fn with_slot<'s, T>(
        &mut self,
        parked: &mut impl Iterator<Item = &'s mut Seq>,
        r: &SlotRange,
        f: impl FnOnce(&mut GlimmerBody) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        if r.slot == 0 {
            return f(self);
        }
        let seq = parked.next().ok_or_else(|| r.no_parked(PASS))?;
        self.exchange(seq);
        let out = f(self);
        self.exchange(seq);
        out
    }

    /// Whether the load runs a pass of several slots, whatever its rows. Refused by name: a load
    /// with a host part, whose layers run one sequence at a time; one without the prompt pass, whose
    /// buffers the pass walks, or without its words; and armed taps, which read one sequence's rows.
    fn takes_slots(&self) -> Result<(), GpuError> {
        if self.host.is_some() {
            return Err(GpuError::shape(
                PASS,
                format!(
                    "a load with {} layers on the host, which run one sequence at a time",
                    self.host_layers()
                ),
            ));
        }
        if self.taps.is_some() || self.draft.is_some() {
            return Err(GpuError::shape(
                PASS,
                "armed taps: they read one sequence's rows",
            ));
        }
        let pass = self.pass.as_ref().ok_or(GpuError::State {
            what: PASS,
            missing: "the load's prompt pass (pass::attach_shaped), whose buffers it walks",
        })?;
        if pass.slots.is_none() {
            return Err(no_slot_words());
        }
        Ok(())
    }
}

impl SlotRows for GlimmerBody {
    const MAX_ROWS: usize = MAX_ROWS;
    const HEADS: RowHeads = RowHeads::One;
    const HELD_PASSES: Option<NonZeroUsize> = NonZeroUsize::new(HELD_PASSES);

    /// No host tier serves a Glimmer replay: the step's one-chain layout at every count of rows.
    fn chain_of(_rows: &[SlotRange]) -> Chain {
        Chain::Step
    }

    /// Every sequence held to where its rows start before any of them moves, then the pass's ids,
    /// positions and key counts staged, and each sequence moved past its rows as its step moves it.
    /// A mark the last prompt left due stays due, as a step leaves it: the seat takes it before the
    /// rows that would outrun it. Refused by name, every sequence as it stood: what the load does not
    /// run (a host part, no prompt pass, armed taps), an id past the vocabulary, rows past the
    /// context, and a sequence that stands elsewhere.
    fn plan_slots(
        &mut self,
        stream: &CudaStream,
        parked: &mut [&mut Seq],
        rows: &[SlotRange],
        ids: &[u32],
    ) -> Result<(), GpuError> {
        let total = SlotRowOrder::Any.tiled_rows(PASS, rows)?;
        if ids.len() != total {
            return Err(GpuError::shape(
                PASS,
                format!("{} ids for a pass of {total} rows", ids.len()),
            ));
        }
        self.takes_slots()?;
        refuse_past_vocab(self.vocab, ids, "pass")?;
        let mut seqs = parked.iter_mut().map(|s| &mut **s);
        for r in rows {
            end_of(r, self.ctx)?;
            self.with_slot(&mut seqs, r, |b| {
                if b.held == r.pos0 {
                    return Ok(());
                }
                Err(GpuError::shape(
                    PASS,
                    format!(
                        "slot {}'s rows at position {}; its stores stand at {} (reset after a call \
                         that failed part-way)",
                        r.slot, r.pos0, b.held
                    ),
                ))
            })?;
        }
        let mut seqs = parked.iter_mut().map(|s| &mut **s);
        if let ([r], &[id]) = (rows, ids) {
            return self.with_slot(&mut seqs, r, |b| {
                let input = b.decode_input(id, r.pos0)?;
                b.refresh(stream, &input)
            });
        }
        let pass = self.pass.as_mut().ok_or_else(no_slot_words)?;
        // The lookup writes consecutive positions from this one beside the rows; no launch of the
        // pass reads them.
        crate::pass::upload_on(stream, pass, (ids, 0))?;
        pass.slots
            .as_mut()
            .ok_or_else(no_slot_words)?
            .stage(stream, rows, total)?;
        for r in rows {
            let end = end_of(r, self.ctx)?;
            self.with_slot(&mut seqs, r, |b| {
                b.held = end;
                b.at = b.at.max(end);
                Ok(())
            })?;
        }
        Ok(())
    }

    /// The walk of the staged rows into `heads[0]`, a head of the pass's rows; at one row the step's
    /// own walk over its sequence's stores.
    fn enqueue_slots(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        heads: &mut [Head],
        parked: &mut [&mut Seq],
        rows: &[SlotRange],
    ) -> Result<(), GpuError> {
        let total = SlotRowOrder::Any.tiled_rows(PASS, rows)?;
        let [head] = heads else {
            return Err(GpuError::shape(
                PASS,
                format!("{} heads; a pass runs one of its rows", heads.len()),
            ));
        };
        if head.m() != total {
            return Err(GpuError::shape(
                PASS,
                format!("a head of {} rows for a pass of {total}", head.m()),
            ));
        }
        self.takes_slots()?;
        if let ([r], 1) = (rows, total) {
            let mut seqs = parked.iter_mut().map(|s| &mut **s);
            return self.with_slot(&mut seqs, r, |b| crate::step::enqueue(gpu, w, b, head));
        }
        let mut pass = self.pass.take().ok_or_else(no_slot_words)?;
        let of = Of::Slots(rows, parked);
        let r = crate::pass::walk_unit(gpu, w, self, &mut pass, (total, of), Some(head));
        self.pass = Some(pass);
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(slot: usize, rows: std::ops::Range<usize>, pos0: u32) -> SlotRange {
        SlotRange { slot, rows, pos0 }
    }

    /// Each row stands at its own slot's next position, whatever the slots beside it hold.
    #[test]
    fn each_row_stands_at_its_slots_position() {
        let rows = [range(0, 0..1, 2_050), range(2, 1..3, 7), range(5, 3..4, 0)];
        assert_eq!(positions(&rows).collect::<Vec<_>>(), [2_050, 7, 8, 0]);
    }

    /// A slot's rows end at the context and not past it, refused with the slot's name.
    #[test]
    fn rows_past_the_context_are_refused_by_slot() {
        assert_eq!(end_of(&range(1, 0..2, 6), 8).expect("fits"), 8);
        let why = end_of(&range(3, 0..2, 7), 8)
            .expect_err("past the context")
            .to_string();
        assert!(why.contains("slot 3"), "{why}");
    }
}
