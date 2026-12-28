//! Several resident sequences ([`Slots`]): each holds every store its calls write and a later call of it
//! reads, and a switch exchanges the live one's with a parked one's.
//!
//! A sequence is its layers' stores (a delta layer's state, stamp and conv ring; a latent layer's cached
//! rows in a room of its own, its pooled keys and scores, its raw index rows), its checkpoints, the places a
//! user's turn opens in the next prompt call and the position it stands at. Everything else is one for the
//! load: the weights, the experts and their machine, the step's rows, the prompt batch, and the records of
//! the last verify. Those records are the live sequence's alone, so a switch first folds the rows that stood
//! into its states ([`Body::settle`]): a parked sequence never waits for one, and a cut back into the rows of
//! a verify comes before the switch. A cut to a checkpoint waits with its sequence.
//!
//! A captured chain holds the addresses of the stores it was captured over. The model keeps the step's and
//! the verify's captures a slot and exchanges them with the sequence, and a prompt call is not captured, so
//! no chain replays over another sequence's stores.
//!
//! A pass runs up to [`MAX_ROWS`] rows of several sequences at once ([`SlotRows`]): the units, the routed
//! block, the host's images and the head are the verify's over as many rows, and what reads or writes a
//! sequence's stores runs once a sequence ([`crate::draft::walk`]). Every row is kept: a pass leaves no
//! records, so no row of it is taken back. A pass of one row is the step's walk over its sequence's stores.
//!
//! What a load of several makes is in its plan before anything is made: the stores a sequence
//! (`PlanInputs::plan_with_slots`), and [`price_slots`]' reserve.

use std::num::NonZeroUsize;

use bloomery_gpu::checkpoint::Checkpoints;
use bloomery_gpu::head::Head;
use bloomery_gpu::hybrid::Chain;
use bloomery_gpu::model::{ChainBody, RowHeads, Rows, SlotRange, SlotRowOrder, SlotRows, Slots};
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::tier_rooms::TierRooms;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, KvBackings};
use cuda_core::CudaStream;
use model::arch::ling33::batch::index_ring_bytes;
use model::arch::ling33::place::PlanInputs;
use model::arch::place_hybrid::SlotReserve;
use model::placement::heads::{HeadLayout, model_row_heads};
use runtime::prompt::call_end;
use runtime::stores::PosLayout;

use crate::body::{Body, stores};
use crate::draft::pass::{MAX_ROWS, UNITS, pass_bytes};
use crate::draft::walk::{self, Of, SeqRows};
use crate::mix::Store;
use crate::{seq, step};

const WHAT: &str = "ling33 slots";
/// What a pass's refusals name.
const PASS: &str = "ling33 pass of several slots";

/// What the load's sequences are made by: the plan's declaration of their rooms and where the rooms' pages
/// lie, how many the plan counts and how many are made.
pub(crate) struct Seqs {
    pub rooms: PosLayout,
    pub backings: KvBackings,
    pub planned: NonZeroUsize,
    pub made: usize,
}

/// One sequence of a load ([module doc](self)).
pub struct Seq {
    pub(crate) stores: Vec<Store>,
    pub(crate) ckpt: Checkpoints,
    pub(crate) turns: Vec<u32>,
    pub(crate) held: u32,
}

/// Price what a load of `inputs` makes for its sequences past the first: once, the pass's buffers and the head
/// of each count of rows it captures, and a sequence, its raw index rows. A plan of one counts nothing of it.
///
/// # Errors
/// By name: a file with no head a card's reads, and a tensor no launch reads.
pub fn price_slots(inputs: &mut PlanInputs) -> Result<(), GpuError> {
    let heads = model_row_heads(&inputs.model, true, HeadLayout::One, 2..=MAX_ROWS)
        .map_err(|e| GpuError::plan(WHAT, format!("the pass's heads: {e}")))?;
    inputs.slot_reserve = SlotReserve {
        pass: pass_bytes(inputs)? + heads.bytes(),
        each: index_ring_bytes(&inputs.hp),
        ..SlotReserve::default()
    };
    Ok(())
}

impl<R: RouterEntry> Body<R> {
    /// The live sequence exchanged with `seq`: pointers alone.
    pub(crate) fn exchange(&mut self, seq: &mut Seq) {
        std::mem::swap(&mut self.stores, &mut seq.stores);
        std::mem::swap(&mut self.ckpt, &mut seq.ckpt);
        std::mem::swap(&mut self.turns, &mut seq.turns);
        std::mem::swap(&mut self.held, &mut seq.held);
    }

    /// Run `f` with the sequence of `r` live: slot 0's already is, another's the next of `parked`, exchanged
    /// in and back out whatever `f` returns.
    fn with_slot<'s, T>(
        &mut self,
        parked: &mut impl Iterator<Item = &'s mut Seq>,
        r: &SlotRange,
        f: impl FnOnce(&mut Body<R>) -> Result<T, GpuError>,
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

    /// The sequences the load's plan counts.
    #[must_use]
    pub fn slots_planned(&self) -> usize {
        self.seqs.planned.get()
    }
}

impl<R: RouterEntry> Slots for Body<R> {
    type Seq = Seq;

    /// A sequence of the live one's shapes that holds no position, its rooms reserved and none of their
    /// pages backed. Load-time only. Refused by name: one more than the plan counts, and a card without the
    /// bytes no position's reach decides.
    fn new_seq(&mut self, gpu: &Gpu) -> Result<Seq, GpuError> {
        let (made, planned) = (self.seqs.made, self.seqs.planned.get());
        if made >= planned {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a sequence more than the {planned} the load was planned for: its plan counts no \
                     store of it"
                ),
            ));
        }
        let need: usize = self.stores.iter().map(Store::fixed_bytes).sum();
        let free = gpu.alloc_room()?;
        if need > free {
            return Err(GpuError::shape(
                WHAT,
                format!("a sequence's stores are {need} B and the card has {free} B free"),
            ));
        }
        let of = (&self.hp, &self.d, self.ctx);
        let mut stores = stores(
            &self.rooms.engine,
            of,
            (&self.seqs.rooms, self.seqs.backings),
        )?;
        let ckpt = seq::checkpoints(gpu.context(), (&self.hp, self.ctx), &mut stores)?;
        self.seqs.made = made + 1;
        Ok(Seq {
            stores,
            ckpt,
            turns: Vec::new(),
            held: 0,
        })
    }

    /// The live sequence's verify settled whole ([module doc](self)), then the exchange. The rows a draft
    /// read of the last call are the sequence's that leaves, so none stand after it. A parked sequence of
    /// other shapes is refused by name.
    fn swap_seq(&mut self, gpu: &Gpu, seq: &mut Seq) -> Result<(), GpuError> {
        let same = self.stores.len() == seq.stores.len()
            && self
                .stores
                .iter()
                .zip(&seq.stores)
                .all(|(a, b)| a.bytes() == b.bytes());
        if !same {
            return Err(GpuError::shape(
                WHAT,
                "a parked sequence of another store layout",
            ));
        }
        self.settle(gpu.stream())?;
        if let Some(f) = self.feat.as_mut() {
            f.step.plan(0);
        }
        self.exchange(seq);
        Ok(())
    }

    /// The stores over the whole context and the raw index rows beside them.
    fn seq_bytes(&self) -> usize {
        self.store_bytes() + self.stores.iter().map(Store::ring_bytes).sum::<usize>()
    }

    fn parked_unbacked_floor(&self, seq: &Seq) -> u64 {
        let Some(floor) = self.rooms.floor else {
            return 0;
        };
        seq.stores
            .iter()
            .map(|store| match store {
                Store::Csa { latent, .. } => latent.unbacked_within(floor),
                Store::Kda(_) => 0,
            })
            .sum()
    }
}

/// The position after the last row of `r` on stores of `ctx` positions; refused by name past them.
fn end_of(r: &SlotRange, ctx: usize) -> Result<u32, GpuError> {
    call_end(r.pos0, r.rows.len(), ctx)
        .map_err(|e| GpuError::shape(PASS, format!("slot {}: {e}", r.slot)))
}

impl<R: RouterEntry> SlotRows for Body<R> {
    const MAX_ROWS: usize = MAX_ROWS;
    const HEADS: RowHeads = RowHeads::One;

    /// The step's chain at one row, the verify's units at more.
    fn chain_of(rows: &[SlotRange]) -> Chain {
        match rows.last().map_or(0, |r| r.rows.end) {
            0 | 1 => Chain::Step,
            m => <Body<R> as Rows>::chain_of(m),
        }
    }

    /// The live sequence's verify settled first, while its stores are the live ones, as a switch settles it.
    /// Then every sequence held to where its rows start before any of them moves, each made ready as its step
    /// makes it, and the pass's rows staged. Refused by name: a load planned for one sequence, an id the body
    /// does not run, a sequence that stands elsewhere, rows past the context, and the instruments of one row.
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
        self.settle(stream)?;
        if let ([r], &[id]) = (rows, ids) {
            return self.with_slot(&mut parked.iter_mut().map(|s| &mut **s), r, |b| {
                let input = b.decode_input(id, r.pos0)?;
                b.refresh(stream, &input)
            });
        }
        self.plain_rows(PASS)?;
        if self.pass.is_none() {
            return Err(GpuError::state(
                PASS,
                "the pass's buffers: a load planned for several sequences makes them",
            ));
        }
        self.text(ids)?;
        let mut seqs = parked.iter_mut().map(|s| &mut **s);
        for r in rows {
            end_of(r, self.ctx)?;
            self.with_slot(&mut seqs, r, |b| b.stands_at(r.pos0))?;
        }
        let mut seqs = parked.iter_mut().map(|s| &mut **s);
        for r in rows {
            let end = end_of(r, self.ctx)?;
            self.with_slot(&mut seqs, r, |b| {
                b.apply_cut(stream)?;
                b.fence(end)?;
                b.fit(r.pos0 as usize, r.rows.len())
            })?;
        }
        let staged: Vec<(u32, u32)> = rows
            .iter()
            .flat_map(|r| ids[r.rows.clone()].iter().copied().zip(r.pos0..))
            .collect();
        let pass = self
            .pass
            .as_deref_mut()
            .ok_or(GpuError::state(PASS, "the pass's buffers"))?;
        let hosts = (&self.embed, &self.table, &self.hp);
        pass.stage_rows(stream, &staged, [0; UNITS], hosts)?;
        // The rows a draft read of the last call are of no sequence that now stands past them.
        if let Some(f) = self.feat.as_mut() {
            f.step.plan(0);
        }
        let mut seqs = parked.iter_mut().map(|s| &mut **s);
        for r in rows {
            let end = end_of(r, self.ctx)?;
            self.with_slot(&mut seqs, r, |b| {
                b.held = end;
                Ok(())
            })?;
        }
        Ok(())
    }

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
        let mut seqs = parked.iter_mut().map(|s| &mut **s);
        if let ([r], 1) = (rows, total) {
            return self.with_slot(&mut seqs, r, |b| step::enqueue(gpu, w, b, head));
        }
        self.plain_rows(PASS)?;
        let mut live = None;
        let mut others = Vec::with_capacity(rows.len());
        for r in rows {
            if r.slot == 0 {
                live = Some(r.rows.clone());
                continue;
            }
            let seq = seqs.next().ok_or_else(|| r.no_parked(PASS))?;
            others.push(SeqRows {
                rows: r.rows.clone(),
                stores: &mut seq.stores,
            });
        }
        let of = Of::Seqs {
            live,
            parked: others,
        };
        walk::enqueue(gpu, w, self, head, of)
    }
}
