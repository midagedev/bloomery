//! Muse Glimmer's verify and the taps a block draft reads.
//!
//! - The verify ([`Rows`]): the current id and the drafted ones at the next positions as one walk
//!   of the prompt pass's launches over its buffers ([`crate::pass::walk_unit`]), every row into
//!   one head of the pass's rows with the step's logit epilogue. The sites read each weight once for
//!   all of its rows as BF16 where the file's types have the entry, and the attention's chunk reads
//!   each row's keys as the step does, so a row is the step's within the BF16 rounding (the body
//!   gate's `served_rows_are_steps` clause holds the two to its band), and the step's bit for bit
//!   under [`set_rows_exact`](crate::set_rows_exact). A rollback after it is the body's ([`GlimmerBody::rollback`]): the rings keep
//!   [`PASS_ROWS`](crate::PASS_ROWS) rows of room beside each window, so taking back the rows a
//!   verify wrote past the kept ones loses no key below them.
//! - The draft taps ([`set_draft_taps`]): the rows entering the layers a draft names (HF's
//!   `hidden_states[l]`; Meta's DFlash2 draft names 2, 14, 26, 38 and 50), laid in by every walk —
//!   the step, a verify, each prompt unit — and read back by the session ([`draft_taps`]) or the
//!   tapped prompt ([`crate::pass::prompt_tapped`]).

use bloomery_gpu::draft_taps::DraftTaps;
use bloomery_gpu::head::Head;
use bloomery_gpu::hybrid::Chain;
use bloomery_gpu::model::{MAX_CHAIN_ROWS, RowHeads, Rows, StepMode};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError};
use cuda_core::CudaStream;

use crate::body::{GlimmerBody, GlimmerModel, shape};
use crate::host::HostRows;
use crate::pass::Of;

const WHAT: &str = "glimmer::rows";

/// The rows a verify holds: the captured chain's bound, a 16-row block draft's proposal and the token before it.
pub const VERIFY_ROWS: usize = MAX_CHAIN_ROWS;

impl Rows for GlimmerBody {
    const MAX_ROWS: usize = VERIFY_ROWS;
    /// No host tier serves a Glimmer replay; the pass is the chain's one-token layout at `m` rows.
    const CHAIN: Chain = Chain::Step;
    /// The head's rows are independent: one read of `output` for the pass.
    const HEADS: RowHeads = RowHeads::One;

    /// The pass's ids and position staged, the draft taps planned at its rows. Refused by name,
    /// before anything is staged: a position the stores do not stand at, rows past the context or
    /// the pass's unit, an id past the vocabulary, and a load without the prompt pass.
    fn plan_rows(&mut self, stream: &CudaStream, tokens: &[u32], pos: u32) -> Result<(), GpuError> {
        let m = tokens.len();
        if self.held != pos {
            return Err(shape(format!(
                "a verify at position {pos}; the stores stand at {}",
                self.held
            )));
        }
        let end = pos as usize + m;
        if end > self.ctx {
            return Err(shape(format!(
                "a verify of {m} rows at {pos} past context {}",
                self.ctx
            )));
        }
        if let Some((i, id)) = tokens
            .iter()
            .enumerate()
            .find(|&(_, id)| *id as usize >= self.vocab)
        {
            return Err(shape(format!(
                "verify row {i}: token {id} past vocabulary {}",
                self.vocab
            )));
        }
        self.run_host(stream, tokens, pos, HostRows::Step)?;
        let pass = self.pass.as_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "the load's prompt pass (pass::attach_shaped), whose buffers a verify walks",
        })?;
        crate::pass::upload_on(stream, pass, (tokens, pos))?;
        if let Some(d) = self.draft.as_mut() {
            d.plan(m);
        }
        self.held = u32::try_from(end).map_err(|_| shape("a verify's end past u32"))?;
        self.at = self.at.max(self.held);
        Ok(())
    }

    /// The walk of the staged rows into `heads[0]`, a head of the pass's rows. Refused by name for
    /// a head of fewer than 2 rows or more than [`VERIFY_ROWS`].
    fn enqueue_rows(&mut self, gpu: &Gpu, w: &Weights, heads: &mut [Head]) -> Result<(), GpuError> {
        let head = heads.first_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "the pass's head of its rows",
        })?;
        let m = head.m();
        if !(2..=VERIFY_ROWS).contains(&m) {
            return Err(shape(format!(
                "a verify of {m} rows; the pass takes 2..={VERIFY_ROWS}"
            )));
        }
        let mut pass = self.pass.take().ok_or(GpuError::State {
            what: WHAT,
            missing: "the load's prompt pass (pass::attach_shaped), whose buffers a verify walks",
        })?;
        let at = self
            .held
            .saturating_sub(u32::try_from(m).unwrap_or(u32::MAX));
        let r = crate::pass::walk_unit(gpu, w, self, &mut pass, (m, Of::Live(at)), Some(head));
        self.pass = Some(pass);
        r
    }
}

/// Tap the rows entering `layers` (strictly rising, each below the layer count) from the next walk
/// on: the step, a verify, each prompt unit. A capture made without the taps is dropped (the mode
/// is kept), so the next graph step or pass records the copies. Taps already at `layers` stay as
/// they are; empty `layers` turns them off. A refused call leaves taps off. Load-time allocation:
/// the buffer holds the widest walk, the prompt pass's unit. `layers` count from the trunk's first,
/// host layers included; a draft that names no card layer is refused by name.
pub fn set_draft_taps(m: &mut GlimmerModel, layers: &[usize]) -> Result<(), GpuError> {
    let (_, _, body) = m.body_parts(WHAT)?;
    let first = body.host_layers();
    let split = layers.partition_point(|&l| l < first);
    let (on_host, on_card) = layers.split_at(split);
    let on_card: Vec<usize> = on_card.iter().map(|&l| l.saturating_sub(first)).collect();
    if on_card.is_empty() && !on_host.is_empty() {
        return Err(shape(format!(
            "taps at {layers:?} beside {first} host layers: none enters a layer of the card"
        )));
    }
    let host_same = body
        .host
        .as_ref()
        .is_none_or(|h| h.taps().eq(on_host.iter().copied()));
    if host_same && body.draft.as_ref().is_some_and(|t| t.layers() == on_card) {
        return Ok(());
    }
    // Drop every capture: a graph recorded without the taps' copies would replay without them.
    let mode = m.mode();
    m.set_mode(match mode {
        StepMode::Graph => StepMode::Eager,
        StepMode::Eager => StepMode::Graph,
    });
    m.set_mode(mode);
    let (gpu, _, body) = m.body_parts(WHAT)?;
    body.draft = None;
    if let Some(host) = body.host.as_mut() {
        host.set_taps(on_host);
    }
    if layers.is_empty() {
        return Ok(());
    }
    let rows = body
        .pass
        .as_ref()
        .map_or(1, crate::pass::Pass::rows)
        .max(VERIFY_ROWS);
    let n_layer = body.bindings.len();
    let free = gpu.alloc_room()?;
    let mut taps = DraftTaps::new(gpu.stream(), &on_card, n_layer, (body.hidden, rows), free)?;
    taps.warm_host(VERIFY_ROWS)?;
    body.draft = Some(taps);
    Ok(())
}

/// Floats one position's tapped row holds: the tapped layers times the hidden width; 0 with no
/// taps set.
#[must_use]
pub fn draft_tap_width(m: &GlimmerModel) -> usize {
    m.body(WHAT).map_or(0, |b| {
        let card = b.draft.as_ref().map_or(0, DraftTaps::width);
        card + b.host.as_ref().map_or(0, |h| h.taps().count() * b.hidden)
    })
}

/// The first `rows` rows of the last walk — a step's one, a verify's `m` — one
/// [`draft_tap_width`] row each, a position's taps in the order the layers were named, borrowed
/// from the taps' pinned readback buffer. Blocking. Refused by name with no taps set, and for more
/// rows than the last walk laid in.
pub fn draft_taps(m: &mut GlimmerModel, rows: usize) -> Result<&[f32], GpuError> {
    let (gpu, _, body) = m.body_parts(WHAT)?;
    body.read_taps(gpu, 0, rows)
}
