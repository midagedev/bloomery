//! A DSpark draft on a card of its own, for any target that taps its rows:
//! [`CardDspark`] drives the common owner ([`DsparkBody`]) over a family's
//! layers, fed the target's tapped rows in the order the owner's sequence
//! fixes:
//!
//! 1. [`Draft::prompt`]: the draft reset, then the fed positions' rows
//!    appended in order — every position's when the prompt is stepped, the
//!    last window's when it is batched (skipped past the rest);
//! 2. per pass: the proposal after the token at the target's position, the
//!    target's verify of its rows, and the rows it keeps appended before the
//!    rest is taken back; a step's one row after it.
//!
//! The proposal changes which passes run, never a token: every kept token is
//! the target's own argmax.
//!
//! A server keeps one target across requests, which cut it back and put saved
//! states into it. The draft then follows the target only while every
//! position the target ran reached it: [`CardDspark::forget`] marks a target
//! moved elsewhere, and [`CardDspark::feed_call`] continues a draft that
//! follows and starts over one that does not, the positions before the call
//! skipped. A draft started over proposes only once its window's rows are all
//! appended: a call that starts past position 0 must carry a whole window.
//!
//! The draft's card may be the target's own (the gate runs both on one card
//! under a card budget); the two then share the card's primary context. Every
//! call binds the draft's context and binds the target's back before it
//! returns, so the target's next launch never runs under the draft's context.
//! A device fault the draft raises comes back as the draft's
//! `GpuError::Fault` — from a proposal's readback, or from
//! [`CardDspark::check_fault`] after the last append — and ends the run: no
//! pass falls back to a plain step.

use std::ops::Range;
use std::sync::Arc;

use bloomery_gpu::checkpoint::saved::SaveLane;
use bloomery_gpu::checkpoint::sheet::Pages;
use bloomery_gpu::draft_taps::CardTapsSink;
use bloomery_gpu::dspark::ring::CUT_REACH;
use bloomery_gpu::dspark::{DraftContext, DraftLayers, DraftMark, DsparkBody};
use bloomery_gpu::model::ChainBody;
use bloomery_gpu::round_clock::Mark;
use bloomery_gpu::{Gpu, GpuError};
use cuda_core::CudaContext;
use model::arch::dspark::DraftHeld;
use model::placement::workstation::{DeviceId, GRANULE};
use runtime::dspark::DsparkShape;
use runtime::reach::Reach;
use runtime::{Draft, TapNeed, Tapped, TappedPrompt, Target, Verify};

use crate::{Session, SessionError};

const WHAT: &str = "dspark";

/// Refused by name when a draft whose layers hold `block_rows` rows of a block and whose head reads `head_rows` of them
/// cannot propose the widest proposal a target verifying `verify_rows` rows takes: the verify holds no proposal, the
/// proposal's block is wider than the layers, or the head stops before the proposal's last id (the check
/// `DsparkBody::propose_as` makes at each proposal).
fn refuse_proposal(
    shape: &DsparkShape,
    verify_rows: usize,
    block_rows: usize,
    head_rows: usize,
) -> Result<(), SessionError> {
    let width = shape.width(verify_rows);
    let rows = shape.rows(width);
    if width == 0 || rows > block_rows {
        return Err(SessionError::Refused(format!(
            "{WHAT}: the target verifies {verify_rows} rows, a proposal of {width} ids; its \
             block of {rows} rows needs 1..={block_rows} (the layers' rows)"
        )));
    }
    let (first, read) = (shape.first_row(), rows.min(head_rows));
    if first + width > read {
        return Err(SessionError::Refused(format!(
            "{WHAT}: the target verifies {verify_rows} rows, a proposal of {width} ids from block \
             row {first}; the draft's head reads {read} rows"
        )));
    }
    Ok(())
}

/// A DSpark draft body over `L` on its own card, and the target's context to
/// hand back.
pub struct CardDspark<L: DraftLayers> {
    /// Declared first: dropped before its card's `Gpu`.
    body: DsparkBody<L>,
    gpu: Gpu,
    target: Arc<CudaContext>,
    card: &'static str,
    shape: DsparkShape,
    /// The most rows a verify of its proposals runs: the target's, or fewer ([`CardDspark::new_proposing`]).
    verify_rows: usize,
    /// Fed rows waiting for a whole group, `L::APPEND_GROUP` rows at most.
    pending: Vec<f32>,
    /// Floats of one tapped row.
    width: usize,
    /// Every position the target ran since the draft's reset reached it.
    follows: bool,
    /// Whether its caller takes the draft back with the target ([`CardDspark::with_cuts`]).
    cuts: bool,
    /// The rows appended behind a launched verify, before it is known which are kept ([`Draft::launched`]).
    ahead: Option<usize>,
    /// The lists the head scores in place of its whole vocabulary, and which the context's last ids call for.
    reach: Reach,
    /// The ids a proposal ends before ([`CardDspark::ending_before`]).
    barred: Vec<u32>,
    /// The draft's own device buffers, counted by the load.
    held: DraftHeld,
    /// [`CardDspark::resident_bytes`].
    resident: usize,
    /// [`CardDspark::taken_bytes`].
    taken: usize,
}

impl<B: ChainBody> Session<B> {
    /// [`TappedPrompt::prompt_tapped`](runtime::TappedPrompt::prompt_tapped)
    /// with the tapped rows handed to `sink` on the card
    /// ([`ChainBody::prompt_on_card`]); `None`, nothing run, for a body that
    /// hands them over through the host alone.
    fn prompt_on_card(
        &mut self,
        ids: &[u32],
        window: usize,
        sink: &mut CardTapsSink<'_>,
    ) -> Result<Option<u32>, SessionError> {
        self.idle("prompt_tapped")?;
        let _busy = self.model.prompt_busy();
        Ok(B::prompt_on_card(&mut self.model, ids, window, sink)?)
    }
}

impl<L: DraftLayers> CardDspark<L> {
    /// The draft `body` on `gpu`, its card `card`, drafting for a target `B`
    /// whose context is `target` and whose verify pass runs
    /// [`Verify::MAX_ROWS`] rows. `held` is the buffers the load allocated,
    /// counted from the buffers themselves, and `taken` the card's free-bytes
    /// loss around the load. Refused by name when a proposal that fills that
    /// verify is a block wider than the layers hold, the target's verify holds
    /// no proposal, or the body's head reads fewer rows of the block than the
    /// proposal's last id sits at ([`DsparkBody::head_rows`]). `body` is built
    /// from `shape`; the target's taps are set at the first prompt call. A head that can score a
    /// part of its vocabulary gets the leading list ([`Reach::new`]) here.
    pub fn new<B>(
        body: DsparkBody<L>,
        gpu: Gpu,
        target: Arc<CudaContext>,
        card: &'static str,
        shape: DsparkShape,
        held: DraftHeld,
        taken: usize,
    ) -> Result<CardDspark<L>, SessionError>
    where
        B: ChainBody,
        Session<B>: Verify,
    {
        let widest = <Session<B> as Verify>::MAX_ROWS.saturating_sub(1);
        Self::new_proposing::<B>(body, gpu, target, (card, widest), shape, held, taken)
    }

    /// [`CardDspark::new`] for proposals of at most `widest` ids, where the draft's head reads fewer rows of
    /// the block than the target verifies: every proposal and [`Draft::widest`] stop there, and the
    /// refusals are those of a target that verifies `widest` + 1 rows.
    pub fn new_proposing<B>(
        mut body: DsparkBody<L>,
        gpu: Gpu,
        target: Arc<CudaContext>,
        (card, widest): (&'static str, usize),
        shape: DsparkShape,
        held: DraftHeld,
        taken: usize,
    ) -> Result<CardDspark<L>, SessionError>
    where
        B: ChainBody,
        Session<B>: Verify,
    {
        let verify_rows = <Session<B> as Verify>::MAX_ROWS.min(widest.saturating_add(1));
        refuse_proposal(
            &shape,
            verify_rows,
            body.layers().block_rows().min(L::MAX_ROWS),
            body.head_rows(),
        )?;
        let resident = usize::try_from(held.resident(GRANULE)).map_err(|_| {
            SessionError::Refused(format!("{WHAT}: the draft's resident bytes pass usize"))
        })?;
        let tap = shape.taps.len() * shape.hidden;
        let mut reach = Reach::default();
        if body.takes_lists() {
            reach = Reach::new(shape.vocab.rows());
            gpu.context().bind_to_thread().map_err(GpuError::from)?;
            let added = reach.lists().try_for_each(|ids| body.add_list(&gpu, ids));
            target.bind_to_thread().map_err(GpuError::from)?;
            added?;
        }
        Ok(CardDspark {
            body,
            gpu,
            target,
            card,
            shape,
            verify_rows,
            pending: Vec::with_capacity(L::APPEND_GROUP * tap),
            width: tap,
            follows: true,
            cuts: false,
            ahead: None,
            reach,
            barred: Vec::new(),
            held,
            resident,
            taken,
        })
    }

    /// The draft's resident bytes on its card: the buffers its load
    /// allocated, the weights then the rings through the plan's allocator
    /// model, and the working buffers. The captured graphs are not buffers
    /// and are not in it.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.resident
    }

    /// The buffers the load allocated, counted from the buffers themselves; the head's lists' maps, four bytes a row, are not
    /// in it.
    #[must_use]
    pub fn held(&self) -> &DraftHeld {
        &self.held
    }

    /// The bytes the card's free memory lost around the load, graphs and
    /// kernel modules included, the head's lists not. A diagnostic: any other process's allocation
    /// on the card in that window lands in it, so no refusal reads it.
    #[must_use]
    pub fn taken_bytes(&self) -> usize {
        self.taken
    }

    /// The target now stands elsewhere than the positions the draft was fed
    /// (a cut, a saved state put back): the next [`CardDspark::feed_call`]
    /// starts the draft over.
    pub fn forget(&mut self) {
        self.follows = false;
    }

    /// The draft for a caller that takes it back with its target ([`CardDspark::go_back`]): a prompt
    /// call then feeds it the rows such a cut needs past its window, where its layers can cut.
    #[must_use]
    pub fn with_cuts(mut self) -> CardDspark<L> {
        self.cuts = self.body.cuts();
        self
    }

    /// The draft for a target that refuses `ids` by name: a proposal ends before the first of them, so the
    /// target reads one only where it chose it itself, as its plain steps do.
    #[must_use]
    pub fn ending_before(mut self, ids: impl IntoIterator<Item = u32>) -> CardDspark<L> {
        self.barred = ids.into_iter().collect();
        self
    }

    /// The draft with `ids` beside the leading list ([`Reach::add`]): the rows its head scores for text the vocabulary's first
    /// ids lack. No change to a draft whose head takes no such list. Load-time only.
    pub fn with_row_list(mut self, ids: &[u32]) -> Result<CardDspark<L>, GpuError> {
        if self.body.takes_lists() && self.reach.add(ids) {
            let reach = &self.reach;
            let rows = reach.lists().last().expect("the list just added").to_vec();
            self.on_card(|gpu, body| body.add_list(gpu, &rows))?;
        }
        Ok(self)
    }

    /// The rows of each list the head can score in place of its whole vocabulary, the leading one first; none for a head that
    /// always scores it whole.
    #[must_use]
    pub fn head_lists(&self) -> Vec<usize> {
        self.reach.lists().map(<[u32]>::len).collect()
    }

    /// Start the draft over at position 0, for a target that was reset.
    pub fn restart(&mut self) -> Result<(), GpuError> {
        self.reset()?;
        self.reach.restart();
        self.follows = true;
        Ok(())
    }

    /// The prompt call of `ids` from where `t` stands, each position's tapped
    /// row into the draft as the call hands it over: after the positions the
    /// draft holds when it follows `t` there, else after a reset that skips
    /// every position before the call. The target's taps are the draft's
    /// ([`TappedPrompt::set_taps`]), and a tap row of another width than the
    /// draft reads is refused by name. The argmax after the last id.
    pub fn feed_call<B>(&mut self, t: &mut Session<B>, ids: &[u32]) -> Result<u32, SessionError>
    where
        B: ChainBody,
        Session<B>: TappedPrompt<Error = SessionError>,
    {
        t.set_taps(&self.shape.taps)?;
        if t.tap_width() != self.width {
            return Err(SessionError::Refused(format!(
                "{WHAT}: the draft reads {} values a row, the target's tap writes {}",
                self.width,
                t.tap_width()
            )));
        }
        if !self.follows(t.pos()) {
            self.restart()?;
        }
        // Past the window, the rows a later cut needs before it (`ring::Positions::takes_back`).
        let past = if self.cuts { CUT_REACH } else { 0 };
        let keep = self.shape.window.map(|w| w + past);
        let window = keep.unwrap_or(ids.len());
        let next = match self.prompt_on_card(t, ids, window)? {
            Some(next) => next,
            None => t.prompt_tapped(ids, window, &mut |first, rows| {
                self.skip_to(first)?;
                Ok(self.feed_rows(rows)?)
            })?,
        };
        self.flush()?;
        self.reach.took(ids);
        Ok(next)
    }

    /// The prompt call with its last `window` positions' rows appended where they lie, behind each unit's walk on the card:
    /// the host reads none of them and waits for no unit. `None`, and nothing run, for a target on another card or one that
    /// hands them over through the host.
    fn prompt_on_card<B: ChainBody>(
        &mut self,
        t: &mut Session<B>,
        ids: &[u32],
        window: usize,
    ) -> Result<Option<u32>, SessionError> {
        if self.gpu.context().cu_ctx() != self.target.cu_ctx() {
            return Ok(None);
        }
        t.prompt_on_card(ids, window, &mut |first, mut taps| {
            self.skip_to(first)?;
            self.flush()?;
            let (rows, _) = taps.shape();
            let mut at = 0;
            while at < rows {
                let n = self.body.next_append(rows - at);
                let run = taps.run(at, n)?;
                self.on_card(|gpu, body| {
                    let first = body.committed();
                    body.append_card(gpu, first, run).map(|_| ())
                })?;
                at += n;
            }
            Ok(())
        })
    }

    /// The draft's context on the host where the draft follows its target, to go back to
    /// ([`CardDspark::go_back`]), by [`DsparkBody::mark`]'s rule of `lane` and `pages`; `None` for layers
    /// that take none back.
    pub fn mark(
        &mut self,
        lane: Option<&SaveLane>,
        pages: Vec<Pages>,
    ) -> Result<Option<DraftMark>, GpuError> {
        if !self.follows {
            return Ok(None);
        }
        self.flush()?;
        self.on_card(|gpu, body| body.mark(gpu, lane, pages))
    }

    /// The context [`CardDspark::mark`] copies, for a save that copies it beside the target's rows.
    pub fn context(&mut self) -> Result<Option<DraftContext<'_>>, GpuError> {
        if !self.follows {
            return Ok(None);
        }
        self.flush()?;
        Ok(self.body.context(&self.gpu))
    }

    /// Whether the draft where it stands can go back to `to` with its target.
    #[must_use]
    pub fn takes_back(&self, to: u32) -> bool {
        self.follows && self.pending.is_empty() && self.body.takes_back(to)
    }

    /// The target went back to `to`: the draft with it, from where it stands or, where that is too
    /// deep, from `mark`. `false`, and the draft starts over at its next prompt call, where neither
    /// reaches.
    pub fn go_back(&mut self, mark: Option<&DraftMark>, to: u32) -> Result<bool, GpuError> {
        self.ahead = None;
        if self.takes_back(to) {
            self.on_card(|_, body| body.cut(to))?;
            return Ok(true);
        }
        self.pending.clear();
        self.follows = false;
        if let Some(mark) = mark.filter(|m| m.returns(to)) {
            self.on_card(|gpu, body| body.go_back(gpu, mark, to))?;
            self.follows = true;
        }
        Ok(self.follows)
    }

    /// Whether the draft holds every position the target ran before `pos`,
    /// the target's position: it can propose there with no prompt call first.
    #[must_use]
    pub fn follows(&self, pos: u32) -> bool {
        self.follows && self.committed() == pos
    }

    /// Whether the draft proposes at `pos`, the target's position: it follows the target there and holds
    /// every row a block reads. One started over past position 0 on a call shorter than its window holds
    /// fewer until the steps have fed it the rest.
    #[must_use]
    pub fn proposes(&self, pos: u32) -> bool {
        self.follows(pos) && self.pending.is_empty() && self.body.sees_window()
    }

    /// The context rows a block reads where the draft stands ([`DsparkBody::context_rows`]).
    #[must_use]
    pub fn context_rows(&self) -> usize {
        self.body.context_rows()
    }

    /// Refused unless the draft holds every position before `pos`, the
    /// target's.
    fn following(&self, pos: u32) -> Result<(), SessionError> {
        if self.follows(pos) {
            return Ok(());
        }
        Err(SessionError::Refused(format!(
            "{WHAT}: the draft {} {} positions, the target stands at {pos}",
            if self.follows {
                "has"
            } else {
                "was left behind at"
            },
            self.committed()
        )))
    }

    /// The path a prompt's rows take into the draft, and the most rows one append of it holds ([`DsparkBody::append_path`]).
    #[must_use]
    pub fn append_path(&self) -> (&'static str, usize) {
        self.body.append_path()
    }

    /// The card the draft runs on.
    #[must_use]
    pub fn card(&self) -> &'static str {
        self.card
    }

    /// The device the draft runs on, as this process's census names it.
    pub fn device(&self) -> Result<DeviceId, GpuError> {
        self.gpu.device_id()
    }

    /// `(free, total)` device bytes of the draft's card.
    pub fn mem_info(&mut self) -> Result<(usize, usize), GpuError> {
        self.on_card(|gpu, _| gpu.mem_info())
    }

    /// Positions appended so far.
    #[must_use]
    pub fn committed(&self) -> u32 {
        self.body.committed()
    }

    /// The draft's window, from its file: the trailing positions of a prompt
    /// whose rows it keeps, `None` for the whole context.
    #[must_use]
    pub fn window(&self) -> Option<usize> {
        self.shape.window
    }

    /// Commit the positions before `to` without their rows, the queued ones
    /// appended first: a batched prompt hands over only the rows the draft's
    /// window keeps. A skip past appended rows starts the draft's context
    /// over at `to` ([`DsparkBody::skip`]): a prompt call the server cut at a
    /// mark feeds the rows before it, then the last window of the rest.
    fn skip_to(&mut self, to: u32) -> Result<(), GpuError> {
        if to > self.body.committed() + (self.pending.len() / self.width) as u32 {
            self.flush()?;
            self.on_card(|gpu, body| body.skip(gpu, to))?;
        }
        Ok(())
    }

    /// `f` under the draft's context, the target's bound again after it.
    fn on_card<T>(
        &mut self,
        f: impl FnOnce(&Gpu, &mut DsparkBody<L>) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        self.gpu.context().bind_to_thread()?;
        let r = f(&self.gpu, &mut self.body);
        self.target.bind_to_thread()?;
        r
    }

    /// Forget the sequence.
    fn reset(&mut self) -> Result<(), GpuError> {
        self.pending.clear();
        self.ahead = None;
        self.on_card(|gpu, body| body.reset(gpu))
    }

    /// Queue a fed position's row; a whole group is appended at once, through
    /// its captured graph. [`CardDspark::flush`] appends the rest.
    fn feed(&mut self, row: &[f32]) -> Result<(), GpuError> {
        self.pending.extend_from_slice(row);
        if self.pending.len() == L::APPEND_GROUP * self.width {
            self.flush()?;
        }
        Ok(())
    }

    /// Append the rows a prompt call hands over: as many at once as the layers take, or queued a group at a time where they
    /// take no more ([`DsparkBody::appends_wide`]).
    fn feed_rows(&mut self, rows: &[f32]) -> Result<(), GpuError> {
        let width = self.width;
        if !self.body.appends_wide() {
            return rows.chunks_exact(width).try_for_each(|row| self.feed(row));
        }
        self.flush()?;
        self.on_card(|gpu, body| {
            let mut rest = rows;
            while !rest.is_empty() {
                let (now, later) = rest.split_at(body.next_append(rest.len() / width) * width);
                let first = body.committed();
                body.append_as(gpu, first, now)?;
                rest = later;
            }
            Ok(())
        })
    }

    /// Append the queued fed positions.
    fn flush(&mut self) -> Result<(), GpuError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let rows = std::mem::take(&mut self.pending);
        let r = self.append(&rows);
        self.pending = rows;
        self.pending.clear();
        r
    }

    /// Append the tapped rows of the next committed positions (whole rows), a group at a time.
    fn append(&mut self, rows: &[f32]) -> Result<(), GpuError> {
        let group = L::APPEND_GROUP * self.width;
        self.on_card(|gpu, body| {
            rows.chunks(group).try_for_each(|rows| {
                let first = body.committed();
                body.append_as(gpu, first, rows).map(|_| ())
            })
        })
    }

    /// The last block's head. Blocking; gate use.
    pub fn head_to_host(&mut self) -> Result<HeadRead, GpuError> {
        self.on_card(|gpu, body| {
            let m = body.head_rows();
            let head = body.head();
            Ok(HeadRead {
                normed: head.normed_to_host(gpu.stream(), m)?,
                logits: head.logits(gpu.stream(), m)?,
                ids: body.scored_ids(gpu)?,
                rows: m,
            })
        })
    }

    /// The draft card's fault word, read after the last append: raised is
    /// the draft's `GpuError::Fault`.
    pub fn check_fault(&mut self) -> Result<(), GpuError> {
        match self.on_card(|gpu, _| gpu.fault())? {
            None => Ok(()),
            Some(fault) => Err(GpuError::fault(WHAT, fault)),
        }
    }
}

/// A block's head on the host ([`CardDspark::head_to_host`]).
pub struct HeadRead {
    /// Its normed input rows, token-major, `hidden` each.
    pub normed: Vec<f32>,
    /// Its projection's logits, `logits[v * rows + c]`.
    pub logits: Vec<f32>,
    /// The id of each `v`.
    pub ids: Vec<u32>,
    /// The block rows it ran over ([`DsparkBody::head_rows`]).
    pub rows: usize,
}

/// A proposal of up to the target's verify rows less one: the ids of the
/// block the layers hold.
impl<B, L> Draft<Session<B>> for CardDspark<L>
where
    B: ChainBody,
    Session<B>: TappedPrompt<Error = SessionError>,
    L: DraftLayers,
{
    const WIDTH: usize = <Session<B> as Verify>::MAX_ROWS - 1;
    const TAPS: TapNeed = TapNeed::Layers;

    fn widest(&self) -> usize {
        self.verify_rows - 1
    }

    /// The draft reset, then [`CardDspark::feed_call`].
    fn prompt(&mut self, t: &mut Session<B>, ids: &[u32]) -> Result<u32, SessionError> {
        self.restart()?;
        self.feed_call(t, ids)
    }

    fn begin(&mut self, _t: &Session<B>, _prompt: &[u32], _first: u32) -> Result<(), SessionError> {
        Ok(())
    }

    /// The draft's ids after `last`, the token at its committed position,
    /// which must be the target's.
    fn propose(
        &mut self,
        t: &mut Session<B>,
        last: u32,
        out: &mut [u32],
    ) -> Result<usize, SessionError> {
        self.propose_with(t, last, out, &mut [])
    }

    /// [`Draft::propose`] with each id's probability under the draft.
    fn propose_p(
        &mut self,
        t: &mut Session<B>,
        last: u32,
        out: &mut [u32],
        p: &mut [f32],
    ) -> Result<usize, SessionError> {
        self.propose_with(t, last, out, p)
    }

    /// The launched verify's first rows, one append's at most, appended behind it before the host knows which of them are kept:
    /// the card then has the draft's append to run while the host reads the ids and picks. [`Draft::accept`] cuts the rows
    /// not kept, or appends the kept ones past them. Only where the target hands its rows over on this card and the layers
    /// can cut that far; else the append waits for `accept`.
    fn launched(&mut self, t: &mut Session<B>, rows: usize) -> Result<(), SessionError> {
        self.ahead = None;
        let ahead = rows.min(L::APPEND_GROUP);
        if self.runs_ahead(ahead) && self.append_taps(t, 0..ahead)? {
            self.ahead = Some(ahead);
        }
        Ok(())
    }

    /// The kept rows' taps appended, read before the rest is taken back; where the verify's first rows were appended behind
    /// it ([`Draft::launched`]), those not kept cut, or the kept ones past them appended.
    fn accept(
        &mut self,
        t: &mut Session<B>,
        rows: &[u32],
        _out: &[u32],
        accepted: usize,
    ) -> Result<(), SessionError> {
        self.reach.took(&rows[..accepted.min(rows.len())]);
        if accepted > rows.len() {
            return Err(SessionError::Refused(format!(
                "{WHAT}: {accepted} rows kept of {}",
                rows.len()
            )));
        }
        let held = self.ahead.take().unwrap_or(0);
        if let Some(past) = held.checked_sub(accepted) {
            let to = self.committed() - past as u32;
            return Ok(self.on_card(|_, body| body.cut(to))?);
        }
        if self.append_taps(t, held..accepted)? {
            return Ok(());
        }
        let rows = t.taps(accepted)?;
        Ok(self.append(&rows[held * self.width..])?)
    }

    /// The step's one row appended: the tap of `last`'s position.
    fn stepped(&mut self, t: &mut Session<B>, last: u32, _next: u32) -> Result<(), SessionError> {
        self.reach.took(&[last]);
        let pos = t.pos().checked_sub(1).ok_or_else(|| {
            SessionError::Refused(format!("{WHAT}: a step that left the target at 0"))
        })?;
        if !self.follows(pos) {
            return Err(SessionError::Refused(format!(
                "{WHAT}: a step at position {pos}, and the draft {} {} positions",
                if self.follows {
                    "has"
                } else {
                    "was left behind at"
                },
                self.committed()
            )));
        }
        let row = t.taps(1)?;
        Ok(self.append(row)?)
    }
}

impl<L: DraftLayers> CardDspark<L> {
    /// The tapped rows `rows` of the target's last pass appended where they lie, a group at a time; `false`, and nothing done,
    /// for a target on another card or one that hands them over through the host.
    fn append_taps<B: ChainBody>(
        &mut self,
        t: &mut Session<B>,
        rows: Range<usize>,
    ) -> Result<bool, SessionError> {
        if self.gpu.context().cu_ctx() != self.target.cu_ctx() {
            return Ok(false);
        }
        for at in rows.clone().step_by(L::APPEND_GROUP) {
            let end = rows.end.min(at + L::APPEND_GROUP);
            let Some(taps) = B::card_taps(t.model_mut(), end)? else {
                return Ok(false);
            };
            self.on_card(|gpu, body| {
                let first = body.committed();
                body.append_card(gpu, first, taps.past(at)?).map(|_| ())
            })?;
        }
        Ok(true)
    }

    /// Whether `rows` rows can be appended before it is known which are kept: at least the first is, and the layers take back
    /// every one after it.
    fn runs_ahead(&self, rows: usize) -> bool {
        self.follows && self.pending.is_empty() && self.body.runs_ahead(rows)
    }

    /// [`Draft::propose`] and [`Draft::propose_p`]: the proposal the target's
    /// verify holds, `p` empty for no probabilities. The target's next
    /// residency boundary is made under the block, in the target's context,
    /// when one is due ([`bloomery_gpu::GpuModel::boundary_under_draft`]): the block reads
    /// the draft's own weights alone.
    fn propose_with<B>(
        &mut self,
        t: &mut Session<B>,
        last: u32,
        out: &mut [u32],
        p: &mut [f32],
    ) -> Result<usize, SessionError>
    where
        B: ChainBody,
        Session<B>: Verify,
    {
        self.following(t.pos())?;
        let width = self.shape.width(self.verify_rows);
        let pos = self.body.committed();
        let room = |have: usize| {
            SessionError::Refused(format!(
                "{WHAT}: a proposal of {width} ids with room for {have}"
            ))
        };
        let (out_len, p_len) = (out.len(), p.len());
        let out = out.get_mut(..width).ok_or_else(|| room(out_len))?;
        let p = if p_len == 0 {
            p
        } else {
            p.get_mut(..width).ok_or_else(|| room(p_len))?
        };
        self.body.set_rows(self.reach.pick());
        let writes = self.reach.writes();
        let target = Arc::clone(&self.target);
        t.model().gpu().round_mark(Mark::Block)?;
        let n = self.on_card(|gpu, body| {
            writes
                .into_iter()
                .try_for_each(|w| body.write_list(gpu, w))?;
            body.propose_as_under(gpu, pos, last, width, out, p, || {
                t.model().gpu().round_mark(Mark::Queued)?;
                target.bind_to_thread()?;
                let made = t.model_mut().boundary_under_draft();
                gpu.context().bind_to_thread()?;
                made
            })
        })?;
        t.model().gpu().round_mark(Mark::Drafted)?;
        Ok(before(&out[..n], &self.barred))
    }
}

/// How many of `ids` stand before the first of `barred`.
fn before(ids: &[u32], barred: &[u32]) -> usize {
    let at = ids.iter().position(|id| barred.contains(id));
    at.unwrap_or(ids.len())
}

#[cfg(test)]
mod tests {
    use runtime::dspark::{Context, DraftVocab, DsparkShape, HeadKind};

    use super::{before, refuse_proposal};
    use crate::SessionError;

    /// A proposal ends before an id its target refuses, whole where it holds none. Mutant: the id itself kept.
    #[test]
    fn a_proposal_ends_before_a_barred_id() {
        for (ids, n) in [
            (&[5, 6, 7][..], 3),
            (&[5, 9, 7], 1),
            (&[8, 5, 9], 0),
            (&[], 0),
        ] {
            assert_eq!(before(ids, &[8, 9]), n, "{ids:?}");
        }
        assert_eq!(before(&[8, 9], &[]), 2);
    }

    /// A selector draft's geometry (DFlash-2's): `block` rows run whole, row 0 the anchor, the ids drafted from row 1.
    fn selector(block: usize) -> DsparkShape {
        DsparkShape {
            block,
            row0_drafts: false,
            taps: vec![1, 2],
            hidden: 64,
            context: Context::Fc,
            vocab: DraftVocab::Full { n: 64 },
            mask_id: 0,
            window: None,
            head: HeadKind::Selector {
                rank: 256,
                top_k: 4,
            },
        }
    }

    /// The refusal's text, or `None` where the draft is accepted.
    fn refused(shape: &DsparkShape, verify: usize, block: usize, head: usize) -> Option<String> {
        match refuse_proposal(shape, verify, block, head) {
            Ok(()) => None,
            Err(SessionError::Refused(why)) => Some(why),
            Err(other) => panic!("a refusal by name, got {other:?}"),
        }
    }

    /// A target that verifies 8 rows takes a proposal of 7 ids from block row 1, so the head must read all 8 rows
    /// of the block: a head built for fewer is refused at construction, naming the rows it reads, where the first
    /// proposal used to be the one that refused.
    #[test]
    fn a_head_that_stops_before_the_proposals_last_id_is_refused_at_construction() {
        let shape = selector(8);
        assert_eq!(refused(&shape, 8, 8, 8), None);
        assert_eq!(
            refused(&shape, 8, 16, 16),
            None,
            "head rows past the block's"
        );
        for head in [7, 4, 1] {
            let why = refused(&shape, 8, 8, head).unwrap_or_else(|| panic!("head rows {head}"));
            assert!(
                why.contains("a proposal of 7 ids from block row 1")
                    && why.contains(&format!("the draft's head reads {head} rows")),
                "head rows {head}: {why}"
            );
        }
    }

    /// The two checks `CardDspark::new` made before stay: a verify with no room for an id, and a block wider than the
    /// layers hold, each refused by name.
    #[test]
    fn the_layers_rows_and_the_verifys_room_are_still_refused() {
        let shape = selector(8);
        let why = refused(&shape, 1, 8, 8).expect("a verify of one row holds no proposal");
        assert!(why.contains("a proposal of 0 ids"), "{why}");
        let why = refused(&shape, 8, 4, 4).expect("a block of 8 rows on layers of 4");
        assert!(why.contains("needs 1..=4"), "{why}");
    }
}
