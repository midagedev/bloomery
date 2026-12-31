//! The drafts of a hybrid seat, behind the object the seat holds ([`SeatDraft`]), so the common
//! seat serves them without a branch per family and routes its prompt calls, steps and passes
//! through the one it opened. The in-file MTP draft is one resident sequence's window
//! ([`SlotDrafts`]), which a family names ([`super::hybrid::Family::mtp`]) and `BLOOMERY_DRAFT=mtp`
//! opens. The lookup draft ([`LookupDraft`]) proposes from the sequence's own ids and needs of the
//! family its verify alone (`BLOOMERY_DRAFT=lookup`, [`super::hybrid::Family::DRAFT_WORDS`]). A
//! block draft ([`BlockDraft`]) is a checkpoint of its own beside the target ([`DraftFile`], the
//! flag `--draft-model`), which reads what the target's last pass left on the card and proposes a
//! block of ids with a confidence each.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use app::{Keep, Prompt, Session};
use bloomery_gpu::GpuModel;
use bloomery_gpu::model::{ChainBody, Rollback, Rows, Slots};
use bloomery_gpu_gates::GateError;
use bloomery_gpu_gates::bind::call_token;
use bloomery_gpu_gates::record::{self, Record};
use model::placement::workstation::BlockDraftBytes;
use runtime::prompt::CallEnd;
use runtime::stores::PASS_ROWS;
use runtime::width::{Choosing, Chosen, Mode as WidthMode, Rule, Seed, Wall};
use runtime::{
    Argmax, Draft, Drawn, Speculative, TapNeed, Target as _, Verify, Want, Widths, Window,
};
use serve::{DraftProps, Drafted, EngineProps, Sampler};

use app::mtp::MtpBody;

use super::drafted::{
    HistoryDrafts, SampleRow, SlotDrafts, Taking, drafted, pass_in_turn, print_widths, reads_best,
    serves_widths,
};
use crate::quiet::Quiet;

/// The draft of the seat's one sequence, driven through the session `s` the seat holds.
pub trait SeatDraft<B: ChainBody> {
    /// Whether the draft is running (not turned off).
    fn drafts(&self) -> bool;

    /// The ids a window proposes.
    fn width(&self) -> u64;

    /// `p` with `/props`' draft: for the in-file MTP draft (the default) the target's file at
    /// `path`, whose next-token layer it is.
    fn props(&self, mut p: EngineProps, path: &Path) -> EngineProps {
        p.draft = Some(DraftProps {
            model: path.file_name().map_or_else(
                || path.display().to_string(),
                |n| n.to_string_lossy().into_owned(),
            ),
            n_max: Some(self.width()),
            kind: Some("mtp".to_owned()),
            path: Some(path.display().to_string()),
            device: None,
        });
        p
    }

    /// Whether a request that reads its rows (it samples) drafts too
    /// ([`SeatDraft::pass_sampled`]); `false` sends it through plain steps. The default is false:
    /// a draft that verifies greedy requests only.
    fn drafts_sampled(&self) -> bool {
        false
    }

    /// Whether a bounded answer's last ids are stepped, not passed
    /// (`serve::Engine::steps_answer_tail`). The default is false.
    fn steps_answer_tail(&self) -> bool {
        false
    }

    /// The ids an answer ends on (`bloomery_gpu_gates::bind::Seat::answer_ends`), for a draft that
    /// takes its windows' rows itself. The default is a draft whose windows the session takes: the
    /// seat tells that one.
    fn answer_ends(&mut self, ids: &[u32]) {
        let _ = ids;
    }

    /// The prompt call of `ids`, the draft's store walked over its units, the target's head run
    /// when `end` reads it.
    fn prompt_call(
        &mut self,
        s: &mut Session<B>,
        ids: &[u32],
        end: CallEnd,
    ) -> Result<u32, GateError>;

    /// Whether a prompt with images may run beside the draft, whose store that call does not walk
    /// ([`SeatDraft::media_prompted`] follows it). The default is false: the seat refuses it.
    fn takes_media(&self) -> bool {
        false
    }

    /// A prompt with images ran on the sequence, the draft's store left as it was: the draft
    /// proposes nothing on this sequence until its reset.
    fn media_prompted(&mut self) {}

    /// A saved state was put back on the sequence, with the draft's store where the state carries it: a
    /// draft whose store it does not carry starts over ([`super::hybrid::Family::DRAFT_IN_STATE`]).
    fn resumed(&mut self) {}

    /// One plain step, told to the draft.
    fn step(&mut self, s: &mut Session<B>, last: u32) -> Result<u32, GateError>;

    /// [`SeatDraft::step`] with the target's logits row of the step into `row`.
    fn step_row(
        &mut self,
        s: &mut Session<B>,
        last: u32,
        row: &mut [f32],
    ) -> Result<u32, GateError>;

    /// One window's pass: the draft's proposal verified behind `last`, the kept ids into `out`.
    fn pass(
        &mut self,
        s: &mut Session<B>,
        last: u32,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError>;

    /// The most positions one pass runs.
    fn pass_rows(&self, s: &Session<B>) -> usize;

    /// [`SeatDraft::pass`] of a request that samples: each kept id its draw from its verified row.
    #[allow(
        clippy::too_many_arguments,
        reason = "the sampled pass's operands, as `Seat::pass_sampled` names them"
    )]
    fn pass_sampled(
        &mut self,
        s: &mut Session<B>,
        last: u32,
        history: &mut Vec<u32>,
        sampler: &mut Sampler,
        best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError>;

    /// The session's reset, the draft started over with it.
    fn reset(&mut self, s: &mut Session<B>) -> Result<(), GateError>;

    /// The session's cut to `pos`, which [`SeatDraft::keep`] granted: the draft's store stays
    /// through the entry at `pos`, and the next prompt call, from `pos` over the id that entry was
    /// written for, joins the draft to it. A cut to 0 is the session's reset
    /// ([`SlotDrafts::cut_through`], the rule's one owner).
    fn cut(&mut self, s: &mut Session<B>, pos: u32) -> Result<(), GateError>;

    /// The longest prefix of at most `n` positions a cut keeps (`body` the target's rule), and the
    /// rule that kept less: one position less than the target's rule grants where the cut moves
    /// the position ([`SlotDrafts::keep_through`]).
    fn keep(
        &self,
        s: &Session<B>,
        n: usize,
        body: &dyn Fn(usize) -> (usize, Option<String>),
    ) -> (usize, Option<String>);

    /// The draft's record printed.
    fn close(&mut self);
}

impl<B, const M: usize> SeatDraft<B> for SlotDrafts<B, M>
where
    B: MtpBody + Slots,
    B::Seq: 'static,
    runtime::Window<M>: runtime::Widths,
{
    fn drafts(&self) -> bool {
        SlotDrafts::drafts(self)
    }

    fn width(&self) -> u64 {
        <B as MtpBody>::WIDTH as u64
    }

    /// A running draft drafts a request that samples too ([`SlotDrafts::pass_sampled`]).
    fn drafts_sampled(&self) -> bool {
        SlotDrafts::drafts(self)
    }

    fn prompt_call(
        &mut self,
        s: &mut Session<B>,
        ids: &[u32],
        end: CallEnd,
    ) -> Result<u32, GateError> {
        let sel = s.selected();
        SlotDrafts::prompt_call(self, s, sel, ids, end)
    }

    fn step(&mut self, s: &mut Session<B>, last: u32) -> Result<u32, GateError> {
        let sel = s.selected();
        SlotDrafts::step(self, s, sel, last)
    }

    fn step_row(
        &mut self,
        s: &mut Session<B>,
        last: u32,
        row: &mut [f32],
    ) -> Result<u32, GateError> {
        let sel = s.selected();
        self.step_with_row(s, sel, last, row)
    }

    fn pass(
        &mut self,
        s: &mut Session<B>,
        last: u32,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError> {
        let sel = s.selected();
        SlotDrafts::pass(self, s, sel, last, out)
    }

    fn pass_rows(&self, s: &Session<B>) -> usize {
        SlotDrafts::pass_rows(self, s.selected())
    }

    fn pass_sampled(
        &mut self,
        s: &mut Session<B>,
        last: u32,
        history: &mut Vec<u32>,
        sampler: &mut Sampler,
        best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError> {
        let sel = s.selected();
        SlotDrafts::pass_sampled(self, s, sel, last, history, sampler, best, out)
    }

    fn reset(&mut self, s: &mut Session<B>) -> Result<(), GateError> {
        let sel = s.selected();
        SlotDrafts::reset(self, s, sel)
    }

    fn cut(&mut self, s: &mut Session<B>, pos: u32) -> Result<(), GateError> {
        let sel = s.selected();
        self.cut_through(s, sel, pos)
    }

    fn keep(
        &self,
        s: &Session<B>,
        n: usize,
        body: &dyn Fn(usize) -> (usize, Option<String>),
    ) -> (usize, Option<String>) {
        self.keep_through(s, n, body)
    }

    fn close(&mut self) {
        SlotDrafts::close(self);
    }
}

/// `sampler`'s id after the plain step `s` just ran, whose argmax is `argmax`: that one unread where
/// the draw takes it, else drawn from the step's row, read whole. Refused by name for a row that
/// holds a NaN.
pub(super) fn draw_stepped<B: ChainBody>(
    s: &Session<B>,
    argmax: u32,
    history: &[u32],
    sampler: &mut Sampler,
) -> Result<u32, GateError> {
    if sampler.take_argmax(argmax) {
        return Ok(argmax);
    }
    let mut row = vec![0.0; s.model().n_vocab()?];
    s.model()
        .logits_into(&mut row)
        .map_err(|e| format!("logits of the step: {e}"))?;
    if let Some(i) = row.iter().position(|v| v.is_nan()) {
        return Err(format!("the step's logit {i} is NaN").into());
    }
    Ok(sampler.sample_whole(&row, history))
}

/// The lookup draft of the seat's one sequence ([`HistoryDrafts::lookup`]): it proposes the id that
/// followed the last ids' earlier occurrence in the prompt and the answer, and the target verifies
/// it beside the last id. It holds no device state: a cut keeps its context below the position, and
/// a reset starts it over. A sequence whose ids it was not given (an image prompt, a state put
/// back) runs plain steps until the next reset or prompt from position 0.
pub(super) struct LookupDraft<B: ChainBody> {
    drafts: HistoryDrafts<Session<B>>,
    /// The sequence holds positions the context was not given.
    blind: bool,
}

impl<B> LookupDraft<B>
where
    B: Prompt + Keep + Rows + Rollback + Slots,
    B::Seq: 'static,
{
    /// The draft over `s`'s one sequence behind the width chooser `width`, the verify of every
    /// width it runs captured. Load-time.
    pub(super) fn open(s: &mut Session<B>, width: WidthMode) -> Result<Self, GateError> {
        Ok(LookupDraft {
            drafts: HistoryDrafts::lookup(s, 1, width, &mut Quiet, None)?,
            blind: false,
        })
    }
}

impl<B> SeatDraft<B> for LookupDraft<B>
where
    B: Prompt + Keep + Rows + Rollback + Slots,
    B::Seq: 'static,
{
    fn drafts(&self) -> bool {
        !self.blind
    }

    fn width(&self) -> u64 {
        self.drafts.rows() as u64 - 1
    }

    /// The history draft's own ([`HistoryDrafts::props`]).
    fn props(&self, p: EngineProps, _path: &Path) -> EngineProps {
        self.drafts.props(p)
    }

    /// A window's rows keep their logits, so a request that samples draws each from its row.
    fn drafts_sampled(&self) -> bool {
        self.drafts.takes_sampled()
    }

    /// Declared: a window's rows are the step's arm, a prompt call's the batch's
    /// (`serve::Engine::steps_answer_tail` names the fact).
    fn steps_answer_tail(&self) -> bool {
        true
    }

    fn prompt_call(
        &mut self,
        s: &mut Session<B>,
        ids: &[u32],
        end: CallEnd,
    ) -> Result<u32, GateError> {
        let sel = s.selected();
        if s.pos() == 0 {
            self.blind = false;
        }
        if self.blind {
            return call_token(end, s.prompt_call(ids, end)?);
        }
        self.drafts
            .prompt_call(s, sel, ids, |s| call_token(end, s.prompt_call(ids, end)?))
    }

    fn takes_media(&self) -> bool {
        true
    }

    fn media_prompted(&mut self) {
        self.blind = true;
    }

    fn resumed(&mut self) {
        self.blind = true;
    }

    fn step(&mut self, s: &mut Session<B>, last: u32) -> Result<u32, GateError> {
        let next = s.step(last, Want::Argmax)?.argmax();
        if !self.blind {
            self.drafts.stepped(s, s.selected(), last, next)?;
        }
        Ok(next)
    }

    fn step_row(
        &mut self,
        s: &mut Session<B>,
        last: u32,
        row: &mut [f32],
    ) -> Result<u32, GateError> {
        let next = s.step(last, Want::Argmax)?.argmax();
        s.model()
            .logits_into(row)
            .map_err(|e| format!("logits of the step: {e}"))?;
        if !self.blind {
            self.drafts.stepped(s, s.selected(), last, next)?;
        }
        Ok(next)
    }

    fn pass(
        &mut self,
        s: &mut Session<B>,
        last: u32,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError> {
        if self.blind {
            out.push(self.step(s, last)?);
            return Ok(Drafted::default());
        }
        let sel = s.selected();
        self.drafts.pass(s, sel, last, Taking::Argmax, out)
    }

    fn pass_rows(&self, _s: &Session<B>) -> usize {
        self.drafts.rows()
    }

    /// On a sequence the draft does not follow (an image prompt's, a resumed one's), one step and
    /// the draw from its row: the server reads [`SeatDraft::drafts_sampled`] once, before any prompt.
    fn pass_sampled(
        &mut self,
        s: &mut Session<B>,
        last: u32,
        history: &mut Vec<u32>,
        sampler: &mut Sampler,
        best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError> {
        if self.blind {
            let argmax = SeatDraft::step(self, s, last)?;
            out.push(draw_stepped(s, argmax, history, sampler)?);
            return Ok(Drafted::default());
        }
        let (sel, from) = (s.selected(), history.len());
        let mut draw = SampleRow { sampler, history };
        let take = Taking::Drawn(&mut draw, reads_best(best));
        let d = self.drafts.pass(s, sel, last, take, out);
        history.truncate(from);
        d
    }

    fn reset(&mut self, s: &mut Session<B>) -> Result<(), GateError> {
        s.reset()?;
        self.blind = false;
        self.drafts.forget(s.selected())
    }

    /// The session's cut: the next call keeps the context below the position it stands at.
    fn cut(&mut self, s: &mut Session<B>, pos: u32) -> Result<(), GateError> {
        Ok(s.cut(pos)?)
    }

    /// The target's rule: the draft holds nothing of a position.
    fn keep(
        &self,
        _s: &Session<B>,
        n: usize,
        body: &dyn Fn(usize) -> (usize, Option<String>),
    ) -> (usize, Option<String>) {
        body(n)
    }

    fn close(&mut self) {
        self.drafts.close();
    }
}

/// A block draft's checkpoint, opened and held to its target before the plan
/// ([`super::hybrid::Family::block_draft`]).
pub trait DraftFile<B: ChainBody>: Send {
    /// What the draft takes beside the plan's own tensors, from the file's header.
    fn room(&self) -> BlockDraftBytes;

    /// Makes what a block reads of the body: asked of the loaded model `m` before its first
    /// capture.
    fn arm(&self, m: &mut GpuModel<B>) -> Result<(), GateError>;

    /// The draft on the card beside the session `s`, behind the width chooser `width`.
    fn open(
        self: Box<Self>,
        s: &mut Session<B>,
        width: WidthMode,
    ) -> Result<Box<dyn SeatDraft<B>>, GateError>;
}

/// What `/props` and the start's line say of a block draft.
pub(super) struct BlockName {
    /// The draft's kind, as `engine.draft.kind` spells it.
    pub kind: &'static str,
    /// The file it was read from; its folder is the draft's name.
    pub file: PathBuf,
}

/// The verifies of one count of rows over a request.
#[derive(Clone, Copy, Default)]
struct Ran {
    windows: u64,
    kept: u64,
    wall: Duration,
}

/// The draft `D` with its rounds counted and timed for the `draft rounds` record
/// ([`record::DRAFT_ROUNDS`]): a block from its call to its ids, a verify from there to its kept
/// count. The draft's own answers are untouched.
struct Rounds<D> {
    draft: D,
    blocks: u64,
    drafting: Duration,
    /// The last block's end, until its verify's accept.
    proposed: Option<Instant>,
    /// By the ids a verify ran, one first.
    ran: Vec<Ran>,
    /// The verifies by the rows they kept, one first.
    kept_rows: Vec<u64>,
}

impl<D> Rounds<D> {
    fn new(draft: D) -> Rounds<D> {
        Rounds {
            draft,
            blocks: 0,
            drafting: Duration::ZERO,
            proposed: None,
            ran: Vec::new(),
            kept_rows: Vec::new(),
        }
    }

    /// The record of the rounds since the last one; nothing for a request that drafted none.
    fn print(&mut self) {
        let (blocks, ran) = (self.blocks, std::mem::take(&mut self.ran));
        let ms = |wall: Duration, n: u64| wall.as_secs_f64() * 1e3 / n as f64;
        let drafting = std::mem::take(&mut self.drafting);
        let kept_rows = std::mem::take(&mut self.kept_rows);
        (self.blocks, self.proposed) = (0, None);
        if blocks == 0 {
            return;
        }
        Record::new(&record::DRAFT_ROUNDS)
            .u("blocks", blocks)
            .f("draft_ms", ms(drafting, blocks))
            .csv("windows", ran.iter().map(|r| r.windows))
            .csv("kept", ran.iter().map(|r| r.kept))
            .csv(
                "verify_ms",
                ran.iter().map(|r| match r.windows {
                    0 => "-".to_owned(),
                    n => format!("{:.2}", ms(r.wall, n)),
                }),
            )
            .csv("kept_rows", kept_rows)
            .eprint();
    }

    /// `block`'s ids, timed.
    fn timed<E>(&mut self, block: impl FnOnce(&mut D) -> Result<usize, E>) -> Result<usize, E> {
        let t = Instant::now();
        let n = block(&mut self.draft)?;
        let end = Instant::now();
        self.blocks += 1;
        self.drafting += end - t;
        self.proposed = Some(end);
        Ok(n)
    }
}

impl<T: Verify, D: Draft<T>> Draft<T> for Rounds<D> {
    const WIDTH: usize = D::WIDTH;
    const TAPS: TapNeed = D::TAPS;
    const CHAIN: bool = D::CHAIN;

    fn widest(&self) -> usize {
        self.draft.widest()
    }

    fn prompt(&mut self, t: &mut T, ids: &[u32]) -> Result<u32, T::Error> {
        self.draft.prompt(t, ids)
    }

    fn begin(&mut self, t: &T, prompt: &[u32], first: u32) -> Result<(), T::Error> {
        self.draft.begin(t, prompt, first)
    }

    fn propose(&mut self, t: &mut T, last: u32, out: &mut [u32]) -> Result<usize, T::Error> {
        self.timed(|d| d.propose(t, last, out))
    }

    fn propose_p(
        &mut self,
        t: &mut T,
        last: u32,
        out: &mut [u32],
        p: &mut [f32],
    ) -> Result<usize, T::Error> {
        self.timed(|d| d.propose_p(t, last, out, p))
    }

    fn unproposed(&mut self) {
        self.proposed = None;
        self.draft.unproposed();
    }

    fn launched(&mut self, t: &mut T, rows: usize) -> Result<(), T::Error> {
        self.draft.launched(t, rows)
    }

    fn accept(
        &mut self,
        t: &mut T,
        rows: &[u32],
        out: &[u32],
        accepted: usize,
    ) -> Result<(), T::Error> {
        if let Some(at) = self.proposed.take()
            && let Some(i) = rows.len().checked_sub(2)
        {
            if self.ran.len() <= i {
                self.ran.resize(i + 1, Ran::default());
            }
            let ran = &mut self.ran[i];
            ran.windows += 1;
            ran.kept += accepted as u64;
            ran.wall += at.elapsed();
            let i = accepted.saturating_sub(1);
            if self.kept_rows.len() <= i {
                self.kept_rows.resize(i + 1, 0);
            }
            self.kept_rows[i] += 1;
        }
        self.draft.accept(t, rows, out, accepted)
    }

    fn stepped(&mut self, t: &mut T, last: u32, next: u32) -> Result<(), T::Error> {
        self.draft.stepped(t, last, next)
    }

    fn held(&mut self, t: &mut T, last: u32, next: u32) -> Result<(), T::Error> {
        self.draft.held(t, last, next)
    }

    fn before_plain(&mut self, t: &mut T, last: u32) -> Result<(), T::Error> {
        self.draft.before_plain(t, last)
    }
}

/// A block draft `D` of the seat's one sequence behind its width chooser, a window of `M` rows. The
/// draft holds nothing of its own between windows: what a block reads is the target's last pass's
/// (a prompt call's, an image prompt's too, a step's or a verify's), so a prompt, a step, a cut and
/// a reset are the target's alone and tell the draft nothing.
pub(super) struct BlockDraft<D, const M: usize> {
    spec: Speculative<Choosing<Rounds<D>>, M>,
    name: BlockName,
}

impl<D, const M: usize> BlockDraft<D, M> {
    /// `draft` over `s`'s one sequence behind the width chooser `width`, the verify of every width
    /// captured. The first request's passes read the plain step and start the verify widths' costs
    /// on `seed`'s line, so a short first answer pays no rotation through the widths; a window the
    /// draft doubts from its first id runs the plain step. Load-time.
    pub(super) fn open<B>(
        s: &mut Session<B>,
        draft: D,
        (width, seed): (WidthMode, Seed),
        name: BlockName,
    ) -> Result<Self, GateError>
    where
        B: Prompt + Keep + Rows + Rollback,
        D: Draft<Session<B>>,
        Window<M>: Widths,
    {
        serves_widths();
        record::require(record::groups::drafted::ROUNDS, "hybrid_draft::BlockDraft");
        let draft = Rounds::new(draft);
        let rule = Rule {
            seed: Some(seed),
            cut_to_step: true,
            follow_step: true,
            ..Rule::DEFAULT
        };
        let choosing =
            Chosen::<Session<B>>::choosing_by(draft, width, rule, Wall::new())?.on_window::<M>()?;
        Ok(BlockDraft {
            spec: s.with_draft::<_, M>(choosing, &mut Quiet)?,
            name,
        })
    }

    /// A call that is no window moves the sequence: the records of the request before are printed
    /// and the chooser's pass in flight dropped, so no wall that holds the call is read as a pass.
    pub(super) fn moved(&mut self) {
        print_widths(&mut self.spec);
        let choosing = self.spec.draft_mut();
        choosing.forget_pass();
        choosing.draft_mut().print();
    }
}

/// What a draft with a context of its own ([`super::spark_draft`]) asks of the block draft it stands behind.
#[cfg(feature = "ling33")]
impl<D, const M: usize> BlockDraft<D, M> {
    /// The draft itself.
    pub(super) fn draft(&self) -> &D {
        &self.spec.draft().draft().draft
    }

    pub(super) fn draft_mut(&mut self) -> &mut D {
        &mut self.spec.draft_mut().draft_mut().draft
    }

    /// `f`, a prompt call of the draft's own, in the chooser's turn for one ([`Choosing::prompt_by`]).
    pub(super) fn prompt_by<R>(&mut self, f: impl FnOnce(&mut D) -> R) -> R {
        self.moved();
        self.spec.draft_mut().prompt_by(|r| f(&mut r.draft))
    }
}

impl<B, D, const M: usize> SeatDraft<B> for BlockDraft<D, M>
where
    B: Prompt + Keep + Rows + Rollback,
    D: Draft<Session<B>>,
    Window<M>: Widths,
{
    fn drafts(&self) -> bool {
        true
    }

    fn width(&self) -> u64 {
        M as u64 - 1
    }

    fn props(&self, mut p: EngineProps, _path: &Path) -> EngineProps {
        let path = &self.name.file;
        let folder = path.parent().and_then(Path::file_name);
        p.draft = Some(DraftProps {
            model: folder.map_or_else(
                || path.display().to_string(),
                |n| n.to_string_lossy().into_owned(),
            ),
            n_max: Some(M as u64 - 1),
            kind: Some(self.name.kind.to_owned()),
            path: Some(path.display().to_string()),
            device: None,
        });
        p
    }

    /// A captured window's rows keep their logits, so a request that samples draws each from its
    /// row.
    fn drafts_sampled(&self) -> bool {
        M <= PASS_ROWS
    }

    /// Declared: a window's rows are the step's arm, a prompt call's the batch's
    /// (`serve::Engine::steps_answer_tail` names the fact).
    fn steps_answer_tail(&self) -> bool {
        true
    }

    fn prompt_call(
        &mut self,
        s: &mut Session<B>,
        ids: &[u32],
        end: CallEnd,
    ) -> Result<u32, GateError> {
        self.moved();
        let next = self
            .spec
            .draft_mut()
            .prompt_by(|_| s.prompt_call(ids, end))?;
        call_token(end, next)
    }

    /// The image prompt's pass leaves the target's last row as a text prompt's does.
    fn takes_media(&self) -> bool {
        true
    }

    fn media_prompted(&mut self) {
        self.moved();
    }

    fn step(&mut self, s: &mut Session<B>, last: u32) -> Result<u32, GateError> {
        self.moved();
        Ok(s.step(last, Want::Argmax)?.argmax())
    }

    fn step_row(
        &mut self,
        s: &mut Session<B>,
        last: u32,
        row: &mut [f32],
    ) -> Result<u32, GateError> {
        let next = SeatDraft::step(self, s, last)?;
        s.model()
            .logits_into(row)
            .map_err(|e| format!("logits of the step: {e}"))?;
        Ok(next)
    }

    fn pass(
        &mut self,
        s: &mut Session<B>,
        last: u32,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError> {
        Ok(drafted(pass_in_turn(
            &mut self.spec,
            s,
            last,
            &mut Argmax,
            out,
        )?))
    }

    fn pass_rows(&self, _s: &Session<B>) -> usize {
        M
    }

    fn pass_sampled(
        &mut self,
        s: &mut Session<B>,
        last: u32,
        history: &mut Vec<u32>,
        sampler: &mut Sampler,
        best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError> {
        let from = history.len();
        let mut pick = Drawn {
            draw: &mut SampleRow { sampler, history },
            best: reads_best(best),
        };
        let kept = pass_in_turn(&mut self.spec, s, last, &mut pick, out);
        history.truncate(from);
        Ok(drafted(kept?))
    }

    fn reset(&mut self, s: &mut Session<B>) -> Result<(), GateError> {
        self.moved();
        Ok(s.reset()?)
    }

    fn cut(&mut self, s: &mut Session<B>, pos: u32) -> Result<(), GateError> {
        self.moved();
        Ok(s.cut(pos)?)
    }

    /// The target's rule: the draft holds nothing of a position.
    fn keep(
        &self,
        _s: &Session<B>,
        n: usize,
        body: &dyn Fn(usize) -> (usize, Option<String>),
    ) -> (usize, Option<String>) {
        body(n)
    }

    fn close(&mut self) {
        self.moved();
    }
}
