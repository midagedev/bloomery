//! The in-file MTP draft of a hybrid seat: one resident sequence's window ([`SlotDrafts`]) behind
//! the object a seat holds ([`SeatDraft`]), so the common hybrid seat serves a body's next-token layer
//! without a branch per family. A family names it ([`super::hybrid::Family::mtp`]); the seat opens it
//! under `BLOOMERY_DRAFT=mtp` and routes its prompt calls, steps and passes through it.

use app::Session;
use bloomery_gpu::model::{ChainBody, Slots};
use bloomery_gpu_gates::GateError;
use runtime::prompt::CallEnd;
use serve::{Drafted, Sampler};

use app::mtp::MtpBody;

use super::drafted::SlotDrafts;

/// The draft of the seat's one sequence, driven through the session `s` the seat holds.
pub trait SeatDraft<B: ChainBody> {
    /// Whether the draft is running (not turned off).
    fn drafts(&self) -> bool;

    /// The ids a window proposes.
    fn width(&self) -> u64;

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

    /// The ids an answer ends on (`bloomery_gpu_gates::bind::Seat::answer_ends`): a draft that
    /// keeps no window row past one is told them. The default keeps every row a window earns.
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

    /// A saved state was put back on the sequence, the draft's store with it
    /// ([`super::hybrid::Family::DRAFT_IN_STATE`]).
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
