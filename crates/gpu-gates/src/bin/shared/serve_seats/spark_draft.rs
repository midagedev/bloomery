//! A hybrid seat's DSpark draft ([`SparkDraft`]): the common card draft ([`Spark`]) behind the object the
//! seat holds. It is the seat's block draft ([`BlockDraft`]: the width chooser, the records, the sampled
//! pass) over a draft with a context of its own, which takes in every position the target runs and goes
//! back with it:
//!
//! - a prompt call is the draft's, which feeds it the call's last window, and a step hands it its row;
//! - where a prompt ends the context is marked on the host ([`Spark::mark`]). A cut goes back by the
//!   draft's own rows or by that mark, which reaches the checkpoints a prompt call takes at its end;
//! - a cut neither reaches, and a conversation put back from a saved state, start the draft over at the next
//!   prompt call. The target keeps the prefix all the same: a prompt read again costs more than an answer's
//!   drafts. The draft then reads that call's rows alone where its layers may start anywhere
//!   (`DraftLayers::starts_anywhere`); else the answer runs plain steps, each fed to the draft, until its
//!   window is whole.
//!
//! What the draft holds behind each prompt call is on the `draft context` record ([`record::DRAFT_CONTEXT`]): a
//! draft that reads fewer rows than it could, or another conversation's, answers the same ids at a lower rate, and
//! no answer shows it.

use std::path::Path;

use app::{Keep, Prompt, Session};
use bloomery_gpu::dspark::DraftMark;
use bloomery_gpu::model::{Rollback, Rows};
use bloomery_gpu_gates::GateError;
use bloomery_gpu_gates::record::{self, Record};
use runtime::prompt::CallEnd;
use runtime::width::{Mode as WidthMode, Seed};
use runtime::{Target as _, Want, Widths, Window};
use serve::{Drafted, EngineProps, Sampler};

use super::hybrid_draft::{BlockDraft, BlockName, SeatDraft};
use super::served::Spark;

/// The DSpark draft `D` of the seat's one sequence, a window of `M` rows ([module doc](self)).
pub(super) struct SparkDraft<D, const M: usize> {
    block: BlockDraft<D, M>,
    /// The draft's context where the last prompt ended.
    mark: Option<DraftMark>,
}

impl<D, const M: usize> SparkDraft<D, M> {
    /// `draft` over `s`'s one sequence, as [`BlockDraft::open`] opens it. Load-time.
    pub(super) fn open<B>(
        s: &mut Session<B>,
        draft: D,
        width: (WidthMode, Seed),
        name: BlockName,
    ) -> Result<Self, GateError>
    where
        B: Prompt + Keep + Rows + Rollback,
        D: Spark<B>,
        Window<M>: Widths,
    {
        record::require(record::groups::drafted::CONTEXT, "spark_draft::SparkDraft");
        Ok(SparkDraft {
            block: BlockDraft::open(s, draft, width, name)?,
            mark: None,
        })
    }
}

impl<B, D, const M: usize> SeatDraft<B> for SparkDraft<D, M>
where
    B: Prompt + Keep + Rows + Rollback,
    D: Spark<B>,
    Window<M>: Widths,
{
    fn drafts(&self) -> bool {
        SeatDraft::<B>::drafts(&self.block)
    }

    fn width(&self) -> u64 {
        SeatDraft::<B>::width(&self.block)
    }

    fn props(&self, p: EngineProps, path: &Path) -> EngineProps {
        SeatDraft::<B>::props(&self.block, p, path)
    }

    fn drafts_sampled(&self) -> bool {
        SeatDraft::<B>::drafts_sampled(&self.block)
    }

    fn steps_answer_tail(&self) -> bool {
        SeatDraft::<B>::steps_answer_tail(&self.block)
    }

    fn prompt_call(
        &mut self,
        s: &mut Session<B>,
        ids: &[u32],
        _end: CallEnd,
    ) -> Result<u32, GateError> {
        let next = self.block.prompt_by(|d| d.feed_call(s, ids))?;
        let last = self.mark.take();
        self.mark = self.block.draft_mut().mark(last)?;
        Record::new(&record::DRAFT_CONTEXT)
            .u("pos", u64::from(s.pos()))
            .u("rows", self.block.draft().context_rows() as u64)
            .eprint();
        Ok(next)
    }

    fn resumed(&mut self) {
        self.mark = None;
        self.block.draft_mut().forget();
    }

    /// The step's row goes to a draft that follows; one left behind waits for its next prompt call.
    fn step(&mut self, s: &mut Session<B>, last: u32) -> Result<u32, GateError> {
        let follows = self.block.draft().follows(s.pos());
        self.block.moved();
        let next = s.step(last, Want::Argmax)?.argmax();
        if follows {
            self.block.draft_mut().stepped(s, last, next)?;
        }
        Ok(next)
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
        if self.block.draft().proposes(s.pos()) {
            return self.block.pass(s, last, out);
        }
        out.push(SeatDraft::step(self, s, last)?);
        Ok(Drafted::default())
    }

    fn pass_rows(&self, s: &Session<B>) -> usize {
        self.block.pass_rows(s)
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
        if self.block.draft().proposes(s.pos()) {
            return self
                .block
                .pass_sampled(s, last, history, sampler, best, out);
        }
        let mut row = vec![0.0; s.model().n_vocab()?];
        SeatDraft::step_row(self, s, last, &mut row)?;
        if let Some(i) = row.iter().position(|v| v.is_nan()) {
            return Err(format!("the step's logit {i} is NaN").into());
        }
        out.push(sampler.sample(&row, history));
        Ok(Drafted::default())
    }

    fn reset(&mut self, s: &mut Session<B>) -> Result<(), GateError> {
        self.mark = None;
        self.block.reset(s)?;
        Ok(self.block.draft_mut().restart()?)
    }

    fn cut(&mut self, s: &mut Session<B>, pos: u32) -> Result<(), GateError> {
        self.block.cut(s, pos)?;
        self.block.draft_mut().go_back(self.mark.as_ref(), pos)?;
        Ok(())
    }

    /// The target's rule ([module doc](self)).
    fn keep(
        &self,
        s: &Session<B>,
        n: usize,
        body: &dyn Fn(usize) -> (usize, Option<String>),
    ) -> (usize, Option<String>) {
        self.block.keep(s, n, body)
    }

    fn close(&mut self) {
        SeatDraft::<B>::close(&mut self.block);
    }
}
