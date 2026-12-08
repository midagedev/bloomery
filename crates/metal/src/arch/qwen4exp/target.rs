//! `runtime::Target` and `session::prompt::Family` for Qwen4 (`qwen4exp`) on Metal.

use runtime::prompt::PrefillMode;
use runtime::seqstate::Kept;
use runtime::{Out, Target, Verify, Want};

use super::check::VERIFY_ROWS;
use super::session::{HiddenRowRef, MtpArena, Session, SessionError, refuse};
use crate::session::clock::{StepMode, Stepped};
use crate::session::media::{ImageCall, PromptMedia};
use crate::session::pass::{PassOut, Passed, StateOut};
use crate::session::prompt::{Family, prompt_call};

fn read(s: &mut Session, pick: u32, want: Want) -> Result<Out<'_>, SessionError> {
    match want {
        Want::Argmax => Ok(Out::Argmax(pick)),
        Want::Logits => Ok(Out::Logits {
            argmax: pick,
            row: s.logits_row()?,
        }),
    }
}

impl Family for Session {
    type Error = SessionError;
    type Arena = MtpArena;
    type Row = HiddenRowRef;

    const STEP_ARENA: MtpArena = MtpArena::Step;
    const ROWS_ARENA: MtpArena = MtpArena::Rows;

    fn step_row() -> HiddenRowRef {
        HiddenRowRef::Step
    }

    fn rows_row(row: usize) -> HiddenRowRef {
        HiddenRowRef::Rows(row)
    }

    fn pos(&self) -> u32 {
        Session::pos(self)
    }

    fn ctx(&self) -> usize {
        Session::ctx(self)
    }

    fn prefill(&self) -> PrefillMode {
        Session::prefill(self)
    }

    fn pass_rows(&self) -> usize {
        Session::pass_rows(self)
    }

    fn copies_in_pass(&self) -> bool {
        false
    }

    fn checkpoint_marks(&self, from: u32, to: u32) -> Vec<u32> {
        Session::checkpoint_marks(self, from, to)
    }

    fn checkpoint(&mut self) -> Result<(), SessionError> {
        Session::checkpoint(self)
    }

    fn checkpoint_hidden(&mut self, hidden: HiddenRowRef) -> Result<(), SessionError> {
        Session::checkpoint_hidden(self, hidden)
    }

    fn checkpoint_copy_hidden(
        &mut self,
        at: u32,
        _hidden: HiddenRowRef,
    ) -> Result<(), SessionError> {
        Err(refuse(format!("checkpoint inside pass at {at}")))
    }

    fn step(&mut self, id: u32, _mode: StepMode) -> Result<Stepped, SessionError> {
        Session::step_counted(self, id)
    }

    fn pass(
        &mut self,
        ids: &[u32],
        out: PassOut,
        snaps: StateOut<'_>,
    ) -> Result<Passed, SessionError> {
        if !snaps.after_rows.is_empty() {
            return Err(refuse("copies inside pass unsupported"));
        }
        Session::pass(self, ids, out)
    }

    fn refuse(detail: String) -> SessionError {
        refuse(detail)
    }
}

impl Target for Session {
    type Error = SessionError;

    fn pos(&self) -> u32 {
        Session::pos(self)
    }

    fn ctx(&self) -> u32 {
        u32::try_from(Session::ctx(self)).expect("ctx fits u32")
    }

    fn prompt(&mut self, ids: &[u32], want: Want) -> Result<Out<'_>, SessionError> {
        self.refuse_inside("a prompt call")?;
        let pick = prompt_call(self, ids, &[], None)?;
        read(self, pick, want)
    }

    fn prompt_marked(
        &mut self,
        ids: &[u32],
        marks: &[u32],
        want: Want,
    ) -> Result<Out<'_>, SessionError> {
        self.refuse_inside("a prompt call")?;
        let pick = prompt_call(self, ids, marks, None)?;
        read(self, pick, want)
    }

    fn step(&mut self, id: u32, want: Want) -> Result<Out<'_>, SessionError> {
        self.refuse_inside("a step")?;
        let pick = Session::step(self, id)?;
        read(self, pick, want)
    }

    fn keepable(&self, n: u32) -> u32 {
        Session::keepable(self, n)
    }

    fn kept(&self, n: u32) -> Kept {
        Session::kept(self, n)
    }

    fn cut(&mut self, n: u32) -> Result<(), SessionError> {
        Session::cut(self, n)
    }

    fn reset(&mut self) -> Result<(), SessionError> {
        Session::reset(self)
    }

    fn seq_bytes(&self) -> Option<&dyn runtime::seqbytes::SeqBytes> {
        Some(self)
    }

    fn seq_bytes_mut(&mut self) -> Option<&mut dyn runtime::seqbytes::SeqBytes> {
        Some(self)
    }
}

impl Verify for Session {
    const MAX_ROWS: usize = VERIFY_ROWS;

    fn verify<const M: usize>(&mut self, rows: [u32; M]) -> Result<[u32; M], SessionError> {
        const {
            assert!(
                M >= 2 && M <= VERIFY_ROWS,
                "verify row count must be in 2..=VERIFY_ROWS"
            );
        }
        let mut picks = [0u32; M];
        self.verify_rows(&rows, &mut picks)?;
        Ok(picks)
    }

    fn commit(&mut self, accepted: usize) -> Result<(), SessionError> {
        self.commit_rows(accepted)
    }
}

impl PromptMedia for Session {
    fn prompt_media(
        &mut self,
        ids: &[u32],
        marks: &[u32],
        images: &[ImageCall],
    ) -> Result<u32, SessionError> {
        Session::prompt_media(self, ids, marks, images)
    }

    fn logits(&mut self) -> Result<&[f32], SessionError> {
        self.logits_row()
    }
}
