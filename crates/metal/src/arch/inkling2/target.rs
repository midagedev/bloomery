//! The runtime's [`Target`] over an Inkling 2 session: a prompt runs through
//! the common prompt call ([`prompt_call`]) as passes of rows, a batch of a
//! few ids as steps, a step reads back the pick or the logits, and a cut keeps
//! the position, a checkpoint below it, or nothing.
//!
//! The call takes a checkpoint at each of its marks and the caller's
//! ([`Session::checkpoint`]); a pass copies nothing inside itself, so a mark
//! inside one ends it there. The family keeps no hidden row: its arenas and
//! rows name nothing, and a point keeps the stores alone.

use runtime::prompt::PrefillMode;
use runtime::seqstate::Kept;
use runtime::{Out, Target, Verify, Want};

use super::session::{Session, SessionError, VERIFY_ROWS, refuse};
use crate::session::clock::{StepMode, Stepped};
use crate::session::media::{ImageCall, PromptMedia};
use crate::session::pass::{PassOut, Passed, StateOut};
use crate::session::prompt::{Family, prompt_call};

/// The read-back `want` asks for after a step that picked `pick`.
fn read(s: &mut Session, pick: u32, want: Want) -> Result<Out<'_>, SessionError> {
    match want {
        Want::Argmax => Ok(Out::Argmax(pick)),
        Want::Logits => Ok(Out::Logits {
            argmax: pick,
            row: s.logits_row()?,
        }),
    }
}

/// The Inkling 2 session as the prompt machinery's family.
impl Family for Session {
    type Error = SessionError;
    type Arena = ();
    type Row = ();

    const STEP_ARENA: () = ();
    const ROWS_ARENA: () = ();

    fn step_row() {}

    fn rows_row(_row: usize) {}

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

    /// The point alone: the family keeps no hidden row.
    fn checkpoint_hidden(&mut self, _hidden: ()) -> Result<(), SessionError> {
        Session::checkpoint(self)
    }

    fn checkpoint_copy_hidden(&mut self, at: u32, _hidden: ()) -> Result<(), SessionError> {
        Err(refuse(format!(
            "a checkpoint at {at} inside a pass: a pass copies no store, so a mark ends it"
        )))
    }

    /// Every step is host-fed: the family runs no token ahead, so an ahead
    /// mode's next id is fed by the call after. The count is what the
    /// token's command buffers encoded, summed.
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
            return Err(refuse(format!(
                "copies after rows {:?} of a pass: the family keeps none",
                snaps.after_rows
            )));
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
        // The check refused a cache of more rows than a u32 position names.
        u32::try_from(Session::ctx(self)).expect("the check refused a cache a u32 cannot name")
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

/// The Inkling 2 session's image call, as the server's image input and the common generation loop
/// take it ([`crate::session::media::TowerMedia`], [`crate::session::media::Staged`]).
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

impl Verify for Session {
    const MAX_ROWS: usize = VERIFY_ROWS;

    fn verify<const M: usize>(&mut self, rows: [u32; M]) -> Result<[u32; M], SessionError> {
        const {
            assert!(
                M >= 2 && M <= VERIFY_ROWS,
                "a verify of the Metal inkling2 session takes 2 to VERIFY_ROWS rows"
            );
        }
        let mut picks = [0u32; M];
        Session::verify_rows(self, &rows, &mut picks)?;
        Ok(picks)
    }

    fn commit(&mut self, accepted: usize) -> Result<(), SessionError> {
        Session::commit_rows(self, accepted)
    }
}
