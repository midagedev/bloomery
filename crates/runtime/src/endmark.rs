//! A draft's mark of where the last prompt ended ([`EndMark`]), and what a saved state holds of it
//! ([`SavedMark`]).
//!
//! The chat's next prompt goes back to where the last one ended. The draft's own rows keep that cut until a
//! reply outruns them, so its context is copied there only before that: from the prompt's end the mark is
//! due, and then it is taken. A state saved beside a mark taken already shares it. A state saved while the
//! mark is due copies the context itself, into the memory its own rows are in: a draft put back from it
//! stands on those planes, so its mark is due again, as at the save, and it holds nothing of the state,
//! whose memory goes when the state does.

use std::sync::Arc;

/// The mark of a live draft, of the host memory `M`.
#[derive(Debug)]
pub struct EndMark<M>(State<M>);

#[derive(Debug)]
enum State<M> {
    /// No prompt ended, or the draft keeps no context to copy.
    Off,
    Due,
    Taken(Arc<M>),
}

/// The mark of a saved state.
#[derive(Debug)]
pub struct SavedMark<M> {
    mark: Option<Arc<M>>,
    /// The save copied it with the state, the live draft's being due.
    own: bool,
}

impl<M> Default for EndMark<M> {
    fn default() -> EndMark<M> {
        EndMark(State::Off)
    }
}

impl<M> EndMark<M> {
    /// A prompt ended where the draft stands. Returns the mark before it where no saved state holds it.
    pub fn end(&mut self) -> Option<M> {
        self.replace(State::Due)
    }

    /// There is no prompt's end to go back to. Returns the mark as [`EndMark::end`] does.
    pub fn clear(&mut self) -> Option<M> {
        self.replace(State::Off)
    }

    /// The due mark was taken; `None` for a draft that keeps no context to copy.
    pub fn take(&mut self, mark: Option<M>) {
        self.0 = mark.map_or(State::Off, |mark| State::Taken(Arc::new(mark)));
    }

    #[must_use]
    pub fn is_due(&self) -> bool {
        matches!(self.0, State::Due)
    }

    /// The mark, where it was taken.
    #[must_use]
    pub fn get(&self) -> Option<&M> {
        match &self.0 {
            State::Taken(mark) => Some(mark),
            State::Off | State::Due => None,
        }
    }

    /// The mark of a state saved now: `own`, the one the save copied where this is due, else this one.
    #[must_use]
    pub fn save(&self, own: Option<M>) -> SavedMark<M> {
        match (own, &self.0) {
            (Some(own), _) => SavedMark {
                mark: Some(Arc::new(own)),
                own: true,
            },
            (None, State::Taken(mark)) => SavedMark {
                mark: Some(Arc::clone(mark)),
                own: false,
            },
            (None, State::Off | State::Due) => SavedMark {
                mark: None,
                own: false,
            },
        }
    }

    /// The draft was put back from the state `saved` belongs to.
    pub fn resume(&mut self, saved: &SavedMark<M>) {
        self.0 = match &saved.mark {
            Some(_) if saved.own => State::Due,
            Some(mark) => State::Taken(Arc::clone(mark)),
            None => State::Off,
        };
    }

    fn replace(&mut self, state: State<M>) -> Option<M> {
        match std::mem::replace(&mut self.0, state) {
            State::Taken(mark) => Arc::into_inner(mark),
            State::Off | State::Due => None,
        }
    }
}

impl<M> SavedMark<M> {
    #[must_use]
    pub fn get(&self) -> Option<&M> {
        self.mark.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Weak;

    /// Memory whose end the test sees.
    fn memory() -> (Arc<u32>, Weak<u32>) {
        let memory = Arc::new(7);
        let seen = Arc::downgrade(&memory);
        (memory, seen)
    }

    /// A draft put back from a state that copied the context itself holds
    /// nothing of the state: the memory goes with the state, and the mark is
    /// due as it was at the save.
    #[test]
    fn a_resume_leaves_the_states_own_memory_to_the_state() {
        let mut live = EndMark::default();
        assert_eq!(live.end(), None);
        let (own, seen) = memory();
        let saved = live.save(Some(own));
        assert!(saved.get().is_some() && live.is_due());
        let mut back = EndMark::default();
        back.resume(&saved);
        assert!(back.is_due() && back.get().is_none());
        drop(saved);
        assert!(seen.upgrade().is_none(), "the live draft holds the state");
    }

    /// A mark taken before the save is one the state and the draft share: each
    /// keeps it without the other, and its memory is the next mark's only where
    /// nobody else holds it.
    #[test]
    fn a_taken_mark_is_shared_with_the_states_saved_after_it() {
        let mut live = EndMark::default();
        live.end();
        let (mark, seen) = memory();
        live.take(Some(mark));
        assert!(!live.is_due() && live.get().is_some());
        let saved = live.save(None);
        assert_eq!(live.end(), None, "the state holds it");
        assert!(live.is_due() && seen.upgrade().is_some());
        live.resume(&saved);
        assert!(!live.is_due() && live.get().is_some());
        drop(saved);
        assert!(live.clear().is_some(), "nobody else holds it");
        assert!(!live.is_due() && seen.upgrade().is_none());
    }

    /// A draft that keeps no context takes no mark, and a state of it puts none
    /// back.
    #[test]
    fn a_draft_without_a_context_has_no_mark() {
        let mut live = EndMark::<u32>::default();
        live.end();
        live.take(None);
        assert!(!live.is_due() && live.get().is_none());
        let saved = live.save(None);
        live.end();
        live.resume(&saved);
        assert!(saved.get().is_none() && !live.is_due() && live.get().is_none());
    }
}
