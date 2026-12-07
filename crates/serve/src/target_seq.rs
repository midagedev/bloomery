//! The bridge from a target's byte form ([`runtime::seqbytes::SeqBytes`]) to the server's saved
//! states: what [`crate::TargetEngine`] answers the prompt cache and the cache files with. A
//! saved state is the target's own bytes held whole on the host ([`StateBytes`]), cut back to
//! nothing below its end ([`Keeps::Whole`]); a restore reads the bytes straight back into the
//! target.

use std::io::{Read, Write};
use std::sync::Arc;

use runtime::seqbytes::{SeqBytes, StateFault};

use crate::{EngineError, Keeps, Saved, SavedState, StateBytes, StateError};

/// A target's byte-form failure as the server's: the request's refusal of bytes that are no state
/// of this target, the stream's own failure, or the target's.
fn state_error(e: StateFault) -> StateError {
    match e {
        StateFault::Format(m) => StateError::Format(m),
        StateFault::Io(e) => StateError::Io(e),
        StateFault::Engine(m) => StateError::Engine(EngineError(m)),
    }
}

/// A reader that counts the bytes read through it.
struct Counted<'a> {
    inner: &'a mut dyn Read,
    n: u64,
}

impl Read for Counted<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.n += n as u64;
        Ok(n)
    }
}

/// The sequence of `n_tokens` positions the target stands at, as host bytes in a buffer made at
/// their size.
pub(crate) fn snapshot(seq: &dyn SeqBytes, n_tokens: usize) -> Result<Arc<dyn Saved>, StateError> {
    let want = seq.bytes_now();
    let mut bytes = Vec::with_capacity(usize::try_from(want).unwrap_or(0));
    let wrote = seq.save(&mut bytes).map_err(state_error)?;
    if wrote != bytes.len() as u64 || wrote != want {
        return Err(StateError::Format(format!(
            "the target saved {} bytes, reported {wrote} and sized {want}",
            bytes.len()
        )));
    }
    Ok(Arc::new(StateBytes::new(n_tokens, bytes, Keeps::Whole)))
}

/// The sequence written to `out`: the positions and the bytes.
pub(crate) fn save_slot_state(
    seq: &dyn SeqBytes,
    n_tokens: usize,
    out: &mut dyn Write,
) -> Result<SavedState, StateError> {
    let n_bytes = seq.save(out).map_err(state_error)?;
    Ok(SavedState { n_tokens, n_bytes })
}

/// The state `input` carries put into the target: the positions restored and the bytes read.
pub(crate) fn restore_state(
    seq: &mut dyn SeqBytes,
    input: &mut dyn Read,
) -> Result<SavedState, StateError> {
    let mut counted = Counted { inner: input, n: 0 };
    let at = seq.restore(&mut counted).map_err(state_error)?;
    Ok(SavedState {
        n_tokens: at as usize,
        n_bytes: counted.n,
    })
}

/// The bytes of a cache file's entry checked against the target's own shape and wrapped as a
/// saved state, the target untouched; refused by name for bytes that are no state of this
/// target or that hold other positions than the entry says.
pub(crate) fn read_saved(
    seq: &dyn SeqBytes,
    state: Vec<u8>,
    n_tokens: usize,
) -> Result<Arc<dyn Saved>, StateError> {
    let at = seq.peek(&state).map_err(state_error)?;
    if at as usize != n_tokens {
        return Err(StateError::Format(format!(
            "the state holds {at} positions; the entry says {n_tokens}"
        )));
    }
    Ok(Arc::new(StateBytes::new(n_tokens, state, Keeps::Whole)))
}
