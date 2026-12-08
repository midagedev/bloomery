//! The bridge from a target's byte form ([`runtime::seqbytes::SeqBytes`]) to the server's saved
//! states: what [`crate::TargetEngine`] answers the prompt cache and the cache files with. A
//! saved state is the target's own bytes held whole on the host ([`StateBytes`]), cut back to
//! nothing below its end ([`Keeps::Whole`]); a restore reads the bytes straight back into the
//! target.
//!
//! A drafted engine's state carries the draft's side after the target's bytes: the draft's body, its
//! length (u64, little-endian) and [`MAGIC`] close the state ([`Side`]). A state with no such end is
//! the target's alone, which every plain engine writes; an engine with no draft takes a state with
//! one and leaves the side unread.

use std::io::{Read, Write};
use std::sync::Arc;

use runtime::seqbytes::{SeqBytes, StateFault};

use crate::slotfile::Counting;
use crate::{EngineError, Keeps, Saved, SavedState, StateBytes, StateError};

/// The last eight bytes of a state that carries a draft's side.
const MAGIC: [u8; 8] = *b"BLDRAFT1";

/// The bytes a side adds to its body: the body's length and the magic.
const TRAILER: u64 = 8 + 8;

/// A draft's side of the sequence as the engine writes it after the target's bytes: its length and
/// the call that writes exactly that many.
pub(crate) struct Side<'a> {
    pub len: u64,
    pub write: &'a dyn Fn(&mut dyn Write) -> Result<(), StateFault>,
}

/// The bytes the sequence's state is: the target's and, for a draft that keeps a side, its own.
pub(crate) fn bytes_now(seq: &dyn SeqBytes, side: Option<u64>) -> u64 {
    seq.bytes_now() + side.map_or(0, |n| n + TRAILER)
}

/// `side` written to `out` closed by its trailer; returns the bytes written, the side's body and the
/// trailer.
fn write_side(out: &mut dyn Write, side: &Side<'_>) -> Result<u64, StateFault> {
    let mut counted = Counting::new(out);
    (side.write)(&mut counted)?;
    let body = counted.bytes;
    if body != side.len {
        return Err(StateFault::Engine(format!(
            "the draft wrote {body} bytes of its side and sized {}",
            side.len
        )));
    }
    counted.write_all(&side.len.to_le_bytes())?;
    counted.write_all(&MAGIC)?;
    Ok(counted.bytes)
}

/// A state's bytes cut at the end of the target's: the target's, and the draft's side when the state
/// carries one. Refused by name for an end that names a side the bytes do not hold.
pub(crate) fn split_side(state: &[u8]) -> Result<(&[u8], Option<&[u8]>), StateFault> {
    let tail = TRAILER as usize;
    let Some(at) = state.len().checked_sub(tail) else {
        return Ok((state, None));
    };
    if state[at + 8..] != MAGIC {
        return Ok((state, None));
    }
    let len = u64::from_le_bytes(state[at..at + 8].try_into().expect("eight bytes"));
    let body = usize::try_from(len)
        .ok()
        .and_then(|n| at.checked_sub(n))
        .ok_or_else(|| {
            StateFault::Format(format!(
                "a draft side of {len} bytes in a state of {} bytes",
                state.len()
            ))
        })?;
    Ok((&state[..body], Some(&state[body..at])))
}

/// The kind byte of the draft side the entry of `len` bytes at `off` of `file` ends in, read from
/// its last bytes alone (the trailer, then the side's first byte): `None` for an entry whose
/// bytes carry no side (a target's alone, or one too short for a trailer).
///
/// # Errors
///
/// The file's own, and [`std::io::ErrorKind::InvalidData`] for a trailer whose length is none the
/// entry can hold.
pub(crate) fn side_kind_in(
    file: &mut std::fs::File,
    off: u64,
    len: u64,
) -> std::io::Result<Option<u8>> {
    use std::io::{Seek, SeekFrom};
    let Some(at) = len.checked_sub(TRAILER) else {
        return Ok(None);
    };
    let mut tail = [0u8; TRAILER as usize];
    file.seek(SeekFrom::Start(off + at))?;
    file.read_exact(&mut tail)?;
    if tail[8..] != MAGIC {
        return Ok(None);
    }
    let side = u64::from_le_bytes(tail[..8].try_into().expect("eight bytes"));
    if side == 0 || side > at {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("a draft side of {side} bytes in an entry of {len} bytes"),
        ));
    }
    let mut kind = [0u8; 1];
    file.seek(SeekFrom::Start(off + at - side))?;
    file.read_exact(&mut kind)?;
    Ok(Some(kind[0]))
}

/// A target's byte-form failure as the server's: the request's refusal of bytes that are no state
/// of this target, the stream's own failure, or the target's.
fn state_error(e: StateFault) -> StateError {
    match e {
        StateFault::Format(m) => StateError::Format(m),
        StateFault::Io(e) => StateError::Io(e),
        StateFault::Engine(m) => StateError::Engine(EngineError(m)),
    }
}

/// The sequence of `n_tokens` positions the target stands at, as host bytes in a buffer made at
/// their size.
pub(crate) fn snapshot(
    seq: &dyn SeqBytes,
    n_tokens: usize,
    side: Option<Side<'_>>,
) -> Result<Arc<dyn Saved>, StateError> {
    let want = bytes_now(seq, side.as_ref().map(|s| s.len));
    let mut bytes = Vec::with_capacity(usize::try_from(want).unwrap_or(0));
    let mut wrote = seq.save(&mut bytes).map_err(state_error)?;
    if let Some(side) = &side {
        wrote += write_side(&mut bytes, side).map_err(state_error)?;
    }
    if wrote != bytes.len() as u64 || wrote != want {
        return Err(StateError::Format(format!(
            "the target saved {} bytes, reported {wrote} and sized {want}",
            bytes.len()
        )));
    }
    Ok(Arc::new(StateBytes::new(n_tokens, bytes, Keeps::Whole)))
}

/// The sequence written to `out`: the positions and the bytes, the draft's side after the
/// target's.
pub(crate) fn save_slot_state(
    seq: &dyn SeqBytes,
    n_tokens: usize,
    out: &mut dyn Write,
    side: Option<Side<'_>>,
) -> Result<SavedState, StateError> {
    let mut n_bytes = seq.save(out).map_err(state_error)?;
    if let Some(side) = &side {
        n_bytes += write_side(out, side).map_err(state_error)?;
    }
    Ok(SavedState { n_tokens, n_bytes })
}

/// The state `input` carries put into the target: the positions restored and the bytes read, and
/// what follows the target's bytes in the stream, which is the draft's side or nothing (a state of
/// the target alone ends where the target's bytes do). Refused by name for bytes after the target's
/// that are no draft side.
pub(crate) fn restore_state(
    seq: &mut dyn SeqBytes,
    input: &mut dyn Read,
) -> Result<(SavedState, Option<Vec<u8>>), StateError> {
    let mut counted = Counting::new(input);
    let at = seq.restore(&mut counted).map_err(state_error)?;
    let mut rest = Vec::new();
    counted.read_to_end(&mut rest).map_err(StateError::Io)?;
    let side = if rest.is_empty() {
        None
    } else {
        match split_side(&rest).map_err(state_error)? {
            ([], Some(body)) => Some(body.to_vec()),
            _ => {
                return Err(StateError::Format(format!(
                    "{} bytes follow the target's state, and they are no draft side",
                    rest.len()
                )));
            }
        }
    };
    Ok((
        SavedState {
            n_tokens: at as usize,
            n_bytes: counted.bytes,
        },
        side,
    ))
}

/// The bytes of a cache file's entry checked against the target's own shape and wrapped as a
/// saved state, the target untouched; refused by name for bytes that are no state of this
/// target or that hold other positions than the entry says. `check` holds the draft's side, when
/// the bytes carry one, against the sequence of the entry's positions.
pub(crate) fn read_saved(
    seq: &dyn SeqBytes,
    state: Vec<u8>,
    n_tokens: usize,
    check: impl FnOnce(u32, &[u8]) -> Result<(), StateFault>,
) -> Result<Arc<dyn Saved>, StateError> {
    let (target, side) = split_side(&state).map_err(state_error)?;
    let at = seq.peek(target).map_err(|e| match (e, side) {
        // Say how the bytes were cut: bytes no trailer frames are the target's, and so are the
        // ones before a framed side, which is all a refusal of the length can tell of a state
        // that is too long.
        (StateFault::Format(m), None) => state_error(StateFault::Format(format!(
            "{m} (taken as the target's alone: no draft side is framed by a trailer)"
        ))),
        (StateFault::Format(m), Some(side)) => state_error(StateFault::Format(format!(
            "{m} (the trailer frames a draft side of {} bytes; the {} bytes before it were taken \
             as the target's)",
            side.len(),
            target.len()
        ))),
        (e, _) => state_error(e),
    })?;
    if at as usize != n_tokens {
        return Err(StateError::Format(format!(
            "the state holds {at} positions; the entry says {n_tokens}"
        )));
    }
    if let Some(side) = side {
        check(at, side).map_err(state_error)?;
    }
    Ok(Arc::new(StateBytes::new(n_tokens, state, Keeps::Whole)))
}
