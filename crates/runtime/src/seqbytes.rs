//! A target's whole sequence as host bytes: the state the server's prompt cache holds and a cache
//! file keeps, written from the target's caches and read back into them ([`SeqBytes`]).
//!
//! The byte form is the target's own (a tag and a version in [`SeqBytes::format`], its geometry in
//! a header the bytes carry): this module names only what the server needs of it — how many bytes
//! a save writes now, a save and a restore, and a check of bytes against the target's own shape
//! ([`SeqBytes::peek`]) that touches nothing. A target with no such form answers `None` from
//! [`crate::Target::seq_bytes`], and the server refuses a prompt cache on it by name.
//!
//! What a restore leaves is the target's sequence at the saved position and nothing below it to
//! cut back to: the checkpoints of the sequence it replaced are gone, so a cut keeps the position
//! itself or nothing ([`crate::Target::keepable`]).

use std::fmt;
use std::io::{self, Read, Write};

/// Why a save or a restore failed. The server answers [`StateFault::Format`] as the request's
/// and [`StateFault::Engine`] as its own fatal error. Only a failure that leaves the target in no
/// defined state is `Engine` (a poisoned session, a device call that failed, a restore whose reset
/// failed too); whatever a request can cause is `Format` (a save at position 0, a sequence with no
/// byte form, bytes that are no state of this target) or the stream's `Io`, and leaves the server up.
#[derive(Debug)]
pub enum StateFault {
    /// The bytes are no state of this target: another tag, version, geometry or length. Nothing
    /// of the target was touched when this comes from [`SeqBytes::peek`] or from a header check.
    Format(String),
    /// The stream failed or ended short.
    Io(io::Error),
    /// The target failed while copying (a device call, a poisoned session) and may be in no
    /// defined state: fatal to the server.
    Engine(String),
}

impl fmt::Display for StateFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StateFault::Format(m) | StateFault::Engine(m) => f.write_str(m),
            StateFault::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for StateFault {}

impl From<io::Error> for StateFault {
    fn from(e: io::Error) -> Self {
        StateFault::Io(e)
    }
}

/// A target whose sequence can be copied to host bytes and back.
pub trait SeqBytes {
    /// The byte form's tag and version, which a cache file names as its `state_format`: other
    /// bytes are no state of this target.
    fn format(&self) -> &'static str;

    /// The bytes [`SeqBytes::save`] writes at the position the target stands at now, derived from
    /// the target's shape with no copy.
    fn bytes_now(&self) -> u64;

    /// Writes the sequence from position 0 to the target's position to `out`, the target
    /// unchanged; returns the bytes written, which equal [`SeqBytes::bytes_now`].
    ///
    /// # Errors
    /// [`StateFault::Format`] for a sequence this form cannot carry (none at position 0, or one
    /// that holds an image), else the stream's or the target's own.
    fn save(&self, out: &mut dyn Write) -> Result<u64, StateFault>;

    /// Replaces the target's sequence with the state `input` carries, which runs to its end; the
    /// target then stands at the returned position. A header that is not this target's is refused
    /// by name with the target untouched; a stream that fails after the header leaves the target
    /// reset.
    ///
    /// # Errors
    /// [`StateFault::Format`] for bytes that are no state of this target, else the stream's or the
    /// target's own.
    fn restore(&mut self, input: &mut dyn Read) -> Result<u32, StateFault>;

    /// The positions `state` holds, after the target's own check of its header and its length
    /// against the target's shape (the form, the geometry and the context), the target untouched.
    /// Bytes in hand that end inside the header or short of (or past) the length the header's
    /// positions give are no state of this target: they answer [`StateFault::Format`], never the
    /// stream's [`StateFault::Io`], which only a [`SeqBytes::restore`] over a stream can meet.
    ///
    /// # Errors
    /// [`StateFault::Format`] for bytes that are no state of this target.
    fn peek(&self, state: &[u8]) -> Result<u32, StateFault>;
}
