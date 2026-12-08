//! The parts of a family's sequence byte form ([`runtime::seqbytes::SeqBytes`]) that no family
//! owns: the byte views of the two kinds of store a session keeps, a header field read and held
//! against the session's own by name, the runs of a K/V plane that rows `0 .. at` of every head
//! take, a run copied out or in, and `peek`'s rule for a state cut short. A family's form is
//! what an architecture fact forces (which stores it has, which rows of them a position needs);
//! everything here is what two families' forms would otherwise each write.
//!
//! Host arithmetic and byte views only: no device, so every part is held by Mac unit tests and
//! builds on every OS.

use std::fmt::Display;
use std::io::{ErrorKind, Read, Write};
use std::ops::Range;

use runtime::seqbytes::StateFault;

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for u16 {}
}

/// A word whose every bit pattern is a value and which has no padding: the two kinds of store a
/// session keeps (`f32` conv rings and recurrent states, `u16` K and V rows), copied as their
/// bytes. Sealed: no other type is a word.
pub trait Word: Copy + sealed::Sealed {}
impl Word for f32 {}
impl Word for u16 {}

/// The bytes of `s`, as they lie.
#[must_use]
pub fn bytes_of<T: Word>(s: &[T]) -> &[u8] {
    // SAFETY: `T` is `f32` or `u16` (sealed above): no padding, every byte initialised, and the
    // byte view borrows `s` for exactly its lifetime.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

/// The bytes of `s`, written through.
#[must_use]
pub fn bytes_of_mut<T: Word>(s: &mut [T]) -> &mut [u8] {
    // SAFETY: as [`bytes_of`]; every bit pattern is a valid `f32` or `u16`, so any bytes read in
    // are a value, and the view borrows `s` mutably for exactly its lifetime.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

/// The target's own failure while copying, in `family`'s words.
#[must_use]
pub fn engine(family: &str, e: impl Display) -> StateFault {
    StateFault::Engine(format!("{family} session: {e}"))
}

/// The `N` bytes next in `r`.
pub fn word<const N: usize>(r: &mut dyn Read) -> Result<[u8; N], StateFault> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

/// `n` as a header word, refused by name past `u32`.
pub fn narrow(family: &str, n: usize, what: &str) -> Result<u32, StateFault> {
    u32::try_from(n).map_err(|_| engine(family, format!("{what} {n} does not fit a header word")))
}

/// The next little-endian `u32` of `r`, held against `want`: the field `name` of the state
/// differing from the session's is refused by name ([`StateFault::Format`]).
pub fn expect_word(r: &mut dyn Read, name: &str, want: u64) -> Result<(), StateFault> {
    let got = u64::from(u32::from_le_bytes(word(r)?));
    if got == want {
        Ok(())
    } else {
        Err(StateFault::Format(format!(
            "the state's {name} is {got}; this session's is {want}"
        )))
    }
}

/// The element runs of a plane of `heads` heads of `rows` rows of `width` elements (head-major)
/// that rows `0 .. at` of every head take: one run a head.
#[must_use]
pub fn plane_runs(heads: usize, rows: usize, width: usize, at: usize) -> Vec<Range<usize>> {
    (0..heads)
        .map(|h| h * rows * width..(h * rows + at) * width)
        .collect()
}

/// Every run of `plane` written to `out`, in order; a run past the plane is a named fault, not a
/// short write.
pub fn put_runs<T: Word>(
    family: &str,
    out: &mut dyn Write,
    plane: &[T],
    runs: &[Range<usize>],
) -> Result<(), StateFault> {
    for r in runs {
        let run = plane
            .get(r.clone())
            .ok_or_else(|| engine(family, format!("a state run {r:?} lies past its plane")))?;
        out.write_all(bytes_of(run))?;
    }
    Ok(())
}

/// Every run of `plane` read from `input`, in order, over the elements [`put_runs`] took them
/// from.
pub fn take_runs<T: Word>(
    family: &str,
    input: &mut dyn Read,
    plane: &mut [T],
    runs: &[Range<usize>],
) -> Result<(), StateFault> {
    for r in runs {
        let run = plane
            .get_mut(r.clone())
            .ok_or_else(|| engine(family, format!("a state run {r:?} lies past its plane")))?;
        input.read_exact(bytes_of_mut(run))?;
    }
    Ok(())
}

/// The positions `state` holds: its header read by `header` and its length held against
/// `bytes_at` of those positions; nothing is read past the header. A state cut inside its header
/// or short of (or past) its length is no state of this shape: [`StateFault::Format`], never the
/// stream's `Io` (the trait's word).
pub fn peek(
    state: &[u8],
    header_bytes: u64,
    header: impl FnOnce(&mut &[u8]) -> Result<u32, StateFault>,
    bytes_at: impl FnOnce(u32) -> u64,
) -> Result<u32, StateFault> {
    let mut r = state;
    let at = match header(&mut r) {
        Err(StateFault::Io(e)) if e.kind() == ErrorKind::UnexpectedEof => {
            return Err(StateFault::Format(format!(
                "the state is {} bytes, short of its {header_bytes}-byte header",
                state.len()
            )));
        }
        read => read?,
    };
    let want = bytes_at(at);
    if state.len() as u64 != want {
        return Err(StateFault::Format(format!(
            "the state is {} bytes; one of {at} positions of this session is {want}",
            state.len()
        )));
    }
    Ok(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The runs of a plane are every head's rows `0 .. at`, one run a head, written from the
    /// head-major layout and not from the code under test. Mutant: a run that starts at the
    /// head's row `at`, or one head fewer.
    #[test]
    fn a_planes_runs_are_each_heads_first_rows() {
        let runs = plane_runs(3, 10, 4, 5);
        assert_eq!(runs, vec![0..20, 40..60, 80..100]);
        assert_eq!(plane_runs(2, 7, 1, 0), vec![0..0, 7..7]);
        assert_eq!(plane_runs(1, 7, 2, 7), vec![0..14]);
    }

    /// Runs put and taken over plain stores: only the runs' elements move, in order, and a run
    /// past the plane is refused by name on either side. Mutant: a take that reads one element
    /// short.
    #[test]
    fn runs_put_and_taken_move_only_their_elements() {
        let from: Vec<u16> = (0..80).collect();
        let runs = plane_runs(2, 20, 2, 3);
        let mut bytes = Vec::new();
        put_runs("t", &mut bytes, &from, &runs).expect("put");
        assert_eq!(
            bytes.len(),
            2 * 2 * 3 * 2,
            "two heads of three rows of two u16"
        );
        let mut into = vec![999u16; 80];
        take_runs("t", &mut bytes.as_slice(), &mut into, &runs).expect("take");
        for (i, (&was, &now)) in from.iter().zip(&into).enumerate() {
            let carried = (0..6).contains(&i) || (40..46).contains(&i);
            assert_eq!(now, if carried { was } else { 999 }, "element {i}");
        }
        let past = std::slice::from_ref(&(70..90));
        let said = put_runs("t", &mut Vec::new(), &from, past).expect_err("past the plane");
        assert!(matches!(said, StateFault::Engine(m) if m.contains("lies past its plane")));
        let said = take_runs("t", &mut [0u8; 0].as_slice(), &mut into, past).expect_err("past");
        assert!(matches!(said, StateFault::Engine(m) if m.contains("lies past its plane")));
    }

    /// A header word that differs is refused with its name and both values; a stream that ends
    /// inside the word is the stream's `Io`. Mutant: the comparison dropped.
    #[test]
    fn a_header_word_that_differs_is_refused_by_name() {
        let bytes = 7u32.to_le_bytes();
        assert!(expect_word(&mut bytes.as_slice(), "taps", 7).is_ok());
        let said = expect_word(&mut bytes.as_slice(), "taps", 8).expect_err("differs");
        assert!(
            matches!(said, StateFault::Format(m) if m == "the state's taps is 7; this session's is 8")
        );
        let short = expect_word(&mut bytes[..2].as_ref(), "taps", 7).expect_err("short");
        assert!(matches!(short, StateFault::Io(_)));
    }

    /// `peek` answers `Format` for a state cut in its header and for one whose length is not the
    /// header's positions' bytes, and the positions for the whole.
    #[test]
    fn peek_refuses_a_cut_or_long_state_by_name() {
        let header = |r: &mut &[u8]| -> Result<u32, StateFault> {
            expect_word(r, "tag", 9)?;
            Ok(u32::from_le_bytes(word(r)?))
        };
        let bytes_at = |at: u32| 8 + u64::from(at) * 2;
        let mut state = Vec::new();
        state.extend(9u32.to_le_bytes());
        state.extend(3u32.to_le_bytes());
        state.extend([0u8; 6]);
        assert_eq!(peek(&state, 8, header, bytes_at).expect("whole"), 3);
        for n in 0..8 {
            let said = peek(&state[..n], 8, header, bytes_at).expect_err("cut in the header");
            assert!(matches!(said, StateFault::Format(m) if m.contains("short of its 8-byte")));
        }
        let said = peek(&state[..13], 8, header, bytes_at).expect_err("short");
        assert!(matches!(said, StateFault::Format(m) if m.contains("one of 3 positions")));
        state.push(0);
        assert!(matches!(
            peek(&state, 8, header, bytes_at),
            Err(StateFault::Format(_))
        ));
    }
}
