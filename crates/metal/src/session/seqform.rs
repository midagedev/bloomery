//! What every family's sequence byte form ([`runtime::seqbytes::SeqBytes`]) shares: the byte views
//! of the two kinds of store a session keeps (`f32` rings and states, `u16` K and V rows), the
//! words of a header and their refusals by name, `peek` over a state held in hand, and the runs of
//! a K/V plane a state carries and their copy. A family's form owns only its own layout: which
//! stores it carries, how many rows of each, and its header's fields (`arch/inkling2/state.rs`,
//! `arch/qwen3moe/session/state.rs`, `arch/qwen4exp/state.rs`).
//!
//! No device and no buffer: every function takes plain slices and streams, so each is held by a
//! Mac unit test below and by the form's own tests above it.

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

/// `s` as its bytes.
#[must_use]
pub fn bytes_of<T: Word>(s: &[T]) -> &[u8] {
    // SAFETY: `T` is `f32` or `u16` (sealed above): no padding, every byte initialised, and the
    // byte view borrows `s` for exactly its lifetime.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

/// `s` as its bytes, for a read to fill.
#[must_use]
pub fn bytes_of_mut<T: Word>(s: &mut [T]) -> &mut [u8] {
    // SAFETY: as [`bytes_of`]; every bit pattern is a valid `f32` or `u16`, so any bytes read in
    // are a value, and the view borrows `s` mutably for exactly its lifetime.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

/// The session's own failure while it copied, `family`'s name first.
pub fn engine(family: &str, e: impl Display) -> StateFault {
    StateFault::Engine(format!("{family} session: {e}"))
}

/// The refusal of a save of a session that stands at position 0: a sequence of no positions has no
/// state to keep. It is the request's doing (a slot saved before anything ran in it), so it is
/// [`StateFault::Format`], answered by name with the server up; only a failure that leaves the
/// session in no defined state is [`StateFault::Engine`] ([`engine`]), which ends the server. The
/// server refuses an empty slot before it asks a session (`serve`'s `Slot::save`); this is the
/// session's own answer for any other caller, one for the three forms.
#[must_use]
pub fn nothing_to_save(family: &str) -> StateFault {
    StateFault::Format(format!(
        "{family} session: a save at position 0: there is no state to keep"
    ))
}

/// The `N` bytes of the next word of `r`.
///
/// # Errors
/// The stream's, which ends short as [`StateFault::Io`].
pub fn word<const N: usize>(r: &mut dyn Read) -> Result<[u8; N], StateFault> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

/// `n` as a header word, refused by name past `u32`.
///
/// # Errors
/// [`StateFault::Engine`] naming `what`.
pub fn narrow(family: &str, n: usize, what: &str) -> Result<u32, StateFault> {
    u32::try_from(n).map_err(|_| engine(family, format!("{what} {n} does not fit a header word")))
}

/// The first eight bytes of `r` are `magic`, or the state is not `what` (`an inkling2 sequence
/// state`).
///
/// # Errors
/// [`StateFault::Format`] for other bytes; the stream's for a short one.
pub fn check_magic(r: &mut dyn Read, magic: &[u8; 8], what: &str) -> Result<(), StateFault> {
    let got: [u8; 8] = word(r)?;
    if got == *magic {
        Ok(())
    } else {
        Err(StateFault::Format(format!(
            "not {what} (its first bytes are not the tag)"
        )))
    }
}

/// The next little-endian `u32` of `r` is `want`, or the state's `name` is refused by name.
///
/// # Errors
/// [`StateFault::Format`] for another value; the stream's for a short one.
pub fn expect_u32(r: &mut dyn Read, name: &str, want: u64) -> Result<(), StateFault> {
    let got = u64::from(u32::from_le_bytes(word(r)?));
    if got == want {
        Ok(())
    } else {
        Err(StateFault::Format(format!(
            "the state's {name} is {got}; this session's is {want}"
        )))
    }
}

/// The next little-endian `u64` of `r`, the rows of the session's cache, is `want`, or the state's
/// cache is refused by its rows.
///
/// # Errors
/// [`StateFault::Format`] for another count; the stream's for a short one.
pub fn expect_cache_rows(r: &mut dyn Read, want: u64) -> Result<(), StateFault> {
    let got = u64::from_le_bytes(word(r)?);
    if got == want {
        Ok(())
    } else {
        Err(StateFault::Format(format!(
            "the state's cache is {got} rows; this session's is {want}"
        )))
    }
}

/// The positions `state` holds, its header read by `read_header` and its length held against
/// `bytes_at`, the bytes a state of those positions is; nothing is read past the header. A state
/// that ends inside its `header_bytes` is no state of this form: [`StateFault::Format`], not the
/// stream's [`StateFault::Io`], which only a restore over a stream can meet.
///
/// # Errors
/// [`StateFault::Format`] for bytes that are no state of the session `read_header` holds them
/// against.
pub fn peek(
    state: &[u8],
    header_bytes: u64,
    read_header: impl FnOnce(&mut &[u8]) -> Result<u32, StateFault>,
    bytes_at: impl FnOnce(u32) -> u64,
) -> Result<u32, StateFault> {
    let mut r = state;
    let at = match read_header(&mut r) {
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

/// The element ranges of rows `0 .. at` of a K or V plane of `heads` key heads of `rows` rows of
/// `width` elements each, laid `[head][row][width]`: one run a head, in head order. The rows a
/// sequence of `at` positions holds in a plane that gives every position its own row.
#[must_use]
pub fn plane_runs(heads: usize, rows: usize, width: usize, at: usize) -> Vec<Range<usize>> {
    (0..heads)
        .map(|h| h * rows * width..(h * rows + at) * width)
        .collect()
}

/// The runs of `plane` written to `out` as bytes, in order.
///
/// # Errors
/// [`StateFault::Engine`] for a run past the plane; the stream's.
pub fn write_runs<T: Word>(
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

/// The runs of `plane` read from `input`, in order, over the bytes already there.
///
/// # Errors
/// [`StateFault::Engine`] for a run past the plane; the stream's, which ends short as
/// [`StateFault::Io`].
pub fn read_runs<T: Word>(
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The words a header is made of are read little endian and compared by name, and a short
    /// stream is the stream's own fault. A word that differs is refused with its name and both
    /// values: an always-OK `expect_u32` is caught here, not only by a family's own test.
    /// Mutants: the comparison in `expect_u32` or `expect_cache_rows` dropped; the name left out;
    /// the values swapped in the message.
    #[test]
    fn a_header_word_that_differs_is_refused_by_its_name() {
        let mut r: &[u8] = &[7, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0];
        expect_u32(&mut r, "taps", 7).expect("the word is 7");
        match expect_cache_rows(&mut r, 8) {
            Err(StateFault::Format(m)) => {
                assert_eq!(m, "the state's cache is 9 rows; this session's is 8");
            }
            other => panic!("a refusal by name, not {other:?}"),
        }
        let bytes = 7u32.to_le_bytes();
        assert!(expect_u32(&mut bytes.as_slice(), "taps", 7).is_ok());
        let said = expect_u32(&mut bytes.as_slice(), "taps", 8).expect_err("differs");
        assert!(
            matches!(said, StateFault::Format(m) if m == "the state's taps is 7; this session's is 8")
        );
        assert!(matches!(
            expect_u32(&mut &[1u8, 2][..], "taps", 1),
            Err(StateFault::Io(_))
        ));
        assert!(matches!(
            expect_cache_rows(&mut &[1u8, 2][..], 1),
            Err(StateFault::Io(_))
        ));
        assert!(matches!(
            check_magic(&mut &b"XXXXXXXX"[..], b"BLTESTSQ", "a test sequence state"),
            Err(StateFault::Format(m)) if m.starts_with("not a test sequence state")
        ));
        assert!(check_magic(&mut &b"BLTESTSQ"[..], b"BLTESTSQ", "a test sequence state").is_ok());
        assert!(narrow("test", u32::MAX as usize, "x").is_ok());
        assert!(matches!(
            narrow("test", u32::MAX as usize + 1, "x"),
            Err(StateFault::Engine(m)) if m.starts_with("test session: x")
        ));
    }

    /// A save at position 0 is the request's refusal, never the session's own fault: a `Format`
    /// that names the family and the position, which the server answers with itself up. Mutant:
    /// the refusal built as [`StateFault::Engine`] (the Mac forms' old arm, which ended the server).
    #[test]
    fn a_save_at_position_zero_is_a_format_refusal_by_name() {
        match nothing_to_save("test") {
            StateFault::Format(m) => assert_eq!(
                m,
                "test session: a save at position 0: there is no state to keep"
            ),
            other => panic!("a Format refusal, not {other:?}"),
        }
    }

    /// `peek` answers the positions of a whole state and a `Format` fault for every cut of it,
    /// inside the header and short of or past the length. Mutants: the length check dropped; a
    /// short header left as the stream's `Io`.
    #[test]
    fn peek_refuses_every_cut_state_by_name() {
        // A header of one `u32` of positions, then three bytes a position.
        let read = |r: &mut &[u8]| expect_u32(r, "at", 4).map(|()| 4);
        let size = |at: u32| 4 + 3 * u64::from(at);
        let mut whole = 4u32.to_le_bytes().to_vec();
        whole.extend([0u8; 12]);
        assert_eq!(peek(&whole, 4, read, size).expect("a whole state"), 4);
        for n in 0..4 {
            match peek(&whole[..n], 4, read, size) {
                Err(StateFault::Format(m)) => {
                    assert!(m.contains("short of its 4-byte header"), "{m}")
                }
                other => panic!("a cut of {n} bytes is a Format fault, not {other:?}"),
            }
        }
        for n in [4, 10, 15] {
            match peek(&whole[..n], 4, read, size) {
                Err(StateFault::Format(m)) => assert!(m.contains("bytes; one of 4"), "{m}"),
                other => panic!("a state cut at {n} is a Format fault, not {other:?}"),
            }
        }
        let mut long = whole.clone();
        long.push(0);
        assert!(matches!(
            peek(&long, 4, read, size),
            Err(StateFault::Format(_))
        ));
    }

    /// The runs of rows `0 .. at` of a plane of 3 heads of 5 rows of 2 elements, by hand: head
    /// `h` starts at element `h · 10`, and a run is `at · 2` elements; and a plane of 3 heads of
    /// 10 rows of 4 elements at 5 rows, an empty `at` and a full one. Mutants: the rows of a head
    /// taken as `at` where the plane has `rows`; a run that starts at the head's row `at`; one
    /// head fewer.
    #[test]
    fn a_plane_carries_rows_zero_to_at_of_every_head() {
        assert_eq!(plane_runs(3, 5, 2, 3), vec![0..6, 10..16, 20..26]);
        assert_eq!(plane_runs(3, 5, 2, 5), vec![0..10, 10..20, 20..30]);
        assert_eq!(plane_runs(1, 5, 2, 1), vec![0..2]);
        assert_eq!(plane_runs(3, 10, 4, 5), vec![0..20, 40..60, 80..100]);
        assert_eq!(plane_runs(2, 7, 1, 0), vec![0..0, 7..7]);
        assert_eq!(plane_runs(1, 7, 2, 7), vec![0..14]);
    }

    /// Runs written then read back into other stores reproduce the runs and touch nothing else;
    /// the bytes written are the runs' elements, little endian, in order; a run past the plane
    /// is a named fault both ways and a short stream is the stream's. Mutants: a read at another
    /// place than the write took the bytes from; a read one element short.
    #[test]
    fn runs_written_and_read_back_touch_only_the_runs() {
        let from: Vec<u16> = (0..30).map(|i| i * 7 + 1).collect();
        let runs = plane_runs(3, 5, 2, 2);
        let mut out = Vec::new();
        write_runs("test", &mut out, &from, &runs).expect("a write");
        assert_eq!(out.len(), 3 * 2 * 2 * 2);
        assert_eq!(
            &out[..4],
            &[1, 0, 8, 0],
            "the first two elements, little endian"
        );
        let mut into = vec![0xFFFFu16; 30];
        read_runs("test", &mut out.as_slice(), &mut into, &runs).expect("a read");
        for (i, (&a, &b)) in from.iter().zip(&into).enumerate() {
            let held = runs.iter().any(|r| r.contains(&i));
            assert_eq!(b, if held { a } else { 0xFFFF }, "element {i}");
        }
        let past = std::slice::from_ref(&(0..40usize));
        assert!(matches!(
            write_runs("test", &mut Vec::new(), &from, past),
            Err(StateFault::Engine(m)) if m.contains("lies past its plane")
        ));
        assert!(matches!(
            read_runs("test", &mut &[0u8; 80][..], &mut into, past),
            Err(StateFault::Engine(m)) if m.contains("lies past its plane")
        ));
        assert!(matches!(
            read_runs("test", &mut &[0u8; 3][..], &mut into, &runs),
            Err(StateFault::Io(_))
        ));
    }
}
