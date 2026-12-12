//! The MTP draft's parked state as bytes: what a sequence's byte form carries of the draft beside
//! the target's rows, so a restored sequence drafts on where the saved one stood.
//!
//! The draft's store (its K/V rows for the positions it has walked) and the rows waiting for its
//! next walk (a [`Parked`]: the refresh's ids, where its hidden rows sit, or why the draft
//! proposes nothing) are all the window holds of a sequence between two calls. A host writes its
//! store and the hidden rows the waiting rows read ([`waiting`]); this module writes and reads the
//! window's own part, the policy values, and holds them against the state they are put back on.
//!
//! The form of the policy part, little-endian:
//!
//! ```text
//! skip          u8   0: none, 1..=4: SKIPS[code - 1], 255: a reason of the engine's own
//! refresh       u8   0: none | 1, then ids (u32 count, u32 each), first position (u32),
//!                    arena (u8 code), first row (u32)
//! last unit     u8   0: none | 1, then arena (u8 code), rows (u32)
//! ```

use std::io::{Read, Write};

use super::{Parked, Refresh, SKIPS};
use crate::seqbytes::StateFault;

/// Why a draft is off after a sequence that was saved with it off was put back: the saved sequence
/// carried a skip of the engine's own (a step that read the logits row, a cut the draft could not
/// rejoin, an image), which no store rows repair.
pub const SAVED_OFF: &str = "the sequence was saved with its draft off: a draft proposes again \
                             from the first request that starts at position 0";

/// Why a draft is off after a state with no draft side was put back: the state was saved by a
/// server with no draft, and the draft's store cannot be rebuilt without the target's hidden rows,
/// which the state does not hold.
pub const NO_SIDE: &str = "the restored state carries no draft side (it was saved with no MTP \
                           draft): the draft proposes again from the first request that starts \
                           at position 0";

/// Why a draft is off after a state whose draft side is of another kind of draft (a lookup's) was
/// put back: that side holds no store of this draft, which cannot be rebuilt without the target's
/// hidden rows either.
pub const OTHER_KIND: &str = "the restored state carries the draft side of another kind of draft \
                              (a lookup's), which holds no MTP store: the draft proposes again \
                              from the first request that starts at position 0";

/// The code a skip has in the form.
const OWN: u8 = 255;

fn bad(m: impl Into<String>) -> StateFault {
    StateFault::Format(format!("a draft side: {}", m.into()))
}

/// The code of `why` in the form: `SKIPS`' place plus one, [`OWN`] for any other reason.
#[must_use]
pub fn skip_code(why: Option<&'static str>) -> u8 {
    match why {
        None => 0,
        Some(w) => SKIPS
            .iter()
            .position(|&s| s == w)
            .and_then(|i| u8::try_from(i + 1).ok())
            .unwrap_or(OWN),
    }
}

/// The skip a code names: the window's own reason by its place, [`SAVED_OFF`] for a reason of the
/// engine's.
///
/// # Errors
///
/// [`StateFault::Format`] for a code no form names.
pub fn skip_of(code: u8) -> Result<Option<&'static str>, StateFault> {
    match code {
        0 => Ok(None),
        OWN => Ok(Some(SAVED_OFF)),
        c => SKIPS
            .get(usize::from(c) - 1)
            .copied()
            .map(Some)
            .ok_or_else(|| bad(format!("a skip of code {c}"))),
    }
}

/// The rows of the target's arenas the waiting rows of `p` read, in the order a host writes their
/// hidden rows: the refresh's rows as (arena, first row, rows), then the last unit's last row.
#[must_use]
pub fn waiting<A: Copy>(p: &Parked<A>) -> Vec<(A, usize, usize)> {
    let mut v = Vec::new();
    if let Some(r) = &p.next {
        v.push((r.walk, r.first, r.tokens.len()));
    }
    if let Some((walk, rows)) = p.last_unit {
        v.push((walk, rows - 1, 1));
    }
    v
}

/// The bytes [`put`] writes for `p`.
#[must_use]
pub fn len<A: Copy>(p: &Parked<A>) -> u64 {
    let refresh = p
        .next
        .as_ref()
        .map_or(0, |r| 4 + 4 * r.tokens.len() + 4 + 1 + 4);
    let unit = if p.last_unit.is_some() { 1 + 4 } else { 0 };
    (1 + 1 + refresh + 1 + unit) as u64
}

/// `p`'s policy part, `code` naming each arena.
///
/// # Errors
///
/// The stream's, or a count past `u32`.
pub fn put<A: Copy>(
    out: &mut dyn Write,
    p: &Parked<A>,
    code: impl Fn(A) -> u8,
) -> Result<(), StateFault> {
    let word = |n: usize| {
        u32::try_from(n)
            .map(u32::to_le_bytes)
            .map_err(|_| StateFault::Engine(format!("a draft side: a count of {n}")))
    };
    out.write_all(&[skip_code(p.skip)])?;
    match &p.next {
        None => out.write_all(&[0])?,
        Some(r) => {
            out.write_all(&[1])?;
            out.write_all(&word(r.tokens.len())?)?;
            for &t in &r.tokens {
                out.write_all(&t.to_le_bytes())?;
            }
            out.write_all(&r.pos0.to_le_bytes())?;
            out.write_all(&[code(r.walk)])?;
            out.write_all(&word(r.first)?)?;
        }
    }
    match p.last_unit {
        None => out.write_all(&[0])?,
        Some((walk, rows)) => {
            out.write_all(&[1, code(walk)])?;
            out.write_all(&word(rows)?)?;
        }
    }
    Ok(())
}

fn byte(r: &mut dyn Read) -> Result<u8, StateFault> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn word(r: &mut dyn Read) -> Result<u32, StateFault> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

/// The policy part [`put`] wrote, held against a state of `at` positions: `arena` the kind and
/// the row capacity of each code. Refused by name for an unknown code, a refresh that does not end
/// at the position after the state's (the call that joins it would skip), rows outside their
/// arena, a last unit of no rows, or waiting rows beside a skip.
///
/// # Errors
///
/// [`StateFault::Format`] for a part that is no draft's of this state; the stream's for a short
/// one.
pub fn take<A: Copy>(
    r: &mut dyn Read,
    at: u32,
    arena: impl Fn(u8) -> Option<(A, usize)>,
) -> Result<Parked<A>, StateFault> {
    let skip = skip_of(byte(r)?)?;
    let arena_of = |c: u8| arena(c).ok_or_else(|| bad(format!("an arena of code {c}")));
    let next = match byte(r)? {
        0 => None,
        1 => {
            let n = word(r)? as usize;
            // A refresh holds a walk's rows; a count a state cannot hold is refused before the
            // ids are read into a buffer made of it.
            if n > at as usize + 1 {
                return Err(bad(format!(
                    "a refresh of {n} rows on a state of {at} positions"
                )));
            }
            let mut tokens = Vec::with_capacity(n);
            for _ in 0..n {
                tokens.push(word(r)?);
            }
            let pos0 = word(r)?;
            let (walk, cap) = arena_of(byte(r)?)?;
            let first = word(r)? as usize;
            if u64::from(pos0) + n as u64 != u64::from(at) + 1 {
                return Err(bad(format!(
                    "a refresh of {n} rows from position {pos0} on a state of {at} positions"
                )));
            }
            if first.checked_add(n).is_none_or(|end| end > cap) {
                return Err(bad("a refresh outside its arena"));
            }
            Some(Refresh {
                tokens,
                pos0,
                walk,
                first,
            })
        }
        c => return Err(bad(format!("a refresh of code {c}"))),
    };
    let last_unit = match byte(r)? {
        0 => None,
        1 => {
            let (walk, cap) = arena_of(byte(r)?)?;
            let rows = word(r)? as usize;
            if rows == 0 || rows > cap {
                return Err(bad(format!(
                    "a last unit of {rows} rows in an arena of {cap}"
                )));
            }
            Some((walk, rows))
        }
        c => return Err(bad(format!("a last unit of code {c}"))),
    };
    if skip.is_some() && (next.is_some() || last_unit.is_some()) {
        return Err(bad("waiting rows beside a skip"));
    }
    Ok(Parked {
        next,
        last_unit,
        skip,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Ar {
        Step,
        Rows,
    }

    fn code(a: Ar) -> u8 {
        a as u8
    }

    fn arena(c: u8) -> Option<(Ar, usize)> {
        match c {
            0 => Some((Ar::Step, 1)),
            1 => Some((Ar::Rows, 8)),
            _ => None,
        }
    }

    fn round(p: &Parked<Ar>, at: u32) -> Result<Parked<Ar>, StateFault> {
        let mut bytes = Vec::new();
        put(&mut bytes, p, code).expect("a write");
        assert_eq!(bytes.len() as u64, len(p), "the length the form reports");
        take(&mut bytes.as_slice(), at, arena)
    }

    fn refresh(tokens: &[u32], pos0: u32, walk: Ar, first: usize) -> Refresh<Ar> {
        Refresh {
            tokens: tokens.to_vec(),
            pos0,
            walk,
            first,
        }
    }

    /// A refresh in the verify's arena, a refresh in the step's, a last unit and every skip of the
    /// window come back as they went, and the rows each waits on are named in order.
    #[test]
    fn a_parked_state_comes_back_as_it_went() {
        let verify = Parked {
            next: Some(refresh(&[7, 9], 10, Ar::Rows, 3)),
            last_unit: None,
            skip: None,
        };
        let back = round(&verify, 11).expect("a refresh of two rows ending at 12");
        assert_eq!(back.next.as_ref().expect("a refresh").tokens, [7, 9]);
        assert_eq!(back.next.as_ref().expect("a refresh").pos0, 10);
        assert_eq!(back.next.as_ref().expect("a refresh").first, 3);
        assert_eq!(waiting(&verify), [(Ar::Rows, 3, 2)]);

        let step = Parked {
            next: Some(refresh(&[5], 4, Ar::Step, 0)),
            last_unit: None,
            skip: None,
        };
        assert!(round(&step, 4).is_ok());

        let unit = Parked {
            next: None,
            last_unit: Some((Ar::Rows, 4)),
            skip: None,
        };
        let back = round(&unit, 100).expect("a last unit");
        assert_eq!(back.last_unit, Some((Ar::Rows, 4)));
        assert_eq!(waiting(&unit), [(Ar::Rows, 3, 1)]);

        for why in SKIPS {
            let off = Parked::<Ar> {
                next: None,
                last_unit: None,
                skip: Some(why),
            };
            assert_eq!(round(&off, 9).expect("a skip").skip, Some(why));
        }
        let engine = Parked::<Ar> {
            next: None,
            last_unit: None,
            skip: Some("a step that read the logits row"),
        };
        assert_eq!(round(&engine, 9).expect("a skip").skip, Some(SAVED_OFF));
    }

    /// A part that does not fit the state it is put on is refused by name: a refresh ending
    /// elsewhere, rows outside the arena, a last unit of no rows or past the arena, an unknown
    /// arena or skip code, and waiting rows beside a skip.
    ///
    /// Mutant: the refresh's end held as `at` where it is `at + 1`, the arena's capacity not held.
    #[test]
    fn a_part_that_does_not_fit_its_state_is_refused() {
        let ok = Parked {
            next: Some(refresh(&[7, 9], 10, Ar::Rows, 3)),
            last_unit: None,
            skip: None,
        };
        for at in [10, 12] {
            let e = round(&ok, at).expect_err("a refresh that ends elsewhere");
            assert!(e.to_string().contains("on a state of"), "{e}");
        }
        let past = Parked {
            next: Some(refresh(&[7, 9], 10, Ar::Rows, 7)),
            last_unit: None,
            skip: None,
        };
        assert!(round(&past, 11).is_err_and(|e| e.to_string().contains("outside its arena")));
        let nothing = Parked::<Ar> {
            next: None,
            last_unit: Some((Ar::Rows, 0)),
            skip: None,
        };
        assert!(round(&nothing, 5).is_err());
        let wide = Parked::<Ar> {
            next: None,
            last_unit: Some((Ar::Rows, 9)),
            skip: None,
        };
        assert!(round(&wide, 5).is_err());
        let both = Parked {
            next: Some(refresh(&[7], 4, Ar::Step, 0)),
            last_unit: None,
            skip: Some(SKIPS[0]),
        };
        assert!(round(&both, 4).is_err_and(|e| e.to_string().contains("beside a skip")));
        // the first code past the table: the table grows by appending, so the
        // code that no form names is the one after its last
        assert!(skip_of(u8::try_from(SKIPS.len()).unwrap() + 1).is_err());
        assert!(skip_of(u8::try_from(SKIPS.len()).unwrap()).is_ok());
        let mut unknown = Vec::new();
        put(&mut unknown, &ok, |_| 9).expect("a write");
        assert!(take(&mut unknown.as_slice(), 11, arena).is_err());
    }
}
