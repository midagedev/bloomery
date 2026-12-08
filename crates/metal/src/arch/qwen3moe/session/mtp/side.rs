//! The MTP draft's side of the session's byte form ([`runtime::mtp::Host::side_save`]): what a
//! saved sequence carries of the draft beside the target's rows, so a restored sequence drafts on
//! where the saved one stood, with the proposals an uninterrupted run would make.
//!
//! The draft layer's own K/V rows for the positions it has walked, and what the window waits on:
//! the refresh's ids and the target's hidden rows they read ([`runtime::mtp::Parked`]), which the
//! target's own bytes do not hold (a hidden row lives in the arena of the call that left it, and
//! the next call overwrites it). The form, after the engine's kind byte:
//!
//! ```text
//! magic "BLQ3MTPS", version (u32), key heads, head width, cache rows, hidden width (u64 each),
//! the hidden row's reading (u8), the positions the store holds (u32),
//! the window's policy part (`runtime::mtp::side`),
//! the waiting rows' hidden rows (f32 each, in the order `side::waiting` names them),
//! the draft layer's K rows 0 .. held of every key head, then its V rows
//! ```
//!
//! A draft that was off when the sequence was saved carries its reason and nothing else: no store,
//! no rows.
//!
//! Bytes added per position and per sequence [derived]: `2 · kv_heads · head · 2` per held
//! position (the K and V rows of one plane, u16), a fixed header of 49 bytes, the policy part (at
//! most 37 bytes for a refresh of two ids) and one hidden row of `4 · hidden` bytes a waiting row.

use std::io::{Read, Write};

use bloomery_device::Elems;
use runtime::mtp::{Parked, side};
use runtime::seqbytes::StateFault;

use super::{MtpArena, Session};
use crate::arch::qwen3moe::arena::MixerBufs;
use crate::kernels::HiddenRow;
use crate::session::seqform::{
    self, bytes_of, bytes_of_mut, plane_runs, read_runs, word, write_runs,
};

const FAMILY: &str = "qwen3moe draft side";

const MAGIC: [u8; 8] = *b"BLQ3MTPS";

const VERSION: u32 = 1;

/// The bytes before the policy part: the magic, the version, four u64 words, the reading and the
/// held positions.
const HEADER: u64 = 8 + 4 + 4 * 8 + 1 + 4;

/// The arena codes of the form.
const STEP: u8 = 0;
const ROWS: u8 = 1;

fn code(a: MtpArena) -> u8 {
    match a {
        MtpArena::Step => STEP,
        MtpArena::Rows => ROWS,
    }
}

fn refused(m: impl std::fmt::Display) -> StateFault {
    StateFault::Format(format!("a draft side: {m}"))
}

/// What a draft side's bytes depend on of the session: plain numbers, so a test holds them with no
/// device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Geometry {
    kv_heads: usize,
    head: usize,
    ctx: usize,
    hidden: usize,
    /// The rows the rows arena holds.
    cap: usize,
    reading: u8,
}

impl Geometry {
    /// The row capacity of the arena a code names.
    fn arena(&self, c: u8) -> Option<(MtpArena, usize)> {
        match c {
            STEP => Some((MtpArena::Step, 1)),
            ROWS => Some((MtpArena::Rows, self.cap)),
            _ => None,
        }
    }

    /// The positions a side holds: the draft's held positions below the state's, none for a draft
    /// that is off.
    fn held(parked: &Parked<MtpArena>, held: usize, at: u32) -> u32 {
        if parked.skip.is_some() {
            return 0;
        }
        u32::try_from(held.min(at as usize)).expect("a position fits u32")
    }

    /// The bytes of a side of `held` positions for `parked`.
    fn len(&self, parked: &Parked<MtpArena>, held: u32) -> u64 {
        let rows: usize = side::waiting(parked).iter().map(|&(_, _, n)| n).sum();
        let plane: usize = plane_runs(self.kv_heads, self.ctx, self.head, held as usize)
            .iter()
            .map(std::ops::Range::len)
            .sum();
        HEADER + side::len(parked) + (rows * self.hidden * 4) as u64 + (2 * plane * 2) as u64
    }

    fn write_header(&self, out: &mut dyn Write, held: u32) -> Result<(), StateFault> {
        out.write_all(&MAGIC)?;
        out.write_all(&VERSION.to_le_bytes())?;
        for n in [self.kv_heads, self.head, self.ctx, self.hidden] {
            out.write_all(&(n as u64).to_le_bytes())?;
        }
        out.write_all(&[self.reading])?;
        out.write_all(&held.to_le_bytes())?;
        Ok(())
    }

    /// The header read and held against this geometry: the positions the side's store holds, or the
    /// first word that differs, by name.
    fn read_header(&self, r: &mut dyn Read, at: u32) -> Result<u32, StateFault> {
        seqform::check_magic(r, &MAGIC, "a qwen3moe draft side")?;
        seqform::expect_u32(r, "version", u64::from(VERSION))?;
        let names = ["key heads", "head width", "cache rows", "hidden width"];
        let wants = [self.kv_heads, self.head, self.ctx, self.hidden];
        for (name, want) in names.into_iter().zip(wants) {
            let got = u64::from_le_bytes(word(r)?);
            if got != want as u64 {
                return Err(refused(format!(
                    "the draft layer's {name} is {got}; this session's is {want}"
                )));
            }
        }
        let reading = u8::from_le_bytes(word(r)?);
        if reading != self.reading {
            return Err(refused(format!(
                "the hidden row is read as code {reading}; this session reads code {}",
                self.reading
            )));
        }
        let held = u32::from_le_bytes(word(r)?);
        if held > at {
            return Err(refused(format!(
                "the draft's store holds {held} positions of a sequence of {at}"
            )));
        }
        Ok(held)
    }

    /// The parts of a side after its header, read from `r`: the parked state and the number of
    /// hidden rows its waiting rows name.
    fn read_parked(
        &self,
        r: &mut dyn Read,
        at: u32,
    ) -> Result<(Parked<MtpArena>, usize), StateFault> {
        let parked = side::take(r, at, |c| self.arena(c))?;
        let rows = side::waiting(&parked).iter().map(|&(_, _, n)| n).sum();
        Ok((parked, rows))
    }
}

impl Session {
    /// The geometry a draft side depends on, or `None` with no sidecar open.
    fn side_geometry(&self) -> Option<Geometry> {
        let mtp = self.mtp.as_ref()?;
        let a = &self.arena.geom.attn;
        Some(Geometry {
            kv_heads: a.kv_heads,
            head: a.head,
            ctx: self.arena.ctx,
            hidden: self.arena.hidden,
            cap: self.rows.cap,
            reading: match mtp.reading {
                HiddenRow::Pre => 0,
                HiddenRow::Post => 1,
            },
        })
    }

    /// The bytes [`Session::draft_side_save`] writes for `parked`, or `None` with no sidecar open.
    pub(super) fn draft_side_len(&self, parked: &Parked<MtpArena>) -> Option<u64> {
        let g = self.side_geometry()?;
        let held = Geometry::held(parked, self.mtp.as_ref()?.held.get(), self.pos);
        Some(g.len(parked, held))
    }

    /// The hidden row at `row` of the arena `arena`, as the last call left it.
    fn arena_row(&self, arena: MtpArena, row: usize, out: &mut [f32]) -> Result<(), StateFault> {
        let h = self.arena.hidden;
        let (buf, at) = match arena {
            MtpArena::Step => (&self.arena.x, 0),
            MtpArena::Rows => (&self.rows.x, row * h),
        };
        buf.pages()
            .read_at(Elems(at), out)
            .map_err(|e| seqform::engine(FAMILY, e))
    }

    /// The draft's side of the sequence for `parked`, [`Session::draft_side_len`] bytes.
    pub(super) fn draft_side_save(
        &self,
        parked: &Parked<MtpArena>,
        out: &mut dyn Write,
    ) -> Result<(), StateFault> {
        let g = self
            .side_geometry()
            .ok_or_else(|| seqform::engine(FAMILY, "no sidecar is open"))?;
        let mtp = self.mtp.as_ref().expect("checked above");
        self.settle_for_read()
            .map_err(|e| seqform::engine(FAMILY, e))?;
        let held = Geometry::held(parked, mtp.held.get(), self.pos);
        g.write_header(out, held)?;
        side::put(out, parked, code)?;
        let mut row = vec![0.0f32; g.hidden];
        for (arena, first, n) in side::waiting(parked) {
            for r in first..first + n {
                self.arena_row(arena, r, &mut row)?;
                out.write_all(bytes_of(&row))?;
            }
        }
        if held == 0 {
            return Ok(());
        }
        let MixerBufs::Attention(a) = &mtp.bufs.layers[0].mixer else {
            return Err(seqform::engine(FAMILY, "the draft layer is not attention"));
        };
        let runs = plane_runs(g.kv_heads, g.ctx, g.head, held as usize);
        // SAFETY: the stream is idle (`settle_for_read` waited it out) and the planes are written
        // only through `&mut self`, which the borrow of `&self` excludes.
        unsafe {
            write_runs(FAMILY, out, a.k_cache.pages().as_slice(), &runs)?;
            write_runs(FAMILY, out, a.v_cache.pages().as_slice(), &runs)?;
        }
        Ok(())
    }

    /// A draft side checked against the sequence of `at` positions, nothing written: its header
    /// held against this session, its policy part against the state, its length against what its
    /// header and parts say.
    pub(super) fn draft_side_check(&self, at: u32, side: &[u8]) -> Result<(), StateFault> {
        let g = self
            .side_geometry()
            .ok_or_else(|| refused("no sidecar is open: this session drafts nothing"))?;
        let mut r = side;
        let held = g.read_header(&mut r, at)?;
        let (parked, _) = g.read_parked(&mut r, at)?;
        let want = g.len(&parked, if parked.skip.is_some() { 0 } else { held });
        if side.len() as u64 != want {
            return Err(refused(format!(
                "{} bytes where its header and parts make {want}",
                side.len()
            )));
        }
        if parked.skip.is_some() && held != 0 {
            return Err(refused(format!(
                "a draft that is off holds {held} positions of store"
            )));
        }
        Ok(())
    }

    /// The side put back on the sequence of `at` positions the session stands at: the draft layer's
    /// K/V rows, the waiting rows' hidden rows into the arenas they name, the held positions; the
    /// parked state the window takes up.
    pub(super) fn draft_side_restore(
        &mut self,
        at: u32,
        input: &mut dyn Read,
    ) -> Result<Parked<MtpArena>, StateFault> {
        let g = self
            .side_geometry()
            .ok_or_else(|| refused("no sidecar is open: this session drafts nothing"))?;
        let held = g.read_header(input, at)?;
        let (parked, n) = g.read_parked(input, at)?;
        if parked.skip.is_some() && held != 0 {
            return Err(refused(format!(
                "a draft that is off holds {held} positions of store"
            )));
        }
        let mut rows = vec![0.0f32; n * g.hidden];
        input.read_exact(bytes_of_mut(&mut rows))?;
        self.settle_for_read()
            .map_err(|e| seqform::engine(FAMILY, e))?;
        // The store is empty until every part has landed.
        self.mtp.as_mut().expect("checked above").emptied();
        if held > 0 {
            let runs = plane_runs(g.kv_heads, g.ctx, g.head, held as usize);
            let mtp = self.mtp.as_mut().expect("checked above");
            let MixerBufs::Attention(a) = &mut mtp.bufs.layers[0].mixer else {
                return Err(seqform::engine(FAMILY, "the draft layer is not attention"));
            };
            // SAFETY: the stream is idle (`settle_for_read` waited it out) and `&mut self` holds
            // the only host access, so nothing reads or writes these pages while they are filled.
            unsafe {
                read_runs(FAMILY, input, a.k_cache.pages_mut().as_mut_slice(), &runs)?;
                read_runs(FAMILY, input, a.v_cache.pages_mut().as_mut_slice(), &runs)?;
            }
        }
        let mut at_row = 0;
        for (arena, first, count) in side::waiting(&parked) {
            for r in first..first + count {
                let row = &rows[at_row * g.hidden..(at_row + 1) * g.hidden];
                at_row += 1;
                let (buf, to) = match arena {
                    MtpArena::Step => (&mut self.arena.x, 0),
                    MtpArena::Rows => (&mut self.rows.x, r * g.hidden),
                };
                buf.write_at(Elems(to), row)
                    .map_err(|e| seqform::engine(FAMILY, e))?;
            }
        }
        self.mtp
            .as_mut()
            .expect("checked above")
            .held
            .set(held as usize);
        Ok(parked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runtime::mtp::Refresh;

    fn geometry() -> Geometry {
        Geometry {
            kv_heads: 2,
            head: 3,
            ctx: 20,
            hidden: 4,
            cap: 8,
            reading: 1,
        }
    }

    fn verify_refresh() -> Parked<MtpArena> {
        Parked {
            next: Some(Refresh {
                tokens: vec![7, 9],
                pos0: 10,
                walk: MtpArena::Rows,
                first: 1,
            }),
            last_unit: None,
            skip: None,
        }
    }

    /// The header's every word is held by name against the session's, and the positions a side
    /// holds cannot pass the state's.
    ///
    /// Mutant: a comparison dropped, or the held positions allowed past the sequence.
    #[test]
    fn the_header_is_held_word_by_word() {
        let g = geometry();
        let mut bytes = Vec::new();
        g.write_header(&mut bytes, 11).expect("a header");
        assert_eq!(bytes.len() as u64, HEADER);
        assert_eq!(g.read_header(&mut bytes.as_slice(), 11).expect("held"), 11);
        let e = g
            .read_header(&mut bytes.as_slice(), 10)
            .expect_err("a store past the sequence");
        assert!(
            e.to_string().contains("11 positions of a sequence of 10"),
            "{e}"
        );
        for (name, mutate) in [
            ("key heads", Geometry { kv_heads: 3, ..g }),
            ("head width", Geometry { head: 4, ..g }),
            ("cache rows", Geometry { ctx: 21, ..g }),
            ("hidden width", Geometry { hidden: 5, ..g }),
        ] {
            let e = mutate
                .read_header(&mut bytes.as_slice(), 11)
                .expect_err("another geometry");
            assert!(e.to_string().contains(name), "{name}: {e}");
        }
        let other = Geometry { reading: 0, ..g };
        assert!(
            other
                .read_header(&mut bytes.as_slice(), 11)
                .is_err_and(|e| e.to_string().contains("hidden row is read as code"))
        );
        let mut wrong = bytes.clone();
        wrong[0] ^= 1;
        assert!(g.read_header(&mut wrong.as_slice(), 11).is_err());
    }

    /// The bytes a side holds by hand: the header, the policy part, a hidden row for each waiting
    /// row and the K and V rows of every key head up to the held positions; a draft that is off
    /// holds its reason alone.
    ///
    /// Mutant: the plane's rows counted as the cache's, a hidden row left out, the off draft's
    /// store counted.
    #[test]
    fn the_length_is_what_the_parts_make() {
        let g = geometry();
        let parked = verify_refresh();
        // header 49; policy: skip 1, refresh flag 1, count 4, two ids 8, first position 4, arena 1,
        // first row 4, last unit flag 1 = 24; two rows of 4 f32 = 32; 11 positions of 2 heads of 3
        // u16, twice = 2 · 66 · 2 = 264.
        assert_eq!(g.len(&parked, 11), 49 + 24 + 32 + 264);
        let off = Parked::<MtpArena> {
            next: None,
            last_unit: None,
            skip: Some(runtime::mtp::SKIPS[0]),
        };
        assert_eq!(g.len(&off, 0), 49 + 3);
        assert_eq!(Geometry::held(&off, 50, 40), 0);
        assert_eq!(Geometry::held(&parked, 50, 40), 40);
        assert_eq!(Geometry::held(&parked, 12, 40), 12);
    }

    /// A side is read back by its parts: the header, the policy part held against the state, and
    /// the arenas' capacities by code.
    #[test]
    fn a_policy_part_is_read_against_the_state() {
        let g = geometry();
        let parked = verify_refresh();
        let mut bytes = Vec::new();
        side::put(&mut bytes, &parked, code).expect("a part");
        let (back, rows) = g
            .read_parked(&mut bytes.as_slice(), 11)
            .expect("a refresh of two rows ending at 12");
        assert_eq!(rows, 2);
        assert_eq!(back.next.expect("a refresh").first, 1);
        // The rows arena holds 8 rows: a refresh from row 7 does not fit it.
        let mut past = parked.clone();
        past.next.as_mut().expect("a refresh").first = 7;
        let mut bytes = Vec::new();
        side::put(&mut bytes, &past, code).expect("a part");
        assert!(g.read_parked(&mut bytes.as_slice(), 11).is_err());
    }
}
