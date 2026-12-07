//! The Inkling 2 session's sequence as host bytes ([`runtime::seqbytes::SeqBytes`]): what the
//! server's prompt cache holds and a cache file keeps, so a request that shares a prefix with a
//! saved sequence restores its rows instead of prompting them again.
//!
//! The state is what a step at the position reads and no more: each visit's conv ring whole, then
//! its K rows and its V rows, every key head's. A windowless visit's plane holds every position,
//! so rows `0 .. at` go; a windowed visit's plane is a ring the cache outruns, so the `window − 1`
//! keys below `at` go ([`Session::window_ranges`], the rows a checkpoint copies), and a ring that
//! holds a row a position goes as a plane does. Every buffer is `StorageModeShared`, so a save is
//! the host's copy of those pages to the stream, and a restore reads the stream into them, after
//! the stream is waited out: no staging buffer, no device copy.
//!
//! The bytes open with a header (the tag, the version, the session's geometry and the position),
//! which a restore and [`SeqBytes::peek`] compare with the session's own before anything is
//! written: a state of another cache size, window, visit layout or version is refused by name.
//! The model's weights are no part of the header; a cache file carries the model's digest in its
//! manifest (`serve::cachefile::Identity`), compared before any entry is read.
//!
//! A restore leaves the session at the saved position with no checkpoint below it, so a cut keeps
//! the position itself or nothing; the prompt call that follows takes its own at its start.

use std::io::{Read, Write};
use std::ops::Range;

use runtime::seqbytes::{SeqBytes, StateFault};

use super::{Session, Stream};
use crate::inkling2_geom::{HEAD, KV_HEADS};

/// The byte form's tag and version.
pub const FORMAT: &str = "inkling2-seq-v1";

/// The first eight bytes of a state.
const MAGIC: [u8; 8] = *b"BLINK2SQ";

/// The header's words after the magic, in order: version, ring rows, window, taps, key heads,
/// head width, conv channels, visits (u32 each), then the cache's rows (u64), the positions (u32)
/// and a byte a visit that is 1 where the visit is windowed.
const VERSION: u32 = 1;

/// A word whose every bit pattern is a value and which has no padding: the two kinds of store the
/// session keeps (`f32` conv rings, `u16` K and V rows), copied as their bytes.
trait Word: Copy {}
impl Word for f32 {}
impl Word for u16 {}

fn bytes_of<T: Word>(s: &[T]) -> &[u8] {
    // SAFETY: `T` is `f32` or `u16` (sealed above): no padding, every byte initialised, and the
    // byte view borrows `s` for exactly its lifetime.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

fn bytes_of_mut<T: Word>(s: &mut [T]) -> &mut [u8] {
    // SAFETY: as [`bytes_of`]; every bit pattern is a valid `f32` or `u16`, so any bytes read in
    // are a value, and the view borrows `s` mutably for exactly its lifetime.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

fn engine(e: impl std::fmt::Display) -> StateFault {
    StateFault::Engine(format!("inkling2 session: {e}"))
}

/// The word `n` read from `r`, little endian.
fn word<const N: usize>(r: &mut dyn Read) -> Result<[u8; N], StateFault> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

impl Session {
    /// The element ranges of one visit's K (and V) plane a state at `at` carries, every key
    /// head's in order.
    fn state_runs(&self, windowed: bool, at: u32) -> Vec<Range<usize>> {
        if windowed && let Some(ranges) = self.window_ranges(at) {
            return ranges;
        }
        let rows = self.checked.plane_rows(windowed);
        (0..KV_HEADS)
            .map(|h| h * rows * HEAD..(h * rows + at as usize) * HEAD)
            .collect()
    }

    /// The header's bytes: the magic, the nine words and a byte a visit.
    fn header_bytes(&self) -> u64 {
        (MAGIC.len() + 8 * 4 + 8 + 4 + self.checked.visits.len()) as u64
    }

    /// The bytes a state of `at` positions holds.
    fn state_bytes_at(&self, at: u32) -> u64 {
        let conv = (self.checked.taps - 1) * super::check::CONV_CHANNELS * 4;
        let mut n = self.header_bytes();
        for v in &self.checked.visits {
            let words: usize = self.state_runs(v.windowed, at).iter().map(Range::len).sum();
            n += (conv + 2 * words * 2) as u64;
        }
        n
    }

    /// The header of a state of `at` positions.
    fn write_header(&self, out: &mut dyn Write, at: u32) -> Result<(), StateFault> {
        let c = &self.checked;
        out.write_all(&MAGIC)?;
        for w in [
            VERSION,
            narrow(c.ring_rows, "ring rows")?,
            narrow(c.window, "window")?,
            narrow(c.taps, "taps")?,
            KV_HEADS as u32,
            HEAD as u32,
            super::check::CONV_CHANNELS as u32,
            narrow(c.visits.len(), "visits")?,
        ] {
            out.write_all(&w.to_le_bytes())?;
        }
        out.write_all(&(c.ctx as u64).to_le_bytes())?;
        out.write_all(&at.to_le_bytes())?;
        let flags: Vec<u8> = c.visits.iter().map(|v| u8::from(v.windowed)).collect();
        out.write_all(&flags)?;
        Ok(())
    }

    /// The header read from `r` and held against this session's own: the positions it names, or
    /// the first field that differs, by name.
    fn read_header(&self, r: &mut dyn Read) -> Result<u32, StateFault> {
        let c = &self.checked;
        let magic: [u8; 8] = word(r)?;
        if magic != MAGIC {
            return Err(StateFault::Format(
                "not an inkling2 sequence state (its first bytes are not the tag)".to_owned(),
            ));
        }
        let mut get = |name: &str, want: u64| -> Result<(), StateFault> {
            let got = u64::from(u32::from_le_bytes(word(r)?));
            if got == want {
                Ok(())
            } else {
                Err(StateFault::Format(format!(
                    "the state's {name} is {got}; this session's is {want}"
                )))
            }
        };
        get("version", u64::from(VERSION))?;
        get("ring rows", c.ring_rows as u64)?;
        get("window", c.window as u64)?;
        get("taps", c.taps as u64)?;
        get("key heads", KV_HEADS as u64)?;
        get("head width", HEAD as u64)?;
        get("conv channels", super::check::CONV_CHANNELS as u64)?;
        get("visits", c.visits.len() as u64)?;
        let ctx = u64::from_le_bytes(word(r)?);
        if ctx != c.ctx as u64 {
            return Err(StateFault::Format(format!(
                "the state's cache is {ctx} rows; this session's is {}",
                c.ctx
            )));
        }
        let at = u32::from_le_bytes(word(r)?);
        if at == 0 || at as usize > c.ctx {
            return Err(StateFault::Format(format!(
                "the state holds {at} positions of a cache of {} rows",
                c.ctx
            )));
        }
        let mut flags = vec![0u8; c.visits.len()];
        r.read_exact(&mut flags)?;
        let own: Vec<u8> = c.visits.iter().map(|v| u8::from(v.windowed)).collect();
        if flags != own {
            return Err(StateFault::Format(
                "the state's visits are windowed otherwise than this session's".to_owned(),
            ));
        }
        Ok(at)
    }

    /// The stores read from `input` into the planes and rings, the session reset first.
    fn restore_stores(&mut self, input: &mut dyn Read, at: u32) -> Result<(), StateFault> {
        self.reset().map_err(engine)?;
        self.stream.sync().map_err(engine)?;
        let runs: Vec<Vec<Range<usize>>> = self
            .checked
            .visits
            .iter()
            .map(|v| self.state_runs(v.windowed, at))
            .collect();
        for (bufs, runs) in self.arena.visits.iter_mut().zip(&runs) {
            // SAFETY: the stream is idle (synced above) and `&mut self` holds the only host
            // access, so nothing reads or writes these pages while the stream fills them.
            unsafe {
                input.read_exact(bytes_of_mut(bufs.ring.pages_mut().as_mut_slice()))?;
                for plane in [&mut bufs.cache_k, &mut bufs.cache_v] {
                    let all = plane.pages_mut().as_mut_slice();
                    for r in runs {
                        let run = all.get_mut(r.clone()).ok_or_else(|| {
                            engine(format!("a state run {r:?} lies past its plane"))
                        })?;
                        input.read_exact(bytes_of_mut(run))?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// `n` as a header word, refused by name past `u32`.
fn narrow(n: usize, what: &str) -> Result<u32, StateFault> {
    u32::try_from(n).map_err(|_| engine(format!("{what} {n} does not fit a header word")))
}

impl SeqBytes for Session {
    fn format(&self) -> &'static str {
        FORMAT
    }

    fn bytes_now(&self) -> u64 {
        self.state_bytes_at(self.pos)
    }

    fn save(&self, out: &mut dyn Write) -> Result<u64, StateFault> {
        if let Some(f) = self.poisoned {
            return Err(engine(format!(
                "a save while the session is poisoned by {f}"
            )));
        }
        if self.pos == 0 {
            return Err(engine("a save at position 0: there is no state to keep"));
        }
        self.stream.sync().map_err(engine)?;
        let at = self.pos;
        self.write_header(out, at)?;
        for (v, bufs) in self.checked.visits.iter().zip(&self.arena.visits) {
            let runs = self.state_runs(v.windowed, at);
            // SAFETY: the stream is idle (synced above), and the arena's device work and host
            // writes all go through `&mut self`, which the borrow of `&self` here excludes:
            // nothing writes these pages while they are read.
            unsafe {
                out.write_all(bytes_of(bufs.ring.pages().as_slice()))?;
                for plane in [&bufs.cache_k, &bufs.cache_v] {
                    let all = plane.pages().as_slice();
                    for r in &runs {
                        let run = all.get(r.clone()).ok_or_else(|| {
                            engine(format!("a state run {r:?} lies past its plane"))
                        })?;
                        out.write_all(bytes_of(run))?;
                    }
                }
            }
        }
        Ok(self.state_bytes_at(at))
    }

    fn restore(&mut self, input: &mut dyn Read) -> Result<u32, StateFault> {
        let at = self.read_header(input)?;
        match self.restore_stores(input, at) {
            Ok(()) => {
                self.pos = at;
                self.logits_fresh = false;
                self.headless = true;
                Ok(at)
            }
            Err(e) => match self.reset() {
                Ok(()) => Err(e),
                Err(r) => Err(engine(format!("{e}; and the reset after it failed: {r}"))),
            },
        }
    }

    fn peek(&self, state: &[u8]) -> Result<u32, StateFault> {
        let mut r = state;
        let at = self.read_header(&mut r)?;
        let want = self.state_bytes_at(at);
        if state.len() as u64 != want {
            return Err(StateFault::Format(format!(
                "the state is {} bytes; one of {at} positions of this session is {want}",
                state.len()
            )));
        }
        Ok(at)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use model_hf::ModelFile;
    use runtime::{Out, Target, Want};

    use super::*;
    use crate::device::MetalDevice;
    use crate::kernels::NvfpLayout;

    /// `n` ids of the vocabulary's body, one deterministic stream: a prompt whose rows are
    /// nobody's text, so the probe's positions are the only thing it names.
    fn ids(n: usize, vocab: usize) -> Vec<u32> {
        let mut x = 0x9E37_79B9u32;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                1000 + (x >> 8) % (vocab as u32 - 2000)
            })
            .collect()
    }

    /// The next `steps` ids and the logits row of each, greedy from `first`.
    fn run(s: &mut Session, first: u32, steps: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
        let (mut picked, mut rows) = (Vec::new(), Vec::new());
        let mut at = first;
        for _ in 0..steps {
            let out = Target::step(s, at, Want::Logits).expect("a step");
            let Out::Logits { argmax, row } = out else {
                panic!("a logits step answers logits");
            };
            picked.push(argmax);
            rows.push(row.to_vec());
            at = argmax;
        }
        (picked, rows)
    }

    /// The probe of the sequence's byte form on the Mini (`$BLOOMERY_REF_MODEL` names the
    /// Inkling-2-Mini-mlx4 folder, `$BLOOMERY_PROBE_POS` the comma list of positions, default
    /// `2000,8192,32768`): for each position a prompt, a save, a straight run of 6 steps, a reset,
    /// a restore and the same 6 steps; the ids and every logits row must be bit equal. The ms are
    /// `[side reading, no lease]`.
    #[test]
    #[ignore = "needs $BLOOMERY_REF_MODEL naming the Inkling-2-Mini-mlx4 folder and a Mac that holds it"]
    fn hw_inkling2_state_probe() {
        let dir = std::env::var_os("BLOOMERY_REF_MODEL")
            .map(std::path::PathBuf::from)
            .expect("$BLOOMERY_REF_MODEL names the Inkling-2-Mini-mlx4 folder");
        let positions: Vec<usize> = std::env::var("BLOOMERY_PROBE_POS")
            .unwrap_or_else(|_| "2000,8192,32768".to_owned())
            .split(',')
            .map(|p| p.trim().parse().expect("a position"))
            .collect();
        let ctx = positions.iter().max().copied().expect("a position") + 64;
        let file = ModelFile::open(&dir).expect("the folder opens");
        let instance = Session::instance_of(&file, ctx).expect("the check");
        let device = MetalDevice::open(instance).expect("a device");
        let mut s = Session::open_with(
            &device,
            device.library(),
            &file,
            ctx,
            NvfpLayout::Mxfp8Quads,
        )
        .expect("the session opens");
        let vocab = s.vocab_cut();
        eprintln!(
            "probe: ctx {ctx}, ring rows {}, {} visits, state at 1 position {} bytes",
            s.checked.ring_rows,
            s.checked.visits.len(),
            s.state_bytes_at(1)
        );
        for p in positions {
            s.reset().expect("reset");
            let prompt = ids(p, vocab);
            let t = Instant::now();
            let first = Target::prompt(&mut s, &prompt, Want::Argmax)
                .expect("the prompt")
                .argmax();
            let prefill_ms = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(s.pos() as usize, p);
            let predicted = s.bytes_now();
            let t = Instant::now();
            let mut bytes = Vec::with_capacity(predicted as usize);
            let wrote = s.save(&mut bytes).expect("a save");
            let save_ms = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(wrote, predicted, "bytes_now is what save writes");
            assert_eq!(bytes.len() as u64, predicted);
            let peeked = s.peek(&bytes).expect("peek");
            assert_eq!(peeked as usize, p);
            let (ids_a, rows_a) = run(&mut s, first, 6);
            s.reset().expect("reset");
            let t = Instant::now();
            let at = s.restore(&mut bytes.as_slice()).expect("a restore");
            let restore_ms = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(at as usize, p);
            assert_eq!(s.pos() as usize, p);
            let (ids_b, rows_b) = run(&mut s, first, 6);
            let ids_equal = ids_a == ids_b;
            let rows_equal = rows_a.iter().zip(&rows_b).all(|(a, b)| {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
            });
            eprintln!(
                "probe P={p} bytes={predicted} prefill_ms={prefill_ms:.1} save_ms={save_ms:.1} \
                 restore_ms={restore_ms:.1} ids_equal={ids_equal} logits_equal={rows_equal} \
                 ids={ids_a:?} [side reading, no lease]"
            );
            assert!(
                ids_equal,
                "P={p}: the continued ids differ: {ids_a:?} vs {ids_b:?}"
            );
            assert!(rows_equal, "P={p}: a continued logits row differs");
            // A state refused by name before anything is touched.
            let mut bad = bytes[..64].to_vec();
            bad[3] ^= 0xFF;
            assert!(matches!(s.peek(&bad), Err(StateFault::Format(_))));
            assert!(matches!(
                s.peek(&bytes[..bytes.len() - 1]),
                Err(StateFault::Format(_))
            ));
        }
    }
}
