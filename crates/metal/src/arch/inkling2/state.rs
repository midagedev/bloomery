//! The Inkling 2 session's sequence as host bytes ([`runtime::seqbytes::SeqBytes`]): what the
//! server's prompt cache holds and a cache file keeps, so a request that shares a prefix with a
//! saved sequence restores its rows instead of prompting them again.
//!
//! The state is what a step at the position reads and no more: each visit's conv ring whole, then
//! its K rows and its V rows, every key head's. A windowless visit's plane holds every position,
//! so rows `0 .. at` go; a windowed visit's plane is a ring the cache outruns, so the keys the
//! next position reads go: below the window (`at < window`) the rows `0 .. at`, the sequence's
//! every key, and from the window on the `window − 1` keys below `at` ([`window_element_ranges`],
//! the rows a checkpoint copies), and a ring that holds a row a position goes as a plane does. A
//! sequence of one position is then four conv rings and one row of each plane, not the window's
//! rows of every ring. Every buffer is `StorageModeShared`, so a save is the host's copy of those
//! pages to the stream, and a restore reads the stream into them, after the stream is waited out:
//! no staging buffer, no device copy.
//!
//! The bytes open with a header (the tag, the version, the session's geometry and the position),
//! which a restore and [`SeqBytes::peek`] compare with the session's own before anything is
//! written: a state of another cache size, window, visit layout or version is refused by name.
//! The model's weights are no part of the header, nor of a slot file (a state saved under
//! another checkpoint of the same shape is not told apart); a cache file carries the model's
//! digest in its manifest (`serve::cachefile::Identity`), compared before any entry is read.
//!
//! The geometry the layout depends on is [`Shape`], a plain description with no device: the
//! header's checks, the rows a state carries and its size are its methods, so a Mac test holds
//! them without a session. The session only hands over its buffers' pages.
//!
//! A restore leaves the session at the saved position with no checkpoint below it, so a cut keeps
//! the position itself or nothing; the prompt call that follows takes its own at its start.

use std::io::{ErrorKind, Read, Write};
use std::ops::Range;

use runtime::seqbytes::{SeqBytes, StateFault};

use super::check::CONV_CHANNELS;
use super::{Checked, Session, Stream, window_element_ranges};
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

/// `n` as a header word, refused by name past `u32`.
fn narrow(n: usize, what: &str) -> Result<u32, StateFault> {
    u32::try_from(n).map_err(|_| engine(format!("{what} {n} does not fit a header word")))
}

/// One visit's stores, as the session keeps them: the conv ring, and the K and V planes.
type Stores<'a> = (&'a [f32], &'a [u16], &'a [u16]);

/// One visit's stores, written into by a restore.
type StoresMut<'a> = (&'a mut [f32], &'a mut [u16], &'a mut [u16]);

/// The plain description of a session that a state's bytes depend on: its geometry and which of
/// its visits keep a window ring. No device, no buffer: a test builds one from numbers.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Shape {
    /// The rows of a windowed visit's ring.
    ring_rows: usize,
    /// The keys a windowed visit's attention reads.
    window: usize,
    /// The conv's taps; its ring keeps `taps − 1` inputs.
    taps: usize,
    /// The rows of the cache: a windowless visit's plane.
    ctx: usize,
    /// For each visit, whether its K and V planes are a window ring.
    windowed: Vec<bool>,
}

impl Shape {
    /// The shape of the file a session was checked from.
    fn of(c: &Checked) -> Shape {
        Shape {
            ring_rows: c.ring_rows,
            window: c.window,
            taps: c.taps,
            ctx: c.ctx,
            windowed: c.visits.iter().map(|v| v.windowed).collect(),
        }
    }

    /// The element ranges of one visit's K (and V) plane a state at `at` carries, every key
    /// head's in order: rows `0 .. at` of a plane, and of a window ring while the sequence is
    /// below the window (every key it holds, at the row its position names); from the window on
    /// the `window − 1` keys below `at`, one run or two where they wrap the ring. A ring that
    /// holds a row a position (`ring_rows >= ctx`) goes as a plane does.
    fn runs(&self, windowed: bool, at: u32) -> Vec<Range<usize>> {
        let rows = if windowed { self.ring_rows } else { self.ctx };
        if windowed && self.ring_rows < self.ctx && at as usize >= self.window {
            return window_element_ranges(self.ring_rows, self.window, at);
        }
        (0..KV_HEADS)
            .map(|h| h * rows * HEAD..(h * rows + at as usize) * HEAD)
            .collect()
    }

    /// The header's bytes: the magic, the nine words and a byte a visit.
    fn header_bytes(&self) -> u64 {
        (MAGIC.len() + 8 * 4 + 8 + 4 + self.windowed.len()) as u64
    }

    /// The bytes a state of `at` positions holds.
    fn bytes_at(&self, at: u32) -> u64 {
        let conv = (self.taps - 1) * CONV_CHANNELS * 4;
        let mut n = self.header_bytes();
        for &windowed in &self.windowed {
            let words: usize = self.runs(windowed, at).iter().map(Range::len).sum();
            n += (conv + 2 * words * 2) as u64;
        }
        n
    }

    /// The header of a state of `at` positions.
    fn write_header(&self, out: &mut dyn Write, at: u32) -> Result<(), StateFault> {
        out.write_all(&MAGIC)?;
        for w in [
            VERSION,
            narrow(self.ring_rows, "ring rows")?,
            narrow(self.window, "window")?,
            narrow(self.taps, "taps")?,
            KV_HEADS as u32,
            HEAD as u32,
            CONV_CHANNELS as u32,
            narrow(self.windowed.len(), "visits")?,
        ] {
            out.write_all(&w.to_le_bytes())?;
        }
        out.write_all(&(self.ctx as u64).to_le_bytes())?;
        out.write_all(&at.to_le_bytes())?;
        let flags: Vec<u8> = self.windowed.iter().map(|&w| u8::from(w)).collect();
        out.write_all(&flags)?;
        Ok(())
    }

    /// The header read from `r` and held against this shape: the positions it names, or the first
    /// field that differs, by name.
    fn read_header(&self, r: &mut dyn Read) -> Result<u32, StateFault> {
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
        get("ring rows", self.ring_rows as u64)?;
        get("window", self.window as u64)?;
        get("taps", self.taps as u64)?;
        get("key heads", KV_HEADS as u64)?;
        get("head width", HEAD as u64)?;
        get("conv channels", CONV_CHANNELS as u64)?;
        get("visits", self.windowed.len() as u64)?;
        let ctx = u64::from_le_bytes(word(r)?);
        if ctx != self.ctx as u64 {
            return Err(StateFault::Format(format!(
                "the state's cache is {ctx} rows; this session's is {}",
                self.ctx
            )));
        }
        let at = u32::from_le_bytes(word(r)?);
        if at == 0 || at as usize > self.ctx {
            return Err(StateFault::Format(format!(
                "the state holds {at} positions of a cache of {} rows",
                self.ctx
            )));
        }
        let mut flags = vec![0u8; self.windowed.len()];
        r.read_exact(&mut flags)?;
        let own: Vec<u8> = self.windowed.iter().map(|&w| u8::from(w)).collect();
        if flags != own {
            return Err(StateFault::Format(
                "the state's visits are windowed otherwise than this session's".to_owned(),
            ));
        }
        Ok(at)
    }

    /// The positions `state` holds, its header and its length held against this shape; nothing is
    /// read past the header, and a state cut short of its header is no state of this shape
    /// ([`StateFault::Format`], not the stream's `Io`).
    fn peek(&self, state: &[u8]) -> Result<u32, StateFault> {
        let mut r = state;
        let at = match self.read_header(&mut r) {
            Err(StateFault::Io(e)) if e.kind() == ErrorKind::UnexpectedEof => {
                return Err(StateFault::Format(format!(
                    "the state is {} bytes, short of its {}-byte header",
                    state.len(),
                    self.header_bytes()
                )));
            }
            read => read?,
        };
        let want = self.bytes_at(at);
        if state.len() as u64 != want {
            return Err(StateFault::Format(format!(
                "the state is {} bytes; one of {at} positions of this session is {want}",
                state.len()
            )));
        }
        Ok(at)
    }

    /// The state of `at` positions written to `out`: the header, then each visit's conv ring
    /// whole and its K and V rows over [`Shape::runs`]. Returns the bytes written.
    fn write_state<'a>(
        &self,
        out: &mut dyn Write,
        at: u32,
        visits: impl Iterator<Item = Stores<'a>>,
    ) -> Result<u64, StateFault> {
        self.write_header(out, at)?;
        for (&windowed, (ring, k, v)) in self.windowed.iter().zip(visits) {
            let runs = self.runs(windowed, at);
            out.write_all(bytes_of(ring))?;
            for plane in [k, v] {
                for r in &runs {
                    let run = plane
                        .get(r.clone())
                        .ok_or_else(|| engine(format!("a state run {r:?} lies past its plane")))?;
                    out.write_all(bytes_of(run))?;
                }
            }
        }
        Ok(self.bytes_at(at))
    }

    /// The stores of a state of `at` positions (its header read already) read from `input` into
    /// each visit's conv ring and planes, at the rows [`Shape::write_state`] took them from.
    fn read_body<'a>(
        &self,
        input: &mut dyn Read,
        at: u32,
        visits: impl Iterator<Item = StoresMut<'a>>,
    ) -> Result<(), StateFault> {
        for (&windowed, (ring, k, v)) in self.windowed.iter().zip(visits) {
            let runs = self.runs(windowed, at);
            input.read_exact(bytes_of_mut(ring))?;
            for plane in [k, v] {
                for r in &runs {
                    let run = plane
                        .get_mut(r.clone())
                        .ok_or_else(|| engine(format!("a state run {r:?} lies past its plane")))?;
                    input.read_exact(bytes_of_mut(run))?;
                }
            }
        }
        Ok(())
    }
}

impl Session {
    /// The plain description of this session's layout ([`Shape`]).
    fn shape(&self) -> Shape {
        Shape::of(&self.checked)
    }

    /// The stores read from `input` into the planes and rings, the session reset first.
    fn restore_stores(
        &mut self,
        shape: &Shape,
        input: &mut dyn Read,
        at: u32,
    ) -> Result<(), StateFault> {
        self.reset().map_err(engine)?;
        self.stream.sync().map_err(engine)?;
        // SAFETY: the stream is idle (synced above) and `&mut self` holds the only host access,
        // so nothing reads or writes these pages while the stream fills them.
        let visits = self.arena.visits.iter_mut().map(|b| unsafe {
            (
                b.ring.pages_mut().as_mut_slice(),
                b.cache_k.pages_mut().as_mut_slice(),
                b.cache_v.pages_mut().as_mut_slice(),
            )
        });
        shape.read_body(input, at, visits)
    }
}

impl SeqBytes for Session {
    fn format(&self) -> &'static str {
        FORMAT
    }

    fn bytes_now(&self) -> u64 {
        self.shape().bytes_at(self.pos)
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
        // SAFETY: the stream is idle (synced above), and the arena's device work and host writes
        // all go through `&mut self`, which the borrow of `&self` here excludes: nothing writes
        // these pages while they are read.
        let visits = self.arena.visits.iter().map(|b| unsafe {
            (
                b.ring.pages().as_slice(),
                b.cache_k.pages().as_slice(),
                b.cache_v.pages().as_slice(),
            )
        });
        self.shape().write_state(out, self.pos, visits)
    }

    fn restore(&mut self, input: &mut dyn Read) -> Result<u32, StateFault> {
        let shape = self.shape();
        let at = shape.read_header(input)?;
        match self.restore_stores(&shape, input, at) {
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
        self.shape().peek(state)
    }
}

/// The state's layout over plain numbers: no device, no model, so it runs on every Mac. The rows a
/// state carries are held against a reference written here from the attention rule, the header's
/// every field by name, `peek` on every cut, and a save, a restore and a save over plain stores.
#[cfg(test)]
mod shape_tests {
    use super::*;

    /// A shape small enough to walk every position: five visits (two windowless), a window of 8
    /// keys over a ring of 12 rows, a cache of 40.
    fn small() -> Shape {
        Shape {
            ring_rows: 12,
            window: 8,
            taps: 4,
            ctx: 40,
            windowed: vec![false, true, true, false, true],
        }
    }

    /// The Mini's layout as the docs derive it: 48 visits of which 8 are windowless, a window of
    /// 1,024 keys over a ring of 1,536, a long cache. Only the counts and rows matter here.
    fn mini_like() -> Shape {
        Shape {
            ring_rows: 1536,
            window: 1024,
            taps: 4,
            ctx: 32832,
            windowed: (0..48).map(|v| v % 6 != 0).collect(),
        }
    }

    /// Elements of one head's `a .. e` rows of a plane of `rows` rows, the head `h`.
    fn rows(rows: usize, h: usize, a: usize, e: usize) -> Range<usize> {
        (h * rows + a) * HEAD..(h * rows + e) * HEAD
    }

    /// Every head's runs, `runs` being the row ranges one head carries.
    fn per_head(
        rows_of_plane: usize,
        runs: impl IntoIterator<Item = Range<usize>>,
    ) -> Vec<Range<usize>> {
        let runs: Vec<Range<usize>> = runs.into_iter().collect();
        (0..KV_HEADS)
            .flat_map(|h| {
                runs.iter()
                    .map(move |r| rows(rows_of_plane, h, r.start, r.end))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// What a pass at `at` reads, written from the attention rule and not from the layout code:
    /// the keys of positions `first .. at`, where a plane holds every position (`first` 0) and a
    /// window ring the `window − 1` below `at` (never below position 0), position `p` at row
    /// `p mod rows`; each head's rows as the maximal runs of consecutive rows, in position order.
    fn reference(shape: &Shape, windowed: bool, at: u32) -> Vec<Range<usize>> {
        let at = at as usize;
        let ring = windowed && shape.ring_rows < shape.ctx;
        let plane_rows = if windowed { shape.ring_rows } else { shape.ctx };
        let first = if ring {
            at.saturating_sub(shape.window - 1)
        } else {
            0
        };
        let mut out = Vec::new();
        for h in 0..KV_HEADS {
            let mut run: Option<(usize, usize)> = None;
            for p in first..at {
                let row = if ring { p % plane_rows } else { p };
                run = match run {
                    Some((a, e)) if e == row => Some((a, e + 1)),
                    Some((a, e)) => {
                        out.push(rows(plane_rows, h, a, e));
                        Some((row, row + 1))
                    }
                    None => Some((row, row + 1)),
                };
            }
            if let Some((a, e)) = run {
                out.push(rows(plane_rows, h, a, e));
            }
        }
        out
    }

    /// The runs at every position of several shapes are the reference's, plane and ring alike:
    /// below the window (every key), at `window − 1`, at the window (one key shifted off), past
    /// the ring's rows (the wrap in two runs), up to the cache's end; a window that fills its
    /// ring, a window of one key, and a ring that holds a row a position. Mutants: `window − 1`
    /// as `window − 2`; the wrap's second run dropped; the below-window rows left as the window's.
    #[test]
    fn the_rows_a_state_carries_are_the_rows_a_pass_reads() {
        let mut shapes = vec![small()];
        for (ring_rows, window) in [(12, 12), (12, 1), (12, 2), (40, 8), (41, 8)] {
            shapes.push(Shape {
                ring_rows,
                window,
                ..small()
            });
        }
        for shape in shapes {
            for at in 1..=shape.ctx as u32 {
                for windowed in [false, true] {
                    assert_eq!(
                        shape.runs(windowed, at),
                        reference(&shape, windowed, at),
                        "ring {} window {} windowed {windowed} at {at}",
                        shape.ring_rows,
                        shape.window
                    );
                }
            }
        }
    }

    /// The same rows by hand, the numbers the window rule gives (a window of 8 over a ring of 12):
    /// below the window the keys are the rows `0 .. at`, at `window − 1` too, at the window the
    /// first row is off, and a point whose keys wrap the ring is two runs a head. Mutants as above.
    #[test]
    fn the_windowed_rows_by_hand() {
        let s = small();
        let ring = s.ring_rows;
        let one = |a, e| per_head(ring, std::iter::once(a..e));
        assert_eq!(s.runs(true, 1), one(0, 1), "one position, one row");
        assert_eq!(s.runs(true, 5), one(0, 5), "below the window");
        assert_eq!(s.runs(true, 7), one(0, 7), "at window - 1");
        assert_eq!(
            s.runs(true, 8),
            one(1, 8),
            "at the window: position 0 is off"
        );
        assert_eq!(s.runs(true, 12), one(5, 12), "the last key is row 11");
        assert_eq!(
            s.runs(true, 14),
            per_head(ring, [7..12, 0..2]),
            "positions 7 .. 13 wrap: rows 7 .. 11 then 0, 1"
        );
        assert_eq!(s.runs(true, 14).len(), 2 * KV_HEADS);
        assert_eq!(s.runs(true, 24), one(5, 12), "the same rows a ring later");
        assert_eq!(
            s.runs(false, 14),
            per_head(s.ctx, std::iter::once(0..14)),
            "a plane: every position"
        );
        // A ring that holds a row a position goes as a plane does.
        let whole = Shape { ring_rows: 40, ..s };
        assert_eq!(whole.runs(true, 33), per_head(40, std::iter::once(0..33)));
    }

    /// The bytes of a state: the header, the conv rings whole, and K and V rows, from the
    /// formula written out here. A sequence below the window holds its own rows and no more
    /// (a 1-position state is the conv rings and one row of each plane), the windowed visits'
    /// rows stop growing at `window − 1`; the Mini-like totals are the docs' [derived] ones.
    /// Mutant: the below-window rows as the window's (the 171 MB a 1-position entry was).
    #[test]
    fn a_state_holds_only_what_the_sequence_holds() {
        let m = mini_like();
        let windowless = m.windowed.iter().filter(|w| !**w).count() as u64;
        let windowed = m.windowed.len() as u64 - windowless;
        assert_eq!((windowless, windowed), (8, 40));
        let conv = (m.taps as u64 - 1) * CONV_CHANNELS as u64 * 4;
        assert_eq!(conv, 79_872, "a visit's conv rings");
        // A K and a V row of every key head at 2 bytes an element.
        let row = 2 * 2 * (KV_HEADS * HEAD) as u64;
        assert_eq!(row, 4096);
        let header = 52 + m.windowed.len() as u64;
        assert_eq!((header, m.header_bytes()), (100, 100));
        let want =
            |at: u64| header + 48 * conv + windowless * row * at + windowed * row * at.min(1023);
        for at in [1, 2, 100, 615, 1022, 1023, 1024, 1025, 1536, 8192, 32768] {
            assert_eq!(m.bytes_at(at as u32), want(at), "at {at}");
        }
        assert_eq!(m.bytes_at(1), 4_030_564, "one position: no window's rows");
        assert_eq!(m.bytes_at(100), 23_494_756);
        assert_eq!(m.bytes_at(8192), 439_877_732);
        assert_eq!(m.bytes_at(32768), 1_245_184_100);
    }

    /// A state's header, written for `at` positions of `shape`.
    fn header_of(shape: &Shape, at: u32) -> Vec<u8> {
        let mut h = Vec::new();
        shape.write_header(&mut h, at).expect("a header");
        h
    }

    /// The header read back, and every field of it refused by name when it differs from the
    /// session's: the tag, the version, the ring rows, the window, the taps, the key heads, the
    /// head width, the conv channels, the visits, the cache's rows, the positions (none, and
    /// past the cache), and each visit's windowed flag. The offsets are the layout the module
    /// documents. Mutant: any one comparison dropped.
    #[test]
    fn the_header_refuses_each_field_that_differs_by_name() {
        let s = small();
        let good = header_of(&s, 5);
        assert_eq!(good.len() as u64, s.header_bytes());
        assert_eq!(s.read_header(&mut good.as_slice()).expect("its own"), 5);
        let refused = |bytes: &[u8]| match s.read_header(&mut &bytes[..]) {
            Err(StateFault::Format(m)) => m,
            other => panic!("a refusal by name, not {other:?}"),
        };
        let patched = |at: usize, with: &[u8]| {
            let mut b = good.clone();
            b[at..at + with.len()].copy_from_slice(with);
            b
        };
        let said = refused(&patched(0, b"XLINK2SQ"));
        assert!(said.contains("not an inkling2 sequence state"), "{said}");
        for (name, at) in [
            ("version", 8),
            ("ring rows", 12),
            ("window", 16),
            ("taps", 20),
            ("key heads", 24),
            ("head width", 28),
            ("conv channels", 32),
            ("visits", 36),
        ] {
            let was = u32::from_le_bytes(good[at..at + 4].try_into().expect("a word"));
            let said = refused(&patched(at, &(was + 1).to_le_bytes()));
            assert!(
                said.starts_with(&format!("the state's {name} is {}", was + 1)),
                "{name}: {said}"
            );
        }
        let said = refused(&patched(40, &41u64.to_le_bytes()));
        assert!(said.contains("the state's cache is 41 rows"), "{said}");
        for at in [0u32, 41] {
            let said = refused(&patched(48, &at.to_le_bytes()));
            assert!(said.contains(&format!("holds {at} positions")), "{said}");
        }
        for visit in 0..s.windowed.len() {
            let flip = u8::from(!s.windowed[visit]);
            let said = refused(&patched(52 + visit, &[flip]));
            assert!(said.contains("windowed otherwise"), "visit {visit}: {said}");
        }
        // Another shape's header: the field it differs in is the one named.
        for (other, name) in [
            (
                Shape {
                    ring_rows: 13,
                    ..small()
                },
                "ring rows",
            ),
            (
                Shape {
                    window: 7,
                    ..small()
                },
                "window",
            ),
            (Shape { taps: 5, ..small() }, "taps"),
            (
                Shape {
                    windowed: vec![false; 4],
                    ..small()
                },
                "visits",
            ),
        ] {
            let said = refused(&header_of(&other, 5));
            assert!(said.contains(name), "{name}: {said}");
        }
    }

    /// The stores of one visit, filled from a counter: a conv ring, and the K and V planes of the
    /// visit's rows.
    fn stores(
        shape: &Shape,
        windowed: bool,
        fill: impl Fn(usize) -> u16,
    ) -> (Vec<f32>, Vec<u16>, Vec<u16>) {
        let rows = if windowed { shape.ring_rows } else { shape.ctx };
        let plane: Vec<u16> = (0..KV_HEADS * rows * HEAD).map(&fill).collect();
        let ring = (0..(shape.taps - 1) * CONV_CHANNELS)
            .map(|i| fill(i) as f32 + 0.5)
            .collect();
        (ring, plane.clone(), plane.iter().map(|x| !x).collect())
    }

    /// Every visit's stores, filled so that no two rows of a plane hold the same bytes.
    fn filled(shape: &Shape, seed: usize) -> Vec<(Vec<f32>, Vec<u16>, Vec<u16>)> {
        shape
            .windowed
            .iter()
            .enumerate()
            .map(|(v, &w)| {
                stores(shape, w, |i| {
                    (i.wrapping_mul(2_654_435_761)
                        .wrapping_add(v * 40_503 + seed)
                        >> 3) as u16
                })
            })
            .collect()
    }

    /// The state of `at` positions of `visits`, written.
    fn saved(shape: &Shape, visits: &[(Vec<f32>, Vec<u16>, Vec<u16>)], at: u32) -> Vec<u8> {
        let mut out = Vec::new();
        let wrote = shape
            .write_state(
                &mut out,
                at,
                visits.iter().map(|(r, k, v)| (&r[..], &k[..], &v[..])),
            )
            .expect("a save");
        assert_eq!(wrote, shape.bytes_at(at), "at {at}: the bytes it reports");
        assert_eq!(out.len() as u64, wrote, "at {at}: the bytes it wrote");
        out
    }

    /// A state is no state when it is cut inside its header or short of its length, or long past
    /// it: `peek` answers [`StateFault::Format`] for every cut (the trait's word, not the
    /// stream's `Io`), and the positions for the whole. Mutants: the length check dropped; the
    /// short header left as an `Io` fault.
    #[test]
    fn peek_refuses_every_cut_state_by_name() {
        let s = small();
        let bytes = saved(&s, &filled(&s, 1), 14);
        assert_eq!(s.peek(&bytes).expect("a whole state"), 14);
        for n in 0..s.header_bytes() as usize {
            match s.peek(&bytes[..n]) {
                Err(StateFault::Format(m)) => assert!(m.contains("short of its"), "{n}: {m}"),
                other => {
                    panic!("a cut of {n} bytes inside the header is a Format fault, not {other:?}")
                }
            }
        }
        for n in [
            s.header_bytes() as usize,
            1000,
            bytes.len() - 2,
            bytes.len() - 1,
        ] {
            match s.peek(&bytes[..n]) {
                Err(StateFault::Format(m)) => assert!(m.contains("bytes; one of 14"), "{n}: {m}"),
                other => panic!("a state cut at {n} is a Format fault, not {other:?}"),
            }
        }
        let mut long = bytes.clone();
        long.push(0);
        assert!(matches!(s.peek(&long), Err(StateFault::Format(_))));
        // A restore reads a stream: its short end is the stream's, the `Io` kind.
        assert!(matches!(
            s.read_header(&mut &bytes[..10]),
            Err(StateFault::Io(_))
        ));
    }

    /// A save, a restore into other stores and a save again over plain stores: the second save's
    /// bytes equal the first's, the rows a state carries come back equal and every other row stays
    /// as it was, at positions below the window, at its edge, past it with the ring wrapped, and
    /// the cache's last. Mutant: a restore that reads the rows at other places than a save took
    /// them from, or leaves a run unread.
    #[test]
    fn a_state_restored_and_saved_again_is_the_same_bytes_and_touches_only_its_rows() {
        let s = small();
        let from = filled(&s, 1);
        for at in [1u32, 5, 7, 8, 12, 14, 27, 40] {
            let first = saved(&s, &from, at);
            let mut into = filled(&s, 99);
            let before = into.clone();
            let mut input = first.as_slice();
            assert_eq!(s.read_header(&mut input).expect("its header"), at);
            s.read_body(
                &mut input,
                at,
                into.iter_mut()
                    .map(|(r, k, v)| (&mut r[..], &mut k[..], &mut v[..])),
            )
            .expect("the body reads");
            assert!(input.is_empty(), "at {at}: the whole state was read");
            assert_eq!(saved(&s, &into, at), first, "at {at}: save, restore, save");
            for (v, &windowed) in s.windowed.iter().enumerate() {
                let carried: Vec<usize> = s.runs(windowed, at).into_iter().flatten().collect();
                for (plane, src, was, now) in [
                    ("K", &from[v].1, &before[v].1, &into[v].1),
                    ("V", &from[v].2, &before[v].2, &into[v].2),
                ] {
                    let mut held = vec![false; now.len()];
                    for &i in &carried {
                        held[i] = true;
                    }
                    for (i, &h) in held.iter().enumerate() {
                        let want = if h { src[i] } else { was[i] };
                        assert_eq!(now[i], want, "at {at} visit {v} {plane}[{i}] carried {h}");
                    }
                }
                assert_eq!(
                    bytes_of(&into[v].0),
                    bytes_of(&from[v].0),
                    "at {at} visit {v}: the conv ring comes back whole"
                );
            }
        }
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
            s.shape().bytes_at(1)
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
