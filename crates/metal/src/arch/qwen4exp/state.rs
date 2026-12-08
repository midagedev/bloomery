//! The Qwen4 (`qwen4exp`) session's sequence as host bytes ([`runtime::seqbytes::SeqBytes`]): what
//! the server's prompt cache holds and a cache file keeps, so a request that shares a prefix with
//! a saved sequence restores its rows instead of prompting them again.
//!
//! The state is what a step at the position reads and no more, in the order the layers run:
//!
//! - the PLE conv ring whole (`PLE_RING_ROWS` rows, a row a position mod the ring) and the PLE
//!   hash's history, the `n_gram − 1` ids before the next position;
//! - of each delta (GDN) layer, its recurrent state and its conv ring, whole: they are the
//!   sequence summed into a fixed size, and no row of them is a position's;
//! - of each selecting-attention (QSA) layer, its raw indexer key ring whole (`QSA_RING_ROWS`
//!   rows, a row a position mod the ring: the keys of a pool still being filled), the pooled keys
//!   of the complete pools (rows `0 .. at / QSA_POOL`; a row at or past it is no key a score
//!   reads), and the K and V rows `0 .. at` of every key head. The selector reads any earlier
//!   position, so nothing of the planes is a window.
//!
//! A sequence of one position is then the fixed part (the rings, the states, the history) and one
//! row of each plane, and a longer one adds only its own rows. Every buffer is
//! `StorageModeShared`, so a save is the host's copy of those pages to the stream, and a restore
//! reads the stream into them, after the stream is waited out: no staging buffer, no device copy.
//!
//! The bytes open with a header (the tag, the version, the session's geometry, the cache's rows
//! and the position), which a restore and [`SeqBytes::peek`] compare with the session's own
//! before anything is written: a state of another cache size, layer order or version is refused
//! by name. The model's weights are no part of the header, nor of a slot file (a state saved
//! under another checkpoint of the same shape is not told apart); a cache file carries the
//! model's digest in its manifest (`serve::cachefile::Identity`), compared before any entry is
//! read.
//!
//! **Images.** A sequence that holds an image has no byte form: its rotation rows and the spans
//! they come from are the session's ([`SeqMedia`](crate::session::media::SeqMedia)), and the
//! form carries neither. A save of such a sequence is refused by name ([`StateFault::Format`],
//! which the server answers as a skipped copy, not a fatal error) and the entry is not made; a
//! sequence of text alone, on a session that takes images or not, saves and restores the same
//! bytes. A restore resets the session first, so no image survives it.
//!
//! **No draft.** The session takes none on Metal (`arch::Takes::draft` is false), so there is no
//! draft state to carry or to rebuild.
//!
//! The geometry the layout depends on is [`Shape`], a plain description with no device: the
//! header's checks, the rows a state carries and its size are its methods, so a Mac test holds
//! them without a session. The session only hands over its buffers' pages.
//!
//! A restore leaves the session at the saved position with no checkpoint below it, so a cut keeps
//! the position itself or nothing; the prompt call that follows takes its own at its start.

use std::io::{Read, Write};
use std::ops::Range;

use bloomery_device::Stream;
use runtime::seqbytes::{SeqBytes, StateFault};

use super::arena::MixerBufs;
use super::check::MixerSites;
use super::session::Session;
use crate::kernels::{PLE_RING_ROWS, QSA_DIM, QSA_POOL, QSA_RING_ROWS, RING_ROWS};
use crate::session::seqform::{
    self, bytes_of, bytes_of_mut, expect_word, plane_runs, put_runs, take_runs, word,
};

/// The byte form's tag and version.
pub const FORMAT: &str = "qwen4exp-seq-v1";

/// The first eight bytes of a state.
const MAGIC: [u8; 8] = *b"BLQ4EXSQ";

/// The header's words after the magic, in order: version, key heads, head width, pool, pool key
/// width, raw key ring words, state words, conv ring words, PLE ring words, history ids, layers
/// (u32 each), then the cache's rows (u64), the positions (u32) and a byte a layer that is 1
/// where the layer is a selecting-attention one.
const VERSION: u32 = 1;

/// The words of the header after the magic that are u32.
const WORDS: usize = 11;

/// The family's words in a fault ([`seqform::engine`]).
fn engine(e: impl std::fmt::Display) -> StateFault {
    seqform::engine("qwen4exp", e)
}

/// `n` as a header word, refused by name past `u32`.
fn narrow(n: usize, what: &str) -> Result<u32, StateFault> {
    seqform::narrow("qwen4exp", n, what)
}

/// One layer's stores a save reads, as the session keeps them.
enum Layer<'a> {
    /// A delta layer's recurrent state and conv ring.
    Gdn { state: &'a [f32], ring: &'a [f32] },
    /// A selecting-attention layer's raw key ring, pooled keys and K and V planes.
    Qsa {
        ring: &'a [u16],
        pooled: &'a [u16],
        k: &'a [u16],
        v: &'a [u16],
    },
}

/// One layer's stores a restore writes into.
enum LayerMut<'a> {
    Gdn {
        state: &'a mut [f32],
        ring: &'a mut [f32],
    },
    Qsa {
        ring: &'a mut [u16],
        pooled: &'a mut [u16],
        k: &'a mut [u16],
        v: &'a mut [u16],
    },
}

/// The plain description of a session that a state's bytes depend on: its geometry and which of
/// its layers are selecting-attention ones. No device, no buffer: a test builds one from numbers.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Shape {
    /// The rows of the cache: a K or V plane's rows a head, and the bound of a position.
    ctx: usize,
    /// The key heads of a K or V plane.
    n_kv: usize,
    /// The width of a K or V row of one head.
    head_dim: usize,
    /// The words of the PLE conv ring.
    ple_ring: usize,
    /// The ids of the PLE hash's history.
    hist: usize,
    /// The words of a delta layer's recurrent state.
    gdn_state: usize,
    /// The words of a delta layer's conv ring.
    gdn_ring: usize,
    /// The words of a selecting-attention layer's raw key ring.
    qsa_ring: usize,
    /// For each layer, whether it is a selecting-attention one.
    qsa: Vec<bool>,
}

impl Shape {
    /// The keys a pool is the mean of, the kernels' constant.
    const POOL: usize = QSA_POOL;
    /// The width of a pooled key, the kernels' constant.
    const POOL_WIDTH: usize = QSA_DIM;

    /// The shape of a session.
    fn of(s: &Session) -> Shape {
        let c = &s.checked;
        Shape {
            ctx: c.ctx,
            n_kv: c.n_kv,
            head_dim: c.head_dim,
            ple_ring: PLE_RING_ROWS * c.wide,
            hist: s.arena.ple_host.history_len(),
            gdn_state: c.gdn_n_v * c.gdn_head * c.gdn_head,
            gdn_ring: RING_ROWS * c.gdn_channels(),
            qsa_ring: QSA_RING_ROWS * QSA_DIM,
            qsa: c
                .layers
                .iter()
                .map(|l| matches!(l.mixer, MixerSites::Qsa(_)))
                .collect(),
        }
    }

    /// The element runs of one layer's K (and V) plane a state at `at` carries: every key head's
    /// rows `0 .. at`.
    fn kv_runs(&self, at: u32) -> Vec<Range<usize>> {
        plane_runs(self.n_kv, self.ctx, self.head_dim, at as usize)
    }

    /// The complete pools a sequence of `at` positions holds: pool `p` is the mean of the keys of
    /// positions `4p .. 4p + 4` and is written by the call that holds the fourth. The next
    /// pool's keys are in the raw key ring until then.
    fn pools(at: u32) -> usize {
        at as usize / Self::POOL
    }

    /// The element run of a layer's pooled keys a state at `at` carries: the complete pools' rows.
    fn pooled_run(at: u32) -> Vec<Range<usize>> {
        std::iter::once(0..Self::pools(at) * Self::POOL_WIDTH).collect()
    }

    /// The header's bytes: the magic, the eleven words, the cache's rows, the positions and a byte
    /// a layer.
    fn header_bytes(&self) -> u64 {
        (MAGIC.len() + WORDS * 4 + 8 + 4 + self.qsa.len()) as u64
    }

    /// The bytes a state of `at` positions holds.
    fn bytes_at(&self, at: u32) -> u64 {
        let words16 = |n: usize| (2 * n) as u64;
        let words32 = |n: usize| (4 * n) as u64;
        let kv = self.kv_runs(at).iter().map(Range::len).sum::<usize>();
        let pooled = Self::pools(at) * Self::POOL_WIDTH;
        let mut n = self.header_bytes() + words32(self.ple_ring) + words32(self.hist);
        for &qsa in &self.qsa {
            n += if qsa {
                words16(self.qsa_ring) + words16(pooled) + words16(2 * kv)
            } else {
                words32(self.gdn_state) + words32(self.gdn_ring)
            };
        }
        n
    }

    /// The header of a state of `at` positions.
    fn write_header(&self, out: &mut dyn Write, at: u32) -> Result<(), StateFault> {
        out.write_all(&MAGIC)?;
        for w in [
            VERSION,
            narrow(self.n_kv, "key heads")?,
            narrow(self.head_dim, "head width")?,
            narrow(Self::POOL, "pool")?,
            narrow(Self::POOL_WIDTH, "pool key width")?,
            narrow(self.qsa_ring, "raw key ring words")?,
            narrow(self.gdn_state, "state words")?,
            narrow(self.gdn_ring, "conv ring words")?,
            narrow(self.ple_ring, "PLE ring words")?,
            narrow(self.hist, "history ids")?,
            narrow(self.qsa.len(), "layers")?,
        ] {
            out.write_all(&w.to_le_bytes())?;
        }
        out.write_all(&(self.ctx as u64).to_le_bytes())?;
        out.write_all(&at.to_le_bytes())?;
        let flags: Vec<u8> = self.qsa.iter().map(|&q| u8::from(q)).collect();
        out.write_all(&flags)?;
        Ok(())
    }

    /// The header read from `r` and held against this shape: the positions it names, or the first
    /// field that differs, by name.
    fn read_header(&self, r: &mut dyn Read) -> Result<u32, StateFault> {
        let magic: [u8; 8] = word(r)?;
        if magic != MAGIC {
            return Err(StateFault::Format(
                "not a qwen4exp sequence state (its first bytes are not the tag)".to_owned(),
            ));
        }
        let mut get = |name: &str, want: u64| expect_word(r, name, want);
        get("version", u64::from(VERSION))?;
        get("key heads", self.n_kv as u64)?;
        get("head width", self.head_dim as u64)?;
        get("pool", Self::POOL as u64)?;
        get("pool key width", Self::POOL_WIDTH as u64)?;
        get("raw key ring words", self.qsa_ring as u64)?;
        get("state words", self.gdn_state as u64)?;
        get("conv ring words", self.gdn_ring as u64)?;
        get("PLE ring words", self.ple_ring as u64)?;
        get("history ids", self.hist as u64)?;
        get("layers", self.qsa.len() as u64)?;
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
        let mut flags = vec![0u8; self.qsa.len()];
        r.read_exact(&mut flags)?;
        let own: Vec<u8> = self.qsa.iter().map(|&q| u8::from(q)).collect();
        if flags != own {
            return Err(StateFault::Format(
                "the state's layers are ordered otherwise than this session's".to_owned(),
            ));
        }
        Ok(at)
    }

    /// The positions `state` holds, its header and its length held against this shape; nothing is
    /// read past the header, and a state cut short of its header is no state of this shape
    /// ([`StateFault::Format`], not the stream's `Io`).
    fn peek(&self, state: &[u8]) -> Result<u32, StateFault> {
        seqform::peek(
            state,
            self.header_bytes(),
            |r| self.read_header(r),
            |at| self.bytes_at(at),
        )
    }

    /// The state of `at` positions written to `out`: the header, the PLE ring and the history's
    /// ids (`hist`), then each layer in order. Returns the bytes written.
    fn write_state<'a>(
        &self,
        out: &mut dyn Write,
        at: u32,
        (ple_ring, hist): (&[f32], &[u32]),
        layers: impl Iterator<Item = Layer<'a>>,
    ) -> Result<u64, StateFault> {
        if hist.len() != self.hist {
            return Err(engine(format!(
                "a PLE history of {} ids; the shape holds {}",
                hist.len(),
                self.hist
            )));
        }
        self.write_header(out, at)?;
        out.write_all(bytes_of(ple_ring))?;
        for id in hist {
            out.write_all(&id.to_le_bytes())?;
        }
        let kv = self.kv_runs(at);
        let pooled = Self::pooled_run(at);
        let mut seen = 0;
        for layer in layers {
            match layer {
                Layer::Gdn { state, ring } => {
                    out.write_all(bytes_of(state))?;
                    out.write_all(bytes_of(ring))?;
                }
                Layer::Qsa {
                    ring,
                    pooled: p,
                    k,
                    v,
                } => {
                    out.write_all(bytes_of(ring))?;
                    put_runs("qwen4exp", out, p, &pooled)?;
                    put_runs("qwen4exp", out, k, &kv)?;
                    put_runs("qwen4exp", out, v, &kv)?;
                }
            }
            seen += 1;
        }
        if seen != self.qsa.len() {
            return Err(engine(format!(
                "{seen} layers handed over; the shape holds {}",
                self.qsa.len()
            )));
        }
        Ok(self.bytes_at(at))
    }

    /// The body of a state of `at` positions (its header read already) read from `input` into the
    /// PLE ring and each layer's stores, at the rows [`Shape::write_state`] took them from; the
    /// history's ids come back for the caller to hold against the hash.
    fn read_body<'a>(
        &self,
        input: &mut dyn Read,
        at: u32,
        ple_ring: &mut [f32],
        layers: impl Iterator<Item = LayerMut<'a>>,
    ) -> Result<Vec<u32>, StateFault> {
        input.read_exact(bytes_of_mut(ple_ring))?;
        let mut hist = Vec::with_capacity(self.hist);
        for _ in 0..self.hist {
            hist.push(u32::from_le_bytes(word(input)?));
        }
        let kv = self.kv_runs(at);
        let pooled = Self::pooled_run(at);
        let mut seen = 0;
        for layer in layers {
            match layer {
                LayerMut::Gdn { state, ring } => {
                    input.read_exact(bytes_of_mut(state))?;
                    input.read_exact(bytes_of_mut(ring))?;
                }
                LayerMut::Qsa {
                    ring,
                    pooled: p,
                    k,
                    v,
                } => {
                    input.read_exact(bytes_of_mut(ring))?;
                    take_runs("qwen4exp", input, p, &pooled)?;
                    take_runs("qwen4exp", input, k, &kv)?;
                    take_runs("qwen4exp", input, v, &kv)?;
                }
            }
            seen += 1;
        }
        if seen != self.qsa.len() {
            return Err(engine(format!(
                "{seen} layers handed over; the shape holds {}",
                self.qsa.len()
            )));
        }
        Ok(hist)
    }
}

impl Session {
    /// The plain description of this session's layout ([`Shape`]).
    fn shape(&self) -> Shape {
        Shape::of(self)
    }

    /// The images the sequence holds: a state carries none.
    fn held_images(&self) -> usize {
        self.media.as_ref().map_or(0, |m| m.held().len())
    }

    /// The stores read from `input` into the rings, states and planes, the session reset first.
    fn restore_stores(
        &mut self,
        shape: &Shape,
        input: &mut dyn Read,
        at: u32,
    ) -> Result<(), StateFault> {
        self.reset().map_err(engine)?;
        self.stream.sync().map_err(engine)?;
        let arena = &mut self.arena;
        // SAFETY: the stream is idle (synced above) and `&mut self` holds the only host access,
        // so nothing reads or writes these pages while the stream fills them.
        let ple = unsafe { arena.ple_ring.pages_mut().as_mut_slice() };
        // SAFETY: as above, for each layer's stores; the fields are disjoint buffers.
        let layers = arena.layers.iter_mut().map(|l| unsafe {
            match &mut l.mixer {
                MixerBufs::Gdn(g) => LayerMut::Gdn {
                    state: g.state.pages_mut().as_mut_slice(),
                    ring: g.ring.pages_mut().as_mut_slice(),
                },
                MixerBufs::Qsa(q) => LayerMut::Qsa {
                    ring: q.idx_ring.pages_mut().as_mut_slice(),
                    pooled: q.pooled_k.pages_mut().as_mut_slice(),
                    k: q.k_cache.pages_mut().as_mut_slice(),
                    v: q.v_cache.pages_mut().as_mut_slice(),
                },
            }
        });
        let ids = shape.read_body(input, at, ple, layers)?;
        // The history is the state's ids held against this hash's window: a state that names an
        // id the model has not is no state of this session, and the session is left reset.
        let hist = self
            .arena
            .ple_host
            .history_of(ids, u64::from(at))
            .map_err(|e| StateFault::Format(e.to_string()))?;
        self.arena.ple_host.hist = hist;
        Ok(())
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
        let images = self.held_images();
        if images > 0 {
            return Err(StateFault::Format(format!(
                "a sequence that holds {images} image(s) has no byte form: the state carries \
                 neither an image's rotation rows nor its spans, so it is not saved"
            )));
        }
        let hist = &self.arena.ple_host.hist;
        if hist.next_pos() != u64::from(self.pos) {
            return Err(engine(format!(
                "the PLE history stands at position {}; the session at {}",
                hist.next_pos(),
                self.pos
            )));
        }
        self.stream.sync().map_err(engine)?;
        // SAFETY: the stream is idle (synced above), and the arena's device work and host writes
        // all go through `&mut self`, which the borrow of `&self` here excludes: nothing writes
        // these pages while they are read.
        let ple = unsafe { self.arena.ple_ring.pages().as_slice() };
        // SAFETY: as above, for each layer's stores.
        let layers = self.arena.layers.iter().map(|l| unsafe {
            match &l.mixer {
                MixerBufs::Gdn(g) => Layer::Gdn {
                    state: g.state.pages().as_slice(),
                    ring: g.ring.pages().as_slice(),
                },
                MixerBufs::Qsa(q) => Layer::Qsa {
                    ring: q.idx_ring.pages().as_slice(),
                    pooled: q.pooled_k.pages().as_slice(),
                    k: q.k_cache.pages().as_slice(),
                    v: q.v_cache.pages().as_slice(),
                },
            }
        });
        self.shape()
            .write_state(out, self.pos, (ple, hist.tokens()), layers)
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
/// state carries are held against a reference written here from the selector's rule, the header's
/// every field by name, `peek` on every cut, and a save, a restore and a save over plain stores.
#[cfg(test)]
mod shape_tests {
    use super::*;

    /// A shape small enough to walk every position: six layers (two selecting-attention ones), a
    /// cache of 40 rows of 2 key heads of 8, rings of a few rows.
    fn small() -> Shape {
        Shape {
            ctx: 40,
            n_kv: 2,
            head_dim: 8,
            ple_ring: 17 * 3,
            hist: 2,
            gdn_state: 5 * 3,
            gdn_ring: 11 * 2,
            qsa_ring: QSA_RING_ROWS * QSA_DIM,
            qsa: vec![false, false, true, false, false, true],
        }
    }

    /// Qwen4-35B-A3B's layout as the docs derive it: 40 layers of which every fourth is a
    /// selecting-attention one (10), 2 key heads of 256, a state of 32 heads of 128 × 128, a conv
    /// ring of 11 rows of 8,192 channels, a PLE ring of 17 rows of the 8,192 wide stream, 2 history
    /// ids, a cache of 32,768 rows.
    fn real_like() -> Shape {
        Shape {
            ctx: 32768,
            n_kv: 2,
            head_dim: 256,
            ple_ring: 17 * 8192,
            hist: 2,
            gdn_state: 32 * 128 * 128,
            gdn_ring: 11 * 8192,
            qsa_ring: QSA_RING_ROWS * QSA_DIM,
            qsa: (0..40).map(|l| l % 4 == 3).collect(),
        }
    }

    /// What a pass at `at` needs of the planes, written from the selector's rule and not from the
    /// layout code: it scores the complete pools (`at / 4`, each the mean of four consecutive
    /// positions' keys, written when its fourth is) and attends to chosen pools' positions and the
    /// tail, any position below `at`; so the pooled rows are `0 .. at / 4` and the K and V rows of
    /// every head are the positions `0 .. at`, a head after a head. Returns the elements in order.
    fn reference_kv(s: &Shape, at: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for h in 0..s.n_kv {
            for p in 0..at {
                out.extend((h * s.ctx + p) * s.head_dim..(h * s.ctx + p + 1) * s.head_dim);
            }
        }
        out
    }

    fn reference_pooled(at: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for p in 0..at / 4 {
            out.extend(p * QSA_DIM..(p + 1) * QSA_DIM);
        }
        out
    }

    /// The rows of a state at every position of the cache are the reference's, the pooled rows
    /// stepping up at each fourth position: at 3 none, at 4 one, at 7 one, at 8 two. Mutants: the
    /// pools counted as `(at + 3) / 4` (a half-built pool), the K rows as `0 .. at + 1`, one head's
    /// run dropped.
    #[test]
    fn the_rows_a_state_carries_are_the_rows_a_pass_reads() {
        let s = small();
        for at in 1..=s.ctx as u32 {
            let kv: Vec<usize> = s.kv_runs(at).into_iter().flatten().collect();
            assert_eq!(kv, reference_kv(&s, at as usize), "K and V rows at {at}");
            let pooled: Vec<usize> = Shape::pooled_run(at).into_iter().flatten().collect();
            assert_eq!(pooled, reference_pooled(at as usize), "pooled rows at {at}");
        }
        let rows = |at| Shape::pools(at);
        assert_eq!(
            [rows(1), rows(3), rows(4), rows(7), rows(8), rows(32768)],
            [0, 0, 1, 1, 2, 8192]
        );
    }

    /// The bytes of a state: the header, the PLE ring and the history, each delta layer's state and
    /// ring, and each selecting layer's raw key ring, pooled rows and K and V rows, from the
    /// formula written out here; the Qwen4-35B-A3B totals are the docs' [derived] ones.
    /// Mutant: the pooled rows as `at` (not `at / 4`) rows, a state or a ring dropped from the sum.
    #[test]
    fn a_state_is_its_fixed_part_and_its_rows() {
        let m = real_like();
        let gdn = m.qsa.iter().filter(|q| !**q).count() as u64;
        let qsa = m.qsa.len() as u64 - gdn;
        assert_eq!((gdn, qsa), (30, 10));
        let header = 8 + 44 + 8 + 4 + 40;
        assert_eq!(m.header_bytes(), header);
        assert_eq!(header, 104);
        let ple = 17 * 8192 * 4;
        assert_eq!(ple, 557_056);
        let gdn_each = (32 * 128 * 128 + 11 * 8192) as u64 * 4;
        assert_eq!(gdn_each, 2_457_600);
        let ring_each = (QSA_RING_ROWS * QSA_DIM) as u64 * 2;
        assert_eq!(ring_each, 2_816);
        // A position of one selecting layer: K and V of two heads of 256 at two bytes.
        let row = 2 * 2 * 256 * 2;
        assert_eq!(row, 2_048);
        // A complete pool of one layer: 128 keys' values at two bytes.
        let pool = QSA_DIM as u64 * 2;
        let fixed = header + ple + 8 + gdn * gdn_each + qsa * ring_each;
        assert_eq!(fixed, 74_313_328);
        let want = |at: u64| fixed + qsa * (row * at + pool * (at / 4));
        for at in [1u64, 2, 3, 4, 5, 100, 615, 4096, 8192, 32768] {
            assert_eq!(m.bytes_at(at as u32), want(at), "at {at}");
        }
        assert_eq!(m.bytes_at(1), 74_333_808);
        assert_eq!(m.bytes_at(100), 76_425_328);
        assert_eq!(m.bytes_at(8192), 247_328_368);
        assert_eq!(m.bytes_at(32768), 766_373_488);
    }

    /// The four-layer cut of the same model (three delta layers, one selecting one: the fixture the
    /// row's gate runs, `qwen4-4L`'s tensor table), the figures the report prints.
    #[test]
    fn the_four_layer_fixtures_bytes() {
        let f = Shape {
            qsa: vec![false, false, false, true],
            ..real_like()
        };
        assert_eq!(f.header_bytes(), 68);
        assert_eq!(f.bytes_at(1), 7_932_748 + 2_048);
        assert_eq!(f.bytes_at(615), 7_932_748 + 2_048 * 615 + 256 * 153);
        assert_eq!(f.bytes_at(8192), 25_234_252);
    }

    /// A state's header, written for `at` positions of `shape`.
    fn header_of(shape: &Shape, at: u32) -> Vec<u8> {
        let mut h = Vec::new();
        shape.write_header(&mut h, at).expect("a header");
        h
    }

    /// The header read back, and every field of it refused by name when it differs from the
    /// session's: the tag, the version, the key heads, the head width, the pool, the pool key
    /// width, the raw key ring, the state, the conv ring, the PLE ring, the history, the layers,
    /// the cache's rows, the positions (none, and past the cache), and each layer's flag. The
    /// offsets are the layout the module documents. Mutant: any one comparison dropped.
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
        let said = refused(&patched(0, b"XLQ4EXSQ"));
        assert!(said.contains("not a qwen4exp sequence state"), "{said}");
        for (i, name) in [
            "version",
            "key heads",
            "head width",
            "pool",
            "pool key width",
            "raw key ring words",
            "state words",
            "conv ring words",
            "PLE ring words",
            "history ids",
            "layers",
        ]
        .into_iter()
        .enumerate()
        {
            let at = 8 + 4 * i;
            let was = u32::from_le_bytes(good[at..at + 4].try_into().expect("a word"));
            let said = refused(&patched(at, &(was + 1).to_le_bytes()));
            assert!(
                said.starts_with(&format!("the state's {name} is {}", was + 1)),
                "{name}: {said}"
            );
        }
        let said = refused(&patched(52, &41u64.to_le_bytes()));
        assert!(said.contains("the state's cache is 41 rows"), "{said}");
        for at in [0u32, 41] {
            let said = refused(&patched(60, &at.to_le_bytes()));
            assert!(said.contains(&format!("holds {at} positions")), "{said}");
        }
        for layer in 0..s.qsa.len() {
            let flip = u8::from(!s.qsa[layer]);
            let said = refused(&patched(64 + layer, &[flip]));
            assert!(said.contains("ordered otherwise"), "layer {layer}: {said}");
        }
        // Another shape's header: the field it differs in is the one named.
        for (other, name) in [
            (Shape { n_kv: 3, ..small() }, "key heads"),
            (
                Shape {
                    head_dim: 9,
                    ..small()
                },
                "head width",
            ),
            (
                Shape {
                    gdn_state: 16,
                    ..small()
                },
                "state words",
            ),
            (Shape { hist: 3, ..small() }, "history ids"),
            (
                Shape {
                    qsa: vec![false; 5],
                    ..small()
                },
                "layers",
            ),
        ] {
            let said = refused(&header_of(&other, 5));
            assert!(said.contains(name), "{name}: {said}");
        }
    }

    /// The stores of one state's layers, filled from a counter so that no two rows hold the same
    /// bytes: the PLE ring, the history's ids, and for each layer its stores.
    #[derive(Clone)]
    struct Stores {
        ple: Vec<f32>,
        hist: Vec<u32>,
        layers: Vec<Owned>,
    }

    #[derive(Clone)]
    enum Owned {
        Gdn(Vec<f32>, Vec<f32>),
        Qsa(Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>),
    }

    fn filled(s: &Shape, seed: usize) -> Stores {
        let fill = |layer: usize, i: usize| -> u16 {
            (i.wrapping_mul(2_654_435_761)
                .wrapping_add(layer * 40_503 + seed)
                >> 3) as u16
        };
        let pools = s.ctx / Shape::POOL;
        Stores {
            ple: (0..s.ple_ring).map(|i| fill(99, i) as f32 + 0.25).collect(),
            hist: vec![seed as u32 + 3, seed as u32 + 4][..s.hist].to_vec(),
            layers: s
                .qsa
                .iter()
                .enumerate()
                .map(|(l, &q)| {
                    if q {
                        Owned::Qsa(
                            (0..s.qsa_ring).map(|i| fill(l, i)).collect(),
                            (0..pools * QSA_DIM).map(|i| fill(l + 1, i)).collect(),
                            (0..s.n_kv * s.ctx * s.head_dim)
                                .map(|i| fill(l + 2, i))
                                .collect(),
                            (0..s.n_kv * s.ctx * s.head_dim)
                                .map(|i| fill(l + 3, i))
                                .collect(),
                        )
                    } else {
                        Owned::Gdn(
                            (0..s.gdn_state).map(|i| fill(l, i) as f32 + 0.5).collect(),
                            (0..s.gdn_ring)
                                .map(|i| fill(l + 1, i) as f32 + 0.75)
                                .collect(),
                        )
                    }
                })
                .collect(),
        }
    }

    /// The state of `at` positions of `stores`, written.
    fn saved(s: &Shape, stores: &Stores, at: u32) -> Vec<u8> {
        let mut out = Vec::new();
        let layers = stores.layers.iter().map(|l| match l {
            Owned::Gdn(state, ring) => Layer::Gdn { state, ring },
            Owned::Qsa(ring, pooled, k, v) => Layer::Qsa { ring, pooled, k, v },
        });
        let wrote = s
            .write_state(&mut out, at, (&stores.ple, &stores.hist), layers)
            .expect("a save");
        assert_eq!(wrote, s.bytes_at(at), "at {at}: the bytes it reports");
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
    /// as it was, at positions below a pool, on a pool's edge, past the rings (11, 17) and at the
    /// cache's last; and the history, the rings and the states come back whole. Mutant: a restore
    /// that reads the rows at other places than a save took them from, or leaves a run unread.
    #[test]
    fn a_state_restored_and_saved_again_is_the_same_bytes_and_touches_only_its_rows() {
        let s = small();
        let from = filled(&s, 1);
        for at in [1u32, 3, 4, 5, 11, 12, 17, 18, 27, 40] {
            let first = saved(&s, &from, at);
            let mut into = filled(&s, 99);
            let before = into.clone();
            let mut input = first.as_slice();
            assert_eq!(s.read_header(&mut input).expect("its header"), at);
            let layers = into.layers.iter_mut().map(|l| match l {
                Owned::Gdn(state, ring) => LayerMut::Gdn { state, ring },
                Owned::Qsa(ring, pooled, k, v) => LayerMut::Qsa { ring, pooled, k, v },
            });
            let hist = s
                .read_body(&mut input, at, &mut into.ple, layers)
                .expect("the body reads");
            into.hist = hist;
            assert!(input.is_empty(), "at {at}: the whole state was read");
            assert_eq!(into.hist, from.hist, "at {at}: the history");
            assert_eq!(saved(&s, &into, at), first, "at {at}: save, restore, save");
            assert_eq!(into.ple, from.ple, "at {at}: the PLE ring comes back whole");
            let kv: Vec<usize> = s.kv_runs(at).into_iter().flatten().collect();
            let pooled: Vec<usize> = Shape::pooled_run(at).into_iter().flatten().collect();
            for (l, (src, was, now)) in from
                .layers
                .iter()
                .zip(&before.layers)
                .zip(&into.layers)
                .map(|((a, b), c)| (a, b, c))
                .enumerate()
            {
                match (src, was, now) {
                    (Owned::Gdn(a, b), _, Owned::Gdn(c, d)) => {
                        assert_eq!((a, b), (c, d), "at {at} layer {l}: state and ring whole");
                    }
                    (
                        Owned::Qsa(r, p, k, v),
                        Owned::Qsa(_, p0, k0, v0),
                        Owned::Qsa(r2, p2, k2, v2),
                    ) => {
                        assert_eq!(r, r2, "at {at} layer {l}: the raw key ring whole");
                        for (name, src, was, now, carried) in [
                            ("pooled", p, p0, p2, &pooled),
                            ("K", k, k0, k2, &kv),
                            ("V", v, v0, v2, &kv),
                        ] {
                            let mut held = vec![false; now.len()];
                            for &i in carried {
                                held[i] = true;
                            }
                            for (i, &h) in held.iter().enumerate() {
                                let want = if h { src[i] } else { was[i] };
                                assert_eq!(
                                    now[i], want,
                                    "at {at} layer {l} {name}[{i}] carried {h}"
                                );
                            }
                        }
                    }
                    _ => panic!("layer {l}: the kinds of its stores moved"),
                }
            }
        }
    }

    /// A state of a history that is not this shape's is refused by the writer, before a byte of
    /// the layers: the ids handed over are the shape's `hist`, no more and no fewer.
    #[test]
    fn a_history_of_another_length_is_not_written() {
        let s = small();
        let st = filled(&s, 1);
        let layers = st.layers.iter().map(|l| match l {
            Owned::Gdn(state, ring) => Layer::Gdn { state, ring },
            Owned::Qsa(ring, pooled, k, v) => Layer::Qsa { ring, pooled, k, v },
        });
        let said = s
            .write_state(&mut Vec::new(), 3, (&st.ple, &[1, 2, 3]), layers)
            .expect_err("three ids for a history of two");
        assert!(matches!(said, StateFault::Engine(m) if m.contains("a PLE history of 3 ids")));
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use model_hf::ModelFile;
    use runtime::{Out, Target, Want};

    use super::*;
    use crate::device::MetalDevice;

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

    /// The probe of the sequence's byte form (`$BLOOMERY_REF_MODEL` names a qwen4exp GGUF,
    /// `$BLOOMERY_PROBE_POS` the comma list of positions, default `601,602,603,604,4500`: the four
    /// residues of a pool, past both rings and past the checkpoint spacing): for each position a
    /// prompt, a save, a straight run of 6 steps, a reset, a restore, a second save that must be the
    /// first's bytes, and the same 6 steps; the ids and every logits row must be bit equal. The ms
    /// are `[side reading, no lease]`.
    #[test]
    #[ignore = "needs $BLOOMERY_REF_MODEL naming a qwen4exp GGUF and a Mac that holds it"]
    fn hw_qwen4exp_state_probe() {
        let path = std::env::var_os("BLOOMERY_REF_MODEL")
            .map(std::path::PathBuf::from)
            .expect("$BLOOMERY_REF_MODEL names a qwen4exp GGUF");
        let positions: Vec<usize> = std::env::var("BLOOMERY_PROBE_POS")
            .unwrap_or_else(|_| "601,602,603,604,4500".to_owned())
            .split(',')
            .map(|p| p.trim().parse().expect("a position"))
            .collect();
        let ctx = positions.iter().max().copied().expect("a position") + 64;
        let file = ModelFile::open(&path).expect("the file opens");
        let instance = Session::instance_of(&file, ctx).expect("the check");
        drop(file);
        let device = MetalDevice::open(instance).expect("a device");
        let mut s =
            Session::open(&device, device.library(), &path, ctx, None).expect("the session opens");
        let vocab = s.vocab_cut();
        eprintln!(
            "probe: ctx {ctx}, {} layers, state at 1 position {} bytes",
            s.checked.layers.len(),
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
            assert_eq!(s.peek(&bytes).expect("peek") as usize, p);
            let (ids_a, rows_a) = run(&mut s, first, 6);
            s.reset().expect("reset");
            let t = Instant::now();
            let at = s.restore(&mut bytes.as_slice()).expect("a restore");
            let restore_ms = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(at as usize, p);
            assert_eq!(s.pos() as usize, p);
            let mut again = Vec::with_capacity(bytes.len());
            s.save(&mut again).expect("a second save");
            assert!(
                again == bytes,
                "P={p}: save, restore, save is not the same bytes"
            );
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
