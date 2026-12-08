//! The qwen3moe session's sequence as host bytes ([`runtime::seqbytes::SeqBytes`]): what the
//! server's prompt cache holds and a cache file or a slot file keeps, so a request that shares a
//! prefix with a saved sequence restores its rows instead of prompting them again. The form's tag
//! is [`FORMAT`]; the session serves every architecture string the Mac server's default family
//! takes (the gated delta net beside attention, attention alone, a short conv beside attention).
//!
//! The state is what a step at the position reads and no more, layer by layer in the file's order:
//!
//! - an attention layer's K rows and V rows, rows `0 .. at` of every key head (the cache gives
//!   every position its own row, a windowed layer's too: its window only bounds the keys a step
//!   reads, so the rows below it are kept and a cut below the position stays a cut);
//! - a gated delta layer's state lane the position reads (lane [`lane_of`]`(at)`, the one of the
//!   [`LANES`] a step at `at` takes as its input: the others are written before they are read)
//!   and its conv ring whole;
//! - a short conv layer's ring whole.
//!
//! A sequence of one position is then a few rings, the lane and one row of each plane: nothing
//! is carried for a row the sequence does not hold. Every buffer is `StorageModeShared`, so a save
//! is the host's copy of those pages to the stream after the stream is waited out, and a restore
//! reads the stream into them: no staging buffer, no device copy.
//!
//! The bytes open with a header (the tag, the version, the cache's rows, the position and the
//! layer table: each layer's kind and sizes), which a restore and [`SeqBytes::peek`] compare with
//! the session's own before anything is written: a state of another cache size, layer table or
//! version is refused by name. The model's weights are no part of the header, nor of a slot file (a
//! state saved under another checkpoint of the same shape is not told apart); a cache file carries
//! the model's digest in its manifest (`serve::cachefile::Identity`), compared before any entry is
//! read.
//!
//! What a restore leaves: the session reset (every store at rest, the checkpoints, the verify's
//! ticket and the MTP draft's store emptied), the stores above written, the position set. No
//! checkpoint stands below it, so a cut keeps the position itself, or, on a file with no
//! recurrent store, any position below it (the rows are all there); the MTP draft holds no rows
//! (`Mtp::emptied`) until the engine puts its side back: the draft's store, the window's waiting
//! rows and their hidden rows ride after these bytes (`mtp/side.rs`, `serve::target_seq`), so a
//! restore of a state saved with a draft leaves the draft where the saved sequence's stood. A
//! state with no side leaves the draft skipped and the join line names it. None of that changes
//! an id: a draft proposes, the target verifies.
//!
//! The geometry the layout depends on is [`Shape`], a plain description with no device: the
//! header's checks, the rows a state carries and its size are its methods, so a Mac test holds them
//! without a session. The session only hands over its buffers' pages.

use std::io::{Read, Write};
use std::ops::Range;

use bloomery_device::Stream;
use runtime::seqbytes::{SeqBytes, StateFault};

use super::{Arena, LANES, MixerBufs, Session, lane_of};
use crate::session::seqform::{
    self, bytes_of, bytes_of_mut, check_magic, expect_cache_rows, expect_u32, plane_runs,
    read_runs, write_runs,
};

/// The byte form's tag and version.
pub const FORMAT: &str = "qwen3moe-seq-v1";

/// The family's name in an error.
const FAMILY: &str = "qwen3moe";

/// The first eight bytes of a state.
const MAGIC: [u8; 8] = *b"BLQ3MOSQ";

/// The header's words after the magic, in order: the version (u32), the cache's rows (u64), the
/// positions (u32), the layers (u32), then a record a layer ([`Mixer::record`]): its kind (u8)
/// and three numbers (u64, u64, u32).
const VERSION: u32 = 1;

/// The bytes of one layer's record in the header.
const RECORD_BYTES: usize = 1 + 8 + 8 + 4;

fn engine(e: impl std::fmt::Display) -> StateFault {
    seqform::engine(FAMILY, e)
}

/// One layer's stores, as the session keeps them.
enum Stores<'a> {
    /// The K and V planes.
    Attention(&'a [u16], &'a [u16]),
    /// The whole state (every lane) and the conv ring.
    Delta(&'a [f32], &'a [f32]),
    /// The conv ring.
    Conv(&'a [f32]),
}

/// One layer's stores, written into by a restore.
enum StoresMut<'a> {
    Attention(&'a mut [u16], &'a mut [u16]),
    Delta(&'a mut [f32], &'a mut [f32]),
    Conv(&'a mut [f32]),
}

/// A layer's kind and the sizes its stores have, as the header names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mixer {
    /// An attention layer: its key heads, the width of a head, and the keys it attends (0: every
    /// position).
    Attention {
        kv_heads: usize,
        head: usize,
        window: u32,
    },
    /// A gated delta layer: the f32s of one state lane and of the conv ring.
    Delta { lane: usize, ring: usize },
    /// A short conv layer: the f32s of its ring.
    Conv { ring: usize },
}

impl Mixer {
    /// The layer's record: the kind and three numbers.
    fn record(self) -> (u8, u64, u64, u32) {
        match self {
            Mixer::Attention {
                kv_heads,
                head,
                window,
            } => (0, kv_heads as u64, head as u64, window),
            Mixer::Delta { lane, ring } => (1, lane as u64, ring as u64, 0),
            Mixer::Conv { ring } => (2, ring as u64, 0, 0),
        }
    }

    /// What a layer of `kind` is called in a refusal.
    fn name(kind: u8) -> &'static str {
        match kind {
            0 => "an attention layer",
            1 => "a gated delta layer",
            2 => "a short conv layer",
            _ => "a layer of no kind this form names",
        }
    }
}

/// The plain description of a session that a state's bytes depend on: its cache's rows and the
/// kind and sizes of each layer. No device, no buffer: a test builds one from numbers.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Shape {
    /// The rows of the cache: an attention layer's plane holds a row a position.
    ctx: usize,
    /// Each layer, in the file's order.
    layers: Vec<Mixer>,
}

impl Shape {
    /// The shape of the session an arena belongs to.
    fn of(arena: &Arena) -> Shape {
        let a = &arena.geom.attn;
        let layers = arena
            .layers
            .iter()
            .map(|layer| match &layer.mixer {
                MixerBufs::Attention(at) => Mixer::Attention {
                    kv_heads: a.kv_heads,
                    head: a.head,
                    window: at.window.unwrap_or(0),
                },
                MixerBufs::Delta(d) => Mixer::Delta {
                    // The state holds `LANES` lanes of one length (the open's checkpoints refuse
                    // it otherwise, `store_lens_of`).
                    lane: d.state.pages().len().get() / LANES,
                    ring: d.ring.pages().len().get(),
                },
                MixerBufs::ShortConv(c) => Mixer::Conv {
                    ring: c.ring.pages().len().get(),
                },
            })
            .collect();
        Shape {
            ctx: arena.ctx,
            layers,
        }
    }

    /// The element ranges of an attention layer's K (and V) plane a state at `at` carries: rows
    /// `0 .. at` of every key head, in head order.
    fn rows(&self, kv_heads: usize, head: usize, at: u32) -> Vec<Range<usize>> {
        plane_runs(kv_heads, self.ctx, head, at as usize)
    }

    /// The elements of a delta layer's state a state at `at` carries: the lane a step at `at`
    /// reads.
    fn lane_range(lane: usize, at: u32) -> Range<usize> {
        let start = lane_of(at) * lane;
        start..start + lane
    }

    /// The header's bytes: the magic, the version, the cache's rows, the positions, the layer
    /// count and a record a layer.
    fn header_bytes(&self) -> u64 {
        (MAGIC.len() + 4 + 8 + 4 + 4 + RECORD_BYTES * self.layers.len()) as u64
    }

    /// The bytes a state of `at` positions holds.
    fn bytes_at(&self, at: u32) -> u64 {
        let mut n = self.header_bytes();
        for &layer in &self.layers {
            n += match layer {
                Mixer::Attention { kv_heads, head, .. } => {
                    let words: usize = self.rows(kv_heads, head, at).iter().map(Range::len).sum();
                    (2 * words * 2) as u64
                }
                Mixer::Delta { lane, ring } => ((lane + ring) * 4) as u64,
                Mixer::Conv { ring } => (ring * 4) as u64,
            };
        }
        n
    }

    /// The header of a state of `at` positions.
    fn write_header(&self, out: &mut dyn Write, at: u32) -> Result<(), StateFault> {
        out.write_all(&MAGIC)?;
        out.write_all(&VERSION.to_le_bytes())?;
        out.write_all(&(self.ctx as u64).to_le_bytes())?;
        out.write_all(&at.to_le_bytes())?;
        out.write_all(&seqform::narrow(FAMILY, self.layers.len(), "layers")?.to_le_bytes())?;
        for &layer in &self.layers {
            let (kind, a, b, c) = layer.record();
            out.write_all(&[kind])?;
            out.write_all(&a.to_le_bytes())?;
            out.write_all(&b.to_le_bytes())?;
            out.write_all(&c.to_le_bytes())?;
        }
        Ok(())
    }

    /// The header read from `r` and held against this shape: the positions it names, or the first
    /// field that differs, by name.
    fn read_header(&self, r: &mut dyn Read) -> Result<u32, StateFault> {
        check_magic(r, &MAGIC, "a qwen3moe sequence state")?;
        expect_u32(r, "version", u64::from(VERSION))?;
        expect_cache_rows(r, self.ctx as u64)?;
        let at = u32::from_le_bytes(seqform::word(r)?);
        if at == 0 || at as usize > self.ctx {
            return Err(StateFault::Format(format!(
                "the state holds {at} positions of a cache of {} rows",
                self.ctx
            )));
        }
        expect_u32(r, "layers", self.layers.len() as u64)?;
        for (l, &layer) in self.layers.iter().enumerate() {
            let kind = u8::from_le_bytes(seqform::word(r)?);
            let (own_kind, a, b, c) = layer.record();
            if kind != own_kind {
                return Err(StateFault::Format(format!(
                    "the state's layer {l} is {}; this session's is {}",
                    Mixer::name(kind),
                    Mixer::name(own_kind)
                )));
            }
            let (got_a, got_b) = (
                u64::from_le_bytes(seqform::word(r)?),
                u64::from_le_bytes(seqform::word(r)?),
            );
            let got_c = u32::from_le_bytes(seqform::word(r)?);
            let (names, wants, gots) = match layer {
                Mixer::Attention { .. } => (
                    ["key heads", "head width", "window"],
                    [a, b, u64::from(c)],
                    [got_a, got_b, u64::from(got_c)],
                ),
                Mixer::Delta { .. } => (
                    ["state lane", "conv ring", "unused"],
                    [a, b, 0],
                    [got_a, got_b, u64::from(got_c)],
                ),
                Mixer::Conv { .. } => (
                    ["conv ring", "unused", "unused"],
                    [a, 0, 0],
                    [got_a, got_b, u64::from(got_c)],
                ),
            };
            for ((name, want), got) in names.into_iter().zip(wants).zip(gots) {
                if got != want {
                    return Err(StateFault::Format(format!(
                        "the state's layer {l} {name} is {got}; this session's is {want}"
                    )));
                }
            }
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

    /// The refusal of a store that is not the kind of layer `l` the shape names.
    fn mismatch(&self, l: usize) -> StateFault {
        engine(format!(
            "layer {l} is {} in the shape and another kind in the session",
            self.layers
                .get(l)
                .map_or("no layer", |&m| Mixer::name(m.record().0))
        ))
    }

    /// The state of `at` positions written to `out`: the header, then each layer's stores over
    /// the rows and the lane [`Shape::rows`] and [`Shape::lane_range`] name. Returns the bytes
    /// written.
    fn write_state<'a>(
        &self,
        out: &mut dyn Write,
        at: u32,
        layers: impl ExactSizeIterator<Item = Stores<'a>>,
    ) -> Result<u64, StateFault> {
        if layers.len() != self.layers.len() {
            return Err(engine(format!(
                "{} layers of stores for a shape of {}",
                layers.len(),
                self.layers.len()
            )));
        }
        self.write_header(out, at)?;
        for (l, (&layer, stores)) in self.layers.iter().zip(layers).enumerate() {
            match (layer, stores) {
                (Mixer::Attention { kv_heads, head, .. }, Stores::Attention(k, v)) => {
                    let runs = self.rows(kv_heads, head, at);
                    write_runs(FAMILY, out, k, &runs)?;
                    write_runs(FAMILY, out, v, &runs)?;
                }
                (Mixer::Delta { lane, .. }, Stores::Delta(state, ring)) => {
                    write_runs(FAMILY, out, state, &[Self::lane_range(lane, at)])?;
                    out.write_all(bytes_of(ring))?;
                }
                (Mixer::Conv { .. }, Stores::Conv(ring)) => out.write_all(bytes_of(ring))?,
                _ => return Err(self.mismatch(l)),
            }
        }
        Ok(self.bytes_at(at))
    }

    /// The stores of a state of `at` positions (its header read already) read from `input` into
    /// each layer's planes, lane and rings, at the places [`Shape::write_state`] took them from.
    fn read_body<'a>(
        &self,
        input: &mut dyn Read,
        at: u32,
        layers: impl ExactSizeIterator<Item = StoresMut<'a>>,
    ) -> Result<(), StateFault> {
        if layers.len() != self.layers.len() {
            return Err(engine(format!(
                "{} layers of stores for a shape of {}",
                layers.len(),
                self.layers.len()
            )));
        }
        for (l, (&layer, stores)) in self.layers.iter().zip(layers).enumerate() {
            match (layer, stores) {
                (Mixer::Attention { kv_heads, head, .. }, StoresMut::Attention(k, v)) => {
                    let runs = self.rows(kv_heads, head, at);
                    read_runs(FAMILY, input, k, &runs)?;
                    read_runs(FAMILY, input, v, &runs)?;
                }
                (Mixer::Delta { lane, .. }, StoresMut::Delta(state, ring)) => {
                    read_runs(FAMILY, input, state, &[Self::lane_range(lane, at)])?;
                    input.read_exact(bytes_of_mut(ring))?;
                }
                (Mixer::Conv { .. }, StoresMut::Conv(ring)) => {
                    input.read_exact(bytes_of_mut(ring))?;
                }
                _ => return Err(self.mismatch(l)),
            }
        }
        Ok(())
    }
}

impl Session {
    /// The plain description of this session's layout ([`Shape`]).
    fn shape(&self) -> Shape {
        Shape::of(&self.arena)
    }

    /// The stores read from `input` into the planes, lanes and rings, the session reset first.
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
        let layers = self.arena.layers.iter_mut().map(|layer| unsafe {
            match &mut layer.mixer {
                MixerBufs::Attention(a) => StoresMut::Attention(
                    a.k_cache.pages_mut().as_mut_slice(),
                    a.v_cache.pages_mut().as_mut_slice(),
                ),
                MixerBufs::Delta(d) => StoresMut::Delta(
                    d.state.pages_mut().as_mut_slice(),
                    d.ring.pages_mut().as_mut_slice(),
                ),
                MixerBufs::ShortConv(c) => StoresMut::Conv(c.ring.pages_mut().as_mut_slice()),
            }
        });
        shape.read_body(input, at, layers)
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
        // A verify that waits for its commit has written lanes past the position: the state at
        // the position is not what a step reads until the commit keeps rows.
        self.not_pending("a save").map_err(engine)?;
        if self.pos == 0 {
            return Err(engine("a save at position 0: there is no state to keep"));
        }
        // A token that runs ahead is waited out: it writes the row, the lane and the ring slot
        // of the position the session stands at, none of which a state below it reads.
        self.stream.sync().map_err(engine)?;
        // SAFETY: the stream is idle (synced above), and the arena's device work and host writes
        // all go through `&mut self`, which the borrow of `&self` here excludes: nothing writes
        // these pages while they are read.
        let layers = self.arena.layers.iter().map(|layer| unsafe {
            match &layer.mixer {
                MixerBufs::Attention(a) => {
                    Stores::Attention(a.k_cache.pages().as_slice(), a.v_cache.pages().as_slice())
                }
                MixerBufs::Delta(d) => {
                    Stores::Delta(d.state.pages().as_slice(), d.ring.pages().as_slice())
                }
                MixerBufs::ShortConv(c) => Stores::Conv(c.ring.pages().as_slice()),
            }
        });
        self.shape().write_state(out, self.pos, layers)
    }

    fn restore(&mut self, input: &mut dyn Read) -> Result<u32, StateFault> {
        let shape = self.shape();
        let at = shape.read_header(input)?;
        match self.restore_stores(&shape, input, at) {
            Ok(()) => {
                self.pos = at;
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
/// state carries and the lane it takes are held against references written here by hand, the
/// header's every field by name, `peek` on every cut, and a save, a restore and a save over plain
/// stores.
#[cfg(test)]
mod shape_tests {
    use super::*;
    use crate::session::lanes::LANES;

    /// A shape small enough to walk every position: a delta layer, an attention layer, a short
    /// conv layer, a windowed attention layer and a delta layer, over a cache of 20 rows.
    fn small() -> Shape {
        Shape {
            ctx: 20,
            layers: vec![
                Mixer::Delta { lane: 6, ring: 4 },
                Mixer::Attention {
                    kv_heads: 2,
                    head: 3,
                    window: 0,
                },
                Mixer::Conv { ring: 5 },
                Mixer::Attention {
                    kv_heads: 2,
                    head: 3,
                    window: 5,
                },
                Mixer::Delta { lane: 6, ring: 4 },
            ],
        }
    }

    /// The Qwen3.6-35B-A3B file's layout as the session's own documents it: 40 layers, a gated
    /// delta layer in three of every four (30), a lane of 32 value heads of 128 by 128 f32s, a
    /// ring of 11 rows of (2 · 16 + 32) · 128 f32s, and ten attention layers of 2 key heads of
    /// 256 values. Only the counts and sizes matter here.
    fn qwen36_like() -> Shape {
        Shape {
            ctx: 32832,
            layers: (0..40)
                .map(|l| {
                    if l % 4 == 3 {
                        Mixer::Attention {
                            kv_heads: 2,
                            head: 256,
                            window: 0,
                        }
                    } else {
                        Mixer::Delta {
                            lane: 32 * 128 * 128,
                            ring: 11 * (2 * 16 + 32) * 128,
                        }
                    }
                })
                .collect(),
        }
    }

    /// The elements of head `h`'s `a .. e` rows of a plane of `rows` rows of `width`.
    fn rows(rows: usize, width: usize, h: usize, a: usize, e: usize) -> Range<usize> {
        (h * rows + a) * width..(h * rows + e) * width
    }

    /// The rows an attention layer's state carries, by hand: rows `0 .. at` of each head of a
    /// plane of 20 rows of 3 values, whatever the window (a windowed layer's too).
    /// Mutant: the rows of a head taken as `at` where the plane has `ctx`.
    #[test]
    fn the_rows_of_an_attention_layer_are_every_position_below_the_state() {
        let s = small();
        assert_eq!(s.rows(2, 3, 4), vec![0..12, 60..72]);
        assert_eq!(s.rows(2, 3, 1), vec![0..3, 60..63]);
        assert_eq!(s.rows(2, 3, 20), vec![0..60, 60..120]);
        for at in 1..=20u32 {
            assert_eq!(
                s.rows(2, 3, at),
                (0..2)
                    .map(|h| rows(20, 3, h, 0, at as usize))
                    .collect::<Vec<_>>(),
                "at {at}"
            );
        }
    }

    /// The lane a state carries is the one a step at the position reads, by the table of three
    /// lanes written here: position 0 reads lane 0, 1 lane 1, 2 lane 2, 3 lane 0 again. Mutant:
    /// the lane the step writes (`at + 1`), or lane 0 always.
    #[test]
    fn the_lane_of_a_delta_layer_is_the_one_a_step_at_the_position_reads() {
        assert_eq!(LANES, 3, "the table below is for three lanes: re-derive it");
        let by_hand = [0usize, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
        for (at, &lane) in by_hand.iter().enumerate() {
            assert_eq!(
                Shape::lane_range(6, at as u32),
                lane * 6..lane * 6 + 6,
                "at {at}"
            );
        }
    }

    /// The bytes of a state, from the formula written out here: the header (the magic, the
    /// version, the cache's rows, the positions, the layer count and 21 bytes a layer), a delta
    /// layer's lane and ring, an attention layer's K and V rows of every position. The 35B-like
    /// totals are the docs' [derived] ones. Mutant: a lane counted as the whole state's three, or
    /// the rows of a position dropped from one plane.
    #[test]
    fn a_state_holds_only_what_the_sequence_holds() {
        let m = qwen36_like();
        let (deltas, attns) = (30u64, 10u64);
        assert_eq!(
            m.layers
                .iter()
                .filter(|l| matches!(l, Mixer::Delta { .. }))
                .count() as u64,
            deltas
        );
        let header = 8 + 4 + 8 + 4 + 4 + 21 * 40;
        assert_eq!((header, m.header_bytes()), (868, 868));
        // A lane and a ring of one delta layer, f32.
        let fixed = deltas * (524_288 + 90_112) * 4;
        assert_eq!(fixed, 73_728_000, "the session's own figure for a point");
        // A K and a V row of one position of one attention layer, f16, both key heads.
        let per_pos = attns * 2 * (2 * 256 * 2);
        assert_eq!(per_pos, 20_480);
        for at in [1u64, 2, 100, 615, 2048, 8192, 32768] {
            assert_eq!(
                m.bytes_at(at as u32),
                header + fixed + per_pos * at,
                "at {at}"
            );
        }
        assert_eq!(m.bytes_at(1), 73_749_348);
        assert_eq!(m.bytes_at(100), 75_776_868);
        assert_eq!(m.bytes_at(8192), 241_501_028);
        assert_eq!(m.bytes_at(32768), 744_817_508);
        // The small shape by hand: header 8+4+8+4+4 + 5·21 = 133; two delta layers (6 + 4) f32,
        // a conv ring of 5 f32, two attention layers of 2 heads · at rows · 3 values · 2 planes
        // · 2 bytes.
        let s = small();
        assert_eq!(s.header_bytes(), 133);
        for at in [1u64, 7, 20] {
            assert_eq!(
                s.bytes_at(at as u32),
                133 + 2 * 40 + 20 + 2 * (2 * at * 3 * 2 * 2)
            );
        }
    }

    /// A state's header, written for `at` positions of `shape`.
    fn header_of(shape: &Shape, at: u32) -> Vec<u8> {
        let mut h = Vec::new();
        shape.write_header(&mut h, at).expect("a header");
        h
    }

    /// The header read back, and every field of it refused by name when it differs from the
    /// session's: the tag, the version, the cache's rows, the positions (none, and past the
    /// cache), the layer count, each layer's kind, and each of its three numbers. The offsets are
    /// the layout the module documents. Mutant: any one comparison dropped.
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
        let said = refused(&patched(0, b"XLQ3MOSQ"));
        assert!(said.contains("not a qwen3moe sequence state"), "{said}");
        let said = refused(&patched(8, &2u32.to_le_bytes()));
        assert!(said.starts_with("the state's version is 2"), "{said}");
        let said = refused(&patched(12, &21u64.to_le_bytes()));
        assert!(said.contains("the state's cache is 21 rows"), "{said}");
        for at in [0u32, 21] {
            let said = refused(&patched(20, &at.to_le_bytes()));
            assert!(said.contains(&format!("holds {at} positions")), "{said}");
        }
        let said = refused(&patched(24, &6u32.to_le_bytes()));
        assert!(said.starts_with("the state's layers is 6"), "{said}");
        // Layer `l`'s record starts at 28 + 21 · l: the kind, then a (8), b (8), c (4).
        let record = |l: usize| 28 + 21 * l;
        let said = refused(&patched(record(0), &[2]));
        assert!(
            said.contains("layer 0 is a short conv layer; this session's is a gated delta layer"),
            "{said}"
        );
        let said = refused(&patched(record(1), &[1]));
        assert!(
            said.contains("layer 1 is a gated delta layer; this session's is an attention layer"),
            "{said}"
        );
        for (l, field, name, off) in [
            (0, "a", "state lane", 1),
            (0, "b", "conv ring", 9),
            (1, "a", "key heads", 1),
            (1, "b", "head width", 9),
            (3, "c", "window", 17),
            (2, "a", "conv ring", 1),
        ] {
            let at = record(l) + off;
            let width = if field == "c" { 4 } else { 8 };
            let was = if width == 4 {
                u64::from(u32::from_le_bytes(
                    good[at..at + 4].try_into().expect("a word"),
                ))
            } else {
                u64::from_le_bytes(good[at..at + 8].try_into().expect("a word"))
            };
            let bytes = if width == 4 {
                ((was + 1) as u32).to_le_bytes().to_vec()
            } else {
                (was + 1).to_le_bytes().to_vec()
            };
            let said = refused(&patched(at, &bytes));
            assert!(
                said.starts_with(&format!(
                    "the state's layer {l} {name} is {}; this session's is {was}",
                    was + 1
                )),
                "layer {l} {name}: {said}"
            );
        }
        // Another shape's header: the field it differs in is the one named.
        for (other, name) in [
            (Shape { ctx: 21, ..small() }, "cache"),
            (
                Shape {
                    layers: small().layers[..4].to_vec(),
                    ..small()
                },
                "layers",
            ),
        ] {
            let said = refused(&header_of(&other, 5));
            assert!(said.contains(name), "{name}: {said}");
        }
    }

    /// One layer's stores, owned, filled from a counter so that no two elements of a plane hold
    /// the same bits.
    enum Owned {
        Attention(Vec<u16>, Vec<u16>),
        Delta(Vec<f32>, Vec<f32>),
        Conv(Vec<f32>),
    }

    impl Owned {
        fn stores(&self) -> Stores<'_> {
            match self {
                Owned::Attention(k, v) => Stores::Attention(k, v),
                Owned::Delta(s, r) => Stores::Delta(s, r),
                Owned::Conv(r) => Stores::Conv(r),
            }
        }

        fn stores_mut(&mut self) -> StoresMut<'_> {
            match self {
                Owned::Attention(k, v) => StoresMut::Attention(k, v),
                Owned::Delta(s, r) => StoresMut::Delta(s, r),
                Owned::Conv(r) => StoresMut::Conv(r),
            }
        }
    }

    /// Every layer's stores of `shape`, filled with `seed`.
    fn filled(shape: &Shape, seed: usize) -> Vec<Owned> {
        let mix = |i: usize, l: usize| {
            (i.wrapping_mul(2_654_435_761)
                .wrapping_add(l * 40_503 + seed)
                >> 3) as u16
        };
        shape
            .layers
            .iter()
            .enumerate()
            .map(|(l, &layer)| match layer {
                Mixer::Attention { kv_heads, head, .. } => {
                    let k: Vec<u16> = (0..kv_heads * shape.ctx * head)
                        .map(|i| mix(i, l))
                        .collect();
                    let v = k.iter().map(|x| !x).collect();
                    Owned::Attention(k, v)
                }
                Mixer::Delta { lane, ring } => Owned::Delta(
                    (0..LANES * lane)
                        .map(|i| f32::from(mix(i, l)) + 0.25)
                        .collect(),
                    (0..ring).map(|i| f32::from(mix(i, l)) + 0.5).collect(),
                ),
                Mixer::Conv { ring } => {
                    Owned::Conv((0..ring).map(|i| f32::from(mix(i, l)) + 0.75).collect())
                }
            })
            .collect()
    }

    /// The state of `at` positions of `layers`, written.
    fn saved(shape: &Shape, layers: &[Owned], at: u32) -> Vec<u8> {
        let mut out = Vec::new();
        let wrote = shape
            .write_state(&mut out, at, layers.iter().map(Owned::stores))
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
            300,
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
    /// bytes equal the first's; the rows and the lane a state carries come back equal and every
    /// other element stays as it was, at every position of the cache (every lane, a plane's first
    /// and last row). Mutant: a restore that reads a lane at another place than a save took it
    /// from, or leaves a run unread.
    #[test]
    fn a_state_restored_and_saved_again_is_the_same_bytes_and_touches_only_its_stores() {
        let s = small();
        let from = filled(&s, 1);
        for at in 1..=20u32 {
            let first = saved(&s, &from, at);
            let mut into = filled(&s, 99);
            let before = filled(&s, 99);
            let mut input = first.as_slice();
            assert_eq!(s.read_header(&mut input).expect("its header"), at);
            s.read_body(&mut input, at, into.iter_mut().map(Owned::stores_mut))
                .expect("the body reads");
            assert!(input.is_empty(), "at {at}: the whole state was read");
            assert_eq!(saved(&s, &into, at), first, "at {at}: save, restore, save");
            for (l, &layer) in s.layers.iter().enumerate() {
                match (&from[l], &before[l], &into[l], layer) {
                    (
                        Owned::Attention(fk, fv),
                        Owned::Attention(bk, bv),
                        Owned::Attention(nk, nv),
                        Mixer::Attention { kv_heads, head, .. },
                    ) => {
                        let carried: Vec<usize> =
                            s.rows(kv_heads, head, at).into_iter().flatten().collect();
                        for (src, was, now) in [(fk, bk, nk), (fv, bv, nv)] {
                            let mut held = vec![false; now.len()];
                            for &i in &carried {
                                held[i] = true;
                            }
                            for (i, &h) in held.iter().enumerate() {
                                assert_eq!(
                                    now[i],
                                    if h { src[i] } else { was[i] },
                                    "at {at} layer {l} [{i}]"
                                );
                            }
                        }
                    }
                    (
                        Owned::Delta(fs, fr),
                        Owned::Delta(bs, br),
                        Owned::Delta(ns, nr),
                        Mixer::Delta { lane, .. },
                    ) => {
                        let carried = Shape::lane_range(lane, at);
                        for i in 0..ns.len() {
                            let want = if carried.contains(&i) { fs[i] } else { bs[i] };
                            assert_eq!(
                                ns[i].to_bits(),
                                want.to_bits(),
                                "at {at} layer {l} state[{i}]"
                            );
                        }
                        assert_eq!(
                            bytes_of(nr),
                            bytes_of(fr),
                            "at {at} layer {l}: the ring whole"
                        );
                        let _ = br;
                    }
                    (Owned::Conv(fr), _, Owned::Conv(nr), Mixer::Conv { .. }) => {
                        assert_eq!(
                            bytes_of(nr),
                            bytes_of(fr),
                            "at {at} layer {l}: the ring whole"
                        );
                    }
                    _ => panic!("layer {l}: the stores are not the shape's kind"),
                }
            }
        }
    }

    /// A store that is not the kind of layer the shape names, and a count of layers that is not
    /// the shape's, are refused by name on both sides, never zipped short.
    #[test]
    fn stores_that_are_not_the_shape_are_refused_by_name() {
        let s = small();
        let mut layers = filled(&s, 1);
        layers.swap(0, 1);
        match s.write_state(&mut Vec::new(), 3, layers.iter().map(Owned::stores)) {
            Err(StateFault::Engine(m)) => {
                assert!(m.contains("layer 0 is a gated delta layer"), "{m}")
            }
            other => panic!("a refusal by name, not {other:?}"),
        }
        let layers = filled(&s, 1);
        match s.write_state(&mut Vec::new(), 3, layers.iter().take(4).map(Owned::stores)) {
            Err(StateFault::Engine(m)) => {
                assert!(m.contains("4 layers of stores for a shape of 5"), "{m}")
            }
            other => panic!("a refusal by name, not {other:?}"),
        }
        let bytes = saved(&s, &layers, 3);
        let mut input = &bytes[s.header_bytes() as usize..];
        let mut into = filled(&s, 2);
        assert!(matches!(
            s.read_body(
                &mut input,
                3,
                into.iter_mut().take(2).map(Owned::stores_mut)
            ),
            Err(StateFault::Engine(_))
        ));
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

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

    /// The next `steps` ids and the logits row of each, host-fed from `first`.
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

    /// The probe of the sequence's byte form on a fixture or a model (`$BLOOMERY_REF_MODEL` names
    /// the file or folder the session opens, `$BLOOMERY_PROBE_POS` the comma list of positions,
    /// default `1,2,3,100,601,602,2150`): for each position a prompt, a save, a straight run of 6
    /// steps, a reset, a restore and the same 6 steps; the ids and every logits row must be bit
    /// equal. Then the same for a state saved after a step that ran a token ahead (a chain step),
    /// whose save waits that token out, and a save of the restored state that equals the first.
    /// The ms are `[side reading, no lease]`.
    #[test]
    #[ignore = "needs $BLOOMERY_REF_MODEL naming a model the session opens, and a Mac that holds it"]
    fn hw_qwen3moe_state_probe() {
        let path = std::env::var_os("BLOOMERY_REF_MODEL")
            .map(std::path::PathBuf::from)
            .expect("$BLOOMERY_REF_MODEL names the model file or folder");
        let positions: Vec<usize> = std::env::var("BLOOMERY_PROBE_POS")
            .unwrap_or_else(|_| "1,2,3,100,601,602,2150".to_owned())
            .split(',')
            .map(|p| p.trim().parse().expect("a position"))
            .collect();
        let ctx = positions.iter().max().copied().expect("a position") + 64;
        let instance = Session::instance_of(&path, ctx).expect("the check");
        let device = MetalDevice::open(instance).expect("a device");
        let mut s =
            Session::open(&device, device.library(), &path, ctx).expect("the session opens");
        let vocab = s.vocab();
        eprintln!(
            "probe: ctx {ctx}, {} layers, checkpoints {:?}, state at 1 position {} bytes",
            s.layer_count(),
            s.checkpoint_every(),
            s.shape().bytes_at(1)
        );
        for p in positions {
            for chain in [false, true] {
                s.reset().expect("reset");
                let prompt = ids(p, vocab);
                let t = Instant::now();
                let mut first = Target::prompt(&mut s, &prompt, Want::Argmax)
                    .expect("the prompt")
                    .argmax();
                let prefill_ms = t.elapsed().as_secs_f64() * 1e3;
                if chain {
                    // A chain step leaves the token at the next position running ahead.
                    first = Target::step(&mut s, first, Want::Argmax)
                        .expect("a chain step")
                        .argmax();
                }
                let at_pos = s.pos() as usize;
                assert_eq!(at_pos, p + usize::from(chain));
                let predicted = s.bytes_now();
                let t = Instant::now();
                let mut bytes = Vec::with_capacity(predicted as usize);
                let wrote = s.save(&mut bytes).expect("a save");
                let save_ms = t.elapsed().as_secs_f64() * 1e3;
                assert_eq!(wrote, predicted, "bytes_now is what save writes");
                assert_eq!(bytes.len() as u64, predicted);
                assert_eq!(s.peek(&bytes).expect("peek") as usize, at_pos);
                let (ids_a, rows_a) = run(&mut s, first, 6);
                s.reset().expect("reset");
                let t = Instant::now();
                let at = s.restore(&mut bytes.as_slice()).expect("a restore");
                let restore_ms = t.elapsed().as_secs_f64() * 1e3;
                assert_eq!(at as usize, at_pos);
                assert_eq!(s.pos() as usize, at_pos);
                let mut again = Vec::new();
                s.save(&mut again).expect("a second save");
                let bytes_equal = again == bytes;
                let (ids_b, rows_b) = run(&mut s, first, 6);
                let ids_equal = ids_a == ids_b;
                let rows_equal = rows_a.iter().zip(&rows_b).all(|(a, b)| {
                    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
                });
                eprintln!(
                    "probe P={p} chain={chain} at={at_pos} bytes={predicted} prefill_ms={prefill_ms:.1} \
                     save_ms={save_ms:.1} restore_ms={restore_ms:.1} save_restore_save_equal={bytes_equal} \
                     ids_equal={ids_equal} logits_equal={rows_equal} ids={ids_a:?} [side reading, no lease]"
                );
                assert!(
                    bytes_equal,
                    "P={p}: the state restored and saved again differs"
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
}
