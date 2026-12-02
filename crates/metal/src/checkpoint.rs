//! Host copies of a model's recurrent stores at chosen positions: the Metal
//! device half of [`runtime::seqstate`]. A body hands in its copied stores
//! as one list, always in the same order, and this owns the ledger's rules,
//! the stores' lengths and the copies.
//!
//! A store is f32 words or u16 words (an f16 plane's bits, copied as bits),
//! a fixed count of them ([`Store`]). A take reads each store as runs of its
//! source buffer in order, which the slot holds end to end ([`Src`]); a
//! restore writes the slot's words back over runs of the store's buffer in
//! the same order ([`Dst`]). A store copied whole is one run: a recurrent
//! state lane or a conv ring. A window ring's rows are two at most: the rows
//! below the point's position that the next pass reads
//! ([`runtime::stores::window_keep_runs`]), written back at the same rows.
//!
//! The caller holds the stream idle across every take and restore: no token
//! runs ahead, and the last step has settled. Every buffer is shared, so a
//! copy is the host's between those pages while no device work runs.
//!
//! A slot is one shared buffer per store, made when a take first asks for
//! it, so a short chat pins only the points it took. The slot records the
//! position its last finished copy holds, apart from the ledger: a restore
//! reads a slot only as that position ([`runtime::seqstate::restorable`]).
//! A copy that fails leaves the slot holding nothing a restore will read,
//! and the point is forgotten.
//!
//! A point may carry the target's final hidden row at the position before it
//! ([`runtime::mtp::PointRows`]), which the MTP draft rejoins a cut sequence
//! with; the rows stand exactly while their points do, so every move of the
//! ledger prunes them to its positions.

use std::fmt;
use std::ops::Range;

use bloomery_device::{DeviceError, Elem, Elems};
use objc2_metal::MTLDevice;
use runtime::mtp::PointRows;
use runtime::seqstate::{self, Cut, Kept, Ledger, Price, Take};

use crate::buffer::MetalBuffer;
use crate::handle::Handle;

const WHAT: &str = "checkpoint";

/// One store a checkpoint copies: its words and how many.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Store {
    /// f32 words: a recurrent state lane, a conv ring.
    F32(usize),
    /// u16 words: an f16 plane's rows, copied as bits.
    U16(usize),
}

impl Store {
    /// The store's words.
    fn len(self) -> usize {
        match self {
            Store::F32(n) | Store::U16(n) => n,
        }
    }

    /// The bytes of its words, saturating (a store no host holds).
    #[must_use]
    pub(crate) fn bytes(self) -> u64 {
        u64::try_from(self.len().saturating_mul(self.word_bytes())).unwrap_or(u64::MAX)
    }

    /// The bytes of one of its words.
    fn word_bytes(self) -> usize {
        match self {
            Store::F32(_) => size_of::<f32>(),
            Store::U16(_) => size_of::<u16>(),
        }
    }

    /// The kind of its words, in a refusal.
    fn word(self) -> &'static str {
        match self {
            Store::F32(_) => "f32",
            Store::U16(_) => "u16",
        }
    }
}

/// What a take reads of one store: the runs of its source buffer, in order,
/// which the slot holds end to end.
pub(crate) enum Src<'a> {
    F32(Vec<&'a [f32]>),
    U16(Vec<&'a [u16]>),
}

impl Src<'_> {
    /// Its kind and the words of its runs, summed.
    fn shape(&self) -> Store {
        match self {
            Src::F32(runs) => Store::F32(runs.iter().map(|r| r.len()).sum()),
            Src::U16(runs) => Store::U16(runs.iter().map(|r| r.len()).sum()),
        }
    }
}

/// What a restore writes of one store: its buffer and the element ranges
/// the slot's words land in, in order.
pub(crate) enum Dst<'a> {
    F32(&'a mut MetalBuffer<f32>, Vec<Range<usize>>),
    U16(&'a mut MetalBuffer<u16>, Vec<Range<usize>>),
}

impl Dst<'_> {
    /// Its kind and the words of its ranges, summed; refused by name where a
    /// range is reversed or lies past the buffer.
    fn shape(&self, i: usize) -> Result<Store, Error> {
        fn words(i: usize, len: usize, runs: &[Range<usize>]) -> Result<usize, Error> {
            let mut n = 0usize;
            for r in runs {
                if r.start > r.end || r.end > len {
                    return Err(shape(format!(
                        "store {i}'s restore writes elements {r:?} of a buffer of {len}"
                    )));
                }
                n += r.len();
            }
            Ok(n)
        }
        Ok(match self {
            Dst::F32(buf, runs) => Store::F32(words(i, buf.pages().len().get(), runs)?),
            Dst::U16(buf, runs) => Store::U16(words(i, buf.pages().len().get(), runs)?),
        })
    }
}

/// One slot's buffer of a store, of the store's words.
enum SlotBuf {
    F32(MetalBuffer<f32>),
    U16(MetalBuffer<u16>),
}

/// One slot: a shared buffer per store, and the position its last finished
/// copy holds — none when made, and none again after a copy that failed.
struct Slot {
    bufs: Vec<SlotBuf>,
    holds: Option<u32>,
}

/// An f32 store a restore writes whole: its buffer and the element its copy
/// starts at.
pub(crate) struct Restore<'a> {
    pub(crate) buf: &'a mut MetalBuffer<f32>,
    pub(crate) at: Elems,
}

/// One model's checkpoints: the ledger, the stores' lengths, the slots.
pub(crate) struct Checkpoints {
    device: Handle<dyn MTLDevice>,
    ledger: Ledger,
    /// Each copied store, in the body's order.
    stores: Vec<Store>,
    slots: Vec<Slot>,
    every: u32,
    point_bytes: u64,
    /// The hidden row beside each point that carries one.
    rows: PointRows,
}

/// A copy or a plan this half refuses, by name.
#[derive(Debug)]
pub(crate) enum Error {
    /// The ledger's own refusal.
    Rule(seqstate::CheckpointError),
    /// A store list that is not the one the checkpoints were made for, or a
    /// slot the ledger named that this half does not hold.
    Shape { detail: String },
    /// A buffer the device did not make, or a copy it refused.
    Device(DeviceError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Rule(e) => write!(f, "{e}"),
            Error::Shape { detail } => write!(f, "{WHAT}: {detail}"),
            Error::Device(e) => write!(f, "{WHAT}: {e}"),
        }
    }
}

impl std::error::Error for Error {}

/// The bytes one checkpoint of `stores` copies.
pub(crate) fn point_bytes(stores: &[Store]) -> Result<u64, Error> {
    let mut bytes = 0u64;
    for &store in stores {
        let (n, what) = (store.len(), store.word());
        let width = u64::try_from(store.word_bytes()).map_err(|_| Error::Shape {
            detail: format!("the size of a {what} does not fit a byte count"),
        })?;
        let n = u64::try_from(n).map_err(|_| Error::Shape {
            detail: format!("a store of {n} {what}s passes a byte count"),
        })?;
        let row = n.checked_mul(width).ok_or_else(|| Error::Shape {
            detail: format!("a store of {n} {what}s overflows a byte count"),
        })?;
        bytes = bytes.checked_add(row).ok_or_else(|| Error::Shape {
            detail: "the checkpoint's stores overflow a byte count".to_string(),
        })?;
    }
    Ok(bytes)
}

fn shape(detail: impl Into<String>) -> Error {
    Error::Shape {
        detail: detail.into(),
    }
}

impl Checkpoints {
    /// Checkpoints of f32 stores of `lens` f32s in a load of `ctx` positions,
    /// taken inside a prompt call every `every` positions
    /// ([`Checkpoints::open_stores`]).
    pub(crate) fn open(
        device: Handle<dyn MTLDevice>,
        lens: Vec<usize>,
        ctx: u64,
        every: u32,
    ) -> Result<Checkpoints, Error> {
        Self::open_stores(
            device,
            lens.into_iter().map(Store::F32).collect(),
            ctx,
            every,
        )
    }

    /// Checkpoints of `stores` in a load of `ctx` positions, taken inside a
    /// prompt call every `every` positions. The slot count is what
    /// [`Price::budget`] grants at `ctx`; the buffers are made later, one slot
    /// at a time. Refused by name when the budget holds none, or when a store
    /// holds no word.
    pub(crate) fn open_stores(
        device: Handle<dyn MTLDevice>,
        stores: Vec<Store>,
        ctx: u64,
        every: u32,
    ) -> Result<Checkpoints, Error> {
        if stores.is_empty() || stores.iter().any(|s| s.len() == 0) {
            return Err(shape(
                "a checkpoint copies no store: every store it names holds words",
            ));
        }
        let point_bytes = point_bytes(&stores)?;
        let budget = Price { point_bytes, every }
            .budget(ctx)
            .map_err(Error::Rule)?;
        let cap = seqstate::capacity(budget, point_bytes).map_err(Error::Rule)?;
        let ledger = Ledger::new(cap, every).map_err(Error::Rule)?;
        seqstate::check_ledger(budget, ledger.capacity(), point_bytes).map_err(Error::Rule)?;
        Ok(Checkpoints {
            device,
            ledger,
            stores,
            slots: Vec::new(),
            every,
            point_bytes,
            rows: PointRows::new(),
        })
    }

    /// Bytes one checkpoint copies.
    #[must_use]
    pub(crate) fn point_bytes(&self) -> u64 {
        self.point_bytes
    }

    /// Checkpoints the budget holds.
    #[must_use]
    pub(crate) fn capacity(&self) -> usize {
        self.ledger.capacity()
    }

    /// The spacing of a prompt call's inner checkpoints.
    #[must_use]
    pub(crate) fn every(&self) -> u32 {
        self.every
    }

    /// The checkpoints' positions, ascending.
    #[must_use]
    pub(crate) fn positions(&self) -> Vec<u32> {
        self.ledger.positions()
    }

    /// The positions a prompt call from `from` to `to` takes a checkpoint at.
    #[must_use]
    pub(crate) fn marks(&self, from: u32, to: u32) -> Vec<u32> {
        seqstate::marks(from, to, self.every)
    }

    /// The longest prefix of at most `n` positions a cut keeps of the `held`
    /// the model stands at.
    #[must_use]
    pub(crate) fn kept(&self, n: u32, held: u32) -> Kept {
        self.ledger.keep(n, held)
    }

    /// A checkpoint at `at` of f32 stores each read whole from its slice in
    /// `src` ([`Checkpoints::take_runs`]).
    pub(crate) fn take(&mut self, at: u32, src: &[&[f32]]) -> Result<(), Error> {
        let runs: Vec<Src<'_>> = src.iter().map(|&s| Src::F32(vec![s])).collect();
        self.take_runs(at, &runs)
    }

    /// A checkpoint at `at`, the position the model stands at, from `src` in
    /// the body's order, each store's runs held end to end. A store list that
    /// is not the one the checkpoints were made for (a count, a kind, a
    /// store's words) is refused by name before the ledger moves. A slot the
    /// device does not make is forgotten, so nothing names it.
    pub(crate) fn take_runs(&mut self, at: u32, src: &[Src<'_>]) -> Result<(), Error> {
        self.check_stores("copy", src.iter().map(Src::shape).map(Ok))?;
        let taken = self.ledger.take(at).map_err(Error::Rule)?;
        // An eviction took a point, and its row goes with it.
        self.prune_rows();
        match taken {
            Take::Empty | Take::Held => Ok(()),
            Take::Copy { slot, .. } => {
                if let Err(e) = self.copy_into(slot, at, src) {
                    let forgot = self.ledger.forget(at);
                    self.prune_rows();
                    if let Err(forgotten) = forgot {
                        return Err(shape(format!(
                            "{e}; and the point at {at} was not forgotten: {forgotten}"
                        )));
                    }
                    return Err(e);
                }
                Ok(())
            }
        }
    }

    /// The target's final hidden row at position `at - 1` beside the point at
    /// `at`, replacing the one there. Refused by name where no point stands:
    /// a row stands only beside its point.
    pub(crate) fn keep_row(&mut self, at: u32, row: &[f32]) -> Result<(), Error> {
        if !self.ledger.positions().contains(&at) {
            return Err(shape(format!(
                "a hidden row for position {at}, where no checkpoint stands"
            )));
        }
        self.rows.put(at, row);
        Ok(())
    }

    /// The hidden row beside the point at `at`, if it carries one.
    #[must_use]
    pub(crate) fn row(&self, at: u32) -> Option<&[f32]> {
        self.rows.get(at)
    }

    /// Rows only for the points the ledger holds.
    fn prune_rows(&mut self) {
        self.rows.retain_points(&self.ledger.positions());
    }

    /// Plan a cut to `n` of the `held` positions and carry it out into `dst`,
    /// one f32 store in the body's order, each copied once from the slot's
    /// pages into the store's buffer from `at` ([`Checkpoints::cut_runs`]).
    pub(crate) fn cut(&mut self, n: u32, held: u32, dst: &mut [Restore<'_>]) -> Result<(), Error> {
        let lens: Vec<usize> = self.stores.iter().map(|s| s.len()).collect();
        if dst.len() != lens.len() {
            return Err(shape(format!(
                "a restore of {} stores; the checkpoint holds {}",
                dst.len(),
                lens.len()
            )));
        }
        let mut runs: Vec<Dst<'_>> = dst
            .iter_mut()
            .zip(lens)
            .map(|(d, want)| {
                // One run: the store whole from `at`.
                let whole = d.at.get()..d.at.get() + want;
                Dst::F32(&mut *d.buf, vec![whole])
            })
            .collect();
        self.cut_runs(n, held, &mut runs)
    }

    /// Plan a cut to `n` of the `held` positions and carry it out into `dst`,
    /// one store in the body's order, the slot's words written once over its
    /// ranges in order. A store list that is not the one the checkpoints were
    /// made for, or a range past its buffer, is refused before the ledger
    /// moves. [`Cut::Stay`] writes nothing; [`Cut::Empty`] zeroes the ranges;
    /// a write the device refuses partway is [`Error::Device`], the stores
    /// before it already written.
    pub(crate) fn cut_runs(&mut self, n: u32, held: u32, dst: &mut [Dst<'_>]) -> Result<(), Error> {
        self.check_stores("restore", dst.iter().enumerate().map(|(i, d)| d.shape(i)))?;
        let planned = self.ledger.cut(n, held).map_err(Error::Rule)?;
        // The cut dropped every point past `n`, and their rows with them.
        self.prune_rows();
        match planned {
            Cut::Stay => Ok(()),
            Cut::Empty => {
                for d in dst.iter_mut() {
                    match d {
                        Dst::F32(buf, runs) => zero(buf, runs, 0.0)?,
                        Dst::U16(buf, runs) => zero(buf, runs, 0)?,
                    }
                }
                self.ledger.applied();
                Ok(())
            }
            Cut::Restore { slot, at } => {
                self.restore(slot, at, dst)?;
                self.ledger.applied();
                Ok(())
            }
        }
    }

    /// Every point dropped and no cut waiting.
    pub(crate) fn clear(&mut self) {
        self.ledger.clear();
        self.rows.clear();
    }

    /// Holds `got`, a take's or a restore's stores, to the ones the
    /// checkpoints were made for: their count, each store's kind and words.
    fn check_stores(
        &self,
        what: &str,
        got: impl ExactSizeIterator<Item = Result<Store, Error>>,
    ) -> Result<(), Error> {
        if got.len() != self.stores.len() {
            return Err(shape(format!(
                "a {what} of {} stores; the checkpoint holds {}",
                got.len(),
                self.stores.len()
            )));
        }
        for (i, (got, &want)) in got.zip(&self.stores).enumerate() {
            let got = got?;
            if got != want {
                return Err(shape(format!(
                    "store {i} of the {what} is {} {}s; the checkpoint holds {} {}s",
                    got.len(),
                    got.word(),
                    want.len(),
                    want.word()
                )));
            }
        }
        Ok(())
    }

    /// The slot a take named. An index one past the slots made is allocated;
    /// a gap is refused, so a failed allocation is asked for again rather
    /// than read.
    fn ensure_slot(&mut self, slot: usize) -> Result<(), Error> {
        if slot < self.slots.len() {
            return Ok(());
        }
        if slot > self.slots.len() {
            return Err(shape(format!(
                "a checkpoint asked for slot {slot} with {} made",
                self.slots.len()
            )));
        }
        let mut bufs = Vec::with_capacity(self.stores.len());
        for &store in &self.stores {
            bufs.push(match store {
                Store::F32(n) => {
                    SlotBuf::F32(MetalBuffer::new(&self.device, Elems(n)).map_err(Error::Device)?)
                }
                Store::U16(n) => {
                    SlotBuf::U16(MetalBuffer::new(&self.device, Elems(n)).map_err(Error::Device)?)
                }
            });
        }
        self.slots.push(Slot { bufs, holds: None });
        Ok(())
    }

    fn copy_into(&mut self, slot: usize, at: u32, src: &[Src<'_>]) -> Result<(), Error> {
        self.ensure_slot(slot)?;
        let kept = &mut self.slots[slot];
        // A copy that stops midway holds no position a restore may read.
        kept.holds = None;
        for (i, (buf, runs)) in kept.bufs.iter_mut().zip(src).enumerate() {
            match (buf, runs) {
                (SlotBuf::F32(buf), Src::F32(runs)) => gather(buf, runs)?,
                (SlotBuf::U16(buf), Src::U16(runs)) => gather(buf, runs)?,
                _ => return Err(shape(format!("store {i}'s copy is of another kind"))),
            }
        }
        kept.holds = Some(at);
        Ok(())
    }

    fn restore(&self, slot: usize, at: u32, dst: &mut [Dst<'_>]) -> Result<(), Error> {
        let kept = self
            .slots
            .get(slot)
            .ok_or_else(|| shape(format!("a restore from slot {slot}, which was never made")))?;
        seqstate::restorable(slot, kept.holds, at).map_err(Error::Rule)?;
        for (i, (buf, d)) in kept.bufs.iter().zip(dst.iter_mut()).enumerate() {
            match (buf, d) {
                (SlotBuf::F32(buf), Dst::F32(to, runs)) => scatter(buf, to, runs)?,
                (SlotBuf::U16(buf), Dst::U16(to, runs)) => scatter(buf, to, runs)?,
                _ => return Err(shape(format!("store {i}'s restore is of another kind"))),
            }
        }
        Ok(())
    }
}

/// `runs` written end to end into `slot` from its start.
fn gather<T: Elem>(slot: &mut MetalBuffer<T>, runs: &[&[T]]) -> Result<(), Error> {
    let mut at = 0usize;
    for run in runs {
        slot.write_at(Elems(at), run).map_err(Error::Device)?;
        at += run.len();
    }
    Ok(())
}

/// `slot`'s words written over `runs` of `dst` in order, end to end from the
/// slot's start.
fn scatter<T: Elem>(
    slot: &MetalBuffer<T>,
    dst: &mut MetalBuffer<T>,
    runs: &[Range<usize>],
) -> Result<(), Error> {
    // SAFETY: no device work binds a slot's buffer, and the host writes one
    // only through `&mut Checkpoints` (a take's copy), so nothing writes these
    // pages while the restore, under `&Checkpoints`, reads them here.
    let src = unsafe { slot.pages().as_slice() };
    let mut from = 0usize;
    for r in runs {
        let words = src
            .get(from..from + r.len())
            .ok_or_else(|| shape(format!("a restore reads past its slot at {from}")))?;
        dst.write_at(Elems(r.start), words).map_err(Error::Device)?;
        from += r.len();
    }
    Ok(())
}

/// `runs` of `dst` set to `zero`.
fn zero<T: Elem>(dst: &mut MetalBuffer<T>, runs: &[Range<usize>], zero: T) -> Result<(), Error> {
    for r in runs {
        dst.write_at(Elems(r.start), &vec![zero; r.len()])
            .map_err(Error::Device)?;
    }
    Ok(())
}

/// These tests make buffers on the machine's Metal device, which a take's slots and a restore's
/// stores are made of, so they run on an Apple Silicon Mac (`just lab-metal`).
#[cfg(test)]
mod tests {
    use objc2_metal::MTLCreateSystemDefaultDevice;
    use runtime::stores::window_keep_runs;

    use super::*;

    fn device() -> Handle<dyn MTLDevice> {
        Handle(
            MTLCreateSystemDefaultDevice().expect(
                "a Metal device: the checkpoint tests make buffers on one (`just lab-metal`)",
            ),
        )
    }

    fn buffer<T: Elem>(device: &Handle<dyn MTLDevice>, words: &[T]) -> MetalBuffer<T> {
        let mut buffer = MetalBuffer::new(device, Elems(words.len())).expect("a buffer");
        buffer.write(words).expect("the lengths match");
        buffer
    }

    /// `n` f32 words of arbitrary bits: a quiet NaN with a payload, a negative zero and a
    /// subnormal among them, which only a bit copy keeps.
    fn f32_words(seed: u32, n: usize) -> Vec<f32> {
        let mut words: Vec<f32> = (0..n)
            .map(|i| {
                let i = u32::try_from(i).expect("a small index");
                f32::from_bits(seed.wrapping_mul(0x9E37_79B9) ^ i.wrapping_mul(0x85EB_CA6B))
            })
            .collect();
        let special = [f32::from_bits(0x7fc0_1234), -0.0, f32::from_bits(1)];
        for (word, special) in words.iter_mut().zip(special) {
            *word = special;
        }
        words
    }

    fn u16_words(seed: u16, n: usize) -> Vec<u16> {
        (0..n)
            .map(|i| {
                u16::try_from(i)
                    .expect("a small index")
                    .wrapping_mul(0x9E37)
                    ^ seed
            })
            .collect()
    }

    fn bits(words: &[f32]) -> Vec<u32> {
        words.iter().map(|w| w.to_bits()).collect()
    }

    fn f32_bits(buffer: &MetalBuffer<f32>) -> Vec<u32> {
        bits(&buffer.pages().to_vec())
    }

    /// `base` with the words of `over` at `ranges`: a store after a restore of a copy taken from
    /// `over`, every word outside the ranges as the run left it.
    fn overlaid<T: Copy>(base: &[T], over: &[T], ranges: &[Range<usize>]) -> Vec<T> {
        let mut out = base.to_vec();
        for r in ranges {
            out[r.clone()].copy_from_slice(&over[r.clone()]);
        }
        out
    }

    /// One run: a store whole from its start.
    fn whole(len: usize) -> Vec<Range<usize>> {
        let run = 0..len;
        vec![run]
    }

    /// `base` with `ranges` set to `zero`.
    fn zeroed<T: Copy>(base: &[T], ranges: &[Range<usize>], zero: T) -> Vec<T> {
        let mut out = base.to_vec();
        for r in ranges {
            out[r.clone()].fill(zero);
        }
        out
    }

    /// A delta layer's two stores as the qwen session restores them: the state's lane at its
    /// offset and the conv ring whole from its start.
    fn lane_and_ring<'a>(
        state: &'a mut MetalBuffer<f32>,
        lane_at: usize,
        ring: &'a mut MetalBuffer<f32>,
    ) -> [Restore<'a>; 2] {
        [
            Restore {
                buf: state,
                at: Elems(lane_at),
            },
            Restore {
                buf: ring,
                at: Elems(0),
            },
        ]
    }

    /// A delta layer's stores as the qwen session takes and restores them: a state lane (one
    /// slice of the state's three lanes, written back at the lane's offset) and a conv ring
    /// (whole, from its start). Each restore puts the bits of the take back over exactly the
    /// words the take read, and the words beside them stay as the run left them.
    ///
    /// Mutants: `Checkpoints::cut`'s `let whole = d.at.get()..d.at.get() + want;` as `0..want`,
    /// and the f32 arm of the cut to 0 (`zero(buf, runs, 0.0)`) as `zero(buf, runs, 1.0)`.
    #[test]
    fn a_whole_f32_store_comes_back_bit_for_bit_at_its_offset() {
        const LANE: usize = 6;
        const LANES: usize = 3;
        const RING: usize = 10;
        let dev = device();
        let mut points =
            Checkpoints::open(dev.clone(), vec![LANE, RING], 20, 8).expect("room for points");
        assert_eq!(points.capacity(), 4);
        let (state8, ring8) = (f32_words(1, LANES * LANE), f32_words(2, RING));
        let (state16, ring16) = (f32_words(3, LANES * LANE), f32_words(4, RING));
        let lane8 = 2 * LANE..3 * LANE;
        points
            .take(8, &[&state8[lane8.clone()], ring8.as_slice()])
            .expect("a take at 8");
        points
            .take(16, &[&state16[LANE..2 * LANE], ring16.as_slice()])
            .expect("a take at 16");
        assert_eq!(points.positions(), [8, 16]);

        // The run went on to 20 and wrote both stores.
        let (state_run, ring_run) = (f32_words(5, LANES * LANE), f32_words(6, RING));
        let (mut state, mut ring) = (buffer(&dev, &state_run), buffer(&dev, &ring_run));
        points
            .cut(
                8,
                20,
                &mut lane_and_ring(&mut state, lane8.start, &mut ring),
            )
            .expect("a cut to the point at 8");
        assert_eq!(
            f32_bits(&state),
            bits(&overlaid(&state_run, &state8, std::slice::from_ref(&lane8))),
            "the lane at 8 back at its offset, the other lanes as the run left them"
        );
        assert_eq!(f32_bits(&ring), bits(&ring8), "the ring whole");
        assert_eq!(
            points.positions(),
            [8],
            "the point at 16 is another branch's"
        );

        // A cut to the position it stands at writes nothing and leaves no cut waiting: a take
        // at the next position is not refused.
        let (state_again, ring_again) = (f32_words(7, LANES * LANE), f32_words(8, RING));
        state.write(&state_again).expect("the lengths match");
        ring.write(&ring_again).expect("the lengths match");
        points
            .cut(8, 8, &mut lane_and_ring(&mut state, lane8.start, &mut ring))
            .expect("a cut to the held position");
        assert_eq!(f32_bits(&state), bits(&state_again));
        assert_eq!(f32_bits(&ring), bits(&ring_again));
        let (state12, ring12) = (f32_words(9, LANES * LANE), f32_words(10, RING));
        points
            .take(12, &[&state12[..LANE], ring12.as_slice()])
            .expect("a take at 12");

        // The same point restores twice: a restore leaves its slot as it was.
        points
            .cut(
                8,
                12,
                &mut lane_and_ring(&mut state, lane8.start, &mut ring),
            )
            .expect("a second cut to the point at 8");
        assert_eq!(
            f32_bits(&state),
            bits(&overlaid(
                &state_again,
                &state8,
                std::slice::from_ref(&lane8)
            ))
        );
        assert_eq!(f32_bits(&ring), bits(&ring8));
        assert_eq!(points.positions(), [8]);

        // A cut to 0 zeroes the words a restore would write, and none beside them.
        let (state_last, ring_last) = (f32_words(11, LANES * LANE), f32_words(12, RING));
        state.write(&state_last).expect("the lengths match");
        ring.write(&ring_last).expect("the lengths match");
        points
            .cut(0, 8, &mut lane_and_ring(&mut state, lane8.start, &mut ring))
            .expect("a cut to 0");
        assert_eq!(
            f32_bits(&state),
            bits(&zeroed(&state_last, &[lane8], 0.0)),
            "the lane's words zero, the other lanes as the run left them"
        );
        assert_eq!(f32_bits(&ring), bits(&[0.0; RING]));
        assert!(points.positions().is_empty());
    }

    const HEADS: usize = 2;
    const ROWS: usize = 8;
    const HEAD: usize = 4;
    const WINDOW: usize = 5;
    const PLANE: usize = HEADS * ROWS * HEAD;
    /// The words of the `WINDOW - 1` keys below a position, every head's.
    const KEPT: usize = HEADS * (WINDOW - 1) * HEAD;

    /// The element ranges of a plane (`[head][row][HEAD]`, `ROWS` rows to a head) that a point at
    /// `at` copies: every head's, a head's rows one run of its ring or two where the window wraps
    /// it, as the Inkling session builds them.
    fn window_ranges(at: u32) -> Vec<Range<usize>> {
        let rows = u64::try_from(ROWS).expect("a small ring");
        let window = u64::try_from(WINDOW).expect("a small window");
        let runs = window_keep_runs(u64::from(at), window, rows);
        let mut ranges = Vec::new();
        for head in 0..HEADS {
            for run in runs.iter().filter(|r| !r.is_empty()) {
                let first = usize::try_from(run.start).expect("a row of the ring");
                let end = usize::try_from(run.end).expect("a row of the ring");
                ranges.push((head * ROWS + first) * HEAD..(head * ROWS + end) * HEAD);
            }
        }
        assert_eq!(ranges.iter().map(|r| r.len()).sum::<usize>(), KEPT);
        ranges
    }

    /// `plane`'s words at `ranges`, one run each, as a take reads them.
    fn runs<'a>(plane: &'a [u16], ranges: &[Range<usize>]) -> Vec<&'a [u16]> {
        ranges.iter().map(|r| &plane[r.clone()]).collect()
    }

    /// A windowed visit's three stores restored at position `n`: the conv ring whole and the K
    /// and V planes over `window_ranges(n)`.
    fn visit<'a>(
        ring: &'a mut MetalBuffer<f32>,
        k: &'a mut MetalBuffer<u16>,
        v: &'a mut MetalBuffer<u16>,
        n: u32,
    ) -> [Dst<'a>; 3] {
        let len = ring.pages().len().get();
        [
            Dst::F32(ring, whole(len)),
            Dst::U16(k, window_ranges(n)),
            Dst::U16(v, window_ranges(n)),
        ]
    }

    /// A windowed Inkling visit's stores: the conv ring whole and the K and V planes' window
    /// rows, a head's rows one run of its ring or two where the window wraps it. A take holds
    /// the runs end to end; a restore writes them back over the same ranges in the same order,
    /// and the planes' other rows stay as the run left them.
    ///
    /// Mutants: `gather`'s `at += run.len();` as `at += 0;`, `scatter`'s `from += r.len();` as
    /// `from += 0;`, and the u16 arm of the cut to 0 (`zero(buf, runs, 0)`) as `zero(buf, runs, 1)`.
    #[test]
    fn a_window_ring_comes_back_over_its_rows_in_the_order_they_were_taken() {
        const RING: usize = 6;
        // 10 wraps the 8 rows (rows 6..8 then 0..2, two runs a head); 13 does not (rows 1..5).
        assert_eq!(window_ranges(10).len(), 2 * HEADS);
        assert_eq!(window_ranges(13).len(), HEADS);

        let dev = device();
        let stores = vec![Store::F32(RING), Store::U16(KEPT), Store::U16(KEPT)];
        let mut points = Checkpoints::open_stores(dev.clone(), stores, 24, 8).expect("room");
        let copy = |at: u16| {
            (
                f32_words(u32::from(at), RING),
                u16_words(at, PLANE),
                u16_words(0x5a5a ^ at, PLANE),
            )
        };
        let (copy10, copy13) = (copy(10), copy(13));
        for (at, (ring, k, v)) in [(10, &copy10), (13, &copy13)] {
            let ranges = window_ranges(at);
            let src = [
                Src::F32(vec![ring.as_slice()]),
                Src::U16(runs(k, &ranges)),
                Src::U16(runs(v, &ranges)),
            ];
            points.take_runs(at, &src).expect("a take");
        }
        assert_eq!(points.positions(), [10, 13]);

        // The run stood at 16 and wrote every store since. The cut to 13 restores one run a head.
        let (ring_run, k_run, v_run) = (
            f32_words(20, RING),
            u16_words(21, PLANE),
            u16_words(22, PLANE),
        );
        let (mut ring, mut k, mut v) = (
            buffer(&dev, &ring_run),
            buffer(&dev, &k_run),
            buffer(&dev, &v_run),
        );
        points
            .cut_runs(13, 16, &mut visit(&mut ring, &mut k, &mut v, 13))
            .expect("a cut to 13");
        let ranges13 = window_ranges(13);
        assert_eq!(f32_bits(&ring), bits(&copy13.0));
        assert_eq!(k.pages().to_vec(), overlaid(&k_run, &copy13.1, &ranges13));
        assert_eq!(v.pages().to_vec(), overlaid(&v_run, &copy13.2, &ranges13));
        assert_eq!(points.positions(), [10, 13]);

        // The run went on to 16 again and wrote the planes: the cut to 10 restores the wrapped
        // rows, from the slot the copy at 13 did not touch.
        let (ring_run, k_run, v_run) = (
            f32_words(23, RING),
            u16_words(24, PLANE),
            u16_words(25, PLANE),
        );
        ring.write(&ring_run).expect("the lengths match");
        k.write(&k_run).expect("the lengths match");
        v.write(&v_run).expect("the lengths match");
        points
            .cut_runs(10, 16, &mut visit(&mut ring, &mut k, &mut v, 10))
            .expect("a cut to 10");
        let ranges10 = window_ranges(10);
        assert_eq!(f32_bits(&ring), bits(&copy10.0));
        assert_eq!(k.pages().to_vec(), overlaid(&k_run, &copy10.1, &ranges10));
        assert_eq!(v.pages().to_vec(), overlaid(&v_run, &copy10.2, &ranges10));
        assert_eq!(points.positions(), [10]);

        // A cut to 0 zeroes the ring and the rows the ranges name, and no other row.
        let (ring_last, k_last, v_last) = (
            f32_words(26, RING),
            u16_words(27, PLANE),
            u16_words(28, PLANE),
        );
        ring.write(&ring_last).expect("the lengths match");
        k.write(&k_last).expect("the lengths match");
        v.write(&v_last).expect("the lengths match");
        points
            .cut_runs(0, 10, &mut visit(&mut ring, &mut k, &mut v, 0))
            .expect("a cut to 0");
        let ranges0 = window_ranges(0);
        assert_eq!(f32_bits(&ring), bits(&[0.0; RING]));
        assert_eq!(k.pages().to_vec(), zeroed(&k_last, &ranges0, 0));
        assert_eq!(v.pages().to_vec(), zeroed(&v_last, &ranges0, 0));
        assert!(points.positions().is_empty());
    }

    fn shape(got: Result<(), Error>, what: &str) {
        assert!(matches!(got, Err(Error::Shape { .. })), "{what}: {got:?}");
    }

    /// A store list that is not the one the checkpoints were made for is refused by name before
    /// the ledger moves, whether a take's or a restore's: a count, a kind, a store's words, a
    /// range past its buffer. The points stand and no cut waits.
    ///
    /// Mutant: `cut_runs`'s `self.check_stores("restore", ...)?;` removed.
    #[test]
    fn a_store_list_the_checkpoints_were_not_made_for_is_refused_and_moves_nothing() {
        let dev = device();
        let stores = vec![Store::F32(4), Store::U16(6)];
        let mut points = Checkpoints::open_stores(dev.clone(), stores, 20, 8).expect("room");
        let (ring, plane) = (f32_words(1, 4), u16_words(1, 6));
        shape(
            points.take_runs(8, &[Src::F32(vec![&ring[..3]]), Src::U16(vec![&plane])]),
            "a store short of its words",
        );
        shape(
            points.take_runs(8, &[Src::U16(vec![&plane[..4]]), Src::U16(vec![&plane])]),
            "a store of another kind",
        );
        shape(
            points.take_runs(8, &[Src::F32(vec![&ring])]),
            "a store missing",
        );
        assert!(
            points.positions().is_empty(),
            "no refused take left a point"
        );
        for at in [8, 12] {
            let planes = vec![&plane[..2], &plane[2..]];
            points
                .take_runs(at, &[Src::F32(vec![&ring]), Src::U16(planes)])
                .expect("a take");
        }

        let (ring_run, plane_run) = (f32_words(2, 4), u16_words(2, 6));
        let (mut ring_b, mut plane_b) = (buffer(&dev, &ring_run), buffer(&dev, &plane_run));
        let refused = |points: &mut Checkpoints, dst: &mut [Dst<'_>], what: &str| {
            shape(points.cut_runs(8, 12, dst), what);
            assert_eq!(
                points.positions(),
                [8, 12],
                "{what}: the cut dropped a point"
            );
        };
        refused(
            &mut points,
            &mut [
                Dst::F32(&mut ring_b, whole(4)),
                Dst::U16(&mut plane_b, vec![0..3, 4..7]),
            ],
            "a range past its buffer",
        );
        refused(
            &mut points,
            &mut [
                Dst::F32(&mut ring_b, whole(4)),
                Dst::U16(&mut plane_b, vec![0..3, 3..5]),
            ],
            "ranges short of the store's words",
        );
        refused(
            &mut points,
            &mut [Dst::F32(&mut ring_b, whole(4))],
            "a store missing",
        );
        assert_eq!(
            f32_bits(&ring_b),
            bits(&ring_run),
            "a refused cut wrote nothing"
        );
        assert_eq!(plane_b.pages().to_vec(), plane_run);

        // No cut waits: the ledger takes a point past the held position, and restores 8.
        points
            .take_runs(16, &[Src::F32(vec![&ring]), Src::U16(vec![&plane])])
            .expect("a take after the refusals");
        points
            .cut_runs(
                8,
                16,
                &mut [
                    Dst::F32(&mut ring_b, whole(4)),
                    Dst::U16(&mut plane_b, vec![0..3, 3..6]),
                ],
            )
            .expect("a cut after the refusals");
        assert_eq!(f32_bits(&ring_b), bits(&ring));
        assert_eq!(plane_b.pages().to_vec(), plane);
    }
}
