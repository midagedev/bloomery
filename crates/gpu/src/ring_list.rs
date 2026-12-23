//! The list of a second walk's attention over two banks of rows (GLM-5.4's looped region).
//!
//! A region's second walk attends one softmax over the rows the first walk's selection picked and
//! the walk's own last `window` rows. Both banks lie in one K/V tensor, the context's rows first
//! and a [`Ring`] of the walk's own rows after them, so one list names them all and the
//! selected-row attention (`flash::flash_latent_mma_sel` and its merge) runs over it as it is.
//!
//! `ring_list_join` writes that list for `m` rows at once: a row's first list, `counts[t]` of at
//! most `top_k` entries, then the ring rows of positions `max(0, p − window + 1) ..= p`, `p =
//! pos[t]`, ascending. The live count is `counts[t] + min(p + 1, window)` and the stride `top_k +
//! window`. A position both banks hold is listed twice, once a bank: the two rows are different
//! values, and the softmax counts both. The counts and positions are device words, so a captured
//! step replays at any depth.
//!
//! A unit of `m` rows appends all of them before any is read. The ring therefore holds at least
//! `window + m − 1` rows ([`Ring::len_for`]): with fewer, the unit's last rows overwrite what its
//! first ones still attend.

use crate::fault::{FaultSink, FaultSite};
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Threads a block takes; the entry's `launch_bounds` spells the same count.
const THREADS: u32 = 256;

/// A walk's own rows in a K/V tensor: `len` rows from row `base`, the row count of the context
/// before them. The one owner of where a position's row lies: the append's target row and the
/// list's entry are both [`Ring::row`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring {
    /// The ring's first row, and so the context's rows.
    pub base: u32,
    /// Rows of the ring.
    pub len: u32,
}

impl Ring {
    /// The fewest rows a ring needs for a window of `window` rows under units of at most `m`.
    #[must_use]
    pub const fn len_for(window: usize, m: usize) -> usize {
        window + m - 1
    }

    /// The tensor row of position `q`.
    #[inline(always)]
    #[must_use]
    pub const fn row(self, q: u32) -> u32 {
        self.base + q % self.len
    }
}

#[cuda_module]
mod ring_list_kernels {
    use super::*;

    /// Cell `c` of row `t`'s list, one thread a cell (the module doc). A cell at or past the live
    /// count is not written. A first count of 0, past `top_k` or past the row's `p + 1` visible
    /// rows raises [`FaultSite::KeyCount`], a position with no context row
    /// [`FaultSite::CachePos`]; either leaves the row a live count of 0, which the attention
    /// refuses too.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            list.len() >= m * top_k,
            counts.len() >= m,
            pos.len() >= m,
            out.len() >= m * (top_k + window),
            live.len() >= m,
            top_k >= 1,
            ring_len >= 1
        )
    )]
    pub fn ring_list_join(
        list: &[u32],
        counts: &[u32],
        pos: &[u32],
        m: u32,
        top_k: u32,
        window: u32,
        ring_base: u32,
        ring_len: u32,
        fault: FaultSink,
        mut out: DisjointSlice<u32>,
        mut live: DisjointSlice<u32>,
    ) {
        let i = thread::index_1d().get();
        let stride = top_k + window;
        // The launcher holds m · stride to a u32, so the cell's division is a 32-bit one.
        if i >= (m * stride) as usize {
            return;
        }
        let t = i as u32 / stride;
        let c = i as u32 - t * stride;
        // SAFETY: t < m, the length the launch contract gives both slices.
        let (n, p) = unsafe {
            (
                *counts.get_unchecked(t as usize),
                *pos.get_unchecked(t as usize),
            )
        };
        let stands = p < ring_base;
        // Past `stands`, p + 1 <= ring_base does not wrap.
        let counted = n >= 1 && n <= top_k && (!stands || n <= p + 1);
        let mut held = 0;
        if stands && counted {
            let own = if p + 1 < window { p + 1 } else { window };
            held = n + own;
            if c < held {
                let row = if c < n {
                    // SAFETY: c < n <= top_k and t < m put the entry inside list (launch
                    // contract).
                    unsafe { *list.get_unchecked((t * top_k + c) as usize) }
                } else {
                    let ring = Ring {
                        base: ring_base,
                        len: ring_len,
                    };
                    ring.row(p + 1 - own + (c - n))
                };
                // SAFETY: i < m · stride <= out.len() (launch contract); thread i alone writes
                // cell i.
                unsafe { *out.get_unchecked_mut(i) = row };
            }
        } else if c == 0 {
            if !stands {
                fault.raise(FaultSite::CachePos);
            }
            if !counted {
                fault.raise(FaultSite::KeyCount);
            }
        }
        if c == 0 {
            // SAFETY: t < m <= live.len() (launch contract); the row's first cell alone writes
            // its count.
            unsafe { *live.get_unchecked_mut(t as usize) = held };
        }
    }
}

/// What the list of a second walk is made of ([`RingListKernels::enqueue`]).
pub struct RingListArgs<'a> {
    /// The first walk's lists, `[m × top_k]`.
    pub list: &'a DeviceBuffer<u32>,
    /// Their live counts, `min(p + 1, top_k)` a row.
    pub counts: &'a DeviceBuffer<u32>,
    /// The rows' positions.
    pub pos: &'a DeviceBuffer<u32>,
    /// Rows: all of a unit's, so the ring's length is held to what the unit needs.
    pub m: usize,
    /// The first lists' stride.
    pub top_k: usize,
    /// Rows of its own a row attends, itself among them.
    pub window: usize,
    /// Where the second walk's own rows lie.
    pub ring: Ring,
    /// Where a refused row raises.
    pub fault: FaultSink,
    /// The second walk's lists, `[m × (top_k + window)]`.
    pub out: &'a mut DeviceBuffer<u32>,
    /// Their live counts.
    pub live: &'a mut DeviceBuffer<u32>,
}

/// The loaded module. Owns no stream: the launch takes the engine stream.
pub struct RingListKernels {
    module: ring_list_kernels::LoadedModule,
}

impl RingListKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<RingListKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for the module above; the
        // launcher checks the launch contract.
        let module = unsafe { crate::shared_module!(ring_list_kernels, ctx)? };
        Ok(RingListKernels { module })
    }

    /// Enqueue the lists of `a.m` rows (the module doc): `ceil(m · (top_k + window) / 256)`
    /// blocks. Refused by name, nothing enqueued: no row, no top-k or no window, a ring shorter
    /// than [`Ring::len_for`] or past a u32 row, a short buffer. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue(&self, stream: &CudaStream, a: RingListArgs<'_>) -> Result<(), GpuError> {
        const WHAT: &str = "ring_list::enqueue";
        let bad = |detail: String| Err(GpuError::shape(WHAT, detail));
        let Ring { base, len } = a.ring;
        if a.m == 0 || a.top_k == 0 || a.window == 0 {
            return bad(format!(
                "{} rows of a top {} and a window of {}: at least one of each",
                a.m, a.top_k, a.window
            ));
        }
        if (len as usize) < Ring::len_for(a.window, a.m) || base.checked_add(len).is_none() {
            return bad(format!(
                "a ring of {len} rows from row {base}: {} rows under a window of {} need {}",
                a.m,
                a.window,
                Ring::len_for(a.window, a.m)
            ));
        }
        let Some(cells) = a.m.checked_mul(a.top_k + a.window) else {
            return bad(format!("{} rows of {} cells", a.m, a.top_k + a.window));
        };
        crate::short(
            WHAT,
            &[
                ("list", a.list.len(), a.m * a.top_k),
                ("counts", a.counts.len(), a.m),
                ("pos", a.pos.len(), a.m),
                ("out", a.out.len(), cells),
                ("live", a.live.len(), a.m),
            ],
        )?;
        let cells = launch_u32(WHAT, "cells", cells)?;
        let prep = self.module.prepare_ring_list_join(LaunchConfig1D::new(
            cells.div_ceil(THREADS),
            THREADS,
            0,
        ))?;
        self.module.ring_list_join(
            stream,
            &prep,
            a.list,
            a.counts,
            a.pos,
            launch_u32(WHAT, "m", a.m)?,
            launch_u32(WHAT, "top_k", a.top_k)?,
            launch_u32(WHAT, "window", a.window)?,
            base,
            len,
            a.fault,
            a.out,
            a.live,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash::{
        FlashGeom, FlashMergeSelArgs, FlashSelArgs, f32_to_f16_bits, half_bits_to_f32,
        partials_ms_len, partials_v_len,
    };
    use crate::q8f32::Q8_0GemvHeadsMcolArgs;
    use crate::tensor::{Window, WindowMut};
    use crate::test_gguf::Rng;
    use crate::weights::{Q8Block, q8_0_planes};
    use crate::{DeviceTensor, Gpu};

    /// What a cell or a word no launch wrote holds.
    const UNWRITTEN: u32 = 0xdead_beef;

    /// A generator of its own for each `(a, b)`: the splitmix64 finalizer over the pair.
    fn rng_of(a: usize, b: usize) -> Rng {
        let mut z = ((a as u64) << 40 ^ b as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x51ab;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        Rng((z ^ (z >> 31)) | 1)
    }

    /// A first walk's list at position `p`: every row while they fit `top_k`, else `top_k` of
    /// them drawn at random, ascending.
    fn picks(p: usize, top_k: usize) -> Vec<u32> {
        let mut rows: Vec<u32> = (0..=p as u32).collect();
        if rows.len() > top_k {
            let mut rng = rng_of(2, p);
            for i in 0..top_k {
                let j = i + rng.below(rows.len() - i);
                rows.swap(i, j);
            }
            rows.truncate(top_k);
            rows.sort_unstable();
        }
        rows
    }

    /// The first walk's lists and counts of the rows at `at`; what lies past a count is a row no
    /// tensor holds.
    fn first_lists(at: &[u32], top_k: usize) -> (Vec<u32>, Vec<u32>) {
        let (mut list, mut counts) = (Vec::new(), Vec::new());
        for &p in at {
            let mut rows = picks(p as usize, top_k);
            counts.push(rows.len() as u32);
            rows.resize(top_k, u32::MAX);
            list.extend(rows);
        }
        (list, counts)
    }

    /// The op's four device inputs and two outputs, for `at.len()` rows.
    struct Lists {
        list: DeviceBuffer<u32>,
        counts: DeviceBuffer<u32>,
        pos: DeviceBuffer<u32>,
        out: DeviceBuffer<u32>,
        live: DeviceBuffer<u32>,
        shape: (usize, usize, usize),
    }

    impl Lists {
        fn new(stream: &CudaStream, at: &[u32], top_k: usize, window: usize) -> Lists {
            let (list, counts) = first_lists(at, top_k);
            let up = |v: &[u32]| DeviceBuffer::from_host(stream, v).expect("an upload");
            Lists {
                list: up(&list),
                counts: up(&counts),
                pos: up(at),
                out: up(&vec![UNWRITTEN; at.len() * (top_k + window)]),
                live: up(&vec![UNWRITTEN; at.len()]),
                shape: (at.len(), top_k, window),
            }
        }

        fn enqueue(&mut self, k: &RingListKernels, gpu: &Gpu, ring: Ring) -> Result<(), GpuError> {
            let (m, top_k, window) = self.shape;
            k.enqueue(
                gpu.stream(),
                RingListArgs {
                    list: &self.list,
                    counts: &self.counts,
                    pos: &self.pos,
                    m,
                    top_k,
                    window,
                    ring,
                    fault: gpu.unlabelled_sink(),
                    out: &mut self.out,
                    live: &mut self.live,
                },
            )
        }

        /// The lists and counts a launch left, held to the rule cell for cell.
        fn assert_rule(&self, stream: &CudaStream, at: &[u32], ring: Ring, case: &str) {
            let (_, top_k, window) = self.shape;
            let out = self.out.to_host_vec(stream).expect("the lists");
            let live = self.live.to_host_vec(stream).expect("the counts");
            for (t, &p) in at.iter().enumerate() {
                let mut want = picks(p as usize, top_k);
                let first = (p + 1).saturating_sub(window as u32);
                want.extend((first..=p).map(|q| ring.base + q % ring.len));
                assert_eq!(
                    live[t] as usize,
                    want.len(),
                    "{case}: row {t}, position {p}"
                );
                want.resize(top_k + window, UNWRITTEN);
                let got = &out[t * (top_k + window)..][..top_k + window];
                if let Some(c) = (0..want.len()).find(|&c| got[c] != want[c]) {
                    panic!(
                        "{case}: row {t}, position {p}, cell {c}: {} for {}",
                        got[c], want[c]
                    );
                }
            }
        }
    }

    /// A ring of `len_for` rows is the shortest whose unit leaves every row of its first row's
    /// window in place.
    #[test]
    fn a_ring_holds_the_first_rows_window_past_its_units_last_row() {
        for (window, m) in [(1usize, 1usize), (4, 1), (4, 3), (128, 40)] {
            let whole = |len: usize| {
                let ring = Ring {
                    base: 9,
                    len: len as u32,
                };
                (0..3 * len as u32 + 1).all(|p| {
                    let last = p + m as u32 - 1;
                    let first = (p + 1).saturating_sub(window as u32);
                    (first..=p).all(|q| (q + 1..=last).all(|r| ring.row(r) != ring.row(q)))
                })
            };
            let len = Ring::len_for(window, m);
            assert!(whole(len), "window {window}, {m} rows: {len} rows");
            assert!(
                len == 1 || !whole(len - 1),
                "window {window}, {m} rows: {} rows would do",
                len - 1
            );
        }
    }

    /// The op's cells against the rule, at a small shape and at GLM-5.4's, for units that cross
    /// the window's edge, the top-k's and the ring's; a captured launch replays at other
    /// positions. Mutants: a window one row short, the ring row of the position after.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_second_walks_list_is_the_first_ones_then_the_rings_rows() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let k = RingListKernels::load(gpu.context()).expect("the kernels");
        gpu.clear_fault().expect("a clean word");
        for (top_k, window, len) in [(8, 4, 11), (64, 128, 135), (2_048, 128, 167)] {
            let ring = Ring { base: 6_000, len };
            let most = len as usize + 1 - window;
            for (p0, m) in [
                (0, 1),
                (0, most),
                (window - 2, most),
                (top_k - 2, most),
                (3 * len as usize - 2, most),
                (5_000, 1),
            ] {
                let at: Vec<u32> = (p0 as u32..).take(m).collect();
                let case = format!("top {top_k}, window {window}, ring {len}, {m} rows at {p0}");
                let mut lists = Lists::new(stream, &at, top_k, window);
                lists.enqueue(&k, &gpu, ring).expect("the launch");
                stream.synchronize().expect("synchronized");
                assert_eq!(gpu.take_fault().expect("the word"), None, "{case}");
                lists.assert_rule(stream, &at, ring, &case);
            }
            let at: Vec<u32> = (0..most as u32).collect();
            let mut lists = Lists::new(stream, &at, top_k, window);
            let graph = gpu
                .capture(|_| lists.enqueue(&k, &gpu, ring))
                .expect("the capture");
            for p0 in [5u32, 3_000] {
                let at: Vec<u32> = (p0..).take(most).collect();
                let (list, counts) = first_lists(&at, top_k);
                for (to, from) in [
                    (&mut lists.list, &list),
                    (&mut lists.counts, &counts),
                    (&mut lists.pos, &at),
                ] {
                    to.copy_from_host(stream, from)
                        .expect("the next step's words");
                }
                let blank = vec![UNWRITTEN; lists.out.len()];
                lists.out.copy_from_host(stream, &blank).expect("a blank");
                graph.launch(stream).expect("a replay");
                stream.synchronize().expect("synchronized");
                lists.assert_rule(stream, &at, ring, &format!("top {top_k}, replay at {p0}"));
            }
        }
    }

    /// A row with no list raises by its cause and leaves a count of 0, the rows beside it their
    /// lists; a ring too short for the unit never launches.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_row_with_no_list_raises_and_a_short_ring_is_refused() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let k = RingListKernels::load(gpu.context()).expect("the kernels");
        let ring = Ring { base: 100, len: 6 };
        for (name, count, p, site) in [
            ("no key", 0, 50, FaultSite::KeyCount),
            ("past the stride", 9, 50, FaultSite::KeyCount),
            ("past the position", 4, 2, FaultSite::KeyCount),
            ("past the context", 8, 100, FaultSite::CachePos),
            ("no position", 8, u32::MAX, FaultSite::CachePos),
        ] {
            let mut lists = Lists::new(stream, &[49, 50, 51], 8, 4);
            let words = |v: [u32; 3]| DeviceBuffer::from_host(stream, &v).expect("words");
            lists.counts = words([8, count, 8]);
            lists.pos = words([49, p, 51]);
            gpu.clear_fault().expect("a clean word");
            lists.enqueue(&k, &gpu, ring).expect("the launch");
            stream.synchronize().expect("synchronized");
            let fault = gpu.take_fault().expect("the word");
            assert_eq!(
                fault.and_then(|f| f.site()),
                Some(site),
                "{name}: {fault:?}"
            );
            let live = lists.live.to_host_vec(stream).expect("the counts");
            assert_eq!(live, [12, 0, 12], "{name}");
        }
        let short = Ring { len: 5, ..ring };
        let e = Lists::new(stream, &[49, 50, 51], 8, 4)
            .enqueue(&k, &gpu, short)
            .expect_err("a ring of 5 rows");
        assert!(e.to_string().contains("need 6"), "{e}");
    }

    // ------------------------------------------- the attention over the list

    /// GLM-5.4's attention: heads, the roped and the latent part of a K/V row, a head's unroped
    /// key width and its value width, the selection and the window.
    const HEADS: usize = 64;
    const ROPE: usize = 64;
    const LATENT: usize = 512;
    const WIDTH: usize = ROPE + LATENT;
    const NOPE: usize = 192;
    const HEAD_V: usize = 256;
    const TOP_K: usize = 2_048;
    const WINDOW: usize = 128;
    /// Rows an attention launch takes: the heads projections' most columns.
    const COLS: usize = 8;
    /// The segment pass's distance from an f64 softmax, gate_p5's `FLASH_MMA_BAND`.
    const BAND: f64 = 1.7e-3;
    /// The context's rows, a ring for 40-row units after them.
    const RING: Ring = Ring {
        base: 5_120,
        len: 167,
    };

    /// The K/V row a walk (0 or 1) writes at position `q`: `[rope | latent]`, f16 bits.
    fn kv_row(walk: usize, q: usize) -> Vec<u16> {
        let mut rng = rng_of(walk, q);
        (0..WIDTH)
            .map(|_| f32_to_f16_bits(rng.uni(-1.5, 1.5)))
            .collect()
    }

    /// The layer's K/V tensor once both walks wrote every row up to position `last`: a context
    /// or ring row nothing wrote holds NaN.
    fn kv_at(last: usize) -> Vec<u16> {
        let (base, len) = (RING.base as usize, RING.len as usize);
        let mut kv = vec![0x7e00u16; (base + len) * WIDTH];
        for q in 0..=last {
            kv[q * WIDTH..][..WIDTH].copy_from_slice(&kv_row(0, q));
        }
        for q in (last + 1).saturating_sub(len)..=last {
            kv[(base + q % len) * WIDTH..][..WIDTH].copy_from_slice(&kv_row(1, q));
        }
        kv
    }

    /// `rows` Q8_0 rows of `k` values in `[-amp, amp)`: the card's planes and the values they
    /// hold.
    fn q8_rows(
        stream: &CudaStream,
        (rows, k): (usize, usize),
        amp: f32,
        rng: &mut Rng,
    ) -> (DeviceTensor<u32>, DeviceTensor<u16>, Vec<f64>) {
        let blocks: Vec<Q8Block> = (0..rows * k / 32)
            .map(|_| {
                let v: [f32; 32] = std::array::from_fn(|_| rng.uni(-amp, amp));
                Q8Block::quantize_ref(&v).expect("a finite block")
            })
            .collect();
        let held = blocks
            .iter()
            .flat_map(|b| {
                let d = f64::from(half_bits_to_f32(b.d));
                b.q.map(|q| d * f64::from(q))
            })
            .collect();
        let (qs, d) = q8_0_planes(&blocks);
        (
            DeviceTensor::upload(stream, &qs, rows, k / 4).expect("the codes"),
            DeviceTensor::upload(stream, &d, rows, k / 32).expect("the scales"),
            held,
        )
    }

    /// `Σ a·b` in f64, eight sums at a time.
    fn dot(a: &[f64], b: &[f64]) -> f64 {
        let mut acc = [0.0f64; 8];
        for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
            for j in 0..8 {
                acc[j] += x[j] * y[j];
            }
        }
        acc.iter().sum()
    }

    /// One row's attention written out: per head, one softmax in f64 over `keys` (each a K/V row
    /// of one bank or the other, a position of both twice), then the values up. `q` is the row's
    /// `[rope | absorbed latent]` a head. Returns the heads' latent outputs and values.
    fn dense(q: &[f64], keys: &[Vec<f64>], v_b: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (mut lat, mut val) = (Vec::new(), Vec::new());
        for h in 0..HEADS {
            let qh = &q[h * WIDTH..][..WIDTH];
            let s: Vec<f64> = keys.iter().map(|k| dot(qh, k) / 16.0).collect();
            let top = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (mut sum, mut out) = (0.0f64, vec![0.0f64; LATENT]);
            for (k, s) in keys.iter().zip(&s) {
                let w = (s - top).exp();
                sum += w;
                for (o, v) in out.iter_mut().zip(&k[ROPE..]) {
                    *o += w * v;
                }
            }
            for o in &mut out {
                *o /= sum;
            }
            let up = &v_b[h * HEAD_V * LATENT..][..HEAD_V * LATENT];
            val.extend(up.as_chunks::<LATENT>().0.iter().map(|r| dot(r, &out)));
            lat.extend(out);
        }
        (lat, val)
    }

    /// `max |got − want| / max |want|`, infinite for an output that is not finite.
    fn rel(got: impl IntoIterator<Item = f64>, want: &[f64]) -> f64 {
        let size = want.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let mut worst = 0.0f64;
        for (g, w) in got.into_iter().zip(want) {
            if !g.is_finite() {
                return f64::INFINITY;
            }
            worst = worst.max((g - w).abs());
        }
        worst / size
    }

    /// The second walk's attention on the card (the keys absorbed in q, the op's list, the
    /// segment pass, the merge, the values up by a Q8_0 `v_b`) is a dense f64 softmax over both
    /// banks, at GLM-5.4's geometry: at single positions around the window's and the top-k's
    /// edges, and for units of 40 rows whose ring wraps, one in the rows it appends and one in
    /// its windows across the top-k's edge. The reference reads each bank by position and knows
    /// no list, count or ring. What it reads as with each shared position counted once is
    /// also held far outside the band, so the band can see a dropped duplicate. Mutants: the shared
    /// positions dropped, a window one row short, the ring row of the position after.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_selected_flash_over_two_banks_is_one_dense_softmax() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let k = RingListKernels::load(gpu.context()).expect("the kernels");
        let mut rng = Rng(0x7a77_0a11_d00d_0005);
        // Key projection amplitudes that give logits a spread of about 2: neither flat nor one key.
        let (kq, kd, k_b) = q8_rows(stream, (HEADS * LATENT, NOPE), 0.35, &mut rng);
        let (vq, vd, v_b) = q8_rows(stream, (HEADS * HEAD_V, LATENT), 0.35, &mut rng);
        let (hw, hn) = (HEADS * WIDTH, HEADS * NOPE);
        let stride = TOP_K + WINDOW;
        let rows = COLS * HEADS;
        let mut part_v = DeviceBuffer::zeroed(stream, partials_v_len(rows, stride)).expect("sums");
        let mut part_ms = DeviceBuffer::zeroed(stream, partials_ms_len(rows, stride)).expect("ms");
        let mut bad = Vec::new();
        let singles = [0, 5, 126, 127, 128, 700, 2_047, 2_048, 5_000].map(|p| (p, 1));
        for (p0, m) in singles.into_iter().chain([(150, 40), (2_030, 40)]) {
            let last = p0 + m - 1;
            let kv =
                DeviceTensor::upload(stream, &kv_at(last), (RING.base + RING.len) as usize, WIDTH)
                    .expect("the K/V");
            // The queries: a roped part placed as the flash row takes it, an unroped part the
            // card absorbs the key projection into.
            let q_nope: Vec<f32> = (0..m * hn).map(|_| rng.uni(-1.0, 1.0)).collect();
            let q_rope: Vec<f32> = (0..m * hw)
                .map(|i| {
                    if i % WIDTH < ROPE {
                        rng.uni(-1.0, 1.0)
                    } else {
                        0.0
                    }
                })
                .collect();
            let q_in = DeviceBuffer::from_host(stream, &q_nope).expect("q");
            let mut q = DeviceBuffer::from_host(stream, &q_rope).expect("the flash rows");
            let mut att = DeviceBuffer::<f32>::zeroed(stream, m * HEADS * LATENT).expect("y");
            let mut val = DeviceBuffer::<f32>::zeroed(stream, m * HEADS * HEAD_V).expect("v");

            let at: Vec<u32> = (p0 as u32..).take(m).collect();
            let mut lists = Lists::new(stream, &at, TOP_K, WINDOW);
            gpu.clear_fault().expect("a clean word");
            lists.enqueue(&k, &gpu, RING).expect("the list op");
            for s0 in (0..m).step_by(COLS) {
                let n = COLS.min(m - s0);
                let words = |b, w| Window::<u32>::of(b, s0 * w * 4, n * w).expect("a span");
                let (list, live) = (words(&lists.out, stride), words(&lists.live, 1));
                let x = Window::<f32>::of(&q_in, s0 * hn * 4, n * hn).expect("q's rows");
                let mut y = WindowMut::<f32>::of_mut(&mut q, s0 * hw * 4, n * hw).expect("rows");
                gpu.q8f32()
                    .enqueue_q8_0_gemv_heads_mcol(
                        stream,
                        Q8_0GemvHeadsMcolArgs {
                            qs: &kq,
                            d: &kd,
                            x: &x,
                            rows_per_head: LATENT,
                            x_head_stride: NOPE,
                            y_head_stride: WIDTH,
                            y_off: ROPE,
                            m: n,
                            x_col_stride: hn,
                            y_col_stride: hw,
                            y: &mut y,
                        },
                    )
                    .expect("the absorption");
                let hl = HEADS * LATENT;
                let mut lat = WindowMut::<f32>::of_mut(&mut att, s0 * hl * 4, n * hl).expect("y");
                gpu.flash
                    .enqueue_flash_latent_mma_sel(
                        stream,
                        FlashSelArgs {
                            q: &y,
                            kv: &kv,
                            list: &list,
                            counts: &live,
                            stride,
                            kq_scale: 1.0 / 16.0,
                            geom: FlashGeom {
                                tokens: n,
                                heads: HEADS,
                                rope_dims: ROPE,
                                latent_dims: LATENT,
                            },
                            part_v: &mut part_v,
                            part_ms: &mut part_ms,
                            fault: gpu.unlabelled_sink(),
                        },
                    )
                    .expect("the segment pass");
                gpu.flash
                    .enqueue_flash_merge_sel(
                        stream,
                        FlashMergeSelArgs {
                            counts: &live,
                            stride,
                            tokens: n,
                            heads: HEADS,
                            latent_dims: LATENT,
                            part_v: &part_v,
                            part_ms: &part_ms,
                            y: &mut lat,
                        },
                    )
                    .expect("the merge");
                let hv = HEADS * HEAD_V;
                let mut up = WindowMut::<f32>::of_mut(&mut val, s0 * hv * 4, n * hv).expect("v");
                gpu.q8f32()
                    .enqueue_q8_0_gemv_heads_mcol(
                        stream,
                        Q8_0GemvHeadsMcolArgs {
                            qs: &vq,
                            d: &vd,
                            x: &lat,
                            rows_per_head: HEAD_V,
                            x_head_stride: LATENT,
                            y_head_stride: HEAD_V,
                            y_off: 0,
                            m: n,
                            x_col_stride: hl,
                            y_col_stride: hv,
                            y: &mut up,
                        },
                    )
                    .expect("the values");
            }
            stream.synchronize().expect("synchronized");
            assert_eq!(gpu.take_fault().expect("the word"), None, "position {p0}");
            let att = att.to_host_vec(stream).expect("the latent rows");
            let val = val.to_host_vec(stream).expect("the values");

            let (mut far_l, mut far_v, mut once) = (0.0f64, 0.0f64, f64::INFINITY);
            for t in 0..m {
                let p = p0 + t;
                let mut q = vec![0.0f64; hw];
                for h in 0..HEADS {
                    let x: Vec<f64> = q_nope[t * hn + h * NOPE..][..NOPE]
                        .iter()
                        .map(|&v| f64::from(v))
                        .collect();
                    let row = &mut q[h * WIDTH..][..WIDTH];
                    for (d, &v) in row[..ROPE].iter_mut().zip(&q_rope[t * hw + h * WIDTH..]) {
                        *d = f64::from(v);
                    }
                    for (l, d) in row[ROPE..].iter_mut().enumerate() {
                        *d = dot(&k_b[(h * LATENT + l) * NOPE..][..NOPE], &x);
                    }
                }
                let wide = |walk: usize, q: usize| -> Vec<f64> {
                    let bits = kv_row(walk, q);
                    bits.iter()
                        .map(|&b| f64::from(half_bits_to_f32(b)))
                        .collect()
                };
                let picked = picks(p, TOP_K);
                let own = (p + 1).saturating_sub(WINDOW)..=p;
                let mut keys: Vec<Vec<f64>> = picked.iter().map(|&r| wide(0, r as usize)).collect();
                keys.extend(own.clone().map(|r| wide(1, r)));
                let (lat, up) = dense(&q, &keys, &v_b);
                let got = |v: &[f32], w: usize| -> Vec<f64> {
                    v[t * w..][..w].iter().map(|&v| f64::from(v)).collect()
                };
                far_l = far_l.max(rel(got(&att, HEADS * LATENT), &lat));
                far_v = far_v.max(rel(got(&val, HEADS * HEAD_V), &up));
                // The softmax a deduplicated list would give: the second walk's row of a
                // position the first list holds is left out.
                keys.truncate(picked.len());
                let single = own.filter(|&r| picked.binary_search(&(r as u32)).is_err());
                keys.extend(single.map(|r| wide(1, r)));
                once = once.min(rel(dense(&q, &keys, &v_b).0, &lat));
            }
            let pass = far_l <= BAND && far_v <= BAND;
            println!(
                "two banks: {m} rows at {p0}, ring wraps {}: latent {far_l:.2e}, values \
                 {far_v:.2e} (band {BAND:.1e}); each position once {once:.2e} {}",
                last / RING.len as usize > p0.saturating_sub(WINDOW - 1) / RING.len as usize,
                if pass { "ok" } else { "FAIL" }
            );
            assert!(
                once > 10.0 * BAND,
                "position {p0}: the band cannot see a duplicate"
            );
            if !pass {
                bad.push(p0);
            }
        }
        assert!(bad.is_empty(), "past the band at positions {bad:?}");
    }
}
