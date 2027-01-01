//! The expert stream's gate (`bloomery_gpu::host::xstream`): a synthetic
//! source, no model file, the stream's own contract against its ring.
//!
//! The model: two layers of 16 experts, top-2, the stage stacks holding
//! experts 0..8 at places 0..8 and the host the rest; each expert has three
//! parts of 2048, 2048 and 1024 bytes, words from a hash of its (layer, id,
//! part). The rule's costs are the gate's (a host column far dearer than the
//! copy and the card's column), so the rule's set is every routed host
//! expert but the coldest, which the balance leaves to the union (streaming
//! it would empty the union), and the half cuts the set before it: the
//! stream is the rule's set cut at the ring's half, in rank order (count
//! descending, id ascending). Each
//! unit is 64 columns, 128 picks: the card experts 8 each, the host experts
//! 16, 14, 10, 8, 6, 4, 4, 2 (a second unit's set reversed).
//!
//! Clauses:
//! - probe: the stream starts with a ring of the half it was asked for (the
//!   card has room) and a pinned staging of the slots asked for, the lane's
//!   rate measured and positive. The probe streams layer 1's host experts
//!   into the first half, which the first stream (layer 0's) then takes.
//! - set: a unit's streamed experts are the rule's set
//!   ([`runtime::xsplit::stream_tail`], nothing admitted ahead) cut
//!   at the half in rank order, the exclusion set the same ids ascending, and
//!   the layer's record says so (tail, streamed, the union's columns).
//! - rows: the half's ring row holds slot `i` for the `i`-th streamed expert
//!   and HOST for every other; its union row the stage map's places with
//!   `n_card + i` for the `i`-th; a landing batch's row the ring row's places
//!   of its own experts alone.
//! - tables: with the engine stream held by a host flag ahead of a reading of
//!   the half's rows, the half's next stream (two later) writes and copies
//!   its own, and its rows are read behind it: each reading holds its own
//!   stream's tables (mutants: the rows' copy on the copy stream, which lands
//!   under the held reading; no copy, after which the second reading holds
//!   the first's).
//! - landed: with every fill thread held [`LANE_HOLD`] a job, the stream's
//!   copies record one event a batch, a third of them ([`land_batch_size`]):
//!   a snapshot of the whole half behind the first batch's event alone reads
//!   that batch's slots the source's bytes and every later batch's the bytes
//!   the probe left there (mutants: a single event for the whole layer, the
//!   one-wait shape this gate replaces, or an event recorded before its
//!   batch's own copies), and one behind every batch's event reads each slot
//!   its expert's source bytes, part by part (mutant: a batch's wait
//!   dropped; a part copied 16 bytes off its place).
//! - reuse: with the engine stream held by a host flag over a copy of a
//!   half's slots and the read after it, the half's next stream (two later)
//!   is issued and the host waits [`HOST_WAIT`] before it lets the engine go: the
//!   held copy reads the first stream's bytes, not the next one's (its
//!   mutant: the copies do not wait for the half's read event).
//! - held half: with layer 0's stream open and the engine stream held by a
//!   host flag ahead of a copy of its half, layer 1 streams, is read, and
//!   streams again, into the half layer 0's stream still holds: refused by
//!   name, and the held copy reads layer 0's bytes; once layer 0 is read,
//!   layer 1 streams into that half (its mutant: the refusal dropped, whose
//!   copies wait on the half's last read event, an earlier stream's, and
//!   land under the held copy).
//! - serve set: a layer's exclusion set stands after its stream's read (the
//!   batch order serves a unit's layer after its card route) for that
//!   unit's serve alone — another unit of the layer (one the walk takes no
//!   stream for) reads none — until the layer's next unit, which, streaming
//!   nothing, empties it, or the call's end, which empties every layer's
//!   (mutants: the read clears the set; the set read whatever the unit; a
//!   unit that streams nothing leaves the last one's; the end keeps them).
//! - end: a call's end with a stream no read has closed is refused by name,
//!   and one whose streams were all read returns the call's experts and
//!   bytes.
//! - shared: two units of one layer share its stream: the second unit joins
//!   after the layer's stream is made, its serve leaves out the same
//!   experts, the first unit's read leaves the stream open for the second's
//!   (its ring view stays) and the second's closes it, and a call's end with
//!   a layer read by one of its two units is refused by name; a join is
//!   refused outside a call, into another layer, twice, and after a read
//!   (mutants: a join that adds no unit, a read that closes at the first, an
//!   end that forgets the second unit's read).
//! - fronts: the batch walk's declared order ([`GROUP_WALK_ORDER`]) driven over
//!   one layer of two units, with every fill thread held [`LANE_HOLD`] a job:
//!   the first unit's shadow picks the layer's stream and waits for its
//!   first batch's landing on the engine stream, and the second unit's front
//!   is marked on that stream before the landing's mark, by at least half
//!   the hold — the landing waits behind the second unit's front, never the
//!   front behind the landing (mutant: the order `Ahead`, whose second
//!   front follows the first unit's shadow).
//! - backlog deadline: a lane whose one fill thread is held in its source
//!   past the deadline, fed more jobs than its staging slots, is a named
//!   error within the deadline and a half (its mutant: the wait without its
//!   deadline, which returns only when the source does).
//! - room: a ring the card's free bytes past `keep_free` cannot hold is
//!   refused by its own name (`XSTREAM_ROOM`), which a caller resolving an
//!   unset lever tells from every other refusal.
//! - cap: a ring capped at no card bytes (`XCfg::room_cap`) is refused by the same name however many bytes the card has
//!   free, so a plan's ring reserve bounds the ring (its mutant: the cap not applied, which starts the ring).
//! - drop: a stream of more experts than staging slots into a half whose
//!   read the engine stream holds, dropped with fill threads waiting for a
//!   slot those copies drain, and the read let go [`DROP_HOLD`] into the
//!   drop: the drop drains the copy stream once the read goes, within the
//!   deadline (mutant: the drop's `u32::MAX` store, which the cyclic wait
//!   does not pass, published or not; or no release, which leaves the jobs
//!   the stopped threads never published: the drop runs out its deadline,
//!   or, where the driver's frees past the leak wait on the copy stream,
//!   never returns, and the clause ends the process red past
//!   [`DROP_BOUND`]).

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_xstream", gate::run())
}

#[cfg(feature = "gpu")]
mod gate {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::{Duration, Instant};

    use bloomery_gpu::host::batch::BatchKey;
    use bloomery_gpu::host::costs::{ExpertShape, UnionCosts};
    use bloomery_gpu::host::slots::HOST;
    use bloomery_gpu::host::swap::{Piece, SwapSource, Transform};
    use bloomery_gpu::host::xstream::{
        Costs, GROUP_WALK_ORDER, LAND_BATCHES, PARTS, RingLayer, XCfg, XSTREAM_ROOM, XStream,
        land_batch_size,
    };
    use bloomery_gpu::{Gpu, GpuError, HostFlags};
    use bloomery_gpu_gates::{GateError, checks_failed, verdict};
    use cuda_core::{CudaContext, CudaStream, DeviceBuffer, sys};
    use runtime::sched::{Item, Overlap, PortKind, order_in};
    use runtime::xsplit::{Constants, Tail, stream_tail};
    use threads::helper::{Placement, spawn_helper};

    const L: usize = 2;
    const E: usize = 16;
    const TOP_K: usize = 2;
    const N_CARD: usize = 8;
    const COLS: usize = 64;
    const PART_BYTES: [usize; PARTS] = [2048, 2048, 1024];
    /// The ring's half the gate asks for: fewer slots than the host experts
    /// a unit routes, so the half cuts the set.
    const HALF: usize = 6;
    const DEADLINE: Duration = Duration::from_secs(1);
    /// How long `landed` holds each fill thread's job: longer than the
    /// engine stream's enqueue of the layer's snapshot, so a copy that did not
    /// wait for the landed event reads the ring before its bytes.
    const LANE_HOLD: Duration = Duration::from_millis(30);
    /// How long `reuse` keeps the engine stream held after the half's next
    /// stream is issued: past the copies' time, so copies that did not wait
    /// for the half's read event land under the held snapshot.
    const HOST_WAIT: Duration = Duration::from_millis(100);
    /// How long `drop` holds the half's read into the drop: past the fill
    /// threads' stop and join, under a third of the deadline.
    const DROP_HOLD: Duration = Duration::from_millis(200);
    /// How long after the held read goes `drop` waits for the drop to
    /// return before it ends the process red: past the drop's own deadline.
    const DROP_BOUND: Duration = Duration::from_secs(5);

    /// The gate's costs: a host column far dearer than a copy of the
    /// synthetic expert and its card columns, so the balance does not cut a
    /// unit's set before the half at any rate above a megabyte a second (six
    /// streams leave a union of 60,000 against at most 30,818 on the card's
    /// side [µs]), and its set is the seven hottest at any rate above 1.81
    /// bytes a microsecond: the coldest (2 columns, 20,000 on the union) would
    /// empty the union.
    const COSTS: Costs = Costs {
        host_us_per_col: 10_000.0,
        host_us_fixed: 1.0,
        card_us_fixed: 13.0,
        card_us_per_col: 0.16,
    };

    /// The synthetic source: each part's bytes from a hash of (layer, id,
    /// part); `hold` makes its first call sleep [`HOLD`].
    struct Synth {
        bytes: Vec<Vec<u8>>,
        hold: AtomicBool,
    }

    const HOLD: Duration = Duration::from_secs(3);

    impl Synth {
        fn new() -> Synth {
            let mut bytes = Vec::with_capacity(L * E * PARTS);
            for l in 0..L {
                for id in 0..E {
                    for (p, &n) in PART_BYTES.iter().enumerate() {
                        let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ ((l * E + id) * PARTS + p) as u64;
                        bytes.push(
                            (0..n)
                                .map(|_| {
                                    h ^= h << 13;
                                    h ^= h >> 7;
                                    h ^= h << 17;
                                    (h >> 24) as u8
                                })
                                .collect(),
                        );
                    }
                }
            }
            Synth {
                bytes,
                hold: AtomicBool::new(false),
            }
        }

        fn part(&self, l: usize, id: u32, p: usize) -> &[u8] {
            &self.bytes[(l * E + id as usize) * PARTS + p]
        }
    }

    impl SwapSource for Synth {
        fn union_tag(&self) -> Result<String, GpuError> {
            Ok(format!("synthetic-xstream parts={:?}", self.part_bytes(0)))
        }

        fn part_bytes(&self, layer: usize) -> &[usize] {
            if layer < L { &PART_BYTES } else { &[] }
        }

        fn source(&self, layer: usize, id: u32, part: usize) -> Result<Piece<'_>, GpuError> {
            if self.hold.swap(false, Ordering::AcqRel) {
                std::thread::sleep(HOLD);
            }
            Ok(Piece {
                bytes: self.part(layer, id, part),
                transform: Transform::Identity,
                with: &[],
            })
        }

        fn dest(
            &self,
            layer: usize,
            _part: usize,
            _slot: u32,
        ) -> Result<sys::CUdeviceptr, GpuError> {
            Err(GpuError::Shape {
                what: "Synth::dest",
                detail: format!("layer {layer}: the stream copies into its own ring"),
            })
        }

        fn prepare_victim(&self, _layer: usize, _id: u32) -> Result<(), GpuError> {
            Ok(())
        }

        fn host_resident(&self, _layer: usize, _id: u32) -> Result<bool, GpuError> {
            Ok(true)
        }

        fn release_host(&self, _layer: usize, _id: u32) -> Result<u64, GpuError> {
            Ok(0)
        }
    }

    /// The stream over `src` at [`cfg`]'s shape, its rule pinned at [`COSTS`]
    /// ([`XStream::set_costs`]); [`XStream::new`]'s refusals as given.
    fn open(
        (ctx, stream): (&Arc<CudaContext>, &CudaStream),
        src: &Arc<Synth>,
        cfg: XCfg,
    ) -> Result<XStream, GpuError> {
        let mut x = XStream::new(ctx, stream, Arc::clone(src) as Arc<dyn SwapSource>, L, cfg)?;
        x.set_costs(COSTS)?;
        Ok(x)
    }

    fn cfg(fill: usize, staging: usize) -> XCfg {
        XCfg {
            shape: ExpertShape {
                hidden: 1,
                ff: 1,
                top_k: TOP_K,
                units: 1,
            },
            union: Some(UnionCosts {
                call_us: 0.0,
                listing_us: COSTS.host_us_fixed,
                per_col_us: COSTS.host_us_per_col,
                split_us: 0.0,
            }),
            experts: E,
            max_half: HALF,
            keep_free: 0,
            room_cap: None,
            min_half: 2,
            fill_threads: fill,
            staging_slots: staging,
            deadline: DEADLINE,
            // Layer 1's experts: the probe leaves the first half holding bytes
            // no layer-0 stream copies, so a slot read before its copy lands
            // reads them.
            probe: (N_CARD as u32..E as u32).map(|id| (1, id)).collect(),
        }
    }

    /// A unit's counts: the card experts 8 each, the host experts `host` in
    /// id order; 128 picks of 64 columns.
    fn counts(host: [u32; E - N_CARD]) -> Vec<u32> {
        let mut c = vec![8u32; N_CARD];
        c.extend_from_slice(&host);
        c
    }

    const UNIT_A: [u32; E - N_CARD] = [16, 14, 10, 8, 6, 4, 4, 2];

    /// A unit that routes no host expert: the card experts 16 each.
    fn unrouted() -> Vec<u32> {
        let mut c = vec![16u32; N_CARD];
        c.extend_from_slice(&[0; E - N_CARD]);
        c
    }
    const UNIT_B: [u32; E - N_CARD] = [2, 4, 4, 6, 8, 10, 14, 16];

    fn stage() -> Vec<u32> {
        (0..E as u32)
            .map(|id| if (id as usize) < N_CARD { id } else { HOST })
            .collect()
    }

    fn host() -> Vec<u32> {
        (N_CARD as u32..E as u32).collect()
    }

    /// The rule's set cut at the half, in rank order.
    fn want_set(x: &XStream, l: usize, c: &[u32]) -> Result<Vec<u32>, GateError> {
        let k: Constants = x.constants(l).ok_or("the stream's constants of a layer")?;
        let mut s = Tail::default();
        stream_tail(c, &host(), 0, &k, &mut s).map_err(|e| format!("the rule: {e}"))?;
        s.stream.truncate(x.half_slots());
        Ok(s.stream)
    }

    /// The gate's one unit of layer `l`: the walk's key of a 64-column unit.
    fn key(l: usize) -> BatchKey {
        BatchKey {
            layer: l,
            set: 0,
            at: 0,
            u: COLS,
        }
    }

    /// Unit `set` of layer `l` in a block of two 64-row units: its rows are
    /// the walk's key of the unit at that offset.
    fn unit_key(l: usize, set: usize) -> BatchKey {
        BatchKey {
            layer: l,
            set,
            at: set * COLS,
            u: (set + 1) * COLS,
        }
    }

    /// Stream layer `l` of a unit of `c` on `x`.
    fn unit(
        x: &mut XStream,
        stream: &CudaStream,
        l: usize,
        c: &[u32],
    ) -> Result<bloomery_gpu::host::xstream::XLayer, GateError> {
        Ok(x.layer(stream, key(l), COLS, c, (&host(), 0), (&stage(), N_CARD))?)
    }

    /// A copy on `stream` of slots `0..n` of `r`'s half, part by part, into
    /// `dst` (`n` experts' parts back to back, `PART_BYTES` each), enqueued
    /// in the stream's order.
    fn snapshot(
        stream: &CudaStream,
        r: &RingLayer,
        n: usize,
        dst: &DeviceBuffer<u8>,
    ) -> Result<(), GateError> {
        let mut at = 0u64;
        for i in 0..n {
            for (p, &b) in PART_BYTES.iter().enumerate() {
                // SAFETY: slot i of the half's part p holds `b` bytes at
                // `parts[p] + i·b` (the stream packs a layer's experts at
                // their part bytes); `dst` holds `n · Σ PART_BYTES` bytes and
                // `at` stays inside it; both outlive the copy (the caller
                // drains `stream` before either goes).
                let rc = unsafe {
                    sys::cuMemcpyDtoDAsync_v2(
                        dst.cu_deviceptr() + at,
                        r.parts[p] + (i * b) as u64,
                        b,
                        stream.cu_stream(),
                    )
                };
                if rc != sys::cudaError_enum_CUDA_SUCCESS {
                    return Err(format!("cuMemcpyDtoDAsync rc {rc}").into());
                }
                at += b as u64;
            }
        }
        Ok(())
    }

    /// Whether `got` holds, expert after expert of `ids`, the source's parts
    /// of layer `l`.
    fn bytes_match(src: &Synth, l: usize, ids: &[u32], got: &[u8]) -> bool {
        let mut at = 0;
        for &id in ids {
            for (p, &b) in PART_BYTES.iter().enumerate() {
                if got.get(at..at + b) != Some(src.part(l, id, p)) {
                    return false;
                }
                at += b;
            }
        }
        true
    }

    /// The rows a card route of `r` reads, on `stream`, into `out`: the ring
    /// row, the union row, then each landing batch's.
    fn tables(
        stream: &CudaStream,
        r: &RingLayer,
        out: &DeviceBuffer<u32>,
    ) -> Result<(), GateError> {
        let rows: Vec<_> = [r.ring_map, r.union_map]
            .into_iter()
            .chain(r.batches.iter().map(|b| b.map))
            .collect();
        if out.len() < rows.len() * E {
            return Err(format!("{} rows of {E} words into {}", rows.len(), out.len()).into());
        }
        for (i, &row) in rows.iter().enumerate() {
            let to = out.cu_deviceptr() + (4 * i * E) as u64;
            // SAFETY: `row` is `E` words of the stream's card rows, alive while
            // it lives; `out` holds `E` words at `to`, and its reader drains
            // the stream.
            let rc = unsafe { sys::cuMemcpyDtoDAsync_v2(to, row, 4 * E, stream.cu_stream()) };
            if rc != sys::cudaError_enum_CUDA_SUCCESS {
                return Err(format!("cuMemcpyDtoDAsync rc {rc}").into());
            }
        }
        Ok(())
    }

    /// What [`tables`] reads of a stream of `want`, in rank order.
    fn want_tables(want: &[u32]) -> Vec<u32> {
        let per = land_batch_size(want.len());
        let mut rows = vec![HOST; (2 + want.len().div_ceil(per)) * E];
        rows[E..2 * E].copy_from_slice(&stage());
        for (i, &id) in want.iter().enumerate() {
            let id = id as usize;
            rows[id] = i as u32;
            rows[E + id] = (N_CARD + i) as u32;
            rows[(2 + i / per) * E + id] = i as u32;
        }
        rows
    }

    pub fn run() -> Result<(), GateError> {
        let gpu = Gpu::new()?;
        let (ctx, stream) = (gpu.context(), gpu.stream());
        let src = Arc::new(Synth::new());
        let mut ok = true;

        let capped = XStream::new(
            ctx,
            stream,
            Arc::clone(&src) as Arc<dyn SwapSource>,
            L,
            cfg(2, HALF + 1),
        )?;
        let cap_ok = capped.staging_slots() == HALF;
        println!(
            "staging cap: asked {}, half {HALF}, staging {} {}",
            HALF + 1,
            capped.staging_slots(),
            verdict(cap_ok)
        );
        ok &= cap_ok;
        drop(capped);

        // probe
        let mut x = open((ctx, stream), &src, cfg(2, 4))?;
        let probe_ok = x.half_slots() == HALF
            && x.staging_slots() == 4
            && x.probed_b_per_us() > 0.0
            && x.lane_b_per_us() > 0.0;
        println!(
            "probe: half {} (asked {HALF}), staging {} (asked 4), lane probed {:.3} GB/s, priced \
             {:.3} GB/s {}",
            x.half_slots(),
            x.staging_slots(),
            x.probed_b_per_us() / 1000.0,
            x.lane_b_per_us() / 1000.0,
            verdict(probe_ok)
        );
        ok &= probe_ok;

        // set, rows, landed (a batch a third of the stream)
        x.begin_call();
        x.delay_lane(LANE_HOLD);
        let ca = counts(UNIT_A);
        let want_a = want_set(&x, 0, &ca)?;
        let rec = unit(&mut x, stream, 0, &ca)?;
        let r = x
            .ring_layer(0)
            .ok_or("a ring view of a layer that streamed")?;
        let snap = DeviceBuffer::<u8>::zeroed(stream, HALF * PART_BYTES.iter().sum::<usize>())?;
        // The first batch's event alone: every later batch's copies are
        // still behind held fill-thread jobs, so their slots read the bytes
        // the probe left in the half — one event a batch is real.
        let per = land_batch_size(r.n);
        let one: usize = PART_BYTES.iter().sum();
        if let Some(e) = r.batches.first().and_then(|b| b.event.as_deref()) {
            stream.wait(e)?;
        }
        snapshot(stream, &r, r.n, &snap)?;
        let first = snap.to_host_vec(stream)?;
        let boundary_ok = r.batches.len() > 1
            && bytes_match(&src, 0, &want_a[..per], &first)
            && !bytes_match(&src, 0, &want_a[per..], &first[per * one..]);
        // Every batch's event: each slot reads its own expert's bytes.
        x.wait_layer(stream, 0)?;
        snapshot(stream, &r, r.n, &snap)?;
        let got = snap.to_host_vec(stream)?;
        x.delay_lane(Duration::ZERO);
        let landed_ok = boundary_ok && bytes_match(&src, 0, &want_a, &got);
        let mut sorted = want_a.clone();
        sorted.sort_unstable();
        let host_columns: u64 = host()
            .iter()
            .filter(|id| !want_a.contains(id))
            .map(|&id| u64::from(ca[id as usize]))
            .sum();
        // PIN(2026-11-19): the record's tail was every routed host expert,
        // E - N_CARD, when the rule's set was each expert past its own
        // crossover; the set is now the balance's, which leaves the coldest
        // to the union ([`COSTS`]), so the tail is one fewer.
        let set_ok = want_a.len() == HALF
            && r.n == HALF
            && x.excluded(key(0)) == sorted.as_slice()
            && rec.tail == E - N_CARD - 1
            && rec.streamed == HALF
            && rec.host_columns == host_columns;
        println!(
            "set: streamed {:?} (the rule's set cut at the half: {want_a:?}), excluded {:?}, \
             record tail {} streamed {} host_columns {} (want {host_columns}) {}",
            &want_a[..r.n.min(want_a.len())],
            x.excluded(key(0)),
            rec.tail,
            rec.streamed,
            rec.host_columns,
            verdict(set_ok)
        );
        ok &= set_ok;
        // A reading of each of two streams' rows, made before the engine
        // stream is held.
        let read = [
            DeviceBuffer::<u32>::zeroed(stream, (2 + LAND_BATCHES) * E)?,
            DeviceBuffer::<u32>::zeroed(stream, (2 + LAND_BATCHES) * E)?,
        ];
        tables(stream, &r, &read[0])?;
        let rows = read[0].to_host_vec(stream)?;
        let rows_ok = rows == want_tables(&want_a);
        println!(
            "rows: ring row {:?}, union row {:?}, {} landing batches' {:?} {}",
            &rows[..E],
            &rows[E..2 * E],
            r.batches.len(),
            &rows[2 * E..],
            verdict(rows_ok)
        );
        ok &= rows_ok;
        println!(
            "landed: with every fill thread held {LANE_HOLD:?} a job, the first batch's event \
             ({} of {} slots) alone lands its own slots and leaves the later batches' uncopied \
             {}, and every batch's event lands each slot its expert's bytes {}",
            per,
            r.n,
            verdict(boundary_ok),
            verdict(bytes_match(&src, 0, &want_a, &got))
        );
        ok &= landed_ok;
        x.read(0, stream)?;
        let after_read = x.excluded(key(0)) == sorted.as_slice();
        // Another unit of the layer (a narrower one the walk takes no stream
        // for) reads no set.
        let other = BatchKey {
            u: COLS - 1,
            ..key(0)
        };
        let other_unit = x.excluded(other).is_empty();

        // reuse: half 0 held over a copy of its slots and its read.
        let flags = HostFlags::new(ctx, 1)?;
        flags.clear(0)?;
        let ca2 = counts(UNIT_A);
        let first = unit(&mut x, stream, 1, &ca2)?;
        // Layer 1 took half 1; layer 0's next stream takes half 0.
        x.read(1, stream)?;
        let cb = counts(UNIT_B);
        let rec0 = unit(&mut x, stream, 0, &cb)?;
        let r0 = x
            .ring_layer(0)
            .ok_or("a ring view of a layer that streamed")?;
        let want_b = want_set(&x, 0, &cb)?;
        // The rows' copy has run before the host writes the half's again.
        stream.synchronize()?;
        flags.enqueue_wait(stream, 0)?;
        snapshot(stream, &r0, r0.n, &snap)?;
        tables(stream, &r0, &read[0])?;
        x.read(0, stream)?;
        // Layer 1's next stream takes half 1, layer 0's after it half 0
        // again: its copies must wait for the held read.
        let _ = unit(&mut x, stream, 1, &cb)?;
        x.read(1, stream)?;
        let ca3 = counts(UNIT_A);
        let _ = unit(&mut x, stream, 0, &ca3)?;
        let r3 = x
            .ring_layer(0)
            .ok_or("a ring view of a layer that streamed")?;
        tables(stream, &r3, &read[1])?;
        std::thread::sleep(HOST_WAIT);
        flags.raise(0)?;
        let held = snap.to_host_vec(stream)?;
        let own = [
            read[0].to_host_vec(stream)? == want_tables(&want_b),
            read[1].to_host_vec(stream)? == want_tables(&want_a),
        ];
        x.read(0, stream)?;
        let reuse_ok = first.streamed > 0
            && rec0.streamed > 0
            && want_b != want_a
            && bytes_match(&src, 0, &want_b, &held);
        println!(
            "reuse: the held copy of half 0 reads its stream's bytes ({want_b:?}), not the next \
             stream's ({want_a:?}) {}",
            verdict(reuse_ok)
        );
        ok &= reuse_ok;
        let same_half = r3.ring_map == r0.ring_map;
        let tables_ok = same_half && want_b != want_a && own == [true; 2];
        println!(
            "tables: in the one half {same_half}, the held reading of its rows holds its own \
             stream's {} and the one behind the next stream that stream's {} {}",
            own[0],
            own[1],
            verdict(tables_ok)
        );
        ok &= tables_ok;

        // end
        let cd = counts(UNIT_B);
        let _ = unit(&mut x, stream, 1, &cd)?;
        let refused = match x.end_call() {
            Err(e) => {
                let s = e.to_string();
                s.contains("layer 1") && s.contains("no read")
            }
            Ok(_) => false,
        };
        x.begin_call();
        let streamed =
            unit(&mut x, stream, 0, &ca)?.streamed + unit(&mut x, stream, 1, &cb)?.streamed;
        x.read(0, stream)?;
        x.read(1, stream)?;
        let none = unit(&mut x, stream, 0, &unrouted())?;
        x.read(0, stream)?;
        let emptied =
            none.streamed == 0 && x.excluded(key(0)).is_empty() && !x.excluded(key(1)).is_empty();
        let report = x.end_call()?;
        let closed = (0..L).all(|l| x.excluded(key(l)).is_empty());
        let serve_ok = after_read && other_unit && emptied && closed;
        println!(
            "serve set: after the read {after_read}; another unit of the layer reads none \
             {other_unit}; a unit that streams nothing empties its layer's set and leaves the \
             other's {emptied}; the call's end empties every set {closed} {}",
            verdict(serve_ok)
        );
        ok &= serve_ok;
        let bytes: u64 = PART_BYTES.iter().map(|&b| b as u64).sum::<u64>() * streamed as u64;
        let end_ok =
            refused && report.streamed == streamed && report.bytes == bytes && report.layers == 2;
        println!(
            "end: an unread stream refused by name {refused}; a read call's end streamed {} of \
             {streamed}, {} B of {bytes}, {} layers {}",
            report.streamed,
            report.bytes,
            report.layers,
            verdict(end_ok)
        );
        ok &= end_ok;

        // shared: units 0 and 1 of layer 0 in one block of two 64-row units.
        let (a, b) = (key(0), unit_key(0, 1));
        let refused_outside = x.share(0, b).is_err();
        x.begin_call();
        let first = x.layer(
            stream,
            a,
            COLS,
            &counts(UNIT_A),
            (&host(), 0),
            (&stage(), N_CARD),
        )?;
        let alone = x.excluded(b).is_empty();
        let refused_layer = x.share(1, b).is_err();
        x.share(0, b)?;
        let twice = x.share(0, b).is_err();
        let same_set = !x.excluded(b).is_empty() && x.excluded(b) == x.excluded(a);
        x.read(0, stream)?;
        let open_after_first = x.ring_layer(0).is_some();
        let refused_after_read = x.share(0, unit_key(0, 2)).is_err();
        let short = match x.end_call() {
            Err(e) => {
                let s = e.to_string();
                s.contains("layer 0") && s.contains("read by 1 of its 2 units")
            }
            Ok(_) => false,
        };
        x.begin_call();
        unit(&mut x, stream, 0, &counts(UNIT_A))?;
        x.share(0, b)?;
        x.read(0, stream)?;
        x.read(0, stream)?;
        let closed_at_last = x.ring_layer(0).is_none();
        let standing = !x.excluded(b).is_empty() && x.excluded(a) == x.excluded(b);
        let report = x.end_call()?;
        let shared_ok = first.streamed > 0
            && refused_outside
            && refused_layer
            && twice
            && refused_after_read
            && alone
            && same_set
            && open_after_first
            && short
            && closed_at_last
            && standing
            && report.layers == 1;
        println!(
            "shared: before the join unit 1 reads no set {alone}; the join is refused outside a \
             call {refused_outside}, into another layer {refused_layer}, twice {twice} and \
             after a read {refused_after_read}; after it both units leave out the same set \
             {same_set}; the first read leaves the stream open {open_after_first}; the call's \
             end with one of two reads is refused by name {short}; the second read closes it \
             {closed_at_last} and the set stands for the serves {standing} {}",
            verdict(shared_ok)
        );
        ok &= shared_ok;

        // held half: layer 1's second stream takes the half layer 0's open
        // stream holds.
        flags.clear(0)?;
        x.begin_call();
        let ca4 = counts(UNIT_A);
        let want_0 = want_set(&x, 0, &ca4)?;
        let open_0 = unit(&mut x, stream, 0, &ca4)?.streamed;
        let r0 = x
            .ring_layer(0)
            .ok_or("a ring view of a layer that streamed")?;
        flags.enqueue_wait(stream, 0)?;
        x.wait_layer(stream, 0)?;
        snapshot(stream, &r0, r0.n, &snap)?;
        let cb2 = counts(UNIT_B);
        let _ = unit(&mut x, stream, 1, &cb2)?;
        x.read(1, stream)?;
        let refused_held = match unit(&mut x, stream, 1, &cb2) {
            Err(e) => {
                let s = e.to_string();
                s.contains("layer 0's stream still holds") && s.contains("read by 0 of its 1")
            }
            // A stream the refusal let through is read, so the clause goes on
            // to the held copy.
            Ok(_) => {
                x.read(1, stream)?;
                false
            }
        };
        std::thread::sleep(HOST_WAIT);
        flags.raise(0)?;
        let held_0 = snap.to_host_vec(stream)?;
        x.read(0, stream)?;
        let after_read = unit(&mut x, stream, 1, &cb2)?.streamed;
        x.read(1, stream)?;
        x.end_call()?;
        let held_ok = open_0 == want_0.len()
            && refused_held
            && bytes_match(&src, 0, &want_0, &held_0)
            && after_read > 0;
        println!(
            "held half: a stream into the half layer 0's open stream holds refused by name \
             {refused_held}; the held copy reads layer 0's bytes {}; after layer 0's read layer 1 \
             streams {after_read} into it {}",
            bytes_match(&src, 0, &want_0, &held_0),
            verdict(held_ok)
        );
        ok &= held_ok;

        // fronts: layer 0 of two units in the walk's declared order, the
        // lane held past the first unit's shadow.
        let new_event = || ctx.new_event_with_flags(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT));
        let (origin, front_b, landed_a) = (new_event()?, new_event()?, new_event()?);
        x.begin_call();
        x.delay_lane(LANE_HOLD);
        origin.record(stream)?;
        let mut streamed = 0;
        let mut batches = 0;
        let walk = Overlap {
            units: 2,
            cols: COLS,
            port: PortKind::Batch,
        };
        for item in order_in(walk, 1, GROUP_WALK_ORDER) {
            match item {
                Item::Front(at) if at.unit == 1 => front_b.record(stream)?,
                Item::Shadow(at) if at.unit == 0 => {
                    streamed = unit(&mut x, stream, 0, &counts(UNIT_A))?.streamed;
                    x.share(0, unit_key(0, 1))?;
                    let r = x
                        .ring_layer(0)
                        .ok_or("a ring view of a layer that streamed")?;
                    batches = r.batches.len();
                    let e = r
                        .batches
                        .first()
                        .and_then(|b| b.event.as_deref())
                        .ok_or("a landing event on the layer's first batch")?;
                    stream.wait(e)?;
                    landed_a.record(stream)?;
                    x.wait_layer(stream, 0)?;
                }
                Item::Back(_) => x.read(0, stream)?,
                _ => {}
            }
        }
        x.delay_lane(Duration::ZERO);
        stream.synchronize()?;
        let (t_front, t_landed) = (origin.elapsed_ms(&front_b)?, origin.elapsed_ms(&landed_a)?);
        x.end_call()?;
        let lead_ms = LANE_HOLD.as_secs_f32() * 500.0;
        let fronts_ok = streamed > 0 && batches > 1 && t_landed - t_front >= lead_ms;
        println!(
            "fronts: the walk's declared order {GROUP_WALK_ORDER:?} over one layer of two units, every \
             fill thread held {LANE_HOLD:?} a job: {streamed} slots streamed in {batches} \
             batches, the second unit's front marked {:.1} ms before the first unit's first \
             batch lands (want at least {:.1}) {}",
            t_landed - t_front,
            lead_ms,
            verdict(fronts_ok)
        );
        ok &= fronts_ok;
        drop(x);

        // backlog deadline
        let mut slow = open((ctx, stream), &src, cfg(1, 2))?;
        slow.begin_call();
        src.hold.store(true, Ordering::Release);
        let t0 = Instant::now();
        let r = unit(&mut slow, stream, 0, &ca);
        let waited = t0.elapsed();
        let deadline_ok = match &r {
            Err(e) => e.to_string().contains("staging backlog") && waited < DEADLINE + DEADLINE / 2,
            Ok(_) => false,
        };
        println!(
            "backlog deadline: a held source past the {DEADLINE:?} deadline: {} after {waited:?} {}",
            match &r {
                Err(e) => format!("refused: {e}"),
                Ok(_) => "streamed".to_string(),
            },
            verdict(deadline_ok)
        );
        ok &= deadline_ok;
        drop(slow);

        // room
        let mut tight = cfg(2, 4);
        tight.keep_free = u64::MAX;
        let room_ok = matches!(
            open((ctx, stream), &src, tight),
            Err(GpuError::Shape {
                what: XSTREAM_ROOM,
                ..
            })
        );
        println!(
            "room: a ring past the card's free bytes refused by {XSTREAM_ROOM:?} {}",
            verdict(room_ok)
        );
        ok &= room_ok;

        // cap: the card's free bytes are no bound here (`keep_free` 0), the cap alone is.
        let mut capped = cfg(2, 4);
        capped.room_cap = Some(0);
        let cap_ok = matches!(
            open((ctx, stream), &src, capped),
            Err(GpuError::Shape {
                what: XSTREAM_ROOM,
                ..
            })
        );
        println!(
            "cap: a ring capped at no bytes refused by {XSTREAM_ROOM:?} {}",
            verdict(cap_ok)
        );
        ok &= cap_ok;

        // drop: layer 0's next stream takes the half whose read the engine
        // stream holds; past the staging slots, its fill threads wait for
        // the held copies to drain their slots when the drop stops them.
        let mut held = open((ctx, stream), &src, cfg(2, 4))?;
        let slots = held.staging_slots();
        if slots != 4 {
            return Err(format!("drop: the stream has {slots} staging slots, want 4").into());
        }
        let lever = Arc::new(HostFlags::new(ctx, 1)?);
        lever.clear(0)?;
        held.begin_call();
        let _ = unit(&mut held, stream, 0, &ca)?;
        lever.enqueue_wait(stream, 0)?;
        held.read(0, stream)?;
        let _ = unit(&mut held, stream, 1, &ca)?;
        held.read(1, stream)?;
        let streamed = unit(&mut held, stream, 0, &ca)?.streamed;
        let (go, dropping) = mpsc::channel::<()>();
        let (raised_tx, raised) = mpsc::channel();
        let (done, returned) = mpsc::channel::<()>();
        let raiser = Arc::clone(&lever);
        let (raise, _) = spawn_helper("xstream-drop-raise", Placement::Float, move || {
            let _ = dropping.recv();
            std::thread::sleep(DROP_HOLD);
            let _ = raised_tx.send(raiser.raise(0));
            // A drop blocked inside the driver has nothing that returns it.
            if let Err(mpsc::RecvTimeoutError::Timeout) = returned.recv_timeout(DROP_BOUND) {
                println!(
                    "drop: the drop did not return in {DROP_BOUND:?} after the held read went {}",
                    verdict(false)
                );
                std::process::abort();
            }
        })?;
        let _ = go.send(());
        let t0 = Instant::now();
        drop(held);
        let dropped = t0.elapsed();
        let _ = done.send(());
        let _ = raise.join();
        raised
            .recv()
            .map_err(|_| "the thread raising the held read ended before it raised")??;
        let drop_ok = streamed > slots && dropped >= DROP_HOLD && dropped < DEADLINE;
        println!(
            "drop: {streamed} experts over {slots} staging slots behind a read held {DROP_HOLD:?} \
             into the drop: dropped in {dropped:?} (want under the {DEADLINE:?} deadline) {}",
            verdict(drop_ok)
        );
        ok &= drop_ok;
        stream.synchronize()?;

        if ok {
            println!(
                "gate_xstream: PASS — the stream is the rule's set cut at the half in rank order, \
                 its rows and exclusion set say so, the engine stream reads a batch's slots only \
                 once that batch's copies have landed (a batch a third of them), a half's next \
                 stream waits for the half's read and a stream into a half an open stream \
                 holds is refused by name, an unread stream refuses the call's end, \
                 units of a layer share its stream and close it at the last read, the \
                 walk's order marks a unit's front before its sibling's landing, a \
                 stuck lane is a named error within its deadline, a ring with no room is \
                 refused by its own name, and a drop with copies waiting on unpublished staging \
                 drains once their half's read goes."
            );
            Ok(())
        } else {
            Err(checks_failed())
        }
    }
}
