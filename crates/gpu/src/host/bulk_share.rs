//! The host's share of a bulk prompt pass ([`super::bulk`]): of the experts a layer has on the
//! host, those no row reaches are left out, the coldest are summed there, and the lane copies the
//! rest.
//!
//! An expert a pass routes few rows to costs the link its whole matrices and the host a few
//! columns, so both sides together end sooner than the lane alone. The split reads the pass's own
//! counts ([`runtime::xsplit::stream_tail`]): each chunk's routing comes down behind the layer's
//! front on a stream of its own, so the engine stream goes on with the mixer and the experts the
//! card holds. The hottest experts go to the lane, a copy of a part at a time
//! ([`BulkShare::split`]); the union ([`HostTier::serve_batch`]) sums the others' slots, chunk by
//! chunk ([`BulkShare::serve`]), and the family's join adds the sums. A pass of more than one chunk
//! sends the experts its first chunk already shows to be hot before the other chunks' routing is
//! down: the lane starts as many chunks sooner.
//!
//! The split is a function of the ids and the slot map alone, never of a clock: the same prompt on
//! the same placement splits the same way.
//!
//! **Host rows.** Two shares take a pass's layers in turn ([`BulkShare::pair`]): the layer after
//! comes down chunk by chunk while the host still sums this one. Their activations and sums, nearly
//! all of what the host holds of a pass, are one set of buffers a chunk ([`Rows`]): the caller sends
//! a layer's chunk down only once the host has summed the same chunk of the layer before, so a
//! buffer has one layer's rows at a time. A chunk that comes down on one still in use is refused by
//! name.

use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use std::time::Instant;

use cuda_core::{CudaEvent, CudaStream, DeviceBuffer, PinnedHostBuffer};
use model::Tensor2View;
use runtime::xsplit::{Constants, Tail, rank_key, stream_tail};

use super::batch::dtoh;
use super::bulk::{BulkLane, Ring, Segment};
use super::slots::{HOST, Slot};
use super::{HostExperts, HostTier};
use crate::{Gpu, GpuError, PinnedStage, Window};

/// A pass's rows as the host serves them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShareShape {
    /// Values an activation row holds.
    pub hidden: usize,
    /// Slots a row routes to.
    pub used: usize,
    /// Experts a layer holds.
    pub experts: usize,
    /// Experts a copy holds at most.
    pub part: usize,
}

/// What the shares did since their last reading ([`BulkShare::take_stats`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct ShareStats {
    /// Layers split, and the chunks whose picks the splits read.
    pub layers: u64,
    pub read: u64,
    /// Host experts no row reached, those the host summed with their slots, those the lane copied.
    pub idle: u64,
    pub hosted: u64,
    pub host_slots: u64,
    pub copied: u64,
    /// Chunks past a layer's first whose slots the host summed.
    pub later: u64,
    /// The calling thread's time: waiting for the routing, the split with its launches, the union.
    pub wait_us: u64,
    pub split_us: u64,
    pub serve_us: u64,
}

/// The host's side of a pass (module doc).
pub struct BulkShare {
    shape: ShareShape,
    prices: Constants,
    /// Which of its pair the share is, 0 alone: the owner it writes on the rows it takes.
    half: usize,
    /// The rows of the share, both shares' of a pair ([`BulkShare::fit`]).
    rows: Arc<Rows>,
    /// A chunk's picks each, and what tells when its rows are down.
    ports: Vec<Port>,
    /// Chunks of the open layer whose routing is on its way or down.
    open: usize,
    /// Chunks of the layer split last, whose picks stay down until its share's next download.
    split: usize,
    counts: Vec<u32>,
    tail: Tail,
    /// The open layer's experts on the lane, ascending.
    sent: Vec<u32>,
    /// Maps of `experts` words the layer's launches read: each expert's side, then each copy's
    /// places; written from one pinned page a use, so no write waits for the card's reads of
    /// this layer's.
    maps: DeviceBuffer<u32>,
    sides_host: PinnedStage<u32>,
    maps_host: [PinnedStage<u32>; 2],
    stats: ShareStats,
}

impl BulkShare {
    /// One share of `shape` that takes every layer of a pass, split at `prices` (whose `expert_b`
    /// a layer's own bytes replace), with the host rows of `chunks` chunks of `rows` rows.
    /// Load-time only. Refused by name: a size of zero.
    pub fn new(
        gpu: &Gpu,
        shape: ShareShape,
        prices: Constants,
        (rows, chunks): (usize, usize),
    ) -> Result<BulkShare, GpuError> {
        let [mut share] = BulkShare::over(gpu, shape, prices)?;
        BulkShare::fit(std::slice::from_mut(&mut share), gpu, rows, chunks)?;
        Ok(share)
    }

    /// The two shares of `shape`, split at `prices` (whose `expert_b` a layer's own bytes
    /// replace), which take a pass's layers in turn: all they hold of the card, and no host rows
    /// before [`BulkShare::fit`]. Load-time only. Refused by name: a size of zero.
    pub fn pair(
        gpu: &Gpu,
        shape: ShareShape,
        prices: Constants,
    ) -> Result<[BulkShare; 2], GpuError> {
        BulkShare::over(gpu, shape, prices)
    }

    /// `N` shares over one set of host rows, none made yet.
    fn over<const N: usize>(
        gpu: &Gpu,
        shape: ShareShape,
        prices: Constants,
    ) -> Result<[BulkShare; N], GpuError> {
        let ShareShape {
            hidden,
            used,
            experts,
            part,
        } = shape;
        if [hidden, used, experts, part].contains(&0) {
            return Err(GpuError::shape(
                "BulkShare",
                format!("a share of no size: {shape:?}"),
            ));
        }
        let ctx = gpu.context();
        let rows = Arc::new(Rows {
            down: ctx.new_stream()?,
            rows: 0,
            chunks: Vec::new(),
        });
        let maps = (1 + 2 * experts.div_ceil(part)) * experts;
        let half = |half: usize| {
            Ok::<_, GpuError>(BulkShare {
                shape,
                prices,
                half,
                rows: Arc::clone(&rows),
                ports: Vec::new(),
                open: 0,
                split: 0,
                counts: vec![0; experts],
                tail: Tail::default(),
                sent: Vec::new(),
                maps: DeviceBuffer::zeroed(gpu.stream(), maps)?,
                sides_host: PinnedStage::new(ctx, experts)?,
                maps_host: [PinnedStage::new(ctx, maps)?, PinnedStage::new(ctx, maps)?],
                stats: ShareStats::default(),
            })
        };
        let shares = (0..N).map(half).collect::<Result<Vec<_>, _>>()?;
        shares
            .try_into()
            .map_err(|_| GpuError::state("BulkShare", "a share for each half"))
    }

    /// The host rows of passes of up to `chunks` chunks of `rows` rows for `shares`, one alone or a
    /// whole pair, pinned memory alone: nothing where they hold as many. The ones they held go
    /// first, so it is between passes only, and an error leaves the shares without any. Refused by
    /// name: a size of zero, no share.
    pub fn fit(
        shares: &mut [BulkShare],
        gpu: &Gpu,
        rows: usize,
        chunks: usize,
    ) -> Result<(), GpuError> {
        if rows == 0 || chunks == 0 {
            return Err(GpuError::shape(
                "BulkShare::fit",
                format!("{chunks} chunks of {rows} rows"),
            ));
        }
        let first =
            (shares.first()).ok_or_else(|| GpuError::state("BulkShare::fit", "a share to fit"))?;
        let held = (first.rows.rows, first.rows.chunks.len());
        if held.0 >= rows && held.1 >= chunks {
            return Ok(());
        }
        let (rows, chunks) = (rows.max(held.0), chunks.max(held.1));
        let shape = first.shape;
        let down = Arc::clone(&first.rows.down);
        let none = Arc::new(Rows {
            down: Arc::clone(&down),
            rows: 0,
            chunks: Vec::new(),
        });
        for s in shares.iter_mut() {
            (s.open, s.split) = (0, 0);
            s.ports.clear();
            s.rows = Arc::clone(&none);
        }
        let made = Arc::new(Rows::new(gpu, down, &shape, (rows, chunks))?);
        for s in shares.iter_mut() {
            s.ports = (0..chunks)
                .map(|_| Port::new(gpu, &made.down, &shape, rows))
                .collect::<Result<_, _>>()?;
            s.rows = Arc::clone(&made);
        }
        Ok(())
    }

    /// Host bytes of a pair's rows for `chunks` chunks of `rows` rows of `shape`.
    #[must_use]
    pub fn host_bytes_of(shape: &ShareShape, rows: usize, chunks: usize) -> usize {
        4 * chunks * rows * (2 * shape.hidden + 2 * 2 * shape.used)
    }

    /// Host bytes the pair's rows hold.
    #[must_use]
    pub fn host_bytes(pair: &[BulkShare; 2]) -> usize {
        let rows = &pair[0].rows;
        BulkShare::host_bytes_of(&pair[0].shape, rows.rows, rows.chunks.len())
    }

    /// Card bytes the share holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.maps.num_bytes()
    }

    /// The counters since the last call.
    pub fn take_stats(&mut self) -> ShareStats {
        std::mem::take(&mut self.stats)
    }

    /// Forget a layer a failed call left open. Its rows still on their way are written over behind
    /// it, on the one stream both shares' rows come down on.
    pub fn abandon(&mut self) {
        self.open = 0;
        self.rows.free(self.half);
    }

    /// Bring the next chunk's first `m` routed rows of the open layer down behind the work `stream`
    /// holds so far: the activations, the picks and their weights. Asynchronous; the caller leaves
    /// the three alone until [`BulkShare::serve`] has returned for the chunk. Refused by name: more
    /// chunks than the share holds, no row or more than a chunk's, a chunk whose rows of the other
    /// share's layer the host has not summed.
    pub fn download(
        &mut self,
        stream: &CudaStream,
        out: (&DeviceBuffer<f32>, &DeviceBuffer<u32>, &DeviceBuffer<f32>),
        m: usize,
    ) -> Result<(), GpuError> {
        let (at, chunks) = (self.open, self.ports.len());
        let port = self.ports.get_mut(at).ok_or_else(|| {
            GpuError::shape(
                "BulkShare::download",
                format!("chunk {at} of a layer; the share holds {chunks}"),
            )
        })?;
        let mut rows = self.rows.chunk(at, "BulkShare::download")?;
        if let Some(half) = rows.owner {
            return Err(GpuError::protocol(
                "BulkShare::download",
                format!("chunk {at}'s host rows are share {half}'s, which has not summed them"),
            ));
        }
        rows.owner = Some(self.half);
        port.download(stream, &self.shape, (&mut rows.x, self.rows.rows), out, m)?;
        self.open += 1;
        Ok(())
    }

    /// Split `layer`'s host experts over the chunks that are down (module doc): each copy goes into
    /// the ring and `launch(segment, places, experts)` enqueues, behind it on `stream`, the family's
    /// products over every chunk; `places` holds a place an expert id, or the host mark. Whether
    /// the host has slots to sum, chunk by chunk ([`BulkShare::serve`]). Waits for the routing.
    ///
    /// Every launch over the copies of the layers before precedes the first chunk's download on the
    /// engine stream (the caller's order), so behind that wait the lane knows which of them failed:
    /// its error, before a pick those bytes chose is read.
    pub fn split<H: HostExperts>(
        &mut self,
        stream: &CudaStream,
        (hy, layer): (&HostTier<H>, usize),
        (lane, ring): (&mut BulkLane, &mut Ring),
        mut launch: impl FnMut(&Segment, &Window<'_, u32>, usize) -> Result<(), GpuError>,
    ) -> Result<bool, GpuError> {
        const WHAT: &str = "BulkShare::split";
        let t0 = Instant::now();
        let ShareShape { used, experts, .. } = self.shape;
        let prices = Constants {
            expert_b: lane.part_bytes(layer).iter().sum::<usize>() as u64,
            ..self.prices
        };
        let on_host = |id: u32| hy.slots().slot(layer, id) == Some(Slot::Host);
        self.counts.fill(0);
        self.sent.clear();
        self.split = self.open;
        let ports = &self.ports[..self.open];
        let first = ports
            .first()
            .ok_or_else(|| GpuError::state(WHAT, "a chunk down (BulkShare::download)"))?;
        let mut copies = 1;
        lane.behind(|| first.wait())?;
        self.stats.read += ports.len() as u64;
        first.count(used, &mut self.counts)?;
        if ports.len() > 1 {
            // Hot enough that the pass's other rows cannot make it the host's: at the first chunk's
            // rate its columns cost the host twice its copy.
            let rows: usize = ports.iter().map(|p| p.m).sum();
            let scale = rows as f64 / first.m as f64;
            let copy_us = prices.expert_b as f64 / prices.lane_b_per_us;
            let hot = |id: u32| {
                f64::from(self.counts[id as usize]) * scale * prices.host_us_per_col
                    >= 2.0 * copy_us
            };
            let mut ids: Vec<u32> = (0..experts as u32)
                .filter(|&id| hot(id) && on_host(id))
                .collect();
            ids.sort_unstable_by_key(|&id| rank_key(self.counts[id as usize], id));
            copies = Copies {
                maps: (&mut self.maps, &mut self.maps_host[0]),
                shape: self.shape,
                at: copies,
            }
            .send(stream, layer, &ids, (lane, ring), &mut launch)?;
            self.sent = ids;
            self.sent.sort_unstable();
            for p in &ports[1..] {
                p.count(used, &mut self.counts)?;
            }
        }
        let t1 = Instant::now();
        let hosts: Vec<u32> = (0..experts as u32)
            .filter(|&id| on_host(id) && self.sent.binary_search(&id).is_err())
            .collect();
        let admitted = self.sent.len() as u64;
        stream_tail(&self.counts, &hosts, admitted, &prices, &mut self.tail)
            .map_err(|e| GpuError::shape(WHAT, format!("layer {layer}: {e}")))?;
        let idle = hosts
            .iter()
            .filter(|&&id| self.counts[id as usize] == 0)
            .count();
        let hosted = hosts.len() - idle - self.tail.stream.len();
        self.sent.extend_from_slice(&self.tail.stream);
        self.sent.sort_unstable();
        for (id, side) in self.sides_host.host_mut()?.iter_mut().enumerate() {
            let id = id as u32;
            let summed = on_host(id) && self.sent.binary_search(&id).is_err();
            *side = if summed { HOST } else { 0 };
        }
        self.sides_host
            .upload_range(stream, 0, &mut self.maps, 0, experts)?;
        Copies {
            maps: (&mut self.maps, &mut self.maps_host[1]),
            shape: self.shape,
            at: copies,
        }
        .send(stream, layer, &self.tail.stream, (lane, ring), &mut launch)?;
        self.stats.layers += 1;
        self.stats.idle += idle as u64;
        self.stats.hosted += hosted as u64;
        self.stats.host_slots += self.tail.host_columns;
        self.stats.copied += self.sent.len() as u64;
        self.stats.wait_us += (t1 - t0).as_micros() as u64;
        self.stats.split_us += t1.elapsed().as_micros() as u64;
        if hosted == 0 {
            self.open = 0;
            self.rows.free(self.half);
        }
        Ok(hosted > 0)
    }

    /// The rows of the layer split last that routed each expert, a count an id, over every chunk.
    #[must_use]
    pub fn counts(&self) -> &[u32] {
        &self.counts
    }

    /// Append the picks of the layer split last to `tail`, which holds the same layer's of the
    /// passes before, and keep its last `rows` rows': what a residency pick for the text after a
    /// call counts by. Before the share's next download.
    pub fn keep_last(&self, rows: usize, tail: &mut Vec<u32>) {
        let used = self.shape.used;
        let chunks = self.ports[..self.split].iter();
        keep_last(
            chunks.map(|p| &p.ids.as_slice()[..p.m * used]),
            rows * used,
            tail,
        );
    }

    /// Each expert's side of the split layer, a word an id: the host mark where the host sums it.
    pub fn sides(&self) -> Result<Window<'_, u32>, GpuError> {
        Window::of(&self.maps, 0, self.shape.experts)
    }

    /// Sum chunk `c`'s slots of the experts the split left on the host, and send the sums to `hsum`
    /// on `stream`, a row of the activation's width a row. The calling thread computes; the upload
    /// is asynchronous. The layer is over with its last chunk.
    pub fn serve<H: HostExperts>(
        &mut self,
        stream: &CudaStream,
        (hy, layer): (&mut HostTier<H>, usize),
        c: usize,
        hsum: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        if c >= self.open {
            return Err(GpuError::state(
                "BulkShare::serve",
                "a chunk down (BulkShare::download)",
            ));
        }
        let t0 = Instant::now();
        let mut rows = self.rows.chunk(c, "BulkShare::serve")?;
        if rows.owner != Some(self.half) {
            return Err(GpuError::state(
                "BulkShare::serve",
                "the chunk's own rows on the host",
            ));
        }
        self.ports[c].serve(
            stream,
            &self.shape,
            (hy, layer),
            &self.sent,
            &mut rows,
            hsum,
        )?;
        rows.owner = None;
        drop(rows);
        self.stats.serve_us += t0.elapsed().as_micros() as u64;
        self.stats.later += u64::from(c > 0);
        if c + 1 == self.open {
            self.open = 0;
        }
        Ok(())
    }
}

/// Where a layer's next copies put their places: map `at` of the share's on.
struct Copies<'a> {
    maps: (&'a mut DeviceBuffer<u32>, &'a mut PinnedStage<u32>),
    shape: ShareShape,
    at: usize,
}

impl Copies<'_> {
    /// `ids` through the lane, a part at a time, each followed by its launches; the next free map.
    fn send(
        self,
        stream: &CudaStream,
        layer: usize,
        ids: &[u32],
        (lane, ring): (&mut BulkLane, &mut Ring),
        launch: &mut impl FnMut(&Segment, &Window<'_, u32>, usize) -> Result<(), GpuError>,
    ) -> Result<usize, GpuError> {
        let Copies { maps, shape, at } = self;
        if ids.is_empty() {
            return Ok(at);
        }
        let (dev, host) = maps;
        let experts = shape.experts;
        let copies: Vec<Vec<u32>> = ids.chunks(shape.part).map(copy_of).collect();
        let (from, len) = (at * experts, copies.len() * experts);
        let words = &mut host.host_mut()?[from..from + len];
        words.fill(HOST);
        for (ids, map) in copies.iter().zip(words.chunks_exact_mut(experts)) {
            for (place, &id) in ids.iter().enumerate() {
                map[id as usize] = place as u32;
            }
        }
        host.upload_range(stream, from, dev, from, len)?;
        for (i, ids) in copies.iter().enumerate() {
            ring.push(lane, layer, ids)?;
            let seg = ring.front()?;
            lane.wait(seg, stream)?;
            let places = Window::<u32>::of(dev, (from + i * experts) * 4, experts)?;
            launch(seg, &places, ids.len())?;
            ring.pop(lane, stream)?;
        }
        Ok(at + copies.len())
    }
}

/// The ids a copy takes for `ids`: a lone expert is named twice, since a route table of one expert
/// is the dense one.
#[must_use]
pub fn copy_of(ids: &[u32]) -> Vec<u32> {
    match ids {
        [one] => vec![*one; 2],
        _ => ids.to_vec(),
    }
}

/// The activations and sums of the chunks of one share, or of a pair, on the host (module doc).
struct Rows {
    /// The host copies' stream, every share's: a later chunk's copies follow an earlier one's.
    down: Arc<CudaStream>,
    /// Rows a chunk holds.
    rows: usize,
    chunks: Vec<Mutex<ChunkRows>>,
}

/// One chunk's activations as they came down, and its sums on their way up.
struct ChunkRows {
    x: PinnedHostBuffer<f32>,
    sums: PinnedStage<f32>,
    /// The share whose layer's rows these are, from their download until the host has summed them.
    owner: Option<usize>,
}

impl Rows {
    fn new(
        gpu: &Gpu,
        down: Arc<CudaStream>,
        shape: &ShareShape,
        (rows, chunks): (usize, usize),
    ) -> Result<Rows, GpuError> {
        let ctx = gpu.context();
        let chunks = (0..chunks)
            .map(|_| {
                Ok(Mutex::new(ChunkRows {
                    x: PinnedHostBuffer::zeroed(ctx, rows * shape.hidden)?,
                    sums: PinnedStage::new(ctx, rows * shape.hidden)?,
                    owner: None,
                }))
            })
            .collect::<Result<_, GpuError>>()?;
        Ok(Rows { down, rows, chunks })
    }

    /// Chunk `c`'s buffers, for `what`: refused by name past the ones made, or while the other
    /// share's thread is at them.
    fn chunk(&self, c: usize, what: &'static str) -> Result<MutexGuard<'_, ChunkRows>, GpuError> {
        let held = self.chunks.len();
        let chunk = self.chunks.get(c).ok_or_else(|| {
            GpuError::shape(
                what,
                format!("chunk {c} of a layer; the shares hold {held}"),
            )
        })?;
        match chunk.try_lock() {
            Ok(g) => Ok(g),
            Err(TryLockError::Poisoned(e)) => Ok(e.into_inner()),
            Err(TryLockError::WouldBlock) => Err(GpuError::protocol(
                what,
                format!("chunk {c}'s host rows are being summed"),
            )),
        }
    }

    /// Share `half` lets go of every chunk's rows.
    fn free(&self, half: usize) {
        for c in &self.chunks {
            let mut c = c.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if c.owner == Some(half) {
                c.owner = None;
            }
        }
    }
}

impl Drop for Rows {
    fn drop(&mut self) {
        // The pinned buffers are the copies' until they have landed.
        if let Err(e) = self.down.synchronize() {
            eprintln!("BulkShare: the chunks' copies did not finish before the drop: {e}");
        }
    }
}

/// One chunk's picks and weights on the host as they came down, and its rows' arrival.
struct Port {
    down: Arc<CudaStream>,
    /// Recorded on the engine stream after the launches that write the rows.
    ready: CudaEvent,
    /// Recorded on `down` after the last copy.
    landed: CudaEvent,
    weights: PinnedHostBuffer<f32>,
    ids: PinnedHostBuffer<u32>,
    /// Rows of the last download.
    m: usize,
}

impl Port {
    fn new(
        gpu: &Gpu,
        down: &Arc<CudaStream>,
        shape: &ShareShape,
        rows: usize,
    ) -> Result<Port, GpuError> {
        let used = shape.used;
        let ctx = gpu.context();
        Ok(Port {
            down: down.clone(),
            ready: ctx.new_event_with_flags(None)?,
            landed: ctx.new_event_with_flags(None)?,
            weights: PinnedHostBuffer::zeroed(ctx, rows * used)?,
            ids: PinnedHostBuffer::zeroed(ctx, rows * used)?,
            m: 0,
        })
    }

    fn download(
        &mut self,
        stream: &CudaStream,
        shape: &ShareShape,
        (host, rows): (&mut PinnedHostBuffer<f32>, usize),
        (x, ids, weights): (&DeviceBuffer<f32>, &DeviceBuffer<u32>, &DeviceBuffer<f32>),
        m: usize,
    ) -> Result<(), GpuError> {
        let ShareShape { hidden, used, .. } = *shape;
        if m == 0 || m > rows {
            return Err(GpuError::shape(
                "BulkShare::download",
                format!("{m} rows of a chunk of {rows}"),
            ));
        }
        self.ready.record(stream)?;
        self.down.wait(&self.ready)?;
        // SAFETY: the host reads the three buffers after a wait for `landed` alone, which every
        // earlier copy into them precedes on the one stream (`host` is this share's until it has
        // read it, `ChunkRows::owner`), and the drops drain the stream before they are freed.
        unsafe {
            dtoh(&self.down, &mut self.ids, ids, 0..m * used)?;
            dtoh(&self.down, &mut self.weights, weights, 0..m * used)?;
            dtoh(&self.down, host, x, 0..m * hidden)?;
        }
        self.landed.record(&self.down)?;
        self.m = m;
        Ok(())
    }

    /// Wait for the rows.
    fn wait(&self) -> Result<(), GpuError> {
        super::await_done("BulkShare::split", || self.landed.query())
    }

    /// Wait for the rows, then add their picks an expert to `counts`. Refused by name: a pick past
    /// the layer's experts.
    fn count(&self, used: usize, counts: &mut [u32]) -> Result<(), GpuError> {
        const WHAT: &str = "BulkShare::split";
        self.wait()?;
        let experts = counts.len();
        for &id in &self.ids.as_slice()[..self.m * used] {
            let n = counts.get_mut(id as usize).ok_or_else(|| {
                GpuError::shape(
                    WHAT,
                    format!("a pick of expert {id}; the layer holds {experts}"),
                )
            })?;
            *n += 1;
        }
        Ok(())
    }

    fn serve<H: HostExperts>(
        &mut self,
        stream: &CudaStream,
        shape: &ShareShape,
        (hy, layer): (&mut HostTier<H>, usize),
        exclude: &[u32],
        rows: &mut ChunkRows,
        hsum: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (m, hidden, used) = (self.m, shape.hidden, shape.used);
        super::await_done("BulkShare::serve", || self.landed.query())?;
        let out = &mut rows.sums.host_mut()?[..m * hidden];
        hy.serve_batch(
            layer,
            Tensor2View::new(&rows.x.as_slice()[..m * hidden], hidden, m)?,
            &self.ids.as_slice()[..m * used],
            &self.weights.as_slice()[..m * used],
            exclude,
            out,
        )?;
        rows.sums.upload_into(stream, hsum, m * hidden)
    }
}

impl Drop for Port {
    fn drop(&mut self) {
        // The pinned buffers are the copies' until they have landed.
        if let Err(e) = self.down.synchronize() {
            eprintln!("BulkShare: a chunk's copies did not finish before the drop: {e}");
        }
    }
}

/// Append `chunks`' ids, which lie one after another, to `tail` and keep its last `slots`.
fn keep_last<'a>(chunks: impl Iterator<Item = &'a [u32]>, slots: usize, tail: &mut Vec<u32>) {
    for ids in chunks {
        let ids = &ids[ids.len() - ids.len().min(slots)..];
        let over = (tail.len() + ids.len()).saturating_sub(slots);
        tail.drain(..over);
        tail.extend_from_slice(ids);
    }
}

#[cfg(test)]
mod tests {
    use super::keep_last;

    #[test]
    fn the_last_slots_span_chunks_and_passes() {
        let mut tail = Vec::new();
        keep_last([&[0, 1, 2, 3][..], &[4, 5]].into_iter(), 4, &mut tail);
        assert_eq!(tail, [2, 3, 4, 5]);
        // A short pass after a long one keeps the long one's end.
        keep_last([&[6][..]].into_iter(), 4, &mut tail);
        assert_eq!(tail, [3, 4, 5, 6]);
        keep_last([&[7, 8, 9, 10, 11][..]].into_iter(), 4, &mut tail);
        assert_eq!(tail, [8, 9, 10, 11]);
        keep_last([&[][..]].into_iter(), 4, &mut tail);
        assert_eq!(tail, [8, 9, 10, 11]);
    }
}
