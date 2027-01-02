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
//! **Pieces.** A chunk is what one union sums, and an expert's weights are read once a union however
//! many of its rows use them. A family whose own chunks are narrower sends a chunk down in pieces
//! ([`BulkShare::more`]), each behind the front that wrote it; the first piece is what shows the hot
//! experts early.
//!
//! **Host rows.** Two shares take a pass's layers in turn ([`BulkShare::pair`]): the layer after
//! comes down chunk by chunk while the host still sums this one. Their activations and sums, nearly
//! all of what the host holds of a pass, are one set of buffers a chunk ([`Rows`]): the caller sends
//! a layer's chunk down only once the host has summed the same chunk of the layer before, so a
//! buffer has one layer's rows at a time. A chunk that comes down on one still in use is refused by
//! name.
//!
//! **Rows out of a borrowed room.** A family may cut the rows it sends down out of the card's expert
//! slots ([`super::bulk::BulkHost::open`]). A call that succeeds has waited for every one of them
//! ([`BulkShare::split`]); one that fails leaves some on their way, and the slots' way back waits for
//! those, since a share has host rows only once its lane knows the stream they come down on
//! ([`BulkShare::fit`]).

use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use std::time::Instant;

use cuda_core::{CudaEvent, CudaStream, DeviceBuffer, PinnedHostBuffer};
use model::Tensor2View;
use runtime::xsplit::{Constants, Tail, rank_key, stream_tail};

use super::batch::dtoh_at;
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
    /// Layers split, and the pieces of chunks whose picks the splits read.
    pub layers: u64,
    pub read: u64,
    /// Host experts no row reached, those the host summed with their slots, those the lane copied.
    pub idle: u64,
    pub hosted: u64,
    pub host_slots: u64,
    pub copied: u64,
    /// Those of the copied that the balance sent, behind the ones a layer's first piece showed hot.
    pub balanced: u64,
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
    /// a layer's own bytes replace), with the host rows of `chunks` chunks of `rows` rows, its copies
    /// through `lane`. Load-time only. Refused by name: a size of zero.
    pub fn new(
        gpu: &Gpu,
        lane: &mut BulkLane,
        shape: ShareShape,
        prices: Constants,
        (rows, chunks): (usize, usize),
    ) -> Result<BulkShare, GpuError> {
        let [mut share] = BulkShare::over(gpu, shape, prices)?;
        BulkShare::fit(std::slice::from_mut(&mut share), (gpu, lane), rows, chunks)?;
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
    /// first, so it is between passes only, and an error leaves the shares without any. `lane`, which
    /// their layers' copies go through, learns the stream the rows come down on
    /// ([`BulkLane::beside`]). Refused by name: a size of zero, no share.
    pub fn fit(
        shares: &mut [BulkShare],
        (gpu, lane): (&Gpu, &mut BulkLane),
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
        lane.beside(&first.rows.down)?;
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

    /// Host bytes of a pair's rows for `chunks` chunks of `rows` rows of `shape`: each row's activation
    /// and sum once, its picks and weights a share.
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

    /// Forget a layer a failed call left open. Nothing here waits for its rows still on their way: on
    /// the host the next ones are written over them in order, on the one stream both shares' rows come
    /// down on, and a room they come out of goes back behind them ([`BulkLane::beside`]).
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
        let host = (&mut rows.x, self.rows.rows);
        port.download(stream, &self.shape, host, out, (m, true))?;
        self.open += 1;
        Ok(())
    }

    /// [`BulkShare::download`] of the rows behind the ones the open layer's last chunk has: its next
    /// piece (module doc). Refused by name: no chunk open, more rows than a chunk's.
    pub fn more(
        &mut self,
        stream: &CudaStream,
        out: (&DeviceBuffer<f32>, &DeviceBuffer<u32>, &DeviceBuffer<f32>),
        m: usize,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "BulkShare::more";
        let at = (self.open.checked_sub(1))
            .ok_or_else(|| GpuError::state(WHAT, "a chunk down (BulkShare::download)"))?;
        let mut rows = self.rows.chunk(at, WHAT)?;
        let host = (&mut rows.x, self.rows.rows);
        self.ports[at].download(stream, &self.shape, host, out, (m, false))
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
        launch: impl FnMut(&Segment, &Window<'_, u32>, usize) -> Result<(), GpuError>,
    ) -> Result<bool, GpuError> {
        let BulkShare {
            shape,
            prices,
            ports,
            open,
            split,
            counts,
            tail,
            sent,
            maps,
            sides_host,
            maps_host,
            stats,
            ..
        } = self;
        *split = *open;
        let on_host = |id: u32| hy.slots().slot(layer, id) == Some(Slot::Host);
        let mut parts = Parts {
            maps: (maps, maps_host),
            shape: *shape,
            next: (1, 0),
            stream,
            layer,
            to: (lane, ring),
            launch,
        };
        let hosted = Layer {
            prices: *prices,
            ports: &ports[..*open],
            counts,
            tail,
            sent,
            stats,
            before_us: 0.0,
        }
        .divide(
            (shape, layer),
            on_host,
            &mut parts,
            no_early,
            |parts, sent| {
                for (id, side) in sides_host.host_mut()?.iter_mut().enumerate() {
                    let id = id as u32;
                    let summed = on_host(id) && sent.binary_search(&id).is_err();
                    *side = if summed { HOST } else { 0 };
                }
                sides_host.upload_range(stream, 0, parts.maps.0, 0, shape.experts)
            },
        )?;
        self.sided(hosted)
    }

    /// [`BulkShare::split`] whose copies go where `to` puts them: no launch and no map of the
    /// share's. `before_us` is what the lane had of the layer's front after its first piece, at the
    /// family's price: copies that ran under it cost the layer nothing. `early` sees the hot experts
    /// once they are sent, before the wait for the other pieces: products over them run beside the
    /// balance's copies.
    pub(super) fn split_to<H: HostExperts, C: Copier>(
        &mut self,
        (hy, layer): (&HostTier<H>, usize),
        to: &mut C,
        before_us: f64,
        early: impl FnOnce(&mut C, &[u32]) -> Result<(), GpuError>,
    ) -> Result<bool, GpuError> {
        self.split = self.open;
        let on_host = |id: u32| hy.slots().slot(layer, id) == Some(Slot::Host);
        let hosted = Layer {
            prices: self.prices,
            ports: &self.ports[..self.open],
            counts: &mut self.counts,
            tail: &mut self.tail,
            sent: &mut self.sent,
            stats: &mut self.stats,
            before_us,
        }
        .divide((&self.shape, layer), on_host, to, early, |_, _| Ok(()))?;
        self.sided(hosted)
    }

    /// Whether the host has the `hosted` experts of the layer split last to sum; its rows are free
    /// where it has none.
    fn sided(&mut self, hosted: usize) -> Result<bool, GpuError> {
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
        host: (&mut HostTier<H>, usize),
        c: usize,
        hsum: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.sum(host, c)?;
        let t0 = Instant::now();
        self.raise(stream, c, 0..self.ports[c].m, hsum)?;
        self.stats.serve_us += t0.elapsed().as_micros() as u64;
        Ok(())
    }

    /// [`BulkShare::serve`] up to the sums, which wait on the host for [`BulkShare::raise`].
    pub fn sum<H: HostExperts>(
        &mut self,
        (hy, layer): (&mut HostTier<H>, usize),
        c: usize,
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
        self.ports[c].sum(&self.shape, (hy, layer), &self.sent, &mut rows)?;
        rows.owner = None;
        drop(rows);
        self.stats.serve_us += t0.elapsed().as_micros() as u64;
        self.stats.later += u64::from(c > 0);
        if c + 1 == self.open {
            self.open = 0;
        }
        Ok(())
    }

    /// Send the sums of chunk `c`'s rows `of` to the front of `hsum` on `stream`, asynchronously:
    /// the ones [`BulkShare::sum`] left there last. Refused by name: rows past the chunk's.
    pub fn raise(
        &mut self,
        stream: &CudaStream,
        c: usize,
        of: std::ops::Range<usize>,
        hsum: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "BulkShare::raise";
        let m = self.ports.get(c).map_or(0, |p| p.m);
        if of.end > m {
            return Err(GpuError::shape(
                WHAT,
                format!("the sums of rows {of:?} of chunk {c}, which has {m}"),
            ));
        }
        let n = self.shape.hidden;
        let mut rows = self.rows.chunk(c, WHAT)?;
        rows.sums
            .upload_range(stream, of.start * n, hsum, 0, of.len() * n)
    }
}

/// What a test of a failed call's rows looks at.
#[cfg(test)]
impl BulkShare {
    /// The stream the rows come down on.
    pub(super) fn down(&self) -> &Arc<CudaStream> {
        &self.rows.down
    }

    /// The activations that came down for chunk `c`, once the stream has run dry.
    pub(super) fn came_down(&self, c: usize) -> Result<Vec<f32>, GpuError> {
        self.rows.down.synchronize()?;
        let rows = self.rows.chunk(c, "BulkShare::came_down")?;
        Ok(rows.x.as_slice().to_vec())
    }
}

/// Where the copies of a split go.
pub(super) trait Copier {
    fn lane(&self) -> &BulkLane;
    /// Experts of the layer whose copies are queued whatever the split comes to.
    fn queued(&self) -> usize {
        0
    }
    /// Queue the copies of `ids`, hottest first, behind the ones before.
    fn send(&mut self, ids: &[u32]) -> Result<(), GpuError>;
}

/// A layer between its first piece's arrival and its two sides.
struct Layer<'a> {
    prices: Constants,
    ports: &'a [Port],
    counts: &'a mut [u32],
    tail: &'a mut Tail,
    sent: &'a mut Vec<u32>,
    stats: &'a mut ShareStats,
    before_us: f64,
}

/// The `early` of a split whose launches follow its copies a part at a time.
fn no_early<C: Copier>(_: &mut C, _: &[u32]) -> Result<(), GpuError> {
    Ok(())
}

impl Layer<'_> {
    /// The layer's experts `on_host` names, each to one side: the hot ones and the balance's to
    /// `to`, the rest the host's, how many of them with rows. `early` sees the hot ones, sent, before
    /// the other pieces are waited for; `sided` every expert sent, before the balance's go.
    fn divide<C: Copier>(
        self,
        (shape, layer): (&ShareShape, usize),
        on_host: impl Fn(u32) -> bool,
        to: &mut C,
        early: impl FnOnce(&mut C, &[u32]) -> Result<(), GpuError>,
        sided: impl FnOnce(&mut C, &[u32]) -> Result<(), GpuError>,
    ) -> Result<usize, GpuError> {
        const WHAT: &str = "BulkShare::split";
        let t0 = Instant::now();
        let ShareShape { used, experts, .. } = *shape;
        let Layer {
            ports,
            counts,
            tail,
            sent,
            stats,
            before_us,
            ..
        } = self;
        let prices = Constants {
            expert_b: to.lane().part_bytes(layer).iter().sum::<usize>() as u64,
            ..self.prices
        };
        counts.fill(0);
        sent.clear();
        let first = ports
            .first()
            .ok_or_else(|| GpuError::state(WHAT, "a chunk down (BulkShare::download)"))?;
        to.lane().behind(|| first.wait(0))?;
        let mut pieces = (ports.iter()).flat_map(|p| (0..p.pieces().len()).map(move |i| (p, i)));
        let read = pieces.clone().count();
        stats.read += read as u64;
        pieces.next();
        first.count(0, used, counts)?;
        if read > 1 {
            // Hot enough that the pass's other rows cannot make it the host's: at the first piece's
            // rate its columns cost the host twice its copy.
            let rows: usize = ports.iter().map(|p| p.m).sum();
            let scale = rows as f64 / first.rows(0).len() as f64;
            let copy_us = prices.expert_b as f64 / prices.lane_b_per_us;
            let hot = |id: u32| {
                f64::from(counts[id as usize]) * scale * prices.host_us_per_col >= 2.0 * copy_us
            };
            let mut ids: Vec<u32> = (0..experts as u32)
                .filter(|&id| hot(id) && on_host(id))
                .collect();
            ids.sort_unstable_by_key(|&id| rank_key(counts[id as usize], id));
            to.send(&ids)?;
            *sent = ids;
            sent.sort_unstable();
        }
        let t_early = Instant::now();
        early(to, sent)?;
        let launched = t_early.elapsed();
        for (p, i) in pieces {
            p.count(i, used, counts)?;
        }
        let t1 = Instant::now();
        let hosts: Vec<u32> = (0..experts as u32)
            .filter(|&id| on_host(id) && sent.binary_search(&id).is_err())
            .collect();
        let under = (before_us * prices.lane_b_per_us / prices.expert_b as f64) as usize;
        let admitted = (to.queued() + sent.len()).saturating_sub(under) as u64;
        stream_tail(counts, &hosts, admitted, &prices, tail)
            .map_err(|e| GpuError::shape(WHAT, format!("layer {layer}: {e}")))?;
        let idle = hosts.iter().filter(|&&id| counts[id as usize] == 0).count();
        let hosted = hosts.len() - idle - tail.stream.len();
        sent.extend_from_slice(&tail.stream);
        sent.sort_unstable();
        sided(to, sent)?;
        to.send(&tail.stream)?;
        stats.layers += 1;
        stats.idle += idle as u64;
        stats.hosted += hosted as u64;
        stats.host_slots += tail.host_columns;
        stats.copied += sent.len() as u64;
        stats.balanced += tail.stream.len() as u64;
        stats.wait_us += (t1 - t0).saturating_sub(launched).as_micros() as u64;
        stats.split_us += (t1.elapsed() + launched).as_micros() as u64;
        Ok(hosted)
    }
}

/// A split's copies through the lane, a part at a time, each followed by its launches.
struct Parts<'a, F> {
    maps: (&'a mut DeviceBuffer<u32>, &'a mut [PinnedStage<u32>; 2]),
    shape: ShareShape,
    /// The next free map of the share's, and the next page to write it from.
    next: (usize, usize),
    stream: &'a CudaStream,
    layer: usize,
    to: (&'a mut BulkLane, &'a mut Ring),
    launch: F,
}

impl<F> Copier for Parts<'_, F>
where
    F: FnMut(&Segment, &Window<'_, u32>, usize) -> Result<(), GpuError>,
{
    fn lane(&self) -> &BulkLane {
        self.to.0
    }

    fn send(&mut self, ids: &[u32]) -> Result<(), GpuError> {
        let (at, page) = self.next;
        self.next.1 += 1;
        if ids.is_empty() {
            return Ok(());
        }
        let (stream, layer) = (self.stream, self.layer);
        let (dev, pages) = &mut self.maps;
        let host = &mut pages[page];
        let (lane, ring) = &mut self.to;
        let experts = self.shape.experts;
        let copies: Vec<Vec<u32>> = ids.chunks(self.shape.part).map(copy_of).collect();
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
            (self.launch)(seg, &places, ids.len())?;
            ring.pop(lane, stream)?;
        }
        self.next.0 += copies.len();
        Ok(())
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
                    x: crate::tensor::pinned_zeroed(
                        ctx,
                        rows * shape.hidden,
                        "cuMemAllocHost (the bulk share's rows)",
                    )?,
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

/// One chunk's picks and weights on the host as they came down, and its pieces' arrival.
struct Port {
    down: Arc<CudaStream>,
    weights: PinnedHostBuffer<f32>,
    ids: PinnedHostBuffer<u32>,
    /// The pieces' events: the open layer's first [`Port::sent`], and those a layer of more left.
    pieces: Vec<Piece>,
    sent: usize,
    /// Rows of the open layer's pieces.
    m: usize,
}

/// One download of a chunk's rows.
struct Piece {
    /// Recorded on the engine stream after the launches that write the rows.
    ready: CudaEvent,
    /// Recorded on the ports' stream after the last copy.
    landed: CudaEvent,
    /// The chunk's row past its last.
    end: usize,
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
            weights: crate::tensor::pinned_zeroed(
                ctx,
                rows * used,
                "cuMemAllocHost (the bulk share's weights)",
            )?,
            ids: crate::tensor::pinned_zeroed(
                ctx,
                rows * used,
                "cuMemAllocHost (the bulk share's ids)",
            )?,
            pieces: vec![Piece::new(down)?],
            sent: 0,
            m: 0,
        })
    }

    /// The next `m` rows of the chunk, its first where `first`.
    fn download(
        &mut self,
        stream: &CudaStream,
        shape: &ShareShape,
        (host, rows): (&mut PinnedHostBuffer<f32>, usize),
        (x, ids, weights): (&DeviceBuffer<f32>, &DeviceBuffer<u32>, &DeviceBuffer<f32>),
        (m, first): (usize, bool),
    ) -> Result<(), GpuError> {
        let ShareShape { hidden, used, .. } = *shape;
        if first {
            (self.sent, self.m) = (0, 0);
        }
        let from = self.m;
        let end = from + m;
        if m == 0 || end > rows {
            return Err(GpuError::shape(
                "BulkShare::download",
                format!("{m} rows behind {from} of a chunk of {rows}"),
            ));
        }
        if self.sent == self.pieces.len() {
            self.pieces.push(Piece::new(&self.down)?);
        }
        let piece = &mut self.pieces[self.sent];
        piece.ready.record(stream)?;
        self.down.wait(&piece.ready)?;
        // SAFETY: the host reads the three buffers after a wait for `landed` alone, which every
        // earlier copy into them precedes on the one stream (`host` is this share's until it has
        // read it, `ChunkRows::owner`), and the drops drain the stream before they are freed.
        unsafe {
            let picks = 0..m * used;
            dtoh_at(&self.down, (&mut self.ids, from * used), ids, picks.clone())?;
            dtoh_at(&self.down, (&mut self.weights, from * used), weights, picks)?;
            dtoh_at(&self.down, (host, from * hidden), x, 0..m * hidden)?;
        }
        piece.landed.record(&self.down)?;
        piece.end = end;
        (self.sent, self.m) = (self.sent + 1, end);
        Ok(())
    }

    /// The open layer's pieces.
    fn pieces(&self) -> &[Piece] {
        &self.pieces[..self.sent]
    }

    /// Wait for piece `p`'s rows.
    fn wait(&self, p: usize) -> Result<(), GpuError> {
        super::await_done("BulkShare::split", || self.pieces[p].landed.query())
    }

    /// The rows of piece `p`.
    fn rows(&self, p: usize) -> std::ops::Range<usize> {
        let from = p.checked_sub(1).map_or(0, |q| self.pieces[q].end);
        from..self.pieces[p].end
    }

    /// Wait for piece `p`'s rows, then add their picks an expert to `counts`. Refused by name: a
    /// pick past the layer's experts.
    fn count(&self, p: usize, used: usize, counts: &mut [u32]) -> Result<(), GpuError> {
        const WHAT: &str = "BulkShare::split";
        self.wait(p)?;
        let experts = counts.len();
        let rows = self.rows(p);
        for &id in &self.ids.as_slice()[rows.start * used..rows.end * used] {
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

    /// The chunk's sums of the experts of the host but `exclude`, into `rows`.
    fn sum<H: HostExperts>(
        &self,
        shape: &ShareShape,
        (hy, layer): (&mut HostTier<H>, usize),
        exclude: &[u32],
        rows: &mut ChunkRows,
    ) -> Result<(), GpuError> {
        let (m, hidden, used) = (self.m, shape.hidden, shape.used);
        if let Some(last) = self.pieces().last() {
            super::await_done("BulkShare::serve", || last.landed.query())?;
        }
        let out = &mut rows.sums.host_mut()?[..m * hidden];
        hy.serve_batch(
            layer,
            Tensor2View::new(&rows.x.as_slice()[..m * hidden], hidden, m)?,
            &self.ids.as_slice()[..m * used],
            &self.weights.as_slice()[..m * used],
            exclude,
            out,
        )
    }
}

impl Piece {
    fn new(stream: &CudaStream) -> Result<Piece, GpuError> {
        let ctx = stream.context();
        Ok(Piece {
            ready: ctx.new_event_with_flags(None)?,
            landed: ctx.new_event_with_flags(None)?,
            end: 0,
        })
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
