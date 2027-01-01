//! The expert stream: the one owner of a prompt unit's transient expert
//! copies, which any MoE family calls with its counts and its card map and
//! no stream code of its own.
//!
//! **The split.** Per layer of a prompt unit, after the residency machine's
//! pick has admitted its share into the pool ([`super::swap`]'s call mode),
//! the host experts the unit still routes split in two: the ones the rule
//! sends over the copy lane to the card for this unit alone (the stream),
//! and the ones the host union keeps. The rule is [`runtime::xsplit`]'s,
//! over the lane's rate the load's probe measured on this device for where
//! the lane's sources sit (`lane_rate`), the host union's costs this host
//! measured and the card's costs priced from the device's rates and the
//! model's expert shape ([`super::costs`], [`Costs`]). The rule is the
//! balance ([`runtime::xsplit::stream_tail`]): the layer's card side (the
//! pick's admits' copies, then the stream's, and the card's columns) and the
//! union the host keeps run side by side and the layer waits for the longer,
//! so the host experts stream hottest first, count descending, id ascending,
//! while the card's side stays under the union they leave. One cap follows
//! the rule, in that ranking: a half of the ring ([`XStream::half_slots`]).
//!
//! **The ring.** Card memory beside the stacks, sized once at the load from
//! what the card holds free past `keep_free` ([`XCfg::keep_free`]), in two
//! halves of [`XStream::half_slots`] slots; per part (gate, up and down, or
//! each one's three planes: an NVFP4 planes expert, [`MAX_PARTS`]) a slot
//! holds the widest layer's part. A layer's stream lands in one half, its
//! experts packed at their layer's part bytes from the half's first slot,
//! so a grouped GEMM reads the half as a stack of `half_slots` experts. The
//! halves alternate per streamed layer: a layer's copies wait on the copy
//! stream for the read event of the layer two streams back
//! ([`XStream::read`]), the last reader of that half, so a stream into a
//! half whose last stream is still open (read by fewer units than its group)
//! is refused by name: its copies would land under the card routes still to
//! read it.
//!
//! **The maps.** Per half the rows of the router's experts the card route
//! reads: the ring row (a streamed expert's slot in the half, [`HOST`] for
//! every other), the union row (the stage map's card places, `n_card + i` for
//! the `i`-th streamed expert, [`HOST`] for the rest), which the card sum
//! reads with `n_card + n` card places, and a row a landing batch. The host
//! writes a half's rows when its layer streams, after it has seen the
//! download of a layer past the half's last reader, and
//! [`XStream::layer`] copies them to the card on the engine stream
//! (`super::place_rows`): behind the card routes that read the half's rows
//! before, which are enqueued by the read that let the half go
//! ([`XStream::read`]), and ahead of this layer's, enqueued after the call.
//!
//! **The group.** A walk whose units share one pick a layer holds one stream
//! for them all ([`XStream::share`]): the layer's exclusion set stands for
//! every unit's serve, and the stream closes, and its half is released, at the
//! last unit's read ([`XStream::read`]), so a call's end refuses a layer read
//! by fewer units than its group.
//!
//! **The lane.** Fill threads copy each streamed expert's source bytes into
//! a pinned staging ring ([`XCfg::staging_slots`] slots); the copy stream
//! waits for each slot's staged word, copies the parts into the ring and
//! raises the slot's drained word, which the fill thread that takes the slot
//! next waits for — the residency machine's word protocol: a fill thread
//! waits on nothing the card runs after the copy that waits for it, so one
//! hardware queue (WDDM, `CUDA_DEVICE_MAX_CONNECTIONS=1`) only serializes
//! the streams. A layer's copies record one landed event a batch
//! ([`LandBatch`], the batching this module owns), which the layer's card
//! route waits before the GEMM batch over that batch's slots — the copies
//! and the GEMMs of a layer's shadow pipeline instead of running one after
//! the other. When the pinned staging cannot be allocated the lane copies
//! from the source's pageable bytes on the copy stream, the engine thread
//! enqueueing each copy.
//!
//! **No wait without a bound.** Every host wait (a fill thread for a slot's
//! drained word, the engine thread for the staging backlog, the drop for the
//! copy stream) ends by [`XCfg::deadline`] with a named error. A staging
//! failure publishes its word all the same, so the copy stream never hangs
//! on it, and the next layer or the call's end refuses by name.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use cuda_core::{CudaContext, CudaEvent, CudaStream, DeviceBuffer, sys};
use runtime::sched::BatchOrder;
use runtime::xsplit::{self, Constants, Tail};

use super::batch::BatchKey;
use super::costs::{self, CardRates, ExpertShape, Source, UnionCosts};
use super::nvtier::DirectScratch;
use super::place_rows::PlaceRows;
use super::slots::HOST;
use super::swap::{SwapSource, Transform};
use super::{Drain, poll_drained};
use crate::Gpu;
use crate::GpuError;
use crate::graph::{MappedHost, cu, mem_batch, op_wait_geq, op_write};

/// The stream lever: `off`, `admit` (the residency machine's pick alone) or
/// `split` (the pick, then the stream). The values a binary takes are the
/// lever registry's, read at `main` (`bloomery_levers::Levers::xstream`).
pub use bloomery_levers::XSTREAM;

/// What [`XSTREAM`] asks of a prompt call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XMode {
    /// The call moves nothing: the decode steps' bits.
    Off,
    /// The residency machine's pick moves the pool toward the unit's
    /// hottest host experts; nothing streams.
    Admit,
    /// The pick, then the stream of the host experts the rule sends to the
    /// card.
    Split,
}

impl XMode {
    /// `v` as a value of [`XSTREAM`]: `off`, `admit` or `split`; anything
    /// else is refused by name.
    pub fn parse(v: &str) -> Result<XMode, GpuError> {
        match v {
            "off" => Ok(XMode::Off),
            "admit" => Ok(XMode::Admit),
            "split" => Ok(XMode::Split),
            _ => Err(GpuError::shape(
                "XMode::parse",
                format!("{XSTREAM}={v:?}: it takes off, admit or split"),
            )),
        }
    }

    /// The lever's word for this mode.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            XMode::Off => "off",
            XMode::Admit => "admit",
            XMode::Split => "split",
        }
    }
}

/// The rule's costs beside the lane's priced rate (`lane_rate`): the host
/// union's cost of one expert per column and its floor, and the card's cost
/// of one streamed expert, fixed and per column, each in µs. A load prices
/// them from its device and host ([`super::costs`]); a gate sets its own
/// ([`XStream::set_costs`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Costs {
    pub host_us_per_col: f64,
    pub host_us_fixed: f64,
    pub card_us_fixed: f64,
    pub card_us_per_col: f64,
}

/// The shape an [`XStream`] is built for.
#[derive(Clone, Debug)]
pub struct XCfg {
    /// The model's routed expert, which the card's costs are priced from.
    pub shape: ExpertShape,
    /// The host union's costs on this host ([`super::HostTier::union_costs`]):
    /// the tier sets them at the start ([`super::HostTier::xstream_start`]).
    pub union: Option<UnionCosts>,
    /// The router's choice set (its picks per column are `shape.top_k`).
    pub experts: usize,
    /// The most host experts a layer holds: no half needs more slots.
    pub max_half: usize,
    /// The card bytes the ring leaves free when it sizes itself.
    pub keep_free: u64,
    /// The most card bytes past `keep_free` the ring may take: the plan's
    /// ring term less the ring pass's bytes beside the halves; `Some(0)` for a
    /// plan that counts no ring term, which [`XStream::new`] refuses by name
    /// ([`plan_holds_no_ring`]); `None` when the card's free bytes alone bound
    /// it (a load whose plan prices no ring).
    pub room_cap: Option<u64>,
    /// The fewest slots a half may have; a card with less room is refused
    /// by name.
    pub min_half: usize,
    /// Fill threads and pinned staging slots, the most: the stream pins at
    /// most a half of them ([`XStream::new`]).
    pub fill_threads: usize,
    pub staging_slots: usize,
    /// The bound on every host wait.
    pub deadline: Duration,
    /// Host experts the load's lane probe streams, `(layer, id)` each.
    pub probe: Vec<(usize, u32)>,
}

impl XCfg {
    /// The cfg of one family's load: its routed expert's shape (its picks
    /// per column among it), the router's experts, and the bound on every
    /// host wait — the ring's own sizing (`max_half`, `probe`) and the host
    /// union's costs the tier sets from the map and its host
    /// ([`super::HostTier::xstream_start`]), the constants this module owns
    /// beside them, and `room_cap` capping the card bytes past `keep_free`
    /// the ring may take ([`XCfg::room_cap`]).
    pub const fn new(
        shape: ExpertShape,
        experts: usize,
        deadline: Duration,
        room_cap: Option<u64>,
    ) -> XCfg {
        XCfg {
            shape,
            union: None,
            experts,
            max_half: 0,
            keep_free: KEEP_FREE,
            room_cap,
            min_half: MIN_HALF,
            fill_threads: FILL_THREADS,
            staging_slots: STAGING_SLOTS,
            deadline,
            probe: Vec::new(),
        }
    }
}

/// A body whose prompt calls stream experts: the two calls the shared
/// `BLOOMERY_XSTREAM` rule drives any family's load through — set what the
/// next prompt calls move (starting the stream under `split`), and the load
/// line's `xstream=` word. The body's own glue (its placement's guards, its
/// model's expert shape, its card's arming) stays in its
/// `set_xstream`; the rule and the word's shape are shared.
pub trait XStreamBody {
    /// What the next prompt calls move (`BLOOMERY_XSTREAM`): `off` until
    /// set here, so one load can run every arm. `Split` starts the expert
    /// stream at its first setting and arms the walk's card route for its
    /// ring; the stream then stays for the load's life, idle under `Admit`
    /// and `Off`. Refused by name: `Admit` or `Split` on a load that runs
    /// no residency machine, `Split` on a load the ring cannot serve, and
    /// any change while a call streams.
    fn set_xstream(&mut self, gpu: &Gpu, mode: XMode) -> Result<(), GpuError>;

    /// The load line's `xstream=` word: the mode, and under a started
    /// stream its ring's slots a half, its pinned staging slots (0:
    /// pageable), the lane's rate its probe measured and the rate the rule
    /// prices in GB/s, and the least unit width that streams.
    fn xstream_word(&self) -> String;
}

/// What one layer of a unit streamed ([`XStream::layer`]), for the
/// `xstream` record. The rule's column counts are the ones it priced: the
/// unit's own routing, or — where a walk's units share the layer's pick
/// ([`super::prompt_stream::PromptStream::pick`]) — the first unit's routing
/// at the walk's width, each routed id counted once a unit of the walk. The
/// streamed columns are the serves' own ([`XStream::left_out`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XLayer {
    pub layer: usize,
    /// The columns the rule priced: the unit's, or the walk's under a
    /// shared pick.
    pub cols: usize,
    /// Host experts the unit routes at the layer after the pick.
    pub host: usize,
    /// Of them, the ones the rule sends to the card.
    pub tail: usize,
    /// Of those, the ones that stream: the rule's set cut at the ring's half,
    /// in rank order.
    pub streamed: usize,
    /// Columns the streamed experts take off the host: the slots the serves
    /// of the stream's group left out of the layer, each unit's own routing
    /// of the streamed experts, summed over the walk's units that share the
    /// stream. 0 from [`XStream::layer`]; the call's end writes it
    /// ([`super::prompt_stream::PromptStream::end`], [`XStream::left_columns`]).
    pub streamed_columns: u64,
    /// Columns the host union keeps, as priced.
    pub host_columns: u64,
    /// Bytes the stream copies.
    pub bytes: u64,
    /// Host microseconds the split and the issue took, and of them waiting
    /// for the fill threads to take in the backlog.
    pub issue_us: u64,
    pub backlog_us: u64,
}

/// What a call streamed ([`XStream::end_call`]), for the `xstream end`
/// record.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct XReport {
    /// Layers that streamed, and their experts and bytes.
    pub layers: usize,
    pub streamed: usize,
    pub bytes: u64,
    pub issue_us: u64,
    pub backlog_us: u64,
    /// The ring's slots a half, the staging's slots (0: pageable) and the
    /// lane's rate its probe measured [B/µs].
    pub half_slots: usize,
    pub staging_slots: usize,
    pub lane_b_per_us: f64,
    /// Host microseconds the end took.
    pub end_us: u64,
}

/// The order a batch walk of several units over one shared stream runs in:
/// every unit's first front ahead of the shadows, so the first unit's wait
/// for its landings sits behind the other units' fronts and never in front
/// of them ([`BatchOrder::Fronts`]). A walk that shares the stream declares
/// it as its [`runtime::sched::LayerProgram::BATCH_ORDER`].
pub const GROUP_WALK_ORDER: BatchOrder = BatchOrder::Fronts;

/// The most landing batches a layer's copies split into ([`land_batch_size`]
/// keeps the count at or under it).
pub const LAND_BATCHES: usize = 3;

/// A layer's landing slots a card route's GEMM batch covers, and the event
/// that guards it: one of the batches a layer's copies on the copy stream
/// split into ([`land_batch_size`]), each batch's event recorded on the copy
/// stream after that batch's last copy, so the GEMM batch over the batch's
/// slots — reading the batch's map row, the layer's places with every expert
/// outside the batch [`HOST`] — waits for its own copies and no later one.
/// `event` is `None` for a batch over slots no copy lands in, which waits
/// nothing. Both landing paths fill them: the residency machine's pick (its
/// admits into the stage stacks) and this module's stream (its copies into a
/// ring half); the card route only reads them.
///
/// [`HOST`]: super::slots::HOST
#[derive(Clone)]
pub struct LandBatch {
    /// The batch's map row on the card: `experts` words.
    pub map: sys::CUdeviceptr,
    /// The copy stream's event after the batch's last copy; `None` when no
    /// copy lands in the batch's slots.
    pub event: Option<Arc<CudaEvent>>,
}

// A `CudaEvent` has no `Debug`: the batch prints its map row and whether an
// event follows the copies.
impl std::fmt::Debug for LandBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LandBatch")
            .field("map", &self.map)
            .field("event", &self.event.is_some())
            .finish()
    }
}

impl LandBatch {
    /// `f` over this batch's map row as a non-owning window of `experts`
    /// words, the row given back after: the window frees nothing, so the
    /// launches `f` enqueued read the row as they read a buffer of their
    /// own. `f`'s error is returned whole.
    pub fn with_map<T>(
        &self,
        ctx: &Arc<CudaContext>,
        experts: usize,
        f: impl FnOnce(&DeviceBuffer<u32>) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        // The batch's map row is `experts` words of the landing path's card
        // rows, whose contents are that path's contract: copied there on the
        // stream of the launches `f` enqueues, ahead of them, and the next
        // table's copy behind them.
        with_row(self.map, ctx, experts, f)
    }
}

/// The batch size rule: a layer's `n` landing slots split into batches of at
/// most this many, the first a third of them. The shape is Strata's measured
/// one (`prefill.cpp`'s `per = max(1, ring / 3)`, its comment: "the next
/// batch's blobs arrive while one computes"): with a third of the landing
/// set a GEMM batch, one third computes while the copy lane streams the
/// next and the issuer may run into the third after it, so the first batch
/// that waits is bound by a third of the layer's copy time and the GEMMs
/// finish under the copies whenever the copies are the layer's longer side.
/// Rounded up (Strata floors), so the batch count stays at or under
/// [`LAND_BATCHES`] for every `n`.
#[must_use]
pub fn land_batch_size(n: usize) -> usize {
    n.div_ceil(LAND_BATCHES).max(1)
}

/// Per layer of a map, [`LAND_BATCHES`] events, each recorded on the copy
/// stream after its batch's last copy.
struct LandEvents(Vec<Vec<Arc<CudaEvent>>>);

impl LandEvents {
    fn new(ctx: &Arc<CudaContext>, layers: usize) -> Result<LandEvents, GpuError> {
        let batch = |_| ctx.new_event_with_flags(None).map(Arc::new);
        let layer = |_| (0..LAND_BATCHES).map(batch).collect::<Result<Vec<_>, _>>();
        Ok(LandEvents(
            (0..layers).map(layer).collect::<Result<_, _>>()?,
        ))
    }

    /// Batch `batch`'s event of `layer` (`0..LAND_BATCHES`).
    fn of(&self, layer: usize, batch: usize) -> Arc<CudaEvent> {
        Arc::clone(&self.0[layer][batch])
    }
}

/// Per layer of a map, the landing batches' map rows (one a batch past a
/// leading batch-0 row) and events: what the residency machine's pick writes
/// its [`LandBatch`]s through. The host writes a layer's rows at its landing,
/// [`LandRows::publish`] copies them to the card's on the engine stream
/// (`super::place_rows`), ahead of the launches that read them, and the card
/// routes of that layer's units in that walk alone read them: the layer's
/// next landing is the next walk's pick, which the host runs only after it
/// has seen the next walk's first-unit download of the layer complete, and
/// the engine stream runs that download after every card route of this walk.
pub struct LandRows {
    rows: PlaceRows,
    events: LandEvents,
}

impl LandRows {
    /// `layers` layers of `experts` experts, their batch rows and events.
    /// Load-time only.
    pub fn new(stream: &CudaStream, layers: usize, experts: usize) -> Result<LandRows, GpuError> {
        let rows = layers * (1 + LAND_BATCHES);
        Ok(LandRows {
            rows: PlaceRows::new(stream, experts, (rows, rows))?,
            events: LandEvents::new(stream.context(), layers)?,
        })
    }

    /// Batch `batch`'s map row of `layer`, `experts` words for the host to
    /// fill. Batch 0 is the landing path's own leading row (the slots no
    /// copy lands in); the batches after it hold the landing batches.
    ///
    /// # Errors
    /// A layer or a batch past the rows, by name.
    pub fn row_mut(&mut self, layer: usize, batch: usize) -> Result<&mut [u32], GpuError> {
        let at = layer * (1 + LAND_BATCHES) + batch;
        // SAFETY: the layer's last copy ran before the card routes of its
        // last walk, which the host has seen done (the struct's doc).
        unsafe { self.rows.rows_mut(at..at + 1) }
    }

    /// Copy the leading row and `batches` landing batches' of `layer` to the
    /// card on `engine`, the stream of the card routes that read them.
    ///
    /// # Errors
    /// A layer or a batch past the rows, by name, and the copy's.
    pub fn publish(
        &self,
        engine: &CudaStream,
        layer: usize,
        batches: usize,
    ) -> Result<(), GpuError> {
        let at = layer * (1 + LAND_BATCHES);
        self.rows.publish(engine, at..at + 1 + batches, at)?;
        Ok(())
    }

    /// Batch `batch`'s event of `layer` (`0..LAND_BATCHES`), recorded on the
    /// copy stream after that batch's last copy.
    #[must_use]
    pub fn event(&self, layer: usize, batch: usize) -> Arc<CudaEvent> {
        self.events.of(layer, batch)
    }

    /// The batch's map row on the card ([`LandRows::publish`]), for a
    /// [`LandBatch`].
    #[must_use]
    pub fn row_dev(&self, layer: usize, batch: usize) -> sys::CUdeviceptr {
        self.rows.card_at(layer * (1 + LAND_BATCHES) + batch)
    }
}

/// The card's view of a layer's stream, for its card route
/// ([`XStream::ring_layer`]).
#[derive(Clone, Debug)]
pub struct RingLayer {
    /// The experts the half holds, slots `0..n`.
    pub n: usize,
    /// The half's slots: the experts a route over it counts.
    pub half_slots: usize,
    /// The ring row and the union row ([`XStream`]'s module doc), each the
    /// router's experts of `u32`.
    pub ring_map: sys::CUdeviceptr,
    pub union_map: sys::CUdeviceptr,
    /// The card's own places in place of the slot map's row, `experts` words on the card: a call that
    /// borrows slots routes to none of them ([`super::bulk_layers`]). `None` reads the slot map.
    pub card_map: Option<sys::CUdeviceptr>,
    /// Per part the half's first slot, in the source's part order: gate, up
    /// and down, each one part or [`RingLayer::planes`] parts in a row; 0
    /// past the source's parts.
    pub parts: [sys::CUdeviceptr; MAX_PARTS],
    /// The parts a matrix takes: 1 (its bytes whole), or 3 for an NVFP4
    /// planes expert (its codes, block scales and tensor scale, each a stack
    /// of the half's slots).
    pub planes: usize,
    /// The landing batches the layer's copies split into, a GEMM batch each
    /// ([`LandBatch`]): the ring pass runs one per batch, waiting its event.
    pub batches: Vec<LandBatch>,
}

impl RingLayer {
    /// `f` over the layer's union row ([`XStream`]'s module doc) as a
    /// non-owning window of `experts` words, the router's experts, given back
    /// after `f` on every path: the card sum's places over the stack's
    /// experts and the streamed ones. `f`'s error is returned whole.
    pub fn with_union<T>(
        &self,
        ctx: &Arc<CudaContext>,
        experts: usize,
        f: impl FnOnce(&DeviceBuffer<u32>) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        // The union row is `experts` words of the stream's card rows
        // (`XStream::ring_layer`), copied there when the layer streams, before
        // the card route that reads it is enqueued.
        with_row(self.union_map, ctx, experts, f)
    }
}

/// `f` over `experts` words of a landing path's card rows at `row`
/// ([`LandBatch::with_map`], [`RingLayer::with_union`]) as a non-owning
/// window, given back after `f` on every path. `f`'s error is returned whole.
pub(crate) fn with_row<T>(
    row: sys::CUdeviceptr,
    ctx: &Arc<CudaContext>,
    experts: usize,
    f: impl FnOnce(&DeviceBuffer<u32>) -> Result<T, GpuError>,
) -> Result<T, GpuError> {
    // SAFETY: `row` is `experts` words of a landing path's card rows, which
    // stay in place for its life, past the launches `f` enqueues; the window
    // owns nothing and frees nothing.
    let window = unsafe { crate::tensor::window::<u32>(row, experts, ctx) };
    let ran = f(&window);
    drop(std::mem::ManuallyDrop::into_inner(window));
    ran
}

/// An expert's matrices: gate, up, down.
pub const PARTS: usize = 3;

/// The most parts the ring holds an expert in: each matrix whole ([`PARTS`]),
/// or in three planes, an NVFP4 planes expert's codes, block scales and
/// tensor scale (`super::swap::Transform`).
pub const MAX_PARTS: usize = 3 * PARTS;

/// A source layout the expert stream's ring cannot hold.
pub const XSTREAM_FORM: &str = "XStream ring form";

/// Validate a layer's part sizes and the ring's uniform matrix layout separately.
fn check_parts(layer: usize, parts: &[usize], previous: usize) -> Result<(), GpuError> {
    let count = !(parts.len() == PARTS || parts.len() == MAX_PARTS)
        || (previous != 0 && previous != parts.len());
    let invalid = parts.iter().any(|&b| b == 0 || b % 4 != 0);
    if count || invalid {
        return Err(GpuError::shape(
            if count && !invalid {
                XSTREAM_FORM
            } else {
                "XStream::new"
            },
            format!(
                "layer {layer}: expert parts of {parts:?} bytes; the stream holds {PARTS} or \
                 {MAX_PARTS} an expert, the same count every layer, each a nonzero \
                 multiple of 4"
            ),
        ));
    }
    Ok(())
}

/// The card bytes a ring leaves free when it sizes itself: half the margin
/// the placement's expert rule leaves (`placement::workstation::MARGIN`),
/// for what a load allocates past the plan after the ring.
pub const KEEP_FREE: u64 = 512 << 20;

pub use model::arch::place_hybrid::MIN_HALF;

/// Fill threads and pinned staging slots: four threads keep the copy
/// engine fed from the source's pages, and a staging ring of at most
/// `workstation::STAGING_SLOTS` slots, and at most the ring's half
/// ([`XStream::new`]), holds a layer's stream ahead of the copy stream. A
/// plan reserves those slots on the host (`workstation::reserve_stream_staging`),
/// the most a load pins.
pub const FILL_THREADS: usize = 4;
pub use model::placement::workstation::STAGING_SLOTS;

/// The experts the load's lane probe streams.
pub const PROBE: usize = 32;

/// The lane's rate [B/µs] the rule prices every copy at, for a probe of
/// `(bytes, paged)` experts: their bytes over the time their copies take at
/// their sources' rates (`held` for an expert in host memory, `paged` for
/// one the NVMe tier pages), each the rate this device's probe measured for
/// that source, kept in the cost store ([`costs::Store`]) so two loads of
/// one plan on one device price their copies alike and the rule's picks and
/// streams are a function of the prompt. 0 for a probe of no bytes.
fn lane_rate(probe: impl IntoIterator<Item = (u64, bool)>, (held, paged): (f64, f64)) -> f64 {
    let (mut bytes, mut us) = (0.0, 0.0);
    for (b, is_paged) in probe {
        let rate = if is_paged { paged } else { held };
        bytes += b as f64;
        us += b as f64 / rate;
    }
    if us > 0.0 { bytes / us } else { 0.0 }
}

/// What the refusal of a ring the card has no room for names: a caller that
/// resolves an unset lever tells it from every other refusal by it.
pub const XSTREAM_ROOM: &str = "XStream ring room";

/// The detail of the [`XSTREAM_ROOM`] refusal of a ring whose plan counts no
/// ring term (`XCfg::room_cap` of `Some(0)`).
const NO_RING: &str = "the plan counts no ring term, so the ring has no card bytes past the plan";

/// Whether `e` is [`XStream::new`]'s refusal of a ring whose plan counts no
/// ring term: a room refusal ([`XSTREAM_ROOM`]) that a lever resolver says
/// by name, apart from a card with too little room.
#[must_use]
pub fn plan_holds_no_ring(e: &GpuError) -> bool {
    matches!(e, GpuError::Shape { what: XSTREAM_ROOM, detail } if detail == NO_RING)
}

/// What the refusal of a stream on a map with no host expert on a layer with stage stacks names ([`XSTREAM_ROOM`]'s
/// reader's twin): nothing streams where the card holds every expert.
pub const XSTREAM_NO_HOST: &str = "XStream host experts";

/// The ring's halves.
const HALVES: usize = 2;

/// A half's rows (module doc): the ring row, the union row, then from
/// [`LAND_ROW`] on a row a landing batch.
const HALF_ROWS: usize = LAND_ROW + LAND_BATCHES;
const LAND_ROW: usize = 2;

/// Bytes between two words of the staging page: a cache line each.
const WORD_STRIDE: usize = 64;

/// The streams the ring holds at once: a layer's, and the one before it
/// that its card route may still read.
#[derive(Clone, Debug)]
struct Batch {
    half: usize,
    n: usize,
}

/// The units of a walk that share one layer's stream in an open call: the
/// unit the stream was made for ([`XStream::layer`]) and the ones that joined
/// it ([`XStream::share`]), and how many of their card routes have read it
/// ([`XStream::read`]). A group of one is the unit alone.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Group {
    units: Vec<BatchKey>,
    reads: usize,
}

impl Group {
    /// The group a stream made for `unit` starts.
    fn of(unit: BatchKey) -> Group {
        Group {
            units: vec![unit],
            reads: 0,
        }
    }

    /// Whether `unit` is in the group.
    fn holds(&self, unit: BatchKey) -> bool {
        self.units.contains(&unit)
    }

    /// `unit` joins the group. Refused, with the reason: no unit has a stream
    /// in this call, a card route has read the stream already (the group's
    /// size is closed at its first read, or the layer would close early), or
    /// `unit` is in the group.
    fn join(&mut self, unit: BatchKey) -> Result<(), &'static str> {
        if self.units.is_empty() {
            return Err("no unit streams it in this call");
        }
        if self.reads > 0 {
            return Err("a card route has read its stream already");
        }
        if self.holds(unit) {
            return Err("that unit is in its group already");
        }
        self.units.push(unit);
        Ok(())
    }

    /// One unit's card route has read the stream; whether that was the
    /// group's last.
    fn read(&mut self) -> bool {
        self.reads += 1;
        self.reads >= self.units.len()
    }
}

/// One expert's staging for a fill thread: staging slot `slot`, `ticket` its
/// use of that slot, from 1.
struct Job {
    layer: usize,
    id: u32,
    slot: usize,
    ticket: u32,
}

/// What the fill threads and the engine thread share.
struct LaneShared {
    source: Arc<dyn SwapSource>,
    /// `slots` slots of `slot_bytes`, pinned and device-mapped.
    staging: MappedHost,
    slot_bytes: usize,
    slots: usize,
    /// Per staging slot: `staged` (the ticket once the slot holds the
    /// expert, or once its failure is recorded) at `2k`, `drained` (the copy
    /// stream's ticket once it has read the slot) at `2k + 1`.
    words: MappedHost,
    deadline: Duration,
    /// Microseconds every fill thread waits before it stages a job: 0 but
    /// under a gate's seam ([`XStream::delay_lane`]).
    delay_us: AtomicU64,
    served: AtomicU64,
    stop: AtomicBool,
    /// The first staging failure, which the next layer or the call's end
    /// returns.
    failed: Mutex<Option<String>>,
}

impl LaneShared {
    fn word(&self, i: usize) -> &AtomicU32 {
        self.words
            .atomic_u32(i * WORD_STRIDE)
            .expect("the staging words hold two a staging slot")
    }

    fn staged(&self, k: usize) -> &AtomicU32 {
        self.word(2 * k)
    }

    fn drained(&self, k: usize) -> &AtomicU32 {
        self.word(2 * k + 1)
    }

    /// Let through every copy the copy stream holds behind a staging word,
    /// `issued` jobs issued: each slot's word gets the last ticket issued to
    /// it, which every wait on that slot is at or below. The wait is cyclic
    /// (`(i32)(word - ticket) >= 0`), so `u32::MAX` would not release a
    /// ticket below 2^31. For the drop only, once the fill threads are
    /// joined. Every issued ticket fits u32 (`copy_expert` refuses one past
    /// it).
    fn release_waits(&self, issued: u64) {
        let slots = self.slots as u64;
        for n in issued.saturating_sub(slots)..issued {
            if let Ok(ticket) = u32::try_from(n / slots + 1) {
                self.staged((n % slots) as usize)
                    .fetch_max(ticket, Ordering::AcqRel);
            }
        }
    }

    /// Wait until `ready`, within the deadline: `Ok(false)` when the lane
    /// stops first.
    fn wait_until(&self, ready: impl Fn() -> bool, what: &str) -> Result<bool, GpuError> {
        let t0 = Instant::now();
        let mut spins = 0u32;
        while !ready() {
            if self.stop.load(Ordering::Acquire) {
                return Ok(false);
            }
            if t0.elapsed() > self.deadline {
                return Err(GpuError::protocol(
                    "XStream lane",
                    format!("{what}: not in {:?}", self.deadline),
                ));
            }
            if spins < 256 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::sleep(Duration::from_micros(20));
            }
        }
        Ok(true)
    }

    /// Stage `job`'s expert from its source into its staging slot once the
    /// slot's last copy has drained, through [`SwapSource::stage_expert`],
    /// using `scratch` for any aligned direct reads of unfilled NVMe parts.
    fn serve(&self, job: &Job, scratch: &mut DirectScratch) -> Result<bool, GpuError> {
        const WHAT: &str = "XStream staging";
        let prev = job.ticket - 1;
        let drained = || self.drained(job.slot).load(Ordering::Acquire) >= prev;
        if !self.wait_until(drained, "a staging slot's last copy drained")? {
            return Ok(false);
        }
        let delay = self.delay_us.load(Ordering::Acquire);
        if delay > 0 {
            std::thread::sleep(Duration::from_micros(delay));
        }
        let total: usize = self.source.part_bytes(job.layer).iter().sum();
        if total > self.slot_bytes {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "layer {} expert {}: parts total {total} B in a staging slot of {}",
                    job.layer, job.id, self.slot_bytes
                ),
            ));
        }
        let at = job.slot * self.slot_bytes;
        // SAFETY: [at, at + total) lies inside the staging page (the slot's
        // span, checked above); no copy reads the slot until its staged word
        // publishes this use, and this thread holds the slot's only job until
        // then, so this is the span's one reference while it lives. The word's
        // Release store follows these stores in program order.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.staging.host_at(at), total) };
        self.source
            .stage_expert(job.layer, job.id, dst, scratch)
            .map(|()| true)
    }

    fn fail(&self, job: &Job, e: &str) {
        let mut f = self
            .failed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if f.is_none() {
            *f = Some(format!(
                "staging layer {} expert {} failed: {e}",
                job.layer, job.id
            ));
        }
    }

    /// A fill thread: each job served and its ticket published, a failure
    /// recorded and published all the same.
    fn run(&self, jobs: &Mutex<mpsc::Receiver<Job>>) {
        let mut scratch = DirectScratch::default();
        loop {
            let job = {
                let rx = jobs
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match rx.recv() {
                    Ok(j) => j,
                    Err(_) => return,
                }
            };
            match catch_unwind(AssertUnwindSafe(|| self.serve(&job, &mut scratch))) {
                Ok(Ok(true)) => {}
                Ok(Ok(false)) => return,
                Ok(Err(e)) => self.fail(&job, &e.to_string()),
                Err(payload) => {
                    let why = payload
                        .downcast_ref::<&str>()
                        .map(ToString::to_string)
                        .or_else(|| payload.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "a payload that is not text".to_string());
                    self.fail(&job, &format!("the fill thread panicked: {why}"));
                }
            }
            self.served.fetch_add(1, Ordering::AcqRel);
            self.staged(job.slot)
                .fetch_max(job.ticket, Ordering::AcqRel);
        }
    }
}

/// The lane: pinned staging with its fill threads, or the source's pageable
/// bytes.
enum Lane {
    Pinned {
        shared: Arc<LaneShared>,
        tx: Option<mpsc::Sender<Job>>,
        threads: Vec<JoinHandle<()>>,
        jobs: u64,
    },
    Pageable {
        source: Arc<dyn SwapSource>,
    },
}

/// The ring's card memory: per part, two halves of `half` slots of the
/// widest layer's part.
struct DeviceRing {
    parts: Vec<DeviceBuffer<u32>>,
    widest: Vec<usize>,
    half: usize,
}

impl DeviceRing {
    /// The address of slot `i` of half `h` in part `p` at `bytes` a slot.
    fn at(&self, h: usize, p: usize, i: usize, bytes: usize) -> sys::CUdeviceptr {
        self.parts[p].cu_deviceptr() + ((h * self.half * self.widest[p]) + i * bytes) as u64
    }
}

/// The expert stream (module doc).
///
/// Field order is drop order after [`Drop`] has stopped the fill threads and
/// drained the copy stream.
pub struct XStream {
    cfg: XCfg,
    copy: Arc<CudaStream>,
    ring: DeviceRing,
    /// Per half the ring row, the union row and the landing batches'
    /// ([`HALF_ROWS`]), on the host and on the card.
    rows: PlaceRows,
    lane: Lane,
    /// Per half: the engine stream's event after that stream's last reader.
    used: Vec<CudaEvent>,
    /// Streams issued since the load: the next one's half.
    issued: u64,
    /// Per layer the stream of the unit's walk, until its read.
    cur: Vec<Option<Batch>>,
    /// Per layer the streamed ids of the layer's last stream in the open
    /// call, ascending, and its group of units: the host serve's exclusion
    /// set, for those units' serves alone. The serve of a unit's layer runs
    /// after its card route's read (`runtime::sched`'s batch orders), so the
    /// set stands past the read; a unit the walk takes no stream for (one
    /// narrower than the pick's floor) is in no group and reads none.
    excl: Vec<Vec<u32>>,
    groups: Vec<Group>,
    /// Per stream the open call made, in the order [`XStream::layer`] made
    /// them, the slots its group's serves left out ([`XStream::left_out`]);
    /// and per layer the entry its last stream in the open call adds to.
    left: Vec<u64>,
    left_at: Vec<Option<usize>>,
    /// A call is open ([`XStream::begin_call`] to [`XStream::end_call`]).
    open: bool,
    /// The rule's scratch.
    tail: Tail,
    rank: Vec<u32>,
    /// The lane's rate the rule prices every copy at ([`lane_rate`] of the
    /// probe's experts at the stored rates of their sources), and the rate
    /// this load's probe measured over them.
    lane_b_per_us: f64,
    probed_b_per_us: f64,
    /// Where the priced lane rates came from.
    lane_source: Source,
    /// The card's rates the card's costs are priced from.
    card: CardRates,
    /// The host prices supplied at the stream's entry.
    union: UnionCosts,
    /// A gate's costs in place of the priced ones ([`XStream::set_costs`]).
    set: Option<Costs>,
    report: XReport,
    /// Per layer the rule's constants: `None` for a layer the source holds
    /// no stage stack of.
    consts: Vec<Option<Constants>>,
    /// The landing batches' events, and per layer how many batches its last
    /// stream took.
    landed: LandEvents,
    land_n: Vec<usize>,
}

impl XStream {
    /// The stream over `source`'s stage stacks for the map's `layers`
    /// layers: the ring sized from the card's free bytes past
    /// `cfg.keep_free` (at most `cfg.max_half` slots a half), the staging
    /// (pinned, else the source's pageable bytes), the fill threads, then the
    /// lane's probe — `cfg.probe`'s experts streamed into the first half,
    /// those in host memory and those the tier pages timed apart (the held
    /// ones on a second pass, past their first reads), each rate kept in the
    /// cost store under the device's key (a later load of the key
    /// reads it), and [`lane_rate`] of the same experts at those rates the
    /// rate the rule prices. Refused by name: a plan that counts no ring term
    /// (`cfg.room_cap` of `Some(0)`, before anything is made; as
    /// [`XSTREAM_ROOM`], [`plan_holds_no_ring`]), a ring of fewer than
    /// `cfg.min_half` slots a half, no layer with stage stacks, a part not a
    /// whole number of words, a part count other than [`PARTS`] or
    /// [`MAX_PARTS`] or other than another layer's, an empty probe, a cfg
    /// with no host union costs. Load-time only.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &CudaStream,
        source: Arc<dyn SwapSource>,
        layers: usize,
        mut cfg: XCfg,
    ) -> Result<XStream, GpuError> {
        const WHAT: &str = "XStream::new";
        if cfg.room_cap == Some(0) {
            return Err(GpuError::shape(XSTREAM_ROOM, NO_RING));
        }
        let mut widest: Vec<usize> = Vec::new();
        let mut slot_bytes = 0usize;
        for l in 0..layers {
            let parts = source.part_bytes(l);
            if parts.is_empty() {
                continue;
            }
            check_parts(l, parts, widest.len())?;
            if widest.is_empty() {
                widest = vec![0; parts.len()];
            }
            for (w, &b) in widest.iter_mut().zip(parts) {
                *w = (*w).max(b);
            }
            slot_bytes = slot_bytes.max(parts.iter().sum());
        }
        if slot_bytes == 0 {
            return Err(GpuError::shape(
                WHAT,
                "no layer of the map holds stage stacks: nothing could stream",
            ));
        }
        let Some(union) = cfg
            .union
            .take()
            .filter(|_| !cfg.probe.is_empty() && cfg.min_half > 0 && cfg.experts > 0)
        else {
            return Err(GpuError::shape(
                WHAT,
                "a probe of at least one expert, a half of at least one slot, the router's \
                 experts and the host union's costs",
            ));
        };
        let card = costs::card_rates(ctx)?;
        // A slot's bytes rounded to the GEMMs' 16-byte stack alignment.
        let widest: Vec<usize> = widest.iter().map(|b| b.next_multiple_of(16)).collect();
        let per_slot: usize = widest.iter().sum();
        let (free, _) = card_mem(ctx)?;
        let mut room = free.saturating_sub(cfg.keep_free);
        if let Some(cap) = cfg.room_cap {
            room = room.min(cap);
        }
        let fit = usize::try_from(room / (HALVES * per_slot) as u64).unwrap_or(usize::MAX);
        let half = fit.min(cfg.max_half);
        if half < cfg.min_half {
            return Err(GpuError::shape(
                XSTREAM_ROOM,
                format!(
                    "the card holds {free} B free, {room} B past the {} B the ring leaves free: \
                     {fit} slots of {per_slot} B fit a half, the map holds at most {} host \
                     experts a layer, so a half of {half}, fewer than the {} a stream needs",
                    cfg.keep_free, cfg.max_half, cfg.min_half
                ),
            ));
        }
        let parts = widest
            .iter()
            .map(|&w| DeviceBuffer::<u32>::zeroed(stream, HALVES * half * w / 4))
            .collect::<Result<Vec<_>, _>>()?;
        let ring = DeviceRing {
            parts,
            widest,
            half,
        };
        let rows = HALVES * HALF_ROWS;
        let rows = PlaceRows::new(stream, cfg.experts, (rows, rows))?;
        let copy = crate::role_stream(ctx, crate::StreamRole::Background)?;
        let new_events = |n| {
            (0..n)
                .map(|_| ctx.new_event_with_flags(None))
                .collect::<Result<Vec<_>, _>>()
        };
        let used = new_events(HALVES)?;
        let landed = LandEvents::new(ctx, layers)?;
        // A layer's stream is at most a half of experts: the staging, pinned for the load's life,
        // holds one stream and no more.
        cfg.staging_slots = cfg.staging_slots.min(half);
        let lane = start_lane(ctx, source, slot_bytes, &cfg)?;
        let mut x = XStream {
            union,
            consts: Vec::new(),
            cfg,
            copy,
            ring,
            rows,
            lane,
            used,
            issued: 0,
            cur: vec![None; layers],
            excl: vec![Vec::new(); layers],
            groups: vec![Group::default(); layers],
            left: Vec::new(),
            left_at: vec![None; layers],
            open: false,
            tail: Tail::default(),
            rank: Vec::new(),
            lane_b_per_us: 0.0,
            probed_b_per_us: 0.0,
            lane_source: Source::Stored,
            card,
            set: None,
            report: XReport::default(),
            landed,
            land_n: vec![0; layers],
        };
        // The first pass reads the paged experts from the drive, as the tier's copies do;
        // the held experts' first reads can fault their pages in, so their rate is the
        // second pass's, as every later copy of them runs.
        let [_, paged] = x.probe()?;
        let [held, _] = x.probe()?;
        x.probed_b_per_us = (held.0 + paged.0) as f64 / (held.1 + paged.1);
        let key = runtime::costs::lane_key(
            &costs::device_key(ctx)?,
            &x.source().union_tag()?,
            x.staging_slots(),
            x.cfg.fill_threads,
            x.probe_set()
                .iter()
                .map(|&(l, id)| (x.source().part_bytes(l), x.source().paged(l, id))),
        );
        let store = costs::Store::shared();
        let mut rates = [0.0; 2];
        for (rate, (name, (bytes, us))) in rates
            .iter_mut()
            .zip([("held", held), ("paged-direct", paged)])
        {
            if bytes == 0 {
                continue;
            }
            let lane = format!("{key} lane={name}");
            let (v, src) = store.get_or(&lane, &["b_per_us"], || {
                Ok::<_, GpuError>(vec![bytes as f64 / us])
            })?;
            costs::check_range(&lane, &["b_per_us"], &v, &["b_per_us"])?;
            *rate = v[0];
            if src != Source::Stored {
                x.lane_source = src;
            }
        }
        let source = Arc::clone(x.source());
        x.lane_b_per_us = lane_rate(
            x.probe_set().iter().map(|&(layer, id)| {
                let bytes: usize = source.part_bytes(layer).iter().sum();
                (bytes as u64, source.paged(layer, id))
            }),
            (rates[0], rates[1]),
        );
        x.consts = (0..layers).map(|l| x.constants_of(l)).collect();
        x.report = x.fresh_report();
        Ok(x)
    }

    /// The lane's probe: the probe's experts streamed into the first half
    /// through the lane, those in host memory and those the tier pages each
    /// timed from their first issue to the copy stream's drain — `(bytes, µs)`
    /// for each, held first; `(0, 0.0)` for a source the probe holds none of.
    /// They land in half 0, ahead of the first stream's copies on the copy
    /// stream, and nothing reads them.
    fn probe(&mut self) -> Result<[(u64, f64); 2], GpuError> {
        const WHAT: &str = "XStream probe";
        let probe = self.probe_set().to_vec();
        let source = Arc::clone(self.source());
        let mut out = [(0u64, 0.0f64); 2];
        for (paged, o) in [false, true].into_iter().zip(&mut out) {
            let t0 = Instant::now();
            for (i, &(layer, id)) in probe.iter().enumerate() {
                if source.paged(layer, id) != paged {
                    continue;
                }
                self.wait_backlog()?;
                o.0 += self.copy_expert(layer, id, 0, i)?;
            }
            drain_within(&self.copy, self.cfg.deadline, WHAT)?;
            self.refuse_failure(WHAT)?;
            o.1 = t0.elapsed().as_secs_f64() * 1e6;
        }
        if out.iter().all(|&(b, _)| b == 0) || out.iter().any(|&(b, us)| b > 0 && us <= 0.0) {
            return Err(GpuError::protocol(WHAT, "a probe that copied nothing"));
        }
        Ok(out)
    }

    /// The probe's experts: `cfg.probe`'s, at most a half's slots of them.
    fn probe_set(&self) -> &[(usize, u32)] {
        let n = self.cfg.probe.len().min(self.ring.half);
        &self.cfg.probe[..n]
    }

    /// The rule's constants of layer `layer` at the lane's rate: its costs
    /// ([`XStream::costs_at`]) with no unit's burst share and no model's card
    /// tail — a load knows neither — for the paths that want the row itself.
    /// The paths that know a unit's counts set its share through
    /// [`xsplit::union_burst_share`] before they run the rule.
    fn constants_of(&self, layer: usize) -> Option<Constants> {
        let parts = self.source().part_bytes(layer);
        if parts.is_empty() {
            return None;
        }
        let expert_b: u64 = parts.iter().map(|&b| b as u64).sum();
        let c = self.costs_at(expert_b);
        Some(Constants {
            lane_b_per_us: self.lane_b_per_us,
            host_us_per_col: c.host_us_per_col,
            host_us_fixed: c.host_us_fixed,
            card_us_fixed: c.card_us_fixed,
            card_us_per_col: c.card_us_per_col,
            union_burst_share: 0.0,
            card_tail_us: 0.0,
            expert_b,
            experts: self.cfg.experts,
            top_k: self.cfg.shape.top_k,
        })
    }

    /// The costs of a layer whose expert holds `expert_b` bytes: a gate's set
    /// ones, else the host union's measured ones (its listing the expert's
    /// floor) and the card's priced from the device's rates and the model's
    /// shape ([`costs::card_costs`]).
    fn costs_at(&self, expert_b: u64) -> Costs {
        if let Some(c) = self.set {
            return c;
        }
        let u = self.union;
        let (card_us_fixed, card_us_per_col) =
            costs::card_costs(self.card, self.cfg.shape, expert_b);
        Costs {
            host_us_per_col: u.per_col_us,
            host_us_fixed: u.listing_us,
            card_us_fixed,
            card_us_per_col,
        }
    }

    /// The costs the rule prices the first streaming layer at, and where they
    /// came from: `set` (a gate's), or the lane's source word; for the load
    /// line.
    #[must_use]
    pub fn priced(&self) -> Option<(Costs, &'static str)> {
        let k = self.consts.iter().flatten().next()?;
        let word = if self.set.is_some() {
            "set"
        } else {
            self.lane_source.word()
        };
        let costs = Costs {
            host_us_per_col: k.host_us_per_col,
            host_us_fixed: k.host_us_fixed,
            card_us_fixed: k.card_us_fixed,
            card_us_per_col: k.card_us_per_col,
        };
        Some((costs, word))
    }

    fn source(&self) -> &Arc<dyn SwapSource> {
        match &self.lane {
            Lane::Pinned { shared, .. } => &shared.source,
            Lane::Pageable { source } => source,
        }
    }

    fn fresh_report(&self) -> XReport {
        XReport {
            half_slots: self.ring.half,
            staging_slots: match &self.lane {
                Lane::Pinned { shared, .. } => shared.slots,
                Lane::Pageable { .. } => 0,
            },
            lane_b_per_us: self.probed_b_per_us,
            ..XReport::default()
        }
    }

    /// The ring's slots a half.
    #[must_use]
    pub fn half_slots(&self) -> usize {
        self.ring.half
    }

    /// The card bytes of the ring's two halves, in all its parts.
    #[must_use]
    pub fn ring_bytes(&self) -> u64 {
        self.ring.parts.iter().map(|p| p.num_bytes() as u64).sum()
    }

    /// The pinned staging's slots; 0 when the lane copies pageable bytes.
    #[must_use]
    pub fn staging_slots(&self) -> usize {
        self.fresh_report().staging_slots
    }

    /// The lane's rate the rule prices every copy at [B/µs] ([`lane_rate`]).
    #[must_use]
    pub fn lane_b_per_us(&self) -> f64 {
        self.lane_b_per_us
    }

    /// The lane's rate the load's probe measured [B/µs]: the stored rate
    /// the rule prices at is the first load's measurement of the same
    /// sources.
    #[must_use]
    pub fn probed_b_per_us(&self) -> f64 {
        self.probed_b_per_us
    }

    /// Layer `layer`'s constants of the rule; `None` for a layer with no
    /// stage stack.
    #[must_use]
    pub fn constants(&self, layer: usize) -> Option<Constants> {
        self.consts.get(layer).copied().flatten()
    }

    /// Set the rule's costs in place of the priced ones (a gate's): every
    /// layer's constants follow at the lane's priced rate. Refused by name
    /// while a call is open.
    pub fn set_costs(&mut self, costs: Costs) -> Result<(), GpuError> {
        if self.open {
            return Err(GpuError::state(
                "XStream::set_costs",
                "no call open (XStream::end_call)",
            ));
        }
        self.set = Some(costs);
        self.consts = (0..self.consts.len())
            .map(|l| self.constants_of(l))
            .collect();
        Ok(())
    }

    /// The least unit width any layer can stream at ([`xsplit::walk_gate`]:
    /// a unit narrower than it streams nothing whatever its counts); `None`
    /// with no layer that streams.
    #[must_use]
    pub fn m_min(&self) -> Option<u64> {
        self.consts
            .iter()
            .flatten()
            .map(|k| u64::from(xsplit::walk_gate(k)))
            .min()
    }

    /// Open a call: its report starts over. Every unit's layers stream
    /// through [`XStream::layer`] and [`XStream::read`].
    pub fn begin_call(&mut self) {
        self.report = self.fresh_report();
        self.cur.fill(None);
        for e in &mut self.excl {
            e.clear();
        }
        self.groups.fill(Group::default());
        self.left.clear();
        self.left_at.fill(None);
        self.open = true;
    }

    /// Layer `unit.layer` of the unit `unit` (the batch walk's key of the
    /// layer's serve) of `cols` columns: `counts` one count per
    /// router expert (the unit's routed picks; under a walk's shared pick
    /// the first unit's at the walk's width, [`XLayer`]), `host` the layer's host
    /// experts after the pick (any order), `admitted` the pick's admits,
    /// `stage` the layer's stage map row (a card place, else [`HOST`]) and
    /// `n_card` the stage stacks' experts. The rule's set
    /// ([`xsplit::stream_tail`], the pick's admits ahead on the lane) cut at
    /// the half streams: the half's rows written, the copies issued onto the
    /// copy stream behind the half's last reader, a batch event recorded
    /// after each batch's last copy ([`land_batch_size`]) — the engine stream
    /// waits for none of them here; the layer's card route waits each batch
    /// before the GEMM batch over its slots. What `engine` takes here is the
    /// copy of the half's rows, ahead of that route. A layer that streams nothing issues nothing.
    /// Refused by name: a layer with no stage stack, a layer streaming twice
    /// before its read, a stream into a half another layer's open stream
    /// still holds, a staging failure, and the rule's own refusals.
    #[allow(
        clippy::too_many_arguments,
        reason = "the unit, its width and counts, the host set, the pick, the stage row and the engine stream (rust-quality R8)"
    )]
    pub fn layer(
        &mut self,
        // The stream of the layer's card routes, which wait each batch before
        // the GEMM batch over its slots (`XStream::wait_layer` for the
        // wholesale form).
        engine: &CudaStream,
        unit: BatchKey,
        cols: usize,
        counts: &[u32],
        (host, admitted): (&[u32], usize),
        (stage, n_card): (&[u32], usize),
    ) -> Result<XLayer, GpuError> {
        const WHAT: &str = "XStream::layer";
        let t0 = Instant::now();
        let layer = unit.layer;
        self.refuse_failure(WHAT)?;
        if !self.open {
            return Err(GpuError::protocol(
                WHAT,
                format!("layer {layer} streams outside a call (XStream::begin_call)"),
            ));
        }
        let mut k = self
            .constants(layer)
            .ok_or_else(|| GpuError::shape(WHAT, format!("layer {layer} holds no stage stack")))?;
        if self.cur.get(layer).is_none_or(Option::is_some) {
            return Err(GpuError::protocol(
                WHAT,
                format!("layer {layer} streams again before its stream's read"),
            ));
        }
        if stage.len() != self.cfg.experts {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a stage row of {} words for {} experts",
                    stage.len(),
                    self.cfg.experts
                ),
            ));
        }
        self.groups[layer] = Group::of(unit);
        self.excl[layer].clear();
        // The unit's own share over the host set the pick left: the counts
        // the union still serves, the experts it still lists. The rule's
        // every copy below prices at the beside-union rate this gives.
        let host_routed = host.iter().filter(|&&id| counts[id as usize] > 0).count();
        let host_cols: u64 = host.iter().map(|&id| u64::from(counts[id as usize])).sum();
        k.union_burst_share = xsplit::union_burst_share(host_cols, host_routed as u64, &k);
        xsplit::stream_tail(counts, host, admitted as u64, &k, &mut self.tail)
            .map_err(|e| GpuError::shape(WHAT, format!("layer {layer}: {e}")))?;
        let tail = self.tail.stream.len();
        let take = tail.min(self.ring.half);
        self.rank.clear();
        self.rank.extend_from_slice(&self.tail.stream[..take]);
        // Upload RAM-ready experts (host segment or filled NVMe arena slots)
        // ahead of disk-backed experts so the first landing batches finish at
        // PCIe speed and overlap their card GEMMs with direct disk reads.
        let source = Arc::clone(self.source());
        order_resident_first(&mut self.rank, |id| source.fast_stage(layer, id));
        let host_columns = self.tail.host_columns
            + self.tail.stream[take..]
                .iter()
                .map(|&id| u64::from(counts[id as usize]))
                .sum::<u64>();
        let mut out = XLayer {
            layer,
            cols,
            host: host_routed,
            tail,
            streamed: take,
            host_columns,
            ..XLayer::default()
        };
        if take > 0 {
            let half = (self.issued % HALVES as u64) as usize;
            if let Some(held) = self
                .cur
                .iter()
                .position(|b| b.as_ref().is_some_and(|b| b.half == half))
            {
                let g = &self.groups[held];
                return Err(GpuError::protocol(
                    WHAT,
                    format!(
                        "layer {layer} streams into half {half}, which layer {held}'s stream \
                         still holds (read by {} of its {} units)",
                        g.reads,
                        g.units.len()
                    ),
                ));
            }
            let batches = self.write_rows(half, stage, n_card)?;
            // Behind the half's last readers, whose card routes were all
            // enqueued when the half was let go (the refusal above), and
            // ahead of this layer's.
            let at = half * HALF_ROWS;
            (self.rows).publish(engine, at..at + LAND_ROW + batches, at)?;
            self.land_n[layer] = batches;
            let (bytes, backlog) = self.issue(layer, half)?;
            self.issued += 1;
            self.cur[layer] = Some(Batch { half, n: take });
            let ex = &mut self.excl[layer];
            ex.extend_from_slice(&self.rank);
            ex.sort_unstable();
            out.bytes = bytes;
            out.backlog_us = backlog;
        }
        out.issue_us = micros(t0);
        let r = &mut self.report;
        r.layers += usize::from(take > 0);
        r.streamed += take;
        r.bytes += out.bytes;
        r.issue_us += out.issue_us;
        r.backlog_us += out.backlog_us;
        self.left_at[layer] = Some(self.left.len());
        self.left.push(0);
        Ok(out)
    }

    /// The half's rows for the ranked stream in `self.rank`: the ring row
    /// (slot `i` for the `i`-th, [`HOST`] for every other expert), the union
    /// row (`stage`, with `n_card + i` for the `i`-th), and a row a landing
    /// batch, the ring row's places of the batch's own ranks alone. How many
    /// batches those are.
    fn write_rows(&mut self, half: usize, stage: &[u32], n_card: usize) -> Result<usize, GpuError> {
        let e = self.cfg.experts;
        let base = u32::try_from(n_card)
            .ok()
            .filter(|_| n_card + self.rank.len() < HOST as usize)
            .ok_or_else(|| {
                GpuError::shape(
                    "XStream rows",
                    format!(
                        "{n_card} stage places and {} streamed past u32",
                        self.rank.len()
                    ),
                )
            })?;
        let per = land_batch_size(self.rank.len());
        let batches = self.rank.len().div_ceil(per);
        let at = half * HALF_ROWS;
        // SAFETY: the copy of this half's rows before ran ahead of the card
        // routes of the stream two back, which the engine stream ran before
        // the download of a later layer the host has already waited for (the
        // caller's count).
        let rows = unsafe { self.rows.rows_mut(at..at + LAND_ROW + batches)? };
        let (ring, rest) = rows.split_at_mut(e);
        let (union, land) = rest.split_at_mut(e);
        ring.fill(HOST);
        union.copy_from_slice(stage);
        land.fill(HOST);
        for (i, &id) in self.rank.iter().enumerate() {
            let (batch, id) = (i / per, id as usize);
            let i = u32::try_from(i).expect("a half's slots fit u32");
            ring[id] = i;
            union[id] = base + i;
            land[batch * e + id] = i;
        }
        Ok(batches)
    }

    /// Issue the ranked stream in `self.rank` of layer `layer` into half
    /// `half`: the copy stream waits for the half's last reader, each
    /// expert's copies follow, and the batch an expert's copy closes records
    /// its event after it ([`land_batch_size`]) — the engine stream's waits
    /// are the card route's, a batch a GEMM batch. The bytes copied and the
    /// host microseconds spent waiting for the staging backlog.
    fn issue(&mut self, layer: usize, half: usize) -> Result<(u64, u64), GpuError> {
        self.copy.wait(&self.used[half])?;
        let rank = std::mem::take(&mut self.rank);
        let mut bytes = 0u64;
        let mut backlog = 0u64;
        let per = land_batch_size(rank.len());
        let r = (|| {
            for (i, &id) in rank.iter().enumerate() {
                let t = Instant::now();
                self.wait_backlog()?;
                backlog += micros(t);
                bytes += self.copy_expert(layer, id, half, i)?;
                if (i + 1) % per == 0 || i + 1 == rank.len() {
                    self.landed.of(layer, i / per).record(&self.copy)?;
                }
            }
            Ok::<(), GpuError>(())
        })();
        self.rank = rank;
        r?;
        Ok((bytes, backlog))
    }

    /// Wait, within the deadline, until the fill threads have taken in all
    /// but a staging ring's worth of the jobs issued: the copy stream never
    /// holds more copies behind unstaged jobs than the ring has slots.
    fn wait_backlog(&self) -> Result<(), GpuError> {
        let Lane::Pinned { shared, jobs, .. } = &self.lane else {
            return Ok(());
        };
        let (issued, bound) = (*jobs, shared.slots as u64);
        let fits = || issued - shared.served.load(Ordering::Acquire) < bound;
        match shared.wait_until(fits, "the fill threads taking in the staging backlog")? {
            true => Ok(()),
            false => Err(GpuError::protocol(
                "XStream lane",
                "the fill threads have stopped",
            )),
        }
    }

    /// Expert `id` of layer `layer` into slot `i` of half `half`, part by
    /// part, on the copy stream; the bytes.
    fn copy_expert(
        &mut self,
        layer: usize,
        id: u32,
        half: usize,
        i: usize,
    ) -> Result<u64, GpuError> {
        const WHAT: &str = "XStream copy";
        let source = Arc::clone(self.source());
        let parts = source.part_bytes(layer);
        if parts.len() != self.ring.widest.len() || i >= self.ring.half {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "layer {layer}: {} parts into slot {i} of a half of {}",
                    parts.len(),
                    self.ring.half
                ),
            ));
        }
        let dst: Vec<sys::CUdeviceptr> = parts
            .iter()
            .enumerate()
            .map(|(p, &len)| self.ring.at(half, p, i, len))
            .collect();
        let copy = Arc::clone(&self.copy);
        match &mut self.lane {
            Lane::Pinned {
                shared, tx, jobs, ..
            } => {
                let n = *jobs;
                let slot = (n % shared.slots as u64) as usize;
                let ticket = u32::try_from(n / shared.slots as u64 + 1)
                    .map_err(|_| GpuError::protocol(WHAT, "the staging tickets passed u32"))?;
                tx.as_ref()
                    .and_then(|tx| {
                        tx.send(Job {
                            layer,
                            id,
                            slot,
                            ticket,
                        })
                        .ok()
                    })
                    .ok_or_else(|| GpuError::protocol(WHAT, "the fill threads have stopped"))?;
                *jobs += 1;
                let staged = shared.words.dev_at(2 * slot * WORD_STRIDE);
                // SAFETY: slot `slot`'s staged word lies in the words (sized
                // for `shared.slots` slots), which stay allocated until the
                // copy stream has drained (the drop drains it, or leaks them).
                unsafe {
                    mem_batch(
                        &copy,
                        &mut [op_wait_geq(staged, ticket)],
                        "xstream: wait for staging",
                    )?;
                }
                let mut at = slot * shared.slot_bytes;
                for (&len, &d) in parts.iter().zip(&dst) {
                    // SAFETY: the staging span [at, at + len) lies inside the
                    // slot (the parts sum to at most a slot's bytes, which
                    // `XStream::new` sized from every layer) and the page
                    // stays allocated until the copy stream has drained (the
                    // drop drains it, or leaks the page); `d` is a ring slot's
                    // part, `len` bytes inside the ring (`DeviceRing::at`).
                    let rc = unsafe {
                        sys::cuMemcpyHtoDAsync_v2(
                            d,
                            shared.staging.host_at(at).cast_const().cast(),
                            len,
                            copy.cu_stream(),
                        )
                    };
                    cu(rc, "cuMemcpyHtoDAsync_v2 (xstream slot)")?;
                    at += len;
                }
                let drained = shared.words.dev_at((2 * slot + 1) * WORD_STRIDE);
                // SAFETY: slot `slot`'s drained word lies in the words, which
                // stay allocated until the copy stream has drained, as above.
                unsafe {
                    mem_batch(
                        &copy,
                        &mut [op_write(drained, ticket)],
                        "xstream: staging drained",
                    )?;
                }
            }
            Lane::Pageable { .. } => {
                source.open_read(layer, id)?;
                let copied = (|| {
                    for (p, (&len, &d)) in parts.iter().zip(&dst).enumerate() {
                        let piece = source.source(layer, id, p)?;
                        if piece.bytes.len() != len || piece.transform != Transform::Identity {
                            return Err(GpuError::shape(
                                WHAT,
                                format!(
                                    "layer {layer} expert {id} part {p}: {} source bytes ({:?}) \
                                     for a part of {len}; the pageable lane copies a part as \
                                     its source holds it, a transformed part stages through the \
                                     pinned lane",
                                    piece.bytes.len(),
                                    piece.transform
                                ),
                            ));
                        }
                        // SAFETY: the open read keeps the source's bytes
                        // unchanged until the copy stream drains below;
                        // `d` holds this part's `len` bytes inside the ring.
                        let rc = unsafe {
                            sys::cuMemcpyHtoDAsync_v2(
                                d,
                                piece.bytes.as_ptr().cast(),
                                len,
                                copy.cu_stream(),
                            )
                        };
                        cu(rc, "cuMemcpyHtoDAsync_v2 (xstream slot, pageable)")?;
                    }
                    Ok(())
                })();
                // A failed part can follow copies already in flight.
                if let Err(e) = drain_within(&copy, self.cfg.deadline, WHAT) {
                    // The read stays open and its owner alive while DMA may
                    // still reach the source, including a reused arena slot.
                    std::mem::forget(source);
                    return Err(e);
                }
                let released = source.release_read(layer, id);
                copied.and(released)?;
            }
        }
        Ok(parts.iter().map(|&b| b as u64).sum())
    }

    /// Hold every fill thread `d` before it stages a job, so the lane runs
    /// behind the engine stream: a gate's seam (the landed clause of
    /// `gate_xstream`), never set on a serving path. Nothing on a pageable
    /// lane.
    #[doc(hidden)]
    pub fn delay_lane(&self, d: Duration) {
        if let Lane::Pinned { shared, .. } = &self.lane {
            let us = u64::try_from(d.as_micros()).unwrap_or(u64::MAX);
            shared.delay_us.store(us, Ordering::Release);
        }
    }

    /// Layer `layer`'s stream as its card route reads it; `None` when the
    /// layer streams nothing in the open unit.
    #[must_use]
    pub fn ring_layer(&self, layer: usize) -> Option<RingLayer> {
        let b = self.cur.get(layer)?.as_ref()?;
        let parts = self.source().part_bytes(layer);
        let mut at = [0; MAX_PARTS];
        for (p, a) in at.iter_mut().enumerate().take(self.ring.widest.len()) {
            *a = self
                .ring
                .at(b.half, p, 0, parts.get(p).copied().unwrap_or(0));
        }
        Some(RingLayer {
            n: b.n,
            half_slots: self.ring.half,
            ring_map: self.rows.card_at(b.half * HALF_ROWS),
            union_map: self.rows.card_at(b.half * HALF_ROWS + 1),
            card_map: None,
            parts: at,
            planes: self.ring.widest.len() / PARTS,
            batches: (0..self.land_n.get(layer).copied().unwrap_or(0))
                .map(|batch| LandBatch {
                    map: (self.rows).card_at(b.half * HALF_ROWS + LAND_ROW + batch),
                    event: Some(self.landed.of(layer, batch)),
                })
                .collect(),
        })
    }

    /// The engine stream `engine` waits for every batch of layer `layer`'s
    /// stream — the contract the layer's card route honours batch by batch,
    /// for a caller that reads the ring wholesale. Nothing for a layer that
    /// streamed nothing.
    pub fn wait_layer(&self, engine: &CudaStream, layer: usize) -> Result<(), GpuError> {
        for b in 0..self.land_n.get(layer).copied().unwrap_or(0) {
            engine.wait(&self.landed.of(layer, b))?;
        }
        Ok(())
    }

    /// Unit `unit` joins layer `layer`'s stream, made by the layer's
    /// [`XStream::layer`] for another unit of the same walk: its serve leaves
    /// out the same streamed experts ([`XStream::excluded`]), and the stream
    /// stays open until the unit's card route has read it too
    /// ([`XStream::read`]). A walk whose units share one pick a layer joins
    /// each later unit right after the layer's [`XStream::layer`], before any
    /// card route reads. Refused by name: outside a call, a unit of another
    /// layer than `layer`, a layer outside the stream's, a layer no unit
    /// streams in this call, a unit already in the group, and a layer whose
    /// stream a card route has read already.
    pub fn share(&mut self, layer: usize, unit: BatchKey) -> Result<(), GpuError> {
        const WHAT: &str = "XStream::share";
        if !self.open {
            return Err(GpuError::protocol(
                WHAT,
                format!("layer {layer} shared outside a call (XStream::begin_call)"),
            ));
        }
        if unit.layer != layer {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "unit {unit:?} of layer {} shared into layer {layer}",
                    unit.layer
                ),
            ));
        }
        let group = self
            .groups
            .get_mut(layer)
            .ok_or_else(|| GpuError::shape(WHAT, format!("layer {layer} outside the stream's")))?;
        group
            .join(unit)
            .map_err(|why| GpuError::protocol(WHAT, format!("layer {layer}: {why}")))
    }

    /// The streamed experts of `unit`'s layer, ascending: the host serve of
    /// that unit leaves them out. Empty for a unit outside the layer's last
    /// stream's group ([`XStream::layer`], [`XStream::share`]), when that
    /// unit streams nothing, and outside a call.
    #[must_use]
    pub fn excluded(&self, unit: BatchKey) -> &[u32] {
        if !self.open || !self.groups.get(unit.layer).is_some_and(|g| g.holds(unit)) {
            return &[];
        }
        self.excl.get(unit.layer).map_or(&[], Vec::as_slice)
    }

    /// The serve of `unit` left `slots` slots out ([`XStream::excluded`]):
    /// they add to the streamed columns of its layer's last stream in the
    /// open call. Refused by name: slots left out by a unit no stream of the
    /// open call groups, which no exclusion set lists experts for.
    pub fn left_out(&mut self, unit: BatchKey, slots: u64) -> Result<(), GpuError> {
        if slots == 0 {
            return Ok(());
        }
        let grouped = self.open && self.groups.get(unit.layer).is_some_and(|g| g.holds(unit));
        let at = self.left_at.get(unit.layer).copied().flatten();
        match at.filter(|_| grouped).and_then(|i| self.left.get_mut(i)) {
            Some(n) => {
                *n += slots;
                Ok(())
            }
            None => Err(GpuError::protocol(
                "XStream::left_out",
                format!(
                    "{slots} slots left out by {unit:?}, which no stream of the open call groups"
                ),
            )),
        }
    }

    /// The open or last call's streamed columns, one a stream in the order
    /// [`XStream::layer`] made them: the slots its group's serves left out.
    #[must_use]
    pub fn left_columns(&self) -> &[u64] {
        &self.left
    }

    /// One unit's card route of layer `layer` has run on the engine stream
    /// `engine`: the layer's stream has had its last read once every unit of
    /// its group has called this — one call a unit, in the order the units'
    /// card routes were enqueued. At the group's last unit the half's read
    /// event is recorded on `engine`, which the half's next stream waits for,
    /// and the layer's stream closes (its ring view is gone); before it the
    /// stream stays open for the units still to read, and the half stays
    /// held. The exclusion set stands for the units' serves either way.
    /// Nothing for a layer that streamed nothing.
    pub fn read(&mut self, layer: usize, engine: &CudaStream) -> Result<(), GpuError> {
        let Some(Some(b)) = self.cur.get(layer) else {
            return Ok(());
        };
        let half = b.half;
        if !self.groups[layer].read() {
            return Ok(());
        }
        self.cur[layer] = None;
        self.used[half].record(engine)?;
        Ok(())
    }

    /// End the call: a staging failure is refused by name, every layer's
    /// stream must have been read by every unit of its group; the call's
    /// report.
    pub fn end_call(&mut self) -> Result<XReport, GpuError> {
        const WHAT: &str = "XStream::end_call";
        let t0 = Instant::now();
        self.open = false;
        let unread = self.cur.iter().position(Option::is_some).map(|l| {
            let g = &self.groups[l];
            (l, g.reads, g.units.len())
        });
        for e in &mut self.excl {
            e.clear();
        }
        self.groups.fill(Group::default());
        self.refuse_failure(WHAT)?;
        if let Some((l, reads, units)) = unread {
            self.cur.iter_mut().for_each(|c| *c = None);
            let detail = match reads {
                0 => format!("layer {l}'s stream had no read before the call's end"),
                _ => format!(
                    "layer {l}'s stream was read by {reads} of its {units} units before the \
                     call's end"
                ),
            };
            return Err(GpuError::protocol(WHAT, detail));
        }
        let fresh = self.fresh_report();
        let mut r = std::mem::replace(&mut self.report, fresh);
        r.end_us = micros(t0);
        Ok(r)
    }

    /// A staging failure recorded by a fill thread, refused by name as
    /// `what`.
    fn refuse_failure(&self, what: &'static str) -> Result<(), GpuError> {
        let Lane::Pinned { shared, .. } = &self.lane else {
            return Ok(());
        };
        let f = shared
            .failed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match f.as_ref() {
            Some(e) => Err(GpuError::protocol(what, e.clone())),
            None => Ok(()),
        }
    }
}

/// Stable-partition `rank` so experts ready in host memory (`is_fast`) precede
/// experts that must be read from the drive, preserving hottest-first order
/// within each group. Evaluates `is_fast` once per id so a concurrent arena
/// fill or eviction cannot make the partition inconsistent.
fn order_resident_first(rank: &mut Vec<u32>, mut is_fast: impl FnMut(u32) -> bool) {
    let mut slow = Vec::new();
    let mut write = 0usize;
    for read in 0..rank.len() {
        let id = rank[read];
        if is_fast(id) {
            rank[write] = id;
            write += 1;
        } else {
            slow.push(id);
        }
    }
    rank.truncate(write);
    rank.extend_from_slice(&slow);
}

impl Drop for XStream {
    fn drop(&mut self) {
        if let Lane::Pinned {
            shared,
            tx,
            threads,
            jobs,
        } = &mut self.lane
        {
            shared.stop.store(true, Ordering::Release);
            *tx = None;
            for t in threads.drain(..) {
                let _ = t.join();
            }
            // Every copy still waiting on a staging word goes through, the
            // ones whose job a stopped fill thread never published among
            // them: the bytes it copies land in a half no reader is left for.
            shared.release_waits(*jobs);
        }
        if let Err(e) = poll_drained(&self.copy, self.cfg.deadline) {
            let why = match e {
                Drain::Driver(e) => Some(e.to_string()),
                Drain::Exit(_) => None,
                Drain::Late(w) => Some(format!("still running after {w:?}")),
            };
            // The process's exit takes the ring and the staging with it.
            if let Some(why) = why {
                eprintln!(
                    "XStream drop: the copy stream did not drain ({why}); the ring and the \
                     staging are leaked"
                );
            }
            std::mem::forget(std::mem::take(&mut self.ring.parts));
            if let Lane::Pinned { shared, .. } = &self.lane {
                std::mem::forget(Arc::clone(shared));
            }
        }
    }
}

/// Whole microseconds since `t0`, saturated.
fn micros(t0: Instant) -> u64 {
    u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX)
}

/// The card's free and total bytes now.
fn card_mem(ctx: &Arc<CudaContext>) -> Result<(u64, u64), GpuError> {
    ctx.bind_to_thread()?;
    let (free, total) = crate::current_mem_info()?;
    Ok((free as u64, total as u64))
}

/// [`super::drain_within`] for the lane's waits.
fn drain_within(
    stream: &CudaStream,
    deadline: Duration,
    what: &'static str,
) -> Result<(), GpuError> {
    super::drain_within(stream, deadline, what)
}

/// The lane over `source`: pinned staging of `cfg.staging_slots` slots of
/// `slot_bytes` (halved down to four slots while the pin is refused) with
/// `cfg.fill_threads` fill threads on the pool's first workers' SMT
/// siblings, else the source's pageable bytes.
fn start_lane(
    ctx: &Arc<CudaContext>,
    source: Arc<dyn SwapSource>,
    slot_bytes: usize,
    cfg: &XCfg,
) -> Result<Lane, GpuError> {
    let mut slots = cfg.staging_slots.max(1);
    let staging = loop {
        match MappedHost::new(ctx, slots * slot_bytes, "cuMemHostAlloc (xstream staging)") {
            Ok(page) => break Some(page),
            Err(_) if slots > 4 => slots /= 2,
            Err(_) => break None,
        }
    };
    let Some(staging) = staging else {
        return Ok(Lane::Pageable { source });
    };
    let shared = Arc::new(LaneShared {
        source,
        staging,
        slot_bytes,
        slots,
        words: MappedHost::new(
            ctx,
            2 * slots * WORD_STRIDE,
            "cuMemHostAlloc (xstream words)",
        )?,
        deadline: cfg.deadline,
        delay_us: AtomicU64::new(0),
        served: AtomicU64::new(0),
        stop: AtomicBool::new(false),
        failed: Mutex::new(None),
    });
    let (tx, rx) = mpsc::channel::<Job>();
    let rx = Arc::new(Mutex::new(rx));
    let mut threads = Vec::with_capacity(cfg.fill_threads);
    for t in 0..cfg.fill_threads.max(1) {
        let place = match threads::built().and_then(|p| p.worker_cpu(t)) {
            Some(c) => threads::helper::Placement::Sibling(c),
            None => threads::helper::Placement::Float,
        };
        let (for_thread, jobs) = (Arc::clone(&shared), Arc::clone(&rx));
        let spawned = threads::helper::spawn_helper("xstream-fill", place, move || {
            for_thread.run(&jobs);
        });
        match spawned {
            Ok((h, _)) => threads.push(h),
            Err(e) => {
                shared.stop.store(true, Ordering::Release);
                drop(tx);
                for h in threads {
                    let _ = h.join();
                }
                return Err(GpuError::plan("XStream::new: a fill thread", e));
            }
        }
    }
    Ok(Lane::Pinned {
        shared,
        tx: Some(tx),
        threads,
        jobs: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unsupported uniform layouts have a named refusal the unset rule can admit; invalid
    /// sizes remain errors. Both words and NVFP4 planes keep their supported layouts.
    #[test]
    fn a_layout_refusal_is_distinct_from_invalid_parts() {
        for count in [PARTS, MAX_PARTS] {
            let parts = vec![4; count];
            check_parts(0, &parts, 0).expect("the first supported layout");
            check_parts(1, &parts, count).expect("the same layout on another layer");
        }
        for (count, previous) in [(5, 0), (7, 0), (PARTS, MAX_PARTS), (MAX_PARTS, PARTS)] {
            let e = check_parts(2, &vec![4; count], previous)
                .expect_err("mixed matrix forms need a different ring layout");
            assert!(
                matches!(
                    e,
                    GpuError::Shape {
                        what: XSTREAM_FORM,
                        ..
                    }
                ),
                "{e}"
            );
        }
        for count in [PARTS, 7, MAX_PARTS] {
            for bad in [0, 6] {
                let mut parts = vec![4; count];
                parts[0] = bad;
                let e = check_parts(2, &parts, 0).expect_err("a part must hold whole words");
                assert!(
                    matches!(
                        e,
                        GpuError::Shape {
                            what: "XStream::new",
                            ..
                        }
                    ),
                    "invalid bytes must propagate even for a mixed layout: {e}"
                );
            }
        }
    }

    struct ReusedSource {
        bytes: MappedHost,
        fail_part: std::sync::atomic::AtomicUsize,
    }

    impl SwapSource for ReusedSource {
        fn union_tag(&self) -> Result<String, GpuError> {
            Ok(format!("reused-u32 parts={:?}", self.part_bytes(0)))
        }

        fn part_bytes(&self, _layer: usize) -> &[usize] {
            &[4; PARTS]
        }
        fn source(
            &self,
            _layer: usize,
            _id: u32,
            part: usize,
        ) -> Result<super::super::swap::Piece<'_>, GpuError> {
            if self.fail_part.load(Ordering::Acquire) == part {
                return Err(GpuError::state("test source", "part refused"));
            }
            // SAFETY: the pinned allocation holds four initialized bytes;
            // the source's read protects them until release_read.
            let bytes = unsafe { std::slice::from_raw_parts(self.bytes.host_at(0), 4) };
            Ok(super::super::swap::Piece {
                bytes,
                transform: Transform::Identity,
                with: &[],
            })
        }
        fn release_read(&self, _layer: usize, _id: u32) -> Result<(), GpuError> {
            self.bytes
                .atomic_u32(0)
                .unwrap()
                .store(0x22222222, Ordering::Release);
            Ok(())
        }
        fn dest(
            &self,
            _layer: usize,
            _part: usize,
            _slot: u32,
        ) -> Result<sys::CUdeviceptr, GpuError> {
            Err(GpuError::state(
                "test source",
                "the ring owns its destination",
            ))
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

    #[test]
    #[ignore = "needs a CUDA device; just gate-gpu-lib runs it"]
    fn hw_held_a_fallback_copy_keeps_its_source_until_it_lands() {
        use crate::checkpoint::hold::Hold;
        let (ctx, stream) = crate::capsync::fresh_stream(0).unwrap();
        let source = Arc::new(ReusedSource {
            bytes: MappedHost::new(&ctx, 4, "test source").unwrap(),
            fail_part: std::sync::atomic::AtomicUsize::new(usize::MAX),
        });
        let shape = ExpertShape {
            hidden: 1,
            ff: 1,
            top_k: 1,
            units: 1,
        };
        let mut cfg = XCfg::new(shape, 1, Duration::from_secs(3), None);
        cfg.union = Some(UnionCosts {
            call_us: 1.0,
            listing_us: 1.0,
            per_col_us: 1.0,
            split_us: 1.0,
        });
        cfg.keep_free = 0;
        cfg.max_half = 1;
        cfg.min_half = 1;
        cfg.staging_slots = 1;
        cfg.fill_threads = 1;
        cfg.probe.push((0, 0));
        let mut x = XStream::new(&ctx, &stream, source.clone(), 1, cfg).unwrap();
        let lane = std::mem::replace(
            &mut x.lane,
            Lane::Pageable {
                source: source.clone(),
            },
        );
        if let Lane::Pinned { tx, threads, .. } = lane {
            drop(tx);
            for thread in threads {
                thread.join().unwrap();
            }
        }
        for fail_part in [usize::MAX, 1] {
            source.fail_part.store(fail_part, Ordering::Release);
            source
                .bytes
                .atomic_u32(0)
                .unwrap()
                .store(0x11111111, Ordering::Release);
            let hold = Hold::on(&x.copy).unwrap();
            let opener = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(100));
                drop(hold);
            });
            let result = x.copy_expert(0, 0, 0, 0);
            opener.join().unwrap();
            drain_within(&x.copy, x.cfg.deadline, "test copy").unwrap();
            assert_eq!(result.is_err(), fail_part != usize::MAX);
            let got = x.ring.parts[0].to_host_vec(&x.copy).unwrap();
            assert_eq!(
                got[0], 0x11111111,
                "the destination keeps the source's original bytes"
            );
            assert_eq!(
                source.bytes.atomic_u32(0).unwrap().load(Ordering::Acquire),
                0x22222222
            );
        }
    }

    /// Unit `set` of layer 3 in a block of four-row units.
    fn unit_key(set: usize) -> BatchKey {
        BatchKey {
            layer: 3,
            set,
            at: 4 * set,
            u: 4 * set + 4,
        }
    }

    /// A group takes the units that join it and closes at the last unit's
    /// read: the first of two reads leaves the stream open, the second ends
    /// it, and a unit outside the group is not in it (mutants: a join that
    /// adds no unit, a read that closes at the first).
    #[test]
    fn a_group_closes_at_its_last_units_read() {
        let mut g = Group::of(unit_key(0));
        assert!(g.holds(unit_key(0)) && !g.holds(unit_key(1)));
        g.join(unit_key(1)).expect("a second unit joins");
        assert!(g.holds(unit_key(0)) && g.holds(unit_key(1)));
        assert!(!g.holds(unit_key(2)));
        assert!(!g.read(), "one of two units has read");
        assert!(g.read(), "the group's last unit's read closes the stream");
    }

    /// The lane's rate is the probe's bytes over the time their copies take
    /// at each expert's source rate: a held probe prices at the held rate, a
    /// paged one at the paged rate, a mixed one between them weighted by
    /// bytes, and no bytes at 0 (mutants: a paged expert priced at the held
    /// rate; the mix weighted by count, not bytes).
    #[test]
    fn the_lane_prices_each_copy_at_its_sources_rate() {
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b;
        let b = 3_072_000u64;
        let (held, paged) = (20_000.0, 3_000.0);
        assert!(close(lane_rate([(b, false); 3], (held, paged)), held));
        assert!(close(lane_rate([(b, true); 3], (held, paged)), paged));
        let us = 3.0 * b as f64 / paged + b as f64 / held;
        assert!(close(
            lane_rate([(3 * b, true), (b, false)], (held, paged)),
            4.0 * b as f64 / us
        ));
        assert_eq!(lane_rate([], (held, paged)).to_bits(), 0.0f64.to_bits());
    }

    /// A unit alone is today's stream: its one read closes it.
    #[test]
    fn a_group_of_one_closes_at_its_read() {
        let mut g = Group::of(unit_key(0));
        assert!(g.read());
    }

    /// A join is refused by name when no unit streams the layer, when a card
    /// route has read the stream already (the size of the group would grow
    /// under a read that already closed it), and for a unit already in it.
    #[test]
    fn a_join_is_refused_by_its_reason() {
        let mut none = Group::default();
        assert_eq!(
            none.join(unit_key(1)),
            Err("no unit streams it in this call")
        );
        let mut g = Group::of(unit_key(0));
        assert_eq!(
            g.join(unit_key(0)),
            Err("that unit is in its group already")
        );
        g.read();
        assert_eq!(
            g.join(unit_key(1)),
            Err("a card route has read its stream already")
        );
        assert!(!g.holds(unit_key(1)));
    }

    /// Resident-first ordering places RAM-ready experts ahead of disk-backed
    /// experts while preserving hottest-first rank order within each group and
    /// querying each id exactly once.
    #[test]
    fn order_resident_first_preserves_rank_and_queries_once() {
        let mut mixed = vec![10, 4, 7, 2, 9, 1];
        let mut seen = Vec::new();
        super::order_resident_first(&mut mixed, |id| {
            seen.push(id);
            id % 2 == 0
        });
        assert_eq!(
            mixed,
            [10, 4, 2, 7, 9, 1],
            "RAM-ready experts move ahead while keeping relative rank within each group"
        );
        assert_eq!(
            seen,
            [10, 4, 7, 2, 9, 1],
            "each id is queried exactly once so concurrent arena changes stay consistent"
        );

        let mut all_fast = vec![5, 3, 1];
        super::order_resident_first(&mut all_fast, |_| true);
        assert_eq!(
            all_fast,
            [5, 3, 1],
            "all-resident stream keeps original rank order unchanged"
        );

        let mut all_slow = vec![5, 3, 1];
        super::order_resident_first(&mut all_slow, |_| false);
        assert_eq!(
            all_slow,
            [5, 3, 1],
            "all-disk stream keeps original rank order unchanged"
        );

        let mut empty: Vec<u32> = Vec::new();
        super::order_resident_first(&mut empty, |_| true);
        assert!(empty.is_empty(), "empty stream stays empty");
    }
}
