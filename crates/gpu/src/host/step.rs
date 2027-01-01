//! The step port: the handoff inside the captured chain. The card side is
//! the [`Boundary`] — the handoff region the router's launches write, the
//! host-mapped page ([`PageLayout`]) and the sum the combine reads — and the
//! host side is [`StepPort`], which serves each go in go order: waits for it
//! with the whole pool spinning on the generation word, checks the handoff's
//! sequence number and layer, has the model's host computation write the sum
//! into the page and adds one to the row's counter.

use super::arena_leg::ArenaLeg;
use super::nvtier::CardHold;
use super::page::{HandoffLayout, MAX_ROWS, PageLayout, Word};
use super::route_trace::RouteTrace;
use super::slots::{MAX_TIERS, Slot, SlotMap};
use super::{Health, HostExperts, Refusal, nanos, non_finite, unknown_id};
use crate::GpuError;
use crate::graph::{Aside, MappedHost, capturing, op_add, op_barrier_sys, op_wait_geq, op_write};
use crate::kquant::sel::ARENA_PARTS;
use crate::tensor::WindowMut;
use crate::words::{WordOps, WordSide};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, sys};
use model::ops::DEFER_MAX_COLS;
use model::{Tensor2, Tensor2View};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// What the counter is set to when a service fails: every wait still pending
/// in the stream passes, so a failed step drains instead of hanging.
pub const RELEASE: u32 = 1 << 30;

/// How long a service waits for its go before it gives up and releases the
/// stream.
pub(super) const GO_DEADLINE: Duration = Duration::from_secs(10);

/// Spins between two clock reads while waiting for a go.
const DEADLINE_POLL: u32 = 1 << 12;

/// The name every step service's errors and refusals carry.
pub(super) const SERVE: &str = "Hybrid::serve";

/// Where a step service tells its host tier what the picks it read named
/// ([`StepPort::serve_one`]), for the tiers the host itself serves: a tier
/// on a node is sent the layer only when a pick named one of its slots.
pub(super) enum NodePoint {
    /// The service read its picks, before its host experts run: the moment
    /// to send the node the layer, so its service overlaps the host's own.
    Picks,
    /// The service signalled the card: the moment a skipped layer's unit
    /// reaches the tier's counter, once the tier is caught up.
    Signaled,
}

/// A step service's node hook ([`StepPort::serve_one`]): told each
/// [`NodePoint`] with the count of the service's picks that named each
/// tier's slots.
pub(super) type NodeHook<'a> = dyn FnMut(NodePoint, &[u64; MAX_TIERS]) -> Result<(), GpuError> + 'a;

/// Flag word `w` of the page, as an atomic.
pub(super) fn word(page: &MappedHost, w: Word) -> &AtomicU32 {
    page.atomic_u32(w.offset())
        .expect("every flag word lies in the page's first PAYLOAD_OFF bytes")
}

/// Word `i` of the handoff image of `words` words at byte `at` of the page;
/// `None` past it.
fn payload_word(page: &MappedHost, at: usize, i: usize, words: usize) -> Option<u32> {
    if i >= words {
        return None;
    }
    // SAFETY: i < words, and an image's `words` words start at a word-aligned
    // `at` inside the page (`PageLayout` lays the images out, `Boundary::new`
    // sizes the page by it). The write that filled them finished before the
    // go the caller acquired, and none writes them again before the caller's
    // signal.
    Some(unsafe { page.host_at(at + 4 * i).cast::<u32>().read_volatile() })
}

/// Copy `dst.len()` f32 of the image of `words` words at byte `at` of the
/// page from word `from` into `dst`; `false` when the span passes the image.
fn payload_f32_into(
    page: &MappedHost,
    at: usize,
    from: usize,
    words: usize,
    dst: &mut [f32],
) -> bool {
    if from.checked_add(dst.len()).is_none_or(|end| end > words) {
        return false;
    }
    // SAFETY: the span is inside the image (checked above), which is
    // f32-aligned at `at` + 4·from; `dst` is a distinct host slice. Ordered
    // after the go as in `payload_word`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            page.host_at(at + 4 * from).cast::<f32>(),
            dst.as_mut_ptr(),
            dst.len(),
        );
    }
    true
}

/// Whether every operation enqueued on `stream` has finished, without
/// waiting for any.
pub(super) fn stream_idle(stream: &CudaStream) -> Result<bool, GpuError> {
    // SAFETY: the stream is live; the call only queries it.
    let rc = unsafe { sys::cuStreamQuery(stream.cu_stream()) };
    if rc == sys::cudaError_enum_CUDA_ERROR_NOT_READY {
        return Ok(false);
    }
    crate::graph::cu(rc, "cuStreamQuery")?;
    Ok(true)
}

/// Serial-number order on a wrapping u32: `a` comes strictly before `b`.
fn before(a: u32, b: u32) -> bool {
    a != b && b.wrapping_sub(a) < 1 << 31
}

// --------------------------------------------------------------- boundary

/// The shapes a boundary is cut for.
#[derive(Clone, Copy, Debug)]
pub struct BoundaryShape {
    /// The model width: the normed activation, the host sum.
    pub hidden: usize,
    /// Routed slots per token.
    pub n_used: usize,
}

/// One row's part of the host-mapped page: its handoff image and the host
/// sum its combine reads, with their windows.
pub(crate) struct RowPage {
    /// Byte offsets of the image and of the sum in the page.
    image_off: usize,
    hsum_off: usize,
    image: WindowMut<'static, u32>,
    /// The row's host experts' weighted sum, read in place through the
    /// mapping.
    pub(crate) hsum: WindowMut<'static, f32>,
}

/// The card side of the boundary, allocated once at load (decision 4 of
/// docs/gpu-design.md: a captured graph bakes every address in): the handoff
/// region the router's launches write, the host-mapped page, and the sum the
/// combine reads.
///
/// A boundary of several rows lets that many tokens' handoffs be in flight
/// at once, served in go order: each row has its own counter, layer word,
/// image and sum in the page; the region, the generation and the sequence
/// are shared — the region's readers of one row finish on the stream before
/// the next row's norm writes it, and the other two count every row's goes
/// in one order, the order the host serves them in.
pub struct Boundary {
    /// The card leg over the NVMe tier's arena, when the load attached one
    /// ([`super::HostTier::attach_arena_leg`]): each row's wait is followed
    /// by its launches. First, so its windows into the page go before it.
    pub(crate) arena: Option<ArenaLeg>,
    /// Windows into `region` — what the norm and the router write in place
    /// of the MoE arena's own buffers on a hybrid layer.
    pub(crate) normed: WindowMut<'static, f32>,
    pub(crate) ids: WindowMut<'static, u32>,
    pub(crate) weights: WindowMut<'static, f32>,
    /// The region's sequence word: what a chain's own launch copies into a
    /// row's image in place of the copy node ([`Boundary::handoff_target`]).
    seq: WindowMut<'static, u32>,
    /// Per row, its image and sum in the page; never empty. A one-row
    /// chain reads row 0's sum as `pages[0].hsum`.
    pub(crate) pages: Vec<RowPage>,
    /// `shared expert + hsum`: the combine's shared-expert input.
    pub(crate) sum: DeviceBuffer<f32>,
    pub(super) region: DeviceBuffer<u32>,
    pub(super) page: MappedHost,
    pub(super) layout: PageLayout,
    /// How the stage card adds to the page's words: the go's and the
    /// wait's, and a tier page's beside them ([`super::word_ops`]).
    words: WordOps,
    /// Where a go and its wait run beside the card's work between them ([`GO_BESIDE`]), or why this load has no such
    /// path: they run on the chain's stream, the go ahead of that work and the wait behind it.
    aside: Result<Aside, &'static str>,
    /// The chain being enqueued takes `aside` ([`Boundary::beside`]).
    beside: bool,
    /// The last go of that chain did; `false` ahead of its first.
    went_beside: AtomicBool,
}

/// The lever of [`Boundary::beside`].
const GO_BESIDE: &str = "BLOOMERY_GO_BESIDE";

/// [`Boundary`]'s `aside` as [`GO_BESIDE`] asks: unset, on where the card adds to the page's words by memory operations
/// (`words`), and off where kernels do or the card shares the host's memory: the go and the wait would take the experts'
/// place on the card or in that memory, and no such card was measured.
fn aside(ctx: &Arc<CudaContext>, words: &WordOps) -> Result<Result<Aside, &'static str>, GpuError> {
    let measured =
        words.side() == WordSide::Memop && !crate::raw_device_integrated(ctx.cu_device())?;
    match super::page_hint::parse_flag(GO_BESIDE, std::env::var(GO_BESIDE), measured) {
        true => Aside::new(ctx).map(Ok),
        false if measured => Ok(Err("BLOOMERY_GO_BESIDE is 0")),
        false => Ok(Err(
            "off on an integrated card, and where kernels add to the page's words",
        )),
    }
}

/// What a chain's own handoff launch reads and writes
/// ([`Boundary::handoff_target`]).
pub struct HandoffTarget<'a> {
    /// The activation the norm wrote into the region, `hidden` f32.
    pub x: &'a DeviceBuffer<f32>,
    /// The region's sequence word: the image carries it as it stands before
    /// the go adds one.
    pub seq: &'a DeviceBuffer<u32>,
    /// The handoff's image in the host-mapped page, `layout.x + hidden`
    /// words; the launch writes every field of it.
    pub image: &'a mut DeviceBuffer<u32>,
    pub layout: HandoffLayout,
}

impl Boundary {
    /// Allocate the region, the page and the sum for `shape`. One row.
    /// Load-time only.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &CudaStream,
        shape: BoundaryShape,
    ) -> Result<Boundary, GpuError> {
        Boundary::with_rows(ctx, stream, shape, 1)
    }

    /// [`Boundary::new`] with `rows` rows (1..=[`super::page::MAX_ROWS`]) of
    /// one column, laid out by [`PageLayout`]: row 0's image and sum sit where
    /// a one-row boundary has them, the other rows' images after it and every
    /// sum after the images, each at a 256-byte boundary. A shape the page
    /// cannot carry is refused by the bound it breaks. Load-time only.
    pub fn with_rows(
        ctx: &Arc<CudaContext>,
        stream: &CudaStream,
        shape: BoundaryShape,
        rows: usize,
    ) -> Result<Boundary, GpuError> {
        Boundary::with_cols(ctx, stream, shape, rows, 1)
    }

    /// [`Boundary::with_rows`] with `cols` columns a row
    /// (1..=`DEFER_MAX_COLS`): a row's image carries up to `cols` columns'
    /// routing and activations, its sum `cols` columns, and the activation
    /// window the norm writes is `cols · hidden` wide. A one-column chain
    /// uses column 0 of it. Load-time only.
    pub fn with_cols(
        ctx: &Arc<CudaContext>,
        stream: &CudaStream,
        shape: BoundaryShape,
        rows: usize,
        cols: usize,
    ) -> Result<Boundary, GpuError> {
        let what = "Boundary::new";
        let layout = PageLayout::new(rows, cols, shape.hidden, shape.n_used)
            .map_err(|e| GpuError::shape(what, e.to_string()))?;
        let bytes = layout
            .bytes()
            .ok_or_else(|| GpuError::shape(what, "the page's size passes usize"))?;
        let h = layout.handoff();
        let words = layout.image_words();
        let word_ops = super::word_ops(ctx, stream)?;
        let region = DeviceBuffer::<u32>::zeroed(stream, words)?;
        let page = MappedHost::new(ctx, bytes, "cuMemHostAlloc (hybrid page)")?;
        let base = region.cu_deviceptr();
        // SAFETY: the ids span is n_used words at `h.ids`, inside the region's
        // `words` words (`PageLayout` keeps the fields apart and before the
        // activation); `region` moves into the boundary beside the window (a
        // move of the handle, not of the allocation), where it outlives it
        // and is never reallocated.
        let ids = unsafe { WindowMut::<u32>::from_raw(base + 4 * h.ids as u64, h.n_used, ctx) };
        // SAFETY: as above, for the weights' n_used words at `h.weights`.
        let weights =
            unsafe { WindowMut::<f32>::from_raw(base + 4 * h.weights as u64, h.n_used, ctx) };
        // SAFETY: as above, for the activation's `cols · hidden` words at
        // `h.x`, the region's tail.
        let normed =
            unsafe { WindowMut::<f32>::from_raw(base + 4 * h.x as u64, layout.hsum_len(), ctx) };
        // SAFETY: as for the ids, for the sequence's one word at `h.seq`.
        let seq = unsafe { WindowMut::<u32>::from_raw(base + 4 * h.seq as u64, 1, ctx) };
        let pages = (0..rows)
            .map(|r| {
                let (image_off, hsum_off) = layout
                    .image_off(r)
                    .zip(layout.hsum_off(r))
                    .ok_or_else(|| GpuError::shape(what, format!("row {r} of the page")))?;
                // SAFETY: row r's image — `words` words from a 256-aligned
                // offset — and its sum — `cols · hidden` f32 from a 256-aligned
                // offset — lie inside the page (sized by the layout past the
                // last sum), apart from each other and from every other
                // row's; the page moves into the boundary beside the windows
                // and is freed only when the boundary drops.
                let (image, hsum) = unsafe {
                    (
                        WindowMut::<u32>::from_raw(page.dev_at(image_off), words, ctx),
                        WindowMut::<f32>::from_raw(page.dev_at(hsum_off), layout.hsum_len(), ctx),
                    )
                };
                Ok(RowPage {
                    image_off,
                    hsum_off,
                    image,
                    hsum,
                })
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        Ok(Boundary {
            arena: None,
            normed,
            ids,
            weights,
            seq,
            pages,
            sum: {
                #[cfg(test)]
                crate::tensor::allocation_failure("Boundary::sum")?;
                DeviceBuffer::<f32>::zeroed(stream, h.hidden)?
            },
            region,
            page,
            layout,
            aside: aside(ctx, &word_ops)?,
            words: word_ops,
            beside: false,
            went_beside: AtomicBool::new(false),
        })
    }

    /// Whether the chain enqueued from here on runs each go and its wait on a path of their own beside the card's work
    /// between them (`BLOOMERY_GO_BESIDE`): that work then starts behind the handoff instead of behind the go, and the
    /// layer's sum starts behind the later of the two instead of behind a wait that follows both. `may` is the chain's
    /// own say: a capture, with one go in flight, whose wait is met before the next handoff reads the sequence word the
    /// go adds to, and every wait enqueued by [`Boundary::enqueue_back_of`].
    ///
    /// An eager chain never does: its host answers a wait only once the chain has enqueued the layer's end, so one that
    /// failed before that would leave a wait on the card that nobody answers.
    fn beside(&mut self, may: bool) {
        self.beside = may && self.aside.is_ok();
        *self.went_beside.get_mut() = false;
        if let Ok(a) = &self.aside {
            a.clear();
        }
    }

    /// How the stage card adds to the page's words.
    pub(crate) fn words(&self) -> &WordOps {
        &self.words
    }

    /// Rows the boundary carries.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.pages.len()
    }

    /// The host-mapped page.
    pub(crate) fn page(&self) -> &MappedHost {
        &self.page
    }

    /// Row `row`'s image and sum byte offsets in the page.
    pub(crate) fn row_offsets(&self, row: usize) -> Result<(usize, usize), GpuError> {
        let p = self.page_of(row, "Boundary::row_offsets")?;
        Ok((p.image_off, p.hsum_off))
    }

    /// The page's layout.
    #[must_use]
    pub fn layout(&self) -> PageLayout {
        self.layout
    }

    /// Row `row`'s part of the page; a row the boundary does not carry is
    /// refused.
    fn page_of(&self, row: usize, what: &'static str) -> Result<&RowPage, GpuError> {
        self.pages.get(row).ok_or_else(|| {
            GpuError::shape(
                what,
                format!("row {row} of a boundary of {} rows", self.pages.len()),
            )
        })
    }

    /// The handoff's activations, `cols · hidden` f32 (a one-column chain
    /// uses the first `hidden`): what the norm writes on a hybrid layer and
    /// the host reads.
    #[must_use]
    pub fn normed(&self) -> &DeviceBuffer<f32> {
        &self.normed
    }

    /// The handoff's activation, for the norm to write.
    pub fn normed_mut(&mut self) -> &mut DeviceBuffer<f32> {
        &mut self.normed
    }

    /// The host experts' weighted sums, `cols · hidden` f32 in the
    /// host-mapped page: what a combine reads in place after the layer's
    /// wait. Row 0's.
    #[must_use]
    pub fn hsum(&self) -> &DeviceBuffer<f32> {
        &self.pages[0].hsum
    }

    /// Row `row`'s host sum ([`Boundary::hsum`]).
    pub fn hsum_of(&self, row: usize) -> Result<&DeviceBuffer<f32>, GpuError> {
        Ok(&self.page_of(row, "Boundary::hsum_of")?.hsum)
    }

    /// What a chain's own launch writes the handoff through, in place of the
    /// copy node: the activation the norm wrote into the region, the region's
    /// sequence word, and the handoff's image in the host-mapped page with its
    /// layout. The launch copies the sequence word, the routing and the
    /// activation into the image; [`Boundary::enqueue_go`] follows it. Row
    /// 0's image.
    pub fn handoff_target(&mut self) -> HandoffTarget<'_> {
        self.handoff_target_of(0)
            .expect("every boundary carries row 0")
    }

    /// [`Boundary::handoff_target`] into row `row`'s image.
    pub fn handoff_target_of(&mut self, row: usize) -> Result<HandoffTarget<'_>, GpuError> {
        let rows = self.pages.len();
        let page = self.pages.get_mut(row).ok_or_else(|| {
            GpuError::shape(
                "Boundary::handoff_target_of",
                format!("row {row} of a boundary of {rows} rows"),
            )
        })?;
        Ok(HandoffTarget {
            x: &self.normed,
            seq: &self.seq,
            image: &mut page.image,
            layout: self.layout.handoff(),
        })
    }

    /// Bytes the handoff's copy node moves.
    pub(crate) fn handoff_bytes(&self) -> usize {
        4 * self.layout.image_words()
    }

    /// Device bytes the boundary holds: the region, the sum and the arena
    /// leg's device buffers. The page and the leg's mapped tables are host memory.
    pub fn device_bytes(&self) -> usize {
        self.region.num_bytes()
            + self.sum.num_bytes()
            + self.arena.as_ref().map_or(0, ArenaLeg::device_bytes)
    }

    /// Enqueue layer `layer`'s handoff: the region's image into row 0's
    /// image (one copy node), then the go batch ([`Boundary::enqueue_go`]),
    /// both on the chain's stream whatever [`Boundary::beside`] says.
    pub(crate) fn enqueue_out(&self, stream: &CudaStream, layer: usize) -> Result<(), GpuError> {
        let what = "Boundary::enqueue_out";
        let layer = u32::try_from(layer).map_err(|_| GpuError::shape(what, "layer passes u32"))?;
        let bytes = self.handoff_bytes();
        let image_off = self.page_of(0, what)?.image_off;
        // SAFETY: the page holds the region's image of `bytes` bytes at row
        // 0's image offset (the layout sizes it so); both allocations live as
        // long as the boundary, which outlives every graph that captured this
        // copy.
        let rc = unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                self.page.host_at(image_off).cast(),
                self.region.cu_deviceptr(),
                bytes,
                stream.cu_stream(),
            )
        };
        crate::graph::cu(rc, "cuMemcpyDtoHAsync_v2 (hybrid handoff)")?;
        self.went_beside.store(false, Ordering::Relaxed);
        self.go_batch(stream, layer, 0)
    }

    /// Enqueue layer `layer`'s go alone, for a chain whose own launch wrote the
    /// handoff's image ([`Boundary::handoff_target`]): the layer into the page,
    /// a system barrier (it flushes the image and the layer word before the
    /// generation moves), and one added to the generation word and to the
    /// sequence word the next handoff carries. The host serves it once the chain says the layer is enqueued
    /// ([`super::HostTier::layer_enqueued`]). Row 0's go.
    pub fn enqueue_go(&self, stream: &CudaStream, layer: usize) -> Result<(), GpuError> {
        self.enqueue_go_of(stream, layer, 0)
    }

    /// [`Boundary::enqueue_go`] of row `row`: its layer word takes the layer.
    ///
    /// The image is whole in the page before the generation moves, whichever path the go takes, because the launch that
    /// wrote it has ended before any operation of the go starts:
    /// - On the chain's stream that is stream order. Beside it, it is the edge [`Aside::run`] makes from the chain's last
    ///   node, that launch, to the go: "An operation may be scheduled at any time once the nodes on which it depends are
    ///   complete" (CUDA Programming Guide, Graph Structure).
    /// - The go's barrier orders the go's own writes, the layer word ahead of the generation. The driver's header gives a
    ///   stream operation's fence the reach of its stream (`CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER`: "similar semantics
    ///   to `__threadfence_system()` but is scoped to the stream"), so for a go beside the chain's stream nothing here
    ///   leans on it for the image: that go rests on its edge.
    ///
    /// That the writes of a launch that has ended are in host memory for a thread that polls the page is in neither
    /// document: `hw_the_host_reads_the_image_of_its_own_go` shows it on the card it runs on, on both paths.
    pub fn enqueue_go_of(
        &self,
        stream: &CudaStream,
        layer: usize,
        row: usize,
    ) -> Result<(), GpuError> {
        let what = "Boundary::enqueue_go";
        let layer = u32::try_from(layer).map_err(|_| GpuError::shape(what, "layer passes u32"))?;
        self.page_of(row, what)?;
        let aside = self.aside.as_ref().ok().filter(|_| self.beside);
        self.went_beside.store(aside.is_some(), Ordering::Relaxed);
        match aside {
            Some(aside) => aside.run(stream, |s| {
                self.go_batch(s, layer, row)?;
                self.enqueue_wait(s, row)
            }),
            None => self.go_batch(stream, layer, row),
        }
    }

    fn go_batch(&self, stream: &CudaStream, layer: u32, row: usize) -> Result<(), GpuError> {
        let seq = self.region.cu_deviceptr() + 4 * self.layout.handoff().seq as u64;
        // SAFETY: row `row`'s layer word and the generation word lie in the
        // page and the sequence word in the region (the layout places them;
        // the callers checked the row); both allocations live as long as the
        // boundary, which outlives every graph that captured this batch.
        unsafe {
            self.words.batch(
                stream,
                &mut [
                    op_write(self.page.dev_at(Word::Lyr(row).offset()), layer),
                    op_barrier_sys(),
                    op_add(self.page.dev_at(Word::Gen.offset()), 1),
                    op_add(seq, 1),
                ],
                "cuStreamBatchMemOp_v2 (hybrid go)",
            )
        }
    }

    /// Enqueue layer `layer`'s wait: until the counter is at least one, then
    /// minus one; then, when the load attached a card leg over the arena,
    /// its launches for the layer, which add the arena slots' sum to the
    /// row's sum. Row 0's.
    pub fn enqueue_back(&self, stream: &CudaStream, layer: usize) -> Result<(), GpuError> {
        self.enqueue_back_of(stream, 0, layer)
    }

    /// [`Boundary::enqueue_back`] on row `row`'s counter and sum.
    pub fn enqueue_back_of(
        &self,
        stream: &CudaStream,
        row: usize,
        layer: usize,
    ) -> Result<(), GpuError> {
        let met = match &self.aside {
            Ok(aside) => aside.meet(stream)?,
            Err(_) => false,
        };
        if !met {
            self.enqueue_wait(stream, row)?;
        }
        match &self.arena {
            Some(leg) => leg.enqueue(stream, row, layer),
            None => Ok(()),
        }
    }

    /// The wait alone of [`Boundary::enqueue_back_of`].
    fn enqueue_wait(&self, stream: &CudaStream, row: usize) -> Result<(), GpuError> {
        self.page_of(row, "Boundary::enqueue_back")?;
        let cnt = self.page.dev_at(Word::Cnt(row).offset());
        // SAFETY: row `row`'s counter lies in the page (row checked above),
        // which lives as long as the boundary, which outlives every graph
        // that captured this batch.
        unsafe {
            self.words.batch(
                stream,
                &mut [op_wait_geq(cnt, 1), op_add(cnt, u32::MAX)],
                "cuStreamBatchMemOp_v2 (hybrid wait)",
            )
        }
    }

    /// The device addresses a go of row `row` writes: the row's layer word,
    /// the generation and the region's sequence word.
    pub(super) fn go_words(
        &self,
        row: usize,
        what: &'static str,
    ) -> Result<(sys::CUdeviceptr, sys::CUdeviceptr, sys::CUdeviceptr), GpuError> {
        self.page_of(row, what)?;
        Ok((
            self.page.dev_at(Word::Lyr(row).offset()),
            self.page.dev_at(Word::Gen.offset()),
            self.region.cu_deviceptr() + 4 * self.layout.handoff().seq as u64,
        ))
    }

    /// The device address of row `row`'s counter, which a wait takes back.
    pub(super) fn cnt_word(
        &self,
        row: usize,
        what: &'static str,
    ) -> Result<sys::CUdeviceptr, GpuError> {
        self.page_of(row, what)?;
        Ok(self.page.dev_at(Word::Cnt(row).offset()))
    }

    /// The region's sequence word, which every go adds one to.
    pub(super) fn seq_word(&self) -> &DeviceBuffer<u32> {
        &self.seq
    }

    /// Release every wait still pending in the stream, for good: every
    /// row's counter goes far past anything a step subtracts.
    pub(super) fn release(&self) {
        for row in 0..self.pages.len() {
            word(&self.page, Word::Cnt(row)).store(RELEASE, Ordering::Release);
        }
    }

    /// Row 0's host sum as the page holds it now.
    pub(super) fn hsum_copy(&self, what: &'static str) -> Result<Vec<f32>, GpuError> {
        let off = self.page_of(0, what)?.hsum_off;
        self.page
            .f32_copy(off, self.layout.hsum_len())
            .ok_or(GpuError::state(what, "the sum is outside the page"))
    }
}

// ------------------------------------------------------------------ chains

/// A chain the host tier serves: the one-token step, a pass of two or four
/// rows whose rows run one layer apart (row `r`'s go of layer `l` and the
/// next row's of the layer before can both be in flight), one row of `m`
/// columns (2..=`DEFER_MAX_COLS`) — `m` consecutive positions whose layer is
/// served by one go, one union call and one wait — or two rows one layer
/// apart of 1..=[`UNIT_COLS`] columns each, the first row's then the second's
/// ([`Chain::units`]): a pair whose rows are a `Cols` row each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chain {
    Step,
    Pair,
    Quad,
    Cols(usize),
    Units(usize, usize),
}

/// The most columns a row of [`Chain::Units`] carries: a verify's window of
/// [`crate::model::MAX_PASS_ROWS`] positions in two rows.
pub const UNIT_COLS: usize = DEFER_MAX_COLS / 2;

/// Chains with a capture record of their own: the step, the pair, the quad,
/// one per column count up to `DEFER_MAX_COLS` and one per two rows' columns
/// ([`Chain::index`]).
const CHAINS: usize = 3 + DEFER_MAX_COLS + UNIT_COLS * UNIT_COLS;
/// A bit a chain in [`StepPort`]'s `said`.
const _: () = assert!(CHAINS <= u64::BITS as usize);

impl Chain {
    /// The chain's capture record; a `Cols` chain is made only by
    /// [`StepPort::open`], inside `2..=DEFER_MAX_COLS`, and a `Units` chain
    /// is held to [`Chain::units`]' columns by [`StepPort::begin`].
    fn index(self) -> usize {
        match self {
            Chain::Step => 0,
            Chain::Pair => 1,
            Chain::Quad => 2 + DEFER_MAX_COLS,
            Chain::Cols(m) => 1 + m,
            Chain::Units(a, b) => 3 + DEFER_MAX_COLS + (a - 1) * UNIT_COLS + (b - 1),
        }
    }

    /// Goes of the chain that can have landed past the one being served,
    /// plus one: the rows in flight.
    pub(super) fn in_flight(self) -> usize {
        match self {
            Chain::Step | Chain::Cols(_) => 1,
            Chain::Pair | Chain::Units(..) => 2,
            Chain::Quad => 4,
        }
    }

    /// The most columns one go of the chain carries.
    #[must_use]
    pub fn cols(self) -> usize {
        match self {
            Chain::Step | Chain::Pair | Chain::Quad => 1,
            Chain::Cols(m) => m,
            Chain::Units(a, b) => a.max(b),
        }
    }

    /// The columns the go of row `row` carries.
    #[must_use]
    pub fn cols_of(self, row: usize) -> usize {
        match self {
            Chain::Units(a, b) => [a, b][row.min(1)],
            other => other.cols(),
        }
    }

    /// The position row `row`'s column 0 has among the chain's: what a
    /// [`Tally`] numbers its rows by.
    fn first_of(self, row: usize) -> usize {
        match self {
            Chain::Units(a, _) => a * row,
            _ => row,
        }
    }

    /// The chain of two rows one layer apart, of `a` then `b` columns, on a
    /// page of `page_cols` columns a row: 1..=[`UNIT_COLS`] each, the page's
    /// at most; `None` for any other.
    #[must_use]
    pub fn units(a: usize, b: usize, page_cols: usize) -> Option<Chain> {
        let fits = |m: usize| (1..=page_cols.min(UNIT_COLS)).contains(&m);
        (fits(a) && fits(b)).then_some(Chain::Units(a, b))
    }

    /// The chain of a walk of `units` rows of `cols` columns on a page of
    /// `page_cols` columns a row: one row of one column is the step, two the
    /// pair, four the quad, one row of 2..=`page_cols` columns `Cols`;
    /// `None` for any other point.
    #[must_use]
    pub fn of(units: usize, cols: usize, page_cols: usize) -> Option<Chain> {
        match (units, cols) {
            (1, 1) => Some(Chain::Step),
            (2, 1) => Some(Chain::Pair),
            (4, 1) => Some(Chain::Quad),
            (1, m) if (2..=page_cols.min(DEFER_MAX_COLS)).contains(&m) => Some(Chain::Cols(m)),
            _ => None,
        }
    }
}

/// What the step port has done since load. Counted by the decode thread
/// alone; nothing here takes a lock. The fields are [`super::HybridStats`]'s
/// of the same names.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct StepStats {
    pub(super) served: u64,
    pub(super) go_early: u64,
    pub(super) go_early_first: u64,
    pub(super) host_slots: u64,
    /// Routed slots a one-column service left unrun under the top-k cut ([`StepPort::cut`]).
    pub(super) cut_slots: u64,
    pub(super) host_w2: f64,
    pub(super) leg_ns: u64,
    pub(super) parks_in_service: u64,
    pub(super) straggle_ns: u64,
    pub(super) straggle_max_ns: u64,
    pub(super) overlap_slots: u64,
    pub(super) pair_row1_slots: u64,
    pub(super) host_calls: u64,
    pub(super) cols_served: u64,
    pub(super) cols_cols: u64,
    pub(super) gaps: u64,
}

/// The step port: the boundary and the service state of the go/wait
/// protocol — the sequence served, each chain's captured services, the chain
/// being enqueued, a step refusal not yet named, the pair's overlap record —
/// and its counters. A `Cols` chain's service reads every column of its
/// image and calls the host experts once for all of them
/// ([`StepPort::serve_cols`]); the step's and the pair's read one.
pub struct StepPort {
    pub(crate) boundary: Boundary,
    /// A local host tier needs the process-wide pool while this port waits.
    pub(super) parallel_wait: bool,
    /// Raised where the launch that was to bring a service's go failed on its own thread
    /// ([`crate::model::launcher`]): the wait for that go ends. `None` for a port whose replays this thread launches.
    pub(super) launch_failed: Option<Arc<AtomicBool>>,
    /// The host's copy of a handoff's activation — one column, allocated at
    /// load.
    x: Tensor2,
    /// A service's host list, in slot order, with room for the boundary's
    /// `n_used` slots made at load; refilled by each service.
    list: Vec<(u32, f32)>,
    /// A `Cols` service's columns (`cols · hidden`), its host lists
    /// (`n_used` a column, each column's first `lens[j]` its list) and the
    /// lists' slices, with room for the page's columns made at load.
    xs: Vec<f32>,
    lists: Vec<(u32, f32)>,
    lens: Vec<usize>,
    slices: Vec<&'static [(u32, f32)]>,
    /// Services done: the sequence number the next handoff carries.
    pub(super) served: u32,
    /// Per [`Chain`], the (layer, row) services its last capture recorded,
    /// in go order — what a replay of it asks the host to serve.
    captured: [Vec<(usize, usize)>; CHAINS],
    /// Whether the chain being enqueued may run its goes beside the card's work, or why not ([`StepPort::beside`]), and
    /// the chains ([`Chain::index`], a bit each) whose line said so.
    goes: Result<(), &'static str>,
    said: u64,
    /// The chain being enqueued, and whether it is a capture, not an eager
    /// step.
    chain: Chain,
    capturing: bool,
    /// A step service's refusal its step's caller has not yet named.
    pub(super) step_refusal: Option<Refusal>,
    /// Routed slots the last one-column service's handoff sent to each tier
    /// card, by tier: the tiers' hits of that layer, which the host tier
    /// counts.
    pub(super) tier_slots: [u64; MAX_TIERS],
    /// For the row overlap in `stats`: the layer whose host ids row 0 of a
    /// two-row pass served last ([`Chain::Pair`] services only), `None` until
    /// a pair's row 0 is served, and those ids, with room for `n_used` made
    /// at load.
    pair_row0: Option<usize>,
    row0_ids: Vec<u32>,
    pub(super) stats: StepStats,
    /// The top-k cut of a decode step (`BLOOMERY_ROUTE_TOPK`): the first `cut` of a one-column
    /// service's routed slots run, the rest are skipped before they are read or counted (the
    /// card's router weighed them 0, `route_dial`). `None`: every slot, the model's own rule.
    pub(super) cut: Option<usize>,
    /// The route trace, when one is attached: each one-row step's routed
    /// ids, recorded before the service's signal and written after it.
    pub(super) trace: Option<RouteTrace>,
    /// The routed ids each service sees, for the residency rule
    /// ([`super::swap::Tally`]); off without a residency machine.
    pub(super) tally: super::swap::Tally,
    /// The residency machine's staging window, closed only while a service
    /// computes, from its go's landing to its signal ([`Closed`]); `None`
    /// without a machine.
    pub(super) window: Option<Arc<AtomicU32>>,
    /// Each service's wait for its go, from the host's start of the wait to
    /// the go seen (ns): the card's time between the host's last signal and
    /// this layer's go. A ring of [`GAP_RING`] made at load; `stats.gaps`
    /// counts the waits ever written.
    gaps: Vec<u64>,
    /// Per row, the arena ids its last service left to the card leg, pinned
    /// until the row's next go: the card enqueues that go after the leg's
    /// launches, so a go seen means the card has read the slots. None
    /// without a leg.
    holds: [Option<CardHold>; MAX_ROWS],
    /// A service's arena ids for the card leg with their slots, the ids
    /// alone, and their parts' word offsets in the arena, each with room for
    /// `n_used` made at load.
    card: Vec<(usize, u32)>,
    card_ids: Vec<u32>,
    card_offs: Vec<[u64; ARENA_PARTS]>,
    /// Each layer's routed ids of the last step, in rank order: the
    /// engine's own routing, read back by a gate that holds it against a
    /// reference engine's. Empty for a layer the host leg did not serve.
    ids: Vec<Vec<u32>>,
}

/// Go waits the ring keeps ([`StepPort::gap_summary`]).
pub const GAP_RING: usize = 4096;

/// The go waits of a span of services ([`StepPort::gap_summary`]), ns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GapSummary {
    pub n: u64,
    pub min_ns: u64,
    /// The lower median.
    pub p50_ns: u64,
    pub max_ns: u64,
}

/// The summary of waits `from..to` of a ring of `ring.len()` that has had
/// `written` waits written in turn, or why not.
fn gap_span(ring: &[u64], written: u64, from: u64, to: u64) -> Result<GapSummary, String> {
    let len = ring.len() as u64;
    if from > to || to > written {
        return Err(format!("services {from}..{to} of {written} written"));
    }
    if written - from > len {
        return Err(format!(
            "services {from}..{to}: the ring of {len} holds the last {len} of {written}"
        ));
    }
    let n = to - from;
    if n == 0 {
        return Ok(GapSummary::default());
    }
    let at = |k: u64| ring[usize::try_from(k % len).unwrap_or(0)];
    let mut out = GapSummary {
        n,
        min_ns: u64::MAX,
        ..GapSummary::default()
    };
    for k in from..to {
        out.min_ns = out.min_ns.min(at(k));
        out.max_ns = out.max_ns.max(at(k));
    }
    // The lower median by counting: the value with at most (n-1)/2 below it
    // and more than (n-1)/2 at or below it.
    let half = (n - 1) / 2;
    for k in from..to {
        let v = at(k);
        let (mut below, mut upto) = (0u64, 0u64);
        for j in from..to {
            below += u64::from(at(j) < v);
            upto += u64::from(at(j) <= v);
        }
        if below <= half && upto > half {
            out.p50_ns = v;
            break;
        }
    }
    Ok(out)
}

impl StepPort {
    /// The port over `boundary`, for chains of up to `layers` hybrid layers.
    /// Load-time only.
    pub fn new(boundary: Boundary, layers: usize) -> StepPort {
        let h = boundary.layout.handoff();
        let cols = boundary.layout.cols();
        StepPort {
            boundary,
            parallel_wait: true,
            launch_failed: None,
            x: Tensor2::zeros(h.hidden, 1),
            list: Vec::with_capacity(h.n_used),
            xs: if cols > 1 {
                vec![0.0; cols * h.hidden]
            } else {
                Vec::new()
            },
            lists: vec![(0, 0.0); if cols > 1 { cols * h.n_used } else { 0 }],
            lens: vec![0; if cols > 1 { cols } else { 0 }],
            slices: Vec::with_capacity(if cols > 1 { cols } else { 0 }),
            served: 0,
            captured: std::array::from_fn(|i| match i {
                0 => Vec::with_capacity(layers),
                1 => Vec::with_capacity(Chain::Pair.in_flight() * layers),
                i if i == Chain::Quad.index() => {
                    Vec::with_capacity(Chain::Quad.in_flight() * layers)
                }
                i if i <= cols + 1 => Vec::with_capacity(layers),
                _ => Vec::new(),
            }),
            goes: Ok(()),
            said: 0,
            chain: Chain::Step,
            capturing: false,
            step_refusal: None,
            tier_slots: [0; MAX_TIERS],
            pair_row0: None,
            row0_ids: Vec::with_capacity(h.n_used),
            stats: StepStats::default(),
            cut: None,
            trace: None,
            tally: super::swap::Tally::off(),
            window: None,
            gaps: vec![0; GAP_RING],
            holds: std::array::from_fn(|_| None),
            card: Vec::with_capacity(h.n_used),
            card_ids: Vec::with_capacity(h.n_used),
            card_offs: Vec::with_capacity(h.n_used),
            ids: (0..layers).map(|_| Vec::with_capacity(h.n_used)).collect(),
        }
    }

    /// Each layer's routed ids of the last step, in rank order.
    pub(super) fn ids(&self) -> &[Vec<u32>] {
        &self.ids
    }

    /// Let go of every row's card hold. Only where the card has read every
    /// slot a hold covers (the stream has run past every step): a prompt's
    /// batch service, a reset's rest, a settle on an idle stream.
    pub(super) fn release_holds(&mut self) {
        for h in &mut self.holds {
            *h = None;
        }
    }

    /// The go waits of services `from..to` (`stats.gaps` counts), with no
    /// allocation; refused by name when the ring no longer holds them all
    /// or the span runs past the waits written. An empty span is `n = 0`.
    pub(super) fn gap_summary(&self, from: u64, to: u64) -> Result<GapSummary, GpuError> {
        gap_span(&self.gaps, self.stats.gaps, from, to)
            .map_err(|detail| GpuError::shape("StepPort::gap_summary", detail))
    }

    /// The boundary the chain enqueues its handoffs and waits on.
    #[must_use]
    pub fn boundary(&self) -> &Boundary {
        &self.boundary
    }

    /// Open `chain` on `stream`; a pair needs a boundary of two rows, a
    /// quad of four.
    pub(super) fn begin(&mut self, stream: &CudaStream, chain: Chain) -> Result<(), GpuError> {
        let what = "Hybrid::begin_chain";
        if let Chain::Cols(m) = chain
            && Chain::of(1, m, self.boundary.layout.cols()) != Some(chain)
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "a chain of {m} columns on a page of {} columns a row",
                    self.boundary.layout.cols()
                ),
            ));
        }
        if let Chain::Units(a, b) = chain
            && Chain::units(a, b, self.boundary.layout.cols()).is_none()
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "two rows of {a} and {b} columns on a page of {} columns a row: a row of the \
                     chain carries 1..={UNIT_COLS}",
                    self.boundary.layout.cols()
                ),
            ));
        }
        if chain.in_flight() > self.boundary.rows() {
            return Err(GpuError::shape(
                what,
                format!(
                    "a {chain:?} chain on a boundary of {} rows",
                    self.boundary.rows()
                ),
            ));
        }
        self.chain = chain;
        for ids in &mut self.ids {
            ids.clear();
        }
        self.capturing = capturing(stream)?;
        if self.capturing {
            self.captured[chain.index()].clear();
        }
        Ok(())
    }

    /// Open the chain of a walk of `units` rows of `cols` columns on
    /// `stream` ([`Chain::of`] over the page's columns); any other point is
    /// refused by name.
    pub(super) fn open(
        &mut self,
        stream: &CudaStream,
        units: usize,
        cols: usize,
    ) -> Result<(), GpuError> {
        let page_cols = self.boundary.layout.cols();
        let chain = Chain::of(units, cols, page_cols).ok_or_else(|| {
            GpuError::shape(
                "Hybrid::begin_chain",
                format!(
                    "{units} rows of {cols} columns: the step port serves one row, {} or {} rows \
                     of one column, or one row of 2..={} columns (the page's)",
                    Chain::Pair.in_flight(),
                    Chain::Quad.in_flight(),
                    page_cols.min(DEFER_MAX_COLS)
                ),
            )
        })?;
        self.begin(stream, chain)
    }

    /// Whether the replays of `chain` run each go and its wait beside the card's work between them
    /// ([`Boundary::beside`]), or why not; `tiers` on a load with an expert tier.
    pub(super) fn beside(&self, chain: Chain, tiers: bool) -> Result<(), &'static str> {
        match &self.boundary.aside {
            Err(why) => Err(why),
            Ok(_) if tiers => Err("an expert tier's page waits on that path"),
            Ok(_) if chain.in_flight() > 1 => Err("more than one go in flight"),
            Ok(_) => Ok(()),
        }
    }

    /// The chain [`StepPort::begin`] or [`StepPort::open`] opened runs its goes as [`StepPort::beside`] says, an eager
    /// one on its stream. Once per opened chain, before its first go.
    pub(super) fn open_goes(&mut self, tiers: bool) {
        self.goes = self.beside(self.chain, tiers);
        self.boundary.beside(self.capturing && self.goes.is_ok());
    }

    /// Whether the chain being enqueued is a capture; if so, note that
    /// `(layer, row)` is enqueued, which a replay then asks the host for.
    /// A chain's first capture with a service says where its goes run, read off the go just enqueued.
    pub(super) fn note(&mut self, layer: usize, row: usize) -> bool {
        if self.capturing {
            let (chain, at) = (self.chain, self.chain.index());
            if self.said >> at & 1 == 0 {
                self.said |= 1 << at;
                let why = match self.goes {
                    _ if self.boundary.went_beside.load(Ordering::Relaxed) => None,
                    Ok(()) => Some("the chain's handoff is a copy and its go follows that there"),
                    Err(why) => Some(why),
                };
                match why {
                    None => eprintln!("host goes of {chain:?}: beside the card's experts"),
                    Some(why) => eprintln!("host goes of {chain:?}: on the card's path ({why})"),
                }
            }
            self.captured[at].push((layer, row));
        }
        self.capturing
    }

    /// Whether the chain being enqueued is a capture.
    pub(super) fn is_capturing(&self) -> bool {
        self.capturing
    }

    /// The chain being enqueued.
    pub(super) fn chain(&self) -> Chain {
        self.chain
    }

    /// The `i`-th service `chain`'s last capture recorded; `None` past them.
    pub(super) fn captured(&self, chain: Chain, i: usize) -> Option<(usize, usize)> {
        self.captured.get(chain.index())?.get(i).copied()
    }

    /// Back to a fresh port's relation after a refusal's reset: `served` at
    /// the card's generation, no refusal to name, no pair record.
    pub(super) fn rest_at(&mut self, generation: u32) {
        self.served = generation;
        self.step_refusal = None;
        self.pair_row0 = None;
        self.release_holds();
    }

    /// Whether the replay's launch failed with none of its goes landed past the services done.
    pub(super) fn launch_lost(&self) -> bool {
        let failed = |w: &Arc<AtomicBool>| w.load(Ordering::Acquire);
        self.launch_failed.as_ref().is_some_and(failed)
            && word(&self.boundary.page, Word::Gen).load(Ordering::Acquire) == self.served
    }

    /// Wait for the go of layer `layer` of row `row` in `chain` and check
    /// it: the go landed in time and no later go is past the rows in
    /// flight, the handoff carries the sequence the host is at, the row's
    /// layer word is `layer`. Returns the row's image and sum offsets, the
    /// service's start and the pool's parks at its wait.
    fn take_go(
        &mut self,
        layer: usize,
        row: usize,
        opens_replay: bool,
        chain: Chain,
    ) -> Result<Go, GpuError> {
        let what = SERVE;
        let entered = Instant::now();
        let (image_off, hsum_off) = {
            let p = self.boundary.page_of(row, what)?;
            (p.image_off, p.hsum_off)
        };
        let want = self.served.wrapping_add(1);
        let generation = word(&self.boundary.page, Word::Gen);
        let first = generation.load(Ordering::Acquire);
        let early = !before(first, want);
        let parks = threads::pool().stats().worker_parks;
        let (seen, straggle) = if early {
            (first, 0)
        } else {
            wait_go(
                generation,
                want,
                entered,
                entered + GO_DEADLINE,
                self.launch_failed.as_deref(),
                self.parallel_wait,
            )
        };
        let gap = nanos(entered.elapsed());
        let closed = Closed::close(self.window.as_ref());
        self.gaps[(self.stats.gaps % GAP_RING as u64) as usize] = gap;
        self.stats.gaps += 1;
        if early {
            self.stats.go_early += 1;
            self.stats.go_early_first += u64::from(opens_replay);
        } else {
            self.stats.straggle_ns += straggle;
            self.stats.straggle_max_ns = self.stats.straggle_max_ns.max(straggle);
        }
        // The goes of the rows in flight after this one may have landed too;
        // one past them means a wait is missing.
        let ahead = usize::try_from(seen.wrapping_sub(want)).unwrap_or(usize::MAX);
        if before(seen, want) || ahead >= chain.in_flight() {
            let failed = |w: &Arc<AtomicBool>| w.load(Ordering::Acquire);
            let detail = if before(seen, want) && self.launch_failed.as_ref().is_some_and(failed) {
                format!("the replay's launch failed, so the go of layer {layer} does not come")
            } else if before(seen, want) {
                format!(
                    "the go of layer {layer} did not land in {GO_DEADLINE:?} (generation {seen}, want {want})"
                )
            } else {
                format!(
                    "generation {seen} is {ahead} past {want} with {} row(s) in flight: the card \
                     ran ahead of the host — a hybrid layer's wait is missing",
                    chain.in_flight()
                )
            };
            return Err(GpuError::protocol(what, detail));
        }
        let t0 = Instant::now();
        let page = &self.boundary.page;
        let h = self.boundary.layout.handoff();
        let words = self.boundary.layout.image_words();
        let seq = payload_word(page, image_off, h.seq, words);
        if seq != Some(self.served) {
            return Err(GpuError::protocol(
                what,
                format!(
                    "the handoff carries sequence {seq:?}, the host is at {}: a stale handoff",
                    self.served
                ),
            ));
        }
        let lyr = word(page, Word::Lyr(row)).load(Ordering::Acquire);
        if usize::try_from(lyr).ok() != Some(layer) {
            return Err(GpuError::protocol(
                what,
                format!("row {row}'s go is layer {lyr}'s, the host serves layer {layer}"),
            ));
        }
        Ok(Go {
            image_off,
            hsum_off,
            t0,
            parks,
            closed,
        })
    }

    /// The service of `go` is done: one added to the row's counter, the
    /// staging window open again, the sequence moved on, the service's time
    /// and parks counted.
    fn signal(&mut self, row: usize, go: Go) {
        word(&self.boundary.page, Word::Cnt(row)).fetch_add(1, Ordering::Release);
        let Go {
            t0, parks, closed, ..
        } = go;
        drop(closed);
        self.served = self.served.wrapping_add(1);
        let s = &mut self.stats;
        s.served += 1;
        s.leg_ns += nanos(t0.elapsed());
        s.parks_in_service += threads::pool().stats().worker_parks.saturating_sub(parks);
    }

    /// Serve layer `layer` of row `row` in `chain` with `experts`, recording
    /// a refusal in `health`: wait for the go, check it, build the host list
    /// from `slots`, run the experts into the row's sum and signal. A row of
    /// several columns is [`StepPort::serve_cols`]'s. `nodes` is told the picks the
    /// service read, at [`NodePoint::Picks`] before the host experts run and
    /// at [`NodePoint::Signaled`] after the signal, for the tiers the host
    /// itself serves ([`super::HostTier::serve`]).
    #[allow(
        clippy::too_many_arguments,
        reason = "the tier's three parts the service reads, the go it serves, its chain and the node hook"
    )]
    pub(super) fn serve_one<H: HostExperts>(
        &mut self,
        experts: &mut H,
        health: &mut Health,
        slots: &SlotMap,
        layer: usize,
        row: usize,
        opens_replay: bool,
        chain: Chain,
        nodes: &mut NodeHook<'_>,
    ) -> Result<(), GpuError> {
        let what = SERVE;
        if chain.cols_of(row) > 1 {
            let at = (layer, row);
            return self.serve_cols(experts, health, slots, at, opens_replay, chain, nodes);
        }
        let first = chain.first_of(row);
        let go = self.take_go(layer, row, opens_replay, chain)?;
        self.holds[row] = None;
        let leg = self.boundary.arena.as_mut().filter(|l| l.runs(layer));
        let tier = match leg {
            Some(l) => {
                l.skip_row(row)?;
                Some(Arc::clone(l.tier()))
            }
            None => None,
        };
        let (image_off, hsum_off) = (go.image_off, go.hsum_off);
        let page = &self.boundary.page;
        let h = self.boundary.layout.handoff();
        let words = self.boundary.layout.image_words();
        if slots.row_offset(layer).is_none() {
            return Err(GpuError::state(
                what,
                "a hybrid layer without a slot map row",
            ));
        }
        // The host's slots, in slot order: every routed id the slot map sends
        // to the host, with its weight — at most the page's `n_used`, the
        // list's room. A card's or the tier's id is theirs.
        self.list.clear();
        self.card.clear();
        let mut w2_all = 0.0f64;
        let mut tier_slots = [0u64; MAX_TIERS];
        let mut unknown = None;
        // The router's picks of this service, in rank order: the ids the
        // engine chose, for a gate that holds them against a reference's.
        if let Some(ours) = self.ids.get_mut(layer) {
            ours.clear();
        }
        let live = self.cut.map_or(h.n_used, |c| c.min(h.n_used));
        for s in live..h.n_used {
            self.tally.note_cut(layer, first, s)?;
        }
        for s in 0..live {
            let (Some(id), Some(wb)) = (
                payload_word(page, image_off, h.ids + s, words),
                payload_word(page, image_off, h.weights + s, words),
            ) else {
                return Err(GpuError::shape(what, "the routing is outside the handoff"));
            };
            let w = f32::from_bits(wb);
            w2_all += f64::from(w) * f64::from(w);
            if let Some(ours) = self.ids.get_mut(layer) {
                ours.push(id);
            }
            self.tally.note(layer, first, s, id)?;
            match slots.slot(layer, id) {
                Some(Slot::Host) => {
                    if tier.as_ref().is_some_and(|t| t.serves(layer, id)) {
                        self.card.push((s, id));
                    }
                    self.list.push((id, w));
                }
                Some(Slot::Card(_)) => {}
                Some(Slot::Tier { tier, .. }) => tier_slots[tier] += 1,
                None => unknown = unknown.or(Some((s, id))),
            }
        }
        self.tier_slots = tier_slots;
        nodes(NodePoint::Picks, &tier_slots)?;
        if !payload_f32_into(page, image_off, h.x, words, &mut self.x.data) {
            return Err(GpuError::shape(
                what,
                "the activation is outside the handoff",
            ));
        }
        // A handoff the card should already have refused — an id no slot
        // knows, a non-finite activation (the norm that wrote it tests every
        // value it writes) — runs no host expert: its sum is NaN, and the
        // service fails by name; the tier then releases the stream.
        let saw = match unknown {
            Some((s, id)) => Some(unknown_id(s, id, slots.n_expert())),
            None => non_finite(&self.x.data),
        };
        let out = self
            .boundary
            .page
            .f32_mut(hsum_off, h.hidden)
            .ok_or(GpuError::state(what, "the sum is outside the page"))?;
        if let Some(saw) = saw {
            out.fill(f32::NAN);
            return Err(self.refuse(health, layer, format!("row {row}: {saw}")));
        }
        // The card's ids leave the host's list before their fill is joined:
        // what stays reads the file mapping, so the host computes it while the
        // misses fill, and the fill is joined where the first reader of its
        // bytes needs it (the card's offsets, below). The ticket borrows the
        // ids, so it ends with this block.
        let w2_host: f64 = {
            let ticket = match &tier {
                Some(tier) if !self.card.is_empty() => {
                    self.card_ids.clear();
                    self.card_ids.extend(self.card.iter().map(|&(_, id)| id));
                    let card_ids = &self.card_ids;
                    self.list.retain(|(id, _)| !card_ids.contains(id));
                    Some(tier.issue_card_hold(layer, &self.card_ids)?)
                }
                _ => None,
            };
            let w2_host: f64 = self
                .list
                .iter()
                .map(|&(_, w)| f64::from(w) * f64::from(w))
                .sum();
            let out = self
                .boundary
                .page
                .f32_mut(hsum_off, h.hidden)
                .ok_or(GpuError::state(what, "the sum is outside the page"))?;
            match &ticket {
                Some(t) => {
                    t.under_fill(|| experts.experts_into(layer, &self.x, &self.list, out, 0))
                }
                None => experts.experts_into(layer, &self.x, &self.list, out, 1),
            }?;
            self.stats.host_calls += 1;
            // Read every offset before writing any, so a refusal leaves the
            // row's slots skipped, as the service's start left them.
            if let Some(ticket) = ticket {
                let hold = ticket.finish()?;
                self.card_offs.clear();
                for &id in hold.ids() {
                    self.card_offs.push(hold.offsets(id)?);
                }
                let leg = self
                    .boundary
                    .arena
                    .as_mut()
                    .ok_or(GpuError::state(what, "the card leg the service read"))?;
                for (&(s, _), offs) in self.card.iter().zip(&self.card_offs) {
                    leg.set_slot(row, s, Some(*offs))?;
                }
                self.holds[row] = Some(hold);
            }
            w2_host
        };
        // The page holds the handoff until the signal: the ids are read
        // before it, the finished position is written after it.
        let whole = match self.trace.as_mut() {
            Some(t) => {
                let page = &self.boundary.page;
                t.record(layer, chain, slots, |s| {
                    payload_word(page, image_off, h.ids + s, words)
                })?
            }
            None => false,
        };
        self.signal(row, go);
        nodes(NodePoint::Signaled, &tier_slots)?;
        if whole && let Some(t) = self.trace.as_mut() {
            t.write_row()?;
        }
        let s = &mut self.stats;
        s.host_slots += self.list.len() as u64;
        s.cut_slots += (h.n_used - live) as u64;
        s.host_w2 += if w2_all > 0.0 { w2_host / w2_all } else { 0.0 };
        if chain == Chain::Pair {
            self.count_pair_overlap(layer, row);
        }
        Ok(())
    }

    /// Serve layer `layer` of row `row` of a chain that gives it several columns: wait for the go and
    /// check it, build each column's host list in slot order from the
    /// image's routing (`n_used` a column), and run the layer's host experts
    /// for every column in one union call
    /// ([`HostExperts::experts_step_union_into`]), each column's sum bit for bit
    /// what a one-column service writes for it, into the row's sum; then
    /// signal. A column the card should already have refused runs nothing:
    /// every column's sum is NaN and the service fails by name. `nodes` is
    /// the service's node hook ([`StepPort::serve_one`]); the picks it is
    /// told are the union over the row's columns.
    #[allow(
        clippy::too_many_arguments,
        reason = "the tier's parts the service reads, the go it serves, its chain and the node hook"
    )]
    fn serve_cols<H: HostExperts>(
        &mut self,
        experts: &mut H,
        health: &mut Health,
        slots: &SlotMap,
        (layer, row): (usize, usize),
        opens_replay: bool,
        chain: Chain,
        nodes: &mut NodeHook<'_>,
    ) -> Result<(), GpuError> {
        let what = SERVE;
        let (m, first) = (chain.cols_of(row), chain.first_of(row));
        if self.trace.is_some() {
            return Err(GpuError::shape(
                what,
                format!(
                    "a {chain:?} service while a route trace is attached: it records one-row steps"
                ),
            ));
        }
        let go = self.take_go(layer, row, opens_replay, chain)?;
        let page = &self.boundary.page;
        let h = self.boundary.layout.handoff();
        let words = self.boundary.layout.image_words();
        let n = h.n_used;
        if self.lens.len() < m || self.lists.len() < m * n || self.xs.len() < m * h.hidden {
            return Err(GpuError::shape(
                what,
                format!("a service of {m} columns; the port was made for fewer"),
            ));
        }
        if slots.row_offset(layer).is_none() {
            return Err(GpuError::state(
                what,
                "a hybrid layer without a slot map row",
            ));
        }
        let (mut w2_host, mut w2_all, mut host_slots) = (0.0f64, 0.0f64, 0u64);
        let mut tier_slots = [0u64; MAX_TIERS];
        let mut refused = None;
        for j in 0..m {
            let list = &mut self.lists[j * n..][..n];
            let mut len = 0usize;
            for s in 0..n {
                let (Some(id), Some(wb)) = (
                    payload_word(page, go.image_off, h.ids + j * n + s, words),
                    payload_word(page, go.image_off, h.weights + j * n + s, words),
                ) else {
                    return Err(GpuError::shape(what, "the routing is outside the handoff"));
                };
                let w = f32::from_bits(wb);
                w2_all += f64::from(w) * f64::from(w);
                self.tally.note(layer, first + j, s, id)?;
                match slots.slot(layer, id) {
                    Some(Slot::Host) => {
                        list[len] = (id, w);
                        len += 1;
                        w2_host += f64::from(w) * f64::from(w);
                    }
                    Some(Slot::Card(_)) => {}
                    Some(Slot::Tier { tier, .. }) => tier_slots[tier] += 1,
                    None => refused = refused.or(Some((j, unknown_id(s, id, slots.n_expert())))),
                }
            }
            self.lens[j] = len;
            host_slots += len as u64;
        }
        self.tier_slots = tier_slots;
        nodes(NodePoint::Picks, &tier_slots)?;
        let xs = &mut self.xs[..m * h.hidden];
        if !payload_f32_into(page, go.image_off, h.x, words, xs) {
            return Err(GpuError::shape(
                what,
                "the activation is outside the handoff",
            ));
        }
        if refused.is_none() {
            refused = (0..m)
                .find_map(|j| non_finite(&xs[j * h.hidden..][..h.hidden]).map(|saw| (j, saw)));
        }
        let out = self
            .boundary
            .page
            .f32_mut(go.hsum_off, m * h.hidden)
            .ok_or(GpuError::state(what, "the sum is outside the page"))?;
        if let Some((j, saw)) = refused {
            out.fill(f32::NAN);
            return Err(self.refuse(health, layer, format!("row {row} column {j} of {m}: {saw}")));
        }
        let x =
            Tensor2View::new(xs, h.hidden, m).map_err(|e| GpuError::shape(what, e.to_string()))?;
        let mut lists = reuse_slices(std::mem::take(&mut self.slices));
        lists.extend(
            self.lens[..m]
                .iter()
                .enumerate()
                .map(|(j, &len)| &self.lists[j * n..][..len]),
        );
        let r = experts.experts_step_union_into(layer, x, &lists, out);
        self.stats.host_calls += 1;
        self.slices = reuse_slices(lists);
        r?;
        self.signal(row, go);
        nodes(NodePoint::Signaled, &tier_slots)?;
        let s = &mut self.stats;
        s.host_slots += host_slots;
        s.host_w2 += if w2_all > 0.0 { w2_host / w2_all } else { 0.0 };
        s.cols_served += 1;
        s.cols_cols += m as u64;
        Ok(())
    }

    /// Record a step service's refusal of layer `layer`, which saw `detail`,
    /// and the error it fails with.
    fn refuse(&mut self, health: &mut Health, layer: usize, detail: String) -> GpuError {
        let what = SERVE;
        let r = Refusal {
            what,
            layer,
            detail,
        };
        let e = GpuError::protocol(
            what,
            format!(
                "host saw undefined input: layer {layer}, {}; the card's fault word is read once \
                 the step drains",
                r.detail
            ),
        );
        self.step_refusal = Some(r.clone());
        health.record_refusal(r, true);
        e
    }

    /// The row overlap of a two-row pass, over the host list the service
    /// just served: row 0's service keeps its host ids, row 1's service of
    /// the same layer — the next one served — counts its ids found among
    /// them. A copy of at most `n_used` ids into room made at load and that
    /// many squared compares, no lock; the one-token step never calls it.
    fn count_pair_overlap(&mut self, layer: usize, row: usize) {
        let list = &self.list;
        if row == 0 {
            self.row0_ids.clear();
            self.row0_ids.extend(list.iter().map(|&(id, _)| id));
            self.pair_row0 = Some(layer);
        } else if self.pair_row0.take_if(|l0| *l0 == layer).is_some() {
            let row0 = &self.row0_ids;
            let overlap = list.iter().filter(|(id, _)| row0.contains(id)).count();
            self.stats.overlap_slots += overlap as u64;
            self.stats.pair_row1_slots += list.len() as u64;
        }
    }
}

/// A go a service took ([`StepPort::take_go`]): the row's image and sum
/// offsets in the page, the service's start, the pool's parks at its wait,
/// and the staging window closed for its compute.
struct Go {
    image_off: usize,
    hsum_off: usize,
    t0: Instant,
    parks: u64,
    closed: Closed,
}

/// The residency machine's staging window ([`StepPort::window`]) closed for
/// one service's compute: the staging thread's DRAM copies stay out of the
/// layer's host experts. Its drop opens the window again — at the signal,
/// or when the service fails or unwinds before it — so the window is closed
/// only while host code that waits on nothing of the card runs, and the
/// staging thread never waits on a later launch
/// ([`super::swap`]'s "No cycle through the card").
struct Closed(Option<Arc<AtomicU32>>);

impl Closed {
    /// Close `window`, if there is one, until the guard drops.
    fn close(window: Option<&Arc<AtomicU32>>) -> Closed {
        if let Some(w) = window {
            w.store(0, Ordering::Release);
        }
        Closed(window.cloned())
    }
}

impl Drop for Closed {
    fn drop(&mut self) {
        if let Some(w) = &self.0 {
            w.store(1, Ordering::Release);
        }
    }
}

/// `v`'s storage as an empty `Vec` of slices of another lifetime: the
/// in-place collect of an empty iterator keeps the allocation, so a buffer of
/// borrowed lists outlives the borrow it held without a copy.
fn reuse_slices<'a, 'b, T>(mut v: Vec<&'a [T]>) -> Vec<&'b [T]> {
    v.clear();
    v.into_iter()
        .map(|_| -> &'b [T] { unreachable!("the vector was cleared") })
        .collect()
}

/// Wait until the generation word has reached `want` or `deadline` has
/// passed. A port with no local CPU tier uses a pool job, so no worker
/// is parked when the go lands and the dispatch that follows starts inside
/// the spin window this job leaves them in; where the workers are kept from
/// parking anyway ([`threads::Pool::keep_hot`], a captured pass's service),
/// the calling thread waits alone, and the go is not held until every worker
/// has seen it. Returns the word as last read,
/// and the nanoseconds from the calling thread seeing it to the job's end
/// (the calling thread runs the last chunk and alone writes that stamp).
fn wait_go(
    generation: &AtomicU32,
    want: u32,
    base: Instant,
    deadline: Instant,
    launch_failed: Option<&AtomicBool>,
    parallel: bool,
) -> (u32, u64) {
    let pool = threads::pool();
    let caller = pool.threads() - 1;
    let seen_at = AtomicU64::new(0);
    let wait = |chunk: std::ops::Range<usize>| {
        let mut spins = 0u32;
        while before(generation.load(Ordering::Acquire), want) {
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(DEADLINE_POLL)
                && (launch_failed.is_some_and(|w| w.load(Ordering::Acquire))
                    || Instant::now() > deadline)
            {
                break;
            }
            std::hint::spin_loop();
        }
        if chunk.start == caller {
            let ns = nanos(base.elapsed());
            seen_at.store(ns, Ordering::Relaxed);
        }
    };
    if parallel && !pool.hot() {
        pool.for_each_chunk(pool.threads(), wait);
    } else {
        wait(caller..caller + 1);
    }
    let end = nanos(base.elapsed());
    (
        generation.load(Ordering::Acquire),
        end.saturating_sub(seen_at.load(Ordering::Relaxed)),
    )
}

#[cfg(test)]
mod tests {
    use super::{Boundary, BoundaryShape, CHAINS, Chain, Closed, GapSummary, UNIT_COLS, gap_span};
    use model::ops::DEFER_MAX_COLS;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    #[test]
    fn a_scalar_go_wait_leaves_the_pool_for_the_host_tier() {
        let pool = threads::pool();
        let go = AtomicU32::new(0);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(20));
                pool.for_each_chunk(1, |_| {
                    assert!(std::time::Instant::now() < deadline);
                    go.store(1, Ordering::Release);
                });
            });
            let (seen, _) =
                super::wait_go(&go, 1, std::time::Instant::now(), deadline, None, false);
            assert_eq!(seen, 1);
        });
    }

    /// Under a [`threads::Pool::keep_hot`] guard the wait for a go is the calling thread's alone:
    /// no pool job, so a worker the machine has descheduled does not hold the go. FAIL-first: a
    /// wait that dispatches under the guard counts one.
    #[test]
    fn a_go_under_hot_workers_is_waited_for_alone() {
        let pool = threads::pool();
        let deadline = || std::time::Instant::now() + std::time::Duration::from_secs(1);
        let go = AtomicU32::new(1);
        let _hot = pool.keep_hot();
        // Another test's dispatch may fall between the two reads: one quiet try is the proof.
        let alone = (0..200).any(|_| {
            let before = pool.stats().dispatches;
            let (seen, _) =
                super::wait_go(&go, 1, std::time::Instant::now(), deadline(), None, true);
            assert_eq!(seen, 1);
            pool.stats().dispatches == before
        });
        assert!(alone, "every wait under the guard was a pool job");
    }

    /// A wait for a go whose launch failed ends at the word that says so, not at its deadline. Mutant: a wait that reads
    /// the deadline alone is still there ten seconds later.
    #[test]
    fn a_failed_launch_ends_the_wait_for_its_go() {
        let (go, failed) = (AtomicU32::new(0), AtomicBool::new(false));
        let entered = std::time::Instant::now();
        let (seen, _) = std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(20));
                failed.store(true, Ordering::Release);
            });
            super::wait_go(
                &go,
                1,
                entered,
                entered + super::GO_DEADLINE,
                Some(&failed),
                false,
            )
        });
        assert_eq!(seen, 0, "no go landed");
        let waited = entered.elapsed();
        assert!(waited < super::GO_DEADLINE / 2, "the wait took {waited:?}");
    }

    /// The staging window is closed while a service's guard lives and open
    /// again however the service ends — its signal's drop, an error return,
    /// an unwind — so the staging thread never waits past one service.
    #[test]
    fn a_closed_window_opens_however_the_service_ends() {
        let w = Arc::new(AtomicU32::new(1));
        let open = || w.load(Ordering::Acquire);
        let closed = Closed::close(Some(&w));
        assert_eq!(open(), 0);
        drop(closed);
        assert_eq!(open(), 1);
        let failed = || -> Result<(), &'static str> {
            let _closed = Closed::close(Some(&w));
            Err("a refused service")
        };
        assert!(failed().is_err());
        assert_eq!(open(), 1);
        let unwound = std::panic::catch_unwind(|| {
            let _closed = Closed::close(Some(&w));
            panic!("a host expert panics");
        });
        assert!(unwound.is_err());
        assert_eq!(open(), 1);
        drop(Closed::close(None));
    }

    /// A span of go waits: least, lower median and most over the span, the
    /// ring's wrap followed; an empty span is zero; a span past the waits
    /// written or older than the ring holds is refused.
    #[test]
    fn a_gap_span_is_its_waits_summary() {
        let mut ring = [0u64; 4];
        let mut written = 0u64;
        for v in [9, 3, 7, 1, 5, 8] {
            ring[(written % 4) as usize] = v;
            written += 1;
        }
        // The ring holds waits 2..6: 7, 1, 5, 8.
        assert_eq!(
            gap_span(&ring, written, 2, 6),
            Ok(GapSummary {
                n: 4,
                min_ns: 1,
                p50_ns: 5,
                max_ns: 8
            })
        );
        assert_eq!(
            gap_span(&ring, written, 3, 6),
            Ok(GapSummary {
                n: 3,
                min_ns: 1,
                p50_ns: 5,
                max_ns: 8
            })
        );
        assert_eq!(gap_span(&ring, written, 6, 6), Ok(GapSummary::default()));
        assert!(
            gap_span(&ring, written, 1, 6).is_err(),
            "wait 1 is overwritten"
        );
        assert!(
            gap_span(&ring, written, 5, 7).is_err(),
            "wait 6 is not written"
        );
    }

    /// A walk's point names its chain: one row of one column the step, two
    /// the pair, four the quad, one row of 2 up to the page's columns
    /// `Cols`, one go a layer each; anything else has none. Every chain has
    /// a capture record of its own, the existing ones where they were and
    /// the quad's after them.
    #[test]
    fn a_walk_point_names_its_chain() {
        assert_eq!(Chain::of(1, 1, 1), Some(Chain::Step));
        assert_eq!(Chain::of(2, 1, 4), Some(Chain::Pair));
        assert_eq!(Chain::of(4, 1, 4), Some(Chain::Quad));
        assert_eq!(Chain::of(1, 4, 4), Some(Chain::Cols(4)));
        for bad in [
            (1, 5, 4),
            (1, 2, 1),
            (2, 2, 4),
            (0, 1, 1),
            (1, 0, 4),
            (3, 1, 4),
            (5, 1, 4),
        ] {
            assert_eq!(Chain::of(bad.0, bad.1, bad.2), None, "{bad:?}");
        }
        let mut seen = [false; CHAINS];
        let chains = [Chain::Step, Chain::Pair, Chain::Quad]
            .into_iter()
            .chain((2..=DEFER_MAX_COLS).map(Chain::Cols));
        for c in chains {
            assert!(!std::mem::replace(&mut seen[c.index()], true), "{c:?}");
            let rows = match c {
                Chain::Step | Chain::Cols(_) => 1,
                Chain::Pair | Chain::Units(..) => 2,
                Chain::Quad => 4,
            };
            assert_eq!(c.in_flight(), rows);
            assert_eq!(Chain::of(c.in_flight(), c.cols(), DEFER_MAX_COLS), Some(c));
        }
        assert_eq!(Chain::Step.index(), 0);
        assert_eq!(Chain::Pair.index(), 1);
        for m in 2..=DEFER_MAX_COLS {
            assert_eq!(Chain::Cols(m).index(), 1 + m, "Cols({m})");
        }
        assert_eq!(Chain::Quad.index(), 2 + DEFER_MAX_COLS);
        // Two rows of their own columns: a record of its own each, a row's columns read by row, and its
        // columns numbered after the first row's. Mutants: `index` without `b` (two chains share a
        // record), `first_of` of the row alone (row 1's column 0 is told as the first row's second).
        for (a, b) in (1..=UNIT_COLS).flat_map(|a| (1..=UNIT_COLS).map(move |b| (a, b))) {
            let c = Chain::units(a, b, DEFER_MAX_COLS).expect("the page holds the columns");
            assert!(!std::mem::replace(&mut seen[c.index()], true), "{c:?}");
            assert_eq!((c.in_flight(), c.cols()), (2, a.max(b)));
            assert_eq!([c.cols_of(0), c.cols_of(1)], [a, b]);
            assert_eq!([c.first_of(0), c.first_of(1)], [0, a]);
        }
        let idle: Vec<usize> = (0..CHAINS).filter(|&i| !seen[i]).collect();
        assert_eq!(
            idle,
            [2],
            "every record but a one-column `Cols`' is a chain's"
        );
        for (a, b, page) in [
            (0, 1, 4),
            (1, 0, 4),
            (UNIT_COLS + 1, 1, 8),
            (2, 1, 1),
            (1, 3, 2),
        ] {
            assert_eq!(
                Chain::units(a, b, page),
                None,
                "{a} and {b} of a page of {page}"
            );
        }
        assert_eq!([Chain::Pair.first_of(1), Chain::Quad.first_of(3)], [1, 3]);
    }

    /// Two hybrid layers captured with their goes and waits beside the card's work and without: the same nodes, the
    /// card's work off the path that waits for the host (a layer's four nodes of five on the longest path), and every
    /// replay the same to the host — each layer's handoff carries the sequence the go before it left, and the sum runs
    /// behind the host's answer. Mutants: a back that enqueues its wait though the go carried one (two nodes more);
    /// [`crate::graph::Aside::meet`] without its wait (the capture's end refuses the path left unjoined).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_go_beside_the_cards_work_is_the_same_to_the_host() -> Result<(), crate::GpuError> {
        use crate::graph::Aside;
        use crate::host::page::Word;
        use crate::tensor::fill_u32_async;
        use crate::{DeviceBufferRaw, Gpu};
        use cuda_core::DeviceBuffer;
        use std::time::{Duration, Instant};
        let gpu = Gpu::new()?;
        let stream = gpu.stream();
        let shape = BoundaryShape {
            hidden: 256,
            n_used: 6,
        };
        for beside in [false, true] {
            let mut b = Boundary::new(stream.context(), stream, shape)?;
            b.aside = match beside {
                true => Ok(Aside::new(stream.context())?),
                false => Err("the other arm"),
            };
            b.beside(true);
            let mut seqs = [
                DeviceBuffer::<u32>::zeroed(stream, 1)?,
                DeviceBuffer::<u32>::zeroed(stream, 1)?,
            ];
            let mut x = DeviceBuffer::<u32>::zeroed(stream, 64)?;
            let graph = gpu.capture(|s| {
                for (layer, seq) in seqs.iter_mut().enumerate() {
                    seq.copy_from_device_raw(b.seq_word(), s)?;
                    b.enqueue_go_of(s, layer, 0)?;
                    fill_u32_async(s, &mut x, (0, 32), 1 + layer as u32)?;
                    b.enqueue_back_of(s, 0, layer)?;
                    fill_u32_async(s, &mut x, (16, 48), 11 + layer as u32)?;
                }
                Ok(())
            })?;
            let span = if beside { 8 } else { 10 };
            assert_eq!(
                (graph.node_count(), graph.span()?),
                (10, span),
                "beside: {beside}"
            );
            let (page, lyr) = (&b.page, Word::Lyr(0));
            for replay in 0..3u32 {
                graph.launch(stream)?;
                for layer in 0..2u32 {
                    let (want, from) = (2 * replay + layer + 1, Instant::now());
                    while super::word(page, Word::Gen).load(Ordering::Acquire) != want {
                        assert!(
                            from.elapsed() < Duration::from_secs(5),
                            "go {want} did not land"
                        );
                        std::hint::spin_loop();
                    }
                    assert_eq!(super::word(page, lyr).load(Ordering::Relaxed), layer);
                    super::word(page, Word::Cnt(0)).fetch_add(1, Ordering::Release);
                }
                stream.synchronize()?;
                let left = super::word(page, Word::Cnt(0)).load(Ordering::Acquire);
                assert_eq!(left, 0, "every answer taken once");
                let seen = [
                    seqs[0].to_host_vec(stream)?[0],
                    seqs[1].to_host_vec(stream)?[0],
                ];
                assert_eq!(seen, [2 * replay, 2 * replay + 1], "beside: {beside}");
                let x = x.to_host_vec(stream)?;
                assert_eq!((x[0], x[16], x[63]), (2, 12, 12), "beside: {beside}");
            }
        }
        Ok(())
    }

    /// The image the host reads behind a go is that go's own, whole: every word of every column's ids, weights and
    /// activation and the sequence, over 256 replays of two layers whose every word changes from go to go, with the goes
    /// on the chain's stream and beside it. The image is read as soon as the generation moves, its last word first.
    /// Mutant: [`crate::graph::Aside::run`] without its edge past a capture's first go: the second layer's go runs beside
    /// its handoff, and the host reads the first layer's image under it.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_host_reads_the_image_of_its_own_go() -> Result<(), crate::GpuError> {
        use crate::graph::Aside;
        use crate::host::handoff::{Handoff, HandoffKernels};
        use crate::host::page::Word;
        use crate::{DeviceBufferRaw, Gpu};
        use cuda_core::DeviceBuffer;
        use std::time::{Duration, Instant};
        const LAYERS: usize = 2;
        const COLS: usize = 8;
        const EXPERTS: usize = 4096;
        const REPLAYS: usize = 256;
        let gpu = Gpu::new()?;
        let stream = gpu.stream();
        let shape = BoundaryShape {
            hidden: 2048,
            n_used: 10,
        };
        let (slots, width) = (COLS * shape.n_used, COLS * shape.hidden);
        // What go `g` hands over: no word of it is the same word of the go before.
        let ids_of =
            |g: usize| -> Vec<u32> { (0..slots).map(|i| ((7 * g + i) % EXPERTS) as u32).collect() };
        let wts_of = |g: usize| -> Vec<f32> {
            (0..slots)
                .map(|i| ((131 * g + i) % (1 << 16)) as f32)
                .collect()
        };
        let x_of = |g: usize| -> Vec<f32> {
            (0..width)
                .map(|i| ((40_503 * g + i) % (1 << 23)) as f32)
                .collect()
        };
        let kernels = HandoffKernels::load(stream.context())?;
        for beside in [false, true] {
            let mut b = Boundary::with_cols(stream.context(), stream, shape, 1, COLS)?;
            b.aside = match beside {
                true => Ok(Aside::new(stream.context())?),
                false => Err("the other arm"),
            };
            b.beside(true);
            let map = DeviceBuffer::<u32>::zeroed(stream, EXPERTS)?;
            let mut sel = DeviceBuffer::<u32>::zeroed(stream, slots)?;
            let mut given = Vec::with_capacity(LAYERS);
            for _ in 0..LAYERS {
                given.push((
                    DeviceBuffer::<u32>::zeroed(stream, slots)?,
                    DeviceBuffer::<f32>::zeroed(stream, slots)?,
                    DeviceBuffer::<f32>::zeroed(stream, width)?,
                ));
            }
            let graph = gpu.capture(|s| {
                for (layer, (ids, weights, x)) in given.iter().enumerate() {
                    b.normed.copy_from_device_raw(x, s)?;
                    let h = Handoff {
                        ids,
                        weights,
                        map: &map,
                        row_off: 0,
                        n_expert: EXPERTS,
                    };
                    let target = b.handoff_target_of(0)?;
                    let fault = gpu.layer_sink(layer)?;
                    kernels.enqueue_handoff_cols(
                        s,
                        &h,
                        shape.n_used,
                        COLS,
                        target,
                        fault,
                        &mut sel,
                    )?;
                    b.enqueue_go_of(s, layer, 0)?;
                    b.enqueue_back_of(s, 0, layer)?;
                }
                Ok(())
            })?;
            assert_eq!(b.went_beside.load(Ordering::Relaxed), beside);
            let (lay, words) = (b.layout.handoff(), b.layout.image_words());
            let at = b.page_of(0, "the image")?.image_off;
            let mut seen = vec![0u32; words];
            let mut off = Vec::new();
            for replay in 0..REPLAYS {
                let goes = |layer: usize| LAYERS * replay + layer;
                for (layer, (ids, weights, x)) in given.iter_mut().enumerate() {
                    ids.copy_from_host(stream, &ids_of(goes(layer)))?;
                    weights.copy_from_host(stream, &wts_of(goes(layer)))?;
                    x.copy_from_host(stream, &x_of(goes(layer)))?;
                }
                graph.launch(stream)?;
                for layer in 0..LAYERS {
                    let (g, from) = (goes(layer), Instant::now());
                    while super::word(&b.page, Word::Gen).load(Ordering::Acquire) as usize != g + 1
                    {
                        if from.elapsed() > Duration::from_secs(5) {
                            // A wait left on the card would hold the page's drop, and this test with it.
                            b.release();
                            panic!("beside {beside}: go {g} did not land");
                        }
                        std::hint::spin_loop();
                    }
                    for i in (0..words).rev() {
                        seen[i] = super::payload_word(&b.page, at, i, words).expect("in the image");
                    }
                    super::word(&b.page, Word::Cnt(0)).fetch_add(1, Ordering::Release);
                    // The words of each field that are not go `g`'s, asserted once no wait is left on the card.
                    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                    let fields = [
                        ("sequence", lay.seq, vec![g as u32]),
                        ("ids", lay.ids, ids_of(g)),
                        ("weights", lay.weights, bits(wts_of(g))),
                        ("activation", lay.x, bits(x_of(g))),
                    ];
                    for (name, first, want) in fields {
                        let n = (seen[first..].iter().zip(&want))
                            .filter(|(a, b)| a != b)
                            .count();
                        if n > 0 {
                            off.push(format!("go {g}: {n} of {} words of its {name}", want.len()));
                        }
                    }
                }
                stream.synchronize()?;
            }
            assert!(gpu.fault()?.is_none(), "every id has an expert");
            assert!(
                off.is_empty(),
                "beside {beside}: {} images the host read are not the go's own: {:?}",
                off.len(),
                &off[..off.len().min(8)]
            );
        }
        Ok(())
    }

    /// Whether `done` says so within two seconds.
    fn soon(
        mut done: impl FnMut() -> Result<bool, crate::GpuError>,
    ) -> Result<bool, crate::GpuError> {
        let from = std::time::Instant::now();
        while !done()? {
            if from.elapsed() > std::time::Duration::from_secs(2) {
                return Ok(false);
            }
            std::hint::spin_loop();
        }
        Ok(true)
    }

    /// A walk whose launch between a go and its back fails leaves no wait the card stands at, eager or captured: both
    /// streams drain, an eager go landed alone, and the chain's next capture replays with its goes beside. Mutant: an
    /// eager chain's goes put on the path of their own (the walk ends at [`crate::graph::Aside::run`]'s refusal, and
    /// without that refusal the second stream never drains).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_walk_that_fails_behind_its_go_leaves_no_wait() -> Result<(), crate::GpuError> {
        use super::{StepPort, word};
        use crate::graph::Aside;
        use crate::host::page::Word;
        use crate::{Gpu, GpuError};
        use cuda_core::CudaStream;
        let gpu = Gpu::new()?;
        let stream = gpu.stream();
        let shape = BoundaryShape {
            hidden: 256,
            n_used: 6,
        };
        let walk = |port: &mut StepPort, s: &CudaStream, fails: bool| {
            port.begin(s, Chain::Step)?;
            port.open_goes(false);
            port.boundary.enqueue_go_of(s, 0, 0)?;
            if fails {
                return Err(GpuError::state("the planted launch", "one that runs"));
            }
            port.boundary.enqueue_back_of(s, 0, 0)?;
            port.note(0, 0);
            Ok(())
        };
        for eager in [true, false] {
            let mut b = Boundary::new(stream.context(), stream, shape)?;
            b.aside = Ok(Aside::new(stream.context())?);
            let mut port = StepPort::new(b, 1);
            let may = [
                (Chain::Step, false),
                (Chain::Cols(8), false),
                (Chain::Pair, false),
                (Chain::Step, true),
            ]
            .map(|(chain, tiers)| port.beside(chain, tiers).is_ok());
            assert_eq!(may, [true, true, false, false]);
            let failed = match eager {
                true => walk(&mut port, stream, true).expect_err("planted"),
                false => gpu
                    .capture(|s| walk(&mut port, s, true))
                    .err()
                    .expect("planted"),
            };
            let aside = port.boundary.aside.as_ref().expect("the aside above");
            let drained = [stream, aside.stream()].map(|s| soon(|| super::stream_idle(s)));
            // A wait left on the card would hold the drop of the page, and this test with it.
            port.boundary.release();
            let [main, beside] = drained;
            assert_eq!((main?, beside?), (true, true), "eager: {eager}");
            assert!(
                failed.to_string().contains("the planted launch"),
                "{failed}"
            );
            stream.synchronize()?;
            let page = |w: Word| word(&port.boundary.page, w);
            page(Word::Cnt(0)).store(0, Ordering::Release);
            let landed = page(Word::Gen).load(Ordering::Acquire);
            assert_eq!(landed, u32::from(eager), "the go alone");
            let graph = gpu.capture(|s| walk(&mut port, s, false))?;
            let page = |w: Word| word(&port.boundary.page, w);
            for replay in 1..3 {
                graph.launch(stream)?;
                let want = landed + replay;
                let went = soon(|| Ok(page(Word::Gen).load(Ordering::Acquire) == want))?;
                page(Word::Cnt(0)).fetch_add(1, Ordering::Release);
                assert!(went, "go {want} did not land");
                stream.synchronize()?;
                assert_eq!(page(Word::Cnt(0)).load(Ordering::Acquire), 0);
            }
        }
        Ok(())
    }

    /// A boundary gives back every context handle its windows took: the
    /// context's count after one is dropped is the count before it was made. Runs alone
    /// (`hw_held_`): the count comes back when cuda-core's one retirement thread has run the
    /// frees ahead of it ([`crate::tensor::settled_handles`]).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_boundary_gives_back_its_context_handles() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let shape = BoundaryShape {
            hidden: 256,
            n_used: 6,
        };
        let before = Arc::strong_count(&ctx);
        let b = Boundary::with_rows(&ctx, &stream, shape, 2).expect("a boundary");
        let held = Arc::strong_count(&ctx);
        drop(b);
        let after = crate::tensor::settled_handles(&ctx, before);
        eprintln!("boundary context handles: before {before} held {held} after {after}");
        assert!(held > before, "the boundary's buffers hold the context");
        assert_eq!(after, before, "a dropped boundary leaves no context handle");

        crate::tensor::FAIL_ALLOCATION.set(Some("Boundary::sum"));
        let result = Boundary::with_rows(&ctx, &stream, shape, 2);
        assert!(
            crate::tensor::FAIL_ALLOCATION.get().is_none(),
            "sum reached"
        );
        assert!(matches!(
            result,
            Err(crate::GpuError::State {
                what: "Boundary::sum",
                ..
            })
        ));
        let after_error = crate::tensor::settled_handles(&ctx, before);
        eprintln!(
            "boundary allocation failure context handles: before {before} after {after_error}"
        );
        assert_eq!(
            after_error, before,
            "a refused boundary leaves no context handle"
        );
    }
}
