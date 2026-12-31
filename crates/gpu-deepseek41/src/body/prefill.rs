//! The prompt batch: a prompt of `P` ids fed as `⌈P / cut⌉` batches of
//! near-equal size ([`prefill`], [`BodyLevers::batches`]; `cut` is
//! `BLOOMERY_PREFILL_CUT`, at most [`T_MAX`], and [`T_MAX`] unset), which
//! leaves the model where
//! `P` decode steps over the same ids leave it, bit for bit, in everything
//! a later step reads: every layer's window ring, the compressed rows,
//! compressor states and index keys, the host tier, the last position's
//! logits, and the feature rows a reader keeps.
//!
//! Each layer runs only the positions a later reader needs — the CED
//! triangle ([`super::ced`]): the layers up to the last one that owns a
//! compressor or index keys run every position, and above it a layer runs
//! its block over the call's last positions and its latent rows over those
//! its window reaches. The shadow rows a layer skips are recorded as the
//! call's hole, and [`Body::keep_point`] grants no cut that would restore
//! one.
//!
//! The batches run in groups ([`groups`]; `BLOOMERY_PREFILL_GROUP` batches
//! a group, read once when the batch's buffers are made, a call's lone last
//! batch joining the group before it). A group runs its layers in order,
//! each layer over the group's batches in position order — the layer-batches
//! in that order — and each layer-batch over its batch's chunks — runs of at
//! most [`CHUNK`] positions, cut at multiples of [`CHUNK`] so a chunk's
//! latent rows fill one staging buffer from the row of its first position on
//! — from the first chunk the layer needs:
//!
//! 1. before the first layer, once per group: each batch's chunks planned in
//!    order (the host step plan, after the tokens before it), its tokens'
//!    rows read at once ([`PromptRows`]), each chunk's image built into the
//!    batch's place, and every image of the group copied to the card in one
//!    transfer with every token's rope tables ([`AttnBatch::stage_tables`])
//!    — a bulk pass reads the engram rows beside its layers instead
//!    ([`ahead`]), and its images cross without them;
//!    then per batch the attention piece's gather of each chunk's words into
//!    its own row, the embedding broadcast;
//! 2. per layer-batch: the engram step where the layer carries a site, chunk
//!    by chunk; the attention sub-layer ([`AttnChain::enqueue_batch_layer`]):
//!    its projections once over sub-blocks of chunks, and chunk by chunk in
//!    position order only what carries state from a position to the next — a
//!    chunk of the block's latent rows staged and committed to the ring
//!    before the next chunk attends, a chunk before the block's first its
//!    latent rows alone; the MoE sub-layer over the block's chunks in its
//!    batch phases ([`crate::chain::ffn::FfnBatch`]) — the route of every
//!    chunk and its handoffs to the host, the card's shadow work of every
//!    chunk while one union call serves the layer's host experts for every
//!    token of the block, the sums back and one join; where the next layer
//!    is tapped and the call hands features over, the tap of the tokens whose
//!    rows are kept, one launch. In a group of two batches or more, the next
//!    layer-batch's steps up to its route are enqueued right after this one's
//!    shadow, before the host serves this one — from a layer's last batch on
//!    to the next layer's first too, whose input that batch's join wrote a
//!    layer-batch earlier — so the card routes the next layer-batch while the
//!    host serves this one; in a group of one they follow this one's join,
//!    which they read;
//! 3. after the last layer, only in the group that holds the prompt's last
//!    position: the head, for that position alone.
//!
//! With an expert tier, a layer whose tier holds experts is tiered: its
//! route also writes each slot's tier place and hands them to the host with
//! the rest; the host's serve enqueues the tier's service of the block on the
//! tier card before the union ([`bloomery_gpu::hybrid::Hybrid::serve_port`]);
//! the shadow leaves out the card sum, which the post runs once the host has
//! seen the tier's rows land ([`FfnPiece::enqueue_batch_acc_tier`]) — each
//! token's slots in slot order from either card — before the upload and the
//! join. The tier's fault word is read beside the card's at a group's end and
//! when a group fails, the tier's stream drained first.
//!
//! Under host streaming (`BLOOMERY_HOSTSTREAM=on`, a residency machine, a
//! call of at least [`STREAM_MIN_P`] positions) a group moves each layer's
//! residency pool toward the experts its first batch with a block routes
//! most, at that layer-batch: the chunks' shadow part is enqueued, the host
//! waits for the route's copies and counts the batch's ids, the machine's
//! pick sends the pool's coldest to the host and copies the hottest host
//! experts over them (`SwapMachine::call_pick`, [`STREAM_FLOOR`] a batch of
//! the group the least count admitted); the block's places are taken again
//! under the moved map, its kept card experts run, then — the engine stream
//! waiting for the pick's copies — the admitted experts run over the
//! streamed places, merged back, and the card sum reads every card slot in
//! slot order; only then is the next layer-batch's route enqueued, since it
//! writes the norm, routing and places every batch of the group shares at
//! the same offsets (the host still serves this layer-batch while the card
//! routes the next). The group's later
//! batches route under the moved map. After a layer's last batch of a group
//! the layer's reader event is recorded, which the next group's pick copies
//! wait for. The call's placement stays for the decode after it; a call that
//! fails returns each layer to the set it started with. The bits are then the
//! band's, not the decode steps'.
//!
//! Every launch writes, per token, what its one-token launch writes, and the
//! ops that carry state from a position to the next (the ring, the
//! compressor's pooling, each token's visible counts) run in position order,
//! so the batch is the steps' numbers, not an approximation of them. What a
//! layer-batch leaves for a later layer of the same batch — the streams and
//! folds, the lists, the HC_PRE results, the images and tables — is kept per
//! batch of the group; what it consumes before the next layer-batch's
//! launches write it is one buffer, since the stream runs them in order; the
//! host copies — the host tier's batch port's — come in two sets, since the
//! host reads them outside that order. The batch's buffers ([`Batch`]) and
//! the port's sets are made at load by [`prepare_prefill`], never inside a
//! call: a call on a body without them is refused by name. The decode step's
//! buffers and launches do not change.
//!
//! A call's plan — its batches, chunks, groups, the triangle's needs and each
//! layer-batch's starts and sub-blocks — is [`CallPlan`], read off the same
//! functions the enqueue runs by, so a binary prints the plan a call runs
//! before (or without) running it. Each site counts the queue entries it
//! enqueues as it enqueues them ([`Tally`]); the call's counts per batch and
//! layer-batch are [`Body::prefill_counts`], their sums [`PrefillStats`]'.
//!
//! A call may run as parts, one a prompt call of the body ([`prompt_part`]):
//! each is some of the whole call's groups, over the whole call's batches,
//! needs and hole, so the parts leave what the call leaves where every expert
//! stands as it did, in the slot it did: a bulk pass borrows the topmost slots,
//! and its sums take the experts of the slots it leaves alone first. Between two
//! parts other sequences' rounds may run, which may move experts between the card
//! and the host. The sequence itself takes no step until the last part ran
//! ([`super::seq::OpenCall`]).
//!
//! A call that fails is taken back ([`GpuModel::rollback`]) to where it
//! found the model, a part to where its call did, unless a fault poisoned
//! it: the fault is the model's until a reset. The fault word is read at a group's end and when a group
//! fails, before anything else can fail, so a fault ends the call there,
//! named by the lowest (layer, site) any of the group's batches raised,
//! whatever error the group met after it. A bulk pass's copy that failed comes
//! before a fault its bytes raised ([`bulk`]): it is the call's error, and the
//! call is taken back.

use std::fmt;
use std::ops::Range;
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

use cuda_core::{CudaEvent, sys};
use gguf::quant::GgmlType;
use model::arch::deepseek41::batch::{
    self as batch41, BatchLevers, BatchShape, SubBlocks, prompt_parts,
};
use model::arch::deepseek41::hparams::LayerKind;
use model::arch::deepseek41::names;
use model::moe::UNION_MAX_COLS;
use model::placement::parts::Parts;

use bloomery_gpu::host::swap::{CallCfg, CallPick, CallReport};
use bloomery_gpu::hybrid::BatchKey;
use bloomery_gpu::media::{MediaBody, MediaSpan, check_spans};
use bloomery_gpu::weights::DevWeight;
use bloomery_gpu::{COL_GROUP, Pitched, upload_2d};

use super::ced::{Ced, Mode};
use super::*;
use crate::chain::attn::{AttnBatch, BatchIo, ChunkCaches, ChunkSource, WideProj};
use crate::chain::ffn::{BatchLayer, BlockIo, FfnBatch, JoinIo, LEG_PIECE, RouteNorm, STAGE_TIER};
use crate::chain::glue::{GlueBatch, PromptRows, WideRows};
use crate::chain::nanos;
use crate::router::N_EXPERT;
use crate::span::{span, span_mut};
use bloomery_gpu::Fault;
use bloomery_gpu::fault::read_cards;
use bloomery_gpu::hc::{HC_MAX_TOKENS, HC_MIX};
use runtime::prompt::{CallEnd, GROUP_LEVER, group_sets, groups};

/// Positions one batch runs at most: the host union's columns, and the
/// buffers' rows.
pub const T_MAX: usize = UNION_MAX_COLS;
// `BLOOMERY_PREFILL_CUT` takes up to what a batch's buffers hold.
const _: () = assert!(T_MAX as u64 == bloomery_levers::PREFILL_CUT_MAX);

/// Positions one chunk runs at most: the m-column kernels' and HC_PRE's.
pub const CHUNK: usize = HC_MAX_TOKENS;
// A chunk is a column group of the batch-wide projections.
const _: () = assert!(CHUNK == COL_GROUP);

/// Chunks a batch cuts into at most: an unaligned first position adds one.
const CHUNKS_MAX: usize = T_MAX / CHUNK + 1;
// The batch's sizing ([`batch41::prompt_parts`]) counts the buffers at these
// shapes and the kernels' constants.
const _: () = assert!(
    T_MAX == batch41::T_MAX
        && CHUNK == batch41::CHUNK
        && CHUNKS_MAX == batch41::CHUNKS_MAX
        && LEG_PIECE == batch41::LEG_PIECE
        && crate::params::Table::ALL.len() == batch41::TABLES
        && crate::attn::SEG_KEYS == batch41::SEG_KEYS
        && bloomery_gpu::indexer::HIST_BINS == batch41::INDEX_HIST_BINS
);

/// The shortest prompt a call streams host experts for: the shortest the
/// flow model has a call plan of (`tools/flow/plans`), where it still gains
/// (prose, plan (a), +9 % at 128 positions [derived]); below it no plan
/// prices the streamed pass, so the call does not stream.
pub const STREAM_MIN_P: usize = 128;

/// The least count an expert's first batch with a block routes to it for
/// the pick to admit it, per batch the group holds (the batches the admitted
/// expert then serves from the card): the flow model's best threshold at
/// groups of one and two over P 128..16384, prose and code, plan (a) and bp,
/// which no uniform (lcg) routing's expert clears [derived].
pub const STREAM_FLOOR: u32 = 32;

/// A stream pick's price for a call's group of `members` batches made under
/// `cut` (`BLOOMERY_PREFILL_CUT`): the group's floor and the scale its first
/// member's counts are read at, in units of [`T_MAX`] rows, a unit being the
/// batches of `cut` positions that make [`T_MAX`], to the nearest whole batch.
/// A batch is priced by the cut it was made under, not by the rows it
/// carries: a call's only or last batch is short of its cut (a 512-id
/// prompt's call carries 511 ids, a short prompt fewer) and is the unit a full
/// one is. At the default cut a batch is one unit, the floor is
/// [`STREAM_FLOOR`] per member and the counts are the batch's own; under a cut
/// that divides [`T_MAX`] a group of cut batches is one unit, 2 x 256 priced as
/// 1 x 512.
fn stream_price(cut: usize, members: usize) -> (u32, u32) {
    let unit = u32::try_from((T_MAX + cut / 2) / cut.max(1))
        .unwrap_or(u32::MAX)
        .max(1);
    let members = u32::try_from(members).unwrap_or(u32::MAX);
    (STREAM_FLOOR.saturating_mul(members).div_ceil(unit), unit)
}

const WHAT: &str = "deepseek41 prefill";

/// How a prompt is fed (`BLOOMERY_PREFILL`, [`super::BodyLevers::prefill`]):
/// in batches ([`prefill`]) or one decode step per id — the same-binary timing
/// arm, which is the decode step and not a second implementation.
pub use runtime::prompt::PrefillMode;

/// The kind of a media span's position, the reference's
/// `image_token_types` (`IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END`):
/// whether the span carries a learned delimiter row there or an aligner row.
/// Every kind takes one engine rule — the given embedding row, the pick with
/// `exp_probs_b_vl`, a DEAD engram hash — so the kinds are the caller's
/// splice, checked once at the entry ([`prefill_media`]) and read by no
/// launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaKind {
    /// `IMAGE_START`: the span's first position, the `image_start` row.
    Start,
    /// `IMAGE`: an aligner row, in reading order.
    Image,
    /// `IMAGE_NEWLINE`: a grid row's last position, the `image_newline` row.
    NewLine,
    /// `IMAGE_END`: the span's last position, the `image_end` row.
    End,
}

/// One media span of a [`prefill_media`] call: the common span (its positions `at` in the call's
/// ids and the bf16 row of each of them, `n_embd` values, the aligner's or a learned delimiter's, as
/// the reference's merge casts them) and each position's kind. The engine reads the positions and
/// the rows; the kinds are checked against the reference's splice shape.
#[derive(Clone)]
pub struct Span41<'a> {
    pub span: MediaSpan<'a>,
    /// The kind of each of the span's positions, `at.len()` of them.
    pub kinds: &'a [MediaKind],
}

impl fmt::Debug for Span41<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Span41")
            .field("span", &self.span)
            .field("kinds", &self.kinds.len())
            .finish()
    }
}

/// A call's media spans, checked ([`Body::check_media`]) and made absolute:
/// the rows the batches stage and the dead ranges every plan of the call
/// takes.
pub(crate) struct CallMedia<'a> {
    /// The file's `n_embd`, the width of a row.
    n_embd: usize,
    /// Per span: its absolute positions and the common span over them, whose
    /// `at` is absolute too.
    spans: Vec<(Range<u32>, MediaSpan<'a>)>,
}

impl CallMedia<'_> {
    /// The spans' absolute position ranges, as the planner takes them: the
    /// call's dead positions.
    fn dead(&self) -> Vec<Range<u32>> {
        self.spans.iter().map(|(at, _)| at.clone()).collect()
    }

    /// Whether position `p` carries a media row.
    fn is_media(&self, p: u32) -> bool {
        self.spans.iter().any(|(at, _)| at.contains(&p))
    }

    /// The row of position `p` (`n_embd` bf16 values); `None` off the spans.
    fn row(&self, p: u32) -> Option<&[u16]> {
        let (_, span) = self.spans.iter().find(|(at, _)| at.contains(&p))?;
        span.row(p as usize, self.n_embd)
    }
}

/// Make the batch's buffers: the one maker, a load-time call — a prompt
/// call ([`prefill`]) on a body without them is refused by name, so no call
/// loads a module or allocates. A load with an expert tier and the batch feed
/// makes them itself ([`super::Body::open_placed_tiered`]), before a draft
/// can attach its feature tap ([`attach_features`]); a call after the attach
/// gives the held buffers the tap's rows, which a call that hands features
/// over needs (refused by name without them). Once the buffers hold what the
/// body's tap needs, a call does nothing.
///
/// A file whose attention tensors are in formats the batch's launches do not
/// read (`AttnChain::batch_formats`) is fed as steps instead: the body's feed
/// becomes [`PrefillMode::Steps`], no buffers are made, and the refusal that
/// decided it is [`Body::batch_refusal`]. Under a residency the steps feed
/// is refused, so the load is refused by name with both facts.
pub fn prepare_prefill(m: &mut Deepseek41Model) -> Result<(), GpuError> {
    let (gpu, w, body) = m.body_parts(WHAT)?;
    match body.attn.batch_formats(w) {
        Ok(()) => body.make_batch_once(gpu, w),
        Err(why) => body.feed_steps_for(&why),
    }
}

/// Make the prompt batch's media half ([`prepare_prefill`]'s buffers first,
/// then [`MediaBatch`]): the one maker, a load-time call — a media call
/// ([`prefill_media`]) on a body without it is refused by name. Text loads
/// never call it, so their buffers and bytes are the text load's own.
pub fn prepare_media(m: &mut Deepseek41Model) -> Result<(), GpuError> {
    let (gpu, w, body) = m.body_parts(WHAT)?;
    body.make_media_once(gpu, w)
}

/// Feed `ids` from the model's position on as [`batches`] and return the
/// greedy token after the last of them; the model stands `ids.len()`
/// positions on. See the module comment.
pub fn prefill(m: &mut Deepseek41Model, ids: &[u32]) -> Result<u32, GpuError> {
    headed(feed(
        m,
        ids,
        None,
        &mut |_, _| Ok(()),
        None,
        CallEnd::Argmax,
    ))
}

/// [`prefill`] with no head: the last group reads its fault word as every
/// group does and runs no head over the last row, for a prompt part whose
/// token nothing reads.
pub fn prefill_unread(m: &mut Deepseek41Model, ids: &[u32]) -> Result<(), GpuError> {
    feed(m, ids, None, &mut |_, _| Ok(()), None, CallEnd::Unread).map(|_| ())
}

/// The token of a call that ran its head, which every such call returns.
fn headed(token: Result<Option<u32>, GpuError>) -> Result<u32, GpuError> {
    token?.ok_or(GpuError::State {
        what: WHAT,
        missing: "the head of the group that holds the prompt's last position",
    })
}

/// How many batches a call of `n` positions runs at the default cut:
/// `⌈n / T_MAX⌉`. A body loaded under `BLOOMERY_PREFILL_CUT` runs
/// [`BodyLevers::batch_count`], which a reader of a loaded body's calls
/// takes instead.
#[must_use]
pub fn batch_count(n: usize) -> usize {
    n.div_ceil(T_MAX)
}

/// The batches a call of `n` positions from `first` runs at the default cut:
/// [`batch_count`] of them ([`runtime::prompt::batches`] at [`T_MAX`]
/// positions). A loaded body's calls run [`BodyLevers::batches`].
#[must_use]
pub fn batches(first: usize, n: usize) -> Vec<Range<usize>> {
    runtime::prompt::batches(first, n, T_MAX)
}

impl BodyLevers {
    /// How many batches a call of `n` positions runs under the lever's cut:
    /// `⌈n / cut⌉`.
    #[must_use]
    pub fn batch_count(&self, n: usize) -> usize {
        n.div_ceil(self.cut)
    }

    /// The batches a call of `n` positions from `first` runs under the
    /// lever's cut: [`BodyLevers::batch_count`] of them
    /// ([`runtime::prompt::batches`] at `cut` positions). The owner of a
    /// call's cut: the call, its plan and the hole it leaves read it here.
    #[must_use]
    pub fn batches(&self, first: usize, n: usize) -> Vec<Range<usize>> {
        runtime::prompt::batches(first, n, self.cut)
    }
}

/// A prompt call's plan as its enqueue runs it: the batches ([`batches`]),
/// the chunks each cuts into ([`chunks`]), the triangle's needs
/// ([`super::ced`]), and through its methods the groups under a group lever
/// ([`groups`]), the chunks each layer-batch starts at ([`lb_starts`]) and the
/// sub-blocks the batch-wide projections run over ([`CallPlan::sub_blocks`])
/// — the functions a call's enqueue runs by, so a printed plan is the call's.
/// The plain call's: a call that hands its features over widens the tapped
/// layers' blocks ([`FeatureRows`]).
#[derive(Clone, Debug)]
pub struct CallPlan {
    /// `BLOOMERY_PREFILL_GROUP`: the batches a group holds.
    pub group: usize,
    /// `BLOOMERY_PREFILL_CUT`: the positions a batch holds at most.
    pub cut: usize,
    /// The window ring's rows, which the triangle's latent starts reach back.
    pub ring: usize,
    pub ced: CedState,
    pub batches: Vec<Range<usize>>,
    /// Per batch, its chunks.
    pub cuts: Vec<Vec<Range<usize>>>,
    pub need: Need,
    /// Per layer index, whether a sub-block of its block attends in one launch
    /// ([`LayerKind::one_launch`] in a call that runs in bulk).
    one_launch: Vec<bool>,
}

impl CallPlan {
    fn new(
        ced: &Ced,
        ring: usize,
        levers: &BodyLevers,
        layers: &[LayerKind],
        (first, n): (usize, usize),
    ) -> CallPlan {
        let batches = levers.batches(first, n);
        let starts: Vec<usize> = batches.iter().map(|r| r.start).collect();
        let need = ced.need(first, first + n, &starts, None);
        let cuts = batches.iter().map(|r| chunks(r.start, r.len())).collect();
        CallPlan {
            group: levers.group,
            cut: levers.cut,
            ring,
            ced: ced.state(),
            batches,
            cuts,
            need,
            one_launch: layers
                .iter()
                .map(|k| bulk::asked(levers, n) && k.one_launch())
                .collect(),
        }
    }

    /// The call's groups under a lever of `g`, as ranges of its batches.
    #[must_use]
    pub fn groups(&self, g: usize) -> Vec<Range<usize>> {
        groups(self.batches.len(), g)
    }

    /// The call's groups under every lever a body takes, `1 ..= GROUP_MAX`.
    #[must_use]
    pub fn every_group(&self) -> Vec<(usize, Vec<Range<usize>>)> {
        (1..=GROUP_MAX).map(|g| (g, self.groups(g))).collect()
    }

    /// Layer index `i` over batch `b`: the chunk its latent part starts at
    /// and the chunk its block starts at, the batch's chunk count for none.
    /// Panics past the call's batches.
    #[must_use]
    pub fn starts(&self, b: usize, i: usize) -> (usize, usize) {
        lb_starts(&self.need, i, &self.cuts[b])
    }

    /// The sub-blocks the projections of layer index `i` run over in batch
    /// `b`: its latent part's and its block's. Panics past the call's batches
    /// or layers.
    #[must_use]
    pub fn sub_blocks(&self, b: usize, i: usize) -> (Vec<Range<usize>>, Vec<Range<usize>>) {
        let (cuts, (run, full)) = (&self.cuts[b], self.starts(b, i));
        (
            SubBlocks::new(cuts, run, full, false).collect(),
            SubBlocks::new(cuts, full, cuts.len(), self.one_launch[i]).collect(),
        )
    }
}

impl BodyLevers {
    /// The plan of a prompt call of `n` positions from `first`, on the body
    /// these levers load from `hp` with caches of `ctx_max` positions — its
    /// rings `ctx_max.min(hp.window)` rows, as the body makes them — with no
    /// card: what a call would run, before a load.
    #[must_use]
    pub fn call_plan(&self, hp: &Hparams, ctx_max: usize, first: usize, n: usize) -> CallPlan {
        let ring = ctx_max.min(hp.window);
        let ced = Ced::new(&super::ced::CedLayer::table(hp), ring, self.ced);
        CallPlan::new(&ced, ring, self, &hp.layers, (first, n))
    }
}

/// The chunks of `cuts` layer index `i` runs under `need`: its latent part
/// from the first chunk it runs at all, its block from the first it runs
/// whole — `cuts.len()` for none. A call's enqueue and its plan both read it.
fn lb_starts(need: &Need, i: usize, cuts: &[Range<usize>]) -> (usize, usize) {
    let from = |runs: fn(Mode) -> bool| {
        cuts.iter()
            .position(|r| runs(need.mode(i, r.start)))
            .unwrap_or(cuts.len())
    };
    (from(|m| m != Mode::None), from(|m| m == Mode::Full))
}

/// The queue entries one layer-batch of a prompt call enqueued — launches,
/// copies, event records, stream waits — counted where they were enqueued
/// ([`Body::prefill_counts`]), and its times, which [`PrefillStats`]' are the
/// sums of.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LbCount {
    /// The batch's index in its call, and the model layer.
    pub batch: usize,
    pub layer: usize,
    /// Whether the layer ran a block of the batch: a layer-batch
    /// [`PrefillStats::layer_batches`] counts, whose shadow the card ran and
    /// whose serve the host ran.
    pub block: bool,
    /// Its route with its upload, join and tap; its shadow.
    pub route: u64,
    pub shadow: u64,
    /// Its serve's host time: the union call, and the wait on its route's
    /// copies; 0 without a block.
    pub union_ns: u64,
    pub wait_ns: u64,
    /// With card timing on ([`Body::set_prefill_card_timing`]), its event
    /// pairs: its first launch to its route's copies (its attention alone
    /// without a block), and its shadow where it has a block.
    pub card_out_ms: Option<f64>,
    pub card_in_ms: Option<f64>,
}

impl LbCount {
    /// The count with its times left out.
    #[must_use]
    pub fn untimed(&self) -> LbCount {
        LbCount {
            batch: self.batch,
            layer: self.layer,
            block: self.block,
            route: self.route,
            shadow: self.shadow,
            ..LbCount::default()
        }
    }
}

/// The queue entries one batch's first steps enqueued: its chunks' words
/// gathered and its embedding broadcast.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrontCount {
    pub batch: usize,
    pub entries: u64,
}

/// The last prompt call's counts, per batch and per layer-batch, in the order
/// its groups ran them ([`Body::prefill_counts`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PromptCounts {
    pub front: Vec<FrontCount>,
    pub lbs: Vec<LbCount>,
}

/// How far a split's time may sit from the sum of its layer-batches' before
/// [`PromptCounts::check_split`] refuses it: float sums in two orders.
pub const SPLIT_SUM_MS: f64 = 0.1;

impl PromptCounts {
    /// The counts with every layer-batch's times left out: what two runs of
    /// one call share.
    #[must_use]
    pub fn untimed(&self) -> PromptCounts {
        PromptCounts {
            front: self.front.clone(),
            lbs: self.lbs.iter().map(LbCount::untimed).collect(),
        }
    }

    /// Hold `s` to these counts when it was timed on the card: `s` covers
    /// this call alone — its batches and layer-batches — and its union, wait
    /// and card times are each the sum of the layer-batches' within
    /// [`SPLIT_SUM_MS`], so a reader of the per-layer-batch records reads the
    /// split's times. Refused by name otherwise; an untimed `s` is not held.
    pub fn check_split(&self, s: &PrefillStats) -> Result<(), GpuError> {
        const WHAT: &str = "PromptCounts::check_split";
        if !s.card_timed {
            return Ok(());
        }
        let blocks = self.lbs.iter().filter(|c| c.block).count();
        if s.batches != self.front.len() as u64 || s.layer_batches != blocks as u64 {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "the split covers {} batches and {} layer-batches, the counts the last \
                     call's {} and {blocks}: take the stats once per call",
                    s.batches,
                    s.layer_batches,
                    self.front.len()
                ),
            });
        }
        fn ms(ns: u64) -> f64 {
            ns as f64 / 1e6
        }
        let sum = |f: fn(&LbCount) -> f64| self.lbs.iter().map(f).sum::<f64>();
        let sums = [
            ("union_ms", ms(s.union_ns), sum(|c| ms(c.union_ns))),
            ("wait_ms", ms(s.wait_ns), sum(|c| ms(c.wait_ns))),
            (
                "card_out_ms",
                s.card_out_ms,
                sum(|c| c.card_out_ms.unwrap_or(0.0)),
            ),
            (
                "card_in_ms",
                s.card_in_ms,
                sum(|c| c.card_in_ms.unwrap_or(0.0)),
            ),
        ];
        for (name, split, lbs) in sums {
            if (split - lbs).abs() > SPLIT_SUM_MS || !(split - lbs).is_finite() {
                return Err(GpuError::Shape {
                    what: WHAT,
                    detail: format!(
                        "the split's {name} is {split:.3}, its {} layer-batches' sum {lbs:.3}: \
                         more than {SPLIT_SUM_MS} ms apart",
                        self.lbs.len()
                    ),
                });
            }
        }
        let untimed = self
            .lbs
            .iter()
            .find(|c| c.card_out_ms.is_none() || c.card_in_ms.is_some() != c.block);
        if let Some(c) = untimed {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "layer {} of batch {} (block {}) was not timed as the split was: card_out \
                     {:?}, card_in {:?}",
                    c.layer, c.batch, c.block, c.card_out_ms, c.card_in_ms
                ),
            });
        }
        Ok(())
    }
}

/// Which sub-layer a [`BatchSeam`] follows. A media call
/// ([`prefill_media_observed`]) also shows the two seams a decode step has no
/// counterpart of, which a text call's observer, pairing its seams with the
/// steps', never sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchSeamKind {
    /// A batch's first steps, before the first layer: the streams and the
    /// layer-0 fold the embedding broadcast wrote. Media calls only.
    Front,
    Engram,
    Attn,
    /// A MoE sub-layer's route of its block, before the shadow: its
    /// [`BatchSeam::route`]. Media calls only.
    Route,
    Ffn,
}

/// A point of a batch, shown to the observer of [`prefill_observed`] once
/// the launches before it are enqueued: the streams the sub-layer `kind` of
/// layer `layer` left for the tokens it ran, `tokens` of them from the
/// batch's token `at`, position `first` — `4 · n_embd` a token, the batch's
/// token `t` at `t · 4 · n_embd` — and the fold the next sub-layer reads
/// where there is one.
pub struct BatchSeam<'a> {
    pub kind: BatchSeamKind,
    pub layer: usize,
    pub first: u32,
    pub at: usize,
    pub tokens: usize,
    pub streams: &'a DeviceBuffer<f32>,
    pub fold: Option<&'a DeviceBuffer<f32>>,
    /// After an attention sub-layer: the piece's buffers as its last chunk
    /// left them.
    pub attn: Option<AttnTaps<'a>>,
    /// At a route seam: the route's buffers.
    pub route: Option<RouteTap<'a>>,
}

/// A layer-batch's route at its [`BatchSeamKind::Route`] seam, for a reader
/// that runs the selection again on the host: the router's score of every
/// expert for the block's tokens (`probs`, [`N_EXPERT`] a token from the
/// block's first, the seam's `at`) and their [`N_USED`] ids (`ids`, from the
/// batch's token 0). The route buffers every batch of a group shares: the
/// next route rewrites them.
pub struct RouteTap<'a> {
    pub probs: &'a DeviceBuffer<f32>,
    pub ids: &'a DeviceBuffer<u32>,
}

/// [`prefill_observed`]'s observer.
pub type BatchObserver<'a> = dyn FnMut(&Gpu, BatchSeam<'_>) -> Result<(), GpuError> + 'a;

/// [`prefill`], showing `observe` each [`BatchSeam`] of every batch as its
/// launches are enqueued: a gate reads the streams there after it
/// synchronizes, and names the first seam where a batch leaves the steps.
pub fn prefill_observed(
    m: &mut Deepseek41Model,
    ids: &[u32],
    observe: &mut BatchObserver<'_>,
) -> Result<u32, GpuError> {
    headed(feed(m, ids, None, observe, None, CallEnd::Argmax))
}

/// Feed `ids` with `media` from the model's position on: the batched call of
/// [`prefill`], where each span position takes its given bf16 row instead of
/// `token_embd`'s, picks its experts with `exp_probs_b_vl` (its weights from
/// the unbiased scores, as every token's), and takes zero engram rows — its
/// hash DEAD, and the lookback of the positions after it padded from it on,
/// the reference's blocked chain, which the history keeps for the steps
/// after the call. A text position before the first span is what
/// [`prefill`] gives it. Returns the greedy token after the last id.
/// Refused by name: under the steps feed, while a route trace is attached, a
/// span the call does not hold whole, a span of another shape, and on a body
/// without the media buffers ([`prepare_media`]).
pub fn prefill_media(
    m: &mut Deepseek41Model,
    ids: &[u32],
    media: &[Span41<'_>],
) -> Result<u32, GpuError> {
    feed_media(m, ids, media, None, &mut |_, _| Ok(()))
}

/// [`prefill_media`], showing `observe` each [`BatchSeam`] of every batch as
/// its launches are enqueued, the media call's own front and route seams
/// ([`BatchSeamKind::Front`], [`BatchSeamKind::Route`]) among them.
pub fn prefill_media_observed(
    m: &mut Deepseek41Model,
    ids: &[u32],
    media: &[Span41<'_>],
    observe: &mut BatchObserver<'_>,
) -> Result<u32, GpuError> {
    feed_media(m, ids, media, None, observe)
}

/// [`prefill_media`]'s entry: the call's media checked once, then [`feed`]
/// with it. No spans is [`prefill`]'s numbers under a media call's seams.
fn feed_media(
    m: &mut Deepseek41Model,
    ids: &[u32],
    media: &[Span41<'_>],
    features: Option<FeatureRows<'_>>,
    observe: &mut BatchObserver<'_>,
) -> Result<u32, GpuError> {
    let first = m.pos() as usize;
    let call = m
        .body_parts(WHAT)
        .and_then(|(_, _, body)| body.check_media(first, ids, media))?;
    headed(feed(
        m,
        ids,
        features,
        observe,
        Some(&call),
        CallEnd::Argmax,
    ))
}

impl MediaBody for Body {
    type Span<'a> = Span41<'a>;

    fn media_span<'s>(s: &'s Span41<'_>) -> &'s MediaSpan<'s> {
        &s.span
    }

    /// The steps feed: a span's rows have no step path, and the call's batches are the only
    /// place they enter.
    fn media_refusal(m: &Deepseek41Model, spans: usize) -> Option<String> {
        (m.body(WHAT).ok()?.prefill_mode() == PrefillMode::Steps).then(|| {
            format!(
                "a prompt with {spans} media spans under BLOOMERY_PREFILL=steps: a span's rows \
                 enter only through the batched call (BLOOMERY_PREFILL=batch)"
            )
        })
    }

    /// [`prefill_media`].
    fn prefill_media(
        m: &mut Deepseek41Model,
        ids: &[u32],
        spans: &[Span41<'_>],
    ) -> Result<u32, GpuError> {
        prefill_media(m, ids, spans)
    }
}

/// Where [`prefill_with`] hands the feature rows: the first position they
/// hold, then one row of the tap's width per position, in order.
pub type FeatureSink<'a> = &'a mut dyn FnMut(u32, &[f32]) -> Result<(), GpuError>;

/// The feature rows a reader of a prompt call keeps: those of the call's
/// last `window` positions (all of them in a shorter call) — a draft's
/// `attention.sliding_window`, whose window-only layers hold no older row —
/// handed to `sink` in position order, one call per batch that holds any.
pub struct FeatureRows<'a> {
    pub window: usize,
    pub sink: FeatureSink<'a>,
}

/// [`prefill`], handing `features` the rows it keeps once each batch has
/// run; the tapped layers run their blocks over those positions. Refused
/// with `features` and no tap.
pub fn prefill_with(
    m: &mut Deepseek41Model,
    ids: &[u32],
    features: Option<FeatureRows<'_>>,
) -> Result<u32, GpuError> {
    headed(feed(
        m,
        ids,
        features,
        &mut |_, _| Ok(()),
        None,
        CallEnd::Argmax,
    ))
}

/// A part of a prompt call, which the next prompt call of the body runs
/// ([`prompt_part`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CallPart {
    /// The whole call's positions.
    call: Range<usize>,
    /// The part's.
    run: Range<usize>,
}

/// Name the model's next prompt call the part from `at`, its position, of the
/// text call of positions `call`, and return where that part ends: with the
/// call's pass that makes it [`Body::part_ids`] ids, or with the call. The
/// caller feeds exactly those ids next ([`prefill`], or [`prefill_unread`] for
/// a part that does not end the call) and names every part of the call this
/// way, the last one too.
///
/// The parts run the batches of the whole call under its needs, leave its one
/// hole, and pick the card's experts once, behind the last part, by the rows
/// the whole call's last passes routed. Each opens and gives back the bulk
/// pass's room by itself. Until the last one ran the sequence takes no step,
/// no pass and no save, and a cut goes back to the call's start
/// ([`Body::keep_why`]).
///
/// # Errors
/// By name: a model that does not stand at `at`, and an `at` that is neither
/// the start of `call` nor where its last part ended.
pub fn prompt_part(
    m: &mut Deepseek41Model,
    call: Range<usize>,
    at: usize,
) -> Result<usize, GpuError> {
    let pos = m.pos() as usize;
    let (_, _, body) = m.body_parts(WHAT)?;
    let goes_on = match body.seq.open.as_ref() {
        Some(open) => open.call == call,
        None => at == call.start,
    };
    if pos != at || !call.contains(&at) || !goes_on {
        return Err(GpuError::Shape {
            what: WHAT,
            detail: format!(
                "a part from {at} of a call {call:?}, the model at {pos} with the call {:?} open",
                body.seq.open.as_ref().map(|o| &o.call)
            ),
        });
    }
    let end = body.part_end(&call, at)?;
    body.part = Some(CallPart { call, run: at..end });
    Ok(end)
}

/// Where a part ends whose call has the batches `runs` left: behind `passes`
/// groups of `group` batches, a lone last one joined ([`groups`]), or with the
/// last batch; `None` of no batch. A call cut there runs the groups it runs
/// whole.
fn part_of(runs: &[Range<usize>], group: usize, passes: usize) -> Option<usize> {
    let cut = groups(runs.len(), group);
    let last = cut.get(passes.max(1) - 1).or(cut.last())?;
    Some(runs.get(last.clone())?.last()?.end)
}

/// The prompt call: the groups of `ids`' batches, the last group running the
/// head over the last row when `end` runs it ([`CallEnd::head`]: the token
/// after the call; `None` without the head). Where [`prompt_part`] named the
/// ids a part of a longer call, the groups of that call the part holds.
fn feed(
    m: &mut Deepseek41Model,
    ids: &[u32],
    features: Option<FeatureRows<'_>>,
    observe: &mut BatchObserver<'_>,
    media: Option<&CallMedia<'_>>,
    end: CallEnd,
) -> Result<Option<u32>, GpuError> {
    // The census of every call before this one is on disk once it starts (a no-op with the
    // census off).
    m.body(WHAT)?.flush_census()?;
    let head = end.head();
    if ids.is_empty() {
        return Err(GpuError::Shape {
            what: WHAT,
            detail: "a prompt of no ids".to_string(),
        });
    }
    let at = m.pos() as usize;
    let to = at + ids.len();
    let plain = features.is_none() && media.is_none();
    let (_, _, body) = m.body_parts(WHAT)?;
    let call = body.call_of(at..to, plain)?;
    let runs = body.levers.batches(call.start, call.len());
    let starts: Vec<usize> = runs.iter().map(|r| r.start).collect();
    // The call's batches the ids are: all of them but for a part's.
    let mine = starts.partition_point(|&s| s < at)..starts.partition_point(|&s| s < to);
    let (window, mut sink) = match features {
        Some(f) => (Some(f.window), Some(f.sink)),
        None => (None, None),
    };
    let group = {
        let (gpu, w, body) = m.body_parts(WHAT)?;
        body.begin_call(&call, at, &starts, window)?;
        if body.bulk_open(gpu, w, (call.len(), call.end), media.is_some())? {
            body.bulk_goes_on();
        } else {
            body.stream_begin(gpu, ids.len())?;
        }
        let group = body.batch_mut()?.group;
        // The call's spans join the history before its positions do, so
        // every chunk plans them dead; a call taken back drops them with its
        // positions (`History::truncate`).
        if let Some(call) = media {
            body.seq.history.extend_media(&call.dead());
        }
        group
    };
    let mut token = None;
    // The groups of what the call has left, up to the part's end.
    for g in groups(runs.len() - mine.start, group) {
        let g = mine.start + g.start..mine.end.min(mine.start + g.end);
        let rs = runs.get(g.clone()).unwrap_or(&[]);
        let (Some(b), Some(e)) = (rs.first().map(|r| r.start), rs.last().map(|r| r.end)) else {
            break;
        };
        let ends = e == call.end;
        let headed = head && ends;
        let ran = m
            .run_rows(e - b, WHAT, |gpu, w, body, head, _| {
                body.enqueue_group(
                    gpu,
                    w,
                    head,
                    GroupRun {
                        ids: &ids[b - at..e - at],
                        runs: rs,
                        batch: g.start - mine.start,
                        ends,
                        last: headed,
                        media,
                    },
                    observe,
                )
            })
            .and_then(|t| {
                if let Some(f) = sink.as_mut() {
                    let (gpu, _, body) = m.body_parts(WHAT)?;
                    for (set, r) in rs.iter().enumerate() {
                        if let Some((at, rows)) = body.batch_features(gpu, set, r.clone())? {
                            f(at, rows)?;
                        }
                    }
                }
                Ok(t)
            });
        match ran {
            Ok(t) => token = t,
            Err(e) => {
                let e = stream_failed(m, e);
                return Err(take_back(m, call.start, e));
            }
        }
    }
    let done = match (head, token) {
        (true, None) => Err(GpuError::State {
            what: WHAT,
            missing: "the head of the group that holds the prompt's last position",
        }),
        (_, token) => Ok(token),
    };
    let ended = call_ended(m, done.is_ok(), (to < call.end).then(|| call.clone()));
    match (done, ended) {
        (Ok(t), Ok(())) => Ok(t),
        (Ok(_), Err(e)) => Err(take_back(m, call.start, e)),
        (Err(e), _) => Err(take_back(m, call.start, e)),
    }
}

/// The call's way of taking experts ended, its placement `kept` for the
/// decode after it: the bulk pass's room given back ([`Body::bulk_close`]),
/// or the host streaming ([`Body::stream_end`]). Behind a part that leaves
/// some of the call `rest` the pick of the bulk pass waits for the last part,
/// and the sequence stands in that call ([`OpenCall`]).
fn call_ended(
    m: &mut Deepseek41Model,
    kept: bool,
    rest: Option<Range<usize>>,
) -> Result<(), GpuError> {
    let (gpu, w, body) = m.body_parts(WHAT)?;
    let bulk = body.bulk_close(gpu, w, kept && rest.is_none())?;
    body.stream_end(gpu, kept)?;
    // A call that failed is still open where an earlier part left it, until it is taken back.
    if kept {
        let tails = if bulk { body.bulk_tails() } else { Vec::new() };
        body.seq.open = rest.map(|call| OpenCall { call, tails });
    }
    Ok(())
}

/// A call that failed with `e`: its room given back, and under host streaming
/// the machine's call ended, each layer back at the set the call started
/// with. A failure to end it is named beside `e`; a fault stays `e`.
fn stream_failed(m: &mut Deepseek41Model, e: GpuError) -> GpuError {
    let ended = call_ended(m, false, None);
    match ended {
        Ok(()) => e,
        Err(_) if matches!(e, GpuError::Fault { .. }) => e,
        Err(s) => GpuError::Shape {
            what: WHAT,
            detail: format!("a prompt call failed ({e}), and ending it failed too ({s})"),
        },
    }
}

/// A call that failed with `e`: its positions taken back, so the model
/// stands where the call found it at `first` — or, when the compressor
/// state no longer holds `first`'s group, at the cut [`Body::keep_point`]
/// grants below it, which the error then names. A fault poisons the model
/// and is returned as it came: nothing runs on it until a reset.
fn take_back(m: &mut Deepseek41Model, first: usize, e: GpuError) -> GpuError {
    if matches!(e, GpuError::Fault { .. }) || m.poisoned().is_some() {
        return e;
    }
    let kept = match m.body(WHAT) {
        Ok(body) => body.keep_point(first),
        Err(b) => return b,
    };
    let Ok(to) = u32::try_from(kept) else {
        return e;
    };
    match m.rollback(to) {
        Ok(()) if kept == first => e,
        Ok(()) => GpuError::Shape {
            what: WHAT,
            detail: format!(
                "a prompt call from position {first} failed ({e}); its positions are taken back \
                 and the model stands at {kept}, the cut the caches grant"
            ),
        },
        Err(r) => GpuError::Shape {
            what: WHAT,
            detail: format!(
                "a prompt call from position {first} failed ({e}), and taking it back failed \
                 too ({r})"
            ),
        },
    }
}

/// `group`, `BLOOMERY_PREFILL_GROUP` — the batches a group holds; 1 runs each
/// batch alone, every layer of it before the next batch's first — refused by
/// name, with its value, unless it is from 1 to [`GROUP_MAX`].
pub(super) fn check_group(group: usize) -> Result<(), GpuError> {
    runtime::prompt::check_group(group, GROUP_MAX).map_err(|r| GpuError::Shape {
        what: GROUP_LEVER,
        detail: r.to_string(),
    })
}

/// The largest `BLOOMERY_PREFILL_GROUP`: the lever registry's, the most its
/// row's kind takes.
const GROUP_MAX: usize = bloomery_levers::PREFILL_GROUP_MAX as usize;
const _: () = assert!(GROUP_MAX as u64 == bloomery_levers::PREFILL_GROUP_MAX);

mod ahead;
mod bulk;
pub use bulk::BULK_FROM;
pub(super) use bulk::{Bulk, check_bulk};
use model::arch::deepseek41::batch::bulk_room;

use ahead::{RowStage, RowsAhead, SiteRun};

/// `cut`, `BLOOMERY_PREFILL_CUT` — the positions a batch holds at most —
/// refused by name, with its value, unless it is from 1 to [`T_MAX`], the
/// rows the batch's buffers have.
pub(super) fn check_cut(cut: usize) -> Result<(), GpuError> {
    if (1..=T_MAX).contains(&cut) {
        Ok(())
    } else {
        Err(GpuError::Shape {
            what: CUT_LEVER,
            detail: format!("{cut} positions, where a batch holds 1 to {T_MAX}"),
        })
    }
}

/// The lever whose value [`check_cut`] refuses.
const CUT_LEVER: &str = "BLOOMERY_PREFILL_CUT";

/// A batch's own buffers in its group: per token its streams and folds, as
/// its last sub-layer left them; per indexer layer its list, [`T_MAX`] tokens' entries; with
/// a feature tap, per token its row.
struct BatchSet {
    hc: DeviceBuffer<f32>,
    folds: DeviceBuffer<f32>,
    lists: Vec<DeviceBuffer<u32>>,
    taps: Option<DeviceBuffer<f32>>,
}

/// The streams and folds a sub-layer of a batch writes, then trades for the
/// set's own ([`Batch::spares`]).
struct Spare {
    hc: DeviceBuffer<f32>,
    folds: DeviceBuffer<f32>,
}

impl Spare {
    /// The buffers a sub-layer of `own` wrote for the ones it read: the
    /// streams, and with `folds` the folds.
    fn trade(&mut self, own: &mut BatchSet, folds: bool) {
        std::mem::swap(&mut self.hc, &mut own.hc);
        if folds {
            std::mem::swap(&mut self.folds, &mut own.folds);
        }
    }

    fn device_bytes(&self) -> usize {
        self.hc.num_bytes() + self.folds.num_bytes()
    }
}

impl BatchSet {
    /// A batch's feature rows for a tap of `width` values a row: [`T_MAX`]
    /// rows; none without a tap (`width` 0). Batch sets made before the tap
    /// get theirs from [`Body::complete_batch_taps`].
    fn tap_rows(stream: &CudaStream, width: usize) -> Result<Option<DeviceBuffer<f32>>, GpuError> {
        (width > 0)
            .then(|| DeviceBuffer::<f32>::zeroed(stream, T_MAX * width))
            .transpose()
            .map_err(GpuError::from)
    }

    fn device_bytes(&self) -> usize {
        self.hc.num_bytes()
            + self.folds.num_bytes()
            + self
                .lists
                .iter()
                .map(DeviceBuffer::num_bytes)
                .sum::<usize>()
            + self.taps.as_ref().map_or(0, DeviceBuffer::num_bytes)
    }
}

/// The batch's buffers: see the module comment. Made once, for groups of up
/// to `sets.len()` batches.
pub(super) struct Batch {
    /// `BLOOMERY_PREFILL_GROUP` as the buffers were made for it.
    group: usize,
    /// Where a chunk image's fields lie, a seat a pool worker to build images
    /// in, every batch's chunk images laid end to end on the host —
    /// [`CHUNKS_MAX`] a batch — and their card copy.
    layout: ImageLayout,
    seats: Vec<Mutex<PlanSeat>>,
    images: Vec<u32>,
    params: DeviceBuffer<u32>,
    /// The attention piece over images of [`CHUNK`] tokens, a row of words
    /// per chunk of every batch of a group, and its batch-wide buffers.
    attn: AttnChain,
    proj: AttnBatch,
    glue: GlueBatch,
    ffn: FfnBatch,
    /// Per batch of a group, its own buffers.
    sets: Vec<BatchSet>,
    /// What the sets' sub-layers write: a set's own, or in a bulk load one for
    /// all ([`batch41::set_spares`]). A sub-layer reads its set's buffers,
    /// writes the spare's in the body stream's order and trades them; a
    /// branch's reads of a set's buffers are waited for by the launch before
    /// the trade.
    spares: Vec<Spare>,
    /// A chunk's latent rows, or a sub-block's, before their commit, row `p %
    /// rows` for position `p` ([`batch41::staging_rows`]).
    staging: DeviceTensor<u16>,
    /// A batch's feature rows on the host.
    taps_host: Vec<f32>,
    /// The host and card time of the batches since the last
    /// [`Body::take_prefill_stats`].
    stats: PrefillStats,
    /// Whether each layer-batch's card work is timed by events
    /// ([`CARD_MARKS`] a layer of each batch of a group, recorded only while
    /// this is on).
    card_timing: bool,
    card_marks: Vec<CudaEvent>,
    /// Per batch of a group, per layer: whether the last group ran its block
    /// there, so its shadow pair was recorded.
    card_served: Vec<bool>,
    /// The last call's queue entries, per batch and layer-batch.
    counts: PromptCounts,
    /// The call's host streaming ([`Body::stream_begin`]).
    stream: StreamCall,
    /// The media half, made at load by [`prepare_media`]; `None` on a
    /// text-only load.
    media: Option<MediaBatch>,
    /// The buffers' parts as the batch's sizing counts them
    /// ([`batch41::prompt_parts`]), held to what was made, and the card's
    /// allocation granule they are rounded at ([`Batch::device_bytes`]).
    parts: Parts,
    granule: std::num::NonZeroU64,
}

/// Chunks a [`PlanSeat`] reads the rows of at a time: 64 tokens' reads in
/// flight a worker.
const SEAT_CHUNKS: usize = 8;

/// What one pool worker builds chunk images with: the image's builder, the
/// chunks' plans and their rows read from the file.
struct PlanSeat {
    image: StepImage,
    plans: Vec<StepPlan>,
    rows: PromptRows,
}

/// A chunk of a group as [`Body::plan_group`] builds its image: its positions,
/// and per token of it whether it is a media position (empty on a text call).
struct PlanChunk<'a> {
    at: Range<usize>,
    media: &'a [bool],
}

/// Where the engram row ids of a run of chunks go when the images leave the
/// rows out: `token` ids a token, from the run's first on, and the words an
/// image has before its rows, its last field.
struct RowIds<'a> {
    left: &'a mut [u32],
    token: usize,
    image_words: usize,
}

impl<'a> RowIds<'a> {
    /// The ids' room of the next `n` tokens.
    fn take(&mut self, n: usize) -> Result<&'a mut [u32], GpuError> {
        let left = std::mem::take(&mut self.left);
        let have = left.len();
        let (now, rest) =
            left.split_at_mut_checked(n * self.token)
                .ok_or_else(|| GpuError::Shape {
                    what: WHAT,
                    detail: format!("room for {have} engram row ids, and {n} tokens' to come"),
                })?;
        self.left = rest;
        Ok(now)
    }
}

impl PlanSeat {
    /// The images of `chunks`, consecutive positions of a call, into `out`,
    /// an image a chunk: each planned after the tokens before it (`history`,
    /// which holds the chunks' own) with the positions `dead` dead, the rows
    /// of [`SEAT_CHUNKS`] chunks read together. With `ahead`, a run of ids a
    /// token of `chunks`, their engram rows' ids go there and the images are
    /// written up to those rows, which another reads ([`ahead`]).
    fn build(
        &mut self,
        file: &Split,
        planner: &Planner,
        history: (&[u32], &[Range<u32>]),
        chunks: &[PlanChunk<'_>],
        out: &mut [&mut [u32]],
        mut ahead: Option<RowIds<'_>>,
    ) -> Result<(), GpuError> {
        let (ids, dead) = history;
        for (cs, outs) in chunks.chunks(SEAT_CHUNKS).zip(out.chunks_mut(SEAT_CHUNKS)) {
            let mut media: Vec<bool> = Vec::new();
            for (plan, c) in self.plans.iter_mut().zip(cs) {
                let (before, from) = ids.split_at(c.at.start);
                planner
                    .plan_dead_into(&from[..c.at.len()], c.at.start as u32, before, dead, plan)
                    .map_err(|e| GpuError::plan(WHAT, e))?;
                media.extend_from_slice(c.media);
            }
            let plans = &self.plans[..cs.len()];
            match &mut ahead {
                Some(a) => {
                    let tokens: usize = cs.iter().map(|c| c.at.len()).sum();
                    self.rows.fill_ids(file, plans, a.take(tokens)?)?;
                }
                None => self.rows.fill_media(file, plans, &media)?,
            }
            let mut t = 0;
            for ((plan, c), out) in self.plans.iter().zip(cs).zip(outs) {
                let at = t..t + c.at.len();
                t = at.end;
                self.image
                    .build(plan, self.rows.embd(at.clone())?, self.rows.engram(at)?)?;
                let words = ahead.as_ref().map_or(out.len(), |a| a.image_words);
                out[..words].copy_from_slice(&self.image.words()[..words]);
            }
        }
        Ok(())
    }
}

/// The prompt batch's media half, made once by [`prepare_media`]: per batch
/// of a group a row of words per token ([`T_MAX`] rows) — a media token's
/// bf16 row at its token's place, two values to a word with the low half
/// first, as the embedding broadcast's bf16 entry reads them — on the card
/// and on the host where a group packs them; and the selection bias
/// `exp_probs_b_vl`, [`N_EXPERT`] f32 a layer, read by name from the file
/// (the text plan leaves it there: its role is `Unread`).
struct MediaBatch {
    /// Words of one row: half the file's `n_embd`.
    half: usize,
    sets: Vec<MediaSet>,
    bias_vl: DeviceBuffer<f32>,
}

/// One batch of a group's media rows, card and host.
struct MediaSet {
    rows: DeviceBuffer<u32>,
    host: Vec<u32>,
}

impl MediaBatch {
    fn device_bytes(&self) -> usize {
        self.bias_vl.num_bytes() + self.sets.iter().map(|s| s.rows.num_bytes()).sum::<usize>()
    }
}

/// A call's host streaming: whether this call streams, the group it is at,
/// each pick so far with its group, and the last call's end.
#[derive(Default)]
struct StreamCall {
    on: bool,
    group: usize,
    picks: Vec<(usize, CallPick)>,
    end: Option<CallReport>,
    /// A pick's counts, one an expert of the layer.
    counts: Vec<u32>,
}

/// Events a layer-batch records while [`Body::set_prefill_card_timing`] is
/// on: before its first launch, where its route's copies to the host
/// complete (after its attention where it has no block), and before and
/// after its shadow — which, in a group, the stream reaches after the
/// previous layer-batch's upload and join.
const CARD_MARKS: usize = 4;

/// Where a batch's time went, summed over the batches since the last
/// [`Body::take_prefill_stats`]. Host times are wall clock on the calling
/// thread; the card times are event pairs on the engine stream.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PrefillStats {
    /// `BLOOMERY_PREFILL_GROUP` the batches ran under.
    pub group: usize,
    /// Batches run, and layer-batches that served the host tier; of them
    /// those of a group's first batch.
    pub batches: u64,
    pub layer_batches: u64,
    pub first_layer_batches: u64,
    /// The groups' host half before the launches ([`Body::plan_group`]):
    /// the plans, the rows — but the engram rows a bulk pass reads beside its
    /// layers ([`BulkReport::row_wait_us`]) — the images and their copy, which
    /// waits for the stream.
    pub prologue_ns: u64,
    /// The launches' enqueue with every serve in it.
    pub chain_ns: u64,
    /// Of `chain_ns`: the union calls, the waits on the route's copies and
    /// the activations' copy into the union's view; of the waits, those of a
    /// group's first batch — the layer-batches whose route the previous
    /// layer's last batch enqueued.
    pub union_ns: u64,
    pub wait_ns: u64,
    pub wait_first_ns: u64,
    pub copy_ns: u64,
    /// Card time, with [`Body::set_prefill_card_timing`] on: from each
    /// layer-batch's first launch to its route's copies (its attention alone
    /// where it has no block), and its shadow, which runs under the union;
    /// and the attention's batch-wide projection phases, summed.
    pub card_timed: bool,
    pub card_out_ms: f64,
    pub card_in_ms: f64,
    pub card_proj_ms: f64,
    /// Entries the batches put in the launch queue — launches, copies, event
    /// records, stream waits, counted where each is enqueued:
    /// those of each batch's first steps and each layer-batch's route (the
    /// engram step, the attention, the route and its copies) with its
    /// upload, join and tap, and those of each shadow.
    pub entries_route: u64,
    pub entries_shadow: u64,
    /// Of the host slots the batch services listed, those the service's
    /// exclusion set skipped (`HybridStats::batch_excluded_slots`).
    pub excluded_slots: u64,
}

impl PrefillStats {
    /// Of `chain_ns`, the time the thread spent enqueueing: the rest once
    /// the union calls, the waits and the copies are taken out.
    #[must_use]
    pub fn enqueue_ns(&self) -> u64 {
        self.chain_ns
            .saturating_sub(self.union_ns + self.wait_ns + self.copy_ns)
    }

    /// A group's sums `o` added to these; `group` stays. Every field is
    /// named, so a new sum does not compile until it is added here.
    fn add(&mut self, o: &PrefillStats) {
        let PrefillStats {
            group: _,
            batches,
            layer_batches,
            first_layer_batches,
            prologue_ns,
            chain_ns,
            union_ns,
            wait_ns,
            wait_first_ns,
            copy_ns,
            card_timed,
            card_out_ms,
            card_in_ms,
            card_proj_ms,
            entries_route,
            entries_shadow,
            excluded_slots,
        } = *o;
        self.batches += batches;
        self.layer_batches += layer_batches;
        self.first_layer_batches += first_layer_batches;
        self.prologue_ns += prologue_ns;
        self.chain_ns += chain_ns;
        self.union_ns += union_ns;
        self.wait_ns += wait_ns;
        self.wait_first_ns += wait_first_ns;
        self.copy_ns += copy_ns;
        self.card_timed |= card_timed;
        self.card_out_ms += card_out_ms;
        self.card_in_ms += card_in_ms;
        self.card_proj_ms += card_proj_ms;
        self.entries_route += entries_route;
        self.entries_shadow += entries_shadow;
        self.excluded_slots += excluded_slots;
    }
}

impl Batch {
    /// Refused by name ([`no_tap_rows`]) unless every batch set holds the
    /// feature rows of a tap of `width`: checked before a call that hands
    /// features over enqueues anything.
    fn check_taps(&self, width: usize, tiered: bool) -> Result<(), GpuError> {
        let sets = self.sets.len();
        match self
            .sets
            .iter()
            .position(|s| s.taps.as_ref().map(DeviceBuffer::len) != Some(T_MAX * width))
        {
            Some(k) => Err(no_tap_rows(k, sets, width, tiered)),
            None => Ok(()),
        }
    }

    pub(super) fn set_top_k(&mut self, gpu: &Gpu, top_k: usize) -> Result<(), GpuError> {
        self.attn.set_top_k(gpu, top_k)
    }

    /// The card bytes of the buffers: the parts the batch was made to
    /// ([`Batch::made_parts`] equal to them), rounded per buffer as the card's
    /// allocator takes them at its granule ([`Parts::card_bytes`]), and the
    /// media half's.
    fn device_bytes(&self) -> usize {
        usize::try_from(self.parts.card_bytes(self.granule)).unwrap_or(usize::MAX)
            + self.media.as_ref().map_or(0, MediaBatch::device_bytes)
    }

    /// The bytes of each part as made, by the names the sizing gives them.
    fn made_parts(&self) -> Vec<(&'static str, u64)> {
        let [words, select, scratch] = self.attn.part_bytes();
        let [rows, tiles, leg, places] = self.ffn.part_bytes();
        [
            (batch41::ATTN_WORDS, words),
            (batch41::ATTN_SELECT, select),
            (batch41::ATTN_SCRATCH, scratch),
            (batch41::PARAMS, self.params.num_bytes()),
            (batch41::GLUE, self.glue.device_bytes()),
            (batch41::FFN_ROWS, rows),
            (batch41::FFN_TILES, tiles),
            (batch41::FFN_LEG, leg),
            (batch41::FFN_PLACES, places),
            (
                batch41::SETS,
                self.sets.iter().map(BatchSet::device_bytes).sum::<usize>() + self.spare_bytes(),
            ),
            (batch41::STAGING, self.staging.buf().num_bytes()),
            (batch41::ATTN_BATCH, self.proj.device_bytes()),
        ]
        .into_iter()
        .map(|(n, b)| (n, b as u64))
        .collect()
    }

    fn spare_bytes(&self) -> usize {
        self.spares.iter().map(Spare::device_bytes).sum()
    }

    /// Of [`Batch::device_bytes`], what each batch past a group's first holds
    /// for itself: its [`BatchSet`], and its share of the spares and of the
    /// buffers laid out a batch at a time — the images' card copy, the attention's rows of
    /// words and its kept candidate lists, the rope tables and the HC_PRE
    /// results.
    fn group_bytes(&self) -> usize {
        let sets = self.sets.len();
        let shared = self.params.num_bytes()
            + self.attn.words_bytes()
            + self.attn.kept_bytes()
            + self.proj.tables_bytes()
            + self.ffn.hc_bytes()
            + self.spare_bytes();
        let own = self.sets.first().map_or(0, BatchSet::device_bytes);
        (sets - 1) * (own + shared / sets)
    }
}

/// One group of a prompt: its ids, its batches' positions, the index of its
/// first batch in the call, whether the call ends with it, whether it runs the
/// head over the prompt's last position, and the call's media — `None` on a text
/// call.
struct GroupRun<'a> {
    ids: &'a [u32],
    runs: &'a [Range<usize>],
    batch: usize,
    ends: bool,
    last: bool,
    media: Option<&'a CallMedia<'a>>,
}

/// A batch of a group as its layers run: its index in the call, its set of
/// buffers, its chunks, its first position and tokens, and on a media call
/// per token whether it is a media position (empty on a text call).
struct Member {
    batch: usize,
    set: usize,
    cuts: Vec<Range<usize>>,
    b: usize,
    u: usize,
    media: Vec<bool>,
}

impl Member {
    /// The batch's token where the chunk `k` on starts, `u` past the last.
    fn token(&self, k: usize) -> usize {
        self.cuts.get(k).map_or(self.u, |r| r.start - self.b)
    }

    /// The host tier's batch key of model layer `layer`'s block of the
    /// batch, from its token `at` on.
    fn key(&self, layer: usize, at: usize) -> BatchKey {
        BatchKey {
            layer,
            set: self.set,
            at,
            u: self.u,
        }
    }
}

/// What a layer-batch's route leaves for its shadow, serve and join: the
/// block's first chunk and token (the batch's end where it has none), and
/// the layer's resolved tensors where it has one.
struct Routed<'w> {
    full: usize,
    at: usize,
    block: Option<BatchLayer<'w>>,
}

/// A layer's caches with each chunk's list ([`BatchSet::lists`]), as
/// [`AttnChain::enqueue_batch_layer`] asks for them chunk by chunk.
struct LayerCaches<'a> {
    kv: &'a mut [LayerKv],
    shadows: &'a mut Shadows,
    lists: &'a mut [DeviceBuffer<u32>],
    i: usize,
    step: LayerStep,
}

impl ChunkSource for LayerCaches<'_> {
    fn caches(&mut self) -> Result<ChunkCaches<'_>, GpuError> {
        let LayerIo {
            ring,
            shadow,
            compressed,
            selection,
        } = layer_io(self.kv, self.shadows, self.lists, self.i, &self.step)?;
        Ok(ChunkCaches {
            ring,
            shadow,
            compressed,
            selection,
        })
    }
}

/// Where a group's launch sites count the queue entries they enqueue —
/// launches, copies, event records, stream waits — as they enqueue them: per
/// batch its first steps, per layer-batch its route with its upload, join and
/// tap, and its shadow. The attention piece counts its own launches into its
/// layer-batch's route ([`BatchIo::entries`]); every other site adds what its
/// call enqueued right after the call returns, the count its callee's
/// enqueue makes written beside it. The group's sums and the call's
/// [`PromptCounts`] are read from here once the group has run.
struct Tally {
    front: Vec<FrontCount>,
    /// Layer by layer, each over the group's batches: the group's order.
    lbs: Vec<LbCount>,
    batches: usize,
}

impl Tally {
    /// A group of `batches` batches, the first the call's batch `batch`,
    /// over the model layers `layers`.
    fn new(batch: usize, batches: usize, layers: Range<usize>) -> Tally {
        Tally {
            front: (0..batches)
                .map(|j| FrontCount {
                    batch: batch + j,
                    entries: 0,
                })
                .collect(),
            lbs: layers
                .flat_map(|layer| {
                    (0..batches).map(move |j| LbCount {
                        batch: batch + j,
                        layer,
                        ..LbCount::default()
                    })
                })
                .collect(),
            batches,
        }
    }

    /// The count of layer index `i` over the group's batch `set`.
    fn lb(&mut self, i: usize, set: usize) -> Result<&mut LbCount, GpuError> {
        let n = self.lbs.len();
        (set < self.batches)
            .then(|| self.lbs.get_mut(i * self.batches + set))
            .flatten()
            .ok_or_else(|| GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "layer index {i} of batch {set} of a group of {} batches ({n} layer-batches)",
                    self.batches
                ),
            })
    }

    /// `n` entries of batch `set`'s first steps.
    fn front(&mut self, set: usize, n: u64) -> Result<(), GpuError> {
        let batches = self.batches;
        let f = self.front.get_mut(set).ok_or_else(|| GpuError::Shape {
            what: WHAT,
            detail: format!("batch {set} of a group of {batches} batches"),
        })?;
        f.entries += n;
        Ok(())
    }

    /// `n` entries of layer index `i`'s route over batch `set`.
    fn route(&mut self, i: usize, set: usize, n: u64) -> Result<(), GpuError> {
        self.lb(i, set)?.route += n;
        Ok(())
    }

    /// `n` entries of layer index `i`'s shadow over batch `set`.
    fn shadow(&mut self, i: usize, set: usize, n: u64) -> Result<(), GpuError> {
        self.lb(i, set)?.shadow += n;
        Ok(())
    }

    /// The group's entries as the stat line sums them: every batch's first
    /// steps and layer-batch's route, and every shadow.
    fn sums(&self) -> (u64, u64) {
        let front: u64 = self.front.iter().map(|f| f.entries).sum();
        let route: u64 = self.lbs.iter().map(|c| c.route).sum();
        let shadow: u64 = self.lbs.iter().map(|c| c.shadow).sum();
        (front + route, shadow)
    }
}

/// Whether the resident weight `name` is a Q3_K, Q4_K or Q6_K row stream,
/// which a launch reads in q8_1 (`Dense::reads_q8_1`): the q8_1 form is a
/// launch of its own.
fn reads_q8(w: &Weights, name: &str) -> bool {
    matches!(
        w.get(name),
        Some(DevWeight::KQuant {
            ty: GgmlType::Q3_K | GgmlType::Q4_K | GgmlType::Q6_K,
            ..
        })
    )
}

/// The entries `FfnPiece::enqueue_batch_shadow` enqueues for the block
/// `chunks` of layer `l`, with card experts or not: per chunk HC_PRE and the
/// norm, the norm's q8_1 codes and scales copied into the block's planes when
/// fused card experts read them (`planes`: the tile path,
/// `FfnBatch::reads_planes`), the shared expert's gate·up (one launch for a
/// chunk when gate and up are both Q3_K, `m.div_ceil(8)` when both are Q8_0,
/// else one a token), its down's q8_1
/// form when the down reads one, the down and past one token its copy
/// token-major; then over the block the buckets, the tile table, the gather
/// into run order, the gate·up, its q8_1 form and the down when there are
/// fused card experts (`card`: `Some(true)`), or per piece of the block the
/// common leg's quantize, gate·up, q8_1 form and down when they run on the
/// leg (`Some(false)`), and the card sum — or, on a `tiered` layer, whose card
/// sum the post runs, the three copies of the block's routing it holds for it.
fn shadow_entries(
    w: &Weights,
    l: usize,
    chunks: &[Range<usize>],
    card: Option<bool>,
    planes: bool,
    tiered: bool,
) -> u64 {
    let tokens = chunks.iter().map(|r| r.len()).sum::<usize>();
    let block = match card {
        None => 0,
        Some(true) => 6,
        Some(false) => 4 * tokens.div_ceil(LEG_PIECE) as u64,
    };
    shadow_chunk_entries(w, l, chunks, card, planes) + block + if tiered { 3 } else { 1 }
}

/// Of [`shadow_entries`], the chunks' own: what
/// `FfnPiece::enqueue_batch_shadow_chunks` enqueues.
fn shadow_chunk_entries(
    w: &Weights,
    l: usize,
    chunks: &[Range<usize>],
    card: Option<bool>,
    planes: bool,
) -> u64 {
    let q3k = |name: &str| {
        matches!(
            w.get(name),
            Some(DevWeight::KQuant {
                ty: GgmlType::Q3_K,
                ..
            })
        )
    };
    let q8_0 = |name: &str| matches!(w.get(name), Some(DevWeight::Q8_0 { .. }));
    let gate_up_q3k = q3k(&names::ffn_gate_shexp(l)) && q3k(&names::ffn_up_shexp(l));
    let gate_up_q8_0 = q8_0(&names::ffn_gate_shexp(l)) && q8_0(&names::ffn_up_shexp(l));
    let down_q8 = reads_q8(w, &names::ffn_down_shexp(l));
    chunks
        .iter()
        .map(|r| {
            let m = r.len() as u64;
            let routed = 2 * u64::from(card == Some(true) && planes);
            let gate_up = if gate_up_q3k {
                1
            } else if gate_up_q8_0 {
                m.div_ceil(8)
            } else {
                m
            };
            2 + routed + gate_up + u64::from(down_q8) + 1 + u64::from(m > 1)
        })
        .sum()
}

/// The positions `b .. b + u` cut into chunks: at every multiple of
/// [`CHUNK`], so a chunk never passes the staging's last row.
fn chunks(b: usize, u: usize) -> Vec<Range<usize>> {
    let mut out = Vec::with_capacity(u / CHUNK + 2);
    let (mut p, end) = (b, b + u);
    while p < end {
        let next = ((p / CHUNK + 1) * CHUNK).min(end);
        out.push(p..next);
        p = next;
    }
    out
}

impl Body {
    /// The batch's buffers, once [`prepare_prefill`] has made them; refused
    /// by name before, since making them inside a call loads modules and
    /// allocates — driver calls that may wait for a card's streams, where a
    /// stalled tier would hang the call instead of failing it by name.
    fn batch_mut(&mut self) -> Result<&mut Batch, GpuError> {
        self.batch.as_deref_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "the prompt batch's buffers, made at load (body::prepare_prefill)",
        })
    }

    /// Feed prompts as steps because the batch's launches do not read the
    /// file's tensors, `why` the refusal; refused by name, with the reason,
    /// where the levers do not take the steps feed.
    fn feed_steps_for(&mut self, why: &GpuError) -> Result<(), GpuError> {
        self.levers
            .check_feed(PrefillMode::Steps)
            .map_err(|e| GpuError::Shape {
                what: "BLOOMERY_PREFILL",
                detail: format!("the prompt batch cannot run this file ({why}); {e}"),
            })?;
        self.levers.prefill = PrefillMode::Steps;
        self.batch_refusal = Some(why.to_string());
        self.bulk_off = Some((
            "the load feeds its prompts one step an id".to_string(),
            true,
        ));
        Ok(())
    }

    /// Make the batch's buffers when none are held: the attention piece over
    /// the batch layout, the glue's and the MoE sub-layer's scratch, each
    /// batch's streams, folds, lists and images for a group of the most
    /// batches `BLOOMERY_PREFILL_GROUP` gives, the staging, the host tier's
    /// batch sets for as many tokens as the MoE scratch takes, the host
    /// union's scratch. Held buffers made before the feature tap get its
    /// rows ([`Body::complete_batch_taps`]). Load-time only
    /// ([`prepare_prefill`]).
    fn make_batch_once(&mut self, gpu: &Gpu, w: &Weights) -> Result<(), GpuError> {
        if self.batch.is_none() {
            let b = self.make_batch(gpu)?;
            self.hybrid.prepare_batch(gpu.context(), b.ffn.cap())?;
            self.hybrid.host_mut().prepare_union(UNION_MAX_COLS)?;
            self.batch = Some(Box::new(b));
        }
        self.make_bulk_once(gpu, w)?;
        self.complete_batch_taps(gpu)
    }

    /// Make the batch's media half when it holds none ([`prepare_media`]):
    /// the batch's own buffers first, then per batch of a group its rows of
    /// media words, and every layer's `exp_probs_b_vl` read by name from the
    /// file, refused by name when it is missing or not f32 of the expert
    /// count. Load-time only.
    fn make_media_once(&mut self, gpu: &Gpu, w: &Weights) -> Result<(), GpuError> {
        const MAKE: &str = "deepseek41 prepare_media";
        self.make_batch_once(gpu, w)?;
        let sets = match self.batch.as_deref() {
            Some(b) if b.media.is_some() => return Ok(()),
            Some(b) => b.sets.len(),
            None => {
                return Err(GpuError::State {
                    what: MAKE,
                    missing: "the prompt batch's buffers (body::prepare_prefill)",
                });
            }
        };
        let n_expert = self.hp.experts.n_expert;
        let mut bias = Vec::with_capacity(self.layers.len() * n_expert);
        for l in self.layers.clone() {
            let name = names::exp_probs_b_vl(l);
            let (shard, info) = self.file.find(&name).ok_or_else(|| GpuError::Tensor {
                what: MAKE,
                name: name.clone(),
                need: "in the file: a media call's router picks with it",
            })?;
            if n_expert != N_EXPERT
                || info.ty != GgmlType::F32
                || info.dims != [n_expert as u64]
                || info.nbytes != 4 * n_expert as u64
            {
                return Err(GpuError::Shape {
                    what: MAKE,
                    detail: format!(
                        "{name} is {} {:?} of {} bytes; the router picks from f32 [{N_EXPERT}]",
                        info.ty, info.dims, info.nbytes
                    ),
                });
            }
            let bytes = self
                .file
                .shard(shard)
                .ok_or_else(|| GpuError::Shape {
                    what: MAKE,
                    detail: format!("the file has no shard {shard}"),
                })?
                .data(info)?;
            bias.extend(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c)),
            );
        }
        let half = self.hp.n_embd / 2;
        let stream = gpu.stream();
        let bias_vl = DeviceBuffer::from_host(stream, &bias)?;
        let sets = (0..sets)
            .map(|_| {
                Ok(MediaSet {
                    rows: DeviceBuffer::zeroed(stream, T_MAX * half)?,
                    host: vec![0; T_MAX * half],
                })
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        let batch = self.batch_mut()?;
        batch.media = Some(MediaBatch {
            half,
            sets,
            bias_vl,
        });
        Ok(())
    }

    /// A media call's spans, checked and made absolute for a call whose first
    /// position is `first`: the feed is the batched call with no route trace
    /// attached, the batch's media half is made, each span lies whole inside
    /// the call's ids with a row and a kind per position and the reference's
    /// splice shape — a Start, then Image and NewLine, an End — and the spans
    /// are ascending and disjoint. A span the call's end cuts is refused
    /// here: a span's rows come with its call or not at all.
    fn check_media<'a>(
        &self,
        first: usize,
        ids: &[u32],
        media: &[Span41<'a>],
    ) -> Result<CallMedia<'a>, GpuError> {
        const MEDIA: &str = "deepseek41 prefill_media";
        if self.levers.prefill != PrefillMode::Batch {
            return Err(GpuError::Shape {
                what: MEDIA,
                detail: format!(
                    "media in a prompt under BLOOMERY_PREFILL={}: a media span's rows have no \
                     step path; use BLOOMERY_PREFILL=batch",
                    self.levers.prefill.name()
                ),
            });
        }
        if self.hybrid.route_traced() {
            return Err(GpuError::Shape {
                what: MEDIA,
                detail: "a media prompt call while a route trace is attached: the trace records \
                         the step feed (BLOOMERY_PREFILL=steps)"
                    .to_string(),
            });
        }
        let made = self.batch.as_deref().is_some_and(|b| b.media.is_some());
        if !made {
            return Err(GpuError::State {
                what: MEDIA,
                missing: "the prompt batch's media buffers, made at load (body::prepare_media)",
            });
        }
        let n_embd = self.hp.n_embd;
        let common: Vec<MediaSpan<'a>> = media.iter().map(|s| s.span.clone()).collect();
        check_spans(MEDIA, &common, ids.len(), n_embd)?;
        let mut spans = Vec::with_capacity(media.len());
        for Span41 { span, kinds } in media {
            let at = &span.at;
            if kinds.len() != at.len() {
                return Err(GpuError::Shape {
                    what: MEDIA,
                    detail: format!(
                        "a media span of {} positions at {:?} of a prompt of {} ids with {} \
                         kinds: the call holds a span whole or not at all",
                        at.len(),
                        at,
                        ids.len(),
                        kinds.len()
                    ),
                });
            }
            match (kinds.first(), kinds.last()) {
                (Some(&MediaKind::Start), Some(&MediaKind::End)) => {}
                got => {
                    return Err(GpuError::Shape {
                        what: MEDIA,
                        detail: format!(
                            "a media span whose ends are {:?}, want a Start and an End",
                            got
                        ),
                    });
                }
            }
            if let Some(bad) = kinds[1..kinds.len() - 1]
                .iter()
                .find(|k| !matches!(k, MediaKind::Image | MediaKind::NewLine))
            {
                return Err(GpuError::Shape {
                    what: MEDIA,
                    detail: format!(
                        "a media span whose inside carries {:?}, want Image and NewLine rows",
                        bad
                    ),
                });
            }
            let absolute = u32::try_from(first + at.start).map_err(|_| GpuError::Shape {
                what: MEDIA,
                detail: format!("a media position {} passes u32", first + at.start),
            })?..u32::try_from(first + at.end).map_err(|_| {
                GpuError::Shape {
                    what: MEDIA,
                    detail: format!("a media position {} passes u32", first + at.end),
                }
            })?;
            spans.push((
                absolute,
                MediaSpan {
                    at: first + at.start..first + at.end,
                    rows: span.rows,
                },
            ));
        }
        Ok(CallMedia { n_embd, spans })
    }

    /// Give every batch set of the held buffers that has no feature rows the
    /// tap's ([`BatchSet::tap_rows`]), and the host rows their width: a
    /// tiered load makes the buffers before a draft can attach its tap
    /// ([`super::Body::open_placed_tiered`], then [`attach_features`]). A set
    /// whose rows are of another width is refused by name; nothing to do
    /// without a tap or without buffers.
    fn complete_batch_taps(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let width = self.tap.as_ref().map_or(0, FeatureTap::width);
        let Some(group) = self.batch.as_deref().map(|b| b.group) else {
            return Ok(());
        };
        if width == 0 {
            return Ok(());
        }
        // The sets gain the tap's rows: the parts the batch is held to are
        // the sizing's with them.
        let parts = self.batch_parts(group, width)?;
        let Some(batch) = self.batch.as_deref_mut() else {
            return Ok(());
        };
        let (group, sets) = (batch.group, batch.sets.len());
        for (k, set) in batch.sets.iter_mut().enumerate() {
            match set.taps.as_ref().map(DeviceBuffer::len) {
                Some(len) if len == T_MAX * width => {}
                Some(len) => {
                    return Err(GpuError::Shape {
                        what: WHAT,
                        detail: format!(
                            "batch {k} of a group of {sets} holds {len} feature values, the tap's \
                             {T_MAX} rows of {width}"
                        ),
                    });
                }
                None => {
                    set.taps =
                        BatchSet::tap_rows(gpu.stream(), width).map_err(|e| GpuError::Shape {
                            what: WHAT,
                            detail: format!(
                                "the feature rows of batch {k} of a group of {sets} \
                                 (BLOOMERY_PREFILL_GROUP={group}) do not fit on the card: {e}"
                            ),
                        })?;
                }
            }
        }
        batch.taps_host.resize(T_MAX * width, 0.0);
        batch.parts = parts;
        batch
            .parts
            .check(WHAT, &batch.made_parts())
            .map_err(|e| GpuError::Shape {
                what: WHAT,
                detail: e.to_string(),
            })
    }

    /// The batch's parts at `group` and a feature tap of `tap_width`
    /// ([`batch41::prompt_parts`] over the card's layers at the load's
    /// context and levers): what the plan counts at the plan's levers
    /// ([`BatchLevers::planned`]), and what the buffers are made to.
    fn batch_parts(&self, group: usize, tap_width: usize) -> Result<Parts, GpuError> {
        let shape = self.batch_shape(group, tap_width);
        let rows = self.levers.bulk_rows();
        if rows > 0 {
            // The widest expert sizes the span alone, no part of the batch.
            return bulk_room(&shape, 0, rows)
                .map(|r| r.batch)
                .map_err(|e| GpuError::plan(WHAT, e));
        }
        prompt_parts(&shape).map_err(|e| GpuError::plan(WHAT, e))
    }

    /// The feature tap's values a row; 0 without a tap.
    fn tap_width(&self) -> usize {
        self.tap.as_ref().map_or(0, FeatureTap::width)
    }

    fn batch_shape(&self, group: usize, tap_width: usize) -> BatchShape<'_> {
        BatchShape {
            hp: &self.hp,
            layers: self.layers.clone(),
            ctx_max: self.planner.ctx_max() as usize,
            levers: BatchLevers {
                group,
                tiered: self.tier.is_some(),
                hoststream: self.levers.hoststream,
                tap_width,
                bulk: false,
            },
        }
    }

    /// The batch's buffers, each part made from its lengths where they are
    /// the batch's own (the params, the batch sets, the staging, the
    /// batch-wide attention's) and every part held to the sizing
    /// ([`Body::batch_parts`]): one refusal names every part apart.
    fn make_batch(&self, gpu: &Gpu) -> Result<Batch, GpuError> {
        let hp = &self.hp;
        let stream = gpu.stream();
        let group = self.levers.group;
        let sets = group_sets(group);
        // The block rows, the marks and the staging are as wide as the widest
        // group's, a bulk pass's; the attention piece takes that group's rows for
        // a call ([`Bulk`]).
        let bulk = self.levers.bulk_rows();
        let widest = sets.max(group_sets(bulk.div_ceil(T_MAX)));
        let tap_width = self.tap_width();
        let parts = self.batch_parts(group, tap_width)?;
        let part = |name: &'static str| {
            parts.part(name).ok_or_else(|| GpuError::Shape {
                what: WHAT,
                detail: format!("the batch's sizing names no part {name}"),
            })
        };
        let len = |name: &'static str, i: usize| -> Result<usize, GpuError> {
            part(name)?
                .len(i)
                .map_err(|detail| GpuError::Shape { what: WHAT, detail })
        };
        let row_bytes = engram_row_bytes(&self.file, hp)?;
        let dims = ImageDims::of(hp, &self.planner, CHUNK, row_bytes);
        let (window, yarn) = rope_specs(hp)?;
        let image = StepImage::new(ImageLayout::new(dims)?, &window, &yarn)?;
        let mut attn = AttnChain::with_rows_kv(
            gpu,
            hp,
            self.layers.clone(),
            image.layout(),
            &self.planner,
            CHUNKS_MAX * sets,
            self.levers.comp_kv,
        )?;
        if attn.top_k() != self.attn.top_k() {
            attn.set_top_k(gpu, self.attn.top_k())?;
        }
        let n = hp.n_embd;
        let params = DeviceBuffer::zeroed(stream, len(batch41::PARAMS, 0)?)?;
        let glue = self.glue.batch(gpu, image.layout())?;
        let mut ffn = FfnBatch::new(
            gpu,
            n,
            hp.experts.ff,
            [T_MAX, widest],
            self.tier.is_some(),
            self.ffn.reads(),
        )?;
        if self.levers.hoststream {
            ffn.enable_stream(stream)?;
        }
        if self.card_leg {
            ffn.prepare_leg(gpu)?;
        }
        // The sizing's order: each spare's streams and folds, then a set's
        // buffers: its streams, its folds, a list per writer of the card's,
        // the feature rows.
        let set_part = part(batch41::SETS)?;
        let n_spares = batch41::set_spares(sets, false);
        let set0 = 2 * n_spares;
        let per_set = set_part.buffers().len().saturating_sub(set0) / sets;
        let writers = self.lists.first().map_or(0, Vec::len);
        let list_len = T_MAX * attn.list_len();
        if per_set != 2 + writers + usize::from(tap_width > 0)
            || (writers > 0 && len(batch41::SETS, set0 + 2)? != list_len)
        {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "the batch's sizing lays out {per_set} buffers a batch set; the card's \
                     {writers} list writers and a tap of {tap_width} take {} buffers, its lists \
                     {list_len} entries",
                    2 + writers + usize::from(tap_width > 0)
                ),
            });
        }
        let z = |i: usize| -> Result<DeviceBuffer<f32>, GpuError> {
            Ok(DeviceBuffer::<f32>::zeroed(stream, len(batch41::SETS, i)?)?)
        };
        let unfit = |what: String, e: GpuError| GpuError::Shape {
            what: WHAT,
            detail: format!(
                "the buffers of {what} of a group of {sets} (BLOOMERY_PREFILL_GROUP={group}) do \
                 not fit on the card: {e}"
            ),
        };
        let set = |k: usize| -> Result<BatchSet, GpuError> {
            let at = set0 + k * per_set;
            let made = || -> Result<BatchSet, GpuError> {
                Ok(BatchSet {
                    hc: z(at)?,
                    folds: z(at + 1)?,
                    lists: (0..writers)
                        .map(|w| -> Result<DeviceBuffer<u32>, GpuError> {
                            let n = len(batch41::SETS, at + 2 + w)?;
                            Ok(DeviceBuffer::zeroed(stream, n)?)
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                    taps: (tap_width > 0).then(|| z(at + 2 + writers)).transpose()?,
                })
            };
            made().map_err(|e| unfit(format!("batch {k}"), e))
        };
        let spare = |k: usize| -> Result<Spare, GpuError> {
            let made = || -> Result<Spare, GpuError> {
                Ok(Spare {
                    hc: z(2 * k)?,
                    folds: z(2 * k + 1)?,
                })
            };
            made().map_err(|e| unfit(format!("spare {k}"), e))
        };
        let spares = (0..n_spares).map(spare).collect::<Result<Vec<_>, _>>()?;
        let sets_made = (0..sets).map(set).collect::<Result<Vec<_>, _>>()?;
        let rows = batch41::staging_rows(bulk > 0);
        let staging = DeviceTensor::zeroed(stream, rows, len(batch41::STAGING, 0)? / rows)?;
        let card_marks = (0..CARD_MARKS * self.layers.len() * widest)
            .map(|_| {
                gpu.context()
                    .new_event_with_flags(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Last: its refusal names the card's free bytes with every other
        // buffer of the batch already taken.
        let proj = attn.batch(gpu, hp, T_MAX, sets)?;
        let granule =
            std::num::NonZeroU64::new(gpu.allocation_granularity()? as u64).ok_or_else(|| {
                GpuError::Shape {
                    what: WHAT,
                    detail: "the card reports an allocation granule of no byte".to_string(),
                }
            })?;
        let words = image.layout().words();
        let seats = (0..threads::pool().threads())
            .map(|_| {
                Ok(Mutex::new(PlanSeat {
                    image: StepImage::new(image.layout().clone(), &window, &yarn)?,
                    plans: vec![StepPlan::default(); SEAT_CHUNKS],
                    rows: self.rows.prompt_rows(SEAT_CHUNKS * CHUNK),
                }))
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        let batch = Batch {
            group,
            layout: image.layout().clone(),
            seats,
            images: vec![0; sets * CHUNKS_MAX * words],
            params,
            glue,
            ffn,
            sets: sets_made,
            spares,
            staging,
            taps_host: bloomery_gpu::host_filled(T_MAX * tap_width),
            stats: PrefillStats::default(),
            card_timing: false,
            card_marks,
            card_served: vec![false; self.layers.len() * widest],
            counts: PromptCounts::default(),
            stream: StreamCall::default(),
            media: None,
            attn,
            proj,
            parts,
            granule,
        };
        batch
            .parts
            .check(WHAT, &batch.made_parts())
            .map_err(|e| GpuError::Shape {
                what: WHAT,
                detail: e.to_string(),
            })?;
        Ok(batch)
    }

    /// Per layer index of the body, the experts the stage card's tier
    /// ([`STAGE_TIER`]) holds of the layer, as the batch's view of the slot
    /// map says now (`HostTier::batch_slots`: a tier on a node with no block
    /// leg holds none, the batch's host serves its experts); all 0 without a
    /// tier. With a tier, a
    /// layer the slot map has no row for is refused by name. Read once per
    /// group.
    fn tier_counts(&self) -> Result<Vec<usize>, GpuError> {
        let map = self.hybrid.batch_slots()?;
        let tier = !self.hybrid.tiers().is_empty();
        self.layers
            .clone()
            .map(|l| {
                if tier {
                    map.on_tier_of(STAGE_TIER, l)
                } else {
                    Ok(0)
                }
            })
            .collect()
    }

    /// The prompt batches' time since the last call, and zero again; the
    /// default before the first batch.
    pub fn take_prefill_stats(&mut self) -> PrefillStats {
        self.batch
            .as_deref_mut()
            .map(|b| PrefillStats {
                group: b.group,
                ..std::mem::take(&mut b.stats)
            })
            .unwrap_or_default()
    }

    /// Time each layer-batch's card work with events from the next group on
    /// ([`PrefillStats`]), and a bulk pass's routed experts ([`bulk::ExpertTimes`]);
    /// off, no event is recorded. Refused before the batch's buffers are made
    /// ([`prepare_prefill`]).
    pub fn set_prefill_card_timing(&mut self, gpu: &Gpu, on: bool) -> Result<(), GpuError> {
        self.time_bulk_experts(gpu, on)?;
        let batch = self.batch_mut()?;
        batch.card_timing = on;
        let layer_batches = batch.card_served.len();
        batch.proj.set_card_timing(gpu, on, layer_batches)
    }

    /// Run the next prompt calls' card blocks, a pick's two passes included,
    /// on the tile path the steps keep, in place of the grouped GEMM: a gate's
    /// hosted-expert catcher alone sets it, holding the batch to the steps'
    /// bits — no engine caller and no lever does (the GEMM is the engine's
    /// card path). Refused before the batch's buffers are made
    /// ([`prepare_prefill`]).
    #[doc(hidden)]
    pub fn set_batch_card_tiles(&mut self, on: bool) -> Result<(), GpuError> {
        self.batch_mut()?.ffn.set_card_tiles(on);
        Ok(())
    }

    /// Whether the next prompt calls stream host experts: the load's
    /// `BLOOMERY_HOSTSTREAM` until set here, so one load can run both arms.
    /// Refused by name: before the batch's buffers are made
    /// ([`prepare_prefill`]), on a batch made without the streamed places
    /// (the lever off at the load), and while a call streams.
    pub fn set_hoststream(&mut self, on: bool) -> Result<(), GpuError> {
        let batch = self.batch_mut()?;
        if batch.stream.on {
            return Err(GpuError::State {
                what: "Body::set_hoststream",
                missing: "no call streaming",
            });
        }
        if on && !batch.ffn.streams() {
            return Err(GpuError::State {
                what: "Body::set_hoststream",
                missing: "a batch made with the streamed places (BLOOMERY_HOSTSTREAM=on at the load)",
            });
        }
        self.levers.hoststream = on;
        Ok(())
    }

    /// Device bytes of the batch's buffers; 0 before they are made
    /// ([`prepare_prefill`]).
    #[must_use]
    pub fn batch_bytes(&self) -> usize {
        self.batch.as_ref().map_or(0, |b| b.device_bytes())
    }

    /// The part of [`Body::batch_bytes`] the batch-wide attention
    /// projections hold ([`crate::chain::attn::AttnBatch`]); 0 before they are
    /// made.
    #[must_use]
    pub fn batch_proj_bytes(&self) -> usize {
        self.batch.as_ref().map_or(0, |b| b.proj.device_bytes())
    }

    /// `BLOOMERY_PREFILL_GROUP` as the batch's buffers were made for it, and
    /// the part of [`Body::batch_bytes`] the batches past a group's first
    /// hold for themselves; `None` before the first batch.
    #[must_use]
    pub fn prefill_group(&self) -> Option<(usize, usize)> {
        self.batch.as_ref().map(|b| (b.group, b.group_bytes()))
    }

    /// `BLOOMERY_PREFILL_GROUP` as the body was loaded with it: the batches a
    /// group of the batch's buffers holds, made or not.
    #[must_use]
    pub fn prefill_group_lever(&self) -> usize {
        self.levers.group
    }

    /// `BLOOMERY_PREFILL_CUT` as the body was loaded with it: the positions
    /// a batch holds at most.
    #[must_use]
    pub fn prefill_cut_lever(&self) -> usize {
        self.levers.cut
    }

    /// How many batches a call of `n` positions runs on this body
    /// ([`BodyLevers::batch_count`]).
    #[must_use]
    pub fn prefill_batch_count(&self, n: usize) -> usize {
        self.levers.batch_count(n)
    }

    /// The queue entries the last prompt call enqueued, per batch and per
    /// layer-batch, from the groups that ran whole; `None` before the first
    /// batch.
    #[must_use]
    pub fn prefill_counts(&self) -> Option<&PromptCounts> {
        self.batch.as_ref().map(|b| &b.counts)
    }

    /// The fewest ids of a text prompt call that may run as parts
    /// ([`prompt_part`]), which a part but the last holds too: those an unset
    /// lever runs in bulk, or a pass's where the smallest holds more; the rows
    /// a named lever gives a pass. `None` under the steps feed.
    #[must_use]
    pub fn part_ids(&self) -> Option<usize> {
        let ids = match self.levers.bulk.named() {
            0 => self.levers.bulk_from_ids().max(self.bulk_least()),
            rows => rows,
        };
        (self.levers.prefill == PrefillMode::Batch).then_some(ids)
    }

    /// Where the part from `at` of the call of positions `call` ends
    /// ([`prompt_part`]): behind the passes the call runs now, in bulk
    /// ([`Body::bulk_group`]) or in the default groups, that hold
    /// [`Body::part_ids`] positions.
    fn part_end(&self, call: &Range<usize>, at: usize) -> Result<usize, GpuError> {
        let Some(least) = self.part_ids() else {
            return Ok(call.end);
        };
        let group = self.bulk_group(call.len())?.unwrap_or(self.levers.group);
        let runs = self.levers.batches(call.start, call.len());
        let left = &runs[runs.partition_point(|r| r.start < at)..];
        let passes = least.div_ceil(group * self.levers.cut);
        Ok(part_of(left, group, passes).unwrap_or(call.end))
    }

    /// The call the ids of the positions `run` belong to: their own, or the
    /// longer one [`prompt_part`] named them a part of, for a `plain` call, of
    /// text whose features nothing reads. Refused by name: other ids than the
    /// part's, and any call on a sequence that stands in one with parts left
    /// ([`OpenCall`]) but that call's next part.
    fn call_of(&mut self, run: Range<usize>, plain: bool) -> Result<Range<usize>, GpuError> {
        let open = self.seq.open.as_ref().map(|o| &o.call);
        match (self.part.take(), open) {
            (None, None) => Ok(run),
            (Some(p), open) if plain && p.run == run && open.is_none_or(|c| *c == p.call) => {
                Ok(p.call)
            }
            (part, open) => Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "a prompt call of positions {run:?}, where the part named was {part:?} and \
                     the call with parts left is {open:?}"
                ),
            }),
        }
    }

    /// A prompt call of positions `call`, or the part of it from `at` on, fed
    /// as batches from `starts`, whose reader keeps the features of its last
    /// `window` positions when `window` is given: its needs ([`super::ced`]),
    /// kept for the batches and [`Body::prefill_need`]. Its hole is recorded
    /// when its first group has planned ([`Body::plan_group`]). Refused with a
    /// window and no tap, and on a card that does not run every layer.
    fn begin_call(
        &mut self,
        call: &Range<usize>,
        at: usize,
        starts: &[usize],
        window: Option<usize>,
    ) -> Result<(), GpuError> {
        if self.layers.start != 0 || self.layers.end != self.hp.n_layer {
            return Err(GpuError::State {
                what: WHAT,
                missing: "a card that runs every layer",
            });
        }
        // The call's rows land on pages of this sequence's own, backed before the call opens.
        self.fit_on(None, at, call.end - at)?;
        let after: Option<Vec<bool>> = match (window, self.tap.as_ref()) {
            (None, _) => None,
            (Some(_), None) => {
                return Err(GpuError::State {
                    what: WHAT,
                    missing: "a feature tap (attach_features)",
                });
            }
            (Some(_), Some(tap)) => {
                if let Some(b) = self.batch.as_deref() {
                    b.check_taps(tap.width(), self.tier.is_some())?;
                }
                Some(tap.after.iter().map(Option::is_some).collect())
            }
        };
        let taps = after.as_deref().zip(window);
        self.need = Some(self.ced.need(call.start, call.end, starts, taps));
        if let Some(b) = self.batch.as_deref_mut() {
            b.counts.front.clear();
            b.counts.lbs.clear();
        }
        Ok(())
    }

    /// A call of `n` positions under host streaming: with the lever on and
    /// `n` at least [`STREAM_MIN_P`], the residency machine opens its call
    /// ([`Hybrid::call_begin`]) at [`STREAM_FLOOR`] a batch of the lever's
    /// group, and the call streams; else it does not. Refused by name: a call
    /// streaming already, and the lever on with no machine (the load refuses
    /// it beside `BLOOMERY_RESIDENCY=off`).
    fn stream_begin(&mut self, gpu: &Gpu, n: usize) -> Result<(), GpuError> {
        let group = self.levers.group;
        let on = self.levers.hoststream && n >= STREAM_MIN_P;
        let batch = self.batch.as_deref_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "the batch's buffers",
        })?;
        if batch.stream.on {
            return Err(GpuError::State {
                what: WHAT,
                missing: "no call streaming (stream_end)",
            });
        }
        batch.stream.picks.clear();
        batch.stream.group = 0;
        if !on {
            return Ok(());
        }
        let floor = STREAM_FLOOR.saturating_mul(u32::try_from(group).unwrap_or(u32::MAX));
        // Each group sets its own floor before its picks
        // (`enqueue_group_chain`); this one stands for none.
        if !self.hybrid.call_begin(gpu.stream(), CallCfg { floor })? {
            return Err(GpuError::State {
                what: "BLOOMERY_HOSTSTREAM=on",
                missing: "a residency machine (BLOOMERY_RESIDENCY=mid-p<P>-s<S>)",
            });
        }
        batch.stream.on = true;
        Ok(())
    }

    /// The streaming call's end ([`Hybrid::call_end`]): its placement `kept`
    /// for the decode after it, else each layer back at the set the call
    /// started with. Nothing for a call that does not stream.
    fn stream_end(&mut self, gpu: &Gpu, kept: bool) -> Result<(), GpuError> {
        let Some(batch) = self.batch.as_deref_mut() else {
            return Ok(());
        };
        if !std::mem::take(&mut batch.stream.on) {
            return Ok(());
        }
        batch.stream.end = self.hybrid.call_end(gpu.stream(), kept)?;
        Ok(())
    }

    /// The last streaming call's picks, each with its group, and its end;
    /// empty and `None` after a call that did not stream. Taken: a second
    /// read is empty.
    pub fn take_stream_records(&mut self) -> (Vec<(usize, CallPick)>, Option<CallReport>) {
        match self.batch.as_deref_mut() {
            Some(b) => (std::mem::take(&mut b.stream.picks), b.stream.end.take()),
            None => (Vec::new(), None),
        }
    }

    /// The feature rows the group's batch `set` of positions `run` kept —
    /// those of its positions from the call's first kept one on, `None` when
    /// it holds none — and the first position they hold, copied to the host
    /// in one transfer (a blocking read on the engine stream). Refused
    /// without a tap.
    fn batch_features(
        &mut self,
        gpu: &Gpu,
        set: usize,
        run: Range<usize>,
    ) -> Result<Option<(u32, &[f32])>, GpuError> {
        let width = self.tap.as_ref().map_or(0, FeatureTap::width);
        let from = self
            .need
            .as_ref()
            .map_or(run.end, |n| n.features)
            .max(run.start);
        let tiered = self.tier.is_some();
        let batch = self.batch.as_deref_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "a batch that ran",
        })?;
        let sets = batch.sets.len();
        let dev = batch
            .sets
            .get(set)
            .and_then(|s| s.taps.as_ref())
            .ok_or_else(|| no_tap_rows(set, sets, width, tiered))?;
        if run.is_empty() || run.len() > T_MAX {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!("feature rows of a batch {run:?} of at most {T_MAX}"),
            });
        }
        if from >= run.end {
            return Ok(None);
        }
        let (at, u) = (from - run.start, run.len());
        let rows = span(WHAT, dev, at * width, (u - at) * width)?;
        let host = &mut batch.taps_host[at * width..u * width];
        rows.copy_to_host(gpu.stream(), host)?;
        let pos = u32::try_from(from).map_err(|_| GpuError::Shape {
            what: WHAT,
            detail: format!("position {from} passes u32"),
        })?;
        Ok(Some((pos, host)))
    }

    /// One group: the prompt's ids `ids` as the batches `runs`, the head only
    /// when `last`. Returns whether it enqueued the head. See the module
    /// comment. A group reads the fault word back at its end (a blocking
    /// read) and returns the fault as the named error: the lowest (layer,
    /// site) any of its batches raised. A group that fails after its first
    /// launch waits for the stream before it returns, so the call is taken
    /// back with no copy in flight, and reads the fault word too
    /// ([`fault_or`]).
    fn enqueue_group(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        head: &mut Head,
        run: GroupRun<'_>,
        observe: &mut BatchObserver<'_>,
    ) -> Result<bool, GpuError> {
        let GroupRun {
            ids,
            runs,
            batch,
            ends,
            last,
            media,
        } = run;
        self.admit(WHAT, Entry::Group)?;
        let stream = gpu.stream();
        if capturing(stream)? {
            return Err(GpuError::State {
                what: WHAT,
                missing: "an eager stream: a batch is served while it is enqueued",
            });
        }
        self.arrive()?;
        self.rows.finish()?;
        let sets = self.batch_mut()?.sets.len();
        let b = runs.first().map_or(0, |r| r.start);
        let end = runs.last().map_or(b, |r| r.end);
        let joined = runs.windows(2).all(|p| p[0].end == p[1].start);
        let sized = runs.iter().all(|r| (1..=T_MAX).contains(&r.len()));
        if self.seq.history.len() != b
            || runs.is_empty()
            || runs.len() > sets
            || !joined
            || !sized
            || ids.len() != end - b
            || end > self.positions()
        {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "a group of batches {runs:?} (each 1..={T_MAX} positions, consecutive, at \
                     most {sets} of them) of {} ids after {} tokens, in caches of {} positions",
                    ids.len(),
                    self.seq.history.len(),
                    self.positions()
                ),
            });
        }
        if self
            .need
            .as_ref()
            .is_none_or(|n| b < n.first || end > n.end)
        {
            return Err(GpuError::State {
                what: WHAT,
                missing: "a call's needs that cover the group (begin_call)",
            });
        }
        self.seq.restore_before(stream, b)?;
        let mut members: Vec<Member> = runs
            .iter()
            .enumerate()
            .map(|(set, r)| Member {
                batch: batch + set,
                set,
                cuts: chunks(r.start, r.len()),
                b: r.start,
                u: r.len(),
                media: media.map_or_else(Vec::new, |call| {
                    (r.start..r.end)
                        .map(|p| u32::try_from(p).is_ok_and(|p| call.is_media(p)))
                        .collect()
                }),
            })
            .collect();
        let t0 = Instant::now();
        let ahead = media.is_none() && self.rows_ahead(w)?;
        self.plan_group(stream, ids, &members, media, ahead)?;
        let prologue = nanos(t0.elapsed());
        for p in b..end {
            self.seq.holds.wrote(p);
        }
        if let Some(tap) = self.tap.as_mut() {
            tap.pos = [None; PAIR_ROWS];
        }
        let excluded0 = self.hybrid.stats().batch_excluded_slots;
        self.bulk_ends(ends);
        let t1 = Instant::now();
        let chained = self.enqueue_group_chain(gpu, w, head, &mut members, last, observe);
        let chain = nanos(t1.elapsed());
        let (mut sums, tally) = match chained {
            Ok(done) => done,
            // The release left the cards waiting: neither stream drains for a fault read.
            Err(e @ GpuError::Unsettled { .. }) => return Err(e),
            Err(e) => {
                let tier = self.hybrid.tier_fault();
                return self.bulk_ran(gpu, Err(fault_or(gpu, tier, b, e)));
            }
        };
        // Before anything else can fail: a fault the group raised on either
        // card is the call's error, never the next call's; the first layer
        // wins. Then the copies of a bulk pass, all landed behind the read.
        let card = gpu.fault()?;
        let tier = self.hybrid.tier_fault()?;
        let ran = match read_cards(&[card, tier]) {
            Some(fault) => Err(GpuError::fault(WHAT, fault)),
            None => Ok(()),
        };
        self.bulk_ran(gpu, ran)?;
        sums.chain_ns = chain;
        sums.excluded_slots = self
            .hybrid
            .stats()
            .batch_excluded_slots
            .saturating_sub(excluded0);
        sums.prologue_ns = prologue;
        self.account_group(members.len(), sums, tally)?;
        Ok(last)
    }

    /// Add one group's sums, its `g` batches, its queue entries and, with
    /// card timing on, its layer-batches' event pairs — read first, which
    /// waits for the last of them — to the stats all at once: a group that
    /// fails adds nothing. The group's union, wait and card times are the
    /// sums of its layer-batches'.
    fn account_group(
        &mut self,
        g: usize,
        mut sums: PrefillStats,
        mut tally: Tally,
    ) -> Result<(), GpuError> {
        let layers = self.layers.len();
        let batch = self.batch.as_deref_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "the batch's buffers",
        })?;
        sums.batches = g as u64;
        if batch.card_timing {
            sums.card_timed = true;
            sums.card_proj_ms = batch.proj.take_card_ms()?;
            let (marks, _) = batch.card_marks.as_chunks::<CARD_MARKS>();
            // The tally runs layer by layer over the group's batches, the
            // events batch by batch over the layers.
            for (x, lb) in tally.lbs.iter_mut().enumerate() {
                let at = (x % g) * layers + x / g;
                let (Some([e0, e1, e2, e3]), Some(&served)) =
                    (marks.get(at), batch.card_served.get(at))
                else {
                    return Err(GpuError::State {
                        what: WHAT,
                        missing: "a card event pair for each layer-batch of the group",
                    });
                };
                if served != lb.block {
                    return Err(GpuError::Shape {
                        what: WHAT,
                        detail: format!(
                            "layer {} of batch {}: its events say block {served}, its count \
                             block {}",
                            lb.layer, lb.batch, lb.block
                        ),
                    });
                }
                lb.card_out_ms = Some(f64::from(e0.elapsed_ms(e1)?));
                lb.card_in_ms = if served {
                    Some(f64::from(e2.elapsed_ms(e3)?))
                } else {
                    None
                };
            }
        }
        for lb in &tally.lbs {
            sums.union_ns += lb.union_ns;
            sums.wait_ns += lb.wait_ns;
            sums.card_out_ms += lb.card_out_ms.unwrap_or(0.0);
            sums.card_in_ms += lb.card_in_ms.unwrap_or(0.0);
        }
        (sums.entries_route, sums.entries_shadow) = tally.sums();
        batch.stats.add(&sums);
        batch.counts.front.extend(tally.front);
        batch.counts.lbs.extend(tally.lbs);
        Ok(())
    }

    /// The group's host half: each batch's chunks planned in order, each
    /// after the tokens before it (the ids joining the history) and with the
    /// history's media positions dead, each batch's rows read and its chunks'
    /// images built into its own place, then every batch's images copied to
    /// the card in one transfer and its rope tables in another, each of which
    /// synchronizes the stream. A group whose engram rows a bulk pass reads
    /// beside its layers ([`Body::rows_ahead`]) leaves their ids to it, and its
    /// images cross without the rows. On a media call each batch's media rows are
    /// packed at their tokens' places and copied to the card in one transfer
    /// a batch that holds any. The call's first group records the call's
    /// hole once the history holds the group's positions: a hole always
    /// starts below the history's length, so taking the call back to its
    /// first position drops it.
    fn plan_group(
        &mut self,
        stream: &CudaStream,
        ids: &[u32],
        members: &[Member],
        media: Option<&CallMedia<'_>>,
        ahead: bool,
    ) -> Result<(), GpuError> {
        let Body {
            batch,
            planner,
            seq: Seq { history, holes, .. },
            file,
            need,
            bulk,
            ..
        } = self;
        let batch = batch.as_deref_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "the batch's buffers",
        })?;
        let first = members.first().map_or(0, |m| m.b);
        let words = batch.layout.words();
        // An image's words before its engram rows, its last field.
        let front = batch.layout.engram_at(0);
        let mut stage = bulk.as_deref_mut().and_then(|k| k.row_stage());
        let mut row_ids = match &mut stage {
            Some(s) if ahead => Some((s.token_ids(), s.ids_mut(ids.len())?)),
            Some(s) => {
                s.plan(0);
                None
            }
            None if ahead => {
                return Err(GpuError::State {
                    what: WHAT,
                    missing: "the room of the engram rows the images leave out",
                });
            }
            None => None,
        };
        history.extend(ids);
        let mut chunks = Vec::with_capacity(members.len() * CHUNKS_MAX);
        let mut rows = Vec::with_capacity(chunks.capacity());
        for m in members {
            if let Some(call) = media {
                stage_media(stream, batch.media.as_mut(), m, call)?;
            }
            for (k, r) in m.cuts.iter().enumerate() {
                rows.push(m.set * CHUNKS_MAX + k);
                chunks.push(PlanChunk {
                    at: r.clone(),
                    media: match m.media.is_empty() {
                        true => &[],
                        false => &m.media[r.start - m.b..r.end - m.b],
                    },
                });
            }
        }
        let used = rows.last().map_or(0, |r| r + 1);
        // The images' places, one a chunk, dealt to the pool's workers in
        // runs of consecutive chunks.
        let mut places = batch.images[..used * words].chunks_exact_mut(words);
        let mut next = 0;
        let mut outs = Vec::with_capacity(chunks.len());
        for &row in &rows {
            outs.extend(places.nth(row - next));
            next = row + 1;
        }
        let each = chunks.len().div_ceil(batch.seats.len()).max(1);
        let jobs: Vec<_> = chunks
            .chunks(each)
            .zip(outs.chunks_mut(each))
            .map(|(cs, out)| {
                let tokens: usize = cs.iter().map(|c| c.at.len()).sum();
                let ids = row_ids.as_mut().map(|(token, left)| {
                    let (now, rest) = std::mem::take(left).split_at_mut(tokens * *token);
                    *left = rest;
                    RowIds {
                        left: now,
                        token: *token,
                        image_words: front,
                    }
                });
                (cs, Mutex::new((out, ids)))
            })
            .zip(&batch.seats)
            .collect();
        let failed = Mutex::new(None);
        let (seq_ids, dead) = (history.ids(), history.media());
        threads::pool().for_each_chunk(jobs.len(), |r| {
            for ((cs, out), seat) in &jobs[r] {
                let mut seat = seat.lock().unwrap_or_else(PoisonError::into_inner);
                let mut out = out.lock().unwrap_or_else(PoisonError::into_inner);
                let (out, ids) = &mut *out;
                let built = seat.build(file, planner, (seq_ids, dead), cs, out, ids.take());
                if let Err(e) = built {
                    let mut first = failed.lock().unwrap_or_else(PoisonError::into_inner);
                    first.get_or_insert(e);
                }
            }
        });
        if let Some(e) = failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
            return Err(e);
        }
        drop(jobs);
        for m in members {
            for (k, r) in m.cuts.iter().enumerate() {
                let row = m.set * CHUNKS_MAX + k;
                batch.proj.stage_tables(
                    &batch.layout,
                    &batch.images[row * words..][..words],
                    m.set,
                    r.start - m.b..r.end - m.b,
                )?;
            }
        }
        if let Some(need) = need.as_ref()
            && need.first == first
        {
            let hole = need.hole();
            if !hole.is_empty() {
                holes.push(hole);
            }
        }
        let images = &batch.images[..used * words];
        let mut dst = span_mut(WHAT, &mut batch.params, 0, used * words)?;
        if ahead {
            let pitch = size_of::<u32>() * words;
            let fronts = Pitched {
                width: size_of::<u32>() * front,
                rows: used,
                dev_pitch: pitch,
                host_pitch: pitch,
            };
            upload_2d(stream, &mut *dst, images, fronts)?;
            if let Some(s) = stage {
                s.plan(ids.len());
            }
        } else {
            dst.copy_from_host(stream, images)?;
        }
        batch.proj.upload_tables(stream, members.len())
    }

    /// The group's launches (the module comment's steps 1 to 3 on the card),
    /// each layer-batch over the chunks the call's needs give it, the host
    /// tier served layer-batch by layer-batch while they are enqueued: in a
    /// group of two or more, a layer-batch's route is enqueued right after
    /// the shadow of the one before it, ahead of that one's serve; in a group
    /// of one, after its join, which the route reads.
    fn enqueue_group_chain(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        head: &mut Head,
        members: &mut [Member],
        last: bool,
        observe: &mut BatchObserver<'_>,
    ) -> Result<(PrefillStats, Tally), GpuError> {
        let on_tier = self.tier_counts()?;
        let cut = self.levers.cut;
        let ced = self.levers.ced;
        let Body {
            layers,
            seq: Seq { kv, shadows, .. },
            steps,
            slots,
            hybrid,
            ffn,
            glue,
            tap,
            batch,
            hp,
            need,
            tier,
            picked,
            bulk,
            ..
        } = self;
        let batch = batch.as_deref_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "the batch's buffers",
        })?;
        let need = need.as_ref().ok_or(GpuError::State {
            what: WHAT,
            missing: "the call's needs",
        })?;
        let (floor, pick_scale) = stream_price(cut, members.len());
        // On the final group of a CED prompt call, late layers (L20..39) run shrinking trailing
        // slices down to ~55 tokens, so the group-scaled floor would starve late-layer admissions;
        // floor = 1 is safe because SwapMachine::call_pick strictly requires candidate > victim.
        let floor = if last && ced { 1 } else { floor };
        if batch.stream.on {
            hybrid.call_floor(floor)?;
        }
        let first = members.first().map_or(0, |m| m.batch);
        let mut cx = GroupCx {
            gpu,
            w,
            layers: layers.clone(),
            kv: &mut kv[..],
            shadows,
            steps: &steps[..],
            slots,
            hybrid: Some(hybrid),
            ffn,
            glue: &mut *glue,
            tap: tap.as_ref(),
            batch: &mut *batch,
            need,
            tier: tier.as_ref(),
            on_tier,
            n: hp.n_embd,
            pick_scale,
            bulk: false,
            sums: PrefillStats::default(),
            tally: Tally::new(first, members.len(), layers.clone()),
        };
        let g = members.len();
        // The layers the group runs in bulk come first, behind the batches'
        // first steps; the rest are this walk's.
        let bulked = match bulk.as_deref_mut().filter(|k| k.is_open()) {
            Some(k) => cx.run_bulk(k, members, observe)?,
            None => {
                for m in members.iter_mut() {
                    cx.front(m, observe)?;
                }
                0
            }
        };
        let items: Vec<(usize, usize)> = (bulked..layers.len())
            .flat_map(|i| (0..g).map(move |j| (i, j)))
            .collect();
        // The route runs ahead of the host's serve only where the next
        // layer-batch is another batch's: in a group of one it reads this
        // one's join.
        let ahead = g >= 2;
        let streaming = cx.batch.stream.on;
        // Per layer index, whether this group's pick has run there: the
        // body's load-sized bitset, zeroed for this group.
        *picked = 0;
        let mut next = match items.first() {
            Some(&(i, j)) => Some(cx.route(&mut members[j], i, None, observe)?),
            None => None,
        };
        for (x, &(i, j)) in items.iter().enumerate() {
            let now = next.take().ok_or(GpuError::State {
                what: WHAT,
                missing: "the route of the layer-batch the group serves",
            })?;
            let l = layers.start + i;
            let card = streaming && CardStacks::of(w, l)?.is_some();
            if card && (*picked >> i) & 1 == 0 && now.block.is_some() {
                *picked |= 1 << i;
                cx.shadow_pick(&members[j], i, &now)?;
                cx.shadow_stream(&members[j], i, &now)?;
            } else {
                cx.shadow(&members[j], i, &now)?;
            }
            // The next route writes the block buffers (its norm, routing and
            // places) every batch of the group shares at the same offsets:
            // it follows this layer-batch's last reader of them, the card
            // sum (or the held routing's copy).
            if ahead && let Some(&(i2, j2)) = items.get(x + 1) {
                next = Some(cx.route(&mut members[j2], i2, None, observe)?);
            }
            if card && j + 1 == g {
                held(&mut cx.hybrid)?.call_reader(l, gpu.stream())?;
            }
            cx.serve(&members[j], i, &now)?;
            cx.post(&mut members[j], i, &now, observe)?;
            if !ahead && let Some(&(i2, j2)) = items.get(x + 1) {
                next = Some(cx.route(&mut members[j2], i2, None, observe)?);
            }
        }
        let GroupCx { sums, tally, .. } = cx;
        if streaming {
            batch.stream.group += 1;
        }
        if last && let Some(m) = members.last() {
            let s4 = HC_STREAMS * hp.n_embd;
            let t = m.u - 1;
            let own = batch.sets.get(m.set).ok_or(GpuError::State {
                what: WHAT,
                missing: "the last batch's buffers",
            })?;
            let s = span(WHAT, &own.hc, t * s4, s4)?;
            let pre = span(WHAT, batch.ffn.hc(m.set)?, t * HC_MIX, HC_MIX)?;
            glue.enqueue_head(gpu, w, &s, &pre, head)?;
        }
        Ok((sums, tally))
    }
}

/// What a group's layer-batches enqueue through: the body's parts they read
/// and write, the batch's buffers, the call's needs, and the group's sums so
/// far — the layer-batches, the serves' waits, the queue entries each site
/// enqueued — which reach the stats only once the group has run
/// ([`Body::account_group`]).
struct GroupCx<'a> {
    gpu: &'a Gpu,
    w: &'a Weights,
    layers: Range<usize>,
    kv: &'a mut [LayerKv],
    shadows: &'a mut Shadows,
    steps: &'a [LayerStep],
    slots: &'a DeviceTensor<u32>,
    /// The host tier; none while a bulk pass's host side holds it ([`bulk`]).
    hybrid: Option<&'a mut Hybrid<HostRun>>,
    ffn: &'a mut FfnPiece,
    glue: &'a mut Glue,
    tap: Option<&'a FeatureTap>,
    batch: &'a mut Batch,
    need: &'a Need,
    /// The stage card's tier piece, and per layer index the experts the
    /// expert tier holds of the layer.
    tier: Option<&'a TierPiece>,
    on_tier: Vec<usize>,
    n: usize,
    /// The count scale of the group's picks ([`stream_price`]).
    pick_scale: u32,
    /// Whether the layer being enqueued runs in bulk ([`bulk`]): its routes
    /// send the host nothing and its joins take no host sum.
    bulk: bool,
    sums: PrefillStats,
    tally: Tally,
}

/// What a bulk pass lends a layer-batch whose projections run batch-wide: their
/// buffers, and the group's engram rows where its images leave them out.
struct Wide<'k, 'b> {
    proj: &'k mut WideProj,
    rows: Option<&'k RowsAhead<'b>>,
}

/// The host tier a group's layer-batch reaches; refused by name while it is lent.
fn held<'h>(
    hybrid: &'h mut Option<&mut Hybrid<HostRun>>,
) -> Result<&'h mut Hybrid<HostRun>, GpuError> {
    hybrid.as_deref_mut().ok_or(GpuError::State {
        what: WHAT,
        missing: "the host tier: the bulk pass's host side holds it",
    })
}

impl<'a> GroupCx<'a> {
    /// The experts the expert tier holds of layer index `i`
    /// ([`Body::tier_counts`], read at the group's start); a layer with any
    /// is tiered.
    fn on_tier(&self, i: usize) -> Result<usize, GpuError> {
        self.on_tier.get(i).copied().ok_or(GpuError::State {
            what: WHAT,
            missing: "the layer's tier count: the group reads one for each of the body's layers",
        })
    }

    /// Whether layer index `i` is tiered.
    fn tiered(&self, i: usize) -> Result<bool, GpuError> {
        Ok(self.on_tier(i)? > 0)
    }

    /// Event `k` of the layer-batch (layer index `i`, batch `set`).
    fn mark(&self, set: usize, i: usize, k: usize) -> Result<(), GpuError> {
        let at = CARD_MARKS * (set * self.layers.len() + i) + k;
        let e = self.batch.card_marks.get(at).ok_or(GpuError::State {
            what: WHAT,
            missing: "a card event for the layer-batch: the pool is sized for a group",
        })?;
        e.record(self.gpu.stream())?;
        Ok(())
    }

    /// A batch's first steps, before its first layer: its chunks' words
    /// gathered into its rows, the embedding broadcast into its streams and
    /// fold — a media token's row from the batch's media rows. Shows
    /// `observe` a media call's front seam.
    fn front(&mut self, m: &mut Member, observe: &mut BatchObserver<'_>) -> Result<(), GpuError> {
        let (gpu, n) = (self.gpu, self.n);
        let batch = &mut *self.batch;
        let words = batch.layout.words();
        let s4 = HC_STREAMS * n;
        let row0 = m.set * CHUNKS_MAX;
        for k in 0..m.cuts.len() {
            let p = span(WHAT, &batch.params, (row0 + k) * words, words)?;
            batch.attn.enqueue_step_of(gpu, &p, row0 + k)?;
            // The chunk's words gathered into its row: one launch.
            self.tally.front(m.set, 1)?;
        }
        let own = set_of(&mut batch.sets, m.set)?;
        let rows = match (m.media.is_empty(), batch.media.as_ref()) {
            (true, _) => None,
            (false, Some(media)) => {
                let set = media.sets.get(m.set).ok_or(GpuError::State {
                    what: WHAT,
                    missing: "the media rows of each batch of a group",
                })?;
                Some((&set.rows, media.half))
            }
            (false, None) => {
                return Err(GpuError::State {
                    what: WHAT,
                    missing: "the prompt batch's media buffers, made at load (body::prepare_media)",
                });
            }
        };
        for (k, r) in m.cuts.iter().enumerate() {
            let (at, len) = (r.start - m.b, r.len());
            let p = span(WHAT, &batch.params, (row0 + k) * words, words)?;
            let mut s = span_mut(WHAT, &mut own.hc, at * s4, len * s4)?;
            let mut f = span_mut(WHAT, &mut own.folds, at * n, len * n)?;
            let chunk = rows
                .map(|(rows, half)| span(WHAT, rows, at * half, len * half))
                .transpose()?;
            let media = chunk.as_deref().map(|rows| (&m.media[at..at + len], rows));
            self.glue
                .enqueue_batch_embed(gpu, &batch.glue, &p, len, media, &mut s, &mut f)?;
            // The embedding broadcast: a launch a token.
            self.tally.front(m.set, len as u64)?;
        }
        if !m.media.is_empty() {
            observe(
                gpu,
                BatchSeam {
                    kind: BatchSeamKind::Front,
                    layer: self.layers.start,
                    first: m.b as u32,
                    at: 0,
                    tokens: m.u,
                    streams: &own.hc,
                    fold: Some(&own.folds),
                    attn: None,
                    route: None,
                },
            )?;
        }
        Ok(())
    }

    /// Layer index `i` of the batch `m` up to its route: the engram step
    /// where the layer carries a site, the attention sub-layer, and where the
    /// layer runs a block of the batch, the MoE sub-layer's route of it —
    /// its media tokens picking with the layer's `exp_probs_b_vl` on a media
    /// call — and its copies to the host. Shows `observe` the engram's and
    /// the attention's seams, and a media call's route seam.
    fn route(
        &mut self,
        m: &mut Member,
        i: usize,
        wide: Option<Wide<'_, '_>>,
        observe: &mut BatchObserver<'_>,
    ) -> Result<Routed<'a>, GpuError> {
        let (gpu, w) = (self.gpu, self.w);
        let l = self.layers.start + i;
        let step = self.steps[i];
        let timed = self.batch.card_timing;
        let tiered = self.tiered(i)?;
        let served = m.set * self.layers.len() + i;
        if timed {
            self.mark(m.set, i, 0)?;
            self.tally.route(i, m.set, 1)?;
        }
        self.batch.card_served[served] = false;
        // The layer runs a suffix of the chunks: its latent part from
        // `run`, its block from `full`.
        let (run, full) = lb_starts(self.need, i, &m.cuts);
        let (mut wide, ahead) = wide.map_or((None, None), |k| (Some(k.proj), k.rows));
        if step.engram {
            self.engram(m, i, run, (wide.as_deref_mut(), ahead), observe)?;
        }
        let batch = &mut *self.batch;
        let row0 = m.set * CHUNKS_MAX;
        let (u, b) = (m.u, m.b);
        let own = set_of(&mut batch.sets, m.set)?;
        let spare = spare_of(&mut batch.spares, m.set)?;
        {
            let count = self.tally.lb(i, m.set)?;
            let (sin, sout) = (&own.hc, &mut spare.hc);
            let (fin, fout) = (&own.folds, &mut spare.folds);
            let mut caches = LayerCaches {
                kv: &mut self.kv[..],
                shadows: &mut *self.shadows,
                lists: &mut own.lists[..],
                i,
                step,
            };
            batch.attn.enqueue_batch_layer(
                gpu,
                w,
                l,
                &mut batch.proj,
                BatchIo {
                    set: m.set,
                    cuts: &m.cuts,
                    row: row0,
                    run,
                    full,
                    streams_in: sin,
                    fold_in: fin,
                    streams_out: sout,
                    fold_out: fout,
                    staging: &mut batch.staging,
                    entries: &mut count.route,
                    wide,
                },
                &mut caches,
            )?;
        }
        spare.trade(own, true);
        let at = m.token(full);
        observe(
            gpu,
            BatchSeam {
                kind: BatchSeamKind::Attn,
                layer: l,
                first: (b + at) as u32,
                at,
                tokens: u - at,
                streams: &own.hc,
                fold: Some(&own.folds),
                attn: Some(batch.attn.batch_taps(&batch.proj)),
                route: None,
            },
        )?;
        if full == m.cuts.len() {
            if timed {
                self.mark(m.set, i, 1)?;
                self.tally.route(i, m.set, 1)?;
            }
            return Ok(Routed {
                full,
                at,
                block: None,
            });
        }
        batch.card_served[served] = true;
        self.tally.lb(i, m.set)?.block = true;
        self.sums.layer_batches += 1;
        if m.set == 0 {
            self.sums.first_layer_batches += 1;
        }
        // A tiered layer whose block a tier on a node runs sends it the
        // block's q8_1 planes.
        let norm = if self.bulk {
            RouteNorm::Block
        } else if tiered && held(&mut self.hybrid)?.batch_planes(l)? {
            RouteNorm::Planes
        } else {
            RouteNorm::Chunks
        };
        let block = BlockIo {
            set: m.set,
            chunks: &m.cuts[full..],
            base: b,
            streams: &own.hc,
            fold_in: &own.folds,
        };
        let bl = self.ffn.resolve_batch(w, l)?;
        // Scoped so the bias window into the batch's media half ends with
        // the route: the timing mark below borrows the body again.
        let picks = {
            let vl = match (m.media.is_empty(), batch.media.as_ref()) {
                (true, _) => None,
                (false, Some(media)) => Some((
                    span(WHAT, &media.bias_vl, i * N_EXPERT, N_EXPERT)?,
                    &m.media[..],
                )),
                (false, None) => {
                    return Err(GpuError::State {
                        what: WHAT,
                        missing: "the prompt batch's media buffers, made at load (body::prepare_media)",
                    });
                }
            };
            self.ffn.enqueue_batch_route(
                gpu,
                &bl,
                &mut batch.ffn,
                &block,
                (self.slots, norm),
                vl.as_ref().map(|(bias, media)| (&**bias, *media)),
            )?
        };
        // Each chunk's norm — and its two plane copies when a tier on a node
        // is sent the planes — or the block's one, the router's score launch over the block and
        // its picks — one, or on a media call one a run of one kind — the
        // places, and on a layer with card experts the map row's copy.
        let chunks = (m.cuts.len() - full) as u64;
        let norms = match norm {
            RouteNorm::Block => 1,
            RouteNorm::Chunks => chunks,
            RouteNorm::Planes => 3 * chunks,
        };
        let planes = norm == RouteNorm::Planes;
        self.tally.route(i, m.set, norms + 2 + picks as u64)?;
        if tiered {
            let map = self.tier.map(TierPiece::places).ok_or(GpuError::State {
                what: WHAT,
                missing: "the stage card's tier piece of a body with a tiered layer",
            })?;
            self.ffn
                .enqueue_batch_tier_places(gpu, &bl, &mut batch.ffn, &block, map)?;
            // The slots' tier places.
            self.tally.route(i, m.set, 1)?;
        }
        if !m.media.is_empty() {
            let (probs, ids) = batch.ffn.route_rows();
            observe(
                gpu,
                BatchSeam {
                    kind: BatchSeamKind::Route,
                    layer: l,
                    first: (b + at) as u32,
                    at,
                    tokens: u - at,
                    streams: &own.hc,
                    fold: Some(&own.folds),
                    attn: None,
                    route: Some(RouteTap { probs, ids }),
                },
            )?;
        }
        if !self.bulk {
            batch.ffn.enqueue_download(
                gpu,
                held(&mut self.hybrid)?,
                m.key(l, at),
                (tiered, planes),
            )?;
            // The three copies to the host — four on a tiered layer, its tier
            // places, and six with the planes a tier on a node is sent — and
            // the event the host waits on.
            self.tally
                .route(i, m.set, 4 + u64::from(tiered) + 2 * u64::from(planes))?;
        }
        if timed {
            self.mark(m.set, i, 1)?;
            self.tally.route(i, m.set, 1)?;
        }
        Ok(Routed {
            full,
            at,
            block: Some(bl),
        })
    }

    /// Layer index `i`'s engram step over the batch `m`'s chunks from chunk
    /// `run` on, chunk by chunk, or with `wide`, a bulk pass's buffers, over
    /// all of them at once where the site's formats allow it: with `ahead` the
    /// rows come from it, and the images hold none. Shows `observe` its seam.
    fn engram(
        &mut self,
        m: &mut Member,
        i: usize,
        run: usize,
        (wide, ahead): (Option<&mut WideProj>, Option<&RowsAhead<'_>>),
        observe: &mut BatchObserver<'_>,
    ) -> Result<(), GpuError> {
        let (gpu, w, n) = (self.gpu, self.w, self.n);
        let l = self.layers.start + i;
        let batch = &mut *self.batch;
        let words = batch.layout.words();
        let s4 = HC_STREAMS * n;
        let row0 = m.set * CHUNKS_MAX;
        let (u, b) = (m.u, m.b);
        let own = set_of(&mut batch.sets, m.set)?;
        let spare = spare_of(&mut batch.spares, m.set)?;
        let wkv = self.glue.wkv(l).ok_or_else(|| GpuError::Shape {
            what: WHAT,
            detail: format!("layer {l} carries no engram site"),
        })?;
        let wkv_q8 = reads_q8(w, wkv);
        let at = m.token(run);
        let t = u - at;
        let wide = match wide {
            // A batch whose tokens all end below this layer has no rows to run: only its streams
            // turn, as a chunk walk of none leaves them.
            Some(k) if self.glue.wide_engram(w, l)? => (t > 0).then_some(k),
            _ if ahead.is_some() => {
                return Err(GpuError::State {
                    what: WHAT,
                    missing: "a batch-wide engram step for the rows the group's images leave out",
                });
            }
            _ => None,
        };
        let chunked = if wide.is_some() { m.cuts.len() } else { run };
        if let Some(k) = wide {
            let images: Vec<(usize, usize)> = m
                .cuts
                .iter()
                .enumerate()
                .skip(run)
                .map(|(c, r)| ((row0 + c) * words, r.len()))
                .collect();
            let (scratch, filled) = k.engram(gpu.stream(), t, gpu.layer_sink(l)?)?;
            let (hin, hout) = (&own.hc, &mut spare.hc);
            let streams = span(WHAT, hin, at * s4, t * s4)?;
            let mut out = span_mut(WHAT, hout, at * s4, t * s4)?;
            let pre = span(WHAT, batch.ffn.hc(m.set)?, at * HC_MIX, t * HC_MIX)?;
            let mut input = span_mut(WHAT, &mut own.folds, at * n, t * n)?;
            let (at_layer, params) = ((l, m.set), &batch.params);
            let mut put = ahead.map(|rows| {
                move |stream: &CudaStream, dst: &mut DeviceBuffer<u32>| {
                    rows.put(stream, at_layer, t, dst)
                }
            });
            let from = match &mut put {
                Some(put) => WideRows::Host { tokens: t, put },
                None => WideRows::Images {
                    images: params,
                    chunks: &images,
                },
            };
            let entries = self.glue.enqueue_wide_engram(
                gpu,
                w,
                &batch.glue,
                scratch,
                l,
                from,
                EngramStep {
                    streams: &streams,
                    pre: &pre,
                    out: &mut out,
                    input: &mut input,
                },
            )?;
            self.tally.route(i, m.set, filled + entries)?;
        }
        for (k, r) in m.cuts.iter().enumerate().skip(chunked) {
            let (at, len) = (r.start - b, r.len());
            let p = span(WHAT, &batch.params, (row0 + k) * words, words)?;
            let (hin, hout) = (&own.hc, &mut spare.hc);
            let streams = span(WHAT, hin, at * s4, len * s4)?;
            let mut out = span_mut(WHAT, hout, at * s4, len * s4)?;
            let pre = span(WHAT, batch.ffn.hc(m.set)?, at * HC_MIX, len * HC_MIX)?;
            let mut input = span_mut(WHAT, &mut own.folds, at * n, len * n)?;
            self.glue.enqueue_batch_engram(
                gpu,
                w,
                &mut batch.glue,
                l,
                &p,
                len,
                EngramStep {
                    streams: &streams,
                    pre: &pre,
                    out: &mut out,
                    input: &mut input,
                },
            )?;
            // A row launch a token, the q8_1 form when wkv reads one, the wkv
            // projection and past one token its copy token-major, the key
            // norm, the gate and the fold.
            self.tally.route(
                i,
                m.set,
                len as u64 + u64::from(wkv_q8) + 1 + u64::from(len > 1) + 3,
            )?;
        }
        spare.trade(own, false);
        observe(
            gpu,
            BatchSeam {
                kind: BatchSeamKind::Engram,
                layer: l,
                first: (b + at) as u32,
                at,
                tokens: t,
                streams: &own.hc,
                fold: Some(&own.folds),
                attn: None,
                route: None,
            },
        )
    }

    /// Layer index `i`'s shadow of the batch `m`'s block, where it has one.
    fn shadow(&mut self, m: &Member, i: usize, r: &Routed<'_>) -> Result<(), GpuError> {
        let Some(bl) = r.block.as_ref() else {
            return Ok(());
        };
        let (gpu, w) = (self.gpu, self.w);
        let l = self.layers.start + i;
        let timed = self.batch.card_timing;
        let tiered = self.tiered(i)?;
        if timed {
            self.mark(m.set, i, 2)?;
            self.tally.shadow(i, m.set, 1)?;
        }
        let batch = &mut *self.batch;
        let own = set_of(&mut batch.sets, m.set)?;
        let card = CardStacks::of(w, l)?;
        let planes = batch.ffn.reads_planes();
        let entries = shadow_entries(
            w,
            l,
            &m.cuts[r.full..],
            card.map(|s| s.fused()),
            planes,
            tiered,
        );
        let block = BlockIo {
            set: m.set,
            chunks: &m.cuts[r.full..],
            base: m.b,
            streams: &own.hc,
            fold_in: &own.folds,
        };
        self.ffn
            .enqueue_batch_shadow(gpu, bl, card, &mut batch.ffn, &block, tiered)?;
        self.tally.shadow(i, m.set, entries)?;
        if timed {
            self.mark(m.set, i, 3)?;
            self.tally.shadow(i, m.set, 1)?;
        }
        Ok(())
    }

    /// Under host streaming, layer index `i`'s shadow of the batch `m`'s
    /// block, the group's first at the layer, up to its streamed pass: each
    /// chunk's part, then — the host waiting for the route's copies — the
    /// layer's pick from the block's routed ids, the block's places taken
    /// again under the moved map, and its kept card experts.
    fn shadow_pick(&mut self, m: &Member, i: usize, r: &Routed<'_>) -> Result<(), GpuError> {
        let bl = r.block.as_ref().ok_or(GpuError::State {
            what: WHAT,
            missing: "a block for the layer's pick",
        })?;
        let (gpu, w) = (self.gpu, self.w);
        let l = self.layers.start + i;
        let tiered = self.tiered(i)?;
        if self.batch.card_timing {
            self.mark(m.set, i, 2)?;
            self.tally.shadow(i, m.set, 1)?;
        }
        let batch = &mut *self.batch;
        let own = set_of(&mut batch.sets, m.set)?;
        let card = CardStacks::of(w, l)?;
        let block = BlockIo {
            set: m.set,
            chunks: &m.cuts[r.full..],
            base: m.b,
            streams: &own.hc,
            fold_in: &own.folds,
        };
        self.ffn
            .enqueue_batch_shadow_chunks(gpu, bl, card, &mut batch.ffn, &block)?;
        let pick = held(&mut self.hybrid)?.call_pick_routed_scaled(
            gpu.stream(),
            m.key(l, r.at),
            &mut batch.stream.counts,
            usize::MAX,
            self.pick_scale,
        )?;
        batch.stream.picks.push((batch.stream.group, pick));
        self.ffn
            .enqueue_batch_replace(gpu, bl, &mut batch.ffn, &block, self.slots)?;
        self.ffn
            .enqueue_batch_block_kept(gpu, bl, card, &mut batch.ffn, &block, self.slots)?;
        // The shadow's entries, the places taken again and with card experts
        // the kept pass's map row.
        let planes = batch.ffn.reads_planes();
        let entries = shadow_entries(
            w,
            l,
            &m.cuts[r.full..],
            card.map(|s| s.fused()),
            planes,
            tiered,
        );
        self.tally
            .shadow(i, m.set, entries + 1 + u64::from(card.is_some()))
    }

    /// Under host streaming, the streamed pass of layer index `i`'s block of
    /// the batch `m` after [`GroupCx::shadow_pick`]: the engine stream waits
    /// for the pick's copies, then the admitted experts, the places merged
    /// and the card sum (or the held routing).
    fn shadow_stream(&mut self, m: &Member, i: usize, r: &Routed<'_>) -> Result<(), GpuError> {
        let bl = r.block.as_ref().ok_or(GpuError::State {
            what: WHAT,
            missing: "a block for the layer's streamed pass",
        })?;
        let (gpu, w) = (self.gpu, self.w);
        let l = self.layers.start + i;
        let tiered = self.tiered(i)?;
        let landed = held(&mut self.hybrid)?
            .call_landed(l)?
            .ok_or(GpuError::State {
                what: WHAT,
                missing: "a residency machine's call for the streamed pass",
            })?;
        gpu.stream().wait(landed)?;
        let batch = &mut *self.batch;
        let own = set_of(&mut batch.sets, m.set)?;
        let card = CardStacks::of(w, l)?;
        let block = BlockIo {
            set: m.set,
            chunks: &m.cuts[r.full..],
            base: m.b,
            streams: &own.hc,
            fold_in: &own.folds,
        };
        self.ffn
            .enqueue_batch_stream(gpu, bl, card, &mut batch.ffn, &block, self.slots, tiered)?;
        // The wait, with card experts the streamed pass's map row and its six
        // launches over the streamed places, and the merge.
        self.tally
            .shadow(i, m.set, 2 + if card.is_some() { 7 } else { 0 })?;
        if self.batch.card_timing {
            self.mark(m.set, i, 3)?;
            self.tally.shadow(i, m.set, 1)?;
        }
        Ok(())
    }

    /// Layer index `i`'s host experts for the batch `m`'s block, where it
    /// has one: the wait on its route's copies and one union call, whose
    /// times are its layer-batch's.
    fn serve(&mut self, m: &Member, i: usize, r: &Routed<'_>) -> Result<(), GpuError> {
        if r.block.is_none() {
            return Ok(());
        }
        let l = self.layers.start + i;
        let hybrid = held(&mut self.hybrid)?;
        let union0 = hybrid.stats().batch_ns;
        let times = self.batch.ffn.serve(hybrid, m.key(l, r.at))?;
        let union = hybrid.stats().batch_ns.saturating_sub(union0);
        let lb = self.tally.lb(i, m.set)?;
        lb.union_ns = union;
        lb.wait_ns = times.wait_ns;
        let st = &mut self.sums;
        st.copy_ns += times.copy_ns;
        if m.set == 0 {
            st.wait_first_ns += times.wait_ns;
        }
        Ok(())
    }

    /// Layer index `i` of the batch `m` after its serve: the host sums'
    /// upload and the join where it has a block, the streams the layer
    /// leaves, and where the next layer is tapped, the tap of the kept rows.
    /// Shows `observe` the MoE sub-layer's seam.
    fn post(
        &mut self,
        m: &mut Member,
        i: usize,
        r: &Routed<'_>,
        observe: &mut BatchObserver<'_>,
    ) -> Result<(), GpuError> {
        let (gpu, n) = (self.gpu, self.n);
        let l = self.layers.start + i;
        let step = self.steps[i];
        let s4 = HC_STREAMS * n;
        let n_tier = self.on_tier(i)?;
        let tiered = n_tier > 0;
        let batch = &mut *self.batch;
        let sets = batch.sets.len();
        let own = set_of(&mut batch.sets, m.set)?;
        let spare = spare_of(&mut batch.spares, m.set)?;
        if r.block.is_some() {
            let key = m.key(l, r.at);
            if tiered {
                let rows = held(&mut self.hybrid)?.tier_rows_of(key, STAGE_TIER)?;
                self.ffn.enqueue_batch_acc_tier(
                    gpu,
                    &mut batch.ffn,
                    [l, m.set, n_tier],
                    [r.at, m.u],
                    rows,
                )?;
                // The card sum over both cards' slots, one launch.
                self.tally.route(i, m.set, 1)?;
            }
            if !self.bulk {
                batch
                    .ffn
                    .enqueue_upload(gpu, held(&mut self.hybrid)?, key)?;
                // The host sums' copy to the card.
                self.tally.route(i, m.set, 1)?;
            }
            let (sin, sout) = (&own.hc, &mut spare.hc);
            let (_, fout) = (&own.folds, &mut spare.folds);
            self.ffn.enqueue_batch_join(
                gpu,
                &batch.ffn,
                l,
                r.at,
                m.u,
                JoinIo {
                    set: m.set,
                    streams: sin,
                    streams_out: sout,
                    fold_out: step.folds.then_some(fout),
                },
            )?;
            // The join, one launch.
            self.tally.route(i, m.set, 1)?;
        }
        spare.trade(own, step.folds);
        observe(
            gpu,
            BatchSeam {
                kind: BatchSeamKind::Ffn,
                layer: l,
                first: (m.b + r.at) as u32,
                at: r.at,
                tokens: m.u - r.at,
                streams: &own.hc,
                fold: step.folds.then_some(&own.folds),
                attn: None,
                route: None,
            },
        )?;
        // The tap of the kept rows: every one of them is in the block.
        let kept = self.need.features.max(m.b) - m.b;
        if kept < m.u
            && let Some(tap) = self.tap
            && let Some(slot) = tap.after.get(i).copied().flatten()
        {
            let width = tap.width();
            let dev = own
                .taps
                .as_mut()
                .ok_or_else(|| no_tap_rows(m.set, sets, width, self.tier.is_some()))?;
            let k = m.u - kept;
            let s = span(WHAT, &own.hc, kept * s4, k * s4)?;
            let mut rows = span_mut(WHAT, dev, kept * width, k * width)?;
            batch
                .ffn
                .enqueue_tap_means(gpu, &s, k, width, slot * n, &mut rows)?;
            // The tap's means of the kept rows, one launch.
            self.tally.route(i, m.set, 1)?;
        }
        Ok(())
    }
}

/// The media rows of the group's batch `m` of a media call `call` into its
/// set of `media`, the batch's media half: each media token's row packed at
/// its token's place on the host, two bf16 to a word with the low half
/// first, then the rows from the batch's first media token to its last
/// copied to the card in one transfer (which synchronizes the stream).
/// Nothing for a batch with no media token.
fn stage_media(
    stream: &CudaStream,
    media: Option<&mut MediaBatch>,
    m: &Member,
    call: &CallMedia<'_>,
) -> Result<(), GpuError> {
    let (Some(lo), Some(hi)) = (
        m.media.iter().position(|&f| f),
        m.media.iter().rposition(|&f| f),
    ) else {
        return Ok(());
    };
    let media = media.ok_or(GpuError::State {
        what: WHAT,
        missing: "the prompt batch's media buffers, made at load (body::prepare_media)",
    })?;
    let half = media.half;
    let set = media.sets.get_mut(m.set).ok_or_else(|| GpuError::Shape {
        what: WHAT,
        detail: format!("media rows of batch {} of a group", m.set),
    })?;
    for t in (lo..=hi).filter(|&t| m.media[t]) {
        let p = m.b + t;
        let row = u32::try_from(p)
            .ok()
            .and_then(|p| call.row(p))
            .ok_or_else(|| GpuError::Shape {
                what: WHAT,
                detail: format!("position {p} is a media position with no row"),
            })?;
        for (w, pair) in set.host[t * half..(t + 1) * half]
            .iter_mut()
            .zip(row.as_chunks::<2>().0)
        {
            *w = u32::from(pair[0]) | (u32::from(pair[1]) << 16);
        }
    }
    let mut dst = span_mut(WHAT, &mut set.rows, lo * half, (hi + 1 - lo) * half)?;
    dst.copy_from_host(stream, &set.host[lo * half..(hi + 1) * half])?;
    Ok(())
}

/// The error of a group from position `b` that failed with `e` after its
/// first launch: the stream waited for, then the fault word read, merged
/// with `tier`, the expert tier's word as read after its stream drained
/// (the first layer wins) — a fault any of the group's launches raised on
/// either card is the error whatever `e` was, with `e` behind it, so it
/// poisons the model, never reaches a later call, and keeps `e`'s text (a
/// host refusal's layer, say). A fault `e` that names the same fault stays as
/// it is: it names the reader that met it first. A failed wait or read names
/// `e` beside its own error, and a fault `e` stays.
fn fault_or(gpu: &Gpu, tier: Result<Option<Fault>, GpuError>, b: usize, e: GpuError) -> GpuError {
    let read = gpu.fault().and_then(|card| Ok(read_cards(&[card, tier?])));
    match read {
        Ok(Some(fault)) if matches!(&e, GpuError::Fault { fault: seen, .. } if *seen == fault) => e,
        Ok(Some(fault)) => GpuError::Fault {
            what: WHAT,
            fault,
            behind: Some(Box::new(e)),
        },
        Ok(None) => e,
        Err(_) if matches!(e, GpuError::Fault { .. }) => e,
        Err(s) => GpuError::Shape {
            what: WHAT,
            detail: format!(
                "a group from position {b} failed ({e}), and waiting for its launches or \
                 reading the fault word failed too ({s})"
            ),
        },
    }
}

/// The refusal of a call that hands features over while batch `set` of a
/// group of `sets` holds no feature rows of the tap's `width`, naming the
/// load: its buffers were made before the tap and never completed
/// ([`Body::complete_batch_taps`]).
fn no_tap_rows(set: usize, sets: usize, width: usize, tiered: bool) -> GpuError {
    let load = if tiered {
        "a load with an expert tier card"
    } else {
        "a load with no tier card"
    };
    GpuError::Shape {
        what: WHAT,
        detail: format!(
            "batch {set} of a group of {sets} holds no feature rows of the tap's {T_MAX} rows of \
             {width}, on {load}: the batch's buffers were made before the tap (attach_features) \
             and prepare_prefill did not run after it"
        ),
    }
}

/// The group's batch `set`'s own buffers, refused past the group.
/// The spare a sub-layer of batch `set` writes ([`Batch::spares`]).
fn spare_of(spares: &mut [Spare], set: usize) -> Result<&mut Spare, GpuError> {
    let n = spares.len().max(1);
    spares.get_mut(set % n).ok_or(GpuError::State {
        what: WHAT,
        missing: "a spare pair of streams and folds",
    })
}

fn set_of(sets: &mut [BatchSet], set: usize) -> Result<&mut BatchSet, GpuError> {
    let n = sets.len();
    sets.get_mut(set).ok_or_else(|| GpuError::Shape {
        what: WHAT,
        detail: format!("batch {set} of a group of at most {n}"),
    })
}

#[cfg(test)]
mod tests {
    use super::super::ced::CedLayer;
    use super::*;

    /// The levers of a body under a cut of `cut` positions, every other
    /// lever at its registry default.
    fn levers(cut: usize) -> BodyLevers {
        BodyLevers {
            ced: true,
            prefill: PrefillMode::Batch,
            group: 2,
            bulk: PrefillBulk::Off,
            bulk_from: None,
            cut,
            rows: RowsLevers {
                helper: true,
                stats: false,
            },
            host: HostCfg {
                populate: true,
                lock: false,
                card_dontneed: true,
                r8: true,
                route_trace: false,
            },
            residency: Residency::Off,
            hoststream: false,
            reseat: None,
            route: bloomery_gpu::route_dial::RouteDials::OFF,
            comp_kv: model::arch::kv_quant::KvSideFmt::F16,
        }
    }

    /// Without a residency machine nothing lends a slot, so an unset lever runs
    /// no pass and its plan counts none; a named one keeps a room of its own.
    #[test]
    fn an_unset_lever_runs_a_pass_only_where_slots_can_be_lent() {
        let mid = Residency::mid(0, 1);
        let rows = |bulk, residency| {
            BodyLevers {
                bulk,
                residency,
                ..levers(T_MAX)
            }
            .bulk_rows()
        };
        assert_eq!(rows(PrefillBulk::Unset, mid), 16_384);
        assert_eq!(rows(PrefillBulk::Unset, Residency::Off), 0);
        assert_eq!(rows(PrefillBulk::Rows(8192), Residency::Off), 8192);
        assert_eq!(rows(PrefillBulk::Off, mid), 0);
    }

    /// The parts of a call end where its own groups do, a lone last batch in the
    /// group before it, so they run the groups the whole call runs. Mutant: end
    /// a part at `runs[(group * passes).min(runs.len()) - 1]`, which leaves the
    /// joined batch to a part of its own.
    #[test]
    fn the_parts_of_a_call_run_its_groups() {
        const FIRST: usize = 7;
        // 40 batches and 33 under the largest pass, 17 under the least, 33 in default groups.
        for (n, group, passes) in [
            (20_000, 32, 1),
            (33 * T_MAX, 32, 1),
            (17 * T_MAX, 16, 1),
            (33 * T_MAX - 5, 2, 8),
        ] {
            let runs = levers(T_MAX).batches(FIRST, n);
            let whole: Vec<usize> = (groups(runs.len(), group).iter())
                .map(|g| runs[g.end - 1].end)
                .collect();
            let mut ends = Vec::new();
            let mut at = FIRST;
            while at < FIRST + n {
                let left = &runs[runs.partition_point(|r| r.start < at)..];
                assert_eq!(left[0].start, at, "a part starts a batch");
                at = part_of(left, group, passes).expect("batches left");
                ends.push(at);
            }
            let (_, parts) = whole.split_at(passes - 1);
            let mut want: Vec<usize> = parts.iter().copied().step_by(passes).collect();
            if want.last() != whole.last() {
                want.extend(whole.last());
            }
            assert_eq!(ends, want, "{n} ids in groups of {group}, {passes} a part");
        }
    }

    /// V4.1's shape: 40 layers, compressors (and index keys) on 2, 8, 14
    /// and 20, each layer reading the last one at or below it.
    fn v41() -> Vec<CedLayer> {
        let sources = [2, 8, 14, 20];
        (0..40)
            .map(|l| {
                let src = sources.iter().copied().filter(|&s| s <= l).max();
                CedLayer {
                    compressor: sources.contains(&l),
                    index_keys: sources.contains(&l),
                    sources: src.map(|s| [s, s, s]),
                    candidates: None,
                }
            })
            .collect()
    }

    /// A call is cut at the lever's positions into near-equal batches: 512
    /// positions under 256 are two, under 512 one, under 128 four; 600
    /// under 256 are three of 200 (the first `n mod k` one longer, as at
    /// every cut, where a greedy cut would leave a short last batch); a call
    /// from `first` carries the offset; and a count agrees with the cut.
    #[test]
    fn a_cut_makes_more_near_equal_batches() {
        let cut = |c: usize, first: usize, n: usize| levers(c).batches(first, n);
        assert_eq!(cut(512, 0, 512), vec![0..512]);
        assert_eq!(cut(256, 0, 512), vec![0..256, 256..512]);
        assert_eq!(cut(128, 0, 512), vec![0..128, 128..256, 256..384, 384..512]);
        assert_eq!(cut(256, 0, 600), vec![0..200, 200..400, 400..600]);
        assert_eq!(cut(256, 0, 513), vec![0..171, 171..342, 342..513]);
        assert_eq!(cut(256, 1000, 512), vec![1000..1256, 1256..1512]);
        assert_eq!(cut(256, 0, 256), vec![0..256]);
        assert_eq!(cut(256, 0, 1), vec![0..1]);
        for (c, n, want) in [(512, 512, 1), (256, 512, 2), (128, 512, 4), (256, 600, 3)] {
            assert_eq!(levers(c).batch_count(n), want, "{n} positions under {c}");
            assert_eq!(
                levers(c).batches(0, n).len(),
                want,
                "{n} positions under {c}"
            );
        }
        // Unset is the default cut: the free functions of the gates that
        // model it.
        assert_eq!(levers(T_MAX).batches(7, 1100), batches(7, 1100));
        assert_eq!(levers(T_MAX).batch_count(1100), batch_count(1100));
    }

    /// A call's plan reads the same cut: its batches, the chunks of each,
    /// the cut it prints and the groups over its batches. Under 256 a call
    /// of 512 is two batches in one group of two, each cut into chunks that
    /// cover it; under 512 one batch in one group.
    #[test]
    fn a_call_plan_is_cut_where_the_lever_cuts() {
        let ced = Ced::new(&v41(), 128, true);
        let plan = |c: usize, first: usize, n: usize| {
            CallPlan::new(&ced, 128, &levers(c), &[], (first, n))
        };
        let p = plan(256, 0, 512);
        assert_eq!((p.cut, p.group), (256, 2));
        assert_eq!(p.batches, vec![0..256, 256..512]);
        assert_eq!(p.cuts.len(), 2);
        for (batch, chunks) in p.batches.iter().zip(&p.cuts) {
            assert_eq!(chunks.first().map(|c| c.start), Some(batch.start));
            assert_eq!(chunks.last().map(|c| c.end), Some(batch.end));
            assert!(chunks.windows(2).all(|w| w[0].end == w[1].start));
            assert!(chunks.iter().all(|c| (1..=CHUNK).contains(&c.len())));
        }
        assert_eq!(p.groups(2), vec![0..2]);
        let p = plan(512, 0, 512);
        assert_eq!(p.cut, 512);
        assert_eq!(p.batches, vec![0..512]);
        assert_eq!(p.groups(2), vec![0..1]);
        let p = plan(128, 0, 512);
        assert_eq!(p.batches.len(), 4);
        assert_eq!(p.groups(2), vec![0..2, 2..4]);
        let p = plan(256, 700, 600);
        assert_eq!(p.batches, vec![700..900, 900..1100, 1100..1300]);
        assert_eq!(p.need.first, 700);
        assert_eq!(p.need.end, 1300);
    }

    /// The hole a call leaves is computed from the batches the call runs: a
    /// latent start floors to the last batch start before it, so a call of
    /// 257 positions under 256 (batches 0..129 and 129..257) has its hole
    /// end at that last start, where under 512 (one batch) it ends at the
    /// chunk boundary below; the same from an unaligned first position.
    #[test]
    fn a_calls_hole_follows_the_cut() {
        let ced = Ced::new(&v41(), 128, true);
        let hole = |c: usize, first: usize, n: usize| {
            super::super::seq::call_hole(&ced, &levers(c), first, first + n)
        };
        assert_eq!(levers(256).batches(0, 257), vec![0..129, 129..257]);
        assert_eq!(hole(256, 0, 257), 0..129);
        assert_eq!(hole(512, 0, 257), 0..128);
        assert_eq!(levers(256).batches(700, 265), vec![700..833, 833..965]);
        assert_eq!(hole(256, 700, 265), 700..833);
        assert_eq!(hole(512, 700, 265), 700..832);
        // A call that cuts at chunk-aligned starts leaves the same hole.
        assert_eq!(hole(256, 0, 512), hole(512, 0, 512));
        assert_eq!(hole(256, 0, 0), 0..0);
    }

    /// A stream pick is priced by the cut its call was made under, never by
    /// the rows its batch carries: a 512-id prompt's call is one batch of 511
    /// ids and is the one unit the default cut prices any batch; a cut that
    /// divides T_MAX prices that many batches as one, the group's floor
    /// per member in those units. Mutant: the unit read off the first batch's
    /// rows as `T_MAX.div_ceil(rows)`, which prices 511 rows as two and
    /// doubles the picks of that prompt.
    #[test]
    fn a_stream_pick_is_priced_by_the_cut_not_by_a_short_batch() {
        assert_eq!(levers(T_MAX).batches(0, T_MAX - 1), vec![0..T_MAX - 1]);
        let unit = u32::try_from(T_MAX).expect("T_MAX fits a u32");
        for (cut, members, want) in [
            (T_MAX, 1, (STREAM_FLOOR, 1)),
            (T_MAX, 2, (2 * STREAM_FLOOR, 1)),
            (T_MAX - 1, 1, (STREAM_FLOOR, 1)),
            (256, 2, (STREAM_FLOOR, 2)),
            (256, 1, (STREAM_FLOOR / 2, 2)),
            (128, 2, (STREAM_FLOOR / 2, 4)),
            (1, 1, (1, unit)),
        ] {
            assert_eq!(
                stream_price(cut, members),
                want,
                "cut {cut}, {members} members"
            );
        }
    }

    /// The cut is refused by name, with its value, unless it is from 1 to
    /// the rows a batch's buffers have.
    #[test]
    fn check_cut_names_a_value_outside_one_to_t_max() {
        for ok in [1, 128, 256, T_MAX] {
            check_cut(ok).expect("a cut a batch's buffers hold");
        }
        for bad in [0, T_MAX + 1, 2 * T_MAX] {
            match check_cut(bad) {
                Err(GpuError::Shape { what, detail }) => {
                    assert_eq!(what, "BLOOMERY_PREFILL_CUT");
                    assert!(detail.contains(&bad.to_string()), "{detail}");
                }
                other => panic!("a cut of {bad} must be refused by name, got {other:?}"),
            }
        }
    }

    /// A timed call of two batches over three layers, the first layer
    /// without a block, and its stats as the group's fold makes them.
    fn call() -> (PromptCounts, PrefillStats) {
        let mut lbs = Vec::new();
        for layer in 0..3 {
            for batch in 0..2 {
                let block = layer > 0;
                lbs.push(LbCount {
                    batch,
                    layer,
                    block,
                    route: 10,
                    shadow: u64::from(block) * 5,
                    union_ns: u64::from(block) * 30_000_000 + batch as u64,
                    wait_ns: u64::from(block) * 1_500_000,
                    card_out_ms: Some(20.0 + layer as f64 * 0.25),
                    card_in_ms: block.then_some(12.5),
                });
            }
        }
        let front = (0..2)
            .map(|batch| FrontCount { batch, entries: 3 })
            .collect();
        let counts = PromptCounts { front, lbs };
        let mut s = PrefillStats {
            batches: 2,
            layer_batches: 4,
            card_timed: true,
            ..PrefillStats::default()
        };
        for c in &counts.lbs {
            s.union_ns += c.union_ns;
            s.wait_ns += c.wait_ns;
            s.card_out_ms += c.card_out_ms.unwrap_or(0.0);
            s.card_in_ms += c.card_in_ms.unwrap_or(0.0);
        }
        (counts, s)
    }

    fn refused(counts: &PromptCounts, s: &PrefillStats) -> String {
        match counts.check_split(s) {
            Err(GpuError::Shape { what, detail }) => format!("{what}: {detail}"),
            other => panic!("expected a named refusal, got {other:?}"),
        }
    }

    #[test]
    fn check_split_holds_the_fold() {
        let (counts, s) = call();
        counts.check_split(&s).expect("the fold's own sums");
    }

    #[test]
    fn check_split_names_each_time_the_list_drops() {
        for (name, drop) in [
            (
                "card_out_ms",
                (|c: &mut LbCount| c.card_out_ms = None) as fn(&mut LbCount),
            ),
            ("union_ms", |c| c.union_ns = 0),
            ("wait_ms", |c| c.wait_ns = 0),
            ("card_in_ms", |c| c.card_in_ms = Some(0.0)),
        ] {
            let (mut counts, s) = call();
            drop(&mut counts.lbs[5]);
            let e = refused(&counts, &s);
            assert!(e.contains(name), "{name}: {e}");
        }
    }

    #[test]
    fn check_split_refuses_another_window() {
        let (counts, mut s) = call();
        s.batches = 4;
        let e = refused(&counts, &s);
        assert!(e.contains("once per call"), "{e}");
    }

    #[test]
    fn check_split_refuses_a_shadow_time_without_a_block() {
        let (mut counts, s) = call();
        counts.lbs[0].card_in_ms = Some(0.0);
        let e = refused(&counts, &s);
        assert!(e.contains("was not timed as the split was"), "{e}");
    }

    #[test]
    fn check_split_leaves_an_untimed_split() {
        let (counts, mut s) = call();
        s.card_timed = false;
        s.batches = 9;
        counts
            .check_split(&s)
            .expect("an untimed split is not held");
    }

    #[test]
    fn untimed_keeps_the_entries() {
        let (counts, _) = call();
        let u = counts.untimed();
        assert_eq!(u.lbs.len(), counts.lbs.len());
        for (a, b) in u.lbs.iter().zip(&counts.lbs) {
            assert_eq!(
                (a.batch, a.layer, a.block, a.route, a.shadow),
                (b.batch, b.layer, b.block, b.route, b.shadow)
            );
            assert_eq!(
                (a.union_ns, a.wait_ns, a.card_out_ms, a.card_in_ms),
                (0, 0, None, None)
            );
        }
    }
}
