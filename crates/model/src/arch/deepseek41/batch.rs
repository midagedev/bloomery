//! The V4.1 prompt batch's card buffers as named parts ([`Parts`]): a pure
//! function of the shapes ([`BatchShape`]: the file's hyperparameters, the
//! stage card's layers, the context, the group and the levers that add
//! buffers), which the plan counts as the stage card's prompt term
//! ([`prompt_parts`] at [`BatchShape::planned`], [`Parts::card_bytes`] at the
//! card's granule) and the card body's `make_batch` allocates from where the
//! length is its own (the params, the batch sets, the staging, the
//! attention's batch-wide buffers) and holds every part to
//! ([`Parts::check`], one refusal listing every part apart).
//!
//! The parts, in `make_batch`'s allocation order:
//!
//! | part | what |
//! |---|---|
//! | [`ATTN_WORDS`] | the attention piece's rows of step words, a row per chunk of every batch of a group, and the gather's pairs |
//! | [`ATTN_SELECT`] | the compressor's, the indexer's and the candidate mask's scratch, per token count 1..=[`CHUNK`] |
//! | [`ATTN_SCRATCH`] | the attention piece's chunk scratch: HC_PRE, the projections, the partials, the q8_1 forms |
//! | [`PARAMS`] | the chunk images' card copy, [`CHUNKS_MAX`] a batch |
//! | [`GLUE`] | the engram chunk scratch |
//! | [`FFN_ROWS`] | the MoE sub-layer's rows over [`T_MAX`] tokens and its chunk scratch |
//! | [`FFN_TILES`] | the fused layers' tile and grouped-GEMM scratch |
//! | [`FFN_LEG`] | the common card leg's run of [`LEG_PIECE`] tokens |
//! | [`FFN_PLACES`] | the tier's and the host stream's places |
//! | [`SETS`] | per batch of a group its streams, folds, lists and feature rows |
//! | [`STAGING`] | a sub-block's latent rows before their commit |
//! | [`ATTN_BATCH`] | the batch-wide attention projections ([`AttnBatchLens`]) |

use std::ops::Range;

use gguf::GgmlType;
use runtime::prompt::group_sets;

use super::hparams::{CandidateRole, Engram, Hparams, LayerKind};
use super::plan::Planner;
use crate::moe::UnionScratch;
use crate::placement::PlacementError;
use crate::placement::accepts::leg_runs;
use crate::placement::accepts::{self, Program};
use crate::placement::kernels::{self, DownForms, q8_act_bytes};
use crate::placement::parts::{Buffer, Part, Parts};
use crate::placement::workstation::{tier_block_scratch_bytes, tier_route_bound_bytes};

/// Positions one batch runs at most: the host union's columns.
pub const T_MAX: usize = crate::moe::UNION_MAX_COLS;
/// Positions one chunk runs at most: the m-column kernels' and HC_PRE's
/// (`HC_MAX_TOKENS`, the card body binds it to this).
pub const CHUNK: usize = 8;
/// Chunks a batch cuts into at most: an unaligned first position adds one.
pub const CHUNKS_MAX: usize = T_MAX / CHUNK + 1;
/// Values one HC_PRE partial spans (`HC_PIECE`).
pub const HC_PIECE: usize = 512;
/// The indexer's heads and score histogram bins (`indexer::HEADS`,
/// `HIST_BINS`); its head width is the file's index key width.
pub const INDEX_HEADS: usize = 32;
pub const INDEX_HIST_BINS: usize = 1024;
/// Keys one attention partial spans (`attn::SEG_KEYS`).
pub const SEG_KEYS: usize = 64;
/// Chunks a sub-block of the batch-wide projections runs at most, and the
/// token counts a sub-block can have.
pub const SUB_CHUNKS: usize = 16;
pub const SUB_TOKENS: usize = SUB_CHUNKS * CHUNK;
pub const SUB_COUNTS: [usize; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128];
const _: () = assert!(SUB_COUNTS[SUB_COUNTS.len() - 1] == SUB_TOKENS);
const _: () = assert!(SUB_COUNTS[CHUNK - 1] == CHUNK);
/// The rope tables a token carries (`Table::ALL`).
pub const TABLES: usize = 4;
/// Tokens one run of the common card leg takes (`LEG_PIECE`).
pub const LEG_PIECE: usize = 64;
/// Words of a token's head, of a stream's header, and the sections'
/// alignment in a step image (`params.rs`).
const TOKEN_WORDS: usize = 4;
const STREAM_HEADER: usize = 4;
const ALIGN: usize = 4;

pub const ATTN_WORDS: &str = "attn words";
pub const ATTN_SELECT: &str = "attn select";
pub const ATTN_SCRATCH: &str = "attn scratch";
pub const PARAMS: &str = "params";
pub const GLUE: &str = "glue";
pub const FFN_ROWS: &str = "ffn rows";
pub const FFN_TILES: &str = "ffn tiles";
pub const FFN_LEG: &str = "ffn leg";
pub const FFN_PLACES: &str = "ffn places";
pub const SETS: &str = "batch sets";
pub const STAGING: &str = "staging";
pub const ATTN_BATCH: &str = "attn batch";
/// The bulk pass's buffers ([`bulk_part`]), a part of its own beside the
/// batch's.
pub const BULK: &str = "bulk pass";

/// Experts a segment of the bulk pass's ring holds, and the ring's segments:
/// V4.1's 16.85 MB experts make a segment 270 MB, 9.7 ms of the link, so one
/// is read on the card while the next two arrive.
pub const BULK_SEGMENT_EXPERTS: usize = 16;
pub const BULK_SEGMENTS: usize = 4;
/// Tokens one run of the bulk pass's grouped GEMM takes.
pub const BULK_WIDE: usize = 4096;
/// Experts a group of the bulk lane's host staging holds, and its groups
/// ([`bulk_host_bytes`]): the eight a fill thread each reads into, the four
/// whose copy runs, and twelve staged ahead of it.
pub const BULK_STAGE_GROUP: usize = 4;
pub const BULK_STAGE_GROUPS: usize = 6;
/// Slots a row the host union's slabs have room for: a row routes to six
/// experts and the host takes the coldest, 0.4 slots a row over a pass of
/// 16,384 rows; a call of more runs cut.
pub const BULK_SHARE_SLOTS: usize = 1;
/// The alignment of a stack inside a segment and of a buffer in the pass's
/// span.
const BULK_ALIGN: usize = 256;

/// The activation forms of `h` a card's MoE layers read beside the f32 rows,
/// from their types: the rows and the batch hold these and no other.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FfnReads {
    /// A fused layer ([`accepts::ds41_fused`]): its down reads the card
    /// slots' q8_1.
    pub fused: bool,
    /// A fused layer whose down is Q5_K ([`accepts::DS41_FUSED_DOWNS`]).
    pub fused_q5k_down: bool,
    /// A shared down of a K-quant reads `sh_h` in q8_1.
    pub sh_q8_1: bool,
    /// A shared gate and up of types read over the f32 row write rows of
    /// their own (MXFP8 or BF16, which no fused pair reads).
    pub sh_rows: bool,
    /// The forms the common card leg's downs read ([`kernels::down_act`] at
    /// `ff`).
    pub leg: DownForms,
}

impl FfnReads {
    /// These forms and those a layer of routed stacks `routed` (`[gate, up,
    /// down]`, none for a layer without them) and shared expert `[gate, up,
    /// down]` reads at `ff`.
    #[must_use]
    pub fn with_layer(
        mut self,
        routed: Option<[GgmlType; 3]>,
        [shared_gate, shared_up, shared_down]: [GgmlType; 3],
        ff: usize,
    ) -> FfnReads {
        if let Some(t) = routed {
            if accepts::ds41_fused(t) {
                self.fused = true;
                self.fused_q5k_down |= matches!(t[2], GgmlType::Q5_K);
            } else if leg_runs(Program::Deepseek41Chain, t) == Some(true) {
                self.leg = self.leg.with(kernels::down_act(t[2], ff as u64));
            }
        }
        self.sh_q8_1 |= matches!(shared_down, GgmlType::Q3_K | GgmlType::Q4_K);
        let rows = |t| matches!(t, GgmlType::MXFP8 | GgmlType::BF16);
        self.sh_rows |= rows(shared_gate) && rows(shared_up);
        self
    }

    /// The forms the layers `kinds` read at `ff`.
    #[must_use]
    pub fn of(kinds: &[LayerKind], ff: usize) -> FfnReads {
        kinds.iter().fold(FfnReads::default(), |r, k| {
            let [g, u] = k.shared_gate_up;
            r.with_layer(k.routed_types, [g, u, k.shared_down], ff)
        })
    }
}

/// The levers that add buffers to a batch: the group's batch sets, the
/// expert tier's places, the host stream's places and the feature tap's
/// rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchLevers {
    /// `BLOOMERY_PREFILL_GROUP`.
    pub group: usize,
    /// A load with an expert tier.
    pub tiered: bool,
    /// `BLOOMERY_HOSTSTREAM` as the load takes it.
    pub hoststream: bool,
    /// The feature tap's values a row; 0 without a tap.
    pub tap_width: usize,
    /// A bulk pass runs over the buffers (`BLOOMERY_PREFILL_BULK`): the sets
    /// share the buffers a sub-layer writes ([`set_spares`]), and a
    /// sub-block's attention is one launch where its layer allows it
    /// ([`WideLens`]).
    pub bulk: bool,
}

impl BatchLevers {
    /// What a plan counts, for a load with an expert tier or not: the group
    /// lever's default, the host stream's places (a residency load streams;
    /// they are [`T_MAX`]·n_used words, counted whether it does or not), and
    /// no feature tap (a draft's tap rows are its own plan's).
    #[must_use]
    pub const fn planned(tiered: bool) -> BatchLevers {
        BatchLevers {
            group: bloomery_levers::PREFILL_GROUP_DEFAULT as usize,
            tiered,
            hoststream: true,
            tap_width: 0,
            bulk: false,
        }
    }
}

/// What a prompt batch's buffers are sized by.
#[derive(Clone, Debug)]
pub struct BatchShape<'a> {
    pub hp: &'a Hparams,
    /// The stage card's layers.
    pub layers: Range<usize>,
    /// Positions the caches hold.
    pub ctx_max: usize,
    pub levers: BatchLevers,
}

impl<'a> BatchShape<'a> {
    /// The shape a plan counts for the stage card holding `layers` of `hp`
    /// at `ctx_max` ([`BatchLevers::planned`]).
    #[must_use]
    pub fn planned(hp: &'a Hparams, layers: Range<usize>, ctx_max: usize, tiered: bool) -> Self {
        BatchShape {
            hp,
            layers,
            ctx_max,
            levers: BatchLevers::planned(tiered),
        }
    }

    /// The shape at a bulk pass of `rows` positions
    /// (`BLOOMERY_PREFILL_BULK`, 0 without one), whose batches are one group.
    #[must_use]
    pub fn with_bulk(mut self, rows: usize) -> Self {
        if rows > 0 {
            self.levers.group = rows.div_ceil(T_MAX);
            self.levers.bulk = true;
        }
        self
    }
}

/// Pairs of a streams and a folds buffer beside the `sets` batch sets' own,
/// which a sub-layer writes and then trades for the set's: a set's each, or in
/// a `bulk` load one for all, whose launches run in one stream's order.
#[must_use]
pub const fn set_spares(sets: usize, bulk: bool) -> usize {
    if bulk { 1 } else { sets }
}

/// Rows of [`STAGING`]: a chunk's, or in a `bulk` load a sub-block's.
#[must_use]
pub const fn staging_rows(bulk: bool) -> usize {
    if bulk { SUB_TOKENS } else { CHUNK }
}

/// A batch's chunks (`cuts`) `k .. end` as the sub-blocks its projections run
/// over, in order: a chunk shorter than [`CHUNK`] alone (only a batch's first
/// and last chunk can be), and each run of whole chunks as runs of
/// [`SUB_CHUNKS`], then of 8, 4, 2 and 1 — so a sub-block's token count is one
/// of [`SUB_COUNTS`].
///
/// Where a sub-block's attention is one launch ([`LayerKind::one_launch`] in a
/// bulk load: `one_launch`), its latent rows stage at once, at their positions
/// modulo [`staging_rows`]: there no run passes a multiple of [`SUB_TOKENS`],
/// and each run up to one is cut as above. A chunk's own attention stages its
/// rows alone, which never pass a multiple of [`CHUNK`], and knows no such
/// edge.
#[derive(Clone, Debug)]
pub struct SubBlocks<'a> {
    cuts: &'a [Range<usize>],
    k: usize,
    end: usize,
    one_launch: bool,
}

impl<'a> SubBlocks<'a> {
    #[must_use]
    pub fn new(cuts: &'a [Range<usize>], k: usize, end: usize, one_launch: bool) -> Self {
        SubBlocks {
            cuts,
            k,
            end,
            one_launch,
        }
    }

    /// The most sub-blocks `chunks` chunks are cut into: a short chunk at
    /// either end, the runs of [`SUB_CHUNKS`], and one run of each smaller
    /// power of two after the last — with `one_launch` also before the first
    /// multiple of [`SUB_TOKENS`].
    #[must_use]
    pub const fn bound(chunks: usize, one_launch: bool) -> usize {
        let ends = if one_launch { 2 } else { 1 };
        2 + chunks / SUB_CHUNKS + ends * SUB_CHUNKS.trailing_zeros() as usize
    }
}

impl Iterator for SubBlocks<'_> {
    type Item = Range<usize>;

    fn next(&mut self) -> Option<Range<usize>> {
        let k = self.k;
        if k >= self.end {
            return None;
        }
        let whole = |j: usize| self.cuts[j].len() == CHUNK;
        let n = if whole(k) {
            // Whole chunks start at multiples of [`CHUNK`].
            let most = if self.one_launch {
                SUB_CHUNKS - self.cuts[k].start % SUB_TOKENS / CHUNK
            } else {
                SUB_CHUNKS
            };
            let run = (k..self.end).take(most).take_while(|&j| whole(j)).count();
            1 << (usize::BITS - 1 - run.leading_zeros())
        } else {
            1
        };
        self.k = k + n;
        Some(k..k + n)
    }
}

/// The room a load with a bulk pass takes for its prompts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BulkRoom {
    /// The prompt batch's parts: a default group's, but the block rows and the
    /// staging, as wide as the pass's group reads them.
    pub batch: Parts,
    /// What the pass keeps beside them ([`bulk_part`]).
    pub kept: Part,
    /// Bytes one span holds for a prompt call: the ring, the pass's rows and
    /// its runs' scratch ([`bulk_rows`]), its own images and batch sets, and
    /// what a group of its batches takes of the attention piece past a default
    /// group's, each at [`BULK_ALIGN`]. A load that lends its experts' slots
    /// borrows them; one that does not keeps them.
    pub span: u64,
}

/// The room of a load of `shape`, a default load's, beside a bulk pass of
/// `rows` positions whose widest routed expert takes `expert_bytes`.
pub fn bulk_room(
    shape: &BatchShape<'_>,
    expert_bytes: u64,
    rows: usize,
) -> Result<BulkRoom, PlacementError> {
    let own = prompt_parts(shape)?;
    let wide = prompt_parts(&shape.clone().with_bulk(rows))?;
    let cut = |b: &[Buffer]| {
        b.iter()
            .map(|b| b.bytes().next_multiple_of(BULK_ALIGN as u64))
            .sum::<u64>()
    };
    let mut span = cut(bulk_rows(shape.hp, shape.layers.len(), expert_bytes, rows).buffers());
    let mut batch = Vec::with_capacity(wide.parts().len());
    for p in wide.parts() {
        let Some(o) = own.part(p.name()) else {
            batch.push(p.clone());
            continue;
        };
        span += match p.name() {
            PARAMS | SETS => cut(p.buffers()),
            // The default group's buffers, and more of the ones a chunk row
            // has for itself.
            ATTN_WORDS | ATTN_SELECT => cut(p.buffers()).saturating_sub(cut(o.buffers())),
            ATTN_BATCH => cut(&p.buffers()[p.buffers().len() - ATTN_GROUP_BUFFERS..]),
            _ => {
                batch.push(p.clone());
                continue;
            }
        };
        batch.push(o.clone());
    }
    Ok(BulkRoom {
        batch: Parts::new(batch),
        kept: bulk_part(shape.hp, shape.layers.len(), rows),
        span,
    })
}

/// Tokens a bulk pass of `rows` positions holds, and slots of one of its GEMM
/// runs.
fn bulk_slots(hp: &Hparams, rows: usize) -> (usize, usize) {
    let rows = group_sets(rows.div_ceil(T_MAX)) * T_MAX;
    (rows, BULK_WIDE.min(rows) * hp.experts.n_used)
}

/// Half the positions of a bulk pass of `rows`, in whole batches: the next size
/// down a call may run at.
#[must_use]
pub const fn bulk_half(rows: usize) -> usize {
    rows / 2 / T_MAX * T_MAX
}

/// The largest pass a load of `ctx` positions runs where its lever's is `rows`:
/// the least of its halves that holds a call as long as the context.
#[must_use]
pub fn bulk_most(rows: usize, ctx: usize) -> usize {
    let mut most = rows;
    while bulk_half(most) >= ctx.max(1) {
        most = bulk_half(most);
    }
    most
}

/// Rows of a chunk of a bulk pass of `rows` positions, and the chunks it comes
/// to at most: a batch has a tile's rows or fewer, so a chunk takes
/// [`BULK_WIDE`] / [`T_MAX`] of the pass's batches or more.
#[must_use]
pub fn bulk_chunks(rows: usize) -> (usize, usize) {
    let sets = group_sets(rows.div_ceil(T_MAX));
    (
        BULK_WIDE.min(sets * T_MAX),
        sets.div_ceil(BULK_WIDE / T_MAX),
    )
}

/// Host bytes a bulk pass of `rows` positions makes and keeps, whose widest routed
/// expert takes `expert_bytes`: the lane's staging, each chunk's activations and
/// sums with two layers' picks and weights, the engram rows read beside it
/// ([`rows_ahead_bytes`]), and the host union's slabs a chunk wide. All but the
/// slabs and the rows' ids are pinned: made at load where no host expert yields
/// to them, else with the slabs at the first call that runs the pass.
#[must_use]
pub fn bulk_host_bytes(hp: &Hparams, expert_bytes: u64, rows: usize) -> u64 {
    let (n, used) = (hp.n_embd, hp.experts.n_used);
    let (wide, chunks) = bulk_chunks(rows);
    let staging = expert_bytes * (BULK_STAGE_GROUP * BULK_STAGE_GROUPS) as u64;
    let picks = 2 * 2 * used;
    let shares = 4 * chunks * wide * (2 * n + picks);
    let ahead = rows_ahead_bytes(hp, rows);
    staging + (shares + ahead + bulk_slab_bytes(hp, rows)) as u64
}

/// Of [`bulk_host_bytes`], the host union's slabs a chunk wide.
fn bulk_slab_bytes(hp: &Hparams, rows: usize) -> usize {
    let (wide, used) = (bulk_chunks(rows).0, hp.experts.n_used);
    let slots = UnionScratch::tail_slots(wide, BULK_SHARE_SLOTS, used);
    UnionScratch::slab_bytes(hp.n_embd, hp.experts.ff, wide, slots)
}

/// The host halves a load has made of its bulk passes, each named by the bytes
/// [`bulk_host_bytes`] counts for a pass of its size, which grow with the size. What
/// is made stays: a pass of a smaller size runs in the room of the largest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BulkHostMade {
    /// The largest size whose part beside the slabs is made, by the load for its
    /// largest pass or by a call.
    pinned: u64,
    /// The largest size a call asked for, slabs too: what the host's books count.
    asked: u64,
}

impl BulkHostMade {
    /// The part beside the slabs of the pass that counts `host` bytes is made.
    pub fn pin(&mut self, host: u64) {
        self.pinned = self.pinned.max(host);
    }

    /// The bytes a call whose pass counts `host` asks of the host's books past
    /// those they count; 0 where a pass of that size or a larger one was asked for.
    #[must_use]
    pub fn asks(&self, host: u64) -> u64 {
        host.saturating_sub(self.asked)
    }

    /// The whole half of the pass that counts `host` bytes is made and counted.
    pub fn ask(&mut self, host: u64) {
        self.pin(host);
        self.asked = self.asked.max(host);
    }

    /// Whether a call asked for a half, the slabs with it.
    #[must_use]
    pub fn asked(&self) -> bool {
        self.asked > 0
    }

    /// The most bytes the halves made come to: the largest size's count, whichever
    /// size the call at hand runs.
    #[must_use]
    pub fn most(&self) -> u64 {
        self.pinned.max(self.asked)
    }

    /// No call asked for a half yet; what the load pinned stands.
    pub fn unask(&mut self) {
        self.asked = 0;
    }
}

/// Host bytes of the engram rows a bulk pass of `rows` positions reads beside its
/// layers, of every site, and of their row ids: the most a load makes, one whose
/// engram step runs a chunk at a time makes none. 0 where the card's row kernel
/// takes the tables' type a token at a time, which reads the rows before the pass.
#[must_use]
pub fn rows_ahead_bytes(hp: &Hparams, rows: usize) -> usize {
    let (Some(engram), Some(GgmlType::Q8_0)) = (&hp.engram, hp.rows.engram) else {
        return 0;
    };
    let (block, bytes) = (GgmlType::Q8_0.blck_size(), GgmlType::Q8_0.type_size());
    let block = usize::try_from(block.unwrap_or(1)).unwrap_or(1);
    let row = engram.key_length / block * usize::try_from(bytes.unwrap_or(0)).unwrap_or(0);
    let token = engram.layer_ids.len() * engram.rows_per_token();
    group_sets(rows.div_ceil(T_MAX)) * T_MAX * token * (row + size_of::<u32>())
}

/// The buffers a bulk pass of `rows` positions cuts from its span for a call,
/// over `layers` card layers of `hp` whose widest routed expert takes
/// `expert_bytes`: the ring's segments, the pass's rows, the scratch of its
/// GEMM runs over [`BULK_WIDE`] tokens with the downs by slot, which hold the
/// host's sums too, HC_PRE's grouped scratch with a batch's mixes, the
/// front's rows ([`BulkFront`]), and a layer's maps while its slots are lent:
/// the experts it keeps, and a segment's of the ones it lends.
fn bulk_rows(hp: &Hparams, layers: usize, expert_bytes: u64, rows: usize) -> Part {
    let (n, ff, used) = (hp.n_embd, hp.experts.ff, hp.experts.n_used);
    let (rows, slots) = bulk_slots(hp, rows);
    let segment = expert_bytes * BULK_SEGMENT_EXPERTS as u64 + 3 * BULK_ALIGN as u64;
    let mut p = Part::new(BULK);
    for _ in 0..BULK_SEGMENTS {
        p = p.bytes_buffer(segment);
    }
    let p = p
        .word(rows * n)
        .word(rows * used)
        .word(rows * used)
        .word(rows * n)
        .word(slots);
    let p = q8act(p, slots / used, n).word(slots * ff).word(slots * ff);
    let p = q8act(p, slots, ff).word(slots * n);
    let p = hc_pre(p, hp.hc.streams * n, CHUNKS_MAX, hc_mix(hp)).word(hc_mix(hp) * T_MAX);
    let mut p = BulkFront::of(hp).rows(p);
    let experts = hp.experts.n_expert;
    for _ in 0..layers * (1 + experts.div_ceil(BULK_SEGMENT_EXPERTS)) {
        p = p.word(experts);
    }
    p
}

/// The buffers a bulk pass of `rows` positions keeps over `layers` card
/// layers of `hp`: its GEMM runs' route tables, the two shares' maps, and the
/// one-expert tables of the shared expert and the front ([`BulkFront`]), which
/// a call after the first finds filled. A bound the made bytes stay under: the
/// route tables are counted at one a card layer and one a segment size, each
/// at its largest.
#[must_use]
pub fn bulk_part(hp: &Hparams, layers: usize, rows: usize) -> Part {
    let experts = hp.experts.n_expert;
    let (_, slots) = bulk_slots(hp, rows);
    let maps = 1 + 2 * experts.div_ceil(BULK_SEGMENT_EXPERTS);
    let p = Part::new(BULK)
        .bytes_buffer(tier_route_bound_bytes(
            slots as u64,
            ((layers + BULK_SEGMENT_EXPERTS) as u64, experts as u64),
        ))
        .word(maps * experts)
        .word(maps * experts)
        .bytes_buffer(route_bytes(T_MAX, 1));
    BulkFront::of(hp).tables(p)
}

/// The device bytes of a GEMM route table of `slots` slots over `experts`
/// experts (`GemmRoute::bytes_at`).
fn route_bytes(slots: usize, experts: usize) -> u64 {
    let tiles = slots / 64 + experts.min(slots);
    let zeros = if experts == 1 { slots } else { 0 };
    4 * (slots + 2 * tiles + 2 + zeros) as u64
}

/// The widths a bulk pass's attention projections run at over a whole batch
/// ([`T_MAX`] tokens), from which the card body allocates their buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BulkFront {
    pub tokens: usize,
    pub n_embd: usize,
    pub q_lora: usize,
    /// Values of a token's latent row, and of its query heads.
    pub latent: usize,
    pub heads: usize,
    /// Output groups of a token, and wo_a's rows a group.
    pub groups: usize,
    pub o_lora: usize,
    /// Residual streams of a token, and the values of an engram site's
    /// gathered rows, 0 for a model with no site.
    pub streams: usize,
    pub engram: usize,
}

impl BulkFront {
    #[must_use]
    pub fn of(hp: &Hparams) -> BulkFront {
        BulkFront {
            tokens: T_MAX,
            n_embd: hp.n_embd,
            q_lora: hp.q_lora_rank,
            latent: hp.head_dim,
            heads: hp.n_head * hp.head_dim,
            groups: hp.o_groups.max(1),
            o_lora: hp.o_lora_rank,
            streams: hp.hc.streams,
            engram: hp.engram.as_ref().map_or(0, Engram::embedding_width),
        }
    }

    /// Values a token of the query heads' buffer, which holds an engram
    /// step's projection too: a value row and a key row a stream.
    #[must_use]
    pub fn q_values(&self) -> usize {
        self.heads.max(self.site((self.streams + 1) * self.n_embd))
    }

    /// Of the attention output's, an engram step's normalized keys too.
    #[must_use]
    pub fn y_values(&self) -> usize {
        self.heads.max(self.site(self.streams * self.n_embd))
    }

    /// Of wo_a's, an engram step's gathered rows too.
    #[must_use]
    pub fn wo_a_values(&self) -> usize {
        (self.groups * self.o_lora).max(self.engram)
    }

    /// `values` where the model has an engram site, else 0.
    fn site(&self, values: usize) -> usize {
        if self.engram > 0 { values } else { 0 }
    }

    /// `p` with what a load keeps: the grouped table's ids and the two route
    /// tables.
    fn tables(&self, p: Part) -> Part {
        let (t, g) = (self.tokens, self.groups);
        p.word(t * g)
            .bytes_buffer(route_bytes(t, 1))
            .bytes_buffer(route_bytes(t * g, g))
    }

    /// `p` with what a call cuts: the normed input, q_a, its norm, the latent
    /// rows, the query heads, the attention output and wo_a in f32; the q8_1
    /// forms of the four inputs; the normed input's q8 form, which a Q8_0 q_a
    /// or latent projection reads; and with an engram site its rows' q8 and
    /// q8_1 forms, one for each kind of projection, and the gates.
    fn rows(&self, p: Part) -> Part {
        let (t, g) = (self.tokens, self.groups);
        let wo_a = g * self.o_lora;
        let p = p
            .word(t * self.n_embd)
            .word(t * self.q_lora)
            .word(t * self.q_lora)
            .word(t * self.latent)
            .word(t * self.q_values())
            .word(t * self.y_values())
            .word(t * self.wo_a_values());
        let p = q8act(q8act(p, t, self.n_embd), t, self.q_lora);
        let p = q8act(q8act(p, t * g, self.heads / g), t, wo_a);
        // A q8 form is 80 bytes per 64 values (`GemmAct32::bytes_at`), 64 of
        // them codes, 8 scales and 8 sums, a buffer each.
        let q8 = |p: Part, k: usize| {
            let steps = t * k.div_ceil(64);
            p.word(16 * steps).word(2 * steps).word(2 * steps)
        };
        let p = q8(p, self.n_embd);
        if self.engram == 0 {
            return p;
        }
        q8act(q8(p, self.engram), t, self.engram).word(t * self.streams)
    }
}

/// The last buffers of [`AttnBatchLens::part`] in a bulk pass's shape: the rope
/// tables of every batch of the group, and [`WideLens`]'s five.
const ATTN_GROUP_BUFFERS: usize = 6;

/// The lengths of the batch-wide attention projections' buffers
/// ([`ATTN_BATCH`]), from which the card body allocates them: the f32
/// buffers in its field order, the q8_1 forms (columns, values a column),
/// and HC_PRE's grouped scratch.
///
/// Beside them, in a bulk load, the buffers of a sub-block's one attention
/// launch ([`WideLens`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttnBatchLens {
    /// Tokens of a sub-block.
    pub sub: usize,
    pub f32s: [usize; 16],
    pub acts: Vec<(usize, usize)>,
    pub hc_groups: usize,
    pub hc_k: usize,
    /// Values of a token's hyper-connection mix.
    pub hc_mix: usize,
    pub wide: Option<WideLens>,
}

/// What a card's layers add to [`AttnBatchLens::of`]'s shape.
#[derive(Clone, Copy, Debug)]
pub struct AttnBatchCard {
    /// A layer owns a compressor; a layer runs the indexer.
    pub any_source: bool,
    pub any_indexer: bool,
    /// The buffers of a sub-block's one attention launch are made
    /// ([`WideLens`]).
    pub whole: bool,
    /// Segments of a query row's attention: the window's and the list's
    /// ([`attn_segments`]).
    pub segs: usize,
    /// The plan's compressed streams.
    pub streams: usize,
}

/// Segments of [`SEG_KEYS`] keys a query row's attention runs over: a window
/// of `window` rows and lists of `list` entries.
#[must_use]
pub const fn attn_segments(window: usize, list: usize) -> usize {
    window.div_ceil(SEG_KEYS) + list.div_ceil(SEG_KEYS)
}

/// The words of the buffers a sub-block's attention runs in when it is one
/// launch (a layer that owns no compressor and runs no indexer): per token of
/// a sub-block the latent row in f32 and the partials of its heads; per token
/// of every batch of a group its position, and its visible counts per class of
/// layer (the window's alone, then one a stream).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WideLens {
    pub kv_row: usize,
    pub part_v: usize,
    pub part_ms: usize,
    pub pos: usize,
    pub vis: usize,
}

impl AttnBatchLens {
    /// The lengths for groups of `sets` batches of up to `tokens` positions
    /// over the card's layers of `hp`, `card` what those layers run.
    #[must_use]
    pub fn of(hp: &Hparams, tokens: usize, sets: usize, card: AttnBatchCard) -> Self {
        let AttnBatchCard {
            any_source,
            any_indexer,
            whole,
            segs,
            streams,
        } = card;
        let s = SUB_TOKENS.min(tokens.next_multiple_of(CHUNK));
        let index_w = if any_indexer { INDEX_HEADS } else { 0 };
        let index_q = if any_indexer {
            INDEX_HEADS * hp.indexer.head_dim
        } else {
            0
        };
        let q_rows = hp.n_head * hp.head_dim;
        let group_k = q_rows / hp.o_groups.max(1);
        let groups = q_rows / group_k.max(1);
        let width = hp.head_dim;
        let comp_raw = if any_source { 2 * s * width } else { 0 };
        let comp = if any_source { (s + CHUNK) * width } else { 0 };
        let mix = hc_mix(hp);
        let counts: Vec<usize> = SUB_COUNTS.iter().copied().filter(|&c| c <= s).collect();
        AttnBatchLens {
            sub: s,
            f32s: [
                tokens * mix,
                tokens * mix,
                s * hp.n_embd,
                s * (hp.q_lora_rank + hp.head_dim + index_w),
                s * hp.q_lora_rank,
                s * hp.head_dim,
                s * hp.q_lora_rank,
                s * (q_rows + index_q),
                s * q_rows,
                comp_raw,
                2 * comp,
                s * q_rows,
                s * groups * hp.o_lora_rank,
                s * hp.n_embd,
                tokens * hp.n_embd,
                sets * TABLES * tokens * hp.rope_dims,
            ],
            acts: counts
                .iter()
                .flat_map(|&c| [(c, hp.n_embd), (c, hp.q_lora_rank)])
                .chain([(s * groups, group_k), (s, groups * hp.o_lora_rank)])
                // wo_a's form per chunk count, the unjoined wo_b's K-quant
                // launches read (a chunk at most).
                .chain(
                    counts
                        .iter()
                        .copied()
                        .filter(|&c| c <= CHUNK)
                        .map(|c| (c, groups * hp.o_lora_rank)),
                )
                .collect(),
            hc_groups: tokens.div_ceil(CHUNK) + 1,
            hc_k: hp.hc.streams * hp.n_embd,
            hc_mix: mix,
            wide: whole.then(|| WideLens {
                kv_row: s * hp.head_dim,
                part_v: s * hp.n_head * segs * hp.head_dim,
                part_ms: s * hp.n_head * segs * 2,
                pos: sets * tokens,
                vis: sets * (1 + streams) * 2 * tokens,
            }),
        }
    }

    /// The buffers as one part, in the card body's allocation order: HC_PRE's
    /// scratch, then the f32 buffers with each q8_1 form after the buffer it
    /// quantizes.
    #[must_use]
    pub fn part(&self) -> Part {
        let f = &self.f32s;
        let mut p = hc_pre(
            Part::new(ATTN_BATCH),
            self.hc_k,
            self.hc_groups,
            self.hc_mix,
        );
        // The acts' tail: the heads and wo_a's sub-block form, then wo_a's
        // per chunk count.
        let chunk_wo_a = SUB_COUNTS
            .iter()
            .filter(|&&c| c <= self.sub.min(CHUNK))
            .count();
        let (normed, tail) = self.acts.split_at(self.acts.len() - 2 - chunk_wo_a);
        p = p.word(f[0]).word(f[1]).word(f[2]);
        for &(c, k) in normed.iter().step_by(2) {
            p = q8act(p, c, k);
        }
        p = p.word(f[3]).word(f[4]).word(f[5]).word(f[6]);
        for &(c, k) in normed.iter().skip(1).step_by(2) {
            p = q8act(p, c, k);
        }
        p = p.word(f[7]).word(f[8]);
        if f[9] > 0 {
            p = p.word(f[9]);
        }
        if f[10] > 0 {
            p = p.word(f[10]);
        }
        p = q8act(p.word(f[11]), tail[0].0, tail[0].1);
        p = q8act(p.word(f[12]), tail[1].0, tail[1].1);
        for &(c, k) in &tail[2..] {
            p = q8act(p, c, k);
        }
        let p = p.word(f[13]).word(f[14]).word(f[15]);
        let Some(w) = &self.wide else {
            return p;
        };
        p.word(w.kv_row)
            .word(w.part_v)
            .word(w.part_ms)
            .word(w.pos)
            .word(w.vis)
    }

    /// The buffers' bytes.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.part().bytes()
    }
}

/// Values of a token's hyper-connection mix, `(2 + s) · s` for `s` streams.
fn hc_mix(hp: &Hparams) -> usize {
    (2 + hp.hc.streams) * hp.hc.streams
}

/// `p` with an HC_PRE scratch for inputs of `k` values over `groups` token
/// groups: its partials, squares and ticket a group.
fn hc_pre(p: Part, k: usize, groups: usize, mix: usize) -> Part {
    let pieces = k / HC_PIECE;
    p.word(mix * pieces * CHUNK * groups)
        .word(pieces * CHUNK * groups)
        .word(groups)
}

/// `p` with a q8_1 form of `cols` columns of `k` values, its five planes
/// ([`q8_act_bytes`]: q3 u64, q4, q6, s8, d8).
fn q8act(p: Part, cols: usize, k: usize) -> Part {
    let n_sb = k / 256;
    let p = p
        .with(cols * 64 * n_sb.div_ceil(2), 8)
        .word(cols * 256 * n_sb.div_ceil(4))
        .word(cols * 128 * n_sb.div_ceil(2))
        .word(cols * 8 * n_sb)
        .word(cols * 2 * n_sb);
    debug_assert_eq!(
        p.buffers()[p.buffers().len() - 5..]
            .iter()
            .map(|b| b.bytes())
            .sum::<u64>(),
        q8_act_bytes(cols as u64, k as u64)
    );
    p
}

/// Bytes of one row of `values` values of type `ty`; refused by name for a
/// type whose blocks do not tile it.
fn row_bytes(ty: GgmlType, values: usize, what: &str) -> Result<usize, PlacementError> {
    ty.blck_size()
        .zip(ty.type_size())
        .filter(|&(b, _)| b > 0 && (values as u64).is_multiple_of(b))
        .map(|(b, t)| values / b as usize * t as usize)
        .ok_or_else(|| PlacementError::Metadata {
            key: what.to_owned(),
            detail: format!("rows of {values} values of {ty} are no whole number of its blocks"),
        })
}

/// Words of a step image of `m` tokens of `hp`'s file (`ImageLayout::new`):
/// the tokens, each stream's block at its capacities, the rope tables, the
/// embedding rows and the engram rows, each section on [`ALIGN`] words.
fn image_words(hp: &Hparams, ratios: &[u32], m: usize) -> Result<usize, PlacementError> {
    let align = |n: usize| n.next_multiple_of(ALIGN);
    let nd = hp.rope_dims;
    let mut at = align(TOKEN_WORDS * m);
    for &r in ratios {
        let r = r as usize;
        let (gs, ps) = (m.div_ceil(r), m.min(r));
        at = align(at + STREAM_HEADER + m + gs * r + gs + gs + ps + ps);
    }
    at += m * TABLES * nd;
    at += ratios
        .iter()
        .filter(|&&r| r > 1)
        .map(|&r| m.div_ceil(r as usize) * nd)
        .sum::<usize>();
    let embd = row_bytes(hp.rows.token_embd, hp.n_embd, "token_embd")?;
    let engram = match &hp.engram {
        Some(e) => {
            let ty = hp.rows.engram.ok_or_else(|| PlacementError::Metadata {
                key: "engram tables".to_owned(),
                detail: "engram sites with no table type".to_owned(),
            })?;
            e.layer_ids.len() * e.rows_per_token() * row_bytes(ty, e.key_length, "engram tables")?
        }
        None => 0,
    };
    let embd_at = align(at);
    let engram_at = align(embd_at + m * embd.div_ceil(4));
    Ok(align(engram_at + m * engram.div_ceil(4)))
}

/// The attention piece's step words over images of `m` tokens and its
/// gather's pairs (`plan_words`): words a row, pairs.
fn attn_words(hp: &Hparams, ratios: &[u32], m: usize) -> (usize, usize) {
    let nd = hp.rope_dims;
    let mut len = 0usize;
    let mut alloc = |n: usize| {
        let at = len.next_multiple_of(4);
        len = at + n;
    };
    // The positions, a pair a token; the window lengths, two words and a
    // pair a token.
    alloc(m);
    alloc(2 * m);
    let mut pairs = 2 * m;
    for _ in 0..TABLES {
        alloc(m * nd);
        pairs += m * nd;
    }
    // `top_k`, which no pair writes.
    alloc(1);
    for &r in ratios {
        let r = r as usize;
        let (gm, ps) = (m.div_ceil(r), m.min(r));
        alloc(2 * m);
        pairs += 2 * m;
        if m > 1 {
            alloc(m);
            pairs += m;
        }
        // The compressor's step buffer (`CompGeom::words`).
        alloc(2 + gm * (1 + r) + 2 * r);
        pairs += 1 + gm + gm * r;
        if r > 1 {
            pairs += 1 + 2 * ps;
            alloc(gm * nd);
            pairs += gm * nd;
        }
    }
    (len.next_multiple_of(4), pairs)
}

/// The prompt batch's parts for `shape` (see the module comment), refused by
/// name where the file's widths cannot be laid out.
pub fn prompt_parts(shape: &BatchShape<'_>) -> Result<Parts, PlacementError> {
    let hp = shape.hp;
    let lv = shape.levers;
    let sets = group_sets(lv.group);
    let ctx = shape.ctx_max;
    let m = CHUNK;
    let n = hp.n_embd;
    let refuse = |detail: String| PlacementError::Metadata {
        key: "the prompt batch's shape".to_owned(),
        detail,
    };
    let ratios_all: Vec<u32> = hp.layers.iter().map(|k| k.ratio()).collect();
    let max_ngram = hp.engram.as_ref().map_or(1, |e| e.max_ngram);
    let planner = Planner::new(
        u32::try_from(hp.window).map_err(|_| refuse(format!("a window of {}", hp.window)))?,
        &ratios_all,
        max_ngram,
        ctx as u64,
    )
    .map_err(|e| refuse(e.to_string()))?;
    let ratios = planner.stream_ratios();
    let card = shape.layers.clone();
    let kinds = hp
        .layers
        .get(card.clone())
        .ok_or_else(|| refuse(format!("layers {card:?} of {}", hp.layers.len())))?;
    let any_source = kinds.iter().any(|k| k.compressor.is_some());
    let any_indexer = kinds.iter().any(|k| k.indexer);
    let any_stream = card.clone().any(|l| planner.layer_stream(l).is_some());
    let writers = kinds
        .iter()
        .filter(|k| k.stream.is_some() && k.indexer)
        .count();
    let list_len = hp.indexer.top_k;
    let rows = CHUNKS_MAX * sets;
    let stream_rows = |s: usize| ctx.div_ceil(ratios[s] as usize);

    // The attention piece over the batch layout, `rows` rows of words.
    let (words, pairs) = attn_words(hp, ratios, m);
    let mut attn_words_part = Part::new(ATTN_WORDS);
    for _ in 0..rows {
        attn_words_part = attn_words_part.word(words);
    }
    let attn_words_part = attn_words_part.word(pairs).word(pairs);

    let gm = ratios
        .iter()
        .map(|&r| m.div_ceil(r as usize))
        .max()
        .unwrap_or(1);
    let mut select = Part::new(ATTN_SELECT);
    let width = hp.head_dim;
    let key = hp.indexer.head_dim;
    if any_source {
        select = q8act(select, 1, n).word(2 * m * width).word(gm * width);
        select = q8act(select, gm, width).word(gm * key);
    }
    if any_indexer {
        let mut indexed = vec![false; ratios.len()];
        for l in card.clone() {
            if hp.layers[l].indexer
                && let Some(s) = planner.layer_stream(l)
            {
                indexed[s] = true;
            }
        }
        for c in 1..=m {
            for (s, &on) in indexed.iter().enumerate() {
                if on {
                    select = select
                        .word(c * INDEX_HEADS * key)
                        .word(c * INDEX_HEADS)
                        .word(c * stream_rows(s))
                        .word(c * INDEX_HIST_BINS);
                }
            }
        }
        let cand = hp
            .candidates
            .filter(|_| card.clone().any(|l| hp.candidate_role(l).is_some()));
        if let Some(mask) = cand {
            let src = card
                .clone()
                .find(|&l| hp.candidate_role(l) == Some(CandidateRole::Source))
                .and_then(|l| planner.layer_stream(l))
                .ok_or_else(|| {
                    refuse(format!(
                        "the card's layers {card:?} hold a consumer of the candidate mask of \
                         layer {} and not that layer",
                        mask.source_layer
                    ))
                })?;
            let blocks_of = stream_rows(src).div_ceil(mask.block_size.max(1));
            for c in 1..=m {
                select = select.word(c * blocks_of);
            }
            select = select.word(m + 1);
            for _ in 0..rows {
                select = select.word(m * mask.topk_blocks);
            }
        }
        select = q8act(select, 1, n);
    }

    let q_rows = m * hp.n_head;
    let group_k = hp.n_head * hp.head_dim / hp.o_groups.max(1);
    let window_rows = ctx.min(hp.window);
    let comp_keys = if any_stream { list_len } else { 0 };
    let segs = attn_segments(window_rows, comp_keys);
    let index_rows = if any_indexer { m } else { 0 };
    let mut scratch = q8act(Part::new(ATTN_SCRATCH), 1, n);
    scratch = q8act(scratch, 1, hp.q_lora_rank);
    scratch = q8act(scratch, hp.o_groups, group_k);
    scratch = q8act(scratch, 1, hp.o_groups * hp.o_lora_rank);
    if m > 1 && any_source {
        scratch = scratch.word(gm * key);
    }
    let scratch = hc_pre(scratch, hp.hc.streams * n, 1, hc_mix(hp))
        .word(hc_mix(hp) * m)
        .word(hc_mix(hp) * m)
        .word(m * n)
        .word(m * hp.q_lora_rank + m * hp.head_dim + index_rows * INDEX_HEADS)
        .word(m * hp.q_lora_rank)
        .word(q_rows * hp.head_dim + index_rows * INDEX_HEADS * key)
        .word(m * hp.head_dim)
        .word(q_rows * segs * hp.head_dim)
        .word(q_rows * segs * 2)
        .word(q_rows * hp.head_dim)
        .word(m * hp.o_groups * hp.o_lora_rank)
        .word(m * n);

    let image = image_words(hp, ratios, m)?;
    let params = Part::new(PARAMS).word(sets * CHUNKS_MAX * image);

    let glue = match &hp.engram {
        Some(e) => {
            let rows_values = e.rows_per_token() * e.key_length;
            let wide = (hp.hc.streams + 1) * n;
            let mut g = Part::new(GLUE).word(m * rows_values);
            for c in 1..=m {
                g = q8act(g, c, rows_values);
            }
            g.word(m * wide)
                .word(m * wide)
                .word(m * hp.hc.streams * n)
                .word(m * hp.hc.streams)
        }
        None => Part::new(GLUE),
    };

    let (ff, used, experts) = (hp.experts.ff, hp.experts.n_used, hp.experts.n_expert);
    let reads = FfnReads::of(kinds, ff);
    let cap = T_MAX;
    let slot_cols = cap * used;
    let n_sb = n / 256;
    let mix = hc_mix(hp);
    let mut ffn = Part::new(FFN_ROWS)
        .word(cap * n)
        .word(cap * used)
        .word(cap * used)
        .word(cap * used);
    for _ in 0..sets {
        ffn = ffn.word(cap * mix);
    }
    ffn = ffn
        .word(cap * n)
        .word(cap * n)
        .word(cap * n)
        .word(cap * experts)
        .word(m * n);
    for c in 1..=m {
        ffn = q8act(ffn, c, n);
    }
    ffn = ffn.word(m * mix).word(m * ff);
    if reads.sh_q8_1 {
        for c in 1..=m {
            ffn = q8act(ffn, c, ff);
        }
    }
    let ffn = ffn
        .word(m * n)
        .with(cap * 64 * n_sb.div_ceil(2), 8)
        .word(cap * 2 * n_sb)
        .word(slot_cols * n)
        .word(experts);
    let tiles = if reads.fused {
        let p = Part::new(FFN_TILES).bytes_buffer(tier_block_scratch_bytes(
            n as u64,
            ff as u64,
            slot_cols as u64,
        ));
        let p = q8act(p, cap, n).word(slot_cols * ff).word(slot_cols * ff);
        q8act(p, slot_cols, ff)
    } else {
        Part::new(FFN_TILES)
    };
    let leg = if hp.on_leg() {
        Part::new(FFN_LEG).bytes_buffer(kernels::leg_bytes(
            LEG_PIECE as u64,
            used as u64,
            n as u64,
            ff as u64,
            reads.leg,
        ))
    } else {
        Part::new(FFN_LEG)
    };
    let mut places = Part::new(FFN_PLACES);
    if lv.tiered {
        places = places.word(slot_cols);
        for _ in 0..sets {
            places = places.word(slot_cols).word(slot_cols).word(slot_cols);
        }
    }
    if lv.hoststream {
        places = places.word(cap * used);
    }

    // The spare pairs, then each set.
    let mut set_part = Part::new(SETS);
    let pair = |p: Part| p.word(T_MAX * hp.hc.streams * n).word(T_MAX * n);
    for _ in 0..set_spares(sets, lv.bulk) {
        set_part = pair(set_part);
    }
    for _ in 0..sets {
        set_part = pair(set_part);
        for _ in 0..writers {
            set_part = set_part.word(T_MAX * list_len);
        }
        if lv.tap_width > 0 {
            set_part = set_part.word(T_MAX * lv.tap_width);
        }
    }
    let staging = Part::new(STAGING).with(staging_rows(lv.bulk) * hp.head_dim, 2);
    let wide = AttnBatchCard {
        any_source,
        any_indexer,
        whole: lv.bulk,
        segs,
        streams: ratios.len(),
    };
    let attn_batch = AttnBatchLens::of(hp, T_MAX, sets, wide).part();
    Ok(Parts::new(vec![
        attn_words_part,
        select,
        scratch,
        params,
        glue,
        ffn,
        tiles,
        leg,
        places,
        set_part,
        staging,
        attn_batch,
    ]))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use super::*;

    fn bytes_by_part(p: &Parts) -> Vec<(&'static str, u64)> {
        p.parts().iter().map(|q| (q.name(), q.bytes())).collect()
    }

    /// Four window-only layers of width 256 (`Hparams::tiny`) at 1,024
    /// positions, the planned levers (group 2: three sets, the host stream's
    /// places, no tier, no tap), derived by hand from the code:
    ///
    /// - attn words: an image row of 8 tokens is 2,076 words (positions 8,
    ///   windows 16 at 8, four tables of 8·64 from 24 to 2,072, `top_k` at
    ///   2,072, rounded to 4), 65·3 = 195 rows, and two pair buffers of
    ///   16 + 4·512 = 2,064: 4·(195·2,076 + 2·2,064) = 1,635,792.
    /// - attn select: no compressor, no indexer: 0.
    /// - attn scratch: four q8_1 forms of one column of 256 (2,088 B each:
    ///   512 + 1,024 + 512 + 32 + 8), HC_PRE over 4·256 (two pieces: 384 +
    ///   16 + 1 words), and 22,944 words of chunk buffers (24·8 twice,
    ///   8·256 eight times, 8·512, two segments of 64 keys: 8·2·256 and
    ///   8·2·2): 8,352 + 1,604 + 91,776 = 101,732.
    /// - params: a step image of 8 tokens is 4,128 words (tokens 32, tables
    ///   2,048, F32 embedding rows 2,048), 195 of them: 3,219,840.
    /// - ffn rows: 866,560 words (512·256 rows, three 512·2 lists, three
    ///   512·24 mixes, three 512·256 rows, 512·64 logits, 8·256, 8·24,
    ///   8·256, 8·256, 512·2 scales, 1,024·256 slot rows, 64 counts), the
    ///   chunk's q8_1 at 1..=8 columns (2,088·36) and the union's q3 plane
    ///   (512·64·8): 3,466,240 + 75,168 + 262,144 = 3,803,552.
    /// - ffn places: the host stream's 512·2 words: 4,096.
    /// - batch sets: three of 2·512·4·256 + 2·512·256 words, no writer:
    ///   15,728,640.
    /// - staging: a chunk's 8·256 halves: 4,096.
    /// - attn batch: sub-blocks of 128; 909,312 f32 words (512·24 twice,
    ///   nine of 128·256, 128·512, 512·256, 3·4·512·64), the q8_1 forms at
    ///   the twelve counts (276 columns, twice) and two of 128 columns
    ///   (2,088·(552 + 256)), wo_a's at the eight chunk counts (2,088·36),
    ///   HC_PRE over 65 groups (26,065 words):
    ///   3,637,248 + 1,687,104 + 75,168 + 104,260 = 5,503,780.
    ///
    /// A bulk load of the same group: one spare for the three sets, 4 pairs of
    /// 2,621,440; a sub-block's staging, 128·256 halves; and the sub-block's
    /// attention: 128 latent rows (32,768 words), one head's partials over the
    /// window's 2 segments (128·2·256 and 128·2·2), and three batches'
    /// positions (3·512) and window counts (3·2·512), 413,696 more.
    #[test]
    fn each_part_is_its_hand_derived_bytes() {
        let hp = Hparams::tiny(4);
        let parts = prompt_parts(&BatchShape::planned(&hp, 0..4, 1024, false)).expect("parts");
        assert_eq!(
            bytes_by_part(&parts),
            vec![
                (ATTN_WORDS, 1_635_792),
                (ATTN_SELECT, 0),
                (ATTN_SCRATCH, 101_732),
                (PARAMS, 3_219_840),
                (GLUE, 0),
                (FFN_ROWS, 3_803_552),
                (FFN_TILES, 0),
                (FFN_LEG, 0),
                (FFN_PLACES, 4_096),
                (SETS, 15_728_640),
                (STAGING, 4_096),
                (ATTN_BATCH, 5_503_780),
            ]
        );
        assert_eq!(parts.bytes(), 30_001_528);
        let bulk = prompt_parts(&BatchShape::planned(&hp, 0..4, 1024, false).with_bulk(1024))
            .expect("parts");
        let of = |name| bulk.part(name).map(Part::bytes);
        assert_eq!(
            [SETS, STAGING, ATTN_BATCH].map(of),
            [Some(10_485_760), Some(65_536), Some(5_917_476)]
        );
    }

    /// The fixture's prompt term, the plan's `prompt=` on a card of 2 MiB
    /// granules with an expert tier, every fixture layer on the stage card:
    /// at the gates' 32,768 positions (`gate-gpu-ds41-residency-a`'s
    /// callstream) and at 4,096 (`engram-layout`'s and `dspark-loop`'s
    /// `--ctx 4096`). Only the indexer's scores follow the context:
    /// 36·(ctx/2 + ctx) words over the token counts 1..=8 at ratios 2 and 1;
    /// the attention batch adds wo_a's q8_1 at the eight chunk counts
    /// (25,856 B a column of 8,192: 930,816 B, within the same granules).
    #[test]
    fn the_fixture_shape_sums_to_its_prompt_term() {
        let hp = Hparams::v41_fixture_model();
        let granule = NonZeroU64::new(2 << 20).expect("not zero");
        let at = |ctx| {
            let p =
                prompt_parts(&BatchShape::planned(&hp, 0..9, ctx, true)).expect("fixture parts");
            (p.bytes(), p.card_bytes(granule))
        };
        assert_eq!(
            [at(32_768), at(4096)],
            [(661_950_272, 675_282_944), (655_757_120, 668_991_488)]
        );
    }

    /// The bulk pass over the tiny file, by hand from the code: 1,024
    /// positions are a group of 2 and three sets, 1,536 rows of width 256 at
    /// 2 experts a token, one run of them (3,072 slots).
    ///
    /// - Kept: route tables of 3,072 slots, one a layer of four and one a
    ///   segment size of sixteen; 64 experts are eight segments a layer, two
    ///   shares of 9 maps of 64 words; the front's group ids (512 words) and,
    ///   with the shared expert's, three one-expert tables (512 slots, 9 tiles
    ///   of two words, two counts, 512 zeros: 4,176 B).
    /// - The span: four segments of sixteen 1,000-byte experts with three
    ///   alignments, the rows, the GEMM's two forms of 256 values (808 bytes
    ///   a column), its gates and ups, the downs, every length a multiple of
    ///   256 bytes but the segments', the images' and HC_PRE's; five maps of
    ///   64 words for each of four layers; the images' three sets and the sets
    ///   of a wide group (three and one spare), where the batch keeps the
    ///   default's.
    /// - Of the span too, HC_PRE over 65 groups of 8 tokens in two pieces
    ///   (24,960, 1,040 and 65 words, the last two ending 192 and 252 bytes
    ///   short) and its mixes (24·512); the front over a batch's 512 tokens,
    ///   every width 256 and one output group: seven f32 rows (917,504 words),
    ///   four q8_1 forms of 512 columns and one q8 form (four steps of 80 bytes
    ///   a column); the attention's: three batches'
    ///   four tables of 512·64, the latent row of 128 tokens, the partials of
    ///   its one head over two segments (128·2·256 and 128·2·2), 3·512
    ///   positions and 3·2·512 counts. A group of the default's three sets
    ///   takes no more chunk rows than it.
    #[test]
    fn the_bulk_room_is_its_hand_derived_bytes() {
        let hp = Hparams::tiny(4);
        let shape = BatchShape::planned(&hp, 0..4, 1024, false);
        let room = bulk_room(&shape, 1000, 1024).expect("room");
        let form = 2_088;
        let routes = 20 * (8 * 3072 + 8 * (48 + 64) + 8);
        let tables = 4 * 512 + 3 * 4_176;
        assert_eq!(room.kept.bytes(), routes + 4 * 2 * 9 * 64 + tables);

        let ring = 4 * (16_000u64 + 768).next_multiple_of(256);
        let rows = 4 * (2 * 1536 * 256 + 2 * 1536 * 2 + 3072);
        let gemm = 1536 * form + 2 * 4 * 3072 * 256 + 3072 * form + 4 * 3072 * 256;
        // Three sets of a default group's images end half an alignment short.
        let images = 3_219_840 + 128;
        let sets = 4 * 2_621_440;
        let maps = 4 * 5 * 4 * 64;
        let hc = 4 * (24_960 + 1_040 + 65 + 12_288) + 192 + 252;
        let front = 4 * 917_504 + 4 * 512 * form + 512 * 4 * 80;
        let attn = 4 * (393_216 + 128 * 256 + 128 * 512 + 128 * 4 + 1_536 + 3_072);
        assert_eq!(
            room.span,
            ring + rows + gemm + maps + images + sets + hc + front + attn
        );
    }

    /// The host half of the same pass, by hand: 24 staged experts of 1,000
    /// bytes; one chunk of the three sets' 1,536 rows, each its activation and
    /// its sum of 256 values and two layers' picks and weights of 2; slabs of
    /// 1,536 columns, a slot a column, whose activation column of 256 values
    /// takes 296 bytes (q8_K's stride in the host kernels), two of them a
    /// column and one a slot with a gate, an up and a down row.
    ///
    /// The chunks hold a pass at any cut: 33 batches of 512 rows or fewer, eight
    /// a chunk, are five where a chunk of its own for the cut one would be six.
    /// A context the lever's half still holds plans that half.
    #[test]
    fn the_bulk_host_half_is_its_hand_derived_bytes() {
        let hp = Hparams::tiny(4);
        let shares = 4 * 1536 * (2 * 256 + 2 * 2 * 2);
        let slabs = 2 * 1536 * 296 + 1536 * (296 + 4 * 3 * 256);
        assert_eq!(bulk_host_bytes(&hp, 1000, 1024), 24 * 1000 + shares + slabs);
        // Two sites of 24 rows, each 8 blocks of 34 bytes and an id, for the
        // three sets' tokens; a table read a token at a time makes none.
        let mut sites = Hparams::v41_fixture_model();
        let rows = 1536 * 2 * 24 * (8 * 34 + 4);
        assert_eq!(rows_ahead_bytes(&sites, 1024), rows);
        assert_eq!(rows_ahead_bytes(&hp, 1024), 0);
        let with = bulk_host_bytes(&sites, 1000, 1024);
        sites.rows.engram = Some(GgmlType::MXFP8);
        assert_eq!(rows_ahead_bytes(&sites, 1024), 0);
        assert_eq!(with - bulk_host_bytes(&sites, 1000, 1024), rows as u64);
        assert_eq!(bulk_chunks(1024), (1536, 1));
        assert_eq!(bulk_chunks(4096), (4096, 2));
        assert_eq!(bulk_chunks(16_384), (4096, 5));
        let most = |ctx| bulk_most(16_384, ctx);
        assert_eq!(
            [262_144, 16_384, 8_193, 8_192, 4_097, 4_096].map(most),
            [16_384, 16_384, 16_384, 8_192, 8_192, 4_096]
        );
    }

    /// A load that pins its largest pass's half and then runs its smallest pass first
    /// holds more than the smallest counts and no more than the largest does, so the call
    /// keeps the pass; the largest pass after it asks the books for the rest and holds
    /// just its own count. A load that pins nothing holds each call's own count, the first
    /// one's too. A byte past the largest made is past the most.
    #[test]
    fn a_small_first_pass_fits_beside_the_half_a_load_pinned_for_its_largest() {
        let hp = Hparams::v41_fixture_model();
        let host = |rows| bulk_host_bytes(&hp, 1000, rows);
        let slabs = |rows| bulk_slab_bytes(&hp, rows) as u64;
        let (small, large) = (2048, bulk_most(16_384, 16_384));
        let mut made = BulkHostMade::default();
        made.pin(host(large));
        let mut held = host(large) - slabs(large);
        assert!(!made.asked());

        assert_eq!(made.asks(host(small)), host(small));
        made.ask(host(small));
        held += slabs(small);
        assert!(held > host(small), "a pinned half past the small pass's");
        assert!(held <= made.most(), "{held} held, {} at most", made.most());

        assert_eq!(made.asks(host(large)), host(large) - host(small));
        made.ask(host(large));
        held += slabs(large) - slabs(small);
        assert_eq!((held, made.asks(host(small))), (made.most(), 0));

        let mut bare = BulkHostMade::default();
        bare.ask(host(small));
        assert_eq!(bare.most(), host(small));
        bare.ask(host(large));
        assert_eq!((bare.most(), bare.asked()), (host(large), true));
    }

    /// A pass of any row count costs the load the default group's buffers but
    /// the block's mixes a batch and the staging, and the span holds all a
    /// group of its batches takes past them.
    #[test]
    fn a_bulk_load_keeps_the_default_groups_buffers() {
        let hp = Hparams::v41_fixture_model();
        let shape = BatchShape::planned(&hp, 0..hp.n_layer, 8192, false);
        let own = prompt_parts(&shape).expect("own");
        for rows in [1024, 2048, 4096, 16384] {
            let room = bulk_room(&shape, 1000, rows).expect("room");
            let wide = prompt_parts(&shape.clone().with_bulk(rows)).expect("wide");
            let mut lacks = 0;
            for ((p, o), w) in room.batch.parts().iter().zip(own.parts()).zip(wide.parts()) {
                assert_eq!((p.name(), o.name()), (w.name(), w.name()));
                if [FFN_ROWS, STAGING].contains(&p.name()) {
                    assert_eq!(p, w);
                } else {
                    assert_eq!(p, o);
                    lacks += w.bytes().saturating_sub(o.bytes());
                }
            }
            let mixes = 4 * (group_sets(rows / T_MAX) - 3) * hc_mix(&hp) * T_MAX;
            // Halves, two bytes a value.
            let staging = 2 * (SUB_TOKENS - CHUNK) * hp.head_dim;
            assert_eq!(
                room.batch.bytes() - own.bytes(),
                (mixes + staging) as u64,
                "{rows} rows"
            );
            let runs = bulk_rows(&hp, hp.n_layer, 1000, rows).bytes();
            assert!(room.span >= runs + lacks, "{rows} rows");
        }
    }

    /// The rule a load without a bulk pass cuts by, stated apart from
    /// [`SubBlocks`]: the largest power of two of whole chunks, 16 at most,
    /// wherever the run starts.
    fn default_rule(cuts: &[Range<usize>], from: usize, end: usize) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        let mut k = from;
        while k < end {
            let run = cuts[k..end].iter().take_while(|c| c.len() == CHUNK).count();
            let n = [16, 8, 4, 2, 1].into_iter().find(|&n| n <= run);
            out.push(k..k + n.unwrap_or(1));
            k += n.unwrap_or(1);
        }
        out
    }

    /// A batch's chunks as a prompt call cuts them: at multiples of [`CHUNK`].
    fn cuts_of(batch: &Range<usize>) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        let mut at = batch.start;
        while at < batch.end {
            let next = ((at / CHUNK + 1) * CHUNK).min(batch.end);
            out.push(at..next);
            at = next;
        }
        out
    }

    /// Batches of 20,000 calls: a first position below 65,536, 1 to 4,096
    /// ids, a batch cut of 64 to [`T_MAX`], and two starts in each batch's
    /// chunks. `check` gets a batch's chunks and the starts.
    fn random_calls(mut check: impl FnMut(&[Range<usize>], usize, usize)) {
        // splitmix64.
        let mut state = 0x6473_3431_7375_6273_u64;
        let mut draw = |below: usize| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            usize::try_from((z ^ (z >> 31)) % below as u64).expect("below a usize")
        };
        for _ in 0..20_000 {
            let (first, n) = (draw(65_536), 1 + draw(4_096));
            let cut = 64 << draw(4);
            for batch in runtime::prompt::batches(first, n, cut) {
                let cuts = cuts_of(&batch);
                let (a, b) = (draw(cuts.len() + 1), draw(cuts.len() + 1));
                check(&cuts, a.min(b), a.max(b));
            }
        }
    }

    /// Without the one launch — every layer of a load without a bulk pass, and
    /// the latent parts of one with it — a batch is cut by the default rule
    /// wherever it starts, and into no more sub-blocks than that rule's bound
    /// (the timing events are counted by it).
    #[test]
    fn the_default_sub_blocks_know_no_staging_edge() {
        let mut crossed = 0;
        random_calls(|cuts, run, full| {
            for (k, end) in [(run, full), (full, cuts.len()), (0, cuts.len())] {
                let got: Vec<_> = SubBlocks::new(cuts, k, end, false).collect();
                assert_eq!(
                    got,
                    default_rule(cuts, k, end),
                    "{cuts:?} from {k} to {end}"
                );
                assert!(got.len() <= 2 + (end - k) / 16 + 4);
                assert!(got.len() <= SubBlocks::bound(end - k, false));
                crossed += got
                    .iter()
                    .filter(|sb| {
                        cuts[sb.start].start / SUB_TOKENS != (cuts[sb.end - 1].end - 1) / SUB_TOKENS
                    })
                    .count();
            }
        });
        // The calls reach what tells the two rules apart.
        assert!(
            crossed > 10_000,
            "{crossed} sub-blocks cross a multiple of 128"
        );
        assert_eq!(SubBlocks::bound(CHUNKS_MAX + 1, false), 2 + 66 / 16 + 4);
        // By hand: 512 positions from 8 are 64 whole chunks.
        let cuts = cuts_of(&(8..520));
        let sizes = |one_launch| -> Vec<usize> {
            SubBlocks::new(&cuts, 0, cuts.len(), one_launch)
                .map(|sb| sb.len())
                .collect()
        };
        assert_eq!(sizes(false), [16, 16, 16, 16]);
        assert_eq!(sizes(true), [8, 4, 2, 1, 16, 16, 16, 1]);
    }

    /// With the one launch, a sub-block's rows stay inside the staging: its
    /// positions modulo [`staging_rows`] rise by one from its first to its
    /// last. The sub-blocks cover the chunks in order, at a count of
    /// [`SUB_COUNTS`], within the bound.
    #[test]
    fn a_one_launch_sub_block_never_passes_the_staging() {
        let rows = staging_rows(true);
        random_calls(|cuts, run, full| {
            for (k, end) in [(run, full), (full, cuts.len()), (0, cuts.len())] {
                let subs: Vec<_> = SubBlocks::new(cuts, k, end, true).collect();
                let mut at = k;
                for sb in &subs {
                    assert_eq!(sb.start, at, "{cuts:?}: {subs:?}");
                    at = sb.end;
                    let (first, last) = (cuts[sb.start].start, cuts[sb.end - 1].end);
                    assert!(
                        first % rows + (last - first) <= rows,
                        "positions {first}..{last} pass the staging's last row"
                    );
                    assert!(SUB_COUNTS.contains(&(last - first)));
                }
                assert_eq!(at, end.max(k));
                assert!(subs.len() <= SubBlocks::bound(end - k, true));
            }
        });
    }

    /// An engram site adds its rows' two forms and its gates to the front:
    /// V4.1's rows, 6,144 values, and its projection, 25,600, fit the
    /// attention's buffers.
    #[test]
    fn an_engram_site_adds_its_rows_forms_and_gates() {
        let with = Hparams::v41_fixture_model();
        let mut without = with.clone();
        without.engram = None;
        let front = |hp: &Hparams| BulkFront::of(hp).rows(Part::new(BULK)).bytes();
        // 512 tokens of 96 steps of 80 bytes; of 24 super-blocks in q8_1, 768
        // bytes of codes in three widths, 32 of sums and 8 of scales each; and
        // of four f32 gates.
        assert_eq!(
            front(&with) - front(&without),
            3_932_160 + 9_928_704 + 8_192
        );
    }

    /// The made figures of a body that allocated a part short are refused,
    /// the part named.
    #[test]
    fn a_batch_off_its_parts_is_refused_by_part() {
        let hp = Hparams::tiny(4);
        let parts = prompt_parts(&BatchShape::planned(&hp, 0..4, 1024, false)).expect("parts");
        let mut made = bytes_by_part(&parts);
        assert_eq!(parts.check("ds41", &made), Ok(()));
        made[9].1 -= 4;
        let e = parts.check("ds41", &made).expect_err("the sets are short");
        assert_eq!(e.apart.len(), 1);
        assert!(
            e.to_string()
                .contains("batch sets made 15728636 B planned 15728640 B (-4 B)")
        );
    }
}
