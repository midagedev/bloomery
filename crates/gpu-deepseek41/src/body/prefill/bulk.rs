//! A bulk prompt pass (`BLOOMERY_PREFILL_BULK`): the group's batches layer by
//! layer, a layer's host experts shared between the card and the host.
//!
//! A layer of a pass runs in three steps. Each batch's route in order — its
//! attention, whose caches the next batch reads, its norm and its picks —
//! with the batch's rows kept in the pass's ([`FfnBulk`]) and, a chunk of
//! batches at a time ([`Chunk`]), copied to the host behind the route. Then
//! the layer's experts over all the rows: the resident stack where it is, and
//! of the others those the pass's own counts put on the link, the hottest,
//! streamed into card segments by the common lane ([`BulkShare::split`],
//! [`BulkLane`]); no expert no row reaches moves. Then each chunk's host
//! experts in one union call ([`BulkShare::serve`]) and each of its batches'
//! shadow and join, the pass's sums standing for its card sum. A batch's
//! route at the next layer follows its join here, so the next layer's first
//! chunk is down, and its copies under way, while this layer's last batches
//! run; two shares take the layers in turn.
//!
//! **Threads.** A layer's unions run on a thread of their own ([`HostSide`]),
//! chunk after chunk, on the cpu the pool counts as its dispatcher's; the
//! pass's thread moves aside for the length of the pass ([`Aside`]) and
//! enqueues a chunk's joins and routes while the next chunk's union runs.
//!
//! **The engram rows.** The pass's own threads read them from the drive while
//! the layers before a site run ([`super::ahead`]), where the site's step runs
//! over a whole batch and its table is Q8_0; else the group's images carry
//! them, read before the pass.
//!
//! **Which layers.** All of the body's: a layer the CED triangle leaves a few
//! rows splits as one with thousands does, by its counts. Its three stacks are
//! each of any type the grouped GEMM reads ([`accepts::ds41_bulk_refuses`]):
//! the pass has one path, and a stack brings its type along. A body with an
//! expert tier, or with a stack that GEMM does not read, is refused at load.
//!
//! **Which calls.** The call of a text prompt of [`least`] ids or more, or of the
//! lever's rows where they are fewer ([`long`]), a pass after a pass of its size's rows ([`sizes`]);
//! every other call runs the prompt batch's own groups, and is counted
//! ([`LoanStats`]). A pass's attention runs in one launch a sub-block where the
//! layer allows it ([`LayerKind::one_launch`]).
//!
//! **Room.** A call's own: the pass's streams, folds and params (traded for
//! the prompt batch's), its rows, the attention piece's rows and tables for
//! the pass's batches, the scratch of the projections, of HC_PRE and of the
//! GEMMs, the segments and the maps are cut from one span ([`Span`]) and
//! dropped at the call's end. With the residency machine on, the span is the
//! tail slots of the experts' stacks, lent for the call ([`Loan`]): their
//! experts reach the pass as copies, a layer ahead ([`Bulk::ahead`]), and fill
//! their slots again behind it. With the machine off, no owner can lend a slot: a lever
//! that names the pass has the load keep a span, and an unset one runs none.
//!
//! **The pick.** The machine chooses the card's experts again for the decode by
//! what the call's last rows routed. A fresh load's first long prompt moves
//! most of them, gigabytes over the link, so the call's last pass starts a
//! layer's moves as soon as it has read the layer ([`Bulk::pick_under`]): the
//! copies run under the layers after it. The slots the call borrowed hold its
//! room until the pass is over, so they take their part of the pick behind the
//! way back ([`Body::bulk_close`]), and the two leave the experts one pick
//! would.
//!
//! **A K/V that grows.** A call's positions take their pages before its room
//! opens ([`Body::begin_call`]), from the tail of the same stacks, and a reset
//! gives them back. So a call plans its room over the slots the experts hold
//! then ([`Bulk::fit`]): the size its ids ask for, a smaller one where the slots
//! lend less, and no pass, counted, where they lend none its room. Nothing
//! grows while a room is open.
//!
//! **A call in parts.** Each part ([`super::prompt_part`]) holds whole passes
//! of the call, planned at the call's size, and borrows the slots by itself, so
//! every expert is back on the card for the rounds between two parts. The
//! machine picks behind the last one alone, by the last rows of the whole call:
//! the sequence keeps those of the parts before ([`super::OpenCall`]).
//!
//! **What a load pays.** The card keeps the pass's tables alone. The pinned
//! host memory ([`Bulk::ready`]) is made at load for the largest pass the
//! load's positions hold, where the plan leaves it room beside every host
//! expert; where the plan pages experts out for it, by the first call that
//! runs a pass, and again by the first larger one.
//!
//! **A copy that fails.** Inside the pass it reaches the layer's sums as other
//! bytes than its expert's. The next layer's split asks the lane behind its
//! wait for the routing, before it reads a pick, and the group's end behind
//! its read of the fault word ([`Body::bulk_ran`]), before a row or a token of
//! it is used; both waits are the pass's own. The copy is that call's error,
//! over any fault its bytes raised, and no later call's: the call is taken
//! back, and the way back copies the lent slots' experts again. On the way back
//! a copy that fails leaves a slot
//! without its expert, which nothing copies again: every later step and call is
//! refused until a new load ([`Bulk::experts_held`]).
//!
//! **Where it comes from.** The experts' slots lent to the prompt pass and the
//! copies sent ahead of a layer's routes are ideas of Basalt's prompt pass
//! (MIT), the few-row experts left to the CPU beside them one of Maya's. The
//! design was followed; no code of either is here.

use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Instant;

use bloomery_gpu::host::bulk::{
    BulkCfg, BulkHost, BulkLane, BulkStats, HeldFailure, Loan, LoanLayer, LoanMaps, Ring, Rooms,
    Segment,
};
use bloomery_gpu::host::bulk_share::{BulkShare, ShareShape, ShareStats, copy_of};
use bloomery_gpu::host::reseat::{Reseating, tally};
use bloomery_gpu::host::slots::{HOST, Slot};
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::host::swap::{Piece, SwapSource, Transform};
use bloomery_gpu::{WindowMut, make_beside};
use bloomery_levers::PrefillBulk;
use model::arch::deepseek41::batch::{
    AttnBatchLens, BulkFront, BulkHostMade, bulk_chunks, bulk_half, bulk_host_bytes, bulk_most,
    bulk_room,
};
use model::arch::names::routed_stacks;
use model::placement::accepts;
use model::r8file::R8Pair;
use runtime::reseat::{Policy, ROWS};
use runtime::xsplit::Constants;

use super::*;
use crate::chain::ffn::{BulkStack, FfnBulk, HOST_SUMS, HostChunk};
use crate::chain::glue::SiteRows;
use crate::router::N_USED;
use crate::swap::R8Kernels;

const BULK: &str = "BLOOMERY_PREFILL_BULK";

/// Experts a segment holds, and the segments of the ring: the plan's.
const SEGMENT_EXPERTS: usize = batch41::BULK_SEGMENT_EXPERTS;
const SEGMENTS: usize = batch41::BULK_SEGMENTS;

/// Rows of a chunk: one union call's, and one run's of the GEMMs.
const CHUNK_ROWS: usize = batch41::BULK_WIDE;

/// Slots a row the union's slabs have room for: the plan's.
const SHARE_SLOTS: usize = batch41::BULK_SHARE_SLOTS;

/// The copies of a pick under a pass that may wait for their staging at once: a
/// layer's moves on a card that holds up to this many of its experts, so the
/// pass's thread enqueues them and goes on to the next layer. The machine's own
/// bound is for a pick nothing runs beside.
const PICK_AHEAD: u64 = 96;

/// What the split prices a layer's experts at, whose bytes the lane gives.
/// [derived] the lane's 27.9 GB/s; a host expert's listing at the 130 GB/s the
/// union of 345 experts read at (44.7 ms a layer-batch, the 64K prompt on one
/// RTX 5090, 2026-12-22), and a row at its 35.4 M weights over 3.2 TMAC/s; a
/// slot on the card at 45 TMAC/s.
const PRICES: Constants = Constants {
    lane_b_per_us: 27_900.0,
    host_us_per_col: 11.0,
    host_us_fixed: 130.0,
    card_us_fixed: 0.0,
    card_us_per_col: 0.8,
    union_burst_share: 0.0,
    card_tail_us: 0.0,
    expert_b: 0,
    experts: N_EXPERT,
    top_k: N_USED,
};

/// The bulk lever's positions as whole batches, two or more, refused by name
/// else; nothing to hold where it names none.
pub(in crate::body) fn check_bulk(bulk: PrefillBulk) -> Result<(), GpuError> {
    let rows = bulk.named();
    if rows == 0 || rows >= 2 * T_MAX && rows.is_multiple_of(T_MAX) {
        return Ok(());
    }
    Err(GpuError::Shape {
        what: BULK,
        detail: format!(
            "{rows} positions a pass: a multiple of {T_MAX}, from {}",
            2 * T_MAX
        ),
    })
}

/// One layer's routed stacks, gate, up and down, as the host holds them.
struct LayerSource {
    names: [String; 3],
    types: [GgmlType; 3],
    /// Bytes of one expert in each stack.
    parts: Vec<usize>,
}

/// The lane's source: the file's routed experts as the host union reads them,
/// the gates and ups from the r8 sidecar when the load reads one. It moves
/// nothing between tiers: the machine's calls are refused by name.
struct FileExperts {
    pair: R8Pair,
    layers: Vec<Option<LayerSource>>,
}

impl FileExperts {
    /// The routed stacks of `layers` in `file`, `n_expert` experts each, under
    /// the load's host reading `r8`.
    fn open(
        file: &Arc<Split>,
        r8: bool,
        layers: Range<usize>,
        n_expert: usize,
    ) -> Result<FileExperts, GpuError> {
        let pair = R8Pair::at_load(Arc::clone(file), r8).map_err(|e| GpuError::plan(BULK, e))?;
        let mut out = Vec::with_capacity(layers.end);
        for l in 0..layers.end {
            let names = routed_stacks(l);
            let infos = names.each_ref().map(|n| file.find(n).map(|(_, t)| t));
            let [Some(g), Some(u), Some(d)] = infos else {
                out.push(None);
                continue;
            };
            let parts = [g, u, d]
                .iter()
                .map(|t| {
                    let bytes = usize::try_from(t.nbytes).unwrap_or(usize::MAX);
                    if bytes.is_multiple_of(4 * n_expert) {
                        Ok(bytes / n_expert)
                    } else {
                        Err(GpuError::Shape {
                            what: BULK,
                            detail: format!(
                                "layer {l}'s routed stack of {bytes} bytes: whole words for each \
                                 of {n_expert} experts"
                            ),
                        })
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            out.push(Some(LayerSource {
                types: [g.ty, u.ty, d.ty],
                names,
                parts,
            }));
        }
        Ok(FileExperts { pair, layers: out })
    }

    fn layer(&self, layer: usize) -> Result<&LayerSource, GpuError> {
        self.layers
            .get(layer)
            .and_then(Option::as_ref)
            .ok_or_else(|| GpuError::Shape {
                what: BULK,
                detail: format!("layer {layer} holds no routed stacks"),
            })
    }

    /// Whether the host's gates and ups are the r8 layout, which the card
    /// unpacks.
    fn r8(&self) -> bool {
        self.pair.r8().sidecar().is_some()
    }

    fn no_machine(what: &'static str) -> GpuError {
        GpuError::State {
            what,
            missing: "a residency machine's source: a bulk pass's lane only reads",
        }
    }
}

impl SwapSource for FileExperts {
    fn part_bytes(&self, layer: usize) -> &[usize] {
        self.layers
            .get(layer)
            .and_then(Option::as_ref)
            .map_or(&[], |s| &s.parts)
    }

    fn union_tag(&self) -> Result<String, GpuError> {
        Err(FileExperts::no_machine("FileExperts::union_tag"))
    }

    fn source(&self, layer: usize, id: u32, part: usize) -> Result<Piece<'_>, GpuError> {
        let s = self.layer(layer)?;
        let refuse = || GpuError::Shape {
            what: BULK,
            detail: format!("part {part} of layer {layer}'s expert {id}"),
        };
        let (name, &per) = s
            .names
            .get(part)
            .zip(s.parts.get(part))
            .ok_or_else(refuse)?;
        let whole = match self.pair.r8().sidecar() {
            Some(side) if part < 2 => side.data(name).map_err(|e| GpuError::plan(BULK, e))?,
            _ => self
                .pair
                .split()
                .data(name)
                .map_err(|e| GpuError::plan(BULK, e))?,
        };
        let at = id as usize * per;
        Ok(Piece {
            bytes: whole.get(at..at + per).ok_or_else(refuse)?,
            transform: Transform::Identity,
            with: &[],
        })
    }

    fn dest(&self, _: usize, _: usize, _: u32) -> Result<sys::CUdeviceptr, GpuError> {
        Err(FileExperts::no_machine("FileExperts::dest"))
    }

    fn prepare_victim(&self, _: usize, _: u32) -> Result<(), GpuError> {
        Err(FileExperts::no_machine("FileExperts::prepare_victim"))
    }

    fn host_resident(&self, _: usize, _: u32) -> Result<bool, GpuError> {
        Ok(true)
    }

    fn release_host(&self, _: usize, _: u32) -> Result<u64, GpuError> {
        Err(FileExperts::no_machine("FileExperts::release_host"))
    }
}

/// Batches of a pass whose blocks the host serves in one call: the members
/// from `first`, whose rows are the pass's from `at`, `rows` of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Chunk {
    first: usize,
    members: usize,
    at: usize,
    rows: usize,
}

/// The chunks of a pass whose members hold `rows` block rows each: whole
/// members in order, at most `cap` rows a chunk. A member with none joins the
/// chunk it falls in, and one with more than `cap` is a chunk of its own.
fn chunks(rows: &[usize], cap: usize) -> Vec<Chunk> {
    let mut out: Vec<Chunk> = Vec::new();
    let mut at = 0;
    for (j, &n) in rows.iter().enumerate() {
        match out.last_mut() {
            Some(c) if c.rows + n <= cap => {
                c.members += 1;
                c.rows += n;
            }
            _ => out.push(Chunk {
                first: j,
                members: 1,
                at,
                rows: n,
            }),
        }
        at += n;
    }
    out
}

/// The most ids an unset lever asks of a prompt before it runs in bulk ([`from_of`]), four times a
/// named one's ([`least`]). V4.1's Q3_K_M file takes it on a card of 32 GB: a server read 8,192 ids
/// at 835 and 943 ids/s against 472 and 507 in groups (`docs/cards/ds41bulk-8k.card`), and at 4,096
/// the prompt tied and the steps after it lost (`docs/cards/ds41bulk-1214.card`).
pub const BULK_FROM: usize = 16 * T_MAX;

/// Bytes of routed experts off the card that one id of a prompt pays for ([`from_of`]).
///
/// A pass reads much the same experts however few ids it holds, over the link or in the host's
/// sums, so its fixed cost goes with the bytes the card does not hold; past that an id costs it
/// 1.4 to 2.1 ms less than the groups. [derived] Q3_K_M leaves 234 GB of them to the host of a 32 GB
/// card, and its prompt with the 128 steps behind it lost 1.4 s at 4,096 ids and won 7.2 s at 8,192:
/// even at 4,760 ids, 49 MB an id. IQ1_M leaves 90 GB, 1,800 ids by the same measure, and 2,048 ids took
/// it 2.55 s against 6.37 in groups.
const OFF_CARD_AN_ID: u64 = 50_000_000;

/// An unset lever's fewest ids on a load that leaves `off_card` bytes of routed experts to the host:
/// the least size of a pass with an id for each [`OFF_CARD_AN_ID`] of them, from a named lever's
/// fewest up to [`BULK_FROM`].
fn from_of(off_card: u64) -> usize {
    let ids = usize::try_from(off_card.div_ceil(OFF_CARD_AN_ID)).unwrap_or(BULK_FROM);
    ids.clamp(4 * T_MAX, BULK_FROM).next_power_of_two()
}

/// Bytes of the widest expert of `source`'s layers `layers`.
fn widest(source: &FileExperts, layers: Range<usize>) -> usize {
    let bytes = |l| source.part_bytes(l).iter().sum();
    layers.map(bytes).max().unwrap_or(0)
}

/// The fewest ids of a prompt whose call runs in bulk (or the lever's rows, where they are
/// fewer) and the fewest rows a longer call's passes are planned at: a pass streams the same
/// experts however few rows it holds, and a shorter call's groups end first. `from` is an unset
/// lever's ([`BodyLevers::bulk_from_ids`]).
fn least(lever: PrefillBulk, from: usize) -> usize {
    match lever {
        PrefillBulk::Unset => from,
        PrefillBulk::Off | PrefillBulk::Rows(_) => 4 * T_MAX,
    }
}

/// Whether a text call of `n` ids asks for a bulk pass.
pub(super) fn asked(levers: &BodyLevers, n: usize) -> bool {
    let rows = levers.bulk_rows();
    rows > 0 && long(least(levers.bulk, levers.bulk_from_ids()), rows, n)
}

/// Whether a call of `n` ids is a prompt's of `least` ids or more ([`least`]), or of
/// `rows`: a session steps the prompt's last id by itself, so the call carries
/// one fewer than the prompt.
fn long(least: usize, rows: usize, n: usize) -> bool {
    n + 1 >= least.min(rows)
}

/// The positions a pass may hold where the lever's most is `rows`, ascending:
/// those, and halves of them in whole batches down to `least`.
fn sizes(rows: usize, least: usize) -> Vec<usize> {
    let half = |r: &usize| Some(bulk_half(*r)).filter(|&h| h >= least);
    let mut out: Vec<usize> = std::iter::successors(Some(rows), half).collect();
    out.reverse();
    out
}

/// The size a call of `n` ids runs passes of, among `sizes` of (positions,
/// bytes of room), ascending, where `holds` bytes can be lent: the least that
/// holds the call, or the most the bytes hold where they hold less, and
/// whether they do. `None` where they hold no size.
fn size_of_call(sizes: &[(usize, usize)], n: usize, holds: usize) -> Option<(usize, bool)> {
    let want = sizes
        .partition_point(|&(rows, _)| rows < n)
        .min(sizes.len().checked_sub(1)?);
    let fit = sizes.partition_point(|&(_, need)| need <= holds);
    Some((want.min(fit.checked_sub(1)?), fit <= want))
}

/// The lane over `source`, whose map has `layers` layers.
fn lane_over(gpu: &Gpu, source: &Arc<FileExperts>, layers: usize) -> Result<BulkLane, GpuError> {
    BulkLane::new(
        gpu.context(),
        Arc::clone(source) as Arc<dyn SwapSource>,
        layers,
        BulkCfg {
            group: batch41::BULK_STAGE_GROUP,
            groups: batch41::BULK_STAGE_GROUPS,
            fill_threads: 8,
            ..BulkCfg::default()
        },
    )
}

const NO_MACHINE: GpuError = GpuError::State {
    what: BULK,
    missing: "the residency machine whose slots the pass borrows",
};

/// The lane, and the card bytes a call cuts its room from.
enum Span {
    /// Kept by the load, whose residency machine is off.
    Own {
        lane: BulkLane,
        room: DeviceBuffer<u32>,
    },
    /// The tail slots of the experts' stacks, borrowed for a call and filled
    /// again behind it.
    Lent(BulkHost),
}

impl Span {
    fn lane(&mut self) -> &mut BulkLane {
        match self {
            Span::Own { lane, .. } => lane,
            Span::Lent(h) => &mut h.lane,
        }
    }

    /// Whether slot `s` of layer `l`'s stacks holds its expert in the open
    /// call.
    fn keeps(&self, l: usize, s: u32) -> bool {
        match self {
            Span::Own { .. } => true,
            Span::Lent(h) => h.loan.keeps(l, s),
        }
    }

    /// The first `bytes` of the span, the call's until [`Span::close`].
    fn open(
        &mut self,
        gpu: &Gpu,
        hybrid: &Hybrid<HostRun>,
        bytes: usize,
    ) -> Result<Rooms, GpuError> {
        match self {
            // SAFETY: the views go before the span (`Bulk`'s field order),
            // and no call opens it while another's are in use.
            Span::Own { room, .. } => Ok(unsafe { Rooms::over(room, gpu.context()) }),
            Span::Lent(h) => {
                let machine = hybrid.swap().ok_or(NO_MACHINE)?;
                h.open(machine, gpu.stream(), bytes)
            }
        }
    }
}

/// The batches' own buffers of a group: a default group's, which the prompt
/// batch keeps, or a pass's, cut for a call and traded for them.
struct GroupSets {
    group: usize,
    images: Vec<u32>,
    params: DeviceBuffer<u32>,
    sets: Vec<BatchSet>,
    spares: Vec<Spare>,
}

impl GroupSets {
    /// Trade these for `b`'s.
    fn trade(&mut self, b: &mut Batch) {
        std::mem::swap(&mut self.group, &mut b.group);
        std::mem::swap(&mut self.images, &mut b.images);
        std::mem::swap(&mut self.params, &mut b.params);
        std::mem::swap(&mut self.sets, &mut b.sets);
        std::mem::swap(&mut self.spares, &mut b.spares);
    }
}

/// The lengths of a pass's [`GroupSets`], the sizing's.
struct SetLens {
    group: usize,
    sets: usize,
    spares: usize,
    params: usize,
    /// Streams, folds, a list per writer of the card's, and with a tap its
    /// rows.
    set: Vec<usize>,
    /// The feature tap's values a row; 0 without a tap.
    tap: usize,
}

impl SetLens {
    /// A pass of `rows` positions over `body`'s layers: the sizing's order is
    /// the spare's streams and folds, then a set's buffers.
    fn of(body: &Body, rows: usize) -> Result<SetLens, GpuError> {
        let tap = body.tap_width();
        let shape = body.batch_shape(body.levers.group, tap).with_bulk(rows);
        let parts = prompt_parts(&shape).map_err(|e| GpuError::plan(BULK, e))?;
        let group = shape.levers.group;
        let (sets, spares) = (
            group_sets(group),
            batch41::set_spares(group_sets(group), true),
        );
        let lens = |name: &str| -> Result<Vec<usize>, GpuError> {
            let p = parts.part(name).ok_or(GpuError::State {
                what: BULK,
                missing: "a part of the batch's sizing",
            })?;
            (0..p.buffers().len())
                .map(|i| p.len(i))
                .collect::<Result<_, _>>()
                .map_err(|detail| GpuError::Shape { what: BULK, detail })
        };
        let (all, params) = (lens(batch41::SETS)?, lens(batch41::PARAMS)?);
        let per = all.len().saturating_sub(2 * spares) / sets;
        let writers = body.lists.first().map_or(0, Vec::len);
        if per != 2 + writers + usize::from(tap > 0) || params.len() != 1 {
            return Err(GpuError::Shape {
                what: BULK,
                detail: format!("{per} buffers a batch set for {writers} list writers"),
            });
        }
        Ok(SetLens {
            group,
            sets,
            spares,
            params: params[0],
            set: all[2 * spares..][..per].to_vec(),
            tap,
        })
    }

    /// The pass's sets from `room`, but its images on the host.
    fn cut(&self, room: &mut Rooms) -> Result<GroupSets, GpuError> {
        let mut sets = Vec::with_capacity(self.sets);
        let mut spares = Vec::with_capacity(self.spares);
        for _ in 0..self.spares {
            spares.push(Spare {
                hc: room.take(self.set[0])?,
                folds: room.take(self.set[1])?,
            });
        }
        let (lists, taps) = self.set[2..].split_at(self.set.len() - 2 - usize::from(self.tap > 0));
        for _ in 0..self.sets {
            sets.push(BatchSet {
                hc: room.take(self.set[0])?,
                folds: room.take(self.set[1])?,
                lists: lists
                    .iter()
                    .map(|&n| room.take(n))
                    .collect::<Result<_, _>>()?,
                taps: taps.first().map(|&n| room.take(n)).transpose()?,
            });
        }
        Ok(GroupSets {
            group: self.group,
            images: Vec::new(),
            params: room.take(self.params)?,
            sets,
            spares,
        })
    }
}

/// What a layer lent for the open call: the map of the slots it keeps, and a
/// map per copy of the lent experts.
#[derive(Default)]
struct LentLayer {
    kept: Option<DeviceBuffer<u32>>,
    copies: Vec<(Vec<u32>, DeviceBuffer<u32>)>,
}

/// A call's hold on the pass's room: views of the span, gone before it is
/// given back.
struct Open {
    ring: Ring,
    /// The default group's buffers while the batch runs the pass's.
    own: GroupSets,
    /// Per layer of the card what it lent; empty where nothing is.
    lent: Vec<LentLayer>,
}

/// A size of a pass: its positions, its batches' own buffers, what a group of
/// them takes of the attention piece, the bytes of the room they are cut
/// from with the pass's rows, and those of its host half
/// ([`bulk_host_bytes`]).
struct Size {
    rows: usize,
    lens: SetLens,
    attn: AttnBatchLens,
    need: usize,
    host: u64,
}

/// Where a call's room comes from ([`Bulk::ready`]).
#[expect(
    clippy::large_enum_variant,
    reason = "one a body, moved once when the lane is made"
)]
enum Room {
    /// The slots' loan until the lane is made: by the load, or by the first call
    /// where the plan pages experts out for the pass's host memory.
    Waiting(Loan),
    Made(Span),
    /// The making failed; the load drops the pass.
    Gone,
}

impl Room {
    /// Whether slot `s` of layer `l`'s stacks holds its expert in the open call.
    fn keeps(&self, l: usize, s: u32) -> bool {
        match self {
            Room::Made(span) => span.keeps(l, s),
            Room::Waiting(_) | Room::Gone => true,
        }
    }

    fn span(&mut self) -> Result<&mut Span, GpuError> {
        match self {
            Room::Made(s) => Ok(s),
            Room::Waiting(_) | Room::Gone => Err(GpuError::State {
                what: BULK,
                missing: "the pass's lane (Bulk::ready)",
            }),
        }
    }

    /// The slots' loan; `None` where the load keeps the span.
    fn loan(&self) -> Option<&Loan> {
        match self {
            Room::Waiting(loan) => Some(loan),
            Room::Made(Span::Lent(h)) => Some(&h.loan),
            Room::Made(Span::Own { .. }) | Room::Gone => None,
        }
    }
}

/// The bulk pass and what it keeps, made once at load.
pub(in crate::body) struct Bulk {
    /// The call's views, before the span they lie in.
    open: Option<Open>,
    source: Arc<FileExperts>,
    unpack: Option<R8Kernels>,
    /// Before `rows`, whose down rows its windows are over.
    host: HostSide,
    rows: FfnBulk,
    /// The buffers a block's attention projections run batch-wide in.
    front: WideProj,
    /// The layers' split, taken in turn, their pinned rows made for the largest
    /// size made ready ([`Bulk::ready`]).
    shares: [BulkShare; 2],
    /// The host halves made, at load and by the calls ([`Body::bulk_host`]).
    host_made: BulkHostMade,
    /// After the views of its span.
    room: Room,
    /// The sizes a call picks from, ascending; one or more.
    sizes: Vec<Size>,
    /// Words of a ring segment.
    segment: usize,
    /// The pass's images on the host, while no call is open.
    images: Vec<u32>,
    /// The layers that run through `front` ([`Body::set_bulk_wide`]).
    wide: Range<usize>,
    /// The tensors whose format `front` does not read, one a sub-layer that
    /// runs a chunk at a time for it.
    by_chunk: Vec<String>,
    first: usize,
    n_embd: usize,
    ff: usize,
    n_expert: usize,
    /// Per layer the picks of the call's last [`ROWS`] rows, over its
    /// passes.
    tails: Vec<Vec<u32>>,
    /// How the pass under way picks its layers as it leaves them: the call's
    /// last pass alone ([`Body::bulk_ends`]).
    picks: Option<Policy>,
    /// The pick that pass has begun, its residency call open until the prompt
    /// call's end ([`Body::bulk_close`]).
    picking: Option<Reseating>,
    /// Layers the last pass ran in bulk.
    layers: usize,
    /// What the calls since the last reading lent, and how long the slots took
    /// to fill again.
    loans: LoanStats,
    /// Slots are lent, or their way back failed: from a call's open until
    /// every one holds its expert again ([`Bulk::experts_held`]).
    owed: bool,
    /// A copy of the next give-back counts as failed
    /// ([`Body::fail_next_give_back`]).
    fail_copies: bool,
    /// The card's clock over the layers' experts, while the batch's is on
    /// ([`Body::set_prefill_card_timing`]).
    clock: Option<ExpertClock>,
    /// The host's cut union calls ([`model::moe::UnionScratch::cut_calls`]) at the last reading.
    cuts: u64,
    /// The engram tables where every engram step of the card's layers takes its rows from the
    /// host, the room a pass reads them into, made with the shares' ([`Bulk::ready`]), and
    /// whether the passes do ([`Body::set_rows_ahead`]).
    site_rows: Option<SiteRows>,
    row_stage: Option<RowStage>,
    reads_ahead: bool,
    /// Over the passes since the last reading: the steps' waits for rows, in microseconds, and
    /// the reads they took.
    row_wait_us: u64,
    row_reads: u64,
}

/// Three events a layer around its routed experts on the card: before the
/// resident ones' GEMM, behind it, and behind the last copied ones'.
struct ExpertClock {
    marks: Vec<[CudaEvent; 3]>,
    /// The slots the resident experts of a layer read, of the layers the pass
    /// under way has recorded.
    slots: Vec<Option<u64>>,
    /// Over the passes since the last reading ([`Body::take_bulk_stats`]).
    read: ExpertTimes,
}

impl ExpertClock {
    fn new(gpu: &Gpu, layers: usize) -> Result<ExpertClock, GpuError> {
        let ctx = gpu.context();
        let event = || ctx.new_event_with_flags(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT));
        let marks = (0..layers)
            .map(|_| Ok([event()?, event()?, event()?]))
            .collect::<Result<_, GpuError>>()?;
        Ok(ExpertClock {
            marks,
            slots: vec![None; layers],
            read: ExpertTimes::default(),
        })
    }

    /// Read the layers the pass that ended recorded, its launches waited for.
    fn end_pass(&mut self) -> Result<(), GpuError> {
        for ([from, held, sent], slots) in self.marks.iter().zip(&mut self.slots) {
            let Some(slots) = slots.take() else {
                continue;
            };
            self.read.layers += 1;
            self.read.held_slots += slots;
            self.read.held_ms += f64::from(from.elapsed_ms(held)?);
            self.read.sent_ms += f64::from(held.elapsed_ms(sent)?);
        }
        Ok(())
    }
}

/// The card's time over the routed experts of the layers a pass ran.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertTimes {
    pub layers: u64,
    /// The slots the resident experts read, a row's pick each.
    pub held_slots: u64,
    pub held_ms: f64,
    /// From the resident experts' end to the last copied one's, the card's
    /// waits for the link among them.
    pub sent_ms: f64,
}

impl std::fmt::Display for ExpertTimes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the resident experts of {} layers read {} slots in {:.1} ms ({:.2} us a slot), the copied ones \
             behind them took {:.1} ms with the waits for the link",
            self.layers,
            self.held_slots,
            self.held_ms,
            self.held_ms * 1e3 / self.held_slots.max(1) as f64,
            self.sent_ms
        )
    }
}

impl Bulk {
    /// The pass over `body`'s file at the sizes of the lever's positions, its
    /// device tables made: the room of a call is lent by the experts' slots
    /// where the residency machine holds them (`w`'s stacks), else, under a
    /// lever that names the pass, bytes of the load's own. A named pass has its
    /// room held to what can be lent now.
    fn new(
        gpu: &Gpu,
        w: &Weights,
        body: &Body,
        source: Arc<FileExperts>,
    ) -> Result<Bulk, GpuError> {
        let hp = &body.hp;
        let (n, ff, n_expert) = (hp.n_embd, hp.experts.ff, hp.experts.n_expert);
        let layers = body.layers.clone();
        let (most, named) = (body.levers.bulk.rows(), body.levers.bulk.named() > 0);
        let lends = body.levers.residency != Residency::Off;
        if body.tier.is_some() {
            return Err(GpuError::Shape {
                what: BULK,
                detail: "an expert tier card holds some of the experts, and a pass runs them on \
                         the stage card and the host"
                    .to_string(),
            });
        }
        for l in layers.clone() {
            let LayerSource { names, types, .. } = source.layer(l)?;
            if let Some(p) = accepts::ds41_bulk_refuses(*types) {
                return Err(GpuError::Shape {
                    what: BULK,
                    detail: format!(
                        "{} is {}, which the grouped GEMM does not read: a pass takes experts in \
                         the K-quants and I-quants it does",
                        names[p], types[p]
                    ),
                });
            }
        }
        let stream = gpu.stream();
        let attn = &body
            .batch
            .as_deref()
            .ok_or(GpuError::State {
                what: BULK,
                missing: "the prompt batch's buffers, which the pass's group takes the place of",
            })?
            .attn;
        let widest = layers
            .clone()
            .map(|l| Segment::bytes_of(source.part_bytes(l), SEGMENT_EXPERTS))
            .max()
            .unwrap_or(0);
        let expert = self::widest(&source, layers.clone());
        let shape = body.batch_shape(body.levers.group, body.tap_width());
        let planned = |rows: usize| {
            bulk_room(&shape, expert as u64, rows).map_err(|e| GpuError::plan(BULK, e))
        };
        let kept = planned(most)?.kept.bytes();
        let sizes = sizes(most, least(body.levers.bulk, body.levers.bulk_from_ids()))
            .into_iter()
            .map(|rows| {
                let lens = SetLens::of(body, rows)?;
                Ok(Size {
                    rows,
                    attn: attn.batch_lens(hp, T_MAX, (lens.sets, true)),
                    lens,
                    need: usize::try_from(planned(rows)?.span).map_err(|_| {
                        GpuError::plan(BULK, "a span past this machine's addresses")
                    })?,
                    host: bulk_host_bytes(hp, expert as u64, rows),
                })
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        let top = sizes.last().ok_or(GpuError::State {
            what: BULK,
            missing: "a size of a pass",
        })?;
        let (sets, need, params) = (top.lens.sets, top.need, top.lens.params);
        let mut counts: Vec<usize> = (1..=SEGMENT_EXPERTS).collect();
        for l in layers.clone() {
            counts.push(body.ffn.bulk_resident(l)?);
        }
        let unpack = source
            .r8()
            .then(|| R8Kernels::load(gpu.context()))
            .transpose()?;
        let room = if lends {
            let mut lenders = Vec::new();
            for l in layers.clone() {
                if body.ffn.bulk_resident(l)? > 0 {
                    lenders.push(LoanLayer {
                        layer: l,
                        stacks: source.layer(l)?.names.to_vec(),
                    });
                }
            }
            Room::Waiting(Loan::up_to(
                stream,
                w,
                &lenders,
                |l| source.part_bytes(l),
                need,
            )?)
        } else {
            Room::Made(Span::Own {
                lane: lane_over(gpu, &source, layers.end)?,
                room: DeviceBuffer::zeroed(stream, need.div_ceil(4))?,
            })
        };
        let shape = ShareShape {
            hidden: n,
            used: N_USED,
            experts: n_expert,
            part: SEGMENT_EXPERTS,
        };
        let mut by_chunk = body.attn.chunked_projections(w)?;
        for l in layers.clone() {
            if let Some(name) = body.glue.wkv(l)
                && !body.glue.wide_engram(w, l)?
            {
                by_chunk.push(name.to_string());
            }
        }
        let mut from_host = true;
        for (i, l) in layers.clone().enumerate() {
            from_host &= !body.steps[i].engram || body.glue.wide_rows_ahead(w, l)?;
        }
        let bulk = Bulk {
            open: None,
            unpack,
            host: HostSide::new(gpu)?,
            rows: FfnBulk::new(gpu, sets * T_MAX, [n, ff], counts)?,
            front: WideProj::new(gpu, &BulkFront::of(hp))?,
            shares: BulkShare::pair(gpu, shape, PRICES)?,
            host_made: BulkHostMade::default(),
            room,
            segment: widest.next_multiple_of(256) / 4,
            images: vec![0; params],
            wide: 0..usize::MAX,
            by_chunk,
            first: layers.start,
            n_embd: n,
            ff,
            n_expert,
            tails: vec![Vec::new(); layers.len()],
            picks: None,
            picking: None,
            layers: 0,
            loans: LoanStats::default(),
            owed: false,
            fail_copies: false,
            clock: None,
            cuts: 0,
            site_rows: (from_host && body.rows.site_rows().sites() > 0)
                .then(|| body.rows.site_rows()),
            row_stage: None,
            reads_ahead: true,
            row_wait_us: 0,
            row_reads: 0,
            source,
            sizes,
        };
        let (made, planned) = (bulk.device_bytes() as u64, kept);
        if made > planned {
            return Err(GpuError::Shape {
                what: BULK,
                detail: format!(
                    "the pass made {made} device bytes, past the {planned} its plan counts"
                ),
            });
        }
        let holds = bulk.holds(&body.hybrid)?;
        let asks = if named { most } else { bulk.sizes[0].rows };
        let least = if named { need } else { bulk.sizes[0].need };
        if holds < least {
            return Err(GpuError::Shape {
                what: BULK,
                detail: format!(
                    "a pass of {asks} positions borrows {least} bytes of the card's experts, more \
                     than the {holds} that at most half of their slots hold: a smaller pass"
                ),
            });
        }
        Ok(bulk)
    }

    /// Bytes a call could be lent now, nothing mapped for it; no bound where the
    /// load keeps the span.
    fn holds(&self, hybrid: &Hybrid<HostRun>) -> Result<usize, GpuError> {
        let Some(loan) = self.room.loan() else {
            return Ok(usize::MAX);
        };
        let machine = hybrid.swap().ok_or(NO_MACHINE)?;
        Ok(loan.holds(|l| machine.standing_slots(l)))
    }

    /// The largest size whose room could be lent now.
    fn now(&self, hybrid: &Hybrid<HostRun>) -> Result<Option<&Size>, GpuError> {
        let holds = self.holds(hybrid)?;
        Ok(self.sizes.iter().rev().find(|s| s.need <= holds))
    }

    /// The size a call of `n` ids would run passes of now, and whether the
    /// slots lend less than it asks for; `None` where they lend no pass its
    /// room. Nothing is mapped.
    fn size_now(
        &self,
        hybrid: &Hybrid<HostRun>,
        n: usize,
    ) -> Result<Option<(usize, bool)>, GpuError> {
        let sizes: Vec<_> = self.sizes.iter().map(|s| (s.rows, s.need)).collect();
        Ok(size_of_call(&sizes, n, self.holds(hybrid)?))
    }

    /// [`Bulk::size_now`], the size's room mapped over the slots the experts
    /// hold now.
    fn fit(
        &mut self,
        gpu: &Gpu,
        hybrid: &Hybrid<HostRun>,
        n: usize,
    ) -> Result<Option<(usize, bool)>, GpuError> {
        let size = self.size_now(hybrid, n)?;
        let Some((at, _)) = size else {
            return Ok(None);
        };
        let (stream, need) = (gpu.stream(), self.sizes[at].need);
        match &mut self.room {
            Room::Made(Span::Lent(h)) => {
                h.fit(hybrid.swap().ok_or(NO_MACHINE)?, stream, need)?;
            }
            Room::Waiting(loan) => {
                let machine = hybrid.swap().ok_or(NO_MACHINE)?;
                loan.fit(stream, |l| machine.standing_slots(l), need)?;
            }
            Room::Made(Span::Own { .. }) | Room::Gone => {}
        }
        Ok(size)
    }

    /// The part of the host's half of a pass of size `at` beside the union's
    /// ([`Body::bulk_host`]): the lane where no call made it, the shares' rows,
    /// and the engram rows' room. The lane knows the streams of the host's half,
    /// which copy between the pass's room and the host ([`BulkLane::beside`]).
    fn ready(&mut self, gpu: &Gpu, at: usize) -> Result<(), GpuError> {
        let t0 = Instant::now();
        self.room = match std::mem::replace(&mut self.room, Room::Gone) {
            Room::Waiting(loan) => {
                let lane = lane_over(gpu, &self.source, self.first + self.tails.len())?;
                Room::Made(Span::Lent(BulkHost::new(gpu.context(), lane, loan)?))
            }
            r => r,
        };
        let lane = self.room.span()?.lane();
        lane.beside(&self.host.up)?;
        let (rows, chunks) = bulk_chunks(self.sizes[at].rows);
        BulkShare::fit(&mut self.shares, (gpu, lane), rows, chunks)?;
        let tokens = self.sizes[at].lens.sets * T_MAX;
        if let Some(rows) = &self.site_rows
            && self.row_stage.as_ref().is_none_or(|s| s.tokens() < tokens)
        {
            self.row_stage = None;
            self.row_stage = Some(RowStage::new(gpu, rows, tokens)?);
        }
        self.host_made.pin(self.sizes[at].host);
        self.loans.ready_us += micros(t0);
        Ok(())
    }

    /// The room of the engram rows, where a pass has made one.
    pub(super) fn row_stage(&mut self) -> Option<&mut RowStage> {
        self.row_stage.as_mut()
    }

    /// Host bytes the pass holds beside the union's slabs: the pinned ones and
    /// the engram rows' ids.
    fn pinned_bytes(&self) -> usize {
        let lane = match &self.room {
            Room::Made(Span::Lent(h)) => h.lane.staging_bytes(),
            Room::Made(Span::Own { lane, .. }) => lane.staging_bytes(),
            Room::Waiting(_) | Room::Gone => 0,
        };
        let rows = self.row_stage.as_ref().map_or(0, RowStage::bytes);
        lane + BulkShare::host_bytes(&self.shares) + rows
    }

    /// Device bytes the load keeps beside the span: the runs' tables, the wide
    /// projections and the shares' maps.
    pub(in crate::body) fn device_bytes(&self) -> usize {
        self.rows.device_bytes()
            + self.front.device_bytes()
            + self.shares.iter().map(BulkShare::bytes).sum::<usize>()
    }

    /// Refused once a call's lent slots did not all get their experts back:
    /// the card's map names experts whose bytes are the pass's room. Nothing
    /// retries it, and no reset puts it right, which moves the machine's books
    /// and not these bytes: a new load does, for a server a restart.
    pub(in crate::body) fn experts_held(&self) -> Result<(), GpuError> {
        if self.owed {
            return Err(GpuError::State {
                what: BULK,
                missing: "the experts of the slots a prompt call lent: their way back failed, \
                          nothing retries it and a reset does not clear it; load the model again \
                          (a server: restart it)",
            });
        }
        Ok(())
    }

    /// Whether a call holds the pass's room.
    pub(super) fn is_open(&self) -> bool {
        self.open.is_some()
    }

    /// Cut the room of a pass of size `at` for a call and trade its batch sets
    /// for `batch`'s. An error leaves no room open.
    fn open(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        hybrid: &Hybrid<HostRun>,
        batch: &mut Batch,
        at: usize,
    ) -> Result<(), GpuError> {
        let need = self.sizes[at].need;
        let span = self.room.span()?;
        let mut room = span.open(gpu, hybrid, need)?;
        self.owed = matches!(span, Span::Lent(_));
        let held = match span {
            Span::Own { .. } => 0,
            Span::Lent(h) => h.loan.held().map(|(_, s)| s.len() as u64).sum(),
        };
        self.tails.iter_mut().for_each(Vec::clear);
        let slots: Vec<Vec<(u32, u32)>> = (self.first..self.first + self.tails.len())
            .map(|l| self.lent(hybrid, l))
            .collect();
        let named = slots.iter().map(|l| l.len() as u64).sum::<u64>();
        self.loans.calls += 1;
        self.loans.rows = self.sizes[at].rows as u64;
        self.loans.lent += held;
        self.loans.landing += held.saturating_sub(named);
        match self.cut(gpu, hybrid, (&mut room, at), (&slots, batch)) {
            Ok(mut open) => {
                open.own.images = std::mem::take(&mut self.images);
                open.own.images.resize(self.sizes[at].lens.params, 0);
                open.own.trade(batch);
                self.open = Some(open);
                Ok(())
            }
            Err(e) => {
                self.end_views(batch);
                self.fill(gpu, w)?;
                Err(e)
            }
        }
    }

    /// The call's views of `room` in a pass of size `at`, the layers having lent
    /// `slots`: the group's of the attention piece in `batch` too.
    fn cut(
        &mut self,
        gpu: &Gpu,
        hybrid: &Hybrid<HostRun>,
        (room, at): (&mut Rooms, usize),
        (slots, batch): (&[Vec<(u32, u32)>], &mut Batch),
    ) -> Result<Open, GpuError> {
        let stream = gpu.stream();
        let Size { lens, attn, .. } = &self.sizes[at];
        let sets = lens.sets;
        self.rows.open(stream, room, sets * T_MAX)?;
        self.front.open(room)?;
        batch.attn.open_rows(stream, room, CHUNKS_MAX * sets)?;
        batch
            .proj
            .open_group(room, (attn, batch.attn.streams()), sets)?;
        // SAFETY: [`Bulk::close`] drops the windows before the rows;
        // `HostSide::serve` orders every upload behind `free` or its part's
        // `read`, and the pass's thread waits for `landed` before a chunk's
        // puts ([`GroupCx::bulk_joins`]).
        self.host.parts = unsafe { self.rows.host_sums(gpu)? };
        let segments = (0..SEGMENTS)
            .map(|_| Segment::new(gpu.context(), room.take::<u32>(self.segment)?))
            .collect::<Result<Vec<_>, GpuError>>()?;
        let ring = Ring::new(self.room.span()?.lane(), stream, segments)?;
        let own = self.sizes[at].lens.cut(room)?;
        let lent = (self.first..)
            .zip(slots)
            .map(|(l, s)| self.maps(stream, hybrid, (l, s), room))
            .collect::<Result<_, _>>()?;
        Ok(Open { ring, own, lent })
    }

    /// Every view of the call's room outside [`Open`] let go, `batch`'s own
    /// attention rows and tables back.
    fn end_views(&mut self, batch: &mut Batch) {
        self.host.parts.clear();
        self.rows.close();
        self.front.close();
        batch.attn.close_rows();
        batch.proj.close_group();
    }

    /// The slots layer `l` lent with the experts the map says they hold,
    /// ascending: none where the open call left them alone. What its rows
    /// read, not what the give-back fills ([`Bulk::fill`]).
    fn lent(&self, hybrid: &Hybrid<HostRun>, l: usize) -> Vec<(u32, u32)> {
        let mut slots: Vec<(u32, u32)> = (0..self.n_expert as u32)
            .filter_map(|id| match hybrid.slots().slot(l, id) {
                Some(Slot::Card(s)) if !self.room.keeps(l, s) => Some((s, id)),
                _ => None,
            })
            .collect();
        slots.sort_unstable();
        slots
    }

    /// The maps of layer `l`, which lent `slots`: none where it lent nothing.
    fn maps(
        &self,
        stream: &CudaStream,
        hybrid: &Hybrid<HostRun>,
        (l, slots): (usize, &[(u32, u32)]),
        room: &mut Rooms,
    ) -> Result<LentLayer, GpuError> {
        if slots.is_empty() {
            return Ok(LentLayer::default());
        }
        let mut map = |words: &[u32]| -> Result<DeviceBuffer<u32>, GpuError> {
            let mut to = room.take::<u32>(words.len())?;
            to.copy_from_host(stream, words)?;
            Ok(to)
        };
        let kept: Vec<u32> = (0..self.n_expert as u32)
            .map(|id| match hybrid.slots().slot(l, id) {
                Some(Slot::Card(s)) if self.room.keeps(l, s) => s,
                _ => HOST,
            })
            .collect();
        let kept = Some(map(&kept)?);
        let mut copies = Vec::new();
        for run in slots.chunks(SEGMENT_EXPERTS) {
            let ids = copy_of(&run.iter().map(|&(_, id)| id).collect::<Vec<_>>());
            let mut words = vec![HOST; self.n_expert];
            for (place, &id) in (0u32..).zip(&ids) {
                words[id as usize] = place;
            }
            copies.push((ids, map(&words)?));
        }
        Ok(LentLayer { kept, copies })
    }

    /// Ask the drive for the pages the host does not hold of what the pass copies
    /// two layers from here, `l` being the next it runs: the lane comes to them a
    /// layer's time from now. In front of the first layer, of the first two.
    fn read_ahead(&mut self, hybrid: &Hybrid<HostRun>, l: usize) -> Result<(), GpuError> {
        let from = if l == self.first { l } else { l + 1 };
        let to = (l + 2).min(self.first + self.tails.len());
        let layers = (from..to)
            .map(|l| {
                let copied = |id: &u32| match hybrid.slots().slot(l, *id) {
                    Some(Slot::Card(s)) => !self.room.keeps(l, s),
                    _ => true,
                };
                (l, (0..self.n_expert as u32).filter(copied).collect())
            })
            .collect::<Vec<_>>();
        if !layers.is_empty() {
            self.room.span()?.lane().read_ahead(layers);
        }
        Ok(())
    }

    /// Queue layer `l`'s lent experts, whom the pass needs whatever its rows
    /// route to, as far as the ring has segments: the lane carries them while
    /// the layer before still runs, a pass's first layer's while its routes
    /// do. Only for a layer the pass has rows for: no other takes them off the
    /// ring.
    fn ahead(&mut self, hybrid: &Hybrid<HostRun>, l: usize) -> Result<(), GpuError> {
        self.read_ahead(hybrid, l)?;
        let Some(open) = self.open.as_mut() else {
            return Ok(());
        };
        let Some(lent) = open.lent.get(l - self.first) else {
            return Ok(());
        };
        let lane = self.room.span()?.lane();
        for (ids, _) in lent.copies.iter().take(SEGMENTS) {
            open.ring.push(lane, l, ids)?;
        }
        Ok(())
    }

    /// Layer `l`'s part of the pick behind the call, in its last pass, every
    /// launch that reads the layer's slots enqueued: the experts of the slots the
    /// call did not borrow chosen by the layer's last rows, their copies under the
    /// layers that follow. Nothing in another pass, or where the call picks none
    /// or the layer has no expert on the card (`resident`).
    fn pick_under(
        &mut self,
        gpu: &Gpu,
        hybrid: &mut Hybrid<HostRun>,
        (l, resident): (usize, usize),
    ) -> Result<(), GpuError> {
        let Some(policy) = self.picks.filter(|_| resident > 0) else {
            return Ok(());
        };
        let t0 = Instant::now();
        if self.picking.is_none() {
            // This body's calls keep the heat of the text before them, which the
            // pick then weighs.
            hybrid.keep_prior();
            self.picking = hybrid.reseat_open(gpu.stream(), self.n_expert, policy)?;
            if self.picking.is_some() {
                hybrid.call_backlog(PICK_AHEAD)?;
            }
        }
        let Some(open) = self.picking.as_mut() else {
            return Ok(());
        };
        let (room, tail) = (&self.room, &self.tails[l - self.first]);
        hybrid.reseat_layer(
            gpu.stream(),
            open,
            l,
            |s| !room.keeps(l, s),
            |counts| tail_counts(tail, counts),
        )?;
        self.loans.under_us += micros(t0);
        Ok(())
    }

    /// The call's room given back, `w`'s lent slots filled again with their
    /// experts. Nothing without an open call.
    fn close(&mut self, gpu: &Gpu, w: &Weights, batch: &mut Batch) -> Result<(), GpuError> {
        let Some(Open {
            ring,
            mut own,
            lent,
        }) = self.open.take()
        else {
            return Ok(());
        };
        own.trade(batch);
        self.images = own.images;
        self.end_views(batch);
        drop((ring, own.params, own.sets, own.spares, lent));
        self.fill(gpu, w)
    }

    /// The span given back behind the engine stream's work, every slot the
    /// copies went into holding its expert again as `w`'s stacks are laid out:
    /// one a residency flip is still landing in too, whose expert the map gives
    /// to the host until a later boundary takes the slot as it stands.
    ///
    /// A copy of the pass that failed is returned with the slots whole again,
    /// and owed by no later call; a failed way back is kept, and its error says
    /// what it leaves (module doc).
    fn fill(&mut self, gpu: &Gpu, w: &Weights) -> Result<(), GpuError> {
        let t0 = Instant::now();
        let passed = match self.room.span()? {
            Span::Own { lane, .. } => lane.take_failure()?,
            Span::Lent(_) => {
                let passed = self.way_back(gpu, w).map_err(|e| GpuError::Shape {
                    what: BULK,
                    detail: format!(
                        "the experts of the slots the prompt call lent did not all come back \
                         ({e}): every step and call is refused until the model is loaded again \
                         (a server: restart it)"
                    ),
                })?;
                self.loans.fill_us += micros(t0);
                self.owed = false;
                passed
            }
        };
        passed.map_or(Ok(()), Err)
    }

    /// The lent slots filled again ([`Bulk::fill`]): the staging failure among
    /// the pass's own copies, taken off the lane before the way back's, or the
    /// error that leaves some slot without its expert.
    fn way_back(&mut self, gpu: &Gpu, w: &Weights) -> Result<Option<GpuError>, GpuError> {
        let stream = gpu.stream();
        let Span::Lent(h) = self.room.span()? else {
            return Ok(None);
        };
        let passed = h.lane.take_failure()?;
        let filled: Vec<(usize, Vec<(u32, u32)>)> = h
            .loan
            .held()
            .filter(|(_, s)| !s.is_empty())
            .map(|(l, s)| (l, s.to_vec()))
            .collect();
        if std::mem::take(&mut self.fail_copies) {
            h.lane.fail_next_copy();
        }
        // The pass read these pages, as many experts ago as the call streamed.
        let ids = |s: &[(u32, u32)]| s.iter().map(|&(_, id)| id).collect();
        h.lane
            .read_ahead(filled.iter().map(|(l, s)| (*l, ids(s))).collect());
        h.give_back(stream)?;
        h.settle()?;
        // The copies are the host's bytes: the gates and ups back into the
        // layout the card's stacks hold.
        if let Some(unpack) = &self.unpack {
            for (l, slots) in filled {
                let s = CardStacks::of(w, l)?.ok_or(GpuError::State {
                    what: BULK,
                    missing: "the stacks of a layer that lent slots",
                })?;
                let src = self.source.layer(l)?;
                for run in slots.chunk_by(|a, b| a.0 + 1 == b.0) {
                    for (stack, &per) in [s.gate, s.up].into_iter().zip(&src.parts) {
                        let at = stack.buf().cu_deviceptr() + u64::from(run[0].0) * per as u64;
                        unpack.enqueue_whole(stream, at, per * run.len() / 4, self.n_embd / 256)?;
                    }
                }
            }
        }
        Ok(passed)
    }

    /// Layer `l`'s experts over the pass's first `rows` tokens: its resident
    /// stack, then the layer's split with each copy as it lands, then the next
    /// layer's lent experts on their way where the pass has rows for it
    /// (`next`). Whether the host has slots to sum, chunk by chunk.
    fn experts(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        (ffn, b): (&mut FfnPiece, &FfnBatch),
        hybrid: &Hybrid<HostRun>,
        l: usize,
        (rows, next): (usize, bool),
    ) -> Result<bool, GpuError> {
        let stream = gpu.stream();
        ffn.enqueue_bulk_begin(gpu, &mut self.rows, rows)?;
        let resident = ffn.bulk_resident(l)?;
        let at = l - self.first;
        let Bulk {
            open,
            source,
            room,
            shares,
            unpack,
            rows: k,
            n_embd,
            ff,
            tails,
            clock,
            ..
        } = &mut *self;
        let span = room.span()?;
        let Open { ring, lent, .. } = open.as_mut().ok_or(GpuError::State {
            what: BULK,
            missing: "the pass's room (Bulk::open)",
        })?;
        let lent = &lent[at];
        let mark = |k: usize| match clock.as_ref() {
            Some(c) => c.marks[at][k].record(stream).map_err(GpuError::from),
            None => Ok(()),
        };
        mark(0)?;
        if resident > 0 {
            let s = CardStacks::of(w, l)?.ok_or(GpuError::State {
                what: BULK,
                missing: "the resident stacks of a layer whose map holds card experts",
            })?;
            let stack = BulkStack {
                gate: s.gate,
                up: s.up,
                down: s.down,
                types: [s.gate_up_ty(), s.gate_up_ty(), s.down_ty()],
                experts: resident,
                map: lent.kept.as_ref(),
            };
            ffn.enqueue_bulk_experts(gpu, b, k, l, &stack, rows)?;
        }
        mark(1)?;
        let lane = span.lane();
        let src = source.layer(l)?;
        let copied = Copied {
            src,
            unpack: unpack.as_ref(),
            rows_of: [*ff, *ff, *n_embd],
        };
        for (i, (ids, places)) in lent.copies.iter().enumerate() {
            let seg = ring.front()?;
            lane.wait(seg, stream)?;
            copied.run(
                gpu,
                (&mut *ffn, b, &mut *k),
                l,
                (seg, places, ids.len()),
                rows,
            )?;
            ring.pop(lane, stream)?;
            // What [`Bulk::ahead`] had no segment for.
            if let Some((ids, _)) = lent.copies.get(i + SEGMENTS) {
                ring.push(lane, l, ids)?;
            }
        }
        let share = &mut shares[l % 2];
        let hosted = share.split(stream, (hybrid, l), (lane, ring), |seg, places, held| {
            copied.run(gpu, (&mut *ffn, b, &mut *k), l, (seg, places, held), rows)
        })?;
        mark(2)?;
        if let Some(c) = clock {
            let held = |id: &(u32, u32)| match hybrid.slots().slot(l, id.0) {
                Some(Slot::Card(s)) => span.keeps(l, s),
                _ => false,
            };
            let slots = (0..).zip(share.counts().iter().copied()).filter(held);
            c.slots[at] = Some(slots.map(|(_, n)| u64::from(n)).sum());
        }
        share.keep_last(ROWS, &mut tails[at]);
        if next {
            self.ahead(hybrid, l + 1)?;
        }
        Ok(hosted)
    }
}

/// How a layer's copies are read: its stacks as the host holds them, the r8
/// unpack where the host holds that layout, and an expert's rows a part.
struct Copied<'a> {
    src: &'a LayerSource,
    unpack: Option<&'a R8Kernels>,
    rows_of: [usize; 3],
}

impl Copied<'_> {
    /// Layer `l`'s `held` experts in `seg`, which has landed: their gates and
    /// ups unpacked in place where the host holds the r8 layout, then the
    /// experts over the pass's first `rows` tokens.
    fn run(
        &self,
        gpu: &Gpu,
        (ffn, b, k): (&mut FfnPiece, &FfnBatch, &mut FfnBulk),
        l: usize,
        (seg, places, held): (&Segment, &DeviceBuffer<u32>, usize),
        rows: usize,
    ) -> Result<(), GpuError> {
        let (stream, src) = (gpu.stream(), self.src);
        let views = [seg.stack(l, 0)?, seg.stack(l, 1)?, seg.stack(l, 2)?];
        if let Some(unpack) = self.unpack {
            for (view, &per) in views.iter().zip(&src.parts).take(2) {
                let words = per * held / 4;
                unpack.enqueue_whole(stream, view.cu_deviceptr(), words, self.rows_of[2] / 256)?;
            }
        }
        let tensor = |p: usize| {
            DeviceTensor::stack_of(&views[p], held * self.rows_of[p], held * src.parts[p])
        };
        let (gate, up, down) = (tensor(0)?, tensor(1)?, tensor(2)?);
        let stack = BulkStack {
            gate: &gate,
            up: &up,
            down: &down,
            types: src.types,
            experts: held,
            map: Some(places),
        };
        ffn.enqueue_bulk_experts(gpu, b, k, l, &stack, rows)
    }
}

/// The host's half of a pass's layers: the unions, chunk by chunk, and their
/// sums' way to the card, on a stream of their own.
struct HostSide {
    up: Arc<CudaStream>,
    /// Recorded on the engine stream behind a layer's stacks, whose down rows
    /// the sums take the place of.
    free: CudaEvent,
    /// A part of the sums each: recorded on `up` behind a chunk's sums, and on
    /// the engine stream behind the chunk's last put.
    landed: Vec<CudaEvent>,
    read: Vec<CudaEvent>,
    /// The open call's; empty between calls.
    parts: Vec<WindowMut<'static, f32>>,
}

/// What the pass's thread holds of a layer's host side while it runs: a word
/// a chunk whose sums are on their way, in order, and a word back a chunk
/// whose puts are enqueued.
struct Sums<'a> {
    coming: Receiver<Result<(), GpuError>>,
    taken: Sender<()>,
    landed: &'a [CudaEvent],
    read: &'a [CudaEvent],
}

impl HostSide {
    fn new(gpu: &Gpu) -> Result<HostSide, GpuError> {
        let ctx = gpu.context();
        let events = || {
            (0..HOST_SUMS)
                .map(|_| Ok(ctx.new_event_with_flags(None)?))
                .collect::<Result<Vec<_>, GpuError>>()
        };
        Ok(HostSide {
            up: ctx.new_stream()?,
            free: ctx.new_event_with_flags(None)?,
            landed: events()?,
            read: events()?,
            parts: Vec::new(),
        })
    }

    /// Layer `l`'s unions over its `chunks` chunks, each one's sums sent up
    /// and then named on `out`. Ends early, with nothing to say, when the
    /// pass's thread has let go of its ends.
    #[allow(
        clippy::too_many_arguments,
        reason = "the side's fields apart: the pass's thread reads the events meanwhile"
    )]
    fn serve(
        (up, free): (&CudaStream, &CudaEvent),
        (landed, read): (&[CudaEvent], &[CudaEvent]),
        parts: &mut [WindowMut<'static, f32>],
        share: &mut BulkShare,
        (hybrid, l): (&mut Hybrid<HostRun>, usize),
        chunks: usize,
        out: &Sender<Result<(), GpuError>>,
        taken: &Receiver<()>,
    ) -> Result<(), GpuError> {
        up.wait(free)?;
        for c in 0..chunks {
            let part = c % HOST_SUMS;
            if c >= HOST_SUMS {
                // The words come in chunk order: this one is the part's.
                if taken.recv().is_err() {
                    return Ok(());
                }
                up.wait(&read[part])?;
            }
            share.serve(up, (&mut *hybrid, l), c, &mut parts[part])?;
            landed[part].record(up)?;
            if out.send(Ok(())).is_err() {
                return Ok(());
            }
        }
        Ok(())
    }
}

/// The group's host tier on the unions' thread.
struct Lent<'h>(&'h mut Hybrid<HostRun>);

impl<'h> Lent<'h> {
    /// Whether another thread may hold `hybrid`: refused by name with an
    /// expert tier attached, whose cards' work is the stage thread's.
    fn check(hybrid: &Hybrid<HostRun>) -> Result<(), GpuError> {
        if hybrid.tiers().is_empty() {
            return Ok(());
        }
        Err(GpuError::State {
            what: BULK,
            missing: "a host tier with no expert tier attached",
        })
    }

    fn tier(&mut self) -> &mut Hybrid<HostRun> {
        self.0
    }
}

// SAFETY: the borrow is exclusive, so one thread at a time reaches the tier,
// and the scope's spawn and join order the two threads' accesses. What keeps
// `HostTier` on one thread by type is the tier cards' boxed work, of which
// there is none (`Lent::check`), and the fault sinks' pointer, a device
// address no host code reads through.
unsafe impl Send for Lent<'_> {}

/// The pass's thread off the cpu its pool counts as the dispatcher's, on that
/// core's other cpu: the thread of the unions dispatches from there meanwhile.
/// A caller the pool never pinned stays where it is.
struct Aside {
    home: Option<u32>,
}

impl Aside {
    fn step() -> Result<Aside, GpuError> {
        let Some(home) = threads::built()
            .filter(|p| p.caller_pinned())
            .and_then(|p| u32::try_from(p.caller_cpu()).ok())
        else {
            return Ok(Aside { home: None });
        };
        let other = threads::helper::sibling_of(home as usize).and_then(|c| u32::try_from(c).ok());
        if other.is_none_or(|c| threads::pin(c).is_err()) {
            threads::helper::float_caller()
                .map_err(|e| GpuError::plan("a bulk pass's thread", e))?;
        }
        Ok(Aside { home: Some(home) })
    }

    /// The unions' thread onto the dispatcher's cpu.
    fn dispatcher(home: Option<u32>) -> Result<(), GpuError> {
        home.map_or(Ok(()), |cpu| {
            threads::pin(cpu).map_err(|e| GpuError::plan("a bulk pass's union thread", e))
        })
    }

    /// The pass's thread back on its cpu.
    fn back(self) -> Result<(), GpuError> {
        self.home.map_or(Ok(()), |cpu| {
            threads::pin(cpu).map_err(|e| GpuError::plan("a bulk pass's thread, back", e))
        })
    }
}

impl Body {
    /// Make the bulk pass when none is held. A lever that names it runs it or is
    /// refused by name here; an unset one that cannot run it, on this load or
    /// with the slots the card has, leaves the load without one, the reason in
    /// its report ([`Body::bulk_line`]). Load-time only ([`prepare_prefill`]).
    pub(super) fn make_bulk_once(&mut self, gpu: &Gpu, w: &Weights) -> Result<(), GpuError> {
        let lever = self.levers.bulk;
        if lever.rows() == 0 || self.bulk.is_some() || self.bulk_off.is_some() {
            return Ok(());
        }
        if self.levers.bulk_rows() == 0 {
            let why = "the residency is off, so no expert's slot can be lent for a call; set \
                       BLOOMERY_RESIDENCY, or name the rows and the load keeps their room";
            self.bulk_off = Some((why.to_string(), true));
            return Ok(());
        }
        let (r8, n_expert) = (self.levers.host.r8, self.hp.experts.n_expert);
        let source = FileExperts::open(&self.file, r8, self.layers.clone(), n_expert).map(Arc::new);
        let told = self.levers.bulk_from;
        if let (Ok(source), None) = (&source, told) {
            self.levers.bulk_from = Some(from_of(self.off_card(source)?));
        }
        let (ctx, asks) = (
            self.positions(),
            least(lever, self.levers.bulk_from_ids()).min(lever.rows()),
        );
        if ctx < asks {
            let why = format!("the load's {ctx} positions hold no prompt of {asks} ids");
            self.bulk_off = Some((why, true));
            return Ok(());
        }
        let made = source.and_then(|source| Bulk::new(gpu, w, self, source));
        let made = made.and_then(|mut b| {
            let most = bulk_most(lever.rows(), ctx);
            let at = b.sizes.partition_point(|s| s.rows < most);
            self.bulk_counted(&b, at)?;
            if lever.named() > 0 {
                self.bulk_host(gpu, &mut b, (at, 0))?;
            } else if self.host_grow.is_none() {
                // Every host expert the plan holds stays beside it, so nothing
                // yields and no call waits for it.
                b.ready(gpu, at)?;
                b.loans.ready_us = 0;
            }
            Ok(b)
        });
        match made {
            Ok(b) => self.bulk = Some(Box::new(b)),
            Err(e) if lever.named() > 0 => {
                let free = gpu.alloc_room()?;
                return Err(GpuError::Shape {
                    what: BULK,
                    detail: format!(
                        "the bulk pass's room beside {free} free bytes on the card (a smaller \
                         pass, or a larger BLOOMERY_CARD_MARGIN): {e}"
                    ),
                });
            }
            Err(e) => {
                self.levers.bulk_from = told;
                self.bulk_off = Some((e.to_string(), true));
            }
        }
        Ok(())
    }

    /// Bytes of `source`'s routed experts that the card holds no slot for.
    fn off_card(&self, source: &FileExperts) -> Result<u64, GpuError> {
        let n = self.hp.experts.n_expert;
        self.layers.clone().try_fold(0, |sum, l| {
            let off = n.saturating_sub(self.ffn.bulk_resident(l)?) as u64;
            Ok(sum + off * source.part_bytes(l).iter().sum::<usize>() as u64)
        })
    }

    /// Whether the plan counts the host's half of `b`'s passes of size `at`;
    /// every size on a load without a plan.
    fn bulk_counted(&self, b: &Bulk, at: usize) -> Result<(), GpuError> {
        let (host, rows) = (b.sizes[at].host, b.sizes[at].rows);
        match self.plan_prompt {
            Some(counted) if counted < host => Err(GpuError::Shape {
                what: BULK,
                detail: format!(
                    "a pass of {rows} positions makes {host} bytes of host memory, and the plan \
                     counts {counted}: the host's room holds no more"
                ),
            }),
            _ => Ok(()),
        }
    }

    /// The host's half of `b`'s passes of size `at` made for a call that ends at
    /// position `through`, once the plan's host experts it displaces have
    /// yielded: the pinned memory, and the union's scratch as wide as a chunk.
    /// Nothing where a call of that size or a larger one ran before; held to the
    /// count of the largest size made, which a load may have pinned already.
    fn bulk_host(
        &mut self,
        gpu: &Gpu,
        b: &mut Bulk,
        (at, through): (usize, usize),
    ) -> Result<(), GpuError> {
        let counted = b.sizes[at].host;
        let asks = b.host_made.asks(counted);
        if asks == 0 {
            return Ok(());
        }
        self.bulk_counted(b, at)?;
        make_beside(self, (asks, through), || b.ready(gpu, at))?;
        b.host_made.ask(counted);
        let cols = bulk_chunks(b.sizes[at].rows).0;
        self.hybrid.host_mut().widen_union(cols, SHARE_SLOTS)?;
        let made = b.pinned_bytes() + self.hybrid.host_mut().union_bytes();
        let most = b.host_made.most();
        if made as u64 > most {
            return Err(GpuError::Shape {
                what: BULK,
                detail: format!(
                    "the pass made {made} bytes of host memory, past the {most} its plan counts"
                ),
            });
        }
        Ok(())
    }

    /// The host bytes the bulk pass holds — before its first call the pinned ones a
    /// load made, the union's scratch then the decode's — and those the plan counts
    /// for it; `None` without the pass.
    #[must_use]
    pub fn bulk_host_bytes(&mut self) -> Option<(u64, Option<u64>)> {
        let b = self.bulk.as_deref()?;
        let slabs = match b.host_made.asked() {
            true => self.hybrid.host_mut().union_bytes(),
            false => 0,
        };
        Some(((b.pinned_bytes() + slabs) as u64, self.plan_prompt))
    }

    /// The next call makes the pass's host half as a load's first does, against a
    /// plan that counts none of it: for a gate, which finds that call run in groups.
    pub fn count_no_bulk_host(&mut self) {
        self.plan_prompt = Some(0);
        if let Some(b) = self.bulk.as_deref_mut() {
            b.host_made.unask();
        }
    }

    /// The pass's room cut for a call of `n` ids that ends at position
    /// `through`, and whether one is open:
    /// none without the pass, for a call with `media`, for one its groups end
    /// first ([`least`]), where a feature tap came after the pass's room was
    /// sized, or where the experts' slots a grown K/V left hold no pass; each
    /// such call is counted ([`LoanStats`]). A call larger than every one before
    /// makes the host memory it needs ([`Body::bulk_host`]); where that, or the
    /// mapping of the room, fails, the load goes on without the pass and says so on
    /// stderr, once ([`Body::take_bulk_refusal`]).
    pub(super) fn bulk_open(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        (n, through): (usize, usize),
        media: bool,
    ) -> Result<bool, GpuError> {
        let width = self.tap_width();
        let Some(mut k) = self.bulk.take() else {
            return Ok(false);
        };
        let groups = &mut k.loans;
        let why = if media {
            Some(&mut groups.media)
        } else if !asked(&self.levers, n) {
            Some(&mut groups.short)
        } else if k.sizes[0].lens.tap != width {
            Some(&mut groups.tapped)
        } else {
            None
        };
        if let Some(calls) = why {
            *calls += 1;
            self.bulk = Some(k);
            return Ok(false);
        }
        let ready = k.fit(gpu, &self.hybrid, n).and_then(|size| {
            if let Some((at, _)) = size {
                self.bulk_host(gpu, &mut k, (at, through))?;
            }
            Ok(size)
        });
        let (at, less) = match ready {
            Ok(Some(size)) => size,
            Ok(None) => {
                k.loans.crowded += 1;
                self.bulk = Some(k);
                return Ok(false);
            }
            // No slot is lent yet, so nothing is owed: the call runs in the
            // default groups, as every later one.
            Err(e) => {
                eprintln!("bulk prompt pass: off from this call on ({e})");
                self.bulk_off = Some((e.to_string(), false));
                drop(k);
                if let Some(book) = self.host_grow.as_mut() {
                    book.beside_gone();
                }
                return Ok(false);
            }
        };
        k.loans.narrow += u64::from(less);
        let opened = match self.batch.as_deref_mut() {
            Some(batch) => k.open(gpu, w, &self.hybrid, batch, at),
            None => Err(GpuError::State {
                what: BULK,
                missing: "the prompt batch's buffers",
            }),
        };
        self.bulk = Some(k);
        opened.map(|()| true)
    }

    /// The batches a pass of a text call of `n` ids would hold now; `None`
    /// where the call would run in the default groups. [`Body::bulk_open`]'s
    /// rule, nothing opened and nothing counted.
    pub(super) fn bulk_group(&self, n: usize) -> Result<Option<usize>, GpuError> {
        let Some(k) = self.bulk.as_deref() else {
            return Ok(None);
        };
        if !asked(&self.levers, n) || k.sizes[0].lens.tap != self.tap_width() {
            return Ok(None);
        }
        let size = k.size_now(&self.hybrid, n)?;
        Ok(size.map(|(at, _)| k.sizes[at].lens.group))
    }

    /// The positions of the smallest pass; 0 on a load that holds none.
    pub(super) fn bulk_least(&self) -> usize {
        self.bulk.as_deref().map_or(0, |k| k.sizes[0].rows)
    }

    /// Behind [`Body::bulk_open`]: the passes go on from those the call's parts
    /// before ran, whose last rows the pick at the call's end counts too.
    /// Nothing for a call that starts here.
    pub(super) fn bulk_goes_on(&mut self) {
        if let (Some(k), Some(open)) = (self.bulk.as_deref_mut(), self.seq.open.as_mut())
            && open.tails.len() == k.tails.len()
        {
            k.tails = std::mem::take(&mut open.tails);
        }
    }

    /// The picks of the last rows of the call's passes so far, a list a layer,
    /// for the call's next part ([`Body::bulk_goes_on`]).
    pub(super) fn bulk_tails(&mut self) -> Vec<Vec<u32>> {
        self.bulk.as_deref_mut().map_or_else(Vec::new, |k| {
            let layers = k.tails.len();
            std::mem::replace(&mut k.tails, vec![Vec::new(); layers])
        })
    }

    /// Ahead of a pass: whether the call `ends` with it. That one picks its layers
    /// as it leaves them ([`Bulk::pick_under`]).
    pub(super) fn bulk_ends(&mut self, ends: bool) {
        if let Some(k) = self.bulk.as_deref_mut() {
            k.picks = self.levers.reseat.filter(|_| ends);
        }
    }

    /// The end of a call in bulk, or of a part of one: its room given back,
    /// then, where the call `picks`, what is left of the residency machine's pick
    /// by the slots its last rows routed to each expert, which a call in groups
    /// makes as it goes: the slots the call had borrowed, or every one where its
    /// last pass picked none. Whether a room was open: nothing after a call that
    /// opened none.
    ///
    /// A call that failed, or whose room did not come back, keeps no move: each
    /// layer goes back to the experts it had when the pick began.
    pub(super) fn bulk_close(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        picks: bool,
    ) -> Result<bool, GpuError> {
        let (Some(k), Some(batch)) = (self.bulk.as_deref_mut(), self.batch.as_deref_mut()) else {
            return Ok(false);
        };
        if !k.is_open() {
            return Ok(false);
        }
        let given = k.close(gpu, w, batch);
        k.picks = None;
        let (stream, t0) = (gpu.stream(), Instant::now());
        let under = k.picking.take();
        if given.is_err() || !picks {
            let ended = under.map(|open| self.hybrid.reseat_close(stream, open, false));
            given?;
            ended.transpose()?;
            return Ok(true);
        }
        let open = match (under, self.levers.reseat) {
            (Some(open), _) => Some(open),
            (None, Some(policy)) => {
                // This body's calls keep the heat of the text before them, which the
                // pick then weighs.
                self.hybrid.keep_prior();
                self.hybrid.reseat_open(stream, k.n_expert, policy)?
            }
            (None, None) => None,
        };
        let Some(mut open) = open else {
            return Ok(true);
        };
        k.loans.under += open.did().moved as u64;
        let picked = (k.first..).zip(&k.tails).try_for_each(|(l, tail)| {
            if self.ffn.bulk_resident(l)? == 0 {
                return Ok(());
            }
            let count = |counts: &mut [u32]| tail_counts(tail, counts);
            self.hybrid
                .reseat_layer(stream, &mut open, l, |_| false, count)
        });
        let ended = self.hybrid.reseat_close(stream, open, picked.is_ok());
        picked?;
        let did = ended?;
        k.loans.picked += did.moved as u64;
        k.loans.unread += did.unread as u64;
        k.loans.pick_us += micros(t0);
        Ok(true)
    }

    /// Time the card over a pass's routed experts, or no longer.
    pub(super) fn time_bulk_experts(&mut self, gpu: &Gpu, on: bool) -> Result<(), GpuError> {
        if let Some(b) = self.bulk.as_deref_mut() {
            b.clock = on
                .then(|| ExpertClock::new(gpu, b.tails.len()))
                .transpose()?;
        }
        Ok(())
    }

    /// What a group that came to `ran` ends in, its launches waited for and the
    /// fault word read: in a bulk pass, a copy that failed under it
    /// ([`BulkLane::end_pass`]).
    pub(super) fn bulk_ran<T>(
        &mut self,
        gpu: &Gpu,
        ran: Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        match self.bulk.as_deref_mut().filter(|k| k.is_open()) {
            Some(k) => {
                let ran = k.room.span()?.lane().end_pass(gpu, ran);
                if let Some(c) = &mut k.clock {
                    match &ran {
                        Ok(_) => c.end_pass()?,
                        Err(_) => c.slots.fill(None),
                    }
                }
                ran
            }
            None => ran,
        }
    }

    /// The bulk pass's copies of the first layer from `from` on that has some
    /// all fail, once the caller releases them: for a gate, which does behind
    /// the layer's last copy ([`BulkLane::hold_failures`]). `None` where the
    /// load holds no pass, or none has run one under an unset lever.
    pub fn hold_bulk_failures(&mut self, from: usize) -> Option<Arc<HeldFailure>> {
        Some(self.bulk_lane()?.hold_failures(from))
    }

    fn bulk_lane(&mut self) -> Option<&mut BulkLane> {
        Some(self.bulk.as_deref_mut()?.room.span().ok()?.lane())
    }

    /// The next expert the bulk pass's lane stages counts as failed, the next
    /// call's first copy: for a gate, which finds that call's error and the next
    /// call whole. Whether the load holds a pass, one run under an unset lever.
    pub fn fail_next_bulk_copy(&mut self) -> bool {
        let Some(lane) = self.bulk_lane() else {
            return false;
        };
        lane.fail_next_copy();
        true
    }

    /// The first copy of the next give-back counts as failed: for a gate, which
    /// then finds every step refused. Whether a pass is there whose slots are
    /// lent.
    pub fn fail_next_give_back(&mut self) -> bool {
        let lent = |b: &&mut Bulk| b.room.loan().is_some();
        let Some(b) = self.bulk.as_deref_mut().filter(lent) else {
            return false;
        };
        b.fail_copies = true;
        true
    }

    /// The layers whose attention and engram the next bulk passes run over a
    /// whole batch at once; the others' run chunk by chunk, as a plain call's.
    /// A load's do at every layer: this is for a gate, which holds one layer's
    /// to the other path's on the same input. Whether the load holds a pass.
    #[doc(hidden)]
    pub fn set_bulk_wide(&mut self, layers: Range<usize>) -> bool {
        let Some(b) = self.bulk.as_deref_mut() else {
            return false;
        };
        b.wide = layers;
        true
    }

    /// Whether the next bulk passes read their engram rows beside their layers; a load's do. For a
    /// gate, which holds the two paths to each other's bits. Whether the load can.
    #[doc(hidden)]
    pub fn set_rows_ahead(&mut self, on: bool) -> bool {
        let Some(b) = self.bulk.as_deref_mut() else {
            return false;
        };
        b.reads_ahead = on;
        b.site_rows.is_some()
    }

    /// Whether the group under way reads its engram rows beside its layers: a bulk pass with
    /// their room, every one of whose engram steps runs batch-wide.
    pub(super) fn rows_ahead(&self, w: &Weights) -> Result<bool, GpuError> {
        let Some(k) = self.bulk.as_deref() else {
            return Ok(false);
        };
        if !(k.is_open() && k.reads_ahead && k.row_stage.is_some()) {
            return Ok(false);
        }
        for (step, l) in self.steps.iter().zip(self.layers.clone()) {
            // The formats were read at load; a collector set since takes a chunk at a time.
            if step.engram && !(k.wide.contains(&l) && self.glue.wide_rows_ahead(w, l)?) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The bulk pass this load holds or why it holds none, for its load report;
    /// `None` before the prompt batch's buffers are made.
    pub fn bulk_line(&self) -> Result<Option<String>, GpuError> {
        const LINE: &str = "bulk prompt pass:";
        let lever = match self.levers.bulk {
            PrefillBulk::Unset => format!("{BULK} unset"),
            PrefillBulk::Off => format!("{BULK}=off"),
            PrefillBulk::Rows(n) => format!("{BULK}={n}"),
        };
        if let Some((why, _)) = &self.bulk_off {
            return Ok(Some(format!("{LINE} off ({lever}: {why})")));
        }
        let Some(b) = self.bulk.as_deref() else {
            return Ok(self
                .batch
                .is_some()
                .then(|| format!("{LINE} off ({lever})")));
        };
        let (top, host) = b.sizes.last().map_or((0, 0), |s| (s.rows, s.host));
        let (rows, need) = b.now(&self.hybrid)?.map_or((0, 0), |s| (s.rows, s.need));
        let room = match b.room.loan() {
            None => "kept by the load".to_string(),
            Some(_) => {
                format!("lent by the experts' slots for a call, {rows} rows and {need} B of it now")
            }
        };
        let front = match b.by_chunk.as_slice() {
            [] => "every projection batch-wide".to_string(),
            [first, ..] => format!(
                "{} attention and Engram steps in chunks of eight rows, which is slower, for the \
                 format of {first} and its like",
                b.by_chunk.len()
            ),
        };
        Ok(Some(format!(
            "{LINE} up to {top} rows a pass for a text prompt of {} ids or more ({lever}), its room \
             {room}; {host} B of host memory beside it at that size, {}; {front}",
            least(self.levers.bulk, self.levers.bulk_from_ids()).min(top),
            match (b.host_made.asked(), b.pinned_bytes()) {
                (false, 0) => "made at the first call that needs it",
                (false, _) => "its pinned part made",
                (true, _) => "made",
            }
        )))
    }

    /// The most positions a pass could hold now, by the slots the experts hold;
    /// `None` where they lend no pass its room, or the load runs none.
    pub fn bulk_rows_now(&self) -> Result<Option<usize>, GpuError> {
        let Some(b) = self.bulk.as_deref() else {
            return Ok(None);
        };
        Ok(b.now(&self.hybrid)?.map(|s| s.rows))
    }

    /// Why a load that had a bulk pass runs without one from its last call on,
    /// once: its host half or its room could not be made. `None` else.
    pub fn take_bulk_refusal(&mut self) -> Option<String> {
        match &mut self.bulk_off {
            Some((why, seen)) if !*seen => {
                *seen = true;
                Some(why.clone())
            }
            _ => None,
        }
    }

    /// What the bulk passes since the last call copied and split; `None`
    /// without the pass.
    pub fn take_bulk_stats(&mut self) -> Option<BulkReport> {
        let cuts = self.hybrid.host_mut().union_cuts();
        self.bulk.as_deref_mut().map(|b| {
            let [even, odd] = b.shares.each_mut().map(BulkShare::take_stats);
            let mut out = BulkReport {
                loans: std::mem::take(&mut b.loans),
                share: ShareStats {
                    layers: even.layers + odd.layers,
                    read: even.read + odd.read,
                    idle: even.idle + odd.idle,
                    hosted: even.hosted + odd.hosted,
                    host_slots: even.host_slots + odd.host_slots,
                    copied: even.copied + odd.copied,
                    balanced: even.balanced + odd.balanced,
                    later: even.later + odd.later,
                    wait_us: even.wait_us + odd.wait_us,
                    split_us: even.split_us + odd.split_us,
                    serve_us: even.serve_us + odd.serve_us,
                },
                layers: b.layers,
                device_bytes: b.device_bytes(),
                experts: b.clock.as_mut().map(|c| std::mem::take(&mut c.read)),
                // The slabs are made again for the pass's width, their count from zero.
                cuts: cuts - std::mem::replace(&mut b.cuts, cuts).min(cuts),
                row_wait_us: std::mem::take(&mut b.row_wait_us),
                row_reads: std::mem::take(&mut b.row_reads),
                ..BulkReport::default()
            };
            let maps = match &mut b.room {
                Room::Waiting(loan) => loan.take_maps(),
                Room::Made(Span::Lent(h)) => h.loan.take_maps(),
                Room::Made(Span::Own { .. }) | Room::Gone => LoanMaps::default(),
            };
            (out.loans.maps, out.loans.map_us) = (maps.fits, maps.us);
            if let Room::Made(span) = &mut b.room {
                out.lane = span.lane().take_stats();
            }
            out
        })
    }
}

/// What the bulk passes did since the last reading ([`Body::take_bulk_stats`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct BulkReport {
    pub lane: BulkStats,
    /// Both shares' counters, summed.
    pub share: ShareStats,
    pub loans: LoanStats,
    /// Layers the last pass ran in bulk.
    pub layers: usize,
    /// Device bytes the pass holds beside the batch's own.
    pub device_bytes: usize,
    /// The card's time over the routed experts, with the batch's card timing on.
    pub experts: Option<ExpertTimes>,
    /// Union calls whose slots did not fit the host's slabs: each ran in parts, and a part reads
    /// every expert it lists again.
    pub cuts: u64,
    /// The engram steps' waits for rows read beside the layers, in microseconds, and the reads
    /// they took: 0 where the images carried the rows.
    pub row_wait_us: u64,
    pub row_reads: u64,
}

/// What the calls' loans of the experts' slots did.
#[derive(Clone, Copy, Debug, Default)]
pub struct LoanStats {
    /// Calls in bulk, each part of one counted, the passes they ran, and the
    /// positions a pass of the last held at most.
    pub calls: u64,
    pub passes: u64,
    pub rows: u64,
    /// Of the calls, those whose passes held fewer positions than the call and
    /// the lever ask for: the slots left lent no more.
    pub narrow: u64,
    /// Slots lent with an expert to bring back, over the calls, and those of
    /// them a residency flip was still landing in, which the slot map does not
    /// name.
    pub lent: u64,
    pub landing: u64,
    /// Calls that ran in the default groups: too few ids for a pass, media, a
    /// feature tap the room was not sized for, too few slots left to lend the
    /// least pass its room.
    pub short: u64,
    pub media: u64,
    pub tapped: u64,
    pub crowded: u64,
    /// Times a call's room was fitted to the slots and how long the fits took
    /// ([`LoanMaps::fits`]): the first call's, the first of a larger size, and
    /// the first behind a K/V that took slots or gave them back.
    pub maps: u64,
    pub map_us: u64,
    /// The pinned memory's making: nearly nothing but for a load's own lever, or
    /// the first call and the first of a larger size under an unset one.
    pub ready_us: u64,
    /// Until every lent slot held its expert again.
    pub fill_us: u64,
    /// Experts the calls' picks admitted, how many of those they replaced the
    /// host set does not hold resident, and the time the calls stood for it behind
    /// their last pass.
    pub picked: u64,
    pub unread: u64,
    pub pick_us: u64,
    /// Of the picked, those whose copies the last pass started, and the time its
    /// thread took to.
    pub under: u64,
    pub under_us: u64,
}

/// Under this a call found its pinned memory made ([`LoanStats::ready_us`]).
const READY_US: u64 = 1000;

/// The prompt calls and how each ran: what did not happen is left out.
impl std::fmt::Display for LoanStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut parts = Vec::new();
        if self.calls > 0 {
            parts.push(format!(
                "{} calls in bulk ({} passes of up to {} rows, {} slots lent, a residency flip \
                 landing in {} of them, {} experts picked, {} of them under the last pass in {} us \
                 of its thread, {} of those they replaced read from the file if used)",
                self.calls,
                self.passes,
                self.rows,
                self.lent,
                self.landing,
                self.picked,
                self.under,
                self.under_us,
                self.unread
            ));
        }
        for (n, what) in [
            (
                self.narrow,
                "of them in fewer rows than asked, the slots left hold no more",
            ),
            (self.short, "in the default groups, too few ids"),
            (self.media, "in the default groups, with media"),
            (
                self.tapped,
                "in the default groups, a feature tap set after the load",
            ),
            (
                self.crowded,
                "in the default groups, too few card experts left to lend a pass its room",
            ),
        ] {
            if n > 0 {
                parts.push(format!("{n} {what}"));
            }
        }
        if self.maps > 0 {
            parts.push(format!(
                "room mapped {} times in {} us",
                self.maps, self.map_us
            ));
        }
        if self.ready_us > READY_US {
            parts.push(format!("pinned host memory made in {} us", self.ready_us));
        }
        if parts.is_empty() {
            return f.write_str("no prompt call");
        }
        f.write_str(&parts.join("; "))
    }
}

/// A layer's picks of the call's last rows, `tail`, counted an expert; the rows.
fn tail_counts(tail: &[u32], counts: &mut [u32]) -> Result<u32, GpuError> {
    tally(tail, counts)?;
    Ok((tail.len() / N_USED) as u32)
}

fn micros(t0: Instant) -> u64 {
    u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX)
}

/// What a layer's walk enqueues through beside the group's own: the wide
/// projections, the pass's rows, and the share the next layer's routing goes
/// down to.
struct Walk<'k, 'b> {
    front: &'k mut WideProj,
    /// The group's engram rows where the pass reads them beside its layers.
    ahead: Option<&'k RowsAhead<'b>>,
    /// The layers that run through it; the others run as a plain call's.
    wide: Range<usize>,
    rows: &'k mut FfnBulk,
    next: &'k mut BulkShare,
}

/// A layer of the walk: its index, its chunks and the next layer's, and its
/// batches' routes with their first tokens of the pass.
struct Layer<'k, 'a> {
    i: usize,
    now: &'k [Chunk],
    next: &'k [Chunk],
    routed: &'k [(Routed<'a>, usize)],
}

impl<'a> GroupCx<'a> {
    /// The group's layers in bulk and how many they are: all of them.
    pub(super) fn run_bulk(
        &mut self,
        k: &mut Bulk,
        members: &mut [Member],
        observe: &mut BatchObserver<'_>,
    ) -> Result<usize, GpuError> {
        k.layers = self.layers.len();
        k.loans.passes += 1;
        let aside = Aside::step()?;
        self.bulk = true;
        let mut stage = k.row_stage.take();
        let ran = match stage.as_mut().filter(|s| s.planned()) {
            Some(s) => self.row_runs(members).and_then(|runs| {
                s.beside(self.gpu.stream(), runs, |rows| {
                    self.bulk_layers(k, &aside, members, Some(rows), observe)
                })
                .map(|((), [wait_us, reads])| {
                    k.row_wait_us += wait_us;
                    k.row_reads += reads;
                })
            }),
            None => self.bulk_layers(k, &aside, members, None, observe),
        };
        k.row_stage = stage;
        self.bulk = false;
        // The thread goes back whatever else fails, and the first error is the
        // pass's own.
        let settled = match ran {
            Ok(()) => Ok(()),
            Err(_) => {
                k.shares.iter_mut().for_each(BulkShare::abandon);
                // No sum of the failed layer lands in the next call's rows.
                k.host.up.synchronize().map_err(GpuError::from)
            }
        };
        let back = aside.back();
        ran.and(settled).and(back)?;
        Ok(self.layers.len())
    }

    /// The engram rows the group's steps take: per layer with a site, each batch's
    /// from the first token its layer runs, none for a batch it runs no token of.
    fn row_runs(&self, members: &[Member]) -> Result<Vec<SiteRun>, GpuError> {
        let first = members.first().map_or(0, |m| m.b);
        let mut runs = Vec::new();
        for (i, layer) in self.layers.clone().enumerate() {
            if !self.steps[i].engram {
                continue;
            }
            let site = self.glue.site_of(layer).ok_or_else(|| GpuError::Shape {
                what: BULK,
                detail: format!("layer {layer} carries no engram site"),
            })?;
            for m in members {
                let from = m.token(lb_starts(self.need, i, &m.cuts).0);
                let tokens = m.b - first + from..m.b - first + m.u;
                if !tokens.is_empty() {
                    runs.push(SiteRun {
                        layer,
                        site,
                        set: m.set,
                        tokens,
                    });
                }
            }
        }
        Ok(runs)
    }

    /// The batches' first steps, then every layer over every batch of the group
    /// (module comment), its engram rows from `ahead` where the images leave
    /// them out.
    fn bulk_layers(
        &mut self,
        k: &mut Bulk,
        aside: &Aside,
        members: &mut [Member],
        ahead: Option<&RowsAhead<'_>>,
        observe: &mut BatchObserver<'_>,
    ) -> Result<(), GpuError> {
        for m in members.iter_mut() {
            self.front(m, observe)?;
        }
        let n = self.layers.len();
        let plan = |cx: &Self, members: &[Member], i: usize| {
            let rows: Vec<usize> = members
                .iter()
                .map(|m| m.u - m.token(lb_starts(cx.need, i, &m.cuts).1))
                .collect();
            chunks(&rows, CHUNK_ROWS)
        };
        let mut now = plan(self, members, 0);
        if now.iter().any(|c| c.rows > 0) {
            k.ahead(held(&mut self.hybrid)?, k.first)?;
        }
        let mut routed = Vec::with_capacity(members.len());
        {
            let Bulk {
                front,
                wide,
                rows,
                shares,
                ..
            } = &mut *k;
            let wide = wide.clone();
            let next = &mut shares[self.layers.start % 2];
            let mut walk = Walk {
                front,
                ahead,
                wide,
                rows,
                next,
            };
            for c in &now {
                self.bulk_routes(&mut walk, members, 0, *c, &mut routed, observe)?;
            }
        }
        for i in 0..n {
            let l = self.layers.start + i;
            let rows: usize = now.iter().map(|c| c.rows).sum();
            // The next layer's rows: a batch's are at most this one's and
            // stand at or before them, so its route never writes over a row
            // a later batch still reads here.
            let next = if i + 1 < n {
                plan(self, members, i + 1)
            } else {
                Vec::new()
            };
            let hosted = rows > 0
                && k.experts(
                    self.gpu,
                    self.w,
                    (self.ffn, &self.batch.ffn),
                    held(&mut self.hybrid)?,
                    l,
                    (rows, next.iter().any(|c| c.rows > 0)),
                )?;
            let Bulk {
                front,
                wide,
                rows,
                shares: [even, odd],
                host,
                ..
            } = &mut *k;
            let (share, other) = if l.is_multiple_of(2) {
                (even, odd)
            } else {
                (odd, even)
            };
            let mut walk = Walk {
                front,
                ahead,
                wide: wide.clone(),
                rows,
                next: other,
            };
            let layer = Layer {
                i,
                now: &now,
                next: &next,
                routed: &routed,
            };
            let after = if hosted {
                self.beside_unions(&mut walk, (host, share, aside), members, &layer, observe)?
            } else {
                self.bulk_joins(&mut walk, None, members, &layer, observe)?
            };
            // The layer's last read is enqueued, and its unions are over.
            let resident = self.ffn.bulk_resident(l)?;
            k.pick_under(self.gpu, held(&mut self.hybrid)?, (l, resident))?;
            now = next;
            routed = after;
        }
        Ok(())
    }

    /// A layer whose host experts have slots to sum: its unions on their own
    /// thread, its joins here ([`GroupCx::bulk_joins`]).
    fn beside_unions(
        &mut self,
        walk: &mut Walk<'_, '_>,
        (host, share, aside): (&mut HostSide, &mut BulkShare, &Aside),
        members: &mut [Member],
        layer: &Layer<'_, 'a>,
        observe: &mut BatchObserver<'_>,
    ) -> Result<Vec<(Routed<'a>, usize)>, GpuError> {
        let l = self.layers.start + layer.i;
        let chunks = layer.now.iter().filter(|c| c.rows > 0).count();
        let HostSide {
            up,
            free,
            landed,
            read,
            parts,
        } = host;
        free.record(self.gpu.stream())?;
        let (landed, read) = (&landed[..], &read[..]);
        Lent::check(held(&mut self.hybrid)?)?;
        let mut lent = Lent(self.hybrid.take().ok_or(GpuError::State {
            what: BULK,
            missing: "the host tier of the group",
        })?);
        let (out, coming) = mpsc::channel();
        let (taken, back) = mpsc::channel();
        let (ctx, home) = (self.gpu.context(), aside.home);
        let (ran, hybrid) = std::thread::scope(|s| {
            let unions = std::thread::Builder::new()
                .name("bulk-unions".to_string())
                .spawn_scoped(s, move || {
                    let ran = Aside::dispatcher(home)
                        .and_then(|()| Ok(ctx.bind_to_thread()?))
                        .and_then(|()| {
                            HostSide::serve(
                                (up, free),
                                (landed, read),
                                parts,
                                share,
                                (lent.tier(), l),
                                chunks,
                                &out,
                                &back,
                            )
                        });
                    if let Err(e) = ran {
                        // The pass's thread waits for this chunk, or has
                        // failed itself and says so.
                        let _ = out.send(Err(e));
                    }
                    lent
                });
            let unions = match unions {
                Ok(u) => u,
                Err(e) => return (Err(GpuError::plan("a bulk pass's union thread", e)), None),
            };
            let sums = Sums {
                coming,
                taken,
                landed,
                read,
            };
            // The ends go with the call, so a failed one ends the unions.
            let ran = self.bulk_joins(walk, Some(sums), members, layer, observe);
            match unions.join() {
                Ok(lent) => (ran, Some(lent.0)),
                Err(p) => std::panic::resume_unwind(p),
            }
        });
        self.hybrid = hybrid;
        ran
    }

    /// The joins of layer `layer` over every batch, each chunk behind its
    /// host sums where the layer has some, and the next layer's routes, each
    /// chunk's behind the last join of its batches.
    fn bulk_joins(
        &mut self,
        walk: &mut Walk<'_, '_>,
        sums: Option<Sums<'_>>,
        members: &mut [Member],
        layer: &Layer<'_, 'a>,
        observe: &mut BatchObserver<'_>,
    ) -> Result<Vec<(Routed<'a>, usize)>, GpuError> {
        let (gpu, i, routed) = (self.gpu, layer.i, layer.routed);
        let mut ahead = layer.next.iter();
        let mut coming = ahead.next();
        let mut after = Vec::with_capacity(members.len());
        let mut done = 0;
        for (at, c) in layer.now.iter().filter(|c| c.rows > 0).enumerate() {
            if let Some(h) = &sums {
                let t0 = Instant::now();
                h.coming.recv().map_err(|_| GpuError::State {
                    what: BULK,
                    missing: "a chunk's host sums: the unions' thread has ended",
                })??;
                let waited = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                self.tally.lb(i, c.first)?.wait_ns += waited;
                gpu.stream().wait(&h.landed[at % HOST_SUMS])?;
            }
            let host = sums.is_some().then_some(HostChunk { c: at, first: c.at });
            for j in done..c.first + c.members {
                let (r, t0): &(Routed<'_>, usize) = &routed[j];
                self.bulk_shadow(walk.rows, &members[j], i, r, (*t0, host))?;
                self.post(&mut members[j], i, r, observe)?;
            }
            if let Some(h) = &sums {
                h.read[at % HOST_SUMS].record(gpu.stream())?;
                // The unions' thread takes the words it needs and may be done.
                let _ = h.taken.send(());
            }
            done = c.first + c.members;
            while let Some(x) = coming.filter(|x| x.first + x.members <= done) {
                self.bulk_routes(walk, members, i + 1, *x, &mut after, observe)?;
                coming = ahead.next();
            }
        }
        // Batches with no block at this layer still turn their streams.
        for j in done..members.len() {
            let (r, _) = &routed[j];
            self.post(&mut members[j], i, r, observe)?;
        }
        while let Some(x) = coming {
            self.bulk_routes(walk, members, i + 1, *x, &mut after, observe)?;
            coming = ahead.next();
        }
        Ok(after)
    }

    /// The routes of layer index `i` for the batches of chunk `c`, in order,
    /// each one's rows kept in the pass's, then the chunk's copied to the
    /// host behind them.
    fn bulk_routes(
        &mut self,
        k: &mut Walk<'_, '_>,
        members: &mut [Member],
        i: usize,
        c: Chunk,
        out: &mut Vec<(Routed<'a>, usize)>,
        observe: &mut BatchObserver<'_>,
    ) -> Result<(), GpuError> {
        let (gpu, l) = (self.gpu, self.layers.start + i);
        let mut at = c.at;
        for m in &mut members[c.first..c.first + c.members] {
            let front = k.wide.contains(&l).then_some(Wide {
                proj: &mut *k.front,
                rows: k.ahead,
            });
            let r = self.route(m, i, front, observe)?;
            let t0 = at;
            if r.block.is_some() {
                self.ffn
                    .enqueue_bulk_take(gpu, &self.batch.ffn, k.rows, [r.at, m.u], t0)?;
                self.tally.route(i, m.set, 3)?;
                at += m.u - r.at;
            }
            out.push((r, t0));
        }
        if at - c.at != c.rows {
            return Err(GpuError::Shape {
                what: BULK,
                detail: format!("{} rows routed at layer {l} for {c:?}", at - c.at),
            });
        }
        if c.rows > 0 {
            let (x, ids, w) = k.rows.routed(c.at, c.rows)?;
            k.next.download(gpu.stream(), (&x, &ids, &w), c.rows)?;
        }
        Ok(())
    }

    /// Layer index `i`'s shadow of the batch `m`'s block, whose rows are the
    /// pass's from token `t0`: HC_PRE and the shared expert, batch-wide or a
    /// chunk at a time where the layer's formats ask for it, and the pass's
    /// sums as the block's card and host sums — zeros where the host summed
    /// none, else its rows of the chunk `host`.
    fn bulk_shadow(
        &mut self,
        k: &mut FfnBulk,
        m: &Member,
        i: usize,
        r: &Routed<'_>,
        (t0, host): (usize, Option<HostChunk>),
    ) -> Result<(), GpuError> {
        let Some(bl) = r.block.as_ref() else {
            return Ok(());
        };
        let (gpu, w) = (self.gpu, self.w);
        let l = self.layers.start + i;
        let timed = self.batch.card_timing;
        if timed {
            self.mark(m.set, i, 2)?;
            self.tally.shadow(i, m.set, 1)?;
        }
        let batch = &mut *self.batch;
        let own = set_of(&mut batch.sets, m.set)?;
        let block = BlockIo {
            set: m.set,
            chunks: &m.cuts[r.full..],
            base: m.b,
            streams: &own.hc,
            fold_in: &own.folds,
        };
        let span = [r.at, m.u];
        let mut entries = self
            .ffn
            .enqueue_bulk_shadow(gpu, bl, &mut batch.ffn, k, &block, t0)?;
        if entries == 0 {
            self.ffn
                .enqueue_bulk_rows(gpu, &mut batch.ffn, k, span, t0)?;
            let card = CardStacks::of(w, l)?;
            self.ffn
                .enqueue_batch_shadow_chunks(gpu, bl, card, &mut batch.ffn, &block)?;
            // The rows back, and the chunks' without the block's card sum.
            let planes = batch.ffn.reads_planes();
            let fused = card.as_ref().map(CardStacks::fused);
            entries = shadow_chunk_entries(w, l, block.chunks, fused, planes) + 1;
        }
        self.ffn
            .enqueue_bulk_put(gpu, &mut batch.ffn, k, span, (t0, host))?;
        // The card sums and the host's.
        self.tally.shadow(i, m.set, entries + 2)?;
        if timed {
            self.mark(m.set, i, 3)?;
            self.tally.shadow(i, m.set, 1)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{BULK_FROM, Chunk, PrefillBulk, chunks, from_of, least, long, size_of_call, sizes};

    /// An unset lever's fewest ids by the bytes the card leaves to the host: the two files measured
    /// on a 32 GB card at the plan's experts there and at none, one between them, and both ends.
    #[test]
    fn an_unset_lever_asks_for_an_id_for_each_fifty_mb_off_the_card() {
        let off = |expert: u64, held: u64| (15_360 - held) * expert;
        for (what, bytes, ids) in [
            ("every expert on the card", 0, 2048),
            (
                "IQ1_M beside 3,330 on the card",
                off(7_480_000, 3_330),
                2048,
            ),
            ("IQ1_M, none on the card", off(7_480_000, 0), 4096),
            (
                "experts of 12 MB beside 2,200",
                off(12_000_000, 2_200),
                4096,
            ),
            ("Q3_K_M beside 1,485", off(16_850_000, 1_485), 8192),
            (
                "experts of 34 MB, none on the card",
                off(34_000_000, 0),
                8192,
            ),
        ] {
            assert_eq!(from_of(bytes), ids, "{what}: {bytes} B");
            assert_eq!(least(PrefillBulk::Unset, from_of(bytes)), ids, "{what}");
        }
    }

    /// A prompt of exactly the fewest ids runs in bulk though its call carries
    /// one fewer, one id more does too, and one id less does not: unset, named,
    /// and under rows below the fewest.
    #[test]
    fn the_floor_counts_the_id_a_prompts_call_leaves_to_the_step() {
        let named = PrefillBulk::Rows(16_384);
        for (lever, rows, prompt) in [
            (PrefillBulk::Unset, 16_384, 8192),
            (named, 16_384, 2048),
            (PrefillBulk::Rows(1024), 1024, 1024),
        ] {
            for (ids, bulk) in [(prompt - 1, false), (prompt, true), (prompt + 1, true)] {
                assert_eq!(
                    long(least(lever, BULK_FROM), rows, ids - 1),
                    bulk,
                    "a prompt of {ids} ids"
                );
            }
        }
    }

    /// A lever's sizes are whole batches, the lever's own whatever it is and
    /// halves of it down to the least the lever's passes hold.
    #[test]
    fn a_levers_sizes_halve_down_to_the_least() {
        let named = least(PrefillBulk::Rows(16_384), BULK_FROM);
        assert_eq!(sizes(16_384, named), [2048, 4096, 8192, 16_384]);
        assert_eq!(sizes(5120, named), [2560, 5120]);
        assert_eq!(sizes(2048, named), [2048]);
        assert_eq!(sizes(1024, named), [1024]);
        let unset = least(PrefillBulk::Unset, BULK_FROM);
        assert_eq!(sizes(16_384, unset), [8192, 16_384]);
    }

    /// A call takes the least size that holds it, the largest for more ids; with
    /// less room the most it holds, said so; with none, no pass.
    #[test]
    fn a_calls_size_is_what_its_ids_ask_and_the_room_holds() {
        let sizes = [(2048, 20), (4096, 30), (8192, 50)];
        let of = |n, holds| size_of_call(&sizes, n, holds);
        assert_eq!(of(2048, 90), Some((0, false)));
        assert_eq!(of(2049, 90), Some((1, false)));
        assert_eq!(of(40_000, 50), Some((2, false)));
        assert_eq!(of(40_000, 49), Some((1, true)));
        assert_eq!(of(2048, 20), Some((0, false)));
        assert_eq!(of(8192, 20), Some((0, true)));
        assert_eq!(of(8192, 19), None);
        assert_eq!(size_of_call(&[], 8192, 90), None);
    }

    /// A pass's chunks are whole batches in order, never over the cap: eight
    /// full batches a chunk, the CED triangle's partial first block and the
    /// batches before it, a last short batch, and a pass with no block.
    #[test]
    fn a_chunk_is_whole_batches_under_the_cap() {
        let c = |first, members, at, rows| Chunk {
            first,
            members,
            at,
            rows,
        };
        assert_eq!(
            chunks(&[512; 9], 4096),
            [c(0, 8, 0, 4096), c(8, 1, 4096, 512)]
        );
        assert_eq!(
            chunks(&[0, 0, 100, 512, 512, 7], 1024),
            [c(0, 4, 0, 612), c(4, 2, 612, 519)]
        );
        assert_eq!(chunks(&[0, 0], 4096), [c(0, 2, 0, 0)]);
        assert_eq!(chunks(&[], 4096), []);
    }
}
