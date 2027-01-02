//! The long prompt's walks of whole layers (`BLOOMERY_BULK_PROMPT`): every routed expert read on the card,
//! each layer's off-card ones copied there a layer ahead ([`crate::host::bulk_layers`]).
//!
//! The ubatches' walk reads each layer's host experts once a ubatch: the host sums most of them, and the
//! card's share crosses the link again for every ubatch. A walk here copies every host expert of a layer
//! once for as many ubatches as it holds (up to [`BULK_WALK_ROWS`] rows), and the host sums nothing. So a call of
//! [`bulk_least`] ids a walk or more runs as such walks alone, as few and as even as its units cut
//! ([`even_walks`]), and any other as ubatches.
//!
//! How wide a walk is follows from the call and the load ([`walk_widths`]): a wider one runs the experts fewer
//! times, and borrows more of the card's for the call.
//!
//! The order is layer by layer, and in a layer unit by unit: the units are the ubatches the call would run
//! ([`GpuModel::feed38`](crate::model::GpuModel)), each layer of one the ubatch walk's own launches over its
//! rows ([`Gemm38::whole_layer`]). What a unit's layers leave for the layers after them lies in room lent
//! beside the segments ([`Carried38`]) and stands in the arena's place while the unit runs. A recurrent store
//! passes the units in order within its layer, so its state at a unit's end is there only until the next
//! unit's launch: a checkpoint inside the call copies each store on the engine stream between the two, card to
//! card, and from there to the host under the launches behind it ([`CopyStage`]). A walk's first unit brings every unit's layers but the last, and each unit its
//! own last layer, so that a tap, a checkpoint and the head find the arena as a ubatch leaves it.
//!
//! The experts run behind a layer's last unit, over the rows of all of them in one run ([`Routed38`]): an
//! expert's slots go through its products in tiles of 64, and each run leaves every expert's last tile part
//! empty. The run's buffers are lent with the rest. Where the card's experts cannot lend them, each unit routes its own rows as a ubatch
//! does.
//!
//! A row's bits are its own inputs' whatever unit or run holds it, but for the 8-bit planes a unit of 128 rows or more
//! reads ([`Body38::resolve_call`]), and those of a load that holds every expert on
//! the card, whose stores the walk's are ([`Card38::whole_down_store`](super::super::card38::Card38)); the
//! ubatches' walk sums the host's experts with the host's kernels and keeps its experts' outputs as F32
//! values, so its rows differ from these by rounding.
//!
//! K/V rows on the host are read from the card copy the ubatches' walks read them from
//! ([`RoomStage`]), lent here with the rest of the room, and brought there once a layer of a walk, not once a
//! ubatch.
//!
//! The copies choose no expert for the card, as the ubatches' walk does while it streams. A call that
//! begins a sequence therefore has the card's experts chosen behind it, by what its last rows routed to
//! ([`crate::host::reseat`]). Neither that pick nor the lent slots' way back holds the call's own token: both
//! are made ahead of the next thing that reads or moves the card's experts, whatever sequence it is of
//! ([`Body38::settle_bulk`]).

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use cuda_core::{CudaStream, DeviceBuffer};
use engram::hash::History;
use model::arch::names::routed_stacks;
use model::arch::qwen35moe::bulk::{
    BULK_SEGMENTS, BULK_STAGE_GROUP, BULK_STAGE_GROUPS, BULK_WALK_ROWS, bulk_asks, bulk_least,
    bulk_least_in_place, walk_price,
};
use runtime::bulk::{
    WalkPrice, beside, even_walks, least_words, walk_widths, widest_lent, widest_walk,
};
use runtime::reseat::{Policy, TOKENS};

use super::{Body38, Plant, TargetRows, Unit38, WHAT, WalkRows38, dense_rows, geo, planted};
use crate::arch::qwen3moe::card38::Walk38;
use crate::arch::qwen3moe::scratch38::final_res;
use crate::arch::qwen3moe::wide38::{Carried38, KeepIds, RouteBy};
use crate::checkpoint::Pending;
use crate::checkpoint::stage::CopyStage;
use crate::gemm::GEMM_SLOT_CAP;
use crate::head::Head;
use crate::host::bulk::{BulkCfg, HeldFailure, LoanLayer, LoanStep, Rooms};
use crate::host::bulk_layers::{BulkCall, BulkLayers, LayersCfg, Seats};
use crate::host::bulk_prompt::{BulkTook, Went, arm_words};
use crate::host::reseat::{Reseated, RowTail};
use crate::host::served::TierBody;
use crate::host::swap::SwapSource;
use crate::host::xstream::RingLayer;
use crate::room::kv_stage::RoomStage;
use crate::weights::Weights;
use crate::{Gpu, GpuError, launch_u32};

const _: () = assert!(BULK_WALK_ROWS as u64 == bloomery_levers::BULK_WALK_MAX);
// A walk's slots fit one route table ([`crate::gemm::GEMM_SLOT_CAP`]).
const _: () = assert!(BULK_WALK_ROWS * MOST_USED <= GEMM_SLOT_CAP);

/// The routed experts a row of any file here uses at the most: Flash-Next's ten, Qwen4's eight.
const MOST_USED: usize = 10;

/// A call of walks on a load that armed none.
const NONE: GpuError = GpuError::State {
    what: WHAT,
    missing: "walks of whole layers armed (Body38::arm_bulk)",
};

/// Where the copies of whole layers land, in how many segments, from how many ids a walk a call streams them,
/// how many rows a walk holds, and how many of them its card route takes a run.
#[derive(Clone, Copy, Debug)]
pub struct BulkArm38 {
    pub seats: Seats,
    pub segments: usize,
    /// The ids a walk of a call holds at the least, on the average, whatever its ubatches would read;
    /// `None` for what the bytes the load's walks copy and its link's rate ask ([`bulk_least`]).
    pub least: Option<usize>,
    /// The most rows of a walk, and half as many where the card lends too little; `None` for the widths each
    /// call's price asks ([`walk_widths`]), within the widest the load has room for.
    pub most: Option<usize>,
    /// The most rows of a run. No more than the ubatches' route takes: each unit routes its own rows, in that
    /// route's buffers.
    pub route: usize,
    pub lane: BulkCfg,
}

impl BulkArm38 {
    /// What a load that serves takes: segments and the walks' rows lent of the card's experts.
    #[must_use]
    pub fn lent() -> BulkArm38 {
        BulkArm38 {
            seats: Seats::Lent,
            segments: BULK_SEGMENTS,
            least: None,
            most: None,
            route: BULK_WALK_ROWS,
            lane: BulkCfg {
                group: BULK_STAGE_GROUP,
                groups: BULK_STAGE_GROUPS,
                ..BulkCfg::default()
            },
        }
    }
}

/// From how many ids a walk of a call pays.
#[derive(Clone, Copy, Debug)]
struct Least {
    ids: usize,
    /// The bytes of the experts a walk copies and the rate of the link they cross, in bytes a ms; `None`
    /// where a gate set `ids`.
    copies: Option<(u64, u64)>,
}

impl Least {
    /// The least of a call whose ubatches each row reads `row_bytes` of the `hosted` bytes of its K/V on the
    /// host in place, which a walk brings over once ([`bulk_least_in_place`]).
    fn of(self, (row_bytes, hosted): (u64, u64)) -> usize {
        self.copies.map_or(self.ids, |(bytes, rate)| {
            (self.ids).min(bulk_least_in_place(bytes + hosted, row_bytes, rate))
        })
    }
}

/// How wide a load's walks are.
#[derive(Clone, Copy, Debug)]
struct Widths {
    /// The most rows of any.
    most: usize,
    /// The rows of a unit and what a call's walks cost; `None` where a lever or a gate set the most.
    price: Option<(usize, WalkPrice)>,
}

impl Widths {
    /// The widths to try for a call of `n` ids, first to last.
    fn of(&self, n: usize) -> Vec<usize> {
        match &self.price {
            Some((unit, price)) => walk_widths(n, (*unit, self.most), price),
            None => vec![self.most, self.most / 2],
        }
    }
}

/// The owner of a load's walks of whole layers. Held for the load's life.
pub(super) struct Bulk38 {
    layers: BulkLayers,
    least: Least,
    widths: Widths,
    route: usize,
    /// The picks of a call's last rows, a plane a layer.
    tail: RowTail,
    /// The call that runs as such walks, and its loan from its first walk to its last.
    asked: Option<Asked>,
    open: Option<Open38>,
    /// A call that began a sequence ran to its end, and the card's experts are still to be chosen by it.
    picks: bool,
    /// Why the last long call was not the widest walks.
    went: Went,
    took: BulkTook,
    did: Option<Reseated>,
}

/// What a call was found to run as before its first unit.
#[derive(Clone, Copy, Debug)]
struct Asked {
    /// The position it starts at.
    from: u32,
    /// The rows a walk holds at most.
    most: usize,
    /// The rows a run of the walks' route takes; `None`, each unit routes its own.
    route: Option<usize>,
    beside: Beside,
    /// Whether it begins a sequence.
    begins: bool,
    /// The first position whose tapped rows are asked for; `None`, those of the last unit.
    tap_from: Option<u32>,
}

/// The bytes a call borrows beside its segments.
#[derive(Clone, Copy, Debug)]
struct Beside {
    /// The walks' rows from layer to layer ([`Carried38`]).
    carry: usize,
    /// The K/V planes' card copy ([`RoomStage::lend`]); 0 where no row lies on the host or the copy has
    /// pages of its own.
    stage: usize,
    /// The buffers of the route's runs; 0 where each unit routes its own rows.
    route: usize,
    /// What a checkpoint copies of one layer ([`CopyStage`]).
    marks: usize,
}

/// The rows a run of a walk's route takes, `None` where each unit routes its own, and what the walk borrows.
type Shape = (Option<usize>, Beside);

impl Beside {
    /// The bytes of all, each at the room's alignment.
    fn bytes(self) -> usize {
        Rooms::taken::<u32>(self.carry.div_ceil(4))
            + Rooms::taken::<u32>(self.stage.div_ceil(4))
            + Rooms::taken::<u32>(self.marks.div_ceil(4))
            + self.route
    }
}

/// An open call's copies and the room it borrowed.
struct Open38 {
    call: BulkCall,
    /// The call's units a walk.
    walks: Vec<Range<usize>>,
    /// The room of the carried buffers, cut again for each walk.
    carry: DeviceBuffer<u32>,
    /// Where a layer's stores wait for the link; `None` on a load whose checkpoints copy none.
    leaving: Option<CopyStage>,
    walk: Option<Walk>,
    /// The PLE history behind the last unit named.
    named: History,
}

/// The units of the walk that runs.
#[derive(Default)]
struct Walk {
    carried: Option<Carried38>,
    /// Each unit's PLE history behind its rows, once its rows are named.
    hists: Vec<History>,
    /// Each unit's checkpoint, opened ahead of the walk.
    marks: Vec<Option<Pending>>,
    /// Each unit's first tapped row and where it lies in the taps.
    taps: Vec<(usize, usize)>,
    /// The rows the one-expert table is filled for.
    filled: Option<usize>,
    /// The last layer's landed segment.
    last: Option<RingLayer>,
}

/// A layer of a unit of the walk: the unit `k`-th of it, at position `pos`. `alone`: it routes its own rows
/// whatever the walk's others do.
struct At<'a> {
    l: usize,
    k: usize,
    u: Unit38,
    ids: &'a [u32],
    pos: u32,
    alone: bool,
}

impl Body38 {
    /// Whether long prompts stream whole layers of experts, as `set` asks (`BLOOMERY_BULK_PROMPT`): unset,
    /// wherever the load can; its walks of up to `walk` rows ([`BulkArm38::most`], `BLOOMERY_BULK_WALK`),
    /// unset as wide as each call's price asks, and their route in runs of up to `route`
    /// ([`BulkArm38::route`], `BLOOMERY_BULK_ROUTE`), unset a whole walk's. The load line's words. Load-time
    /// only, once every other buffer is made.
    ///
    /// # Errors
    /// By name: `on` where the load cannot. Unset there, or where making the buffers fails (the line names
    /// it), every prompt runs as ubatches.
    pub fn arm_bulk(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        (set, [walk, route]): (Option<bool>, [Option<usize>; 2]),
    ) -> Result<String, GpuError> {
        self.settle_bulk()?;
        self.bulk = None;
        let arm = BulkArm38 {
            most: walk,
            route: route.unwrap_or(BULK_WALK_ROWS),
            ..BulkArm38::lent()
        };
        arm_words(WHAT, set, || self.fit_bulk(gpu, w, arm))
    }

    /// [`Body38::arm_bulk`]'s `on`, at `arm`: a gate's.
    ///
    /// # Errors
    /// By name, where the load cannot.
    pub fn arm_bulk_at(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        arm: BulkArm38,
    ) -> Result<String, GpuError> {
        self.settle_bulk()?;
        self.bulk = None;
        self.fit_bulk(gpu, w, arm)?
            .map_err(|why| GpuError::shape(WHAT, why))
    }

    /// The owner made at `arm`: its sizes, or why the load cannot. A failure leaves none armed.
    fn fit_bulk(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        arm: BulkArm38,
    ) -> Result<Result<String, String>, GpuError> {
        let no = |why: &str| Ok(Err(why.to_owned()));
        if crate::device_integrated(gpu.context().ordinal())? {
            return no("the card shares the host's memory, where no walk has been measured");
        }
        let (layers, experts) = (self.plans.len(), self.geo.experts);
        if self.tier.is_some() {
            return no("another card holds a part of the experts");
        }
        let Some(source) = self.residency_glue.source_shared() else {
            return no("no residency machine to borrow slots from");
        };
        if let Some(l) = (0..layers).find(|&l| !self.card.has(l)) {
            return Ok(Err(format!("layer {l} holds no expert on the card")));
        }
        let off = |l: usize| {
            let one: usize = source.part_bytes(l).iter().sum();
            Ok((experts - self.hybrid.slots().on_card(l)?) as u64 * one as u64)
        };
        let host_bytes = (0..layers).map(off).sum::<Result<u64, GpuError>>()?;
        if host_bytes == 0 {
            return no("every routed expert is on the card");
        }
        let stage = self.kv_stage.as_ref().map_or(0, RoomStage::whole);
        let rate = self.link_rate(gpu)?;
        let widths = match arm.most {
            Some(most) => Widths { most, price: None },
            None => self.priced(gpu.stream(), (host_bytes, rate), arm.route)?,
        };
        let asked = self.beside(gpu.stream(), (widths.most, arm.route), stage)?;
        let lenders: Vec<LoanLayer> = (0..layers)
            .map(|layer| LoanLayer {
                layer,
                stacks: routed_stacks(layer).to_vec(),
            })
            .collect();
        let cfg = LayersCfg {
            seats: arm.seats,
            experts,
            layers,
            segments: arm.segments,
            lane: arm.lane,
        };
        let most_beside = asked.1.bytes();
        let owner = match BulkLayers::with_beside(gpu, w, source, &lenders, (cfg, most_beside))? {
            Ok(owner) => owner,
            Err(why) => return Ok(Err(why)),
        };
        let least = match arm.least {
            Some(ids) => Least { ids, copies: None },
            None => Least {
                ids: bulk_least(host_bytes, rate),
                copies: Some((host_bytes, rate)),
            },
        };
        let (rows, (route, beside), narrower) =
            self.lent_now(gpu.stream(), &owner, (widths, asked), (arm.route, stage))?;
        let said = match least.copies {
            Some((_, rate)) => least_words(
                (least.ids, rate),
                (widths.most, BULK_WALK_ROWS),
                arm.most.map(|_| bloomery_levers::BULK_WALK),
            ),
            None => format!("least={} (set)", least.ids),
        };
        let Some(card) = self.wide.card.as_mut() else {
            return no("the ubatches' walk has no card route");
        };
        card.arm_whole(gpu.stream())?;
        let need = owner.need();
        self.bulk = Some(Box::new(Bulk38 {
            layers: owner,
            least,
            widths,
            route: arm.route,
            tail: RowTail::new(gpu, layers, self.geo.n_used)?,
            asked: None,
            open: None,
            picks: false,
            went: Went::default(),
            took: BulkTook::default(),
            did: None,
        }));
        Ok(Ok(format!(
            "lent_bytes={need} wide_bytes={} kv_bytes={} route_bytes={} mark_bytes={} walk_rows={rows} route_rows={} {said}{narrower}",
            beside.carry,
            beside.stage,
            beside.route,
            beside.marks,
            route.map_or_else(|| "own".to_owned(), |run| run.to_string())
        )))
    }

    /// The widths of a load whose walks copy `host_bytes` at `rate` bytes a ms and route up to `run` rows a
    /// run, each call's by its price: the most is the widest a prompt of the load's context asks first.
    fn priced(
        &self,
        stream: &CudaStream,
        (host_bytes, rate): (u64, u64),
        run: usize,
    ) -> Result<Widths, GpuError> {
        let unit = self.ubatch_rows();
        // What does not grow with the rows, the K/V's copy and a checkpoint's stores, no width saves.
        let (_, wide) = self.beside(stream, (BULK_WALK_ROWS, run), 0)?;
        let row_bytes = (wide.carry + wide.route).div_ceil(BULK_WALK_ROWS) as u64;
        let of = (self.plans.len(), self.geo.experts);
        let price = walk_price((host_bytes, rate), of, (run, row_bytes));
        let most = widest_walk(self.ctx(), (unit, BULK_WALK_ROWS), &price).unwrap_or(unit);
        Ok(Widths {
            most,
            price: Some((unit, price)),
        })
    }

    /// The rows, the run and the room of the widest walk the card's slots lend for now, `asked` those of the
    /// widest of `widths`, and the line's words where that is a narrower one. A set width is the line's as it
    /// is set: its calls say what they find.
    fn lent_now(
        &self,
        stream: &CudaStream,
        owner: &BulkLayers,
        (widths, asked): (Widths, Shape),
        (run, stage): (usize, usize),
    ) -> Result<(usize, Shape, String), GpuError> {
        let most = widths.most;
        let as_asked = (most, asked, String::new());
        let Some((unit, _)) = widths.price else {
            return Ok(as_asked);
        };
        let machine = self.hybrid.swap().ok_or(NONE)?;
        let Some(lends) = owner.lends_beside(machine) else {
            return Ok(as_asked);
        };
        let shape = |rows| self.beside(stream, (rows, run), stage);
        let fits = widest_lent((unit, most), lends, |rows| {
            shape(rows).map(|(_, beside)| beside.bytes())
        })?;
        Ok(match fits {
            Some(rows) if rows == most => as_asked,
            Some(rows) => {
                let why = format!(
                    " (not walk_rows={most}: it borrows {} B beside the segments, and the card's expert slots \
                     lend {lends})",
                    asked.1.bytes()
                );
                (rows, shape(rows)?, why)
            }
            None => {
                let why = format!(
                    " (the card's expert slots lend {lends} B beside the segments, too few for a unit's {unit} \
                     rows)"
                );
                (most, asked, why)
            }
        })
    }

    /// The rate the experts cross the link at, in bytes a ms: what the expert stream prices its copies at,
    /// else a probe of the card's own ([`crate::lane::lane_rate`]).
    fn link_rate(&self, gpu: &Gpu) -> Result<u64, GpuError> {
        let bytes_a_us = match self.hybrid.xstream() {
            Some(x) => x.lane_b_per_us(),
            None => crate::lane::lane_rate(gpu, crate::lane::PROBE_BYTES)?.gbs_median * 1e3,
        };
        Ok((bytes_a_us * 1e3) as u64)
    }

    /// The bytes a row of a ubatch call that ends at `through` reads of the live sequence's K/V in place,
    /// over the link, and those of the pages it reads them from: 0 where none lies on the host, and where
    /// the stage holds a card copy of its own.
    fn reads_in_place(&self, through: usize) -> (u64, u64) {
        let in_place = self.on_host && self.kv_stage.as_ref().is_some_and(|s| !s.is_open());
        if !in_place || through == 0 {
            return (0, 0);
        }
        let hosted = self.host_rows(through);
        let row = hosted * through.min(geo::TOP_K) as u64 / through as u64;
        (row, hosted)
    }

    /// The rows a run of the route of walks of up to `rows` rows takes where runs of `run` are armed, `None`
    /// where each unit routes its own; and what such a walk borrows beside its segments, `stage` the bytes of
    /// the K/V's card copy.
    fn beside(
        &self,
        stream: &CudaStream,
        (rows, run): (usize, usize),
        stage: usize,
    ) -> Result<Shape, GpuError> {
        let card = self.wide.card.as_ref();
        let run = card.and_then(|c| c.wide_run(run, rows));
        let route = match (card, run) {
            (Some(c), Some(run)) => c.run_bytes(stream, &self.card, run)?,
            _ => 0,
        };
        let beside = Beside {
            carry: Carried38::bytes(self.geo, rows, run.is_some()),
            stage,
            route,
            marks: self.layer_mark_bytes()?,
        };
        Ok((run, beside))
    }

    /// The bytes of the stores a checkpoint copies of a layer, the most of any.
    fn layer_mark_bytes(&self) -> Result<usize, GpuError> {
        let lens = self.ckpt.lens();
        if lens.is_empty() {
            return Ok(0);
        }
        let owners = self.mark_owners()?;
        let of = |l: usize| {
            let own = lens
                .iter()
                .zip(&owners)
                .filter(move |&(_, &owner)| owner == l);
            CopyStage::bytes(own.map(|(&len, _)| len))
        };
        Ok((0..self.plans.len()).map(of).max().unwrap_or(0))
    }

    /// The fewest ids a walk of a call that streams whole layers, its K/V on the card; `None` where none is
    /// armed.
    #[must_use]
    pub fn bulk_least(&self) -> Option<usize> {
        Some(self.bulk.as_deref()?.least.ids)
    }

    /// The widths a call of `n` ids that begins a sequence tries, first to last ([`Widths::of`]), those
    /// whose walks pay; none where no walk is armed.
    #[must_use]
    pub fn bulk_widths(&self, n: usize) -> Vec<usize> {
        let Some(bulk) = self.bulk.as_deref() else {
            return Vec::new();
        };
        let least = bulk.least.of(self.reads_in_place(n));
        let mut widths = bulk.widths.of(n);
        widths.retain(|&most| bulk_asks(n, least, most));
        widths
    }

    /// What the walks of whole layers since the last reading took; `None` where none ran.
    pub fn take_bulk(&mut self) -> Option<BulkTook> {
        let bulk = self.bulk.as_deref_mut()?;
        let took = std::mem::take(&mut bulk.took);
        (took.walks > 0).then(|| BulkTook {
            lane: bulk.layers.take_stats(),
            ..took
        })
    }

    /// What the pick behind the last call that began a sequence did, once something after the call made it
    /// ([`Body38::settle_bulk`]); `None` where none ran since the last reading.
    pub fn take_bulk_reseat(&mut self) -> Option<Reseated> {
        self.bulk.as_deref_mut()?.did.take()
    }

    /// Why long prompts stopped running as the widest walks of whole layers, and what they run as: read
    /// once.
    pub fn bulk_went(&mut self) -> Option<String> {
        self.bulk.as_deref_mut()?.went.say()
    }

    /// A gate's FAIL-first: the loan's next `step` fails at its lender `at` ([`BulkLayers::fail_next`]).
    /// Whether the load has a loan.
    pub fn fail_next_loan(&mut self, step: LoanStep, at: usize) -> bool {
        let bulk = self.bulk.as_deref_mut();
        bulk.is_some_and(|b| b.layers.fail_next(step, at))
    }

    /// A gate's FAIL-first: the next expert a walk copies counts as failed ([`BulkLayers::fail_next_copy`]).
    /// Whether the load has walks.
    pub fn fail_next_bulk_copy(&mut self, in_begin: bool) -> bool {
        let Some(bulk) = self.bulk.as_deref_mut() else {
            return false;
        };
        bulk.layers.fail_next_copy(in_begin);
        true
    }

    /// A gate's: every copy of the next walk's last layer fails, once the gate releases them
    /// ([`BulkLayers::hold_failures`]): behind the walk's last launch, no later copy asks for the failure.
    /// `None` where the load has no walks.
    pub fn hold_bulk_failures(&mut self) -> Option<Arc<HeldFailure>> {
        let last = self.plans.len().checked_sub(1)?;
        Some(self.bulk.as_deref_mut()?.layers.hold_failures(last))
    }

    /// A gate's read of the card's experts ([`BulkLayers::card_digests`]). Refused by name: a load with no
    /// long prompt armed.
    pub fn card_digests(&mut self, gpu: &Gpu) -> Result<BTreeMap<(usize, u32), u64>, GpuError> {
        self.settle_bulk()?;
        let bulk = self.bulk.as_deref_mut().ok_or(NONE)?;
        let machine = self.hybrid.swap().ok_or(NONE)?;
        bulk.layers.card_digests(machine, gpu.stream())
    }

    /// Wait until the slots the last long prompt lent hold their experts again ([`BulkLayers::settle`]), and
    /// make the pick it still owes ([`Body38::pick_behind`]): before anything reads or moves the card's
    /// experts. Refused by name while a call holds them, and for good behind one that unwound.
    pub(super) fn settle_bulk(&mut self) -> Result<(), GpuError> {
        let Some(bulk) = self.bulk.as_deref_mut() else {
            return Ok(());
        };
        if bulk.open.is_some() {
            return Err(GpuError::state(
                WHAT,
                "the end of the prompt call that borrows the card's experts",
            ));
        }
        bulk.layers.settle()?;
        if std::mem::take(&mut bulk.picks) {
            self.pick_behind()?;
        }
        Ok(())
    }

    /// Whether a ubatch call of `n` ids asks for walks of whole layers wherever its K/V lies.
    pub(super) fn asks_whole(&self, n: usize) -> bool {
        let bulk = self.bulk.as_deref();
        bulk.is_some_and(|b| bulk_asks(n, b.least.ids, b.widths.most))
    }

    /// Whether the call being fed runs as walks of whole layers ([`Body38::begin_whole`]).
    pub(super) fn runs_whole(&self) -> bool {
        self.bulk.as_deref().is_some_and(|b| b.asked.is_some())
    }

    /// Whether the ubatch call of `n` ids from `start`, its stores grown, runs as walks of whole layers, which
    /// its units then find ([`Body38::runs_whole`]): one that asks for them ([`bulk_asks`]), a shorter one
    /// too where its ubatches would read the host's K/V in place ([`Least::of`]), that nothing
    /// reads by another rule, and whose room the card's experts lend: for walks of the width its price asks
    /// first or the next one down ([`Widths::of`]), and where for none, for those of them whose units each
    /// route their own rows. Why one that asks does not run as its first is said once
    /// ([`Body38::bulk_went`]). `begins`: it begins a sequence; `tapped`: a sink reads its units.
    pub(super) fn begin_whole(
        &mut self,
        stream: &CudaStream,
        (start, n): (u32, usize),
        (begins, tapped): (bool, bool),
    ) -> Result<bool, GpuError> {
        let end = start + launch_u32(WHAT, "positions", n)?;
        self.settle_bulk()?;
        let reads = self.reads_in_place(end as usize);
        let Some(bulk) = self.bulk.as_deref_mut() else {
            return Ok(false);
        };
        bulk.asked = None;
        let (least, widths, run) = (bulk.least.of(reads), bulk.widths, bulk.route);
        if !bulk_asks(n, least, widths.most) {
            return Ok(false);
        }
        let refused = self.no_whole(start..end, tapped);
        if refused.is_none() {
            // The pages the call writes are its own before an expert is lent: a fit may ask the machine for
            // slots.
            self.fit_stores(start as usize, n)?;
        }
        let stage = match &self.kv_stage {
            Some(stage) if self.on_host && !stage.is_open() => stage.whole(),
            _ => 0,
        };
        let tap_from = self.tap_from;
        // A run over a walk's rows saves on every one of them, so the narrowest such walk goes ahead of the
        // widest whose units route their own.
        let widths = match refused {
            Some(_) => Vec::new(),
            None => widths.of(n),
        };
        let shapes = [run, 0].into_iter();
        let shapes = shapes.flat_map(|run| widths.iter().map(move |&most| (most, run)));
        let mut went = refused;
        for (most, run) in shapes.filter(|&(most, _)| bulk_asks(n, least, most)) {
            let (route, beside) = self.beside(stream, (n.min(most), run), stage)?;
            if run > 0 && route.is_none() {
                continue;
            }
            let bulk = self.bulk.as_deref_mut().ok_or(NONE)?;
            let machine = self.hybrid.swap().ok_or(NONE)?;
            let short = bulk.layers.short_beside(machine, stream, beside.bytes())?;
            let Some(why) = short else {
                let runs = route.map_or_else(
                    || "each unit's experts on their own".to_owned(),
                    |run| format!("the experts of {run} at once"),
                );
                let narrow =
                    |why| format!("long prompts walk {most} rows at a time, {runs}: {why}");
                bulk.went.note(went.map(narrow));
                if begins {
                    bulk.tail.open(start..end)?;
                }
                bulk.asked = Some(Asked {
                    from: start,
                    most,
                    route,
                    beside,
                    begins,
                    tap_from,
                });
                return Ok(true);
            };
            went = Some(why);
        }
        let bulk = self.bulk.as_deref_mut().ok_or(NONE)?;
        let units = |why| format!("long prompts share the experts with the host: {why}");
        bulk.went.note(went.map(units));
        Ok(false)
    }

    /// Why a call over the positions `run` cannot run as walks of whole layers whatever room the card has.
    fn no_whole(&self, run: Range<u32>, tapped: bool) -> Option<String> {
        if self.taps.is_some() || self.wide.taps.is_some() || self.wide.force.is_some() {
            return Some("a gate reads or plants the ubatches' rows".to_owned());
        }
        let run = run.start as usize..run.end as usize;
        let inside = |s: Range<usize>| s.start < run.end && run.start < s.end;
        let media = self.media.iter().flat_map(super::MediaRows::positions);
        if media.into_iter().any(inside) {
            return Some("the call holds an image".to_owned());
        }
        let taps = self.draft_taps.as_ref()?;
        let Some(from) = self.tap_from else {
            return tapped.then(|| "a tap reads every unit's rows".to_owned());
        };
        let asked = run.end.saturating_sub(from as usize);
        (asked > taps.rows()).then(|| {
            format!(
                "the draft reads {asked} rows and its taps hold {}",
                taps.rows()
            )
        })
    }

    /// The unit `i` of the call's `units`, at position `pos`, of a call that runs as walks of whole layers:
    /// the launches of its last layer, its final rows and the head, and ahead of them, where a walk starts
    /// at it, every other layer of all the walk's units. The loan opens before the call's first walk and
    /// ends behind its last unit.
    ///
    /// A failure leaves the loan to [`Body38::end_whole`].
    pub(super) fn walk_whole(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        (units, i): (&[Unit38], usize),
        (tokens, pos): (&[u32], u32),
        head: Option<&mut Head>,
    ) -> Result<(), GpuError> {
        let walk = |body: &mut Body38, bulk: &mut Box<Bulk38>| {
            body.walk_unit((gpu, w), bulk, (units, i), (tokens, pos), head)
        };
        beside(self, |body| &mut body.bulk, walk).ok_or(NONE)?
    }

    /// What a unit of the prompt call `what` that came to `ran` ends in, the fault word read behind it
    /// where it is read: as the walks' copies say while a loan is open ([`BulkLayers::ran`]), as it is
    /// otherwise.
    pub(super) fn whole_ran<T>(
        &self,
        gpu: &Gpu,
        what: &'static str,
        ran: Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        match self.bulk.as_deref().filter(|bulk| bulk.open.is_some()) {
            Some(bulk) => bulk.layers.ran(gpu, what, ran),
            None => ran,
        }
    }

    fn walk_unit(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        bulk: &mut Bulk38,
        (units, i): (&[Unit38], usize),
        (tokens, pos): (&[u32], u32),
        head: Option<&mut Head>,
    ) -> Result<(), GpuError> {
        let t0 = Instant::now();
        if bulk.open.is_none() {
            bulk.open = Some(self.lend(gpu, bulk, units)?);
            bulk.took.open += t0.elapsed();
        }
        let t1 = Instant::now();
        let launch = |bulk: &mut Bulk38, open: &mut Open38| {
            self.launch_unit((gpu, w), bulk, open, (units, i), (tokens, pos), head)
        };
        let ran = beside(bulk, |b| &mut b.open, launch).ok_or(NONE)?;
        bulk.took.walk += t1.elapsed();
        ran?;
        bulk.took.ids += units[i].m;
        if i + 1 == units.len() {
            bulk.picks = bulk.asked.is_some_and(|a| a.begins);
            return self.give_back(gpu, bulk, Ok(()));
        }
        Ok(())
    }

    /// The segments of the call's walks borrowed with the room beside them, and the first copies on their
    /// way.
    fn lend(&mut self, gpu: &Gpu, bulk: &mut Bulk38, units: &[Unit38]) -> Result<Open38, GpuError> {
        let Asked {
            most,
            route,
            beside,
            ..
        } = bulk.asked.ok_or(NONE)?;
        let rows: Vec<usize> = units.iter().map(|u| u.m).collect();
        let walks = even_walks(&rows, most);
        let visits: Vec<usize> = (0..walks.len()).flat_map(|_| 0..self.plans.len()).collect();
        let whole = visits.len();
        let machine = self.hybrid.swap().ok_or(NONE)?;
        let (call, mut room) = bulk.layers.open_beside(
            machine,
            self.hybrid.slots(),
            gpu.stream(),
            (visits, whole),
            |l| self.card.reach(l),
            beside.bytes(),
        )?;
        let cut = (|| {
            let carry = room.take::<u32>(beside.carry.div_ceil(4))?;
            let leaving = match beside.marks {
                0 => None,
                bytes => {
                    let span = room.take::<u32>(bytes.div_ceil(4))?;
                    // SAFETY: the span is the call's until `give_back`, which ends the stage on the engine
                    // stream ahead of the experts' way back.
                    Some(unsafe { CopyStage::over(span, self.copy_stream(gpu.stream())?) }?)
                }
            };
            if let (Some(stage), 1..) = (self.kv_stage.as_mut(), beside.stage) {
                let span = room.take::<u32>(beside.stage.div_ceil(4))?;
                // SAFETY: the span is the call's until `give_back`, which takes the stage's views before the
                // loan ends, and the experts come back behind the engine stream's work. Each buffer's bytes
                // are copied before a launch reads them ([`RoomStage::read`]).
                unsafe { stage.lend(&span, |planes, to| planes.moved(to)) }?;
            }
            if let (Some(card), Some(run)) = (self.wide.card.as_mut(), route) {
                // Each row is written by its run before it is read; `give_back` takes the views.
                card.open_runs(gpu.stream(), &mut room, &self.card, run)?;
            }
            Ok((carry, leaving))
        })();
        match cut {
            Ok((carry, leaving)) => Ok(Open38 {
                call,
                walks,
                carry,
                leaving,
                walk: None,
                named: self.ple.hist.clone(),
            }),
            Err(e) => {
                self.close_views();
                bulk.layers.close(gpu, call, Err(e))
            }
        }
    }

    /// Let go of every view of a call's room the body holds.
    fn close_views(&mut self) {
        self.wide.forget_units();
        if let Some(card) = self.wide.card.as_mut() {
            card.close_runs();
        }
        if let Some(stage) = self.kv_stage.as_mut() {
            stage.take_back();
        }
    }

    fn launch_unit(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        bulk: &mut Bulk38,
        open: &mut Open38,
        (units, i): (&[Unit38], usize),
        (tokens, pos): (&[u32], u32),
        head: Option<&mut Head>,
    ) -> Result<(), GpuError> {
        let stream = gpu.stream();
        let at = (open.walks.iter().find(|walk| walk.contains(&i)).cloned())
            .ok_or_else(|| GpuError::shape(WHAT, format!("unit {i} of no walk")))?;
        let (k, last) = (i - at.start, self.plans.len() - 1);
        if k == 0 {
            self.start_walk(stream, bulk, open, (&units[at.clone()], pos))?;
            // A walk that routes all its rows at once reads a layer's segment behind the layer's last unit, so
            // the card waits for the copies there and runs the units while they land. The first layer's copies
            // start with the call: ahead of its units, that wait would leave the card idle.
            let whole = bulk.asked.is_some_and(|a| a.route.is_some());
            for l in 0..last {
                let each = match whole {
                    true => None,
                    false => Some(bulk.layers.land(&open.call, stream, l)?),
                };
                let mut next = pos;
                for (k, &u) in units[at.clone()].iter().enumerate() {
                    let here = At {
                        l,
                        k,
                        u,
                        ids: &tokens[u.at..u.at + u.m],
                        pos: next,
                        alone: false,
                    };
                    self.whole_layer((gpu, w), bulk, open, &here, each.as_ref(), None)?;
                    next += launch_u32(WHAT, "positions", u.m)?;
                }
                let ring = match each {
                    Some(ring) => ring,
                    None => bulk.layers.land(&open.call, stream, l)?,
                };
                let rows = (next - pos) as usize;
                self.route_walk((gpu, w), bulk, open, (l, pos, rows), &ring)?;
                bulk.layers.read(&mut open.call, stream)?;
            }
            let ring = bulk.layers.land(&open.call, stream, last)?;
            open.walk.as_mut().ok_or(NONE)?.last = Some(ring);
        }
        let u = units[i];
        let walk = open.walk.as_mut().ok_or(NONE)?;
        let hist = (walk.hists.get(k).cloned())
            .ok_or_else(|| GpuError::shape(WHAT, format!("unit {i} with no PLE row named")))?;
        let ring = walk.last.take().ok_or(NONE)?;
        self.last_walk = TargetRows::Ubatch;
        self.stage(pos, u.m, hist, None)?;
        planted(&mut self.plant, Plant::BeforeLaunch)?;
        self.launch(pos, u.m, u.read)?;
        let ids = &tokens[u.at..u.at + u.m];
        let here = At {
            l: last,
            k,
            u,
            ids,
            pos,
            // The last layer runs of each unit the rows something reads.
            alone: true,
        };
        self.whole_layer((gpu, w), bulk, open, &here, Some(&ring), Some(head))?;
        planted(&mut self.plant, Plant::AfterLaunch)?;
        let walk = open.walk.as_mut().ok_or(NONE)?;
        self.end_mark = walk.marks.get_mut(k).and_then(Option::take);
        if i + 1 < at.end {
            walk.last = Some(ring);
            return Ok(());
        }
        open.walk = None;
        bulk.took.walks += 1;
        bulk.layers.read(&mut open.call, stream)
    }

    /// The walk of `units` from `pos`, where the stores stand: its refusals and the waiting cut, the units'
    /// carried buffers cut from the room, their checkpoints opened, and where each one's tapped rows lie.
    fn start_walk(
        &mut self,
        stream: &CudaStream,
        bulk: &Bulk38,
        open: &mut Open38,
        (units, pos): (&[Unit38], u32),
    ) -> Result<(), GpuError> {
        self.card_leg.refuse(Walk38::Ubatch)?;
        self.check_next(pos, units.iter().map(|u| u.m).sum())?;
        self.settle(stream)?;
        // Another walk's rows, of a visit to the same layers.
        if let Some(stage) = self.kv_stage.as_mut() {
            stage.close();
        }
        // SAFETY: the span is the call's, and the walk before's views of it went with the walk, its launches
        // ahead of this one's on the one stream.
        let mut room = unsafe { Rooms::over(&open.carry, stream.context()) };
        let walk = open.walk.insert(Walk::default());
        let asked = bulk.asked.ok_or(NONE)?;
        let rows: Vec<usize> = units.iter().map(|u| u.m).collect();
        let carried = Carried38::take(&mut room, self.geo, &rows, asked.route.is_some())?;
        walk.carried = Some(carried);
        let taken = units.iter().map(|u| u.m).sum::<usize>() - units.last().map_or(0, |u| u.m);
        // Without a position asked for, a tap reads the last walk's rows: the last unit's.
        let lone = pos + launch_u32(WHAT, "positions", taken)?;
        let from = asked.tap_from.unwrap_or(lone);
        let (mut first, mut laid) = (pos, 0);
        for u in units {
            let end = first + launch_u32(WHAT, "positions", u.m)?;
            let to = if u.marked { Some(end) } else { u.folded };
            let mark = match to {
                Some(to) if self.pending.is_none() => self.open_mark(stream, to)?,
                _ => None,
            };
            walk.marks.push(mark);
            let skip = (from.max(first) - first).min(end - first) as usize;
            walk.taps.push((skip, laid));
            laid += u.m - skip;
            first = end;
        }
        Ok(())
    }

    /// Layer `at.l` of a unit, its carried buffers in the arena's place meanwhile, and behind it the copies
    /// its checkpoint takes of the layer's stores. `head` on the unit's last layer alone: its final rows and,
    /// when given one, the head. `ring`: the layer's landed segment, which a unit that routes its own rows
    /// reads; `None` where the walk routes them behind its last.
    fn whole_layer(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        bulk: &mut Bulk38,
        open: &mut Open38,
        at: &At<'_>,
        ring: Option<&RingLayer>,
        head: Option<Option<&mut Head>>,
    ) -> Result<(), GpuError> {
        let stream = gpu.stream();
        let At {
            l,
            k,
            u,
            ids,
            pos,
            alone,
        } = *at;
        if l == 0 {
            self.wr.write(stream, ids, pos)?;
        }
        let walk = open.walk.as_mut().ok_or(NONE)?;
        if self.plans[l].ple.is_some() {
            open.named = self.ple.name_after(&open.named, pos, ids)?;
            let arena = &mut self.wa.ple;
            self.ple.land(stream, &self.k.rows, arena, 0, u.m)?;
            walk.hists.push(open.named.clone());
        }
        if let (Some(d), Some(&(skip, laid))) = (self.draft_taps.as_mut(), walk.taps.get(k)) {
            d.plan_from(u.m, skip, laid)?;
        }
        let rows = WalkRows38 {
            m: u.m,
            pos0: pos as usize,
            dense: dense_rows(pos as usize, u.m, self.ctx)?,
            read: u.read,
            keep: u.keep,
            whole: true,
        };
        let keeps = self.keeps(bulk, l);
        let tail = &mut bulk.tail;
        let mut keep =
            |(row, n): (usize, usize), ids: &DeviceBuffer<u32>| -> Result<(), GpuError> {
                tail.keep(stream, (l, pos + launch_u32(WHAT, "rows", row)?, n), ids)
            };
        let buffer = 1 - final_res(&self.plans);
        let carried = walk.carried.as_mut().ok_or(NONE)?;
        carried.unit(k)?.swap(&mut self.wa, &mut self.wide, buffer);
        let ran = {
            let (mut prog, side) = self.walk_parts(gpu, w, rows);
            let by = match carried.routed(k).filter(|_| !alone) {
                Some((rows, at)) => RouteBy::Walk(rows, at),
                None => {
                    let ring = ring.ok_or_else(|| {
                        GpuError::state(
                            WHAT,
                            "the landed experts of a unit that routes its own rows",
                        )
                    })?;
                    RouteBy::Unit(ring, keeps.then_some(&mut keep as &mut KeepIds<'_>))
                }
            };
            prog.whole_layer(l, side.hsum, by, &mut walk.filled)
                .and_then(|()| {
                    let Some(head) = head else {
                        return Ok(());
                    };
                    if u.read > usize::from(head.is_some()) {
                        prog.finals(head.is_some())?;
                    }
                    match head {
                        Some(h) => prog.head(h),
                        None => Ok(()),
                    }
                })
        };
        carried.unit(k)?.swap(&mut self.wa, &mut self.wide, buffer);
        ran?;
        if l + 1 == self.plans.len() {
            // The head's mix fills the one-expert table for its own rows.
            walk.filled = None;
        }
        match walk.marks.get_mut(k) {
            Some(Some(mark)) => {
                let leaving = open.leaving.as_mut().ok_or(NONE)?;
                self.copy_layer(stream, leaving, mark, l)
            }
            _ => Ok(()),
        }
    }

    /// Whether the pick behind the call reads the ids routed at layer `l`: none of the last one's, which runs
    /// the rows something reads alone.
    fn keeps(&self, bulk: &Bulk38, l: usize) -> bool {
        bulk.asked.is_some_and(|a| a.begins) && l + 1 < self.plans.len()
    }

    /// Behind the last unit of layer `l` of the walk of `rows` rows from `pos`: the experts of all of them,
    /// where the walk's units left theirs to it. Nothing where each unit routed its own.
    fn route_walk(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        bulk: &mut Bulk38,
        open: &mut Open38,
        (l, pos, rows): (usize, u32, usize),
        ring: &RingLayer,
    ) -> Result<(), GpuError> {
        let walk = open.walk.as_mut().ok_or(NONE)?;
        let Some(routed) = walk.carried.as_mut().and_then(Carried38::route) else {
            return Ok(());
        };
        let (keeps, stream) = (self.keeps(bulk, l), gpu.stream());
        let tail = &mut bulk.tail;
        let mut keep =
            |(row, n): (usize, usize), ids: &DeviceBuffer<u32>| -> Result<(), GpuError> {
                tail.keep(stream, (l, pos + launch_u32(WHAT, "rows", row)?, n), ids)
            };
        let of = WalkRows38 {
            m: rows,
            pos0: pos as usize,
            dense: 0,
            read: rows,
            keep: false,
            whole: true,
        };
        let (mut prog, _) = self.walk_parts(gpu, w, of);
        let keep = keeps.then_some(&mut keep as &mut KeepIds<'_>);
        prog.whole_route((l, rows), routed, ring, keep)
    }

    /// The copies `mark` takes of the stores layer `l` writes: into `leaving` on `stream`, behind the layer's
    /// launches of the unit the checkpoint ends and ahead of the next unit's, and from there to the host.
    fn copy_layer(
        &mut self,
        stream: &CudaStream,
        leaving: &mut CopyStage,
        mark: &mut Pending,
        l: usize,
    ) -> Result<(), GpuError> {
        let owners = self.mark_owners()?;
        let lane = self.lane.lane();
        let mut c = super::Copied::of(
            self.geo,
            &mut self.stores,
            &mut self.ple_ring,
            lane,
            None,
            None,
        )?;
        let own = |&(i, _): &(usize, _)| owners.get(i) == Some(&l);
        let (at, stores): (Vec<usize>, Vec<&DeviceBuffer<f32>>) =
            (c.list().into_iter().enumerate().filter(own))
                .map(|(i, store)| (i, &*store))
                .unzip();
        leaving.take(stream, stores, |on, i, copied| {
            self.ckpt.copy(on, mark, at[i], copied)
        })
    }

    /// End the open call that came to `ran`, its launches enqueued: no view of the borrowed room outlives it,
    /// its open checkpoints are given back, and the lent slots' experts are on their way back whatever it
    /// came to. One that failed leaves the stores nowhere ([`Body38::lose`]): a copy's failure can show here
    /// first, behind checkpoints sealed over what its bytes reached.
    fn give_back(
        &mut self,
        gpu: &Gpu,
        bulk: &mut Bulk38,
        ran: Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let Some(Open38 {
            call,
            carry,
            leaving,
            walk,
            ..
        }) = bulk.open.take()
        else {
            return ran;
        };
        let t0 = Instant::now();
        let from = bulk.asked.take().map_or(0, |a| a.from);
        self.close_views();
        let marks = walk.map_or_else(Vec::new, |walk| walk.marks);
        // Ahead of the way back, which fills the room the copies to the host read.
        let mut dropped = leaving.map_or(Ok(()), |stage| stage.end(gpu.stream()));
        for mark in marks.into_iter().flatten() {
            let copy = self.copy_stream(gpu.stream());
            dropped = dropped.and(copy.and_then(|copy| self.ckpt.abandon(&copy, mark)));
        }
        drop(carry);
        let ran = bulk.layers.close(gpu, call, ran).and(dropped);
        bulk.took.back += t0.elapsed();
        if let Err(e) = ran {
            bulk.picks = false;
            self.lose(from)?;
            return Err(e);
        }
        Ok(())
    }

    /// The prompt call's end, `ok` when its units all ran: a loan they left open is one of a call that failed
    /// ([`Body38::give_back`]), which owes no pick either. Nothing of it is the next call's.
    pub(super) fn end_whole(&mut self, gpu: &Gpu, ok: bool) -> Result<(), GpuError> {
        let end = |body: &mut Body38, bulk: &mut Box<Bulk38>| {
            bulk.picks &= ok;
            if bulk.open.is_none() {
                bulk.asked = None;
                return Ok(());
            }
            let cut = GpuError::state(WHAT, "the rest of a long prompt's units");
            body.give_back(gpu, bulk, Err(cut))
        };
        beside(self, |body| &mut body.bulk, end).unwrap_or(Ok(()))
    }

    /// The pick a call that began a sequence as walks of whole layers owes: the card's experts by the rows it
    /// routed ([`crate::host::reseat`]), the lent slots holding theirs again. A move is made that pays back
    /// within [`TOKENS`] tokens. The last layer keeps its experts: it ran the rows something read alone.
    ///
    /// # Errors
    /// The machine's, behind which every layer keeps the set it had: the error is the call's that came for
    /// the experts, which has launched nothing, and the stores stand where the prompt left them.
    fn pick_behind(&mut self) -> Result<(), GpuError> {
        let layers = 0..self.plans.len().saturating_sub(1);
        let stream = Arc::clone(&self.engine);
        let bulk = self.bulk.as_deref_mut().ok_or(NONE)?;
        bulk.tail.close()?;
        let tail = &bulk.tail;
        bulk.did = self.hybrid.reseat(
            &stream,
            (layers, self.geo.experts),
            Policy::Pays { tokens: TOKENS },
            |l, counts| tail.count(&[l], counts),
        )?;
        self.residency_moved()
    }
}
