//! Clause (bk) of the qwen4exp end-to-end gate: a long prompt that reads whole layers
//! (`Body38::arm_bulk`, `BLOOMERY_BULK_PROMPT`), on four loads of the fixture; behind them
//! [`whole_draft38`]'s clause on two more, which draft by the MTP layer.
//!
//! - A load whose card holds every expert says what its ubatches leave of the prompt ([`Stood`]): the id, the
//!   last logits row, every store with the PLE ring, the tapped rows of the last [`WINDOW`] positions as the
//!   sink got them, and every store once more behind a cut back to the checkpoint the prompt passed inside
//!   the call. It arms no walk, by name.
//! - A load with half of the experts on the host, K/V on the card, its copies into memory of the gate's own
//!   ([`Seats::Own`], two segments); its card cannot lend the segments, which an unset lever says on the
//!   load line and a set one refuses by name. Its ubatches are the arm that shares the experts with the
//!   host: layer 0's store, which reads the embeddings alone, holds the walks' bits, and the last logits lie
//!   within [`ARMS_MAX_DLOGIT`] of theirs, the distance of two splits of a token's experts.
//! - A load with a few experts a layer on the host and every K/V plane there, which lends its own experts'
//!   slots for the segment, the carried rows and the K/V planes' card copy.
//! - A load with as few there whose experts make way for the K/V planes (`BLOOMERY_KV_HOST=experts`), its card
//!   at its margin: the call's planes take the top slots of every layer ahead of the loan, which takes those
//!   under them ([`makes_way`]).
//!
//! Each of the second and the third walks the prompt as one walk and as two, its experts routed in one run over
//! a walk's rows, in runs that cross its units' ends and a unit at a time, and every part of [`Stood`] is the
//! first load's bit for bit, from the load's seats and again behind the pick the call makes. On the load that
//! lends, the bytes of every expert in the card's slots are the same before and after; a loan refused for the
//! widest walk runs as two and says so once; a loan that stops at a lender, a copy that fails under the walk and
//! copies that fail once every unit ahead of the checkpoint's has ended each end the call with their own error,
//! a fault of the bytes that never came cleared with it, and lose nothing behind a reset, which the next call
//! needs where a launch ran and not where none did, and no checkpoint of a call that failed is there to cut back
//! to; and with too few experts left on the card the prompt runs as ubatches, names why once, and as walks again
//! when they are back. There too the prompt walks on a second slot, whose neighbour's stores stand still, and
//! the card with no room for a copy of the K/V and the least number of ids the load's own, as two calls,
//! each of them under that number and sent on a walk by what its ubatches would read of the host in place.
//!
//! A call's id comes ahead of the lent slots' way back and of the pick behind the call: the pick is not made
//! when the call returns, and is when the next call has come, the call's own second one, another slot's or a
//! step. The step right behind the id says what it says once the slots are whole again, within
//! [`ARMS_MAX_DLOGIT`]: the seats the picks leave may differ, and a slot's bytes that are not back yet may not.
//!
//! The tapped rows are an attention input's, the point Qwen4-35B's DFlash 2 drafts read; the first load and the
//! one that lends say them once more at the other point, the mean of the streams entering a layer, which
//! Flash-Next's drafts read ([`stream_mean`]).
//!
//! A loan of two segments, the one a load arms by itself, takes a file of more layers: a layer lends the upper
//! half of its slots, so four layers lend two layers' experts at the most and leave nothing for the rows.
//! [`two_segments`] is its clause, on a generated file of eight.
//!
//! [`far`] walks a longer prompt, whose one walk routes more slots at once than 8,192 rows of sixteen: as one
//! walk, as five and as the whole card's ubatches, bit for bit.
//!
//! A card that shares the host's memory arms no walk, by name, and nothing else runs there.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Duration, Instant};

use bloomery_gpu::arch::qwen3moe::{
    BulkArm38, CHECKPOINT_EVERY, Prompt38, Qwen38Model, RouteTap, SplitWalk, Store38Host,
};
use bloomery_gpu::draft_taps::CardTaps;
use bloomery_gpu::host::bulk::{HeldFailure, LoanStep};
use bloomery_gpu::host::bulk_layers::Seats;
use bloomery_gpu::host::served::TierBody as _;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::kv_format::KvQ8;
use bloomery_gpu::qsa;
use bloomery_gpu::{ElasticBody as _, GpuError, KvRoomBody as _};
use bloomery_gpu_gates::tier::{self, Tag, Tier};
use bloomery_gpu_gates::{ARMS_MAX_DLOGIT, GateError, prose_ids, verdict};
use bloomery_levers::{HostCfg, KvHost};
use cuda_core::DeviceBuffer;
use gguf::Split;
use gguf::quant::half_to_f32;
use model::arch::dflash2::FeatureTap;
use model::arch::qwen35moe::place::Experts;
use model::placement::PlanLevers;

use crate::e2e::{rel, same_bits};
use crate::qwen38_open::{Open38, PlanFacts, open_split};

#[path = "whole_draft38.rs"]
mod whole_draft38;

const CLAUSE: &str =
    "(bk) a long prompt reads whole layers: a whole card's bits, the lent slots whole again";
const TWO_CLAUSE: &str = "(bk2) a long prompt reads whole layers two segments ahead, both lent: a whole card's bits, the slots whole again";
const WHAT: &str = "(bk)";

/// The prompt: four ubatches up to the checkpoint, one behind it and a short one.
const IDS: usize = 6_000;
const UB: usize = 1_024;
const CTX: usize = 8_192;
const CHECKPOINT: usize = CHECKPOINT_EVERY as usize;
const _: () = assert!(CHECKPOINT == 4 * UB && IDS > CHECKPOINT + UB && IDS < CTX);
/// The ids the prose gives; the prompt says them again from there.
const PROSE: usize = 3_072;

/// The sequences a load holds: the prompt's, and a neighbour's.
const SLOTS: usize = 2;

/// The most rows of a walk: the prompt as one, and as two.
const WIDE: usize = 8_192;
const NARROW: usize = 4_096;
/// The rows a run of the walks' route takes: a whole walk's, some that end inside a unit, and no more than a
/// ubatch's own route, which each unit then runs for itself.
const WHOLE_RUN: usize = WIDE;
const CROSS_RUN: usize = 2_500;
const UNIT_RUN: usize = UB;
const _: () = assert!(!CROSS_RUN.is_multiple_of(UB) && CROSS_RUN < IDS / 2);
/// The fewest ids a walk: both of two hold as many, and [`SHORT`] ids do not.
const LEAST: usize = 2_500;
const SHORT: usize = 2_400;
const _: () = assert!(IDS >= 2 * LEAST && IDS > NARROW && SHORT < LEAST);

/// A prompt whose walk takes more than 131,072 slots in one run, at the eight a row of Qwen4 and the ten of
/// Flash-Next: 147,456 and 184,320.
const FAR: usize = 18 * UB;
const FAR_CTX: usize = 32_768;
const _: () = assert!(FAR * 8 > 131_072 && FAR < FAR_CTX);

/// Where the second of two calls starts, at a unit's start ahead of the checkpoint. Each call is under the
/// least of the load's own rule with its K/V on the card, two ubatches of 4,096 rows, and over the least
/// where its ubatches read the planes in place: about 1,300 ids at 28 GB/s, a row reading 4.3 MB of one
/// selecting layer's [derived].
const START: usize = 3 * UB;
const _: () = assert!(START < CHECKPOINT && IDS - START < 8_192 && IDS - START >= 2 * UB);

/// The last positions whose tapped rows are asked for: from inside the unit before the last.
const WINDOW: usize = 1_000;
const _: () = assert!(WINDOW <= UB && WINDOW > (IDS - CHECKPOINT) % UB);
/// One more than the taps hold.
const WIDE_WINDOW: usize = UB + 1;

/// The bits of every selecting store's planes before a call, 100.0 as f16: a row read and not written
/// reads this.
const PLANE_FILL: u16 = 0x5640;

/// The card slots a layer's own copies leave out at [`Seats::Own`], as a loan would.
const PAST: usize = 2;
/// The experts left to the host by the load that lends, of the file's: 16 a layer of the fixture's four. A
/// layer lends the upper half of its slots, and one segment takes a layer's 512 [derived: 4 · 248 slots
/// against 512, the rows of [`WIDE`], a run of [`CROSS_RUN`] and the K/V copy].
const FEW: u64 = 64;
/// What staging an expert waits, so the copies come slower than a walk reads them.
const PACE: Duration = Duration::from_micros(200);
/// How long behind the end of the last unit ahead of the checkpoint's a layer's held copies fail, past the
/// launches of the checkpoint's own, and how long that end is waited for.
const LATE: Duration = Duration::from_millis(200);
const LATE_BOUND: Duration = Duration::from_secs(10);

/// Where the model stands behind held copies that failed: at the first position of the unit the checkpoint
/// ends. Every unit's end asks for a failure and that one's alone, of those up to there, reads the fault word
/// first, which waits for the unit's launches and they for the copies. So the failure is found there however
/// late it comes, and no earlier, [`release_late`] holding it until the units ahead have ended: four units of
/// 1,024 rows up to 4,096, the last of them from 3,072 [derived].
const FOUND_AT: usize = CHECKPOINT - UB;

/// What a prompt leaves ([`stood`]).
struct Stood {
    id: u32,
    logits: Vec<f32>,
    stores: Vec<Store38Host>,
    ring: Vec<f32>,
    /// The sink's calls, each one's first position and rows, and the rows.
    calls: Vec<(u32, usize)>,
    taps: Vec<f32>,
    /// The stores behind the cut to [`CHECKPOINT`].
    cut: Vec<Store38Host>,
    cut_ring: Vec<f32>,
    /// The first position of the last ubatch and its rows' routes, a layer each ([`routed`]): the first
    /// load's alone.
    routes: (usize, Vec<Vec<RouteTap>>),
}

/// How far `ours` lies from `want`: the values of other bits, the largest distance and the relative one.
fn apart(ours: &[f32], want: &[f32]) -> String {
    if ours.len() != want.len() {
        return format!("{} values for {}", ours.len(), want.len());
    }
    let pairs = || ours.iter().zip(want);
    let bits = pairs().filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    let far = pairs().map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    format!(
        "{bits} of {} values, at most {far:.1e}, {:.1e} relative",
        want.len(),
        rel(ours, want)
    )
}

/// The values of a store, by plane; a selecting store's planes are f16 ([`Load::args`]).
fn planes(store: &Store38Host) -> Vec<(&'static str, Vec<f32>)> {
    let half = |p: &[u16]| p.iter().map(|&b| half_to_f32(b)).collect();
    match store {
        Store38Host::Rec { state, ring, carry } => vec![
            ("state", state.clone()),
            ("ring", ring.clone()),
            ("carry", carry.clone()),
        ],
        Store38Host::Qsa { k, v, ring, pooled } => vec![
            ("k", half(k)),
            ("v", half(v)),
            ("ring", half(ring)),
            ("pooled", half(pooled)),
        ],
    }
}

/// The layers of `ours` whose store holds other bits than `want`'s, with each such plane's distance.
fn layers_apart(ours: &[Store38Host], want: &[Store38Host]) -> Vec<String> {
    (0..ours.len().max(want.len()))
        .filter_map(|l| match (ours.get(l), want.get(l)) {
            (Some(a), Some(b)) if a.same_bits(b) => None,
            (Some(a), Some(b)) => {
                let far: Vec<String> = (planes(a).iter().zip(&planes(b)))
                    .filter(|((_, x), (_, y))| !same_bits(x, y))
                    .map(|((name, x), (_, y))| format!("{name} {}", apart(x, y)))
                    .collect();
                Some(format!("{l} ({})", far.join("; ")))
            }
            _ => Some(format!("{l} (on one side alone)")),
        })
        .collect()
}

impl Stood {
    /// What the tapped rows say of where they part from `want`'s, a tapped layer each: the rows apart at its
    /// attention input, their distance, the first one's position, and the experts the layer before it took
    /// for the first of them whose route `want` holds.
    fn rows_apart(&self, want: &Stood) -> Vec<String> {
        let rows: usize = want.calls.iter().map(|&(_, n)| n).sum();
        let from = want.calls.first().map_or(0, |&(first, _)| first as usize);
        let tapped = [1, want.stores.len().saturating_sub(1)];
        let d = want.taps.len() / (rows * tapped.len()).max(1);
        if d == 0 || self.taps.len() != want.taps.len() {
            return vec![apart(&self.taps, &want.taps)];
        }
        let input = |taps: &[f32], k: usize| -> Vec<f32> {
            (taps.chunks_exact(d).skip(k).step_by(tapped.len()))
                .flatten()
                .copied()
                .collect()
        };
        (tapped.iter().enumerate())
            .filter_map(|(k, &l)| {
                let (a, b) = (input(&self.taps, k), input(&want.taps, k));
                let off: Vec<usize> = (a.chunks_exact(d).zip(b.chunks_exact(d)).enumerate())
                    .filter(|(_, (x, y))| !same_bits(x, y))
                    .map(|(r, _)| from + r)
                    .collect();
                let first = off.first()?;
                let (start, routes) = &want.routes;
                let took = off.iter().find_map(|&pos| {
                    let route = routes.get(pos.checked_sub(*start)?)?.get(l - 1)?;
                    Some(format!("position {pos} took experts {:?}", route.ids))
                });
                Some(format!(
                    "layer {l}'s input: {} of {rows} rows, the first at position {first}; {}; of layer {} {}",
                    off.len(),
                    apart(&a, &b),
                    l - 1,
                    took.unwrap_or_else(|| "no route of them is held".to_owned())
                ))
            })
            .collect()
    }

    /// The parts that differ from `want`'s, each with its distance.
    fn parted(&self, want: &Stood) -> Vec<String> {
        let mut parts = Vec::new();
        if self.id != want.id {
            parts.push(format!("id {} for {}", self.id, want.id));
        }
        if !same_bits(&self.logits, &want.logits) {
            parts.push(format!(
                "last logits: {}",
                apart(&self.logits, &want.logits)
            ));
        }
        for (what, layers) in [
            ("stores", layers_apart(&self.stores, &want.stores)),
            (
                "stores at the checkpoint",
                layers_apart(&self.cut, &want.cut),
            ),
        ] {
            if !layers.is_empty() {
                parts.push(format!("{what} of layers {}", layers.join(", ")));
            }
        }
        for (what, ours, theirs) in [
            ("PLE ring", &self.ring, &want.ring),
            ("PLE ring at the checkpoint", &self.cut_ring, &want.cut_ring),
        ] {
            if !same_bits(ours, theirs) {
                parts.push(format!("{what}: {}", apart(ours, theirs)));
            }
        }
        if self.calls != want.calls {
            parts.push(format!("sink calls {:?} for {:?}", self.calls, want.calls));
        }
        if !same_bits(&self.taps, &want.taps) {
            let rows = self.rows_apart(want);
            parts.push(format!("tapped rows: {}", rows.join("; ")));
        }
        parts
    }
}

/// A reset model, every selecting store's planes at [`PLANE_FILL`]. The reset makes the pick a prompt before
/// it owed, whose record is no later call's.
fn fresh(m: &mut Qwen38Model) -> Result<(), GateError> {
    m.reset()?;
    let (gpu, _, body) = m.body_parts(WHAT)?;
    body.take_bulk_reseat();
    body.fill_planes(gpu, PLANE_FILL)?;
    Ok(())
}

/// The stores and the PLE ring, read back.
fn stores(m: &mut Qwen38Model) -> Result<(Vec<Store38Host>, Vec<f32>), GateError> {
    let (gpu, _, body) = m.body_parts(WHAT)?;
    Ok(body.stores_host(gpu)?)
}

/// [`stood_from`] of one call.
fn stood(m: &mut Qwen38Model, ids: &[u32], window: usize) -> Result<Stood, GateError> {
    stood_from(m, ids, (0, window))
}

/// `ids` from [`fresh`], those from `from` on as one call of ubatches and the others as one before it, the
/// last `window` positions' tapped rows copied on the card; then the cut back to the checkpoint inside the
/// last call, carried out: a cut waits for the next call, and saving the state is one that runs no row.
fn stood_from(
    m: &mut Qwen38Model,
    ids: &[u32],
    (from, window): (usize, usize),
) -> Result<Stood, GateError> {
    fresh(m)?;
    if from > 0 {
        m.prompt38(&ids[..from], Prompt38::Gemm)?;
    }
    let width = m.draft_tap_width();
    let to = m.body_parts(WHAT)?.0.context().new_stream()?;
    let mut laid = DeviceBuffer::<u32>::zeroed(&to, UB * width)?;
    let (mut calls, mut taps) = (Vec::new(), Vec::new());
    let id = m.prefill_tapped_on_card(
        &ids[from..],
        Prompt38::Gemm,
        window,
        &mut |first: u32, rows: CardTaps<'_>| {
            let (n, _) = rows.shape();
            rows.lay(&to, &mut laid)?;
            calls.push((first, n));
            let got = laid.to_host_vec(&to)?;
            taps.extend(got[..n * width].iter().map(|&v| f32::from_bits(v)));
            Ok(())
        },
    )?;
    let logits = m.logits()?;
    let (all, ring) = stores(m)?;
    m.rollback(u32::try_from(CHECKPOINT)?)?;
    m.seq_save()?;
    let (cut, cut_ring) = stores(m)?;
    Ok(Stood {
        id,
        logits,
        stores: all,
        ring,
        calls,
        taps,
        cut,
        cut_ring,
        routes: (0, Vec::new()),
    })
}

/// [`stood`] with the routes of its last ubatch, whose rows are all tapped: on a load that walks ubatches.
fn routed(m: &mut Qwen38Model, ids: &[u32], window: usize) -> Result<Stood, GateError> {
    let (gpu, _, body) = m.body_parts(WHAT)?;
    body.set_ubatch_route_taps(gpu, UB)?;
    let mut got = stood(m, ids, window)?;
    let &(first, n) = (got.calls.last()).ok_or_else(|| format!("{WHAT} no tapped row"))?;
    let (gpu, _, body) = m.body_parts(WHAT)?;
    let first = first as usize;
    got.routes = (first, body.ubatch_route_taps(gpu, first, n)?);
    body.set_ubatch_route_taps(gpu, 0)?;
    Ok(got)
}

const NO_ERROR: &str = "no error, id ";

/// The text of the error `ran` ended in, or the id it came to.
fn said(ran: Result<u32, GpuError>) -> String {
    ran.map_or_else(|e| e.to_string(), |id| format!("{NO_ERROR}{id}"))
}

/// The values a load of the clause is made from, its experts on the card.
struct Load<'a> {
    path: &'a Path,
    ctx: usize,
    host: HostCfg,
    levers: PlanLevers,
    kv_host: KvHost,
    slots: usize,
    /// The MTP draft the load drafts by; its target is tapped for no other.
    mtp: Option<&'a Split>,
}

impl<'a> Load<'a> {
    /// The load of the file at `path` that leaves the plan its own budget, its K/V on the card.
    fn whole(path: &'a Path, host: HostCfg) -> Load<'a> {
        Load {
            path,
            ctx: CTX,
            host,
            levers: PlanLevers::default(),
            kv_host: KvHost::Off,
            slots: SLOTS,
            mtp: None,
        }
    }

    /// This load with `off` experts or more on the host, of `whole`'s on the card, its K/V where `kv_host` says;
    /// and its residency.
    fn leaving(
        &self,
        whole: &PlanFacts,
        (off, kv_host): (u64, KvHost),
    ) -> Result<(Load<'a>, PlanFacts), GateError> {
        let load = Load {
            levers: PlanLevers {
                kv_host,
                ..PlanLevers::default()
            },
            kv_host,
            ..*self
        };
        let (levers, facts) = budget_for(&load, whole, off)?;
        Ok((Load { levers, ..load }, facts))
    }

    fn args(&self, experts: Experts, residency: Residency) -> Result<Open38<'_>, GateError> {
        Ok(Open38 {
            card: tier::card(crate::gate_card::card)?,
            ctx: self.ctx,
            ub: UB,
            experts,
            slots: self.slots,
            plan_levers: &self.levers,
            host: self.host,
            room: None,
            residency,
            kv: KvQ8::F16,
            kv_host: self.kv_host,
            mtp: self.mtp,
        })
    }

    fn facts(&self, experts: Experts) -> Result<PlanFacts, GateError> {
        let planned = self
            .args(experts, Residency::Off)?
            .plan(open_split(self.path)?)?;
        Ok(planned.facts().clone())
    }

    /// The model, one unit a walk of ubatches, with checkpoints, and where no MTP draft reads it taps at the
    /// second layer's and the last layer's attention input.
    fn open(&self, residency: Residency) -> Result<Qwen38Model, GateError> {
        let t = Instant::now();
        let planned = self
            .args(Experts::Card, residency)?
            .plan(open_split(self.path)?)?;
        let plan = planned.facts().clone();
        let mut m = planned.open()?.model;
        m.add_slots(self.slots)?;
        let body = m.body_parts(WHAT)?.2;
        body.set_split_walk(SplitWalk::Off)?;
        body.set_checkpoints(true);
        if self.mtp.is_none() {
            tap_at(&mut m, FeatureTap::AttnInput, plan.n_l.len())?;
        }
        println!(
            "{WHAT} load drafts={} card_experts={} host_experts={} kv_host={:?} {residency:?} in {:.1} s (runtime \
             value)",
            self.mtp.is_some(),
            plan.card_experts,
            plan.host_experts,
            self.kv_host,
            t.elapsed().as_secs_f64()
        );
        Ok(m)
    }

    /// The residency of a plan whose layers hold `n_l` card experts: a quarter of the smallest card layer
    /// pinned, which the shrunk card still holds, one spare a layer.
    fn residency(n_l: &[u64]) -> Result<Residency, GateError> {
        let held = n_l.iter().copied().filter(|&n| n > 0).min().unwrap_or(0);
        let pinned = usize::try_from(held)? / 4;
        if pinned == 0 {
            return Err(format!("{WHAT} no layer holds four card experts: {n_l:?}").into());
        }
        Ok(Residency::mid(pinned, 1))
    }
}

/// The rows entering the second and the last of `layers` layers tapped at `point`.
fn tap_at(m: &mut Qwen38Model, point: FeatureTap, layers: usize) -> Result<(), GateError> {
    m.set_draft_tap_point(Some(point))?;
    m.set_draft_taps(&[1, layers - 1])?;
    Ok(())
}

/// The most experts on the card under a budget that leaves `off` of them or more to the host, as `load` is
/// planned: the budget walks down from the whole plan's bytes, eight experts a time.
fn budget_for(
    load: &Load<'_>,
    whole: &PlanFacts,
    off: u64,
) -> Result<(PlanLevers, PlanFacts), GateError> {
    let bare = load.facts(Experts::Host)?;
    let one = whole.card_bytes.saturating_sub(bare.card_bytes) / whole.card_experts.max(1);
    for less in (off..whole.card_experts).step_by(8) {
        let levers = PlanLevers {
            card_budget_bytes: Some(whole.card_bytes - one * less).into(),
            ..load.levers.clone()
        };
        let facts = Load {
            levers: levers.clone(),
            ..*load
        }
        .facts(Experts::Card)?;
        if facts.host_experts >= off && facts.n_l.iter().all(|&n| n > 0) {
            return Ok((levers, facts));
        }
    }
    Err(format!(
        "{WHAT} no budget leaves {off} experts to the host and some of every layer on the card"
    )
    .into())
}

/// One way a load walks the prompt: where the copies land, in how many segments, the fewest ids and the most
/// rows of a walk, and the walks the prompt takes then.
struct Case {
    name: &'static str,
    seats: Seats,
    segments: usize,
    least: Option<usize>,
    most: usize,
    walks: usize,
    route: usize,
}

impl Case {
    /// The load's walks made so, refused where its line says other runs of the route.
    fn arm(&self, m: &mut Qwen38Model) -> Result<(), GateError> {
        let mut arm = BulkArm38 {
            seats: self.seats,
            segments: self.segments,
            least: self.least,
            most: Some(self.most),
            route: self.route,
            ..BulkArm38::lent()
        };
        (arm.lane.fill_threads, arm.lane.pace) = (1, PACE);
        let (gpu, w, body) = m.body_parts(WHAT)?;
        let words = body.arm_bulk_at(gpu, w, arm)?;
        println!("{WHAT} {}: {words}", self.name);
        let runs = match self.route {
            UNIT_RUN => "route_rows=own ".to_owned(),
            rows => format!("route_rows={rows} "),
        };
        if !words.contains(&runs) {
            return Err(format!("{WHAT} {}: the line wants {runs:?}", self.name).into());
        }
        Ok(())
    }

    /// [`Case::holds_from`] of one call.
    fn holds(
        m: &mut Qwen38Model,
        what: &str,
        held: (&[u32], &Stood),
        counts: (usize, u64),
    ) -> Result<bool, GateError> {
        Self::holds_from(m, what, held, counts, 0)
    }

    /// The prompt from a reset model, its last call from `from` on: what parts it from `want` and from
    /// `walks` walks, each of which copies `off_card` experts at the least.
    fn holds_from(
        m: &mut Qwen38Model,
        what: &str,
        (ids, want): (&[u32], &Stood),
        (walks, off_card): (usize, u64),
        from: usize,
    ) -> Result<bool, GateError> {
        let got = stood_from(m, ids, (from, WINDOW)).map_err(|e| format!("{WHAT} {what}: {e}"))?;
        let parts = got.parted(want);
        let body = m.body_parts(WHAT)?.2;
        let (took, went) = (body.take_bulk().unwrap_or_default(), body.bulk_went());
        // The first call's pick is the second one's to make; a lone call's is still owed.
        let made = body.take_bulk_reseat().is_some();
        body.residency_ready()?;
        let picked = made || body.take_bulk_reseat().is_some();
        let ok = parts.is_empty()
            && (took.ids, took.walks) == (IDS, walks)
            && took.lane.experts >= off_card * walks as u64
            && picked
            && made == (from > 0)
            && went.is_none();
        println!(
            "{WHAT} {what}: {} ids in {} walks of whole layers (want {IDS} in {walks}), {} experts copied (at \
             least {off_card} a walk), a pick behind them: {picked}, made by the call's end: {made}, said \
             {went:?}; apart from the whole card's ubatches: {parts:?} {}",
            took.ids,
            took.walks,
            took.lane.experts,
            verdict(ok)
        );
        Ok(ok)
    }

    /// [`Case::holds`] from the load's own seats, then behind the pick it made; and a prompt under the least
    /// that walks no layer whole.
    fn run(
        &self,
        m: &mut Qwen38Model,
        held: (&[u32], &Stood),
        off_card: u64,
    ) -> Result<bool, GateError> {
        self.arm(m)?;
        m.reset()?;
        m.residency_reset()?;
        let counts = (self.walks, off_card);
        let first = Self::holds(m, &format!("{}, the load's seats", self.name), held, counts)?;
        // The pick moved experts, none of them off the card's count.
        let again = Self::holds(m, &format!("{}, behind the pick", self.name), held, counts)?;
        fresh(m)?;
        m.prompt38(&held.0[..SHORT], Prompt38::Gemm)?;
        let body = m.body_parts(WHAT)?.2;
        let (idle, went) = (body.take_bulk().is_none(), body.bulk_went());
        let short = idle && went.is_none();
        println!(
            "{WHAT} {}: {SHORT} ids, under the least of {LEAST}, walk no layer whole: {idle}, said {went:?} {}",
            self.name,
            verdict(short)
        );
        Ok(first && again && short)
    }
}

/// The load of half the experts: the refusals of a card that lends too little, the ubatches' distance, and
/// the walks over the gate's own memory.
fn halves(m: &mut Qwen38Model, held: (&[u32], &Stood), off_card: u64) -> Result<bool, GateError> {
    let (ids, want) = held;
    let (gpu, w, body) = m.body_parts(WHAT)?;
    let unset = body.arm_bulk(gpu, w, (None, [None; 2]))?;
    let on = body
        .arm_bulk(gpu, w, (Some(true), [None; 2]))
        .err()
        .map_or_else(|| "accepted".to_owned(), |e| e.to_string());
    let short = "a long prompt borrows";
    let mut ok = unset.starts_with("bulk_prompt=off (")
        && unset.contains(short)
        && on.contains("BLOOMERY_BULK_PROMPT=on: ")
        && on.contains(short);
    println!(
        "{WHAT} a card that lends too little says {unset:?}, and refuses `on`: {on} {}",
        verdict(ok)
    );
    let off = stood(m, ids, WINDOW)?;
    let idle = m.body_parts(WHAT)?.2.take_bulk().is_none();
    let first =
        matches!((off.stores.first(), want.stores.first()), (Some(a), Some(b)) if a.same_bits(b));
    let far = (off.logits.iter().zip(&want.logits))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let shares = !off.parted(want).is_empty();
    let near = idle && first && shares && far.is_finite() && far <= ARMS_MAX_DLOGIT;
    println!(
        "{WHAT} the ubatches that share the experts with the host: layer 0's store the walks' bits: {first}; \
         the last logits {far:.3e} apart (at most {ARMS_MAX_DLOGIT}), {:.3e} relative; other bits somewhere: \
         {shares} {}",
        rel(&off.logits, &want.logits),
        verdict(near)
    );
    ok &= near;
    for (name, most, walks, route) in [
        ("own room, one walk", WIDE, 1, WHOLE_RUN),
        ("own room, two walks", NARROW, 2, CROSS_RUN),
        ("own room, one walk routed by units", WIDE, 1, UNIT_RUN),
    ] {
        let case = Case {
            name,
            seats: Seats::Own { past: PAST },
            segments: 2,
            least: Some(LEAST),
            most,
            walks,
            route,
        };
        ok &= case.run(m, held, off_card)?;
    }
    Ok(ok)
}

/// The experts in the card's slots, each by its slot's bytes, from the load's own seats.
fn slots(m: &mut Qwen38Model) -> Result<BTreeMap<(usize, u32), u64>, GateError> {
    m.reset()?;
    m.residency_reset()?;
    let (gpu, _, body) = m.body_parts(WHAT)?;
    Ok(body.card_digests(gpu)?)
}

/// Whether every slot holds the bytes `before` names.
fn returned(
    m: &mut Qwen38Model,
    before: &BTreeMap<(usize, u32), u64>,
    what: &str,
) -> Result<bool, GateError> {
    let now = slots(m)?;
    let moved = (before.iter())
        .filter(|&(at, digest)| now.get(at) != Some(digest))
        .count();
    let ok = moved == 0 && now.len() == before.len() && !before.is_empty();
    println!(
        "{WHAT} {what}: {moved} of {} experts are not in their slots, {} there {}",
        before.len(),
        now.len(),
        verdict(ok)
    );
    Ok(ok)
}

/// Let `held`'s copies fail [`LATE`] after the units ahead of [`FOUND_AT`] have ended; after [`LATE_BOUND`]
/// where they do not.
fn release_late(held: &HeldFailure) {
    let t0 = Instant::now();
    while held.ended() < FOUND_AT / UB && t0.elapsed() < LATE_BOUND {
        std::thread::sleep(Duration::from_millis(1));
    }
    std::thread::sleep(LATE);
    held.release();
}

/// How a call of the load that lends is made to fail, and what its error names.
#[derive(Clone, Copy, Debug)]
enum Fails {
    /// The loan, at its second lender: ahead of the call's first launch, so the next call runs.
    Lender,
    /// The first copy the walk waits for.
    First,
    /// Every copy of the walk's last layer, behind the units ahead of the checkpoint's ([`FOUND_AT`]).
    Last,
}

impl Fails {
    fn names(self) -> &'static str {
        match self {
            Fails::Lender => "lender 1: the planted failure",
            Fails::First => "planted failure)",
            Fails::Last => "planted failure, held)",
        }
    }

    /// What the cut back to the checkpoint inside the failed call says: that the model stands ahead of it.
    /// PIN(2027-01-01): [`Fails::Last`] said "the stores stand nowhere", the words for a model past the
    /// checkpoint, while the failure was first asked for at the call's end; a unit's end asks now.
    fn back(self) -> String {
        let at = match self {
            Fails::Lender | Fails::First => 0,
            Fails::Last => FOUND_AT,
        };
        format!("back to position {CHECKPOINT} from {at}")
    }

    /// The prompt failing so: its error, and whether the failure was planted.
    fn prompt(self, m: &mut Qwen38Model, ids: &[u32]) -> Result<(String, bool), GateError> {
        fresh(m)?;
        let body = m.body_parts(WHAT)?.2;
        let planted = match self {
            Fails::Lender => body.fail_next_loan(LoanStep::Open, 1),
            Fails::First => body.fail_next_bulk_copy(false),
            Fails::Last => {
                let late = (body.hold_bulk_failures())
                    .ok_or_else(|| format!("{WHAT} no walks to fail a copy of"))?;
                let ran = std::thread::scope(|s| {
                    s.spawn(|| release_late(&late));
                    m.prompt38(ids, Prompt38::Gemm)
                });
                return Ok((said(ran), true));
            }
        };
        Ok((said(m.prompt38(ids, Prompt38::Gemm)), planted))
    }
}

/// The walks of one segment in the card's own slots, `most` rows at the most each.
fn lent(name: &'static str, most: usize, walks: usize) -> Case {
    Case {
        name,
        seats: Seats::Lent,
        segments: 1,
        least: Some(LEAST),
        most,
        walks,
        route: CROSS_RUN,
    }
}

/// The load that lends its slots: the walks, the slots' bytes behind them, and what a loan or a copy that
/// fails, and a card with too few experts left, come to.
fn lends(m: &mut Qwen38Model, held: (&[u32], &Stood), off_card: u64) -> Result<bool, GateError> {
    let (ids, want) = held;
    let two = lent("lent room, two walks", NARROW, 2);
    let one = lent("lent room, one walk", WIDE, 1);
    one.arm(m)?;
    let before = slots(m)?;
    let mut ok = two.run(m, held, off_card)?;
    ok &= one.run(m, held, off_card)?;
    ok &= returned(m, &before, "behind the walks")?;

    let planted = m.body_parts(WHAT)?.2.fail_next_loan(LoanStep::Fit, 0);
    let got = stood(m, ids, WINDOW)?;
    let body = m.body_parts(WHAT)?.2;
    let (took, went) = (body.take_bulk().unwrap_or_default(), body.bulk_went());
    let once = body.bulk_went().is_none();
    let parts = got.parted(want);
    let words = went.as_deref().unwrap_or_default();
    let narrow = planted
        && parts.is_empty()
        && took.walks == 2
        && words.contains("rows at a time, the experts of 2500 at once")
        && words.contains("map into no span")
        && once;
    println!(
        "{WHAT} a card that maps no span for the one walk: {} walks (want 2), apart {parts:?}, says {went:?}, \
         once: {once} {}",
        took.walks,
        verdict(narrow)
    );
    ok &= narrow;

    for fails in [Fails::Lender, Fails::First, Fails::Last] {
        let (error, planted) = fails.prompt(m, ids)?;
        let back = said(m.rollback(u32::try_from(CHECKPOINT)?).map(|()| 0));
        let points = m.body(WHAT)?.checkpoints().positions();
        let gone = back.ends_with(&fails.back()) && points.is_empty();
        println!(
            "{WHAT} {fails:?} fails: a cut back to {CHECKPOINT}: {back}; checkpoints left {points:?} {}",
            verdict(gone)
        );
        ok &= gone;
        let next = said(m.prompt38(&ids[..SHORT], Prompt38::Gemm));
        let poison = m.poisoned();
        m.body_parts(WHAT)?.2.take_bulk();
        let goes_on = match fails {
            Fails::Lender => next.starts_with(NO_ERROR),
            Fails::First | Fails::Last => next.contains("reset"),
        };
        let named = planted && error.contains(fails.names()) && goes_on && poison.is_none();
        println!(
            "{WHAT} {fails:?} fails: {error}; the next call: {next}; poisoned by {poison:?} {}",
            verdict(named)
        );
        ok &= named;
        ok &= Case::holds(
            m,
            &format!("behind {fails:?} and a reset"),
            held,
            (1, off_card),
        )?;
        ok &= returned(m, &before, &format!("behind {fails:?}"))?;
    }

    // Too few experts left on the card: every layer gives back what it can.
    let body = m.body_parts(WHAT)?.2;
    let (layers, slot) =
        (body.expert_quantum()).ok_or_else(|| format!("{WHAT} no machine to shrink"))?;
    // Three fifths of them, so that what is left lends less than one segment.
    let freed = body.free_expert_bytes(before.len() as u64 * 3 / 5 * slot)?;
    let most = before.len() as u64 / layers.max(1);
    let gone = stood(m, ids, WINDOW)?;
    let body = m.body_parts(WHAT)?.2;
    let (idle, went) = (body.take_bulk().is_none(), body.bulk_went());
    let once = body.bulk_went().is_none();
    let words = went.as_deref().unwrap_or_default();
    let far = (gone.logits.iter().zip(&want.logits))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let shared = idle
        && once
        && words.contains("long prompts share the experts with the host")
        && words.contains("a long prompt borrows")
        && far <= ARMS_MAX_DLOGIT;
    println!(
        "{WHAT} {} of {most} slots a layer given back: ubatches: {idle}, the last logits {far:.3e} apart, says \
         {went:?}, once: {once} {}",
        freed.slots,
        verdict(shared)
    );
    ok &= shared;
    let body = m.body_parts(WHAT)?.2;
    let filled = body.fill_expert_bytes(freed.bytes)?;
    body.seed_filled()?;
    let whole = filled.slots == freed.slots;
    println!(
        "{WHAT} {} slots a layer back (want {}) {}",
        filled.slots,
        freed.slots,
        verdict(whole)
    );
    ok &= whole;
    ok &= Case::holds(m, "the slots back", held, (1, off_card))?;
    ok &= returned(m, &before, "behind the slots' way back")?;

    // Why a call runs otherwise is said once until one walks as wide as it can again, as the last one did.
    let wide = stood(m, ids, WIDE_WINDOW)?;
    let body = m.body_parts(WHAT)?.2;
    let (idle, went) = (body.take_bulk().is_none(), body.bulk_went());
    let words = went.as_deref().unwrap_or_default();
    let taps = idle
        && wide.taps.len() == WIDE_WINDOW * m.draft_tap_width()
        && words.contains("the draft reads");
    println!(
        "{WHAT} {WIDE_WINDOW} tapped rows, one past the taps': ubatches: {idle}, {} values, says {went:?} {}",
        wide.taps.len(),
        verdict(taps)
    );
    ok &= taps;

    ok &= neighbour(m, held, off_card)?;

    // The load's own least, two calls of fewer ids, and no room for a copy of the K/V past the loan's.
    let own = Case {
        name: "lent room, the load's own least",
        seats: Seats::Lent,
        segments: 1,
        least: None,
        most: WIDE,
        walks: 2,
        route: CROSS_RUN,
    };
    own.arm(m)?;
    m.reset()?;
    m.body_parts(WHAT)?.2.shut_kv_stage();
    let what = format!("two calls, the second from {START}");
    ok &= Case::holds_from(m, &what, held, (own.walks, off_card), START)?;
    ok &= returned(m, &before, "behind the two calls")?;
    ok &= next_step(m, ids)?;
    Ok(ok)
}

/// Key/value heads of a selecting store. An f16 plane holds one head's [`CTX`] rows behind the other's.
const KV_HEADS: usize = 2;

/// Whether two stores hold the same bits: a selecting store's K/V those of the prompt's rows alone, in each
/// head's part of the plane, its pooled keys those of the prompt's pools, one behind the other, and its key
/// ring whole. What lies past the rows and the pools is what the pages held.
fn same_rows(ours: &Store38Host, want: &Store38Host) -> bool {
    let Store38Host::Qsa { k, v, ring, pooled } = ours else {
        return ours.same_bits(want);
    };
    let Store38Host::Qsa {
        k: wk,
        v: wv,
        ring: wring,
        pooled: wpooled,
    } = want
    else {
        return false;
    };
    let pools = pooled.len() / (CTX / qsa::POOL) * (IDS / qsa::POOL);
    if pools == 0
        || pooled.len() != wpooled.len()
        || pooled[..pools] != wpooled[..pools]
        || ring != wring
    {
        return false;
    }
    [(k, wk), (v, wv)].into_iter().all(|(a, b)| {
        let head = a.len() / KV_HEADS;
        let rows = head / CTX * IDS;
        rows > 0
            && a.len() == b.len()
            && (a.chunks_exact(head).zip(b.chunks_exact(head))).all(|(a, b)| a[..rows] == b[..rows])
    })
}

/// The load whose experts make way for the planes, its card left nothing past its margin: a call as one walk,
/// whose planes ask the experts for their pages before the loan asks for its slots, then the call again in the
/// room they lent. Each leaves the first load's id, last logits and rows ([`same_rows`]); the first puts no
/// plane on the host, the second takes no slot more; and behind them each layer lacks the slots given up and
/// no other, every expert on the card its own bytes. The planes are not filled ahead of the call
/// ([`fresh`]): that backs every page, on the host where the card is at its margin.
///
/// Mutants: `SwapMachine::standing_slots` counting the slots withdrawn, whose pages the loan then asks of
/// stacks that gave them back; `take_yield_first` asking nothing, which puts the planes on the host.
fn makes_way(
    m: &mut Qwen38Model,
    (ids, want): (&[u32], &Stood),
    off_card: u64,
) -> Result<bool, GateError> {
    let one = lent("the experts make way, one walk", WIDE, 1);
    one.arm(m)?;
    let before = slots(m)?;
    // A reset keeps the pages its sequence reached; the one behind it, of none, gives them back.
    m.reset()?;
    let (gpu, _, body) = m.body_parts(WHAT)?;
    let gives = (body.fit_yield()?).ok_or_else(|| format!("{WHAT} no expert makes way"))?;
    let spare = body
        .card_free(gives.keep)?
        .saturating_sub(gives.keep.margin);
    let pages = usize::try_from(spare / gives.page * gives.page)?;
    let _held = DeviceBuffer::<u32>::zeroed(gpu.stream(), pages / 4)?;
    let (mut ok, mut lent) = (true, 0);
    for call in ["the planes' pages asked", "in the room lent"] {
        m.reset()?;
        let id = m.prompt38(ids, Prompt38::Gemm)?;
        let logits = m.logits()?;
        let body = m.body_parts(WHAT)?.2;
        let (took, went) = (body.take_bulk().unwrap_or_default(), body.bulk_went());
        let (hosted, now) = (body.kv_planes_room().1, body.kv_lent().bytes());
        let room = if lent == 0 {
            now > 0 && hosted == 0
        } else {
            now == lent
        };
        lent = now;
        let (ours, _) = stores(m)?;
        let said = (id == want.id, same_bits(&logits, &want.logits));
        let rows = ours.len() == want.stores.len()
            && ours.iter().zip(&want.stores).all(|(a, b)| same_rows(a, b));
        let same = said.0 && said.1 && rows;
        let walked = (took.ids, took.walks) == (IDS, one.walks)
            && took.lane.experts >= off_card
            && went.is_none();
        println!(
            "{WHAT} {}, {call}: {} ids in {} walks (want {IDS} in {}), {lent} B lent the planes, {hosted} B \
             of them on the host {room}, said {went:?}; the whole card's id {}, logits {}, rows {rows} {}",
            one.name,
            took.ids,
            took.walks,
            one.walks,
            said.0,
            said.1,
            verdict(walked && room && same)
        );
        ok &= walked && room && same;
    }
    let now = slots(m)?;
    let body = m.body_parts(WHAT)?.2;
    let layers = body.expert_quantum().map_or(0, |(layers, _)| layers) as usize;
    let gone = body.withdrawn_slots() * layers;
    let own = now
        .iter()
        .all(|(at, digest)| before.get(at) == Some(digest));
    let left = gone > 0 && own && now.len() + gone == before.len();
    println!(
        "{WHAT} {}: {gone} slots given up, {} of {} experts left on the card, each its own bytes: {own} {}",
        one.name,
        now.len(),
        before.len(),
        verdict(left)
    );
    Ok(ok && left)
}

/// The walk of the prompt on a second slot while the first holds another: the first load's bits there, and
/// the first slot's stores as they were.
fn neighbour(
    m: &mut Qwen38Model,
    held: (&[u32], &Stood),
    off_card: u64,
) -> Result<bool, GateError> {
    fresh(m)?;
    let mut other = held.0.to_vec();
    other.rotate_left(WINDOW);
    m.prompt38(&other, Prompt38::Gemm)?;
    let (stood, ring) = stores(m)?;
    let body = m.body_parts(WHAT)?.2;
    let walked = body.take_bulk().is_some() && body.take_bulk_reseat().is_none();
    m.select_slot(1)?;
    m.reset()?;
    let picked = m.body_parts(WHAT)?.2.take_bulk_reseat().is_some();
    let mut ok = Case::holds(m, "a second slot", held, (1, off_card))?;
    m.reset()?;
    m.select_slot(0)?;
    let (now, now_ring) = stores(m)?;
    let still = now.len() == stood.len()
        && (now.iter().zip(&stood)).all(|(a, b)| a.same_bits(b))
        && same_bits(&now_ring, &ring);
    println!(
        "{WHAT} the first slot behind the second's walk: its own walked and left its pick: {walked}, which the \
         second slot's first call made: {picked}, its stores stand still: {still} {}",
        verdict(walked && picked && still)
    );
    ok &= walked && picked && still;
    Ok(ok)
}

/// The step behind the prompt's id, once the lent slots are whole again and then at once.
fn next_step(m: &mut Qwen38Model, ids: &[u32]) -> Result<bool, GateError> {
    let mut said = Vec::new();
    for whole in [true, false] {
        fresh(m)?;
        m.residency_reset()?;
        let id = m.prompt38(ids, Prompt38::Gemm)?;
        let body = m.body_parts(WHAT)?.2;
        let owed = body.take_bulk().is_some() && body.take_bulk_reseat().is_none();
        if whole {
            body.residency_ready()?;
        }
        m.step(&[id])?;
        let picked = m.body_parts(WHAT)?.2.take_bulk_reseat().is_some();
        said.push((id, owed && picked, m.logits()?));
    }
    let [(id, a, settled), (again, b, at_once)] = said.as_slice() else {
        return Err(format!("{WHAT} {} steps of two", said.len()).into());
    };
    let far = (settled.iter().zip(at_once))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let ok = id == again && *a && *b && far.is_finite() && far <= ARMS_MAX_DLOGIT;
    println!(
        "{WHAT} the step behind the id {id} and {again}: the pick left to it: {a}, {b}; its logits at once and \
         behind the lent slots' way back {far:.3e} apart (at most {ARMS_MAX_DLOGIT}) {}",
        verdict(ok)
    );
    Ok(ok)
}

/// The tapped rows at the other point a DFlash 2 draft reads, the mean of the streams entering a layer, behind
/// one walk on the load that lends: `mean` is the first load's prompt so tapped. The second layer has the PLE
/// site and the last has none, and each kind leaves its streams in another format. The taps are back at the
/// attention input behind it.
///
/// Mutant: the last layer's mean written from the taps' first row whatever the unit's place in the window,
/// which a walk of one unit, the ubatches', does not show.
fn stream_mean(
    m: &mut Qwen38Model,
    (ids, mean): (&[u32], &Stood),
    off_card: u64,
) -> Result<bool, GateError> {
    let layers = mean.stores.len();
    lent("lent room, one walk", WIDE, 1).arm(m)?;
    tap_at(m, FeatureTap::LayerInput, layers)?;
    let what = "taps at the mean of the streams entering a layer";
    let ok = Case::holds(m, what, (ids, mean), (1, off_card))?;
    tap_at(m, FeatureTap::AttnInput, layers)?;
    Ok(ok)
}

/// The bytes the line `words` of a load's walks says its segments borrow.
fn lent_bytes(words: &str) -> Option<u64> {
    let (_, rest) = words.split_once("lent_bytes=")?;
    rest.split(' ').next()?.parse().ok()
}

/// Clause (bk2) on the file at `path`, eight layers of the same experts a layer (`tools/ref/synth-qwen4.py
/// --deep`), loaded under `host`: the walks a load arms by itself, whose two segments both lie in the experts'
/// own slots, one layer's experts on their way while another's are read. The load's line says so with every
/// lever unset. The prompt leaves what it leaves on a whole card, as walks of the load's own segments and as one
/// walk and two of set sizes, and behind them every expert is back in its slot.
///
/// The load's own least is two ubatches of 4,096 rows whatever its link, past [`IDS`], so the walks that run set
/// the least and the route's run and leave the segments to the load.
///
/// The room: an expert is 1,900,544 B and a segment 256 of them, so two are 973 MB. A plan that leaves any expert
/// to the host leaves 454 there, its own buffers on the card in their place, and the 1,594 slots lend 1,485 MB
/// [measured on an RTX 5090]. Two walks ask 1,479 MB with runs of [`CROSS_RUN`]; one walk 1,240 MB where each unit
/// routes its own rows, and 1,557 MB, more than the slots lend, in runs of [`CROSS_RUN`].
///
/// Mutants: a way back that stops behind the fourth lender, which no file of four layers shows; a load that
/// arms one segment by itself.
pub fn two_segments(path: &Path, host: HostCfg) -> Result<bool, GateError> {
    if !tier::run_clause(TWO_CLAUSE, Tag::SelfConsistency)? {
        return Ok(true);
    }
    let all = Load::whole(path, host);
    if tier::card(crate::gate_card::card)?.integrated {
        return refused(&all);
    }
    let ids = prompt_ids()?;
    let whole = all.facts(Experts::Card)?;
    if whole.host_experts > 0 {
        return Err(format!(
            "{WHAT} the plan leaves {} experts to the host",
            whole.host_experts
        )
        .into());
    }
    let want = {
        let mut m = all.open(Residency::Off)?;
        routed(&mut m, &ids, WINDOW)?
    };
    let held = (&ids[..], &want);
    let (load, facts) = all.leaving(&whole, (FEW, KvHost::All))?;
    let mut m = load.open(Load::residency(&facts.n_l)?)?;
    let (gpu, w, body) = m.body_parts(WHAT)?;
    let one = body.arm_bulk_at(
        gpu,
        w,
        BulkArm38 {
            segments: 1,
            ..BulkArm38::lent()
        },
    )?;
    let own = body.arm_bulk(gpu, w, (None, [None; 2]))?;
    let pair = (lent_bytes(&one), lent_bytes(&own));
    let mut ok = own.starts_with("bulk_prompt=on (default) ")
        && matches!(pair, (Some(one), Some(two)) if one > 0 && two == 2 * one);
    println!(
        "{WHAT} the walks a load arms by itself: {own:?}; the segments borrow {pair:?} B, one and the load's own \
         {}",
        verdict(ok)
    );
    // The price cuts this file's walks at two ubatches, so the least is under that.
    let set = BulkArm38 {
        least: Some(UB),
        route: CROSS_RUN,
        ..BulkArm38::lent()
    };
    let (gpu, w, body) = m.body_parts(WHAT)?;
    body.arm_bulk_at(gpu, w, set)?;
    // Read through the armed walks' owner, so behind the line that says whether one is armed.
    let before = slots(&mut m)?;
    let got = stood(&mut m, &ids, WINDOW)?;
    let body = m.body_parts(WHAT)?.2;
    let (took, went) = (body.take_bulk().unwrap_or_default(), body.bulk_went());
    let parts = got.parted(&want);
    // The walks are as the width the call's price asks first cuts its units: three of 2,048 rows, a run of four
    // layers' experts at 4 ms and a row's way back at 7 us [derived]. Where the slots lend too
    // little for it in runs of the route, each unit's experts go on their own, or the prompt walks at another of the
    // widths; it says which.
    let widths = body.bulk_widths(IDS);
    let cut = |width: &usize| IDS.div_ceil(UB).div_ceil(width / UB);
    let asked = match &went {
        None => widths.first().map(cut) == Some(took.walks),
        Some(why) => widths.iter().any(|w| cut(w) == took.walks) && why.contains("rows at a time"),
    };
    let walked = took.ids == IDS && asked && parts.is_empty();
    println!(
        "{WHAT} the load's own walks: {} ids in {} walks of whole layers (want {IDS} as one of the widths \
         {widths:?} cuts them, the first unless it says why), {} experts copied, said {went:?}; apart from the \
         whole card's ubatches: {parts:?} {}",
        took.ids,
        took.walks,
        took.lane.experts,
        verdict(walked)
    );
    ok &= walked;
    ok &= returned(&mut m, &before, "behind walks of the load's own segments")?;
    for (name, (most, route), walks) in [
        ("two segments lent, one walk", (WIDE, UNIT_RUN), 1),
        ("two segments lent, two walks", (NARROW, CROSS_RUN), 2),
    ] {
        let case = Case {
            segments: 2,
            route,
            ..lent(name, most, walks)
        };
        ok &= case.run(&mut m, held, facts.host_experts)?;
        ok &= returned(&mut m, &before, &format!("behind {name}"))?;
    }
    println!("{TWO_CLAUSE} {}", verdict(ok));
    Ok(ok)
}

/// A load on a card that shares the host's memory: an unset lever says why no walk is armed, and a set one is
/// refused by it.
fn refused(all: &Load<'_>) -> Result<bool, GateError> {
    let mut m = all.open(Residency::Off)?;
    let (gpu, w, body) = m.body_parts(WHAT)?;
    let unset = body.arm_bulk(gpu, w, (None, [None; 2]))?;
    let on = (body.arm_bulk(gpu, w, (Some(true), [None; 2])).err())
        .map_or_else(|| "accepted".to_owned(), |e| e.to_string());
    let why = "the card shares the host's memory";
    let ok = unset.starts_with("bulk_prompt=off (")
        && unset.contains(why)
        && on.contains("BLOOMERY_BULK_PROMPT=on: ")
        && on.contains(why);
    println!(
        "{WHAT} a card that shares the host's memory says {unset:?}, and refuses `on`: {on} {}",
        verdict(ok)
    );
    Ok(ok)
}

/// The prompt's ids.
fn prompt_ids() -> Result<Vec<u32>, GateError> {
    let prose = prose_ids("qwen4exp", PROSE)?;
    Ok((0..IDS).map(|i| prose[i % PROSE]).collect())
}

/// [`FAR`] ids on loads of the file at `path`: one walk, its experts routed in one run, leaves what five walks
/// and the ubatches of a card that holds every expert leave, bit for bit.
///
/// Mutant: the slots a block of the route's fill walks ended at 131,072 (`gemm/remap.rs`, `block_chunk`'s `end`) list
/// none of the last rows' and the one walk's logits and last stores part from both.
fn far(path: &Path, host: HostCfg) -> Result<bool, GateError> {
    let prose = prose_ids("qwen4exp", PROSE)?;
    let ids: Vec<u32> = (0..FAR).map(|i| prose[i % PROSE]).collect();
    let all = Load {
        ctx: FAR_CTX,
        ..Load::whole(path, host)
    };
    let whole = all.facts(Experts::Card)?;
    let want = stood(&mut all.open(Residency::Off)?, &ids, WINDOW)?;
    let (load, facts) = all.leaving(&whole, (whole.card_experts / 2, KvHost::Off))?;
    let mut m = load.open(Load::residency(&facts.n_l)?)?;
    let mut ok = true;
    for (name, most, walks) in [
        ("a long prompt, one walk", FAR, 1),
        ("a long prompt, five walks", NARROW, 5),
    ] {
        let case = Case {
            name,
            seats: Seats::Own { past: PAST },
            segments: 2,
            least: Some(LEAST),
            most,
            walks,
            route: most,
        };
        case.arm(&mut m)?;
        let got = stood(&mut m, &ids, WINDOW).map_err(|e| format!("{WHAT} {name}: {e}"))?;
        let parts = got.parted(&want);
        let took = m.body_parts(WHAT)?.2.take_bulk().unwrap_or_default();
        let held = parts.is_empty() && (took.ids, took.walks) == (FAR, walks);
        println!(
            "{WHAT} {name}: {} ids in {} walks of whole layers (want {FAR} in {walks}); apart from the whole \
             card's ubatches: {parts:?} {}",
            took.ids,
            took.walks,
            verdict(held)
        );
        ok &= held;
    }
    Ok(ok)
}

/// Clause (bk) (the module header) on the file at `path`, loaded under `host`.
pub fn clause(path: &Path, host: HostCfg) -> Result<bool, GateError> {
    // The first load holds every expert on the card, which the real file does not fit.
    let tag = match Tier::from_env()? {
        Tier::Fixture => Tag::SelfConsistency,
        Tier::Real => Tag::NoCardRoom,
    };
    if !tier::run_clause(CLAUSE, tag)? {
        return Ok(true);
    }
    let integrated = tier::card(crate::gate_card::card)?.integrated;
    let ids = prompt_ids()?;
    let all = Load::whole(path, host);
    if integrated {
        return refused(&all);
    }
    let whole = all.facts(Experts::Card)?;
    let (half, few) = (whole.card_experts / 2, FEW);
    if !whole.host_only.is_empty() {
        // No card kernel reads the layer's experts, so no walk runs on the card alone.
        let held = Load::residency(&whole.n_l)?;
        let mut m = all.open(held)?;
        let (gpu, w, body) = m.body_parts(WHAT)?;
        let unset = body.arm_bulk(gpu, w, (None, [None; 2]))?;
        let want = format!(
            "bulk_prompt=off (layer {} holds no expert on the card)",
            whole.host_only[0]
        );
        let ok = unset == want;
        println!(
            "{WHAT} a layer the card cannot run: {unset:?} (want {want:?}) {}",
            verdict(ok)
        );
        return Ok(ok);
    }
    if whole.host_experts > 0 {
        return Err(format!(
            "{WHAT} the fixture's plan leaves {} experts to the host",
            whole.host_experts
        )
        .into());
    }

    let (want, mean, width, mut ok) = {
        let mut m = all.open(Residency::Off)?;
        let (gpu, w, body) = m.body_parts(WHAT)?;
        let unset = body.arm_bulk(gpu, w, (None, [None; 2]))?;
        let ok = unset.starts_with("bulk_prompt=off (no residency machine");
        println!("{WHAT} every expert on the card: {unset:?} {}", verdict(ok));
        let want = routed(&mut m, &ids, WINDOW)?;
        tap_at(&mut m, FeatureTap::LayerInput, whole.n_l.len())?;
        let mean = stood(&mut m, &ids, WINDOW)?;
        (want, mean, m.draft_tap_width(), ok)
    };
    let reads = width > 0 && want.taps.len() == WINDOW * width && want.calls.len() == 2;
    let moves = (want.stores.iter().zip(&want.cut)).any(|(a, b)| !a.same_bits(b));
    println!(
        "{WHAT} the ubatches over them: id {}, sink calls {:?} (want two), {} tapped values, a cut that moves \
         the stores: {moves} {}",
        want.id,
        want.calls,
        want.taps.len(),
        verdict(reads && moves)
    );
    ok &= reads && moves;
    // The point of the taps moves the tapped rows and nothing else.
    let other = mean.parted(&want);
    let apart = other.len() == 1 && other[0].starts_with("tapped rows: ");
    println!(
        "{WHAT} tapped at the mean of the streams entering a layer, the rows are others and the rest the same: \
         {} parts differ {}",
        other.len(),
        verdict(apart)
    );
    ok &= apart;

    let held = (&ids[..], &want);
    let lends = |m: &mut Qwen38Model, held: (&[u32], &Stood), off| -> Result<bool, GateError> {
        Ok(stream_mean(m, (held.0, &mean), off)? & lends(m, held, off)?)
    };
    type Run<'a> = &'a dyn Fn(&mut Qwen38Model, (&[u32], &Stood), u64) -> Result<bool, GateError>;
    for (off, kv_host, run) in [
        (half, KvHost::Off, &halves as Run<'_>),
        (few, KvHost::All, &lends),
        (few, KvHost::Experts, &makes_way),
    ] {
        let (load, facts) = all.leaving(&whole, (off, kv_host))?;
        let mut m = load.open(Load::residency(&facts.n_l)?)?;
        ok &= run(&mut m, held, facts.host_experts)?;
    }
    ok &= whole_draft38::clause(&all, &ids)?;
    ok &= far(path, host)?;
    println!("{CLAUSE} {}", verdict(ok));
    Ok(ok)
}
