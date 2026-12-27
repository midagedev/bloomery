//! What a body over the common routed block, host tier and prompt walk does alike, whatever its attention:
//! its prompt calls' entry ([`prompt`], [`prompt_call`]), their host streaming (`BLOOMERY_XSTREAM`), their
//! whole-layer copies (`BLOOMERY_BULK_PROMPT`), and the residency machine's reports. A family lends its
//! parts ([`PromptBody::parts`]) and states its facts as data.

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::ops::Range;

use bloomery_gpu::checkpoint::Marked;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::PassKind;
use bloomery_gpu::host::bulk::{BulkCfg, LoanLayer, LoanStep};
use bloomery_gpu::host::bulk_layers::{BulkLayers, LayersCfg, Lending, Seats};
use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::host::served::{TierBody, prompt_pass};
use bloomery_gpu::host::shell::TierShell;
use bloomery_gpu::host::swap::{CallPick, CallReport, PassReport};
use bloomery_gpu::host::swap_source::FileSwap;
use bloomery_gpu::host::xstream::{Costs, XLayer, XMode, XReport};
use bloomery_gpu::model::ChainBody;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::tier_rooms::{TierRooms, fit_segment, give_back_cut, marked_call};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use model::arch::names;
use model::arch::place_hybrid::RingForms;
use model::placement::{ModelTensors, Plan, per_expert};
use runtime::reseat::Policy;

use crate::prompt_walk::{BatchBufs, BulkTook, CallPart, ShareArm, StreamFacts, Within};
use crate::shared_routed::Routed;

/// The segments a bulk call borrows: the layer the card reads and the one the lane fills.
const SEGMENTS: usize = 2;

/// A card page where the plan read none.
const PAGE: u64 = 2 << 20;

/// Why a load whose layers' stacks no one pass reads ([`RingForms::shared`]) streams none of them whole.
const UNLIKE: &str = "the card's expert stacks are read in different forms";

/// A body's parts the prompt calls run on.
pub struct PromptParts<'a, R: RouterEntry> {
    pub units: &'a mut BatchBufs,
    pub ffn: &'a mut Routed<R>,
    pub shell: &'a mut TierShell<HostRun>,
}

/// Where the copies of whole layers land and from how many ids a walk streams them, by what else would
/// run it.
#[derive(Clone, Copy, Debug)]
pub struct BulkArm {
    pub seats: Seats,
    pub least: fn(XMode) -> usize,
    pub lane: BulkCfg,
    /// How a shorter walk splits its layers' experts with the host; `None` copies every layer whole.
    pub share: Option<ShareArm>,
}

impl BulkArm {
    /// Slots lent by the residency machine, walks of `least` ids or more, and staging of `groups` groups of
    /// `group` experts.
    #[must_use]
    pub fn lent(least: fn(XMode) -> usize, (group, groups): (usize, usize)) -> BulkArm {
        BulkArm {
            seats: Seats::Lent,
            least,
            lane: BulkCfg {
                group,
                groups,
                ..BulkCfg::default()
            },
            share: None,
        }
    }

    /// `self` with the experts of its shorter walks split with the host by `share`.
    #[must_use]
    pub fn shared(self, share: ShareArm) -> BulkArm {
        BulkArm {
            share: Some(share),
            ..self
        }
    }

    /// `self` with the walks of `most` ids or fewer split, as `BLOOMERY_BULK_SHARE` asks: 0 splits none,
    /// `None` leaves the family's own. Refused by name: a number on a family that prices no split, and one
    /// under the fewest ids it splits a walk of.
    fn at_most(self, most: Option<usize>) -> Result<BulkArm, GpuError> {
        let share = match (most, self.share) {
            (None, share) => share,
            (Some(0), _) => None,
            (Some(most), Some(share)) if most < share.least => {
                return Err(GpuError::shape(
                    bloomery_levers::BULK_SHARE,
                    format!(
                        "{most} ids: the shortest walk whose experts the host shares is of {}",
                        share.least
                    ),
                ));
            }
            (Some(most), Some(share)) => Some(ShareArm { most, ..share }),
            (Some(_), None) => {
                return Err(GpuError::state(
                    bloomery_levers::BULK_SHARE,
                    "a family that prices the split of its experts with the host",
                ));
            }
        };
        Ok(BulkArm { share, ..self })
    }
}

/// A body whose prompt calls run the common walk ([module doc](self)).
pub trait PromptBody: ChainBody + TierBody<Experts = HostRun> {
    type Router: RouterEntry;
    /// The family's prompt calls, as an error names them.
    const PROMPT: &'static str;
    /// What the family hands the walk's host streaming.
    const FACTS: StreamFacts;

    /// The tokens within which a move of an expert to the card behind a prompt pays back
    /// ([`Policy::Pays`]) where `BLOOMERY_RESEAT` is unset; `None` leaves the card as the prompt found it.
    const RESEAT: Option<NonZeroU32> = None;

    /// The fewest ids of a part of a prompt call but its last ([`prompt_part`]). What a part costs beside the
    /// walks it holds is the card experts lent and given back once more: [derived] about 0.1 s on Ling 3.3
    /// and an RTX 5090, where 8,192 ids take 8.6 s.
    const PART_LEAST: u32 = 8_192;

    /// The family's own whole-layer copies.
    fn bulk_arm() -> BulkArm;
    /// The parts, borrowed apart.
    fn parts(&mut self) -> PromptParts<'_, Self::Router>;
    fn units(&self) -> &BatchBufs;
    fn tier(&self) -> &TierShell<HostRun>;
    /// Whether the card holds experts of stored layer `l`.
    fn on_card(&self, l: usize) -> bool;
    /// The stored layers.
    fn stored_layers(&self) -> usize;
    /// The layers a prompt walks, a visit each: the stored ones unless the family walks some twice.
    fn walk_layers(&self) -> usize {
        self.stored_layers()
    }
    /// The positions inside the call the body was last told of where its walks take a checkpoint themselves,
    /// ascending: each starts a unit. None unless the family takes any.
    fn walk_points(&self) -> Vec<u32> {
        Vec::new()
    }
    /// Feed `ids` from position `at` and enqueue the head after the last: the pass
    /// [`GpuModel::run_rows`] runs, returning whether the head was enqueued.
    ///
    /// # Errors
    /// By name, before anything runs: no id, and ids past the stores' positions; and a unit's fault.
    fn feed(
        &mut self,
        at: (&Gpu, &Weights),
        head: &mut Head,
        ids: &[u32],
        pos: u32,
    ) -> Result<bool, GpuError>;

    // The host streaming.

    /// What the next prompt calls move ([`set_xstream`]).
    fn xstream_mode(&self) -> XMode {
        self.units().stream().mode()
    }

    /// The expert stream's rule costs in place of the priced ones
    /// ([`bloomery_gpu::host::prompt_stream::PromptStream::set_costs`]), for a gate that drives
    /// the rule to stream. Refused by name before `split` started the stream and while a call
    /// streams.
    fn set_xstream_costs(&mut self, costs: Costs) -> Result<(), GpuError> {
        let p = self.parts();
        p.units.stream_mut().set_costs(p.shell.hybrid_mut(), costs)
    }

    /// The last streaming call's expert stream records, each layer's of each unit and the call's
    /// ([`bloomery_gpu::host::prompt_stream::PromptStream::take_xstream_records`]).
    fn take_xstream_records(&mut self) -> (Vec<(usize, XLayer)>, Option<XReport>) {
        self.parts().units.stream_mut().take_xstream_records()
    }

    /// The last streaming call's residency picks, each with its walk, and its end
    /// ([`bloomery_gpu::host::prompt_stream::PromptStream::take_pick_records`]).
    fn take_stream_records(&mut self) -> (Vec<(usize, CallPick)>, Option<CallReport>) {
        self.parts().units.stream_mut().take_pick_records()
    }

    /// The last streaming call's ring joins: per unit back that summed a layer's card slots by the
    /// stream's union places, its walk, its layer and the streamed experts
    /// ([`bloomery_gpu::host::prompt_stream::PromptStream::take_join_records`]).
    fn take_stream_joined(&mut self) -> Vec<(usize, usize, usize)> {
        self.parts().units.stream_mut().take_join_records()
    }

    // The whole-layer copies.

    /// Whether long prompts stream whole layers of experts from here on, as `set` asks
    /// (`BLOOMERY_BULK_PROMPT`): unset, they do where the load can; and up to how many ids a walk shares
    /// them with the host (`BLOOMERY_BULK_SHARE`, 0 for none; unset, the family's own). The load line's
    /// words, with why.
    ///
    /// # Errors
    /// By name: `on` or a share asked for where the load cannot, a share the family does not price or under
    /// its least, and one beside `BLOOMERY_BULK_PROMPT=off`. Both unset there, or where making the buffers
    /// fails (the line names it), every prompt runs on the common stream.
    fn arm_bulk(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        (set, share): (Option<bool>, Option<usize>),
    ) -> Result<String, GpuError> {
        let shared = share.filter(|&most| most > 0);
        if set == Some(false) {
            return match shared {
                None => Ok("bulk_prompt=off (set)".to_owned()),
                Some(most) => Err(GpuError::shape(
                    Self::PROMPT,
                    format!(
                        "BLOOMERY_BULK_SHARE={most}: no walk to share under BLOOMERY_BULK_PROMPT=off"
                    ),
                )),
            };
        }
        let arm = Self::bulk_arm().at_most(share)?;
        let asked = set.is_some() || shared.is_some();
        let made = match fit_bulk(self, gpu, w, arm) {
            Err(e) if !asked => Err(e.to_string()),
            made => made?,
        };
        let made = match shared {
            Some(_) if made.is_ok() && self.units().share_most().is_none() => {
                Err("the load keeps a unit's rows where a split cannot hold them apart".to_owned())
            }
            _ => made,
        };
        match (made, shared) {
            (Ok(words), _) => {
                let why = if set.is_some() { "set" } else { "default" };
                Ok(format!("bulk_prompt=on ({why}) {words}"))
            }
            (Err(why), _) if set.is_some() => Err(GpuError::shape(
                Self::PROMPT,
                format!("BLOOMERY_BULK_PROMPT=on: {why}"),
            )),
            (Err(why), Some(most)) => Err(GpuError::shape(
                Self::PROMPT,
                format!("BLOOMERY_BULK_SHARE={most}: {why}"),
            )),
            (Err(why), None) => Ok(format!("bulk_prompt=off ({why})")),
        }
    }

    /// [`PromptBody::arm_bulk`]'s `on`, at `arm`.
    ///
    /// # Errors
    /// By name, where the load cannot.
    fn arm_bulk_at(&mut self, gpu: &Gpu, w: &Weights, arm: BulkArm) -> Result<String, GpuError> {
        fit_bulk(self, gpu, w, arm)?.map_err(|why| GpuError::shape(Self::PROMPT, why))
    }

    /// Whether the card's experts are chosen again behind a prompt that begins a sequence
    /// ([`BatchBufs::set_reseat`]), as `set` asks (`BLOOMERY_RESEAT`: the tokens a move has to pay back
    /// within, 0 for off): unset, by [`PromptBody::RESEAT`] where the load runs a residency machine.
    ///
    /// # Errors
    /// By name: a number with no residency machine.
    fn arm_reseat(&mut self, gpu: &Gpu, set: Option<u32>) -> Result<(), GpuError> {
        let tokens = set.map_or(Self::RESEAT, NonZeroU32::new);
        let machine = self.tier().hybrid().swap().is_some();
        if set.is_some() && tokens.is_some() && !machine {
            return Err(GpuError::state(
                "BLOOMERY_RESEAT",
                "a residency machine, which moves the experts (BLOOMERY_RESIDENCY=mid-p<P>-s<S>)",
            ));
        }
        let policy = tokens
            .filter(|_| machine)
            .map(|tokens| Policy::Pays { tokens });
        let walk = (self.walk_layers(), Self::Router::N_USED);
        self.parts().units.set_reseat(gpu, walk, policy)
    }

    /// The fewest ids of a walk that streams whole layers under the stream mode that stands; `None` where
    /// none is armed.
    fn bulk_least(&self) -> Option<usize> {
        self.units().bulk_least()
    }

    /// Why the last long prompt streamed no whole layers though they are armed ([`BatchBufs::bulk_went`]):
    /// read once.
    fn bulk_went(&mut self) -> Option<String> {
        self.parts().units.bulk_went()
    }

    /// What the bulk walks since the last reading took; `None` where none is armed.
    fn take_bulk(&mut self) -> Option<BulkTook> {
        self.parts().units.take_bulk()
    }

    /// A gate's FAIL-first: the loan's next `step` fails at its lender `at` ([`BulkLayers::fail_next`]).
    /// Whether the load has a loan.
    fn fail_next_loan(&mut self, step: LoanStep, at: usize) -> bool {
        let bulk = self.parts().units.bulk_mut();
        bulk.is_some_and(|b| b.fail_next(step, at))
    }

    /// A gate's read of the card's experts ([`BulkLayers::card_digests`]). Refused by name: a load with
    /// no bulk prompt armed.
    fn card_digests(&mut self, gpu: &Gpu) -> Result<BTreeMap<(usize, u32), u64>, GpuError> {
        let p = self.parts();
        let machine = p
            .shell
            .hybrid()
            .swap()
            .ok_or(missing::<Self>("a residency machine"))?;
        let bulk = p.units.bulk_mut().ok_or(missing::<Self>("a bulk prompt"))?;
        bulk.card_digests(machine, gpu.stream())
    }

    /// A gate's call whose second visit is of a layer that routes to no expert: its refusal, which comes
    /// with the slots lent and the first visit's copies on their way, and with no call to close.
    ///
    /// # Errors
    /// By name: a load with no bulk prompt armed, and a call that was not refused.
    fn refused_bulk_call(&mut self, gpu: &Gpu) -> Result<GpuError, GpuError> {
        let layer = |routed| (0..self.stored_layers()).find(|&l| self.on_card(l) == routed);
        let visits = [layer(true), layer(false)].into_iter().flatten();
        let PromptParts { units, ffn, shell } = self.parts();
        let hybrid = shell.hybrid();
        let machine = hybrid
            .swap()
            .ok_or(missing::<Self>("a residency machine"))?;
        let bulk = units.bulk_mut().ok_or(missing::<Self>("a bulk prompt"))?;
        let visits: Vec<usize> = visits.collect();
        let visits = (visits, usize::MAX);
        let call = bulk.open(machine, hybrid.slots(), gpu.stream(), visits, |l| {
            ffn.n_card(l)
        });
        call.err()
            .ok_or(missing::<Self>("a refusal of a layer with no experts"))
    }

    // The residency machine's reports.

    /// Keep every residency boundary's report from now on, for [`PromptBody::take_residency_passes`]: a
    /// gate that reads them asks once, with the boundaries it takes at most between two takes, `passes`.
    fn log_residency(&mut self, passes: usize) {
        self.parts().shell.log_residency(passes);
    }

    /// The residency machine's source, when the load runs one.
    fn residency_source(&self) -> Option<&FileSwap> {
        self.tier().residency_source()
    }

    /// The residency boundaries' reports since the last take, in order, each with the kind of the pass
    /// it ended.
    fn take_residency_passes(&mut self) -> Vec<(PassKind, PassReport)> {
        self.parts().shell.take_residency_passes()
    }
}

fn missing<B: PromptBody>(what: &'static str) -> GpuError {
    GpuError::State {
        what: B::PROMPT,
        missing: what,
    }
}

/// What the next prompt calls of `body` move (`BLOOMERY_XSTREAM`): [`BatchBufs::set_xstream`] with the
/// family's facts. Refused by name as there: `admit` or `split` with no residency machine, `split` when the
/// stream cannot start (the card's room for the ring among them), and any change while a call streams.
pub fn set_xstream<B: PromptBody>(body: &mut B, gpu: &Gpu, mode: XMode) -> Result<(), GpuError> {
    let p = body.parts();
    p.units
        .set_xstream::<B::Router>(gpu, (p.shell.hybrid_mut(), p.ffn), mode, B::FACTS)
}

/// The load line's `xstream=` word ([`bloomery_gpu::host::prompt_stream::PromptStream::word`]).
#[must_use]
pub fn xstream_word<B: PromptBody>(body: &B) -> String {
    body.units().stream().word(body.tier().hybrid())
}

/// The bulk prompt's buffers made at `arm`: what they are, or why the load cannot. A failure leaves none
/// armed.
fn fit_bulk<B: PromptBody>(
    body: &mut B,
    gpu: &Gpu,
    w: &Weights,
    arm: BulkArm,
) -> Result<Result<String, String>, GpuError> {
    let stored = body.stored_layers();
    let lenders: Vec<LoanLayer> = (0..stored)
        .filter(|&l| body.on_card(l))
        .map(|l| LoanLayer {
            layer: l,
            stacks: names::routed_stacks(l).to_vec(),
        })
        .collect();
    let PromptParts { units, ffn, shell } = body.parts();
    let Some(source) = shell.glue.source_shared() else {
        return Ok(Err("no residency machine to borrow slots from".to_owned()));
    };
    if ffn.ring_forms().is_none() {
        return Ok(Err(UNLIKE.to_owned()));
    }
    // Its pass's buffers and staging are in the reserves of a group of more than one unit.
    if units.group() < 2 {
        return Ok(Err("a walk of one unit".to_owned()));
    }
    let experts = <B::Router as RouterEntry>::N_EXPERT;
    let cfg = LayersCfg {
        seats: arm.seats,
        experts,
        layers: stored,
        segments: SEGMENTS,
        lane: arm.lane,
    };
    let layers = match BulkLayers::new(gpu, w, source, &lenders, cfg)? {
        Ok(layers) => layers,
        Err(why) => return Ok(Err(why)),
    };
    ffn.arm_ring(gpu, experts)?;
    let need = layers.need();
    units.set_bulk(layers, arm.least);
    let share = arm.share.filter(|_| ffn.trades());
    let used = <B::Router as RouterEntry>::N_USED;
    let mut shared = units.set_share(gpu, (experts, used), share);
    if shared.is_ok()
        && let Some(arm) = share
    {
        let (rows, per_row) = arm.union;
        shared = shell.hybrid_mut().host_mut().widen_union(rows, per_row);
    }
    if let Err(e) = shared {
        units.clear_bulk();
        return Err(e);
    }
    let most = share.map_or_else(|| "off".to_owned(), |s| s.most.to_string());
    Ok(Ok(format!("lent_bytes={need} bulk_share={most}")))
}

/// Why a load of `model` that runs `plan` streams no whole layers, for what [`PromptBody::arm_bulk`] would
/// refuse of its card's experts and its host's; `None` where it can. `page`: the card's page, where the
/// plan read one.
///
/// # Errors
/// By name `what`: a routed stack that is not one of the file's `experts`.
pub fn plan_short(
    what: &'static str,
    plan: &Plan<'_>,
    (model, experts): (&ModelTensors, usize),
    page: Option<u64>,
) -> Result<Option<String>, GpuError> {
    if plan.nvme_bytes > 0 {
        return Ok(Some("experts paged on the drive".to_owned()));
    }
    let (mut layers, mut types) = (Vec::new(), Vec::new());
    for (l, &held) in plan.n_l.iter().enumerate() {
        let names = names::routed_stacks(l);
        let stacks: Vec<_> = names
            .iter()
            .filter_map(|name| model.tensors.iter().find(|t| &t.name == name))
            .collect();
        let [gate, up, down] = stacks[..] else {
            continue;
        };
        let parts = stacks
            .iter()
            .map(|t| per_expert(t, experts as u64).map(|(_, bytes)| bytes as usize))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| GpuError::plan(what, e))?;
        if held > 0 {
            layers.push((parts, held as usize));
            types.push([gate.ty, up.ty, down.ty]);
        }
    }
    if !types.is_empty() && RingForms::shared(&types).is_none() {
        return Ok(Some(UNLIKE.to_owned()));
    }
    let layers: Vec<_> = layers.iter().map(|(p, n)| (&p[..], *n)).collect();
    let page = page.unwrap_or(PAGE) as usize;
    Ok(Lending::of((SEGMENTS, experts), page, &layers).short())
}

/// Feed `ids` to `m` from its position in units and return the greedy token after the last.
///
/// # Errors
/// By name: no id, ids past the context, and a fault of a unit.
pub fn prompt<B: PromptBody>(m: &mut GpuModel<B>, ids: &[u32]) -> Result<u32, GpuError> {
    let pass = |gpu: &Gpu, w: &Weights, body: &mut B, head: &mut Head, at: u32| {
        body.feed((gpu, w), head, ids, at)
    };
    m.run_rows(ids.len(), B::PROMPT, pass)?
        .ok_or_else(|| missing::<B>("the head's token after the prompt"))
}

/// A session's prompt call: [`prompt`] over the segments between the call's checkpoints, each fitted and in
/// its residency pass ([`marked_call`]); or the part of a longer call [`prompt_part`] named last.
///
/// # Errors
/// As [`prompt`]'s, and a checkpoint or a residency boundary that failed; and ids that are not the named
/// part's.
pub fn prompt_call<B: PromptBody + TierRooms + Marked>(
    m: &mut GpuModel<B>,
    ids: &[u32],
) -> Result<u32, GpuError> {
    let (_, _, body) = m.body_parts(B::PROMPT)?;
    let part = body.parts().units.part.take();
    match part {
        Some(part) => part_call(m, ids, &part),
        None => marked_call(m, ids, prompt),
    }
}

/// The fewest ids of a prompt call that may run as parts ([`prompt_part`]); `None` where none does.
pub fn part_ids<B: PromptBody>(body: &B) -> Option<usize> {
    body.units().part_ids(B::PART_LEAST as usize)
}

/// Where the next part, from the model's position `at`, of the prompt call of positions `call` of the sequence
/// `slot` ends; the next [`prompt_call`] is that part. It ends with a walk of the whole call, the first that
/// makes it [`PromptBody::PART_LEAST`] ids or more, or with the call where that leaves a unit or less. A family
/// told of its calls beforehand is told of the whole one before every part.
///
/// The parts run the whole call's walks, and what it does once they do once: its checkpoints and no other, the
/// rooms fitted a segment ahead, the pick of the card's experts behind each segment. Beside them each part is
/// a residency pass and a loan of its own, and runs the head. With nothing between them they leave the whole
/// call's bits; a round of another sequence between two may move experts between the card and the host, whose
/// products round differently.
///
/// # Errors
/// By name: a model that does not stand at `at`, and an `at` outside the call.
pub fn prompt_part<B: PromptBody + Marked>(
    m: &mut GpuModel<B>,
    slot: usize,
    (call, at): (Range<u32>, u32),
) -> Result<u32, GpuError> {
    let pos = m.pos();
    if pos != at || !call.contains(&at) {
        return Err(GpuError::shape(
            B::PROMPT,
            format!("a part from {at} of a call {call:?}, the model at {pos}"),
        ));
    }
    let (_, _, body) = m.body_parts(B::PROMPT)?;
    let end = match part_ids(body) {
        Some(_) => part_end(body, &call, at),
        None => call.end,
    };
    let run = at..end;
    body.parts().units.part = Some(CallPart { call, run, slot });
    Ok(end)
}

/// [`prompt_part`]'s end.
fn part_end<B: PromptBody + Marked>(body: &B, call: &Range<u32>, at: u32) -> u32 {
    let (units, points) = (body.units(), body.walk_points());
    let mut end = at;
    for mark in body.marks(call.start, call.end) {
        if mark <= at {
            continue;
        }
        let least = B::PART_LEAST.saturating_sub(end - at);
        end = units.piece_end(&points, (end, mark), least);
        if end < mark || end - at >= B::PART_LEAST {
            break;
        }
    }
    if (call.end - end) as usize <= units.t_max() {
        return call.end;
    }
    end
}

/// The part `part` of a prompt call: what [`marked_call`] does of the whole call from the part's start to its
/// end.
fn part_call<B: PromptBody + TierRooms + Marked>(
    m: &mut GpuModel<B>,
    ids: &[u32],
    part: &CallPart,
) -> Result<u32, GpuError> {
    let (call, run) = (&part.call, &part.run);
    if m.pos() != run.start || ids.len() != run.len() {
        return Err(GpuError::shape(
            B::PROMPT,
            format!(
                "{} ids from {} where the part {run:?} of a call {call:?} was named",
                ids.len(),
                m.pos()
            ),
        ));
    }
    let first = run.start == call.start;
    if first {
        give_back_cut(m, call.len())?;
    }
    let (gpu, _, body) = m.body_parts(B::PROMPT)?;
    if first {
        body.call(call.start);
    } else if body.walk_points().contains(&run.start) {
        // The whole call takes it inside the walk that goes on here.
        body.checkpoint(gpu, run.start)?;
    }
    let marks = body.marks(call.start, call.end);
    // Where the walk the part starts in began.
    let mut from = (marks.iter().copied().rfind(|&p| p <= run.start)).unwrap_or(call.start);
    let (mut at, mut token) = (run.start, None);
    for mark in marks.into_iter().filter(|&p| first || p > run.start) {
        let end = mark.min(run.end);
        if end > at {
            let seg = &ids[(at - run.start) as usize..(end - run.start) as usize];
            let within = Within {
                first: call.start,
                from,
                ends: end == mark,
                slot: part.slot,
            };
            token = Some(piece(m, seg, (mark - at) as usize, within)?);
            at = end;
        }
        if end < mark {
            break;
        }
        let (gpu, _, body) = m.body_parts(B::PROMPT)?;
        body.checkpoint(gpu, mark)?;
        from = mark;
    }
    token.ok_or_else(|| missing::<B>("the head's token after a part of a prompt"))
}

/// The ids `seg` of the walk `within`, which has `ahead` ids left with them: the rooms fitted through the
/// walk's end, as ahead of the whole of it, and one residency pass.
fn piece<B: PromptBody + TierRooms + Marked>(
    m: &mut GpuModel<B>,
    seg: &[u32],
    ahead: usize,
    within: Within,
) -> Result<u32, GpuError> {
    fit_segment(m, ahead)?;
    let (_, _, body) = m.body_parts(B::PROMPT)?;
    body.parts().units.within = Some(within);
    let ran = prompt_pass(m, |m| prompt(m, seg));
    // A call refused ahead of its walk left it.
    let (_, _, body) = m.body_parts(B::PROMPT)?;
    body.parts().units.within = None;
    ran
}
