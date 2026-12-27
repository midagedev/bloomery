//! The long prompt's walks of whole layers (`BLOOMERY_BULK_PROMPT`): every routed expert read on the card,
//! each layer's off-card ones copied there a layer ahead ([`bloomery_gpu::host::bulk_layers`]).
//!
//! The units' pass ([`super::walk_pass`]) reads each hosted layer's host experts once a unit of 512 rows,
//! on the host. A walk here reads them once whatever its rows, over the link, and the host computes nothing.
//! So a call of [`BULK_LEAST`](model::arch::hy4::bulk::BULK_LEAST) ids or more runs as such walks alone, as
//! few and as even as they come ([`bulk_walk`]), and a shorter one as units alone.
//!
//! A walk is the whole-card pass's order over the placed pass's buffers: layer by layer, the engram site's
//! and the attention's chunks over every row, then the feed-forward units, whose routed slots read the
//! card's stacks and the segment the layer's copies landed in ([`Experts::Landed`]). It leaves the stores,
//! the engram history, the position, the head's input and an armed draft's tap as the units' pass does. Its
//! rows are those of a load that holds every expert on the card, at the same chunks and units, bit for bit;
//! the units' pass sums the host's experts with the host's kernels, so its rows differ from these by
//! rounding.
//!
//! What is as wide as a walk (the streams, the positions, the rope rows, the n-gram rows) lies in the pass's
//! own buffers up to its rows, and past them in room the card's experts lend beside the segments
//! ([`WideRows`]). Where they lend the segments alone, the walks are the pass's rows.
//!
//! The copies choose no expert for the card, as the units' pass does while it streams. A call that begins a
//! sequence therefore has the card's experts chosen behind it, by what its last rows routed to
//! ([`bloomery_gpu::host::reseat`]).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bloomery_gpu::hc_ident::HC;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::bulk::{BulkCfg, BulkStats, HeldFailure, LoanLayer, LoanStep, Rooms};
use bloomery_gpu::host::bulk_layers::{BulkCall, BulkLayers, LayersCfg, Seats};
use bloomery_gpu::host::reseat::{Reseated, RowTail};
use bloomery_gpu::media::CallRows;
use bloomery_gpu::pass_call::{PassCall, Unit};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::hy4::bulk::{
    BULK_LEAST, BULK_SEGMENTS, BULK_STAGE_GROUP, BULK_STAGE_GROUPS, BULK_WALK_ROWS, bulk_walk,
};
use model::arch::names::routed_stacks;
use runtime::reseat::{Policy, ROWS, TOKENS};

use super::super::{
    Cfg, Env, Experts, N_EXPERT, N_USED, Prompt, Span, Turn, attention, chunks, engram, ffn, shape,
};
use super::{PASS, PlacedPass, enqueue_last};
use crate::body::{Body, ENGRAM_W, ROPE};

/// The placed side a walk of whole layers stands on.
const SIDE: GpuError = GpuError::State {
    what: PASS,
    missing: "a placed load with its prompt pass",
};

// The pick behind a call reads its last [`ROWS`] rows ([`RowTail`]): a call of the least ids has as many of
// its own, so it reads none of another call's.
const _: () = assert!(BULK_LEAST >= ROWS);

/// Where the copies of whole layers land, in how many segments, from how many ids a call streams them and
/// how many rows a walk holds at most.
#[derive(Clone, Copy, Debug)]
pub struct BulkArm {
    pub seats: Seats,
    pub segments: usize,
    pub least: usize,
    pub most: usize,
    pub lane: BulkCfg,
}

impl BulkArm {
    /// What a load that serves takes: segments and wide rows lent of the card's experts.
    #[must_use]
    pub fn lent() -> BulkArm {
        BulkArm {
            seats: Seats::Lent,
            segments: BULK_SEGMENTS,
            least: BULK_LEAST,
            most: BULK_WALK_ROWS,
            lane: BulkCfg {
                group: BULK_STAGE_GROUP,
                groups: BULK_STAGE_GROUPS,
                ..BulkCfg::default()
            },
        }
    }
}

/// What the walks of whole layers since the last reading took ([`Body::take_bulk`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct BulkTook {
    pub ids: usize,
    pub walks: usize,
    /// The host's walls until the first copy was asked for, over the walks, and until the lent slots' way
    /// back was asked for.
    pub open: Duration,
    pub walk: Duration,
    pub back: Duration,
    /// What the copy lane did, the way back with it.
    pub lane: BulkStats,
}

/// The owner of a load's walks of whole layers. Held for the load's life.
pub(crate) struct BulkPrompt {
    layers: BulkLayers,
    least: usize,
    most: usize,
    /// The layers whose experts a walk copies, in order.
    hosted: Vec<usize>,
    /// The picks of a call's last rows, a plane a hosted layer.
    tail: RowTail,
    /// The call that runs, and its loan once its first walk opened it.
    asked: Asked,
    open: Option<Open>,
    /// Why the last long call was not the widest walks, and whether that was said.
    went: Option<(String, bool)>,
    took: BulkTook,
    did: Option<Reseated>,
}

/// A call's walks: how many, the rows each holds at most, and whether the call begins a sequence.
#[derive(Clone, Copy, Debug, Default)]
struct Asked {
    walks: usize,
    rows: usize,
    begins: bool,
}

/// An open call's copies and the rows it borrowed.
struct Open {
    call: BulkCall,
    wide: Option<WideRows>,
}

/// The buffers of a walk that are as wide as it (the prompt batch's), cut from a call's borrowed room.
struct WideRows {
    cap: usize,
    hs: [DeviceBuffer<f32>; 2],
    pos: DeviceBuffer<u32>,
    keys: DeviceBuffer<u32>,
    bases: DeviceBuffer<u32>,
    cs: [DeviceBuffer<f32>; 2],
    e_rows: Vec<DeviceBuffer<f32>>,
    e_valid: Vec<DeviceBuffer<f32>>,
}

/// The lengths of [`WideRows`]' buffers, words all: one of the two streams, the positions (and the key
/// counts), the chunks' first positions, one rope base's rows, one site's rows and its mask.
struct WideLens {
    streams: usize,
    pos: usize,
    bases: usize,
    rope: usize,
    site: usize,
    mask: usize,
    sites: usize,
}

impl WideLens {
    fn of(p: &Prompt, rows: usize) -> WideLens {
        WideLens {
            streams: rows * HC * p.hidden,
            pos: rows,
            bases: rows.div_ceil(p.cfg.q_rows),
            rope: rows * ROPE,
            site: rows * p.cols * ENGRAM_W,
            mask: rows * p.cols,
            sites: p.buf.e_rows.len(),
        }
    }

    /// The bytes of a room the buffers are cut from.
    fn bytes(&self) -> usize {
        let of = Rooms::taken::<f32>;
        2 * (of(self.streams) + of(self.pos) + of(self.rope))
            + of(self.bases)
            + self.sites * (of(self.site) + of(self.mask))
    }
}

impl WideRows {
    /// The buffers of a walk of `rows` rows of `p`, of what `room` has left. They hold what lay there: a
    /// walk writes every row it reads.
    fn take(room: &mut Rooms, p: &Prompt, rows: usize) -> Result<WideRows, GpuError> {
        let n = WideLens::of(p, rows);
        let mut sites = |len: usize| -> Result<Vec<DeviceBuffer<f32>>, GpuError> {
            (0..n.sites).map(|_| room.take(len)).collect()
        };
        let (e_rows, e_valid) = (sites(n.site)?, sites(n.mask)?);
        Ok(WideRows {
            cap: rows,
            e_rows,
            e_valid,
            hs: [room.take(n.streams)?, room.take(n.streams)?],
            pos: room.take(n.pos)?,
            keys: room.take(n.pos)?,
            bases: room.take(n.bases)?,
            cs: [room.take(n.rope)?, room.take(n.rope)?],
        })
    }

    /// Swap these rows and their count with `p`'s: before a walk its own, after it the pass's back.
    fn swap(&mut self, p: &mut Prompt) {
        std::mem::swap(&mut self.cap, &mut p.cfg.cap);
        let buf = &mut p.buf;
        std::mem::swap(&mut self.hs, &mut buf.hs);
        std::mem::swap(&mut self.pos, &mut buf.pos);
        std::mem::swap(&mut self.keys, &mut buf.keys);
        std::mem::swap(&mut self.bases, &mut buf.bases);
        std::mem::swap(&mut self.cs, &mut buf.cs);
        std::mem::swap(&mut self.e_rows, &mut buf.e_rows);
        std::mem::swap(&mut self.e_valid, &mut buf.e_valid);
    }
}

/// The spans of `t` rows `step` at a time over the streams' buffer `cur`.
fn spans(cur: usize, t: usize, step: usize) -> impl Iterator<Item = Span> {
    chunks(t, step).enumerate().map(move |(index, rows)| Span {
        cur,
        r0: rows.start,
        index,
        n: rows.len(),
    })
}

impl BulkPrompt {
    /// One walk of the open call, the loan opened before its first and given back behind its last or behind
    /// one that failed: no view of the borrowed room outlives it.
    fn walk(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        body: &mut Body,
        head: &mut Head,
        (u, media): (Unit<'_>, Option<&CallRows<'_>>),
    ) -> Result<(), GpuError> {
        let t0 = Instant::now();
        let mut open = match self.open.take() {
            Some(open) => open,
            None => {
                let open = self.lend(gpu, body)?;
                self.took.open += t0.elapsed();
                open
            }
        };
        let t1 = Instant::now();
        let ran = self.enqueue((gpu, w), body, head, (u, media), &mut open);
        self.took.walk += t1.elapsed();
        if ran.is_ok() {
            self.took.ids += u.ids.len();
            self.took.walks += 1;
            if !u.last {
                self.open = Some(open);
                return Ok(());
            }
        }
        let t2 = Instant::now();
        let Open { call, wide } = open;
        drop(wide);
        let ran = self.layers.close(gpu, call, ran);
        self.took.back += t2.elapsed();
        ran
    }

    /// The segments of the call's walks borrowed, the rows of walks wider than the pass's beside them, and
    /// the first copies on their way.
    fn lend(&mut self, gpu: &Gpu, body: &Body) -> Result<Open, GpuError> {
        let (Some(placed), Some(pass)) = (body.placed.as_ref(), body.pass.as_deref()) else {
            return Err(SIDE);
        };
        let hybrid = &placed.shell.hybrid;
        let machine = hybrid.swap().ok_or(GpuError::State {
            what: PASS,
            missing: "the residency machine whose slots a long prompt borrows",
        })?;
        let Asked { walks, rows, .. } = self.asked;
        let prompt = &pass.prompt;
        let wide = rows > prompt.cfg.cap;
        let beside = if wide {
            WideLens::of(prompt, rows).bytes()
        } else {
            0
        };
        let visits = self.hosted.repeat(walks);
        let whole = visits.len();
        let (call, mut room) = self.layers.open_beside(
            machine,
            hybrid.slots(),
            gpu.stream(),
            (visits, whole),
            |l| placed.side.n_card(l),
            beside,
        )?;
        let wide = wide.then(|| WideRows::take(&mut room, prompt, rows));
        match wide.transpose() {
            Ok(wide) => Ok(Open { call, wide }),
            Err(e) => self.layers.close(gpu, call, Err(e)),
        }
    }

    /// The launches of the walk `u`: its host side staged, the layers, and behind the call's last row the
    /// head.
    fn enqueue(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        body: &mut Body,
        head: &mut Head,
        (u, media): (Unit<'_>, Option<&CallRows<'_>>),
        open: &mut Open,
    ) -> Result<(), GpuError> {
        if body.taps.is_some() {
            return Err(GpuError::shape(PASS, "taps are armed: a pass does not tap"));
        }
        let pass = body.pass.as_deref_mut().ok_or(SIDE)?;
        if let Some(wide) = open.wide.as_mut() {
            wide.swap(&mut pass.prompt);
        }
        let ran = self.enqueue_layers((gpu, w), body, head, (u, media), &mut open.call);
        if let Some(wide) = open.wide.as_mut() {
            let pass = body.pass.as_deref_mut().ok_or(SIDE)?;
            wide.swap(&mut pass.prompt);
        }
        ran
    }

    /// [`BulkPrompt::enqueue`] over the rows the prompt batch holds.
    fn enqueue_layers(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        body: &mut Body,
        head: &mut Head,
        (u, media): (Unit<'_>, Option<&CallRows<'_>>),
        call: &mut BulkCall,
    ) -> Result<(), GpuError> {
        let Body {
            sh,
            layers,
            k,
            stores,
            host,
            rope_rows,
            placed,
            pass,
            tap: draft,
            ..
        } = body;
        let side = &placed.as_ref().ok_or(SIDE)?.side;
        let PlacedPass {
            prompt,
            ahead,
            routes,
            ..
        } = pass.as_deref_mut().ok_or(SIDE)?;
        let (t, pos0) = (u.ids.len(), u.at);
        if t == 0 || t > prompt.cfg.cap {
            return Err(shape(format!(
                "a walk of {t} rows in buffers of {}",
                prompt.cfg.cap
            )));
        }
        let stream = gpu.stream();
        prompt.keep_sel = draft.is_some();
        prompt.turns = 0;
        // The host serves no expert beside this walk.
        ahead.stage(host, prompt, stream, sh, (u.ids, pos0), (media, true))?;
        let env = Env {
            gpu,
            w,
            sh: *sh,
            layers,
            k,
            rope_rows,
            pos0: Some(pos0 as usize),
        };
        let (q, unit) = (prompt.cfg.q_rows, prompt.cfg.ffn_rows);
        let mut cur = 0usize;
        // The visits of this walk the segments landed for.
        let mut visit = 0;
        for (l, layer) in layers.iter().enumerate() {
            if let Some((site, _)) = layer.engram.as_ref() {
                ahead.site(host, prompt, stream, (*site, t, pos0))?;
                for sp in spans(cur, t, q) {
                    engram(&env, prompt, l, sp)?;
                }
                cur ^= 1;
            }
            for sp in spans(cur, t, q) {
                attention(&env, stores, prompt, l, sp, Turn::default())?;
            }
            cur ^= 1;
            let ring = if side.hosted(l) {
                Some(self.layers.land(call, stream, l)?)
            } else {
                None
            };
            for sp in spans(cur, t, unit) {
                let Some(ring) = &ring else {
                    ffn(&env, prompt, l, sp, Turn::default(), Experts::Stacks)?;
                    continue;
                };
                let n_card = side.n_card(l);
                let at = Experts::Landed {
                    ring,
                    n_card,
                    kept: routes.of_mut(PASS, l, n_card)?,
                };
                ffn(&env, prompt, l, sp, Turn::default(), at)?;
                if self.asked.begins {
                    let rows = (visit, pos0 + sp.r0 as u32, sp.n);
                    self.tail.keep(stream, rows, &prompt.buf.ids)?;
                }
            }
            if ring.is_some() {
                self.layers.read(call, stream)?;
                visit += 1;
            }
            cur ^= 1;
        }
        if u.last {
            let taps = (&**stores, draft.as_mut());
            enqueue_last(&env, (&*prompt, cur), (t, pos0), taps, head)?;
        }
        Ok(())
    }
}

/// The call of `n` ids from `model`'s position as walks of `rows` rows of whole layers
/// ([`Body::whole_walk`]), inside the residency pass its caller opened: the token behind the last row, and
/// behind a call that begins a sequence the card's experts chosen again.
pub(super) fn whole_call(
    model: &mut GpuModel<Body>,
    (pass, what): (&PassCall<'_>, &'static str),
    (n, rows): (usize, usize),
    media: Option<&CallRows<'_>>,
) -> Result<Option<u32>, GpuError> {
    let start = model.pos();
    let begins = model.body_parts(what)?.2.begin_whole(start, (n, rows))?;
    let token = pass.held(model, rows, |gpu, w, body, head, u| {
        // Out of the body while the walk borrows it, and back whatever the walk returned.
        let mut bulk = body.bulk.take().ok_or(SIDE)?;
        let ran = bulk.walk((gpu, w), body, head, (u, media));
        body.bulk = Some(bulk);
        ran
    })?;
    if begins {
        let (gpu, _, body) = model.body_parts(what)?;
        if let Err(e) = body.reseat_behind(gpu.stream()) {
            // The caller gets no token for the rows the stores took: the call failed part-way, and a reset
            // is what follows it.
            body.held = u32::MAX;
            return Err(e);
        }
    }
    Ok(token)
}

impl Body {
    /// Whether long prompts stream whole layers of experts, as `set` asks (`BLOOMERY_BULK_PROMPT`): unset,
    /// wherever the load can. The load line's words. Load-time only, once every other buffer is made.
    ///
    /// # Errors
    /// By name: `on` where the load cannot. Unset there, or where making the buffers fails (the line names
    /// it), every prompt runs the units.
    pub fn arm_bulk(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        set: Option<bool>,
    ) -> Result<String, GpuError> {
        self.settle_bulk()?;
        self.bulk = None;
        if set == Some(false) {
            return Ok("bulk_prompt=off (set)".to_owned());
        }
        let made = match self.fit_bulk(gpu, w, BulkArm::lent()) {
            Err(e) if set.is_none() => Err(e.to_string()),
            made => made?,
        };
        match made {
            Ok(words) => {
                let why = if set.is_some() { "set" } else { "default" };
                Ok(format!("bulk_prompt=on ({why}) {words}"))
            }
            Err(why) if set.is_some() => Err(GpuError::shape(
                PASS,
                format!("{}=on: {why}", bloomery_levers::BULK_PROMPT),
            )),
            Err(why) => Ok(format!("bulk_prompt=off ({why})")),
        }
    }

    /// [`Body::arm_bulk`]'s `on`, at `arm`: a gate's.
    ///
    /// # Errors
    /// By name, where the load cannot.
    pub fn arm_bulk_at(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        arm: BulkArm,
    ) -> Result<String, GpuError> {
        self.settle_bulk()?;
        self.bulk = None;
        self.fit_bulk(gpu, w, arm)?
            .map_err(|why| GpuError::shape(PASS, why))
    }

    /// The owner made at `arm`: its sizes, or why the load cannot. A failure leaves none armed.
    fn fit_bulk(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        arm: BulkArm,
    ) -> Result<Result<String, String>, GpuError> {
        let no = |why: &str| Ok(Err(why.to_owned()));
        let Some(placed) = self.placed.as_ref() else {
            return no("the whole model is on the card");
        };
        let Some(pass) = self.pass.as_deref() else {
            return no("the load steps its prompt");
        };
        let side = &placed.side;
        let hosted = side.hosted_set();
        if hosted.is_empty() {
            return no("every routed expert is on the card");
        }
        if let Some(l) = hosted.iter().find(|&&l| side.n_card(l) == 0) {
            return Ok(Err(format!("layer {l} holds no expert on the card")));
        }
        let Some(source) = placed.shell.glue.source_shared() else {
            return no("no residency machine to borrow slots from");
        };
        let Cfg { cap, ffn_rows, .. } = pass.prompt.cfg;
        // A walk is whole units, and one no wider than the pass's borrows no rows.
        let most = arm.most - arm.most % ffn_rows;
        let wide = if most > cap {
            WideLens::of(&pass.prompt, most).bytes()
        } else {
            0
        };
        let lenders: Vec<LoanLayer> = hosted
            .iter()
            .map(|&layer| LoanLayer {
                layer,
                stacks: routed_stacks(layer).to_vec(),
            })
            .collect();
        let cfg = LayersCfg {
            seats: arm.seats,
            experts: N_EXPERT,
            layers: self.layers.len(),
            segments: arm.segments,
            lane: arm.lane,
        };
        let layers = match BulkLayers::with_beside(gpu, w, source, &lenders, (cfg, wide))? {
            Ok(layers) => layers,
            Err(why) => return Ok(Err(why)),
        };
        let need = layers.need();
        self.bulk = Some(Box::new(BulkPrompt {
            layers,
            least: arm.least,
            most,
            tail: RowTail::new(gpu, hosted.len(), N_USED)?,
            hosted,
            asked: Asked::default(),
            open: None,
            went: None,
            took: BulkTook::default(),
            did: None,
        }));
        Ok(Ok(format!(
            "lent_bytes={need} wide_bytes={wide} walk_rows={} least={}",
            most.max(cap),
            arm.least
        )))
    }

    /// The fewest ids of a call that streams whole layers; `None` where none is armed.
    #[must_use]
    pub fn bulk_least(&self) -> Option<usize> {
        Some(self.bulk.as_deref()?.least)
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

    /// What the pick behind the last call that began a sequence did; `None` where none ran since the last
    /// reading.
    pub fn take_bulk_reseat(&mut self) -> Option<Reseated> {
        self.bulk.as_deref_mut()?.did.take()
    }

    /// Why long prompts stopped running as the widest walks of whole layers, and what they run as: read
    /// once.
    pub fn bulk_went(&mut self) -> Option<String> {
        let (why, said) = self.bulk.as_deref_mut()?.went.as_mut()?;
        (!std::mem::replace(said, true)).then(|| why.clone())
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
        let bulk = self.bulk.as_deref_mut()?;
        let last = *bulk.hosted.last()?;
        Some(bulk.layers.hold_failures(last))
    }

    /// A gate's read of the card's experts ([`BulkLayers::card_digests`]). Refused by name: a load with no
    /// long prompt armed.
    pub fn card_digests(&mut self, gpu: &Gpu) -> Result<BTreeMap<(usize, u32), u64>, GpuError> {
        let (Some(bulk), Some(placed)) = (self.bulk.as_deref_mut(), self.placed.as_ref()) else {
            return Err(SIDE);
        };
        let machine = placed.shell.hybrid.swap().ok_or(SIDE)?;
        bulk.layers.card_digests(machine, gpu.stream())
    }

    /// Wait until the slots the last long prompt lent hold their experts again ([`BulkLayers::settle`]):
    /// before anything reads or moves the card's experts.
    pub(crate) fn settle_bulk(&mut self) -> Result<(), GpuError> {
        match self.bulk.as_deref_mut() {
            Some(b) => b.layers.settle(),
            None => Ok(()),
        }
    }

    /// The rows of each walk of a call of `n` ids that streams whole layers; `None` where the units run it:
    /// none armed, a call under the least, and the card's experts too few now to lend the segments
    /// ([`Body::bulk_went`]). The widest walks first, then the pass's own rows, which are the most under a
    /// gate's taps.
    pub(super) fn whole_walk(
        &mut self,
        stream: &CudaStream,
        n: usize,
    ) -> Result<Option<usize>, GpuError> {
        let (Some(bulk), Some(placed), Some(pass)) = (
            self.bulk.as_deref_mut(),
            self.placed.as_ref(),
            self.pass.as_deref(),
        ) else {
            return Ok(None);
        };
        let machine = placed.shell.hybrid.swap().ok_or(SIDE)?;
        let prompt = &pass.prompt;
        let Cfg { cap, ffn_rows, .. } = prompt.cfg;
        let wide = (bulk.most > cap && prompt.taps.is_none()).then_some(bulk.most);
        let mut went = None;
        for most in wide.into_iter().chain([cap]) {
            let Some(rows) = bulk_walk(n, bulk.least, (most, ffn_rows)) else {
                continue;
            };
            let beside = if rows > cap {
                WideLens::of(prompt, rows).bytes()
            } else {
                0
            };
            let Some(why) = bulk.layers.short_beside(machine, stream, beside)? else {
                let narrow = |why: String| format!("long prompts walk {cap} rows at a time: {why}");
                bulk.note(went.map(narrow));
                return Ok(Some(rows));
            };
            went = Some(why);
        }
        if let Some(why) = went {
            let units = format!("long prompts share the experts with the host: {why}");
            bulk.note(Some(units));
        }
        Ok(None)
    }

    /// Begin a call of `n` ids at `start` in walks of `rows`: whether it begins a sequence, which is read
    /// once, before anything of the call runs.
    fn begin_whole(&mut self, start: u32, (n, rows): (usize, usize)) -> Result<bool, GpuError> {
        let (Some(bulk), Some(placed)) = (self.bulk.as_deref_mut(), self.placed.as_mut()) else {
            return Err(SIDE);
        };
        let begins = !placed.shell.hybrid.call_history(start);
        let end = u32::try_from(n)
            .ok()
            .and_then(|n| start.checked_add(n))
            .ok_or_else(|| shape(format!("{n} ids from {start} pass u32")))?;
        bulk.asked = Asked {
            walks: n.div_ceil(rows),
            rows,
            begins,
        };
        if begins {
            bulk.tail.open(start..end)?;
        }
        Ok(begins)
    }

    /// The card's experts by the rows the call just routed ([`bloomery_gpu::host::reseat`]): the lent slots
    /// hold theirs again first, and a move is made that pays back within [`TOKENS`] tokens.
    fn reseat_behind(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        let (Some(bulk), Some(placed)) = (self.bulk.as_deref_mut(), self.placed.as_mut()) else {
            return Err(SIDE);
        };
        bulk.layers.settle()?;
        bulk.tail.close()?;
        let (tail, hosted) = (&bulk.tail, &bulk.hosted);
        bulk.did = placed.shell.hybrid.reseat(
            stream,
            (hosted.iter().copied(), N_EXPERT),
            Policy::Pays { tokens: TOKENS },
            |l, counts| {
                let plane = hosted
                    .binary_search(&l)
                    .map_err(|_| shape(format!("a pick of layer {l}, which no walk copied")))?;
                tail.count(&[plane], counts)
            },
        )?;
        Ok(())
    }
}

impl BulkPrompt {
    /// What the call that comes runs as, where it is not the widest walks: said once until it is again.
    fn note(&mut self, why: Option<String>) {
        match why {
            None => self.went = None,
            Some(why) => {
                self.went.get_or_insert((why, false));
            }
        }
    }
}
