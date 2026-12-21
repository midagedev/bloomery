//! The V4.1 session: [`Body`] behind the session's traits, planned once by its
//! placement and loaded by gpumodel's constructor ([`Body::open_placed_tiered`]),
//! with the plan's expert tier card hung under the host tier when the
//! placement names one.

mod draft;

pub use draft::{Ds41Draft, open_draft};

use bloomery_gpu::GpuError;
use bloomery_gpu::GpuModel;
use bloomery_gpu::folder::Model;
use bloomery_gpu::host::served::prompt_pass;
use bloomery_gpu_deepseek41::body::{
    self, Body, BodyMeta, FeatureRows, FeatureSink, OpenCfg, PrefillMode, TierOpen,
};
use gguf::Split;
use model::arch::deepseek41::place::PlanInputs;
use model::placement::card_made::CardPhase;
use model::placement::{Machine, Plan};
use runtime::prompt::CallEnd;
use runtime::{Tapped, TappedPrompt, Target};

use crate::{Keep, Open, Prompt, Session, SessionError};

const WHAT: &str = "deepseek41 session";

/// How the V4.1 session opens and feeds a prompt.
#[derive(Clone, Debug)]
pub struct Ds41Cfg {
    /// The body's and the placement's levers.
    pub open: OpenCfg,
    /// The prompt schedule the open prepares for: the body's own
    /// (`BLOOMERY_PREFILL`), or steps for a caller that feeds the prompt
    /// outside the prompt call (the finite probe).
    pub feed: PrefillMode,
    /// Time each layer-batch's card work with events (`BLOOMERY_STEP_STATS`);
    /// the batch's buffers are made with the events.
    pub card_timing: bool,
}

impl Open for Body {
    type Cfg = Ds41Cfg;
    type Inputs = PlanInputs;

    fn inputs(file: &Split) -> Result<PlanInputs, GpuError> {
        PlanInputs::read(file).map_err(|e| GpuError::plan(WHAT, e))
    }

    /// The page the binary read for the host-capable room, when it read one; a plan under
    /// `spill` or `all` without it refuses by name (`PlanInputs::kv_host_bytes`). The host room
    /// the binary stated, when it stated one, replaces the room read from this machine
    /// ([`OpenCfg::state_room`]).
    fn configure_inputs(inputs: &mut PlanInputs, cfg: &Ds41Cfg) -> Result<(), GpuError> {
        inputs.kv_host_page = inputs.kv_host_page.or(cfg.open.kv_host_page);
        if cfg.open.body.comp_kv != model::arch::kv_quant::KvSideFmt::F16 {
            inputs.kv = inputs.kv.with_comp_kv(cfg.open.body.comp_kv);
        }
        cfg.open.state_room(inputs);
        Ok(())
    }

    fn layer_count(inputs: &PlanInputs) -> usize {
        inputs.model.layers
    }

    /// The plan on `machine`, refused unless its layers sit on one card: the
    /// chain runs on one.
    fn plan<'a>(
        inputs: &'a PlanInputs,
        machine: &'a Machine,
        ctx: usize,
        cfg: &Ds41Cfg,
    ) -> Result<Plan<'a>, GpuError> {
        if machine.cards.len() != 1 {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "the placement puts the layers on {} cards; the chain runs on one",
                    machine.cards.len()
                ),
            });
        }
        let ctx = u64::try_from(ctx).map_err(|_| GpuError::Shape {
            what: WHAT,
            detail: format!("a context of {ctx} positions passes u64"),
        })?;
        inputs
            .plan(machine, ctx, &cfg.open.place)
            .map_err(|e| GpuError::plan(WHAT, e))
    }

    /// The stage card, card 0, and the plan's expert tier cards
    /// ([`TierOpen::of_machine`]).
    fn open(
        file: Model,
        inputs: &PlanInputs,
        plan: &Plan<'_>,
        cfg: &Ds41Cfg,
    ) -> Result<GpuModel<Body>, GpuError> {
        let meta = BodyMeta {
            hp: inputs.hp.clone(),
            levers: cfg.open.body,
        };
        Body::open_placed_tiered(
            crate::split_of(file, WHAT)?,
            plan,
            0,
            TierOpen::of_machine(plan.machine)?,
            &meta,
        )
    }

    /// The batch's buffers under the batched schedule (with the card-timing
    /// events when asked); none under steps.
    fn prepare(m: &mut GpuModel<Body>, cfg: &Ds41Cfg) -> Result<bool, GpuError> {
        if cfg.feed != PrefillMode::Batch {
            return Ok(false);
        }
        body::prepare_prefill(m)?;
        if m.body(WHAT)?.prefill_mode() != PrefillMode::Batch {
            return Ok(false);
        }
        if cfg.card_timing {
            let (gpu, _, b) = m.body_parts(WHAT)?;
            b.set_prefill_card_timing(gpu, true)?;
        }
        Ok(true)
    }
}

impl Prompt for Body {
    /// Under the body's `BLOOMERY_PREFILL`: the prompt call's batches
    /// ([`body::prefill`], one residency pass: [`prompt_pass`]), or one step per id
    /// with one readback after the last, the host tier's route trace told the
    /// call's positions first. A batched call while a route trace is attached
    /// is refused by name.
    fn prompt(m: &mut GpuModel<Body>, ids: &[u32]) -> Result<u32, GpuError> {
        match m.body(WHAT)?.prefill_mode() {
            PrefillMode::Batch if m.body(WHAT)?.hybrid().route_traced() => Err(GpuError::Shape {
                what: WHAT,
                detail: "a batched prompt call while a route trace is attached: the trace \
                         records the step feed (BLOOMERY_PREFILL=steps)"
                    .to_string(),
            }),
            PrefillMode::Batch => prompt_pass(m, |m| body::prefill(m, ids)),
            PrefillMode::Steps => {
                let pos = m.pos();
                m.body_parts(WHAT)?
                    .2
                    .hybrid_mut()
                    .route_prompt(pos, ids.len())?;
                m.step(ids)
            }
        }
    }

    /// [`Prompt::prompt`], an unread call of batches with no head
    /// ([`body::prefill_unread`]); the steps run their heads whatever the end.
    fn prompt_call(
        m: &mut GpuModel<Body>,
        ids: &[u32],
        end: CallEnd,
    ) -> Result<Option<u32>, GpuError> {
        let batched = m.body(WHAT)?.prefill_mode() == PrefillMode::Batch;
        if end == CallEnd::Unread && batched && !m.body(WHAT)?.hybrid().route_traced() {
            return prompt_pass(m, |m| body::prefill_unread(m, ids)).map(|()| None);
        }
        Self::prompt(m, ids).map(Some)
    }
}

impl Keep for Body {
    /// [`Body::keep_point`].
    fn keepable(m: &GpuModel<Body>, n: u32) -> u32 {
        m.body(WHAT)
            .map_or(0, |b| u32::try_from(b.keep_point(n as usize)).unwrap_or(0))
    }

    fn cut(m: &mut GpuModel<Body>, n: u32) -> Result<(), GpuError> {
        m.rollback(n)
    }
}

impl Tapped for Session<Body> {
    fn tap_width(&self) -> usize {
        self.model().body(WHAT).map_or(0, Body::feature_width)
    }

    /// [`Body::read_features`] of the last call's first `rows` rows.
    fn taps(&mut self, rows: usize) -> Result<&[f32], SessionError> {
        let (gpu, _, b) = self.model_mut().body_parts(WHAT)?;
        Ok(b.read_features(gpu, rows)?.values)
    }
}

impl TappedPrompt for Session<Body> {
    /// The tap is built at the draft's open ([`open_draft`]) for its layers;
    /// a different set is refused by name.
    fn set_taps(&mut self, layers: &[usize]) -> Result<(), SessionError> {
        match self.model().body(WHAT)?.feature_layers() {
            Some(held) if held == layers => Ok(()),
            Some(held) => Err(SessionError::Refused(format!(
                "{WHAT}: the feature tap reads the layers {held:?}, not {layers:?}"
            ))),
            None => Err(SessionError::Refused(format!(
                "{WHAT}: no feature tap: open_draft attaches it before the target's first capture"
            ))),
        }
    }

    /// [`Target::prompt`] with the feature tap's rows handed to `sink` (the
    /// first position they hold, then one row a position): under the batched
    /// schedule the rows of the call's last `window` positions, per batch
    /// ([`body::prefill_with`]); under steps every position's, after its
    /// step, the host tier's route trace told the call's positions first as
    /// [`Prompt::prompt`] tells it. The argmax after the last id. A sink's
    /// error ends the call and comes back as it was.
    fn prompt_tapped(
        &mut self,
        ids: &[u32],
        window: usize,
        sink: &mut dyn FnMut(u32, &[f32]) -> Result<(), SessionError>,
    ) -> Result<u32, SessionError> {
        let mut refused = None;
        let called = self.feed_tapped(ids, window, &mut |first, rows| {
            sink(first, rows).map_err(|e| {
                refused = Some(e);
                GpuError::State {
                    what: WHAT,
                    missing: "a feature sink that took the rows",
                }
            })
        });
        match refused {
            Some(e) => Err(e),
            None => {
                let next = called?;
                self.card_check(CardPhase::FirstPrompt)?;
                Ok(next)
            }
        }
    }
}

impl Session<Body> {
    /// The prompt call of [`TappedPrompt::prompt_tapped`], its sink's errors
    /// the body's.
    fn feed_tapped(
        &mut self,
        ids: &[u32],
        window: usize,
        sink: FeatureSink<'_>,
    ) -> Result<u32, SessionError> {
        self.idle("prompt")?;
        let _busy = self.model().prompt_busy();
        match self.model().body(WHAT)?.prefill_mode() {
            PrefillMode::Batch => {
                let rows = FeatureRows { window, sink };
                Ok(prompt_pass(self.model_mut(), |m| {
                    body::prefill_with(m, ids, Some(rows))
                })?)
            }
            PrefillMode::Steps => {
                let pos = self.pos();
                self.model_mut()
                    .body_parts(WHAT)?
                    .2
                    .hybrid_mut()
                    .route_prompt(pos, ids.len())?;
                let mut next = None;
                for &id in ids {
                    let pos = self.pos();
                    next = Some(self.model_mut().step(&[id])?);
                    let (gpu, _, b) = self.model_mut().body_parts(WHAT)?;
                    sink(pos, b.read_features(gpu, 1)?.values)?;
                }
                next.ok_or_else(|| SessionError::Refused("a prompt of no ids".into()))
            }
        }
    }
}
