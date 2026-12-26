//! Each model's session pieces: its [`crate::Open`], [`crate::Prompt`] and
//! [`crate::Keep`], and the drafts that run beside it. A binary turns on the
//! feature of the model it opens.
//!
//! A body that runs one chain on one card, fed in prompt batches, is one
//! owner's shape: the families that run it ([`solar2`], [`minimaxm3`]) name
//! only what their architecture forces — the plan inputs, the load, the batch
//! and the cut rule — and [`Batch`] holds the rest: the [`Open`] the placement
//! plans by, the [`Prompt`] the batch runs and the [`Keep`] the cut follows.

use std::num::NonZeroUsize;

use bloomery_gpu::folder::Model;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::reseat::Reseated;
use bloomery_gpu::host::served::prompt_pass;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::model::{ChainBody, Rollback, Slots};
use bloomery_gpu::route_dial::RouteDials;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use bloomery_levers::{BonusPick, HostCfg};
use gguf::Split;
use model::arch::kv_quant::KvPair;
use model::arch::place_hybrid::{PlanInputs, RoomPages};
use model::placement::{Machine, Plan, PlanLevers};
use runtime::prompt::CallEnd;
use runtime::seqstate::Kept;

use crate::{Keep, Open, Prompt};

#[cfg(feature = "deepseek41")]
pub mod deepseek41;
#[cfg(feature = "ernie55")]
pub mod ernie55;
#[cfg(feature = "flint")]
pub mod flint;
#[cfg(feature = "glimmer")]
pub mod glimmer;
#[cfg(feature = "glm5next")]
pub mod glm5next;
/// The GLM-5.4 session (`glm_loop`).
#[cfg(feature = "glmloop")]
pub mod glmloop;
#[cfg(feature = "hy4")]
pub mod hy4;
/// Inkling 2's session pieces: the body lives in the gpu crate's own inkling2
/// arch, so they need no feature of their own.
pub mod inkling2;
/// Kimi K3's session pieces: the body lives in the gpu crate's own kimi_k3
/// arch, so they need no feature of their own.
pub mod kimi_k3;
/// The Ling 3.3 Flash session (`bailingmoe3`).
#[cfg(feature = "ling33")]
pub mod ling33;
#[cfg(feature = "mimo2")]
pub mod mimo2;
#[cfg(feature = "minimaxm3")]
pub mod minimaxm3;
#[cfg(feature = "mistral5")]
pub mod mistral5;
#[cfg(feature = "mistrallarge4")]
pub mod mistrallarge4;
/// The muse-spark family's session pieces: the body lives in the gpu crate's
/// own musespark arch, so they need no feature of their own.
pub mod musespark;
/// The qwen3moe family's Qwen3.8 session pieces: the body lives in the gpu
/// crate's own qwen3moe arch, so they need no feature of their own.
pub mod qwen3moe;
/// Raon-1-mini's session pieces: the body lives in the gpu crate's own raon1
/// arch, so they need no feature of their own.
pub mod raon1;
#[cfg(feature = "solar2")]
pub mod solar2;

/// How a hybrid session opens: the placement's levers, the host set's load
/// settings, the residency the load runs under and the batches a prompt group
/// runs layer by layer.
#[derive(Clone, Debug)]
pub struct HybridCfg {
    /// The placement's levers the plan is made under: the card budget.
    pub place: PlanLevers,
    /// The host set's read-in and lock, and the file pages' release.
    pub host: HostCfg,
    /// The adaptive expert residency the load runs ([`Residency::Off`]: the
    /// load's slot map for the model's life).
    pub residency: Residency,
    /// The batches a prompt group runs layer by layer.
    pub group: usize,
    /// The resident sequences charged by the plan before any allocation.
    pub slots: NonZeroUsize,
    /// The pages the run read from the stage card for the K/V levers: the load's plan of inputs
    /// read again from the file counts the rooms' rounding and host pages as the run's did.
    pub pages: RoomPages,
    /// Whether the load carries what a draft needs beside the target, the file's in-file MTP layer
    /// or the body's verify: its card bytes are the plan's reserve ([`Batch::configure_draft`]) and
    /// the body opens by [`Batch::open_placed_drafted`]. A family with neither refuses it by name.
    pub draft: bool,
    /// The caches' storage format (`KvPair::F16` by default), of the layers that keep every
    /// position ([`KvLayout::with_cache_kv`]).
    ///
    /// [`KvLayout::with_cache_kv`]: model::arch::place_hybrid::KvLayout::with_cache_kv
    pub full_kv: KvPair,
    /// The router dials of the decode rows ([`Batch::set_route_dials`]).
    pub route: RouteDials,
    /// The pick of the card's experts behind a prompt ([`Batch::set_reseat`]): the tokens a move has
    /// to pay back within, 0 for none, `None` for the family's own.
    pub reseat: Option<u32>,
}

/// The plan inputs of a hybrid body: the family's own hyperparameters under
/// the common plan.
pub trait HybridInputs {
    /// The layers the file holds.
    fn layers(&self) -> usize;

    /// Take the pages the run read for the K/V levers ([`PlanInputs::set_room_pages`]).
    fn set_room_pages(&mut self, pages: RoomPages);

    /// Apply the caches' format (`KvPair::F16` is a no-op).
    fn set_full_kv(&mut self, kv: KvPair, what: &'static str) -> Result<(), GpuError>;

    /// The plan of the file on `machine` at `ctx` positions under `levers`,
    /// refused by name (`what` the session) when the placement does not hold.
    fn plan_at<'a>(
        &'a self,
        machine: &'a Machine,
        ctx: u64,
        levers: &PlanLevers,
        slots: NonZeroUsize,
        what: &'static str,
    ) -> Result<Plan<'a>, GpuError>;
}

impl<H> HybridInputs for PlanInputs<H> {
    fn layers(&self) -> usize {
        self.model.layers
    }

    fn set_room_pages(&mut self, pages: RoomPages) {
        PlanInputs::set_room_pages(self, pages);
    }

    fn set_full_kv(&mut self, kv: KvPair, what: &'static str) -> Result<(), GpuError> {
        if !kv.is_f16() {
            self.kv = self
                .kv
                .clone()
                .with_cache_kv(kv)
                .map_err(|e| GpuError::plan(what, e))?;
        }
        Ok(())
    }

    fn plan_at<'a>(
        &'a self,
        machine: &'a Machine,
        ctx: u64,
        levers: &PlanLevers,
        slots: NonZeroUsize,
        what: &'static str,
    ) -> Result<Plan<'a>, GpuError> {
        self.plan_with_slots(machine, ctx, levers, slots)
            .map_err(|e| GpuError::plan(what, e))
    }
}

/// A body that runs one chain on one card, fed in prompt batches: what the
/// common [`Open`], [`Prompt`] and [`Keep`] need of a family. The family names
/// its architecture's facts; the impls below hold everything two families
/// already do the same way.
pub trait Batch: ChainBody + Rollback + Sized {
    /// The plan inputs the body is loaded by.
    type Inputs: HybridInputs;
    /// The sequence capability the body actually implements.
    type Sequences: SequenceSlots<Self>;

    /// The session's name in its refusals.
    const WHAT: &'static str;

    /// The plan inputs of `file`.
    fn read(file: &Split) -> Result<Self::Inputs, GpuError>;

    /// Price configuration-dependent buffers before placement; unchanged for a fixed schedule.
    fn configure(_inputs: &mut Self::Inputs, _cfg: &HybridCfg) -> Result<(), GpuError> {
        Ok(())
    }

    /// The body resident by `plan`, which `inputs` made: the layers the plan
    /// puts on the card, the host tier over the routed ones. `file` is a GGUF
    /// split or a checkpoint folder; a body that loads splits alone refuses a
    /// folder by name ([`crate::split_of`]).
    fn open_placed(
        file: Model,
        plan: &Plan<'_>,
        inputs: &Self::Inputs,
        host: HostCfg,
        residency: Residency,
        slots: NonZeroUsize,
    ) -> Result<GpuModel<Self>, GpuError>;

    /// [`Batch::open_placed`] with what a draft needs loaded beside the target: the file's in-file
    /// MTP layer, or the body's verify. A family whose body has neither refuses by name (the
    /// default).
    fn open_placed_drafted(
        _file: Model,
        _plan: &Plan<'_>,
        _inputs: &Self::Inputs,
        _host: HostCfg,
        _residency: Residency,
        _slots: NonZeroUsize,
    ) -> Result<GpuModel<Self>, GpuError> {
        Err(GpuError::plan(
            Self::WHAT,
            "an MTP draft on a family whose body carries no in-file MTP layer",
        ))
    }

    /// The plan inputs with the card bytes a drafted load makes beside its trunk kept out of the
    /// expert budget, called once after [`Batch::configure`] when the load drafts
    /// ([`HybridCfg::draft`]): the in-file MTP layer's and its verify's, or the verify's alone where
    /// the draft is the session's own or a file beside the target. A family whose body verifies no
    /// draft refuses by name (the default).
    fn configure_draft(_inputs: &mut Self::Inputs) -> Result<(), GpuError> {
        Err(GpuError::plan(
            Self::WHAT,
            "an MTP draft on a family whose body carries no in-file MTP layer",
        ))
    }

    /// The router dials `dials` on the load `m`, before any capture; `drafted` says it verifies a
    /// draft, whose rows then take them as the step does. A family on the common routed block
    /// forwards to it (`shared_routed::Routed::set_dials`), one whose own router takes them to that
    /// (ERNIE 5.5); any other refuses a set dial by name (the default).
    fn set_route_dials(
        _m: &mut GpuModel<Self>,
        dials: &RouteDials,
        _drafted: bool,
    ) -> Result<(), GpuError> {
        if dials.any() {
            return Err(GpuError::shape(
                Self::WHAT,
                "a router dial (BLOOMERY_ROUTE_*) on a family whose router takes none",
            ));
        }
        Ok(())
    }

    /// The resident bonus the load runs and why; `None` for a family whose router takes no dial.
    fn route_bonus(_m: &GpuModel<Self>) -> Option<BonusPick> {
        None
    }

    /// Choose the card's experts again behind a prompt that begins a sequence, as `set` asks
    /// ([`HybridCfg::reseat`]). A family on the common prompt walk forwards to it
    /// (`prompt_body::PromptBody::arm_reseat`); any other refuses a set one by name (the default).
    fn set_reseat(_m: &mut GpuModel<Self>, set: Option<u32>) -> Result<(), GpuError> {
        match set {
            None => Ok(()),
            Some(_) => Err(GpuError::shape(
                Self::WHAT,
                "BLOOMERY_RESEAT on a family whose prompts make no such pick",
            )),
        }
    }

    /// The pick a load makes behind such a prompt, in the load line's words; `None` for a family that
    /// makes none.
    fn reseat_word(_m: &GpuModel<Self>) -> Option<String> {
        None
    }

    /// What the pick behind the last prompt call did, read once.
    fn take_reseat(_m: &mut GpuModel<Self>) -> Option<Reseated> {
        None
    }

    /// The prompt batch of `ids` from `at`: the head's row after the last.
    fn batch(
        gpu: &Gpu,
        w: &Weights,
        body: &mut Self,
        head: &mut Head,
        ids: &[u32],
        at: u32,
    ) -> Result<bool, GpuError>;

    /// The batches a prompt group runs layer by layer; whether it made any.
    fn group(m: &mut GpuModel<Self>, g: usize) -> Result<bool, GpuError>;

    /// The prompt of `ids` from the model's position: the argmax after the last. The default runs
    /// the ids as batches ([`Batch::batch`]) in one residency pass. A body with no rows pass
    /// overrides it with the ids stepped one at a time ([`GpuModel::step`]), each step owning its
    /// residency boundary, and its [`Batch::batch`] refuses by name.
    fn prompt(m: &mut GpuModel<Self>, ids: &[u32]) -> Result<u32, GpuError> {
        let what = Self::WHAT;
        let token = prompt_pass(m, |m| {
            m.run_rows(ids.len(), what, |gpu, w, body, head, pos| {
                Self::batch(gpu, w, body, head, ids, pos)
            })
        })?;
        token.ok_or(GpuError::State {
            what,
            missing: "the head's token after the prompt",
        })
    }

    /// [`Prompt::prompt_call`] of the body: the default is [`Batch::prompt`], its head run whatever
    /// the end.
    fn prompt_call(
        m: &mut GpuModel<Self>,
        ids: &[u32],
        end: CallEnd,
    ) -> Result<Option<u32>, GpuError> {
        let _ = end;
        Self::prompt(m, ids).map(Some)
    }

    /// [`Prompt::closes`] of the body: the default is false.
    fn closes(m: &GpuModel<Self>, n: usize) -> Result<bool, GpuError> {
        let _ = (m, n);
        Ok(false)
    }

    /// The positions a cut to `n` keeps: every held position, for a body
    /// whose stores are per position.
    fn keepable(m: &GpuModel<Self>, n: u32) -> u32 {
        crate::keep_positions(m, n)
    }

    /// The rule with its reason: the body's own, for a body that keeps a
    /// prefix only where its state stands.
    fn kept(m: &GpuModel<Self>, n: u32) -> Kept {
        Kept::rule(n, m.pos(), Self::keepable(m, n))
    }

    /// The cut to `n`: back to empty at 0, else the model's rollback.
    fn cut(m: &mut GpuModel<Self>, n: u32) -> Result<(), GpuError> {
        crate::cut_positions(m, n)
    }
}

impl<B: Batch> Open for B {
    type Cfg = HybridCfg;
    type Inputs = B::Inputs;

    fn inputs(file: &Split) -> Result<B::Inputs, GpuError> {
        B::read(file)
    }

    fn configure_inputs(inputs: &mut B::Inputs, cfg: &HybridCfg) -> Result<(), GpuError> {
        inputs.set_room_pages(cfg.pages);
        inputs.set_full_kv(cfg.full_kv, B::WHAT)?;
        B::configure(inputs, cfg)?;
        if cfg.draft {
            B::configure_draft(inputs)?;
        }
        Ok(())
    }

    fn layer_count(inputs: &B::Inputs) -> usize {
        inputs.layers()
    }

    /// The plan on `machine`, refused unless its layers sit on one card: the
    /// chain runs on one. A placement that hangs an expert tier card is
    /// refused by the plan itself where the body serves none
    /// (`PlanInputs::tier_reserve`); a body that serves one hangs it under the
    /// host tier at the load, which refuses more than the host tier serves.
    fn plan<'a>(
        inputs: &'a B::Inputs,
        machine: &'a Machine,
        ctx: usize,
        cfg: &HybridCfg,
    ) -> Result<Plan<'a>, GpuError> {
        <B::Sequences as SequenceSlots<B>>::check(cfg.slots, B::WHAT)?;
        let ctx = one_card_ctx(B::WHAT, machine, ctx)?;
        inputs.plan_at(machine, ctx, &cfg.place, cfg.slots, B::WHAT)
    }

    fn open(
        file: Model,
        inputs: &B::Inputs,
        plan: &Plan<'_>,
        cfg: &HybridCfg,
    ) -> Result<GpuModel<B>, GpuError> {
        <B::Sequences as SequenceSlots<B>>::check(cfg.slots, B::WHAT)?;
        let mut m = if cfg.draft {
            B::open_placed_drafted(file, plan, inputs, cfg.host, cfg.residency, cfg.slots)
        } else {
            B::open_placed(file, plan, inputs, cfg.host, cfg.residency, cfg.slots)
        }?;
        B::set_route_dials(&mut m, &cfg.route, cfg.draft)?;
        B::set_reseat(&mut m, cfg.reseat)?;
        Ok(m)
    }

    /// The configuration's group; the units it needs are made here.
    fn prepare(m: &mut GpuModel<B>, cfg: &HybridCfg) -> Result<bool, GpuError> {
        B::group(m, cfg.group)
    }
}

impl<B: Batch> Prompt for B {
    /// [`Batch::prompt`].
    fn prompt(m: &mut GpuModel<B>, ids: &[u32]) -> Result<u32, GpuError> {
        B::prompt(m, ids)
    }

    /// [`Batch::prompt_call`].
    fn prompt_call(
        m: &mut GpuModel<B>,
        ids: &[u32],
        end: CallEnd,
    ) -> Result<Option<u32>, GpuError> {
        B::prompt_call(m, ids, end)
    }

    /// [`Batch::closes`].
    fn closes(m: &GpuModel<B>, n: usize) -> Result<bool, GpuError> {
        B::closes(m, n)
    }
}

impl<B: Batch> Keep for B {
    /// [`Batch::keepable`].
    fn keepable(m: &GpuModel<B>, n: u32) -> u32 {
        B::keepable(m, n)
    }

    /// [`Batch::kept`].
    fn kept(m: &GpuModel<B>, n: u32) -> Kept {
        B::kept(m, n)
    }

    /// [`Batch::cut`].
    fn cut(m: &mut GpuModel<B>, n: u32) -> Result<(), GpuError> {
        B::cut(m, n)
    }
}

/// The sequence operations a common hybrid seat may offer.
pub trait SequenceSlots<B: ChainBody> {
    /// Whether several resident sequences are backed by body-owned stores.
    const RESIDENT: bool;
    /// Refuse an unsupported count before planning or allocation.
    fn check(slots: NonZeroUsize, what: &'static str) -> Result<(), GpuError>;
    /// Park the planned sequences through the session's actual slot operations.
    fn add(s: &mut crate::Session<B>, slots: NonZeroUsize) -> Result<(), crate::SessionError>;
    /// The number of resident sequences the session currently holds.
    fn count(s: &crate::Session<B>) -> usize;
    /// Select the actual sequence every following call acts on.
    fn select(s: &mut crate::Session<B>, slot: usize) -> Result<(), crate::SessionError>;
}

/// A body that holds one sequence; other slots are refused, not simulated.
pub struct SingleSequence;

impl<B: ChainBody> SequenceSlots<B> for SingleSequence {
    const RESIDENT: bool = false;

    fn check(slots: NonZeroUsize, what: &'static str) -> Result<(), GpuError> {
        if slots.get() != 1 {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "the body holds one sequence, not {} resident slots",
                    slots.get()
                ),
            });
        }
        Ok(())
    }

    fn add(_s: &mut crate::Session<B>, slots: NonZeroUsize) -> Result<(), crate::SessionError> {
        <Self as SequenceSlots<B>>::check(slots, "single-sequence session").map_err(Into::into)
    }

    fn count(_s: &crate::Session<B>) -> usize {
        1
    }

    fn select(_s: &mut crate::Session<B>, slot: usize) -> Result<(), crate::SessionError> {
        if slot == 0 {
            Ok(())
        } else {
            Err(crate::SessionError::Refused(format!(
                "select_slot {slot}: the body holds one sequence"
            )))
        }
    }
}

/// Resident sequences backed by the body's actual parked stores.
pub struct ResidentSequences;

impl<B: Slots<Seq: 'static>> SequenceSlots<B> for ResidentSequences {
    const RESIDENT: bool = true;

    fn check(_slots: NonZeroUsize, _what: &'static str) -> Result<(), GpuError> {
        Ok(())
    }

    fn add(s: &mut crate::Session<B>, slots: NonZeroUsize) -> Result<(), crate::SessionError> {
        s.add_slots(slots.get())
    }

    fn count(s: &crate::Session<B>) -> usize {
        s.slots()
    }

    fn select(s: &mut crate::Session<B>, slot: usize) -> Result<(), crate::SessionError> {
        s.select_slot(slot)
    }
}

/// `ctx` positions as a plan takes them, for a body whose chain runs on one
/// card: refused by name (`what` the body's session) when `machine` puts the
/// layers on any other number of cards or `ctx` passes u64.
pub fn one_card_ctx(what: &'static str, machine: &Machine, ctx: usize) -> Result<u64, GpuError> {
    if machine.cards.len() != 1 {
        return Err(GpuError::Shape {
            what,
            detail: format!(
                "the placement puts the layers on {} cards; the chain runs on one",
                machine.cards.len()
            ),
        });
    }
    u64::try_from(ctx).map_err(|_| GpuError::Shape {
        what,
        detail: format!("a context of {ctx} positions passes u64"),
    })
}

/// [`crate::Keep::cut`] of a body whose recurrent state has its history only
/// in checkpoints ([`GpuModel::cut_checkpointed`]): back to empty at 0 (a
/// reset); else the checkpoint at `n`, any other position refused by name. At
/// the model's own position the body has nothing to take back, unless a call
/// failed part-way and left its stores elsewhere.
pub fn cut_checkpointed<B: Rollback>(m: &mut GpuModel<B>, n: u32) -> Result<(), GpuError> {
    m.cut_checkpointed(n)
}
