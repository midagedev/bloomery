//! The Ling 3.3 session a tool opens with or without a block draft beside it: the common open
//! (`app::Loaded`) under the family's own pricing, the draft's bytes set aside on the plan's card before
//! any expert and its tap attached before the first capture. A binary includes it by `#[path]` beside
//! `shared/quiet.rs`.

use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

use app::arch::HybridCfg;
use app::arch::ling33::dspark::{DraftFile, LingDspark};
use app::{Loaded, OpenArgs, Session};
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::model::StepMode;
use bloomery_gpu::route_dial::RouteDials;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu_gates::GateError;
use bloomery_gpu_gates::generate::stage_pages;
use bloomery_gpu_ling33::draft::features::feature_bytes;
use bloomery_gpu_ling33::{Body, WALK_UNITS};
use bloomery_levers::HostCfg;
use gguf::Split;
use model::arch::kv_quant::KvPair;
use model::arch::ling33::hparams::Hparams;
use model::placement::PlanLevers;
use model::placement::workstation::{self, BlockDraftBytes, CardSpec, reserve_block_draft};

use crate::quiet::Quiet;

/// What a tool asks of the open.
#[derive(Clone)]
pub struct Ask {
    pub card: CardSpec,
    pub ctx: usize,
    pub place: PlanLevers,
    pub host: HostCfg,
    pub residency: Residency,
    pub kv: KvPair,
    /// The router's dials, on the step's rows and a verify's alike.
    pub route: RouteDials,
    /// The pick of the card's experts behind a prompt (`HybridCfg::reseat`).
    pub reseat: Option<u32>,
}

/// The session of `target`, planned for as many sequences, with a verify where asked, and with `room` set aside
/// for what `arm` and a draft make beside the plan's own tensors: the tap's buffers, and the draft's.
fn session<R: RouterEntry>(
    target: Split,
    ask: Ask,
    (slots, verify): (NonZeroUsize, bool),
    room: Option<BlockDraftBytes>,
    arm: impl FnOnce(&mut bloomery_gpu::GpuModel<Body<R>>) -> Result<(), GateError>,
) -> Result<Session<Body<R>>, GateError> {
    let pages = stage_pages(ask.card, &ask.place)?;
    let mut machine = workstation::plan_on(ask.card, Hparams::read(&target)?.n_layer);
    if let Some(room) = room {
        reserve_block_draft(&mut machine, room)?;
    }
    let args = OpenArgs {
        place: "ling33",
        machine: |_| machine.clone(),
        ctx: ask.ctx,
        mode: StepMode::Graph,
        cfg: HybridCfg {
            place: ask.place,
            host: ask.host,
            residency: ask.residency,
            group: WALK_UNITS,
            slots,
            pages,
            draft: verify,
            full_kv: ask.kv,
            route: ask.route,
            reseat: ask.reseat,
        },
    };
    let mut loaded =
        Loaded::<Body<R>>::open(target, args, &mut Quiet)?.ok_or("the open stopped at its plan")?;
    arm(loaded.model_mut())?;
    Ok(loaded.ready(&mut Quiet)?)
}

/// `path`'s session with its verify, and the feature tap of `layers` where any is named.
pub fn verifying<R: RouterEntry>(
    path: &Path,
    ask: Ask,
    layers: &[usize],
) -> Result<Session<Body<R>>, GateError> {
    let target = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let tap = BlockDraftBytes {
        card: feature_bytes(layers.len(), Hparams::read(&target)?.n_embd, WALK_UNITS),
        host: 0,
    };
    session(target, ask, (NonZeroUsize::MIN, true), Some(tap), |m| {
        Ok(bloomery_gpu_ling33::attach_features(m, layers)?)
    })
}

/// `path`'s session as one with no draft beside it opens: no verify, no tap, their room given to experts.
pub fn plain<R: RouterEntry>(path: &Path, ask: Ask) -> Result<Session<Body<R>>, GateError> {
    let target = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    session(target, ask, (NonZeroUsize::MIN, false), None, |_| Ok(()))
}

/// `path`'s session planned for `slots` sequences, with a verify where asked and no tap. It holds the first;
/// `Session::add_slots` makes the others.
pub fn resident<R: RouterEntry>(
    path: &Path,
    ask: Ask,
    (slots, verify): (NonZeroUsize, bool),
) -> Result<Session<Body<R>>, GateError> {
    let target = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    session(target, ask, (slots, verify), None, |_| Ok(()))
}

/// The draft's file at `draft`, held to the target's at `target`.
pub fn draft_file(target: &Path, draft: &Path) -> Result<DraftFile, GateError> {
    let open = |p: &Path| Split::open(p).map_err(|e| format!("open {}: {e}", p.display()));
    Ok(DraftFile::read(
        open(draft)?,
        &Hparams::read(&open(target)?)?,
    )?)
}

/// `path`'s session with `draft` beside it on its card.
///
/// # Safety
/// The draft runs no call after the session is dropped ([`DraftFile::open`]).
pub unsafe fn drafted<R: RouterEntry>(
    path: &Path,
    draft: &DraftFile,
    ask: Ask,
) -> Result<(LingDspark, Session<Body<R>>), GateError> {
    let target = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let rows = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let room = draft.room(WALK_UNITS)?;
    let s = session(target, ask, (NonZeroUsize::MIN, true), Some(room), |m| {
        Ok(draft.arm(m)?)
    })?;
    // SAFETY: this fn's own contract.
    let d = unsafe { draft.open(&s, Arc::new(rows)) }?;
    Ok((d, s))
}
