//! Where the DSpark draft a V4.1 run serves comes from: its file
//! (`BLOOMERY_DSPARK_MODEL`, else the one DSpark file beside the target) and
//! its card (`BLOOMERY_DSPARK_CARD`). The draft
//! itself is the session's (`app::arch::deepseek41::Ds41Draft`).
//!
//! The draft's card is a card of the plan, by its place in the plan's device
//! list (`Place::draft_on`): unset, the first tier card (`--place bp`), else
//! the visible device of the fewest bytes (the stage when it is that card, as
//! on one card or under `gate`; beside plan (a) the 3090, which joins the plan
//! as a reserve-only member and holds no expert); the lever names one card as
//! a `--place` list word names it, found among this process's visible
//! devices. The plan sets the draft's bytes aside on that card before its
//! experts ([`draft_seat`]), and the load opens on that device
//! (`ds41_draft::open_dspark`).

use std::path::{Path, PathBuf};

use bloomery_gpu_gates::GateError;
use bloomery_gpu_gates::generate::{DraftCard, DraftSeat, Place};
use bloomery_gpu_gates::tier::Tier;
use gguf::{Gguf, Split};
use model::arch::dspark::{self, DraftCardBytes, DraftHparams, HeadAt};
use model::placement::{Device, workstation};
use refset::arch::draft::{DSPARK_LEVER, dspark_lever, dspark_pick};

/// The draft file of the target at `target`: `$BLOOMERY_DSPARK_MODEL`, else the one DSpark file
/// beside it ([`dspark_pick`]). The recipes export the first from
/// the V4.1 profile's `DSPARK_MODEL` (`tools/ref/models/deepseek41.sh`), and under
/// `ref-paths.sh`'s fixture tier the fixture's own draft. In the fixture tier the file must be a
/// whole fixture ([`bloomery_gpu_gates::tier`]): a run whose target is a fixture never reads the
/// real draft, whose `target_layers` point past the fixture's layers.
pub fn draft_path(target: &Path) -> Result<PathBuf, GateError> {
    let set = dspark_lever();
    let picked = dspark_pick(set.as_deref().map(Path::new), target).map_err(|e| e.to_string())?;
    let Some((path, _)) = picked else {
        return Err(format!(
            "no DSpark draft beside {}: put its dspark-*.gguf there, or name it with {DSPARK_LEVER}",
            target.display()
        )
        .into());
    };
    let tier = Tier::from_env()?;
    if tier == Tier::Fixture {
        let g = Gguf::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        tier.check_file(&path, g.iter_kv().map(|(k, _)| k))?;
    }
    Ok(path)
}

/// The draft file of the target at `target` ([`draft_path`]) and its hyperparameters, read from its
/// header alone.
pub fn draft_hparams(target: &Path) -> Result<(Split, DraftHparams), GateError> {
    let path = draft_path(target)?;
    let draft = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let hp = DraftHparams::read(&draft)?;
    Ok((draft, hp))
}

/// The draft's card under `place` on this process's devices
/// ([`Place::draft_on`] of `BLOOMERY_DSPARK_CARD`, a flag's override before the
/// environment's value, and the census): its place
/// in the plan's device list, its device, and whether it joins the plan as a
/// reserve-only member.
pub fn draft_card(place: Place) -> Result<DraftCard, GateError> {
    let set = match bloomery_levers::override_of("BLOOMERY_DSPARK_CARD") {
        Some(v) => Some(v.to_owned()),
        None => match std::env::var("BLOOMERY_DSPARK_CARD") {
            Err(std::env::VarError::NotPresent) => None,
            Ok(v) => Some(v),
            Err(e) => return Err(format!("BLOOMERY_DSPARK_CARD: {e}").into()),
        },
    };
    place.draft_on(set.as_deref(), &bloomery_gpu::census()?)
}

/// The seat `place`'s plan makes for the DSpark draft `draft`: its resident
/// bytes ([`draft_bytes`]) reserved on the card it sits on ([`draft_card`]),
/// before any load. A load of the draft always has one: the card is the
/// stage, a tier, or a reserve-only member of the plan.
pub fn draft_seat(place: Place, draft: &Split, target: &Path) -> Result<DraftSeat, GateError> {
    let on = draft_card(place)?;
    Ok(on.seat(draft_bytes(draft, target, head_at(&on))?))
}

/// Where a draft on `card` reads the target's head: in place on the stage card, which holds the
/// target's `output.weight`, and from a copy of its own on any other.
pub fn head_at(card: &DraftCard) -> HeadAt {
    if card.at == Device::Card(0) && !card.holder {
        HeadAt::Target
    } else {
        HeadAt::Own
    }
}

/// The draft's resident bytes on its card from the two files' headers
/// (`model::arch::dspark::card_bytes`, the target's head and mask row read
/// from `target`'s header, the head's bytes counted where `head` makes it a copy).
pub fn draft_bytes(draft: &Split, target: &Path, head: HeadAt) -> Result<u64, GateError> {
    let t = Split::open(target).map_err(|e| format!("open {}: {e}", target.display()))?;
    Ok(plan_bytes(draft, &t, head)?.total())
}

/// The DSpark draft's card bytes from the two files' headers, on the plan's
/// allocation granule ([`workstation::GRANULE`]): the one formula
/// [`draft_bytes`] sums and a load is held to (`ds41_draft::open_dspark`).
pub fn plan_bytes(
    draft: &Split,
    target: &Split,
    head: HeadAt,
) -> Result<DraftCardBytes, GateError> {
    dspark::card_bytes(draft, target, head, workstation::GRANULE)
        .map_err(|e| format!("the DSpark draft's card bytes: {e}").into())
}
