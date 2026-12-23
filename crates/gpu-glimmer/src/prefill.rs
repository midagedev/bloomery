//! The prompt walk: on a load with the prompt pass ([`crate::pass::attach`]) the prompt's ids as
//! units of the pass's rows ([`crate::pass::prompt`]); on a load without it the ids one step each,
//! the captured step's chain, from the model's position ([`prompt_steps`]: the last row's logits
//! are the step's and every store row is what the steps write). Which of the two a load takes is
//! [`PrefillMode`]'s (`BLOOMERY_PREFILL`, [`prefill_mode`]): a load that feeds in batches plans
//! the pass's bytes as its prompt reserve ([`prefill_inputs`]) and takes [`crate::pass::attach`].

use bloomery_gpu::GpuError;
use bloomery_gpu::gemm::BlockOrder;
use bloomery_levers::{Levers, PassMlp};
use model::arch::glimmer::place::PlanInputs;

use crate::body::{GlimmerModel, WHAT, shape};
use crate::pass::{PassShape, pass_bytes, pass_bytes_of};
use crate::wide::DenseArm;

pub use runtime::prompt::PrefillMode;

/// The prompt `ids` from the model's position: the pass's units on a load that made the pass, the
/// steps on one that did not; the argmax after the last. An empty prompt is refused by name.
pub fn prompt(m: &mut GlimmerModel, ids: &[u32]) -> Result<u32, GpuError> {
    if m.body(WHAT)?.pass().is_some() {
        return crate::pass::prompt(m, ids);
    }
    prompt_steps(m, ids)
}

/// Run `ids` one step each from the model's position; the last step's argmax. Refused by name
/// before the first step runs: an empty prompt and an id past the vocabulary (a refused call
/// leaves the stores as it found them, as [`crate::pass::prompt`]'s does).
pub fn prompt_steps(m: &mut GlimmerModel, ids: &[u32]) -> Result<u32, GpuError> {
    refuse_past_vocab(m.body(WHAT)?.vocab, ids, "step")?;
    let mut last = None;
    for &id in ids {
        last = Some(m.step(&[id])?);
    }
    last.ok_or_else(|| shape("an empty prompt: no step to run"))
}

/// `ids` refused by name at the first one past `vocab`: a call's every id is checked before its
/// first `launch` (a unit or a step) runs, so a refused call writes no store row.
pub(crate) fn refuse_past_vocab(vocab: usize, ids: &[u32], launch: &str) -> Result<(), GpuError> {
    match ids
        .iter()
        .enumerate()
        .find(|&(_, &id)| id as usize >= vocab)
    {
        Some((i, id)) => Err(shape(format!(
            "prompt token {id} at index {i} past vocabulary {vocab}: no {launch} ran"
        ))),
        None => Ok(()),
    }
}

/// How a load feeds its prompt, as `levers` read `BLOOMERY_PREFILL` (`Levers::prefill`; unset is
/// `batch`): the feed [`prefill_inputs`] plans for. Refused by name for a word that is neither
/// feed's.
pub fn prefill_mode(levers: &Levers) -> Result<PrefillMode, GpuError> {
    PrefillMode::from_name(levers.prefill()).ok_or_else(|| {
        shape(format!(
            "BLOOMERY_PREFILL={}: batch or steps",
            levers.prefill()
        ))
    })
}

/// The prompt pass a load of `inputs` serves under `levers`: `BLOOMERY_PASS_ROWS` and `BLOOMERY_PASS_MLP`, each unset as
/// [`PassShape::served`] says.
pub fn pass_shape(levers: &Levers, inputs: &PlanInputs) -> Result<PassShape, GpuError> {
    let dense = levers.pass_mlp().map(|w| match w {
        PassMlp::Split => DenseArm::Split,
        PassMlp::Fused => DenseArm::Fused(BlockOrder::Rows),
        PassMlp::FusedTiles => DenseArm::Fused(BlockOrder::Tiles),
    });
    PassShape::served(inputs, levers.pass_rows(), dense)
}

/// `inputs` as a load that feeds its prompt as `prefill` plans with: under
/// [`PrefillMode::Batch`] the pass's bytes of units of up to `rows` rows ([`pass_bytes`]) are the
/// plan's prompt reserve, and the load then makes the pass ([`crate::pass::attach`]); under
/// [`PrefillMode::Steps`] the load makes none and the reserve is 0.
pub fn prefill_inputs(
    inputs: PlanInputs,
    prefill: PrefillMode,
    rows: usize,
) -> Result<PlanInputs, GpuError> {
    let reserve = match prefill {
        PrefillMode::Batch => pass_bytes(&inputs, rows)?,
        PrefillMode::Steps => 0,
    };
    Ok(inputs.with_prompt_reserve(reserve))
}

/// `inputs` as a load that makes its prompt pass as `shape_of` says plans with ([`crate::pass::attach_shaped`]): that pass's
/// bytes ([`pass_bytes_of`]) are the plan's prompt reserve.
pub fn prefill_inputs_shaped(
    inputs: PlanInputs,
    shape_of: PassShape,
) -> Result<PlanInputs, GpuError> {
    let reserve = pass_bytes_of(&inputs, shape_of)?;
    Ok(inputs.with_prompt_reserve(reserve))
}
