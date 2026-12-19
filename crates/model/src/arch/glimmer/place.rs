//! A Muse Glimmer file's placement inputs: the family's half of the path from the file's headers
//! to a plan. The tensors' roles, the typed description and the trunk's stores are read once
//! ([`plan_inputs`]): a windowed layer holds a ring of [`runtime::stores::ring_rows`] rows and a
//! full layer a plane of every position ([`KvLayout::of`]), each row the layer's key and value
//! rows in f16. [`read_plan`] refuses a file whose features no program runs, every one listed.
//! The plan is the Glimmer body's (`crates/gpu-glimmer`, `Program::GlimmerBody`): the common
//! hybrid plan over the description ([`PlanInputs`]), whole on one card. The model has no routed
//! expert, so the plan holds none: a machine that names an expert tier card is refused by name
//! and no stack pages. The prompt pass's buffers are a reserve the body states
//! (`PlanInputs::with_prompt_reserve`).

use gguf::Split;

use super::hparams::Hparams;
use super::spec;
use crate::arch::place_hybrid;
pub use crate::arch::place_hybrid::PlaceError;
use crate::placement::PlacementError;

/// The body's plan inputs: the common hybrid plan over the description, carrying the file's
/// hyperparameters for the body (the rope's base and pairing, the epsilons).
pub type PlanInputs = place_hybrid::PlanInputs<Hparams>;

/// The plan inputs of `split` as the file is (the description, the roles, the stores and the
/// hyperparameters): what a gate that feeds ids reads, whatever the features only the tokenizer
/// and the tool-call parser carry.
pub fn plan_inputs(split: &Split) -> Result<PlanInputs, PlacementError> {
    let hp = Hparams::read(split)?;
    let read = spec::read(split)?;
    PlanInputs::new("Glimmer", hp, read.tensors, read.spec)
}

/// [`plan_inputs`] with the refusals: `Err` for a file with a feature no program runs, every one
/// listed (a start's read).
pub fn read_plan(split: &Split) -> Result<PlanInputs, PlacementError> {
    plan_inputs(split)?.runnable()
}
