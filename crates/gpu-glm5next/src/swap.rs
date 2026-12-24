//! GLM's side of adaptive expert residency ([`bloomery_gpu::host::swap`]):
//! the model's stack table for the common file source
//! (`bloomery_gpu::host::swap_source::FileSwap`) — [`stacks`], each
//! layer's gate, up and down — with the machine's live delay and deadline
//! ([`LIVE_DELAY`], [`DEADLINE`]).
//!
//! **Parts.** An expert is three parts in stack order: gate and up (`ff`
//! rows of `n_embd` values each) and down (`n_embd` rows of `ff`). The
//! parts are each layer's own as the file holds them.
//! The body's plan rule (`placement::accepts::routed_rule`) admits each part
//! by the card leg's arm for it (a Q6_K down among the downs), and a layer
//! takes card slots only when every one of its stacks is routable, so a layer
//! with a stack of another type (a Q6_K gate and up, which the leg's gate·up
//! arm does not run) keeps its experts whole on
//! the host. On the
//! card each part of slot `s` is the file's bytes of that expert at byte
//! `s · part` of its layer's stack, which the placed load uploads as file
//! bytes in slot order — no convert step, and an r8 sidecar beside the file
//! (a Q3_K down's rows in another layout) is refused by name, so a staged
//! part is its slot's bytes as it stands. An NVFP4 stack loads in its planes, which no staged
//! part writes; the common file source takes a carded layer's stacks in the
//! file's blocks alone and refuses an NVFP4 one by name
//! (`bloomery_gpu::host::swap_source::FileSwap`), so no machine starts over
//! one.

use bloomery_gpu::GpuError;
use bloomery_gpu::host::swap_source::{PlanStacks, StackFacts};
use model::arch::glm5next::place::PlanInputs;
use model::arch::names::routed_stacks;

pub use bloomery_gpu::host::swap_source::{DEADLINE, LIVE_DELAY};

/// The stacks of the layers `inputs` describes, their types read from its
/// tensors, over GLM's facts: a layer may hold none of its stacks (a dense
/// block); the place rule owns which stacks take card slots (no type check
/// here); the slot map holds `map_layers` layers (every routed layer, and on
/// a NextN load the next-token layer after them), the last of them the
/// unrouted next-token layer `nextn` on a NextN load (the draft's walks serve
/// it through the batch port, which notes no id; it holds no card slot).
/// Refused by name: a layer that holds some of its three stacks but not all.
pub fn stacks(
    inputs: &PlanInputs,
    map_layers: usize,
    nextn: Option<usize>,
) -> Result<PlanStacks, GpuError> {
    PlanStacks::of(
        &inputs.model,
        StackFacts {
            what: "glm5next::swap::stacks",
            names: routed_stacks,
            check: None,
            empty: true,
            map_layers: Some(map_layers),
            unrouted: nextn.into_iter().collect(),
        },
    )
}
