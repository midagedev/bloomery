//! The qwen3moe family's half of the GPU engine: two chain bodies over one
//! layer program (the chain crate's walk over the ops of `dispatch` and
//! `delta`, `program`) — [`Body`], Qwen3-30B-A3B (every layer
//! QK-normed grouped-query attention over the layer's own K/V planes, then
//! eight routed experts; no shared expert, no dense layer), and [`Body35`],
//! Qwen3.6-35B-A3B (gated-delta-rule layers between gated GQA layers at head
//! 256, each layer's experts carrying a sigmoid-gated shared expert; its
//! file's own next-token layer runs through that layer program, [`Mtp35`]) — each
//! layer's kind a load-time plan (`plan`); [`Body38`], Qwen3.8-Flash-Next,
//! over its own plan and program (`plan38`, [`program38`]: the layers in
//! gated-residual streams, a selecting attention, every routed expert on the
//! host tier); [`Placed`], the placed side `Body` and `Body35` carry on a
//! load whose plan puts part of each layer's routed experts on the host tier
//! and, when it hangs one expert tier, that tier's experts on the common
//! card leg (`placed`, `tier_leg`, the launches around the host leg in
//! `hostleg`); and the kernels
//! whose constants are this family's and nothing else's — the attention
//! projections, the routers, the experts' gate·up and combine, and the head's
//! projection with its argmax. The shape kernels it runs over — the Q4_K embedding row, the
//! NEOX norm/rope/append, the grouped-query flash, the delta rule, the Q6_K
//! down `_sel` — live in the crate root beside the runtime.

mod body;
mod body35;
mod body35_slots;
mod body38;
mod card38;
mod delta;
mod dispatch;
mod draft_taps;
pub mod experts;
pub mod head_argmax;
mod hostleg;
mod image;
mod mtp35;
mod mtp38;
mod narrow_tap;
mod placed;
mod plan;
mod plan38;
mod prefill;
mod program;
mod program38;
pub mod proj;
pub mod route_probe;
pub mod routed;
pub mod router;
mod scratch;
mod scratch38;
mod slot_pass;
mod swap;
mod swap35;
pub mod swap38;
mod taps;
mod taps35;
mod tier38;
mod tier_leg;
pub mod ubatch;
mod wide;
mod wide38;

pub use body::{Body, DecodeInput, FlashKind, OpenOpts};
pub use body35::{
    Body35, DecodeInput35, LayerKind35, Open35, PLACED_NO_VERIFY, TWIN_ALL_TO, checkpoint_budget35,
    checkpoint_price35,
};
pub use body38::{
    ALLOWED, Body38, BulkArm38, CHECKPOINT_EVERY, DecodeInput38, Folder38, KvReads38, KvStage38,
    LayerKind38, Model38, Prompt38, Qwen38Model, RouteTap, STATE_FORM, Seq38, Store38Host,
    checkpoint_budget38, checkpoint_bytes, checkpoint_price38, point_row_budget38,
    seq_positional_bytes, seq38_bytes,
};
pub use draft_taps::TapRowsSink;
pub use mtp35::{
    MTP35_STORE_ROWS, MTP35_WALK_ROWS, MTP35_WIDTH, Mtp35, MtpArena, addresses, mtp_chain,
    mtp_walk, prompt_with35,
};
pub use mtp38::{
    BorrowedPlanes, DraftRows38, MTP_GRAPH_ROWS, MTP_ROWS, MTP_STORE_ROWS_LEAST,
    MTP_STORE_ROWS_MOST, Mtp38, MtpNode, MtpTaps, RowsOut, TargetRows, walk_launches,
};
pub use narrow_tap::NarrowSite;
pub use placed::{Placed, WideRoute, WideRouteLayer};
pub use taps35::{Delta35Run, Ffn35Run, Gqa35Run, Layer35Run, Mixer35Run, StoreHost};
pub use tier38::NODE_FAMILY;
pub use wide38::SplitWalk;

/// Qwen3.6-35B-A3B on one card.
pub type Qwen35moeModel = crate::GpuModel<Body35>;
pub use prefill::{PrefillPath, PrefillPlan, PrefillStep, WIDE_FROM};
pub use taps::{KvQ8Host, LayerRun};

/// The first of a prompt call's `tokens` at or past a vocabulary of `vocab`
/// ids, refused by name: a call checks every id before its first launch.
fn refuse_past_vocab(
    what: &'static str,
    tokens: &[u32],
    vocab: usize,
) -> Result<(), crate::GpuError> {
    match tokens
        .iter()
        .enumerate()
        .find(|&(_, &id)| id as usize >= vocab)
    {
        Some((i, &id)) => Err(crate::GpuError::shape(
            what,
            format!("token {i} is id {id}, past the vocabulary of {vocab}"),
        )),
        None => Ok(()),
    }
}
