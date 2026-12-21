//! Pure-Rust CPU vision towers (`host-offload`): zero-VRAM image encoding on the host using
//! `matrixmultiply::sgemm` and `bloomery-threads`, matching the GPU towers' bf16 rounding
//! boundaries and reading order.
//!
//! Used when the user passes `--no-mmproj-offload` or when `vision_seat` detects that seating the
//! vision tower on the GPU would shrink the text context, evict MoE experts, lose whole-card fit,
//! or fail OOM.

pub mod deepseek41v;
pub mod gemma4v;
pub mod glm5v;
pub mod hy4v;
pub mod inkling2v;
pub mod minicpmv;
pub(crate) mod ops;
pub mod pixtral;
pub mod qwen3vl;

use crate::{Patches, VisionError};

/// One loaded CPU vision tower: weights resident in host RAM (bf16 matrices, f32 norms/biases),
/// reusable host scratch allocated on demand, zero GPU VRAM.
pub trait HostTower: Send + Sync {
    /// Encode one image's patches into `n_rows * out_dim` bf16 values in reading order.
    fn encode(&mut self, patches: &Patches) -> Result<Vec<u16>, VisionError>;
    /// Output embedding width matching the text model's `n_embd`.
    fn out_dim(&self) -> usize;
    /// Host RAM held by the tower's weights, in bytes.
    fn weight_bytes(&self) -> u64;
    /// Peak host RAM scratch for the largest image the tower's limits allow, in bytes.
    fn scratch_bytes(&self) -> u64;
    /// Separator embedding rows for tile-group towers (`minicpmv`); `None` for single-grid towers.
    fn separators(&self) -> Option<&[f32]> {
        None
    }
}

/// Whether `projector_type` (`clip.projector_type`) has a CPU host tower implementation.
#[must_use]
pub fn supports(projector_type: &str) -> bool {
    matches!(
        projector_type,
        crate::arch::qwen3vl::PROJECTOR_TYPE
            | crate::arch::pixtral::PROJECTOR_TYPE
            | crate::arch::glm5v::PROJECTOR_TYPE
            | crate::arch::deepseek41v::PROJECTOR_TYPE
            | crate::arch::hy4v::PROJECTOR_TYPE
            | crate::arch::inkling2v::PROJECTOR_TYPE
            | crate::arch::minicpmv::PROJECTOR_TYPE
            | crate::arch::gemma4v::PROJECTOR_TYPE
    )
}
