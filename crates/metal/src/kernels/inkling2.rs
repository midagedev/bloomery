//! The pipelines of Inkling 2's kernels (`kernels/{res_mix,conv_res,conv_tail,qk_clip,
//! rel_flash,loop_control,out_gate,nvfp4,router_situ,situ,head_f32}.metal`),
//! one row each. Their launches are the files of the same names beside this
//! one; every shape they check is `inkling2_geom`'s.

use bloomery_device::DeviceError;

use crate::library::{Library, Pipeline};

/// The compute pipelines of the family's own kernels, built at open with
/// every other family: a missing entry is a named error there, and the first
/// launch pays no compile inside its own wall.
pub(crate) struct Pipelines {
    pub(super) res_mix_scores: Pipeline,
    pub(super) res_mix_apply: Pipeline,
    pub(super) conv_res: Pipeline,
    pub(super) conv_res_join: Pipeline,
    pub(super) combine_conv_join: Pipeline,
    pub(super) qk_clip: Pipeline,
    pub(super) qk_clip_conv: Pipeline,
    pub(super) loop_control: Pipeline,
    pub(super) loop_control_down: Pipeline,
    pub(super) out_gate: Pipeline,
    pub(super) nvfp4: Pipeline,
    pub(super) nvfp4_planes: Pipeline,
    pub(super) q8_0_scaled: Pipeline,
    pub(super) mxfp8_rows: Pipeline,
    pub(super) mxfp8_quads: Pipeline,
    pub(super) router_sigmoid: Pipeline,
    pub(super) router_sigmoid_norm: Pipeline,
    pub(super) pair_situ: Pipeline,
    pub(super) head_f32: Pipeline,
    pub(super) rel_flash: Pipeline,
    pub(super) rel_fold: Pipeline,
}

impl Pipelines {
    pub(crate) fn new(library: &Library) -> Result<Self, DeviceError> {
        Ok(Self {
            res_mix_scores: library.pipeline("res_mix_scores")?,
            res_mix_apply: library.pipeline("res_mix_apply")?,
            conv_res: library.pipeline("conv_res")?,
            conv_res_join: library.pipeline("conv_res_join")?,
            combine_conv_join: library.pipeline("combine_conv_join")?,
            qk_clip: library.pipeline("qk_clip_append")?,
            qk_clip_conv: library.pipeline("qk_clip_conv_append")?,
            loop_control: library.pipeline("loop_control")?,
            loop_control_down: library.pipeline("loop_control_down")?,
            out_gate: library.pipeline("out_gate_proj")?,
            nvfp4: library.pipeline("nvfp4_gemv")?,
            nvfp4_planes: library.pipeline("nvfp4_planes_gemv")?,
            q8_0_scaled: library.pipeline("q8_0_scaled_gemv")?,
            mxfp8_rows: library.pipeline("mxfp8_rows_gemv")?,
            mxfp8_quads: library.pipeline("mxfp8_quads_gemv")?,
            router_sigmoid: library.pipeline("router_sigmoid")?,
            router_sigmoid_norm: library.pipeline("router_sigmoid_norm")?,
            pair_situ: library.pipeline("pair_situ_rows")?,
            head_f32: library.pipeline("head_logits_f32")?,
            rel_flash: library.pipeline("rel_flash_f16")?,
            rel_fold: library.pipeline("rel_flash_fold")?,
        })
    }
}
