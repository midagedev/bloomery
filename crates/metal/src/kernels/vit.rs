//! The vision towers' pointwise passes (`kernels/vit.metal`): LayerNorm into
//! f16 rows and into f32 rows, the tanh and the exact (erf) GELU, a residual
//! branch closed with its per-channel scale, the rope-and-convert of the fused
//! q/k/v rows (heads of 72 and of 64), and the learned position rows
//! (align-corners and half-pixel). The residual stream and every GEMM output are f32 rows; a
//! pass that feeds a GEMM or the attention writes f16 rows (bits, `u16`)
//! through the GEMM staging's checked cast: a value that is not finite or past
//! the half range raises the activation quantizer's fault site and is stored
//! as NaN.
//!
//! Like [`super::vit_attn::VitAttn`] these are not part of [`super::Kernels`]:
//! a session without images never builds them. The vision encoder owns a
//! [`VitKernels`].
//!
//! Every window of the f32 and half rows starts on 16 bytes (the kernels load
//! and store vectors), and a half row's stride is a multiple of 8.

use bloomery_device::{DeviceError, Elem, Window, WindowMut};

use crate::device::MetalDevice;
use crate::encode::{Binding, Bindings, ComputeEncoder};
use crate::fault::MetalFaultWord;
use crate::library::{Library, Pipeline};

use super::rows::check_strided;
use super::{WeightAlign, args_bytes, check_weights_align, check_window_len, range, word};

const WHAT: &str = "vision pointwise";

/// The threads of a LayerNorm threadgroup, one group a row.
pub const NORM_THREADS: usize = 256;

/// The threads of the elementwise kernels' groups.
const POINT_THREADS: usize = 128;

/// The values in a head of the tower the rope kernel turns.
pub const HEAD_DIM: usize = 72;

/// The `(cos, sin)` pairs of a head: half its values.
pub const PAIRS: usize = HEAD_DIM / 2;

/// The LayerNorm of `rows` f32 rows of `dim` values into f16 rows.
pub struct VitNormParams<'w> {
    pub rows: usize,
    /// A multiple of four.
    pub dim: usize,
    pub x: Window<'w, f32, MetalDevice>,
    /// The f32 elements between rows of `x`, at least `dim`, a multiple of four.
    pub x_stride: usize,
    /// `dim` values.
    pub gain: Window<'w, f32, MetalDevice>,
    /// `dim` values.
    pub bias: Window<'w, f32, MetalDevice>,
    /// The variance's epsilon: finite and positive.
    pub eps: f32,
    pub y: WindowMut<'w, u16, MetalDevice>,
    /// The half elements between rows of `y`, at least `dim`, a multiple of eight.
    pub y_stride: usize,
    pub fault: &'w MetalFaultWord,
    pub layer: u32,
}

/// The tanh GELU of `rows` f32 rows of `cols` values into f16 rows.
pub struct VitGeluParams<'w> {
    pub rows: usize,
    /// A multiple of four.
    pub cols: usize,
    pub x: Window<'w, f32, MetalDevice>,
    /// The f32 elements between rows of `x`, at least `cols`, a multiple of four.
    pub x_stride: usize,
    pub y: WindowMut<'w, u16, MetalDevice>,
    /// The half elements between rows of `y`, at least `cols`, a multiple of eight.
    pub y_stride: usize,
    pub fault: &'w MetalFaultWord,
    pub layer: u32,
}

/// The LayerNorm of `rows` f32 rows of `dim` values into f32 rows: a norm whose
/// output is the residual stream. `x` and `y` are separate rows.
pub struct VitNormF32Params<'w> {
    pub rows: usize,
    /// A multiple of four.
    pub dim: usize,
    pub x: Window<'w, f32, MetalDevice>,
    /// The f32 elements between rows of `x`, at least `dim`, a multiple of four.
    pub x_stride: usize,
    /// `dim` values.
    pub gain: Window<'w, f32, MetalDevice>,
    /// `dim` values.
    pub bias: Window<'w, f32, MetalDevice>,
    /// The variance's epsilon: finite and positive.
    pub eps: f32,
    pub y: WindowMut<'w, f32, MetalDevice>,
    /// The f32 elements between rows of `y`, at least `dim`, a multiple of four.
    pub y_stride: usize,
}

/// A residual branch closed with its per-channel scale: `x += scale * (t +
/// bias)` over `rows` f32 rows of `cols` values.
pub struct VitScaledParams<'w> {
    pub rows: usize,
    /// A multiple of four.
    pub cols: usize,
    /// The branch's rows before its bias.
    pub t: Window<'w, f32, MetalDevice>,
    /// The f32 elements between rows of `t`, at least `cols`, a multiple of four.
    pub t_stride: usize,
    /// `cols` values.
    pub bias: Window<'w, f32, MetalDevice>,
    /// `cols` values: the branch's scale (LayerScale).
    pub scale: Window<'w, f32, MetalDevice>,
    /// The residual stream, added to in place.
    pub x: WindowMut<'w, f32, MetalDevice>,
    /// The f32 elements between rows of `x`, at least `cols`, a multiple of four.
    pub x_stride: usize,
}

/// The conversion of `n` fused q/k/v rows (`3 * heads * 72` f32 values, q then
/// k then v) into f16 rows of the same layout, q and k turned by the 2D rotary
/// table.
pub struct VitRopeParams<'w> {
    pub n: usize,
    pub heads: usize,
    pub x: Window<'w, f32, MetalDevice>,
    /// The f32 elements between rows of `x`, at least `3 * heads * 72`, a
    /// multiple of four.
    pub x_stride: usize,
    /// `n` rows of 36 `(cos, sin)` pairs: pair `j` of patch `p` at
    /// `2 (p 36 + j)`.
    pub cs: Window<'w, f32, MetalDevice>,
    pub y: WindowMut<'w, u16, MetalDevice>,
    /// The half elements between rows of `y`, at least `3 * heads * 72`, a
    /// multiple of eight (the attention reads it as its row stride).
    pub y_stride: usize,
    pub fault: &'w MetalFaultWord,
    pub layer: u32,
}

/// The position rows of an `n_y x n_x` patch grid from a `side x side` table
/// of `dim`-value rows, in the tower's merge order.
pub struct VitPosParams<'w> {
    pub side: usize,
    pub dim: usize,
    /// The patch grid: both even.
    pub n_y: usize,
    pub n_x: usize,
    /// `side * side` rows of `dim` values.
    pub table: Window<'w, f32, MetalDevice>,
    /// `n_y * n_x` rows of `dim` values, `y_stride` apart.
    pub y: WindowMut<'w, f32, MetalDevice>,
    /// The f32 elements between rows of `y`, at least `dim`.
    pub y_stride: usize,
    /// Round every value to bf16 (the CUDA tower's rows); false leaves the f32
    /// the rule computes.
    pub round_bf16: bool,
}

/// The pointwise pipelines.
pub struct VitKernels {
    norm: Pipeline,
    norm_f32: Pipeline,
    gelu: Pipeline,
    gelu_erf: Pipeline,
    scaled: Pipeline,
    rope: Pipeline,
    rope64: Pipeline,
    positions: Pipeline,
    positions_half: Pipeline,
}

fn vector_window<T: Elem>(
    name: &str,
    window: &Window<'_, T, MetalDevice>,
) -> Result<(), DeviceError> {
    check_weights_align(
        WHAT,
        name,
        window.byte_range()?.start.get(),
        WeightAlign::Float4,
    )
}

fn vector_window_mut<T: Elem>(
    name: &str,
    window: &WindowMut<'_, T, MetalDevice>,
) -> Result<(), DeviceError> {
    check_weights_align(
        WHAT,
        name,
        window.byte_range()?.start.get(),
        WeightAlign::Float4,
    )
}

/// A row stride the vector loads and stores need: every row starts on the
/// vector, so a single row has no stride to check.
fn check_stride(
    name: &str,
    rows: usize,
    stride: usize,
    multiple: usize,
) -> Result<(), DeviceError> {
    if rows <= 1 || stride.is_multiple_of(multiple) {
        return Ok(());
    }
    Err(range(
        WHAT,
        format!("the {name} row stride {stride} is not a multiple of {multiple}"),
    ))
}

impl VitKernels {
    /// The pipelines from `library`, a name that is missing refused by name.
    pub fn new(library: &Library) -> Result<Self, DeviceError> {
        let norm_pipeline = |name: &str| -> Result<Pipeline, DeviceError> {
            let norm = library.pipeline(name)?;
            if norm.max_threads_per_group() < NORM_THREADS {
                return Err(range(
                    WHAT,
                    format!(
                        "the layer norm pipeline {name} holds at most {} threads a group, the launch needs {NORM_THREADS}",
                        norm.max_threads_per_group()
                    ),
                ));
            }
            Ok(norm)
        };
        Ok(Self {
            norm: norm_pipeline("vit_layer_norm_f16")?,
            norm_f32: norm_pipeline("vit_layer_norm_f32")?,
            gelu: library.pipeline("vit_gelu_tanh_f16")?,
            gelu_erf: library.pipeline("vit_gelu_erf_f16")?,
            scaled: library.pipeline("vit_scaled_residual")?,
            rope: library.pipeline("vit_rope_convert")?,
            rope64: library.pipeline("vit_rope_convert_h64")?,
            positions: library.pipeline("vit_positions")?,
            positions_half: library.pipeline("vit_positions_half")?,
        })
    }

    /// Encode the LayerNorm of `p`: one dispatch, a threadgroup a row.
    #[must_use = "a refused launch encoded nothing"]
    pub fn layer_norm(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: VitNormParams<'_>,
    ) -> Result<(), DeviceError> {
        if p.rows == 0 || p.dim == 0 {
            return Err(range(
                WHAT,
                format!("{} rows of {} values is empty", p.rows, p.dim),
            ));
        }
        if !p.dim.is_multiple_of(4) {
            return Err(range(
                WHAT,
                format!("{} values a row are not whole float4s", p.dim),
            ));
        }
        if !(p.eps.is_finite() && p.eps > 0.0) {
            return Err(range(
                WHAT,
                format!("the epsilon {} is not finite and positive", p.eps),
            ));
        }
        check_stride("x", p.rows, p.x_stride, 4)?;
        check_stride("y", p.rows, p.y_stride, 8)?;
        check_strided(WHAT, "x", p.x.len(), p.rows, p.x_stride, p.dim)?;
        check_strided(WHAT, "y", p.y.len(), p.rows, p.y_stride, p.dim)?;
        check_window_len(WHAT, "gain", p.gain.len(), p.dim)?;
        check_window_len(WHAT, "bias", p.bias.len(), p.dim)?;
        vector_window("x", &p.x)?;
        vector_window("gain", &p.gain)?;
        vector_window("bias", &p.bias)?;
        vector_window_mut("y", &p.y)?;
        let args = args_bytes([
            word(WHAT, "the value count", p.dim)?,
            word(WHAT, "the row count", p.rows)?,
            word(WHAT, "the x stride", p.x_stride)?,
            word(WHAT, "the y stride", p.y_stride)?,
            p.eps.to_bits(),
            p.layer,
        ]);
        encoder.set_pipeline(&self.norm);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of(&p.x)?)?;
        slot.set(Binding::of(&p.gain)?)?;
        slot.set(Binding::of(&p.bias)?)?;
        slot.set(Binding::of_mut(&p.y)?)?;
        slot.set(Binding::bytes(args.as_flattened())?)?;
        slot.set(p.fault.binding())?;
        slot.dispatch_groups(p.rows, 1, NORM_THREADS)
    }

    /// Encode the f32-store LayerNorm of `p`: one dispatch, a threadgroup a
    /// row.
    #[must_use = "a refused launch encoded nothing"]
    pub fn layer_norm_f32(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: VitNormF32Params<'_>,
    ) -> Result<(), DeviceError> {
        if p.rows == 0 || p.dim == 0 {
            return Err(range(
                WHAT,
                format!("{} rows of {} values is empty", p.rows, p.dim),
            ));
        }
        if !p.dim.is_multiple_of(4) {
            return Err(range(
                WHAT,
                format!("{} values a row are not whole float4s", p.dim),
            ));
        }
        if !(p.eps.is_finite() && p.eps > 0.0) {
            return Err(range(
                WHAT,
                format!("the epsilon {} is not finite and positive", p.eps),
            ));
        }
        check_stride("x", p.rows, p.x_stride, 4)?;
        check_stride("y", p.rows, p.y_stride, 4)?;
        check_strided(WHAT, "x", p.x.len(), p.rows, p.x_stride, p.dim)?;
        check_strided(WHAT, "y", p.y.len(), p.rows, p.y_stride, p.dim)?;
        check_window_len(WHAT, "gain", p.gain.len(), p.dim)?;
        check_window_len(WHAT, "bias", p.bias.len(), p.dim)?;
        vector_window("x", &p.x)?;
        vector_window("gain", &p.gain)?;
        vector_window("bias", &p.bias)?;
        vector_window_mut("y", &p.y)?;
        let args = args_bytes([
            word(WHAT, "the value count", p.dim)?,
            word(WHAT, "the row count", p.rows)?,
            word(WHAT, "the x stride", p.x_stride)?,
            word(WHAT, "the y stride", p.y_stride)?,
            p.eps.to_bits(),
            0,
        ]);
        encoder.set_pipeline(&self.norm_f32);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of(&p.x)?)?;
        slot.set(Binding::of(&p.gain)?)?;
        slot.set(Binding::of(&p.bias)?)?;
        slot.set(Binding::of_mut(&p.y)?)?;
        slot.set(Binding::bytes(args.as_flattened())?)?;
        slot.dispatch_groups(p.rows, 1, NORM_THREADS)
    }

    /// Encode the tanh GELU of `p`: one dispatch, a thread a float4.
    #[must_use = "a refused launch encoded nothing"]
    pub fn gelu_tanh(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: VitGeluParams<'_>,
    ) -> Result<(), DeviceError> {
        Self::gelu_with(&self.gelu, encoder, p)
    }

    /// Encode the exact (erf) GELU of `p`: [`VitKernels::gelu_tanh`]'s grid and
    /// checks.
    #[must_use = "a refused launch encoded nothing"]
    pub fn gelu_erf(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: VitGeluParams<'_>,
    ) -> Result<(), DeviceError> {
        Self::gelu_with(&self.gelu_erf, encoder, p)
    }

    /// Encode the scaled residual of `p`: one dispatch, a thread a float4.
    #[must_use = "a refused launch encoded nothing"]
    pub fn scaled_residual(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: VitScaledParams<'_>,
    ) -> Result<(), DeviceError> {
        if p.rows == 0 || p.cols == 0 {
            return Err(range(
                WHAT,
                format!("{} rows of {} values is empty", p.rows, p.cols),
            ));
        }
        if !p.cols.is_multiple_of(4) {
            return Err(range(
                WHAT,
                format!("{} values a row are not whole float4s", p.cols),
            ));
        }
        check_stride("t", p.rows, p.t_stride, 4)?;
        check_stride("x", p.rows, p.x_stride, 4)?;
        check_strided(WHAT, "t", p.t.len(), p.rows, p.t_stride, p.cols)?;
        check_strided(WHAT, "x", p.x.len(), p.rows, p.x_stride, p.cols)?;
        check_window_len(WHAT, "bias", p.bias.len(), p.cols)?;
        check_window_len(WHAT, "scale", p.scale.len(), p.cols)?;
        vector_window("t", &p.t)?;
        vector_window("bias", &p.bias)?;
        vector_window("scale", &p.scale)?;
        vector_window_mut("x", &p.x)?;
        let args = args_bytes([
            word(WHAT, "the value count", p.cols)?,
            word(WHAT, "the row count", p.rows)?,
            word(WHAT, "the t stride", p.t_stride)?,
            word(WHAT, "the x stride", p.x_stride)?,
        ]);
        encoder.set_pipeline(&self.scaled);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of(&p.t)?)?;
        slot.set(Binding::of(&p.bias)?)?;
        slot.set(Binding::of(&p.scale)?)?;
        slot.set(Binding::of_mut(&p.x)?)?;
        slot.set(Binding::bytes(args.as_flattened())?)?;
        slot.dispatch_groups(p.cols.div_ceil(4 * POINT_THREADS), p.rows, POINT_THREADS)
    }

    fn gelu_with(
        pipeline: &Pipeline,
        encoder: &mut ComputeEncoder<'_>,
        p: VitGeluParams<'_>,
    ) -> Result<(), DeviceError> {
        if p.rows == 0 || p.cols == 0 {
            return Err(range(
                WHAT,
                format!("{} rows of {} values is empty", p.rows, p.cols),
            ));
        }
        if !p.cols.is_multiple_of(4) {
            return Err(range(
                WHAT,
                format!("{} values a row are not whole float4s", p.cols),
            ));
        }
        check_stride("x", p.rows, p.x_stride, 4)?;
        check_stride("y", p.rows, p.y_stride, 8)?;
        check_strided(WHAT, "x", p.x.len(), p.rows, p.x_stride, p.cols)?;
        check_strided(WHAT, "y", p.y.len(), p.rows, p.y_stride, p.cols)?;
        vector_window("x", &p.x)?;
        vector_window_mut("y", &p.y)?;
        let args = args_bytes([
            word(WHAT, "the value count", p.cols)?,
            word(WHAT, "the row count", p.rows)?,
            word(WHAT, "the x stride", p.x_stride)?,
            word(WHAT, "the y stride", p.y_stride)?,
            p.layer,
        ]);
        encoder.set_pipeline(pipeline);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of(&p.x)?)?;
        slot.set(Binding::of_mut(&p.y)?)?;
        slot.set(Binding::bytes(args.as_flattened())?)?;
        slot.set(p.fault.binding())?;
        slot.dispatch_groups(p.cols.div_ceil(4 * POINT_THREADS), p.rows, POINT_THREADS)
    }

    /// Encode the rope and conversion of `p` for heads of [`HEAD_DIM`]: one
    /// dispatch, a thread a pair.
    #[must_use = "a refused launch encoded nothing"]
    pub fn rope_convert(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: VitRopeParams<'_>,
    ) -> Result<(), DeviceError> {
        Self::rope_with(&self.rope, HEAD_DIM, encoder, p)
    }

    /// [`VitKernels::rope_convert`] for heads of 64 (`n` rows of `3 * heads *
    /// 64` values; `cs` 32 `(cos, sin)` pairs a row).
    #[must_use = "a refused launch encoded nothing"]
    pub fn rope_convert_h64(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: VitRopeParams<'_>,
    ) -> Result<(), DeviceError> {
        Self::rope_with(&self.rope64, 64, encoder, p)
    }

    fn rope_with(
        pipeline: &Pipeline,
        head_dim: usize,
        encoder: &mut ComputeEncoder<'_>,
        p: VitRopeParams<'_>,
    ) -> Result<(), DeviceError> {
        let pairs = head_dim / 2;
        if p.n == 0 || p.heads == 0 {
            return Err(range(
                WHAT,
                format!("{} rows of {} heads is empty", p.n, p.heads),
            ));
        }
        let width = p
            .heads
            .checked_mul(3 * head_dim)
            .ok_or_else(|| range(WHAT, format!("{} heads of {head_dim} do not fit", p.heads)))?;
        check_stride("x", p.n, p.x_stride, 4)?;
        check_stride("y", p.n, p.y_stride, 8)?;
        check_strided(WHAT, "x", p.x.len(), p.n, p.x_stride, width)?;
        check_strided(WHAT, "y", p.y.len(), p.n, p.y_stride, width)?;
        let table =
            p.n.checked_mul(2 * pairs)
                .ok_or_else(|| range(WHAT, format!("{} rows of rotary pairs do not fit", p.n)))?;
        check_window_len(WHAT, "cs", p.cs.len(), table)?;
        vector_window("x", &p.x)?;
        vector_window("cs", &p.cs)?;
        vector_window_mut("y", &p.y)?;
        let threads =
            p.n.checked_mul(3 * p.heads * pairs)
                .ok_or_else(|| range(WHAT, format!("{} rows of pairs do not fit", p.n)))?;
        word(WHAT, "the thread count", threads)?;
        let args = args_bytes([
            word(WHAT, "the patch count", p.n)?,
            word(WHAT, "the head count", p.heads)?,
            word(WHAT, "the x stride", p.x_stride)?,
            word(WHAT, "the y stride", p.y_stride)?,
            p.layer,
        ]);
        encoder.set_pipeline(pipeline);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of(&p.x)?)?;
        slot.set(Binding::of(&p.cs)?)?;
        slot.set(Binding::of_mut(&p.y)?)?;
        slot.set(Binding::bytes(args.as_flattened())?)?;
        slot.set(p.fault.binding())?;
        slot.dispatch_groups(threads.div_ceil(256), 1, 256)
    }

    /// Encode the position rows of `p`, align-corners: one dispatch, a thread
    /// a value.
    #[must_use = "a refused launch encoded nothing"]
    pub fn positions(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: VitPosParams<'_>,
    ) -> Result<(), DeviceError> {
        Self::positions_with(&self.positions, encoder, p)
    }

    /// [`VitKernels::positions`] with half-pixel centres and no align-corners.
    #[must_use = "a refused launch encoded nothing"]
    pub fn positions_half(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: VitPosParams<'_>,
    ) -> Result<(), DeviceError> {
        Self::positions_with(&self.positions_half, encoder, p)
    }

    fn positions_with(
        pipeline: &Pipeline,
        encoder: &mut ComputeEncoder<'_>,
        p: VitPosParams<'_>,
    ) -> Result<(), DeviceError> {
        if p.side == 0 || p.dim == 0 || p.n_y == 0 || p.n_x == 0 {
            return Err(range(
                WHAT,
                format!(
                    "a {} side table of {} values over a {} x {} grid is empty",
                    p.side, p.dim, p.n_y, p.n_x
                ),
            ));
        }
        if !p.n_y.is_multiple_of(2) || !p.n_x.is_multiple_of(2) {
            return Err(range(
                WHAT,
                format!(
                    "the {} x {} grid is not whole merge groups of 2 x 2",
                    p.n_y, p.n_x
                ),
            ));
        }
        let table = p
            .side
            .checked_mul(p.side)
            .and_then(|rows| rows.checked_mul(p.dim))
            .ok_or_else(|| range(WHAT, format!("{} side table does not fit", p.side)))?;
        check_window_len(WHAT, "table", p.table.len(), table)?;
        let rows = p
            .n_y
            .checked_mul(p.n_x)
            .ok_or_else(|| range(WHAT, format!("{} x {} grid does not fit", p.n_y, p.n_x)))?;
        check_strided(WHAT, "y", p.y.len(), rows, p.y_stride, p.dim)?;
        check_weights_align(
            WHAT,
            "table",
            p.table.byte_range()?.start.get(),
            WeightAlign::Word,
        )?;
        check_weights_align(WHAT, "y", p.y.byte_range()?.start.get(), WeightAlign::Word)?;
        let threads = rows
            .checked_mul(p.dim)
            .ok_or_else(|| range(WHAT, "the output does not fit".to_string()))?;
        word(WHAT, "the thread count", threads)?;
        let args = args_bytes([
            word(WHAT, "the table side", p.side)?,
            word(WHAT, "the value count", p.dim)?,
            word(WHAT, "the grid rows", p.n_y)?,
            word(WHAT, "the grid columns", p.n_x)?,
            word(WHAT, "the y stride", p.y_stride)?,
            u32::from(p.round_bf16),
        ]);
        encoder.set_pipeline(pipeline);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of(&p.table)?)?;
        slot.set(Binding::of_mut(&p.y)?)?;
        slot.set(Binding::bytes(args.as_flattened())?)?;
        slot.dispatch_groups(threads.div_ceil(256), 1, 256)
    }
}
