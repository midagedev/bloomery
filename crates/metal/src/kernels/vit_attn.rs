//! The vision tower's attention: the non-causal flash of `kernels/vit_attn.metal`
//! over the `n` patches of one image, one dispatch for every head and row.
//!
//! The rows of `q`, `k` and `v` are f16 (bits, `u16`), a head's values
//! contiguous, `stride` elements apart, so the three windows may be one
//! fused projection's output viewed at its `q`, `k` and `v` columns. The output
//! is f16 rows of `heads * head_dim` values, the operand of the out
//! projection. The entry is picked by the head dimension: 72 (Qwen3-VL's
//! tower) and 64 (Inkling 2's) are built; another is refused by name.
//!
//! The kernel is not part of [`super::Kernels`]: a session without images never
//! builds it. The vision encoder owns a [`VitAttn`].

use bloomery_device::{DeviceError, Window, WindowMut};

use crate::device::MetalDevice;
use crate::encode::{Binding, Bindings, ComputeEncoder};
use crate::library::{Library, Pipeline};

use super::rows::check_strided;
use super::{WeightAlign, args_bytes, check_weights_align, range, word};

const WHAT: &str = "vision attention";

/// The threads in a group: four SIMD groups.
pub const THREADS: usize = 128;

/// The rows one threadgroup takes, the source's `VIT_ATTN_BLOCK_ROWS`: four
/// SIMD groups of `VIT_ATTN_RF` fragments of eight rows.
pub const ROWS_PER_GROUP: usize = 64;

/// The head dimensions the kernel file has an entry for.
pub const HEAD_DIMS: [usize; 2] = [72, 64];

/// One launch: every head of `n` rows attends all `n` keys.
pub struct VitAttnParams<'w> {
    /// Heads in a row.
    pub heads: usize,
    /// Rows, and keys: the patches of the image. Zero is refused.
    pub n: usize,
    /// Queries: `heads * head_dim` values a row, rows `stride` apart; on a
    /// 16-byte boundary.
    pub q: Window<'w, u16, MetalDevice>,
    /// Keys, laid as `q`.
    pub k: Window<'w, u16, MetalDevice>,
    /// Values, laid as `q`.
    pub v: Window<'w, u16, MetalDevice>,
    /// Elements between rows of `q`, `k` and `v`: a multiple of eight, at
    /// least `heads * head_dim`.
    pub stride: usize,
    /// The output rows, `heads * head_dim` values, `out_stride` apart; on a
    /// 4-byte boundary.
    pub out: WindowMut<'w, u16, MetalDevice>,
    /// Elements between rows of `out`: even, at least `heads * head_dim`.
    pub out_stride: usize,
    /// The score's multiplier, `1 / sqrt(head_dim)` for a tower: finite and
    /// positive (the kernel takes the row maximum before it scales).
    pub scale: f32,
}

/// The flash's pipeline of one head dimension.
pub struct VitAttn {
    pipeline: Pipeline,
    head_dim: usize,
    rows_per_group: usize,
}

impl VitAttn {
    /// The kernel of `head_dim` in `library`, launched at [`ROWS_PER_GROUP`]
    /// rows a group. A head dimension without an entry is refused by name.
    pub fn new(library: &Library, head_dim: usize) -> Result<Self, DeviceError> {
        Self::variant(library, head_dim, ROWS_PER_GROUP)
    }

    /// The kernel of `head_dim` in `library`, a library compiled from a variant
    /// of the source whose row block is `rows_per_group` (the probe's
    /// `VIT_ATTN_RF` and `VIT_ATTN_KT` sweeps). The pipeline does not carry its
    /// row block, so the caller names it; a wrong number leaves rows unwritten,
    /// which the probe's check against the shipped kernel's output finds.
    pub fn variant(
        library: &Library,
        head_dim: usize,
        rows_per_group: usize,
    ) -> Result<Self, DeviceError> {
        if !HEAD_DIMS.contains(&head_dim) {
            return Err(range(
                WHAT,
                format!("no kernel for a head of {head_dim} values; the entries are {HEAD_DIMS:?}"),
            ));
        }
        if rows_per_group == 0 || !rows_per_group.is_multiple_of(8) {
            return Err(range(
                WHAT,
                format!("{rows_per_group} rows a group are not whole fragments of eight"),
            ));
        }
        let pipeline = library.pipeline(&format!("vit_attn_h{head_dim}_f16"))?;
        if pipeline.max_threads_per_group() < THREADS {
            return Err(range(
                WHAT,
                format!(
                    "the pipeline holds at most {} threads a group, the launch needs {THREADS}",
                    pipeline.max_threads_per_group()
                ),
            ));
        }
        Ok(Self {
            pipeline,
            head_dim,
            rows_per_group,
        })
    }

    /// The head dimension this kernel takes.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// The pipeline, for the probe's resource row.
    #[must_use]
    pub fn pipeline(&self) -> &Pipeline {
        &self.pipeline
    }

    /// The flops of one launch: `4 n^2 head_dim heads`, the score and value
    /// products, every key seen by every row.
    #[must_use]
    pub fn flops(&self, heads: usize, n: usize) -> f64 {
        4.0 * (n as f64) * (n as f64) * (self.head_dim as f64) * (heads as f64)
    }

    /// Encode the attention of `p`: one dispatch. A shape the kernel does not
    /// take, or a window that is not that shape, is refused by name and nothing
    /// is encoded.
    #[must_use = "a refused launch encoded nothing"]
    pub fn launch(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: VitAttnParams<'_>,
    ) -> Result<(), DeviceError> {
        self.checked(&p)?;
        let args = args_bytes([
            word(WHAT, "the patch count", p.n)?,
            word(WHAT, "the row stride", p.stride)?,
            word(WHAT, "the output row stride", p.out_stride)?,
            (p.scale * std::f32::consts::LOG2_E).to_bits(),
        ]);
        encoder.set_pipeline(&self.pipeline);
        let mut slot = Bindings::new(encoder);
        slot.set_all(&[
            Binding::of(&p.q)?,
            Binding::of(&p.k)?,
            Binding::of(&p.v)?,
            Binding::of_mut(&p.out)?,
            Binding::bytes(args.as_flattened())?,
        ])?;
        slot.dispatch_groups(p.n.div_ceil(self.rows_per_group), p.heads, THREADS)
    }

    /// The launch's checks, in the order the refusals are named.
    fn checked(&self, p: &VitAttnParams<'_>) -> Result<(), DeviceError> {
        if p.n == 0 || p.heads == 0 {
            return Err(range(
                WHAT,
                format!("{} rows of {} heads is empty", p.n, p.heads),
            ));
        }
        if !(p.scale.is_finite() && p.scale > 0.0) {
            return Err(range(
                WHAT,
                format!("the scale {} is not finite and positive", p.scale),
            ));
        }
        let width = p.heads.checked_mul(self.head_dim).ok_or_else(|| {
            range(
                WHAT,
                format!("{} heads of {} values do not fit", p.heads, self.head_dim),
            )
        })?;
        if !p.stride.is_multiple_of(8) {
            return Err(range(
                WHAT,
                format!(
                    "a row stride of {} is not whole 16-byte words of halves",
                    p.stride
                ),
            ));
        }
        if !p.out_stride.is_multiple_of(2) {
            return Err(range(
                WHAT,
                format!(
                    "an output row stride of {} is not whole 32-bit words of halves",
                    p.out_stride
                ),
            ));
        }
        for (name, window) in [("q", &p.q), ("k", &p.k), ("v", &p.v)] {
            check_strided(WHAT, name, window.len(), p.n, p.stride, width)?;
            check_weights_align(
                WHAT,
                name,
                window.byte_range()?.start.get(),
                WeightAlign::Float4,
            )?;
        }
        check_strided(WHAT, "out", p.out.len(), p.n, p.out_stride, width)?;
        check_weights_align(
            WHAT,
            "out",
            p.out.byte_range()?.start.get(),
            WeightAlign::Word,
        )?;
        Ok(())
    }
}
