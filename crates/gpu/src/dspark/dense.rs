//! The dense Qwen3-shaped draft layer: GQA attention with q/k norms, a NEOX rotation over the whole
//! head and an optional sliding window, then a SiLU MLP, stacked `layers` deep ([`DenseLayers`]).
//!
//! # What a pass is
//!
//! The draft's context rows are the target's tapped rows after fc and the hidden norm (the owner's).
//! Every layer projects them to its own K and V with no norm of their own before the projection, turns
//! K by its position and appends both to its cache ([`DenseLayers::append_kv`]). A block pass
//! ([`DenseLayers::enqueue_block`]) runs the embedded block rows through the layers
//! (`x + attn(norm(x))`, then `x + mlp(norm(x))`); each row attends to the visible context rows and to
//! the block's rows under the file's mask ([`DenseSpec::block_causal`]), and the block's own K and V
//! sit in scratch rows behind the context. The final norm is the head's.
//!
//! # Kernels
//!
//! No kernel of its own. The projections of a load that reads BF16 ([`DenseLayers::reading_bf16`]) are
//! `q8f32::enqueue_q8_0_w8a16` over its rows' BF16 pairs, a block of two to sixteen rows and an append's K and V at every
//! width: a weight is read once for two rows, and a row's bits do not depend on the rows beside it. Any other Q8_0 load
//! takes those pairs for a block of more than [`NARROW`] rows whose widths are multiples of 128, and else its projections
//! are the Q8_0 row kernel over f32 activations
//! (`q8f32::enqueue_q8_0_gemv_wide`, launches of at most [`NARROW`] columns; K and V one projection each over every key
//! head's rows, each head's rows then copied out for its append); a block of more than [`NARROW`] rows takes the query,
//! output and MLP projections to the Q8_0-plane GEMM over the rows' q8 blocks of 32 ([`BlockGemm`]: each weight read once
//! for the block, the up's SwiGLU in its epilogue). A prompt call's rows enter a DFlash2 draft's caches up to
//! [`WIDE`] at once ([`DenseLayers::append_wide`]), their K and V by that GEMM too, whatever the load reads its
//! blocks as. The per-head norms are `elem::rms_norm`
//! over `head_dim`-wide vectors, the rotation `elem::rope`, the append `flash::kv_append_pos_buf`, and
//! the attention `flash_gqa::enqueue_pass_256` (a group of 8 query heads per key head, else the
//! pack-of-four entry; a DFlash2 draft's heads take `enqueue_pass_p4_ring`), and a DFlash2 draft's
//! convolution `super::conv`'s. Qwen3.6's own rotation kernel (`rope_neox::head_norm_neox_append_256`) turns 64
//! dims of a q+gate row and cannot serve a draft that turns all 256 of an ungated one.
//!
//! The draft rotates NEOX pairs `(i, i + head_dim/2)`; `elem::rope` turns adjacent pairs
//! `(2i, 2i + 1)`. The loader permutes each query and key head's rows (and the two norm gains) so that
//! pair `i` of the file is adjacent pair `i`: new row `2i` is the file's `i`, new row `2i + 1` the
//! file's `i + head_dim/2`. A head's RMS norm sums the same squares in another order, and `q · k` sums
//! the same products, because q and k carry the same permutation inside every head; V and the output
//! projection are untouched. NEOX frequency `i` is then adjacent pair `i` of the host table
//! (`RopeTable`, `[cos_0, sin_0, cos_1, …]`). A Q8_0 block runs along the input axis, so permuting
//! output rows moves whole rows and changes no block.
//!
//! # Where the context lives
//!
//! Each layer holds, per key head, a plane of `cap + block` rows of `head_dim` f16 values (`block` the load's block rows, [`NARROW`] or a DFlash2 file's wider block), `cap`
//! being the window (or the context capacity of a draft with no window). A context row at position `p`
//! sits at slot `(p - base) % cap`, K stored after its rotation at its absolute position. Attention is
//! a softmax over a set of keys that are all stored rotated; it does not depend on the order the keys
//! are walked in, so the ring needs no unrolling: the flash kernel takes the first `n_keys` rows of
//! the plane, and with the visible rows at the plane's head (`min(count, cap)` of them, which is all
//! `cap` once the ring is full) the block's K and V go to the slots right behind them, rewritten by
//! every pass. A row's key count is the visible rows plus the block rows it may see (its own and the
//! earlier ones under a causal mask, all `m` otherwise). A layer's cache is preceded by `block` guard rows
//! no head reads, which let an append that wraps past the ring's end be two fixed-length launches
//! ([`DenseLayers::stage_kv`]). A wide append ends at the ring's end instead: its rows are cut there
//! ([`DraftLayers::wide_room`]).
//!
//! # Staging
//!
//! Every position-dependent word a replayed pass reads is on the card in an image the stage calls write
//! (never inside a capture): the cos/sin rows of the staged positions, the cache rows the K and V
//! appends start at, and the rows' key counts. The graphs hold launches only.
//!
//! # A DFlash2 draft's layer
//!
//! [`DenseLayers::load_dflash2`] loads the same layer from a DFlash2 draft's GGUF file, with five
//! parameters of this one stack set:
//!
//! - **Q8_0 rows as the file stores them.** The file's matrices are Q8_0; their blocks go to the card
//!   unchanged ([`Q8Rows::from_gguf`]), permuted by whole rows as above.
//! - **Heads of [`HEAD`] in groups of a multiple of [`PACK_4`]**, attended by
//!   `flash_gqa::enqueue_pass_p4_ring`.
//! - **The window per block row.** llama.cpp's standard sliding window masks a key at `p_k` for a
//!   query at `p_q` when `p_q − p_k >= window`, so block row `t`, at `pos + t`, reads the last
//!   `c_t = min(count, window − 1 − t)` context rows and every row of the (non-causal) block. The ring
//!   holds `min(window − 1, ctx) + block` rows, context row `p` at slot `(p − base) % ring`, and the
//!   block's K and V go to its positions' slots, which no row any block row reads holds: row `t`'s
//!   keys are one run of the ring, `c_t + m` rows from the slot of its first visible row, wrapping once
//!   ([`per_row_image`]). The block's append is two fixed-length launches, as a context append is.
//! - **The dynamic convolution around both sub-layers** (`super::conv`): the sub-layer's normed rows
//!   give their coefficients (`*_conv_proj`); side 0 mixes those rows before the projections, side 1
//!   the sub-layer's output before the residual add.
//! - **The target's embedding** ([`super::EmbedSource::Target`]): the load writes the mask's row into
//!   the block's rows 1.., each stage the anchor's into row 0, and the pass copies them into its input
//!   first.

use crate::DeviceBufferRaw;
use std::sync::{Mutex, PoisonError};

use cuda_core::DeviceBuffer;
use gguf::quant::Q8Block;
use gguf::{GgmlType, Split};
use model::arch::dflash2::{self, Conv, Hparams};
use model::arch::dspark::DraftHeld;
use model::embed::EmbedTable;
use model::quant::quantize_q8_0;

use super::conv::{ConvArgs, ConvKernels, Side};
use super::kv_planes::{KvPlanes, PlaneRows};
use super::stage::Inbox;
use super::w4a16::{self, Cols, Nv4Matrix, Nv4Rows, Out, W4a16};
use super::wide::{WIDE, WideAppend};
use super::{DraftLayers, LayersMark, OwnHeld, Q8Rows, planes_to_card, planes_to_host};
use crate::flash_gqa::{
    FlashGqaKernels, GROUP, GqaArgs, GqaRingArgs, HEAD, HEAD_256, PACK_4, partials_ms_len,
    partials_v_len, partials_v_len_256,
};
use crate::gemm::{
    Gemm32Args, Gemm32Kernels, Gemm32Weight, GemmAct32, GemmInput, GemmKernels, GemmRoute,
    SwigluSlots,
};
use crate::graph::capturing;
use crate::q8f32::{GemvOut, Q8_0GemvMcolArgs};
use crate::rope_table::{RopeSpec, RopeTable};
use crate::tensor::Q8ACT_MAX_K;
use crate::weights::q8_0_planes;
use crate::{DeviceTensor, Gpu, GpuError, Window, WindowMut};

const WHAT: &str = "dspark::dense";

/// The most rows of one block pass a load takes: a DFlash2 block of 16 (Muse Glimmer's draft). A load's
/// own block rows ([`DenseLayers::block_rows`]) are [`NARROW`] unless its DFlash2 file's block is wider.
pub const BLOCK_MAX: usize = 16;
/// The block rows of every load whose blocks fit the Q8_0 row kernel's eight columns: the speculators
/// and DFlash drafts, and a DFlash2 draft of blocks up to eight.
pub const NARROW: usize = 8;
/// Rows one [`DenseLayers::stage_kv`] stages for the row kernel's append; a wide one
/// ([`DenseLayers::append_wide`]) stages up to the load's [`DenseLayers::wide_room`].
pub const APPEND_MAX: usize = NARROW;
/// Whether the attention takes the tensor-core segment pass.
const MMA: bool = false;

/// A draft's weights by the names of its statement, in the forms a load takes: bf16 bits, the form a
/// safetensors draft stores every tensor in ([`Bf16Source::bf16`]), Q8_0 rows on the card
/// ([`Bf16Source::q8_rows`]) and f32 values ([`Bf16Source::f32s`]). The last two are made from the
/// bf16 unless a source overrides them: a file that holds Q8_0 blocks hands them over unchanged and
/// f32 values as stored ([`GgufSource`]). The owner of a file format implements it.
pub trait Bf16Source {
    /// Tensor `name` as its bits and shape (rows first), or a named error.
    fn bf16(&self, name: &str) -> Result<(&[u16], &[usize]), GpuError>;

    /// Tensor `name`'s shape, rows first, or a named error.
    fn shape(&self, name: &str) -> Result<Vec<usize>, GpuError> {
        Ok(self.bf16(name)?.1.to_vec())
    }

    /// Tensor `name`, `rows` rows of `k` values, as Q8_0 rows on the card, row `r` of the result
    /// being the file's row `pick(r)`: the bf16 quantized on the host ([`Q8Rows::from_bf16`]).
    /// Another shape is refused by name.
    fn q8_rows(
        &self,
        gpu: &Gpu,
        name: &str,
        rows: usize,
        k: usize,
        pick: &(dyn Fn(usize) -> usize + Sync),
    ) -> Result<Q8Rows, GpuError> {
        Q8Rows::from_bf16(gpu, bits_of(self, name, &[rows, k])?, rows, k, pick)
    }

    /// Tensor `name` of shape `shape` (rows first) as f32 values: the bf16 widened. Another shape is
    /// refused by name.
    fn f32s(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, GpuError> {
        Ok(widen(bits_of(self, name, shape)?))
    }
}

/// Tensor `name` of `src` as bf16 bits of shape `want`, refused by name otherwise.
fn bits_of<'a, S: Bf16Source + ?Sized>(
    src: &'a S,
    name: &str,
    want: &[usize],
) -> Result<&'a [u16], GpuError> {
    let (bits, shape) = src.bf16(name)?;
    if shape != want || bits.len() != want.iter().product::<usize>() {
        return Err(shape_err(format!(
            "{name} is {shape:?} ({} values); the load reads {want:?}",
            bits.len()
        )));
    }
    Ok(bits)
}

/// A draft whose layer matrices are ModelOpt NVFP4 (W4A16_NVFP4, [`w4a16`]) and whose other
/// tensors are bf16 ([`Bf16Source`]): an NVFP4 assistant folder.
pub trait Nv4Source: Bf16Source {
    /// Matrix `stem` of `rows` rows of `k` values as stored: `stem.weight`'s codes,
    /// `stem.weight_scale`'s E4M3 scales and `stem.weight_scale_2`, refused by name in another
    /// shape or type.
    fn nv4(&self, stem: &str, rows: usize, k: usize) -> Result<Nv4Matrix<'_>, GpuError>;
}

/// A draft's GGUF file read by the names of the draft's statement ([`Bf16Source`]): `names` maps a
/// statement name to the file's. Each form is read from what the file stores: a Q8_0 matrix goes to
/// the card with the file's blocks unchanged, a BF16 one is quantized on the host as a safetensors
/// draft's is; f32 values are the file's F32 values or its BF16 ones widened, and bf16 bits only a
/// BF16 tensor's. A name the map does not take, a tensor the file does not hold, another shape and a
/// type a form does not read are refused by name.
pub struct GgufSource<'a> {
    split: &'a Split,
    names: &'a (dyn Fn(&str) -> Option<String> + Sync),
    /// Every tensor of the file: its name and its shape rows first (ggml's `ne` reversed).
    shapes: Vec<(String, Vec<usize>)>,
}

impl<'a> GgufSource<'a> {
    /// `split` read by the statement's names, `names` giving each one's name in the file. Load-time
    /// only.
    #[must_use]
    pub fn new(
        split: &'a Split,
        names: &'a (dyn Fn(&str) -> Option<String> + Sync),
    ) -> GgufSource<'a> {
        let shapes = split
            .iter_tensors()
            .map(|(_, t)| {
                let shape = t.dims.iter().rev().map(|&d| d as usize).collect();
                (t.name.clone(), shape)
            })
            .collect();
        GgufSource {
            split,
            names,
            shapes,
        }
    }

    /// Statement name `name`'s tensor: its name in the file, its type and its shape rows first.
    fn find(&self, name: &str) -> Result<(&str, GgmlType, &[usize]), GpuError> {
        let file = (self.names)(name).ok_or_else(|| {
            shape_err(format!("{name}: no tensor of the GGUF draft's names is it"))
        })?;
        let (n, shape) = self
            .shapes
            .iter()
            .find(|(n, _)| *n == file)
            .ok_or_else(|| GpuError::tensor(WHAT, &file, "in the draft file"))?;
        let (_, info) = self
            .split
            .find(n)
            .ok_or_else(|| GpuError::tensor(WHAT, n, "in the draft file"))?;
        Ok((n, info.ty, shape))
    }

    /// Statement name `name`'s tensor, refused by name unless its shape is `want`.
    fn find_shaped(&self, name: &str, want: &[usize]) -> Result<(&str, GgmlType), GpuError> {
        let (file, ty, shape) = self.find(name)?;
        if shape != want {
            return Err(shape_err(format!(
                "{name} ({file}) is {shape:?}; the load reads {want:?}"
            )));
        }
        Ok((file, ty))
    }
}

impl Bf16Source for GgufSource<'_> {
    fn bf16(&self, name: &str) -> Result<(&[u16], &[usize]), GpuError> {
        let (file, ty, shape) = self.find(name)?;
        if ty != GgmlType::BF16 {
            return Err(shape_err(format!(
                "{name} ({file}) is {ty}; bf16 bits are read from a BF16 tensor only"
            )));
        }
        let bytes = self.split.data(file)?;
        // SAFETY: every bit pattern is a `u16`; `align_to` returns the aligned middle only, and the
        // prefix and suffix are refused below, so the whole tensor is that middle.
        let (head, mid, tail) = unsafe { bytes.align_to::<u16>() };
        if !head.is_empty() || !tail.is_empty() {
            return Err(shape_err(format!(
                "{file}: its bytes are not 2-byte aligned in the file"
            )));
        }
        Ok((mid, shape))
    }

    fn shape(&self, name: &str) -> Result<Vec<usize>, GpuError> {
        Ok(self.find(name)?.2.to_vec())
    }

    fn q8_rows(
        &self,
        gpu: &Gpu,
        name: &str,
        rows: usize,
        k: usize,
        pick: &(dyn Fn(usize) -> usize + Sync),
    ) -> Result<Q8Rows, GpuError> {
        match self.find_shaped(name, &[rows, k])? {
            (file, GgmlType::Q8_0) => {
                Q8Rows::gguf_rows(gpu, self.split, file, &Take::all(rows, k, pick))
            }
            (_, GgmlType::BF16) => Q8Rows::from_bf16(gpu, self.bf16(name)?.0, rows, k, pick),
            (file, ty) => Err(shape_err(format!(
                "{name} ({file}) is {ty}; the card's Q8_0 rows are read from Q8_0 or BF16"
            ))),
        }
    }

    fn f32s(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, GpuError> {
        match self.find_shaped(name, shape)? {
            (file, GgmlType::F32) => {
                let dims: Vec<usize> = shape.iter().rev().copied().collect();
                gguf_f32(self.split, file, &dims)
            }
            (_, GgmlType::BF16) => Ok(widen(self.bf16(name)?.0)),
            (file, ty) => Err(shape_err(format!(
                "{name} ({file}) is {ty}; f32 values are read from F32 or BF16"
            ))),
        }
    }
}

/// What a draft's config states about its dense layers; the widths come from the tensors' shapes.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseSpec {
    /// Decoder layers to load.
    pub layers: usize,
    /// The RMS norms' epsilon.
    pub eps: f32,
    /// The rotary base.
    pub rope_theta: f32,
    /// How many context rows back each layer reads; `None` is the whole context.
    pub window: Option<usize>,
    /// Whether a block row attends to the block's earlier rows only; `false` is every row of the block.
    pub block_causal: bool,
    /// The most positions a context holds: a draft with no window keeps every row, a windowed one
    /// never needs more rows than this either.
    pub ctx: usize,
}

/// The layers' widths, read from the first layer's tensors and held equal by every other layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseDims {
    /// The draft's hidden width.
    pub hidden: usize,
    /// Query heads.
    pub n_q: usize,
    /// Key/value heads.
    pub n_kv: usize,
    /// Values per head.
    pub head_dim: usize,
    /// The MLP's inner width.
    pub inter: usize,
}

fn name(layer: usize, tail: &str) -> String {
    format!("layers.{layer}.{tail}")
}

fn shape_err(detail: String) -> GpuError {
    GpuError::shape(WHAT, detail)
}

fn matrix<'a>(
    src: &'a dyn Bf16Source,
    layer: usize,
    tail: &str,
    rows: usize,
    k: usize,
) -> Result<&'a [u16], GpuError> {
    let n = name(layer, tail);
    let (bits, shape) = src.bf16(&n)?;
    if shape != [rows, k] || bits.len() != rows * k {
        return Err(shape_err(format!(
            "{n} is {shape:?} ({} values); the layer wants [{rows}, {k}]",
            bits.len()
        )));
    }
    Ok(bits)
}

fn vector<'a>(
    src: &'a dyn Bf16Source,
    layer: usize,
    tail: &str,
    len: usize,
) -> Result<&'a [u16], GpuError> {
    let n = name(layer, tail);
    let (bits, shape) = src.bf16(&n)?;
    if shape != [len] || bits.len() != len {
        return Err(shape_err(format!(
            "{n} is {shape:?}; the layer wants [{len}]"
        )));
    }
    Ok(bits)
}

impl DenseDims {
    /// The widths of `src`'s layer 0, refused by name when the head is not one this stack runs: a head of
    /// 256 values, and a query group the attention entries serve.
    pub fn read(src: &dyn Bf16Source) -> Result<DenseDims, GpuError> {
        let dim = |tail: &str, axis: usize| -> Result<usize, GpuError> {
            let n = name(0, tail);
            let (_, shape) = src.bf16(&n)?;
            match shape {
                [_, _] | [_] => shape
                    .get(axis)
                    .copied()
                    .ok_or_else(|| shape_err(format!("{n} is {shape:?}: no axis {axis}"))),
                other => Err(shape_err(format!(
                    "{n} is {other:?}: not a matrix or a vector"
                ))),
            }
        };
        let head_dim = dim("self_attn.q_norm.weight", 0)?;
        let hidden = dim("input_layernorm.weight", 0)?;
        let q_rows = dim("self_attn.q_proj.weight", 0)?;
        let k_rows = dim("self_attn.k_proj.weight", 0)?;
        let inter = dim("mlp.gate_proj.weight", 0)?;
        if head_dim != HEAD_256 {
            return Err(shape_err(format!(
                "heads of {head_dim} values; the attention entries serve {HEAD_256}"
            )));
        }
        if q_rows % head_dim != 0 || k_rows % head_dim != 0 || k_rows == 0 {
            return Err(shape_err(format!(
                "q_proj has {q_rows} rows and k_proj {k_rows}: not whole heads of {head_dim}"
            )));
        }
        let (n_q, n_kv) = (q_rows / head_dim, k_rows / head_dim);
        if n_q % n_kv != 0 || !(n_q / n_kv == GROUP || (n_q / n_kv) % PACK_4 == 0) {
            return Err(shape_err(format!(
                "{n_q} query heads over {n_kv} key heads: a group of {GROUP} or a multiple of {PACK_4}"
            )));
        }
        for (what, v) in [("hidden", hidden), ("inter", inter), ("q width", q_rows)] {
            if v == 0 || v % 32 != 0 {
                return Err(shape_err(format!(
                    "{what} {v}: the Q8_0 rows run in blocks of 32 values"
                )));
            }
        }
        Ok(DenseDims {
            hidden,
            n_q,
            n_kv,
            head_dim,
            inter,
        })
    }

    /// Context rows each key head's plane holds in a ring (the block's scratch rows are behind them).
    #[must_use]
    pub fn ring(spec: &DenseSpec) -> usize {
        spec.window.map_or(spec.ctx, |w| w.min(spec.ctx)).max(1)
    }

    /// Card bytes of `spec.layers` layers at `spec.ctx` positions: the Q8_0 weights, the norm gains, every
    /// layer's K and V planes, the pass's scratch and the images.
    #[must_use]
    pub fn card_bytes(&self, spec: &DenseSpec) -> u64 {
        self.bytes(spec, Features::NONE)
    }

    /// [`DenseDims::card_bytes`] of layers that embed the block from the target's table
    /// ([`DenseLayers::load_target_embed`]): the plain layer plus the staged anchor and mask rows.
    pub fn card_bytes_target_embed(&self, spec: &DenseSpec) -> u64 {
        self.bytes(
            spec,
            Features {
                target_embed: true,
                ..Features::NONE
            },
        )
    }

    /// [`DenseDims::card_bytes`] of layers with `f` set: the convolution's weights and scratch, the
    /// target embedding's rows, the per-row window's ring and image.
    fn bytes(&self, spec: &DenseSpec, f: Features) -> u64 {
        let DenseDims {
            hidden: h,
            n_q,
            n_kv,
            head_dim: hd,
            inter,
        } = *self;
        let q8 = |rows: usize, k: usize| (rows * (k + k / 16)) as u64;
        let mat = if f.nv4 { Nv4Rows::bytes_at } else { q8 };
        let conv_weights = f.conv.map_or(0, |c| {
            2 * q8(c.coeffs(h), h) + 2 * 4 * (2 * c.kernel * h) as u64
        });
        let weights = mat(n_q * hd, h)
            + mat(2 * n_kv * hd, h)
            + mat(h, n_q * hd)
            + mat(2 * inter, h)
            + mat(h, inter)
            + 4 * (2 * h + 2 * hd) as u64
            + conv_weights;
        let planes = ring_planes(ring_cap(spec, f), f.block);
        let kv = 2 * 2 * ((f.block + n_kv * planes) * hd) as u64;
        let m = f.block;
        let conv_scratch = f.conv.map_or(0, |c| 4 * (m * (c.coeffs(h) + 2 * h)) as u64);
        let embed = if f.target_embed {
            4 * (m * h) as u64
        } else {
            0
        };
        let gemm = if f.nv4 {
            Nv4Pass::bytes_at(m, *self)
        } else if m > NARROW {
            BlockGemm::bytes_at(m, (h, n_q * hd, inter))
        } else {
            0
        };
        // The rows the K and V scratch and the append's cos/sin hold: a block's or a wide append's.
        let kv_rows = m.max(wide_rows(spec, f));
        let scratch = 4 * (m * (5 * h + 3 * inter + 4 * n_q * hd) + kv_rows * 2 * n_kv * hd) as u64
            + 4 * (partials_v(m, n_q, hd) + partials_ms_len(m, n_q)) as u64
            + 4 * ((m + kv_rows) * hd + block_words(n_kv, f) + 2 * n_kv) as u64
            + conv_scratch
            + embed
            + gemm;
        spec.layers as u64 * (weights + kv) + scratch
    }
}

fn ring_planes(cap: usize, block: usize) -> usize {
    cap + block
}

/// Context rows a key head's ring holds: the window or the context (the module doc), and under the
/// per-row window the last block row's `window − 1` rows behind the block's own.
fn ring_cap(spec: &DenseSpec, f: Features) -> usize {
    match f.per_row {
        None => DenseDims::ring(spec),
        Some(w) => (w - 1).min(spec.ctx) + f.block,
    }
}

/// Rows a wide append of the load holds at most: [`WIDE`], or the ring where it is shorter; 0 for a load
/// without one ([`Features::wide`]) or whose ring holds no more than the row kernel's append.
fn wide_rows(spec: &DenseSpec, f: Features) -> usize {
    let rows = WIDE.min(ring_cap(spec, f));
    if f.wide && rows > APPEND_MAX { rows } else { 0 }
}

/// Words of the block's image: the block append's first rows and the rows' key counts, and under the
/// per-row window the append's second rows and the rows' first ring rows ([`per_row_image`]).
fn block_words(n_kv: usize, f: Features) -> usize {
    let one = n_kv + f.block;
    if f.per_row.is_some() { 2 * one } else { one }
}

/// The attention's `Σ exp·V` partials for `m` rows of `n_q` heads of `hd` values.
fn partials_v(m: usize, n_q: usize, hd: usize) -> usize {
    if hd == HEAD_256 {
        partials_v_len_256(m, n_q)
    } else {
        partials_v_len(m, n_q)
    }
}

/// What a load sets beyond the plain layer ([`DenseLayers::load`] sets none; the module doc's DFlash2
/// section names each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Features {
    /// The window cut per block row, of this many positions; `None` is the ring's rule.
    per_row: Option<usize>,
    /// The convolution around both sub-layers.
    conv: Option<Conv>,
    /// Whether the layers embed the block from the target's table.
    target_embed: bool,
    /// Rows of the widest block pass, [`NARROW`] or a DFlash2 file's wider block; also the guard rows
    /// before the planes, the longest fixed-length append that may wrap.
    block: usize,
    /// Whether the projections are NVFP4 ([`Mats::Nv4`]).
    nv4: bool,
    /// Whether a prompt call's rows are appended by the GEMM ([`DenseLayers::append_wide`]).
    wide: bool,
}

impl Features {
    const NONE: Features = Features {
        per_row: None,
        conv: None,
        target_embed: false,
        block: NARROW,
        nv4: false,
        wide: false,
    };
}

/// Block row `t`'s run of the ring under the per-row window: the last `min(count, window − 1 − t)`
/// context rows, then the block's own rows (its earlier ones and itself when `causal`, all `m`
/// otherwise). Its first context row is the ring's slot `(count − c_t) % cap`.
#[derive(Clone, Copy, Debug)]
struct PerRow {
    window: usize,
    cap: usize,
    count: usize,
    m: usize,
    causal: bool,
}

impl PerRow {
    /// Context rows row `t` reads.
    fn context(&self, t: usize) -> usize {
        self.count.min(self.window - 1 - t)
    }

    /// Row `t`'s key count.
    fn keys(&self, t: usize) -> usize {
        self.context(t) + if self.causal { t + 1 } else { self.m }
    }

    /// The ring slot of row `t`'s first key.
    fn first_slot(&self, t: usize) -> usize {
        (self.count - self.context(t)) % self.cap
    }
}

/// The block's image under the per-row window, `row(h, slot)` the cache row of key head `h`'s `slot`:
/// the block append's first launch's row per key head (the slot of the block's first position), the
/// `block` rows' key counts, the second launch's row per key head (the first launch's again, or
/// `wrap` rows before slot 0 when the block runs past the ring's end), and the rows' first ring
/// slots. Rows past `m` are padding no launch reads.
fn per_row_image(
    p: PerRow,
    (n_kv, block): (usize, usize),
    row: impl Fn(usize, usize) -> u32,
) -> Vec<u32> {
    let word = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
    let slot0 = p.count % p.cap;
    let wrap = if slot0 + p.m > p.cap {
        p.cap - slot0
    } else {
        0
    };
    let mut words: Vec<u32> = (0..n_kv).map(|h| row(h, slot0)).collect();
    words.extend((0..block).map(|t| word(p.keys(t))));
    words.extend((0..n_kv).map(|h| {
        if wrap == 0 {
            row(h, slot0)
        } else {
            row(h, 0) - word(wrap)
        }
    }));
    words.extend((0..block).map(|t| word(p.first_slot(t))));
    words
}

/// `bits` widened to f32.
pub(super) fn widen(bits: &[u16]) -> Vec<f32> {
    bits.iter()
        .map(|&b| f32::from_bits(u32::from(b) << 16))
        .collect()
}

/// The file's index of new row `j` of a head of `hd` values after the NEOX-to-adjacent permutation
/// (the module doc): new `2i` is `i`, new `2i + 1` is `i + hd/2`.
pub(super) fn adjacent_pairs(hd: usize, j: usize) -> usize {
    if j.is_multiple_of(2) {
        j / 2
    } else {
        hd / 2 + j / 2
    }
}

impl Q8Rows {
    /// `rows` rows of `k` values quantized from bf16 on the host, row `r` of the result being row `pick(r)`
    /// of `bits` (`k` a multiple of 32). The blocks are `quantize_q8_0`'s, the engine's one Q8_0 rule; the
    /// card gets them in the two-plane layout of `q8_0_planes`. The bf16 is kept nowhere.
    pub fn from_bf16(
        gpu: &Gpu,
        bits: &[u16],
        rows: usize,
        k: usize,
        pick: &(dyn Fn(usize) -> usize + Sync),
    ) -> Result<Q8Rows, GpuError> {
        if k == 0 || !k.is_multiple_of(32) || bits.len() != rows * k {
            return Err(shape_err(format!(
                "{} values for {rows} rows of {k}: a Q8_0 row runs in blocks of 32 values",
                bits.len()
            )));
        }
        // Each chunk of rows is quantized on the resident pool and handed back once, tagged by its first row.
        let parts: Mutex<Vec<(usize, Vec<Q8Block>)>> = Mutex::new(Vec::new());
        threads::pool().for_each_chunk(rows, |range| {
            let mut blocks = Vec::with_capacity(range.len() * (k / 32));
            let mut vals = [0.0f32; 32];
            for r in range.clone() {
                let row = &bits[pick(r) * k..][..k];
                for blk in row.as_chunks::<32>().0 {
                    for (v, &b) in vals.iter_mut().zip(blk) {
                        *v = f32::from_bits(u32::from(b) << 16);
                    }
                    blocks.push(quantize_q8_0(&vals));
                }
            }
            parts
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((range.start, blocks));
        });
        let mut parts = parts.into_inner().unwrap_or_else(PoisonError::into_inner);
        parts.sort_by_key(|(first, _)| *first);
        let blocks: Vec<Q8Block> = parts.into_iter().flat_map(|(_, b)| b).collect();
        upload_blocks(gpu, &blocks, rows, k)
    }

    /// Tensor `name` of `split`, a matrix of `rows` rows of `k` values (ggml `[k, rows]`), on the
    /// card in the two-plane layout of `q8_0_planes`: a Q8_0 matrix with the file's blocks unchanged,
    /// a Q4_K or BF16 one decoded and quantized to Q8_0 ([`dflash2::Ty::Q8_0`]). A missing tensor,
    /// another type and another shape are refused by name.
    pub fn from_gguf(
        gpu: &Gpu,
        split: &Split,
        name: &str,
        rows: usize,
        k: usize,
    ) -> Result<Q8Rows, GpuError> {
        Self::gguf_rows(gpu, split, name, &Take::all(rows, k, &|r| r))
    }

    /// Tensor `name` of `split`, a Q8_0 tensor of ggml shape `dims` (any rank) whose values are
    /// `rows` rows of `k` in file order, on the card as [`Q8Rows::from_gguf`] puts a matrix: a
    /// stack of per-head matrices read as one matrix of every head's rows. Another element count
    /// is refused by name, as a missing tensor, another type and another shape are.
    pub fn from_gguf_dims(
        gpu: &Gpu,
        split: &Split,
        name: &str,
        dims: &[usize],
        rows: usize,
        k: usize,
    ) -> Result<Q8Rows, GpuError> {
        if k == 0 || !k.is_multiple_of(32) || dims.iter().product::<usize>() != rows * k {
            return Err(shape_err(format!(
                "{name}: {dims:?} as {rows} Q8_0 rows of {k} values"
            )));
        }
        let bytes = gguf_tensor(split, name, GgmlType::Q8_0, dims)?;
        let blocks: Vec<Q8Block> = bytes
            .as_chunks::<34>()
            .0
            .iter()
            .map(Q8Block::from_bytes)
            .collect();
        if blocks.len() != rows * (k / 32) {
            return Err(shape_err(format!(
                "{name}: {} bytes as {rows} Q8_0 rows of {k} values",
                bytes.len()
            )));
        }
        upload_blocks(gpu, &blocks, rows, k)
    }

    /// [`Q8Rows::from_gguf`] of the rows `take` names.
    fn gguf_rows(
        gpu: &Gpu,
        split: &Split,
        name: &str,
        take: &Take<'_>,
    ) -> Result<Q8Rows, GpuError> {
        let k = take.k;
        if k == 0 || !k.is_multiple_of(32) {
            return Err(shape_err(format!(
                "{name}: rows of {k} values; a Q8_0 row runs in blocks of 32 values"
            )));
        }
        let ty = matrix_type(split, name)?;
        let bytes = gguf_tensor(split, name, ty, &[k, take.file_rows])?;
        let row_bytes = row_bytes(ty, k).ok_or_else(|| {
            shape_err(format!(
                "{name} is {ty}: rows of {k} values are no whole number of its blocks"
            ))
        })?;
        let mut blocks = Vec::with_capacity(take.rows * (k / 32));
        let mut vals = vec![0.0f32; if ty == GgmlType::Q8_0 { 0 } else { k }];
        for r in 0..take.rows {
            let src = (take.pick)(r);
            let row = bytes
                .get(src * row_bytes..(src + 1) * row_bytes)
                .ok_or_else(|| {
                    shape_err(format!(
                        "{name}: row {src} of a matrix of {} rows",
                        take.file_rows
                    ))
                })?;
            if ty == GgmlType::Q8_0 {
                blocks.extend(row.as_chunks::<34>().0.iter().map(Q8Block::from_bytes));
            } else {
                gguf::quant::dequant_row(ty, row, &mut vals)
                    .map_err(|e| shape_err(format!("{name}: row {src}: {e}")))?;
                blocks.extend(vals.as_chunks::<32>().0.iter().map(|c| quantize_q8_0(c)));
            }
        }
        upload_blocks(gpu, &blocks, take.rows, k)
    }
}

/// The type a draft matrix `name` is read from: Q8_0 blocks go to the card as the file stores them, and
/// a matrix of another type the file's reader states (Meta's DFlash2 file holds Q4_K and BF16 ones) is
/// decoded row by row and quantized to Q8_0 by the engine's one Q8_0 rule, on the host at load.
fn matrix_type(split: &Split, name: &str) -> Result<GgmlType, GpuError> {
    let (_, info) = split
        .find(name)
        .ok_or_else(|| GpuError::tensor(WHAT, name, "in the draft file"))?;
    if dflash2::Ty::Q8_0.takes(info.ty) {
        Ok(info.ty)
    } else {
        Err(shape_err(format!(
            "{name} is {}; the draft's Q8_0 rows are read from {}",
            info.ty,
            dflash2::MATRIX_TYPES
        )))
    }
}

/// Bytes of one row of `k` values of type `ty`; `None` when `k` is no whole number of its blocks.
fn row_bytes(ty: GgmlType, k: usize) -> Option<usize> {
    let (blck, size) = (ty.blck_size()? as usize, ty.type_size()? as usize);
    (blck > 0 && k.is_multiple_of(blck)).then(|| k / blck * size)
}

/// `blocks`, `rows` rows of `k` values, on the card in the two-plane layout of `q8_0_planes`.
pub(super) fn upload_blocks(
    gpu: &Gpu,
    blocks: &[Q8Block],
    rows: usize,
    k: usize,
) -> Result<Q8Rows, GpuError> {
    let (qs, d) = q8_0_planes(blocks);
    let stream = gpu.stream();
    Ok(Q8Rows {
        qs: DeviceTensor::upload(stream, &qs, rows, k / 4)?,
        d: DeviceTensor::upload(stream, &d, rows, k / 32)?,
    })
}

/// Tensor `name` of `split`'s bytes, refused by name when it is missing or is not of type `ty` and
/// shape `dims` (ggml's `ne` order).
pub fn gguf_tensor<'a>(
    split: &'a Split,
    name: &str,
    ty: GgmlType,
    dims: &[usize],
) -> Result<&'a [u8], GpuError> {
    let (shard, info) = split
        .find(name)
        .ok_or_else(|| GpuError::tensor(WHAT, name, "in the draft file"))?;
    let want: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
    // In the `ggml_n_dims` form: a writer may leave a one-row matrix's unit dim out.
    if info.ty != ty || gguf::ggml_n_dims(&info.dims) != gguf::ggml_n_dims(&want) {
        return Err(shape_err(format!(
            "{name} is {} {:?}; the layers read {ty} {want:?}",
            info.ty, info.dims
        )));
    }
    let file = split
        .shard(shard)
        .ok_or_else(|| shape_err(format!("{name} names shard {shard}")))?;
    Ok(file.data(info)?)
}

/// Tensor `name` of `split`, f32 values of shape `dims` (ggml's `ne` order), refused as
/// [`Q8Rows::from_gguf`] refuses.
pub fn gguf_f32(split: &Split, name: &str, dims: &[usize]) -> Result<Vec<f32>, GpuError> {
    let bytes = gguf_tensor(split, name, GgmlType::F32, dims)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

/// Which rows of a matrix a load takes: `rows` rows, row `r` the file's row `pick(r)` of
/// `file_rows` rows of `k` values.
struct Take<'a> {
    file_rows: usize,
    k: usize,
    rows: usize,
    pick: &'a (dyn Fn(usize) -> usize + Sync),
}

impl<'a> Take<'a> {
    /// Every row of a matrix of `rows` rows of `k`, in `pick`'s order.
    fn all(rows: usize, k: usize, pick: &'a (dyn Fn(usize) -> usize + Sync)) -> Take<'a> {
        Take {
            file_rows: rows,
            k,
            rows,
            pick,
        }
    }
}

/// A layer's tensors by role; each source names them in its file's terms.
#[derive(Clone, Copy, Debug)]
enum Role {
    InNorm,
    PostNorm,
    Q,
    K,
    V,
    QNorm,
    KNorm,
    O,
    Gate,
    Up,
    Down,
    AttnConvProj,
    AttnConvBase,
    FfnConvProj,
    FfnConvBase,
}

impl Role {
    /// The name's tail in a safetensors draft (`layers.{l}.` before it).
    fn hf(self) -> &'static str {
        match self {
            Role::InNorm => "input_layernorm.weight",
            Role::PostNorm => "post_attention_layernorm.weight",
            Role::Q => "self_attn.q_proj.weight",
            Role::K => "self_attn.k_proj.weight",
            Role::V => "self_attn.v_proj.weight",
            Role::QNorm => "self_attn.q_norm.weight",
            Role::KNorm => "self_attn.k_norm.weight",
            Role::O => "self_attn.o_proj.weight",
            Role::Gate => "mlp.gate_proj.weight",
            Role::Up => "mlp.up_proj.weight",
            Role::Down => "mlp.down_proj.weight",
            Role::AttnConvProj => "attention_conv.kernel_projection.weight",
            Role::AttnConvBase => "attention_conv.base_kernel",
            Role::FfnConvProj => "mlp_conv.kernel_projection.weight",
            Role::FfnConvBase => "mlp_conv.base_kernel",
        }
    }

    /// The stem of an NVFP4 matrix's tensors in a safetensors draft ([`Nv4Source::nv4`]).
    fn stem(self) -> &'static str {
        let name = self.hf();
        name.strip_suffix(".weight").unwrap_or(name)
    }

    /// The name's tail in a DFlash2 GGUF draft (`dflash2::names::blk`).
    fn gguf(self) -> &'static str {
        match self {
            Role::InNorm => "attn_norm.weight",
            Role::PostNorm => "ffn_norm.weight",
            Role::Q => "attn_q.weight",
            Role::K => "attn_k.weight",
            Role::V => "attn_v.weight",
            Role::QNorm => "attn_q_norm.weight",
            Role::KNorm => "attn_k_norm.weight",
            Role::O => "attn_output.weight",
            Role::Gate => "ffn_gate.weight",
            Role::Up => "ffn_up.weight",
            Role::Down => "ffn_down.weight",
            Role::AttnConvProj => "attn_conv_proj.weight",
            Role::AttnConvBase => "attn_conv_base",
            Role::FfnConvProj => "ffn_conv_proj.weight",
            Role::FfnConvBase => "ffn_conv_base",
        }
    }
}

/// Where a load reads a layer's tensors.
trait LayerSource {
    /// The rows `take` names of layer `l`'s `role` matrix as Q8_0 rows on the card.
    fn rows(&self, gpu: &Gpu, l: usize, role: Role, take: &Take<'_>) -> Result<Q8Rows, GpuError>;

    /// Layer `l`'s `role` values of shape `dims` (ggml's `ne` order), widened to f32.
    fn values(&self, l: usize, role: Role, dims: &[usize]) -> Result<Vec<f32>, GpuError>;

    /// Layer `l`'s `role` matrix of `rows` rows of `k` values as stored NVFP4, refused by name
    /// where the source holds its matrices in another form.
    fn nv4(&self, l: usize, role: Role, rows: usize, k: usize) -> Result<Nv4Matrix<'_>, GpuError> {
        Err(shape_err(format!(
            "layer {l}'s {role:?} ({rows} rows of {k}): this draft holds no NVFP4 matrix"
        )))
    }
}

/// An NVFP4 assistant folder's layers ([`Nv4Source`]): the projections NVFP4 as stored, the
/// convolutions' coefficient projections quantized to Q8_0 on the host, the vectors and the
/// convolutions' bases widened. A base of HF shape `[2, kernel, n]` holds ggml's `[n, kernel, 2]`
/// in the same order.
struct FolderDraft<'a>(&'a dyn Nv4Source);

impl LayerSource for FolderDraft<'_> {
    fn rows(&self, gpu: &Gpu, l: usize, role: Role, take: &Take<'_>) -> Result<Q8Rows, GpuError> {
        HfDraft(self.0).rows(gpu, l, role, take)
    }

    fn values(&self, l: usize, role: Role, dims: &[usize]) -> Result<Vec<f32>, GpuError> {
        match *dims {
            [len] => Ok(widen(vector(self.0, l, role.hf(), len)?)),
            [n, kernel, sides] => Ok(widen(bits_of(
                self.0,
                &name(l, role.hf()),
                &[sides, kernel, n],
            )?)),
            _ => Err(shape_err(format!(
                "{role:?} of shape {dims:?}: a folder draft's layer holds vectors and \
                 convolution bases"
            ))),
        }
    }

    fn nv4(&self, l: usize, role: Role, rows: usize, k: usize) -> Result<Nv4Matrix<'_>, GpuError> {
        self.0.nv4(&name(l, role.stem()), rows, k)
    }
}

/// A safetensors draft's layers: every matrix quantized to Q8_0 on the host.
struct HfDraft<'a>(&'a dyn Bf16Source);

impl LayerSource for HfDraft<'_> {
    fn rows(&self, gpu: &Gpu, l: usize, role: Role, take: &Take<'_>) -> Result<Q8Rows, GpuError> {
        let k = take.k;
        let bits = matrix(self.0, l, role.hf(), take.file_rows, k)?;
        let part = bits.get(..take.rows * k).ok_or_else(|| {
            shape_err(format!(
                "{role:?}: rows 0..{} of {}",
                take.rows, take.file_rows
            ))
        })?;
        Q8Rows::from_bf16(gpu, part, take.rows, k, take.pick)
    }

    fn values(&self, l: usize, role: Role, dims: &[usize]) -> Result<Vec<f32>, GpuError> {
        match *dims {
            [len] => Ok(widen(vector(self.0, l, role.hf(), len)?)),
            _ => Err(shape_err(format!(
                "{role:?} of shape {dims:?}: a safetensors draft's layer holds vectors only"
            ))),
        }
    }
}

/// A DFlash2 GGUF draft's layers: its matrices as Q8_0 rows ([`Q8Rows::from_gguf`]) and the f32 values as
/// the file stores them.
struct GgufDraft<'a>(&'a Split);

impl LayerSource for GgufDraft<'_> {
    fn rows(&self, gpu: &Gpu, l: usize, role: Role, take: &Take<'_>) -> Result<Q8Rows, GpuError> {
        Q8Rows::gguf_rows(gpu, self.0, &dflash2::names::blk(l, role.gguf()), take)
    }

    fn values(&self, l: usize, role: Role, dims: &[usize]) -> Result<Vec<f32>, GpuError> {
        gguf_f32(self.0, &dflash2::names::blk(l, role.gguf()), dims)
    }
}

/// One layer's convolution weights (`super::conv`): each sub-layer's coefficient projection and base.
struct ConvWeights {
    attn_proj: Q8Rows,
    attn_base: DeviceBuffer<f32>,
    ffn_proj: Q8Rows,
    ffn_base: DeviceBuffer<f32>,
}

/// The convolution's module, shape and scratch.
struct ConvPass {
    k: ConvKernels,
    conv: Conv,
    /// The rows' width.
    n: usize,
    /// The rows' coefficients, the load's block rows of [`Conv::coeffs`].
    coeff: DeviceBuffer<f32>,
    /// Side 0's output: the sub-layer's projections' input.
    xc: DeviceBuffer<f32>,
    /// Side 1's output: what the residual adds.
    cv: DeviceBuffer<f32>,
}

/// How [`ConvPass::input`] projects `xn` into convolution coefficients.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ConvMode {
    /// Exact f32 Q8_0 gemv.
    Gemv,
    /// BF16 tensor-core `q8_0_w8a16`, staging BF16 pairs in `self.cv`.
    W8a16,
}

impl ConvPass {
    /// Side 0 over `xn`, a sub-layer's `m` normed rows: their coefficients from `proj`, then the mix
    /// into `xc`. Under [`ConvMode::W8a16`] (at `2..=16` rows and 128-aligned width) packs BF16
    /// pairs into `self.cv` (free until [`ConvPass::output`]) and runs `q8_0_w8a16`.
    fn input(
        &mut self,
        gpu: &Gpu,
        proj: &Q8Rows,
        base: &DeviceBuffer<f32>,
        xn: &DeviceBuffer<f32>,
        m: usize,
        mode: ConvMode,
    ) -> Result<(), GpuError> {
        if mode == ConvMode::W8a16 && (2..=16).contains(&m) && self.n.is_multiple_of(128) {
            let stream = gpu.stream();
            gpu.elem().enqueue_to_bf16_pairs(
                stream,
                xn,
                m * self.n,
                gpu.unlabelled_sink(),
                &mut self.cv,
            )?;
            gpu.q8f32().enqueue_q8_0_w8a16(
                stream,
                (&proj.qs, &proj.d),
                &self.cv,
                m,
                &mut self.coeff,
            )?;
        } else {
            gemv(gpu, proj, xn, m, &mut self.coeff)?;
        }
        self.mix(gpu, base, xn, m, Side::Input)
    }

    /// Side 1 over `out`, the sub-layer's `m` output rows, into `cv`, from the coefficients
    /// [`ConvPass::input`] left.
    fn output(
        &mut self,
        gpu: &Gpu,
        base: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        m: usize,
    ) -> Result<(), GpuError> {
        self.mix(gpu, base, out, m, Side::Output)
    }

    fn mix(
        &mut self,
        gpu: &Gpu,
        base: &DeviceBuffer<f32>,
        h: &DeviceBuffer<f32>,
        m: usize,
        side: Side,
    ) -> Result<(), GpuError> {
        let y = match side {
            Side::Input => &mut self.xc,
            Side::Output => &mut self.cv,
        };
        self.k.enqueue_conv(
            gpu.stream(),
            ConvArgs {
                h,
                coeff: &self.coeff,
                base,
                conv: self.conv,
                n: self.n,
                m,
                side,
                y,
            },
        )
    }
}

/// The layer's convolution: the pass's with the layer's weights, both or neither (one load makes them
/// together).
fn conv_of<'a>(
    pass: &'a mut Option<ConvPass>,
    w: &'a Option<ConvWeights>,
) -> Result<Option<(&'a mut ConvPass, &'a ConvWeights)>, GpuError> {
    match (pass, w) {
        (Some(p), Some(w)) => Ok(Some((p, w))),
        (None, None) => Ok(None),
        _ => Err(GpuError::State {
            what: WHAT,
            missing: "a layer's convolution weights beside the pass's convolution",
        }),
    }
}

/// The target's embedding the block's rows come from ([`super::EmbedSource::Target`]).
struct TargetEmbed {
    table: EmbedTable,
    /// The load's block rows: the staged anchor's, then the mask's.
    rows: Inbox<f32>,
}

/// One layer on the card.
struct Layer {
    ln_in: DeviceBuffer<f32>,
    ln_post: DeviceBuffer<f32>,
    mats: Mats,
    q_norm: DeviceBuffer<f32>,
    k_norm: DeviceBuffer<f32>,
    /// The convolution's weights, when the layers carry it.
    conv: Option<ConvWeights>,
    /// `block + n_kv * planes` rows of `head_dim` f16 (the load's block rows of guard first).
    kc: DeviceTensor<u16>,
    vc: DeviceTensor<u16>,
}

/// A layer's projections. K and V hold every key head: `n_kv · head_dim` rows each, key head
/// `h`'s from row `h · head_dim`.
#[expect(
    clippy::large_enum_variant,
    reason = "one a layer, made once at load and never moved after"
)]
enum Mats {
    /// Q8_0 rows, each projection its own.
    Q8 {
        q: Q8Rows,
        k: Q8Rows,
        v: Q8Rows,
        o: Q8Rows,
        gate: Q8Rows,
        up: Q8Rows,
        down: Q8Rows,
    },
    /// NVFP4 rows ([`w4a16`]): K over V in one walk, gate and up paired.
    Nv4 {
        q: Nv4Rows,
        kv: Nv4Rows,
        o: Nv4Rows,
        gate_up: Nv4Rows,
        down: Nv4Rows,
    },
}

/// An NVFP4 layer's products ([`w4a16`]): the module and its spans' sums, and the columns each
/// product reads.
struct Nv4Pass {
    k: W4a16,
    /// The block's rows into q, K over V and gate with up (`hidden` values).
    x: Cols,
    /// The attention's rows into o.
    attn: Cols,
    /// The SwiGLU's rows into down, which the gate and up product writes.
    act: Cols,
    /// V's rows of the K over V product, token-major as [`Scratch::kv`].
    v: DeviceBuffer<f32>,
}

impl Nv4Pass {
    /// The partial sums the widest split product of `m` rows needs.
    fn part(m: usize, dims: DenseDims) -> usize {
        let DenseDims {
            hidden: h,
            n_q,
            n_kv,
            head_dim: hd,
            inter,
        } = dims;
        [(n_q * hd, h), (2 * n_kv * hd, h), (h, n_q * hd), (h, inter)]
            .into_iter()
            .map(|(rows, k)| w4a16::part_len(rows, k, m))
            .max()
            .unwrap_or(0)
    }

    fn new(gpu: &Gpu, m: usize, dims: DenseDims) -> Result<Self, GpuError> {
        let s = gpu.stream();
        Ok(Nv4Pass {
            k: W4a16::load(gpu.context(), s, Self::part(m, dims))?,
            x: Cols::new(s, dims.hidden)?,
            attn: Cols::new(s, dims.n_q * dims.head_dim)?,
            act: Cols::new(s, dims.inter)?,
            v: zeros_f32(gpu, m * dims.n_kv * dims.head_dim)?,
        })
    }

    fn bytes(&self) -> u64 {
        self.k.bytes()
            + buffer_bytes(&self.x.buf)
            + buffer_bytes(&self.attn.buf)
            + buffer_bytes(&self.act.buf)
            + buffer_bytes(&self.v)
    }

    /// The bytes [`Nv4Pass::new`] allocates, before it is made.
    fn bytes_at(m: usize, dims: DenseDims) -> u64 {
        W4a16::bytes_at(Self::part(m, dims))
            + Cols::bytes_at(dims.hidden)
            + Cols::bytes_at(dims.n_q * dims.head_dim)
            + Cols::bytes_at(dims.inter)
            + 4 * (m * dims.n_kv * dims.head_dim).max(1) as u64
    }
}

/// The pass's activations and the staged images.
struct Scratch {
    xn: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    qn: DeviceBuffer<f32>,
    qr: DeviceBuffer<f32>,
    attn: DeviceBuffer<f32>,
    o: DeviceBuffer<f32>,
    x1: DeviceBuffer<f32>,
    xn2: DeviceBuffer<f32>,
    g: DeviceBuffer<f32>,
    u: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    dn: DeviceBuffer<f32>,
    /// A projection's rows over every key head, token-major (`m` rows of `n_kv · head_dim`): K, then
    /// its rotated rows, the rows a store reads.
    kv: DeviceBuffer<f32>,
    /// K's rows after the per-head norm, token-major as `kv`; then a Q8_0 layer's V, the rows a store
    /// reads.
    kn: DeviceBuffer<f32>,
    part_v: DeviceBuffer<f32>,
    part_ms: DeviceBuffer<f32>,
    /// The block's image: `n_kv` words (the cache row each key head's block append starts at), then
    /// the block rows' key counts; under the per-row window then the append's second rows and the rows'
    /// first ring rows ([`per_row_image`]).
    blk_words: Inbox<u32>,
    /// The block rows' cos/sin, the load's block rows of `head_dim`.
    blk_cs: Inbox<f32>,
    /// The append's image: `n_kv` words (the cache row of the append's first launch for each key head),
    /// then `n_kv` (its second launch's).
    ctx_words: Inbox<u32>,
    /// The appended rows' cos/sin.
    ctx_cs: Inbox<f32>,
    /// The block's one-read products, on a Q8_0 load whose block is wider than [`NARROW`].
    gemm: Option<BlockGemm>,
    /// The products of an NVFP4 load, at every width.
    nv4: Option<Nv4Pass>,
}

/// A block pass's query, output and MLP projections over all its rows at once: the Q8_0-plane GEMM
/// (`gemm_q8_0p`) over the rows' q8 blocks of 32, each weight read once for the block where the row
/// kernel reads it once every [`NARROW`] rows. Past [`NARROW`] rows only: a narrower block keeps the
/// row kernel over its f32 rows. K and V keep the row kernel at every width: at the draft's 1,024
/// rows the GEMM's tiles leave the card idle and the row kernel is the faster.
struct BlockGemm {
    gemm: GemmKernels,
    g32: Gemm32Kernels,
    /// The one-expert table, filled for the block's rows each pass.
    route: GemmRoute,
    /// The q8 blocks of the query's and the MLP's input rows (`hidden` values).
    x: GemmAct32,
    /// Of the attention's rows (`n_q · head_dim`).
    attn: GemmAct32,
    /// Of the SwiGLU's rows (`inter`), which the up's epilogue writes.
    act: GemmAct32,
}

impl BlockGemm {
    fn new(gpu: &Gpu, rows: usize, (h, q, inter): (usize, usize, usize)) -> Result<Self, GpuError> {
        let stream = gpu.stream();
        Ok(BlockGemm {
            gemm: GemmKernels::load(gpu.context())?,
            g32: Gemm32Kernels::load(gpu.context())?,
            route: GemmRoute::new(stream, rows, 1)?,
            x: GemmAct32::new(stream, rows, h)?,
            attn: GemmAct32::new(stream, rows, q)?,
            act: GemmAct32::new(stream, rows, inter)?,
        })
    }

    fn bytes(&self) -> u64 {
        (self.route.bytes() + self.x.bytes() + self.attn.bytes() + self.act.bytes()) as u64
    }

    /// The bytes [`BlockGemm::new`] allocates, before it is made.
    fn bytes_at(rows: usize, (h, q, inter): (usize, usize, usize)) -> u64 {
        (GemmRoute::bytes_at(rows, 1)
            + GemmAct32::bytes_at(rows, h)
            + GemmAct32::bytes_at(rows, q)
            + GemmAct32::bytes_at(rows, inter)) as u64
    }

    /// `y = w · x` over the `m` rows `x` holds quantized.
    fn product(
        g32: &Gemm32Kernels,
        stream: &cuda_core::CudaStream,
        (w, route): (&Q8Rows, &GemmRoute),
        x: &GemmAct32,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        g32.enqueue_gemm32(stream, Self::args(w, route, x, y))
    }

    fn args<'a>(
        w: &'a Q8Rows,
        route: &'a GemmRoute,
        act: &'a GemmAct32,
        y: &'a mut DeviceBuffer<f32>,
    ) -> Gemm32Args<'a> {
        Gemm32Args {
            w: Gemm32Weight::Q8_0Plane { qs: &w.qs, d: &w.d },
            rows_per_expert: w.qs.rows(),
            act,
            route,
            input: GemmInput::PerSlot,
            y,
        }
    }
}

/// The dense draft layers on the card ([`DraftLayers`]).
pub struct DenseLayers {
    dims: DenseDims,
    spec: DenseSpec,
    layers: Vec<Layer>,
    flash: FlashGqaKernels,
    /// The K and V stores into the caches.
    stores: KvPlanes,
    rope: RopeTable,
    /// What the load set beyond the plain layer.
    features: Features,
    /// Whether the Q8_0 products of a block of any width and of an append read BF16 pairs
    /// ([`DenseLayers::reading_bf16`]).
    pairs: bool,
    /// The convolution's module and scratch, when the layers carry it.
    conv: Option<ConvPass>,
    /// The target's embedding, when the layers embed the block.
    embed: Option<TargetEmbed>,
    /// Context rows each plane holds.
    cap: usize,
    /// Rows of one key head's plane: `cap` and the block's scratch rows.
    planes: usize,
    /// Rows a wide append holds at most ([`wide_rows`]).
    wide: usize,
    s: Scratch,
    /// The position of the first context row since the last reset, and the rows appended since.
    base: Option<u32>,
    count: usize,
    /// The block rows' staged count, for the pass to check.
    staged_block: Option<usize>,
    staged_rows: Option<usize>,
    stats: DenseStats,
}

/// What the layers have staged since they were loaded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DenseStats {
    /// Appends staged ([`DraftLayers::stage_kv`]).
    pub appends: usize,
    /// Of them, the ones whose rows run past the ring's end and continue at its front.
    pub wrapped: usize,
    /// Block passes staged ([`DraftLayers::stage_block`]).
    pub blocks: usize,
}

fn up_f32(gpu: &Gpu, v: &[f32]) -> Result<DeviceBuffer<f32>, GpuError> {
    Ok(DeviceBuffer::from_host(gpu.stream(), v)?)
}

fn zeros_f32(gpu: &Gpu, n: usize) -> Result<DeviceBuffer<f32>, GpuError> {
    Ok(DeviceBuffer::zeroed(gpu.stream(), n.max(1))?)
}

impl DenseLayers {
    /// Every layer's K and V planes, what a mark holds.
    fn planes(&self) -> Vec<&DeviceBuffer<u16>> {
        let layers = self.layers.iter();
        layers.flat_map(|l| [l.kc.buf(), l.vc.buf()]).collect()
    }

    /// Load `spec.layers` layers from `src`: every matrix quantized to Q8_0 on the host (the bf16 is kept
    /// nowhere), the query and key rows permuted as the module doc says, the caches zeroed.
    pub fn load(
        gpu: &Gpu,
        spec: &DenseSpec,
        src: &dyn Bf16Source,
    ) -> Result<DenseLayers, GpuError> {
        let dims = DenseDims::read(src)?;
        Self::assemble(gpu, spec, dims, Features::NONE, &HfDraft(src), None)
    }

    /// Load `spec.layers` layers from `src` with the block embedded from the target's table `embed`:
    /// row 0 of a block is the anchor token's row and rows 1.. are `mask_id`'s
    /// ([`DenseLayers::load_dflash2`]'s embedding, without its convolution or per-row window). A mask
    /// id past `embed`'s vocabulary and every tensor of another type or shape are refused by name.
    pub fn load_target_embed(
        gpu: &Gpu,
        spec: &DenseSpec,
        src: &dyn Bf16Source,
        embed: EmbedTable,
        mask_id: u32,
    ) -> Result<DenseLayers, GpuError> {
        let dims = DenseDims::read(src)?;
        let features = Features {
            target_embed: true,
            ..Features::NONE
        };
        Self::assemble(
            gpu,
            spec,
            dims,
            features,
            &HfDraft(src),
            Some((embed, mask_id)),
        )
    }

    /// Load a DFlash2 draft's layers from its GGUF file `draft`, `hp` its header
    /// ([`dflash2::Hparams::read`]), for contexts of up to `ctx` positions, the block embedded from the
    /// target's table `embed`: the module doc's DFlash2 layer, the file's Q8_0 rows on the card as it
    /// stores them, the caches zeroed. A head, group, width, window or convolution the stack does not
    /// run, a mask id past `embed`'s vocabulary and every tensor of another type or shape are refused by
    /// name.
    pub fn load_dflash2(
        gpu: &Gpu,
        draft: &Split,
        hp: &Hparams,
        ctx: usize,
        embed: EmbedTable,
    ) -> Result<DenseLayers, GpuError> {
        let (dims, spec, features) = Self::dflash2_parts(hp, ctx, true, false)?;
        let embed = Some((embed, hp.mask_token));
        Self::assemble(gpu, &spec, dims, features, &GgufDraft(draft), embed)
    }

    /// [`DenseLayers::load_dflash2`] of an NVFP4 assistant folder `src`, `hp` its config's: the
    /// projections NVFP4 as stored, run as W4A16 products ([`w4a16`]), the convolutions'
    /// coefficient projections quantized to Q8_0 on the host. With `embed` the layers embed the
    /// block from the target's table; without, the owner embeds it from a host table
    /// (`EmbedSource::OwnHost`). Refused by name as [`DenseLayers::load_dflash2`] refuses.
    pub fn load_dflash2_nv4(
        gpu: &Gpu,
        src: &dyn Nv4Source,
        hp: &Hparams,
        ctx: usize,
        embed: Option<EmbedTable>,
    ) -> Result<DenseLayers, GpuError> {
        let (dims, spec, features) = Self::dflash2_parts(hp, ctx, embed.is_some(), true)?;
        let embed = embed.map(|e| (e, hp.mask_token));
        Self::assemble(gpu, &spec, dims, features, &FolderDraft(src), embed)
    }

    /// These layers with the Q8_0 products of a block of any width and of an append over BF16 pairs of
    /// their rows, on the tensor cores: each input is rounded to its nearest BF16 value, so the outputs
    /// differ from the f32 products'. Before the owner captures. Refused by name for an NVFP4 load, whose
    /// products read BF16 already, and for a width that is no multiple of 128.
    pub fn reading_bf16(mut self) -> Result<DenseLayers, GpuError> {
        let DenseDims { hidden, inter, .. } = self.dims;
        let q = self.dims.n_q * self.dims.head_dim;
        if self.features.nv4 {
            return Err(shape_err(
                "an NVFP4 load reads BF16 rows already".to_string(),
            ));
        }
        if [hidden, q, inter].iter().any(|v| !v.is_multiple_of(128)) {
            return Err(shape_err(format!(
                "BF16 rows of hidden {hidden}, q width {q}, inter {inter}: multiples of 128"
            )));
        }
        self.pairs = true;
        Ok(self)
    }

    /// Card bytes of [`DenseLayers::load_dflash2_nv4`]'s layers at `ctx` positions, with or
    /// without the target embedding's rows, refused as the load refuses `hp`.
    pub fn dflash2_nv4_card_bytes(
        hp: &Hparams,
        ctx: usize,
        target_embed: bool,
    ) -> Result<u64, GpuError> {
        let (dims, spec, features) = Self::dflash2_parts(hp, ctx, target_embed, true)?;
        Ok(dims.bytes(&spec, features))
    }

    /// [`DenseLayers::load_dflash2`] for a draft whose owner embeds the block from a host BF16 table
    /// (`EmbedSource::OwnHost`), e.g. when the target is a checkpoint folder rather than a GGUF file.
    pub fn load_dflash2_host_embed(
        gpu: &Gpu,
        draft: &Split,
        hp: &Hparams,
        ctx: usize,
    ) -> Result<DenseLayers, GpuError> {
        let (dims, spec, features) = Self::dflash2_parts(hp, ctx, false, false)?;
        Self::assemble(gpu, &spec, dims, features, &GgufDraft(draft), None)
    }

    /// Card bytes of a DFlash2 draft's layers ([`DenseLayers::load_dflash2`]) at `ctx` positions,
    /// refused as the load refuses `hp`.
    pub fn dflash2_card_bytes(hp: &Hparams, ctx: usize) -> Result<u64, GpuError> {
        Self::dflash2_card_bytes_for(hp, ctx, true)
    }

    /// [`DenseLayers::dflash2_card_bytes`] with `target_embed` selecting whether the layers hold the
    /// target embedding staging buffer (`true`) or the owner embeds on the host (`false`).
    pub fn dflash2_card_bytes_for(
        hp: &Hparams,
        ctx: usize,
        target_embed: bool,
    ) -> Result<u64, GpuError> {
        let (dims, spec, features) = Self::dflash2_parts(hp, ctx, target_embed, false)?;
        Ok(dims.bytes(&spec, features))
    }

    /// Rows a wide append of a DFlash2 GGUF draft's load at `ctx` positions holds at most, 0 for a load
    /// without one: what the owner's buffers are sized by ([`super::DsparkBody::working_bytes`]).
    pub fn dflash2_wide_rows(hp: &Hparams, ctx: usize) -> Result<usize, GpuError> {
        let (_, spec, features) = Self::dflash2_parts(hp, ctx, true, false)?;
        Ok(wide_rows(&spec, features))
    }

    /// A DFlash2 header's widths, spec and features, refused by name where the stack does not run it
    /// (and, for NVFP4 projections, where a width is off the W4A16 walk's multiples).
    fn dflash2_parts(
        hp: &Hparams,
        ctx: usize,
        target_embed: bool,
        nv4: bool,
    ) -> Result<(DenseDims, DenseSpec, Features), GpuError> {
        let dims = DenseDims {
            hidden: hp.n_embd,
            n_q: hp.n_head,
            n_kv: hp.n_head_kv,
            head_dim: hp.head_dim,
            inter: hp.n_ff,
        };
        let (n_q, n_kv) = (dims.n_q, dims.n_kv);
        if dims.head_dim != HEAD
            || n_kv == 0
            || n_q == 0
            || !n_q.is_multiple_of(n_kv)
            || !(n_q / n_kv).is_multiple_of(PACK_4)
        {
            return Err(shape_err(format!(
                "{n_q} query heads over {n_kv} key heads of {} values; the ring pass takes heads of \
                 {HEAD} in groups of a multiple of {PACK_4}",
                dims.head_dim
            )));
        }
        for (what, v) in [
            ("hidden", dims.hidden),
            ("inter", dims.inter),
            ("q width", n_q * HEAD),
        ] {
            if v == 0 || !v.is_multiple_of(32) {
                return Err(shape_err(format!(
                    "{what} {v}: the Q8_0 rows run in blocks of 32 values"
                )));
            }
        }
        let c = hp.conv;
        if c.kernel == 0 || c.group == 0 || !dims.hidden.is_multiple_of(c.group) {
            return Err(shape_err(format!(
                "a convolution of kernel {} in groups of {} over {} channels: both nonzero, the group \
                 dividing the channels",
                c.kernel, c.group, dims.hidden
            )));
        }
        let block = hp.block_size.max(NARROW);
        if hp.window < block || hp.block_size == 0 || hp.block_size > BLOCK_MAX {
            return Err(shape_err(format!(
                "a window of {} and blocks of {}: a block of 1..={BLOCK_MAX} rows inside the window",
                hp.window, hp.block_size
            )));
        }
        let spec = DenseSpec {
            layers: hp.n_layer,
            eps: hp.rms_eps,
            rope_theta: hp.rope_base,
            window: Some(hp.window),
            block_causal: hp.causal,
            ctx,
        };
        if nv4 {
            let (h, q) = (dims.hidden, n_q * HEAD);
            let walk = |rows: usize, k: usize| {
                rows.is_multiple_of(w4a16::TILE) && k.is_multiple_of(w4a16::CHUNK)
            };
            if !walk(q, h)
                || !walk(h, q)
                || !walk(dims.inter, h)
                || !walk(h, dims.inter)
                || !walk(n_kv * HEAD, h)
                || block > w4a16::COLS
            {
                return Err(shape_err(format!(
                    "NVFP4 projections of hidden {h}, q width {q}, inter {} and blocks of \
                     {block}: widths multiples of {}, blocks of at most {}",
                    dims.inter,
                    w4a16::CHUNK,
                    w4a16::COLS
                )));
            }
        }
        let features = Features {
            per_row: Some(hp.window),
            conv: Some(c),
            target_embed,
            block,
            nv4,
            // The GEMM's quantized rows hold no more values than this; the row kernel takes any.
            wide: !nv4 && hp.fc_in() <= Q8ACT_MAX_K,
        };
        Ok((dims, spec, features))
    }

    /// The layers of `src` at `dims` with `features` set: `spec.layers` of them, the query and key rows
    /// permuted as the module doc says, the caches zeroed, and with `embed` the target's table and the
    /// mask id the block's rows 1.. embed.
    fn assemble(
        gpu: &Gpu,
        spec: &DenseSpec,
        dims: DenseDims,
        features: Features,
        src: &dyn LayerSource,
        embed: Option<(EmbedTable, u32)>,
    ) -> Result<DenseLayers, GpuError> {
        let DenseDims {
            hidden: h,
            n_q,
            n_kv,
            head_dim: hd,
            inter,
        } = dims;
        if spec.layers == 0 || spec.ctx == 0 || spec.window == Some(0) {
            return Err(shape_err(format!(
                "{} layers, a context of {} and a window of {:?}",
                spec.layers, spec.ctx, spec.window
            )));
        }
        if features.target_embed != embed.is_some() {
            return Err(GpuError::State {
                what: WHAT,
                missing: "the target's table beside the features that embed from it",
            });
        }
        let cap = ring_cap(spec, features);
        let planes = ring_planes(cap, features.block);
        let rope = RopeTable::new(&RopeSpec::window(spec.rope_theta, hd))?;
        // The file rotates pair (i, i + hd/2); the card's kernel rotates adjacent pairs (2i, 2i + 1). Rows of
        // q and k are reordered inside each head the same way, so every q.k dot product sums the same
        // products in another order, and v, o_proj and the cache keep the file's order.
        let perm_head = move |r: usize| (r / hd) * hd + adjacent_pairs(hd, r % hd);
        let ident = |r: usize| r;
        let mut layers = Vec::with_capacity(spec.layers);
        for l in 0..spec.layers {
            let permuted_gain = |role: Role| -> Result<DeviceBuffer<f32>, GpuError> {
                let g = src.values(l, role, &[hd])?;
                let p: Vec<f32> = (0..hd).map(|j| g[adjacent_pairs(hd, j)]).collect();
                up_f32(gpu, &p)
            };
            let plain_gain = |role: Role, n: usize| -> Result<DeviceBuffer<f32>, GpuError> {
                up_f32(gpu, &src.values(l, role, &[n])?)
            };
            let all = |role: Role, rows: usize, k: usize| -> Result<Q8Rows, GpuError> {
                src.rows(gpu, l, role, &Take::all(rows, k, &ident))
            };
            let mats = if features.nv4 {
                let stream = gpu.stream();
                let one =
                    |role: Role, rows: usize, k: usize, pick: &(dyn Fn(usize) -> usize + Sync)| {
                        let packed = Nv4Rows::pack(&src.nv4(l, role, rows, k)?, pick)?;
                        Nv4Rows::upload(stream, &packed)
                    };
                let kv = Nv4Rows::pack_stack(
                    (&src.nv4(l, Role::K, n_kv * hd, h)?, &perm_head),
                    &src.nv4(l, Role::V, n_kv * hd, h)?,
                )?;
                let gate_up = Nv4Rows::pack_pair(
                    &src.nv4(l, Role::Gate, inter, h)?,
                    &src.nv4(l, Role::Up, inter, h)?,
                )?;
                Mats::Nv4 {
                    q: one(Role::Q, n_q * hd, h, &perm_head)?,
                    kv: Nv4Rows::upload(stream, &kv)?,
                    o: one(Role::O, h, n_q * hd, &ident)?,
                    gate_up: Nv4Rows::upload(stream, &gate_up)?,
                    down: one(Role::Down, h, inter, &ident)?,
                }
            } else {
                Mats::Q8 {
                    q: src.rows(gpu, l, Role::Q, &Take::all(n_q * hd, h, &perm_head))?,
                    k: src.rows(gpu, l, Role::K, &Take::all(n_kv * hd, h, &perm_head))?,
                    v: all(Role::V, n_kv * hd, h)?,
                    o: all(Role::O, h, n_q * hd)?,
                    gate: all(Role::Gate, inter, h)?,
                    up: all(Role::Up, inter, h)?,
                    down: all(Role::Down, h, inter)?,
                }
            };
            let ln_in = plain_gain(Role::InNorm, h)?;
            let ln_post = plain_gain(Role::PostNorm, h)?;
            let q_norm = permuted_gain(Role::QNorm)?;
            let k_norm = permuted_gain(Role::KNorm)?;
            let conv = match features.conv {
                None => None,
                Some(c) => {
                    let base = |role: Role| -> Result<DeviceBuffer<f32>, GpuError> {
                        up_f32(gpu, &src.values(l, role, &[h, c.kernel, 2])?)
                    };
                    Some(ConvWeights {
                        attn_proj: all(Role::AttnConvProj, c.coeffs(h), h)?,
                        attn_base: base(Role::AttnConvBase)?,
                        ffn_proj: all(Role::FfnConvProj, c.coeffs(h), h)?,
                        ffn_base: base(Role::FfnConvBase)?,
                    })
                }
            };
            layers.push(Layer {
                ln_in,
                ln_post,
                mats,
                q_norm,
                k_norm,
                conv,
                kc: DeviceTensor::zeroed(gpu.stream(), features.block + n_kv * planes, hd)?,
                vc: DeviceTensor::zeroed(gpu.stream(), features.block + n_kv * planes, hd)?,
            });
        }
        let m = features.block;
        let wide = wide_rows(spec, features);
        let kv_rows = m.max(wide);
        let s = Scratch {
            xn: zeros_f32(gpu, m * h)?,
            q: zeros_f32(gpu, m * n_q * hd)?,
            qn: zeros_f32(gpu, m * n_q * hd)?,
            qr: zeros_f32(gpu, m * n_q * hd)?,
            attn: zeros_f32(gpu, m * n_q * hd)?,
            o: zeros_f32(gpu, m * h)?,
            x1: zeros_f32(gpu, m * h)?,
            xn2: zeros_f32(gpu, m * h)?,
            g: zeros_f32(gpu, m * inter)?,
            u: zeros_f32(gpu, m * inter)?,
            act: zeros_f32(gpu, m * inter)?,
            dn: zeros_f32(gpu, m * h)?,
            kv: zeros_f32(gpu, kv_rows * n_kv * hd)?,
            kn: zeros_f32(gpu, kv_rows * n_kv * hd)?,
            part_v: zeros_f32(gpu, partials_v(m, n_q, hd))?,
            part_ms: zeros_f32(gpu, partials_ms_len(m, n_q))?,
            blk_words: Inbox::from_host(gpu, &vec![1u32; block_words(n_kv, features)])?,
            blk_cs: Inbox::new(gpu, m * hd)?,
            ctx_words: Inbox::new(gpu, 2 * n_kv)?,
            ctx_cs: Inbox::new(gpu, kv_rows * hd)?,
            gemm: if !features.nv4 && m > NARROW {
                Some(BlockGemm::new(gpu, m, (h, n_q * hd, inter))?)
            } else {
                None
            },
            nv4: if features.nv4 {
                Some(Nv4Pass::new(gpu, m, dims)?)
            } else {
                None
            },
        };
        let conv = match features.conv {
            None => None,
            Some(c) => Some(ConvPass {
                k: ConvKernels::load(gpu.context())?,
                conv: c,
                n: h,
                coeff: zeros_f32(gpu, m * c.coeffs(h))?,
                xc: zeros_f32(gpu, m * h)?,
                cv: zeros_f32(gpu, m * h)?,
            }),
        };
        let embed = match embed {
            None => None,
            Some((table, mask)) => {
                let mut mask_row = vec![0.0f32; h];
                table.row_into(mask, &mut mask_row)?;
                let mut rows = vec![0.0f32; h];
                for _ in 1..m {
                    rows.extend_from_slice(&mask_row);
                }
                Some(TargetEmbed {
                    table,
                    rows: Inbox::from_host(gpu, &rows)?,
                })
            }
        };
        Ok(DenseLayers {
            dims,
            spec: spec.clone(),
            layers,
            flash: FlashGqaKernels::load(gpu.context())?,
            stores: KvPlanes::load(gpu.context())?,
            rope,
            features,
            pairs: false,
            conv,
            embed,
            cap,
            planes,
            wide,
            s,
            base: None,
            count: 0,
            staged_block: None,
            staged_rows: None,
            stats: DenseStats::default(),
        })
    }

    /// The spec the layers were loaded with.
    #[must_use]
    pub fn spec(&self) -> &DenseSpec {
        &self.spec
    }

    /// What the layers have staged.
    #[must_use]
    pub fn stats(&self) -> DenseStats {
        self.stats
    }

    /// The widths the layers run at.
    #[must_use]
    pub fn dims(&self) -> DenseDims {
        self.dims
    }

    /// Rows a key head's ring holds before it wraps: context rows, and under the per-row window the
    /// block's own rows among them.
    #[must_use]
    pub fn ring_rows(&self) -> usize {
        self.cap
    }

    /// Context rows the next block pass sees: the ring's fill, and under the per-row window the
    /// window's (row `t` reads `min(visible, window − 1 − t)` of them, [`PerRow`]).
    #[must_use]
    pub fn visible(&self) -> usize {
        match self.features.per_row {
            None => self.count.min(self.cap),
            Some(w) => self.count.min(w),
        }
    }

    /// The most context rows the ring takes since the last reset, or `None` when a window bounds
    /// what a block reads: a draft with no window keeps every row, and the per-row window's ring holds
    /// a whole window unless the context is shorter.
    fn capacity(&self) -> Option<usize> {
        match self.features.per_row {
            None => self.spec.window.is_none().then_some(self.cap),
            Some(w) => {
                let holds = self.cap - self.features.block;
                (holds < w - 1).then_some(holds)
            }
        }
    }

    /// The buffers this load allocated, counted from the buffers themselves.
    /// Weights are these layers', in the order [`DenseLayers::load`] allocated
    /// them, then the owner's ([`OwnHeld::weights`]). One layer's weights are
    /// its query, its key and value (every key head's rows in one), the output
    /// and the three MLP matrices, then its four norm gains, then, when the layers
    /// carry the convolution, its attention projection and base and its MLP
    /// projection and base. The rings are each layer's K plane and then its V
    /// plane. Working bytes are this pass's scratch and images (the
    /// convolution's and the target embedding's rows among them) plus the
    /// owner's. Kernel modules and captured
    /// graphs are not buffers. A zero-length buffer allocates nothing and is
    /// not listed.
    #[must_use]
    pub fn held(&self, own: &OwnHeld) -> DraftHeld {
        let mut weights = self.weight_buffers();
        weights.extend(own.weights.iter().copied().filter(|&n| n > 0));
        DraftHeld {
            weights,
            rings: self.ring_bytes(),
            working: self.working_bytes() + own.working,
        }
    }

    /// Weight buffers in [`DenseLayers::load`]'s order. See [`DenseLayers::held`].
    fn weight_buffers(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for layer in &self.layers {
            match &layer.mats {
                Mats::Q8 {
                    q,
                    k,
                    v,
                    o,
                    gate,
                    up,
                    down,
                } => {
                    for m in [q, k, v, o, gate, up, down] {
                        push_q8(&mut out, m);
                    }
                }
                Mats::Nv4 {
                    q,
                    kv,
                    o,
                    gate_up,
                    down,
                } => {
                    for m in [q, kv, o, gate_up, down] {
                        for b in m.buffers() {
                            push_live(&mut out, b);
                        }
                    }
                }
            }
            push_live(&mut out, buffer_bytes(&layer.ln_in));
            push_live(&mut out, buffer_bytes(&layer.ln_post));
            push_live(&mut out, buffer_bytes(&layer.q_norm));
            push_live(&mut out, buffer_bytes(&layer.k_norm));
            if let Some(c) = &layer.conv {
                push_q8(&mut out, &c.attn_proj);
                push_live(&mut out, buffer_bytes(&c.attn_base));
                push_q8(&mut out, &c.ffn_proj);
                push_live(&mut out, buffer_bytes(&c.ffn_base));
            }
        }
        out
    }

    /// Each layer's K plane, then its V plane.
    fn ring_bytes(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for layer in &self.layers {
            push_live(&mut out, buffer_bytes(layer.kc.buf()));
            push_live(&mut out, buffer_bytes(layer.vc.buf()));
        }
        out
    }

    /// The pass's scratch and the staged images, in all.
    fn working_bytes(&self) -> u64 {
        let s = &self.s;
        let mut n = buffer_bytes(&s.xn)
            + buffer_bytes(&s.q)
            + buffer_bytes(&s.qn)
            + buffer_bytes(&s.qr)
            + buffer_bytes(&s.attn)
            + buffer_bytes(&s.o)
            + buffer_bytes(&s.x1)
            + buffer_bytes(&s.xn2)
            + buffer_bytes(&s.g)
            + buffer_bytes(&s.u)
            + buffer_bytes(&s.act)
            + buffer_bytes(&s.dn)
            + buffer_bytes(&s.part_v)
            + buffer_bytes(&s.part_ms)
            + s.blk_words.device_bytes() as u64
            + s.blk_cs.device_bytes() as u64
            + s.ctx_words.device_bytes() as u64
            + s.ctx_cs.device_bytes() as u64
            + buffer_bytes(&s.kv)
            + buffer_bytes(&s.kn);
        if let Some(g) = &s.gemm {
            n += g.bytes();
        }
        if let Some(p) = &s.nv4 {
            n += p.bytes();
        }
        if let Some(c) = &self.conv {
            n += buffer_bytes(&c.coeff) + buffer_bytes(&c.xc) + buffer_bytes(&c.cv);
        }
        if let Some(e) = &self.embed {
            n += e.rows.device_bytes() as u64;
        }
        n
    }
}

/// The cache row of key head `h`'s `slot` in a layer of `guard` rows before `planes` rows per head.
fn plane_row((guard, planes): (usize, usize), h: usize, slot: usize) -> u32 {
    u32::try_from(guard + h * planes + slot).expect("plane row fits u32")
}

/// Bytes of `buf`.
fn buffer_bytes<T>(buf: &DeviceBuffer<T>) -> u64 {
    buf.num_bytes() as u64
}

/// List `bytes` when the buffer allocated anything.
fn push_live(out: &mut Vec<u64>, bytes: u64) {
    if bytes > 0 {
        out.push(bytes);
    }
}

/// The two planes of a Q8_0 matrix, quants then scales.
fn push_q8(out: &mut Vec<u64>, rows: &Q8Rows) {
    push_live(out, buffer_bytes(rows.qs.buf()));
    push_live(out, buffer_bytes(rows.d.buf()));
}

impl DraftLayers for DenseLayers {
    const MAX_ROWS: usize = BLOCK_MAX;
    const APPEND_GROUP: usize = APPEND_MAX;

    fn block_rows(&self) -> usize {
        self.features.block
    }

    fn hidden(&self) -> usize {
        self.dims.hidden
    }

    fn replayable(&self) -> Result<(), GpuError> {
        // The owner stages, then asks, then launches. Both images empty means
        // this replay has no stage call behind it. An eager pass checks its
        // own count in the enqueue, including a count that does not match.
        if self.staged_rows.is_none() && self.staged_block.is_none() {
            return Err(GpuError::State {
                what: WHAT,
                missing: "a replay before stage_kv and stage_block",
            });
        }
        Ok(())
    }

    fn stage_kv(&mut self, gpu: &Gpu, first: u32, n: usize) -> Result<(), GpuError> {
        let room = APPEND_MAX.max(self.wide_room());
        if n == 0 || n > room {
            return Err(shape_err(format!(
                "an append of {n} rows; a stage holds 1..={room} here"
            )));
        }
        match self.base {
            None => self.base = Some(first),
            Some(base) => {
                let next = u64::from(base) + self.count as u64;
                if u64::from(first) != next {
                    return Err(GpuError::Shape {
                        what: WHAT,
                        detail: format!(
                            "context rows from position {first}; the ring holds {} rows from \
                             {base}, so the next row is {next}",
                            self.count
                        ),
                    });
                }
            }
        }
        let past = self.count;
        if let Some(cap) = self.capacity().filter(|&cap| past + n > cap) {
            return Err(shape_err(format!(
                "{} context rows past a capacity of {cap}",
                past + n
            )));
        }
        let slot0 = past % self.cap;
        // Rows that run past the ring's end continue at its front: the second launch starts that many
        // rows before slot 0, so its rows from `wrap` on land at slots 0.., and its first `wrap` rows
        // land in the cache's guard (head 0) or the previous head's block scratch, which no pass reads.
        let wrap = if slot0 + n > self.cap {
            self.cap - slot0
        } else {
            0
        };
        let n_kv = self.dims.n_kv;
        let planes = self.planes;
        let stream = gpu.stream();
        {
            let dst = self.s.ctx_words.host_mut()?;
            for h in 0..n_kv {
                let first_row = plane_row((self.features.block, planes), h, slot0);
                dst[h] = first_row;
                dst[n_kv + h] = if wrap == 0 {
                    first_row
                } else {
                    plane_row((self.features.block, planes), h, 0)
                        - u32::try_from(wrap).unwrap_or(0)
                };
            }
        }
        self.s.ctx_words.upload(stream, 2 * n_kv)?;
        let cs_len = self.features.block.max(n) * self.dims.head_dim;
        self.rope
            .write_rows(first, n, &mut self.s.ctx_cs.host_mut()?[..cs_len]);
        self.s.ctx_cs.upload(stream, cs_len)?;
        self.count += n;
        self.staged_rows = Some(n);
        self.stats.appends += 1;
        self.stats.wrapped += usize::from(wrap > 0);
        Ok(())
    }

    fn append_kv(&mut self, gpu: &Gpu, x: &DeviceBuffer<f32>, n: usize) -> Result<(), GpuError> {
        // The owner records its graphs at load, before any stage call: the launches read the staged
        // words from device addresses at replay. Only an eager launch needs its stage call first.
        if self.staged_rows != Some(n) && !capturing(gpu.stream())? {
            return Err(GpuError::State {
                what: WHAT,
                missing: "an append of the rows stage_kv staged",
            });
        }
        let DenseDims {
            hidden: h,
            n_kv,
            head_dim: hd,
            ..
        } = self.dims;
        if x.len() < n * h {
            return Err(shape_err(format!(
                "x holds {} values; {n} rows are {}",
                x.len(),
                n * h
            )));
        }
        let stream = gpu.stream();
        let fault = gpu.unlabelled_sink();
        let eps = self.spec.eps;
        let Self {
            layers,
            s,
            stores,
            pairs,
            ..
        } = self;
        // Every layer's K and V read the same columns of `x`: an NVFP4 load's own, or BF16 pairs in
        // `s.o`, which only a block's pass reads.
        let mut nv = s.nv4.as_mut();
        if let Some(p) = nv.as_deref_mut() {
            p.k.enqueue_cols(stream, x, n, &mut p.x)?;
        }
        if *pairs {
            gpu.elem()
                .enqueue_to_bf16_pairs(stream, x, n * h, fault, &mut s.o)?;
        }
        // Each row lands in both of its ring's planes: the words' first and second rows.
        let firsts = [0, n_kv];
        for layer in layers.iter_mut() {
            let rows = KvRows {
                kv: &mut s.kv,
                kn: &mut s.kn,
            };
            let store = KvStore {
                stores,
                at: PlaneRows {
                    words: s.ctx_words.dev(),
                    firsts: &firsts,
                    heads: n_kv,
                    head_dim: hd,
                    m: n,
                    fault,
                },
                kc: &mut layer.kc,
                vc: &mut layer.vc,
            };
            let input = if *pairs {
                KvInput::Bf16(&s.o)
            } else {
                KvInput::F32(x)
            };
            let src = (input, nv.as_deref_mut(), n, s.ctx_cs.dev());
            project_kv(
                gpu,
                (&layer.mats, &layer.k_norm),
                rows,
                src,
                (n_kv, hd, eps),
                store,
            )?;
        }
        Ok(())
    }

    fn wide_room(&self) -> usize {
        self.wide.min(self.cap - self.count % self.cap)
    }

    fn append_wide(&mut self, gpu: &Gpu, x: &WideAppend, n: usize) -> Result<(), GpuError> {
        if self.staged_rows != Some(n) || self.wide == 0 {
            return Err(GpuError::State {
                what: WHAT,
                missing: "a wide append of the rows stage_kv staged",
            });
        }
        let DenseDims {
            n_kv, head_dim: hd, ..
        } = self.dims;
        let (fault, eps) = (gpu.unlabelled_sink(), self.spec.eps);
        let Self {
            layers, s, stores, ..
        } = self;
        for layer in layers.iter_mut() {
            let rows = KvRows {
                kv: &mut s.kv,
                kn: &mut s.kn,
            };
            // The rows end inside the ring ([`DraftLayers::wide_room`]), so one plane's rows are all of them.
            let store = KvStore {
                stores,
                at: PlaneRows {
                    words: s.ctx_words.dev(),
                    firsts: &[0],
                    heads: n_kv,
                    head_dim: hd,
                    m: n,
                    fault,
                },
                kc: &mut layer.kc,
                vc: &mut layer.vc,
            };
            project_kv(
                gpu,
                (&layer.mats, &layer.k_norm),
                rows,
                (KvInput::Wide(x), None, n, s.ctx_cs.dev()),
                (n_kv, hd, eps),
                store,
            )?;
        }
        Ok(())
    }

    fn stage_block(
        &mut self,
        gpu: &Gpu,
        last: u32,
        pos: u32,
        m: usize,
        ctx: usize,
    ) -> Result<(), GpuError> {
        let block = self.features.block;
        if m == 0 || m > block {
            return Err(shape_err(format!(
                "a block of {m} rows; a pass of this load holds 1..={block}"
            )));
        }
        if let Some(base) = self.base {
            let next = u64::from(base) + self.count as u64;
            if u64::from(pos) != next {
                return Err(GpuError::Shape {
                    what: WHAT,
                    detail: format!(
                        "a block at position {pos}; the {} context rows from {base} end at {next}",
                        self.count
                    ),
                });
            }
        }
        let valid = self.visible();
        if ctx != valid {
            return Err(shape_err(format!(
                "a block over {ctx} visible context rows; the ring holds {valid}"
            )));
        }
        let n_kv = self.dims.n_kv;
        let planes = self.planes;
        let stream = gpu.stream();
        let words_len = match self.features.per_row {
            None => {
                let dst = self.s.blk_words.host_mut()?;
                for (h, slot) in dst.iter_mut().enumerate().take(n_kv) {
                    *slot = plane_row((block, planes), h, valid);
                }
                for t in 0..block {
                    let seen = if self.spec.block_causal { t + 1 } else { m };
                    dst[n_kv + t] = u32::try_from(valid + seen.min(block)).unwrap_or(u32::MAX);
                }
                n_kv + block
            }
            Some(window) => {
                let p = PerRow {
                    window,
                    cap: self.cap,
                    count: self.count,
                    m,
                    causal: self.spec.block_causal,
                };
                let words = per_row_image(p, (n_kv, block), |h, slot| {
                    plane_row((block, planes), h, slot)
                });
                let len = words.len();
                self.s.blk_words.host_mut()?[..len].copy_from_slice(&words);
                len
            }
        };
        self.s.blk_words.upload(stream, words_len)?;
        let cs_len = block * self.dims.head_dim;
        self.rope
            .write_rows(pos, m, &mut self.s.blk_cs.host_mut()?[..cs_len]);
        self.s.blk_cs.upload(stream, cs_len)?;
        if let Some(e) = self.embed.as_mut() {
            let h = self.dims.hidden;
            e.table.row_into(last, &mut e.rows.host_mut()?[..h])?;
            e.rows.upload(stream, h)?;
        }
        self.staged_block = Some(m);
        self.stats.blocks += 1;
        Ok(())
    }

    fn enqueue_block(
        &mut self,
        gpu: &Gpu,
        x: &mut DeviceBuffer<f32>,
        m: usize,
    ) -> Result<(), GpuError> {
        // As in `append_kv`: a capture runs before any stage call, an eager launch after its own.
        if self.staged_block != Some(m) && !capturing(gpu.stream())? {
            return Err(GpuError::State {
                what: WHAT,
                missing: "a block of the rows stage_block staged",
            });
        }
        let DenseDims {
            hidden: h,
            n_q,
            n_kv,
            head_dim: hd,
            inter,
        } = self.dims;
        if x.len() < m * h {
            return Err(shape_err(format!(
                "x holds {} values; {m} rows are {}",
                x.len(),
                m * h
            )));
        }
        let stream = gpu.stream();
        let elem = gpu.elem();
        let fault = gpu.unlabelled_sink();
        let eps = self.spec.eps;
        let (ring, planes) = (self.cap, self.planes);
        let per_row = self.features.per_row.is_some();
        let block = self.features.block;
        let group = n_q / n_kv;
        let scale = 1.0 / (hd as f32).sqrt();
        let Self {
            layers,
            s,
            flash: gqa,
            stores,
            conv,
            embed,
            pairs,
            ..
        } = self;
        if let Some(e) = embed.as_ref() {
            let rows = Window::<f32>::of(e.rows.dev(), 0, m * h)?;
            let mut input = WindowMut::<f32>::of_mut(&mut *x, 0, m * h)?;
            input.copy_from_device_raw(&rows, stream)?;
        }
        let n_keys = Window::<u32>::of(s.blk_words.dev(), 4 * n_kv, block)?;
        // The per-row window's block append is two launches, as a context append is (the image's
        // second rows from word `n_kv + block`), and each row's run starts at its own ring row.
        let first_words = [0, n_kv + block];
        let appends = if per_row {
            &first_words[..]
        } else {
            &first_words[..1]
        };
        let row0 = if per_row {
            Some(Window::<u32>::of(
                s.blk_words.dev(),
                4 * (2 * n_kv + block),
                block,
            )?)
        } else {
            None
        };
        let from = if *pairs { 2 } else { NARROW + 1 };
        let q8_w8 = (from..=16).contains(&m)
            && h.is_multiple_of(128)
            && (n_q * hd).is_multiple_of(128)
            && inter.is_multiple_of(128);
        let mut gemm = s.gemm.as_mut().filter(|_| m > NARROW && !q8_w8);
        if let Some(g) = gemm.as_deref_mut() {
            g.gemm.enqueue_route_dense(stream, m, &mut g.route, fault)?;
        }
        let mut nv = s.nv4.as_mut();
        let conv_mode = if nv.is_some() || q8_w8 {
            ConvMode::W8a16
        } else {
            ConvMode::Gemv
        };
        for layer in layers.iter_mut() {
            elem.enqueue_rms_norm(stream, x, &layer.ln_in, eps, h, m, &mut s.xn)?;
            let input = match conv_of(conv, &layer.conv)? {
                Some((c, w)) => {
                    c.input(gpu, &w.attn_proj, &w.attn_base, &s.xn, m, conv_mode)?;
                    &c.xc
                }
                None => &s.xn,
            };
            let kv_in = match (&layer.mats, gemm.as_deref_mut()) {
                (Mats::Nv4 { q, .. }, _) => {
                    let p = pass(&mut nv)?;
                    p.k.enqueue_cols(stream, input, m, &mut p.x)?;
                    p.k.enqueue_product(stream, q, &p.x, m, Out::One(&mut s.q))?;
                    KvInput::F32(input)
                }
                (Mats::Q8 { q, .. }, _) if q8_w8 => {
                    // Stage BF16 pairs once into `s.o` (free until O projection) for Q, K, and V.
                    elem.enqueue_to_bf16_pairs(stream, input, m * h, fault, &mut s.o)?;
                    gpu.q8f32()
                        .enqueue_q8_0_w8a16(stream, (&q.qs, &q.d), &s.o, m, &mut s.q)?;
                    KvInput::Bf16(&s.o)
                }
                (Mats::Q8 { q, .. }, Some(g)) => {
                    g.g32
                        .enqueue_quantize_gemm32(stream, input, m, &mut g.x, fault)?;
                    BlockGemm::product(&g.g32, stream, (q, &g.route), &g.x, &mut s.q)?;
                    KvInput::F32(input)
                }
                (Mats::Q8 { q, .. }, None) => {
                    gemv(gpu, q, input, m, &mut s.q)?;
                    KvInput::F32(input)
                }
            };
            elem.enqueue_rms_norm(stream, &s.q, &layer.q_norm, eps, hd, m * n_q, &mut s.qn)?;
            elem.enqueue_rope(
                stream,
                &s.qn,
                s.blk_cs.dev(),
                hd,
                u32::try_from(n_q).unwrap_or(0),
                m,
                &mut s.qr,
            )?;
            let rows = KvRows {
                kv: &mut s.kv,
                kn: &mut s.kn,
            };
            let store = KvStore {
                stores,
                at: PlaneRows {
                    words: s.blk_words.dev(),
                    firsts: appends,
                    heads: n_kv,
                    head_dim: hd,
                    m,
                    fault,
                },
                kc: &mut layer.kc,
                vc: &mut layer.vc,
            };
            // An NVFP4 layer's K and V read the columns the query's product read.
            project_kv(
                gpu,
                (&layer.mats, &layer.k_norm),
                rows,
                (kv_in, nv.as_deref_mut(), m, s.blk_cs.dev()),
                (n_kv, hd, eps),
                store,
            )?;
            let plane_bytes = 2 * block * hd;
            let plane_len = n_kv * planes * hd;
            let kc = Window::<u16>::of(layer.kc.buf(), plane_bytes, plane_len)?;
            let vc = Window::<u16>::of(layer.vc.buf(), plane_bytes, plane_len)?;
            match &row0 {
                None => {
                    let args = GqaArgs {
                        q: &s.qr,
                        kc: &kc,
                        vc: &vc,
                        n_keys: &n_keys,
                        scale,
                        n_kv,
                        ctx: planes,
                        m,
                        part_v: &mut s.part_v,
                        part_ms: &mut s.part_ms,
                        fault,
                        y: &mut s.attn,
                    };
                    if group == GROUP {
                        gqa.enqueue_pass_256(stream, args, MMA)?;
                    } else {
                        gqa.enqueue_pass_256_p4(stream, args, n_q, MMA)?;
                    }
                }
                Some(row0) => {
                    let args = GqaRingArgs {
                        q: &s.qr,
                        kc: &kc,
                        vc: &vc,
                        n_keys: &n_keys,
                        row0,
                        scale,
                        n_kv,
                        ring,
                        stride: planes,
                        m,
                        part_v: &mut s.part_v,
                        part_ms: &mut s.part_ms,
                        fault,
                        y: &mut s.attn,
                    };
                    gqa.enqueue_pass_p4_ring(stream, args, n_q)?;
                }
            }
            match (&layer.mats, gemm.as_deref_mut()) {
                (Mats::Nv4 { o, .. }, _) => {
                    let p = pass(&mut nv)?;
                    p.k.enqueue_cols(stream, &s.attn, m, &mut p.attn)?;
                    p.k.enqueue_product(stream, o, &p.attn, m, Out::One(&mut s.o))?;
                }
                (Mats::Q8 { o, .. }, _) if q8_w8 => {
                    // Reuse `s.q` (consumed by q_norm -> s.qn -> s.qr -> gqa) for O's BF16 pairs.
                    elem.enqueue_to_bf16_pairs(stream, &s.attn, m * n_q * hd, fault, &mut s.q)?;
                    gpu.q8f32()
                        .enqueue_q8_0_w8a16(stream, (&o.qs, &o.d), &s.q, m, &mut s.o)?;
                }
                (Mats::Q8 { o, .. }, Some(g)) => {
                    g.g32
                        .enqueue_quantize_gemm32(stream, &s.attn, m, &mut g.attn, fault)?;
                    BlockGemm::product(&g.g32, stream, (o, &g.route), &g.attn, &mut s.o)?;
                }
                (Mats::Q8 { o, .. }, None) => gemv(gpu, o, &s.attn, m, &mut s.o)?,
            }
            let attn_out = match conv_of(conv, &layer.conv)? {
                Some((c, w)) => {
                    c.output(gpu, &w.attn_base, &s.o, m)?;
                    &c.cv
                }
                None => &s.o,
            };
            elem.enqueue_add(stream, x, attn_out, m * h, &mut s.x1)?;
            elem.enqueue_rms_norm(stream, &s.x1, &layer.ln_post, eps, h, m, &mut s.xn2)?;
            let input = match conv_of(conv, &layer.conv)? {
                Some((c, w)) => {
                    c.input(gpu, &w.ffn_proj, &w.ffn_base, &s.xn2, m, conv_mode)?;
                    &c.xc
                }
                None => &s.xn2,
            };
            match (&layer.mats, gemm.as_deref_mut()) {
                (Mats::Nv4 { gate_up, down, .. }, _) => {
                    let p = pass(&mut nv)?;
                    p.k.enqueue_cols(stream, input, m, &mut p.x)?;
                    p.k.enqueue_gate_up(stream, gate_up, &p.x, m, &mut p.act)?;
                    p.k.enqueue_product(stream, down, &p.act, m, Out::One(&mut s.dn))?;
                }
                (Mats::Q8 { gate, up, down, .. }, _) if q8_w8 => {
                    // Stage BF16 pairs once into `s.o` (free after attn residual add) for gate & up,
                    // then fused swiglu+bf16 directly into `s.act` for down.
                    elem.enqueue_to_bf16_pairs(stream, input, m * h, fault, &mut s.o)?;
                    gpu.q8f32().enqueue_q8_0_w8a16(
                        stream,
                        (&gate.qs, &gate.d),
                        &s.o,
                        m,
                        &mut s.g,
                    )?;
                    gpu.q8f32()
                        .enqueue_q8_0_w8a16(stream, (&up.qs, &up.d), &s.o, m, &mut s.u)?;
                    elem.enqueue_swiglu_bf16_pairs(
                        stream,
                        (&s.g, &s.u),
                        m * inter,
                        fault,
                        &mut s.act,
                    )?;
                    gpu.q8f32().enqueue_q8_0_w8a16(
                        stream,
                        (&down.qs, &down.d),
                        &s.act,
                        m,
                        &mut s.dn,
                    )?;
                }
                (Mats::Q8 { gate, up, down, .. }, Some(g)) => {
                    g.g32
                        .enqueue_quantize_gemm32(stream, input, m, &mut g.x, fault)?;
                    BlockGemm::product(&g.g32, stream, (gate, &g.route), &g.x, &mut s.g)?;
                    let up = BlockGemm::args(up, &g.route, &g.x, &mut s.u);
                    g.g32.enqueue_up_swiglu32(
                        stream,
                        up,
                        &s.g,
                        SwigluSlots::All,
                        &mut g.act,
                        fault,
                    )?;
                    BlockGemm::product(&g.g32, stream, (down, &g.route), &g.act, &mut s.dn)?;
                }
                (Mats::Q8 { gate, up, down, .. }, None) => {
                    gemv(gpu, gate, input, m, &mut s.g)?;
                    gemv(gpu, up, input, m, &mut s.u)?;
                    elem.enqueue_swiglu(stream, &s.g, &s.u, m * inter, &mut s.act)?;
                    gemv(gpu, down, &s.act, m, &mut s.dn)?;
                }
            }
            let mlp_out = match conv_of(conv, &layer.conv)? {
                Some((c, w)) => {
                    c.output(gpu, &w.ffn_base, &s.dn, m)?;
                    &c.cv
                }
                None => &s.dn,
            };
            elem.enqueue_add(stream, &s.x1, mlp_out, m * h, x)?;
        }
        Ok(())
    }

    fn cuts(&self) -> bool {
        true
    }

    /// A ring of the whole context has room for every row until its end. Under the per-row window the ring holds a block's rows
    /// past the window, so up to that many leave the window of the first of them whole; a ring of the window alone has none to
    /// spare once it is full.
    fn takes_ahead(&self, rows: usize) -> bool {
        match self.features.per_row {
            None => self.count + rows <= self.cap,
            Some(_) => rows <= self.features.block,
        }
    }

    fn mark(&self, gpu: &Gpu, last: Option<LayersMark>) -> Result<Option<LayersMark>, GpuError> {
        Ok(Some(LayersMark {
            planes: planes_to_host(gpu, &self.planes(), last)?,
            base: self.base,
            count: self.count,
        }))
    }

    fn put(&mut self, gpu: &Gpu, mark: &LayersMark) -> Result<(), GpuError> {
        planes_to_card(gpu, &self.planes(), &mark.planes)?;
        (self.base, self.count) = (mark.base, mark.count);
        (self.staged_block, self.staged_rows) = (None, None);
        Ok(())
    }

    fn cut(&mut self, n: usize) -> Result<(), GpuError> {
        self.count = self
            .count
            .checked_sub(n)
            .ok_or_else(|| shape_err(format!("a cut of {n} of {} context rows", self.count)))?;
        (self.staged_block, self.staged_rows) = (None, None);
        Ok(())
    }

    fn reset(&mut self, _gpu: &Gpu) -> Result<(), GpuError> {
        self.base = None;
        self.count = 0;
        self.staged_block = None;
        self.staged_rows = None;
        Ok(())
    }

    fn reads_bf16(&self) -> bool {
        self.pairs
    }

    fn card_bytes(&self, ctx: usize) -> u64 {
        let spec = DenseSpec {
            ctx,
            ..self.spec.clone()
        };
        self.dims.bytes(&spec, self.features)
    }
}

/// The buffers K and V of every key head pass through on their way to the caches.
struct KvRows<'a> {
    kv: &'a mut DeviceBuffer<f32>,
    kn: &'a mut DeviceBuffer<f32>,
}

/// Where a layer's K and V rows go: the store module, the planes' rows, the layer's caches.
struct KvStore<'a> {
    stores: &'a KvPlanes,
    at: PlaneRows<'a>,
    kc: &'a mut DeviceTensor<u16>,
    vc: &'a mut DeviceTensor<u16>,
}

/// Input activation for [`project_kv`]: either raw f32 rows (exact `gemv` / NVFP4)
/// or pre-packed BF16 pairs (`q8_0_w8a16`, shared with the Q projection), or a wide append's q8 blocks
/// (the GEMM of [`WideAppend`]).
enum KvInput<'a> {
    F32(&'a DeviceBuffer<f32>),
    Bf16(&'a DeviceBuffer<f32>),
    Wide(&'a WideAppend),
}

/// A layer's (`mats`, `k_norm`) K and V of the `m` rows of `x` into its caches: each projection one
/// [`gemv`], `q8_0_w8a16` or wide GEMM over every head's rows (an NVFP4 layer's one W4A16 product of K over V
/// from `nv`'s columns, which hold `x`'s rows), K's per-head norm and its rotation by the rows'
/// cos/sin `cs` over every head at once, then one store of both into every plane `store` names
/// ([`KvPlanes`]).
fn project_kv(
    gpu: &Gpu,
    (mats, k_norm): (&Mats, &DeviceBuffer<f32>),
    rows: KvRows<'_>,
    (x, nv, m, cs): (KvInput<'_>, Option<&mut Nv4Pass>, usize, &DeviceBuffer<f32>),
    (n_kv, hd, eps): (usize, usize, f32),
    store: KvStore<'_>,
) -> Result<(), GpuError> {
    let KvRows { kv, kn } = rows;
    let (stream, elem) = (gpu.stream(), gpu.elem());
    let heads = u32::try_from(n_kv).map_err(|_| shape_err(format!("{n_kv} key heads")))?;
    let rotate = |kv: &mut DeviceBuffer<f32>, kn: &mut DeviceBuffer<f32>| -> Result<(), GpuError> {
        elem.enqueue_rms_norm(stream, kv, k_norm, eps, hd, m * n_kv, kn)?;
        elem.enqueue_rope(stream, kn, cs, hd, heads, m, kv)
    };
    let KvStore { stores, at, kc, vc } = store;
    match (mats, x) {
        (Mats::Q8 { k, v, .. }, KvInput::Bf16(xb)) => {
            gpu.q8f32()
                .enqueue_q8_0_w8a16(stream, (&k.qs, &k.d), xb, m, kv)?;
            rotate(kv, kn)?;
            gpu.q8f32()
                .enqueue_q8_0_w8a16(stream, (&v.qs, &v.d), xb, m, kn)?;
            stores.enqueue(stream, &at, (kv, kn), (kc, vc))
        }
        (Mats::Q8 { k, v, .. }, KvInput::Wide(xq)) => {
            xq.product(stream, k, kv)?;
            rotate(kv, kn)?;
            xq.product(stream, v, kn)?;
            stores.enqueue(stream, &at, (kv, kn), (kc, vc))
        }
        (Mats::Q8 { k, v, .. }, KvInput::F32(xf)) => {
            gemv(gpu, k, xf, m, kv)?;
            rotate(kv, kn)?;
            gemv(gpu, v, xf, m, kn)?;
            stores.enqueue(stream, &at, (kv, kn), (kc, vc))
        }
        (Mats::Nv4 { kv: w, .. }, _) => {
            let mut nv = nv;
            let p = pass(&mut nv)?;
            p.k.enqueue_product(
                stream,
                w,
                &p.x,
                m,
                Out::Two {
                    y0: kv,
                    y1: &mut p.v,
                },
            )?;
            rotate(kv, kn)?;
            stores.enqueue(stream, &at, (kv, &p.v), (kc, vc))
        }
    }
}

/// The NVFP4 products' scratch, refused by name on a load that holds none.
fn pass<'a>(nv: &'a mut Option<&mut Nv4Pass>) -> Result<&'a mut Nv4Pass, GpuError> {
    nv.as_deref_mut().ok_or(GpuError::State {
        what: WHAT,
        missing: "the NVFP4 products' scratch",
    })
}

/// `y = w · x` over `m` columns, token-major: a block wider than eight rows as launches of eight.
fn gemv(
    gpu: &Gpu,
    w: &Q8Rows,
    x: &DeviceBuffer<f32>,
    m: usize,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    gpu.q8f32().enqueue_q8_0_gemv_wide(
        gpu.stream(),
        Q8_0GemvMcolArgs {
            qs: &w.qs,
            d: &w.d,
            x,
            m,
            out: GemvOut::TokenMajor,
            y,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::super::head::{HeadTail, HeadWeights};
    use super::super::selector::{self, SelectorTail};
    use super::super::{DsparkBody, EmbedSource, FcWeights, HeadSource, wide};
    use super::*;
    use crate::rope_table::Direction;
    use runtime::dspark::append_cut;

    #[test]
    fn the_permutation_makes_neox_pair_i_adjacent_pair_i() {
        let hd = 8;
        let src: Vec<usize> = (0..hd).map(|j| adjacent_pairs(hd, j)).collect();
        // New rows (0, 1) are the file's (0, 4): NEOX pair 0; (2, 3) the file's (1, 5); and so on.
        assert_eq!(src, [0, 4, 1, 5, 2, 6, 3, 7]);
        // It is a permutation: every file row once.
        let mut seen = src;
        seen.sort_unstable();
        assert_eq!(seen, (0..hd).collect::<Vec<_>>());
        // At 256 as well.
        let mut all: Vec<usize> = (0..256).map(|j| adjacent_pairs(256, j)).collect();
        all.sort_unstable();
        assert_eq!(all, (0..256).collect::<Vec<_>>());
        assert_eq!(adjacent_pairs(256, 255), 255);
        assert_eq!(adjacent_pairs(256, 254), 127);
    }

    #[test]
    fn a_ring_is_the_window_or_the_context() {
        let spec = |window: Option<usize>, ctx: usize| DenseSpec {
            layers: 5,
            eps: 1e-6,
            rope_theta: 1e7,
            window,
            block_causal: true,
            ctx,
        };
        assert_eq!(DenseDims::ring(&spec(Some(2048), 8192)), 2048);
        assert_eq!(DenseDims::ring(&spec(Some(2048), 1024)), 1024);
        assert_eq!(DenseDims::ring(&spec(None, 4096)), 4096);
    }

    /// The per-row window's image against llama.cpp's standard mask itself (a query at `q` reads a key
    /// at `p` when `q − p < window`): for every context count up to five rings, every block width and
    /// both masks, each row's run of the ring is its visible context rows' slots in position order, then
    /// the block's; no run is longer than the ring; no slot a row reads is one the block writes; and the
    /// block append's two launches write every block slot and, inside a ring, only block slots of
    /// their own key head.
    #[test]
    fn per_row_image_is_the_reference_mask() {
        for blk in [NARROW, BLOCK_MAX] {
            per_row_image_holds(blk);
        }
    }

    /// [`per_row_image_is_the_reference_mask`] for a load of `blk` block rows, its window four
    /// positions past the block.
    fn per_row_image_holds(blk: usize) {
        let window = blk + 4;
        let spec = DenseSpec {
            layers: 1,
            eps: 1e-6,
            rope_theta: 1e4,
            window: Some(window),
            block_causal: false,
            ctx: 4096,
        };
        let f = Features {
            per_row: Some(window),
            conv: None,
            target_embed: false,
            block: blk,
            nv4: false,
            wide: false,
        };
        let cap = ring_cap(&spec, f);
        assert_eq!(cap, window - 1 + blk);
        let (n_kv, planes) = (2usize, ring_planes(cap, blk));
        let row = |h: usize, slot: usize| u32::try_from(blk + h * planes + slot).expect("a row");
        for causal in [false, true] {
            for count in 0..5 * cap {
                for m in 1..=blk {
                    let p = PerRow {
                        window,
                        cap,
                        count,
                        m,
                        causal,
                    };
                    let img = per_row_image(p, (n_kv, blk), row);
                    assert_eq!(img.len(), block_words(n_kv, f));
                    let at = |w: usize| img[w] as usize;
                    let what = format!("causal {causal}, count {count}, m {m}");
                    let mut read = Vec::new();
                    for t in 0..m {
                        let seen: Vec<usize> =
                            (0..count).filter(|&p| count + t - p < window).collect();
                        let own = if causal { t + 1 } else { m };
                        let (keys, first) = (at(n_kv + t), at(2 * n_kv + blk + t));
                        let run: Vec<usize> = (0..keys).map(|j| (first + j) % cap).collect();
                        let want: Vec<usize> = seen
                            .iter()
                            .copied()
                            .chain(count..count + own)
                            .map(|p| p % cap)
                            .collect();
                        assert_eq!(run, want, "{what}, row {t}");
                        assert!(keys <= cap, "{what}, row {t}: {keys} keys");
                        read.extend(seen.iter().map(|p| p % cap));
                    }
                    let block: Vec<usize> = (count..count + m).map(|p| p % cap).collect();
                    assert!(
                        block.iter().all(|s| !read.contains(s)),
                        "{what}: the block writes a slot a row reads"
                    );
                    for h in 0..n_kv {
                        let mut written = Vec::new();
                        for r in [at(h), at(n_kv + blk + h)]
                            .into_iter()
                            .flat_map(|r0| r0..r0 + m)
                        {
                            assert!(r < blk + n_kv * planes, "{what}: row {r} past the cache");
                            if r < blk {
                                continue;
                            }
                            let (owner, slot) = ((r - blk) / planes, (r - blk) % planes);
                            if slot < cap {
                                assert!(
                                    owner == h && block.contains(&slot),
                                    "{what}: key head {h} writes head {owner}'s slot {slot}"
                                );
                                written.push(slot);
                            }
                        }
                        assert!(
                            block.iter().all(|s| written.contains(s)),
                            "{what}: key head {h} leaves a block slot unwritten"
                        );
                    }
                }
            }
        }
    }

    // ------------------------------------------------- a DFlash2 draft at test size, on the card

    const H: usize = 256;
    const N_Q: usize = 4;
    const N_KV: usize = 1;
    const INTER: usize = 512;
    const LAYERS: usize = 2;
    const WINDOW: usize = 24;
    const VOCAB: usize = 16;
    const MASK: u32 = 15;
    const CONV: Conv = Conv {
        kernel: 2,
        group: 16,
    };

    /// The test draft's header at blocks of `block` rows.
    fn hparams(block: usize) -> Hparams {
        Hparams {
            n_layer: LAYERS,
            n_embd: H,
            n_ff: INTER,
            n_head: N_Q,
            n_head_kv: N_KV,
            head_dim: HEAD,
            rope_base: 1e4,
            rms_eps: 1e-6,
            causal: false,
            window: WINDOW,
            n_ctx_train: 4096,
            block_size: block,
            conv: CONV,
            selector: dflash2::Selector { rank: 32, top_k: 4 },
            target_layers: vec![1],
            target_hidden: H,
            feature_tap: None,
            mask_token: MASK,
            n_vocab: VOCAB,
        }
    }

    /// Seeded values in [−1, 1).
    fn seeded(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / 8_388_608.0 - 1.0
            })
            .collect()
    }

    /// One layer's values as the file holds them, in f64; matrices row-major `[rows][k]`.
    struct HostLayer {
        attn_norm: Vec<f64>,
        q: Vec<f64>,
        k: Vec<f64>,
        v: Vec<f64>,
        q_norm: Vec<f64>,
        k_norm: Vec<f64>,
        o: Vec<f64>,
        ffn_norm: Vec<f64>,
        gate: Vec<f64>,
        up: Vec<f64>,
        down: Vec<f64>,
        attn_proj: Vec<f64>,
        attn_base: Vec<f64>,
        ffn_proj: Vec<f64>,
        ffn_base: Vec<f64>,
    }

    /// The test file's tensors as they are declared and written.
    struct Draft {
        tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
        seed: u32,
    }

    impl Draft {
        /// A Q8_0 matrix of `rows` rows of `k` seeded values in `[−a, a)`, and its values.
        fn matrix(&mut self, name: String, rows: usize, k: usize, a: f32) -> Vec<f64> {
            self.seed += 1;
            let vals: Vec<f32> = seeded(rows * k, self.seed).iter().map(|v| v * a).collect();
            let (mut bytes, mut host) = (Vec::new(), Vec::new());
            for blk in vals.as_chunks::<32>().0 {
                let b = quantize_q8_0(blk);
                bytes.extend_from_slice(&b.to_bytes());
                let d = f64::from(gguf::quant::half_to_f32(b.d));
                host.extend(b.q.iter().map(|&q| d * f64::from(q)));
            }
            self.tensors
                .push((name, vec![k as u64, rows as u64], 8, bytes));
            host
        }

        /// An f32 tensor of shape `dims` of seeded values in `center ± a`, and its values.
        fn values(&mut self, name: String, dims: &[usize], center: f32, a: f32) -> Vec<f64> {
            self.seed += 1;
            let n = dims.iter().product();
            let vals: Vec<f32> = seeded(n, self.seed)
                .iter()
                .map(|v| center + v * a)
                .collect();
            let bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let dims = dims.iter().map(|&d| d as u64).collect();
            self.tensors.push((name, dims, 0, bytes));
            vals.iter().map(|&v| f64::from(v)).collect()
        }
    }

    /// The test draft at `path`, the target's token table in the same file: every matrix Q8_0, every
    /// gain and base f32. Returns the layers' values and the table's rows as the file holds them.
    fn write_draft(path: &std::path::Path) -> (Vec<HostLayer>, Vec<f64>) {
        use gguf::write::{Layout, TensorDecl, Writer};
        let mut d = Draft {
            tensors: Vec::new(),
            seed: 1,
        };
        let coeffs = CONV.coeffs(H);
        let unit = |k: usize| 1.0 / (k as f32).sqrt();
        let mut layers = Vec::new();
        for l in 0..LAYERS {
            let b = |what: &str| dflash2::names::blk(l, what);
            let base_dims = [H, CONV.kernel, 2];
            layers.push(HostLayer {
                attn_norm: d.values(b("attn_norm.weight"), &[H], 1.0, 0.2),
                attn_proj: d.matrix(b("attn_conv_proj.weight"), coeffs, H, 0.35 * unit(H)),
                attn_base: d.values(b("attn_conv_base"), &base_dims, 0.5, 0.3),
                q: d.matrix(b("attn_q.weight"), N_Q * HEAD, H, unit(H)),
                k: d.matrix(b("attn_k.weight"), N_KV * HEAD, H, unit(H)),
                v: d.matrix(b("attn_v.weight"), N_KV * HEAD, H, unit(H)),
                q_norm: d.values(b("attn_q_norm.weight"), &[HEAD], 1.0, 0.2),
                k_norm: d.values(b("attn_k_norm.weight"), &[HEAD], 1.0, 0.2),
                o: d.matrix(b("attn_output.weight"), H, N_Q * HEAD, unit(N_Q * HEAD)),
                ffn_norm: d.values(b("ffn_norm.weight"), &[H], 1.0, 0.2),
                ffn_proj: d.matrix(b("ffn_conv_proj.weight"), coeffs, H, 0.35 * unit(H)),
                ffn_base: d.values(b("ffn_conv_base"), &base_dims, 0.5, 0.3),
                gate: d.matrix(b("ffn_gate.weight"), INTER, H, unit(H)),
                up: d.matrix(b("ffn_up.weight"), INTER, H, unit(H)),
                down: d.matrix(b("ffn_down.weight"), H, INTER, unit(INTER)),
            });
        }
        let table = d.matrix("token_embd.weight".to_string(), VOCAB, H, 1.0);
        let decls = d
            .tensors
            .iter()
            .map(|(name, dims, type_id, bytes)| TensorDecl {
                name: name.clone(),
                dims: dims.clone(),
                type_id: *type_id,
                nbytes: bytes.len() as u64,
            })
            .collect();
        let layout = Layout::new(&[], decls).unwrap_or_else(|e| panic!("{e}"));
        let file =
            std::io::BufWriter::new(std::fs::File::create(path).unwrap_or_else(|e| panic!("{e}")));
        let mut w = Writer::new(file, layout).unwrap_or_else(|e| panic!("{e}"));
        for (name, _, _, bytes) in &d.tensors {
            w.tensor(name, bytes).unwrap_or_else(|e| panic!("{e}"));
        }
        w.finish().unwrap_or_else(|e| panic!("{e}"));
        (layers, table)
    }

    /// The test draft as an NVFP4 assistant folder holds it ([`Nv4Source`]): bf16 tensors and
    /// NVFP4 matrices by name.
    struct Nv4Mem {
        bf16: std::collections::HashMap<String, (Vec<u16>, Vec<usize>)>,
        nv4: std::collections::HashMap<String, (Vec<u8>, Vec<u8>, f32)>,
    }

    impl Bf16Source for Nv4Mem {
        fn bf16(&self, name: &str) -> Result<(&[u16], &[usize]), GpuError> {
            let (bits, shape) = self
                .bf16
                .get(name)
                .ok_or_else(|| shape_err(format!("no bf16 tensor {name}")))?;
            Ok((bits, shape))
        }
    }

    impl Nv4Source for Nv4Mem {
        fn nv4(&self, stem: &str, rows: usize, k: usize) -> Result<Nv4Matrix<'_>, GpuError> {
            let (codes, scales, scale) = self
                .nv4
                .get(stem)
                .ok_or_else(|| shape_err(format!("no NVFP4 matrix {stem}")))?;
            Nv4Matrix::new((codes, scales, *scale), rows, k)
        }
    }

    impl Nv4Mem {
        /// `vals` as bf16 of HF shape `shape`, returning the values the bits stand for.
        fn bf16_of(&mut self, name: String, vals: &[f64], shape: &[usize]) -> Vec<f64> {
            let rounded: Vec<f32> = vals.iter().map(|&v| w4a16::bf16_round(v as f32)).collect();
            let bits = rounded.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
            self.bf16.insert(name, (bits, shape.to_vec()));
            rounded.iter().map(|&v| f64::from(v)).collect()
        }

        /// `vals` (`rows` rows of `k`) times `mult` as ModelOpt's NVFP4: the tensor scale
        /// `amax / (6 · 448)`, each block's scale the UE4M3 nearest its max over six tensor scales,
        /// each value the E2M1 nearest; returns the values the codes stand for.
        fn nvfp4(&mut self, stem: String, vals: &[f64], k: usize, mult: f64) -> Vec<f64> {
            let vals: Vec<f64> = vals.iter().map(|v| v * mult).collect();
            let amax = vals.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let gs = (amax / (6.0 * 448.0)) as f32;
            let nearest = |x: f64, n: u8, f: &dyn Fn(u8) -> f32| {
                (0..n)
                    .min_by(|&a, &b| {
                        let (da, db) = ((f64::from(f(a)) - x).abs(), (f64::from(f(b)) - x).abs());
                        da.total_cmp(&db)
                    })
                    .unwrap_or(0)
            };
            let (mut codes, mut scales, mut host) =
                (vec![0u8; vals.len() / 2], Vec::new(), Vec::new());
            for (bi, blk) in vals.chunks(BLOCK_16).enumerate() {
                let bmax = blk.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let e = nearest(bmax / (6.0 * f64::from(gs)), 0x7F, &w4a16::ue4m3_host);
                scales.push(e);
                let unit = f64::from(w4a16::ue4m3_host(e)) * f64::from(gs);
                for (j, &v) in blk.iter().enumerate() {
                    let mag = if unit > 0.0 {
                        nearest(v.abs() / unit, 8, &w4a16::e2m1_host)
                    } else {
                        0
                    };
                    let code = mag | if v < 0.0 && mag > 0 { 8 } else { 0 };
                    let i = bi * BLOCK_16 + j;
                    codes[i / 2] |= code << (4 * (i % 2));
                    host.push(f64::from(w4a16::e2m1_host(code)) * unit);
                }
            }
            assert_eq!(vals.len() % k, 0, "{stem}: rows of {k}");
            self.nv4.insert(stem, (codes, scales, gs));
            host
        }
    }

    /// Values of a 16-value NVFP4 block.
    const BLOCK_16: usize = 16;

    /// `rows` rows of `k` seeded multiples of `2^-13` whose every 32-value block holds 127 steps:
    /// exact in bf16 and in the Q8_0 a folder's convolution projection is quantized to.
    fn q8_exact(rows: usize, k: usize, seed: u32) -> Vec<f64> {
        seeded(rows * k, seed)
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let q = if i % 32 == 0 {
                    127.0
                } else {
                    (v * 127.0).round()
                };
                f64::from(q) / 8192.0
            })
            .collect()
    }

    /// The test draft `w` as an NVFP4 assistant folder: the projections NVFP4 (V and the gate at
    /// three times their values, so each stack's and pair's two tensor scales differ), the gains
    /// and bases bf16, the convolutions' projections [`q8_exact`]; and the layers the folder
    /// holds, the host network's.
    fn nv4_draft(w: &[HostLayer]) -> (Nv4Mem, Vec<HostLayer>) {
        let mut m = Nv4Mem {
            bf16: std::collections::HashMap::new(),
            nv4: std::collections::HashMap::new(),
        };
        let coeffs = CONV.coeffs(H);
        let base = [2, CONV.kernel, H];
        let layers = w
            .iter()
            .enumerate()
            .map(|(l, w)| {
                let n = |role: Role| name(l, role.hf());
                let st = |role: Role| name(l, role.stem());
                let attn_proj = q8_exact(coeffs, H, 41 + 2 * l as u32);
                let ffn_proj = q8_exact(coeffs, H, 42 + 2 * l as u32);
                HostLayer {
                    attn_norm: m.bf16_of(n(Role::InNorm), &w.attn_norm, &[H]),
                    attn_proj: m.bf16_of(n(Role::AttnConvProj), &attn_proj, &[coeffs, H]),
                    attn_base: m.bf16_of(n(Role::AttnConvBase), &w.attn_base, &base),
                    q: m.nvfp4(st(Role::Q), &w.q, H, 1.0),
                    k: m.nvfp4(st(Role::K), &w.k, H, 1.0),
                    v: m.nvfp4(st(Role::V), &w.v, H, 3.0),
                    q_norm: m.bf16_of(n(Role::QNorm), &w.q_norm, &[HEAD]),
                    k_norm: m.bf16_of(n(Role::KNorm), &w.k_norm, &[HEAD]),
                    o: m.nvfp4(st(Role::O), &w.o, N_Q * HEAD, 1.0),
                    ffn_norm: m.bf16_of(n(Role::PostNorm), &w.ffn_norm, &[H]),
                    ffn_proj: m.bf16_of(n(Role::FfnConvProj), &ffn_proj, &[coeffs, H]),
                    ffn_base: m.bf16_of(n(Role::FfnConvBase), &w.ffn_base, &base),
                    gate: m.nvfp4(st(Role::Gate), &w.gate, H, 3.0),
                    up: m.nvfp4(st(Role::Up), &w.up, H, 1.0),
                    down: m.nvfp4(st(Role::Down), &w.down, INTER, 1.0),
                }
            })
            .collect();
        (m, layers)
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    /// `w · x`, `w` of `rows` rows of `x.len()`.
    fn matvec(w: &[f64], rows: usize, x: &[f64]) -> Vec<f64> {
        let k = x.len();
        (0..rows).map(|r| dot(&w[r * k..][..k], x)).collect()
    }

    /// `x / sqrt(mean(x²) + eps) · gain` over each `gain.len()` run of `x`.
    fn rms(x: &[f64], gain: &[f64]) -> Vec<f64> {
        let n = gain.len();
        x.chunks(n)
            .flat_map(|v| {
                let scale = 1.0 / (dot(v, v) / n as f64 + 1e-6).sqrt();
                v.iter().zip(gain).map(move |(a, g)| a * scale * g)
            })
            .collect()
    }

    /// NEOX rotation of each head of `x` by the card's table row `cs` (pair `i` is `(x_i, x_{i+64})`).
    fn neox(x: &mut [f64], cs: &[f32]) {
        for head in x.chunks_mut(HEAD) {
            for i in 0..HEAD / 2 {
                let (c, s) = (f64::from(cs[2 * i]), f64::from(cs[2 * i + 1]));
                let (a, b) = (head[i], head[i + HEAD / 2]);
                head[i] = a * c - b * s;
                head[i + HEAD / 2] = a * s + b * c;
            }
        }
    }

    /// `conv.rs`'s rule in f64 over `m` rows of `H`: `coeff` [`Conv::coeffs`] a row.
    fn conv(h: &[f64], coeff: &[f64], base: &[f64], m: usize, side: usize) -> Vec<f64> {
        let (k, g) = (CONV.kernel, CONV.group);
        let gs = H / g;
        let mut y = vec![0.0f64; m * H];
        for t in 0..m {
            for c in 0..H {
                for j in 0..k.min(t + 1) {
                    let w = coeff[t * CONV.coeffs(H) + (side * k + j) * gs + c / g]
                        + base[(side * k + j) * H + c];
                    y[t * H + c] += w * h[(t - j) * H + c];
                }
            }
        }
        y
    }

    /// Each card row within one f16 step of the host's: the cache holds `round(host)` or, for a value
    /// at a rounding boundary the card's f32 sits on the other side of, its neighbour.
    fn close16(card: &[f64], host: &[f64]) -> bool {
        let top = host.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        card.iter()
            .zip(host)
            .all(|(c, h)| (c - h).abs() <= h.abs() / 1024.0 + 1e-5 * top)
    }

    /// `max |a − b| / max |b|`.
    fn rel_max(a: &[f64], b: &[f64]) -> f64 {
        let top = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        a.iter()
            .zip(b)
            .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
            / top
    }

    /// One layer's caches as the card holds them, K then V.
    type Cache = (Vec<u16>, Vec<u16>);

    /// One layer's block keys and values in f64: K rows then V rows.
    type BlockKv = (Vec<f64>, Vec<f64>);

    /// The block pass on the host in f64 over the card's own cached K and V: a block of `m` rows after
    /// `count` context rows from position `base`, every row reading the positions the reference's
    /// mask lets it.
    struct HostPass<'a> {
        w: &'a [HostLayer],
        caches: &'a [Cache],
        cap: usize,
        guard: usize,
        planes: usize,
        count: usize,
        base: u32,
        rope: &'a RopeTable,
    }

    impl HostPass<'_> {
        /// The table row of the row `i` rows from `base`.
        fn cs(&self, i: usize) -> Vec<f32> {
            let mut out = Vec::new();
            let pos = self.base + u32::try_from(i).expect("a position");
            self.rope.push(pos, Direction::Forward, &mut out);
            out
        }

        /// Key head `kh`'s cached row for the row `i` rows from `base`, in the file's order (a K row
        /// stands permuted, the module doc).
        fn cached(&self, c: &[u16], kh: usize, i: usize, key: bool) -> Vec<f64> {
            let row = &c[(self.guard + kh * self.planes + i % self.cap) * HEAD..][..HEAD];
            let vals: Vec<f64> = row
                .iter()
                .map(|&b| f64::from(gguf::quant::half_to_f32(b)))
                .collect();
            if !key {
                return vals;
            }
            let mut file = vec![0.0f64; HEAD];
            for (j, v) in vals.into_iter().enumerate() {
                file[adjacent_pairs(HEAD, j)] = v;
            }
            file
        }

        /// The block's output rows from its embedded rows `x0`, and each layer's block K and V.
        fn run(&self, x0: &[f64], m: usize) -> (Vec<f64>, Vec<BlockKv>) {
            let (group, coeffs, count) = (N_Q / N_KV, CONV.coeffs(H), self.count);
            let scale = 1.0 / (HEAD as f64).sqrt();
            let mut x = x0.to_vec();
            let mut block_kv = Vec::new();
            for (w, (kc, vc)) in self.w.iter().zip(self.caches) {
                let rows = |x: &[f64], gain: &[f64], proj: &[f64]| -> (Vec<f64>, Vec<f64>) {
                    let xn = rms(x, gain);
                    let coeff = xn.chunks(H).flat_map(|r| matvec(proj, coeffs, r)).collect();
                    (xn, coeff)
                };
                let (xn, coeff) = rows(&x, &w.attn_norm, &w.attn_proj);
                let xc = conv(&xn, &coeff, &w.attn_base, m, 0);
                let (mut q, mut kb, mut vb) = (Vec::new(), Vec::new(), Vec::new());
                for t in 0..m {
                    let row = &xc[t * H..][..H];
                    let cs = self.cs(count + t);
                    let mut qt = rms(&matvec(&w.q, N_Q * HEAD, row), &w.q_norm);
                    neox(&mut qt, &cs);
                    let mut kt = rms(&matvec(&w.k, N_KV * HEAD, row), &w.k_norm);
                    neox(&mut kt, &cs);
                    q.push(qt);
                    kb.extend(kt);
                    vb.extend(matvec(&w.v, N_KV * HEAD, row));
                }
                let mut attn = vec![0.0f64; m * N_Q * HEAD];
                for t in 0..m {
                    let seen: Vec<usize> = (0..count)
                        .filter(|&p| count + t - p < WINDOW)
                        .chain(count..count + m)
                        .collect();
                    for hq in 0..N_Q {
                        let kh = hq / group;
                        let qv = &q[t][hq * HEAD..][..HEAD];
                        let keys: Vec<(Vec<f64>, Vec<f64>)> = seen
                            .iter()
                            .map(|&i| (self.cached(kc, kh, i, true), self.cached(vc, kh, i, false)))
                            .collect();
                        let s: Vec<f64> = keys.iter().map(|(k, _)| dot(qv, k) * scale).collect();
                        let top = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let e: Vec<f64> = s.iter().map(|v| (v - top).exp()).collect();
                        let z: f64 = e.iter().sum();
                        let out = &mut attn[(t * N_Q + hq) * HEAD..][..HEAD];
                        for ((_, v), p) in keys.iter().zip(&e) {
                            for (o, v) in out.iter_mut().zip(v) {
                                *o += p / z * v;
                            }
                        }
                    }
                }
                let o: Vec<f64> = attn
                    .chunks(N_Q * HEAD)
                    .flat_map(|a| matvec(&w.o, H, a))
                    .collect();
                let co = conv(&o, &coeff, &w.attn_base, m, 1);
                let x1: Vec<f64> = x.iter().zip(&co).map(|(a, b)| a + b).collect();
                let (xn2, coeff2) = rows(&x1, &w.ffn_norm, &w.ffn_proj);
                let xc2 = conv(&xn2, &coeff2, &w.ffn_base, m, 0);
                let dn: Vec<f64> = xc2
                    .chunks(H)
                    .flat_map(|r| {
                        let g = matvec(&w.gate, INTER, r);
                        let u = matvec(&w.up, INTER, r);
                        let act: Vec<f64> = g
                            .iter()
                            .zip(&u)
                            .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                            .collect();
                        matvec(&w.down, H, &act)
                    })
                    .collect();
                let cd = conv(&dn, &coeff2, &w.ffn_base, m, 1);
                x = x1.iter().zip(&cd).map(|(a, b)| a + b).collect();
                block_kv.push((kb, vb));
            }
            (x, block_kv)
        }
    }

    /// The DFlash2 layers on the card are the host network: a two-layer draft at test size (heads of
    /// 128 in a group of 4, the convolution of kernel 2 in groups of 16, a window of 24, so a ring of
    /// 31) written as a GGUF, its context appended in uneven chunks from position 100 (an append that
    /// wraps), and blocks of 8, 8, 3 and 8 rows after 5, 26, 51 and 62 context rows (no window cut; a
    /// cut with the block's append wrapping; runs that wrap; the ring's start). At every block, every
    /// cached K and V row a block row reads and the block's own are within one f16 step of the host's
    /// (the rotation's positions, the slots, the convolution's side 0), and the block's output is
    /// within `8 · u · sqrt(terms · layers)` of the f64 network over the card's caches, `terms` the
    /// sums a layer adds (seven projections over 256 inputs, the output projection over 512, the
    /// down projection over 512, a score over 128 and the softmax over up to 31 keys). The input
    /// buffer starts as 77s, so the output is the embedded rows'. A context of 12 holds a ring of 20:
    /// its block over 12 rows reads all of it, and a 13th row is refused by name. The buffers counted
    /// are the card bytes. Before each block eight rows of another context go in and are cut off again.
    /// A load of 16-row blocks (Muse Glimmer's draft) runs the same walk with its
    /// blocks of 8 widened to 16, so its rows past the Q8_0 kernel's eight columns, the guard and the
    /// ring of 39 are held to the host network as well.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_dflash2_layers_are_the_host_network() {
        for blk in [NARROW, BLOCK_MAX] {
            dflash2_layers_hold(blk, Arm::Q8);
        }
    }

    /// [`hw_dflash2_layers_are_the_host_network`] of the same GGUF file reading BF16 rows
    /// ([`DenseLayers::reading_bf16`]), held to the NVFP4 arm's bands: the same four bf16-rounded inputs a
    /// layer, and one for a context's cached row. The last layer's MLP products are held closer, each to
    /// the host's product of the card's own rounded rows ([`mlp_is_the_host_product`]). An NVFP4 load
    /// is refused by name. Mutants: the gate's product over the up's rows; K and V of an
    /// append over the f32 rows' buffer; the rounding of the MLP's rows left out.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_dflash2_layers_reading_bf16_are_the_host_network() {
        for blk in [NARROW, BLOCK_MAX] {
            dflash2_layers_hold(blk, Arm::Q8Bf16);
        }
    }

    /// [`hw_dflash2_layers_are_the_host_network`] of the same draft as an NVFP4 assistant folder
    /// ([`DenseLayers::load_dflash2_nv4`], [`nv4_draft`]): every projection a W4A16 product over
    /// bf16 columns at every width. The host network runs over the folder's values; every block
    /// output and block K and V row is held to the band of four bf16-rounded inputs a layer, and the
    /// context's cached rows to one rounded input and the cache's f16 step.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_dflash2_nv4_layers_are_the_host_network() {
        for blk in [NARROW, BLOCK_MAX] {
            dflash2_layers_hold(blk, Arm::Nv4);
        }
    }

    /// A prompt call's rows appended up to a ring at once ([`DenseLayers::append_wide`]): calls of 5, 50 and 17
    /// rows, cut as the owner cuts them ([`append_cut`]), into the rings of 31 and 39 rows of loads of 8- and
    /// 16-row blocks, over f32 and BF16 rows alike. After each call every cached K and V row still in the ring is
    /// within one f16 step of the host's product of the row its append read: as the quantizer rounds it
    /// ([`wide::q8_rounded`]) in a wide append, the f32 row itself in the row kernel's. More rows than are left to the
    /// ring's end are refused by name, and so is a wide append of rows no call staged. The buffers counted are
    /// the card bytes ([`hw_dflash2_layers_are_the_host_network`]). Mutants: V's product over K's rows; the
    /// second plane's words as the first's; [`DraftLayers::wide_room`] one row past the ring's end.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_wide_append_is_the_host_product_of_the_rounded_rows() {
        for blk in [NARROW, BLOCK_MAX] {
            for bf16 in [false, true] {
                wide_append_holds(blk, bf16);
            }
        }
    }

    fn wide_append_holds(blk: usize, bf16: bool) {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let s = gpu.stream();
        let dir = std::env::temp_dir().join(format!(
            "bloomery-dflash2-wide-{}-{blk}-{bf16}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{e}"));
        let path = dir.join("draft.gguf");
        let (w, _) = write_draft(&path);
        let split = std::sync::Arc::new(Split::open(&path).unwrap_or_else(|e| panic!("{e}")));
        let table = EmbedTable::new(std::sync::Arc::clone(&split), "token_embd.weight", H)
            .unwrap_or_else(|e| panic!("{e}"));
        let (hp, ctx) = (hparams(blk), 4096);
        let mut layers =
            DenseLayers::load_dflash2(&gpu, &split, &hp, ctx, table).expect("the layers");
        if bf16 {
            layers = layers.reading_bf16().expect("the layers over BF16 rows");
        }
        let ring = WINDOW - 1 + blk;
        assert_eq!(layers.ring_rows(), ring);
        assert_eq!(layers.wide_room(), ring, "a wide append holds the ring");
        assert_eq!(
            DenseLayers::dflash2_wide_rows(&hp, ctx).expect("rows"),
            ring
        );
        let mut wide = WideAppend::new(&gpu, ring, (H, H)).expect("the wide append");

        let base = 100u32;
        let calls = [5usize, 50, 17];
        let total: usize = calls.iter().sum();
        let rows = seeded(total * H, 977);
        // Row `i` as the append that took it read it, and whether that was a wide one.
        let mut read: Vec<(Vec<f64>, bool)> = Vec::new();
        let mut wides = 0;
        for n in calls {
            let end = read.len() + n;
            while read.len() < end {
                let at = read.len();
                let first = base + u32::try_from(at).expect("a position");
                let n = append_cut(end - at, APPEND_MAX, layers.wide_room());
                let new = &rows[at * H..(at + n) * H];
                let x = DeviceBuffer::from_host(s, new).expect("the rows");
                layers.stage_kv(&gpu, first, n).expect("stage the rows");
                if n > APPEND_MAX {
                    wide.route(&gpu, n).expect("the route");
                    wide.quantize(&gpu, &x, n).expect("the rows' blocks");
                    layers.append_wide(&gpu, &wide, n).expect("the append");
                    wides += 1;
                } else {
                    layers.append_kv(&gpu, &x, n).expect("the append");
                }
                for row in new.chunks(H) {
                    read.push(if n > APPEND_MAX {
                        (wide::q8_rounded(row), true)
                    } else {
                        (row.iter().map(|&v| f64::from(v)).collect(), false)
                    });
                }
            }
            s.synchronize().expect("sync");
            for (l, (wl, layer)) in w.iter().zip(&layers.layers).enumerate() {
                let kc = layer.kc.buf().to_host_vec(s).expect("kc");
                let vc = layer.vc.buf().to_host_vec(s).expect("vc");
                let pass = HostPass {
                    w: &w,
                    caches: &[],
                    cap: layers.cap,
                    guard: layers.features.block,
                    planes: layers.planes,
                    count: end,
                    base,
                    rope: &layers.rope,
                };
                for (i, (row, wide)) in read.iter().enumerate().skip(end.saturating_sub(ring)) {
                    let mut k = rms(&matvec(&wl.k, N_KV * HEAD, row), &wl.k_norm);
                    neox(&mut k, &pass.cs(i));
                    let v = matvec(&wl.v, N_KV * HEAD, row);
                    // The row kernel's append of a BF16 load reads its rows rounded.
                    let close = |card: &[f64], host: &[f64]| {
                        if bf16 && !wide {
                            rel_max(card, host) <= 1.0 / 256.0 + 1.0 / 1024.0
                        } else {
                            close16(card, host)
                        }
                    };
                    for kh in 0..N_KV {
                        let at = kh * HEAD..(kh + 1) * HEAD;
                        assert!(
                            close(&pass.cached(&kc, kh, i, true), &k[at.clone()])
                                && close(&pass.cached(&vc, kh, i, false), &v[at]),
                            "layer {l}: context row {i} of {end} (wide {wide}, {blk}-row load)"
                        );
                    }
                }
            }
        }
        assert!(wides >= 3, "{wides} wide appends of the calls");

        let room = layers.wide_room();
        let next = base + u32::try_from(total).expect("a position");
        let past = room.max(APPEND_MAX) + 1;
        let e = layers
            .stage_kv(&gpu, next, past)
            .expect_err("rows past the ring's end");
        assert!(
            e.to_string().contains(&format!("an append of {past} rows")),
            "{e}"
        );
        layers.reset(&gpu).expect("reset");
        let e = layers
            .append_wide(&gpu, &wide, 9)
            .expect_err("nothing staged");
        assert!(e.to_string().contains("stage_kv staged"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A prompt call through the owner ([`DsparkBody::append_as`], cut by [`DsparkBody::next_append`]) on loads whose
    /// ring is longer than the window: a window of 24 rows, rings of 31 and 39. Calls of 5 and 50 rows, then one to the
    /// ring's end and one of a whole ring, are taken row for row, the last as one append; one row more than the ring is
    /// refused by name with nothing committed. Mutant: the window as a wide load's limit (`26 tapped rows are not
    /// 1..=24`).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_wide_append_through_the_owner_passes_a_short_window() {
        for blk in [NARROW, BLOCK_MAX] {
            owner_appends_past_the_window(blk);
        }
    }

    /// [`hw_a_wide_append_through_the_owner_passes_a_short_window`] for a load of `blk`-row blocks.
    fn owner_appends_past_the_window(blk: usize) {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let dir = std::env::temp_dir().join(format!(
            "bloomery-dflash2-owner-{}-{blk}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{e}"));
        let path = dir.join("draft.gguf");
        let _ = write_draft(&path);
        let split = std::sync::Arc::new(Split::open(&path).unwrap_or_else(|e| panic!("{e}")));
        let table = EmbedTable::new(std::sync::Arc::clone(&split), "token_embd.weight", H)
            .unwrap_or_else(|e| panic!("{e}"));
        // The selector's kernels are built for one rank and one top-k.
        let hp = Hparams {
            selector: dflash2::Selector {
                rank: selector::RANK,
                top_k: selector::TOP_K,
            },
            ..hparams(blk)
        };
        let layers = DenseLayers::load_dflash2(&gpu, &split, &hp, 4096, table).expect("the layers");
        let q8 = |rows: usize, k: usize, seed: u32| {
            let bits: Vec<u16> = seeded(rows * k, seed)
                .iter()
                .map(|v| (v.to_bits() >> 16) as u16)
                .collect();
            Q8Rows::from_bf16(&gpu, &bits, rows, k, &|r| r).expect("Q8_0 rows")
        };
        let gain = || DeviceTensor::upload(gpu.stream(), &[1.0f32; H], 1, H).expect("a gain");
        let fc = FcWeights {
            fc: q8(H, H, 31),
            norm: gain(),
            eps: 1e-6,
        };
        let head = HeadWeights {
            norm: gain(),
            eps: 1e-6,
            source: HeadSource::Own(q8(VOCAB, H, 32)),
            tail: HeadTail::Selector(SelectorTail {
                hidden: q8(selector::RANK, H, 33),
                pred: q8(VOCAB, selector::RANK, 34),
                succ: q8(VOCAB, selector::RANK, 35),
                top_k: selector::TOP_K,
            }),
        };
        let shape = dflash2::shape(&hp);
        let mut body = DsparkBody::new(&gpu, &shape, layers, fc, head, EmbedSource::Target)
            .expect("the owner over the draft");
        let ring = WINDOW - 1 + blk;
        assert_eq!(body.append_path(), ("wide", ring));

        let mut widest = 0;
        let mut feed = |body: &mut DsparkBody<DenseLayers>, rows: usize, seed: u32| {
            let taps = seeded(rows * H, seed);
            let mut rest = taps.as_slice();
            while !rest.is_empty() {
                let (now, later) = rest.split_at(body.next_append(rest.len() / H) * H);
                let first = body.committed();
                let n = body
                    .append_as(&gpu, first, now)
                    .unwrap_or_else(|e| panic!("{} rows from {first}: {e}", now.len() / H));
                assert_eq!(n * H, now.len());
                widest = widest.max(n);
                rest = later;
            }
        };
        feed(&mut body, 5, 41);
        feed(&mut body, 50, 42);
        // To the ring's end, so the call after it starts at slot 0 and one append holds the whole ring.
        let left = ring - 55 % ring;
        feed(&mut body, left, 43);
        feed(&mut body, ring, 44);
        assert_eq!(widest, ring, "one append of the whole ring");
        let fed = 55 + left + ring;
        assert_eq!(body.layers().count, fed);
        assert_eq!(usize::try_from(body.committed()).ok(), Some(fed));

        let first = body.committed();
        let past = seeded((ring + 1) * H, 45);
        let e = body
            .append_as(&gpu, first, &past)
            .expect_err("one row more than the ring");
        assert!(
            e.to_string()
                .contains(&format!("{} tapped rows are not 1..={ring}", ring + 1)),
            "{e}"
        );
        assert_eq!(body.committed(), first, "a refused append commits nothing");
        gpu.stream().synchronize().expect("the appends ran");
        let fault = gpu.fault().expect("the fault word");
        assert!(fault.is_none(), "{fault:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The draft [`dflash2_layers_hold`] loads: the GGUF file, the same reading BF16 rows, or the NVFP4
    /// folder.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Arm {
        Q8,
        Q8Bf16,
        Nv4,
    }

    /// `rows` as the tensor cores read them: a block's scale rounded to BF16, then each scale times code
    /// (`q8f32`'s `q8_pair_bf16`). Every value is within two BF16 roundings of the file's `file`.
    fn bf16_weights(rows: &Q8Rows, s: &cuda_core::CudaStream, file: &[f64]) -> Vec<f64> {
        let round = crate::dspark::w4a16::bf16_round;
        let codes = rows.qs.buf().to_host_vec(s).expect("the codes");
        let scales = rows.d.buf().to_host_vec(s).expect("the scales");
        let got: Vec<f64> = codes
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .zip(scales.iter().flat_map(|&d| [d; 32]))
            .map(|(q, d)| {
                let d = round(crate::cores::half_to_f32(d));
                f64::from(round(d * f32::from(q.cast_signed())))
            })
            .collect();
        assert_eq!(got.len(), file.len(), "the weights of the rows");
        for (i, (a, b)) in got.iter().zip(file).enumerate() {
            assert!(
                (a - b).abs() <= b.abs() / 128.0,
                "weight {i}: {a} of the file's {b}"
            );
        }
        got
    }

    /// The last layer's gate, up and down products as the pass left them, `m` rows, each the host's f64
    /// product of the card's own operands (its BF16 pairs, its weights as [`bf16_weights`] rounds them)
    /// within `8 · u · sqrt(k)` of the row's largest value, `k` the values a row sums.
    fn mlp_is_the_host_product(
        layers: &DenseLayers,
        s: &cuda_core::CudaStream,
        w: &HostLayer,
        m: usize,
    ) {
        let pairs = |b: &DeviceBuffer<f32>, n: usize| -> Vec<f64> {
            let words = b.to_host_vec(s).expect("the pairs");
            words[..n / 2]
                .iter()
                .flat_map(|v| {
                    let b = v.to_bits();
                    [b << 16, b & 0xffff_0000].map(|b| f64::from(f32::from_bits(b)))
                })
                .collect()
        };
        let floats = |b: &DeviceBuffer<f32>, n: usize| -> Vec<f64> {
            let v = b.to_host_vec(s).expect("the rows");
            v[..n].iter().map(|&v| f64::from(v)).collect()
        };
        let x = pairs(&layers.s.o, m * H);
        let act = pairs(&layers.s.act, m * INTER);
        let last = &layers.layers.last().expect("a layer").mats;
        let Mats::Q8 { gate, up, down, .. } = last else {
            panic!("an NVFP4 load");
        };
        let products = [
            ("gate", (gate, &w.gate), &x, H, &layers.s.g, INTER),
            ("up", (up, &w.up), &x, H, &layers.s.u, INTER),
            ("down", (down, &w.down), &act, INTER, &layers.s.dn, H),
        ];
        for (what, (planes, file), x, k, y, rows) in products {
            let weights = bf16_weights(planes, s, file);
            let want: Vec<f64> = x
                .chunks_exact(k)
                .flat_map(|r| matvec(&weights, rows, r))
                .collect();
            let err = rel_max(&floats(y, m * rows), &want);
            let band = 8.0 / 16_777_216.0 * (k as f64).sqrt();
            assert!(err <= band, "{what} of {m} rows: {err:e} past {band:e}");
        }
    }

    /// [`hw_dflash2_layers_are_the_host_network`] for a load of `blk`-row blocks of `arm`'s draft.
    fn dflash2_layers_hold(blk: usize, arm: Arm) {
        let nv4 = arm == Arm::Nv4;
        // Every product reads rows rounded to BF16, at every width.
        let rounds = arm != Arm::Q8;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let s = gpu.stream();
        let dir = std::env::temp_dir().join(format!(
            "bloomery-dflash2-{}-{blk}-{arm:?}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{e}"));
        let path = dir.join("draft.gguf");
        let (w, table) = write_draft(&path);
        let (mem, w) = if nv4 {
            let (mem, w) = nv4_draft(&w);
            (Some(mem), w)
        } else {
            (None, w)
        };
        let split = std::sync::Arc::new(Split::open(&path).unwrap_or_else(|e| panic!("{e}")));
        let hp = hparams(blk);
        let embed = || {
            EmbedTable::new(std::sync::Arc::clone(&split), "token_embd.weight", H)
                .unwrap_or_else(|e| panic!("{e}"))
        };
        let load = |ctx: usize| match &mem {
            Some(mem) => DenseLayers::load_dflash2_nv4(&gpu, mem, &hp, ctx, Some(embed())),
            None => DenseLayers::load_dflash2(&gpu, &split, &hp, ctx, embed()),
        };
        let load = |ctx: usize| match arm {
            Arm::Q8Bf16 => load(ctx)?.reading_bf16(),
            Arm::Q8 | Arm::Nv4 => load(ctx),
        };
        let ctx = 4096;
        let mut layers = load(ctx).expect("the layers");
        let held = layers.held(&OwnHeld {
            weights: Vec::new(),
            working: 0,
        });
        let total =
            held.weights.iter().sum::<u64>() + held.rings.iter().sum::<u64>() + held.working;
        assert_eq!(
            total,
            layers.card_bytes(ctx),
            "the buffers are the card bytes"
        );
        let sized = if nv4 {
            DenseLayers::dflash2_nv4_card_bytes(&hp, ctx, true)
        } else {
            DenseLayers::dflash2_card_bytes(&hp, ctx)
        };
        assert_eq!(total, sized.expect("the sizing"));
        assert_eq!(layers.ring_rows(), WINDOW - 1 + blk);

        let base = 100u32;
        let ctx_rows = seeded(70 * H, 977);
        let ctx_f64 = |i: usize| -> Vec<f64> {
            ctx_rows[i * H..][..H]
                .iter()
                .map(|&v| f64::from(v))
                .collect()
        };
        let terms = (7 * H + N_Q * HEAD + INTER + HEAD + WINDOW + blk) as f64;
        let band = 8.0 / 16_777_216.0 * (terms * LAYERS as f64).sqrt();
        // A block of more than NARROW rows reads the query's, output's and MLP's inputs as q8 blocks of 32
        // ([`BlockGemm`]). PIN(2026-12-19): [derived] each of a layer's four quantized inputs rounds a value by
        // at most half a step of its block's max / 127, under 2^-8 of that max; summed over the four inputs of
        // each layer, 4 · LAYERS · 2^-8 = 3.1e-2. [measured, the round's run] 4.267e-3 to 6.673e-3 on the
        // 16-row blocks, 4.7 times under it; the gate and up products swapped on the GEMM arm are red at the
        // first block's row 0 in layer 1, its cached rows past the band [measured, FAIL-first 2026-12-19].
        let band_gemm = 4.0 * LAYERS as f64 / 256.0;
        // An NVFP4 load's products, and a Q8_0 one's reading BF16, read bf16 columns at every width: the same four rounded inputs a
        // layer as the GEMM arm's (a bf16 value is within 2^-8 of itself), so `band_gemm` holds its
        // block outputs and its layers past 0's block rows. [derived] Its context and layer 0's block
        // K and V read one rounded input, within 2^-8 of the row's max, then the cache's f16 step.
        let band_kv = 1.0 / 256.0 + 1.0 / 1024.0;
        // A cached row against the host's: within one f16 step, or of a rounded row within `band_kv`.
        let cached_close = |card: &[f64], host: &[f64]| {
            if rounds {
                rel_max(card, host) <= band_kv
            } else {
                close16(card, host)
            }
        };
        // One block of `m` rows after `count` context rows, its anchor `last`: the cache check, then
        // the output's distance from the host's, held to its arm's band.
        let block = |layers: &mut DenseLayers, count: usize, m: usize, last: u32| {
            let pos = base + u32::try_from(count).expect("a position");
            layers
                .stage_block(&gpu, last, pos, m, count.min(WINDOW))
                .expect("stage the block");
            let mut x = DeviceBuffer::from_host(s, &vec![77.0f32; blk * H]).expect("x");
            layers.enqueue_block(&gpu, &mut x, m).expect("the block");
            s.synchronize().expect("sync");
            let got: Vec<f64> = x.to_host_vec(s).expect("x back")[..m * H]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let caches: Vec<Cache> = layers
                .layers
                .iter()
                .map(|l| {
                    (
                        l.kc.buf().to_host_vec(s).expect("kc"),
                        l.vc.buf().to_host_vec(s).expect("vc"),
                    )
                })
                .collect();
            let mut x0 = table[last as usize * H..][..H].to_vec();
            for _ in 1..m {
                x0.extend_from_slice(&table[MASK as usize * H..][..H]);
            }
            let pass = HostPass {
                w: &w,
                caches: &caches,
                cap: layers.cap,
                guard: layers.features.block,
                planes: layers.planes,
                count,
                base,
                rope: &layers.rope,
            };
            let (want, block_kv) = pass.run(&x0, m);
            for (l, (wl, (kc, vc))) in w.iter().zip(&caches).enumerate() {
                for i in count - count.min(WINDOW - 1)..count {
                    let row = ctx_f64(i);
                    let mut k = rms(&matvec(&wl.k, N_KV * HEAD, &row), &wl.k_norm);
                    neox(&mut k, &pass.cs(i));
                    let v = matvec(&wl.v, N_KV * HEAD, &row);
                    for kh in 0..N_KV {
                        let at = kh * HEAD..(kh + 1) * HEAD;
                        assert!(
                            cached_close(&pass.cached(kc, kh, i, true), &k[at.clone()])
                                && cached_close(&pass.cached(vc, kh, i, false), &v[at]),
                            "layer {l}: the cached context row {i} after {count} rows"
                        );
                    }
                }
                let (kb, vb) = &block_kv[l];
                // Past layer 0 a block of rounded rows projects rows the earlier layers'
                // rounded inputs moved; at layer 0, `m > NARROW` also runs `q8_0_w8a16` (BF16
                // activations, within `band_kv`, same derivation as `nv4`). PIN(2026-12-20).
                let close = |card: &[f64], host: &[f64]| {
                    if (rounds || m > NARROW) && l > 0 {
                        rel_max(card, host) <= band_gemm
                    } else if m > NARROW {
                        rel_max(card, host) <= band_kv
                    } else {
                        cached_close(card, host)
                    }
                };
                for t in 0..m {
                    for kh in 0..N_KV {
                        let at = (t * N_KV + kh) * HEAD..(t * N_KV + kh + 1) * HEAD;
                        assert!(
                            close(&pass.cached(kc, kh, count + t, true), &kb[at.clone()])
                                && close(&pass.cached(vc, kh, count + t, false), &vb[at]),
                            "layer {l}: the block's row {t} after {count} rows"
                        );
                    }
                }
            }
            let err = rel_max(&got, &want);
            let b = if rounds || m > NARROW {
                band_gemm
            } else {
                band
            };
            println!(
                "dflash2 ({blk}-row load, {arm:?}) block of {m} after {count} rows: rel_max {err:.3e}, band {b:.3e}"
            );
            assert!(
                err <= b,
                "the card's block of {m} is the host network: {err:e} past {b:e}"
            );
            if arm == Arm::Q8Bf16 {
                mlp_is_the_host_product(layers, s, w.last().expect("a layer"), m);
            }
        };
        let append = |layers: &mut DenseLayers, count: usize, n: usize| {
            let first = base + u32::try_from(count).expect("a position");
            layers.stage_kv(&gpu, first, n).expect("stage the rows");
            let x =
                DeviceBuffer::from_host(s, &ctx_rows[count * H..(count + n) * H]).expect("rows");
            layers.append_kv(&gpu, &x, n).expect("append the rows");
        };

        let blocks = [(5usize, blk, 3u32), (26, blk, 7), (51, 3, 1), (62, blk, 9)];
        let mut count = 0;
        for n in [5usize, 8, 8, 5, 8, 7, 8, 2, 8, 3, 8] {
            if let Some(&(_, m, last)) = blocks.iter().find(|b| b.0 == count) {
                // Eight rows of another context appended and taken back, as a target's rows go in before it is known which
                // of them are kept: the context before them stands.
                let first = base + u32::try_from(count).expect("a position");
                layers
                    .stage_kv(&gpu, first, NARROW)
                    .expect("stage the rows");
                let x = DeviceBuffer::from_host(s, &seeded(NARROW * H, 31)).expect("rows");
                layers.append_kv(&gpu, &x, NARROW).expect("append the rows");
                layers.cut(NARROW).expect("take them back");
                block(&mut layers, count, m, last);
            }
            append(&mut layers, count, n);
            count += n;
        }
        assert_eq!(layers.stats().blocks, blocks.len(), "every block ran");
        assert!(
            layers.stats().wrapped > 0,
            "an append ran past the ring's end"
        );
        assert!(
            layers
                .stage_block(&gpu, 2, base + 70, blk, WINDOW - 1)
                .is_err(),
            "a block over another count than the window's fill is refused"
        );

        if arm == Arm::Nv4 {
            let e = load(12).expect("layers").reading_bf16().err();
            let e = e.expect("an NVFP4 load's rows are BF16 already");
            assert!(e.to_string().contains("NVFP4"), "{e}");
        }
        let mut short = load(12).expect("short");
        assert_eq!(short.ring_rows(), 12 + blk);
        append(&mut short, 0, 8);
        append(&mut short, 8, 4);
        block(&mut short, 12, 8, 5);
        let e = short.stage_kv(&gpu, base + 12, 1).expect_err("a 13th row");
        assert!(e.to_string().contains("capacity of 12"), "{e}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
