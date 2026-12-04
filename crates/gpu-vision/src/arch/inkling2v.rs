//! The `inkling2v` tower (Inkling 2 Mini's mmproj: llama.cpp's mtmd `inkling2v` graph, HF's
//! `Inkling2VisionTransformer`) on the card: the weights of one encoder file uploaded once, the
//! activations of the largest image its token limit allows allocated once beside them, and
//! [`Encoder::encode`], from an image's bf16 patches (merge order, one frame a patch,
//! [`vision::arch::inkling2v::media`]) to the bf16 rows the text model reads in place of the image's
//! pad ids: one row a merged token, no separator rows.
//!
//! The residual stream is f32 (two buffers, the block's input and the attention-residual); every
//! GEMM operand and every op between GEMMs is bf16, computed in f32 and rounded once at its output,
//! the contract of [`crate`]. The chain, op by op, with the graph node each launch transcribes:
//!
//! | # | launch | graph node | tap |
//! |---|---|---|---|
//! | 1 | GEMM `patches · wᵀ` (K = 3·p² = 1,200, no bias), F32 store | `patch_embd` (the patch convolution) | `patch_embd` |
//! | 2 | position rows: the 32×32 table resampled to the grid, bf16 | `resize_position_embeddings` | `pos` |
//! | 3 | class row (`class_embd + class_position_embd`) ahead of `patch_embd + pos`, f32 | `embeddings` | `embeddings` |
//! | 4 | LayerNorm `pre_ln`, f32 in and out | `pre_ln` | `pre_ln` |
//! | | per block `b` of `n_layer`: | | |
//! | 5 | LayerNorm `ln1`, f32 in, bf16 out | `ln1` | `blk{b}.norm1` |
//! | 6 | GEMM `h · [q \| k \| v]ᵀ + b` (one GEMM of `3·dim` columns) | `Qcur`/`Kcur`/`Vcur` | `blk{b}.wqkv` |
//! | 7 | 2D RoPE of q and k in place, adjacent pairs, `[w \| h]` | `build_rope_2d` | `blk{b}.qkv` |
//! | 8 | attention, heads of 64, non-causal, the class row among the keys | `build_attn` | `blk{b}.sdpa` |
//! | 9 | scaled residual GEMM `x + ls1 ⊙ (a · woᵀ + b)`, f32 | `attn_out_scaled`, `ffn_inp` | `blk{b}.resid1` |
//! | 10 | LayerNorm `ln2`, f32 in, bf16 out | `ln2` | `blk{b}.norm2` |
//! | 11 | GEMM `h · upᵀ + b`, exact-GELU epilogue | `ffn_up`, `ffn_gelu` | `blk{b}.up` (without the GELU), `blk{b}.act` |
//! | 12 | scaled residual GEMM `x + ls2 ⊙ (act · downᵀ + b)`, f32 | `ffn_out_scaled`, `layer_out` | `layer_out-{b}` |
//! | 13 | the stream's patch rows narrowed to bf16, the class row dropped | the merge permute's input | `merger.in` |
//! | 14 | GEMM `[n/4, 4·dim] · mm1ᵀ`, exact-GELU epilogue, the merge a re-read of the rows | `mm.1`, `gelu` | `mm1.pre` (without the GELU), `mm1` |
//! | 15 | GEMM `· mm2ᵀ`, the text model's width | `mm.2` | `projected` |
//!
//! Launches per image: [`Encoder::launches`]. Eager, as the other towers: the grid of every
//! launch depends on the image's patch count.
//!
//! Where this tower differs from the shared kernels' other users, and how the difference enters:
//! the residual branches close through [`crate::gemm_bf16::GemmKernels::enqueue_scaled`] (its own
//! entry, the LayerScale in f32) onto a stream the norms read as f32 (the entries of this file); the
//! RoPE turns adjacent pairs of the whole head where the kernel turns `(j, j + 32)`, so the
//! query's and key's rows and biases are permuted at load by [`crate::rope2d::adjacent_source`]
//! (the same permutation on both leaves `q · k` unchanged; the values are not touched) and the table
//! is [`RopeTable::axial_adjacent`]'s; the class row takes one row of the stream, position 0 of the
//! RoPE and a key of every query; the position rows are [`crate::pos_half`]'s, from the f32 table
//! as the file holds it.
//!
//! The ViT runs in merge order: its blocks are per-patch but for the attention, which the same
//! order of the queries, keys, values and RoPE positions leaves as the reference's raster order
//! computes it, row for row; the merger then reads a group of `merge²` patches as the four
//! consecutive rows it is, so its tokens come out in the raster order of the merged grid.
//!
//! Weights as the card holds them: [`vision::arch::inkling2v::card::weights`] (every matrix bf16,
//! the f32 patch kernel narrowed only when every value round-trips through bf16, else the load is
//! refused by name; a block's query, key and value as one `[3·dim, dim]` matrix with one bias; the
//! position table, every norm gain and bias, every linear bias, the two residual scales and the
//! class row's two vectors f32). The load refuses uploads that differ from the figure.
//!
//! Scratch is allocated once from the token limits
//! ([`vision::arch::inkling2v::card::ScratchLens`]); an image allocates nothing, and one past the
//! limit is refused by name. The patch GEMM's F32 rows and the merger's narrowed input borrow two
//! buffers the blocks use later (`xb`, `h`).

use crate::attn::{AttnArgs, AttnKernels, HEAD_DIM, QkvLayout};
use crate::chain::{Encoded, NoTaps, TapSink, read_bf16_narrowed, read_f32, side, tap, tap_f32};
use crate::gemm_bf16::{Epilogue, FloatGemmArgs, GemmArgs, GemmKernels, ScaledArgs, TILE_N};
use crate::layer_norm::{LayerNormF32Kernels, NormOut};
use crate::pos_half::{MERGE, PosHalfKernels};
use crate::rope2d::{RopeArgs, RopeKernels, RopeTable, adjacent_source};
use bloomery_gpu::{DeviceTensor, GpuError, WindowMut, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::convert::{bf16_to_f32, f32_to_bf16_rne};
use cuda_device::float::add_rn_f32;
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;
use gguf::Gguf;
use std::sync::Arc;
use vision::Patches;
use vision::arch::inkling2v::card::{self, ScratchLens};
use vision::arch::inkling2v::{CLASS_ROWS, Hparams, POS_SIDE, TokenLimits, names, tensors};

const WHAT: &str = "inkling2v tower load";

/// The RoPE base of the vision tower (`rope_theta`, HF `Inkling2VisionConfig`).
pub const ROPE_THETA: f32 = 10_000.0;

// ------------------------------------------------------------------ kernels

/// Threads of one block in the element-wise kernels.
const BLOCK: u32 = 256;

#[cuda_module]
mod inkling2v_kernels {
    use super::*;

    /// The stream's first rows: row 0 the class row `cls + cls_pos`, row `1 + i` the patch GEMM's
    /// f32 row `i` plus the bf16 position row `i`, each one f32 add. `n` patches of `dim` values;
    /// `x` holds `n + 1` rows. One thread per output value.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            acc.len() >= n * dim,
            pos.len() >= n * dim,
            cls.len() >= dim,
            cls_pos.len() >= dim,
            x.len() >= (n + 1) * dim
        )
    )]
    pub fn vis_embed_rows(
        acc: &[f32],
        pos: &[u16],
        cls: &[f32],
        cls_pos: &[f32],
        dim: u32,
        n: u32,
        mut x: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        let d = dim as usize;
        if i >= (n as usize + 1) * d {
            return;
        }
        let (row, col) = (i / d, i % d);
        let v = if row == 0 {
            // SAFETY: col < dim <= cls.len(), cls_pos.len() (contract).
            unsafe { add_rn_f32(*cls.get_unchecked(col), *cls_pos.get_unchecked(col)) }
        } else {
            let at = (row - 1) * d + col;
            // SAFETY: at < n·dim <= acc.len(), pos.len() (contract).
            unsafe { add_rn_f32(*acc.get_unchecked(at), bf16_to_f32(*pos.get_unchecked(at))) }
        };
        // SAFETY: i < (n + 1)·dim <= x.len(); thread i owns this output.
        unsafe {
            *x.get_unchecked_mut(i) = v;
        }
    }

    /// `out[i] = bf16(x[skip + i])` for `i < n`: the stream's patch rows (`skip` the class row's
    /// values) narrowed for the merger's GEMM. One thread per value.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1), requires = (x.len() >= skip + n, out.len() >= n))]
    pub fn vis_narrow_f32(x: &[f32], skip: u32, n: u32, mut out: DisjointSlice<u16>) {
        let i = thread::index_1d().get();
        if i >= n as usize {
            return;
        }
        // SAFETY: skip + i < skip + n <= x.len() (contract).
        let v = unsafe { *x.get_unchecked(skip as usize + i) };
        // SAFETY: i < n <= out.len(); thread i owns this output.
        unsafe {
            *out.get_unchecked_mut(i) = f32_to_bf16_rne(v);
        }
    }
}

/// The loaded kernels of this file.
struct Kernels {
    module: inkling2v_kernels::LoadedModule,
}

impl Kernels {
    fn load(ctx: &Arc<CudaContext>) -> Result<Kernels, GpuError> {
        // SAFETY: this crate owns the embedded device bundle produced for the module above; the
        // launcher checks its launch contract.
        let module = unsafe { bloomery_gpu::shared_module!(inkling2v_kernels, ctx)? };
        Ok(Kernels { module })
    }

    /// The stream's first rows ([`inkling2v_kernels::vis_embed_rows`]) into `x`.
    fn embed_rows(
        &self,
        stream: &CudaStream,
        (acc, pos): (&DeviceBuffer<f32>, &DeviceBuffer<u16>),
        (cls, cls_pos): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
        (n, dim): (usize, usize),
        x: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "inkling2v embed rows";
        let values = (n + 1) * dim;
        if n == 0
            || acc.len() < n * dim
            || pos.len() < n * dim
            || cls.len() < dim
            || cls_pos.len() < dim
            || x.len() < values
        {
            return Err(GpuError::shape(what, "a buffer is shorter than its rows"));
        }
        let prep = self.module.prepare_vis_embed_rows(LaunchConfig1D::new(
            launch_u32(what, "grid", values.div_ceil(BLOCK as usize))?,
            BLOCK,
            0,
        ))?;
        self.module.vis_embed_rows(
            stream,
            &prep,
            acc,
            pos,
            cls,
            cls_pos,
            launch_u32(what, "dim", dim)?,
            launch_u32(what, "n", n)?,
            x,
        )?;
        Ok(())
    }

    /// `out[i] = bf16(x[skip + i])` for `i < n`.
    fn narrow(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        skip: usize,
        n: usize,
        out: &mut DeviceBuffer<u16>,
    ) -> Result<(), GpuError> {
        let what = "inkling2v narrow";
        if n == 0 || x.len() < skip + n || out.len() < n {
            return Err(GpuError::shape(what, "a buffer is shorter than its values"));
        }
        let prep = self.module.prepare_vis_narrow_f32(LaunchConfig1D::new(
            launch_u32(what, "grid", n.div_ceil(BLOCK as usize))?,
            BLOCK,
            0,
        ))?;
        self.module.vis_narrow_f32(
            stream,
            &prep,
            x,
            launch_u32(what, "skip", skip)?,
            launch_u32(what, "n", n)?,
            out,
        )?;
        Ok(())
    }
}

// ----------------------------------------------------------------- weights

/// The file's `[dim, dim]` query or key matrix with each head's rows in the card's RoPE order: row
/// `h·64 + r` is the file's row `h·64 + adjacent_source(r)`.
fn rope_rows(m: &[u16], dim: usize) -> Vec<u16> {
    (0..dim)
        .flat_map(|o| {
            let src = o - o % HEAD_DIM + adjacent_source(o % HEAD_DIM);
            m[src * dim..(src + 1) * dim].iter().copied()
        })
        .collect()
}

/// A query or key bias in the card's RoPE order, as [`rope_rows`] orders the rows.
fn rope_vec(v: &[f32]) -> Vec<f32> {
    (0..v.len())
        .map(|o| v[o - o % HEAD_DIM + adjacent_source(o % HEAD_DIM)])
        .collect()
}

/// One block's weights on the card.
struct BlockWeights {
    ln1: (DeviceBuffer<f32>, DeviceBuffer<f32>),
    /// `[3·dim, dim]`: the query's rows and the key's, each head's in the card's RoPE order
    /// ([`rope_rows`]), then the value's as the file holds them.
    qkv_w: DeviceBuffer<u16>,
    qkv_b: DeviceBuffer<f32>,
    o_w: DeviceBuffer<u16>,
    o_b: DeviceBuffer<f32>,
    ls1: DeviceBuffer<f32>,
    ln2: (DeviceBuffer<f32>, DeviceBuffer<f32>),
    up_w: DeviceBuffer<u16>,
    up_b: DeviceBuffer<f32>,
    down_w: DeviceBuffer<u16>,
    down_b: DeviceBuffer<f32>,
    ls2: DeviceBuffer<f32>,
}

/// Every weight of the tower on the card.
struct Weights {
    /// `[dim, 3·p²]` in the patches' order (channel, pixel row, pixel column), narrowed from the
    /// file's f32.
    patch_w: DeviceBuffer<u16>,
    /// `POS_SIDE²` rows of `dim`, f32 as the file holds them ([`crate::pos_half`]'s table).
    pos: DeviceBuffer<f32>,
    cls: DeviceBuffer<f32>,
    cls_pos: DeviceBuffer<f32>,
    pre_ln: (DeviceBuffer<f32>, DeviceBuffer<f32>),
    blocks: Vec<BlockWeights>,
    mm1_w: DeviceBuffer<u16>,
    mm2_w: DeviceBuffer<u16>,
}

impl Weights {
    /// Bytes uploaded: two per bf16, four per f32.
    fn uploaded(&self) -> u64 {
        let pair = |p: &(DeviceBuffer<f32>, DeviceBuffer<f32>)| p.0.len() + p.1.len();
        let blocks: usize = self
            .blocks
            .iter()
            .map(|b| {
                2 * (b.qkv_w.len() + b.o_w.len() + b.up_w.len() + b.down_w.len())
                    + 4 * (pair(&b.ln1)
                        + pair(&b.ln2)
                        + b.qkv_b.len()
                        + b.o_b.len()
                        + b.up_b.len()
                        + b.down_b.len()
                        + b.ls1.len()
                        + b.ls2.len())
            })
            .sum();
        (blocks
            + 2 * (self.patch_w.len() + self.mm1_w.len() + self.mm2_w.len())
            + 4 * (self.pos.len() + self.cls.len() + self.cls_pos.len() + pair(&self.pre_ln)))
            as u64
    }
}

/// What an encode reads and never writes: the hyperparameters, the kernels and the weights.
struct Chain {
    hp: Hparams,
    gemm: GemmKernels,
    ln: LayerNormF32Kernels,
    ops: Kernels,
    pos: PosHalfKernels,
    rope: RopeKernels,
    attn: AttnKernels,
    w: Weights,
}

/// The activations of the largest image the limit allows, allocated at load. An image of `n`
/// patches uses the first rows of each buffer: its patches, position rows and RoPE table are
/// written first, and every launch reads only rows that an earlier launch of the same image
/// wrote, so nothing a larger image left behind is read.
struct Scratch {
    lens: ScratchLens,
    patches: DeviceBuffer<u16>,
    pos: DeviceBuffer<u16>,
    cs: DeviceBuffer<f32>,
    /// The two f32 streams: the block's input and output (`xb`) and the attention-residual
    /// (`xa`). The patch GEMM's f32 rows and the class row's stream start in `xb` and `xa`.
    xa: DeviceBuffer<f32>,
    xb: DeviceBuffer<f32>,
    /// The normed rows, and the merger's narrowed input.
    h: DeviceBuffer<u16>,
    qkv: DeviceBuffer<u16>,
    att: DeviceBuffer<u16>,
    /// The up projection, and its GELU.
    up: DeviceBuffer<u16>,
    hid: DeviceBuffer<u16>,
    proj: DeviceBuffer<u16>,
}

impl Scratch {
    fn new(stream: &CudaStream, lens: ScratchLens) -> Result<Scratch, GpuError> {
        let bf16 = |n: usize| DeviceBuffer::<u16>::zeroed(stream, n);
        let f32s = |n: usize| DeviceBuffer::<f32>::zeroed(stream, n);
        Ok(Scratch {
            lens,
            patches: bf16(lens.patches)?,
            pos: bf16(lens.pos)?,
            cs: f32s(lens.rope)?,
            xa: f32s(lens.stream)?,
            xb: f32s(lens.stream)?,
            h: bf16(lens.norm)?,
            qkv: bf16(lens.qkv)?,
            att: bf16(lens.att)?,
            up: bf16(lens.up)?,
            hid: bf16(lens.hidden)?,
            proj: bf16(lens.proj)?,
        })
    }

    /// Bytes of the buffers as allocated: two per bf16, four per f32.
    fn allocated(&self) -> u64 {
        (2 * (self.patches.len()
            + self.pos.len()
            + self.h.len()
            + self.qkv.len()
            + self.att.len()
            + self.up.len()
            + self.hid.len()
            + self.proj.len())
            + 4 * (self.cs.len() + self.xa.len() + self.xb.len())) as u64
    }

    /// Start an `n_h × n_w` image: refuse a grid that is not whole merge groups or is larger than
    /// the buffers, then write its RoPE table.
    fn start(
        &mut self,
        stream: &CudaStream,
        hp: &Hparams,
        (n_h, n_w): (usize, usize),
        what: &'static str,
    ) -> Result<(), GpuError> {
        let n = n_h * n_w;
        if !n_h.is_multiple_of(hp.merge) || !n_w.is_multiple_of(hp.merge) {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "a {n_h}x{n_w} grid is not whole {0}x{0} merge groups",
                    hp.merge
                ),
            });
        }
        if n > self.lens.max_patches {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "a {n_h}x{n_w} grid ({n} patches, {} tokens) does not fit the tower's buffers, sized for {} tokens",
                    n / (hp.merge * hp.merge),
                    self.lens.max_tokens
                ),
            });
        }
        let table = RopeTable::axial_adjacent(n_h, n_w, hp.merge, ROPE_THETA);
        WindowMut::<f32>::of_mut(&mut self.cs, 0, table.cs.len())?
            .copy_from_host(stream, &table.cs)?;
        Ok(())
    }
}

/// The loaded tower: the chain of one file, the activations of the largest image its limit allows,
/// its bytes on the card, and the stream every call runs on. A call takes `&mut self`: one image at
/// a time owns the activations, and the rows it returns borrow them until the next call.
pub struct Encoder {
    chain: Chain,
    s: Scratch,
    weight_bytes: u64,
    scratch_bytes: u64,
    stream: Arc<CudaStream>,
}

impl crate::Tower for Encoder {
    fn encode(&mut self, patches: &Patches) -> Result<Encoded<'_>, GpuError> {
        Encoder::encode(self, patches)
    }
    fn out_dim(&self) -> usize {
        self.hparams().out_dim
    }
    fn weight_bytes(&self) -> u64 {
        Encoder::weight_bytes(self)
    }
    fn scratch_bytes(&self) -> u64 {
        Encoder::scratch_bytes(self)
    }
}

fn err(what: &'static str, e: impl std::error::Error + Send + Sync + 'static) -> GpuError {
    GpuError::plan(what, e)
}

/// Bytes of weights the card holds for a file of `hp`: [`card::weights`].
#[must_use]
pub fn weight_bytes_of(hp: &Hparams) -> u64 {
    card::weights(hp)
}

/// Bytes of activations the card holds for images of at most `limits`' token count.
#[must_use]
pub fn scratch_bytes_of(hp: &Hparams, limits: TokenLimits) -> u64 {
    ScratchLens::of(hp, limits).bytes()
}

impl Encoder {
    /// Read the file's hyperparameters and tensor table (both refused by name when they are not
    /// an `inkling2v` encoder's), upload every weight — refused by name when the uploads are not
    /// [`card::weights`]' figure — and allocate the activations for images of at most
    /// `limits.max()` merged tokens, refused by name when the buffers are not
    /// [`card::ScratchLens::bytes`]; every later call runs on `stream`. Load-time only.
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &Gguf,
        limits: TokenLimits,
    ) -> Result<Encoder, GpuError> {
        let hp = Hparams::read(file).map_err(|e| err(WHAT, e))?;
        tensors::check(
            &hp,
            file.iter_tensors()
                .map(|t| (t.name.as_str(), t.dims.as_slice(), t.ty)),
        )
        .map_err(|e| err(WHAT, e))?;
        if hp.dim != hp.n_head * HEAD_DIM
            || hp.merge != MERGE
            || !hp.dim.is_multiple_of(TILE_N)
            || !hp.out_dim.is_multiple_of(TILE_N)
            || !hp.ff.is_multiple_of(TILE_N)
            || !hp.merged().is_multiple_of(TILE_N)
        {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "{} values in {} heads, merge {}, ff {}, out {}; the tower runs heads of {HEAD_DIM}, merge {MERGE} and widths that are multiples of {TILE_N}",
                    hp.dim, hp.n_head, hp.merge, hp.ff, hp.out_dim
                ),
            });
        }
        let narrow = |name: String| read_bf16_narrowed(file, &name, WHAT);
        let f32v = |name: String| read_f32(file, &name, WHAT);
        let up_f32 = |v: &[f32]| DeviceBuffer::from_host(stream, v);
        let f32s =
            |name: String| -> Result<DeviceBuffer<f32>, GpuError> { Ok(up_f32(&f32v(name)?)?) };
        let bf16 = |name: String| -> Result<DeviceBuffer<u16>, GpuError> {
            Ok(DeviceBuffer::from_host(stream, &narrow(name)?)?)
        };
        let mut blocks = Vec::with_capacity(hp.n_layer);
        for b in 0..hp.n_layer {
            let mut qkv_w = rope_rows(&narrow(names::attn_q_weight(b))?, hp.dim);
            qkv_w.extend(rope_rows(&narrow(names::attn_k_weight(b))?, hp.dim));
            qkv_w.extend(narrow(names::attn_v_weight(b))?);
            let mut qkv_b = rope_vec(&f32v(names::attn_q_bias(b))?);
            qkv_b.extend(rope_vec(&f32v(names::attn_k_bias(b))?));
            qkv_b.extend(f32v(names::attn_v_bias(b))?);
            blocks.push(BlockWeights {
                ln1: (f32s(names::ln1_weight(b))?, f32s(names::ln1_bias(b))?),
                qkv_w: DeviceBuffer::from_host(stream, &qkv_w)?,
                qkv_b: up_f32(&qkv_b)?,
                o_w: bf16(names::attn_out_weight(b))?,
                o_b: f32s(names::attn_out_bias(b))?,
                ls1: f32s(names::ls1_weight(b))?,
                ln2: (f32s(names::ln2_weight(b))?, f32s(names::ln2_bias(b))?),
                up_w: bf16(names::ffn_up_weight(b))?,
                up_b: f32s(names::ffn_up_bias(b))?,
                down_w: bf16(names::ffn_down_weight(b))?,
                down_b: f32s(names::ffn_down_bias(b))?,
                ls2: f32s(names::ls2_weight(b))?,
            });
        }
        let w = Weights {
            patch_w: bf16(names::patch_embd_weight())?,
            pos: f32s(names::position_embd())?,
            cls: f32s(names::class_embd())?,
            cls_pos: f32s(names::class_position_embd())?,
            pre_ln: (f32s(names::pre_ln_weight())?, f32s(names::pre_ln_bias())?),
            blocks,
            mm1_w: bf16(names::mm1_weight())?,
            mm2_w: bf16(names::mm2_weight())?,
        };
        let (uploaded, figure) = (w.uploaded(), card::weights(&hp));
        if uploaded != figure {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "uploaded {uploaded} B of weights; the figure of the file's hyperparameters (card::weights) is {figure} B"
                ),
            });
        }
        let lens = ScratchLens::of(&hp, limits);
        let s = Scratch::new(stream, lens)?;
        let (allocated, figure) = (s.allocated(), lens.bytes());
        if allocated != figure {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "allocated {allocated} B of activations; the figure of the token limits (card::ScratchLens) is {figure} B"
                ),
            });
        }
        stream.synchronize()?;
        Ok(Encoder {
            chain: Chain {
                gemm: GemmKernels::load(ctx, stream)?,
                ln: LayerNormF32Kernels::load(ctx, stream)?,
                ops: Kernels::load(ctx)?,
                pos: PosHalfKernels::load(ctx)?,
                rope: RopeKernels::load(ctx)?,
                attn: AttnKernels::load(ctx)?,
                hp,
                w,
            },
            s,
            weight_bytes: uploaded,
            scratch_bytes: allocated,
            stream: Arc::clone(stream),
        })
    }

    /// The file's hyperparameters.
    #[must_use]
    pub fn hparams(&self) -> &Hparams {
        &self.chain.hp
    }

    /// Bytes of weights on the card: what the load uploaded, held to [`card::weights`].
    #[must_use]
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Bytes of activations on the card: the buffers as allocated for the largest image the limit
    /// allows, held to [`card::ScratchLens::bytes`].
    #[must_use]
    pub fn scratch_bytes(&self) -> u64 {
        self.scratch_bytes
    }

    /// Chain launches of one encode at `n_layer` blocks: the patch GEMM, the position rows, the
    /// class row's stream and the front norm, eight per block, and the merger's three (the
    /// narrowing and the two GEMMs).
    #[must_use]
    pub const fn launches(n_layer: usize) -> usize {
        4 + 8 * n_layer + 3
    }

    /// Encode one image's patches. Eager: copies the patches into the tower's buffers, enqueues
    /// the chain on its stream and returns the rows without waiting for it; read them on that
    /// stream.
    pub fn encode(&mut self, patches: &Patches) -> Result<Encoded<'_>, GpuError> {
        self.encode_tapped(patches, &mut NoTaps)
    }

    /// [`Encoder::encode`] handing the named intermediate tensors to `taps` ([`TapSink`]).
    pub fn encode_tapped(
        &mut self,
        patches: &Patches,
        taps: &mut dyn TapSink,
    ) -> Result<Encoded<'_>, GpuError> {
        let what = "inkling2v tower encode";
        let (chain, s, stream) = (&mut self.chain, &mut self.s, &*self.stream);
        let hp = &chain.hp;
        let (n_h, n_w) = (patches.n_vit_h, patches.n_vit_w);
        let n = n_h * n_w;
        let k_patch = 3 * hp.patch * hp.patch;
        if n == 0 || patches.patch_len != k_patch || patches.bf16.len() != n * k_patch {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "{n_h}x{n_w} patches of {} values ({} in all); the tower takes {k_patch} per patch",
                    patches.patch_len,
                    patches.bf16.len()
                ),
            });
        }
        s.start(stream, hp, (n_h, n_w), what)?;
        WindowMut::<u16>::of_mut(&mut s.patches, 0, n * k_patch)?
            .copy_from_host(stream, &patches.bf16)?;
        let (dim, rows, n_layer, out_dim) = (hp.dim, n + CLASS_ROWS, hp.n_layer, hp.out_dim);
        chain.gemm.enqueue_f32(
            stream,
            FloatGemmArgs {
                a: &s.patches,
                b: &chain.w.patch_w,
                m: n,
                n: dim,
                k: k_patch,
                c: &mut s.xb,
            },
        )?;
        tap_f32(stream, taps, "patch_embd", &s.xb, n, dim)?;
        chain.pos.enqueue(
            stream,
            &chain.w.pos,
            (POS_SIDE, dim),
            (n_h, n_w),
            &mut s.pos,
        )?;
        tap(stream, taps, "pos", &s.pos, n, dim)?;
        chain.ops.embed_rows(
            stream,
            (&s.xb, &s.pos),
            (&chain.w.cls, &chain.w.cls_pos),
            (n, dim),
            &mut s.xa,
        )?;
        tap_f32(stream, taps, "embeddings", &s.xa, rows, dim)?;
        chain.ln.enqueue(
            stream,
            &s.xa,
            (&chain.w.pre_ln.0, &chain.w.pre_ln.1),
            hp.eps,
            rows,
            NormOut::F32(&mut s.xb),
        )?;
        tap_f32(stream, taps, "pre_ln", &s.xb, rows, dim)?;
        let mut launches = 4;
        for b in 0..n_layer {
            launches += chain.block(stream, b, rows, s, taps)?;
        }
        let (n_rows, tail) = chain.tail(stream, rows, s, taps)?;
        Ok(Encoded {
            rows: DeviceTensor::window_of(&s.proj, 0, n_rows, out_dim)?,
            launches: launches + tail,
        })
    }
}

impl Chain {
    /// Block `b` of the chain on the first `rows` rows of the stream in `s.xb`, its output back in
    /// `s.xb`; returns the launches.
    fn block(
        &mut self,
        stream: &CudaStream,
        b: usize,
        rows: usize,
        s: &mut Scratch,
        taps: &mut dyn TapSink,
    ) -> Result<usize, GpuError> {
        let hp = &self.hp;
        let bw = &self.w.blocks[b];
        let (dim, heads, ff) = (hp.dim, hp.n_head, hp.ff);
        let lay = QkvLayout {
            row_width: 3 * dim,
            q0: 0,
            k0: dim,
            v0: 2 * dim,
            n_heads: heads,
        };
        let name = |op: &str| format!("blk{b}.{op}");
        self.ln.enqueue(
            stream,
            &s.xb,
            (&bw.ln1.0, &bw.ln1.1),
            hp.eps,
            rows,
            NormOut::Bf16(&mut s.h),
        )?;
        tap(stream, taps, &name("norm1"), &s.h, rows, dim)?;
        self.gemm.enqueue(
            stream,
            GemmArgs {
                a: &s.h,
                b: &bw.qkv_w,
                bias: Some(&bw.qkv_b),
                epilogue: Epilogue::None,
                resid: None,
                m: rows,
                n: 3 * dim,
                k: dim,
                c: &mut s.qkv,
            },
        )?;
        tap(stream, taps, &name("wqkv"), &s.qkv, rows, 3 * dim)?;
        self.rope.enqueue(
            stream,
            RopeArgs {
                cs: &s.cs,
                n: rows,
                row_width: lay.row_width,
                q0: lay.q0,
                k0: lay.k0,
                n_heads: heads,
                x: &mut s.qkv,
            },
        )?;
        tap(stream, taps, &name("qkv"), &s.qkv, rows, 3 * dim)?;
        self.attn.enqueue(
            stream,
            AttnArgs {
                qkv: &s.qkv,
                layout: lay,
                n: rows,
                scale: 1.0 / (HEAD_DIM as f32).sqrt(),
                out_width: dim,
                out: &mut s.att,
            },
        )?;
        tap(stream, taps, &name("sdpa"), &s.att, rows, dim)?;
        self.gemm.enqueue_scaled(
            stream,
            ScaledArgs {
                a: &s.att,
                b: &bw.o_w,
                bias: &bw.o_b,
                scale: &bw.ls1,
                resid: &s.xb,
                m: rows,
                n: dim,
                k: dim,
                c: &mut s.xa,
            },
        )?;
        tap_f32(stream, taps, &name("resid1"), &s.xa, rows, dim)?;
        self.ln.enqueue(
            stream,
            &s.xa,
            (&bw.ln2.0, &bw.ln2.1),
            hp.eps,
            rows,
            NormOut::Bf16(&mut s.h),
        )?;
        tap(stream, taps, &name("norm2"), &s.h, rows, dim)?;
        side(
            &self.gemm,
            stream,
            taps,
            &name("up"),
            (&s.h, &bw.up_w, Some(&bw.up_b)),
            (rows, ff, dim),
            &mut s.up,
        )?;
        self.gemm.enqueue(
            stream,
            GemmArgs {
                a: &s.h,
                b: &bw.up_w,
                bias: Some(&bw.up_b),
                epilogue: Epilogue::Gelu,
                resid: None,
                m: rows,
                n: ff,
                k: dim,
                c: &mut s.up,
            },
        )?;
        tap(stream, taps, &name("act"), &s.up, rows, ff)?;
        self.gemm.enqueue_scaled(
            stream,
            ScaledArgs {
                a: &s.up,
                b: &bw.down_w,
                bias: &bw.down_b,
                scale: &bw.ls2,
                resid: &s.xa,
                m: rows,
                n: dim,
                k: ff,
                c: &mut s.xb,
            },
        )?;
        tap_f32(stream, taps, &format!("layer_out-{b}"), &s.xb, rows, dim)?;
        Ok(8)
    }

    /// The merger on the stream in `s.xb` (`rows` rows, the class row first): the patch rows
    /// narrowed into `s.h`, re-read as rows of `merge²·dim` values, the first linear with its GELU
    /// into `s.hid`, the second into `s.proj`. Returns the rows the text model reads (one a merged
    /// token) and the launches.
    fn tail(
        &self,
        stream: &CudaStream,
        rows: usize,
        s: &mut Scratch,
        taps: &mut dyn TapSink,
    ) -> Result<(usize, usize), GpuError> {
        let hp = &self.hp;
        let (dim, out, merged) = (hp.dim, hp.out_dim, hp.merged());
        let n = rows - CLASS_ROWS;
        let n_tok = n / (hp.merge * hp.merge);
        self.ops
            .narrow(stream, &s.xb, CLASS_ROWS * dim, n * dim, &mut s.h)?;
        tap(stream, taps, "merger.in", &s.h, n, dim)?;
        side(
            &self.gemm,
            stream,
            taps,
            "mm1.pre",
            (&s.h, &self.w.mm1_w, None),
            (n_tok, merged, merged),
            &mut s.hid,
        )?;
        self.gemm.enqueue(
            stream,
            GemmArgs {
                a: &s.h,
                b: &self.w.mm1_w,
                bias: None,
                epilogue: Epilogue::Gelu,
                resid: None,
                m: n_tok,
                n: merged,
                k: merged,
                c: &mut s.hid,
            },
        )?;
        tap(stream, taps, "mm1", &s.hid, n_tok, merged)?;
        self.gemm.enqueue(
            stream,
            GemmArgs {
                a: &s.hid,
                b: &self.w.mm2_w,
                bias: None,
                epilogue: Epilogue::None,
                resid: None,
                m: n_tok,
                n: out,
                k: merged,
                c: &mut s.proj,
            },
        )?;
        tap(stream, taps, "projected", &s.proj, n_tok, out)?;
        Ok((n_tok, 3))
    }
}

#[cfg(test)]
mod tests {
    use super::{HEAD_DIM, rope_rows, rope_vec};
    use crate::rope2d::adjacent_source;

    /// Each head's rows (and biases) move inside the head by the card's RoPE order, whole rows at
    /// a time; the values' rows stay.
    #[test]
    fn the_rope_rows_are_each_heads_rows_in_the_cards_order() {
        let dim = 2 * HEAD_DIM;
        let m: Vec<u16> = (0..dim * dim).map(|i| (i / dim) as u16).collect();
        let p = rope_rows(&m, dim);
        let v: Vec<f32> = (0..dim).map(|i| i as f32).collect();
        let pv = rope_vec(&v);
        for o in 0..dim {
            let want = (o / HEAD_DIM) * HEAD_DIM + adjacent_source(o % HEAD_DIM);
            assert!(
                p[o * dim..(o + 1) * dim]
                    .iter()
                    .all(|&x| usize::from(x) == want),
                "row {o}"
            );
            assert_eq!(pv[o], want as f32, "bias {o}");
        }
    }
}
