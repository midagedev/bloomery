//! The Inkling 2 tower's chain: the order of the launches of one encode, over the buffers of
//! [`Scratch`] and the weights of [`Weights`] (the module's table). The launches go through the
//! Qwen3-VL tower's [`Recorder`] (one command buffer across them, ended at a tap), its GEMM and
//! bias launches and its tap sink.

use bloomery_device::{Buffer, Device, Elems};
use vision::Patches;
use vision::arch::inkling2v::{CLASS_ROWS, Hparams, POS_SIDE, rope};

use crate::device::MetalDevice;
use crate::kernels::vit::{
    VitGeluParams, VitNormF32Params, VitNormParams, VitPosParams, VitRopeParams, VitScaledParams,
};
use crate::kernels::{DenseGemmParams, GemmMode, GemmX};
use crate::vision::chain::{Gemm, Recorder, TowerKernels, bias, encoded, gemm};
use crate::vision::{Encoded, LAYER_TOWER, TapSink, TowerError};

use super::load::{Weights, k_padded};
use super::scratch::Scratch;

/// The launches before the first block: the position rows, the patch GEMM, the front norm.
pub(crate) const LAUNCHES_HEAD: usize = 3;

/// The launches of one block: two norms, four GEMMs, two bias adds, the rope, the attention, the
/// GELU and two scaled residuals.
pub(crate) const LAUNCHES_BLOCK: usize = 13;

/// The launches after the last block: the projector's two GEMMs and its GELU.
pub(crate) const LAUNCHES_TAIL: usize = 3;

/// The projector's fault layer: past every block's, as the Qwen3-VL tower's merger.
const LAYER_MERGER: u32 = crate::vision::chain::LAYER_MERGER;

/// The weights and the pipelines the chain launches, and what the hyperparameters fix.
pub(crate) struct Chain {
    hp: Hparams,
    k: TowerKernels,
    w: Weights,
}

impl Chain {
    /// The chain of uploaded `w`: its pipelines from the device's library, the attention's of
    /// heads of 64.
    pub(crate) fn new(device: &MetalDevice, hp: Hparams, w: Weights) -> Result<Self, TowerError> {
        Ok(Self {
            k: TowerKernels::with_head(device.library(), rope::HEAD_DIM)?,
            hp,
            w,
        })
    }

    /// Encode one image: its patches, table and class row written, the chain, the fault word
    /// read. See [`super::Encoder::encode`].
    pub(crate) fn encode<'a>(
        &self,
        device: &MetalDevice,
        s: &'a mut Scratch,
        patches: &Patches,
        taps: &mut dyn TapSink,
    ) -> Result<Encoded<'a>, TowerError> {
        let hp = &self.hp;
        let grid = (patches.n_vit_h, patches.n_vit_w);
        let k_patch = 3 * hp.patch * hp.patch;
        if patches.patch_len != k_patch {
            return Err(TowerError::shape(
                "Inkling 2 tower encode",
                format!(
                    "patches of {} values; the tower takes {k_patch} (3 channels of {}x{} pixels, one frame)",
                    patches.patch_len, hp.patch, hp.patch
                ),
            ));
        }
        let n = s.start(hp, grid, &self.w.cls, &patches.bf16)?;
        let stream = device.stream();
        let mut rec = Recorder::new(device, stream, device.fault_word());
        self.head(&mut rec, s, taps, grid, n)?;
        for b in 0..hp.n_layer {
            self.block(&mut rec, s, taps, b, n + CLASS_ROWS)?;
        }
        let tokens = self.tail(&mut rec, s, taps, n)?;
        let (dispatches, buffers, stamps) = rec.finish()?;
        if let Some(fault) = bloomery_device::FaultWord::read(device.fault_word(), stream)? {
            return Err(TowerError::Fault(fault));
        }
        let rows = s.rows.window(Elems(0), Elems(tokens * hp.out_dim))?;
        encoded(rows, tokens, dispatches, buffers, stamps, hp.out_dim)
    }

    /// The patch GEMM of the `n` patches: into the front rows from row 1 (`Residual`, onto the
    /// position rows), or into the stream's first `n` rows (`Store`, the tap without them).
    fn patch_gemm(
        &self,
        rec: &mut Recorder<'_>,
        s: &mut Scratch,
        n: usize,
        mode: GemmMode,
    ) -> Result<(), TowerError> {
        let (dim, kp) = (self.hp.dim, k_padded(&self.hp));
        let (dense, patch_w, fault) = (&self.k.gemm, &self.w.patch_w, rec.fault);
        rec.launch(|encoder| {
            dense.launch(
                encoder,
                DenseGemmParams {
                    rows: dim,
                    cols: kp,
                    acts: n,
                    weights: patch_w.whole()?.cast::<u8>()?,
                    x: GemmX::F32 {
                        x: s.patches.window(Elems(0), Elems(n * kp))?,
                        stride: kp,
                    },
                    y: match mode {
                        GemmMode::Store => s.stream.window_mut(Elems(0), Elems(n * dim))?,
                        GemmMode::Residual => {
                            s.wide.window_mut(Elems(CLASS_ROWS * dim), Elems(n * dim))?
                        }
                    },
                    y_stride: dim,
                    mode,
                    fault,
                    layer: LAYER_TOWER,
                },
            )
        })
    }

    /// The chain before the first block: the position rows under the class row (written by
    /// [`Scratch::start`]), the patch GEMM accumulating onto them, the front norm into the
    /// stream.
    fn head(
        &self,
        rec: &mut Recorder<'_>,
        s: &mut Scratch,
        taps: &mut dyn TapSink,
        grid: (usize, usize),
        n: usize,
    ) -> Result<(), TowerError> {
        let (hp, w, k) = (&self.hp, &self.w, &self.k);
        let (dim, r) = (hp.dim, n + CLASS_ROWS);
        rec.launch(|encoder| {
            k.vit.positions_half(
                encoder,
                VitPosParams {
                    side: POS_SIDE,
                    dim,
                    n_y: grid.0,
                    n_x: grid.1,
                    table: w.pos.whole()?,
                    y: s.wide.window_mut(Elems(CLASS_ROWS * dim), Elems(n * dim))?,
                    y_stride: dim,
                    round_bf16: false,
                },
            )
        })?;
        rec.tap32_at(s, taps, "pos", |s| &s.wide, CLASS_ROWS, n, dim)?;
        // The patch embedding without the position rows, for a tap: a storing launch into the
        // stream, which the front norm writes after.
        if taps.wants("patch_embd") {
            self.patch_gemm(rec, s, n, GemmMode::Store)?;
            rec.tap32(s, taps, "patch_embd", |s| &s.stream, n, dim)?;
        }
        self.patch_gemm(rec, s, n, GemmMode::Residual)?;
        rec.tap32(s, taps, "embeddings", |s| &s.wide, r, dim)?;
        rec.launch(|encoder| {
            k.vit.layer_norm_f32(
                encoder,
                VitNormF32Params {
                    rows: r,
                    dim,
                    x: s.wide.window(Elems(0), Elems(r * dim))?,
                    x_stride: dim,
                    gain: w.pre_ln[0].whole()?,
                    bias: w.pre_ln[1].whole()?,
                    eps: hp.eps,
                    y: s.stream.window_mut(Elems(0), Elems(r * dim))?,
                    y_stride: dim,
                },
            )
        })?;
        rec.tap32(s, taps, "pre_ln", |s| &s.stream, r, dim)?;
        Ok(())
    }

    /// Block `b` of the chain on the stream's first `r` rows, in place.
    fn block(
        &self,
        rec: &mut Recorder<'_>,
        s: &mut Scratch,
        taps: &mut dyn TapSink,
        b: usize,
        r: usize,
    ) -> Result<(), TowerError> {
        let (hp, k) = (&self.hp, &self.k);
        let bw = &self.w.blocks[b];
        let (dim, ff) = (hp.dim, hp.ff);
        let (layer, fault) = (LAYER_TOWER + 1 + b as u32, rec.fault);
        let name = |op: &str| format!("blk{b}.{op}");

        rec.launch(|encoder| {
            k.vit.layer_norm(
                encoder,
                VitNormParams {
                    rows: r,
                    dim,
                    x: s.stream.window(Elems(0), Elems(r * dim))?,
                    x_stride: dim,
                    gain: bw.ln1[0].whole()?,
                    bias: bw.ln1[1].whole()?,
                    eps: hp.eps,
                    y: s.h.window_mut(Elems(0), Elems(r * dim))?,
                    y_stride: dim,
                    fault,
                    layer,
                },
            )
        })?;
        rec.tap16(s, taps, &name("norm1"), |s| &s.h, r, dim)?;
        gemm(
            &k.gemm,
            rec,
            Gemm {
                x: &s.h,
                x_at: 0,
                x_stride: dim,
                w: &bw.qkv_w,
                rows: 3 * dim,
                cols: dim,
                acts: r,
                y: &mut s.wide,
                y_at: 0,
                y_stride: 3 * dim,
                mode: GemmMode::Store,
                layer,
            },
        )?;
        bias(k, rec, &mut s.wide, 0, 3 * dim, &bw.qkv_b, r, 3 * dim)?;
        rec.tap32(s, taps, &name("qkv"), |s| &s.wide, r, 3 * dim)?;
        rec.launch(|encoder| {
            k.vit.rope_convert_h64(
                encoder,
                VitRopeParams {
                    n: r,
                    heads: hp.n_head,
                    x: s.wide.window(Elems(0), Elems(r * 3 * dim))?,
                    x_stride: 3 * dim,
                    cs: s.cs.window(Elems(0), Elems(r * 2 * rope::PAIRS))?,
                    y: s.qkv.window_mut(Elems(0), Elems(r * 3 * dim))?,
                    y_stride: 3 * dim,
                    fault,
                    layer,
                },
            )
        })?;
        let q_len = (r - 1) * 3 * dim + dim;
        let scale = 1.0 / (rope::HEAD_DIM as f32).sqrt();
        rec.launch(|encoder| {
            k.attn.launch(
                encoder,
                crate::kernels::vit_attn::VitAttnParams {
                    heads: hp.n_head,
                    n: r,
                    q: s.qkv.window(Elems(0), Elems(q_len))?,
                    k: s.qkv.window(Elems(dim), Elems(q_len))?,
                    v: s.qkv.window(Elems(2 * dim), Elems(q_len))?,
                    stride: 3 * dim,
                    out: s.att.window_mut(Elems(0), Elems(r * dim))?,
                    out_stride: dim,
                    scale,
                },
            )
        })?;
        rec.tap16(s, taps, &name("sdpa"), |s| &s.att, r, dim)?;
        // The output projection, then the branch closed onto the stream: `x += ls1 ⊙ (t + b)`.
        gemm(
            &k.gemm,
            rec,
            Gemm {
                x: &s.att,
                x_at: 0,
                x_stride: dim,
                w: &bw.o_w,
                rows: dim,
                cols: dim,
                acts: r,
                y: &mut s.wide,
                y_at: 0,
                y_stride: dim,
                mode: GemmMode::Store,
                layer,
            },
        )?;
        self.scaled(rec, s, &bw.o_b, &bw.ls1, r)?;
        rec.tap32(s, taps, &name("resid1"), |s| &s.stream, r, dim)?;
        rec.launch(|encoder| {
            k.vit.layer_norm(
                encoder,
                VitNormParams {
                    rows: r,
                    dim,
                    x: s.stream.window(Elems(0), Elems(r * dim))?,
                    x_stride: dim,
                    gain: bw.ln2[0].whole()?,
                    bias: bw.ln2[1].whole()?,
                    eps: hp.eps,
                    y: s.h.window_mut(Elems(0), Elems(r * dim))?,
                    y_stride: dim,
                    fault,
                    layer,
                },
            )
        })?;
        rec.tap16(s, taps, &name("norm2"), |s| &s.h, r, dim)?;
        gemm(
            &k.gemm,
            rec,
            Gemm {
                x: &s.h,
                x_at: 0,
                x_stride: dim,
                w: &bw.up_w,
                rows: ff,
                cols: dim,
                acts: r,
                y: &mut s.wide,
                y_at: 0,
                y_stride: ff,
                mode: GemmMode::Store,
                layer,
            },
        )?;
        bias(k, rec, &mut s.wide, 0, ff, &bw.up_b, r, ff)?;
        rec.tap32(s, taps, &name("up"), |s| &s.wide, r, ff)?;
        rec.launch(|encoder| {
            k.vit.gelu_erf(
                encoder,
                VitGeluParams {
                    rows: r,
                    cols: ff,
                    x: s.wide.window(Elems(0), Elems(r * ff))?,
                    x_stride: ff,
                    y: s.up.window_mut(Elems(0), Elems(r * ff))?,
                    y_stride: ff,
                    fault,
                    layer,
                },
            )
        })?;
        rec.tap16(s, taps, &name("act"), |s| &s.up, r, ff)?;
        gemm(
            &k.gemm,
            rec,
            Gemm {
                x: &s.up,
                x_at: 0,
                x_stride: ff,
                w: &bw.down_w,
                rows: dim,
                cols: ff,
                acts: r,
                y: &mut s.wide,
                y_at: 0,
                y_stride: dim,
                mode: GemmMode::Store,
                layer,
            },
        )?;
        self.scaled(rec, s, &bw.down_b, &bw.ls2, r)?;
        rec.tap32(s, taps, &format!("layer_out-{b}"), |s| &s.stream, r, dim)?;
        Ok(())
    }

    /// A branch's GEMM output (the first `r` rows of `wide`, `dim` a row) closed onto the
    /// stream: `stream += scale ⊙ (wide + bias)`.
    fn scaled(
        &self,
        rec: &mut Recorder<'_>,
        s: &mut Scratch,
        b: &crate::buffer::MetalBuffer<f32>,
        scale: &crate::buffer::MetalBuffer<f32>,
        r: usize,
    ) -> Result<(), TowerError> {
        let (k, dim) = (&self.k, self.hp.dim);
        rec.launch(|encoder| {
            k.vit.scaled_residual(
                encoder,
                VitScaledParams {
                    rows: r,
                    cols: dim,
                    t: s.wide.window(Elems(0), Elems(r * dim))?,
                    t_stride: dim,
                    bias: b.whole()?,
                    scale: scale.whole()?,
                    x: s.stream.window_mut(Elems(0), Elems(r * dim))?,
                    x_stride: dim,
                },
            )
        })
    }

    /// The projector on the stream's `n` patch rows (the class row skipped): re-read as rows of
    /// `merge²·dim` f32 values, the first linear (its staging casts them to f16) and its exact
    /// GELU, the second into the rows; returns the merged tokens.
    fn tail(
        &self,
        rec: &mut Recorder<'_>,
        s: &mut Scratch,
        taps: &mut dyn TapSink,
        n: usize,
    ) -> Result<usize, TowerError> {
        let (hp, w, k) = (&self.hp, &self.w, &self.k);
        let (dim, merged, out) = (hp.dim, hp.merged(), hp.out_dim);
        let n_tok = n / (hp.merge * hp.merge);
        let fault = rec.fault;
        let dense = &k.gemm;
        rec.launch(|encoder| {
            dense.launch(
                encoder,
                DenseGemmParams {
                    rows: merged,
                    cols: merged,
                    acts: n_tok,
                    weights: w.mm1_w.whole()?.cast::<u8>()?,
                    x: GemmX::F32 {
                        x: s.stream
                            .window(Elems(CLASS_ROWS * dim), Elems(n_tok * merged))?,
                        stride: merged,
                    },
                    y: s.hidden.window_mut(Elems(0), Elems(n_tok * merged))?,
                    y_stride: merged,
                    mode: GemmMode::Store,
                    fault,
                    layer: LAYER_MERGER,
                },
            )
        })?;
        rec.tap32(s, taps, "mm1.pre", |s| &s.hidden, n_tok, merged)?;
        rec.launch(|encoder| {
            k.vit.gelu_erf(
                encoder,
                VitGeluParams {
                    rows: n_tok,
                    cols: merged,
                    x: s.hidden.window(Elems(0), Elems(n_tok * merged))?,
                    x_stride: merged,
                    y: s.hidden16.window_mut(Elems(0), Elems(n_tok * merged))?,
                    y_stride: merged,
                    fault,
                    layer: LAYER_MERGER,
                },
            )
        })?;
        rec.tap16(s, taps, "mm1", |s| &s.hidden16, n_tok, merged)?;
        gemm(
            dense,
            rec,
            Gemm {
                x: &s.hidden16,
                x_at: 0,
                x_stride: merged,
                w: &w.mm2_w,
                rows: out,
                cols: merged,
                acts: n_tok,
                y: &mut s.rows,
                y_at: 0,
                y_stride: out,
                mode: GemmMode::Store,
                layer: LAYER_MERGER,
            },
        )?;
        rec.tap32(s, taps, "projected", |s| &s.rows, n_tok, out)?;
        Ok(n_tok)
    }
}
