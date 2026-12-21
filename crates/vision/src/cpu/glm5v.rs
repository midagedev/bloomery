//! Pure-Rust CPU tower for `glm5v` (GLM-5.3-Flash).

use gguf::Gguf;

use crate::arch::glm5v::card::{self, ScratchLens};
use crate::arch::glm5v::rules::reorder_merger_weight;
use crate::arch::glm5v::{
    Hparams, MERGER_FF, MERGER_NORM_EPS, ROPE_THETA, TEMPORAL_FRAMES, names, tensors,
};
use crate::cpu::HostTower;
use crate::cpu::ops::{
    Epilogue, attn_noncausal_bf16, gelu_erf_inplace, gemm_bf16, head_rms_norm_bf16,
    layer_norm_bf16, merge_order, read_bf16_narrowed, read_f32, rms_norm_bf16, rope2d_inplace,
    silu_mul_bf16,
};
use crate::{Patches, VisionError};

const HEAD_DIM: usize = 64;
const PAIRS: usize = HEAD_DIM / 2;

fn ggml_rope_table(n_h: usize, n_w: usize, merge: usize) -> Vec<f32> {
    let theta_scale = f64::from(ROPE_THETA).powf(f64::from(-2.0f32 / PAIRS as f32)) as f32;
    let mut cs = Vec::with_capacity(n_h * n_w * 2 * PAIRS);
    for (h, w) in merge_order(n_h, n_w, merge) {
        for pos in [h, w] {
            let mut angle = pos as f32;
            for _ in 0..PAIRS / 2 {
                cs.push(f64::from(angle).cos() as f32);
                cs.push(f64::from(angle).sin() as f32);
                angle *= theta_scale;
            }
        }
    }
    cs
}

struct BlockWeights {
    ln1: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    qkv_w: Vec<u16>,
    qkv_b: Vec<f32>,
    o_w: Vec<u16>,
    o_b: Vec<f32>,
    ln2: Vec<f32>,
    gu_w: Vec<u16>,
    gu_b: Vec<f32>,
    down_w: Vec<u16>,
    down_b: Vec<f32>,
}

struct Weights {
    patch_w: Vec<u16>,
    patch_b: Vec<f32>,
    blocks: Vec<BlockWeights>,
    post_ln: Vec<f32>,
    conv_w: Vec<u16>,
    conv_b: Vec<f32>,
    fc_w: Vec<u16>,
    post_norm: (Vec<f32>, Vec<f32>),
    mgu_w: Vec<u16>,
    mdown_w: Vec<u16>,
}

impl Weights {
    fn bytes(&self) -> u64 {
        let blocks: usize = self
            .blocks
            .iter()
            .map(|b| {
                2 * (b.qkv_w.len() + b.o_w.len() + b.gu_w.len() + b.down_w.len())
                    + 4 * (b.ln1.len()
                        + b.q_norm.len()
                        + b.k_norm.len()
                        + b.qkv_b.len()
                        + b.o_b.len()
                        + b.ln2.len()
                        + b.gu_b.len()
                        + b.down_b.len())
            })
            .sum();
        (blocks
            + 2 * (self.patch_w.len()
                + self.conv_w.len()
                + self.fc_w.len()
                + self.mgu_w.len()
                + self.mdown_w.len())
            + 4 * (self.patch_b.len()
                + self.post_ln.len()
                + self.conv_b.len()
                + self.post_norm.0.len()
                + self.post_norm.1.len())) as u64
    }
}

#[derive(Default)]
struct Scratch {
    xa: Vec<u16>,
    xb: Vec<u16>,
    h: Vec<u16>,
    qkv: Vec<u16>,
    att: Vec<u16>,
    gu: Vec<u16>,
    act: Vec<u16>,
    conv: Vec<u16>,
    fc: Vec<u16>,
    mgu: Vec<u16>,
    mact: Vec<u16>,
    a_f32: Vec<f32>,
    attn_f32: Vec<f32>,
}

/// CPU `glm5v` vision tower.
pub struct Encoder {
    hp: Hparams,
    w: Weights,
    lens: ScratchLens,
    weight_bytes: u64,
    scratch_bytes: u64,
    s: Scratch,
}

impl Encoder {
    /// Load every weight of a `glm5v` mmproj file into host RAM.
    pub fn load(file: &Gguf, max_tokens: usize) -> Result<Self, VisionError> {
        let hp = Hparams::read(file)?;
        tensors::check(
            &hp,
            file.iter_tensors()
                .map(|t| (t.name.as_str(), t.dims.as_slice(), t.ty)),
        )?;
        if hp.dim / hp.n_head != HEAD_DIM || max_tokens == 0 {
            return Err(VisionError::Metadata {
                key: "glm5v".into(),
                detail: format!(
                    "heads of {} values, max_tokens {max_tokens}; the CPU tower runs heads of {HEAD_DIM} and at least one token",
                    hp.dim / hp.n_head
                ),
            });
        }
        let fused = |gate: String, up: String| -> Result<Vec<u16>, VisionError> {
            let mut v = read_bf16_narrowed(file, &gate)?;
            v.extend(read_bf16_narrowed(file, &up)?);
            Ok(v)
        };
        let mut blocks = Vec::with_capacity(hp.n_layer);
        for b in 0..hp.n_layer {
            let mut gu_b = read_f32(file, &names::ffn_gate_bias(b))?;
            gu_b.extend(read_f32(file, &names::ffn_up_bias(b))?);
            blocks.push(BlockWeights {
                ln1: read_f32(file, &names::ln1_weight(b))?,
                q_norm: read_f32(file, &names::attn_q_norm_weight(b))?,
                k_norm: read_f32(file, &names::attn_k_norm_weight(b))?,
                qkv_w: read_bf16_narrowed(file, &names::attn_qkv_weight(b))?,
                qkv_b: read_f32(file, &names::attn_qkv_bias(b))?,
                o_w: read_bf16_narrowed(file, &names::attn_out_weight(b))?,
                o_b: read_f32(file, &names::attn_out_bias(b))?,
                ln2: read_f32(file, &names::ln2_weight(b))?,
                gu_w: fused(names::ffn_gate_weight(b), names::ffn_up_weight(b))?,
                gu_b,
                down_w: read_bf16_narrowed(file, &names::ffn_down_weight(b))?,
                down_b: read_f32(file, &names::ffn_down_bias(b))?,
            });
        }
        let first = read_bf16_narrowed(file, &names::patch_embd_weight())?;
        let second = read_bf16_narrowed(file, &names::patch_embd_weight_second_frame())?;
        let k_half = 3 * hp.patch * hp.patch;
        let patch_w: Vec<u16> = first
            .chunks_exact(k_half)
            .zip(second.chunks_exact(k_half))
            .flat_map(|(a, b)| a.iter().chain(b).copied())
            .collect();
        let conv_w = reorder_merger_weight(
            &read_bf16_narrowed(file, &names::patch_merger_weight())?,
            hp.dim,
            hp.merge,
            hp.out_dim,
        );
        let w = Weights {
            patch_w,
            patch_b: read_f32(file, &names::patch_embd_bias())?,
            blocks,
            post_ln: read_f32(file, &names::post_ln_weight())?,
            conv_w,
            conv_b: read_f32(file, &names::patch_merger_bias())?,
            fc_w: read_bf16_narrowed(file, &names::fc_weight())?,
            post_norm: (
                read_f32(file, &names::post_norm_weight())?,
                read_f32(file, &names::post_norm_bias())?,
            ),
            mgu_w: fused(names::mm_gate_weight(), names::mm_up_weight())?,
            mdown_w: read_bf16_narrowed(file, &names::mm_down_weight())?,
        };
        let weight_bytes = w.bytes();
        let figure = card::weights(&hp);
        if weight_bytes != figure {
            return Err(VisionError::Metadata {
                key: "glm5v".into(),
                detail: format!(
                    "loaded {weight_bytes} B of weights; card::weights expects {figure} B"
                ),
            });
        }
        let lens = ScratchLens::of(&hp, max_tokens);
        let scratch_bytes = lens.bytes();
        Ok(Self {
            hp,
            w,
            lens,
            weight_bytes,
            scratch_bytes,
            s: Scratch::default(),
        })
    }

    /// Encode one image's patches into `n_tok * out_dim` bf16 values.
    pub fn encode(&mut self, patches: &Patches) -> Result<Vec<u16>, VisionError> {
        let hp = &self.hp;
        let (n_h, n_w) = (patches.n_vit_h, patches.n_vit_w);
        let n = n_h * n_w;
        let k_patch = TEMPORAL_FRAMES * 3 * hp.patch * hp.patch;
        if n == 0 || patches.patch_len != k_patch || patches.bf16.len() != n * k_patch {
            return Err(VisionError::Size {
                width: n_w,
                height: n_h,
                detail: format!(
                    "patches of {} values ({} in all); glm5v takes {k_patch} per patch",
                    patches.patch_len,
                    patches.bf16.len()
                ),
            });
        }
        if !n_h.is_multiple_of(hp.merge) || !n_w.is_multiple_of(hp.merge) {
            return Err(VisionError::Size {
                width: n_w,
                height: n_h,
                detail: format!("grid is not whole {}x{} merge groups", hp.merge, hp.merge),
            });
        }
        if n > self.lens.max_patches {
            return Err(VisionError::Limits {
                detail: format!(
                    "a {n_h}x{n_w} grid ({n} patches) exceeds the tower's limit of {} tokens",
                    self.lens.max_tokens
                ),
            });
        }

        let (dim, ff, out) = (hp.dim, hp.ff, hp.out_dim);
        let merged = dim * hp.merge * hp.merge;
        let n_tok = n / (hp.merge * hp.merge);
        let cs = ggml_rope_table(n_h, n_w, hp.merge);

        let s = &mut self.s;
        s.xa.resize(n * dim, 0);
        s.xb.resize(n * dim, 0);
        s.h.resize(n * dim, 0);
        s.qkv.resize(n * 3 * dim, 0);
        s.att.resize(n * dim, 0);
        s.gu.resize(n * 2 * ff, 0);
        s.act.resize(n * ff, 0);
        s.conv.resize(n_tok * out, 0);
        s.fc.resize(n_tok * out, 0);
        s.mgu.resize(n_tok * 2 * MERGER_FF, 0);
        s.mact.resize(n_tok * MERGER_FF, 0);

        gemm_bf16(
            &patches.bf16,
            &self.w.patch_w,
            Some(&self.w.patch_b),
            None,
            Epilogue::None,
            (n, dim, k_patch),
            &mut s.xa,
            &mut s.a_f32,
        );

        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        for bw in &self.w.blocks {
            rms_norm_bf16(&s.xa, &bw.ln1, hp.eps, n, dim, &mut s.h);
            gemm_bf16(
                &s.h,
                &bw.qkv_w,
                Some(&bw.qkv_b),
                None,
                Epilogue::None,
                (n, 3 * dim, dim),
                &mut s.qkv,
                &mut s.a_f32,
            );
            head_rms_norm_bf16(
                &mut s.qkv,
                &bw.q_norm,
                hp.eps,
                n,
                3 * dim,
                0,
                hp.n_head,
                HEAD_DIM,
            );
            head_rms_norm_bf16(
                &mut s.qkv,
                &bw.k_norm,
                hp.eps,
                n,
                3 * dim,
                dim,
                hp.n_head,
                HEAD_DIM,
            );
            rope2d_inplace(&mut s.qkv, &cs, n, 3 * dim, 0, dim, hp.n_head, HEAD_DIM);
            attn_noncausal_bf16(
                &s.qkv,
                n,
                3 * dim,
                0,
                dim,
                2 * dim,
                hp.n_head,
                HEAD_DIM,
                scale,
                &mut s.att,
                &mut s.attn_f32,
            );
            gemm_bf16(
                &s.att,
                &bw.o_w,
                Some(&bw.o_b),
                Some(&s.xa),
                Epilogue::Residual,
                (n, dim, dim),
                &mut s.xb,
                &mut s.a_f32,
            );
            rms_norm_bf16(&s.xb, &bw.ln2, hp.eps, n, dim, &mut s.h);
            gemm_bf16(
                &s.h,
                &bw.gu_w,
                Some(&bw.gu_b),
                None,
                Epilogue::None,
                (n, 2 * ff, dim),
                &mut s.gu,
                &mut s.a_f32,
            );
            silu_mul_bf16(&s.gu, ff, n, Some(hp.swiglu_clamp), &mut s.act);
            gemm_bf16(
                &s.act,
                &bw.down_w,
                Some(&bw.down_b),
                Some(&s.xb),
                Epilogue::Residual,
                (n, dim, ff),
                &mut s.xa,
                &mut s.a_f32,
            );
        }

        rms_norm_bf16(&s.xa, &self.w.post_ln, hp.eps, n, dim, &mut s.h);
        gemm_bf16(
            &s.h,
            &self.w.conv_w,
            Some(&self.w.conv_b),
            None,
            Epilogue::None,
            (n_tok, out, merged),
            &mut s.conv,
            &mut s.a_f32,
        );
        gemm_bf16(
            &s.conv,
            &self.w.fc_w,
            None,
            None,
            Epilogue::None,
            (n_tok, out, out),
            &mut s.fc,
            &mut s.a_f32,
        );
        layer_norm_bf16(
            &s.fc,
            &self.w.post_norm.0,
            &self.w.post_norm.1,
            MERGER_NORM_EPS,
            n_tok,
            out,
            &mut s.conv,
        );
        gelu_erf_inplace(&mut s.conv, n_tok * out);
        gemm_bf16(
            &s.conv,
            &self.w.mgu_w,
            None,
            None,
            Epilogue::None,
            (n_tok, 2 * MERGER_FF, out),
            &mut s.mgu,
            &mut s.a_f32,
        );
        silu_mul_bf16(&s.mgu, MERGER_FF, n_tok, Some(hp.swiglu_clamp), &mut s.mact);
        let mut rows = vec![0u16; n_tok * out];
        gemm_bf16(
            &s.mact,
            &self.w.mdown_w,
            None,
            None,
            Epilogue::None,
            (n_tok, out, MERGER_FF),
            &mut rows,
            &mut s.a_f32,
        );
        Ok(rows)
    }
}

impl HostTower for Encoder {
    fn encode(&mut self, patches: &Patches) -> Result<Vec<u16>, VisionError> {
        Encoder::encode(self, patches)
    }
    fn out_dim(&self) -> usize {
        self.hp.out_dim
    }
    fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }
    fn scratch_bytes(&self) -> u64 {
        self.scratch_bytes
    }
}
