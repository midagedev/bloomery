//! Pure-Rust CPU tower for `qwen3vl_merger` (Qwen3.6, Qwen3.8, Qwen4, Clef-Flash).

use gguf::Gguf;

use crate::arch::qwen3vl::{Hparams, TEMPORAL_FRAMES, TokenLimits, names, tensors};
use crate::cpu::HostTower;
use crate::cpu::ops::{
    Epilogue, attn_noncausal_bf16, gelu_tanh_inplace, gemm_bf16, layer_norm_bf16, merge_order,
    pos_bilinear_bf16, read_bf16_narrowed, read_f32, rope2d_inplace,
};
use crate::{Patches, VisionError};

const POS_SIDE: usize = 48;
const ROPE_BASE: f32 = 10_000.0;
const HEAD_DIM: usize = 72;
const PAIRS: usize = HEAD_DIM / 2;
const PER_AXIS: usize = PAIRS / 2;
const MERGE: usize = 2;

struct BlockWeights {
    ln1: (Vec<f32>, Vec<f32>),
    qkv_w: Vec<u16>,
    qkv_b: Vec<f32>,
    o_w: Vec<u16>,
    o_b: Vec<f32>,
    ln2: (Vec<f32>, Vec<f32>),
    up_w: Vec<u16>,
    up_b: Vec<f32>,
    down_w: Vec<u16>,
    down_b: Vec<f32>,
}

struct Weights {
    patch_w: Vec<u16>,
    patch_b: Vec<f32>,
    pos: Vec<f32>,
    blocks: Vec<BlockWeights>,
    post_ln: (Vec<f32>, Vec<f32>),
    mm0_w: Vec<u16>,
    mm0_b: Vec<f32>,
    mm2_w: Vec<u16>,
    mm2_b: Vec<f32>,
}

impl Weights {
    fn bytes(&self) -> u64 {
        let pair = |p: &(Vec<f32>, Vec<f32>)| p.0.len() + p.1.len();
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
                        + b.down_b.len())
            })
            .sum();
        (blocks
            + 2 * (self.patch_w.len() + self.mm0_w.len() + self.mm2_w.len())
            + 4 * (self.patch_b.len()
                + self.pos.len()
                + pair(&self.post_ln)
                + self.mm0_b.len()
                + self.mm2_b.len())) as u64
    }
}

#[derive(Default)]
struct Scratch {
    pos: Vec<u16>,
    xa: Vec<u16>,
    xb: Vec<u16>,
    h: Vec<u16>,
    qkv: Vec<u16>,
    att: Vec<u16>,
    up: Vec<u16>,
    hid: Vec<u16>,
    a_f32: Vec<f32>,
    attn_f32: Vec<f32>,
}

/// CPU `qwen3vl_merger` vision tower.
pub struct Encoder {
    hp: Hparams,
    w: Weights,
    max_tokens: usize,
    weight_bytes: u64,
    scratch_bytes: u64,
    s: Scratch,
}

fn rope_table_72(n_h: usize, n_w: usize, merge: usize) -> Vec<f32> {
    let theta_scale = f64::from(ROPE_BASE).powf(f64::from(-2.0f32 / PAIRS as f32)) as f32;
    let mut cs = Vec::with_capacity(n_h * n_w * 2 * PAIRS);
    for (y, x) in merge_order(n_h, n_w, merge) {
        for pos in [y, x] {
            let mut angle = pos as f32;
            for _ in 0..PER_AXIS {
                cs.push(f64::from(angle).cos() as f32);
                cs.push(f64::from(angle).sin() as f32);
                angle *= theta_scale;
            }
        }
    }
    cs
}

fn peak_scratch_bytes(hp: &Hparams, max_tokens: usize) -> u64 {
    let n = max_tokens * hp.merge * hp.merge;
    let merged = hp.dim * hp.merge * hp.merge;
    let bf16 = n * hp.dim * 5 + n * 3 * hp.dim + n * hp.ff + max_tokens * merged;
    let f32s = n * 3 * hp.dim + n * hp.ff.max(merged);
    (2 * bf16 + 4 * f32s) as u64
}

impl Encoder {
    /// Load every weight of a `qwen3vl_merger` mmproj file into host RAM.
    pub fn load(file: &Gguf, limits: TokenLimits) -> Result<Self, VisionError> {
        let hp = Hparams::read(file)?;
        tensors::check(
            &hp,
            file.iter_tensors()
                .map(|t| (t.name.as_str(), t.dims.as_slice(), t.ty)),
        )?;
        if hp.dim / hp.n_head != HEAD_DIM || hp.merge != MERGE {
            return Err(VisionError::Metadata {
                key: "qwen3vl".into(),
                detail: format!(
                    "heads of {} values, merge {}; the CPU tower runs heads of {HEAD_DIM} and merge {MERGE}",
                    hp.dim / hp.n_head,
                    hp.merge
                ),
            });
        }
        let mut blocks = Vec::with_capacity(hp.n_layer);
        for b in 0..hp.n_layer {
            blocks.push(BlockWeights {
                ln1: (
                    read_f32(file, &names::ln1_weight(b))?,
                    read_f32(file, &names::ln1_bias(b))?,
                ),
                qkv_w: read_bf16_narrowed(file, &names::attn_qkv_weight(b))?,
                qkv_b: read_f32(file, &names::attn_qkv_bias(b))?,
                o_w: read_bf16_narrowed(file, &names::attn_out_weight(b))?,
                o_b: read_f32(file, &names::attn_out_bias(b))?,
                ln2: (
                    read_f32(file, &names::ln2_weight(b))?,
                    read_f32(file, &names::ln2_bias(b))?,
                ),
                up_w: read_bf16_narrowed(file, &names::ffn_up_weight(b))?,
                up_b: read_f32(file, &names::ffn_up_bias(b))?,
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
        let w = Weights {
            patch_w,
            patch_b: read_f32(file, &names::patch_embd_bias())?,
            pos: read_f32(file, &names::position_embd())?,
            blocks,
            post_ln: (
                read_f32(file, &names::post_ln_weight())?,
                read_f32(file, &names::post_ln_bias())?,
            ),
            mm0_w: read_bf16_narrowed(file, &names::mm0_weight())?,
            mm0_b: read_f32(file, &names::mm0_bias())?,
            mm2_w: read_bf16_narrowed(file, &names::mm2_weight())?,
            mm2_b: read_f32(file, &names::mm2_bias())?,
        };
        let weight_bytes = w.bytes();
        let max_tokens = limits.max();
        let scratch_bytes = peak_scratch_bytes(&hp, max_tokens);
        Ok(Self {
            hp,
            w,
            max_tokens,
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
                    "patches of {} values ({} in all); qwen3vl takes {k_patch} per patch",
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
        let n_tok = n / (hp.merge * hp.merge);
        if n_tok > self.max_tokens {
            return Err(VisionError::Limits {
                detail: format!(
                    "a {n_h}x{n_w} grid ({n_tok} tokens) exceeds the tower's limit of {} tokens",
                    self.max_tokens
                ),
            });
        }

        let (dim, ff, out) = (hp.dim, hp.ff, hp.out_dim);
        let merged = dim * hp.merge * hp.merge;
        let cs = rope_table_72(n_h, n_w, hp.merge);

        let s = &mut self.s;
        s.pos.resize(n * dim, 0);
        s.xa.resize(n * dim, 0);
        s.xb.resize(n * dim, 0);
        s.h.resize(n * dim, 0);
        s.qkv.resize(n * 3 * dim, 0);
        s.att.resize(n * dim, 0);
        s.up.resize(n * ff, 0);
        s.hid.resize(n_tok * merged, 0);

        pos_bilinear_bf16(&self.w.pos, POS_SIDE, dim, (n_h, n_w), MERGE, &mut s.pos);
        gemm_bf16(
            &patches.bf16,
            &self.w.patch_w,
            Some(&self.w.patch_b),
            Some(&s.pos),
            Epilogue::Residual,
            (n, dim, k_patch),
            &mut s.xa,
            &mut s.a_f32,
        );

        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        for bw in &self.w.blocks {
            layer_norm_bf16(&s.xa, &bw.ln1.0, &bw.ln1.1, hp.eps, n, dim, &mut s.h);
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
            layer_norm_bf16(&s.xb, &bw.ln2.0, &bw.ln2.1, hp.eps, n, dim, &mut s.h);
            gemm_bf16(
                &s.h,
                &bw.up_w,
                Some(&bw.up_b),
                None,
                Epilogue::None,
                (n, ff, dim),
                &mut s.up,
                &mut s.a_f32,
            );
            gelu_tanh_inplace(&mut s.up, n * ff);
            gemm_bf16(
                &s.up,
                &bw.down_w,
                Some(&bw.down_b),
                Some(&s.xb),
                Epilogue::Residual,
                (n, dim, ff),
                &mut s.xa,
                &mut s.a_f32,
            );
        }

        layer_norm_bf16(
            &s.xa,
            &self.w.post_ln.0,
            &self.w.post_ln.1,
            hp.eps,
            n,
            dim,
            &mut s.h,
        );
        gemm_bf16(
            &s.h,
            &self.w.mm0_w,
            Some(&self.w.mm0_b),
            None,
            Epilogue::None,
            (n_tok, merged, merged),
            &mut s.hid,
            &mut s.a_f32,
        );
        gelu_tanh_inplace(&mut s.hid, n_tok * merged);
        let mut rows = vec![0u16; n_tok * out];
        gemm_bf16(
            &s.hid,
            &self.w.mm2_w,
            Some(&self.w.mm2_b),
            None,
            Epilogue::None,
            (n_tok, out, merged),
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
