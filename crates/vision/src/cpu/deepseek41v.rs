//! Pure-Rust CPU tower for `deepseek41v` (DeepSeek-V4.1-Flash).

use gguf::Gguf;

use crate::arch::deepseek41v::card::{CardBytes, ScratchLens, of as card_bytes};
use crate::arch::deepseek41v::{Hparams, names, tensors};
use crate::cpu::HostTower;
use crate::cpu::ops::{
    Epilogue, attn_noncausal_bf16, gemm_bf16, raster, read_bf16, read_f32, rms_norm_bf16,
    rope2d_inplace, silu_mul_bf16, unfold_bf16,
};
use crate::{Patches, VisionError};

const HEAD_DIM: usize = 64;
const PAIRS: usize = HEAD_DIM / 2;
const PER_AXIS: usize = PAIRS / 2;

fn rope_table_64(n_h: usize, n_w: usize, theta: f32) -> Vec<f32> {
    let freq: Vec<f32> = (0..PER_AXIS)
        .map(|i| {
            let e = (2 * i) as f32 / PAIRS as f32;
            let p = f64::from(theta).powf(f64::from(e)) as f32;
            1.0 / p
        })
        .collect();
    let mut cs = Vec::with_capacity(n_h * n_w * 2 * PAIRS);
    for (h, w) in raster(n_h, n_w) {
        for j in 0..PAIRS {
            let pos = if j < PER_AXIS { h } else { w };
            let a = pos as f32 * freq[j % PER_AXIS];
            cs.push(f64::from(a).cos() as f32);
            cs.push(f64::from(a).sin() as f32);
        }
    }
    cs
}

struct BlockWeights {
    ln1: Vec<f32>,
    qkv_w: Vec<u16>,
    qkv_b: Vec<f32>,
    o_w: Vec<u16>,
    o_b: Vec<f32>,
    ln2: Vec<f32>,
    w13: Vec<u16>,
    w2: Vec<u16>,
}

struct Weights {
    patch_w: Vec<u16>,
    patch_b: Vec<f32>,
    blocks: Vec<BlockWeights>,
    post_ln: Vec<f32>,
    mm1_w: Vec<u16>,
    mm1_b: Vec<f32>,
    mm2_w: Vec<u16>,
    mm2_b: Vec<f32>,
}

impl Weights {
    fn bytes(&self) -> u64 {
        let blocks: usize = self
            .blocks
            .iter()
            .map(|b| {
                2 * (b.qkv_w.len() + b.o_w.len() + b.w13.len() + b.w2.len())
                    + 4 * (b.ln1.len() + b.qkv_b.len() + b.o_b.len() + b.ln2.len())
            })
            .sum();
        (blocks
            + 2 * (self.patch_w.len() + self.mm1_w.len() + self.mm2_w.len())
            + 4 * (self.patch_b.len() + self.post_ln.len() + self.mm1_b.len() + self.mm2_b.len()))
            as u64
    }
}

#[derive(Default)]
struct Scratch {
    xa: Vec<u16>,
    xb: Vec<u16>,
    h: Vec<u16>,
    qkv: Vec<u16>,
    att: Vec<u16>,
    u: Vec<u16>,
    act: Vec<u16>,
    un: Vec<u16>,
    hh: Vec<u16>,
    a_f32: Vec<f32>,
    attn_f32: Vec<f32>,
}

/// CPU `deepseek41v` vision tower.
pub struct Encoder {
    hp: Hparams,
    w: Weights,
    lens: ScratchLens,
    card: CardBytes,
    s: Scratch,
}

impl Encoder {
    /// Load every weight of a `deepseek41v` mmproj file into host RAM.
    pub fn load(file: &Gguf) -> Result<Self, VisionError> {
        let hp = Hparams::read(file)?;
        tensors::check(
            &hp,
            file.iter_tensors()
                .map(|t| (t.name.as_str(), t.dims.as_slice(), t.ty)),
        )?;
        if hp.dim / hp.n_head != HEAD_DIM {
            return Err(VisionError::Metadata {
                key: "deepseek41v".into(),
                detail: format!(
                    "heads of {} values; the CPU tower runs heads of {HEAD_DIM}",
                    hp.dim / hp.n_head
                ),
            });
        }
        let card = card_bytes(&hp);
        let patch_name = names::patch_embd_weight();
        let patch_t = file.find(&patch_name).ok_or_else(|| VisionError::Tensor {
            name: patch_name.clone(),
            detail: "missing from the encoder file".into(),
        })?;
        let patch_w = tensors::patch_weight_bf16(patch_t.ty, file.data(patch_t)?)?;
        let mut blocks = Vec::with_capacity(hp.n_layer);
        for b in 0..hp.n_layer {
            let mut w13 = read_bf16(file, &names::ffn_gate(b))?;
            w13.extend(read_bf16(file, &names::ffn_up(b))?);
            blocks.push(BlockWeights {
                ln1: read_f32(file, &names::ln1(b))?,
                qkv_w: read_bf16(file, &names::attn_qkv_weight(b))?,
                qkv_b: read_f32(file, &names::attn_qkv_bias(b))?,
                o_w: read_bf16(file, &names::attn_out_weight(b))?,
                o_b: read_f32(file, &names::attn_out_bias(b))?,
                ln2: read_f32(file, &names::ln2(b))?,
                w13,
                w2: read_bf16(file, &names::ffn_down(b))?,
            });
        }
        let w = Weights {
            patch_w,
            patch_b: read_f32(file, &names::patch_embd_bias())?,
            blocks,
            post_ln: read_f32(file, &names::post_ln())?,
            mm1_w: read_bf16(file, &names::mm1_weight())?,
            mm1_b: read_f32(file, &names::mm1_bias())?,
            mm2_w: read_bf16(file, &names::mm2_weight())?,
            mm2_b: read_f32(file, &names::mm2_bias())?,
        };
        if w.bytes() != card.weights {
            return Err(VisionError::Metadata {
                key: "deepseek41v".into(),
                detail: format!(
                    "loaded {} B of weights; CardBytes expects {} B",
                    w.bytes(),
                    card.weights
                ),
            });
        }
        let lens = ScratchLens::of(&hp);
        Ok(Self {
            hp,
            w,
            lens,
            card,
            s: Scratch::default(),
        })
    }

    /// Encode one image's patches into `n_llm * out_dim` bf16 values.
    pub fn encode(&mut self, patches: &Patches) -> Result<Vec<u16>, VisionError> {
        let hp = &self.hp;
        let (n_h, n_w) = (patches.n_vit_h, patches.n_vit_w);
        let n = n_h * n_w;
        let k_patch = 3 * hp.patch * hp.patch;
        if n == 0 || patches.patch_len != k_patch || patches.bf16.len() != n * k_patch {
            return Err(VisionError::Size {
                width: n_w,
                height: n_h,
                detail: format!(
                    "patches of {} values ({} in all); deepseek41v takes {k_patch} per patch",
                    patches.patch_len,
                    patches.bf16.len()
                ),
            });
        }
        let (ch, cw) = (n_h.div_ceil(hp.downsample), n_w.div_ceil(hp.downsample));
        let n_llm = ch * cw;
        if n > self.lens.max_patches || n_llm > self.lens.max_cells {
            return Err(VisionError::Limits {
                detail: format!(
                    "a {n_h}x{n_w} grid ({n} patches, {n_llm} aligner rows) exceeds the tower's limit ({} patches, {} rows)",
                    self.lens.max_patches, self.lens.max_cells
                ),
            });
        }

        let (dim, ff, out) = (hp.dim, hp.ff, hp.out_dim);
        let unfold_w = dim * hp.downsample * hp.downsample;
        let cs = rope_table_64(n_h, n_w, hp.rope_theta);

        let s = &mut self.s;
        s.xa.resize(n * dim, 0);
        s.xb.resize(n * dim, 0);
        s.h.resize(n * dim, 0);
        s.qkv.resize(n * 3 * dim, 0);
        s.att.resize(n * dim, 0);
        s.u.resize(n * 2 * ff, 0);
        s.act.resize(n * ff, 0);
        s.un.resize(n_llm * unfold_w, 0);
        s.hh.resize(n_llm * out, 0);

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
                &bw.w13,
                None,
                None,
                Epilogue::None,
                (n, 2 * ff, dim),
                &mut s.u,
                &mut s.a_f32,
            );
            silu_mul_bf16(&s.u, ff, n, None, &mut s.act);
            gemm_bf16(
                &s.act,
                &bw.w2,
                None,
                Some(&s.xb),
                Epilogue::Residual,
                (n, dim, ff),
                &mut s.xa,
                &mut s.a_f32,
            );
        }

        rms_norm_bf16(&s.xa, &self.w.post_ln, hp.eps, n, dim, &mut s.h);
        unfold_bf16(&s.h, n_h, n_w, dim, hp.downsample, &mut s.un);
        gemm_bf16(
            &s.un,
            &self.w.mm1_w,
            Some(&self.w.mm1_b),
            None,
            Epilogue::GeluErf,
            (n_llm, out, unfold_w),
            &mut s.hh,
            &mut s.a_f32,
        );
        let mut rows = vec![0u16; n_llm * out];
        gemm_bf16(
            &s.hh,
            &self.w.mm2_w,
            Some(&self.w.mm2_b),
            None,
            Epilogue::None,
            (n_llm, out, out),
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
        self.card.weights
    }
    fn scratch_bytes(&self) -> u64 {
        self.card.scratch
    }
}
