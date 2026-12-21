//! Pure-Rust CPU tower for `pixtral` (Mistral 5 Nano consolidated folder and Mistral Large 4 GGUF).

use gguf::Gguf;

use crate::arch::merger::reorder_merger_weight;
use crate::arch::pixtral::card::{self, ScratchLens};
use crate::arch::pixtral::consolidated::Consolidated;
use crate::arch::pixtral::{Hparams, ROPE_THETA, TokenLimits, names, rows_of, tensors};
use crate::cpu::HostTower;
use crate::cpu::ops::{
    Epilogue, attn_noncausal_bf16, gelu_tanh_inplace, gemm_bf16, merge_order, read_bf16_narrowed,
    read_f32, rms_norm_bf16, rope2d_inplace, silu_mul_bf16,
};
use crate::{Patches, VisionError};

const HEAD_DIM: usize = 128;
const PAIRS: usize = HEAD_DIM / 2;
const PER_AXIS: usize = PAIRS / 2;

const fn rope_source_128(r: usize) -> usize {
    let (pair, second) = (r % PAIRS, r / PAIRS);
    let (half, i) = (pair / PER_AXIS, pair % PER_AXIS);
    half * PAIRS + 2 * i + second
}

fn rope_rows(m: &[u16], dim: usize) -> Vec<u16> {
    (0..dim)
        .flat_map(|o| {
            let src = o - o % HEAD_DIM + rope_source_128(o % HEAD_DIM);
            m[src * dim..(src + 1) * dim].iter().copied()
        })
        .collect()
}

fn rope_table_128_interleaved(n_h: usize, n_w: usize, merge: usize) -> Vec<f32> {
    let theta_scale = f64::from(ROPE_THETA).powf(f64::from(-2.0f32 / PAIRS as f32)) as f32;
    let odd = f64::from(ROPE_THETA).powf(f64::from(-2.0f32 / HEAD_DIM as f32)) as f32;
    let mut cs = Vec::with_capacity(n_h * n_w * 2 * PAIRS);
    for (y, x) in merge_order(n_h, n_w, merge) {
        for (pos, freq_scale) in [(y, 1.0f32), (x, odd)] {
            let mut angle = pos as f32;
            for _ in 0..PER_AXIS {
                let a = freq_scale * angle;
                cs.push(f64::from(a).cos() as f32);
                cs.push(f64::from(a).sin() as f32);
                angle *= theta_scale;
            }
        }
    }
    cs
}

/// Source of `pixtral` weights (either a GGUF mmproj or a Mistral consolidated checkpoint folder).
pub trait TowerWeights {
    fn narrowed(&self, name: &str) -> Result<Vec<u16>, VisionError>;
    fn f32s(&self, name: &str) -> Result<Vec<f32>, VisionError>;
    fn img_break(&self) -> Result<Vec<u16>, VisionError>;
}

impl TowerWeights for Gguf {
    fn narrowed(&self, name: &str) -> Result<Vec<u16>, VisionError> {
        read_bf16_narrowed(self, name)
    }
    fn f32s(&self, name: &str) -> Result<Vec<f32>, VisionError> {
        read_f32(self, name)
    }
    fn img_break(&self) -> Result<Vec<u16>, VisionError> {
        read_bf16_narrowed(self, &names::img_break())
    }
}

impl TowerWeights for Consolidated {
    fn narrowed(&self, name: &str) -> Result<Vec<u16>, VisionError> {
        self.bf16(name)
    }
    fn f32s(&self, name: &str) -> Result<Vec<f32>, VisionError> {
        Consolidated::f32s(self, name)
    }
    fn img_break(&self) -> Result<Vec<u16>, VisionError> {
        Consolidated::img_break(self)
    }
}

struct BlockWeights {
    ln1: Vec<f32>,
    qkv_w: Vec<u16>,
    o_w: Vec<u16>,
    ln2: Vec<f32>,
    gu_w: Vec<u16>,
    down_w: Vec<u16>,
}

struct Weights {
    patch_w: Vec<u16>,
    pre_ln: Vec<f32>,
    blocks: Vec<BlockWeights>,
    input_norm: Vec<f32>,
    merger_w: Vec<u16>,
    mm1_w: Vec<u16>,
    mm2_w: Vec<u16>,
    img_break: Vec<u16>,
}

impl Weights {
    fn bytes(&self) -> u64 {
        let blocks: usize = self
            .blocks
            .iter()
            .map(|b| {
                2 * (b.qkv_w.len() + b.o_w.len() + b.gu_w.len() + b.down_w.len())
                    + 4 * (b.ln1.len() + b.ln2.len())
            })
            .sum();
        (blocks
            + 2 * (self.patch_w.len() + self.merger_w.len() + self.mm1_w.len() + self.mm2_w.len())
            + 4 * (self.pre_ln.len() + self.input_norm.len())) as u64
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
    mid: Vec<u16>,
    proj: Vec<u16>,
    a_f32: Vec<f32>,
    attn_f32: Vec<f32>,
}

/// CPU `pixtral` vision tower.
pub struct Encoder {
    hp: Hparams,
    w: Weights,
    lens: ScratchLens,
    weight_bytes: u64,
    scratch_bytes: u64,
    s: Scratch,
}

impl Encoder {
    /// Load every weight of a `pixtral` GGUF mmproj into host RAM.
    pub fn load(file: &Gguf, limits: TokenLimits) -> Result<Self, VisionError> {
        let hp = Hparams::read(file)?;
        tensors::check(
            &hp,
            file.iter_tensors()
                .map(|t| (t.name.as_str(), t.dims.as_slice(), t.ty)),
        )?;
        Self::load_from(hp, file, limits)
    }

    /// Load every weight of a `pixtral` tower from any validated [`TowerWeights`] source
    /// (`Gguf` or `Consolidated` checkpoint folder).
    pub fn load_from(
        hp: Hparams,
        src: &impl TowerWeights,
        limits: TokenLimits,
    ) -> Result<Self, VisionError> {
        if hp.dim != hp.n_head * HEAD_DIM {
            return Err(VisionError::Metadata {
                key: "pixtral".into(),
                detail: format!(
                    "heads of {} / {} values; the CPU tower runs heads of {HEAD_DIM}",
                    hp.dim, hp.n_head
                ),
            });
        }
        let mut blocks = Vec::with_capacity(hp.n_layer);
        for b in 0..hp.n_layer {
            let mut qkv_w = rope_rows(&src.narrowed(&names::attn_q_weight(b))?, hp.dim);
            qkv_w.extend(rope_rows(&src.narrowed(&names::attn_k_weight(b))?, hp.dim));
            qkv_w.extend(src.narrowed(&names::attn_v_weight(b))?);
            let mut gu_w = src.narrowed(&names::ffn_gate_weight(b))?;
            gu_w.extend(src.narrowed(&names::ffn_up_weight(b))?);
            blocks.push(BlockWeights {
                ln1: src.f32s(&names::ln1_weight(b))?,
                qkv_w,
                o_w: src.narrowed(&names::attn_out_weight(b))?,
                ln2: src.f32s(&names::ln2_weight(b))?,
                gu_w,
                down_w: src.narrowed(&names::ffn_down_weight(b))?,
            });
        }
        let merger_w = reorder_merger_weight(
            &src.narrowed(&names::patch_merger_weight())?,
            hp.dim,
            hp.merge,
            hp.dim,
        );
        let img_break = src.img_break()?;
        if img_break.len() != hp.out_dim {
            return Err(VisionError::Tensor {
                name: names::img_break(),
                detail: format!("length {} != out_dim {}", img_break.len(), hp.out_dim),
            });
        }
        let w = Weights {
            patch_w: src.narrowed(&names::patch_embd_weight())?,
            pre_ln: src.f32s(&names::pre_ln_weight())?,
            blocks,
            input_norm: src.f32s(&names::input_norm_weight())?,
            merger_w,
            mm1_w: src.narrowed(&names::mm1_weight())?,
            mm2_w: src.narrowed(&names::mm2_weight())?,
            img_break,
        };
        let weight_bytes = w.bytes();
        let figure = card::weights(&hp);
        if weight_bytes != figure {
            return Err(VisionError::Metadata {
                key: "pixtral".into(),
                detail: format!(
                    "loaded {weight_bytes} B of weights; card::weights expects {figure} B"
                ),
            });
        }
        let lens = ScratchLens::of(&hp, limits);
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

    /// Encode one image's patches into `rows_of(nx, ny) * out_dim` bf16 values (including
    /// `[IMG_BREAK]` rows between grid rows).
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
                    "patches of {} values ({} in all); pixtral takes {k_patch} per patch",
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
        let (nx, ny) = (n_w / hp.merge, n_h / hp.merge);
        let n_tok = nx * ny;
        let cs = rope_table_128_interleaved(n_h, n_w, hp.merge);

        let s = &mut self.s;
        s.xa.resize(n * dim, 0);
        s.xb.resize(n * dim, 0);
        s.h.resize(n * dim, 0);
        s.qkv.resize(n * 3 * dim, 0);
        s.att.resize(n * dim, 0);
        s.gu.resize(n * 2 * ff, 0);
        s.act.resize(n * ff, 0);
        s.mid.resize(n_tok * out, 0);
        s.proj.resize(n_tok * out, 0);

        gemm_bf16(
            &patches.bf16,
            &self.w.patch_w,
            None,
            None,
            Epilogue::None,
            (n, dim, k_patch),
            &mut s.xb,
            &mut s.a_f32,
        );
        rms_norm_bf16(&s.xb, &self.w.pre_ln, hp.eps, n, dim, &mut s.xa);

        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        for bw in &self.w.blocks {
            rms_norm_bf16(&s.xa, &bw.ln1, hp.eps, n, dim, &mut s.h);
            gemm_bf16(
                &s.h,
                &bw.qkv_w,
                None,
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
                None,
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
                None,
                None,
                Epilogue::None,
                (n, 2 * ff, dim),
                &mut s.gu,
                &mut s.a_f32,
            );
            silu_mul_bf16(&s.gu, ff, n, None, &mut s.act);
            gemm_bf16(
                &s.act,
                &bw.down_w,
                None,
                Some(&s.xb),
                Epilogue::Residual,
                (n, dim, ff),
                &mut s.xa,
                &mut s.a_f32,
            );
        }

        rms_norm_bf16(&s.xa, &self.w.input_norm, hp.eps, n, dim, &mut s.h);
        gemm_bf16(
            &s.h,
            &self.w.merger_w,
            None,
            None,
            Epilogue::None,
            (n_tok, dim, dim * hp.merge * hp.merge),
            &mut s.xb,
            &mut s.a_f32,
        );
        gemm_bf16(
            &s.xb,
            &self.w.mm1_w,
            None,
            None,
            Epilogue::None,
            (n_tok, out, dim),
            &mut s.mid,
            &mut s.a_f32,
        );
        gelu_tanh_inplace(&mut s.mid, n_tok * out);
        gemm_bf16(
            &s.mid,
            &self.w.mm2_w,
            None,
            None,
            Epilogue::None,
            (n_tok, out, out),
            &mut s.proj,
            &mut s.a_f32,
        );

        let n_rows = rows_of(nx, ny);
        let mut rows = Vec::with_capacity(n_rows * out);
        let row_elems = nx * out;
        for ry in 0..ny {
            rows.extend_from_slice(&s.proj[ry * row_elems..(ry + 1) * row_elems]);
            if ry + 1 < ny {
                rows.extend_from_slice(&self.w.img_break);
            }
        }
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
