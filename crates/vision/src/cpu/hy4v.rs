//! Pure-Rust CPU tower for `hy_v4_flash` (Hy4-Flash).

use gguf::Gguf;

use crate::arch::hy4v::card::{self, ScratchLens};
use crate::arch::hy4v::{Hparams, POS_SIDE, TokenLimits, names, rows_of, tensors};
use crate::arch::merger::reorder_merger_weight;
use crate::cpu::HostTower;
use crate::cpu::ops::{
    Epilogue, attn_noncausal_bf16, gelu_tanh_inplace, gemm_bf16, layer_norm_bf16, pos_hunyuan_bf16,
    read_bf16_narrowed, read_f32, rms_norm_bf16,
};
use crate::{Patches, VisionError};

const HEAD_DIM: usize = 72;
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
    pos: Vec<u16>,
    blocks: Vec<BlockWeights>,
    pre_norm: Vec<f32>,
    conv_w: Vec<u16>,
    conv_b: Vec<f32>,
    proj_w: Vec<u16>,
    proj_b: Vec<f32>,
    newline: Vec<u16>,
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
    proj: Vec<u16>,
    a_f32: Vec<f32>,
    attn_f32: Vec<f32>,
}

/// CPU `hy_v4_flash` vision tower.
pub struct Encoder {
    hp: Hparams,
    w: Weights,
    lens: ScratchLens,
    weight_bytes: u64,
    scratch_bytes: u64,
    s: Scratch,
}

impl Encoder {
    /// Load every weight of a `hy_v4_flash` mmproj file into host RAM.
    pub fn load(file: &Gguf, limits: TokenLimits) -> Result<Self, VisionError> {
        let hp = Hparams::read(file)?;
        tensors::check(
            &hp,
            file.iter_tensors()
                .map(|t| (t.name.as_str(), t.dims.as_slice(), t.ty)),
        )?;
        if hp.dim != hp.n_head * HEAD_DIM || hp.merge != MERGE {
            return Err(VisionError::Metadata {
                key: "hy_v4_flash".into(),
                detail: format!(
                    "heads of {} / {} values, merge {}; the CPU tower runs heads of {HEAD_DIM} and merge {MERGE}",
                    hp.dim, hp.n_head, hp.merge
                ),
            });
        }
        let mut blocks = Vec::with_capacity(hp.n_layer);
        for b in 0..hp.n_layer {
            let mut qkv_w = read_bf16_narrowed(file, &names::attn_q_weight(b))?;
            qkv_w.extend(read_bf16_narrowed(file, &names::attn_k_weight(b))?);
            qkv_w.extend(read_bf16_narrowed(file, &names::attn_v_weight(b))?);
            let mut qkv_b = read_f32(file, &names::attn_q_bias(b))?;
            qkv_b.extend(read_f32(file, &names::attn_k_bias(b))?);
            qkv_b.extend(read_f32(file, &names::attn_v_bias(b))?);
            blocks.push(BlockWeights {
                ln1: (
                    read_f32(file, &names::ln1_weight(b))?,
                    read_f32(file, &names::ln1_bias(b))?,
                ),
                qkv_w,
                qkv_b,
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
        let merged = hp.merged();
        let conv_w = reorder_merger_weight(
            &read_bf16_narrowed(file, &names::conv_weight())?,
            hp.dim,
            hp.merge,
            merged,
        );
        let newline = read_bf16_narrowed(file, &names::image_newline())?;
        if newline.len() != hp.out_dim {
            return Err(VisionError::Tensor {
                name: names::image_newline(),
                detail: format!("length {} != out_dim {}", newline.len(), hp.out_dim),
            });
        }
        let w = Weights {
            patch_w: read_bf16_narrowed(file, &names::patch_embd_weight())?,
            patch_b: read_f32(file, &names::patch_embd_bias())?,
            pos: read_bf16_narrowed(file, &names::position_embd())?,
            blocks,
            pre_norm: read_f32(file, &names::pre_norm_weight())?,
            conv_w,
            conv_b: read_f32(file, &names::conv_bias())?,
            proj_w: read_bf16_narrowed(file, &names::proj_weight())?,
            proj_b: read_f32(file, &names::proj_bias())?,
            newline,
        };
        let weight_bytes = card::weights(&hp);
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
    /// `v.image_newline` after each grid row).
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
                    "patches of {} values ({} in all); hy_v4_flash takes {k_patch} per patch",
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

        let (dim, ff, out, merged) = (hp.dim, hp.ff, hp.out_dim, hp.merged());
        let (nx, ny) = (n_w / hp.merge, n_h / hp.merge);
        let n_tok = nx * ny;

        let s = &mut self.s;
        s.pos.resize(n * dim, 0);
        s.xa.resize(n * dim, 0);
        s.xb.resize(n * dim, 0);
        s.h.resize(n * dim, 0);
        s.qkv.resize(n * 3 * dim, 0);
        s.att.resize(n * dim, 0);
        s.up.resize(n * ff, 0);
        s.hid.resize(n_tok * merged, 0);
        s.proj.resize(n_tok * out, 0);

        pos_hunyuan_bf16(&self.w.pos, POS_SIDE, dim, (n_h, n_w), MERGE, &mut s.pos);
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

        rms_norm_bf16(&s.xa, &self.w.pre_norm, hp.eps, n, dim, &mut s.h);
        gemm_bf16(
            &s.h,
            &self.w.conv_w,
            Some(&self.w.conv_b),
            None,
            Epilogue::GeluErf,
            (n_tok, merged, merged),
            &mut s.hid,
            &mut s.a_f32,
        );
        gemm_bf16(
            &s.hid,
            &self.w.proj_w,
            Some(&self.w.proj_b),
            None,
            Epilogue::None,
            (n_tok, out, merged),
            &mut s.proj,
            &mut s.a_f32,
        );

        let n_rows = rows_of(nx, ny);
        let mut rows = Vec::with_capacity(n_rows * out);
        let row_elems = nx * out;
        for ry in 0..ny {
            rows.extend_from_slice(&s.proj[ry * row_elems..(ry + 1) * row_elems]);
            rows.extend_from_slice(&self.w.newline);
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
