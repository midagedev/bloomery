//! Pure-Rust CPU tower for `minicpmv4_7` (MiniCPM-V 4.7 35B-A3B).

use gguf::Gguf;

use crate::arch::minicpmv::card::{self, ScratchLens};
use crate::arch::minicpmv::{Hparams, names, tensors};
use crate::cpu::HostTower;
use crate::cpu::ops::{
    Epilogue, attn_group_bf16, attn_noncausal_bf16, f32_to_bf16, gelu_tanh_inplace, gemm_bf16,
    layer_norm_bf16, mean_groups_bf16, read_bf16, read_f32,
};
use crate::{Patches, VisionError};

const HEAD_DIM: usize = 72;
const GROUP: usize = 4;
const BLOCK_SIDE: usize = 4;
const POS_SIDE: usize = 70;

fn merge_row(n_w: usize, i: usize, j: usize) -> usize {
    let block = (i / BLOCK_SIDE) * (n_w / BLOCK_SIDE) + j / BLOCK_SIDE;
    let q = 2 * ((i % BLOCK_SIDE) / 2) + (j % BLOCK_SIDE) / 2;
    let p = 2 * (i % 2) + j % 2;
    (block * GROUP + q) * GROUP + p
}

fn merge_rows(n_h: usize, n_w: usize) -> Vec<usize> {
    let mut rows = vec![0; n_h * n_w];
    for i in 0..n_h {
        for j in 0..n_w {
            rows[merge_row(n_w, i, j)] = i * n_w + j;
        }
    }
    rows
}

fn position_index(n_h: usize, n_w: usize) -> Vec<usize> {
    (0..n_h)
        .flat_map(|i| (0..n_w).map(move |j| (POS_SIDE * i / n_h) * POS_SIDE + (POS_SIDE * j / n_w)))
        .collect()
}

type Norm = (Vec<f32>, Vec<f32>);

struct AttnWeights {
    qkv_w: Vec<u16>,
    qkv_b: Vec<f32>,
    o_w: Vec<u16>,
    o_b: Vec<f32>,
}

struct BlockWeights {
    ln1: Norm,
    attn: AttnWeights,
    ln2: Norm,
    up_w: Vec<u16>,
    up_b: Vec<f32>,
    down_w: Vec<u16>,
    down_b: Vec<f32>,
}

struct Linear {
    w: Vec<u16>,
    b: Vec<f32>,
}

struct VitMerger {
    ln1: Norm,
    attn: AttnWeights,
    ds_ln: Norm,
    up: Linear,
    down: Linear,
}

struct Weights {
    patch_w: Vec<u16>,
    patch_b: Vec<f32>,
    pos_table: Vec<u16>,
    blocks: Vec<BlockWeights>,
    merger: VitMerger,
    post_ln: Norm,
    mm_norm: Norm,
    mm_up: Linear,
    mm_down: Linear,
}

#[derive(Default)]
struct Scratch {
    grid: Option<(usize, usize)>,
    order: Vec<usize>,
    patches: Vec<u16>,
    pos: Vec<u16>,
    xa: Vec<u16>,
    xb: Vec<u16>,
    h: Vec<u16>,
    qkv: Vec<u16>,
    att: Vec<u16>,
    up: Vec<u16>,
    mean: Vec<u16>,
    a_f32: Vec<f32>,
    attn_f32: Vec<f32>,
}

/// CPU `minicpmv4_7` vision tower.
pub struct Encoder {
    hp: Hparams,
    w: Weights,
    separators: Vec<f32>,
    max_patches: usize,
    weight_bytes: u64,
    scratch_bytes: u64,
    s: Scratch,
}

impl Encoder {
    /// Load every weight of a `minicpmv4_7` mmproj file into host RAM.
    pub fn load(file: &Gguf, max_patches: usize) -> Result<Self, VisionError> {
        let hp = Hparams::read(file)?;
        tensors::check(
            &hp,
            file.iter_tensors()
                .map(|t| (t.name.as_str(), t.dims.as_slice(), t.ty)),
        )?;
        if hp.dim / hp.n_head != HEAD_DIM
            || hp.merge != GROUP * GROUP
            || hp.merger_after + 1 >= hp.n_layer
            || max_patches == 0
            || !max_patches.is_multiple_of(GROUP * GROUP)
        {
            return Err(VisionError::Metadata {
                key: "minicpmv4_7".into(),
                detail: format!(
                    "heads of {} values, merge {}, merger_after {} of {}, max_patches {max_patches}",
                    hp.dim / hp.n_head,
                    hp.merge,
                    hp.merger_after,
                    hp.n_layer
                ),
            });
        }
        let norm = |w: String, b: String| -> Result<Norm, VisionError> {
            Ok((read_f32(file, &w)?, read_f32(file, &b)?))
        };
        let linear = |w: String, b: String| -> Result<Linear, VisionError> {
            Ok(Linear {
                w: read_bf16(file, &w)?,
                b: read_f32(file, &b)?,
            })
        };
        let attn = |q: [String; 2], k: [String; 2], v: [String; 2], o: [String; 2]| {
            let mut qkv_w = Vec::new();
            let mut qkv_b = Vec::new();
            for [wn, bn] in [q, k, v] {
                qkv_w.extend(read_bf16(file, &wn)?);
                qkv_b.extend(read_f32(file, &bn)?);
            }
            let [ow, ob] = o;
            Ok::<_, VisionError>(AttnWeights {
                qkv_w,
                qkv_b,
                o_w: read_bf16(file, &ow)?,
                o_b: read_f32(file, &ob)?,
            })
        };
        let mut blocks = Vec::with_capacity(hp.n_layer);
        for b in 0..hp.n_layer {
            blocks.push(BlockWeights {
                ln1: norm(names::ln1_weight(b), names::ln1_bias(b))?,
                attn: attn(
                    [names::attn_q_weight(b), names::attn_q_bias(b)],
                    [names::attn_k_weight(b), names::attn_k_bias(b)],
                    [names::attn_v_weight(b), names::attn_v_bias(b)],
                    [names::attn_out_weight(b), names::attn_out_bias(b)],
                )?,
                ln2: norm(names::ln2_weight(b), names::ln2_bias(b))?,
                up_w: read_bf16(file, &names::ffn_up_weight(b))?,
                up_b: read_f32(file, &names::ffn_up_bias(b))?,
                down_w: read_bf16(file, &names::ffn_down_weight(b))?,
                down_b: read_f32(file, &names::ffn_down_bias(b))?,
            });
        }
        let vm = |stem: &str| (names::vit_merger_weight(stem), names::vit_merger_bias(stem));
        let merger = VitMerger {
            ln1: norm(vm("ln1").0, vm("ln1").1)?,
            attn: attn(
                [vm("attn_q").0, vm("attn_q").1],
                [vm("attn_k").0, vm("attn_k").1],
                [vm("attn_v").0, vm("attn_v").1],
                [vm("attn_out").0, vm("attn_out").1],
            )?,
            ds_ln: norm(vm("ds_ln").0, vm("ds_ln").1)?,
            up: linear(vm("ds_ffn_up").0, vm("ds_ffn_up").1)?,
            down: linear(vm("ds_ffn_down").0, vm("ds_ffn_down").1)?,
        };
        let patch_w: Vec<u16> = read_f32(file, &names::patch_embd_weight())?
            .into_iter()
            .map(f32_to_bf16)
            .collect();
        let pos_table: Vec<u16> = read_f32(file, &names::position_embd())?
            .into_iter()
            .map(f32_to_bf16)
            .collect();
        let separators = read_f32(file, &names::tok_embd_sep())?;
        let w = Weights {
            patch_w,
            patch_b: read_f32(file, &names::patch_embd_bias())?,
            pos_table,
            blocks,
            merger,
            post_ln: norm(names::post_ln_weight(), names::post_ln_bias())?,
            mm_norm: norm(names::mm_weight("input_norm"), names::mm_bias("input_norm"))?,
            mm_up: linear(names::mm_weight("up"), names::mm_bias("up"))?,
            mm_down: linear(names::mm_weight("down"), names::mm_bias("down"))?,
        };
        let weight_bytes = card::weights(&hp);
        let scratch_bytes = ScratchLens::of(&hp, max_patches).bytes();
        Ok(Self {
            hp,
            w,
            separators,
            max_patches,
            weight_bytes,
            scratch_bytes,
            s: Scratch::default(),
        })
    }

    fn run_block(hp: &Hparams, bw: &BlockWeights, n: usize, s: &mut Scratch) {
        let (dim, ff) = (hp.dim, hp.ff);
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        layer_norm_bf16(&s.xa, &bw.ln1.0, &bw.ln1.1, hp.eps, n, dim, &mut s.h);
        gemm_bf16(
            &s.h,
            &bw.attn.qkv_w,
            Some(&bw.attn.qkv_b),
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
            &bw.attn.o_w,
            Some(&bw.attn.o_b),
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

    /// Encode one tile's patches into `(n / 16) * out_dim` bf16 values.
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
                    "patches of {} values ({} in all); minicpmv4_7 takes {k_patch} per patch",
                    patches.patch_len,
                    patches.bf16.len()
                ),
            });
        }
        if !n_h.is_multiple_of(BLOCK_SIDE) || !n_w.is_multiple_of(BLOCK_SIDE) {
            return Err(VisionError::Size {
                width: n_w,
                height: n_h,
                detail: format!("grid is not whole {BLOCK_SIDE}x{BLOCK_SIDE} blocks of patches"),
            });
        }
        if n > self.max_patches {
            return Err(VisionError::Limits {
                detail: format!(
                    "a {n_h}x{n_w} grid ({n} patches) exceeds the tower's limit of {} patches",
                    self.max_patches
                ),
            });
        }

        let (dim, ff, merged, out) = (hp.dim, hp.ff, hp.merged_dim(), hp.out_dim);
        let n2 = n / GROUP;
        let ds_ff = 4 * ff;
        let n_tok = n2 / GROUP;

        let s = &mut self.s;
        if s.grid != Some((n_h, n_w)) {
            s.order = merge_rows(n_h, n_w);
            let index = position_index(n_h, n_w);
            s.pos.clear();
            s.pos.reserve(n * dim);
            for &raster in &s.order {
                let t = index[raster];
                s.pos
                    .extend_from_slice(&self.w.pos_table[t * dim..(t + 1) * dim]);
            }
            s.grid = Some((n_h, n_w));
        }
        s.patches.clear();
        s.patches.reserve(n * k_patch);
        for &raster in &s.order {
            s.patches
                .extend_from_slice(&patches.bf16[raster * k_patch..(raster + 1) * k_patch]);
        }

        let max_up = (n * ff).max(n2 * ds_ff).max(n_tok * merged);
        s.xa.resize(n * dim, 0);
        s.xb.resize((n * dim).max(n_tok * merged), 0);
        s.h.resize(n * dim, 0);
        s.qkv.resize(n * 3 * dim, 0);
        s.att.resize(n * dim, 0);
        s.up.resize(max_up, 0);
        s.mean.resize(n2 * dim, 0);

        gemm_bf16(
            &s.patches,
            &self.w.patch_w,
            Some(&self.w.patch_b),
            Some(&s.pos),
            Epilogue::Residual,
            (n, dim, k_patch),
            &mut s.xa,
            &mut s.a_f32,
        );
        for b in 0..=hp.merger_after {
            Self::run_block(hp, &self.w.blocks[b], n, s);
        }

        // vit_merger (windowed attention + 2×2 downsample with mean residual)
        let m = &self.w.merger;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        layer_norm_bf16(&s.xa, &m.ln1.0, &m.ln1.1, hp.eps, n, dim, &mut s.h);
        gemm_bf16(
            &s.h,
            &m.attn.qkv_w,
            Some(&m.attn.qkv_b),
            None,
            Epilogue::None,
            (n, 3 * dim, dim),
            &mut s.qkv,
            &mut s.a_f32,
        );
        attn_group_bf16(
            &s.qkv,
            n,
            GROUP,
            3 * dim,
            0,
            dim,
            2 * dim,
            hp.n_head,
            HEAD_DIM,
            scale,
            &mut s.att,
        );
        gemm_bf16(
            &s.att,
            &m.attn.o_w,
            Some(&m.attn.o_b),
            Some(&s.xa),
            Epilogue::Residual,
            (n, dim, dim),
            &mut s.xb,
            &mut s.a_f32,
        );
        mean_groups_bf16(&s.xb, n, GROUP, dim, &mut s.mean);
        layer_norm_bf16(&s.xb, &m.ds_ln.0, &m.ds_ln.1, hp.eps, n2, merged, &mut s.h);
        gemm_bf16(
            &s.h,
            &m.up.w,
            Some(&m.up.b),
            None,
            Epilogue::None,
            (n2, ds_ff, merged),
            &mut s.up,
            &mut s.a_f32,
        );
        gelu_tanh_inplace(&mut s.up, n2 * ds_ff);
        gemm_bf16(
            &s.up,
            &m.down.w,
            Some(&m.down.b),
            Some(&s.mean),
            Epilogue::Residual,
            (n2, dim, ds_ff),
            &mut s.xa,
            &mut s.a_f32,
        );

        for b in hp.merger_after + 1..hp.n_layer {
            Self::run_block(hp, &self.w.blocks[b], n2, s);
        }

        // Tail: post_ln + final merger (4 rows -> 1 row of 4*dim -> out_dim).
        layer_norm_bf16(
            &s.xa,
            &self.w.post_ln.0,
            &self.w.post_ln.1,
            hp.eps,
            n2,
            dim,
            &mut s.h,
        );
        layer_norm_bf16(
            &s.h,
            &self.w.mm_norm.0,
            &self.w.mm_norm.1,
            hp.eps,
            n_tok,
            merged,
            &mut s.xb,
        );
        gemm_bf16(
            &s.xb,
            &self.w.mm_up.w,
            Some(&self.w.mm_up.b),
            None,
            Epilogue::GeluErf,
            (n_tok, merged, merged),
            &mut s.up,
            &mut s.a_f32,
        );
        let mut rows = vec![0u16; n_tok * out];
        gemm_bf16(
            &s.up,
            &self.w.mm_down.w,
            Some(&self.w.mm_down.b),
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
    fn separators(&self) -> Option<&[f32]> {
        Some(&self.separators)
    }
}
