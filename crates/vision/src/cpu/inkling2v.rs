//! Pure-Rust CPU tower for `inkling2v` (Inkling 2 Mini / Small).

use gguf::Gguf;

use crate::arch::inkling2v::card::{self, ScratchLens};
use crate::arch::inkling2v::{CLASS_ROWS, Hparams, POS_SIDE, TokenLimits, names, tensors};
use crate::cpu::HostTower;
use crate::cpu::ops::{
    Epilogue, attn_noncausal_bf16, bf16_to_f32, f32_to_bf16, gemm_bf16, gemm_bf16_scaled_f32,
    gemm_bf16_to_f32, layer_norm_f32_to_bf16, layer_norm_f32_to_f32, merge_order, pos_half_bf16,
    read_bf16_narrowed, read_f32, rope2d_inplace,
};
use crate::{Patches, VisionError};

const HEAD_DIM: usize = 64;
const PAIRS: usize = HEAD_DIM / 2;
const PER_AXIS: usize = PAIRS / 2;
const MERGE: usize = 2;
const ROPE_THETA: f32 = 10_000.0;

const fn adjacent_source(r: usize) -> usize {
    if r < PAIRS {
        2 * r
    } else {
        2 * (r - PAIRS) + 1
    }
}

fn rope_rows(m: &[u16], dim: usize) -> Vec<u16> {
    (0..dim)
        .flat_map(|o| {
            let src = o - o % HEAD_DIM + adjacent_source(o % HEAD_DIM);
            m[src * dim..(src + 1) * dim].iter().copied()
        })
        .collect()
}

fn rope_vec(v: &[f32]) -> Vec<f32> {
    (0..v.len())
        .map(|o| v[o - o % HEAD_DIM + adjacent_source(o % HEAD_DIM)])
        .collect()
}

fn rope_table_axial_adjacent(n_h: usize, n_w: usize, merge: usize) -> Vec<f32> {
    let freq: Vec<f32> = (0..PER_AXIS)
        .map(|i| {
            let e = (2 * i) as f32 / PAIRS as f32;
            1.0 / (f64::from(ROPE_THETA).powf(f64::from(e)) as f32)
        })
        .collect();
    let axis_row = |pos: usize| -> Vec<f32> {
        freq.iter()
            .flat_map(|f| {
                let a = pos as f32 * f;
                [f64::from(a).cos() as f32, f64::from(a).sin() as f32]
            })
            .collect()
    };
    let mut memo: Vec<Option<Vec<f32>>> = vec![None; n_h.max(n_w) + 2];
    let mut cs = Vec::with_capacity((CLASS_ROWS + n_h * n_w) * 2 * PAIRS);
    let mut push = |a: usize, b: usize| {
        for pos in [a, b] {
            cs.extend_from_slice(memo[pos].get_or_insert_with(|| axis_row(pos)));
        }
    };
    push(0, 0);
    for (y, x) in merge_order(n_h, n_w, merge) {
        push(x + 1, y + 1);
    }
    cs
}

struct BlockWeights {
    ln1: (Vec<f32>, Vec<f32>),
    qkv_w: Vec<u16>,
    qkv_b: Vec<f32>,
    o_w: Vec<u16>,
    o_b: Vec<f32>,
    ls1: Vec<f32>,
    ln2: (Vec<f32>, Vec<f32>),
    up_w: Vec<u16>,
    up_b: Vec<f32>,
    down_w: Vec<u16>,
    down_b: Vec<f32>,
    ls2: Vec<f32>,
}

struct Weights {
    patch_w: Vec<u16>,
    pos: Vec<f32>,
    cls: Vec<f32>,
    cls_pos: Vec<f32>,
    pre_ln: (Vec<f32>, Vec<f32>),
    blocks: Vec<BlockWeights>,
    mm1_w: Vec<u16>,
    mm2_w: Vec<u16>,
}

#[derive(Default)]
struct Scratch {
    pos: Vec<u16>,
    xa: Vec<f32>,
    xb: Vec<f32>,
    h: Vec<u16>,
    qkv: Vec<u16>,
    att: Vec<u16>,
    up: Vec<u16>,
    hid: Vec<u16>,
    a_f32: Vec<f32>,
    attn_f32: Vec<f32>,
}

/// CPU `inkling2v` vision tower.
pub struct Encoder {
    hp: Hparams,
    w: Weights,
    lens: ScratchLens,
    weight_bytes: u64,
    scratch_bytes: u64,
    s: Scratch,
}

impl Encoder {
    /// Load every weight of an `inkling2v` mmproj file into host RAM.
    pub fn load(file: &Gguf, limits: TokenLimits) -> Result<Self, VisionError> {
        let hp = Hparams::read(file)?;
        tensors::check(
            &hp,
            file.iter_tensors()
                .map(|t| (t.name.as_str(), t.dims.as_slice(), t.ty)),
        )?;
        if hp.dim != hp.n_head * HEAD_DIM || hp.merge != MERGE {
            return Err(VisionError::Metadata {
                key: "inkling2v".into(),
                detail: format!(
                    "{} values in {} heads, merge {}; the CPU tower runs heads of {HEAD_DIM} and merge {MERGE}",
                    hp.dim, hp.n_head, hp.merge
                ),
            });
        }
        let mut blocks = Vec::with_capacity(hp.n_layer);
        for b in 0..hp.n_layer {
            let mut qkv_w = rope_rows(&read_bf16_narrowed(file, &names::attn_q_weight(b))?, hp.dim);
            qkv_w.extend(rope_rows(
                &read_bf16_narrowed(file, &names::attn_k_weight(b))?,
                hp.dim,
            ));
            qkv_w.extend(read_bf16_narrowed(file, &names::attn_v_weight(b))?);
            let mut qkv_b = rope_vec(&read_f32(file, &names::attn_q_bias(b))?);
            qkv_b.extend(rope_vec(&read_f32(file, &names::attn_k_bias(b))?));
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
                ls1: read_f32(file, &names::ls1_weight(b))?,
                ln2: (
                    read_f32(file, &names::ln2_weight(b))?,
                    read_f32(file, &names::ln2_bias(b))?,
                ),
                up_w: read_bf16_narrowed(file, &names::ffn_up_weight(b))?,
                up_b: read_f32(file, &names::ffn_up_bias(b))?,
                down_w: read_bf16_narrowed(file, &names::ffn_down_weight(b))?,
                down_b: read_f32(file, &names::ffn_down_bias(b))?,
                ls2: read_f32(file, &names::ls2_weight(b))?,
            });
        }
        let w = Weights {
            patch_w: read_bf16_narrowed(file, &names::patch_embd_weight())?,
            pos: read_f32(file, &names::position_embd())?,
            cls: read_f32(file, &names::class_embd())?,
            cls_pos: read_f32(file, &names::class_position_embd())?,
            pre_ln: (
                read_f32(file, &names::pre_ln_weight())?,
                read_f32(file, &names::pre_ln_bias())?,
            ),
            blocks,
            mm1_w: read_bf16_narrowed(file, &names::mm1_weight())?,
            mm2_w: read_bf16_narrowed(file, &names::mm2_weight())?,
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

    /// Encode one image's patches into `n_tok * out_dim` bf16 values.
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
                    "patches of {} values ({} in all); inkling2v takes {k_patch} per patch",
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
        let rows = n + CLASS_ROWS;
        let n_tok = n / (hp.merge * hp.merge);
        let cs = rope_table_axial_adjacent(n_h, n_w, hp.merge);

        let s = &mut self.s;
        s.pos.resize(n * dim, 0);
        s.xa.resize(rows * dim, 0.0);
        s.xb.resize(rows * dim, 0.0);
        s.h.resize(rows * dim, 0);
        s.qkv.resize(rows * 3 * dim, 0);
        s.att.resize(rows * dim, 0);
        s.up.resize(rows * ff, 0);
        s.hid.resize(n_tok * merged, 0);

        gemm_bf16_to_f32(
            &patches.bf16,
            &self.w.patch_w,
            (n, dim, k_patch),
            &mut s.xb[..n * dim],
            &mut s.a_f32,
        );
        pos_half_bf16(&self.w.pos, POS_SIDE, dim, (n_h, n_w), MERGE, &mut s.pos);
        for c in 0..dim {
            s.xa[c] = self.w.cls[c] + self.w.cls_pos[c];
        }
        for i in 0..n * dim {
            s.xa[CLASS_ROWS * dim + i] = s.xb[i] + bf16_to_f32(s.pos[i]);
        }
        layer_norm_f32_to_f32(
            &s.xa,
            &self.w.pre_ln.0,
            &self.w.pre_ln.1,
            hp.eps,
            rows,
            dim,
            &mut s.xb,
        );

        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        for bw in &self.w.blocks {
            layer_norm_f32_to_bf16(&s.xb, &bw.ln1.0, &bw.ln1.1, hp.eps, rows, dim, &mut s.h);
            gemm_bf16(
                &s.h,
                &bw.qkv_w,
                Some(&bw.qkv_b),
                None,
                Epilogue::None,
                (rows, 3 * dim, dim),
                &mut s.qkv,
                &mut s.a_f32,
            );
            rope2d_inplace(&mut s.qkv, &cs, rows, 3 * dim, 0, dim, hp.n_head, HEAD_DIM);
            attn_noncausal_bf16(
                &s.qkv,
                rows,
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
            gemm_bf16_scaled_f32(
                &s.att,
                &bw.o_w,
                &bw.o_b,
                &bw.ls1,
                &s.xb,
                (rows, dim, dim),
                &mut s.xa,
                &mut s.a_f32,
            );
            layer_norm_f32_to_bf16(&s.xa, &bw.ln2.0, &bw.ln2.1, hp.eps, rows, dim, &mut s.h);
            gemm_bf16(
                &s.h,
                &bw.up_w,
                Some(&bw.up_b),
                None,
                Epilogue::GeluErf,
                (rows, ff, dim),
                &mut s.up,
                &mut s.a_f32,
            );
            gemm_bf16_scaled_f32(
                &s.up,
                &bw.down_w,
                &bw.down_b,
                &bw.ls2,
                &s.xa,
                (rows, dim, ff),
                &mut s.xb,
                &mut s.a_f32,
            );
        }

        for i in 0..n * dim {
            s.h[i] = f32_to_bf16(s.xb[CLASS_ROWS * dim + i]);
        }
        gemm_bf16(
            &s.h[..n * dim],
            &self.w.mm1_w,
            None,
            None,
            Epilogue::GeluErf,
            (n_tok, merged, merged),
            &mut s.hid,
            &mut s.a_f32,
        );
        let mut out_rows = vec![0u16; n_tok * out];
        gemm_bf16(
            &s.hid,
            &self.w.mm2_w,
            None,
            None,
            Epilogue::None,
            (n_tok, out, merged),
            &mut out_rows,
            &mut s.a_f32,
        );
        Ok(out_rows)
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
