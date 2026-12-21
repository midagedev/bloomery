//! Pure-Rust CPU tower for `gemma4v` (EmbeddingGemma 2 / Gemma4 vision).

use std::collections::BTreeMap;

use gguf::{GgmlType, Gguf};

use crate::arch::TokenLimits;
use crate::arch::gemma4v::card;
use crate::arch::gemma4v::{Hparams, MERGE, conv_pixels, tensors};
use crate::cpu::HostTower;
use crate::cpu::ops::{
    Epilogue, attn_noncausal_bf16, bf16_to_f32, f32_to_bf16, gelu_tanh, gemm_bf16,
    gemm_bf16_to_f32, gemm_f32, head_rms_norm_bf16, raster, read_bf16, read_f32, rms_norm_bf16,
    rms_norm_f32_to_bf16, rms_norm_f32_to_f32, rope2d_inplace,
};
use crate::{Patches, VisionError};

const HEAD_DIM: usize = 64;
const PAIRS: usize = HEAD_DIM / 2;
const PER_AXIS: usize = PAIRS / 2;

fn permute<T: Copy>(v: &[T], k: usize) -> Vec<T> {
    (0..v.len() / k)
        .flat_map(|r| {
            let h = r / HEAD_DIM * HEAD_DIM;
            let j = r % HEAD_DIM;
            let src = h + [0, 32, 16, 48][j / 16] + j % 16;
            v[src * k..(src + 1) * k].iter().copied()
        })
        .collect()
}

fn rope_table_neox_halves(n_h: usize, n_w: usize, theta: f32) -> Vec<f32> {
    let step = f64::from(theta).powf(f64::from(-2.0f32 / PAIRS as f32)) as f32;
    let mut cs = Vec::with_capacity(n_h * n_w * 2 * PAIRS);
    for (y, x) in raster(n_h, n_w) {
        for pos in [x, y] {
            let mut angle = pos as f32;
            for _ in 0..PER_AXIS {
                cs.push(f64::from(angle).cos() as f32);
                cs.push(f64::from(angle).sin() as f32);
                angle *= step;
            }
        }
    }
    cs
}

fn clamp_bounds(file: &Gguf, name: &str, side: &str) -> Result<(f32, f32), VisionError> {
    let read = |suffix: &str, default: f32| -> Result<f32, VisionError> {
        let key = name.replace(".weight", &format!(".{side}_{suffix}"));
        if file.find(&key).is_none() {
            return Ok(default);
        }
        let v = read_f32(file, &key)?;
        match v.as_slice() {
            [x] if x.is_finite() => Ok(*x),
            _ => Err(VisionError::Tensor {
                name: key,
                detail: "not one finite scalar".into(),
            }),
        }
    };
    let bounds = (read("min", -f32::MAX)?, read("max", f32::MAX)?);
    if bounds.0 > bounds.1 {
        return Err(VisionError::Tensor {
            name: name.to_string(),
            detail: format!("{side} clamp is reversed"),
        });
    }
    Ok(bounds)
}

fn clamp_bf16(src: &[u16], bounds: (f32, f32), out: &mut Vec<u16>) {
    out.resize(src.len(), 0);
    let (lo, hi) = bounds;
    for (d, &bits) in out.iter_mut().zip(src) {
        let v = bf16_to_f32(bits);
        let c = if v < lo {
            lo
        } else if v > hi {
            hi
        } else {
            v
        };
        *d = f32_to_bf16(c);
    }
}

struct Linear {
    w: Vec<u16>,
    input: (f32, f32),
    output: (f32, f32),
}

struct Weights {
    patch: Vec<f32>,
    pos: Vec<f32>,
    linear: BTreeMap<String, Linear>,
    norm: BTreeMap<String, Vec<f32>>,
    std_bias: Vec<f32>,
    std_scale: Vec<f32>,
    ones: Vec<f32>,
    head_ones: [f32; HEAD_DIM],
}

#[derive(Default)]
struct Scratch {
    patch: Vec<f32>,
    x: Vec<f32>,
    residual: Vec<f32>,
    h: Vec<u16>,
    h32: Vec<f32>,
    raw: Vec<f32>,
    work: Vec<u16>,
    att: Vec<u16>,
    qkv: Vec<u16>,
    gate: Vec<u16>,
    up: Vec<u16>,
    act: Vec<u16>,
    tmp: Vec<u16>,
    pooled: Vec<u16>,
    scaled: Vec<u16>,
    pooled_norm: Vec<u16>,
    a_f32: Vec<f32>,
    attn_f32: Vec<f32>,
}

/// CPU `gemma4v` vision tower.
pub struct Encoder {
    hp: Hparams,
    limits: TokenLimits,
    standardize: bool,
    w: Weights,
    weight_bytes: u64,
    scratch_bytes: u64,
    s: Scratch,
}

impl Encoder {
    /// Load the BF16 vision half of `file` into host RAM.
    pub fn load(file: &Gguf, limits: TokenLimits) -> Result<Self, VisionError> {
        let hp = Hparams::read(file)?;
        let bytes = card::of(file, &hp, limits)?;
        let table = tensors::check(file, &hp)?;
        let mut linear = BTreeMap::new();
        let mut norm = BTreeMap::new();
        for t in &table {
            if t.ty == GgmlType::BF16 {
                let mut v = read_bf16(file, &t.name)?;
                if v.iter().any(|&bits| !bf16_to_f32(bits).is_finite()) {
                    return Err(VisionError::Tensor {
                        name: t.name.clone(),
                        detail: "contains a non-finite weight".into(),
                    });
                }
                if t.name.ends_with(".attn_q.weight") || t.name.ends_with(".attn_k.weight") {
                    v = permute(&v, hp.dim);
                }
                linear.insert(
                    t.name.clone(),
                    Linear {
                        w: v,
                        input: clamp_bounds(file, &t.name, "input")?,
                        output: clamp_bounds(file, &t.name, "output")?,
                    },
                );
            } else if t.name.starts_with("v.blk.") && t.name.ends_with(".weight") {
                let mut v = read_f32(file, &t.name)?;
                if t.name.ends_with(".attn_q_norm.weight")
                    || t.name.ends_with(".attn_k_norm.weight")
                {
                    v = permute(&v, 1);
                }
                if v.iter().any(|x| !x.is_finite()) {
                    return Err(VisionError::Tensor {
                        name: t.name.clone(),
                        detail: "contains a non-finite gain".into(),
                    });
                }
                norm.insert(t.name.clone(), v);
            }
        }
        let vector = |name: &str, default: f32| -> Result<Vec<f32>, VisionError> {
            let v = if file.find(name).is_some() {
                read_f32(file, name)?
            } else {
                vec![default; hp.dim]
            };
            if v.iter().any(|x| !x.is_finite()) {
                return Err(VisionError::Tensor {
                    name: name.to_string(),
                    detail: "contains a non-finite value".into(),
                });
            }
            Ok(v)
        };
        let patch = read_f32(file, "v.patch_embd.weight")?;
        let pos = read_f32(file, "v.position_embd.weight")?;
        if patch.iter().chain(&pos).any(|x| !x.is_finite()) {
            return Err(VisionError::Tensor {
                name: "v.patch_embd.weight".into(),
                detail: "non-finite patch or position weight".into(),
            });
        }
        let standardize = file.find("v.std_bias").is_some();
        let w = Weights {
            patch,
            pos,
            linear,
            norm,
            std_bias: vector("v.std_bias", 0.0)?,
            std_scale: vector("v.std_scale", 1.0)?,
            ones: vec![1.0; hp.dim],
            head_ones: [1.0f32; HEAD_DIM],
        };
        Ok(Self {
            hp,
            limits,
            standardize,
            w,
            weight_bytes: bytes.weights,
            scratch_bytes: bytes.scratch,
            s: Scratch::default(),
        })
    }

    fn gain(&self, name: &str) -> Result<&[f32], VisionError> {
        self.w
            .norm
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| VisionError::Tensor {
                name: name.to_string(),
                detail: "missing norm gain".into(),
            })
    }

    fn linear_w(&self, name: &str) -> Result<&Linear, VisionError> {
        self.w.linear.get(name).ok_or_else(|| VisionError::Tensor {
            name: name.to_string(),
            detail: "missing BF16 linear weight".into(),
        })
    }

    fn run_linear(
        &self,
        name: &str,
        x: &[u16],
        (m, n, k): (usize, usize, usize),
        out: &mut [u16],
        tmp: &mut Vec<u16>,
        a_f32: &mut Vec<f32>,
    ) -> Result<(), VisionError> {
        let lin = self.linear_w(name)?;
        let src = if lin.input != (-f32::MAX, f32::MAX) {
            clamp_bf16(&x[..m * k], lin.input, tmp);
            tmp.as_slice()
        } else {
            &x[..m * k]
        };
        gemm_bf16(
            src,
            &lin.w,
            None,
            None,
            Epilogue::None,
            (m, n, k),
            out,
            a_f32,
        );
        if lin.output != (-f32::MAX, f32::MAX) {
            let (lo, hi) = lin.output;
            for bits in &mut out[..m * n] {
                let v = bf16_to_f32(*bits);
                let c = if v < lo {
                    lo
                } else if v > hi {
                    hi
                } else {
                    v
                };
                *bits = f32_to_bf16(c);
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal post-norm helper taking layer names, shape, and reusable scratch buffers"
    )]
    fn run_post(
        &self,
        name: &str,
        gain_name: &str,
        x: &[u16],
        (n, k): (usize, usize),
        tmp: &mut Vec<u16>,
        raw: &mut Vec<f32>,
        out_f32: &mut [f32],
        a_f32: &mut Vec<f32>,
    ) -> Result<(), VisionError> {
        let d = self.hp.dim;
        let lin = self.linear_w(name)?;
        let src = if lin.input != (-f32::MAX, f32::MAX) {
            clamp_bf16(&x[..n * k], lin.input, tmp);
            tmp.as_slice()
        } else {
            &x[..n * k]
        };
        raw.resize(n * d, 0.0);
        gemm_bf16_to_f32(src, &lin.w, (n, d, k), raw, a_f32);
        if lin.output != (-f32::MAX, f32::MAX) {
            let (lo, hi) = lin.output;
            for v in &mut raw[..n * d] {
                if *v < lo {
                    *v = lo;
                } else if *v > hi {
                    *v = hi;
                }
            }
        }
        rms_norm_f32_to_f32(raw, self.gain(gain_name)?, self.hp.eps, n, d, out_f32);
        Ok(())
    }

    /// Encode one raster patch grid into `(n / 9) * out_dim` bf16 values.
    pub fn encode(&mut self, p: &Patches) -> Result<Vec<u16>, VisionError> {
        let n = p
            .n_vit_h
            .checked_mul(p.n_vit_w)
            .ok_or_else(|| VisionError::Limits {
                detail: "patch count overflows".into(),
            })?;
        let raw_len = n
            .checked_mul(p.patch_len)
            .ok_or_else(|| VisionError::Limits {
                detail: "patch values overflow".into(),
            })?;
        let hp = &self.hp;
        let d = hp.dim;
        if n == 0
            || n > 9 * self.limits.max()
            || !p.n_vit_w.is_multiple_of(MERGE)
            || !p.n_vit_h.is_multiple_of(MERGE)
            || p.n_vit_w > hp.pos_rows
            || p.n_vit_h > hp.pos_rows
            || p.patch_len != 3 * hp.patch * hp.patch
            || raw_len != p.bf16.len()
            || p.plan.span_grid() != (p.n_vit_w / MERGE, p.n_vit_h / MERGE)
        {
            return Err(VisionError::Limits {
                detail: "patch geometry, token budget, or learned positions do not match".into(),
            });
        }

        let input = conv_pixels(&p.bf16)?;
        let cs = rope_table_neox_halves(p.n_vit_h, p.n_vit_w, 100.0);
        let rows = n / 9;

        // Move scratch out temporarily so `&self` helpers borrow `self.w` cleanly.
        let mut s = std::mem::take(&mut self.s);
        let res = (|| -> Result<Vec<u16>, VisionError> {
            s.patch.resize(n * d, 0.0);
            s.x.resize(n * d, 0.0);
            s.residual.resize(n * d, 0.0);
            s.h.resize(n * d, 0);
            s.h32.resize(n * d, 0.0);
            s.work.resize(n * d, 0);
            s.att.resize(n * d, 0);
            s.qkv.resize(n * 3 * d, 0);
            s.gate.resize(n * hp.ff, 0);
            s.up.resize(n * hp.ff, 0);
            s.act.resize(n * hp.ff, 0);
            s.pooled.resize(rows * d, 0);
            s.scaled.resize(rows * d, 0);
            s.pooled_norm.resize(rows * d, 0);

            gemm_f32(&input, &self.w.patch, (n, d, p.patch_len), &mut s.patch);
            for r in 0..n {
                let px = r % p.n_vit_w;
                let py = r / p.n_vit_w;
                let x_row = &mut s.x[r * d..(r + 1) * d];
                let p_row = &s.patch[r * d..(r + 1) * d];
                let pos_x = &self.w.pos[px * d..(px + 1) * d];
                let pos_y = &self.w.pos[(hp.pos_rows + py) * d..(hp.pos_rows + py + 1) * d];
                for c in 0..d {
                    x_row[c] = (p_row[c] + pos_x[c]) + pos_y[c];
                }
            }

            for l in 0..hp.n_layer {
                let name = |stem: &str| format!("v.blk.{l}.{stem}.weight");
                rms_norm_f32_to_bf16(&s.x, self.gain(&name("ln1"))?, hp.eps, n, d, &mut s.h);
                for (stem, col) in [("attn_q", 0), ("attn_k", d), ("attn_v", 2 * d)] {
                    self.run_linear(
                        &name(stem),
                        &s.h,
                        (n, d, d),
                        &mut s.work,
                        &mut s.tmp,
                        &mut s.a_f32,
                    )?;
                    for r in 0..n {
                        s.qkv[r * 3 * d + col..r * 3 * d + col + d]
                            .copy_from_slice(&s.work[r * d..(r + 1) * d]);
                    }
                }
                for (stem, col) in [("attn_q_norm", 0), ("attn_k_norm", d)] {
                    head_rms_norm_bf16(
                        &mut s.qkv,
                        self.gain(&name(stem))?,
                        hp.eps,
                        n,
                        3 * d,
                        col,
                        hp.n_head,
                        HEAD_DIM,
                    );
                }
                head_rms_norm_bf16(
                    &mut s.qkv,
                    &self.w.head_ones,
                    hp.eps,
                    n,
                    3 * d,
                    2 * d,
                    hp.n_head,
                    HEAD_DIM,
                );
                rope2d_inplace(&mut s.qkv, &cs, n, 3 * d, 0, d, hp.n_head, HEAD_DIM);
                attn_noncausal_bf16(
                    &s.qkv,
                    n,
                    3 * d,
                    0,
                    d,
                    2 * d,
                    hp.n_head,
                    HEAD_DIM,
                    1.0,
                    &mut s.att,
                    &mut s.attn_f32,
                );
                self.run_post(
                    &name("attn_out"),
                    &name("attn_post_norm"),
                    &s.att,
                    (n, d),
                    &mut s.tmp,
                    &mut s.raw,
                    &mut s.h32,
                    &mut s.a_f32,
                )?;
                for i in 0..n * d {
                    s.residual[i] = s.x[i] + s.h32[i];
                }

                rms_norm_f32_to_bf16(
                    &s.residual,
                    self.gain(&name("ln2"))?,
                    hp.eps,
                    n,
                    d,
                    &mut s.h,
                );
                self.run_linear(
                    &name("ffn_gate"),
                    &s.h,
                    (n, hp.ff, d),
                    &mut s.gate,
                    &mut s.tmp,
                    &mut s.a_f32,
                )?;
                self.run_linear(
                    &name("ffn_up"),
                    &s.h,
                    (n, hp.ff, d),
                    &mut s.up,
                    &mut s.tmp,
                    &mut s.a_f32,
                )?;
                for i in 0..n * hp.ff {
                    let g = bf16_to_f32(s.gate[i]);
                    let u = bf16_to_f32(s.up[i]);
                    let act_g = if hp.gelu_tanh {
                        gelu_tanh(g)
                    } else {
                        g / (1.0 + (-1.702 * g).exp())
                    };
                    s.act[i] = f32_to_bf16(act_g * u);
                }
                self.run_post(
                    &name("ffn_down"),
                    &name("ffn_post_norm"),
                    &s.act,
                    (n, hp.ff),
                    &mut s.tmp,
                    &mut s.raw,
                    &mut s.h32,
                    &mut s.a_f32,
                )?;
                for i in 0..n * d {
                    s.x[i] = s.residual[i] + s.h32[i];
                }
            }

            // 3×3 raster mean pool (`vis_pool_order_f32`).
            let cols = p.n_vit_w / 3;
            let inv9 = 1.0f32 / 9.0f32;
            for g in 0..rows {
                let top = (g / cols) * 3;
                let left = (g % cols) * 3;
                let dst = &mut s.pooled[g * d..(g + 1) * d];
                for (c, out_slot) in dst.iter_mut().enumerate().take(d) {
                    let mut acc = 0.0f32;
                    for cell in 0..9 {
                        let src = ((top + cell / 3) * p.n_vit_w + left + cell % 3) * d + c;
                        let v = bf16_to_f32(f32_to_bf16(s.x[src]));
                        acc = if cell == 0 { v } else { acc + v };
                    }
                    *out_slot = f32_to_bf16(acc * inv9);
                }
            }

            let sqrt_d = (d as f32).sqrt();
            for i in 0..rows * d {
                s.scaled[i] = f32_to_bf16(bf16_to_f32(s.pooled[i]) * sqrt_d);
            }
            let pooled_src = if self.standardize {
                for r in 0..rows {
                    for c in 0..d {
                        let v = bf16_to_f32(s.scaled[r * d + c]);
                        s.pooled[r * d + c] =
                            f32_to_bf16((v - self.w.std_bias[c]) * self.w.std_scale[c]);
                    }
                }
                &s.pooled
            } else {
                &s.scaled
            };
            rms_norm_bf16(
                pooled_src,
                &self.w.ones,
                hp.eps,
                rows,
                d,
                &mut s.pooled_norm,
            );
            let mut out_rows = vec![0u16; rows * hp.out_dim];
            self.run_linear(
                "mm.input_projection.weight",
                &s.pooled_norm,
                (rows, hp.out_dim, d),
                &mut out_rows,
                &mut s.tmp,
                &mut s.a_f32,
            )?;
            Ok(out_rows)
        })();
        self.s = s;
        res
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
