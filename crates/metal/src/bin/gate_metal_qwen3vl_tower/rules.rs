//! The tower's own arithmetic, op by op: block 0 and the merger of the full-tap image against
//! host rules on our own tapped inputs (the CUDA tower gate's `host_rules`, for the Metal
//! chain's storage). The weights are the file's, narrowed as the loader narrows them
//! (`bloomery_metal::vision::narrowed_matrix`) and padded here by an independent hand; the
//! rules are the shared oracle's (`shared/vit_oracle.rs`, `shared/vit_attn_oracle.rs`):
//!
//! - the position rows and the rope bit for bit against the host's f32 rule (a fixed sequence
//!   of operations, each rounded on its own);
//! - every GEMM inside its f32 accumulation bound of the exact f64 dot (`k · 2^-24 · Σ|w x|`,
//!   and one rounding for the bias), on every row up to 256 and one in sixteen past them;
//! - the attention inside the bound of its f16 inputs (`vit_attn_oracle`'s: the weights'
//!   rounding, the stored value's rounding, the f32 sums);
//! - the LayerNorms and the GELUs within the f16 rounding plus the pipeline's f32 slack of
//!   exact f64;
//! - the residual adds bit for bit against the storing launch of the same GEMM: the fused
//!   launch accumulates into the stream (`fl(stream + acc)`), the bias went in first;
//! - the up projection's padded columns exactly zero.

use std::thread;

use bloomery_metal::device::MetalDevice;
use bloomery_metal::vision::Encoder;
use gguf::quant::{bf16_bits_to_f32, f32_to_f16_bits};
use vision::Patches;
use vision::arch::qwen3vl::tables::{MERGE, PAIRS, POS_SIDE, ROPE_BASE, RopeTable72, pos_rows};
use vision::arch::qwen3vl::{Hparams, names};

use super::attn_oracle;
use super::oracle::{self, Dot, f16_of, half};
use super::taps::Collect;

/// The host copies of the weights block 0 and the merger read: binary16 as the device holds it,
/// the up projection padded by hand.
struct HostW {
    pos: Vec<f32>,
    patch_w: Vec<u16>,
    patch_b: Vec<f32>,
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
    post_ln: (Vec<f32>, Vec<f32>),
    mm0_w: Vec<u16>,
    mm0_b: Vec<f32>,
    mm2_w: Vec<u16>,
    mm2_b: Vec<f32>,
}

pub(super) fn f32s(file: &gguf::Gguf, name: &str) -> Result<Vec<f32>, String> {
    let t = file
        .find(name)
        .ok_or_else(|| format!("tensor {name} is not in the encoder file"))?;
    let data = file.data(t).map_err(|e| e.to_string())?;
    if t.ty != gguf::GgmlType::F32 {
        return Err(format!(
            "tensor {name} is {}; a bias, a norm's gain or bias and the position table are f32",
            t.ty
        ));
    }
    Ok(data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn matrix(file: &gguf::Gguf, name: &str) -> Result<Vec<u16>, String> {
    bloomery_metal::vision::narrowed_matrix(file, name)
        .map(|(bits, _)| bits)
        .map_err(|e| e.to_string())
}

fn host_w(file: &gguf::Gguf, hp: &Hparams) -> Result<HostW, String> {
    use names as n;
    let ff_pad = hp.ff.next_multiple_of(64);
    let (first, second) = (
        matrix(file, &n::patch_embd_weight())?,
        matrix(file, &n::patch_embd_weight_second_frame())?,
    );
    let k_half = 3 * hp.patch * hp.patch;
    let patch_w: Vec<u16> = first
        .chunks_exact(k_half)
        .zip(second.chunks_exact(k_half))
        .flat_map(|(a, b)| a.iter().chain(b).copied())
        .collect();
    let mut up_w = matrix(file, &n::ffn_up_weight(0))?;
    up_w.resize(ff_pad * hp.dim, 0);
    let mut up_b = f32s(file, &n::ffn_up_bias(0))?;
    up_b.resize(ff_pad, 0.0);
    let down = matrix(file, &n::ffn_down_weight(0))?;
    let mut down_w = Vec::with_capacity(hp.dim * ff_pad);
    for row in down.chunks_exact(hp.ff) {
        down_w.extend_from_slice(row);
        down_w.resize(down_w.len() + ff_pad - hp.ff, 0);
    }
    let pair = |gain: &str, bias: &str| -> Result<(Vec<f32>, Vec<f32>), String> {
        Ok((f32s(file, gain)?, f32s(file, bias)?))
    };
    Ok(HostW {
        pos: f32s(file, &n::position_embd())?,
        patch_w,
        patch_b: f32s(file, &n::patch_embd_bias())?,
        ln1: pair(&n::ln1_weight(0), &n::ln1_bias(0))?,
        qkv_w: matrix(file, &n::attn_qkv_weight(0))?,
        qkv_b: f32s(file, &n::attn_qkv_bias(0))?,
        o_w: matrix(file, &n::attn_out_weight(0))?,
        o_b: f32s(file, &n::attn_out_bias(0))?,
        ln2: pair(&n::ln2_weight(0), &n::ln2_bias(0))?,
        up_w,
        up_b,
        down_w,
        down_b: f32s(file, &n::ffn_down_bias(0))?,
        post_ln: pair(&n::post_ln_weight(), &n::post_ln_bias())?,
        mm0_w: matrix(file, &n::mm0_weight())?,
        mm0_b: f32s(file, &n::mm0_bias())?,
        mm2_w: matrix(file, &n::mm2_weight())?,
        mm2_b: f32s(file, &n::mm2_bias())?,
    })
}

/// `f` over `0..n` on the machine's threads; the results in order.
fn par<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    let per = n.div_ceil(threads).max(1);
    thread::scope(|scope| {
        for (first, chunk) in out.chunks_mut(per).enumerate() {
            let f = &f;
            scope.spawn(move || {
                for (i, slot) in chunk.iter_mut().enumerate() {
                    *slot = Some(f(first * per + i));
                }
            });
        }
    });
    out.into_iter()
        .map(|slot| slot.expect("every slot is filled: the threads cover the whole range"))
        .collect()
}

/// What one bounded rule found: the values outside their bound, the values there are, and the
/// worst ratio of error to bound.
#[derive(Clone, Copy, Default)]
struct Count {
    outside: usize,
    of: usize,
    worst: f64,
    /// The first value outside the bound, for the line.
    first: Option<(usize, f64, f64, f64)>,
}

impl Count {
    fn see(&mut self, at: usize, got: f64, exact: f64, bound: f64) {
        let err = (got - exact).abs();
        self.of += 1;
        // Inside is a comparison that holds: `err > bound` is false for a NaN exact value or
        // bound, which would count the value as inside.
        let inside = err <= bound;
        if !got.is_finite() || !inside {
            self.outside += 1;
            self.first.get_or_insert((at, got, exact, bound));
        } else {
            self.worst = self.worst.max(err / bound);
        }
    }

    fn add(&mut self, o: Count) {
        self.outside += o.outside;
        self.of += o.of;
        self.worst = self.worst.max(o.worst);
        self.first = self.first.or(o.first);
    }

    fn line(&self, name: &str) -> bool {
        let pass = self.outside == 0;
        println!(
            "rule {name:<22} {} of {} values outside their bound, the worst at {:.3} of it  {}",
            self.outside,
            self.of,
            self.worst,
            verdict(pass)
        );
        if let Some((at, got, exact, bound)) = self.first {
            println!(
                "rule {name:<22} first outside: value {at} is {got:e}, the exact {exact:e}, the bound {bound:e}"
            );
        }
        pass
    }
}

/// Every row of `got` (rows of `n`, as many as it holds) against the exact f64 dot of its
/// activation row (`k` binary16 values, rows of `x` `k` apart) and a weight row, plus the bias.
fn gemm_rule(
    name: &str,
    x: &[u16],
    w: &[u16],
    bias: Option<&[f32]>,
    n: usize,
    k: usize,
    got: &[f32],
) -> bool {
    assert!(
        n > 0 && got.len().is_multiple_of(n),
        "{name}: {} values are not whole rows of {n}",
        got.len()
    );
    let (m, x_stride, got_stride) = (got.len() / n, k, n);
    let w64: Vec<f64> = w.iter().map(|&b| half(b)).collect();
    let x64: Vec<f64> = x.iter().map(|&b| half(b)).collect();
    // Rows past the first are not all read: every row up to 256, then one in sixteen.
    let rows: Vec<usize> = (0..m)
        .filter(|&i| i < 256 || i % 16 == 0 || i + 1 == m)
        .collect();
    let mut total = Count::default();
    for c in par(rows.len(), |r| {
        let i = rows[r];
        let xi = &x64[i * x_stride..][..k];
        let row = &got[i * got_stride..][..n];
        let mut c = Count::default();
        for (j, wj) in w64.chunks_exact(k).enumerate() {
            let (mut sum, mut abs) = (0.0f64, 0.0f64);
            for (a, b) in wj.iter().zip(xi) {
                let t = a * b;
                sum += t;
                abs += t.abs();
            }
            let d = Dot { sum, abs };
            let b = bias.map_or(0.0, |b| f64::from(b[j]));
            let bound = oracle::gemm_bound(k, &d, bias.map(|_| b));
            c.see(i * n + j, f64::from(row[j]), sum + b, bound);
        }
        c
    }) {
        total.add(c);
    }
    total.line(name)
}

/// Every row of `got` (binary16) against exact f64 LayerNorm of the row of `x`.
fn norm_rule(name: &str, x: &[f32], g: &(Vec<f32>, Vec<f32>), eps: f32, got: &[u16]) -> bool {
    let dim = g.0.len();
    let m = x.len() / dim;
    let mut total = Count::default();
    for c in par(m, |i| {
        let exact = oracle::layer_norm(&x[i * dim..][..dim], &g.0, &g.1, eps);
        let mut c = Count::default();
        for col in 0..dim {
            let at = i * dim + col;
            c.see(at, half(got[at]), exact.y[col], exact.bound[col]);
        }
        c
    }) {
        total.add(c);
    }
    total.line(name)
}

/// Every value of `got` (binary16) against exact f64 of the tanh GELU of the f32 `x`.
fn gelu_rule(name: &str, x: &[f32], got: &[u16]) -> bool {
    let mut total = Count::default();
    for c in par(x.len(), |at| {
        let exact = oracle::gelu(x[at]);
        let mut c = Count::default();
        c.see(at, half(got[at]), exact, oracle::gelu_bound(x[at], exact));
        c
    }) {
        total.add(c);
    }
    total.line(name)
}

/// The attention of `q`, `k`, `v` (binary16 rows of `heads · 72`) over `n` rows against its
/// exact f64 value, inside the attention oracle's bound.
fn attn_rule(name: &str, q: &[u16], k: &[u16], v: &[u16], heads: usize, got: &[u16]) -> bool {
    let head = 2 * PAIRS;
    let n = q.len() / (heads * head);
    let rows = attn_oracle::Rows {
        n,
        heads,
        head,
        q: q.to_vec(),
        k: k.to_vec(),
        v: v.to_vec(),
    };
    let exact = attn_oracle::exact(&rows, &(0..n).collect::<Vec<usize>>());
    let vmax = attn_oracle::vmax(&rows);
    let width = heads * head;
    let mut total = Count::default();
    for c in par(n * heads, |pair| {
        let (i, h) = (pair / heads, pair % heads);
        let bound = attn_oracle::bound(n, vmax[h]);
        let mut c = Count::default();
        for d in 0..head {
            let at = i * width + h * head + d;
            c.see(at, half(got[at]), exact[pair * head + d], bound);
        }
        c
    }) {
        total.add(c);
    }
    total.line(name)
}

/// A bit-exact rule: `got` equals `want` everywhere.
fn exact_rule<T: PartialEq>(name: &str, got: impl AsRef<[T]>, want: impl AsRef<[T]>) -> bool {
    let (got, want) = (got.as_ref(), want.as_ref());
    let differ =
        got.iter().zip(want).filter(|(a, b)| a != b).count() + got.len().abs_diff(want.len());
    let pass = differ == 0;
    println!(
        "rule {name:<22} bit-exact: {differ} of {} differ  {}",
        want.len(),
        verdict(pass)
    );
    pass
}

/// `f32` rows through a rule of one f32 add a value, each rounded on its own: `y[i] = f(before[i],
/// operand[i % operand.len()])` — a column vector (a bias) repeated by every row, or a tensor
/// of the rows' own shape (a GEMM's output the epilogue adds).
fn fused(before: &[f32], operand: &[f32], f: impl Fn(f32, f32) -> f32) -> Vec<f32> {
    before
        .iter()
        .enumerate()
        .map(|(i, &a)| f(a, operand[i % operand.len()]))
        .collect()
}

fn verdict(pass: bool) -> &'static str {
    if pass { "PASS" } else { "FAIL" }
}

/// The rules over one encode of `patches` (`grid` its patch grid) on the full-tap image; the
/// count of rule lines when every one passed.
pub fn run(
    enc: &mut Encoder,
    device: &MetalDevice,
    file: &gguf::Gguf,
    hp: &Hparams,
    patches: &Patches,
    grid: (usize, usize),
) -> Result<usize, String> {
    let want: Vec<String> = [
        "pos",
        "embed.patch.raw",
        "embed.patch",
        "embed",
        "blk0.norm1",
        "blk0.qkv",
        "blk0.qrot",
        "blk0.krot",
        "blk0.sdpa",
        "blk0.attn.raw",
        "blk0.attn",
        "blk0.resid1",
        "blk0.norm2",
        "blk0.up",
        "blk0.act",
        "blk0.mlp.raw",
        "blk0.mlp",
        "blk0",
        &format!("blk{}", hp.n_layer - 1),
        "vit",
        "merger.pre",
        "merger.h",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    let mut sink = Collect::new(want.into_iter().collect(), true);
    let encoded = enc
        .encode_tapped(device, patches, &mut sink)
        .map_err(|e| e.to_string())?;
    let out = encoded.rows().to_vec();
    let w = host_w(file, hp)?;
    let (dim, ff_pad, n) = (hp.dim, hp.ff.next_multiple_of(64), grid.0 * grid.1);
    let (n_tok, merged) = (n / 4, 4 * dim);
    let t = &sink;
    let get = |name: &str| -> Result<Vec<f32>, String> { Ok(t.widened(name)?.to_vec()) };
    let get_bits = |name: &str| -> Result<Vec<u16>, String> { Ok(t.bits(name)?.to_vec()) };
    println!(
        "rules: block 0 and the merger of a {n}-patch image ({n_tok} tokens), {} dispatches in {} command buffers",
        encoded.dispatches(),
        encoded.buffers()
    );
    let (mut ok, mut rules) = (true, 0);
    let mut rule = |pass: bool| {
        rules += 1;
        ok &= pass;
    };

    // The position rows: the table resized to the grid, bit for bit.
    let pos = get("pos")?;
    rule(exact_rule(
        "pos rows",
        bits(&pos),
        bits(&pos_rows(&w.pos, POS_SIDE, dim, grid)),
    ));

    // The patch embedding: the patches as binary16 (bf16 widened, then rounded once), the two
    // temporal kernels as one `[dim, 1536]` weight.
    let k_patch = 2 * 3 * hp.patch * hp.patch;
    let x16: Vec<u16> = patches
        .bf16
        .iter()
        .map(|&b| f32_to_f16_bits(bf16_bits_to_f32(b)))
        .collect();
    let raw = get("embed.patch.raw")?;
    rule(gemm_rule(
        "embed.raw",
        &x16,
        &w.patch_w,
        None,
        dim,
        k_patch,
        &raw,
    ));
    rule(exact_rule(
        "embed epi (bias)",
        bits(&get("embed.patch")?),
        bits(&fused(&raw, &w.patch_b, |a, b| a + b)),
    ));
    rule(exact_rule(
        "embed (residual)",
        bits(&get("embed")?),
        bits(&fused(
            &fused(&pos, &w.patch_b, |a, b| a + b),
            &raw,
            |a, b| a + b,
        )),
    ));

    // Block 0.
    let embed = get("embed")?;
    let norm1 = get_bits("blk0.norm1")?;
    rule(norm_rule("blk0.norm1", &embed, &w.ln1, hp.eps, &norm1));
    let qkv = get("blk0.qkv")?;
    rule(gemm_rule(
        "blk0.wqkv",
        &norm1,
        &w.qkv_w,
        Some(&w.qkv_b),
        3 * dim,
        dim,
        &qkv,
    ));
    let (qrot, krot) = (get_bits("blk0.qrot")?, get_bits("blk0.krot")?);
    let table = RopeTable72::in_merge_order(grid.0, grid.1, MERGE, ROPE_BASE);
    let mut want_q = vec![0u16; n * dim];
    let mut want_k = vec![0u16; n * dim];
    let mut v16 = vec![0u16; n * dim];
    for p in 0..n {
        let row = &qkv[p * 3 * dim..][..3 * dim];
        for h in 0..hp.n_head {
            for part in 0..3 {
                let base = h * 2 * PAIRS;
                let x = &row[part * dim + base..][..2 * PAIRS];
                let (want, turned) = match part {
                    0 => (&mut want_q[p * dim + base..], true),
                    1 => (&mut want_k[p * dim + base..], true),
                    _ => (&mut v16[p * dim + base..], false),
                };
                if !turned {
                    want[..2 * PAIRS]
                        .copy_from_slice(&x.iter().map(|&v| f16_of(v)).collect::<Vec<_>>());
                    continue;
                }
                for j in 0..PAIRS {
                    let (c, s) = (
                        table.cs[2 * (p * PAIRS + j)],
                        table.cs[2 * (p * PAIRS + j) + 1],
                    );
                    let (y1, y2) = oracle::rope_pair(x[j], x[j + PAIRS], c, s);
                    want[j] = f16_of(y1);
                    want[j + PAIRS] = f16_of(y2);
                }
            }
        }
    }
    rule(exact_rule("blk0.rope q", &qrot, &want_q));
    rule(exact_rule("blk0.rope k", &krot, &want_k));
    let sdpa = get_bits("blk0.sdpa")?;
    rule(attn_rule("blk0.sdpa", &qrot, &krot, &v16, hp.n_head, &sdpa));
    let o_raw = get("blk0.attn.raw")?;
    rule(gemm_rule("blk0.wo", &sdpa, &w.o_w, None, dim, dim, &o_raw));
    rule(exact_rule(
        "blk0.attn (bias)",
        bits(&get("blk0.attn")?),
        bits(&fused(&o_raw, &w.o_b, |a, b| a + b)),
    ));
    let resid1 = get("blk0.resid1")?;
    rule(exact_rule(
        "blk0 resid1 (residual)",
        bits(&resid1),
        bits(&fused(
            &fused(&embed, &w.o_b, |a, b| a + b),
            &o_raw,
            |a, b| a + b,
        )),
    ));
    let norm2 = get_bits("blk0.norm2")?;
    rule(norm_rule("blk0.norm2", &resid1, &w.ln2, hp.eps, &norm2));
    let up = get("blk0.up")?;
    rule(gemm_rule(
        "blk0.up (padded)",
        &norm2,
        &w.up_w,
        Some(&w.up_b),
        ff_pad,
        dim,
        &up,
    ));
    let pad_zero = up
        .chunks_exact(ff_pad)
        .all(|r| r[hp.ff..].iter().all(|&v| v == 0.0));
    println!(
        "rule {:<22} columns {}..{ff_pad} are exactly zero: {}",
        "blk0.up padding",
        hp.ff,
        verdict(pad_zero)
    );
    rule(pad_zero);
    let act = get_bits("blk0.act")?;
    rule(gelu_rule("blk0.gelu_tanh", &up, &act));
    let d_raw = get("blk0.mlp.raw")?;
    rule(gemm_rule(
        "blk0.down",
        &act,
        &w.down_w,
        None,
        dim,
        ff_pad,
        &d_raw,
    ));
    rule(exact_rule(
        "blk0.mlp (bias)",
        bits(&get("blk0.mlp")?),
        bits(&fused(&d_raw, &w.down_b, |a, b| a + b)),
    ));
    let blk0 = get("blk0")?;
    rule(exact_rule(
        "blk0 resid2 (residual)",
        bits(&blk0),
        bits(&fused(
            &fused(&resid1, &w.down_b, |a, b| a + b),
            &d_raw,
            |a, b| a + b,
        )),
    ));

    // The final norm and the merger.
    let last = get(&format!("blk{}", hp.n_layer - 1))?;
    let vit = get_bits("vit")?;
    rule(norm_rule("post_ln", &last, &w.post_ln, hp.eps, &vit));
    let m_pre = get("merger.pre")?;
    rule(gemm_rule(
        "merger.mm0",
        &vit,
        &w.mm0_w,
        Some(&w.mm0_b),
        merged,
        merged,
        &m_pre,
    ));
    let m_h = get_bits("merger.h")?;
    rule(gelu_rule("merger gelu_tanh", &m_pre, &m_h));
    rule(gemm_rule(
        "merger.mm2",
        &m_h,
        &w.mm2_w,
        Some(&w.mm2_b),
        hp.out_dim,
        merged,
        &out,
    ));
    if ok {
        Ok(rules)
    } else {
        Err("a rule of block 0 or the merger failed (the rule lines above)".to_string())
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[cfg(test)]
mod tests {
    use super::Count;

    /// A value is inside its bound only when its error is a number at most the bound: a NaN exact
    /// value or bound (an `err > bound` that is false) and a NaN or infinite result are outside.
    #[test]
    fn only_a_number_within_the_bound_is_inside() {
        let mut c = Count::default();
        c.see(0, 1.0, 1.0, 0.5);
        c.see(1, 1.4, 1.0, 0.5);
        c.see(2, 1.5, 1.0, 0.5);
        assert_eq!((c.outside, c.of), (0, 3), "an error at the bound is inside");
        assert!(c.first.is_none());
        let mut c = Count::default();
        c.see(0, 1.0, f64::NAN, 0.5);
        c.see(1, 1.0, 1.0, f64::NAN);
        c.see(2, f64::NAN, 1.0, 0.5);
        c.see(3, f64::INFINITY, 1.0, 0.5);
        c.see(4, 2.0, 1.0, 0.5);
        assert_eq!((c.outside, c.of), (5, 5));
        let (at, _, exact, _) = c.first.expect("the first value outside is kept");
        assert!(at == 0 && exact.is_nan(), "{at} {exact}");
    }
}
