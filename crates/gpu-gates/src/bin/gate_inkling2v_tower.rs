//! GPU gate for Inkling 2 Mini's image tower on the card (`bloomery_gpu_vision::inkling2v`, the
//! `inkling2v` projector): the whole chain from an image's patches to the rows the text model reads,
//! against llama.cpp mainline's mtmd graph (the sets of `just dump-ref-ivis`: the 27 nodes
//! `patch_embd`, `embeddings`, `pre_ln`, `layer_out-0` to `layer_out-22` and `projected` of five
//! images, dumped from a CUDA build with a CPU twin), and every kernel of block 0 and of the
//! merger against its host rule.
//!
//! The oracle's nodes are the patches in the raster order of the patch grid (the class row first
//! in every node but `patch_embd` and `projected`); ours run in merge order, so each node is mapped
//! to the oracle's order ([`to_raster`], `refset::clefvis::inkling_block_row`) before it is
//! compared. `projected` is in the same order on both sides.
//!
//! Per image of the set, in chain order (the first failing line names the earliest op):
//! 1. The plan: the padded size and the token grid of `vision::arch::inkling2v::preprocess` against
//!    the set's `# image` line (the pixels are the host module's own test against set A).
//! 2. The 27 nodes: `rms(ours − ref) / rms(ref)` at most the node's pin ([`band`]); at each
//!    `layer_out` the class row's own distance at most [`CLS_BAND`] (a class coordinate error is
//!    buried in the mean of the other rows); at `projected` the least row cosine at least
//!    [`COS_MIN`]. The controls are printed beside each line, not gated: the reference's CPU twin
//!    against its CUDA run, the reference rounded to bf16 against itself, and our encode against
//!    our encode with the last bit of one patch value in sixteen flipped. On an image with padding,
//!    the rows wholly inside the padding are reported apart.
//! 3. Launches per image, two plain encodes bit-identical to each other and to the tapped run.
//!
//! On the full-tap image (`FULL`), the kernels this tower adds, and the shared ones it calls,
//! against their host rules on our own tapped inputs (the RoPE and the attention have no rule
//! here: the pins on the nodes and the FAIL-first mutants of the round cover them): the
//! position rows and the embedding sum bit for bit, the f32 LayerNorms bit for bit against
//! [`bloomery_gpu_vision::layer_norm::layer_norm_f32_ref`], every GEMM inside its
//! accumulation-order bound against the file's own matrices (the query and key as the file holds
//! them, each head's values re-ordered by the rule this gate states itself), the scaled residuals
//! inside the bound of
//! [`bloomery_gpu_vision::gemm_bf16::scaled_bound`], the exact GELUs inside their erf bound and
//! the merger's narrowing bit for bit.
//!
//! Then once: an encode does not depend on the larger image encoded before it in the reused
//! buffers; the bytes on the card equal the card figure. `--time` runs none of that: it times the
//! 1280x720 tower and the GEMM and attention shapes it is made of (the sitting's one measurement,
//! under the lease through `tools/ref/time-gate.sh`).

#[cfg(feature = "vision")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_inkling2v_tower", gate::run())
}

#[cfg(feature = "vision")]
#[path = "shared/vision_rules.rs"]
#[allow(
    dead_code,
    reason = "shared by the tower gates; each runs a part of it"
)]
mod vision_rules;

#[cfg(feature = "vision")]
#[path = "shared/vision_taps.rs"]
#[allow(
    dead_code,
    reason = "shared by the tower gates; each runs a part of it"
)]
mod vision_taps;

#[cfg(feature = "vision")]
mod gate {
    use std::collections::{HashMap, HashSet};
    use std::time::Instant;

    use super::vision_rules::{Count, erf_check, exact_check, gemm_check, par_rows};
    use super::vision_taps::{
        HostFile, dist_f32, eager_twice, floor, nudge, read_image, reuse_after_largest, to_f32,
    };
    use bloomery_gpu_gates::{GateError, checks_failed, verdict};
    use bloomery_gpu_vision::attn::{AttnArgs, AttnKernels, HEAD_DIM, QkvLayout};
    use bloomery_gpu_vision::chain::TapSink;
    use bloomery_gpu_vision::gemm_bf16::{
        Epilogue, GemmArgs, GemmKernels, ScaledArgs, gemm_ref, scaled_bound,
    };
    use bloomery_gpu_vision::inkling2v::{Encoder, scratch_bytes_of, weight_bytes_of};
    use bloomery_gpu_vision::layer_norm::layer_norm_f32_ref;
    use bloomery_gpu_vision::pos_half::pos_half_ref;
    use bloomery_gpu_vision::{bf16_f32, f32_bf16};
    use cuda_core::DeviceBuffer;
    use gguf::Gguf;
    use refset::arch::inkling2::vis::{MMPROJ, TAPS};
    use refset::clefvis::{ClefvisSet, inkling_block_row, inkling_tap_names};
    use vision::Patches;
    use vision::arch::inkling2v::{Hparams, POS_SIDE, TokenLimits, names as n, preprocess};

    const NAME: &str = "gate_inkling2v_tower";
    const TAPS_SET: &str = "ref_inkling2_vis_taps";
    const TAPS_CPU_SET: &str = "ref_inkling2_vis_taps.cpu";
    /// The set's image whose kernels the host rules run on: in the budget and a multiple of 40, so
    /// no padding touches it; 641 rows with the class row.
    const FULL: &str = "vis-640x400";
    /// The set's image with the most tokens, the one encoded before a smaller one to show the
    /// reused buffers carry nothing over.
    const LARGEST: &str = "free-1280x720";
    /// The card figures of the file's tower: the weights from its tensor table (`card::weights`:
    /// the file's 641,781,760 B of tensor data less the f32 patch kernel narrowed to bf16,
    /// 1,024·1,200 values at 2 B), the scratch at the 4,096-token limit (`card::ScratchLens`:
    /// 16,384 patches; two f32 streams and the RoPE table, the rest bf16). The tower's own load
    /// refuses an upload or an allocation that differs; the first card run (RTX 5090, 2026-12-04)
    /// printed `weights on the card 639324160 B; activations 565733632 B at 4096 tokens; 191
    /// launches per image`, the three values below.
    const WEIGHT_BYTES: u64 = 639_324_160;
    const SCRATCH_BYTES: u64 = 565_733_632;
    /// Launches of an image: the patch GEMM, the position rows, the class row's stream and the
    /// front norm, eight per block of 23, the merger's three.
    const LAUNCHES: usize = 191;
    /// The class row's pin at every `layer_out`: its distance from the reference's.
    /// PIN(2026-12-04): fixed before the first card run from the numpy emulation of this chain
    /// (`specs/ivis2/out/tools/emu_card.py`, run against the set's three images vis-640x400,
    /// pad-641x401 and free-1280x720): the emulated class row is within 0.0004 of the reference at
    /// every `layer_out`, so 0.0015 leaves 3.7x; the emulated chain with the class coordinate
    /// (1, 1) for (0, 0) is at least 0.0025 from it, so the pin is below the weakest mutant.
    const CLS_BAND: f64 = 0.0015;
    /// The least row cosine of `projected`.
    /// PIN(2026-12-04): the spec's §5 start value; the emulated chain's least row cosine is 0.994.
    const COS_MIN: f64 = 0.98;
    /// The pin of a node: the largest `rms(ours − ref) / rms(ref)` it passes.
    /// PIN(2026-12-04): fixed before the first card run from the numpy emulation of this chain
    /// (same run as [`CLS_BAND`]). Emulated distances, worst of the three images: `patch_embd`
    /// and `embeddings` 0.0021 (free-1280x720), `pre_ln` 0.0011; `layer_out-0` 0.0029, `-5`
    /// 0.0084, `-11` 0.0133, `-17` 0.0228, `-22` 0.0308; `projected` 0.0266. The pins: 0.003 for
    /// the three front nodes (1.4x the worst emulated, `pre_ln` 2.7x), `projected` 0.05 (1.9x;
    /// the spec's §5 start value is 0.06 and the bf16 chain's 0.08 is not needed), and for
    /// `layer_out-b` a line from 0.006 at block 0 to 0.05 at block 22 (1.6x to 2.1x the emulation
    /// at every block it was run at).
    /// The emulated mutants are all above these pins at the node that must catch them: no `ls`
    /// multiply 11.4 at `layer_out-0`; no query/key permutation 0.29 at `layer_out-0`; no w/h
    /// swap of the RoPE table 0.017 at `layer_out-0` (pin 0.006) and 0.46 at `layer_out-5`.
    fn band(node: &str) -> f64 {
        match node {
            "patch_embd" | "embeddings" | "pre_ln" => 0.003,
            "projected" => 0.05,
            _ => {
                let b: f64 = node
                    .strip_prefix("layer_out-")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| panic!("{node}: not a node of the tower's list"));
                0.006 + (0.05 - 0.006) * b / 22.0
            }
        }
    }

    // ------------------------------------------------------------ taps

    /// Collects the named tensors of one encode, an f32 one as f32.
    struct Sink {
        want: HashSet<String>,
        b16: HashMap<String, Vec<u16>>,
        f32s: HashMap<String, Vec<f32>>,
    }

    impl Sink {
        fn new(want: HashSet<String>) -> Sink {
            Sink {
                want,
                b16: HashMap::new(),
                f32s: HashMap::new(),
            }
        }

        fn f32(&self, k: &str) -> Result<&Vec<f32>, GateError> {
            Ok(self
                .f32s
                .get(k)
                .ok_or_else(|| format!("f32 tap {k} was not taken"))?)
        }

        fn bf16(&self, k: &str) -> Result<&Vec<u16>, GateError> {
            Ok(self
                .b16
                .get(k)
                .ok_or_else(|| format!("bf16 tap {k} was not taken"))?)
        }

        /// A node of either storage, as f32.
        fn any(&self, k: &str) -> Result<Vec<f32>, GateError> {
            if let Some(v) = self.f32s.get(k) {
                return Ok(v.clone());
            }
            Ok(to_f32(self.bf16(k)?))
        }
    }

    impl TapSink for Sink {
        fn wants(&self, name: &str) -> bool {
            self.want.contains(name)
        }
        fn take(&mut self, name: &str, _cols: usize, bits: Vec<u16>) {
            self.b16.insert(name.to_string(), bits);
        }
        fn take_f32(&mut self, name: &str, _cols: usize, values: Vec<f32>) {
            self.f32s.insert(name.to_string(), values);
        }
    }

    /// The nodes the oracle's set holds, by the names the tower taps them under.
    fn oracle_nodes() -> Vec<String> {
        inkling_tap_names()
    }

    /// Every tap the host rules read, besides the oracle's nodes.
    fn rule_taps() -> Vec<&'static str> {
        vec![
            "pos",
            "blk0.norm1",
            "blk0.wqkv",
            "blk0.sdpa",
            "blk0.resid1",
            "blk0.norm2",
            "blk0.up",
            "blk0.act",
            "merger.in",
            "mm1.pre",
            "mm1",
        ]
    }

    // ------------------------------------------------------------ row order

    /// The oracle's raster order of `card`'s rows of `dim` values: the first `lead` rows (the class
    /// row) stay, each patch row `(y, x)` of the grid comes from the card's merge-order row.
    fn to_raster(
        card: &[f32],
        dim: usize,
        (h, w): (usize, usize),
        lead: usize,
    ) -> Result<Vec<f32>, GateError> {
        if card.len() != (lead + h * w) * dim {
            return Err(format!(
                "{} values for {lead} lead rows and {h}x{w} patches of {dim}",
                card.len()
            )
            .into());
        }
        let mut out = vec![0.0f32; card.len()];
        out[..lead * dim].copy_from_slice(&card[..lead * dim]);
        for y in 0..h {
            for x in 0..w {
                let dst = (lead + y * w + x) * dim;
                let src = (lead + inkling_block_row(w, y, x)) * dim;
                out[dst..dst + dim].copy_from_slice(&card[src..src + dim]);
            }
        }
        Ok(out)
    }

    /// `rms(ours − ref) / rms(ref)` over the given rows of `width` values.
    fn rows_dist(ours: &[f32], refv: &[f32], width: usize, rows: &[usize]) -> f64 {
        let (mut sd, mut sr) = (0.0f64, 0.0f64);
        for &r in rows {
            for c in 0..width {
                let (a, b) = (
                    f64::from(ours[r * width + c]),
                    f64::from(refv[r * width + c]),
                );
                sd += (a - b) * (a - b);
                sr += b * b;
            }
        }
        (sd / sr).sqrt()
    }

    /// The least and the median cosine between the rows of `a` and `b`.
    fn row_cos(a: &[f32], b: &[f32], width: usize) -> (f64, f64) {
        let mut v: Vec<f64> = a
            .chunks_exact(width)
            .zip(b.chunks_exact(width))
            .map(|(x, y)| {
                let (mut dot, mut nx, mut ny) = (0.0f64, 0.0f64, 0.0f64);
                for (&p, &q) in x.iter().zip(y) {
                    let (p, q) = (f64::from(p), f64::from(q));
                    dot += p * q;
                    nx += p * p;
                    ny += q * q;
                }
                dot / (nx.sqrt() * ny.sqrt())
            })
            .collect();
        v.sort_by(f64::total_cmp);
        (v[0], v[v.len() / 2])
    }

    // ------------------------------------------------------------ host weights

    /// The file's index, inside a head of 64 values, of the value the card holds at `r`: the card's
    /// first half holds the file's even values and its second half the odd ones, so the kernel's
    /// `(j, j + 32)` rotation is the file's adjacent-pair one. Stated here from the definition, not
    /// read from the tower.
    fn file_index(r: usize) -> usize {
        if r < 32 { 2 * r } else { 2 * (r - 32) + 1 }
    }

    /// The host copies of the weights the position rows, block 0 and the merger read: the matrices
    /// as the card holds them (the query's and key's rows in the card's order), the vectors f32.
    struct HostW {
        pos: Vec<f32>,
        cls: Vec<f32>,
        cls_pos: Vec<f32>,
        pre_ln: (Vec<f32>, Vec<f32>),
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
        mm1_w: Vec<u16>,
        mm2_w: Vec<u16>,
    }

    fn host_w(file: &Gguf, dim: usize) -> Result<HostW, GateError> {
        let hf = HostFile(file);
        let (b16, f32s) = (|name: String| hf.bf16(name), |name: String| hf.f32s(name));
        let head = |o: usize| o - o % HEAD_DIM + file_index(o % HEAD_DIM);
        let rows = |m: &[u16]| -> Vec<u16> {
            (0..dim)
                .flat_map(|o| m[head(o) * dim..(head(o) + 1) * dim].iter().copied())
                .collect()
        };
        let vals = |v: &[f32]| -> Vec<f32> { (0..dim).map(|o| v[head(o)]).collect() };
        let mut qkv_w = rows(&b16(n::attn_q_weight(0))?);
        qkv_w.extend(rows(&b16(n::attn_k_weight(0))?));
        qkv_w.extend(b16(n::attn_v_weight(0))?);
        let mut qkv_b = vals(&f32s(n::attn_q_bias(0))?);
        qkv_b.extend(vals(&f32s(n::attn_k_bias(0))?));
        qkv_b.extend(f32s(n::attn_v_bias(0))?);
        Ok(HostW {
            pos: f32s(n::position_embd())?,
            cls: f32s(n::class_embd())?,
            cls_pos: f32s(n::class_position_embd())?,
            pre_ln: (f32s(n::pre_ln_weight())?, f32s(n::pre_ln_bias())?),
            ln1: (f32s(n::ln1_weight(0))?, f32s(n::ln1_bias(0))?),
            qkv_w,
            qkv_b,
            o_w: b16(n::attn_out_weight(0))?,
            o_b: f32s(n::attn_out_bias(0))?,
            ls1: f32s(n::ls1_weight(0))?,
            ln2: (f32s(n::ln2_weight(0))?, f32s(n::ln2_bias(0))?),
            up_w: b16(n::ffn_up_weight(0))?,
            up_b: f32s(n::ffn_up_bias(0))?,
            down_w: b16(n::ffn_down_weight(0))?,
            down_b: f32s(n::ffn_down_bias(0))?,
            ls2: f32s(n::ls2_weight(0))?,
            mm1_w: b16(n::mm1_weight())?,
            mm2_w: b16(n::mm2_weight())?,
        })
    }

    // ------------------------------------------------------------ op rules

    /// A bit-exact rule over f32 values.
    fn exact_f32(name: &str, got: &[f32], want: &[f32]) -> bool {
        let differ = got
            .iter()
            .zip(want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
            + got.len().abs_diff(want.len());
        let pass = differ == 0;
        println!(
            "rule {name:<17} bit-exact: {differ} of {} differ  {}",
            want.len(),
            verdict(pass)
        );
        pass
    }

    /// LayerNorm of every row of `x` (f32 rows of the gain's width) by the host rule.
    fn norm_rows_f32(x: &[f32], g: &(Vec<f32>, Vec<f32>), eps: f32) -> Vec<f32> {
        x.chunks_exact(g.0.len())
            .flat_map(|r| layer_norm_f32_ref(r, &g.0, &g.1, eps))
            .collect()
    }

    /// One scaled residual GEMM against its exact value: every output inside
    /// [`scaled_bound`] of `resid + scale·(a·bᵀ + bias)`.
    #[allow(
        clippy::too_many_arguments,
        reason = "one GEMM's operands and shape, as the kernel takes them"
    )]
    fn scaled_check(
        name: &str,
        a: &[u16],
        w: &[u16],
        (bias, scale): (&[f32], &[f32]),
        resid: &[f32],
        (m, n, k): (usize, usize, usize),
        got: &[f32],
    ) -> bool {
        let c = par_rows(m, |i| {
            let mut c = Count::default();
            for j in 0..n {
                let (s, mag) = gemm_ref(a, w, None, k, i, j);
                let (bv, sc, rv) = (
                    f64::from(bias[j]),
                    f64::from(scale[j]),
                    f64::from(resid[i * n + j]),
                );
                let exact = rv + sc * (s + bv);
                let bound = scaled_bound(k, mag, bv, sc, rv);
                let g = f64::from(got[i * n + j]);
                c.outside += usize::from((g - exact).abs() > bound);
                c.differ += usize::from(got[i * n + j] != exact as f32);
            }
            c
        });
        let pass = c.outside == 0;
        println!(
            "rule scaled {name:<12} m {m} n {n} k {k}: outside the bound {} of {}, differ from the exact rounding {} ({:.5})  {}",
            c.outside,
            m * n,
            c.differ,
            c.differ as f64 / (m * n) as f64,
            verdict(pass)
        );
        pass
    }

    /// Every kernel of the embedding, block 0 and the merger on the full-tap image, on our own
    /// tapped inputs.
    #[allow(
        clippy::too_many_lines,
        reason = "one rule per op of the chain, in chain order"
    )]
    fn host_rules(
        hp: &Hparams,
        w: &HostW,
        t: &Sink,
        patches_n: usize,
        grid: (usize, usize),
    ) -> Result<bool, GateError> {
        let (dim, ff, out, merged) = (hp.dim, hp.ff, hp.out_dim, hp.merged());
        let rows = patches_n + 1;
        let n_tok = patches_n / (hp.merge * hp.merge);
        let mut ok = true;

        ok &= exact_check(
            "pos rows",
            t.bf16("pos")?,
            &pos_half_ref(&w.pos, POS_SIDE, dim, grid),
        );
        // The stream's first rows: the class row's two vectors added, each patch row's f32 GEMM
        // row plus its bf16 position row, one f32 add each.
        let (patch_embd, embeddings) = (t.f32("patch_embd")?, t.f32("embeddings")?);
        let pos = t.bf16("pos")?;
        let mut want: Vec<f32> = w.cls.iter().zip(&w.cls_pos).map(|(a, b)| a + b).collect();
        want.extend(
            patch_embd
                .iter()
                .zip(pos)
                .map(|(&acc, &p)| acc + bf16_f32(p)),
        );
        ok &= exact_f32("embed sum", embeddings, &want);
        let pre_ln = t.f32("pre_ln")?;
        ok &= exact_f32(
            "pre_ln",
            pre_ln,
            &norm_rows_f32(embeddings, &w.pre_ln, hp.eps),
        );
        let norm1 = t.bf16("blk0.norm1")?;
        let want: Vec<u16> = norm_rows_f32(pre_ln, &w.ln1, hp.eps)
            .iter()
            .map(|&v| f32_bf16(v))
            .collect();
        ok &= exact_check("blk0.norm1", norm1, &want);
        ok &= gemm_check(
            "blk0.wqkv",
            norm1,
            &w.qkv_w,
            Some(&w.qkv_b),
            rows,
            3 * dim,
            dim,
            t.bf16("blk0.wqkv")?,
        );
        let resid1 = t.f32("blk0.resid1")?;
        ok &= scaled_check(
            "blk0.resid1",
            t.bf16("blk0.sdpa")?,
            &w.o_w,
            (&w.o_b, &w.ls1),
            pre_ln,
            (rows, dim, dim),
            resid1,
        );
        let norm2 = t.bf16("blk0.norm2")?;
        let want: Vec<u16> = norm_rows_f32(resid1, &w.ln2, hp.eps)
            .iter()
            .map(|&v| f32_bf16(v))
            .collect();
        ok &= exact_check("blk0.norm2", norm2, &want);
        let up = t.bf16("blk0.up")?;
        ok &= gemm_check("blk0.up", norm2, &w.up_w, Some(&w.up_b), rows, ff, dim, up);
        let act = t.bf16("blk0.act")?;
        ok &= erf_check("blk0.act", up, act);
        ok &= scaled_check(
            "layer_out-0",
            act,
            &w.down_w,
            (&w.down_b, &w.ls2),
            resid1,
            (rows, dim, ff),
            t.f32("layer_out-0")?,
        );
        // The merger: the last block's patch rows narrowed, the two linear layers.
        let last = t.f32("layer_out-22")?;
        let want: Vec<u16> = last[dim..].iter().map(|&v| f32_bf16(v)).collect();
        ok &= exact_check("merger.in", t.bf16("merger.in")?, &want);
        let mm1_pre = t.bf16("mm1.pre")?;
        ok &= gemm_check(
            "mm1",
            t.bf16("merger.in")?,
            &w.mm1_w,
            None,
            n_tok,
            merged,
            merged,
            mm1_pre,
        );
        let mm1 = t.bf16("mm1")?;
        ok &= erf_check("mm1 gelu", mm1_pre, mm1);
        ok &= gemm_check(
            "mm2",
            mm1,
            &w.mm2_w,
            None,
            n_tok,
            out,
            merged,
            t.bf16("projected")?,
        );
        Ok(ok)
    }

    // ------------------------------------------------------------ run

    struct Img {
        patches: Patches,
        grid: (usize, usize),
        tokens: (usize, usize),
    }

    fn load_image(hp: &Hparams, limits: TokenLimits, name: &str) -> Result<Img, GateError> {
        let rule = hp.size_rule(limits)?;
        let patches = preprocess(&read_image(name)?, &rule, &hp.stats)?;
        let grid = (patches.n_vit_h, patches.n_vit_w);
        let tokens = (patches.plan.n_llm_w, patches.plan.n_llm_h);
        Ok(Img {
            patches,
            grid,
            tokens,
        })
    }

    /// One node of one image against the oracle: the pins, the controls and the class row.
    #[allow(
        clippy::too_many_arguments,
        reason = "one node's names, values and controls, as its line prints them"
    )]
    fn node_check(
        name: &str,
        node: &str,
        (ours, refv, twin): (&[f32], &[f32], &[f32]),
        (nudged, width): (&[f32], usize),
        grid: (usize, usize),
        pad_rows: &[usize],
    ) -> Result<bool, GateError> {
        let direct = node == "projected";
        let lead = usize::from(node != "patch_embd" && !direct);
        let ours_r = if direct {
            ours.to_vec()
        } else {
            to_raster(ours, width, grid, lead)?
        };
        if ours_r.len() != refv.len() {
            println!(
                "tap {name:<14} {node:<13} FAIL: {} values, the set has {}",
                ours_r.len(),
                refv.len()
            );
            return Ok(false);
        }
        let d = dist_f32(&ours_r, refv).rms_rel;
        let pin = band(node);
        let mut pass = d <= pin;
        let mut extra = String::new();
        if node.starts_with("layer_out-") {
            let cls = dist_f32(&ours_r[..width], &refv[..width]).rms_rel;
            pass &= cls <= CLS_BAND;
            extra = format!("  cls {cls:.2e} (at most {CLS_BAND:.1e})");
        }
        if direct {
            let (min, med) = row_cos(&ours_r, refv, width);
            pass &= min >= COS_MIN;
            extra = format!("  row cos min {min:.5} median {med:.5} (min at least {COS_MIN})");
        }
        let twin_d = dist_f32(twin, refv).rms_rel;
        let sens = dist_f32(nudged, ours).rms_rel;
        println!(
            "tap {name:<14} {node:<13} rms rel {d:.3e} (at most {pin:.3e})  controls twin {twin_d:.2e} floor {:.2e} sens {sens:.2e}{extra}  {}",
            floor(refv),
            verdict(pass)
        );
        if !pad_rows.is_empty() && (node == "embeddings" || node == "layer_out-22") {
            let real: Vec<usize> = (lead..refv.len() / width)
                .filter(|r| !pad_rows.contains(&(r - lead)))
                .collect();
            let pads: Vec<usize> = pad_rows.iter().map(|r| r + lead).collect();
            println!(
                "tap {name:<14} {node:<13} rows wholly in the padding ({}): rms rel {:.3e}; the other patch rows: {:.3e}",
                pads.len(),
                rows_dist(&ours_r, refv, width, &pads),
                rows_dist(&ours_r, refv, width, &real)
            );
        }
        Ok(pass)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the gate's clauses in chain order, one image at a time"
    )]
    pub fn run() -> Result<(), GateError> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        if let Some(other) = args.iter().find(|a| a.as_str() != "--time") {
            return Err(
                format!("{NAME}: unknown argument {other:?}: the gate takes --time").into(),
            );
        }
        if !args.is_empty() {
            return time();
        }
        let set = ClefvisSet::open(&TAPS.path(TAPS_SET), &TAPS)?;
        let twin = ClefvisSet::open(&TAPS.path(TAPS_CPU_SET), &TAPS)?;
        // The op rules and the reuse-after-largest clause run on these: a set without them is refused.
        set.image(FULL)?;
        set.image(LARGEST)?;
        let file = Gguf::open(MMPROJ)?;
        let (ctx, stream) = bloomery_gpu::capsync::fresh_stream(0)?;
        let hp0 = Hparams::read(&file)?;
        let limits = hp0.default_limits()?;
        let mut enc = Encoder::load(&ctx, &stream, &file, limits)?;
        let hp = enc.hparams().clone();
        let (dim, out_dim) = (hp.dim, hp.out_dim);
        let mut ok = true;
        println!(
            "load: {} blocks, dim {}, heads {}, ff {}, out {}; weights on the card {} B; activations {} B at {} tokens; {} launches per image",
            hp.n_layer,
            dim,
            hp.n_head,
            hp.ff,
            out_dim,
            enc.weight_bytes(),
            enc.scratch_bytes(),
            limits.max(),
            Encoder::launches(hp.n_layer)
        );
        let bytes_ok = enc.weight_bytes() == WEIGHT_BYTES
            && enc.weight_bytes() == weight_bytes_of(&hp)
            && enc.scratch_bytes() == SCRATCH_BYTES
            && enc.scratch_bytes() == scratch_bytes_of(&hp, limits)
            && limits.max() == 4096
            && Encoder::launches(hp.n_layer) == LAUNCHES;
        println!(
            "bytes: weights {} (want {WEIGHT_BYTES}), scratch {} (want {SCRATCH_BYTES}), launches {} (want {LAUNCHES}): {}",
            enc.weight_bytes(),
            enc.scratch_bytes(),
            Encoder::launches(hp.n_layer),
            verdict(bytes_ok)
        );
        ok &= bytes_ok;
        let hw = host_w(&file, dim)?;
        let nodes = oracle_nodes();

        let mut names: Vec<(String, bool)> = set
            .images
            .iter()
            .map(|i| (i.name.clone(), i.name == FULL))
            .collect();
        names.sort_by_key(|(n, full)| (!*full, n.clone()));
        let mut full_state: Option<(Img, Vec<u16>)> = None;

        for (name, full) in &names {
            let img = load_image(&hp, limits, name)?;
            let info = set.image(name)?;
            let plan = &img.patches.plan;
            let shape = (plan.best_w, plan.best_h, img.tokens.0, img.tokens.1)
                == (info.best_w, info.best_h, info.nx, info.ny)
                && img.grid == (2 * info.ny, 2 * info.nx)
                && info.n_tokens == info.nx * info.ny;
            println!(
                "image {name}: {}x{} patches, {}x{} tokens, planned {}x{}; the plan equals the set's: {}",
                img.grid.0,
                img.grid.1,
                img.tokens.0,
                img.tokens.1,
                plan.best_w,
                plan.best_h,
                verdict(shape)
            );
            ok &= shape;
            // The patches wholly inside the padding: reported apart.
            let pad_rows: Vec<usize> = if info.w < info.best_w || info.h < info.best_h {
                (0..img.grid.0 * img.grid.1)
                    .filter(|r| {
                        let (y, x) = (r / img.grid.1, r % img.grid.1);
                        x * hp.patch >= info.w || y * hp.patch >= info.h
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let mut want: HashSet<String> = nodes.iter().cloned().collect();
            if *full {
                want.extend(rule_taps().into_iter().map(str::to_string));
            }
            let mut sink = Sink::new(want);
            let (out, tapped_launches) = {
                let r = enc.encode_tapped(&img.patches, &mut sink)?;
                stream.synchronize()?;
                (r.rows.buf().to_host_vec(&stream)?, r.launches)
            };
            // The sensitivity run: the same encode with one patch value in sixteen nudged.
            let mut noisy = img.patches.clone();
            nudge(&mut noisy.bf16);
            let mut nsink = Sink::new(nodes.iter().cloned().collect());
            enc.encode_tapped(&noisy, &mut nsink)?;
            stream.synchronize()?;
            for node in &nodes {
                let (_, refv) = set.tap(name, node)?;
                let (_, twin_v) = twin.tap(name, node)?;
                ok &= node_check(
                    name,
                    node,
                    (&sink.any(node)?, &refv, &twin_v),
                    (
                        &nsink.any(node)?,
                        if node.as_str() == "projected" {
                            out_dim
                        } else {
                            dim
                        },
                    ),
                    img.grid,
                    &pad_rows,
                )?;
            }
            // The rows the text model reads are `projected`'s, as the oracle's final embeddings.
            let (_, embd) = set.tap(name, "embd")?;
            let same = out == sink.bf16("projected")?.as_slice()
                && dist_f32(&to_f32(&out), &embd).rms_rel <= band("projected");
            println!(
                "image {name}: the rows are `projected` and within the pin of the clean pass's `embd` ({} rows): {}",
                embd.len() / out_dim,
                verdict(same)
            );
            ok &= same;

            if *full {
                ok &= host_rules(&hp, &hw, &sink, img.grid.0 * img.grid.1, img.grid)?;
            }

            let va = {
                let a = enc.encode(&img.patches)?;
                (a.rows.buf().to_host_vec(&stream)?, a.launches)
            };
            let vb = enc.encode(&img.patches)?.rows.buf().to_host_vec(&stream)?;
            ok &= eager_twice(
                name,
                (&out, tapped_launches),
                &va,
                &vb,
                Encoder::launches(hp.n_layer),
            );
            if *full {
                full_state = Some((img, out));
            }
        }

        // An encode does not depend on the larger image encoded before it in the reused buffers.
        if let Some((small, first)) = full_state {
            let largest = load_image(&hp, limits, LARGEST)?;
            let big = enc
                .encode(&largest.patches)?
                .rows
                .buf()
                .to_host_vec(&stream)?;
            let again = enc
                .encode(&small.patches)?
                .rows
                .buf()
                .to_host_vec(&stream)?;
            ok &= reuse_after_largest(
                (FULL, LARGEST),
                (largest.tokens.0 * largest.tokens.1, limits.max(), out_dim),
                (&first, &big, &again),
            );
        }

        if ok {
            println!("{NAME}: PASS");
            Ok(())
        } else {
            Err(checks_failed())
        }
    }

    // ------------------------------------------------------------ timing

    /// Deterministic bf16 values of order one, none zero, so no operand sits in a denormal or a
    /// power-saving zero row.
    fn filler(len: usize, salt: u32) -> Vec<u16> {
        (0..len)
            .map(|i| {
                let h = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(salt) >> 16;
                f32_bf16((h % 1999) as f32 / 1000.0 - 0.9995)
            })
            .collect()
    }

    /// Wall ms of `reps` launches of `f`, the stream synchronized after the last.
    fn wall(
        stream: &cuda_core::CudaStream,
        reps: usize,
        mut f: impl FnMut() -> Result<(), GateError>,
    ) -> Result<f64, GateError> {
        let t = Instant::now();
        for _ in 0..reps {
            f()?;
        }
        stream.synchronize()?;
        Ok(t.elapsed().as_secs_f64() * 1e3 / reps as f64)
    }

    /// The timing sitting: the tower at 1280x720, and the shapes it is made of. A development
    /// number is not a published one: run it through `tools/ref/time-gate.sh`.
    #[allow(
        clippy::too_many_lines,
        reason = "one measurement per term of the card's decomposition"
    )]
    fn time() -> Result<(), GateError> {
        let file = Gguf::open(MMPROJ)?;
        let (ctx, stream) = bloomery_gpu::capsync::fresh_stream(0)?;
        let hp0 = Hparams::read(&file)?;
        let limits = hp0.default_limits()?;
        let mut enc = Encoder::load(&ctx, &stream, &file, limits)?;
        let hp = enc.hparams().clone();
        let img = load_image(&hp, limits, LARGEST)?;
        let rows = img.grid.0 * img.grid.1 + 1;
        println!(
            "time: {LARGEST}: {}x{} patches, {} tokens, {rows} rows; weights {} B, scratch {} B",
            img.grid.0,
            img.grid.1,
            img.tokens.0 * img.tokens.1,
            enc.weight_bytes(),
            enc.scratch_bytes()
        );

        // The whole tower: three warm-up encodes, then 20 timed, each synchronized.
        for _ in 0..3 {
            enc.encode(&img.patches)?;
            stream.synchronize()?;
        }
        let mut ms = Vec::new();
        for _ in 0..20 {
            let t = Instant::now();
            enc.encode(&img.patches)?;
            stream.synchronize()?;
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(f64::total_cmp);
        println!(
            "time: tower {LARGEST}: median {:.2} ms, min {:.2}, max {:.2} (20 encodes, {} launches each)",
            ms[ms.len() / 2],
            ms[0],
            ms[ms.len() - 1],
            Encoder::launches(hp.n_layer)
        );

        // Step 0: the existing GEMM at M = 2,304, N = 4,096, K = 1,024, then the four shapes of a
        // block at the image's own M.
        let gemm = GemmKernels::load(&ctx, &stream)?;
        let tflops =
            |m: usize, n: usize, k: usize, ms: f64| 2.0 * (m * n * k) as f64 / (ms * 1e-3) / 1e12;
        let mut shapes: Vec<(String, usize, usize, usize, bool)> = vec![
            ("step 0".to_string(), 2304, 4096, 1024, false),
            ("qkv".to_string(), rows, 3 * hp.dim, hp.dim, false),
            ("attn out (scaled)".to_string(), rows, hp.dim, hp.dim, true),
            ("up (gelu)".to_string(), rows, hp.ff, hp.dim, false),
            ("down (scaled)".to_string(), rows, hp.dim, hp.ff, true),
        ];
        let mut per_block_gemm = 0.0f64;
        for (label, m, nn, k, scaled) in shapes.drain(..) {
            let a = DeviceBuffer::from_host(&stream, &filler(m * k, 1))?;
            let b = DeviceBuffer::from_host(&stream, &filler(nn * k, 2))?;
            let bias_f: Vec<f32> = filler(nn, 3).iter().map(|&v| bf16_f32(v)).collect();
            let bias = DeviceBuffer::from_host(&stream, &bias_f)?;
            let ms = if scaled {
                let resid_f: Vec<f32> = filler(m * nn, 4).iter().map(|&v| bf16_f32(v)).collect();
                let resid = DeviceBuffer::from_host(&stream, &resid_f)?;
                let mut c = DeviceBuffer::<f32>::zeroed(&stream, m * nn)?;
                let mut run = || -> Result<(), GateError> {
                    gemm.enqueue_scaled(
                        &stream,
                        ScaledArgs {
                            a: &a,
                            b: &b,
                            bias: &bias,
                            scale: &bias,
                            resid: &resid,
                            m,
                            n: nn,
                            k,
                            c: &mut c,
                        },
                    )?;
                    Ok(())
                };
                wall(&stream, 3, &mut run)?;
                wall(&stream, 50, &mut run)?
            } else {
                let mut c = DeviceBuffer::<u16>::zeroed(&stream, m * nn)?;
                let epilogue = if label.contains("gelu") {
                    Epilogue::Gelu
                } else {
                    Epilogue::None
                };
                let mut run = || -> Result<(), GateError> {
                    gemm.enqueue(
                        &stream,
                        GemmArgs {
                            a: &a,
                            b: &b,
                            bias: Some(&bias),
                            epilogue,
                            resid: None,
                            m,
                            n: nn,
                            k,
                            c: &mut c,
                        },
                    )?;
                    Ok(())
                };
                wall(&stream, 3, &mut run)?;
                wall(&stream, 50, &mut run)?
            };
            if label != "step 0" {
                per_block_gemm += ms;
            }
            println!(
                "time: gemm {label:<18} m {m} n {nn} k {k}: {ms:.3} ms, {:.1} TFLOPS (50 launches)",
                tflops(m, nn, k, ms)
            );
        }

        // The attention alone at the image's own S.
        let attn = AttnKernels::load(&ctx)?;
        let qkv = DeviceBuffer::from_host(&stream, &filler(rows * 3 * hp.dim, 5))?;
        let mut att = DeviceBuffer::<u16>::zeroed(&stream, rows * hp.dim)?;
        let lay = QkvLayout {
            row_width: 3 * hp.dim,
            q0: 0,
            k0: hp.dim,
            v0: 2 * hp.dim,
            n_heads: hp.n_head,
        };
        let mut run = || -> Result<(), GateError> {
            attn.enqueue(
                &stream,
                AttnArgs {
                    qkv: &qkv,
                    layout: lay,
                    n: rows,
                    scale: 1.0 / (HEAD_DIM as f32).sqrt(),
                    out_width: hp.dim,
                    out: &mut att,
                },
            )?;
            Ok(())
        };
        wall(&stream, 2, &mut run)?;
        let attn_ms = wall(&stream, 10, &mut run)?;
        let flops = 4.0 * (rows * rows * hp.dim) as f64;
        println!(
            "time: attention S {rows} heads {} of {HEAD_DIM}: {attn_ms:.3} ms, {:.1} TFLOPS over the two matmuls (10 launches)",
            hp.n_head,
            flops / (attn_ms * 1e-3) / 1e12
        );
        let blocks = hp.n_layer as f64;
        println!(
            "time: per block gemm {per_block_gemm:.3} ms + attention {attn_ms:.3} ms; {} blocks: {:.2} ms [derived]; the tower's rest (norms, rope, embedding, merger, launch gaps) is its median less that",
            hp.n_layer,
            blocks * (per_block_gemm + attn_ms)
        );
        Ok(())
    }
}

#[cfg(not(feature = "vision"))]
fn main() {}
