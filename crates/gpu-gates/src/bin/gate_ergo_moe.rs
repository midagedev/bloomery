//! GPU gate for Amazon Ergo's routed block (`ergo`), against mainline llama.cpp's frozen node dumps
//! of the fixture GGUF (`refset::arch::ergo`: 9cc2807ba, CPU backend, no patch; `just dump-ref-ergo`):
//! the biased sigmoid router at 256 experts and the top 8 (`bloomery_gpu::route_body::sigmoid_256_8`,
//! the common instance of the rule K-EXAONE's `mimo2` instance compiles), the relu² experts' MXFP4
//! stacks through the common card leg's relu² form (`card_leg::Relu2Leg::enqueue_post`) with each
//! expert's own output norm (`card_slots::ExpertNormKernels`: the row normed, then multiplied by
//! its expert's gain row), the card slots' weighted sum, and the shared expert with its output
//! norm (the dense sites by name, the squared ReLU, `rms_norm` with the shared gain); then the same
//! routed picks on the host tier (`host::run::HostRun` over `model::moe::HostLayer::build_relu2`,
//! each layer's norm given by `HostRun::set_post_expert_norm`, the landed host leg, at the
//! fixture's widths: 8,192 wide, experts 512 wide). The shared expert is a card-resident dense
//! block in every placement, so it is the card's in both arms.
//!
//! Sets a to d (31, 27, 35 and 5 ids), the routed layers 1 to 3 of the cut (layer 3 the full NoPE
//! layer, whose post-attention nodes the reference gathers to the last position). Each stage reads
//! the stage before it as the reference left it: the router and the shared expert read the set's
//! `ffn_norm` rows; the experts read them with the set's picks (`ffn_moe_topk`) and weights
//! (`ffn_moe_weights_scaled`), so an expert clause holds the expert leg alone.
//!
//! Clauses, one a contract (`<set>_l<layer>_<clause>`):
//! - `router_ids`: every row's eight ids EQUAL `ffn_moe_topk` in order, except a row whose own
//!   eighth and ninth biased scores sit closer than [`TIE_GAP`] (the f32 logits' order can swap
//!   them), which is named and counted, never silently passed: more than [`MAX_TIES`] such rows a
//!   layer is red.
//! - `router_weights_norm` (set a) / `router_weights_scaled`: the router at scale 1 against
//!   `ffn_moe_weights_norm`, at the file's `expert_weights_scale` against
//!   `ffn_moe_weights_scaled`, within [`W_BAND`] relative.
//! - `card_up`, `card_down`, `card_post_exp_norm` (set a): every slot's row against
//!   `ffn_moe_up`, `ffn_moe_down`, `ffn_moe_post_exp_norm` within the band of its stage
//!   ([`CARD`], a row's RMS error over its RMS); `card_relu_sqr` (set a): the down's q8_1
//!   columns of the squared ReLU dequantized against `ffn_moe_relu_sqr` within its band, and
//!   (`card_relu_sqr_quant`) against the squared ReLU of the card's own up
//!   rows within each 32-value block's rounding step (half the block's scale, the quantizer
//!   exact); `card_norm_rule` (set a): the card's normed rows against the host's per-expert rule
//!   (`PostNorm::per_expert`) over the card's own down rows within [`RULE_BAND`] — the norm alone,
//!   whatever the stages before it.
//! - `card_moe_out`: the weighted sum against `ffn_moe_out` within its band.
//! - `card_step_is_batch` (set a, layer 1): a one-token run of the first token writes the batch
//!   run's normed rows and sum for it, bit for bit (the step and the prompt batch leave the same
//!   bits).
//! - `host_up`, `host_relu_sqr`, `host_down`, `host_post_exp_norm` (set a), `host_moe_out`: the
//!   host leg's rows of the same picks within the host's bands ([`HOST`]); `host_relu_sqr` is the
//!   leg's f32 combine, before the host quantizes it for the down.
//! - `shexp_out`: the shared expert's normed output against `ffn_shexp_out` within [`SH_BAND`].
//! - `refused`: a norm into buffers made without its rows, a gain short of the card's rows; on the
//!   host run a per-expert norm of another expert count, gains that are not whole rows, a layer
//!   with no host share and an epsilon of zero; each refused by name.
//! - The i-quant arm (`a_l1_iq_<pair>_<clause>`; pairs `iq1s`, `iq2xxs` and `iq2xxs_iq1s`, the
//!   1.8 bpw file's mixed layer, an IQ2_XXS up over an IQ1_S down): set a's first routed layer
//!   with the experts it picks requantized from the fixture's MXFP4 to IQ1_S and IQ2_XXS on the
//!   card (`iq_quant::IqQuant`, ggml's rules, a uniform importance) and written to a temporary
//!   file both legs read. `card_up_exact`, `card_down_exact`: the first two tokens' card rows
//!   (the common leg's 32-value `iq1_s_gemv_sel32` / `iq2_xxs_gemv_sel32`) against the f64 dots
//!   of the dequantized rows with each slot's own q8_1 column, within [`IQ_EXACT`] of the dot's
//!   mass `Σ |w·x|`. `card_host_moe_out`: the card sum (every picked expert on the card) against
//!   the host leg's on the same stacks within [`IQ_BAND`]. `partial_rows`: a partial card (the
//!   picked experts of id ≢ 1 mod 3, in reverse order, a stack of their own) writes each card
//!   slot's up, down and normed rows as the card-only run does, bit for bit, leaves every host
//!   slot's rows as an earlier run (each slot one expert on) left them, and raises no fault. `partial_moe_out`: its card sum plus the host leg's over
//!   the host slots against the card-only sum within [`IQ_BAND`].
//!
//! The bands. Both engines quantize an expert's input in 32-value blocks before its MXFP4 dot
//! (llama.cpp's Q8_0, the card's q8_1, the host's Q8_2_X4): a value's rounding is uniform in half
//! a step `amax/127`, about 0.5 % of a row's RMS [derived: `amax` ≈ 2.1 σ over 32 Gaussian
//! values]. The card's q8_1 takes llama.cpp's rule (the block's `amax/127`, round to nearest), so
//! the two engines' codes agree but where an f32 order puts a value on the other side of a step:
//! the first sitting (2026-12-05, RTX 5090, sets a–d) measured the card's up at 1.0e-4 of a row's
//! RMS, its squared ReLU's dequantized columns (the q8 rounding itself) at 5.7e-3, its down at
//! 3.7e-3, the normed rows at 4.6e-3 and the sums at 1.6e-3, the worst rows of every set. The host
//! quantizes by its own rule, so its roundings are independent of the reference's: up 1.9e-3,
//! the f32 squared ReLU 1.6e-2, down 1.4e-2, normed rows 1.6e-2, sums 7.2e-3; the shared expert's
//! normed output 7.4e-3. Each band is the measured worst of its stage times about three
//! ([`CARD`], [`HOST`], [`SH_BAND`]); a defect of a stage (a row of another expert, a wrong
//! gain row, a quantizer off its rule, a slot's weight lost) moves its rows by tens of percent.
//!
//! The i-quant arm's bands [derived]. The dequantized IQ1_S and IQ2_XXS values are exact in f32
//! (`d · (2s+1) · (g ± 1/8)`, `d · (s + 1/2) / 4 · grid · sign`: products of small mantissas), and
//! the card's dot is each 32-value sub-block's exact integer sum times one rounded scale product,
//! folded by at most eight fused adds a lane (the up's 256 sub-blocks over 32 lanes) and the
//! warp's five: under `14 · 2^-24 ≈ 8.3e-7` of the mass, so [`IQ_EXACT`] (1e-5) is twelve times
//! it, while one weight decoded wrong moves its row by its own `|w·x|`, about `1/k` of the mass
//! (1.2e-4 at the up's 8,192, 2e-3 at the down's 512). The card and the host read the same
//! weight bytes, so they differ by their activation roundings alone: the card's q8_1 in 32-value
//! blocks, the host's Q8_K in 256-value blocks (`gguf::qtype`'s `host_act` for both types), a
//! step `R = amax₂₅₆ / amax₃₂` times as large: about 1.3 on a normed row (2.9 σ against 2.2 σ)
//! up to 2 with an outlier channel, its square on the squared ReLU. The MXFP4 arm's host rows
//! measure one independent 32-value rounding at about `1/√2` of their errors: the sums 5.1e-3.
//! The host's sums then sit at 5.1e-3 × (1.7 – 4) ≈ 0.9 – 2.0e-2 from the exact dots and the
//! card's at 5.1e-3, so the two legs at 1.0 – 2.1e-2; [`IQ_BAND`] (0.05) is 2.4 – 5 times that.
//! The partial card's sum moves by the host slots' share alone (about a third of the slots). The
//! first sitting (2026-12-05, RTX 5090) measured the exact clauses at 3.7e-8 – 2.1e-7 of the mass,
//! the two legs at 1.9 – 2.2e-2 (the derivation's top, a little over it on one pair) and the
//! partial card's sum at 1.7 – 2.2e-2 (its worst row's error sits on host slots).
//! A defect (another expert's rows, a scale of another block, a host slot read as a card one, a
//! gain row of another expert) moves rows by tens of percent.

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with(gate::NAME, gate::run())
}

#[cfg(feature = "gpu")]
mod gate {
    use bloomery_gpu::card_leg::{
        LegShape, LegSum, Relu2Bufs, Relu2Leg, Relu2Post, Relu2Run, Relu2Stacks,
    };
    use bloomery_gpu::gemm::Gemm32Kernels;
    use bloomery_gpu::host::run::{HostRun, HostWidths};
    use bloomery_gpu::hybrid::HOST as HOST_SLOT;
    use bloomery_gpu::iq_quant::IqQuant;
    use bloomery_gpu::q5::Q8Blocks32Host;
    use bloomery_gpu::route_body::sigmoid_256_8::{self, RouterKernels};
    use bloomery_gpu::routed_block::{RouteIn, RoutedRows, RouterEntry as _};
    use bloomery_gpu::site::{BY_NAME_COLS, ByName, ByNameKernels, Out};
    use bloomery_gpu::weights::Weights;
    use bloomery_gpu::{Gpu, GpuError};
    use bloomery_gpu_gates::{GateError, checks_failed, data_dir, verdict};
    use cuda_core::DeviceBuffer;
    use gguf::iq_quant::IqKind;
    use gguf::write::{Layout, TensorDecl, Writer};
    use gguf::{GgmlType, Split, TensorInfo};
    use model::arch::ergo::names::{self, ffn_post_exp_norm, ffn_post_shexp_norm};
    use model::arch::models::{Ffn, Moe, PostExpNorm};
    use model::moe::{HostLayer, HostScratch, Relu2Spec};
    use model::ops::{PostNorm, Tensor2};
    use model::placement::accepts;
    use model::r8file::R8Source;
    use refset::arch::ergo::{self, LCPP, MODEL, tap_ids, tap_named, tap_values};
    use refset::ik::RefManifest;
    use std::path::Path;
    use std::sync::Arc;

    pub const NAME: &str = "gate_ergo_moe";

    /// The cut's routed layers (layer 0 is the dense block).
    const LAYERS: [usize; 3] = [1, 2, 3];
    /// The sets the expert taps are in, and the ones the sums and picks are in.
    const SETS: [&str; 4] = [ergo::A, ergo::B, ergo::C, ergo::D];

    /// A row's eighth and ninth biased scores closer than this can swap under the f32 logits'
    /// summation order (8,192 products of the normed row and an F32 router row: a logit moves
    /// by about 1e-6 of its products' sum between two orders, a score by a quarter of that).
    const TIE_GAP: f32 = 1e-5;
    /// Rows a layer may name as ties before the clause is red.
    const MAX_TIES: usize = 1;
    /// The router weights' relative band: the scores' f32 rounding beside the reference's, the
    /// sum in f64 on both sides [derived: 1e-6 a score, 20× it].
    const W_BAND: f32 = 2e-5;
    /// A tier's bands, a row's RMS error over its RMS, a stage each (module doc).
    struct Bands {
        up: f32,
        relu: f32,
        down: f32,
        post: f32,
        out: f32,
    }
    // PIN(2026-12-05): the first sitting's worst rows times about three (module doc): card up
    // 1.0e-4, squared ReLU 5.7e-3, down 3.7e-3, normed 4.6e-3, sum 1.6e-3.
    const CARD: Bands = Bands {
        up: 3e-4,
        relu: 0.02,
        down: 0.012,
        post: 0.015,
        out: 0.005,
    };
    // PIN(2026-12-05): host up 1.9e-3, f32 squared ReLU 1.6e-2, down 1.4e-2, normed 1.6e-2, sum
    // 7.2e-3, times about three, the squared ReLU's and the normed rows' 2.5 (module doc).
    const HOST: Bands = Bands {
        up: 0.006,
        relu: 0.04,
        down: 0.04,
        post: 0.04,
        out: 0.02,
    };
    // PIN(2026-12-05): the shared expert's normed output, 7.4e-3 at worst, times about three.
    const SH_BAND: f32 = 0.02;
    /// The card norm against the host's rule over the same rows: the f32 sums' order alone.
    const RULE_BAND: f32 = 1e-5;

    /// A router run's rows read back: the unbiased scores, the picks' ids and their weights.
    type Routed = (Vec<f32>, Vec<u32>, Vec<f32>);

    /// One clause's line, and its verdict.
    fn clause(name: &str, pass: bool, detail: &str) -> bool {
        println!("{NAME} {name}: {detail} {}", verdict(pass));
        pass
    }

    /// `sqrt(Σ (g − w)² / Σ w²)`, in f64; NaN where a value is not finite.
    fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
        let (mut e, mut r) = (0.0f64, 0.0f64);
        for (&g, &w) in got.iter().zip(want) {
            if !(g.is_finite() && w.is_finite()) {
                return f64::NAN;
            }
            let d = f64::from(g) - f64::from(w);
            e += d * d;
            r += f64::from(w) * f64::from(w);
        }
        if r == 0.0 { e.sqrt() } else { (e / r).sqrt() }
    }

    /// The worst row of `rows` rows of `width` values, `got` against `want`: its relative RMS
    /// error and index.
    fn worst_row(got: &[f32], want: &[f32], width: usize) -> (f64, usize) {
        let mut worst = (0.0f64, 0usize);
        for (i, (g, w)) in got
            .chunks_exact(width)
            .zip(want.chunks_exact(width))
            .enumerate()
        {
            let e = rel_rms(g, w);
            if e.is_nan() || e > worst.0 {
                worst = (e, i);
                if e.is_nan() {
                    break;
                }
            }
        }
        worst
    }

    /// A band clause over rows: every row within `band`.
    fn band_clause(name: &str, got: &[f32], want: &[f32], width: usize, band: f32) -> bool {
        let rows = want.len() / width;
        let (e, at) = worst_row(got, want, width);
        let pass = got.len() == want.len() && e.is_finite() && e <= f64::from(band);
        clause(
            name,
            pass,
            &format!(
                "{rows} rows of {width}: worst relative RMS {e:.3e} at row {at} (band {band})"
            ),
        )
    }

    /// The F32 tensor `name` of `split` as its values.
    fn f32_values(split: &Split, name: &str) -> Result<Vec<f32>, GateError> {
        let (_, t) = split
            .find(name)
            .ok_or_else(|| format!("{name}: not a tensor of the fixture"))?;
        if t.ty != GgmlType::F32 {
            return Err(format!("{name}: {:?}, an F32 tensor wanted", t.ty).into());
        }
        let bytes = split.data(name)?;
        let (words, rest) = bytes.as_chunks::<4>();
        if !rest.is_empty() {
            return Err(format!("{name}: {} bytes, not whole f32 values", bytes.len()).into());
        }
        Ok(words.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    /// The routed facts the description states for layer `l`.
    struct Facts {
        n: usize,
        ff: usize,
        n_expert: usize,
        n_used: usize,
        scale: f32,
        post_eps: f32,
        sh_ff: usize,
        sh_eps: f32,
    }

    fn facts(spec: &model::arch::models::ModelSpec, l: usize) -> Result<Facts, GateError> {
        let Ffn::Moe(Moe {
            experts,
            top_k,
            expert_ff,
            post_exp_norm,
            router,
            shared,
            ..
        }) = &spec.layers[l].ffn
        else {
            return Err(format!("layer {l}: the description holds no routed block").into());
        };
        let Some(PostExpNorm::PerExpert { eps: post_eps }) = *post_exp_norm else {
            return Err(format!("layer {l}: no per-expert output norm in the description").into());
        };
        let shared = shared
            .as_ref()
            .ok_or_else(|| format!("layer {l}: no shared expert in the description"))?;
        let sh_eps = shared
            .out_norm
            .ok_or_else(|| format!("layer {l}: the shared expert has no output norm"))?;
        Ok(Facts {
            n: spec.hidden as usize,
            ff: *expert_ff as usize,
            n_expert: *experts as usize,
            n_used: *top_k as usize,
            scale: router.scale,
            post_eps,
            sh_ff: shared.ff as usize,
            sh_eps,
        })
    }

    /// What the clauses read, made once.
    struct Cx {
        gpu: Gpu,
        split: Arc<Split>,
        w: Weights,
        router: RouterKernels,
        g32: Gemm32Kernels,
        leg: Relu2Leg,
        bufs: Relu2Bufs,
        step: Relu2Bufs,
        by_k: ByNameKernels,
        by: ByName,
        /// The routed layers' host legs, each with its per-expert norm
        /// ([`HostRun::set_post_expert_norm`]).
        host: HostRun,
        /// Per routed layer: the gain rows the host run and the card read.
        gains: Vec<(usize, Vec<f32>)>,
        f: Facts,
        cap: usize,
    }

    /// The ids of prompt `set` (`tools/ref/data/ergo/<x>.ids`, one id a line), counted.
    fn tokens_of(set: &str) -> Result<u64, GateError> {
        let name = set
            .strip_prefix("ref_ergo_")
            .ok_or_else(|| format!("{set}: not an ergo set"))?;
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("../../tools/ref/data/ergo/{name}.ids"));
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(text.lines().filter(|l| !l.trim().is_empty()).count() as u64)
    }

    pub fn run() -> Result<(), GateError> {
        let split = Split::open(Path::new(MODEL)).map_err(|e| format!("open {MODEL}: {e}"))?;
        let spec = model::arch::ergo::spec::read(&split)?.spec;
        let f = facts(&spec, LAYERS[0])?;
        for &l in &LAYERS[1..] {
            let g = facts(&spec, l)?;
            if (g.n, g.ff, g.n_expert, g.n_used) != (f.n, f.ff, f.n_expert, f.n_used) {
                return Err(
                    format!("layer {l}: another routed shape than layer {}", LAYERS[0]).into(),
                );
            }
        }
        if (f.n_expert, f.n_used) != (sigmoid_256_8::N_EXPERT, sigmoid_256_8::N_USED) {
            return Err(format!(
                "the description routes {} experts, the top {}; the instance is 256/8",
                f.n_expert, f.n_used
            )
            .into());
        }
        let mut cap = 1usize;
        for set in SETS {
            cap = cap.max(tokens_of(set)? as usize);
        }
        let gpu = Gpu::new()?;
        println!(
            "{NAME} device={} model={MODEL} n={} ff={} experts={} used={} scale={} post_eps={:e} \
             shared_ff={} cap={cap}",
            gpu.device_name()?,
            f.n,
            f.ff,
            f.n_expert,
            f.n_used,
            f.scale,
            f.post_eps,
            f.sh_ff
        );
        let mut cx = load(gpu, split, f, cap)?;
        let mut ok = true;
        for set in SETS {
            let man = RefManifest::open(&data_dir().join(set), &LCPP)?;
            let tokens = tokens_of(set)?;
            for l in LAYERS {
                ok &= layer(&mut cx, &man, set, l, tokens)?;
            }
        }
        ok &= refusals(&mut cx)?;
        ok &= iq_arm(&mut cx)?;
        if ok { Ok(()) } else { Err(checks_failed()) }
    }

    /// The card's weights of the routed layers, the kernels, the buffers and the host legs.
    fn load(gpu: Gpu, split: Split, f: Facts, cap: usize) -> Result<Cx, GateError> {
        let keep = |name: &str| {
            LAYERS.iter().any(|&l| {
                [
                    names::ffn_gate_inp(l),
                    names::exp_probs_b(l),
                    names::ffn_up_exps(l),
                    names::ffn_down_exps(l),
                    ffn_post_exp_norm(l),
                    names::ffn_up_shexp(l),
                    names::ffn_down_shexp(l),
                    ffn_post_shexp_norm(l),
                ]
                .iter()
                .any(|n| n == name)
            })
        };
        let stream = gpu.stream();
        // The routed stacks in the format the card leg reads them in (`accepts::leg_card_format`:
        // MXFP4 in the file's blocks), which a program's rule gives them; every other tensor in its
        // type's own.
        let routed: Vec<String> = LAYERS
            .iter()
            .flat_map(|&l| [names::ffn_up_exps(l), names::ffn_down_exps(l)])
            .collect();
        let card = |t: &TensorInfo| {
            routed
                .contains(&t.name)
                .then(|| accepts::leg_card_format(t.ty))
        };
        let w = Weights::load_where_as(stream, &split, keep, &card)?;
        let shape = |cap: usize| LegShape {
            cap,
            slots_per_col: f.n_used,
            n: f.n,
            ff: f.ff,
        };
        let sites: Vec<String> = LAYERS
            .iter()
            .flat_map(|&l| [names::ffn_up_shexp(l), names::ffn_down_shexp(l)])
            .collect();
        let by = ByName::for_sites(&gpu, &w, sites.iter().map(String::as_str), BY_NAME_COLS)?;
        let split = Arc::new(split);
        let widths = HostWidths {
            embd: f.n,
            ff: f.ff,
            n_used: f.n_used,
        };
        let mut host = HostRun::build_at(Arc::clone(&split), LAYERS, false, widths, |src| {
            LAYERS
                .iter()
                .map(|&l| {
                    let (up, down) = (names::ffn_up_exps(l), names::ffn_down_exps(l));
                    let spec = Relu2Spec {
                        up: &up,
                        down: &down,
                        n_expert: f.n_expert,
                        embd: f.n,
                        ff: f.ff,
                    };
                    HostLayer::build_relu2(src, &spec)
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        let mut gains = Vec::new();
        for l in LAYERS {
            let g = f32_values(&split, &ffn_post_exp_norm(l))?;
            host.set_post_expert_norm(l, g.clone(), f.post_eps)?;
            gains.push((l, g));
        }
        Ok(Cx {
            router: RouterKernels::load(gpu.context())?,
            g32: Gemm32Kernels::load(gpu.context())?,
            leg: Relu2Leg::load(&gpu)?,
            bufs: Relu2Bufs::with_post(stream, shape(cap))?,
            step: Relu2Bufs::with_post(stream, shape(1))?,
            by_k: ByNameKernels::load(&gpu)?,
            by,
            host,
            gains,
            w,
            split,
            gpu,
            f,
            cap,
        })
    }

    /// A set's tap `name` at layer `l`, occurrence 0 of `rows` positions.
    fn tap(man: &RefManifest, name: &str, l: usize, rows: u64) -> Result<Vec<f32>, GateError> {
        let t = tap_named(name).ok_or_else(|| format!("{name}: not a tap of the table"))?;
        Ok(tap_values(man, t, Some(l as u32), 0, rows)?)
    }

    /// The rows the reference wrote layer `l`'s routed nodes for in a prompt of `tokens` ids: every
    /// position, or the last alone on the last layer (a gathered node).
    fn rows_of(l: usize, tokens: u64) -> Result<u64, GateError> {
        let t = tap_named("ffn_moe_out").ok_or("ffn_moe_out: not a tap of the table")?;
        let occ = t.occurrences(Some(l as u32), tokens);
        match occ.as_slice() {
            [rows] => Ok(*rows),
            _ => Err(format!("layer {l}: {} occurrences, one ubatch wanted", occ.len()).into()),
        }
    }

    /// The clauses of set `set`'s layer `l`.
    fn layer(
        cx: &mut Cx,
        man: &RefManifest,
        set: &str,
        l: usize,
        tokens: u64,
    ) -> Result<bool, GateError> {
        let tag = format!("{}_l{l}", set.trim_start_matches("ref_ergo_"));
        let full = set == ergo::A;
        let m = rows_of(l, tokens)? as usize;
        let (n, ff, n_used) = (cx.f.n, cx.f.ff, cx.f.n_used);
        let slots = m * n_used;
        let x = tap(man, "ffn_norm", l, m as u64)?;
        let topk = tap_named("ffn_moe_topk").ok_or("ffn_moe_topk: not a tap")?;
        let ref_ids: Vec<u32> = tap_ids(man, topk, Some(l as u32), 0, m as u64)?
            .into_iter()
            .map(|i| u32::try_from(i).map_err(|_| format!("{tag}: id {i}")))
            .collect::<Result<_, _>>()?;
        let ref_w = tap(man, "ffn_moe_weights_scaled", l, m as u64)?;
        let stream = cx.gpu.stream();
        let fault = cx.gpu.layer_sink(l)?;
        let x_d = DeviceBuffer::from_host(stream, &x)?;
        let mut ok = true;

        // --- the router -------------------------------------------------------------------------
        let route = |cx: &Cx, scale: f32| -> Result<Routed, GateError> {
            let stream = cx.gpu.stream();
            let mut probs = DeviceBuffer::<f32>::zeroed(stream, m * cx.f.n_expert)?;
            let mut ids = DeviceBuffer::<u32>::zeroed(stream, m * n_used)?;
            let mut ws = DeviceBuffer::<f32>::zeroed(stream, m * n_used)?;
            let r = RouteIn {
                w: cx.w.f32_tensor(NAME, &names::ffn_gate_inp(l))?,
                bias: Some(cx.w.f32_buf(NAME, &names::exp_probs_b(l))?),
                scale,
                fault,
            };
            cx.router.route_rows(
                (stream, &cx.gpu, &cx.g32),
                &x_d,
                &r,
                m,
                RoutedRows {
                    probs: &mut probs,
                    logits: None,
                    ids: &mut ids,
                    weights: &mut ws,
                },
            )?;
            Ok((
                probs.to_host_vec(stream)?,
                ids.to_host_vec(stream)?,
                ws.to_host_vec(stream)?,
            ))
        };
        let (probs, ids, ws) = route(cx, cx.f.scale)?;
        let bias = f32_values(&cx.split, &names::exp_probs_b(l))?;
        let mut ties = Vec::new();
        let mut wrong = Vec::new();
        for t in 0..m {
            let (got, want) = (
                &ids[t * n_used..][..n_used],
                &ref_ids[t * n_used..][..n_used],
            );
            if got == want {
                continue;
            }
            let mut biased: Vec<f32> = (0..cx.f.n_expert)
                .map(|e| probs[t * cx.f.n_expert + e] + bias[e])
                .collect();
            biased.sort_by(|a, b| b.total_cmp(a));
            let gap = biased[n_used - 1] - biased[n_used];
            if gap < TIE_GAP {
                ties.push(format!("row {t} gap {gap:.2e}"));
            } else {
                wrong.push(format!("row {t}: {got:?} against {want:?} (gap {gap:.2e})"));
            }
        }
        ok &= clause(
            &format!("{tag}_router_ids"),
            wrong.is_empty() && ties.len() <= MAX_TIES,
            &format!(
                "{m} rows of {n_used}: {} differ, {} near ties ({}){}",
                wrong.len(),
                ties.len(),
                if ties.is_empty() {
                    "none".to_string()
                } else {
                    ties.join(", ")
                },
                wrong
                    .first()
                    .map_or(String::new(), |w| format!("; first {w}"))
            ),
        );
        let weight_err = |got: &[f32], want: &[f32]| -> f64 {
            got.iter()
                .zip(want)
                .map(|(&g, &w)| {
                    if g.is_finite() && w.is_finite() {
                        (f64::from(g) - f64::from(w)).abs() / f64::from(w.abs()).max(1e-30)
                    } else {
                        f64::NAN
                    }
                })
                .fold(0.0f64, |a, e| {
                    if e.is_nan() || a.is_nan() {
                        f64::NAN
                    } else {
                        a.max(e)
                    }
                })
        };
        if full {
            let ref_norm = tap(man, "ffn_moe_weights_norm", l, m as u64)?;
            let (_, _, ws1) = route(cx, 1.0)?;
            let e = weight_err(&ws1, &ref_norm);
            ok &= clause(
                &format!("{tag}_router_weights_norm"),
                e <= f64::from(W_BAND),
                &format!("worst relative error {e:.3e} (band {W_BAND})"),
            );
        }
        let e = weight_err(&ws, &ref_w);
        ok &= clause(
            &format!("{tag}_router_weights_scaled"),
            e <= f64::from(W_BAND),
            &format!(
                "scale {}: worst relative error {e:.3e} (band {W_BAND})",
                cx.f.scale
            ),
        );

        // --- the card tier: the reference's picks, every expert on the card ----------------------
        let sel = DeviceBuffer::from_host(stream, &ref_ids)?;
        let w_d = DeviceBuffer::from_host(stream, &ref_w)?;
        let up_name = names::ffn_up_exps(l);
        let down_name = names::ffn_down_exps(l);
        let stacks = Relu2Stacks::of(&cx.w, [up_name.as_str(), down_name.as_str()])?;
        stacks.check(cx.f.n_expert, cx.bufs.shape())?;
        let gain_name = ffn_post_exp_norm(l);
        let gain = cx.w.f32_buf(NAME, &gain_name)?;
        let post = Relu2Post {
            gain,
            eps: cx.f.post_eps,
        };
        let run = Relu2Run {
            layer: l,
            stacks: &stacks,
            normed: &x_d,
            m,
            sel: &sel,
            n_card: cx.f.n_expert,
        };
        let mut acc = DeviceBuffer::<f32>::zeroed(stream, cx.cap * n)?;
        cx.leg.enqueue_post(
            &cx.gpu,
            &mut cx.bufs,
            &run,
            Some(post),
            Some(LegSum {
                w: &w_d,
                acc: &mut acc,
            }),
        )?;
        stream.synchronize()?;
        let card_up = cx.bufs.up().to_host_vec(stream)?[..slots * ff].to_vec();
        let card_down = cx.bufs.down().to_host_vec(stream)?[..slots * n].to_vec();
        let card_post =
            cx.bufs.post().ok_or("the post rows")?.to_host_vec(stream)?[..slots * n].to_vec();
        let card_out = acc.to_host_vec(stream)?[..m * n].to_vec();
        let gains = &cx
            .gains
            .iter()
            .find(|(gl, _)| *gl == l)
            .ok_or("the layer's gain rows")?
            .1;
        let rule = PostNorm::per_expert(gains.clone(), cx.f.n_expert, cx.f.post_eps)
            .ok_or("the per-expert rule")?;
        if full {
            let ref_up = tap(man, "ffn_moe_up", l, m as u64)?;
            let ref_relu = tap(man, "ffn_moe_relu_sqr", l, m as u64)?;
            let ref_down = tap(man, "ffn_moe_down", l, m as u64)?;
            let ref_post = tap(man, "ffn_moe_post_exp_norm", l, m as u64)?;
            ok &= band_clause(&format!("{tag}_card_up"), &card_up, &ref_up, ff, CARD.up);
            // The down's input: the q8_1 columns of the squared ReLU, dequantized.
            let h = cx.bufs.act_h().readback(stream)?;
            let cols = cx.bufs.shape().cap * n_used;
            let mut deq = Vec::with_capacity(slots * ff);
            let mut step_err = 0.0f64;
            for s in 0..slots {
                let (q, d) = h.column(s, ff, cols);
                let up_row = &card_up[s * ff..][..ff];
                for (j, &c) in q.iter().enumerate() {
                    let v = f32::from(c) * d[j / 32];
                    let r = up_row[j].max(0.0);
                    let want = r * r;
                    let half = 0.5 * f64::from(d[j / 32]);
                    let e = (f64::from(v) - f64::from(want)).abs() / half.max(1e-30);
                    step_err = if v.is_finite() {
                        step_err.max(e)
                    } else {
                        f64::NAN
                    };
                    deq.push(v);
                }
            }
            ok &= band_clause(
                &format!("{tag}_card_relu_sqr"),
                &deq,
                &ref_relu,
                ff,
                CARD.relu,
            );
            ok &= clause(
                &format!("{tag}_card_relu_sqr_quant"),
                step_err <= 1.0 + 1e-3,
                &format!(
                    "each value within its block's half step of the card up's squared ReLU: worst \
                     {step_err:.4} half steps"
                ),
            );
            ok &= band_clause(
                &format!("{tag}_card_down"),
                &card_down,
                &ref_down,
                n,
                CARD.down,
            );
            ok &= band_clause(
                &format!("{tag}_card_post_exp_norm"),
                &card_post,
                &ref_post,
                n,
                CARD.post,
            );
            let mut normed = card_down;
            for (s, row) in normed.chunks_exact_mut(n).enumerate() {
                rule.norm_expert(ref_ids[s], row);
            }
            ok &= band_clause(
                &format!("{tag}_card_norm_rule"),
                &card_post,
                &normed,
                n,
                RULE_BAND,
            );
        }
        let ref_out = tap(man, "ffn_moe_out", l, m as u64)?;
        ok &= band_clause(
            &format!("{tag}_card_moe_out"),
            &card_out,
            &ref_out,
            n,
            CARD.out,
        );
        if full && l == LAYERS[0] {
            let x0 = DeviceBuffer::from_host(stream, &x[..n])?;
            let sel0 = DeviceBuffer::from_host(stream, &ref_ids[..n_used])?;
            let w0 = DeviceBuffer::from_host(stream, &ref_w[..n_used])?;
            let mut acc0 = DeviceBuffer::<f32>::zeroed(stream, n)?;
            let run0 = Relu2Run {
                normed: &x0,
                m: 1,
                sel: &sel0,
                ..run
            };
            cx.leg.enqueue_post(
                &cx.gpu,
                &mut cx.step,
                &run0,
                Some(post),
                Some(LegSum {
                    w: &w0,
                    acc: &mut acc0,
                }),
            )?;
            let post0 = cx
                .step
                .post()
                .ok_or("the step's post rows")?
                .to_host_vec(stream)?;
            let out0 = acc0.to_host_vec(stream)?;
            let same = post0[..n_used * n]
                .iter()
                .zip(&card_post[..n_used * n])
                .chain(out0.iter().zip(&card_out[..n]))
                .all(|(a, b)| a.to_bits() == b.to_bits());
            ok &= clause(
                &format!("{tag}_card_step_is_batch"),
                same,
                "token 0 alone: its normed rows and sum the batch run's, bit for bit",
            );
        }

        // --- the host tier: the same picks ------------------------------------------------------
        let src = R8Source::rows(&cx.split);
        let host = cx.host.layer(l)?;
        let mut hs = HostScratch::new(n, ff, n_used)?;
        let (mut h_up, mut h_relu, mut h_down, mut h_post) = (
            Vec::with_capacity(slots * ff),
            Vec::with_capacity(slots * ff),
            Vec::with_capacity(slots * n),
            Vec::with_capacity(slots * n),
        );
        let mut h_out = vec![0.0f32; m * n];
        for t in 0..m {
            let list: Vec<(u32, f32)> = (0..n_used)
                .map(|s| (ref_ids[t * n_used + s], ref_w[t * n_used + s]))
                .collect();
            let xt = Tensor2::from_vec(n, 1, x[t * n..][..n].to_vec());
            host.experts_into(src, &xt, &list, &mut h_out[t * n..][..n], &mut hs)?;
            for (s, &(e, _)) in list.iter().enumerate() {
                h_up.extend_from_slice(&hs.up(s).data);
                h_relu.extend_from_slice(&hs.par(s).data);
                h_down.extend_from_slice(&hs.down(s).data);
                let mut row = hs.down(s).data.clone();
                rule.norm_expert(e, &mut row);
                h_post.extend_from_slice(&row);
            }
        }
        if full {
            let ref_up = tap(man, "ffn_moe_up", l, m as u64)?;
            let ref_relu = tap(man, "ffn_moe_relu_sqr", l, m as u64)?;
            let ref_down = tap(man, "ffn_moe_down", l, m as u64)?;
            let ref_post = tap(man, "ffn_moe_post_exp_norm", l, m as u64)?;
            ok &= band_clause(&format!("{tag}_host_up"), &h_up, &ref_up, ff, HOST.up);
            ok &= band_clause(
                &format!("{tag}_host_relu_sqr"),
                &h_relu,
                &ref_relu,
                ff,
                HOST.relu,
            );
            ok &= band_clause(
                &format!("{tag}_host_down"),
                &h_down,
                &ref_down,
                n,
                HOST.down,
            );
            ok &= band_clause(
                &format!("{tag}_host_post_exp_norm"),
                &h_post,
                &ref_post,
                n,
                HOST.post,
            );
        }
        ok &= band_clause(
            &format!("{tag}_host_moe_out"),
            &h_out,
            &ref_out,
            n,
            HOST.out,
        );

        // --- the shared expert, on the card in every placement ----------------------------------
        let sh = shared(cx, l, &x, m)?;
        let ref_sh = tap(man, "ffn_shexp_out", l, m as u64)?;
        ok &= band_clause(&format!("{tag}_shexp_out"), &sh, &ref_sh, n, SH_BAND);
        Ok(ok)
    }

    /// Layer `l`'s shared expert over `m` rows of `x`: the up site by name, the squared ReLU, the
    /// down site, then `rms_norm` with the shared gain, a unit of up to [`BY_NAME_COLS`] rows at a
    /// time.
    fn shared(cx: &mut Cx, l: usize, x: &[f32], m: usize) -> Result<Vec<f32>, GateError> {
        let (n, sh_ff) = (cx.f.n, cx.f.sh_ff);
        let stream = cx.gpu.stream();
        let up = names::ffn_up_shexp(l);
        let down = names::ffn_down_shexp(l);
        let gain = cx.w.f32_buf(NAME, &ffn_post_shexp_norm(l))?;
        let mut out = Vec::with_capacity(m * n);
        let mut t0 = 0;
        while t0 < m {
            let c = (m - t0).min(BY_NAME_COLS);
            let xs = DeviceBuffer::from_host(stream, &x[t0 * n..(t0 + c) * n])?;
            let mut h = DeviceBuffer::<f32>::zeroed(stream, c * sh_ff)?;
            let mut hr = DeviceBuffer::<f32>::zeroed(stream, c * sh_ff)?;
            let mut d = DeviceBuffer::<f32>::zeroed(stream, c * n)?;
            let mut y = DeviceBuffer::<f32>::zeroed(stream, c * n)?;
            let kernels = (Some(&cx.by_k), Some(&cx.g32));
            cx.by.gemv(
                &cx.gpu,
                kernels,
                (&cx.w, &up),
                l,
                &xs,
                c,
                Out::whole(&mut h),
            )?;
            cx.gpu
                .elem()
                .enqueue_relu_sqr(stream, &h, c * sh_ff, &mut hr)?;
            cx.by.gemv(
                &cx.gpu,
                kernels,
                (&cx.w, &down),
                l,
                &hr,
                c,
                Out::whole(&mut d),
            )?;
            cx.gpu
                .elem()
                .enqueue_rms_norm(stream, &d, gain, cx.f.sh_eps, n, c, &mut y)?;
            out.extend_from_slice(&y.to_host_vec(stream)?);
            t0 += c;
        }
        Ok(out)
    }

    /// The i-quant arm's pairs, `(tag, up type, down type)`: each type in both roles, and the
    /// 1.8 bpw file's mixed layer (an IQ2_XXS up over an IQ1_S down, its layer 31).
    const IQ_PAIRS: [(&str, GgmlType, GgmlType); 3] = [
        ("iq1s", GgmlType::IQ1_S, GgmlType::IQ1_S),
        ("iq2xxs", GgmlType::IQ2_XXS, GgmlType::IQ2_XXS),
        ("iq2xxs_iq1s", GgmlType::IQ2_XXS, GgmlType::IQ1_S),
    ];
    /// The types the arm requantizes the layer's MXFP4 stacks to, each by its card quantizer.
    const IQ_KINDS: [(GgmlType, IqKind); 2] = [
        (GgmlType::IQ1_S, IqKind::Iq1S),
        (GgmlType::IQ2_XXS, IqKind::Iq2Xxs),
    ];
    /// Experts a quantizer batch takes: each widened to f32 on the card first, 32 experts of
    /// 4,194,304 values 537 MB.
    const IQ_BATCH: usize = 32;
    /// The tokens whose card slots the exact clauses dot in f64 (each slot 4.2M products a stage).
    const IQ_EXACT_TOKENS: usize = 2;
    /// A card row's distance from its exact dot over the dot's mass `Σ |w·x|` (module doc).
    const IQ_EXACT: f64 = 1e-5;
    /// The card leg against the host leg on the same i-quant stacks, a row's RMS error over its
    /// RMS (module doc) [derived].
    // PIN(2026-12-05): the first sitting (RTX 5090, set a, 99 picked experts) measured the card
    // against the host at 1.9 – 2.2e-2 and the partial card's joined sum at 1.7 – 2.2e-2, the
    // worst rows of the three pairs: 0.05 is 2.2 times the worst, the inputs frozen.
    const IQ_BAND: f32 = 0.05;

    /// One type's requantized stacks of the arm's layer: the up's and the down's file blocks, the
    /// arm's experts in its order.
    struct IqStacks {
        ty: GgmlType,
        up: Vec<u8>,
        down: Vec<u8>,
    }

    /// The temporary directory of the arm's file, removed when dropped.
    struct TempDir(std::path::PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// The resident name of the `role` stack of `ty`, the arm's experts (`part`: the partial
    /// card's).
    fn iq_name(ty: GgmlType, role: &str, part: bool) -> String {
        let tail = if part { ".part" } else { "" };
        format!("iq.{}.{role}{tail}", format!("{ty:?}").to_lowercase())
    }

    /// The bytes of an expert of `rows` rows of `k` values of `ty`.
    fn expert_bytes(ty: GgmlType, rows: usize, k: usize) -> Result<usize, GateError> {
        let size = ty
            .type_size()
            .ok_or_else(|| format!("{ty:?}: no block size"))? as usize;
        let width = ty
            .blck_size()
            .ok_or_else(|| format!("{ty:?}: no block width"))? as usize;
        Ok(rows * (k / width) * size)
    }

    /// The experts at `at` of a stack of `per` bytes an expert, in that order.
    fn gather(stack: &[u8], per: usize, at: impl IntoIterator<Item = usize>) -> Vec<u8> {
        at.into_iter()
            .flat_map(|e| &stack[e * per..][..per])
            .copied()
            .collect()
    }

    /// Layer `l`'s MXFP4 up and down stacks of `experts`, in that order, requantized to each of
    /// [`IQ_KINDS`] on the card (`iq_quant::IqQuant`, ggml's rules, a uniform importance).
    fn requant(cx: &Cx, l: usize, experts: &[u32]) -> Result<Vec<IqStacks>, GateError> {
        let stream = cx.gpu.stream();
        let (n, ff) = (cx.f.n, cx.f.ff);
        let mut out = Vec::new();
        for (ty, kind) in IQ_KINDS {
            let q = IqQuant::new(cx.gpu.context(), stream, kind)?;
            let mut roles = Vec::new();
            for (name, rows, k) in [
                (names::ffn_up_exps(l), ff, n),
                (names::ffn_down_exps(l), n, ff),
            ] {
                let (_, t) = cx
                    .split
                    .find(&name)
                    .ok_or_else(|| format!("{name}: not a tensor of the fixture"))?;
                if t.ty != GgmlType::MXFP4 {
                    return Err(
                        format!("{name}: {:?}, the fixture's MXFP4 stack wanted", t.ty).into(),
                    );
                }
                let src = cx.split.data(&name)?;
                let per = expert_bytes(GgmlType::MXFP4, rows, k)?;
                if src.len() != cx.f.n_expert * per {
                    return Err(format!(
                        "{name}: {} bytes, {} experts of {per} wanted",
                        src.len(),
                        cx.f.n_expert
                    )
                    .into());
                }
                let qw = DeviceBuffer::from_host(stream, &vec![1.0f32; IQ_BATCH * k])?;
                let mut bytes = Vec::with_capacity(experts.len() * expert_bytes(ty, rows, k)?);
                for batch in experts.chunks(IQ_BATCH) {
                    let chunk = gather(src, per, batch.iter().map(|&e| e as usize));
                    let b = q
                        .quantize(stream, GgmlType::MXFP4, &chunk, k, 0, rows, &qw)
                        .map_err(|e| format!("{name} as {ty:?}: {e}"))?;
                    bytes.extend_from_slice(&b);
                }
                roles.push(bytes);
            }
            let down = roles.pop().ok_or("the down's bytes")?;
            let up = roles.pop().ok_or("the up's bytes")?;
            out.push(IqStacks { ty, up, down });
        }
        Ok(out)
    }

    /// `tensors` (`name, type, dims, bytes`) written to `<dir>/iq.gguf`, opened.
    fn write_split(
        dir: &Path,
        tensors: &[(String, GgmlType, [usize; 3], Vec<u8>)],
    ) -> Result<Split, GateError> {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let path = dir.join("iq.gguf");
        let decls: Vec<TensorDecl> = tensors
            .iter()
            .map(|(name, ty, dims, bytes)| TensorDecl {
                name: name.clone(),
                dims: dims.iter().map(|&d| d as u64).collect(),
                type_id: ty.as_u32(),
                nbytes: bytes.len() as u64,
            })
            .collect();
        let layout = Layout::new(&[], decls).map_err(|e| format!("the arm's layout: {e}"))?;
        let file = std::fs::File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut w = Writer::new(std::io::BufWriter::new(file), layout)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        for (name, _, _, bytes) in tensors {
            w.tensor(name, bytes)
                .map_err(|e| format!("{}: {name}: {e}", path.display()))?;
        }
        w.finish().map_err(|e| format!("{}: {e}", path.display()))?;
        Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()).into())
    }

    /// The exact clause of one stage's card rows: each slot of the first [`IQ_EXACT_TOKENS`]
    /// tokens, its `rows` rows (expert `ids[s]`'s rows of the stack `bytes`, `k` values a row,
    /// dequantized by `gguf::quant::dequant_row`, exact in f32) dotted in f64 with the slot's own
    /// q8_1 column of `act`, within [`IQ_EXACT`] of the dot's mass.
    #[allow(
        clippy::too_many_arguments,
        reason = "one stage: its stack, its widths, its rows, its columns and their ids"
    )]
    fn exact_clause(
        name: &str,
        ty: GgmlType,
        bytes: &[u8],
        (rows, k): (usize, usize),
        got: &[f32],
        act: &Q8Blocks32Host,
        cols: usize,
        ids: &[u32],
    ) -> Result<bool, GateError> {
        let row_bytes = expert_bytes(ty, 1, k)?;
        let mut w = vec![0.0f32; k];
        let (mut worst, mut over, mut first) = (0.0f64, 0usize, String::new());
        for (s, &e) in ids.iter().enumerate() {
            let (q, d8) = act.column(s, k, cols);
            let x: Vec<f64> = q
                .iter()
                .enumerate()
                .map(|(i, &c)| f64::from(c) * f64::from(d8[i / 32]))
                .collect();
            for r in 0..rows {
                let at = (e as usize * rows + r) * row_bytes;
                gguf::quant::dequant_row(ty, &bytes[at..][..row_bytes], &mut w)
                    .map_err(|err| format!("{name}: expert {e} row {r}: {err}"))?;
                let (exact, mass) = w.iter().zip(&x).fold((0.0f64, 0.0f64), |(a, m), (&w, &x)| {
                    let t = f64::from(w) * x;
                    (a + t, m + t.abs())
                });
                let g = f64::from(got[s * rows + r]);
                let dist = (g - exact).abs() / mass.max(1e-30);
                if dist.is_nan() || dist > IQ_EXACT {
                    if over == 0 {
                        first = format!("; first slot {s} row {r}: {g:e} against {exact:e}");
                    }
                    over += 1;
                }
                worst = if dist.is_nan() {
                    f64::NAN
                } else {
                    worst.max(dist)
                };
            }
        }
        Ok(clause(
            name,
            over == 0 && worst.is_finite(),
            &format!(
                "{} slots of {rows} rows: worst {worst:.2e} of the mass (band {IQ_EXACT:e}), {over} \
                 over{first}",
                ids.len()
            ),
        ))
    }

    /// The i-quant arm (set a, the first routed layer): the layer's MXFP4 stacks requantized on
    /// the card to IQ1_S and IQ2_XXS ([`requant`], the experts the set picks), written to a
    /// temporary file the card leg and the host leg both read; per pair of [`IQ_PAIRS`], the
    /// card leg with every picked expert on the card against its exact dots and the host leg,
    /// then a partial card (the experts of id ≢ 1 mod 3, in reverse order) whose card rows are
    /// the card-only run's and whose sum, with the host leg's over the host slots, is the
    /// card-only sum (module doc).
    fn iq_arm(cx: &mut Cx) -> Result<bool, GateError> {
        let l = LAYERS[0];
        let set = ergo::A;
        let tag0 = format!("{}_l{l}_iq", set.trim_start_matches("ref_ergo_"));
        let man = RefManifest::open(&data_dir().join(set), &LCPP)?;
        let m = rows_of(l, tokens_of(set)?)? as usize;
        let (n, ff, n_used, eps) = (cx.f.n, cx.f.ff, cx.f.n_used, cx.f.post_eps);
        let slots = m * n_used;
        let x = tap(&man, "ffn_norm", l, m as u64)?;
        let topk = tap_named("ffn_moe_topk").ok_or("ffn_moe_topk: not a tap")?;
        let ref_ids: Vec<u32> = tap_ids(&man, topk, Some(l as u32), 0, m as u64)?
            .into_iter()
            .map(|i| u32::try_from(i).map_err(|_| format!("{tag0}: id {i}")))
            .collect::<Result<_, _>>()?;
        let ref_w = tap(&man, "ffn_moe_weights_scaled", l, m as u64)?;
        // The picked experts in first-pick order, and each slot's position among them.
        let mut experts: Vec<u32> = Vec::new();
        let mut ids = Vec::with_capacity(slots);
        for &e in &ref_ids {
            if e as usize >= cx.f.n_expert {
                return Err(format!("{tag0}: id {e} of {} experts", cx.f.n_expert).into());
            }
            let j = experts.iter().position(|&p| p == e).unwrap_or_else(|| {
                experts.push(e);
                experts.len() - 1
            });
            ids.push(j as u32);
        }
        let n_card = experts.len();
        // The partial card: the picked experts of id ≢ 1 (mod 3), in reverse order; the rest host.
        let place: Vec<usize> = (0..n_card).filter(|&j| experts[j] % 3 != 1).rev().collect();
        let part_ids: Vec<u32> = ids
            .iter()
            .map(|&j| {
                place
                    .iter()
                    .position(|&p| p == j as usize)
                    .map_or(HOST_SLOT, |p| p as u32)
            })
            .collect();
        let host_slots = part_ids.iter().filter(|&&p| p == HOST_SLOT).count();
        if host_slots == 0 || host_slots == slots {
            return Err(format!(
                "{tag0}: the partial card holds {host_slots} host slots of {slots}"
            )
            .into());
        }

        let t0 = std::time::Instant::now();
        let stacks = requant(cx, l, &experts)?;
        println!(
            "{NAME} {tag0}: {n_card} picked experts of layer {l} requantized to IQ1_S and IQ2_XXS \
             on the card in {:.1} s (untimed); the partial card holds {} of them, {host_slots} of \
             {slots} slots on the host",
            t0.elapsed().as_secs_f64(),
            place.len()
        );
        let mut tensors = Vec::new();
        for s in &stacks {
            let (up_per, down_per) = (expert_bytes(s.ty, ff, n)?, expert_bytes(s.ty, n, ff)?);
            tensors.push((
                iq_name(s.ty, "up", false),
                s.ty,
                [n, ff, n_card],
                s.up.clone(),
            ));
            tensors.push((
                iq_name(s.ty, "down", false),
                s.ty,
                [ff, n, n_card],
                s.down.clone(),
            ));
            let p = place.len();
            let up = gather(&s.up, up_per, place.iter().copied());
            let down = gather(&s.down, down_per, place.iter().copied());
            tensors.push((iq_name(s.ty, "up", true), s.ty, [n, ff, p], up));
            tensors.push((iq_name(s.ty, "down", true), s.ty, [ff, n, p], down));
        }
        let dir =
            TempDir(std::env::temp_dir().join(format!("bloomery-{NAME}-{}", std::process::id())));
        let split = write_split(&dir.0, &tensors)?;
        drop(tensors);
        let stream = cx.gpu.stream();
        let card = |t: &TensorInfo| Some(accepts::leg_card_format(t.ty));
        let w = Weights::load_where_as(stream, &split, |_| true, &card)?;
        let split = Arc::new(split);
        let widths = HostWidths {
            embd: n,
            ff,
            n_used,
        };
        let mut host = HostRun::build_at(
            Arc::clone(&split),
            0..IQ_PAIRS.len(),
            false,
            widths,
            |src| {
                IQ_PAIRS
                    .iter()
                    .map(|&(_, up_ty, dn_ty)| {
                        let (up, down) =
                            (iq_name(up_ty, "up", false), iq_name(dn_ty, "down", false));
                        let spec = Relu2Spec {
                            up: &up,
                            down: &down,
                            n_expert: n_card,
                            embd: n,
                            ff,
                        };
                        HostLayer::build_relu2(src, &spec)
                    })
                    .collect::<Result<Vec<_>, _>>()
            },
        )?;
        let gains = &cx
            .gains
            .iter()
            .find(|(gl, _)| *gl == l)
            .ok_or("the layer's gain rows")?
            .1;
        let gains_all: Vec<f32> = experts
            .iter()
            .flat_map(|&e| &gains[e as usize * n..][..n])
            .copied()
            .collect();
        let gains_part: Vec<f32> = place
            .iter()
            .flat_map(|&j| &gains_all[j * n..][..n])
            .copied()
            .collect();
        for i in 0..IQ_PAIRS.len() {
            host.set_post_expert_norm(i, gains_all.clone(), eps)?;
        }
        let x_d = DeviceBuffer::from_host(stream, &x)?;
        let w_d = DeviceBuffer::from_host(stream, &ref_w)?;
        let sel = DeviceBuffer::from_host(stream, &ids)?;
        let sel_part = DeviceBuffer::from_host(stream, &part_ids)?;
        // Every slot one expert on: the rows the partial run must leave on its host slots.
        let shifted: Vec<u32> = ids.iter().map(|&j| (j + 1) % n_card as u32).collect();
        let sel_shift = DeviceBuffer::from_host(stream, &shifted)?;
        let gain_all_d = DeviceBuffer::from_host(stream, &gains_all)?;
        let gain_part_d = DeviceBuffer::from_host(stream, &gains_part)?;
        let src = R8Source::rows(&split);
        let mut hs = HostScratch::new(n, ff, n_used)?;
        // The host leg over the slots `keep` admits, a token at a time: the routed sum.
        let mut host_sum =
            |hl: &HostLayer, keep: &dyn Fn(usize) -> bool| -> Result<Vec<f32>, GateError> {
                let mut out = vec![0.0f32; m * n];
                for t in 0..m {
                    let list: Vec<(u32, f32)> = (t * n_used..(t + 1) * n_used)
                        .filter(|&s| keep(s))
                        .map(|s| (ids[s], ref_w[s]))
                        .collect();
                    if list.is_empty() {
                        continue;
                    }
                    let xt = Tensor2::from_vec(n, 1, x[t * n..][..n].to_vec());
                    hl.experts_into(src, &xt, &list, &mut out[t * n..][..n], &mut hs)?;
                }
                Ok(out)
            };
        let exact_slots = IQ_EXACT_TOKENS.min(m) * n_used;
        let of = |ty: GgmlType| -> Result<&IqStacks, GateError> {
            stacks
                .iter()
                .find(|s| s.ty == ty)
                .ok_or_else(|| "a requantized type".into())
        };
        let mut ok = true;
        for (i, &(p, up_ty, dn_ty)) in IQ_PAIRS.iter().enumerate() {
            let tag = format!("{tag0}_{p}");
            let shape = cx.bufs.shape();
            let (up_name, down_name) = (iq_name(up_ty, "up", false), iq_name(dn_ty, "down", false));
            let card_stacks = Relu2Stacks::of(&w, [up_name.as_str(), down_name.as_str()])?;
            card_stacks.check(n_card, shape)?;
            let run = Relu2Run {
                layer: l,
                stacks: &card_stacks,
                normed: &x_d,
                m,
                sel: &sel,
                n_card,
            };
            let mut acc = DeviceBuffer::<f32>::zeroed(stream, cx.cap * n)?;
            cx.leg.enqueue_post(
                &cx.gpu,
                &mut cx.bufs,
                &run,
                Some(Relu2Post {
                    gain: &gain_all_d,
                    eps,
                }),
                Some(LegSum {
                    w: &w_d,
                    acc: &mut acc,
                }),
            )?;
            stream.synchronize()?;
            let card_up = cx.bufs.up().to_host_vec(stream)?[..slots * ff].to_vec();
            let card_down = cx.bufs.down().to_host_vec(stream)?[..slots * n].to_vec();
            let card_post =
                cx.bufs.post().ok_or("the post rows")?.to_host_vec(stream)?[..slots * n].to_vec();
            let card_out = acc.to_host_vec(stream)?[..m * n].to_vec();
            let cols = shape.cap * n_used;
            let ax = cx.bufs.act_x().readback(stream)?;
            let ah = cx.bufs.act_h().readback(stream)?;
            ok &= exact_clause(
                &format!("{tag}_card_up_exact"),
                up_ty,
                &of(up_ty)?.up,
                (ff, n),
                &card_up,
                &ax,
                cols,
                &ids[..exact_slots],
            )?;
            ok &= exact_clause(
                &format!("{tag}_card_down_exact"),
                dn_ty,
                &of(dn_ty)?.down,
                (n, ff),
                &card_down,
                &ah,
                cols,
                &ids[..exact_slots],
            )?;
            let hl = host.layer(i)?;
            let h_out = host_sum(hl, &|_| true)?;
            ok &= band_clause(
                &format!("{tag}_card_host_moe_out"),
                &card_out,
                &h_out,
                n,
                IQ_BAND,
            );

            // The partial card, over buffers a run of every slot one expert on filled first: a
            // host slot keeps that run's rows (its own expert's are the card-only run's), and a
            // write there, even of a column the repeating quantizer left alone, changes them.
            let (pu, pd) = (iq_name(up_ty, "up", true), iq_name(dn_ty, "down", true));
            let part_stacks = Relu2Stacks::of(&w, [pu.as_str(), pd.as_str()])?;
            part_stacks.check(place.len(), shape)?;
            let mut bufs = Relu2Bufs::with_post(stream, shape)?;
            let run_shift = Relu2Run {
                sel: &sel_shift,
                ..run
            };
            cx.leg.enqueue_post(
                &cx.gpu,
                &mut bufs,
                &run_shift,
                Some(Relu2Post {
                    gain: &gain_all_d,
                    eps,
                }),
                None,
            )?;
            stream.synchronize()?;
            let pre_up = bufs.up().to_host_vec(stream)?;
            let pre_down = bufs.down().to_host_vec(stream)?;
            let pre_post = bufs.post().ok_or("the post rows")?.to_host_vec(stream)?;
            let run_part = Relu2Run {
                stacks: &part_stacks,
                sel: &sel_part,
                n_card: place.len(),
                ..run
            };
            let mut acc_part = DeviceBuffer::<f32>::zeroed(stream, cx.cap * n)?;
            cx.leg.enqueue_post(
                &cx.gpu,
                &mut bufs,
                &run_part,
                Some(Relu2Post {
                    gain: &gain_part_d,
                    eps,
                }),
                Some(LegSum {
                    w: &w_d,
                    acc: &mut acc_part,
                }),
            )?;
            stream.synchronize()?;
            let fault = cx.gpu.take_fault()?;
            let part_up = bufs.up().to_host_vec(stream)?;
            let part_down = bufs.down().to_host_vec(stream)?;
            let part_post = bufs.post().ok_or("the post rows")?.to_host_vec(stream)?;
            let mut bad = Vec::new();
            if let Some(f) = fault {
                bad.push(format!("the runs raised {f:?}"));
            }
            for (s, &pl) in part_ids.iter().enumerate() {
                let (u, d) = (s * ff..(s + 1) * ff, s * n..(s + 1) * n);
                let rows = if pl == HOST_SLOT {
                    [
                        (&part_up[u.clone()], &pre_up[u]),
                        (&part_down[d.clone()], &pre_down[d.clone()]),
                        (&part_post[d.clone()], &pre_post[d]),
                    ]
                } else {
                    [
                        (&part_up[u.clone()], &card_up[u]),
                        (&part_down[d.clone()], &card_down[d.clone()]),
                        (&part_post[d.clone()], &card_post[d]),
                    ]
                };
                let fine = rows
                    .iter()
                    .all(|(g, c)| g.iter().zip(*c).all(|(a, b)| a.to_bits() == b.to_bits()));
                if !fine {
                    bad.push(format!(
                        "slot {s} ({}): {}",
                        if pl == HOST_SLOT { "host" } else { "card" },
                        if pl == HOST_SLOT {
                            "written"
                        } else {
                            "not the card-only run's rows"
                        }
                    ));
                }
            }
            ok &= clause(
                &format!("{tag}_partial_rows"),
                bad.is_empty(),
                &format!(
                    "{} card experts of {n_card}, {host_slots} host slots of {slots}: card slots' \
                     up, down and normed rows the card-only run's bit for bit, host slots the rows \
                     an earlier run left, no fault: {} findings{}",
                    place.len(),
                    bad.len(),
                    bad.first()
                        .map_or(String::new(), |b| format!("; first {b}"))
                ),
            );
            let h_part = host_sum(hl, &|s| part_ids[s] == HOST_SLOT)?;
            let joined: Vec<f32> = acc_part.to_host_vec(stream)?[..m * n]
                .iter()
                .zip(&h_part)
                .map(|(c, h)| c + h)
                .collect();
            ok &= band_clause(
                &format!("{tag}_partial_moe_out"),
                &joined,
                &card_out,
                n,
                IQ_BAND,
            );
        }
        drop(dir);
        Ok(ok)
    }

    /// The refusals: each by name, nothing launched.
    fn refusals(cx: &mut Cx) -> Result<bool, GateError> {
        let l = LAYERS[0];
        let stream = cx.gpu.stream();
        let up = names::ffn_up_exps(l);
        let down = names::ffn_down_exps(l);
        let stacks = Relu2Stacks::of(&cx.w, [up.as_str(), down.as_str()])?;
        let x = DeviceBuffer::<f32>::zeroed(stream, cx.f.n)?;
        let sel = DeviceBuffer::from_host(stream, &vec![0u32; cx.f.n_used])?;
        let run = Relu2Run {
            layer: l,
            stacks: &stacks,
            normed: &x,
            m: 1,
            sel: &sel,
            n_card: cx.f.n_expert,
        };
        let gain = cx.w.f32_buf(NAME, &ffn_post_exp_norm(l))?;
        let mut plain = Relu2Bufs::new(
            stream,
            LegShape {
                cap: 1,
                slots_per_col: cx.f.n_used,
                n: cx.f.n,
                ff: cx.f.ff,
            },
        )?;
        let named = |r: Result<(), GpuError>, what: &str| -> bool {
            match r {
                Err(e) => clause(&format!("refused_{what}"), true, &format!("{e}")),
                Ok(()) => clause(&format!("refused_{what}"), false, "ran"),
            }
        };
        let post = Relu2Post {
            gain,
            eps: cx.f.post_eps,
        };
        let mut ok = named(
            cx.leg
                .enqueue_post(&cx.gpu, &mut plain, &run, Some(post), None),
            "post_without_rows",
        );
        let short = DeviceBuffer::<f32>::zeroed(stream, cx.f.n * (cx.f.n_expert - 1))?;
        ok &= named(
            cx.leg.enqueue_post(
                &cx.gpu,
                &mut cx.step,
                &run,
                Some(Relu2Post {
                    gain: &short,
                    eps: cx.f.post_eps,
                }),
                None,
            ),
            "post_short_gain",
        );
        let (n, n_expert, eps) = (cx.f.n, cx.f.n_expert, cx.f.post_eps);
        let host_refused = |r: Result<(), GpuError>, what: &str| -> bool {
            let detail = r.err().map_or("accepted".to_string(), |e| e.to_string());
            clause(
                &format!("refused_host_{what}"),
                detail != "accepted",
                &detail,
            )
        };
        ok &= host_refused(
            cx.host
                .set_post_expert_norm(l, vec![1.0; n * (n_expert - 1)], eps),
            "expert_count",
        );
        ok &= host_refused(
            cx.host.set_post_expert_norm(l, vec![1.0; n + 1], eps),
            "partial_row",
        );
        ok &= host_refused(
            cx.host
                .set_post_expert_norm(0, vec![1.0; n * n_expert], eps),
            "no_host_share",
        );
        ok &= host_refused(
            cx.host
                .set_post_expert_norm(l, vec![1.0; n * n_expert], 0.0),
            "epsilon",
        );
        Ok(ok)
    }
}
