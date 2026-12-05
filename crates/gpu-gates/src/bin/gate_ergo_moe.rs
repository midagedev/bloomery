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
    use bloomery_gpu::route_body::sigmoid_256_8::{self, RouterKernels};
    use bloomery_gpu::routed_block::{RouteIn, RoutedRows, RouterEntry as _};
    use bloomery_gpu::site::{BY_NAME_COLS, ByName, ByNameKernels, Out};
    use bloomery_gpu::weights::Weights;
    use bloomery_gpu::{Gpu, GpuError};
    use bloomery_gpu_gates::{GateError, checks_failed, data_dir, verdict};
    use cuda_core::DeviceBuffer;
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
