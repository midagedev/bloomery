//! The `E` sublayer of Mistral 5 and the `-` dense FFN, as host reference math over f32 weights.
//!
//! Reference: `nvidia/moe.py` (`MistralLatentMoE`, `sigmoid_bias_routing`, `clamped_relu2`), `nvidia/mlp.py`
//! (`ClampedReLU2FeedForward`) and `nvidia/model.py:447-685`.
//!
//! A trunk block's routed branch reads the **block-start row** (the shortcut: the block's input streams mixed by
//! `shortcut_moe_reader.read_logit` and normed by `shortcut_moe_pre_norm`), never the post-mixer row. Its router (`gate`), its latent
//! down-projection, its experts, `routed_expert_norm` and `routed_expert_up_proj` are therefore a function of the block's input
//! streams alone; only the shared expert reads the FFN input (after the mixer's write). A host expert call can start the moment the
//! previous block has written. A next-token block without the shortcut norm (`mtp.shortcut_moe` false) routes on the FFN input.
//!
//! One branch, in the reference's order: `logits = gate @ shortcut` (f32); `latent = down_proj @ shortcut`; the router picks
//! `n_used` of `n_experts` by `sigmoid(logit) + bias` or `logit + bias` ([`BiasSpace`]; ties go to the lower expert), weighs them by the
//! unbiased `sigmoid(logit)` renormalised to 1 and scaled by `routed_scale`; each picked expert is the non-gated
//! `w2 @ clamped_relu2(w1 @ latent)` in the latent width; the weighted sum over the slots goes through one RMS norm (`routed_expert_norm`)
//! and `up_proj` back to `dim`.
//!
//! The same math as the Bolt latent relu² MoE (`arch::nemotron_h_moe`, `moe::Relu2Spec`): a down-projection to a latent width, non-gated
//! experts in it, the slot-order weighted sum and an up-projection; a selection bias that steers the pick only, unbiased scores
//! renormalised and scaled. What differs: the activation is `relu(s * tanh(x / s))^2` (not plain relu²); the router and the
//! down-projection read the block-start row; `routed_expert_norm` is one norm over the summed latent (Bolt's per-expert output norm is a
//! different thing); and Bolt's host tier is GGUF-backed (`R8Source`, quantized rows) where these functions take f32 slices, so
//! nothing here is reused from it but the arithmetic.

use super::forward::{Shared, par_chunks};
use super::wide::{RefError, ensure_finite, expect_len, rms_norm_row, round_bf16, sigmoid};

/// `router_bias_space`: where the load-balancing bias is added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiasSpace {
    /// The selection key is `sigmoid(logit) + bias` (Nano).
    Score,
    /// The selection key is `logit + bias`.
    Logit,
}

impl BiasSpace {
    /// The space the header's `expert_bias_space` and the params' `router_bias_space` spell `name`.
    #[must_use]
    pub fn of(name: &str) -> Option<BiasSpace> {
        match name {
            "score" => Some(BiasSpace::Score),
            "logit" => Some(BiasSpace::Logit),
            _ => None,
        }
    }

    /// [`BiasSpace::of`]'s word.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            BiasSpace::Score => "score",
            BiasSpace::Logit => "logit",
        }
    }

    /// The selection key of an expert of router logit `logit` and bias `bias`.
    #[must_use]
    pub fn key(self, logit: f32, bias: f32) -> f32 {
        match self {
            BiasSpace::Score => sigmoid(logit) + bias,
            BiasSpace::Logit => logit + bias,
        }
    }
}

/// The shapes and scalars of one MoE block (`params.json` `moe` and `dim`, `norm_eps`, `squared_relu_tanh_clamp_scale`).
#[derive(Clone, Copy, Debug)]
pub struct MoeSpec {
    /// `dim` (3072): the width of a stream and of the gate's input.
    pub dim: usize,
    /// `moe.expert_latent_dim` (768).
    pub latent: usize,
    /// `moe.num_experts` (512).
    pub n_experts: usize,
    /// `moe.num_experts_per_tok` (10).
    pub n_used: usize,
    /// `moe.expert_hidden_dim` (4096).
    pub expert_ff: usize,
    /// `moe.routed_scale` (3.16), applied to the router weights.
    pub routed_scale: f32,
    /// `squared_relu_tanh_clamp_scale` (16).
    pub clamp_scale: f32,
    /// `norm_eps` (1e-5): the routed norm's.
    pub norm_eps: f32,
    /// `moe.router_bias_space`.
    pub bias_space: BiasSpace,
}

impl MoeSpec {
    fn check(&self) -> Result<(), RefError> {
        if self.dim == 0 || self.latent == 0 || self.n_experts == 0 || self.expert_ff == 0 {
            return Err(RefError::Spec {
                what: "moe: dim, latent, n_experts and expert_ff are above 0",
            });
        }
        if self.n_used == 0 || self.n_used > self.n_experts {
            return Err(RefError::Spec {
                what: "moe: n_used is above 0 and within n_experts",
            });
        }
        if !(self.clamp_scale.is_finite()
            && self.clamp_scale > 0.0
            && self.routed_scale.is_finite())
        {
            return Err(RefError::Spec {
                what: "moe: clamp_scale is finite and above 0, routed_scale is finite",
            });
        }
        Ok(())
    }
}

/// What the router chose for one token: expert ids and their weights, in slot order (the best key first).
#[derive(Clone, Debug, PartialEq)]
pub struct Picks {
    /// `n_used` expert indices.
    pub ids: Vec<u32>,
    /// Per slot: `sigmoid(logit)` of the pick over the sum of the picks' `sigmoid(logit)`, times `routed_scale`.
    pub weights: Vec<f32>,
}

/// The router on one token's logits: the `n_used` largest keys, equal keys to the lower expert index (the Triton kernel's packed
/// `(key, reversed index)` maximum, `moe.py:78-92`), weights from the unbiased scores. `biases` is `None` for a checkpoint without
/// `use_load_balancing_bias` (the key is then the score). A NaN or an infinity in the logits or biases is refused: the kernel
/// would turn a NaN key into `+inf` and pick it first.
pub fn route(spec: &MoeSpec, logits: &[f32], biases: Option<&[f32]>) -> Result<Picks, RefError> {
    spec.check()?;
    expect_len("router logits", logits, spec.n_experts)?;
    ensure_finite("router logits", logits)?;
    if let Some(b) = biases {
        expect_len("router biases", b, spec.n_experts)?;
        ensure_finite("router biases", b)?;
    }
    let keys: Vec<f32> = logits
        .iter()
        .enumerate()
        .map(|(e, &l)| match biases {
            None => sigmoid(l),
            Some(b) => spec.bias_space.key(l, b[e]),
        })
        .collect();
    let n = u32::try_from(spec.n_experts).map_err(|_| RefError::Spec {
        what: "moe: n_experts fits in 32 bits",
    })?;
    let mut order: Vec<u32> = (0..n).collect();
    order.sort_by(|&a, &b| {
        keys[b as usize]
            .total_cmp(&keys[a as usize])
            .then(a.cmp(&b))
    });
    let ids = order[..spec.n_used].to_vec();
    let scores: Vec<f32> = ids.iter().map(|&e| sigmoid(logits[e as usize])).collect();
    let sum: f32 = scores.iter().sum();
    let weights = scores
        .iter()
        .map(|&s| s / sum * spec.routed_scale)
        .collect();
    Ok(Picks { ids, weights })
}

/// `relu` that keeps a NaN (`torch.relu`, the kernel's `PropagateNan.ALL`): `f32::max` would turn it into 0.
fn relu(x: f32) -> f32 {
    if x.is_nan() { x } else { x.max(0.0) }
}

/// `relu(s * tanh(x / s))^2` in f32: the dense FFN's and the shared expert's activation as `mlp.py`'s kernel computes it, and the
/// routed experts' with no rounding point. With `s` 16 `x / s` and `x * (1 / s)` are the same value.
#[must_use]
pub fn clamped_relu2(x: f32, scale: f32) -> f32 {
    let r = relu(scale * (x / scale).tanh());
    r * r
}

/// The routed experts' activation as the served model computes it: the clamped value is rounded to bf16 before the relu and the
/// square (`moe.py:195-199` and the Humming kernel's `__float2bfloat16_rn`). The square is returned unrounded; the reference
/// then stores it in bf16. A verification-side form: the engine runs [`clamped_relu2`].
#[must_use]
pub fn clamped_relu2_routed_bf16(x: f32, scale: f32) -> f32 {
    let r = relu(round_bf16(scale * (x / scale).tanh()));
    r * r
}

/// `W x` for a row-major `W[rows][cols]` (the checkpoint's `[out, in]`), each dot accumulated in f64. Lengths are the caller's.
/// A product big enough to pay for a dispatch runs its rows on the pool ([`par_chunks`]); a row's value does not depend on the split.
pub(super) fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    debug_assert!(
        w.len() == rows * cols && x.len() == cols,
        "callers check the lengths"
    );
    let mut out = vec![0.0f32; rows];
    let shared = Shared::new(&mut out);
    par_chunks(rows, rows * cols, |r| {
        for j in r {
            let v = w[j * cols..(j + 1) * cols]
                .iter()
                .zip(x)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>() as f32;
            // SAFETY: `j` is inside this chunk's range of `0..rows`, which no other chunk has.
            unsafe { shared.put(j, v) };
        }
    });
    out
}

/// A non-gated clamped-relu² FFN: the dense `-` sublayer (`ffn.ffn.w1`, `w2`) and the MoE's shared expert (`shared_experts.w1`, `w2`).
#[derive(Clone, Copy, Debug)]
pub struct FfnWeights<'a> {
    /// `[ff][dim]`.
    pub w1: &'a [f32],
    /// `[dim][ff]`.
    pub w2: &'a [f32],
}

/// `w2 @ clamped_relu2(w1 @ x)` for one token's FFN input `x[dim]`; the width `ff` is `w1`'s rows.
pub fn ffn(
    dim: usize,
    clamp_scale: f32,
    w: FfnWeights<'_>,
    x: &[f32],
) -> Result<Vec<f32>, RefError> {
    if dim == 0 || w.w1.is_empty() || !w.w1.len().is_multiple_of(dim) {
        return Err(RefError::Spec {
            what: "ffn: w1 is [ff][dim] with ff and dim above 0",
        });
    }
    let ff = w.w1.len() / dim;
    expect_len("ffn input", x, dim)?;
    expect_len("ffn w2", w.w2, dim * ff)?;
    let hidden: Vec<f32> = matvec(w.w1, ff, dim, x)
        .into_iter()
        .map(|h| clamped_relu2(h, clamp_scale))
        .collect();
    Ok(matvec(w.w2, dim, ff, &hidden))
}

/// One MoE block's routed-branch weights, as f32 slices (a loader unpacks MXFP4 experts into these; no loader here).
#[derive(Clone, Copy, Debug)]
pub struct RoutedWeights<'a> {
    /// `gate.weight`, `[n_experts][dim]`.
    pub gate: &'a [f32],
    /// `router_biases`, `[n_experts]`; `None` where the checkpoint has none.
    pub biases: Option<&'a [f32]>,
    /// `routed_expert_down_proj.weight`, `[latent][dim]`.
    pub down_proj: &'a [f32],
    /// Every expert's `w1`, `[n_experts][expert_ff][latent]`.
    pub w1: &'a [f32],
    /// Every expert's `w2`, `[n_experts][latent][expert_ff]`.
    pub w2: &'a [f32],
    /// `routed_expert_norm.weight`, `[latent]`.
    pub norm: &'a [f32],
    /// `routed_expert_up_proj.weight`, `[dim][latent]`.
    pub up_proj: &'a [f32],
}

impl RoutedWeights<'_> {
    fn check(&self, spec: &MoeSpec) -> Result<(), RefError> {
        spec.check()?;
        let (d, l, e, ff) = (spec.dim, spec.latent, spec.n_experts, spec.expert_ff);
        expect_len("gate", self.gate, e * d)?;
        if let Some(b) = self.biases {
            expect_len("router biases", b, e)?;
        }
        expect_len("routed_expert_down_proj", self.down_proj, l * d)?;
        expect_len("experts w1", self.w1, e * ff * l)?;
        expect_len("experts w2", self.w2, e * l * ff)?;
        expect_len("routed_expert_norm", self.norm, l)?;
        expect_len("routed_expert_up_proj", self.up_proj, d * l)
    }
}

/// The routed branch's first half, from the shortcut row: the router's logits and the latent input of the experts.
#[derive(Clone, Debug, PartialEq)]
pub struct Prologue {
    /// `gate @ shortcut`, `[n_experts]`, f32.
    pub logits: Vec<f32>,
    /// `down_proj @ shortcut`, `[latent]`.
    pub latent: Vec<f32>,
}

/// The gate and the latent down-projection of one token's shortcut row `[dim]`.
pub fn prologue(
    spec: &MoeSpec,
    w: &RoutedWeights<'_>,
    shortcut: &[f32],
) -> Result<Prologue, RefError> {
    w.check(spec)?;
    expect_len("shortcut row", shortcut, spec.dim)?;
    Ok(Prologue {
        logits: matvec(w.gate, spec.n_experts, spec.dim, shortcut),
        latent: matvec(w.down_proj, spec.latent, spec.dim, shortcut),
    })
}

/// The picked experts on one token's latent `[latent]`: the sum over the slots, in slot order, of `weight * w2 @ clamped_relu2(w1 @
/// latent)`; `[latent]`, before the routed norm.
pub fn experts(
    spec: &MoeSpec,
    w: &RoutedWeights<'_>,
    latent: &[f32],
    picks: &Picks,
) -> Result<Vec<f32>, RefError> {
    w.check(spec)?;
    expect_len("latent", latent, spec.latent)?;
    if picks.ids.len() != picks.weights.len() {
        return Err(RefError::Spec {
            what: "picks: one weight per expert id",
        });
    }
    let (l, ff) = (spec.latent, spec.expert_ff);
    let mut sum = vec![0.0f32; l];
    for (&id, &weight) in picks.ids.iter().zip(&picks.weights) {
        let e = id as usize;
        if e >= spec.n_experts {
            return Err(RefError::Spec {
                what: "picks: an expert id is below n_experts",
            });
        }
        let hidden: Vec<f32> = matvec(&w.w1[e * ff * l..(e + 1) * ff * l], ff, l, latent)
            .into_iter()
            .map(|h| clamped_relu2(h, spec.clamp_scale))
            .collect();
        let out = matvec(&w.w2[e * l * ff..(e + 1) * l * ff], l, ff, &hidden);
        for (s, &o) in sum.iter_mut().zip(&out) {
            *s += weight * o;
        }
    }
    Ok(sum)
}

/// The routed branch's last half: `routed_expert_norm` over the summed latent, then `routed_expert_up_proj` to `[dim]`.
pub fn epilogue(
    spec: &MoeSpec,
    w: &RoutedWeights<'_>,
    latent_sum: &[f32],
) -> Result<Vec<f32>, RefError> {
    w.check(spec)?;
    expect_len("summed latent", latent_sum, spec.latent)?;
    let normed = rms_norm_row(latent_sum, w.norm, spec.norm_eps);
    Ok(matvec(w.up_proj, spec.dim, spec.latent, &normed))
}

/// Every stage of one token's routed branch.
#[derive(Clone, Debug, PartialEq)]
pub struct Routed {
    /// The router's logits.
    pub logits: Vec<f32>,
    /// The router's picks.
    pub picks: Picks,
    /// The latent the experts read.
    pub latent: Vec<f32>,
    /// The experts' weighted sum, before the norm.
    pub latent_sum: Vec<f32>,
    /// The branch's output `[dim]`, after the norm and the up-projection.
    pub out: Vec<f32>,
}

/// The whole routed branch of one token from its shortcut row: [`prologue`], [`route`], [`experts`], [`epilogue`].
pub fn routed_branch(
    spec: &MoeSpec,
    w: &RoutedWeights<'_>,
    shortcut: &[f32],
) -> Result<Routed, RefError> {
    let Prologue { logits, latent } = prologue(spec, w, shortcut)?;
    let picks = route(spec, &logits, w.biases)?;
    let latent_sum = experts(spec, w, &latent, &picks)?;
    let out = epilogue(spec, w, &latent_sum)?;
    Ok(Routed {
        logits,
        picks,
        latent,
        latent_sum,
        out,
    })
}

#[cfg(test)]
mod tests {
    use super::super::wide::fixture::{Fixture, close};
    use super::*;

    /// Band, relative to the tap's max, for the routed branch and the FFNs. Derived worst case: a 32..40-term dot is within
    /// 40 * 6e-8 = 2.4e-6, and the branch is a chain of 6 such stages (gate, down, expert w1 and w2, norm, up), so 1e-5 bounds it
    /// from above. Measured on the Spark (aarch64) 2026-12-18: 2.9e-7; the band is 10x that. The picks are compared exactly: the
    /// fixture's narrowest key gap is 2.6e-3, four orders above this error.
    const F32_BAND: f64 = 3e-6;

    fn spec_of(f: &Fixture) -> MoeSpec {
        MoeSpec {
            dim: f.spec_usize("dim"),
            latent: f.spec_usize("latent"),
            n_experts: f.spec_usize("n_experts"),
            n_used: f.spec_usize("n_used"),
            expert_ff: f.spec_usize("expert_ff"),
            routed_scale: f.spec_f32("routed_scale"),
            clamp_scale: f.spec_f32("clamp_scale"),
            norm_eps: f.spec_f32("norm_eps"),
            bias_space: BiasSpace::Score,
        }
    }

    fn router_case(f: &Fixture, space: &str, bias_space: BiasSpace) {
        let spec = MoeSpec {
            bias_space,
            ..spec_of(f)
        };
        let logits = f.get(&format!("r.{space}.logits"));
        let bias = f.get(&format!("r.{space}.bias"));
        let ids = f.ints(&format!("r.{space}.ids"));
        let weights = f.get(&format!("r.{space}.weights"));
        let k = spec.n_used;
        for (t, row) in logits.chunks_exact(spec.n_experts).enumerate() {
            let picks = route(&spec, row, Some(bias)).unwrap();
            assert_eq!(
                picks.ids,
                &ids[t * k..(t + 1) * k],
                "{space} picks of token {t}"
            );
            close(
                &format!("{space} weights of token {t}"),
                &picks.weights,
                &weights[t * k..(t + 1) * k],
                F32_BAND,
            );
        }
    }

    #[test]
    fn router_picks_equal_the_reference_in_score_and_logit_space() {
        let f = Fixture::load();
        router_case(&f, "score", BiasSpace::Score);
        router_case(&f, "logit", BiasSpace::Logit);
    }

    #[test]
    fn equal_keys_go_to_the_lower_expert() {
        let f = Fixture::load();
        let spec = spec_of(&f);
        let picks = route(&spec, f.get("r.tie.logits"), Some(f.get("r.tie.bias"))).unwrap();
        assert_eq!(picks.ids, f.ints("r.tie.ids"));
        // 8 leaders, then 4 experts tie for the last 2 slots: experts 5 and 9, not 14 and 21.
        let mut cut: Vec<u32> = picks.ids[8..].to_vec();
        cut.sort_unstable();
        assert_eq!(cut, [5, 9]);
        close(
            "tie weights",
            &picks.weights,
            f.get("r.tie.weights"),
            F32_BAND,
        );
    }

    #[test]
    fn the_router_refuses_a_non_finite_logit_and_a_bad_spec() {
        let f = Fixture::load();
        let spec = spec_of(&f);
        let mut logits = f.get("r.score.logits")[..spec.n_experts].to_vec();
        logits[3] = f32::NAN;
        assert_eq!(
            route(&spec, &logits, None).unwrap_err(),
            RefError::NonFinite {
                what: "router logits",
                token: 0,
                index: 3
            }
        );
        let wide = MoeSpec {
            n_used: spec.n_experts + 1,
            ..spec
        };
        assert!(matches!(
            route(&wide, &logits, None),
            Err(RefError::Spec { .. })
        ));
    }

    #[test]
    fn clamped_relu2_matches_the_reference_over_its_range() {
        let f = Fixture::load();
        let scale = f.spec_f32("clamp_scale");
        for (&x, &want) in f.get("c.x").iter().zip(f.get("c.f32")) {
            let got = clamped_relu2(x, scale);
            assert!(
                (got - want).abs() <= 1e-6 * want.abs(),
                "clamped_relu2({x}) = {got}, reference {want}"
            );
        }
        // The clamp is not a plain relu²: at 40 it is (16 * tanh(2.5))² = 249.19, not 1600.
        assert!((clamped_relu2(40.0, scale) - 249.19).abs() < 0.1);
        assert!(clamped_relu2(f32::NAN, scale).is_nan());
        assert_eq!(clamped_relu2(-5.0, scale), 0.0);
    }

    #[test]
    fn the_routed_experts_round_the_clamped_value_to_bf16() {
        let f = Fixture::load();
        let scale = f.spec_f32("clamp_scale");
        let mut differing = 0;
        for (&x, &want) in f.get("c.x_bf16").iter().zip(f.get("c.routed_bf16")) {
            let got = round_bf16(clamped_relu2_routed_bf16(x, scale));
            assert!(
                (got - want).abs() <= want.abs() / 128.0,
                "routed clamp({x}) = {got}, reference {want}, more than one bf16 step"
            );
            differing += usize::from(got != want);
        }
        eprintln!("routed bf16 clamp: {differing} of 49 grid points one step off");
        // Measured on the Spark (aarch64) 2026-12-18: 0 of 49. The allowance of 2 covers a libm whose tanh differs by an ulp
        // on another target and lands a value on the far side of a bf16 rounding boundary; a missing rounding differs on most.
        assert!(
            differing <= 2,
            "{differing} of the grid points differ from the reference"
        );
        // Rounding the clamped value is a different function from the f32 one where bf16 has fewer digits.
        let x = 11.0;
        assert_ne!(clamped_relu2_routed_bf16(x, scale), clamped_relu2(x, scale));
    }

    #[test]
    fn the_routed_branch_and_the_ffns_match_the_reference_modules() {
        let f = Fixture::load();
        let spec = spec_of(&f);
        let p = "s.b1";
        let w = |n: &str| f.get(&format!("{p}.{n}"));
        let routed_w = RoutedWeights {
            gate: w("gate"),
            biases: Some(w("biases")),
            down_proj: w("down"),
            w1: w("w1"),
            w2: w("w2"),
            norm: w("routed_norm"),
            up_proj: w("up"),
        };
        let (mut logits, mut latent, mut latent_sum, mut out, mut ids, mut weights) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        for shortcut in w("shortcut").chunks_exact(spec.dim) {
            let r = routed_branch(&spec, &routed_w, shortcut).unwrap();
            logits.extend(r.logits);
            latent.extend(r.latent);
            latent_sum.extend(r.latent_sum);
            out.extend(r.out);
            ids.extend(r.picks.ids);
            weights.extend(r.picks.weights);
        }
        assert_eq!(ids, f.ints(&format!("{p}.ids")), "router picks");
        let worst = [
            close("router logits", &logits, w("router_logits"), F32_BAND),
            close("pick weights", &weights, w("weights"), F32_BAND),
            close("latent", &latent, w("latent"), F32_BAND),
            close("latent sum", &latent_sum, w("latent_sum"), F32_BAND),
            close("routed out", &out, w("routed_up"), F32_BAND),
        ]
        .into_iter()
        .fold(0.0, f64::max);
        eprintln!("routed branch f32: worst error {worst:e} of the tap max (band {F32_BAND:e})");

        let shared_w = FfnWeights {
            w1: w("sw1"),
            w2: w("sw2"),
        };
        let shared: Vec<f32> = w("ffn_in")
            .chunks_exact(spec.dim)
            .flat_map(|x| ffn(spec.dim, spec.clamp_scale, shared_w, x).unwrap())
            .collect();
        close("shared expert", &shared, w("shared"), F32_BAND);
        let dense_w = FfnWeights {
            w1: f.get("s.b2.w1"),
            w2: f.get("s.b2.w2"),
        };
        let dense: Vec<f32> = f
            .get("s.b2.ffn_in")
            .chunks_exact(spec.dim)
            .flat_map(|x| ffn(spec.dim, spec.clamp_scale, dense_w, x).unwrap())
            .collect();
        close("dense ffn", &dense, f.get("s.b2.dense"), F32_BAND);
    }

    #[test]
    fn a_wrong_length_is_refused_by_name() {
        let f = Fixture::load();
        let spec = spec_of(&f);
        let w = |n: &str| f.get(&format!("s.b1.{n}"));
        let routed_w = RoutedWeights {
            gate: w("gate"),
            biases: Some(w("biases")),
            down_proj: w("down"),
            w1: w("w1"),
            w2: w("w2"),
            norm: w("routed_norm"),
            up_proj: w("up"),
        };
        let err = prologue(&spec, &routed_w, &[0.0; 5]).unwrap_err();
        assert_eq!(
            err,
            RefError::Shape {
                what: "shortcut row",
                want: spec.dim,
                got: 5
            }
        );
        let short = RoutedWeights {
            norm: &w("routed_norm")[1..],
            ..routed_w
        };
        assert!(matches!(
            epilogue(&spec, &short, &[0.0; 8]),
            Err(RefError::Shape {
                what: "routed_expert_norm",
                ..
            })
        ));
    }
}
