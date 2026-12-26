//! Kimi delta attention (KDA): the layer's model-side facts, common to every
//! family whose layers mix with it — the tensor stems a KDA layer carries,
//! the dims each stem holds and the keys that fix them. The dialect's
//! authority is ik_llama.cpp's `src/llama-kda.cpp`, which loads it.
//!
//! What stays with a family: what a KDA layer decays by (the gate's own
//! parameter: [`gate`] reads the bounded form two families take alike), which
//! of its layers is a KDA one, and the plan that places them. Those are the
//! family's facts; the mixer's shape is the architecture's.

use gguf::Split;
use models::KdaGate;

use crate::arch::stems::{Stem, join, req};
use crate::arch::{meta_usize, metadata, optional_f32, optional_usize, positive};
use crate::placement::{PlacementError, Role};

/// A delta-rule layer's norm, input projections and conv taps.
const INPUTS: &[Stem] = &[
    req("attn_norm.weight", Role::Attention),
    req("attn_q.weight", Role::Attention),
    req("attn_k.weight", Role::Attention),
    req("attn_v.weight", Role::Attention),
    req("ssm_conv1d_q.weight", Role::Attention),
    req("ssm_conv1d_k.weight", Role::Attention),
    req("ssm_conv1d_v.weight", Role::Attention),
];

/// A delta-rule layer's mixer up to the decay's low-rank halves, which a KDA layer
/// and a Raon delta layer carry alike.
pub const HEAD: &[Stem] = &join::<9>(&[
    INPUTS,
    &[
        req("ssm_f_a.weight", Role::Attention),
        req("ssm_f_b.weight", Role::Attention),
    ],
]);

/// A KDA layer's output gate: a low-rank pair. `ssm_g_b` is required because without it ik takes
/// another decay rule (`src/llama-kda.cpp`, `build_kda_beta_gate`).
pub const LOW_RANK_GATE: &[Stem] = &[
    req("ssm_g_a.weight", Role::Attention),
    req("ssm_g_b.weight", Role::Attention),
];

/// The rest of a delta-rule layer's mixer, after the gate.
pub const TAIL: &[Stem] = &[
    req("ssm_beta.weight", Role::Attention),
    req("ssm_a", Role::Attention),
    req("ssm_dt.bias", Role::Attention),
    req("ssm_norm.weight", Role::Attention),
    req("attn_output.weight", Role::Attention),
];

/// A KDA delta-rule layer's mixer.
pub const STEMS: &[Stem] = &join::<16>(&[HEAD, LOW_RANK_GATE, TAIL]);

/// The mixer of a KDA layer whose decay and output gate are each one full-rank projection (Ling
/// 3.3's `no_kda_lora`): llama.cpp's `bailingmoe3` writes them under the low-rank pairs' first
/// names, with no `_b` beside either.
pub const FULL_RANK_STEMS: &[Stem] = &join::<14>(&[
    INPUTS,
    &[
        req("ssm_f_a.weight", Role::Attention),
        req("ssm_g_a.weight", Role::Attention),
    ],
    TAIL,
]);

/// How a file holds the decay's rate `ssm_a`, one value a head. The kernels read `−exp(A_log)`
/// (`gpu/src/linear/conv.rs`), so a file of the other sign is negated at load: read as it is, the
/// decay runs the wrong way and nothing else says so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateSign {
    /// `−exp(A_log)`, as the kernels read it: Kimi K3's and GLM-5.3-Flash's files.
    Negative,
    /// `+exp(A_log)`: llama.cpp's `bailingmoe3` (its graph multiplies by it as it is).
    Positive,
}

impl RateSign {
    /// The rates `−exp(A_log)` of the values `file` that tensor `name` holds. A value of the other
    /// sign, zero or not finite is refused by the tensor's name: the file is not of this form.
    pub fn rates(self, name: &str, file: &[f32]) -> Result<Vec<f32>, PlacementError> {
        let (form, sign) = match self {
            RateSign::Negative => ("-exp(A_log), below 0", 1.0),
            RateSign::Positive => ("+exp(A_log), above 0", -1.0f32),
        };
        file.iter()
            .enumerate()
            .map(|(h, &v)| {
                let rate = sign * v;
                if rate.is_finite() && rate < 0.0 {
                    return Ok(rate);
                }
                Err(PlacementError::Tensor {
                    name: name.to_owned(),
                    detail: format!("holds {v} at head {h}; this file's decay rates are {form}"),
                })
            })
            .collect()
    }
}

/// The KDA numbers a file's keys give: the conv's taps and the head width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Keys {
    /// `ssm.conv_kernel`: the depthwise conv's taps.
    pub conv: usize,
    /// `kda.head_dim`: the values per key and value head.
    pub head_dim: usize,
}

/// The KDA keys of `split`, read under the file's own architecture prefix:
/// `ssm.conv_kernel`, `kda.head_dim` (with `ssm.state_size` as its
/// fallback) and the `ssm.group_count` check against the head count. A
/// default taken is recorded in `defaults` with the line that sets it.
pub(in crate::arch) fn read(
    split: &Split,
    n_head: usize,
    defaults: &mut Vec<String>,
) -> Result<Keys, PlacementError> {
    let conv = positive(split, "ssm.conv_kernel")?;
    let head_dim = match optional_usize(split, "kda.head_dim")? {
        Some(v) => v,
        None => {
            let v = meta_usize(split, "ssm.state_size")?;
            defaults.push(format!(
                "kda.head_dim = {v} (ssm.state_size, src/llama-hparams.cpp:2370-2374)"
            ));
            v
        }
    };
    if head_dim == 0 {
        return Err(metadata(split, "kda.head_dim", "is 0"));
    }
    if let Some(g) = optional_usize(split, "ssm.group_count")?
        && g != n_head
    {
        return Err(metadata(
            split,
            "ssm.group_count",
            format!("is {g}; ik's KDA layer takes attention.head_count {n_head} key heads"),
        ));
    }
    Ok(Keys { conv, head_dim })
}

/// How the decay of the delta layers is made: `kda.gate_lower_bound` when the file has it (the
/// sigmoid form bounded below by it), else the softplus form, which a default records in
/// `defaults` with `authority`, the llama.cpp source that takes it. A bound that is not finite
/// and below 0 is an error naming the key.
pub(in crate::arch) fn gate(
    split: &Split,
    authority: &str,
    defaults: &mut Vec<String>,
) -> Result<KdaGate, PlacementError> {
    match optional_f32(split, "kda.gate_lower_bound")? {
        Some(lower_bound) if lower_bound.is_finite() && lower_bound < 0.0 => {
            Ok(KdaGate::Sigmoid { lower_bound })
        }
        Some(lower_bound) => Err(metadata(
            split,
            "kda.gate_lower_bound",
            format!("is {lower_bound}; the bounded decay needs a finite bound below 0"),
        )),
        None => {
            defaults.push(format!(
                "kda.gate_lower_bound = softplus decay (absent, {authority})"
            ));
            Ok(KdaGate::Softplus)
        }
    }
}

/// The dims of [`HEAD`]'s tensors by stem, ggml order: `d_state` is the head dim, `d_inner` that
/// times the heads, `rank` the decay's low-rank width.
pub(in crate::arch) fn head_dims(
    n_embd: usize,
    n_head: usize,
    head_dim: usize,
    rank: usize,
    conv: usize,
) -> [(&'static str, Vec<u64>); 9] {
    let (e, h, st, r) = (n_embd as u64, n_head as u64, head_dim as u64, rank as u64);
    let inner = st * h;
    let conv = conv as u64;
    [
        ("attn_norm.weight", vec![e]),
        ("attn_q.weight", vec![e, inner]),
        ("attn_k.weight", vec![e, inner]),
        ("attn_v.weight", vec![e, inner]),
        ("ssm_conv1d_q.weight", vec![conv, 1, inner]),
        ("ssm_conv1d_k.weight", vec![conv, 1, inner]),
        ("ssm_conv1d_v.weight", vec![conv, 1, inner]),
        ("ssm_f_a.weight", vec![e, r]),
        ("ssm_f_b.weight", vec![r, inner]),
    ]
}

/// The dims of [`TAIL`]'s tensors by stem, ggml order.
pub(in crate::arch) fn tail_dims(
    n_embd: usize,
    n_head: usize,
    head_dim: usize,
) -> [(&'static str, Vec<u64>); 5] {
    let (e, h, st) = (n_embd as u64, n_head as u64, head_dim as u64);
    let inner = st * h;
    [
        ("ssm_beta.weight", vec![e, h]),
        ("ssm_a", vec![h]),
        ("ssm_dt.bias", vec![inner]),
        ("ssm_norm.weight", vec![st]),
        ("attn_output.weight", vec![inner, e]),
    ]
}

/// A KDA layer's tensors by stem and the dims they hold, ggml order: the decay's low-rank width
/// and the gate's are the head dim.
pub(in crate::arch) fn dims(
    n_embd: usize,
    n_head: usize,
    head_dim: usize,
    conv: usize,
) -> [(&'static str, Vec<u64>); 16] {
    let (e, st) = (n_embd as u64, head_dim as u64);
    let inner = st * n_head as u64;
    let [norm, q, k, v, cq, ck, cv, fa, fb] = head_dims(n_embd, n_head, head_dim, head_dim, conv);
    let [beta, a, dt, sn, out] = tail_dims(n_embd, n_head, head_dim);
    [
        norm,
        q,
        k,
        v,
        cq,
        ck,
        cv,
        fa,
        fb,
        ("ssm_g_a.weight", vec![e, st]),
        ("ssm_g_b.weight", vec![st, inner]),
        beta,
        a,
        dt,
        sn,
        out,
    ]
}

/// The dims of [`FULL_RANK_STEMS`]' tensors by stem, ggml order.
pub fn full_rank_dims(
    n_embd: usize,
    n_head: usize,
    head_dim: usize,
    conv: usize,
) -> [(&'static str, Vec<u64>); 14] {
    let (e, inner) = (n_embd as u64, (head_dim * n_head) as u64);
    let [norm, q, k, v, cq, ck, cv, ..] = head_dims(n_embd, n_head, head_dim, head_dim, conv);
    let [beta, a, dt, sn, out] = tail_dims(n_embd, n_head, head_dim);
    [
        norm,
        q,
        k,
        v,
        cq,
        ck,
        cv,
        ("ssm_f_a.weight", vec![e, inner]),
        ("ssm_g_a.weight", vec![e, inner]),
        beta,
        a,
        dt,
        sn,
        out,
    ]
}

/// Every KDA layer of `layers` holds exactly the dims `want` gives, as ik
/// requires: the kernels check their buffers' lengths only from below, so a
/// short tensor would leave the shared scratch's tail to the last layer and
/// a long one would be read in part. The first tensor of other dims, by
/// name, with how many more there are.
pub(in crate::arch) fn dims_agree(
    split: &Split,
    layers: &[usize],
    want: &[(&'static str, Vec<u64>)],
) -> Result<(), PlacementError> {
    let pad = |d: &[u64]| {
        let mut d = d.to_vec();
        while d.last() == Some(&1) {
            d.pop();
        }
        d
    };
    let mut off = Vec::new();
    for &l in layers {
        for (stem, dims) in want {
            let name = format!("blk.{l}.{stem}");
            if let Some((_, info)) = split.find(&name)
                && pad(&info.dims) != pad(dims)
            {
                off.push((name, format!("{:?} (want {dims:?})", info.dims)));
            }
        }
    }
    match off.first() {
        None => Ok(()),
        Some((name, _)) => Err(PlacementError::Tensor {
            name: name.clone(),
            detail: format!(
                "has other dims than ik creates the KDA tensor with ({} such: {})",
                off.len(),
                off.iter()
                    .map(|(n, d)| format!("{n} {d}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::{FULL_RANK_STEMS, HEAD, RateSign, STEMS, dims, full_rank_dims};

    /// The bounded decay as the kernels form it from the rate they read (`gpu/src/linear/conv.rs`,
    /// `kda_decay`), and the publisher's own (`modeling_bailing_moe_v3_3.py`: `exp(lb ·
    /// σ(exp(A_log) · (f + dt)))`).
    fn ours(rate: f64, f_dt: f64, lb: f64) -> f64 {
        let r = f_dt * rate;
        (lb / (1.0 + r.exp())).exp()
    }
    fn publishers(a_log: f64, f_dt: f64, lb: f64) -> f64 {
        (lb / (1.0 + (-(a_log.exp() * f_dt)).exp())).exp()
    }

    /// Ling 3.3's file holds `+exp(A_log)`: negated at load the decay is the publisher's, read as
    /// it is it is another one.
    #[test]
    fn a_positive_rate_is_negated_at_load() {
        let (a_log, f_dt, lb) = (1.25f64, -0.4, -5.0);
        let file = [a_log.exp() as f32];
        let rate = RateSign::Positive.rates("blk.0.ssm_a", &file).unwrap();
        assert_eq!(rate, [-file[0]]);
        let want = publishers(a_log, f_dt, lb);
        assert!((ours(f64::from(rate[0]), f_dt, lb) - want).abs() < 1e-7);
        assert!((ours(f64::from(file[0]), f_dt, lb) - want).abs() > 0.1);
    }

    /// A file of one form read as the other, and a rate that is none, are refused by name.
    #[test]
    fn a_rate_of_the_other_sign_is_refused_by_name() {
        assert_eq!(
            RateSign::Negative.rates("blk.0.ssm_a", &[-2.0]).unwrap(),
            [-2.0]
        );
        for (sign, v) in [
            (RateSign::Negative, 2.0),
            (RateSign::Positive, -2.0),
            (RateSign::Positive, 0.0),
            (RateSign::Positive, f32::NAN),
            (RateSign::Negative, f32::NEG_INFINITY),
        ] {
            let good = if sign == RateSign::Positive {
                1.0
            } else {
                -1.0
            };
            let e = sign
                .rates("blk.7.ssm_a", &[good, v])
                .unwrap_err()
                .to_string();
            assert!(e.contains("blk.7.ssm_a") && e.contains("at head 1"), "{e}");
        }
    }

    /// Each stem table and its dims name the same tensors in the same order, and the full-rank one
    /// has no low-rank half.
    #[test]
    fn the_stems_and_their_dims_agree() {
        let names = |s: &[crate::arch::stems::Stem]| s.iter().map(|s| s.name).collect::<Vec<_>>();
        assert_eq!(names(STEMS), dims(4096, 64, 128, 4).map(|(n, _)| n));
        let full = full_rank_dims(4096, 64, 128, 4);
        assert_eq!(names(FULL_RANK_STEMS), full.each_ref().map(|(n, _)| *n));
        assert!(names(FULL_RANK_STEMS).iter().all(|n| !n.contains("_b.w")));
        for stem in ["ssm_f_a.weight", "ssm_g_a.weight"] {
            let d = &full.iter().find(|(n, _)| *n == stem).unwrap().1;
            assert_eq!(d, &[4096, 8192], "{stem}");
        }
        assert_eq!(names(HEAD)[7..], ["ssm_f_a.weight", "ssm_f_b.weight"]);
    }
}
