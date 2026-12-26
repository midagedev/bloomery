//! What Kimi K3's file says of its delta layers, for the KDA mixer over typed projections
//! ([`crate::linear::kda_sites`]), from llama.cpp `src/models/kimi-k3.cpp` (`build_kda_layer`):
//! the bounded sigmoid decay and the `σ(b)` erase gate ([`dims`]), and the tensors ([`names`]):
//! - q, k, v and the output gate `g` full-rank projections of the normed row (`attn_q`, `attn_k`,
//!   `attn_v`, `ssm_g`; Q6_K);
//! - β's raw projection `ssm_beta` (F32), the forget projection's halves `ssm_f_a` (hidden to
//!   one head width, Q6_K) and `ssm_f_b` (one head width to the inner width, Q8_0);
//! - the output projection `attn_output` (Q6_K), and `ssm_a` as `−exp(A_log)`;
//! - no write gate: the rule is the erase gate alone, so the mixer takes no write rows.

use crate::GpuError;
use crate::linear::kda_sites::{self, KdaNames, Rank};
use crate::linear::mixer_kda::{KdaDecay, KdaDims, KdaFile, KdaRule};
use crate::site::SiteTy;
use crate::weights::Weights;
use cuda_core::CudaStream;
use gguf::Split;
use model::arch::kda::RateSign;
use model::arch::kimi_k3::hparams::Hparams;
use model::arch::kimi_k3::names;
use model::arch::models::KdaGate;

pub(super) use crate::linear::kda_sites::{KdaSites, rows, stage_len, step};

/// What the refusals of this file name.
const WHAT: &str = "kimi_k3 kda";

/// The types a projection of a delta layer runs: the trunk's Q4_K, Q5_K, Q6_K and Q8_0 and the
/// F32 of the gate's beta, each a launch of the common dense site. The table's BF16
/// (`gguf::arch::kimi_k3`) is not here: the load widens a BF16 weight to f32, so no resident
/// weight is a BF16 site and the file's type is refused by name.
pub(super) const TYPES: &[SiteTy] = &[
    SiteTy::Q4K,
    SiteTy::Q5K,
    SiteTy::Q6K,
    SiteTy::Q8_0,
    SiteTy::F32,
];

/// Delta layer `l`'s tensors as K3's file names and holds them.
fn names_of(l: usize) -> KdaNames {
    KdaNames {
        layer: l,
        norm: names::attn_norm(l),
        qkv: [names::attn_q(l), names::attn_k(l), names::attn_v(l)],
        conv: ['q', 'k', 'v'].map(|p| names::ssm_conv1d(l, p)),
        forget: Rank::Low([names::ssm_f_a(l), names::ssm_f_b(l)]),
        gate: Rank::Full(names::ssm_g(l)),
        beta: names::ssm_beta(l),
        dt_bias: names::ssm_dt_bias(l),
        a: names::ssm_a(l),
        sign: RateSign::Negative,
        gate_norm: names::ssm_norm(l),
        out: names::attn_output(l),
    }
}

/// The weights delta layer `l`'s launches read that the file does not hold
/// ([`kda_sites::derive`]). Load-time only; the body calls it for every delta layer before
/// [`load`].
pub(super) fn derive(
    at: (&CudaStream, &Split),
    w: &mut Weights,
    l: usize,
    heads: usize,
) -> Result<(), GpuError> {
    kda_sites::derive(WHAT, at, w, &names_of(l), heads)
}

/// Delta layer `l`'s sites at `d`'s widths ([`KdaSites::load`]). Load-time only, after [`derive`].
pub(super) fn load(file: &Split, w: &Weights, d: &KdaDims, l: usize) -> Result<KdaSites, GpuError> {
    KdaSites::load(WHAT, (file, w), &names_of(l), d, TYPES)
}

/// The mixer's widths and rule for K3's delta layers, from the file's header: `heads` query/key
/// and value heads of [`HEAD`], the RMS epsilon and the decay's lower bound. A softplus decay, a
/// head width or a conv the kernels have no geometry for are refused by name.
pub(super) fn dims(hp: &Hparams) -> Result<KdaDims, GpuError> {
    let KdaGate::Sigmoid { lower_bound } = hp.gate else {
        return Err(GpuError::shape(
            WHAT,
            "the delta layers' decay is the softplus form; the card runs the bounded sigmoid \
             (kda.gate_lower_bound)",
        ));
    };
    KdaDims::of_file(
        WHAT,
        KdaFile {
            embd: hp.n_embd,
            heads: hp.n_head,
            head_dim: hp.kda.head_dim,
            conv_taps: hp.kda.conv,
            rms_eps: hp.rms_eps,
        },
        KdaRule {
            decay: KdaDecay::Sigmoid { lower_bound },
            beta_scale: 1.0,
            write_gate: false,
        },
    )
}
