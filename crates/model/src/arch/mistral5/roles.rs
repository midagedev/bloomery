//! The tensors each kind of block holds, and the dims each has. A trunk block holds its mixer's
//! stems, its feed-forward block's, and the norm and residual-connection stems that join each to
//! the streams; the next-token block holds an attention block's and a MoE block's stems on one
//! stream, so no connection stems, with the join stems of [`names::NEXTN_EH_PROJ`] and its norms.

use super::hparams::Hparams;
use super::names::{
    ATTN_CONN_KEEP, ATTN_CONN_READ, ATTN_CONN_WRITE, ATTN_K, ATTN_NORM, ATTN_OUTPUT, ATTN_Q,
    ATTN_V, EXP_PROBS_B, FFN_CONN_KEEP, FFN_CONN_READ, FFN_CONN_WRITE, FFN_DOWN, FFN_DOWN_EXPS,
    FFN_DOWN_SHEXP, FFN_GATE_INP, FFN_LATENT_DOWN, FFN_LATENT_NORM, FFN_LATENT_UP, FFN_NORM,
    FFN_UP, FFN_UP_EXPS, FFN_UP_SHEXP, GDP_A_LOG, GDP_BETA, GDP_DECAY, GDP_DT_BIAS, GDP_K,
    GDP_K_CONV, GDP_OUT, GDP_OUT_NORM, GDP_Q, GDP_Q_CONV, GDP_V, GDP_V_CONV, GDP_Z, INDEXER_K,
    INDEXER_K_NORM, INDEXER_K_NORM_B, INDEXER_Q_B, INDEXER_Q_NORM, INDEXER_Q_NORM_B, INDEXER_W,
    NEXTN_EH_PROJ, NEXTN_ENORM, NEXTN_HNORM, NEXTN_SHARED_HEAD_NORM, OUTPUT_CONN_READ,
    SHORTCUT_CONN_READ, SHORTCUT_NORM,
};
use super::spec::{Block, Ffn, Mixer};
use crate::arch::classify::{Counts, block_stem, classify_with, model_level_role};
use crate::placement::{ModelTensor, ModelTensors, PlacementError, Role};
use gguf::Split;

/// The stems of the delta-product mixer.
pub const GDP: &[&str] = &[
    GDP_Q,
    GDP_K,
    GDP_V,
    GDP_Z,
    GDP_OUT,
    GDP_DECAY,
    GDP_BETA,
    GDP_Q_CONV,
    GDP_K_CONV,
    GDP_V_CONV,
    GDP_A_LOG,
    GDP_DT_BIAS,
    GDP_OUT_NORM,
];

/// The stems of the attention mixer and its indexer.
pub const DSA: &[&str] = &[
    ATTN_Q,
    ATTN_K,
    ATTN_V,
    ATTN_OUTPUT,
    INDEXER_Q_B,
    INDEXER_K,
    INDEXER_W,
    INDEXER_Q_NORM,
    INDEXER_Q_NORM_B,
    INDEXER_K_NORM,
    INDEXER_K_NORM_B,
];

/// The stems of a dense feed-forward block.
pub const DENSE: &[&str] = &[FFN_UP, FFN_DOWN];

/// The stems of a MoE feed-forward block, the shortcut reader apart ([`SHORTCUT_CONN_READ`]).
pub const MOE: &[&str] = &[
    SHORTCUT_NORM,
    FFN_GATE_INP,
    EXP_PROBS_B,
    FFN_LATENT_DOWN,
    FFN_LATENT_UP,
    FFN_LATENT_NORM,
    FFN_UP_EXPS,
    FFN_DOWN_EXPS,
    FFN_UP_SHEXP,
    FFN_DOWN_SHEXP,
];

/// The next-token block's own stems.
pub const NEXTN: &[&str] = &[
    NEXTN_EH_PROJ,
    NEXTN_ENORM,
    NEXTN_HNORM,
    NEXTN_SHARED_HEAD_NORM,
];

/// Every stem the trunk block `block` holds.
#[must_use]
pub fn trunk_stems(block: &Block) -> Vec<&'static str> {
    let mut stems = vec![ATTN_NORM, ATTN_CONN_READ, ATTN_CONN_WRITE, ATTN_CONN_KEEP];
    stems.extend(match block.mixer {
        Mixer::Gdp => GDP,
        Mixer::Dsa => DSA,
    });
    match block.ffn {
        Ffn::None => {}
        Ffn::Dense | Ffn::Moe => {
            stems.extend([FFN_NORM, FFN_CONN_READ, FFN_CONN_WRITE, FFN_CONN_KEEP]);
            if block.ffn == Ffn::Dense {
                stems.extend(DENSE);
            } else {
                stems.push(SHORTCUT_CONN_READ);
                stems.extend(MOE);
            }
        }
    }
    stems
}

/// Every stem the next-token block holds: an attention mixer and a MoE block on the one stream
/// the draft runs, joined by [`NEXTN`]. `shortcut`: its routed branch has a norm of its own
/// ([`super::hparams::Mtp::shortcut`]); without it the block holds no [`SHORTCUT_NORM`].
#[must_use]
pub fn nextn_stems(shortcut: bool) -> Vec<&'static str> {
    let mut stems = vec![ATTN_NORM, FFN_NORM];
    stems.extend(DSA);
    stems.extend(MOE.iter().filter(|s| shortcut || **s != SHORTCUT_NORM));
    stems.extend(NEXTN);
    stems
}

/// The ggml dims of the tensor `stem` (first dim the fastest) at the widths `h` gives, `None`
/// for a stem no block holds.
#[must_use]
pub fn dims(h: &Hparams, stem: &str) -> Option<Vec<u64>> {
    let e = h.n_embd as u64;
    let n = |v: usize| v as u64;
    let g = &h.gdp;
    let a = &h.attn;
    let m = &h.moe;
    let q_dim = n(g.n_qk_heads * g.qk_dim);
    let k_dim = n(g.n_qk_heads * g.steps * g.qk_dim);
    let v_dim = n(g.n_v_heads * g.steps * g.v_dim);
    let z_dim = n(g.n_v_heads * g.v_dim);
    let ix = &a.indexer;
    Some(match stem {
        "token_embd.weight" | "output.weight" => vec![e, n(h.n_vocab)],
        "output_norm.weight" => vec![e],
        OUTPUT_CONN_READ => vec![n(h.wide.streams)],
        ATTN_NORM
        | FFN_NORM
        | SHORTCUT_NORM
        | NEXTN_ENORM
        | NEXTN_HNORM
        | NEXTN_SHARED_HEAD_NORM
        | INDEXER_Q_NORM
        | INDEXER_Q_NORM_B => vec![e],
        ATTN_CONN_READ | ATTN_CONN_WRITE | ATTN_CONN_KEEP | FFN_CONN_READ | FFN_CONN_WRITE
        | FFN_CONN_KEEP | SHORTCUT_CONN_READ => vec![n(h.wide.streams)],
        GDP_Q => vec![e, q_dim],
        GDP_K => vec![e, k_dim],
        GDP_V => vec![e, v_dim],
        GDP_Z => vec![e, z_dim],
        GDP_OUT => vec![z_dim, e],
        GDP_DECAY => vec![e, n(g.n_v_heads)],
        GDP_BETA => vec![e, n(g.n_v_heads * g.steps)],
        GDP_Q_CONV => vec![n(g.conv_kernel), q_dim],
        GDP_K_CONV => vec![n(g.conv_kernel), k_dim],
        GDP_V_CONV => vec![n(g.conv_kernel), v_dim],
        GDP_A_LOG | GDP_DT_BIAS => vec![n(g.n_v_heads)],
        GDP_OUT_NORM => vec![z_dim],
        ATTN_Q => vec![e, n(a.n_head * a.head_dim)],
        ATTN_K | ATTN_V => vec![e, n(a.n_kv * a.head_dim)],
        ATTN_OUTPUT => vec![n(a.n_head * a.head_dim), e],
        INDEXER_Q_B => vec![e, n(ix.n_head * ix.dim)],
        INDEXER_K => vec![e, n(ix.dim)],
        INDEXER_W => vec![e, n(ix.n_head)],
        INDEXER_K_NORM | INDEXER_K_NORM_B => vec![n(ix.dim)],
        FFN_UP => vec![e, n(h.dense_ff)],
        FFN_DOWN => vec![n(h.dense_ff), e],
        FFN_GATE_INP => vec![e, n(m.n_expert)],
        EXP_PROBS_B => vec![n(m.n_expert)],
        FFN_LATENT_DOWN => vec![e, n(m.latent)],
        FFN_LATENT_UP => vec![n(m.latent), e],
        FFN_LATENT_NORM => vec![n(m.latent)],
        FFN_UP_EXPS => vec![n(m.latent), n(m.ff), n(m.n_expert)],
        FFN_DOWN_EXPS => vec![n(m.ff), n(m.latent), n(m.n_expert)],
        FFN_UP_SHEXP => vec![e, n(m.shared_ff)],
        FFN_DOWN_SHEXP => vec![n(m.shared_ff), e],
        NEXTN_EH_PROJ => vec![2 * e, e],
        _ => return None,
    })
}

/// The plan role of a trunk block's stem ([`classify`]): the mixers' projections, convs, gains and
/// norms are the attention's; the residual connections' logits the hyper-connection's (a wide
/// residual's reader and writer); the norms before the feed-forward block, the shortcut and the
/// routed sum the feed-forward norm's; the dense block's sites and the latent projections the
/// dense feed-forward's (every token reads them); the gate and its bias the router's; the two
/// routed stacks the routed experts'; the shared expert's two sites its own. `None`: a stem no
/// trunk block holds.
#[must_use]
pub fn stem_role(stem: &str) -> Option<Role> {
    Some(match stem {
        GDP_Q | GDP_K | GDP_V | GDP_Z | GDP_OUT | GDP_DECAY | GDP_BETA | GDP_Q_CONV
        | GDP_K_CONV | GDP_V_CONV | GDP_A_LOG | GDP_DT_BIAS | GDP_OUT_NORM | ATTN_Q | ATTN_K
        | ATTN_V | ATTN_OUTPUT | INDEXER_Q_B | INDEXER_K | INDEXER_W | INDEXER_Q_NORM
        | INDEXER_Q_NORM_B | INDEXER_K_NORM | INDEXER_K_NORM_B | ATTN_NORM => Role::Attention,
        ATTN_CONN_READ | ATTN_CONN_WRITE | ATTN_CONN_KEEP | FFN_CONN_READ | FFN_CONN_WRITE
        | FFN_CONN_KEEP | SHORTCUT_CONN_READ => Role::HyperConnection,
        FFN_NORM | SHORTCUT_NORM | FFN_LATENT_NORM => Role::FfnNorm,
        FFN_UP | FFN_DOWN | FFN_LATENT_DOWN | FFN_LATENT_UP => Role::DenseFfn,
        FFN_GATE_INP | EXP_PROBS_B => Role::Router,
        FFN_UP_EXPS | FFN_DOWN_EXPS => Role::RoutedExperts,
        FFN_UP_SHEXP | FFN_DOWN_SHEXP => Role::SharedExpert,
        _ => return None,
    })
}

/// The BF16 stems the card reads in their stored words (`CardFormat::Bf16Raw`): the GDP
/// projections, the indexer's key and weight projections and the latent projections. Every other
/// BF16 tensor a card holds (the router's gate, the convs, the gains) widens to the f32 values its
/// launch reads.
pub const RAW_STEMS: [&str; 11] = [
    GDP_Q,
    GDP_K,
    GDP_V,
    GDP_Z,
    GDP_OUT,
    GDP_DECAY,
    GDP_BETA,
    INDEXER_K,
    INDEXER_W,
    FFN_LATENT_DOWN,
    FFN_LATENT_UP,
];

/// Whether the card reads plan tensor `t` in its BF16 words ([`RAW_STEMS`], and the head and the
/// embedding, as the whole-card body loads them); the plan's `ModelTensors::bf16_words`.
#[must_use]
pub fn bf16_words(t: &ModelTensor) -> bool {
    t.name == crate::arch::names::output()
        || t.name == crate::arch::names::token_embd()
        || t.name
            .strip_prefix("blk.")
            .and_then(|r| r.split_once('.'))
            .is_some_and(|(_, stem)| RAW_STEMS.contains(&stem))
}

/// Every tensor of `split` with its plan role: the embedding and the head (with the readout's
/// connection, which the head's stage reads), each trunk block's stems by [`stem_role`], and the
/// next-token blocks' tensors unused (no program here runs the draft). A name no role claims fails
/// the file with every such name listed.
pub fn classify(split: &Split, hp: &Hparams) -> Result<ModelTensors, PlacementError> {
    let mut m = classify_with(
        split,
        |name| {
            model_level_role(name)
                .or_else(|| (name == OUTPUT_CONN_READ).then_some((Role::Head, None)))
                .or_else(|| {
                    let (b, stem) = block_stem(name, hp.n_layer)?;
                    if b >= hp.n_trunk {
                        return Some((Role::Unused, None));
                    }
                    stem_role(stem).map(|r| (r, Some(b)))
                })
        },
        Counts::new(hp.n_trunk, hp.moe.n_expert, hp.moe.top_k),
    )?;
    m.bf16_words = bf16_words;
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::mistral5::spec::Layout;
    use crate::arch::mistral5::spec::tests::NANO;

    /// The stems per block kind: counts that the checkpoint's own signatures give (a GDP block
    /// of the checkpoint holds 13 mixer tensors counting `A_log` and `dt_bias` once each).
    #[test]
    fn a_block_holds_its_mixer_and_feed_forward_stems() {
        let l = Layout::parse(NANO).unwrap();
        let counts: Vec<usize> = l.blocks().iter().map(|b| trunk_stems(b).len()).collect();
        // M-: 4 + 13 + 4 + 2; M alone: 4 + 13; *E: 4 + 11 + 4 + 1 + 10.
        assert_eq!(counts[0], 23);
        assert_eq!(counts[2], 17);
        assert_eq!(counts[3], 30);
        let mut seen = std::collections::BTreeSet::new();
        for b in l.blocks() {
            let s = trunk_stems(b);
            assert!(
                s.iter().all(|x| seen.insert((b.mixer_at, *x))),
                "a stem twice"
            );
        }
        assert_eq!(nextn_stems(true).len(), 2 + 11 + 10 + 4);
        let without = nextn_stems(false);
        assert_eq!(without.len(), 2 + 11 + 9 + 4);
        assert!(!without.contains(&SHORTCUT_NORM));
    }
}
