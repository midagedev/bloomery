//! Every `muse-glimmer.*` key the description reads. A layer is grouped-query attention of one
//! head width over a dense SwiGLU block, and the file's own `attention.sliding_window_pattern`
//! array decides, layer by layer, which layers rope: a sliding layer ropes at the sliding base
//! inside the window and a full layer does not rope at all. The attention keys are the Muse
//! families' common owner's ([`crate::arch::muse::Attention`]); this reader adds the dense width,
//! the post-norm epsilon, the sliding base and the rope's pairing.
//!
//! Two keys a converted file leaves out are the graph's constants, taken as defaults and recorded
//! in [`Hparams::defaults`]: the post-norms' epsilon (llama.cpp `muse-glimmer.cpp` holds `1e-8`)
//! and the rope's pairing (Meta's converter un-permutes q and k, so its rows are NORM pairs). A
//! checkpoint folder's rows stay in the rotate-half layout, which the folder map declares with
//! `rope.pairing = neox`.

use gguf::Split;
use models::RopeMode;

use super::names::{FFN_DOWN, FFN_GATE, FFN_NORM, FFN_UP, POST_ATTN_NORM, POST_FFW_NORM};
use crate::arch::muse::{self, Attention};
use crate::arch::{
    finite_positive, meta_str, metadata, n_vocab, optional_f32, plain_rope, positive,
    unread_keys_of,
};
use crate::placement::PlacementError;

/// The post-norms' epsilon where the file carries no key: the graph's own constant
/// (`muse-glimmer.cpp`: "Different to f_norm_rms_eps for post-attn / post-FFN norms").
const POST_EPS: f32 = 1e-8;

/// How the rope pairs a head's values in the file's q and k rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pairing {
    /// Pairs `(2i, 2i + 1)` over the whole head: llama's NORM rope, Meta's GGUF.
    Norm,
    /// Rotate-half: the head's first half pairs with its second, a checkpoint folder's rows.
    Neox,
}

impl Pairing {
    /// `rope.pairing`'s value.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Pairing::Norm => "norm",
            Pairing::Neox => "neox",
        }
    }

    /// The rope mode of the description.
    #[must_use]
    pub fn mode(self) -> RopeMode {
        match self {
            Pairing::Norm => RopeMode::NormTail,
            Pairing::Neox => RopeMode::Neox,
        }
    }
}

/// The hyperparameters of one `muse-glimmer` file.
#[derive(Clone, Debug, PartialEq)]
pub struct Hparams {
    /// `block_count`.
    pub n_layer: usize,
    /// `embedding_length`.
    pub n_embd: usize,
    /// `context_length`.
    pub n_ctx: usize,
    /// `vocab_size`, else the token list's length.
    pub n_vocab: usize,
    /// `feed_forward_length`: the dense block's width.
    pub ff: usize,
    /// `attention.layer_norm_rms_epsilon`: the pre-norms' and the head norm's.
    pub rms_eps: f32,
    /// `post_norm_epsilon`: the post-sublayer norms' own epsilon.
    pub post_eps: f32,
    /// The attention keys.
    pub attn: Attention,
    /// `rope.freq_base_swa`, else `rope.freq_base`: the sliding layers' base.
    pub rope_base: f32,
    /// `rope.pairing`.
    pub pairing: Pairing,
    /// The key defaults taken, each with its value and why.
    pub defaults: Vec<String>,
}

/// Every `muse-glimmer.` key [`Hparams::read`] reads, by suffix, beside the attention keys
/// ([`muse::KEYS`]).
const READ: &[&str] = &[
    "block_count",
    "context_length",
    "embedding_length",
    "feed_forward_length",
    "vocab_size",
    "attention.layer_norm_rms_epsilon",
    "rope.freq_base_swa",
    "rope.freq_base",
    "rope.pairing",
    "post_norm_epsilon",
];

/// The architecture keys and `general.sampling.*` keys of `split` that [`Hparams::read`] does not
/// read: listed, not refused.
#[must_use]
pub fn unread_keys(split: &Split) -> Vec<String> {
    unread_keys_of(split, &[READ, muse::KEYS].concat())
}

impl Hparams {
    /// Every value from `split`'s headers. A missing key, a key of a value the model cannot hold
    /// (a nonpositive softcap, a value length other than the key length, a pattern of another
    /// length, a pairing no reader here knows, NORM pairs over less than the whole head, a
    /// scaled rope), or a
    /// tensor missing or of other dims than the keys give is an error naming the key or the
    /// tensor.
    pub fn read(split: &Split) -> Result<Hparams, PlacementError> {
        let n_layer = positive(split, "block_count")?;
        let n_embd = positive(split, "embedding_length")?;
        let n_ctx = positive(split, "context_length")?;
        let ff = positive(split, "feed_forward_length")?;
        let rms_eps = finite_positive(split, "attention.layer_norm_rms_epsilon")?;
        let mut defaults = Vec::new();
        let post_eps = match optional_f32(split, "post_norm_epsilon")? {
            Some(_) => finite_positive(split, "post_norm_epsilon")?,
            None => {
                defaults.push(format!(
                    "post_norm_epsilon = {POST_EPS:e} (the graph's constant, muse-glimmer.cpp)"
                ));
                POST_EPS
            }
        };
        let attn = Attention::read(split, n_layer, &mut defaults)?;
        let rope_base = match optional_f32(split, "rope.freq_base_swa")? {
            Some(_) => finite_positive(split, "rope.freq_base_swa")?,
            None => {
                let base = finite_positive(split, "rope.freq_base")?;
                defaults.push(format!(
                    "rope.freq_base_swa = {base} (rope.freq_base: the file states no sliding base)"
                ));
                base
            }
        };
        plain_rope(split)?;
        let pairing = pairing(split, &mut defaults)?;
        if pairing == Pairing::Norm && attn.rope_dims != attn.head_dim {
            return Err(metadata(
                split,
                "rope.dimension_count",
                format!(
                    "is {}, for a head of {}; NORM pairs run over the whole head",
                    attn.rope_dims, attn.head_dim
                ),
            ));
        }
        let hp = Hparams {
            n_layer,
            n_embd,
            n_ctx,
            n_vocab: n_vocab(split)?,
            ff,
            rms_eps,
            post_eps,
            attn,
            rope_base,
            pairing,
            defaults,
        };
        // Every tensor the keys name, present at its dims: a missing one is refused by name with
        // the count of the others.
        let (e, v) = (hp.n_embd as u64, hp.n_vocab as u64);
        let mut want = vec![
            (crate::arch::names::token_embd(), vec![e, v]),
            (crate::arch::names::output(), vec![e, v]),
            (crate::arch::names::output_norm(), vec![e]),
        ];
        for l in 0..hp.n_layer {
            want.extend(
                hp.want()
                    .into_iter()
                    .map(|(stem, dims)| (crate::arch::names::blk(l, stem), dims)),
            );
        }
        crate::arch::tensors_agree(split, want)?;
        Ok(hp)
    }

    /// The dims the keys give a layer's tensors, ggml order: the same at every layer.
    fn want(&self) -> Vec<(&'static str, Vec<u64>)> {
        let e = self.n_embd as u64;
        let ff = self.ff as u64;
        let mut want = self.attn.want(self.n_embd);
        want.extend([
            (POST_ATTN_NORM, vec![e]),
            (FFN_NORM, vec![e]),
            (FFN_GATE, vec![e, ff]),
            (FFN_UP, vec![e, ff]),
            (FFN_DOWN, vec![ff, e]),
            (POST_FFW_NORM, vec![e]),
        ]);
        want
    }
}

/// `rope.pairing`: `norm` or `neox`. An absent key is the NORM pairs of Meta's GGUF, recorded as
/// the default it is; another value, or a key that is no string, is refused by name.
fn pairing(split: &Split, defaults: &mut Vec<String>) -> Result<Pairing, PlacementError> {
    let key = "rope.pairing";
    if split.value(&split.arch_key(key)).is_none() {
        defaults.push(
            "rope.pairing = norm (a GGUF's rows are NORM pairs: the converter un-permutes q and k)"
                .to_string(),
        );
        return Ok(Pairing::Norm);
    }
    match meta_str(split, key)? {
        "norm" => Ok(Pairing::Norm),
        "neox" => Ok(Pairing::Neox),
        other => Err(metadata(
            split,
            key,
            format!("is {other:?}, not \"norm\" or \"neox\""),
        )),
    }
}
