//! Every `mistral5.*` key the description reads, and the check of every tensor against them. The
//! header is written by `model_hf::arch::mistral5` from the folder's `params.json`, which holds
//! more than this reads: what it leaves out (the vision tower's geometry, the initial values of
//! the residual's parameters, the training-side quantization labels) it states as ignored, each
//! with its reason, in the map's schema.
//!
//! The blocks come from `layer_pattern` ([`Layout`]); `block_count` is the trunk's blocks plus
//! the next-token blocks the file carries (`nextn_predict_layers`, the common owner
//! [`crate::arch::nextn_layers`]). A tensor the header holds that no block of the pattern holds,
//! a tensor one holds that the header lacks, and a tensor of other dims than the keys give it,
//! each refuses by name.

use gguf::{Split, Value};

use super::moe::BiasSpace;
use super::names;
use super::roles;
use super::spec::{Block, Layout};
use crate::arch::{
    finite_positive, meta_bool, meta_f32, meta_str, metadata, n_vocab, nextn_layers, positive,
    unread_keys_of,
};
use crate::placement::PlacementError;

/// The delta-product mixer's widths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gdp {
    /// `gdp.head_count`: query and key heads.
    pub n_qk_heads: usize,
    /// `gdp.head_count_v`: value heads, one decay and one state each.
    pub n_v_heads: usize,
    /// `gdp.key_length`: one query or key head's values.
    pub qk_dim: usize,
    /// `gdp.value_length`: one value head's values.
    pub v_dim: usize,
    /// `gdp.conv_kernel`: the depthwise causal convolution's taps.
    pub conv_kernel: usize,
    /// `gdp.householder_steps`: the delta updates a token makes after one decay.
    pub steps: usize,
    /// `gdp.decay_floor`: the least a head's log decay is, finite and at or below zero; a header
    /// without the key runs none.
    pub decay_floor: Option<f32>,
}

/// The DSA indexer's widths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Indexer {
    /// `indexer.head_count`.
    pub n_head: usize,
    /// `indexer.key_length`.
    pub dim: usize,
    /// `indexer.top_k`: the keys a query attends.
    pub top_k: usize,
    /// `indexer.layer_norm_epsilon`: the two LayerNorms'.
    pub eps: f32,
    /// `indexer.fp8`: the indexer's query and keys quantized to FP8 before the score.
    pub fp8: bool,
}

/// The attention mixer's widths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attn {
    /// `attention.head_count`: query heads.
    pub n_head: usize,
    /// `attention.head_count_kv`: key and value heads.
    pub n_kv: usize,
    /// `attention.key_length`, which is the value length too.
    pub head_dim: usize,
    /// `attention.fp8_kv_cache`: the trunk's K/V cache rows are FP8 with a power-of-two scale.
    pub fp8_kv_cache: bool,
    pub indexer: Indexer,
}

/// The latent mixture of experts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moe {
    /// `expert_count`.
    pub n_expert: usize,
    /// `expert_used_count`.
    pub top_k: usize,
    /// `expert_feed_forward_length`: one expert's hidden values.
    pub ff: usize,
    /// `moe_latent_size`: the values the experts read and write.
    pub latent: usize,
    /// `expert_shared_count` times `expert_feed_forward_length`: the shared expert's values.
    pub shared_ff: usize,
    /// `expert_weights_scale`: the factor on the renormalized sigmoid weights.
    pub routed_scale: f32,
    /// `expert_bias_space`: where the selection bias is added, `"score"` (the sigmoid) or
    /// `"logit"`.
    pub bias_space: BiasSpace,
}

/// The residual of several streams.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wide {
    /// `residual.streams`.
    pub streams: usize,
    /// `residual.fp32`: the streams are f32, and nothing on the way into or out of them rounds to
    /// bf16. A header without the key is false: bf16 streams.
    pub fp32: bool,
}

/// The next-token block's own settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mtp {
    /// `mtp.depth`: the draft steps one next-token block takes in turn.
    pub depth: usize,
    /// `mtp.fp8_kv_cache`: the draft's K/V rows are FP8 (the released file's are not, where the
    /// trunk's are).
    pub fp8_kv_cache: bool,
    /// `mtp.shortcut_moe`: the draft's routed branch reads the block-start row under a norm of its
    /// own, as a trunk block's does; false, it reads the feed-forward block's normed row and the
    /// block holds no such norm. A header without the key is true.
    pub shortcut: bool,
}

/// The hyperparameters of one `mistral5` file.
#[derive(Clone, Debug, PartialEq)]
pub struct Hparams {
    /// `block_count`: the trunk's blocks and the next-token blocks the file carries.
    pub n_layer: usize,
    /// The trunk's blocks: `block_count` less the next-token layers.
    pub n_trunk: usize,
    /// The next-token blocks the file carries.
    pub n_nextn: usize,
    /// `embedding_length`.
    pub n_embd: usize,
    /// `context_length`.
    pub n_ctx: usize,
    pub n_vocab: usize,
    /// `attention.layer_norm_rms_epsilon`: every RMS norm's.
    pub rms_eps: f32,
    pub layout: Layout,
    pub gdp: Gdp,
    pub attn: Attn,
    /// `feed_forward_length`: the dense block's hidden values.
    pub dense_ff: usize,
    /// `ffn_clamp_scale`: the squared ReLU is `relu(s * tanh(x / s))^2`.
    pub clamp_scale: f32,
    pub moe: Moe,
    pub wide: Wide,
    /// `logits_fp32`: the head's logits are f32 whatever the weights' precision.
    pub logits_fp32: bool,
    /// The next-token block's settings, when the file carries one.
    pub mtp: Option<Mtp>,
}

/// Every `mistral5.` key [`Hparams::read`] reads, by suffix.
pub const READ: &[&str] = &[
    "block_count",
    "nextn_predict_layers",
    "context_length",
    "embedding_length",
    "vocab_size",
    "layer_pattern",
    "attention.layer_norm_rms_epsilon",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.fp8_kv_cache",
    "indexer.head_count",
    "indexer.key_length",
    "indexer.top_k",
    "indexer.layer_norm_epsilon",
    "indexer.fp8",
    "gdp.head_count",
    "gdp.head_count_v",
    "gdp.key_length",
    "gdp.value_length",
    "gdp.conv_kernel",
    "gdp.householder_steps",
    "gdp.decay_floor",
    "feed_forward_length",
    "ffn_clamp_scale",
    "expert_count",
    "expert_used_count",
    "expert_feed_forward_length",
    "expert_shared_count",
    "moe_latent_size",
    "expert_weights_scale",
    "expert_gating_func",
    "expert_weights_norm",
    "expert_bias_space",
    "residual.streams",
    "residual.fp32",
    "logits_fp32",
    "mtp.depth",
    "mtp.fp8_kv_cache",
    "mtp.shortcut_moe",
];

/// The architecture keys and `general.sampling.*` keys of `split` that [`Hparams::read`] does
/// not read: listed, not refused.
#[must_use]
pub fn unread_keys(split: &Split) -> Vec<String> {
    unread_keys_of(split, READ)
}

/// `expert_gating_func`'s sigmoid router: the id every family's header spells it as.
const SIGMOID: u64 = 2;

/// A boolean the description needs to be `want`: the key states the one behaviour the body runs,
/// and the other is refused by name.
fn held(split: &Split, suffix: &str, want: bool) -> Result<(), PlacementError> {
    if meta_bool(split, suffix)? != want {
        return Err(metadata(
            split,
            suffix,
            format!("is {}, the body runs {want}", !want),
        ));
    }
    Ok(())
}

impl Hparams {
    /// The id the model is served under where nothing names one: the two releases by their trunk's width, the Nano's 3,072
    /// and the Flash's 5,632, and the family for any other (a cut, a synthetic file).
    #[must_use]
    pub fn release_name(&self) -> &'static str {
        match self.n_embd {
            3072 => "mistral-5-nano",
            5632 => "mistral-5-flash",
            _ => "mistral-5",
        }
    }

    /// What a load says where the GDP decay has no floor, which a config that lost its `lower_bound` leaves as
    /// quietly as one that never set it.
    #[must_use]
    pub fn floor_note(&self) -> Option<&'static str> {
        self.gdp.decay_floor.is_none().then_some(
            "no decay floor (params.json gdp.decay.lower_bound is null or absent): the GDP decay's softplus has no \
             lower bound",
        )
    }

    /// Every value from `split`'s header. A missing key, a value the description cannot hold, a
    /// pattern it does not know, a tensor the pattern's blocks do not hold, a block's missing
    /// tensor and a tensor of other dims than the keys give it are errors naming the key or the
    /// tensor.
    pub fn read(split: &Split) -> Result<Hparams, PlacementError> {
        let n_layer = positive(split, "block_count")?;
        let mut defaults = Vec::new();
        let nextn = nextn_layers(split, n_layer, "", "", &mut defaults)?;
        let n_trunk = n_layer - nextn.past_trunk;
        let pattern = meta_str(split, "layer_pattern")?;
        let layout =
            Layout::parse(pattern).map_err(|e| metadata(split, "layer_pattern", e.to_string()))?;
        if layout.blocks().len() != n_trunk {
            return Err(metadata(
                split,
                "block_count",
                format!(
                    "is {n_layer} with {} next-token blocks, and layer_pattern has {} blocks",
                    nextn.past_trunk,
                    layout.blocks().len()
                ),
            ));
        }
        if nextn.past_trunk > 1 || nextn.carried != nextn.past_trunk {
            return Err(metadata(
                split,
                "nextn_predict_layers",
                format!(
                    "is {} with {} carried: the draft is one block, carried whole or absent",
                    nextn.past_trunk, nextn.carried
                ),
            ));
        }
        let n = |suffix: &str| positive(split, suffix);
        let sigmoid = split
            .arch_get_u64("expert_gating_func")
            .ok_or_else(|| metadata(split, "expert_gating_func", "is absent or not an integer"))?;
        if sigmoid != SIGMOID {
            return Err(metadata(
                split,
                "expert_gating_func",
                format!("is {sigmoid}; the router is the sigmoid one ({SIGMOID})"),
            ));
        }
        held(split, "expert_weights_norm", true)?;
        let space = meta_str(split, "expert_bias_space")?;
        let bias_space = BiasSpace::of(space).ok_or_else(|| {
            metadata(
                split,
                "expert_bias_space",
                format!(
                    "is {space:?}; the selection bias is added to the sigmoid score (\"score\") or \
                     to its logit (\"logit\")"
                ),
            )
        })?;
        let has = |suffix: &str| split.value(&split.arch_key(suffix)).is_some();
        let decay_floor = if has("gdp.decay_floor") {
            let floor = meta_f32(split, "gdp.decay_floor")?;
            if !(floor.is_finite() && floor <= 0.0) {
                return Err(metadata(
                    split,
                    "gdp.decay_floor",
                    format!("is {floor}, not a finite log decay at or below zero"),
                ));
            }
            Some(floor)
        } else {
            None
        };
        let mtp = if nextn.past_trunk == 1 {
            Some(Mtp {
                depth: n("mtp.depth")?,
                fp8_kv_cache: meta_bool(split, "mtp.fp8_kv_cache")?,
                shortcut: !has("mtp.shortcut_moe") || meta_bool(split, "mtp.shortcut_moe")?,
            })
        } else {
            None
        };
        let gdp = Gdp {
            n_qk_heads: n("gdp.head_count")?,
            n_v_heads: n("gdp.head_count_v")?,
            qk_dim: n("gdp.key_length")?,
            v_dim: n("gdp.value_length")?,
            conv_kernel: n("gdp.conv_kernel")?,
            steps: n("gdp.householder_steps")?,
            decay_floor,
        };
        let indexer = Indexer {
            n_head: n("indexer.head_count")?,
            dim: n("indexer.key_length")?,
            top_k: n("indexer.top_k")?,
            eps: finite_positive(split, "indexer.layer_norm_epsilon")?,
            fp8: meta_bool(split, "indexer.fp8")?,
        };
        let attn = Attn {
            n_head: n("attention.head_count")?,
            n_kv: n("attention.head_count_kv")?,
            head_dim: n("attention.key_length")?,
            fp8_kv_cache: meta_bool(split, "attention.fp8_kv_cache")?,
            indexer,
        };
        if !attn.n_head.is_multiple_of(attn.n_kv) {
            return Err(metadata(
                split,
                "attention.head_count_kv",
                format!(
                    "is {}, not a divisor of the {} query heads",
                    attn.n_kv, attn.n_head
                ),
            ));
        }
        let ff = n("expert_feed_forward_length")?;
        let shared = n("expert_shared_count")?;
        let moe = Moe {
            n_expert: n("expert_count")?,
            top_k: n("expert_used_count")?,
            ff,
            latent: n("moe_latent_size")?,
            shared_ff: shared * ff,
            routed_scale: finite_positive(split, "expert_weights_scale")?,
            bias_space,
        };
        if moe.top_k > moe.n_expert {
            return Err(metadata(
                split,
                "expert_used_count",
                format!("is {}, above the {} experts", moe.top_k, moe.n_expert),
            ));
        }
        let hp = Hparams {
            n_layer,
            n_trunk,
            n_nextn: nextn.past_trunk,
            n_embd: n("embedding_length")?,
            n_ctx: n("context_length")?,
            n_vocab: n_vocab(split)?,
            rms_eps: finite_positive(split, "attention.layer_norm_rms_epsilon")?,
            layout,
            gdp,
            attn,
            dense_ff: n("feed_forward_length")?,
            clamp_scale: finite_positive(split, "ffn_clamp_scale")?,
            moe,
            wide: Wide {
                streams: n("residual.streams")?,
                fp32: has("residual.fp32") && meta_bool(split, "residual.fp32")?,
            },
            logits_fp32: meta_bool(split, "logits_fp32")?,
            mtp,
        };
        hp.check_tensors(split)?;
        Ok(hp)
    }

    /// Every tensor the header holds with its ggml dims: the model's, each trunk block's and the
    /// next-token block's.
    #[must_use]
    pub fn tensors(&self) -> Vec<(String, Vec<u64>)> {
        let mut out = Vec::new();
        for name in [
            names::token_embd(),
            names::output(),
            names::output_norm(),
            names::output_conn_read(),
        ] {
            let dims = roles::dims(self, &name).expect("every model-level name has dims");
            out.push((name, dims));
        }
        let mut push = |b: usize, stems: Vec<&'static str>| {
            for stem in stems {
                let dims = roles::dims(self, stem).expect("every stem of a role table has dims");
                out.push((names::block_tensor(b, stem), dims));
            }
        };
        for (b, block) in self.layout.blocks().iter().enumerate() {
            push(b, roles::trunk_stems(block));
        }
        if self.n_nextn == 1 {
            let shortcut = self.mtp.is_none_or(|m| m.shortcut);
            push(self.n_trunk, roles::nextn_stems(shortcut));
        }
        out
    }

    fn check_tensors(&self, split: &Split) -> Result<(), PlacementError> {
        let tensor = |name: &str, detail: String| PlacementError::Tensor {
            name: name.to_string(),
            detail,
        };
        if let Some((_, t)) = split
            .iter_tensors()
            .find(|(_, t)| t.name.ends_with(names::LOGIT_READ))
        {
            let detail = "holds a residual connection's logits: an earlier version's `generate_mistral5 --write-split` \
                          or `--write-draft` wrote this file, and this version reads the factors they give. Write the \
                          file again from the checkpoint folder with this version's, or load the folder";
            return Err(tensor(&t.name, detail.into()));
        }
        let expected = self.tensors();
        for (name, dims) in &expected {
            match split.find(name) {
                None => return Err(tensor(name, "is missing from the header".into())),
                Some((_, t)) if &t.dims != dims => {
                    return Err(tensor(
                        name,
                        format!("has dims {:?}, the keys give {dims:?}", t.dims),
                    ));
                }
                Some(_) => {}
            }
        }
        let known: std::collections::HashSet<&str> =
            expected.iter().map(|(n, _)| n.as_str()).collect();
        let unknown: Vec<String> = split
            .iter_tensors()
            .map(|(_, t)| t.name.as_str())
            .filter(|n| !known.contains(n))
            .map(str::to_string)
            .collect();
        if !unknown.is_empty() {
            return Err(PlacementError::Unclassified { names: unknown });
        }
        Ok(())
    }

    /// The header keys, by suffix, that [`Hparams::read`] reads back as `self`; a count that is
    /// not a u32 is refused by key.
    pub fn keys(&self) -> Result<Vec<(String, Value)>, PlacementError> {
        let mut out = Vec::new();
        let mut count = |key: &str, v: usize| -> Result<(), PlacementError> {
            let v = u32::try_from(v).map_err(|_| PlacementError::Metadata {
                key: key.to_string(),
                detail: format!("{v} is not a u32"),
            })?;
            out.push((key.to_string(), Value::U32(v)));
            Ok(())
        };
        count("block_count", self.n_layer)?;
        if self.n_nextn > 0 {
            count("nextn_predict_layers", self.n_nextn)?;
        }
        count("context_length", self.n_ctx)?;
        count("embedding_length", self.n_embd)?;
        count("vocab_size", self.n_vocab)?;
        count("attention.head_count", self.attn.n_head)?;
        count("attention.head_count_kv", self.attn.n_kv)?;
        count("attention.key_length", self.attn.head_dim)?;
        count("indexer.head_count", self.attn.indexer.n_head)?;
        count("indexer.key_length", self.attn.indexer.dim)?;
        count("indexer.top_k", self.attn.indexer.top_k)?;
        count("gdp.head_count", self.gdp.n_qk_heads)?;
        count("gdp.head_count_v", self.gdp.n_v_heads)?;
        count("gdp.key_length", self.gdp.qk_dim)?;
        count("gdp.value_length", self.gdp.v_dim)?;
        count("gdp.conv_kernel", self.gdp.conv_kernel)?;
        count("gdp.householder_steps", self.gdp.steps)?;
        count("feed_forward_length", self.dense_ff)?;
        count("expert_count", self.moe.n_expert)?;
        count("expert_used_count", self.moe.top_k)?;
        count("expert_feed_forward_length", self.moe.ff)?;
        count("expert_shared_count", self.moe.shared_ff / self.moe.ff)?;
        count("moe_latent_size", self.moe.latent)?;
        count("residual.streams", self.wide.streams)?;
        if let Some(mtp) = &self.mtp {
            count("mtp.depth", mtp.depth)?;
        }
        out.extend([
            ("expert_gating_func".to_string(), Value::U32(SIGMOID as u32)),
            (
                "layer_pattern".to_string(),
                Value::String(self.layout.pattern()),
            ),
            (
                "attention.layer_norm_rms_epsilon".to_string(),
                Value::F32(self.rms_eps),
            ),
            (
                "attention.fp8_kv_cache".to_string(),
                Value::Bool(self.attn.fp8_kv_cache),
            ),
            (
                "indexer.layer_norm_epsilon".to_string(),
                Value::F32(self.attn.indexer.eps),
            ),
            (
                "indexer.fp8".to_string(),
                Value::Bool(self.attn.indexer.fp8),
            ),
            ("ffn_clamp_scale".to_string(), Value::F32(self.clamp_scale)),
            (
                "expert_weights_scale".to_string(),
                Value::F32(self.moe.routed_scale),
            ),
            ("expert_weights_norm".to_string(), Value::Bool(true)),
            (
                "expert_bias_space".to_string(),
                Value::String(self.moe.bias_space.name().to_string()),
            ),
            ("logits_fp32".to_string(), Value::Bool(self.logits_fp32)),
        ]);
        if let Some(mtp) = &self.mtp {
            out.push((
                "mtp.fp8_kv_cache".to_string(),
                Value::Bool(mtp.fp8_kv_cache),
            ));
            if !mtp.shortcut {
                out.push(("mtp.shortcut_moe".to_string(), Value::Bool(false)));
            }
        }
        if let Some(floor) = self.gdp.decay_floor {
            out.push(("gdp.decay_floor".to_string(), Value::F32(floor)));
        }
        if self.wide.fp32 {
            out.push(("residual.fp32".to_string(), Value::Bool(true)));
        }
        Ok(out)
    }

    /// The trunk block `b`.
    #[must_use]
    pub fn block(&self, b: usize) -> Option<&Block> {
        self.layout.blocks().get(b)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::arch::mistral5::spec::tests::NANO;
    use crate::arch::synthetic::{Ty, V, header_typed};

    /// The hidden width of the small files these tests write.
    pub(crate) const E: u64 = 64;

    /// A pattern with every kind of block: `M-` (dense), `M` alone, `*E` and `ME` (MoE).
    pub(crate) const PATTERN: &str = "M-M*EME";

    pub(crate) fn keys(
        pattern: &'static str,
        blocks: u32,
        nextn: Option<u32>,
    ) -> Vec<(&'static str, V)> {
        let mut kv = vec![
            ("block_count", V::U32(blocks + nextn.unwrap_or(0))),
            ("context_length", V::U32(4096)),
            ("embedding_length", V::U32(E as u32)),
            ("layer_pattern", V::Str(pattern)),
            ("attention.layer_norm_rms_epsilon", V::F32(1e-5)),
            ("attention.head_count", V::U32(4)),
            ("attention.head_count_kv", V::U32(1)),
            ("attention.key_length", V::U32(32)),
            ("attention.fp8_kv_cache", V::Bool(true)),
            ("indexer.head_count", V::U32(2)),
            ("indexer.key_length", V::U32(32)),
            ("indexer.top_k", V::U32(8)),
            ("indexer.layer_norm_epsilon", V::F32(1e-6)),
            ("indexer.fp8", V::Bool(true)),
            ("gdp.head_count", V::U32(2)),
            ("gdp.head_count_v", V::U32(2)),
            ("gdp.key_length", V::U32(32)),
            ("gdp.value_length", V::U32(16)),
            ("gdp.conv_kernel", V::U32(4)),
            ("gdp.householder_steps", V::U32(3)),
            ("feed_forward_length", V::U32(128)),
            ("ffn_clamp_scale", V::F32(16.0)),
            ("expert_count", V::U32(8)),
            ("expert_used_count", V::U32(2)),
            ("expert_feed_forward_length", V::U32(64)),
            ("expert_shared_count", V::U32(1)),
            ("moe_latent_size", V::U32(32)),
            ("expert_weights_scale", V::F32(3.16)),
            ("expert_gating_func", V::U32(2)),
            ("expert_weights_norm", V::Bool(true)),
            ("expert_bias_space", V::Str("score")),
            ("residual.streams", V::U32(3)),
            ("logits_fp32", V::Bool(true)),
        ];
        if let Some(n) = nextn {
            kv.push(("nextn_predict_layers", V::U32(n)));
            kv.push(("mtp.depth", V::U32(3)));
            kv.push(("mtp.fp8_kv_cache", V::Bool(false)));
        }
        kv
    }

    /// The header's tensors for `hp`'s layout, each of the dims [`roles::dims`] gives, as Q8_0
    /// or F32 so every first dim is a whole block.
    pub(crate) fn tensors(hp: &Hparams) -> Vec<(String, Vec<u64>, Ty)> {
        hp.tensors()
            .into_iter()
            .map(|(n, d)| {
                let ty = if d[0].is_multiple_of(32) && d.len() >= 2 {
                    Ty::Q8_0
                } else {
                    Ty::F32
                };
                (n, d, ty)
            })
            .collect()
    }

    /// The header the keys and the tensors of the layout `pattern` make, `edit` applied to both,
    /// written to a temporary file and read.
    fn write(
        tag: &str,
        pattern: &'static str,
        nextn: Option<u32>,
        edit: impl FnOnce(&mut Vec<(&'static str, V)>, &mut Vec<(String, Vec<u64>, Ty)>),
    ) -> Result<Hparams, PlacementError> {
        let layout = Layout::parse(pattern).unwrap();
        let blocks = layout.blocks().len() as u32;
        let mut kv = keys(pattern, blocks, nextn);
        // The widths of `keys`, for the tensors' dims; the vocabulary is the synthetic header's
        // two tokens.
        let probe = Hparams {
            n_layer: 0,
            n_trunk: blocks as usize,
            n_nextn: nextn.unwrap_or(0) as usize,
            n_embd: E as usize,
            n_ctx: 4096,
            n_vocab: 2,
            rms_eps: 1e-5,
            layout,
            gdp: Gdp {
                n_qk_heads: 2,
                n_v_heads: 2,
                qk_dim: 32,
                v_dim: 16,
                conv_kernel: 4,
                steps: 3,
                decay_floor: None,
            },
            attn: Attn {
                n_head: 4,
                n_kv: 1,
                head_dim: 32,
                fp8_kv_cache: true,
                indexer: Indexer {
                    n_head: 2,
                    dim: 32,
                    top_k: 8,
                    eps: 1e-6,
                    fp8: true,
                },
            },
            dense_ff: 128,
            clamp_scale: 16.0,
            moe: Moe {
                n_expert: 8,
                top_k: 2,
                ff: 64,
                latent: 32,
                shared_ff: 64,
                routed_scale: 3.16,
                bias_space: BiasSpace::Score,
            },
            wide: Wide {
                streams: 3,
                fp32: false,
            },
            logits_fp32: true,
            mtp: nextn.map(|_| Mtp {
                depth: 3,
                fp8_kv_cache: false,
                shortcut: true,
            }),
        };
        let mut ts = tensors(&probe);
        edit(&mut kv, &mut ts);
        let path = header_typed(tag, "mistral5", &kv, &[], &ts);
        let split = Split::open(&path).unwrap();
        let r = Hparams::read(&split);
        let _ = std::fs::remove_file(&path);
        r
    }

    #[test]
    fn a_header_of_the_layout_reads() {
        let hp = write("mistral5_ok", PATTERN, None, |_, _| {}).unwrap();
        assert_eq!((hp.n_trunk, hp.n_nextn, hp.n_layer), (4, 0, 4));
        assert_eq!(hp.layout.blocks().len(), 4);
        assert_eq!(hp.moe.shared_ff, 64);
        assert_eq!(hp.mtp, None);
        let with = write("mistral5_mtp", PATTERN, Some(1), |_, _| {}).unwrap();
        assert_eq!((with.n_trunk, with.n_nextn, with.n_layer), (4, 1, 5));
        assert_eq!(
            with.mtp,
            Some(Mtp {
                depth: 3,
                fp8_kv_cache: false,
                shortcut: true,
            })
        );
        // The released pattern's block count is the checkpoint's 40.
        assert_eq!(Layout::parse(NANO).unwrap().blocks().len(), 40);
        // The description: the trunk's blocks, and the next-token block as its one `mtp` layer on
        // a plain residual. Mutant: the nextn chain dropped from `spec_of` leaves `mtp` empty.
        let chat = models::ChatSpec {
            pre: String::new(),
            template: None,
            tools: None,
            reasoning: None,
        };
        let s = super::super::spec::spec_of(&with, chat.clone()).unwrap();
        assert_eq!((s.layers.len(), s.mtp.len()), (4, 1));
        assert_eq!(s.mtp[0].residual, models::Residual::Plain);
        assert!(matches!(s.mtp[0].mixer, models::Mixer::Gqa(_)));
        assert!(matches!(s.mtp[0].ffn, models::Ffn::Moe(_)));
        assert!(
            super::super::spec::spec_of(&hp, chat)
                .unwrap()
                .mtp
                .is_empty()
        );
    }

    #[test]
    fn a_pattern_character_it_does_not_know_is_refused_by_key() {
        let e = write("mistral5_badpat", PATTERN, None, |kv, _| {
            for (k, v) in kv.iter_mut() {
                if *k == "layer_pattern" {
                    *v = V::Str("M-MX*E");
                }
            }
        })
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("mistral5.layer_pattern") && e.contains("sublayer 3 is 'X'"),
            "{e}"
        );
    }

    #[test]
    fn a_tensor_the_keys_disagree_with_or_no_block_holds_is_refused_by_name() {
        let wrong = write("mistral5_dims", PATTERN, None, |_, ts| {
            let t = ts.iter_mut().find(|t| t.0 == "blk.0.gdp_k.weight").unwrap();
            t.1[1] += 32;
        })
        .unwrap_err()
        .to_string();
        assert!(
            wrong.contains("blk.0.gdp_k.weight") && wrong.contains("has dims"),
            "{wrong}"
        );
        let missing = write("mistral5_missing", PATTERN, None, |_, ts| {
            ts.retain(|t| t.0 != "blk.3.ffn_up_exps.weight");
        })
        .unwrap_err()
        .to_string();
        assert!(
            missing.contains("blk.3.ffn_up_exps.weight") && missing.contains("missing"),
            "{missing}"
        );
        let extra = write("mistral5_extra", PATTERN, None, |_, ts| {
            ts.push(("blk.0.attn_q.weight".into(), vec![64, 64], Ty::Q8_0));
        })
        .unwrap_err()
        .to_string();
        assert!(extra.contains("blk.0.attn_q.weight"), "{extra}");
    }

    /// A split of the names before 2026-12-31 (`attn_conn_read` for `hc_attn_read`, the logits under
    /// them) is refused as one, with what to do, not as a file with a tensor missing.
    ///
    /// Mutant: the check gone, the message is "hc_head_read.weight is missing from the header".
    #[test]
    fn a_split_of_the_connections_logits_is_refused_with_what_to_do() {
        let e = write("mistral5_logits", PATTERN, None, |_, ts| {
            for t in ts.iter_mut() {
                let old = t.0.replace("hc_head_", "output_conn_");
                let old = old.replace("hc_moe_", "shortcut_conn_");
                t.0 = old
                    .replace("hc_attn_", "attn_conn_")
                    .replace("hc_ffn_", "ffn_conn_");
            }
        })
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("_conn_read.weight")
                && e.contains("--write-split")
                && e.contains("again from the checkpoint folder"),
            "{e}"
        );
    }

    /// A header that names the bias on the logit, a decay floor, f32 streams and a draft with no shortcut norm reads as those, and
    /// writes back the same keys; one that names none of the three optional keys is the reading without them. A floor above
    /// zero and a draft tensor the shortcut key denies are refused by name.
    #[test]
    fn the_optional_keys_read_and_write_back() {
        let set = |kv: &mut Vec<(&'static str, V)>, key: &'static str, v: V| {
            kv.retain(|(k, _)| *k != key);
            kv.push((key, v));
        };
        let short = "blk.4.shortcut_norm.weight";
        assert_eq!(names::block_tensor(4, names::SHORTCUT_NORM), short);
        let hp = write("mistral5_opt", PATTERN, Some(1), |kv, ts| {
            set(kv, "expert_bias_space", V::Str("logit"));
            set(kv, "gdp.decay_floor", V::F32(-20.0));
            set(kv, "residual.fp32", V::Bool(true));
            set(kv, "mtp.shortcut_moe", V::Bool(false));
            ts.retain(|t| t.0 != short);
        })
        .unwrap();
        assert_eq!(hp.moe.bias_space, BiasSpace::Logit);
        assert_eq!(hp.gdp.decay_floor, Some(-20.0));
        assert!(!hp.mtp.unwrap().shortcut);
        assert!(hp.wide.fp32);
        let keys = hp.keys().unwrap();
        let of = |k: &str| keys.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        assert_eq!(of("gdp.decay_floor"), Some(Value::F32(-20.0)));
        assert_eq!(of("mtp.shortcut_moe"), Some(Value::Bool(false)));
        assert_eq!(of("residual.fp32"), Some(Value::Bool(true)));
        assert_eq!(
            of("expert_bias_space"),
            Some(Value::String("logit".to_string()))
        );
        let plain = write("mistral5_opt_off", PATTERN, Some(1), |_, _| {}).unwrap();
        assert_eq!(plain.gdp.decay_floor, None);
        assert!(plain.mtp.unwrap().shortcut);
        assert!(!plain.wide.fp32);
        let keys = plain.keys().unwrap();
        assert!(!keys.iter().any(|(n, _)| {
            ["gdp.decay_floor", "mtp.shortcut_moe", "residual.fp32"].contains(&n.as_str())
        }));
        let e = write("mistral5_opt_floor", PATTERN, None, |kv, _| {
            set(kv, "gdp.decay_floor", V::F32(0.5));
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains("mistral5.gdp.decay_floor"), "{e}");
        let e = write("mistral5_opt_short", PATTERN, Some(1), |kv, _| {
            set(kv, "mtp.shortcut_moe", V::Bool(false));
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains(short), "{e}");
    }

    #[test]
    fn a_key_the_body_does_not_run_is_refused_by_name() {
        let e = write("mistral5_gating", PATTERN, None, |kv, _| {
            for (k, v) in kv.iter_mut() {
                if *k == "expert_gating_func" {
                    *v = V::U32(1);
                }
            }
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains("mistral5.expert_gating_func"), "{e}");
        let e = write("mistral5_space", PATTERN, None, |kv, _| {
            for (k, v) in kv.iter_mut() {
                if *k == "expert_bias_space" {
                    *v = V::Str("softmax");
                }
            }
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains("mistral5.expert_bias_space"), "{e}");
    }
}
