//! Ling 3.3's DSpark draft as the publisher ships it, a bundle of its own beside the checkpoint: the draft's
//! weights (`dspark.` tensors, BF16) and a copy of the target's config with a `dspark_config` in it. The
//! folder becomes the `dflash` file [`model::arch::ling33::dspark`] reads.
//!
//! [`Checkpoint::table`] is the whole map, as [`super::Checkpoint::table`] is the target's: a folder that
//! lacks a tensor, holds one at another shape or holds one more is refused by the tensor's name.
//!
//! - **Values.** Every tensor is BF16 but the routers' selection biases, which are F32. A norm, a router and
//!   the confidence head become F32, every other matrix stays BF16 for the quantizer to type.
//! - **`kv_b_proj`** splits per head into the key half, transposed, and the value half (`attn_k_b`,
//!   `attn_v_b`), as the target's two up-projections are written.
//! - **The roped rows stay in the checkpoint's neighbouring pairs.** The file's one reader turns pairs, so
//!   nothing is moved here and nothing at its load.
//! - **The taps.** `target_layer_ids` names the layers whose output the draft reads; the file names the
//!   layers that output enters, one past each, and the target's layer count for the last one's.
//! - **The ids** are the target's: the folder holds no tokenizer and the file no vocabulary
//!   ([`FolderMap::speaks`]).

use std::collections::BTreeMap;

use gguf::Value;
use hf::modelopt::{Normal, Plain, Use};
use hf::quant_config::{Config, ModuleClass};
use hf::schema::{Fields, Rule::*};
use model::arch::DFLASH;
use model::arch::dspark::MASK_TOKEN;
use model::arch::ling33::dspark::{names, stage};
use safetensors::{Dtype, Folder};
use serde_json::Value as Json;

use super::super::section::Section;
use super::super::{kimi_k3, trunk};
use super::{ROOT, SIGMOID};
use crate::folder::{Error, FolderMap, Mapped, Mapping, Origin, Stored, VocabSpec, refuse};
use crate::part;

#[cfg(test)]
mod tests;

/// What the bundle adds to the target's top-level keys.
const BUNDLE: &Fields = &[
    ("dspark_config", Read),
    (crate::folder::BUNDLE, Need(r#"["namespaced_safetensors"]"#)),
    ("dspark_bundle_version", Need("[1]")),
];

/// `dspark_config`'s keys. A switch is held to the one value the stages run.
const DRAFT: &Fields = &[
    ("architectures", Need(r#"[["LingV3ForCausalLMDSparkMLA"]]"#)),
    // Every stage a latent attention and a routed block, no next-token one.
    ("attention_type", Need(r#"["mla"]"#)),
    ("layer_group_size", Need("[1]")),
    ("first_k_dense_replace", Need("[0]")),
    ("num_nextn_predict_layers", Only("[0]")),
    ("num_hidden_layers", Read),
    ("num_attention_heads", Read),
    ("num_key_value_heads", Read),
    ("q_lora_rank", Read),
    ("kv_lora_rank", Read),
    ("qk_nope_head_dim", Read),
    ("qk_rope_head_dim", Read),
    ("v_head_dim", Read),
    ("swa_window_size", Read),
    ("num_experts", Read),
    ("num_experts_per_tok", Read),
    // The rows of the target it reads.
    ("num_target_layers", Read),
    ("target_layer_ids", Read),
    // The block and its head.
    ("block_size", Read),
    ("mask_token_id", Read),
    ("sample_from_anchor", Only("[true]")),
    ("markov_rank", Read),
    ("markov_head_type", Need(r#"["vanilla"]"#)),
    ("confidence_head_with_markov", Need("[true]")),
    // The head scores the row the final norm leaves, as SGLang's `ling_v3_dspark` and vLLM's `dspark_mla` run
    // this draft; neither reads the key.
    ("confidence_head_pre_norm", Need("[true]")),
    // The bundle's own weights are plain; `quantization_config` at the top is the target's.
    ("quantization_config", Only("[null]")),
];

/// How a stored tensor is read.
#[derive(Clone, Copy, Debug)]
enum How {
    /// A BF16 matrix, for the quantizer to type.
    Matrix,
    /// F32, the BF16 values widened.
    Wide,
    /// F32 as stored.
    Float,
    /// The fused key and value up-projection: two tensors.
    KeyValue,
}

/// A tensor the file holds: its name, the role it is read in, the moves made of it and its dims.
type Made = (String, Use, Vec<kimi_k3::Step>, Vec<u64>);

/// One row of [`Checkpoint::table`]: the stored tensors (one, or a routed stack's experts in order), each of
/// `dtype` and `shape`, and what they become.
struct Entry {
    sources: Vec<String>,
    dtype: Dtype,
    shape: Vec<usize>,
    makes: Vec<Made>,
}

/// The config values the map reads, checked, and the header keys they make.
#[derive(Debug)]
pub struct Checkpoint {
    layers: usize,
    hidden: usize,
    vocab_size: usize,
    heads: usize,
    q_lora: usize,
    kv_lora: usize,
    nope: usize,
    rope: usize,
    v_head: usize,
    experts: usize,
    expert_ff: usize,
    shared_ff: usize,
    taps: usize,
    rank: usize,
    mask_token: u32,
    vocab: VocabSpec,
    /// The header's model keys by suffix, under the architecture's name.
    keys: Vec<(String, Value)>,
}

impl Checkpoint {
    fn read(config: &Json) -> Result<Checkpoint, Error> {
        let target = super::Checkpoint::read(config, &[ROOT, BUNDLE])?;
        let root = Section::<Error>::new(config, "config.json")?;
        let text = Section::<Error>::new(root.field("text_config")?, "text_config")?;
        let own = Section::<Error>::new(root.field("dspark_config")?, "dspark_config")?;
        own.check(&[DRAFT])?;
        let size = |key: &str| own.count(key).map(|v| v as usize);

        let heads = size("num_attention_heads")?;
        if size("num_key_value_heads")? != heads {
            return Err(own.bad(
                "num_key_value_heads",
                &format!("is not num_attention_heads {heads}: every head has its own keys"),
            ));
        }
        let depth = target.delta.len();
        if size("num_target_layers")? != depth {
            let why = format!("is not text_config.num_hidden_layers {depth}: another target's");
            return Err(own.bad("num_target_layers", &why));
        }
        // The row a layer leaves is the one the next layer reads: the file names it by that layer.
        let taps = own
            .array("target_layer_ids")?
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&l| l < depth)
                    .and_then(|l| i32::try_from(l + 1).ok())
            })
            .collect::<Option<Vec<i32>>>()
            .filter(|t| !t.is_empty() && t.windows(2).all(|w| w[0] < w[1]))
            .ok_or_else(|| {
                let why = format!("is not layers of the target's {depth}, each past the last");
                own.bad("target_layer_ids", &why)
            })?;
        let block = size("block_size")?;
        if block < 2 {
            return Err(own.bad("block_size", "is 1: no row to draft"));
        }
        let vocab_size = target.vocab_size;
        let mask_token = own.count("mask_token_id")?;
        if mask_token as usize >= vocab_size {
            let why = format!("is {mask_token}, past the vocabulary's {vocab_size} ids");
            return Err(own.bad("mask_token_id", &why));
        }
        let rank = size("markov_rank")?;
        if !rank.is_multiple_of(2) {
            return Err(own.bad(
                "markov_rank",
                "is odd: a table row is whole pairs of values",
            ));
        }
        // The groups are the target's, over the draft's own experts.
        let (groups, kept) = (text.count("n_group")?, text.count("topk_group")?);
        let (experts, used) = (own.count("num_experts")?, own.count("num_experts_per_tok")?);
        if !experts.is_multiple_of(groups) || used > experts / groups * kept {
            return Err(own.bad(
                "num_experts",
                &format!(
                    "is {experts}: text_config.n_group {groups} equal groups, and num_experts_per_tok \
                     {used} experts within topk_group {kept} of them"
                ),
            ));
        }
        let (nope, rope) = (size("qk_nope_head_dim")?, size("qk_rope_head_dim")?);
        if !rope.is_multiple_of(2) {
            return Err(own.bad("qk_rope_head_dim", "is odd: the rope turns pairs"));
        }
        let (q_lora, kv_lora) = (size("q_lora_rank")?, size("kv_lora_rank")?);
        let (v_head, layers) = (size("v_head_dim")?, size("num_hidden_layers")?);
        let u = |v: usize| Value::U32(v as u32);
        let keys: Vec<(&str, Value)> = vec![
            ("block_count", u(layers)),
            (
                "context_length",
                Value::U32(text.count("max_position_embeddings")?),
            ),
            ("embedding_length", u(target.hidden)),
            ("vocab_size", u(vocab_size)),
            ("attention.head_count", u(heads)),
            ("attention.key_length", u(kv_lora + rope)),
            ("attention.value_length", u(v_head)),
            ("attention.key_length_mla", u(nope + rope)),
            ("attention.value_length_mla", u(v_head)),
            ("attention.q_lora_rank", u(q_lora)),
            ("attention.kv_lora_rank", u(kv_lora)),
            (
                "attention.layer_norm_rms_epsilon",
                Value::F32(text.number("rms_norm_eps")?),
            ),
            ("attention.sliding_window", u(size("swa_window_size")?)),
            ("rope.dimension_count", u(rope)),
            ("rope.freq_base", Value::F32(text.number("rope_theta")?)),
            ("expert_count", Value::U32(experts)),
            ("expert_used_count", Value::U32(used)),
            ("expert_group_count", Value::U32(groups)),
            ("expert_group_used_count", Value::U32(kept)),
            ("expert_gating_func", Value::U32(SIGMOID)),
            ("expert_feed_forward_length", u(target.expert_ff)),
            ("expert_shared_count", Value::U32(1)),
            ("expert_shared_feed_forward_length", u(target.shared_ff)),
            (
                "expert_weights_scale",
                Value::F32(text.number("routed_scaling_factor")?),
            ),
            ("expert_weights_norm", Value::Bool(true)),
            ("block_size", u(block)),
            (
                "target_layers",
                Value::Array(taps.iter().copied().map(Value::I32).collect()),
            ),
            ("sample_from_anchor", Value::Bool(true)),
            ("has_confidence_head", Value::Bool(true)),
        ];
        Ok(Checkpoint {
            layers,
            hidden: target.hidden,
            vocab_size,
            heads,
            q_lora,
            kv_lora,
            nope,
            rope,
            v_head,
            experts: experts as usize,
            expert_ff: target.expert_ff,
            shared_ff: target.shared_ff,
            taps: taps.len(),
            rank,
            mask_token,
            vocab: target.vocab,
            keys: keys.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        })
    }

    /// The file's header: the model keys under the draft's architecture word, and the mask token's id under
    /// the vocabulary's, which has no other key here.
    fn header_keys(&self) -> Vec<(String, Value)> {
        let mut keys = trunk::header(DFLASH, &self.keys);
        keys.push((MASK_TOKEN.to_string(), Value::U32(self.mask_token)));
        keys
    }

    /// The stored tensors `sources`, each of `shape`, read as `how` says into `to` (for the fused
    /// up-projection the key half's name, the value half's beside it).
    fn entry(&self, sources: Vec<String>, shape: &[usize], how: How, to: [String; 2]) -> Entry {
        let mut dims: Vec<u64> = shape.iter().rev().map(|&d| d as u64).collect();
        if sources.len() > 1 {
            dims.push(sources.len() as u64);
        }
        let (bf16, wide) = (Use::Matrix(Plain::Bf16), Use::Matrix(Plain::F32));
        let [to, values] = to;
        let (dtype, makes) = match how {
            How::Matrix => (Dtype::Bf16, vec![(to, bf16, vec![], dims)]),
            How::Wide => (Dtype::Bf16, vec![(to, wide, vec![], dims)]),
            How::Float => (Dtype::F32, vec![(to, wide, vec![], dims)]),
            How::KeyValue => {
                let (heads, nope, v) = (self.heads, self.nope, self.v_head);
                let (rank, count) = (self.kv_lora as u64, heads as u64);
                let key = vec![kimi_k3::Step::KeyHalf { heads, nope, v }];
                let value = vec![kimi_k3::Step::ValueHalf { heads, nope, v }];
                let makes = vec![
                    (to, bf16, key, vec![nope as u64, rank, count]),
                    (values, bf16, value, vec![rank, v as u64, count]),
                ];
                (Dtype::Bf16, makes)
            }
        };
        Entry {
            sources,
            dtype,
            shape: shape.to_vec(),
            makes,
        }
    }

    /// Every tensor a bundle of this config stores, and what each becomes.
    fn table(&self) -> Vec<Entry> {
        use How::{Float, KeyValue, Matrix, Wide};
        let (e, h) = (self.hidden, self.heads);
        let mut out = Vec::new();
        let mut put = |rest: &str, shape: &[usize], how: How, to: String| {
            let sources = vec![format!("dspark.{rest}")];
            out.push(self.entry(sources, shape, how, [to, String::new()]));
        };
        let table = [self.vocab_size, self.rank];
        put(
            "target_proj.weight",
            &[e, self.taps * e],
            Matrix,
            names::fc(),
        );
        put("target_norm.weight", &[e], Wide, names::enc_output_norm());
        put("final_layernorm.weight", &[e], Wide, names::output_norm());
        put(
            "markov_head.markov_w1.weight",
            &table,
            Matrix,
            names::markov_w1(),
        );
        put(
            "markov_head.markov_w2.weight",
            &table,
            Matrix,
            names::markov_w2(),
        );
        put(
            "confidence_head.proj.weight",
            &[1, e + self.rank],
            Wide,
            names::conf_proj(),
        );
        put(
            "confidence_head.proj.bias",
            &[1],
            Wide,
            names::conf_proj_b(),
        );
        for l in 0..self.layers {
            let at = format!("dspark.layers.{l}.");
            let mut layer = |rest: &str, shape: &[usize], how: How, to: String| {
                let to = [to, stage::attn_v_b(l)];
                out.push(self.entry(vec![format!("{at}{rest}")], shape, how, to));
            };
            layer("input_layernorm.weight", &[e], Wide, stage::attn_norm(l));
            layer(
                "post_attention_layernorm.weight",
                &[e],
                Wide,
                stage::ffn_norm(l),
            );
            let (q, kv) = (self.q_lora, self.kv_lora);
            for (rest, shape, how, to) in [
                ("q_a_proj", vec![q, e], Matrix, stage::attn_q_a(l)),
                ("q_a_layernorm", vec![q], Wide, stage::attn_q_a_norm(l)),
                (
                    "q_b_proj",
                    vec![h * (self.nope + self.rope), q],
                    Matrix,
                    stage::attn_q_b(l),
                ),
                (
                    "kv_a_proj_with_mqa",
                    vec![kv + self.rope, e],
                    Matrix,
                    stage::attn_kv_a_mqa(l),
                ),
                ("kv_a_layernorm", vec![kv], Wide, stage::attn_kv_a_norm(l)),
                (
                    "kv_b_proj",
                    vec![h * (self.nope + self.v_head), kv],
                    KeyValue,
                    stage::attn_k_b(l),
                ),
                (
                    "dense",
                    vec![e, h * self.v_head],
                    Matrix,
                    stage::attn_output(l),
                ),
                ("g_proj", vec![h, e], Matrix, stage::attn_gate(l)),
            ] {
                layer(&format!("attention.{rest}.weight"), &shape, how, to);
            }
            let (n, ff) = (self.experts, self.shared_ff);
            layer("mlp.gate.weight", &[n, e], Wide, stage::ffn_gate_inp(l));
            layer("mlp.gate.expert_bias", &[n], Float, stage::exp_probs_b(l));
            for (proj, shape, to) in [
                ("gate_proj", [ff, e], stage::ffn_gate_shexp(l)),
                ("up_proj", [ff, e], stage::ffn_up_shexp(l)),
                ("down_proj", [e, ff], stage::ffn_down_shexp(l)),
            ] {
                let rest = format!("mlp.shared_experts.{proj}.weight");
                layer(&rest, &shape, Matrix, to);
            }
            let ff = self.expert_ff;
            let [gate, up, down] = stage::routed_stacks(l);
            for (proj, shape, to) in [
                ("gate_proj", [ff, e], gate),
                ("up_proj", [ff, e], up),
                ("down_proj", [e, ff], down),
            ] {
                let experts = (0..n)
                    .map(|x| format!("{at}mlp.experts.{x}.{proj}.weight"))
                    .collect();
                out.push(self.entry(experts, &shape, Matrix, [to, String::new()]));
            }
        }
        out
    }
}

impl FolderMap for Checkpoint {
    type Step = kimi_k3::Step;

    const MODEL_TYPES: &'static [&'static str] = &["LingV3ForCausalLMDSparkMLA"];

    fn parse(config: &Json) -> Result<Self, Error> {
        Checkpoint::read(config)
    }

    fn architecture(&self) -> &'static str {
        DFLASH
    }

    fn module_class(&self, _module: &str) -> Option<ModuleClass> {
        None
    }

    /// The bundle's weights are plain: the config's quantization is the target's.
    fn quant_config(&self, _dir: &std::path::Path) -> Result<Config, Error> {
        Ok(Config::parse(&serde_json::json!({}), None)?)
    }

    fn map<'a>(&self, tensors: &[(&'a str, &'a [usize])]) -> Result<Mapping<kimi_k3::Step>, Error> {
        let mut left: BTreeMap<&str, &[usize]> = tensors.iter().copied().collect();
        let mut tensors = BTreeMap::new();
        for entry in self.table() {
            for source in &entry.sources {
                let shape = left
                    .remove(source.as_str())
                    .ok_or_else(|| refuse(source, "is missing from the folder"))?;
                if shape != entry.shape {
                    return Err(refuse(
                        source,
                        format!("holds {shape:?} where the config gives {:?}", entry.shape),
                    ));
                }
            }
            for (to, role, steps, dims) in entry.makes {
                let made = Mapped {
                    sources: entry.sources.clone(),
                    role,
                    steps,
                    dims,
                    origin: Origin::Made,
                };
                tensors.insert(to, made);
            }
        }
        if let Some((name, _)) = left.first_key_value() {
            return Err(refuse(
                name,
                "is a tensor no stage of this draft holds: dspark_config says which it has",
            ));
        }
        Ok(Mapping {
            tensors,
            skipped: BTreeMap::new(),
        })
    }

    fn mover(&self, name: &str, steps: &[kimi_k3::Step]) -> Option<part::Step> {
        (!steps.is_empty()).then(|| {
            let (name, steps) = (name.to_string(), steps.to_vec());
            Box::new(move |n: &mut Normal| steps.iter().try_for_each(|s| s.apply(&name, n)))
                as part::Step
        })
    }

    fn header(
        &self,
        _planned: &[(&str, &[u64])],
        _folder: &Folder,
    ) -> Result<Vec<(String, Value)>, Error> {
        Ok(self.header_keys())
    }

    fn vocab(&self) -> &VocabSpec {
        &self.vocab
    }

    fn speaks(&self) -> bool {
        false
    }

    fn stored(&self) -> Option<Stored> {
        let of = |e: Entry| {
            let (dtype, shape) = (e.dtype, e.shape);
            let named = move |name| (name, dtype, shape.clone());
            e.sources.into_iter().map(named)
        };
        Some(Stored {
            tensors: self.table().into_iter().flat_map(of).collect(),
            skips: |_| None,
        })
    }
}
