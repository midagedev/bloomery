//! Muse Glimmer 1.5's official ModelOpt NVFP4 checkpoint folder in the `muse-glimmer` names,
//! layouts and keys the program reads ([`model::arch::glimmer`]), the way Meta's GGUF
//! (llama.cpp's `muse-glimmer` converter) holds them, with the formats left as the folder stores
//! them.
//!
//! Every feed-forward and attention projection, the embedding and the head are NVFP4 planes the
//! plan places ([`hf::quant_config`]); each is one tensor of the program ([`Use::Matrix`]). The
//! four norms of a layer are stored as the offset from 1 (a Gemma norm) and made F32 with `1`
//! added ([`PlusOne`]); the final norm is stored as its gain. The checkpoint holds no q or k norm
//! gain, as the file does not: the query's is the constant `qk_scale_factor` and the key's is
//! ones, made here for every layer ([`FolderMap::constants`]). The rope's pairing is the one
//! thing the folder and Meta's GGUF do not share: the converter un-permutes q and k rows to NORM
//! pairs, the folder's rows are rotate-half (NEOX), so the header says `rope.pairing = neox` and
//! no row moves. The vision tower, its adapter and its projection are left out with their reason;
//! any other name is refused.

use std::collections::BTreeMap;

use gguf::Value;
use hf::modelopt::{Plain, Use};
use hf::quant_config::ModuleClass;
use hf::schema::{Fields, Rule::*, Type};
use model::arch::glimmer::names;
use safetensors::Folder;
use serde_json::Value as Json;

use super::section::Section;
use super::trunk;
use crate::folder::{
    Constant, Error, FolderMap, Mapped, Mapping, Origin, PlusOne, VocabSpec, plus_one_mover, refuse,
};
use crate::part;

const ARCHITECTURE: &str = "MuseGlimmerForConditionalGeneration";

/// The checkpoint's prefix of the text model's layers, and its unlayered tensors.
const LAYERS: &str = "model.language_model.layers.";
const EMBED: &str = "model.language_model.embed_tokens.weight";
const NORM: &str = "model.language_model.norm.weight";
const HEAD: &str = "lm_head.weight";

const VISION: &str =
    "the vision tower, its adapter and its projection; this map reads the text model";
const DTYPE: &str = "the dtype HF loads in; each tensor keeps its stored dtype and format";

/// The folder's tensors that are no text model's: the vision tower and what joins it to the
/// text model.
const VISION_PREFIXES: [&str; 3] = [
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
];

/// `config.json`. `hf::quant_config` reads `quantization_config`; `hf::vocab` reads the
/// vocabulary's size and special ids from `text_config`.
const ROOT: &Fields = &[
    ("architectures", Read),
    ("model_type", Need(r#"["muse_glimmer"]"#)),
    ("text_config", Read),
    ("quantization_config", Read),
    ("dtype", Ignore(Type::String, DTYPE)),
    (
        "transformers_version",
        Ignore(Type::String, "the version that wrote the file"),
    ),
    ("vision_config", Ignore(Type::Object, VISION)),
    ("image_token_id", Ignore(Type::Number, VISION)),
    ("video_token_id", Ignore(Type::Number, VISION)),
    ("out_hidden_size", Ignore(Type::Number, VISION)),
    ("projector_hidden_act", Ignore(Type::String, VISION)),
    ("projector_hidden_size", Ignore(Type::Number, VISION)),
];

/// `config.json`'s `text_config`. A setting the program computes with one value, and the file
/// has no key for, is `Need` that value: another would be served as this one.
const TEXT: &Fields = &[
    ("hidden_size", Read),
    ("intermediate_size", Read),
    ("num_hidden_layers", Read),
    ("num_attention_heads", Read),
    ("num_key_value_heads", Read),
    ("head_dim", Read),
    ("vocab_size", Read),
    ("max_position_embeddings", Read),
    ("rms_norm_eps", Read),
    ("post_norm_eps", Read),
    ("qk_scale_factor", Read),
    ("output_multiplier", Read),
    ("final_logit_softcapping", Read),
    ("sliding_window", Read),
    ("layer_types", Read),
    ("layer_rope_theta", Read),
    ("rope_parameters", Read),
    // hf::vocab::Config's.
    ("bos_token_id", Read),
    ("eos_token_id", Read),
    ("pad_token_id", Read),
    ("model_type", Need(r#"["muse_glimmer_text"]"#)),
    ("hidden_activation", Need(r#"["silu"]"#)),
    ("attention_bias", Need("[false]")),
    trunk::HEAD_OWN,
    (
        "use_cache",
        Ignore(
            Type::Bool,
            "whether HF keeps its cache; outputs are the same",
        ),
    ),
];

/// `text_config.rope_parameters`: the one base of every sliding layer, no scaling.
const ROPE: &Fields = &[("rope_theta", Read), ("rope_type", Need(r#"["default"]"#))];

/// The values of `layer_types`, a layer each: attention inside a window or over the whole
/// context.
const SLIDING: &str = "sliding_attention";
const FULL: &str = "full_attention";

/// The checkpoint values the map and the header read, checked.
#[derive(Debug)]
pub struct Checkpoint {
    layers: usize,
    hidden: u64,
    ff: u64,
    heads: u64,
    kv_heads: u64,
    head_dim: u64,
    /// The query norm's constant gain, `qk_scale_factor`.
    qk_scale: f32,
    vocab: VocabSpec,
    /// The header's model keys by suffix, under the architecture's name.
    keys: Vec<(String, Value)>,
}

impl Checkpoint {
    fn read(config: &Json) -> Result<Self, Error> {
        let root = Section::<Error>::new(config, "config.json")?;
        root.check(&[ROOT])?;
        match root.array("architectures")? {
            [Json::String(s)] if s == ARCHITECTURE => {}
            got => {
                return Err(root.bad(
                    "architectures",
                    &format!("{got:?}: only {ARCHITECTURE} is supported"),
                ));
            }
        }
        let text = Section::<Error>::new(root.field("text_config")?, "config.json.text_config")?;
        text.check(&[TEXT])?;
        let n = |key: &str| text.count(key);
        let layers = n("num_hidden_layers")? as usize;
        let (hidden, heads, kv_heads, head_dim) = (
            n("hidden_size")?,
            n("num_attention_heads")?,
            n("num_key_value_heads")?,
            n("head_dim")?,
        );
        if !heads.is_multiple_of(kv_heads) {
            return Err(text.bad("num_attention_heads", "must group by num_key_value_heads"));
        }
        if !head_dim.is_multiple_of(2) {
            return Err(text.bad("head_dim", "must be even: the rope turns pairs"));
        }
        let base = Self::bases(&text, layers)?;
        let sliding = Self::sliding(&text, layers)?;
        let u32_key = |suffix: &str, v: u32| (suffix.to_string(), Value::U32(v));
        let f32_key = |suffix: &str, v: f32| (suffix.to_string(), Value::F32(v));
        let keys = vec![
            u32_key("block_count", layers as u32),
            u32_key("context_length", n("max_position_embeddings")?),
            u32_key("embedding_length", hidden),
            u32_key("feed_forward_length", n("intermediate_size")?),
            u32_key("vocab_size", n("vocab_size")?),
            u32_key("attention.head_count", heads),
            u32_key("attention.head_count_kv", kv_heads),
            u32_key("attention.key_length", head_dim),
            u32_key("attention.value_length", head_dim),
            f32_key(
                "attention.layer_norm_rms_epsilon",
                text.number("rms_norm_eps")?,
            ),
            f32_key("rope.freq_base", base),
            f32_key("rope.freq_base_swa", base),
            u32_key("rope.dimension_count", head_dim),
            (
                "rope.pairing".to_string(),
                Value::String("neox".to_string()),
            ),
            f32_key("logit_scale", text.number("output_multiplier")?),
            f32_key(
                "final_logit_softcapping",
                text.number("final_logit_softcapping")?,
            ),
            u32_key("attention.sliding_window", n("sliding_window")?),
            (
                "attention.sliding_window_pattern".to_string(),
                Value::Array(sliding.into_iter().map(Value::Bool).collect()),
            ),
            f32_key("post_norm_epsilon", text.number("post_norm_eps")?),
        ];
        Ok(Self {
            layers,
            hidden: u64::from(hidden),
            ff: u64::from(n("intermediate_size")?),
            heads: u64::from(heads),
            kv_heads: u64::from(kv_heads),
            head_dim: u64::from(head_dim),
            qk_scale: text.number("qk_scale_factor")?,
            vocab: VocabSpec::parse(config)?
                .with_pre("gpt-4o")?
                .with_bare_bos(),
            keys,
        })
    }

    /// The rope base of every sliding layer: `rope_parameters.rope_theta`, which each sliding
    /// layer's `layer_rope_theta` must equal while each full layer's is 0 (no rope). A list that
    /// says another is refused by name, so no layer is roped at a base it does not state.
    fn bases(text: &Section<'_, Error>, layers: usize) -> Result<f32, Error> {
        let rope = Section::<Error>::new(
            text.field("rope_parameters")?,
            "config.json.text_config.rope_parameters",
        )?;
        rope.check(&[ROPE])?;
        let base = rope.number("rope_theta")?;
        let types = Self::layer_types(text, layers)?;
        let thetas = text.array("layer_rope_theta")?;
        if thetas.len() != layers {
            return Err(text.bad(
                "layer_rope_theta",
                &format!("has {} entries for {layers} layers", thetas.len()),
            ));
        }
        for (l, (theta, sliding)) in thetas.iter().zip(types).enumerate() {
            let want = if sliding { f64::from(base) } else { 0.0 };
            if theta.as_f64() != Some(want) {
                return Err(text.bad(
                    "layer_rope_theta",
                    &format!(
                        "holds {theta} at layer {l}, where its layer type and rope_parameters.\
                         rope_theta give {want}"
                    ),
                ));
            }
        }
        Ok(base)
    }

    /// Whether each layer attends inside its window.
    fn sliding(text: &Section<'_, Error>, layers: usize) -> Result<Vec<bool>, Error> {
        let sliding = Self::layer_types(text, layers)?;
        if !sliding.contains(&true) {
            return Err(text.bad("layer_types", "holds no sliding layer"));
        }
        Ok(sliding)
    }

    fn layer_types(text: &Section<'_, Error>, layers: usize) -> Result<Vec<bool>, Error> {
        let types = text.array("layer_types")?;
        if types.len() != layers {
            return Err(text.bad(
                "layer_types",
                &format!("has {} entries for {layers} layers", types.len()),
            ));
        }
        types
            .iter()
            .enumerate()
            .map(|(l, t)| match t.as_str() {
                Some(SLIDING) => Ok(true),
                Some(FULL) => Ok(false),
                _ => Err(text.bad(
                    "layer_types",
                    &format!("holds {t} at layer {l}, not {SLIDING} or {FULL}"),
                )),
            })
            .collect()
    }

    /// The ggml dims of the file's tensor `stem` (the name past `blk.N.`, or a model-level name)
    /// that the config's geometry gives.
    fn dims(&self, stem: &str) -> Vec<u64> {
        let (hidden, ff) = (self.hidden, self.ff);
        let (query, key) = (self.heads * self.head_dim, self.kv_heads * self.head_dim);
        match stem {
            "token_embd.weight" | "output.weight" => vec![hidden, u64::from(self.vocab.size())],
            "output_norm.weight"
            | "attn_norm.weight"
            | "post_attention_norm.weight"
            | "ffn_norm.weight"
            | "post_ffw_norm.weight" => vec![hidden],
            "attn_q.weight" | "attn_gate.weight" => vec![hidden, query],
            "attn_k.weight" | "attn_v.weight" => vec![hidden, key],
            "attn_output.weight" => vec![query, hidden],
            "ffn_gate.weight" | "ffn_up.weight" => vec![hidden, ff],
            "ffn_down.weight" => vec![ff, hidden],
            other => unreachable!("{other} is a tensor of no muse-glimmer folder"),
        }
    }

    /// Every tensor the folder holds is mapped, at the dims the config gives: the embedding, the
    /// final norm, the head and each layer's twelve.
    fn complete(&self, mapped: &BTreeMap<String, Mapped<PlusOne>>) -> Result<(), Error> {
        const LAYER: [&str; 12] = [
            names::ATTN_NORM,
            names::ATTN_Q,
            names::ATTN_K,
            names::ATTN_V,
            names::ATTN_GATE,
            names::ATTN_OUTPUT,
            names::POST_ATTN_NORM,
            names::FFN_NORM,
            names::FFN_GATE,
            names::FFN_UP,
            names::FFN_DOWN,
            names::POST_FFW_NORM,
        ];
        let globals = [
            (names::token_embd(), "token_embd.weight"),
            (names::output_norm(), "output_norm.weight"),
            (names::output(), "output.weight"),
        ];
        let layers = (0..self.layers).flat_map(|l| LAYER.map(|stem| (names::blk(l, stem), stem)));
        for (name, stem) in globals.into_iter().chain(layers) {
            let m = mapped
                .get(&name)
                .ok_or_else(|| refuse(&name, "is missing from the folder"))?;
            let want = self.dims(stem);
            if m.dims != want {
                return Err(refuse(
                    &m.sources[0],
                    format!("holds dims {:?} where the config gives {want:?}", m.dims),
                ));
            }
        }
        Ok(())
    }
}

/// The program's tensor of the checkpoint tensor `rest` of a layer (the name past `layers.N.`)
/// and how its bytes are made: a projection the card reads in the folder's format, or a norm's
/// gain made F32 with 1 added. `None` for a name no layer of this model has.
fn layer_tensor(rest: &str) -> Option<(&'static str, Kind)> {
    Some(match rest {
        "self_attn.q_proj.weight" => (names::ATTN_Q, Kind::Matrix),
        "self_attn.k_proj.weight" => (names::ATTN_K, Kind::Matrix),
        "self_attn.v_proj.weight" => (names::ATTN_V, Kind::Matrix),
        "self_attn.gate_proj.weight" => (names::ATTN_GATE, Kind::Matrix),
        "self_attn.o_proj.weight" => (names::ATTN_OUTPUT, Kind::Matrix),
        "mlp.gate_proj.weight" => (names::FFN_GATE, Kind::Matrix),
        "mlp.up_proj.weight" => (names::FFN_UP, Kind::Matrix),
        "mlp.down_proj.weight" => (names::FFN_DOWN, Kind::Matrix),
        "input_layernorm.weight" => (names::ATTN_NORM, Kind::OffsetNorm),
        "post_attention_layernorm.weight" => (names::POST_ATTN_NORM, Kind::OffsetNorm),
        "pre_feedforward_layernorm.weight" => (names::FFN_NORM, Kind::OffsetNorm),
        "post_feedforward_layernorm.weight" => (names::POST_FFW_NORM, Kind::OffsetNorm),
        _ => return None,
    })
}

/// How a layer's tensor is read.
#[derive(Clone, Copy)]
enum Kind {
    /// A projection, in the folder's format.
    Matrix,
    /// A gain stored as its offset from 1.
    OffsetNorm,
}

/// The class of the weight module `module`, for a quantization config that targets classes.
fn module_class_of(module: &str) -> Option<ModuleClass> {
    match module {
        "model.language_model.embed_tokens" => return Some(ModuleClass::Embedding),
        "lm_head" => return Some(ModuleClass::Linear),
        _ => {}
    }
    let (layer, rest) = module.strip_prefix(LAYERS)?.split_once('.')?;
    layer.parse::<usize>().ok()?;
    matches!(
        rest,
        "self_attn.q_proj"
            | "self_attn.k_proj"
            | "self_attn.v_proj"
            | "self_attn.gate_proj"
            | "self_attn.o_proj"
            | "mlp.gate_proj"
            | "mlp.up_proj"
            | "mlp.down_proj"
    )
    .then_some(ModuleClass::Linear)
}

impl FolderMap for Checkpoint {
    type Step = PlusOne;

    const MODEL_TYPES: &'static [&'static str] = &["muse_glimmer"];

    fn parse(config: &Json) -> Result<Self, Error> {
        Checkpoint::read(config)
    }

    fn module_class(&self, module: &str) -> Option<ModuleClass> {
        module_class_of(module)
    }

    fn map<'a>(&self, tensors: &[(&'a str, &'a [usize])]) -> Result<Mapping<PlusOne>, Error> {
        let mut out = Mapping {
            tensors: BTreeMap::new(),
            skipped: BTreeMap::new(),
        };
        let mut put = |to: String, m: Mapped<PlusOne>| match out.tensors.insert(to, m) {
            Some(prev) => Err(refuse(
                &prev.sources[0],
                "maps to a muse-glimmer name another tensor has",
            )),
            None => Ok(()),
        };
        for &(name, shape) in tensors {
            if VISION_PREFIXES.iter().any(|p| name.starts_with(p)) {
                out.skipped.insert(name.to_string(), VISION.to_string());
                continue;
            }
            if !trunk::sized(shape) {
                return Err(refuse(
                    name,
                    format!("shape {shape:?} is empty, zero, or overflows usize"),
                ));
            }
            let one = |role: Use, steps: Vec<PlusOne>| Mapped {
                sources: vec![name.to_string()],
                role,
                steps,
                dims: shape.iter().rev().map(|&d| d as u64).collect(),
                origin: Origin::Made,
            };
            // A projection the card reads in the folder's quantized format.
            let matrix = || one(Use::Matrix(Plain::Q8_0), vec![]);
            let norm = |steps| one(Use::Matrix(Plain::F32), steps);
            match name {
                EMBED => put(names::token_embd(), matrix())?,
                HEAD => put(names::output(), matrix())?,
                // The final norm is stored as its gain.
                NORM => put(names::output_norm(), norm(vec![]))?,
                _ => {
                    let (l, rest) = name
                        .strip_prefix(LAYERS)
                        .and_then(|r| r.split_once('.'))
                        .and_then(|(l, rest)| Some((l.parse::<usize>().ok()?, rest)))
                        .ok_or_else(|| refuse(name, "not a Muse Glimmer tensor"))?;
                    if l >= self.layers {
                        return Err(refuse(name, format!("layer {l} of {}", self.layers)));
                    }
                    let (stem, kind) = layer_tensor(rest)
                        .ok_or_else(|| refuse(name, "not a Muse Glimmer tensor"))?;
                    let m = match kind {
                        Kind::Matrix => matrix(),
                        Kind::OffsetNorm => norm(vec![PlusOne]),
                    };
                    put(names::blk(l, stem), m)?;
                }
            }
        }
        self.complete(&out.tensors)?;
        Ok(out)
    }

    fn mover(&self, name: &str, steps: &[PlusOne]) -> Option<part::Step> {
        plus_one_mover(name, steps)
    }

    fn architecture(&self) -> &'static str {
        model::arch::glimmer::ARCH
    }

    fn header(
        &self,
        _planned: &[(&str, &[u64])],
        _folder: &Folder,
    ) -> Result<Vec<(String, Value)>, Error> {
        Ok(trunk::header(self.architecture(), &self.keys))
    }

    fn vocab(&self) -> &VocabSpec {
        &self.vocab
    }

    /// The per-head norms no folder stores: the query's gain is `qk_scale_factor`, the key's is
    /// ones (llama.cpp's converter writes both, a layer each).
    fn constants(&self) -> Result<BTreeMap<String, Constant>, Error> {
        let head = |value: f32| Constant {
            dims: vec![self.head_dim],
            values: vec![value; self.head_dim as usize],
        };
        Ok((0..self.layers)
            .flat_map(|l| {
                [
                    (names::blk(l, names::ATTN_Q_NORM), head(self.qk_scale)),
                    (names::blk(l, names::ATTN_K_NORM), head(1.0)),
                ]
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use gguf::GgmlType;
    use hf::modelopt::Normal;
    use hf::quant_config::Config;
    use safetensors::Dtype;
    use serde_json::json;

    use super::*;
    use crate::folder::{self, Make, Planned};
    use crate::test_support::{Entries, entries, json, key_json};

    const CONFIG: &str =
        "checkpoint-headers/meta-models__Muse-Glimmer-1.5-30B-NVFP4__config.json.gz";
    const HF_QUANT: &str =
        "checkpoint-headers/meta-models__Muse-Glimmer-1.5-30B-NVFP4__hf_quant_config.json.gz";
    const TENSORS: &str =
        "checkpoint-headers/meta-models__Muse-Glimmer-1.5-30B-NVFP4.tensors.json.gz";

    /// The tensors Meta's GGUF file holds on every one of its 52 layers (header read 2026-12-19:
    /// 731 tensors, these fourteen stems 52 times and the three below once), with their ggml dims.
    const FILE_LAYER: [(&str, &[u64]); 14] = [
        ("attn_q.weight", &[6656, 4096]),
        ("attn_k.weight", &[6656, 256]),
        ("attn_v.weight", &[6656, 256]),
        ("attn_gate.weight", &[6656, 4096]),
        ("attn_output.weight", &[4096, 6656]),
        ("ffn_gate.weight", &[6656, 19968]),
        ("ffn_up.weight", &[6656, 19968]),
        ("ffn_down.weight", &[19968, 6656]),
        ("attn_norm.weight", &[6656]),
        ("ffn_norm.weight", &[6656]),
        ("post_attention_norm.weight", &[6656]),
        ("post_ffw_norm.weight", &[6656]),
        ("attn_q_norm.weight", &[128]),
        ("attn_k_norm.weight", &[128]),
    ];
    const FILE_GLOBAL: [(&str, &[u64]); 3] = [
        ("token_embd.weight", &[6656, 202048]),
        ("output.weight", &[6656, 202048]),
        ("output_norm.weight", &[6656]),
    ];

    /// The folder's tensors at layers below `layers`, the vision tower kept or left out.
    fn folder_entries(layers: usize, vision: bool) -> Entries {
        entries(&json(TENSORS))
            .into_iter()
            .filter(|(name, ..)| {
                let vision_tensor = VISION_PREFIXES.iter().any(|p| name.starts_with(p));
                let layer = name
                    .strip_prefix(LAYERS)
                    .and_then(|r| r.split_once('.'))
                    .map(|(l, _)| l.parse::<usize>().unwrap());
                (vision || !vision_tensor) && layer.is_none_or(|l| l < layers)
            })
            .collect()
    }

    fn planning(
        checkpoint: &Checkpoint,
        config: &Json,
        entries: &Entries,
    ) -> Result<folder::Planning<PlusOne>, Error> {
        let quant = Config::parse(config, Some(&json(HF_QUANT))).unwrap();
        folder::plan_tensors(checkpoint, &quant, entries, false, folder::Keep::InPlace)
    }

    /// The config cut to the first `layers` layers, as `tools/fixture-cuts/glimmer-nvfp4.json`
    /// cuts it (its quantization config keeps the entries of every layer).
    fn cut_config(layers: usize) -> Json {
        let mut config = json(CONFIG);
        let text = &mut config["text_config"];
        text["num_hidden_layers"] = json!(layers);
        for key in ["layer_types", "layer_rope_theta"] {
            let list = text[key].as_array_mut().unwrap();
            list.truncate(layers);
        }
        config
    }

    fn tensor<'a>(planning: &'a folder::Planning<PlusOne>, name: &str) -> &'a Mapped<PlusOne> {
        let Some(Planned {
            make: Make::Tensor(m),
            ..
        }) = planning.planned.iter().find(|p| p.decl.name == name)
        else {
            panic!("{name}: not a plain tensor of the planning");
        };
        m
    }

    /// The real config's header is the GGUF file's keys (read from its header, 2026-12-19: 17
    /// architecture keys, the floats as the file's f32 values widened) and the two the file lacks:
    /// the folder's rows are NEOX pairs, and its post-norm epsilon is stated.
    #[test]
    fn the_real_config_reads_as_the_gguf_files_keys_and_the_two_it_lacks() {
        let checkpoint = Checkpoint::parse(&json(CONFIG)).unwrap();
        assert_eq!(checkpoint.architecture(), "muse-glimmer");
        let got: serde_json::Map<String, Json> =
            trunk::header(checkpoint.architecture(), &checkpoint.keys)
                .iter()
                .map(|(k, v)| (k.clone(), key_json(v)))
                .collect();
        let pattern: Vec<Json> = (0..52).map(|l| json!(l % 4 != 3)).collect();
        let want = json!({
            "general.architecture": ["STR", "muse-glimmer"],
            "muse-glimmer.block_count": ["U32", 52],
            "muse-glimmer.context_length": ["U32", 1048576],
            "muse-glimmer.embedding_length": ["U32", 6656],
            "muse-glimmer.feed_forward_length": ["U32", 19968],
            "muse-glimmer.vocab_size": ["U32", 202048],
            "muse-glimmer.attention.head_count": ["U32", 32],
            "muse-glimmer.attention.head_count_kv": ["U32", 2],
            "muse-glimmer.attention.key_length": ["U32", 128],
            "muse-glimmer.attention.value_length": ["U32", 128],
            "muse-glimmer.attention.layer_norm_rms_epsilon": ["F32", 9.999999747378752e-06],
            "muse-glimmer.rope.freq_base": ["F32", 500000.0],
            "muse-glimmer.rope.freq_base_swa": ["F32", 500000.0],
            "muse-glimmer.rope.dimension_count": ["U32", 128],
            "muse-glimmer.logit_scale": ["F32", 0.1961161345243454],
            "muse-glimmer.final_logit_softcapping": ["F32", 20.0],
            "muse-glimmer.attention.sliding_window": ["U32", 2048],
            "muse-glimmer.attention.sliding_window_pattern": ["ARR", ["BOOL", pattern]],
            "muse-glimmer.rope.pairing": ["STR", "neox"],
            "muse-glimmer.post_norm_epsilon": ["F32", f64::from(1e-8_f32)],
        });
        assert_eq!(Json::Object(got), want);
    }

    /// The whole folder, planned under its own quantization config, is the tensors of the GGUF file
    /// of the same model: the same 731 names at the same ggml dims, each projection, the embedding
    /// and the head NVFP4 (a `.scale` beside each) and every gain F32, the per-head norms made by
    /// the map. The vision tower's 1,159 tensors are 350 companions of its placed weights (250 FP8
    /// weights' `weight_scale_inv`, 50 NVFP4 weights' two scales) and 809 the map leaves out by
    /// name; the 156 `input_scale`s are read by none and the plan refuses nothing.
    #[test]
    fn the_real_headers_plan_the_gguf_files_trunk() {
        let config = json(CONFIG);
        let checkpoint = Checkpoint::parse(&config).unwrap();
        let entries = folder_entries(52, true);
        assert_eq!(entries.len(), 2778);
        let planning = planning(&checkpoint, &config, &entries).unwrap();
        assert!(
            planning.plan.refused.is_empty(),
            "{:?}",
            planning.plan.refused
        );
        assert_eq!(planning.plan.input_scales.len(), 52 * 3);

        let mut want: BTreeMap<String, Vec<u64>> = FILE_GLOBAL
            .iter()
            .map(|&(stem, dims)| (stem.to_string(), dims.to_vec()))
            .collect();
        for l in 0..52 {
            want.extend(
                FILE_LAYER
                    .iter()
                    .map(|&(stem, dims)| (names::blk(l, stem), dims.to_vec())),
            );
        }
        assert_eq!(want.len(), 731);
        let got: BTreeMap<&str, &Planned<PlusOne>> = planning
            .planned
            .iter()
            .filter(|p| !matches!(p.make, Make::Scale { .. }))
            .map(|p| (p.decl.name.as_str(), p))
            .collect();
        assert_eq!(
            got.keys().copied().collect::<Vec<_>>(),
            want.keys().map(String::as_str).collect::<Vec<_>>()
        );
        let nvfp4 = |stem: &str| {
            matches!(
                stem.strip_suffix(".weight")
                    .unwrap_or(stem)
                    .rsplit('.')
                    .next()
                    .unwrap(),
                "token_embd"
                    | "output"
                    | "attn_q"
                    | "attn_k"
                    | "attn_v"
                    | "attn_gate"
                    | "attn_output"
                    | "ffn_gate"
                    | "ffn_up"
                    | "ffn_down"
            )
        };
        for (name, dims) in &want {
            let decl = &got[name.as_str()].decl;
            assert_eq!(decl.dims, *dims, "{name}");
            let ty = if nvfp4(name) {
                GgmlType::NVFP4
            } else {
                GgmlType::F32
            };
            assert_eq!(GgmlType::from_u32(decl.type_id), ty, "{name}");
        }
        let constants = got
            .values()
            .filter(|p| matches!(p.make, Make::Constant(_)))
            .count();
        assert_eq!(constants, 2 * 52);

        let scales: Vec<&str> = planning
            .planned
            .iter()
            .filter_map(|p| match &p.make {
                Make::Scale { of } => Some(of.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(scales.len(), 8 * 52 + 2);
        assert!(scales.iter().all(|of| nvfp4(of)), "{scales:?}");

        assert_eq!(planning.skipped.len(), 1159 - 350);
        for (name, why) in &planning.skipped {
            assert!(
                VISION_PREFIXES.iter().any(|p| name.starts_with(p)),
                "{name}"
            );
            assert_eq!(why, VISION, "{name}");
        }
    }

    /// The four gains of a layer are made with 1 added and the final norm is not: the folder
    /// stores a layer's norms as offsets (the converter adds 1 to each) and the final norm as its
    /// gain. The projections, the embedding and the head are in the folder's bytes' own format with
    /// no step.
    #[test]
    fn a_layers_four_norms_gain_one_and_the_final_norm_does_not() {
        let config = cut_config(4);
        let checkpoint = Checkpoint::parse(&config).unwrap();
        let planning = planning(&checkpoint, &config, &folder_entries(4, false)).unwrap();
        for (from, to) in [
            ("input_layernorm", names::ATTN_NORM),
            ("post_attention_layernorm", names::POST_ATTN_NORM),
            ("pre_feedforward_layernorm", names::FFN_NORM),
            ("post_feedforward_layernorm", names::POST_FFW_NORM),
        ] {
            let m = tensor(&planning, &names::blk(3, to));
            assert_eq!(m.sources, [format!("{LAYERS}3.{from}.weight")]);
            assert_eq!(m.steps, [PlusOne], "{to}");
            assert_eq!(m.role, Use::Matrix(Plain::F32), "{to}");
        }
        let norm = tensor(&planning, &names::output_norm());
        assert_eq!(norm.sources, [NORM]);
        assert!(norm.steps.is_empty());
        for (name, source) in [
            (names::token_embd(), EMBED.to_string()),
            (names::output(), HEAD.to_string()),
            (
                names::blk(0, names::ATTN_GATE),
                format!("{LAYERS}0.self_attn.gate_proj.weight"),
            ),
            (
                names::blk(2, names::FFN_DOWN),
                format!("{LAYERS}2.mlp.down_proj.weight"),
            ),
        ] {
            let m = tensor(&planning, &name);
            assert_eq!(
                (m.sources.as_slice(), m.steps.is_empty()),
                ([source].as_slice(), true),
                "{name}"
            );
        }
    }

    /// The step adds 1 to a gain and refuses what is no finite F32 by the tensor's name; a tensor
    /// with no step has no mover.
    #[test]
    fn the_mover_adds_one_to_a_gain_and_refuses_what_is_not_a_finite_f32_by_name() {
        let checkpoint = Checkpoint::parse(&json(CONFIG)).unwrap();
        assert!(checkpoint.mover("g", &[]).is_none());
        let mover = checkpoint.mover("g", &[PlusOne]).unwrap();
        let f32s = |v: &[f32]| Normal {
            type_id: GgmlType::F32.as_u32(),
            dims: vec![v.len() as u64],
            bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            scale: vec![],
        };
        let mut n = f32s(&[0.5, -1.0, 0.0]);
        mover(&mut n).unwrap();
        assert_eq!(n.bytes, f32s(&[1.5, 0.0, 1.0]).bytes);
        let e = mover(&mut f32s(&[1.0, f32::NAN])).unwrap_err();
        assert!(e.contains("g: +1 of non-finite input"), "{e}");
    }

    /// The per-head norms no folder stores: the query's gain is `qk_scale_factor` and the key's is
    /// ones, 128 values a layer, for every layer.
    #[test]
    fn the_per_head_norms_are_constants_of_the_config() {
        let checkpoint = Checkpoint::parse(&json(CONFIG)).unwrap();
        let constants = checkpoint.constants().unwrap();
        assert_eq!(constants.len(), 2 * 52);
        for l in 0..52 {
            let q = &constants[&names::blk(l, names::ATTN_Q_NORM)];
            let k = &constants[&names::blk(l, names::ATTN_K_NORM)];
            assert_eq!(
                (q.dims.as_slice(), k.dims.as_slice()),
                ([128].as_slice(), [128].as_slice())
            );
            assert!(q.values.iter().all(|&v| v == 3.87_f32), "layer {l}");
            assert!(k.values.iter().all(|&v| v == 1.0), "layer {l}");
        }
    }

    /// A folder cut to four layers (`tools/fixture-cuts/glimmer-nvfp4.json`: three sliding layers
    /// and a full one, the embedding and the head, no vision tower) is the whole folder's first
    /// four layers and its globals: the quantization config still lists the other 48 layers'
    /// modules, which no tensor of the cut holds, and the plan reads them as nothing.
    #[test]
    fn a_four_layer_cut_plans_the_first_four_layers_whatever_the_quant_config_still_lists() {
        let config = cut_config(4);
        let checkpoint = Checkpoint::parse(&config).unwrap();
        let entries = folder_entries(4, false);
        assert_eq!(entries.len(), 4 * 31 + 7);
        let planning = planning(&checkpoint, &config, &entries).unwrap();
        assert!(
            planning.plan.refused.is_empty(),
            "{:?}",
            planning.plan.refused
        );
        assert!(planning.skipped.is_empty());
        let tensors = planning
            .planned
            .iter()
            .filter(|p| matches!(p.make, Make::Tensor(_)))
            .count();
        assert_eq!(tensors, 4 * 12 + 3);
        let constants = planning
            .planned
            .iter()
            .filter(|p| matches!(p.make, Make::Constant(_)))
            .count();
        assert_eq!(constants, 4 * 2);
    }

    /// Each value the map cannot serve, and each key it does not read, is refused by name. Mutant:
    /// a reader that takes the rope base of `rope_parameters` for every layer, or reads no
    /// `layer_types`.
    #[test]
    fn a_config_the_program_cannot_run_is_refused_by_name() {
        let cases: [(&str, Json, &str); 14] = [
            (
                "/text_config/num_key_value_heads",
                json!(5),
                "num_attention_heads",
            ),
            ("/text_config/head_dim", json!(127), "head_dim"),
            (
                "/text_config/layer_rope_theta/3",
                json!(500000.0),
                "layer_rope_theta",
            ),
            (
                "/text_config/layer_rope_theta/0",
                json!(10000.0),
                "layer_rope_theta",
            ),
            (
                "/text_config/layer_types/0",
                json!("chunked_attention"),
                "layer_types",
            ),
            (
                "/text_config/layer_types",
                json!(["sliding_attention"]),
                "layer_types",
            ),
            (
                "/text_config/rope_parameters/rope_type",
                json!("yarn"),
                "rope_type",
            ),
            (
                "/text_config/tie_word_embeddings",
                json!(true),
                "tie_word_embeddings",
            ),
            (
                "/text_config/hidden_activation",
                json!("gelu"),
                "hidden_activation",
            ),
            ("/text_config/attention_bias", json!(true), "attention_bias"),
            (
                "/text_config/partial_rotary_factor",
                json!(0.5),
                "partial_rotary_factor",
            ),
            (
                "/text_config/qk_scale_factor",
                Json::Null,
                "qk_scale_factor",
            ),
            (
                "/architectures",
                json!(["MuseGlimmerForCausalLM"]),
                "architectures",
            ),
            (
                "/text_config/model_type",
                json!("muse_spark_text"),
                "model_type",
            ),
        ];
        for (at, value, key) in cases {
            let mut config = json(CONFIG);
            // A key the config lacks is added, one it holds is replaced.
            let (parent, last) = at.rsplit_once('/').unwrap();
            match config.pointer_mut(parent).unwrap_or_else(|| panic!("{at}")) {
                Json::Object(o) => {
                    o.insert(last.to_string(), value);
                }
                Json::Array(a) => a[last.parse::<usize>().unwrap()] = value,
                other => panic!("{at}: {other}"),
            }
            let e = Checkpoint::parse(&config).unwrap_err().to_string();
            assert!(e.contains(key), "{at}: {e}");
        }
        let mut config = json(CONFIG);
        config["text_config"]
            .as_object_mut()
            .unwrap()
            .remove("layer_types");
        let e = Checkpoint::parse(&config).unwrap_err().to_string();
        assert!(e.contains("layer_types") && e.contains("missing"), "{e}");
    }

    /// A folder tensor the map does not read, a layer past the config's, a tensor of other dims,
    /// and one the folder lacks are each refused by the tensor's name. Mutant: a map that skips
    /// what it does not know.
    #[test]
    fn a_tensor_of_no_glimmer_layer_or_of_the_wrong_dims_is_refused_by_name() {
        let config = cut_config(4);
        let checkpoint = Checkpoint::parse(&config).unwrap();
        let base = folder_entries(4, false);
        let refused = |entries: Entries| match planning(&checkpoint, &config, &entries) {
            Ok(_) => panic!("planned"),
            Err(e) => e.to_string(),
        };
        let layer = |l: usize, rest: &str| format!("{LAYERS}{l}.{rest}");

        let mut entries = base.clone();
        let name = layer(0, "self_attn.q_norm.weight");
        entries.push((name.clone(), Dtype::Bf16, vec![128]));
        let e = refused(entries);
        assert!(
            e.contains(&name) && e.contains("not a Muse Glimmer tensor"),
            "{e}"
        );

        let mut entries = base.clone();
        let name = layer(4, "input_layernorm.weight");
        entries.push((name.clone(), Dtype::Bf16, vec![6656]));
        let e = refused(entries);
        assert!(e.contains(&name) && e.contains("layer 4 of 4"), "{e}");

        let mut entries = base.clone();
        let name = layer(1, "post_feedforward_layernorm.weight");
        entries.iter_mut().find(|(n, ..)| *n == name).unwrap().2 = vec![6655];
        let e = refused(entries);
        assert!(e.contains(&name) && e.contains("holds dims [6655]"), "{e}");

        let mut entries = base;
        let stem = layer(0, "self_attn.q_proj");
        entries.retain(|(n, ..)| !n.starts_with(&stem));
        let e = refused(entries);
        assert!(
            e.contains("blk.0.attn_q.weight") && e.contains("is missing"),
            "{e}"
        );
    }

    /// The module classes of the quantization config's class targets.
    #[test]
    fn module_classes_name_the_projections_the_embedding_and_the_head() {
        use ModuleClass::{Embedding, Linear};
        for (module, class) in [
            ("model.language_model.embed_tokens", Some(Embedding)),
            ("lm_head", Some(Linear)),
            (
                "model.language_model.layers.3.self_attn.gate_proj",
                Some(Linear),
            ),
            ("model.language_model.layers.51.mlp.down_proj", Some(Linear)),
            ("model.language_model.layers.3.input_layernorm", None),
            ("model.vision_tower.encoder.layers.0.mlp.fc1", None),
            ("model.language_model.layers.x.mlp.up_proj", None),
        ] {
            assert_eq!(module_class_of(module), class, "{module}");
        }
    }
}
