//! Every `ergo.*` key the description reads and the tensors the file is held to: the names every
//! layer's kind carries and their dims. A key the reference's loader requires is required here,
//! and a value this reader does not run is refused by the key's name. The authority is llama.cpp's
//! `src/models/ergo.cpp` (`load_arch_hparams`, `load_arch_tensors`).
//!
//! The facts no GGUF key states come from the architecture's description row
//! ([`crate::arch::rules`]): how a roped head pairs its values, that a layer ropes exactly where
//! it is windowed, and the router's divisor policy. One fact the row states and the reader settles
//! from the tensors is the spelling of the q, k and v projections ([`Qkv`]): the trunk carries one.
//!
//! The file states the gated residual folded (llama.cpp `conversion/ergo.py`, `modify_tensors`):
//! each sublayer's post norm carries `σ(w)` in its gain and its residual scale is the derived row.
//! A file spelling the checkpoint's own two tensors instead (`post_attention_residual.scale`
//! beside a gainless norm) is refused by the tensors it lacks, and by the names no role claims:
//! the reader derives neither row.

use gguf::{Split, Value};

use super::names;
use super::roles::{self, Kind};
use crate::arch::classify;
use crate::arch::hybrid::{layers_agree, no_nextn};
use crate::arch::rules::ArchRules;
use crate::arch::stems::SELECTION_BIAS;
use crate::arch::{
    check_kv, dims_agree, expert_counts, finite_positive, meta_bool, meta_usize, metadata, mul,
    n_vocab, one_expert_group, optional_usize, per_layer_bool, per_layer_count, plain_rope,
    positive, sigmoid_gating, unread_keys_of,
};
use crate::placement::PlacementError;

/// The period of the window pattern where the file carries none: llama.cpp's
/// `load_swa_pattern(ml, 4)` (`src/models/ergo.cpp:22`).
const PATTERN_PERIOD: usize = 4;

pub(super) struct Hparams {
    /// The description row of the file's own architecture string.
    pub(super) rules: &'static ArchRules,
    pub(super) arch: models::Arch,
    /// `block_count`: the trunk's layers (this reader reads no next-token layer).
    pub(super) layers: usize,
    pub(super) hidden: usize,
    pub(super) vocab: usize,
    pub(super) context: usize,
    /// `attention.layer_norm_rms_epsilon`: every norm's — the per-expert one takes
    /// `f_norm_rms_eps` too (`src/models/ergo.cpp:161`), the rest the layer norm's.
    pub(super) eps: f32,
    pub(super) heads: usize,
    pub(super) kv_heads: usize,
    pub(super) head: usize,
    /// `rope.dimension_count`, the whole head where the file carries none.
    pub(super) rope_dims: usize,
    pub(super) rope_base: f32,
    /// `attention.sliding_window`: the windowed layers' raw positions attended.
    pub(super) window: usize,
    /// Whether each layer is windowed (`attention.sliding_window_pattern`); a layer that is not
    /// attends every position and turns no value.
    pub(super) windowed: Vec<bool>,
    /// `leading_dense_block_count`: the layers before the first routed one.
    pub(super) dense_lead: usize,
    /// `feed_forward_length`: the dense block's values.
    pub(super) ff: usize,
    pub(super) experts: usize,
    pub(super) used: usize,
    /// `expert_feed_forward_length`, a value a layer.
    pub(super) expert_ff: Vec<usize>,
    /// `expert_shared_feed_forward_length`.
    pub(super) shared_ff: usize,
    /// `expert_weights_norm`.
    pub(super) norm: bool,
    /// `expert_weights_scale`.
    pub(super) scale: f32,
    /// How every layer spells its q, k and v projections.
    pub(super) qkv: names::Qkv,
    /// The keys this read took a default for: the key, the value, the line.
    pub(super) defaults: Vec<String>,
}

/// Every `ergo.` key [`Hparams::read`] reads, by suffix (the optional ones among them too).
const READ: &[&str] = &[
    "block_count",
    "context_length",
    "embedding_length",
    "feed_forward_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "leading_dense_block_count",
    "expert_count",
    "expert_used_count",
    "expert_feed_forward_length",
    "expert_shared_count",
    "expert_shared_feed_forward_length",
    "expert_group_count",
    "expert_group_used_count",
    "expert_gating_func",
    "expert_weights_norm",
    "expert_weights_scale",
    "nextn_predict_layers",
];

/// The architecture keys and `general.sampling.*` keys of `split` that [`Hparams::read`] does not
/// read: listed for the meta gate to pin, not refused.
#[must_use]
pub fn unread_keys(split: &Split) -> Vec<String> {
    unread_keys_of(split, READ)
}

impl Hparams {
    /// Every value from `split`'s headers; a missing required key, a value this reader does not
    /// run, a layer pattern the tensors contradict, a layer whose tensors disagree with its kind or
    /// the keys, or a trunk spelling its q, k and v projections two ways is an error naming the
    /// key or the tensor.
    pub(super) fn read(split: &Split) -> Result<Hparams, PlacementError> {
        let rules = crate::arch::rules_of(split)?;
        let mut defaults = Vec::new();
        // This common read checks the layer bound before expanding any scalar.
        let layers = positive(split, "block_count")?;
        no_nextn(split)?;
        let hidden = positive(split, "embedding_length")?;
        let context = positive(split, "context_length")?;
        let vocab = n_vocab(split)?;
        if vocab == 0 {
            return Err(metadata(split, "vocab_size", "is 0"));
        }
        let eps = finite_positive(split, "attention.layer_norm_rms_epsilon")?;
        let heads = positive(split, "attention.head_count")?;
        let head = positive(split, "attention.key_length")?;
        mul(split, "attention.key_length", heads, head)?;
        let value = positive(split, "attention.value_length")?;
        // src/models/ergo.cpp:83: the head the graph builds with is the value head's width,
        // which it asserts equals the key head's.
        if value != head {
            return Err(metadata(
                split,
                "attention.value_length",
                format!("is {value}, not key_length {head}"),
            ));
        }
        let kv_heads = positive(split, "attention.head_count_kv")?;
        check_kv(split, heads, 0, kv_heads)?;
        mul(split, "attention.key_length", kv_heads, head)?;
        // src/llama-model.cpp:1754-1757: n_rot is the key head's width where the file carries no
        // dimension count.
        let rope_dims = match optional_usize(split, "rope.dimension_count")? {
            None => {
                defaults.push(
                    "rope.dimension_count = attention.key_length (llama.cpp src/llama-model.cpp:1754-1756: n_rot_full is n_embd_head_k_full where the key is absent)"
                        .to_string(),
                );
                head
            }
            Some(dims) => dims,
        };
        if rope_dims == 0 || rope_dims > head || !rope_dims.is_multiple_of(2) {
            return Err(metadata(
                split,
                "rope.dimension_count",
                format!(
                    "is {rope_dims}; the NORM pairs turn an even count of the head's {head} values"
                ),
            ));
        }
        plain_rope(split)?;
        let rope_base = finite_positive(split, "rope.freq_base")?;
        let window = positive(split, "attention.sliding_window")?;
        let windowed = windowed(split, layers, &mut defaults)?;
        let dense_lead = meta_usize(split, "leading_dense_block_count")?;
        // src/models/ergo.cpp:16-18.
        if dense_lead > layers {
            return Err(metadata(
                split,
                "leading_dense_block_count",
                format!("is {dense_lead}, above the trunk's {layers} layers"),
            ));
        }
        let ff = meta_usize(split, "feed_forward_length")?;
        let expert_ff = per_layer_count(split, "expert_feed_forward_length", layers)?;
        let (experts, used) = expert_counts(split)?;
        one_expert_group(split, "the sigmoid router")?;
        // src/models/ergo.cpp:164-173: the graph builds one shared expert, whatever the count.
        let shared_count = meta_usize(split, "expert_shared_count")?;
        if shared_count != 1 {
            return Err(metadata(
                split,
                "expert_shared_count",
                format!(
                    "is {shared_count}; the reference's graph builds one shared expert, and this \
                     reader describes one"
                ),
            ));
        }
        let shared_ff = positive(split, "expert_shared_feed_forward_length")?;
        let norm = meta_bool(split, "expert_weights_norm")?;
        sigmoid_gating(
            split,
            Some("llama.cpp src/models/ergo.cpp:12-14: the gating NONE reads as SIGMOID"),
            &mut defaults,
        )?;
        if let Some(eps) = split.value(&split.arch_key("expert_weights_norm_eps")) {
            // A file that carries it names another divisor; the reference's guard is the fixed
            // 1e-20 (transformers modeling_ergo.py:392), which the row's divisor states.
            return Err(metadata(
                split,
                "expert_weights_norm_eps",
                format!(
                    "is {eps:?}; the reference divides the kept scores by their sum plus 1e-20, \
                     and this reader reads no other guard"
                ),
            ));
        }
        let scale = finite_positive(split, "expert_weights_scale")?;
        let qkv = roles::qkv_over(split, layers)?;
        let hp = Hparams {
            rules,
            arch: rules.arch,
            layers,
            hidden,
            vocab,
            context,
            eps,
            heads,
            kv_heads,
            head,
            rope_dims,
            rope_base,
            window,
            windowed,
            dense_lead,
            ff,
            experts,
            used,
            expert_ff,
            shared_ff,
            norm,
            scale,
            qkv,
            defaults,
        };
        hp.check(split)?;
        Ok(hp)
    }

    /// Layer `l`'s feed-forward side by `leading_dense_block_count`.
    pub(super) fn kind(&self, l: usize) -> Kind {
        if l < self.dense_lead {
            Kind::Dense
        } else {
            Kind::Routed
        }
    }

    /// The checks over the whole file: each layer's width above 0 by its kind, each layer's tensors
    /// its kind's own, the stem set whole, the dims the keys give, and the types the
    /// architecture's table reads.
    fn check(&self, split: &Split) -> Result<(), PlacementError> {
        for l in 0..self.layers {
            let (key, width, side) = match self.kind(l) {
                Kind::Dense => ("feed_forward_length", self.ff, "dense"),
                Kind::Routed => ("expert_feed_forward_length", self.expert_ff[l], "routed"),
            };
            if width == 0 {
                return Err(metadata(
                    split,
                    key,
                    format!("is 0 at the {side} layer {l}"),
                ));
            }
            self.kind_agrees(split, l)?;
        }
        let kinds: Vec<Kind> = (0..self.layers).map(|l| self.kind(l)).collect();
        layers_agree(
            split,
            &kinds,
            |k| roles::groups(k, self.qkv),
            &[Kind::Dense, Kind::Routed],
        )?;
        dims_agree(
            split,
            self.hidden,
            self.vocab,
            (0..self.layers).map(|l| self.dims(l)),
        )?;
        types_agree(split, self.layers)
    }

    /// Layer `l`'s tensors are its kind's own and none of the other's: a layer carrying the other
    /// side's stems and none of its own is refused by the key that makes it the kind it is. (The
    /// stem-set check that follows names a partially missing or a misplaced stem.)
    fn kind_agrees(&self, split: &Split, l: usize) -> Result<(), PlacementError> {
        let said = self.kind(l);
        let other = match said {
            Kind::Dense => Kind::Routed,
            Kind::Routed => Kind::Dense,
        };
        let has = |stem: &str| split.find(&format!("blk.{l}.{stem}")).is_some();
        let present = |kind: Kind| -> Vec<&'static str> {
            roles::side(kind)
                .iter()
                .filter(|s| has(s.name))
                .map(|s| s.name)
                .collect()
        };
        let (own, theirs) = (present(said), present(other));
        if own.is_empty() && !theirs.is_empty() {
            return Err(metadata(
                split,
                "leading_dense_block_count",
                format!(
                    "is {}, which makes layer {l} a {} layer, and its tensors make it a {} one ({}; \
                     it carries none of {})",
                    self.dense_lead,
                    said.what(),
                    other.what(),
                    theirs.join(", "),
                    said.lacks()
                ),
            ));
        }
        Ok(())
    }

    /// The dims the keys give each tensor of layer `l`, ggml order
    /// ([`crate::arch::dims_agree`]): the fused stack `[hidden, q + k + v]` rows where the trunk
    /// spells its projections fused.
    pub(super) fn dims(&self, l: usize) -> Vec<(&'static str, Vec<u64>)> {
        let (e, d) = (self.hidden as u64, self.head as u64);
        let (q, kv) = (
            self.heads as u64 * self.head as u64,
            self.kv_heads as u64 * self.head as u64,
        );
        let mut out = vec![
            ("attn_norm.weight", vec![e]),
            ("attn_q_norm.weight", vec![d]),
            ("attn_k_norm.weight", vec![d]),
            ("attn_output.weight", vec![q, e]),
            (names::POST_ATTENTION_NORM, vec![e]),
            (names::ATTENTION_RESID_SCALE, vec![e]),
            ("ffn_norm.weight", vec![e]),
            (names::POST_FFW_NORM, vec![e]),
            (names::FFN_RESID_SCALE, vec![e]),
        ];
        match self.qkv {
            names::Qkv::Fused => out.push((names::ATTENTION_QKV, vec![e, q + 2 * kv])),
            names::Qkv::Split => out.extend([
                ("attn_q.weight", vec![e, q]),
                ("attn_k.weight", vec![e, kv]),
                ("attn_v.weight", vec![e, kv]),
            ]),
        }
        match self.kind(l) {
            Kind::Dense => {
                let ff = self.ff as u64;
                out.extend([
                    ("ffn_up.weight", vec![e, ff]),
                    ("ffn_down.weight", vec![ff, e]),
                ]);
            }
            Kind::Routed => {
                let (ff, experts, shared) = (
                    self.expert_ff[l] as u64,
                    self.experts as u64,
                    self.shared_ff as u64,
                );
                out.extend([
                    ("ffn_gate_inp.weight", vec![e, experts]),
                    (SELECTION_BIAS, vec![experts]),
                    ("ffn_up_exps.weight", vec![e, ff, experts]),
                    ("ffn_down_exps.weight", vec![ff, e, experts]),
                    (names::FFN_POST_EXP_NORM, vec![e, experts]),
                    ("ffn_up_shexp.weight", vec![e, shared]),
                    ("ffn_down_shexp.weight", vec![shared, e]),
                    (names::FFN_POST_SHEXP_NORM, vec![e]),
                ]);
            }
        }
        out
    }
}

/// Whether each layer is windowed: `attention.sliding_window_pattern` as the array the converter
/// writes (one bool a layer: `conversion/ergo.py`, `set_gguf_parameters`), else the period a
/// scalar gives, else the loader's own period recorded in `defaults` (`load_swa_pattern`, llama.cpp
/// `src/llama-model.cpp:4269-4276`); a scalar period expands by `set_swa_pattern`
/// (`src/llama-hparams.cpp:8-19`). An array of another length or of non-bool items is refused by
/// name.
fn windowed(
    split: &Split,
    layers: usize,
    defaults: &mut Vec<String>,
) -> Result<Vec<bool>, PlacementError> {
    const KEY: &str = "attention.sliding_window_pattern";
    match split.value(&split.arch_key(KEY)) {
        None => {
            defaults.push(format!(
                "{KEY} = every fourth layer full attention (llama.cpp src/models/ergo.cpp:22: load_swa_pattern(ml, 4))"
            ));
            Ok((0..layers)
                .map(|l| period_windowed(PATTERN_PERIOD, l))
                .collect())
        }
        Some(Value::Array(_)) => per_layer_bool(split, KEY, layers),
        Some(_) => {
            let period = meta_usize(split, KEY)?;
            Ok((0..layers).map(|l| period_windowed(period, l)).collect())
        }
    }
}

/// Whether layer `l` is windowed under a pattern of period `period` (llama.cpp's
/// `set_swa_pattern` with `dense_first` false, `src/llama-hparams.cpp:8-19`): every layer at 0,
/// else each layer before a period's last, the last of every period attending every position.
fn period_windowed(period: usize, l: usize) -> bool {
    period == 0 || l % period < period - 1
}

/// Every tensor of `split` is held in a type the file's own architecture reads its stem in
/// (`gguf::arch::allowed_types`: the architecture's stem table where `crates/gguf` carries one),
/// refused as that architecture's reader ([`classify::types_agree`]). An architecture whose table
/// is not in the tree carries none, and every type is then the classifier's to judge.
fn types_agree(split: &Split, blocks: usize) -> Result<(), PlacementError> {
    let Some(arch) = split.architecture() else {
        return Ok(());
    };
    classify::types_agree(split, blocks, arch, |stem| {
        gguf::arch::allowed_types(arch, stem)
    })
}

#[cfg(test)]
pub(in crate::arch::ergo) mod tests {
    use super::{Hparams, READ, period_windowed, unread_keys};
    use crate::arch::classify::block_stem;
    use crate::arch::ergo::names::Qkv;
    use crate::arch::ergo::spec;
    use crate::arch::synthetic::{Ty, V, header_typed};
    use crate::placement::PlacementError;
    use gguf::GgmlType;

    /// A four-layer file's keys with `edit` applied: three windowed layers at 16 and one full, the
    /// first layer dense (64 wide), 8 experts of 32 at the top 2 beside a shared expert of 16,
    /// hidden 32, 4 query heads over 2 key heads of 8.
    pub(in crate::arch::ergo) fn keys_with(
        edit: impl FnOnce(&mut Vec<(&'static str, V)>),
    ) -> Vec<(&'static str, V)> {
        let mut kv = vec![
            ("block_count", V::U32(4)),
            ("context_length", V::U32(4096)),
            ("embedding_length", V::U32(32)),
            ("feed_forward_length", V::U32(64)),
            ("attention.head_count", V::U32(4)),
            ("attention.head_count_kv", V::U32(2)),
            ("attention.key_length", V::U32(8)),
            ("attention.value_length", V::U32(8)),
            ("attention.layer_norm_rms_epsilon", V::F32(1e-12)),
            ("rope.freq_base", V::F32(1e6)),
            ("attention.sliding_window", V::U32(16)),
            (
                "attention.sliding_window_pattern",
                V::Bools(vec![true, true, true, false]),
            ),
            ("leading_dense_block_count", V::U32(1)),
            ("expert_count", V::U32(8)),
            ("expert_used_count", V::U32(2)),
            ("expert_feed_forward_length", V::U32(32)),
            ("expert_shared_count", V::U32(1)),
            ("expert_shared_feed_forward_length", V::U32(16)),
            ("expert_gating_func", V::U32(2)),
            ("expert_weights_norm", V::Bool(true)),
            ("expert_weights_scale", V::F32(2.828_427)),
        ];
        edit(&mut kv);
        kv
    }

    pub(in crate::arch::ergo) fn keys() -> Vec<(&'static str, V)> {
        keys_with(|_| {})
    }

    /// [`keys`] without `key`.
    pub(in crate::arch::ergo) fn keys_without(key: &'static str) -> Vec<(&'static str, V)> {
        keys_with(|kv| kv.retain(|(k, _)| *k != key))
    }

    /// [`keys`] with `key` at `value` in place of its own.
    pub(in crate::arch::ergo) fn keys_at(key: &'static str, value: V) -> Vec<(&'static str, V)> {
        keys_with(|kv| {
            kv.retain(|(k, _)| *k != key);
            kv.push((key, value));
        })
    }

    /// A stem with its dims; a trailing 0 is no dim (the vector rows are spelled alike).
    pub(in crate::arch::ergo) type Stem = (&'static str, [u64; 3]);

    pub(in crate::arch::ergo) const COMMON: &[Stem] = &[
        ("attn_norm.weight", [32, 0, 0]),
        ("attn_q_norm.weight", [8, 0, 0]),
        ("attn_k_norm.weight", [8, 0, 0]),
        ("attn_output.weight", [32, 32, 0]),
        ("post_attention_norm.weight", [32, 0, 0]),
        ("attn_resid_scale.weight", [32, 0, 0]),
        ("ffn_norm.weight", [32, 0, 0]),
        ("post_ffw_norm.weight", [32, 0, 0]),
        ("ffn_resid_scale.weight", [32, 0, 0]),
    ];
    pub(in crate::arch::ergo) const FUSED: &[Stem] = &[("attn_qkv.weight", [32, 64, 0])];
    pub(in crate::arch::ergo) const SPLIT: &[Stem] = &[
        ("attn_q.weight", [32, 32, 0]),
        ("attn_k.weight", [32, 16, 0]),
        ("attn_v.weight", [32, 16, 0]),
    ];
    pub(in crate::arch::ergo) const DENSE: &[Stem] = &[
        ("ffn_up.weight", [32, 64, 0]),
        ("ffn_down.weight", [64, 32, 0]),
    ];
    pub(in crate::arch::ergo) const ROUTED: &[Stem] = &[
        ("ffn_gate_inp.weight", [32, 8, 0]),
        ("exp_probs_b.bias", [8, 0, 0]),
        ("ffn_up_exps.weight", [32, 32, 8]),
        ("ffn_down_exps.weight", [32, 32, 8]),
        ("ffn_post_exp_norm.weight", [32, 8, 0]),
        ("ffn_up_shexp.weight", [32, 16, 0]),
        ("ffn_down_shexp.weight", [16, 32, 0]),
        ("ffn_post_shexp_norm.weight", [32, 0, 0]),
    ];

    pub(in crate::arch::ergo) fn dims_of(d: &[u64; 3]) -> Vec<u64> {
        d.iter().copied().filter(|x| *x != 0).collect()
    }

    /// One layer's tensors of `stems` on the block `prefix` names (`blk.0.`).
    pub(in crate::arch::ergo) fn layer_tensors(
        prefix: &str,
        stems: &[Stem],
    ) -> Vec<(String, Vec<u64>)> {
        stems
            .iter()
            .map(|(s, d)| (format!("{prefix}{s}"), dims_of(d)))
            .collect()
    }

    /// The four layers' tensors by hand — the statement the reader's dims are held to, not the
    /// reader's own table: hidden 32 (4 query heads of 8 over 2 key heads, the fused stack
    /// 32 + 16 + 16 rows), layer 0 the dense block, the rest routed, the projections spelled
    /// `qkv`.
    pub(in crate::arch::ergo) fn tensors(qkv: Qkv) -> Vec<(String, Vec<u64>)> {
        let projections = match qkv {
            Qkv::Fused => FUSED,
            Qkv::Split => SPLIT,
        };
        let mut out: Vec<(String, Vec<u64>)> = vec![
            ("token_embd.weight".to_string(), vec![32, 2]),
            ("output_norm.weight".to_string(), vec![32]),
            ("output.weight".to_string(), vec![32, 2]),
        ];
        for l in 0..4 {
            let side = if l == 0 { DENSE } else { ROUTED };
            out.extend(layer_tensors(&format!("blk.{l}."), COMMON));
            out.extend(layer_tensors(&format!("blk.{l}."), projections));
            out.extend(layer_tensors(&format!("blk.{l}."), side));
        }
        out
    }

    /// `tensors` each in the first type the file's own table (`gguf::arch::ergo`) lists for its
    /// stem, BF16 before Q8_0 where both are listed (the checkpoint's own matrices): the
    /// matrices BF16, the vectors F32, the routed stacks MXFP4. A stem the table lacks (the split
    /// spelling of the projections, an unfolded gate, a tensor no Ergo file holds) is F32.
    pub(in crate::arch::ergo) fn typed(
        tensors: &[(String, Vec<u64>)],
    ) -> Vec<(String, Vec<u64>, Ty)> {
        tensors
            .iter()
            .map(|(name, dims)| {
                let stem = block_stem(name, usize::MAX).map_or(name.as_str(), |(_, stem)| stem);
                let ty = match gguf::arch::ergo::allowed_types(stem) {
                    Some(types) if types.contains(&GgmlType::BF16) => Ty::Bf16,
                    Some([GgmlType::MXFP4, ..]) => Ty::Mxfp4,
                    Some(&[GgmlType::Q8_0, ..]) => Ty::Q8_0,
                    _ => Ty::F32,
                };
                (name.clone(), dims.clone(), ty)
            })
            .collect()
    }

    /// [`Hparams::read`] of a header of `kv` and `tensors`; its value, or its error. The file is
    /// removed.
    fn read_of(
        tag: &str,
        kv: &[(&str, V)],
        tensors: &[(String, Vec<u64>)],
    ) -> Result<Hparams, PlacementError> {
        read_typed_of(tag, kv, &typed(tensors))
    }

    /// [`read_of`] over tensors with their types given.
    fn read_typed_of(
        tag: &str,
        kv: &[(&str, V)],
        tensors: &[(String, Vec<u64>, Ty)],
    ) -> Result<Hparams, PlacementError> {
        let path = header_typed(tag, "ergo", kv, &[], tensors);
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let got = Hparams::read(&split);
        let unread = unread_keys(&split);
        drop(split);
        let _ = std::fs::remove_file(&path);
        got.inspect(|_| assert_eq!(unread, Vec::<String>::new(), "every key is read"))
    }

    /// [`spec::read`] of a header of `kv` and `tensors`, its error as text. The file is removed.
    fn spec_text(
        tag: &str,
        kv: &[(&str, V)],
        tensors: &[(String, Vec<u64>)],
    ) -> Result<String, String> {
        spec_typed_text(tag, kv, &typed(tensors))
    }

    /// [`spec_text`] over tensors with their types given.
    fn spec_typed_text(
        tag: &str,
        kv: &[(&str, V)],
        tensors: &[(String, Vec<u64>, Ty)],
    ) -> Result<String, String> {
        let path = header_typed(tag, "ergo", kv, &[], tensors);
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let got = spec::read(&split)
            .map(|read| format!("{:?}", read.spec))
            .map_err(|e| e.to_string());
        drop(split);
        let _ = std::fs::remove_file(&path);
        got
    }

    /// The read names the key and its detail holds `part`.
    fn refused<T>(got: Result<T, PlacementError>, key: &str, part: &str) {
        match got {
            Ok(_) => panic!("{key}: read clean where {part:?} was refused"),
            Err(PlacementError::Metadata { key: k, detail }) => {
                assert_eq!(k, key, "{detail}");
                assert!(detail.contains(part), "{key}: {detail:?} lacks {part:?}");
            }
            Err(other) => panic!("{key}: {other}"),
        }
    }

    /// The read names the tensor and its detail holds `part`.
    fn tensor_refused<T>(got: Result<T, PlacementError>, name: &str, part: &str) {
        match got {
            Ok(_) => panic!("{name}: read clean where {part:?} was refused"),
            Err(PlacementError::Tensor { name: n, detail }) => {
                assert_eq!(n, name, "{detail}");
                assert!(detail.contains(part), "{name}: {detail:?} lacks {part:?}");
            }
            Err(other) => panic!("{name}: {other}"),
        }
    }

    const ROPE_DIMS: &str = "rope.dimension_count = attention.key_length (llama.cpp src/llama-model.cpp:1754-1756: n_rot_full is n_embd_head_k_full where the key is absent)";

    /// Every key of the small file reads into the description: the widths, the window and its
    /// pattern (three windowed layers, the fourth full), the dense lead, the router's, and either
    /// spelling of the projections over the trunk. The one default is the rope's dimension count,
    /// the key head's width. Mutants: a key read into another field; the pattern shifted a layer.
    #[test]
    fn the_keys_read_into_the_description() {
        for qkv in [Qkv::Split, Qkv::Fused] {
            let hp = read_of("ergo-keys", &keys(), &tensors(qkv)).expect("the small file reads");
            assert_eq!(
                (hp.layers, hp.hidden, hp.vocab, hp.context),
                (4, 32, 2, 4096)
            );
            assert_eq!((hp.heads, hp.kv_heads, hp.head), (4, 2, 8));
            assert_eq!((hp.rope_dims, hp.rope_base), (8, 1e6));
            assert_eq!((hp.window, hp.dense_lead, hp.ff), (16, 1, 64));
            assert_eq!(hp.windowed, [true, true, true, false]);
            assert_eq!((hp.experts, hp.used, hp.shared_ff), (8, 2, 16));
            assert_eq!(hp.expert_ff, [32; 4]);
            assert!(hp.norm);
            assert_eq!(hp.scale, 2.828_427);
            assert_eq!(hp.qkv, qkv);
            assert_eq!(hp.arch, models::Arch::Ergo);
            assert_eq!(hp.defaults, [ROPE_DIMS]);
        }
        // The absent gating key is the loader's sigmoid, the absent pattern its period: both
        // recorded with their lines.
        let kv = keys_with(|kv| {
            kv.retain(|(k, _)| {
                !matches!(
                    *k,
                    "expert_gating_func" | "attention.sliding_window_pattern"
                )
            })
        });
        let hp = read_of("ergo-defaults", &kv, &tensors(Qkv::Split)).expect("the defaults read");
        assert_eq!(hp.windowed, [true, true, true, false]);
        assert_eq!(hp.defaults.len(), 3, "{:?}", hp.defaults);
        assert_eq!(hp.defaults[0], ROPE_DIMS);
        assert!(
            hp.defaults[1].starts_with("attention.sliding_window_pattern = "),
            "{}",
            hp.defaults[1]
        );
        assert!(
            hp.defaults[2].starts_with("expert_gating_func = sigmoid ("),
            "{}",
            hp.defaults[2]
        );
        // A count a layer: the routed width read as an array (the last layer's differs).
        let kv = keys_at("expert_feed_forward_length", V::I32s(vec![32, 32, 32, 64]));
        let mut ts = tensors(Qkv::Split);
        for (name, dims) in &mut ts {
            if name.starts_with("blk.3.") && (name.contains("_exps")) {
                if name.contains("ffn_down_exps") {
                    *dims = vec![64, 32, 8];
                } else {
                    *dims = vec![32, 64, 8];
                }
            }
        }
        let hp = read_of("ergo-keys-arr", &kv, &ts).expect("an array reads");
        assert_eq!(hp.expert_ff, [32, 32, 32, 64]);
    }

    /// A required key absent is refused by the key's own name, every one.
    #[test]
    fn a_required_key_absent_is_refused_by_name() {
        for key in [
            "block_count",
            "context_length",
            "embedding_length",
            "feed_forward_length",
            "attention.head_count",
            "attention.head_count_kv",
            "attention.key_length",
            "attention.value_length",
            "attention.layer_norm_rms_epsilon",
            "rope.freq_base",
            "attention.sliding_window",
            "leading_dense_block_count",
            "expert_count",
            "expert_used_count",
            "expert_feed_forward_length",
            "expert_shared_count",
            "expert_shared_feed_forward_length",
            "expert_weights_norm",
            "expert_weights_scale",
        ] {
            refused(
                read_of("ergo-absent", &keys_without(key), &tensors(Qkv::Split)),
                &format!("ergo.{key}"),
                "absent",
            );
        }
        for optional in [
            "rope.dimension_count",
            "expert_gating_func",
            "attention.sliding_window_pattern",
            "expert_group_count",
            "nextn_predict_layers",
        ] {
            assert!(READ.contains(&optional), "{optional}: read but not listed");
        }
        refused(
            read_of(
                "ergo-nextn",
                &keys_at("nextn_predict_layers", V::U32(1)),
                &tensors(Qkv::Split),
            ),
            "ergo.nextn_predict_layers",
            "runs no next-token layer",
        );
        refused(
            read_of(
                "ergo-groups",
                &keys_at("expert_group_count", V::U32(2)),
                &tensors(Qkv::Split),
            ),
            "ergo.expert_group_count",
            "takes one group",
        );
    }

    /// A wrong layer pattern is refused by name: a pattern of another length, one with an item
    /// that is no bool, a dense lead the tensors contradict either way, and one above the trunk.
    /// The scalar period spelling reads as the loader expands it.
    #[test]
    fn a_wrong_layer_pattern_is_refused_by_name() {
        const PATTERN: &str = "attention.sliding_window_pattern";
        const LEAD: &str = "leading_dense_block_count";
        refused(
            read_of(
                "ergo-pattern-short",
                &keys_at(PATTERN, V::Bools(vec![true, true, false])),
                &tensors(Qkv::Split),
            ),
            "ergo.attention.sliding_window_pattern",
            "has 3 values for 4 layers",
        );
        refused(
            read_of(
                "ergo-pattern-ints",
                &keys_at(PATTERN, V::I32s(vec![1, 1, 1, 0])),
                &tensors(Qkv::Split),
            ),
            "ergo.attention.sliding_window_pattern",
            "has no bool at layer 0",
        );
        // Every layer a dense block, the key still saying layer 1 routes.
        let mut all_dense = tensors(Qkv::Split);
        all_dense.retain(|(n, _)| {
            !(n.starts_with("blk.1.") || n.starts_with("blk.2.") || n.starts_with("blk.3."))
        });
        for l in 1..4 {
            all_dense.extend(layer_tensors(&format!("blk.{l}."), DENSE));
        }
        refused(
            read_of("ergo-pattern-dense", &keys(), &all_dense),
            &format!("ergo.{LEAD}"),
            "is 1, which makes layer 1 a routed layer, and its tensors make it a dense one (ffn_up.weight, ffn_down.weight; it carries none of the routed block's stems)",
        );
        // The first layer routed while the key makes it the dense block.
        refused(
            read_of(
                "ergo-pattern-lead0",
                &keys_at(LEAD, V::U32(0)),
                &tensors(Qkv::Split),
            ),
            &format!("ergo.{LEAD}"),
            "is 0, which makes layer 0 a routed layer, and its tensors make it a dense one (ffn_up.weight, ffn_down.weight",
        );
        refused(
            read_of(
                "ergo-pattern-lead-high",
                &keys_at(LEAD, V::U32(5)),
                &tensors(Qkv::Split),
            ),
            &format!("ergo.{LEAD}"),
            "is 5, above the trunk's 4 layers",
        );
        let at = |tag: &str, period: u32| {
            read_of(tag, &keys_at(PATTERN, V::U32(period)), &tensors(Qkv::Split))
                .expect("a scalar period reads")
                .windowed
        };
        assert_eq!(at("ergo-period-4", 4), [true, true, true, false]);
        assert_eq!(at("ergo-period-2", 2), [true, false, true, false]);
        assert!((0..8).all(|l| period_windowed(0, l)));
        assert!(!period_windowed(4, 3) && period_windowed(4, 2));
    }

    /// The projections' spelling: the three tensors and the fused stack each read over the trunk;
    /// a layer carrying both, a trunk mixing the two, a trunk carrying neither and a layer one of
    /// the three short are refused by name. Mutants: `qkv_of` taking the stack wherever one of the
    /// three is present; `qkv_over` keeping the first layer's spelling without comparing the rest.
    #[test]
    fn the_projections_have_one_spelling_over_the_trunk() {
        assert_eq!(
            read_of("ergo-qkv-split", &keys(), &tensors(Qkv::Split))
                .expect("split")
                .qkv,
            Qkv::Split
        );
        assert_eq!(
            read_of("ergo-qkv-fused", &keys(), &tensors(Qkv::Fused))
                .expect("fused")
                .qkv,
            Qkv::Fused
        );
        // Layer 2 carries the stack beside its three tensors.
        let mut both = tensors(Qkv::Split);
        both.extend(layer_tensors("blk.2.", FUSED));
        tensor_refused(
            read_of("ergo-qkv-both", &keys(), &both),
            "blk.2.attn_q.weight",
            "is in the file beside blk.2.attn_qkv.weight",
        );
        // Layer 3 alone is fused: the trunk mixes the spellings.
        let mut mixed = tensors(Qkv::Split);
        mixed.retain(|(n, _)| {
            !["blk.3.attn_q.", "blk.3.attn_k.", "blk.3.attn_v."]
                .iter()
                .any(|p| n.starts_with(p))
        });
        mixed.extend(layer_tensors("blk.3.", FUSED));
        tensor_refused(
            read_of("ergo-qkv-mixed", &keys(), &mixed),
            "blk.3.attn_qkv.weight",
            "layer 0 spells its q, k and v projections split",
        );
        // No projection on any layer.
        let mut none = tensors(Qkv::Split);
        none.retain(|(n, _)| {
            ![".attn_q.", ".attn_k.", ".attn_v."]
                .iter()
                .any(|p| n.contains(p))
        });
        tensor_refused(
            read_of("ergo-qkv-none", &keys(), &none),
            "blk.0.attn_qkv.weight",
            "nor are the three tensors of any of the 4 layers",
        );
        // One of the three missing on layer 1: the stem-set check names it.
        let mut short = tensors(Qkv::Split);
        short.retain(|(n, _)| n != "blk.1.attn_v.weight");
        tensor_refused(
            read_of("ergo-qkv-short", &keys(), &short),
            "blk.1.attn_v.weight",
            "is not in the file",
        );
    }

    /// A file spelling the checkpoint's residual gate unfolded is refused by name: one with the
    /// raw names alone by the folded rows it lacks (both stems of every layer listed), and one
    /// carrying a raw name beside the folded rows by the name no role claims. The reader derives
    /// neither row. Mutant: the role table claiming `post_attention_residual.scale`.
    #[test]
    fn an_unfolded_residual_gate_is_refused_by_name() {
        const FOLDED: [&str; 2] = [".attn_resid_scale.weight", ".ffn_resid_scale.weight"];
        let raw: Vec<(String, Vec<u64>)> = (0..4)
            .map(|l| (format!("blk.{l}.post_attention_residual.scale"), vec![32]))
            .collect();
        let mut alone = tensors(Qkv::Split);
        alone.retain(|(n, _)| !FOLDED.iter().any(|s| n.contains(s)));
        alone.extend(raw.iter().cloned());
        let text =
            spec_text("ergo-unfolded", &keys(), &alone).expect_err("the unfolded gate is refused");
        for part in [
            "tensor blk.0.attn_resid_scale.weight: is not in the file (8 tensor(s) the layers need are missing:",
            "blk.0.ffn_resid_scale.weight",
            "blk.3.ffn_resid_scale.weight",
        ] {
            assert!(text.contains(part), "{text:?} lacks {part:?}");
        }
        let mut beside = tensors(Qkv::Split);
        beside.push(raw[0].clone());
        let text =
            spec_text("ergo-unfolded-raw", &keys(), &beside).expect_err("the raw name has no role");
        assert!(
            text.contains("1 tensors have no role: blk.0.post_attention_residual.scale"),
            "{text:?}"
        );
    }

    /// A value this reader does not run is refused by its key's name, and a tensor of other dims
    /// than the keys give by its name.
    #[test]
    fn a_value_this_reader_does_not_run_is_refused_by_name() {
        for (key, value, part) in [
            ("attention.value_length", V::U32(4), "not key_length 8"),
            ("expert_shared_count", V::U32(2), "builds one shared expert"),
            (
                "expert_weights_scale",
                V::F32(0.0),
                "not a finite positive value",
            ),
            (
                "expert_gating_func",
                V::U32(1),
                "this reader reads the sigmoid router (2)",
            ),
            ("rope.dimension_count", V::U32(7), "an even count"),
            ("attention.head_count_kv", V::U32(3), "for 4 query heads"),
            (
                "feed_forward_length",
                V::U32(0),
                "is 0 at the dense layer 0",
            ),
            (
                "expert_feed_forward_length",
                V::U32(0),
                "is 0 at the routed layer 1",
            ),
            (
                "rope.scaling.type",
                V::Str("yarn"),
                "this chain runs the plain rope, no scaling",
            ),
        ] {
            refused(
                read_of("ergo-value", &keys_at(key, value), &tensors(Qkv::Split)),
                &format!("ergo.{key}"),
                part,
            );
        }
        let kv = keys_with(|kv| kv.push(("expert_weights_norm_eps", V::F32(1e-6))));
        refused(
            read_of("ergo-norm-eps", &kv, &tensors(Qkv::Split)),
            "ergo.expert_weights_norm_eps",
            "their sum plus 1e-20",
        );
        let mut off = tensors(Qkv::Fused);
        off.retain(|(n, _)| n != "blk.0.attn_qkv.weight");
        off.push(("blk.0.attn_qkv.weight".to_string(), vec![32, 32]));
        tensor_refused(
            read_of("ergo-dims", &keys(), &off),
            "blk.0.attn_qkv.weight",
            "has other dims than the keys give the tensor",
        );
        let mut extra = tensors(Qkv::Split);
        extra.push(("blk.0.attn_gate.weight".to_string(), vec![32, 32]));
        let text = spec_text("ergo-extra", &keys(), &extra).expect_err("a stem no layer carries");
        assert!(
            text.contains("1 tensors have no role: blk.0.attn_gate.weight"),
            "{text:?}"
        );
    }

    /// A tensor held in a type outside its stem's table (`gguf::arch::ergo`) is refused by name,
    /// through the reads the engine takes (the hyperparameters' and the description's): a scale,
    /// a norm, the router and its bias at F16 or BF16 where the checkpoint's vectors are F32, a
    /// routed stack at Q8_0 where the table holds MXFP4 and the two I-quants alone, the embedding at F16. The refusal
    /// names the tensor, the type it is in and the types its stem runs in. Mutants: the dispatch
    /// of `gguf::arch::allowed_types` without the `ergo` arm (every file then reads clean); a stem
    /// of the table listed with another stem's types.
    #[test]
    fn a_tensor_in_a_type_outside_the_table_is_refused_by_name() {
        for (name, ty, part) in [
            (
                "blk.1.attn_resid_scale.weight",
                Ty::F16,
                "attn_resid_scale.weight is f16 (the ergo reader runs attn_resid_scale.weight as f32)",
            ),
            (
                "blk.2.ffn_post_exp_norm.weight",
                Ty::Bf16,
                "ffn_post_exp_norm.weight is bf16 (the ergo reader runs ffn_post_exp_norm.weight as f32)",
            ),
            (
                "blk.3.ffn_gate_inp.weight",
                Ty::F16,
                "ffn_gate_inp.weight is f16 (the ergo reader runs ffn_gate_inp.weight as f32)",
            ),
            (
                "blk.1.exp_probs_b.bias",
                Ty::F16,
                "exp_probs_b.bias is f16 (the ergo reader runs exp_probs_b.bias as f32)",
            ),
            (
                "blk.2.ffn_up_exps.weight",
                Ty::Q8_0,
                "ffn_up_exps.weight is q8_0 (the ergo reader runs ffn_up_exps.weight as mxfp4 or iq1_s or iq2_xxs or q3_K)",
            ),
            (
                "token_embd.weight",
                Ty::F16,
                "token_embd.weight is f16 (the ergo reader runs token_embd.weight as q8_0 or bf16)",
            ),
        ] {
            let mut ts = typed(&tensors(Qkv::Fused));
            let at = ts
                .iter()
                .position(|(n, _, _)| n == name)
                .unwrap_or_else(|| panic!("{name} is a tensor of the small file"));
            ts[at].2 = ty;
            let hp = read_typed_of("ergo-off-type", &keys(), &ts);
            tensor_refused(
                hp,
                name,
                &format!(
                    "is of a type the ergo reader does not run the tensor in (1 such: {name} is"
                ),
            );
            let text = spec_typed_text("ergo-off-type-spec", &keys(), &ts)
                .expect_err("the description refuses it too");
            let want = format!(
                "tensor {name}: is of a type the ergo reader does not run the tensor in (1 such: {name} is"
            );
            assert!(text.contains(&want), "{text:?} lacks {want:?}");
            assert!(text.contains(part), "{text:?} lacks {part:?}");
        }
        // The small file as the table types it reads clean (the other tests' ground).
        read_typed_of("ergo-on-type", &keys(), &typed(&tensors(Qkv::Fused)))
            .expect("the typed small file reads");
    }
}
