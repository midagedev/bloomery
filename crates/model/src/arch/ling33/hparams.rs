//! Every `bailingmoe3.*` key the description reads, each layer's mixer from
//! `attention.head_count_kv`, and the tensors the file is held to: the names every layer's kind
//! carries, their dims and the types the engine reads them in. A key llama.cpp's loader requires is
//! required here, a value this reader does not run is refused by the key's name, and so is a key it
//! does not know. The authority is llama.cpp's `src/models/bailingmoe3.cpp` (`load_arch_hparams` and
//! `load_arch_tensors`) and the checkpoint's `modeling_bailing_moe_v3_3.py`.
//!
//! Ling 3.0's files say the same architecture word and carry no indexer: their latent layers attend
//! every position. They are refused by the missing `attention.indexer.kpool`.

use gguf::Split;
use gguf::arch::bailingmoe3 as released;
use models::KdaGate;

use super::roles::{KINDS, LayerKind, stems_of};
use crate::arch::delta_mla::{Mla, dense_lead_of, kinds};
use crate::arch::hybrid::{layers_agree, no_nextn};
use crate::arch::noaux::{self, Experts};
use crate::arch::{
    classify, dims_agree, finite_positive, kda, known_keys, meta_bool, metadata, n_vocab,
    per_layer_f32, plain_rope, positive, rope_sections,
};
use crate::placement::PlacementError;

/// What a layer mixes with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Kimi delta attention: a state a head, whatever the context.
    Kda,
    /// The checkpoint's compressed sparse attention: a latent layer over the pools its indexer keeps.
    Csa,
}

/// A latent layer's indexer: `heads` index heads of `d` values score the pools of `kpool` positions,
/// and the layer attends the rows of the best `top_k / kpool` and of the unfinished pool.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Indexer {
    /// `attention.indexer.head_count`.
    pub heads: usize,
    /// `attention.indexer.key_length`.
    pub d: usize,
    /// `attention.indexer.top_k`: positions kept, whole pools.
    pub top_k: usize,
    /// `attention.indexer.kpool`: positions a pooled key covers.
    pub kpool: usize,
    /// `attention.layer_norm_epsilon`: the pooled key's LayerNorm's.
    pub norm_eps: f32,
}

/// The hyperparameters of one Ling 3.3 file.
#[derive(Clone, Debug, PartialEq)]
pub struct Hparams {
    /// `block_count`: every layer; there is no next-token one.
    pub n_layer: usize,
    /// `embedding_length`.
    pub n_embd: usize,
    /// `attention.head_count`: the heads of both mixers.
    pub n_head: usize,
    /// `vocab_size`, else the token list's length.
    pub n_vocab: usize,
    /// `context_length`.
    pub n_ctx_train: usize,
    /// `attention.layer_norm_rms_epsilon`: every RMS norm's.
    pub rms_eps: f32,
    /// `attention.head_count_kv`, each layer's mixer.
    pub kinds: Vec<Kind>,
    /// The delta layers' conv taps and head width.
    pub kda: kda::Keys,
    /// `kda.gate_lower_bound`: the decay's bound.
    pub gate: KdaGate,
    /// The latent layers' widths; its `pe` values of a key are the roped ones.
    pub mla: Mla,
    /// `rope.freq_base`.
    pub rope_base: f32,
    /// `rope.dimension_sections`: the rotated pairs of each position axis of an image's rows. A text
    /// token's axes hold one position, so its rope is the plain one.
    pub sections: Option<[u32; 4]>,
    pub indexer: Indexer,
    /// `leading_dense_block_count`: the layers before the first routed one.
    pub dense_lead: usize,
    /// `feed_forward_length`: the dense layers' width.
    pub dense_ff: usize,
    /// The routed layers' router, its groups and the experts.
    pub experts: Experts,
    /// `swiglu_clamp_exp`: each layer's routed experts' activation bound, 0 for none.
    pub clamp: Vec<f32>,
    /// `swiglu_clamp_shexp`: each layer's shared expert's, 0 for none.
    pub clamp_shared: Vec<f32>,
    /// The keys this read took a default for: the key, the value, the line.
    pub defaults: Vec<String>,
}

/// Every `bailingmoe3.` key [`Hparams::read`] reads but the routed block's ([`noaux::KEYS`]), by
/// suffix.
const READ: &[&str] = &[
    "block_count",
    "nextn_predict_layers",
    "context_length",
    "embedding_length",
    "vocab_size",
    "feed_forward_length",
    "leading_dense_block_count",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.key_length_mla",
    "attention.value_length_mla",
    "attention.q_lora_rank",
    "attention.kv_lora_rank",
    "attention.layer_norm_rms_epsilon",
    "attention.layer_norm_epsilon",
    "attention.indexer.head_count",
    "attention.indexer.key_length",
    "attention.indexer.top_k",
    "attention.indexer.kpool",
    "attention.indexer.kpool_select_tail",
    "rope.dimension_count",
    "rope.dimension_sections",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "ssm.conv_kernel",
    "kda.head_dim",
    "kda.safe_gate",
    "kda.gate_lower_bound",
    "swiglu_clamp_exp",
    "swiglu_clamp_shexp",
];

impl Hparams {
    /// Every value from `split`'s headers; a missing required key, a value this reader does not run, a
    /// key it does not know, and a layer whose tensors disagree with its kind, the keys or the types
    /// the engine reads are errors naming the key or the tensor.
    pub fn read(split: &Split) -> Result<Hparams, PlacementError> {
        if split.architecture() != Some(released::ARCH) {
            return Err(crate::arch::architecture_is(&format!(
                "{:?}; this reader reads {:?} files",
                split.architecture().unwrap_or("<missing>"),
                released::ARCH
            )));
        }
        known_keys(split, &[READ, noaux::KEYS].concat())?;
        no_nextn(split)?;
        plain_rope(split)?;
        let mut defaults = Vec::new();
        let n_layer = positive(split, "block_count")?;
        let n_head = positive(split, "attention.head_count")?;
        let mla = Mla::read(split)?;
        // The converter writes the config's one `head_dim` under every value length.
        let value = positive(split, "attention.value_length")?;
        if value != mla.head_v {
            return Err(metadata(
                split,
                "attention.value_length",
                format!("is {value}, not value_length_mla {}", mla.head_v),
            ));
        }
        let kda = kda::Keys {
            conv: positive(split, "ssm.conv_kernel")?,
            head_dim: positive(split, "kda.head_dim")?,
        };
        let hp = Hparams {
            n_layer,
            n_embd: positive(split, "embedding_length")?,
            n_head,
            n_vocab: n_vocab(split)?,
            n_ctx_train: positive(split, "context_length")?,
            rms_eps: finite_positive(split, "attention.layer_norm_rms_epsilon")?,
            kinds: kinds(split, n_layer, (Kind::Kda, Kind::Csa))?,
            kda,
            gate: decay(split, &mut defaults)?,
            mla,
            rope_base: finite_positive(split, "rope.freq_base")?,
            sections: rope_sections(split, mla.pe)?,
            indexer: Indexer::read(split, mla.pe)?,
            dense_lead: dense_lead_of(split, n_layer)?,
            dense_ff: positive(split, "feed_forward_length")?,
            experts: Experts::read_grouped(split, &mut defaults)?,
            clamp: clamps(split, "swiglu_clamp_exp", n_layer)?,
            clamp_shared: clamps(split, "swiglu_clamp_shexp", n_layer)?,
            defaults,
        };
        if !hp.experts.weights_norm {
            return Err(metadata(
                split,
                "expert_weights_norm",
                "is false; the checkpoint's router divides the kept weights by their sum",
            ));
        }
        let kinds: Vec<LayerKind> = (0..n_layer).map(|l| hp.layer_kind(l)).collect();
        layers_agree(split, &kinds, stems_of, &KINDS)?;
        dims_agree(
            split,
            hp.n_embd,
            hp.n_vocab,
            (0..n_layer).map(|l| hp.layer_dims(l)),
        )?;
        classify::types_agree(split, n_layer, "Ling 3.3", released::allowed_types)?;
        Ok(hp)
    }

    /// Whether layer `l` is a dense feed-forward block, not a routed one.
    #[must_use]
    pub fn dense(&self, l: usize) -> bool {
        l < self.dense_lead
    }

    /// Layer `l`'s mixer.
    #[must_use]
    pub fn kind(&self, l: usize) -> Kind {
        self.kinds[l]
    }

    /// Layer `l`'s kind for the tensor tables.
    pub(super) fn layer_kind(&self, l: usize) -> LayerKind {
        (self.kinds[l], self.dense(l))
    }

    /// Layer `l`'s tensors by stem and the dims llama.cpp creates them with, ggml order.
    #[must_use]
    pub fn layer_dims(&self, l: usize) -> Vec<(&'static str, Vec<u64>)> {
        let (e, h) = (self.n_embd as u64, self.n_head as u64);
        let mut dims: Vec<(&'static str, Vec<u64>)> = match self.kinds[l] {
            Kind::Kda => {
                let mut dims =
                    kda::full_rank_dims(self.n_embd, self.n_head, self.kda.head_dim, self.kda.conv)
                        .to_vec();
                set_dims(&mut dims, "ssm_a", vec![1, h]);
                dims
            }
            Kind::Csa => {
                let mut dims = self.mla.dims(e, h).to_vec();
                // One gate value a head, where the owner's other families gate every value.
                set_dims(&mut dims, "attn_gate.weight", vec![e, h]);
                dims.extend(self.indexer.dims(e, self.mla.q_lora as u64));
                dims
            }
        };
        dims.push(("ffn_norm.weight", vec![e]));
        if self.dense(l) {
            let ff = self.dense_ff as u64;
            dims.extend([
                ("ffn_gate.weight", vec![e, ff]),
                ("ffn_up.weight", vec![e, ff]),
                ("ffn_down.weight", vec![ff, e]),
            ]);
        } else {
            dims.extend(self.experts.dims(e));
        }
        dims
    }
}

/// The dims of `stem` in `table`, which holds it, set to `dims`.
fn set_dims(table: &mut [(&'static str, Vec<u64>)], stem: &str, dims: Vec<u64>) {
    let row = table
        .iter_mut()
        .find(|(name, _)| *name == stem)
        .unwrap_or_else(|| panic!("the mixer's table holds {stem}"));
    row.1 = dims;
}

impl Indexer {
    /// The indexer's keys, held as llama.cpp's loader holds them: pools of two or more positions, a
    /// budget of whole pools, and the `rope` roped channels inside an index head.
    fn read(split: &Split, rope: usize) -> Result<Indexer, PlacementError> {
        let indexer = Indexer {
            kpool: positive(split, "attention.indexer.kpool")?,
            heads: positive(split, "attention.indexer.head_count")?,
            d: positive(split, "attention.indexer.key_length")?,
            top_k: positive(split, "attention.indexer.top_k")?,
            norm_eps: finite_positive(split, "attention.layer_norm_epsilon")?,
        };
        if indexer.kpool < 2 {
            return Err(metadata(
                split,
                "attention.indexer.kpool",
                "is 1; the indexer scores pools of two or more positions",
            ));
        }
        if !indexer.top_k.is_multiple_of(indexer.kpool) {
            return Err(metadata(
                split,
                "attention.indexer.top_k",
                format!(
                    "is {}, not a whole number of pools of attention.indexer.kpool {}",
                    indexer.top_k, indexer.kpool
                ),
            ));
        }
        if rope >= indexer.d || !rope.is_multiple_of(2) {
            return Err(metadata(
                split,
                "attention.indexer.key_length",
                format!(
                    "is {}; an index head ropes its first rope.dimension_count {rope} values, whole \
                     pairs with others behind them",
                    indexer.d
                ),
            ));
        }
        if !meta_bool(split, "attention.indexer.kpool_select_tail")? {
            return Err(metadata(
                split,
                "attention.indexer.kpool_select_tail",
                "is false; the layers this reader describes attend the unfinished pool's positions \
                 beside the chosen pools",
            ));
        }
        Ok(indexer)
    }

    /// The indexer's tensors by stem and the dims llama.cpp creates them with, ggml order, on an
    /// `e`-value row and a query latent of `q_lora`.
    fn dims(&self, e: u64, q_lora: u64) -> [(&'static str, Vec<u64>); 7] {
        let (heads, d) = (self.heads as u64, self.d as u64);
        [
            ("indexer.attn_q_b.weight", vec![q_lora, heads * d]),
            ("indexer.attn_k.weight", vec![e, d]),
            ("indexer.proj.weight", vec![e, heads]),
            ("indexer.k_norm.weight", vec![d]),
            ("indexer.k_norm.bias", vec![d]),
            ("indexer_compressor_gate.weight", vec![e, d]),
            ("indexer_compressor_ape.weight", vec![d, self.kpool as u64]),
        ]
    }
}

/// The delta layers' decay: the bounded sigmoid form alone. `kda.safe_gate` is that form's switch; a
/// file without it is taken as one that has it on, as llama.cpp's loader does, and one that says false
/// decays by another rule.
fn decay(split: &Split, defaults: &mut Vec<String>) -> Result<KdaGate, PlacementError> {
    const SAFE: &str = "kda.safe_gate";
    if split.value(&split.arch_key(SAFE)).is_none() {
        defaults.push(format!(
            "{SAFE} = true (absent, src/models/bailingmoe3.cpp:95)"
        ));
    } else if !meta_bool(split, SAFE)? {
        return Err(metadata(
            split,
            SAFE,
            "is false; the delta layers this reader describes bound their decay",
        ));
    }
    match kda::gate(split, "src/models/bailingmoe3.cpp:98", &mut Vec::new())? {
        gate @ KdaGate::Sigmoid { .. } => Ok(gate),
        KdaGate::Softplus => Err(metadata(
            split,
            "kda.gate_lower_bound",
            "is absent; the bounded decay needs its bound",
        )),
    }
}

/// `key`, one activation bound a layer, 0 for a layer that has none. The converter writes the array
/// whenever the checkpoint has it, so a file without one lost it.
fn clamps(split: &Split, key: &str, n_layer: usize) -> Result<Vec<f32>, PlacementError> {
    let clamp = per_layer_f32(split, key, n_layer)?.ok_or_else(|| {
        metadata(
            split,
            key,
            "is absent; a layer that clamps nothing is written 0",
        )
    })?;
    match clamp.iter().position(|c| !(c.is_finite() && *c >= 0.0)) {
        None => Ok(clamp),
        Some(l) => Err(metadata(
            split,
            key,
            format!(
                "is {} at layer {l}; a bound is finite and above 0, or 0 for none",
                clamp[l]
            ),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::super::fixture::header::{Kv, file, keys, open, released, tensors, with_key};
    use super::*;
    use crate::arch::synthetic::{Ty, V};

    /// The released file's values read back whole.
    #[test]
    fn the_released_file_reads() {
        let want = released();
        assert_eq!(Hparams::read(&file("hparams", &want)).expect("reads"), want);
        assert_eq!((want.kind(6), want.kind(7)), (Kind::Kda, Kind::Csa));
        assert_eq!(want.kinds.iter().filter(|k| **k == Kind::Csa).count(), 9);
    }

    /// The refusal of a released file under other keys.
    fn refusal(tag: &str, kv: &Kv) -> String {
        Hparams::read(&open(tag, kv, &tensors(&released())))
            .expect_err("a changed key is refused")
            .to_string()
    }

    /// Every key but the ones a default covers is required, by name.
    #[test]
    fn a_missing_key_is_refused_by_name() {
        let base = keys(&released());
        for (i, (key, _)) in base.iter().enumerate() {
            let split = open(
                &format!("missing-{i}"),
                &with_key(keys(&released()), key, None),
                &tensors(&released()),
            );
            let read = Hparams::read(&split);
            match *key {
                // The token list's length, two here, is then the vocabulary's; the embedding says no.
                "vocab_size" => {
                    let e = read.unwrap_err().to_string();
                    assert!(e.contains("token_embd.weight"), "{e}");
                }
                "kda.safe_gate" => {
                    let hp = read.expect("the loader's default");
                    assert!(
                        hp.defaults[0].starts_with("kda.safe_gate = true"),
                        "{:?}",
                        hp.defaults
                    );
                }
                "rope.dimension_sections" => assert_eq!(read.expect("text").sections, None),
                "expert_shared_feed_forward_length" => {
                    assert_eq!(read.expect("count x width").experts.shared_width, 1280);
                }
                _ => {
                    let e = read.expect_err(key).to_string();
                    assert!(e.contains(&format!("bailingmoe3.{key}")), "{key}: {e}");
                }
            }
        }
    }

    /// Every switch of the architecture a file could turn is refused under its key when it is not the
    /// released model's, and so is a value out of range.
    #[test]
    fn another_value_is_refused_by_name() {
        let mut two = vec![0; 72];
        two[3] = 2;
        let cases: Vec<(&'static str, V, &str)> = vec![
            ("kda.safe_gate", V::Bool(false), "bound their decay"),
            ("kda.gate_lower_bound", V::F32(1.0), "below 0"),
            (
                "attention.indexer.kpool_select_tail",
                V::Bool(false),
                "unfinished pool",
            ),
            ("attention.indexer.kpool", V::U32(1), "two or more"),
            (
                "attention.indexer.top_k",
                V::U32(2046),
                "whole number of pools",
            ),
            (
                "attention.indexer.key_length",
                V::U32(64),
                "with others behind",
            ),
            ("attention.head_count_kv", V::I32s(two), "layer 3"),
            (
                "attention.head_count_kv",
                V::I32s(vec![0; 72]),
                "both kinds",
            ),
            ("attention.key_length", V::U32(512), "cached row"),
            (
                "attention.value_length",
                V::U32(512),
                "value_length_mla 128",
            ),
            (
                "rope.dimension_sections",
                V::I32s(vec![8, 12, 8, 0]),
                "sum to the 32 pairs",
            ),
            ("rope.scaling.type", V::Str("yarn"), "plain rope"),
            ("nextn_predict_layers", V::U32(1), "no next-token layer"),
            ("expert_group_used_count", V::U32(9), "expert_group_count 8"),
            ("expert_group_count", V::U32(7), "groups"),
            ("expert_gating_func", V::U32(1), "sigmoid"),
            ("expert_weights_norm", V::Bool(false), "by their sum"),
            ("swiglu_clamp_exp", V::F32(-1.0), "layer 0"),
            ("swiglu_clamp_shexp", V::F32s(vec![10.0; 71]), "71"),
            // A key of a switch the converter writes nothing for, and one this reader never heard of.
            ("attention.sliding_window", V::U32(4096), "does not know"),
            ("expert_latent_length", V::U32(1024), "does not know"),
            ("power_adaptive_m", V::F32(2.0), "does not know"),
        ];
        for (i, (key, v, said)) in cases.into_iter().enumerate() {
            let e = refusal(
                &format!("value-{i}"),
                &with_key(keys(&released()), key, Some(v)),
            );
            assert!(
                e.contains(&format!("bailingmoe3.{key}")) && e.contains(said),
                "{key}: {e}"
            );
        }
    }

    /// A Ling 3.0 file: the same word, no indexer.
    #[test]
    fn a_file_without_an_indexer_is_refused_by_name() {
        let mut kv = keys(&released());
        kv.retain(|(k, _)| !k.starts_with("attention.indexer."));
        let e = refusal("ling30", &kv);
        assert!(e.contains("bailingmoe3.attention.indexer.kpool"), "{e}");
    }

    /// The refusal of a released file whose tensors `edit` changes.
    fn edited(tag: &str, edit: impl FnOnce(&mut Vec<(String, Vec<u64>, Ty)>)) -> String {
        let hp = released();
        let mut t = tensors(&hp);
        edit(&mut t);
        Hparams::read(&open(tag, &keys(&hp), &t))
            .expect_err("a changed tensor is refused")
            .to_string()
    }

    /// The indexer-type trap: the rows a layer attends are chosen by these tensors, llama.cpp's
    /// quantizer never touches them, and a file that holds one in any other type is refused by the
    /// tensor's name. FAIL-first: with the stem left out of the type table every one of these passes.
    #[test]
    fn an_indexer_of_another_type_is_refused_by_name() {
        let hp = released();
        let stems: Vec<&str> = hp
            .indexer
            .dims(4096, 1536)
            .iter()
            .map(|(s, _)| *s)
            .collect();
        for (i, stem) in stems.iter().enumerate() {
            for (j, ty) in [Ty::F16, Ty::Bf16, Ty::Q8_0].into_iter().enumerate() {
                let name = format!("blk.15.{stem}");
                let e = edited(&format!("index-{i}-{j}"), |t| {
                    t.iter_mut().find(|(n, _, _)| *n == name).expect("held").2 = ty;
                });
                assert!(e.contains(&name) && e.contains("as f32"), "{e}");
            }
        }
    }

    /// The tensors a layer's kind needs, no other kind's, each of the keys' dims.
    #[test]
    fn a_tensor_the_keys_name_is_held_to_them() {
        let e = edited("lost", |t| {
            t.retain(|(n, _, _)| n != "blk.8.ssm_g_a.weight")
        });
        assert!(e.contains("blk.8.ssm_g_a.weight"), "{e}");
        let e = edited("other-kind", |t| {
            t.push(("blk.8.indexer.proj.weight".into(), vec![4096, 32], Ty::F32));
        });
        assert!(e.contains("blk.8.indexer.proj.weight"), "{e}");
        // The low-rank decay's width under the same name.
        let e = edited("low-rank", |t| {
            t.iter_mut()
                .find(|(n, _, _)| n == "blk.9.ssm_f_a.weight")
                .expect("held")
                .1 = vec![4096, 128];
        });
        assert!(e.contains("blk.9.ssm_f_a.weight"), "{e}");
        // A gate of a value a channel, the other latent families'.
        let e = edited("wide-gate", |t| {
            t.iter_mut()
                .find(|(n, _, _)| n == "blk.7.attn_gate.weight")
                .expect("held")
                .1 = vec![4096, 8192];
        });
        assert!(e.contains("blk.7.attn_gate.weight"), "{e}");
    }
}
