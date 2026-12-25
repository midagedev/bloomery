//! Every key a GLM-5.4 file's description reads, and the tensor set they name, in the two dialects
//! such files are written in ([`Dialect`]). The keys are llama.cpp's `glm-dsa` under the file's own
//! architecture word, with the loop's three (`loop.start`, `loop.end`, `loop.count`) and
//! `attention.sliding_window` for the rows of its own a second walk attends. A layer's kind is read
//! off the file's own values, layer by layer: `leading_dense_block_count` the dense lead,
//! `attention.indexer.types` which layers run the indexer (a shared layer carries none of its
//! tensors and reads the latest full layer's list), `nextn_predict_layers` which blocks lie past
//! the trunk. A key of the architecture this reader does not know is refused by name.
//!
//! The dialects agree on every other key and on every tensor but the damp gates' names
//! ([`names::loop_gate`]). A [`Dialect::LlamaCpp`] file holds no next-token layer, leaves its index
//! heads as the checkpoint lays them out ([`Hparams::index_rope_last`]) and may state no epsilon for
//! the index key's norm.
//!
//! What no key states is the architecture's row in [`rules`](crate::arch::rules), read into
//! [`Hparams::defaults`] with its sources.

use gguf::Split;

use super::names;
use crate::arch::rules::ArchRules;
use crate::arch::{
    architecture_is, expert_counts, finite_positive, meta_arr, meta_bool, metadata, n_vocab,
    nextn_layers, one_expert_group, optional_usize, per_layer_bool, plain_rope, positive, rules_of,
    sigmoid_gating, tensors_agree, unread_keys_of,
};
use crate::placement::PlacementError;

/// `general.architecture` of a [`Dialect::Bloomery`] file.
pub const ARCH: &str = "glm_loop";

/// `general.architecture` of a [`Dialect::LlamaCpp`] file.
pub const ARCH_LLAMA_CPP: &str = "glm-loop";

/// Which writer's spelling a file carries, by its `general.architecture`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    /// `glm_loop`: this repository's converter.
    Bloomery,
    /// `glm-loop`: llama.cpp's converter.
    LlamaCpp,
}

impl Dialect {
    /// The dialect of a file of architecture `word`; `None` for another family's.
    #[must_use]
    pub fn of(word: &str) -> Option<Dialect> {
        match word {
            ARCH => Some(Dialect::Bloomery),
            ARCH_LLAMA_CPP => Some(Dialect::LlamaCpp),
            _ => None,
        }
    }

    /// The dialect's architecture word, which each of the architecture's keys starts with.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            Dialect::Bloomery => ARCH,
            Dialect::LlamaCpp => ARCH_LLAMA_CPP,
        }
    }
}

/// The epsilon of the index key's LayerNorm in the checkpoint's own forward, for a file that states
/// none.
pub(crate) const INDEX_NORM_EPS: f32 = 1e-6;

/// The index heads the score kernel runs, a kernel constant, so a file that names another is
/// refused rather than planned for a launch that does not exist.
const INDEX_HEADS: usize = 32;

/// The walks this reader describes: the second attends the first's rows
/// ([`models::LoopSpec::later_window`]), and no file says whose rows a third would.
const WALKS: usize = 2;

/// The layers the loop walks more than once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    /// `loop.start`: the first looped layer.
    pub start: usize,
    /// `loop.end`: one past the last.
    pub end: usize,
    /// `loop.count`: how many times the region runs.
    pub walks: usize,
    /// `attention.sliding_window`: the last rows of its own a walk past the first attends, the
    /// query's among them.
    pub window: usize,
}

impl Region {
    /// Whether the loop walks layer `l`.
    #[must_use]
    pub fn holds(&self, l: usize) -> bool {
        (self.start..self.end).contains(&l)
    }
}

/// The hyperparameters of one GLM-5.4 file.
#[derive(Clone, Debug, PartialEq)]
pub struct Hparams {
    /// The file's spelling, by its architecture word.
    pub dialect: Dialect,
    /// The trunk's stored layers: `block_count` less the next-token blocks.
    pub n_trunk: usize,
    /// The next-token layers the file carries, past the trunk: 0 or 1.
    pub n_nextn: usize,
    /// `embedding_length`.
    pub n_embd: usize,
    /// `context_length`.
    pub n_ctx: usize,
    /// `vocab_size`, else the token list's length.
    pub n_vocab: usize,
    /// `attention.layer_norm_rms_epsilon`: every RMS norm's with a gain.
    pub rms_eps: f32,
    /// `attention.layer_norm_epsilon`: the index key's LayerNorm's. A [`Dialect::LlamaCpp`] file may
    /// leave it out.
    pub idx_norm_eps: f32,
    /// `attention.head_count`.
    pub n_head: usize,
    /// `attention.q_lora_rank`: the query latent's values.
    pub q_lora: usize,
    /// `attention.kv_lora_rank`: the cached latent's values.
    pub kv_lora: usize,
    /// `attention.key_length_mla`: key values a head, unrotated and rotated together.
    pub head_k: usize,
    /// `attention.value_length_mla`: value values a head.
    pub head_v: usize,
    /// `rope.dimension_count`: the rotated values of a head, and of an index head.
    pub rope_dims: usize,
    /// `rope.freq_base`.
    pub rope_base: f32,
    /// `attention.indexer.types`: whether each trunk layer runs its own indexer.
    pub indexer_full: Vec<bool>,
    /// `attention.indexer.head_count`.
    pub indexer_heads: usize,
    /// `attention.indexer.key_length`.
    pub indexer_d: usize,
    /// `attention.indexer.top_k`.
    pub indexer_top_k: usize,
    /// `attention.indexer.rope_last`: whether the values of an index head the rope turns are its last
    /// ones, as the kernels read them. Where they are its first, as in the checkpoint and in every
    /// [`Dialect::LlamaCpp`] file that does not say otherwise, a load moves the heads' rows.
    pub index_rope_last: bool,
    /// `leading_dense_block_count`.
    pub dense_lead: usize,
    /// `feed_forward_length`: the dense lead's width.
    pub dense_ff: usize,
    /// `expert_count`.
    pub n_expert: usize,
    /// `expert_used_count`.
    pub n_used: usize,
    /// `expert_feed_forward_length`: one expert's width.
    pub expert_ff: usize,
    /// `expert_shared_count`.
    pub n_shared: usize,
    /// `expert_weights_scale`: the factor on the kept weights.
    pub weights_scale: f32,
    /// The looped layers.
    pub region: Region,
    /// The facts taken from elsewhere than a key, each with its source.
    pub defaults: Vec<String>,
}

/// Every architecture key [`Hparams::read`] reads, by suffix.
const READ: &[&str] = &[
    "block_count",
    "nextn_predict_layers",
    "context_length",
    "embedding_length",
    "vocab_size",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.q_lora_rank",
    "attention.kv_lora_rank",
    "attention.key_length_mla",
    "attention.value_length_mla",
    "attention.layer_norm_rms_epsilon",
    "attention.layer_norm_epsilon",
    "attention.sliding_window",
    "attention.indexer.head_count",
    "attention.indexer.key_length",
    "attention.indexer.top_k",
    "attention.indexer.types",
    "attention.indexer.rope_last",
    "rope.dimension_count",
    "rope.dimension_sections",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "leading_dense_block_count",
    "feed_forward_length",
    "expert_count",
    "expert_used_count",
    "expert_feed_forward_length",
    "expert_shared_count",
    "expert_gating_func",
    "expert_group_count",
    "expert_group_used_count",
    "expert_weights_norm",
    "expert_weights_scale",
    "loop.start",
    "loop.end",
    "loop.count",
];

/// The architecture keys of `split` that [`Hparams::read`] does not know, which it refuses, and its
/// `general.sampling.*` keys, which are the sampler's.
#[must_use]
pub fn unread_keys(split: &Split) -> Vec<String> {
    unread_keys_of(split, READ)
}

impl Hparams {
    /// Every value from `split`'s headers. A missing key, a value the model cannot hold or no
    /// kernel runs, or a tensor missing or of other dims than the keys give is an error naming the
    /// key or the tensor.
    pub fn read(split: &Split) -> Result<Hparams, PlacementError> {
        let word = split.architecture().unwrap_or("<missing>");
        let dialect = Dialect::of(word).ok_or_else(|| {
            architecture_is(&format!(
                "{word:?}; this reader reads {ARCH:?} and {ARCH_LLAMA_CPP:?} files"
            ))
        })?;
        known_keys(split)?;
        let rules = rules_of(split)?;
        let mut defaults = Vec::new();
        let blocks = positive(split, "block_count")?;
        let nextn = nextn_layers(split, blocks, "no next-token layer", "", &mut defaults)?;
        if nextn.carried > 1 {
            return Err(metadata(
                split,
                "nextn_predict_layers",
                format!("is {}; the draft head is one layer", nextn.carried),
            ));
        }
        let n_trunk = blocks - nextn.past_trunk;
        let (kv_lora, head_k, rope_dims) = latent_widths(split)?;
        let (indexer_full, indexer_heads, indexer_d) =
            indexer(split, n_trunk, nextn.past_trunk, rope_dims)?;
        let index_rope_last = index_rope_last(split, dialect, &mut defaults)?;
        let idx_norm_eps = index_norm_eps(split, dialect, &mut defaults)?;
        plain_rope(split)?;
        rope_sections(split, rope_dims)?;
        let (n_expert, n_used) = expert_counts(split)?;
        sigmoid_gating(split, None, &mut defaults)?;
        one_expert_group(split, "the glm_loop router")?;
        if !meta_bool(split, "expert_weights_norm")? {
            return Err(metadata(
                split,
                "expert_weights_norm",
                "is false; the router renormalizes the kept weights to sum to one",
            ));
        }
        let dense_lead = optional_usize(split, "leading_dense_block_count")?
            .ok_or_else(|| metadata(split, "leading_dense_block_count", "is absent"))?;
        if dense_lead > n_trunk {
            return Err(metadata(
                split,
                "leading_dense_block_count",
                format!("is {dense_lead} of a trunk of {n_trunk} layers"),
            ));
        }
        defaults.extend(rule_lines(rules));
        let hp = Hparams {
            dialect,
            n_trunk,
            n_nextn: nextn.carried,
            n_embd: positive(split, "embedding_length")?,
            n_ctx: positive(split, "context_length")?,
            n_vocab: n_vocab(split)?,
            rms_eps: finite_positive(split, "attention.layer_norm_rms_epsilon")?,
            idx_norm_eps,
            n_head: positive(split, "attention.head_count")?,
            q_lora: positive(split, "attention.q_lora_rank")?,
            kv_lora,
            head_k,
            head_v: positive(split, "attention.value_length_mla")?,
            rope_dims,
            rope_base: finite_positive(split, "rope.freq_base")?,
            indexer_full,
            indexer_heads,
            indexer_d,
            indexer_top_k: positive(split, "attention.indexer.top_k")?,
            index_rope_last,
            dense_lead,
            dense_ff: positive(split, "feed_forward_length")?,
            n_expert,
            n_used,
            expert_ff: positive(split, "expert_feed_forward_length")?,
            n_shared: positive(split, "expert_shared_count")?,
            weights_scale: finite_positive(split, "expert_weights_scale")?,
            region: region(split, n_trunk)?,
            defaults,
        };
        hp.one_row_a_position(split)?;
        hp.tensors_agree(split)?;
        Ok(hp)
    }

    /// `attention.head_count_kv`, where the file carries it, is one row (llama.cpp's spelling for a
    /// latent cache) or a head a head (the checkpoint's config, whose heads share the latent), and
    /// `attention.{key,value}_length` the values of that row: the latent and the roped part beside
    /// it, and the latent alone.
    fn one_row_a_position(&self, split: &Split) -> Result<(), PlacementError> {
        for (key, want) in [
            ("attention.key_length", self.kv_lora + self.rope_dims),
            ("attention.value_length", self.kv_lora),
        ] {
            if let Some(n) = optional_usize(split, key)?
                && n != want
            {
                return Err(metadata(
                    split,
                    key,
                    format!("is {n}; the cached row holds {want} such values"),
                ));
            }
        }
        let key = "attention.head_count_kv";
        match optional_usize(split, key)? {
            Some(n) if n != 1 && n != self.n_head => Err(metadata(
                split,
                key,
                format!(
                    "is {n}; the latent cache is one row a position under {} heads",
                    self.n_head
                ),
            )),
            _ => Ok(()),
        }
    }

    /// Every tensor the keys name, present at its dims: a missing one is refused by name with the
    /// count of the others, a present one of other dims by its want.
    fn tensors_agree(&self, split: &Split) -> Result<(), PlacementError> {
        let mut want = self.want_model();
        for l in 0..self.n_trunk + self.n_nextn {
            want.extend(
                self.want(l)
                    .into_iter()
                    .map(|(stem, dims)| (crate::arch::names::blk(l, stem), dims)),
            );
        }
        tensors_agree(split, want)
    }

    /// The model-level tensors and their dims, ggml order: the embedding, the head and its norm,
    /// and one damp gate a walk.
    pub(crate) fn want_model(&self) -> Vec<(String, Vec<u64>)> {
        let (e, v) = (self.n_embd as u64, self.n_vocab as u64);
        let mut out = vec![
            (names::token_embd(), vec![e, v]),
            (names::output(), vec![e, v]),
            (names::output_norm(), vec![e]),
        ];
        for walk in 0..self.region.walks {
            out.push((names::loop_gate(self.dialect, walk), vec![e, 1]));
            out.push((names::loop_gate_bias(self.dialect, walk), vec![1]));
        }
        out
    }

    /// The dims the keys give block `l`, ggml order: its kind decides which stems it carries.
    pub(crate) fn want(&self, l: usize) -> Vec<(&'static str, Vec<u64>)> {
        let w = |v: usize| v as u64;
        let (e, h, q, kv) = (
            w(self.n_embd),
            w(self.n_head),
            w(self.q_lora),
            w(self.kv_lora),
        );
        let (hk, hv, rope) = (w(self.head_k), w(self.head_v), w(self.rope_dims));
        let mut out = vec![
            (names::ATTN_NORM, vec![e]),
            (names::ATTN_Q_A, vec![e, q]),
            (names::ATTN_Q_A_NORM, vec![q]),
            (names::ATTN_Q_B, vec![q, h * hk]),
            (names::ATTN_KV_A_MQA, vec![e, kv + rope]),
            (names::ATTN_KV_A_NORM, vec![kv]),
            (names::ATTN_K_B, vec![hk - rope, kv, h]),
            (names::ATTN_V_B, vec![kv, hv, h]),
            (names::ATTN_OUTPUT, vec![h * hv, e]),
        ];
        if self.runs_indexer(l) {
            let (ih, d) = (w(self.indexer_heads), w(self.indexer_d));
            out.extend([
                (names::INDEXER_ATTN_Q_B, vec![q, ih * d]),
                (names::INDEXER_ATTN_K, vec![e, d]),
                (names::INDEXER_K_NORM_W, vec![d]),
                (names::INDEXER_K_NORM_B, vec![d]),
                (names::INDEXER_PROJ, vec![e, ih]),
            ]);
        }
        out.push((names::FFN_NORM, vec![e]));
        if l < self.dense_lead {
            let ff = w(self.dense_ff);
            out.extend([
                (names::FFN_GATE, vec![e, ff]),
                (names::FFN_UP, vec![e, ff]),
                (names::FFN_DOWN, vec![ff, e]),
            ]);
        } else {
            let (x, ff) = (w(self.n_expert), w(self.expert_ff));
            let s = ff * w(self.n_shared);
            out.extend([
                (names::FFN_GATE_INP, vec![e, x]),
                (names::EXP_PROBS_B, vec![x]),
                (names::FFN_GATE_EXPS, vec![e, ff, x]),
                (names::FFN_UP_EXPS, vec![e, ff, x]),
                (names::FFN_DOWN_EXPS, vec![ff, e, x]),
                (names::FFN_GATE_SHEXP, vec![e, s]),
                (names::FFN_UP_SHEXP, vec![e, s]),
                (names::FFN_DOWN_SHEXP, vec![s, e]),
            ]);
        }
        if l >= self.n_trunk {
            out.extend([
                (names::NEXTN_EH_PROJ, vec![2 * e, e]),
                (names::NEXTN_ENORM, vec![e]),
                (names::NEXTN_HNORM, vec![e]),
                (names::NEXTN_SHARED_HEAD_NORM, vec![e]),
            ]);
        }
        out
    }

    /// Whether block `l` runs an indexer of its own: a full trunk layer, or the next-token layer.
    #[must_use]
    pub fn runs_indexer(&self, l: usize) -> bool {
        self.indexer_full.get(l).copied().unwrap_or(true)
    }

    /// The layer whose list and index keys block `l` reads: itself where it runs an indexer, else
    /// the latest layer below it that does. A walk past the first runs no indexer, so this is the
    /// layer whose first-walk list every visit of `l` reads.
    #[must_use]
    pub fn list_layer(&self, l: usize) -> usize {
        (0..=l)
            .rev()
            .find(|&i| self.runs_indexer(i))
            .expect("the reader refuses a file whose first layer shares an indexer")
    }
}

/// `attention.{kv_lora_rank, key_length_mla}` and `rope.dimension_count`: the rotated values are
/// whole pairs inside the head, and the cached row is the latent with them beside it.
fn latent_widths(split: &Split) -> Result<(usize, usize, usize), PlacementError> {
    let kv_lora = positive(split, "attention.kv_lora_rank")?;
    let head_k = positive(split, "attention.key_length_mla")?;
    let rope_dims = positive(split, "rope.dimension_count")?;
    if !rope_dims.is_multiple_of(2) || rope_dims >= head_k {
        return Err(metadata(
            split,
            "rope.dimension_count",
            format!(
                "is {rope_dims}, not whole pairs beside unrotated values in a head of {head_k}"
            ),
        ));
    }
    Ok((kv_lora, head_k, rope_dims))
}

/// The indexer keys: one full or shared flag a trunk layer (the array may end with the `past`
/// next-token blocks' own, each full), the first layer full, the head count the score kernel's, a
/// head at least as wide as the rope it turns.
fn indexer(
    split: &Split,
    n_trunk: usize,
    past: usize,
    rope_dims: usize,
) -> Result<(Vec<bool>, usize, usize), PlacementError> {
    let types = "attention.indexer.types";
    let named = if meta_arr(split, types)?.len() == n_trunk {
        n_trunk
    } else {
        n_trunk + past
    };
    let mut full = per_layer_bool(split, types, named)?;
    if let Some(l) = (n_trunk..named).find(|&l| !full[l]) {
        return Err(metadata(
            split,
            types,
            format!("is a shared indexer at the next-token layer {l}, which reads no other's list"),
        ));
    }
    full.truncate(n_trunk);
    if !full[0] {
        return Err(metadata(
            split,
            types,
            "is a shared indexer at layer 0; the first layer has no list to read",
        ));
    }
    let heads = positive(split, "attention.indexer.head_count")?;
    if heads != INDEX_HEADS {
        return Err(metadata(
            split,
            "attention.indexer.head_count",
            format!("is {heads}; the score kernel runs {INDEX_HEADS} index heads"),
        ));
    }
    let d = positive(split, "attention.indexer.key_length")?;
    if rope_dims > d {
        return Err(metadata(
            split,
            "attention.indexer.key_length",
            format!("is {d}, under the {rope_dims} values of it the rope turns"),
        ));
    }
    Ok((full, heads, d))
}

/// A key under the file's architecture word that [`READ`] does not list is refused by name: what it
/// would change in the model is unknown.
fn known_keys(split: &Split) -> Result<(), PlacementError> {
    let prefix = split.arch_key("");
    let unread = unread_keys(split);
    match unread.iter().find_map(|k| k.strip_prefix(&prefix)) {
        None => Ok(()),
        Some(key) => Err(metadata(
            split,
            key,
            "is a key this reader does not know, so the file may describe another model",
        )),
    }
}

/// [`Hparams::index_rope_last`]: the key's word. llama.cpp's converter writes none and leaves the
/// heads the checkpoint's; a [`Dialect::Bloomery`] file states which, or is refused, not misread.
fn index_rope_last(
    split: &Split,
    dialect: Dialect,
    defaults: &mut Vec<String>,
) -> Result<bool, PlacementError> {
    let key = "attention.indexer.rope_last";
    if dialect == Dialect::LlamaCpp && split.value(&split.arch_key(key)).is_none() {
        defaults.push(format!(
            "{key} = false (llama.cpp src/models/glm-dsa.cpp: the indexer head layout is [rope | nope])"
        ));
        return Ok(false);
    }
    meta_bool(split, key)
}

/// `attention.layer_norm_epsilon`, or the checkpoint's own where a [`Dialect::LlamaCpp`] file states
/// none: that converter writes the key for no GLM-5.4 file.
fn index_norm_eps(
    split: &Split,
    dialect: Dialect,
    defaults: &mut Vec<String>,
) -> Result<f32, PlacementError> {
    let key = "attention.layer_norm_epsilon";
    if dialect == Dialect::LlamaCpp && split.value(&split.arch_key(key)).is_none() {
        defaults.push(format!(
            "{key} = {INDEX_NORM_EPS:e} (transformers modeling_glm_loop.py: the index key's LayerNorm)"
        ));
        return Ok(INDEX_NORM_EPS);
    }
    finite_positive(split, key)
}

/// `rope.dimension_sections`: the pairs each of the time, height and width positions turn. Text
/// gives the three one position, so the sections only have to share out the rope's pairs.
fn rope_sections(split: &Split, rope_dims: usize) -> Result<(), PlacementError> {
    let key = "rope.dimension_sections";
    let pairs = meta_arr(split, key)?
        .iter()
        .map(|v| {
            v.as_unsigned()
                .ok_or_else(|| metadata(split, key, "holds a value that is no pair count"))
        })
        .sum::<Result<u64, _>>()?;
    if pairs != rope_dims as u64 / 2 {
        return Err(metadata(
            split,
            key,
            format!("shares out {pairs} pairs of the rope's {}", rope_dims / 2),
        ));
    }
    Ok(())
}

/// The loop's keys: a region of at least one layer inside the trunk, walked [`WALKS`] times.
fn region(split: &Split, n_trunk: usize) -> Result<Region, PlacementError> {
    let start = optional_usize(split, "loop.start")?
        .ok_or_else(|| metadata(split, "loop.start", "is absent"))?;
    let end = positive(split, "loop.end")?;
    if start >= end {
        return Err(metadata(
            split,
            "loop.start",
            format!("is {start}, not before loop.end {end}"),
        ));
    }
    if end > n_trunk {
        return Err(metadata(
            split,
            "loop.end",
            format!("is {end}, past a trunk of {n_trunk} layers"),
        ));
    }
    let walks = positive(split, "loop.count")?;
    if walks != WALKS {
        return Err(metadata(
            split,
            "loop.count",
            format!(
                "is {walks}; the second walk attends the first's rows, and no other is described ({WALKS})"
            ),
        ));
    }
    Ok(Region {
        start,
        end,
        walks,
        window: positive(split, "attention.sliding_window")?,
    })
}

/// The architecture row's facts this read serves a file by, as `defaults` lines.
fn rule_lines(rules: &ArchRules) -> impl Iterator<Item = String> + '_ {
    [rules.rope_pairs_line(), rules.router_norm_line()]
        .into_iter()
        .chain(rules.chat_line())
        .chain(rules.facts_lines())
}

#[cfg(test)]
mod tests {
    use super::super::fixture::header::{
        Kv, Q8, file, keys, open, open_in, released, released_llama_cpp, tensors, with_key,
    };
    use super::*;
    use crate::arch::synthetic::V;

    /// The released file's values read back whole, one fact a line of the defaults, with the layer
    /// each reads its list from: the latest full layer at or below it, the next-token layer its own.
    #[test]
    fn the_released_file_reads() {
        let want = released();
        let read = Hparams::read(&file("hparams", &want)).expect("reads");
        assert!(
            read.defaults
                .iter()
                .any(|d| d.starts_with("index query = indexer.attn_q_b over the normed")),
            "{:?}",
            read.defaults
        );
        let bare = Hparams {
            defaults: Vec::new(),
            ..read
        };
        assert_eq!(bare, want);
        let full: Vec<usize> = (0..79).filter(|&l| want.runs_indexer(l)).collect();
        assert_eq!(full.len(), 22);
        assert_eq!(full[..5], [0, 1, 2, 6, 10]);
        for (l, list) in [
            (0, 0),
            (3, 2),
            (5, 2),
            (6, 6),
            (27, 26),
            (53, 50),
            (77, 74),
            (78, 78),
        ] {
            assert_eq!(want.list_layer(l), list, "layer {l}");
        }
    }

    /// The error a file of `kv` is refused with, its tensors the released model's.
    fn refusal(tag: &str, kv: &Kv) -> String {
        let split = open(tag, kv, &tensors(&released(), &Q8));
        match Hparams::read(&split) {
            Ok(_) => panic!("{tag}: read"),
            Err(e) => e.to_string(),
        }
    }

    /// Every key the reader needs is refused by its name when the file does not carry it. The ones a
    /// file may leave out are the next-token count (no such layer), the vocabulary's count (the token
    /// list's), the cached row's heads and widths, the gating word, the rope's scaling and the expert
    /// groups.
    #[test]
    fn a_missing_key_is_refused_by_name() {
        const OPTIONAL: [&str; 10] = [
            "nextn_predict_layers",
            "vocab_size",
            "attention.head_count_kv",
            "attention.key_length",
            "attention.value_length",
            "expert_gating_func",
            "rope.scaling.type",
            "rope.scaling.factor",
            "expert_group_count",
            "expert_group_used_count",
        ];
        let base = released();
        for key in READ.iter().filter(|k| !OPTIONAL.contains(k)) {
            assert!(
                keys(&base).iter().any(|(k, _)| k == key),
                "{key} is written"
            );
            let e = refusal("missing", &with_key(keys(&base), key, None));
            assert!(e.contains(&format!("glm_loop.{key}")), "{key}: {e}");
        }
    }

    /// A value the model cannot hold, or no kernel runs, is refused by the key.
    #[test]
    fn a_value_out_of_range_is_refused_by_name() {
        let base = released();
        let shared = |l: usize| {
            let mut full = base.indexer_full.clone();
            full[l] = false;
            V::Bools(full)
        };
        let long = {
            let mut full = base.indexer_full.clone();
            full.push(false);
            V::Bools(full)
        };
        let cases: Vec<(&'static str, V, &str)> = vec![
            ("block_count", V::U32(0), "block_count"),
            ("nextn_predict_layers", V::U32(2), "nextn_predict_layers"),
            ("embedding_length", V::U32(0), "embedding_length"),
            ("attention.head_count_kv", V::U32(2), "one row a position"),
            ("attention.key_length", V::U32(256), "holds 576"),
            ("attention.value_length", V::U32(256), "holds 512"),
            (
                "attention.layer_norm_epsilon",
                V::F32(0.0),
                "layer_norm_epsilon",
            ),
            ("attention.sliding_window", V::U32(0), "sliding_window"),
            (
                "attention.indexer.head_count",
                V::U32(16),
                "runs 32 index heads",
            ),
            ("attention.indexer.key_length", V::U32(32), "the rope turns"),
            ("attention.indexer.top_k", V::U32(0), "top_k"),
            ("attention.indexer.types", shared(0), "no list to read"),
            ("attention.indexer.types", long, "next-token layer 78"),
            ("attention.indexer.types", V::Bools(vec![true; 77]), "types"),
            ("rope.dimension_count", V::U32(63), "whole pairs"),
            ("rope.dimension_count", V::U32(256), "whole pairs"),
            (
                "rope.dimension_sections",
                V::I32s(vec![8, 12, 13]),
                "33 pairs",
            ),
            ("rope.scaling.type", V::Str("yarn"), "rope.scaling.type"),
            ("leading_dense_block_count", V::U32(79), "trunk of 78"),
            ("expert_used_count", V::U32(257), "expert_used_count"),
            ("expert_gating_func", V::U32(1), "expert_gating_func"),
            ("expert_weights_norm", V::Bool(false), "sum to one"),
            ("expert_weights_scale", V::F32(-1.0), "expert_weights_scale"),
            ("expert_group_count", V::U32(4), "expert_group_count"),
            ("loop.start", V::U32(54), "not before loop.end 54"),
            ("loop.end", V::U32(79), "a trunk of 78"),
            ("loop.count", V::U32(3), "loop.count"),
            ("loop.count", V::U32(1), "loop.count"),
        ];
        for (key, value, said) in cases {
            let e = refusal("range", &with_key(keys(&base), key, Some(value)));
            assert!(
                e.contains(&format!("glm_loop.{key}")) && e.contains(said),
                "{key}: {e}"
            );
        }
    }

    /// A llama.cpp file reads as the same model: its own word before each key, the gates by its own
    /// names, no next-token layer, the index heads' roped values first and the checkpoint's epsilon
    /// where it states none, each of the two said in the defaults. Mutants: the gates read by the
    /// other dialect's names; the absent order read as last.
    #[test]
    fn a_llama_cpp_file_reads_as_the_same_model() {
        let want = released_llama_cpp();
        let split = file("llama-cpp", &want);
        assert_eq!(split.architecture(), Some("glm-loop"));
        assert!(split.find("loop_gate_1.weight").is_some());
        let read = Hparams::read(&split).expect("reads");
        for key in ["rope_last = false", "layer_norm_epsilon = 1e-6"] {
            assert!(
                read.defaults.iter().any(|d| d.contains(key)),
                "{key}: {:?}",
                read.defaults
            );
        }
        let bare = Hparams {
            defaults: Vec::new(),
            ..read
        };
        assert_eq!(bare, want);
        let ours = released();
        let same = Hparams {
            dialect: ours.dialect,
            n_nextn: ours.n_nextn,
            index_rope_last: ours.index_rope_last,
            ..bare
        };
        assert_eq!(same, ours, "the model itself");
        let stated = with_key(
            keys(&want),
            "attention.layer_norm_epsilon",
            Some(V::F32(2e-6)),
        );
        let split = open_in(want.dialect, "stated", &stated, &tensors(&want, &Q8));
        assert_eq!(Hparams::read(&split).expect("reads").idx_norm_eps, 2e-6);
    }

    /// A file's gates are its own dialect's: the other's names are refused as missing. And a
    /// bloomery file must say how its index heads lie, whichever it says.
    #[test]
    fn a_dialect_is_held_to_its_own_spelling() {
        let (ours, theirs) = (released(), released_llama_cpp());
        let as_ours = Hparams {
            dialect: ours.dialect,
            ..theirs.clone()
        };
        let split = open_in(
            theirs.dialect,
            "gates",
            &keys(&theirs),
            &tensors(&as_ours, &Q8),
        );
        let e = Hparams::read(&split).expect_err("refused").to_string();
        assert!(e.contains("loop_gate_0.weight"), "{e}");
        let first = with_key(
            keys(&ours),
            "attention.indexer.rope_last",
            Some(V::Bool(false)),
        );
        let split = open("rope-first", &first, &tensors(&ours, &Q8));
        assert!(!Hparams::read(&split).expect("reads").index_rope_last);
    }

    /// A key of the architecture the reader does not know is refused by its name, in either dialect;
    /// the sampler's keys are not the model's, and pass. Mutant: the check left out.
    #[test]
    fn an_unknown_key_is_refused_by_name() {
        for hp in [released(), released_llama_cpp()] {
            let mut kv = keys(&hp);
            kv.push(("attention.sliding_window_pattern", V::U32(4)));
            let split = open_in(hp.dialect, "unknown", &kv, &tensors(&hp, &Q8));
            let e = Hparams::read(&split).expect_err("refused").to_string();
            let word = split.architecture().expect("a word");
            assert!(
                e.contains(&format!("{word}.attention.sliding_window_pattern")),
                "{e}"
            );
        }
    }

    /// The indexer's flags may cover the next-token layer, which runs its own.
    #[test]
    fn the_flags_may_end_with_the_next_token_layers() {
        let base = released();
        let mut full = base.indexer_full.clone();
        full.push(true);
        let kv = with_key(keys(&base), "attention.indexer.types", Some(V::Bools(full)));
        let split = open("flags", &kv, &tensors(&base, &Q8));
        let read = Hparams::read(&split).expect("reads");
        assert_eq!(read.indexer_full, base.indexer_full);
        assert!(unread_keys(&split).is_empty());
    }

    /// A tensor of other dims than the keys give, and one the keys name and the file does not hold,
    /// are refused by the tensor: the second walk's gate, a full layer's index head.
    #[test]
    fn a_tensor_the_keys_name_is_held_to_them() {
        let base = released();
        let read = |edit: &dyn Fn(&mut super::super::fixture::header::Tensors)| {
            let mut t = tensors(&base, &Q8);
            edit(&mut t);
            Hparams::read(&open("tensor", &keys(&base), &t))
                .expect_err("refused")
                .to_string()
        };
        let gate = names::loop_gate(base.dialect, 1);
        let e = read(&|t| t.retain(|(n, _, _)| *n != gate));
        assert!(e.contains(&gate), "{e}");
        let e = read(&|t| t.retain(|(n, _, _)| n != "blk.6.indexer.proj.weight"));
        assert!(e.contains("blk.6.indexer.proj.weight"), "{e}");
        let e = read(&|t| {
            let k = t
                .iter_mut()
                .find(|(n, _, _)| n == "blk.40.attn_v_b.weight")
                .expect("is written");
            k.1 = vec![512, 192, 64];
        });
        assert!(e.contains("blk.40.attn_v_b.weight"), "{e}");
    }
}
