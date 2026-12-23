//! What the `glm_loop` gate fixture reads as. The fixture is a cut of the checkpoint folder, not a
//! requantized GGUF: seven of its stored layers, their weights the source's own, and the routed and
//! shared experts narrowed to one i-quant super-block. This module states the cut from the reader's
//! side ([`cut_of`]), so a gate holds the file it opens to it.
//!
//! | fixture layer | source layer | what it is |
//! |---|---|---|
//! | f0 | L0 | prelude, the dense lead, a full indexer |
//! | f1 | L3 | prelude, routed, a shared indexer reading f0's list |
//! | f2 | L26 | the loop's first layer, a full indexer |
//! | f3 | L27 | loop, a shared indexer reading f2's list |
//! | f4 | L54 | the first layer past the loop, a full indexer |
//! | f5 | L55 | past the loop, a shared indexer reading f4's list |
//! | f6 | L78 | the next-token layer, a full indexer of its own |
//!
//! Each region so holds a layer that runs an indexer and one that reads its list, and the six trunk
//! layers are eight visits.

use super::hparams::{Hparams, Region};
use crate::fixture::FixtureError;

/// Fixture layer `f` holds source layer `LAYERS[f]` (the table above).
pub const LAYERS: [usize; 7] = [0, 3, 26, 27, 54, 55, 78];

/// The width of a routed expert, and of the shared one, in the fixture: one super-block of 256
/// values, the least every i-quant and K-quant packs.
pub const EXPERT_FF: usize = 256;

/// What a source layer is to the cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Kind {
    part: Part,
    dense: bool,
    full_indexer: bool,
}

/// The part of the trunk a layer is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    BeforeLoop,
    Loop,
    AfterLoop,
    NextToken,
}

/// The kinds of [`LAYERS`], layer by layer.
const KINDS: [Kind; 7] = {
    const fn kind(part: Part, dense: bool, full_indexer: bool) -> Kind {
        Kind {
            part,
            dense,
            full_indexer,
        }
    }
    [
        kind(Part::BeforeLoop, true, true),
        kind(Part::BeforeLoop, false, false),
        kind(Part::Loop, false, true),
        kind(Part::Loop, false, false),
        kind(Part::AfterLoop, false, true),
        kind(Part::AfterLoop, false, false),
        kind(Part::NextToken, false, true),
    ]
};

/// The kind of layer `l` of `src`; `None` past its layers.
fn kind_of(src: &Hparams, l: usize) -> Option<Kind> {
    let part = if l >= src.n_trunk + src.n_nextn {
        return None;
    } else if l >= src.n_trunk {
        Part::NextToken
    } else if l >= src.region.end {
        Part::AfterLoop
    } else if l >= src.region.start {
        Part::Loop
    } else {
        Part::BeforeLoop
    };
    Some(Kind {
        part,
        dense: l < src.dense_lead,
        full_indexer: src.runs_indexer(l),
    })
}

/// The hyperparameters the fixture cut from `src` must read as: the source's, with [`LAYERS`]' own
/// indexer flags and dense lead, the loop over the fixture's loop layers and the experts
/// [`EXPERT_FF`] wide. The facts line up as the source's own.
///
/// # Errors
/// A source whose layer is not of the kind the table gives it, by layer: a cut that lost a kind
/// would pass a gate that no longer runs it.
pub fn cut_of(src: &Hparams) -> Result<Hparams, FixtureError> {
    for (f, (&l, want)) in LAYERS.iter().zip(&KINDS).enumerate() {
        let got = kind_of(src, l);
        if got != Some(*want) {
            return Err(FixtureError::Mismatch {
                what: "the layer map".into(),
                detail: format!(
                    "source layer {l} (fixture {f}) is {got:?}, the cut keeps it {want:?}"
                ),
            });
        }
    }
    let count = |part| KINDS.iter().filter(|k| k.part == part).count();
    let start = count(Part::BeforeLoop);
    let end = start + count(Part::Loop);
    let n_trunk = end + count(Part::AfterLoop);
    Ok(Hparams {
        n_trunk,
        n_nextn: count(Part::NextToken),
        indexer_full: KINDS[..n_trunk].iter().map(|k| k.full_indexer).collect(),
        dense_lead: KINDS.iter().filter(|k| k.dense).count(),
        expert_ff: EXPERT_FF,
        region: Region {
            start,
            end,
            ..src.region
        },
        ..src.clone()
    })
}

/// Synthetic headers of `glm_loop` files, for this family's tests: the keys and the tensors a set
/// of hyperparameters names, zero-filled.
#[cfg(test)]
pub(crate) mod header {
    use gguf::Split;

    use super::super::hparams::{ARCH, Hparams, Region};
    use super::super::names;
    use crate::arch::names::blk;
    use crate::arch::synthetic::{Ty, V, header_typed};

    /// A key and its value.
    pub(crate) type Kv = Vec<(&'static str, V)>;
    /// A tensor's name, dims and type.
    pub(crate) type Tensors = Vec<(String, Vec<u64>, Ty)>;

    /// The template's markers the parsers are named by.
    pub(crate) const TEMPLATE: &str = "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}\
         </arg_value></tool_call>{{ '<think>' + reasoning_content + '</think>' }}<|assistant|><think>";

    /// The released model's hyperparameters.
    pub(crate) fn released() -> Hparams {
        Hparams {
            n_trunk: 78,
            n_nextn: 1,
            n_embd: 6144,
            n_ctx: 1_048_576,
            n_vocab: 154_880,
            rms_eps: 1e-5,
            idx_norm_eps: 1e-6,
            n_head: 64,
            q_lora: 2048,
            kv_lora: 512,
            head_k: 256,
            head_v: 256,
            rope_dims: 64,
            rope_base: 8e6,
            indexer_full: (0..78).map(|l| l < 2 || l % 4 == 2).collect(),
            indexer_heads: 32,
            indexer_d: 128,
            indexer_top_k: 2048,
            dense_lead: 3,
            dense_ff: 12_288,
            n_expert: 256,
            n_used: 8,
            expert_ff: 2048,
            n_shared: 1,
            weights_scale: 2.5,
            region: Region {
                start: 26,
                end: 54,
                walks: 2,
                window: 128,
            },
            defaults: Vec::new(),
        }
    }

    /// The architecture's keys of a file of `hp`.
    pub(crate) fn keys(hp: &Hparams) -> Kv {
        let u = |v: usize| V::U32(v as u32);
        let pairs = hp.rope_dims as i32 / 2;
        let time = pairs / 4;
        let rest = pairs - time;
        vec![
            ("block_count", u(hp.n_trunk + hp.n_nextn)),
            ("nextn_predict_layers", u(hp.n_nextn)),
            ("context_length", u(hp.n_ctx)),
            ("embedding_length", u(hp.n_embd)),
            ("vocab_size", u(hp.n_vocab)),
            ("attention.head_count", u(hp.n_head)),
            ("attention.head_count_kv", u(1)),
            ("attention.key_length", u(hp.kv_lora + hp.rope_dims)),
            ("attention.value_length", u(hp.kv_lora)),
            ("attention.q_lora_rank", u(hp.q_lora)),
            ("attention.kv_lora_rank", u(hp.kv_lora)),
            ("attention.key_length_mla", u(hp.head_k)),
            ("attention.value_length_mla", u(hp.head_v)),
            ("attention.layer_norm_rms_epsilon", V::F32(hp.rms_eps)),
            ("attention.layer_norm_epsilon", V::F32(hp.idx_norm_eps)),
            ("attention.sliding_window", u(hp.region.window)),
            ("attention.indexer.head_count", u(hp.indexer_heads)),
            ("attention.indexer.key_length", u(hp.indexer_d)),
            ("attention.indexer.top_k", u(hp.indexer_top_k)),
            ("attention.indexer.types", V::Bools(hp.indexer_full.clone())),
            ("attention.indexer.rope_last", V::Bool(true)),
            ("rope.dimension_count", u(hp.rope_dims)),
            (
                "rope.dimension_sections",
                V::I32s(vec![time, rest / 2, rest - rest / 2, 0]),
            ),
            ("rope.freq_base", V::F32(hp.rope_base)),
            ("leading_dense_block_count", u(hp.dense_lead)),
            ("feed_forward_length", u(hp.dense_ff)),
            ("expert_count", u(hp.n_expert)),
            ("expert_used_count", u(hp.n_used)),
            ("expert_feed_forward_length", u(hp.expert_ff)),
            ("expert_shared_count", u(hp.n_shared)),
            ("expert_gating_func", u(2)),
            ("expert_weights_norm", V::Bool(true)),
            ("expert_weights_scale", V::F32(hp.weights_scale)),
            ("loop.start", u(hp.region.start)),
            ("loop.end", u(hp.region.end)),
            ("loop.count", u(hp.region.walks)),
        ]
    }

    /// `keys` with `key` set to `v`, or without it.
    pub(crate) fn with_key(mut keys: Kv, key: &'static str, v: Option<V>) -> Kv {
        keys.retain(|(k, _)| *k != key);
        keys.extend(v.map(|v| (key, v)));
        keys
    }

    /// The types a file's matrices are of; its norms, routers and gates are F32, and the keys'
    /// up-projection Q8_0.
    #[derive(Clone, Copy)]
    pub(crate) struct Mix {
        pub(crate) gate_up: Ty,
        pub(crate) down: Ty,
        /// Every projection, the shared experts and the dense lead.
        pub(crate) trunk: Ty,
        pub(crate) head: Ty,
        pub(crate) embed: Ty,
    }

    /// The tensors of a file of `hp`, in the reader's dims.
    pub(crate) fn tensors(hp: &Hparams, mix: &Mix) -> Tensors {
        let ty = |stem: &str, dims: &[u64]| match stem {
            names::FFN_GATE_EXPS | names::FFN_UP_EXPS => mix.gate_up,
            names::FFN_DOWN_EXPS => mix.down,
            names::FFN_GATE_INP => Ty::F32,
            // Rows of the unrotated key values, 192 in the released model: no whole block of 256.
            names::ATTN_K_B => Ty::Q8_0,
            _ if dims.len() == 1 => Ty::F32,
            _ => mix.trunk,
        };
        let mut out: Tensors = hp
            .want_model()
            .into_iter()
            .map(|(name, dims)| {
                let ty = if name == names::output() {
                    mix.head
                } else if name == names::token_embd() {
                    mix.embed
                } else {
                    Ty::F32
                };
                (name, dims, ty)
            })
            .collect();
        for l in 0..hp.n_trunk + hp.n_nextn {
            out.extend(hp.want(l).into_iter().map(|(stem, dims)| {
                let ty = ty(stem, &dims);
                (blk(l, stem), dims, ty)
            }));
        }
        out
    }

    /// Every matrix Q8_0.
    pub(crate) const Q8: Mix = Mix {
        gate_up: Ty::Q8_0,
        down: Ty::Q8_0,
        trunk: Ty::Q8_0,
        head: Ty::Q8_0,
        embed: Ty::Q8_0,
    };

    /// The file of `kv` and `tensors`, opened; the file is removed once its header is read.
    pub(crate) fn open(tag: &str, kv: &Kv, tensors: &Tensors) -> Split {
        let global = [
            ("tokenizer.ggml.pre", V::Str("glm4")),
            ("tokenizer.chat_template", V::Str(TEMPLATE)),
        ];
        open_with(tag, kv, &global, tensors)
    }

    /// [`open`] with the tokenizer's keys as `global` gives them.
    pub(crate) fn open_with(tag: &str, kv: &Kv, global: &[(&str, V)], tensors: &Tensors) -> Split {
        let path = header_typed(&format!("glm_loop-{tag}"), ARCH, kv, global, tensors);
        let split = Split::open(&path);
        std::fs::remove_file(&path).expect("removes the header");
        split.expect("opens")
    }

    /// The Q8_0 file of `hp`.
    pub(crate) fn file(tag: &str, hp: &Hparams) -> Split {
        open(tag, &keys(hp), &tensors(hp, &Q8))
    }
}

#[cfg(test)]
mod tests {
    use super::header::{file, released};
    use super::*;

    /// The cut of the released model is six trunk layers and the next-token one, two a part, a full
    /// and a shared indexer in each, and a file of it reads back as the statement. Mutants: the
    /// loop's bounds left at the source's, or [`EXPERT_FF`] not applied, fail the read-back's dims.
    #[test]
    fn the_cut_reads_back_as_its_statement() {
        let cut = cut_of(&released()).expect("the released model has every kind");
        assert_eq!((cut.n_trunk, cut.n_nextn, cut.dense_lead), (6, 1, 1));
        assert_eq!((cut.region.start, cut.region.end), (2, 4));
        assert_eq!(cut.indexer_full, [true, false, true, false, true, false]);
        assert_eq!(
            (0..7).map(|l| cut.list_layer(l)).collect::<Vec<_>>(),
            [0, 0, 2, 2, 4, 4, 6]
        );
        let read = Hparams::read(&file("cut", &cut)).expect("the cut reads");
        assert_eq!(
            Hparams {
                defaults: Vec::new(),
                ..read
            },
            cut
        );
    }

    /// A source whose layer changed kind is refused by the layer: the first layer after the loop
    /// sharing an indexer, a dense lead one layer longer, and no next-token layer.
    #[test]
    fn a_source_that_lost_a_kind_is_refused() {
        let base = released();
        let mut shared = base.clone();
        shared.indexer_full[54] = false;
        let dense = Hparams {
            dense_lead: 4,
            ..base.clone()
        };
        let stripped = Hparams { n_nextn: 0, ..base };
        for (src, layer) in [(shared, 54), (dense, 3), (stripped, 78)] {
            let e = cut_of(&src).expect_err("a kind is gone").to_string();
            assert!(e.contains(&format!("source layer {layer} ")), "{e}");
        }
    }
}
