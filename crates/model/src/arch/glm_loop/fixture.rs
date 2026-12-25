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

use std::borrow::Cow;
use std::io::Read;
use std::path::Path;

use gguf::quant::GgmlType;
use gguf::write::{Layout, SPLIT_KEYS, TensorDecl, Writer, split_kvs};
use gguf::{Split, Value, shard_suffix};

use super::hparams::{ARCH, ARCH_LLAMA_CPP, Dialect, Hparams, INDEX_NORM_EPS, Region};
use super::names;
use crate::arch::mistrallarge4::rows::rope_rows_to_tail;
use crate::arch::names::blk;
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

/// The keys of a [`Dialect::Bloomery`] file that a [`Dialect::LlamaCpp`] file does not hold.
const OURS_ALONE: [&str; 3] = [
    "nextn_predict_layers",
    "attention.indexer.rope_last",
    "attention.layer_norm_epsilon",
];

/// The word and key prefix of a file in `form`.
fn word(form: Dialect) -> &'static str {
    match form {
        Dialect::Bloomery => ARCH,
        Dialect::LlamaCpp => ARCH_LLAMA_CPP,
    }
}

/// What [`write_form`] writes of a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    /// The trunk, in this form, the other of the family's two. In llama.cpp's converter's: the
    /// family's other word before each key, no next-token layer, each index head's roped values first,
    /// and the damp gates under their own names as BF16. In this workspace's: the reverse, the gates
    /// F32 and the keys only it holds stated. Every other tensor keeps its type and bytes, so the two
    /// files are one model and a program reads the same bits from both.
    Trunk(Dialect),
    /// The next-token layer alone, every key, name and byte the source's own.
    NextToken,
}

/// Where [`write_form`] writes, and what its header states beside the source's.
#[derive(Clone, Copy, Debug)]
pub struct Output<'a> {
    /// The file; with `shard_bytes`, what stands before its shards' suffixes.
    pub path: &'a Path,
    /// The most tensor bytes a shard holds; a larger tensor is one alone. `None` is one unsplit file.
    pub shard_bytes: Option<u64>,
    /// Keys stated last, each in place of the source's of its name; one with no value is left out.
    pub header: &'a [(String, Option<Value>)],
}

/// `keep` of `src` written to `out`, file by file. A file takes its name when its last byte is on
/// disk; one that has it already is kept when its header and length are the ones this call gives it, so
/// a stopped run goes on after its last whole file. `done` hears of each, and whether it was kept.
///
/// # Errors
/// A source of the form asked for already, one whose index heads are not in its form's order or one
/// with no next-token layer to keep, a damp gate that BF16 rounds or of another type, a key left out
/// that the source does not hold, a file of another header under an output's name, and a file that does
/// not write.
pub fn write_form(
    src: &Split,
    keep: Keep,
    out: &Output,
    done: &mut dyn FnMut(&Path, bool),
) -> Result<(), FixtureError> {
    let hp = Hparams::read(src)?;
    let form = match keep {
        Keep::Trunk(form) => form,
        Keep::NextToken => hp.dialect,
    };
    let turned = hp.index_rope_last != (hp.dialect == Dialect::Bloomery);
    if turned || (keep != Keep::NextToken && hp.dialect == form) {
        return Err(FixtureError::Architecture {
            got: src.architecture().map(str::to_owned),
            want: match form {
                Dialect::Bloomery => ARCH_LLAMA_CPP,
                Dialect::LlamaCpp => ARCH,
            },
        });
    }
    let keys = keys_of(src, &hp, keep, out.header)?;
    let mut held = Vec::new();
    for (shard, t) in src.iter_tensors() {
        let layer = t
            .name
            .strip_prefix("blk.")
            .and_then(|r| r.split('.').next());
        let past = layer.is_some_and(|l| l.parse().is_ok_and(|l: usize| l >= hp.n_trunk));
        if past != (keep == Keep::NextToken) {
            continue;
        }
        let bytes = src.shard(shard).expect("a tensor's own shard").data(t)?;
        held.push((t, bytes));
    }
    if held.is_empty() {
        return Err(FixtureError::NoSourceLayer {
            layer: hp.n_trunk,
            n_layer: hp.n_trunk + hp.n_nextn,
        });
    }
    let forms: Vec<_> = held
        .iter()
        .map(|(t, bytes)| {
            let (name, ty, bytes) = match keep {
                Keep::Trunk(form) => tensor_in(form, &hp, (&t.name, t.ty), bytes)?,
                Keep::NextToken => (t.name.clone(), t.ty, Cow::Borrowed(*bytes)),
            };
            let decl = TensorDecl {
                name,
                dims: t.dims.clone(),
                type_id: ty.as_u32(),
                nbytes: bytes.len() as u64,
            };
            Ok((decl, bytes))
        })
        .collect::<Result<_, FixtureError>>()?;
    let Some(cap) = out.shard_bytes else {
        let kept = write_file(out.path, &keys, &forms)?;
        done(out.path, kept);
        return Ok(());
    };
    let mut sum = 0;
    let shards: Vec<_> = forms
        .chunk_by(|(a, _), (b, _)| {
            sum += a.nbytes;
            let fits = sum + b.nbytes <= cap;
            if !fits {
                sum = 0;
            }
            fits
        })
        .collect();
    let count = |n: usize, what: &str| {
        u16::try_from(n).map_err(|_| FixtureError::Metadata {
            key: what.to_owned(),
            detail: format!("{n} is past the key's 16 bits"),
        })
    };
    let n = count(shards.len(), "split.count")?;
    let mut keys = Some(keys);
    for (i, shard) in (0..n).zip(shards) {
        let mut keys = keys.take().unwrap_or_default();
        keys.extend(split_kvs(i, n, forms.len() as i32));
        let mut path = out.path.as_os_str().to_owned();
        path.push(shard_suffix(i.into(), n.into()));
        let kept = write_file(path.as_ref(), &keys, shard)?;
        done(path.as_ref(), kept);
    }
    Ok(())
}

/// The header of `keep` of `src`, a file of `hp`, with `header`'s keys stated or left out; the keys of
/// a split are the writer's.
fn keys_of(
    src: &Split,
    hp: &Hparams,
    keep: Keep,
    header: &[(String, Option<Value>)],
) -> Result<Vec<(String, Value)>, FixtureError> {
    let held = src.iter_kv().filter(|(k, _)| !SPLIT_KEYS.contains(k));
    let mut keys: Vec<(String, Value)> = match keep {
        Keep::Trunk(form) => held.filter_map(|(k, v)| key_in(form, hp, k, v)).collect(),
        Keep::NextToken => held.map(|(k, v)| (k.to_owned(), v.clone())).collect(),
    };
    if keep == Keep::Trunk(Dialect::Bloomery) {
        let own = [Value::U32(0), Value::Bool(true), Value::F32(INDEX_NORM_EPS)];
        let own = OURS_ALONE.iter().zip(own);
        keys.extend(own.map(|(k, v)| (format!("{ARCH}.{k}"), v)));
    }
    for (key, v) in header {
        let before = keys.len();
        keys.retain(|(k, _)| k != key);
        match v {
            Some(v) => keys.push((key.clone(), v.clone())),
            None if keys.len() == before => {
                return Err(FixtureError::Metadata {
                    key: key.clone(),
                    detail: "is to be left out, and the source does not hold it".into(),
                });
            }
            None => {}
        }
    }
    Ok(keys)
}

/// The file of `keys` and `tensors` at `path`, written beside it and renamed when its last byte is on
/// disk; `true` when it stood there already.
fn write_file(
    path: &Path,
    keys: &[(String, Value)],
    tensors: &[(TensorDecl, Cow<[u8]>)],
) -> Result<bool, FixtureError> {
    let io = |op| {
        let path = path.to_owned();
        move |source| FixtureError::Io { path, op, source }
    };
    let write = |source| FixtureError::Write {
        path: path.to_owned(),
        source,
    };
    let decls = tensors.iter().map(|(t, _)| t.clone()).collect();
    let layout = Layout::new(keys, decls).map_err(write)?;
    if path.try_exists().map_err(io("look for"))? {
        let mut file = std::fs::File::open(path).map_err(io("open"))?;
        let mut header = vec![0; layout.header_bytes().len()];
        let whole = file.metadata().map_err(io("stat"))?.len() == layout.file_len();
        if whole {
            file.read_exact(&mut header).map_err(io("read"))?;
        }
        if !whole || header != layout.header_bytes() {
            return Err(FixtureError::Exists {
                path: path.to_owned(),
            });
        }
        return Ok(true);
    }
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    let file = std::fs::File::create(&part).map_err(io("create"))?;
    let mut w = Writer::new(std::io::BufWriter::new(file), layout).map_err(write)?;
    for (t, bytes) in tensors {
        w.tensor(&t.name, bytes).map_err(write)?;
    }
    let file = w.finish().map_err(write)?;
    file.get_ref().sync_all().map_err(io("sync"))?;
    std::fs::rename(&part, path).map_err(io("rename"))?;
    Ok(false)
}

/// Key `k` of a file of `hp` as `form`, the other one, states it; `None` for one it does not hold and
/// for one [`write_form`] states itself.
fn key_in(form: Dialect, hp: &Hparams, k: &str, v: &Value) -> Option<(String, Value)> {
    if k == "general.architecture" {
        return Some((k.to_owned(), Value::String(word(form).to_owned())));
    }
    let own = k.strip_prefix(word(hp.dialect));
    let Some(own) = own.and_then(|r| r.strip_prefix('.')) else {
        return Some((k.to_owned(), v.clone()));
    };
    if OURS_ALONE.contains(&own) {
        return None;
    }
    let v = match (own, v) {
        ("block_count", _) => Value::U32(hp.n_trunk as u32),
        ("attention.indexer.types", Value::Array(of)) => {
            Value::Array(of.iter().take(hp.n_trunk).cloned().collect())
        }
        _ => v.clone(),
    };
    Some((format!("{}.{own}", word(form)), v))
}

/// The name, type and bytes `form`, the other one, holds the tensor `name` of a file of `hp` in.
fn tensor_in<'a>(
    form: Dialect,
    hp: &Hparams,
    (name, ty): (&str, GgmlType),
    bytes: &'a [u8],
) -> Result<(String, GgmlType, Cow<'a, [u8]>), FixtureError> {
    for walk in 0..hp.region.walks {
        if name == names::loop_gate_bias(hp.dialect, walk) {
            let name = names::loop_gate_bias(form, walk);
            return Ok((name, ty, Cow::Borrowed(bytes)));
        }
        if name == names::loop_gate(hp.dialect, walk) {
            let (ty, bytes) = gate_in(form, name, ty, bytes)?;
            return Ok((names::loop_gate(form, walk), ty, Cow::Owned(bytes)));
        }
    }
    let index = [
        (names::INDEXER_ATTN_Q_B, hp.indexer_heads),
        (names::INDEXER_ATTN_K, 1),
        (names::INDEXER_K_NORM_W, 1),
        (names::INDEXER_K_NORM_B, 1),
    ];
    let heads = index
        .iter()
        .find(|(stem, _)| (0..hp.n_trunk).any(|l| name == blk(l, stem)));
    let bytes = match heads {
        Some(&(_, heads)) => {
            // The part a head opens with goes behind the other: the plain rows of this workspace's
            // heads, the roped ones of llama.cpp's.
            let first = match hp.dialect {
                Dialect::Bloomery => hp.indexer_d - hp.rope_dims,
                Dialect::LlamaCpp => hp.rope_dims,
            };
            let row = bytes.len() / (heads * hp.indexer_d);
            let mut moved = bytes.to_vec();
            rope_rows_to_tail(&mut moved, hp.indexer_d * row, first * row);
            Cow::Owned(moved)
        }
        None => Cow::Borrowed(bytes),
    };
    Ok((name.to_owned(), ty, bytes))
}

/// The damp gate `name`'s values as `form` stores them: BF16 in llama.cpp's, F32 in this workspace's.
fn gate_in(
    form: Dialect,
    name: &str,
    ty: GgmlType,
    bytes: &[u8],
) -> Result<(GgmlType, Vec<u8>), FixtureError> {
    let refuse = |detail: String| FixtureError::Tensor {
        name: name.to_owned(),
        detail,
    };
    match (form, ty) {
        (Dialect::LlamaCpp, GgmlType::F32) => {
            let halves = bytes.as_chunks::<4>().0.iter().map(|v| match *v {
                [0, 0, a, b] => Ok([a, b]),
                _ => Err(refuse("a value BF16 does not hold".into())),
            });
            let halves = halves.collect::<Result<Vec<_>, _>>()?;
            Ok((GgmlType::BF16, halves.concat()))
        }
        (Dialect::Bloomery, GgmlType::BF16) => {
            let wide = bytes.as_chunks::<2>().0.iter().map(|&[a, b]| [0, 0, a, b]);
            Ok((GgmlType::F32, wide.collect::<Vec<_>>().concat()))
        }
        _ => Err(refuse(format!("a gate of {ty} in {form:?}'s form"))),
    }
}

/// Synthetic headers of `glm_loop` files, for this family's tests: the keys and the tensors a set
/// of hyperparameters names, zero-filled.
#[cfg(test)]
pub(crate) mod header {
    use gguf::Split;

    use super::super::hparams::{ARCH, ARCH_LLAMA_CPP, Dialect, Hparams, Region};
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
            dialect: Dialect::Bloomery,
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
            index_rope_last: true,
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

    /// The released model as llama.cpp's converter writes it: no next-token layer, the index heads as
    /// the checkpoint lays them out.
    pub(crate) fn released_llama_cpp() -> Hparams {
        Hparams {
            dialect: Dialect::LlamaCpp,
            n_nextn: 0,
            index_rope_last: false,
            ..released()
        }
    }

    /// The architecture's keys of a file of `hp`. A llama.cpp file carries neither the next-token
    /// count, the index heads' order nor the index norm's epsilon.
    pub(crate) fn keys(hp: &Hparams) -> Kv {
        let u = |v: usize| V::U32(v as u32);
        let pairs = hp.rope_dims as i32 / 2;
        let time = pairs / 4;
        let rest = pairs - time;
        let mut keys = vec![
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
            ("attention.indexer.rope_last", V::Bool(hp.index_rope_last)),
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
        ];
        if hp.dialect == Dialect::LlamaCpp {
            keys.retain(|(k, _)| {
                !matches!(
                    *k,
                    "nextn_predict_layers"
                        | "attention.indexer.rope_last"
                        | "attention.layer_norm_epsilon"
                )
            });
        }
        keys
    }

    /// `keys` with `key` set to `v`, or without it.
    pub(crate) fn with_key(mut keys: Kv, key: &'static str, v: Option<V>) -> Kv {
        keys.retain(|(k, _)| *k != key);
        keys.extend(v.map(|v| (key, v)));
        keys
    }

    /// The types a file's matrices are of; its norms and routers are F32, and the keys'
    /// up-projection Q8_0.
    #[derive(Clone, Copy)]
    pub(crate) struct Mix {
        pub(crate) gate: Ty,
        pub(crate) up: Ty,
        pub(crate) down: Ty,
        /// Every projection, the shared experts and the dense lead.
        pub(crate) trunk: Ty,
        /// The values' per-head up-projection.
        pub(crate) v_b: Ty,
        /// The loop's damp gates, biases aside.
        pub(crate) damp: Ty,
        pub(crate) head: Ty,
        pub(crate) embed: Ty,
    }

    /// The tensors of a file of `hp`, in the reader's dims.
    pub(crate) fn tensors(hp: &Hparams, mix: &Mix) -> Tensors {
        let ty = |stem: &str, dims: &[u64]| match stem {
            names::FFN_GATE_EXPS => mix.gate,
            names::FFN_UP_EXPS => mix.up,
            names::FFN_DOWN_EXPS => mix.down,
            names::FFN_GATE_INP => Ty::F32,
            // The one form the body reads the keys' heads in.
            names::ATTN_K_B => Ty::Q8_0,
            names::ATTN_V_B => mix.v_b,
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
                } else if (0..hp.region.walks).any(|c| name == names::loop_gate(hp.dialect, c)) {
                    mix.damp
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
        gate: Ty::Q8_0,
        up: Ty::Q8_0,
        down: Ty::Q8_0,
        trunk: Ty::Q8_0,
        v_b: Ty::Q8_0,
        damp: Ty::F32,
        head: Ty::Q8_0,
        embed: Ty::Q8_0,
    };

    /// The file of `kv` and `tensors`, opened; the file is removed once its header is read.
    pub(crate) fn open(tag: &str, kv: &Kv, tensors: &Tensors) -> Split {
        open_in(Dialect::Bloomery, tag, kv, tensors)
    }

    /// [`open`] of a file under `dialect`'s architecture word.
    pub(crate) fn open_in(dialect: Dialect, tag: &str, kv: &Kv, tensors: &Tensors) -> Split {
        let global = [
            ("tokenizer.ggml.pre", V::Str("glm4")),
            ("tokenizer.chat_template", V::Str(TEMPLATE)),
        ];
        open_as(dialect, tag, kv, &global, tensors)
    }

    /// [`open`] with the tokenizer's keys as `global` gives them.
    pub(crate) fn open_with(tag: &str, kv: &Kv, global: &[(&str, V)], tensors: &Tensors) -> Split {
        open_as(Dialect::Bloomery, tag, kv, global, tensors)
    }

    fn open_as(
        dialect: Dialect,
        tag: &str,
        kv: &Kv,
        global: &[(&str, V)],
        tensors: &Tensors,
    ) -> Split {
        let word = match dialect {
            Dialect::Bloomery => ARCH,
            Dialect::LlamaCpp => ARCH_LLAMA_CPP,
        };
        let path = header_typed(&format!("glm_loop-{tag}"), word, kv, global, tensors);
        let split = Split::open(&path);
        std::fs::remove_file(&path).expect("removes the header");
        split.expect("opens")
    }

    /// The Q8_0 file of `hp`.
    pub(crate) fn file(tag: &str, hp: &Hparams) -> Split {
        open_in(hp.dialect, tag, &keys(hp), &tensors(hp, &Q8))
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

#[cfg(test)]
mod form_tests {
    use super::header::{Q8, keys, released, tensors};
    use super::*;
    use crate::arch::synthetic::{V, header_typed};

    /// The cut in small widths, every value of its file one of its place.
    fn small() -> (Hparams, Split) {
        let hp = Hparams {
            n_embd: 256,
            n_head: 2,
            indexer_d: 192,
            dense_ff: 256,
            n_expert: 16,
            ..cut_of(&released()).expect("cuts")
        };
        let global = [("tokenizer.ggml.pre", V::Str("glm4"))];
        let path = header_typed(
            "glm_loop-forms",
            ARCH,
            &keys(&hp),
            &global,
            &tensors(&hp, &Q8),
        );
        let base = Split::open(&path)
            .expect("opens")
            .shard(0)
            .expect("one")
            .data_base() as usize;
        let mut file = std::fs::read(&path).expect("reads");
        for (i, w) in file[base..].as_chunks_mut::<4>().0.iter_mut().enumerate() {
            // A half of zeros below, so each word is an f32 that BF16 holds.
            let v = (i as u32).wrapping_mul(0x9e37_79b1) & 0x7fff_0000;
            w.copy_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&path, file).expect("writes");
        let split = Split::open(&path).expect("opens");
        std::fs::remove_file(&path).expect("removes");
        (hp, split)
    }

    fn bytes<'a>(split: &'a Split, name: &str) -> (GgmlType, &'a [u8]) {
        let (s, t) = split.find(name).unwrap_or_else(|| panic!("{name}"));
        (
            t.ty,
            split
                .shard(s)
                .expect("its shard")
                .data(t)
                .expect("inside the file"),
        )
    }

    fn write(src: &Split, keep: Keep, path: &Path) -> Result<(), FixtureError> {
        let out = Output {
            path,
            shard_bytes: None,
            header: &[],
        };
        write_form(src, keep, &out, &mut |_, _| {})
    }

    /// A file written in the other form reads as the same model: its keys by the other word, no
    /// next-token layer, the gates' values widened from BF16, the index heads' rows moved by the
    /// load's own rule back to this form's, and every other tensor's type and bytes. Written back,
    /// the trunk's every tensor is the first file's. A gate BF16 rounds and a file of the form asked for
    /// are refused by name. Mutants: the roped rows moved by the
    /// roped width in place of the plain one; one gate written under the other's name; the trunk's
    /// last layer dropped with the next-token one.
    #[test]
    fn the_other_form_is_the_same_model() {
        let (hp, ours) = small();
        let out = std::env::temp_dir().join(format!("bloomery-{}-forms.gguf", std::process::id()));
        write(&ours, Keep::Trunk(Dialect::LlamaCpp), &out).expect("writes");
        let theirs = Split::open(&out).expect("opens");
        let again = Keep::Trunk(Dialect::LlamaCpp);
        let again = write(&theirs, again, &out.with_extension("again"));
        std::fs::remove_file(&out).expect("removes");
        write(&theirs, Keep::Trunk(Dialect::Bloomery), &out).expect("writes back");
        let back = Split::open(&out).expect("opens");
        std::fs::remove_file(&out).expect("removes");
        assert!(
            matches!(again, Err(FixtureError::Architecture { .. })),
            "{again:?}"
        );
        assert_eq!(theirs.architecture(), Some(ARCH_LLAMA_CPP));
        let read = Hparams::read(&theirs).expect("reads");
        assert_eq!((read.n_nextn, read.index_rope_last), (0, false));
        let same = Hparams {
            dialect: hp.dialect,
            n_nextn: hp.n_nextn,
            index_rope_last: true,
            defaults: Vec::new(),
            ..read
        };
        assert_eq!(same, hp);
        let mut held = 0;
        for (_, t) in ours.iter_tensors() {
            if t.name.starts_with(&format!("blk.{}.", hp.n_trunk)) {
                assert!(theirs.find(&t.name).is_none(), "{}", t.name);
                continue;
            }
            held += 1;
            let (ty, want) = bytes(&ours, &t.name);
            assert_eq!(bytes(&back, &t.name), (ty, want), "{} written back", t.name);
            if let Some(gate) = t.name.strip_prefix("loop_gate.") {
                let (got_ty, got) = bytes(&theirs, &format!("loop_gate_{gate}"));
                if gate.ends_with(".bias") {
                    assert_eq!((got_ty, got), (ty, want), "{gate}");
                    continue;
                }
                assert_eq!(got_ty, GgmlType::BF16, "{gate}");
                let wide: Vec<u8> = got.chunks(2).flat_map(|h| [0, 0, h[0], h[1]]).collect();
                assert_eq!(wide, want, "{gate}");
                continue;
            }
            let (got_ty, got) = bytes(&theirs, &t.name);
            assert_eq!(got_ty, ty, "{}", t.name);
            if t.name.contains(".indexer.attn_") || t.name.contains(".indexer.k_norm.") {
                let heads = if t.name.contains("attn_q_b") {
                    hp.indexer_heads
                } else {
                    1
                };
                let row = got.len() / (heads * hp.indexer_d);
                let mut moved = got.to_vec();
                assert_ne!(got, want, "{}", t.name);
                rope_rows_to_tail(&mut moved, hp.indexer_d * row, hp.rope_dims * row);
                assert_eq!(moved, want, "{}", t.name);
            } else {
                assert_eq!(got, want, "{}", t.name);
            }
        }
        assert_eq!(theirs.iter_tensors().count(), held);
        assert_eq!(back.iter_tensors().count(), held);
        let of_back = Hparams {
            defaults: Vec::new(),
            ..Hparams::read(&back).expect("reads")
        };
        assert_eq!(
            of_back,
            Hparams {
                n_nextn: 0,
                ..hp.clone()
            }
        );
        let gate = names::loop_gate(Dialect::Bloomery, 1);
        let e = tensor_in(
            Dialect::LlamaCpp,
            &hp,
            (&gate, GgmlType::F32),
            &[1, 0, 0, 0],
        );
        assert!(e.is_err_and(|e| e.to_string().contains(&gate)));
    }

    /// A run of [`write_form`] with a cap: what it reported of each file, by name.
    fn shards(
        src: &Split,
        stem: &Path,
        cap: u64,
        header: &[(String, Option<Value>)],
    ) -> Result<Vec<(std::path::PathBuf, bool)>, FixtureError> {
        let out = Output {
            path: stem,
            shard_bytes: Some(cap),
            header,
        };
        let mut told = Vec::new();
        let keep = Keep::Trunk(Dialect::LlamaCpp);
        write_form(src, keep, &out, &mut |p, kept| {
            told.push((p.to_owned(), kept));
        })?;
        Ok(told)
    }

    /// Written under a cap, the trunk is a split: every shard at most the cap, the tensors in one
    /// file's order and bytes, the header with its edits in the first alone and the split's keys in
    /// each. A second run keeps every finished file and writes the one that is gone; one that would give
    /// a finished file another header is refused by that file. Mutants: the cap's sum not started
    /// again at a new shard; a finished file kept by its length alone.
    #[test]
    fn a_split_goes_on_where_it_stopped() {
        let (_, ours) = small();
        let dir = std::env::temp_dir().join(format!("bloomery-{}-split", std::process::id()));
        std::fs::create_dir_all(&dir).expect("makes the directory");
        let whole = dir.join("whole.gguf");
        write(&ours, Keep::Trunk(Dialect::LlamaCpp), &whole).expect("writes");
        let whole = Split::open(&whole).expect("opens");
        let largest = whole.iter_tensors().map(|(_, t)| t.nbytes).max();
        let cap = largest.expect("a tensor");
        let key = |k: &str| k.to_owned();
        let header = [
            (key("tokenizer.ggml.pre"), None),
            (key("general.name"), Some(Value::String("a name".into()))),
        ];
        let stem = dir.join("m");
        let told = shards(&ours, &stem, cap, &header).expect("writes the shards");
        assert!(told.len() > 2 && told.iter().all(|(_, kept)| !kept));
        let split = Split::open(&told[0].0).expect("opens the split");
        assert_eq!(split.shard_count(), told.len());
        for i in 0..told.len() {
            let shard = split.shard(i).expect("a shard");
            let sum: u64 = shard.iter_tensors().map(|t| t.nbytes).sum();
            assert!(sum <= cap, "shard {i}: {sum}");
            let next = split.shard(i + 1).and_then(|s| s.tensor(0));
            assert!(next.is_none_or(|t| sum + t.nbytes > cap), "shard {i}");
            let keys: Vec<_> = shard.iter_kv().map(|(k, _)| k).collect();
            assert_eq!(keys[keys.len() - 3..], SPLIT_KEYS);
            assert_eq!(keys.len() == 3, i > 0, "shard {i}: {keys:?}");
            assert_eq!(shard.value("split.no"), Some(&Value::U16(i as u16)));
        }
        assert_eq!(split.value("tokenizer.ggml.pre"), None);
        assert_eq!(split.value("general.name"), header[1].1.as_ref());
        let names =
            |s: &Split| -> Vec<_> { s.iter_tensors().map(|(_, t)| t.name.clone()).collect() };
        assert_eq!(names(&split), names(&whole));
        for name in names(&whole) {
            assert_eq!(bytes(&split, &name), bytes(&whole, &name), "{name}");
        }
        std::fs::remove_file(&told[1].0).expect("removes a shard");
        let again = shards(&ours, &stem, cap, &header).expect("goes on");
        let kept: Vec<_> = again.iter().map(|(_, kept)| *kept).collect();
        assert!(
            kept.iter().enumerate().all(|(i, k)| *k == (i != 1)),
            "{kept:?}"
        );
        let other = [(key("general.name"), Some(Value::String("b name".into())))];
        let other = [header[0].clone(), other[0].clone()];
        let e = shards(&ours, &stem, cap, &other).expect_err("another header");
        assert!(
            matches!(&e, FixtureError::Exists { path } if *path == told[0].0),
            "{e}"
        );
        let absent = [(key("general.none"), None)];
        let e = shards(&ours, &stem, cap, &absent).expect_err("no such key");
        assert!(e.to_string().contains("general.none"), "{e}");
        std::fs::remove_dir_all(&dir).expect("removes the directory");
    }

    /// The next-token layer alone is the source's keys and that layer's tensors, byte for byte; a file
    /// that holds none is refused.
    #[test]
    fn the_next_token_layer_stands_alone() {
        let (hp, ours) = small();
        let dir = std::env::temp_dir().join(format!("bloomery-{}-next", std::process::id()));
        std::fs::create_dir_all(&dir).expect("makes the directory");
        let (next, trunk) = (dir.join("next.gguf"), dir.join("trunk.gguf"));
        write(&ours, Keep::NextToken, &next).expect("writes");
        write(&ours, Keep::Trunk(Dialect::LlamaCpp), &trunk).expect("writes");
        let next = Split::open(&next).expect("opens");
        let none = write(
            &Split::open(&trunk).expect("opens"),
            Keep::NextToken,
            &dir.join("none.gguf"),
        );
        std::fs::remove_dir_all(&dir).expect("removes the directory");
        assert!(
            matches!(none, Err(FixtureError::NoSourceLayer { .. })),
            "{none:?}"
        );
        assert!(next.iter_kv().eq(ours.iter_kv()));
        let blk = format!("blk.{}.", hp.n_trunk);
        let want: Vec<_> = ours
            .iter_tensors()
            .filter(|(_, t)| t.name.starts_with(&blk))
            .collect();
        assert_eq!(next.iter_tensors().count(), want.len());
        for (_, t) in want {
            assert_eq!(bytes(&next, &t.name), bytes(&ours, &t.name), "{}", t.name);
        }
    }
}
