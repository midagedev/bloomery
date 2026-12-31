//! `nemochonk`: the GGUF llama.cpp's converter writes for Mistral 5 (NemoChonk), read as the
//! `mistral5` header a checkpoint folder of the model gives.
//!
//! [`crate::Split::open`] gives such a file under the engine's own words: `general.architecture`
//! is [`CANONICAL`], every key and tensor has the name `model::arch::mistral5` reads, every
//! tensor the order of rows that module names, and the vocabulary is spelled as the folder's
//! `tekken.json` is ([`canonical_vocabulary`]). Nothing past the open knows the file's own words,
//! which [`crate::Split::file_architecture`] keeps for a line that names the file. No byte is
//! copied: a tensor the converter joined, or whose rows it reordered, is a list of runs of the
//! file ([`Place::Runs`]).
//!
//! What the converter does to the checkpoint's tensors, and where the inverse is
//! (`conversion/nemochonk.py` of llama.cpp for all of it):
//!
//! | the converter | here |
//! |---|---|
//! | a mixer and its feed-forward sublayer are one block | the header's own blocks: `layer_pattern` from the arrays |
//! | `hc_*_read` is `sigmoid(read_logit)`, `hc_*_write` `2 sigmoid(write_logit)` | the header holds the factors |
//! | `hc_*_mix` is `diag(1 - max_forget sigmoid(-retention_logit))` | the diagonal; any other value above 0 is refused |
//! | `ssm_a` is `-exp(A_log)` | the header holds the rate |
//! | `attn_k`, `attn_v`, `ssm_beta` of an `M` block: rows `[head][update][width]` to `[update][head][width]` | the rows in the first order ([`Rows::Updates`]) |
//! | `ssm_conv1d` is the q, k and v convolutions, k and v reordered the same way | three tensors |
//!
//! A tensor whose name is not in the tables below is refused by name, and so is a key out of
//! range; a `nemochonk.` key the reader does not know keeps its suffix, so the model's list of
//! unread keys names it. Facts of the checkpoint the converter neither writes nor varies are
//! [`STATED`].

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};

use crate::{Backing, GgmlType, Gguf, LoadError, Place, Renamed, Split, TensorInfo, Value};

/// `general.architecture` of llama.cpp's file.
pub const ARCH: &str = "nemochonk";

/// `general.architecture` of the header the file is read as (`model::arch::mistral5::ARCH`).
pub const CANONICAL: &str = "mistral5";

const ARCHITECTURE: &str = "general.architecture";

/// The checkpoint's facts the file does not hold, by the canonical key's suffix: what
/// `params.json` of both releases (NemoChonk Nano and Flash) says. The converter refuses a
/// checkpoint of another Householder count or clamp, and drops the other four: llama.cpp's graph
/// keeps its K/V rows and its indexer in the types of its own cache.
///
/// - `gdp.num_householder` 3, `squared_relu_tanh_clamp_scale` 16;
/// - `dsa.fp8_kv_cache` and `dsa.fp8_indexer` true, `unemb_logits_in_fp32` true;
/// - `residual_in_fp32` absent, which is bf16 streams: no key.
pub const STATED: &[(&str, Value)] = &[
    ("gdp.householder_steps", Value::U32(3)),
    ("ffn_clamp_scale", Value::F32(16.0)),
    ("attention.fp8_kv_cache", Value::Bool(true)),
    ("indexer.fp8", Value::Bool(true)),
    ("logits_fp32", Value::Bool(true)),
];

/// [`STATED`]'s of a next-token block: `mtp.depth` 3 and `mtp.dsa.fp8_kv_cache` false.
pub const STATED_MTP: &[(&str, Value)] = &[
    ("mtp.depth", Value::U32(3)),
    ("mtp.fp8_kv_cache", Value::Bool(false)),
];

/// The Householder updates a token takes, in `usize`: [`STATED`]'s first.
const UPDATES: u64 = 3;

/// The keys that keep their value, `(the file's suffix, the canonical suffix)`.
const KEYS: &[(&str, &str)] = &[
    ("block_count", "block_count"),
    ("nextn_predict_layers", "nextn_predict_layers"),
    ("context_length", "context_length"),
    ("embedding_length", "embedding_length"),
    ("vocab_size", "vocab_size"),
    (
        "attention.layer_norm_rms_epsilon",
        "attention.layer_norm_rms_epsilon",
    ),
    ("attention.head_count", "attention.head_count"),
    ("attention.key_length", "attention.key_length"),
    ("attention.indexer.head_count", "indexer.head_count"),
    ("attention.indexer.key_length", "indexer.key_length"),
    ("attention.indexer.top_k", "indexer.top_k"),
    ("attention.layer_norm_epsilon", "indexer.layer_norm_epsilon"),
    ("ssm.group_count", "gdp.head_count"),
    ("ssm.time_step_rank", "gdp.head_count_v"),
    ("ssm.state_size", "gdp.key_length"),
    ("ssm.conv_kernel", "gdp.conv_kernel"),
    ("ssm.decay_min", "gdp.decay_floor"),
    ("expert_count", "expert_count"),
    ("expert_used_count", "expert_used_count"),
    ("expert_shared_count", "expert_shared_count"),
    ("expert_weights_scale", "expert_weights_scale"),
    ("expert_weights_norm", "expert_weights_norm"),
    ("expert_gating_func", "expert_gating_func"),
    ("moe_latent_size", "moe_latent_size"),
    ("router_bias_space", "expert_bias_space"),
    ("hyper_connection.count", "residual.streams"),
];

/// The keys [`Header::read`] turns into others: the per-block arrays, the widths that repeat
/// another key, and the rotary base no block of the model reads (`params.json` `nope`).
const TURNED: &[&str] = &[
    "feed_forward_length",
    "expert_feed_forward_length",
    "attention.head_count_kv",
    "attention.value_length",
    "ssm.inner_size",
    "rope.freq_base",
];

/// Which rows of the file's tensor a canonical tensor is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rows {
    /// The file's tensor as it is.
    Same,
    /// Rows the file keeps `[update][head][width]`, given `[head][update][width]`.
    Updates,
    /// The diagonal of an F32 square, whose other values are 0.
    Diagonal,
}

/// A tensor of the file and what it is in the canonical header.
type Row = (&'static str, &'static str, Rows);

/// The model's tensors.
const MODEL: &[(&str, &str)] = &[
    ("token_embd.weight", "token_embd.weight"),
    ("output.weight", "output.weight"),
    ("output_norm.weight", "output_norm.weight"),
    ("hc_head_read.weight", "hc_head_read.weight"),
];

/// Every block's mixer connection.
const MIXER: &[Row] = &[
    ("attn_norm.weight", "attn_norm.weight", Rows::Same),
    ("hc_attn_read.weight", "hc_attn_read.weight", Rows::Same),
    ("hc_attn_write.weight", "hc_attn_write.weight", Rows::Same),
    ("hc_attn_mix.weight", "hc_attn_keep.weight", Rows::Diagonal),
];

/// An `M` block's mixer.
const GDP: &[Row] = &[
    ("attn_q.weight", "gdp_q.weight", Rows::Same),
    ("attn_k.weight", "gdp_k.weight", Rows::Updates),
    ("attn_v.weight", "gdp_v.weight", Rows::Updates),
    ("attn_gate.weight", "gdp_z.weight", Rows::Same),
    ("attn_output.weight", "gdp_out.weight", Rows::Same),
    ("ssm_alpha.weight", "gdp_decay.weight", Rows::Same),
    ("ssm_beta.weight", "gdp_beta.weight", Rows::Updates),
    ("ssm_a.weight", "gdp_rate.weight", Rows::Same),
    ("ssm_dt.bias", "gdp_dt.bias", Rows::Same),
    ("ssm_norm.weight", "gdp_out_norm.weight", Rows::Same),
];

/// An `M` block's joined convolutions, and the three tensors they are.
const CONV: (&str, [&str; 3]) = (
    "ssm_conv1d.weight",
    [
        "gdp_q_conv.weight",
        "gdp_k_conv.weight",
        "gdp_v_conv.weight",
    ],
);

/// A `*` block's mixer.
const ATTENTION: &[Row] = &[
    ("attn_q.weight", "attn_q.weight", Rows::Same),
    ("attn_k.weight", "attn_k.weight", Rows::Same),
    ("attn_v.weight", "attn_v.weight", Rows::Same),
    ("attn_output.weight", "attn_output.weight", Rows::Same),
    ("indexer.attn_q_b.weight", "indexer_q_b.weight", Rows::Same),
    ("indexer.attn_k.weight", "indexer_k.weight", Rows::Same),
    ("indexer.proj.weight", "indexer_w.weight", Rows::Same),
    ("indexer.q_norm.weight", "indexer_q_norm.weight", Rows::Same),
    ("indexer.q_norm.bias", "indexer_q_norm.bias", Rows::Same),
    ("indexer.k_norm.weight", "indexer_k_norm.weight", Rows::Same),
    ("indexer.k_norm.bias", "indexer_k_norm.bias", Rows::Same),
];

/// The connection of a block with a feed-forward sublayer.
const FFN: &[Row] = &[
    ("ffn_norm.weight", "ffn_norm.weight", Rows::Same),
    ("hc_ffn_read.weight", "hc_ffn_read.weight", Rows::Same),
    ("hc_ffn_write.weight", "hc_ffn_write.weight", Rows::Same),
    ("hc_ffn_mix.weight", "hc_ffn_keep.weight", Rows::Diagonal),
];

/// A `-` sublayer.
const DENSE: &[Row] = &[
    ("ffn_up.weight", "ffn_up.weight", Rows::Same),
    ("ffn_down.weight", "ffn_down.weight", Rows::Same),
];

/// An `E` sublayer.
const MOE: &[Row] = &[
    ("ffn_gate_inp.weight", "ffn_gate_inp.weight", Rows::Same),
    ("exp_probs_b.bias", "exp_probs_b.bias", Rows::Same),
    (
        "ffn_latent_down.weight",
        "ffn_latent_down.weight",
        Rows::Same,
    ),
    ("ffn_latent_up.weight", "ffn_latent_up.weight", Rows::Same),
    (
        "ffn_routed_norm.weight",
        "ffn_latent_norm.weight",
        Rows::Same,
    ),
    ("ffn_up_exps.weight", "ffn_up_exps.weight", Rows::Same),
    ("ffn_down_exps.weight", "ffn_down_exps.weight", Rows::Same),
    ("ffn_up_shexp.weight", "ffn_up_shexp.weight", Rows::Same),
    ("ffn_down_shexp.weight", "ffn_down_shexp.weight", Rows::Same),
];

/// The norm of a routed branch that reads the block's first row.
const SHORTCUT_NORM: Row = (
    "ffn_pre_exp_norm.weight",
    "shortcut_norm.weight",
    Rows::Same,
);

/// The streams' read of a trunk block's routed branch.
const SHORTCUT_READ: Row = ("hc_moe_read.weight", "hc_moe_read.weight", Rows::Same);

/// The next-token block's own tensors; it has one stream, so no connection.
const NEXTN: &[Row] = &[
    ("attn_norm.weight", "attn_norm.weight", Rows::Same),
    ("ffn_norm.weight", "ffn_norm.weight", Rows::Same),
    ("nextn.eh_proj.weight", "nextn.eh_proj.weight", Rows::Same),
    ("nextn.enorm.weight", "nextn.enorm.weight", Rows::Same),
    ("nextn.hnorm.weight", "nextn.hnorm.weight", Rows::Same),
    (
        "nextn.shared_head_norm.weight",
        "nextn.shared_head_norm.weight",
        Rows::Same,
    ),
];

/// The tensors a file of the next-token block alone repeats of the trunk's: a trunk that takes
/// the block uses its own.
const REPEATED: &[&str] = &["token_embd.weight", "output.weight"];

fn refused(name: &str, detail: impl Into<String>) -> LoadError {
    LoadError::Relabel {
        arch: ARCH,
        name: name.to_string(),
        detail: detail.into(),
    }
}

/// One block's sublayers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Block {
    /// `M`, against `*`.
    gdp: bool,
    ffn: Option<Ffn>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ffn {
    Dense,
    Moe,
}

/// The file's `nemochonk.` keys, read whole.
struct Header {
    /// Every block, the next-token block among them.
    blocks: Vec<Block>,
    /// The next-token blocks, 0 or 1, the last of `blocks`.
    nextn: usize,
    /// `ssm.group_count`: the heads a reordered tensor's rows are cut by.
    heads: u64,
    /// The rows of the q, k and v convolutions in the joined tensor.
    conv: [u64; 3],
    /// The canonical keys, by suffix, but the next-token block's ([`STATED_MTP`] and its shortcut).
    keys: Vec<(String, Value)>,
}

/// A count of `v`, named `key` in a refusal.
fn count(key: &str, v: &Value) -> Result<u64, LoadError> {
    v.as_unsigned()
        .ok_or_else(|| refused(key, "is not a count"))
}

impl Header {
    fn read(meta: &[(String, Value)]) -> Result<Header, LoadError> {
        let prefix = format!("{ARCH}.");
        let own: HashMap<&str, &Value> = meta
            .iter()
            .filter_map(|(k, v)| Some((k.strip_prefix(&prefix)?, v)))
            .collect();
        let full = |suffix: &str| format!("{prefix}{suffix}");
        let need = |suffix: &str| {
            own.get(suffix)
                .copied()
                .ok_or_else(|| refused(&full(suffix), "is missing from the header"))
        };
        let number = |suffix: &str| -> Result<u64, LoadError> {
            match count(&full(suffix), need(suffix)?)? {
                0 => Err(refused(&full(suffix), "is 0")),
                n => Ok(n),
            }
        };
        let n_blocks = number("block_count")?;
        let nextn = match own.get("nextn_predict_layers") {
            Some(v) => count(&full("nextn_predict_layers"), v)?,
            None => 0,
        };
        if nextn > 1 || nextn >= n_blocks {
            return Err(refused(
                &full("nextn_predict_layers"),
                format!("is {nextn} of {n_blocks} blocks: the draft is one block after the trunk"),
            ));
        }
        // One value a block, 0 where the block has none; every other value of the array is one.
        let per_block = |suffix: &str| -> Result<(Vec<bool>, Option<u64>), LoadError> {
            let key = full(suffix);
            let values = match need(suffix)? {
                Value::Array(items) => items
                    .iter()
                    .map(|v| count(&key, v))
                    .collect::<Result<Vec<_>, _>>()?,
                one => vec![count(&key, one)?; usize::try_from(n_blocks).unwrap_or(0)],
            };
            if values.len() as u64 != n_blocks {
                return Err(refused(
                    &key,
                    format!("holds {} values for {n_blocks} blocks", values.len()),
                ));
            }
            let mut held: Option<u64> = None;
            for &v in values.iter().filter(|&&v| v > 0) {
                if held.is_some_and(|h| h != v) {
                    return Err(refused(
                        &key,
                        format!(
                            "holds {v} beside {}: the blocks that have it share one width",
                            held.unwrap_or(0)
                        ),
                    ));
                }
                held = Some(v);
            }
            Ok((values.iter().map(|&v| v > 0).collect(), held))
        };
        let (attention, n_kv) = per_block("attention.head_count_kv")?;
        let (dense, dense_ff) = per_block("feed_forward_length")?;
        let (moe, expert_ff) = per_block("expert_feed_forward_length")?;
        let mut blocks = Vec::with_capacity(attention.len());
        for (b, ((&attends, &dense), &moe)) in attention.iter().zip(&dense).zip(&moe).enumerate() {
            let ffn = match (dense, moe) {
                (true, true) => {
                    return Err(refused(
                        &full("feed_forward_length"),
                        format!("and expert_feed_forward_length both give block {b} a width"),
                    ));
                }
                (true, false) => Some(Ffn::Dense),
                (false, true) => Some(Ffn::Moe),
                (false, false) => None,
            };
            blocks.push(Block { gdp: !attends, ffn });
        }
        let nextn = usize::from(nextn == 1);
        if nextn == 1
            && blocks.last()
                != Some(&Block {
                    gdp: false,
                    ffn: Some(Ffn::Moe),
                })
        {
            return Err(refused(
                &full("nextn_predict_layers"),
                "is 1, and the last block is no attention block with experts",
            ));
        }
        let (q_heads, v_heads) = (number("ssm.group_count")?, number("ssm.time_step_rank")?);
        let (qk_dim, inner) = (number("ssm.state_size")?, number("ssm.inner_size")?);
        if !inner.is_multiple_of(v_heads) {
            return Err(refused(
                &full("ssm.inner_size"),
                format!("is {inner}, no whole width of {v_heads} heads"),
            ));
        }
        if v_heads != q_heads {
            return Err(refused(
                &full("ssm.time_step_rank"),
                format!("is {v_heads} beside {q_heads} key heads, whose rows are reordered alike"),
            ));
        }
        let (key_length, value_length) = (
            number("attention.key_length")?,
            number("attention.value_length")?,
        );
        if key_length != value_length {
            return Err(refused(
                &full("attention.value_length"),
                format!("is {value_length}, the key length {key_length}"),
            ));
        }
        let width = |suffix: &str, held: Option<u64>| -> Result<Value, LoadError> {
            let v = held.ok_or_else(|| refused(&full(suffix), "is 0 for every block"))?;
            u32::try_from(v)
                .map(Value::U32)
                .map_err(|_| refused(&full(suffix), format!("is {v}, above a u32")))
        };
        let pattern: String = blocks[..blocks.len() - nextn]
            .iter()
            .flat_map(|b| {
                [
                    Some(if b.gdp { 'M' } else { '*' }),
                    match b.ffn {
                        Some(Ffn::Dense) => Some('-'),
                        Some(Ffn::Moe) => Some('E'),
                        None => None,
                    },
                ]
            })
            .flatten()
            .collect();
        let mut keys: Vec<(String, Value)> = KEYS
            .iter()
            .filter_map(|&(theirs, ours)| Some((ours.to_string(), (*own.get(theirs)?).clone())))
            .collect();
        keys.push(("layer_pattern".into(), Value::String(pattern)));
        for (suffix, held) in [
            ("attention.head_count_kv", n_kv),
            ("feed_forward_length", dense_ff),
            ("expert_feed_forward_length", expert_ff),
        ] {
            keys.push((suffix.into(), width(suffix, held)?));
        }
        keys.push((
            "gdp.value_length".into(),
            width("ssm.inner_size", Some(inner / v_heads))?,
        ));
        keys.extend(STATED.iter().map(|(k, v)| ((*k).to_string(), v.clone())));
        // A key this table was not written for keeps its suffix, in the file's order.
        for (k, v) in meta {
            if let Some(suffix) = k.strip_prefix(&prefix)
                && !TURNED.contains(&suffix)
                && !KEYS.iter().any(|(theirs, _)| *theirs == suffix)
            {
                keys.push((suffix.to_string(), v.clone()));
            }
        }
        Ok(Header {
            blocks,
            nextn,
            heads: q_heads,
            conv: [
                q_heads * qk_dim,
                q_heads * UPDATES * qk_dim,
                inner * UPDATES,
            ],
            keys,
        })
    }

    /// What the file's tensor `name` is in the canonical header: its names, each with its rows.
    /// More than one only for the joined convolutions.
    fn row(&self, name: &str) -> Option<(String, Cut)> {
        if let Some((_, ours)) = MODEL.iter().find(|(theirs, _)| *theirs == name) {
            return Some(((*ours).to_string(), Cut::Rows(Rows::Same)));
        }
        let (b, stem) = name.strip_prefix("blk.")?.split_once('.')?;
        let b: usize = b.parse().ok()?;
        let block = self.blocks.get(b)?;
        let trunk = b < self.blocks.len() - self.nextn;
        let named = |tables: &[&[Row]]| {
            tables
                .iter()
                .flat_map(|t| t.iter())
                .find(|(theirs, ..)| *theirs == stem)
                .map(|&(_, ours, rows)| (format!("blk.{b}.{ours}"), Cut::Rows(rows)))
        };
        let shortcut_norm = [SHORTCUT_NORM];
        if !trunk {
            return named(&[NEXTN, ATTENTION, MOE, &shortcut_norm]);
        }
        if block.gdp && stem == CONV.0 {
            return Some((format!("blk.{b}."), Cut::Convolutions));
        }
        let shortcut_read = [SHORTCUT_READ];
        let mut tables: Vec<&[Row]> = vec![MIXER, if block.gdp { GDP } else { ATTENTION }];
        match block.ffn {
            Some(Ffn::Dense) => tables.extend([FFN, DENSE]),
            Some(Ffn::Moe) => tables.extend([FFN, MOE, &shortcut_norm, &shortcut_read]),
            None => {}
        }
        named(&tables)
    }
}

/// How a tensor of the file becomes the canonical header's.
enum Cut {
    Rows(Rows),
    /// [`CONV`]: the name given is the block's prefix.
    Convolutions,
}

/// The rows `[update][head][width]` of a tensor of `rows` rows of `row` bytes, from byte `at`, as
/// runs in the order `[head][update][width]`; `None` where the rows are not whole widths.
fn by_head(at: u64, rows: u64, row: u64, heads: u64) -> Option<Vec<Range<u64>>> {
    let groups = heads * UPDATES;
    if rows == 0 || !rows.is_multiple_of(groups) {
        return None;
    }
    let run = rows / groups * row;
    Some(
        (0..heads)
            .flat_map(|h| (0..UPDATES).map(move |u| at + (u * heads + h) * run))
            .map(|start| start..start + run)
            .collect(),
    )
}

/// One tensor of the canonical header: its entry, and its runs where it is no one run.
type Made = (TensorInfo, Option<Vec<Range<u64>>>);

/// The canonical tensors of `t`, whose runs are relative to the data base.
fn tensors_of(header: &Header, t: &TensorInfo) -> Result<Vec<Made>, LoadError> {
    let Some((name, cut)) = header.row(&t.name) else {
        return Err(refused(
            &t.name,
            "is no tensor of the blocks the header describes",
        ));
    };
    let [first, rest @ ..] = t.dims.as_slice() else {
        return Err(refused(&t.name, "has no dims"));
    };
    let rows: u64 = rest.iter().product();
    let row = t.nbytes / rows.max(1);
    let runs_of = |name: String, dims: Vec<u64>, runs: Vec<Range<u64>>| -> Made {
        let nbytes = runs.iter().map(|r| r.end - r.start).sum();
        let one = (runs.len() == 1).then(|| runs[0].start);
        (
            TensorInfo {
                name,
                dims,
                ty: t.ty,
                offset: one.unwrap_or(u64::MAX),
                nbytes,
            },
            one.is_none().then_some(runs),
        )
    };
    let uneven = |rows: u64| {
        refused(
            &t.name,
            format!(
                "has {rows} rows, no whole width of {UPDATES} updates of {} heads",
                header.heads
            ),
        )
    };
    match cut {
        Cut::Rows(Rows::Same) => Ok(vec![(TensorInfo { name, ..t.clone() }, None)]),
        Cut::Rows(Rows::Updates) => {
            let runs = by_head(t.offset, rows, row, header.heads).ok_or_else(|| uneven(rows))?;
            Ok(vec![runs_of(name, t.dims.clone(), runs)])
        }
        Cut::Rows(Rows::Diagonal) => {
            let n = *first;
            if t.ty != GgmlType::F32 || t.dims != [n, n] {
                return Err(refused(
                    &t.name,
                    format!("is {} {:?}, not an F32 square", t.ty, t.dims),
                ));
            }
            let runs = (0..n)
                .map(|i| t.offset + i * (n + 1) * 4)
                .map(|at| at..at + 4)
                .collect();
            Ok(vec![runs_of(name, vec![n], runs)])
        }
        Cut::Convolutions => {
            let [q, k, v] = header.conv;
            if t.dims.len() != 2 || rows != q + k + v {
                return Err(refused(
                    &t.name,
                    format!(
                        "has dims {:?}: the q, k and v convolutions are {q}, {k} and {v} rows",
                        t.dims
                    ),
                ));
            }
            let at = |rows: u64| t.offset + rows * row;
            let joined = [
                Some(std::iter::once(at(0)..at(q)).collect()),
                by_head(at(q), k, row, header.heads),
                by_head(at(q + k), v, row, header.heads),
            ];
            joined
                .into_iter()
                .zip(CONV.1)
                .zip([q, k, v])
                .map(|((runs, stem), n)| {
                    let runs = runs.ok_or_else(|| uneven(n))?;
                    Ok(runs_of(format!("{name}{stem}"), vec![*first, n], runs))
                })
                .collect()
        }
    }
}

/// `t` of `shard` is an F32 square with 0 off its diagonal.
fn check_diagonal(shard: &Gguf, t: &TensorInfo) -> Result<(), LoadError> {
    let n = t.dims.first().copied().unwrap_or(0);
    let (values, _) = shard.data(t)?.as_chunks::<4>();
    for (i, v) in (0u64..).zip(values) {
        let v = f32::from_le_bytes(*v);
        if i % (n + 1) != 0 && v != 0.0 {
            return Err(refused(
                &t.name,
                format!(
                    "holds {v} at [{}][{}]: each stream keeps a factor of itself alone",
                    i / n,
                    i % n
                ),
            ));
        }
    }
    Ok(())
}

/// Whether `g` is a file of the next-token block alone beside a trunk without one.
fn is_draft_file(g: &Gguf) -> bool {
    g.architecture() == Some(ARCH)
        && g.arch_get_u64("nextn_predict_layers") == Some(1)
        && g.iter_tensors()
            .all(|t| REPEATED.contains(&t.name.as_str()) || t.name.starts_with("blk."))
        && g.arch_get_u64("block_count").is_some_and(|n| {
            let block = format!("blk.{}.", n.saturating_sub(1));
            g.iter_tensors()
                .all(|t| !t.name.starts_with("blk.") || t.name.starts_with(&block))
        })
}

/// The canonical header of the shards of a [`ARCH`] file; any other split as it is. A last shard
/// that is the next-token block's own file ([`beside`]) makes its block the trunk's: the block
/// count, the next-token keys and `blk.{trunk}` are the file's, and the embedding and head it
/// repeats ([`REPEATED`]) stay the trunk's.
pub(crate) fn canonical(split: Split) -> Result<Split, LoadError> {
    if split.architecture() != Some(ARCH) {
        return Ok(split);
    }
    let Split {
        mut shards, paths, ..
    } = split;
    let mut header = Header::read(&shards[0].meta)?;
    let draft = (header.nextn == 0 && shards.len() > 1 && is_draft_file(&shards[shards.len() - 1]))
        .then(|| shards.len() - 1);
    if let Some(d) = draft {
        header = joined(header, &shards[d].meta, &paths[d])?;
    }
    let shortcut = {
        let norm = format!("blk.{}.{}", header.blocks.len() - 1, SHORTCUT_NORM.0);
        shards.iter().any(|g| g.find(&norm).is_some())
    };
    if header.nextn == 1 {
        let own = STATED_MTP
            .iter()
            .map(|(k, v)| ((*k).to_string(), v.clone()));
        header.keys.extend(own);
        // A header without the key is true.
        if !shortcut {
            let own = ("mtp.shortcut_moe".to_string(), Value::Bool(false));
            header.keys.push(own);
        }
    }
    let mut places = HashMap::new();
    for (s, g) in shards.iter_mut().enumerate() {
        let in_file = !matches!(g.map, Backing::Header(_));
        let mut table = Vec::with_capacity(g.tensors.len());
        for t in &g.tensors {
            if draft == Some(s) && REPEATED.contains(&t.name.as_str()) {
                continue;
            }
            if in_file && t.name.ends_with("_mix.weight") {
                check_diagonal(g, t)?;
            }
            for (info, runs) in tensors_of(&header, t)? {
                let base = g.data_base;
                let place = match (&runs, in_file) {
                    (_, false) => Place::Made,
                    (None, true) => Place::File {
                        shard: s,
                        range: base + info.offset..base + info.offset + info.nbytes,
                    },
                    (Some(runs), true) => Place::Runs {
                        shard: s,
                        runs: runs.iter().map(|r| base + r.start..base + r.end).collect(),
                    },
                };
                if runs.is_some() {
                    g.unread.insert(info.name.clone(), crate::UNREAD_RUNS);
                }
                places.insert(info.name.clone(), place);
                table.push(info);
            }
        }
        g.tensors = table;
    }
    let first = &mut shards[0];
    let prefix = format!("{ARCH}.");
    let raw = std::mem::take(&mut first.meta);
    let at = std::mem::take(&mut first.offsets);
    for ((k, v), at) in raw.into_iter().zip(at) {
        if k == ARCHITECTURE {
            first.meta.push((k, Value::String(CANONICAL.to_string())));
        } else if k.starts_with(&prefix) {
            continue;
        } else {
            first.meta.push((k, v));
        }
        first.offsets.push(at);
    }
    // No byte of the file holds these pairs as they stand.
    for (suffix, v) in header.keys {
        first.meta.push((format!("{CANONICAL}.{suffix}"), v));
        first.offsets.push(u64::MAX);
    }
    canonical_vocabulary(&mut first.meta);
    first.offsets.resize(first.meta.len(), u64::MAX);
    let mut out = Split::assemble(shards, paths, Some(places))?;
    out.renamed = Some(Box::new(Renamed {
        architecture: ARCH,
        joined: draft,
    }));
    Ok(out)
}

/// `trunk`'s header with the next-token block of the file `path`, whose keys are `meta`: refused
/// by name where a key both state differs.
fn joined(trunk: Header, meta: &[(String, Value)], path: &Path) -> Result<Header, LoadError> {
    let draft = Header::read(meta)?;
    let differs = |what: String| {
        refused(
            &path.display().to_string(),
            format!("is the next-token block of another model: {what}"),
        )
    };
    let (last, blocks) = draft
        .blocks
        .split_last()
        .ok_or_else(|| differs("it holds no block".into()))?;
    if blocks != trunk.blocks.as_slice() {
        return Err(differs(format!(
            "its trunk is {} blocks of another pattern than the {} here",
            blocks.len(),
            trunk.blocks.len()
        )));
    }
    let own = ["block_count", "nextn_predict_layers"];
    let theirs: HashMap<&str, &Value> = draft.keys.iter().map(|(k, v)| (k.as_str(), v)).collect();
    for (k, v) in trunk
        .keys
        .iter()
        .filter(|(k, _)| !own.contains(&k.as_str()))
    {
        let held = theirs.get(k.as_str()).copied();
        if held != Some(v) {
            let word = KEYS.iter().find(|(_, ours)| ours == k);
            return Err(differs(format!(
                "{ARCH}.{} is {}, the trunk's {}",
                word.map_or(k.as_str(), |(theirs, _)| theirs),
                held.map_or("missing".to_string(), shown),
                shown(v)
            )));
        }
    }
    let last = *last;
    let mut blocks = trunk.blocks;
    blocks.push(last);
    let mut keys = trunk.keys;
    keys.retain(|(k, _)| !own.contains(&k.as_str()));
    keys.extend(
        own.iter()
            .filter_map(|&k| Some((k.to_string(), (*theirs.get(k)?).clone()))),
    );
    Ok(Header {
        blocks,
        nextn: 1,
        keys,
        ..trunk
    })
}

/// The file of the next-token block beside `split`, a [`ARCH`] trunk that carries none: the one
/// GGUF file in its directory that is such a block's ([`is_draft_file`]) and has as many blocks
/// as the trunk and one. A file's own header says so, never its name; a file of more tensors than
/// the block has is not opened. Two are refused by name, and `None` is a model without a draft.
pub(crate) fn beside(split: &Split) -> Result<Option<(Gguf, PathBuf)>, LoadError> {
    let own = split.arch_get_u64("nextn_predict_layers").unwrap_or(0);
    if split.architecture() != Some(ARCH) || own > 0 {
        return Ok(None);
    }
    let Some(first) = split.shard_path(0) else {
        return Ok(None);
    };
    let most = NEXTN.len() + ATTENTION.len() + MOE.len() + 1 + REPEATED.len();
    let mut paths = std::fs::read_dir(crate::engram::dir_of(first))?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    paths.retain(|p| p.extension().is_some_and(|x| x == "gguf") && p.is_file());
    paths.sort();
    let blocks = split.arch_get_u64("block_count").map(|n| n + 1);
    let mut found = Vec::new();
    for path in paths {
        // A file that is no whole GGUF is not this model's business: its own open refuses it.
        let few = matches!(crate::engram::stated_tensors(&path), Ok(Some(n)) if n <= most as u64);
        if !few {
            continue;
        }
        if let Ok(g) = crate::open_shard(&path)
            && is_draft_file(&g)
            && g.arch_get_u64("block_count") == blocks
        {
            found.push((g, path));
        }
    }
    if found.len() > 1 {
        let names: Vec<_> = found.iter().map(|(_, p)| p.display().to_string()).collect();
        return Err(refused(
            &first.display().to_string(),
            format!(
                "has {} files of its next-token block beside it ({}): keep one",
                names.len(),
                names.join(", ")
            ),
        ));
    }
    Ok(found.pop())
}

/// The keys of a [`ARCH`] file's vocabulary as the model's `tekken.json` gives them
/// (`tokenizer::Tekken`), from what llama.cpp's converter writes of that same file:
///
/// - the merges of one token stand in the order of the split, not of the parts' ranks: both name
///   the same merges, and the order is what a tie between two of them reads;
/// - `add_bos_token` is false: the chat template writes the `<s>` itself, and the model's own
///   encoder adds none;
/// - `tokenizer.bloomery.eog_token_ids` is the end of sequence alone, the checkpoint's own word,
///   under which the engine runs the pattern by letter category, as `tekken.json` spells it.
///
/// Metadata of another architecture, or of a vocabulary that is not byte-level, is left as it is.
pub fn canonical_vocabulary(meta: &mut Vec<(String, Value)>) {
    let text = |meta: &[(String, Value)], key: &str| {
        meta.iter()
            .find(|(k, _)| k == key)
            .and_then(|(_, v)| v.as_str().map(str::to_string))
    };
    let arch = text(meta, ARCHITECTURE);
    if !matches!(arch.as_deref(), Some(ARCH | CANONICAL))
        || text(meta, "tokenizer.ggml.model").as_deref() != Some("gpt2")
    {
        return;
    }
    let mut eos = None;
    let mut stops = false;
    for (k, v) in meta.iter_mut() {
        match (k.as_str(), v) {
            ("tokenizer.ggml.merges", Value::Array(merges)) => order_merges(merges),
            ("tokenizer.ggml.add_bos_token", v) => *v = Value::Bool(false),
            ("tokenizer.ggml.eos_token_id", v) => eos = v.as_unsigned(),
            ("tokenizer.bloomery.eog_token_ids", _) => stops = true,
            _ => {}
        }
    }
    if let (Some(eos), false) = (eos.and_then(|e| u32::try_from(e).ok()), stops) {
        meta.push((
            "tokenizer.bloomery.eog_token_ids".into(),
            Value::Array(vec![Value::U32(eos)]),
        ));
    }
}

/// Every run of merges that make one token, in the order of the left part's length.
fn order_merges(merges: &mut [Value]) {
    let parts = |v: &Value| -> Option<(usize, usize)> {
        let s = v.as_str()?;
        Some((s.find(' ')?, s.len()))
    };
    let same = |a: &Value, b: &Value| {
        let (Some(x), Some(y)) = (a.as_str(), b.as_str()) else {
            return false;
        };
        x.len() == y.len()
            && x.bytes()
                .filter(|&c| c != b' ')
                .eq(y.bytes().filter(|&c| c != b' '))
    };
    for run in merges.chunk_by_mut(same) {
        run.sort_by_key(|v| parts(v).map(|(cut, _)| cut));
    }
}

/// A key's value as a line names it.
fn shown(v: &Value) -> String {
    match v {
        Value::Bool(b) => b.to_string(),
        Value::U32(n) => n.to_string(),
        Value::F32(x) => x.to_string(),
        Value::String(s) => format!("{s:?}"),
        other => format!("{other:?}"),
    }
}

/// What an open added to a [`ARCH`] file, for the line a server says: the checkpoint's facts the
/// file does not hold ([`STATED`]), and the next-token block's file where one was joined.
#[must_use]
pub fn stated_line(split: &Split) -> String {
    let fact = |(k, v): &(&str, Value)| format!("{k} {}", shown(v));
    let drafted = split.arch_get_u64("nextn_predict_layers") == Some(1);
    let facts: Vec<String> = STATED
        .iter()
        .chain(if drafted { STATED_MTP } else { &[] })
        .map(fact)
        .collect();
    let joined = split.joined_file().map_or(String::new(), |p| {
        format!("; its next-token block is {}", p.display())
    });
    format!(
        "not in the file, taken from the released checkpoints: {}{joined}",
        facts.join(", ")
    )
}

/// Every canonical name the tables give, the convolutions among them: what the model crate holds
/// against its own names.
#[must_use]
pub fn canonical_names() -> HashSet<&'static str> {
    let rows = [
        MIXER,
        GDP,
        ATTENTION,
        FFN,
        DENSE,
        MOE,
        NEXTN,
        &[SHORTCUT_NORM, SHORTCUT_READ],
    ];
    rows.iter()
        .flat_map(|t| t.iter().map(|&(_, ours, _)| ours))
        .chain(CONV.1)
        .chain(MODEL.iter().map(|&(_, ours)| ours))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::write::{Layout, TensorDecl, Writer};

    /// `M-`, `*E`, `M` and, in the block's own file, `*E` again: 2 heads of 2 values, three
    /// updates, one value a value head, rows of 4.
    fn keys(blocks: usize, nextn: bool) -> Vec<(String, Value)> {
        let u = Value::U32;
        let by_block = |of: [u32; 4]| Value::Array(of[..blocks].iter().map(|&v| u(v)).collect());
        let mut keys = vec![
            ("block_count", u(blocks as u32)),
            ("context_length", u(64)),
            ("embedding_length", u(4)),
            ("vocab_size", u(5)),
            ("feed_forward_length", by_block([8, 0, 0, 0])),
            ("attention.head_count", u(2)),
            ("attention.head_count_kv", by_block([0, 1, 0, 1])),
            ("attention.key_length", u(2)),
            ("attention.value_length", u(2)),
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
            ("attention.layer_norm_epsilon", Value::F32(1e-6)),
            ("attention.indexer.head_count", u(1)),
            ("attention.indexer.key_length", u(2)),
            ("attention.indexer.top_k", u(3)),
            ("rope.freq_base", Value::F32(10000.0)),
            ("expert_count", u(2)),
            ("expert_used_count", u(1)),
            ("expert_shared_count", u(1)),
            ("expert_feed_forward_length", by_block([0, 6, 0, 6])),
            ("expert_weights_scale", Value::F32(1.0)),
            ("expert_weights_norm", Value::Bool(true)),
            ("expert_gating_func", u(2)),
            ("moe_latent_size", u(3)),
            ("ssm.conv_kernel", u(4)),
            ("ssm.group_count", u(2)),
            ("ssm.state_size", u(2)),
            ("ssm.time_step_rank", u(2)),
            ("ssm.inner_size", u(2)),
            ("router_bias_space", Value::String("score".into())),
            ("hyper_connection.count", u(3)),
        ];
        if nextn {
            keys.push(("nextn_predict_layers", u(1)));
        }
        std::iter::once((ARCHITECTURE.to_string(), Value::String(ARCH.to_string())))
            .chain(keys.into_iter().map(|(k, v)| (format!("{ARCH}.{k}"), v)))
            .collect()
    }

    type Tensor = (String, Vec<u64>, Vec<f32>);

    /// `name` with the values `0..n`, so a value names its place in the file.
    fn counted(name: &str, dims: &[u64]) -> Tensor {
        let n: u64 = dims.iter().product();
        (
            name.into(),
            dims.to_vec(),
            (0..n).map(|i| i as f32).collect(),
        )
    }

    /// Tensors enough to hold every cut: the three reordered matrices of block 0, its joined
    /// convolutions and its mix.
    fn trunk() -> Vec<Tensor> {
        let mut mix = vec![0.0; 9];
        (mix[0], mix[4], mix[8]) = (0.95, 0.96, 0.97);
        vec![
            counted("token_embd.weight", &[4, 5]),
            counted("output.weight", &[4, 5]),
            counted("blk.0.attn_q.weight", &[4, 4]),
            counted("blk.0.attn_k.weight", &[4, 12]),
            counted("blk.0.attn_v.weight", &[4, 6]),
            counted("blk.0.ssm_beta.weight", &[4, 6]),
            counted("blk.0.ssm_conv1d.weight", &[4, 4 + 12 + 6]),
            ("blk.0.hc_attn_mix.weight".into(), vec![3, 3], mix),
            counted("blk.1.attn_k.weight", &[4, 2]),
            counted("blk.1.indexer.attn_k.weight", &[4, 2]),
        ]
    }

    fn layout(keys: &[(String, Value)], tensors: &[Tensor]) -> Layout {
        let decls = tensors
            .iter()
            .map(|(name, dims, values)| TensorDecl {
                name: name.clone(),
                dims: dims.clone(),
                type_id: GgmlType::F32.file_id(),
                nbytes: values.len() as u64 * 4,
            })
            .collect();
        Layout::new(keys, decls).unwrap()
    }

    /// The header of `tensors` under `keys`, opened with no file.
    fn header(keys: &[(String, Value)], tensors: &[Tensor]) -> Result<Split, LoadError> {
        Split::header_only(PathBuf::from("m5.gguf"), &layout(keys, tensors))
    }

    fn refusal(r: Result<Split, LoadError>) -> String {
        match r {
            Ok(_) => panic!("the file opened"),
            Err(e) => e.to_string(),
        }
    }

    struct Dir(PathBuf);

    impl Dir {
        fn new(tag: &str) -> Dir {
            let dir = std::env::temp_dir().join(format!("nemochonk-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Dir(dir)
        }

        fn write(&self, name: &str, keys: &[(String, Value)], tensors: &[Tensor]) -> PathBuf {
            let path = self.0.join(name);
            let file = std::fs::File::create(&path).unwrap();
            let mut w = Writer::new(file, layout(keys, tensors)).unwrap();
            for (name, _, values) in tensors {
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                w.tensor(name, &bytes).unwrap();
            }
            w.finish().unwrap();
            path
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn values(split: &Split, name: &str) -> Vec<f32> {
        let bytes = split.runs(name).unwrap().concat();
        let (words, _) = bytes.as_chunks::<4>();
        words.iter().map(|w| f32::from_le_bytes(*w)).collect()
    }

    /// The rows a converter wrote as `[update][head][width]` come back as `[head][update][width]`,
    /// each of the three joined convolutions from its own rows, a mix as its diagonal; one run of
    /// bytes is refused where the tensor is several.
    #[test]
    fn a_reordered_tensor_is_read_in_the_canonical_order() {
        let dir = Dir::new("order");
        let split = Split::open(dir.write("m5.gguf", &keys(3, false), &trunk())).unwrap();
        assert_eq!(split.architecture(), Some(CANONICAL));
        assert_eq!(split.file_architecture(), Some(ARCH));
        // The file's rows in the order read, of a tensor whose rows are `width` a head and update.
        let order = |first: u64, width: u64| -> Vec<f32> {
            let mut rows = Vec::new();
            for h in 0..2 {
                for u in 0..3 {
                    let at = first + (u * 2 + h) * width;
                    rows.extend(at..at + width);
                }
            }
            rows.iter()
                .flat_map(|r| (0..4).map(move |c| (r * 4 + c) as f32))
                .collect()
        };
        assert_eq!(values(&split, "blk.0.gdp_k.weight"), order(0, 2));
        assert_eq!(values(&split, "blk.0.gdp_v.weight"), order(0, 1));
        assert_eq!(values(&split, "blk.0.gdp_beta.weight"), order(0, 1));
        let plain = |rows: u64| (0..rows * 4).map(|v| v as f32).collect::<Vec<_>>();
        assert_eq!(values(&split, "blk.0.gdp_q.weight"), plain(4));
        assert_eq!(values(&split, "blk.0.gdp_q_conv.weight"), plain(4));
        assert_eq!(values(&split, "blk.0.gdp_k_conv.weight"), order(4, 2));
        assert_eq!(values(&split, "blk.0.gdp_v_conv.weight"), order(16, 1));
        assert_eq!(
            values(&split, "blk.0.hc_attn_keep.weight"),
            [0.95, 0.96, 0.97]
        );
        // An attention block's rows are no updates.
        assert_eq!(values(&split, "blk.1.attn_k.weight"), plain(2));

        // Bytes across two runs, in the tensor's own order.
        let name = "blk.0.gdp_k.weight";
        let part = split.runs_in(name, 24..40).unwrap();
        assert_eq!(part.iter().map(|b| b.len()).collect::<Vec<_>>(), [8, 8]);
        let (whole, parted) = (split.runs(name).unwrap().concat(), part.concat());
        assert_eq!(parted, whole[24..40]);
        assert!(split.runs_in(name, 0..12 * 16 + 1).is_err());
        let e = split.data(name).unwrap_err().to_string();
        assert!(e.contains(name) && e.contains("several runs"), "{e}");
        assert!(split.run(name).is_err());
        let (s, t) = split.find(name).unwrap();
        assert!(split.shard(s).unwrap().data(t).is_err());
    }

    /// Every key and tensor the reader cannot place is refused by its name in the file.
    #[test]
    fn what_the_reader_cannot_place_is_refused_by_name() {
        assert!(header(&keys(3, false), &trunk()).is_ok());
        let edited = |key: &str, v: Option<Value>| {
            let mut k = keys(3, false);
            let full = format!("{ARCH}.{key}");
            let at = k.iter().position(|(n, _)| *n == full).unwrap();
            match v {
                Some(v) => k[at].1 = v,
                None => drop(k.remove(at)),
            }
            let e = refusal(header(&k, &trunk()));
            assert!(e.contains(&full), "{full}: {e}");
            e
        };
        for key in [
            "block_count",
            "feed_forward_length",
            "attention.head_count_kv",
            "expert_feed_forward_length",
            "ssm.group_count",
            "ssm.time_step_rank",
            "ssm.state_size",
            "ssm.inner_size",
            "attention.key_length",
            "attention.value_length",
        ] {
            assert!(edited(key, None).contains("missing"), "{key}");
            edited(key, Some(Value::String("x".into())));
        }
        let arr = |v: &[u32]| Some(Value::Array(v.iter().map(|&v| Value::U32(v)).collect()));
        edited("ssm.group_count", Some(Value::U32(0)));
        edited("ssm.time_step_rank", Some(Value::U32(1)));
        edited("ssm.inner_size", Some(Value::U32(3)));
        edited("attention.value_length", Some(Value::U32(3)));
        edited("feed_forward_length", arr(&[8, 0]));
        edited("feed_forward_length", arr(&[8, 0, 9]));
        edited("feed_forward_length", arr(&[8, 8, 0]));

        // A key the table was not written for keeps its suffix, for the model's unread list.
        let mut k = keys(3, false);
        k.push((format!("{ARCH}.new_word"), Value::U32(1)));
        let split = header(&k, &trunk()).unwrap();
        assert_eq!(split.arch_get_u64("new_word"), Some(1));

        for (name, dims) in [
            ("blk.0.attn_new.weight", &[4u64, 4][..]),
            // A stem of the other kind of block, of a block the header does not have, of the block
            // of the draft.
            ("blk.1.ssm_beta.weight", &[4, 6]),
            ("blk.2.ffn_up.weight", &[4, 8]),
            ("blk.3.attn_q.weight", &[4, 4]),
            ("blk.1.nextn.enorm.weight", &[4]),
            ("rope_freqs.weight", &[4]),
        ] {
            let mut t = trunk();
            t.push(counted(name, dims));
            let e = refusal(header(&keys(3, false), &t));
            assert!(e.contains(name), "{name}: {e}");
        }
        for (name, dims) in [
            ("blk.0.attn_k.weight", &[4u64, 11][..]),
            ("blk.0.ssm_conv1d.weight", &[4, 21]),
            ("blk.0.hc_attn_mix.weight", &[9]),
        ] {
            let mut t = trunk();
            t.retain(|(n, ..)| n != name);
            t.push(counted(name, dims));
            let e = refusal(header(&keys(3, false), &t));
            assert!(e.contains(name), "{name}: {e}");
        }
    }

    /// A mix that moves one stream into another is no factor a stream.
    #[test]
    fn a_mix_off_its_diagonal_is_refused() {
        let dir = Dir::new("mix");
        let mut t = trunk();
        let mix = t.iter_mut().find(|(n, ..)| n.ends_with("mix.weight"));
        mix.unwrap().2[1] = 0.5;
        let e = refusal(Split::open(dir.write("m5.gguf", &keys(3, false), &t)));
        assert!(
            e.contains("hc_attn_mix") && e.contains("0.5 at [0][1]"),
            "{e}"
        );
    }

    /// The next-token block's file beside a trunk is found by its header, joined, and refused
    /// where there are two; its embedding and head stay the trunk's. A file of the block with
    /// another count of blocks, and any other GGUF, is not this trunk's.
    #[test]
    fn the_blocks_file_is_found_by_its_header() {
        let dir = Dir::new("beside");
        let path = dir.write("m5.gguf", &keys(3, false), &trunk());
        let block = [
            counted("token_embd.weight", &[4, 5]),
            counted("output.weight", &[4, 5]),
            counted("blk.3.attn_k.weight", &[4, 2]),
            counted("blk.3.nextn.enorm.weight", &[4]),
        ];
        let mut other = keys(3, false);
        other[0].1 = Value::String("llama".into());
        dir.write("other.gguf", &other, &trunk());
        assert_eq!(Split::open(&path).unwrap().shard_count(), 1);

        // Named for nothing: the header says what the file is.
        let own = dir.write("x.gguf", &keys(4, true), &block);
        let split = Split::open(&path).unwrap();
        assert_eq!(split.shard_count(), 2);
        assert_eq!(split.shard_path(1), Some(own.as_path()));
        assert_eq!(split.arch_get_u64("block_count"), Some(4));
        assert_eq!(split.arch_get_u64("nextn_predict_layers"), Some(1));
        // No norm of the shortcut's own in this block.
        let shortcut = split
            .keys()
            .iter()
            .find(|(k, _)| k == "mistral5.mtp.shortcut_moe");
        assert_eq!(shortcut.map(|(_, v)| v), Some(&Value::Bool(false)));
        assert_eq!(split.find("token_embd.weight").unwrap().0, 0);
        assert_eq!(
            values(&split, "blk.3.nextn.enorm.weight"),
            [0.0, 1.0, 2.0, 3.0]
        );
        let line = stated_line(&split);
        assert!(
            line.contains("mtp.depth 3") && line.contains("x.gguf"),
            "{line}"
        );

        dir.write("y.gguf", &keys(4, true), &block);
        let e = refusal(Split::open(&path));
        assert!(e.contains("x.gguf") && e.contains("y.gguf"), "{e}");
    }

    /// The stated facts are said, and only a drafting model's are the block's.
    #[test]
    fn the_stated_facts_are_named() {
        let line = stated_line(&header(&keys(3, false), &trunk()).unwrap());
        for (k, _) in STATED {
            assert!(line.contains(k), "{k}: {line}");
        }
        assert!(!line.contains("mtp."), "{line}");
    }
}
