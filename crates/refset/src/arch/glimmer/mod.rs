//! The Muse Glimmer 1.5 30B family (`muse-glimmer`), two oracles on the two files Meta ships. The node dumps are dumped from
//! Meta's INT4 Q4_K GGUF, [`MODEL`], by mainline llama.cpp at [`COMMIT`] (a CPU build with no patch, the merge of PR 35153,
//! [`LCPP_BUILD`]): `src/models/muse-glimmer.cpp` is mainline's own graph, so the oracle and the public baseline are one engine.
//! `tools/ref/glimmer-dump.sh` is the writer (the shared dumper, `tools/ref/cb_dump.cpp`): one set a prompt of
//! `tools/ref/data/glimmer`, each a dump_ref-format set (`MANIFEST.tsv`, one f32 file a node and occurrence) that also holds
//! `topk.tsv` (the last position's 40 largest logits) and `greedy.tsv` (argmax tokens and their margins), read by
//! [`prompt_tables`](super::prompt_tables). The vendor's NVFP4 folder is the other oracle, [`nvfp4`]: an f32 forward on the CPU,
//! the file the quantized body is held to bit for bit in its layout; it carries the graph's own tap names, so one gate reads both.
//!
//! The graph's `cb()` names the sets hold, each layer's `<node>-<il>`: `embd_norm` (the weightless embedding norm), `attn_norm`
//! (the layer input through the shifted norm, `1 + w`), `Qcur_normed` and `Kcur_normed` (the per-head q/k norms, the q one
//! carrying the 3.87 scale), `Qcur_rope` and `Kcur_rope` (the sliding layers' rope; the 13 full layers rope nothing, and name the
//! unroped tensor), `attn_gate_proj` and `attn_gate_sig` (the output gate), `attn_gated`, `attn_o_proj` and `attn_post_norm`
//! (the post norm at eps 1e-8, where the rest read 1e-5), `ffn_inp`, `ffn_norm`, `ffn_out`, `ffn_post_norm`, the layer output
//! `l_out`, `result_norm` and the softcapped logits at `result_output`.
//!
//! The GGUF's fixture tier is a cut of the file itself (`tools/ref/glimmer-q4k-cut.py`): layers 0 to 3, the embedding and
//! the head in the file's stored bytes. Layer l of the cut is layer l of the file, so these sets hold the cut's `embd_norm` and
//! each kept layer's taps, and the body gate reads them as the cut's oracle on the GGUF route; the cut's `result_output` is the
//! four-layer head's, which none of these 52-layer sets holds. The host layers' gate reads them the same way on a cut of ten layers. The NVFP4 folder's cut is [`nvfp4::FX`]'s.

pub mod nvfp4;

/// The tables beside the node dumps are every mainline-API family's ([`super::prompt_tables`]); the path stays the family's for its
/// gate.
pub use super::prompt_tables as read;

#[cfg(test)]
mod tests;

use crate::RefError;
use crate::family::{Build, Family, Identity};
use crate::ik::RefManifest;

/// The architecture every glimmer manifest names in its `# arch` line: the GGUF `general.architecture`.
pub const ARCH: &str = "muse-glimmer";

/// The hidden size: the width of every layer tap.
pub const HIDDEN: u64 = 6656;
/// The vocabulary: the width of `result_output`.
pub const VOCAB: u64 = 202_048;
/// The decoder layers of the folder and of the file: 39 sliding ones and, at every fourth from the third, 13 full ones.
pub const LAYERS: u32 = 52;
/// The BOS id every sequence opens with.
pub const BOS: u32 = 200_000;

/// The llama.cpp commit the oracle tree is built at, PR 35153's merge (`e922afc6eaafefa3aafe1ef5a806643171b46841`, the tree
/// `/root/llamacpp-glimmer/llama.cpp`).
pub const COMMIT: &str = "e922afc6e";

/// The file every glimmer node-dump set is dumped from and the tree runs: the identity each set's `# model` line states. A set of
/// the file moved elsewhere is stale by this line, not by its name.
pub const MODEL: &str = "/models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";

/// The build every glimmer node-dump set names: llama.cpp [`COMMIT`] and the first 12 hex digits of the md5 of the `libllama.so`
/// built from it (`/root/llamacpp-glimmer/build`, the profile's `LCPP_BUILD_DIR`; `tools/ref/glimmer-dump-build.sh` records the
/// whole md5 beside the binary and the run refuses a library that moved).
// PIN(2026-12-19): the merge of PR 35153 and the libllama md5 its first build on the box recorded. A rebuild of the tree moves
// the build and the sets are dumped again.
pub const LCPP_BUILD: &str = "e922afc6e+libllama-5532f1522b94";

/// Prompt a: an English sentence of 16 ids, every per-layer tap and 24 greedy tokens.
pub const A: &str = "ref_glimmer_a";
/// Prompt b: a Korean sentence of 11 ids, each layer's output and 24 greedy tokens.
pub const B: &str = "ref_glimmer_b";
/// Prompt c: a Python docstring of 14 ids, the same as b.
pub const C: &str = "ref_glimmer_c";
/// Prompt d: the first 2,200 ids of the repository README as a decode-step set: the step at position 2,199, where the sliding
/// layers' 2,048-position window leaves out cells 0 to 151. Each layer's output and attention output of that one position.
pub const D: &str = "ref_glimmer_d";

/// The prompt sets, in the order the dump writes them.
pub const SETS: &[&str] = &[A, B, C, D];

/// [`MODEL`], as a family's `runs`.
fn model() -> Result<String, RefError> {
    Ok(MODEL.to_string())
}

/// Mainline's node dumps. The body gate reads them on a cut of the file (`tools/ref/glimmer-q4k-cut.py`), the taps of
/// the cut's layers; the whole file's `result_output` and tables are for the real tier's end-to-end gate.
pub static LCPP: Family = Family {
    name: "lcpp-glimmer",
    sets: SETS,
    resolve: None,
    recipe: "just dump-ref-glimmer",
    identity: Identity::Manifest,
    arch: Some(ARCH),
    build: Some(Build::Is(LCPP_BUILD)),
    runs: Some(model),
    draft_runs: None,
    consumers: &["gate-gpu-glimmer-body", "gate-gpu-glimmer-host"],
};

/// The architecture's families, in the order `refset-check` lists them: mainline's node dumps first ([`super::node_dumps`] answers
/// with them), then the NVFP4 folder's oracle and the cut's.
pub static FAMILIES: &[&Family] = &[&LCPP, &nvfp4::HF, &nvfp4::FX];

/// The prompts of the sets, each as `tools/ref/data/glimmer` keeps it (BOS included, one id a line): the set, the file's name and
/// its text. The three short prompts and the README's first 2,200 ids.
const PROMPTS: [(&str, &str, &str); 4] = [
    (
        A,
        "a.ids",
        include_str!("../../../../../tools/ref/data/glimmer/a.ids"),
    ),
    (
        B,
        "b.ids",
        include_str!("../../../../../tools/ref/data/glimmer/b.ids"),
    ),
    (
        C,
        "c.ids",
        include_str!("../../../../../tools/ref/data/glimmer/c.ids"),
    ),
    (
        D,
        "d.ids",
        include_str!("../../../../../tools/ref/data/glimmer/d.ids"),
    ),
];

/// The ids of a file of `tools/ref/data/glimmer`: decimal ids separated by white space.
fn ids_of(file: &str) -> Vec<u32> {
    file.split_whitespace()
        .map(|id| id.parse().expect("an id of a tools/ref/data/glimmer file"))
        .collect()
}

/// `tokens`, a set's `# tokens`, are the ids of `file` (the data file `name`), id by id: a set dumped on other ids than the ones
/// the frozen oracles were given is no oracle of them, whatever its length and opening BOS. The refusal names the first position
/// that differs, or, when one is the other's prefix, the two lengths.
fn check_ids(set: &str, tokens: &[u32], name: &str, file: &str) -> Result<(), RefError> {
    let want = ids_of(file);
    if tokens == want {
        return Ok(());
    }
    let (got, held) = (tokens.len(), want.len());
    let why = match tokens.iter().zip(&want).position(|(a, b)| a != b) {
        Some(i) => format!(
            "`# tokens` differs from tools/ref/data/glimmer/{name} at position {i}: {} where the file has {}",
            tokens[i], want[i]
        ),
        None => format!(
            "`# tokens` holds {got} ids, tools/ref/data/glimmer/{name} {held}: one is the other's prefix"
        ),
    };
    Err(RefError::malformed(set, why))
}

/// A per-layer tap of set a: its name, its leading width, the heads between that and the rows (the q and k taps are
/// `[128, heads, rows]`; 1 for the rest), the op that produced it on a sliding layer and on a full one (`None`: the layer has no
/// such node), and whether the last layer keeps only the output rows of it (every node after the attention output does).
struct Tap {
    name: &'static str,
    ne0: u64,
    heads: u64,
    sliding: Option<&'static str>,
    full: Option<&'static str>,
    output_rows_only: bool,
}

/// The graph's nodes of a layer in order. A full layer ropes nothing, so `Qcur_normed` and `Kcur_normed` do not exist there and the
/// node `Qcur_rope` names the norm's output (op MUL, not ROPE).
const LAYER_TAPS: [Tap; 16] = [
    tap("attn_norm", HIDDEN, 1, Some("MUL"), Some("MUL"), false),
    tap("Qcur_normed", 128, 32, Some("MUL"), None, false),
    tap("Qcur_rope", 128, 32, Some("ROPE"), Some("MUL"), false),
    tap("Kcur_normed", 128, 2, Some("MUL"), None, false),
    tap("Kcur_rope", 128, 2, Some("ROPE"), Some("MUL"), false),
    tap("attn_out", 4096, 1, Some("RESHAPE"), Some("RESHAPE"), false),
    tap(
        "attn_gate_proj",
        4096,
        1,
        Some("MUL_MAT"),
        Some("MUL_MAT"),
        true,
    ),
    tap(
        "attn_gate_sig",
        4096,
        1,
        Some("SIGMOID"),
        Some("SIGMOID"),
        true,
    ),
    tap("attn_gated", 4096, 1, Some("MUL"), Some("MUL"), true),
    tap(
        "attn_o_proj",
        HIDDEN,
        1,
        Some("MUL_MAT"),
        Some("MUL_MAT"),
        true,
    ),
    tap("attn_post_norm", HIDDEN, 1, Some("MUL"), Some("MUL"), true),
    tap("ffn_inp", HIDDEN, 1, Some("ADD"), Some("ADD"), true),
    tap("ffn_norm", HIDDEN, 1, Some("MUL"), Some("MUL"), true),
    tap("ffn_out", HIDDEN, 1, Some("MUL_MAT"), Some("MUL_MAT"), true),
    tap("ffn_post_norm", HIDDEN, 1, Some("MUL"), Some("MUL"), true),
    tap("l_out", HIDDEN, 1, Some("ADD"), Some("ADD"), true),
];

const fn tap(
    name: &'static str,
    ne0: u64,
    heads: u64,
    sliding: Option<&'static str>,
    full: Option<&'static str>,
    output_rows_only: bool,
) -> Tap {
    Tap {
        name,
        ne0,
        heads,
        sliding,
        full,
        output_rows_only,
    }
}

/// Whether layer `l` is a full-attention (NoPE) one: every fourth from the third.
const fn is_full(l: u32) -> bool {
    l % 4 == 3
}

/// The node dump of `set` (a name of [`SETS`]) is the whole one its prompt gives: the prompt's ids, those of its
/// `tools/ref/data/glimmer/<name>.ids` (the decode-step set's last id is its one step, 2,199 quiet before it), every tap of the
/// set's list with the dimensions and the op the graph gives it (a full layer's `Qcur_rope` is no ROPE; the last layer keeps only
/// the output rows after its attention output), and none beyond them. Set a holds every tap, b and c each layer's output, d each
/// layer's output and attention output at its one step.
pub fn check_inputs(man: &RefManifest, set: &str) -> Result<(), RefError> {
    let bad = |why: String| RefError::malformed(set, why);
    let (file_name, file) = PROMPTS
        .iter()
        .find_map(|&(s, name, file)| (s == set).then_some((name, file)))
        .ok_or_else(|| bad("unknown Glimmer llama.cpp oracle set".into()))?;
    let tokens = read::tokens(man)?;
    check_ids(set, tokens, file_name, file)?;
    let ids = tokens.len();
    let step = set == D;
    if step {
        let (pos, last, prefill) = man.step().map_err(|e| bad(e.to_string()))?;
        if (pos, last.len(), prefill.len()) != (ids as u32 - 1, 1, ids - 1) {
            return Err(bad(format!(
                "decode step at {pos} of {} step ids and {} prefill ids, want position {} of 1 and {}",
                last.len(),
                prefill.len(),
                ids - 1,
                ids - 1
            )));
        }
    }
    let rows = if step { 1 } else { ids as u64 };
    let mut held = 0usize;
    let mut row = |name: String, ne: [u64; 4], op: &str| {
        held += 1;
        man.tensor(&name, 0)
            .map_err(|e| bad(e.to_string()))?
            .expect(set, "f32", ne, op)
    };
    let full_taps = set == A;
    if full_taps {
        row("embd_norm".into(), [HIDDEN, rows, 1, 1], "RMS_NORM")?;
    }
    for l in 0..LAYERS {
        let last = l == LAYERS - 1;
        for t in &LAYER_TAPS {
            let listed = full_taps || t.name == "l_out" || (step && t.name == "attn_out");
            let op = if is_full(l) { t.full } else { t.sliding };
            if let (true, Some(op)) = (listed, op) {
                let r = if t.output_rows_only && last { 1 } else { rows };
                let ne = if t.heads > 1 {
                    [t.ne0, t.heads, r, 1]
                } else {
                    [t.ne0, r, 1, 1]
                };
                row(format!("{}-{l}", t.name), ne, op)?;
            }
        }
    }
    if full_taps {
        row("result_norm".into(), [HIDDEN, 1, 1, 1], "MUL")?;
    }
    row("result_output".into(), [VOCAB, 1, 1, 1], "SCALE")?;
    if man.tensors.len() != held {
        return Err(bad(format!(
            "{} tensor rows, want the {held} the prompt's taps give",
            man.tensors.len()
        )));
    }
    Ok(())
}
