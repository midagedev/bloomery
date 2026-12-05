//! The Amazon Ergo family (`ergo`). The node dumps are dumped from the cut's GGUF twin, [`MODEL`], by mainline llama.cpp at
//! [`COMMIT`], a CPU build with no patch ([`BUILD`]): `src/models/ergo.cpp` is mainline's own graph (PR 33485), so the oracle and
//! the public baseline are one engine, and no list or array of the file is read through a patch of ours (K-EXAONE's oracle needs
//! one).
//!
//! The GGUF twin is `bloomery-quantize --hf`'s bootstrap mix of the fixture cut (`fixture cut`, its rules
//! `tools/fixture-cuts/ergo.json`, `/models/fixtures/ergo`: the checkpoint's own layers 0 to 3, the dense width 1,024, the expert
//! width 512; `just cut-ergo-gguf` writes it): the routed stacks MXFP4 byte for byte, the trunk, the embedding and the head Q8_0,
//! F32 vectors (`crates/gguf/src/arch/ergo.rs` states the mix). It carries the cut's `bloomery.fixture.*` keys, but the sets are
//! not a fixture tier's: the cut folder, which the fixture tier names ([`crate::fixture::first_shard`]), is safetensors the tree
//! cannot read, and a GGUF may not share its directory (`first_shard_at`). So the identity is the K-EXAONE one's: the `# model`
//! line alone, the GGUF's full path — a set of the cut folder, of the checkpoint's own folder, or of a later quantization of the cut
//! is stale by that line, not by its name. A cut that is cut again and a GGUF written again at the same path do not move that line:
//! the sets are dumped again by hand, the cut's `bloomery.fixture.manifest_sha256` being the generation they name (`MANIFEST.tsv` of
//! the GGUF's own keys, `refset-check --fixture-line`).
//!
//! `tools/ref/ergo-dump.sh` is the writer (the shared dumper, `tools/ref/cb_dump.cpp`): one set a prompt of `tools/ref/data/ergo`,
//! each a dump_ref-format set (`MANIFEST.tsv`, one f32 file a node and occurrence, the router's expert ids with an i32 twin and
//! `int` row) that also holds `topk.tsv` and `greedy.tsv` ([`prompt_tables`](super::prompt_tables)). Prompts a to d are at most 35
//! ids, so no position of them passes 67 with their greedy tokens and the 512-key sliding window never cuts a row; [`E`] is the one
//! prompt that does (1,207 ids: three ubatches of 512, the window's edge and the ubatch boundary together).
//!
//! The layers of the cut: 0 the dense block (`ffn_out` is its relu² stack; no router nodes, no shared expert), 1 and 2 window
//! layers with the router, the per-expert output norm and the shared expert, 3 the full-attention NoPE layer
//! (`(il + 1) % 4 == 0`) with the same ffn. The nodes the body gates compare, the graph's own `cb()` names (a layer's name is
//! `<node>-<il>`; a name a layer's kind does not have is absent from that layer): `attn_norm`, the attention site's input after
//! the norm; `Qcur_normed` and `Kcur_normed`, the query and key after their per-head RMS norms (before rope; absent on a NoPE layer,
//! whose rope is the identity and whose normed head is then named `Qcur`); `Qcur`, `Kcur` and `Vcur`; `kqv_out`, the attention
//! output before the output projection (mainline names no node on the projection's result); `attn_post_norm`, the output after
//! the post norm whose weight holds the folded branch gate; `ffn_inp`, the residual sum; `ffn_norm`; the router's `ffn_moe_logits`,
//! `ffn_moe_probs`, `ffn_moe_probs_biased` (the selection scores with the correction bias), `ffn_moe_topk` (the chosen ids, an i32
//! node), `ffn_moe_weights`, `ffn_moe_weights_sum`, `ffn_moe_weights_sum_clamped`, `ffn_moe_weights_norm` and
//! `ffn_moe_weights_scaled` (the scale 2.8284271247461903 applied: the weights the experts take); the experts' `ffn_moe_up`,
//! `ffn_moe_relu_sqr`, `ffn_moe_down`, `ffn_moe_post_exp_norm` (each expert's output normed, then scaled by its own gain) and
//! `ffn_moe_weighted`; `ffn_moe_out` and `ffn_shexp_out` (the routed stack's sum, and the shared expert's output after its own
//! norm), `ffn_out`, `ffn_post_norm` and `l_out`; and the head's `result_norm` and, always, `result_output` (the last position's
//! logits row).

#[cfg(test)]
mod tests;

use crate::RefError;
use crate::family::{Build, Family, Identity};
use crate::ik::{Layout, RefManifest, RefRow, RowKind, ref_ints, ref_tensor_logical_in};

/// The architecture every ergo manifest names in its `# arch` line: the GGUF `general.architecture`.
pub const ARCH: &str = "ergo";

/// The llama.cpp commit the oracle tree is built at, mainline master on 2026-12-04 (`9cc2807ba29e14abc8acf966c0b4976820e5eb2d`),
/// the commit `src/models/ergo.cpp` and `llama-graph.cpp` were read at; `tools/ref/build-lcpp-commit.sh` fetches and builds it.
pub const COMMIT: &str = "9cc2807ba";

/// The cut's GGUF twin every ergo set is dumped from and the engine's gates load: the identity each set's `# model` line states. A
/// set of the file named by another path — the cut folder it was quantized from, the checkpoint folder, a requantization — is stale
/// by this line, not by its name.
pub const MODEL: &str = "/models/fixtures/ergo-gguf/ergo-cut.gguf";

/// The build every ergo set names: llama.cpp [`COMMIT`] and the first 12 hex digits of the md5 of the `libllama.so` built from it
/// (`/root/lcpp-ergo`, the tree the profile's `LCPP` names; `tools/ref/ergo-dump.sh --build` records the whole md5 beside the
/// binary and the run refuses a library that moved).
// PIN(2026-12-05): the commit and the libllama md5 of the tree `just build-ergo-lcpp` built on the box. A rebuild of the tree moves
// the build and the sets are dumped again.
pub const BUILD: &str = "9cc2807ba+libllama-476afadf9352";

/// Prompt a: an English paragraph, every tap and 32 greedy tokens.
pub const A: &str = "ref_ergo_a";
/// Prompt b: a Korean paragraph, the layer taps and 32 greedy tokens.
pub const B: &str = "ref_ergo_b";
/// Prompt c: a Rust function head, the layer taps and 32 greedy tokens.
pub const C: &str = "ref_ergo_c";
/// Prompt d: a five-id question, the layer taps and 32 greedy tokens.
pub const D: &str = "ref_ergo_d";
/// Prompt e: the head of Alice's Adventures in Wonderland (1,207 ids), past the 512-key window: attention output, layer outputs,
/// the router's ids, 16 greedy tokens.
pub const E: &str = "ref_ergo_e";

/// The prompt sets, in the order the dump writes them.
pub const SETS: &[&str] = &[A, B, C, D, E];

/// [`MODEL`], as a family's `runs`.
fn model() -> Result<String, RefError> {
    Ok(MODEL.to_string())
}

/// Mainline's node dumps on the cut's GGUF twin, which the ergo gates read: the block epilogue's (`gate-gpu-ergo-block`) today; the
/// attention, expert and end-to-end gates of the other body rounds name themselves here when their recipes exist.
pub static LCPP: Family = Family {
    name: "lcpp-ergo",
    sets: SETS,
    resolve: None,
    recipe: "just dump-ref-ergo",
    identity: Identity::Manifest,
    arch: Some(ARCH),
    build: Some(Build::Is(BUILD)),
    runs: Some(model),
    draft_runs: None,
    // ergo6: the block epilogue's gate (ergo4 and ergo5 add their own recipes beside it).
    consumers: &["gate-gpu-ergo-block"],
};

/// The architecture's families, in the order `refset-check` lists them: the GGUF twin's today; a real-file family, when one is
/// dumped, goes before it.
pub static FAMILIES: &[&Family] = &[&LCPP];

// ---- the taps ------------------------------------------------------------------------------------------------------------------

/// The cut's layers: 0 the dense lead, 1 and 2 window layers (rope, window 512), 3 the full-attention NoPE layer.
pub const LAYERS: u32 = 4;
/// The embedding width.
pub const EMBD: u64 = 8_192;
/// The attention head width, the query heads, and the key and value heads of the grouped-query attention.
pub const HEAD: u64 = 128;
/// The query heads.
pub const N_HEAD: u64 = 64;
/// The key and value heads.
pub const N_KV_HEAD: u64 = 8;
/// The routed experts of a routed layer, and the ones a position takes.
pub const N_EXPERT: u64 = 256;
/// The experts a position takes.
pub const N_USED: u64 = 8;
/// The routed experts' width in the cut.
pub const FF_EXP: u64 = 512;
/// The ubatch of the dump (`-ub 512`): a prompt is cut into ubatches of this many positions, and a tap is written once a ubatch.
pub const UBATCH: u64 = 512;

/// Whether layer `il` is a full-attention layer with no rope: `(il + 1) % 4 == 0`.
#[must_use]
pub const fn is_full(il: u32) -> bool {
    (il + 1).is_multiple_of(4)
}

/// Whether layer `il` is a routed layer (a router, the experts and a shared expert); layer 0 is the dense lead.
#[must_use]
pub const fn is_routed(il: u32) -> bool {
    il >= 1
}

/// Whether layer `il` is the cut's last: the layer that keeps only the output rows after its attention.
#[must_use]
pub const fn is_last(il: u32) -> bool {
    il + 1 == LAYERS
}

/// One dimension of a tap's shape: a count, or the positions of the ubatch the node was written for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dim {
    /// A fixed count.
    N(u64),
    /// The ubatch's positions (or, on a gathered node of the last layer, its output rows).
    Rows,
}

/// The layers a tap exists on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum On {
    /// Every layer of the cut.
    Every,
    /// The window layers (rope): not the NoPE layer, whose normed head is named `Qcur`/`Kcur` by the cb() that follows.
    Window,
    /// The routed layers: 1 and up.
    Routed,
    /// No layer: a node of the head, named without a `-<il>`.
    Head,
}

/// One node of the graph a set holds, by its `cb()` name ([`taps`](TAPS)'s table is the later rounds' list of what the sets carry).
/// Every shape and occurrence count below is [derived] from `src/models/ergo.cpp` and `llama-graph.cpp` at [`COMMIT`], and held to
/// the dumped sets by `hw_the_dumped_sets_hold_the_tap_table`.
#[derive(Debug, Clone, Copy)]
pub struct Tap {
    /// The graph's name; a layer's node is `<name>-<il>`.
    pub name: &'static str,
    /// The layers it exists on.
    pub on: On,
    /// The manifest's type column: `f32`, or `i32` for the router's ids.
    pub ty: &'static str,
    /// The shape (ne0 to ne3).
    pub ne: [Dim; 4],
    /// How many times a ubatch's graph names it (a name the graph gives twice is written once an occurrence).
    pub emits: u32,
    /// Whether the last layer's node holds only the output rows: the layer's attention is followed by a gather (`inp_out_ids`) of
    /// the rows the batch asks logits for, so after it the last layer's nodes have one row, in the last ubatch alone.
    pub gathered: bool,
    /// The sets that hold it.
    pub sets: &'static [&'static str],
    /// The plan's later round that reads it (4 attention, 5 experts, 6 block epilogue, 7 body).
    pub round: u8,
}

const ALL4: &[&str] = &[A, B, C, D];
const ALL5: &[&str] = &[A, B, C, D, E];
const ONLY_A: &[&str] = &[A];
const A_E: &[&str] = &[A, E];

use Dim::{N, Rows};

/// The taps of the dump, in the graph's order. The cb() names are the shape of the table: a tap not listed here is in no set.
pub static TAPS: &[Tap] = &[
    tap(
        "attn_norm",
        On::Every,
        "f32",
        [N(EMBD), Rows, N(1), N(1)],
        1,
        false,
        ALL4,
        4,
    ),
    tap(
        "Qcur_normed",
        On::Window,
        "f32",
        [N(HEAD), N(N_HEAD), Rows, N(1)],
        1,
        false,
        ONLY_A,
        4,
    ),
    tap(
        "Kcur_normed",
        On::Window,
        "f32",
        [N(HEAD), N(N_KV_HEAD), Rows, N(1)],
        1,
        false,
        ONLY_A,
        4,
    ),
    tap(
        "Qcur",
        On::Every,
        "f32",
        [N(HEAD), N(N_HEAD), Rows, N(1)],
        2,
        false,
        ONLY_A,
        4,
    ),
    tap(
        "Kcur",
        On::Every,
        "f32",
        [N(HEAD), N(N_KV_HEAD), Rows, N(1)],
        2,
        false,
        ONLY_A,
        4,
    ),
    tap(
        "Vcur",
        On::Every,
        "f32",
        [N(HEAD), N(N_KV_HEAD), Rows, N(1)],
        1,
        false,
        ONLY_A,
        4,
    ),
    tap(
        "kqv_out",
        On::Every,
        "f32",
        [N(EMBD), Rows, N(1), N(1)],
        1,
        false,
        A_E,
        4,
    ),
    tap(
        "attn_post_norm",
        On::Every,
        "f32",
        [N(EMBD), Rows, N(1), N(1)],
        1,
        true,
        ALL4,
        6,
    ),
    tap(
        "ffn_inp",
        On::Every,
        "f32",
        [N(EMBD), Rows, N(1), N(1)],
        1,
        true,
        ALL4,
        6,
    ),
    tap(
        "ffn_norm",
        On::Every,
        "f32",
        [N(EMBD), Rows, N(1), N(1)],
        1,
        true,
        ALL4,
        5,
    ),
    tap(
        "ffn_moe_logits",
        On::Routed,
        "f32",
        [N(N_EXPERT), Rows, N(1), N(1)],
        1,
        true,
        ONLY_A,
        5,
    ),
    tap(
        "ffn_moe_probs",
        On::Routed,
        "f32",
        [N(N_EXPERT), Rows, N(1), N(1)],
        1,
        true,
        ONLY_A,
        5,
    ),
    tap(
        "ffn_moe_probs_biased",
        On::Routed,
        "f32",
        [N(N_EXPERT), Rows, N(1), N(1)],
        1,
        true,
        ONLY_A,
        5,
    ),
    tap(
        "ffn_moe_topk",
        On::Routed,
        "i32",
        [N(N_USED), Rows, N(1), N(1)],
        1,
        true,
        ALL5,
        5,
    ),
    tap(
        "ffn_moe_weights",
        On::Routed,
        "f32",
        [N(1), N(N_USED), Rows, N(1)],
        1,
        true,
        ONLY_A,
        5,
    ),
    tap(
        "ffn_moe_weights_sum",
        On::Routed,
        "f32",
        [N(1), Rows, N(1), N(1)],
        1,
        true,
        ONLY_A,
        5,
    ),
    tap(
        "ffn_moe_weights_sum_clamped",
        On::Routed,
        "f32",
        [N(1), Rows, N(1), N(1)],
        1,
        true,
        ONLY_A,
        5,
    ),
    tap(
        "ffn_moe_weights_norm",
        On::Routed,
        "f32",
        [N(N_USED), Rows, N(1), N(1)],
        1,
        true,
        ONLY_A,
        5,
    ),
    tap(
        "ffn_moe_weights_scaled",
        On::Routed,
        "f32",
        [N(1), N(N_USED), Rows, N(1)],
        1,
        true,
        ALL4,
        5,
    ),
    tap(
        "ffn_moe_up",
        On::Routed,
        "f32",
        [N(FF_EXP), N(N_USED), Rows, N(1)],
        1,
        true,
        ONLY_A,
        5,
    ),
    tap(
        "ffn_moe_relu_sqr",
        On::Routed,
        "f32",
        [N(FF_EXP), N(N_USED), Rows, N(1)],
        1,
        true,
        ONLY_A,
        5,
    ),
    tap(
        "ffn_moe_down",
        On::Routed,
        "f32",
        [N(EMBD), N(N_USED), Rows, N(1)],
        1,
        true,
        ONLY_A,
        5,
    ),
    tap(
        "ffn_moe_post_exp_norm",
        On::Routed,
        "f32",
        [N(EMBD), N(N_USED), Rows, N(1)],
        1,
        true,
        ONLY_A,
        5,
    ),
    tap(
        "ffn_moe_weighted",
        On::Routed,
        "f32",
        [N(EMBD), N(N_USED), Rows, N(1)],
        1,
        true,
        ONLY_A,
        5,
    ),
    tap(
        "ffn_moe_out",
        On::Routed,
        "f32",
        [N(EMBD), Rows, N(1), N(1)],
        1,
        true,
        ALL4,
        5,
    ),
    tap(
        "ffn_shexp_out",
        On::Routed,
        "f32",
        [N(EMBD), Rows, N(1), N(1)],
        1,
        true,
        ALL4,
        5,
    ),
    tap(
        "ffn_out",
        On::Every,
        "f32",
        [N(EMBD), Rows, N(1), N(1)],
        1,
        true,
        ALL4,
        6,
    ),
    tap(
        "ffn_post_norm",
        On::Every,
        "f32",
        [N(EMBD), Rows, N(1), N(1)],
        1,
        true,
        ALL4,
        6,
    ),
    tap(
        "l_out",
        On::Every,
        "f32",
        [N(EMBD), Rows, N(1), N(1)],
        1,
        true,
        ALL5,
        6,
    ),
    tap(
        "result_norm",
        On::Head,
        "f32",
        [N(EMBD), Rows, N(1), N(1)],
        1,
        true,
        ALL5,
        7,
    ),
];

/// A table row, spelled once a line.
#[allow(clippy::too_many_arguments)]
const fn tap(
    name: &'static str,
    on: On,
    ty: &'static str,
    ne: [Dim; 4],
    emits: u32,
    gathered: bool,
    sets: &'static [&'static str],
    round: u8,
) -> Tap {
    Tap {
        name,
        on,
        ty,
        ne,
        emits,
        gathered,
        sets,
        round,
    }
}

impl Tap {
    /// Whether the tap is a node of layer `il` (`None` for a node of the head).
    #[must_use]
    pub fn on_layer(&self, il: Option<u32>) -> bool {
        match (self.on, il) {
            (On::Head, None) => true,
            (_, None) | (On::Head, Some(_)) => false,
            (_, Some(l)) if l >= LAYERS => false,
            (On::Every, Some(_)) => true,
            (On::Window, Some(l)) => !is_full(l),
            (On::Routed, Some(l)) => is_routed(l),
        }
    }

    /// The node's name in a manifest: `<name>-<il>`, or the plain name for a node of the head. A layer the tap is not on is
    /// refused by name.
    pub fn node(&self, il: Option<u32>) -> Result<String, RefError> {
        if !self.on_layer(il) {
            return Err(RefError::malformed(
                format!("ergo tap {}", self.name),
                match il {
                    Some(l) => format!("{} is not a node of layer {l}", self.name),
                    None => format!("{} is a node of a layer, not of the head", self.name),
                },
            ));
        }
        Ok(il.map_or_else(|| self.name.to_string(), |l| format!("{}-{l}", self.name)))
    }

    /// The shape of the node at layer `il` written for a ubatch of `rows` positions: a gathered node of the last layer (and the
    /// head's) has one row.
    #[must_use]
    pub fn dims(&self, il: Option<u32>, rows: u64) -> [u64; 4] {
        let gathered = self.gathered && il.is_none_or(is_last);
        self.ne.map(|d| match d {
            N(n) => n,
            Rows if gathered => 1,
            Rows => rows,
        })
    }

    /// The rows of each occurrence of the node at layer `il` in the set of a prompt of `tokens` ids, in occurrence order: a ubatch
    /// writes it `emits` times with its positions, except a gathered node of the last layer (and the head's), which only the last
    /// ubatch writes, with one row (a ubatch with no output row asks for zero rows and writes none).
    #[must_use]
    pub fn occurrences(&self, il: Option<u32>, tokens: u64) -> Vec<u64> {
        let ubatches = ubatch_rows(tokens);
        let gathered = self.gathered && il.is_none_or(is_last);
        let mut rows = Vec::new();
        for (k, &r) in ubatches.iter().enumerate() {
            if gathered && k + 1 != ubatches.len() {
                continue;
            }
            rows.extend(std::iter::repeat_n(
                if gathered { 1 } else { r },
                self.emits as usize,
            ));
        }
        rows
    }
}

/// The positions of each ubatch of a prompt of `tokens` ids: [`UBATCH`] a ubatch, the rest in the last.
#[must_use]
pub fn ubatch_rows(tokens: u64) -> Vec<u64> {
    let mut rows = vec![UBATCH; (tokens / UBATCH) as usize];
    if !tokens.is_multiple_of(UBATCH) {
        rows.push(tokens % UBATCH);
    }
    rows
}

/// The taps of set `set` (one of [`SETS`]), in the table's order.
pub fn taps_of(set: &str) -> impl Iterator<Item = &'static Tap> + '_ {
    TAPS.iter().filter(move |t| t.sets.contains(&set))
}

/// The table's tap named `name`.
#[must_use]
pub fn tap_named(name: &str) -> Option<&'static Tap> {
    TAPS.iter().find(|t| t.name == name)
}

/// The row of `tap` at layer `il` (`None` for the head's), occurrence `occ`, of the set held in `man`, after the table's proof: the
/// set holds the node (a set without it is refused naming the node and the set), and the row's type and dimensions are the
/// table's for a ubatch of `rows` positions. A reader trusts no tap it has not run through here.
pub fn tap_row<'a>(
    man: &'a RefManifest,
    tap: &Tap,
    il: Option<u32>,
    occ: u32,
    rows: u64,
) -> Result<&'a RefRow, RefError> {
    let node = tap.node(il)?;
    let row = man.tensor(&node, occ)?;
    row.expect(
        &format!("ergo tap {node}"),
        tap.ty,
        tap.dims(il, rows),
        "in",
    )?;
    Ok(row)
}

/// The values of [`tap_row`]'s node in the tensor's own element order (a view's logical twin; a file whose length, byte count or
/// any value is not the row's is refused naming the file).
pub fn tap_values(
    man: &RefManifest,
    tap: &Tap,
    il: Option<u32>,
    occ: u32,
    rows: u64,
) -> Result<Vec<f32>, RefError> {
    if tap.ty != "f32" {
        return Err(RefError::malformed(
            format!("ergo tap {}", tap.name),
            format!(
                "{} is an {} node: its values are read with tap_ids",
                tap.name, tap.ty
            ),
        ));
    }
    let row = tap_row(man, tap, il, occ, rows)?;
    ref_tensor_logical_in(&man.dir, row)
}

/// The exact integers of an `i32` tap ([`tap_row`]'s node): the router's expert ids, from the row's lossless twin after its sum and
/// absolute maximum are recomputed and held to the row's (a corrupted byte is refused naming the row).
pub fn tap_ids(
    man: &RefManifest,
    tap: &Tap,
    il: Option<u32>,
    occ: u32,
    rows: u64,
) -> Result<Vec<i64>, RefError> {
    if tap.ty != "i32" {
        return Err(RefError::malformed(
            format!("ergo tap {}", tap.name),
            format!(
                "{} is an {} node, not the router's ids: its values are read with tap_values",
                tap.name, tap.ty
            ),
        ));
    }
    let row = tap_row(man, tap, il, occ, rows)?;
    let layout = if row.logical == Some(1) {
        Layout::Logical
    } else {
        Layout::Flat
    };
    ref_ints(man, &row.name, occ, RowKind::Tensor, layout)
}
