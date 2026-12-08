//! The gate's rows: one MLX model each, and the clauses its architecture has
//! no contract for.
//!
//! A clause reads the file's own numbers from the session (`Session::geom`,
//! `Session::token_layers`); a row names only what the file cannot say: which
//! fixture directory its model lives in and whether that is a split or the
//! checkpoint folder, where the self-bit clauses' prompt ids come from, the
//! id a generation starts at, whether the file has a recurrent store (a delta
//! state or a conv ring), the band its logits are held to against the pin and
//! the band of its deep pin where it has one, the count of groups a token
//! encodes where it is derived on paper, which kernel mutants edit its program,
//! and the clauses that hold a contract the file's architecture does not have,
//! each with its reason, printed as that clause's SKIP line.

use std::sync::OnceLock;

use refset::family::Family;

/// The kernel mutants a row runs `--mutant` and `--mutants-all` over: the
/// tables of `mutants.rs` that edit the program the row's instance runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mutants {
    /// The routed FFN's: every table but the dense row's.
    Routed,
    /// The dense FFN's: the pair and fold launches at one slot.
    Dense,
    /// The dense FFN's over MLX 8-bit weights: [`Mutants::Dense`]'s, and the affine 8-bit decode's
    /// bias fold, which no 4-bit row's launch reads.
    Dense8,
    /// LFM3's: the windowed flash and the short conv's step ring, which only the
    /// row's deep pin reads (`m_logits_deep`).
    Lfm3,
    /// Llama's: the prologue of the no-head-norm, NORM-pairs attention, which only the dense
    /// Llama instance compiles.
    Llama,
    /// The dense Qwen3's: the head norm and the NEOX pairs of its group-of-four attention, which
    /// the first position reads none of (one key, a rope angle of 0).
    Qwen3,
    /// The dense Qwen2's: the bias add after P1, which every other row's layers have none of.
    Qwen2,
    /// Inkling 2's: the router's selection bias, which its routes clause reads, the loop
    /// controllers' forget gate, the residual convs' taps and the MXFP8 coda's scales, which its
    /// logits read, and the head's pick, which only its greedy clause reads.
    Inkling2,
    /// None: the row runs the kernels of another row's tables.
    None,
}

/// The file a row's clauses open, under the fixture root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    /// The first shard of `<arch>-mlxsplit`: the GGUF split `prepare` made of
    /// the folder `<arch>-mlx`.
    Split,
    /// `<arch>-mlx`, the checkpoint folder itself: a family `prepare` has no
    /// map for has no split, and the session opens the folder.
    Folder,
    /// `<arch>-mlx`, the checkpoint folder, on the family's own session and
    /// clauses (`ink2.rs`): a family the qwen session does not run.
    Family,
    /// A GGUF file on the family's own session and clauses (`qwen4.rs`): `--model PATH`, else the
    /// first shard of `<arch>-mlxsplit` under the fixture root. The family has no MLX folder of
    /// this gate's: its clauses compare the session with itself and read no pin.
    File,
}

/// Where the ids of a row's prompts come from.
pub enum Prompt {
    /// The first ids of an ik d1k reference set's prompt, in the vocabulary
    /// of the family that set belongs to.
    D1k {
        /// The family of the set the prompt ids are read from.
        ik: &'static Family,
        /// The set whose prompt ids the self-bit clauses feed.
        set: &'static str,
    },
    /// Ids a fixed generator draws, for a vocabulary no d1k set speaks: `first`,
    /// then ids in `lo..hi`. The self-bit clauses compare the session with its
    /// own stepped path and need ids the vocabulary holds, not a text.
    Generated { first: u32, lo: u32, hi: u32 },
}

/// The groups and dispatches one token encodes, derived on paper from the
/// file's layer list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Count {
    pub groups: u32,
    pub dispatches: u32,
}

/// One model file the gate runs over.
pub struct Row {
    /// The name `--row` takes.
    pub name: &'static str,
    /// The architecture the fixture directory is named by.
    pub arch: &'static str,
    /// The file the clauses open.
    pub model: Model,
    /// Where the self-bit clauses' prompt ids come from.
    pub prompt: Prompt,
    /// The id every generation and prompt starts at: one the family's model
    /// runs from, which is not always id 0.
    pub seed: u32,
    /// Whether the file has a recurrent store: a delta layer's state and conv
    /// ring, or a short conv layer's ring, each with checkpoints.
    pub recurrent: bool,
    /// The largest |session − pin| on a logit `m_logits` accepts.
    pub logit_abs: f64,
    /// The largest |session − pin| on a logit `m_logits_deep` accepts at the
    /// deep pin's positions; None where the row holds no deep pin.
    pub deep_logit_abs: Option<f64>,
    /// The groups and dispatches a token encodes where the row derives them
    /// from the layer list on paper, held beside the count model's own.
    pub count: Option<Count>,
    /// The groups and dispatches a verify of two rows encodes where the row
    /// derives them on paper from the layer list, held beside the count
    /// model's own (`count::verify_count`).
    pub verify: Option<Count>,
    /// The kernel mutants that edit this row's program.
    pub mutants: Mutants,
    /// The clauses the row does not run, each with the contract it lacks.
    pub skips: &'static [(&'static str, &'static str)],
}

impl Row {
    /// The reason clause `name` is not run on this row.
    pub fn skip_of(&self, name: &str) -> Option<&'static str> {
        self.skips
            .iter()
            .find(|(clause, _)| *clause == name)
            .map(|(_, why)| *why)
    }
}

/// PIN(2026-10-28): max |session − mlx-lm| on a logit, at each pinned step.
/// The pin is mlx-lm's modules in f32 over the exact dequant of the same
/// affine-4 weights (`tools/mlx-logits.py dump`), so the gap is the
/// session's own rounding. A bound: were every projection's input rounded
/// once into half (a relative error uniform within ±2^-11, rms
/// 2^-11/√3 = 2.8e-4), a dot of 2,048 products would carry Δ = 2.8e-4 of
/// its rms. The fixture is four layers plus the head: five projections. The
/// pins' largest logit is 5.03, so a logit moves at most 5Δ · 5.03 = 7.0e-3;
/// the band rounds that up. Measured: the worst healthy step is 1.92e-3,
/// and the nearest mutant (`rope_key_row_zero`) is 0.739 away.
const QWEN_LOGIT_ABS: f64 = 0.01;

/// PIN(2026-10-29): max |session − pin| on a logit of LFM3-1.7B at each
/// pinned step; the pin is mlx-vlm's `lfm3` in f32 over the exact dequant of
/// the folder's 4-bit weights. The Qwen band's error model, Δ = 2.8e-4 of a
/// dot's rms a projection whose input is rounded once into half, over this
/// model's 97 projections (four a layer, then the head) at its largest pinned
/// logit, 20.87: summed outright that is 0.57, past [`LFM3_LOGIT_CAP`]; the
/// projections' errors are independent roundings and add in quadrature,
/// √97 · 2.8e-4 · 20.87 = 0.058, rounded up. Measured: the worst step is
/// 3.07e-3 (step 3); a band of 1e-3 turns `m_logits` red.
const LFM3_LOGIT_ABS: f64 = 0.06;

/// Half the smallest top-2 gap of the pin's four rows, 0.8085 at step 1.
const LFM3_LOGIT_CAP: f64 = 0.40;

const _: () = assert!(LFM3_LOGIT_ABS <= LFM3_LOGIT_CAP);

/// PIN(2026-10-29): max |session − pin| on a logit of LFM3-1.7B at each step of its
/// deep pin (`pins/deep/lfm3.txt`: a 600-id walk, rows kept at steps 255, 256, 257,
/// 300, 302, 357 and 599). [`LFM3_LOGIT_ABS`] sums the projections' rounding outright
/// and would see a window one key off, the defect this pin is for, at two of the
/// pinned rows only (mlx-vlm in f32: a window of 255 keys moves them by 0.023 to
/// 0.113, of 257 keys by 0 to 0.153, 0 where the window has not begun to cut). The
/// band is the same rounding rule simulated, not summed: mlx-vlm in f32 with the input of every
/// projection and the head, and the K and V it stores, rounded once into half, against
/// the pin's own rows. At the pinned steps its worst is 1.43e-2 (step 357), and at the
/// BOS pin's four steps 1.48e-2 where the session's worst is 3.07e-3 (`LFM3_LOGIT_ABS`),
/// so the simulation sits above the session there; the band rounds its worst up.
/// Ignoring the rope's factors moves the pinned rows by 0.34 to 0.87.
const LFM3_DEEP_LOGIT_ABS: f64 = 0.02;

/// Half the smallest top-2 gap of the deep pin's seven rows, 0.0203 at step 256, rounded
/// down.
const LFM3_DEEP_LOGIT_CAP: f64 = 0.02;

const _: () = assert!(LFM3_DEEP_LOGIT_ABS <= LFM3_DEEP_LOGIT_CAP);

/// PIN(2026-11-01): max |session − pin| on a logit of the 4-layer cut of Llama-3.1-8B-Instruct's
/// folder at each pinned step (`pins/llama.txt`); the pin is mlx-lm's `llama` in f32 over the
/// exact dequant of the folder's 4-bit weights. The Qwen band's error model, Δ = 2.8e-4 of a dot's
/// rms a projection whose input is rounded once into half, over the rounded inputs of the cut's
/// path (the shared input of q, k and v, the output projection's, the shared input of gate and up,
/// the down's: four a layer, then the head's, 17 for four layers), added in quadrature: √17 ·
/// 2.8e-4 = 1.15e-3 of a logit's scale. The pin's largest logit is 11.44 (step 1), so the band is
/// 1.15e-3 · 11.44 = 0.0132, rounded up. Measured: the worst step is 3.89e-3 (step 2), and the
/// mutant `rope_pair_reversed` is 8.13 away at step 2.
const LLAMA_LOGIT_ABS: f64 = 0.014;

/// Half the smallest top-2 gap of the pin's four rows, 0.1917 at step 3, rounded down.
const LLAMA_LOGIT_CAP: f64 = 0.19;

const _: () = assert!(LLAMA_LOGIT_ABS <= LLAMA_LOGIT_CAP);

/// PIN(2026-11-01): max |session − pin| on a logit of the 4-layer cut of Qwen3-8B's folder at each
/// pinned step; the pin is mlx-lm's `qwen3` in f32 over the exact dequant of the folder's 4-bit
/// weights. Derived from the pin's largest logit, 17.57 (step 0), and the folder's head norm gains,
/// never fitted to a run: the Qwen band's error model, Δ = 2.8e-4 of a dot's rms a value rounded once
/// into half, added in quadrature over the roundings on the cut's path. A layer rounds the shared input
/// of q, k and v, the output projection's input, the shared input of gate and up, the down's, and the
/// key and the value the cache stores in half; the head rounds its input once. Qwen3 norms each query
/// and key head by its gain before the rope, so a score is the dot of two heads that each carry
/// one: a rounding of q's or k's input or of the stored key moves a score by Δ of the heads'
/// product scale (the rms of a layer's q_norm gain times the rms of its k_norm gain: 6.67, 3.23, 2.76
/// and 3.24 in layers 0 to 3), and the softmax carries a score's error into the attention's output at
/// that relative size. That is three roundings a layer at the product scale (the squares of those
/// four scales sum to 73.1) and five at unit scale (the value's input share, the output projection's
/// input, the gate-up's, the down's and the stored value), the head's one more, all taken as
/// independent: √(3 · 73.1 + 4 · 5 + 1) = 15.5, so 15.5 · 2.8e-4 · 17.57 = 0.076 of a logit,
/// rounded up. The norm's own f32 arithmetic and the sums' order are 1e-7 and left out. The Llama
/// row's count of four roundings a layer carries no head norm and no cache rounding.
const QWEN3_LOGIT_ABS: f64 = 0.08;

/// Half the smallest top-2 gap of the pin's four rows, 0.4657 at step 1, rounded down.
const QWEN3_LOGIT_CAP: f64 = 0.23;

const _: () = assert!(QWEN3_LOGIT_ABS <= QWEN3_LOGIT_CAP);

/// PIN(2026-11-02): max |session − pin| on a logit of the 4-layer cut of Qwen3-4B-Instruct-2507's
/// folder at each pinned step (`pins/qwen3t.txt`); the pin is mlx-lm's `qwen3` in f32 over the
/// exact dequant of the folder's 4-bit weights, its head the embedding table. Derived like
/// `QWEN3_LOGIT_ABS`, from the pin's largest logit, 17.56 (step 2), and the folder's head norm
/// gains: the rms of a layer's q_norm gain times the rms of its k_norm gain is 8.60, 3.46, 2.84
/// and 3.25 in layers 0 to 3, the squares of those four scales sum to 104.5, so
/// √(3 · 104.5 + 4 · 5 + 1) = 18.3, and 18.3 · 2.8e-4 · 17.56 = 0.090 of a logit, rounded up. The
/// tied head reads the embedding's 4-bit rows as its matrix: the head's one input rounding is the
/// same as an untied head's, and the table's bits are the pin's own.
const QWEN3T_LOGIT_ABS: f64 = 0.09;

/// Half the smallest top-2 gap of the pin's four rows, 0.3450 at step 2, rounded down.
const QWEN3T_LOGIT_CAP: f64 = 0.17;

const _: () = assert!(QWEN3T_LOGIT_ABS <= QWEN3T_LOGIT_CAP);

/// PIN(2026-11-02): max |session − pin| on a logit of the 4-layer cut of Qwen2.5-Coder-7B-Instruct's
/// folder at each pinned step (`pins/qwen2.txt`; the pin is mlx-lm's `qwen2` in f32 over the exact
/// dequant of the folder's 4-bit weights, its q, k and v biases added in f32). The summed rule of
/// [`QWEN3_LOGIT_ABS`] takes each score's rounding at the product of the q and k rms, and Qwen2's k
/// bias puts that product at 103 in layer 0: the sum, √(3 · 10766 + 4 · 5 + 1) · 2.8e-4 · 20.75 =
/// 1.1, passes the cap. The band is the same rounding rule simulated, not summed, as
/// [`LFM3_DEEP_LOGIT_ABS`]'s: `tools/mlx-logits.py simulate` runs the pin's model in f32 with the
/// input of every projection and of the head, and the K and V the cache stores, rounded once into
/// half. Its worst against the pin is 1.96e-2 at step 1 (0 with no rounding, 1.63e-2 with the
/// stored keys alone), rounded up.
const QWEN2_LOGIT_ABS: f64 = 0.02;

/// Half the smallest top-2 gap of the pin's four rows, 0.3054 at step 3, rounded down.
const QWEN2_LOGIT_CAP: f64 = 0.15;

const _: () = assert!(QWEN2_LOGIT_ABS <= QWEN2_LOGIT_CAP);

/// PIN(2026-12-08): max |session − pin| on a logit of the 4-layer cuts of the Qwen3.5 dense folders at
/// the four steps of their pins (`pins/qwen35d4.txt`, `qwen35d9.txt`, `qwen35d9q8.txt`, and Kestrel's:
/// mlx-lm's `qwen3_5` in f32 over the exact dequant of the folder's affine weights). Derived like
/// [`QWEN_LOGIT_ABS`], from each pin's largest logit, never fitted to a run: Δ = 2.8e-4 of a dot's rms a
/// projection input rounded once into half, added in quadrature over the roundings on the cut's path.
/// A delta layer rounds the shared input of its projections, the out projection's input, the shared
/// input of gate and up, and the down's: four; the attention layer those four, the key and the value
/// the cache stores in half, and the shared input of q, k and v: six. The head rounds its input once.
/// √(3 · 4 + 6 + 1) = 4.4, rounded up to 5, so a logit moves at most 5Δ · L: the pins' largest logits
/// L are 10.21 (4B), 16.41 (9B at 4 bits) and 16.42 (9B at 8 bits), so 0.0144, 0.0231 and 0.0232,
/// rounded up. The 8-bit weights widen to f32 exactly as the 4-bit ones do, so the 9B's two folders
/// carry the same rounding count; the head's bits (a tied table or a matrix of its own) change no
/// count.
const QWEN35D4_LOGIT_ABS: f64 = 0.015;

/// Half the smallest top-2 gap of the pin's four rows, 0.2745 at step 15, rounded down.
const QWEN35D4_LOGIT_CAP: f64 = 0.27;

const _: () = assert!(QWEN35D4_LOGIT_ABS <= QWEN35D4_LOGIT_CAP);

/// PIN(2026-12-08): Kestrel-4B-Coder's band, derived in [`QWEN35D4_LOGIT_ABS`]'s words from its own pin's
/// largest logit, 10.12: 5Δ · 10.12 = 0.0143, rounded up.
const KESTREL_LOGIT_ABS: f64 = 0.015;

/// Half the smallest top-2 gap of the pin's four rows, 0.4003 at step 18, rounded down.
const KESTREL_LOGIT_CAP: f64 = 0.40;

const _: () = assert!(KESTREL_LOGIT_ABS <= KESTREL_LOGIT_CAP);

/// PIN(2026-12-08): the 9B 4-bit folder's band, derived in [`QWEN35D4_LOGIT_ABS`]'s words: 5Δ · 16.41.
const QWEN35D9_LOGIT_ABS: f64 = 0.024;

/// Half the smallest top-2 gap of the pin's four rows, 0.4157 at step 18, rounded down.
const QWEN35D9_LOGIT_CAP: f64 = 0.41;

const _: () = assert!(QWEN35D9_LOGIT_ABS <= QWEN35D9_LOGIT_CAP);

/// PIN(2026-12-08): the 9B 8-bit folder's band, derived in [`QWEN35D4_LOGIT_ABS`]'s words: 5Δ · 16.42.
const QWEN35D9Q8_LOGIT_ABS: f64 = 0.024;

/// Half the smallest top-2 gap of the pin's four rows, 0.4546 at step 15, rounded down.
const QWEN35D9Q8_LOGIT_CAP: f64 = 0.45;

const _: () = assert!(QWEN35D9Q8_LOGIT_ABS <= QWEN35D9Q8_LOGIT_CAP);

/// PIN(2026-11-23): max |session − pin| on a logit of the 13-layer cut of Inkling 2 Mini's MLX folder
/// at each pinned step (`pins/inkling2.txt`: mlx-lm's `inkling2_loop` in f32 over the exact dequant,
/// the NVFP4 experts' global scale multiplied in f32, the walk forced onto the pin's routes). The
/// band is the rounding rule simulated, as [`QWEN2_LOGIT_ABS`]'s: `tools/mlx-logits.py simulate`
/// runs the pin's model in f32 with the input of every projection, of the routed experts and of the
/// head, and the K and V the cache stores, rounded once into half, on the same forced routes. Its
/// worst against the pin is 1.32e-2 at step 3 (0 with no rounding, 2.56e-3 with the stored keys
/// alone), rounded up. Measured: the session's worst is 7.18e-3 (step 2), between the two rules, as
/// the session rounds only the K and V it stores.
const INKLING2_LOGIT_ABS: f64 = 0.014;

/// Half the smallest top-2 gap of the pin's six rows, 0.1154 at step 34, rounded down.
const INKLING2_LOGIT_CAP: f64 = 0.05;

const _: () = assert!(INKLING2_LOGIT_ABS <= INKLING2_LOGIT_CAP);

/// PIN(2026-12-08): max |pass − pin| on a logit of the same pin's six rows through the prompt pass
/// (`k_pass_pin`). The pass's GEMMs take f16 operands where the steps' mat-vecs take f32 (`OPERAND`
/// in `arch/inkling2/pass.rs`), so its error is a draw of the half roundings [`INKLING2_LOGIT_ABS`]
/// is derived from, and each GPU redraws it. Three measured draws: 1.143e-2 (step 2) on an M4 Pro
/// (Mac16,7: the same digits with the kernels in a metallib, nine runs of 11-27 and 11-28, and
/// compiled from source at load, 229b41a83 on macOS 27.2.1), 1.32e-2 in `tools/mlx-logits.py
/// simulate` (the band above), and 1.462e-2 (step 3) on an M1 Pro (MacBookPro18,1, macOS 27.0.1;
/// per step 5.45e-3, 5.49e-3, 1.31e-2, 1.46e-2, 1.08e-2, 1.06e-2; 2 of 1,200,348 values over
/// 0.014). No commit moved a draw: the M1 Pro read the same digits at 7f400c2f2 (the clause's own
/// commit), 51ee7edc5, 13e5da15c, 94ad137f1 and 229b41a83. Its picks equal the steps' (`k_pass`,
/// 6 of 6) and the step walk reads 7.161e-3 there (`k_logits`, step 2). The band is the mean plus
/// three sample standard deviations of the three draws, 1.308e-2 + 3 · 1.60e-3 = 1.79e-2
/// [derived], rounded up to the next 1e-3, so that a GPU the row has not met does not turn it red
/// (the worst draw alone, rounded up, left 2.6 % over one machine's). The mutant
/// `ink2_pass_pin_situ_betas_swapped` reads 2.258e0 against it, 125 times the band.
pub const INKLING2_PASS_LOGIT_ABS: f64 = 0.018;

const _: () = assert!(INKLING2_PASS_LOGIT_ABS <= INKLING2_LOGIT_CAP);

/// Qwen3.6-35B-A3B's fixture: the gated delta net beside the attention layers.
pub static QWEN35MOE: Row = Row {
    name: "qwen35moe",
    arch: refset::arch::qwen35moe::ARCH,
    model: Model::Split,
    prompt: Prompt::D1k {
        ik: &refset::arch::qwen35moe::fixture::IK,
        set: refset::arch::qwen35moe::fixture::D1K,
    },
    seed: 0,
    recurrent: true,
    logit_abs: QWEN_LOGIT_ABS,
    deep_logit_abs: None,
    count: None,
    verify: None,
    mutants: Mutants::Routed,
    skips: &[],
};

/// Qwen3-30B-A3B's fixture: attention layers only, no shared expert.
pub static QWEN3MOE: Row = Row {
    name: "qwen3moe",
    arch: refset::arch::qwen3moe::ARCH,
    model: Model::Split,
    prompt: Prompt::D1k {
        ik: &refset::arch::qwen3moe::fixture::IK,
        set: refset::arch::qwen3moe::fixture::D1K,
    },
    seed: 0,
    recurrent: false,
    logit_abs: QWEN_LOGIT_ABS,
    deep_logit_abs: None,
    count: None,
    verify: None,
    mutants: Mutants::None,
    skips: &[
        (
            "q_state",
            "the clause compares a delta layer's state and conv ring and the file has no delta \
             layer; q_chunk holds the pass's key and value rows",
        ),
        (
            "q_mark",
            "a pass's marks copy its delta stores and the file has none",
        ),
        (
            "q_mark_cut",
            "a cut back to a mark restores a delta store and the file has none",
        ),
    ],
};

/// Qwen3.8-27B's fixture: the gated delta net beside the attention layers and
/// a dense FFN in every layer, no router and no experts. The prompt ids are
/// Qwen3.6's d1k set's: the two families share a vocabulary and a tokenizer.
///
/// The verify's count is derived on paper from the four layers (three delta
/// layers and an attention layer, each over a plain residual that hands on):
/// a delta layer is P1 (1 group, 1 dispatch), the core (3 groups, 4
/// dispatches: the prep, the ring and the scan, the post), the out (1 group of
/// 1 dispatch), two hand-ons, the pair and the down, 9 groups and 10
/// dispatches; an attention layer is P1, the flash (2 groups, 2 dispatches:
/// the append, the flash), the out, two hand-ons, the pair and the down, 8 and
/// 8; the embed 1 and 1, and the head 2 groups (the logits, the picks) of 1 +
/// 2 dispatches: 1 + 3 · 9 + 8 + 2 = 38 groups, 1 + 3 · 10 + 8 + 3 = 42
/// dispatches, 37 barriers.
// PIN(2026-11-04): the delta out is one M-row dispatch at A4 (the out stays
// one group), so a delta layer is 10 dispatches where it was a dispatch a
// row's 11.
pub static QWEN38D: Row = Row {
    name: "qwen38d",
    arch: "qwen38d",
    model: Model::Split,
    prompt: Prompt::D1k {
        ik: &refset::arch::qwen35moe::fixture::IK,
        set: refset::arch::qwen35moe::fixture::D1K,
    },
    seed: 0,
    recurrent: true,
    logit_abs: QWEN_LOGIT_ABS,
    deep_logit_abs: None,
    count: None,
    verify: Some(Count {
        groups: 38,
        dispatches: 42,
    }),
    mutants: Mutants::Dense,
    skips: &[
        (
            "p_profile",
            "not on a dense FFN: the clause walks each layer's router picks and the experts' stack \
             slices of the file's own tensors",
        ),
        (
            "v_slots_turns",
            "the cut's two prompts pick the same ids alone (measured 2026-12-09 on the second Mac: its four \
             layers pick the space token every step), so the clause cannot tell a swapped answer from its \
             own; the other rows hold it",
        ),
    ],
};

/// Qwen3.5-4B's checkpoint folder cut to its first four layers (`tools/mlx-fixture-cuts/qwen35d4-mlx.json`,
/// the folder's own 4-bit bits): the Qwen3.8 dense trunk of the `qwen38d` row at hidden width 2560, with
/// its head tied to the embedding (the cut keeps no `lm_head` tensor), three delta layers and an
/// attention layer over a dense FFN of 9216. Kestrel-4B-Coder, a fine-tune of this model, has the same
/// shapes and so the same key (`instance::GATED`); its folder is the `kestrel` row's cut, and the clauses
/// that read the weights' values (`m_logits`) are each folder's own. The folder is the model: the Mac server opens
/// folders, so the gate does too, and no `prepare` split is made. The prompt ids and the generation's
/// first id are the `qwen38d` row's.
///
/// The verify's count is the `qwen38d` row's, derived there on paper from the same four layers (three
/// delta layers and an attention layer, each over a plain residual that hands on): 38 groups, 42
/// dispatches. The tied head adds none: it is the head's logits and pick, over the table.
pub static QWEN35D4: Row = Row {
    name: "qwen35d4",
    arch: "qwen35d4",
    model: Model::Folder,
    prompt: Prompt::D1k {
        ik: &refset::arch::qwen35moe::fixture::IK,
        set: refset::arch::qwen35moe::fixture::D1K,
    },
    seed: 0,
    recurrent: true,
    logit_abs: QWEN35D4_LOGIT_ABS,
    deep_logit_abs: None,
    count: None,
    verify: Some(Count {
        groups: 38,
        dispatches: 42,
    }),
    mutants: Mutants::Dense,
    skips: QWEN35D_SKIPS,
};

/// Kestrel-4B-Coder-4bit's checkpoint folder cut to its first four layers (`kestrel-mlx.json`): a
/// fine-tune of Qwen3.5-4B with that model's tensor table to the byte, so the `qwen35d4` row's key
/// (`instance::GATED`) and kernels, over other weights. The clauses that compare the session with
/// itself on any weights (the pass against the steps, the states, the caches, the verifies) hold the
/// shape once, on the `qwen35d4` row; this row exists for what is the folder's own: the open of its
/// config (six keys the converter ignores by name, `model-hf`'s `qwen35moe` table) and of its
/// tensors, and the session's logits against mlx-lm's over this folder's weights (`m_logits`, its own
/// pin). It runs every clause all the same: a clause is a few seconds on a 600 MB cut. The count is
/// the `qwen35d4` row's.
pub static KESTREL: Row = Row {
    name: "kestrel",
    arch: "kestrel",
    model: Model::Folder,
    prompt: Prompt::D1k {
        ik: &refset::arch::qwen35moe::fixture::IK,
        set: refset::arch::qwen35moe::fixture::D1K,
    },
    seed: 0,
    recurrent: true,
    logit_abs: KESTREL_LOGIT_ABS,
    deep_logit_abs: None,
    count: None,
    verify: Some(Count {
        groups: 38,
        dispatches: 42,
    }),
    mutants: Mutants::Dense,
    skips: QWEN35D_SKIPS,
};

/// Qwen3.5-9B's checkpoint folder (the 4-bit one, `mlx-community/Qwen3.5-9B-MLX-4bit`) cut to its first
/// four layers (`qwen35d9-mlx.json`): the same trunk at hidden width 4096 over a dense FFN of 12288,
/// a head of its own. Its 8-bit folder is the `qwen35d9q8` row: one key (`instance::GATED`), two
/// weight types. The count is the `qwen35d4` row's.
pub static QWEN35D9: Row = Row {
    name: "qwen35d9",
    arch: "qwen35d9",
    model: Model::Folder,
    prompt: Prompt::D1k {
        ik: &refset::arch::qwen35moe::fixture::IK,
        set: refset::arch::qwen35moe::fixture::D1K,
    },
    seed: 0,
    recurrent: true,
    logit_abs: QWEN35D9_LOGIT_ABS,
    deep_logit_abs: None,
    count: None,
    verify: Some(Count {
        groups: 38,
        dispatches: 42,
    }),
    mutants: Mutants::Dense,
    skips: QWEN35D9_SKIPS,
};

/// Qwen3.5-9B's 8-bit checkpoint folder (`mlx-community/Qwen3.5-9B-MLX-8bit`) cut to its first four
/// layers (`qwen35d9q8-mlx.json`): the `qwen35d9` row's key and layers over MLX's affine 8-bit weights,
/// which reach the 8-bit mat-vec (`a8_matvec`, the decode of `quant.metal`'s `A8T`) where the 4-bit
/// folder reaches the 4-bit one. The count is the `qwen35d4` row's: every reader of a layer's two
/// halves is a launch of a type other than F32 (`Arena::hands_on`), at 8 bits as at 4.
pub static QWEN35D9Q8: Row = Row {
    name: "qwen35d9q8",
    arch: "qwen35d9q8",
    model: Model::Folder,
    prompt: Prompt::D1k {
        ik: &refset::arch::qwen35moe::fixture::IK,
        set: refset::arch::qwen35moe::fixture::D1K,
    },
    seed: 0,
    recurrent: true,
    logit_abs: QWEN35D9Q8_LOGIT_ABS,
    deep_logit_abs: None,
    count: None,
    verify: Some(Count {
        groups: 38,
        dispatches: 42,
    }),
    mutants: Mutants::Dense8,
    skips: QWEN35D9Q8_SKIPS,
};

/// LFM3-1.7B's checkpoint folder: a short conv beside the attention layers,
/// 13 conv, 6 full and 5 sliding-window, a sandwich residual in every layer, a
/// dense FFN and a tied head. No `prepare` map reads the family, so the
/// folder is the model. Its vocabulary is not Qwen's and no d1k set exists, so
/// the prompts are generated; the generation starts at the BOS id, since id 0
/// degenerates the model in the pin's own reference.
///
/// The count is 24 layers of seven groups, P1, mixer, out, join, FFN pair,
/// down, join, each one dispatch, and the embed's one group and the head's two
/// (the logits, then the pick): 24 · 7 + 3.
/// PIN(2026-10-29): 171, was 170: the head is two dispatches, a barrier between.
pub static LFM3: Row = Row {
    name: "lfm3",
    arch: refset::arch::lfm3::ARCH,
    model: Model::Folder,
    prompt: Prompt::Generated {
        first: 124_894,
        lo: 256,
        hi: 100_000,
    },
    seed: 124_894,
    recurrent: true,
    logit_abs: LFM3_LOGIT_ABS,
    deep_logit_abs: Some(LFM3_DEEP_LOGIT_ABS),
    count: Some(Count {
        groups: 171,
        dispatches: 171,
    }),
    verify: None,
    mutants: Mutants::Lfm3,
    skips: &[(
        "m_mlx_folder",
        "the folder is every clause's model and there is no prepared split to tell it against; \
             `m_logits` holds the folder's own logits to the pin",
    )],
};

/// Llama-3.1-8B-Instruct's checkpoint folder cut to its first four layers (the folder's own
/// bits, `tools/mlx-fixture-cuts`): grouped-query attention of 32 heads over 8 key heads of 128
/// values with no head norm, the rope's `llama3` frequency factors, a plain residual and a dense
/// SwiGLU in every layer, and a head of its own. No `prepare` map reads the family, so the folder
/// is the model. Its vocabulary is not Qwen's and no d1k set exists, so the prompts are
/// generated; the generation starts at the BOS id, which is the model's own start.
///
/// The count is four layers of seven groups, P1 (q, k and v are one type, so one dispatch),
/// the flash, the out projection (adding into the stream), a hand-on, the FFN's gate-up (a dense
/// layer has no router), its down (adding into the stream) and a hand-on, and the embed's one
/// group and the head's two: 4 · 7 + 3 = 31, each one dispatch. The plain residual hands on
/// because every reader of a layer's two halves (the next layer's P1 of one weight type, the
/// gate-up, the head) is a launch of a type other than F32 (`Arena::hands_on`). A cut of another
/// layer count encodes 7 · layers + 3.
pub static LLAMA: Row = Row {
    name: "llama",
    arch: refset::arch::llama::ARCH,
    model: Model::Folder,
    prompt: Prompt::Generated {
        first: 128_000,
        lo: 256,
        hi: 100_000,
    },
    seed: 128_000,
    recurrent: false,
    logit_abs: LLAMA_LOGIT_ABS,
    deep_logit_abs: None,
    count: Some(Count {
        groups: 31,
        dispatches: 31,
    }),
    verify: None,
    mutants: Mutants::Llama,
    skips: &[
        (
            "q_state",
            "the clause compares a delta layer's state and conv ring and the file has no delta \
             layer; q_chunk holds the pass's key and value rows",
        ),
        (
            "q_mark",
            "a pass's marks copy its delta stores and the file has none",
        ),
        (
            "q_mark_cut",
            "a cut back to a mark restores a delta store and the file has none",
        ),
        (
            "p_profile",
            "not on a dense FFN: the clause walks each layer's router picks and the experts' \
             stack slices of the file's own tensors",
        ),
        (
            "m_mlx_folder",
            "the folder is every clause's model and there is no prepared split to tell it \
             against; `m_logits` holds the folder's own logits to the pin",
        ),
    ],
};

/// The two clauses no dense Qwen3.5 folder's row has a contract for.
const NO_ROUTER_PROFILE: (&str, &str) = (
    "p_profile",
    "not on a dense FFN: the clause walks each layer's router picks and the experts' stack \
     slices of the file's own tensors",
);
const NO_SPLIT: (&str, &str) = (
    "m_mlx_folder",
    "the folder is every clause's model and there is no prepared split to tell it \
     against; `m_logits` holds the folder's own logits to the pin",
);

/// The clauses a dense Qwen3.5 folder's row skips, with each reason.
const QWEN35D_SKIPS: &[(&str, &str)] = &[NO_ROUTER_PROFILE, NO_SPLIT];

/// The `qwen35d9` row's: PIN(2026-12-08), the three restore clauses at their case of one kept id and
/// a prompt call of nine. On this cut the continuation's first pick is id 248044 where the cold run's
/// is 12, through the live lookup engine, the restored plain engine and the restored lookup engine
/// alike (measured 2026-12-08: the three clauses' red lines), so no restore or position count is in
/// it: the live continuation was never restored. Every engine runs a prompt call's last id as a step
/// (`Engine::prefill_next`) where the cold run (`mtp::plain`) reads it as the last row of one pass of
/// 105, so the two read different arms at positions 95 and 104; a probe of the session (not kept)
/// found a pass of 96 ids and then one of 9 bit equal to the pass of 105 on other ids. The
/// `qwen35d9q8` row, the same key over the 8-bit weights, runs all seven walks of the three clauses
/// green: the weights' content, not the shape. It is a tie (measured 2026-12-08, a probe not kept, on
/// the second Mac): in the cold pass of 105 the logits of 12 and 248044 at position 104 are 3.73611
/// and 3.73601 (a gap of 1.0e-4 at five digits), and a step in place of the pass's row at position 104 alone, or at
/// 95 alone, moves that row by up to 1.2e-3 and 1.3e-3 (the walk's two steps together, 1.5e-3, and
/// 248044 leads by 3.8e-4). The step and the pass round differently by design (`Engine::prefill_next`
/// steps a call's last id), so this walk's first pick on this cut is either id; no restore and no
/// count is in it. Re-pin: a cut whose two top logits at that row lie further apart than the arms'
/// spread.
const QWEN35D9_SKIPS: &[(&str, &str)] = &[
    NO_ROUTER_PROFILE,
    NO_SPLIT,
    (
        "v_restore_serve",
        "on this cut the first pick at one kept id and a prompt call of nine is a tie: the cold \
         pass's logits of 12 and 248044 differ by 1.0e-4 (five digits) where the walk's steps move that row by up \
         to 1.5e-3, so the walk picks 248044 (measured 2026-12-08); the `qwen35d9q8` row holds the \
         clause for this key",
    ),
    (
        "v_restore_to_plain",
        "on this cut the first pick at one kept id and a prompt call of nine is a tie: the cold \
         pass's logits of 12 and 248044 differ by 1.0e-4 (five digits) where the walk's steps move that row by up \
         to 1.5e-3, so the walk picks 248044 (measured 2026-12-08); the `qwen35d9q8` row holds the \
         clause for this key",
    ),
    (
        "v_restore_from_plain",
        "on this cut the first pick at one kept id and a prompt call of nine is a tie: the cold \
         pass's logits of 12 and 248044 differ by 1.0e-4 (five digits) where the walk's steps move that row by up \
         to 1.5e-3, so the walk picks 248044 (measured 2026-12-08); the `qwen35d9q8` row holds the \
         clause for this key",
    ),
];

/// The `qwen35d9q8` row's: PIN(2026-12-08), the two cache clauses. On this cut the plain session's
/// third pick of the 600-id prompt's request is id 248044, the end-of-text id, where the server's
/// request ends: 3 ids of the 16 the clause compares (measured 2026-12-08). The `qwen35d9` row, the
/// same key over the 4-bit weights, runs both green and holds them for the shape.
const QWEN35D9Q8_SKIPS: &[(&str, &str)] = &[
    NO_ROUTER_PROFILE,
    NO_SPLIT,
    (
        "k_cache",
        "on this cut the plain session's third pick is 248044, the end-of-text id, where the server's \
         request ends (3 of 16 ids, measured 2026-12-08); the `qwen35d9` row holds the clause for \
         this key",
    ),
    (
        "k_cache_lookup",
        "on this cut the plain session's third pick is 248044, the end-of-text id, where the server's \
         request ends (3 of 16 ids, measured 2026-12-08); the `qwen35d9` row holds the clause for \
         this key",
    ),
];

/// The clauses a dense Qwen3 folder's row skips, with each reason.
const QWEN3_SKIPS: &[(&str, &str)] = &[
    (
        "q_state",
        "the clause compares a delta layer's state and conv ring and the file has no delta \
             layer; q_chunk holds the pass's key and value rows",
    ),
    (
        "q_mark",
        "a pass's marks copy its delta stores and the file has none",
    ),
    (
        "q_mark_cut",
        "a cut back to a mark restores a delta store and the file has none",
    ),
    (
        "p_profile",
        "not on a dense FFN: the clause walks each layer's router picks and the experts' \
             stack slices of the file's own tensors",
    ),
    (
        "m_mlx_folder",
        "the folder is every clause's model and there is no prepared split to tell it \
             against; `m_logits` holds the folder's own logits to the pin",
    ),
];

/// Qwen3-8B's checkpoint folder cut to its first four layers (the folder's own bits,
/// `tools/mlx-fixture-cuts`): grouped-query attention of 32 heads over 8 key heads of 128 values
/// with a q and a k head norm and the NEOX rope, a plain residual and a dense SwiGLU in every
/// layer, and a head of its own. No `prepare` map reads the family, so the folder is the model.
/// The prompt ids are Qwen3-30B-A3B's d1k set's: the two families share a vocabulary and a
/// tokenizer; a generation starts at id 0, as that row's.
///
/// The count is four layers of seven groups, P1 (q, k and v are one type, so one dispatch), the
/// flash (it norms and ropes the query and appends the normed, roped key itself, so the head norms
/// add no group), the out projection (adding into the stream), a hand-on, the FFN's gate-up (a
/// dense layer has no router), its down (adding into the stream) and a hand-on, and the embed's one
/// group and the head's two: 4 · 7 + 3 = 31, each one dispatch. The plain residual hands on because
/// every reader of a layer's two halves (the next layer's P1 of one weight type, the gate-up, the
/// head) is a launch of a type other than F32 (`Arena::hands_on`): every projection of the folder
/// is 4-bit with groups of 64. A cut of another layer count encodes 7 · layers + 3.
///
/// The verify's count is four attention layers of 8 groups and 8 dispatches (P1, the flash's
/// append and its flash, the out, two hand-ons, the pair, the down), the embed's 1 and 1 and the
/// head's 2 groups of 1 + 2 dispatches: 1 + 4 · 8 + 2 = 35 groups, 1 + 4 · 8 + 3 = 36 dispatches,
/// 34 barriers.
pub static QWEN3: Row = Row {
    name: "qwen3",
    arch: "qwen3",
    model: Model::Folder,
    prompt: Prompt::D1k {
        ik: &refset::arch::qwen3moe::fixture::IK,
        set: refset::arch::qwen3moe::fixture::D1K,
    },
    seed: 0,
    recurrent: false,
    logit_abs: QWEN3_LOGIT_ABS,
    deep_logit_abs: None,
    count: Some(Count {
        groups: 31,
        dispatches: 31,
    }),
    verify: Some(Count {
        groups: 35,
        dispatches: 36,
    }),
    mutants: Mutants::Qwen3,
    skips: QWEN3_SKIPS,
};

/// Qwen3-4B-Instruct-2507's checkpoint folder cut to its first four layers (`tools/mlx-fixture-cuts`),
/// the dense Qwen3 of the `qwen3` row at hidden width 2560 and with its head tied to the embedding:
/// the cut keeps no `lm_head` tensor and the config's `tie_word_embeddings` true, so the session's
/// head reads the embedding's table (`check::head_tensor`). The prompt ids and the generation's
/// first id are the `qwen3` row's.
///
/// The count is the `qwen3` row's: four layers of seven groups and the ends' three, 4 · 7 + 3 = 31,
/// each one dispatch. The tied head adds none: it is the head's logits and pick, over the table.
pub static QWEN3T: Row = Row {
    name: "qwen3t",
    arch: "qwen3t",
    model: Model::Folder,
    prompt: Prompt::D1k {
        ik: &refset::arch::qwen3moe::fixture::IK,
        set: refset::arch::qwen3moe::fixture::D1K,
    },
    seed: 0,
    recurrent: false,
    logit_abs: QWEN3T_LOGIT_ABS,
    deep_logit_abs: None,
    count: Some(Count {
        groups: 31,
        dispatches: 31,
    }),
    verify: None,
    mutants: Mutants::Qwen3,
    skips: QWEN3_SKIPS,
};

/// Qwen2.5-Coder-7B-Instruct's checkpoint folder cut to its first four layers
/// (`tools/mlx-fixture-cuts/qwen2-mlx.json`): grouped-query attention of 28 heads over 4 key
/// heads of 128 values (a group of seven) with a bias on the q, k and v projections, the NEOX rope
/// and no head norm, a plain residual and a dense SwiGLU in every layer, and a head of its own,
/// at hidden width 3584. The prompt ids and the generation's first id are the `qwen3` row's.
///
/// The count is the `qwen3` row's with one group a layer for the biases: four layers of eight
/// groups (P1, the bias add, the flash, the out projection, a hand-on after the mixer, the
/// gate-up, the down, a hand-on after the FFN) and the ends' three, 4 · 8 + 3 = 35, each one
/// dispatch (the biases are added to the rows in one launch).
pub static QWEN2: Row = Row {
    name: "qwen2",
    arch: "qwen2",
    model: Model::Folder,
    prompt: Prompt::D1k {
        ik: &refset::arch::qwen3moe::fixture::IK,
        set: refset::arch::qwen3moe::fixture::D1K,
    },
    seed: 0,
    recurrent: false,
    logit_abs: QWEN2_LOGIT_ABS,
    deep_logit_abs: None,
    count: Some(Count {
        groups: 35,
        dispatches: 35,
    }),
    verify: None,
    mutants: Mutants::Qwen2,
    skips: QWEN3_SKIPS,
};

/// Inkling 2 Mini's checkpoint folder cut to 13 stored layers with every expert
/// (`tools/mlx-fixture-cuts/inkling2-mlx.json`: the core's six run three times, 25 visits), on
/// the family's own session (`bloomery_metal::arch::inkling2`) and clauses (`ink2.rs`), which
/// read the row's name, architecture, folder, band and mutants. The qwen session's clauses run on
/// no such row, so its other fields are the defaults no clause reads.
pub static INKLING2: Row = Row {
    name: "inkling2",
    arch: "inkling2",
    model: Model::Family,
    prompt: Prompt::Generated {
        first: 0,
        lo: 0,
        hi: 0,
    },
    seed: 0,
    recurrent: false,
    logit_abs: INKLING2_LOGIT_ABS,
    deep_logit_abs: None,
    count: None,
    verify: None,
    mutants: Mutants::Inkling2,
    skips: &[],
};

/// The Qwen4 (`qwen4exp`) family's session on a GGUF file (`--model PATH`, or the first shard of
/// `qwen4exp-mlxsplit` under the fixture root), on the family's own clauses (`qwen4.rs`): the
/// sequence byte form and the server's prompt cache. No pin is read: the clauses compare a restored
/// sequence with the session's own straight run, so the row has no band, no count and no kernel
/// mutants of its own, and its prompt ids are the generator's (`Prompt::Generated`, a range inside
/// the vocabulary the clause folds them into).
pub static QWEN38: Row = Row {
    name: "qwen38",
    arch: "qwen4exp",
    model: Model::File,
    prompt: Prompt::Generated {
        first: 1000,
        lo: 1000,
        hi: 100_000,
    },
    seed: 0,
    recurrent: true,
    logit_abs: 0.0,
    deep_logit_abs: None,
    count: None,
    verify: None,
    mutants: Mutants::None,
    skips: &[],
};

/// Every row, the default first.
pub static ROWS: [&Row; 14] = [
    &QWEN35MOE,
    &QWEN3MOE,
    &QWEN38D,
    &QWEN35D4,
    &KESTREL,
    &QWEN35D9,
    &QWEN35D9Q8,
    &LFM3,
    &LLAMA,
    &QWEN3,
    &QWEN3T,
    &QWEN2,
    &INKLING2,
    &QWEN38,
];

/// The row `--row` names.
pub fn find(name: &str) -> Option<&'static Row> {
    ROWS.iter().copied().find(|r| r.name == name)
}

static CURRENT: OnceLock<&'static Row> = OnceLock::new();

/// Fix the row this process runs. Once, before any clause.
pub fn select(row: &'static Row) {
    if CURRENT.set(row).is_err() {
        panic!("the gate selects its row once, in main");
    }
}

/// The row this process runs.
pub fn current() -> &'static Row {
    CURRENT
        .get()
        .expect("main selects the row before a clause reads it")
}
