//! The card kernels by weight type, by operation: which entry of the common
//! card kernel crate (`crates/gpu`) runs a file tensor of a given
//! [`GgmlType`]. Each operation reads one column of the type's row
//! ([`gguf::QRow::card`]), where a type's card support is stated with the
//! rest of its facts; `gguf::card` documents each entry's launcher and the
//! layouts the entries read. A tag with no row has no entry.
//!
//! The card bytes of an activation form are here too ([`q8_act_bytes`],
//! [`q8_blocks32_bytes`]) and of one run of the card leg's buffers
//! ([`leg_bytes`]), and the form a card route holds a run in
//! ([`ffn::RouteForm`]): the forms every card leg, plan and family sizes, in
//! one place.

use gguf::GgmlType;
pub use gguf::card::{
    DownAct, DownEntry, EmbedEntry, GateUpEntry, GemmEntry, HeadEntry, SiteAct, SiteEntry,
};
use models::Role;

use crate::placement::{ModelTensor, PlacementError};

pub mod attention;
pub mod ffn;
pub mod heads;
pub mod narrow;

/// The common card gate·up `_sel` entry that runs a stack of type `ty`.
#[must_use]
pub const fn gate_up(ty: GgmlType) -> Option<GateUpEntry> {
    ty.card().gate_up
}

/// The common card gate·up `_sel` entries over a gate and an up of two types
/// (`crates/gpu/src/gate_up_pair.rs`), the gate's type first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateUpPair {
    /// `iq2_xxs_iq1_m_gate_up_sel`.
    Iq2xxsIq1m,
    /// `iq2_s_iq2_xs_gate_up_sel`.
    Iq2sIq2xs,
    /// `iq1_m_iq1_s_gate_up_sel`.
    Iq1mIq1s,
}

/// The entry that runs a gate stack of type `gate` and an up stack of type `up`, two types; `None`
/// for a pair no entry reads and for one type, which is [`gate_up`]'s.
#[must_use]
pub const fn gate_up_pair(gate: GgmlType, up: GgmlType) -> Option<GateUpPair> {
    match (gate, up) {
        (GgmlType::IQ2_XXS, GgmlType::IQ1_M) => Some(GateUpPair::Iq2xxsIq1m),
        (GgmlType::IQ2_S, GgmlType::IQ2_XS) => Some(GateUpPair::Iq2sIq2xs),
        (GgmlType::IQ1_M, GgmlType::IQ1_S) => Some(GateUpPair::Iq1mIq1s),
        _ => None,
    }
}

/// The common card down `_sel` entry that runs a stack of type `ty`, and the
/// activation form it reads.
#[must_use]
pub const fn down(ty: GgmlType) -> Option<(DownEntry, DownAct)> {
    ty.card().down
}

/// The common card `_sel` entry that runs an ungated up stack of type `ty`
/// (an expert with no gate, `h = rule(up · x)`), which is the [`down`] entry
/// of the stack's type whose activation is the 32-value [`DownAct::Q8Blocks32`]:
/// an up is a down-shaped `_sel` that reads column `s` for slot `s`, over
/// columns that repeat the token's row once per slot, so no entry needs a
/// second column rule.
#[must_use]
pub const fn up(ty: GgmlType) -> Option<DownEntry> {
    match down(ty) {
        Some((entry, DownAct::Q8Blocks32)) => Some(entry),
        _ => None,
    }
}

/// The prompt-path GEMM entry that runs a stack of type `ty`.
#[must_use]
pub const fn gemm(ty: GgmlType) -> Option<GemmEntry> {
    ty.card().gemm
}

/// The rows of a tile of the prompt GEMMs ([`gemm`]) over q8 rows, which read a matrix in whole tiles.
pub const GEMM_ROWS: usize = 16;

/// Whether the launch of more than [`narrow::COLS`] rows that a dense site of type `ty` runs takes a matrix of `rows`
/// rows: over q8 rows ([`SiteEntry::reads_wide`]) it is a GEMM, whole tiles of [`GEMM_ROWS`]; over f32 rows, or for a
/// type no dense site reads, any count.
#[must_use]
pub const fn wide_takes_rows(ty: GgmlType, rows: usize) -> bool {
    match dense(ty) {
        Some(site) if !matches!(site.reads_wide(), SiteAct::F32) => {
            rows > 0 && rows.is_multiple_of(GEMM_ROWS)
        }
        _ => true,
    }
}

/// Whether the prompt GEMM `entry` reads its activation in 32-value blocks
/// (`Gemm32Weight`'s entries: Q8_0, Q5_0, Q5_1, IQ4_NL, Q2_0 and NVFP4, over a
/// `GemmAct32`), else in the grouped GEMM's q8_1 blocks of 128 (`GemmAct`):
/// the form a prompt walk quantizes a unit's normed rows and SwiGLU rows into
/// for a stack of that type.
#[must_use]
pub const fn gemm_reads_blocks32(entry: GemmEntry) -> bool {
    match entry {
        GemmEntry::Q8_0
        | GemmEntry::Q5_0
        | GemmEntry::Q5_1
        | GemmEntry::Iq4nl
        | GemmEntry::Q2_0
        | GemmEntry::Nvfp4
        | GemmEntry::Mxfp8 => true,
        GemmEntry::Q2k
        | GemmEntry::Q3k
        | GemmEntry::Q4k
        | GemmEntry::Q5k
        | GemmEntry::Q6k
        | GemmEntry::Iq2xxs
        | GemmEntry::Iq2xs
        | GemmEntry::Iq2s
        | GemmEntry::Iq1s
        | GemmEntry::Iq1m
        | GemmEntry::Q1_0
        | GemmEntry::Iq3xxs
        | GemmEntry::Iq3s
        | GemmEntry::Iq4xs => false,
    }
}

/// How a prompt batch over a route table turns a layer's gate and up products into the rows its
/// down's GEMM reads: the launches `bloomery_gpu::gemm::enqueue_gemm_batch` runs between the route
/// table and the down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchFold {
    /// The grouped gate GEMM's f32 rows, then the grouped up GEMM, whose SwiGLU epilogue writes the
    /// 32-value rows.
    UpEpilogue32,
    /// The 32-value gate and up, whose SwiGLU writes the 32-value rows.
    GateUp32,
    /// The gate's and the up's f32 rows, each through the GEMM of the form it reads, then the
    /// K-quant quantizer over them, which writes the q8_1 rows of 128 values: it reads f32 rows
    /// alone, so it follows a gate and up of either form.
    Rows128,
}

impl BatchFold {
    /// The fold of a gate and up whose GEMM reads 32-value blocks (`gate_up32`, else the grouped
    /// GEMM's) over a down whose GEMM does (`down32`).
    #[must_use]
    pub const fn of(gate_up32: bool, down32: bool) -> BatchFold {
        match (gate_up32, down32) {
            (false, true) => BatchFold::UpEpilogue32,
            (true, true) => BatchFold::GateUp32,
            (false | true, false) => BatchFold::Rows128,
        }
    }

    /// Whether the fold writes 32-value rows, else the q8_1 rows of 128 values.
    #[must_use]
    pub const fn writes_blocks32(self) -> bool {
        match self {
            BatchFold::UpEpilogue32 | BatchFold::GateUp32 => true,
            BatchFold::Rows128 => false,
        }
    }
}

/// The prompt batch's fold for a layer of these gate, up and down types. `None` where the layer
/// has no prompt batch: a type no prompt GEMM reads ([`gemm`]), a gate and an up whose GEMMs read
/// two forms, or a fold whose rows are not the ones the down reads. The plan keeps such a layer
/// off the card of a body that runs its card experts through the batch
/// ([`accepts::qwen38_pair`](super::accepts::qwen38_pair)).
#[must_use]
pub const fn batch_fold([gate, up, down]: [GgmlType; 3]) -> Option<BatchFold> {
    let (Some(gate), Some(up), Some(down)) = (gemm(gate), gemm(up), gemm(down)) else {
        return None;
    };
    let (gate32, up32) = (gemm_reads_blocks32(gate), gemm_reads_blocks32(up));
    let down32 = gemm_reads_blocks32(down);
    let fold = BatchFold::of(gate32, down32);
    if gate32 == up32 && fold.writes_blocks32() == down32 {
        Some(fold)
    } else {
        None
    }
}

/// The dense gemv site launch family for a file tensor of type `ty`.
#[must_use]
pub const fn dense(ty: GgmlType) -> Option<SiteEntry> {
    ty.card().dense
}

/// The lm_head launch family for an `output.weight` of type `ty`.
#[must_use]
pub const fn head(ty: GgmlType) -> Option<HeadEntry> {
    ty.card().head
}

/// Whether a row-list launch reads an `output.weight` of type `ty`: a draft's head over a list of
/// the vocabulary's ids reads those rows alone, in place, instead of the whole matrix [`head`]'s
/// launch reads (`bloomery_gpu::head_rows` for the types that read q8_1 rows, `q8f32`'s `_ids`
/// entries for those that read f32 rows).
#[must_use]
pub const fn head_rows(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q8_0
            | GgmlType::BF16
            | GgmlType::MXFP8
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::IQ4_XS
    )
}

/// The card embedding row lookup for a token table of type `ty`.
#[must_use]
pub const fn embed(ty: GgmlType) -> Option<EmbedEntry> {
    ty.card().embed
}

/// Whether the host tier runs a routed stack of type `ty` whose rows contract `k` values: the
/// host's side of the executor facts the card's entries above state. The host union's passes
/// run fused rows only, so `ty` needs a fused kernel on this machine ([`qdot::supports`], its ISA
/// included) and `k` whole units of its row ([`qdot::fuses`]); `Err` names which is missing.
/// Holding a stack's bytes is no such fact. The plan's split
/// ([`crate::placement::routed_row_on`]) and the host tier's load
/// (`model::ops::host_stack_runs`) ask this one rule.
pub fn host_stack(ty: GgmlType, k: usize) -> Result<(), qdot::QdotError> {
    if !qdot::supports(ty) {
        return Err(qdot::QdotError::UnsupportedType(ty));
    }
    if !qdot::fuses(ty, k) {
        return Err(qdot::QdotError::UnalignedK {
            k,
            gran: qdot::k_granularity(ty),
        });
    }
    Ok(())
}

/// The widest K of a q8_1 activation column ([`DownAct::Q8Act`], [`SiteAct::Q8x128`]): the widest
/// K-quant input of the models this engine runs, a dense FFN down of 33,792 values (Kimi K3's
/// lead layer, a Q6_K site); Mistral Large 4's lead layer takes 24,576, and DeepSeek-V4.1's
/// `hc_{attn,ffn}_fn`, which read all four residual streams, 4 × 5120. The one owner: the card's
/// `Q8Act` refuses a width past it at load, [`check_q8_act_width`] refuses it at the plan, and a
/// header check reads the same number.
pub const Q8_ACT_MAX_K: usize = 33_792;

/// Whether the dense matrix `t` fits the card's q8_1 activation: a site of a dense role
/// (attention, hyper-connection, shared expert, dense FFN) that reads q8_1 columns
/// ([`SiteAct::Q8x128`]) contracts `dims[0]` values per row, and a width past [`Q8_ACT_MAX_K`] is
/// refused by name here, at the plan, where the card's `Q8Act` would refuse it after the load
/// has read the file.
///
/// # Errors
///
/// [`PlacementError::Tensor`] naming the tensor, its type and the width.
pub fn check_q8_act_width(t: &ModelTensor) -> Result<(), PlacementError> {
    let dense_role = matches!(
        t.role,
        Role::Attention | Role::HyperConnection | Role::SharedExpert | Role::DenseFfn
    );
    let (true, Some(&k), Some(entry)) =
        (dense_role && t.dims.len() >= 2, t.dims.first(), dense(t.ty))
    else {
        return Ok(());
    };
    if entry.reads_at(k) == SiteAct::Q8x128 && k > Q8_ACT_MAX_K as u64 {
        return Err(PlacementError::tensor(
            t,
            format!(
                "a {} site reads q8_1 columns of {k} values, past the card activation's \
                 {Q8_ACT_MAX_K} (kernels::Q8_ACT_MAX_K)",
                t.ty
            ),
        ));
    }
    Ok(())
}

/// The card bytes of the q8_1 activation of `cols` columns of `k` values
/// ([`DownAct::Q8Act`], [`SiteAct::Q8x128`]): the five planes at `n_sb = k / 256`
/// super-blocks a column — the codes at the q3 (`8 · 64 · ceil(n_sb / 2)`
/// bytes), q4 (`4 · 256 · ceil(n_sb / 4)`) and q6 (`4 · 128 · ceil(n_sb / 2)`)
/// permutations, the sums (`4 · 8 · n_sb`) and the scales (`4 · 2 · n_sb`).
/// A width that is not a whole number of super-blocks counts the super-blocks
/// it holds; a form whose last super-block is padded passes the padded width.
#[must_use]
pub const fn q8_act_bytes(cols: u64, k: u64) -> u64 {
    match try_q8_act_bytes(cols, k) {
        Some(bytes) => bytes,
        None => panic!("q8_act_bytes: activation bytes overflow u64"),
    }
}

/// [`q8_act_bytes`] with overflow returned to the placement boundary.
#[must_use]
pub(crate) const fn try_q8_act_bytes(cols: u64, k: u64) -> Option<u64> {
    let n_sb = (k / 256) as u128;
    // A u64 width's per-column count fits u128; its column product may not.
    let per_col = 512 * n_sb.div_ceil(2)
        + 1024 * n_sb.div_ceil(4)
        + 512 * n_sb.div_ceil(2)
        + 32 * n_sb
        + 8 * n_sb;
    let Some(bytes) = per_col.checked_mul(cols as u128) else {
        return None;
    };
    if bytes > u64::MAX as u128 {
        None
    } else {
        Some(bytes as u64)
    }
}

/// The card bytes of the 32-value q8_1 activation of `cols` columns of `k`
/// values ([`DownAct::Q8Blocks32`], `Q8Blocks32` in `crates/gpu/src/q5.rs`):
/// per column `256 · ceil(k_blocks / 32)` code words and `k_blocks` block sums
/// and scales, four bytes each, `k_blocks = k / 32`.
#[must_use]
pub const fn q8_blocks32_bytes(cols: u64, k: u64) -> u64 {
    match try_q8_blocks32_bytes(cols, k) {
        Some(bytes) => bytes,
        None => panic!("q8_blocks32_bytes: activation bytes overflow u64"),
    }
}

/// [`q8_blocks32_bytes`] with overflow returned to the placement boundary.
#[must_use]
const fn try_q8_blocks32_bytes(cols: u64, k: u64) -> Option<u64> {
    let k_blocks = (k / 32) as u128;
    let per_col = 4 * (256 * k_blocks.div_ceil(32) + 2 * k_blocks);
    let Some(bytes) = per_col.checked_mul(cols as u128) else {
        return None;
    };
    if bytes > u64::MAX as u128 {
        None
    } else {
        Some(bytes as u64)
    }
}

/// The card bytes of the q8 blocks of 32 values a wide GEMM reads (`GemmAct32`,
/// [`SiteAct::Q8x32`] on the wide arm) for `cols` columns of `k` values: per
/// 64-value step sixteen code words, two scales and two sums. Panics by name
/// on a count past u64.
#[must_use]
pub const fn gemm_act32_bytes(cols: u64, k: u64) -> u64 {
    match attention::wide32_bytes(cols, k) {
        Some(bytes) => bytes,
        None => panic!("gemm_act32_bytes: activation bytes overflow u64"),
    }
}

/// Bytes of one native FP4 column of `k` values, held beside the q8 blocks of 32
/// where a build has the native FP4 products: a code nibble a value, a scale
/// byte a 16-value block and the column's f32 scale. A width that is no
/// multiple of 64 has no native form.
#[must_use]
pub const fn native_fp4_col_bytes(k: u64) -> u64 {
    if k.is_multiple_of(64) {
        k / 2 + k / 16 + 4
    } else {
        0
    }
}

/// Bytes of one column of `k` values as the fused NVFP4 gate and up launch writes it
/// (`GemmAct32::new_gate_up_output` where a build has the native FP4 products): the native FP4 column,
/// a frame word a 64-value step and an arrival word. 0 at a width with no native form.
#[must_use]
pub const fn gate_up_fp4_col_bytes(k: u64) -> u64 {
    match native_fp4_col_bytes(k) {
        0 => 0,
        fp4 => fp4 + k / 16 + 4,
    }
}

/// Bytes of one native FP8 column of `k` values (an MXFP8 form), which a build with the native
/// FP8 products holds for its E4M3 sites: a byte a value, a scale byte a 32-value block and the
/// column's refusal word. A width that is no multiple of 128 has no native form.
#[must_use]
pub const fn native_mxfp8_col_bytes(k: u64) -> u64 {
    if k.is_multiple_of(128) {
        k + k / 32 + 4
    } else {
        0
    }
}

/// The fewest rows a prompt unit reads a matrix made on the card at (`gemm::TWIN_ROWS`): making one costs about what
/// its file's product costs over a hundred rows.
pub const TWIN_ROWS: u64 = 128;

/// Whether a build with the native FP8 product makes MXFP8 planes of a matrix of type `ty` on the card
/// (`gemm/twin/fp8.rs`): the K- and I-quants, Q2_0 and IQ4_NL.
#[must_use]
pub const fn mxfp8_twin(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::IQ1_S
            | GgmlType::IQ1_M
            | GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S
            | GgmlType::IQ4_XS
            | GgmlType::Q2_0
            | GgmlType::IQ4_NL
    )
}

/// Card bytes of a slot of MXFP8 planes of `values` values: a byte a value and a scale byte a 32-value block.
#[must_use]
pub const fn mxfp8_slot_bytes(values: u64) -> u64 {
    values + values / 32
}

/// Values one f32 scale of an int8 form covers (`gemm/twin/int8.rs`): a file super-block.
pub const INT8_RUN: u64 = 256;

/// Runs of [`INT8_RUN`] values a residual stream has at most where its mix reads int8 columns, which its norm writes: the
/// norm (`hc_gated/int8.rs`) holds a value of each run a thread, and a plan leaves a wider stream's connections at the
/// file's values. Flash-Next's 2,560 values are ten; the registers of the six more a chunk of the norm has room for leave
/// two of its blocks on a core where three stand.
pub const INT8_NORM_RUNS: u64 = 10;

/// The lines, rows or columns, a tile of the int8 product reads the scales of: a form holds them for whole tiles.
pub const INT8_TILE: u64 = 128;

/// The 8-bit form a long prompt unit reads a low-bit matrix in, made on the card from the file's bytes, and the rows it
/// multiplies with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TwinForm {
    /// E4M3 codes under a power-of-two scale a 32 values.
    Mxfp8,
    /// Int8 codes under an f32 scale a [`INT8_RUN`] values.
    Int8,
}

impl TwinForm {
    /// Whether a build with the native FP8 and int8 products makes this form of a matrix of type `ty` ([`mxfp8_twin`]:
    /// both writers decode the same types).
    #[must_use]
    pub const fn takes(self, ty: GgmlType) -> bool {
        mxfp8_twin(ty)
    }

    /// Whether such a build makes this form of a matrix of BF16 values: int8 alone, whose writer reads values as well
    /// (`gemm/twin/int8/write.rs`).
    #[must_use]
    pub const fn takes_values(self) -> bool {
        matches!(self, TwinForm::Int8)
    }

    /// The f32 scales of `lines` rows or columns of `k` values; 0 in a form whose scales are bytes beside its codes.
    #[must_use]
    pub const fn scales(self, lines: u64, k: u64) -> u64 {
        match self {
            TwinForm::Mxfp8 => 0,
            TwinForm::Int8 => lines.next_multiple_of(INT8_TILE) * (k / INT8_RUN),
        }
    }

    /// Card bytes of a slot with room for each of `of`, matrices of rows by values a row, in turn; 0 for none.
    #[must_use]
    pub fn slot_bytes(self, of: impl IntoIterator<Item = (u64, u64)> + Clone) -> u64 {
        let values = of.clone().into_iter().map(|(rows, k)| rows * k).max();
        let scales = of.into_iter().map(|(rows, k)| self.scales(rows, k)).max();
        let (values, scales) = (values.unwrap_or(0), scales.unwrap_or(0));
        match self {
            TwinForm::Mxfp8 => mxfp8_slot_bytes(values),
            TwinForm::Int8 => values + 4 * scales,
        }
    }

    /// Card bytes a load's slots of this form hold once beside them: the int8 form's two u32 counts of the blocks off
    /// by more than their MXFP8 form (`gemm/twin/int8.rs`).
    #[must_use]
    pub const fn once_bytes(self) -> u64 {
        match self {
            TwinForm::Mxfp8 => 0,
            TwinForm::Int8 => 2 * 4,
        }
    }

    /// Card bytes of `cols` rows of `k` values in this form, those a matrix in it multiplies.
    #[must_use]
    pub const fn act_bytes(self, cols: u64, k: u64) -> u64 {
        match self {
            TwinForm::Mxfp8 => cols * native_mxfp8_col_bytes(k),
            TwinForm::Int8 => cols * k + 4 * self.scales(cols, k),
        }
    }
}

/// The card bytes `cols` columns of `k` values hold in the quantized forms
/// the wide dense sites of file types `tys` read ([`SiteEntry::reads_wide`]):
/// the q8_1 blocks of 128 ([`q8_act_bytes`]) when one reads them, the q8
/// blocks of 32 ([`gemm_act32_bytes`]) when one reads those or
/// [`SiteAct::Q8Blocks32`] (whose GEMM reads the same blocks), nothing for a
/// site of the f32 rows, which are the caller's. A type with no dense site
/// reads no form. The one rule a load allocates its wide rows' forms by and
/// a plan counts them by.
#[must_use]
pub fn wide_act_bytes(tys: impl IntoIterator<Item = GgmlType>, cols: u64, k: u64) -> u64 {
    let forms = tys
        .into_iter()
        .filter_map(dense)
        .fold(attention::Forms::default(), |forms, entry| {
            forms.with(entry.reads_wide())
        });
    match forms.bytes(cols, k) {
        Some(bytes) => bytes,
        None => panic!("wide_act_bytes: activation bytes overflow u64"),
    }
}

/// The down activation forms ([`DownAct`]) a card leg's buffers hold: the
/// forms the downs of the layers a load runs on them read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DownForms {
    q8_act: bool,
    blocks32: bool,
}

impl DownForms {
    /// No form: a load with no layer of the kind.
    pub const NONE: DownForms = DownForms {
        q8_act: false,
        blocks32: false,
    };

    /// The one form `act`.
    #[must_use]
    pub const fn of(act: DownAct) -> DownForms {
        DownForms::NONE.with(act)
    }

    /// These forms and `act`.
    #[must_use]
    pub const fn with(self, act: DownAct) -> DownForms {
        match act {
            DownAct::Q8Act => DownForms {
                q8_act: true,
                ..self
            },
            DownAct::Q8Blocks32 => DownForms {
                blocks32: true,
                ..self
            },
        }
    }

    /// Whether `act` is one of the forms.
    #[must_use]
    pub const fn holds(self, act: DownAct) -> bool {
        match act {
            DownAct::Q8Act => self.q8_act,
            DownAct::Q8Blocks32 => self.blocks32,
        }
    }
}

/// The card bytes of one run of the card leg's buffers
/// (`bloomery_gpu::card_leg::LegBufs`) for up to `cap` tokens of `n` values,
/// `slots_per_col` slots a token, through experts of `ff` rows, the slots'
/// columns held in each form of `downs`: the q8_1 of the tokens' rows (a
/// column a token), the gate·up's rows (`ff` values a slot), the slots'
/// columns in each form and the down's rows (`n` values a slot). The one
/// formula of those bytes: the leg's buffers and every plan that reserves
/// them read it.
#[must_use]
pub const fn leg_bytes(cap: u64, slots_per_col: u64, n: u64, ff: u64, downs: DownForms) -> u64 {
    match try_leg_bytes(cap, slots_per_col, n, ff, downs) {
        Some(bytes) => bytes,
        None => panic!("leg_bytes: scratch bytes overflow u64"),
    }
}

/// [`leg_bytes`] with overflow returned to the placement boundary. This
/// counts the same whole blocks and padded planes as the infallible sizing.
#[must_use]
pub(crate) const fn try_leg_bytes(
    cap: u64,
    slots_per_col: u64,
    n: u64,
    ff: u64,
    downs: DownForms,
) -> Option<u64> {
    let Some(slots) = cap.checked_mul(slots_per_col) else {
        return None;
    };
    let Some(row_bytes) = slots.checked_mul(4) else {
        return None;
    };
    let Some(h) = row_bytes.checked_mul(ff) else {
        return None;
    };
    let Some(down) = row_bytes.checked_mul(n) else {
        return None;
    };
    let Some(input) = try_q8_act_bytes(cap, n) else {
        return None;
    };
    let q8 = if downs.q8_act {
        let Some(bytes) = try_q8_act_bytes(slots, ff) else {
            return None;
        };
        bytes
    } else {
        0
    };
    let b32 = if downs.blocks32 {
        let Some(bytes) = try_q8_blocks32_bytes(slots, ff) else {
            return None;
        };
        bytes
    } else {
        0
    };
    let bytes = input as u128 + h as u128 + q8 as u128 + b32 as u128 + down as u128;
    if bytes > u64::MAX as u128 {
        None
    } else {
        Some(bytes as u64)
    }
}

/// Whether the common card leg (`crates/gpu/src/card_leg.rs`) launches the
/// gate·up entry of a routed gate or up stack of type `ty` in the file's
/// blocks ([`crate::placement::CardFormat::KQuant`]): the table's [`gate_up`]
/// row, for the entries whose launchers read a `Q8Act` of more columns than a
/// run uses. The Q8_0 and Q6_K rows have launchers of that shape and arms in the
/// leg, but only programs whose selected gate·up policy admits them read those
/// arms ([`crate::accepts::prompt_leg_gate_up`]).
/// A stack in its planes is [`card_planes_runs`]'.
#[must_use]
pub const fn card_gate_up_runs(ty: GgmlType) -> bool {
    matches!(
        gate_up(ty),
        Some(
            GateUpEntry::Q4k
                | GateUpEntry::Q5k
                | GateUpEntry::Mxfp4
                | GateUpEntry::Iq2xxs
                | GateUpEntry::Iq2xs
                | GateUpEntry::Iq2s
                | GateUpEntry::Iq1s
                | GateUpEntry::Iq1m
                | GateUpEntry::Q1_0
                | GateUpEntry::Q2k
                | GateUpEntry::Q2_0
                | GateUpEntry::Q3k
                | GateUpEntry::Iq3xxs
                | GateUpEntry::Iq3s
                | GateUpEntry::Iq4xs
        )
    )
}

/// Whether the common card leg launches the down entry of a routed down stack
/// of type `ty` in the file's blocks: the table's [`down`] row, for the entries whose launchers take
/// an activation of more columns than a run uses, with the form the leg
/// quantizes for them: the 128-value [`DownAct::Q8Act`] (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
/// MXFP4, Q1_0, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ4_XS) or the 32-value [`DownAct::Q8Blocks32`]
/// (Q5_1, Q8_0, IQ4_NL, Q2_0). A Q6_K down reads [`DownAct::Q8Act`], the form the
/// common families' down buffers hold. The Q5_0 row reads the packed layout,
/// not the file's blocks.
#[must_use]
pub const fn card_down_runs(ty: GgmlType) -> bool {
    matches!(
        down(ty),
        Some((
            DownEntry::Q3k
                | DownEntry::Q4k
                | DownEntry::Q5k
                | DownEntry::Q6k
                | DownEntry::Mxfp4
                | DownEntry::Iq2xxs
                | DownEntry::Iq2xs
                | DownEntry::Iq2s
                | DownEntry::Iq1s
                | DownEntry::Iq1m
                | DownEntry::Q1_0
                | DownEntry::Iq3xxs
                | DownEntry::Iq3s
                | DownEntry::Iq4xs
                | DownEntry::Q2k,
            DownAct::Q8Act
        )) | Some((
            DownEntry::Q5_1 | DownEntry::Q8_0 | DownEntry::Iq4nl | DownEntry::Q2_0,
            DownAct::Q8Blocks32
        ))
    )
}

/// Whether the common card leg's relu² form launches the 32-value-block `_sel`
/// of a routed stack of type `ty`, in either role: the [`up`] entry of an
/// ungated up stack, or the [`down`] entry of the same form: Q5_1, Q8_0 and
/// IQ4_NL (the 32-value downs of [`card_down_runs`], stacks in the file's
/// blocks) and Q5_0, whose stack is in the packed layout its entry reads
/// ([`crate::placement::CardFormat::Q5_0`], `accepts::leg_card_format`).
#[must_use]
pub const fn card_sel32_runs(ty: GgmlType) -> bool {
    matches!(
        up(ty),
        Some(DownEntry::Q5_0 | DownEntry::Q5_1 | DownEntry::Q8_0 | DownEntry::Iq4nl)
    )
}

/// Whether a type runs in every role the common leg launches
/// ([`card_gate_up_runs`] and [`card_down_runs`]). The plans do not read
/// this: each role has its own arm, so a Q6_K down (in [`card_down_runs`],
/// not here) is on the card beside a gate and up [`card_gate_up_runs`] admits.
#[must_use]
pub const fn card_runs(ty: GgmlType) -> bool {
    card_gate_up_runs(ty) && card_down_runs(ty)
}

/// Whether the common card leg runs a routed down stack of `ty` over the
/// 128-value [`DownAct::Q8Act`]: the one form the mimo2 and solar2 bodies'
/// leg buffers and an expert tier card's leg hold, so their plans place a
/// down only by this. Q3_K and Q6_K are two; the 32-value downs (Q5_1, Q8_0, IQ4_NL, Q2_0)
/// are not.
#[must_use]
pub const fn card_q8act_down_runs(ty: GgmlType) -> bool {
    card_down_runs(ty) && matches!(down(ty), Some((_, DownAct::Q8Act)))
}

/// Whether the common card leg runs a routed stack of `ty` in its planes
/// ([`crate::placement::CardFormat::Nvfp4Planes`], a tensor scale an expert)
/// in every role: NVFP4, whose gate·up reads a `Q8Act` and whose down reads
/// the 32-value [`DownAct::Q8Blocks32`]. Its own rule beside [`card_runs`],
/// whose stacks are the file's blocks.
#[must_use]
pub const fn card_planes_runs(ty: GgmlType) -> bool {
    matches!(gate_up(ty), Some(GateUpEntry::Nvfp4))
        && matches!(down(ty), Some((DownEntry::Nvfp4, DownAct::Q8Blocks32)))
}

/// Whether the common card leg's relu² form ([`card_sel32_runs`]'s) launches a routed stack of
/// `ty`, in either role: the 32-value-block types and NVFP4 in its planes ([`card_planes_runs`]:
/// NVFP4 and a checkpoint folder's NVFP4_ROWS), whose up and down are one `_sel` over the
/// 32-value activation (`nvfp4_gemv_sel32`: a row width of any multiple of 64). The rule of
/// every caller that picks a relu² leg; [`card_sel32_runs`] keeps its meaning, the types whose
/// `_sel` the 32-value-block entries launch.
#[must_use]
pub const fn card_relu2_runs(ty: GgmlType) -> bool {
    card_sel32_runs(ty) || card_planes_runs(ty)
}

/// Whether the common card leg's relu² step launches run a routed stack of `ty` by the raw-block
/// i-quant `_sel` over the 32-value activation (`quant_sel`'s `down32` entries, one warp a row,
/// each 32-value sub-block dotted with its own activation block): IQ1_S and IQ2_XXS, the routed
/// types of Amazon Ergo's 1.8 bpw file. Their table row names the 128-value [`DownAct::Q8Act`]
/// for the gated leg's down; the relu² leg reads them over the form its buffers hold, as it does
/// MXFP4. The other i-quants have no such entry, and the leg refuses them by name.
#[must_use]
pub const fn relu2_iq_runs(ty: GgmlType) -> bool {
    matches!(down(ty), Some((DownEntry::Iq1s | DownEntry::Iq2xxs, _)))
}

/// Whether the common card leg's relu² step launches (`card_leg::Relu2Leg`: the slot-local
/// `_sel`s of a token's or a batch's slots) run a routed stack of `ty`, in either role:
/// [`card_relu2_runs`]'s types, MXFP4 in the file's blocks, whose `mxfp4_gemv_sel` reads the
/// 32-value activation an up and the squared ReLU's down take ([`down_reads_blocks32`]), and
/// [`relu2_iq_runs`]'s i-quants in the file's blocks.
/// MXFP4 and the i-quants are the leg's alone: [`card_relu2_runs`] stays the rule of the bodies
/// that also read a relu² stack through the 32-value prompt GEMM ([`gemm_reads_blocks32`]), which
/// has no entry for them, so their plans keep refusing them.
#[must_use]
pub const fn relu2_leg_runs(ty: GgmlType) -> bool {
    card_relu2_runs(ty) || matches!(down(ty), Some((DownEntry::Mxfp4, _))) || relu2_iq_runs(ty)
}

/// The `_sel` entry the relu² step launches run a stack of `ty` by, in either role (an up is a
/// down-shaped `_sel` that reads column `s` for slot `s`): [`up`]'s for a type whose down reads
/// the 32-value activation alone, the MXFP4 entry, whose down reads either form, and an
/// i-quant's own down entry ([`relu2_iq_runs`]), which the leg launches over the 32-value form;
/// `None` for a type [`relu2_leg_runs`] does not admit.
#[must_use]
pub const fn relu2_entry(ty: GgmlType) -> Option<DownEntry> {
    if !relu2_leg_runs(ty) {
        return None;
    }
    match down(ty) {
        Some((DownEntry::Mxfp4, _)) => Some(DownEntry::Mxfp4),
        Some((entry @ (DownEntry::Iq1s | DownEntry::Iq2xxs), _)) => Some(entry),
        _ => up(ty),
    }
}

/// Whether the relu² leg's clamped form over the 128-value [`DownAct::Q8Act`] runs a routed stack
/// of `ty`, in either role: the i-quants in the file's blocks, whose raw-block `_sel` over that
/// form (`QuantSelKernels::enqueue_gemv_sel`, an up as a down-shaped `_sel`) runs the step and
/// whose grouped GEMM ([`gemm`]) runs the prompt over the same quantized rows. Beside
/// [`relu2_leg_runs`], whose form is the 32-value one; a type may be in both.
#[must_use]
pub const fn relu2_q8act_runs(ty: GgmlType) -> bool {
    matches!(
        down(ty),
        Some((
            DownEntry::Iq1s
                | DownEntry::Iq1m
                | DownEntry::Iq2xxs
                | DownEntry::Iq2xs
                | DownEntry::Iq2s
                | DownEntry::Iq3xxs
                | DownEntry::Iq3s
                | DownEntry::Iq4xs,
            DownAct::Q8Act
        ))
    )
}

/// The activation form the relu² leg's clamped run reads a layer's `up` and `down` stacks over:
/// the 128-value one where both run it ([`relu2_q8act_runs`]), else the 32-value one where both
/// run that ([`relu2_leg_runs`]); `None` for a layer that has no one form, which the leg refuses.
#[must_use]
pub const fn relu2_clamped_act(up: GgmlType, down: GgmlType) -> Option<DownAct> {
    if relu2_q8act_runs(up) && relu2_q8act_runs(down) {
        Some(DownAct::Q8Act)
    } else if relu2_leg_runs(up) && relu2_leg_runs(down) {
        Some(DownAct::Q8Blocks32)
    } else {
        None
    }
}

/// Whether the relu² leg's clamped run reads a routed stack of `ty` over either form, beside a
/// stack of its own type. A layer's two types run where [`relu2_clamped_act`] names their form.
#[must_use]
pub const fn relu2_clamped_runs(ty: GgmlType) -> bool {
    relu2_clamped_act(ty, ty).is_some()
}

/// The values a [`DownAct::Q8Act`] column holds whole: its super-blocks of 256.
pub const Q8_ACT_UNIT: u64 = 256;

/// Whether the common card leg runs a routed down stack of type `ty` over the 32-value
/// [`DownAct::Q8Blocks32`]: the entries of that form ([`down`]), and MXFP4, whose down reads
/// either form (`mxfp4_gemv_sel` over a `Q8Act` or a `Q8Blocks32`).
#[must_use]
pub const fn down_reads_blocks32(ty: GgmlType) -> bool {
    matches!(
        down(ty),
        Some((DownEntry::Mxfp4, _) | (_, DownAct::Q8Blocks32))
    )
}

/// The activation form a routed down stack of type `ty` whose rows hold `k` values is read
/// over: its entry's [`DownAct::Q8Act`] when `k` fills whole [`Q8_ACT_UNIT`]s, else the 32-value
/// [`DownAct::Q8Blocks32`]. A part of an MXFP4 stack cut to a K off the 256 unit (a
/// tensor-parallel rank's) so reads the 32-value form ([`down_reads_blocks32`]); a type of
/// 256-value blocks has no such K, and a type the leg has no 32-value entry for is refused by
/// the leg by name. Every card leg's buffers and its launch take the form from here.
#[must_use]
pub const fn down_act(ty: GgmlType, k: u64) -> DownAct {
    match down(ty) {
        Some((_, DownAct::Q8Act)) if k.is_multiple_of(Q8_ACT_UNIT) => DownAct::Q8Act,
        _ => DownAct::Q8Blocks32,
    }
}

/// Whether the common card leg launches a routed down stack of type `ty` whose rows hold `k`
/// values: over the form [`down_act`] reads it in. The leg's arms pair each [`DownEntry`] with the
/// form its row names: an entry of the 128-value form alone (the K-quants', every i-quant's) runs
/// only where `k` fills whole [`Q8_ACT_UNIT`]s, MXFP4's over either form, and an entry of the
/// 32-value form whatever `k` its blocks fill; a type the table names no down for runs nowhere.
/// The plan's rule ([`crate::placement::RoutedRule::format`]),
/// [`crate::accepts::leg_down_forms`] and the legs' buffers read this one predicate, so a layer
/// the plan gives card experts is one its leg launches.
#[must_use]
pub const fn down_form_runs(ty: GgmlType, k: u64) -> bool {
    match down(ty) {
        Some((_, act)) => {
            matches!(
                (down_act(ty, k), act),
                (DownAct::Q8Act, DownAct::Q8Act) | (DownAct::Q8Blocks32, DownAct::Q8Blocks32)
            ) || down_reads_blocks32(ty)
        }
        None => false,
    }
}

/// The K unit a card tensor's layout and kernel keep whole, beyond its format block.
/// A routed stack follows the narrowest form its down reads ([`down_act`]): 32 where it reads
/// the 32-value [`DownAct::Q8Blocks32`] ([`down_reads_blocks32`], MXFP4 among them), else the
/// [`Q8_ACT_UNIT`]. A dense site follows its activation: Q8x128 needs 256, Q8x32 and Q8Blocks32
/// need 32, and the f32 rows add nothing to the format's block (MXFP8's planes take any K of
/// whole 32-value blocks). The tensor's role selects the routed down or dense site entry, so
/// NVFP4 needs 32 for routed down and 256 for a dense site. A tensor-parallel part keeps this
/// unit whole ([`crate::placement::tp::card_blocks`]).
#[must_use]
pub const fn card_k_unit(ty: GgmlType, role: Role) -> u64 {
    match role {
        Role::RoutedExperts if down_reads_blocks32(ty) => 32,
        Role::RoutedExperts if down(ty).is_some() => Q8_ACT_UNIT,
        Role::RoutedExperts => 1,
        _ => match dense(ty) {
            Some(entry) => match entry.reads() {
                SiteAct::Q8x128 => Q8_ACT_UNIT,
                SiteAct::Q8x32 | SiteAct::Q8Blocks32 => 32,
                SiteAct::F32 => 1,
            },
            None => 1,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::placement::CardFormat;

    /// A wide input holds the forms its readers read and no other: a K-quant's
    /// q8_1 blocks of 128, the q8 blocks of 32 of a Q8_0 or Q5_0 site and of an
    /// NVFP4 site (its GEMM's, not its gemv's q8_1 rows), nothing for the
    /// sites of the f32 rows (MXFP8, BF16, F32), each form once however many
    /// readers share it.
    #[test]
    fn a_wide_input_holds_the_forms_its_readers_read() {
        let (cols, k) = (3, 2560);
        let (q128, q32) = (q8_act_bytes(cols, k), gemm_act32_bytes(cols, k));
        assert_eq!(q32, cols * 2560 * 5 / 4);
        let bytes = |tys: &[GgmlType]| wide_act_bytes(tys.iter().copied(), cols, k);
        assert_eq!(bytes(&[GgmlType::MXFP8, GgmlType::BF16, GgmlType::F32]), 0);
        assert_eq!(bytes(&[GgmlType::NVFP4]), q32);
        assert_eq!(bytes(&[GgmlType::Q4_K, GgmlType::Q6_K]), q128);
        assert_eq!(
            bytes(&[GgmlType::Q4_K, GgmlType::Q8_0, GgmlType::Q5_0]),
            q128 + q32
        );
    }

    /// Plane-padding transitions retain their byte counts, and both sizing
    /// contracts share the last representable column and aggregate boundary.
    #[test]
    fn activation_and_leg_bytes_keep_padding_and_overflow_boundaries() {
        for (k, bytes) in [(1024, 3232), (1280, 5320)] {
            assert_eq!(try_q8_act_bytes(1, k), Some(bytes));
            assert_eq!(q8_act_bytes(1, k), bytes);
        }
        for (k, bytes) in [(1024, 1280), (1056, 2312)] {
            assert_eq!(try_q8_blocks32_bytes(1, k), Some(bytes));
            assert_eq!(q8_blocks32_bytes(1, k), bytes);
        }
        let q8 = DownForms::of(DownAct::Q8Act);
        let b32 = DownForms::of(DownAct::Q8Blocks32);
        for (forms, bytes) in [
            (DownForms::NONE, 4136),
            (q8, 6224),
            (b32, 5224),
            (q8.with(DownAct::Q8Blocks32), 7312),
        ] {
            assert_eq!(try_leg_bytes(1, 1, 256, 256, forms), Some(bytes));
            assert_eq!(leg_bytes(1, 1, 256, 256, forms), bytes);
        }
        assert_eq!(try_leg_bytes(1, 1, 64, 24, DownForms::NONE), Some(352));
        let act_cols = u64::MAX / 2088;
        assert_eq!(try_q8_act_bytes(act_cols, 256), Some(act_cols * 2088));
        assert_eq!(q8_act_bytes(act_cols, 256), act_cols * 2088);
        assert_eq!(try_q8_act_bytes(act_cols + 1, 256), None);
        let block_cols = u64::MAX / 1088;
        assert_eq!(
            try_q8_blocks32_bytes(block_cols, 256),
            Some(block_cols * 1088)
        );
        assert_eq!(q8_blocks32_bytes(block_cols, 256), block_cols * 1088);
        assert_eq!(try_q8_blocks32_bytes(block_cols + 1, 256), None);
        let cap = u64::MAX / 6224;
        assert_eq!(try_leg_bytes(cap, 1, 256, 256, q8), Some(cap * 6224));
        assert_eq!(leg_bytes(cap, 1, 256, 256, q8), cap * 6224);
        assert_eq!(try_leg_bytes(cap + 1, 1, 256, 256, q8), None);
        assert_eq!(try_leg_bytes(1 << 61, 8, 256, 256, q8), None);
    }

    #[test]
    #[should_panic(expected = "leg_bytes: scratch bytes overflow u64")]
    fn infallible_leg_sizing_refuses_overflow() {
        let _ = leg_bytes(1 << 61, 8, 256, 256, DownForms::of(DownAct::Q8Act));
    }

    /// Every `GgmlType` variant in declaration order, then one id the enum
    /// does not name.
    const ALL: [GgmlType; 47] = [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q8_0,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::BF16,
        GgmlType::MXFP4,
        GgmlType::NVFP4,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ3_XXS,
        GgmlType::IQ1_S,
        GgmlType::IQ4_NL,
        GgmlType::IQ3_S,
        GgmlType::IQ2_S,
        GgmlType::IQ4_XS,
        GgmlType::I8,
        GgmlType::I16,
        GgmlType::I32,
        GgmlType::I64,
        GgmlType::F64,
        GgmlType::IQ1_M,
        GgmlType::TQ1_0,
        GgmlType::TQ2_0,
        GgmlType::Q2_0,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q1_0,
        GgmlType::Q8_1,
        GgmlType::Q8_K,
        GgmlType::F8E4M3_ROWS,
        GgmlType::MXFP8,
        GgmlType::NVFP4_ROWS,
        GgmlType::FP8_B128,
        GgmlType::MLX_A4,
        GgmlType::MLX_A8,
        GgmlType::MLX_A4H,
        GgmlType::MLX_A8H,
        GgmlType::F8E4M3,
        GgmlType::MXFP4_ROWS,
        GgmlType::MXFP6,
        GgmlType::Unknown(99),
    ];

    /// A variant's place in [`ALL`]. Exhaustive: a type added to `GgmlType`
    /// does not compile here until it is placed.
    const fn place(ty: GgmlType) -> usize {
        match ty {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q5_0 => 2,
            GgmlType::Q5_1 => 3,
            GgmlType::Q8_0 => 4,
            GgmlType::Q2_K => 5,
            GgmlType::Q3_K => 6,
            GgmlType::Q4_K => 7,
            GgmlType::Q5_K => 8,
            GgmlType::Q6_K => 9,
            GgmlType::BF16 => 10,
            GgmlType::MXFP4 => 11,
            GgmlType::NVFP4 => 12,
            GgmlType::IQ2_XXS => 13,
            GgmlType::IQ2_XS => 14,
            GgmlType::IQ3_XXS => 15,
            GgmlType::IQ1_S => 16,
            GgmlType::IQ4_NL => 17,
            GgmlType::IQ3_S => 18,
            GgmlType::IQ2_S => 19,
            GgmlType::IQ4_XS => 20,
            GgmlType::I8 => 21,
            GgmlType::I16 => 22,
            GgmlType::I32 => 23,
            GgmlType::I64 => 24,
            GgmlType::F64 => 25,
            GgmlType::IQ1_M => 26,
            GgmlType::TQ1_0 => 27,
            GgmlType::TQ2_0 => 28,
            GgmlType::Q2_0 => 29,
            GgmlType::Q4_0 => 30,
            GgmlType::Q4_1 => 31,
            GgmlType::Q1_0 => 32,
            GgmlType::Q8_1 => 33,
            GgmlType::Q8_K => 34,
            GgmlType::F8E4M3_ROWS => 35,
            GgmlType::MXFP8 => 36,
            GgmlType::NVFP4_ROWS => 37,
            GgmlType::FP8_B128 => 38,
            GgmlType::MLX_A4 => 39,
            GgmlType::MLX_A8 => 40,
            GgmlType::MLX_A4H => 41,
            GgmlType::MLX_A8H => 42,
            GgmlType::F8E4M3 => 43,
            GgmlType::MXFP4_ROWS => 44,
            GgmlType::MXFP6 => 45,
            GgmlType::Unknown(_) => 46,
        }
    }

    /// The `(type, row)` pairs an operation admits over [`ALL`].
    fn rows<T>(op: fn(GgmlType) -> Option<T>) -> Vec<(GgmlType, T)> {
        ALL.iter()
            .filter_map(|&ty| op(ty).map(|row| (ty, row)))
            .collect()
    }

    /// Whether each operation has a row for `ty`, by the operation's name.
    fn has_row_in(ty: GgmlType) -> [(&'static str, bool); 7] {
        [
            ("gate_up", gate_up(ty).is_some()),
            ("down", down(ty).is_some()),
            ("up", up(ty).is_some()),
            ("gemm", gemm(ty).is_some()),
            ("dense", dense(ty).is_some()),
            ("head", head(ty).is_some()),
            ("embed", embed(ty).is_some()),
        ]
    }

    /// The pin tests list their pairs in [`ALL`]'s order, so the list has to
    /// be every variant, each once.
    #[test]
    fn the_type_list_is_every_variant() {
        for (i, ty) in ALL.iter().enumerate() {
            assert_eq!(place(*ty), i, "{ty:?} is not at its place in ALL");
        }
    }

    // PIN(2026-10-12): the gate·up, down and activation-form pairs and the leg's
    // run sets gain IQ3_S (`iq3_s_gate_up_sel`, `iq3_s_gemv_sel`); every other
    // pair is unchanged.
    // PIN(2026-10-19): the gate·up, down, activation-form and up pairs gain
    // NVFP4 (`nvfp4_gate_up_sel`, `nvfp4_gemv_sel32` over its planes); the
    // file-block run sets (`card_runs` and its parts) are unchanged.
    // PIN(2026-10-23): the gate·up, down, activation-form pairs and the
    // file-block run sets gain IQ2_XXS (`iq2_xxs_gate_up_sel` through the
    // block's shared table, `iq2_xxs_gemv_sel` as its down); every other pair
    // is unchanged.
    // PIN(2026-10-23): the gate·up, down, activation-form and up pairs, the
    // planes run set and the planes layout gain NVFP4_ROWS, which takes
    // NVFP4's routed card columns (a folder's routed stack loads as NVFP4
    // planes); every other pair is unchanged.
    // PIN(2026-10-25): the gate·up, down, activation-form pairs and the
    // file-block run sets gain IQ2_S, IQ1_S and IQ1_M (`iq2_s_gate_up_sel`,
    // `iq1_s_gate_up_sel`, `iq1_m_gate_up_sel` through the block's shared
    // table, and their `_gemv_sel` downs); IQ2_XS also takes the file-block
    // layout and a routed column. Every other pair is unchanged.
    // PIN(2026-11-23): the gate·up, down, activation-form and up pairs gain
    // MXFP8 (`mxfp8_gate_up_sel`, `mxfp8_gemv_sel32` over its two planes, the
    // Inkling 2 checkpoint's coda experts); its routed column and the run sets
    // stay empty, so only the Inkling 2 body's plan arm places it.
    // PIN(2026-12-18): the gate·up, down, activation-form pairs, the routed
    // K unit of 32, the relu² step leg, `card_runs` and its gate·up and down
    // sets and the file-block layout gain MXFP4_ROWS (the OCP MXFP4 planes of
    // a checkpoint folder, held in place), which takes MXFP4's card columns
    // whole (`card!(- - Mxfp4 (Mxfp4, Q8Act) - - - -)`): the card reads the
    // MXFP4 blocks the part source makes of the folder's planes
    // (`modelopt::mxfp4_append`), so every column of its row is MXFP4's. Every
    // other pair is unchanged. Each pin test failed first on the list without it.
    // PIN(2026-12-24): the down and activation-form pairs and the leg's down run set gain
    // Q3_K (`q3k_down_sel`, a column a slot over the q8_1 blocks of 128 the K-quant downs
    // read); it has no gate·up row, so `card_runs` is unchanged, as is every other pair.
    // Each pin test failed first on the list without it.
    // PIN(2026-12-31): the gate·up, down, activation-form and GEMM pairs, the file-block run sets
    // and the file-block layout gain Q1_0 (`q1_0_gate_up_sel`, `q1_0_gemv_sel`, `gemm_q1_0`: two of
    // its 128-value blocks a super-block, over the q8_1 blocks of 128 its kin read), and the
    // gate·up pairs and the leg's gate·up set gain Q2_K (`q2_k_gate_up_sel`), Q3_K
    // (`q3k_gate_up_sel`) and Q2_0 (`q2_0_gate_up_sel` over the q8_1 blocks of 128 every gate·up
    // reads; its down and its prompt GEMM keep the 32-value form); every other pair is unchanged.
    // Each pin test failed first on the list without it.
    #[test]
    fn gate_up_admits_exactly_the_pinned_pairs() {
        assert_eq!(
            rows(gate_up),
            [
                (GgmlType::Q8_0, GateUpEntry::Q8_0),
                (GgmlType::Q2_K, GateUpEntry::Q2k),
                (GgmlType::Q3_K, GateUpEntry::Q3k),
                (GgmlType::Q4_K, GateUpEntry::Q4k),
                (GgmlType::Q5_K, GateUpEntry::Q5k),
                (GgmlType::Q6_K, GateUpEntry::Q6k),
                (GgmlType::MXFP4, GateUpEntry::Mxfp4),
                (GgmlType::NVFP4, GateUpEntry::Nvfp4),
                (GgmlType::IQ2_XXS, GateUpEntry::Iq2xxs),
                (GgmlType::IQ2_XS, GateUpEntry::Iq2xs),
                (GgmlType::IQ3_XXS, GateUpEntry::Iq3xxs),
                (GgmlType::IQ1_S, GateUpEntry::Iq1s),
                (GgmlType::IQ3_S, GateUpEntry::Iq3s),
                (GgmlType::IQ2_S, GateUpEntry::Iq2s),
                (GgmlType::IQ4_XS, GateUpEntry::Iq4xs),
                (GgmlType::IQ1_M, GateUpEntry::Iq1m),
                (GgmlType::Q2_0, GateUpEntry::Q2_0),
                (GgmlType::Q1_0, GateUpEntry::Q1_0),
                (GgmlType::MXFP8, GateUpEntry::Mxfp8),
                (GgmlType::NVFP4_ROWS, GateUpEntry::Nvfp4),
                (GgmlType::MXFP4_ROWS, GateUpEntry::Mxfp4),
            ]
        );
    }

    // PIN(2026-12-31): Q2_K joined (`q2_k_gemv_sel` over the file's blocks); every other pair is
    // unchanged.
    #[test]
    fn down_admits_exactly_the_pinned_pairs() {
        let entries: Vec<_> = ALL
            .iter()
            .filter_map(|&ty| down(ty).map(|(entry, _)| (ty, entry)))
            .collect();
        assert_eq!(
            entries,
            [
                (GgmlType::Q5_0, DownEntry::Q5_0),
                (GgmlType::Q5_1, DownEntry::Q5_1),
                (GgmlType::Q8_0, DownEntry::Q8_0),
                (GgmlType::Q2_K, DownEntry::Q2k),
                (GgmlType::Q3_K, DownEntry::Q3k),
                (GgmlType::Q4_K, DownEntry::Q4k),
                (GgmlType::Q5_K, DownEntry::Q5k),
                (GgmlType::Q6_K, DownEntry::Q6k),
                (GgmlType::MXFP4, DownEntry::Mxfp4),
                (GgmlType::NVFP4, DownEntry::Nvfp4),
                (GgmlType::IQ2_XXS, DownEntry::Iq2xxs),
                (GgmlType::IQ2_XS, DownEntry::Iq2xs),
                (GgmlType::IQ3_XXS, DownEntry::Iq3xxs),
                (GgmlType::IQ1_S, DownEntry::Iq1s),
                (GgmlType::IQ4_NL, DownEntry::Iq4nl),
                (GgmlType::IQ3_S, DownEntry::Iq3s),
                (GgmlType::IQ2_S, DownEntry::Iq2s),
                (GgmlType::IQ4_XS, DownEntry::Iq4xs),
                (GgmlType::IQ1_M, DownEntry::Iq1m),
                (GgmlType::Q2_0, DownEntry::Q2_0),
                (GgmlType::Q1_0, DownEntry::Q1_0),
                (GgmlType::MXFP8, DownEntry::Mxfp8),
                (GgmlType::NVFP4_ROWS, DownEntry::Nvfp4),
                (GgmlType::MXFP4_ROWS, DownEntry::Mxfp4),
            ]
        );
    }

    /// The K-quant (Q3_K among them), MXFP4 and i-quant (IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S,
    /// IQ2_S, IQ4_XS, IQ1_M) downs and Q1_0's read the 128-value `Q8Act`; every other down reads the 32-value
    /// `Q8Blocks32`.
    #[test]
    fn down_reads_the_activation_form_of_its_entry() {
        let forms: Vec<_> = ALL
            .iter()
            .filter_map(|&ty| down(ty).map(|(_, act)| (ty, act)))
            .collect();
        assert_eq!(
            forms,
            [
                (GgmlType::Q5_0, DownAct::Q8Blocks32),
                (GgmlType::Q5_1, DownAct::Q8Blocks32),
                (GgmlType::Q8_0, DownAct::Q8Blocks32),
                (GgmlType::Q2_K, DownAct::Q8Act),
                (GgmlType::Q3_K, DownAct::Q8Act),
                (GgmlType::Q4_K, DownAct::Q8Act),
                (GgmlType::Q5_K, DownAct::Q8Act),
                (GgmlType::Q6_K, DownAct::Q8Act),
                (GgmlType::MXFP4, DownAct::Q8Act),
                (GgmlType::NVFP4, DownAct::Q8Blocks32),
                (GgmlType::IQ2_XXS, DownAct::Q8Act),
                (GgmlType::IQ2_XS, DownAct::Q8Act),
                (GgmlType::IQ3_XXS, DownAct::Q8Act),
                (GgmlType::IQ1_S, DownAct::Q8Act),
                (GgmlType::IQ4_NL, DownAct::Q8Blocks32),
                (GgmlType::IQ3_S, DownAct::Q8Act),
                (GgmlType::IQ2_S, DownAct::Q8Act),
                (GgmlType::IQ4_XS, DownAct::Q8Act),
                (GgmlType::IQ1_M, DownAct::Q8Act),
                (GgmlType::Q2_0, DownAct::Q8Blocks32),
                (GgmlType::Q1_0, DownAct::Q8Act),
                (GgmlType::MXFP8, DownAct::Q8Blocks32),
                (GgmlType::NVFP4_ROWS, DownAct::Q8Blocks32),
                (GgmlType::MXFP4_ROWS, DownAct::Q8Act),
            ]
        );
    }

    /// A routed down is read over its entry's form at a K of whole 256-value super-blocks and
    /// over the 32-value form at any other K; the routed K unit is 32 for the types whose down
    /// reads that form, MXFP4 among them, and 256 for the others. A rank's part of 2,304
    /// (576 at four ranks, 1,152 at two) is such a K.
    #[test]
    fn a_down_off_the_super_block_reads_the_32_value_form() {
        for k in [2304, 1280] {
            assert_eq!(down_act(GgmlType::MXFP4, k), DownAct::Q8Act, "{k}");
        }
        for k in [576, 1152, 32] {
            assert_eq!(down_act(GgmlType::MXFP4, k), DownAct::Q8Blocks32, "{k}");
        }
        assert_eq!(down_act(GgmlType::NVFP4, 2304), DownAct::Q8Blocks32);
        assert_eq!(down_act(GgmlType::Q4_K, 2304), DownAct::Q8Act);
        let routed: Vec<_> = ALL
            .iter()
            .filter(|&&ty| down(ty).is_some())
            .map(|&ty| (ty, card_k_unit(ty, Role::RoutedExperts)))
            .filter(|&(_, unit)| unit == 32)
            .map(|(ty, _)| ty)
            .collect();
        assert_eq!(
            routed,
            [
                GgmlType::Q5_0,
                GgmlType::Q5_1,
                GgmlType::Q8_0,
                GgmlType::MXFP4,
                GgmlType::NVFP4,
                GgmlType::IQ4_NL,
                GgmlType::Q2_0,
                GgmlType::MXFP8,
                GgmlType::NVFP4_ROWS,
                GgmlType::MXFP4_ROWS,
            ]
        );
        assert_eq!(
            card_k_unit(GgmlType::Q4_K, Role::RoutedExperts),
            Q8_ACT_UNIT
        );
        assert_eq!(card_k_unit(GgmlType::MXFP8, Role::DenseFfn), 1);
    }

    /// An ungated up runs the down entries of the 32-value form, and no other:
    /// the same entry as the type's down, never one of the `Q8Act` entries.
    #[test]
    fn up_is_the_32_value_down_entry() {
        assert_eq!(
            rows(up),
            [
                (GgmlType::Q5_0, DownEntry::Q5_0),
                (GgmlType::Q5_1, DownEntry::Q5_1),
                (GgmlType::Q8_0, DownEntry::Q8_0),
                (GgmlType::NVFP4, DownEntry::Nvfp4),
                (GgmlType::IQ4_NL, DownEntry::Iq4nl),
                (GgmlType::Q2_0, DownEntry::Q2_0),
                (GgmlType::MXFP8, DownEntry::Mxfp8),
                (GgmlType::NVFP4_ROWS, DownEntry::Nvfp4),
            ]
        );
        for ty in ALL {
            assert_eq!(
                up(ty),
                down(ty).and_then(|(e, act)| (act == DownAct::Q8Blocks32).then_some(e)),
                "{ty:?}"
            );
        }
        let runs: Vec<GgmlType> = ALL.into_iter().filter(|&ty| card_sel32_runs(ty)).collect();
        assert_eq!(
            runs,
            [
                GgmlType::Q5_0,
                GgmlType::Q5_1,
                GgmlType::Q8_0,
                GgmlType::IQ4_NL
            ]
        );
        // Every type but Q5_0 is a down in the file's blocks; Q5_0's stack is the packed layout, a
        // down the whole-file bodies' leg also runs (`accepts::resident_down_runs`).
        for ty in runs {
            assert_eq!(card_down_runs(ty), ty != GgmlType::Q5_0, "{ty:?}");
        }
    }

    /// The leg runs NVFP4 and NVFP4_ROWS from their planes and no other type;
    /// no type runs both from the file's blocks and from planes.
    #[test]
    fn card_planes_runs_admits_exactly_nvfp4() {
        let runs: Vec<GgmlType> = ALL.into_iter().filter(|&ty| card_planes_runs(ty)).collect();
        assert_eq!(runs, [GgmlType::NVFP4, GgmlType::NVFP4_ROWS]);
        assert_eq!(
            CardFormat::of(GgmlType::NVFP4),
            Some(CardFormat::Nvfp4Planes)
        );
        assert!(!card_runs(GgmlType::NVFP4) && !card_sel32_runs(GgmlType::NVFP4));
    }

    /// The relu² form runs the four 32-value-block types and, beside them, the two NVFP4 planes
    /// types, and no other: exactly the union of [`card_sel32_runs`] and [`card_planes_runs`],
    /// each of which keeps its own set. Mutant: the rule that reads `card_sel32_runs` alone.
    #[test]
    fn card_relu2_runs_admits_nvfp4_planes() {
        let runs: Vec<GgmlType> = ALL.into_iter().filter(|&ty| card_relu2_runs(ty)).collect();
        assert_eq!(
            runs,
            [
                GgmlType::Q5_0,
                GgmlType::Q5_1,
                GgmlType::Q8_0,
                GgmlType::NVFP4,
                GgmlType::IQ4_NL,
                GgmlType::NVFP4_ROWS
            ]
        );
        for ty in ALL {
            assert_eq!(
                card_relu2_runs(ty),
                card_sel32_runs(ty) || card_planes_runs(ty),
                "{ty:?}"
            );
        }
        let sel32: Vec<GgmlType> = ALL.into_iter().filter(|&ty| card_sel32_runs(ty)).collect();
        assert_eq!(
            sel32,
            [
                GgmlType::Q5_0,
                GgmlType::Q5_1,
                GgmlType::Q8_0,
                GgmlType::IQ4_NL
            ]
        );
    }

    /// The relu² step leg runs [`card_relu2_runs`]'s types, MXFP4, IQ1_S and IQ2_XXS and no
    /// other, each by an entry: MXFP4's and the two i-quants' their own down entries (an up of
    /// [`up`]'s rule would have none: their downs' table form is the 128-value one), every other
    /// type's [`up`]'s; [`card_relu2_runs`] still refuses all three, and the i-quants with no
    /// 32-value entry (IQ2_XS, IQ2_S, IQ1_M, IQ3_XXS, IQ3_S, IQ4_XS) and Q1_0 stay off the leg.
    /// Mutants: `relu2_leg_runs` without the MXFP4 arm or without [`relu2_iq_runs`],
    /// `relu2_entry` reading [`up`] alone, [`relu2_iq_runs`] reading every i-quant down.
    #[test]
    fn the_relu2_step_leg_runs_mxfp4_and_two_iquants_beside_the_relu2_types() {
        let runs: Vec<GgmlType> = ALL.into_iter().filter(|&ty| relu2_leg_runs(ty)).collect();
        assert_eq!(
            runs,
            [
                GgmlType::Q5_0,
                GgmlType::Q5_1,
                GgmlType::Q8_0,
                GgmlType::MXFP4,
                GgmlType::NVFP4,
                GgmlType::IQ2_XXS,
                GgmlType::IQ1_S,
                GgmlType::IQ4_NL,
                GgmlType::NVFP4_ROWS,
                GgmlType::MXFP4_ROWS
            ]
        );
        let iq: Vec<GgmlType> = ALL.into_iter().filter(|&ty| relu2_iq_runs(ty)).collect();
        assert_eq!(iq, [GgmlType::IQ2_XXS, GgmlType::IQ1_S]);
        for ty in [GgmlType::MXFP4, GgmlType::IQ1_S, GgmlType::IQ2_XXS] {
            assert!(!card_relu2_runs(ty), "{ty:?}");
            assert_eq!(up(ty), None, "{ty:?}");
        }
        assert_eq!(relu2_entry(GgmlType::MXFP4), Some(DownEntry::Mxfp4));
        assert_eq!(relu2_entry(GgmlType::IQ1_S), Some(DownEntry::Iq1s));
        assert_eq!(relu2_entry(GgmlType::IQ2_XXS), Some(DownEntry::Iq2xxs));
        for ty in [
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ1_M,
            GgmlType::Q1_0,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
            GgmlType::IQ4_XS,
        ] {
            assert!(card_down_runs(ty) && !relu2_leg_runs(ty), "{ty:?}");
            assert_eq!(relu2_entry(ty), None, "{ty:?}");
        }
        for ty in ALL {
            assert_eq!(relu2_entry(ty).is_some(), relu2_leg_runs(ty), "{ty:?}");
            if card_relu2_runs(ty) {
                assert_eq!(relu2_entry(ty), up(ty), "{ty:?}");
            }
        }
    }

    /// The relu² leg's clamped run reads every i-quant over the 128-value form, each with a grouped
    /// GEMM entry over the same rows for the prompt; a layer runs one form, so an i-quant beside
    /// MXFP4 has none, IQ1_S and IQ2_XXS (in both forms' tables) run beside either, and the
    /// 32-value types keep the form they had. Mutants: [`relu2_clamped_act`] asking one stack alone
    /// (a layer of an i-quant and MXFP4 gets a form); an entry dropped from [`relu2_q8act_runs`].
    #[test]
    fn the_clamped_relu2_leg_reads_a_layer_over_one_form() {
        use GgmlType::{
            IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_XS, MXFP4, Q4_K, Q8_0,
        };
        let wide: Vec<GgmlType> = ALL.into_iter().filter(|&ty| relu2_q8act_runs(ty)).collect();
        let mut want = [IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_XS].to_vec();
        want.sort_by_key(|ty| ALL.iter().position(|a| a == ty));
        assert_eq!(wide, want);
        for &ty in &wide {
            let gemm = gemm(ty).unwrap_or_else(|| panic!("{ty}: no prompt GEMM"));
            assert!(!gemm_reads_blocks32(gemm), "{ty}");
            for &down in &wide {
                assert_eq!(
                    relu2_clamped_act(ty, down),
                    Some(DownAct::Q8Act),
                    "{ty} {down}"
                );
            }
        }
        for (up, down) in [(IQ3_S, MXFP4), (MXFP4, IQ3_S), (Q8_0, IQ2_S), (Q4_K, Q4_K)] {
            assert_eq!(relu2_clamped_act(up, down), None, "{up} {down}");
        }
        for (up, down) in [(MXFP4, MXFP4), (MXFP4, IQ1_S), (IQ2_XXS, Q8_0)] {
            assert_eq!(
                relu2_clamped_act(up, down),
                Some(DownAct::Q8Blocks32),
                "{up} {down}"
            );
        }
        for ty in ALL {
            assert_eq!(
                relu2_clamped_runs(ty),
                relu2_leg_runs(ty) || relu2_q8act_runs(ty),
                "{ty}"
            );
        }
    }

    /// The GEMM entries that read 32-value blocks are the `Gemm32Weight`
    /// ones (the file's Q8_0, Q5_0, Q5_1 and IQ4_NL blocks, NVFP4's planes); the
    /// grouped GEMM's read q8_1 blocks of 128. A type's GEMM form is one fact:
    /// the table's `gemm` row read through this.
    #[test]
    fn gemm_form_is_the_32_value_entries() {
        let blocks32: Vec<_> = ALL
            .iter()
            .filter(|&&ty| gemm(ty).is_some_and(gemm_reads_blocks32))
            .copied()
            .collect();
        assert_eq!(
            blocks32,
            [
                GgmlType::Q5_0,
                GgmlType::Q5_1,
                GgmlType::Q8_0,
                GgmlType::NVFP4,
                GgmlType::IQ4_NL,
                GgmlType::Q2_0,
                GgmlType::MXFP8,
                GgmlType::NVFP4_ROWS
            ]
        );
    }

    // PIN(2026-10-16): the dense pairs gain NVFP4 (`nvfp4_gemv` through
    // `site::kgemv`); every other pair is unchanged.
    // PIN(2026-10-19): and bloomery's own MXFP8 (`mxfp8_gemv` through
    // `site::gemv`); every other pair is unchanged.
    // PIN(2026-10-20): and bloomery's own FP8_B128 (`fp8_b128_gemv` through
    // `site::gemv`); BF16 also uses `bf16_gemv` and `bf16_tile_gemm` over its words.
    // PIN(2026-10-26): IQ4_XS adds the existing selected GEMV as an ordinary site (UTC).
    // PIN(2026-12-24): and MXFP6 (`mxfp6_gemv` through `site::gemv`), bloomery's own type; every
    // other pair is unchanged. FAIL-first: without the pair here the type's row is one too many.
    // PIN(2026-12-31): and Q2_K, Q2_0 and the i-quants beside IQ4_XS, each its raw-block `_sel` over
    // the matrix as one expert (`site::kgemv`); every other pair is unchanged.
    #[test]
    fn dense_admits_exactly_the_pinned_pairs() {
        assert_eq!(
            rows(dense),
            [
                (GgmlType::F32, SiteEntry::F32),
                (GgmlType::Q5_0, SiteEntry::Q5_0),
                (GgmlType::Q8_0, SiteEntry::Q8_0),
                (GgmlType::Q2_K, SiteEntry::Q2k),
                (GgmlType::Q3_K, SiteEntry::Q3k),
                (GgmlType::Q4_K, SiteEntry::Q4k),
                (GgmlType::Q5_K, SiteEntry::Q5k),
                (GgmlType::Q6_K, SiteEntry::Q6k),
                (GgmlType::BF16, SiteEntry::Bf16),
                (GgmlType::NVFP4, SiteEntry::Nvfp4),
                (GgmlType::IQ2_XXS, SiteEntry::Iq2xxs),
                (GgmlType::IQ2_XS, SiteEntry::Iq2xs),
                (GgmlType::IQ3_XXS, SiteEntry::Iq3xxs),
                (GgmlType::IQ1_S, SiteEntry::Iq1s),
                (GgmlType::IQ3_S, SiteEntry::Iq3s),
                (GgmlType::IQ2_S, SiteEntry::Iq2s),
                (GgmlType::IQ4_XS, SiteEntry::Iq4xs),
                (GgmlType::IQ1_M, SiteEntry::Iq1m),
                (GgmlType::Q2_0, SiteEntry::Q2_0),
                (GgmlType::MXFP8, SiteEntry::Mxfp8),
                (GgmlType::FP8_B128, SiteEntry::Fp8B128),
                (GgmlType::MXFP6, SiteEntry::Mxfp6),
            ]
        );
    }

    // PIN(2026-10-20): the GEMM pairs gain NVFP4 (`gemm_nvfp4p` over its
    // planes); every other pair is unchanged.
    // PIN(2026-10-21): and IQ2_XXS (`gemm_iq2xxs`, which `GemmWeight` already
    // decoded and the latent MoE body launches); every other pair is unchanged.
    // PIN(2026-10-22): and Q5_0 (`gemm_q5_0p` over a stack's `pack_q5_0` words,
    // which Raon-1's Q5_0 down stacks' prompt route reads), and IQ3_S
    // (`gemm_iq3s`, over the file's blocks); every other pair is unchanged.
    // PIN(2026-10-23): and NVFP4_ROWS (`gemm_nvfp4p` over NVFP4's planes, the
    // routed card columns it takes); every other pair is unchanged.
    // PIN(2026-10-25): and IQ2_XS, IQ2_S, IQ1_S and IQ1_M (`gemm_iq2xs`,
    // `gemm_iq2s`, `gemm_iq1s`, `gemm_iq1m` over the file's blocks); every
    // other pair is unchanged.
    // PIN(2026-11-23): and MXFP8 (`gemm_mxfp8p` over its two planes, the `_sel`
    // pair's integer rule); every other pair is unchanged.
    // PIN(2026-12-31): and Q2_K (`gemm_q2k` over the file's blocks); every other pair is unchanged.
    #[test]
    fn gemm_admits_exactly_the_pinned_pairs() {
        assert_eq!(
            rows(gemm),
            [
                (GgmlType::Q5_0, GemmEntry::Q5_0),
                (GgmlType::Q5_1, GemmEntry::Q5_1),
                (GgmlType::Q8_0, GemmEntry::Q8_0),
                (GgmlType::Q2_K, GemmEntry::Q2k),
                (GgmlType::Q3_K, GemmEntry::Q3k),
                (GgmlType::Q4_K, GemmEntry::Q4k),
                (GgmlType::Q5_K, GemmEntry::Q5k),
                (GgmlType::Q6_K, GemmEntry::Q6k),
                (GgmlType::NVFP4, GemmEntry::Nvfp4),
                (GgmlType::IQ2_XXS, GemmEntry::Iq2xxs),
                (GgmlType::IQ2_XS, GemmEntry::Iq2xs),
                (GgmlType::IQ3_XXS, GemmEntry::Iq3xxs),
                (GgmlType::IQ1_S, GemmEntry::Iq1s),
                (GgmlType::IQ4_NL, GemmEntry::Iq4nl),
                (GgmlType::IQ3_S, GemmEntry::Iq3s),
                (GgmlType::IQ2_S, GemmEntry::Iq2s),
                (GgmlType::IQ4_XS, GemmEntry::Iq4xs),
                (GgmlType::IQ1_M, GemmEntry::Iq1m),
                (GgmlType::Q2_0, GemmEntry::Q2_0),
                (GgmlType::Q1_0, GemmEntry::Q1_0),
                (GgmlType::MXFP8, GemmEntry::Mxfp8),
                (GgmlType::NVFP4_ROWS, GemmEntry::Nvfp4),
            ]
        );
    }

    /// A dense entry is named by one type's row, so its file type is that
    /// row's type.
    #[test]
    fn a_dense_entry_names_the_type_of_its_row() {
        for (ty, entry) in rows(dense) {
            assert_eq!(entry.ty(), ty, "{entry:?}");
        }
    }

    // PIN(2026-10-20): the head and embedding pairs gain BF16 (`bf16_gemv`
    // over the head's words, `embed_rows_bf16`); every other pair is unchanged.
    // PIN(2026-10-25): the head gains Q5_K (the `_sel` Q5_K gemv over the matrix
    // as one expert, one row); every other pair is unchanged.
    // PIN(2026-10-28): the head gains NVFP4 (`site::kgemv`, or the one-expert `_sel32` gemv at a
    // width of no super-block, over the matrix's planes and the tensor's scale); every other pair
    // is unchanged. FAIL-first: the type's row with no head entry leaves the list one pair short.
    // PIN(2026-12-31): the head gains Q3_K (`Gpu::enqueue_gemv_q3k`) and IQ3_S and IQ4_XS (their
    // `_sel` over the matrix as one expert, as Q5_K's); every other pair is unchanged.
    #[test]
    fn head_admits_exactly_the_pinned_pairs() {
        assert_eq!(
            rows(head),
            [
                (GgmlType::Q8_0, HeadEntry::Q8_0),
                (GgmlType::Q3_K, HeadEntry::Q3k),
                (GgmlType::Q4_K, HeadEntry::Q4k),
                (GgmlType::Q5_K, HeadEntry::Q5k),
                (GgmlType::Q6_K, HeadEntry::Q6k),
                (GgmlType::BF16, HeadEntry::Bf16),
                (GgmlType::NVFP4, HeadEntry::Nvfp4),
                (GgmlType::IQ3_S, HeadEntry::Iq3s),
                (GgmlType::IQ4_XS, HeadEntry::Iq4xs),
            ]
        );
    }

    // PIN(2026-12-04): IQ4_NL joined `EmbedEntry` (`embed_rows_iq4nl`, 8 × 18 B
    // blocks per 256 values) so unsloth GGUFs with IQ4_NL `token_embd` load on card.
    // PIN(2026-12-19): NVFP4 joined `EmbedEntry` (`embed_rows_nvfp4` over the resident planes
    // and the tensor's scale, bit for bit `scale · dequant_row`) so an NVFP4 `token_embd`
    // (Muse Glimmer's 756 MB table) loads on card; every other pair is unchanged.
    // PIN(2026-12-31): IQ1_M, IQ2_S and IQ3_S joined (`embed_rows_iq1m`, `embed_rows_iq2s`,
    // `embed_rows_iq3s` over the file's blocks); every other pair is unchanged.
    #[test]
    fn embed_admits_exactly_the_pinned_pairs() {
        assert_eq!(
            rows(embed),
            [
                (GgmlType::Q8_0, EmbedEntry::Q8_0),
                (GgmlType::Q3_K, EmbedEntry::Q3k),
                (GgmlType::Q4_K, EmbedEntry::Q4k),
                (GgmlType::Q5_K, EmbedEntry::Q5k),
                (GgmlType::Q6_K, EmbedEntry::Q6k),
                (GgmlType::BF16, EmbedEntry::Bf16),
                (GgmlType::NVFP4, EmbedEntry::Nvfp4),
                (GgmlType::IQ4_NL, EmbedEntry::Iq4nl),
                (GgmlType::IQ3_S, EmbedEntry::Iq3s),
                (GgmlType::IQ2_S, EmbedEntry::Iq2s),
                (GgmlType::IQ4_XS, EmbedEntry::Iq4xs),
                (GgmlType::IQ1_M, EmbedEntry::Iq1m),
            ]
        );
    }

    /// The layout of each file type and its default routed layout: Q5_K,
    /// MXFP8, IQ4_XS, Q2_0, IQ3_XXS and IQ3_S require a program-specific
    /// routed rule, and no routed entry reads MXFP6.
    // PIN(2026-10-23): NVFP4_ROWS loads as NVFP4's planes (its routed card
    // columns); every other pair is unchanged.
    // PIN(2026-10-25): IQ2_XS, IQ1_S, IQ2_S and IQ1_M load as the file's
    // blocks, as IQ2_XXS does; every other pair is unchanged.
    // PIN(2026-10-26): ordinary IQ4_XS matrices retain their file blocks (UTC).
    // PIN(2026-12-04): ordinary IQ4_NL matrices retain their file blocks (`embed_rows_iq4nl`).
    // PIN(2026-12-24): MXFP6 loads as its own planes and is no routed stack's layout; every other
    // pair is unchanged. FAIL-first: without the pair here the type's row is one too many.
    // PIN(2026-12-31): Q2_K, Q2_0, IQ3_XXS and IQ3_S matrices keep their file blocks, which their
    // `_sel` entries read for a dense site; a routed stack of one still needs a program's rule, but
    // Q2_K's, whose routed column is the file's blocks as its K-quant kin's are.
    #[test]
    fn the_card_layouts_are_the_pinned_pairs() {
        assert_eq!(
            rows(CardFormat::of),
            [
                (GgmlType::F32, CardFormat::F32),
                (GgmlType::F16, CardFormat::Bf16AsF32),
                (GgmlType::Q5_0, CardFormat::Q5_0),
                (GgmlType::Q5_1, CardFormat::Q5_1),
                (GgmlType::Q8_0, CardFormat::Q8_0Planes),
                (GgmlType::Q2_K, CardFormat::KQuant),
                (GgmlType::Q3_K, CardFormat::KQuant),
                (GgmlType::Q4_K, CardFormat::KQuant),
                (GgmlType::Q5_K, CardFormat::KQuant),
                (GgmlType::Q6_K, CardFormat::KQuant),
                (GgmlType::BF16, CardFormat::Bf16AsF32),
                (GgmlType::NVFP4, CardFormat::Nvfp4Planes),
                (GgmlType::IQ2_XXS, CardFormat::KQuant),
                (GgmlType::IQ2_XS, CardFormat::KQuant),
                (GgmlType::IQ3_XXS, CardFormat::KQuant),
                (GgmlType::IQ1_S, CardFormat::KQuant),
                (GgmlType::IQ4_NL, CardFormat::KQuant),
                (GgmlType::IQ3_S, CardFormat::KQuant),
                (GgmlType::IQ2_S, CardFormat::KQuant),
                (GgmlType::IQ4_XS, CardFormat::KQuant),
                (GgmlType::IQ1_M, CardFormat::KQuant),
                (GgmlType::Q2_0, CardFormat::KQuant),
                (GgmlType::Q1_0, CardFormat::KQuant),
                (GgmlType::MXFP8, CardFormat::Mxfp8Planes),
                (GgmlType::NVFP4_ROWS, CardFormat::Nvfp4Planes),
                (GgmlType::FP8_B128, CardFormat::Fp8B128Planes),
                (GgmlType::MXFP6, CardFormat::Mxfp6Planes),
            ]
        );
        for ty in ALL {
            let routed = CardFormat::of(ty).filter(|_| {
                !matches!(
                    ty,
                    GgmlType::Q5_K
                        | GgmlType::MXFP8
                        | GgmlType::MXFP6
                        | GgmlType::IQ4_XS
                        | GgmlType::IQ4_NL
                        | GgmlType::Q2_0
                        | GgmlType::IQ3_XXS
                        | GgmlType::IQ3_S
                )
            });
            assert_eq!(CardFormat::of_routed(ty), routed, "{ty:?}");
        }
    }

    /// The types each layout holds: the types it is the load layout of, the
    /// K-quants as decoded f32, bf16 as raw words, and in the file's blocks
    /// every type a routed entry reads in them.
    #[test]
    fn each_layout_holds_exactly_the_pinned_types() {
        let held = |f: CardFormat| -> Vec<GgmlType> {
            ALL.into_iter().filter(|&ty| f.holds(ty)).collect()
        };
        assert_eq!(
            held(CardFormat::KQuant),
            [
                GgmlType::Q5_1,
                GgmlType::Q8_0,
                GgmlType::Q2_K,
                GgmlType::Q3_K,
                GgmlType::Q4_K,
                GgmlType::Q5_K,
                GgmlType::Q6_K,
                GgmlType::MXFP4,
                GgmlType::IQ2_XXS,
                GgmlType::IQ2_XS,
                GgmlType::IQ3_XXS,
                GgmlType::IQ1_S,
                GgmlType::IQ4_NL,
                GgmlType::IQ3_S,
                GgmlType::IQ2_S,
                GgmlType::IQ4_XS,
                GgmlType::IQ1_M,
                GgmlType::Q2_0,
                GgmlType::Q1_0,
                GgmlType::MXFP4_ROWS,
            ]
        );
        // PIN(2026-10-25): and the four i-quants whose layout is now the file's
        // blocks; PIN(2026-11-14): and Q2_0, a down read in the file's blocks.
        // PIN(2026-12-05): and IQ4_NL, whose matrices keep their file blocks since
        // 942b71302 (Qwen4's unsloth files; `embed_rows_iq4nl`).
        // PIN(2026-12-25): and Q8_0, the type published looped files store their damp gates in,
        // which `card_format_of_role` decodes. Derivation: the gate is one row a layer the damp
        // entry reads as f32, whatever the file's type. FAIL-first: without Q8_0 here the held
        // list is one too many.
        // PIN(2026-12-31): and Q2_K, Q2_0, IQ3_XXS and IQ3_S, whose own layout is the file's blocks.
        assert_eq!(
            held(CardFormat::Bf16AsF32),
            [
                GgmlType::F16,
                GgmlType::Q8_0,
                GgmlType::Q2_K,
                GgmlType::Q3_K,
                GgmlType::Q4_K,
                GgmlType::Q5_K,
                GgmlType::Q6_K,
                GgmlType::BF16,
                GgmlType::IQ2_XXS,
                GgmlType::IQ2_XS,
                GgmlType::IQ3_XXS,
                GgmlType::IQ1_S,
                GgmlType::IQ4_NL,
                GgmlType::IQ3_S,
                GgmlType::IQ2_S,
                GgmlType::IQ4_XS,
                GgmlType::IQ1_M,
                GgmlType::Q2_0,
                GgmlType::Q1_0,
            ]
        );
        // PIN(2026-10-22): independent BF16 heads also occupy MXFP8 planes.
        assert_eq!(
            held(CardFormat::Mxfp8Planes),
            [GgmlType::BF16, GgmlType::MXFP8]
        );
        // PIN(2026-10-23): NVFP4_ROWS's routed stacks load as NVFP4's planes.
        assert_eq!(
            held(CardFormat::Nvfp4Planes),
            [GgmlType::NVFP4, GgmlType::NVFP4_ROWS]
        );
        // `CardFormat::buffer_bytes` counts the planes' scales as `k / 32`, so a width that is not
        // whole 32-value blocks has no planes, whatever the block of the type the file holds.
        // PIN(2026-12-24): was every held type's block a multiple of 32; derivation: f32's block is
        // one value, so the width itself is checked.
        for ty in ALL
            .into_iter()
            .filter(|&ty| CardFormat::Q8_0Planes.holds(ty))
        {
            assert!(
                CardFormat::Q8_0Planes.buffer_bytes(ty, 256, 1).is_some(),
                "{ty}"
            );
            assert_eq!(
                CardFormat::Q8_0Planes.buffer_bytes(ty, 240, 1),
                None,
                "{ty}"
            );
        }
        // PIN(2026-12-05): and q6_K, a hyper-connection matrix requantized to Q8_0 planes at load
        // (`card_format_of_role`; `gguf::requant`); derivation: the planes' blocks are Q8_0's 32
        // values whatever the file type's block (`Q8_0_PLANES_BLOCK`), so a q6_K row of k values
        // holds k bytes of codes and k / 16 bytes of scales.
        // PIN(2026-12-24): and f32, an index pool's projection requantized the same way (a
        // llama.cpp-converted Hy4.1-flash file keeps the two in f32); derivation: the same planes
        // for the same rows, `gguf::card`'s `an_f32_matrix_in_q8_0_planes_counts_whole_blocks`.
        // PIN(2026-12-31): and q4_0, q5_0, q2_0 and iq4_nl, a shared expert's matrix no by-name entry reads at
        // its width (`ModelTensors::card_format`); derivation: a block of each is i8 codes times one f16 scale a
        // whole number of 32-value groups, which the planes hold exactly (`gguf::requant::q8_0_exact`).
        // PIN(2026-12-31): and bf16, the same projections and the per-head latent matrices of a file
        // kept close to its checkpoint (Hy4.1-flash's GSQ-RCO files); derivation: as f32's, a row of k
        // values is k bytes of codes and k / 16 of scales whatever width the file's values have.
        // PIN(2026-12-31): and bf16, a bottleneck matrix of a hyper-connection mix whose load asked for
        // the planes (`Role::HyperBottleneck`); derivation: a bf16 block is one value, so the planes of k
        // values are the f32 row's, k bytes of codes and k / 16 of scales.
        assert_eq!(
            held(CardFormat::Q8_0Planes),
            [
                GgmlType::F32,
                GgmlType::Q5_0,
                GgmlType::Q8_0,
                GgmlType::Q6_K,
                GgmlType::BF16,
                GgmlType::IQ4_NL,
                GgmlType::Q2_0,
                GgmlType::Q4_0,
            ]
        );
        for (f, ty) in [
            (CardFormat::Q5_0, GgmlType::Q5_0),
            (CardFormat::Q5_1, GgmlType::Q5_1),
            (CardFormat::Fp8B128Planes, GgmlType::FP8_B128),
            (CardFormat::Mxfp6Planes, GgmlType::MXFP6),
            (CardFormat::F32, GgmlType::F32),
            (CardFormat::Bf16Raw, GgmlType::BF16),
        ] {
            assert_eq!(held(f), [ty], "{f:?}");
        }
    }
    /// A card entry reads a layout the card loader can build: every type a
    /// row names has a [`CardFormat`] of its own, or is one of the file-block
    /// types a program's routed stack keeps as `KQuant`.
    #[test]
    fn every_row_type_has_a_card_layout() {
        for ty in ALL {
            for (name, has_row) in has_row_in(ty) {
                assert!(
                    !has_row || CardFormat::of(ty).is_some() || CardFormat::KQuant.holds(ty),
                    "{name} has a row for {ty:?}, which no card layout holds"
                );
            }
        }
    }

    /// The common card leg runs exactly the pinned types, each of which has
    /// both rows: the K-quants but Q6_K, MXFP4, Q2_0, Q1_0 and the i-quants.
    // PIN(2026-10-23): IQ2_XXS joins `card_runs` with its gate·up and down
    // entries (the PIN above the gate·up pairs); every other type is unchanged.
    // PIN(2026-10-25): and IQ1_S, IQ2_S and IQ1_M, with theirs.
    // PIN(2026-12-31): and Q2_K, Q3_K, Q2_0 and Q1_0, with theirs.
    #[test]
    fn card_runs_admits_exactly_the_pinned_types() {
        let runs: Vec<GgmlType> = ALL.into_iter().filter(|&ty| card_runs(ty)).collect();
        assert_eq!(
            runs,
            [
                GgmlType::Q2_K,
                GgmlType::Q3_K,
                GgmlType::Q4_K,
                GgmlType::Q5_K,
                GgmlType::MXFP4,
                GgmlType::IQ2_XXS,
                GgmlType::IQ2_XS,
                GgmlType::IQ3_XXS,
                GgmlType::IQ1_S,
                GgmlType::IQ3_S,
                GgmlType::IQ2_S,
                GgmlType::IQ4_XS,
                GgmlType::IQ1_M,
                GgmlType::Q2_0,
                GgmlType::Q1_0,
                GgmlType::MXFP4_ROWS,
            ]
        );
        for ty in runs {
            assert!(gate_up(ty).is_some() && down(ty).is_some(), "{ty:?}");
        }
    }

    /// The leg checks each role by its own rule: the gate·up and down sets
    /// differ (Q5_1, Q8_0, IQ4_NL and Q6_K run only as downs; Q8_0's and Q6_K's
    /// gate·up rows have no arm) and the Q5_0 down row has no arm. A rank's downs are
    /// that same down set.
    // PIN(2026-10-22): Q6_K joined `card_down_runs` (the Q8Act down the leg
    // already launches), so the rank-only extra is empty. It was `[Q6_K]`
    // while the common down set left Q6_K out.
    // PIN(2026-12-24): Q3_K joined the down set alone (`q3k_down_sel`).
    // PIN(2026-12-31): Q2_K joined the down set (`q2_k_gemv_sel`), and Q2_K, Q3_K, Q2_0 and Q1_0 the
    // gate·up set.
    #[test]
    fn the_leg_admits_each_role_by_its_own_rule() {
        let gate_up_runs: Vec<GgmlType> = ALL
            .into_iter()
            .filter(|&ty| card_gate_up_runs(ty))
            .collect();
        let down_runs: Vec<GgmlType> = ALL.into_iter().filter(|&ty| card_down_runs(ty)).collect();
        assert_eq!(
            gate_up_runs,
            [
                GgmlType::Q2_K,
                GgmlType::Q3_K,
                GgmlType::Q4_K,
                GgmlType::Q5_K,
                GgmlType::MXFP4,
                GgmlType::IQ2_XXS,
                GgmlType::IQ2_XS,
                GgmlType::IQ3_XXS,
                GgmlType::IQ1_S,
                GgmlType::IQ3_S,
                GgmlType::IQ2_S,
                GgmlType::IQ4_XS,
                GgmlType::IQ1_M,
                GgmlType::Q2_0,
                GgmlType::Q1_0,
                GgmlType::MXFP4_ROWS
            ]
        );
        assert_eq!(
            down_runs,
            [
                GgmlType::Q5_1,
                GgmlType::Q8_0,
                GgmlType::Q2_K,
                GgmlType::Q3_K,
                GgmlType::Q4_K,
                GgmlType::Q5_K,
                GgmlType::Q6_K,
                GgmlType::MXFP4,
                GgmlType::IQ2_XXS,
                GgmlType::IQ2_XS,
                GgmlType::IQ3_XXS,
                GgmlType::IQ1_S,
                GgmlType::IQ4_NL,
                GgmlType::IQ3_S,
                GgmlType::IQ2_S,
                GgmlType::IQ4_XS,
                GgmlType::IQ1_M,
                GgmlType::Q2_0,
                GgmlType::Q1_0,
                GgmlType::MXFP4_ROWS
            ]
        );
        assert!(gate_up(GgmlType::Q8_0).is_some() && !card_gate_up_runs(GgmlType::Q8_0));
        assert!(down(GgmlType::Q6_K).is_some() && card_down_runs(GgmlType::Q6_K));
        assert!(gate_up(GgmlType::Q6_K).is_some() && !card_gate_up_runs(GgmlType::Q6_K));
        assert!(down(GgmlType::Q5_0).is_some() && !card_down_runs(GgmlType::Q5_0));
    }

    /// A dense site whose q8_1 column is as wide as the widest the engine runs (Kimi K3's lead
    /// layer's Q6_K down, 33,792 values) passes the plan's check, and one a super-block wider is
    /// refused by name with its width. A routed stack and a site of the f32 rows are not the
    /// check's. Mutant: [`Q8_ACT_MAX_K`] left at 24,576, which refuses K3's down.
    #[test]
    fn a_dense_q8_1_column_past_the_activation_cap_is_refused_by_name() {
        let site = |role, ty, k: u64| ModelTensor {
            name: "layer0.down.weight".to_owned(),
            shard: 0,
            layer: Some(0),
            role,
            ty,
            dims: vec![k, 7168],
            file_bytes: 0,
            gathered_rows: None,
        };
        let widest = Q8_ACT_MAX_K as u64;
        assert_eq!(widest, 33_792, "K3's dense down is the widest q8_1 column");
        assert!(check_q8_act_width(&site(Role::DenseFfn, GgmlType::Q6_K, widest)).is_ok());
        let past = site(Role::DenseFfn, GgmlType::Q6_K, widest + 256);
        let err = check_q8_act_width(&past).expect_err("a column past the cap is refused");
        let said = err.to_string();
        for word in ["layer0.down.weight", "q6_K", "34048", "33792"] {
            assert!(said.contains(word), "{word} missing from: {said}");
        }
        // The f32 rows and a routed stack read no q8_1 column the activation holds.
        assert!(check_q8_act_width(&site(Role::DenseFfn, GgmlType::F32, widest + 256)).is_ok());
        assert!(
            check_q8_act_width(&site(Role::RoutedExperts, GgmlType::Q6_K, widest + 256)).is_ok()
        );
    }

    /// An int8 form holds a byte a value and an f32 scale a 256 values, of whole tiles of 128 lines; a slot, the most
    /// values and the most scales of the matrices that take turns in it, which are not always one matrix's.
    ///
    /// Mutants: the scales of the live lines alone; the slot sized by the matrix of most values.
    #[test]
    fn an_int8_form_holds_the_scales_of_whole_tiles() {
        let int8 = TwinForm::Int8;
        assert_eq!(int8.act_bytes(256, 2560), 256 * 2560 + 4 * 256 * 10);
        assert_eq!(int8.act_bytes(200, 2560), 200 * 2560 + 4 * 256 * 10);
        assert_eq!(int8.slot_bytes([(640, 2560)]), 640 * 2560 + 4 * 640 * 10);
        // 1,025 rows of 256 take the scales of 1,152; 257 rows of 1,024, of fewer values, those of 384.
        let slot = [(1025, 256), (257, 1024)];
        assert_eq!(int8.slot_bytes(slot), 257 * 1024 + 4 * 384 * 4);
        assert_eq!(
            int8.slot_bytes([(1025, 256), (256, 1024)]),
            1025 * 256 + 4 * 1152
        );
        assert_eq!(int8.slot_bytes([]), 0);
        let mxfp8 = TwinForm::Mxfp8;
        assert_eq!(
            mxfp8.slot_bytes([(640, 2560)]),
            mxfp8_slot_bytes(640 * 2560)
        );
        assert_eq!(
            mxfp8.act_bytes(200, 2560),
            200 * native_mxfp8_col_bytes(2560)
        );
        // The two counters of an int8 load's blocks, and none of the other form's.
        assert_eq!((int8.once_bytes(), mxfp8.once_bytes()), (8, 0));
    }

    /// A type id the enum does not name has no row in any operation.
    #[test]
    fn an_unnamed_type_has_no_row() {
        for id in [0, 2, 3, 99, u32::MAX] {
            let ty = GgmlType::Unknown(id);
            assert_eq!(gate_up(ty), None, "gate_up({ty:?})");
            assert_eq!(down(ty), None, "down({ty:?})");
            assert_eq!(up(ty), None, "up({ty:?})");
            assert_eq!(gemm(ty), None, "gemm({ty:?})");
            assert_eq!(dense(ty), None, "dense({ty:?})");
            assert_eq!(head(ty), None, "head({ty:?})");
            assert_eq!(embed(ty), None, "embed({ty:?})");
        }
    }
}
