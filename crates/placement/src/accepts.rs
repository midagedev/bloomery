//! What each layer program runs, by site and type: the one owner the plan's
//! rules and the loaders both read, so a plan its rule passes is a plan the
//! load takes. The card kernel table is [`kernels`]; a program's sets here
//! are the entries of it that its dispatch launches. The coverage check
//! (`model::arch::coverage`) names its items through these.

use gguf::GgmlType;
use models::Arch;

use crate::kernels::{
    self, DownAct, DownEntry, EmbedEntry, GateUpEntry, HeadEntry, SiteAct, SiteEntry,
};
use crate::placement::{CardFormat, ExpertPart, LegPair, MixedGateUp, RoutedRule};

/// A layer program: the chain that runs a family's layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Program {
    /// The V4.1 chain (`crates/gpu-deepseek41`: `chain/`, `body.rs`).
    Deepseek41Chain,
    /// The whole-card qwen3moe body (`crates/gpu/src/arch/qwen3moe` `Body`).
    Qwen3moeBody,
    /// The whole-card qwen35moe, qwen35 and llama body
    /// (`crates/gpu/src/arch/qwen3moe` `Body35`): gated-delta-rule and GQA
    /// layers, its sites' types by `crate::site`.
    Qwen35Body,
    /// The glm5next body (`crates/gpu-glm5next`): the routed experts the plan
    /// puts on a card (the common pair) and the rest on the host tier.
    Glm5nextBody,
    /// The qwen4exp body (`crates/gpu/src/arch/qwen3moe` `Body38`): the
    /// routed experts the plan puts on a card (its own gate·up and down
    /// entries) and the rest on the host tier.
    Qwen38Body,
    /// The mimo2 body (`crates/gpu-mimo2`): the routed experts the plan puts
    /// on a card (MXFP4 stacks, the common pair) and the rest on the host
    /// tier.
    Mimo2Body,
    /// The solar2 body (`crates/gpu-solar2`): the routed experts the plan puts
    /// on a card (the common pair) and the rest on the host tier, beside a
    /// shared expert; its KDA and NoPE GQA layers run the common owners.
    Solar2Body,
    /// The minimax-m3 body (`crates/gpu-minimaxm3`): the routed experts the plan
    /// puts on a card (the common pair, or NVFP4 in its planes) and the rest on
    /// the host tier, beside a shared expert; its GQA layers select blocks by an
    /// index key (`attention.indexer.*`) and its experts run `swigluoai`.
    MiniMaxM3Body,
    /// The nemotron_h body (`crates/gpu/src/arch/nemotron_h`): whole-card,
    /// dense, its Mamba-2, NoPE GQA and squared-ReLU layers over the common
    /// kernels; no routed experts.
    NemotronHBody,
    /// The nemotron_h_moe body (`crates/gpu/src/arch/nemotron_h_moe`):
    /// whole-card, the Nano's Mamba-2 and NoPE GQA layers over the shared
    /// hybrid owner (`crates/gpu/src/arch/hybrid.rs`) and the latent MoE layer,
    /// whose routed stacks run [`latent_leg_runs`] and shared expert IQ2_XXS, Q8_0 or NVFP4.
    NemotronHMoeBody,
    /// The EmbeddingGemma encoders (`crates/gpu-gemma-embedding2`): one
    /// pass of a dense trunk on a card, no routed experts.
    GemmaEmbedding2Body,
    /// The Nemotron 3.5 Decision encoder (`crates/gpu-nemotron-decision`): one pass of a dense
    /// trunk on a card, whose readout row the decide seat scores; no routed experts.
    NemotronDecisionBody,
    /// The raon1 body (`crates/gpu/src/arch/raon1` `Body`): whole-card, its
    /// RDA layers over the common KDA mixer, its gated latent layers, Raon_mHC's
    /// streams and SiTU blocks, and routed experts whose gate·up the common card
    /// leg's K-quant entries read and whose down it reads in the file's blocks
    /// or, for a Q5_0 stack, in the packed layout ([`resident_down_runs`]).
    Raon1Body,
    /// The Kimi K3 body (`crates/gpu/src/arch/kimi_k3` `Body`): whole-card, its delta layers over the
    /// common KDA mixer with the full-width output gate, its gated latent layers (raon1's core), the
    /// latent routed block with the biased sigmoid router, and the cross-layer residual mixes
    /// (`attn_res`). Its routed stacks run raon1's card leg: [`LegStacks::of_resident`] reads
    /// both bodies' stacks, so the arms and the plan rule are raon1's.
    KimiK3Body,
    /// The muse-spark body (`crates/gpu/src/arch/musespark` `Body`):
    /// one stage card running every layer, each the one attention-over-latent-MoE
    /// block, its gated experts' id prefix on the card by the common i-quant
    /// gate·up and down `_sel` entries ([`MUSESPARK_LEG`]) and the rest on the
    /// host tier.
    MuseSparkBody,
    /// The head128 sink/SWA body (`crates/gpu-flint`): the one program Flint and
    /// K-EXAONE's `exaone-moe` files run, the file's router shape picking the
    /// one compiled instance (the floor-normalized top-six, or the biased
    /// top-eight) at its load.
    FlintBody,
    /// The mistral-large4 body (`crates/gpu-mistrallarge4`): the routed experts
    /// the plan puts on a card (the common pair) and the rest on the host tier,
    /// beside a shared expert; its MLA layers read the latent cache and the
    /// lightning indexer's keys the description names.
    MistralLarge4Body,
    /// The Hy4-flash body (`crates/gpu-hy4`): one stage card running every layer (the identity
    /// hyper-connections, the gated latent attention over a window ring or the k-pool selector's
    /// list, the engram sites), the routed experts the plan puts on the card (the common pair over
    /// the latent, gate-first clamped) and the rest on the host tier, beside a shared expert.
    Hy4Body,
    /// The ERNIE 5.5 body: described, with no program behind it yet. Its routed experts take the
    /// common pair over the latent, so a plan reads them by the same leg as the other bodies that
    /// run one; the coverage table names no row for it, so every need of its description is one
    /// no program runs.
    Ernie55Body,
    /// The Inkling 2 body (`crates/gpu/src/arch/inkling2` `Body`): whole-card, the visits of the
    /// looped trunk (the rel-bias attention with its per-query sink, the residual short convs, the
    /// cross-layer residual mixes of the normed banks, the looped core's message controllers) and
    /// every routed stack on the common card leg, each fused gate·up stack split at upload into the
    /// halves the leg's gate·up arm reads ([`fused_gate_up_leg`]).
    Inkling2Body,
    /// The Amazon Ergo body (`crates/gpu-ergo`): one stage card running every layer (the head-128
    /// GQA over a 512-key window ring or every key with a per-head q/k norm, the NORM-pair turn on
    /// the windowed layers, the gated residual joins), the relu² routed experts with each expert's
    /// own output norm, the plan's card experts by the common card leg's relu² form
    /// ([`kernels::relu2_leg_runs`]: MXFP4, IQ1_S and IQ2_XXS in the file's blocks among them)
    /// and the rest on the host tier, beside an ungated relu² shared expert with its output
    /// norm.
    ErgoBody,
    /// The Mistral 5 body (`crates/gpu-mistral5`): one stage card running every block (the Gated
    /// DeltaProduct mixers, the multi-query attention over the FP8 indexer's list, the wide
    /// residual's boundaries, the dense and shared blocks in the tanh-clamped square, the router
    /// and the latent projections), the plan's card experts of each `E` block by the common card
    /// leg's relu² form behind the clamped square (MXFP4 over the 32-value activation, the
    /// i-quants in the file's blocks over the 128-value one, [`kernels::relu2_clamped_act`]) and
    /// the rest on the host tier.
    Mistral5Body,
    /// The Muse Glimmer body (`crates/gpu-glimmer`): a dense 30B on one card, whole (the head-128
    /// attention over a 2,048-key window ring on three layers in four and every key, with no
    /// position turn, on the fourth, 32 query heads over 2 key heads with a per-head q/k norm and a
    /// projection-written output gate, the sandwich residual's boundaries, the dense SwiGLU block
    /// by name, the softcapped head). It routes no expert: no card leg, every stack refused by
    /// name.
    GlimmerBody,
    /// The GLM-5.4 body (`crates/gpu-glmloop`): one stage card running every layer, a region of them
    /// twice (the latent attention over the lightning indexer's lists, the second walk's joined with a
    /// window of its own), the routed experts the plan puts on the card (the common pair, the Flint
    /// body's shape) and the rest on the host tier, beside a shared expert.
    GlmLoopBody,
    /// The Ling 3.3 body (`crates/gpu-ling33`): one stage card running every layer, seven of eight a
    /// delta layer over the common KDA mixer (the decay and the gate one full-rank projection each) and
    /// the eighth the gated latent attention over the pools its indexer keeps, the routed experts the
    /// plan puts on the card (the common leg) and the rest on the host tier, beside a shared expert.
    Ling33Body,
    /// The host engine (`crates/model`): no card, every layer, the head and the embedding on the
    /// host stage, the matmuls the fused `qdot` kernels run and the routed stacks resident on
    /// the host. No architecture picks it ([`program_of`]): a start with no card, or one that asks
    /// for the host, checks a file against its rows alone ([`crate::kernels::host_stack`]).
    Host,
}

/// The program that runs `arch`'s layers; `None` when none does.
#[must_use]
pub fn program_of(arch: Arch) -> Option<Program> {
    match arch {
        Arch::Deepseek41 | Arch::Deepseek4 => Some(Program::Deepseek41Chain),
        Arch::Qwen3Moe => Some(Program::Qwen3moeBody),
        Arch::Qwen35Moe | Arch::Qwen35 | Arch::Llama | Arch::Qwen3 => Some(Program::Qwen35Body),
        Arch::Glm5Next => Some(Program::Glm5nextBody),
        Arch::Qwen4Exp => Some(Program::Qwen38Body),
        Arch::MiMo2 => Some(Program::Mimo2Body),
        Arch::MiniMaxM3 => Some(Program::MiniMaxM3Body),
        Arch::Raon1 => Some(Program::Raon1Body),
        Arch::SolarOpen2 => Some(Program::Solar2Body),
        Arch::NemotronH => Some(Program::NemotronHBody),
        Arch::NemotronHMoe => Some(Program::NemotronHMoeBody),
        Arch::GemmaEmbedding | Arch::GemmaEmbedding2 => Some(Program::GemmaEmbedding2Body),
        Arch::Flint | Arch::ExaoneMoe => Some(Program::FlintBody),
        Arch::MuseSpark => Some(Program::MuseSparkBody),
        Arch::MistralLarge4 => Some(Program::MistralLarge4Body),
        Arch::KimiK3 => Some(Program::KimiK3Body),
        Arch::Hy4 => Some(Program::Hy4Body),
        Arch::Ernie55 => Some(Program::Ernie55Body),
        Arch::Inkling2 => Some(Program::Inkling2Body),
        Arch::MuseGlimmer => Some(Program::GlimmerBody),
        // No program runs lfm3 yet: a start that opens its file is refused by the coverage
        // check's one item, never sent down another family's path.
        Arch::Lfm3 => None,
        Arch::NemotronDecision => Some(Program::NemotronDecisionBody),
        Arch::Ergo => Some(Program::ErgoBody),
        Arch::Mistral5 => Some(Program::Mistral5Body),
        Arch::GlmLoop => Some(Program::GlmLoopBody),
        Arch::Ling33 => Some(Program::Ling33Body),
    }
}

impl Program {
    /// The family's word: what a line that speaks of the program names the
    /// family by (a gate's counts and check lines). One owner, so every line
    /// that names the family names it the same way.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Deepseek41Chain => "deepseek41",
            Self::Qwen3moeBody => "qwen3moe",
            Self::Qwen35Body => "qwen35moe",
            Self::Glm5nextBody => "glm5next",
            Self::Qwen38Body => "qwen38",
            Self::Mimo2Body => "mimo2",
            Self::Solar2Body => "solar2",
            Self::MiniMaxM3Body => "minimaxm3",
            Self::NemotronHBody => "nemotron_h",
            Self::NemotronHMoeBody => "nemotron_h_moe",
            Self::GemmaEmbedding2Body => "gemma-embedding2",
            Self::NemotronDecisionBody => "nemotron-decision",
            Self::Raon1Body => "raon1",
            Self::KimiK3Body => "kimi-k3",
            Self::MuseSparkBody => "musespark",
            Self::FlintBody => "flint",
            Self::MistralLarge4Body => "mistrallarge4",
            Self::Hy4Body => "hy4",
            Self::Ernie55Body => "ernie55",
            Self::Inkling2Body => "inkling2",
            Self::ErgoBody => "ergo",
            Self::Mistral5Body => "mistral5",
            Self::GlimmerBody => "glimmer",
            Self::GlmLoopBody => "glm-loop",
            Self::Ling33Body => "ling33",
            Self::Host => "host",
        }
    }
}

/// The card gate·up entry the qwen3moe family's FFN dispatch
/// (`gpu/src/arch/qwen3moe/dispatch.rs`, and the placed side's dispatch arms
/// for the types it keeps) runs a routed stack of `ty` with: the card kernel
/// table's row ([`kernels::gate_up`], the decode `_sel`) when the table names
/// the type's prompt GEMM too ([`kernels::gemm`]), among the entries that
/// dispatch launches: the K-quant family's Q4_K and Q5_K. The table's Q8_0
/// row reads a stack in the file's block stream, its i-quant rows are
/// `iq_sel.rs`'s, its MXFP4 row is `mxfp4_sel.rs`'s and its NVFP4 row
/// `mxfp4_sel.rs`'s; the dispatch launches none of them, so a whole-card load
/// refuses such a stack by name. A placed card leg (`Body`'s and `Body35`'s)
/// runs those types through the common leg ([`qwen35_leg`]).
#[must_use]
pub const fn qwen35_gate_up(ty: GgmlType) -> Option<GateUpEntry> {
    let (Some(entry), Some(_)) = (kernels::gate_up(ty), kernels::gemm(ty)) else {
        return None;
    };
    match entry {
        GateUpEntry::Q4k | GateUpEntry::Q5k => Some(entry),
        GateUpEntry::Q8_0
        | GateUpEntry::Q6k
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
        | GateUpEntry::Mxfp4
        | GateUpEntry::Nvfp4
        | GateUpEntry::Mxfp8 => None,
    }
}

/// The card down entry the qwen3moe family's FFN dispatch runs a routed stack
/// of `ty` with: the table's row ([`kernels::down`]) when it names the type's
/// prompt GEMM too ([`kernels::gemm`]), among the entries the FFN dispatch
/// launches: the downs over `Q8Act`, Q4_K, Q5_K and Q6_K. The downs over
/// `Q8Blocks32` (Q5_0, Q5_1, Q8_0, IQ4_NL, NVFP4) read an activation form the
/// dispatch does not quantize, and it has no launch of the Q3_K one, so a
/// whole-card load refuses such a stack by name; a placed card leg runs the ones the common leg does
/// ([`qwen35_leg`]).
#[must_use]
pub const fn qwen35_down(ty: GgmlType) -> Option<DownEntry> {
    let (Some((entry, _)), Some(_)) = (kernels::down(ty), kernels::gemm(ty)) else {
        return None;
    };
    match entry {
        DownEntry::Q4k | DownEntry::Q5k | DownEntry::Q6k => Some(entry),
        DownEntry::Q3k
        | DownEntry::Q5_0
        | DownEntry::Q5_1
        | DownEntry::Q8_0
        | DownEntry::Iq2xxs
        | DownEntry::Iq2xs
        | DownEntry::Iq2s
        | DownEntry::Iq1s
        | DownEntry::Iq1m
        | DownEntry::Q1_0
        | DownEntry::Iq3xxs
        | DownEntry::Iq3s
        | DownEntry::Q2k
        | DownEntry::Iq4nl
        | DownEntry::Q2_0
        | DownEntry::Iq4xs
        | DownEntry::Mxfp4
        | DownEntry::Nvfp4
        | DownEntry::Mxfp8 => None,
    }
}

/// Whether the placed card leg of the qwen3moe family (`Body` and `Body35`:
/// one arm pair, [`leg_arms`]) runs a routed gate or up stack of `ty` through
/// the common leg (`crate::card_leg`'s `CardLeg`): the common leg's
/// gate·up arms ([`kernels::card_gate_up_runs`], and the Q8_0 and Q6_K arms the
/// leg launches for the stacks no other family's plan reads) of the types whose
/// prompt GEMM the table names ([`kernels::gemm`]). The wide arm reads that
/// GEMM. The i-quants (IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, IQ3_XXS, IQ3_S,
/// IQ4_XS), Q1_0, Q2_K, Q3_K, Q2_0 and Q6_K have one and the leg runs them. MXFP4, which has none,
/// stays on the host by name; NVFP4 is not admitted (no qwen35 file or fixture
/// proves it).
#[must_use]
pub const fn prompt_leg_gate_up(ty: GgmlType) -> bool {
    (kernels::card_gate_up_runs(ty)
        || matches!(
            kernels::gate_up(ty),
            Some(GateUpEntry::Q8_0 | GateUpEntry::Q6k)
        ))
        && kernels::gemm(ty).is_some()
}

/// Whether the qwen3moe family's placed card leg runs a routed down stack of
/// `ty` through the common leg: the common down set
/// ([`kernels::card_down_runs`]: the `Q8Act` downs, Q3_K and Q6_K included, and the
/// 32-value downs) of the types whose prompt GEMM the table names. The
/// 32-value downs (Q5_1, Q8_0, IQ4_NL) read the `Q8Blocks32` form the leg
/// quantizes for them.
#[must_use]
pub const fn prompt_leg_down(ty: GgmlType) -> bool {
    kernels::card_down_runs(ty) && kernels::gemm(ty).is_some()
}

/// How the qwen3moe family's placed card leg runs a layer's routed stacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegSplit {
    /// The family's own dispatch launches ([`qwen35_gate_up`], [`qwen35_down`]):
    /// a Q4_K or Q5_K gate and up with a Q4_K, Q5_K or Q6_K down, the arms
    /// whose launches and graph are the load's reference.
    Dispatch,
    /// The common leg's launches ([`prompt_leg_gate_up`],
    /// [`prompt_leg_down`]): any other layer its arms run.
    Common,
}

/// The leg that runs a layer of routed stacks of types `[gate, up, down]` on
/// the placed card of `Body` or `Body35` (one arm pair), or `None` when none
/// does (the layer is the host tier's). The one classifier the plan's rule,
/// the load's check, the residency stack table and the placed side read.
#[must_use]
pub fn qwen35_leg([gate, up, down]: [GgmlType; 3]) -> Option<LegSplit> {
    if leg_runs(Program::Qwen35Body, [gate, up, down]) != Some(true) {
        return None;
    }
    Some(
        if qwen35_gate_up(gate).is_some() && qwen35_down(down).is_some() {
            LegSplit::Dispatch
        } else {
            LegSplit::Common
        },
    )
}

/// The dense site the qwen3moe body runs a projection of `ty` with: the
/// table's row ([`kernels::dense`]) when that site reads an activation the
/// body's arena carries ([`SiteAct::Q8x128`], [`SiteAct::Q8x32`],
/// [`SiteAct::F32`] — `Form::Q8x128`, `Form::Q8x32`, `Form::F32`). A Q5_0
/// site reads [`SiteAct::Q8Blocks32`], which the arena does not carry, and
/// is `None`. An NVFP4 site reads the q8_1 rows on its gemv and the q8 blocks
/// of 32 on its wide GEMM, and the body's dense dispatch and arena carry no
/// per-arm form choice, so it is `None`. A BF16 site
/// reads the words only a load under `ModelTensors::bf16_words` keeps, which
/// the qwen3moe files do not set, and is `None`. Its legacy shared-expert
/// dispatch does not feed the one-expert `_sel` sites
/// ([`SiteEntry::one_expert_sel`]: the i-quants, Q2_K, Q2_0) either, and no
/// file of the family holds MXFP6. The body's load and the
/// coverage census both read this, so a site the arena cannot feed is
/// refused at load and listed together.
#[must_use]
pub const fn qwen3moe_dense(ty: GgmlType) -> Option<SiteEntry> {
    let Some(entry) = kernels::dense(ty) else {
        return None;
    };
    if let SiteEntry::Nvfp4 | SiteEntry::Bf16 | SiteEntry::Mxfp6 = entry {
        return None;
    }
    if entry.one_expert_sel() {
        return None;
    }
    match entry.reads() {
        SiteAct::Q8x128 | SiteAct::Q8x32 | SiteAct::F32 => Some(entry),
        SiteAct::Q8Blocks32 => None,
    }
}

/// The dense sites launched by name on both the gemv and wide GEMM arms:
/// the kernel table's entries that read f32 rows or q8 blocks of 32.
#[must_use]
pub const fn dense_by_name(ty: GgmlType) -> Option<SiteEntry> {
    match kernels::dense(ty) {
        Some(entry) if matches!(entry.reads(), SiteAct::F32 | SiteAct::Q8x32) => Some(entry),
        _ => None,
    }
}

/// The dense sites launched by name over up to eight columns on every family
/// the table's dense row names but Q5_0 (`site::ByName`): the f32-row entries
/// beside those that read q8_1 blocks of 128 (the K-quants, the i-quants, Q2_0,
/// NVFP4), whose activation the unit quantizes itself. Q5_0 reads 32-value blocks no
/// by-name unit holds.
#[must_use]
pub const fn dense_projected(ty: GgmlType) -> Option<SiteEntry> {
    match kernels::dense(ty) {
        Some(SiteEntry::Q5_0) => None,
        other => other,
    }
}

/// The head a body whose load widens BF16 to f32 (`ModelTensors::bf16_words`
/// naming none, as the qwen3moe body's files) runs an `output` of `ty` with: the
/// table's [`kernels::head`] row but BF16, whose words that load does not keep.
#[must_use]
pub const fn head_of_widened(ty: GgmlType) -> Option<HeadEntry> {
    match kernels::head(ty) {
        Some(HeadEntry::Bf16) | None => None,
        Some(e) => Some(e),
    }
}

/// The embedding rows a body whose load widens BF16 to f32 reads a
/// `token_embd` of `ty` with: the table's [`kernels::embed`] row but BF16, as
/// [`head_of_widened`].
#[must_use]
pub const fn embed_of_widened(ty: GgmlType) -> Option<EmbedEntry> {
    match kernels::embed(ty) {
        Some(EmbedEntry::Bf16) | None => None,
        Some(e) => Some(e),
    }
}

/// The embedding rows a body that embeds on the host (`EmbedTable`) or through the K-quant and
/// Q8_0 row lookups reads a `token_embd` of `ty` with: the table's [`kernels::embed`] row but
/// NVFP4. NVFP4's lookup (`Q38Kernels::enqueue_embed_rows_nvfp4`) reads the resident planes and
/// the tensor's scale, which only `enqueue_embed_lookup`'s walks and the qwen3moe body's run; a
/// host walk's `dequant_row` rows carry no `<stem>.scale`, so it would read an NVFP4 table
/// unscaled. BF16's row stays: the host decodes it.
#[must_use]
pub const fn embed_of_host_walk(ty: GgmlType) -> Option<EmbedEntry> {
    match kernels::embed(ty) {
        Some(EmbedEntry::Nvfp4) | None => None,
        Some(e) => Some(e),
    }
}

/// [`embed_of_host_walk`] for a body whose load widens BF16 to f32 ([`embed_of_widened`]): the
/// table's row but BF16 and NVFP4.
#[must_use]
pub const fn embed_of_rows_walk(ty: GgmlType) -> Option<EmbedEntry> {
    match embed_of_host_walk(ty) {
        Some(EmbedEntry::Bf16) | None => None,
        Some(e) => Some(e),
    }
}

/// Whether a card leg whose buffers hold the form each layer's down reads
/// runs a routed gate or up stack of `ty`: the common leg's gate·up arms in
/// the file's blocks ([`kernels::card_gate_up_runs`]) or in NVFP4's planes
/// ([`kernels::card_planes_runs`]).
#[must_use]
pub const fn planes_leg_gate_up(ty: GgmlType) -> bool {
    kernels::card_gate_up_runs(ty) || kernels::card_planes_runs(ty)
}

/// Whether a card leg whose buffers hold the form each layer's down reads
/// runs a routed down stack of `ty`: the common leg's down arms in the file's
/// blocks over either form ([`kernels::card_down_runs`]: the 128-value
/// `Q8Act` or the 32-value `Q8Blocks32`) or in NVFP4's planes
/// ([`kernels::card_planes_runs`], over `Q8Blocks32`).
#[must_use]
pub const fn planes_leg_down(ty: GgmlType) -> bool {
    kernels::card_down_runs(ty) || kernels::card_planes_runs(ty)
}

/// The card gate·up entry `Body38`'s card leg (`crates/gpu/src/arch/qwen3moe/card38.rs`)
/// runs a routed gate or up stack of `ty` with: the table's [`kernels::gate_up`]
/// row of a type [`planes_leg_gate_up`] admits whose prompt GEMM the table names
/// ([`kernels::gemm`]), which its prompt walk reads the stack through
/// (IQ2_XXS's `iq2_xxs_gate_up_sel` among them).
#[must_use]
pub const fn qwen38_gate_up(ty: GgmlType) -> Option<GateUpEntry> {
    if planes_leg_gate_up(ty) && kernels::gemm(ty).is_some() {
        kernels::gate_up(ty)
    } else {
        None
    }
}

/// The card down entry `Body38`'s card leg runs a routed down stack of `ty`
/// with: the table's [`kernels::down`] row of a type [`planes_leg_down`] admits
/// (over either [`DownAct::Q8Blocks32`] or [`DownAct::Q8Act`]), whose prompt
/// GEMM the table names.
#[must_use]
pub const fn qwen38_down(ty: GgmlType) -> Option<DownEntry> {
    match kernels::down(ty) {
        Some((e, _)) if planes_leg_down(ty) && kernels::gemm(ty).is_some() => Some(e),
        _ => None,
    }
}

/// Whether a whole-file body's card leg runs a routed down of type `ty`: the
/// common leg's entries ([`kernels::card_down_runs`]) but Q3_K and Q6_K, whose `_sel`
/// launches read the 128-value form the raon1 body's leg buffers do not hold,
/// and the Q5_0 one, whose stack such a body holds in the `pack_q5_0` layout
/// (`CardFormat::Q5_0`) its `q5_0_gemv_sel` reads. The one owner of the plan's
/// rule and of the load's admission (`LegStacks::of_resident`).
#[must_use]
pub const fn resident_down_runs(ty: GgmlType) -> bool {
    (kernels::card_down_runs(ty) && !matches!(ty, GgmlType::Q3_K | GgmlType::Q6_K))
        || matches!(
            kernels::down(ty),
            Some((DownEntry::Q5_0, DownAct::Q8Blocks32))
        )
}

/// The card format every card leg reads a routed stack of `ty` in: NVFP4 in
/// its planes ([`kernels::card_planes_runs`]: codes, block scales and a tensor
/// scale an expert), Q5_0 in the packed layout its `q5_0_gemv_sel` reads
/// ([`CardFormat::Q5_0`]), every other type in the file's blocks. A leg's arms
/// say which types it runs; this says how each loads, for every leg alike.
#[must_use]
pub const fn leg_card_format(ty: GgmlType) -> CardFormat {
    if kernels::card_planes_runs(ty) {
        CardFormat::Nvfp4Planes
    } else if matches!(kernels::down(ty), Some((DownEntry::Q5_0, _))) {
        CardFormat::Q5_0
    } else {
        CardFormat::KQuant
    }
}

/// The V4.1 chain's fused card layer, in stack order: the Q3_K gate and up
/// and the Q4_K down an expert tier's image reads (`gpu-deepseek41`'s tier
/// launches). A stage card runs the wider fused rule ([`ds41_fused`]); a layer
/// of other types runs the common card leg ([`ds41_gate_up`], [`ds41_down`],
/// [`ds41_pair`]).
pub const DS41_LEG: [GgmlType; 3] = [GgmlType::Q3_K, GgmlType::Q3_K, GgmlType::Q4_K];

/// The downs the fused layer's own launches read ([`ds41_fused`]): the Q4_K an
/// expert tier's image reads too, and the Q5_K of V4.1's first two layers,
/// which a stage card's fused down gemv and tile launch read over the same
/// q8_1 form the Q4_K one does.
pub const DS41_FUSED_DOWNS: [GgmlType; 2] = [GgmlType::Q4_K, GgmlType::Q5_K];

/// Whether a triple of routed stack types is V4.1's fused card layer: a Q3_K
/// gate and up and a down of [`DS41_FUSED_DOWNS`], which `gpu-deepseek41`'s
/// step and batch tile launches read by the down's own type.
#[must_use]
pub const fn ds41_fused([gate, up, down]: [GgmlType; 3]) -> bool {
    matches!(
        (gate, up, down),
        (
            GgmlType::Q3_K,
            GgmlType::Q3_K,
            GgmlType::Q4_K | GgmlType::Q5_K
        )
    )
}

/// Whether V4.1's chain runs a routed gate or up stack of type `ty` on the
/// card: a type the common leg launches ([`kernels::card_gate_up_runs`], the
/// fused layer's Q3_K among them) but one whose prompt GEMM reads 32-value
/// blocks (Q2_0), an activation form the chain's prompt passes do not make
/// ([`ds41_bulk_refuses`]).
#[must_use]
pub const fn ds41_gate_up(ty: GgmlType) -> bool {
    let blocks32 = match kernels::gemm(ty) {
        Some(entry) => kernels::gemm_reads_blocks32(entry),
        None => false,
    };
    kernels::card_gate_up_runs(ty) && !blocks32
}

/// Whether V4.1's chain runs a routed down stack of type `ty` on the card: a
/// type the common leg launches over the 128-value form the chain's buffers
/// hold ([`kernels::card_q8act_down_runs`], the fused layer's downs among
/// them).
#[must_use]
pub const fn ds41_down(ty: GgmlType) -> bool {
    kernels::card_q8act_down_runs(ty)
}

/// Whether V4.1's chain runs a layer of this gate·up and down type, each of
/// which its own arm admits ([`ds41_gate_up`], [`ds41_down`]): on a stage card
/// every one, by the fused layer's launches ([`ds41_fused`]) or by the common
/// leg's. An expert tier (`tier`) runs the fused layer's Q4_K triple
/// ([`DS41_LEG`]) alone: its image carries the activation's Q3_K plane and
/// scales and a q4_K-only down, and its launches read no other type.
#[must_use]
pub const fn ds41_pair(gate_up: GgmlType, down: GgmlType, tier: bool) -> bool {
    !tier || matches!((gate_up, down), (GgmlType::Q3_K, GgmlType::Q4_K))
}

/// Whether the qwen4exp body runs a layer of this gate·up and down type, each
/// of which its own arm admits ([`qwen38_gate_up`], [`qwen38_down`]): on a
/// stage card one its prompt walk's GEMM batch folds ([`kernels::batch_fold`]),
/// which every pair of the arms' types is. An expert tier's block route (`tier`,
/// `crates/gpu/src/arch/qwen3moe/tier38.rs`) holds a block's rows as the
/// grouped GEMM's input and its SwiGLU as the 32-value GEMM's, so it runs a
/// gate and up the one reads beside a down the other does.
#[must_use]
pub const fn qwen38_pair(gate_up: GgmlType, down: GgmlType, tier: bool) -> bool {
    match kernels::batch_fold([gate_up, gate_up, down]) {
        Some(fold) => !tier || matches!(fold, kernels::BatchFold::UpEpilogue32),
        None => false,
    }
}

/// The first of a layer's routed stacks, of `types` in stack order, that
/// V4.1's one-pass prompt read (`BLOOMERY_PREFILL_BULK`) does not run; `None`
/// where it runs the layer. The pass runs every stack, resident or streamed,
/// through the grouped GEMM, each in its own type, so each of the three is one
/// that GEMM has an entry for: neither a layer's gate and up nor two layers
/// need share a type, and [`ds41_pair`] is no rule of it. A stack whose GEMM
/// reads 32-value blocks takes another activation form, which the pass does
/// not make.
#[must_use]
pub fn ds41_bulk_refuses(types: [GgmlType; 3]) -> Option<usize> {
    let runs = |ty: &GgmlType| kernels::gemm(*ty).is_some_and(|e| !kernels::gemm_reads_blocks32(e));
    types.iter().position(|ty| !runs(ty))
}

/// Whether the relu² leg's clamped run has one activation form for a layer of this up and down
/// ([`kernels::relu2_clamped_act`]); the leg has no tier form of its own.
#[must_use]
pub const fn clamped_pair(up: GgmlType, down: GgmlType, _tier: bool) -> bool {
    kernels::relu2_clamped_act(up, down).is_some()
}

/// Program `p`'s layer rule over the gate·up and down types, where its leg
/// has one beyond its arms ([`RoutedRule::Leg`]'s `pair`).
#[must_use]
pub fn leg_pair(p: Program) -> Option<LegPair> {
    match p {
        Program::Deepseek41Chain => Some(ds41_pair),
        Program::Mistral5Body => Some(clamped_pair),
        Program::Qwen38Body => Some(qwen38_pair),
        _ => None,
    }
}

/// Which gates and ups of two types program `p`'s leg runs ([`RoutedRule::Leg`]'s `mixed`): the
/// common leg's pairs ([`kernels::gate_up_pair`]) for a body whose every card expert, a step's and a
/// prompt's, is that leg's launch. A body with a route GEMM over the pair, or a leg of its own, runs
/// a gate and an up of one type.
#[must_use]
pub fn leg_mixed(p: Program) -> MixedGateUp {
    match p {
        Program::GlmLoopBody | Program::Ling33Body => {
            |gate, up| kernels::gate_up_pair(gate, up).is_some()
        }
        _ => one_type,
    }
}

/// No gate and up of two types.
pub fn one_type(_: GgmlType, _: GgmlType) -> bool {
    false
}

/// The format a whole-card load of the latent MoE body uploads a routed stack
/// of `ty` in again, for the card leg's relu² form: the leg's card format
/// ([`leg_card_format`]) where the file's own layout ([`CardFormat::of`]) is
/// another (Q8_0's planes and Q5_1's packed codes, as the file's blocks);
/// `None` where the stack already is in it (Q5_0's packed words, NVFP4's planes) or the form
/// does not run the type.
#[must_use]
pub fn relu2_relayout(ty: GgmlType) -> Option<CardFormat> {
    let read = leg_card_format(ty);
    (kernels::card_relu2_runs(ty) && CardFormat::of(ty) != Some(read)).then_some(read)
}

/// The latent MoE body's routed stacks: an up and a down (no gate) of the
/// one type its `iq2_xxs_gemv_sel` launches read, in the file's blocks.
pub const BOLT_LEG: GgmlType = GgmlType::IQ2_XXS;

/// Whether the latent MoE body runs a routed up or down stack of type `ty` on
/// the card: [`BOLT_LEG`] by its `iq2_xxs_gemv_sel` launches, or a
/// 32-value-block type or NVFP4 in its planes by the card leg's relu² form
/// ([`kernels::card_relu2_runs`]: Q5_0, Q5_1, Q8_0, IQ4_NL, NVFP4, NVFP4_ROWS). A
/// layer runs one form for both stacks, so the load refuses by name a layer
/// whose up and down take different forms.
#[must_use]
pub const fn latent_leg_runs(ty: GgmlType) -> bool {
    matches!(ty, BOLT_LEG) || kernels::card_relu2_runs(ty)
}

/// The muse-spark body's routed stacks: a gate, an up and a down of the one
/// type its `iq2_xxs_gate_up_sel` and `iq2_xxs_gemv_sel` launches read, in
/// the file's blocks.
pub const MUSESPARK_LEG: GgmlType = GgmlType::IQ2_XXS;

/// A card leg's arms: the types its gate·up launches read a gate or an up
/// stack in, the types its down launches read a down stack in, and which gates
/// and ups of two types it runs.
#[derive(Clone, Copy, Debug)]
pub struct LegArms {
    pub gate_up: fn(GgmlType) -> bool,
    pub down: fn(GgmlType) -> bool,
    pub mixed: MixedGateUp,
}

/// Program `p`'s card leg arms, as its load checks each layer it gives card
/// experts; `None` for a program that runs no routed expert.
#[must_use]
pub fn leg_arms(p: Program) -> Option<LegArms> {
    match p {
        Program::Qwen3moeBody | Program::Qwen35Body | Program::FlintBody => Some(LegArms {
            gate_up: prompt_leg_gate_up,
            down: prompt_leg_down,
            mixed: leg_mixed(p),
        }),
        Program::Qwen38Body => Some(LegArms {
            gate_up: |ty| qwen38_gate_up(ty).is_some(),
            down: |ty| qwen38_down(ty).is_some(),
            mixed: leg_mixed(p),
        }),
        Program::Glm5nextBody | Program::MiniMaxM3Body => Some(LegArms {
            gate_up: planes_leg_gate_up,
            down: planes_leg_down,
            mixed: leg_mixed(p),
        }),
        Program::Mimo2Body
        | Program::Solar2Body
        | Program::MistralLarge4Body
        | Program::Hy4Body
        | Program::Ernie55Body
        | Program::GlmLoopBody
        | Program::Ling33Body => Some(LegArms {
            gate_up: kernels::card_gate_up_runs,
            down: kernels::card_down_runs,
            mixed: leg_mixed(p),
        }),
        Program::Deepseek41Chain => Some(LegArms {
            gate_up: ds41_gate_up,
            down: ds41_down,
            mixed: leg_mixed(p),
        }),
        Program::NemotronHMoeBody => Some(LegArms {
            gate_up: latent_leg_runs,
            down: latent_leg_runs,
            mixed: leg_mixed(p),
        }),
        Program::Raon1Body | Program::KimiK3Body => Some(LegArms {
            gate_up: kernels::card_gate_up_runs,
            down: resident_down_runs,
            mixed: leg_mixed(p),
        }),
        Program::MuseSparkBody => Some(LegArms {
            gate_up: |ty| ty == MUSESPARK_LEG,
            down: |ty| ty == MUSESPARK_LEG,
            mixed: leg_mixed(p),
        }),
        Program::Inkling2Body => Some(LegArms {
            gate_up: fused_gate_up_leg,
            down: fused_down_leg,
            mixed: leg_mixed(p),
        }),
        Program::ErgoBody => Some(LegArms {
            gate_up: kernels::relu2_leg_runs,
            down: kernels::relu2_leg_runs,
            mixed: leg_mixed(p),
        }),
        Program::Mistral5Body => Some(LegArms {
            gate_up: kernels::relu2_clamped_runs,
            down: kernels::relu2_clamped_runs,
            mixed: leg_mixed(p),
        }),
        // The host stage holds every stack on the host: no card leg.
        Program::NemotronHBody
        | Program::GemmaEmbedding2Body
        | Program::NemotronDecisionBody
        | Program::GlimmerBody
        | Program::Host => None,
    }
}

/// Whether program `p`'s card leg runs a layer of routed gate, up and down
/// stacks of these types ([`leg_arms`]): a gate and an up of one type its
/// gate·up launches read, or of two types it runs together, and a down its down
/// launches read. `None` for a program with no card leg.
#[must_use]
pub fn leg_runs(p: Program, [gate, up, down]: [GgmlType; 3]) -> Option<bool> {
    leg_arms(p).map(|a| {
        (gate == up || (a.mixed)(gate, up))
            && (a.gate_up)(gate)
            && (a.gate_up)(up)
            && (a.down)(down)
            && leg_pair(p).is_none_or(|pair| pair(gate, down, false))
    })
}

/// The union of down activation forms of the complete routed layers that
/// `p`'s placement rule admits ([`RoutedRule::format`]: each part by its arm, the down over its
/// row width), resolved from the file's descriptor at load: each down's [`kernels::down_act`] at
/// its stack's K. `NONE` for a program with no card leg and for a file whose routed layers the
/// rule keeps on the host.
#[must_use]
pub fn leg_down_forms(p: Program, model: &crate::placement::ModelTensors) -> kernels::DownForms {
    use crate::placement::{ExpertPart, ModelTensor, Role};

    let (gate_up, down, pair, mixed) = match routed_rule(p) {
        RoutedRule::Leg {
            gate_up,
            down,
            pair,
            mixed,
        } => (gate_up, down, pair, mixed),
        RoutedRule::Fused { gate_up, down } => (gate_up, down, None, one_type as MixedGateUp),
        RoutedRule::PerType(_) => return kernels::DownForms::NONE,
    };
    // A stack's type and its row width.
    let at = |t: &ModelTensor| Some((t.ty, t.dims.first().copied().unwrap_or(0)));
    let mut forms = kernels::DownForms::NONE;
    for l in 0..model.layers {
        let mut parts = [None; 3];
        for t in model
            .tensors
            .iter()
            .filter(|t| t.role == Role::RoutedExperts && t.layer == Some(l))
        {
            let part = match ExpertPart::of_name(&t.name) {
                Some(ExpertPart::Gate) => 0,
                Some(ExpertPart::Up) => 1,
                Some(ExpertPart::Down) => 2,
                // A fused gate·up stack is both halves of one type.
                None if ExpertPart::is_fused_gate_up(&t.name) => {
                    parts[0] = at(t);
                    parts[1] = at(t);
                    continue;
                }
                None => continue,
            };
            parts[part] = at(t);
        }
        if let [Some((g, _)), Some((u, _)), Some((d, k))] = parts
            && (g == u || mixed(g, u))
            && gate_up(g).is_some()
            && gate_up(u).is_some()
            && down(d).is_some()
            && pair.is_none_or(|pair| pair(g, d, false))
            && kernels::down_form_runs(d, k)
        {
            forms = forms.with(kernels::down_act(d, k));
        }
    }
    forms
}

/// Program `p`'s plan rule for its routed stacks ([`RoutedRule`]): on a card
/// leg, each part by the arm its load reads ([`leg_runs`]), so a layer the
/// plan gives card experts is one the load runs. The mimo2, solar2,
/// mistral-large4 and hy4 bodies' plans, over leg buffers of the 128-value form alone, carry each
/// part by its arm: a gate and up the gate·up launches read
/// ([`kernels::card_gate_up_runs`]) and a down read over that form
/// ([`kernels::card_q8act_down_runs`]), a Q6_K down among them. The glm5next
/// and minimax-m3 bodies', whose buffers hold the form each card layer's down
/// reads, carry each part by its arm ([`planes_leg_gate_up`],
/// [`planes_leg_down`]), NVFP4 in its planes. V4.1's chain runs the fused
/// layer ([`ds41_fused`]) or the common leg's types ([`ds41_pair`]). A program
/// with no routed expert puts none on a card.
#[must_use]
pub fn routed_rule(p: Program) -> RoutedRule {
    match p {
        Program::Qwen3moeBody | Program::Qwen35Body | Program::FlintBody => RoutedRule::Leg {
            gate_up: |ty| prompt_leg_gate_up(ty).then(|| leg_card_format(ty)),
            down: |ty| prompt_leg_down(ty).then(|| leg_card_format(ty)),
            pair: leg_pair(p),
            mixed: leg_mixed(p),
        },
        Program::Qwen38Body => RoutedRule::Leg {
            gate_up: |ty| qwen38_gate_up(ty).map(|_| leg_card_format(ty)),
            down: |ty| qwen38_down(ty).map(|_| leg_card_format(ty)),
            pair: leg_pair(p),
            mixed: leg_mixed(p),
        },
        Program::Glm5nextBody | Program::MiniMaxM3Body => RoutedRule::Leg {
            gate_up: |ty| planes_leg_gate_up(ty).then(|| leg_card_format(ty)),
            down: |ty| planes_leg_down(ty).then(|| leg_card_format(ty)),
            pair: leg_pair(p),
            mixed: leg_mixed(p),
        },
        Program::Mimo2Body
        | Program::Solar2Body
        | Program::MistralLarge4Body
        | Program::Hy4Body
        | Program::Ernie55Body
        | Program::GlmLoopBody
        | Program::Ling33Body => RoutedRule::Leg {
            gate_up: common_leg_gate_up,
            down: common_leg_down,
            pair: leg_pair(p),
            mixed: leg_mixed(p),
        },
        Program::Deepseek41Chain => RoutedRule::Leg {
            gate_up: |ty| ds41_gate_up(ty).then(|| leg_card_format(ty)),
            down: |ty| ds41_down(ty).then(|| leg_card_format(ty)),
            pair: leg_pair(p),
            mixed: leg_mixed(p),
        },
        Program::NemotronHMoeBody => RoutedRule::Leg {
            gate_up: bolt_leg_card,
            down: bolt_leg_card,
            pair: leg_pair(p),
            mixed: leg_mixed(p),
        },
        Program::Raon1Body | Program::KimiK3Body => RoutedRule::Leg {
            gate_up: |ty| kernels::card_gate_up_runs(ty).then(|| leg_card_format(ty)),
            down: resident_down_card,
            pair: leg_pair(p),
            mixed: leg_mixed(p),
        },
        Program::MuseSparkBody => RoutedRule::Leg {
            gate_up: musespark_leg_card,
            down: musespark_leg_card,
            pair: leg_pair(p),
            mixed: leg_mixed(p),
        },
        // The fused gate·up stack by the gate·up arm, the down by the down arm.
        Program::Inkling2Body => RoutedRule::Fused {
            gate_up: fused_gate_up_card,
            down: fused_down_card,
        },
        // The relu² form's arm for both stacks, in the leg's card format (MXFP4, IQ1_S and
        // IQ2_XXS in the file's blocks).
        Program::ErgoBody => RoutedRule::Leg {
            gate_up: ergo_leg_card,
            down: ergo_leg_card,
            pair: leg_pair(p),
            mixed: leg_mixed(p),
        },
        // The same form behind the clamped square, over either activation a layer's two types share
        // ([`leg_pair`]).
        Program::Mistral5Body => RoutedRule::Leg {
            gate_up: clamped_leg_card,
            down: clamped_leg_card,
            pair: leg_pair(p),
            mixed: leg_mixed(p),
        },
        // No routed stack: every one is refused by name.
        Program::NemotronHBody
        | Program::GemmaEmbedding2Body
        | Program::NemotronDecisionBody
        | Program::GlimmerBody
        | Program::Host => RoutedRule::PerType(|_| None),
    }
}

/// The Ergo body's plan arm, an up and a down alike: [`kernels::relu2_leg_runs`], in the leg's card
/// format. An IQ1_S or IQ2_XXS stack's row is whole 256-value super-blocks, the width its
/// 32-value `_sel` reads, so the type says it for either part.
fn ergo_leg_card(ty: GgmlType) -> Option<CardFormat> {
    kernels::relu2_leg_runs(ty).then(|| leg_card_format(ty))
}

/// The Mistral 5 body's plan arm, an up and a down alike: [`kernels::relu2_clamped_runs`], in the
/// leg's card format.
fn clamped_leg_card(ty: GgmlType) -> Option<CardFormat> {
    kernels::relu2_clamped_runs(ty).then(|| leg_card_format(ty))
}

/// The latent MoE body's plan arm: [`latent_leg_runs`], in its card format.
fn bolt_leg_card(ty: GgmlType) -> Option<CardFormat> {
    latent_leg_runs(ty).then(|| leg_card_format(ty))
}

/// The Inkling 2 body's gate·up arm: NVFP4 in its planes, Q8_0 in the file's blocks or MXFP8 in
/// its planes (the forms the official checkpoint and the Q4_K_XL file hold), and the i-quant and
/// K-quant stacks of the dynamic mixes (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
/// IQ4_XS, Q1_0, Q2_0, Q2_K to Q6_K: the common leg's gate·up entries whose prompt GEMM the kernel table names,
/// [`prompt_leg_gate_up`]) in the file's blocks. A fused gate·up stack is split at upload into the
/// halves the arm reads, in its own resident form.
#[must_use]
pub const fn fused_gate_up_leg(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::NVFP4 | GgmlType::Q8_0 | GgmlType::MXFP8) || prompt_leg_gate_up(ty)
}

/// The Inkling 2 body's down arm: NVFP4, Q8_0 or MXFP8 as the gate·up arm, and the common leg's
/// downs whose prompt GEMM the table names ([`prompt_leg_down`]): the 32-value ones the dynamic
/// mixes hold (Q2_0, IQ4_NL, Q5_1) and the 128-value ones (the K-quants, the i-quants: the Small's
/// IQ3_XXS and IQ4_XS). The arm is the type's: a 128-value down's activation column fills whole
/// 256-value super-blocks or the leg holds none for it, so the plan's rule and the load's check
/// read the stack's row width beside this ([`kernels::down_form_runs`]): the Small's expert width
/// 2,304 runs them, the Mini's 1,152 keeps its layers on the host. MXFP4 has no prompt GEMM and
/// is not run.
#[must_use]
pub const fn fused_down_leg(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::NVFP4 | GgmlType::Q8_0 | GgmlType::MXFP8) || prompt_leg_down(ty)
}

/// Whether the fused-w13 body's card leg runs the routed stack `name` of type `ty` whose rows hold
/// `k` values: a fused gate·up stack by [`fused_gate_up_leg`] (its `k` is the hidden width, which
/// every file holds in whole super-blocks), any other part by [`fused_down_leg`] where the leg
/// launches the down over its row width ([`kernels::down_form_runs`]). The one rule coverage and
/// the seat read, as the plan's rule ([`RoutedRule::format`]) reads it.
#[must_use]
pub fn fused_w13_runs(name: &str, ty: GgmlType, k: u64) -> bool {
    if ExpertPart::is_fused_gate_up(name) {
        fused_gate_up_leg(ty)
    } else {
        fused_down_leg(ty) && kernels::down_form_runs(ty, k)
    }
}

/// The Inkling 2 body's plan arm for a fused gate·up stack: [`fused_gate_up_leg`], in the leg's
/// card format; an MXFP8 stack in the planes its `_sel` pair and GEMM read (the type's routed
/// column names none, so no other program's plan takes one).
fn fused_gate_up_card(ty: GgmlType) -> Option<CardFormat> {
    match ty {
        GgmlType::MXFP8 => Some(CardFormat::Mxfp8Planes),
        _ => fused_gate_up_leg(ty).then(|| leg_card_format(ty)),
    }
}

/// The Inkling 2 body's plan arm for a down stack: [`fused_down_leg`], in the leg's card format.
fn fused_down_card(ty: GgmlType) -> Option<CardFormat> {
    match ty {
        GgmlType::MXFP8 => Some(CardFormat::Mxfp8Planes),
        _ => fused_down_leg(ty).then(|| leg_card_format(ty)),
    }
}

/// The muse-spark body's plan arm: [`MUSESPARK_LEG`], in its card format.
fn musespark_leg_card(ty: GgmlType) -> Option<CardFormat> {
    (ty == MUSESPARK_LEG).then(|| leg_card_format(ty))
}

/// The raon1 body's down arm ([`resident_down_runs`]), in the leg's card format
/// ([`leg_card_format`]: a Q5_0 stack in the packed layout its `q5_0_gemv_sel`
/// reads).
fn resident_down_card(ty: GgmlType) -> Option<CardFormat> {
    resident_down_runs(ty).then(|| leg_card_format(ty))
}

/// The common leg's gate·up arm in the mimo2, solar2, mistral-large4 and hy4
/// bodies' plans ([`routed_rule`]): a type [`kernels::card_gate_up_runs`] admits, in its
/// card format.
fn common_leg_gate_up(ty: GgmlType) -> Option<CardFormat> {
    kernels::card_gate_up_runs(ty).then(|| leg_card_format(ty))
}

/// The common leg's down arm in those plans: a type the leg reads over the
/// 128-value form its buffers hold ([`kernels::card_q8act_down_runs`]), Q6_K
/// included, in its card format.
fn common_leg_down(ty: GgmlType) -> Option<CardFormat> {
    kernels::card_q8act_down_runs(ty).then(|| leg_card_format(ty))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::placement::{ModelTensor, ModelTensors, Role};

    const PROGRAMS: [Program; 22] = [
        Program::Deepseek41Chain,
        Program::Qwen3moeBody,
        Program::Qwen35Body,
        Program::Glm5nextBody,
        Program::Qwen38Body,
        Program::Mimo2Body,
        Program::Solar2Body,
        Program::MiniMaxM3Body,
        Program::NemotronHBody,
        Program::NemotronHMoeBody,
        Program::Raon1Body,
        Program::KimiK3Body,
        Program::MuseSparkBody,
        Program::FlintBody,
        Program::MistralLarge4Body,
        Program::Hy4Body,
        Program::Ernie55Body,
        Program::Inkling2Body,
        Program::ErgoBody,
        Program::Mistral5Body,
        Program::GlmLoopBody,
        Program::Ling33Body,
    ];

    /// Every type the file format names.
    fn types() -> Vec<GgmlType> {
        (0..64)
            .map(GgmlType::from_u32)
            .filter(|t| !matches!(t, GgmlType::Unknown(_)))
            .collect()
    }

    /// One layer for each (gate, up, down) triple of `types`, its three
    /// routed stacks named by the tail a file gives them (the part is read
    /// from that tail, the layer from `layer`).
    fn triples(types: &[GgmlType]) -> (ModelTensors, Vec<[GgmlType; 3]>) {
        let mut tensors = Vec::new();
        let mut layers = Vec::new();
        for &g in types {
            for &u in types {
                for &d in types {
                    let l = layers.len();
                    for (part, ty) in [("gate", g), ("up", u), ("down", d)] {
                        tensors.push(ModelTensor {
                            name: format!("ffn_{part}_exps.weight"),
                            shard: 0,
                            layer: Some(l),
                            role: Role::RoutedExperts,
                            ty,
                            dims: vec![256, 4, 8],
                            file_bytes: 0,
                            gathered_rows: None,
                        });
                    }
                    layers.push([g, u, d]);
                }
            }
        }
        let model = ModelTensors {
            tensors,
            layers: layers.len(),
            experts: 8,
            experts_used: 2,
            bf16_words: |_| false,
            dense_slab: None,
        };
        (model, layers)
    }

    /// A layer each program's plan rule gives card experts is one its card
    /// leg's load runs, for every (gate, up, down) triple of the file
    /// format's types: the plan's rule and the load's check read one table.
    /// Mutants, each a defect as it shipped: Qwen3-30B's or Qwen3.8's rule
    /// read per type over the union of its parts (a Q6_K, a Q8_0 gate), the
    /// common leg's per type (a gate and an up of two types), V4.1's read per
    /// type in its own format (a Q6_K down) — each names its program and
    /// triples. A program with no card leg (the dense nemotron_h body) cards
    /// none.
    #[test]
    fn a_layer_the_plan_cards_is_one_its_load_runs() {
        let (model, layers) = triples(&types());
        let mut broken = Vec::new();
        for p in PROGRAMS {
            let rule = routed_rule(p);
            for (l, &tys) in layers.iter().enumerate() {
                let stacks = [3 * l, 3 * l + 1, 3 * l + 2];
                let cards = rule
                    .layer_runs(&stacks, &model, false)
                    .expect("named stacks");
                // PIN(2026-10-15): the dense nemotron_h body has no card leg, so
                // the assert that every program has one is gone; a program with
                // no card leg cards no layer.
                if cards && leg_runs(p, tys) != Some(true) {
                    broken.push(format!("{p:?} {tys:?}"));
                }
            }
        }
        assert!(
            broken.is_empty(),
            "{} layers the plan cards and the load refuses, first: {:?}",
            broken.len(),
            &broken[..broken.len().min(8)]
        );
    }

    /// The fused-w13 body's arms by part: the gate·up arm reads the forms its files hold and the
    /// i-quants the common leg's GEMM table names; the down arm the common leg's downs whose
    /// prompt GEMM the table names, the 32-value forms (Q2_0, IQ4_NL, Q5_1) and the 128-value ones
    /// (the K-quants, the i-quants: the Small's IQ3_XXS and IQ4_XS) alike. MXFP4 (no GEMM), the
    /// packed Q5_0 and a type the leg has no down for are refused. A down's row width is not the
    /// arm's to read: the plan's rule does (`a_down_the_rule_cards_is_one_its_leg_launches`).
    /// PIN(2026-12-04): the down arm read the 32-value forms alone, because the body's one down
    /// buffer held the 32-value activation and the Mini's expert width, 1,152, fills no whole
    /// 256-value super-block; the body's buffers now hold the forms its downs read and the Small's
    /// 2,304 fills nine.
    // PIN(2026-12-24): Q3_K joined the down arm: the common leg launches it (`q3k_down_sel`)
    // and the table names its prompt GEMM (`gemm_q3k`), the arm's two terms.
    // PIN(2026-12-31): Q2_K, Q3_K and Q2_0 joined the gate·up arm by the same two terms
    // (`q2_k_gate_up_sel`, `q3k_gate_up_sel`, `q2_0_gate_up_sel`; Q2_K was the arm's refused case
    // while it had no prompt GEMM). MXFP4, which has none, is refused in its place.
    #[test]
    fn the_fused_w13_arms_read_by_part() {
        use GgmlType as T;
        for ty in [
            T::NVFP4,
            T::Q8_0,
            T::MXFP8,
            T::IQ1_S,
            T::IQ1_M,
            T::Q1_0,
            T::IQ2_XXS,
            T::IQ2_XS,
            T::IQ2_S,
            T::IQ3_XXS,
            T::Q2_K,
            T::Q3_K,
            T::Q2_0,
        ] {
            assert!(fused_gate_up_leg(ty), "{ty:?} gate·up");
        }
        for ty in [
            T::NVFP4,
            T::Q8_0,
            T::MXFP8,
            T::Q2_0,
            T::IQ4_NL,
            T::Q5_1,
            T::IQ2_XXS,
            T::IQ2_XS,
            T::IQ3_XXS,
            T::IQ4_XS,
            T::Q2_K,
            T::Q3_K,
            T::Q4_K,
            T::Q6_K,
        ] {
            assert!(fused_down_leg(ty), "{ty:?} down");
        }
        for ty in [T::MXFP4, T::Q5_0, T::F16, T::F32] {
            assert!(
                !fused_down_leg(ty),
                "{ty:?} down has no prompt GEMM, reads a packed layout or is no leg down"
            );
        }
        for ty in [T::F16, T::F32, T::MXFP4] {
            assert!(!fused_gate_up_leg(ty), "{ty:?} gate·up");
        }
        for (name, ty, k, runs) in [
            ("blk.0.ffn_gate_up_exps.weight", T::IQ2_XS, 4608, true),
            ("blk.0.ffn_gate_up_exps.weight", T::MXFP4, 4608, false),
            ("blk.0.ffn_down_exps.weight", T::IQ3_XXS, 2304, true),
            // The Mini's width: four and a half super-blocks a row.
            ("blk.0.ffn_down_exps.weight", T::IQ3_XXS, 1152, false),
            ("blk.0.ffn_down_exps.weight", T::Q6_K, 1152, false),
            ("blk.0.ffn_down_exps.weight", T::IQ4_NL, 1152, true),
            ("blk.0.ffn_down_exps.weight", T::NVFP4, 1152, true),
            ("blk.0.ffn_down_exps.weight", T::MXFP4, 2304, false),
        ] {
            assert_eq!(fused_w13_runs(name, ty, k), runs, "{name} of {ty:?} at {k}");
        }
    }

    /// A layer's down stack the plan's rule gives a card format is one the leg launches at that
    /// stack's row width, for every program with a leg: an IQ3_XXS down of 2,304 values a row
    /// (the Small's) loads in the file's blocks, one of 1,152 (the Mini's) keeps its layer on the
    /// host with the width named, under the fused-w13 rule and a leg rule alike (mimo2's reads the
    /// 128-value downs alone); the fused-w13 arm's 32-value down (Q5_1) loads in the file's blocks
    /// at either width; MXFP4's entry reads either form. Mutants: the rule reading the arm's type alone cards the Mini's layer, whose load
    /// the leg then refuses (`Q8Act` holds whole super-blocks only); the predicate refusing MXFP4
    /// off the unit drops a part a tensor-parallel rank cuts.
    #[test]
    fn a_down_the_rule_cards_is_one_its_leg_launches() {
        use crate::placement::CardFormat;
        use GgmlType as T;
        let down = |ty: GgmlType, k: u64| ModelTensor {
            name: "blk.0.ffn_down_exps.weight".to_owned(),
            shard: 0,
            layer: Some(0),
            role: Role::RoutedExperts,
            ty,
            dims: vec![k, 4, 8],
            file_bytes: 0,
            gathered_rows: None,
        };
        for p in [Program::Inkling2Body, Program::Mimo2Body] {
            let rule = routed_rule(p);
            assert_eq!(
                rule.format(&down(T::IQ3_XXS, 2304))
                    .expect("a down the rule names"),
                Some(CardFormat::KQuant),
                "{p:?}: the Small's IQ3_XXS down, nine super-blocks a row"
            );
            assert_eq!(
                rule.format(&down(T::IQ3_XXS, 1152))
                    .expect("a down the rule names"),
                None,
                "{p:?}: the Mini's IQ3_XXS down, four and a half super-blocks a row"
            );
            for k in [1152, 2304] {
                assert!(
                    kernels::down_form_runs(T::MXFP4, k),
                    "{p:?}: MXFP4 reads either form, at {k}"
                );
            }
        }
        // The fused-w13 arm reads the 32-value downs too, at either width.
        for k in [1152, 2304] {
            assert_eq!(
                routed_rule(Program::Inkling2Body)
                    .format(&down(T::Q5_1, k))
                    .expect("a down the rule names"),
                Some(CardFormat::KQuant),
                "a 32-value down at {k}, in the file's blocks"
            );
        }
        // The planes and the 32-value block types of the Mini's files keep their card format at its
        // width: the rule reads the width beside the arm and these read no 128-value column.
        for (ty, format) in [
            (T::NVFP4, CardFormat::Nvfp4Planes),
            (T::MXFP8, CardFormat::Mxfp8Planes),
            (T::Q8_0, CardFormat::KQuant),
            (T::Q2_0, CardFormat::KQuant),
            (T::IQ4_NL, CardFormat::KQuant),
        ] {
            for k in [1152, 2304] {
                assert_eq!(
                    routed_rule(Program::Inkling2Body)
                        .format(&down(ty, k))
                        .expect("a down the rule names"),
                    Some(format),
                    "the Mini's {ty:?} down at {k} stays on the card"
                );
            }
        }
        // The host-only list names the width, not a missing kernel.
        let model = ModelTensors {
            tensors: vec![
                ModelTensor {
                    name: "blk.0.ffn_gate_exps.weight".to_owned(),
                    shard: 0,
                    layer: Some(0),
                    role: Role::RoutedExperts,
                    ty: T::IQ2_XS,
                    dims: vec![2304, 1152, 128],
                    file_bytes: 0,
                    gathered_rows: None,
                },
                ModelTensor {
                    name: "blk.0.ffn_up_exps.weight".to_owned(),
                    shard: 0,
                    layer: Some(0),
                    role: Role::RoutedExperts,
                    ty: T::IQ2_XS,
                    dims: vec![2304, 1152, 128],
                    file_bytes: 0,
                    gathered_rows: None,
                },
                down(T::IQ3_XXS, 1152),
            ],
            layers: 1,
            experts: 128,
            experts_used: 8,
            bf16_words: |_| false,
            dense_slab: None,
        };
        let held = routed_rule(Program::Mimo2Body)
            .host_only(&model)
            .expect("named stacks");
        assert_eq!(held.len(), 1, "{held:?}");
        assert_eq!(held[0].tensor.ty, T::IQ3_XXS);
        assert_eq!(
            held[0].why,
            "no card expert launch for this routed down at its row width: its entry reads whole \
             256-value super-blocks"
        );
    }

    /// Every routed layer of the published GSQ-RCO files with a gate runs on a card, in the step and
    /// in the prompt pass: each file's gate·up types beside each of its down types (its gate and up
    /// are of one type in every layer), so every pair a layer of it can hold. The program's leg runs
    /// the pair, its plan loads each stack in the file's blocks, and the kernel table names each
    /// stack's prompt GEMM; the V4.1 files' stacks are also the one-pass prompt's. Mutants, each red
    /// here: Q3_K, Q2_0, Q2_K or Q1_0 out of [`kernels::card_gate_up_runs`]; Q2_K out of
    /// [`kernels::card_down_runs`]; the `gemm` column of one of them empty.
    #[test]
    fn the_published_gsq_rco_routed_layers_run_on_a_card() {
        use GgmlType::{
            IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, Q1_0, Q2_0, Q2_K,
            Q3_K, Q4_K, Q5_K,
        };
        use Program::{Deepseek41Chain, Hy4Body, Inkling2Body, Qwen38Body};
        type File = (
            &'static str,
            Program,
            &'static [GgmlType],
            &'static [GgmlType],
        );
        const HY: &[GgmlType] = &[IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, Q1_0];
        const IQ: &[GgmlType] = &[IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS];
        const IQ_Q4: &[GgmlType] = &[IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, Q4_K];
        let files: [File; 15] = [
            (
                "DeepSeek-V4.1 IQ1_S",
                Deepseek41Chain,
                &[IQ1_S, IQ2_XS, Q1_0],
                &[IQ1_M, IQ1_S, IQ2_XS, IQ2_XXS, Q1_0],
            ),
            (
                "DeepSeek-V4.1 IQ1_M",
                Deepseek41Chain,
                &[IQ1_M, IQ1_S, IQ2_XXS],
                &[IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS],
            ),
            (
                "DeepSeek-V4.1 IQ2_XXS",
                Deepseek41Chain,
                &[IQ1_M, IQ2_XS, IQ2_XXS],
                &[IQ1_M, IQ2_XS, IQ2_XXS],
            ),
            ("Hy4.1 IQ2_S and IQ2_XXS", Hy4Body, HY, HY),
            ("Hy4.1 Q2_K_XL", Hy4Body, &[Q2_K, Q3_K], &[Q2_K, Q3_K, Q5_K]),
            (
                "Hy4.1 Q3_K_S",
                Hy4Body,
                &[IQ4_XS, Q2_K, Q3_K],
                &[IQ4_XS, Q2_K, Q3_K, Q4_K],
            ),
            (
                "Inkling-2-Mini, all four",
                Inkling2Body,
                IQ,
                &[IQ4_NL, Q2_0],
            ),
            (
                "Qwen3.8-Flash-Next IQ2_XS, IQ3_XXS and IQ3_S",
                Qwen38Body,
                &[IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_XS],
                &[IQ4_NL, Q2_0],
            ),
            ("Qwen3.8-Flash-Next Q2_0", Qwen38Body, &[Q2_0], &[Q2_0]),
            (
                "Qwen4-35B IQ2_S, IQ3_XXS, IQ3_S and Q2_K_XL",
                Qwen38Body,
                IQ_Q4,
                IQ_Q4,
            ),
            (
                "Qwen4-35B Q3_K",
                Qwen38Body,
                &[Q2_K, Q3_K, Q4_K, Q5_K, Q2_0],
                &[Q2_K, Q3_K, Q4_K, Q2_0],
            ),
            (
                "Qwen4-35B Q3_K_XXS",
                Qwen38Body,
                &[Q2_K, Q3_K, Q4_K, Q2_0],
                &[Q2_K, Q3_K, Q4_K, Q2_0],
            ),
            (
                "Qwen4-35B Q3_K_XL",
                Qwen38Body,
                &[IQ4_XS, Q2_K, Q3_K, Q4_K],
                &[IQ4_XS, Q3_K, Q4_K],
            ),
            (
                "Qwen4-35B Q4_K_S",
                Qwen38Body,
                &[IQ4_XS, Q2_K, Q3_K, Q4_K],
                &[IQ4_XS, Q4_K],
            ),
            (
                "Qwen4-35B, a mix of the two input forms",
                Qwen38Body,
                &[Q2_0, Q3_K],
                &[Q2_0, Q3_K],
            ),
        ];
        let off: Vec<String> = files
            .iter()
            .flat_map(|&(file, p, gate_ups, downs)| {
                gate_ups
                    .iter()
                    .flat_map(move |&g| downs.iter().map(move |&d| (file, p, g, d)))
            })
            .filter(|&(_, p, g, d)| {
                let formats = match routed_rule(p) {
                    RoutedRule::Leg { gate_up, down, .. } | RoutedRule::Fused { gate_up, down } => {
                        [gate_up(g), down(d)]
                    }
                    RoutedRule::PerType(of) => [of(g), of(d)],
                };
                let runs = leg_runs(p, [g, g, d]) == Some(true)
                    && formats == [Some(CardFormat::KQuant); 2]
                    && [g, d].iter().all(|&ty| kernels::gemm(ty).is_some())
                    && (p != Deepseek41Chain || ds41_bulk_refuses([g, g, d]).is_none());
                !runs
            })
            .map(|(file, _, g, d)| format!("{file}: {g} gate·up, {d} down"))
            .collect();
        assert!(
            off.is_empty(),
            "off the card leg or the prompt pass: {off:#?}"
        );
    }

    /// Every (gate, up, down) of the file format's types that a program's rule calls card-resident
    /// has a prompt form, so no walk meets a layer it refuses. A body whose prompt runs its card
    /// experts through the route GEMMs alone folds every one ([`kernels::batch_fold`]). A body with
    /// the card leg beside them folds each whose three stacks have a prompt GEMM of one gate and up
    /// form, and runs the leg on the rest, which its stream and its one-pass read leave out by the
    /// same table: V4.1's by [`ds41_bulk_refuses`]. The bodies of ungated experts are not swept:
    /// they have no gate to fold, and take a layer's one form at the load. Mutants, each red here:
    /// `BatchFold::of(true, false)` as `GateUp32`, whose 32-value rows a K-quant down does not read
    /// (the qwen4exp body's 28 pairs leave the card, the other bodies' stay on it); that with
    /// [`qwen38_pair`] reading the two [`kernels::gemm`] entries alone (the 28 are carded, for the
    /// batch to refuse at the first long prompt).
    #[test]
    fn every_card_layer_has_a_prompt_form() {
        const UNGATED: [Program; 3] = [
            Program::NemotronHMoeBody,
            Program::ErgoBody,
            Program::Mistral5Body,
        ];
        const GEMMS_ALONE: [Program; 6] = [
            Program::Qwen3moeBody,
            Program::Qwen35Body,
            Program::FlintBody,
            Program::Qwen38Body,
            Program::Inkling2Body,
            Program::MuseSparkBody,
        ];
        let form = |ty| kernels::gemm(ty).map(kernels::gemm_reads_blocks32);
        let mut off = Vec::new();
        let mut pairs = std::collections::BTreeMap::new();
        let swept = |p: &Program| leg_arms(*p).is_some() && !UNGATED.contains(p);
        for p in PROGRAMS.into_iter().filter(swept) {
            let types = types();
            let layers = types.iter().flat_map(|&g| {
                let types = &types;
                types
                    .iter()
                    .flat_map(move |&u| types.iter().map(move |&d| [g, u, d]))
            });
            for t in layers.filter(|&t| leg_runs(p, t) == Some(true)) {
                let [gate, up, down] = t.map(form);
                let fold = kernels::batch_fold(t);
                let folded = fold.is_some_and(|f| Some(f.writes_blocks32()) == down);
                let legs_own = !GEMMS_ALONE.contains(&p)
                    && (gate.is_none() || down.is_none() || gate != up)
                    && (p != Program::Deepseek41Chain || ds41_bulk_refuses(t).is_some());
                if !folded && !legs_own {
                    off.push(format!("{p:?}: {t:?}"));
                }
                if (gate, down) == (Some(true), Some(false)) {
                    *pairs.entry(format!("{p:?}")).or_insert(0usize) += 1;
                }
            }
        }
        assert!(
            off.is_empty(),
            "{} card-resident layers with no prompt form, first: {:?}",
            off.len(),
            &off[..off.len().min(4)]
        );
        // The pair is swept: Q2_0 and NVFP4 gates and ups over the fourteen K-quant and i-quant downs
        // of the qwen4exp body.
        assert_eq!(pairs.get("Qwen38Body"), Some(&28), "{pairs:?}");
        assert!(
            leg_runs(
                Program::Qwen38Body,
                [GgmlType::Q2_0, GgmlType::Q2_0, GgmlType::Q2_K]
            ) == Some(true),
            "the pair of the published Qwen4-35B Q3_K files stays on the card"
        );
    }

    /// The qwen4exp expert tier is given a layer only where its block route reads both stacks: a gate
    /// and up of the grouped GEMM beside a down of the 32-value one; the stage card takes every pair
    /// its arms admit. Mutant: `leg_pair` returning `None` for the body — a tier is given the Q2_0
    /// gate and up, or the Q2_K down, that its route refuses at the first prompt.
    #[test]
    fn a_qwen38_tier_takes_the_pairs_its_block_route_reads() {
        use GgmlType::{IQ2_S, IQ4_NL, NVFP4, Q2_0, Q2_K, Q3_K, Q4_K, Q5_1};
        let pair = leg_pair(Program::Qwen38Body).expect("a pair rule");
        for (g, d, tier) in [
            (Q4_K, Q5_1, true),
            (IQ2_S, IQ4_NL, true),
            (Q3_K, Q2_0, true),
            (Q2_0, Q2_0, false),
            (NVFP4, NVFP4, false),
            (Q4_K, Q4_K, false),
            (Q2_K, Q2_K, false),
        ] {
            assert_eq!(
                leg_runs(Program::Qwen38Body, [g, g, d]),
                Some(true),
                "{g} {d}"
            );
            assert_eq!(pair(g, d, true), tier, "{g} {d} on a tier");
        }
    }

    /// V4.1's card layers over every (gate, up, down) triple of the file
    /// format's types: a gate and up of one type the common leg launches (Q1_0, IQ1_M,
    /// IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K,
    /// MXFP4) with a down it reads over the 128-value form, the fused layer (a Q3_K
    /// gate and up, a Q4_K or Q5_K down) among them. A Q2_0 gate and up, whose prompt
    /// GEMM reads 32-value blocks, stays on the host. The plan's rule, its host-only
    /// list and the load's check ([`leg_runs`]) read the one pair. An expert tier runs
    /// the fused layer's Q4_K triple ([`DS41_LEG`]) alone. Mutants: `leg_pair`
    /// returning `None` for V4.1 (a tier is given a layer its launches do not read);
    /// `ds41_gate_up` without its 32-value term (a Q2_0 layer is carded, and the
    /// one-pass prompt refuses it).
    // PIN(2026-12-31): a Q3_K gate and up beside a down the fused launches do not read is the
    // common leg's (`q3k_gate_up_sel`); it was the host's while that leg had no Q3_K gate·up.
    #[test]
    fn ds41_cards_the_fused_layer_or_the_common_legs() {
        let (model, layers) = triples(&types());
        let rule = routed_rule(Program::Deepseek41Chain);
        let host_only = rule.host_only(&model).expect("named stacks");
        let mut wrong = Vec::new();
        for (l, &[gate, up, down]) in layers.iter().enumerate() {
            let fused = ds41_fused([gate, up, down]);
            let tier_fused = [gate, up, down] == DS41_LEG;
            let common = gate == up
                && gate != GgmlType::Q2_0
                && kernels::card_gate_up_runs(gate)
                && kernels::card_q8act_down_runs(down);
            let stacks = [3 * l, 3 * l + 1, 3 * l + 2];
            let cards = rule
                .layer_runs(&stacks, &model, false)
                .expect("named stacks");
            let on_tier = rule
                .layer_runs(&stacks, &model, true)
                .expect("named stacks");
            let held = host_only.iter().any(|h| h.layer == l);
            let runs = leg_runs(Program::Deepseek41Chain, [gate, up, down]) == Some(true);
            if cards != (fused || common) || held == cards || runs != cards || on_tier != tier_fused
            {
                wrong.push(format!(
                    "{gate:?} {up:?} {down:?}: cards {cards}, host-only {held}"
                ));
            }
        }
        assert!(
            wrong.is_empty(),
            "{} layers off the pair rule, first: {:?}",
            wrong.len(),
            &wrong[..wrong.len().min(8)]
        );
    }

    /// V4.1's pair rule by its own words: on a stage card every gate·up pairs
    /// with every down (each one's arm rules its type), and the Q3_K gate·up
    /// beside a down of [`DS41_FUSED_DOWNS`] is the fused layer; a tier takes
    /// the Q3_K gate·up beside the Q4_K down alone. Mutants, each red here: the
    /// Q5_K down admitted on a tier (the tier's image holds no q5_K decoder),
    /// the tier's triple refused with the rest.
    // PIN(2026-12-31): the Q3_K gate·up beside a down outside the fused pair runs on a stage card,
    // by the common leg (`q3k_gate_up_sel`); it stayed on the host before.
    #[test]
    fn ds41_pairs_the_fused_gate_up_with_its_downs_by_the_card_kind() {
        for &down in &DS41_FUSED_DOWNS {
            assert!(ds41_pair(GgmlType::Q3_K, down, false), "{down} on a stage");
            assert!(ds41_fused([GgmlType::Q3_K, GgmlType::Q3_K, down]), "{down}");
            assert_eq!(
                [GgmlType::Q3_K, GgmlType::Q3_K, down] == DS41_LEG,
                down == GgmlType::Q4_K,
                "the tier's own triple is the q4_K one, {down} is not"
            );
        }
        assert!(ds41_pair(GgmlType::Q3_K, GgmlType::Q4_K, true));
        assert!(!ds41_pair(GgmlType::Q3_K, GgmlType::Q5_K, true));
        for ty in types() {
            // The downs that make no fused layer with this gate·up.
            let downs = if matches!(ty, GgmlType::Q3_K) {
                [GgmlType::Q6_K, GgmlType::IQ2_XXS, GgmlType::Q2_K]
            } else {
                [GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K]
            };
            for down in downs {
                assert!(
                    ds41_pair(ty, down, false),
                    "{ty} gate·up with a {down} down on a stage card"
                );
                assert!(
                    !ds41_pair(ty, down, true),
                    "{ty} with a {down} down on a tier"
                );
                assert!(!ds41_fused([ty, ty, down]), "{ty} with a {down} down");
            }
        }
    }

    /// V4.1's one-pass prompt read by its own words: a layer of any three of
    /// the K-quants and I-quants spelled out here runs, a gate and up of two
    /// types and the pairs the card leg leaves to the host among them, and a
    /// stack of any other type is named by its place, the first of them where
    /// there are more. Mutants, each red here: the rule held to
    /// [`ds41_fused`] (every I-quant layer is refused), the 32-value entries
    /// let through (a Q8_0 stack runs), the up left unread (an F16 up runs),
    /// the last refused stack named in place of the first.
    #[test]
    fn ds41_bulk_runs_every_mix_the_grouped_gemm_reads() {
        use GgmlType::{
            IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_XS, Q1_0, Q2_K, Q3_K, Q4_K,
            Q5_K, Q6_K,
        };
        // PIN(2026-12-31): Q2_K and Q1_0 joined with their grouped GEMMs (`gemm_q2k`, `gemm_q1_0`).
        let reads = [
            Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
            IQ4_XS, Q1_0,
        ];
        for gate in types() {
            for up in types() {
                for down in types() {
                    let layer = [gate, up, down];
                    assert_eq!(
                        ds41_bulk_refuses(layer),
                        layer.iter().position(|ty| !reads.contains(ty)),
                        "{layer:?}"
                    );
                }
            }
        }
    }

    /// `Body35`'s placed card leg: a Q4_K or Q5_K gate and up with a Q4_K, Q5_K
    /// or Q6_K down are the dispatch's own launches ([`LegSplit::Dispatch`], the
    /// layers whose graph the load's reference holds); a Q4_K, Q5_K, Q6_K,
    /// IQ2_XXS, IQ3_XXS, IQ3_S, IQ4_XS or Q8_0 gate and up of one type with a
    /// Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ3_XXS, IQ3_S, IQ4_XS, Q5_1, Q8_0 or IQ4_NL
    /// down (IQ2_XS, IQ2_S, IQ1_S, IQ1_M and Q1_0 also, on either side, and Q2_0 on the down) are the rest of the common
    /// leg's ([`LegSplit::Common`]); every other triple, a gate and up of two
    /// types among them, is the host tier's. The sets are spelled out, so a
    /// type entering or leaving an arm goes red here. Mutant: the dispatch
    /// row widened to the common leg's gate·up arms — the IQ4_XS layer reads
    /// `Dispatch`.
    #[test]
    fn qwen35_leg_is_the_dispatch_for_its_types_and_the_common_leg_for_the_rest() {
        use GgmlType::{
            IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, Q1_0, Q2_0, Q2_K,
            Q3_K, Q4_K, Q5_1, Q5_K, Q6_K, Q8_0,
        };
        // PIN(2026-10-25): IQ2_XS, IQ2_S, IQ1_S and IQ1_M joined both arms with their prompt
        // GEMMs (IQ2_XS had a gate·up and a down and no GEMM).
        // PIN(2026-12-31): Q1_0 joined both arms with its gate·up, down and prompt GEMM, and Q2_K,
        // Q3_K and Q2_0 the gate·up arm with theirs.
        let gate_up = [
            Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, Q8_0,
            Q1_0, Q2_K, Q3_K, Q2_0,
        ];
        // PIN(2026-11-14): Q2_0 joined the down arm (`q2_0_gemv_sel32` and the `gemm_q2_0` prompt
        // GEMM, both over the 32-value form).
        // PIN(2026-12-24): Q3_K joined the down arm (`q3k_down_sel` and the `gemm_q3k` prompt
        // GEMM, both over the 128-value form); the dispatch launches no `_sel` of it, so its
        // layers are the common leg's.
        // PIN(2026-12-31): Q2_K joined the down arm (`q2_k_gemv_sel` and `gemm_q2k`), the common
        // leg's too.
        let down = [
            Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ4_XS,
            IQ1_M, Q5_1, Q8_0, IQ4_NL, Q2_0, Q1_0,
        ];
        let dispatch_gate_up = [Q4_K, Q5_K];
        let dispatch_down = [Q4_K, Q5_K, Q6_K];
        for g in types() {
            assert_eq!(prompt_leg_gate_up(g), gate_up.contains(&g), "{g} gate·up");
            assert_eq!(prompt_leg_down(g), down.contains(&g), "{g} down");
            for u in types() {
                for d in types() {
                    let want = if g == u && gate_up.contains(&g) && down.contains(&d) {
                        Some(
                            if dispatch_gate_up.contains(&g) && dispatch_down.contains(&d) {
                                LegSplit::Dispatch
                            } else {
                                LegSplit::Common
                            },
                        )
                    } else {
                        None
                    };
                    assert_eq!(qwen35_leg([g, u, d]), want, "{g} {u} {d}");
                }
            }
        }
    }

    /// The qwen3moe family's placed card leg has one arm pair for both bodies
    /// (`Body` for Qwen3-30B-A3B, `Body35` for Qwen3.6): the plan's rule and
    /// the load's check read the common leg's arms ([`prompt_leg_gate_up`],
    /// [`prompt_leg_down`]), and a layer the rule cards is one [`qwen35_leg`]
    /// runs, whichever body asks. Mutant: `Program::Qwen3moeBody` back on the
    /// FFN dispatch's arms ([`qwen35_gate_up`], [`qwen35_down`]) — the IQ4_XS
    /// layer is the host's again for `Body`.
    #[test]
    fn the_qwen3moe_bodies_read_the_placed_legs_arms_and_the_classifiers() {
        for program in [Program::Qwen3moeBody, Program::Qwen35Body] {
            let arms = leg_arms(program).expect("a card leg");
            let RoutedRule::Leg { gate_up, down, .. } = routed_rule(program) else {
                panic!("a leg rule");
            };
            for ty in types() {
                assert_eq!(
                    (arms.gate_up)(ty),
                    prompt_leg_gate_up(ty),
                    "{program:?} {ty} gate·up"
                );
                assert_eq!(
                    (arms.down)(ty),
                    prompt_leg_down(ty),
                    "{program:?} {ty} down"
                );
                assert_eq!(
                    gate_up(ty).is_some(),
                    prompt_leg_gate_up(ty),
                    "{program:?} {ty} gate·up rule"
                );
                assert_eq!(
                    down(ty).is_some(),
                    prompt_leg_down(ty),
                    "{program:?} {ty} down rule"
                );
            }
            for ty in [GgmlType::IQ4_XS, GgmlType::Q6_K, GgmlType::Q8_0] {
                assert_eq!(leg_runs(program, [ty; 3]), Some(true), "{program:?} {ty}");
                assert_eq!(qwen35_leg([ty; 3]), Some(LegSplit::Common), "{ty}");
            }
        }
    }

    /// Qwen3.8's arms are the card leg's launches: a Q2_K, Q3_K, Q4_K, Q5_K, IQ2_XXS,
    /// IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, Q1_0, Q2_0 or NVFP4 gate·up
    /// and a down of the lists below, no other type. Mutants: the prompt
    /// GEMM left out of the gate·up (MXFP4 joins it); the down's form left out
    /// (the `Q8Act` downs join it).
    // PIN(2026-10-25): the gate·up arm gains IQ2_XS, IQ2_S, IQ1_S and IQ1_M with
    // their prompt GEMMs; the down arm is unchanged (their downs read `Q8Act`).
    // PIN(2026-12-04): `qwen38_down` widened to `DownAct::Q8Act` as well (Q4_K,
    // Q5_K, Q6_K, IQ* with prompt GEMMs) so Qwen4 UD-Q4_K_XL's Q5_K/Q6_K downs
    // run on the card leg and card route rather than falling back to the host.
    // PIN(2026-12-24): and Q3_K, whose `q3k_down_sel` the common leg launches and whose prompt
    // GEMM the table names.
    // PIN(2026-12-31): and Q1_0 on both arms, with its gate·up, down and prompt GEMM, and Q2_K, Q3_K
    // and Q2_0 on the gate·up arm with theirs.
    #[test]
    fn qwen38_arms_are_its_legs_launches() {
        for ty in types() {
            assert_eq!(
                qwen38_gate_up(ty).is_some(),
                matches!(
                    ty,
                    GgmlType::Q2_K
                        | GgmlType::Q3_K
                        | GgmlType::Q2_0
                        | GgmlType::Q4_K
                        | GgmlType::Q5_K
                        | GgmlType::IQ2_XXS
                        | GgmlType::IQ2_XS
                        | GgmlType::IQ3_XXS
                        | GgmlType::IQ1_S
                        | GgmlType::IQ3_S
                        | GgmlType::IQ2_S
                        | GgmlType::IQ4_XS
                        | GgmlType::IQ1_M
                        | GgmlType::Q1_0
                        | GgmlType::NVFP4
                ),
                "{ty} gate·up"
            );
            assert_eq!(
                qwen38_down(ty).is_some(),
                matches!(
                    ty,
                    GgmlType::Q2_K
                        | GgmlType::Q3_K
                        | GgmlType::Q4_K
                        | GgmlType::Q5_K
                        | GgmlType::Q6_K
                        | GgmlType::Q5_1
                        | GgmlType::Q8_0
                        | GgmlType::IQ2_XXS
                        | GgmlType::IQ2_XS
                        | GgmlType::IQ3_XXS
                        | GgmlType::IQ1_S
                        | GgmlType::IQ3_S
                        | GgmlType::IQ2_S
                        | GgmlType::IQ4_XS
                        | GgmlType::IQ1_M
                        | GgmlType::IQ4_NL
                        | GgmlType::Q2_0
                        | GgmlType::Q1_0
                        | GgmlType::NVFP4
                ),
                "{ty} down"
            );
        }
    }

    /// The glm5next body's arms are the common leg's in the file's blocks and
    /// NVFP4's in its planes, its downs over either form, and its plan rule
    /// reads them part by part (NVFP4 in its planes, the rest in the file's
    /// blocks): a Q4_K, Q5_K, MXFP4, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S,
    /// IQ2_S, IQ4_XS, IQ1_M, Q1_0, Q2_K, Q3_K, Q2_0 or NVFP4 gate·up, and those or a
    /// Q6_K, Q5_1, Q8_0 or IQ4_NL down. The common leg's plan, over 128-value buffers alone,
    /// keeps NVFP4 and the 32-value downs on the host. Mutants: glm5next's rule
    /// left on the common leg's (an NVFP4 layer stays on the host); NVFP4 left
    /// out of the down arm.
    #[test]
    fn glm5next_arms_are_the_leg_with_planes_over_both_forms() {
        use GgmlType::{
            IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, MXFP4, NVFP4,
            Q1_0, Q2_0, Q2_K, Q3_K, Q4_K, Q5_1, Q5_K, Q6_K, Q8_0,
        };
        // PIN(2026-10-25): IQ2_S, IQ1_S and IQ1_M joined both arms with their gate·up and down
        // entries.
        // PIN(2026-12-31): Q1_0 joined both arms and Q2_K, Q3_K and Q2_0 the gate·up arm
        // (`q2_k_gate_up_sel`, `q3k_gate_up_sel`, `q2_0_gate_up_sel`).
        let gate_up = [
            Q4_K, Q5_K, MXFP4, NVFP4, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ4_XS, IQ1_M,
            Q1_0, Q2_K, Q3_K, Q2_0,
        ];
        // PIN(2026-10-22): Q6_K joined the down arm (`card_down_runs` runs it over the 128-value
        // form, which this body's buffers hold for the layers whose down reads it).
        // PIN(2026-10-23): IQ2_XXS joined both arms with its gate·up and down entries.
        // PIN(2026-11-14): Q2_0 joined the down arm (`card_down_runs`).
        // PIN(2026-12-24): Q3_K joined the down arm (`card_down_runs`, over the 128-value form).
        // PIN(2026-12-31): Q2_K joined the down arm (`card_down_runs`, over the 128-value form).
        let down = [
            Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, MXFP4, NVFP4, IQ2_XXS, IQ2_XS, IQ3_XXS,
            IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, Q2_0, Q1_0,
        ];
        let arms = leg_arms(Program::Glm5nextBody).expect("a card leg");
        let RoutedRule::Leg {
            gate_up: rule_gate_up,
            down: rule_down,
            ..
        } = routed_rule(Program::Glm5nextBody)
        else {
            panic!("a leg rule");
        };
        for ty in types() {
            assert_eq!((arms.gate_up)(ty), gate_up.contains(&ty), "{ty} gate·up");
            assert_eq!((arms.down)(ty), down.contains(&ty), "{ty} down");
            let format = if ty == NVFP4 {
                CardFormat::Nvfp4Planes
            } else {
                CardFormat::KQuant
            };
            let card = |admits: bool| admits.then_some(format);
            assert_eq!(
                rule_gate_up(ty),
                card((arms.gate_up)(ty)),
                "{ty} gate·up rule"
            );
            assert_eq!(rule_down(ty), card((arms.down)(ty)), "{ty} down rule");
        }
        assert_eq!(leg_runs(Program::Glm5nextBody, [NVFP4; 3]), Some(true));
        assert_eq!(common_leg_gate_up(NVFP4), None);
        assert_eq!(common_leg_down(NVFP4), None);
        assert_eq!(common_leg_down(Q8_0), None);
    }

    /// The minimax-m3 body's arms and plan rule are the glm5next body's (its leg
    /// buffers hold the form each card layer's down reads): NVFP4 and the
    /// folder's NVFP4_ROWS stacks in their planes, every other type the leg runs
    /// in the file's blocks. Mutant: the body back on the common leg's arms — an
    /// NVFP4_ROWS layer stays on the host.
    #[test]
    fn minimaxm3_arms_are_the_planes_leg() {
        use GgmlType::{NVFP4, NVFP4_ROWS};
        let p = Program::MiniMaxM3Body;
        let arms = leg_arms(p).expect("a card leg");
        let RoutedRule::Leg { gate_up, down, .. } = routed_rule(p) else {
            panic!("a leg rule");
        };
        for ty in types().into_iter().chain([NVFP4_ROWS]) {
            assert_eq!((arms.gate_up)(ty), planes_leg_gate_up(ty), "{ty} gate·up");
            assert_eq!((arms.down)(ty), planes_leg_down(ty), "{ty} down");
            let format = if matches!(ty, NVFP4 | NVFP4_ROWS) {
                CardFormat::Nvfp4Planes
            } else {
                CardFormat::KQuant
            };
            let card = |admits: bool| admits.then_some(format);
            assert_eq!(gate_up(ty), card((arms.gate_up)(ty)), "{ty} gate·up rule");
            assert_eq!(down(ty), card((arms.down)(ty)), "{ty} down rule");
        }
        assert_eq!(leg_runs(p, [NVFP4_ROWS; 3]), Some(true));
        assert_eq!(leg_runs(p, [NVFP4; 3]), Some(true));
    }

    /// Kimi K3's routed stacks load through the leg raon1's do (`LegStacks::of_resident`), so the
    /// two programs run the same triples: the released set's IQ1_S and IQ2_XXS in every part, no
    /// Q6_K down. Mutant: `program_of`'s arm of the family dropped, or `Program::KimiK3Body` out of
    /// the shared arm of `leg_arms` or of `routed_rule`.
    #[test]
    fn kimi_k3_runs_the_raon1_leg_on_the_released_types() {
        use GgmlType::{IQ1_S, IQ2_XXS, Q6_K};
        assert_eq!(program_of(Arch::KimiK3), Some(Program::KimiK3Body));
        for tys in [
            [IQ1_S; 3],
            [IQ2_XXS, IQ2_XXS, IQ1_S],
            [IQ1_S, IQ1_S, IQ2_XXS],
        ] {
            assert_eq!(leg_runs(Program::KimiK3Body, tys), Some(true), "{tys:?}");
        }
        assert_eq!(
            leg_runs(Program::KimiK3Body, [IQ1_S, IQ1_S, Q6_K]),
            Some(false)
        );
        let types = types();
        for &gate in &types {
            for &down in &types {
                assert_eq!(
                    leg_runs(Program::KimiK3Body, [gate, gate, down]),
                    leg_runs(Program::Raon1Body, [gate, gate, down]),
                    "{gate} {down}"
                );
            }
        }
        let arms = leg_arms(Program::KimiK3Body).expect("a card leg");
        let RoutedRule::Leg { gate_up, down, .. } = routed_rule(Program::KimiK3Body) else {
            panic!("a leg rule");
        };
        for &ty in &types {
            assert_eq!(
                gate_up(ty).is_some(),
                (arms.gate_up)(ty),
                "{ty} gate·up rule"
            );
            assert_eq!(down(ty).is_some(), (arms.down)(ty), "{ty} down rule");
        }
    }

    /// The raon1 body's arms are the common leg's launches and the Q5_0 down: a gate·up of
    /// [`kernels::card_gate_up_runs`]' types, a down of [`kernels::card_down_runs`]' types or
    /// Q5_0, the Q5_0 one in the packed layout. Mutant: the Q5_0 arm dropped from the down.
    #[test]
    fn raon1_arms_are_the_legs_launches_and_the_packed_q5_0_down() {
        let arms = leg_arms(Program::Raon1Body).expect("a card leg");
        let RoutedRule::Leg { gate_up, down, .. } = routed_rule(Program::Raon1Body) else {
            panic!("a leg rule");
        };
        for ty in types() {
            assert_eq!(
                (arms.gate_up)(ty),
                kernels::card_gate_up_runs(ty),
                "{ty} gate·up"
            );
            assert_eq!(
                gate_up(ty).is_some(),
                (arms.gate_up)(ty),
                "{ty} gate·up rule"
            );
            // PIN(2026-10-22): Q6_K stays off this body's down arm though `card_down_runs`
            // admits it: its launch reads the 128-value form these leg buffers do not hold.
            // PIN(2026-12-24): and Q3_K, which `card_down_runs` admits over the same form.
            assert_eq!(
                (arms.down)(ty),
                (kernels::card_down_runs(ty) && !matches!(ty, GgmlType::Q3_K | GgmlType::Q6_K))
                    || ty == GgmlType::Q5_0,
                "{ty} down"
            );
            assert_eq!(down(ty).is_some(), (arms.down)(ty), "{ty} down rule");
        }
        assert_eq!(down(GgmlType::Q5_0), Some(CardFormat::Q5_0));
        assert_eq!(down(GgmlType::Q8_0), Some(CardFormat::KQuant));
        assert_eq!(gate_up(GgmlType::Q4_K), Some(CardFormat::KQuant));
        assert_eq!(gate_up(GgmlType::Q5_0), None);
    }

    /// The common families card a Q6_K or Q3_K down beside a gate and up the leg runs,
    /// and keep a Q6_K or Q3_K gate and up on the host; the raon1 body, whose leg
    /// buffers hold the 32-value form alone, keeps such a down on the host.
    /// Mutants: the common rule's two arms back on `card_runs` —
    /// `[Q4_K, Q4_K, Q6_K]` is host-only; the down arm without Q3_K —
    /// `[IQ2_XXS, IQ2_XXS, Q3_K]`, GLM-5.4's served experts, is.
    #[test]
    fn a_down_only_type_beside_a_card_gate_up_is_on_the_card() {
        use GgmlType::{IQ2_XXS, Q3_K, Q4_K, Q5_K, Q6_K};
        let layers = [
            [Q4_K, Q4_K, Q6_K],
            [Q5_K, Q5_K, Q6_K],
            [IQ2_XXS, IQ2_XXS, Q3_K],
            [Q3_K, Q3_K, Q3_K],
            [Q6_K, Q6_K, Q6_K],
        ];
        // PIN(2026-12-31): the Q3_K gate and up moved over to the card side with
        // `q3k_gate_up_sel`; the Q6_K gate and up, which no arm of these bodies names, stays.
        let carded = 4;
        let mut tensors = Vec::new();
        for (l, &[g, u, d]) in layers.iter().enumerate() {
            for (part, ty) in [("gate", g), ("up", u), ("down", d)] {
                tensors.push(ModelTensor {
                    name: format!("ffn_{part}_exps.weight"),
                    shard: 0,
                    layer: Some(l),
                    role: Role::RoutedExperts,
                    ty,
                    dims: vec![256, 4, 8],
                    file_bytes: 0,
                    gathered_rows: None,
                });
            }
        }
        let model = ModelTensors {
            tensors,
            layers: layers.len(),
            experts: 8,
            experts_used: 2,
            bf16_words: |_| false,
            dense_slab: None,
        };
        let programs = [
            Program::Glm5nextBody,
            Program::Mimo2Body,
            Program::Solar2Body,
            Program::MiniMaxM3Body,
            Program::MistralLarge4Body,
            Program::Hy4Body,
            Program::GlmLoopBody,
            Program::Ling33Body,
        ];
        for tys in layers {
            assert_eq!(leg_runs(Program::Raon1Body, tys), Some(false), "{tys:?}");
        }
        for p in programs {
            let rule = routed_rule(p);
            for (l, &tys) in layers.iter().enumerate() {
                assert_eq!(leg_runs(p, tys), Some(l < carded), "{p:?} {tys:?}");
                let stacks = [3 * l, 3 * l + 1, 3 * l + 2];
                let cards = rule
                    .layer_runs(&stacks, &model, false)
                    .expect("named stacks");
                assert_eq!(cards, l < carded, "{p:?} {tys:?}");
            }
        }
    }

    /// Every program's card leg loads a stack it runs by the one format rule
    /// ([`leg_card_format`]): NVFP4 in its planes, Q5_0 in the packed layout
    /// its `q5_0_gemv_sel` reads, every other type in the file's blocks.
    /// Mutants: the defect Qwen3.8's rule had (a leg that loads an NVFP4 stack
    /// it runs as the file's blocks) and a rule without its Q5_0 arm, which
    /// the raon1 and latent MoE bodies' Q5_0 stacks read.
    #[test]
    fn every_leg_loads_a_stack_by_the_shared_format() {
        for ty in types() {
            let want = match ty {
                GgmlType::NVFP4 => CardFormat::Nvfp4Planes,
                GgmlType::Q5_0 => CardFormat::Q5_0,
                _ => CardFormat::KQuant,
            };
            assert_eq!(leg_card_format(ty), want, "{ty}");
            for p in PROGRAMS {
                let RoutedRule::Leg { gate_up, down, .. } = routed_rule(p) else {
                    continue;
                };
                for f in [gate_up(ty), down(ty)].into_iter().flatten() {
                    assert_eq!(f, want, "{p:?} {ty}");
                }
            }
        }
    }

    /// A whole-card load of the latent MoE body re-uploads a stack for the relu² form only where
    /// the file's own layout is not the one its `_sel` reads: Q5_1 and Q8_0 as the file's blocks,
    /// not Q5_0, whose packed words are the leg's format already, not NVFP4 or NVFP4_ROWS, whose
    /// planes are, and no type the form does not run. Mutant: the re-upload as the leg's format
    /// for every type the form runs.
    #[test]
    fn a_relu2_stack_is_uploaded_again_only_off_the_legs_layout() {
        assert_eq!(relu2_relayout(GgmlType::Q5_0), None);
        assert_eq!(relu2_relayout(GgmlType::Q5_1), Some(CardFormat::KQuant));
        assert_eq!(relu2_relayout(GgmlType::Q8_0), Some(CardFormat::KQuant));
        assert_eq!(relu2_relayout(GgmlType::NVFP4), None);
        assert_eq!(relu2_relayout(GgmlType::NVFP4_ROWS), None);
        for ty in types() {
            if !kernels::card_relu2_runs(ty) {
                assert_eq!(relu2_relayout(ty), None, "{ty}");
            }
        }
    }

    /// The Ergo body's card leg runs a layer whose up and down are each of a type the relu² form
    /// reads: the 32-value-block types, MXFP4 and NVFP4, and IQ1_S and IQ2_XXS in the file's
    /// blocks (the 1.8 bpw file's routed stacks, mixed within a layer), each loaded by the plan
    /// rule in the leg's card format; IQ2_XS, IQ1_M, Q1_0 and the other types with a gated down but
    /// no relu² entry stay on the host. Mutant: [`kernels::relu2_leg_runs`] without its i-quants
    /// (the 1.8 bpw file's layers stay on the host).
    #[test]
    fn the_ergo_body_runs_its_iquant_stacks_on_the_relu2_leg() {
        use GgmlType::{
            IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, MXFP4, NVFP4,
            NVFP4_ROWS, Q1_0, Q5_0, Q5_1, Q8_0,
        };
        let runs = [
            Q5_0, Q5_1, Q8_0, MXFP4, NVFP4, IQ2_XXS, IQ1_S, IQ4_NL, NVFP4_ROWS,
        ];
        let arms = leg_arms(Program::ErgoBody).expect("a card leg");
        let RoutedRule::Leg { gate_up, down, .. } = routed_rule(Program::ErgoBody) else {
            panic!("the Ergo body's routed experts run on a card leg");
        };
        for ty in types() {
            let want = runs.contains(&ty);
            assert_eq!((arms.gate_up)(ty), want, "{ty} up");
            assert_eq!((arms.down)(ty), want, "{ty} down");
            let card = want.then(|| leg_card_format(ty));
            assert_eq!(gate_up(ty), card, "{ty} up");
            assert_eq!(down(ty), card, "{ty} down");
        }
        for (up, dn) in [
            (IQ2_XXS, IQ1_S),
            (IQ1_S, IQ2_XXS),
            (IQ1_S, IQ1_S),
            (IQ2_XXS, IQ2_XXS),
        ] {
            assert_eq!(
                leg_runs(Program::ErgoBody, [up, up, dn]),
                Some(true),
                "up {up}, down {dn}"
            );
            assert_eq!(gate_up(up), Some(CardFormat::KQuant), "{up}");
            assert_eq!(down(dn), Some(CardFormat::KQuant), "{dn}");
        }
        for ty in [IQ2_XS, IQ1_M, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q1_0] {
            assert_eq!(
                leg_runs(Program::ErgoBody, [IQ1_S, IQ1_S, ty]),
                Some(false),
                "an IQ1_S up over a {ty} down"
            );
            assert_eq!(
                leg_runs(Program::ErgoBody, [ty, ty, IQ1_S]),
                Some(false),
                "a {ty} up over an IQ1_S down"
            );
        }
    }

    /// The Mistral 5 body's card leg runs a layer whose up and down share an activation form: the
    /// i-quants of a mixed file beside each other, MXFP4 beside MXFP4, never one beside the other,
    /// each stack loaded in the file's blocks; the Ergo body's rule keeps to the 32-value form.
    /// Mutants: [`leg_pair`] without the body (an IQ3_S up over an MXFP4 down is placed, and its
    /// load refuses the block); the body on [`kernels::relu2_leg_runs`] (no IQ3_S layer is placed).
    #[test]
    fn the_mistral5_body_runs_its_iquant_layers_on_the_clamped_leg() {
        use GgmlType::{IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, MXFP4, Q4_K};
        let iq = [IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS];
        let p = Program::Mistral5Body;
        let RoutedRule::Leg { gate_up, down, .. } = routed_rule(p) else {
            panic!("the Mistral 5 body's routed experts run on a card leg");
        };
        for up in iq {
            assert_eq!(gate_up(up), Some(CardFormat::KQuant), "{up}");
            assert_eq!(down(up), Some(CardFormat::KQuant), "{up}");
            for dn in iq {
                assert_eq!(leg_runs(p, [up, up, dn]), Some(true), "up {up}, down {dn}");
            }
        }
        assert_eq!(leg_runs(p, [MXFP4; 3]), Some(true));
        for (up, dn) in [(IQ3_S, MXFP4), (MXFP4, IQ3_S), (Q4_K, Q4_K)] {
            assert_eq!(leg_runs(p, [up, up, dn]), Some(false), "up {up}, down {dn}");
        }
        assert_eq!(
            leg_runs(Program::ErgoBody, [IQ3_S, IQ3_S, IQ3_S]),
            Some(false)
        );
    }

    /// The latent MoE body's card leg runs, beside IQ2_XXS and the four 32-value-block types the
    /// relu² form ran, NVFP4 and the checkpoint folder's NVFP4_ROWS, each loaded in its planes by
    /// the program's plan rule, and no other type. Mutant: `latent_leg_runs` reading
    /// [`kernels::card_sel32_runs`], which refuses both.
    #[test]
    fn the_latent_moe_body_runs_nvfp4_planes_in_the_relu2_form() {
        for ty in types() {
            let want = matches!(
                ty,
                GgmlType::IQ2_XXS
                    | GgmlType::Q5_0
                    | GgmlType::Q5_1
                    | GgmlType::Q8_0
                    | GgmlType::IQ4_NL
                    | GgmlType::NVFP4
            );
            assert_eq!(latent_leg_runs(ty), want, "{ty}");
        }
        let RoutedRule::Leg { gate_up, down, .. } = routed_rule(Program::NemotronHMoeBody) else {
            panic!("the latent MoE body's routed experts run on a card leg");
        };
        for ty in [GgmlType::NVFP4, GgmlType::NVFP4_ROWS] {
            assert!(latent_leg_runs(ty), "{ty}");
            assert_eq!(
                leg_runs(Program::NemotronHMoeBody, [ty; 3]),
                Some(true),
                "{ty}"
            );
            assert_eq!(gate_up(ty), Some(CardFormat::Nvfp4Planes), "{ty}");
            assert_eq!(down(ty), Some(CardFormat::Nvfp4Planes), "{ty}");
        }
    }

    /// The qwen3moe body's dense owner is the table row kept to the forms
    /// its arena carries: `None` for Q5_0 (it reads `Q8Blocks32`) and NVFP4
    /// (its gemv reads the q8_1 rows and its wide GEMM the q8 blocks of 32,
    /// two forms where a row of this owner holds one), `Some` for Q3_K,
    /// Q4_K, Q5_K, Q6_K, Q8_0 and F32. Nor its head and embedding rows BF16:
    /// its load keeps no BF16 words.
    #[test]
    fn the_qwen3moe_body_dense_owner_refuses_q5_0() {
        use crate::kernels::SiteEntry;
        assert_eq!(qwen3moe_dense(GgmlType::Q5_0), None);
        assert_eq!(qwen3moe_dense(GgmlType::NVFP4), None);
        assert_eq!(qwen3moe_dense(GgmlType::BF16), None);
        assert_eq!(qwen3moe_dense(GgmlType::IQ4_XS), None);
        assert_eq!(head_of_widened(GgmlType::BF16), None);
        assert_eq!(embed_of_widened(GgmlType::BF16), None);
        assert!(head_of_widened(GgmlType::Q8_0).is_some());
        assert!(embed_of_widened(GgmlType::Q8_0).is_some());
        assert_eq!(
            embed_of_widened(GgmlType::NVFP4),
            Some(EmbedEntry::Nvfp4),
            "the planes lookup is a row of the table"
        );
        assert_eq!(embed_of_rows_walk(GgmlType::NVFP4), None);
        assert_eq!(embed_of_host_walk(GgmlType::NVFP4), None);
        assert_eq!(
            embed_of_host_walk(GgmlType::BF16),
            Some(EmbedEntry::Bf16),
            "the host decodes BF16 rows"
        );
        assert_eq!(embed_of_rows_walk(GgmlType::BF16), None);
        assert_eq!(
            embed_of_rows_walk(GgmlType::Q6_K),
            embed_of_widened(GgmlType::Q6_K)
        );
        assert_eq!(qwen3moe_dense(GgmlType::Q3_K), Some(SiteEntry::Q3k));
        assert_eq!(qwen3moe_dense(GgmlType::Q4_K), Some(SiteEntry::Q4k));
        assert_eq!(qwen3moe_dense(GgmlType::Q5_K), Some(SiteEntry::Q5k));
        assert_eq!(qwen3moe_dense(GgmlType::Q6_K), Some(SiteEntry::Q6k));
        assert_eq!(qwen3moe_dense(GgmlType::Q8_0), Some(SiteEntry::Q8_0));
        assert_eq!(qwen3moe_dense(GgmlType::F32), Some(SiteEntry::F32));
    }
}
