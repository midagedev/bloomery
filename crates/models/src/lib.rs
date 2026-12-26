//! What a model is, as data: the architecture's layers, mixers, feed-forward
//! blocks, residual scheme and chat surface, read once from a file's headers
//! by its family's reader (`model::arch::<family>::spec`). A layer program
//! runs a [`ModelSpec`]; the coverage check ([`needs`], and the available
//! table that joins it) says which of its parts no program here runs.
//!
//! This crate is host-only and depends on the GGUF reader alone among the
//! workspace's crates: no family reader and no kernel lives here, only the
//! vocabulary the readers write and the programs read, and the one reader of
//! a row-list head's file that every draft shares ([`headpick`]). A fact the
//! file does not carry is a field the reader fills from a cited constant,
//! never a default here.
//!
//! Counts are `u32`, the files' key type. A field with a `None` or an empty
//! list names what it means in its own comment.

mod encoder;
mod formats;
pub mod headpick;
pub mod mistral5;
mod need;
mod role;
pub mod shape;

pub use encoder::{EncoderSpec, QueryScale};
pub use need::{Need, Unimplemented, needs};
pub use role::Role;

/// A trunk layer's index, 0-based.
pub type LayerIdx = u32;

/// llama.cpp master's spelling of the looped Inkling 2 architecture (`"inkling2_loop"`),
/// shared across host and device backends from one owner.
pub const INKLING2_LOOP: &str = "inkling2_loop";

/// One model: its trunk, the draft layers it carries, and the model-wide parts.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelSpec {
    /// `general.architecture`.
    pub arch: Arch,
    /// `embedding_length`: values per residual row.
    pub hidden: u32,
    /// `vocab_size`, else the length of `tokenizer.ggml.tokens`.
    pub vocab: u32,
    /// `context_length`: the positions the model was trained to.
    pub ctx_train: u32,
    /// `attention.layer_norm_rms_epsilon`: every block norm's.
    pub rms_eps: f32,
    /// The trunk: `block_count` less the next-token layers, in order.
    pub layers: Vec<LayerSpec>,
    /// The next-token (MTP) layers the file carries; empty: none.
    pub mtp: Vec<LayerSpec>,
    /// The hyper-connections; `None`: no layer is [`Residual::Hc`].
    pub hc: Option<HcSpec>,
    /// The n-gram embedding dimensions; `None`: no layer carries an
    /// [`Extra::Engram`] or [`Extra::Ple`] site.
    pub engram: Option<EngramSpec>,
    /// What an encoder carries past its trunk; `None`: the model generates
    /// tokens.
    pub encoder: Option<EncoderSpec>,
    /// The head's logit epilogue; `None`: the output projection's values are
    /// the logits.
    pub logit_epilogue: Option<LogitEpilogue>,
    /// The loop; `None`: every layer runs once. A looped layer's later passes
    /// share its weights, so [`layers`](ModelSpec::layers) holds the stored
    /// layers alone and the loop names the visits.
    pub loop_: Option<LoopSpec>,
    pub chat: ChatSpec,
}

/// A loop over a trunk's layers: `[core_start, core_end)` runs `passes` times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopSpec {
    /// The first looped layer, a multiple of the block attention residual's block.
    pub core_start: u32,
    /// One past the last looped layer.
    pub core_end: u32,
    /// How many times the core runs: the layer visits number
    /// `stored + (passes − 1) · (core_end − core_start)`, each visit its own
    /// cache slot.
    pub passes: u32,
    /// `loop.gate_rank`: the rank of a core layer's message controllers; `None`: the core's layers
    /// carry none.
    pub gate_rank: Option<u32>,
    /// Each pass commits through a scalar gate of its own: with `x` the pass's input row and `h` its
    /// output, the row after the pass is `x + β·(h − x)`, `β` a sigmoid of one projection of `x`
    /// RMS-normed without a gain. `false`: a pass's output is the next pass's input as it is.
    pub damp: bool,
    /// What a pass after the first attends in a core layer that caches latent rows: the first
    /// pass's rows of the layer, by the list the first pass read them by, beside the last
    /// `later_window` rows of its own (the query's among them), one softmax over both, a position in
    /// both counted twice. Such a pass runs no selector and writes no index key. `None`: every pass
    /// attends its own rows alone, as the layer's mixer says.
    pub later_window: Option<u32>,
}

impl LoopSpec {
    /// How many times the loop runs stored layer `layer`: `passes` inside the core, once outside it.
    #[must_use]
    pub const fn passes_of(self, layer: usize) -> u32 {
        if layer >= self.core_start as usize && layer < self.core_end as usize {
            self.passes
        } else {
            1
        }
    }
}

/// One run of a trunk layer: the stored layer it runs and, inside a loop's
/// core, the pass it runs in (`0` for the layers before and after the core,
/// where no loop runs). A visit is the layer's cache slot: the reference gives
/// every visit its own KV cache and its own convolution state, the looped
/// layers sharing their weights alone (llama.cpp's `src/models/inkling2.cpp`,
/// the graph's layer loop over the visits, and `src/models/inkling2-loop.cpp`:
/// "share the physical weights, each cache slot keeps its own KV and conv
/// state").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visit {
    /// The stored layer ([`ModelSpec::layers`]'s index) the visit runs.
    pub layer: u32,
    /// The pass the visit runs the layer in.
    pub pass: u32,
}

/// The visits of a trunk of `n_layer` stored layers under `loop_`, in the order
/// the reference runs them: the layers before the core once, the core's
/// `passes` runs one after another, the layers after it once (the graph loop
/// walks the visits in index order, `loop_layer` mapping a visit to its stored
/// layer). A trunk without a loop visits every layer once, in order.
///
/// One common owner, no model's branch: any looped trunk — the fixed loop this
/// vocabulary names — expands the same way, and the number of visits is the
/// trunk's cache-slot count.
#[must_use]
pub fn visits(n_layer: usize, loop_: Option<LoopSpec>) -> Vec<Visit> {
    let Some(loop_) = loop_ else {
        return (0..n_layer)
            .map(|layer| Visit {
                layer: layer as u32,
                pass: 0,
            })
            .collect();
    };
    let (start, end) = (loop_.core_start as usize, loop_.core_end as usize);
    let mut out: Vec<Visit> = (0..start)
        .map(|layer| Visit {
            layer: layer as u32,
            pass: 0,
        })
        .collect();
    for pass in 0..loop_.passes {
        for layer in start..end {
            out.push(Visit {
                layer: layer as u32,
                pass,
            });
        }
    }
    out.extend((end..n_layer).map(|layer| Visit {
        layer: layer as u32,
        pass: 0,
    }));
    out
}

impl ModelSpec {
    /// The trunk's layer visits in run order ([`visits`]): the stored layers of
    /// [`ModelSpec::layers`] once each where no loop runs, the core's passes
    /// repeated where one does. Every visit is a cache slot.
    #[must_use]
    pub fn visits(&self) -> Vec<Visit> {
        visits(self.layers.len(), self.loop_)
    }

    /// How many times a token runs stored layer `layer` ([`LoopSpec::passes_of`]; once where no
    /// loop runs): the visits [`ModelSpec::visits`] holds of it, and so the reads a token makes of
    /// its weights and the picks its router makes.
    #[must_use]
    pub fn passes_of(&self, layer: usize) -> u32 {
        self.loop_.map_or(1, |loop_| loop_.passes_of(layer))
    }
}

/// What the head runs on its logits after the output projection, in the
/// graph's order: the scale, then the softcap, then the column cut.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogitEpilogue {
    /// `logit_scale`: every logit's factor.
    pub scale: f32,
    /// `final_logit_softcapping`: `cap·tanh(x/cap)`; 0: no cap.
    pub softcap: f32,
    /// The logits cut to their first `cut` columns — the unpadded vocabulary
    /// (`vocab_size_unpadded`) under an embedding the file padded past it; `None`: every column
    /// is a logit.
    pub cut: Option<u32>,
}

/// The architectures a reader exists for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arch {
    Deepseek41,
    Deepseek4,
    Qwen3Moe,
    Qwen35Moe,
    /// Qwen3.5's dense trunk: the qwen35moe layers with a dense FFN.
    Qwen35,
    Qwen4Exp,
    Glm5Next,
    MiMo2,
    /// MiniMax-M3: GQA layers with a block-max sparse selector over a dense
    /// lead, routed experts with a shared one, `swigluoai` everywhere.
    MiniMaxM3,
    NemotronH,
    /// Nemotron-H with latent mixture-of-experts layers in place of the
    /// dense MLP ones.
    NemotronHMoe,
    /// Solar-Open2: Kimi delta attention layers with a NoPE GQA layer every fourth, routed
    /// experts with a shared one in every layer.
    SolarOpen2,
    /// Raon-1: Raon delta attention layers (decoupled erase and write gates) with a gated NoPE
    /// latent-attention layer every few, `situ` experts with a shared one, Raon_mHC streams.
    Raon1,
    GemmaEmbedding,
    GemmaEmbedding2,
    /// Flint: dense lead, sigmoid MoE with one shared MLP, and independently
    /// masked sliding attention and RoPE. No executable program is registered.
    Flint,
    /// K-EXAONE's `exaone-moe`: GQA layers with per-layer windows (full, or one of
    /// the file's sliding widths) and rope only where a layer is windowed, a dense
    /// lead, sigmoid MoE with one shared MLP and a gate-first SwiGLU clamp on the
    /// last layers, and one next-token layer the file carries. No executable
    /// program is registered.
    ExaoneMoe,
    /// Muse Spark: GQA layers whose sliding half ropes and full half does not, all of them routed
    /// in a latent, no dense layer.
    MuseSpark,
    /// Muse Glimmer 1.5: Muse Spark's attention (q/k norm, a projection-written output gate, rope on
    /// the sliding layers only, three sliding to one full) over a dense SwiGLU block, each sublayer's
    /// output normed before it joins the residual (the sandwich). No executable program is
    /// registered.
    MuseGlimmer,
    /// A dense Llama: GQA layers with the pairwise (NORM) rope and a SwiGLU
    /// feed-forward block of `feed_forward_length`, on an untied head.
    Llama,
    /// A dense Qwen3: GQA layers with per-head q/k norms, the NEOX rope and a
    /// SwiGLU feed-forward block, on a head of its own or tied to the embedding.
    Qwen3,
    /// LFM3: gated short-conv layers and GQA layers (sliding or full) in one trunk, a dense
    /// SwiGLU block in every layer, sandwich norms, a tied head.
    Lfm3,
    /// Mistral Large 4: MLA with no query latent, SSMax, a lightning indexer over keys from
    /// the layer input, KV sharing and NoPE layers the file's arrays name, over softmax-routed
    /// experts with one shared. No program runs it yet.
    MistralLarge4,
    /// Kimi K3: Kimi delta attention layers with a full-width output gate and a gated NoPE
    /// latent-attention layer every few, a dense lead, `situ` experts in a latent beside a shared
    /// stack, and the cross-layer residual attention over banked block inputs. No program runs it
    /// yet.
    KimiK3,
    /// Tencent Hy4-flash: gated latent attention (a learnable sink a head, 256-wide values) on
    /// sparse-attention layers with a pooled indexer and sliding-window layers, identity-comb
    /// hyper-connections with sandwich norms, a latent mixture of experts beside a shared one,
    /// and n-gram engram sites. No program runs it yet.
    Hy4,
    /// Inkling 2 (the Mini and the Small, one program): the relative-position bias attention with
    /// short convolutions on both sublayers' paths and per-query sinks, the softmax mix of banked
    /// block inputs as each sublayer's input, `situ` experts behind a biased sigmoid router, and
    /// the Mini's looped core. No program runs it yet.
    Inkling2,
    /// Baidu ERNIE 5.5 Flash Preview: gated latent attention over compressed (HCA) rows on most
    /// layers and an MLA layer with a DSA indexer every seventh, a dense lead, a latent mixture of
    /// experts (two routers summed) beside a shared expert, and four-stream hyper-connections
    /// whose RMS factor is `1 / (sqrt(mean) + eps)`. No program runs it yet.
    Ernie55,
    /// Amazon Ergo: GQA layers with a per-head q/k norm and a sliding window on all but every
    /// fourth layer (those attend every position and turn no value), the gated residual
    /// ([`Residual::Gated`]), one dense squared-ReLU block, then sigmoid-routed squared-ReLU
    /// experts with no gate whose output goes through a norm and that expert's own gain
    /// ([`PostExpNorm::PerExpert`]), beside a shared squared-ReLU expert with an output norm.
    /// No program runs it yet.
    Ergo,
    /// NVIDIA Nemotron 3.5 Decision: Ministral 3's dense trunk (GQA layers with the pairwise rope
    /// scaled by YaRN, a SwiGLU block) as an encoder, every position attending every other, read at
    /// a request's readout tokens. No program runs it yet.
    NemotronDecision,
    /// Mistral 5 (Nano "NemoChonk"): blocks of a Gated DeltaProduct mixer ([`DeltaKind::Gdp`]) or a
    /// multi-query attention over the keys an FP8 indexer lists ([`Selector::StreamTopK`]), each
    /// with no feed-forward part, a dense squared-ReLU block or latent routed experts beside a
    /// shared expert, all activations the tanh-clamped square ([`Act::ReluSqrClamp`]), on a wide
    /// residual of several streams ([`Residual::Wide`]). Its program is `crates/gpu-mistral5`.
    Mistral5,
    /// GLM-5.4: latent attention with a query latent and a lightning indexer over a trunk whose
    /// middle layers run twice, the second pass attending the first's rows beside a window of its
    /// own ([`LoopSpec::later_window`]) and each pass damped by a scalar gate ([`LoopSpec::damp`]);
    /// a dense lead, then sigmoid-routed experts beside a shared one. Its program is
    /// `crates/gpu-glmloop`.
    GlmLoop,
    /// Ling 3.3 Flash (`bailingmoe3`): Kimi delta layers whose decay and output gate are full-rank
    /// projections, every eighth layer a latent attention over the pools its indexer keeps, a dense
    /// lead, then a group-limited sigmoid router beside a shared expert. No program runs it yet.
    Ling33,
}

impl Arch {
    /// The `general.architecture` string the architecture is named by. A file
    /// may spell it otherwise: a `glm5-next` file reads as [`Arch::Glm5Next`],
    /// whose name is `glm5next`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Arch::Deepseek41 => "deepseek41",
            Arch::Deepseek4 => "deepseek4",
            Arch::Qwen3Moe => "qwen3moe",
            Arch::Qwen35Moe => "qwen35moe",
            Arch::Qwen35 => "qwen35",
            Arch::Qwen4Exp => "qwen4exp",
            Arch::Glm5Next => "glm5next",
            Arch::MiMo2 => "mimo2",
            Arch::MiniMaxM3 => "minimax-m3",
            Arch::NemotronH => "nemotron_h",
            Arch::NemotronHMoe => "nemotron_h_moe",
            Arch::SolarOpen2 => "solar-open2",
            Arch::Raon1 => "raon1",
            Arch::GemmaEmbedding => "gemma-embedding",
            Arch::GemmaEmbedding2 => "gemma-embedding2",
            Arch::Flint => "flint",
            Arch::ExaoneMoe => "exaone-moe",
            Arch::MuseSpark => "muse-spark",
            Arch::MuseGlimmer => "muse-glimmer",
            Arch::Llama => "llama",
            Arch::Qwen3 => "qwen3",
            Arch::Lfm3 => "lfm3",
            Arch::MistralLarge4 => "mistral-large4",
            Arch::KimiK3 => "kimi-k3",
            Arch::Hy4 => "hy_v4_flash",
            Arch::Inkling2 => "inkling2",
            Arch::Ernie55 => "ernie5_5",
            Arch::Ergo => "ergo",
            Arch::NemotronDecision => "mistral3",
            Arch::Mistral5 => "mistral5",
            Arch::GlmLoop => "glm_loop",
            Arch::Ling33 => "bailingmoe3",
        }
    }
}

/// One layer: its token mixer, its feed-forward block, how its output joins
/// the residual, and what else it runs.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerSpec {
    pub mixer: Mixer,
    pub ffn: Ffn,
    pub residual: Residual,
    /// Empty but for the layers that carry one.
    pub extras: Vec<Extra>,
}

impl LayerSpec {
    /// Whether this layer writes the compressed rows it (and later layers) read.
    #[must_use]
    pub fn owns_rows(&self) -> bool {
        self.latent()
            .and_then(|a| a.compress.as_ref())
            .is_some_and(|c| matches!(c.rows, Source::Own(_)))
    }

    /// Whether this layer writes index keys.
    #[must_use]
    pub fn owns_keys(&self) -> bool {
        matches!(
            self.latent().and_then(|a| a.select.as_ref()),
            Some(Selector::StreamTopK {
                keys: Source::Own(_),
                ..
            })
        )
    }

    /// The layers whose compressed rows, index keys and top-k list layer `l`
    /// (this one) reads, `Own` resolved to `l`; `None` for a layer that reads
    /// no selected stream.
    #[must_use]
    pub fn sources(&self, l: LayerIdx) -> Option<[LayerIdx; 3]> {
        let a = self.latent()?;
        let c = a.compress.as_ref()?;
        let Some(Selector::StreamTopK { keys, list, .. }) = a.select.as_ref() else {
            return None;
        };
        Some([c.rows.layer(l), keys.layer(l), list.layer(l)])
    }

    /// The latent mixer, if this layer's mixer is one.
    #[must_use]
    pub fn latent(&self) -> Option<&Latent> {
        match &self.mixer {
            Mixer::Latent(a) => Some(a),
            _ => None,
        }
    }

    /// The routed mixture, if this layer's feed-forward block is one.
    #[must_use]
    pub fn moe(&self) -> Option<&Moe> {
        match &self.ffn {
            Ffn::Moe(m) => Some(m),
            Ffn::Dense { .. } => None,
        }
    }
}

/// How a layer mixes positions.
#[derive(Clone, Debug, PartialEq)]
pub enum Mixer {
    Gqa(Gqa),
    Latent(Latent),
    DeltaRule(DeltaRule),
    /// A Mamba-2 mixer: a short conv, then a selective scan of [`Mamba2::n_heads`]
    /// heads of [`Mamba2::head_dim`] values in [`Mamba2::n_groups`] groups.
    Mamba2(Mamba2),
    /// A gated short convolution: `C ⊙ conv(B ⊙ x)` over the projection's three chunks.
    ShortConv(ShortConv),
    /// Inkling 2's attention: grouped-query heads whose score path carries the positions through
    /// a learned relative-position bias ([`RelBias`]).
    RelBias(RelBias),
    /// This layer has no token mixer. Its feed-forward block is the layer.
    None,
}

impl Mixer {
    /// The mixer's kind as a refusal names it.
    #[must_use]
    pub fn what(&self) -> &'static str {
        match self {
            Mixer::Gqa(_) => "a GQA mixer",
            Mixer::Latent(_) => "a latent-attention mixer",
            Mixer::DeltaRule(_) => "a delta-rule mixer",
            Mixer::Mamba2(_) => "a Mamba-2 mixer",
            Mixer::ShortConv(_) => "a short-conv mixer",
            Mixer::RelBias(_) => "a relative-position bias mixer",
            Mixer::None => "no token mixer",
        }
    }
}

/// Inkling 2's attention, from llama.cpp's `src/models/inkling2.cpp` (the line numbers below are
/// that file's): grouped-query heads, no rope — nothing turns a value, the positions enter the
/// score path (line 68) — and beside the score path a fixed epilogue:
///
/// - The score path: a `d_rel`-value r row a head, projected from the attention input
///   (`attn_rel`, line 402), channel-scaled by `attn_rel_clip` then L2-clipped whole-row at
///   `rel_clip` (lines 407, 197-209), projected onto a learned bias-vs-distance bank
///   (`attn_rel_bias`, `extent` values a head — the layer's window on a windowed layer, else
///   `attention.relative_extent`, line 122), gathered by key distance and added to the logits
///   (lines 427-436). q is channel-scaled by `attn_q_clip` then L2-clipped at `qk_clip`; k is
///   L2-clipped at `qk_clip`; the clip's norm carries a `1e-6` bias (lines 404-405, 203-204). V
///   is RMS-normed per head with no gain, always (line 406). On a windowless layer q and r are
///   multiplied by `1 + alpha·ln(max(1, (pos+1)/floor))` (lines 293-296, 409-412).
/// - The softmax denominator gains a zero column: a per-(head, query) sink logit t from
///   `attn_sink_proj` (line 424) gives `exp(s − t)/(1 + Σexp(s − t))` (lines 429-438) — a
///   projection's, not the static per-head sink `attn_sinks` is.
/// - The windowless layers' inputs: q, k and v are each normed by their own input norm
///   (`attn_{q,k,v}_inp_norm`) and read their own mix of the banked blocks; a windowed layer
///   shares one `attn_norm` (lines 145-154, 386-393).
/// - The short convolutions (`taps` taps, causal, depthwise, with a residual; lines 241-283): on
///   k and v before the cache, on the attention output after `attn_output`, and the same taps on
///   the feed-forward block's output (`ffn_post_conv`) — the layer carries all four, one
///   recurrent state buffer of the last `taps − 1` inputs over `2·kv + 2·hidden` channels a
///   cache slot (lines 70-87). A windowless layer's k and v convs add input-dependent per-head
///   taps (`attn_{k,v}_conv_proj`, `dynamic`); every conv's output scales by
///   `1/√((dynamic ? 2 : 1)·taps + 1)` (line 282).
/// - The attention output is gated by a projection of the layer input (`attn_gate`, one value a
///   query-head channel, line 444): [`OutGate::Proj`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelBias {
    /// `attention.head_count`.
    pub heads: u32,
    /// `attention.head_count_kv`.
    pub kv_heads: u32,
    /// `attention.key_length`, the value width too.
    pub head_dim: u32,
    /// `attention.sliding_window` on a windowed layer (`attention.sliding_window_pattern`);
    /// `None`: the layer attends every position.
    pub window: Option<u32>,
    /// The gate on the attention output.
    pub out_gate: OutGate,
    /// `attention.relative_length` (`d_rel`): values a head of the r projection.
    pub d_rel: u32,
    /// `attention.relative_extent`: the windowless layers' bias-bank width.
    pub extent: u32,
    /// `attention.qk_clip`: q's and k's whole-row L2 threshold.
    pub qk_clip: f32,
    /// `attention.relative_clip`: r's whole-row L2 threshold.
    pub rel_clip: f32,
    /// `attention.log_scale_floor`: the windowless layers' log-scaled positions' floor.
    pub log_floor: u32,
    /// `attention.log_scale_alpha`: the windowless layers' log-scaled positions' factor.
    pub log_alpha: f32,
    /// `shortconv.l_cache`: the taps of the four short convolutions.
    pub taps: u32,
    /// The k and v convs' taps are input-dependent per head (`attn_{k,v}_conv_proj`): a
    /// windowless layer's.
    pub dynamic: bool,
}

/// A Mamba-2 mixer. The widths are the header's `ssm.*` keys, and the two
/// products the input projection and the conv are built at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mamba2 {
    /// `ssm.inner_size`.
    pub d_inner: u32,
    /// `ssm.state_size`.
    pub d_state: u32,
    /// `ssm.time_step_rank`: the scan's heads.
    pub n_heads: u32,
    /// `d_inner / n_heads`.
    pub head_dim: u32,
    /// `ssm.group_count`.
    pub n_groups: u32,
    /// `ssm.conv_kernel`.
    pub d_conv: u32,
    /// Input-projection columns: `2 * d_inner + 2 * n_groups * d_state + n_heads`.
    pub d_in_proj: u32,
}

/// A gated short-convolution mixer. The input projection writes three chunks of `hidden` values,
/// `B | C | x` in that order; the mixer's output is `C ⊙ conv(B ⊙ x)`, the conv causal and
/// depthwise (one filter of `taps` values per channel, the oldest tap first), with no bias and
/// no activation. The output projection follows outside the mixer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortConv {
    /// `shortconv.l_cache`: the filter's taps, the current position's among them.
    pub taps: u32,
}

/// Grouped-query attention.
#[derive(Clone, Debug, PartialEq)]
pub struct Gqa {
    /// `attention.head_count`: query heads.
    pub heads: u32,
    /// `attention.head_count_kv`; `heads` is a multiple of it.
    pub kv_heads: u32,
    /// `attention.key_length`: key and score values per head.
    pub head_dim: u32,
    /// `attention.value_length`: value values per head; equal to `head_dim`
    /// in every architecture but MiMo-V2's, whose value projection writes a
    /// narrower head.
    pub value_dim: u32,
    pub rope: Rope,
    /// A per-head RMS gain on q and k before the rope.
    pub qk_norm: bool,
    /// A per-head gainless RMS norm on the heads' outputs, at the block
    /// norm's epsilon, before the output gate.
    pub o_norm: bool,
    /// The gate on the attention output; [`OutGate::None`]: the output is not gated.
    pub out_gate: OutGate,
    /// `None`: every position is attended.
    pub select: Option<Selector>,
    /// The raw positions attended; `None`: every position. An encoder's
    /// layers keep `None` and carry the reach in [`crate::EncoderSpec::reach`].
    pub window: Option<u32>,
    /// A per-head softmax sink (`attn_sinks`).
    pub sinks: bool,
    /// A multiplier on the attention's value rows; `None`: 1.
    pub value_scale: Option<f32>,
}

/// Where a GQA layer's output gate comes from; the attention output is multiplied by its sigmoid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutGate {
    /// No gate.
    None,
    /// `attn_q` also writes a per-head gate beside the query, interleaved with it.
    Packed,
    /// A projection of the layer input of its own (`attn_gate`), one value per query-head
    /// channel.
    Proj,
    /// A projection of the layer input of its own (`attn_gate`) with one value per query head:
    /// a head's gate multiplies every value of that head alike.
    ProjHead,
    /// A latent layer's: a projection of the layer's normed query latent of its own
    /// (`attn_gate`), one value per row the output projection reads. Under
    /// [`LatentOut::Plain`] those are the heads' outputs; under [`LatentOut::Grouped`] the
    /// `groups × rank` rows the grouped projection writes, the gate sitting between that
    /// projection and the final one.
    QLatent,
}

impl Gqa {
    /// Query heads per key and value head.
    #[must_use]
    pub fn group(&self) -> u32 {
        self.heads / self.kv_heads
    }
}

/// Latent attention: one latent row per position, shared by every head.
#[derive(Clone, Debug, PartialEq)]
pub struct Latent {
    /// `attention.head_count`.
    pub heads: u32,
    /// `attention.q_lora_rank`: the query latent's values. 0: the query is the
    /// hidden row's own projection, no query latent on the path.
    pub q_lora: u32,
    /// The cached row's values.
    pub latent: u32,
    pub up: LatentUp,
    /// `None`: no rope.
    pub rope: Option<Rope>,
    /// A per-head RMS norm on the query, without a gain.
    pub q_head_norm: bool,
    /// SSMax: every query value of head `h` is scaled by
    /// `s_h·ln(pos + 1) + b_h` (`attn_ssmax`), the whole cached-width row after
    /// its parts are joined, and the indexer's query by its own pair
    /// (`indexer.ssmax`, one per index head) — the same op, one code path.
    pub ssmax: bool,
    /// Key values beside the latent in the cached row, which no rope turns: shared by every head
    /// (`qk_rope_head_dim` of a model that rotates none). 0: the row is the latent alone.
    pub pe: u32,
    /// Who writes the cached rows this layer reads ([`Source::From`]:
    /// `attention.kv_source_map`, the layer stores nothing); the source's
    /// rope-ness is the reader's to hold equal.
    pub cache: Source<()>,
    /// The gate on the heads' outputs before the output projection; [`OutGate::Proj`] is a
    /// projection of the layer input of its own (`attn_gate`); [`OutGate::QLatent`] reads the
    /// normed query latent instead; [`OutGate::ProjHead`] is a projection of the layer input with
    /// one value a head. [`OutGate::Packed`] is not a latent layer's.
    pub out_gate: OutGate,
    pub out: LatentOut,
    /// The raw positions attended; `None`: every position.
    pub window: Option<u32>,
    /// A per-head softmax sink (`attn_sinks`).
    pub sinks: bool,
    /// `None`: no compressed stream.
    pub compress: Option<Compress>,
    /// `None`: no top-k — the whole compressed stream, or every position.
    pub select: Option<Selector>,
}

/// How the latent becomes each head's key and value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatentUp {
    /// The latent is each head's key and value.
    KeqV,
    /// Absorbed up-projections: `qk` and `v` values per head.
    Absorbed { qk: u32, v: u32 },
}

/// How the heads' outputs become the layer's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatentOut {
    /// `groups` blocks of the head outputs, each to `rank` values, then to `hidden`.
    Grouped { groups: u32, rank: u32 },
    /// One projection of every head's output to `hidden`.
    Plain,
}

/// A compressed stream a latent layer attends.
#[derive(Clone, Debug, PartialEq)]
pub struct Compress {
    /// Tokens pooled into one row, above 0.
    pub ratio: u32,
    /// Who writes the rows.
    pub rows: Source<Compressor>,
}

/// A compressor a layer owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Compressor {
    /// It pools with scores (`…_gate`).
    pub gated: bool,
    /// It adds a position table to the scores (`…_ape`).
    pub ape: bool,
    /// Its groups overlap: it projects to two rows' width.
    pub overlap: bool,
}

/// Who writes what a layer reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source<T> {
    /// This layer writes it.
    Own(T),
    /// An earlier layer's `Own`.
    From(LayerIdx),
}

impl<T> Source<T> {
    /// The writing layer, `l` being the reader.
    #[must_use]
    pub fn layer(&self, l: LayerIdx) -> LayerIdx {
        match self {
            Source::Own(_) => l,
            Source::From(s) => *s,
        }
    }
}

/// How a latent layer picks the compressed rows it attends.
#[derive(Clone, Debug, PartialEq)]
pub enum Selector {
    /// A top-k over index keys, one per compressed row of the layer's stream,
    /// or one per raw position where the layer compresses nothing
    /// ([`Latent::compress`] `None`).
    StreamTopK {
        /// `attention.indexer.head_count`.
        heads: u32,
        /// `attention.indexer.key_length`: values per key.
        d: u32,
        /// `attention.indexer.top_k`: rows kept per query.
        k: u32,
        /// Who writes the index keys.
        keys: Source<IndexKeys>,
        /// Who scores and keeps the list.
        list: Source<()>,
        /// `None`: every row is a candidate.
        candidates: Option<Candidates>,
    },
    /// A top-k over pooled keys of the raw positions.
    TokenPool {
        heads: u32,
        d: u32,
        /// Tokens kept: `top_k / pool` pools and a `pool − 1` tail.
        top_k: u32,
        /// Tokens per pooled key.
        pool: u32,
        rule: PoolRule,
    },
    /// A top-k of blocks of the raw positions: every position's key is scored
    /// against each index head, a block scores the largest of its positions'
    /// scores, and the query's own block is kept inside the `top_k`. Each key
    /// head selects on its own, and the keys are RMS-normed and rotated.
    BlockMax {
        /// `attention.indexer.head_count`: index heads, one for each key head.
        heads: u32,
        /// `attention.indexer.key_length`: values per index head and key.
        d: u32,
        /// `attention.indexer.top_k`: blocks kept, the query's own among them.
        top_k: u32,
        /// `attention.indexer.block_size`: positions a block holds.
        block: u32,
        /// `attention.indexer.local_blocks`: blocks, the query's own first,
        /// kept whatever they score.
        local: u32,
        /// The rotation of the index query and key.
        rope: Rope,
    },
}

/// How a token-pool selector makes a pool's key and scores it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PoolRule {
    /// The pool's key a learned convex mix of its members' keys, a LayerNorm
    /// with a gain and a bias (epsilon `key_eps`) on it, no rope, the heads'
    /// scores weighed by a learned projection.
    Learned { key_eps: f32 },
    /// The pool's key the mean of its members' raw keys, an RMS gain norm on
    /// it and on each query, both rotated by `rope` (the key at its pool's
    /// first position), the heads' rectified scores summed.
    Mean { rope: Rope },
    /// The pool's key a softmax-weighted sum of its members' projected keys (the members' scores a
    /// projection of the member key plus a position table), RMS-normed with a gain at `key_eps` and
    /// rotated by `rope` at the pool's first position; the query rotated by the same rope on its
    /// trailing dims, the heads' rectified scores weighed by a learned projection of the layer
    /// input. The query's own pool is kept inside the top-k whatever it scores.
    Gated { key_eps: f32, rope: Rope },
    /// The pool's key a softmax-weighted sum of its members' projected keys, the members' scores a
    /// second projection of the layer input plus a position table, a channel each on its own; then a
    /// LayerNorm with a gain and a bias at `key_eps`, then `rope` at the pool's first position, which
    /// turns `rope.dims` values of each index head (the file's first; a body whose kernels turn a
    /// head's last moves the file's rows at load). The query is turned by the same rope at its own
    /// position, the heads' rectified scores weighed by a learned projection of the layer input.
    /// Whole pools alone compete, `top_k / pool` of them; the query's own unfinished pool is read
    /// beside them, outside the budget.
    GatedLayerNorm { key_eps: f32, rope: Rope },
}

/// Where a layer's index keys come from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IndexKeys {
    /// Projected from the pooled latent rows.
    FromRows,
    /// Pooled from the layer input by the indexer's own compressor.
    Compressor(Compressor),
    /// Projected from the layer input over the raw positions: the projection
    /// of the input, a LayerNorm with a gain and a bias on it (at `norm_eps`,
    /// `attention.layer_norm_epsilon`), the layer's own [`Latent::rope`]
    /// turning `dims` values of each head (the file's first `dims`; V4.1's
    /// index keys turn theirs at the head's tail, so a body moves the file's
    /// leading rope rows there before use; none on a layer whose rope is
    /// `None`), then the Hadamard rotation, the
    /// keys stored f16 — DeepSeek's
    /// lightning index keys, one per position. The scoring query is the same
    /// form: the LayerNorm-normed input projected by the indexer's own
    /// `attn_q_b`.
    FromInput {
        /// The LayerNorm's epsilon on the key.
        norm_eps: f32,
    },
}

/// A two-level candidate pool: the blocks another layer's index scores rank first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidates {
    /// The layer whose index scores pick the blocks.
    pub source: LayerIdx,
    /// Blocks kept.
    pub blocks: u32,
    /// Compressed rows per block.
    pub block: u32,
}

/// A delta-rule linear-attention layer.
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaRule {
    pub kind: DeltaKind,
    pub k_heads: u32,
    pub v_heads: u32,
    /// Values per key and value head.
    pub d: u32,
    /// Causal depthwise conv taps.
    pub conv: u32,
}

/// Which delta rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DeltaKind {
    /// A scalar decay per value head, one conv over q|k|v, the output gated by z.
    Gdn { khead_map: KHeadMap, gate: GdnGate },
    /// A per-channel decay, a conv per q, k and v, the output gated. `gate` is
    /// how the decay is made, `beta_scale` the scale on `sigmoid(b_proj x)`.
    Kda { gate: KdaGate, beta_scale: f32 },
    /// A Kda decay and conv with an erase gate `sigmoid(b)` apart from the write gate
    /// `sigmoid(b + w)` (a value scale `exp(logsigmoid(b + w) - logsigmoid(b))`, `w` the
    /// per-head `ssm_rda` projection), the output gated by a full-width projection of its own
    /// (`ssm_g`) after a per-head RMS norm. `gate` is how the decay is made.
    Rda { gate: KdaGate },
    /// A Kda decay and conv whose output gate is one full-width projection of its own (`ssm_g`)
    /// in place of the low-rank pair: the heads' output is RMS-normed per head, then multiplied
    /// by `sigmoid(ssm_g x)`. The write gate is `sigmoid(ssm_beta x)`, unscaled. `gate` is how
    /// the decay is made.
    KdaFullGate { gate: KdaGate },
    /// [`DeltaKind::KdaFullGate`] whose decay is one full-width projection too (Ling 3.3's
    /// `no_kda_lora`): neither the decay nor the output gate goes through a low-rank pair.
    KdaFullRank { gate: KdaGate },
    /// Gated DeltaProduct (Mistral 5): `steps` delta-rule updates a token, each with its own key,
    /// value and write strength, under one per-head decay `-exp(A_log)·softplus(x + dt_bias)`; a
    /// conv per q, k and v; the heads' output RMS-normed per head and gated by `silu(z)`.
    Gdp { steps: u32 },
}

/// How a KDA layer's decay gate is made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KdaGate {
    /// `g = lower_bound * sigmoid(exp(A_log) * (x + dt_bias))`, `lower_bound`
    /// below 0 (GLM-5.3-Flash).
    Sigmoid { lower_bound: f32 },
    /// `g = -exp(A_log) * softplus(x + dt_bias)`, unbounded (Solar-Open2).
    Softplus,
}

/// The activation of z that gates a GDN layer's normed output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnGate {
    Silu,
    Sigmoid,
}

/// Which key head a value head reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KHeadMap {
    /// Value head `j` reads key head `j mod k_heads`.
    Tiled,
}

/// A rotary position embedding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rope {
    pub mode: RopeMode,
    /// Values rotated per head.
    pub dims: u32,
    /// The base of θ.
    pub base: f32,
    /// `None`: plain rope.
    pub yarn: Option<Yarn>,
    /// `rope_freqs.weight`, `dims / 2` factors: pair `i`'s frequency is divided by factor `i`
    /// (ggml's `freq_factors`), so a pair with a very large factor turns nothing; `false`: no
    /// factors.
    pub factors: bool,
}

/// How a rope pairs a head's values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeMode {
    /// GPT-J pairs over the last `dims` values; with `dims == head_dim` it is
    /// llama's NORM rope, pairs `(2i, 2i + 1)` over the whole head.
    NormTail,
    /// NeoX halves over the first `dims` values.
    Neox,
    /// NeoX halves, pair `i`'s position taken from its section's axis.
    Imrope { sections: [u32; 4] },
    /// No value is rotated.
    None,
}

/// YaRN's parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yarn {
    pub factor: f32,
    /// The original context, positions.
    pub orig_ctx: u32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    /// The net factor on the rotated values — ggml's `mscale`, the product of
    /// the `attn_factor` the caller passes and YaRN's own `1 + 0.1·ln factor`:
    /// the reader states the value the whole recipe applies, so no consumer
    /// works an `attn_factor` out again. A model that runs YaRN without
    /// magnitude scaling states 1.
    pub magnitude: f32,
}

/// A layer's feed-forward block.
#[derive(Clone, Debug, PartialEq)]
pub enum Ffn {
    /// `feed_forward_length` values.
    Dense {
        ff: u32,
        act: Act,
    },
    Moe(Moe),
}

/// A routed mixture of experts.
#[derive(Clone, Debug, PartialEq)]
pub struct Moe {
    /// `expert_count`.
    pub experts: u32,
    /// `expert_used_count`.
    pub top_k: u32,
    /// `expert_feed_forward_length`: one expert's values.
    pub expert_ff: u32,
    /// `moe_latent_size`: the routed experts read and write this many values,
    /// the layer's input projected down to it before them and their weighted
    /// sum projected back up after (the stems are the file's: `ffn_latent_*`
    /// or `ffn_routed_*`); `None`: they read and write the hidden row.
    pub latent: Option<u32>,
    /// `ffn_pre_exp_norm`: a weighted RMS norm on the experts' input — the
    /// latent, when they run in one — at the block norm's epsilon; `false`:
    /// the projection's output is their input.
    pub pre_exp_norm: bool,
    /// `ffn_post_exp_norm`: the norm on the experts' output before the router's
    /// weights apply, and where its gain lies (a value a channel of the layer,
    /// or one a channel of each expert); `None`: no norm.
    pub post_exp_norm: Option<PostExpNorm>,
    /// `ffn_routed_norm`: the routed experts' weighted sum (the latent row, when they run in one)
    /// through a weighted RMS norm at the block norm's epsilon, before the up projection;
    /// `false`: no norm.
    pub sum_norm: bool,
    /// The routed experts' activation.
    pub act: Act,
    pub router: Router,
    /// `None`: no shared expert.
    pub shared: Option<Shared>,
}

/// The norm on a routed mixture's experts before the router's weights apply: whose output one
/// norm sees, in which order its gain applies, and at which epsilon. The two orders are
/// different computations (the RMS of a scaled row is not the scaled RMS), and the gain's shape
/// with them, so a program runs one or the other (llama.cpp `src/llama-graph.cpp:2771-2785`,
/// whose Ergo branch is the second).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PostExpNorm {
    /// gpt-oss's and Muse Spark's: the experts' aggregated output — the weighted sum — is scaled
    /// by the layer's one gain (`ffn_post_exp_norm`, a value a channel), then normalized at `eps`.
    ScaledSum { eps: f32 },
    /// Ergo's: each expert's own output is normalized at `eps`, then scaled by that expert's row
    /// of the gain (`ffn_post_exp_norm`, a value a channel and an expert), before the router's
    /// weights apply.
    PerExpert { eps: f32 },
}

impl PostExpNorm {
    /// The epsilon of the norm, of either order.
    #[must_use]
    pub const fn eps(self) -> f32 {
        match self {
            PostExpNorm::ScaledSum { eps } | PostExpNorm::PerExpert { eps } => eps,
        }
    }
}

/// How a token picks and weighs its experts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Router {
    pub score: Score,
    /// A selection bias (`exp_probs_b`) that steers the choice only.
    pub bias: bool,
    /// The divisor policy on the kept, unbiased scores before scaling.
    pub norm: RouterNorm,
    /// The factor on the kept weights.
    pub scale: f32,
    /// The experts come from a token table (`ffn_gate_tid2eid`).
    pub hash: bool,
    /// The choice is limited to the best groups of experts; `None` ranks all of them.
    pub groups: Option<RouterGroups>,
}

/// A group-limited choice (DeepSeek-V3's `group_limited_topk`): the experts are `count` equal runs
/// of ids, a group scores the sum of its two best selection values, and the kept experts come from
/// the `used` best groups alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouterGroups {
    /// `expert_group_count`.
    pub count: u16,
    /// `expert_group_used_count`.
    pub used: u16,
}

/// The normalization of the selected, unbiased router scores before scaling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterNorm {
    /// Keep each selected score unchanged.
    None,
    /// Divide by the selected-score sum, guarded by adding `1e-20`.
    SelectedSum,
    /// Flint's fixed policy: divide by `max(sum_selected, 2^-14)`, not an epsilon-added sum.
    SelectedSumFloor,
}

impl RouterNorm {
    /// Map the legacy normalization flag to its divisor policy.
    #[must_use]
    pub const fn from_legacy_bool(norm: bool) -> Self {
        if norm { Self::SelectedSum } else { Self::None }
    }
}

/// The router's score function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Score {
    SqrtSoftplus,
    Softmax,
    Sigmoid,
}

/// A shared expert every token runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shared {
    /// Hidden values.
    pub ff: u32,
    pub act: Act,
    /// Its output is multiplied by `σ(x · ffn_gate_inp_shexp)`.
    pub sigmoid_gate: bool,
    /// Its output goes through a weighted RMS norm at `eps` — the norm first, then the gain
    /// `ffn_post_shexp_norm` — before it joins the routed sum (Ergo); `None`: no norm.
    pub out_norm: Option<f32>,
}

/// An activation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    /// `None`: `silu(g)·u`. `Some(L)`: `min(silu(g), L)·clamp(u, ±L)`; an `L`
    /// of at most 1e-6 clamps nothing.
    SwiGlu { limit: Option<f32> },
    /// `silu(min(g, L))·clamp(u, ±L)`: the gate is clamped from above before the
    /// activation, the up path on both sides (ggml's `ggml_swiglu_clamp`); an `L`
    /// of at most 1e-6 clamps nothing.
    SwiGluGateFirst { limit: f32 },
    /// `relu(x)^2`, with no gate.
    ReluSqr,
    /// `gelu(g)·u`, GELU in its tanh form.
    GeGlu,
    /// `swigluoai`: with `x = min(g, limit)` and `y = clamp(u, ±limit)`,
    /// `x·sigmoid(alpha·x)·(y + 1)`. The gate is clamped from above only,
    /// before the sigmoid, and the up path carries a unit offset.
    SwigluOai { alpha: f32, limit: f32 },
    /// `situ`: `gate_beta·tanh(g/gate_beta)·sigmoid(g) · value_beta·tanh(u/value_beta)`; both
    /// betas are above 0 and finite.
    Situ { gate_beta: f32, value_beta: f32 },
    /// `relu(scale·tanh(x/scale))^2`, with no gate: the squared ReLU of the input soft-clamped to
    /// `±scale` (Mistral 5's `clamped_relu2`); `scale` is above 0 and finite.
    ReluSqrClamp { scale: f32 },
}

impl Act {
    /// The activation as a refusal names it.
    #[must_use]
    pub fn what(self) -> &'static str {
        match self {
            Act::SwiGlu { .. } => "SwiGLU",
            Act::SwiGluGateFirst { .. } => "gate-first SwiGLU",
            Act::ReluSqr => "squared ReLU",
            Act::GeGlu => "GELU GLU",
            Act::SwigluOai { .. } => "swigluoai",
            Act::Situ { .. } => "situ",
            Act::ReluSqrClamp { .. } => "clamped squared ReLU",
        }
    }

    /// The clamp the combine kernels take: 0, the plain combine, when the
    /// activation has no limit, else the limit. Only SwiGLU has a clamp; a
    /// caller matches on [`Act`] and refuses the other arms by name.
    #[must_use]
    pub fn swiglu_limit(self) -> f32 {
        match self {
            Act::SwiGlu { limit } => limit.unwrap_or(0.0),
            other => panic!("{} has no SwiGLU clamp", other.what()),
        }
    }
}

/// How a layer's outputs join the residual.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Residual {
    Plain,
    /// A wide residual of `streams` rows a token (Mistral 5's): each sublayer reads one row as the
    /// softmax of its `read_logit` over the streams, normed, and writes its output back into every
    /// stream through its `write_logit` and a per-stream retention `sigmoid(retention_logit)`
    /// bounded by the model's `max_forget`; the readout reads the streams once more.
    Wide {
        streams: u32,
    },
    /// The owning spec's [`HcSpec`].
    Hc,
    /// Per-channel α·stream + β·branch (`attn_resid_alpha`/`beta`,
    /// `ffn_resid_alpha`/`beta`): each sublayer's output is normalized at
    /// `eps` before it joins — the attention's weightlessly, the
    /// feed-forward's scaled by its `post_ffw_norm` weight then normalized —
    /// and α² + β² = 1 per channel, resolved at conversion.
    AlphaBeta {
        eps: f32,
    },
    /// A gated residual (Ergo's): each sublayer's output goes through its own weighted RMS norm
    /// at `eps` — the norm first, then its gain (`post_attention_norm` for the mixer,
    /// `post_ffw_norm` for the feed-forward block) — and joins the stream by
    /// `x ← scale ⊙ x + gain ⊙ rms_norm(out)`: the stream itself is scaled per channel, by
    /// `attn_resid_scale` or `ffn_resid_scale`. The checkpoint's one gate vector `w` a sublayer
    /// gives both: the gain carries `σ(w)`, and the scale is
    /// `sqrt(1 + σ(w))·exp(−½·softplus(w))`, whose square added to the first's is 1. A converter
    /// folds the two once (llama.cpp `conversion/ergo.py`, `modify_tensors`), so the file states
    /// both rows and the reader derives nothing.
    Gated {
        eps: f32,
    },
    /// Each sublayer's output goes through its own weighted RMS norm at `eps` before it joins
    /// the stream: `x += add[i] · gain ⊙ rms_norm(out)`, `i` 0 for the mixer (`post_attention_norm`)
    /// and 1 for the feed-forward block (`post_ffw_norm`).
    Sandwich {
        eps: f32,
        add: [f32; 2],
    },
    /// The owning spec's [`HcSpec`] with sandwich norms: each sublayer's output goes through its
    /// own weighted RMS norm at `eps` (`post_attention_norm` for the mixer, `post_ffw_norm` for the
    /// feed-forward block) before the hyper-connection's post mix adds it to the streams.
    HcSandwich {
        eps: f32,
    },
    /// Cross-layer residual attention over banked block inputs. Every `block`-th layer
    /// (`l % block == 0`) pushes its raw input onto a bank, and its running sum restarts from
    /// the mixer's output alone. Each sublayer reads, in place of the running sum, the softmax
    /// mix of the banks and the running sum, scored by `rms_norm(row) · score` summed over the
    /// row (`attn_res_score`, `ffn_res_score`) at the spec's `rms_eps`, where an empty bank
    /// reads the running sum unmixed. One more mix by `output_res_score` precedes the final
    /// norm.
    AttnRes {
        block: u32,
    },
    /// Cross-layer residual attention over banked block inputs, the mix of Inkling 2 (llama.cpp's
    /// `src/models/inkling2.cpp:212-225, 449-460, 489`): every `block`-th layer closes its
    /// residual stream onto the bank and starts a fresh one, mid-block layers adding normally.
    /// Each sublayer reads, in place of the running sum, the softmax mix of the banked states and
    /// the running sum: every state RMS-normed at a fixed `1e-6` (not the file's epsilon),
    /// scored against `queries` learned query rows (`attn_res_query` — one on a windowed layer,
    /// three on a windowless one, where q, k and v each read their own mix) at the scale
    /// `1/√hidden`, and the mix sums the normed states. The feed-forward block reads its own
    /// one-row query (`ffn_res_query`) after the block residual joins, and one more one-row mix
    /// (`output_res_query`) precedes the final norm.
    AttnResMix {
        block: u32,
        /// The attention mix's query rows: 1 or 3 by the layer's kind.
        queries: u32,
    },
}

/// Hyper-connections: the residual carried in several streams.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HcSpec {
    /// `hyper_connection.count`.
    pub streams: u32,
    pub kind: HcKind,
}

/// How a sublayer reads the streams and writes its output back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HcKind {
    /// Manifold-constrained: pre, post and comb mixes from one projection of
    /// the streams, the comb made doubly stochastic by Sinkhorn rounds.
    Mhc {
        /// `hyper_connection.sinkhorn_iterations`.
        sinkhorn: u32,
        /// `hyper_connection.epsilon`: the floor on the mixes.
        eps: f32,
        mix: HcMix,
        collapse: Collapse,
    },
    /// [`HcKind::Mhc`] with the streams' RMS factor `1 / (sqrt(mean) + rms_eps)` where `Mhc` takes
    /// `1 / sqrt(mean + rms_eps)`, at the spec's `rms_eps`: the same mixes, the same Sinkhorn
    /// rounds, the same floor `eps`.
    MhcRoot {
        /// `hyper_connection.sinkhorn_iterations`.
        sinkhorn: u32,
        /// `hyper_connection.epsilon`: the floor on the mixes.
        eps: f32,
        mix: HcMix,
        collapse: Collapse,
    },
    /// Chart-constrained (Raon_mHC): pre, post and a Helmert-chart residual mix from one
    /// projection of the streams scaled by their RMS, every sublayer its own mix. The residual
    /// mix is `(1 - g) I + g Phi` with `g = sigmoid(eta)` and `Phi` the doubly stochastic point
    /// of the chart; the post mix is `magnitude · sigmoid(..)`.
    Chart {
        /// `hyper_connection.epsilon`: added to the streams' mean square.
        eps: f32,
        /// `hyper_connection.magnitude`: the post mix's factor.
        magnitude: f32,
        collapse: Collapse,
    },
    /// Identity-comb (Hy4-flash): pre and post mixes from one projection of the streams scaled by
    /// their RMS, every sublayer its own mix, and no comb: the residual passes unmixed,
    /// `out_i = residual_i + post_i · x`. The pre mix is `sigmoid(..) + eps`, the post mix
    /// `magnitude · sigmoid(..) + eps`; `collapse` folds the streams for the head.
    Identity {
        /// `hyper_connection.epsilon`: added to both mixes.
        eps: f32,
        /// `hyper_connection.magnitude`: the post mix's factor.
        magnitude: f32,
        collapse: Collapse,
    },
    /// Gated-residual: the sublayer's input the mean of the normed streams,
    /// each gated elementwise by a sigmoid through a `rank`-value bottleneck,
    /// its output added to each stream by a scalar sigmoid gate; no mix
    /// between streams. A trained head of the same form (`output_hc_*`)
    /// collapses them.
    Gated {
        /// `hyper_connection.low_rank`.
        rank: u32,
    },
}

/// Which mix a sublayer folds its input by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HcMix {
    /// The previous sublayer's.
    Lagged,
    /// Its own.
    Own,
}

/// How the streams become one before the output norm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Collapse {
    /// With the last FFN's unused mix.
    LastMix,
    /// Their unweighted mean.
    Mean,
    /// With a trained head (`output_hc_*`).
    Head,
}

/// What a layer runs besides its mixer and feed-forward block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extra {
    Engram,
    /// A per-layer n-gram embedding, before the layer's attention mix.
    Ple,
}

/// The n-gram embedding dimensions: every site's rows are gathered by a hash
/// of the token's last n-grams, `heads` rows per n-gram size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngramSpec {
    /// `engram.head_count`, `ple.heads_per_ngram`: rows per n-gram size.
    pub heads: u32,
    /// `engram.max_ngram_size`, `ple.ngram_size`: n-grams of 2 to this many tokens.
    pub max_ngram: u32,
    /// `engram.key_length`, `embedding_length_per_layer_input`: values per gathered row.
    pub key_length: u32,
    pub rule: NgramRule,
}

/// What a site hashes and what it does with the rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NgramRule {
    /// Token ids through the file's token map, the window before the start
    /// padded with the file's pad id; the gated value added to every stream.
    Engram,
    /// [`NgramRule::Engram`]'s ids with dead tokens: a token outside the file's token map or at an
    /// embedding position reads the mapped pad id, and a token whose own id is dead adds nothing.
    /// The gate reads each row through a norm and a fused key and value projection, and the added
    /// value is gated per stream and scaled by a gain; the site runs before the layer's mixer.
    EngramMasked,
    /// Raw token ids; an `eos` in the window, or a position before the start,
    /// turns it and every older slot into `eos`. Each stream's gated value,
    /// normed, goes through a causal depthwise conv of `conv` taps `dilation`
    /// positions apart and a SiLU; the gated value and the conv's output are
    /// both added to that stream.
    Ple {
        /// `ple.eos_token_id`.
        eos: u32,
        /// `ple.image_token_id`: the id an image position hashes as; `None`
        /// when the file has none.
        image: Option<u32>,
        /// `ple.conv_kernel`.
        conv: u32,
        /// The n-gram size (the architecture's rule, no key).
        dilation: u32,
    },
}

/// What a chat front end needs of the model.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatSpec {
    /// `tokenizer.ggml.pre`.
    pub pre: String,
    /// `tokenizer.chat_template`; `None`: the file has none.
    pub template: Option<String>,
    /// `None`: no parser; a request with tools is refused by name.
    pub tools: Option<ToolFormat>,
    /// `None`: the output is not split.
    pub reasoning: Option<ReasoningFormat>,
}

/// A tool-call syntax.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolFormat {
    /// V4.1's `<｜DSML｜tool_calls>` blocks.
    Dsml,
    /// GLM's `<tool_call>NAME<arg_key>…</arg_key><arg_value>…</arg_value></tool_call>`.
    GlmXml,
    /// Qwen's `<tool_call><function=NAME><parameter=KEY>…</parameter>
    /// </function></tool_call>`, which MiMo-V2's template teaches.
    QwenXml,
    /// A call on tagged lines: `<|tool_call:start|>NAME`, one `<|tool_arg:start|>KEY<|tool_arg:value|>VALUE
    /// <|tool_arg:end|>` per argument, `<|tool_call:end|>`, which Solar-Open's template teaches.
    TagKv,
    /// Muse Spark's recipient protocol: a turn is `to=<recipient><|message|>` messages ended by
    /// `<|eom|>` (more follow) or `<|eot|>` (the turn's end), `to=self` the reasoning span and
    /// `to=<tool>` a call in ATEM markup (`<atem:function_calls>`).
    MuseSpark,
    /// Mistral's `[TOOL_CALLS]NAME[ARGS]{json}`, one markup per call with no
    /// call id and nothing between calls (Mistral Large 4's template).
    Mistral,
    /// Hy4-flash's call markup, and Hy4.1-flash's: GLM's key and value tags with the template's
    /// token suffix on every tag (one of two, by file) and a `<tool_calls>` wrapper around the calls.
    Hy4,
    /// Inkling 2's call blocks: the assistant turn is a list of blocks, each opened by
    /// `<|message_model|>` and closed by `<|end_message|>`, and a call is
    /// `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{…}}<|end_message|>`,
    /// the calls the last blocks of the turn. Its thinking is a block of its own
    /// ([`ReasoningFormat::INKLING`]).
    Inkling,
}

impl ToolFormat {
    /// The format a chat template's call markup spells, for the formats a
    /// description names from the template alone (`formats`' table). `None`:
    /// no such markup, so no parser is named for the file.
    #[must_use]
    pub fn of_template(template: &str) -> Option<ToolFormat> {
        formats::tool_of(template)
    }
}

/// The markup of [`ToolFormat::QwenXml`], spelled once: the template table
/// names a file's format by the markers its template teaches, and the
/// server's scanner reads a reply by the same strings.
pub mod function_xml {
    /// Opens a call.
    pub const CALL_OPEN: &str = "<tool_call>";
    /// Closes a call.
    pub const CALL_CLOSE: &str = "</tool_call>";
    /// Opens the call's function, its name to the `>` (`<function=NAME>`).
    pub const FUNCTION_OPEN: &str = "<function=";
    /// Closes the function.
    pub const FUNCTION_CLOSE: &str = "</function>";
    /// Opens a parameter, its name to the `>` (`<parameter=KEY>`).
    pub const PARAM_OPEN: &str = "<parameter=";
    /// Closes a parameter.
    pub const PARAM_CLOSE: &str = "</parameter>";
    /// Ends a value a template frames on lines of its own
    /// (`<parameter=KEY>\nVALUE\n</parameter>`): the newline before the tag
    /// and the one after it are the markup's own.
    pub const PARAM_VALUE_CLOSE: &str = "\n</parameter>\n";
}

/// A reasoning span syntax.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningFormat {
    /// The reasoning between two tags the model writes: `open` starts it and
    /// `close` ends it. The tags are in the model's vocabulary, so the
    /// description names them and the output parser reads them from it.
    ThinkSpan {
        open: &'static str,
        close: &'static str,
    },
    /// A reasoning span and then the answer in a section of its own: the model closes the
    /// span with `close`, opens the answer with `response_open` and ends it with
    /// `response_close`. The reasoning is between `open` and `close`; the answer is between
    /// the response tags, which are markup and never part of it. Each tag is the text its
    /// template writes (Kimi K3's `<|open|>think<|sep|>` …).
    ThinkThenResponse {
        open: &'static str,
        close: &'static str,
        response_open: &'static str,
        response_close: &'static str,
    },
}

impl ReasoningFormat {
    /// `<think>…</think>`: V4.1's, GLM's, Qwen's, MiMo's and Nemotron's.
    pub const THINK: ReasoningFormat = ReasoningFormat::ThinkSpan {
        open: "<think>",
        close: "</think>",
    };

    /// Inkling 2's thinking block: `<|content_thinking|>…<|end_message|>`, which the model opens
    /// behind its `<|message_model|>` header. The close is the end every block of the turn has.
    pub const INKLING: ReasoningFormat = ReasoningFormat::ThinkSpan {
        open: "<|content_thinking|>",
        close: "<|end_message|>",
    };

    /// Amazon Ergo's reasoning block: `<ctrl1>…<ctrl2>`, which every assistant turn of its
    /// chat template opens behind the `Assistant<ctrl0>` header, the answer following the close.
    pub const ERGO: ReasoningFormat = ReasoningFormat::ThinkSpan {
        open: "<ctrl1>",
        close: "<ctrl2>",
    };

    /// Mistral 5's thinking: `[THINK]…[/THINK]`, two special tokens (ids 34 and 35) the model
    /// writes itself at the start of an answer: the prompt ends at `[/INST]`.
    pub const MISTRAL: ReasoningFormat = ReasoningFormat::ThinkSpan {
        open: "[THINK]",
        close: "[/THINK]",
    };

    /// The tags of the reasoning span, of either format: what opens it and what ends it.
    #[must_use]
    pub const fn think(self) -> (&'static str, &'static str) {
        match self {
            ReasoningFormat::ThinkSpan { open, close }
            | ReasoningFormat::ThinkThenResponse { open, close, .. } => (open, close),
        }
    }

    /// The tags of the answer's own section, for a format that has one.
    #[must_use]
    pub const fn response(self) -> Option<(&'static str, &'static str)> {
        match self {
            ReasoningFormat::ThinkSpan { .. } => None,
            ReasoningFormat::ThinkThenResponse {
                response_open,
                response_close,
                ..
            } => Some((response_open, response_close)),
        }
    }

    /// The span a chat template opens (`formats`' table). `None`: the
    /// template opens no span, so the output is not split.
    #[must_use]
    pub fn of_template(template: &str) -> Option<ReasoningFormat> {
        formats::span_of(template)
    }
}

/// A draft, read to be paired with a target.
#[derive(Clone, Debug, PartialEq)]
pub enum DraftSpec {
    Block(BlockDraft),
    /// Boxed: the layer's description is several times a block draft's size.
    Mtp(Box<MtpDraft>),
}

/// A next-token (MTP) draft: one layer that reads the target's last hidden
/// state and the embedding of the token the target just emitted, and
/// proposes the token after it through the output matrix; its own output
/// state is the next step's hidden input.
#[derive(Clone, Debug, PartialEq)]
pub struct MtpDraft {
    pub source: MtpSource,
    /// The layer, described as a trunk layer is.
    pub layer: LayerSpec,
    /// The layer's `blk.` index in its file: `block_count` less
    /// `nextn_predict_layers`, the target trunk's length.
    pub index: LayerIdx,
    /// `embedding_length`; the target's too.
    pub hidden: u32,
    /// The target's too.
    pub vocab: u32,
    pub rms_eps: f32,
    /// The layer's hyper-connections; `None`: the layer is
    /// [`Residual::Plain`].
    pub hc: Option<HcSpec>,
    pub input: MtpInput,
    pub head_norm: MtpHeadNorm,
    pub head_rows: headpick::HeadSet,
}

/// Where an MTP layer's tensors are.
#[derive(Clone, Debug, PartialEq)]
pub enum MtpSource {
    /// In the target's own file.
    InFile {
        /// Its `blk.` index there.
        layer: LayerIdx,
    },
    /// In a draft file of its own.
    File {
        /// The first shard's full path: the file's identity.
        first_shard: std::path::PathBuf,
        /// The file's tensor bytes, the header excluded.
        bytes: u64,
        borrows: Borrows,
    },
}

/// Which of the target's tensors a draft file uses in place of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Borrows {
    /// `token_embd`.
    pub embedding: bool,
    /// `output`.
    pub head: bool,
}

/// Why a draft file is not of its target's checkpoint ([`same_checkpoint`]).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CheckpointMismatch {
    /// Both files name their checkpoint, and the names differ.
    #[error(
        "the draft file is of checkpoint {draft:?} and the target of {target:?}: a draft head \
         reads the hidden state of the checkpoint it was made from"
    )]
    Differs { target: String, draft: String },
    /// A file names no checkpoint, so nothing says whose it is.
    #[error("the {file} file has no `general.name`: its checkpoint is unknown")]
    Unnamed { file: &'static str },
}

/// Whether a draft file was made from the checkpoint its target is: the
/// `general.name` of each file (`None`: the key is absent), the names equal.
/// Two checkpoints of one architecture share every key and tensor shape but
/// this name, so no other check tells them apart; a file with no name is
/// refused, never taken for a match.
pub fn same_checkpoint(
    target: Option<&str>,
    draft: Option<&str>,
) -> Result<(), CheckpointMismatch> {
    let target = target.ok_or(CheckpointMismatch::Unnamed { file: "target" })?;
    let draft = draft.ok_or(CheckpointMismatch::Unnamed { file: "draft" })?;
    if target == draft {
        Ok(())
    } else {
        Err(CheckpointMismatch::Differs {
            target: target.to_string(),
            draft: draft.to_string(),
        })
    }
}

/// How an MTP layer's input is made. Every form norms the token's embedding
/// by `nextn.enorm` and the target's row by `nextn.hnorm`, joins them with
/// the embedding's half first, and projects the join by `nextn.eh_proj`
/// (`2 × hidden` values to `hidden`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpInput {
    /// The target's hyper-connection streams entering its output head, not
    /// collapsed: `hnorm` over all `streams × hidden` values as one row, then
    /// each stream joined and projected, one input stream per stream.
    Streams,
    /// The row the target's head reads, its streams collapsed and normed by
    /// the output norm: one row joined and projected.
    HeadRow,
    /// The target's last-layer row before its output norm, and the draft's
    /// own row before its head norm: the row the next step reads is taken
    /// ahead of the norm, and `hnorm` is the only norm it meets
    /// (MiMo-V2's graph).
    PreNorm,
}

/// What the MTP layer's row goes through before the output matrix, in place
/// of the target's own head norm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpHeadNorm {
    /// The layer's own gated-residual head (`nextn.hc_head_*`), of the
    /// target's `output_hc_*` form: it norms and collapses the streams.
    HcHead,
    /// The layer's own RMS gain: `nextn.shared_head_norm`, or MiMo-V2's
    /// `blk.N.layer_output_norm`.
    Rms,
}

/// A block draft: blocks of positions proposed in one pass from the
/// target's features.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockDraft {
    /// `embedding_length`; the target's too.
    pub hidden: u32,
    /// The target's too.
    pub vocab: u32,
    pub rms_eps: f32,
    pub hc: HcSpec,
    pub layers: Vec<LayerSpec>,
    /// `block_size`: positions of one pass, the seed included.
    pub width: u32,
    /// The feature is the mean of the hyper-connection streams entering each.
    pub target_layers: Vec<LayerIdx>,
    /// `tokenizer.ggml.mask_token_id`.
    pub mask_token: u32,
    /// `markov_w1`'s rows; no key carries it.
    pub markov_rank: u32,
}

impl ModelSpec {
    /// The first routed mixture: the one every routed layer of a file shares
    /// (the readers hold them to one count and width). `None`: no layer
    /// routes, the whole feed-forward side is dense.
    #[must_use]
    pub fn routed(&self) -> Option<&Moe> {
        self.layers.iter().find_map(LayerSpec::moe)
    }

    /// The first GQA layer's mixer: the head shape and rope the trunk's
    /// attention layers share. `None`: no layer attends.
    #[must_use]
    pub fn gqa(&self) -> Option<&Gqa> {
        self.layers.iter().find_map(|l| match &l.mixer {
            Mixer::Gqa(g) => Some(g),
            _ => None,
        })
    }

    /// Whether any layer's output gate is a projection of the layer input of its own
    /// ([`OutGate::Proj`]): the head-128 binding's scratch then holds the gate's rows and the
    /// attended rows gated by them.
    #[must_use]
    pub fn projects_out_gate(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(&l.mixer, Mixer::Gqa(g) if g.out_gate == OutGate::Proj))
    }

    /// The layers before the first routed one.
    #[must_use]
    pub fn dense_lead(&self) -> u32 {
        count_u32(self.layers.iter().take_while(|l| l.moe().is_none()).count())
    }

    /// The layers that route by a token table, in order.
    #[must_use]
    pub fn hash_layers(&self) -> Vec<LayerIdx> {
        self.indices(|l| l.moe().is_some_and(|m| m.router.hash))
    }

    fn indices(&self, pick: impl Fn(&LayerSpec) -> bool) -> Vec<LayerIdx> {
        (0..)
            .zip(&self.layers)
            .filter(|(_, l)| pick(l))
            .map(|(i, _)| i)
            .collect()
    }
}

/// A count this crate holds as `u32`; the readers refuse a file past it.
fn count_u32(n: usize) -> u32 {
    u32::try_from(n).expect("a layer count read from a u32 key")
}

#[cfg(test)]
mod tests {
    use super::{Act, CheckpointMismatch, LoopSpec, Visit, same_checkpoint, visits};

    const MOPD: &str = "MiMo-V2.6-Flash-MOPD";
    const RL: &str = "MiMo-V2.6-Flash-RL";

    /// The looped Mini's shape: 24 stored layers, the core [6, 18) three times —
    /// 48 visits, the reference's run order (the stem, the core's passes one after
    /// another, the coda), every visit a cache slot. A loopless trunk visits every
    /// layer once. Mutants: the coda run before the last pass, the visits counted
    /// without the core's repeats, a visit's pass numbered past its run.
    #[test]
    fn the_visits_are_the_reference_run_order() {
        let loop_ = LoopSpec {
            core_start: 6,
            core_end: 18,
            passes: 3,
            gate_rank: Some(64),
            damp: false,
            later_window: None,
        };
        let got = visits(24, Some(loop_));
        assert_eq!(got.len(), 48, "6 + 12*3 + 6 visits");
        let stem: Vec<Visit> = (0..6).map(|layer| Visit { layer, pass: 0 }).collect();
        let pass = |p: u32| {
            (6..18)
                .map(move |layer| Visit { layer, pass: p })
                .collect::<Vec<_>>()
        };
        let coda: Vec<Visit> = (18..24).map(|layer| Visit { layer, pass: 0 }).collect();
        let want: Vec<Visit> = stem
            .into_iter()
            .chain(pass(0))
            .chain(pass(1))
            .chain(pass(2))
            .chain(coda)
            .collect();
        assert_eq!(got, want);
        // Every visit is a slot: the first visit of each stored layer, and the
        // core's layers' later passes, each once a pass.
        for layer in 0..24u32 {
            let mine: Vec<u32> = got
                .iter()
                .filter(|v| v.layer == layer)
                .map(|v| v.pass)
                .collect();
            let n = if (6..18).contains(&layer) { 3 } else { 1 };
            assert_eq!(mine, (0..n).collect::<Vec<_>>(), "layer {layer}");
            assert_eq!(loop_.passes_of(layer as usize), n, "layer {layer}'s count");
        }
        let plain: Vec<Visit> = (0..24).map(|layer| Visit { layer, pass: 0 }).collect();
        assert_eq!(visits(24, None), plain);
    }

    /// A draft of the target's checkpoint is accepted; a draft of the other
    /// checkpoint is refused naming both.
    #[test]
    fn a_draft_of_another_checkpoint_is_refused_naming_both() {
        assert_eq!(same_checkpoint(Some(MOPD), Some(MOPD)), Ok(()));
        assert_eq!(same_checkpoint(Some(RL), Some(RL)), Ok(()));
        let err = same_checkpoint(Some(MOPD), Some(RL)).expect_err("RL beside MOPD is refused");
        assert_eq!(
            err,
            CheckpointMismatch::Differs {
                target: MOPD.to_string(),
                draft: RL.to_string(),
            }
        );
        let text = err.to_string();
        assert!(text.contains(MOPD) && text.contains(RL), "{text}");
        assert!(same_checkpoint(Some(RL), Some(MOPD)).is_err());
    }

    /// A file with no name proves no checkpoint, on either side.
    #[test]
    fn a_file_without_a_name_is_refused() {
        assert_eq!(
            same_checkpoint(None, Some(RL)),
            Err(CheckpointMismatch::Unnamed { file: "target" })
        );
        assert_eq!(
            same_checkpoint(Some(RL), None),
            Err(CheckpointMismatch::Unnamed { file: "draft" })
        );
        assert!(same_checkpoint(None, None).is_err());
    }

    /// No limit is the plain combine's 0; a limit is itself.
    #[test]
    fn swiglu_limit_is_zero_without_a_limit_and_the_limit_with_one() {
        assert_eq!(Act::SwiGlu { limit: None }.swiglu_limit(), 0.0);
        assert_eq!(Act::SwiGlu { limit: Some(7.0) }.swiglu_limit(), 7.0);
    }

    /// `swigluoai` is not the SwiGLU clamp: its limit clamps the gate from above and the up path on
    /// both sides, so a caller asking it for the SwiGLU limit is refused by the activation's name.
    #[test]
    #[should_panic(expected = "swigluoai has no SwiGLU clamp")]
    fn swiglu_limit_on_swigluoai_names_the_activation() {
        let _ = Act::SwigluOai {
            alpha: 1.702,
            limit: 7.0,
        }
        .swiglu_limit();
    }

    /// The gate-first clamp clamps before the activation, so it is not the SwiGLU clamp
    /// `swiglu_limit` hands a combine kernel: the caller is refused by the activation's name.
    #[test]
    #[should_panic(expected = "gate-first SwiGLU has no SwiGLU clamp")]
    fn swiglu_limit_on_gate_first_names_the_activation() {
        let _ = Act::SwiGluGateFirst { limit: 7.0 }.swiglu_limit();
    }

    /// A squared ReLU has no SwiGLU clamp. Calling the clamp on it is the
    /// caller's miss: the message names the activation.
    #[test]
    #[should_panic(expected = "squared ReLU has no SwiGLU clamp")]
    fn swiglu_limit_on_squared_relu_names_the_activation() {
        let _ = Act::ReluSqr.swiglu_limit();
    }
}
