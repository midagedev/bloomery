//! The description rows: the facts of an architecture no GGUF key states, one
//! [`ArchRules`] row per architecture string, each fact with the line that
//! states it. A reader that serves several architectures takes every such fact
//! from its file's row, never from another family's: a fact neither the file
//! nor the row states is refused naming both, and the row's values a read
//! consumes go into its `defaults`, each with its source, so a description
//! print carries its provenance.
//!
//! A row is data, not code: adding an architecture is a row here and a registry
//! row, and a fact a new file states as a key leaves the row.

use models::{Arch, ReasoningFormat, RopeMode, RouterNorm, ToolFormat};

/// The order a SwiGLU clamp clamps in: which side of the activation a limit
/// reaches first. The two orders differ only where `g > L`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClampOrder {
    /// `silu(min(g, L))·clamp(u, ±L)`: the gate is clamped from above before the
    /// activation (ggml's `ggml_swiglu_clamp`, the arch list llama-graph.cpp runs
    /// it for).
    GateFirst,
    /// `min(silu(g), L)·clamp(u, ±L)`: the activation's result is clamped from
    /// above (llama-graph.cpp's generic clamped-SwiGLU branch).
    ActFirst,
    /// The architecture clamps nothing; a non-zero clamp limit is refused by name.
    None,
}

impl ClampOrder {
    /// The order as a `defaults` line names it.
    #[must_use]
    pub const fn what(self) -> &'static str {
        match self {
            ClampOrder::GateFirst => "gate-first",
            ClampOrder::ActFirst => "act-first",
            ClampOrder::None => "none",
        }
    }
}

/// What a layer's rope on/off is when the file carries no
/// `attention.rope_pattern`: the loader's own rule, not a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeFallback {
    /// A layer with a sliding window is roped, a windowless one is not.
    WhereWindowed,
}

impl RopeFallback {
    /// The rule as a `defaults` line names it.
    #[must_use]
    pub const fn what(self) -> &'static str {
        match self {
            RopeFallback::WhereWindowed => "where windowed",
        }
    }
}

/// Where a file's chat parsers come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatParsers {
    /// The parsers every file of the architecture shares, whatever its template
    /// says: the family's own convention.
    Fixed {
        tools: Option<ToolFormat>,
        reasoning: Option<ReasoningFormat>,
    },
    /// The file's own template, through [`ToolFormat::of_template`] and
    /// [`ReasoningFormat::of_template`]: no parser where its markup selects none.
    FromTemplate,
}

/// The source line of each fact of a row, as its `defaults` line prints it.
#[derive(Clone, Copy, Debug)]
pub struct RuleSources {
    pub pairs: &'static str,
    pub clamp: &'static str,
    pub router_norm: &'static str,
    pub rope_fallback: &'static str,
    pub chat: &'static str,
}

/// One architecture's facts no GGUF key states, each with its source. The
/// values are what a reader serves the architecture by; [`row`] finds a row by
/// the file's own architecture string.
pub struct ArchRules {
    /// The architecture the row describes, named by its own string.
    pub arch: Arch,
    /// How the rope pairs a roped head's values.
    pub pairs: RopeMode,
    /// The clamp order of the SwiGLU limits the file carries.
    pub clamp: ClampOrder,
    /// The divisor policy the router's kept weights take when the file's
    /// `expert_weights_norm` is set.
    pub router_norm: RouterNorm,
    /// The rope on/off of a layer `attention.rope_pattern` does not name;
    /// `None`: the key is the only source, and its absence is refused.
    pub rope_fallback: Option<RopeFallback>,
    pub chat: ChatParsers,
    /// The facts of this architecture no field above holds, each with its source line: a read
    /// records them as `defaults` lines the same way, so a description print carries its
    /// provenance. A fact a new file states as a key leaves the list.
    pub facts: &'static [(&'static str, &'static str)],
    pub sources: RuleSources,
}

impl ArchRules {
    /// The activation a SwiGLU limit takes under this row's clamp order: a
    /// limit of at most 1e-6 clamps nothing whatever the order
    /// (llama-graph.cpp:2064 checks `limit > eps`), a larger one the order's
    /// act. The reader refuses a non-zero limit under [`ClampOrder::None`]
    /// before this.
    #[must_use]
    pub const fn act(&self, limit: f32) -> models::Act {
        if limit <= EPS {
            models::Act::SwiGlu { limit: None }
        } else {
            match self.clamp {
                ClampOrder::GateFirst => models::Act::SwiGluGateFirst { limit },
                ClampOrder::ActFirst | ClampOrder::None => {
                    models::Act::SwiGlu { limit: Some(limit) }
                }
            }
        }
    }

    /// `rope pairs = <value> (<source>)`: the row's pair layout, for a read
    /// that roped a layer by it.
    #[must_use]
    pub fn rope_pairs_line(&self) -> String {
        format!(
            "rope pairs = {} ({})",
            pairs_name(self.pairs),
            self.sources.pairs
        )
    }

    /// `rope = <value> (<source>)`: the row's fallback, for a read that took
    /// its layers' rope on/off from it.
    #[must_use]
    pub fn rope_fallback_line(&self) -> String {
        format!(
            "rope = {} ({})",
            self.rope_fallback.map_or("none", RopeFallback::what),
            self.sources.rope_fallback
        )
    }

    /// `router norm = <value> (<source>)`: the row's divisor policy, for a read
    /// whose file set `expert_weights_norm`.
    #[must_use]
    pub fn router_norm_line(&self) -> String {
        format!(
            "router norm = {} ({})",
            norm_name(self.router_norm),
            self.sources.router_norm
        )
    }

    /// `swiglu clamp = <value> (<source>)`: the row's clamp order, for a read
    /// that turned a non-zero limit into an activation by it.
    #[must_use]
    pub fn clamp_line(&self) -> String {
        format!(
            "swiglu clamp = {} ({})",
            self.clamp.what(),
            self.sources.clamp
        )
    }

    /// `chat parsers = <value> (<source>)`: the row's fixed parsers, for a read
    /// that took them from it. A row that reads the file's template states
    /// nothing the file does not, and records no line.
    #[must_use]
    pub fn chat_line(&self) -> Option<String> {
        let ChatParsers::Fixed { tools, reasoning } = self.chat else {
            return None;
        };
        Some(format!(
            "chat parsers = {} tools, {} reasoning ({})",
            tools.map_or("no", tools_name),
            reasoning.map_or("no", reasoning_name),
            self.sources.chat
        ))
    }

    /// The row's free facts as `defaults` lines, `<fact> (<source>)` each.
    pub(crate) fn facts_lines(&self) -> impl Iterator<Item = String> + '_ {
        self.facts
            .iter()
            .map(|(what, source)| format!("{what} ({source})"))
    }
}

/// A limit of at most this clamps nothing (llama-graph.cpp:2064's `eps`).
const EPS: f32 = 1e-6;

/// The rope pair layout as a `defaults` line names it.
const fn pairs_name(mode: RopeMode) -> &'static str {
    match mode {
        RopeMode::NormTail => "norm-tail",
        RopeMode::Neox => "neox",
        RopeMode::Imrope { .. } => "imrope",
        RopeMode::None => "none",
    }
}

/// The divisor policy as a `defaults` line names it.
const fn norm_name(norm: RouterNorm) -> &'static str {
    match norm {
        RouterNorm::None => "none",
        RouterNorm::SelectedSum => "selected-sum",
        RouterNorm::SelectedSumFloor => "selected-sum-floor",
    }
}

/// The tool-call syntax as a `defaults` line names it.
const fn tools_name(format: ToolFormat) -> &'static str {
    match format {
        ToolFormat::Dsml => "dsml",
        ToolFormat::GlmXml => "glm-xml",
        ToolFormat::QwenXml => "qwen-xml",
        ToolFormat::TagKv => "tag-kv",
        ToolFormat::MuseSpark => "muse-spark",
        ToolFormat::Mistral => "mistral",
        ToolFormat::Hy4 => "hy-v4-flash",
        ToolFormat::Inkling => "inkling",
    }
}

/// The reasoning span syntax as a `defaults` line names it.
const fn reasoning_name(format: ReasoningFormat) -> &'static str {
    match format {
        ReasoningFormat::ThinkSpan { .. } => "think-span",
        ReasoningFormat::ThinkThenResponse { .. } => "think-then-response",
    }
}

static ROWS: &[ArchRules] = &[
    ArchRules {
        arch: Arch::Flint,
        // Flint's rope type is NEOX (llama-model.cpp's table, the LLM_ARCH_FLINT case).
        pairs: RopeMode::Neox,
        // The flint loader reads no swiglu clamp key (flint.cpp:3-19), so a limit
        // the file does carry is not this architecture's rule.
        clamp: ClampOrder::None,
        // Flint is not in llama-graph.cpp's epsilon-added divisor list, so its kept
        // weights divide by the selected sum clamped at F16's least value.
        router_norm: RouterNorm::SelectedSumFloor,
        // The loader reads `attention.rope_pattern` as a required array (flint.cpp:16).
        rope_fallback: None,
        facts: &[],
        chat: ChatParsers::Fixed {
            tools: Some(ToolFormat::GlmXml),
            reasoning: Some(ReasoningFormat::THINK),
        },
        sources: RuleSources {
            pairs: "llama.cpp src/llama-model.cpp:3769,3834: Flint's rope type is NEOX",
            clamp: "llama.cpp src/models/flint.cpp:3-19: the loader reads no clamp key",
            router_norm: "llama.cpp src/llama-graph.cpp:2401-2403: the selected sum clamped at 2^-14",
            rope_fallback: "llama.cpp src/models/flint.cpp:16: the pattern array is required",
            chat: "the flint family's own convention, which its reader carried before the row",
        },
    },
    ArchRules {
        arch: Arch::ExaoneMoe,
        // EXAONE's rope type is NEOX (llama-model.cpp's table, the LLM_ARCH_EXAONE_MOE case).
        pairs: RopeMode::Neox,
        // LG's modeling code clamps the gate before the activation, which is
        // ggml's `ggml_swiglu_clamp`, not the generic clamped branch.
        clamp: ClampOrder::GateFirst,
        // The kept weights divide by their sum plus 1e-20, the fork's own guard.
        router_norm: RouterNorm::SelectedSum,
        // The loader ropes a layer exactly where the sliding-window pattern puts it.
        rope_fallback: Some(RopeFallback::WhereWindowed),
        facts: &[],
        chat: ChatParsers::FromTemplate,
        sources: RuleSources {
            pairs: "llama.cpp src/llama-model.cpp:3799,3834: EXAONE's rope type is NEOX",
            clamp: "LG modeling_exaone_moe.py:227-232: silu(min(g, L))·clamp(u, ±L)",
            router_norm: "LG modeling_exaone_moe.py:269-270: the kept weights over their sum + 1e-20",
            rope_fallback: "llama.cpp src/models/exaone-moe.cpp:7: rope_pattern is is_swa_impl",
            chat: "the file's own template, read by models' formats table",
        },
    },
    ArchRules {
        // B is llama.cpp's src/models/inkling2.cpp (the line numbers its), M the hub modeling
        // file ink2r0 fetched (transformers `modeling_inkling2.py`).
        arch: Arch::Inkling2,
        // No value turns: the rope pattern is filled false (B:68).
        pairs: RopeMode::None,
        // `situ` bounds its gate and up itself; the file's `mlp_*_softcap` keys are the same
        // betas in another spelling, read by nothing.
        clamp: ClampOrder::None,
        // The kept weights divide by their sum guarded at 1e-20, unconditionally (B:65): the
        // files carry no `expert_weights_norm` key.
        router_norm: RouterNorm::SelectedSum,
        // Nothing falls back: no layer ever ropes.
        rope_fallback: None,
        facts: &[
            (
                "router logits = f32 (expert_router_f32)",
                "B:64: the router scores run in f32",
            ),
            (
                "router bias = selection only",
                "M:690-696: exp_probs_b steers the choice, the kept weights are the unbiased scores",
            ),
            (
                "V = gainless per-head RMS, always",
                "B:406: the value rows are normed whatever the file's `value_norm` key says",
            ),
            (
                "mix eps = 1e-6 fixed, scale 1/sqrt(hidden)",
                "B:217,222: the block attention residual's states are normed at a fixed epsilon and scored at 1/sqrt(hidden)",
            ),
            (
                "conv output = (x + conv(x)) / sqrt(taps + 1), twice the taps where the k/v convs are dynamic",
                "B:282: every convolution's scale counts its taps (and the dynamic taps)",
            ),
            (
                "softmax denominator = 1 + sum(exp(s - t))",
                "B:429-438: a per-(head, query) sink logit t adds a zero column",
            ),
            (
                "head = softcap then the unpadded columns",
                "B:503-510: the softcap runs on the padded logits, the cut after it",
            ),
            (
                "flash attention = off",
                "B:88, llama-graph.cpp:3201: use_flash_attn needs no kq_b, and every layer carries one",
            ),
        ],
        chat: ChatParsers::FromTemplate,
        sources: RuleSources {
            pairs: "B:68: rope_pattern.fill(false), the relative-position bias carries the positions",
            clamp: "B:24-25: the situ betas bound the gate and up; no clamp key is read",
            router_norm: "B:65: expert_weights_norm_eps = 1e-20 unconditional",
            rope_fallback: "B:68: no layer ropes, so no layer needs a fallback",
            chat: "the file's own template, read by models' formats table (no parser of this family's markup runs yet)",
        },
    },
    ArchRules {
        // V is the vLLM-ERNIE source the checkpoint's reference graph is: `mhc.py`, `nvidia/moe.py`
        // and `nvidia/model.py`.
        arch: Arch::Ernie55,
        // The latent layers' rope part and the HCA layers' rotated tail are paired (2i, 2i + 1).
        pairs: RopeMode::NormTail,
        // `situ` bounds its gate and up itself; no clamp key is read.
        clamp: ClampOrder::None,
        // The kept weights divide by their sum floored at 1e-20, then scale per expert.
        router_norm: RouterNorm::SelectedSum,
        // No layer falls back: every layer ropes.
        rope_fallback: None,
        facts: &[
            (
                "router = sigmoid(gate) + sigmoid(gate_1), selection adds exp_probs_b",
                "V moe.py split_sigmoid_sum, ernie5_5_routing: the kept scores are the unbiased sums",
            ),
            (
                "kept weights = renormalized, times the learned per-expert ffn_exp_scale",
                "V moe.py _ernie5_5_routing_torch: weights / max(sum, 1e-20) * scale[ids]; the header's scale is only its initial value",
            ),
            (
                "mHC RMS factor = 1 / (sqrt(mean) + eps), pre and sinkhorn floor = hyper_connection.epsilon",
                "V mhc.py:6 and mhc_kernels.py:84: the factor differs from rsqrt(mean + eps)",
            ),
            (
                "mHC post multiplier = 2.0",
                "V model.py hc_post_alpha: the config has no key for it",
            ),
            (
                "indexer rope = NeoX over the leading rope.dimension_count values, plain base",
                "V attention.py:949-957: the layer's own rope is pairwise",
            ),
            (
                "indexer key norm = LayerNorm at 1e-6",
                "V attention.py:947: k_norm = LayerNorm(head_dim, eps=1e-6)",
            ),
            (
                "YaRN = HCA layers only, at the compress base; latent layers and the indexer rope plain",
                "V config.py:188-191 mla_rope_parameters",
            ),
        ],
        chat: ChatParsers::FromTemplate,
        sources: RuleSources {
            pairs: "V attention.py:1195-1199: the latent layer's rope is not NeoX",
            clamp: "V moe.py: the experts' activation is situ, no clamp key",
            router_norm: "V moe.py _ernie5_5_routing_torch: weights / sum.clamp_min(1e-20)",
            rope_fallback: "V attention.py: every layer builds a rope",
            chat: "the file's own template, read by models' formats table (no parser of this family's markup runs yet)",
        },
    },
    ArchRules {
        // H is the checkpoint's own forward (transformers modeling_glm_loop.py), I the Iluvatar vLLM
        // plugin's glm_loop (attention.py, model.py), L llama.cpp's glm-dsa.
        arch: Arch::GlmLoop,
        // The rope pairs neighbours (2i, 2i + 1) over the head's last `rope.dimension_count` key
        // values.
        pairs: RopeMode::NormTail,
        clamp: ClampOrder::None,
        router_norm: RouterNorm::SelectedSum,
        rope_fallback: None,
        facts: &[
            (
                "index query = indexer.attn_q_b over the normed query latent, the attention's own",
                "H:337-372: wq_b(q_a_layernorm(q_a_proj(x))); the head weights and the keys read the layer input",
            ),
            (
                "indexer rope = pairs (2i, 2i + 1) over each index head's last rope.dimension_count values",
                "H:337-372 ropes the first 64 of 128; the converter permutes the heads of attn_q_b, attn_k and k_norm so the roped half is last, and a load moves the rows of a file that did not",
            ),
            (
                "index score = sum over heads of relu(q . k / sqrt(key_length)) * w, w = proj(x) / sqrt(head_count)",
                "H:337-372",
            ),
            (
                "a walk's damp gate = sigmoid(W . rms_norm(x) + b) of the row x the walk starts from, h = x + gate * (h - x)",
                "H:489-514: the norm has no gain and takes the f32 epsilon 2^-23; I model.py:441-443 takes 1e-6",
            ),
            (
                "a second walk attends the first walk's rows at the first walk's list and its own last sliding_window rows, one softmax",
                "H:384-453; I attention.py:2016-2034 merge_banks: a position in both banks counts twice, and the second walk writes no index key",
            ),
            (
                "router selection adds exp_probs_b, the kept weights are the unbiased scores",
                "H:464-482",
            ),
        ],
        // The template's call markup is GLM's `<arg_key>`/`<arg_value>` form, which the formats table
        // names no row for.
        chat: ChatParsers::Fixed {
            tools: Some(ToolFormat::GlmXml),
            reasoning: Some(ReasoningFormat::THINK),
        },
        sources: RuleSources {
            pairs: "L llama-model.cpp: LLM_ARCH_GLM_DSA is ROPE_TYPE_NORM; H pairs (x0, x1)",
            clamp: "H:464-482: SwiGLU, and no key of the config names a clamp",
            router_norm: "H:464-482: weights / (sum + 1e-20) * the scale",
            rope_fallback: "H:384-453: every layer ropes",
            chat: "the checkpoint's chat_template.jinja: <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>..., <think>...</think>",
        },
    },
    ArchRules {
        // M is the checkpoint's own forward (modeling_bailing_moe_v3_3.py), F llama.cpp's branch that
        // reads it (XylolabsInc/llama.cpp ling-3.3, 360f850).
        arch: Arch::Ling33,
        // The checkpoint's pairs are (2i, 2i + 1); the file holds the attention's halved, and a load
        // puts them back (`ling33::rows`).
        pairs: RopeMode::NormTail,
        clamp: ClampOrder::ActFirst,
        router_norm: RouterNorm::SelectedSum,
        rope_fallback: None,
        facts: &[
            (
                "the attention's roped rows are the pairs' halves in the file, the indexer's the checkpoint's pairs",
                "F conversion/bailingmoe3.py permutes q_b_proj and kv_a_proj_with_mqa alone; src/llama-model.cpp:3515 LLAMA_ROPE_TYPE_NEOX",
            ),
            (
                "indexer rope = pairs (2i, 2i + 1) over each index head's first rope.dimension_count values, a pooled key at its pool's first position",
                "M:1030-1059 BailingCSAIndexer._rotate, _pool",
            ),
            (
                "pooled key = LayerNorm(sum of the pool's keys weighed by softmax(gate + ape) channel by channel)",
                "M:1047-1059 BailingCSAIndexer._pool",
            ),
            (
                "a query attends the complete pools its indexer keeps, its own among them once whole, and outside the budget the rows of its unfinished pool",
                "M:1061-1098 BailingCSAIndexer.forward",
            ),
            (
                "ssm_a = +exp(A_log), taken negated at load",
                "F conversion/bailingmoe3.py modify_tensors; the kernels read -exp(A_log)",
            ),
            (
                "router selection adds exp_probs_b and keeps the best groups by the sum of a group's two greatest, the kept weights are the unbiased scores",
                "M:414-449 BailingMoeV3Gate",
            ),
        ],
        // The template's call markup is GLM's `<arg_key>`/`<arg_value>` form, which the formats table
        // names no row for.
        chat: ChatParsers::Fixed {
            tools: Some(ToolFormat::GlmXml),
            reasoning: Some(ReasoningFormat::THINK),
        },
        sources: RuleSources {
            pairs: "M:983-1000 apply_rotary_pos_emb_interleave",
            clamp: "M:354-386 BailingMoeV3MLP: min(silu(gate), L) * clamp(up, -L, L)",
            router_norm: "M:446-449: weights / (sum + 1e-20) * the scale",
            rope_fallback: "M:1101-1258: every latent layer ropes, a delta layer has no position",
            chat: "the checkpoint's chat_template.jinja: <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>..., <think>...</think>",
        },
    },
    ArchRules {
        // B is llama.cpp's src/models/ergo.cpp and G its src/llama-graph.cpp (the line numbers
        // theirs, at 9cc2807ba), M llama.cpp's conversion/ergo.py and T the hub's modeling_ergo.py
        // (transformers 491b8a2d).
        arch: Arch::Ergo,
        // The pairs are GPT-J's (2i, 2i + 1): LLM_ARCH_ERGO's rope type is NORM.
        pairs: RopeMode::NormTail,
        // The loader reads no clamp key: the dense block, the routed experts and the shared expert
        // are squared ReLU with no gate.
        clamp: ClampOrder::None,
        // The kept scores divide by their sum plus 1e-20, the reference's guard. llama.cpp master's
        // graph clamps the sum at F16's least value for a file that carries no
        // `expert_weights_norm_eps`: the two agree wherever the kept scores sum above it.
        router_norm: RouterNorm::SelectedSum,
        // A layer ropes exactly where the pattern windowed it: the loader reads no rope_pattern key.
        rope_fallback: Some(RopeFallback::WhereWindowed),
        facts: &[
            (
                "expert output norm = each expert's own output normed, then scaled by its gain row",
                "G:2772-2784: the Ergo branch rms-norms every expert's output, then multiplies the expert's gathered row of ffn_post_exp_norm",
            ),
            (
                "residual = gated: the stream scaled by its residual scale, the branch its post norm",
                "B:129-133,177-180; T:427-429: sigma(w) on the branch and sqrt(1 + sigma(w))*exp(-0.5*softplus(w)) on the stream, folded at conversion (M:116-134)",
            ),
            (
                "experts = down(relu(up)^2), no gate: the dense block, the routed and the shared alike",
                "B:145-146,155-161,169: LLM_FFN_RELU_SQR on the up and down alone",
            ),
            (
                "shared expert output = weighted RMS norm (ffn_post_shexp_norm), added to the routed sum unscaled",
                "B:164-173: the norm after the shared down, then the plain add",
            ),
            (
                "router bias = selection only",
                "G:2475-2477: the bias steers the choice, the kept weights are the unbiased scores",
            ),
            (
                "projections = attn_qkv (the q rows, then the k rows, then the v rows) or attn_q, attn_k, attn_v",
                "llama.cpp src/llama-model.cpp:4229-4242 create_tensor_qkv takes either spelling; G:2092-2122 build_qkv: the fused stack's views",
            ),
            (
                "window pattern = attention.sliding_window_pattern, every fourth layer full where the key is absent",
                "B:20-22; llama.cpp src/llama-model.cpp:4269-4276 load_swa_pattern",
            ),
            (
                "head = the output projection's values, unscaled and uncapped",
                "B:188-197: the final norm, then the projection, no epilogue",
            ),
        ],
        chat: ChatParsers::FromTemplate,
        sources: RuleSources {
            pairs: "llama.cpp src/llama-model.cpp:3868-3870: LLM_ARCH_ERGO's rope type is NORM",
            clamp: "B:145-170: squared ReLU everywhere; the loader reads no clamp key",
            router_norm: "T:392: the kept scores over their sum + 1e-20 (G:2546-2564 clamps the sum at F16's least value where the file carries no expert_weights_norm_eps)",
            rope_fallback: "B:24-25: hparams.rope_pattern = is_swa_impl, the full attention layers NoPE",
            chat: "the file's own template, read by models' formats table (its reasoning span, `<ctrl1>` … `<ctrl2>`; no parser of the \
                   family's tool-call markup runs yet)",
        },
    },
];

/// The description row of `arch`, the file's own architecture string; `None`
/// when no row states its facts.
#[must_use]
pub fn row(arch: &str) -> Option<&'static ArchRules> {
    ROWS.iter().find(|r| r.arch.name() == arch)
}

#[cfg(test)]
mod tests {
    use super::{ClampOrder, RopeFallback, row};
    use models::Act;

    /// A row is named by its architecture's own string, and the rows this table opens with state
    /// the facts their reader refuses to guess.
    #[test]
    fn a_row_is_named_by_its_architectures_string() {
        let flint = row("flint").expect("the flint row");
        let exaone = row("exaone-moe").expect("the exaone-moe row");
        let inkling = row("inkling2").expect("the inkling2 row");
        assert_eq!(flint.arch, models::Arch::Flint);
        assert_eq!(exaone.arch, models::Arch::ExaoneMoe);
        assert_eq!(inkling.arch, models::Arch::Inkling2);
        assert_eq!(flint.clamp, ClampOrder::None);
        assert_eq!(exaone.clamp, ClampOrder::GateFirst);
        assert_eq!(flint.rope_fallback, None);
        assert_eq!(exaone.rope_fallback, Some(RopeFallback::WhereWindowed));
        assert!(
            row("inkling2_loop").is_none(),
            "the second spelling is no row of its own"
        );
        assert!(flint.facts.is_empty() && exaone.facts.is_empty());
        assert!(inkling.facts.iter().all(|(what, source)| {
            let _ = source;
            !what.is_empty()
        }));
        // Ergo's: the NORM pairs, a rope exactly where a layer is windowed, no clamp, and the facts
        // its reader refuses to guess, each with a source.
        let ergo = row("ergo").expect("the ergo row");
        assert_eq!(ergo.arch, models::Arch::Ergo);
        assert_eq!(ergo.pairs, models::RopeMode::NormTail);
        assert_eq!(ergo.clamp, ClampOrder::None);
        assert_eq!(ergo.router_norm, models::RouterNorm::SelectedSum);
        assert_eq!(ergo.rope_fallback, Some(RopeFallback::WhereWindowed));
        assert!(
            ergo.facts
                .iter()
                .all(|(what, source)| !what.is_empty() && source.contains(':'))
        );
        assert!(
            ergo.facts
                .iter()
                .any(|(what, _)| *what == "router bias = selection only"),
            "the router's bias is stated once in the row, read by no key: {:?}",
            ergo.facts
        );
        assert!(row("llama").is_none(), "no row for another family");
    }

    /// A limit of at most 1e-6 clamps nothing under either order; a larger one
    /// takes the row's act. The none order never reaches `act` with a non-zero
    /// limit: the reader refuses the file first.
    #[test]
    fn a_limit_takes_the_rows_act() {
        let flint = row("flint").unwrap();
        let exaone = row("exaone-moe").unwrap();
        for rules in [flint, exaone] {
            assert_eq!(rules.act(0.0), Act::SwiGlu { limit: None });
            assert_eq!(rules.act(1e-6), Act::SwiGlu { limit: None });
        }
        assert_eq!(
            exaone.act(7.0),
            Act::SwiGluGateFirst { limit: 7.0 },
            "the exaone-moe row clamps the gate first"
        );
    }
}
