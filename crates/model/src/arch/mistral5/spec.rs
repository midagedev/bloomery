//! The layer pattern and the blocks it states. `hybrid_layer_pattern` is 72 sublayers: `M` (a
//! Gated DeltaProduct mixer) and `*` (a sparse multi-query attention mixer) start a block, and
//! the feed-forward sublayer that follows it, `-` (dense) or `E` (a latent mixture of experts),
//! belongs to it; a mixer followed by another mixer (or by the pattern's end) has no
//! feed-forward block. The checkpoint numbers its tensors by sublayer, with one quirk: a block's
//! mixer tensors and its MoE tensors both sit under the mixer's index (the `E` index holds
//! nothing), while a dense block's feed-forward tensors sit under the `-`'s own index. The
//! header numbers blocks instead ([`super::names`]).

use super::hparams::Hparams;
use crate::placement::PlacementError;

/// A block's token mixer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    /// `M`: Gated DeltaProduct, a linear-attention recurrence with several delta updates a token.
    Gdp,
    /// `*`: multi-query attention over the keys a DSA indexer selects.
    Dsa,
}

/// A block's feed-forward part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ffn {
    /// The block ends with its mixer.
    None,
    /// `-`: squared-ReLU over the hidden row, up and down.
    Dense,
    /// `E`: the routed latent experts and a shared expert.
    Moe,
}

/// One block of the trunk, with the sublayer indices its pattern characters stand at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub mixer: Mixer,
    pub ffn: Ffn,
    /// The mixer character's sublayer index.
    pub mixer_at: usize,
    /// The feed-forward character's sublayer index; `None` for [`Ffn::None`].
    pub ffn_at: Option<usize>,
}

impl Block {
    /// The checkpoint's `layers.{n}` that holds the mixer's tensors: the mixer's own sublayer.
    #[must_use]
    pub fn mixer_layer(&self) -> usize {
        self.mixer_at
    }

    /// The checkpoint's `layers.{n}` that holds the feed-forward tensors (and the norm and the
    /// residual connection beside them): a MoE block's under the mixer's index, a dense block's
    /// under the `-`'s own; `None` for a block with no feed-forward part.
    #[must_use]
    pub fn ffn_layer(&self) -> Option<usize> {
        match self.ffn {
            Ffn::None => None,
            Ffn::Moe => Some(self.mixer_at),
            Ffn::Dense => self.ffn_at,
        }
    }
}

/// What a checkpoint `layers.{n}` holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    /// The mixer of block `b`, and its MoE tensors if its feed-forward block is one.
    Mixer(usize),
    /// The dense feed-forward block of block `b`.
    Dense(usize),
    /// An `E` sublayer: its tensors are the mixer's, so it holds none.
    Empty,
}

/// The pattern refused by name.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct LayoutError(pub String);

/// The blocks of one pattern.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    blocks: Vec<Block>,
    owners: Vec<Owner>,
}

impl Layout {
    /// The blocks `pattern` states. A character that is none of `M`, `*`, `-` and `E`, a
    /// feed-forward character that follows no mixer or a second one, and an empty pattern are
    /// refused naming the sublayer.
    pub fn parse(pattern: &str) -> Result<Layout, LayoutError> {
        let bad = |at: usize, c: char, what: &str| {
            LayoutError(format!("layer pattern sublayer {at} is {c:?}: {what}"))
        };
        let mut blocks: Vec<Block> = Vec::new();
        let mut owners = Vec::new();
        for (at, c) in pattern.chars().enumerate() {
            match c {
                'M' | '*' => {
                    let mixer = if c == 'M' { Mixer::Gdp } else { Mixer::Dsa };
                    owners.push(Owner::Mixer(blocks.len()));
                    blocks.push(Block {
                        mixer,
                        ffn: Ffn::None,
                        mixer_at: at,
                        ffn_at: None,
                    });
                }
                '-' | 'E' => {
                    let Some(block) = blocks.last_mut() else {
                        return Err(bad(at, c, "a feed-forward sublayer before any mixer"));
                    };
                    if block.ffn != Ffn::None {
                        return Err(bad(at, c, "a second feed-forward sublayer in one block"));
                    }
                    block.ffn_at = Some(at);
                    if c == '-' {
                        block.ffn = Ffn::Dense;
                        owners.push(Owner::Dense(blocks.len() - 1));
                    } else {
                        block.ffn = Ffn::Moe;
                        owners.push(Owner::Empty);
                    }
                }
                _ => {
                    return Err(bad(at, c, "not one of M, *, - and E"));
                }
            }
        }
        if blocks.is_empty() {
            return Err(LayoutError("layer pattern is empty".to_string()));
        }
        Ok(Layout { blocks, owners })
    }

    /// The pattern string this layout was parsed from.
    #[must_use]
    pub fn pattern(&self) -> String {
        let mut out = vec![' '; self.owners.len()];
        for b in &self.blocks {
            out[b.mixer_at] = match b.mixer {
                Mixer::Gdp => 'M',
                Mixer::Dsa => '*',
            };
            if let Some(at) = b.ffn_at {
                out[at] = if b.ffn == Ffn::Dense { '-' } else { 'E' };
            }
        }
        out.into_iter().collect()
    }

    /// The blocks, in order.
    #[must_use]
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// The sublayers the pattern has.
    #[must_use]
    pub fn sublayers(&self) -> usize {
        self.owners.len()
    }

    /// What the checkpoint's `layers.{n}` holds; `None` past the pattern.
    #[must_use]
    pub fn owner(&self, n: usize) -> Option<Owner> {
        self.owners.get(n).copied()
    }

    /// How many blocks have each feed-forward kind: none, dense and MoE.
    #[must_use]
    pub fn ffn_counts(&self) -> [usize; 3] {
        let mut n = [0; 3];
        for b in &self.blocks {
            n[b.ffn as usize] += 1;
        }
        n
    }
}

/// The file `split` read for a plan ([`crate::arch::registry`]'s reader): its typed description
/// ([`spec_of`]) and every tensor with its role ([`super::roles::classify`]). The chat surface is
/// the header's own words (`tokenizer.ggml.pre`, `tokenizer.chat_template`) with no parser named:
/// the chat path reads the folder's tekken vocabulary itself.
pub fn read(split: &gguf::Split) -> Result<crate::arch::Read, PlacementError> {
    let hp = Hparams::read(split)?;
    let tensors = super::roles::classify(split, &hp)?;
    let text = |key: &str| {
        split
            .value(key)
            .and_then(gguf::Value::as_str)
            .map(str::to_owned)
    };
    let chat = models::ChatSpec {
        pre: text("tokenizer.ggml.pre").unwrap_or_default(),
        template: text("tokenizer.chat_template"),
        tools: None,
        reasoning: None,
    };
    Ok(crate::arch::Read {
        spec: spec_of(&hp, chat)?,
        tensors,
        defaults: Vec::new(),
        trust: crate::arch::TrustTier::Verified,
    })
}

/// A count of the header's as the description's `u32`, refused by name past it.
fn u(what: &'static str, n: usize) -> Result<u32, PlacementError> {
    u32::try_from(n).map_err(|_| PlacementError::Tensor {
        name: what.to_owned(),
        detail: format!("{n} does not fit the description's u32"),
    })
}

/// The typed description of the file `hp` was read from: one layer a block of the header's
/// ([`Layout::blocks`]), its mixer a Gated DeltaProduct ([`models::DeltaKind::Gdp`]; the state
/// term sized at the wider of the key and value widths, an upper bound of the body's) or the
/// multi-query attention over the FP8 indexer's list (no rope: the file is `nope`), its
/// feed-forward part the dense or the latent routed block in the tanh-clamped square, or none
/// (a dense block of no width, the description's way of a mixer-only layer), on the wide
/// residual. The next-token block a file carries is the description's one `mtp` layer: the
/// attention mixer and the MoE block on a plain residual (the draft's one stream).
pub fn spec_of(hp: &Hparams, chat: models::ChatSpec) -> Result<models::ModelSpec, PlacementError> {
    use models::{
        Act, DeltaKind, DeltaRule, Gqa, IndexKeys, LayerSpec, Moe, OutGate, Residual, Rope,
        RopeMode, Router, RouterNorm, Score, Selector, Shared, Source,
    };
    let act = Act::ReluSqrClamp {
        scale: hp.clamp_scale,
    };
    let (g, a, m) = (&hp.gdp, &hp.attn, &hp.moe);
    let n_trunk = hp.layout.blocks().len();
    let mut layers = Vec::with_capacity(n_trunk + hp.n_nextn);
    // The trunk's blocks on the wide residual, then the next-token block the file carries: an
    // attention mixer and a MoE block on one plain stream ([`super::roles::nextn_stems`]).
    let trunk = hp.layout.blocks().iter().map(|b| (b.mixer, b.ffn, false));
    let nextn = (0..hp.n_nextn).map(|_| (Mixer::Dsa, Ffn::Moe, true));
    for (mixer_kind, ffn_kind, plain) in trunk.chain(nextn) {
        let mixer = match mixer_kind {
            Mixer::Gdp => models::Mixer::DeltaRule(DeltaRule {
                kind: DeltaKind::Gdp {
                    steps: u("gdp.steps", g.steps)?,
                },
                k_heads: u("gdp.qk_heads", g.n_qk_heads)?,
                v_heads: u("gdp.v_heads", g.n_v_heads)?,
                d: u("gdp.key_length", g.qk_dim.max(g.v_dim))?,
                conv: u("gdp.conv_kernel", g.conv_kernel)?,
            }),
            Mixer::Dsa => models::Mixer::Gqa(Gqa {
                heads: u("attention.head_count", a.n_head)?,
                kv_heads: u("attention.head_count_kv", a.n_kv)?,
                head_dim: u("attention.key_length", a.head_dim)?,
                value_dim: u("attention.key_length", a.head_dim)?,
                rope: Rope {
                    mode: RopeMode::None,
                    dims: 0,
                    base: 0.0,
                    yarn: None,
                    factors: false,
                },
                qk_norm: false,
                o_norm: false,
                out_gate: OutGate::None,
                select: Some(Selector::StreamTopK {
                    heads: u("indexer.head_count", a.indexer.n_head)?,
                    d: u("indexer.key_length", a.indexer.dim)?,
                    k: u("indexer.top_k", a.indexer.top_k)?,
                    keys: Source::Own(IndexKeys::FromInput {
                        norm_eps: a.indexer.eps,
                    }),
                    list: Source::Own(()),
                    candidates: None,
                }),
                window: None,
                sinks: false,
                value_scale: None,
            }),
        };
        let ffn = match ffn_kind {
            Ffn::None => models::Ffn::Dense { ff: 0, act },
            Ffn::Dense => models::Ffn::Dense {
                ff: u("feed_forward_length", hp.dense_ff)?,
                act,
            },
            Ffn::Moe => models::Ffn::Moe(Moe {
                experts: u("expert_count", m.n_expert)?,
                top_k: u("expert_used_count", m.top_k)?,
                expert_ff: u("expert_feed_forward_length", m.ff)?,
                latent: Some(u("expert_latent_length", m.latent)?),
                pre_exp_norm: false,
                post_exp_norm: None,
                sum_norm: true,
                act,
                router: Router {
                    score: Score::Sigmoid,
                    bias: true,
                    norm: RouterNorm::SelectedSum,
                    scale: m.routed_scale,
                    hash: false,
                    groups: None,
                },
                shared: Some(Shared {
                    ff: u("expert_shared_feed_forward_length", m.shared_ff)?,
                    act,
                    sigmoid_gate: false,
                    out_norm: None,
                }),
            }),
        };
        layers.push(LayerSpec {
            mixer,
            ffn,
            residual: if plain {
                Residual::Plain
            } else {
                Residual::Wide {
                    streams: u("wide.streams", hp.wide.streams)?,
                }
            },
            extras: Vec::new(),
        });
    }
    Ok(models::ModelSpec {
        arch: models::Arch::Mistral5,
        hidden: u("embedding_length", hp.n_embd)?,
        vocab: u("vocab_size", hp.n_vocab)?,
        ctx_train: u("context_length", hp.n_ctx)?,
        rms_eps: hp.rms_eps,
        mtp: layers.split_off(n_trunk),
        layers,
        hc: None,
        engram: None,
        encoder: None,
        logit_epilogue: None,
        loop_: None,
        chat,
    })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// `params.json`'s `hybrid_layer_pattern` of the released Nano.
    pub(crate) const NANO: &str =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

    #[test]
    fn the_released_pattern_is_40_blocks() {
        let l = Layout::parse(NANO).unwrap();
        assert_eq!(l.sublayers(), 72);
        assert_eq!(l.pattern(), NANO);
        assert_eq!(l.blocks().len(), 40);
        // 8 mixers with no feed-forward block, 4 dense, 28 MoE: the design's counts, from the
        // pattern string (the design read 32 `M`, 8 `*`, 28 `E` and 4 `-`).
        assert_eq!(l.ffn_counts(), [8, 4, 28]);
        let gdp = l.blocks().iter().filter(|b| b.mixer == Mixer::Gdp).count();
        assert_eq!(gdp, 32);
        assert_eq!(l.blocks().len() - gdp, 8);
    }

    /// The checkpoint's sublayer index scheme, checked on the first blocks: `M-` (the dense
    /// block's tensors at the `-`'s index 1), `M-`, `M` alone at 4, `*E` (the MoE under the
    /// mixer's 5, nothing at the `E`'s 6) and `ME`.
    #[test]
    fn tensors_sit_under_the_mixer_or_the_dense_sublayer() {
        let l = Layout::parse(NANO).unwrap();
        let b = l.blocks();
        assert_eq!((b[0].mixer_layer(), b[0].ffn_layer()), (0, Some(1)));
        assert_eq!((b[1].mixer_layer(), b[1].ffn_layer()), (2, Some(3)));
        assert_eq!((b[2].mixer_layer(), b[2].ffn_layer()), (4, None));
        assert_eq!((b[3].mixer_layer(), b[3].ffn_layer()), (5, Some(5)));
        assert_eq!((b[4].mixer_layer(), b[4].ffn_layer()), (7, Some(7)));
        assert_eq!(l.owner(1), Some(Owner::Dense(0)));
        assert_eq!(l.owner(5), Some(Owner::Mixer(3)));
        assert_eq!(l.owner(6), Some(Owner::Empty));
        assert_eq!(l.owner(72), None);
        // The dense blocks of the checkpoint sit at 1, 3, 69 and 71.
        let dense: Vec<usize> = (0..72)
            .filter(|&n| matches!(l.owner(n), Some(Owner::Dense(_))))
            .collect();
        assert_eq!(dense, [1, 3, 69, 71]);
    }

    #[test]
    fn a_pattern_it_does_not_know_is_refused_by_sublayer() {
        let e = Layout::parse("M-M*EMX").unwrap_err().to_string();
        assert_eq!(
            e,
            "layer pattern sublayer 6 is 'X': not one of M, *, - and E"
        );
        let e = Layout::parse("-M").unwrap_err().to_string();
        assert!(
            e.contains("sublayer 0") && e.contains("before any mixer"),
            "{e}"
        );
        let e = Layout::parse("ME-").unwrap_err().to_string();
        assert!(
            e.contains("sublayer 2") && e.contains("second feed-forward"),
            "{e}"
        );
        assert!(Layout::parse("").unwrap_err().to_string().contains("empty"));
    }
}
