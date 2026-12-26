//! The facts of the program that runs a mimo2 file, as the file's description
//! fixes them: what each layer's attention launches take ([`attn_args`]), what
//! each block's take ([`block_args`]), and how many nodes and memory-operation
//! batches the captured step holds ([`step_launches`], [`step_memops`]).
//! `crates/gpu-mimo2` builds its layers from these and the gate reads them
//! again; the tests here are the program's unit tests, which need no device.
//!
//! MiMo facts that fix this file: the score head is wider than the value head
//! (192 and 128) and the rope turns 64 of the 192 score values at the layer's
//! own base; the nine full layers have 4 key/value heads over 64 query heads
//! and the 39 window layers 8, with a window of positions and per-head sinks;
//! every layer multiplies its value rows by one constant before the cache;
//! the routed block has no shared expert and no clamp, so a layer's card
//! shadow is its card experts alone; layer 0's block is dense.

use models::{Act, Ffn, LayerSpec, Mixer, OutGate, RopeMode, Score};
use runtime::layer::FfnKind;

/// A layer the program has no launch for, named by its layer.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("layer {layer}: {what}")]
pub struct Refusal {
    /// The layer's index.
    pub layer: usize,
    /// What the program does not run there.
    pub what: String,
}

fn refuse(layer: usize, what: String) -> Refusal {
    Refusal { layer, what }
}

/// The shapes the attention kernels are built for, which the description is
/// held to.
#[derive(Clone, Copy, Debug)]
pub struct AttnBuilt {
    /// Score head width.
    pub score_head: usize,
    /// Value head width.
    pub value_head: usize,
    /// Score values the rope turns.
    pub rotated: usize,
    /// Query heads of the model.
    pub heads: usize,
}

/// What an attention layer's launches take besides the buffers, read from the
/// layer's description by [`attn_args`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttnArgs {
    /// Key/value heads the layer holds (`attention.head_count_kv`).
    pub kv_heads: usize,
    /// Positions a query attends; 0 for every key.
    pub window: usize,
    /// The layer folds its per-head sinks into the merge.
    pub sinks: bool,
    /// The rope's base θ.
    pub theta: f32,
    /// The multiplier on the value rows before they are cached.
    pub v_scale: f32,
}

/// Layer `l`'s [`AttnArgs`] from its description `s`, held to the shapes
/// `built` names. Refused by name: another mixer, a head or rotated width the
/// kernels are not built for, a rope but NEOX, a QK norm, an output gate or a
/// selector, a window without sinks (the merge without them cuts from key 0)
/// or sinks without a window (a layer the program has no merge for), a window
/// of 0, and a base or multiplier that is not finite and positive. A
/// description with no multiplier multiplies by 1.
pub fn attn_args(l: usize, s: &LayerSpec, built: AttnBuilt) -> Result<AttnArgs, Refusal> {
    let Mixer::Gqa(g) = &s.mixer else {
        return Err(refuse(
            l,
            "a mixer that is not GQA; every mimo2 layer is".to_string(),
        ));
    };
    let fixed = [
        ("score head", g.head_dim as usize, built.score_head),
        ("value head", g.value_dim as usize, built.value_head),
        ("rotated values", g.rope.dims as usize, built.rotated),
        ("query heads", g.heads as usize, built.heads),
    ];
    for (what, got, want) in fixed {
        if got != want {
            return Err(refuse(
                l,
                format!("{what} is {got}; the K192 kernels are built for {want}"),
            ));
        }
    }
    if g.rope.mode != RopeMode::Neox
        || g.rope.yarn.is_some()
        || g.rope.factors
        || g.qk_norm
        || g.out_gate != OutGate::None
        || g.select.is_some()
    {
        return Err(refuse(
            l,
            "a rope, norm, gate or selector the K192 append does not run (NEOX, no scaling, \
             no frequency factors, no QK norm, no output gate, no selector)"
                .to_string(),
        ));
    }
    if g.window == Some(0) {
        return Err(refuse(
            l,
            "a window of 0 positions; a layer with no window has none".to_string(),
        ));
    }
    if g.window.is_some() != g.sinks {
        return Err(refuse(
            l,
            format!(
                "window {:?} with sinks {}; a window layer folds its sinks and a full layer has \
                 none",
                g.window, g.sinks
            ),
        ));
    }
    let v_scale = g.value_scale.unwrap_or(1.0);
    for (what, v) in [("rope base", g.rope.base), ("value multiplier", v_scale)] {
        if !(v.is_finite() && v > 0.0) {
            return Err(refuse(
                l,
                format!("the {what} is {v}, not finite and positive"),
            ));
        }
    }
    Ok(AttnArgs {
        kv_heads: g.kv_heads as usize,
        window: g.window.map_or(0, |w| w as usize),
        sinks: g.sinks,
        theta: g.rope.base,
        v_scale,
    })
}

/// Layer `l`'s sinks row of `len` values is one per query head of `heads`,
/// or refused by name.
pub fn sinks_row(l: usize, len: usize, heads: usize) -> Result<(), Refusal> {
    if len == heads {
        return Ok(());
    }
    Err(refuse(l, format!("{len} sinks for {heads} query heads")))
}

/// The router the routed block's kernels are built for.
#[derive(Clone, Copy, Debug)]
pub struct RouterBuilt {
    /// Experts the router scores.
    pub n_expert: usize,
    /// Picks a token.
    pub n_used: usize,
    /// The routed scale on the picks' weights.
    pub scale: f32,
}

/// What a block's launches take besides the buffers, read from the layer's
/// description by [`block_args`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockArgs {
    /// The dense block's SwiGLU limit; 0 for the plain combine, and on a
    /// routed block.
    pub limit: f32,
    /// The dense block's width; 0 on a routed block.
    pub ff: usize,
    /// The router's selection bias is in the file.
    pub bias: bool,
}

/// Layer `l`'s [`BlockArgs`] from its description `s`, held to the router
/// `built` names. Refused by name: a router that is not the sigmoid one that
/// renormalizes its picks, unhashed, at another width, count or scale than
/// the program's; a shared expert (the routed block has none, and a layer with
/// one would lose its output); a clamp on the routed experts (the host tier
/// and the card experts run the plain combine).
pub fn block_args(l: usize, s: &LayerSpec, built: RouterBuilt) -> Result<BlockArgs, Refusal> {
    match &s.ffn {
        Ffn::Dense { ff, act } => match act {
            Act::SwiGlu { limit } => Ok(BlockArgs {
                limit: limit.unwrap_or(0.0),
                ff: *ff as usize,
                bias: false,
            }),
            other => Err(refuse(
                l,
                format!("a {}; the dense block runs SwiGLU", other.what()),
            )),
        },
        Ffn::Moe(m) => {
            let r = &m.router;
            if r.score != Score::Sigmoid || r.norm != models::RouterNorm::SelectedSum || r.hash {
                return Err(refuse(
                    l,
                    format!(
                        "a router scoring by {:?}, normalization {:?}, hashed {}; the routed \
                         block runs the sigmoid router that renormalizes its picks, unhashed",
                        r.score, r.norm, r.hash
                    ),
                ));
            }
            if m.experts as usize != built.n_expert
                || m.top_k as usize != built.n_used
                || r.scale != built.scale
            {
                return Err(refuse(
                    l,
                    format!(
                        "{} experts, top {}, scale {}; the router is built for {}, top {}, \
                         scale {}",
                        m.experts, m.top_k, r.scale, built.n_expert, built.n_used, built.scale
                    ),
                ));
            }
            if m.shared.is_some() {
                return Err(refuse(
                    l,
                    "a shared expert; the routed block has none".to_string(),
                ));
            }
            let limit = match m.act {
                Act::SwiGlu { limit } => limit.unwrap_or(0.0),
                other => {
                    return Err(refuse(
                        l,
                        format!(
                            "a {} on the routed experts; the host tier and the card experts run \
                             SwiGLU",
                            other.what()
                        ),
                    ));
                }
            };
            if limit != 0.0 {
                return Err(refuse(
                    l,
                    "a clamp on the routed experts; the host tier and the card experts run the \
                     plain combine"
                        .to_string(),
                ));
            }
            Ok(BlockArgs {
                limit: 0.0,
                ff: 0,
                bias: r.bias,
            })
        }
    }
}

/// The attention sub-layer's launches: the norm, the fused projection, the
/// rope-and-append, the flash's segment pass and its merge, the output
/// projection and the add.
pub const ATTN_LAUNCHES: usize = 7;

/// The dense block's launches: the norm, the gate·up·SwiGLU, the down
/// projection and the add.
pub const DENSE_LAUNCHES: usize = 4;

/// A routed block's launches: the front's norm, router and handoff, the go,
/// the wait and the add.
pub const MOE_LAUNCHES: usize = 3 + 1 + 1 + 1;

/// The shadow's launches on a routed layer with card experts: the norm's
/// q8_1, the gate·up, the q8_1 of its card columns, the down, the card sum
/// and its add of the residual after the attention.
pub const CARD_LAUNCHES: usize = 6;

/// The head's launches: the norm, the q8_0 gemv and the argmax.
pub const HEAD_LAUNCHES: usize = 3;

/// One layer's launches: its attention's and its block's, a routed block's
/// [`CARD_LAUNCHES`] more when `card` (the plan puts experts of the layer on a
/// card). A dense block has no experts: `card` on one is a named panic.
#[must_use]
pub fn layer_launches(ffn: FfnKind, card: bool) -> usize {
    ATTN_LAUNCHES
        + match ffn {
            FfnKind::Dense => {
                assert!(!card, "a dense block has no card experts");
                DENSE_LAUNCHES
            }
            FfnKind::Moe => MOE_LAUNCHES + if card { CARD_LAUNCHES } else { 0 },
        }
}

/// The nodes of the step's captured chain: every layer's launches
/// ([`layer_launches`]; a layer is `(block, card experts)`) and the head's.
#[must_use]
pub fn step_launches(layers: &[(FfnKind, bool)]) -> usize {
    layers
        .iter()
        .map(|&(f, card)| layer_launches(f, card))
        .sum::<usize>()
        + HEAD_LAUNCHES
}

/// The stream memory-operation batches of the step's captured chain: each
/// routed layer's go and its wait, whether or not it has card experts.
#[must_use]
pub fn step_memops(ffns: &[FfnKind]) -> usize {
    2 * ffns.iter().filter(|&&f| f == FfnKind::Moe).count()
}

#[cfg(test)]
mod tests {
    use models::{
        Act, Ffn, Gqa, LayerSpec, Mixer, Moe, OutGate, Residual, Rope, RopeMode, Router, Score,
        Shared,
    };
    use runtime::layer::FfnKind;

    use super::{
        AttnArgs, AttnBuilt, BlockArgs, CARD_LAUNCHES, HEAD_LAUNCHES, RouterBuilt, attn_args,
        block_args, layer_launches, sinks_row, step_launches, step_memops,
    };

    /// The kernels' shapes: 192-wide scores over 128-wide values, 64 of the
    /// 192 turned, 64 query heads.
    const BUILT: AttnBuilt = AttnBuilt {
        score_head: 192,
        value_head: 128,
        rotated: 64,
        heads: 64,
    };
    const ROUTER: RouterBuilt = RouterBuilt {
        n_expert: 256,
        n_used: 8,
        scale: 1.0,
    };
    /// MiMo-V2.6-Flash's full layers, by index.
    const FULL: [usize; 9] = [0, 5, 11, 17, 23, 29, 35, 41, 47];

    fn gqa(kv: u32, window: Option<u32>, base: f32) -> Gqa {
        Gqa {
            heads: 64,
            kv_heads: kv,
            head_dim: 192,
            value_dim: 128,
            rope: Rope {
                mode: RopeMode::Neox,
                dims: 64,
                base,
                yarn: None,
                factors: false,
            },
            qk_norm: false,
            o_norm: false,
            out_gate: OutGate::None,
            select: None,
            window,
            sinks: window.is_some(),
            value_scale: Some(0.707),
        }
    }

    fn with(mixer: Gqa, ffn: Ffn) -> LayerSpec {
        LayerSpec {
            mixer: Mixer::Gqa(mixer),
            ffn,
            residual: Residual::Plain,
            extras: Vec::new(),
        }
    }

    fn dense() -> Ffn {
        Ffn::Dense {
            ff: 16384,
            act: Act::SwiGlu { limit: None },
        }
    }

    /// A layer of the shapes the real file's description carries: `window`
    /// positions with sinks, or none of either.
    fn layer(kv: u32, window: Option<u32>, base: f32) -> LayerSpec {
        with(gqa(kv, window, base), dense())
    }

    fn moe(f: impl FnOnce(&mut Moe)) -> LayerSpec {
        let mut m = Moe {
            experts: 256,
            top_k: 8,
            expert_ff: 2048,
            latent: None,
            pre_exp_norm: false,
            post_exp_norm: None,
            sum_norm: false,
            act: Act::SwiGlu { limit: None },
            router: Router {
                score: Score::Sigmoid,
                bias: true,
                norm: models::RouterNorm::SelectedSum,
                scale: 1.0,
                hash: false,
                groups: None,
            },
            shared: None,
        };
        f(&mut m);
        with(gqa(4, None, 1.0e7), Ffn::Moe(m))
    }

    /// The 48 layers' arguments follow the description's facts: the window,
    /// the sinks, the base and the multiplier of each layer are what its
    /// description says, nine full layers among the window ones.
    #[test]
    fn the_per_layer_arguments_are_the_descriptions() {
        let layers: Vec<LayerSpec> = (0..48)
            .map(|l| {
                if FULL.contains(&l) {
                    layer(4, None, 1.0e7)
                } else {
                    layer(8, Some(128), 1.0e4)
                }
            })
            .collect();
        for (l, s) in layers.iter().enumerate() {
            let got = attn_args(l, s, BUILT).expect("a real layer");
            let want = if FULL.contains(&l) {
                AttnArgs {
                    kv_heads: 4,
                    window: 0,
                    sinks: false,
                    theta: 1.0e7,
                    v_scale: 0.707,
                }
            } else {
                AttnArgs {
                    kv_heads: 8,
                    window: 128,
                    sinks: true,
                    theta: 1.0e4,
                    v_scale: 0.707,
                }
            };
            assert_eq!(got, want, "layer {l}");
        }
    }

    /// What the attention launches have no row for is refused by name, never
    /// run as another layer kind.
    #[test]
    fn a_layer_the_kernels_do_not_run_is_refused_by_name() {
        let refuses = |s: LayerSpec, says: &str| {
            let e = attn_args(3, &s, BUILT).expect_err(says).to_string();
            assert!(e.contains("layer 3") && e.contains(says), "{says}: {e}");
        };
        let edit = |f: &dyn Fn(&mut Gqa)| {
            let mut g = gqa(8, Some(128), 1.0e4);
            f(&mut g);
            with(g, dense())
        };
        refuses(
            edit(&|g| g.sinks = false),
            "window Some(128) with sinks false",
        );
        refuses(edit(&|g| g.window = None), "window None with sinks true");
        refuses(edit(&|g| g.window = Some(0)), "a window of 0");
        refuses(edit(&|g| g.head_dim = 128), "score head is 128");
        refuses(edit(&|g| g.value_dim = 192), "value head is 192");
        refuses(edit(&|g| g.rope.dims = 192), "rotated values is 192");
        refuses(edit(&|g| g.heads = 32), "query heads is 32");
        refuses(
            edit(&|g| g.qk_norm = true),
            "a rope, norm, gate or selector",
        );
        refuses(
            edit(&|g| g.rope.mode = RopeMode::NormTail),
            "a rope, norm, gate",
        );
        refuses(
            edit(&|g| g.value_scale = Some(f32::NAN)),
            "value multiplier",
        );
        refuses(edit(&|g| g.rope.base = f32::INFINITY), "rope base");
    }

    /// A description with no value multiplier multiplies the value rows by 1.
    #[test]
    fn no_value_multiplier_is_one() {
        let mut g = gqa(4, None, 1.0e7);
        g.value_scale = None;
        let got = attn_args(0, &with(g, dense()), BUILT).expect("a layer");
        assert_eq!(got.v_scale, 1.0);
    }

    /// A sinks row is one value per query head; a short or long row is
    /// refused by its layer.
    #[test]
    fn a_sinks_row_is_one_per_query_head() {
        sinks_row(7, 64, 64).expect("one per head");
        for len in [32, 65] {
            let e = sinks_row(7, len, 64).expect_err("a row of another width");
            assert!(
                e.to_string().contains("layer 7") && e.to_string().contains("sinks for 64"),
                "{e}"
            );
        }
    }

    /// The real file's blocks: layer 0's dense width and the routed layers'
    /// selection bias come from the description.
    #[test]
    fn the_blocks_are_the_descriptions() {
        assert_eq!(
            block_args(0, &layer(4, None, 1.0e7), ROUTER).expect("the dense block"),
            BlockArgs {
                limit: 0.0,
                ff: 16384,
                bias: false
            }
        );
        let routed = block_args(1, &moe(|_| {}), ROUTER).expect("a routed block");
        assert_eq!((routed.ff, routed.bias), (0, true));
        let unbiased = block_args(1, &moe(|m| m.router.bias = false), ROUTER).expect("no bias");
        assert!(!unbiased.bias);
    }

    /// What the routed block does not run is refused by name.
    #[test]
    fn a_block_the_program_does_not_run_is_refused_by_name() {
        let refuses = |s: LayerSpec, says: &str| {
            let e = block_args(5, &s, ROUTER).expect_err(says).to_string();
            assert!(e.contains("layer 5") && e.contains(says), "{says}: {e}");
        };
        refuses(moe(|m| m.router.score = Score::Softmax), "sigmoid router");
        refuses(
            moe(|m| m.router.norm = models::RouterNorm::None),
            "sigmoid router",
        );
        refuses(
            moe(|m| m.router.norm = models::RouterNorm::SelectedSumFloor),
            "sigmoid router",
        );
        refuses(moe(|m| m.router.hash = true), "sigmoid router");
        refuses(moe(|m| m.experts = 288), "288 experts");
        refuses(moe(|m| m.top_k = 6), "top 6");
        refuses(moe(|m| m.router.scale = 2.5), "scale 2.5");
        refuses(
            moe(|m| {
                m.shared = Some(Shared {
                    ff: 2048,
                    act: Act::SwiGlu { limit: None },
                    sigmoid_gate: false,
                    out_norm: None,
                });
            }),
            "a shared expert",
        );
        refuses(
            moe(|m| m.act = Act::SwiGlu { limit: Some(7.0) }),
            "a clamp on the routed experts",
        );
    }

    /// MiMo-V2.6-Flash's 48 layers: the dense layer 0 and 47 routed.
    fn real() -> Vec<FfnKind> {
        let mut ffns = vec![FfnKind::Moe; 48];
        ffns[0] = FfnKind::Dense;
        ffns
    }

    /// The layers as the step counts them: each with its block, and whether
    /// the plan puts experts of it on a card.
    fn counted(card: impl Fn(usize) -> bool) -> Vec<(FfnKind, bool)> {
        real()
            .into_iter()
            .enumerate()
            .map(|(l, f)| (f, f == FfnKind::Moe && card(l)))
            .collect()
    }

    /// The step's nodes are the sum of its layers' launches and the head's:
    /// 48 attention layers of 7, the dense block's 4, 47 routed blocks of 6
    /// and the head's 3, of which the 47 routed layers' go and wait are the
    /// 94 memory-operation batches; with no card experts, 625 nodes.
    #[test]
    fn the_step_is_625_nodes_and_94_memops() {
        let ffns = real();
        let layers = counted(|_| false);
        assert_eq!(step_launches(&layers), 48 * 7 + 4 + 47 * 6 + 3);
        assert_eq!(step_launches(&layers), 625);
        assert_eq!(step_memops(&ffns), 94);
        assert_eq!(step_launches(&layers) - step_memops(&ffns), 531);
    }

    /// Each routed layer with card experts adds its shadow's six launches and
    /// no memory operation (the go and the wait stay the layer's one pair):
    /// 625 + 6 · 47 = 907 nodes with every routed layer holding experts on the
    /// card, 625 + 6 · 20 with the first twenty.
    #[test]
    fn card_experts_add_six_launches_a_routed_layer() {
        let ffns = real();
        let all = counted(|_| true);
        assert_eq!(CARD_LAUNCHES, 6);
        assert_eq!(step_launches(&all), 625 + 6 * 47);
        assert_eq!(step_launches(&all), 907);
        assert_eq!(step_memops(&ffns), 94);
        assert_eq!(step_launches(&all) - step_memops(&ffns), 813);
        let some = counted(|l| l <= 20);
        assert_eq!(step_launches(&some), 625 + 6 * 20);
    }

    /// A layer's launches are its attention's and its block's alone, the
    /// shadow's more on a routed layer with card experts; a dense block with
    /// card experts is a named panic.
    #[test]
    fn a_layer_is_its_attention_and_its_block() {
        assert_eq!(layer_launches(FfnKind::Dense, false), 7 + 4);
        assert_eq!(layer_launches(FfnKind::Moe, false), 7 + 6);
        assert_eq!(layer_launches(FfnKind::Moe, true), 7 + 6 + 6);
        assert_eq!(step_launches(&[]), HEAD_LAUNCHES);
        assert_eq!(step_memops(&[FfnKind::Dense, FfnKind::Dense]), 0);
    }

    /// Card experts on a dense block are an undefined count, not a defined
    /// one.
    #[test]
    #[should_panic(expected = "a dense block has no card experts")]
    fn a_dense_block_with_card_experts_panics() {
        let _ = layer_launches(FfnKind::Dense, true);
    }
}
