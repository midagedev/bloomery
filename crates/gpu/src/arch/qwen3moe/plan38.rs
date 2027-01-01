//! Qwen3.8's layer plans (`qwen4exp`): what each layer of the Flash-Next
//! trunk runs, read once at load from the file's description and checked
//! against the one geometry the chain's kernels are built for ([`geo`]) —
//! every weight by name, type and shape — so the walk reads names and never
//! decides a layer's kind.
//!
//! Every layer wraps its two sub-layers in the gated-residual streams (a
//! mix site each, [`HcSite`]); its mixer is the sigmoid-gated delta rule
//! ([`GdnPlan`]) or the gated GQA whose positions the mean-pool selector
//! picks ([`QsaPlan`]); its feed-forward block is 512 routed experts, all
//! on the host tier, and the sigmoid-gated shared expert on the card
//! ([`FfnPlan`]). The PLE layer ([`PlePlan`]) adds the n-gram embedding to
//! the streams before its mix.

use super::plan::beta_alpha;
use crate::card_slots::CardSlots;
use crate::hc_gated::{HcGatedKernels, HcMatrix};
use crate::hc_narrow::HcNarrowKernels;
use crate::linear::{self, KHeadMap, LinearShape};
use crate::route_softmax::RouterDims;
use crate::site::{self as dense, SiteTy};
use crate::weights::{DevWeight, Weights};
use crate::{GpuError, flash_gqa, ple, q38, qsa};
use model::arch::coverage::turns_as_neox;
use model::arch::models::shape::MoeShape;
use model::arch::models::{
    Act, DeltaKind, Extra, Ffn, GdnGate, Gqa, HcKind, KHeadMap as SpecMap, Mixer, ModelSpec,
    NgramRule, OutGate, PoolRule, Residual, RouterNorm, Score, Selector,
};
use model::placement::kernels::narrow::Beside;
use runtime::hc_gated::Geometry;

/// The activation of `z` that gates a delta layer's normed output: the
/// model's, which its plan refuses another delta rule than.
pub(super) const GDN_GATE: GdnGate = GdnGate::Sigmoid;

/// What the plan's refusals name.
const WHAT: &str = "qwen4exp plan";

/// Architecture invariants shared by every `qwen4exp` model the chain's
/// kernels serve (Qwen3.8-Flash-Next, Qwen4-35B-A3B). Per-model dimensions
/// travel in [`Geo38`].
pub(super) mod geo {
    /// Hyper-connection streams.
    pub(in super::super) const STREAMS: usize = 4;
    /// Key/value attention heads and head width.
    pub(in super::super) const N_KV: usize = 2;
    pub(in super::super) const HEAD: usize = 256;
    /// Values the rope turns at the head of a query, a key and an indexer key.
    pub(in super::super) const ROPE: usize = 64;
    /// Delta-rule key heads.
    pub(in super::super) const K_HEADS: usize = 16;
    /// The selector's heads, key width, pool and the tokens it keeps.
    pub(in super::super) const IDX_HEADS: usize = 4;
    pub(in super::super) const IDX_DIM: usize = 128;
    pub(in super::super) const POOL: usize = 4;
    pub(in super::super) const TOP_K: usize = 2048;
    /// Pools a selecting row keeps.
    pub(in super::super) const KEPT: usize = TOP_K / POOL;
    /// The PLE site's conv.
    pub(in super::super) const PLE_TAPS: usize = 4;
    pub(in super::super) const PLE_DILATION: usize = 3;
    /// A token's key (and value) rows.
    pub(in super::super) const KV: usize = N_KV * HEAD;
}

// The kernels' own constants, which the shared invariants must equal.
const _: () = assert!(
    geo::HEAD == flash_gqa::HEAD_256
        && geo::HEAD == q38::HEAD
        && geo::IDX_DIM == qsa::DIM
        && geo::IDX_HEADS == qsa::HEADS
        && geo::POOL == qsa::POOL
        && geo::ROPE == qsa::ROT
        && geo::PLE_TAPS == ple::TAPS
        && geo::PLE_DILATION == ple::DILATION
        && geo::KEPT * geo::POOL == geo::TOP_K
);

/// Per-model dimensions of a `qwen4exp` file, validated at [`read`] against
/// the kernels' supported tables (PLE widths, HC gated instances, FlashGQA
/// head packing, MoE router and card-slot counts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Geo38 {
    /// Values of a residual stream (`embedding_length`): 2560 or 2048.
    pub(super) hidden: usize,
    /// Hyper-connection bottleneck rank: 320 or 256.
    pub(super) rank: usize,
    /// Query heads of an attention layer: 24 or 16.
    pub(super) n_head: usize,
    /// Delta-rule value heads: 48 or 32 (`v_heads * 128 == n_head * 256`).
    pub(super) v_heads: usize,
    /// Routed and shared experts' feed-forward width: 640 or 512.
    pub(super) ff: usize,
    /// Routed expert count: 512 or 256.
    pub(super) experts: usize,
    /// Routed experts active per token: 10 or 8.
    pub(super) n_used: usize,
}

impl Geo38 {
    /// Four streams flattened (`STREAMS * hidden`).
    pub(super) const fn wide(self) -> usize {
        geo::STREAMS * self.hidden
    }

    /// Attention output width (`n_head * HEAD`), equal to `v_heads * linear::HEAD`.
    pub(super) const fn attn(self) -> usize {
        self.n_head * geo::HEAD
    }

    /// Query projection rows (`[q | gate]` per head: `2 * n_head * HEAD`).
    pub(super) const fn q_rows(self) -> usize {
        2 * self.attn()
    }

    /// Router weight pitch per token (`n_used` routed slots + 1 shared gate).
    pub(super) const fn w_pitch(self) -> usize {
        self.n_used + 1
    }

    /// The delta layers' launch shape.
    pub(super) const fn gdn(self) -> LinearShape {
        LinearShape {
            n_k: geo::K_HEADS,
            n_v: self.v_heads,
            map: KHeadMap::Tiled,
        }
    }

    /// The hyper-connection geometry; validated by [`read`].
    pub(super) fn hc_geometry(self) -> Geometry {
        Geometry::new(geo::STREAMS as u32, self.rank as u32, self.hidden as u32)
            .expect("Geo38 HC geometry validated by plan38::read")
    }
}

/// Qwen3.8's default delta-rule shape (used by Qwen3.8-only sizing helpers).
pub(super) const GDN: LinearShape = LinearShape {
    n_k: geo::K_HEADS,
    n_v: 48,
    map: KHeadMap::Tiled,
};

/// A gated-residual mix site's weights: the streams' grouped gain, the
/// gate's down and up, and the combine's inject (`None` for the head).
pub(super) struct HcSite {
    pub(super) norm: String,
    pub(super) down: String,
    pub(super) up: String,
    pub(super) inject: Option<String>,
    /// Whether the narrow mix runs the site ([`HcNarrowKernels::serves`]): on
    /// an arena's narrow arm its launch writes the mixed rows' BF16 pairs too.
    pub(super) narrow: bool,
    /// Whether the mix after a combine or an init is two launches at one row
    /// on the f32 arm ([`HcGatedKernels::enters`]): each moves the streams to their other
    /// buffer, so [`settle_entries`] has the last word.
    pub(super) enters: bool,
}

impl HcSite {
    /// The site with the forms its resident matrices take.
    pub(super) fn formed(mut self, w: &Weights, g: Geo38) -> Result<HcSite, GpuError> {
        let (geo, down, up) = (
            g.hc_geometry(),
            HcMatrix::of(w, WHAT, &self.down)?,
            HcMatrix::of(w, WHAT, &self.up)?,
        );
        self.narrow = HcNarrowKernels::serves(geo, down, up);
        self.enters = HcGatedKernels::enters(geo, down, up);
        Ok(self)
    }
}

/// A delta layer's weights: the q·k·v and `z` projections (Q8_0), β and α
/// joined into one F32 stack (β's rows first), the conv, the decay's bias
/// and `A`, the gated norm's gain and the output projection (Q8_0).
pub(super) struct GdnPlan {
    pub(super) qkv: String,
    pub(super) z: String,
    pub(super) beta_alpha: String,
    pub(super) conv: String,
    pub(super) dt_bias: String,
    pub(super) ssm_a: String,
    pub(super) ssm_norm: String,
    pub(super) ssm_out: String,
    pub(super) narrow: NarrowIo,
}

/// A selecting attention layer's weights: q (with the gates), k, v and the
/// output (Q8_0), the q/k norms, the indexer's key and query projections
/// (BF16 widened to F32 on the card) and their norms.
pub(super) struct QsaPlan {
    pub(super) q: String,
    pub(super) k: String,
    pub(super) v: String,
    pub(super) q_norm: String,
    pub(super) k_norm: String,
    pub(super) out: String,
    pub(super) idx_k: String,
    pub(super) idx_q: String,
    pub(super) idx_k_norm: String,
    pub(super) idx_q_norm: String,
    pub(super) narrow: NarrowIo,
    /// Whether one launch runs the five sites that read the mix's rows, at
    /// one row on the f32 arm ([`dense::join_fits`]).
    pub(super) joined: bool,
    /// The BF16 sites over the mix's rows that share a launch wherever
    /// [`QsaPlan::joined`] does not.
    pub(super) wide: WideJoin,
}

/// The BF16 sites of a selecting layer that read the mix's rows in one launch
/// ([`dense::join_wide_on`]), at every row count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum WideJoin {
    /// Each site its own launch.
    #[default]
    None,
    /// The indexer's key and query.
    Index,
    /// k, v and the indexer's two.
    All,
}

impl WideJoin {
    /// The form `p`'s resident types allow.
    fn of(w: &Weights, p: &QsaPlan) -> Result<WideJoin, GpuError> {
        Ok(
            if dense::join_wide_fits(w, &[&p.k, &p.v, &p.idx_k, &p.idx_q])? {
                WideJoin::All
            } else if dense::join_wide_fits(w, &[&p.idx_k, &p.idx_q])? {
                WideJoin::Index
            } else {
                WideJoin::None
            },
        )
    }

    /// The launches the form goes without.
    fn saves(self) -> usize {
        match self {
            WideJoin::None => 0,
            WideJoin::Index => 1,
            WideJoin::All => 3,
        }
    }
}

/// What a layer mixes its tokens with.
pub(super) enum Mixer38 {
    Gdn(GdnPlan),
    Qsa(QsaPlan),
}

/// A layer's feed-forward block on the card: the router joined with the
/// shared expert's gate as its last row, and the shared expert's three
/// projections (Q8_0). The routed stacks are the host tier's.
pub(super) struct FfnPlan {
    pub(super) router: String,
    pub(super) gate_sh: String,
    pub(super) up_sh: String,
    pub(super) down_sh: String,
    pub(super) narrow: NarrowIo,
}

/// Which of a block's dense sites the BF16 tensor cores can run
/// ([`dense::narrow_fits`]): any that reads the block's input rows, and the
/// output projection. An arena on the narrow arm (`scratch38::Packed38`)
/// packs a block's input rows, and its output projection's, only where a site
/// reads the pairs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct NarrowIo {
    pub(super) input: bool,
    pub(super) out: bool,
}

impl NarrowIo {
    fn of(w: &Weights, input: &[&str], out: &str) -> Result<NarrowIo, GpuError> {
        let mut any = false;
        for name in input {
            any |= dense::narrow_fits(w, name)?;
        }
        Ok(NarrowIo {
            input: any,
            out: dense::narrow_fits(w, out)?,
        })
    }
}

/// The PLE site's weights: the key and value projections (Q8_0), the three
/// gains and the conv.
pub(super) struct PlePlan {
    pub(super) key: String,
    pub(super) value: String,
    pub(super) norm_key: String,
    pub(super) norm_query: String,
    pub(super) norm_conv: String,
    pub(super) conv: String,
}

/// The launches a layer's by-name projections ([`dense::ByName`]) add to the
/// one launch an f32-row site makes, from the resident types of its sites
/// ([`dense::by_name_extra`]): at each column count, one first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ByLaunches([usize; dense::BY_NAME_COLS]);

/// One layer's plan.
pub(super) struct Layer38 {
    pub(super) attn_hc: HcSite,
    pub(super) mixer: Mixer38,
    pub(super) ffn_hc: HcSite,
    pub(super) ffn: FfnPlan,
    pub(super) ple: Option<PlePlan>,
    /// The by-name projections' extra launches.
    pub(super) by: ByLaunches,
}

impl GdnPlan {
    /// The sites that read the mix's rows.
    pub(super) fn input_sites(&self) -> [&str; 3] {
        [&self.qkv, &self.z, &self.beta_alpha]
    }
}

impl QsaPlan {
    /// The sites that read the mix's rows.
    pub(super) fn input_sites(&self) -> [&str; 5] {
        [&self.q, &self.k, &self.v, &self.idx_k, &self.idx_q]
    }
}

impl FfnPlan {
    /// The shared expert's sites that read the block's input rows.
    pub(super) fn shared_inputs(&self) -> [&str; 2] {
        [&self.gate_sh, &self.up_sh]
    }
}

impl PlePlan {
    /// The sites that read the PLE rows.
    pub(super) fn input_sites(&self) -> [&str; 2] {
        [&self.key, &self.value]
    }
}

impl Layer38 {
    /// The layer's sites that read model-width rows: the mixer's, the shared
    /// expert's gate and up, and the PLE site's.
    pub(super) fn hidden_sites(&self) -> Vec<&str> {
        let mut sites = match &self.mixer {
            Mixer38::Gdn(p) => p.input_sites().to_vec(),
            Mixer38::Qsa(p) => p.input_sites().to_vec(),
        };
        sites.extend(self.ffn.shared_inputs());
        sites.extend(self.ple.iter().flat_map(PlePlan::input_sites));
        sites
    }

    /// The layer's site that reads attention-width rows: the mixer's output
    /// projection.
    pub(super) fn attn_site(&self) -> &str {
        match &self.mixer {
            Mixer38::Gdn(p) => &p.ssm_out,
            Mixer38::Qsa(p) => &p.out,
        }
    }

    /// The layer's dense sites a walk projects by name ([`dense::ByName`]):
    /// the mixer's, the shared expert's three and the PLE site's. The joined
    /// β·α stack is not among them: it reads the f32 rows, whole at every
    /// row count.
    pub(super) fn projected(&self) -> Vec<&str> {
        let mut sites: Vec<&str> = match &self.mixer {
            Mixer38::Gdn(p) => vec![&p.qkv, &p.z, &p.ssm_out],
            Mixer38::Qsa(p) => vec![&p.q, &p.k, &p.v, &p.out, &p.idx_k, &p.idx_q],
        };
        sites.extend([&*self.ffn.gate_sh, &*self.ffn.up_sh, &*self.ffn.down_sh]);
        sites.extend(self.ple.iter().flat_map(PlePlan::input_sites));
        sites
    }

    /// The launches the layer's by-name projections add to a walk over `m`
    /// columns ([`ByLaunches`]).
    pub(super) fn by_extra(&self, m: usize) -> usize {
        self.by.0[m - 1]
    }

    /// The layer's mixes that enter in one launch ([`HcSite::enters`]).
    pub(super) fn entries(&self) -> usize {
        usize::from(self.attn_hc.enters) + usize::from(self.ffn_hc.enters)
    }

    /// The launches a walk goes without where a selecting mixer's sites that
    /// read the mix's rows share one: all five at one row on the f32 arm
    /// (`one`, [`QsaPlan::joined`]), else the BF16 ones ([`QsaPlan::wide`]).
    pub(super) fn joined_saves(&self, one: bool) -> usize {
        match &self.mixer {
            Mixer38::Qsa(p) if one && p.joined => p.input_sites().len() - 1,
            Mixer38::Qsa(p) => p.wide.saves(),
            Mixer38::Gdn(_) => 0,
        }
    }

    /// The launches the narrow arm adds to a walk of the layer: the mixer's
    /// input rows and the shared expert's packed as BF16 pairs where their mix
    /// did not write the pairs itself ([`HcSite::narrow`]), and the output
    /// projection's rows. The SwiGLU writes the shared down's pairs itself.
    pub(super) fn narrow_packs(&self) -> usize {
        let mixer = match &self.mixer {
            Mixer38::Gdn(p) => p.narrow,
            Mixer38::Qsa(p) => p.narrow,
        };
        usize::from(mixer.input && !self.attn_hc.narrow)
            + usize::from(mixer.out)
            + usize::from(self.ffn.narrow.input && !self.ffn_hc.narrow)
    }
}

/// The joined name of layer `l`'s router with the shared gate.
pub(super) fn router(l: usize) -> String {
    format!("derived.blk.{l}.ffn_gate_inp_sh")
}

/// The head's mix site.
pub(super) fn head_site() -> HcSite {
    HcSite {
        norm: model::arch::qwen35moe::names::output_hc_norm(),
        down: model::arch::qwen35moe::names::output_hc_down(),
        up: model::arch::qwen35moe::names::output_hc_up(),
        inject: None,
        narrow: false,
        enters: false,
    }
}

fn site(l: usize, sub: model::arch::qwen35moe::names::Sub) -> HcSite {
    HcSite {
        norm: model::arch::qwen35moe::names::hc_norm(l, sub),
        down: model::arch::qwen35moe::names::hc_down(l, sub),
        up: model::arch::qwen35moe::names::hc_up(l, sub),
        inject: Some(model::arch::qwen35moe::names::hc_inject(l, sub)),
        narrow: false,
        enters: false,
    }
}

/// What the description says layer `l` runs, checked against [`geo`]; the
/// description's other layers are the caller's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind38 {
    Gdn,
    Qsa,
}

/// The chain's shape a description gives ([`read`]).
pub(super) struct Shape38 {
    /// Every layer's kind.
    pub(super) kinds: Vec<Kind38>,
    /// Per-model dimensions validated against the kernels.
    pub(super) geo: Geo38,
    /// The router's instance.
    pub(super) router: RouterDims,
    /// The rope base.
    pub(super) base: f32,
    /// The PLE site's layer.
    pub(super) ple: usize,
}

/// The chain's shape from `spec`. A layer, a width or a rule the kernels are
/// not built for is refused by name with its layer.
pub(super) fn read(spec: &ModelSpec) -> Result<Shape38, GpuError> {
    let hidden = spec.hidden as usize;
    let rank = spec.hc.and_then(|h| match h.kind {
        HcKind::Gated { rank } if h.streams as usize == geo::STREAMS => Some(rank),
        _ => None,
    });
    let hc_ok = rank.is_some_and(|r| Geometry::new(geo::STREAMS as u32, r, spec.hidden).is_ok());
    let ple_ok = ple::ROWS.contains(&hidden)
        && spec.engram.is_some_and(|e| {
            (e.max_ngram as usize - 1) * e.heads as usize * e.key_length as usize == hidden
                && matches!(e.rule, NgramRule::Ple { conv, dilation, .. }
                    if conv as usize == geo::PLE_TAPS && dilation as usize == geo::PLE_DILATION)
        });
    if !hc_ok || !ple_ok || !spec.mtp.is_empty() {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "hidden {} streams {:?} engram {:?} mtp layers {}; the kernels take hidden in \
                 {:?}, {} gated streams of a supported rank, a PLE site of `hidden` values a \
                 token through a {}-tap conv {} apart, and no next-token layer",
                spec.hidden,
                spec.hc,
                spec.engram,
                spec.mtp.len(),
                ple::ROWS,
                geo::STREAMS,
                geo::PLE_TAPS,
                geo::PLE_DILATION
            ),
        ));
    }
    let rank = rank.expect("hc_ok checked rank") as usize;
    let mut kinds = Vec::with_capacity(spec.layers.len());
    let (mut base, mut ple_layer, mut router) = (None, None, None);
    let (mut n_head, mut v_heads) = (None::<usize>, None::<usize>);
    let mut moe_dims: Option<(usize, usize, usize)> = None;
    for (l, s) in spec.layers.iter().enumerate() {
        let refuse = |d: String| GpuError::shape(WHAT, format!("layer {l}: {d}"));
        if s.residual != Residual::Hc {
            return Err(refuse(
                "a plain residual; every layer runs in the streams".into(),
            ));
        }
        match s.extras.as_slice() {
            [] => {}
            [Extra::Ple] if ple_layer.is_none() && l > 0 => ple_layer = Some(l),
            other => {
                return Err(refuse(format!(
                    "extras {other:?}; the program runs one PLE site, on a layer after the first"
                )));
            }
        }
        kinds.push(match &s.mixer {
            Mixer::DeltaRule(d) => {
                let vh = d.v_heads as usize;
                let fits = d.kind
                    == DeltaKind::Gdn {
                        khead_map: SpecMap::Tiled,
                        gate: GDN_GATE,
                    }
                    && d.k_heads as usize == geo::K_HEADS
                    && vh > 0
                    && vh.is_multiple_of(geo::K_HEADS)
                    && d.d as usize == linear::HEAD
                    && d.conv as usize == linear::CONV_TAPS;
                if !fits {
                    return Err(refuse(format!(
                        "delta rule {d:?}; the kernels take a sigmoid-gated GDN of {} key heads \
                         of {} (tiled) with a {}-tap conv",
                        geo::K_HEADS,
                        linear::HEAD,
                        linear::CONV_TAPS
                    )));
                }
                match v_heads {
                    None => v_heads = Some(vh),
                    Some(prev) if prev == vh => {}
                    Some(prev) => {
                        return Err(refuse(format!(
                            "delta value heads {vh} after {prev}; the program runs one shape"
                        )));
                    }
                }
                Kind38::Gdn
            }
            Mixer::Gqa(g) => {
                if !gqa_fits(g) {
                    return Err(refuse(format!(
                        "attention {g:?}; the kernels take {} kv heads of {}, query heads a \
                         multiple of {}, q/k norms, the output gate, the first {} values turned \
                         by NEOX (IMROPE sections covering them) and the mean-pool selector of \
                         {} heads of {}, pools of {} and {} tokens kept",
                        geo::N_KV,
                        geo::HEAD,
                        flash_gqa::PACK_4 * geo::N_KV,
                        geo::ROPE,
                        geo::IDX_HEADS,
                        geo::IDX_DIM,
                        geo::POOL,
                        geo::TOP_K
                    )));
                }
                let nh = g.heads as usize;
                match n_head {
                    None => n_head = Some(nh),
                    Some(prev) if prev == nh => {}
                    Some(prev) => {
                        return Err(refuse(format!(
                            "attention query heads {nh} after {prev}; the program runs one shape"
                        )));
                    }
                }
                match base {
                    None => base = Some(g.rope.base),
                    Some(b) if b.to_bits() == g.rope.base.to_bits() => {}
                    Some(b) => {
                        return Err(refuse(format!(
                            "rope base {} after {b}; the table is one base's",
                            g.rope.base
                        )));
                    }
                }
                Kind38::Qsa
            }
            other @ (Mixer::Latent(_)
            | Mixer::Mamba2(_)
            | Mixer::ShortConv(_)
            | Mixer::RelBias(_)
            | Mixer::None) => {
                return Err(refuse(format!(
                    "{}, which no kernel here runs",
                    other.what()
                )));
            }
        });
        let Ffn::Moe(m) = &s.ffn else {
            return Err(refuse("a dense FFN; the program routes every layer".into()));
        };
        let (experts, n_used, ff) = (m.experts as usize, m.top_k as usize, m.expert_ff as usize);
        let shared_ok = m.shared.is_some_and(|sh| {
            sh.ff as usize == ff && sh.sigmoid_gate && sh.act == Act::SwiGlu { limit: None }
        });
        let plain = m.router.score == Score::Softmax
            && m.router.norm == RouterNorm::SelectedSum
            && !m.router.bias
            && !m.router.hash
            && m.router.scale == 1.0;
        let dims = RouterDims::of(MoeShape::of(m)).map_err(|e| refuse(e.to_string()))?;
        let fits = ff > 0
            && ff.is_multiple_of(32)
            && CardSlots::of(n_used).is_some()
            && q38::SLOT_COUNTS.contains(&n_used)
            && m.act == Act::SwiGlu { limit: None }
            && plain
            && shared_ok
            && dims.gated()
            && dims.slots() == n_used + 1;
        if !fits {
            return Err(refuse(format!(
                "experts {m:?}; the program routes SwiGLU experts with slots in {:?} by a \
                 renormalized softmax at scale 1, with a matching sigmoid-gated shared expert",
                q38::SLOT_COUNTS
            )));
        }
        match moe_dims {
            None => moe_dims = Some((experts, n_used, ff)),
            Some(prev) if prev == (experts, n_used, ff) => {}
            Some(prev) => {
                return Err(refuse(format!(
                    "experts ({experts}, {n_used}, {ff}) after {prev:?}; the program runs one shape"
                )));
            }
        }
        router.get_or_insert(dims);
    }
    let base = base.ok_or(GpuError::shape(
        WHAT,
        "no attention layer to read the rope base from",
    ))?;
    let n_head = n_head.ok_or(GpuError::shape(WHAT, "no attention layer"))?;
    let v_heads = v_heads.ok_or(GpuError::shape(WHAT, "no delta-rule layer"))?;
    if v_heads * linear::HEAD != n_head * geo::HEAD {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "delta width {} != attention width {}; the arena shares their output width",
                v_heads * linear::HEAD,
                n_head * geo::HEAD
            ),
        ));
    }
    let ple = ple_layer.ok_or(GpuError::shape(WHAT, "no PLE site on any layer"))?;
    let router = router.ok_or(GpuError::shape(WHAT, "no layer"))?;
    let (experts, n_used, ff) = moe_dims.ok_or(GpuError::shape(WHAT, "no layer"))?;
    if super::scratch38::ROUTE_ROWS * (n_used + 1) > crate::gemm::GEMM_MAX_SLOTS
        || super::ubatch::UBATCH * n_used > crate::gemm::GEMM_MAX_SLOTS
    {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "n_used {n_used} passes the GEMM route table's {} slots",
                crate::gemm::GEMM_MAX_SLOTS
            ),
        ));
    }
    let geo = Geo38 {
        hidden,
        rank,
        n_head,
        v_heads,
        ff,
        experts,
        n_used,
    };
    Ok(Shape38 {
        kinds,
        geo,
        router,
        base,
        ple,
    })
}

/// Whether `g` is the selecting gated attention the kernels run.
fn gqa_fits(g: &Gqa) -> bool {
    let rope_ok = |r: &model::arch::models::Rope| {
        turns_as_neox(r.mode, r.dims)
            && r.dims as usize == geo::ROPE
            && r.yarn.is_none()
            && !r.factors
    };
    let select_ok = match g.select {
        Some(Selector::TokenPool {
            heads,
            d,
            top_k,
            pool,
            rule: PoolRule::Mean { rope },
        }) => {
            (heads as usize, d as usize, top_k as usize, pool as usize)
                == (geo::IDX_HEADS, geo::IDX_DIM, geo::TOP_K, geo::POOL)
                && rope_ok(&rope)
                && rope.base.to_bits() == g.rope.base.to_bits()
        }
        _ => false,
    };
    let nh = g.heads as usize;
    nh > 0
        && nh.is_multiple_of(flash_gqa::PACK_4 * geo::N_KV)
        && (g.kv_heads as usize, g.head_dim as usize) == (geo::N_KV, geo::HEAD)
        && g.qk_norm
        && g.out_gate == OutGate::Packed
        && rope_ok(&g.rope)
        && select_ok
}

/// Every layer's plan from its kind, `ple` the PLE site's layer, each weight
/// checked against the geometry `g`: type and shape. A dense projection, the
/// indexer's two among them, is of a type the common site projects by name
/// (`site::PROJECTED`: the f32 rows' families, the K-quants and IQ4_XS), each
/// tensor's own: the walks pick its launch by the resident form. The joined
/// β·α stack is of an f32 rows' family (`site::BY_NAME`). An HC matrix is one
/// `HcMatrix::of` reads. The gains, the conv and the injects are F32 (the
/// load widens a BF16 one, `ModelTensors::bf16_words`); the router is F32 or
/// a BF16 one's words, which its kernels read either way. `beside` is
/// [`crate::Gpu::beside`]'s, by which a by-name projection picks its launch
/// ([`ByLaunches`]).
pub(super) fn plans(
    w: &Weights,
    kinds: &[Kind38],
    ple: usize,
    g: Geo38,
    beside: Beside,
) -> Result<Vec<Layer38>, GpuError> {
    use geo::{HEAD, IDX_DIM, IDX_HEADS, KV, STREAMS};
    let (hidden, rank, wide) = (g.hidden, g.rank, g.wide());
    let (attn, q_rows, ff, experts) = (g.attn(), g.q_rows(), g.ff, g.experts);
    let gdn = g.gdn();
    let check_site = |s: &HcSite| -> Result<(), GpuError> {
        f32_len(w, &s.norm, wide)?;
        hc_shape(w, &s.down, rank, wide)?;
        hc_shape(w, &s.up, wide, rank)?;
        if let Some(inj) = &s.inject {
            f32_shape(w, inj, STREAMS, wide)?;
        }
        Ok(())
    };
    check_site(&head_site())?;
    let mut plans = kinds
        .iter()
        .enumerate()
        .map(|(l, kind)| {
            let mixer = match kind {
                Kind38::Gdn => {
                    let mut p = GdnPlan {
                        qkv: model::arch::qwen35moe::names::attn_qkv(l),
                        z: model::arch::qwen35moe::names::attn_gate(l),
                        beta_alpha: beta_alpha(l),
                        conv: model::arch::qwen35moe::names::ssm_conv1d(l),
                        dt_bias: model::arch::qwen35moe::names::ssm_dt_bias(l),
                        ssm_a: model::arch::qwen35moe::names::ssm_a(l),
                        ssm_norm: model::arch::qwen35moe::names::ssm_norm(l),
                        ssm_out: model::arch::qwen35moe::names::ssm_out(l),
                        narrow: NarrowIo::default(),
                    };
                    let (c, nv) = (gdn.channels(), gdn.n_v);
                    projected_shape(w, &p.qkv, c, hidden)?;
                    projected_shape(w, &p.z, nv * linear::HEAD, hidden)?;
                    dense_shape(w, &p.beta_alpha, 2 * nv, hidden)?;
                    f32_len(w, &p.conv, c * linear::CONV_TAPS)?;
                    f32_len(w, &p.dt_bias, nv)?;
                    f32_len(w, &p.ssm_a, nv)?;
                    f32_len(w, &p.ssm_norm, linear::HEAD)?;
                    projected_shape(w, &p.ssm_out, hidden, nv * linear::HEAD)?;
                    p.narrow = NarrowIo::of(w, &p.input_sites(), &p.ssm_out)?;
                    Mixer38::Gdn(p)
                }
                Kind38::Qsa => {
                    let mut p = QsaPlan {
                        q: model::arch::qwen35moe::names::attn_q(l),
                        k: model::arch::qwen35moe::names::attn_k(l),
                        v: model::arch::qwen35moe::names::attn_v(l),
                        q_norm: model::arch::qwen35moe::names::attn_q_norm(l),
                        k_norm: model::arch::qwen35moe::names::attn_k_norm(l),
                        out: model::arch::qwen35moe::names::attn_output(l),
                        idx_k: model::arch::qwen35moe::names::indexer_k_proj(l),
                        idx_q: model::arch::qwen35moe::names::indexer_q_proj(l),
                        idx_k_norm: model::arch::qwen35moe::names::indexer_k_norm(l),
                        idx_q_norm: model::arch::qwen35moe::names::indexer_q_norm(l),
                        narrow: NarrowIo::default(),
                        joined: false,
                        wide: WideJoin::None,
                    };
                    projected_shape(w, &p.q, q_rows, hidden)?;
                    projected_shape(w, &p.k, KV, hidden)?;
                    projected_shape(w, &p.v, KV, hidden)?;
                    f32_len(w, &p.q_norm, HEAD)?;
                    f32_len(w, &p.k_norm, HEAD)?;
                    projected_shape(w, &p.out, hidden, attn)?;
                    projected_shape(w, &p.idx_k, IDX_DIM, hidden)?;
                    projected_shape(w, &p.idx_q, IDX_HEADS * IDX_DIM, hidden)?;
                    f32_len(w, &p.idx_k_norm, IDX_DIM)?;
                    f32_len(w, &p.idx_q_norm, IDX_DIM)?;
                    p.narrow = NarrowIo::of(w, &p.input_sites(), &p.out)?;
                    p.joined = dense::join_fits(w, [&p.q, &p.k, &p.v], [&p.idx_k, &p.idx_q])?;
                    p.wide = WideJoin::of(w, &p)?;
                    Mixer38::Qsa(p)
                }
            };
            let mut ffn = FfnPlan {
                router: router(l),
                gate_sh: model::arch::qwen35moe::names::ffn_gate_shexp(l),
                up_sh: model::arch::qwen35moe::names::ffn_up_shexp(l),
                down_sh: model::arch::qwen35moe::names::ffn_down_shexp(l),
                narrow: NarrowIo::default(),
            };
            dense::resident_site(
                w,
                WHAT,
                &ffn.router,
                (experts + 1, hidden),
                &[SiteTy::F32, SiteTy::Bf16],
            )?;
            projected_shape(w, &ffn.gate_sh, ff, hidden)?;
            projected_shape(w, &ffn.up_sh, ff, hidden)?;
            projected_shape(w, &ffn.down_sh, hidden, ff)?;
            ffn.narrow = NarrowIo::of(w, &ffn.shared_inputs(), &ffn.down_sh)?;
            let ple = if l == ple {
                let p = PlePlan {
                    key: model::arch::qwen35moe::names::ple_key(l),
                    value: model::arch::qwen35moe::names::ple_value(l),
                    norm_key: model::arch::qwen35moe::names::ple_norm_key(l),
                    norm_query: model::arch::qwen35moe::names::ple_norm_query(l),
                    norm_conv: model::arch::qwen35moe::names::ple_norm_conv(l),
                    conv: model::arch::qwen35moe::names::ple_conv1d(l),
                };
                projected_shape(w, &p.key, wide, hidden)?;
                projected_shape(w, &p.value, hidden, hidden)?;
                for gain in [&p.norm_key, &p.norm_query, &p.norm_conv] {
                    f32_len(w, gain, wide)?;
                }
                f32_len(w, &p.conv, geo::PLE_TAPS * wide)?;
                Some(p)
            } else {
                None
            };
            let formed = |sub| {
                let s = site(l, sub);
                check_site(&s)?;
                s.formed(w, g)
            };
            let attn_hc = formed(model::arch::qwen35moe::names::Sub::Attn)?;
            let ffn_hc = formed(model::arch::qwen35moe::names::Sub::Ffn)?;
            let mut layer = Layer38 {
                attn_hc,
                mixer,
                ffn_hc,
                ffn,
                ple,
                by: ByLaunches::default(),
            };
            layer.by = by_launches(w, &layer, beside)?;
            Ok(layer)
        })
        .collect::<Result<Vec<Layer38>, GpuError>>()?;
    settle_entries(&mut plans, head_site().formed(w, g)?.enters);
    Ok(plans)
}

/// The mixes of `plans` that enter in one launch ([`HcSite::enters`]).
fn entries(plans: &[Layer38]) -> usize {
    plans.iter().map(Layer38::entries).sum()
}

/// Whether the head's mix enters in one launch: where the layers' entries are
/// odd. An entry moves the streams to their other buffer, and a walk leaves its
/// last ones where one without entries does (`scratch38::final_res`), so a walk's
/// entries are even.
pub(super) fn head_enters(plans: &[Layer38]) -> bool {
    !entries(plans).is_multiple_of(2)
}

/// Settle which mixes of `plans` enter in one launch: none that reads plain
/// streams (a PLE site's past layer 0), and one less where the layers' would be
/// odd and the head's mix has no entry (`head`) to make them even.
fn settle_entries(plans: &mut [Layer38], head: bool) {
    for p in plans.iter_mut().skip(1).filter(|p| p.ple.is_some()) {
        p.attn_hc.enters = false;
    }
    let sites = plans
        .iter_mut()
        .flat_map(|p| [&mut p.attn_hc, &mut p.ffn_hc]);
    even_entries(sites.map(|s| &mut s.enters), head);
}

/// Clear the first set of `enters` where the set ones are odd and `head` cannot
/// add its own to them.
fn even_entries<'a>(enters: impl Iterator<Item = &'a mut bool>, head: bool) {
    let mut set: Vec<&mut bool> = enters.filter(|e| **e).collect();
    if let (false, Some(first)) = (head || set.len().is_multiple_of(2), set.first_mut()) {
        **first = false;
    }
}

/// The dense sites of `plans` whose resident type reads q8_1 rows (the
/// K-quants, NVFP4): the sites a [`dense::ByName`] holds forms for. None on a
/// file whose sites all read the f32 rows or q8 blocks of 32.
pub(super) fn q8_1_sites<'p>(w: &Weights, plans: &'p [Layer38]) -> Result<Vec<&'p str>, GpuError> {
    let mut sites = Vec::new();
    for name in plans.iter().flat_map(Layer38::projected) {
        if dense::resident_type(w, WHAT, name)?.reads() == dense::Form::Q8x128 {
            sites.push(name);
        }
    }
    Ok(sites)
}

/// The extra launches of `layer`'s by-name projections from its sites'
/// resident types, on a device of `beside` ([`dense::by_name_extra`]).
fn by_launches(w: &Weights, layer: &Layer38, beside: Beside) -> Result<ByLaunches, GpuError> {
    let mut by = ByLaunches::default();
    for name in layer.projected() {
        let site = (
            dense::resident_type(w, WHAT, name)?,
            w.resident(WHAT, name)?.k(),
        );
        for (m, n) in (1..).zip(&mut by.0) {
            *n += dense::by_name_extra(site, m, beside);
        }
    }
    // The gated norm of a delta layer quantizes its output projection's rows.
    if let Mixer38::Gdn(p) = &layer.mixer
        && dense::resident_type(w, WHAT, &p.ssm_out)?.reads() == dense::Form::Q8x128
    {
        by.0.iter_mut().for_each(|n| *n -= 1);
    }
    Ok(by)
}

/// The resident weight `name`, `rows` rows of `k` values, of a type the
/// common dense site launches by name on both walks (`site::BY_NAME`): the f32
/// rows' families, which the joined β·α stack reads whole.
fn dense_shape(w: &Weights, name: &str, rows: usize, k: usize) -> Result<(), GpuError> {
    dense::resident_site(w, WHAT, name, (rows, k), &dense::BY_NAME).map(drop)
}

/// Values of a K-quant super-block, which a q8_1 row holds whole.
const SUPER_BLOCK: usize = 256;

/// The resident weight `name`, `rows` rows of `k` values, of a type a
/// by-name projection launches (`site::PROJECTED`: every dense family but
/// Q5_0, the K-quants, IQ4_XS and NVFP4 over the q8_1 rows of their input); another
/// type or shape is refused by name.
fn projected_shape(w: &Weights, name: &str, rows: usize, k: usize) -> Result<(), GpuError> {
    let ty = dense::resident_site(w, WHAT, name, (rows, k), &dense::PROJECTED)?;
    whole_q8_1_rows(name, ty, k)
}

/// A site of type `ty` over rows of `k` values that reads q8_1 rows (the
/// K-quants, IQ4_XS, NVFP4) holds whole super-blocks of 256; another is
/// refused by name. The rule reads the file's own `k`: Qwen3.8's shared
/// expert down (K = 640) refuses these types, Qwen4-35B-A3B's (K = 512)
/// takes them.
fn whole_q8_1_rows(name: &str, ty: dense::SiteTy, k: usize) -> Result<(), GpuError> {
    if ty.reads() == dense::Form::Q8x128 && !k.is_multiple_of(SUPER_BLOCK) {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "{name} is {ty} over rows of {k} values: a q8_1 row is whole super-blocks of {SUPER_BLOCK}"
            ),
        ));
    }
    Ok(())
}

/// The resident HC matrix `name` in a form `HcMatrix::of` reads, `rows`
/// rows of `k` values; another form or shape is refused by name.
fn hc_shape(w: &Weights, name: &str, rows: usize, k: usize) -> Result<(), GpuError> {
    let m = HcMatrix::of(w, WHAT, name)?;
    let got = m
        .shape()
        .map_err(|e| GpuError::shape(WHAT, format!("{name}: {e}")))?;
    let packed_q8 = matches!(m, HcMatrix::Q8_0 { .. })
        && got == ((rows + geo::STREAMS).next_multiple_of(16), k);
    if got == (rows, k) || packed_q8 {
        Ok(())
    } else {
        Err(GpuError::shape(
            WHAT,
            format!(
                "{name} is {} rows of {}, the kernels read {rows} of {k}",
                got.0, got.1
            ),
        ))
    }
}

/// The resident F32 plane of `name`, `rows` rows of `k`; refused otherwise.
fn f32_shape(w: &Weights, name: &str, rows: usize, k: usize) -> Result<(), GpuError> {
    dense::site(w, WHAT, name, (rows, k), SiteTy::F32)
}

/// The resident F32 plane of `name`, `len` values in all; refused otherwise.
fn f32_len(w: &Weights, name: &str, len: usize) -> Result<(), GpuError> {
    match w.get(name) {
        Some(DevWeight::F32 { w: t, .. }) if t.buf().len() == len => Ok(()),
        Some(DevWeight::F32 { w: t, .. }) => Err(GpuError::shape(
            WHAT,
            format!(
                "{name} holds {} values, the kernels read {len}",
                t.buf().len()
            ),
        )),
        Some(_) => Err(GpuError::tensor(WHAT, name, "F32")),
        None => Err(GpuError::tensor(WHAT, name, "resident")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A walk's entries are even, the head's among them where it has one: an odd
    /// count stands with the head's and loses one without it, an even count and
    /// none stand as they are.
    #[test]
    fn a_walks_entries_are_even() {
        for (sites, head, want) in [
            (
                vec![true, false, true, true],
                true,
                vec![true, false, true, true],
            ),
            (
                vec![false, true, true, true],
                false,
                vec![false, false, true, true],
            ),
            (vec![true, false, true], false, vec![true, false, true]),
            (vec![true, false, true], true, vec![true, false, true]),
            (vec![true], false, vec![false]),
            (vec![false, false], false, vec![false, false]),
            (vec![], false, vec![]),
        ] {
            let mut got = sites.clone();
            even_entries(got.iter_mut(), head);
            assert_eq!(got, want, "{sites:?}, head {head}");
            let on = got.iter().filter(|e| **e).count();
            assert!(head || on.is_multiple_of(2), "{sites:?}: {on} entries");
        }
    }

    /// The shared expert's down of a qwen4exp file: Qwen3.8's K = 640 is
    /// refused in every type that reads q8_1 rows and taken in the f32-row
    /// types; Qwen4-35B-A3B's K = 512 is taken in both.
    #[test]
    fn a_q8_1_site_is_whole_super_blocks_of_the_files_k() {
        let name = "blk.0.ffn_down_shexp.weight";
        let q8_1 = [
            dense::SiteTy::Q3K,
            dense::SiteTy::Q4K,
            dense::SiteTy::Q5K,
            dense::SiteTy::Q6K,
            dense::SiteTy::Iq4Xs,
            dense::SiteTy::Iq3S,
            dense::SiteTy::Q2_0,
            dense::SiteTy::Nvfp4,
        ];
        let f32_rows = [
            dense::SiteTy::Q8_0,
            dense::SiteTy::F32,
            dense::SiteTy::Mxfp8,
            dense::SiteTy::Fp8B128,
            dense::SiteTy::Bf16,
        ];
        for ty in q8_1 {
            assert_eq!(ty.reads(), dense::Form::Q8x128, "{ty}");
            let e = whole_q8_1_rows(name, ty, 640)
                .expect_err("K = 640")
                .to_string();
            assert!(e.contains("whole super-blocks of 256"), "{ty}: {e}");
            assert!(whole_q8_1_rows(name, ty, 512).is_ok(), "{ty} at K = 512");
        }
        for ty in f32_rows.into_iter() {
            assert!(whole_q8_1_rows(name, ty, 640).is_ok(), "{ty} at K = 640");
            assert!(whole_q8_1_rows(name, ty, 512).is_ok(), "{ty} at K = 512");
        }
    }
}
