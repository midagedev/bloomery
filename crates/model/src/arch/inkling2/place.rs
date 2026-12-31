//! An Inkling 2 file's placement inputs: the family's half of the path from the file's headers to
//! a plan. The tensors' roles, the typed description and the trunk's stores over its layer visits
//! ([`place_hybrid::KvLayout::of_visits`]) are read once ([`Inputs::describe`];
//! [`Inputs::read`] refuses a file whose features no program runs, every one listed — the
//! coverage list is the work queue of the rounds that build one). The plan itself
//! ([`Inputs::plan`]) is the Inkling 2 body's ([`Program::Inkling2Body`]): every routed stack of a
//! type the body's card leg runs goes to the card by the expert rule beside the dense weights,
//! the visits' K and V and their convolution states — the weights once per stored layer (a
//! looped layer's passes share them: the file holds one set), the stores once per visit — and,
//! beside them on the card, the prompt pass's buffers ([`pass_bytes`] of [`pass_shape`] at
//! [`pass_rows`]), the one formula the load holds the pass it makes to.

use std::num::NonZeroUsize;
use std::sync::Arc;

use bloomery_placement::slots::{SeqTerms, Stores};
use gguf::card::CardFormat;
use gguf::{GgmlType, Split};
use models::{LoopSpec, ModelSpec, visits};

use super::hparams::{Hparams, Loop};
use super::names::{self, Inp};
use super::spec;
use crate::arch::coverage;
use crate::arch::place_hybrid::{self, RingForms};
use crate::placement::accepts::{Program, leg_card_format, routed_rule};
use crate::placement::kernels::{attention::Forms, wide_act_bytes};
use crate::placement::{
    Machine, ModelTensor, ModelTensors, PlacementError, Plan, PlanLevers, Role, Unimplemented,
    plan_routed_reserving, visit_weights,
};

pub use crate::arch::place_hybrid::KvLayout;

/// What a plan of an Inkling 2 file is made from: every tensor with its role, the typed
/// description the coverage check reads, and the trunk's stores over its layer visits.
#[derive(Clone, Debug)]
pub struct Inputs {
    /// The file's hyperparameters, carried for the body and never read here.
    pub hp: Hparams,
    /// Every tensor with its role, and the model's layer and expert counts.
    pub model: ModelTensors,
    /// The typed model description.
    pub spec: ModelSpec,
    /// The trunk's stores, a visit a slot ([`KvLayout::of_visits`]), the windowless visits' K and
    /// V planes declared as rooms ([`KvLayout::rel_bias_rooms`]): a plan under a K/V floor
    /// (`BLOOMERY_KV_FLOOR`, the mixed load's server default) spreads the experts at the floor's
    /// positions of those planes and every other term at the context.
    pub kv: KvLayout,
    /// The wide verify window the stores are counted for and a body opened from these inputs
    /// builds its conv rings for ([`Inputs::with_verify_window`]); `None` the captured verify's.
    pub verify_window: Option<WideVerify>,
    /// The tensors whose blocks the `.scale` beside them folds into
    /// ([`gguf::folded_scale_weight`]), which `model` does not list apart.
    folded: Vec<String>,
}

impl Inputs {
    /// `split`'s tensors' roles, then its description, then its stores, the first that fails being
    /// the error.
    pub fn describe(split: &Split) -> Result<Inputs, PlacementError> {
        let read = spec::read(split)?;
        let hp = Hparams::read(split)?;
        let kv = KvLayout::of_visits(&read.spec)?.with_rooms(KvLayout::rel_bias_rooms(&read.spec));
        Ok(Inputs {
            hp,
            model: read.tensors,
            spec: read.spec,
            kv,
            verify_window: None,
            folded: split
                .iter_tensors()
                .filter_map(|(_, t)| gguf::folded_scale_weight(split, &t.name))
                .collect(),
        })
    }

    /// The same inputs with the trunk's conv state counted at the ring a body builds for the
    /// verify window `window` ([`KvLayout::of_visits_with_pass`]), and the body opened from them
    /// building that ring: `taps − 1 + window.rows()` rows a visit where the inputs of
    /// [`Inputs::describe`] count the reach alone. The window's one other consumer is the body's
    /// own open ([`WideVerify`]).
    ///
    /// # Errors
    ///
    /// A layer whose stores [`KvLayout::of`] does not size, by layer.
    pub fn with_verify_window(self, window: WideVerify) -> Result<Inputs, PlacementError> {
        let kv = KvLayout::of_visits_with_pass(&self.spec, Some(window.rows()))?
            .with_rooms(KvLayout::rel_bias_rooms(&self.spec));
        Ok(Inputs {
            kv,
            verify_window: Some(window),
            ..self
        })
    }

    /// [`Inputs::describe`] with the refusals: `Err` for a file with a feature no program runs,
    /// every one listed.
    pub fn read(split: &Split) -> Result<Inputs, PlacementError> {
        let inputs = Inputs::describe(split)?;
        let missing = inputs.unimplemented();
        if missing.is_empty() {
            Ok(inputs)
        } else {
            Err(PlacementError::Unimplemented(missing))
        }
    }

    /// Every feature of the file no program in this tree runs, as [`coverage::check`] lists them.
    /// Empty for a file a program runs.
    pub fn unimplemented(&self) -> Vec<Unimplemented> {
        coverage::check(&self.spec, &self.model)
    }

    /// `self`, or — for a file with a feature the engine does not run —
    /// [`PlacementError::Unimplemented`] with every one listed.
    pub fn runnable(self) -> Result<Inputs, PlacementError> {
        let missing = self.unimplemented();
        if missing.is_empty() {
            Ok(self)
        } else {
            Err(PlacementError::Unimplemented(missing))
        }
    }

    /// The placement of the file on `machine` at `ctx_max` positions under the placement's
    /// `levers`: the routed stacks by the body's rule ([`routed_rule`] of
    /// [`Program::Inkling2Body`], each stack by its own type, so a fused gate·up stack plans whole)
    /// through the expert rule, the dense tensors where their roles say, the visits' stores on the
    /// cards that run their layers, and the prompt pass's buffers kept beside them out of every
    /// card's expert budget ([`Inputs::pass_reserve`] at `native_fp4`, whether the build carries
    /// the native FP4 products), counted as the stage card's prompt term.
    pub fn plan<'a>(
        &'a self,
        machine: &'a Machine,
        ctx_max: u64,
        levers: &PlanLevers,
        native_fp4: bool,
    ) -> Result<Plan<'a>, PlacementError> {
        self.plan_with_slots(machine, ctx_max, levers, native_fp4, NonZeroUsize::MIN)
    }

    /// [`Inputs::plan`] for `slots` resident sequences of `ctx_max` positions each: every visit's
    /// stores counted `slots` times on the card ([`SeqTerms::slots_of`]).
    pub fn plan_with_slots<'a>(
        &'a self,
        machine: &'a Machine,
        ctx_max: u64,
        levers: &PlanLevers,
        native_fp4: bool,
        slots: NonZeroUsize,
    ) -> Result<Plan<'a>, PlacementError> {
        let rule = routed_rule(Program::Inkling2Body);
        let reserve = self.pass_reserve(ctx_max, native_fp4)?;
        let kv = SeqTerms {
            layers: Stores {
                kv: &self.kv,
                count: self.model.layers,
            },
            draft: None,
            beside: 0,
        }
        .slots_of(slots.get() as u64);
        let mut plan =
            plan_routed_reserving(&self.model, machine, ctx_max, &kv, levers, rule, reserve)?;
        // The pass is reserved out of the expert budget above and is a term of the stage card's
        // count ([`CardTotals::grow_prompt`](crate::placement::CardTotals::grow_prompt)), as every
        // hybrid seat's is ([`crate::arch::hybrid`]): the card-byte invariant's count holds the
        // buffers the load makes, 226,754,140 B on the inkling2 fixture at 512 rows, which the
        // reserve alone left outside every term of the card. The reserve leaves every card's
        // expert budget (one budget formula for the expert rule), but the term is the stage card's
        // alone: the pass's buffers are made where the layers run and the rows of a pass live, the
        // card that runs layer 0 (`plan.cards[0]`, as [`CardTotals::stage_rows_bytes`] is its too);
        // a card the pass is not made on keeps its reserve as unspent room.
        if let Some(stage) = plan.cards.first_mut() {
            stage.grow_prompt(reserve);
        }
        Ok(plan)
    }

    /// The expert spread's weights for a mixed load of a looped trunk
    /// ([`PlanLevers::layer_weights`], which the caller that knows its load is mixed sets), `None`
    /// without a loop: a layer's visits a token ([`visit_weights`]), since a card slot of a core
    /// layer serves that many more picks than one outside it. A layer with an MXFP8 stack weighs nothing: its
    /// experts are the largest, lie past the core, and no residency machine moves their planes.
    #[must_use]
    pub fn loop_weights(&self) -> Option<Arc<[f64]>> {
        let mut w = visit_weights(&self.spec)?;
        for t in &self.model.tensors {
            if let (Role::RoutedExperts, GgmlType::MXFP8, Some(l)) = (t.role, t.ty, t.layer) {
                w[l] = 0.0;
            }
        }
        Some(w.into())
    }

    /// The routed stacks of a plan of the card counts `n_l` the card holds a share of.
    fn card_stacks<'a>(&'a self, n_l: &'a [u64]) -> impl Iterator<Item = &'a ModelTensor> {
        self.model.tensors.iter().filter(|t| {
            t.role == Role::RoutedExperts
                && t.layer.and_then(|l| n_l.get(l)).is_some_and(|&n| n > 0)
        })
    }

    /// The first routed stack the card holds a share of, under the card counts `n_l`, that the
    /// residency machine's source stages no expert of: MXFP8 planes, or blocks the `.scale` beside
    /// them folds into, which would land unscaled. `None` where the machine moves every one.
    #[must_use]
    pub fn fixed_stack<'a>(&'a self, n_l: &'a [u64]) -> Option<&'a ModelTensor> {
        self.card_stacks(n_l)
            .find(|t| t.ty == GgmlType::MXFP8 || self.folded.contains(&t.name))
    }

    /// Whether the card gives experts back for the cache's pages as a session grows past a K/V
    /// floor, under the card counts `n_l`: every stack it holds a share of is a room of file
    /// blocks (a stack in planes is plain buffers, with no page to give), and the layers share the
    /// card evenly (the machine takes the same count of slots off each, so a spread by
    /// [`Inputs::loop_weights`] gives back only what its smallest layer holds). Under any other
    /// plan the cache of the whole context is the plan's.
    #[must_use]
    pub fn gives_back(&self, n_l: &[u64], levers: &PlanLevers) -> bool {
        levers.layer_weights.is_none()
            && self
                .card_stacks(n_l)
                .all(|t| t.ty != GgmlType::MXFP8 && leg_card_format(t.ty) == CardFormat::KQuant)
    }

    /// The card bytes of the prompt pass a load at `ctx_max` positions makes on a build that
    /// carries the native FP4 products or not (`native_fp4`): [`pass_bytes`] of the file's
    /// [`pass_shape`] at [`pass_rows`]. A site tensor missing or of a type no site entry runs is
    /// refused by name.
    pub fn pass_reserve(&self, ctx_max: u64, native_fp4: bool) -> Result<u64, PlacementError> {
        let shape = pass_shape(&self.hp, |name| {
            self.model
                .tensors
                .iter()
                .find(|t| t.name == name)
                .map(|t| t.ty)
        })?;
        let ctx = usize::try_from(ctx_max).unwrap_or(usize::MAX);
        Ok(pass_bytes(&shape, pass_rows(ctx), native_fp4))
    }
}

/// The most rows one prompt pass runs: the prompt batch a window ring keeps room for beside its
/// window ([`runtime::stores::PROMPT_BATCH`]), so a pass's appended keys never overwrite a key one
/// of its rows reads.
pub const PASS_ROWS: usize = 512;
const _: () = assert!(PASS_ROWS as u64 == runtime::stores::PROMPT_BATCH);

/// The rows a load's pass is cut for at `ctx` positions: [`PASS_ROWS`], or the context where it is
/// shorter.
#[must_use]
pub fn pass_rows(ctx: usize) -> usize {
    PASS_ROWS.min(ctx)
}

/// The most blocks a walk of `hp`'s visits banks at once: the stem's and the coda's block heads
/// plus, at the core, the prelude's and one pass's (every pass past the first restarts from the
/// prelude's banks). The step's bank and the pass's are cut by it.
#[must_use]
pub fn banked_most(hp: &Hparams) -> usize {
    banks_of(hp.n_layer, hp.block, hp.loop_)
}

/// [`banked_most`] of `n_layer` stored layers in blocks of `block` around the loop `lp`.
fn banks_of(n_layer: usize, block: usize, lp: Option<Loop>) -> usize {
    let core = lp.filter(|lp| lp.passes > 1);
    let spec = lp.map(|lp| LoopSpec {
        core_start: lp.core_start as u32,
        core_end: lp.core_end as u32,
        passes: lp.passes as u32,
        gate_rank: Some(lp.gate_rank as u32),
        damp: false,
        later_window: None,
    });
    let (mut pushed, mut prelude, mut most) = (0usize, 0usize, 0usize);
    for v in visits(n_layer, spec) {
        let l = v.layer as usize;
        if let Some(lp) = core
            && l == lp.core_start
        {
            if v.pass == 0 {
                prelude = pushed;
            } else {
                pushed = prelude;
            }
        }
        if l.is_multiple_of(block) {
            pushed += 1;
        }
        most = most.max(pushed);
    }
    most
}

/// The widths and forms the prompt pass's buffers are cut from: what every visit shares (the
/// body refuses layers whose widths differ), the bank's rows ([`banked_most`]), whether the core
/// loops (the message bank, the controllers' scratch and the pass edge's rows), and the file
/// types of the projection sites by the width they read: the model's (q, k, v, the relative rows,
/// the sinks, the gate and a windowless layer's conv taps) and the attention's (the output).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassShape {
    pub n: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head: usize,
    pub rel: usize,
    pub taps: usize,
    pub ff: usize,
    pub n_used: usize,
    pub n_expert: usize,
    pub banks: usize,
    pub rank: usize,
    pub looped: bool,
    pub inner: Vec<GgmlType>,
    pub outer: Vec<GgmlType>,
    /// The forms the route GEMMs read a role's rows in, each held where a layer's stack reads it
    /// (the gate and up: `ffn_gate_up_exps`, the down: `ffn_down_exps`): the q8_1 blocks of 128,
    /// the q8 blocks of 32 and, where a layer's stack is NVFP4, the native FP4 planes beside the
    /// latter, over which the pass's route GEMMs take the native FP4 product on a build that has
    /// it. A file whose layers mix the two holds both, and each layer's pass writes its own.
    pub gate_up: Forms,
    pub down: Forms,
}

/// The shape of `hp`'s prompt pass, its site types read by name through `ty_of` (the plan's
/// tensor list or the file's header). A site tensor `ty_of` does not find, or a routed stack
/// whose types no route GEMM reads, is refused by name.
pub fn pass_shape(
    hp: &Hparams,
    ty_of: impl Fn(&str) -> Option<GgmlType>,
) -> Result<PassShape, PlacementError> {
    let first = |v: &[usize], key: &str| {
        v.first().copied().ok_or_else(|| PlacementError::Metadata {
            key: key.to_string(),
            detail: "names no visit's value".to_string(),
        })
    };
    let ty = |name: String| {
        ty_of(&name).ok_or_else(|| PlacementError::Tensor {
            name,
            detail: "is not in the file: a prompt pass's projection reads it".to_string(),
        })
    };
    let (mut inner, mut outer) = (Vec::new(), Vec::new());
    let add = |set: &mut Vec<GgmlType>, t: GgmlType| {
        if !set.contains(&t) {
            set.push(t);
        }
    };
    let (mut gate_up, mut routed_down) = (Forms::default(), Forms::default());
    for l in 0..hp.n_layer {
        let blk = |s: &str| format!("blk.{l}.{s}");
        let mut sites = vec![
            blk("attn_q.weight"),
            blk("attn_k.weight"),
            blk("attn_v.weight"),
            names::attn_rel(l),
            names::attn_sink_proj(l),
            blk("attn_gate.weight"),
        ];
        if !hp.windowed[l] {
            sites.push(names::inp(l, Inp::ConvK));
            sites.push(names::inp(l, Inp::ConvV));
        }
        for s in sites {
            add(&mut inner, ty(s)?);
        }
        add(&mut outer, ty(blk("attn_output.weight"))?);
        let (fused, down) = (names::ffn_gate_up_exps(l), blk("ffn_down_exps.weight"));
        let (gate_up_ty, down_ty) = (ty(fused.clone())?, ty(down)?);
        let f = RingForms::of(gate_up_ty, down_ty).ok_or_else(|| PlacementError::Tensor {
            name: fused,
            detail: "is of a type no route GEMM reads: the prompt pass's experts run there"
                .to_string(),
        })?;
        for (held, blocks32, ty) in [
            (&mut gate_up, f.gate_up32, gate_up_ty),
            (&mut routed_down, f.down32, down_ty),
        ] {
            held.q32 |= blocks32;
            held.q128 |= !blocks32;
            held.fp4 |= ty == GgmlType::NVFP4;
        }
    }
    Ok(PassShape {
        n: hp.n_embd,
        n_head: first(&hp.n_head, "attention.head_count")?,
        n_kv: first(&hp.n_head_kv, "attention.head_count_kv")?,
        head: hp.head_dim,
        rel: hp.d_rel,
        taps: hp.conv,
        ff: first(&hp.expert_ff, "expert_feed_forward_length")?,
        n_used: first(&hp.n_used, "expert_used_count")?,
        n_expert: hp.n_expert,
        banks: banked_most(hp),
        rank: hp.loop_.map_or(0, |lp| lp.gate_rank),
        looped: hp.loop_.is_some_and(|lp| lp.passes > 1),
        inner,
        outer,
        gate_up,
        down: routed_down,
    })
}

/// Rows up to which a prompt pass is a few-block grid on every launch (a wide GEMM's grid is a
/// block a row tile and a column tile): its sibling projections run on side streams, the second
/// and third inputs of a three-input visit hold forms of their own for that many columns
/// ([`pass_bytes`]), and its mixes run the step's launch pair.
pub const SMALL_PASS_ROWS: usize = 32;

/// The widest verify window the body's conv rings can be built for, in rows: a window walked as a
/// small pass ([`SMALL_PASS_ROWS`]), the regime its launches are few-block grids in, and the
/// widest `BLOOMERY_RECALL_WIDE` word.
pub const WIDE_VERIFY_ROWS: usize = 32;
const _: () = assert!(WIDE_VERIFY_ROWS <= SMALL_PASS_ROWS);
const _: () = assert!(WIDE_VERIFY_ROWS > runtime::stores::PASS_ROWS);
const _: () = assert!(WIDE_VERIFY_ROWS == bloomery_levers::RECALL_WIDE_MAX);

/// A verify window wider than the captured verify's [`runtime::stores::PASS_ROWS`] rows and at
/// most [`WIDE_VERIFY_ROWS`]: the datum a body's conv rings and the plan's count of them are built
/// for. The one place a width is checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WideVerify(usize);

/// A verify window the body's conv rings cannot be built for: `rows` is not more than the captured
/// verify's rows and at most [`WIDE_VERIFY_ROWS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "a verify window of {rows} rows: the conv rings are built for a window of more than the \
     captured verify's {captured} rows and at most {most}",
    captured = runtime::stores::PASS_ROWS,
    most = WIDE_VERIFY_ROWS
)]
pub struct WideVerifyError {
    /// The rows asked.
    pub rows: usize,
}

impl WideVerify {
    /// The window of `rows` rows.
    ///
    /// # Errors
    ///
    /// A width the body's conv rings cannot be built for ([`WideVerifyError`]).
    pub const fn new(rows: usize) -> Result<WideVerify, WideVerifyError> {
        if rows > runtime::stores::PASS_ROWS && rows <= WIDE_VERIFY_ROWS {
            Ok(WideVerify(rows))
        } else {
            Err(WideVerifyError { rows })
        }
    }

    /// The window's rows.
    #[must_use]
    pub const fn rows(self) -> usize {
        self.0
    }
}

/// The card bytes of the buffers of a prompt pass of `rows` rows over `s`, four bytes a value:
///
/// - f32 rows of the model's width: the stream, the attention mix's three inputs, the three
///   controllers' outputs, the three normed inputs, the output projection (the embedding's rows
///   before their norm), the attention block's output, the feed-forward's input, its mix (the
///   head's mix after the last visit), its normed input, the routed sum and the post conv's
///   output — fourteen — and, where the core loops, the prelude's stream, the bank's last row, the
///   four message rows and the saved pass of LoopCD-Hidden (`BLOOMERY_INK2_LOOPCD`); the bank's
///   rows ([`PassShape::banks`] of them) and, where the core loops, the message bank's as many;
/// - f32 rows of the attention's widths: the query, the gate, the attention and its gated rows
///   (`n_head · head` each), the key and value before and after their convs (`n_kv · head` each),
///   the relative rows, the sinks, the two conv taps' rows (`n_kv · taps` each), each row's
///   factor and the windowed visits' unit factor; where the core loops, the controllers' scratch
///   (three modules of `rank`);
/// - the router's scores (`n_expert` a row) and weights (`n_used` a row) and the slots' down rows
///   (`n_used · n` a row);
/// - u32 words: the ids, the positions, the live key counts, the ring slots, the first position
///   word and the router's picks (`n_used` a row);
/// - the forms: the wide forms of the model's and the attention's site widths
///   ([`wide_act_bytes`] of their types) and, twice more at [`SMALL_PASS_ROWS`] columns or the
///   pass's rows if fewer, the model-width forms of a small pass's second and third inputs, the
///   one-expert route table
///   ([`place_hybrid::route_bytes`]) and the route block's buffers over the experts: the rows'
///   and the slots' in every form a layer's stacks read ([`PassShape::gate_up`],
///   [`PassShape::down`]; the native FP4 planes on a build that carries the native FP4 products,
///   `native_fp4`), the gate and up rows and the route table
///   ([`place_hybrid::route_pass_bytes`]).
///
/// The one formula of those bytes: the plan reserves them ([`Inputs::pass_reserve`]) and the load
/// refuses a pass that makes more.
#[must_use]
pub fn pass_bytes(s: &PassShape, rows: usize, native_fp4: bool) -> u64 {
    let (f, u) = (size_of::<f32>(), size_of::<u32>());
    let looped = usize::from(s.looped);
    let q = s.n_head * s.head;
    let kv = s.n_kv * s.head;
    let model_rows = 14 + looped * 7 + s.banks * (1 + looped);
    let f32s = rows
        * (model_rows * s.n
            + 4 * q
            + 4 * kv
            + s.n_head * s.rel
            + s.n_head
            + 2 * s.n_kv * s.taps
            + 2
            + looped * 3 * s.rank
            + s.n_expert
            + s.n_used
            + s.n_used * s.n);
    let u32s = rows * (4 + s.n_used) + 1;
    let (cols, n, q64) = (rows as u64, s.n as u64, q as u64);
    let small = cols.min(SMALL_PASS_ROWS as u64);
    let wide = wide_act_bytes(s.inner.iter().copied(), cols, n)
        + 2 * wide_act_bytes(s.inner.iter().copied(), small, n)
        + wide_act_bytes(s.outer.iter().copied(), cols, q64);
    let route = place_hybrid::route_bytes(rows);
    let held = |forms: Forms, cols: usize, k: usize| {
        let fp4 = forms.fp4 && native_fp4;
        Forms { fp4, ..forms }
            .bytes(cols as u64, k as u64)
            .expect("the routed rows of a pass of at most `PASS_ROWS` rows fit u64")
    };
    let slots = rows * s.n_used;
    let experts = held(s.gate_up, rows, s.n) + held(s.down, slots, s.ff);
    let beside = place_hybrid::route_pass_bytes(slots, s.ff, s.n_expert);
    (f32s * f + u32s * u + route + beside) as u64 + experts + wide
}

#[cfg(test)]
mod tests {
    use models::LoopSpec;

    use super::super::hparams::Loop;
    use super::super::hparams::tests::{keys, tensors};
    use super::{
        Forms, Inputs, PassShape, WIDE_VERIFY_ROWS, WideVerify, WideVerifyError, banks_of, names,
        pass_bytes, pass_shape,
    };
    use crate::arch::synthetic::{V, header_shaped};
    use crate::placement::{KvBytes, ModelTensor, PlacementError, PlanLevers, Role, workstation};
    use gguf::GgmlType;

    /// The forms of a role whose every stack reads the 32-value blocks, and of one whose every
    /// stack is NVFP4.
    const BLOCKS32: Forms = Forms {
        q128: false,
        q32: true,
        fp4: false,
    };
    const NVFP4: Forms = Forms {
        fp4: true,
        ..BLOCKS32
    };

    /// The small header's file, opened; each test names its own file (the tests run in threads of
    /// one process). `typed` names a file whose routed stacks are Q8_0 (a type the host stack
    /// runs): the header-only writer's F32 default has no host kernel, so a plan of it is
    /// refused by the stack's name.
    fn opened(name: &str) -> gguf::Split {
        opened_typed(name, false)
    }

    /// [`opened`] with the routed stacks in Q8_0.
    fn opened_typed(name: &str, typed: bool) -> gguf::Split {
        opened_beside(name, typed, None)
    }

    /// [`opened_typed`]'s file with an F32 tensor more, by its name and dims.
    fn opened_beside(name: &str, typed: bool, more: Option<(String, Vec<u64>)>) -> gguf::Split {
        let global = [
            ("tokenizer.ggml.pre", V::Str("inkling2")),
            ("tokenizer.chat_template", V::Str("{{ messages }}")),
        ];
        let path = if typed {
            use crate::arch::synthetic::Ty;
            let tensors: Vec<(String, Vec<u64>, Ty)> = tensors(true)
                .into_iter()
                .map(|(n, d)| {
                    let ty = if n.ends_with("ffn_gate_up_exps.weight")
                        || n.ends_with("ffn_down_exps.weight")
                    {
                        Ty::Q8_0
                    } else {
                        Ty::F32
                    };
                    (n, d, ty)
                })
                .chain(more.map(|(n, d)| (n, d, Ty::F32)))
                .collect();
            crate::arch::synthetic::header_typed(name, "inkling2", &keys(true), &global, &tensors)
        } else {
            header_shaped(name, "inkling2", &keys(true), &global, &tensors(true))
        };
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let _ = std::fs::remove_file(&path);
        split
    }

    /// The described inputs of the small header: 6 stored layers, the core [2, 4) three passes,
    /// 10 visits — layers 2 and 3 twice more each — of 2 key heads of 16 (a K and V row of 128 B
    /// a position), every visit's conv state the widest layer's channels (2·32 + 2·64)·3 f32 =
    /// 2,304 B [derived from the header's widths].
    fn inputs(name: &str) -> Inputs {
        Inputs::describe(&opened(name)).expect("the synthetic header describes")
    }

    /// [`inputs`] of the typed header (the routed stacks Q8_0).
    fn typed_inputs(name: &str) -> Inputs {
        Inputs::describe(&opened_typed(name, true)).expect("the synthetic header describes")
    }

    /// The description's loop is the file's, and the stores are one a visit: the core's two
    /// layers hold their three visits' rows and states (3·(rows·128 + 2,304)), the other four
    /// layers one (rows·128 + 2,304), the windowed layers' rows on the ring. Mutant:
    /// the visits not counted (a core layer sized as its stem's).
    #[test]
    fn the_stores_are_one_a_visit() {
        let inputs = inputs("inkling2-place-visits");
        assert_eq!(
            inputs.spec.loop_,
            Some(LoopSpec {
                core_start: 2,
                core_end: 4,
                passes: 3,
                gate_rank: Some(8),
                damp: false,
                later_window: None,
            })
        );
        let (row, conv) = (2 * 2 * 16 * 2, (2 * 32 + 2 * 64) * 3 * 4);
        assert_eq!((row, conv), (128, 2_304));
        let kv = &inputs.kv;
        // Layer 2 is windowless (its visits hold every position), layer 3 windowed, both core.
        assert_eq!(kv.layer_bytes(2, 64), 3 * (64 * row + conv));
        assert_eq!(
            kv.layer_bytes(3, 64),
            3 * (runtime_rows(16, 64) * row + conv)
        );
        assert_eq!(kv.layer_bytes(1, 64), runtime_rows(16, 64) * row + conv);
        assert_eq!(
            kv.layer_bytes(4, 64),
            64 * row + conv,
            "layer 4 is windowless"
        );
        assert_eq!(kv.layer_bytes(6, 64), 0, "past the trunk");
        // At 64 positions the ring holds every position, so each of the trunk's 10 visits holds
        // 64 rows and its state.
        assert_eq!(runtime_rows(16, 64), 64);
        let whole: u64 = (0..6).map(|l| kv.layer_bytes(l, 64)).sum();
        assert_eq!(whole, 10 * (64 * row + conv));
    }

    /// The ring's row count of a window of `window` at `ctx` positions
    /// ([`runtime::stores::ring_rows`], the layout's own rule).
    fn runtime_rows(window: u64, ctx: u64) -> u64 {
        runtime::stores::ring_rows(window, ctx)
    }

    /// The body's plan of the described file holds on the gate machine with every expert on the
    /// card: the Q8_0 stacks are the card leg's, the small header's experts fit beside the dense
    /// tensors and the stores, so no stack is hosted. The read still refuses the small header
    /// through the coverage check (its widths are no kernel's). Mutant: the host-routed plan
    /// keeps every layer's experts on the host.
    #[test]
    fn the_described_file_plans_its_experts_on_the_card() {
        let inputs = typed_inputs("inkling2-place-plan");
        let machine = workstation::plan_gate(6);
        let plan = inputs
            .plan(&machine, 64, &PlanLevers::default(), true)
            .expect("the gate machine plans the file");
        let experts = inputs.model.experts;
        assert!(
            plan.n_l.iter().all(|&n| n == experts),
            "every layer keeps its {experts} experts on the card: {:?}",
            plan.n_l
        );
        assert_eq!(plan.host.expert_bytes, 0, "no routed stack is hosted");
        match Inputs::read(&opened("inkling2-place-read")) {
            Err(PlacementError::Unimplemented(items)) => assert!(!items.is_empty()),
            other => panic!("{other:?}, not the coverage refusal"),
        }
    }

    /// A looped trunk's spread weighs a layer by its visits and an MXFP8 layer by nothing, and one
    /// pass over the core is no loop. The machine moves no MXFP8 stack and none whose blocks a
    /// `.scale` beside them folds into, where the card holds a share of it. A plan gives experts
    /// back only under the even spread of file blocks: NVFP4 planes hold no room. Mutants: read a
    /// stack the card holds nothing of, or give back under the weights.
    #[test]
    fn a_mixed_loop_weighs_its_visits_and_names_what_cannot_move() {
        let mut inputs = typed_inputs("inkling2-place-mixed");
        let routed = |i: &Inputs, l: usize| {
            let at = |t: &ModelTensor| t.role == Role::RoutedExperts && t.layer == Some(l);
            i.model.tensors.iter().position(at).expect("a routed stack")
        };
        let mut visits = vec![0.0; inputs.model.layers];
        for v in inputs.spec.visits() {
            visits[v.layer as usize] += 1.0;
        }
        assert!(visits.contains(&1.0) && visits.contains(&3.0));
        assert_eq!(inputs.loop_weights().as_deref(), Some(&visits[..]));

        let mut held = vec![1; inputs.model.layers];
        let (even, weighed) = (
            PlanLevers::default(),
            PlanLevers {
                layer_weights: inputs.loop_weights(),
                ..PlanLevers::default()
            },
        );
        assert!(inputs.fixed_stack(&held).is_none() && inputs.gives_back(&held, &even));
        assert!(!inputs.gives_back(&held, &weighed));

        let last = held.len() - 1;
        let at = routed(&inputs, last);
        let (stack, experts) = (inputs.model.tensors[at].name.clone(), inputs.model.experts);
        let scale = (stack.replace(".weight", ".scale"), vec![experts]);
        let scaled = opened_beside("inkling2-place-scaled", true, Some(scale));
        let scaled = Inputs::describe(&scaled).expect("a scale beside a stack describes");
        assert_eq!(scaled.fixed_stack(&held).map(|t| &t.name), Some(&stack));

        inputs.model.tensors[at].ty = GgmlType::NVFP4;
        assert!(inputs.fixed_stack(&held).is_none() && !inputs.gives_back(&held, &even));
        inputs.model.tensors[at].ty = GgmlType::MXFP8;
        assert!(inputs.fixed_stack(&held).is_some());
        visits[last] = 0.0;
        assert_eq!(inputs.loop_weights().as_deref(), Some(&visits[..]));
        held[last] = 0;
        assert!(inputs.fixed_stack(&held).is_none() && inputs.gives_back(&held, &even));

        inputs.spec.loop_.as_mut().expect("a loop").passes = 1;
        assert!(inputs.loop_weights().is_none());
    }

    /// A wide verify window is more rows than the captured verify's 8 and at most
    /// [`WIDE_VERIFY_ROWS`], and a width outside that is refused by name, with the bounds. The
    /// lever's own words, 24 and 32, are inside it. Mutants: the lower bound at `>=` (8 passes), the
    /// upper bound left open (33 passes).
    #[test]
    fn a_wide_verify_window_is_checked_where_it_is_made() {
        assert_eq!(WIDE_VERIFY_ROWS, 32);
        for rows in [9, 24, 32] {
            assert_eq!(WideVerify::new(rows).map(WideVerify::rows), Ok(rows));
        }
        for rows in [0, 1, 8, 33, 512] {
            let err =
                WideVerify::new(rows).expect_err("outside the window the rings are built for");
            assert_eq!(err, WideVerifyError { rows });
            let text = err.to_string();
            assert!(
                text.contains(&format!("a verify window of {rows} rows"))
                    && text.contains("more than the captured verify's 8 rows")
                    && text.contains("at most 32"),
                "{text}"
            );
        }
    }

    /// The plan of a file under a wide verify window counts the ring the body builds for it: each
    /// of the small header's 10 visits (the core's two layers three each, the other four one)
    /// holds `192 · (3 + 32) · 4` = 26,880 B of conv ring at 32 rows, where the reach's count is
    /// `192 · 3 · 4` = 2,304 B [derived: 192 = 2·32 + 2·64 channels], so the cards' cache term
    /// grows by 10 · 24,576 = 245,760 B and by nothing else, and the inputs remember the window
    /// the body is to build for. The unasked inputs count what they always did and name no window.
    /// Mutants: the plan counting the 8-row ring (`192 · 11 · 4`, 8,448 B a visit) grows the term
    /// by 61,440 B, 184,320 B short of the 245,760 at 32 rows; the window ignored leaves it
    /// unmoved.
    #[test]
    fn the_plan_counts_the_ring_of_a_wide_verify_window() {
        let machine = workstation::plan_gate(6);
        let kv_bytes = |inputs: &Inputs| {
            inputs
                .plan(&machine, 64, &PlanLevers::default(), true)
                .expect("the gate machine plans the file")
                .cards[0]
                .kv_bytes
        };
        let base = typed_inputs("inkling2-place-wide-base");
        assert_eq!(base.verify_window, None);
        let window = WideVerify::new(32).expect("32 rows is a wide window");
        let wide = typed_inputs("inkling2-place-wide")
            .with_verify_window(window)
            .expect("the trunk is sized");
        assert_eq!(wide.verify_window, Some(window));
        assert_eq!(wide.kv.layer_bytes(2, 64), 3 * (64 * 128 + 26_880));
        assert_eq!(wide.kv.layer_bytes(1, 64), 64 * 128 + 26_880);
        assert_eq!(kv_bytes(&wide) - kv_bytes(&base), 10 * (26_880 - 2_304));
        assert_eq!(10 * (26_880 - 2_304), 245_760);
        assert_eq!(
            10 * (8_448 - 2_304),
            61_440,
            "what the 8-row ring would add"
        );
    }

    /// The plan counts the prompt pass as the stage card's prompt term: the reserve the expert
    /// budget gives up is also a term of the card's bytes, so the card bytes hold the buffers the
    /// load makes, and the card's headroom is what the pass leaves. Without the term the pass was
    /// outside every term of the card and only the card's assumed context covered it. The small
    /// header's pass is 64 rows of its widths. Mutant: the term not grown leaves the prompt term
    /// at 0 and the headroom `reserve` higher.
    #[test]
    fn the_plan_counts_the_pass_as_its_prompt_term() {
        let machine = workstation::plan_gate(6);
        let inputs = typed_inputs("inkling2-place-prompt-term");
        let reserve = inputs
            .pass_reserve(64, true)
            .expect("the typed header's sites are all run");
        assert!(reserve > 0, "the pass makes buffers");
        let plan = inputs
            .plan(&machine, 64, &PlanLevers::default(), true)
            .expect("the gate machine plans the file");
        let stage = &plan.cards[0];
        assert_eq!(stage.prompt_bytes, reserve, "the pass is the prompt term");
        assert_eq!(
            stage.bytes() - stage.bytes_beside_prompt(),
            reserve,
            "the term is in the card's bytes"
        );
        assert!(
            stage.headroom_bytes >= 0,
            "the pass fits in the budget the experts were fitted to: {}",
            stage.headroom_bytes
        );
        // The plan as it was, the reserve alone: the same placement and the headroom the pass's
        // term gives up, so the room the pass has (`GpuModel::<Body>::residency_hold` reads the
        // headroom with the term given back) is what it was.
        let reserved = super::plan_routed_reserving(
            &inputs.model,
            &machine,
            64,
            &inputs.kv,
            &PlanLevers::default(),
            super::routed_rule(super::Program::Inkling2Body),
            reserve,
        )
        .expect("the reserve alone plans");
        assert_eq!(reserved.n_l, plan.n_l, "the same placement");
        assert_eq!(reserved.cards[0].prompt_bytes, 0);
        assert_eq!(
            plan.cards[0].headroom_bytes + i128::from(plan.cards[0].prompt_bytes),
            reserved.cards[0].headroom_bytes,
            "the room the pass has is the headroom the reserve alone left"
        );
    }

    /// The windowless visits' K and V planes are the inputs' rooms, and they are exactly the part
    /// of the stores that grows with the context: past the window rings' rows (16,384 and 8,192
    /// positions, both over [`runtime::stores::ring_rows`] of the header's window), every layer's
    /// bytes move by its rooms' bytes and by nothing else; a windowed layer (every one but 2)
    /// declares none, and the windowless layer 2 declares each of its three visits' two planes of
    /// 2 key-head runs of 32 B a position. A plan under a floor of 8,192 at 16,384 positions
    /// then holds the floor's planes and every other term at the context: its cache term is the
    /// unset plan's less the rooms' bytes between the two, and it names its floor. Mutants: no
    /// layer declared (the floor's plan is the context's: its term does not move), the visits not
    /// counted (layer 2's rooms a third of its growth).
    #[test]
    fn the_windowless_planes_are_rooms_the_floor_spreads_at() {
        let (lo, hi) = (8_192u64, 16_384u64);
        assert!(
            runtime_rows(16, hi) < lo,
            "the rings are under both contexts"
        );
        let inputs = typed_inputs("inkling2-place-rooms");
        let kv = &inputs.kv;
        let rooms = kv.rooms().expect("the inputs declare their rooms");
        for l in 0..6 {
            assert_eq!(
                kv.layer_bytes(l, hi) - kv.layer_bytes(l, lo),
                rooms.bytes(l, hi) - rooms.bytes(l, lo),
                "layer {l}: the stores grow by their rooms alone"
            );
        }
        for l in [0, 1, 3, 4, 5] {
            assert_eq!(rooms.bytes(l, hi), 0, "layer {l} is windowed");
        }
        assert_eq!(
            rooms.bytes(2, hi),
            3 * 2 * 2 * 32 * hi,
            "three visits' K and V"
        );
        assert_eq!(rooms.buffers(2).len(), 3 * 2, "a K and a V plane a visit");
        assert!(
            rooms.buffers(2).iter().all(|b| b.runs == 2 && b.row == 32),
            "a run a key head, 16 f16 values a position: {:?}",
            rooms.buffers(2)
        );
        let machine = workstation::plan_gate(6);
        let unset = inputs
            .plan(&machine, hi, &PlanLevers::default(), true)
            .expect("the gate machine plans the file");
        let floored = PlanLevers {
            kv_floor: Some(lo),
            ..PlanLevers::default()
        };
        let plan = inputs
            .plan(&machine, hi, &floored, true)
            .expect("the gate machine plans the file at a floor");
        let grown: u64 = (0..6)
            .map(|l| rooms.bytes(l, hi) - rooms.bytes(l, lo))
            .sum();
        assert!(grown > 0);
        assert_eq!(plan.kv_floor, Some(lo));
        assert_eq!(unset.kv_floor, None);
        assert_eq!(plan.ctx_max, hi);
        assert_eq!(
            plan.cards[0].kv_bytes + grown,
            unset.cards[0].kv_bytes,
            "the floor's plan holds the floor's planes, the rest at the context"
        );
    }

    /// The Mini's walk banks at most four blocks (the stem's, the prelude's pass's two, the
    /// coda's), every pass restarting from the prelude's one; the fixture's at most three.
    /// Mutant: a pass that keeps the blocks before it (no restart) counts eight.
    #[test]
    fn the_walk_banks_a_pass_over_the_prelude() {
        let lp = |start: usize, end: usize| Loop {
            core_start: start,
            core_end: end,
            passes: 3,
            gate_rank: 64,
        };
        assert_eq!(banks_of(24, 6, Some(lp(6, 18))), 4);
        assert_eq!(banks_of(13, 6, Some(lp(6, 12))), 3);
    }

    /// The Mini's pass of 512 rows [derived term by term from `pass_bytes`' list]: f32 values a
    /// row 29 x 2,304 (fourteen model rows, seven loop rows, four bank rows twice) + 4 x 3,072 +
    /// 4 x 1,024 + 384 + 24 + 64 + 2 + 192 + 128 + 8 + 18,432 = 102,434; u32 words 12 a row and
    /// one; the forms: the q8 blocks of 32 (80 B a 64-value step) of 512 rows at 2,304 and at
    /// 3,072, 1,474,560 + 1,966,080 (the BF16 sites read the f32 rows), the one-expert table of
    /// 512 slots 4 x (512 + 2 x 9 + 2 + 512) = 4,176, the route block over 4,096 slots of 128
    /// experts 1,474,560 + 2 x 4 x 4,096 x 1,152 + 4,096 x 1,440 + 4 x (4,096 + 2 x 192 + 2) =
    /// 45,139,464: 258,393,692 B on a build without the native FP4 products. The Mini's experts
    /// are NVFP4, so on a build with them the planes stand beside the route block's forms: a
    /// column of 2,304 values 1,152 B of codes, 144 of block scales and 4; of 1,152 values 576,
    /// 72 and 4; 512 x 1,300 + 4,096 x 652 = 3,336,192 B: 261,729,884 B. Mutant: a model row
    /// left out moves both by 4,718,592; the native planes left out, or a file whose experts are
    /// not NVFP4 counted with them, the one figure by 3,336,192.
    #[test]
    fn the_mini_pass_is_its_buffers() {
        let mini = PassShape {
            n: 2304,
            n_head: 24,
            n_kv: 8,
            head: 128,
            rel: 16,
            taps: 4,
            ff: 1152,
            n_used: 8,
            n_expert: 128,
            banks: 4,
            rank: 64,
            looped: true,
            inner: vec![GgmlType::Q8_0, GgmlType::BF16],
            outer: vec![GgmlType::Q8_0],
            gate_up: NVFP4,
            down: NVFP4,
        };
        let f32s =
            512 * (29 * 2304 + 4 * 3072 + 4 * 1024 + 384 + 24 + 64 + 2 + 192 + 128 + 8 + 18_432);
        assert_eq!(f32s, 512 * 102_434);
        // The two small-pass input forms: 32 columns of 2,304 values at 1.25 B a value, twice.
        let small = 2 * 32 * 2_304 * 5 / 4;
        assert_eq!(small, 184_320);
        let forms = 3_440_640 + small + 4_176 + 45_139_464;
        assert_eq!(
            pass_bytes(&mini, 512, false),
            4 * (f32s + 512 * 12 + 1) as u64 + forms
        );
        // PIN(2026-11-28): the small pass's two input forms joined the formula (258_393_692 + 184_320).
        assert_eq!(pass_bytes(&mini, 512, false), 258_578_012);
        assert_eq!(
            pass_bytes(&mini, 512, true),
            258_578_012 + 512 * 1_300 + 4_096 * 652
        );
        let q8 = PassShape {
            gate_up: BLOCKS32,
            down: BLOCKS32,
            ..mini
        };
        assert_eq!(pass_bytes(&q8, 512, true), pass_bytes(&q8, 512, false));
    }

    /// A file whose layers read a role's rows in both forms holds both, whichever layer comes
    /// first, and the plan counts both: the Mini's NVFP4 stacks with a Q5_K gate and up on one
    /// layer (as unsloth's UD-Q4_K_M, UD-Q3_K_XL and UD-IQ4_XS files mix them) adds the q8_1
    /// blocks of 128 of the pass's rows to the 32-value ones the other layers read, 512 rows of
    /// 2,304 values at 8,552 B [derived: nine super-blocks, codes 2,560 + 3,072 + 2,560, sums 288,
    /// scales 72], and one form more nowhere else. Mutant: a role's forms as one, the
    /// q8_1's where any layer reads it (the 32-value rows are not held, and the pass of an NVFP4
    /// layer is refused at the first prompt).
    #[test]
    fn a_pass_holds_and_counts_every_form_its_layers_read() {
        let hp = Inputs::describe(&opened("inkling2-place-forms"))
            .expect("the synthetic header describes")
            .hp;
        let shape = |mixed: Option<usize>| {
            pass_shape(&hp, |name| {
                let one = mixed.map(names::ffn_gate_up_exps);
                Some(if one.as_deref() == Some(name) {
                    GgmlType::Q5_K
                } else if name.contains("_exps") {
                    GgmlType::NVFP4
                } else {
                    GgmlType::Q8_0
                })
            })
            .expect("a shape of types the route GEMMs read")
        };
        let whole = shape(None);
        assert_eq!((whole.gate_up, whole.down), (NVFP4, NVFP4));
        let both = Forms {
            q128: true,
            ..NVFP4
        };
        for layer in [0, hp.n_layer - 1] {
            let mixed = shape(Some(layer));
            assert_eq!((mixed.gate_up, mixed.down), (both, NVFP4), "layer {layer}");
            let wide = |s: &PassShape| {
                pass_bytes(
                    &PassShape {
                        n: 2_304,
                        ..s.clone()
                    },
                    512,
                    true,
                )
            };
            assert_eq!(wide(&mixed) - wide(&whole), 512 * 8_552, "layer {layer}");
        }
    }
}
