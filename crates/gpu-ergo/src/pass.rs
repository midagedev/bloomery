//! Ergo's prompt pass: a prompt as units of up to [`PASS_ROWS`] rows, each unit through every layer
//! at once over the host tier's batch port (the common schedule's walk `(1, m, Batch)`), so each
//! routed layer's host experts are one union a unit — each distinct expert read once for every row
//! of the unit that picked it — where the step reads them once a row. The head runs on the last row
//! of the last unit.
//!
//! Per layer of a unit of `m` rows (each row the step's at its position):
//! - **front**: the head-128 attention over the `m` rows with its gated join
//!   ([`Binding::enqueue_gated`]: a window layer appends to its ring and reads it in one chunk of up
//!   to `capacity − window + 1` rows, so a unit of [`PASS_ROWS`] rows never overwrites a key its
//!   first row still reads; a NoPE layer appends to its plane). A dense layer then runs whole: its
//!   norm, the squared-ReLU block by name and the gated join. A routed layer runs the common
//!   router over the rows ([`RouteBlock::route_rows`]) and downloads the normed rows, the weights
//!   and the ids to the host's batch set.
//! - **shadow**, under the host's union: the shared expert over the normed rows with its output
//!   norm, and the card's experts through the relu² card leg with each expert's own output norm,
//!   `LEG_ROWS` rows a launch, their places read off the slot map's card copy.
//! - **back**: the gated join of the host's uploaded sums, the card's and the shared expert's rows
//!   into the unit's rows.
//!
//! The by-name sites (the dense block and the shared expert) run [`BY_NAME_COLS`] rows a launch,
//! each row the step's one-column launch bit for bit ([`ByName`]); the attention's projections, the
//! router's scores and the host's union are their prompt forms. A unit of one row is the step's
//! walk, and each prompt form computes a row of a wider unit as its one-row launch does: on the
//! RTX 5090 a unit of 512 rows leaves the steps' rows bit for bit (`gate_ergo_prefill`'s
//! `pass_is_steps`, 2026-12-05).
//!
//! The pass's buffers are made once ([`attach`]) and counted before the plan by [`pass_bytes`],
//! the plan's prompt reserve; a load refuses a pass the reserve does not hold, by that count
//! before the first buffer is made and again by the buffers made. A call refuses every id past the
//! vocabulary before its first unit runs, so a refused call leaves the stores as it found them.
//! The pass writes the layer taps (each layer's output at the call's last row) and leaves the
//! step's probes as they were. A load with the importance collector attached refuses the pass
//! (`crate::collect` feeds steps).

use std::mem::size_of;

use bloomery_gpu::DeviceBufferRaw;
use bloomery_gpu::attention_h128::{Binding, Cache, Kernels, Scratch as AttnScratch};
use bloomery_gpu::card_leg::{
    LegShape, LegSum, Relu2Bufs, Relu2Leg, Relu2Post, Relu2Run, Relu2Stacks, relu2_leg_bytes,
    relu2_post_bytes,
};
use bloomery_gpu::card_slots::Places;
use bloomery_gpu::flash_gqa::window_segments;
use bloomery_gpu::gemm::Gemm32Kernels;
use bloomery_gpu::host::BatchLeg;
use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::host::served::{prompt_pass, read_fault};
use bloomery_gpu::model::refuse_reserve_past;
use bloomery_gpu::rope_table::RopeRows;
use bloomery_gpu::routed_block::{RouteBlock, RoutedRows, RouterEntry, RowsOf};
use bloomery_gpu::site::{BY_NAME_COLS, ByName, ByNameKernels, Out};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, Window, WindowMut};
use cuda_core::DeviceBuffer;
use model::arch::ergo::place::PlanInputs;
use model::placement::kernels::attention::{Forms, Head128Scratch};
use models::{Ffn, Mixer};
use runtime::sched::{self, At, LayerProgram, Overlap, PortKind};

use crate::body::{Block, ErgoBody, ErgoLayer, ErgoModel, ErgoRouter, WHAT, shape};

/// What the pass's refusals name.
const CALL: &str = "ergo::pass::prompt";

/// The most rows a unit of the pass holds: the common prompt batch, which a window layer's ring
/// keeps room for beside its window (`runtime::stores::ring_rows`) and the host union's columns.
pub const PASS_ROWS: usize = runtime::stores::PROMPT_BATCH as usize;
const _: () = assert!(PASS_ROWS == model::moe::UNION_MAX_COLS);

/// The rows one run of the card leg covers: a unit's rows go through the leg in runs of this many,
/// so the leg's per-slot buffers hold this many rows' slots, not a unit's.
const LEG_ROWS: usize = 64;

/// The widths the pass's buffers are made of, read off the description: the model's width, the
/// widest squared-ReLU block (the dense block's and the shared expert's), the routed experts'
/// width, the attention's heads and segments, whether a layer's output gate is a projection of its
/// own, and the by-name sites' input widths.
struct Geometry {
    hidden: usize,
    widest: usize,
    expert_ff: usize,
    heads: usize,
    kv: usize,
    segments: usize,
    gate: bool,
    by_ks: Vec<usize>,
}

impl Geometry {
    /// The widths of `inputs`' description. Refused by name: a layer that is not GQA, attention
    /// layers of differing heads, and a trunk that routes nothing.
    fn of(inputs: &PlanInputs) -> Result<Geometry, GpuError> {
        let spec = &inputs.spec;
        let hidden = spec.hidden as usize;
        let (mut widest, mut expert_ff, mut heads, mut segments) = (0, None, None, 1);
        let mut by_ks = Vec::new();
        for (l, s) in spec.layers.iter().enumerate() {
            match &s.ffn {
                Ffn::Dense { ff, .. } => {
                    widest = widest.max(*ff as usize);
                    by_ks.extend([hidden, *ff as usize]);
                }
                Ffn::Moe(moe) => {
                    let shared = moe.shared.as_ref().map_or(0, |s| s.ff as usize);
                    widest = widest.max(shared);
                    by_ks.extend([hidden, shared]);
                    expert_ff = Some(moe.expert_ff as usize);
                }
            }
            let Mixer::Gqa(g) = &s.mixer else {
                return Err(shape(format!("layer {l}: {:?}, not GQA", s.mixer)));
            };
            let hk = (g.heads as usize, g.kv_heads as usize);
            if *heads.get_or_insert(hk) != hk {
                return Err(shape(format!(
                    "layer {l}: {hk:?} heads beside {heads:?}; the pass's attention holds one"
                )));
            }
            segments = segments.max(window_segments(g.window.unwrap_or(0) as usize));
        }
        by_ks.retain(|&k| k > 0);
        by_ks.sort_unstable();
        by_ks.dedup();
        let (heads, kv) = heads.ok_or_else(|| shape("a description of no layer"))?;
        Ok(Geometry {
            hidden,
            widest,
            expert_ff: expert_ff.ok_or_else(|| shape("no routed layer"))?,
            heads,
            kv,
            segments,
            gate: spec.projects_out_gate(),
            by_ks,
        })
    }

    /// The card leg's shape for units of `rows` rows.
    fn leg(&self, rows: usize) -> LegShape {
        LegShape {
            cap: LEG_ROWS.min(rows),
            slots_per_col: ErgoRouter::N_USED,
            n: self.hidden,
            ff: self.expert_ff,
        }
    }

    /// The f32 and u32 values of the pass's own buffers ([`PassBufs`] and the host sums) for units
    /// of `rows` rows.
    fn words(&self, rows: usize) -> usize {
        let (h, used) = (self.hidden, ErgoRouter::N_USED);
        let f32s =
            8 * rows * h + 2 * rows * self.widest + rows * ErgoRouter::N_EXPERT + rows * used;
        let u32s = 2 * rows + 2 * rows * used;
        f32s + u32s
    }

    /// The device bytes the pass makes for units of `rows` rows, at most: its buffers exactly, the
    /// card leg's exactly, the attention's scratch with every activation form a site may read (the
    /// scratch holds those its sites read) and the by-name forms of every input width at four bytes
    /// a value for each column count `1 ..= BY_NAME_COLS` (the q8_1 planes take about 3.2) with the
    /// staging of the widest output.
    fn bytes(&self, rows: usize) -> Result<u64, GpuError> {
        let every = Forms {
            q128: true,
            q32: true,
            fp4: false,
        };
        let attention = Head128Scratch {
            hidden: self.hidden as u64,
            query: (self.heads * HEAD) as u64,
            key_value: (self.kv * HEAD) as u64,
            heads: self.heads as u64,
            segments: self.segments as u64,
            input: every,
            output: every,
            gate: self.gate,
        }
        .bytes(rows as u64)
        .ok_or_else(|| shape("the attention scratch's bytes overflow"))?;
        let leg = relu2_leg_bytes(self.leg(rows)) + relu2_post_bytes(self.leg(rows));
        let cols: usize = (1..=BY_NAME_COLS).sum();
        let by = self
            .by_ks
            .iter()
            .map(|k| cols * k * size_of::<f32>())
            .sum::<usize>()
            + 2 * self.hidden.max(self.widest) * BY_NAME_COLS * size_of::<f32>();
        let own = self.words(rows) * size_of::<f32>() + leg + by;
        Ok(attention + own as u64)
    }
}

/// The head width of every Ergo attention layer.
const HEAD: usize = 128;

/// The device bytes [`attach`] makes for a load of `inputs` with units of up to `rows` rows (at
/// most [`PASS_ROWS`]): the plan's prompt reserve for a load that runs the pass
/// (`PlanInputs::with_prompt_reserve`). Refused by name: `rows` outside `1 ..= PASS_ROWS` and the
/// description refusals of the pass's widths.
pub fn pass_bytes(inputs: &PlanInputs, rows: usize) -> Result<u64, GpuError> {
    if !(1..=PASS_ROWS).contains(&rows) {
        return Err(shape(format!(
            "a pass of {rows} rows a unit; a unit holds 1 to {PASS_ROWS}"
        )));
    }
    Geometry::of(inputs)?.bytes(rows)
}

/// The rows a unit of the pass of a load of `inputs` at `ctx` positions holds: [`PASS_ROWS`], or
/// fewer where a layer's store keeps a shorter chunk (a window layer's ring, the reach it takes
/// back below its written end; a ring as long as its context, a plane) or the context is shorter.
/// [`attach`] reads this rule off the load's bindings (`Binding::chunk_rows`); this is it before
/// any load, for the record a serving run prints of the pass its load will make. The plan's prompt
/// reserve ([`pass_bytes`]) is counted for [`PASS_ROWS`] rows, the most.
#[must_use]
pub fn unit_rows(inputs: &PlanInputs, ctx: usize) -> usize {
    let positions = u64::try_from(ctx).unwrap_or(u64::MAX);
    let chunk = |window: Option<u32>| {
        // The capacity owner the binding's load sizes by (`attention_h128::admit`); a store as
        // long as its context (a plane, a ring padded to no more) holds every position.
        let capacity = runtime::stores::Rows::Ring.count(window.map(u64::from), positions);
        match window.map(u64::from).filter(|_| capacity != positions) {
            Some(window) => runtime::stores::ring_cut_reach(capacity, window),
            None => positions,
        }
    };
    let least = inputs
        .spec
        .layers
        .iter()
        .map(|s| match &s.mixer {
            Mixer::Gqa(g) => chunk(g.window),
            _ => u64::MAX,
        })
        .min()
        .unwrap_or(u64::MAX);
    PASS_ROWS.min(least.min(positions) as usize)
}

/// A unit's rows on the card: the layer's input and output, the attention join's output, the
/// blocks' normed rows, up rows, their squares, down rows, the shared expert's normed output, the
/// card's sum and the block's output; the router's scores, picks and weights, the card's places;
/// the positions and key counts.
struct PassBufs {
    x: DeviceBuffer<f32>,
    x1: DeviceBuffer<f32>,
    xn: DeviceBuffer<f32>,
    h: DeviceBuffer<f32>,
    hr: DeviceBuffer<f32>,
    d: DeviceBuffer<f32>,
    sh_y: DeviceBuffer<f32>,
    acc: DeviceBuffer<f32>,
    ffn: DeviceBuffer<f32>,
    probs: DeviceBuffer<f32>,
    weights: DeviceBuffer<f32>,
    ids: DeviceBuffer<u32>,
    sel: DeviceBuffer<u32>,
    pos: DeviceBuffer<u32>,
    n_keys: DeviceBuffer<u32>,
}

impl PassBufs {
    fn bytes(&self) -> usize {
        let f = [
            &self.x,
            &self.x1,
            &self.xn,
            &self.h,
            &self.hr,
            &self.d,
            &self.sh_y,
            &self.acc,
            &self.ffn,
            &self.probs,
            &self.weights,
        ]
        .into_iter()
        .map(DeviceBuffer::num_bytes)
        .sum::<usize>();
        let u = [&self.ids, &self.sel, &self.pos, &self.n_keys]
            .into_iter()
            .map(DeviceBuffer::num_bytes)
            .sum::<usize>();
        f + u
    }
}

/// The pass of a load ([`attach`]): its unit's buffers, the host sums the batch port uploads, the
/// attention's scratch, the card leg's buffers and the by-name forms at [`BY_NAME_COLS`] columns,
/// all made once, and the host staging of a unit's embedding rows, positions and key counts.
pub struct Pass {
    /// The most rows a unit holds.
    rows: usize,
    b: PassBufs,
    hsum: DeviceBuffer<f32>,
    attention: AttnScratch,
    leg: Relu2Bufs,
    by: ByName,
    stage: Vec<f32>,
    pos_h: Vec<u32>,
    keys_h: Vec<u32>,
    /// What [`pass_bytes`] counted for these buffers.
    planned: u64,
}

impl Pass {
    /// The device bytes the pass holds.
    pub fn bytes(&self) -> usize {
        self.b.bytes()
            + self.hsum.num_bytes()
            + self.attention.bytes()
            + self.leg.bytes()
            + self.by.bytes()
    }

    /// The most rows a unit holds.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// What [`pass_bytes`] counted for the pass.
    #[must_use]
    pub fn planned(&self) -> u64 {
        self.planned
    }
}

/// Make the pass of `m`, a load of `inputs`: its buffers for units of up to [`PASS_ROWS`] rows (fewer
/// where a window layer's ring holds a shorter chunk), the host tier's batch port and union for
/// them. Refused by name: a pass already made, a load with the importance collector attached, a
/// description of other widths than the load's, the card's stacks against the leg's buffers, and
/// a pass past the plan's prompt reserve (`inputs.prompt_reserve`, [`pass_bytes`]) — by that count
/// before the first buffer is made, then by the buffers made. Load-time only.
pub fn attach(m: &mut ErgoModel, inputs: &PlanInputs) -> Result<(), GpuError> {
    const WHAT_A: &str = "ergo::pass::attach";
    const PARTS: &str = "a unit's rows, the host sums, the attention scratch, the card leg's runs and the by-name forms";
    if bloomery_gpu::imatrix::collector().is_some() {
        return Err(shape(
            "a pass on a load with the importance collector attached: a collecting walk feeds \
             steps (crate::collect)",
        ));
    }
    let (gpu, w, body) = m.body_parts(WHAT_A)?;
    if body.pass.is_some() {
        return Err(shape("a second prompt pass on one load"));
    }
    let g = Geometry::of(inputs)?;
    if g.hidden != body.hidden {
        return Err(shape(format!(
            "a pass of width {} on a load of {}",
            g.hidden, body.hidden
        )));
    }
    let chunk = body
        .bindings
        .iter()
        .map(Binding::chunk_rows)
        .min()
        .unwrap_or(PASS_ROWS);
    let rows = PASS_ROWS.min(chunk).min(body.ctx);
    let planned = g.bytes(rows)?;
    // The plan's reserve against the count, before the first buffer is made: on a card with no
    // room the driver's own refusal would come first otherwise, and name no reserve. The check
    // after the buffers are made is the measured one.
    refuse_reserve_past(
        WHAT_A,
        "prompt pass buffers",
        inputs.prompt_reserve,
        planned,
        &format!("{PARTS}, as pass_bytes counts them before the first is made"),
    )?;
    let stream = gpu.stream();
    let z = |n: usize| DeviceBuffer::<f32>::zeroed(stream, n.max(1));
    let zu = |n: usize| DeviceBuffer::<u32>::zeroed(stream, n.max(1));
    let (h, used) = (g.hidden, ErgoRouter::N_USED);
    let b = PassBufs {
        x: z(rows * h)?,
        x1: z(rows * h)?,
        xn: z(rows * h)?,
        h: z(rows * g.widest)?,
        hr: z(rows * g.widest)?,
        d: z(rows * h)?,
        sh_y: z(rows * h)?,
        acc: z(rows * h)?,
        ffn: z(rows * h)?,
        probs: z(rows * ErgoRouter::N_EXPERT)?,
        weights: z(rows * used)?,
        ids: zu(rows * used)?,
        sel: zu(rows * used)?,
        pos: zu(rows)?,
        n_keys: zu(rows)?,
    };
    let leg = Relu2Bufs::with_post(stream, g.leg(rows))?;
    for (l, layer) in body.layers.iter().enumerate() {
        if let Block::Routed(r) = &layer.block
            && r.n_card > 0
        {
            let [up, down] = &r.exps;
            Relu2Stacks::of(w, [up.as_str(), down.as_str()])
                .and_then(|stacks| stacks.check(r.n_card, leg.shape()))
                .map_err(|e| shape(format!("layer {l}: the card's stacks: {e}")))?;
        }
    }
    let sites = body
        .layers
        .iter()
        .flat_map(|l| match &l.block {
            Block::Dense { sites, .. } => sites.iter(),
            Block::Routed(r) => r.shexp.iter(),
        })
        .map(String::as_str);
    let pass = Pass {
        rows,
        b,
        hsum: z(rows * h)?,
        attention: AttnScratch::new(gpu, &body.bindings, rows)?,
        leg,
        by: ByName::for_sites(gpu, w, sites, BY_NAME_COLS)?,
        stage: vec![0.0; rows * h],
        pos_h: vec![0; rows],
        keys_h: vec![0; rows],
        planned,
    };
    // The measured count: the buffers the load made against the plan's reserve.
    refuse_reserve_past(
        WHAT_A,
        "prompt pass buffers",
        inputs.prompt_reserve,
        pass.bytes() as u64,
        PARTS,
    )?;
    let hybrid = body.shell.hybrid_mut();
    hybrid.prepare_batch(gpu.context(), rows)?;
    hybrid.host_mut().prepare_union(rows)?;
    body.pass = Some(pass);
    Ok(())
}

/// The prompt `ids` from the model's position as units of the pass's rows; the argmax after the
/// last ([`prompt_units`]).
pub fn prompt(m: &mut ErgoModel, ids: &[u32]) -> Result<u32, GpuError> {
    let rows = m
        .body(CALL)?
        .pass
        .as_ref()
        .map(Pass::rows)
        .ok_or(GpuError::State {
            what: CALL,
            missing: "the load's prompt pass (pass::attach)",
        })?;
    prompt_units(m, ids, rows)
}

/// The prompt `ids` from the model's position as units of `rows` rows (the last unit the rest),
/// each through every layer over the host tier's batch port, the head on the last row; the argmax
/// after it. The call is one residency pass and one eager run of its positions
/// ([`prompt_pass`], `GpuModel::run_rows`); each unit but the last reads the fault word at its end
/// and the last's rides the head's readback. Refused by name before anything runs: no id, no pass
/// on the load, `rows` outside `1 ..=` the pass's, the importance collector attached, an id past
/// the vocabulary (every id is checked before the first unit: a unit's rows reach the window
/// rings as it walks, and a call refused inside its third unit would leave the first two units'
/// rows written on a load that stands where it stood), and the run's own refusals (positions
/// past the stores among them).
pub fn prompt_units(m: &mut ErgoModel, ids: &[u32], rows: usize) -> Result<u32, GpuError> {
    if ids.is_empty() {
        return Err(shape("an empty prompt: no unit to run"));
    }
    if bloomery_gpu::imatrix::collector().is_some() {
        return Err(shape(
            "a prompt pass with the importance collector attached: a collecting walk feeds steps \
             (crate::collect)",
        ));
    }
    let cap = m
        .body(CALL)?
        .pass
        .as_ref()
        .map(Pass::rows)
        .ok_or(GpuError::State {
            what: CALL,
            missing: "the load's prompt pass (pass::attach)",
        })?;
    if !(1..=cap).contains(&rows) {
        return Err(shape(format!(
            "units of {rows} rows; the pass holds 1 to {cap}"
        )));
    }
    let n = u32::try_from(ids.len()).map_err(|_| shape("ids past u32"))?;
    let vocab = m.body(CALL)?.embed.n_vocab();
    if let Some((i, id)) = ids
        .iter()
        .enumerate()
        .find(|&(_, id)| *id as usize >= vocab)
    {
        return Err(shape(format!(
            "prompt token {id} at index {i} past vocabulary {vocab}: no unit ran"
        )));
    }
    let token = prompt_pass(m, |m| {
        m.run_rows(ids.len(), CALL, |gpu, w, body, head, pos| {
            let mut pass = body.pass.take().ok_or(GpuError::State {
                what: CALL,
                missing: "the load's prompt pass (pass::attach)",
            })?;
            let r = call(gpu, w, body, &mut pass, head, (ids, pos, rows));
            body.pass = Some(pass);
            let ran = r?;
            body.at = body.at.max(pos + n);
            Ok(ran)
        })
    })?;
    token.ok_or_else(|| shape("a prompt pass that read no token"))
}

/// The call's units over `ids` from position `pos`, `rows` rows each, then the head on the last
/// unit's last row; whether the head was enqueued.
fn call(
    gpu: &Gpu,
    w: &Weights,
    body: &mut ErgoBody,
    p: &mut Pass,
    head: &mut bloomery_gpu::head::Head,
    (ids, pos, rows): (&[u32], u32, usize),
) -> Result<bool, GpuError> {
    // The cut is the common owner's for a path of units of at most `rows` rows that takes no
    // checkpoint mark ([`runtime::prompt::call_units`]: `rows` from the call's first id, the rest
    // in the last unit — the cut mainline's ubatches make, `refset::arch::ergo::ubatch_rows`),
    // not the near-equal batch cut beside it ([`runtime::prompt::batches`]). Both make ⌈n / rows⌉
    // units over the same rows, so the card's work and the host's work a pick are the same; what
    // a cut changes is the host leg's read, a unit's own union: each distinct expert its rows
    // pick, once — the term the pass exists to cut. That union grows with a unit's rows and
    // flattens: with picks spread evenly over the router's 256 experts, `m` rows pick
    // 256·(1 − (255/256)^(8m)) distinct — 8 at 1 row, 221 at 64, every one at 512 — so a full
    // unit reads all either way and the last unit's read is what tells. 1,025 ids read 520
    // experts a layer cut 512 + 512 + 1 and 768 cut 342 + 342 + 342 [derived].
    let (mut rest, mut at, mut ran) = (ids, pos, false);
    for (m, _) in runtime::prompt::call_units(pos, ids.len(), rows, &[]) {
        let (unit_ids, tail) = rest
            .split_at_checked(m)
            .ok_or_else(|| shape("a unit past the call's ids"))?;
        unit(gpu, w, body, p, (unit_ids, at))?;
        at = u32::try_from(m)
            .ok()
            .and_then(|m| at.checked_add(m))
            .ok_or_else(|| shape("a unit past u32"))?;
        let last = tail.is_empty();
        if last {
            let hidden = body.hidden;
            let row = Window::<f32>::of(&p.b.x, (m - 1) * hidden * size_of::<f32>(), hidden)?;
            head.input_mut().copy_from_device_raw(&row, gpu.stream())?;
            head.enqueue(gpu, w)?;
        }
        ran = read_fault(CALL, gpu, body.shell.hybrid_mut(), last)?;
        rest = tail;
    }
    Ok(ran)
}

/// One unit of `ids` at positions `at ..`: the embedding rows, positions and key counts staged and
/// uploaded, then one walk `(1, m, Batch)` of every layer through the host tier's batch port.
/// Every id is inside the vocabulary ([`prompt_units`] checked the call's).
fn unit(
    gpu: &Gpu,
    w: &Weights,
    body: &mut ErgoBody,
    p: &mut Pass,
    (ids, at): (&[u32], u32),
) -> Result<(), GpuError> {
    let (m, h) = (ids.len(), body.hidden);
    let stream = gpu.stream();
    for (i, (&id, row)) in ids.iter().zip(p.stage.chunks_exact_mut(h)).enumerate() {
        body.embed.row_into(id, row)?;
        let q = u32::try_from(i)
            .ok()
            .and_then(|i| at.checked_add(i))
            .ok_or_else(|| shape("a row's position past u32"))?;
        p.pos_h[i] = q;
        p.keys_h[i] = q + 1;
    }
    WindowMut::<f32>::of_mut(&mut p.b.x, 0, m * h)?.copy_from_host(stream, &p.stage[..m * h])?;
    WindowMut::<u32>::of_mut(&mut p.b.pos, 0, m)?.copy_from_host(stream, &p.pos_h[..m])?;
    WindowMut::<u32>::of_mut(&mut p.b.n_keys, 0, m)?.copy_from_host(stream, &p.keys_h[..m])?;
    let ErgoBody {
        shell,
        bindings,
        stores,
        k,
        rope,
        route,
        leg,
        by_k,
        g32,
        layers,
        hidden,
        eps,
        ..
    } = body;
    let Pass {
        b,
        hsum,
        attention,
        leg: leg_bufs,
        by,
        rows,
        ..
    } = p;
    let mut port = BatchLeg::new(stream, &mut shell.hybrid, hsum, *rows);
    let mut prog = PassWalk {
        gpu,
        w,
        b,
        attention,
        leg_bufs,
        by,
        bindings,
        stores,
        k,
        rope,
        route,
        leg,
        by_k,
        g32,
        layers,
        taps: shell.taps.as_deref_mut(),
        hidden: *hidden,
        eps: *eps,
        m,
        card: false,
    };
    let n = prog.layers.len();
    sched::walk(
        Overlap {
            units: 1,
            cols: m,
            port: PortKind::Batch,
        },
        n,
        &mut port,
        &mut prog,
    )
}

/// One unit's walk: the body's resident parts, the pass's buffers and the unit's `m` rows.
struct PassWalk<'a> {
    gpu: &'a Gpu,
    w: &'a Weights,
    b: &'a mut PassBufs,
    attention: &'a mut AttnScratch,
    leg_bufs: &'a mut Relu2Bufs,
    by: &'a mut ByName,
    bindings: &'a [Binding],
    stores: &'a mut [Cache],
    k: &'a Kernels,
    rope: &'a RopeRows,
    route: &'a RouteBlock<ErgoRouter>,
    leg: &'a Relu2Leg,
    by_k: &'a ByNameKernels,
    g32: &'a Gemm32Kernels,
    layers: &'a [ErgoLayer],
    taps: Option<&'a mut [DeviceBuffer<f32>]>,
    hidden: usize,
    eps: f32,
    /// The unit's rows.
    m: usize,
    /// Whether the routed layer's card leg ran, from its shadow to its back.
    card: bool,
}

impl PassWalk<'_> {
    /// Layer `l`'s output at the unit's last row into its tap, when armed: a later unit overwrites
    /// it, so after the call each tap holds the call's last row.
    fn tap(&mut self, l: usize) -> Result<(), GpuError> {
        let Some(taps) = self.taps.as_deref_mut() else {
            return Ok(());
        };
        let tap = taps.get_mut(l).ok_or(GpuError::State {
            what: CALL,
            missing: "the layer's tap",
        })?;
        let h = self.hidden;
        let row = Window::<f32>::of(&self.b.x, (self.m - 1) * h * size_of::<f32>(), h)?;
        Ok(tap.copy_from_device_raw(&row, self.gpu.stream())?)
    }
}

/// Layer `l`'s squared-ReLU chain by name over the `m` rows of `x`: the up site into `h`, the
/// squared ReLU into `hr`, the down site into `d`, [`BY_NAME_COLS`] rows a launch of each site
/// (each row the step's one-column launch bit for bit).
#[allow(
    clippy::too_many_arguments,
    reason = "the card, weights, sites and kernels, the buffers, the layer, its two names, the input, the width and the rows"
)]
fn relu2_rows(
    (gpu, w): (&Gpu, &Weights),
    (by, kernels): (
        &mut ByName,
        (Option<&ByNameKernels>, Option<&Gemm32Kernels>),
    ),
    (h, hr, d): (
        &mut DeviceBuffer<f32>,
        &mut DeviceBuffer<f32>,
        &mut DeviceBuffer<f32>,
    ),
    l: usize,
    (up, down): (&str, &str),
    x: &DeviceBuffer<f32>,
    (ff, hidden, m): (usize, usize, usize),
) -> Result<(), GpuError> {
    let f = size_of::<f32>();
    let mut c0 = 0;
    while c0 < m {
        let c = (m - c0).min(BY_NAME_COLS);
        let xw = Window::<f32>::of(x, c0 * hidden * f, c * hidden)?;
        let mut hw = WindowMut::<f32>::of_mut(h, c0 * ff * f, c * ff)?;
        by.gemv(gpu, kernels, (w, up), l, &xw, c, Out::whole(&mut hw))?;
        c0 += c;
    }
    gpu.elem().enqueue_relu_sqr(gpu.stream(), h, m * ff, hr)?;
    let mut c0 = 0;
    while c0 < m {
        let c = (m - c0).min(BY_NAME_COLS);
        let hw = Window::<f32>::of(hr, c0 * ff * f, c * ff)?;
        let mut dw = WindowMut::<f32>::of_mut(d, c0 * hidden * f, c * hidden)?;
        by.gemv(gpu, kernels, (w, down), l, &hw, c, Out::whole(&mut dw))?;
        c0 += c;
    }
    Ok(())
}

impl<'a> LayerProgram for PassWalk<'a> {
    type Port = BatchLeg<'a, HostRun>;

    fn host_leg(&self, at: At) -> bool {
        matches!(self.layers[at.layer].block, Block::Routed(_))
    }

    /// The attention with its gated join over the unit's rows, then a dense layer whole, or a routed
    /// layer's router and the download of its rows to the host's batch set.
    fn front(&mut self, port: &mut Self::Port, at: At) -> Result<(), GpuError> {
        let (l, m) = (at.layer, self.m);
        let layers = self.layers;
        let layer = &layers[l];
        // SAFETY: the unit stages consecutive positions and each key count is its position + 1;
        // a unit's rows fit one append-then-attend chunk of every layer (`attach` takes the
        // least chunk), and the stores hold every earlier position the call continues from.
        unsafe {
            self.bindings[l].enqueue_gated(
                self.gpu,
                self.w,
                self.k,
                self.attention,
                &mut self.stores[l],
                (&self.b.x, &mut self.b.x1),
                (&self.b.pos, &self.b.n_keys),
                m,
                self.rope,
                &layer.attn_join,
            )?;
        }
        let (gpu, stream) = (self.gpu, self.gpu.stream());
        match &layer.block {
            Block::Routed(_) => {
                let b = &mut *self.b;
                self.route.route_rows(
                    (gpu, self.w),
                    (l, m, RowsOf::Prompt),
                    &b.x1,
                    (
                        &mut b.xn,
                        RoutedRows {
                            probs: &mut b.probs,
                            logits: None,
                            ids: &mut b.ids,
                            weights: &mut b.weights,
                        },
                    ),
                )?;
                let key = port.key(at);
                port.hybrid()
                    .enqueue_download(stream, [&b.xn, &b.weights], &b.ids, key)
            }
            Block::Dense { ff, norm, sites } => {
                let gain = self.w.f32_buf(WHAT, norm)?;
                let b = &mut *self.b;
                gpu.elem().enqueue_rms_norm(
                    stream,
                    &b.x1,
                    gain,
                    self.eps,
                    self.hidden,
                    m,
                    &mut b.xn,
                )?;
                relu2_rows(
                    (gpu, self.w),
                    (self.by, (Some(self.by_k), Some(self.g32))),
                    (&mut b.h, &mut b.hr, &mut b.d),
                    l,
                    (&sites[0], &sites[1]),
                    &b.xn,
                    (*ff, self.hidden, m),
                )?;
                gpu.elem().enqueue_gated_join(
                    stream,
                    &layer.ffn_join,
                    (&b.d, &b.x1),
                    m,
                    &mut b.x,
                )?;
                self.tap(l)
            }
        }
    }

    /// The shared expert over the normed rows with its output norm, then the card's experts through
    /// the relu² leg with each expert's own norm, `LEG_ROWS` rows a run, under the host's union.
    fn shadow(&mut self, _port: &mut Self::Port, at: At) -> Result<(), GpuError> {
        let (l, m) = (at.layer, self.m);
        let layers = self.layers;
        let Block::Routed(r) = &layers[l].block else {
            return Ok(());
        };
        let (gpu, stream, hidden) = (self.gpu, self.gpu.stream(), self.hidden);
        let b = &mut *self.b;
        relu2_rows(
            (gpu, self.w),
            (self.by, (Some(self.by_k), Some(self.g32))),
            (&mut b.h, &mut b.hr, &mut b.d),
            l,
            (&r.shexp[0], &r.shexp[1]),
            &b.xn,
            (r.shared_ff, hidden, m),
        )?;
        let gain = self.w.f32_buf(WHAT, &r.shexp_norm)?;
        gpu.elem()
            .enqueue_rms_norm(stream, &b.d, gain, r.shared_eps, hidden, m, &mut b.sh_y)?;
        self.card = r.n_card > 0;
        if !self.card {
            return Ok(());
        }
        let used = ErgoRouter::N_USED;
        let side = self.route.handoff_of(l)?;
        side.kernels.places().enqueue_places(
            stream,
            &Places {
                ids: &b.ids,
                n: m * used,
                map: side.map,
                row_off: side.row_off,
                n_expert: side.n_expert,
            },
            gpu.layer_sink(l)?,
            &mut b.sel,
        )?;
        let [up, down] = &r.exps;
        let stacks = Relu2Stacks::of(self.w, [up.as_str(), down.as_str()])?;
        let post = Relu2Post {
            gain: r.gain.rows(self.w)?,
            eps: r.post_eps,
        };
        let f = size_of::<f32>();
        let mut c0 = 0;
        while c0 < m {
            let c = (m - c0).min(LEG_ROWS);
            let normed = Window::<f32>::of(&b.xn, c0 * hidden * f, c * hidden)?;
            let sel = Window::<u32>::of(&b.sel, c0 * used * size_of::<u32>(), c * used)?;
            let weights = Window::<f32>::of(&b.weights, c0 * used * f, c * used)?;
            let mut acc = WindowMut::<f32>::of_mut(&mut b.acc, c0 * hidden * f, c * hidden)?;
            let run = Relu2Run {
                layer: l,
                stacks: &stacks,
                normed: &normed,
                m: c,
                sel: &sel,
                n_card: r.n_card,
            };
            self.leg.enqueue_post(
                gpu,
                self.leg_bufs,
                &run,
                Some(post),
                Some(LegSum {
                    w: &weights,
                    acc: &mut acc,
                }),
            )?;
            c0 += c;
        }
        Ok(())
    }

    /// The gated join of the host's uploaded sums, the card's (when its leg ran) and the shared
    /// expert's rows into the unit's rows, and the layer's tap.
    fn back(&mut self, port: &mut Self::Port, at: At) -> Result<(), GpuError> {
        let (l, m) = (at.layer, self.m);
        let layers = self.layers;
        if !matches!(layers[l].block, Block::Routed(_)) {
            return Ok(());
        }
        let b = &mut *self.b;
        let card = self.card.then_some(&b.acc);
        self.gpu.elem().enqueue_gated_join_sum(
            self.gpu.stream(),
            &layers[l].ffn_join,
            (port.hsum(), card),
            (&b.sh_y, &b.x1),
            m,
            (&mut b.ffn, &mut b.x),
        )?;
        self.card = false;
        self.tap(l)
    }
}
