//! The prompt pass: a prompt's ids as units of up to [`PASS_ROWS`] rows, each unit through every
//! layer at once over the step's own launches ([`crate::step`]), the head on the last unit's last
//! row. A unit's rows go to the attention as one append-then-attend chunk, so a unit is at most
//! the least chunk a layer's ring keeps ([`Binding::chunk_rows`]); the dense block's sites run
//! [`BY_NAME_COLS`] columns a launch, each column the step's one-column launch bit for bit.
//!
//! The pass's buffers are made once ([`attach`]) and counted before the plan by [`pass_bytes`],
//! the plan's prompt reserve; a load refuses a pass the reserve does not hold, by that count
//! before the first buffer is made and again by the buffers made. A call refuses every id past
//! the vocabulary before its first unit runs, so a refused call leaves the stores as it found
//! them.

use std::mem::size_of;

use bloomery_gpu::DeviceBufferRaw;
use bloomery_gpu::attention_h128::Binding;
use bloomery_gpu::flash_gqa::window_segments;
use bloomery_gpu::model::refuse_reserve_past;
use bloomery_gpu::pass_call::{PassCall, Unit};
use bloomery_gpu::site::{BY_NAME_COLS, ByName};
use bloomery_gpu::{Gpu, GpuError, Window, WindowMut};
use model::arch::glimmer::place::PlanInputs;
use model::placement::kernels::attention::{Forms, Head128Scratch};
use models::{Ffn, Mixer};

use crate::body::{Bufs, GlimmerBody, GlimmerModel, HEAD, shape};
use crate::step::{Fixed, Walk};

/// What the pass's refusals name.
const CALL: &str = "glimmer::pass::prompt";

/// The most rows a unit of the pass holds: the common prompt batch, which a window layer's ring
/// keeps room for beside its window (`runtime::stores::ring_rows`).
pub const PASS_ROWS: usize = runtime::stores::PROMPT_BATCH as usize;

/// The widths the pass's buffers are made of, read off the description.
struct Geometry {
    hidden: usize,
    ff: usize,
    heads: usize,
    kv: usize,
    segments: usize,
}

impl Geometry {
    /// The widths of `inputs`' description. Refused by name: a layer that is not GQA or whose block
    /// is not dense, and attention layers of differing heads or dense blocks of differing widths.
    fn of(inputs: &PlanInputs) -> Result<Geometry, GpuError> {
        let spec = &inputs.spec;
        let (mut ff, mut heads, mut segments) = (None, None, 1);
        for (l, s) in spec.layers.iter().enumerate() {
            let Ffn::Dense { ff: f, .. } = &s.ffn else {
                return Err(shape(format!("layer {l}: {:?}, not a dense block", s.ffn)));
            };
            if *ff.get_or_insert(*f as usize) != *f as usize {
                return Err(shape(format!(
                    "layer {l}: a block of {f} values beside {ff:?}; the pass's rows hold one width"
                )));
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
        let (heads, kv) = heads.ok_or_else(|| shape("a description of no layer"))?;
        Ok(Geometry {
            hidden: spec.hidden as usize,
            ff: ff.ok_or_else(|| shape("a description of no layer"))?,
            heads,
            kv,
            segments,
        })
    }

    /// The device bytes the pass makes for units of `rows` rows, at most: the unit's rows and the
    /// dense block's, the attention's scratch with every activation form a site may read (the
    /// scratch holds those its sites read) and the by-name forms of the two input widths at four
    /// bytes a value for each column count `1 ..= BY_NAME_COLS` with the staging of the widest
    /// output.
    fn bytes(&self, rows: usize) -> Result<u64, GpuError> {
        let every = Forms {
            q128: true,
            q32: true,
        };
        let attention = Head128Scratch {
            hidden: self.hidden as u64,
            query: (self.heads * HEAD) as u64,
            key_value: (self.kv * HEAD) as u64,
            heads: self.heads as u64,
            segments: self.segments as u64,
            input: every,
            output: every,
            gate: true,
        }
        .bytes(rows as u64)
        .ok_or_else(|| shape("the attention scratch's bytes overflow"))?;
        let (h, f) = (self.hidden, self.ff);
        let words = 3 * rows * h + 3 * rows * f + rows * h + 3 * rows + 1;
        let cols: usize = (1..=BY_NAME_COLS).sum();
        let by = (cols * (h + f) + 2 * f.max(h) * BY_NAME_COLS) * size_of::<f32>();
        Ok(attention + (words * size_of::<f32>() + by) as u64)
    }
}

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
/// back below its written end; a ring as long as its context, a plane) or the context is
/// shorter. [`attach`] reads this rule off the load's bindings (`Binding::chunk_rows`); this is
/// it before any load, for the record a serving run prints of the pass its load will make.
#[must_use]
pub fn unit_rows(inputs: &PlanInputs, ctx: usize) -> usize {
    let positions = u64::try_from(ctx).unwrap_or(u64::MAX);
    let chunk = |window: Option<u32>| {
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

/// The pass's buffers: a unit's rows, the dense block's sites by name at [`BY_NAME_COLS`]
/// columns, and the ids' host stage.
pub struct Pass {
    rows: usize,
    b: Bufs,
    by: ByName,
    ids_h: Vec<u32>,
    planned: u64,
}

impl Pass {
    /// The rows a unit holds.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }
    /// The device bytes the pass holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.b.bytes() + self.by.bytes()
    }
    /// The bytes [`pass_bytes`] counted for the pass's rows.
    #[must_use]
    pub fn planned(&self) -> u64 {
        self.planned
    }
}

/// Make the load's prompt pass over `inputs`' description, the buffers counted against the plan's
/// reserve (`PlanInputs::prompt_reserve`) before the first is made and after. Refused by name: a
/// second pass on one load, a description whose widths the load's do not match, and a reserve the
/// pass does not fit.
pub fn attach(m: &mut GlimmerModel, inputs: &PlanInputs) -> Result<(), GpuError> {
    const WHAT_A: &str = "glimmer::pass::attach";
    const PARTS: &str =
        "a unit's rows, the dense block's rows, the attention scratch and the by-name forms";
    let (gpu, w, body) = m.body_parts(WHAT_A)?;
    if body.pass.is_some() {
        return Err(shape("a second prompt pass on one load"));
    }
    let g = Geometry::of(inputs)?;
    if g.hidden != body.hidden || g.ff != body.ff {
        return Err(shape(format!(
            "a pass of width {}/{} on a load of {}/{}",
            g.hidden, g.ff, body.hidden, body.ff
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
    let sites = body
        .layers
        .iter()
        .flat_map(|l| l.sites.iter())
        .map(String::as_str);
    let pass = Pass {
        rows,
        b: Bufs::new(gpu, &body.bindings, rows, (body.hidden, body.ff))?,
        by: ByName::for_sites(gpu, w, sites, BY_NAME_COLS)?,
        ids_h: vec![0; rows],
        planned,
    };
    refuse_reserve_past(
        WHAT_A,
        "prompt pass buffers",
        inputs.prompt_reserve,
        pass.bytes() as u64,
        PARTS,
    )?;
    body.pass = Some(pass);
    Ok(())
}

/// The prompt `ids` from the model's position as units of the pass's rows; the argmax after the
/// last. Refused by name before anything runs: no id, no pass on the load, an id past the
/// vocabulary (every id is checked before the first unit: a unit's rows reach the window rings
/// as it walks, and a call refused inside its third unit would leave the first two units' rows
/// written), and the run's own refusals (a position past the stores among them).
pub fn prompt(m: &mut GlimmerModel, ids: &[u32]) -> Result<u32, GpuError> {
    let body = m.body(CALL)?;
    let rows = body.pass.as_ref().map(Pass::rows).ok_or(GpuError::State {
        what: CALL,
        missing: "the load's prompt pass (pass::attach)",
    })?;
    let vocab = body.vocab;
    if let Some((i, id)) = ids
        .iter()
        .enumerate()
        .find(|&(_, id)| *id as usize >= vocab)
    {
        return Err(shape(format!(
            "prompt token {id} at index {i} past vocabulary {vocab}: no unit ran"
        )));
    }
    let call = PassCall::new(CALL, ids)?;
    let token = call.held(m, rows, |gpu, w, body, head, unit| {
        let Unit { ids, at, last } = unit;
        let mut pass = body.pass.take().ok_or(GpuError::State {
            what: CALL,
            missing: "the load's prompt pass (pass::attach)",
        })?;
        let r = run_unit(gpu, w, body, &mut pass, (ids, at), last.then_some(head));
        body.pass = Some(pass);
        r?;
        let m = u32::try_from(ids.len()).map_err(|_| shape("a unit past u32"))?;
        body.at = body.at.max(at + m);
        Ok(())
    })?;
    token.ok_or_else(|| shape("a prompt pass that read no token"))
}

/// One unit of `ids` at positions `at ..`: the ids uploaded, the walk of every layer, and on the
/// call's last unit the head on its last row.
fn run_unit(
    gpu: &Gpu,
    w: &bloomery_gpu::weights::Weights,
    body: &mut GlimmerBody,
    p: &mut Pass,
    (ids, at): (&[u32], u32),
    head: Option<&mut bloomery_gpu::head::Head>,
) -> Result<(), GpuError> {
    let (m, h) = (ids.len(), body.hidden);
    let stream = gpu.stream();
    // The lookup reads every id of the buffer: the unit's, then zeros (a valid token) past them.
    p.ids_h[..m].copy_from_slice(ids);
    p.ids_h[m..].fill(0);
    let cap = p.rows;
    WindowMut::<u32>::of_mut(&mut p.b.s.ids, 0, cap)?.copy_from_host(stream, &p.ids_h)?;
    bloomery_gpu::write_u32_async(stream, &mut p.b.s.pos0, at)?;
    let GlimmerBody {
        bindings,
        stores,
        k,
        rope,
        by_k,
        g32,
        q38,
        layers,
        ones,
        embed,
        hidden,
        ff,
        eps,
        taps,
        ..
    } = body;
    let fx = Fixed {
        gpu,
        w,
        bindings,
        k,
        rope,
        layers,
        by_k,
        g32,
        q38,
        ones,
        embed,
        eps: *eps,
        hidden: *hidden,
        ff: *ff,
    };
    let mut walk = Walk {
        m,
        at,
        stores,
        b: &mut p.b,
        by: &mut p.by,
        taps,
    };
    fx.embed(&mut walk)?;
    fx.layers(&mut walk, None)?;
    if let Some(head) = head {
        let row = Window::<f32>::of(&p.b.s.x, (m - 1) * h * size_of::<f32>(), h)?;
        head.input_mut().copy_from_device_raw(&row, stream)?;
        head.enqueue_softcapped(gpu, w, body.epilogue)?;
    }
    Ok(())
}
