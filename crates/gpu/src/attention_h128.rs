//! Loaded head-128 GQA: independent rotation and readable-window policies over f16 KV stores.
//!
//! KV retention belongs to the runtime's Store policy. This binding owns no logical cursor:
//! the caller supplies absolute positions and causal counts, and exchanges only cache planes
//! between slots. Ring appends are cut to `capacity - window + 1` rows before attention, so
//! a later row never overwrites a key still readable by the first row of the chunk.
//!
//! The flash takes eight query heads a key head, with or without per-head sinks, or four or
//! sixteen with none (sixteen as two packs of eight over each key head's plane). The rope table
//! the caller passes to [`Binding::enqueue`] is built from the layer's own `Rope`, factors
//! included when the layer has them: the kernels read the table, whatever made it. A layer's
//! heads turn after their RMS norms one of three ways ([`Turn`]): not at all, in NeoX halves
//! over the whole head, or in NORM pairs over the whole head — the table is the same for both
//! turns; which values pair up is the append kernel's.
//!
//! A file spells the q, k and v projections as three tensors or as one fused stack
//! (`attn_qkv.weight`, the q rows, then the k rows, then the v rows: llama.cpp's
//! `create_tensor_qkv` and `build_qkv`). The binding reads three resident projections either
//! way: [`split_fused_qkv`] cuts a resident fused stack into the three stems at load, and
//! [`Binding::load`] takes the fused stack's file type for each.
//!
//! [`Binding::enqueue`] is the sub-layer in one call; its stages are public for a body whose join
//! is not the plain residual add and for the gates that read the nodes between them:
//! [`Binding::enqueue_norm`], [`Binding::enqueue_qkv`], [`Binding::enqueue_attend`],
//! [`Binding::enqueue_out`], in that order, each reading what the one before wrote into the
//! [`Scratch`].
//!
//! A walk's rows are one sequence's, or several sequences' side by side ([`LayerCaches`]): the norm,
//! the projections, the gate and the O projection run once over all of them, and the append and the
//! attention, which alone read and write a sequence's stores, once a sequence over its own rows.
//!
//! A layer whose output gate is a projection of the layer input of its own ([`OutGate::Proj`],
//! one gate value for each value the attention writes: `attn_gate`) loads that fourth projection
//! beside q, k and v: [`Binding::enqueue_qkv`] writes it ([`Scratch::gate`]) and
//! [`Binding::enqueue_out`] gates the attended rows by it (`attn · sigmoid(gate)`, the common
//! out-gate kernel of `linear::out_gate`) into [`Scratch::gated`] before the O projection reads
//! them. [`Scratch::attended`] stays the flash's own rows.

use crate::attention_h128_ring;
use crate::flash_gqa::{HEAD, window_segments};
use crate::flash_gqa_h128_prefill::{self, H128PrefillArgs, H128PrefillKernels};
use crate::flash_gqa_h128_swa::{H128SwaArgs, H128SwaKernels, group_sinks_refusal, served_group};
use crate::gemm::{
    GEMM_MAX_SLOTS, Gemm32Kernels, GemmAct32, GemmInput, GemmKernels, GemmRoute, Nvfp4Twin,
    TWIN_ROWS,
};
use crate::kv_quant_h128::{KvQuantH128Kernels, QuantAppendArgs, QuantAttnArgs};
use crate::linear::out_gate::{OutGateArgs, OutGateKernels};
use crate::qk_rms::{QkRmsArgs, QkRmsKernels};
use crate::rope_neox::{NeoxArgs, RopeNeoxKernels};
use crate::rope_table::RopeRows;
use crate::site::{
    self, BY_NAME_COLS, ByNameKernels, SiteTy, SiteWeight, WideActs, WideForms, WideKernels,
    kgemv_order,
};
use crate::tensor::{Q8ACT_SB, Q8Act};
use crate::weights::Weights;
use crate::{DeviceBufferRaw, FaultSink, Gpu, GpuError, Window, WindowMut};
use cuda_core::DeviceBuffer;
use gguf::Split;
use model::arch::kv_quant::KvPair;
use model::arch::models::{Gqa, LayerSpec, Mixer, OutGate, RopeMode};
use model::arch::names;
use model::placement::kernels::attention::{Forms, Head128Scratch};
use std::ops::Range;

const WHAT: &str = "attention_h128";
/// The least rows of a walk whose attention runs the tensor-core walk ([`Kernels::enqueue_tiles`]): below it a
/// block's key tiles, walked one after another, are longer than the segments the row-at-a-time pass spreads over the
/// card. [measured on an RTX 5090, Glimmer's NVFP4 folder, a request of n new rows on 4,096, 65,536 and 180,224 cached
/// keys, this walk against the row-at-a-time one: 32 rows 24.6 / 24.5, 48.0 / 44.3 and 91.6 / 82.5 ms, 48 rows 25.7 / 28.3,
/// 49.1 / 58.0 and 92.7 / 116.9 ms: 48 is the least size measured faster at all three]
const PREFILL_ROWS: usize = 48;
/// Rows `at .. at + n` of `buf`'s rows of `width` values.
fn rows_of<T>(
    buf: &DeviceBuffer<T>,
    (at, n): (usize, usize),
    width: usize,
) -> Result<Window<'_, T>, GpuError> {
    Window::of(buf, at * width * size_of::<T>(), n * width)
}

/// [`rows_of`] of a buffer a launch writes.
fn rows_mut<T>(
    buf: &mut DeviceBuffer<T>,
    (at, n): (usize, usize),
    width: usize,
) -> Result<WindowMut<'_, T>, GpuError> {
    WindowMut::of_mut(buf, at * width * size_of::<T>(), n * width)
}

/// The query rows one key tile of the tensor-core walk serves: a ring's chunks are whole counts of them.
const CHUNK_ALIGN: usize = 64;
/// The fused q|k|v stack's stem ([`split_fused_qkv`]).
const QKV_STEM: &str = "attn_qkv.weight";

/// How a layer's query and key heads turn after their RMS norms, each over the whole head of
/// [`HEAD`] values by the caller's table row at the token's position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    /// No rotation (NoPE): the normed heads are appended as they are.
    None,
    /// NeoX halves: pair `i` is values `(i, i + HEAD/2)`.
    Neox,
    /// NORM pairs (GPT-J, llama's NORM rope): pair `i` is values `(2i, 2i + 1)`.
    NormPair,
}
const SITES: &[SiteTy] = &[
    SiteTy::Q3K,
    SiteTy::Q4K,
    SiteTy::Q5K,
    SiteTy::Q6K,
    SiteTy::Iq4Xs,
    SiteTy::Q5_0,
    SiteTy::Q8_0,
    SiteTy::F32,
    SiteTy::Mxfp8,
    SiteTy::Fp8B128,
    SiteTy::Bf16,
    SiteTy::Nvfp4,
    SiteTy::Iq1S,
    SiteTy::Iq1M,
    SiteTy::Iq2Xxs,
    SiteTy::Iq2Xs,
    SiteTy::Iq2S,
    SiteTy::Iq3Xxs,
    SiteTy::Iq3S,
    SiteTy::Q2K,
    SiteTy::Q2_0,
];

struct Projection {
    name: String,
    ty: SiteTy,
    rows: usize,
    /// The width of the rows the projection reads.
    k: usize,
}

impl Projection {
    fn load(
        file: &Split,
        w: &Weights,
        name: String,
        rows: usize,
        cols: usize,
    ) -> Result<Self, GpuError> {
        let ty = site::file_site(file, WHAT, &name, (rows, cols), SITES)?;
        Self::resident(w, name, ty, rows, cols)
    }

    /// A part of the file's fused stack `fused`, of the stack's file type `ty`, resident under its
    /// own stem `name` ([`split_fused_qkv`] put it there); a part the split did not make is
    /// refused naming the split.
    fn part(
        w: &Weights,
        fused: &str,
        name: String,
        ty: SiteTy,
        (rows, cols): (usize, usize),
    ) -> Result<Self, GpuError> {
        if w.get(&name).is_none() {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{name} is not resident: the file spells its q, k and v as the fused stack \
                     {fused}, which split_fused_qkv cuts into the three stems before the binding loads"
                ),
            ));
        }
        Self::resident(w, name, ty, rows, cols)
    }

    fn resident(
        w: &Weights,
        name: String,
        ty: SiteTy,
        rows: usize,
        cols: usize,
    ) -> Result<Self, GpuError> {
        site::site(w, WHAT, &name, (rows, cols), ty)?;
        Ok(Self {
            name,
            ty,
            rows,
            k: cols,
        })
    }

    /// The type the wide arm's product reads: the resident weight's, or NVFP4 where `twin` holds the projection.
    fn read_ty(&self, twin: Option<&Nvfp4Twin>) -> SiteTy {
        if twin.is_some_and(|t| t.holds(&self.name)) {
            SiteTy::Nvfp4
        } else {
            self.ty
        }
    }

    /// Whether the wide arm over `acts` runs this projection's native FP4 product.
    fn reads_fp4(&self, acts: &WideActs, twin: Option<&Nvfp4Twin>) -> bool {
        self.read_ty(twin) == SiteTy::Nvfp4
            && acts.q32.as_ref().is_some_and(GemmAct32::has_native_form)
    }

    /// Whether the projection has a gemv of `m` columns, up to [`BY_NAME_COLS`]: the K-quants, the raw-block types and
    /// NVFP4 over the q8_1 columns ([`site::kgemv_on`]), past one column all but a Q6_K row of an odd super-block count,
    /// whose gemv takes one; and Q8_0 over the f32 rows themselves ([`Projection::reads_rows`]).
    fn has_gemv(&self, m: usize) -> bool {
        self.reads_rows()
            || kgemv_order(self.ty).is_some()
                && (m == 1 || self.ty != SiteTy::Q6K || (self.k / 256).is_multiple_of(2))
    }

    /// Whether the projection's gemv reads the f32 rows, not a q8_1 column of them ([`site::resident_gemv_pair_on`]). A
    /// tile of the wide arm is 128 rows by 32 columns, so a K or V of two key heads is two blocks there however few the
    /// columns, each walking the width alone; the gemv is a warp a row.
    fn reads_rows(&self) -> bool {
        self.ty == SiteTy::Q8_0
    }

    /// The first `m` rows of `x`, this projection's input, to the imatrix collector where one is armed.
    fn feed(&self, gpu: &Gpu, x: &DeviceBuffer<f32>, m: usize) -> Result<(), GpuError> {
        match crate::imatrix::collector() {
            Some(c) => c.feed_dense(gpu, &self.name, x, (m, self.k)),
            None => Ok(()),
        }
    }

    /// The projection of the first `m` (1..=[`BY_NAME_COLS`]) f32 rows of `x` into `y`, token-major, by the gemv of a
    /// site that reads them as they are ([`Projection::reads_rows`]): each row the one-row launch's bit for bit.
    fn enqueue_row_gemv(
        &self,
        gpu: &Gpu,
        w: &Weights,
        x: &DeviceBuffer<f32>,
        m: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.feed(gpu, x, m)?;
        site::resident_gemv_cols(gpu, None, (w, &self.name), x, m, y)
    }

    /// The projection of the `act.m()` columns `act` holds (the q8_1 rows of `x`) into `y`,
    /// token-major, by the gemv: one warp a row over the weight's bytes for every column, where
    /// the wide arm's tile of 128 rows is a block that walks K at a latency the bytes do not
    /// bound. A row-major gemv's columns pass through `stage`.
    #[allow(
        clippy::too_many_arguments,
        reason = "one typed projection's borrowed launch state (rust-quality R8)"
    )]
    fn enqueue_gemv(
        &self,
        gpu: &Gpu,
        w: &Weights,
        kk: &ByNameKernels,
        act: &Q8Act,
        x: &DeviceBuffer<f32>,
        fault: FaultSink,
        (stage, y): (&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
    ) -> Result<(), GpuError> {
        self.feed(gpu, x, act.m())?;
        site::kgemv_tokens_on(
            gpu,
            gpu.stream(),
            kk,
            (self.ty, w, &self.name),
            act,
            fault,
            stage,
            y,
        )
    }

    /// The projection of `act`'s columns, the rows `x`, by the gemv of its type: over the q8_1 columns
    /// ([`Projection::enqueue_gemv`]) or the rows themselves ([`Projection::enqueue_row_gemv`]).
    fn enqueue_columns(
        &self,
        gpu: &Gpu,
        w: &Weights,
        kk: &ByNameKernels,
        (act, x): (&Q8Act, &DeviceBuffer<f32>),
        fault: FaultSink,
        (stage, y): (&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
    ) -> Result<(), GpuError> {
        if self.reads_rows() {
            self.enqueue_row_gemv(gpu, w, x, act.m(), y)
        } else {
            self.enqueue_gemv(gpu, w, kk, act, x, fault, (stage, y))
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "one typed projection's borrowed launch state (rust-quality R8)"
    )]
    fn enqueue(
        &self,
        gpu: &Gpu,
        w: &Weights,
        k: &WideKernels<'_>,
        (a, twin): (&WideActs, Option<&Nvfp4Twin>),
        x: &DeviceBuffer<f32>,
        route: &GemmRoute,
        m: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.feed(gpu, x, m)?;
        let name = self.name.as_str();
        let src = twin.map_or(SiteWeight::Resident(name), |t| SiteWeight::of_twin(name, t));
        site::gemm(
            gpu,
            k,
            (self.read_ty(twin), w, src),
            self.rows,
            &a.input(x),
            (route, GemmInput::PerSlot),
            m,
            y,
        )
    }
}

/// A layer's loaded sites, gains, optional sinks, and independent attention policies.
pub struct Binding {
    layer: usize,
    hidden: usize,
    heads: usize,
    kv: usize,
    ctx: usize,
    capacity: usize,
    window: usize,
    turn: Turn,
    eps: f32,
    norm: String,
    qnorm: String,
    knorm: String,
    sinks: Option<String>,
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    /// The output gate's projection of the layer input (`attn_gate`), for a layer whose gate is
    /// [`OutGate::Proj`].
    gate: Option<Projection>,
}

/// The resident f32 vector `name` of `len` values, its stored values read and checked finite. A
/// vector a checkpoint folder's map makes (a gain stored as a delta and read plus one) has no bytes
/// in `file`: its values are the part source's, held resident, whose length [`site::vector`] checks.
/// The finite check of such a row needs a readback, which this binding has no stream for: the
/// folder's own step refuses a non-finite stored value, and the body that opens the folder checks
/// the resident rows (the Glimmer body's `checked_row`).
fn vector(file: &Split, w: &Weights, name: String, len: usize) -> Result<String, GpuError> {
    let (_, t) = file
        .find(&name)
        .ok_or_else(|| GpuError::tensor(WHAT, &name, "a vector"))?;
    if t.dims != [len as u64] {
        return Err(GpuError::shape(
            WHAT,
            format!("{name} has shape {:?}; need [{len}]", t.dims),
        ));
    }
    if !matches!(file.place(&name), Some(gguf::Place::Made)) {
        let mut values = vec![0.0; len];
        gguf::quant::dequant_row(t.ty, file.data(&name)?, &mut values)
            .map_err(::model::ModelError::from)?;
        if let Some(i) = values.iter().position(|x| !x.is_finite()) {
            return Err(GpuError::shape(WHAT, format!("{name}[{i}] is not finite")));
        }
    }
    site::vector(w, WHAT, name, len)
}

/// What the kernels run of one layer's description, once every field they do not run is
/// refused by name.
#[derive(Debug, PartialEq, Eq)]
struct Admitted {
    heads: usize,
    kv: usize,
    window: usize,
    capacity: usize,
    turn: Turn,
    sinks: bool,
    /// The layer's output gate is a projection of its own ([`OutGate::Proj`]).
    gate: bool,
}

fn admit(layer: usize, g: &Gqa, hidden: usize, eps: f32, ctx: usize) -> Result<Admitted, GpuError> {
    let heads = g.heads as usize;
    let kv = g.kv_heads as usize;
    // The table is the caller's, so a layer with rope factors is the same rotation launch
    // as one without: only the values in the table differ. NORM pairs over the whole head are
    // `NormTail` at `dims == HEAD`.
    let whole = g.rope.dims as usize == HEAD
        && g.rope.yarn.is_none()
        && g.rope.base.is_finite()
        && g.rope.base > 0.0;
    let turn = match g.rope.mode {
        RopeMode::None if g.rope.dims == 0 && g.rope.yarn.is_none() && !g.rope.factors => {
            Turn::None
        }
        RopeMode::Neox if whole => Turn::Neox,
        RopeMode::NormTail if whole => Turn::NormPair,
        _ => {
            return Err(GpuError::shape(
                WHAT,
                "need NoPE, or whole-head NeoX or NORM pairs without YaRN",
            ));
        }
    };
    // The gate of its own projection is the one the common out-gate kernel gates by here; a gate
    // packed into q's rows, one a head or a latent's has another shape, refused by name.
    if !matches!(g.out_gate, OutGate::None | OutGate::Proj) {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "layer {layer} has output gate {:?}; this binding runs no gate or {:?}, a \
                 projection of the layer input of its own gated by the output-gate kernel",
                g.out_gate,
                OutGate::Proj
            ),
        ));
    }
    let window = g.window.map_or(0, |n| n as usize);
    if hidden == 0
        || ctx == 0
        || u32::try_from(ctx).is_err()
        || kv == 0
        || served_group(heads, kv).is_none()
        || g.head_dim as usize != HEAD
        || g.value_dim as usize != HEAD
        || !g.qk_norm
        || g.o_norm
        || g.select.is_some()
        || g.value_scale.is_some()
        || !eps.is_finite()
        || eps <= 0.0
        || g.window == Some(0)
    {
        return Err(GpuError::shape(
            WHAT,
            format!("unsupported head128 layer {layer}: {g:?}"),
        ));
    }
    let sinks_refused =
        served_group(heads, kv).and_then(|group| group_sinks_refusal(group, g.sinks));
    if let Some(why) = sinks_refused {
        return Err(GpuError::shape(WHAT, format!("layer {layer}: {why}")));
    }
    // The same capacity owner sizes the plan and the physical allocation.
    let capacity = runtime::stores::Rows::Ring.count(g.window.map(u64::from), ctx as u64) as usize;
    Ok(Admitted {
        heads,
        kv,
        window,
        capacity,
        turn,
        sinks: g.sinks,
        gate: g.out_gate == OutGate::Proj,
    })
}

impl Binding {
    /// Bind actual file and resident formats once. No architecture-name dispatch is involved. A
    /// file that spells the projections as the fused stack holds them resident as the three stems
    /// [`split_fused_qkv`] made, each of the stack's file type.
    #[allow(
        clippy::too_many_arguments,
        reason = "the loaded layer and its geometry (rust-quality R8)"
    )]
    pub fn load(
        file: &Split,
        w: &Weights,
        layer: usize,
        spec: &LayerSpec,
        hidden: usize,
        eps: f32,
        ctx: usize,
    ) -> Result<Self, GpuError> {
        let Mixer::Gqa(g) = &spec.mixer else {
            return Err(GpuError::shape(WHAT, "a GQA layer is required"));
        };
        let a = admit(layer, g, hidden, eps, ctx)?;
        let qwidth = a
            .heads
            .checked_mul(HEAD)
            .ok_or_else(|| GpuError::shape(WHAT, "query width overflow"))?;
        let kvwidth =
            a.kv.checked_mul(HEAD)
                .ok_or_else(|| GpuError::shape(WHAT, "KV width overflow"))?;
        let fused = names::blk(layer, QKV_STEM);
        let (q, k, v) = if file.find(&fused).is_some() {
            let ty = site::file_site(file, WHAT, &fused, (qwidth + 2 * kvwidth, hidden), SITES)?;
            (
                Projection::part(w, &fused, names::attn_q(layer), ty, (qwidth, hidden))?,
                Projection::part(w, &fused, names::attn_k(layer), ty, (kvwidth, hidden))?,
                Projection::part(w, &fused, names::attn_v(layer), ty, (kvwidth, hidden))?,
            )
        } else {
            (
                Projection::load(file, w, names::attn_q(layer), qwidth, hidden)?,
                Projection::load(file, w, names::attn_k(layer), kvwidth, hidden)?,
                Projection::load(file, w, names::attn_v(layer), kvwidth, hidden)?,
            )
        };
        Ok(Self {
            layer,
            hidden,
            heads: a.heads,
            kv: a.kv,
            ctx,
            capacity: a.capacity,
            window: a.window,
            turn: a.turn,
            eps,
            norm: vector(file, w, names::attn_norm(layer), hidden)?,
            qnorm: vector(file, w, names::attn_q_norm(layer), HEAD)?,
            knorm: vector(file, w, names::attn_k_norm(layer), HEAD)?,
            sinks: a
                .sinks
                .then(|| vector(file, w, names::attn_sinks(layer), a.heads))
                .transpose()?,
            q,
            k,
            v,
            o: Projection::load(file, w, names::attn_output(layer), hidden, qwidth)?,
            gate: a
                .gate
                .then(|| Projection::load(file, w, names::attn_gate(layer), qwidth, hidden))
                .transpose()?,
        })
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    #[must_use]
    pub fn kv_heads(&self) -> usize {
        self.kv
    }
    #[must_use]
    pub fn window(&self) -> usize {
        self.window
    }
    /// How the layer's heads turn after their norms.
    #[must_use]
    pub fn turn(&self) -> Turn {
        self.turn
    }
    /// Whether the layer gates its attended rows by a projection of its own.
    #[must_use]
    pub fn has_gate(&self) -> bool {
        self.gate.is_some()
    }
    /// Whether a scratch of the layer holds the gemv arm ([`Scratch::set_narrow`]): some projection has a gemv over q8_1
    /// columns. A layer of Q8_0 projections alone holds none and runs the wide arm at every width, so its one-row walk is a
    /// row of its prompt pass bit for bit.
    fn has_gemv(&self) -> bool {
        [&self.q, &self.k, &self.v, &self.o]
            .into_iter()
            .chain(self.gate.as_ref())
            .any(|p| p.has_gemv(1) && !p.reads_rows())
    }
    /// The projections with an NVFP4 twin ([`Nvfp4Twin::takes`]), each with its slot of the scratch's
    /// ([`Scratch::new_prompt_twin`]): the four a walk reads together a slot each, the O projection, whose product
    /// is enqueued after theirs, the query's.
    fn twins(&self) -> impl Iterator<Item = (usize, &Projection)> {
        [
            (0, Some(&self.q)),
            (1, self.gate.as_ref()),
            (2, Some(&self.k)),
            (3, Some(&self.v)),
            (0, Some(&self.o)),
        ]
        .into_iter()
        .filter_map(|(slot, p)| p.map(|p| (slot, p)))
        .filter(|(_, p)| Nvfp4Twin::takes(p.ty))
    }
    /// Whether the layer has a projection with an NVFP4 twin ([`Scratch::new_prompt_twin`]).
    #[must_use]
    pub fn has_twin(&self) -> bool {
        self.twins().next().is_some()
    }
    /// Maximum append-then-attend chunk: past it a ring's append writes over a key an earlier row of the walk still reads.
    /// Plane rows have no overwrite hazard. A longer walk is appended and attended in chunks ([`Binding::enqueue_attend`]),
    /// its projections over all its rows.
    #[must_use]
    pub fn chunk_rows(&self) -> usize {
        if self.capacity == self.ctx {
            self.ctx
        } else {
            self.capacity - self.window + 1
        }
    }

    /// The rows of one append-then-attend chunk of a walk of `m`: all of them where [`Binding::chunk_rows`] holds them, else
    /// that many cut to whole [`CHUNK_ALIGN`]s, so every chunk but the last fills the tensor-core walk's blocks.
    fn attend_chunk(&self, m: usize) -> usize {
        let most = self.chunk_rows();
        if m <= most || most < CHUNK_ALIGN {
            most
        } else {
            most - most % CHUNK_ALIGN
        }
    }

    /// Full attention sub-layer: RMS, Q/K/V, head RMS and the layer's turn, append,
    /// attention (sink-folded when the layer has sinks), O projection, residual: the four
    /// stages in order, then `x1 = x + delta`. Every scratch cell read is written.
    ///
    /// # Safety
    /// The rows of each sequence of `caches` (all `m` of them for one sequence) are at consecutive
    /// absolute positions in `pos`, and `n_keys[t] == pos[t] + 1`.
    /// Cache rows for a sequence's earlier readable positions are initialized. The runtime Store owner
    /// has established retention before a rewind; a wrapped ring cannot restore overwritten keys.
    #[allow(
        clippy::too_many_arguments,
        reason = "borrowed layer launch state (rust-quality R8)"
    )]
    pub unsafe fn enqueue<'c, 's: 'c>(
        &self,
        gpu: &Gpu,
        w: &Weights,
        k: &Kernels,
        s: &mut Scratch,
        caches: impl Into<LayerCaches<'c, 's>>,
        x: &DeviceBuffer<f32>,
        x1: &mut DeviceBuffer<f32>,
        pos: &DeviceBuffer<u32>,
        n_keys: &DeviceBuffer<u32>,
        m: usize,
        rope: &RopeRows,
    ) -> Result<(), GpuError> {
        let caches = caches.into();
        // SAFETY: this method's contract is the branch's.
        unsafe { self.enqueue_branch(gpu, w, k, s, caches, (x, &*x1), (pos, n_keys), m, rope)? };
        gpu.elem()
            .enqueue_add(gpu.stream(), x, &s.delta, m * self.hidden, x1)
    }

    /// [`Binding::enqueue`] whose sub-layer joins the stream by the gated residual
    /// (`models::Residual::Gated`, Ergo's): the four stages in order, then
    /// `x1 = rms_norm(delta)·gain + x·scale` by `join` ([`ElemKernels::enqueue_gated_join`],
    /// the common owner of the join) in place of `x1 = x + delta`. A join of another width than the
    /// layer's is refused by name before the first launch.
    ///
    /// # Safety
    /// [`Binding::enqueue`]'s.
    ///
    /// [`ElemKernels::enqueue_gated_join`]: crate::elem::ElemKernels::enqueue_gated_join
    #[allow(
        clippy::too_many_arguments,
        reason = "borrowed layer launch state and the join (rust-quality R8)"
    )]
    pub unsafe fn enqueue_gated<'c, 's: 'c>(
        &self,
        gpu: &Gpu,
        w: &Weights,
        k: &Kernels,
        s: &mut Scratch,
        caches: impl Into<LayerCaches<'c, 's>>,
        (x, x1): (&DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
        (pos, n_keys): (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        m: usize,
        rope: &RopeRows,
        join: &crate::elem::GatedJoin,
    ) -> Result<(), GpuError> {
        if join.width() != self.hidden {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "layer {}: a gated join {} wide over rows of {}",
                    self.layer,
                    join.width(),
                    self.hidden
                ),
            ));
        }
        let caches = caches.into();
        // SAFETY: this method's contract is the branch's.
        unsafe { self.enqueue_branch(gpu, w, k, s, caches, (x, &*x1), (pos, n_keys), m, rope)? };
        gpu.elem()
            .enqueue_gated_join(gpu.stream(), join, (&s.delta, x), m, x1)
    }

    /// Whether the tensor-core walk serves this layer's attention ([`Scratch::set_tiles`]) over an f16 store: no sinks,
    /// whole packs of eight query heads a key head, the plane or a ring of whole key tiles.
    #[must_use]
    pub fn serves_tiles(&self) -> bool {
        self.sinks.is_none()
            && flash_gqa_h128_prefill::serves(self.heads, self.kv, self.capacity, self.ctx)
    }

    /// Whether a walk of `m` rows on `s` takes this binding's served W4A16
    /// path (both QKV/gate and O fit W4A16 and no imatrix is collecting).
    #[must_use]
    pub fn w4a16_ready(&self, s: &Scratch, m: usize) -> bool {
        s.w4a16_takes(self, m) && crate::imatrix::collector().is_none()
    }

    /// The input RMS norm weight name of this binding (`attn_norm`).
    #[must_use]
    pub fn norm_name(&self) -> &str {
        &self.norm
    }

    /// Run stages 1–4 into `s.delta` (without the residual join), skipping
    /// `enqueue_norm` and `bf16_pairs` when `args.input` is
    /// [`AttnInput::Bf16Ready`] because the previous sub-layer's fused
    /// `gated_join_rms_bf16` already populated `s.w4a16_stage_mut()`.
    ///
    /// # Safety
    /// [`Binding::enqueue`]'s: positions and retained KV rows are valid and
    /// distinct modulo the layer's ring capacity.
    pub unsafe fn enqueue_branch_bf16(
        &self,
        gpu: &Gpu,
        w: &Weights,
        k: &Kernels,
        args: BranchBf16Args<'_, '_>,
    ) -> Result<(), GpuError> {
        let BranchBf16Args {
            s,
            caches,
            x,
            pos,
            n_keys,
            m,
            rope,
            input,
        } = args;
        self.fits(s, m)?;
        self.attend_fits(&caches, pos, n_keys, m, rope)?;
        if x.len() < m * self.hidden {
            return Err(self.misfit(m));
        }
        if matches!(input, AttnInput::Bf16Ready)
            && s.w4a16_takes(self, m)
            && let (Some(sg), Some(n)) = (s.gate.as_mut(), s.narrow.as_ref())
        {
            s.arms.w4a16 += 4;
            let ys = [&mut s.q, sg, &mut s.k, &mut s.v];
            s.arms.beside += self.enqueue_bf16_qkv(gpu, w, k, &n.stage, (m, s.beside), ys)?;
        } else {
            self.enqueue_norm(gpu, w, s, x, m)?;
            self.enqueue_qkv(gpu, w, k, s, m)?;
        }
        // SAFETY: caller guarantees valid positions and distinct physical ring rows.
        unsafe { self.enqueue_attend(gpu, w, k, s, caches, pos, n_keys, m, rope)? };
        self.enqueue_out(gpu, w, k, s, m)
    }

    /// The four stages of the sub-layer into the scratch's `delta` ([`Scratch::delta`]), every
    /// shape refused before the first launch, not between stages: what [`Binding::enqueue`] and
    /// [`Binding::enqueue_gated`] join to the stream by their own rule.
    ///
    /// # Safety
    /// [`Binding::enqueue`]'s.
    #[allow(
        clippy::too_many_arguments,
        reason = "borrowed layer launch state (rust-quality R8)"
    )]
    unsafe fn enqueue_branch(
        &self,
        gpu: &Gpu,
        w: &Weights,
        k: &Kernels,
        s: &mut Scratch,
        caches: LayerCaches<'_, '_>,
        (x, x1): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
        (pos, n_keys): (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        m: usize,
        rope: &RopeRows,
    ) -> Result<(), GpuError> {
        self.fits(s, m)?;
        self.attend_fits(&caches, pos, n_keys, m, rope)?;
        if x.len() < m * self.hidden || x1.len() < m * self.hidden {
            return Err(self.misfit(m));
        }
        self.enqueue_norm(gpu, w, s, x, m)?;
        self.enqueue_qkv(gpu, w, k, s, m)?;
        // SAFETY: this method's contract is the stage's.
        unsafe { self.enqueue_attend(gpu, w, k, s, caches, pos, n_keys, m, rope)? };
        self.enqueue_out(gpu, w, k, s, m)
    }

    fn misfit(&self, m: usize) -> GpuError {
        GpuError::shape(
            WHAT,
            format!(
                "layer {} incompatible scratch/cache/rows: m={m}",
                self.layer
            ),
        )
    }

    /// `m` rows fit the scratch and this layer's store.
    fn fits(&self, s: &Scratch, m: usize) -> Result<(), GpuError> {
        if m == 0
            || m > s.rows
            || m > self.ctx
            || s.hidden != self.hidden
            || s.heads != self.heads
            || s.kv != self.kv
            || (self.gate.is_some() && s.gate.is_none())
        {
            return Err(self.misfit(m));
        }
        Ok(())
    }

    /// The caches, the positions and the table fit stage 3 for `m` rows: every sequence's store of
    /// this layer is of its shape, and the sequences' rows cut the `m` rows in order.
    fn attend_fits(
        &self,
        caches: &LayerCaches<'_, '_>,
        pos: &DeviceBuffer<u32>,
        n_keys: &DeviceBuffer<u32>,
        m: usize,
        rope: &RopeRows,
    ) -> Result<(), GpuError> {
        let fits = |c: &Cache| c.capacity == self.capacity && c.kv == self.kv;
        let caches_fit = match caches {
            LayerCaches::One(cache) => fits(cache),
            LayerCaches::Seqs { seqs, layer } => {
                cuts(seqs.iter().map(|s| &s.rows), m)
                    && seqs.iter().all(|s| s.caches.get(*layer).is_some_and(fits))
            }
        };
        if !caches_fit
            || pos.len() < m
            || n_keys.len() < m
            || (self.turn != Turn::None && (rope.width != HEAD || rope.rows() < self.ctx))
        {
            return Err(self.misfit(m));
        }
        Ok(())
    }

    /// Stage 1: the input RMS norm of `m` rows of `x` by `attn_norm`, into the scratch's normed
    /// rows ([`Scratch::normed`]).
    pub fn enqueue_norm(
        &self,
        gpu: &Gpu,
        w: &Weights,
        s: &mut Scratch,
        x: &DeviceBuffer<f32>,
        m: usize,
    ) -> Result<(), GpuError> {
        self.fits(s, m)?;
        if x.len() < m * self.hidden {
            return Err(self.misfit(m));
        }
        if s.staged == m {
            return Ok(());
        }
        gpu.elem().enqueue_rms_norm(
            gpu.stream(),
            x,
            w.f32_buf(WHAT, &self.norm)?,
            self.eps,
            self.hidden,
            m,
            &mut s.xn,
        )
    }

    /// The served q, output gate, k and v of `m` rows, `ys` in that order, over the normed rows' BF16 pairs `xb`
    /// ([`Scratch::set_served`]): one launch where the four are of one type the quad entry reads ([`site::w4a16_fits`]), else
    /// k and v in q's launch where `beside` asks for it and an entry runs the three ([`site::a16_with_kv_fits`]) and the
    /// gate in its own, else a launch each ([`site::a16_on`]). Returns the launches that ran k and v beside q.
    fn enqueue_bf16_qkv(
        &self,
        gpu: &Gpu,
        w: &Weights,
        k: &Kernels,
        xb: &DeviceBuffer<f32>,
        (m, beside): (usize, bool),
        ys: [&mut DeviceBuffer<f32>; 4],
    ) -> Result<u64, GpuError> {
        let gate = (self.gate.as_ref()).ok_or_else(|| self.misfit(m))?;
        let parts = [&self.q, gate, &self.k, &self.v];
        let hidden = self.q.k;
        if site::w4a16_fits(&parts.map(|p| p.ty), hidden) {
            site::w4a16_quad_on(
                gpu.stream(),
                &k.by.kgemv,
                parts.map(|p| (p.ty, w, p.name.as_str())),
                xb,
                (m, hidden),
                ys,
            )?;
            return Ok(0);
        }
        if beside && site::a16_with_kv_fits(self.q.ty, [self.k.ty, self.v.ty], hidden) {
            let [q, g, key, value] = ys;
            site::a16_with_kv_on(
                gpu.stream(),
                &k.by.kgemv,
                (self.q.ty, w, &self.q.name),
                [&self.k.name, &self.v.name],
                xb,
                (m, hidden),
                [q, key, value],
            )?;
            site::a16_on(
                gpu,
                &k.by.kgemv,
                (gate.ty, w, &gate.name),
                xb,
                (m, gate.k),
                g,
            )?;
            return Ok(1);
        }
        for (p, y) in parts.into_iter().zip(ys) {
            site::a16_on(gpu, &k.by.kgemv, (p.ty, w, &p.name), xb, (m, p.k), y)?;
        }
        Ok(0)
    }

    /// The columns this layer's projections read of its normed rows, for the launch that ends the sub-layer before it to write
    /// ([`Gemm32Kernels::enqueue_gated_join_rms32`]) over a walk of `m` rows; the layer's [`Binding::enqueue_norm`] and
    /// quantizer then run nothing. The caller enqueues that launch before the layer. `None`: a walk whose projections run
    /// the gemv or the W4A16 arm, and a layer or scratch [`WideActs::joined`] does not take.
    pub fn joined_input<'s>(&self, s: &'s mut Scratch, m: usize) -> Option<&'s mut GemmAct32> {
        if m <= s.narrow_cols()
            || s.w4a16_takes(self, m)
            || s.gemv_in_turn(self, m)
            || self.fits(s, m).is_err()
        {
            return None;
        }
        let twin = s.twin.on(m);
        let gate = self.gate.as_ref().unwrap_or(&self.q);
        let tys = [&self.q, &self.k, &self.v, gate].map(|p| p.read_ty(twin));
        let act = s.input.joined(&tys)?;
        s.staged = m;
        Some(act)
    }

    /// Stage 2: the dense route of `m` rows (which [`Binding::enqueue_out`] reads too), the
    /// input's typed forms, and the q, k and v projections of the scratch's normed rows into its
    /// q, k and v rows ([`Scratch::q`], [`Scratch::k`], [`Scratch::v`]), and a gated layer's gate
    /// projection of the same rows into [`Scratch::gate`].
    pub fn enqueue_qkv(
        &self,
        gpu: &Gpu,
        w: &Weights,
        k: &Kernels,
        s: &mut Scratch,
        m: usize,
    ) -> Result<(), GpuError> {
        self.fits(s, m)?;
        let fault = gpu.layer_sink(self.layer)?;
        if s.w4a16_takes(self, m)
            && let (Some(g), Some(sg), Some(n)) =
                (self.gate.as_ref(), s.gate.as_mut(), s.narrow.as_mut())
        {
            // The served arm: the normed rows' BF16 pairs in the gemv's staging, then the four projections over them.
            for p in [&self.q, g, &self.k, &self.v] {
                p.feed(gpu, &s.xn, m)?;
            }
            site::bf16_pairs_on(
                gpu.stream(),
                &k.by.kgemv,
                &s.xn,
                m * self.q.k,
                fault,
                &mut n.stage,
            )?;
            s.arms.w4a16 += 4;
            let ys = [&mut s.q, sg, &mut s.k, &mut s.v];
            s.arms.beside += self.enqueue_bf16_qkv(gpu, w, k, &n.stage, (m, s.beside), ys)?;
            return Ok(());
        }
        if s.gemv_in_turn(self, m) {
            return self.enqueue_qkv_in_turn(gpu, w, k, s, m);
        }
        let wide = WideKernels {
            gemm: &k.gemm,
            g32: Some(&k.g32),
        };
        let narrow = s.narrow_takes(m);
        let gemv = |p: &Projection| narrow && p.has_gemv(m);
        // The dense route is the wide arm's; a layer whose every projection runs the gemv needs none, and leaves `routed`
        // where it was (the O projection's wide arm refuses a route that was not written for its rows).
        if !(gemv(&self.q)
            && gemv(&self.k)
            && gemv(&self.v)
            && gemv(&self.o)
            && self.gate.as_ref().is_none_or(gemv))
        {
            k.gemm
                .enqueue_route_dense(gpu.stream(), m, &mut s.route, fault)?;
            s.routed = m;
        }
        let projections = [
            Some(&self.q),
            Some(&self.k),
            Some(&self.v),
            self.gate.as_ref(),
        ];
        // The wide forms of the projections that run the wide arm, the q8_1 column of those that run the gemv.
        let (mut wide_tys, mut n_wide) = ([self.q.ty; 4], 0);
        for p in projections.into_iter().flatten().filter(|p| !gemv(p)) {
            wide_tys[n_wide] = p.read_ty(s.twin.on(m));
            n_wide += 1;
            s.twin.write(gpu, w, &p.name, m)?;
        }
        if std::mem::take(&mut s.staged) != m {
            s.input
                .quantize(gpu, &wide, fault, &s.xn, m, &wide_tys[..n_wide])?;
        }
        if let Some(n) = s.narrow.as_mut()
            && (projections.into_iter().flatten()).any(|p| gemv(p) && !p.reads_rows())
        {
            gpu.enqueue_quantize_q8_1_on(gpu.stream(), &s.xn, &mut n.input[m - 1], fault)?;
        }
        let Scratch {
            input,
            xn,
            route,
            q,
            k: sk,
            v,
            gate: sg,
            narrow: n,
            arms,
            twin,
            ..
        } = s;
        let twin = twin.on(m);
        // q, out gate, k and v of a walk on the gemv, all NVFP4: one launch over the four tensors'
        // rows at the walk's columns (`site::kgemv_quad_on`, each value the gemv's of that column bit
        // for bit). `arms.gemv` counts the four projections it replaces, `arms.quad` the launch.
        if let (Some(n), Some(g), Some(sg)) = (n.as_ref(), self.gate.as_ref(), sg.as_mut())
            && [&self.q, g, &self.k, &self.v].into_iter().all(gemv)
            && site::kgemv_quad_fits([self.q.ty, g.ty, self.k.ty, self.v.ty])
        {
            if let Some(c) = crate::imatrix::collector() {
                for p in [&self.q, g, &self.k, &self.v] {
                    c.feed_dense(gpu, &p.name, xn, (m, p.k))?;
                }
            }
            arms.gemv += 4;
            arms.quad += 1;
            return site::kgemv_quad_on(
                gpu.stream(),
                &k.by.kgemv,
                [
                    (self.q.ty, w, &self.q.name),
                    (g.ty, w, &g.name),
                    (self.k.ty, w, &self.k.name),
                    (self.v.ty, w, &self.v.name),
                ],
                &n.input[m - 1],
                [q, sg, sk, v],
            );
        }
        // K and V over the f32 rows: one launch at one column where it fits (`site::resident_gemv_pair_on`).
        let paired = [&self.k, &self.v]
            .into_iter()
            .all(|p| p.reads_rows() && gemv(p));
        if paired {
            for p in [&self.k, &self.v] {
                p.feed(gpu, xn, m)?;
            }
            let names = [self.k.name.as_str(), self.v.name.as_str()];
            let one = site::resident_gemv_pair_on(
                gpu,
                gpu.stream(),
                (w, names),
                xn,
                m,
                [&mut *sk, &mut *v],
            )?;
            arms.gemv += 2;
            arms.pair += u64::from(one);
        }
        for (p, y) in [
            (Some(&self.q), Some(q)),
            ((!paired).then_some(&self.k), Some(sk)),
            ((!paired).then_some(&self.v), Some(v)),
            (self.gate.as_ref(), sg.as_mut()),
        ] {
            let (Some(p), Some(y)) = (p, y) else {
                continue;
            };
            match n.as_mut() {
                Some(_) if gemv(p) && p.reads_rows() => {
                    p.enqueue_row_gemv(gpu, w, xn, m, y)?;
                    arms.gemv += 1;
                }
                Some(n) if gemv(p) => {
                    let Narrow { input, stage, .. } = n;
                    p.enqueue_gemv(gpu, w, &k.by, &input[m - 1], xn, fault, (stage, y))?;
                    arms.gemv += 1;
                }
                _ => {
                    p.enqueue(gpu, w, &wide, (&*input, twin), xn, route, m, y)?;
                    arms.wide += 1;
                    arms.fp4 += u64::from(p.reads_fp4(input, twin));
                }
            }
        }
        Ok(())
    }

    /// [`Binding::enqueue_qkv`] by the gemv over the rows in turn ([`Scratch::gemv_in_turn`]), its columns a launch.
    fn enqueue_qkv_in_turn(
        &self,
        gpu: &Gpu,
        w: &Weights,
        k: &Kernels,
        s: &mut Scratch,
        m: usize,
    ) -> Result<(), GpuError> {
        let fault = gpu.layer_sink(self.layer)?;
        let Scratch {
            xn,
            q,
            k: sk,
            v,
            gate: sg,
            narrow: Some(Narrow { input, stage, .. }),
            arms,
            ..
        } = s
        else {
            return Err(self.misfit(m));
        };
        let quad = (self.gate.as_ref())
            .is_some_and(|g| site::kgemv_quad_fits([self.q.ty, g.ty, self.k.ty, self.v.ty]));
        let projections = [
            Some(&self.q),
            self.gate.as_ref(),
            Some(&self.k),
            Some(&self.v),
        ];
        for at in (0..m).step_by(input.len()) {
            let c = input.len().min(m - at);
            let x = rows_of(xn, (at, c), self.hidden)?;
            let act = &mut input[c - 1];
            if (projections.into_iter().flatten()).any(|p| !p.reads_rows()) {
                gpu.enqueue_quantize_q8_1_on(gpu.stream(), &x, act, fault)?;
            }
            if let (true, Some(g), Some(sg)) = (quad, self.gate.as_ref(), sg.as_mut()) {
                let sites = [&self.q, g, &self.k, &self.v];
                for p in sites {
                    p.feed(gpu, &x, c)?;
                }
                arms.gemv += 4;
                arms.quad += 1;
                site::kgemv_quad_on(
                    gpu.stream(),
                    &k.by.kgemv,
                    sites.map(|p| (p.ty, w, p.name.as_str())),
                    act,
                    [
                        &mut *rows_mut(q, (at, c), self.q.rows)?,
                        &mut *rows_mut(sg, (at, c), g.rows)?,
                        &mut *rows_mut(sk, (at, c), self.k.rows)?,
                        &mut *rows_mut(v, (at, c), self.v.rows)?,
                    ],
                )?;
                continue;
            }
            let ys = [Some(&mut *q), sg.as_mut(), Some(&mut *sk), Some(&mut *v)];
            for (p, y) in projections.into_iter().zip(ys) {
                let (Some(p), Some(y)) = (p, y) else {
                    continue;
                };
                let mut y = rows_mut(y, (at, c), p.rows)?;
                p.enqueue_columns(gpu, w, &k.by, (&*act, &*x), fault, (&mut *stage, &mut *y))?;
                arms.gemv += 1;
            }
        }
        Ok(())
    }

    /// Stage 3: the head RMS norms and the layer's turn of the scratch's q and k rows in place,
    /// their append with the v rows to `cache`, and the attention into the scratch's attended
    /// rows ([`Scratch::attended`]). A walk longer than a ring keeps ([`Binding::chunk_rows`]) goes in chunks, each appended
    /// and attended before the next is appended; a row-at-a-time attention longer than the scratch's partial segments hold
    /// ([`Scratch::new_prompt`]) goes in launches of that many rows. Several sequences' rows go one
    /// sequence after another, each as a walk of its rows alone would.
    ///
    /// # Safety
    /// As [`Binding::enqueue`]'s.
    #[allow(
        clippy::too_many_arguments,
        reason = "borrowed layer launch state (rust-quality R8)"
    )]
    pub unsafe fn enqueue_attend<'c, 's: 'c>(
        &self,
        gpu: &Gpu,
        w: &Weights,
        k: &Kernels,
        s: &mut Scratch,
        caches: impl Into<LayerCaches<'c, 's>>,
        pos: &DeviceBuffer<u32>,
        n_keys: &DeviceBuffer<u32>,
        m: usize,
        rope: &RopeRows,
    ) -> Result<(), GpuError> {
        let caches = caches.into();
        self.fits(s, m)?;
        self.attend_fits(&caches, pos, n_keys, m, rope)?;
        let words = (pos, n_keys);
        match caches {
            LayerCaches::One(cache) => {
                // SAFETY: this method's contract for its one sequence.
                unsafe { self.attend_rows(gpu, w, k, s, cache, words, (0, m), rope) }
            }
            LayerCaches::Seqs { seqs, layer } => {
                for seq in seqs {
                    let rows = (seq.rows.start, seq.rows.len());
                    // SAFETY: this method's contract holds for each sequence's rows over its own
                    // stores, and `attend_fits` found this layer's among them.
                    unsafe {
                        self.attend_rows(gpu, w, k, s, &mut seq.caches[layer], words, rows, rope)?;
                    }
                }
                Ok(())
            }
        }
    }

    /// [`Binding::enqueue_attend`] of one sequence: rows `base .. base + m` of the scratch, of `pos`
    /// and of `n_keys`, over `cache`.
    ///
    /// # Safety
    /// As [`Binding::enqueue`]'s for those rows.
    #[allow(
        clippy::too_many_arguments,
        reason = "borrowed layer launch state (rust-quality R8)"
    )]
    unsafe fn attend_rows(
        &self,
        gpu: &Gpu,
        w: &Weights,
        k: &Kernels,
        s: &mut Scratch,
        cache: &mut Cache,
        (pos, n_keys): (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        (base, m): (usize, usize),
        rope: &RopeRows,
    ) -> Result<(), GpuError> {
        let stream = gpu.stream();
        let fault = gpu.layer_sink(self.layer)?;
        let gq = w.f32_buf(WHAT, &self.qnorm)?;
        let gk = w.f32_buf(WHAT, &self.knorm)?;
        let sinks = self
            .sinks
            .as_ref()
            .map(|name| w.f32_buf(WHAT, name))
            .transpose()?;
        match &mut cache.storage {
            CacheStorage::F16 {
                k: cache_k,
                v: cache_v,
            } => {
                let (query, key) = (self.heads * HEAD, self.kv * HEAD);
                let chunk = self.attend_chunk(m);
                let end = base + m;
                let mut at = base;
                while at < end {
                    let c = (end - at).min(chunk);
                    let mut q = rows_mut(&mut s.q, (at, c), query)?;
                    let mut sk = rows_mut(&mut s.k, (at, c), key)?;
                    let v = rows_of(&s.v, (at, c), key)?;
                    let at_pos = rows_of(pos, (at, c), 1)?;
                    // SAFETY: positions and initialized retained rows are the caller's contract; a chunk is at most
                    // chunk_rows, so its append writes over no key a row of it reads, and every earlier chunk was
                    // attended before it.
                    unsafe {
                        k.enqueue_append_turn(
                            stream,
                            NeoxArgs {
                                q: &mut q,
                                k: &mut sk,
                                v: &v,
                                gq,
                                gk,
                                table: &rope.table,
                                pos: &at_pos,
                                eps: self.eps,
                                n_head: self.heads,
                                n_kv: self.kv,
                                ctx: self.ctx,
                                m: c,
                                fault,
                                cache_k: &mut *cache_k,
                                cache_v: &mut *cache_v,
                            },
                            self.capacity,
                            self.turn,
                        )?;
                    }
                    drop((q, sk));
                    let tiles = s.tiles && c >= PREFILL_ROWS && self.serves_tiles();
                    s.arms.tiles += u64::from(tiles);
                    let most = if tiles { c } else { s.part_rows };
                    let mut from = 0;
                    while from < c {
                        let r = (c - from).min(most);
                        let span = (at + from, r);
                        let args = H128SwaArgs {
                            q: &*rows_of(&s.q, span, query)?,
                            kc: &*cache_k,
                            vc: &*cache_v,
                            n_keys: &*rows_of(n_keys, span, 1)?,
                            scale: 1.0 / (HEAD as f32).sqrt(),
                            n_kv: self.kv,
                            ctx: self.ctx,
                            m: r,
                            window: self.window,
                            sinks,
                            part_v: &mut s.part_v,
                            part_ms: &mut s.part_ms,
                            fault,
                            y: &mut *rows_mut(&mut s.attended, span, query)?,
                        };
                        if tiles {
                            k.enqueue_tiles(stream, args, self.heads, self.capacity)?;
                        } else {
                            k.enqueue_attention(stream, args, self.heads, self.capacity)?;
                        }
                        from += r;
                    }
                    at += c;
                }
                Ok(())
            }
            CacheStorage::Quant {
                fmt,
                k_codes,
                v_codes,
                scales,
            } => {
                if self.capacity != self.ctx || self.window != 0 {
                    return Err(GpuError::shape(
                        WHAT,
                        format!(
                            "layer {}: quantized KV cache ({fmt}) is only supported on full-attention \
                             planes (capacity={}, ctx={}, window={})",
                            self.layer, self.capacity, self.ctx, self.window
                        ),
                    ));
                }
                let kv = *fmt;
                let (query, key) = (self.heads * HEAD, self.kv * HEAD);
                let mut q = rows_mut(&mut s.q, (base, m), query)?;
                let mut sk = rows_mut(&mut s.k, (base, m), key)?;
                let v = rows_of(&s.v, (base, m), key)?;
                let at_pos = rows_of(pos, (base, m), 1)?;
                // SAFETY: positions are distinct by caller contract; plane holds full `ctx`.
                unsafe {
                    k.quant.enqueue_append(
                        stream,
                        QuantAppendArgs {
                            q: &mut q,
                            k: &mut sk,
                            v: &v,
                            gq,
                            gk,
                            table: &rope.table,
                            pos: &at_pos,
                            eps: self.eps,
                            n_head: self.heads,
                            n_kv: self.kv,
                            ctx: self.ctx,
                            m,
                            turn: self.turn,
                            kv,
                            fault,
                            k_codes,
                            v_codes,
                            scales,
                        },
                    )?;
                }
                drop((q, sk));
                let end = base + m;
                let mut from = base;
                while from < end {
                    let r = (end - from).min(s.part_rows);
                    k.quant.enqueue_attention(
                        stream,
                        QuantAttnArgs {
                            q: &*rows_of(&s.q, (from, r), query)?,
                            k_codes: &*k_codes,
                            v_codes: &*v_codes,
                            scales: &*scales,
                            n_keys: &*rows_of(n_keys, (from, r), 1)?,
                            scale: 1.0 / (HEAD as f32).sqrt(),
                            n_head: self.heads,
                            n_kv: self.kv,
                            ctx: self.ctx,
                            m: r,
                            window: self.window,
                            kv,
                            sinks,
                            part_v: &mut s.part_v,
                            part_ms: &mut s.part_ms,
                            fault,
                            y: &mut *rows_mut(&mut s.attended, (from, r), query)?,
                        },
                    )?;
                    from += r;
                }
                Ok(())
            }
        }
    }

    /// Stage 4: the O projection of the scratch's attended rows (a gated layer's, gated first:
    /// `attended · sigmoid(gate)` into [`Scratch::gated`]) into its delta rows
    /// ([`Scratch::delta`]), over the route [`Binding::enqueue_qkv`] wrote for the same `m`
    /// (another `m` is refused by name).
    pub fn enqueue_out(
        &self,
        gpu: &Gpu,
        w: &Weights,
        k: &Kernels,
        s: &mut Scratch,
        m: usize,
    ) -> Result<(), GpuError> {
        self.fits(s, m)?;
        // The O projection's gemv and its served arm read no route; its wide arm reads the one `enqueue_qkv` wrote for
        // these rows.
        let w4a16 = s.w4a16_takes(self, m);
        let in_turn = s.gemv_in_turn(self, m);
        let o_gemv = s.narrow_takes(m) && self.o.has_gemv(m);
        if !(o_gemv || w4a16 || in_turn) && s.routed != m {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "layer {}: the O projection of {m} rows reads the route enqueue_qkv wrote, \
                     which is for {} rows",
                    self.layer, s.routed
                ),
            ));
        }
        let fault = gpu.layer_sink(self.layer)?;
        let wide = WideKernels {
            gemm: &k.gemm,
            g32: Some(&k.g32),
        };
        if w4a16
            && self.gate.is_some()
            && crate::imatrix::collector().is_none()
            && let (Some(gate), Some(n)) = (s.gate.as_ref(), s.narrow.as_mut())
        {
            // Fused out-gate + BF16 pair packing straight into n.stage, skipping
            // the f32 `gated` HBM round-trip and separate `bf16_pairs` launch.
            k.out_gate.enqueue_out_gate_bf16(
                gpu.stream(),
                OutGateArgs {
                    kind: OutGate::Proj,
                    attn: &s.attended,
                    gate,
                    n_head: self.heads,
                    m,
                    fault,
                    y: &mut n.stage,
                },
            )?;
            s.arms.w4a16 += 1;
            return site::a16_on(
                gpu,
                &k.by.kgemv,
                (self.o.ty, w, &self.o.name),
                &n.stage,
                (m, self.o.k),
                &mut s.delta,
            );
        }
        if self.gate.is_some() {
            let (Some(gate), Some(gated)) = (s.gate.as_ref(), s.gated.as_mut()) else {
                return Err(self.misfit(m));
            };
            k.out_gate.enqueue_out_gate(
                gpu.stream(),
                OutGateArgs {
                    kind: OutGate::Proj,
                    attn: &s.attended,
                    gate,
                    n_head: self.heads,
                    m,
                    fault,
                    y: gated,
                },
            )?;
        }
        let into_o = if self.gate.is_some() {
            s.gated.as_ref().ok_or_else(|| self.misfit(m))?
        } else {
            &s.attended
        };
        if w4a16 && let Some(n) = s.narrow.as_mut() {
            if let Some(c) = crate::imatrix::collector() {
                c.feed_dense(gpu, &self.o.name, into_o, (m, self.o.k))?;
            }
            let query = self.o.k;
            site::bf16_pairs_on(
                gpu.stream(),
                &k.by.kgemv,
                into_o,
                m * query,
                fault,
                &mut n.stage,
            )?;
            s.arms.w4a16 += 1;
            return site::a16_on(
                gpu,
                &k.by.kgemv,
                (self.o.ty, w, &self.o.name),
                &n.stage,
                (m, query),
                &mut s.delta,
            );
        }
        if in_turn && let Some(n) = s.narrow.as_mut() {
            let Narrow { output, stage, .. } = n;
            for at in (0..m).step_by(output.len()) {
                let c = output.len().min(m - at);
                let x = rows_of(into_o, (at, c), self.o.k)?;
                let act = &mut output[c - 1];
                if !self.o.reads_rows() {
                    gpu.enqueue_quantize_q8_1_on(gpu.stream(), &x, act, fault)?;
                }
                let mut y = rows_mut(&mut s.delta, (at, c), self.o.rows)?;
                self.o.enqueue_columns(
                    gpu,
                    w,
                    &k.by,
                    (&*act, &*x),
                    fault,
                    (&mut *stage, &mut *y),
                )?;
                s.arms.gemv += 1;
            }
            return Ok(());
        }
        if o_gemv && self.o.reads_rows() {
            s.arms.gemv += 1;
            return self.o.enqueue_row_gemv(gpu, w, into_o, m, &mut s.delta);
        }
        if o_gemv && let Some(n) = s.narrow.as_mut() {
            let Narrow { output, stage, .. } = n;
            let act = &mut output[m - 1];
            gpu.enqueue_quantize_q8_1_on(gpu.stream(), into_o, act, fault)?;
            s.arms.gemv += 1;
            return self
                .o
                .enqueue_gemv(gpu, w, &k.by, act, into_o, fault, (stage, &mut s.delta));
        }
        s.twin.write(gpu, w, &self.o.name, m)?;
        let twin = s.twin.on(m);
        s.output
            .quantize(gpu, &wide, fault, into_o, m, &[self.o.read_ty(twin)])?;
        s.arms.wide += 1;
        s.arms.fp4 += u64::from(self.o.reads_fp4(&s.output, twin));
        let acts = (&s.output, twin);
        self.o
            .enqueue(gpu, w, &wide, acts, into_o, &s.route, m, &mut s.delta)
    }
}

/// Cut layer `layer`'s resident fused q|k|v stack (`attn_qkv.weight`, the file's spelling when
/// it has one) into the three stems [`Binding::load`] reads — `attn_q` the first `heads ·`
/// [`HEAD`] rows, `attn_k` the next `kv_heads ·` [`HEAD`], `attn_v` the last `kv_heads ·` [`HEAD`]
/// (llama.cpp's `build_qkv` views) — in the stack's own resident format, freeing the stack.
/// `Ok(false)` for a file that spells three tensors. A stack that is not resident, or whose rows
/// are not the three parts', is refused by name. Load-time only.
pub fn split_fused_qkv(
    file: &Split,
    w: &mut Weights,
    stream: &cuda_core::CudaStream,
    layer: usize,
    g: &Gqa,
) -> Result<bool, GpuError> {
    let fused = names::blk(layer, QKV_STEM);
    if file.find(&fused).is_none() {
        return Ok(false);
    }
    let q = g.heads as usize * HEAD;
    let kv = g.kv_heads as usize * HEAD;
    let rows = w
        .get(&fused)
        .ok_or_else(|| GpuError::tensor(WHAT, &fused, "a resident fused q|k|v stack"))?
        .rows();
    if g.head_dim as usize != HEAD || g.value_dim as usize != HEAD || rows != q + 2 * kv {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "{fused} holds {rows} rows; layer {layer}'s {} query and {} key heads of {}/{} \
                 values make {} q, {kv} k and {kv} v rows",
                g.heads, g.kv_heads, g.head_dim, g.value_dim, q
            ),
        ));
    }
    let kv_part = format!("{fused}#kv");
    w.split_rows(stream, &fused, q, names::attn_q(layer), kv_part.clone())?;
    w.split_rows(
        stream,
        &kv_part,
        kv,
        names::attn_k(layer),
        names::attn_v(layer),
    )?;
    Ok(true)
}

/// Whether the attention layer's input BF16 pairs were already written into
/// `Scratch::w4a16_stage_mut()` by the previous sub-layer's fused join+norm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnInput {
    /// Normalize `x` and pack BF16 pairs in this layer.
    Raw,
    /// `Scratch::w4a16_stage_mut()` already holds the normed BF16 pairs.
    Bf16Ready,
}

/// Arguments for [`Binding::enqueue_branch_bf16`].
pub struct BranchBf16Args<'a, 's> {
    pub s: &'a mut Scratch,
    pub caches: LayerCaches<'a, 's>,
    pub x: &'a DeviceBuffer<f32>,
    pub pos: &'a DeviceBuffer<u32>,
    pub n_keys: &'a DeviceBuffer<u32>,
    pub m: usize,
    pub rope: &'a RopeRows,
    pub input: AttnInput,
}

/// Device buffers backing one head-128 layer's physical K/V cache.
pub enum CacheStorage {
    /// Lossless FP16 K and V planes (`[n_kv][capacity][HEAD]` u16 each). Used for all
    /// sliding-window rings and for full-attention layers when `KvPair::F16`.
    F16 {
        k: DeviceBuffer<u16>,
        v: DeviceBuffer<u16>,
    },
    /// Quantized full-attention planes (`k_codes`, `v_codes`, and shared `scales` holding K scales
    /// followed contiguously by V scales).
    Quant {
        fmt: KvPair,
        k_codes: DeviceBuffer<u32>,
        v_codes: DeviceBuffer<u32>,
        scales: DeviceBuffer<u16>,
    },
}

/// Only the physical cache travels with a slot. Logical retention stays in runtime::Store.
pub struct Cache {
    storage: CacheStorage,
    capacity: usize,
    kv: usize,
}

/// One sequence's rows of a walk, and its caches, one a layer.
pub struct SeqCaches<'a> {
    pub rows: Range<usize>,
    pub caches: &'a mut [Cache],
}

/// The caches a layer's rows are appended to and attend over.
pub enum LayerCaches<'a, 's> {
    /// One sequence's, for every row of the walk.
    One(&'a mut Cache),
    /// Layer `layer`'s of several sequences, each for its own rows. The sequences' rows cut the
    /// walk's in order; anything else is refused by name before the layer's first launch.
    Seqs {
        seqs: &'a mut [SeqCaches<'s>],
        layer: usize,
    },
}

impl<'a> From<&'a mut Cache> for LayerCaches<'a, '_> {
    fn from(cache: &'a mut Cache) -> Self {
        LayerCaches::One(cache)
    }
}

/// Whether `rows` cut `0 .. m` in order, none of them empty.
fn cuts<'a>(rows: impl IntoIterator<Item = &'a Range<usize>>, m: usize) -> bool {
    let mut at = 0;
    for r in rows {
        if r.start != at || r.end <= at {
            return false;
        }
        at = r.end;
    }
    at == m
}

impl Cache {
    /// Allocate an FP16 cache for `binding`.
    pub fn new(gpu: &Gpu, binding: &Binding) -> Result<Self, GpuError> {
        Self::new_with(gpu, binding, KvPair::F16)
    }

    /// Allocate a cache for `binding`, applying `full_kv` on full-attention layers
    /// (`binding.window() == 0`) while keeping sliding-window layers in lossless FP16.
    pub fn new_with(gpu: &Gpu, binding: &Binding, full_kv: KvPair) -> Result<Self, GpuError> {
        let storage = if binding.window == 0 && !full_kv.is_f16() {
            let rows = binding
                .kv
                .checked_mul(binding.capacity)
                .ok_or_else(|| GpuError::shape(WHAT, "quantized cache row count overflow"))?;
            let k_cw = full_kv
                .k
                .row_code_words(HEAD)
                .ok_or_else(|| GpuError::shape(WHAT, "invalid k_fmt for head 128"))?;
            let v_cw = full_kv
                .v
                .row_code_words(HEAD)
                .ok_or_else(|| GpuError::shape(WHAT, "invalid v_fmt for head 128"))?;
            let k_su = full_kv
                .k
                .row_scale_u16s(HEAD)
                .ok_or_else(|| GpuError::shape(WHAT, "invalid k_fmt scales for head 128"))?;
            let v_su = full_kv
                .v
                .row_scale_u16s(HEAD)
                .ok_or_else(|| GpuError::shape(WHAT, "invalid v_fmt scales for head 128"))?;
            let k_len = rows
                .checked_mul(k_cw)
                .ok_or_else(|| GpuError::shape(WHAT, "k_codes allocation overflow"))?;
            let v_len = rows
                .checked_mul(v_cw)
                .ok_or_else(|| GpuError::shape(WHAT, "v_codes allocation overflow"))?;
            let s_len = rows
                .checked_mul(k_su + v_su)
                .ok_or_else(|| GpuError::shape(WHAT, "scales allocation overflow"))?;
            CacheStorage::Quant {
                fmt: full_kv,
                k_codes: DeviceBuffer::zeroed(gpu.stream(), k_len)?,
                v_codes: DeviceBuffer::zeroed(gpu.stream(), v_len)?,
                scales: DeviceBuffer::zeroed(gpu.stream(), s_len)?,
            }
        } else {
            let n = binding
                .kv
                .checked_mul(binding.capacity)
                .and_then(|n| n.checked_mul(HEAD))
                .ok_or_else(|| GpuError::shape(WHAT, "cache allocation overflow"))?;
            CacheStorage::F16 {
                k: DeviceBuffer::zeroed(gpu.stream(), n)?,
                v: DeviceBuffer::zeroed(gpu.stream(), n)?,
            }
        };
        Ok(Self {
            storage,
            capacity: binding.capacity,
            kv: binding.kv,
        })
    }

    /// Underlying physical buffer storage.
    #[must_use]
    pub fn storage(&self) -> &CacheStorage {
        &self.storage
    }

    /// Mutable reference to the underlying physical buffer storage.
    #[must_use]
    pub fn storage_mut(&mut self) -> &mut CacheStorage {
        &mut self.storage
    }

    /// Effective `(K, V)` format held by this layer's cache.
    #[must_use]
    pub fn kv_format(&self) -> KvPair {
        match &self.storage {
            CacheStorage::F16 { .. } => KvPair::F16,
            CacheStorage::Quant { fmt, .. } => *fmt,
        }
    }

    /// Raw FP16 K plane (refused by name on a quantized cache).
    pub fn k_f16(&self) -> Result<&DeviceBuffer<u16>, GpuError> {
        match &self.storage {
            CacheStorage::F16 { k, .. } => Ok(k),
            CacheStorage::Quant { fmt, .. } => Err(GpuError::shape(
                WHAT,
                format!("requested f16 K plane on quantized cache ({fmt})"),
            )),
        }
    }

    /// Raw FP16 V plane (refused by name on a quantized cache).
    pub fn v_f16(&self) -> Result<&DeviceBuffer<u16>, GpuError> {
        match &self.storage {
            CacheStorage::F16 { v, .. } => Ok(v),
            CacheStorage::Quant { fmt, .. } => Err(GpuError::shape(
                WHAT,
                format!("requested f16 V plane on quantized cache ({fmt})"),
            )),
        }
    }

    /// Zero every device buffer owned by this cache on `stream`.
    pub fn zero_raw(&mut self, stream: &cuda_core::CudaStream) -> Result<(), GpuError> {
        match &mut self.storage {
            CacheStorage::F16 { k, v } => {
                k.zero_raw(stream)?;
                v.zero_raw(stream)?;
            }
            CacheStorage::Quant {
                k_codes,
                v_codes,
                scales,
                ..
            } => {
                k_codes.zero_raw(stream)?;
                v_codes.zero_raw(stream)?;
                scales.zero_raw(stream)?;
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        match &self.storage {
            CacheStorage::F16 { k, v } => k.num_bytes() + v.num_bytes(),
            CacheStorage::Quant {
                k_codes,
                v_codes,
                scales,
                ..
            } => k_codes.num_bytes() + v_codes.num_bytes() + scales.num_bytes(),
        }
    }
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    #[must_use]
    pub fn kv_heads(&self) -> usize {
        self.kv
    }
}

/// Loaded launch modules. Their module handles allocate no device scratch.
pub struct Kernels {
    gemm: GemmKernels,
    g32: Gemm32Kernels,
    qk: QkRmsKernels,
    rope: RopeNeoxKernels,
    flash: H128SwaKernels,
    ring: attention_h128_ring::Kernels,
    prefill: H128PrefillKernels,
    quant: KvQuantH128Kernels,
    out_gate: OutGateKernels,
    /// The gemv the projections of up to [`BY_NAME_COLS`] rows run on ([`Scratch`]'s narrow arm),
    /// with the token-major copy of a row-major type's columns.
    by: ByNameKernels,
}

impl Kernels {
    pub fn load(gpu: &Gpu) -> Result<Self, GpuError> {
        Ok(Self {
            gemm: GemmKernels::load(gpu.context())?,
            g32: Gemm32Kernels::load(gpu.context())?,
            qk: QkRmsKernels::load(gpu.context())?,
            rope: RopeNeoxKernels::load(gpu.context())?,
            flash: H128SwaKernels::load(gpu.context())?,
            ring: attention_h128_ring::Kernels::load(gpu.context())?,
            prefill: H128PrefillKernels::load(gpu.context())?,
            quant: KvQuantH128Kernels::load(gpu.context())?,
            out_gate: OutGateKernels::load(gpu.context())?,
            by: ByNameKernels::load(gpu)?,
        })
    }
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.by.device_bytes()
    }

    /// Head RMS and append, with independent rotation and physical capacity: NoPE or whole-head
    /// NeoX ([`Kernels::enqueue_append_turn`] with [`Turn::None`] or [`Turn::Neox`]).
    /// # Safety
    /// Valid absolute positions are distinct modulo `rows`.
    pub unsafe fn enqueue_append(
        &self,
        stream: &cuda_core::CudaStream,
        args: NeoxArgs<'_>,
        rows: usize,
        rotate: bool,
    ) -> Result<(), GpuError> {
        let turn = if rotate { Turn::Neox } else { Turn::None };
        // SAFETY: this method's contract is the callee's.
        unsafe { self.enqueue_append_turn(stream, args, rows, turn) }
    }

    /// Head RMS, the turn `turn` and the append into `rows` rows a key head: a ring when `rows <
    /// args.ctx`, the plane at `rows == args.ctx`. The NORM-pair turn has one entry for both (the
    /// ring's, with `rows == ctx`); NoPE and NeoX keep their plane entries.
    /// # Safety
    /// Valid absolute positions are distinct modulo `rows`.
    pub unsafe fn enqueue_append_turn(
        &self,
        stream: &cuda_core::CudaStream,
        args: NeoxArgs<'_>,
        rows: usize,
        turn: Turn,
    ) -> Result<(), GpuError> {
        if rows != args.ctx || turn == Turn::NormPair {
            // SAFETY: this method's caller guarantees distinct physical rows.
            return unsafe { self.ring.append(stream, args, rows, turn) };
        }
        if turn == Turn::Neox {
            // SAFETY: distinct modulo the full plane means distinct plane positions.
            unsafe { self.rope.enqueue_head_norm_neox_append(stream, args) }
        } else {
            let NeoxArgs {
                q,
                k,
                v,
                gq,
                gk,
                pos,
                eps,
                n_head,
                n_kv,
                ctx,
                m,
                fault,
                cache_k,
                cache_v,
                ..
            } = args;
            self.qk.enqueue(
                stream,
                QkRmsArgs {
                    q,
                    k,
                    v,
                    gq,
                    gk,
                    pos,
                    eps,
                    n_head,
                    n_kv,
                    ctx,
                    m,
                    fault,
                    cache_k,
                    cache_v,
                },
            )
        }
    }

    /// The attention of `args.m` rows over a store of `rows` rows a key head, a row at a time: the segments of a row's window
    /// and their merge.
    pub fn enqueue_attention(
        &self,
        stream: &cuda_core::CudaStream,
        args: H128SwaArgs<'_>,
        heads: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        if rows == args.ctx {
            self.flash.enqueue(stream, args, heads)
        } else {
            self.ring.attention(stream, args, heads, rows)
        }
    }

    /// [`Kernels::enqueue_attention`] on the tensor-core walk, which stages a key once for 64 query rows and writes no partial
    /// segment, for a walk of [`PREFILL_ROWS`] rows or more of a layer that has it ([`Binding::serves_tiles`]). The two differ by the walk's f16 rounding of the query rows
    /// and the weights.
    fn enqueue_tiles(
        &self,
        stream: &cuda_core::CudaStream,
        args: H128SwaArgs<'_>,
        heads: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        self.prefill.enqueue(
            stream,
            H128PrefillArgs {
                q: args.q,
                kc: args.kc,
                vc: args.vc,
                n_keys: args.n_keys,
                scale: args.scale,
                n_head: heads,
                n_kv: args.n_kv,
                ctx: args.ctx,
                rows,
                window: args.window,
                t: args.m,
                fault: args.fault,
                y: args.y,
            },
        )
    }
}

/// Reused step/prompt storage. No allocation occurs during enqueue.
pub struct Scratch {
    rows: usize,
    /// The rows of the next walk stage whose normed columns `input` already holds ([`Binding::joined_input`]); 0 where the
    /// layer norms and quantizes its own.
    staged: usize,
    /// The rows the partial segments hold ([`Scratch::new_prompt`]): `rows` but for a prompt pass built of fewer.
    part_rows: usize,
    hidden: usize,
    heads: usize,
    kv: usize,
    xn: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    attended: DeviceBuffer<f32>,
    /// The gate projection's rows and the attended rows gated by them: held when a binding of the
    /// scratch's layers has an output gate ([`Binding::has_gate`]).
    gate: Option<DeviceBuffer<f32>>,
    gated: Option<DeviceBuffer<f32>>,
    delta: DeviceBuffer<f32>,
    part_v: DeviceBuffer<f32>,
    part_ms: DeviceBuffer<f32>,
    input: WideActs,
    output: WideActs,
    route: GemmRoute,
    /// The rows the dense route was last written for ([`Binding::enqueue_qkv`]); 0 before.
    routed: usize,
    /// The narrow arm: the q8_1 columns the gemv reads, held by a scratch whose layers have a projection with a gemv, of
    /// one column by [`Scratch::new`]'s and of up to [`BY_NAME_COLS`] by [`Scratch::new_columns`]'s ([`Scratch::set_narrow`]).
    narrow: Option<Narrow>,
    /// [`Scratch::set_narrow`]'s switch.
    narrow_off: bool,
    /// [`Scratch::set_served`]'s switch.
    served: bool,
    /// [`Scratch::set_beside`]'s switch.
    beside: bool,
    /// [`Scratch::set_tiles`]'s switch.
    tiles: bool,
    /// The projection launches enqueued since [`Scratch::take_arm_sites`], by arm.
    arms: ArmSites,
    /// The low-bit projections' NVFP4 twin ([`Scratch::new_prompt_twin`]).
    twin: ProjTwin,
}

/// The NVFP4 twin of a scratch's low-bit projections, none where the scratch was not made with one, and
/// [`Scratch::set_twin`]'s switch.
#[derive(Default)]
struct ProjTwin {
    twin: Option<Nvfp4Twin>,
    off: bool,
}

impl ProjTwin {
    /// The twin the projections of a walk of `m` rows read.
    fn on(&self, m: usize) -> Option<&Nvfp4Twin> {
        self.twin.as_ref().filter(|_| !self.off && m >= TWIN_ROWS)
    }

    /// Write projection `name`'s planes for a walk of `m` rows that reads them; nothing for a projection the
    /// twin does not hold.
    fn write(&mut self, gpu: &Gpu, w: &Weights, name: &str, m: usize) -> Result<(), GpuError> {
        match self.twin.as_mut() {
            Some(t) if !self.off && m >= TWIN_ROWS => t.write_held(gpu, w, name),
            _ => Ok(()),
        }
    }
}

/// The projection launches a scratch enqueued, by arm: counted when enqueued, so the launches of an eager walk (a captured
/// graph replays them without enqueueing).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArmSites {
    /// Projections that ran the gemv (one launch a column count), the four of a quad launch among them.
    pub gemv: u64,
    /// Projections that ran the wide arm.
    pub wide: u64,
    /// Quad launches (`nvfp4_gemv1_quad` at one column, `nvfp4_gemv_mma_quad` at more): a layer's q, output gate, k
    /// and v read as one launch (each counted in `gemv` too).
    pub quad: u64,
    /// Launches that ran a layer's Q8_0 k and v at one column as one (`site::resident_gemv_pair_on`; each counted in
    /// `gemv` too).
    pub pair: u64,
    /// Projections that ran the served W4A16 arm ([`Scratch::set_served`]): a layer's q, output gate, k and v as one
    /// launch and its O projection as another.
    pub w4a16: u64,
    /// Launches of the served arm that ran a layer's Q8_0 k and v beside its q (`site::a16_with_kv_on`; the three are
    /// counted in `w4a16` too).
    pub beside: u64,
    /// Attention launches of the tensor-core walk ([`Kernels::enqueue_tiles`]), one a unit and layer.
    pub tiles: u64,
    /// Projections of `wide` that ran the native FP4 product ([`Scratch::set_wide_fp4`]).
    pub fp4: u64,
}

/// The q8_1 columns of the narrow arm, the form of `m` columns at index `m - 1` for `m` up to the scratch's rows and
/// [`BY_NAME_COLS`]: the normed rows (`hidden` values) every q, k, v and gate gemv reads, and the O projection's input
/// (`heads · HEAD` values); and a row-major gemv's columns before their token-major copy, the widest projection's rows
/// at the most columns (one value at one column, where no copy runs).
struct Narrow {
    input: Vec<Q8Act>,
    output: Vec<Q8Act>,
    stage: DeviceBuffer<f32>,
}

impl Narrow {
    /// The forms and staging of `cols` columns (1..=[`BY_NAME_COLS`]) of `hidden`-value inputs and `query`-value O
    /// inputs, the widest projection `widest` rows. Load-time only.
    fn new(
        stream: &cuda_core::CudaStream,
        cols: usize,
        (hidden, query, widest): (usize, usize, usize),
    ) -> Result<Narrow, GpuError> {
        let forms = |k: usize| -> Result<Vec<Q8Act>, GpuError> {
            (1..=cols)
                .map(|m| {
                    if m == 1 {
                        Q8Act::with_k(stream, 1, k)
                    } else {
                        Q8Act::with_slots(stream, m, k)
                    }
                })
                .collect()
        };
        Ok(Narrow {
            input: forms(hidden)?,
            output: forms(query)?,
            stage: DeviceBuffer::zeroed(stream, if cols > 1 { widest * cols } else { 1 })?,
        })
    }

    /// The columns the arm holds.
    fn cols(&self) -> usize {
        self.input.len()
    }

    fn bytes(&self) -> usize {
        self.input
            .iter()
            .chain(&self.output)
            .map(Q8Act::device_bytes)
            .sum::<usize>()
            + self.stage.num_bytes()
    }
}

/// The widths, forms and buffers a scratch of `bindings` holds ([`Scratch::new`],
/// [`Scratch::planned_bytes`]).
struct Layout {
    hidden: usize,
    heads: usize,
    kv: usize,
    segs: usize,
    input: WideForms,
    output: WideForms,
    gate: bool,
    /// The most rows the gemv arm serves, 0 where the scratch holds none ([`Scratch::set_narrow`]): the one place the
    /// arm's precondition is decided, for the allocation and for the plan's count.
    narrow: usize,
}

/// How many rows of walk a scratch's gemv arm serves: what a scratch's caller asks for, and what its plan counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    /// The step's: a scratch of one row holds the arm for its one-row walk, a scratch of more rows none. The plans of the
    /// families that build their scratches this way count no arm term of a scratch of more than one row.
    Step,
    /// Up to the scratch's rows or [`BY_NAME_COLS`], whichever is fewer ([`Scratch::new_columns`]).
    Columns,
}

fn layout(bindings: &[Binding], rows: usize, (arm, twin): (Arm, bool)) -> Result<Layout, GpuError> {
    let first = bindings
        .first()
        .ok_or_else(|| GpuError::shape(WHAT, "at least one binding required"))?;
    if !(1..=GEMM_MAX_SLOTS).contains(&rows)
        || bindings
            .iter()
            .any(|b| b.hidden != first.hidden || b.heads != first.heads || b.kv != first.kv)
    {
        return Err(GpuError::shape(
            WHAT,
            format!("scratch needs 1..={GEMM_MAX_SLOTS} rows and equal layer widths"),
        ));
    }
    let mut input = WideForms::NONE;
    let mut output = WideForms::NONE;
    let mut segs = 1;
    for b in bindings {
        input = input.union(WideActs::wants_of(&[b.q.ty, b.k.ty, b.v.ty]));
        if let Some(g) = &b.gate {
            input = input.union(WideActs::wants(g.ty));
        }
        output = output.union(WideActs::wants(b.o.ty));
        if twin && b.has_twin() {
            let nvfp4 = WideActs::wants(SiteTy::Nvfp4);
            input = input.union(nvfp4);
            if Nvfp4Twin::takes(b.o.ty) {
                output = output.union(nvfp4);
            }
        }
        segs = segs.max(window_segments(b.window));
    }
    // The f32 source buffers are already owned above; no duplicate form is needed.
    let (input, output) = (input.without_f32(), output.without_f32());
    // The native FP4 columns an NVFP4 projection's product reads on the tensor cores ([`Scratch::set_wide_fp4`]): held
    // beside the q8 blocks of 32 by a prompt pass's scratch ([`Scratch::new_columns`]) whose layers have such a projection,
    // on a build with the product. A scratch of [`Scratch::new`] holds none, as its families' plans count none.
    let native = |f: WideForms| WideForms {
        fp4: f.fp4 && f.q32 && arm == Arm::Columns && crate::NATIVE_FP4,
        ..f.without_native()
    };
    let (input, output) = (native(input), native(output));
    // The gemv arm's precondition: a layer that holds one ([`Binding::has_gemv`]), and widths of whole q8_1 super-blocks (a
    // `Q8Act` column takes no other). A scratch that fails one runs the wide arm at every projection, whatever `set_narrow`
    // says, and `Scratch::narrow_held` reads which; one that meets it holds the columns `arm` names.
    let narrow = if first.hidden.is_multiple_of(Q8ACT_SB)
        && (first.heads * HEAD).is_multiple_of(Q8ACT_SB)
        && bindings.iter().any(Binding::has_gemv)
    {
        match arm {
            Arm::Step => usize::from(rows == 1),
            Arm::Columns => rows.min(BY_NAME_COLS),
        }
    } else {
        0
    };
    Ok(Layout {
        hidden: first.hidden,
        heads: first.heads,
        kv: first.kv,
        segs,
        input,
        output,
        gate: bindings.iter().any(Binding::has_gate),
        narrow,
    })
}

impl Scratch {
    /// A scratch of `rows` rows whose gemv arm serves the step's one-row walk: held by a scratch of one row, by none of more
    /// ([`Scratch::narrow_held`]), whose walks all run the wide arm. A plan of such a scratch counts no arm term past one
    /// row ([`Scratch::planned_bytes`]).
    pub fn new(gpu: &Gpu, bindings: &[Binding], rows: usize) -> Result<Self, GpuError> {
        Self::build(gpu, bindings, (rows, rows), (Arm::Step, false))
    }

    /// A scratch of `rows` rows whose gemv arm serves walks of up to `rows` or [`BY_NAME_COLS`] rows, whichever is fewer
    /// ([`Scratch::narrow_cols`]): a verify pass's walk of two to eight rows reads each weight once on the gemv. The
    /// arm's forms and staging are bytes a plan counts by [`Scratch::planned_bytes_columns`]. It is a prompt pass's: on a
    /// build with the native FP4 product it holds the FP4 columns beside the q8 blocks of 32, so its NVFP4 projections of
    /// longer walks can run on the tensor cores (W4A4, as the dense block's wide arm; [`Scratch::set_wide_fp4`]).
    pub fn new_columns(gpu: &Gpu, bindings: &[Binding], rows: usize) -> Result<Self, GpuError> {
        Self::build(gpu, bindings, (rows, rows), (Arm::Columns, false))
    }

    /// [`Scratch::new_columns`] whose partial segments hold `part_rows` rows (1 to `rows`): a row-at-a-time attention of more
    /// rows runs that many a launch, each row's result the same bit for bit, and the tensor-core walk writes none. The
    /// partials are the scratch's largest term where a layer attends without a window (80 segments a head).
    pub fn new_prompt(
        gpu: &Gpu,
        bindings: &[Binding],
        (rows, part_rows): (usize, usize),
    ) -> Result<Self, GpuError> {
        if part_rows == 0 || part_rows > rows {
            return Err(GpuError::shape(
                WHAT,
                format!("partial segments of {part_rows} rows in a scratch of {rows}"),
            ));
        }
        Self::build(gpu, bindings, (rows, part_rows), (Arm::Columns, false))
    }

    /// [`Scratch::new_prompt`] with an NVFP4 twin of the low-bit projections ([`Nvfp4Twin::takes`]): in a walk
    /// of [`TWIN_ROWS`] rows or more each is re-encoded before its product, which reads the twin on the FP4
    /// columns ([`Scratch::set_wide_fp4`]); a shorter walk, and one after [`Scratch::set_twin`]`(false)`, reads the
    /// file's bytes. The twin's bytes are beside [`Scratch::planned_bytes_columns`]'s count
    /// ([`Scratch::twin_bytes`]). Refused by name where no projection has a twin.
    pub fn new_prompt_twin(
        gpu: &Gpu,
        w: &Weights,
        bindings: &[Binding],
        (rows, part_rows): (usize, usize),
    ) -> Result<Self, GpuError> {
        let mut slots = vec![Vec::new(); 4];
        for (slot, p) in bindings.iter().flat_map(Binding::twins) {
            slots[slot].push(p.name.as_str());
        }
        let twin = Nvfp4Twin::new(gpu, w, &slots)?;
        let mut s = Self::build(gpu, bindings, (rows, part_rows), (Arm::Columns, true))?;
        s.twin.twin = Some(twin);
        Ok(s)
    }

    /// Whether the low-bit projections of a long walk read their NVFP4 twin, where the scratch holds one, and
    /// their rows as FP4 ones, where it does that ([`Scratch::read_as_fp4`]): on as it is made.
    pub fn set_twin(&mut self, on: bool) {
        self.twin.off = !on;
        for q in [&mut self.input, &mut self.output]
            .into_iter()
            .filter_map(|a| a.q128.as_mut())
        {
            q.set_fp4(on);
        }
    }

    /// The low-bit projections of a long walk read the file's values over rows rounded to FP4
    /// ([`WideActs::read_as_fp4`]). Load-time only.
    pub fn read_as_fp4(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        self.input.read_as_fp4(gpu)?;
        self.output.read_as_fp4(gpu)
    }

    /// Device bytes of the NVFP4 twin, 0 where the scratch holds none.
    #[must_use]
    pub fn twin_bytes(&self) -> usize {
        self.twin.twin.as_ref().map_or(0, Nvfp4Twin::bytes)
    }

    fn build(
        gpu: &Gpu,
        bindings: &[Binding],
        (rows, part_rows): (usize, usize),
        (arm, twin): (Arm, bool),
    ) -> Result<Self, GpuError> {
        let Layout {
            hidden,
            heads,
            kv,
            segs,
            input,
            output,
            gate,
            narrow,
        } = layout(bindings, rows, (arm, twin))?;
        let _ = Self::planned(bindings, (rows, part_rows), arm)?;
        let stream = gpu.stream();
        let wide = |n: bool| -> Result<Option<DeviceBuffer<f32>>, GpuError> {
            Ok(if n {
                Some(DeviceBuffer::zeroed(stream, rows * heads * HEAD)?)
            } else {
                None
            })
        };
        let mut scratch = Self {
            rows,
            part_rows,
            staged: 0,
            hidden,
            heads,
            kv,
            xn: DeviceBuffer::zeroed(stream, rows * hidden)?,
            q: DeviceBuffer::zeroed(stream, rows * heads * HEAD)?,
            k: DeviceBuffer::zeroed(stream, rows * kv * HEAD)?,
            v: DeviceBuffer::zeroed(stream, rows * kv * HEAD)?,
            attended: DeviceBuffer::zeroed(stream, rows * heads * HEAD)?,
            gate: wide(gate)?,
            gated: wide(gate)?,
            delta: DeviceBuffer::zeroed(stream, rows * hidden)?,
            part_v: DeviceBuffer::zeroed(stream, part_rows * heads * segs * HEAD)?,
            part_ms: DeviceBuffer::zeroed(stream, part_rows * heads * segs * 2)?,
            input: WideActs::new(stream, input, rows, hidden)?,
            output: WideActs::new(stream, output, rows, heads * HEAD)?,
            route: GemmRoute::new(stream, rows, 1)?,
            routed: 0,
            narrow: if narrow > 0 {
                let widest = hidden.max(heads * HEAD).max(kv * HEAD);
                Some(Narrow::new(stream, narrow, (hidden, heads * HEAD, widest))?)
            } else {
                None
            },
            narrow_off: false,
            served: false,
            beside: bloomery_levers::kv_beside()
                .map_err(|e| GpuError::plan(WHAT, e.to_string()))?,
            tiles: false,
            arms: ArmSites::default(),
            twin: ProjTwin::default(),
        };
        scratch.set_wide_fp4(false);
        Ok(scratch)
    }

    /// Whether the projections of a walk of up to [`Scratch::narrow_cols`] rows run the gemv: on by default where a layer
    /// has a projection with one ([`Projection::has_gemv`]), off after `set_narrow(false)`. A walk of more rows runs the
    /// wide arm. Each gemv column is the one-row walk's launch on that row bit for bit, so a walk of up to eight rows is that
    /// many one-row steps; the wide arm reads the q8 blocks of 32 an NVFP4 site's GEMM quantizes and the gemv the q8_1
    /// blocks of 128, so a walk of the other arm differs by the activation's rounding (a gate holds the two within a band,
    /// and the rows of a pass to the wide arm's steps bit for bit).
    pub fn set_narrow(&mut self, on: bool) {
        self.narrow_off = !on;
    }

    /// Whether the scratch holds the gemv arm at all ([`layout`]'s precondition): `false` for a scratch of layers with
    /// no projection that has a gemv over q8_1 columns ([`Binding::has_gemv`]), or of a width that is no whole number of q8_1 super-blocks, which runs the wide arm
    /// at every projection whatever [`Scratch::set_narrow`] says. A scratch that holds it runs the gemv for walks of up
    /// to [`Scratch::narrow_cols`] rows.
    #[must_use]
    pub fn narrow_held(&self) -> bool {
        self.narrow.is_some()
    }

    /// The most rows a walk takes the gemv arm at: one for [`Scratch::new`]'s scratch of one row, the scratch's rows or
    /// [`BY_NAME_COLS`], whichever is fewer, for [`Scratch::new_columns`]'s; 0 where the scratch holds no arm
    /// ([`Scratch::narrow_held`]).
    #[must_use]
    pub fn narrow_cols(&self) -> usize {
        self.narrow.as_ref().map_or(0, Narrow::cols)
    }

    /// The projection launches enqueued since the last call, by arm, and zero them: a walk that is all gemv holds `wide == 0`,
    /// one that is all wide `gemv == 0`; either arm's missing site shows as a count the other arm holds.
    pub fn take_arm_sites(&mut self) -> ArmSites {
        std::mem::take(&mut self.arms)
    }

    /// Whether a walk of `m` rows takes the narrow arm.
    fn narrow_takes(&self, m: usize) -> bool {
        !self.narrow_off && m <= self.narrow_cols()
    }

    /// The most rows the served W4A16 arm takes: the columns its staging holds as BF16 pairs, two of them in the words
    /// of one f32 column of the gemv's, up to a launch's [`A16_COLS`](crate::raw_a16::A16_COLS); 0 for a scratch of one
    /// column or of no arm.
    fn served_cols(&self) -> usize {
        match self.narrow_cols() {
            0 | 1 => 0,
            cols => (2 * cols).min(crate::raw_a16::A16_COLS),
        }
    }

    /// Whether a walk of `m` rows, more than the gemv's columns and no more than the served arm's, runs `b`'s projections
    /// on the gemv as launches of its columns in turn: with the served arm off, at a layer whose every projection has one.
    /// Each row is then the one-row walk's bit for bit, as within the columns.
    fn gemv_in_turn(&self, b: &Binding, m: usize) -> bool {
        let cols = self.narrow_cols();
        !self.served
            && !self.narrow_off
            && m > cols
            && m <= self.served_cols()
            && (b.gate.iter())
                .chain([&b.q, &b.k, &b.v, &b.o])
                .all(|p| p.has_gemv(cols))
    }

    /// Whether the projections of a walk of 2 rows to twice [`Scratch::narrow_cols`] (sixteen at most), at a layer whose
    /// q, output gate, k, v and O each have a BF16 entry (`site::a16_fits`), run the served W4A16 arm instead of the gemv or the wide arm: each weight read once,
    /// its values in BF16 met with the rows' BF16 values on the tensor cores, the q, gate, k and v in one launch where
    /// they are of one type (`site::w4a16_fits`).
    /// Off by default: the gemv's columns are each the one-row walk's bit for bit, the twin a gate holds a verify's rows
    /// to; on, a verify's rows are the gemv's within the BF16 rounding of the normed rows and of the O projection's
    /// input. One-row walks and walks of more rows take their own arms either way.
    pub fn set_served(&mut self, on: bool) {
        self.served = on;
    }

    /// Whether a served walk runs a layer's Q8_0 k and v in its low-bit q's launch ([`site::a16_with_kv_on`]) or in
    /// launches of their own, the same bits either way: `BLOOMERY_KV_BESIDE`'s word unless set here.
    pub fn set_beside(&mut self, on: bool) {
        self.beside = on;
    }

    /// Whether a walk of at least [`PREFILL_ROWS`] rows attends on the tensor cores where the layer admits it
    /// ([`Kernels::enqueue_tiles`], [`Binding::serves_tiles`]) instead of a row at a time. Off by default: the
    /// row-at-a-time walk's rows are the one-row walk's bit for bit. Its own switch, whatever the projections run
    /// ([`Scratch::set_served`], [`Scratch::set_wide_fp4`]): a gate reads this walk's rounding alone, over exact ones.
    pub fn set_tiles(&mut self, on: bool) {
        self.tiles = on;
    }

    /// Whether the NVFP4 projections of the wide arm read their rows as native FP4 columns, on the block-scaled tensor
    /// cores (W4A4: E2M1 codes, one UE4M3 scale a 16 values, the dense block's wide product), instead of the q8 blocks of 32
    /// on the integer product (W4A8). Off by default: the integer product's row is the one-row wide walk's bit for bit, the
    /// twin a gate holds a pass to. A scratch that holds no FP4 columns ([`Scratch::holds_wide_fp4`]) runs the same either
    /// way: a caller asked for them by name refuses there.
    pub fn set_wide_fp4(&mut self, on: bool) {
        for acts in [&mut self.input, &mut self.output] {
            if let Some(q) = acts.q32.as_mut() {
                q.set_native(on);
            }
        }
    }

    /// Forget columns a launch staged for a layer that never ran ([`Binding::joined_input`]): a walk calls it before its
    /// first layer.
    pub fn clear_joined(&mut self) {
        self.staged = 0;
    }

    /// Whether the scratch holds the native FP4 columns [`Scratch::set_wide_fp4`] turns on, on or off now: a
    /// [`Scratch::new_columns`] over a layer with an NVFP4 projection, on a build with the native FP4 product.
    #[must_use]
    pub fn holds_wide_fp4(&self) -> bool {
        [&self.input, &self.output]
            .into_iter()
            .any(|acts| acts.q32.as_ref().is_some_and(|q| q.holds_native()))
    }

    /// Whether a walk of `m` rows takes the served W4A16 arm at `b`'s projections ([`Scratch::set_served`]).
    fn w4a16_takes(&self, b: &Binding, m: usize) -> bool {
        let Some(g) = b.gate.as_ref() else {
            return false;
        };
        self.served
            && !self.narrow_off
            && (2..=self.served_cols()).contains(&m)
            && [&b.q, g, &b.k, &b.v, &b.o]
                .into_iter()
                .all(|p| site::a16_fits(p.ty, p.k))
    }

    /// The normed input rows, `rows` of `hidden` f32, row-major: [`Binding::enqueue_norm`]
    /// writes them and [`Binding::enqueue_qkv`] reads them. Writable, so a caller that holds the
    /// normed rows already (a gate's dumped input) starts at stage 2.
    pub fn normed_mut(&mut self) -> &mut DeviceBuffer<f32> {
        &mut self.xn
    }
    /// The query rows: token-major, `heads` heads of [`HEAD`] values a token. After
    /// [`Binding::enqueue_qkv`] the projection; after [`Binding::enqueue_attend`] normed and
    /// turned.
    #[must_use]
    pub fn q(&self) -> &DeviceBuffer<f32> {
        &self.q
    }
    /// The key rows, `kv` heads a token, as [`Scratch::q`].
    #[must_use]
    pub fn k(&self) -> &DeviceBuffer<f32> {
        &self.k
    }
    /// The value rows, `kv` heads a token, [`Binding::enqueue_qkv`]'s projection.
    #[must_use]
    pub fn v(&self) -> &DeviceBuffer<f32> {
        &self.v
    }
    /// The attention's output rows, `heads` heads of [`HEAD`] values a token
    /// ([`Binding::enqueue_attend`]).
    #[must_use]
    pub fn attended(&self) -> &DeviceBuffer<f32> {
        &self.attended
    }
    /// The gate projection's rows, `heads` heads of [`HEAD`] values a token
    /// ([`Binding::enqueue_qkv`]): `None` when no layer of the scratch has an output gate.
    #[must_use]
    pub fn gate(&self) -> Option<&DeviceBuffer<f32>> {
        self.gate.as_ref()
    }
    /// The attended rows gated by [`Scratch::gate`], as [`Scratch::attended`]'s shape: what a
    /// gated layer's O projection reads ([`Binding::enqueue_out`]); `None` as [`Scratch::gate`].
    #[must_use]
    pub fn gated(&self) -> Option<&DeviceBuffer<f32>> {
        self.gated.as_ref()
    }
    /// The O projection's rows, `hidden` f32 a token ([`Binding::enqueue_out`]).
    #[must_use]
    pub fn delta(&self) -> &DeviceBuffer<f32> {
        &self.delta
    }
    /// Writable BF16 stage for fused `gated_join_rms_bf16` feeding the next
    /// layer's W4A16 QKV quad launch (`None` when no narrow arm is held).
    pub fn w4a16_stage_mut(&mut self) -> Option<&mut DeviceBuffer<f32>> {
        self.narrow.as_mut().map(|n| &mut n.stage)
    }
    /// Exact device allocation of [`Scratch::new`]'s scratch, including typed activation forms and the dense route table.
    pub fn planned_bytes(bindings: &[Binding], rows: usize) -> Result<usize, GpuError> {
        Self::planned(bindings, (rows, rows), Arm::Step)
    }

    /// Exact device allocation of [`Scratch::new_columns`]'s scratch: [`Scratch::planned_bytes`] and the gemv arm's forms
    /// and staging at `rows` or [`BY_NAME_COLS`] columns.
    pub fn planned_bytes_columns(bindings: &[Binding], rows: usize) -> Result<usize, GpuError> {
        Self::planned(bindings, (rows, rows), Arm::Columns)
    }

    fn planned(
        bindings: &[Binding],
        (rows, part_rows): (usize, usize),
        arm: Arm,
    ) -> Result<usize, GpuError> {
        let Layout {
            hidden,
            heads,
            kv,
            segs,
            input,
            output,
            gate,
            narrow,
        } = layout(bindings, rows, (arm, false))?;
        let shape = Head128Scratch {
            hidden: hidden as u64,
            query: (heads * HEAD) as u64,
            key_value: (kv * HEAD) as u64,
            heads: heads as u64,
            segments: segs as u64,
            input: Forms {
                q128: input.q128,
                q32: input.q32,
                fp4: input.fp4,
            },
            output: Forms {
                q128: output.q128,
                q32: output.q32,
                fp4: output.fp4,
            },
            gate,
        };
        shape
            .bytes_parts(rows as u64, part_rows as u64)
            .and_then(|n| n.checked_add(shape.narrow_bytes(narrow as u64)?))
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| GpuError::shape(WHAT, "scratch allocation overflow"))
    }
    #[must_use]
    pub fn bytes(&self) -> usize {
        [
            &self.xn,
            &self.q,
            &self.k,
            &self.v,
            &self.attended,
            &self.delta,
            &self.part_v,
            &self.part_ms,
        ]
        .iter()
        .map(|b| b.num_bytes())
        .sum::<usize>()
            + [&self.gate, &self.gated]
                .iter()
                .filter_map(|b| b.as_ref())
                .map(|b| b.num_bytes())
                .sum::<usize>()
            + self.input.bytes()
            + self.output.bytes()
            + self.narrow.as_ref().map_or(0, Narrow::bytes)
            + self.route.bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use model::arch::models::Rope;

    const BASE: f32 = 1_000_000.0;

    /// Sequences' rows cut a pass in order: a gap, an overlap, an empty range, another order and a
    /// pass longer or shorter than they cover are each refused.
    #[test]
    fn sequences_rows_cut_the_pass_in_order() {
        let holds = |rows: &[Range<usize>], m| cuts(rows, m);
        assert!(holds(std::slice::from_ref(&(0..1)), 1));
        assert!(holds(&[0..3, 3..4, 4..8], 8));
        assert!(!holds(&[0..3, 4..8], 8));
        assert!(!holds(&[0..3, 2..8], 8));
        assert!(!holds(&[0..3, 3..3, 3..8], 8));
        assert!(!holds(&[3..8, 0..3], 8));
        assert!(!holds(&[0..3, 3..8], 9));
        assert!(!holds(&[0..3, 3..8], 7));
        assert!(!holds(&[], 1));
    }

    fn neox(factors: bool) -> Rope {
        Rope {
            mode: RopeMode::Neox,
            dims: 128,
            base: BASE,
            yarn: None,
            factors,
        }
    }

    /// A layer of 16 query heads over 4 key heads of head 128: no sinks, no gate, q/k norms.
    fn layer(rope: Rope, window: Option<u32>) -> Gqa {
        Gqa {
            heads: 16,
            kv_heads: 4,
            head_dim: 128,
            value_dim: 128,
            rope,
            qk_norm: true,
            o_norm: false,
            out_gate: OutGate::None,
            select: None,
            window,
            sinks: false,
            value_scale: None,
        }
    }

    fn admitted(g: &Gqa) -> Result<Admitted, GpuError> {
        admit(3, g, 2048, 1e-5, 4096)
    }

    fn refusal(r: Result<Admitted, GpuError>) -> String {
        r.expect_err("a refusal").to_string()
    }

    /// A group of four runs, a sliding layer on the ring and a full layer on the plane, with
    /// no sinks.
    #[test]
    fn a_group_of_four_runs_sliding_and_full() {
        let sliding = admitted(&layer(neox(false), Some(256))).expect("sliding");
        assert_eq!((sliding.heads, sliding.kv, sliding.window), (16, 4, 256));
        assert_eq!(sliding.capacity, 768);
        assert!(sliding.turn == Turn::Neox && !sliding.sinks);
        let full = admitted(&layer(neox(true), None)).expect("full");
        assert_eq!((full.window, full.capacity), (0, 4096));
        assert!(full.turn == Turn::Neox && !full.sinks);
    }

    /// The group of eight with sinks keeps its admission, and the sinks are carried.
    #[test]
    fn a_group_of_eight_with_sinks_is_admitted() {
        let g = Gqa {
            heads: 32,
            kv_heads: 4,
            sinks: true,
            ..layer(neox(false), Some(512))
        };
        let a = admitted(&g).expect("eight");
        assert_eq!((a.heads, a.kv, a.sinks), (32, 4, true));
    }

    /// Sinks at a group of four are refused by name, with or without a window: the group of four
    /// folds none.
    #[test]
    fn a_group_of_four_with_sinks_is_refused() {
        for window in [Some(256), None] {
            let g = Gqa {
                sinks: true,
                ..layer(neox(false), window)
            };
            let e = refusal(admitted(&g));
            assert!(
                e.contains("layer 3")
                    && e.contains("a group of 4 query heads a key head folds no per-head sinks"),
                "{e}"
            );
        }
    }

    /// A group other than four, eight and sixteen is refused by name, whatever else holds.
    #[test]
    fn another_group_is_refused() {
        for (heads, kv) in [(20, 4), (24, 4), (16, 8), (4, 4), (16, 3)] {
            let g = Gqa {
                heads,
                kv_heads: kv,
                ..layer(neox(false), None)
            };
            assert!(
                refusal(admitted(&g)).contains("unsupported head128 layer 3"),
                "{heads}/{kv}"
            );
        }
    }

    /// Rope factors ride a whole-head NeoX layer; they do not make a NoPE layer one, and YaRN
    /// is still refused.
    #[test]
    fn rope_factors_need_the_neox_table() {
        assert!(admitted(&layer(neox(true), None)).is_ok());
        let nope = Rope {
            mode: RopeMode::None,
            dims: 0,
            base: 0.0,
            yarn: None,
            factors: false,
        };
        assert_eq!(admitted(&layer(nope, None)).expect("nope").turn, Turn::None);
        let nope_factors = Rope {
            factors: true,
            ..nope
        };
        assert!(
            refusal(admitted(&layer(nope_factors, None)))
                .contains("NoPE, or whole-head NeoX or NORM pairs")
        );
        let partial = Rope {
            dims: 64,
            ..neox(true)
        };
        assert!(
            refusal(admitted(&layer(partial, None)))
                .contains("NoPE, or whole-head NeoX or NORM pairs")
        );
    }

    /// A group of sixteen (32 query heads over 2 key heads, the Muse family's) runs sliding on the
    /// ring in either turn and full on the plane without one, with no sinks; the gate of its own
    /// projection is carried.
    #[test]
    fn a_group_of_sixteen_runs_sliding_and_full() {
        let glimmer = |rope: Rope, window: Option<u32>| Gqa {
            heads: 32,
            kv_heads: 2,
            out_gate: OutGate::Proj,
            ..layer(rope, window)
        };
        let norm = Rope {
            mode: RopeMode::NormTail,
            ..neox(false)
        };
        let nope = Rope {
            mode: RopeMode::None,
            dims: 0,
            base: 0.0,
            yarn: None,
            factors: false,
        };
        for (rope, turn) in [(neox(false), Turn::Neox), (norm, Turn::NormPair)] {
            let sliding = admitted(&glimmer(rope, Some(2048))).expect("sliding");
            assert_eq!((sliding.heads, sliding.kv, sliding.window), (32, 2, 2048));
            assert_eq!(sliding.capacity, 2560);
            assert!(sliding.turn == turn && !sliding.sinks && sliding.gate);
        }
        let full = admitted(&glimmer(nope, None)).expect("full");
        assert_eq!((full.window, full.capacity), (0, 4096));
        assert!(full.turn == Turn::None && !full.sinks && full.gate);
    }

    /// Sinks at a group of sixteen are refused by name, as at four: no entry folds them.
    #[test]
    fn a_group_of_sixteen_with_sinks_is_refused() {
        for window in [Some(2048), None] {
            let g = Gqa {
                heads: 32,
                kv_heads: 2,
                sinks: true,
                ..layer(neox(false), window)
            };
            let e = refusal(admitted(&g));
            assert!(
                e.contains("layer 3")
                    && e.contains("a group of 16 query heads a key head folds no per-head sinks"),
                "{e}"
            );
        }
    }

    /// An output gate that is a projection of the layer input of its own is admitted and carried;
    /// every other gate (packed into q's rows, one a head, a latent's) is refused by name, not run
    /// silently without it. A layer with none carries none.
    // PIN(2026-12-19): replaces `an_output_gate_is_refused_by_name`, which refused every gate.
    // Derivation: `OutGate::Proj` is the gate whose projection (`attn_gate`) the binding loads and
    // whose gating `enqueue_out` runs through the common `OutGateKernels`; the other three gates
    // have no launch here and stay refused by name.
    #[test]
    fn only_the_projection_output_gate_is_admitted() {
        let with = |gate: OutGate| Gqa {
            out_gate: gate,
            ..layer(neox(false), Some(256))
        };
        assert!(admitted(&with(OutGate::Proj)).expect("the projection").gate);
        assert!(!admitted(&with(OutGate::None)).expect("no gate").gate);
        for gate in [OutGate::ProjHead, OutGate::Packed, OutGate::QLatent] {
            let e = refusal(admitted(&with(gate)));
            assert!(
                e.contains(&format!("{gate:?}")) && e.contains("output-gate kernel"),
                "{e}"
            );
        }
    }

    /// A layer of Glimmer's shape (32 query heads over 2 key heads of 128, a window of 2,048 on
    /// the ring, an output gate of its own projection) over a file of the given `shapes`.
    fn glimmer_spec() -> LayerSpec {
        use model::arch::models::{Act, Ffn, Residual};
        LayerSpec {
            mixer: Mixer::Gqa(Gqa {
                heads: 32,
                kv_heads: 2,
                out_gate: OutGate::Proj,
                ..layer(neox(false), Some(2048))
            }),
            ffn: Ffn::Dense {
                ff: 64,
                act: Act::SwiGlu { limit: None },
            },
            residual: Residual::Plain,
            extras: Vec::new(),
        }
    }

    /// The `(name, tensor scale)` of Glimmer's attention projections of layer 0, with the
    /// `(rows, k)` each reads at a hidden width of `hidden`. The gate's scale puts its pre-sigmoid
    /// values within a few units.
    fn glimmer_projections(hidden: usize) -> [(String, f32, (usize, usize)); 5] {
        let (qw, kvw) = (32 * HEAD, 2 * HEAD);
        [
            (names::attn_q(0), 0.05, (qw, hidden)),
            (names::attn_k(0), 0.05, (kvw, hidden)),
            (names::attn_v(0), 0.05, (kvw, hidden)),
            (names::attn_gate(0), 0.12, (qw, hidden)),
            (names::attn_output(0), 0.05, (hidden, qw)),
        ]
    }

    /// NVFP4 q, k, v, gate and output projections at Glimmer's shapes are the binding's sites:
    /// the file's types are read off the header as `SiteTy::Nvfp4`, before any upload. Mutant:
    /// `SiteTy::Nvfp4` out of `SITES` (every projection is refused by name).
    #[test]
    fn nvfp4_projections_are_sites_of_the_binding() {
        use gguf::quant::GgmlType;
        use gguf::write::{Layout, TensorDecl};
        const HIDDEN: usize = 6656;
        let projections = glimmer_projections(HIDDEN);
        let decls = projections
            .iter()
            .map(|(name, _, (rows, k))| TensorDecl {
                name: name.clone(),
                dims: vec![*k as u64, *rows as u64],
                type_id: GgmlType::NVFP4.as_u32(),
                nbytes: (rows * k / 64 * 36) as u64,
            })
            .collect();
        let layout = Layout::new(&[], decls).expect("a layout");
        let split = Split::header_only("glimmer.gguf".into(), &layout).expect("a header");
        for (name, _, shape) in &projections {
            let ty = site::file_site(&split, WHAT, name, *shape, SITES)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(ty, SiteTy::Nvfp4, "{name}");
        }
    }

    /// Glimmer's layer on the card at its hidden width of 6,656 (32 heads over 2 key heads, NVFP4 q, k,
    /// v, gate and o): stage 2 writes the four projections of the normed rows, each within the
    /// activation's q8 rounding of the host's `x · W` over the dequantized rows (six standard
    /// deviations of the rounding noise `Σ_blocks d²/12 · Σ w²`, `d` the 128-block's `amax/127`,
    /// plus 6e-4 of `Σ|w·x|` for the scale's own rounding at half precision and the f32 sums), and
    /// stage 4 gates the attended rows by `sigmoid(gate)` (`Scratch::gated`, each value within the
    /// product's rounding of the host's) and projects the gated rows through the output. At the
    /// band's size a skipped gate (the output over `attended` alone) or a gate not through the
    /// sigmoid reads far outside it. The nine-row walk takes the wide arm, whose activations are the
    /// native FP4 columns on a build with that product, and is held to their rounding. Mutant:
    /// `enqueue_out` projecting the attended rows, not the gated ones.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_glimmer_layer_projects_gates_and_outputs_in_nvfp4() {
        use crate::test_gguf::{
            Rng, f32_tensor, nvfp4_host_rows, nvfp4_random_scales, nvfp4_tensors, write_file,
        };
        use gguf::Split;
        const HIDDEN: usize = 6656;
        const QW: usize = 32 * HEAD;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let mut rng = Rng(0x61d_1a77e5);
        let mut tensors = vec![
            f32_tensor(&names::attn_norm(0), &vec![1.0; HIDDEN]),
            f32_tensor(&names::attn_q_norm(0), &vec![1.0; HEAD]),
            f32_tensor(&names::attn_k_norm(0), &vec![1.0; HEAD]),
        ];
        let mut host = std::collections::HashMap::new();
        for (name, scale, (rows, k)) in glimmer_projections(HIDDEN) {
            let bytes = nvfp4_random_scales(rows, k, &mut rng, 0x30..0x38);
            host.insert(name.clone(), nvfp4_host_rows(&bytes, rows, k, scale));
            let stem = name.strip_suffix(".weight").expect("a weight's name");
            tensors.extend(nvfp4_tensors(stem, (rows, k), bytes, scale));
        }
        let path = write_file("h128-glimmer-layer", &tensors);
        let split = Split::open(&path).expect("the file opens");
        let w = Weights::load_where(stream, &split, |_| true).expect("resident");
        let binding = Binding::load(&split, &w, 0, &glimmer_spec(), HIDDEN, 1e-5, 4096)
            .expect("Glimmer's layer binds");
        assert!(binding.has_gate());
        let kernels = Kernels::load(&gpu).expect("the kernels");
        let _ = std::fs::remove_dir_all(path.parent().expect("the file's directory"));

        // The band of one dot of weight row `w` against the activations `x` (6 sigma of the q8
        // noise over 128-value blocks, plus the scale's own rounding and the f32 sums).
        let band = |w: &[f32], x: &[f32]| -> f64 {
            let mut var = 0.0f64;
            for (wb, xb) in w.chunks(128).zip(x.chunks(128)) {
                let d = xb.iter().fold(0.0f32, |a, v| a.max(v.abs())) / 127.0;
                let sq: f64 = wb.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                var += f64::from(d) * f64::from(d) / 12.0 * sq;
            }
            let abs: f64 = w.iter().zip(x).map(|(&a, &b)| f64::from(a * b).abs()).sum();
            6.0 * var.sqrt() + 6e-4 * abs
        };
        // The band of the same dot over the native FP4 columns, which a walk past the gemv's eight columns reads with
        // `set_wide_fp4` on a build with the FP4 product [derived]: a value of a 16-value sub-block of scale `s` (its largest value over 6, up to a
        // sixteenth more by the scale's own rounding) lies on the E2M1 levels, `s/2` apart below `2s`, `s` below `4s`, `2s`
        // above, and errs by a uniform rounding over its spacing: six sigma of `sum (spacing^2 / 12) w^2`, over `band`'s
        // terms for the q8 codes the FP4 ones are cut from.
        let band_fp4 = |w: &[f32], x: &[f32]| -> f64 {
            let mut var = 0.0f64;
            for (wb, xb) in w.chunks(16).zip(x.chunks(16)) {
                let top = xb.iter().fold(0.0f32, |a, v| a.max(v.abs()));
                let s = f64::from(top) / 6.0 * 1.0625;
                for (&w, &x) in wb.iter().zip(xb) {
                    let at = f64::from(x.abs()) / s;
                    let step = if at < 2.0 {
                        0.5 * s
                    } else if at < 4.0 {
                        s
                    } else {
                        2.0 * s
                    };
                    var += step * step / 12.0 * f64::from(w) * f64::from(w);
                }
            }
            6.0 * var.sqrt() + band(w, x)
        };
        let dot = |w: &[f32], x: &[f32]| -> f64 {
            w.iter()
                .zip(x)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum()
        };
        // One row (the step), three (a verify's walk on the gemv), nine (past the gemv's eight columns: two launches of it in
        // turn) and seventeen (past two of them: the wide arm), and the seventeen again over the FP4 columns.
        let past = crate::raw_a16::A16_COLS + 1;
        for (m, fp4_on) in [
            (1usize, false),
            (3, false),
            (BY_NAME_COLS + 1, false),
            (past, false),
            (past, true),
        ] {
            let gemv = m < past;
            let turns = m.div_ceil(BY_NAME_COLS) as u64;
            let fp4 = fp4_on && crate::NATIVE_FP4;
            let held = |w: &[f32], x: &[f32]| if fp4 { band_fp4(w, x) } else { band(w, x) };
            let one = std::slice::from_ref(&binding);
            // `Scratch::new` holds the arm for the one-row walk alone, and the plan counts no more: a scratch of more
            // rows runs the wide arm at every walk, bytes and rounding as before the columns arm existed. Mutant:
            // `Scratch::new` building the columns arm.
            let step = Scratch::new(&gpu, one, m).expect("a step scratch");
            assert_eq!(
                (step.narrow_held(), step.narrow_cols()),
                (m == 1, usize::from(m == 1)),
                "m {m}: `Scratch::new`'s arm is the one-row walk's"
            );
            assert_eq!(
                Scratch::planned_bytes(one, m).expect("the step plan"),
                step.bytes(),
                "m {m}: the step scratch's plan against its bytes"
            );
            drop(step);
            let mut s = Scratch::new_columns(&gpu, one, m).expect("a scratch");
            // The plan counts every byte the scratch holds, the gemv arm's columns among them (the forms of 1 to
            // `min(m, 8)` columns and the staging: `Head128Scratch::narrow_bytes`).
            assert_eq!(
                Scratch::planned_bytes_columns(one, m).expect("the plan"),
                s.bytes(),
                "m {m}: the plan's bytes against the scratch's"
            );
            assert_eq!(
                (s.narrow_held(), s.narrow_cols()),
                (true, m.min(BY_NAME_COLS)),
                "m {m}: the gemv arm's columns"
            );
            s.set_wide_fp4(fp4_on);
            let x: Vec<f32> = (0..m * HIDDEN).map(|_| rng.uni(-2.0, 2.0)).collect();
            s.normed_mut()
                .copy_from_host(stream, &x)
                .expect("the normed rows");
            binding
                .enqueue_qkv(&gpu, &w, &kernels, &mut s, m)
                .expect("stage 2");
            let outs = [
                (names::attn_q(0), s.q().to_host_vec(stream).expect("q"), QW),
                (
                    names::attn_k(0),
                    s.k().to_host_vec(stream).expect("k"),
                    2 * HEAD,
                ),
                (
                    names::attn_v(0),
                    s.v().to_host_vec(stream).expect("v"),
                    2 * HEAD,
                ),
                (
                    names::attn_gate(0),
                    s.gate().expect("a gate").to_host_vec(stream).expect("gate"),
                    QW,
                ),
            ];
            let mut gate_rows = Vec::new();
            for (name, got, rows) in &outs {
                let wm = &host[name];
                let (mut worst, mut over_q8) = (0.0f64, 0.0f64);
                for t in 0..m {
                    let xt = &x[t * HIDDEN..(t + 1) * HIDDEN];
                    for r in 0..*rows {
                        let wr = &wm[r * HIDDEN..(r + 1) * HIDDEN];
                        let (want, b) = (dot(wr, xt), held(wr, xt));
                        let err = (f64::from(got[t * rows + r]) - want).abs();
                        worst = worst.max(err / b);
                        over_q8 = over_q8.max(err / band(wr, xt));
                        assert!(
                            err <= b,
                            "m {m} {name} row {t}/{r}: {} vs {want}, band {b}",
                            got[t * rows + r]
                        );
                    }
                }
                eprintln!(
                    "m {m} fp4 {fp4} {name}: worst error over its band {worst:.3}, over the q8 one {over_q8:.3}"
                );
                // The FP4 columns' rounding shows past the q8 band: a wide walk left on the integer product stays in
                // it. Mutant: `layout` holding no FP4 columns for `Arm::Columns`.
                assert!(
                    !fp4 || over_q8 > 1.0,
                    "m {m} {name}: the wide arm's rows are within the q8 rounding: not the native FP4 product"
                );
                if *name == names::attn_gate(0) {
                    gate_rows = got.clone();
                }
            }

            // Stage 4 over attended rows of our own.
            let attended: Vec<f32> = (0..m * QW).map(|_| rng.uni(-1.0, 1.0)).collect();
            s.attended
                .copy_from_host(stream, &attended)
                .expect("attended rows");
            binding
                .enqueue_out(&gpu, &w, &kernels, &mut s, m)
                .expect("stage 4");
            // The five sites (q, k, v, gate, output) took one arm each: the gemv's at one launch an eight columns (q, k, v
            // and gate as one quad launch at every width) up to two of them, the wide arm's above.
            assert_eq!(
                s.take_arm_sites(),
                if gemv {
                    ArmSites {
                        gemv: 5 * turns,
                        quad: turns,
                        ..ArmSites::default()
                    }
                } else {
                    ArmSites {
                        wide: 5,
                        fp4: if fp4 { 5 } else { 0 },
                        ..ArmSites::default()
                    }
                },
                "m {m}: the arm each of the five sites took"
            );
            let gated = s
                .gated()
                .expect("gated rows")
                .to_host_vec(stream)
                .expect("gated");
            let sigma = |g: f32| 1.0 / (1.0 + (-f64::from(g)).exp());
            let want_gated: Vec<f32> = attended
                .iter()
                .zip(&gate_rows)
                .map(|(&a, &g)| (f64::from(a) * sigma(g)) as f32)
                .collect();
            for (i, (&got, &want)) in gated.iter().zip(&want_gated).enumerate() {
                assert!(
                    (f64::from(got) - f64::from(want)).abs() <= 4e-6 * f64::from(want).abs() + 1e-9,
                    "m {m} gated value {i}: {got} vs attended·σ(gate) {want}"
                );
            }
            let delta = s.delta().to_host_vec(stream).expect("delta");
            let wo = &host[&names::attn_output(0)];
            let mut worst = 0.0f64;
            for t in 0..m {
                let xt = &want_gated[t * QW..(t + 1) * QW];
                for r in 0..HIDDEN {
                    let wr = &wo[r * QW..(r + 1) * QW];
                    let (want, b) = (dot(wr, xt), held(wr, xt));
                    let err = (f64::from(delta[t * HIDDEN + r]) - want).abs();
                    worst = worst.max(err / b);
                    assert!(
                        err <= b,
                        "m {m} output row {t}/{r}: {} vs {want}, band {b}",
                        delta[t * HIDDEN + r]
                    );
                }
            }
            eprintln!("m {m} fp4 {fp4} output: worst error over its band {worst:.3}");

            if gemv {
                // Each of the five sites took the gemv: the same rows through the wide arm read other activation bits (q8
                // blocks of 32 where the gemv reads q8_1 blocks of 128), so a site left on the wide arm shows identical
                // values and a site on the gemv does not.
                let gate_narrow = s
                    .gate
                    .as_ref()
                    .expect("a gate")
                    .to_host_vec(stream)
                    .expect("gate");
                s.set_narrow(false);
                // A wide output projection reads the route a wide `enqueue_qkv` wrote: after the gemv-only one it has none
                // and is refused by name, before any launch.
                let refused = binding
                    .enqueue_out(&gpu, &w, &kernels, &mut s, m)
                    .expect_err("a wide output over no route");
                assert!(
                    refused
                        .to_string()
                        .contains("reads the route enqueue_qkv wrote"),
                    "{refused}"
                );
                binding
                    .enqueue_qkv(&gpu, &w, &kernels, &mut s, m)
                    .expect("stage 2, wide");
                for ((name, narrow, _), wide) in outs.iter().zip([
                    s.q().to_host_vec(stream).expect("q"),
                    s.k().to_host_vec(stream).expect("k"),
                    s.v().to_host_vec(stream).expect("v"),
                    s.gate().expect("a gate").to_host_vec(stream).expect("gate"),
                ]) {
                    let moved = narrow
                        .iter()
                        .zip(&wide)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    eprintln!(
                        "m {m} {name}: {moved} of {} values differ between the arms",
                        wide.len()
                    );
                    assert!(moved > 0, "{name}: the wide arm's rows are the gemv's");
                }
                // The output projection over the same gated rows (the gemv arm's gate rows put back): the wide arm's delta
                // differs from the gemv's.
                s.gate
                    .as_mut()
                    .expect("a gate")
                    .copy_from_host(stream, &gate_narrow)
                    .expect("the gemv arm's gate rows");
                binding
                    .enqueue_out(&gpu, &w, &kernels, &mut s, m)
                    .expect("stage 4, wide");
                let wide_delta = s.delta().to_host_vec(stream).expect("delta");
                let moved = delta
                    .iter()
                    .zip(&wide_delta)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                eprintln!(
                    "m {m} output: {moved} of {} values differ between the arms",
                    m * HIDDEN
                );
                assert!(moved > 0, "the output projection's wide arm is the gemv's");
                assert_eq!(
                    s.take_arm_sites(),
                    ArmSites {
                        wide: 5,
                        ..ArmSites::default()
                    },
                    "the wide twin ran every site on the wide arm"
                );
            }
        }
    }

    /// A layer of Glimmer's heads (32 over 2 key heads) whose k and v are Q8_0 beside NVFP4 q, gate and output, the published
    /// low-bit files' mix of a small Q8_0 pair and types with a q8_1 gemv: a walk of one row and of three runs all five on the
    /// gemv, k and v of the one-row walk in one launch, each k and v value the host's f64 dot within the f32 sums' rounding
    /// (a lane's 16 terms and the five-step tree over them; a code times a scale is exact) and each row of three the one-row
    /// walk's bit for bit, nine the same as two launches of the gemv's columns; seventeen run the wide arm. Mutants: `reads_rows`
    /// false (k and v on the wide arm: the arms), the pair's two outputs swapped (the k and v values),
    /// `resident_gemv_pair_on` without its one-launch arm (`pair` 0), [`Scratch::gemv_in_turn`] false (the arms of nine).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_q8_0_k_and_v_run_the_gemv_over_the_f32_rows() {
        use crate::test_gguf::{Rng, f32_tensor, nvfp4_random_scales, nvfp4_tensors, write_file};
        use gguf::Split;
        use gguf::quant::{GgmlType, dequant_row};
        const HIDDEN: usize = 512;
        const QW: usize = 32 * HEAD;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let mut rng = Rng(0x9e80_1a77e5);
        let mut tensors = vec![
            f32_tensor(&names::attn_norm(0), &vec![1.0; HIDDEN]),
            f32_tensor(&names::attn_q_norm(0), &vec![1.0; HEAD]),
            f32_tensor(&names::attn_k_norm(0), &vec![1.0; HEAD]),
        ];
        let small = [names::attn_k(0), names::attn_v(0)];
        let mut host = std::collections::HashMap::new();
        for (name, scale, (rows, k)) in glimmer_projections(HIDDEN) {
            if !small.contains(&name) {
                let bytes = nvfp4_random_scales(rows, k, &mut rng, 0x30..0x38);
                let stem = name.strip_suffix(".weight").expect("a weight's name");
                tensors.extend(nvfp4_tensors(stem, (rows, k), bytes, scale));
                continue;
            }
            // A block: a half-precision scale in 2^-9 to 2^-8 and 32 codes.
            let bytes: Vec<u8> = (0..rows * k / 32)
                .flat_map(|_| {
                    let d = (0x1800 + rng.below(0x400) as u16).to_le_bytes();
                    let codes: [u8; 32] = std::array::from_fn(|_| rng.below(256) as u8);
                    d.into_iter().chain(codes)
                })
                .collect();
            let mut values = vec![0.0f32; rows * k];
            dequant_row(GgmlType::Q8_0, &bytes, &mut values).expect("the host's rows");
            host.insert(name.clone(), values);
            tensors.push((name, vec![k as u64, rows as u64], GgmlType::Q8_0, bytes));
        }
        let path = write_file("h128-q8-0-kv", &tensors);
        let split = Split::open(&path).expect("the file opens");
        let w = Weights::load_where(stream, &split, |_| true).expect("resident");
        let binding = Binding::load(&split, &w, 0, &glimmer_spec(), HIDDEN, 1e-5, 4096)
            .expect("the layer binds");
        let kernels = Kernels::load(&gpu).expect("the kernels");
        let _ = std::fs::remove_dir_all(path.parent().expect("the file's directory"));
        let one = std::slice::from_ref(&binding);
        let past = crate::raw_a16::A16_COLS + 1;
        let x: Vec<f32> = (0..past * HIDDEN).map(|_| rng.uni(-2.0, 2.0)).collect();
        let attended: Vec<f32> = (0..past * QW).map(|_| rng.uni(-1.0, 1.0)).collect();
        // The five projections' rows of a walk over rows `at .. at + m`, and the arms it ran.
        let walk = |at: usize, m: usize| {
            let mut s = Scratch::new_columns(&gpu, one, m).expect("a scratch");
            s.normed_mut()
                .copy_from_host(stream, &x[at * HIDDEN..(at + m) * HIDDEN])
                .expect("the normed rows");
            s.attended
                .copy_from_host(stream, &attended[at * QW..(at + m) * QW])
                .expect("the attended rows");
            binding
                .enqueue_qkv(&gpu, &w, &kernels, &mut s, m)
                .expect("stage 2");
            binding
                .enqueue_out(&gpu, &w, &kernels, &mut s, m)
                .expect("stage 4");
            let read = |b: &DeviceBuffer<f32>| b.to_host_vec(stream).expect("rows");
            let rows = [
                (names::attn_q(0), read(s.q())),
                (names::attn_k(0), read(s.k())),
                (names::attn_v(0), read(s.v())),
                (names::attn_gate(0), read(s.gate().expect("a gate"))),
                (names::attn_output(0), read(s.delta())),
            ];
            (rows, s.take_arm_sites())
        };
        let gemv = |pair: u64| ArmSites {
            gemv: 5,
            pair,
            ..ArmSites::default()
        };
        // (Terms a lane sums + the tree's five + one) roundings of 2^-24.
        let eps = (HIDDEN / 32 + 6) as f64 * 2f64.powi(-24);
        let steps: Vec<_> = (0..9).map(|t| walk(t, 1)).collect();
        for (t, (rows, arms)) in steps.iter().enumerate() {
            assert_eq!(*arms, gemv(1), "row {t}: the arms of a one-row walk");
            let xt = &x[t * HIDDEN..(t + 1) * HIDDEN];
            for (name, got) in rows.iter().filter(|(name, _)| small.contains(name)) {
                for (wr, &got) in host[name].chunks(HIDDEN).zip(got) {
                    let (want, abs) = wr.iter().zip(xt).fold((0.0f64, 0.0f64), |at, (&w, &x)| {
                        let term = f64::from(w) * f64::from(x);
                        (at.0 + term, at.1 + term.abs())
                    });
                    let (err, band) = ((f64::from(got) - want).abs(), eps * abs);
                    assert!(
                        err <= band,
                        "{name} row {t}: {got} against {want}, band {band}"
                    );
                }
            }
        }
        for m in [3usize, 9] {
            let (rows, arms) = walk(0, m);
            let want = ArmSites {
                gemv: 5 * m.div_ceil(BY_NAME_COLS) as u64,
                ..ArmSites::default()
            };
            assert_eq!(arms, want, "the arms of a walk of {m} rows");
            for (i, (name, got)) in rows.iter().enumerate() {
                let want = steps[..m].iter().flat_map(|(rows, _)| &rows[i].1);
                let moved = got
                    .iter()
                    .zip(want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits());
                assert_eq!(
                    moved.count(),
                    0,
                    "{name}: values of {m} rows off the one-row walks'"
                );
            }
        }
        let (_, arms) = walk(0, past);
        assert_eq!(
            arms,
            ArmSites {
                wide: 5,
                ..ArmSites::default()
            },
            "the arms of a walk past two launches of the gemv's eight columns"
        );
    }

    /// A served walk of a layer whose q is of a low-bit type and whose k and v are Q8_0, as the published low-bit files mix
    /// them, runs k and v in q's launch, or told off in their own ([`Scratch::set_beside`]), and leaves in q, k, v and the
    /// gate the bits of a launch each ([`site::a16_on`]). Mutants: `a16_with_kv_fits` false (`beside` 0), k and v swapped
    /// in the call (their values), the switch not read (`beside` 1 told off).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_served_walk_runs_q8_0_k_and_v_beside_a_low_bit_q() {
        use crate::raw_a16::tests::random;
        use crate::test_gguf::{Rng, f32_tensor, write_file};
        use gguf::Split;
        use gguf::quant::GgmlType;
        const HIDDEN: usize = 512;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let mut rng = Rng(0x0be5_1de9);
        let mut tensors = vec![
            f32_tensor(&names::attn_norm(0), &vec![1.0; HIDDEN]),
            f32_tensor(&names::attn_q_norm(0), &vec![1.0; HEAD]),
            f32_tensor(&names::attn_k_norm(0), &vec![1.0; HEAD]),
        ];
        let small = [names::attn_k(0), names::attn_v(0)];
        for (name, _, (rows, k)) in glimmer_projections(HIDDEN) {
            let (ty, bytes) = if small.contains(&name) {
                // A block: a half-precision scale in 2^-9 to 2^-8 and 32 codes.
                let blocks = (0..rows * k / 32).flat_map(|_| {
                    let d = (0x1800 + rng.below(0x400) as u16).to_le_bytes();
                    let codes: [u8; 32] = std::array::from_fn(|_| rng.below(256) as u8);
                    d.into_iter().chain(codes)
                });
                (GgmlType::Q8_0, blocks.collect())
            } else {
                let (raw, _) = random(GgmlType::Q3_K, 110, (rows, k / 256), &mut rng);
                (GgmlType::Q3_K, raw)
            };
            tensors.push((name, vec![k as u64, rows as u64], ty, bytes));
        }
        let path = write_file("h128-kv-beside-q", &tensors);
        let split = Split::open(&path).expect("the file opens");
        let w = Weights::load_where(stream, &split, |_| true).expect("resident");
        let binding = Binding::load(&split, &w, 0, &glimmer_spec(), HIDDEN, 1e-5, 4096)
            .expect("the layer binds");
        let kernels = Kernels::load(&gpu).expect("the kernels");
        let _ = std::fs::remove_dir_all(path.parent().expect("the file's directory"));
        let one = std::slice::from_ref(&binding);
        let read = |b: &DeviceBuffer<f32>, n: usize| {
            let mut rows = b.to_host_vec(stream).expect("rows");
            rows.truncate(n);
            rows
        };
        for (m, on) in [(3usize, true), (16, true), (16, false)] {
            let x: Vec<f32> = (0..m * HIDDEN).map(|_| rng.uni(-2.0, 2.0)).collect();
            let mut s = Scratch::new_columns(&gpu, one, m).expect("a scratch");
            s.set_served(true);
            s.set_beside(on);
            s.normed_mut()
                .copy_from_host(stream, &x)
                .expect("the normed rows");
            binding
                .enqueue_qkv(&gpu, &w, &kernels, &mut s, m)
                .expect("stage 2");
            assert_eq!(
                s.take_arm_sites(),
                ArmSites {
                    w4a16: 4,
                    beside: u64::from(on),
                    ..ArmSites::default()
                },
                "the arms of a served walk of {m} rows, k and v beside q: {on}"
            );
            let xd = DeviceBuffer::from_host(stream, &x).expect("the rows");
            let mut xb = DeviceBuffer::<f32>::zeroed(stream, m * HIDDEN / 2).expect("the pairs");
            let kk = &kernels.by.kgemv;
            site::bf16_pairs_on(stream, kk, &xd, m * HIDDEN, gpu.unlabelled_sink(), &mut xb)
                .expect("the BF16 pairs");
            let gate = binding.gate.as_ref().expect("a gate projection");
            for (p, got, rows) in [
                (&binding.q, s.q(), 32 * HEAD),
                (&binding.k, s.k(), 2 * HEAD),
                (&binding.v, s.v(), 2 * HEAD),
                (gate, s.gate().expect("the gate's rows"), 32 * HEAD),
            ] {
                let mut y = DeviceBuffer::<f32>::zeroed(stream, m * rows).expect("the output");
                site::a16_on(&gpu, kk, (p.ty, &w, &p.name), &xb, (m, HIDDEN), &mut y)
                    .expect("a launch of its own");
                let (want, got) = (read(&y, m * rows), read(got, m * rows));
                let moved = want
                    .iter()
                    .zip(&got)
                    .filter(|(a, b)| a.to_bits() != b.to_bits());
                assert_eq!(moved.count(), 0, "{} at {m} rows", p.name);
            }
        }
    }

    /// Ergo's two layer kinds at its own shapes (64 query heads over 8 key heads of 128, base 1e6):
    /// a window-512 layer turns in NORM pairs over a ring whose append-then-attend chunk holds a
    /// whole prompt batch of 512 rows (1,024 rows, chunk 513), and a full layer turns nothing over
    /// the plane. Mutants: `NormTail` admitted as the NeoX turn; the arm dropped (refused).
    #[test]
    fn ergo_layers_turn_in_norm_pairs_or_not_at_all() {
        let norm = Rope {
            mode: RopeMode::NormTail,
            ..neox(false)
        };
        let ergo = |rope: Rope, window: Option<u32>| Gqa {
            heads: 64,
            kv_heads: 8,
            ..layer(rope, window)
        };
        let windowed = admitted(&ergo(norm, Some(512))).expect("the window layer");
        assert_eq!(windowed.turn, Turn::NormPair);
        assert_eq!((windowed.window, windowed.capacity), (512, 1024));
        assert_eq!(windowed.capacity - windowed.window + 1, 513);
        let nope = Rope {
            mode: RopeMode::None,
            dims: 0,
            base: 0.0,
            yarn: None,
            factors: false,
        };
        let full = admitted(&ergo(nope, None)).expect("the full layer");
        assert_eq!(
            (full.turn, full.window, full.capacity),
            (Turn::None, 0, 4096)
        );
    }

    /// NORM pairs are admitted over the whole head only, without YaRN: a NORM tail over part of
    /// the head (the GPT-J tail of another family) is refused by name, not turned as a whole head.
    #[test]
    fn a_partial_norm_tail_is_refused() {
        let partial = Rope {
            mode: RopeMode::NormTail,
            dims: 64,
            ..neox(false)
        };
        assert!(
            refusal(admitted(&layer(partial, Some(512))))
                .contains("NoPE, or whole-head NeoX or NORM pairs")
        );
        let yarn = Rope {
            mode: RopeMode::NormTail,
            yarn: Some(model::arch::models::Yarn {
                factor: 4.0,
                orig_ctx: 4096,
                beta_fast: 32.0,
                beta_slow: 1.0,
                magnitude: 1.0,
            }),
            ..neox(false)
        };
        assert!(
            refusal(admitted(&layer(yarn, None)))
                .contains("NoPE, or whole-head NeoX or NORM pairs")
        );
    }
}
