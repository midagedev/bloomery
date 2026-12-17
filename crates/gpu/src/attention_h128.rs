//! Loaded head-128 GQA: independent rotation and readable-window policies over f16 KV stores.
//!
//! KV retention belongs to the runtime's Store policy. This binding owns no logical cursor:
//! the caller supplies absolute positions and causal counts, and exchanges only cache planes
//! between slots. Ring appends are cut to `capacity - window + 1` rows before attention, so
//! a later row never overwrites a key still readable by the first row of the chunk.
//!
//! The flash takes eight query heads a key head, with or without per-head sinks, or four with
//! none. The rope table the caller passes to [`Binding::enqueue`] is built from the layer's own
//! `Rope`, factors included when the layer has them: the kernels read the table, whatever made
//! it. A layer's heads turn after their RMS norms one of three ways ([`Turn`]): not at all, in
//! NeoX halves over the whole head, or in NORM pairs over the whole head — the table is the same
//! for both turns; which values pair up is the append kernel's.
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

use crate::attention_h128_ring;
use crate::flash_gqa::{HEAD, window_segments};
use crate::flash_gqa_h128_swa::{H128SwaArgs, H128SwaKernels, group_sinks_refusal, served_group};
use crate::gemm::{GEMM_MAX_SLOTS, Gemm32Kernels, GemmInput, GemmKernels, GemmRoute};
use crate::qk_rms::{QkRmsArgs, QkRmsKernels};
use crate::rope_neox::{NeoxArgs, RopeNeoxKernels};
use crate::rope_table::RopeRows;
use crate::site::{self, SiteTy, SiteWeight, WideActs, WideForms, WideKernels};
use crate::weights::Weights;
use crate::{Gpu, GpuError};
use cuda_core::DeviceBuffer;
use gguf::Split;
use model::arch::models::{Gqa, LayerSpec, Mixer, OutGate, RopeMode};
use model::arch::names;
use model::placement::kernels::attention::{Forms, Head128Scratch};

const WHAT: &str = "attention_h128";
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

    #[allow(
        clippy::too_many_arguments,
        reason = "one typed projection's borrowed launch state (rust-quality R8)"
    )]
    fn enqueue(
        &self,
        gpu: &Gpu,
        w: &Weights,
        k: &WideKernels<'_>,
        a: &WideActs,
        x: &DeviceBuffer<f32>,
        route: &GemmRoute,
        m: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        if let Some(c) = crate::imatrix::collector() {
            c.feed_dense(gpu, &self.name, x, (m, self.k))?;
        }
        site::gemm(
            gpu,
            k,
            (self.ty, w, SiteWeight::Resident(&self.name)),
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
}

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
    let mut values = vec![0.0; len];
    gguf::quant::dequant_row(t.ty, file.data(&name)?, &mut values)
        .map_err(::model::ModelError::from)?;
    if let Some(i) = values.iter().position(|x| !x.is_finite()) {
        return Err(GpuError::shape(WHAT, format!("{name}[{i}] is not finite")));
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
    if g.out_gate != OutGate::None {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "layer {layer} has output gate {:?}; the gate is the output-gate kernel's launch, \
                 which this binding does not run",
                g.out_gate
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
        })
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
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
    /// Maximum append-then-attend chunk. Plane rows have no overwrite hazard.
    #[must_use]
    pub fn chunk_rows(&self) -> usize {
        if self.capacity == self.ctx {
            self.ctx
        } else {
            self.capacity - self.window + 1
        }
    }

    /// Full attention sub-layer: RMS, Q/K/V, head RMS and the layer's turn, append,
    /// attention (sink-folded when the layer has sinks), O projection, residual: the four
    /// stages in order, then `x1 = x + delta`. Every scratch cell read is written.
    ///
    /// # Safety
    /// `pos[0..m]` are consecutive absolute positions and `n_keys[t] == pos[t] + 1`.
    /// Cache rows for earlier readable positions are initialized. The runtime Store owner
    /// has established retention before a rewind; a wrapped ring cannot restore overwritten keys.
    #[allow(
        clippy::too_many_arguments,
        reason = "borrowed layer launch state (rust-quality R8)"
    )]
    pub unsafe fn enqueue(
        &self,
        gpu: &Gpu,
        w: &Weights,
        k: &Kernels,
        s: &mut Scratch,
        cache: &mut Cache,
        x: &DeviceBuffer<f32>,
        x1: &mut DeviceBuffer<f32>,
        pos: &DeviceBuffer<u32>,
        n_keys: &DeviceBuffer<u32>,
        m: usize,
        rope: &RopeRows,
    ) -> Result<(), GpuError> {
        // SAFETY: this method's contract is the branch's.
        unsafe { self.enqueue_branch(gpu, w, k, s, cache, (x, &*x1), (pos, n_keys), m, rope)? };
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
    pub unsafe fn enqueue_gated(
        &self,
        gpu: &Gpu,
        w: &Weights,
        k: &Kernels,
        s: &mut Scratch,
        cache: &mut Cache,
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
        // SAFETY: this method's contract is the branch's.
        unsafe { self.enqueue_branch(gpu, w, k, s, cache, (x, &*x1), (pos, n_keys), m, rope)? };
        gpu.elem()
            .enqueue_gated_join(gpu.stream(), join, (&s.delta, x), m, x1)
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
        cache: &mut Cache,
        (x, x1): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
        (pos, n_keys): (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        m: usize,
        rope: &RopeRows,
    ) -> Result<(), GpuError> {
        self.fits(s, m)?;
        self.attend_fits(cache, pos, n_keys, m, rope)?;
        if x.len() < m * self.hidden || x1.len() < m * self.hidden {
            return Err(self.misfit(m));
        }
        self.enqueue_norm(gpu, w, s, x, m)?;
        self.enqueue_qkv(gpu, w, k, s, m)?;
        // SAFETY: this method's contract is the stage's.
        unsafe { self.enqueue_attend(gpu, w, k, s, cache, pos, n_keys, m, rope)? };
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

    /// `m` rows fit the scratch and one append-then-attend chunk of this layer.
    fn fits(&self, s: &Scratch, m: usize) -> Result<(), GpuError> {
        if m == 0
            || m > s.rows
            || m > self.chunk_rows()
            || s.hidden != self.hidden
            || s.heads != self.heads
            || s.kv != self.kv
        {
            return Err(self.misfit(m));
        }
        Ok(())
    }

    /// The cache, the positions and the table fit stage 3 for `m` rows.
    fn attend_fits(
        &self,
        cache: &Cache,
        pos: &DeviceBuffer<u32>,
        n_keys: &DeviceBuffer<u32>,
        m: usize,
        rope: &RopeRows,
    ) -> Result<(), GpuError> {
        if cache.capacity != self.capacity
            || cache.kv != self.kv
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

    /// Stage 2: the dense route of `m` rows (which [`Binding::enqueue_out`] reads too), the
    /// input's typed forms, and the q, k and v projections of the scratch's normed rows into its
    /// q, k and v rows ([`Scratch::q`], [`Scratch::k`], [`Scratch::v`]).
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
        let wide = WideKernels {
            gemm: &k.gemm,
            g32: Some(&k.g32),
        };
        k.gemm
            .enqueue_route_dense(gpu.stream(), m, &mut s.route, fault)?;
        s.routed = m;
        s.input.quantize(
            gpu,
            &wide,
            fault,
            &s.xn,
            m,
            &[self.q.ty, self.k.ty, self.v.ty],
        )?;
        self.q
            .enqueue(gpu, w, &wide, &s.input, &s.xn, &s.route, m, &mut s.q)?;
        self.k
            .enqueue(gpu, w, &wide, &s.input, &s.xn, &s.route, m, &mut s.k)?;
        self.v
            .enqueue(gpu, w, &wide, &s.input, &s.xn, &s.route, m, &mut s.v)
    }

    /// Stage 3: the head RMS norms and the layer's turn of the scratch's q and k rows in place,
    /// their append with the v rows to `cache`, and the attention into the scratch's attended
    /// rows ([`Scratch::attended`]).
    ///
    /// # Safety
    /// As [`Binding::enqueue`]'s.
    #[allow(
        clippy::too_many_arguments,
        reason = "borrowed layer launch state (rust-quality R8)"
    )]
    pub unsafe fn enqueue_attend(
        &self,
        gpu: &Gpu,
        w: &Weights,
        k: &Kernels,
        s: &mut Scratch,
        cache: &mut Cache,
        pos: &DeviceBuffer<u32>,
        n_keys: &DeviceBuffer<u32>,
        m: usize,
        rope: &RopeRows,
    ) -> Result<(), GpuError> {
        self.fits(s, m)?;
        self.attend_fits(cache, pos, n_keys, m, rope)?;
        let stream = gpu.stream();
        let fault = gpu.layer_sink(self.layer)?;
        let gq = w.f32_buf(WHAT, &self.qnorm)?;
        let gk = w.f32_buf(WHAT, &self.knorm)?;
        let sinks = self
            .sinks
            .as_ref()
            .map(|name| w.f32_buf(WHAT, name))
            .transpose()?;
        // SAFETY: positions and initialized retained rows are the caller's contract;
        // chunk_rows prevents wrapped appends from destroying an earlier row's window.
        unsafe {
            k.enqueue_append_turn(
                stream,
                NeoxArgs {
                    q: &mut s.q,
                    k: &mut s.k,
                    v: &s.v,
                    gq,
                    gk,
                    table: &rope.table,
                    pos,
                    eps: self.eps,
                    n_head: self.heads,
                    n_kv: self.kv,
                    ctx: self.ctx,
                    m,
                    fault,
                    cache_k: &mut cache.k,
                    cache_v: &mut cache.v,
                },
                self.capacity,
                self.turn,
            )?;
        }
        k.enqueue_attention(
            stream,
            H128SwaArgs {
                q: &s.q,
                kc: &cache.k,
                vc: &cache.v,
                n_keys,
                scale: 1.0 / (HEAD as f32).sqrt(),
                n_kv: self.kv,
                ctx: self.ctx,
                m,
                window: self.window,
                sinks,
                part_v: &mut s.part_v,
                part_ms: &mut s.part_ms,
                fault,
                y: &mut s.attended,
            },
            self.heads,
            self.capacity,
        )
    }

    /// Stage 4: the O projection of the scratch's attended rows into its delta rows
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
        if s.routed != m {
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
        s.output
            .quantize(gpu, &wide, fault, &s.attended, m, &[self.o.ty])?;
        self.o.enqueue(
            gpu,
            w,
            &wide,
            &s.output,
            &s.attended,
            &s.route,
            m,
            &mut s.delta,
        )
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

/// Only the physical cache travels with a slot. Logical retention stays in runtime::Store.
pub struct Cache {
    pub k: DeviceBuffer<u16>,
    pub v: DeviceBuffer<u16>,
    capacity: usize,
    kv: usize,
}

impl Cache {
    pub fn new(gpu: &Gpu, binding: &Binding) -> Result<Self, GpuError> {
        let n = binding
            .kv
            .checked_mul(binding.capacity)
            .and_then(|n| n.checked_mul(HEAD))
            .ok_or_else(|| GpuError::shape(WHAT, "cache allocation overflow"))?;
        Ok(Self {
            k: DeviceBuffer::zeroed(gpu.stream(), n)?,
            v: DeviceBuffer::zeroed(gpu.stream(), n)?,
            capacity: binding.capacity,
            kv: binding.kv,
        })
    }
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.k.num_bytes() + self.v.num_bytes()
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
        })
    }
    #[must_use]
    pub fn bytes(&self) -> usize {
        0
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
}

/// Reused step/prompt storage. No allocation occurs during enqueue.
pub struct Scratch {
    rows: usize,
    hidden: usize,
    heads: usize,
    kv: usize,
    xn: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    attended: DeviceBuffer<f32>,
    delta: DeviceBuffer<f32>,
    part_v: DeviceBuffer<f32>,
    part_ms: DeviceBuffer<f32>,
    input: WideActs,
    output: WideActs,
    route: GemmRoute,
    /// The rows the dense route was last written for ([`Binding::enqueue_qkv`]); 0 before.
    routed: usize,
}

fn layout(
    bindings: &[Binding],
    rows: usize,
) -> Result<(usize, usize, usize, usize, WideForms, WideForms), GpuError> {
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
        output = output.union(WideActs::wants(b.o.ty));
        segs = segs.max(window_segments(b.window));
    }
    // The f32 source buffers are already owned above; no duplicate form is needed.
    let (input, output) = (input.without_f32(), output.without_f32());
    // `Head128Scratch`, the plan's count, has no native FP4 columns.
    let (input, output) = (input.without_native(), output.without_native());
    Ok((first.hidden, first.heads, first.kv, segs, input, output))
}

impl Scratch {
    pub fn new(gpu: &Gpu, bindings: &[Binding], rows: usize) -> Result<Self, GpuError> {
        let (hidden, heads, kv, segs, input, output) = layout(bindings, rows)?;
        let _ = Self::planned_bytes(bindings, rows)?;
        let stream = gpu.stream();
        Ok(Self {
            rows,
            hidden,
            heads,
            kv,
            xn: DeviceBuffer::zeroed(stream, rows * hidden)?,
            q: DeviceBuffer::zeroed(stream, rows * heads * HEAD)?,
            k: DeviceBuffer::zeroed(stream, rows * kv * HEAD)?,
            v: DeviceBuffer::zeroed(stream, rows * kv * HEAD)?,
            attended: DeviceBuffer::zeroed(stream, rows * heads * HEAD)?,
            delta: DeviceBuffer::zeroed(stream, rows * hidden)?,
            part_v: DeviceBuffer::zeroed(stream, rows * heads * segs * HEAD)?,
            part_ms: DeviceBuffer::zeroed(stream, rows * heads * segs * 2)?,
            input: WideActs::new(stream, input, rows, hidden)?,
            output: WideActs::new(stream, output, rows, heads * HEAD)?,
            route: GemmRoute::new(stream, rows, 1)?,
            routed: 0,
        })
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
    /// The O projection's rows, `hidden` f32 a token ([`Binding::enqueue_out`]).
    #[must_use]
    pub fn delta(&self) -> &DeviceBuffer<f32> {
        &self.delta
    }
    /// Exact device allocation, including typed activation forms and the dense route table.
    pub fn planned_bytes(bindings: &[Binding], rows: usize) -> Result<usize, GpuError> {
        let (hidden, heads, kv, segs, input, output) = layout(bindings, rows)?;
        let shape = Head128Scratch {
            hidden: hidden as u64,
            query: (heads * HEAD) as u64,
            key_value: (kv * HEAD) as u64,
            heads: heads as u64,
            segments: segs as u64,
            input: Forms {
                q128: input.q128,
                q32: input.q32,
            },
            output: Forms {
                q128: output.q128,
                q32: output.q32,
            },
        };
        shape
            .bytes(rows as u64)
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
            + self.input.bytes()
            + self.output.bytes()
            + self.route.bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use model::arch::models::Rope;

    const BASE: f32 = 1_000_000.0;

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

    /// A group other than eight and four is refused by name, whatever else holds.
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

    /// The per-head output gate is the gate kernel's launch: refused by name, not run silently
    /// without it.
    #[test]
    fn an_output_gate_is_refused_by_name() {
        for gate in [OutGate::ProjHead, OutGate::Proj, OutGate::Packed] {
            let g = Gqa {
                out_gate: gate,
                ..layer(neox(false), Some(256))
            };
            let e = refusal(admitted(&g));
            assert!(
                e.contains(&format!("{gate:?}")) && e.contains("output-gate kernel"),
                "{e}"
            );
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
