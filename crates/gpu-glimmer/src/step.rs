//! The walk of a unit of rows: the embedding lookup and its weightless norm, then per layer the
//! gated attention with its sandwich join and the dense SwiGLU block with its own, the step's one
//! row and the pass's up to [`crate::pass::PASS_ROWS`] over the same launches (the dense sites by
//! name, [`BY_NAME_COLS`] columns a launch), or a pass's rows on the wide arm ([`crate::wide`]) where
//! the walk carries it, and the step's head with the logit epilogue. A walk's rows are one
//! sequence's, or several resident sequences' side by side ([`Stores::Seqs`], [`crate::slots`]): the
//! same launches over all of them, but for the append and the attention, once a sequence.

use bloomery_gpu::attention_h128::{
    AttnInput, Binding, BranchBf16Args, Cache, Kernels, LayerCaches, SeqCaches,
};
use bloomery_gpu::draft_taps::DraftTaps;
use bloomery_gpu::elem::{GatedJoinRmsBf16Args, RMS_NARROW_K};
use bloomery_gpu::gemm::{Gemm32Kernels, JoinNorm32Args};
use bloomery_gpu::head::Head;
use bloomery_gpu::q38::{EmbedIo, Q38Kernels};
use bloomery_gpu::rope_table::RopeRows;
use bloomery_gpu::site::{BY_NAME_COLS, ByName, ByNameKernels, Out};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, Window, WindowMut};
use cuda_core::DeviceBuffer;

use crate::body::{Bufs, GlimmerBody, Layer, TapKind, Taps, WHAT, shape};
use crate::wide::FfnWide;

/// What a walk reads and never writes: the load's resident parts.
#[derive(Clone, Copy)]
pub(crate) struct Fixed<'a> {
    pub gpu: &'a Gpu,
    pub w: &'a Weights,
    pub bindings: &'a [Binding],
    pub k: &'a Kernels,
    pub rope: &'a RopeRows,
    pub layers: &'a [Layer],
    pub by_k: &'a ByNameKernels,
    pub g32: &'a Gemm32Kernels,
    pub q38: &'a Q38Kernels,
    pub ones: &'a DeviceBuffer<f32>,
    pub embed: &'a str,
    /// The page of the rows the host layers left for this walk, and its floats; `None` where the
    /// body is the whole trunk.
    pub host: Option<(*const f32, usize)>,
    pub eps: f32,
    pub hidden: usize,
    pub ff: usize,
    /// Whether the walk's joins, norms and FP4 roundings are one launch where the next sub-layer takes it
    /// ([`crate::body::set_pass_join`]).
    pub joins: bool,
}

/// The stores a walk's rows append to and attend over, one a layer.
pub(crate) enum Stores<'a> {
    /// One sequence's, for every row.
    One(&'a mut [Cache]),
    /// Several sequences', each for its own rows, which cut the walk's in order.
    Seqs(Vec<SeqCaches<'a>>),
}

impl<'a> Stores<'a> {
    /// Layer `l`'s.
    fn layer(&mut self, l: usize) -> LayerCaches<'_, 'a> {
        match self {
            Stores::One(caches) => LayerCaches::One(&mut caches[l]),
            Stores::Seqs(seqs) => LayerCaches::Seqs { seqs, layer: l },
        }
    }
}

/// A walk's rows `m` from position `at`, with the taps, the draft taps and the dense block's sites.
pub(crate) struct Walk<'a> {
    pub m: usize,
    /// The first row's position, which labels a tap; 0 where the rows are several sequences', which
    /// no tap reads.
    pub at: u32,
    pub stores: Stores<'a>,
    /// Each row's position and key count where the rows are several sequences'; `None` reads the
    /// consecutive ones the embedding lookup writes from `at`.
    pub words: Option<(&'a DeviceBuffer<u32>, &'a DeviceBuffer<u32>)>,
    pub b: &'a mut Bufs,
    pub by: &'a mut ByName,
    pub taps: &'a mut Option<Taps>,
    /// The rows a block draft reads: each tapped layer's entering rows (`b.s.x`) copied in.
    pub draft: Option<&'a mut DraftTaps>,
    /// The dense block's wide arm, which the walk's rows take in place of the by-name sites.
    pub wide: Option<&'a mut FfnWide>,
}

/// Whether layer `l`'s FFN residual join also normalizes and packs BF16 pairs
/// into layer `l + 1`'s attention W4A16 stage.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NextJoin {
    FuseNextAttn,
    Plain,
}

impl Fixed<'_> {
    /// The embedding of the first `m` ids of `b.s.ids` into `b.s.x1`, the positions and key counts the
    /// rows carry, then the weightless norm of the rows into `b.s.x`: the rows layer 0 reads.
    pub(crate) fn embed(&self, walk: &mut Walk<'_>) -> Result<(), GpuError> {
        let (gpu, stream) = (self.gpu, self.gpu.stream());
        let s = &mut walk.b.s;
        let m = walk.m;
        self.q38.enqueue_embed_lookup(
            gpu,
            WHAT,
            (self.w, self.embed),
            EmbedIo {
                ids: &*Window::<u32>::of(&s.ids, 0, m)?,
                pos0: &s.pos0,
                first: 0,
                width: self.hidden,
                y: &mut *WindowMut::<f32>::of_mut(&mut s.x1, 0, m * self.hidden)?,
                pos: &mut *WindowMut::<u32>::of_mut(&mut s.pos, 0, m)?,
                n_keys: &mut *WindowMut::<u32>::of_mut(&mut s.n_keys, 0, m)?,
            },
        )?;
        if let Some((page, len)) = self.host {
            // The host ran the trunk's head: its rows, not the embedding's norm, enter layer 0.
            let n = walk.m * self.hidden;
            if n > len {
                return Err(shape(format!(
                    "{} host rows of {} floats; the page holds {len}",
                    walk.m, self.hidden
                )));
            }
            // SAFETY: `page` is the body's pinned page of `len >= n` floats, which outlives its walks,
            // `s.x` holds at least the walk's `m` rows of `hidden`, and the copy is ordered on the
            // engine stream before the layers that read `s.x`.
            let rc = unsafe {
                cuda_core::sys::cuMemcpyHtoDAsync_v2(
                    s.x.cu_deviceptr(),
                    page.cast(),
                    n * size_of::<f32>(),
                    stream.cu_stream(),
                )
            };
            if rc != 0 {
                return Err(shape(format!("cuMemcpyHtoDAsync_v2 (host rows): {rc}")));
            }
        } else {
            gpu.elem().enqueue_rms_norm(
                stream,
                &s.x1,
                self.ones,
                self.eps,
                self.hidden,
                walk.m,
                &mut s.x,
            )?;
        }
        walk.tap(self, (TapKind::EmbdNorm, 0), Source::X)
    }

    /// Every layer over `walk`'s rows: the layer's output into `b.s.x`, or for the last layer into
    /// `head_in` where the walk is the step's. A layer the draft taps name has its entering rows
    /// (`b.s.x`, HF's `hidden_states[l]`) copied into its slot first.
    pub(crate) fn layers(
        &self,
        walk: &mut Walk<'_>,
        mut head_in: Option<&mut DeviceBuffer<f32>>,
    ) -> Result<(), GpuError> {
        let n = self.layers.len();
        let can_fuse_join =
            walk.taps.is_none() && self.hidden <= RMS_NARROW_K && self.hidden.is_multiple_of(2);
        let mut attn_input = AttnInput::Raw;
        for l in 0..n {
            if let Some(d) = walk.draft.as_deref_mut()
                && let Some(slot) = d.slot(l)
            {
                d.enter(self.gpu.stream(), slot, &walk.b.s.x, walk.m)?;
            }
            let fuse_attn_ffn = can_fuse_join
                && self.bindings[l].w4a16_ready(&walk.b.attention, walk.m)
                && walk.wide.as_deref().is_some_and(|w| w.has_w4a16(l, walk.m));
            if fuse_attn_ffn {
                self.attention_fused_to_ffn(walk, l, attn_input)?;
                let dest = if l + 1 == n { head_in.take() } else { None };
                let next_join = if dest.is_none()
                    && l + 1 < n
                    && self.bindings[l + 1].w4a16_ready(&walk.b.attention, walk.m)
                {
                    NextJoin::FuseNextAttn
                } else {
                    NextJoin::Plain
                };
                self.ffn_fused_from_bf16(walk, l, dest, next_join)?;
                attn_input = match next_join {
                    NextJoin::FuseNextAttn => AttnInput::Bf16Ready,
                    NextJoin::Plain => AttnInput::Raw,
                };
            } else {
                self.attention(walk, l)?;
                let dest = if l + 1 == n { head_in.take() } else { None };
                self.ffn(walk, l, dest)?;
                attn_input = AttnInput::Raw;
            }
        }
        Ok(())
    }

    /// Served W4A16 attention for layer `l` fused directly into layer `l`'s
    /// FFN W4A16 BF16 stage via `gated_join_rms_bf16` (writes `s.x1` and FFN's
    /// W4A16 BF16 stage in one launch, deleting `rms_norm` + `bf16_pairs`).
    fn attention_fused_to_ffn(
        &self,
        walk: &mut Walk<'_>,
        l: usize,
        input: AttnInput,
    ) -> Result<(), GpuError> {
        let (gpu, binding, layer) = (self.gpu, &self.bindings[l], &self.layers[l]);
        let m = walk.m;
        let (pos, n_keys) = walk.words.unwrap_or((&walk.b.s.pos, &walk.b.s.n_keys));
        // SAFETY: a sequence's rows are at consecutive positions, each key count its
        // position + 1: `Fixed::embed` writes one sequence's from `walk.at`, and `walk.words`
        // holds several sequences' (`SlotWords::stage`). Each sequence's store of layer `l`
        // holds every retained position, and a walk longer than a layer's ring keeps is
        // appended and attended in such chunks (`Binding::enqueue_attend`).
        unsafe {
            binding.enqueue_branch_bf16(
                gpu,
                self.w,
                self.k,
                BranchBf16Args {
                    s: &mut walk.b.attention,
                    caches: walk.stores.layer(l),
                    x: &walk.b.s.x,
                    pos,
                    n_keys,
                    m,
                    rope: self.rope,
                    input,
                },
            )?;
        }
        let ffn_gain = self.w.f32_buf(WHAT, &layer.ffn_norm)?;
        let fault = gpu.layer_sink(l)?;
        let ffn_stage = walk
            .wide
            .as_deref_mut()
            .and_then(FfnWide::w4a16_stage_mut)
            .ok_or_else(|| shape("attention_fused_to_ffn without FFN W4A16 stage"))?;
        gpu.elem().enqueue_gated_join_rms_bf16(
            gpu.stream(),
            GatedJoinRmsBf16Args {
                join: &layer.attn_join,
                branch: walk.b.attention.delta(),
                residual: &walk.b.s.x,
                next_gain: ffn_gain,
                norm_eps: self.eps,
                m,
                fault,
                y: &mut walk.b.s.x1,
                xb: ffn_stage,
            },
        )
    }

    /// Served W4A16 FFN for layer `l` reading its pre-filled BF16 stage (2
    /// launches: fused gate+up+silu+bf16, then down), followed by either a
    /// fused `gated_join_rms_bf16` feeding layer `l + 1`'s attention BF16 stage
    /// or the plain `gated_join` into `dest` / `s.x`.
    fn ffn_fused_from_bf16(
        &self,
        walk: &mut Walk<'_>,
        l: usize,
        dest: Option<&mut DeviceBuffer<f32>>,
        next_join: NextJoin,
    ) -> Result<(), GpuError> {
        let (gpu, layer) = (self.gpu, &self.layers[l]);
        let (stream, m) = (gpu.stream(), walk.m);
        {
            let wide = walk
                .wide
                .as_deref_mut()
                .ok_or_else(|| shape("ffn_fused_from_bf16 without wide arm"))?;
            let Bufs { f, .. } = &mut *walk.b;
            wide.run_bf16_ready(
                gpu,
                self.w,
                self.by_k,
                (l, &layer.sites),
                m,
                (&mut f.g, &mut f.u, &mut f.d),
            )?;
        }
        if next_join == NextJoin::FuseNextAttn {
            let next_gain = self.w.f32_buf(WHAT, self.bindings[l + 1].norm_name())?;
            let fault = gpu.layer_sink(l)?;
            let Bufs {
                s, f, attention, ..
            } = &mut *walk.b;
            let attn_stage = attention
                .w4a16_stage_mut()
                .ok_or_else(|| shape("ffn_fused_from_bf16 without attention W4A16 stage"))?;
            return gpu.elem().enqueue_gated_join_rms_bf16(
                stream,
                GatedJoinRmsBf16Args {
                    join: &layer.ffn_join,
                    branch: &f.d,
                    residual: &s.x1,
                    next_gain,
                    norm_eps: self.eps,
                    m,
                    fault,
                    y: &mut s.x,
                    xb: attn_stage,
                },
            );
        }
        let Bufs { s, f, .. } = &mut *walk.b;
        let out = dest.unwrap_or(&mut s.x);
        gpu.elem()
            .enqueue_gated_join(stream, &layer.ffn_join, (&f.d, &s.x1), m, out)
    }

    /// Layer `l`'s attention over `b.s.x` into `b.s.x1` by its sandwich join; with the taps armed
    /// the four stages one by one, each tap read between them.
    fn attention(&self, walk: &mut Walk<'_>, l: usize) -> Result<(), GpuError> {
        let (gpu, binding, layer) = (self.gpu, &self.bindings[l], &self.layers[l]);
        let m = walk.m;
        let (pos, n_keys) = walk.words.unwrap_or((&walk.b.s.pos, &walk.b.s.n_keys));
        // The contract every arm below rests on: a sequence's rows are at consecutive positions and
        // each key count is its position + 1 (the embedding lookup writes one sequence's from `at`,
        // `SlotWords::stage` several sequences'); a unit longer than a layer's ring keeps is appended
        // and attended in chunks of it (`Binding::enqueue_attend`, whose chunk writes over no key a
        // row of it reads; the step's unit is one row) and each sequence's stores hold every earlier
        // position its rows continue from.
        let staged = walk.taps.is_some();
        if !staged
            && self.joins
            && let Some(act) = walk.wide.as_deref_mut().and_then(|w| w.joined_input(l, m))
        {
            // SAFETY: the contract above holds for the branch, which ends before the join.
            unsafe {
                binding.enqueue_branch_bf16(
                    gpu,
                    self.w,
                    self.k,
                    BranchBf16Args {
                        s: &mut walk.b.attention,
                        caches: walk.stores.layer(l),
                        x: &walk.b.s.x,
                        pos,
                        n_keys,
                        m,
                        rope: self.rope,
                        input: AttnInput::Raw,
                    },
                )?;
            }
            return self.g32.enqueue_gated_join_rms32(
                gpu.stream(),
                JoinNorm32Args {
                    join: &layer.attn_join,
                    branch: walk.b.attention.delta(),
                    residual: &walk.b.s.x,
                    next_gain: self.w.f32_buf(WHAT, &layer.ffn_norm)?,
                    norm_eps: self.eps,
                    m,
                    fault: gpu.layer_sink(l)?,
                    y: &mut walk.b.s.x1,
                },
                act,
            );
        }
        if !staged {
            // SAFETY: the contract above holds for the fused call.
            unsafe {
                binding.enqueue_gated(
                    gpu,
                    self.w,
                    self.k,
                    &mut walk.b.attention,
                    walk.stores.layer(l),
                    (&walk.b.s.x, &mut walk.b.s.x1),
                    (pos, n_keys),
                    m,
                    self.rope,
                    &layer.attn_join,
                )?;
            }
        } else {
            binding.enqueue_norm(gpu, self.w, &mut walk.b.attention, &walk.b.s.x, m)?;
            walk.tap(self, (TapKind::AttnNorm, l), Source::Normed)?;
            binding.enqueue_qkv(gpu, self.w, self.k, &mut walk.b.attention, m)?;
            let (pos, n_keys) = walk.words.unwrap_or((&walk.b.s.pos, &walk.b.s.n_keys));
            // SAFETY: the contract above holds for the staged append-then-attend.
            unsafe {
                binding.enqueue_attend(
                    gpu,
                    self.w,
                    self.k,
                    &mut walk.b.attention,
                    walk.stores.layer(l),
                    pos,
                    n_keys,
                    m,
                    self.rope,
                )?;
            }
            binding.enqueue_out(gpu, self.w, self.k, &mut walk.b.attention, m)?;
            walk.tap(self, (TapKind::AttnOProj, l), Source::Delta)?;
            gpu.elem().enqueue_gated_join(
                gpu.stream(),
                &layer.attn_join,
                (walk.b.attention.delta(), &walk.b.s.x),
                m,
                &mut walk.b.s.x1,
            )?;
        }
        walk.tap(self, (TapKind::FfnInp, l), Source::X1)
    }

    /// Layer `l`'s dense block over `b.s.x1` joined into `dest`, or `b.s.x` where there is none.
    fn ffn(
        &self,
        walk: &mut Walk<'_>,
        l: usize,
        dest: Option<&mut DeviceBuffer<f32>>,
    ) -> Result<(), GpuError> {
        let (gpu, layer) = (self.gpu, &self.layers[l]);
        let (stream, m, hidden, ff) = (gpu.stream(), walk.m, self.hidden, self.ff);
        // The attention's join left this block's normed columns with the wide arm: no f32 row of them is written.
        if !walk.wide.as_deref().is_some_and(|w| w.staged(m)) {
            let gain = self.w.f32_buf(WHAT, &layer.ffn_norm)?;
            gpu.elem().enqueue_rms_norm(
                stream,
                &walk.b.s.x1,
                gain,
                self.eps,
                hidden,
                m,
                &mut walk.b.s.xn,
            )?;
        }
        walk.tap(self, (TapKind::FfnNorm, l), Source::Xn)?;
        let [gate, up, down] = &layer.sites;
        let kernels = (Some(self.by_k), Some(self.g32));
        let f32 = size_of::<f32>();
        if let Some(wide) = walk.wide.as_deref_mut() {
            let Bufs { s, f, .. } = &mut *walk.b;
            wide.run(
                gpu,
                self.w,
                (self.g32, self.by_k),
                (l, &layer.sites),
                (&s.xn, m),
                (&mut f.g, &mut f.u),
                &mut f.d,
            )?;
        } else {
            let Bufs { s, f, .. } = &mut *walk.b;
            if m == 1 && walk.by.gate_up_fused(self.w, gate, up) {
                walk.by
                    .gate_up_swiglu(gpu, kernels.0, (self.w, gate, up), l, &s.xn, &mut f.glu)?;
            } else {
                let mut c0 = 0;
                while c0 < m {
                    let c = (m - c0).min(BY_NAME_COLS);
                    let xw = Window::<f32>::of(&s.xn, c0 * hidden * f32, c * hidden)?;
                    let mut gw = WindowMut::<f32>::of_mut(&mut f.g, c0 * ff * f32, c * ff)?;
                    walk.by
                        .gemv(gpu, kernels, (self.w, gate), l, &xw, c, Out::whole(&mut gw))?;
                    let mut uw = WindowMut::<f32>::of_mut(&mut f.u, c0 * ff * f32, c * ff)?;
                    walk.by
                        .gemv(gpu, kernels, (self.w, up), l, &xw, c, Out::whole(&mut uw))?;
                    c0 += c;
                }
                gpu.elem()
                    .enqueue_swiglu(stream, &f.g, &f.u, m * ff, &mut f.glu)?;
            }
            let mut c0 = 0;
            while c0 < m {
                let c = (m - c0).min(BY_NAME_COLS);
                let hw = Window::<f32>::of(&f.glu, c0 * ff * f32, c * ff)?;
                let mut dw = WindowMut::<f32>::of_mut(&mut f.d, c0 * hidden * f32, c * hidden)?;
                walk.by
                    .gemv(gpu, kernels, (self.w, down), l, &hw, c, Out::whole(&mut dw))?;
                c0 += c;
            }
        }
        walk.tap(self, (TapKind::FfnOut, l), Source::D)?;
        let Bufs { s, f, attention } = &mut *walk.b;
        match dest {
            Some(head_in) => {
                gpu.elem().enqueue_gated_join(
                    stream,
                    &layer.ffn_join,
                    (&f.d, &s.x1),
                    m,
                    head_in,
                )?;
                if let Some(t) = walk.taps.as_mut() {
                    t.record(stream, (TapKind::LOut, l), &*head_in, (walk.at, m, hidden))?;
                }
                Ok(())
            }
            None => {
                if self.joins
                    && walk.taps.is_none()
                    && let Some(next) = self.bindings.get(l + 1)
                    && let Some(act) = next.joined_input(attention, m)
                {
                    if let Some(w) = walk.wide.as_deref_mut() {
                        w.runs_joined += 1;
                    }
                    return self.g32.enqueue_gated_join_rms32(
                        stream,
                        JoinNorm32Args {
                            join: &layer.ffn_join,
                            branch: &f.d,
                            residual: &s.x1,
                            next_gain: self.w.f32_buf(WHAT, next.norm_name())?,
                            norm_eps: self.eps,
                            m,
                            fault: gpu.layer_sink(l)?,
                            y: &mut s.x,
                        },
                        act,
                    );
                }
                gpu.elem().enqueue_gated_join(
                    stream,
                    &layer.ffn_join,
                    (&f.d, &s.x1),
                    m,
                    &mut s.x,
                )?;
                walk.tap(self, (TapKind::LOut, l), Source::X)
            }
        }
    }
}

/// Which buffer of the walk a tap reads.
#[derive(Clone, Copy)]
enum Source {
    X,
    X1,
    Xn,
    D,
    Normed,
    Delta,
}

impl Walk<'_> {
    /// Record `kind`'s rows of `source` when the taps are armed.
    fn tap(
        &mut self,
        fx: &Fixed<'_>,
        key: (TapKind, usize),
        source: Source,
    ) -> Result<(), GpuError> {
        let Some(taps) = self.taps.as_mut() else {
            return Ok(());
        };
        let b = &mut *self.b;
        let buf: &DeviceBuffer<f32> = match source {
            Source::X => &b.s.x,
            Source::X1 => &b.s.x1,
            Source::Xn => &b.s.xn,
            Source::D => &b.f.d,
            Source::Normed => &*b.attention.normed_mut(),
            Source::Delta => b.attention.delta(),
        };
        taps.record(fx.gpu.stream(), key, buf, (self.at, self.m, fx.hidden))
    }
}

/// The one-token step into `head`: the embedding of the refreshed token, every layer, then the
/// head with the logit epilogue.
pub(crate) fn enqueue(
    gpu: &Gpu,
    w: &Weights,
    body: &mut GlimmerBody,
    head: &mut Head,
) -> Result<(), GpuError> {
    let GlimmerBody {
        bindings,
        stores,
        k,
        step,
        rope,
        by,
        by_k,
        g32,
        q38,
        layers,
        ones,
        embed,
        held,
        hidden,
        ff,
        eps,
        epilogue,
        taps,
        draft,
        host,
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
        host: host.as_ref().map(crate::host::HostPart::page),
        eps: *eps,
        hidden: *hidden,
        ff: *ff,
        joins: false,
    };
    // A graph capture runs the chain at load, before any token is held: its launches read the
    // device's token and position words, and `at` only labels the rows of a tap, which a model
    // that records them (eager) never meets before its refresh.
    if *held == 0 && taps.is_some() {
        return Err(shape("a tapped step before its refresh"));
    }
    let at = held.saturating_sub(1);
    let mut walk = Walk {
        m: 1,
        at,
        stores: Stores::One(stores),
        words: None,
        b: step,
        by,
        taps,
        draft: draft.as_mut(),
        wide: None,
    };
    fx.embed(&mut walk)?;
    fx.layers(&mut walk, Some(head.input_mut()))?;
    head.enqueue_softcapped(gpu, w, *epilogue)
}
