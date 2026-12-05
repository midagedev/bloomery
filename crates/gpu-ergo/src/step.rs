//! The step's walk of one row: per layer the attention with its gated join, then the dense block
//! with its join, or the routed block — the norm, the router and the go to the host tier in the
//! front; the shared expert and the card leg while the host serves its experts; the wait and the
//! gated join of the host's sum, the card's and the shared expert's in the back — and the output
//! head.

use bloomery_gpu::DeviceBufferRaw;
use bloomery_gpu::attention_h128::{Binding, Cache, Kernels, Scratch};
use bloomery_gpu::card_leg::{LegSum, Relu2Bufs, Relu2Leg, Relu2Post, Relu2Run, Relu2Stacks};
use bloomery_gpu::gemm::Gemm32Kernels;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::StepLeg;
use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::rope_table::RopeRows;
use bloomery_gpu::routed_block::{RouteBlock, RouteBufs, RouterEntry};
use bloomery_gpu::site::{ByName, ByNameKernels, Out};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError};
use cuda_core::DeviceBuffer;
use runtime::layer::Layer;
use runtime::sched::{self, At, LayerProgram, Overlap, PortKind};

use crate::body::{Block, ErgoBody, ErgoLayer, ErgoRouter, FfnRows, Probe, StepRows, WHAT, shape};

/// The one-token step into `head`.
pub(crate) fn enqueue(
    gpu: &Gpu,
    w: &Weights,
    body: &mut ErgoBody,
    head: &mut Head,
) -> Result<(), GpuError> {
    let ErgoBody {
        shell,
        cfg,
        bindings,
        stores,
        k,
        attention,
        s,
        rope,
        route,
        route_bufs,
        leg,
        leg_bufs,
        by,
        by_k,
        g32,
        layers,
        f,
        hidden,
        eps,
        probes,
        ..
    } = body;
    let mut port = StepLeg::new(gpu.stream(), &mut shell.hybrid);
    let mut program = Step {
        gpu,
        w,
        cfg,
        bindings,
        stores,
        k,
        attention,
        s,
        rope,
        route,
        route_bufs,
        leg,
        leg_bufs,
        by,
        by_k,
        g32,
        layers,
        f,
        taps: shell.taps.as_deref_mut(),
        head,
        hidden: *hidden,
        eps: *eps,
        probes: probes.as_deref_mut(),
    };
    sched::walk(
        Overlap {
            units: 1,
            cols: 1,
            port: PortKind::Step,
        },
        program.cfg.len(),
        &mut port,
        &mut program,
    )
}

struct Step<'a> {
    gpu: &'a Gpu,
    w: &'a Weights,
    cfg: &'a [Layer],
    bindings: &'a [Binding],
    stores: &'a mut [Cache],
    k: &'a Kernels,
    attention: &'a mut Scratch,
    s: &'a mut StepRows,
    rope: &'a RopeRows,
    route: &'a RouteBlock<ErgoRouter>,
    route_bufs: &'a mut RouteBufs<ErgoRouter>,
    leg: &'a Relu2Leg,
    leg_bufs: &'a mut Relu2Bufs,
    by: &'a mut ByName,
    by_k: &'a ByNameKernels,
    g32: &'a Gemm32Kernels,
    layers: &'a [ErgoLayer],
    f: &'a mut FfnRows,
    taps: Option<&'a mut [DeviceBuffer<f32>]>,
    head: &'a mut Head,
    /// The model's width and its norms' epsilon.
    hidden: usize,
    eps: f32,
    /// The per-layer probes while armed ([`crate::body::set_taps`]).
    probes: Option<&'a mut [Probe]>,
}

impl Step<'_> {
    fn check(unit: usize) -> Result<(), GpuError> {
        if unit == 0 {
            Ok(())
        } else {
            Err(shape(format!("a walk of one row has no unit {unit}")))
        }
    }

    /// Copy layer `l`'s output (the next layer's input, or the head's after the last) into its tap.
    fn tap(&mut self, l: usize) -> Result<(), GpuError> {
        let last = l + 1 == self.cfg.len();
        if let Some(taps) = self.taps.as_deref_mut() {
            let out = if last {
                &*self.head.input_mut()
            } else {
                &self.s.x
            };
            taps[l].copy_from_device_raw(out, self.gpu.stream())?;
        }
        Ok(())
    }
}

/// Layer `l`'s up site by name over `x` into `f.h`, the squared ReLU into `f.hr`, and the down
/// site into `f.d`: the dense block's and the shared expert's chain (`ff` values wide).
#[allow(
    clippy::too_many_arguments,
    reason = "the card, weights, sites and kernels, the buffers, the layer, its two names, the input and the width"
)]
fn relu2_chain(
    (gpu, w): (&Gpu, &Weights),
    (by, kernels): (
        &mut ByName,
        (Option<&ByNameKernels>, Option<&Gemm32Kernels>),
    ),
    f: &mut FfnRows,
    l: usize,
    (up, down): (&str, &str),
    x: &DeviceBuffer<f32>,
    ff: usize,
) -> Result<(), GpuError> {
    by.gemv(gpu, kernels, (w, up), l, x, 1, Out::whole(&mut f.h))?;
    gpu.elem()
        .enqueue_relu_sqr(gpu.stream(), &f.h, ff, &mut f.hr)?;
    by.gemv(gpu, kernels, (w, down), l, &f.hr, 1, Out::whole(&mut f.d))
}

impl<'a> LayerProgram for Step<'a> {
    type Port = StepLeg<'a, HostRun>;

    fn begin(&mut self, unit: usize) -> Result<(), GpuError> {
        Self::check(unit)
    }

    fn front(&mut self, port: &mut Self::Port, at: At) -> Result<(), GpuError> {
        Self::check(at.unit)?;
        let l = at.layer;
        let last = l + 1 == self.cfg.len();
        let layers = self.layers;
        let layer = &layers[l];
        // SAFETY: the refresh stages the row's position and its count, position + 1.
        unsafe {
            self.bindings[l].enqueue_gated(
                self.gpu,
                self.w,
                self.k,
                self.attention,
                &mut self.stores[l],
                (&self.s.x, &mut self.s.x1),
                (&self.s.pos, &self.s.n_keys),
                1,
                self.rope,
                &layer.attn_join,
            )?;
        }
        if let Some(probes) = self.probes.as_deref_mut() {
            probes[l]
                .ffn_in
                .copy_from_device_raw(&self.s.x1, self.gpu.stream())?;
        }
        match &layer.block {
            Block::Routed(r) => {
                self.route.front(
                    (self.gpu, self.w),
                    self.route_bufs,
                    &self.s.x1,
                    (port.hybrid(), l),
                )?;
                if let Some(c) = bloomery_gpu::imatrix::collector() {
                    // The up stack's input is the normed row every pick reads; the downs' rows are the
                    // host tier's (`crate::collect`: a load with no expert on the card), summed there.
                    let dims = (1, ErgoRouter::N_USED, self.hidden, ErgoRouter::N_EXPERT);
                    let ids = &self.route_bufs.out().ids;
                    c.feed_routed(
                        self.gpu,
                        &r.exps[0],
                        (port.hybrid().boundary().normed(), ids),
                        dims,
                        false,
                    )?;
                }
                if let Some(probes) = self.probes.as_deref_mut() {
                    let (stream, out) = (self.gpu.stream(), self.route_bufs.out());
                    let p = &mut probes[l];
                    p.picks.copy_from_device_raw(&out.ids, stream)?;
                    p.logits.copy_from_device_raw(&out.logits, stream)?;
                    p.probs.copy_from_device_raw(&out.probs, stream)?;
                    p.weights
                        .copy_from_device_raw(self.route_bufs.weights(), stream)?;
                    p.normed
                        .copy_from_device_raw(port.hybrid().boundary().normed(), stream)?;
                }
                Ok(())
            }
            Block::Dense { ff, norm, sites } => {
                let (gpu, stream) = (self.gpu, self.gpu.stream());
                let norm = self.w.f32_buf(WHAT, norm)?;
                gpu.elem().enqueue_rms_norm(
                    stream,
                    &self.s.x1,
                    norm,
                    self.eps,
                    self.hidden,
                    1,
                    &mut self.s.xn,
                )?;
                relu2_chain(
                    (gpu, self.w),
                    (self.by, (Some(self.by_k), Some(self.g32))),
                    self.f,
                    l,
                    (&sites[0], &sites[1]),
                    &self.s.xn,
                    *ff,
                )?;
                if let Some(probes) = self.probes.as_deref_mut() {
                    probes[l]
                        .ffn_out
                        .copy_from_device_raw(&self.f.d, self.gpu.stream())?;
                }
                let dest = if last {
                    self.head.input_mut()
                } else {
                    &mut self.s.x
                };
                gpu.elem().enqueue_gated_join(
                    stream,
                    &layer.ffn_join,
                    (&self.f.d, &self.s.x1),
                    1,
                    dest,
                )?;
                self.tap(l)
            }
        }
    }

    fn shadow(&mut self, port: &mut Self::Port, at: At) -> Result<(), GpuError> {
        Self::check(at.unit)?;
        let l = at.layer;
        let layers = self.layers;
        let Block::Routed(r) = &layers[l].block else {
            return Ok(());
        };
        let (gpu, stream) = (self.gpu, self.gpu.stream());
        let boundary = port.hybrid().boundary();
        // The shared expert over the block's normed row: up, the squared ReLU, down, its norm.
        relu2_chain(
            (gpu, self.w),
            (self.by, (Some(self.by_k), Some(self.g32))),
            self.f,
            l,
            (&r.shexp[0], &r.shexp[1]),
            boundary.normed(),
            r.shared_ff,
        )?;
        let gain = self.w.f32_buf(WHAT, &r.shexp_norm)?;
        let f = &mut *self.f;
        gpu.elem().enqueue_rms_norm(
            stream,
            &f.d,
            gain,
            r.shared_eps,
            self.hidden,
            1,
            &mut f.sh_y,
        )?;
        // The card's experts: the relu² leg with each expert's own norm, summed by the router's
        // weights into `acc`; a layer whose experts the card holds none of runs none.
        if r.n_card == 0 {
            return Ok(());
        }
        // The stacks' shape against the card's experts was checked at the load.
        let [up, down] = &r.exps;
        let stacks = Relu2Stacks::of(self.w, [up.as_str(), down.as_str()])?;
        let run = Relu2Run {
            layer: l,
            stacks: &stacks,
            normed: boundary.normed(),
            m: 1,
            sel: self.route_bufs.sel(),
            n_card: r.n_card,
        };
        let post = Relu2Post {
            gain: r.gain.rows(self.w)?,
            eps: r.post_eps,
        };
        self.leg.enqueue_post(
            gpu,
            self.leg_bufs,
            &run,
            Some(post),
            Some(LegSum {
                w: self.route_bufs.weights(),
                acc: &mut self.f.acc,
            }),
        )
    }

    fn back(&mut self, port: &mut Self::Port, at: At) -> Result<(), GpuError> {
        Self::check(at.unit)?;
        let l = at.layer;
        let layers = self.layers;
        let Block::Routed(r) = &layers[l].block else {
            return Ok(());
        };
        let stream = self.gpu.stream();
        let hybrid = port.hybrid();
        hybrid.boundary().enqueue_back_of(stream, 0, l)?;
        let card = (r.n_card > 0).then_some(&self.f.acc);
        let last = l + 1 == self.cfg.len();
        let dest = if last {
            self.head.input_mut()
        } else {
            &mut self.s.x
        };
        self.gpu.elem().enqueue_gated_join_sum(
            stream,
            &layers[l].ffn_join,
            (hybrid.boundary().hsum_of(0)?, card),
            (&self.f.sh_y, &self.s.x1),
            1,
            (&mut self.f.ffn, dest),
        )?;
        if let Some(probes) = self.probes.as_deref_mut() {
            let p = &mut probes[l];
            p.ffn_out.copy_from_device_raw(&self.f.ffn, stream)?;
            p.hsum
                .copy_from_device_raw(hybrid.boundary().hsum_of(0)?, stream)?;
            p.shared.copy_from_device_raw(&self.f.sh_y, stream)?;
            if r.n_card > 0 {
                p.card.copy_from_device_raw(&self.f.acc, stream)?;
            }
        }
        self.tap(l)?;
        port.hybrid().row_enqueued(l, at.unit)
    }

    fn end(&mut self, unit: usize) -> Result<(), GpuError> {
        Self::check(unit)?;
        self.head.enqueue(self.gpu, self.w)
    }
}
