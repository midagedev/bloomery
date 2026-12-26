//! One token's walk of the layers: a layer's mixer and its residual add, then its dense block whole or its
//! routed block around the host leg, and the head after the last.

use bloomery_gpu::arch::hybrid::Acts;
use bloomery_gpu::draft_taps::DraftTaps;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::StepLeg;
use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError};
use bloomery_gpu_deepseek41::{routed_collect, shared_routed};
use cuda_core::DeviceBuffer;
use runtime::layer::Layer as LayerKind;
use runtime::sched::{self, At, LayerProgram, Overlap, PortKind};

use crate::body::{Body, Rows, Words};
use crate::ffn::Routed;
use crate::index;
use crate::mix::{Cx, RunRows, Scratch, Sites, Store};
use crate::taps::Taps;
use crate::tensors::Mixer;

/// The step's chain into `head`.
pub(crate) fn enqueue<R: RouterEntry>(
    gpu: &Gpu,
    w: &Weights,
    body: &mut Body<R>,
    head: &mut Head,
) -> Result<(), GpuError> {
    let mut port = StepLeg::new(gpu.stream(), &mut body.shell.hybrid);
    let mut program = Step {
        cx: Cx {
            gpu,
            w,
            k: &body.k,
            d: &body.d,
            lane: &body.lane,
            table: &body.rope.table,
        },
        ctx: body.ctx,
        words: &body.words,
        kinds: &body.kinds,
        mixers: &body.mixers,
        stores: &mut body.stores,
        acts: &mut body.acts,
        s: &mut body.s,
        rows: &mut body.rows,
        ffn: &mut body.ffn,
        taps: body.taps.as_mut(),
        feat: body.feat.as_mut().map(|f| &mut f.step),
        head,
    };
    let steps = Overlap {
        units: 1,
        cols: 1,
        port: PortKind::Step,
    };
    sched::walk(steps, program.mixers.len(), &mut port, &mut program)
}

struct Step<'a, R: RouterEntry> {
    cx: Cx<'a>,
    ctx: usize,
    words: &'a Words,
    kinds: &'a [LayerKind],
    mixers: &'a [Mixer],
    stores: &'a mut [Store],
    acts: &'a mut Acts,
    s: &'a mut Scratch,
    rows: &'a mut Rows,
    ffn: &'a mut Routed<R>,
    taps: Option<&'a mut Taps>,
    /// The rows a draft reads.
    feat: Option<&'a mut DraftTaps>,
    head: &'a mut Head,
}

/// Where layer `l` of `n` leaves its row: the head's input after the last, else the running row.
fn dest<'b>(
    x: &'b mut DeviceBuffer<f32>,
    head: &'b mut Head,
    (l, n): (usize, usize),
) -> &'b mut DeviceBuffer<f32> {
    if l + 1 == n { head.input_mut() } else { x }
}

impl<R: RouterEntry> Step<'_, R> {
    fn hidden(&self) -> usize {
        self.cx.d.roped.hidden
    }

    /// The row entering layer `l`, the head's input at the layer count, laid in the draft's tap where it
    /// names the layer.
    fn enter(&mut self, l: usize) -> Result<(), GpuError> {
        let Some(tap) = self.feat.as_deref_mut() else {
            return Ok(());
        };
        let Some(slot) = tap.slot(l) else {
            return Ok(());
        };
        let x = if l == self.mixers.len() {
            self.head.input()
        } else {
            &self.rows.x
        };
        tap.enter(self.cx.gpu.stream(), slot, x, 1)
    }

    /// Layer `l`'s mixer and its residual add, into the block's input row.
    fn mix(&mut self, l: usize) -> Result<(), GpuError> {
        let (cx, n) = (self.cx, self.hidden());
        let Rows {
            x, mixed, ffn_inp, ..
        } = &mut *self.rows;
        let run = RunRows {
            x,
            // The captured chain serves every position, so its score pass spans the context.
            at: index::At {
                pos: &self.words.pos,
                n_keys: &self.words.n_keys,
                keys: self.ctx,
                m: 1,
            },
            counts: &self.words.listed,
            cs: &self.words.cs,
        };
        let layer = (&self.mixers[l], &mut self.stores[l], l);
        let sites = Sites::Step { acts: self.acts };
        cx.run(layer, run, (sites, None), self.s, mixed)?;
        let stream = cx.gpu.stream();
        if let Some(taps) = self.taps.as_deref_mut() {
            taps.mixed(stream, (l, 0, 1), mixed)?;
            if matches!(self.mixers[l], Mixer::Csa(_)) {
                taps.lists(stream, (l, 0, 1), &self.s.index.lists)?;
            }
        }
        cx.gpu.elem().enqueue_add(stream, x, mixed, n, ffn_inp)
    }

    /// Layer `l`'s row tapped as it left it.
    fn leave(&mut self, l: usize) -> Result<(), GpuError> {
        let out = dest(&mut self.rows.x, self.head, (l, self.mixers.len()));
        match self.taps.as_deref_mut() {
            Some(taps) => {
                let picks = self.kinds[l].host_leg().then(|| self.ffn.route_ids());
                taps.out(self.cx.gpu.stream(), (l, 1), out, picks)
            }
            None => Ok(()),
        }
    }
}

impl<'a, R: RouterEntry> LayerProgram for Step<'a, R> {
    type Port = StepLeg<'a, HostRun>;

    fn host_leg(&self, at: At) -> bool {
        self.kinds[at.layer].host_leg()
    }

    fn front(&mut self, port: &mut Self::Port, at: At) -> Result<(), GpuError> {
        let l = at.layer;
        self.enter(l)?;
        self.mix(l)?;
        let (gpu, w, hidden) = (self.cx.gpu, self.cx.w, self.hidden());
        if self.kinds[l].host_leg() {
            let x1 = &self.rows.ffn_inp;
            shared_routed::front(gpu, w, self.ffn, x1, (port.hybrid(), l))?;
            let read = (port.hybrid().boundary().normed(), self.ffn.route_ids());
            return routed_collect::routed(gpu, l, read, (hidden, R::N_USED, R::N_EXPERT));
        }
        let Rows {
            x,
            ffn_inp,
            xn,
            delta,
            ..
        } = &mut *self.rows;
        let out = dest(x, self.head, (l, self.mixers.len()));
        shared_routed::dense(gpu, w, self.ffn, l, (ffn_inp, xn, delta), out)?;
        routed_collect::dense(gpu, l, xn, hidden)?;
        self.leave(l)
    }

    fn shadow(&mut self, port: &mut Self::Port, at: At) -> Result<(), GpuError> {
        let l = at.layer;
        if !self.kinds[l].host_leg() {
            return Ok(());
        }
        let x1 = &self.rows.ffn_inp;
        let boundary = port.hybrid().boundary();
        shared_routed::shadow(self.cx.gpu, self.cx.w, self.ffn, x1, (boundary, l))
    }

    fn back(&mut self, port: &mut Self::Port, at: At) -> Result<(), GpuError> {
        let l = at.layer;
        if !self.kinds[l].host_leg() {
            return Ok(());
        }
        let out = dest(&mut self.rows.x, self.head, (l, self.mixers.len()));
        shared_routed::back(self.cx.gpu, self.ffn, port.hybrid(), l, out)?;
        self.leave(l)?;
        port.hybrid().row_enqueued(l, 0)
    }

    fn end(&mut self, _unit: usize) -> Result<(), GpuError> {
        self.enter(self.mixers.len())?;
        self.head.enqueue(self.cx.gpu, self.cx.w)
    }
}
