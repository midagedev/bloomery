//! One token's walk of the trunk, a layer of the walk a visit: the visit's attention, then its dense
//! block whole or its routed block around the host leg, and the head after the last. A visit names
//! its stored layer, which owns the weights, the stores, the slot map's row and the host service, so
//! the host serves a looped layer once a visit.
//!
//! A walk of the loop opens before its first visit (the row kept and the walk's gate read off it)
//! and commits after its last. The second walk's lists are joined where the lister changes, so a
//! list several visits read is made once.

use bloomery_gpu::arch::hybrid::Acts;
use bloomery_gpu::damp_gate::{DampEnterArgs, DampExitArgs};
use bloomery_gpu::head::Head;
use bloomery_gpu::host::StepLeg;
use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::ring_list::RingListArgs;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError};
use bloomery_gpu_deepseek41::{routed_collect, shared_routed};
use cuda_core::DeviceBuffer;
use models::Visit;
use runtime::layer::Layer as LayerKind;
use runtime::sched::{self, At, LayerProgram, Overlap, PortKind};

use crate::attn::{Cx, LayerStore, Scratch, Walk};
use crate::body::{Body, LoopParts, Rows, STEP};
use crate::ffn::{N_EXPERT, N_USED, Routed};
use crate::taps::Taps;
use crate::tensors::Layer;

/// The step's chain into `head`.
pub(crate) fn enqueue(
    gpu: &Gpu,
    w: &Weights,
    body: &mut Body,
    head: &mut Head,
) -> Result<(), GpuError> {
    let mut port = StepLeg::new(gpu.stream(), &mut body.shell.hybrid);
    let mut program = Step {
        cx: Cx {
            gpu,
            w,
            k: &body.k,
            sh: body.sh,
            words: &body.words,
        },
        visits: &body.visits,
        listers: &body.listers,
        joins: &body.joins,
        kinds: &body.kinds,
        layers: &body.layers,
        stores: &mut body.stores,
        looped: &body.looped,
        acts: &mut body.acts,
        s: &mut body.s,
        rows: &mut body.rows,
        ffn: &mut body.ffn,
        taps: body.taps.as_mut(),
        head,
    };
    let steps = Overlap {
        units: 1,
        cols: 1,
        port: PortKind::Step,
    };
    sched::walk(steps, program.visits.len(), &mut port, &mut program)
}

struct Step<'a> {
    cx: Cx<'a>,
    visits: &'a [Visit],
    listers: &'a [usize],
    joins: &'a [bool],
    kinds: &'a [LayerKind],
    layers: &'a [Layer],
    stores: &'a mut [LayerStore],
    looped: &'a LoopParts,
    acts: &'a mut Acts,
    s: &'a mut Scratch,
    rows: &'a mut Rows,
    ffn: &'a mut Routed,
    taps: Option<&'a mut Taps>,
    head: &'a mut Head,
}

/// Where visit `k` of `n` leaves its row: the head's input after the last, else the running row.
fn dest<'b>(
    x: &'b mut DeviceBuffer<f32>,
    head: &'b mut Head,
    (k, n): (usize, usize),
) -> &'b mut DeviceBuffer<f32> {
    if k + 1 == n { head.input_mut() } else { x }
}

impl Step<'_> {
    fn layer_of(&self, k: usize) -> usize {
        self.visits[k].layer as usize
    }

    /// The running row kept and its damp value made, ahead of a walk's first visit.
    fn enter(&mut self, v: Visit) -> Result<(), GpuError> {
        let l = v.layer as usize;
        if l != self.looped.layers.start {
            return Ok(());
        }
        let (gpu, n) = (self.cx.gpu, self.cx.sh.hidden);
        let gate = &self.looped.gates[v.pass as usize];
        self.looped.damp.enqueue_enter(
            gpu.stream(),
            DampEnterArgs {
                h: &self.rows.x,
                w: self.cx.w.f32_buf(STEP, &gate.w)?,
                b: gate.b,
                n,
                m: 1,
                fault: gpu.layer_sink(l)?,
                x: &mut self.rows.kept,
                beta: &mut self.rows.beta,
            },
        )
    }

    /// Visit `k`'s row tapped as its layer left it, and the walk committed after its last visit.
    fn leave(&mut self, k: usize) -> Result<(), GpuError> {
        let (v, n) = (self.visits[k], self.visits.len());
        let l = v.layer as usize;
        let stream = self.cx.gpu.stream();
        let out = dest(&mut self.rows.x, self.head, (k, n));
        if let Some(taps) = self.taps.as_deref_mut() {
            let picks = self.kinds[l].host_leg().then(|| self.ffn.route_ids());
            taps.visit(stream, (k, 1, self.cx.sh.hidden), out, picks)?;
        }
        if l + 1 != self.looped.layers.end {
            return Ok(());
        }
        self.looped.damp.enqueue_exit(
            stream,
            DampExitArgs {
                x: &self.rows.kept,
                beta: &self.rows.beta,
                n: self.cx.sh.hidden,
                m: 1,
            },
            out,
        )?;
        match self.taps.as_deref_mut() {
            Some(taps) => {
                let walk = (v.pass as usize, 1, self.cx.sh.hidden);
                taps.exit(stream, walk, (&self.rows.beta, out))
            }
            None => Ok(()),
        }
    }

    /// The second walk's list: `lister`'s, joined with the ring's window.
    fn join(&mut self, lister: usize) -> Result<(), GpuError> {
        let (gpu, sh) = (self.cx.gpu, &self.cx.sh);
        let index = self.stores[lister]
            .index
            .as_ref()
            .ok_or_else(|| GpuError::State {
                what: STEP,
                missing: "the lists of the layer a second-walk visit reads",
            })?;
        self.looped.ring.enqueue(
            gpu.stream(),
            RingListArgs {
                list: &index.list,
                counts: &self.cx.words.listed,
                pos: &self.cx.words.pos,
                m: 1,
                top_k: sh.top_k,
                window: sh.window,
                ring: sh.ring,
                fault: gpu.layer_sink(lister)?,
                out: &mut self.rows.joined,
                live: &mut self.rows.live,
            },
        )
    }

    /// Visit `k`'s attention and its residual add, into the block's input row.
    fn attend(&mut self, k: usize) -> Result<(), GpuError> {
        let (v, lister) = (self.visits[k], self.listers[k]);
        let l = v.layer as usize;
        if self.joins[k] {
            self.join(lister)?;
        }
        let Rows {
            x,
            att,
            ffn_inp,
            joined,
            live,
            ..
        } = &mut *self.rows;
        let walk = if v.pass > 0 {
            Walk::Second {
                list: joined,
                live,
                stride: self.cx.sh.joined(),
            }
        } else {
            Walk::First { lister }
        };
        self.cx.attend(
            self.acts,
            (&self.layers[l], l, walk),
            self.stores,
            self.s,
            (x, att),
        )?;
        let gpu = self.cx.gpu;
        gpu.elem()
            .enqueue_add(gpu.stream(), x, att, self.cx.sh.hidden, ffn_inp)
    }
}

impl<'a> LayerProgram for Step<'a> {
    type Port = StepLeg<'a, HostRun>;

    fn host_leg(&self, at: At) -> bool {
        self.kinds[self.layer_of(at.layer)].host_leg()
    }

    fn front(&mut self, port: &mut Self::Port, at: At) -> Result<(), GpuError> {
        let (k, l) = (at.layer, self.layer_of(at.layer));
        self.enter(self.visits[k])?;
        self.attend(k)?;
        let (gpu, w) = (self.cx.gpu, self.cx.w);
        if self.kinds[l].host_leg() {
            let x1 = &self.rows.ffn_inp;
            shared_routed::front(gpu, w, self.ffn, x1, (port.hybrid(), l))?;
            if let Some(taps) = self.taps.as_deref_mut() {
                taps.block_in(gpu.stream(), (k, 1, self.cx.sh.hidden), x1)?;
            }
            let read = (port.hybrid().boundary().normed(), self.ffn.route_ids());
            let dims = (self.cx.sh.hidden, N_USED, N_EXPERT);
            return routed_collect::routed(gpu, l, read, dims);
        }
        let Rows {
            x,
            ffn_inp,
            xn,
            delta,
            ..
        } = &mut *self.rows;
        let out = dest(x, self.head, (k, self.visits.len()));
        shared_routed::dense(gpu, w, self.ffn, l, (ffn_inp, xn, delta), out)?;
        routed_collect::dense(gpu, l, xn, self.cx.sh.hidden)?;
        self.leave(k)
    }

    fn shadow(&mut self, port: &mut Self::Port, at: At) -> Result<(), GpuError> {
        let l = self.layer_of(at.layer);
        if !self.kinds[l].host_leg() {
            return Ok(());
        }
        let x1 = &self.rows.ffn_inp;
        let boundary = port.hybrid().boundary();
        shared_routed::shadow(self.cx.gpu, self.cx.w, self.ffn, x1, (boundary, l))
    }

    fn back(&mut self, port: &mut Self::Port, at: At) -> Result<(), GpuError> {
        let (k, l) = (at.layer, self.layer_of(at.layer));
        if !self.kinds[l].host_leg() {
            return Ok(());
        }
        let out = dest(&mut self.rows.x, self.head, (k, self.visits.len()));
        shared_routed::back(self.cx.gpu, self.ffn, port.hybrid(), l, out)?;
        self.leave(k)?;
        port.hybrid().row_enqueued(l, 0)
    }

    fn end(&mut self, _unit: usize) -> Result<(), GpuError> {
        self.head.enqueue(self.cx.gpu, self.cx.w)
    }
}
