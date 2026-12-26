//! The walk of a pass of several rows, a verify's or several sequences': each unit's mixer and residual add,
//! then its dense block whole or its routed block around the host leg, the units one layer apart, and the head
//! over every row after the last.
//!
//! A pass of several sequences differs in the mixer alone. A delta layer's norms and projections run once over
//! the unit's rows, and its conv and delta step once a sequence, over its own store, whose state they leave past
//! its rows. A latent layer runs once a sequence. A sequence whose rows part over the two units has its earlier
//! ones in the first, whose front at a layer runs before the second's.

use std::ops::Range;

use bloomery_gpu::arch::rows_kit::RowsKit;
use bloomery_gpu::draft_taps::DraftTaps;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::StepLeg;
use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, Window, WindowMut};
use bloomery_gpu_deepseek41::shared_routed::cols::UnitAt;
use cuda_core::DeviceBuffer;
use runtime::layer::Layer as LayerKind;
use runtime::sched::{self, At, LayerProgram, Overlap, PortKind};

use super::pass::{Pass, UNITS, UnitBufs, WHAT, widths};
use crate::body::Body;
use crate::ffn::Routed;
use crate::mix::{Cx, Records, Sites, Store};
use crate::tensors::Mixer;

const WORD: usize = size_of::<f32>();

/// Consecutive rows of a pass that are one sequence's, and its stores.
pub(crate) struct SeqRows<'a> {
    pub rows: Range<usize>,
    pub stores: &'a mut [Store],
}

/// Whose the rows of a pass are.
pub(crate) enum Of<'a> {
    /// The live sequence's, each a record a caller may take back.
    Verify,
    /// The live sequence's, where it has any, and the parked ones', every row kept.
    Seqs {
        live: Option<Range<usize>>,
        parked: Vec<SeqRows<'a>>,
    },
}

/// The pass's chain into `head`, a head of the pass's rows.
pub(crate) fn enqueue<R: RouterEntry>(
    gpu: &Gpu,
    w: &Weights,
    body: &mut Body<R>,
    head: &mut Head,
    of: Of<'_>,
) -> Result<(), GpuError> {
    let widths = widths(head.m())?;
    let [a, b] = widths;
    let mut port = StepLeg::of_units(gpu.stream(), &mut body.shell.hybrid, (a, b));
    let pass = body
        .pass
        .as_deref_mut()
        .ok_or(GpuError::state(WHAT, "the verify's buffers"))?;
    let (records, seqs) = match of {
        Of::Verify => {
            let rows = 0..head.m();
            (
                true,
                vec![SeqRows {
                    rows,
                    stores: &mut body.stores,
                }],
            )
        }
        Of::Seqs { live, parked } => {
            let live = live.map(|rows| SeqRows {
                rows,
                stores: &mut body.stores,
            });
            let mut seqs: Vec<SeqRows<'_>> = live.into_iter().chain(parked).collect();
            seqs.sort_by_key(|q| q.rows.start);
            (false, seqs)
        }
    };
    let mut program = Units {
        cx: Cx {
            gpu,
            w,
            k: &body.k,
            d: &body.d,
            lane: &body.lane,
            table: &body.rope.table,
        },
        ctx: body.ctx,
        widths,
        kinds: &body.kinds,
        mixers: &body.mixers,
        seqs,
        records,
        pass,
        ffn: &mut body.ffn,
        // The tap's rows are one sequence's, at consecutive positions.
        tap: body.feat.as_mut().filter(|_| records).map(|f| &mut f.step),
        head,
    };
    let steps = Overlap {
        units: UNITS,
        cols: a.max(b),
        port: PortKind::Step,
    };
    sched::walk(steps, program.mixers.len(), &mut port, &mut program)
}

struct Units<'a, R: RouterEntry> {
    cx: Cx<'a>,
    ctx: usize,
    /// Each unit's rows.
    widths: [usize; UNITS],
    kinds: &'a [LayerKind],
    mixers: &'a [Mixer],
    /// The sequences whose rows the pass holds, in the order of their rows.
    seqs: Vec<SeqRows<'a>>,
    /// Whether the rows are a verify's.
    records: bool,
    pass: &'a mut Pass,
    ffn: &'a mut Routed<R>,
    /// The rows a draft reads.
    tap: Option<&'a mut DraftTaps>,
    head: &'a mut Head,
}

/// Run `write` on where layer `l` of `n` leaves a unit's rows, `len` values: the head's from `at` after the
/// last layer, else the unit's own.
fn leave(
    (unit, head): (&mut UnitBufs, &mut Head),
    (l, n): (usize, usize),
    (at, len): (usize, usize),
    write: impl FnOnce(&mut DeviceBuffer<f32>) -> Result<(), GpuError>,
) -> Result<(), GpuError> {
    if l + 1 < n {
        return write(&mut unit.x);
    }
    let mut rows = WindowMut::of_mut(head.input_mut(), at * WORD, len)?;
    write(&mut rows)
}

/// Rows `r` of `parent`, `n` values a row.
fn part<'a, T>(
    parent: &'a DeviceBuffer<T>,
    r: &Range<usize>,
    n: usize,
) -> Result<Window<'a, T>, GpuError> {
    Window::of(parent, r.start * n * size_of::<T>(), r.len() * n)
}

impl<R: RouterEntry> Units<'_, R> {
    fn hidden(&self) -> usize {
        self.cx.d.roped.hidden
    }

    /// The first row of unit `u` in the pass, and its rows.
    fn rows(&self, u: usize) -> (usize, usize) {
        (self.widths[..u].iter().sum(), self.widths[u])
    }

    /// The head's rows unit `u` writes, in values.
    fn head_span(&self, u: usize) -> (usize, usize) {
        let ((first, m), hidden) = (self.rows(u), self.hidden());
        (first * hidden, m * hidden)
    }

    fn at(&self, at: At) -> UnitAt {
        UnitAt {
            l: at.layer,
            unit: at.unit,
            m: self.widths[at.unit],
        }
    }

    /// Unit `u`'s rows entering layer `l` laid in the draft's tap where it names the layer.
    fn tap(&mut self, l: usize, u: usize) -> Result<(), GpuError> {
        let rows = self.rows(u);
        let Some(tap) = self.tap.as_deref_mut() else {
            return Ok(());
        };
        match tap.slot(l) {
            Some(slot) => tap.enter_at(self.cx.gpu.stream(), slot, &self.pass.units[u].x, rows),
            None => Ok(()),
        }
    }

    /// Unit `u`'s mixer at layer `l` and its residual add, into the block's input rows. A delta layer of a pass
    /// of several sequences runs over all the unit's rows at once, any other run is one sequence's rows.
    fn mix(&mut self, l: usize, u: usize) -> Result<(), GpuError> {
        let ((first, m), n) = (self.rows(u), self.hidden());
        let cx = self.cx;
        let Pass {
            units,
            s,
            mixed,
            ffn_inp,
            acts,
            rows,
            stage,
            scores,
            kernels,
            records,
            ..
        } = &mut *self.pass;
        let unit = &units[u];
        let held = self.seqs.iter_mut().filter_map(|seq| {
            let held = seq.rows.start.max(first)..seq.rows.end.min(first + m);
            let own = held.start.checked_sub(first)?..held.end.checked_sub(first)?;
            (!own.is_empty()).then_some((own, &mut seq.stores[l]))
        });
        // The captured pass serves every position, so its score pass spans the context.
        let keys = self.ctx;
        if let (false, Mixer::Kda(sites)) = (self.records, &self.mixers[l]) {
            let words = unit.words(0..m)?;
            let run = words.run(&unit.x, &unit.cs, (keys, m));
            let kit = RowsKit {
                linear: &cx.k.linear,
                rows,
                stage,
            };
            cx.deltas((sites, l), held.collect(), run, (acts, kit), s, mixed)?;
        } else {
            for (own, store) in held {
                let words = unit.words(own.clone())?;
                let x = part(&unit.x, &own, n)?;
                let cs = part(&unit.cs, &own, cx.d.roped.rope)?;
                let run = words.run(&x, &cs, (keys, own.len()));
                let sites = Sites::Cols {
                    acts: &mut *acts,
                    kit: RowsKit {
                        linear: &cx.k.linear,
                        rows,
                        stage: &mut *stage,
                    },
                    scores: &mut *scores,
                    records: self.records.then_some(Records {
                        kernels,
                        rows: records[l].as_mut(),
                        from: &words.from,
                        commit: u == 0,
                    }),
                };
                let layer = (&self.mixers[l], store, l);
                let mut out = WindowMut::of_mut(mixed, own.start * n * WORD, own.len() * n)?;
                cx.run(layer, run, (sites, None), s, &mut out)?;
            }
        }
        cx.gpu
            .elem()
            .enqueue_add(cx.gpu.stream(), &unit.x, mixed, m * n, ffn_inp)
    }
}

impl<'a, R: RouterEntry> LayerProgram for Units<'a, R> {
    type Port = StepLeg<'a, HostRun>;

    fn host_leg(&self, at: At) -> bool {
        self.kinds[at.layer].host_leg()
    }

    fn front(&mut self, port: &mut Self::Port, at: At) -> Result<(), GpuError> {
        let (l, u) = (at.layer, at.unit);
        self.tap(l, u)?;
        self.mix(l, u)?;
        let (gpu, w, of) = (self.cx.gpu, self.cx.w, self.at(at));
        if self.kinds[l].host_leg() {
            let x1 = &self.pass.ffn_inp;
            return self.ffn.front_cols((gpu, w), of, x1, port.hybrid());
        }
        let (span, n) = (self.head_span(u), self.mixers.len());
        let Pass { units, ffn_inp, .. } = &mut *self.pass;
        let to = (&mut units[u], &mut *self.head);
        leave(to, (l, n), span, |out| {
            self.ffn.dense_cols((gpu, w), of, ffn_inp, out)
        })
    }

    fn shadow(&mut self, port: &mut Self::Port, at: At) -> Result<(), GpuError> {
        if !self.kinds[at.layer].host_leg() {
            return Ok(());
        }
        let (gpu, w, of) = (self.cx.gpu, self.cx.w, self.at(at));
        let boundary = port.hybrid().boundary();
        self.ffn
            .shadow_cols((gpu, w), of, &self.pass.ffn_inp, boundary)
    }

    fn back(&mut self, port: &mut Self::Port, at: At) -> Result<(), GpuError> {
        let (l, u) = (at.layer, at.unit);
        if !self.kinds[l].host_leg() {
            return Ok(());
        }
        let (gpu, of) = (self.cx.gpu, self.at(at));
        let (span, n) = (self.head_span(u), self.mixers.len());
        let to = (&mut self.pass.units[u], &mut *self.head);
        leave(to, (l, n), span, |out| {
            self.ffn.back_cols(gpu, of, port.hybrid(), out)
        })?;
        port.hybrid().row_enqueued(l, u)
    }

    /// The unit's last rows laid in the draft's tap where it names the layer count, and the head over every
    /// row after the last unit's.
    fn end(&mut self, u: usize) -> Result<(), GpuError> {
        let (gpu, n, rows) = (self.cx.gpu, self.mixers.len(), self.rows(u));
        let (at, len) = self.head_span(u);
        if let Some(tap) = self.tap.as_deref_mut()
            && let Some(slot) = tap.slot(n)
        {
            let x = Window::of(self.head.input(), at * WORD, len)?;
            tap.enter_at(gpu.stream(), slot, &x, rows)?;
        }
        if u + 1 == UNITS {
            self.head.enqueue(gpu, self.cx.w)?;
        }
        Ok(())
    }
}
