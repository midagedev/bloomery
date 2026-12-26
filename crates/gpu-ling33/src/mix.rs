//! A layer's mixer over a run of rows in position order, one row for a step and up to
//! [`MIX_ROWS`](model::arch::ling33::batch::MIX_ROWS) for a prompt unit: the same launches over the same
//! stores, the projections alone the step's or the batch's ([`SiteRows`]). A verify's rows
//! ([`crate::draft::pass`]) run the step's gemvs over the rows as columns, and leave a delta layer's state
//! where it stands, each row a record beside it.
//!
//! - A delta layer ([`Mixer::Kda`]) runs the common KDA mixer over its recurrent store.
//! - A latent layer ([`Mixer::Csa`]) projects, appends its cached rows, lists the rows its indexer keeps
//!   ([`crate::index`]) and attends them ([`latent_roped`](bloomery_gpu::arch::latent_roped)).

use std::ops::Range;

use bloomery_gpu::arch::hybrid::{Acts, GqaCx};
use bloomery_gpu::arch::latent_roped::{
    Listed, RopedCx, RopedDims, RopedKernels, RopedRows, RopedSites,
};
use bloomery_gpu::arch::rows_kit::RowsKit;
use bloomery_gpu::arch::site_rows::{ColSites, SiteRows, StepSites, UnitForms, UnitSites};
use bloomery_gpu::flash_gqa::FlashGqaKernels;
use bloomery_gpu::gemm::Gemm32Kernels;
use bloomery_gpu::heads_gemm::HeadRowsKernels;
use bloomery_gpu::linear::LinearKernels;
use bloomery_gpu::linear::kda_book::{self, KdaRows, KdaStore, Lane};
use bloomery_gpu::linear::kda_records::{KdaRecords, RecordArgs, RecordKernels};
use bloomery_gpu::linear::kda_sites::{self, KdaSites};
use bloomery_gpu::linear::mixer_kda::{KdaDims, KdaSeq};
use bloomery_gpu::site::KGemvKernels;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, KvStage, RoomTensor, stage_pays};
use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::ling33::batch;

use crate::index::{self, At, IdxDims, IdxKernels, IdxRows, IndexStore};
use crate::tensors::{Idx, Mixer};

const WHAT: &str = "ling33 mixer";

// The flash widths the plan's prompt reserve repeats, held to the kernels' own.
const _: () = assert!(batch::FLASH_SEGMENTS as usize == bloomery_gpu::flash_gqa::SEGMENTS);
const _: () = assert!(batch::SEG_KEYS as usize == bloomery_gpu::flash::MMA_SEG_KEYS);
const _: () = assert!(batch::ATTN_ROWS == bloomery_gpu::arch::latent_roped::ATTN_ROWS);

/// The mixers' kernels beyond the `Gpu`'s own.
pub(crate) struct Kernels {
    pub roped: RopedKernels,
    pub index: IdxKernels,
    pub linear: LinearKernels,
    pub kgemv: KGemvKernels,
    pub g32: Gemm32Kernels,
    copy: HeadRowsKernels,
    /// Read by [`GqaCx`], which every site takes; no launch here runs it.
    gqa: FlashGqaKernels,
}

impl Kernels {
    /// Load-time only. `stacks`: some latent layer reads its values off a stack of the heads.
    pub(crate) fn load(gpu: &Gpu, stacks: bool) -> Result<Kernels, GpuError> {
        let ctx = gpu.context();
        Ok(Kernels {
            roped: RopedKernels::load(gpu, stacks)?,
            index: IdxKernels::load(gpu)?,
            linear: LinearKernels::load(ctx)?,
            kgemv: KGemvKernels::load(gpu)?,
            g32: Gemm32Kernels::load(ctx)?,
            copy: HeadRowsKernels::load(ctx)?,
            gqa: FlashGqaKernels::load(ctx)?,
        })
    }
}

/// What a layer keeps of the sequence.
pub(crate) enum Store {
    Kda(KdaStore),
    /// The cached rows by position, in a room, and the indexer's.
    Csa {
        latent: RoomTensor<u16>,
        index: IndexStore,
    },
}

impl Store {
    /// The bytes the plan's position terms count of the store.
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Store::Kda(k) => k.bytes(),
            Store::Csa { latent, index } => latent.buf().num_bytes() + index.bytes(),
        }
    }

    /// The bytes no position's reach decides: all but the cached rows, whose room backs its pages as the
    /// sequence grows.
    pub(crate) fn fixed_bytes(&self) -> usize {
        match self {
            Store::Kda(k) => k.bytes(),
            Store::Csa { index, .. } => index.bytes() + index.ring_bytes(),
        }
    }

    /// The raw index rows' bytes.
    pub(crate) fn ring_bytes(&self) -> usize {
        match self {
            Store::Kda(_) => 0,
            Store::Csa { index, .. } => index.ring_bytes(),
        }
    }
}

/// The rows between the launches of one mixer run.
pub(crate) struct Scratch {
    pub roped: RopedRows,
    pub index: IdxRows,
    pub kda: KdaRows,
}

impl Scratch {
    pub(crate) fn new(stream: &CudaStream, d: &Dims, rows: usize) -> Result<Scratch, GpuError> {
        Ok(Scratch {
            roped: RopedRows::new(stream, &d.roped, rows, d.stacks)?,
            index: IdxRows::new(stream, &d.index, rows)?,
            kda: KdaRows::new(stream, &d.kda, rows)?,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        self.roped.bytes() + self.index.bytes() + self.kda.bytes()
    }
}

/// The widths of both mixers.
#[derive(Clone, Copy)]
pub(crate) struct Dims {
    pub roped: RopedDims,
    pub index: IdxDims,
    pub kda: KdaDims,
    /// Some latent layer reads its values off a stack of the heads.
    pub stacks: bool,
}

/// What every run is launched with.
#[derive(Clone, Copy)]
pub(crate) struct Cx<'a> {
    pub gpu: &'a Gpu,
    pub w: &'a Weights,
    pub k: &'a Kernels,
    pub d: &'a Dims,
    pub lane: &'a Lane,
    /// Every position's rope row.
    pub table: &'a DeviceBuffer<f32>,
}

/// A run's rows: the layer's input, the rows' positions and their live key counts, the rows their lists
/// hold and their rope rows.
#[derive(Clone, Copy)]
pub(crate) struct RunRows<'a> {
    pub x: &'a DeviceBuffer<f32>,
    pub at: At<'a>,
    pub counts: &'a DeviceBuffer<u32>,
    pub cs: &'a DeviceBuffer<f32>,
}

/// How a run's projections go.
pub(crate) enum Sites<'a> {
    /// A step's row, a gemv each.
    Step { acts: &'a mut Acts },
    /// A batch's, a GEMM each.
    Unit {
        forms: &'a mut UnitForms,
        stage: &'a mut [DeviceBuffer<f32>; 3],
        /// Every score of a launch's rows.
        scores: &'a mut DeviceBuffer<f32>,
    },
    /// A pass's unit's, a gemv each with the rows as its columns.
    Cols {
        acts: &'a mut Acts,
        kit: RowsKit<'a>,
        /// Every score of the rows.
        scores: &'a mut DeviceBuffer<f32>,
        /// A verify's, of its delta layers; `None` of a pass whose every row is kept, which runs those by
        /// [`Cx::deltas`].
        records: Option<Records<'a>>,
    },
}

/// How a verify unit leaves a delta layer's rows: records beside the state, which stands at `from`.
pub(crate) struct Records<'a> {
    pub kernels: &'a RecordKernels,
    /// The layer's; `None` of a latent layer.
    pub rows: Option<&'a mut KdaRecords>,
    pub from: &'a DeviceBuffer<u32>,
    /// Whether the rows before the unit's stand, so the launch writes their state back.
    pub commit: bool,
}

/// The card copy a unit's runs read a layer's cached rows from where pages of them lie on the host: the
/// walk's layer it is keyed by, and the unit's first position and rows.
pub(crate) struct Copied<'a> {
    pub stage: &'a mut KvStage<u16>,
    pub unit: (usize, usize),
}

fn other_mixers(l: usize) -> GpuError {
    GpuError::shape(WHAT, format!("layer {l}: a store of the other mixer's"))
}

impl Cx<'_> {
    fn gqa<'a>(&'a self) -> GqaCx<'a> {
        GqaCx {
            what: WHAT,
            gpu: self.gpu,
            w: self.w,
            kgemv: &self.k.kgemv,
            g32: &self.k.g32,
            flash: &self.k.gqa,
            mma: false,
            out_gate: None,
            hidden: self.d.roped.hidden,
            eps: self.d.roped.eps,
            n_kv: 1,
            ctx: self.d.index.ctx,
        }
    }

    /// Layer `l`'s mixer over the run `r`, its store read and written in place, its update into `out`.
    pub(crate) fn run(
        &self,
        (mixer, store, l): (&Mixer, &mut Store, usize),
        r: RunRows<'_>,
        (sites, copied): (Sites<'_>, Option<Copied<'_>>),
        s: &mut Scratch,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        match (mixer, store) {
            (Mixer::Kda(k), Store::Kda(st)) => {
                let bufs = s.kda.lend((r.x, r.at.pos), out);
                let at = (l, r.at.m, &self.d.kda);
                match sites {
                    Sites::Step { acts } => {
                        let st = self.lane.state(st)?;
                        let step = (&self.gqa(), acts);
                        kda_book::step(step, &self.k.linear, (k, at), st, bufs)
                    }
                    Sites::Cols {
                        acts, kit, records, ..
                    } => {
                        const RECORDS: &str = "a delta layer's records";
                        let records = records.ok_or(GpuError::state(WHAT, RECORDS))?;
                        let (stamped, ring) = st.stamped()?;
                        let kept = records.rows.ok_or(GpuError::state(WHAT, RECORDS))?;
                        let (kernels, from, commit) =
                            (records.kernels, records.from, records.commit);
                        let (stream, shape) = (self.gpu.stream(), self.d.kda.shape);
                        let at = (l, &self.d.kda, r.at.m);
                        kda_sites::rows_with(&self.gqa(), kit, acts, k, at, ring, bufs, |b| {
                            let rows = RecordArgs {
                                qkv: b.conv,
                                beta: b.beta,
                                decay: b.decay,
                                from,
                                pos: b.pos,
                                shape,
                                m: r.at.m,
                                commit,
                                fault: b.fault,
                                o: b.o,
                            };
                            kernels.enqueue(stream, rows, stamped, kept)
                        })
                    }
                    Sites::Unit { forms, stage, .. } => {
                        let st = self.lane.state(st)?;
                        let mut rows = self.unit(forms);
                        let copy = (&self.k.copy, stage);
                        kda_book::unit(&mut rows, &self.k.linear, copy, (k, at), st, bufs)
                    }
                }
            }
            (Mixer::Csa(c), Store::Csa { latent, index }) => {
                let layer = (&c.0, &c.1, l);
                let s = (&mut s.roped, &mut s.index);
                match sites {
                    Sites::Step { acts } => {
                        let mut rows = StepSites {
                            cx: self.gqa(),
                            acts,
                            fused: &self.k.roped.fused,
                        };
                        self.latent(&mut rows, layer, r, (latent, index), (None, None), s, out)
                    }
                    Sites::Cols {
                        acts, kit, scores, ..
                    } => {
                        let mut rows = ColSites {
                            cx: self.gqa(),
                            acts,
                            kit,
                        };
                        let wide = (Some(scores), None);
                        self.latent(&mut rows, layer, r, (latent, index), wide, s, out)
                    }
                    Sites::Unit { forms, scores, .. } => {
                        let mut rows = self.unit(forms);
                        let wide = (Some(scores), copied);
                        self.latent(&mut rows, layer, r, (latent, index), wide, s, out)
                    }
                }
            }
            _ => Err(other_mixers(l)),
        }
    }

    /// Delta layer `l` over the run `r` of several sequences' rows, each sequence's in place over its own store:
    /// the norms and the projections run once over all of them, the conv and the delta step once a sequence.
    pub(crate) fn deltas(
        &self,
        (sites, l): (&KdaSites, usize),
        seqs: Vec<(Range<usize>, &mut Store)>,
        r: RunRows<'_>,
        (acts, kit): (&mut Acts, RowsKit<'_>),
        s: &mut Scratch,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let mut own = Vec::with_capacity(seqs.len());
        for (rows, store) in seqs {
            let Store::Kda(st) = store else {
                return Err(other_mixers(l));
            };
            let st = self.lane.state(st)?;
            own.push(KdaSeq { rows, st });
        }
        let bufs = s.kda.lend((r.x, r.at.pos), out);
        let at = (l, &self.d.kda, r.at.m);
        kda_sites::rows_seqs(&self.gqa(), kit, acts, sites, at, own, bufs)
    }

    fn unit<'a>(&'a self, forms: &'a mut UnitForms) -> UnitSites<'a> {
        UnitSites {
            what: WHAT,
            gpu: self.gpu,
            w: self.w,
            g32: &self.k.g32,
            eps: self.d.roped.eps,
            forms,
        }
    }

    /// A latent layer's run ([module doc](self)).
    #[allow(
        clippy::too_many_arguments,
        reason = "the layer, its rows, its stores, its scratch and its output"
    )]
    fn latent(
        &self,
        rows: &mut impl SiteRows,
        (a, idx, l): (&RopedSites, &Idx, usize),
        r: RunRows<'_>,
        (cache, index): (&mut RoomTensor<u16>, &mut IndexStore),
        (scores, copied): (Option<&mut DeviceBuffer<f32>>, Option<Copied<'_>>),
        (b, ib): (&mut RopedRows, &mut IdxRows),
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (d, m) = (self.d, r.at.m);
        let fault = self.gpu.layer_sink(l)?;
        let cx = RopedCx {
            what: WHAT,
            gpu: self.gpu,
            w: self.w,
            k: &self.k.roped,
            d: &d.roped,
        };
        let input = vec![
            (&idx.key, index::INDEX_ROW, &mut ib.key),
            (&idx.proj, d.index.heads, &mut ib.w),
        ];
        let query = vec![(&idx.q_b, d.index.heads * d.index.d, &mut ib.q)];
        cx.project(rows, (a, l, m), r.x, b, (input, query))?;
        cx.append((a, m), (r.at.pos, r.cs), b, fault, cache)?;
        let kernels = (self.gpu, self.w, &self.k.index);
        let of = (idx, l, &d.index);
        index::list(kernels, of, self.table, r.at, index, scores, ib)?;
        let listed = Listed {
            list: &ib.lists,
            counts: r.counts,
            stride: d.index.listed(),
        };
        let staged = match copied {
            Some(c) => c.holds(cache, (l, r.at.keys), d.index.listed())?,
            None => None,
        };
        match staged {
            Some(stage) => cx.attend((a, l, m), r.cs, (stage, listed), b, fault)?,
            None => cx.attend((a, l, m), r.cs, (cache, listed), b, fault)?,
        }
        cx.output(rows, (a, l, m), b, fault, out)
    }
}

impl<'a> Copied<'a> {
    /// The card copy of layer `l`'s rows `cache` through `end`, where the run that appended the last of them
    /// ends: made by a unit's first run where pages of them lie on the host and the unit's lists name more
    /// rows than the copy brings over, then brought what each run wrote. `None` where the run reads the rows
    /// where they are.
    fn holds(
        self,
        cache: &RoomTensor<u16>,
        (l, end): (usize, usize),
        listed: usize,
    ) -> Result<Option<&'a KvStage<u16>>, GpuError> {
        let Copied { stage, unit } = self;
        let (at, rows) = unit;
        if !stage.holds(l) && !stage_pays(cache, at + rows, rows * listed) {
            return Ok(None);
        }
        stage.bring(l, cache, end, 0..0)?;
        Ok(Some(stage))
    }
}
