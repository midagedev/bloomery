//! A latent layer's indexer over the rows of one mixer run: each position's raw index key and gate, the
//! pool of `kpool` positions the row completes, every complete pool's score for the row and the list of the
//! cache rows it attends, the best pools' and those of the pool not yet complete.
//!
//! The keys of the pools are kept a pool a row over the context ([`IndexStore::pooled`]); the raw rows only
//! until their pool is complete, in a ring of a run's rows and a pool ([`Hparams::index_ring`]). A row's
//! list is a function of its position's and the pools before it, so a caller may cut a batch into runs.
//!
//! [`Hparams::index_ring`]: model::arch::ling33::hparams::Hparams::index_ring

use bloomery_gpu::kpool::{KpoolKernels, RopedScoreArgs};
use bloomery_gpu::latent::{
    IndexKeyRawArgs, IndexPoolLnRopeArgs, LatentKernels, Rows as IndexRows,
};
use bloomery_gpu::qsa::{QsaKernels, TopkArgs, list_width, pools_for};
use bloomery_gpu::token_major::TokenMajor;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{DeviceTensor, Gpu, GpuError, Window, WindowMut};
use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::ling33::batch::IDX_ROWS;
use model::arch::ling33::hparams::Hparams;

use crate::tensors::Idx;

/// The values of a raw index row: the key, then the gate.
pub(crate) const INDEX_ROW: usize = bloomery_gpu::latent::INDEX_ROW;

/// The indexer's scale on a score: none.
const SCALE: f32 = 1.0;

/// The widths of the indexer's launches.
#[derive(Clone, Copy)]
pub(crate) struct IdxDims {
    pub heads: usize,
    pub d: usize,
    /// The pools a list keeps.
    pub kept: usize,
    pub eps: f32,
    pub ctx: usize,
}

impl IdxDims {
    pub(crate) fn of(hp: &Hparams, ctx: usize) -> IdxDims {
        let ix = &hp.indexer;
        IdxDims {
            heads: ix.heads,
            d: ix.d,
            kept: ix.top_k / ix.kpool,
            eps: ix.norm_eps,
            ctx,
        }
    }

    /// The cells of a row's list.
    pub(crate) fn listed(&self) -> usize {
        list_width(self.kept)
    }
}

/// The indexer's kernels.
pub(crate) struct IdxKernels {
    latent: LatentKernels,
    kpool: KpoolKernels,
    qsa: QsaKernels,
    transpose: TokenMajor,
}

impl IdxKernels {
    pub(crate) fn load(gpu: &Gpu) -> Result<IdxKernels, GpuError> {
        let ctx = gpu.context();
        Ok(IdxKernels {
            latent: LatentKernels::load(ctx)?,
            kpool: KpoolKernels::load(ctx)?,
            qsa: QsaKernels::load(ctx)?,
            transpose: TokenMajor::load(ctx)?,
        })
    }
}

/// What a latent layer's indexer keeps between passes.
pub(crate) struct IndexStore {
    /// The last positions' raw rows, a position at its index modulo the ring.
    pub ring: DeviceTensor<u16>,
    /// A key a pool, over the context.
    pub pooled: DeviceTensor<u16>,
    /// A step's scores of them.
    pub scores: DeviceBuffer<f32>,
}

impl IndexStore {
    pub(crate) fn new(
        stream: &CudaStream,
        (d, ring): (&IdxDims, usize),
    ) -> Result<IndexStore, GpuError> {
        let pools = pools_for(d.ctx);
        Ok(IndexStore {
            ring: DeviceTensor::zeroed(stream, ring, INDEX_ROW)?,
            pooled: DeviceTensor::zeroed(stream, pools, d.d)?,
            scores: DeviceBuffer::zeroed(stream, pools)?,
        })
    }

    /// The bytes that grow with the context, the plan's position term.
    pub(crate) fn bytes(&self) -> usize {
        self.pooled.buf().num_bytes() + self.scores.num_bytes()
    }

    /// The raw rows' bytes, whatever the context.
    pub(crate) fn ring_bytes(&self) -> usize {
        self.ring.buf().num_bytes()
    }
}

/// The indexer's rows between its launches, of a run of up to the rows they were made for.
pub(crate) struct IdxRows {
    /// The raw key and gate, projected.
    pub key: DeviceBuffer<f32>,
    pub q: DeviceBuffer<f32>,
    pub w: DeviceBuffer<f32>,
    /// A launch's queries and weights, a token a column; none where a run is one row, whose column its
    /// row is.
    cols: Option<(DeviceBuffer<f32>, DeviceBuffer<f32>)>,
    /// Each row's list, [`IdxDims::listed`] cells.
    pub lists: DeviceBuffer<u32>,
    /// The lists' lengths of a launch, which [`Hparams::listed_at`] tells the attention.
    n_sel: DeviceBuffer<u32>,
}

impl IdxRows {
    pub(crate) fn new(stream: &CudaStream, d: &IdxDims, rows: usize) -> Result<IdxRows, GpuError> {
        let z = |n: usize| DeviceBuffer::zeroed(stream, n);
        let launch = IDX_ROWS.min(rows);
        let cols = if rows > 1 {
            Some((z(launch * d.heads * d.d)?, z(launch * d.heads)?))
        } else {
            None
        };
        Ok(IdxRows {
            key: z(rows * INDEX_ROW)?,
            q: z(rows * d.heads * d.d)?,
            w: z(rows * d.heads)?,
            cols,
            lists: DeviceBuffer::zeroed(stream, rows * d.listed())?,
            n_sel: DeviceBuffer::zeroed(stream, launch)?,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        let cols = self.cols.as_ref();
        self.key.num_bytes()
            + self.q.num_bytes()
            + self.w.num_bytes()
            + cols.map_or(0, |(q, w)| q.num_bytes() + w.num_bytes())
            + self.lists.num_bytes()
            + self.n_sel.num_bytes()
    }
}

/// The positions of a run's rows and their live key counts, and the most any of them has as the host knows.
#[derive(Clone, Copy)]
pub(crate) struct At<'a> {
    pub pos: &'a DeviceBuffer<u32>,
    pub n_keys: &'a DeviceBuffer<u32>,
    pub keys: usize,
    pub m: usize,
}

/// Layer `l`'s lists of a run's projected rows `b`: the raw rows appended, the pools they complete made,
/// then every row's scores into `scores` and its list, [`IDX_ROWS`] rows a launch.
pub(crate) fn list(
    (gpu, w, k): (&Gpu, &Weights, &IdxKernels),
    (idx, l, d): (&Idx, usize, &IdxDims),
    table: &DeviceBuffer<f32>,
    at: At<'_>,
    store: &mut IndexStore,
    scratch: Option<&mut DeviceBuffer<f32>>,
    b: &mut IdxRows,
) -> Result<(), GpuError> {
    const WHAT: &str = "ling33 index";
    let (stream, fault) = (gpu.stream(), gpu.layer_sink(l)?);
    let IndexStore {
        ring,
        pooled,
        scores,
    } = store;
    let scores = scratch.unwrap_or(scores);
    k.latent.enqueue_index_key_raw_append(
        stream,
        IndexKeyRawArgs {
            rows: IndexRows {
                x: &b.key,
                stride: INDEX_ROW,
                m: at.m,
            },
            k_off: 0,
            g_off: d.d,
            pos: at.pos,
            ctx: d.ctx,
            fault,
            cache: ring,
        },
    )?;
    k.latent.enqueue_index_pool_ln_rope(
        stream,
        IndexPoolLnRopeArgs {
            cache: ring,
            ape: w.f32_buf(WHAT, &idx.ape)?,
            w: w.f32_buf(WHAT, &idx.k_norm)?,
            b: w.f32_buf(WHAT, &idx.k_norm_bias)?,
            table,
            n_keys: at.n_keys,
            eps: d.eps,
            ctx: d.ctx,
            m: at.m,
            fault,
            pooled,
        },
    )?;
    let (index, cells) = (d.heads * d.d, d.listed());
    for t in (0..at.m).step_by(IDX_ROWS) {
        let n = IDX_ROWS.min(at.m - t);
        let word = size_of::<f32>();
        let n_keys = Window::of(at.n_keys, t * word, n)?;
        let q = Window::of(&b.q, t * index * word, n * index)?;
        let heads = Window::of(&b.w, t * d.heads * word, n * d.heads)?;
        let (q, heads): (&DeviceBuffer<f32>, &DeviceBuffer<f32>) = match &mut b.cols {
            Some((cols, weights)) if n > 1 => {
                // The score pass reads a token per column, and the projections write a token per row.
                k.transpose.enqueue(stream, &q, n, index, cols)?;
                k.transpose.enqueue(stream, &heads, n, d.heads, weights)?;
                (cols, weights)
            }
            _ => (&q, &heads),
        };
        k.kpool.enqueue_score_roped(
            stream,
            RopedScoreArgs {
                q,
                w: heads,
                n_keys: &n_keys,
                table,
                pooled,
                heads: d.heads,
                tokens: n,
                ctx: d.ctx,
                keys: at.keys,
                kept: d.kept,
                scale: SCALE,
                fault,
                scores: &mut *scores,
            },
        )?;
        let mut lists = WindowMut::of_mut(&mut b.lists, t * cells * word, n * cells)?;
        // The lower pools of a tie, as torch's CUDA `topk` keeps them.
        k.qsa.enqueue_topk(
            stream,
            TopkArgs {
                n_keys: &n_keys,
                scores: &*scores,
                ctx: d.ctx,
                kept: d.kept,
                width: cells,
                m: n,
                list: &mut lists,
                n_sel: &mut b.n_sel,
            },
        )?;
    }
    Ok(())
}
