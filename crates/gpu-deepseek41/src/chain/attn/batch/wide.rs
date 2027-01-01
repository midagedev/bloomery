//! A block's projections over a whole prompt batch, on the grouped GEMM: the
//! front of a bulk pass's layers.
//!
//! The sub-block launches ([`super::sub_pre`], [`super::sub_post`]) read a
//! weight once for each eight columns. The GEMM reads it once for each tile
//! of 64, and writes its rows token-major, so a projection is one launch and
//! no copy. In order, over the block's tokens at once: the attention norm and
//! its q8_1 form, q_a and the latent projection, q_a's norm and its q8_1
//! form, q_b and the tail rope; then the position-ordered stage a sub-block
//! at a time, as on the default path ([`super::block_rows`]); then the
//! inverse rope, the heads' q8_1 form, wo_a — its groups the experts of a
//! stack, a slot a token and group — its q8_1 form and wo_b.
//!
//! It takes the layers whose five projections are K-quant row streams, q_a and
//! the latent projection each Q8_0 as well ([`WideWeights::of`], on the 32-value
//! GEMM over the normed rows' q8 form); any other runs the default path. A
//! layer that owns a compressor or runs an indexer keeps the default path's
//! stage a chunk at a time, and the default launches of those projections
//! alone, over the wide norm's rows a sub-block at a time ([`side`]).
//!
//! **Bits.** The norms, the q8_1 forms, the ropes and the position-ordered
//! stage are the default path's. A projection's integer block sums are the
//! default gemv's; their f32 sum runs over the blocks in ascending order
//! (`bloomery_gpu::gemm`'s numeric contract) where the gemv folds partial
//! sums. A Q5_K projection reads its input in q8_1, as the other K-quants do,
//! and a Q8_0 one its q8 form, 32 values a scale, where their gemvs read it in
//! f32.

use crate::chain::glue::WideEngram;
use bloomery_gpu::gemm::{
    Gemm32Args, Gemm32Kernels, Gemm32Weight, GemmAct, GemmAct32, GemmArgs, GemmInput, GemmKernels,
    GemmRoute, GemmWeight,
};
use model::arch::deepseek41::batch::BulkFront;

use super::*;
use bloomery_gpu::TensorWindow;
use bloomery_gpu::elem::{EmbedSb, Q3kRows};
use bloomery_gpu::host::bulk::Rooms;

/// One projection's rows in a K-quant row stream: the type, the stream, the
/// byte its first row is at and the rows.
#[derive(Clone, Copy)]
struct Rows<'w> {
    ty: GemmWeight,
    w: &'w DeviceTensor<u32>,
    at: usize,
    rows: usize,
}

impl<'w> Rows<'w> {
    /// The rows `r0 .. r0 + rows`, of `k` values each, of a Q3_K row join: its
    /// rows of whole 256-value super-blocks stand back to back.
    fn of_join(w: &'w DeviceTensor<u32>, k: usize, r0: usize, rows: usize) -> Rows<'w> {
        Rows {
            ty: GemmWeight::Q3K,
            w,
            at: r0 * (k / 256 * Q3kRows::BYTES),
            rows,
        }
    }

    /// The rows as a tensor of their own.
    fn window(&self) -> Result<TensorWindow<'_, u32>, GpuError> {
        DeviceTensor::window_of(self.w.buf(), self.at, self.rows, self.w.cols())
    }
}

/// A projection of the normed input: a K-quant row stream, or Q8_0 planes.
#[derive(Clone, Copy)]
enum NormedRows<'w> {
    Stream(Rows<'w>),
    Q8_0 {
        qs: &'w DeviceTensor<u32>,
        d: &'w DeviceTensor<u16>,
    },
}

/// One of the indexer's projections: its rows of a Q3_K join, or a tensor in
/// its own format.
#[derive(Clone, Copy)]
enum IndexRows<'w> {
    Join(Rows<'w>),
    Own(Dense<'w>),
}

/// Which of a layer's projections is in a format its GEMM here does not read.
pub(super) type NotWide = fn(&Names) -> &str;

/// A layer's projections as the GEMM decodes them.
pub(super) struct WideWeights<'w> {
    q_a: NormedRows<'w>,
    kv: NormedRows<'w>,
    q_b: Rows<'w>,
    out_a: Rows<'w>,
    out_b: Rows<'w>,
    /// On an indexer layer, its projections of the normed input and of q_a's
    /// norm.
    index: Option<[IndexRows<'w>; 2]>,
}

impl<'w> WideWeights<'w> {
    /// The projections of the layer whose tensors are `t`, or the first of the
    /// five that is in a format its GEMM here does not read.
    pub(super) fn of(t: &LayerTensors<'w>, d: &Dims) -> Result<WideWeights<'w>, NotWide> {
        let q_a_miss: NotWide = |n| &n.q_a;
        let kv_miss: NotWide = |n| &n.kv;
        let q_b_miss: NotWide = |n| &n.q_b;
        let out_a_miss: NotWide = |n| &n.out_a;
        let out_b_miss: NotWide = |n| &n.out_b;
        let whole = |p: Dense<'w>| {
            p.grouped().map(|(ty, w)| Rows {
                ty,
                w,
                at: 0,
                rows: w.rows(),
            })
        };
        let normed = |p: Dense<'w>| match p {
            Dense::Q8_0 { qs, d } => Some(NormedRows::Q8_0 { qs, d }),
            p => whole(p).map(NormedRows::Stream),
        };
        let (own, q_rows) = (d.q_lora_rank + d.head_dim, d.n_head * d.head_dim);
        let (q_a, kv, index_w) = match t.qkv {
            Qkv::Joint(w) => {
                let part = |r0, rows| Rows::of_join(w, d.n_embd, r0, rows);
                (
                    NormedRows::Stream(part(0, d.q_lora_rank)),
                    NormedRows::Stream(part(d.q_lora_rank, d.head_dim)),
                    (t.qkv_rows > own).then(|| IndexRows::Join(part(own, t.qkv_rows - own))),
                )
            }
            Qkv::Parts { q_a, kv } => (
                normed(q_a).ok_or(q_a_miss)?,
                normed(kv).ok_or(kv_miss)?,
                t.index_w.map(IndexRows::Own),
            ),
        };
        let (q_b, index_q) = match t.query {
            Query::Joint(w) => {
                let part = |r0, rows| Rows::of_join(w, d.q_lora_rank, r0, rows);
                (
                    part(0, q_rows),
                    Some(IndexRows::Join(part(q_rows, t.q_rows - q_rows))),
                )
            }
            Query::Parts { q_b, index_q } => {
                (whole(q_b).ok_or(q_b_miss)?, index_q.map(IndexRows::Own))
            }
        };
        Ok(WideWeights {
            q_a,
            kv,
            q_b,
            out_a: whole(t.out_a).ok_or(out_a_miss)?,
            out_b: whole(t.out_b).ok_or(out_b_miss)?,
            index: index_w.zip(index_q).map(|(w, q)| [w, q]),
        })
    }
}

/// The wide projections over up to a batch's tokens ([`BulkFront`]): what a load
/// keeps beside the prompt batch, and in a call their rows
/// ([`WideProj::open`]).
pub struct WideProj {
    front: BulkFront,
    gemm: GemmKernels,
    /// The 32-value GEMM: a Q8_0 q_a and latent projection, and the engram step.
    g32: Gemm32Kernels,
    /// The one-expert table, and wo_a's: slot `t·groups + g` on expert `g`.
    /// Beside each, the tokens it was last filled for.
    dense: GemmRoute,
    dense_n: usize,
    heads: GemmRoute,
    heads_n: usize,
    heads_ids: DeviceBuffer<u32>,
    rows: Option<WideRows>,
}

/// A call's rows of the wide projections: views of its room, every one written
/// before it is read.
pub(super) struct WideRows {
    normed: DeviceBuffer<f32>,
    normed_act: GemmAct,
    /// The normed rows' q8 form, which a Q8_0 projection of them reads.
    normed_q8: GemmAct32,
    q_a: DeviceBuffer<f32>,
    q_a_normed: DeviceBuffer<f32>,
    q_a_act: GemmAct,
    pub(super) kv: DeviceBuffer<f32>,
    pub(super) q: DeviceBuffer<f32>,
    pub(super) y: DeviceBuffer<f32>,
    y_act: GemmAct,
    wo_a: DeviceBuffer<f32>,
    wo_a_act: GemmAct,
    /// The engram step's, where the model has a site: the gathered rows' q8 and
    /// q8_1 forms, which a Q8_0 and a K-quant projection read, and the gates. Its other buffers are the projections', which no
    /// step holds across the engram's.
    engram: Option<(GemmAct32, GemmAct, DeviceBuffer<f32>)>,
}

const NO_ROWS: GpuError = GpuError::State {
    what: WHAT_BATCH,
    missing: "the wide projections' rows (WideProj::open)",
};

impl WideProj {
    /// The tables `front` sizes, on `gpu`. Load-time only.
    pub fn new(gpu: &Gpu, front: &BulkFront) -> Result<WideProj, GpuError> {
        let stream = gpu.stream();
        let (t, g) = (front.tokens, front.groups);
        let ids: Vec<u32> = (0..t)
            .flat_map(|_| 0..u32::try_from(g).unwrap_or(u32::MAX))
            .collect();
        Ok(WideProj {
            front: *front,
            gemm: GemmKernels::load(gpu.context())?,
            g32: Gemm32Kernels::load(gpu.context())?,
            dense: GemmRoute::new(stream, t, 1)?,
            dense_n: 0,
            heads: GemmRoute::new(stream, t * g, g)?,
            heads_n: 0,
            heads_ids: DeviceBuffer::from_host(stream, &ids)?,
            rows: None,
        })
    }

    /// Cut a call's rows from `room`, the call's until [`WideProj::close`].
    pub fn open(&mut self, room: &mut Rooms) -> Result<(), GpuError> {
        let front = &self.front;
        let (t, g) = (front.tokens, front.groups);
        self.rows = Some(WideRows {
            normed: room.take(t * front.n_embd)?,
            q_a: room.take(t * front.q_lora)?,
            q_a_normed: room.take(t * front.q_lora)?,
            kv: room.take(t * front.latent)?,
            q: room.take(t * front.q_values())?,
            y: room.take(t * front.y_values())?,
            wo_a: room.take(t * front.wo_a_values())?,
            normed_act: GemmAct::cut(room, t, front.n_embd)?,
            q_a_act: GemmAct::cut(room, t, front.q_lora)?,
            y_act: GemmAct::cut(room, t * g, front.heads / g)?,
            wo_a_act: GemmAct::cut(room, t, g * front.o_lora)?,
            normed_q8: GemmAct32::cut(room, t, front.n_embd)?,
            engram: (front.engram > 0)
                .then(|| {
                    Ok::<_, GpuError>((
                        GemmAct32::cut(room, t, front.engram)?,
                        GemmAct::cut(room, t, front.engram)?,
                        room.take(t * front.streams)?,
                    ))
                })
                .transpose()?,
        });
        Ok(())
    }

    /// Let go of the rows. The room's next user follows every launch over
    /// them.
    pub fn close(&mut self) {
        self.rows = None;
    }

    pub(super) fn held(&mut self) -> Result<&mut WideRows, GpuError> {
        self.rows.as_mut().ok_or(NO_ROWS)
    }

    /// Device bytes the load keeps.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.dense.bytes() + self.heads.bytes() + self.heads_ids.num_bytes()
    }

    /// The scratch of an engram step over `n` tokens, its table filled for
    /// them, and the launches that took. Refused by name: a model with no
    /// site, more tokens than the buffers hold.
    pub(crate) fn engram(
        &mut self,
        stream: &CudaStream,
        n: usize,
        fault: FaultSink,
    ) -> Result<(WideEngram<'_>, u64), GpuError> {
        let filled = self.fill_dense(stream, n, fault)?;
        let r = self.rows.as_mut().ok_or(NO_ROWS)?;
        let Some((q8, q8_1, gate)) = r.engram.as_mut() else {
            return Err(GpuError::State {
                what: WHAT_BATCH,
                missing: "the engram step's buffers: the model names no site",
            });
        };
        Ok((
            WideEngram {
                g32: &self.g32,
                gemm: &self.gemm,
                route: &self.dense,
                x: &mut r.wo_a,
                q8,
                q8_1,
                kv: &mut r.q,
                kn: &mut r.y,
                gate,
            },
            u64::from(filled),
        ))
    }

    /// The one-expert table filled for `n` tokens; whether it took a launch.
    fn fill_dense(
        &mut self,
        stream: &CudaStream,
        n: usize,
        fault: FaultSink,
    ) -> Result<bool, GpuError> {
        if self.dense_n == n {
            return Ok(false);
        }
        self.dense_n = 0;
        self.gemm
            .enqueue_route_dense(stream, n, &mut self.dense, fault)?;
        self.dense_n = n;
        Ok(true)
    }

    /// Both tables filled for `n` tokens, where they are not.
    fn fill(&mut self, cx: &BatchCx<'_>, n: usize, ent: &mut Entries<'_>) -> Result<(), GpuError> {
        let stream = cx.gpu.stream();
        *ent.0 += u64::from(self.fill_dense(stream, n, cx.fault)?);
        if self.heads_n != n {
            self.heads_n = 0;
            ent.one(self.gemm.enqueue_route(
                stream,
                &self.heads_ids,
                n * self.front.groups,
                &mut self.heads,
                cx.fault,
            ))?;
            self.heads_n = n;
        }
        Ok(())
    }
}

/// The projection `p` of `act`'s columns under `route` into `y`, a slot's rows
/// after another's.
fn project(
    (gemm, stream): (&GemmKernels, &CudaStream),
    p: Rows<'_>,
    act: &GemmAct,
    (route, input): (&GemmRoute, GemmInput),
    y: &mut DeviceBuffer<f32>,
    ent: &mut Entries<'_>,
) -> Result<(), GpuError> {
    let w = p.window()?;
    ent.one(gemm.enqueue_gemm(
        stream,
        GemmArgs {
            ty: p.ty,
            w: &w,
            rows_per_expert: p.rows / route.n_experts(),
            act,
            route,
            input,
            y,
        },
    ))
}

/// The input of a one-expert table: a slot a token.
const TOKEN: GemmInput = GemmInput::Shared { top_k: 1 };

/// The block's launches before its position-ordered stage (module doc), over
/// the batch's tokens `ts .. te`: the latent rows and the roped query heads,
/// token-major from the block's first token.
pub(super) fn pre(
    cx: &BatchCx<'_>,
    b: &AttnBatch,
    p: &mut WideProj,
    w: &WideWeights<'_>,
    fold_in: &DeviceBuffer<f32>,
    (ts, te): (usize, usize),
    ent: &mut Entries<'_>,
) -> Result<(), GpuError> {
    let (d, t, gpu, stream) = (cx.d, cx.t, cx.gpu, cx.gpu.stream());
    let n = te.saturating_sub(ts);
    if n == 0 || n > p.front.tokens {
        return Err(GpuError::Shape {
            what: WHAT_BATCH,
            detail: format!("a block of {n} tokens in buffers of {}", p.front.tokens),
        });
    }
    p.fill(cx, n, ent)?;
    let WideProj {
        gemm,
        g32,
        dense,
        rows,
        ..
    } = p;
    let r = rows.as_mut().ok_or(NO_ROWS)?;
    let x = span(WHAT_BATCH, fold_in, ts * d.n_embd, n * d.n_embd)?;
    ent.one(
        gpu.elem()
            .enqueue_rms_norm(stream, &x, t.norm, d.eps, d.n_embd, n, &mut r.normed),
    )?;
    // The normed rows in each form one of the two projections reads.
    let read = [w.q_a, w.kv];
    if read.iter().any(|p| matches!(p, NormedRows::Stream(_))) {
        ent.one(gpu.enqueue_quantize_gemm(&r.normed, n, &mut r.normed_act, cx.fault))?;
    }
    if read.iter().any(|p| matches!(p, NormedRows::Q8_0 { .. })) {
        ent.one(g32.enqueue_quantize_gemm32(stream, &r.normed, n, &mut r.normed_q8, cx.fault))?;
    }
    let by_token = (&*dense, TOKEN);
    let k = (&*gemm, stream);
    for (p, rows, y) in [
        (w.q_a, d.q_lora_rank, &mut r.q_a),
        (w.kv, d.head_dim, &mut r.kv),
    ] {
        match p {
            NormedRows::Stream(p) => project(k, p, &r.normed_act, by_token, y, ent)?,
            NormedRows::Q8_0 { qs, d } => ent.one(g32.enqueue_gemm32(
                stream,
                Gemm32Args {
                    w: Gemm32Weight::Q8_0Plane { qs, d },
                    rows_per_expert: rows,
                    act: &r.normed_q8,
                    route: dense,
                    input: TOKEN,
                    y,
                },
            ))?,
        }
    }
    ent.one(gpu.elem().enqueue_rms_norm(
        stream,
        &r.q_a,
        t.q_a_norm,
        d.eps,
        d.q_lora_rank,
        n,
        &mut r.q_a_normed,
    ))?;
    ent.one(gpu.enqueue_quantize_gemm(&r.q_a_normed, n, &mut r.q_a_act, cx.fault))?;
    project(k, w.q_b, &r.q_a_act, by_token, &mut r.q, ent)?;
    let table = batch_table(&b.tables, b.table_dims(), cx.set, cx.lp.tables.0, ts..te)?;
    ent.one(
        cx.k.rope
            .enqueue_rope_tail(stream, &mut r.q, &table, heads(d, n)),
    )
}

/// Sub-block `sb`'s projections that a compressor and an indexer read, of the
/// rows [`pre`] left from the batch's token `t0` on: the default path's
/// launches ([`super::sub_pre`]) and layouts, the indexer's rows alone in
/// theirs.
pub(super) fn side(
    cx: &BatchCx<'_>,
    b: &mut AttnBatch,
    p: &WideProj,
    w: &WideWeights<'_>,
    sb: &Range<usize>,
    t0: usize,
    ent: &mut Entries<'_>,
) -> Result<(), GpuError> {
    let (d, t) = (cx.d, cx.t);
    let p = p.rows.as_ref().ok_or(NO_ROWS)?;
    let (ts, te) = (cx.token(sb.start), cx.token(sb.end));
    let (o, n) = (ts - t0, te - ts);
    let groups = cx.groups(sb)?;
    let at = count_at(n, b.normed_acts.len().min(b.q_a_acts.len()))?;
    let normed = span(WHAT_BATCH, &p.normed, o * d.n_embd, n * d.n_embd)?;
    let quantize = |x: &DeviceBuffer<f32>, act: &mut Q8Act| {
        cx.gpu.enqueue_quantize_q8_1_cols(x, act, n, cx.layer)
    };
    let joins = |r: &IndexRows<'_>| matches!(r, IndexRows::Join(_));
    if t.source.is_some() || w.index.as_ref().is_some_and(|[w, _]| joins(w)) {
        ent.one(quantize(&normed, &mut b.normed_acts[at]))?;
    }
    if let Some(st) = &t.source {
        let bufs = CompBufs {
            raw: &mut b.comp_raw,
            comp: &mut b.comp,
            acts: &mut b.normed_acts,
            sub: b.sub,
        };
        comp_rows(cx, st, &normed, bufs, sb, (groups, at), ent)?;
    }
    let Some([index_w, index_q]) = &w.index else {
        return Ok(());
    };
    let q_a = span(
        WHAT_BATCH,
        &p.q_a_normed,
        o * d.q_lora_rank,
        n * d.q_lora_rank,
    )?;
    if joins(index_q) {
        ent.one(quantize(&q_a, &mut b.q_a_acts[at]))?;
    }
    let query = indexer::HEADS * indexer::HEAD_DIM;
    for (rows, of, x, k, acts, y) in [
        (
            index_w,
            indexer::HEADS,
            &normed,
            d.n_embd,
            &mut b.normed_acts,
            &mut b.raw_qkv,
        ),
        (
            index_q,
            query,
            &q_a,
            d.q_lora_rank,
            &mut b.q_a_acts,
            &mut b.raw_q,
        ),
    ] {
        match rows {
            IndexRows::Join(r) => {
                let r = r.window()?;
                ent.one(cx.gpu.enqueue_gemv_q3k_groups(&r, &acts[at], groups, y))?;
            }
            IndexRows::Own(own) => {
                let part = RowsPart {
                    total_rows: of,
                    r0: 0,
                    rows: of,
                };
                project_chunked(cx, *own, k, x, acts, sb, part, y, ent)?;
            }
        }
    }
    Ok(())
}

/// The block's launches after its position-ordered stage (module doc), over
/// the batch's tokens `ts .. te`, into the sub-layer's output.
pub(super) fn post(
    cx: &BatchCx<'_>,
    b: &mut AttnBatch,
    p: &mut WideProj,
    w: &WideWeights<'_>,
    (ts, te): (usize, usize),
    ent: &mut Entries<'_>,
) -> Result<(), GpuError> {
    let (d, gpu, stream) = (cx.d, cx.gpu, cx.gpu.stream());
    let n = te - ts;
    let WideProj {
        front,
        gemm,
        dense,
        heads: by_group,
        rows,
        ..
    } = p;
    let r = rows.as_mut().ok_or(NO_ROWS)?;
    let table = batch_table(&b.tables, b.table_dims(), cx.set, cx.lp.tables.1, ts..te)?;
    ent.one(
        cx.k.rope
            .enqueue_rope_tail(stream, &mut r.y, &table, heads(d, n)),
    )?;
    drop(table);
    ent.one(gpu.enqueue_quantize_gemm(&r.y, n * front.groups, &mut r.y_act, cx.fault))?;
    let k = (&*gemm, stream);
    project(
        k,
        w.out_a,
        &r.y_act,
        (&*by_group, GemmInput::PerSlot),
        &mut r.wo_a,
        ent,
    )?;
    ent.one(gpu.enqueue_quantize_gemm(&r.wo_a, n, &mut r.wo_a_act, cx.fault))?;
    let mut out = span_mut(WHAT_BATCH, &mut b.out, ts * d.n_embd, n * d.n_embd)?;
    project(k, w.out_b, &r.wo_a_act, (&*dense, TOKEN), &mut out, ent)
}
