//! A visit's attention, one row: the query and key projections of the normed input, the cache row
//! written at the position, a full layer's list on the first walk, and the latent attention over the
//! listed cache rows.
//!
//! The two walks differ in two facts, both in [`Walk`]. The first walk writes its cache row at the
//! position and attends the list of its indexer; the second writes behind the context rows, in the
//! ring, and attends the first walk's list joined with the ring's window
//! ([`bloomery_gpu::ring_list`]), a position of both banks counted twice. Each reads its rows in
//! place through the selected flash, so neither gathers.

use bloomery_gpu::arch::hybrid::{Acts, GqaCx, Site};
use bloomery_gpu::flash::{
    FlashGeom, FlashKernels, FlashMergeSelArgs, FlashSelArgs, partials_ms_len, partials_v_len,
};
use bloomery_gpu::flash_gqa::FlashGqaKernels;
use bloomery_gpu::fused::FusedKernels;
use bloomery_gpu::gemm::Gemm32Kernels;
use bloomery_gpu::head_up::{HeadCols, HeadStack, HeadUp, HeadUpKernels};
use bloomery_gpu::index_key::{IndexKeyInputArgs, IndexKeyKernels};
use bloomery_gpu::indexer::{IndexerArgs, IndexerKernels, IndexerScratch};
use bloomery_gpu::model::{Q8_0GemvHeadsArgs, StepKernels};
use bloomery_gpu::site::{Form, KGemvKernels};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{DeviceTensor, FaultSink, Gpu, GpuError, RoomTensor};
use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::glm_loop::place;

use crate::body::{STEP, Shape};
use crate::tensors::{Idx, Layer};

// The flash widths the plan's prompt reserve repeats, held to the kernels' own.
const _: () = assert!(place::FLASH_SEGMENTS as usize == bloomery_gpu::flash_gqa::SEGMENTS);
const _: () = assert!(place::SEG_KEYS as usize == bloomery_gpu::flash::MMA_SEG_KEYS);

/// The kernels an attention half launches beyond the `Gpu`'s own.
pub(crate) struct Kernels {
    pub(crate) fused: FusedKernels,
    pub(crate) flash: FlashKernels,
    pub(crate) index_key: IndexKeyKernels,
    pub(crate) indexer: IndexerKernels,
    pub(crate) step: StepKernels,
    pub(crate) kgemv: KGemvKernels,
    pub(crate) g32: Gemm32Kernels,
    /// Read by [`GqaCx`], which every [`Site`] takes; no launch here runs it.
    pub(crate) gqa: FlashGqaKernels,
    /// Loaded where a layer reads its `attn_v_b` as a stack of the heads.
    pub(crate) up: Option<HeadUpKernels>,
}

/// A full layer's index keys, one a context position in a room, and the list its last step picked.
pub(crate) struct IndexStore {
    pub keys: RoomTensor<u16>,
    pub list: DeviceBuffer<u32>,
}

/// A stored layer's stores: the first walk's cache rows by position in a room ([`crate::rooms`]), then
/// the second walk's ring.
pub(crate) struct LayerStore {
    pub latent: RoomTensor<u16>,
    pub index: Option<IndexStore>,
}

/// The attention's step buffers.
pub(crate) struct Scratch {
    xn: DeviceBuffer<f32>,
    /// The query latent, projected and normed.
    qa: DeviceBuffer<f32>,
    qr: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    q_rope: DeviceBuffer<f32>,
    /// The flash rows, `[q_rope | absorbed]` a head.
    q_cur: DeviceBuffer<f32>,
    kv_a: DeviceBuffer<f32>,
    kv_s: DeviceBuffer<f32>,
    kvr: DeviceBuffer<f32>,
    qi: DeviceBuffer<f32>,
    wi: DeviceBuffer<f32>,
    kidx: DeviceBuffer<f32>,
    scores: IndexerScratch,
    part_v: DeviceBuffer<f32>,
    part_ms: DeviceBuffer<f32>,
    att: DeviceBuffer<f32>,
    /// `att` as a stack of the heads reads it ([`Shape::head_stacks`]).
    v_cols: Option<HeadCols>,
    av: DeviceBuffer<f32>,
    /// Each head's roped tail as `(source, destination)` values of the flash rows.
    rope_move: (DeviceBuffer<u32>, DeviceBuffer<u32>),
}

/// The step's words, written by the refresh and read by every launch that takes them.
pub(crate) struct Words {
    pub pos: DeviceBuffer<u32>,
    /// The cache row of the position on the second walk.
    pub ring_row: DeviceBuffer<u32>,
    /// The rows a first-walk list holds, `min(pos + 1, top_k)`.
    pub listed: DeviceBuffer<u32>,
    /// `[pos + 1, top_k]`, the indexer's pair.
    pub ints: DeviceBuffer<u32>,
    /// The position's rope row, and its bits as the score pass reads them.
    pub cs: DeviceBuffer<f32>,
    pub cs_bits: DeviceBuffer<u32>,
}

/// Which bank a visit writes and what it attends.
#[derive(Clone, Copy)]
pub(crate) enum Walk<'a> {
    /// The row at the position, over the list of stored layer `lister`.
    First { lister: usize },
    /// The row in the ring, over `list` with its count `live`, `stride` cells wide.
    Second {
        list: &'a DeviceBuffer<u32>,
        live: &'a DeviceBuffer<u32>,
        stride: usize,
    },
}

/// What an attention half is launched with.
pub(crate) struct Cx<'a> {
    pub gpu: &'a Gpu,
    pub w: &'a Weights,
    pub k: &'a Kernels,
    pub sh: Shape,
    pub words: &'a Words,
}

impl Kernels {
    pub(crate) fn load(gpu: &Gpu, sh: &Shape) -> Result<Kernels, GpuError> {
        let ctx = gpu.context();
        Ok(Kernels {
            fused: FusedKernels::load(ctx)?,
            flash: FlashKernels::load(ctx)?,
            index_key: IndexKeyKernels::load(ctx)?,
            indexer: IndexerKernels::with_shape(ctx, sh.idx_heads, sh.idx_d, sh.rope)?,
            step: StepKernels::load(ctx)?,
            kgemv: KGemvKernels::load(gpu)?,
            g32: Gemm32Kernels::load(ctx)?,
            gqa: FlashGqaKernels::load(ctx)?,
            up: sh
                .head_stacks
                .then(|| HeadUpKernels::load(gpu))
                .transpose()?,
        })
    }

    /// The heads' latent outputs `x` of `rows` rows through `stack` into `y`, for layer `l`.
    pub(crate) fn stack_up(
        &self,
        (gpu, w, sh): (&Gpu, &Weights, &Shape),
        (stack, l): (&HeadStack, usize),
        (x, rows, cols): (&DeviceBuffer<f32>, usize, Option<&mut HeadCols>),
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (Some(up), Some(cols)) = (&self.up, cols) else {
            return Err(GpuError::State {
                what: STEP,
                missing: "the kernels and columns of a value projection read as a stack",
            });
        };
        up.enqueue(gpu, (w, stack), cols, (x, rows, sh.head_v, l), fault, y)
    }
}

impl LayerStore {
    pub(crate) fn bytes(&self) -> usize {
        let index = self.index.as_ref().map_or(0, |i| i.keys.buf().num_bytes());
        self.latent.buf().num_bytes() + index
    }
}

impl Words {
    pub(crate) fn new(stream: &CudaStream, sh: &Shape) -> Result<Words, GpuError> {
        Ok(Words {
            pos: DeviceBuffer::zeroed(stream, 1)?,
            ring_row: DeviceBuffer::zeroed(stream, 1)?,
            listed: DeviceBuffer::zeroed(stream, 1)?,
            ints: DeviceBuffer::zeroed(stream, 2)?,
            cs: DeviceBuffer::zeroed(stream, sh.rope)?,
            cs_bits: DeviceBuffer::zeroed(stream, sh.rope)?,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        let ints = [&self.pos, &self.ring_row, &self.listed, &self.ints];
        ints.into_iter().map(DeviceBuffer::num_bytes).sum::<usize>()
            + self.cs.num_bytes()
            + self.cs_bits.num_bytes()
    }
}

impl Scratch {
    /// The buffers of one row, the flash partials at the second walk's list, the wider of the two.
    pub(crate) fn new(stream: &CudaStream, sh: &Shape) -> Result<Scratch, GpuError> {
        let z = |n: usize| -> Result<DeviceBuffer<f32>, GpuError> {
            Ok(DeviceBuffer::zeroed(stream, n)?)
        };
        let (row, queries) = (sh.latent + sh.rope, sh.heads * sh.head_k);
        let (src, dst): (Vec<u32>, Vec<u32>) = (0..sh.heads)
            .flat_map(|h| {
                (0..sh.rope).map(move |j| {
                    let from = (h + 1) * sh.head_k - sh.rope + j;
                    (from as u32, (h * row + j) as u32)
                })
            })
            .unzip();
        Ok(Scratch {
            xn: z(sh.hidden)?,
            qa: z(sh.q_lora)?,
            qr: z(sh.q_lora)?,
            q: z(queries)?,
            q_rope: z(queries)?,
            q_cur: z(sh.heads * row)?,
            kv_a: z(row)?,
            kv_s: z(row)?,
            kvr: z(row)?,
            qi: z(sh.idx_heads * sh.idx_d)?,
            wi: z(sh.idx_heads)?,
            kidx: z(sh.idx_d)?,
            scores: IndexerScratch::new(stream, 1, sh.ctx)?,
            part_v: z(partials_v_len(sh.heads, sh.joined()))?,
            part_ms: z(partials_ms_len(sh.heads, sh.joined()))?,
            att: z(sh.heads * sh.latent)?,
            v_cols: sh.head_cols(stream, 1)?,
            av: z(sh.heads * sh.head_v)?,
            rope_move: (
                DeviceBuffer::from_host(stream, &src)?,
                DeviceBuffer::from_host(stream, &dst)?,
            ),
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        let rows = [
            &self.xn,
            &self.qa,
            &self.qr,
            &self.q,
            &self.q_rope,
            &self.q_cur,
            &self.kv_a,
            &self.kv_s,
            &self.kvr,
            &self.qi,
            &self.wi,
            &self.kidx,
            &self.part_v,
            &self.part_ms,
            &self.att,
            &self.av,
        ];
        rows.into_iter().map(DeviceBuffer::num_bytes).sum::<usize>()
            + self.scores.device_bytes()
            + self.v_cols.as_ref().map_or(0, HeadCols::device_bytes)
            + self.rope_move.0.num_bytes()
            + self.rope_move.1.num_bytes()
    }
}

impl<'a> Cx<'a> {
    fn site_cx(&self) -> GqaCx<'a> {
        GqaCx {
            what: STEP,
            gpu: self.gpu,
            w: self.w,
            kgemv: &self.k.kgemv,
            g32: &self.k.g32,
            flash: &self.k.gqa,
            mma: false,
            out_gate: None,
            hidden: self.sh.hidden,
            eps: self.sh.eps,
            n_kv: 1,
            ctx: self.sh.ctx,
        }
    }

    /// `y = rms_norm(x)` of `sites`' input, with its q8_1 form in the same launch where one of them
    /// reads it, so the sites of one row share one quantization ([`Cx::project`]).
    fn norm(
        &self,
        acts: &mut Acts,
        sites: &[&Site],
        (x, gain, y): (&DeviceBuffer<f32>, &str, &mut DeviceBuffer<f32>),
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let (stream, eps) = (self.gpu.stream(), self.sh.eps);
        let gain = self.w.f32_buf(STEP, gain)?;
        match sites.iter().find(|s| s.reads() == Form::Q8x128) {
            Some(site) => {
                let act = acts.q8_1_at(STEP, site.k(), 1)?;
                self.k
                    .fused
                    .enqueue_norm_quant(stream, x, gain, eps, act, y, fault)
            }
            None => {
                let n = y.len();
                self.gpu
                    .elem()
                    .enqueue_rms_norm(stream, x, gain, eps, n, 1, y)
            }
        }
    }

    /// `y = W · x` of `site`, `x` the row [`Cx::norm`] left last at this width.
    fn project(
        &self,
        acts: &mut Acts,
        (site, l): (&Site, usize),
        x: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let cx = self.site_cx();
        if site.reads() == Form::Q8x128 {
            crate::collect::site(self.gpu, site, x, 1)?;
            let act = acts.q8_1_at(STEP, site.k(), 1)?;
            site.kgemv(&cx, act, l, y)
        } else {
            site.project(&cx, acts, l, x, y)
        }
    }

    /// Stored layer `l`'s attention of the row `x` on `walk`, its output into `out`; the residual
    /// add is the caller's.
    pub(crate) fn attend(
        &self,
        acts: &mut Acts,
        (a, l, walk): (&Layer, usize, Walk<'_>),
        stores: &mut [LayerStore],
        s: &mut Scratch,
        (x, out): (&DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
    ) -> Result<(), GpuError> {
        let fault = self.gpu.layer_sink(l)?;
        let idx = match walk {
            Walk::First { .. } => a.idx.as_ref(),
            Walk::Second { .. } => None,
        };
        self.project_row(acts, (a, l), idx, s, x, fault)?;
        let row_word = match walk {
            Walk::First { .. } => &self.words.pos,
            Walk::Second { .. } => &self.words.ring_row,
        };
        self.append(a, row_word, &mut stores[l].latent, s, fault)?;
        if let Some(idx) = idx {
            let store = stores[l].index.as_mut().ok_or_else(|| GpuError::State {
                what: STEP,
                missing: "a full layer's index store",
            })?;
            self.list(idx, store, s, fault)?;
        }
        let (list, counts, stride) = match walk {
            Walk::First { lister } => {
                let store = stores[lister]
                    .index
                    .as_ref()
                    .ok_or_else(|| GpuError::State {
                        what: STEP,
                        missing: "the lists of the layer a visit reads",
                    })?;
                (&store.list, &self.words.listed, self.sh.top_k)
            }
            Walk::Second { list, live, stride } => (list, live, stride),
        };
        self.absorb(a, s)?;
        self.flash(&stores[l].latent, (list, counts, stride), s, fault)?;
        self.values((a, l), s, fault)?;
        // The heads' values are this site's own row, which no norm quantized.
        a.o.project(&self.site_cx(), acts, l, &s.av, out)
    }

    /// The normed input's projections, the normed query latent and its heads.
    fn project_row(
        &self,
        acts: &mut Acts,
        (a, l): (&Layer, usize),
        idx: Option<&Idx>,
        s: &mut Scratch,
        x: &DeviceBuffer<f32>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let mut reads = vec![&a.q_a, &a.kv_a];
        reads.extend(idx.iter().flat_map(|i| [&i.k, &i.proj]));
        self.norm(acts, &reads, (x, &a.attn_norm, &mut s.xn), fault)?;
        self.project(acts, (&a.q_a, l), &s.xn, &mut s.qa)?;
        self.project(acts, (&a.kv_a, l), &s.xn, &mut s.kv_a)?;
        if let Some(i) = idx {
            self.project(acts, (&i.k, l), &s.xn, &mut s.kidx)?;
            self.project(acts, (&i.proj, l), &s.xn, &mut s.wi)?;
        }
        let mut reads = vec![&a.q_b];
        reads.extend(idx.map(|i| &i.q_b));
        self.norm(acts, &reads, (&s.qa, &a.q_a_norm, &mut s.qr), fault)?;
        self.project(acts, (&a.q_b, l), &s.qr, &mut s.q)?;
        if let Some(i) = idx {
            self.project(acts, (&i.q_b, l), &s.qr, &mut s.qi)?;
        }
        Ok(())
    }

    /// The projected latent normed and its rope part turned, stored at `row_word`'s row.
    fn append(
        &self,
        a: &Layer,
        row_word: &DeviceBuffer<u32>,
        cache: &mut DeviceTensor<u16>,
        s: &mut Scratch,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let sh = &self.sh;
        self.k.fused.enqueue_kv_norm_rope_append_fmt(
            self.gpu.stream(),
            &s.kv_a,
            self.w.f32_buf(STEP, &a.kv_a_norm)?,
            &self.words.cs,
            row_word,
            sh.eps,
            sh.latent,
            sh.rope,
            1,
            &mut s.kv_s,
            &mut s.kvr,
            cache,
            fault,
            sh.kv,
        )
    }

    /// The row's index key stored at its position, then the list of the positions it scores highest.
    fn list(
        &self,
        idx: &Idx,
        store: &mut IndexStore,
        s: &mut Scratch,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let (stream, sh, words) = (self.gpu.stream(), &self.sh, self.words);
        self.k.index_key.enqueue_index_key_input(
            stream,
            IndexKeyInputArgs {
                x: &s.kidx,
                gain: self.w.f32_buf(STEP, &idx.k_norm_w)?,
                bias: self.w.f32_buf(STEP, &idx.k_norm_b)?,
                pos: &words.pos,
                cs: &words.cs,
                eps: sh.idx_eps,
                n_dims: sh.rope,
                m: 1,
                cache: &mut store.keys,
                fault,
            },
        )?;
        self.k.indexer.enqueue(
            stream,
            IndexerArgs {
                q: &s.qi,
                w: &s.wi,
                ints: &words.ints,
                n_vis_at: 0,
                top_k_at: 1,
                tables: &words.cs_bits,
                rope_at: 0,
                rope_stride: sh.rope,
                keys: &store.keys,
                tokens: 1,
                scratch: &mut s.scores,
                list: &mut store.list,
                stride: sh.top_k,
            },
        )
    }

    /// The flash rows: each head's roped values, then its unrotated ones absorbed into the latent.
    fn absorb(&self, a: &Layer, s: &mut Scratch) -> Result<(), GpuError> {
        let (stream, sh) = (self.gpu.stream(), &self.sh);
        self.gpu.elem().enqueue_rope(
            stream,
            &s.q,
            &self.words.cs,
            sh.rope,
            (sh.heads * sh.head_k / sh.rope) as u32,
            1,
            &mut s.q_rope,
        )?;
        let (qs, d) = self.w.q8_planes(STEP, &a.k_b)?;
        self.k.step.enqueue_q8_0_gemv_heads(
            stream,
            Q8_0GemvHeadsArgs {
                qs,
                d,
                x: &s.q,
                rows_per_head: sh.latent,
                x_head_stride: sh.head_k,
                y_head_stride: sh.latent + sh.rope,
                y_off: sh.rope,
                y: &mut s.q_cur,
            },
        )?;
        let (from, to) = &s.rope_move;
        self.k.step.enqueue_gather(
            stream,
            &s.q_rope,
            from,
            to,
            sh.heads * sh.rope,
            &mut s.q_cur,
        )
    }

    /// The latent attention over the cache rows `list` names, one softmax over its `counts[0]` rows.
    fn flash(
        &self,
        cache: &DeviceTensor<u16>,
        (list, counts, stride): (&DeviceBuffer<u32>, &DeviceBuffer<u32>, usize),
        s: &mut Scratch,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let (stream, sh) = (self.gpu.stream(), &self.sh);
        self.k.flash.enqueue_flash_latent_mma_sel_fmt(
            stream,
            FlashSelArgs {
                q: &s.q_cur,
                kv: cache,
                list,
                counts,
                stride,
                kq_scale: 1.0 / (sh.head_k as f32).sqrt(),
                geom: FlashGeom {
                    tokens: 1,
                    heads: sh.heads,
                    rope_dims: sh.rope,
                    latent_dims: sh.latent,
                },
                part_v: &mut s.part_v,
                part_ms: &mut s.part_ms,
                fault,
            },
            sh.kv,
        )?;
        self.k.flash.enqueue_flash_merge_sel(
            stream,
            FlashMergeSelArgs {
                counts,
                stride,
                tokens: 1,
                heads: sh.heads,
                latent_dims: sh.latent,
                part_v: &s.part_v,
                part_ms: &s.part_ms,
                y: &mut s.att,
            },
        )
    }

    /// Each head's latent output up-projected to its values.
    fn values(
        &self,
        (a, l): (&Layer, usize),
        s: &mut Scratch,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let sh = &self.sh;
        let planes = match &a.v_b {
            HeadUp::Planes(name) => name,
            HeadUp::Sel(stack) => {
                return self.k.stack_up(
                    (self.gpu, self.w, sh),
                    (stack, l),
                    (&s.att, 1, s.v_cols.as_mut()),
                    fault,
                    &mut s.av,
                );
            }
        };
        let (qs, d) = self.w.q8_planes(STEP, planes)?;
        self.k.step.enqueue_q8_0_gemv_heads(
            self.gpu.stream(),
            Q8_0GemvHeadsArgs {
                qs,
                d,
                x: &s.att,
                rows_per_head: sh.head_v,
                x_head_stride: sh.latent,
                y_head_stride: sh.head_v,
                y_off: 0,
                y: &mut s.av,
            },
        )
    }
}
