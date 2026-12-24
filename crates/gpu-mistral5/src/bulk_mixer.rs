//! The two mixers over thousands of rows at once, for a layer-major prompt ([`crate::body::bulk`]):
//! [`super::Mixers`]' launches over the prompt call's borrowed rows ([`BulkRows`]).
//!
//! A GDP block runs its four launches over the whole chunk: the recurrence is sequential in the
//! rows whatever their count, so one call over the chunk is the calls over its parts bit for bit
//! (`gate_mistral5_gdp`, `split` and `short`). An attention block projects the whole chunk, then
//! attends in batches of the mixers' own scratch rows: the indexer's scores are a value a row and
//! position, which a chunk's rows would multiply past any scratch. A row attends to the positions
//! below its own count alone, so the batches change no row.

use super::{
    CachePlanes, GdpConvArgs, GdpDeltaArgs, GqaListArgs, GqaSelArgs, HEAD_256, INDEX_DIM,
    KeyAppendFp8Args, KvAppendQ8Args, Layer, Mixers, ScoreFp8Args, TopkArgs, WordsAt,
};
use bloomery_gpu::{GpuError, Pitched, Window, WindowMut, dtod_2d};
use cuda_core::DeviceBuffer;

use crate::block::bulk::{BulkCx, BulkRows};

const WHAT: &str = "mistral5 bulk mixer";

/// The mixers' widths in a chunk's scratch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MixerWidths {
    pub proj: usize,
    pub channels: usize,
    pub betas: usize,
    pub heads: usize,
    pub gdp_out: usize,
    pub qkv: usize,
    pub att: usize,
}

/// Where a chunk's position words sit: the pass's words and the chunk's first row in them.
#[derive(Clone, Copy)]
pub(crate) struct ChunkWords<'a> {
    pub words: &'a DeviceBuffer<u32>,
    pub at: WordsAt,
    pub off: usize,
}

impl ChunkWords<'_> {
    fn pos(&self, row: usize, n: usize) -> Result<Window<'_, u32>, GpuError> {
        Window::<u32>::of(self.words, (self.at.pos() + self.off + row) * 4, n)
    }
}

impl Mixers {
    /// The scratch widths of these mixers.
    pub(crate) fn bulk_widths(&self) -> MixerWidths {
        let g = self.dims.gdp;
        MixerWidths {
            proj: g.row_width(),
            channels: g.channels(),
            betas: g.betas(),
            heads: g.heads,
            gdp_out: g.out_width(),
            qkv: (self.dims.attn_heads + 2) * HEAD_256,
            att: self.dims.attn_heads * HEAD_256,
        }
    }

    /// Block `cx.b`'s mixer over the chunk's `cx.m` rows of `rows.mixer_in` into `y`.
    pub(crate) fn bulk(
        &mut self,
        cx: &BulkCx<'_>,
        rows: &mut BulkRows,
        words: ChunkWords<'_>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        match self.layers.get(cx.b) {
            Some(Some(Layer::Gdp(_))) => self.bulk_gdp(cx, rows, words, y),
            Some(Some(Layer::Attn(_))) => self.bulk_attn(cx, rows, words, y),
            _ => Err(GpuError::shape(
                WHAT,
                format!("block {} has no mixer", cx.b),
            )),
        }
    }

    fn bulk_gdp(
        &mut self,
        cx: &BulkCx<'_>,
        rows: &mut BulkRows,
        words: ChunkWords<'_>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (gpu, m, shape) = (cx.gpu, cx.m, self.dims.gdp);
        let fault = cx.fault;
        let Some(Some(Layer::Gdp(l))) = self.layers.get_mut(cx.b) else {
            return Err(GpuError::shape(WHAT, format!("block {}: no GDP", cx.b)));
        };
        cx.dense(
            &l.w_in,
            &rows.mixer_in,
            (&mut rows.x, &mut rows.plane),
            &mut rows.proj,
        )?;
        let pos = words.pos(0, m)?;
        self.k.gdp.enqueue_conv_prep(
            gpu.stream(),
            GdpConvArgs {
                shape,
                m,
                x: &rows.proj,
                pitch: shape.row_width(),
                conv_w: &l.conv_w,
                dt_bias: &l.dt_bias,
                ssm_a: &l.ssm_a,
                floor: self.dims.gdp_floor,
                pos: &pos,
                fault,
                qkv: &mut rows.qkv,
                beta: &mut rows.beta,
                decay: &mut rows.decay,
                ring: &mut l.ring,
            },
        )?;
        self.k.gdp.enqueue_delta(
            gpu.stream(),
            GdpDeltaArgs {
                shape,
                m,
                qkv: &rows.qkv,
                beta: &rows.beta,
                decay: &rows.decay,
                x: &rows.proj,
                pitch: shape.row_width(),
                gain: &l.gain,
                eps: self.dims.gdp_eps,
                lane: &l.lane,
                lane_at: 0,
                lanes: 1,
                fault,
                o: &mut rows.o,
                y: &mut rows.yg,
                state: &mut l.state,
                keep: 0,
                rows: &mut l.rows,
            },
        )?;
        cx.dense(&l.w_out, &rows.yg, (&mut rows.yg_x, &mut rows.plane), y)
    }

    /// The cache rows of block `cx.b`'s attention over the chunk's `cx.m` rows of
    /// `rows.mixer_in`, and nothing else of it: the keys, the values and the index keys.
    pub(crate) fn bulk_cache(
        &mut self,
        cx: &BulkCx<'_>,
        rows: &mut BulkRows,
        words: ChunkWords<'_>,
    ) -> Result<(), GpuError> {
        let (gpu, m) = (cx.gpu, cx.m);
        let (stream, fault) = (gpu.stream(), cx.fault);
        let Some(Some(Layer::Attn(l))) = self.layers.get_mut(cx.b) else {
            return Err(GpuError::shape(
                WHAT,
                format!("block {}: no attention", cx.b),
            ));
        };
        let BulkRows {
            mixer_in,
            logits: ikw,
            latent_sum: ik,
            x,
            plane,
            proj,
            o: k,
            yg: v,
            ..
        } = rows;
        cx.dense(&l.qkv, mixer_in, (x, plane), proj)?;
        cx.dense(&l.ikw, mixer_in, (x, plane), ikw)?;
        let qw = self.dims.attn_heads * HEAD_256;
        let (qkv_w, ikw_w) = (qw + 2 * HEAD_256, INDEX_DIM + self.dims.index_heads);
        let cut = |src: &DeviceBuffer<f32>,
                   (src_w, off, w): (usize, usize, usize),
                   dst: &mut DeviceBuffer<f32>|
         -> Result<(), GpuError> {
            dtod_2d(
                stream,
                (src, off * 4),
                (dst, 0),
                Pitched {
                    width: w * 4,
                    rows: m,
                    dev_pitch: src_w * 4,
                    host_pitch: w * 4,
                },
            )
        };
        cut(proj, (qkv_w, qw, HEAD_256), k)?;
        cut(proj, (qkv_w, qw + HEAD_256, HEAD_256), v)?;
        cut(ikw, (ikw_w, 0, INDEX_DIM), ik)?;
        let pos = words.pos(0, m)?;
        self.k.ix.enqueue_key_append(
            stream,
            KeyAppendFp8Args {
                x: ik,
                gain: &l.k_norm[0],
                bias: &l.k_norm[1],
                pos: &pos,
                eps: self.dims.index_eps,
                amax_floor: 0.0,
                ctx: self.ctx,
                m,
                fault,
                rows: &mut l.keys,
            },
        )?;
        self.k.fl.enqueue_kv_append_256_q8(
            stream,
            KvAppendQ8Args {
                k,
                v,
                pos: &pos,
                ctx: self.ctx,
                m,
                fault,
                kq: &mut l.kq,
                kd: &mut l.kd,
                vq: &mut l.vq,
                vd: &mut l.vd,
            },
        )
    }

    fn bulk_attn(
        &mut self,
        cx: &BulkCx<'_>,
        rows: &mut BulkRows,
        words: ChunkWords<'_>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (gpu, m, d) = (cx.gpu, cx.m, self.dims.dim);
        let fault = cx.fault;
        let stream = gpu.stream();
        let Some(Some(Layer::Attn(l))) = self.layers.get_mut(cx.b) else {
            return Err(GpuError::shape(
                WHAT,
                format!("block {}: no attention", cx.b),
            ));
        };
        let s = &mut self.s;
        let (ah, ih) = (self.dims.attn_heads, self.dims.index_heads);
        let (qw, iqw) = (ah * HEAD_256, ih * INDEX_DIM);
        let (qkv_w, ikw_w) = (qw + 2 * HEAD_256, INDEX_DIM + ih);
        // The chunk's projections. The FFN's input rows, the router's scores and the join's sum
        // are free while a block's mixer runs: they take the normed query, the joined key and
        // weight rows and the index queries. The routed rows ([`crate::block::bulk::Routed`]) are
        // not: the host may be reading them.
        cx.dense(
            &l.qkv,
            &rows.mixer_in,
            (&mut rows.x, &mut rows.plane),
            &mut rows.proj,
        )?;
        let BulkRows {
            mixer_in,
            ffn_in: lnq,
            logits: ikw,
            latent_sum: iq,
            x,
            plane,
            proj,
            att_x,
            att: att_rows,
            ..
        } = rows;
        gpu.elem().enqueue_ln_rows(
            stream,
            mixer_in,
            &l.q_norm[0],
            &l.q_norm[1],
            self.dims.index_eps,
            d,
            m,
            fault,
            lnq,
        )?;
        cx.dense(&l.ikw, mixer_in, (x, plane), ikw)?;
        cx.dense(&l.wq_b, lnq, (x, plane), iq)?;
        let mut row = 0;
        while row < m {
            let n = (m - row).min(self.cap);
            let cut = |src: &DeviceBuffer<f32>,
                       (src_w, off, w): (usize, usize, usize),
                       dst: &mut DeviceBuffer<f32>|
             -> Result<(), GpuError> {
                dtod_2d(
                    stream,
                    (src, (row * src_w + off) * 4),
                    (dst, 0),
                    Pitched {
                        width: w * 4,
                        rows: n,
                        dev_pitch: src_w * 4,
                        host_pitch: w * 4,
                    },
                )
            };
            cut(proj, (qkv_w, 0, qw), &mut s.q)?;
            cut(proj, (qkv_w, qw, HEAD_256), &mut s.k)?;
            cut(proj, (qkv_w, qw + HEAD_256, HEAD_256), &mut s.v)?;
            cut(ikw, (ikw_w, 0, INDEX_DIM), &mut s.ik)?;
            cut(ikw, (ikw_w, INDEX_DIM, ih), &mut s.iw)?;
            let iq = Window::<f32>::of(iq, row * iqw * 4, n * iqw)?;
            let pos = words.pos(row, n)?;
            let first = words.off + row;
            let n_sel = Window::<u32>::of(words.words, (words.at.n_sel() + first) * 4, n)?;
            self.k.ix.enqueue_key_append(
                stream,
                KeyAppendFp8Args {
                    x: &s.ik,
                    gain: &l.k_norm[0],
                    bias: &l.k_norm[1],
                    pos: &pos,
                    eps: self.dims.index_eps,
                    amax_floor: 0.0,
                    ctx: self.ctx,
                    m: n,
                    fault,
                    rows: &mut l.keys,
                },
            )?;
            self.k.fl.enqueue_kv_append_256_q8(
                stream,
                KvAppendQ8Args {
                    k: &s.k,
                    v: &s.v,
                    pos: &pos,
                    ctx: self.ctx,
                    m: n,
                    fault,
                    kq: &mut l.kq,
                    kd: &mut l.kd,
                    vq: &mut l.vq,
                    vd: &mut l.vd,
                },
            )?;
            self.k.ix.enqueue_score(
                stream,
                ScoreFp8Args {
                    q: &iq,
                    w: &s.iw,
                    ints: words.words,
                    n_vis_at: words.at.n_vis() + first,
                    top_k_at: words.at.top_k(),
                    keys: &l.keys,
                    rows: self.ctx,
                    tokens: n,
                    q_amax_floor: 0.0,
                    stride: self.width,
                    fault,
                    scratch: &mut s.ix,
                },
            )?;
            self.k.ix.enqueue_topk(
                stream,
                TopkArgs {
                    ints: words.words,
                    n_vis_at: words.at.n_vis() + first,
                    top_k_at: words.at.top_k(),
                    scores: &s.ix.scores,
                    tokens: n,
                    rows: self.ctx,
                    stride: self.width,
                    hist: &mut s.ix.hist,
                    list: &mut s.list,
                },
            )?;
            let mut att = WindowMut::<f32>::of_mut(att_rows, row * qw * 4, n * qw)?;
            self.k.fl.enqueue_pass_256_p16_sel(
                stream,
                GqaSelArgs {
                    attn: GqaListArgs {
                        q: &s.q,
                        kv: CachePlanes::Q8 {
                            kq: &l.kq,
                            kd: &l.kd,
                            vq: &l.vq,
                            vd: &l.vd,
                        },
                        list: &s.list,
                        n_sel: &n_sel,
                        width: self.width,
                        scale: 1.0 / (HEAD_256 as f32).sqrt(),
                        n_kv: 1,
                        ctx: self.ctx,
                        m: n,
                        fault,
                        y: &mut att,
                    },
                    part_v: &mut s.part_v,
                    part_ms: &mut s.part_ms,
                    gate: None,
                },
                ah,
            )?;
            row += n;
        }
        cx.dense(&l.wo, att_rows, (att_x, plane), y)
    }
}
