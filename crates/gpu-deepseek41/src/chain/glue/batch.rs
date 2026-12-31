//! The glue over a chunk of a prompt batch ([`GlueBatch`]): the embedding
//! broadcast and the engram step for up to [`HC_MAX_TOKENS`] consecutive
//! tokens whose rows one image of the batch layout carries. Per token, the
//! launches that read a token's rows out of the image are the step's own
//! ([`enqueue_embed_row`], `TableRows::enqueue`) at that token's offsets;
//! `engram_wkv` runs over the chunk's columns in one launch
//! ([`DenseKernels::enqueue_m`], column c the one-token launch on token c)
//! and its row-major output is copied token-major ([`bloomery_gpu::token_major`]); the
//! key norm, the gate and the fold take the chunk's tokens in one launch
//! each, token by token what their one-token launches write.

use super::*;
use crate::params::put_bytes;
use crate::span::{span, span_mut};
use bloomery_gpu::WindowMut;
use bloomery_gpu::gemm::{
    Gemm32Args, Gemm32Kernels, Gemm32Weight, GemmAct, GemmAct32, GemmArgs, GemmInput, GemmKernels,
    GemmRoute,
};
use bloomery_gpu::hc::HC_MAX_TOKENS;
use bloomery_gpu::token_major::TokenMajor;

const WHAT: &str = "deepseek41 GlueBatch";

/// A chunk's engram scratch and the batch layout's per-token offsets.
pub struct GlueBatch {
    transpose: TokenMajor,
    /// Tokens an image of the batch layout carries.
    tokens: usize,
    /// Per token of the image: its embedding row's first word, and its
    /// engram rows' first byte.
    embd_at: Vec<u32>,
    engram_byte: Vec<usize>,
    /// Per token of a chunk: a site's rows dequantized (`rows · key_len`), and
    /// per token count `m` (index `m − 1`) their q8_1 form.
    x: DeviceBuffer<f32>,
    acts: Vec<Q8Act>,
    /// `engram_wkv`'s output, row-major, then token-major; the normalized
    /// keys; the gates.
    raw: DeviceBuffer<f32>,
    kv: DeviceBuffer<f32>,
    kn: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
}

impl GlueBatch {
    /// Device bytes of the scratch.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        [&self.x, &self.raw, &self.kv, &self.kn, &self.gate]
            .iter()
            .map(|b| b.num_bytes())
            .sum::<usize>()
            + self
                .acts
                .iter()
                .map(|a| q8act_bytes(a.m(), self.x.len() / self.tokens))
                .sum::<usize>()
    }
}

impl Glue {
    /// The chunk scratch for images of `layout`, the batch layout: its tokens
    /// (1..=[`HC_MAX_TOKENS`]) carry each token's rows as this piece's
    /// one-token layout carries them. Load-time or first-batch only.
    pub fn batch(&self, gpu: &Gpu, layout: &ImageLayout) -> Result<GlueBatch, GpuError> {
        let dims = layout.dims();
        let m = dims.tokens;
        let rows_values = self.shape.rows as usize * self.shape.key_len as usize;
        let site_bytes = self.shape.rows as usize * self.shape.row_bytes as usize;
        if !(1..=HC_MAX_TOKENS).contains(&m)
            || dims.n_embd != self.n_embd
            || layout.embd_words() != self.embd_words as usize
            || dims.engram_bytes != self.sites.len() * site_bytes
        {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "images of {m} tokens (1..={HC_MAX_TOKENS}), rows of {} values, {} embedding \
                     words and {} engram bytes a token; the piece reads {}, {} and {}",
                    dims.n_embd,
                    layout.embd_words(),
                    dims.engram_bytes,
                    self.n_embd,
                    self.embd_words,
                    self.sites.len() * site_bytes
                ),
            });
        }
        let embd_at = (0..m)
            .map(|t| launch_u32(WHAT, "embedding word", layout.embd_at(t)))
            .collect::<Result<Vec<_>, _>>()?;
        let engram_byte: Vec<usize> = (0..m).map(|t| 4 * layout.engram_at(t)).collect();
        if self.table.on_half_words() && engram_byte.iter().any(|b| !b.is_multiple_of(2)) {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "a token's {:?} engram rows start off a half word",
                    self.table
                ),
            });
        }
        let stream = gpu.stream();
        let wide = (HC_STREAMS + 1) * ROW;
        Ok(GlueBatch {
            transpose: TokenMajor::load(gpu.context())?,
            tokens: m,
            embd_at,
            engram_byte,
            x: DeviceBuffer::zeroed(stream, m * rows_values)?,
            acts: (1..=m)
                .map(|c| Q8Act::with_k(stream, c, rows_values))
                .collect::<Result<_, _>>()?,
            raw: DeviceBuffer::zeroed(stream, m * wide)?,
            kv: DeviceBuffer::zeroed(stream, m * wide)?,
            kn: DeviceBuffer::zeroed(stream, m * HC_STREAMS * ROW)?,
            gate: DeviceBuffer::zeroed(stream, m * HC_STREAMS)?,
        })
    }

    /// Enqueue the embedding broadcast of the first `m` tokens of the image
    /// `params`: token `t`'s row into its four streams, `streams[4·n·t ..]`,
    /// and into its layer-0 input, `input[n·t ..]`. One launch a token. With
    /// `media`, a media call's, a token it marks takes its row from `media`'s
    /// rows instead — bf16, two to a word with the low half first, row `t`
    /// at word `t · n / 2` — through the bf16 entry, whatever `token_embd`'s
    /// format. `media` is per token of the chunk whether it is a media
    /// position, and the chunk's rows from its first token on.
    /// Asynchronous, allocation-free.
    #[allow(
        clippy::too_many_arguments,
        reason = "the broadcast's image, token count and outputs, and a media call's rows (rust-quality R8)"
    )]
    pub fn enqueue_batch_embed(
        &self,
        gpu: &Gpu,
        b: &GlueBatch,
        params: &DeviceBuffer<u32>,
        m: usize,
        media: Option<(&[bool], &DeviceBuffer<u32>)>,
        streams: &mut DeviceBuffer<f32>,
        input: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Glue::enqueue_batch_embed";
        let n = self.n_embd;
        check_tokens(WHAT, b, m)?;
        need(WHAT, "streams", streams.len(), m * HC_STREAMS * n)?;
        need(WHAT, "input", input.len(), m * n)?;
        if let Some((of, rows)) = media {
            need(WHAT, "media flags", of.len(), m)?;
            need(WHAT, "media rows", rows.len(), m * n / 2)?;
        }
        for (t, &at) in b.embd_at.iter().take(m).enumerate() {
            need(
                WHAT,
                "params",
                params.len(),
                at as usize + self.embd_words as usize,
            )?;
            let mut s = span_mut(WHAT, streams, t * HC_STREAMS * n, HC_STREAMS * n)?;
            let mut x = span_mut(WHAT, input, t * n, n)?;
            // A media position's row is bf16 whatever `token_embd`'s format.
            let (rows, params, at) = match media.filter(|(of, _)| of[t]) {
                Some((_, rows)) => (
                    EmbdRows::Bf16,
                    rows,
                    launch_u32(WHAT, "media row", t * n / 2)?,
                ),
                None => (self.embd, params, at),
            };
            enqueue_embed_row(
                &self.module,
                gpu.stream(),
                rows,
                (params, at),
                n,
                (&mut s, &mut x),
            )?;
        }
        Ok(())
    }

    /// Enqueue the engram step at `layer` for the first `m` tokens of the
    /// image `params`: each token's site rows dequantized, `engram_wkv` over
    /// the `m` columns, the key norm, then the gate over `a.streams` into
    /// `a.out` and the fold of `a.out` by `a.pre` into `a.input` — every
    /// buffer of `a` the chunk's `m` tokens, token-major. Asynchronous,
    /// allocation-free.
    #[allow(
        clippy::too_many_arguments,
        reason = "the engram step's arguments, the chunk's scratch, image and token count (rust-quality R8)"
    )]
    pub fn enqueue_batch_engram(
        &self,
        gpu: &Gpu,
        w: &Weights,
        b: &mut GlueBatch,
        layer: usize,
        params: &DeviceBuffer<u32>,
        m: usize,
        a: EngramStep<'_>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Glue::enqueue_batch_engram";
        check_tokens(WHAT, b, m)?;
        let stream = gpu.stream();
        let rows_values = (self.shape.rows * self.shape.key_len) as usize;
        let site_bytes = self.shape.rows as usize * self.shape.row_bytes as usize;
        let s = self
            .sites
            .iter()
            .position(|s| s.layer == layer)
            .ok_or_else(|| GpuError::Shape {
                what: WHAT,
                detail: format!("layer {layer} carries no engram site"),
            })?;
        let site = &self.sites[s];
        for (t, &token_byte) in b.engram_byte.iter().take(m).enumerate() {
            let at_byte = token_byte + s * site_bytes;
            need(WHAT, "params", 4 * params.len(), at_byte + site_bytes)?;
            let at_byte = launch_u32(WHAT, "site rows", at_byte)?;
            let mut x = span_mut(WHAT, &mut b.x, t * rows_values, rows_values)?;
            self.table.enqueue(
                &self.module,
                stream,
                self.shape,
                (params, at_byte),
                gpu.layer_sink(layer)?,
                &mut x,
            )?;
        }
        let wide = (HC_STREAMS + 1) * ROW;
        if let Some(c) = bloomery_gpu::imatrix::collector() {
            c.feed_dense(gpu, &site.wkv, &b.x, (m, rows_values))?;
        }
        let wkv = Dense::of(w, &site.wkv, rows_values, wide)?;
        let act = if wkv.reads_q8_1() {
            let act = b.acts.get_mut(m - 1).ok_or_else(|| GpuError::Shape {
                what: WHAT,
                detail: format!("a chunk of {m} tokens"),
            })?;
            gpu.enqueue_quantize_q8_1_layer(&b.x, act, layer)?;
            Some(&*act)
        } else {
            None
        };
        if m == 1 {
            self.dense.enqueue_m(gpu, wkv, &b.x, act, 1, &mut b.kv)?;
        } else {
            self.dense.enqueue_m(gpu, wkv, &b.x, act, m, &mut b.raw)?;
            b.transpose.enqueue(stream, &b.raw, wide, m, &mut b.kv)?;
        }
        let kv = span(WHAT, &b.kv, 0, m * wide)?;
        let mut kn = span_mut(WHAT, &mut b.kn, 0, m * HC_STREAMS * ROW)?;
        self.engram.enqueue_key_norm(
            stream,
            KeyNormArgs {
                kv: &kv,
                gain: gain(w, &site.gain_k, self.ones.as_ref())?,
                eps: self.eps,
                hc: HC_STREAMS,
                m,
                kn: &mut kn,
                fault: gpu.layer_sink(layer)?,
            },
        )?;
        let mut gates = span_mut(WHAT, &mut b.gate, 0, m * HC_STREAMS)?;
        self.engram.enqueue_gate(
            stream,
            GateArgs {
                x: a.streams,
                kn: &kn,
                kv: &kv,
                gain: gain(w, &site.gain_q, self.ones.as_ref())?,
                eps: self.eps,
                hc: HC_STREAMS,
                m,
                out: &mut *a.out,
                gate: &mut gates,
                fault: gpu.layer_sink(layer)?,
            },
        )?;
        self.hc
            .enqueue_fold(stream, a.out, a.pre, self.n_embd, m, a.input)
    }
}

/// A whole batch's engram scratch, which a bulk pass lends the step
/// ([`Glue::enqueue_wide_engram`]): room for the step's tokens in each, `x`
/// the gathered rows, `q8` and `q8_1` their form for a Q8_0 and for a K-quant
/// `engram_wkv`, `route` the one-expert table filled for the step's tokens,
/// `kv` and `kn` the projection and the normalized keys, `gate` a gate a
/// stream.
pub struct WideEngram<'a> {
    pub g32: &'a Gemm32Kernels,
    pub gemm: &'a GemmKernels,
    pub route: &'a GemmRoute,
    pub x: &'a mut DeviceBuffer<f32>,
    pub q8: &'a mut GemmAct32,
    pub q8_1: &'a mut GemmAct,
    pub kv: &'a mut DeviceBuffer<f32>,
    pub kn: &'a mut DeviceBuffer<f32>,
    pub gate: &'a mut DeviceBuffer<f32>,
}

/// What enqueues the copies of a wide engram step's rows from the host ([`WideRows::Host`]).
pub type RowsPut<'a> = dyn FnMut(&CudaStream, &mut DeviceBuffer<u32>) -> Result<u64, GpuError> + 'a;

/// Where a wide engram step's tokens have their rows ([`Glue::enqueue_wide_engram`]).
pub enum WideRows<'a> {
    /// In the chunk images `chunks` of `images`, each its first word and its tokens.
    Images {
        images: &'a DeviceBuffer<u32>,
        chunks: &'a [(usize, usize)],
    },
    /// On the host: `put` enqueues the copies of the site's rows of `tokens` tokens, one token's
    /// after another's, into the buffer it is given, and returns how many. For the tables
    /// [`Glue::wide_rows_ahead`] names.
    Host {
        tokens: usize,
        put: &'a mut RowsPut<'a>,
    },
}

impl Glue {
    /// The site at `layer`, its place among the file's.
    #[must_use]
    pub fn site_of(&self, layer: usize) -> Option<usize> {
        self.sites.iter().position(|s| s.layer == layer)
    }

    /// Whether the wide step at `layer` takes its rows from the host ([`WideRows::Host`]): it
    /// runs, over a Q8_0 table, whose rows are whole words.
    pub fn wide_rows_ahead(&self, w: &Weights, layer: usize) -> Result<bool, GpuError> {
        Ok(self.table == TableRows::Q8_0 && self.wide_engram(w, layer)?)
    }

    /// The Q8_0 rows of `m` tokens in `from`, the first's from word `first` on and the others'
    /// `stride` words apart, dequantized into `x`: one launch.
    fn enqueue_q8_rows(
        &self,
        stream: &CudaStream,
        (from, first, stride): (&DeviceBuffer<u32>, usize, usize),
        m: usize,
        x: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Glue::enqueue_q8_rows";
        let TableShape {
            rows,
            key_len,
            row_bytes,
        } = self.shape;
        let values = (rows * key_len) as usize;
        let last = first + m.saturating_sub(1) * stride + (rows * row_bytes / 4) as usize;
        need(WHAT, "rows", from.len(), last)?;
        need(WHAT, "x", x.len(), m * values)?;
        let grid = launch_u32(WHAT, "grid", (m * values).div_ceil(THREADS as usize))?;
        let prep = self
            .module
            .prepare_ds41_glue_engram_rows_tokens(LaunchConfig1D::new(grid, THREADS, 0))?;
        self.module.ds41_glue_engram_rows_tokens(
            stream,
            &prep,
            from,
            launch_u32(WHAT, "site rows", first)?,
            launch_u32(WHAT, "token words", stride)?,
            rows,
            row_bytes / 4,
            key_len,
            launch_u32(WHAT, "m", m)?,
            x,
        )?;
        Ok(())
    }

    /// Whether [`Glue::enqueue_wide_engram`] runs the site at `layer`: a
    /// Q8_0 or K-quant `engram_wkv`, and no importance collector reading the
    /// chunks' launches.
    pub fn wide_engram(&self, w: &Weights, layer: usize) -> Result<bool, GpuError> {
        let Some(site) = self.sites.iter().find(|s| s.layer == layer) else {
            return Ok(false);
        };
        let values = (self.shape.rows * self.shape.key_len) as usize;
        let wkv = Dense::of(w, &site.wkv, values, (HC_STREAMS + 1) * ROW)?;
        let read = matches!(wkv, Dense::Q8_0 { .. }) || wkv.grouped().is_some();
        Ok(read && bloomery_gpu::imatrix::collector().is_none())
    }

    /// Enqueue the engram step at `layer` for a batch's consecutive tokens
    /// whose rows `from` holds: [`Glue::enqueue_batch_engram`]'s launches over
    /// all of them at once, but the rows', one of rows from the host, which
    /// cross in `k.kv`'s room, else a launch a chunk where the table is
    /// Q8_0 and a token elsewhere, and `engram_wkv`'s, the grouped GEMM over
    /// the rows' q8 or q8_1 form. Every buffer of `a` is the tokens', token-major. The
    /// launches enqueued. Asynchronous, allocation-free.
    ///
    /// **Bits.** `engram_wkv` alone: a Q8_0 gemv there reads the rows in f32,
    /// the GEMM their q8 form, 32 values a scale. Of a Q8_0 table, whose
    /// blocks each hold a code of ±127, that form is the table's own codes and
    /// scales, so only the order and rounding of the sums differ. A Q5_K gemv
    /// reads the rows in f32 too and the GEMM their q8_1 form, 256 values a
    /// scale; the other K-quants' gemvs read that form themselves. A column
    /// reads its token's rows alone, whatever call or batch the token came in.
    #[allow(
        clippy::too_many_arguments,
        reason = "the engram step's arguments, the pass's scratch and the chunks (rust-quality R8)"
    )]
    pub fn enqueue_wide_engram(
        &self,
        gpu: &Gpu,
        w: &Weights,
        b: &GlueBatch,
        k: WideEngram<'_>,
        layer: usize,
        from: WideRows<'_>,
        a: EngramStep<'_>,
    ) -> Result<u64, GpuError> {
        const WHAT: &str = "Glue::enqueue_wide_engram";
        let stream = gpu.stream();
        let values = (self.shape.rows * self.shape.key_len) as usize;
        let site_bytes = (self.shape.rows * self.shape.row_bytes) as usize;
        let (s, site) = self
            .sites
            .iter()
            .enumerate()
            .find(|(_, s)| s.layer == layer)
            .ok_or_else(|| GpuError::Shape {
                what: WHAT,
                detail: format!("layer {layer} carries no engram site"),
            })?;
        let wide = (HC_STREAMS + 1) * ROW;
        let wkv = Dense::of(w, &site.wkv, values, wide)?;
        let fault = gpu.layer_sink(layer)?;
        let mut entries = 0;
        let mut n = 0;
        let (images, chunks) = match from {
            WideRows::Images { images, chunks } => (Some(images), chunks),
            WideRows::Host { tokens, put } => {
                if self.table != TableRows::Q8_0 {
                    return Err(GpuError::State {
                        what: WHAT,
                        missing: "a Q8_0 table: no other one's rows come from the host",
                    });
                }
                let words = site_bytes / 4;
                // The rows cross in the room the projection writes behind their reader.
                let mut host = WindowMut::<u32>::of_mut(k.kv, 0, tokens * words)?;
                entries += put(stream, &mut host)? + 1;
                let mut x = span_mut(WHAT, k.x, 0, tokens * values)?;
                self.enqueue_q8_rows(stream, (&host, 0, words), tokens, &mut x)?;
                n = tokens;
                (None, &[][..])
            }
        };
        for (images, &(at, m)) in images
            .into_iter()
            .flat_map(|i| chunks.iter().map(move |c| (i, c)))
        {
            check_tokens(WHAT, b, m)?;
            if self.table == TableRows::Q8_0 {
                // The image's tokens stand a stride apart (`ImageLayout::engram_at`).
                let stride = b.engram_byte.get(1).map_or(0, |e| e - b.engram_byte[0]);
                let first = at + (b.engram_byte[0] + s * site_bytes) / 4;
                let mut x = span_mut(WHAT, k.x, n * values, m * values)?;
                self.enqueue_q8_rows(stream, (images, first, stride / 4), m, &mut x)?;
                entries += 1;
            } else {
                for (t, &byte) in b.engram_byte.iter().take(m).enumerate() {
                    let first = 4 * at + byte + s * site_bytes;
                    need(WHAT, "images", 4 * images.len(), first + site_bytes)?;
                    let first = launch_u32(WHAT, "site rows", first)?;
                    let mut x = span_mut(WHAT, k.x, (n + t) * values, values)?;
                    self.table.enqueue(
                        &self.module,
                        stream,
                        self.shape,
                        (images, first),
                        fault,
                        &mut x,
                    )?;
                }
                entries += m as u64;
            }
            n += m;
        }
        let input = GemmInput::Shared { top_k: 1 };
        if let Dense::Q8_0 { qs, d } = wkv {
            k.g32.enqueue_quantize_gemm32(stream, k.x, n, k.q8, fault)?;
            k.g32.enqueue_gemm32(
                stream,
                Gemm32Args {
                    w: Gemm32Weight::Q8_0Plane { qs, d },
                    rows_per_expert: wide,
                    act: k.q8,
                    route: k.route,
                    input,
                    y: k.kv,
                },
            )?;
        } else {
            let (ty, w) = wkv.grouped().ok_or_else(|| GpuError::Shape {
                what: WHAT,
                detail: format!("{} is no Q8_0 or K-quant tensor", site.wkv),
            })?;
            gpu.enqueue_quantize_gemm(k.x, n, k.q8_1, fault)?;
            k.gemm.enqueue_gemm(
                stream,
                GemmArgs {
                    ty,
                    w,
                    rows_per_expert: wide,
                    act: k.q8_1,
                    route: k.route,
                    input,
                    y: k.kv,
                },
            )?;
        }
        self.engram.enqueue_key_norm(
            stream,
            KeyNormArgs {
                kv: k.kv,
                gain: gain(w, &site.gain_k, self.ones.as_ref())?,
                eps: self.eps,
                hc: HC_STREAMS,
                m: n,
                kn: k.kn,
                fault,
            },
        )?;
        self.engram.enqueue_gate(
            stream,
            GateArgs {
                x: a.streams,
                kn: k.kn,
                kv: k.kv,
                gain: gain(w, &site.gain_q, self.ones.as_ref())?,
                eps: self.eps,
                hc: HC_STREAMS,
                m: n,
                out: &mut *a.out,
                gate: k.gate,
                fault,
            },
        )?;
        self.hc
            .enqueue_fold(stream, a.out, a.pre, self.n_embd, n, a.input)?;
        // The q8 form, the projection, the key norm, the gate and the fold.
        Ok(entries + 5)
    }
}

/// Refuse a chunk of `m` tokens that the batch layout's images do not carry.
fn check_tokens(what: &'static str, b: &GlueBatch, m: usize) -> Result<(), GpuError> {
    if m == 0 || m > b.tokens {
        return Err(GpuError::Shape {
            what,
            detail: format!("a chunk of {m} tokens; the batch images carry {}", b.tokens),
        });
    }
    Ok(())
}

/// The rows a prompt batch's images carry, read for the whole batch at once:
/// every token's embedding row, then every site's rows of every token: those
/// the page cache holds by a read of the file ([`engram::Site::read_cached`]),
/// the others' reads started together (one `WILLNEED` a row,
/// [`engram::Site::prefetch`]) and only then copied, so a cold row's read is
/// in flight beside every other's rather than behind the one before it. The
/// bytes are the table's, as [`StepRows`] reads them for a step.
pub struct PromptRows {
    engram: Arc<Tables>,
    embd: RowLayout,
    embd_bytes: usize,
    n_cols: usize,
    row_bytes: usize,
    /// The columns of each site's rows read, as [`StepRows`] reads them.
    cols: Range<usize>,
    cap: usize,
    ctx: Vec<u64>,
    /// One token's ids of every column of every site.
    all: Vec<u32>,
    /// `[token][site][n_cols]` for the batch's tokens.
    ids: Vec<u32>,
    /// Per site, the tokens the page cache did not hold every row of.
    cold: Vec<ColdRows>,
    embd_rows: Vec<u8>,
    engram_rows: Vec<u8>,
    /// Tokens the last fill read.
    tokens: usize,
}

/// Tokens whose rows of one site a fill reads from the device, and the rows'
/// ids in token order: the site's one prefetch.
struct ColdRows {
    tokens: Vec<usize>,
    ids: Vec<u32>,
}

impl ColdRows {
    fn new(cap: usize, n_cols: usize) -> ColdRows {
        ColdRows {
            tokens: Vec::with_capacity(cap),
            ids: Vec::with_capacity(cap * n_cols),
        }
    }

    /// Read one site's rows of `tokens`: a token's, all of them in the page cache, there at once
    /// into its bytes `at` of `out`; the device reads of the others' started together, for
    /// [`ColdRows::land`] to wait for. `ids` gives a token's row ids.
    fn start<'i>(
        &mut self,
        site: &dyn RowTable,
        tokens: impl Iterator<Item = usize>,
        ids: impl Fn(usize) -> &'i [u32],
        out: &mut [u8],
        at: impl Fn(usize) -> Range<usize>,
    ) -> Result<(), engram::EngramError> {
        self.tokens.clear();
        self.ids.clear();
        for k in tokens {
            if !site.read_cached(ids(k), &mut out[at(k)])? {
                self.tokens.push(k);
                self.ids.extend_from_slice(ids(k));
            }
        }
        match self.ids.is_empty() {
            true => Ok(()),
            false => site.prefetch(&self.ids),
        }
    }

    /// The rows [`ColdRows::start`] left to the device, `n_cols` a token.
    fn land(
        &self,
        site: &dyn RowTable,
        n_cols: usize,
        out: &mut [u8],
        at: impl Fn(usize) -> Range<usize>,
    ) -> Result<(), engram::EngramError> {
        for (&k, ids) in self.tokens.iter().zip(self.ids.chunks_exact(n_cols)) {
            site.copy_rows(ids, &mut out[at(k)])?;
        }
        Ok(())
    }
}

/// The tables of a step's reader, for readers of one site at a time ([`StepRows::site_rows`]).
#[derive(Clone)]
pub struct SiteRows {
    engram: Arc<Tables>,
    n_cols: usize,
    row_bytes: usize,
}

impl SiteRows {
    #[must_use]
    pub fn sites(&self) -> usize {
        self.engram.count()
    }

    /// Row ids a token's rows take, every site's.
    #[must_use]
    pub fn token_ids(&self) -> usize {
        self.sites() * self.n_cols
    }

    /// Bytes of a token's rows of one site.
    #[must_use]
    pub fn site_bytes(&self) -> usize {
        self.n_cols * self.row_bytes
    }

    /// A reader of up to `cap` tokens at a time.
    #[must_use]
    pub fn reader(&self, cap: usize) -> SiteReader {
        SiteReader {
            cold: ColdRows::new(cap, self.n_cols),
            buf: vec![0; cap * self.site_bytes()],
            rows: self.clone(),
        }
    }
}

/// One thread's reader of a site's rows for tokens whose ids a fill left
/// ([`PromptRows::fill_ids`]): the same rows by the same reads as a fill's.
pub struct SiteReader {
    rows: SiteRows,
    cold: ColdRows,
    buf: Vec<u8>,
}

impl SiteReader {
    /// Site `s`'s rows of the tokens whose ids `ids` holds, every site's a token, into `out`,
    /// one token's after another's; at most the tokens the reader was made for.
    pub fn read(&mut self, s: usize, ids: &[u32], out: &mut [u32]) -> Result<(), GpuError> {
        const WHAT: &str = "SiteReader::read";
        let (n_cols, bytes) = (self.rows.n_cols, self.rows.site_bytes());
        let token = self.rows.token_ids();
        let tokens = ids.len() / token.max(1);
        let site = self.rows.engram.sites().nth(s).filter(|_| {
            ids.len() == tokens * token
                && 4 * out.len() == tokens * bytes
                && 4 * out.len() <= self.buf.len()
        });
        let site = site.ok_or_else(|| GpuError::Shape {
            what: WHAT,
            detail: format!(
                "site {s} of {}: {} ids at {token} a token into {} words at {bytes} bytes a \
                 token, {} at most",
                self.rows.sites(),
                ids.len(),
                out.len(),
                self.buf.len() / 4
            ),
        })?;
        let of = |k: usize| &ids[k * token + s * n_cols..][..n_cols];
        let at = |k: usize| k * bytes..(k + 1) * bytes;
        self.cold
            .start(site, 0..tokens, of, &mut self.buf, at)
            .and_then(|()| self.cold.land(site, n_cols, &mut self.buf, at))
            .map_err(|e| GpuError::plan(WHAT, e))?;
        put_bytes(out, &self.buf[..tokens * bytes]);
        Ok(())
    }
}

impl StepRows {
    /// The same tables for readers of one site at a time.
    #[must_use]
    pub fn site_rows(&self) -> SiteRows {
        SiteRows {
            engram: Arc::clone(&self.engram),
            n_cols: self.n_cols,
            row_bytes: self.row_bytes,
        }
    }

    /// The batch reader over the same tables, for batches of up to `cap`
    /// tokens: every buffer a fill writes allocated here.
    #[must_use]
    pub fn prompt_rows(&self, cap: usize) -> PromptRows {
        let sites = self.engram.count();
        PromptRows {
            engram: Arc::clone(&self.engram),
            embd: self.embd.clone(),
            embd_bytes: self.embd_bytes,
            n_cols: self.n_cols,
            row_bytes: self.row_bytes,
            cols: self.cols.clone(),
            cap,
            ctx: vec![0; self.ctx.len()],
            all: vec![0; self.all.len()],
            ids: vec![0; cap * sites * self.n_cols],
            cold: (0..sites)
                .map(|_| ColdRows::new(cap, self.n_cols))
                .collect(),
            embd_rows: vec![0; cap * self.embd_bytes],
            engram_rows: vec![0; cap * sites * self.n_cols * self.row_bytes],
            tokens: 0,
        }
    }
}

impl PromptRows {
    /// Read the rows of `plans`' steps, consecutive and in order, at most the
    /// reader's `cap` tokens in all, from `file`, the file the step's reader
    /// opened.
    pub fn fill(&mut self, file: &Split, plans: &[StepPlan]) -> Result<(), GpuError> {
        self.fill_media(file, plans, &[])
    }

    /// [`PromptRows::fill`] with `media`, empty or per token of the steps
    /// whether it is a media position: such a token's engram rows are zero
    /// rows, neither hashed nor read — the engram step then leaves its
    /// streams as they came — and its embedding row is the table's as for
    /// any token (its broadcast reads the media rows instead).
    pub fn fill_media(
        &mut self,
        file: &Split,
        plans: &[StepPlan],
        media: &[bool],
    ) -> Result<(), GpuError> {
        const WHAT: &str = "PromptRows::fill";
        let total = self.hash(file, plans, media)?;
        let (sites, n_cols) = (self.engram.count(), self.n_cols);
        let site_bytes = n_cols * self.row_bytes;
        let is_media = |k: usize| media.get(k).copied().unwrap_or(false);
        let out = &mut self.engram_rows[..];
        for k in (0..total).filter(|&k| is_media(k)) {
            out[k * sites * site_bytes..][..sites * site_bytes].fill(0);
        }
        // Every site's device reads are started before any is waited for.
        let at = |s: usize| {
            move |k: usize| (k * sites + s) * site_bytes..(k * sites + s + 1) * site_bytes
        };
        let ids = &self.ids;
        for (s, (site, cold)) in self.engram.sites().zip(&mut self.cold).enumerate() {
            let of = |k: usize| &ids[(k * sites + s) * n_cols..][..n_cols];
            let text = (0..total).filter(|&k| !is_media(k));
            cold.start(site, text, of, out, at(s))
                .map_err(|e| GpuError::plan(WHAT, e))?;
        }
        for (s, (site, cold)) in self.engram.sites().zip(&self.cold).enumerate() {
            cold.land(site, n_cols, out, at(s))
                .map_err(|e| GpuError::plan(WHAT, e))?;
        }
        self.tokens = total;
        Ok(())
    }

    /// [`PromptRows::fill`] without the engram rows, which stand as zeros: their ids, every
    /// site's a token, go to `ids` for a [`SiteReader`].
    pub fn fill_ids(
        &mut self,
        file: &Split,
        plans: &[StepPlan],
        ids: &mut [u32],
    ) -> Result<(), GpuError> {
        let total = self.hash(file, plans, &[])?;
        let read = &self.ids[..total * self.engram.count() * self.n_cols];
        if ids.len() != read.len() {
            return Err(GpuError::Shape {
                what: "PromptRows::fill_ids",
                detail: format!("room for {} row ids, {} read", ids.len(), read.len()),
            });
        }
        ids.copy_from_slice(read);
        let token = self.engram.count() * self.n_cols * self.row_bytes;
        self.engram_rows[..total * token].fill(0);
        self.tokens = total;
        Ok(())
    }

    /// The first half of a fill: the embedding rows of `plans`' tokens, and the ids of every
    /// token's engram rows but a media one's. The tokens.
    fn hash(
        &mut self,
        file: &Split,
        plans: &[StepPlan],
        media: &[bool],
    ) -> Result<usize, GpuError> {
        const WHAT: &str = "PromptRows::fill";
        let n_gram = self.ctx.len();
        let total: usize = plans.iter().map(StepPlan::len).sum();
        if total == 0 || total > self.cap || !(media.is_empty() || media.len() == total) {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "{total} tokens in a batch of at most {}, {} media flags",
                    self.cap,
                    media.len()
                ),
            });
        }
        let is_media = |k: usize| media.get(k).copied().unwrap_or(false);
        let sites = self.engram.count();
        let token_ids = sites * self.n_cols;
        let mut t = 0;
        for plan in plans {
            let m = plan.len();
            if plan.engram_window.len() != m * n_gram {
                return Err(GpuError::Shape {
                    what: WHAT,
                    detail: format!(
                        "a plan of {m} tokens and {} n-gram slots of {n_gram}",
                        plan.engram_window.len()
                    ),
                });
            }
            embd_rows_into(
                &self.embd,
                &mut self.embd_rows[t * self.embd_bytes..][..m * self.embd_bytes],
                file,
                plan,
            )?;
            for (k, window) in plan.engram_window.chunks_exact(n_gram).enumerate() {
                if is_media(t + k) {
                    continue;
                }
                let ids = &mut self.ids[(t + k) * token_ids..][..token_ids];
                token_rows(
                    &self.engram,
                    (&mut self.ctx, window),
                    &mut self.all,
                    ids,
                    &self.cols,
                )?;
            }
            t += m;
        }
        Ok(total)
    }

    /// Tokens `range` of the last fill's embedding rows.
    pub fn embd(&self, range: std::ops::Range<usize>) -> Result<&[u8], GpuError> {
        self.rows_of(&self.embd_rows, self.embd_bytes, range)
    }

    /// Tokens `range` of the last fill's engram rows: per token, every site's
    /// rows in site order.
    pub fn engram(&self, range: std::ops::Range<usize>) -> Result<&[u8], GpuError> {
        let token = self.engram.count() * self.n_cols * self.row_bytes;
        self.rows_of(&self.engram_rows, token, range)
    }

    fn rows_of<'a>(
        &self,
        rows: &'a [u8],
        per: usize,
        range: std::ops::Range<usize>,
    ) -> Result<&'a [u8], GpuError> {
        if range.start >= range.end || range.end > self.tokens {
            return Err(GpuError::Shape {
                what: "PromptRows",
                detail: format!("tokens {range:?} of a fill of {}", self.tokens),
            });
        }
        Ok(&rows[range.start * per..range.end * per])
    }
}
