//! bloomery-gpu-nemotron-decision: NVIDIA Nemotron 3.5 Decision's encoder, one pass over a read's
//! token ids with every position attending every other, to the hidden rows a head reads.
//!
//! The pass, in the release's order: the token rows, decoded on the host from the file's table; per
//! layer the attention (RMS norm, the q, k and v GEMMs, the pairwise YaRN turn, the flash over every
//! key, the output GEMM, the residual) and the SwiGLU block (RMS norm, gate and up, down, the
//! residual); the output norm. The head is not run here: a read is scored at one row over a few
//! hundred labels, which the decision crate does on the host.
//!
//! A read longer than [`CHUNK`] runs each layer a chunk at a time, every chunk's keys and values
//! first and then its rows, so only the stream, the queries and the layer's planes grow with the read.
//!
//! The release scales the queries of position `p` by `1 + beta · ln(1 + floor(p / every))`
//! (`models::QueryScale`). The factor is one value over `every` positions, and a chunk ends where it
//! steps ([`Dims::chunks`]), so the flash takes it in the scale of its logits.

mod source;

use std::sync::Arc;

use bloomery_gpu::flash_gqa_prefill::{FlashGqaPrefill, GqaPrefillArgs};
use bloomery_gpu::gemm::{Gemm32Kernels, GemmInput, GemmKernels, GemmRoute};
use bloomery_gpu::rope_norm::{NormArgs, RopeNormKernels};
use bloomery_gpu::rope_table::{RopeRows, RopeSpec, RopeTable};
use bloomery_gpu::site::{self, DenseActs, SiteTy, SiteWeight, WideKernels};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, Window, WindowMut, to_host};
use cuda_core::DeviceBuffer;
use gguf::card::CardFormat;
use gguf::{GgmlType, Split, TensorInfo};
use model::arch::models::{Act, Arch, Ffn, Gqa, Mixer, ModelSpec, QueryScale, Residual, RopeMode};
use model::arch::names;
use model::part::{Source, Take};
use source::{CardParts, card_type};

const OPEN: &str = "nemotron_decision::Encoder::open";
const PASS: &str = "nemotron_decision::Encoder::pass";

/// Values of a head: the rope's and the flash's width.
const HEAD: usize = 128;
/// Query heads a key head, the flash entry's.
const GROUP: usize = 4;

/// The most positions a launch takes: a longer read's layers run a chunk of it at a time.
const CHUNK: usize = 4096;

/// The types a projection's GEMM runs here: the release's NVFP4 and FP8, and the GGUFs' own.
const SITES: &[SiteTy] = &[
    SiteTy::Nvfp4,
    SiteTy::Fp8B128,
    SiteTy::Q8_0,
    SiteTy::Q6K,
    SiteTy::Q5K,
    SiteTy::Q4K,
    SiteTy::Q3K,
    SiteTy::Bf16,
];

fn shape(detail: String) -> GpuError {
    GpuError::shape(OPEN, detail)
}

/// The trunk's widths and constants, each checked against what the kernels run.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Dims {
    layers: usize,
    hidden: usize,
    heads: usize,
    kv: usize,
    ff: usize,
    vocab: usize,
    eps: f32,
    /// The factor on a row's queries by its position.
    scale: QueryScale,
    /// The most positions a pass may take: the trained context.
    most: usize,
}

impl Dims {
    /// The reads of `n` positions in chunks of at most `most`, each with the factor on its queries:
    /// a chunk ends where the factor steps, so one launch holds one.
    fn chunks(&self, n: usize, most: usize) -> Vec<Chunk> {
        let every = self.scale.every as usize;
        let mut chunks = Vec::new();
        let mut at = 0;
        while at < n {
            let end = n.min(at + most).min((at / every + 1) * every);
            chunks.push(Chunk {
                at,
                n: end - at,
                scale: 1.0 + self.scale.beta * (1.0 + (at / every) as f32).ln(),
            });
            at = end;
        }
        chunks
    }

    fn projections(&self, file: &Split) -> Result<Vec<Layer>, GpuError> {
        (0..self.layers).map(|l| Layer::of(file, self, l)).collect()
    }
}

/// Positions `at .. at + n` of a read and the factor on their queries.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Chunk {
    at: usize,
    n: usize,
    scale: f32,
}

impl Chunk {
    /// The chunk's rows of `width` values of `rows`.
    fn of<'a, T>(
        &self,
        rows: &'a DeviceBuffer<T>,
        width: usize,
    ) -> Result<Window<'a, T>, GpuError> {
        Window::of(rows, self.at * width * size_of::<T>(), self.n * width)
    }

    /// [`Chunk::of`] to write through.
    fn of_mut<'a, T>(
        &self,
        rows: &'a mut DeviceBuffer<T>,
        width: usize,
    ) -> Result<WindowMut<'a, T>, GpuError> {
        WindowMut::of_mut(rows, self.at * width * size_of::<T>(), self.n * width)
    }
}

/// The dims of `spec` and its rope's table recipe, or the first field the pass does not run.
fn admit(spec: &ModelSpec) -> Result<(Dims, RopeSpec), GpuError> {
    let (Arch::NemotronDecision, Some(encoder)) = (&spec.arch, &spec.encoder) else {
        return Err(shape(format!(
            "architecture {} is not the decision encoder",
            spec.arch.name()
        )));
    };
    let Some(scale) = encoder.query_scale else {
        return Err(shape("the queries' scale is not in the description".into()));
    };
    if scale.every == 0 {
        return Err(shape("a query scale that steps every 0 positions".into()));
    }
    if encoder.reach.iter().any(Option::is_some) {
        return Err(shape("a layer that attends only near keys".into()));
    }
    let first = spec
        .layers
        .first()
        .ok_or_else(|| shape("a trunk of no layer".into()))?;
    if let Some(l) = spec.layers.iter().position(|layer| layer != first) {
        return Err(shape(format!("layer {l} differs from layer 0")));
    }
    let (Mixer::Gqa(g), Ffn::Dense { ff, act }) = (&first.mixer, &first.ffn) else {
        return Err(shape(format!("layer 0 is {first:?}")));
    };
    let rope = rope_of(g)?;
    let (heads, kv) = (g.heads as usize, g.kv_heads as usize);
    let runs = heads == kv * GROUP
        && g.head_dim as usize == HEAD
        && g.value_dim as usize == HEAD
        && !g.qk_norm
        && !g.o_norm
        && g.window.is_none()
        && g.select.is_none()
        && g.value_scale.is_none()
        && !g.sinks
        && *act == Act::SwiGlu { limit: None }
        && first.residual == Residual::Plain
        && first.extras.is_empty();
    if !runs {
        return Err(shape(format!(
            "layer 0 is {first:?}; the pass runs {GROUP} query heads of {HEAD} values a key head, \
             no head norm, and a plain SwiGLU block"
        )));
    }
    let dims = Dims {
        layers: spec.layers.len(),
        hidden: spec.hidden as usize,
        heads,
        kv,
        ff: *ff as usize,
        vocab: spec.vocab as usize,
        eps: spec.rms_eps,
        scale,
        most: spec.ctx_train as usize,
    };
    Ok((dims, rope))
}

/// The rope's table recipe: the whole head in pairs, YaRN at net magnitude 1.
fn rope_of(g: &Gqa) -> Result<RopeSpec, GpuError> {
    let (RopeMode::NormTail, Some(y)) = (g.rope.mode, g.rope.yarn) else {
        return Err(shape(format!(
            "rope {:?}; the pass turns pairs by YaRN",
            g.rope
        )));
    };
    let orig = i32::try_from(y.orig_ctx)
        .map_err(|_| shape(format!("an original context of {}", y.orig_ctx)))?;
    if g.rope.dims as usize != HEAD || g.rope.factors || y.magnitude != 1.0 {
        return Err(shape(format!(
            "rope {:?}; the pass turns whole heads at net magnitude 1",
            g.rope
        )));
    }
    Ok(RopeSpec::yarn(
        g.rope.base,
        y.factor,
        orig,
        y.beta_fast,
        y.beta_slow,
        HEAD,
    ))
}

/// One projection: its tensor, its type and the rows it writes a column.
struct Projection {
    name: String,
    ty: SiteTy,
    rows: usize,
}

impl Projection {
    fn of(file: &Split, name: String, rows: usize, cols: usize) -> Result<Projection, GpuError> {
        let ty = match file.find(&name) {
            Some((_, t)) if t.ty == GgmlType::F8E4M3 => {
                if t.dims != [cols as u64, rows as u64] {
                    return Err(shape(format!(
                        "{name} is {:?} in the file; it takes {rows} rows of {cols}",
                        t.dims
                    )));
                }
                // The card holds it in blocks (`source`).
                SiteTy::of_ggml(card_type(t.ty))
                    .ok_or_else(|| shape(format!("{name}: no card launch reads {}", t.ty)))?
            }
            _ => site::file_site(file, OPEN, &name, (rows, cols), SITES)?,
        };
        Ok(Projection { name, ty, rows })
    }
}

struct Layer {
    attn_norm: String,
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    ffn_norm: String,
    gate: Projection,
    up: Projection,
    down: Projection,
}

impl Layer {
    fn of(file: &Split, d: &Dims, l: usize) -> Result<Layer, GpuError> {
        let (e, qw, kw) = (d.hidden, d.heads * HEAD, d.kv * HEAD);
        let at = |stem: &str, rows, cols| Projection::of(file, names::blk(l, stem), rows, cols);
        Ok(Layer {
            attn_norm: names::blk(l, "attn_norm.weight"),
            q: at("attn_q.weight", qw, e)?,
            k: at("attn_k.weight", kw, e)?,
            v: at("attn_v.weight", kw, e)?,
            o: at("attn_output.weight", e, qw)?,
            ffn_norm: names::blk(l, "ffn_norm.weight"),
            gate: at("ffn_gate.weight", d.ff, e)?,
            up: at("ffn_up.weight", d.ff, e)?,
            down: at("ffn_down.weight", e, d.ff)?,
        })
    }
}

struct Kernels {
    gemm: GemmKernels,
    g32: Gemm32Kernels,
    rope: RopeNormKernels,
    flash: FlashGqaPrefill,
}

/// The projections that read each of a pass's three inputs, with the input's width: the stream's,
/// the heads' and the block's.
fn inputs<'a>(d: &Dims, layers: &'a [Layer]) -> [(Vec<&'a Projection>, usize); 3] {
    let of =
        |sites: &dyn Fn(&'a Layer) -> Vec<&'a Projection>| layers.iter().flat_map(sites).collect();
    [
        (of(&|l| vec![&l.q, &l.k, &l.v, &l.gate, &l.up]), d.hidden),
        (of(&|l| vec![&l.o]), d.heads * HEAD),
        (of(&|l| vec![&l.down]), d.ff),
    ]
}

/// A pass's buffers. The stream `x`, the turned queries `q` and the layer's keys and values hold
/// every position of the load's context; the rest hold a chunk. `xn` is a normed chunk of `x`.
struct Scratch {
    chunk: usize,
    route: GemmRoute,
    hidden: DenseActs,
    heads: DenseActs,
    ff: DenseActs,
    x: DeviceBuffer<f32>,
    xn: DeviceBuffer<f32>,
    sum: DeviceBuffer<f32>,
    out: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    att: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    up: DeviceBuffer<f32>,
    glu: DeviceBuffer<f32>,
    cache_k: DeviceBuffer<u16>,
    cache_v: DeviceBuffer<u16>,
    pos: DeviceBuffer<u32>,
}

impl Scratch {
    /// The bytes of [`Scratch::new`]'s buffers and of the key counts a pass uploads.
    fn bytes(d: &Dims, layers: &[Layer], ctx: usize) -> usize {
        let chunk = ctx.min(CHUNK);
        let acts: usize = inputs(d, layers)
            .iter()
            .map(|(sites, width)| {
                let tys: Vec<SiteTy> = sites.iter().map(|p| p.ty).collect();
                DenseActs::bytes_of(&tys, (chunk, *width))
            })
            .sum();
        let (qw, kw) = (d.heads * HEAD, d.kv * HEAD);
        let whole = (d.hidden + qw) * size_of::<f32>() + 2 * kw * size_of::<u16>();
        let part = (3 * d.hidden + qw + 2 * kw + 3 * d.ff) * size_of::<f32>();
        acts + GemmRoute::bytes_at(chunk, 1)
            + ctx * (whole + size_of::<u32>())
            + chunk * (part + size_of::<u32>())
    }

    /// The buffers of passes of up to `ctx` positions, `chunk` of them a launch.
    fn new(
        (gpu, w): (&Gpu, &Weights),
        d: &Dims,
        layers: &[Layer],
        (ctx, chunk): (usize, usize),
    ) -> Result<Scratch, GpuError> {
        let stream = gpu.stream();
        let whole = |width: usize| DeviceBuffer::<f32>::zeroed(stream, width * ctx);
        let rows = |width: usize| DeviceBuffer::<f32>::zeroed(stream, width * chunk);
        let (qw, kw) = (d.heads * HEAD, d.kv * HEAD);
        let [hidden, heads, ff] = inputs(d, layers).map(|(sites, width)| {
            let names: Vec<&str> = sites.iter().map(|p| &*p.name).collect();
            DenseActs::of_sites(gpu, (w, &names), (chunk, width))
        });
        let positions = u32::try_from(ctx).map_err(|_| shape(format!("{ctx} positions")))?;
        Ok(Scratch {
            chunk,
            route: GemmRoute::new(stream, chunk, 1)?,
            hidden: hidden?,
            heads: heads?,
            ff: ff?,
            x: whole(d.hidden)?,
            xn: rows(d.hidden)?,
            sum: rows(d.hidden)?,
            out: rows(d.hidden)?,
            q: whole(qw)?,
            att: rows(qw)?,
            k: rows(kw)?,
            v: rows(kw)?,
            gate: rows(d.ff)?,
            up: rows(d.ff)?,
            glu: rows(d.ff)?,
            cache_k: DeviceBuffer::zeroed(stream, kw * ctx)?,
            cache_v: DeviceBuffer::zeroed(stream, kw * ctx)?,
            pos: DeviceBuffer::from_host(stream, &(0..positions).collect::<Vec<u32>>())?,
        })
    }
}

/// The hidden rows of one pass.
pub struct Pass {
    /// The output norm's row at each position asked for, in the order asked.
    pub rows: Vec<Vec<f32>>,
    /// Every position's row after each layer, when asked for.
    pub layers: Vec<Vec<f32>>,
}

/// The encoder of one file on one card, for passes of up to [`Encoder::ctx`] positions.
pub struct Encoder {
    gpu: Gpu,
    split: Arc<Split>,
    dims: Dims,
    layers: Vec<Layer>,
    w: Weights,
    k: Kernels,
    rope: RopeRows,
    s: Scratch,
    ctx: usize,
}

/// The bytes a load of `split` for passes of `ctx` positions holds on its card: the tensors a pass
/// reads there, in their card formats, the rope table and the pass's buffers.
pub fn card_bytes(split: &Split, ctx: usize) -> Result<u64, GpuError> {
    let (dims, _) = described(split)?;
    let layers = dims.projections(split)?;
    let mut bytes = Scratch::bytes(&dims, &layers, ctx) + HEAD * ctx * size_of::<f32>();
    for (_, t) in split.iter_tensors().filter(|(_, t)| read_on_card(&t.name)) {
        let k = t.dims.first().copied().unwrap_or(1);
        let rows: u64 = t.dims.iter().skip(1).product();
        let ty = card_type(t.ty);
        bytes += own_format(t)
            .or(CardFormat::of(ty))
            .and_then(|format| usize::try_from(format.resident_bytes(ty, k, rows)?).ok())
            .ok_or_else(|| {
                shape(format!(
                    "{} is {} of {:?}: no card format",
                    t.name, t.ty, t.dims
                ))
            })?;
    }
    Ok(bytes as u64)
}

fn described(split: &Split) -> Result<(Dims, RopeSpec), GpuError> {
    let read = model::arch::spec(split).map_err(|e| GpuError::plan(OPEN, e.to_string()))?;
    admit(&read.spec)
}

/// Whether a pass reads the tensor `name` on the card: the output norm and every layer's weights.
/// The token table is read a row at a time on the host, and the head is the caller's.
fn read_on_card(name: &str) -> bool {
    name == names::output_norm() || (name.starts_with("blk.") && name.ends_with(".weight"))
}

/// The card format of `t` where the pass reads another than its type's own: a BF16 projection's
/// GEMM reads the file's words, not the f32 rows a BF16 vector decodes to.
fn own_format(t: &TensorInfo) -> Option<CardFormat> {
    (t.ty == GgmlType::BF16 && t.dims.len() == 2).then_some(CardFormat::Bf16Raw)
}

/// The tensors of `parts` a pass reads on the card ([`read_on_card`]).
fn on_card<S: Source + Sync>(parts: &S, gpu: &Gpu) -> Result<Weights, GpuError> {
    let rule = |name: &str, _: GgmlType, _: &[u64]| {
        Ok::<Take, GpuError>(if read_on_card(name) {
            Take::Whole
        } else {
            Take::Skip
        })
    };
    bloomery_gpu::parts::load(gpu.stream(), parts, rule, own_format, false)
}

impl Encoder {
    /// The model of the GGUF `split` on `gpu`, for passes of up to `ctx` positions. A description
    /// the pass does not run, a projection of a type it has no kernel for, and a context past the
    /// trained one are refused by name before any upload.
    pub fn open(split: Split, ctx: usize, gpu: Gpu) -> Result<Encoder, GpuError> {
        Encoder::build(split, (ctx, CHUNK), gpu, |split, gpu| {
            on_card(&CardParts(split), gpu)
        })
    }

    /// [`Encoder::open`] for a checkpoint folder: its located header, and the parts it stores.
    pub fn open_folder<S: Source + Sync>(
        header: Split,
        parts: &S,
        ctx: usize,
        gpu: Gpu,
    ) -> Result<Encoder, GpuError> {
        Encoder::build(header, (ctx, CHUNK), gpu, |_, gpu| on_card(parts, gpu))
    }

    fn build(
        split: Split,
        (ctx, chunk): (usize, usize),
        gpu: Gpu,
        load: impl FnOnce(&Split, &Gpu) -> Result<Weights, GpuError>,
    ) -> Result<Encoder, GpuError> {
        let (dims, recipe) = described(&split)?;
        if ctx == 0 || ctx > dims.most {
            return Err(shape(format!(
                "a context of {ctx} positions: one pass takes 1 to {}",
                dims.most
            )));
        }
        let layers = dims.projections(&split)?;
        let stream = gpu.stream();
        let w = load(&split, &gpu)?;
        let rope = RopeRows::new(stream, &RopeTable::new(&recipe)?, HEAD, ctx)?;
        let s = Scratch::new((&gpu, &w), &dims, &layers, (ctx, chunk.min(ctx)))?;
        let k = Kernels {
            gemm: GemmKernels::load(gpu.context())?,
            g32: Gemm32Kernels::load(gpu.context())?,
            rope: RopeNormKernels::load(gpu.context())?,
            flash: FlashGqaPrefill::load(gpu.context())?,
        };
        Ok(Encoder {
            gpu,
            split: Arc::new(split),
            dims,
            layers,
            w,
            k,
            rope,
            s,
            ctx,
        })
    }

    /// The most positions one pass takes.
    #[must_use]
    pub fn ctx(&self) -> usize {
        self.ctx
    }

    /// The file's header, shared with a caller that reads it beside the encoder.
    #[must_use]
    pub fn header(&self) -> Arc<Split> {
        Arc::clone(&self.split)
    }

    /// The card the encoder runs on.
    #[must_use]
    pub fn runtime(&self) -> &Gpu {
        &self.gpu
    }

    /// One pass over `ids`, every position attending every other: the normed rows at `at`, and
    /// with `taps` every layer's output rows. No id, more than [`Encoder::ctx`], an id past the
    /// vocabulary, a position past the read, a fault a launch raised and a row that is not finite
    /// are errors.
    pub fn pass(&mut self, ids: &[u32], at: &[usize], taps: bool) -> Result<Pass, GpuError> {
        let (n, e) = (ids.len(), self.dims.hidden);
        if n == 0 || n > self.ctx {
            return Err(GpuError::shape(
                PASS,
                format!("{n} positions; a pass takes 1 to {}", self.ctx),
            ));
        }
        if let Some(&p) = at.iter().find(|&&p| p >= n) {
            return Err(GpuError::shape(PASS, format!("row {p} of a read of {n}")));
        }
        let chunks = self.dims.chunks(n, self.s.chunk);
        for c in &chunks {
            let rows = self.token_rows(&ids[c.at..c.at + c.n])?;
            c.of_mut(&mut self.s.x, e)?
                .copy_from_host(self.gpu.stream(), &rows)?;
        }
        let stream = self.gpu.stream();
        // Every row's live keys are the whole read: that is what makes the pass bidirectional.
        let count = u32::try_from(n).map_err(|_| GpuError::shape(PASS, format!("{n} keys")))?;
        let keys = DeviceBuffer::from_host(stream, &vec![count; self.s.chunk.min(n)])?;
        let mut layers = Vec::new();
        for l in 0..self.dims.layers {
            // Every row reads every key, so a layer's keys are all written before a row reads one.
            for c in &chunks {
                self.route(c.n)?;
                self.heads(l, c)?;
            }
            for c in &chunks {
                self.route(c.n)?;
                self.attention(l, c, &keys)?;
                self.feed_forward(l, c)?;
            }
            if taps {
                let x = Window::<f32>::of(&self.s.x, 0, n * e)?;
                layers.push(to_host(self.gpu.stream(), &x)?);
            }
        }
        let rows = at
            .iter()
            .map(|&p| self.normed(p))
            .collect::<Result<Vec<Vec<f32>>, GpuError>>()?;
        if let Some(fault) = self.gpu.take_fault()? {
            return Err(GpuError::fault(PASS, fault));
        }
        for (row, &p) in rows.iter().zip(at) {
            if let Some(i) = row.iter().position(|v| !v.is_finite()) {
                return Err(GpuError::shape(
                    PASS,
                    format!("position {p}'s hidden value {i} is {}, not finite", row[i]),
                ));
            }
        }
        Ok(Pass { rows, layers })
    }

    /// The output norm's row of position `p`.
    fn normed(&mut self, p: usize) -> Result<Vec<f32>, GpuError> {
        let (stream, e) = (self.gpu.stream(), self.dims.hidden);
        let row = Window::<f32>::of(&self.s.x, p * e * size_of::<f32>(), e)?;
        let gain = self.w.f32_buf(PASS, &names::output_norm())?;
        self.gpu.elem().enqueue_rms_norm(
            stream,
            &row,
            gain,
            self.dims.eps,
            e,
            1,
            &mut self.s.xn,
        )?;
        to_host(stream, &*Window::<f32>::of(&self.s.xn, 0, e)?)
    }

    /// The projections' columns: `n` dense ones.
    fn route(&mut self, n: usize) -> Result<(), GpuError> {
        self.k.gemm.enqueue_route_dense(
            self.gpu.stream(),
            n,
            &mut self.s.route,
            self.gpu.unlabelled_sink(),
        )
    }

    /// The token rows of `ids`, decoded from the file's table.
    fn token_rows(&self, ids: &[u32]) -> Result<Vec<f32>, GpuError> {
        let e = self.dims.hidden;
        if let Some(id) = ids.iter().find(|&&id| id as usize >= self.dims.vocab) {
            return Err(GpuError::shape(
                PASS,
                format!("id {id} is past the vocabulary of {}", self.dims.vocab),
            ));
        }
        let name = names::token_embd();
        let layout = model::embed::RowLayout::open(&self.split, &name, e)?;
        host_rows(layout.ty(), &name)?;
        let mut rows = vec![0.0; ids.len() * e];
        for (row, &id) in rows.chunks_exact_mut(e).zip(ids) {
            gguf::quant::dequant_row(layout.ty(), layout.row(&self.split, id)?, row)
                .map_err(|err| GpuError::shape(PASS, format!("{name}: {err}")))?;
        }
        Ok(rows)
    }

    /// Layer `l`'s heads of the chunk: its queries turned into `q`, its keys turned and its values
    /// into the layer's planes.
    fn heads(&mut self, l: usize, c: &Chunk) -> Result<(), GpuError> {
        let Encoder {
            gpu,
            dims,
            layers,
            w,
            k,
            rope,
            s,
            ctx,
            ..
        } = self;
        let (stream, layer, fault) = (gpu.stream(), &layers[l], gpu.layer_sink(l)?);
        let (e, n) = (dims.hidden, c.n);
        let gain = w.f32_buf(PASS, &layer.attn_norm)?;
        gpu.elem()
            .enqueue_rms_norm(stream, &*c.of(&s.x, e)?, gain, dims.eps, e, n, &mut s.xn)?;
        let mut q = c.of_mut(&mut s.q, dims.heads * HEAD)?;
        let cx = Gemm { gpu, w, k, n };
        cx.quantize(l, &mut s.hidden, &s.xn, &[&layer.q, &layer.k, &layer.v])?;
        cx.run(&layer.q, &s.hidden, &s.xn, &s.route, &mut q)?;
        cx.run(&layer.k, &s.hidden, &s.xn, &s.route, &mut s.k)?;
        cx.run(&layer.v, &s.hidden, &s.xn, &s.route, &mut s.v)?;
        k.rope.enqueue_rope_norm_append(
            stream,
            NormArgs {
                q: &mut q,
                k: &mut s.k,
                v: &s.v,
                table: &rope.table,
                pos: &*c.of(&s.pos, 1)?,
                n_head: dims.heads,
                n_kv: dims.kv,
                ctx: *ctx,
                m: n,
                fault,
                cache_k: &mut s.cache_k,
                cache_v: &mut s.cache_v,
            },
        )
    }

    /// Layer `l`'s attention of the chunk: `sum` is its rows of `x` plus the output projection of
    /// the flash over every key of the read.
    fn attention(&mut self, l: usize, c: &Chunk, keys: &DeviceBuffer<u32>) -> Result<(), GpuError> {
        let Encoder {
            gpu,
            dims,
            layers,
            w,
            k,
            s,
            ctx,
            ..
        } = self;
        let (stream, layer, fault) = (gpu.stream(), &layers[l], gpu.layer_sink(l)?);
        let (e, n) = (dims.hidden, c.n);
        k.flash.enqueue_g4(
            stream,
            GqaPrefillArgs {
                q: &*c.of(&s.q, dims.heads * HEAD)?,
                kc: &s.cache_k,
                vc: &s.cache_v,
                n_keys: keys,
                scale: c.scale / (HEAD as f32).sqrt(),
                n_head: dims.heads,
                n_kv: dims.kv,
                ctx: *ctx,
                t: n,
                fault,
                y: &mut s.att,
            },
        )?;
        let cx = Gemm { gpu, w, k, n };
        cx.quantize(l, &mut s.heads, &s.att, &[&layer.o])?;
        cx.run(&layer.o, &s.heads, &s.att, &s.route, &mut s.out)?;
        gpu.elem()
            .enqueue_add(stream, &s.out, &*c.of(&s.x, e)?, e * n, &mut s.sum)
    }

    /// Layer `l`'s SwiGLU block: the chunk's rows of `x` are `sum` plus the block of its norm.
    fn feed_forward(&mut self, l: usize, c: &Chunk) -> Result<(), GpuError> {
        let Encoder {
            gpu,
            dims,
            layers,
            w,
            k,
            s,
            ..
        } = self;
        let (stream, layer) = (gpu.stream(), &layers[l]);
        let (e, n) = (dims.hidden, c.n);
        let gain = w.f32_buf(PASS, &layer.ffn_norm)?;
        gpu.elem()
            .enqueue_rms_norm(stream, &s.sum, gain, dims.eps, e, n, &mut s.xn)?;
        let cx = Gemm { gpu, w, k, n };
        cx.quantize(l, &mut s.hidden, &s.xn, &[&layer.gate, &layer.up])?;
        cx.run(&layer.gate, &s.hidden, &s.xn, &s.route, &mut s.gate)?;
        cx.run(&layer.up, &s.hidden, &s.xn, &s.route, &mut s.up)?;
        gpu.elem()
            .enqueue_swiglu(stream, &s.gate, &s.up, dims.ff * n, &mut s.glu)?;
        cx.quantize(l, &mut s.ff, &s.glu, &[&layer.down])?;
        cx.run(&layer.down, &s.ff, &s.glu, &s.route, &mut s.out)?;
        gpu.elem()
            .enqueue_add(stream, &s.out, &s.sum, e * n, &mut *c.of_mut(&mut s.x, e)?)
    }
}

/// What a pass's projections share: the card, the weights, the kernels and the columns.
struct Gemm<'a> {
    gpu: &'a Gpu,
    w: &'a Weights,
    k: &'a Kernels,
    n: usize,
}

impl Gemm<'_> {
    fn wide(&self) -> WideKernels<'_> {
        WideKernels {
            gemm: &self.k.gemm,
            g32: Some(&self.k.g32),
        }
    }

    /// `x`'s columns in every form `readers` read.
    fn quantize(
        &self,
        l: usize,
        acts: &mut DenseActs,
        x: &DeviceBuffer<f32>,
        readers: &[&Projection],
    ) -> Result<(), GpuError> {
        let names: Vec<&str> = readers.iter().map(|p| &*p.name).collect();
        site::resident_quantize(
            self.gpu,
            &self.wide(),
            (self.w, &names),
            (x, self.n),
            acts.out(),
            self.gpu.layer_sink(l)?,
        )
    }

    /// `y = W · x`, token-major, over the columns [`Gemm::quantize`] last wrote from `x`.
    fn run(
        &self,
        p: &Projection,
        acts: &DenseActs,
        x: &DeviceBuffer<f32>,
        route: &GemmRoute,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        site::gemm(
            self.gpu,
            &self.wide(),
            (p.ty, self.w, SiteWeight::Resident(&p.name)),
            p.rows,
            &acts.input(x),
            (route, GemmInput::PerSlot),
            self.n,
            y,
        )
    }
}

/// Refuses a table of type `ty` the host cannot decode row by row alone: a type that reads a
/// tensor scale (NVFP4) would decode unscaled, a type with no decode has no rows.
fn host_rows(ty: GgmlType, name: &str) -> Result<(), GpuError> {
    if ty.dequants_alone() {
        return Ok(());
    }
    Err(GpuError::shape(
        PASS,
        format!(
            "{name} is {ty}: the host decodes rows alone only of a type with no tensor scale \
             (`GgmlType::dequants_alone`)"
        ),
    ))
}

#[cfg(test)]
mod tests;
