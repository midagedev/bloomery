//! The Nemotron-H hybrid trunk's card half, which the `nemotron_h` and
//! `nemotron_h_moe` bodies run their Mamba-2 and attention layers through
//! (the reader's twin is `model::arch::hybrid`; the dialect's authority is
//! llama.cpp's `src/models/nemotron-h.cpp`). A family's own feed-forward
//! layer (the dense MLP, the latent MoE), its token table and its layer list
//! stay in the family.
//!
//! What is here: a layer's projection sites ([`Site`], launched by the type
//! the file gives it through [`crate::site`]) and the quantized activation
//! forms they read ([`Acts`]); the two layer kinds' resident pieces
//! ([`MambaLayer`], [`GqaLayer`]), resolved at load by [`Names`]; the trunk's
//! widths ([`Shape`]), kernels ([`Kernels`]) and step scratch ([`Scratch`]);
//! the launches of one layer of each kind ([`mamba_in`], [`gqa_layer`])
//! and the pre-norm and residual add every layer brackets its block with
//! ([`norm`], [`residual`]); and the step's word record ([`Words`]: the
//! position, the token and one plane row a key head), which a body refreshes
//! before every enqueue or replay, so one captured graph serves every
//! position.
//!
//! The attention layer is the NoPE GQA layer any family with one runs
//! ([`GqaCx`], [`GqaLayer`], [`GqaBufs`]): Nemotron-H's has no out gate
//! ([`GqaGate::None`]), Solar-Open2's has a projection of its own
//! ([`GqaGate::Proj`]). A prompt batch runs it over `m` rows in one launch a
//! site ([`gqa_rows`]); the K/V append (`append_plane`) and the wide
//! projection (`project_wide`) are the pieces the Nemotron-H prompt passes
//! share with it.

use crate::checkpoint::{Checkpoints, Marked};
use crate::fault::FaultSink;
use crate::flash::PlaneAppend;
use crate::flash_gqa::{FlashGqaKernels, GROUP, GqaArgs, HEAD, partials_ms_len, partials_v_len};
use crate::flash_gqa_prefill::{FlashGqaPrefill, GqaPrefillArgs};
use crate::gemm::{Gemm32Kernels, GemmInput, GemmKernels, GemmRoute};
use crate::graph::Branch;
use crate::head::Head;
use crate::linear::out_gate::{OutGateArgs, OutGateKernels};
use crate::mamba2::{Mamba2Kernels, Mamba2Scratch, StepArgs};
use crate::model::{ChainBody, Rollback};
use crate::q5::Q8Blocks32;
use crate::recur::RecStore;
use crate::site::{
    self, Form, KGemvKernels, OnlyForm, SiteTy, SiteWeight, WideActs, WideIn, WideKernels,
};
use crate::tensor::{Pitched, dtod_2d};
use crate::weights::{DevWeight, Weights};
use crate::{DeviceTensor, Gpu, GpuError, Q8Act, Window};
use chain::hybrid::plan::{MambaPlan, NopeGqaPlan};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::Split;
use model::arch::hybrid::{CHECKPOINT_EVERY, SSM_CONV_BIAS, Ssm};
use model::arch::models::OutGate;
use model::arch::names::blk as layer_name;
use model::mamba2::{Checked, Geom};
use runtime::seqstate::Take;
use runtime::stores;

use crate::linear::CONV_TAPS;

// The scan's ring is indexed by the linear module's rows; the plan counts the ring by
// `stores::conv_ring_rows`.
const _: () = assert!(crate::linear::RING_ROWS == stores::conv_ring_rows(CONV_TAPS));

/// The input of one decode step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeInput {
    pub token: u32,
    pub pos: u32,
}

/// The step's word record: the position, the token, then one row word a key
/// head ([`ROW_WORDS`]).
pub(crate) const WORD_POS: usize = 0;
pub(crate) const WORD_TOKEN: usize = 1;
pub(crate) const ROW_WORDS: usize = 2;

/// One projection of a layer: the file tensor's name, the launch its type
/// selects and the width of the rows it reads.
pub struct Site {
    pub(crate) name: String,
    pub(crate) ty: SiteTy,
    pub(crate) k: usize,
}

pub(crate) struct MambaLayer {
    pub(crate) norm: String,
    pub(crate) ssm_in: Site,
    pub(crate) ssm_out: Site,
    pub(crate) a: String,
    pub(crate) d: String,
    pub(crate) dt_bias: String,
    pub(crate) conv_w: String,
    pub(crate) conv_b: String,
    pub(crate) ssm_norm: String,
    pub(crate) store: RecStore,
}

impl MambaLayer {
    pub(crate) fn sites(&self) -> [&Site; 2] {
        [&self.ssm_in, &self.ssm_out]
    }
}

/// The widths the scratch is cut for and the chain runs at.
#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub(crate) hidden: usize,
    pub(crate) eps: f32,
    pub(crate) mamba: Checked,
    pub(crate) n_kv: usize,
    pub(crate) ctx: usize,
}

/// The kernels the trunk's layers launch beyond the `Gpu`'s own.
pub(crate) struct Kernels {
    pub(crate) mamba: Mamba2Kernels,
    pub(crate) flash: FlashGqaKernels,
    pub(crate) g32: Gemm32Kernels,
    pub(crate) kgemv: KGemvKernels,
    /// The grouped GEMM a prompt pass's K-quant sites run on.
    pub(crate) gemm: GemmKernels,
}

impl Kernels {
    /// Load the five modules on `gpu`. Load-time only.
    pub(crate) fn load(gpu: &Gpu) -> Result<Kernels, GpuError> {
        let ctx = gpu.context();
        Ok(Kernels {
            mamba: Mamba2Kernels::load(ctx)?,
            flash: FlashGqaKernels::load(ctx)?,
            g32: Gemm32Kernels::load(ctx)?,
            kgemv: KGemvKernels::load(gpu)?,
            gemm: GemmKernels::load(ctx)?,
        })
    }
}

/// The quantized activation forms the sites read: one of each form a site's
/// type reads, at each width a site reads it at, and the q8_1 forms of more
/// than one column a family's own launches read ([`Acts::q8_1_at`]).
pub struct Acts {
    blocks32: Vec<Q8Blocks32>,
    q8_1: Vec<Q8Act>,
}

impl Acts {
    /// The forms `sites` read. Load-time only.
    pub fn new<'s>(
        stream: &CudaStream,
        sites: impl Iterator<Item = &'s Site>,
    ) -> Result<Acts, GpuError> {
        let mut acts = Acts {
            blocks32: Vec::new(),
            q8_1: Vec::new(),
        };
        for s in sites {
            match s.reads() {
                Form::Q8Blocks32 if !acts.blocks32.iter().any(|a| a.k() == s.k) => {
                    acts.blocks32.push(Q8Blocks32::new(stream, s.k, 1)?);
                }
                Form::Q8x128 => {
                    acts.add_q8_1(stream, s.k, 1)?;
                }
                _ => {}
            }
        }
        Ok(acts)
    }

    /// A q8_1 form of `m` columns of `k` values, unless one is there.
    /// Load-time only.
    pub fn add_q8_1(&mut self, stream: &CudaStream, k: usize, m: usize) -> Result<(), GpuError> {
        if !self.q8_1.iter().any(|a| a.k() == k && a.m() == m) {
            // More than one column is a slot form: column `s` is slot `s`'s.
            self.q8_1.push(if m == 1 {
                Q8Act::with_k(stream, m, k)?
            } else {
                Q8Act::with_slots(stream, m, k)?
            });
        }
        Ok(())
    }

    /// The q8_1 form of `m` columns of `k` values, which the load made.
    pub fn q8_1_at(
        &mut self,
        what: &'static str,
        k: usize,
        m: usize,
    ) -> Result<&mut Q8Act, GpuError> {
        self.q8_1
            .iter_mut()
            .find(|a| a.k() == k && a.m() == m)
            .ok_or_else(|| GpuError::state(what, "a q8_1 form at the launch's width and columns"))
    }

    /// The `Q8Blocks32` form of `k` values, which the load made.
    pub fn blocks32_at(
        &mut self,
        what: &'static str,
        k: usize,
    ) -> Result<&mut Q8Blocks32, GpuError> {
        self.blocks32
            .iter_mut()
            .find(|a| a.k() == k)
            .ok_or_else(|| GpuError::state(what, "a Q8Blocks32 form at the site's width"))
    }

    /// Immutable `Q8Blocks32` form of `k` values, when present.
    pub fn blocks32_ref(&self, k: usize) -> Option<&Q8Blocks32> {
        self.blocks32.iter().find(|a| a.k() == k)
    }

    /// Device bytes of the forms.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.blocks32
            .iter()
            .map(|a| a.q.num_bytes() + a.s8.num_bytes() + a.d8.num_bytes())
            .sum::<usize>()
            + self.q8_1.iter().map(Q8Act::device_bytes).sum::<usize>()
    }
}

/// The rows a chain runs over, `rows` of each width: the step's one row
/// ([`Scratch`]) and a prompt pass's rows (the Nano's `prefill`), with the
/// flash partials and the embedding's row outputs. `up` and `act` are the
/// dense MLP's (`ff` 0 where a family has none).
pub(crate) struct RowBuffers {
    pub(crate) xn: DeviceBuffer<f32>,
    pub(crate) delta: DeviceBuffer<f32>,
    pub(crate) zxbcdt: DeviceBuffer<f32>,
    pub(crate) y: DeviceBuffer<f32>,
    pub(crate) q: DeviceBuffer<f32>,
    pub(crate) k: DeviceBuffer<f32>,
    pub(crate) v: DeviceBuffer<f32>,
    pub(crate) attn: DeviceBuffer<f32>,
    pub(crate) up: DeviceBuffer<f32>,
    pub(crate) act: DeviceBuffer<f32>,
    pub(crate) part_v: DeviceBuffer<f32>,
    pub(crate) part_ms: DeviceBuffer<f32>,
    /// The embedding's outputs: the position word the scan reads and the live
    /// key count the flash reads, one of each a row.
    pub(crate) pos: DeviceBuffer<u32>,
    pub(crate) n_keys: DeviceBuffer<u32>,
}

impl RowBuffers {
    /// `rows` rows of each width for `sh`, `n_head` query heads and the
    /// widest `ff` an MLP layer has, the flash partials at the rows a flash
    /// run takes. Load-time only.
    pub(crate) fn new(
        stream: &CudaStream,
        rows: usize,
        sh: &Shape,
        (n_head, ff): (usize, usize),
    ) -> Result<RowBuffers, GpuError> {
        let z = |n: usize| -> Result<DeviceBuffer<f32>, GpuError> {
            Ok(DeviceBuffer::zeroed(stream, rows * n.max(1))?)
        };
        let kv_width = sh.n_kv * HEAD;
        let attn_rows = rows.min(crate::model::MAX_PASS_ROWS);
        Ok(RowBuffers {
            xn: z(sh.hidden)?,
            delta: z(sh.hidden)?,
            zxbcdt: z(sh.mamba.in_proj_width())?,
            y: z(sh.mamba.geom().d_inner)?,
            q: z(n_head * HEAD)?,
            k: z(kv_width)?,
            v: z(kv_width)?,
            attn: z(n_head * HEAD)?,
            up: z(ff)?,
            act: z(ff)?,
            part_v: DeviceBuffer::zeroed(stream, partials_v_len(attn_rows, n_head))?,
            part_ms: DeviceBuffer::zeroed(stream, partials_ms_len(attn_rows, n_head))?,
            pos: DeviceBuffer::zeroed(stream, rows)?,
            n_keys: DeviceBuffer::zeroed(stream, rows)?,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        [
            &self.xn,
            &self.delta,
            &self.zxbcdt,
            &self.y,
            &self.q,
            &self.k,
            &self.v,
            &self.attn,
            &self.up,
            &self.act,
            &self.part_v,
            &self.part_ms,
        ]
        .iter()
        .map(|b| b.num_bytes())
        .sum::<usize>()
            + self.pos.num_bytes()
            + self.n_keys.num_bytes()
    }
}

/// The buffers one step runs over, m = 1.
pub(crate) struct Scratch {
    pub(crate) buf: RowBuffers,
    pub(crate) mamba: Mamba2Scratch,
    /// The record [`WORD_POS`], [`WORD_TOKEN`] and [`ROW_WORDS`] name.
    pub(crate) words: DeviceBuffer<u32>,
}

impl Scratch {
    pub(crate) fn bytes(&self) -> usize {
        self.buf.bytes() + self.words.num_bytes() + self.mamba.device_bytes()
    }

    /// The step's rows as a GQA layer's buffers: the record's row words from
    /// [`ROW_WORDS`], and no gate rows (the trunk's attention layers have no
    /// out gate).
    pub(crate) fn gqa(&mut self) -> GqaBufs<'_> {
        let RowBuffers {
            xn,
            delta,
            q,
            k,
            v,
            attn,
            part_v,
            part_ms,
            n_keys,
            ..
        } = &mut self.buf;
        GqaBufs {
            words: &self.words,
            row_word: ROW_WORDS,
            n_keys,
            xn,
            q,
            k,
            v,
            g: None,
            attn,
            part_v,
            part_ms,
            delta,
        }
    }

    /// The scratch for `sh`, `n_head` query heads and the widest `ff` an MLP
    /// layer has. Load-time only.
    pub(crate) fn new(
        stream: &CudaStream,
        sh: &Shape,
        n_head: usize,
        ff: usize,
    ) -> Result<Scratch, GpuError> {
        Ok(Scratch {
            buf: RowBuffers::new(stream, 1, sh, (n_head, ff))?,
            mamba: Mamba2Scratch::new(stream, sh.mamba)?,
            words: DeviceBuffer::zeroed(stream, ROW_WORDS + sh.n_kv)?,
        })
    }
}

/// The step record's pinned host words, rewritten by every refresh.
pub(crate) struct Words {
    host: crate::tensor::PinnedStage<u32>,
    len: usize,
}

impl Words {
    /// The record of `n_kv` key heads. Load-time only.
    pub(crate) fn new(
        ctx: &std::sync::Arc<cuda_core::CudaContext>,
        n_kv: usize,
    ) -> Result<Words, GpuError> {
        let len = ROW_WORDS + n_kv;
        Ok(Words {
            host: crate::tensor::PinnedStage::new(ctx, len)?,
            len,
        })
    }

    /// The record in one async pinned copy into `dev`: the position, the token
    /// and, for each key head, the row `h · ctx + pos` its plane's append lands
    /// at. `what` names the refusal of a row that does not fit a u32 word.
    pub(crate) fn refresh(
        &mut self,
        what: &'static str,
        stream: &CudaStream,
        sh: &Shape,
        input: &DecodeInput,
        dev: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let DecodeInput { token, pos } = *input;
        let ctx = sh.ctx;
        {
            let host = self.host.host_mut()?;
            host[WORD_POS] = pos;
            host[WORD_TOKEN] = token;
            for h in 0..sh.n_kv {
                let row = h
                    .checked_mul(ctx)
                    .and_then(|r| r.checked_add(pos as usize))
                    .and_then(|r| u32::try_from(r).ok())
                    .ok_or_else(|| {
                        GpuError::shape(
                            what,
                            format!("row {h} · {ctx} + {pos} does not fit a u32 row word"),
                        )
                    })?;
                host[ROW_WORDS + h] = row;
            }
        }
        self.host.upload_into(stream, dev, self.len)
    }
}

/// What every launch of a step reads: the card, the resident weights, the
/// trunk's kernels and the widths; `what` names the step in a refusal.
pub(crate) struct Cx<'a> {
    pub(crate) what: &'static str,
    pub(crate) gpu: &'a Gpu,
    pub(crate) w: &'a Weights,
    pub(crate) k: &'a Kernels,
    pub(crate) sh: Shape,
}

impl<'a> Cx<'a> {
    /// The resident f32 vector `name`.
    pub(crate) fn f32(&self, name: &str) -> Result<&'a DeviceBuffer<f32>, GpuError> {
        self.w.f32_buf(self.what, name)
    }

    /// The site and flash kernels and the widths of this step, as a GQA
    /// layer's launches (and every [`Site`]'s) read them; the trunk's flash
    /// scores on the f32 dot.
    pub(crate) fn gqa(&self) -> GqaCx<'a> {
        let k: &'a Kernels = self.k;
        GqaCx {
            what: self.what,
            gpu: self.gpu,
            w: self.w,
            kgemv: &k.kgemv,
            g32: &k.g32,
            flash: &k.flash,
            mma: false,
            out_gate: None,
            hidden: self.sh.hidden,
            eps: self.sh.eps,
            n_kv: self.sh.n_kv,
            ctx: self.sh.ctx,
        }
    }
}

impl Site {
    /// The site of the file tensor `name`, launched by the type `ty`, over
    /// rows of `k` values.
    #[must_use]
    pub fn new(name: String, ty: SiteTy, k: usize) -> Site {
        Site { name, ty, k }
    }

    /// The site `name` of `rows` rows of `k` values in `file`: its type read from the header (one of `allowed`) and
    /// checked against the resident weight, refused by name as `what`'s.
    pub fn of_file(
        (file, w): (&Split, &Weights),
        what: &'static str,
        name: String,
        (rows, k): (usize, usize),
        allowed: &[SiteTy],
    ) -> Result<Site, GpuError> {
        let ty = site::file_site(file, what, &name, (rows, k), allowed)?;
        site::site(w, what, &name, (rows, k), ty)?;
        Ok(Site::new(name, ty, k))
    }

    /// The type that selects the launch.
    #[must_use]
    pub fn ty(&self) -> SiteTy {
        self.ty
    }

    /// The file tensor's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The width of the rows the site reads.
    #[must_use]
    pub fn k(&self) -> usize {
        self.k
    }

    /// The activation form the site's launch reads at its width ([`site::reads_at`]).
    #[must_use]
    pub fn reads(&self) -> Form {
        site::reads_at(self.ty, self.k)
    }

    /// `y = W · act` over the site's already-quantized q8_1 form, raising
    /// into layer `layer`'s fault sink — the gemv half of the q8_1 arm of
    /// [`Site::project`], which a caller that quantized by other means
    /// ([`mamba_in`]'s fused norm, or one quantization serving several
    /// sites of one input) launches alone.
    pub fn kgemv(
        &self,
        cx: &GqaCx<'_>,
        act: &Q8Act,
        layer: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let key = (self.ty, cx.w, self.name.as_str());
        site::kgemv(cx.gpu, cx.kgemv, key, act, cx.gpu.layer_sink(layer)?, y)
    }

    /// `y = W · x` for this site over the first `k` values of `x`, raising
    /// into layer `layer`'s fault sink.
    pub fn project(
        &self,
        cx: &GqaCx<'_>,
        acts: &mut Acts,
        layer: usize,
        x: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.project_on(cx.gpu.stream(), cx, acts, layer, x, y)
    }

    /// [`Site::project`] on `stream`, ordered by the caller before its
    /// consumers (for concurrent branch-stream projections).
    pub fn project_on(
        &self,
        stream: &CudaStream,
        cx: &GqaCx<'_>,
        acts: &mut Acts,
        layer: usize,
        x: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let gpu = cx.gpu;
        let key = (self.ty, cx.w, self.name.as_str());
        if let Some(c) = crate::imatrix::collector() {
            c.feed_dense(gpu, &self.name, x, (1, self.k))?;
        }
        match self.reads() {
            // Q8_0's form: the f32 rows on this gemv arm.
            Form::F32 | Form::Q8x32 => site::gemv_on(gpu, stream, cx.g32, key, x, 1, y),
            Form::Q8Blocks32 => {
                let act = acts.blocks32_at(cx.what, self.k)?;
                let fault = gpu.layer_sink(layer)?;
                gpu.q5().enqueue_quantize_q8(stream, x, act, fault)?;
                match self.ty {
                    SiteTy::Nvfp4 => {
                        site::nvfp4_sel32_gemv_on(stream, cx.kgemv, key, act, fault, y)
                    }
                    _ => site::blocks32_gemv_on(gpu, stream, key, act, y),
                }
            }
            Form::Q8x128 => {
                let act = acts.q8_1_at(cx.what, self.k, 1)?;
                gpu.enqueue_quantize_q8_1_on(stream, x, act, gpu.layer_sink(layer)?)?;
                site::kgemv_on(gpu, stream, cx.kgemv, key, act, gpu.layer_sink(layer)?, y)
            }
        }
    }
}

/// `y = rms_norm(x, name)` over `m` rows of `hidden` at `eps`: the step's
/// one row and a prompt pass's rows.
pub(crate) fn norm_rows(
    (gpu, w): (&Gpu, &Weights),
    (eps, hidden, m): (f32, usize, usize),
    name: &str,
    x: &DeviceBuffer<f32>,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    let gain = w.f32_buf("hybrid::norm_rows", name)?;
    gpu.elem()
        .enqueue_rms_norm(gpu.stream(), x, gain, eps, hidden, m, y)
}

/// `dst = src + delta` over `n` values, the layer's residual.
pub(crate) fn residual_rows(
    gpu: &Gpu,
    n: usize,
    src: &DeviceBuffer<f32>,
    delta: &DeviceBuffer<f32>,
    dst: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    gpu.elem().enqueue_add(gpu.stream(), src, delta, n, dst)
}

/// [`norm_rows`] of the step's one row.
pub(crate) fn norm(
    cx: &Cx<'_>,
    name: &str,
    x: &DeviceBuffer<f32>,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    norm_rows((cx.gpu, cx.w), (cx.sh.eps, cx.sh.hidden, 1), name, x, y)
}

/// [`residual_rows`] of the step's one row.
pub(crate) fn residual(
    cx: &Cx<'_>,
    src: &DeviceBuffer<f32>,
    delta: &DeviceBuffer<f32>,
    dst: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    residual_rows(cx.gpu, cx.sh.hidden, src, delta, dst)
}

/// The residual stream as (the rows a layer reads, the buffer it writes): the head's input and the
/// body's own buffer, in the order `in_head` says.
pub(crate) fn rails<'b>(
    in_head: bool,
    head: &'b mut Head,
    r: &'b mut DeviceBuffer<f32>,
) -> (&'b DeviceBuffer<f32>, &'b mut DeviceBuffer<f32>) {
    let hin = head.input_mut();
    if in_head { (&*hin, r) } else { (&*r, hin) }
}

/// A plan part that names a kind of layer the body holds another of: the plans and the layers are
/// made together at load, so this cannot meet a loaded body.
pub(crate) fn mismatch(what: &'static str, layer: usize, runs: &str) -> GpuError {
    GpuError::shape(
        what,
        format!("layer {layer} is not the {runs} its plan names"),
    )
}

/// One decode step's trunk over a body's scratch and residual stream: the Mamba-2 and attention
/// layers' launch groups, in the ops a family's [`HybridOps`](chain::hybrid::ops::HybridOps) hands
/// the chain crate's walk.
///
/// The stream alternates between the head's input and the body's own buffer, each layer writing
/// the one it did not read, so the last layer's sum is the head's input whatever the layer count's
/// parity: the last op of each layer ([`Self::mamba_out`], [`Self::attn_out`], a family's FFN out
/// through [`Self::flip`]) flips the side.
pub(crate) struct Trunk<'a> {
    pub(crate) cx: Cx<'a>,
    pub(crate) s: &'a mut Scratch,
    pub(crate) acts: &'a mut Acts,
    /// The residual stream's second buffer.
    pub(crate) r: &'a mut DeviceBuffer<f32>,
    pub(crate) head: &'a mut Head,
    /// Whether the rows the next layer reads are in the head's input.
    pub(crate) in_head: bool,
}

impl Trunk<'_> {
    /// A layer's last launch group ran: the next layer reads what it wrote.
    pub(crate) fn flip(&mut self) {
        self.in_head = !self.in_head;
    }

    pub(crate) fn mamba_in(&mut self, l: usize, m: &MambaLayer) -> Result<(), GpuError> {
        let (src, _) = rails(self.in_head, &mut *self.head, &mut *self.r);
        mamba_in(&self.cx, (l, m), (&mut *self.s, &mut *self.acts), src)
    }

    pub(crate) fn mamba_core(&mut self, l: usize, m: &mut MambaLayer) -> Result<(), GpuError> {
        mamba_core(&self.cx, (l, m), &mut *self.s)
    }

    pub(crate) fn mamba_out(&mut self, l: usize, m: &MambaLayer) -> Result<(), GpuError> {
        let (src, dst) = rails(self.in_head, &mut *self.head, &mut *self.r);
        mamba_out(
            &self.cx,
            (l, m),
            (&mut *self.s, &mut *self.acts),
            (src, dst),
        )?;
        self.flip();
        Ok(())
    }

    pub(crate) fn attn_in(&mut self, l: usize, a: &GqaLayer) -> Result<(), GpuError> {
        let (src, _) = rails(self.in_head, &mut *self.head, &mut *self.r);
        gqa_in(
            &self.cx.gqa(),
            (l, a),
            (&mut self.s.gqa(), &mut *self.acts),
            src,
        )
    }

    pub(crate) fn attn_core<const PACK: usize>(
        &mut self,
        l: usize,
        a: &mut GqaLayer,
    ) -> Result<(), GpuError> {
        gqa_core::<PACK>(&self.cx.gqa(), (l, a), &mut self.s.gqa())
    }

    pub(crate) fn attn_out(&mut self, l: usize, a: &GqaLayer) -> Result<(), GpuError> {
        let (src, dst) = rails(self.in_head, &mut *self.head, &mut *self.r);
        gqa_out(
            &self.cx.gqa(),
            (l, a),
            (&mut self.s.gqa(), &mut *self.acts),
            (src, dst),
        )?;
        self.flip();
        Ok(())
    }

    /// The head's launches over the last layer's sum.
    pub(crate) fn enqueue_head(&mut self) -> Result<(), GpuError> {
        self.head.enqueue(self.cx.gpu, self.cx.w)
    }
}

/// A Mamba-2 layer's input side: the norm of `src` and the `ssm_in` projection, whose output is
/// `[z | xBC | dt]`, three views of the one buffer at `0`, `d_inner` and `d_inner + conv_dim`
/// values (llama.cpp `build_mamba2_layer`'s views at `0`, `d_inner`, `2·d_inner + 2·n_group·d_state`).
pub(crate) fn mamba_in(
    cx: &Cx<'_>,
    (l, m): (usize, &MambaLayer),
    (s, acts): (&mut Scratch, &mut Acts),
    src: &DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    let site_cx = cx.gqa();
    if m.ssm_in.reads() == Form::Q8x128 {
        // The fused launch writes the normed row into `xn` and the q8_1 form
        // `ssm_in`'s gemv reads — the norm + quantize pair it folds, bit for
        // bit; `xn` has no other reader on this path.
        let act = acts.q8_1_at(cx.what, m.ssm_in.k, 1)?;
        cx.gpu.fused().enqueue_norm_quant(
            cx.gpu.stream(),
            src,
            cx.f32(&m.norm)?,
            cx.sh.eps,
            act,
            &mut s.buf.xn,
            cx.gpu.layer_sink(l)?,
        )?;
        m.ssm_in.kgemv(&site_cx, act, l, &mut s.buf.zxbcdt)
    } else {
        norm(cx, &m.norm, src, &mut s.buf.xn)?;
        m.ssm_in
            .project(&site_cx, acts, l, &s.buf.xn, &mut s.buf.zxbcdt)
    }
}

/// A Mamba-2 layer's middle: the conv, the scan and the grouped norm over the views of
/// `ssm_in`'s output, into `y`.
pub(crate) fn mamba_core(
    cx: &Cx<'_>,
    (l, m): (usize, &mut MambaLayer),
    s: &mut Scratch,
) -> Result<(), GpuError> {
    let sh = cx.sh;
    let (inner, conv_dim, heads) = (
        sh.mamba.geom().d_inner,
        sh.mamba.conv_dim(),
        sh.mamba.geom().n_heads,
    );
    let f32s = size_of::<f32>();
    let z = Window::<f32>::of(&s.buf.zxbcdt, 0, inner)?;
    let xbc = Window::<f32>::of(&s.buf.zxbcdt, inner * f32s, conv_dim)?;
    let dt = Window::<f32>::of(&s.buf.zxbcdt, (inner + conv_dim) * f32s, heads)?;
    cx.k.mamba.enqueue_step(
        cx.gpu.stream(),
        StepArgs {
            shape: sh.mamba,
            xbc: &xbc,
            dt: &dt,
            dt_bias: cx.f32(&m.dt_bias)?,
            z: &z,
            a: cx.f32(&m.a)?,
            d: cx.f32(&m.d)?,
            conv_w: cx.f32(&m.conv_w)?,
            conv_b: cx.f32(&m.conv_b)?,
            norm: Some(cx.f32(&m.ssm_norm)?),
            eps: sh.eps,
            pos: &s.buf.pos,
            pos_at: 0,
            fault: cx.gpu.layer_sink(l)?,
            y: &mut s.buf.y,
            ring: &mut m.store.ring,
            state: &mut m.store.state,
            scratch: &mut s.mamba,
        },
    )
}

/// A Mamba-2 layer's output side: the `ssm_out` projection of `y` and the residual add of `src`
/// into `dst` (fused into `q8_0_gemv_add` / `q4k_gemv_w2_add` when Q8_0 or Q4_K).
pub(crate) fn mamba_out(
    cx: &Cx<'_>,
    (l, m): (usize, &MambaLayer),
    (s, acts): (&mut Scratch, &mut Acts),
    (src, dst): (&DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
) -> Result<(), GpuError> {
    if crate::imatrix::collector().is_none() {
        if m.ssm_out.ty == SiteTy::Q8_0 {
            let (qs, d) = site::q8_0_planes(cx.w, cx.what, m.ssm_out.name())?;
            return cx.gpu.q8f32().enqueue_q8_0_gemv_add(
                cx.gpu.stream(),
                qs,
                d,
                &s.buf.y,
                src,
                dst,
            );
        }
        if m.ssm_out.ty == SiteTy::Q4K {
            let w = site::kq(cx.w, cx.what, m.ssm_out.name())?;
            let act = acts.q8_1_at(cx.what, m.ssm_out.k, 1)?;
            cx.gpu.enqueue_quantize_q8_1_layer(&s.buf.y, act, l)?;
            return cx.gpu.enqueue_gemv_q4k_add(w, act, src, dst);
        }
    }
    m.ssm_out
        .project(&cx.gqa(), acts, l, &s.buf.y, &mut s.buf.delta)?;
    residual(cx, src, &s.buf.delta, dst)
}

/// The scan's checked widths of the Mamba-2 widths `s` ([`crate::mamba2::check`]),
/// refused by name as `what`'s.
pub(crate) fn mamba_shape(what: &'static str, s: &Ssm) -> Result<Checked, GpuError> {
    crate::mamba2::check(
        what,
        Geom {
            d_inner: s.d_inner,
            n_heads: s.n_heads,
            n_groups: s.n_groups,
            d_state: s.d_state,
            d_conv: s.d_conv,
        },
    )
}

/// The key heads of the attention layers, `kv` each layer's (`l`, count),
/// which the body takes equal across layers: the planes, the row words and
/// the flash group are cut for one. Heads of [`HEAD`] values and `group`
/// query heads a key head (the group the body's flash pass takes) are what
/// it runs; any other is refused by name.
pub(crate) fn attention_heads(
    what: &'static str,
    kv: impl Iterator<Item = (usize, usize)>,
    (n_head, key_len, value_len): (usize, usize, usize),
    group: usize,
) -> Result<usize, GpuError> {
    let mut found = None;
    for (l, kv) in kv {
        if *found.get_or_insert(kv) != kv {
            return Err(GpuError::shape(
                what,
                format!("attention layer {l} has {kv} key heads, an earlier one {found:?}"),
            ));
        }
        if key_len != HEAD || value_len != HEAD || n_head != kv * group {
            return Err(GpuError::shape(
                what,
                format!(
                    "attention of {n_head} heads over {kv} key heads of {key_len}/{value_len} \
                     values: the flash runs {group} query heads a key head of {HEAD} values"
                ),
            ));
        }
    }
    Ok(found.unwrap_or(0))
}

/// The derived conv bias of a file whose Mamba-2 layers hold none.
const ZERO_CONV_BIAS: &str = "derived.nemotron_h.zero_conv_bias";

/// The file and its resident weights, what a load resolves names against;
/// `what` names the load in a refusal and `types` are the site types its
/// projections may be.
pub(crate) struct Names<'a> {
    pub(crate) what: &'static str,
    pub(crate) file: &'a Split,
    pub(crate) w: &'a Weights,
    pub(crate) types: &'static [SiteTy],
}

/// The zero conv bias of a file whose Mamba-2 layers `mamba_layers` hold none
/// of, made once and filed into `w` before any name is resolved
/// ([`Names::mamba_of`] reads it): one zero vector of `len` values every such
/// layer shares. A file that holds every layer's bias adds nothing.
pub(crate) fn derive_zero_conv_bias(
    w: &mut Weights,
    file: &Split,
    mamba_layers: impl IntoIterator<Item = usize>,
    len: usize,
    stream: &CudaStream,
) -> Result<(), GpuError> {
    let lacks = mamba_layers
        .into_iter()
        .any(|l| file.find(&layer_name(l, SSM_CONV_BIAS)).is_none());
    if lacks && w.get(ZERO_CONV_BIAS).is_none() {
        let t = DeviceTensor::zeroed(stream, 1, len)?;
        w.insert_derived(ZERO_CONV_BIAS.to_owned(), DevWeight::F32 { w: t, k: len })?;
    }
    Ok(())
}

impl Names<'_> {
    /// Site `name` of `rows` rows of `k` values: its type from the file's
    /// header (one of `allowed`), checked against the resident weight.
    pub(crate) fn site(
        &self,
        name: &str,
        (rows, k): (usize, usize),
        allowed: &[SiteTy],
    ) -> Result<Site, GpuError> {
        let ty = site::file_site(self.file, self.what, name, (rows, k), allowed)?;
        site::site(self.w, self.what, name, (rows, k), ty)?;
        Ok(Site {
            name: name.to_string(),
            ty,
            k,
        })
    }

    /// The projection `stem` of layer `l`, of one of the load's `types`.
    pub(crate) fn proj(
        &self,
        l: usize,
        stem: &str,
        shape: (usize, usize),
    ) -> Result<Site, GpuError> {
        self.site(&layer_name(l, stem), shape, self.types)
    }

    /// The f32 vector `stem` of layer `l`, `len` values: its name.
    pub(crate) fn vector(&self, l: usize, stem: &str, len: usize) -> Result<String, GpuError> {
        site::vector(self.w, self.what, layer_name(l, stem), len)
    }

    /// Site `name` of `rows` rows of `k` values at the type `ty` a plan read from the file's header,
    /// checked against the resident weight.
    pub(crate) fn planned(
        &self,
        name: &str,
        ty: SiteTy,
        (rows, k): (usize, usize),
    ) -> Result<Site, GpuError> {
        site::site(self.w, self.what, name, (rows, k), ty)?;
        Ok(Site::new(name.to_string(), ty, k))
    }

    /// The f32 vector `name` of `len` values, resident.
    pub(crate) fn planned_vector(&self, name: &str, len: usize) -> Result<String, GpuError> {
        site::vector(self.w, self.what, name.to_owned(), len)
    }

    /// Mamba-2 layer `p` on a `hidden`-value row and its scan store: from a plan (the names and
    /// site types the chain read from the file's header), whose conv bias is the zero vector
    /// [`derive_zero_conv_bias`] made where the plan holds none.
    pub(crate) fn mamba_of(
        &self,
        p: &MambaPlan,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<MambaLayer, GpuError> {
        let (d_inner, d_state) = (p.shape.d_inner as usize, p.shape.d_state as usize);
        let (n_heads, d_conv) = (p.shape.n_heads as usize, p.shape.d_conv as usize);
        let lens = stores::mamba2_lens(d_inner, d_state, CONV_TAPS, p.conv_dim);
        let conv_b = match &p.conv_b {
            Some(name) => self.planned_vector(name, p.conv_dim)?,
            None => site::vector(self.w, self.what, ZERO_CONV_BIAS.to_owned(), p.conv_dim)?,
        };
        Ok(MambaLayer {
            ssm_in: self.planned(&p.ssm_in, p.in_ty, (p.shape.d_in_proj as usize, hidden))?,
            ssm_out: self.planned(&p.ssm_out, p.out_ty, (hidden, d_inner))?,
            a: self.planned_vector(&p.a, n_heads)?,
            d: self.planned_vector(&p.d, n_heads)?,
            dt_bias: self.planned_vector(&p.dt_bias, n_heads)?,
            conv_w: self.planned_vector(&p.conv_w, d_conv * p.conv_dim)?,
            conv_b,
            ssm_norm: self.planned_vector(&p.ssm_norm, d_inner)?,
            store: RecStore::new(stream, lens, 1)?,
            norm: self.planned_vector(&p.norm, hidden)?,
        })
    }

    /// Attention layer `p` on a `hidden`-value row, its K/V planes of `ctx` rows a key head, no out
    /// gate: [`Names::attn`] from a plan.
    pub(crate) fn attn_of(
        &self,
        p: &NopeGqaPlan,
        (hidden, ctx): (usize, usize),
        stream: &CudaStream,
    ) -> Result<GqaLayer, GpuError> {
        let width = p.n_kv * HEAD;
        Ok(GqaLayer {
            q: self.planned(&p.q, p.q_ty, (p.n_head * HEAD, hidden))?,
            k: self.planned(&p.k, p.k_ty, (width, hidden))?,
            v: self.planned(&p.v, p.v_ty, (width, hidden))?,
            o: self.planned(&p.o, p.o_ty, (hidden, p.n_head * HEAD))?,
            gate: GqaGate::None,
            kc: DeviceTensor::zeroed(stream, p.n_kv * ctx, HEAD)?,
            vc: DeviceTensor::zeroed(stream, p.n_kv * ctx, HEAD)?,
            norm: self.planned_vector(&p.norm, hidden)?,
        })
    }
}

/// What a NoPE GQA layer's launches read, apart from a family's other
/// kernels: the card, the resident weights, the site and flash kernels and
/// the widths. Nemotron-H's `Cx` lends one (`Cx::gqa`); a family with no
/// Mamba-2 layer (Solar-Open2) makes its own.
#[derive(Clone, Copy)]
pub struct GqaCx<'a> {
    pub what: &'static str,
    pub gpu: &'a Gpu,
    pub w: &'a Weights,
    pub kgemv: &'a KGemvKernels,
    pub g32: &'a Gemm32Kernels,
    pub flash: &'a FlashGqaKernels,
    /// The step flash's score pass: the tensor cores from the query rounded
    /// to f16 (the prefill flash's scores, bit for bit) or the f32 dot
    /// (group 5 has only that one).
    pub mma: bool,
    /// The out gate's kernels; a layer with a [`GqaGate::Proj`] given none is
    /// refused by name.
    pub out_gate: Option<&'a OutGateKernels>,
    pub hidden: usize,
    pub eps: f32,
    pub n_kv: usize,
    pub ctx: usize,
}

/// A GQA layer's out gate: the description's `models::OutGate`, resolved at
/// load. `Proj` is a separate projection of the normed input,
/// `attn · σ(W_g · xn)` before the output projection (Solar-Open2's
/// `attn_gate`, 4096 → heads·128); the HEAD-128 separate-gate entry
/// (`linear::out_gate`) launches it.
pub enum GqaGate {
    None,
    Proj(Site),
}

/// One NoPE GQA layer's resident pieces: the four sites, the out gate beside
/// them, and the K/V planes.
pub struct GqaLayer {
    pub norm: String,
    pub q: Site,
    pub k: Site,
    pub v: Site,
    pub o: Site,
    pub gate: GqaGate,
    /// The head-major planes: head `h`, position `p` at row `h · ctx + p`.
    pub kc: DeviceTensor<u16>,
    pub vc: DeviceTensor<u16>,
}

impl GqaLayer {
    /// Every site the layer launches, for the load's [`Acts::new`].
    #[must_use]
    pub fn sites(&self) -> Vec<&Site> {
        let mut sites = vec![&self.q, &self.k, &self.v, &self.o];
        if let GqaGate::Proj(g) = &self.gate {
            sites.push(g);
        }
        sites
    }

    /// The K/V planes' bytes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.kc.buf().num_bytes() + self.vc.buf().num_bytes()
    }
}

/// The rows a GQA layer's launches write over `m` rows (the step's one, a
/// prompt batch's `m`), each at least `m` rows of its width; `words` the
/// step's or the batch's word record, whose row words (one a key head, the
/// plane row `h · ctx + pos` the first row's append lands at) start at word
/// `row_word`.
pub struct GqaBufs<'a> {
    pub words: &'a DeviceBuffer<u32>,
    pub row_word: usize,
    pub n_keys: &'a DeviceBuffer<u32>,
    pub xn: &'a mut DeviceBuffer<f32>,
    pub q: &'a mut DeviceBuffer<f32>,
    pub k: &'a mut DeviceBuffer<f32>,
    pub v: &'a mut DeviceBuffer<f32>,
    /// The gate's rows (heads · [`HEAD`] values a row): unread under
    /// [`GqaGate::None`], and a [`GqaGate::Proj`] layer given none is refused
    /// by name.
    pub g: Option<&'a mut DeviceBuffer<f32>>,
    pub attn: &'a mut DeviceBuffer<f32>,
    pub part_v: &'a mut DeviceBuffer<f32>,
    pub part_ms: &'a mut DeviceBuffer<f32>,
    pub delta: &'a mut DeviceBuffer<f32>,
}

/// What a prompt batch's GQA launches read beyond [`GqaCx`]: the grouped
/// GEMM and the prefill flash, the batch's one-expert table (filled for its
/// `m` rows by `GemmKernels::enqueue_route_dense`), and the quantized forms of
/// the rows a site reads — `xn` of the normed rows (`hidden` values a row),
/// `o` of the flash output (heads · [`HEAD`] values a row).
pub struct GqaWide<'a> {
    pub gemm: &'a GemmKernels,
    pub prefill: &'a FlashGqaPrefill,
    pub route: &'a GemmRoute,
    pub xn: &'a mut WideActs,
    pub o: &'a mut WideActs,
}

/// Key head `h`'s row of `buf`, the view an append reads.
fn head_rows<'b>(
    buf: &'b DeviceBuffer<f32>,
) -> impl FnMut(usize) -> Result<Window<'b, f32>, GpuError> {
    move |h| Window::<f32>::of(buf, h * HEAD * size_of::<f32>(), HEAD)
}

/// The gate's site and rows, or `None` under [`GqaGate::None`]; a gated
/// layer given no rows is refused by name.
fn gate_rows<'a>(
    what: &'static str,
    gate: &'a GqaGate,
    g: Option<&'a mut DeviceBuffer<f32>>,
) -> Result<Option<(&'a Site, &'a mut DeviceBuffer<f32>)>, GpuError> {
    match (gate, g) {
        (GqaGate::None, _) => Ok(None),
        (GqaGate::Proj(site), Some(g)) => Ok(Some((site, g))),
        (GqaGate::Proj(site), None) => Err(GpuError::shape(
            what,
            format!("the out gate {} has no rows to project into", site.name),
        )),
    }
}

/// `y = attn · σ(g)` over `rows` rows of `heads` heads of [`HEAD`] values,
/// raising into `fault`: the HEAD-128 separate-gate entry
/// (`linear::out_gate`).
fn out_gate(
    cx: &GqaCx<'_>,
    (attn, g): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
    (rows, heads): (usize, usize),
    fault: FaultSink,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    let kernels = cx
        .out_gate
        .ok_or_else(|| GpuError::state(cx.what, "the out gate's kernels (GqaCx::out_gate)"))?;
    kernels.enqueue_out_gate(
        cx.gpu.stream(),
        OutGateArgs {
            kind: OutGate::Proj,
            attn,
            gate: g,
            n_head: heads,
            m: rows,
            fault,
            y,
        },
    )
}

/// One NoPE GQA layer of `PACK` query heads a key head at one row: [`gqa_in`], [`gqa_core`],
/// [`gqa_out`] in order.
pub fn gqa_layer<const PACK: usize>(
    cx: &GqaCx<'_>,
    (l, a): (usize, &mut GqaLayer),
    (mut b, acts): (GqaBufs<'_>, &mut Acts),
    (src, dst): (&DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
) -> Result<(), GpuError> {
    gqa_in(cx, (l, &*a), (&mut b, &mut *acts), src)?;
    gqa_core::<PACK>(cx, (l, &mut *a), &mut b)?;
    gqa_out(cx, (l, &*a), (&mut b, acts), (src, dst))
}

/// A NoPE GQA layer's input side at one row: the norm of `src`, q·k·v, and the gate's projection
/// when the layer has one.
pub fn gqa_in(
    cx: &GqaCx<'_>,
    (l, a): (usize, &GqaLayer),
    (b, acts): (&mut GqaBufs<'_>, &mut Acts),
    src: &DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    let mut gate = gate_rows(cx.what, &a.gate, b.g.as_deref_mut())?;
    let no_imatrix = crate::imatrix::collector().is_none();
    norm_rows(
        (cx.gpu, cx.w),
        (cx.eps, cx.hidden, 1),
        &a.norm,
        src,
        &mut *b.xn,
    )?;
    if no_imatrix && a.q.ty == SiteTy::Q5_0 && a.k.ty == SiteTy::Q5_0 {
        let act = acts.blocks32_at(cx.what, cx.hidden)?;
        cx.gpu
            .q5()
            .enqueue_quantize_q8(cx.gpu.stream(), &*b.xn, act, cx.gpu.layer_sink(l)?)?;
        let wq = site::q5_0_weight(cx.w, cx.what, a.q.name())?;
        let wk = site::q5_0_weight(cx.w, cx.what, a.k.name())?;
        if a.v.ty == SiteTy::Q5_0 {
            let wv = site::q5_0_weight(cx.w, cx.what, a.v.name())?;
            cx.gpu.q5().enqueue_gemv_q5_0_trio(
                cx.gpu.stream(),
                [wq, wk, wv],
                act,
                [&mut *b.q, &mut *b.k, &mut *b.v],
            )?;
        } else {
            cx.gpu.q5().enqueue_gemv_q5_0_pair(
                cx.gpu.stream(),
                [wq, wk],
                act,
                [&mut *b.q, &mut *b.k],
            )?;
            a.v.project(cx, acts, l, &*b.xn, &mut *b.v)?;
        }
        if let Some((site, g)) = gate.as_mut() {
            site.project(cx, acts, l, &*b.xn, g)?;
        }
        return Ok(());
    }
    if no_imatrix && a.q.ty == SiteTy::Q8_0 && a.k.ty == SiteTy::Q8_0 && a.v.ty == SiteTy::Q8_0 {
        let pq = site::q8_0_planes(cx.w, cx.what, a.q.name())?;
        let pk = site::q8_0_planes(cx.w, cx.what, a.k.name())?;
        let pv = site::q8_0_planes(cx.w, cx.what, a.v.name())?;
        cx.gpu.q8f32().enqueue_q8_0_gemv_trio(
            cx.gpu.stream(),
            [pq, pk, pv],
            &*b.xn,
            [&mut *b.q, &mut *b.k, &mut *b.v],
        )?;
    } else {
        a.q.project(cx, acts, l, &*b.xn, &mut *b.q)?;
        a.k.project(cx, acts, l, &*b.xn, &mut *b.k)?;
        a.v.project(cx, acts, l, &*b.xn, &mut *b.v)?;
    }
    if let Some((site, g)) = gate.as_mut() {
        site.project(cx, acts, l, &*b.xn, g)?;
    }
    Ok(())
}

/// A NoPE GQA layer's middle at one row: the plane appends of `k` and `v`, the flash pass over
/// `PACK` query heads a key head into `attn`, and the out gate multiplied into `q`'s rows when the
/// layer has one.
pub fn gqa_core<const PACK: usize>(
    cx: &GqaCx<'_>,
    (l, a): (usize, &mut GqaLayer),
    b: &mut GqaBufs<'_>,
) -> Result<(), GpuError> {
    let fault = cx.gpu.layer_sink(l)?;
    let gate = gate_rows(cx.what, &a.gate, b.g.as_deref_mut())?;
    let at = PlaneAppend {
        words: b.words,
        first_word: b.row_word,
        heads: cx.n_kv,
        m: 1,
        fault,
    };
    let flash = cx.gpu.flash();
    flash.enqueue_kv_append_planes(cx.gpu.stream(), &at, head_rows(&*b.k), &mut a.kc)?;
    flash.enqueue_kv_append_planes(cx.gpu.stream(), &at, head_rows(&*b.v), &mut a.vc)?;
    cx.flash.enqueue_pass::<PACK>(
        cx.gpu.stream(),
        GqaArgs {
            q: &*b.q,
            kc: a.kc.buf(),
            vc: a.vc.buf(),
            n_keys: b.n_keys,
            scale: 1.0 / (HEAD as f32).sqrt(),
            n_kv: cx.n_kv,
            ctx: cx.ctx,
            m: 1,
            part_v: &mut *b.part_v,
            part_ms: &mut *b.part_ms,
            fault,
            y: &mut *b.attn,
        },
        cx.mma,
    )?;
    if let Some((_, g)) = gate {
        out_gate(cx, (&*b.attn, &*g), (1, PACK * cx.n_kv), fault, &mut *b.q)?;
    }
    Ok(())
}

/// A NoPE GQA layer's output side at one row: `o` over the flash's rows (the gated rows in `q`
/// where the layer has a gate) and the residual add of `src` into `dst`.
pub fn gqa_out(
    cx: &GqaCx<'_>,
    (l, a): (usize, &GqaLayer),
    (b, acts): (&mut GqaBufs<'_>, &mut Acts),
    (src, dst): (&DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
) -> Result<(), GpuError> {
    let o_in: &DeviceBuffer<f32> = match &a.gate {
        GqaGate::Proj(_) => &*b.q,
        GqaGate::None => &*b.attn,
    };
    if crate::imatrix::collector().is_none() {
        if a.o.ty == SiteTy::Q8_0 {
            let (qs, d) = site::q8_0_planes(cx.w, cx.what, a.o.name())?;
            return cx
                .gpu
                .q8f32()
                .enqueue_q8_0_gemv_add(cx.gpu.stream(), qs, d, o_in, src, dst);
        }
        if a.o.ty == SiteTy::Q4K {
            let w = site::kq(cx.w, cx.what, a.o.name())?;
            let act = acts.q8_1_at(cx.what, a.o.k, 1)?;
            cx.gpu.enqueue_quantize_q8_1_layer(o_in, act, l)?;
            return cx.gpu.enqueue_gemv_q4k_add(w, act, src, dst);
        }
    }
    a.o.project(cx, acts, l, o_in, &mut *b.delta)?;
    residual_rows(cx.gpu, cx.hidden, src, &*b.delta, dst)
}

/// [`gqa_layer`] over a prompt batch's `m` rows in position order: the
/// projections by `project_wide` (one quantization of the input and one GEMM
/// a site), the appends of every row (`append_plane`; the regrouped K and V
/// rows live in `attn`, which the flash writes last), then the prefill flash
/// over the causal mask, and the gate and `o` as in [`gqa_layer`]. `PACK` is
/// the prefill flash's group ([`GROUP`]).
pub fn gqa_rows<const PACK: usize>(
    cx: &GqaCx<'_>,
    (l, a): (usize, &mut GqaLayer),
    m: usize,
    (b, wide): (GqaBufs<'_>, GqaWide<'_>),
    (src, dst): (&DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
) -> Result<(), GpuError> {
    const { assert!(PACK == GROUP) };
    let GqaBufs {
        words,
        row_word,
        n_keys,
        xn,
        q,
        k,
        v,
        g,
        attn,
        delta,
        ..
    } = b;
    let GqaWide {
        gemm,
        prefill,
        route,
        xn: xn_acts,
        o: o_acts,
    } = wide;
    let (gpu, f) = (cx.gpu, size_of::<f32>());
    let fault = gpu.layer_sink(l)?;
    let (n_head, kv_width) = (PACK * cx.n_kv, cx.n_kv * HEAD);
    let q_width = n_head * HEAD;
    if attn.len() < 2 * m * kv_width {
        return Err(GpuError::shape(
            cx.what,
            format!(
                "attn holds {} values; the K and V rows of {m} rows regroup into it, \
                 {} values",
                attn.len(),
                2 * m * kv_width
            ),
        ));
    }
    let mut gate = gate_rows(cx.what, &a.gate, g)?;
    let wc = WideCx {
        what: cx.what,
        gpu,
        w: cx.w,
        wk: WideKernels {
            gemm,
            g32: Some(cx.g32),
        },
        m,
    };
    norm_rows((gpu, cx.w), (cx.eps, cx.hidden, m), &a.norm, src, xn)?;
    let (qo, ko, vo) = (&mut *q, &mut *k, &mut *v);
    match gate.as_mut() {
        None => project_wide(
            &wc,
            (xn_acts, route),
            l,
            xn,
            &mut [
                (&a.q, q_width, qo),
                (&a.k, kv_width, ko),
                (&a.v, kv_width, vo),
            ],
        )?,
        Some((site, g)) => project_wide(
            &wc,
            (xn_acts, route),
            l,
            xn,
            &mut [
                (&a.q, q_width, qo),
                (&a.k, kv_width, ko),
                (&a.v, kv_width, vo),
                (*site, q_width, &mut **g),
            ],
        )?,
    }
    let at = PlaneAppend {
        words,
        first_word: row_word,
        heads: cx.n_kv,
        m,
        fault,
    };
    append_plane(gpu, &at, &*k, (&mut *attn, 0), &mut a.kc)?;
    append_plane(gpu, &at, &*v, (&mut *attn, m * kv_width * f), &mut a.vc)?;
    prefill.enqueue(
        gpu.stream(),
        GqaPrefillArgs {
            q: &*q,
            kc: a.kc.buf(),
            vc: a.vc.buf(),
            n_keys,
            scale: 1.0 / (HEAD as f32).sqrt(),
            n_head,
            n_kv: cx.n_kv,
            ctx: cx.ctx,
            t: m,
            fault,
            y: &mut *attn,
        },
    )?;
    let o_in: &DeviceBuffer<f32> = match &gate {
        Some((_, g)) => {
            out_gate(cx, (&*attn, &**g), (m, n_head), fault, &mut *q)?;
            &*q
        }
        None => &*attn,
    };
    project_wide(
        &wc,
        (o_acts, route),
        l,
        o_in,
        &mut [(&a.o, cx.hidden, delta)],
    )?;
    residual_rows(gpu, m * cx.hidden, src, delta, dst)
}

/// What a batch's wide projections read: the card, the resident weights, the
/// wide kernels and the batch's `m` rows; `what` names them in a refusal.
pub struct WideCx<'a> {
    pub what: &'static str,
    pub gpu: &'a Gpu,
    pub w: &'a Weights,
    pub wk: WideKernels<'a>,
    pub m: usize,
}

/// The wide forms [`project_wide`] quantizes into for the `sites` of the
/// model that read `k` values: `cols` columns of `k` values, one of each form
/// the types of those sites read ([`WideActs::wants_of`], less the f32 rows,
/// which are the caller's `x`, and the native FP4 columns, which no family's
/// plan counts here); a site of another width is not counted. Load-time only.
pub fn wide_acts_at<'s>(
    stream: &CudaStream,
    sites: impl IntoIterator<Item = &'s Site>,
    (cols, k): (usize, usize),
) -> Result<WideActs, GpuError> {
    let tys: Vec<SiteTy> = sites
        .into_iter()
        .filter(|s| s.k == k)
        .map(|s| s.ty)
        .collect();
    let forms = WideActs::wants_of(&tys).without_f32().without_native();
    WideActs::new(stream, forms, cols, k)
}

/// `y = W · x` for each of `sites` over the batch's `m` rows of `x`, `rows`
/// output values a row each: `x` quantized once into the forms the sites
/// read (`acts`, cut for their width), each site one GEMM on the batch's
/// one-expert table.
pub fn project_wide(
    cx: &WideCx<'_>,
    acts: (&mut WideActs, &GemmRoute),
    layer: usize,
    x: &DeviceBuffer<f32>,
    sites: &mut [(&Site, usize, &mut DeviceBuffer<f32>)],
) -> Result<(), GpuError> {
    project_wide_on(cx, acts, layer, x, sites, &mut [])
}

/// [`project_wide`] of the rows a launch of the caller's leaves in the sites' own form: `fill`
/// writes the q8 blocks the sites read, of 32 values or of 128, of the batch's `m` columns, and each
/// site is one GEMM over them. `false`, with nothing enqueued, where the sites read more than one form
/// ([`WideActs::only_form`]) or a collector reads the f32 rows: the caller writes those rows and takes
/// [`project_wide`].
pub fn project_wide_filled(
    cx: &WideCx<'_>,
    (acts, route): (&mut WideActs, &GemmRoute),
    layer: usize,
    fill: impl FnOnce(OnlyForm<'_>, FaultSink) -> Result<(), GpuError>,
    sites: &mut [(&Site, usize, &mut DeviceBuffer<f32>)],
) -> Result<bool, GpuError> {
    let tys: Vec<SiteTy> = sites.iter().map(|s| s.0.ty).collect();
    let Some(form) = acts.only_form(&tys) else {
        return Ok(false);
    };
    let blocks32 = matches!(form, OnlyForm::Blocks32(_));
    fill(form, cx.gpu.layer_sink(layer)?)?;
    let input = WideIn {
        q128: acts.q128.as_ref().filter(|_| !blocks32),
        q32: acts.q32.as_ref().filter(|_| blocks32),
        f32: None,
    };
    for (s, rows, y) in sites.iter_mut() {
        site::gemm(
            cx.gpu,
            &cx.wk,
            (s.ty, cx.w, SiteWeight::Resident(&s.name)),
            *rows,
            &input,
            (route, GemmInput::PerSlot),
            cx.m,
            y,
        )?;
    }
    Ok(true)
}

/// [`project_wide`] with the sites after the first enqueued each on its own of `branches` and the
/// rest, past the branches' count, on the engine stream: the sites read the one quantized input and
/// write their own outputs, so they run side by side after the quantize, and the engine stream
/// waits for every one before it returns. The bits are the serial call's (a site's GEMM is its
/// own launch whatever stream it is on); the time of a small-grid call is its longest site, not
/// their sum. No `branches` is the serial call.
pub fn project_wide_on(
    cx: &WideCx<'_>,
    (acts, route): (&mut WideActs, &GemmRoute),
    layer: usize,
    x: &DeviceBuffer<f32>,
    sites: &mut [(&Site, usize, &mut DeviceBuffer<f32>)],
    branches: &mut [Branch],
) -> Result<(), GpuError> {
    project_wide_groups(
        cx,
        route,
        layer,
        &mut [WideGroup { acts, x, sites }],
        branches,
    )
}

/// One input of [`project_wide_groups`]: the rows `x`, the forms `acts` they are quantized into,
/// and the sites that read them, each as [`project_wide`]'s.
pub struct WideGroup<'a, 's, 'y> {
    pub acts: &'a mut WideActs,
    pub x: &'a DeviceBuffer<f32>,
    pub sites: &'a mut [(&'s Site, usize, &'y mut DeviceBuffer<f32>)],
}

/// The projections of several inputs in one call: every group's rows are quantized first (each
/// into its own `acts`, so no group's forms are overwritten under another's GEMMs), then every
/// site is enqueued, the very first on the engine stream and each of the rest on its own of
/// `branches`, any past their count on the engine stream, and the engine stream waits for all of
/// them before it returns. As [`project_wide_on`] the bits are the serial calls': a site is its
/// own launch whatever stream it is on and reads only its group's forms. The time of a call whose
/// every launch is a few blocks is its longest site, not the sum of the groups'.
pub fn project_wide_groups(
    cx: &WideCx<'_>,
    route: &GemmRoute,
    layer: usize,
    groups: &mut [WideGroup<'_, '_, '_>],
    branches: &mut [Branch],
) -> Result<(), GpuError> {
    let (mut inputs, mut lists) = (Vec::new(), Vec::new());
    for WideGroup { acts, x, sites } in groups.iter_mut() {
        let Some(k) = sites.first().map(|s| s.0.k) else {
            continue;
        };
        if let Some(s) = sites.iter().find(|s| s.0.k != k) {
            return Err(GpuError::shape(
                cx.what,
                format!(
                    "sites of one input read one width: {} reads {}, not {k}",
                    s.0.name, s.0.k
                ),
            ));
        }
        let tys: Vec<SiteTy> = sites.iter().map(|s| s.0.ty).collect();
        acts.quantize(cx.gpu, &cx.wk, cx.gpu.layer_sink(layer)?, x, cx.m, &tys)?;
        inputs.push(acts.input(x));
        lists.push(&mut **sites);
    }
    let (mut forks, mut here) = (Vec::new(), Vec::new());
    let mut spare = branches.iter_mut();
    let mut first = true;
    for (g, list) in lists.iter_mut().enumerate() {
        for (s, rows, y) in list.iter_mut() {
            let side = if std::mem::take(&mut first) {
                None
            } else {
                spare.next()
            };
            let Some(branch) = side else {
                here.push((g, s, rows, y));
                continue;
            };
            let fork = branch.fork()?;
            site::gemm_on(
                fork.stream(),
                cx.gpu,
                &cx.wk,
                (s.ty, cx.w, SiteWeight::Resident(&s.name)),
                *rows,
                &inputs[g],
                (route, GemmInput::PerSlot),
                cx.m,
                y,
            )?;
            forks.push(fork);
        }
    }
    for (g, s, rows, y) in here {
        site::gemm(
            cx.gpu,
            &cx.wk,
            (s.ty, cx.w, SiteWeight::Resident(&s.name)),
            *rows,
            &inputs[g],
            (route, GemmInput::PerSlot),
            cx.m,
            y,
        )?;
    }
    for fork in forks {
        fork.join()?;
    }
    Ok(())
}

/// Append a batch's `at.m` token-major rows of `rows` (`at.heads · HEAD`
/// values a row) to `plane`: each key head's rows are regrouped into
/// `scratch` from byte `off` (`at.m · HEAD` values a head, heads in turn),
/// which the append reads, then land at the plane rows `at`'s words name.
pub(crate) fn append_plane(
    gpu: &Gpu,
    at: &PlaneAppend<'_>,
    rows: &DeviceBuffer<f32>,
    (scratch, off): (&mut DeviceBuffer<f32>, usize),
    plane: &mut DeviceTensor<u16>,
) -> Result<(), GpuError> {
    let (m, f) = (at.m, size_of::<f32>());
    let shape = Pitched {
        width: HEAD * f,
        rows: m,
        dev_pitch: at.heads * HEAD * f,
        host_pitch: HEAD * f,
    };
    for h in 0..at.heads {
        dtod_2d(
            gpu.stream(),
            (rows, h * HEAD * f),
            (&mut *scratch, off + h * m * HEAD * f),
            shape,
        )?;
    }
    let scratch: &DeviceBuffer<f32> = scratch;
    gpu.flash().enqueue_kv_append_planes(
        gpu.stream(),
        at,
        |h| Window::<f32>::of(scratch, off + h * m * HEAD * f, m * HEAD),
        plane,
    )
}

/// A hybrid body whose checkpoints copy its Mamba-2 layers' stores: the body's own
/// [`Checkpoints`] and, beside them, every layer's scan state then its conv ring in layer order,
/// so a slot holds each store at its index. The attention layers' K/V rows are by position and
/// are not copied: a restore to a position leaves the rows below it as they are, and the next
/// pass writes every row from there before any read. The checkpoint traits ([`Marked`], the
/// points a prompt call takes, and [`Rollback`], a cut to one) are implemented once, over this
/// trait.
pub trait Scans: ChainBody {
    /// The checkpoints and the stores they copy.
    fn scans(&mut self) -> (&mut Checkpoints, Vec<&mut DeviceBuffer<f32>>);

    /// The checkpoints.
    fn checkpoints_of(&self) -> &Checkpoints;

    /// The checkpoints, mutably.
    fn checkpoints_mut(&mut self) -> &mut Checkpoints;
}

impl<B: Scans> Marked for B {
    fn marks(&self, from: u32, to: u32) -> Vec<u32> {
        self.checkpoints_of().marks(from, to)
    }

    fn call(&mut self, from: u32) {
        self.checkpoints_mut().call(from);
    }

    fn checkpoint(&mut self, gpu: &Gpu, pos: u32) -> Result<Take, GpuError> {
        checkpoint(self, gpu, pos)
    }
}

impl<B: Scans> Rollback for B {
    /// A scan body is not told the position the model stands at ([`Checkpoints::restore`]).
    const KNOWS_POS: bool = false;

    /// Refused by name: the restore is a copy onto the card ([`Rollback::rollback_on`]).
    fn rollback(&mut self, pos: u32) -> Result<(), GpuError> {
        Err(GpuError::shape(
            std::any::type_name::<B>(),
            format!("a cut to position {pos} copies a checkpoint onto the card: rollback_on"),
        ))
    }

    /// The scan stores back to the checkpoint at `pos` ([`restore`]): a position that holds none
    /// is refused by name. The model refuses a position past the one it stands at, and a cut to
    /// the position it stands at is not asked of the body.
    fn rollback_on(&mut self, gpu: &Gpu, pos: u32) -> Result<(), GpuError> {
        restore(self, gpu, pos)
    }
}

/// The stores a checkpoint copies: each Mamba-2 layer's scan state, then its conv ring.
pub(crate) fn scan_stores<'a>(
    layers: impl Iterator<Item = &'a mut RecStore>,
) -> Vec<&'a mut DeviceBuffer<f32>> {
    layers
        .flat_map(|RecStore { state, ring, .. }| [state, ring])
        .collect()
}

/// A sequence's checkpoints over stores of `lens` f32s in a load of `ctx` positions, spaced
/// [`CHECKPOINT_EVERY`] and held to the budget of the plan's price
/// (`PlanInputs::checkpoint_price`, [`Checkpoints::sequence`]).
pub(crate) fn sequence(gpu: &Gpu, lens: Vec<usize>, ctx: usize) -> Result<Checkpoints, GpuError> {
    Checkpoints::sequence(gpu.context(), lens, ctx, CHECKPOINT_EVERY)
}

/// A checkpoint of `body`'s stores at `pos`, the position it stands at: a copy into a free, new
/// or evicted slot, or nothing where one stands ([`Checkpoints::take`]). The copies finish
/// behind the engine stream's work so far, and the next read waits for them.
pub(crate) fn checkpoint<B: Scans>(body: &mut B, gpu: &Gpu, pos: u32) -> Result<Take, GpuError> {
    let (ckpt, mut stores) = body.scans();
    ckpt.take(gpu.stream(), pos, &mut stores)
}

/// `body`'s stores put back to the checkpoint at `pos` (the empty model at 0), now
/// ([`restore_stores`]).
pub(crate) fn restore<B: Scans>(body: &mut B, gpu: &Gpu, pos: u32) -> Result<(), GpuError> {
    let (ckpt, mut stores) = body.scans();
    restore_stores(ckpt, gpu.stream(), pos, &mut stores)
}

/// `stores` put back to the checkpoint at `pos`: the copies are enqueued on `stream` and waited
/// for ([`Checkpoints::apply`]), so the next step or pass reads them. The body does not know the
/// position the model stands at (the model does, and refuses a position past it before this
/// runs), so the cut is [`Checkpoints::restore`]: a position that holds no checkpoint is refused
/// by name, and every point past `pos` is dropped as another branch's.
pub(crate) fn restore_stores(
    ckpt: &mut Checkpoints,
    stream: &CudaStream,
    pos: u32,
    stores: &mut [&mut DeviceBuffer<f32>],
) -> Result<(), GpuError> {
    ckpt.restore(pos)?;
    ckpt.apply(stream, stores)
}

#[cfg(test)]
mod tests {
    use super::{restore_stores, scan_stores};
    use crate::checkpoint::Checkpoints;
    use crate::recur::RecStore;

    /// What a scan state or a conv ring holds at the `tag`th write: every store of every layer
    /// its own values, so a copy that crosses stores or layers reads wrong.
    fn pattern(tag: f32, layer: usize, store: usize, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| tag * 1000.0 + layer as f32 * 100.0 + store as f32 * 10.0 + i as f32)
            .collect()
    }

    /// A checkpoint takes both stores of every Mamba-2 layer, the scan state and the conv ring,
    /// and a restore puts every one back from the slot of the point asked, whichever points
    /// stand: two layers' stores written, a point taken at 3, the stores overwritten, a point
    /// taken at 5, and the stores overwritten again; a restore to 5 returns all four buffers to
    /// the second write and then one to 3 to the first. A position that holds no checkpoint is
    /// refused by name with the ones that do. Mutants, each red (2026-12-19, round hybcachefix): a
    /// restore that zeroes every layer's ring after the copy (the ring at 5), one from the point
    /// below the one asked (the state at 5 reads the first write).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_restore_gives_back_the_state_and_the_ring_of_every_layer() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut layers: Vec<RecStore> = (0..2)
            .map(|_| RecStore::new(&stream, [6, 4], 1).expect("a layer's store"))
            .collect();
        let lens: Vec<usize> = scan_stores(layers.iter_mut())
            .iter()
            .map(|s| s.len())
            .collect();
        assert_eq!(lens, [6, 4, 6, 4], "each layer's state, then its ring");
        let write = |layers: &mut [RecStore], tag: f32| {
            for (l, layer) in layers.iter_mut().enumerate() {
                layer
                    .state
                    .copy_from_host(&stream, &pattern(tag, l, 0, 6))
                    .expect("a state");
                layer
                    .ring
                    .copy_from_host(&stream, &pattern(tag, l, 1, 4))
                    .expect("a ring");
            }
        };
        let mut ckpt = Checkpoints::sequence(&ctx, lens, 512, 512).expect("checkpoints");
        write(&mut layers, 1.0);
        ckpt.take(&stream, 3, &mut scan_stores(layers.iter_mut()))
            .expect("a take at 3");
        write(&mut layers, 2.0);
        ckpt.take(&stream, 5, &mut scan_stores(layers.iter_mut()))
            .expect("a take at 5");
        write(&mut layers, 3.0);
        let err = ckpt.restore(4).expect_err("no checkpoint at 4");
        assert!(
            err.to_string()
                .contains("no checkpoint stands there, only [3, 5]"),
            "{err}"
        );
        let stood = |layers: &[RecStore], tag: f32, at: u32| {
            for (l, layer) in layers.iter().enumerate() {
                let state = layer.state.to_host_vec(&stream).expect("a state");
                let ring = layer.ring.to_host_vec(&stream).expect("a ring");
                assert_eq!(state, pattern(tag, l, 0, 6), "layer {l}'s state at {at}");
                assert_eq!(ring, pattern(tag, l, 1, 4), "layer {l}'s conv ring at {at}");
            }
        };
        // The later point first, with one below it: a restore from the point below reads the
        // earlier tag here.
        restore_stores(&mut ckpt, &stream, 5, &mut scan_stores(layers.iter_mut()))
            .expect("a restore to 5");
        stood(&layers, 2.0, 5);
        write(&mut layers, 3.0);
        restore_stores(&mut ckpt, &stream, 3, &mut scan_stores(layers.iter_mut()))
            .expect("a restore to 3");
        stood(&layers, 1.0, 3);
        assert_eq!(
            ckpt.positions(),
            [3],
            "every point past the restore is dropped"
        );
    }
}
