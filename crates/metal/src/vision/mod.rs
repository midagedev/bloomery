//! The Qwen3-VL image tower on Metal (`qwen3vl_merger`: Clef-Flash, Qwen3.6-35B-A3B, Qwen3.8-Flash-Next
//! and Qwen4-35B-A3B's projector): the weights of one mmproj file on the device once, the
//! activations of the largest image its token limits allow beside them, and [`Encoder::encode`],
//! from an image's bf16 patches (merge order, each patch repeated over the two temporal frames,
//! `vision::arch::qwen3vl::media`) to the f32 rows the text model reads in place of the image's
//! tokens.
//!
//! The chain is the CUDA tower's (`gpu-vision`'s `qwen3vl`), op by op, with the graph node of
//! llama.cpp's `clip_graph_qwen3vl` each group of launches transcribes:
//!
//! | launches | graph node | tap ([`TapSink`]) |
//! |---|---|---|
//! | position rows into the stream | `resize_position_embeddings` | `pos` |
//! | `stream += b`; GEMM `patches · patch_embdᵀ` accumulating into the stream (K = 2·768) | `inp_pos_emb` | `embed.patch` (without the position rows), `embed` |
//! | per block `b` of 27: | | |
//! | LayerNorm `ln1` of the stream → f16 rows | `ln1` | `blk{b}.norm1` |
//! | GEMM `h · wqkvᵀ` (1152 → 3456) → f32 rows; `+= b` | `Qcur`/`Kcur`/`Vcur` | `blk{b}.qkv` |
//! | vision RoPE of q and k, heads of 72, the rows cast to f16 | `Qcur_rope` | `blk{b}.qrot`, `.krot` |
//! | attention, 16 heads of 72, non-causal | `build_attn` | `blk{b}.sdpa` |
//! | `stream += b`; GEMM `a · woᵀ` accumulating into the stream | `attn_out`, `ffn_inp` | `blk{b}.attn` (without the residual), `blk{b}.resid1` |
//! | LayerNorm `ln2` | `ffn_inp_normed` | `blk{b}.norm2` |
//! | GEMM `h · upᵀ` (1152 → 4352, the 4304 rows padded) → f32; `+= b` | | `blk{b}.up` |
//! | GELU (tanh) → f16 rows | | `blk{b}.act` |
//! | `stream += b`; GEMM `act · downᵀ` accumulating into the stream | `ffn_out`, `layer_out` | `blk{b}.mlp` (without the residual), `blk{b}` |
//! | LayerNorm `post_ln` | `norm_b-27` | `vit` |
//! | GEMM `[n/4, 4608] · mm0ᵀ`, the merge a re-read of the rows → f32; `+= b` | | `merger.pre` |
//! | GELU (tanh) → f16 | | `merger.h` |
//! | GEMM `h · mm2ᵀ` (4608 → out) → f32 rows; `+= b` | `embd` | the rows |
//!
//! Where the CUDA tower rounds every op's output to bf16 and adds each linear layer's bias in its
//! GEMM, this one keeps the residual stream and every GEMM output in f32, narrows to f16 only
//! where a GEMM or the attention reads (the LayerNorm, RoPE and GELU passes, `kernels/vit.metal`),
//! and adds a bias with `kernels/bias.metal`'s `bias_rows`: into the GEMM's own output, or into
//! the stream before a GEMM accumulates into it. A bias is one launch, so a block is thirteen
//! launches ([`Encoder::launches`]: 360 at 27 blocks where the CUDA tower takes 249).
//!
//! Weights as the device holds them: every matrix binary16 — narrowed from bf16 at load, the loss
//! accounted and held to `vision::narrow`'s budget ([`Encoder::loss`]) —, `ffn_up`'s 4304 rows
//! and its bias padded with zeros to 4352 and each `ffn_down` row padded the same way (a padded
//! column is `gelu(0) = 0` and adds nothing to the down projection); the two temporal patch
//! kernels as the halves of one `[dim, 2·3·p²]` matrix; the position table and every vector f32.
//! The load refuses a file whose uploads differ from [`weight_bytes_of`]'s figure.
//!
//! Scratch is allocated once from the token limit ([`scratch_bytes_of`]); an image allocates
//! nothing, and one past the limit is refused by name. An encode encodes the whole chain into one
//! command buffer when no tap is taken, waits for it, and returns the fault word's state with the
//! rows: a kernel that found a value past the half range raised it, and the encoder is poisoned
//! until [`Encoder::reset`].
//!
//! [`inkling2v`] is Inkling 2 Mini's tower on the same launches and the same [`TowerError`],
//! [`TapSink`] and [`Encoded`].

mod chain;
pub mod inkling2v;
mod load;
mod scratch;
pub mod seat;

use std::fmt;

use gguf::Gguf;
use vision::Patches;
use vision::arch::qwen3vl::tables::{HEAD_DIM, MERGE};
use vision::arch::qwen3vl::{Hparams, TokenLimits, tensors};
use vision::narrow::Loss;

use crate::device::MetalDevice;
use bloomery_device::{Device, FaultWord};

use chain::Chain;
pub use chain::{Encoded, LAYER_TOWER, TapSink, TowerKernels};
use load::Weights;
use scratch::Lens;
use scratch::Scratch;

/// What the tower was doing when it refused.
const WHAT: &str = "Qwen3-VL tower";

/// Why a tower did not load or an encode did not run.
#[derive(Debug)]
pub enum TowerError {
    /// The encoder file did not open.
    Open(gguf::LoadError),
    /// The file's header or tensor table is not one this tower runs: `vision`'s own refusal.
    Refused(vision::VisionError),
    /// A matrix does not survive the narrowing to binary16 within the budget.
    Narrow(vision::narrow::NarrowError),
    /// The device refused a buffer or a launch.
    Device(bloomery_device::DeviceError),
    /// A kernel raised the fault word: the tower is poisoned until [`Encoder::reset`].
    Fault(bloomery_device::Fault),
    /// A shape or a grid this tower does not take.
    Shape {
        /// What was being done.
        what: &'static str,
        /// The refusal.
        detail: String,
    },
}

impl TowerError {
    pub(crate) fn shape(what: &'static str, detail: impl Into<String>) -> Self {
        Self::Shape {
            what,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for TowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Open(e) => write!(f, "the encoder file did not open: {e}"),
            Self::Refused(e) => write!(f, "the encoder file: {e}"),
            Self::Narrow(e) => write!(f, "{e}"),
            Self::Device(e) => write!(f, "{e}"),
            Self::Fault(fault) => write!(
                f,
                "a kernel raised {fault}; the tower is poisoned until reset"
            ),
            Self::Shape { what, detail } => write!(f, "{what}: {detail}"),
        }
    }
}

impl std::error::Error for TowerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Open(e) => Some(e),
            Self::Refused(e) => Some(e),
            Self::Narrow(e) => Some(e),
            Self::Device(e) => Some(e),
            Self::Fault(_) | Self::Shape { .. } => None,
        }
    }
}

impl From<bloomery_device::DeviceError> for TowerError {
    fn from(e: bloomery_device::DeviceError) -> Self {
        Self::Device(e)
    }
}

impl From<vision::narrow::NarrowError> for TowerError {
    fn from(e: vision::narrow::NarrowError) -> Self {
        Self::Narrow(e)
    }
}

/// The loaded tower: the chain of one file, the activations of the largest image its limits
/// allow, and the fault layers its kernels raise in. A call takes `&mut self`: one image at a
/// time owns the activations, and the rows it returns borrow them until the next call.
pub struct Encoder {
    hp: Hparams,
    chain: Chain,
    s: Scratch,
    limits: TokenLimits,
    weight_bytes: u64,
    loss: Loss,
}

impl Encoder {
    /// Read the file's hyperparameters and tensor table (both refused by name when they are not
    /// a `qwen3vl_merger` encoder's), narrow and upload every weight — refused by name when a
    /// matrix's loss is past the budget or the uploads are not [`weight_bytes_of`]'s figure — and
    /// allocate the activations for images of at most `limits`' token count. Load-time only.
    pub fn open(
        device: &MetalDevice,
        file: &Gguf,
        limits: TokenLimits,
    ) -> Result<Encoder, TowerError> {
        let hp = Hparams::read(file).map_err(TowerError::Refused)?;
        tensors::check(
            &hp,
            file.iter_tensors()
                .map(|t| (t.name.as_str(), t.dims.as_slice(), t.ty)),
        )
        .map_err(TowerError::Refused)?;
        if hp.dim / hp.n_head != HEAD_DIM || hp.merge != MERGE || !hp.dim.is_multiple_of(32) {
            return Err(TowerError::shape(
                WHAT,
                format!(
                    "heads of {} values, merge {}, width {}; the tower runs heads of {HEAD_DIM}, merge {MERGE} and a width that is a multiple of 32",
                    hp.dim / hp.n_head,
                    hp.merge,
                    hp.dim
                ),
            ));
        }
        let (w, loss) = Weights::load(device, file, &hp)?;
        let uploaded = w.bytes();
        let figure = load::weight_bytes_of(&hp);
        if uploaded != figure {
            return Err(TowerError::shape(
                WHAT,
                format!(
                    "uploaded {uploaded} B of weights; the figure of the file's hyperparameters (weight_bytes_of) is {figure} B"
                ),
            ));
        }
        let lens = Lens::of(&hp, limits.max())?;
        let s = Scratch::new(device, lens)?;
        let chain = Chain::new(device, hp.clone(), w)?;
        Ok(Encoder {
            hp,
            chain,
            s,
            limits,
            weight_bytes: uploaded,
            loss,
        })
    }

    /// The file's hyperparameters.
    #[must_use]
    pub fn hparams(&self) -> &Hparams {
        &self.hp
    }

    /// The token limits the activations are sized for.
    #[must_use]
    pub fn limits(&self) -> TokenLimits {
        self.limits
    }

    /// Bytes of weights on the device: what the load uploaded, held to [`weight_bytes_of`].
    #[must_use]
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Bytes of activations on the device: the buffers of the largest image the limits allow
    /// ([`scratch_bytes_of`]).
    #[must_use]
    pub fn scratch_bytes(&self) -> u64 {
        scratch_bytes_of(&self.hp, self.limits.max())
    }

    /// The narrowing loss of the load: every matrix's counts added.
    #[must_use]
    pub fn loss(&self) -> Loss {
        self.loss
    }

    /// Chain launches of one encode at `n_layer` blocks: the position rows, the patch bias and
    /// GEMM, thirteen per block, and the final norm, the merger's two GEMMs and three biases.
    #[must_use]
    pub const fn launches(n_layer: usize) -> usize {
        chain::LAUNCHES_HEAD + chain::LAUNCHES_BLOCK * n_layer + chain::LAUNCHES_TAIL
    }

    /// Encode one image's patches on `device`: the whole chain, then the rows. The patches are
    /// copied into the tower's buffers, the chain is submitted and waited for, and the fault
    /// word is read: a kernel that raised it fails the encode by name and the tower stays
    /// poisoned until [`Encoder::reset`]. The rows are `n_tokens` f32 rows of the file's
    /// `out_dim` values, the text model's input rows in reading order.
    pub fn encode(
        &mut self,
        device: &MetalDevice,
        patches: &Patches,
    ) -> Result<Encoded<'_>, TowerError> {
        self.encode_tapped(device, patches, &mut NoTaps)
    }

    /// [`Encoder::encode`], handing the named intermediate tensors ([`TapSink`]) to `taps`. A
    /// tap ends the command buffer open at that point and waits for it, so a tapped encode runs
    /// in as many buffers as it has taps; an untapped one runs in one.
    pub fn encode_tapped<'a>(
        &'a mut self,
        device: &MetalDevice,
        patches: &Patches,
        taps: &mut dyn TapSink,
    ) -> Result<Encoded<'a>, TowerError> {
        self.chain.encode(device, &mut self.s, patches, taps)
    }

    /// The chain after the last block alone on rows of the final norm's output: `vit` (`n_h ·
    /// n_w` f32 rows of `dim` values) is taken as the norm's output and the merger runs on it —
    /// a teacher-forced step, for a gate that feeds the reference's own rows to a stage. The
    /// rows as [`Encoder::encode`] returns them.
    pub fn forced_tail<'a>(
        &'a mut self,
        device: &MetalDevice,
        grid: (usize, usize),
        vit: &[f32],
    ) -> Result<Encoded<'a>, TowerError> {
        self.chain.forced_tail(device, &mut self.s, grid, vit)
    }

    /// Clear a raised fault word on `device`: the next encode rewrites every value it reads, so
    /// the tower is whole again once the word is.
    pub fn reset(&mut self, device: &MetalDevice) -> Result<(), TowerError> {
        device.fault_word().clear(device.stream())?;
        Ok(())
    }
}

/// Bytes of activations the device holds for a file with these hyperparameters at `max_tokens`
/// merged tokens, zero when a count does not fit.
#[must_use]
pub fn scratch_bytes_of(hp: &Hparams, max_tokens: usize) -> u64 {
    Lens::of(hp, max_tokens).map_or(0, Lens::bytes)
}

/// Bytes of weights the device holds for a file with these hyperparameters: binary16 matrices
/// (the ffn padded), the f32 position table and the f32 vectors.
#[must_use]
pub fn weight_bytes_of(hp: &Hparams) -> u64 {
    load::weight_bytes_of(hp)
}

/// A matrix of the encoder file as the tower holds it on the device — binary16 bits, narrowed
/// from bf16 or f32 with the loss of it — or the refusal the load would give: a gate's host
/// rules read the values the device computes with.
pub fn narrowed_matrix(file: &Gguf, name: &str) -> Result<(Vec<u16>, Loss), TowerError> {
    load::matrix_bits(file, name)
}

/// A loaded image tower of either projector this backend runs: the Qwen3-VL tower ([`Encoder`])
/// or Inkling 2's ([`inkling2v::Encoder`]), each variant's calls its encoder's. One type for a
/// holder of either tower to keep.
pub enum ImageEncoder {
    Qwen3vl(Encoder),
    Inkling2v(inkling2v::Encoder),
}

impl ImageEncoder {
    /// The image's rows ([`Encoder::encode`], [`inkling2v::Encoder::encode`]).
    pub fn encode(
        &mut self,
        device: &MetalDevice,
        patches: &Patches,
    ) -> Result<Encoded<'_>, TowerError> {
        match self {
            Self::Qwen3vl(e) => e.encode(device, patches),
            Self::Inkling2v(e) => e.encode(device, patches),
        }
    }

    /// The width of a row: the text model's embedding width.
    #[must_use]
    pub fn out_dim(&self) -> usize {
        match self {
            Self::Qwen3vl(e) => e.hparams().out_dim,
            Self::Inkling2v(e) => e.out_dim(),
        }
    }

    /// Bytes of weights on the device.
    #[must_use]
    pub fn weight_bytes(&self) -> u64 {
        match self {
            Self::Qwen3vl(e) => e.weight_bytes(),
            Self::Inkling2v(e) => e.weight_bytes(),
        }
    }

    /// Bytes of activations on the device.
    #[must_use]
    pub fn scratch_bytes(&self) -> u64 {
        match self {
            Self::Qwen3vl(e) => e.scratch_bytes(),
            Self::Inkling2v(e) => e.scratch_bytes(),
        }
    }

    /// Clear a raised fault word ([`Encoder::reset`]).
    pub fn reset(&mut self, device: &MetalDevice) -> Result<(), TowerError> {
        match self {
            Self::Qwen3vl(e) => e.reset(device),
            Self::Inkling2v(e) => e.reset(device),
        }
    }
}

impl From<Encoder> for ImageEncoder {
    fn from(e: Encoder) -> Self {
        Self::Qwen3vl(e)
    }
}

impl From<inkling2v::Encoder> for ImageEncoder {
    fn from(e: inkling2v::Encoder) -> Self {
        Self::Inkling2v(e)
    }
}

/// The sink of a plain encode.
struct NoTaps;

impl TapSink for NoTaps {
    fn wants(&self, _: &str) -> bool {
        false
    }
    fn take_f32(&mut self, _: &str, _: usize, _: Vec<f32>) {}
    fn take_f16(&mut self, _: &str, _: usize, _: Vec<u16>) {}
}
