//! Resident weights (package P10): every tensor of the model file uploaded
//! once, in the device format its kernel consumes (docs/gpu-design.md
//! decision 4 — format conversion is load-time work; per step a site finds
//! what was uploaded, by name, and launches the kernel its type reads:
//! `crate::site`).
//! A [`Weights`] owns one contiguous block range plus,
//! optionally, the non-block tensors, so a `Stage` loads exactly its own
//! layers — or, for a placed model, every segment its plan puts on one card
//! ([`Weights::load_placed`]). The formats and their byte arithmetic are
//! `model::placement::CardFormat`'s. The gates (`gate_p10`, `gate_load_v41`)
//! pin the uploads against independent host packings bit for bit.

use crate::DeviceBufferRaw;
use crate::GpuError;
use crate::graph::MappedHost;
use crate::mxfp4::Nvfp4Weight;
use crate::mxfp4_sel::Nvfp4Stack;
use crate::planes::Format as PlaneFormat;
use crate::q5::{pack_q5_0, pack_q5_1};
use crate::q8f32::{E4m3Scales, E4m3Weight};
use crate::room::StackRoom;
use crate::tensor::{DeviceTensor, HostFill, borrowed, host_filled, window};
use crate::upload::{Stage, UploadRing, bytes_of};
use ::model::placement::elastic;
use ::model::placement::host_lock::PageDrop;
use ::model::placement::read_ahead::{self, Ranges};
use ::model::placement::{
    CardFormat, DenseSlab, Device, Format, ModelTensor, ModelTensors, Plan, Role, Row, SLAB_ALIGN,
    Segment, Span, tp,
};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, DeviceCopy, sys};
use gguf::quant::{GgmlType, dequant_row};
use gguf::{Gguf, Split, TensorInfo};
use runtime::words::stream_words;
// The Q8_0 block `q8_0_planes` packs; the gate binaries name it through here.
pub use gguf::quant::Q8Block;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::mem::ManuallyDrop;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

/// The lm_head tensor's name, and the token embedding that serves as it when the file ties them.
pub use ::model::placement::HEAD_TENSOR;
const EMBED_TENSOR: &str = "token_embd.weight";

/// The card format a whole load gives a tensor, where a model's description picks one
/// ([`ModelTensors::card_format`]); `None` keeps its type's own.
pub(crate) type CardOf<'a> = &'a dyn Fn(&TensorInfo) -> Option<CardFormat>;

fn file_format(t: &TensorInfo) -> Option<CardFormat> {
    ::model::placement::file_card_format(&t.name, t.ty, *t.dims.first()?)
}

/// The file tensor that is `split`'s lm_head: `output.weight`, or `token_embd.weight` when the
/// file carries no `output.weight` (tied embeddings: llama.cpp's loader falls back to the token
/// embedding for the output: `src/models/qwen35.cpp:52`, the `output == NULL` arm). A file with
/// neither is answered `output.weight`, which every reader then refuses by name as absent.
#[must_use]
pub fn head_tensor(split: &Split) -> &'static str {
    if split.find(HEAD_TENSOR).is_none() && split.find(EMBED_TENSOR).is_some() {
        EMBED_TENSOR
    } else {
        HEAD_TENSOR
    }
}

/// One resident weight in the format its kernel loads. A new meaning gets a
/// new variant: derived weights have their own (`Q8_0Derived`) and never
/// travel as a file tensor.
pub enum DevWeight {
    /// A file tensor as the file stores its rows (`CardFormat::KQuant`): a
    /// Q3_K/Q4_K/Q5_K/Q6_K tensor, or a routed Q5_1, Q8_0, IQ2_XS, IQ2_S, IQ1_S,
    /// IQ1_M, Q1_0, Q2_K, IQ3_XXS, IQ4_XS, IQ4_NL or MXFP4 stack a program's plan
    /// puts on the card in the file's `block_q5_1`s, `block_q8_0`s,
    /// `block_iq2_xs`es, `block_iq2_s`es, `block_iq1_s`es, `block_iq1_m`s, `block_q1_0`s, `block_q2_K`s,
    /// `block_iq3_xxs`es, `block_iq4_xs`es, `block_iq4_nl`s or
    /// `block_mxfp4`s,
    /// which its `_sel` and GEMM entries read (`ty` says which). The raw row
    /// stream as little-endian u32 words, zero-padded at its end to a whole
    /// number of words per row —
    /// the kernels address rows by BYTE offset (`row * row_bytes`), so the
    /// words are the flat stream, never per-row padded. A 3-D expert stack
    /// stays one flat tensor of `dims[1]·dims[2]` rows: the `_sel` kernels
    /// address expert e as rows `e·R .. (e+1)·R`, which is the same flat
    /// layout. `k` is a multiple of the type's block; row bytes are
    /// `type_size · k / blck_size` (a Q5_1 row of 640 values is 480 bytes,
    /// 120 words).
    KQuant {
        ty: GgmlType,
        w: DeviceTensor<u32>,
        k: usize,
    },
    /// Q5_0 file tensor in the `pack_q5_0` layout: `q5_0_row_words(k/32) =
    /// 5·k/32 + ⌈k/64⌉` words per row, the file's 22 bytes a block regrouped
    /// into planes. `k` is a multiple of 32.
    Q5_0 { w: DeviceTensor<u32>, k: usize },
    /// Q5_1 file tensor in the `pack_q5_1` layout: `q_stride + 2·k/32` words
    /// per row. `k` is a multiple of 32.
    Q5_1 { w: DeviceTensor<u32>, k: usize },
    /// Q8_0 file tensor in the q8f32 two-plane layout: `qs` rows × k/4 u32
    /// words (code j of a 32-value block in word j/4, byte j%4) and `d` rows
    /// × k/32 block scales, each the block's f16 bits as the file stores
    /// them. The derived variant shares the format.
    Q8_0 {
        qs: DeviceTensor<u32>,
        d: DeviceTensor<u16>,
        k: usize,
    },
    /// A derived weight — computed at load by an architecture's plan, never
    /// read from the file — in the same two planes as `Q8_0` (`qs` rows ×
    /// k/4 words, `d` rows × k/32 f16 scales); its row geometry is the
    /// plan's (the constructor's derive step, see `GpuModel::load_placed`). A
    /// distinct variant so nothing can read derived bytes as a file tensor
    /// or vice versa.
    Q8_0Derived {
        qs: DeviceTensor<u32>,
        d: DeviceTensor<u16>,
        k: usize,
    },
    /// F32 file tensor, or a BF16 one decoded to f32 at load: rows × k f32,
    /// row-major with `k = dims[0]` (the contiguous axis the gemv kernels dot
    /// along). 1-D norm vectors are rows = 1.
    F32 { w: DeviceTensor<f32>, k: usize },
    /// NVFP4 file tensor in the two planes of `mxfp4::repack::<Nvfp4>`
    /// (`CardFormat::Nvfp4Planes`): `qs` rows × k/8 code words, `e` rows ×
    /// k/64 scale words (a block's four UE4M3 bytes), and the tensor's scale,
    /// the f32 of its `<stem>.scale` tensor, read from the file at load: on
    /// the host for the gemv's argument and in `scales` (one value) for the
    /// GEMM's store. `k` is a multiple of 64.
    Nvfp4 {
        qs: DeviceTensor<u32>,
        e: DeviceTensor<u32>,
        k: usize,
        scale: f32,
        scales: DeviceTensor<f32>,
    },
    /// bloomery's MXFP8 file tensor (`GgmlType::MXFP8`) in the two planes of
    /// `q8f32::e4m3_planes` (`CardFormat::Mxfp8Planes`): `qs` rows × k/4
    /// value words, `e` rows × ceil(k/128) scale words (four E8M0 bytes a
    /// word, a row's last word zero past its blocks). `k` is a multiple of 32.
    Mxfp8 {
        qs: DeviceTensor<u32>,
        e: DeviceTensor<u32>,
        k: usize,
    },
    /// bloomery's MXFP6 file tensor (`GgmlType::MXFP6`) in the two planes of
    /// `crate::mxfp6` (`CardFormat::Mxfp6Planes`): `qs` rows × 3k/16 words of
    /// six-bit codes, `e` rows × k/128 scale words. `k` is a multiple of 512.
    Mxfp6 {
        qs: DeviceTensor<u32>,
        e: DeviceTensor<u32>,
        k: usize,
    },
    /// bloomery's FP8_B128 file tensor (`GgmlType::FP8_B128`) in the same
    /// two planes (`CardFormat::Fp8B128Planes`), `e` one f32 scale a word
    /// (a 128-value block's). `k` is a multiple of 128. `scales` is
    /// [`E4m3Scales::Fp8Rows`] where every row holds one scale, else
    /// [`E4m3Scales::Fp8B128`].
    Fp8B128 {
        qs: DeviceTensor<u32>,
        e: DeviceTensor<u32>,
        k: usize,
        scales: E4m3Scales,
    },
    /// A BF16 file tensor as the file stores it (`CardFormat::Bf16Raw`):
    /// rows × k/2 u32 words, value `2j` of a row in the low half of its word
    /// `j`, the high half value `2j + 1`; the kernels widen a value to f32 as
    /// they read it (`crate::q8f32::Bf16Words`). `k` is even.
    Bf16 { w: DeviceTensor<u32>, k: usize },
    /// An NVFP4 routed stack (three dims) in the same two planes over the
    /// experts it holds, and their tensor scales: one f32 a row of `scales`,
    /// in the order the planes hold the experts, from the stack's
    /// `<stem>.scale` of one value an expert.
    Nvfp4Stack {
        qs: DeviceTensor<u32>,
        e: DeviceTensor<u32>,
        scales: DeviceTensor<f32>,
        k: usize,
    },
}

impl DevWeight {
    /// Rows of the resident tensor. An expert stack counts every expert's
    /// rows; a derived weight, every row its plan uploaded.
    pub fn rows(&self) -> usize {
        match self {
            DevWeight::KQuant { w, .. } | DevWeight::Q5_0 { w, .. } | DevWeight::Q5_1 { w, .. } => {
                w.rows()
            }
            DevWeight::Q8_0 { d, .. } | DevWeight::Q8_0Derived { d, .. } => d.rows(),
            DevWeight::F32 { w, .. } => w.rows(),
            DevWeight::Bf16 { w, .. } => w.rows(),
            DevWeight::Nvfp4 { qs, .. }
            | DevWeight::Nvfp4Stack { qs, .. }
            | DevWeight::Mxfp8 { qs, .. }
            | DevWeight::Mxfp6 { qs, .. }
            | DevWeight::Fp8B128 { qs, .. } => qs.rows(),
        }
    }

    /// Values per row: `dims[0]` of a file tensor, the plan's row width for a
    /// derived weight.
    pub(crate) fn k(&self) -> usize {
        match self {
            DevWeight::KQuant { k, .. }
            | DevWeight::Q5_0 { k, .. }
            | DevWeight::Q5_1 { k, .. }
            | DevWeight::Q8_0 { k, .. }
            | DevWeight::Q8_0Derived { k, .. }
            | DevWeight::F32 { k, .. }
            | DevWeight::Bf16 { k, .. }
            | DevWeight::Nvfp4 { k, .. }
            | DevWeight::Nvfp4Stack { k, .. }
            | DevWeight::Mxfp8 { k, .. }
            | DevWeight::Mxfp6 { k, .. }
            | DevWeight::Fp8B128 { k, .. } => *k,
        }
    }

    /// Where its first buffer starts on the card: among the words of a launch
    /// that reads it whole ([`crate::KernelNode::words`]).
    pub fn at(&self) -> sys::CUdeviceptr {
        match self {
            DevWeight::KQuant { w, .. }
            | DevWeight::Q5_0 { w, .. }
            | DevWeight::Q5_1 { w, .. }
            | DevWeight::Bf16 { w, .. } => w.buf().cu_deviceptr(),
            DevWeight::F32 { w, .. } => w.buf().cu_deviceptr(),
            DevWeight::Q8_0 { qs, .. }
            | DevWeight::Q8_0Derived { qs, .. }
            | DevWeight::Nvfp4 { qs, .. }
            | DevWeight::Nvfp4Stack { qs, .. }
            | DevWeight::Mxfp8 { qs, .. }
            | DevWeight::Mxfp6 { qs, .. }
            | DevWeight::Fp8B128 { qs, .. } => qs.buf().cu_deviceptr(),
        }
    }

    /// The weight gone without a free of its stack, when it is a stack held
    /// as a room ([`StackRoom`]): its tensor is a view over the room's range,
    /// taken apart here so no `cuMemFree` reaches an address the room maps;
    /// the caller drops the room after, and its drop drains the device. Any
    /// other weight is dropped, as it would be anywhere.
    fn dissolve_view(self) {
        if let DevWeight::KQuant { w, .. } = self {
            drop(w.into_buf());
        }
    }

    /// The device buffers this weight holds, in bytes, in allocation order:
    /// each buffer's element count times its element size, read from the
    /// buffers themselves — what was allocated, never recomputed from the
    /// format, so it is the independent side of every check against
    /// [`CardFormat::buffer_bytes`].
    #[must_use]
    pub fn buffer_bytes(&self) -> Vec<usize> {
        match self {
            DevWeight::KQuant { w, .. } | DevWeight::Q5_0 { w, .. } | DevWeight::Q5_1 { w, .. } => {
                vec![held(w)]
            }
            DevWeight::Q8_0 { qs, d, .. } | DevWeight::Q8_0Derived { qs, d, .. } => {
                vec![held(qs), held(d)]
            }
            DevWeight::F32 { w, .. } => vec![held(w)],
            DevWeight::Bf16 { w, .. } => vec![held(w)],
            DevWeight::Nvfp4 { qs, e, scales, .. }
            | DevWeight::Nvfp4Stack { qs, e, scales, .. } => {
                vec![held(qs), held(e), held(scales)]
            }
            DevWeight::Mxfp8 { qs, e, .. }
            | DevWeight::Mxfp6 { qs, e, .. }
            | DevWeight::Fp8B128 { qs, e, .. } => {
                vec![held(qs), held(e)]
            }
        }
    }

    /// Device bytes held across all planes: the sum of [`DevWeight::buffer_bytes`].
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.buffer_bytes().into_iter().sum()
    }
}

/// Bytes `t`'s buffer holds.
fn held<T: cuda_core::DeviceCopy>(t: &DeviceTensor<T>) -> usize {
    t.buf().len() * std::mem::size_of::<T>()
}

/// One tensor, or one part of a tensor, to upload ([`Weights::add_parts`]): its header entry as
/// the part's (name, type, dims and bytes; the offset is not read), its rows' bytes, one slice a
/// run of rows, in row order, and, for a type that reads them ([`GgmlType::reads_scale`]), the
/// tensor scales its values are multiplied by: one, or one an expert of a stack, in expert order.
pub struct TensorPart<'a> {
    pub info: TensorInfo,
    pub spans: Vec<&'a [u8]>,
    pub scale: Option<Vec<f32>>,
}

/// What [`Weights::add_parts`]' errors name.
const PARTS: &str = "Weights::add_parts";

/// The card format and staging bytes of a part with header entry `t`, from the entry alone: a
/// name no slot takes, a type with no card format, and a size its type and dims do not give are
/// refused by name. NVFP4 is the one type with a card format whose values a tensor scale
/// multiplies; its part carries the scale ([`TensorPart::scale`]). A load checks every part it plans here before it reads any
/// ([`Weights::add_parts`] checks each again with its bytes).
pub fn part_format(t: &TensorInfo) -> Result<(CardFormat, usize), GpuError> {
    part_format_as(t, None)
}

/// [`part_format`] in the card format `card` when given (a load's own choice for the tensor,
/// such as a routed stack its plan holds as the file's blocks), else the type's.
pub(crate) fn part_format_as(
    t: &TensorInfo,
    card: Option<CardFormat>,
) -> Result<(CardFormat, usize), GpuError> {
    file_slot(&t.name)?;
    let format = card.or_else(|| file_format(t)).ok_or_else(|| {
        GpuError::shape(
            PARTS,
            format!(
                "tensor {} has type {}, which no part upload takes",
                t.name, t.ty
            ),
        )
    })?;
    tp::check_bytes(t).map_err(|e| GpuError::shape(PARTS, e.to_string()))?;
    let bytes = usize::try_from(t.dims[0])
        .ok()
        .and_then(|k| format.resident_bytes(t.ty, k as u64, tensor_rows(t) as u64))
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| {
            GpuError::shape(
                PARTS,
                format!("tensor {}: resident bytes pass usize", t.name),
            )
        })?;
    Ok((format, bytes))
}

/// Each part's format (`card`'s, else its type's), shape, scales, spans and staging bytes,
/// checked before anything moves; a name `held` already holds is refused.
fn part_formats(
    parts: &[TensorPart<'_>],
    held: impl Fn(&str) -> bool,
    card: impl Fn(&TensorInfo) -> Option<CardFormat>,
) -> Result<(Vec<CardFormat>, usize), GpuError> {
    let mut seen = BTreeSet::new();
    let mut budget = 0usize;
    let mut formats = Vec::with_capacity(parts.len());
    for p in parts {
        let t = &p.info;
        if !seen.insert(t.name.as_str()) || held(&t.name) {
            return Err(GpuError::shape(PARTS, format!("{} given twice", t.name)));
        }
        let (format, bytes) = part_format_as(t, card(t))?;
        formats.push(format);
        let want = match t.dims.as_slice() {
            [_, _, experts] => *experts,
            _ => 1,
        };
        match (t.ty.reads_scale(), &p.scale) {
            (false, None) => {}
            (true, Some(s))
                if u64::try_from(s.len()).ok() == Some(want) && s.iter().all(|v| v.is_finite()) => {
            }
            (reads, scale) => {
                let carries = scale.as_ref().map_or("none".to_string(), |s| {
                    let finite = s.iter().filter(|v| v.is_finite()).count();
                    format!("{} values, {finite} finite", s.len())
                });
                return Err(GpuError::shape(
                    PARTS,
                    format!(
                        "tensor {}: {} {:?} reads {} finite tensor scales; the part carries {carries}",
                        t.name,
                        t.ty,
                        t.dims,
                        if reads { want } else { 0 }
                    ),
                ));
            }
        }
        let held = p
            .spans
            .iter()
            .try_fold(0usize, |sum, s| sum.checked_add(s.len()));
        if held.and_then(|v| u64::try_from(v).ok()) != Some(t.nbytes) {
            return Err(GpuError::shape(
                PARTS,
                format!(
                    "tensor {}: spans hold {held:?} bytes, want {}",
                    t.name, t.nbytes
                ),
            ));
        }
        budget = budget
            .checked_add(bytes)
            .ok_or_else(|| GpuError::shape(PARTS, "the parts' staging bytes pass usize"))?;
    }
    Ok((formats, budget))
}

/// Upload `parts` through `ring`, whose copies the caller ends with one synchronize, each part
/// in the card format `card` names for it, else its type's ([`part_format`]): every part checked
/// first as [`Weights::add_parts`] checks them, a name `held` holds refused. The uploaded weights
/// by name, for the caller to file once its copies end.
pub(crate) fn stage_parts(
    stream: &CudaStream,
    ring: &mut UploadRing,
    parts: &[TensorPart<'_>],
    held: impl Fn(&str) -> bool,
    card: impl Fn(&TensorInfo) -> Option<CardFormat>,
) -> Result<Vec<(String, DevWeight)>, GpuError> {
    let (formats, _) = part_formats(parts, held, &card)?;
    let mut added = Vec::with_capacity(parts.len());
    for (p, format) in parts.iter().zip(formats) {
        let t = &p.info;
        let dw = upload_rows(
            stream,
            ring,
            PARTS,
            format,
            t,
            tensor_rows(t),
            &p.spans,
            p.scale.clone(),
        )?;
        added.push((t.name.clone(), dw));
    }
    Ok(added)
}

/// The resident weights of a layer range: every `blk.L.*` tensor with L in
/// `layers`, what the architecture derives for those blocks, and — when
/// loaded with globals — the non-block tensors. Load-time only; per-step
/// code reads through `get` and never allocates. The default holds none, for a load that adds
/// its parts a group at a time ([`Weights::add_parts`]).
#[derive(Default)]
pub struct Weights {
    by_name: BTreeMap<String, DevWeight>,
    /// The file ties its head to the token embedding ([`head_tensor`]): `output.weight` is the
    /// resident `token_embd.weight`.
    tied: bool,
    /// The rooms of the stacks held as rooms ([`StackRooms`]), by the stack's name: the
    /// resident weight of that name is a view over its room's range, so it never leaves the
    /// map but through this type's drop.
    rooms: BTreeMap<String, Arc<StackRoom>>,
    /// The stream a load that holds its stacks as rooms reserved them on ([`StackRooms`]):
    /// a fused stack such a load splits ([`Weights::split_fused_w13`]) holds its halves as
    /// rooms on it too. `None` for a load of plain buffers.
    room_stream: Option<Arc<CudaStream>>,
    /// The one allocation of a placed load's dense tensors ([`Slab`]), for a program that packs
    /// them: the weights it holds are views of it. Declared after the map, so it drops after them.
    slab: Option<Slab>,
    /// The table the plan leaves on the host for the card to read in place ([`HostTable`]): its
    /// weight is a view of it, so it too drops after the map.
    table: Option<HostTable>,
    /// The weights this set dropped since it last waited for their frees.
    owed: Owed,
}

/// Device bytes of replaced weights a set leaves to cuda-core's retirement thread before it waits
/// for them. A weight that leaves the set is not free on the card yet: its drop queues a
/// `cuMemFree` on that one thread, which may run it well after the next weight is allocated. A load
/// that joins or splits its weights one after another would so hold, beside the plan's bytes, the
/// parts of every rewrite the thread is behind on, up to all of them, and no plan term counts those.
/// With the wait the card holds at most this much, the parts being rewritten and what is made of
/// them: what the plan keeps for the caches, the scratch and its margin, which a load allocates
/// after its rewrites or not at all, has room for it. Under it the rewrites go on, and the load waits
/// once, after the last of them ([`Weights::derived`]): what it makes next, and the free bytes it
/// reads to size that, have the card without them, or beside at most this much where that wait runs
/// out of its bound.
pub(crate) const OWED: usize = 64 << 20;

/// The weights a set dropped and has not waited for: their device bytes, the most the card may still
/// hold of them, and the name of the last, which a wait that runs out of its bound names.
#[derive(Default)]
struct Owed {
    bytes: usize,
    last: String,
}

impl Owed {
    /// Count `bytes` of weights just dropped, the last of them `name`, and past [`OWED`] owed `wait`
    /// for all.
    fn add(
        &mut self,
        name: &str,
        bytes: usize,
        wait: impl FnOnce() -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        if bytes > 0 {
            self.bytes = self.bytes.saturating_add(bytes);
            name.clone_into(&mut self.last);
        }
        if self.bytes > OWED {
            self.settle(wait)?;
        }
        Ok(())
    }

    /// `wait` for the frees of what is owed, nothing where nothing is. An error of the wait names the
    /// last weight dropped, and the bytes stay owed.
    fn settle(&mut self, wait: impl FnOnce() -> Result<(), GpuError>) -> Result<(), GpuError> {
        if self.bytes == 0 {
            return Ok(());
        }
        wait().map_err(|e| e.for_buffer(&self.last))?;
        self.bytes = 0;
        Ok(())
    }

    /// What a load says that goes on with these bytes owed, its last wait ended by `late`, which
    /// names the last weight dropped.
    fn goes_on(&self, late: &GpuError) -> String {
        format!(
            "weights: the load goes on with up to {} B of the weights it replaced still on the card, \
             and free room is used as read: {late}",
            self.bytes
        )
    }
}

/// A card's dense tensors in one allocation ([`DenseSlab`], which the plan counts): each weight it
/// holds is a view of its place here, which a drop frees nothing of. It is zeroed whole at the
/// load, so a layout's zero tail needs no fill of its own.
///
/// The set that holds it is the only owner of those views: [`Weights::take`] gives none out, and
/// what would free one alone is refused by name ([`Weights::refuse_packed`]).
pub(crate) struct Slab {
    plan: DenseSlab,
    words: DeviceBuffer<u32>,
}

/// The token embedding a card's kernels read on the host
/// ([`::model::placement::Segment::read_in_place`]): its device buffers in one allocation of pinned
/// host memory mapped into the card's addresses, in upload order, each from a multiple of
/// [`SLAB_ALIGN`]. A kernel reads it at the same address form as a tensor on the card; the host
/// writes it at the load (the ring's [`UploadRing::writes_on_host`]), once.
pub(crate) struct HostTable {
    name: String,
    places: Vec<Range<u64>>,
    page: Arc<MappedHost>,
    ctx: Arc<CudaContext>,
}

impl HostTable {
    /// The table card `card` of `rows` reads on the host, zeroed; `None` where the plan leaves
    /// none there. Two of them are refused by name: a stage has one embedding.
    pub(crate) fn of_card(
        stream: &CudaStream,
        model: &ModelTensors,
        rows: &[Row],
        card: usize,
    ) -> Result<Option<HostTable>, GpuError> {
        let mut made: Option<HostTable> = None;
        for row in rows {
            for seg in row.uploads(card).filter(|s| s.read_in_place()) {
                let t = model.tensors.get(row.tensor).ok_or_else(|| {
                    GpuError::shape(PLACED, format!("placement row names tensor {}", row.tensor))
                })?;
                if let Some(held) = &made {
                    return Err(placed_refusal(
                        t,
                        format!("is read on the host beside {}", held.name),
                    ));
                }
                let mut end = 0u64;
                let places: Vec<Range<u64>> = seg
                    .buffer_bytes(t, model.experts)
                    .map_err(|e| GpuError::plan(PLACED, e))?
                    .into_iter()
                    .map(|bytes| {
                        let start = end.next_multiple_of(SLAB_ALIGN);
                        end = start + bytes;
                        start..end
                    })
                    .collect();
                let bytes = usize::try_from(end)
                    .ok()
                    .filter(|&b| b > 0)
                    .ok_or_else(|| placed_refusal(t, format!("is {end} bytes on the host")))?;
                let ctx = stream.context();
                made = Some(HostTable {
                    name: t.name.clone(),
                    places,
                    page: Arc::new(MappedHost::new(
                        ctx,
                        bytes,
                        "cuMemHostAlloc (the token embedding)",
                    )?),
                    ctx: Arc::clone(ctx),
                });
            }
        }
        Ok(made)
    }

    /// The table's bytes as the card addresses them.
    fn alloc(&self) -> Alloc<'_> {
        Alloc {
            base: self.page.dev_at(0),
            bytes: self.page.bytes(),
            ctx: &self.ctx,
        }
    }
}

impl Drop for HostTable {
    fn drop(&mut self) {
        // No launch that reads the table may still run when its memory goes; an error is kept on
        // the context.
        self.ctx.record_err(self.ctx.bind_to_thread());
        self.ctx.record_err(crate::capsync::ctx_sync_in_drop(
            &self.ctx,
            "HostTable::drop",
        ));
    }
}

/// One allocation that tensors are cut from, at the card's addresses.
#[derive(Clone, Copy)]
struct Alloc<'s> {
    base: sys::CUdeviceptr,
    bytes: usize,
    ctx: &'s Arc<CudaContext>,
}

impl Slab {
    /// The slab card `card` of `rows` loads `model`'s dense tensors into, zeroed on `stream`;
    /// `None` where the plan has none ([`DenseSlab::of_card`]). `stream`'s context must be
    /// current.
    pub(crate) fn of_card(
        stream: &CudaStream,
        model: &ModelTensors,
        rows: &[Row],
        card: usize,
    ) -> Result<Option<Slab>, GpuError> {
        let Some(plan) =
            DenseSlab::of_card(model, rows, card).map_err(|e| GpuError::plan(PLACED, e))?
        else {
            return Ok(None);
        };
        let bytes = usize::try_from(plan.bytes())
            .ok()
            .filter(|b| b.is_multiple_of(size_of::<u32>()))
            .ok_or_else(|| GpuError::shape(PLACED, format!("a slab of {} bytes", plan.bytes())))?;
        let words = DeviceBuffer::zeroed(stream, bytes / size_of::<u32>()).map_err(|e| {
            crate::room::elastic::no_buffer(PLACED, Some(bytes), e)
                .for_buffer("the slab of the card's dense tensors")
        })?;
        Ok(Some(Slab { plan, words }))
    }

    /// The slab's bytes on the card.
    fn alloc(&self) -> Alloc<'_> {
        Alloc {
            base: self.words.cu_deviceptr(),
            bytes: self.words.num_bytes(),
            ctx: self.words.context(),
        }
    }
}

impl Alloc<'_> {
    /// The `rows` x `cols` elements of `T` from byte `at`, as a tensor that owns nothing. Refused
    /// by name when they leave the allocation or start off `T`'s alignment.
    ///
    /// # Safety
    ///
    /// The tensor must be dropped before the allocation is, and nothing else may write its bytes
    /// while it is read.
    unsafe fn view<T: DeviceCopy>(
        &self,
        name: &str,
        at: u64,
        rows: usize,
        cols: usize,
    ) -> Result<DeviceTensor<T>, GpuError> {
        let inside = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(size_of::<T>()))
            .and_then(|b| at.checked_add(b as u64))
            .is_some_and(|end| end <= self.bytes as u64);
        let ptr = self.base + at;
        if !inside || !ptr.is_multiple_of(align_of::<T>() as u64) {
            return Err(GpuError::shape(
                PLACED,
                format!(
                    "tensor {name}: {rows} rows of {cols} {}-byte elements from byte {at} of an \
                     allocation of {} bytes",
                    size_of::<T>(),
                    self.bytes
                ),
            ));
        }
        // SAFETY: the tensor lies inside the allocation, checked above, and the caller drops it
        // before the allocation.
        let buf = unsafe { borrowed::<T>(ptr, rows * cols, self.ctx) };
        DeviceTensor::from_buf(buf, rows, cols)
    }

    /// Whether the device address `at` lies in this allocation.
    fn holds(&self, at: sys::CUdeviceptr) -> bool {
        (self.base..self.base + self.bytes as u64).contains(&at)
    }
}

/// [`DeviceTensor::unfilled`] for a buffer of the weight `name`, which a refusal of card memory
/// then names.
///
/// # Safety
///
/// [`DeviceTensor::unfilled`]'s contract.
unsafe fn unfilled_for<T: DeviceCopy>(
    stream: &CudaStream,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<DeviceTensor<T>, GpuError> {
    // SAFETY: the caller's contract.
    unsafe { DeviceTensor::unfilled(stream, rows, cols) }.map_err(|e| e.for_buffer(name))
}

/// Where one tensor's upload gets its device buffers, one after another in upload order: its
/// places in the card's slab or in the host's table ([`HostTable`]), or an allocation a buffer.
struct Buffers<'s> {
    name: &'s str,
    places: Option<(Alloc<'s>, std::slice::Iter<'s, Range<u64>>)>,
}

impl<'s> Buffers<'s> {
    /// Those of tensor `name` in the slab or the host's table of `homes`; allocations of their own
    /// where neither holds the tensor.
    fn of(name: &'s str, homes: Homes<'s>) -> Buffers<'s> {
        let slab = homes
            .slab
            .and_then(|s| Some((s.alloc(), s.plan.place(name)?.iter())));
        let table = homes
            .table
            .filter(|t| t.name == name)
            .map(|t| (t.alloc(), t.places.iter()));
        Buffers {
            name,
            places: slab.or(table),
        }
    }

    /// The next buffer, its bytes unwritten: refused by name where the plan has another size for
    /// its place, since what the plan counted is then not what the upload needs.
    ///
    /// # Safety
    ///
    /// [`DeviceTensor::unfilled`]'s contract, and the tensor must be dropped before the allocation
    /// its place is in.
    unsafe fn unfilled<T: DeviceCopy>(
        &mut self,
        stream: &CudaStream,
        rows: usize,
        cols: usize,
    ) -> Result<DeviceTensor<T>, GpuError> {
        let Some((alloc, places)) = &mut self.places else {
            // SAFETY: the caller's contract.
            return unsafe { unfilled_for(stream, self.name, rows, cols) };
        };
        let bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(size_of::<T>()));
        match places.next() {
            Some(p) if bytes.is_some_and(|b| b as u64 == p.end - p.start) => {
                // SAFETY: the caller's contract; the plan gives each place to one buffer.
                unsafe { alloc.view(self.name, p.start, rows, cols) }
            }
            place => Err(GpuError::shape(
                PLACED,
                format!(
                    "tensor {}: a buffer of {rows} rows of {cols} {}-byte elements, the plan has \
                     {place:?} for it",
                    self.name,
                    size_of::<T>()
                ),
            )),
        }
    }

    /// The next buffer, zeroed on `stream`.
    ///
    /// # Safety
    ///
    /// The tensor must be dropped before the allocation its place is in.
    unsafe fn zeroed<T: DeviceCopy>(
        &mut self,
        stream: &CudaStream,
        rows: usize,
        cols: usize,
    ) -> Result<DeviceTensor<T>, GpuError> {
        if self.places.is_none() {
            return DeviceTensor::zeroed(stream, rows, cols).map_err(|e| e.for_buffer(self.name));
        }
        // SAFETY: the slab was zeroed whole on the load's stream, the host's table by the host
        // when it was made, and no other buffer has this place, so every byte is written; the
        // caller drops the tensor before the allocation.
        unsafe { self.unfilled(stream, rows, cols) }
    }

    /// Refused by name unless the upload took every place the plan has for it.
    fn end(mut self) -> Result<(), GpuError> {
        match self.places.as_mut().and_then(|(_, places)| places.next()) {
            None => Ok(()),
            Some(place) => Err(GpuError::shape(
                PLACED,
                format!(
                    "tensor {}: the plan has {place:?} for a buffer the upload does not make",
                    self.name
                ),
            )),
        }
    }
}

/// What an upload's buffers are cut from where they are not allocations of their own: the rooms
/// of the stacks a load holds as rooms, the slab of its dense tensors, the table it leaves on the
/// host.
#[derive(Clone, Copy, Default)]
struct Homes<'r> {
    rooms: Option<&'r StackRooms>,
    slab: Option<&'r Slab>,
    table: Option<&'r HostTable>,
}

#[cfg(test)]
impl Weights {
    /// A set that holds no tensor: for a test that drives a model's reset or position through a
    /// body that reads no weight.
    pub(crate) fn empty() -> Weights {
        Weights {
            by_name: BTreeMap::new(),
            tied: false,
            rooms: BTreeMap::new(),
            room_stream: None,
            slab: None,
            table: None,
            owed: Owed::default(),
        }
    }
}

impl Drop for Weights {
    fn drop(&mut self) {
        // A roomed stack's tensor is a view over its room's range: taken apart without a free
        // here, before the rooms (a field) drop and unmap what it addressed.
        for name in self.rooms.keys() {
            if let Some(w) = self.by_name.remove(name) {
                w.dissolve_view();
            }
        }
    }
}

/// The stacks of a placed load held as rooms ([`StackRoom`]): the file tensors whose card
/// upload is reserved whole, every page the plan's rows lie on backed at load, and the stream
/// the rooms reserve on. A stack named in `capacity` is reserved for that many slots, the
/// plan's rows backed and the rest left for the residency machine's fill
/// ([`StackRoom::with_backed`]); one not named there is reserved for its rows alone. A tensor
/// not named here, or not uploaded as file blocks ([`CardFormat::KQuant`]), is a plain buffer.
pub struct StackRooms {
    names: BTreeSet<String>,
    stream: Arc<CudaStream>,
    capacity: BTreeMap<String, usize>,
}

impl StackRooms {
    /// The tensors `names` held as rooms on `stream`'s device, each reserved for its rows.
    pub(crate) fn new(names: BTreeSet<String>, stream: Arc<CudaStream>) -> StackRooms {
        StackRooms {
            names,
            stream,
            capacity: BTreeMap::new(),
        }
    }

    /// [`StackRooms::new`] with the stacks `capacity` names reserved for that many slots: a
    /// capacity below a stack's uploaded rows is refused by name at the upload.
    pub(crate) fn with_capacity(mut self, capacity: BTreeMap<String, usize>) -> StackRooms {
        self.capacity = capacity;
        self
    }

    /// The slots stack `name` is reserved for, when the capacity names it.
    fn capacity_of(&self, name: &str) -> Option<usize> {
        self.capacity.get(name).copied()
    }
}

/// A weight's one plane and width in a format [`Weights::join_rows`] joins
/// by rows, `None` for another format.
type PlaneOf<T> = for<'a> fn(&'a DevWeight) -> Option<(&'a DeviceTensor<T>, usize)>;

impl Weights {
    /// Upload the tensors of `layers` (and the non-block tensors when
    /// `globals`) of `split` in the device format each kernel consumes: the
    /// names are chosen first — a `blk.` name without a layer number is an
    /// error before anything is uploaded — and [`Weights::load_where`]
    /// uploads them, each from its own shard. A tensor whose type has no
    /// device format is an error naming the tensor and type — never a silent
    /// skip. File tensors only: what an architecture derives from them is
    /// filed afterwards, through `Weights::insert_derived`. A file with the
    /// non-block tensors and no `output.weight` ties its head to the token
    /// embedding ([`head_tensor`]): `get("output.weight")` answers the one
    /// resident embedding, so every reader of the head finds it by its one
    /// name and no second copy is uploaded.
    pub fn load(
        stream: &CudaStream,
        split: &Split,
        layers: Range<usize>,
        globals: bool,
    ) -> Result<Weights, GpuError> {
        Weights::load_as(stream, split, layers, globals, &|_| None)
    }

    /// [`Weights::load`] with each tensor in the card format `card` gives it, and in its type's
    /// own where `card` gives none: a model's description
    /// ([`ModelTensors::card_format`]) picks a format no file type loads in by itself, as BF16
    /// words a kernel widens as it reads them.
    pub(crate) fn load_as(
        stream: &CudaStream,
        split: &Split,
        layers: Range<usize>,
        globals: bool,
        card: CardOf<'_>,
    ) -> Result<Weights, GpuError> {
        let n_layers = split
            .arch_get_u64("block_count")
            .ok_or(GpuError::metadata("Weights::load", "block_count"))?
            as usize;
        if layers.start > layers.end || layers.end > n_layers {
            return Err(GpuError::shape(
                "Weights::load",
                format!("layer range {layers:?} outside 0..{n_layers}"),
            ));
        }
        let mut keep = BTreeSet::new();
        for (_, t) in split.iter_tensors() {
            let take = match block_index(&t.name)? {
                Some(l) => layers.contains(&l),
                None => globals,
            };
            if take {
                keep.insert(t.name.as_str());
            }
        }
        let tied = globals && head_tensor(split) == EMBED_TENSOR;
        Weights::load_named(stream, split, |name| keep.contains(name), tied, card)
    }

    /// Upload every segment `plan` puts on card `card` ([`Weights::load_rows`]
    /// of the plan's rows), and — when `card_dontneed` — release each
    /// uploaded segment's file pages from the page cache as soon as its
    /// bytes are staged ([`PageDrop`]; the device copies read the ring's
    /// pinned slots, not the file, so no copy reads a released page): the plan names every later reader of the file, and none of them reads
    /// a card segment's bytes. Whole pages inside the segment's bytes only,
    /// so a page shared with a host segment or a neighbouring tensor stays;
    /// the token embedding and the engram tables, read from the file by
    /// every step, are never released.
    pub fn load_placed(
        stream: &CudaStream,
        split: &Split,
        plan: &Plan<'_>,
        card: usize,
        card_dontneed: bool,
    ) -> Result<Weights, GpuError> {
        let release = card_dontneed.then(|| PageDrop::new(split));
        Weights::load_placed_rooms(stream, split, plan, card, release, None)
    }

    /// [`Weights::load_placed`] with `release` in place of its own (`None` keeps
    /// every page), and the stacks `rooms` names held as rooms
    /// ([`StackRoom`]): each reserved whole with every page backed, so with
    /// nothing released its address, length and bytes are a plain buffer's.
    /// `None`: every stack a plain buffer.
    pub(crate) fn load_placed_rooms(
        stream: &CudaStream,
        split: &Split,
        plan: &Plan<'_>,
        card: usize,
        mut release: Option<PageDrop<'_>>,
        rooms: Option<&StackRooms>,
    ) -> Result<Weights, GpuError> {
        load_segments(
            stream,
            split,
            (plan.model, &plan.rows, card),
            release.as_mut(),
            rooms,
            None,
        )
    }

    /// Upload every segment of `rows` (placement rows of `model`'s tensors)
    /// on card `card`, from `split`, in the segment's card format: a whole
    /// tensor, or an expert stack's listed experts, their rows gathered into
    /// one buffer in the list's order, so the `_sel` kernels address expert
    /// `list[s]` as slot `s`. Segments on other devices are skipped; a tensor
    /// with two segments on one card is refused. A segment whose upload is
    /// not its `resident_bytes` is an error naming the tensor: placement and
    /// loader share one arithmetic, so a difference means the rows are not a
    /// placement of this file. `stream`'s context is made current first —
    /// allocations land in the calling thread's current context, and a
    /// process with one context per card must be on this card's.
    pub fn load_rows(
        stream: &CudaStream,
        split: &Split,
        model: &ModelTensors,
        rows: &[Row],
        card: usize,
    ) -> Result<Weights, GpuError> {
        load_segments(stream, split, (model, rows, card), None, None, None)
    }

    /// [`Weights::load_rows`] for a process that reads those rows from `split`
    /// no more (a tier node's open, [`crate::host::node`]): each uploaded
    /// segment's whole file pages leave the page cache as soon as its bytes are
    /// staged ([`PageDrop`]), as [`Weights::load_placed`] releases them with
    /// `card_dontneed`. `beside` takes each segment's file bytes, a slice a span, on a thread
    /// beside its upload and before that release, one segment at a time in the rows' order: a
    /// second reader of the bytes the upload reads costs the drive nothing.
    pub(crate) fn load_rows_released(
        stream: &CudaStream,
        split: &Split,
        model: &ModelTensors,
        rows: &[Row],
        card: usize,
        beside: &Beside<'_>,
    ) -> Result<Weights, GpuError> {
        let mut release = PageDrop::new(split);
        load_segments(
            stream,
            split,
            (model, rows, card),
            Some(&mut release),
            None,
            Some(beside),
        )
    }

    /// Upload every tensor of `split` whose name `keep` accepts, each from
    /// its own shard, in the device format its kernel consumes — the one
    /// uploader of a file without a placement plan: [`Weights::load`]'s layer
    /// range, or the one layer or one piece of a step a gate makes resident.
    /// A kept tensor whose type has no device format is an error naming it.
    /// One staging ring carries the whole load's copies, and one synchronize
    /// ends them.
    pub fn load_where(
        stream: &CudaStream,
        split: &Split,
        keep: impl FnMut(&str) -> bool,
    ) -> Result<Weights, GpuError> {
        Weights::load_named(stream, split, keep, false, &|_| None)
    }

    /// [`Weights::load_where`] with each kept tensor in the format `card` gives it, its type's own
    /// where `card` answers `None`: a load's own choice for a tensor its type has no format for by
    /// itself, such as a routed MXFP4 stack the card leg reads in the file's blocks
    /// (`accepts::leg_card_format`). A format the tensor's type does not load in is refused by
    /// name as [`Weights::load_where`] refuses a type with none.
    pub fn load_where_as(
        stream: &CudaStream,
        split: &Split,
        keep: impl FnMut(&str) -> bool,
        card: &dyn Fn(&TensorInfo) -> Option<CardFormat>,
    ) -> Result<Weights, GpuError> {
        Weights::load_named(stream, split, keep, false, card)
    }

    /// Upload `parts` beside the weights held, each a tensor or a part of one that a caller cut
    /// from its source, in the device format its kernel consumes, as [`Weights::load_where`]
    /// uploads a whole tensor: [`TensorPart::info`] states the part's name, type and dims,
    /// [`TensorPart::spans`] holds its rows' bytes in row order and [`TensorPart::scale`] its
    /// tensor scales. A name given twice or held already, one a derived weight would take, a type
    /// with no device format, scales a type reads missing, of another count or not finite, scales
    /// a type does not read, a shape unlike its byte count and spans unlike the part's bytes are
    /// refused by name before any of `parts` moves. One staging ring carries their copies, and one
    /// synchronize ends them.
    pub fn add_parts(
        &mut self,
        stream: &CudaStream,
        parts: &[TensorPart<'_>],
    ) -> Result<(), GpuError> {
        let held = |name: &str| self.by_name.contains_key(name);
        let (_, budget) = part_formats(parts, held, |_| None)?;
        stream.context().bind_to_thread()?;
        let mut ring = UploadRing::new(stream, budget)?;
        let added = stage_parts(stream, &mut ring, parts, held, |_| None)?;
        ring.finish(stream)?;
        self.by_name.extend(added);
        Ok(())
    }

    /// Take the weights `names` out of the set and free them, the last step of a rewrite: the
    /// copies that read them have drained. An error is [`Weights::owe`]'s.
    fn free_replaced(&mut self, stream: &CudaStream, names: &[&str]) -> Result<(), GpuError> {
        let (mut last, mut dropped) = ("", 0);
        for &name in names {
            if let Some(w) = self.by_name.remove(name) {
                last = name;
                dropped += w.resident_bytes();
            }
        }
        self.owe(stream, last, dropped)
    }

    /// Count `bytes` device bytes of weights just dropped, the last of them `name`, and past
    /// [`OWED`] of them wait until cuda-core's retirement thread has freed every one.
    ///
    /// # Errors
    ///
    /// [`GpuError::Retirement`], naming the weight, when the thread did not get to them within its
    /// bound. The set is then between two forms and must not be used, as after any error of a rewrite.
    fn owe(&mut self, stream: &CudaStream, name: &str, bytes: usize) -> Result<(), GpuError> {
        (self.owed).add(name, bytes, || {
            crate::tensor::try_settle_retirements(stream)
        })
    }

    /// What `derive` makes of this set, a load's rewrites of the weights it uploaded, and then the
    /// wait for the frees of those they replaced, where any are still owed: what the load allocates
    /// next, and the card's free bytes it reads to size that, have the card without them. A rewrite
    /// made outside it leaves the card up to [`OWED`] bytes behind for a moment.
    ///
    /// A last wait that runs out of its bound ends no load: no more than [`OWED`] bytes are owed
    /// then, so the load goes on, the free bytes used as they read. It says so in one line on stderr,
    /// with the last weight's name and the bytes, which stay owed.
    ///
    /// # Errors
    ///
    /// `derive`'s, a wait between two of its rewrites among them ([`Weights::owe`]), and any of the
    /// last wait but [`GpuError::Retirement`].
    pub fn derived<D>(
        &mut self,
        stream: &CudaStream,
        derive: impl FnOnce(&CudaStream, &mut Weights) -> Result<D, GpuError>,
    ) -> Result<D, GpuError> {
        self.derived_then(
            |w| derive(stream, w),
            || crate::tensor::try_settle_retirements(stream),
            |line| eprintln!("{line}"),
        )
    }

    /// [`Weights::derived`] with the wait, and what takes its line, arguments.
    fn derived_then<D>(
        &mut self,
        derive: impl FnOnce(&mut Weights) -> Result<D, GpuError>,
        wait: impl FnOnce() -> Result<(), GpuError>,
        say: impl FnOnce(String),
    ) -> Result<D, GpuError> {
        let made = derive(self)?;
        match self.owed.settle(wait) {
            Err(late @ GpuError::Retirement { .. }) => say(self.owed.goes_on(&late)),
            settled => settled?,
        }
        Ok(made)
    }

    /// The device bytes of replaced weights this set has not waited for: 0 once a load has handed
    /// it on ([`Weights::derived`]).
    #[cfg(test)]
    pub(crate) fn owed_bytes(&self) -> usize {
        self.owed.bytes
    }

    /// Upload `parts` in the place of the weights held under their names: a load that reads a
    /// tensor's rows in another order than the file's. [`Weights::add_parts`]' rules hold, but each
    /// name must be held already, by a weight of the part's device bytes. The old weights are freed
    /// before the new ones go up, all but [`OWED`] bytes at most, so the card never holds both. After
    /// an error some names are missing or replaced, and the weights must not be used.
    /// Load-time only, before anything keeps a buffer of these weights.
    pub fn replace_parts(
        &mut self,
        stream: &CudaStream,
        parts: &[TensorPart<'_>],
    ) -> Result<(), GpuError> {
        let names: Vec<&str> = parts.iter().map(|p| p.info.name.as_str()).collect();
        self.refuse_packed(PARTS, &names)?;
        let mut old = BTreeMap::new();
        for &name in &names {
            let dw = self.by_name.get(name).ok_or_else(|| {
                GpuError::shape(PARTS, format!("{name} replaces a weight that is not held"))
            })?;
            old.insert(name.to_owned(), dw.resident_bytes());
        }
        self.free_replaced(stream, &names)?;
        self.add_parts(stream, parts)?;
        for (name, bytes) in old {
            let new = self.resident(PARTS, &name)?.resident_bytes();
            if new != bytes {
                return Err(GpuError::shape(
                    PARTS,
                    format!("{name} is {new} device bytes in the place of {bytes}"),
                ));
            }
        }
        Ok(())
    }

    /// No tensor yet, for a load that files its parts one by one ([`Weights::stage_part`]) and
    /// holds the stacks `rooms` names as rooms, the dense tensors of `slab` in it and the
    /// embedding of `table` on the host.
    pub(crate) fn staging(
        rooms: Option<&StackRooms>,
        slab: Option<Slab>,
        table: Option<HostTable>,
    ) -> Weights {
        let mut w = Weights::default();
        w.room_stream = rooms.map(|r| Arc::clone(&r.stream));
        w.slab = slab;
        w.table = table;
        w
    }

    /// The memory the host writes of an upload into these weights, for the ring that carries it
    /// ([`UploadRing::writes_on_host`]): the host table's.
    pub(crate) fn host_page(&self) -> Option<Arc<MappedHost>> {
        self.table.as_ref().map(|t| Arc::clone(&t.page))
    }

    /// Upload `part` through `ring` as [`stage_parts`] does and file it, a stack `rooms` names as
    /// a room. The caller ends the ring's copies before anything reads the weight, and drops the
    /// ring before these weights.
    pub(crate) fn stage_part(
        &mut self,
        stream: &CudaStream,
        ring: &mut UploadRing,
        part: &TensorPart<'_>,
        card: impl Fn(&TensorInfo) -> Option<CardFormat>,
        rooms: Option<&StackRooms>,
    ) -> Result<(), GpuError> {
        let held = |name: &str| self.by_name.contains_key(name);
        let (formats, _) = part_formats(std::slice::from_ref(part), held, &card)?;
        let t = &part.info;
        for format in formats {
            let homes = Homes {
                rooms,
                slab: self.slab.as_ref(),
                table: self.table.as_ref(),
            };
            let (dw, room, _) = upload_rows_in(
                stream,
                ring,
                (PARTS, format, homes),
                t,
                tensor_rows(t),
                &part.spans,
                part.scale.clone(),
            )?;
            self.by_name.insert(t.name.clone(), dw);
            if let Some(room) = room {
                self.rooms.insert(t.name.clone(), Arc::new(room));
            }
        }
        Ok(())
    }

    /// Split the resident fused w13 stack `name` — every expert
    /// `2 · rows_half` rows, its gate rows above its up rows — into the gate
    /// and up stacks [`crate::w13_split::split_w13`] writes, filed under the
    /// derived names [`crate::w13_split::gate_of`] and
    /// [`crate::w13_split::up_of`] build and returned, in the stack's own
    /// resident form, each a room ([`StackRoom`]) on a load that holds its
    /// stacks as rooms and splits a word stack ([`roomed_half`]), so a
    /// residency machine gives back a released slot's halves with its down.
    /// The fused stack leaves the map and its buffers are
    /// freed, so nothing is resident twice; the halves' device copies are
    /// synchronized before they are. A stack of another form, not whole
    /// experts of that many rows, a name that is not resident, a stack held
    /// as a room and a derived name already resident are each refused by
    /// name. Load-time only.
    pub fn split_fused_w13(
        &mut self,
        stream: &CudaStream,
        name: &str,
        rows_half: usize,
    ) -> Result<(String, String), GpuError> {
        self.refuse_roomed(crate::w13_split::WHAT, &[name])?;
        self.refuse_packed(crate::w13_split::WHAT, &[name])?;
        let (gate, up) = (
            crate::w13_split::gate_of(name),
            crate::w13_split::up_of(name),
        );
        derived_slot_free(&self.by_name, &gate)?;
        derived_slot_free(&self.by_name, &up)?;
        let Some(fused) = self.get(name) else {
            return Err(GpuError::tensor(
                crate::w13_split::WHAT,
                name,
                "a resident weight",
            ));
        };
        let halves = crate::w13_split::split_w13(stream, (fused, name), rows_half)
            .map_err(|e| e.for_buffer(&format!("a half of {name}")))?;
        // The halves' copies read the fused stack's buffers: drain them
        // before it leaves the map and drops.
        stream.synchronize()?;
        self.free_replaced(stream, &[name])?;
        for (half, w) in [(&gate, halves.0), (&up, halves.1)] {
            let plain = w.resident_bytes();
            let (w, room) = match &self.room_stream {
                Some(on) => roomed_half(on, w).map_err(|e| e.for_buffer(half))?,
                None => (w, None),
            };
            self.by_name.insert(half.clone(), w);
            if let Some(room) = room {
                self.rooms.insert(half.clone(), Arc::new(room));
                // The half's plain buffer went with the copy into its room.
                self.owe(stream, half, plain)?;
            }
        }
        Ok((gate, up))
    }

    /// [`Weights::load_where`], and with `tied` the token embedding is also the head
    /// ([`Weights::get`]); each tensor in the format `card` gives it ([`Weights::load_as`]).
    fn load_named(
        stream: &CudaStream,
        split: &Split,
        mut keep: impl FnMut(&str) -> bool,
        tied: bool,
        card: CardOf<'_>,
    ) -> Result<Weights, GpuError> {
        stream.context().bind_to_thread()?;
        let mut by_name = BTreeMap::new();
        let kept: Vec<&TensorInfo> = split
            .iter_tensors()
            .map(|(_, t)| t)
            .filter(|t| keep(&t.name))
            .collect();
        // The ring is made after `by_name` and drops before it: its drop
        // drains the copies, so no buffer of a refused load is freed while a
        // copy still writes it.
        let budget = kept.iter().map(|t| upload_budget(t)).sum();
        let mut ring = UploadRing::reading(stream, budget, split)?;
        ring.report_load(budget);
        for t in kept {
            file_slot(&t.name)?;
            by_name.insert(
                t.name.clone(),
                upload_file_tensor_with(
                    &mut ring,
                    stream,
                    &split.runs(&t.name)?,
                    t,
                    card(t),
                    |n| {
                        let (s, info) = split.find(n)?;
                        Some((split.shard(s)?, info))
                    },
                )?,
            );
        }
        ring.finish(stream)?;
        Ok(Weights {
            by_name,
            tied,
            rooms: BTreeMap::new(),
            room_stream: None,
            slab: None,
            table: None,
            owed: Owed::default(),
        })
    }

    /// File `w` as a derived weight under `name`. The `derived.` prefix keeps
    /// it out of the file-tensor namespace: a name without it is refused, and
    /// so is a name already resident, so a derived weight never shadows a
    /// file tensor or another derived one.
    pub(crate) fn insert_derived(&mut self, name: String, w: DevWeight) -> Result<(), GpuError> {
        derived_slot_free(&self.by_name, &name)?;
        self.by_name.insert(name, w);
        Ok(())
    }

    /// Whether every part is resident in one format at one width `k` — the
    /// parts [`Weights::join_rows`] joins; a missing part is not joinable.
    #[must_use]
    pub fn joinable(&self, parts: &[&str]) -> bool {
        let key = |name: &str| {
            self.by_name.get(name).map(|w| {
                let ty = match w {
                    DevWeight::KQuant { ty, .. } => Some(*ty),
                    _ => None,
                };
                (std::mem::discriminant(w), ty, w.k())
            })
        };
        let first = parts.first().and_then(|n| key(n));
        first.is_some() && parts.iter().all(|n| key(n) == first)
    }

    /// Move the K-quant weights `parts` — one type, one row width — into one
    /// row stream filed as the derived weight `joint`: part `i`'s rows follow
    /// part `i − 1`'s, so one gemv over `joint` computes every part's rows,
    /// each row the bits its own tensor gives (the kernels address a row by
    /// its byte offset). The parts leave the map and their buffers are freed,
    /// so nothing is resident twice and the resident bytes are unchanged.
    /// Refused unless every part is resident as a K-quant of the first
    /// part's type and width, and every part but the last ends on a word
    /// boundary (its rows' bytes a multiple of 4). F32 and BF16 parts join
    /// the same way ([`Weights::join_plane_rows`]) when the first part is one
    /// of those, and Q8_0, MXFP8 or FP8_B128 parts plane by plane
    /// ([`Weights::join_byte_rows`]) when it is one of those.
    /// Load-time only: the copies are synchronized before the parts are
    /// freed.
    pub fn join_rows(
        &mut self,
        stream: &CudaStream,
        parts: &[&str],
        joint: String,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Weights::join_rows";
        derived_slot_free(&self.by_name, &joint)?;
        self.refuse_roomed(WHAT, parts)?;
        if parts.iter().any(|p| self.packed(p)) {
            return self.join_in_place(parts, joint);
        }
        match parts.first().and_then(|&n| self.by_name.get(n)) {
            Some(DevWeight::F32 { .. }) => {
                return self.join_plane_rows(
                    stream,
                    (parts, joint),
                    1,
                    |w| match w {
                        DevWeight::F32 { w, k } => Some((w, *k)),
                        _ => None,
                    },
                    |w, k| DevWeight::F32 { w, k },
                );
            }
            Some(DevWeight::Bf16 { .. }) => {
                return self.join_plane_rows(
                    stream,
                    (parts, joint),
                    2,
                    |w| match w {
                        DevWeight::Bf16 { w, k } => Some((w, *k)),
                        _ => None,
                    },
                    |w, k| DevWeight::Bf16 { w, k },
                );
            }
            Some(DevWeight::Q8_0 { .. }) => {
                return self.join_byte_rows(
                    stream,
                    (parts, joint),
                    |k| (k / 4, k / 32),
                    |w| match w {
                        DevWeight::Q8_0 { qs, d, k } => Some((qs, d, *k)),
                        _ => None,
                    },
                    |qs, d, k| DevWeight::Q8_0 { qs, d, k },
                );
            }
            Some(DevWeight::Mxfp8 { .. }) => {
                return self.join_byte_rows(
                    stream,
                    (parts, joint),
                    |k| (k / 4, E4m3Scales::e_cols(k)),
                    |w| match w {
                        DevWeight::Mxfp8 { qs, e, k } => Some((qs, e, *k)),
                        _ => None,
                    },
                    |qs, e, k| DevWeight::Mxfp8 { qs, e, k },
                );
            }
            Some(DevWeight::Mxfp6 { .. }) => {
                return self.join_byte_rows(
                    stream,
                    (parts, joint),
                    |k| (E4m3Scales::Mxfp6.code_cols(k), E4m3Scales::e_cols(k)),
                    |w| match w {
                        DevWeight::Mxfp6 { qs, e, k } => Some((qs, e, *k)),
                        _ => None,
                    },
                    |qs, e, k| DevWeight::Mxfp6 { qs, e, k },
                );
            }
            Some(DevWeight::Fp8B128 { .. }) => {
                let one_a_row = parts.iter().all(|p| {
                    matches!(
                        self.by_name.get(*p),
                        Some(DevWeight::Fp8B128 {
                            scales: E4m3Scales::Fp8Rows,
                            ..
                        })
                    )
                });
                let scales = E4m3Scales::fp8(one_a_row);
                return self.join_byte_rows(
                    stream,
                    (parts, joint),
                    |k| (k / 4, E4m3Scales::e_cols(k)),
                    |w| match w {
                        DevWeight::Fp8B128 { qs, e, k, .. } => Some((qs, e, *k)),
                        _ => None,
                    },
                    |qs, e, k| DevWeight::Fp8B128 { qs, e, k, scales },
                );
            }
            _ => {}
        }
        let (ty, k, w) = self
            .copy_kquant_rows(stream, WHAT, parts)
            .map_err(|e| e.for_buffer(&joint))?;
        stream.synchronize()?;
        self.free_replaced(stream, parts)?;
        self.by_name.insert(joint, DevWeight::KQuant { ty, w, k });
        Ok(())
    }

    /// [`Weights::join_rows`] of parts that lie end to end in the load's slab, as its plan puts
    /// the parts of a joint ([`::model::placement::SlabPlace::Part`]): the joint is a view of
    /// their bytes, in the same order, and nothing is copied or freed. Refused by name unless
    /// every part is a plane of f32 or bf16 rows of the first part's format and width that
    /// starts where the one before it ends.
    fn join_in_place(&mut self, parts: &[&str], joint: String) -> Result<(), GpuError> {
        const WHAT: &str = "Weights::join_rows";
        let Some(slab) = &self.slab else {
            return Err(GpuError::state(WHAT, "a slab that holds the parts"));
        };
        // The joint so far: where it starts and ends, its rows, its width and its element.
        let mut held: Option<(u64, u64, usize, (usize, bool))> = None;
        for &name in parts {
            let plane = match self.by_name.get(name) {
                Some(DevWeight::F32 { w, k }) => Some((w.buf().num_bytes(), w.rows(), (*k, false))),
                Some(DevWeight::Bf16 { w, k }) => Some((w.buf().num_bytes(), w.rows(), (*k, true))),
                _ => None,
            };
            let at = self.by_name.get(name).map(DevWeight::at);
            let (Some((bytes, rows, shape)), Some(at)) = (plane, at) else {
                return Err(GpuError::tensor(
                    WHAT,
                    name,
                    "f32 or bf16 rows in the load's slab",
                ));
            };
            let (start, end, above, of) = held.unwrap_or((at, at, 0, shape));
            if at != end || of != shape {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "{name} at {at:#x} (K={}, bf16 {}) does not follow the parts before it, \
                         which end at {end:#x} (K={}, bf16 {})",
                        shape.0, shape.1, of.0, of.1
                    ),
                ));
            }
            held = Some((start, end + bytes as u64, above + rows, of));
        }
        let Some((start, _, rows, (k, words))) = held else {
            return Err(GpuError::shape(WHAT, "no parts to join"));
        };
        let at = start
            .checked_sub(slab.words.cu_deviceptr())
            .ok_or_else(|| GpuError::shape(WHAT, format!("{joint} starts before the slab")))?;
        let w = if words {
            // SAFETY: the parts' own bytes, which lie in the slab (checked by `view`); the parts
            // leave the map below and this set drops its weights before the slab.
            let w = unsafe { slab.alloc().view(&joint, at, rows, k / 2)? };
            DevWeight::Bf16 { w, k }
        } else {
            // SAFETY: as above.
            let w = unsafe { slab.alloc().view(&joint, at, rows, k)? };
            DevWeight::F32 { w, k }
        };
        for name in parts {
            self.by_name.remove(*name);
        }
        self.by_name.insert(joint, w);
        Ok(())
    }

    /// [`Weights::join_rows`] over a copy, the parts K-quants: the joint
    /// holds every part's rows in order and the parts stay resident beside
    /// it, for the arms that still read them alone. The copies are enqueued
    /// on `stream` and ordered by it. Load-time only.
    pub fn join_rows_copy(
        &mut self,
        stream: &CudaStream,
        parts: &[&str],
        joint: String,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Weights::join_rows_copy";
        derived_slot_free(&self.by_name, &joint)?;
        self.refuse_roomed(WHAT, parts)?;
        let (ty, k, w) = self
            .copy_kquant_rows(stream, WHAT, parts)
            .map_err(|e| e.for_buffer(&joint))?;
        self.by_name.insert(joint, DevWeight::KQuant { ty, w, k });
        Ok(())
    }

    /// The K-quant `parts`' rows in one new `rows × cols` tensor, part `i`'s
    /// after part `i − 1`'s, each part's bytes copied into it on `stream`:
    /// the tensor [`Weights::join_rows`] and [`Weights::join_rows_copy`]
    /// file. Refused unless every part is resident as a K-quant of the first
    /// part's type and width, and every part but the last ends on a word
    /// boundary.
    fn copy_kquant_rows(
        &mut self,
        stream: &CudaStream,
        what: &'static str,
        parts: &[&str],
    ) -> Result<(GgmlType, usize, DeviceTensor<u32>), GpuError> {
        let mut shape: Option<(GgmlType, usize, usize)> = None;
        let mut rows = 0usize;
        let mut spans = Vec::with_capacity(parts.len());
        for (i, &name) in parts.iter().enumerate() {
            let Some(DevWeight::KQuant { ty, w, k }) = self.by_name.get(name) else {
                return Err(GpuError::shape(
                    what,
                    format!("{name} is not resident as a K-quant"),
                ));
            };
            let row_bytes = ty
                .type_size()
                .and_then(|b| usize::try_from(b).ok())
                .map(|b| b * (k / 256))
                .ok_or_else(|| GpuError::shape(what, format!("{name} is {ty}")))?;
            let want = *shape.get_or_insert((*ty, *k, w.cols()));
            if want != (*ty, *k, w.cols()) {
                return Err(GpuError::shape(
                    what,
                    format!(
                        "{name} is {ty} K={k} in {} words a row; {} is {} K={} in {}",
                        w.cols(),
                        parts[0],
                        want.0,
                        want.1,
                        want.2
                    ),
                ));
            }
            let bytes = w.rows() * row_bytes;
            if i + 1 < parts.len() && !bytes.is_multiple_of(4) {
                return Err(GpuError::shape(
                    what,
                    format!("{name}'s {bytes} row bytes end inside a word"),
                ));
            }
            spans.push(bytes.div_ceil(4));
            rows += w.rows();
        }
        let Some((ty, k, cols)) = shape else {
            return Err(GpuError::shape(what, "no parts to join"));
        };
        let w = DeviceTensor::<u32>::zeroed(stream, rows, cols)?;
        let base = w.buf().cu_deviceptr();
        let mut at = 0usize;
        for (&name, &words) in parts.iter().zip(&spans) {
            let Some(DevWeight::KQuant { w: part, .. }) = self.by_name.get(name) else {
                return Err(GpuError::shape(what, format!("{name} left the map")));
            };
            let off = u64::try_from(at * 4)
                .map_err(|_| GpuError::shape(what, format!("word {at} passes u64")))?;
            // SAFETY: the words `at .. at + words` lie inside the joint's
            // `rows · cols` (each part's stream is at most its `rows · cols`),
            // and the part's first `words` inside its own buffer; both are
            // `cuMemAlloc` allocations that outlive the windows, which are
            // released below and free nothing.
            let (mut dst, src) = unsafe {
                (
                    window::<u32>(base + off, words, stream.context()),
                    window::<u32>(part.buf().cu_deviceptr(), words, stream.context()),
                )
            };
            let copied = dst.copy_from_device_raw(&src, stream);
            drop(ManuallyDrop::into_inner(dst));
            drop(ManuallyDrop::into_inner(src));
            copied?;
            at += words;
        }
        Ok((ty, k, w))
    }

    /// [`Weights::join_rows`] over parts in one plane of `per` values an
    /// element (F32 one, BF16's words two): every part resident in the first
    /// part's format at its width `k`, their rows one after another in one
    /// `rows × k / per` tensor filed as `joint` in that format (a router's
    /// expert rows with a shared expert's gate row below them). `plane` reads
    /// a part's plane and width, `None` for another format; `wrap` files the
    /// joined plane. The parts leave the map and their buffers are freed.
    /// Refused unless every part is of that format and width.
    fn join_plane_rows<T: DeviceCopy>(
        &mut self,
        stream: &CudaStream,
        (parts, joint): (&[&str], String),
        per: usize,
        plane: PlaneOf<T>,
        wrap: fn(DeviceTensor<T>, usize) -> DevWeight,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Weights::join_rows";
        let mut width: Option<usize> = None;
        let mut rows = 0usize;
        let mut found = Vec::with_capacity(parts.len());
        for &name in parts {
            let Some((w, k)) = self.by_name.get(name).and_then(plane) else {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{name} is not resident in the format of {}", parts[0]),
                ));
            };
            let want = *width.get_or_insert(k);
            if k != want || w.cols() * per != want {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{name} is K={k}; {} is K={want}", parts[0]),
                ));
            }
            rows += w.rows();
            found.push(w);
        }
        let Some(k) = width else {
            return Err(GpuError::shape(WHAT, "no parts to join"));
        };
        let cols = k / per;
        // SAFETY: the parts' rows sum to `rows` and each is copied whole
        // below, one after another, so every element is written on `stream`;
        // a failed copy returns, dropping the tensor unread.
        let w = unsafe { unfilled_for::<T>(stream, &joint, rows, cols)? };
        let base = w.buf().cu_deviceptr();
        let mut at = 0usize;
        for part in found {
            let len = part.rows() * cols;
            let off = u64::try_from(at * size_of::<T>())
                .map_err(|_| GpuError::shape(WHAT, format!("element {at} passes u64")))?;
            // SAFETY: the elements `at .. at + len` lie inside the joint's
            // `rows · cols` (the parts' rows sum to `rows`), and the part's
            // `len` elements are its whole buffer; both are `cuMemAlloc`
            // allocations that outlive the windows, which are released below
            // and free nothing.
            let (mut dst, src) = unsafe {
                (
                    window::<T>(base + off, len, stream.context()),
                    window::<T>(part.buf().cu_deviceptr(), len, stream.context()),
                )
            };
            let copied = dst.copy_from_device_raw(&src, stream);
            drop(ManuallyDrop::into_inner(dst));
            drop(ManuallyDrop::into_inner(src));
            copied?;
            at += len;
        }
        stream.synchronize()?;
        self.free_replaced(stream, parts)?;
        self.by_name.insert(joint, wrap(w, k));
        Ok(())
    }

    /// [`Weights::join_rows`] over parts in two planes, codes and scales
    /// (Q8_0, MXFP8, MXFP6 or FP8_B128): every part resident in the first part's format at its
    /// width `k`, `cols(k)` words and entries a row of the two planes,
    /// their rows one after another in each of the two planes (`qs` words,
    /// the scales), filed as `joint` in that format — every row the bits its
    /// own tensor holds. `planes` reads a part's planes and width, `None` for
    /// another format; `wrap` files the joined planes. The parts leave the map
    /// and their buffers are freed. Refused unless every part is of that
    /// format and width.
    fn join_byte_rows<S: DeviceCopy>(
        &mut self,
        stream: &CudaStream,
        (parts, joint): (&[&str], String),
        cols: fn(usize) -> (usize, usize),
        planes: PartPlanes<S>,
        wrap: impl FnOnce(DeviceTensor<u32>, DeviceTensor<S>, usize) -> DevWeight,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Weights::join_rows";
        let mut width: Option<usize> = None;
        let mut rows = 0usize;
        let mut found = Vec::with_capacity(parts.len());
        for &name in parts {
            let Some((qs, d, k)) = self.by_name.get(name).and_then(planes) else {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{name} is not resident in the format of {}", parts[0]),
                ));
            };
            let want = *width.get_or_insert(k);
            if k != want || (qs.cols(), d.cols()) != cols(want) || qs.rows() != d.rows() {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "{name} is K={k} in {}x{} words and {}x{} scales; {} is K={want}",
                        qs.rows(),
                        qs.cols(),
                        d.rows(),
                        d.cols(),
                        parts[0]
                    ),
                ));
            }
            rows += d.rows();
            found.push((qs, d));
        }
        let Some(k) = width else {
            return Err(GpuError::shape(WHAT, "no parts to join"));
        };
        let (code_cols, scale_cols) = cols(k);
        // SAFETY: the parts' rows sum to `rows` and each part's codes are
        // copied whole below, one after another, so every code element is
        // written on `stream`; a failed copy returns, dropping it unread.
        let qs = unsafe { unfilled_for::<u32>(stream, &joint, rows, code_cols)? };
        // SAFETY: as the codes, each part's scales are copied whole below, so
        // every scale element is written; a failed copy drops it unread.
        let d = unsafe { unfilled_for::<S>(stream, &joint, rows, scale_cols)? };
        let (qs_base, d_base) = (qs.buf().cu_deviceptr(), d.buf().cu_deviceptr());
        let mut at = 0usize;
        for (part_qs, part_d) in found {
            let n = part_d.rows();
            let (words, scales) = (n * code_cols, n * scale_cols);
            let qs_off = u64::try_from(at * code_cols * size_of::<u32>())
                .map_err(|_| GpuError::shape(WHAT, format!("row {at} passes u64")))?;
            let d_off = u64::try_from(at * scale_cols * size_of::<S>())
                .map_err(|_| GpuError::shape(WHAT, format!("row {at} passes u64")))?;
            // SAFETY: rows `at .. at + n` of each plane lie inside the joint's
            // `rows` (the parts' rows sum to `rows`), and each window over the
            // part is that plane's whole buffer; all are `cuMemAlloc`
            // allocations that outlive the windows, which are released below
            // and free nothing.
            let (mut dst_qs, src_qs, mut dst_d, src_d) = unsafe {
                (
                    window::<u32>(qs_base + qs_off, words, stream.context()),
                    window::<u32>(part_qs.buf().cu_deviceptr(), words, stream.context()),
                    window::<S>(d_base + d_off, scales, stream.context()),
                    window::<S>(part_d.buf().cu_deviceptr(), scales, stream.context()),
                )
            };
            let copied = dst_qs
                .copy_from_device_raw(&src_qs, stream)
                .and_then(|()| dst_d.copy_from_device_raw(&src_d, stream));
            drop(ManuallyDrop::into_inner(dst_qs));
            drop(ManuallyDrop::into_inner(src_qs));
            drop(ManuallyDrop::into_inner(dst_d));
            drop(ManuallyDrop::into_inner(src_d));
            copied?;
            at += n;
        }
        stream.synchronize()?;
        self.free_replaced(stream, parts)?;
        self.by_name.insert(joint, wrap(qs, d, k));
        Ok(())
    }

    /// Rename the resident weight `src` to `dst` in zero copies. Refused by
    /// name when `src` is a roomed stack, absent, or `dst` is already resident.
    pub fn rename(&mut self, src: &str, dst: String) -> Result<(), GpuError> {
        const WHAT: &str = "Weights::rename";
        self.refuse_roomed(WHAT, &[src])?;
        if self.by_name.contains_key(&dst) {
            return Err(GpuError::shape(WHAT, format!("{dst} is already resident")));
        }
        let w = self
            .by_name
            .remove(src)
            .ok_or_else(|| GpuError::tensor(WHAT, src, "a resident weight"))?;
        self.by_name.insert(dst, w);
        Ok(())
    }

    /// Copy rows `r0 .. r0 + n` of `src`, a plane of the weight `name`, into a fresh
    /// `n × src.cols()` tensor on `stream`.
    fn slice_plane<T: DeviceCopy>(
        (what, name): (&'static str, &str),
        stream: &CudaStream,
        src: &DeviceTensor<T>,
        r0: usize,
        n: usize,
    ) -> Result<DeviceTensor<T>, GpuError> {
        let cols = src.cols();
        // SAFETY: all `n * cols` elements are written by the copy below on
        // `stream`; a failed copy drops the tensor unread.
        let out = unsafe { unfilled_for::<T>(stream, name, n, cols)? };
        let len = n * cols;
        let off = u64::try_from(r0 * cols * size_of::<T>())
            .map_err(|_| GpuError::shape(what, format!("row {r0} passes u64")))?;
        // SAFETY: `r0 + n <= src.rows()` by caller check; both allocations are
        // `cuMemAlloc` buffers that outlive the released windows.
        let (mut dst, src_w) = unsafe {
            (
                window::<T>(out.buf().cu_deviceptr(), len, stream.context()),
                window::<T>(src.buf().cu_deviceptr() + off, len, stream.context()),
            )
        };
        let copied = dst.copy_from_device_raw(&src_w, stream);
        drop(ManuallyDrop::into_inner(dst));
        drop(ManuallyDrop::into_inner(src_w));
        copied?;
        Ok(out)
    }

    /// Split a resident row-major weight `src` along its rows into `dst_a`
    /// (`0 .. first_rows`) and `dst_b` (`first_rows .. rows`) in `src`'s own
    /// resident format, freeing `src`. Supports F32, BF16, Q8_0, MXFP8,
    /// FP8_B128 and word-aligned K-quants. Load-time only.
    pub fn split_rows(
        &mut self,
        stream: &CudaStream,
        src: &str,
        first_rows: usize,
        dst_a: String,
        dst_b: String,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Weights::split_rows";
        self.refuse_roomed(WHAT, &[src])?;
        self.refuse_packed(WHAT, &[src])?;
        if dst_a == dst_b {
            return Err(GpuError::shape(
                WHAT,
                format!("split targets share name {dst_a}"),
            ));
        }
        for name in [&dst_a, &dst_b] {
            if self.by_name.contains_key(name) {
                return Err(GpuError::shape(WHAT, format!("{name} is already resident")));
            }
        }
        let Some(orig) = self.by_name.get(src) else {
            return Err(GpuError::tensor(WHAT, src, "a resident weight"));
        };
        let total = orig.rows();
        if first_rows == 0 || first_rows >= total {
            return Err(GpuError::shape(
                WHAT,
                format!("{src} has {total} rows; cannot split at {first_rows}"),
            ));
        }
        let second_rows = total - first_rows;
        let (wa, wb) = match orig {
            DevWeight::F32 { w, k } => (
                DevWeight::F32 {
                    w: Self::slice_plane((WHAT, src), stream, w, 0, first_rows)?,
                    k: *k,
                },
                DevWeight::F32 {
                    w: Self::slice_plane((WHAT, src), stream, w, first_rows, second_rows)?,
                    k: *k,
                },
            ),
            DevWeight::Bf16 { w, k } => (
                DevWeight::Bf16 {
                    w: Self::slice_plane((WHAT, src), stream, w, 0, first_rows)?,
                    k: *k,
                },
                DevWeight::Bf16 {
                    w: Self::slice_plane((WHAT, src), stream, w, first_rows, second_rows)?,
                    k: *k,
                },
            ),
            DevWeight::Q8_0 { qs, d, k } => (
                DevWeight::Q8_0 {
                    qs: Self::slice_plane((WHAT, src), stream, qs, 0, first_rows)?,
                    d: Self::slice_plane((WHAT, src), stream, d, 0, first_rows)?,
                    k: *k,
                },
                DevWeight::Q8_0 {
                    qs: Self::slice_plane((WHAT, src), stream, qs, first_rows, second_rows)?,
                    d: Self::slice_plane((WHAT, src), stream, d, first_rows, second_rows)?,
                    k: *k,
                },
            ),
            DevWeight::Mxfp8 { qs, e, k } => (
                DevWeight::Mxfp8 {
                    qs: Self::slice_plane((WHAT, src), stream, qs, 0, first_rows)?,
                    e: Self::slice_plane((WHAT, src), stream, e, 0, first_rows)?,
                    k: *k,
                },
                DevWeight::Mxfp8 {
                    qs: Self::slice_plane((WHAT, src), stream, qs, first_rows, second_rows)?,
                    e: Self::slice_plane((WHAT, src), stream, e, first_rows, second_rows)?,
                    k: *k,
                },
            ),
            DevWeight::Mxfp6 { qs, e, k } => (
                DevWeight::Mxfp6 {
                    qs: Self::slice_plane((WHAT, src), stream, qs, 0, first_rows)?,
                    e: Self::slice_plane((WHAT, src), stream, e, 0, first_rows)?,
                    k: *k,
                },
                DevWeight::Mxfp6 {
                    qs: Self::slice_plane((WHAT, src), stream, qs, first_rows, second_rows)?,
                    e: Self::slice_plane((WHAT, src), stream, e, first_rows, second_rows)?,
                    k: *k,
                },
            ),
            DevWeight::Fp8B128 { qs, e, k, scales } => (
                DevWeight::Fp8B128 {
                    scales: *scales,
                    qs: Self::slice_plane((WHAT, src), stream, qs, 0, first_rows)?,
                    e: Self::slice_plane((WHAT, src), stream, e, 0, first_rows)?,
                    k: *k,
                },
                DevWeight::Fp8B128 {
                    scales: *scales,
                    qs: Self::slice_plane((WHAT, src), stream, qs, first_rows, second_rows)?,
                    e: Self::slice_plane((WHAT, src), stream, e, first_rows, second_rows)?,
                    k: *k,
                },
            ),
            DevWeight::KQuant { ty, w, k } => {
                let bsz = ty
                    .blck_size()
                    .and_then(|b| usize::try_from(b).ok())
                    .ok_or_else(|| GpuError::shape(WHAT, format!("{src} is {ty}")))?;
                let row_bytes = ty
                    .type_size()
                    .and_then(|b| usize::try_from(b).ok())
                    .map(|b| b * (*k / bsz))
                    .ok_or_else(|| GpuError::shape(WHAT, format!("{src} is {ty}")))?;
                let a_bytes = first_rows * row_bytes;
                let b_bytes = second_rows * row_bytes;
                if !a_bytes.is_multiple_of(4) || !b_bytes.is_multiple_of(4) {
                    return Err(GpuError::shape(
                        WHAT,
                        format!(
                            "{src} ({ty}, row {row_bytes} B): split at {first_rows}/{second_rows} \
                             is not word-aligned"
                        ),
                    ));
                }
                let a_words = a_bytes / 4;
                let b_words = b_bytes / 4;
                let cols = w.cols();
                let copy_span =
                    |r: usize, off_w: usize, n_w: usize| -> Result<DeviceTensor<u32>, GpuError> {
                        let out = DeviceTensor::<u32>::zeroed(stream, r, cols)
                            .map_err(|e| e.for_buffer(src))?;
                        let off = u64::try_from(off_w * size_of::<u32>()).map_err(|_| {
                            GpuError::shape(WHAT, format!("word {off_w} passes u64"))
                        })?;
                        // SAFETY: `n_w <= r * cols` and `off_w + n_w <= w.buf().len()` because
                        // `a_bytes + b_bytes == total * row_bytes`; both buffers outlive the
                        // released windows.
                        let (mut dst, src_w) = unsafe {
                            (
                                window::<u32>(out.buf().cu_deviceptr(), n_w, stream.context()),
                                window::<u32>(w.buf().cu_deviceptr() + off, n_w, stream.context()),
                            )
                        };
                        let copied = dst.copy_from_device_raw(&src_w, stream);
                        drop(ManuallyDrop::into_inner(dst));
                        drop(ManuallyDrop::into_inner(src_w));
                        copied?;
                        Ok(out)
                    };
                (
                    DevWeight::KQuant {
                        ty: *ty,
                        w: copy_span(first_rows, 0, a_words)?,
                        k: *k,
                    },
                    DevWeight::KQuant {
                        ty: *ty,
                        w: copy_span(second_rows, a_words, b_words)?,
                        k: *k,
                    },
                )
            }
            _ => {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{src}: unsupported resident format for row split"),
                ));
            }
        };
        stream.synchronize()?;
        self.free_replaced(stream, &[src])?;
        self.by_name.insert(dst_a, wa);
        self.by_name.insert(dst_b, wb);
        Ok(())
    }

    /// Split a resident Q8_0, BF16 or F32 weight `src` into `dst_a`
    /// (`0 .. first_rows`, keeping `src`'s format) and `dst_b`
    /// (`first_rows .. rows`, widened exactly to [`DevWeight::F32`]), freeing
    /// `src`. Used for merged `[hc_*_down | hc_*_inject]` tensors where the
    /// tiny inject tail is read in F32. Load-time only.
    pub fn split_rows_f32_tail(
        &mut self,
        stream: &CudaStream,
        src: &str,
        first_rows: usize,
        dst_a: String,
        dst_b: String,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Weights::split_rows_f32_tail";
        self.refuse_roomed(WHAT, &[src])?;
        self.refuse_packed(WHAT, &[src])?;
        if dst_a == dst_b {
            return Err(GpuError::shape(
                WHAT,
                format!("split targets share name {dst_a}"),
            ));
        }
        for name in [&dst_a, &dst_b] {
            if self.by_name.contains_key(name) {
                return Err(GpuError::shape(WHAT, format!("{name} is already resident")));
            }
        }
        let Some(orig) = self.by_name.get(src) else {
            return Err(GpuError::tensor(WHAT, src, "a resident weight"));
        };
        if matches!(orig, DevWeight::F32 { .. }) {
            return self.split_rows(stream, src, first_rows, dst_a, dst_b);
        }
        let total = orig.rows();
        if first_rows == 0 || first_rows >= total {
            return Err(GpuError::shape(
                WHAT,
                format!("{src} has {total} rows; cannot split at {first_rows}"),
            ));
        }
        let second_rows = total - first_rows;
        if let DevWeight::Q8_0 { qs, d, k } = orig {
            let k = *k;
            let tail_qs = Self::slice_plane((WHAT, src), stream, qs, first_rows, second_rows)?;
            let tail_d = Self::slice_plane((WHAT, src), stream, d, first_rows, second_rows)?;
            let hqs = tail_qs.buf().to_host_vec(stream)?;
            let hd = tail_d.buf().to_host_vec(stream)?;
            let mut vals = vec![0.0f32; second_rows * k];
            for (b, &scale_bits) in hd.iter().enumerate() {
                let scale = crate::flash::half_bits_to_f32(scale_bits);
                let base = b * 32;
                for w_idx in 0..8 {
                    let word = hqs[b * 8 + w_idx];
                    for j in 0..4 {
                        let code = ((word >> (8 * j)) as u8 as i8) as f32;
                        vals[base + w_idx * 4 + j] = code * scale;
                    }
                }
            }
            let wb = DevWeight::F32 {
                w: DeviceTensor::upload(stream, &vals, second_rows, k)
                    .map_err(|e| e.for_buffer(&dst_b))?,
                k,
            };
            // Pad `dst_a` to a multiple of 16 rows (zero-padded tail) so wide
            // `enqueue_gemm32` computes `[down | inject]` in one fused GEMM
            // without an extra `f32_tile_gemm` launch. Decode only reads the
            // first `first_rows` rows.
            let pad_rows = total.next_multiple_of(16);
            let wa = if pad_rows == total {
                stream.synchronize()?;
                self.by_name.remove(src).expect("checked above")
            } else {
                let (qs_cols, d_cols) = (qs.cols(), d.cols());
                let mut pqs = DeviceTensor::<u32>::zeroed(stream, pad_rows, qs_cols)
                    .map_err(|e| e.for_buffer(&dst_a))?;
                let mut pd = DeviceTensor::<u16>::zeroed(stream, pad_rows, d_cols)
                    .map_err(|e| e.for_buffer(&dst_a))?;
                crate::WindowMut::of_mut(pqs.buf_mut(), 0, qs.buf().len())?
                    .copy_from_device_raw(qs.buf(), stream)?;
                crate::WindowMut::of_mut(pd.buf_mut(), 0, d.buf().len())?
                    .copy_from_device_raw(d.buf(), stream)?;
                stream.synchronize()?;
                self.free_replaced(stream, &[src])?;
                DevWeight::Q8_0 { qs: pqs, d: pd, k }
            };
            self.by_name.insert(dst_a, wa);
            self.by_name.insert(dst_b, wb);
            return Ok(());
        }
        let (wa, wb) = match orig {
            DevWeight::Bf16 { w, k } => {
                let k = *k;
                let a = DevWeight::Bf16 {
                    w: Self::slice_plane((WHAT, src), stream, w, 0, first_rows)?,
                    k,
                };
                let tail = Self::slice_plane((WHAT, src), stream, w, first_rows, second_rows)?;
                let hw = tail.buf().to_host_vec(stream)?;
                let mut vals = Vec::with_capacity(second_rows * k);
                for word in hw {
                    vals.push(f32::from_bits((word & 0xffff) << 16));
                    vals.push(f32::from_bits(word & 0xffff_0000));
                }
                let b = DevWeight::F32 {
                    w: DeviceTensor::upload(stream, &vals, second_rows, k)
                        .map_err(|e| e.for_buffer(&dst_b))?,
                    k,
                };
                (a, b)
            }
            _ => {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{src}: expected Q8_0, BF16 or F32 for split_rows_f32_tail"),
                ));
            }
        };
        stream.synchronize()?;
        self.free_replaced(stream, &[src])?;
        self.by_name.insert(dst_a, wa);
        self.by_name.insert(dst_b, wb);
        Ok(())
    }

    /// The resident weight for `name` — a file tensor name, or the `derived.`
    /// name an architecture filed a derived weight under.
    pub fn get(&self, name: &str) -> Option<&DevWeight> {
        let name = if self.tied && name == HEAD_TENSOR {
            EMBED_TENSOR
        } else {
            name
        };
        self.by_name.get(name)
    }

    /// The resident set's own copy of the name `name` holds a weight under,
    /// which a view of the weight (a [`crate::card_leg::LegStacks`]) keeps
    /// for its refusals; `None` where [`Weights::get`] finds nothing by
    /// exactly that name.
    pub fn name_of(&self, name: &str) -> Option<&str> {
        self.by_name.get_key_value(name).map(|(k, _)| k.as_str())
    }

    /// Move the weight `name` out of the resident set: the caller owns its
    /// buffers and [`Weights::get`] no longer finds it. `None` when no entry
    /// has exactly that name (a tied head is the embedding's entry, not its
    /// own); the caller names the error.
    ///
    /// # Panics
    /// On a stack held as a room ([`Weights::stack_room`]): its tensor is a
    /// view the weights' drop takes apart, never one a caller frees. On a
    /// tensor of the load's slab ([`Slab`]) or its host table ([`HostTable`]): a view the
    /// allocation must outlive.
    pub fn take(&mut self, name: &str) -> Option<DevWeight> {
        assert!(
            !self.rooms.contains_key(name),
            "Weights::take: {name} is a stack held as a room, which stays resident"
        );
        assert!(
            !self.packed(name),
            "Weights::take: {name} lies in an allocation of the load's, which stays resident"
        );
        self.by_name.remove(name)
    }

    /// The room of the stack `name` when the load held it as one
    /// ([`StackRooms`]): the pages a residency machine gives back and backs
    /// again. `None` for a plain buffer.
    pub(crate) fn stack_room(&self, name: &str) -> Option<&Arc<StackRoom>> {
        self.rooms.get(name)
    }

    /// Where the stack `name` starts on the card and its bytes, for a stack held as the file's
    /// block rows; another layout is refused by name.
    pub(crate) fn stack_words(
        &self,
        what: &'static str,
        name: &str,
    ) -> Result<(cuda_core::sys::CUdeviceptr, usize), GpuError> {
        match self.resident(what, name)? {
            DevWeight::KQuant { w, .. } => Ok((w.buf().cu_deviceptr(), w.buf().num_bytes())),
            _ => Err(GpuError::tensor(
                what,
                name,
                "a stack of the file's block rows",
            )),
        }
    }

    /// Refused by name when one of `names` is a stack held as a room: the
    /// callers below free the buffers of what they move out of the map.
    fn refuse_roomed(&self, what: &'static str, names: &[&str]) -> Result<(), GpuError> {
        match names.iter().find(|n| self.rooms.contains_key(**n)) {
            Some(name) => Err(GpuError::tensor(
                what,
                *name,
                "a plain buffer: it is a stack held as a room",
            )),
            None => Ok(()),
        }
    }

    /// Whether the weight `name` is a view of the load's slab or of its host table.
    fn packed(&self, name: &str) -> bool {
        let slab = self.slab.as_ref().map(Slab::alloc);
        let table = self.table.as_ref().map(HostTable::alloc);
        self.by_name
            .get(name)
            .is_some_and(|w| [slab, table].into_iter().flatten().any(|a| a.holds(w.at())))
    }

    /// Refused by name when one of `names` lies in the load's slab or its host table: the callers
    /// free what they move out of the map, and neither allocation frees a part of itself. The
    /// program's rule names such a tensor ([`::model::placement::SlabPlace::Freed`]).
    fn refuse_packed(&self, what: &'static str, names: &[&str]) -> Result<(), GpuError> {
        match names.iter().find(|n| self.packed(n)) {
            Some(name) => Err(GpuError::tensor(
                what,
                *name,
                "a buffer of its own: it lies in an allocation of the load's, and its program's \
                 slab rule does not say that it is freed",
            )),
            None => Ok(()),
        }
    }

    /// Re-upload the resident file tensor `name` of `split` in `format`, a
    /// layout its type has ([`CardFormat::holds`]): for a body loaded by
    /// [`Weights::load`] whose routed card entry reads a stack in another
    /// layout than [`CardFormat::of`] names (a Q8_0 down's file blocks as
    /// words). The resident form is freed before the upload. A name not
    /// resident or not in the file, a format the type has not and a type whose
    /// values a tensor scale multiplies are refused by name. Load-time only.
    pub fn relayout(
        &mut self,
        stream: &CudaStream,
        split: &Split,
        name: &str,
        format: CardFormat,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Weights::relayout";
        let (shard, t) = split
            .find(name)
            .ok_or_else(|| GpuError::tensor(WHAT, name, "a tensor of the file"))?;
        if !format.holds(t.ty) || t.ty.reads_scale() {
            let detail = format!("tensor {name} of {} has no {format:?} layout here", t.ty);
            return Err(GpuError::shape(WHAT, detail));
        }
        let gguf = split
            .shard(shard)
            .ok_or_else(|| GpuError::tensor(WHAT, name, "a shard the split holds"))?;
        let src = gguf.data(t)?;
        self.refuse_roomed(WHAT, &[name])?;
        self.refuse_packed(WHAT, &[name])?;
        if !self.by_name.contains_key(name) {
            return Err(GpuError::tensor(WHAT, name, "a resident weight"));
        }
        self.free_replaced(stream, &[name])?;
        let mut ring = UploadRing::new(stream, upload_budget(t))?;
        let dw = upload_rows(
            stream,
            &mut ring,
            WHAT,
            format,
            t,
            tensor_rows(t),
            &[src],
            None,
        )?;
        ring.finish(stream)?;
        self.by_name.insert(name.to_owned(), dw);
        Ok(())
    }

    /// The resident weight `name`, refused by name as `what`'s when absent.
    pub fn resident(&self, what: &'static str, name: &str) -> Result<&DevWeight, GpuError> {
        self.get(name)
            .ok_or_else(|| GpuError::tensor(what, name, "a resident weight"))
    }

    /// The two planes (`qs`, `d`) of the resident Q8_0 weight `name`; any
    /// other variant is refused by name as `what`'s.
    pub fn q8_planes(
        &self,
        what: &'static str,
        name: &str,
    ) -> Result<(&DeviceTensor<u32>, &DeviceTensor<u16>), GpuError> {
        match self.resident(what, name)? {
            DevWeight::Q8_0 { qs, d, .. } => Ok((qs, d)),
            _ => Err(GpuError::tensor(what, name, "a q8_0 weight")),
        }
    }

    /// The planes and the scale of the resident NVFP4 weight `name`; any
    /// other variant is refused by name as `what`'s.
    pub fn nvfp4(&self, what: &'static str, name: &str) -> Result<Nvfp4Weight<'_>, GpuError> {
        match self.resident(what, name)? {
            DevWeight::Nvfp4 { qs, e, scale, .. } => Ok(Nvfp4Weight {
                qs,
                e,
                scale: *scale,
            }),
            _ => Err(GpuError::tensor(what, name, "an nvfp4 weight")),
        }
    }

    /// The planes of the resident E4M3 weight `name` (MXFP8, MXFP6 or FP8_B128) and
    /// the scales they hold; any other variant is refused by name as
    /// `what`'s.
    pub fn e4m3(&self, what: &'static str, name: &str) -> Result<E4m3Weight<'_>, GpuError> {
        let (qs, e, scales) = match self.resident(what, name)? {
            DevWeight::Mxfp8 { qs, e, .. } => (qs, e, E4m3Scales::Mxfp8),
            DevWeight::Mxfp6 { qs, e, .. } => (qs, e, E4m3Scales::Mxfp6),
            DevWeight::Fp8B128 { qs, e, scales, .. } => (qs, e, *scales),
            _ => {
                let want = "an mxfp8, mxfp6 or fp8_b128 weight";
                return Err(GpuError::tensor(what, name, want));
            }
        };
        Ok(E4m3Weight { qs, e, scales })
    }

    /// The words of the resident BF16 weight `name` (rows × k/2); any other
    /// variant is refused by name as `what`'s.
    pub fn bf16(&self, what: &'static str, name: &str) -> Result<&DeviceTensor<u32>, GpuError> {
        match self.resident(what, name)? {
            DevWeight::Bf16 { w, .. } => Ok(w),
            _ => Err(GpuError::tensor(what, name, "a bf16 weight")),
        }
    }

    /// The planes and the experts' scales of the resident NVFP4 stack
    /// `name`; any other variant is refused by name as `what`'s.
    pub fn nvfp4_stack(&self, what: &'static str, name: &str) -> Result<Nvfp4Stack<'_>, GpuError> {
        match self.resident(what, name)? {
            DevWeight::Nvfp4Stack { qs, e, scales, .. } => Ok(Nvfp4Stack { qs, e, scales }),
            _ => Err(GpuError::tensor(what, name, "an nvfp4 stack")),
        }
    }

    /// The resident F32 tensor `name` (an f32 file tensor, or a bf16 one
    /// decoded at load); any other variant is refused by name as `what`'s.
    pub fn f32_tensor(
        &self,
        what: &'static str,
        name: &str,
    ) -> Result<&DeviceTensor<f32>, GpuError> {
        match self.resident(what, name)? {
            DevWeight::F32 { w, .. } => Ok(w),
            _ => Err(GpuError::tensor(what, name, "an f32 tensor")),
        }
    }

    /// The resident F32 tensor `name` as the buffer a kernel reads (a norm
    /// gain, a bias); refused as [`Weights::f32_tensor`] is.
    pub fn f32_buf(&self, what: &'static str, name: &str) -> Result<&DeviceBuffer<f32>, GpuError> {
        self.f32_tensor(what, name).map(DeviceTensor::buf)
    }

    /// Every resident name, sorted.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.by_name.keys().map(String::as_str)
    }

    /// Total bytes held on the card (file tensors plus derived): the table the card reads on the
    /// host ([`HostTable`]) takes none of them.
    pub fn resident_bytes(&self) -> usize {
        self.by_name
            .iter()
            .filter(|(name, _)| self.table.as_ref().is_none_or(|t| t.name != **name))
            .map(|(_, w)| w.resident_bytes())
            .sum()
    }

    /// `src`, a plane of a weight of this set, read back into a new `Vec`: from the host's own
    /// memory where it lies in the table the card reads there ([`HostTable`]), copied from the
    /// card otherwise ([`crate::to_host`]). Blocking.
    pub fn to_host<T: HostFill>(
        &self,
        stream: &CudaStream,
        src: &DeviceBuffer<T>,
    ) -> Result<Vec<T>, GpuError> {
        let held = self.table.as_ref().and_then(|t| {
            let off = src.cu_deviceptr().checked_sub(t.page.dev_at(0))?;
            t.page.bytes_at(usize::try_from(off).ok()?, src.num_bytes())
        });
        let Some(bytes) = held else {
            return crate::to_host(stream, src);
        };
        let mut host = host_filled::<T>(src.len());
        // SAFETY: `bytes` holds `src.len()` values of `T`, the plane's own, which the load wrote
        // and nothing writes after it; `host` is another allocation of as many, and a `HostFill`
        // value is any bytes of its size.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), host.as_mut_ptr().cast(), bytes.len());
        }
        Ok(host)
    }
}

/// The prefix every derived weight's name carries.
const DERIVED_PREFIX: &str = "derived.";

/// Err unless `name` is free for a derived weight in `by_name`: under
/// [`DERIVED_PREFIX`] and not yet resident. Generic over the value so the
/// rule is checkable without a device.
fn derived_slot_free<V>(by_name: &BTreeMap<String, V>, name: &str) -> Result<(), GpuError> {
    if !name.starts_with(DERIVED_PREFIX) {
        return Err(GpuError::shape(
            "Weights::insert_derived",
            format!("{name:?} is not a {DERIVED_PREFIX:?} name"),
        ));
    }
    if by_name.contains_key(name) {
        return Err(GpuError::shape(
            "Weights::insert_derived",
            format!("{name:?} is already resident"),
        ));
    }
    Ok(())
}

/// A file tensor's name, refused in the [`DERIVED_PREFIX`] namespace: a file
/// tensor never stands where a derived weight is filed, so a lookup of a
/// derived name finds only what `insert_derived` filed.
fn file_slot(name: &str) -> Result<(), GpuError> {
    if name.starts_with(DERIVED_PREFIX) {
        return Err(GpuError::shape(
            "Weights::load",
            format!("file tensor {name:?} has a {DERIVED_PREFIX:?} name, which the engine derives"),
        ));
    }
    Ok(())
}

/// `Some(L)` for a `blk.L.*` tensor name, `None` for a non-block name; a
/// `blk.` name whose layer does not parse is an error naming the tensor.
pub fn block_index(name: &str) -> Result<Option<usize>, GpuError> {
    let Some(rest) = name.strip_prefix("blk.") else {
        return Ok(None);
    };
    let l = rest.split('.').next().unwrap_or_default();
    match l.parse::<usize>() {
        Ok(l) => Ok(Some(l)),
        Err(_) => Err(GpuError::shape(
            "Weights::load",
            format!("tensor {name:?} is not blk.<layer>.*"),
        )),
    }
}

/// Rows of a tensor as the kernels count them: the product of dims[1..]
/// (1 for a 1-D tensor) — a 3-D expert stack is its experts' rows stacked.
fn tensor_rows(t: &TensorInfo) -> usize {
    t.dims[1..].iter().product::<u64>() as usize
}

/// Resident bytes in the type's default card format, with `rows` rows of
/// `k` values; `None` when the type or shape has no layout. A file tensor's
/// name can select another format: its census uses [`part_format`].
#[must_use]
pub fn resident_size(ty: GgmlType, k: usize, rows: usize) -> Option<usize> {
    let (k, rows) = (u64::try_from(k).ok()?, u64::try_from(rows).ok()?);
    let bytes = CardFormat::of(ty)?.resident_bytes(ty, k, rows)?;
    usize::try_from(bytes).ok()
}

/// The `what` of every refusal `Weights::load_placed` makes.
const PLACED: &str = "Weights::load_placed";

/// The file bytes a segment's upload may release once its bytes are staged:
/// each entry the shard and the bytes within its mapping.
type PendingRelease = Ranges;

/// Reads a part's `qs` words, its scales and its width, `None` for another format.
type PartPlanes<S> =
    for<'a> fn(&'a DevWeight) -> Option<(&'a DeviceTensor<u32>, &'a DeviceTensor<S>, usize)>;

/// `load_placed`'s refusal of tensor `t`.
fn placed_refusal(t: &ModelTensor, detail: String) -> GpuError {
    GpuError::shape(PLACED, format!("tensor {}: {detail}", t.name))
}

/// The half `w` of a split fused stack ([`Weights::split_fused_w13`]) held as a room on `on`, the
/// stream a roomed load reserves its stacks on: a word stack ([`DevWeight::KQuant`], the form
/// the residency machine moves as file blocks) copied into a room of its rows and words with
/// every page backed, the plain buffer freed once the copy has drained; a half of another form
/// stays the plain weight it is, with no room. Load-time only.
fn roomed_half(
    on: &Arc<CudaStream>,
    w: DevWeight,
) -> Result<(DevWeight, Option<StackRoom>), GpuError> {
    let DevWeight::KQuant { ty, w, k } = w else {
        return Ok((w, None));
    };
    let (mut held, room) = StackRoom::tensor_backed(
        Arc::clone(on),
        w.rows(),
        w.cols(),
        w.rows(),
        crate::w13_split::WHAT,
    )?;
    // The room's pages are zeroed on `on`; the copy follows them there, and the plain half's
    // own copies were drained by the caller.
    let copied = held.buf_mut().copy_from_device_raw(w.buf(), on);
    let drained = on.synchronize();
    if let Err(e) = copied
        .map_err(GpuError::from)
        .and(drained.map_err(GpuError::from))
    {
        drop(held.into_buf());
        return Err(e);
    }
    drop(w);
    Ok((DevWeight::KQuant { ty, w: held, k }, Some(room)))
}

/// A reader of one card segment's file bytes, a slice a span, beside its upload
/// ([`Weights::load_rows_released`]).
pub(crate) type Beside<'r> = dyn Fn(&[&[u8]]) + Sync + 'r;

/// [`Weights::load_rows`] of `at` (the model's tensors, the placement rows
/// and the card), releasing each uploaded segment's file pages
/// through `release` when there is one, each as soon as its bytes are
/// staged and `beside`, when there is one, has read them, and holding the
/// stacks `rooms` names as rooms. One staging ring
/// carries the whole load's copies and one
/// synchronize ends them. The file pages of the segments after the one
/// being staged are read ahead of it ([`read_ahead`]), so the drive works
/// while the host copies instead of between copies.
fn load_segments(
    stream: &CudaStream,
    split: &Split,
    at: (&ModelTensors, &[Row], usize),
    mut release: Option<&mut PageDrop<'_>>,
    rooms: Option<&StackRooms>,
    beside: Option<&Beside<'_>>,
) -> Result<Weights, GpuError> {
    let (model, rows, card) = at;
    stream.context().bind_to_thread()?;
    let mut weights = Weights::default();
    weights.room_stream = rooms.map(|r| Arc::clone(&r.stream));
    weights.slab = Slab::of_card(stream, model, rows, card)?;
    weights.table = HostTable::of_card(stream, model, rows, card)?;
    let homes = Homes {
        rooms,
        slab: weights.slab.as_ref(),
        table: weights.table.as_ref(),
    };
    // The ring is made after `weights` and drops before it: its drop drains
    // the copies, so no buffer of a refused load is freed while a copy still
    // writes it.
    let budget = rows
        .iter()
        .flat_map(|row| row.uploads(card))
        .map(|seg| seg.resident_bytes)
        .sum::<u64>();
    let budget = usize::try_from(budget).unwrap_or(usize::MAX);
    let mut ring = UploadRing::new(stream, budget)?;
    ring.writes_on_host(weights.host_page());
    ring.report_load(budget);
    // The load's steps, in the order it stages them: one a segment.
    let mut steps = Vec::new();
    for row in rows {
        let t = model.tensors.get(row.tensor).ok_or_else(|| {
            GpuError::shape(PLACED, format!("placement row names tensor {}", row.tensor))
        })?;
        file_slot(&t.name)?;
        steps.extend(row.uploads(card).map(|seg| (t, seg)));
    }
    let files: Vec<Ranges> = steps
        .iter()
        .map(|&(t, seg)| segment_ranges(split, model.experts, t, seg))
        .collect::<Result<_, _>>()?;
    let ((), _) = read_ahead::run(
        split,
        &files,
        |e| GpuError::plan(PLACED, e),
        |ahead| {
            for (i, &(t, seg)) in steps.iter().enumerate() {
                ahead.begin(i).map_err(|e| GpuError::plan(PLACED, e))?;
                let mut upload =
                    || upload_segment(&mut ring, stream, split, model.experts, t, seg, homes);
                let (dw, room, release_ranges) = match beside {
                    None => upload()?,
                    Some(read) => {
                        let file = SegmentFile::of(split, model.experts, t, seg)?;
                        std::thread::scope(|s| {
                            // The reader and what it spawns float off a load pinned to one cpu,
                            // which the upload keeps busy.
                            let reading = s.spawn(|| {
                                threads::helper::float_caller()
                                    .map_err(|e| GpuError::plan(PLACED, e))?;
                                read(&file.bytes);
                                Ok::<(), GpuError>(())
                            });
                            let uploaded = upload()?;
                            match reading.join() {
                                Ok(read) => read.map(|()| uploaded),
                                Err(panic) => std::panic::resume_unwind(panic),
                            }
                        })?
                    }
                };
                if weights.by_name.contains_key(&t.name) {
                    if room.is_some() {
                        dw.dissolve_view();
                    }
                    return Err(placed_refusal(
                        t,
                        format!("has two segments on card {card}"),
                    ));
                }
                weights.by_name.insert(t.name.clone(), dw);
                if let Some(room) = room {
                    weights.rooms.insert(t.name.clone(), Arc::new(room));
                }
                // The reads of this step end before its pages are released,
                // so none puts a page back.
                ahead.retire(i);
                // The ring's copies read its pinned slots, never the file: once a
                // segment's pieces are staged, its pages can go at once, which
                // keeps the load's page-cache footprint to one segment rather
                // than letting a card's whole upload evict the host set.
                if let Some(release) = release.as_mut() {
                    for (shard, at) in release_ranges {
                        release
                            .release(shard, at)
                            .map_err(|e| GpuError::plan(PLACED, e))?;
                    }
                }
            }
            ring.finish(stream)?;
            Ok(())
        },
    )?;
    Ok(weights)
}

/// The file bytes of placement segment `seg` of tensor `t`, a stack of
/// `experts` when it is one: the shard and the file offsets of each of its
/// spans, the bytes the upload copies from and the load releases afterwards
/// (and a tier node's digest, `host::node`, once it has read them).
pub(crate) fn segment_ranges(
    split: &Split,
    experts: u64,
    t: &ModelTensor,
    seg: &Segment,
) -> Result<Ranges, GpuError> {
    Ok(SegmentFile::of(split, experts, t, seg)?.ranges)
}

/// The file bytes of every segment `plan` has card `card` upload ([`segment_ranges`]), in the order
/// [`Weights::load_placed`] reads them.
pub(crate) fn card_ranges(split: &Split, plan: &Plan<'_>, card: usize) -> Result<Ranges, GpuError> {
    let mut out = Ranges::new();
    for row in &plan.rows {
        let t = plan.model.tensors.get(row.tensor).ok_or_else(|| {
            GpuError::shape(PLACED, format!("placement row names tensor {}", row.tensor))
        })?;
        for seg in row.uploads(card) {
            out.extend(segment_ranges(split, plan.model.experts, t, seg)?);
        }
    }
    Ok(out)
}

/// Where placement segment `seg` of tensor `t`, a stack of `experts` when it
/// is one, lies in a split ([`SegmentFile::of`]): the tensor's header entry,
/// the segment's spans, and their file bytes as one borrowed slice a span, or
/// one a run of a tensor whose rows its file keeps in another order
/// (`gguf::Place::Runs`), with where each lies in the file. The upload ([`upload_segment`]) and a tier
/// node's digest of the rows it holds (`host::node`) read these bytes.
pub(crate) struct SegmentFile<'f> {
    pub info: &'f TensorInfo,
    pub spans: Vec<Span>,
    pub bytes: Vec<&'f [u8]>,
    /// Each of `bytes`: its shard and its file offsets.
    pub ranges: Ranges,
}

impl<'f> SegmentFile<'f> {
    /// Find `t` in `split`, confirm it is the tensor the placement was made
    /// from, and borrow the file bytes of `seg`'s spans; a tensor the split
    /// lacks or holds otherwise, and spans past its bytes, are refused by
    /// name.
    pub(crate) fn of(
        split: &'f Split,
        experts: u64,
        t: &ModelTensor,
        seg: &Segment,
    ) -> Result<SegmentFile<'f>, GpuError> {
        let (info, spans) = segment_place(split, experts, t, seg)?;
        let mut bytes = Vec::with_capacity(spans.len());
        let mut ranges = Ranges::with_capacity(spans.len());
        for span in &spans {
            if span.bytes.start > span.bytes.end || span.bytes.end > info.nbytes {
                return Err(placed_refusal(
                    t,
                    format!("spans {spans:?} run past its {} file bytes", info.nbytes),
                ));
            }
            bytes.extend(split.runs_in(&t.name, span.bytes.clone())?);
            let (shard, at) = split.runs_at(&t.name, span.bytes.clone())?;
            ranges.extend(at.into_iter().map(|r| (shard, r)));
        }
        Ok(SegmentFile {
            info,
            spans,
            bytes,
            ranges,
        })
    }
}

/// Where placement segment `seg` of tensor `t`, a stack of `experts` when it
/// is one, lies in `split`, without its bytes: the tensor's header entry and
/// the segment's spans. A tensor the split lacks or holds otherwise is
/// refused by name.
fn segment_place<'f>(
    split: &'f Split,
    experts: u64,
    t: &ModelTensor,
    seg: &Segment,
) -> Result<(&'f TensorInfo, Vec<Span>), GpuError> {
    let spans = seg
        .spans(t, experts)
        .map_err(|e| GpuError::plan(PLACED, e))?;
    let (shard, info) = split
        .find(&t.name)
        .ok_or_else(|| placed_refusal(t, "is not in the split".to_string()))?;
    if shard != t.shard || info.ty != t.ty || info.dims != t.dims || info.nbytes != t.file_bytes {
        let detail = format!(
            "the split's shard {shard} {} {:?} ({} bytes) is not the plan's shard {} {} {:?} \
             ({} bytes)",
            info.ty, info.dims, info.nbytes, t.shard, t.ty, t.dims, t.file_bytes
        );
        return Err(placed_refusal(t, detail));
    }
    Ok((info, spans))
}

/// The scales the upload of segment `seg` of `info`, a tensor of `split`,
/// carries ([`upload_scales`]): a stack's those of its listed experts, in the
/// order its planes hold them. `None` for a tensor with none.
fn listed_scales(
    split: &Split,
    info: &TensorInfo,
    seg: &Segment,
) -> Result<Option<Vec<f32>>, GpuError> {
    Ok(upload_scales(PLACED, info, |n| {
        let (s, t) = split.find(n)?;
        Some((split.shard(s)?, t))
    })?
    .map(|all| match &seg.experts {
        Some(list) if info.dims.len() == 3 => list.ids().iter().map(|&e| all[e as usize]).collect(),
        _ => all,
    }))
}

/// [`listed_scales`] of placement segment `seg` of tensor `t`, a stack of
/// `experts` when it is one, in `split`: what a process that sends the
/// segment's bytes to another sends beside them ([`SegmentLoad::upload`]).
pub(crate) fn segment_scales(
    split: &Split,
    experts: u64,
    t: &ModelTensor,
    seg: &Segment,
) -> Result<Option<Vec<f32>>, GpuError> {
    let (info, _) = segment_place(split, experts, t, seg)?;
    listed_scales(split, info, seg)
}

/// The card segments of one load uploaded from bytes the caller holds rather
/// than from `split`'s mappings: `split` names each segment's tensor (a header
/// alone serves, [`Split::from_headers`]) and each segment's bytes and scales
/// come with it ([`SegmentLoad::upload`]) — a tier node that node 0 feeds its
/// tier's rows (`crate::host::node`). Each segment is uploaded as
/// [`Weights::load_rows`] uploads it, in its card format, on one staging ring
/// whose copies [`SegmentLoad::finish`] synchronizes.
pub(crate) struct SegmentLoad {
    /// Declared first, so it drops first: its drop drains the copies into
    /// the buffers `weights` holds.
    ring: UploadRing,
    weights: Weights,
    split: Arc<Split>,
    experts: u64,
}

impl SegmentLoad {
    /// A load of the segments `rows` (placement rows of `model`, `split`'s
    /// tensors) put on card `card`, its ring sized by their resident bytes.
    /// `stream`'s context is made current first.
    pub(crate) fn new(
        stream: &CudaStream,
        split: Arc<Split>,
        model: &ModelTensors,
        rows: &[Row],
        card: usize,
    ) -> Result<SegmentLoad, GpuError> {
        stream.context().bind_to_thread()?;
        let budget = rows
            .iter()
            .flat_map(|row| row.segments.iter())
            .filter(|seg| seg.device == Device::Card(card))
            .map(|seg| seg.resident_bytes)
            .sum::<u64>();
        let budget = usize::try_from(budget).unwrap_or(usize::MAX);
        let slab = Slab::of_card(stream, model, rows, card)?;
        let mut ring = UploadRing::new(stream, budget)?;
        ring.report_load(budget);
        Ok(SegmentLoad {
            ring,
            weights: Weights::staging(None, slab, None),
            split,
            experts: model.experts,
        })
    }

    /// Upload segment `seg` of tensor `t` from `bytes`, its spans' bytes in
    /// slot order as one run (the bytes [`SegmentFile::of`] borrows, one after
    /// another), with `scale` ([`segment_scales`] of the file they come from).
    /// A run of other than the spans' bytes, a format that is not a card's, a
    /// second segment of one tensor and an upload of other than the segment's
    /// resident bytes are refused by name. `bytes` is read only inside the call.
    pub(crate) fn upload(
        &mut self,
        stream: &CudaStream,
        t: &ModelTensor,
        seg: &Segment,
        bytes: &[u8],
        scale: Option<Vec<f32>>,
    ) -> Result<(), GpuError> {
        let Format::Card(format) = seg.format else {
            return Err(placed_refusal(t, format!("is on a card as {}", seg.format)));
        };
        if self.weights.by_name.contains_key(&t.name) {
            return Err(placed_refusal(
                t,
                "has two segments on one card".to_string(),
            ));
        }
        let (info, spans) = segment_place(&self.split, self.experts, t, seg)?;
        let lens: Vec<usize> = spans
            .iter()
            .map(|s| usize::try_from(s.bytes.end - s.bytes.start))
            .collect::<Result<_, _>>()
            .map_err(|_| placed_refusal(t, "a span past usize".to_string()))?;
        if lens.iter().sum::<usize>() != bytes.len() {
            return Err(placed_refusal(
                t,
                format!(
                    "{} bytes for spans {spans:?} of {} bytes",
                    bytes.len(),
                    lens.iter().sum::<usize>()
                ),
            ));
        }
        let mut src = Vec::with_capacity(lens.len());
        let mut rest = bytes;
        for n in lens {
            let (span, tail) = rest.split_at(n);
            src.push(span);
            rest = tail;
        }
        let held: u64 = spans.iter().map(|s| s.rows.end - s.rows.start).sum();
        let rows = usize::try_from(held)
            .map_err(|_| placed_refusal(t, format!("{held} rows pass usize")))?;
        let homes = Homes {
            rooms: None,
            slab: self.weights.slab.as_ref(),
            table: None,
        };
        let (dw, room, backed) = upload_rows_in(
            stream,
            &mut self.ring,
            (PLACED, format, homes),
            info,
            rows,
            &src,
            scale,
        )?;
        if room.is_some() || backed != seg.resident_bytes {
            // The upload's copies may still be running into the buffers this
            // error is about to drop; drain before they do.
            let _ = stream.synchronize();
            if room.is_some() {
                dw.dissolve_view();
            }
            return Err(placed_refusal(
                t,
                format!(
                    "uploaded {backed} device bytes of backed rows, the plan has {}",
                    seg.resident_bytes
                ),
            ));
        }
        self.weights.by_name.insert(t.name.clone(), dw);
        Ok(())
    }

    /// The weights uploaded, once the ring's copies have ended.
    pub(crate) fn finish(self, stream: &CudaStream) -> Result<Weights, GpuError> {
        let SegmentLoad {
            mut ring, weights, ..
        } = self;
        let done = ring.finish(stream);
        drop(ring);
        done.map(|()| weights)
    }
}

/// Upload placement segment `seg` of tensor `t`, a stack of `experts` when
/// it is one: find its bytes in `split` ([`SegmentFile::of`]), upload the
/// rows the segment holds (their file bytes as one borrowed slice per span,
/// so a whole-tensor segment uploads from the mapping itself and an expert
/// stack streams its spans without a gathered copy), and hand back the file
/// bytes the caller may release now that they are staged — empty for a
/// tensor a step reads from the file. A stack `rooms` names is uploaded into
/// a room, which comes back beside its weight: the weight's tensor is a view
/// over the room, so the caller files the room before the weight can drop. A
/// tensor of the load's slab is uploaded into its place there.
fn upload_segment(
    ring: &mut UploadRing,
    stream: &CudaStream,
    split: &Split,
    experts: u64,
    t: &ModelTensor,
    seg: &Segment,
    homes: Homes<'_>,
) -> Result<(DevWeight, Option<StackRoom>, PendingRelease), GpuError> {
    let Format::Card(format) = seg.format else {
        return Err(placed_refusal(t, format!("is on a card as {}", seg.format)));
    };
    let SegmentFile {
        info,
        spans,
        bytes: src,
        ranges,
    } = SegmentFile::of(split, experts, t, seg)?;
    let held: u64 = spans.iter().map(|s| s.rows.end - s.rows.start).sum();
    let rows =
        usize::try_from(held).map_err(|_| placed_refusal(t, format!("{held} rows pass usize")))?;
    let scale = listed_scales(split, info, seg)?;
    let (dw, room, backed) = upload_rows_in(
        stream,
        ring,
        (PLACED, format, homes),
        info,
        rows,
        &src,
        scale,
    )?;
    // The plan sums the rows it places: a stack's backed rows, not the capacity it reserves.
    if backed != seg.resident_bytes {
        // The upload's copies may still be running into the buffers this
        // error is about to drop; drain before they do.
        let _ = stream.synchronize();
        let detail = format!(
            "uploaded {backed} device bytes of backed rows, the plan has {}",
            seg.resident_bytes
        );
        if room.is_some() {
            dw.dissolve_view();
        }
        return Err(placed_refusal(t, detail));
    }
    let read_by_steps = matches!(t.role, Role::TokenEmbedding | Role::EngramTable);
    let release = if read_by_steps {
        PendingRelease::new()
    } else {
        ranges
    };
    Ok((dw, room, release))
}

/// Pack and upload one file tensor in its kernel's device format, on a
/// staging ring of its own (a caller uploading many tensors makes one ring
/// for them all through [`Weights::load_where`]).
pub fn upload_file_tensor(
    stream: &CudaStream,
    gguf: &Gguf,
    t: &TensorInfo,
) -> Result<DevWeight, GpuError> {
    let mut ring = UploadRing::new(stream, upload_budget(t))?;
    let dw = upload_file_tensor_with(&mut ring, stream, &[gguf.data(t)?], t, None, |n| {
        Some((gguf, gguf.find(n)?))
    })?;
    ring.finish(stream)?;
    Ok(dw)
}

/// [`upload_file_tensor`] on a caller's ring, which the caller synchronizes, of `src`, the runs of
/// `t`'s bytes in its own order, in format `card`, or its type's own when `card` is `None`. `find` resolves a tensor of the file by name (its shard
/// and entry), so an NVFP4 weight's `.scale` may sit in another shard of the split.
fn upload_file_tensor_with<'g>(
    ring: &mut UploadRing,
    stream: &CudaStream,
    src: &[&[u8]],
    t: &TensorInfo,
    card: Option<CardFormat>,
    find: impl Fn(&str) -> Option<(&'g Gguf, &'g TensorInfo)>,
) -> Result<DevWeight, GpuError> {
    let Some(format) = card.or_else(|| file_format(t)) else {
        return Err(GpuError::shape(
            "Weights::load",
            format!("tensor {} has type {} with no device format", t.name, t.ty),
        ));
    };
    let scale = upload_scales("Weights::load", t, find)?;
    upload_rows(
        stream,
        ring,
        "Weights::load",
        format,
        t,
        tensor_rows(t),
        src,
        scale,
    )
}

/// The tensor scales of `t` ([`gguf::tensor_scales`]), its refusals named as `what`'s.
pub(crate) fn tensor_scales<'g>(
    what: &'static str,
    t: &TensorInfo,
    find: impl Fn(&str) -> Option<(&'g Gguf, &'g TensorInfo)>,
) -> Result<Option<Vec<f32>>, GpuError> {
    gguf::tensor_scales(t, find).map_err(|e| match e {
        gguf::LoadError::Scale { .. } => GpuError::shape(what, e.to_string()),
        e => e.into(),
    })
}

/// The scales `t`'s upload carries: an NVFP4 tensor's, which its planes hold
/// ([`tensor_scales`]), or the `.scale` beside a stack of a block type a scale folds into
/// ([`gguf::folded_scales`]: an i-quant or K-quant of a dynamic mix), which the upload folds into
/// the blocks in the file's form ([`fold_rows`]). `None` for a tensor with neither.
fn upload_scales<'g>(
    what: &'static str,
    t: &TensorInfo,
    find: impl Fn(&str) -> Option<(&'g Gguf, &'g TensorInfo)>,
) -> Result<Option<Vec<f32>>, GpuError> {
    if let Some(scales) = tensor_scales(what, t, &find)? {
        return Ok(Some(scales));
    }
    gguf::folded_scales(t, find).map_err(|e| match e {
        gguf::LoadError::Scale { .. } => GpuError::shape(what, e.to_string()),
        e => e.into(),
    })
}

/// The `take` bytes of `src`, the `rows` rows of `t` (a stack's held experts' rows in order, or a
/// lone tensor's), with each expert's scale folded into its blocks ([`gguf::scale_fold`]), as one
/// run. Refused by name: scales that do not number the held experts, and the fold's own refusals
/// (an overflowing product).
fn fold_rows(
    what: &'static str,
    t: &TensorInfo,
    (src, take): (&[&[u8]], usize),
    rows: usize,
    scales: &[f32],
) -> Result<Vec<u8>, GpuError> {
    let refuse = |detail: String| GpuError::shape(what, format!("tensor {}: {detail}", t.name));
    let per_expert_rows = match t.dims.as_slice() {
        &[_, per, _] => usize::try_from(per).ok(),
        _ => Some(rows),
    };
    per_expert_rows
        .filter(|&p| p > 0 && !scales.is_empty() && p.checked_mul(scales.len()) == Some(rows))
        .ok_or_else(|| {
            refuse(format!(
                "{} scales for the {rows} rows it holds of {:?}",
                scales.len(),
                t.dims
            ))
        })?;
    let mut bytes = flat_of(src, take)?.into_owned();
    let per_scale = bytes.len() / scales.len();
    gguf::scale_fold::fold_scales(t.ty, &mut bytes, per_scale, scales)
        .map_err(|e| refuse(e.to_string()))?;
    Ok(bytes)
}

/// The bytes `t`'s upload moves, for sizing a load's staging ring: its
/// resident size in its named file format, its file bytes otherwise. This
/// is a sizing hint, never a contract: the uploads check their own lengths.
fn upload_budget(t: &TensorInfo) -> usize {
    part_format(t).map_or_else(
        |_| usize::try_from(t.nbytes).unwrap_or(usize::MAX),
        |(_, bytes)| bytes,
    )
}

/// Pack `rows` rows of file tensor `t` — all of them, or an expert stack's
/// listed experts — from `src` (those rows' file bytes as one borrowed slice
/// per span, in span order) in card format `format`, and upload them through
/// `ring`. The formats whose device bytes are the file bytes verbatim
/// ([`CardFormat::KQuant`], [`CardFormat::F32`] — the host is little-endian,
/// the module refuses to build otherwise) stage the slices themselves into the
/// device buffer (a K-quant's zeroed, so its layout's tail stays zero), so no
/// word is packed on the host; the formats that keep a
/// file's scale bytes and code bytes in two planes (Q8_0, NVFP4, MXFP8, MXFP6,
/// FP8_B128: [`crate::planes`]) split their rows straight into the ring's
/// slots; every other format packs its run on the host and stages the packed
/// words. Refuses exactly where
/// [`CardFormat::resident_bytes`] has no size for the rows, and checks the
/// upload's device bytes against that size; `what` names the caller in both
/// errors. `scale` is an NVFP4 tensor's scales ([`tensor_scales`]; a stack's
/// those of the experts `rows` hold, in their order), which its planes
/// carry. `at` is the caller's name, the card format and the stacks held as
/// rooms: a K-quant stack `rooms` names is uploaded into a room (every page
/// backed and zeroed, the weight's tensor a view over it), which comes back
/// beside the weight. On an error the view is taken apart before its room
/// drops.
fn upload_rows_in(
    stream: &CudaStream,
    ring: &mut UploadRing,
    at: (&'static str, CardFormat, Homes<'_>),
    t: &TensorInfo,
    rows: usize,
    src: &[&[u8]],
    scale: Option<Vec<f32>>,
) -> Result<(DevWeight, Option<StackRoom>, u64), GpuError> {
    let (what, format, homes) = at;
    let rooms = homes.rooms;
    let mut made = None;
    let name = t.name.as_str();
    let mut bufs = Buffers::of(name, homes);
    let roomed = rooms.filter(|r| r.names.contains(name));
    if roomed.is_some() && bufs.places.is_some() {
        return Err(GpuError::shape(
            what,
            format!("tensor {name}: held both as a room and in an allocation the plan cut"),
        ));
    }
    if scale.is_some() && t.ty.folds_scale() && format != CardFormat::KQuant {
        return Err(GpuError::shape(
            what,
            format!(
                "tensor {name}: a scale beside {} blocks is folded into the file's blocks, and \
                 the {format:?} form holds none",
                t.ty
            ),
        ));
    }
    let all_rows: u64 = t.dims[1..].iter().product();
    let layout = (rows as u64 <= all_rows)
        .then(|| format.resident_bytes(t.ty, t.dims[0], rows as u64))
        .flatten()
        .zip(usize::try_from(t.dims[0]).ok());
    let Some((_, k)) = layout else {
        let detail = format!(
            "tensor {name}: {rows} of its {all_rows} rows of {} {} values have no {format:?} layout",
            t.dims[0], t.ty
        );
        return Err(GpuError::shape(what, detail));
    };
    // File bytes per row: exact, because the reader sized the tensor from its type.
    let need = t.nbytes / all_rows * rows as u64;
    let held: usize = src.iter().map(|s| s.len()).sum();
    let Some(take) = usize::try_from(need).ok().filter(|&n| held >= n) else {
        let detail = format!("tensor {name} holds {held} bytes, {rows} rows need {need}");
        return Err(GpuError::shape(what, detail));
    };
    if let Some(slots) = rooms.and_then(|r| r.capacity_of(name))
        && format != CardFormat::KQuant
    {
        return Err(GpuError::shape(
            what,
            format!(
                "tensor {name}: a capacity of {slots} slots on a {format:?} stack: only a stack \
                 uploaded as file blocks is a room the residency machine fills"
            ),
        ));
    }
    // A capacity counts expert slots, an upload counts rows: a slot is the stack's `dims[1]`
    // rows. A stack no capacity names is reserved for its uploaded rows alone.
    let capacity = match roomed.and_then(|r| r.capacity_of(name)) {
        Some(slots) => {
            let per = usize::try_from(t.dims.get(1).copied().unwrap_or(1))
                .map_err(|_| GpuError::shape(what, format!("tensor {name}: rows pass usize")))?;
            elastic::stack_rows(slots, per).ok_or_else(|| {
                GpuError::shape(
                    what,
                    format!("tensor {name}: {slots} slots of {per} rows pass usize"),
                )
            })?
        }
        None => rows,
    };
    if capacity < rows {
        return Err(GpuError::shape(
            what,
            format!("tensor {name}: a capacity of {capacity} rows below its {rows} uploaded rows"),
        ));
    }
    let dw = match format {
        // The gates' packing verbatim (gate_p1/gate_p9): the whole row span as
        // one word stream, so the kernels' byte-offset row addressing sees
        // contiguous rows. A routed Q5_1 stack's span is its experts' 24-byte
        // blocks in slot order, the layout `q5_1_gemv_sel` reads. The words
        // are the file's bytes themselves on this host, so the rows stream
        // into the zeroed buffer and only the layout's zero tail is packed —
        // by the buffer's memset.
        CardFormat::KQuant => {
            let words = stream_words(need, rows as u64)
                .and_then(|w| usize::try_from(w).ok())
                .ok_or_else(|| {
                    GpuError::shape(what, format!("tensor {name}: its word stream passes usize"))
                })?;
            let cols = words / rows;
            let (w, room) = match roomed {
                Some(r) => {
                    let (w, room) =
                        StackRoom::tensor_backed(Arc::clone(&r.stream), capacity, cols, rows, what)
                            .map_err(|e| e.for_buffer(name))?;
                    (w, Some(room))
                }
                // SAFETY: the weight is filed in the set that holds the slab, or dropped here.
                None => (unsafe { bufs.zeroed::<u32>(stream, rows, cols)? }, None),
            };
            let stage = Stage {
                what,
                name,
                dst: w.buf().cu_deviceptr(),
                dst_bytes: w.buf().num_bytes(),
            };
            // A scale beside blocks of a type that folds one is multiplied into them first.
            let folded = match scale.as_deref() {
                Some(scales) if t.ty.folds_scale() => {
                    Some(fold_rows(what, t, (src, take), rows, scales)?)
                }
                _ => None,
            };
            let one;
            let src: &[&[u8]] = match &folded {
                Some(bytes) => {
                    one = [bytes.as_slice()];
                    &one
                }
                None => src,
            };
            if let Err(e) = ring.copy_bytes(stream, &stage, src, take) {
                if room.is_some() {
                    // The room drops after this, and its drop drains the copies.
                    drop(w.into_buf());
                }
                return Err(e);
            }
            made = room;
            DevWeight::KQuant { ty: t.ty, w, k }
        }
        // The file's f32 bytes are the device's f32 bytes on this host; a run
        // that is not the rows' whole values is refused ([`upload_whole`]).
        CardFormat::F32 => DevWeight::F32 {
            w: upload_whole(stream, ring, (what, &mut bufs), (src, take), rows, k)?,
            k,
        },
        CardFormat::Q5_0 => {
            let packed = pack_q5_0(&flat_of(src, take)?, k, rows)?;
            let cols = packed.len() / rows;
            DevWeight::Q5_0 {
                w: upload_packed(stream, ring, what, &mut bufs, &packed, rows, cols)?,
                k,
            }
        }
        CardFormat::Q5_1 => {
            let packed = pack_q5_1(&flat_of(src, take)?, k, rows)?;
            let cols = packed.len() / rows;
            DevWeight::Q5_1 {
                w: upload_packed(stream, ring, what, &mut bufs, &packed, rows, cols)?,
                k,
            }
        }
        CardFormat::Q8_0Planes if t.ty != GgmlType::Q8_0 => {
            // A file type that is not Q8_0 (the card format's by role: a q6_K hyper-connection
            // matrix, a shared expert's 640-value down): its f32 dequantization quantized to Q8_0
            // blocks on the host, or its own codes and scale where a Q8_0 block holds them exactly
            // (`gguf::requant::q8_0_exact`), which then upload as a Q8_0 file tensor's do. The ring says the change in one line, when it finishes.
            let flat = flat_of(src, take)?;
            let started = Instant::now();
            let q8 = gguf::requant::q8_0_of_rows(t.ty, &flat, rows, k)
                .map_err(|e| GpuError::shape(what, format!("tensor {name}: {e}")))?;
            ring.requantized(t.ty, take, &q8, started.elapsed());
            let spans = [&q8.bytes[..]];
            let (qs, d) = upload_split(
                stream,
                ring,
                (what, &mut bufs),
                (PlaneFormat::Q8_0, k / 32),
                (&spans[..], q8.bytes.len()),
                (rows, k / 4, k / 32),
            )?;
            DevWeight::Q8_0 { qs, d, k }
        }
        CardFormat::Q8_0Planes => {
            let (qs, d) = upload_split(
                stream,
                ring,
                (what, &mut bufs),
                (PlaneFormat::Q8_0, k / 32),
                (src, take),
                (rows, k / 4, k / 32),
            )?;
            DevWeight::Q8_0 { qs, d, k }
        }
        CardFormat::Nvfp4Planes => {
            let scale = scale.ok_or_else(|| {
                GpuError::shape(
                    what,
                    format!("tensor {name}: an nvfp4 upload without its scale"),
                )
            })?;
            // A stack holds a scale for each of its experts the rows hold;
            // any other tensor holds one.
            let stack = match (t.dims.as_slice(), scale.as_slice()) {
                (&[_, per, _], held) if held.len() as u64 * per == rows as u64 => true,
                (dims, &[_]) if dims.len() != 3 => false,
                _ => {
                    let detail = format!(
                        "tensor {name}: {} scales for {rows} rows of {:?}",
                        scale.len(),
                        t.dims
                    );
                    return Err(GpuError::shape(what, detail));
                }
            };
            let (qs, e) = upload_split(
                stream,
                ring,
                (what, &mut bufs),
                (PlaneFormat::Nvfp4, k / 64),
                (src, take),
                (rows, k / 8, k / 64),
            )?;
            let scales = upload_packed(stream, ring, what, &mut bufs, &scale, scale.len(), 1)?;
            if stack {
                DevWeight::Nvfp4Stack { qs, e, scales, k }
            } else {
                DevWeight::Nvfp4 {
                    qs,
                    e,
                    k,
                    scale: scale[0],
                    scales,
                }
            }
        }
        CardFormat::Mxfp8Planes | CardFormat::Mxfp6Planes | CardFormat::Fp8B128Planes => {
            let scales = match format {
                CardFormat::Mxfp8Planes => E4m3Scales::Mxfp8,
                CardFormat::Mxfp6Planes => E4m3Scales::Mxfp6,
                _ => E4m3Scales::Fp8B128,
            };
            let e_cols = E4m3Scales::e_cols(k);
            let (qs, e) = if t.ty == GgmlType::BF16 {
                let (qs, e) = crate::q8f32::bf16_mxfp8_planes(&flat_of(src, take)?, rows, k)
                    .map_err(|err| GpuError::shape(what, format!("tensor {name}: {err}")))?;
                (
                    upload_packed(stream, ring, what, &mut bufs, &qs, rows, k / 4)?,
                    upload_packed(stream, ring, what, &mut bufs, &e, rows, e_cols)?,
                )
            } else {
                upload_split(
                    stream,
                    ring,
                    (what, &mut bufs),
                    (scales.planes(), k / scales.block()),
                    (src, take),
                    (rows, scales.code_cols(k), e_cols),
                )?
            };
            match scales {
                E4m3Scales::Mxfp8 => DevWeight::Mxfp8 { qs, e, k },
                E4m3Scales::Mxfp6 => DevWeight::Mxfp6 { qs, e, k },
                E4m3Scales::Fp8B128 | E4m3Scales::Fp8Rows => {
                    // The first row refuses a tiled file before the slices are joined.
                    let row = |s: &&[u8]| one_scale_a_row(&s[..s.len().min(k / 128 * 132)], k);
                    let one_a_row =
                        src.first().is_none_or(row) && one_scale_a_row(&flat_of(src, take)?, k);
                    DevWeight::Fp8B128 {
                        qs,
                        e,
                        k,
                        scales: E4m3Scales::fp8(one_a_row),
                    }
                }
            }
        }
        CardFormat::Bf16Raw => {
            // The file's bf16 bytes are the words' bytes on this host, two
            // values a word, so the rows stream as they are; a row that ends
            // inside a word is refused here, a run that is not the rows' whole
            // values by [`upload_whole`].
            if !k.is_multiple_of(2) {
                return Err(GpuError::shape(
                    what,
                    format!("tensor {name}: {k} bf16 values do not fill whole words"),
                ));
            }
            DevWeight::Bf16 {
                w: upload_whole(stream, ring, (what, &mut bufs), (src, take), rows, k / 2)?,
                k,
            }
        }
        CardFormat::Bf16AsF32 => {
            let mut vals = vec![0.0f32; rows * k];
            dequant_row(t.ty, &flat_of(src, take)?, &mut vals)
                .map_err(::model::ModelError::from)?;
            DevWeight::F32 {
                w: upload_packed(stream, ring, what, &mut bufs, &vals, rows, k)?,
                k,
            }
        }
    };
    bufs.end()?;
    // An nvfp4 tensor's scales sit beside its planes, one f32 an expert (a
    // dense tensor's one): the planner's third buffer of it. A stack held as a room
    // reserves its capacity rows ([`CardFormat::stack_bytes`]): the buffer's length is the
    // reserved bytes, the plan's the backed ones.
    let scales = match &dw {
        DevWeight::Nvfp4 { scales, .. } | DevWeight::Nvfp4Stack { scales, .. } => {
            4 * scales.rows() as u64
        }
        _ => 0,
    };
    let bytes = format
        .stack_bytes(t.ty, t.dims[0], capacity as u64, rows as u64)
        .map(|b| (b.reserved + scales, b.backed + scales));
    let Some((reserved, backed)) = bytes else {
        return Err(GpuError::shape(
            what,
            format!(
                "tensor {name}: {capacity} rows reserved, {rows} backed have no {format:?} layout"
            ),
        ));
    };
    if u64::try_from(dw.resident_bytes()).ok() != Some(reserved) {
        // The upload's copies may still be running into the buffers this
        // error is about to drop; drain before they do.
        let _ = stream.synchronize();
        let err = GpuError::shape(
            what,
            format!(
                "tensor {name}: {format:?} upload holds {} device bytes, its layout {reserved}",
                dw.resident_bytes()
            ),
        );
        if made.is_some() {
            dw.dissolve_view();
        }
        return Err(err);
    }
    Ok((dw, made, backed))
}

/// [`upload_rows_in`] with every stack a plain buffer, the weight alone.
#[allow(
    clippy::too_many_arguments,
    reason = "one upload's stream, ring, caller, format, tensor, rows, bytes and scale (rust-quality R8)"
)]
fn upload_rows(
    stream: &CudaStream,
    ring: &mut UploadRing,
    what: &'static str,
    format: CardFormat,
    t: &TensorInfo,
    rows: usize,
    src: &[&[u8]],
    scale: Option<Vec<f32>>,
) -> Result<DevWeight, GpuError> {
    let at = (what, format, Homes::default());
    let (dw, _, _) = upload_rows_in(stream, ring, at, t, rows, src, scale)?;
    Ok(dw)
}

/// The first `take` bytes of `src`'s slices as one run, for a format that
/// packs on the host: the slice itself when there is one, a copy of the
/// spans' bytes in order when there are several.
fn flat_of<'a>(src: &[&'a [u8]], take: usize) -> Result<Cow<'a, [u8]>, GpuError> {
    match src {
        [one] => Ok(Cow::Borrowed(&one[..take])),
        _ => {
            let mut out = Vec::with_capacity(take);
            for slice in src {
                let len = slice.len().min(take - out.len());
                out.extend_from_slice(&slice[..len]);
                if out.len() == take {
                    break;
                }
            }
            Ok(Cow::Owned(out))
        }
    }
}

/// `data`, a format's finished packing, as a `rows` x `cols` device tensor
/// staged through `ring` ([`upload_whole`]).
fn upload_packed<T: DeviceCopy>(
    stream: &CudaStream,
    ring: &mut UploadRing,
    what: &'static str,
    bufs: &mut Buffers<'_>,
    data: &[T],
    rows: usize,
    cols: usize,
) -> Result<DeviceTensor<T>, GpuError> {
    let bytes = bytes_of(data);
    upload_whole(
        stream,
        ring,
        (what, bufs),
        (&[bytes], bytes.len()),
        rows,
        cols,
    )
}

/// The first `take` bytes of `src`'s slices, the device bytes of `rows` x
/// `cols` elements of `T`, as a device tensor staged through `ring`. The copy
/// writes every byte of the buffer, so the buffer is not zeroed first; a run
/// that is not the tensor's whole bytes is refused before anything is
/// allocated, and a copy that fails drops the buffer unread.
fn upload_whole<T: DeviceCopy>(
    stream: &CudaStream,
    ring: &mut UploadRing,
    (what, bufs): (&'static str, &mut Buffers<'_>),
    (src, take): (&[&[u8]], usize),
    rows: usize,
    cols: usize,
) -> Result<DeviceTensor<T>, GpuError> {
    let name = bufs.name;
    let whole = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(size_of::<T>()));
    if whole != Some(take) {
        let detail = format!(
            "tensor {name}: {take} bytes are not {rows} rows of {cols} {}-byte elements",
            size_of::<T>()
        );
        return Err(GpuError::shape(what, detail));
    }
    // SAFETY: the copy below writes all `take` bytes, the tensor's whole
    // buffer, on `stream`; when it fails the tensor is dropped here unread. A
    // tensor of the slab is filed in the set that holds it.
    let t = unsafe { bufs.unfilled::<T>(stream, rows, cols)? };
    let stage = Stage {
        what,
        name,
        dst: t.buf().cu_deviceptr(),
        dst_bytes: t.buf().num_bytes(),
    };
    ring.copy_bytes(stream, &stage, src, take)?;
    Ok(t)
}

/// `rows` rows of `format`, `row_recs` records a row, from `src`'s first `take`
/// bytes (the file's own rows), as two device tensors of the planes
/// ([`crate::planes`]): the codes `rows` x `code_cols` and the scale bytes
/// `rows` x `head_cols`, each element the plane's bytes as a little-endian
/// word of its own type. The split writes into the ring's slots, so no host
/// vector of the planes exists. The split refuses rows that do not fill both
/// planes before it writes anything (`UploadRing::copy_split`), so it writes
/// every plane byte or none, and neither plane is zeroed first.
fn upload_split<C: DeviceCopy, H: DeviceCopy>(
    stream: &CudaStream,
    ring: &mut UploadRing,
    (what, bufs): (&'static str, &mut Buffers<'_>),
    (format, row_recs): (PlaneFormat, usize),
    (src, take): (&[&[u8]], usize),
    (rows, code_cols, head_cols): (usize, usize, usize),
) -> Result<(DeviceTensor<C>, DeviceTensor<H>), GpuError> {
    let name = bufs.name;
    // SAFETY: `copy_split` writes every code byte on `stream` or fails,
    // dropping the codes here unread; a tensor of the slab is filed in the
    // set that holds it.
    let codes = unsafe { bufs.unfilled::<C>(stream, rows, code_cols)? };
    // SAFETY: `copy_split` writes every scale byte on `stream` or fails,
    // dropping the scales here unread; the slab as above.
    let heads = unsafe { bufs.unfilled::<H>(stream, rows, head_cols)? };
    let stage = |dst: sys::CUdeviceptr, dst_bytes: usize| Stage {
        what,
        name,
        dst,
        dst_bytes,
    };
    ring.copy_split(
        stream,
        (
            &stage(codes.buf().cu_deviceptr(), codes.buf().num_bytes()),
            &stage(heads.buf().cu_deviceptr(), heads.buf().num_bytes()),
        ),
        (format, row_recs),
        src,
        take,
    )?;
    Ok((codes, heads))
}

/// Whether every row of `k` values of the FP8_B128 rows `bytes` holds one
/// scale in all its blocks. DeepSeek's releases hold one a 128 by 128 tile.
fn one_scale_a_row(bytes: &[u8], k: usize) -> bool {
    const BLOCK: usize = 132;
    bytes.chunks_exact(k / 128 * BLOCK).all(|row| {
        let (blocks, _) = row.as_chunks::<BLOCK>();
        blocks.iter().all(|block| block[..4] == row[..4])
    })
}

/// The q8f32 two-plane layout of Q8_0 blocks: per block 8 code words (code j
/// in word j/4, byte j%4) and the block's f16 scale bits unchanged. The
/// kernels widen a scale with the hardware convert, and widening f16 to f32
/// is exact, so they multiply by the same f32 the reference dequantizes with.
pub fn q8_0_planes(blocks: &[Q8Block]) -> (Vec<u32>, Vec<u16>) {
    let mut qs = Vec::with_capacity(blocks.len() * 8);
    let mut d = Vec::with_capacity(blocks.len());
    for b in blocks {
        let mut w = [0u32; 8];
        for (j, &q) in b.q.iter().enumerate() {
            w[j / 4] |= u32::from(q as u8) << (8 * (j % 4));
        }
        qs.extend_from_slice(&w);
        d.push(b.d);
    }
    (qs, d)
}

#[cfg(test)]
mod tests {
    use super::{
        Buffers, DevWeight, HEAD_TENSOR, Homes, OWED, Owed, PlaneFormat, Q8Block, TensorPart,
        UploadRing, Weights, derived_slot_free, file_slot, head_tensor, part_format, part_formats,
        q8_0_planes, upload_budget, upload_rows, upload_split, upload_whole,
    };
    use cuda_core::DeviceBuffer;
    use gguf::Split;
    use gguf::card::CardFormat;
    use gguf::write::{Layout, TensorDecl, Writer};
    use gguf::{GgmlType, TensorInfo};
    use std::collections::BTreeMap;

    /// A load waits for what its rewrites dropped: past [`OWED`] bytes between two of them, and once
    /// after the last where anything is still owed, before what is made of the weights is handed
    /// on. A load that dropped nothing waits for nothing, and a derive that fails is its own error.
    ///
    /// FAIL-first: a `derived_then` without its `settle` hands on a set that still owes, and the
    /// first count is 0 waits; a `settle` without its test for 0 waits for a load of no rewrite.
    #[test]
    fn a_load_waits_once_after_its_last_rewrite_for_what_it_still_owes() {
        use std::cell::Cell;
        let waits = Cell::new(0);
        let wait = || {
            waits.set(waits.get() + 1);
            Ok(())
        };
        let quiet = |line: String| panic!("a wait that ran says nothing: {line}");
        let mut w = Weights::empty();
        let rewrites = |w: &mut Weights| {
            w.owed.add("blk.0.attn_q.weight", 4096, wait)?;
            w.owed.add("blk.0.attn_k.weight", 4096, wait)?;
            assert_eq!((waits.get(), w.owed.bytes), (0, 8192), "under the bound");
            Ok("the joints")
        };
        let made = w.derived_then(rewrites, wait, quiet).expect("made");
        assert_eq!(made, "the joints");
        assert_eq!((waits.get(), w.owed.bytes), (1, 0), "the last settle");

        w.derived_then(|_| Ok(()), wait, quiet).expect("no rewrite");
        assert_eq!(waits.get(), 1, "nothing owed, nothing waited for");

        let past = |w: &mut Weights| w.owed.add("blk.1.ffn_down.weight", OWED + 1, wait);
        w.derived_then(past, wait, quiet)
            .expect("one large rewrite");
        assert_eq!((waits.get(), w.owed.bytes), (2, 0), "waited for once");

        let fails = |w: &mut Weights| {
            w.owed.add("blk.2.attn_q.weight", 4096, wait)?;
            Err::<(), _>(crate::GpuError::state("test", "a shape"))
        };
        let e = (w.derived_then(fails, wait, quiet)).expect_err("the derive's");
        assert!(e.to_string().contains("a shape"), "{e}");
        assert_eq!(waits.get(), 2, "no wait after a failed derive");
    }

    /// A wait for the retirement thread that ran out of its bound.
    fn late() -> crate::GpuError {
        use std::time::Duration;
        crate::GpuError::Retirement {
            name: None,
            marker: 1,
            waited: Duration::from_millis(10_010),
            bound: Duration::from_secs(10),
            polls: 1_000,
            held_polls: 0,
            held_now: 0,
        }
    }

    /// A load's last wait that runs out of its bound ends no load: what was made is handed on, one
    /// line says the last weight's name, the bytes and that free room is used as read, and the bytes
    /// stay owed, for the set's next wait. Any other error of that wait ends the load, and so does
    /// every error of a wait past [`OWED`] between two rewrites.
    ///
    /// FAIL-first: a `derived_then` that returns every error of the last wait ends the first load
    /// with a `Retirement`; one that takes every error for a late thread goes on with the second;
    /// one that forgets the bytes reads 0 owed after the first.
    #[test]
    fn a_last_wait_past_its_bound_ends_no_load_and_says_what_is_owed() {
        let mut w = Weights::empty();
        let mut said = Vec::new();
        let rewrite = |w: &mut Weights| {
            w.owed.add("blk.3.gdp_q.weight", 4096, || Ok(()))?;
            Ok("the joint")
        };
        let made = w.derived_then(rewrite, || Err(late()), |line| said.push(line));
        assert_eq!(made.expect("the load goes on"), "the joint");
        assert_eq!(w.owed_bytes(), 4096, "the bytes stay owed");
        let [line] = &said[..] else {
            panic!("one line: {said:?}");
        };
        for part in [
            "the load goes on with up to 4096 B of the weights it replaced still on the card",
            "free room is used as read",
            "the last blk.3.gdp_q.weight: cuda-core's retirement thread had not run marker 1 of 2",
        ] {
            assert!(line.contains(part), "{line}, without {part:?}");
        }
        assert!(!line.contains('\n'), "{line}");

        let quiet = |line: String| panic!("no load goes on: {line}");
        let refused = || Err(crate::GpuError::state("test", "a frees hold"));
        let e = (w.derived_then(|_| Ok(()), refused, quiet)).expect_err("another error");
        assert!(matches!(e, crate::GpuError::State { .. }), "{e}");
        assert_eq!(w.owed_bytes(), 4096, "and they are still owed");

        let past = |w: &mut Weights| w.owed.add("blk.4.gdp_q.weight", OWED, || Err(late()));
        let last = || panic!("no last wait after a failed derive");
        let e = (w.derived_then(past, last, quiet)).expect_err("past the bound of the owed");
        assert!(matches!(e, crate::GpuError::Retirement { .. }), "{e}");
        assert!(
            e.to_string().contains("the last blk.4.gdp_q.weight: "),
            "{e}"
        );
    }

    /// A wait for dropped weights that runs out of its bound names the last one that was dropped,
    /// between two rewrites and after the last, and the bytes stay owed; a wait of no load names
    /// none.
    ///
    /// FAIL-first: a `settle` without its `for_buffer` says no name; a `for_buffer` without its
    /// `Retirement` arm the same.
    #[test]
    fn a_wait_past_its_bound_names_the_last_weight_dropped() {
        let says = |e: crate::GpuError, name: &str| {
            let (text, want) = (e.to_string(), format!("the last {name}: cuda-core's"));
            assert!(text.contains(&want), "{text}");
            assert!(text.contains("had not run marker 1 of 2 after"), "{text}");
        };
        let mut owed = Owed::default();
        owed.add("blk.3.gdp_q.weight", 4096, || Ok(()))
            .expect("under");
        let e = owed.settle(|| Err(late())).expect_err("the last wait");
        says(e, "blk.3.gdp_q.weight");
        assert_eq!(owed.bytes, 4096, "still owed");
        let e = (owed.add("blk.3.gdp_v.weight", OWED, || Err(late()))).expect_err("past the bound");
        says(e, "blk.3.gdp_v.weight");
        let bare = late().to_string();
        assert!(
            bare.starts_with("settle_retirements: cuda-core's retirement thread"),
            "{bare}"
        );
    }

    /// A load's last rewrite is off the card when what it makes is handed on, however far
    /// cuda-core's retirement thread is behind: the thread sleeps a second while one pair of 20 MiB
    /// parts is joined, under [`OWED`], and the free bytes read after lack nothing. Runs alone
    /// (`hw_held_`): it waits for the retirement thread and reads the card's free bytes.
    ///
    /// FAIL-first: [`Weights::derived`] without its last wait reads the parts' 40 MiB missing.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_loads_last_rewrite_is_off_the_card_when_it_is_handed_on() {
        let (_ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let (mut w, before) = joins_behind_a_busy_thread(&stream, 1);
        w.derived(&stream, |stream, w| {
            let [a, b, joint] = ["a", "b", "joint"].map(|part| test_part(0, part));
            w.join_rows(stream, &[&a, &b], joint)
        })
        .expect("the join");
        let held = before.saturating_sub(free_bytes());
        assert_eq!(held, 0, "{held} B are still held beside the joined weights");
        drop(w);
        crate::tensor::settle_retirements(&stream);
    }

    /// The name of part `part` of test join `j`.
    fn test_part(j: usize, part: &str) -> String {
        format!("derived.test.{j}.{part}")
    }

    /// The card's free bytes now.
    fn free_bytes() -> usize {
        crate::current_mem_info().expect("the card's free bytes").0
    }

    /// `joins` pairs of 20 MiB parts resident ([`test_part`]), cuda-core's retirement thread put to
    /// sleep for a second behind them, and the card's free bytes before it slept.
    fn joins_behind_a_busy_thread(
        stream: &cuda_core::CudaStream,
        joins: usize,
    ) -> (Weights, usize) {
        use crate::DeviceTensor;
        use std::sync::mpsc;
        use std::time::Duration;

        /// Runs on the retirement thread: says it is there, then keeps it.
        struct Busy(mpsc::Sender<()>);
        impl Drop for Busy {
            fn drop(&mut self) {
                let _ = self.0.send(());
                std::thread::sleep(Duration::from_secs(1));
            }
        }

        // BF16 rows of 2,048 values, 4 KiB each: 20 MiB a part, a whole number of 2 MiB granules.
        const K: usize = 2048;
        const ROWS: usize = (20 << 20) / (2 * K);
        let mut w = Weights::empty();
        for j in 0..joins {
            for part in ["a", "b"] {
                let t = DeviceTensor::<u32>::zeroed(stream, ROWS, K / 2).expect("a part");
                w.insert_derived(test_part(j, part), DevWeight::Bf16 { w: t, k: K })
                    .expect("a free name");
            }
        }
        stream.synchronize().expect("the parts are zeroed");
        crate::tensor::settle_retirements(stream);
        let before = free_bytes();
        let (started, busy) = mpsc::channel();
        cuda_core::completion::retain_until_complete(Busy(started), stream)
            .expect("work for the retirement thread");
        busy.recv_timeout(Duration::from_secs(5))
            .expect("the retirement thread is busy");
        (w, before)
    }

    /// A load that joins its weights one after another holds at most [`OWED`] device bytes of the
    /// parts it replaced, however far cuda-core's retirement thread is behind: here the thread
    /// sleeps a second while six pairs of 20 MiB parts are joined, and the free bytes read after
    /// each join lack no more than that. Runs alone (`hw_held_`): it waits for the retirement
    /// thread and reads the card's free bytes.
    ///
    /// FAIL-first: a [`Weights::owe`] that does not wait leaves every part on the card, and the
    /// second join reads 80 MiB missing.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_load_of_joins_holds_a_bounded_share_of_the_parts_it_freed() {
        const JOINS: usize = 6;
        let (_ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let (mut w, before) = joins_behind_a_busy_thread(&stream, JOINS);
        for j in 0..JOINS {
            let (a, b) = (test_part(j, "a"), test_part(j, "b"));
            w.join_rows(&stream, &[&a, &b], test_part(j, "joint"))
                .expect("the join");
            let held = before.saturating_sub(free_bytes());
            assert!(
                held <= OWED,
                "after join {j} the card holds {held} B beside the joined weights, over {OWED}"
            );
        }
        drop(w);
        crate::tensor::settle_retirements(&stream);
    }

    /// A buffer the card has no memory for is refused with the tensor it was for, the bytes asked
    /// and the card's free bytes, by an upload's buffers, zeroed or not, and by a joint's, and is
    /// known as the card's out-of-memory. 64 TiB is past any card.
    ///
    /// FAIL-first: `no_buffer` returning the driver's error as it is, or a site that drops its
    /// `for_buffer`, loses the name, and the match goes red.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_refused_weight_names_its_tensor_its_bytes_and_the_cards_free_bytes() {
        const SIDE: usize = 1 << 22;
        let (_ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let bufs = |name| Buffers::of(name, Homes::default());
        // SAFETY: neither allocation is made, so no byte is read or left unwritten; neither set of
        // buffers has an allocation of the load's.
        let refused = unsafe {
            [
                (
                    "blk.0.raw",
                    bufs("blk.0.raw").unfilled::<u32>(&stream, SIDE, SIDE),
                ),
                (
                    "blk.0.zeroed",
                    bufs("blk.0.zeroed").zeroed::<u32>(&stream, SIDE, SIDE),
                ),
                (
                    "derived.joint",
                    super::unfilled_for::<u32>(&stream, "derived.joint", SIDE, SIDE),
                ),
            ]
        };
        for (want, got) in refused {
            let e = got.err().expect("64 TiB on a card");
            assert!(crate::is_card_oom(&e), "{e}");
            let crate::GpuError::NoBuffer {
                name,
                memory: crate::Memory::Card,
                bytes,
                free,
                ..
            } = &e
            else {
                panic!("{want}: {e}");
            };
            assert_eq!(name.as_deref(), Some(want));
            assert_eq!(*bytes, Some(SIDE * SIDE * 4));
            assert!(free.card.is_some_and(|b| b > 0), "{e}");
        }
    }

    /// A GGUF of F32 tensors of two rows of four named `names`, at `path`.
    fn write_file(path: &std::path::Path, names: &[&str]) {
        let decls: Vec<TensorDecl> = names
            .iter()
            .map(|n| TensorDecl {
                name: (*n).to_string(),
                dims: vec![4, 2],
                type_id: 0,
                nbytes: 32,
            })
            .collect();
        let layout = Layout::new(&[], decls).unwrap_or_else(|e| panic!("{e}"));
        let file =
            std::io::BufWriter::new(std::fs::File::create(path).unwrap_or_else(|e| panic!("{e}")));
        let mut w = Writer::new(file, layout).unwrap_or_else(|e| panic!("{e}"));
        for n in names {
            w.tensor(n, &[0u8; 32]).unwrap_or_else(|e| panic!("{e}"));
        }
        w.finish().unwrap_or_else(|e| panic!("{e}"));
    }

    #[test]
    fn a_row_of_two_scales_is_not_one_scale_a_row() {
        let rows = |scales: &[f32]| -> Vec<u8> {
            scales
                .iter()
                .flat_map(|s| s.to_le_bytes().into_iter().chain([0x38; 128]))
                .collect()
        };
        let one = |scales: &[f32]| super::one_scale_a_row(&rows(scales), 256);
        assert!(one(&[0.5, 0.5, 0.5, 0.5]), "one a tensor");
        assert!(one(&[0.5, 0.5, 0.25, 0.25]), "one a row");
        assert!(!one(&[0.5, 0.25, 0.5, 0.25]), "one a column tile");
        assert!(
            !one(&[0.5, 0.5, 0.5, 0.25]),
            "the last block of the last row"
        );
    }

    #[test]
    fn file_upload_budget_counts_the_named_format() {
        for (name, ty, k, bytes) in [
            (HEAD_TENSOR, GgmlType::BF16, 256, 16_896),
            (HEAD_TENSOR, GgmlType::BF16, 320, 40_960),
            ("token_embd.weight", GgmlType::BF16, 256, 65_536),
            ("plain.weight", GgmlType::BF16, 256, 65_536),
            (HEAD_TENSOR, GgmlType::F32, 256, 65_536),
            (HEAD_TENSOR, GgmlType::Q8_0, 256, 17_408),
        ] {
            let (block, size) = (ty.blck_size().unwrap(), ty.type_size().unwrap());
            let t = TensorInfo {
                name: name.into(),
                ty,
                dims: vec![k, 64],
                offset: 0,
                nbytes: k / block * size * 64,
            };
            assert_eq!(part_format(&t).unwrap().1, bytes, "{name} {ty} k={k}");
            assert_eq!(upload_budget(&t), bytes, "{name} {ty} k={k}");
        }
    }

    /// The uploads that write their buffers whole skip the zero fill and leave
    /// none of the bytes the allocation held: device memory filled with 0xff
    /// and freed just before an F32 upload and a Q8_0 split reads back as the
    /// file's bytes, and runs that would leave bytes unwritten are refused by
    /// name before anything is allocated.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_whole_uploads_leave_no_stale_byte() {
        let (_ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let (rows, recs) = (6, 4);
        let row = recs * 34;
        let file: Vec<u8> = (0..rows * row).map(|i| (i * 7 + 3) as u8).collect();
        let stale = || {
            drop(
                DeviceBuffer::from_host(&stream, &vec![0xffu8; file.len()]).expect("a dirty fill"),
            );
        };
        let mut ring = UploadRing::new(&stream, file.len()).expect("a ring");
        let f32s = |ring: &mut UploadRing, take| {
            upload_whole::<f32>(
                &stream,
                ring,
                ("test", &mut Buffers::of("f", Homes::default())),
                (&[&file[..]], take),
                1,
                file.len() / 4,
            )
        };
        let q8 = |ring: &mut UploadRing, take| {
            upload_split::<u32, u16>(
                &stream,
                ring,
                ("test", &mut Buffers::of("q", Homes::default())),
                (PlaneFormat::Q8_0, recs),
                (&[&file[..]], take),
                (rows, recs * 8, recs),
            )
        };

        stale();
        let w = f32s(&mut ring, file.len()).expect("an f32 upload");
        ring.finish(&stream).expect("the f32 copy");
        let back = w.buf().to_host_vec(&stream).expect("the f32 read");
        let bytes: Vec<u8> = back.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(bytes, file, "the f32 buffer holds the file's bytes");

        stale();
        let (qs, d) = q8(&mut ring, file.len()).expect("a q8_0 split");
        ring.finish(&stream).expect("the split copies");
        let (mut want_q, mut want_d) = (Vec::new(), Vec::new());
        for rec in file.as_chunks::<34>().0 {
            want_d.push(u16::from_le_bytes([rec[0], rec[1]]));
            want_q.extend(
                rec[2..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|w| u32::from_le_bytes(*w)),
            );
        }
        assert_eq!(qs.buf().to_host_vec(&stream).expect("the codes"), want_q);
        assert_eq!(d.buf().to_host_vec(&stream).expect("the scales"), want_d);

        let err = q8(&mut ring, file.len() - row)
            .err()
            .expect("rows short of the planes");
        assert!(
            err.to_string().contains("tensor q") && err.to_string().contains("plane bytes"),
            "{err}"
        );
        let err = f32s(&mut ring, file.len() - 4)
            .err()
            .expect("a run short of the buffer");
        assert!(
            err.to_string().contains("tensor f") && err.to_string().contains("are not 1 rows"),
            "{err}"
        );
    }

    /// What a packed load allocates is what its plan counts: every dense weight lies in one
    /// allocation of the slab's bytes, the freed tensor in one of its own, and the driver's ranges
    /// for them take the granules [`::model::placement::allocator_bytes`] counts over the same
    /// buffers. Each weight reads back as the file's bytes, the joint of two parts is those bytes
    /// where they lie, and a move that would free a part of the slab is refused by name.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_packed_load_allocates_what_its_plan_counts() {
        use super::{Weights, sys};
        use crate::graph::cu;
        use ::model::placement::{
            DenseSlab, ModelTensor, ModelTensors, Role, SlabPlace, allocator_bytes, whole_on_card,
        };
        use std::collections::BTreeSet;
        use std::num::NonZeroU64;

        fn rule(t: &ModelTensor) -> SlabPlace {
            match t.name.as_str() {
                "blk.0.router" => SlabPlace::Part { joint: 0, at: 0 },
                "blk.0.router_tail" => SlabPlace::Part { joint: 0, at: 1 },
                "blk.0.merged" => SlabPlace::Freed,
                _ => SlabPlace::Resident,
            }
        }
        // The large matrix passes a 2 MiB granule by half; the tail comes before the rows it
        // follows in the joint.
        let shapes: [(&str, [u64; 2]); 5] = [
            ("blk.0.router_tail", [64, 1]),
            ("blk.0.large", [1024, 768]),
            ("blk.0.norm", [300, 1]),
            ("blk.0.router", [64, 33]),
            ("blk.0.merged", [64, 7]),
        ];
        let values = |n: usize, dims: [u64; 2]| -> Vec<f32> {
            (0..dims[0] * dims[1])
                .map(|i| (i * 31 + n as u64) as f32)
                .collect()
        };
        let path = std::env::temp_dir().join(format!("bloomery-slab-{}.gguf", std::process::id()));
        let decls = shapes
            .iter()
            .map(|&(name, dims)| TensorDecl {
                name: name.to_string(),
                dims: dims.to_vec(),
                type_id: 0,
                nbytes: dims[0] * dims[1] * 4,
            })
            .collect();
        let layout = Layout::new(&[], decls).expect("the layout");
        let file = std::io::BufWriter::new(std::fs::File::create(&path).expect("the file"));
        let mut out = Writer::new(file, layout).expect("the writer");
        for (n, &(name, dims)) in shapes.iter().enumerate() {
            let bytes: Vec<u8> = values(n, dims)
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            out.tensor(name, &bytes).expect("a tensor");
        }
        out.finish().expect("the file's end");
        let split = Split::open(&path).expect("the file opens");
        std::fs::remove_file(&path).expect("the file is unlinked");

        let model = ModelTensors {
            tensors: shapes
                .iter()
                .map(|&(name, dims)| ModelTensor {
                    name: name.to_string(),
                    shard: 0,
                    layer: Some(0),
                    role: Role::Attention,
                    ty: GgmlType::F32,
                    dims: dims.to_vec(),
                    file_bytes: dims[0] * dims[1] * 4,
                    gathered_rows: None,
                })
                .collect(),
            layers: 1,
            experts: 1,
            experts_used: 1,
            bf16_words: |_| false,
            dense_slab: Some(rule),
        };
        let rows: Vec<_> = model
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| whole_on_card(i, t, 0, &model).expect("a row"))
            .collect();
        let planned = DenseSlab::of_card(&model, &rows, 0)
            .expect("the slab's plan")
            .expect("a packed program")
            .bytes();

        let (_ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut w = Weights::load_rows(&stream, &split, &model, &rows, 0).expect("the load");
        let at = |w: &Weights, name: &str| w.get(name).expect("a resident weight").at();
        let range = |w: &Weights, name: &str| {
            let (mut base, mut bytes) = (0, 0usize);
            // SAFETY: both locals are what the call writes; the address is a live allocation's.
            let rc = unsafe { sys::cuMemGetAddressRange_v2(&mut base, &mut bytes, at(w, name)) };
            cu(rc, "cuMemGetAddressRange_v2").expect("the allocation's range");
            (base, bytes as u64)
        };
        let slab = range(&w, "blk.0.large");
        assert_eq!(slab.1, planned, "the slab is the plan's bytes");
        let merged = 64 * 7 * 4;
        for &(name, _) in &shapes {
            let want = name != "blk.0.merged";
            assert_eq!(range(&w, name) == slab, want, "{name} in the slab");
        }
        assert_eq!(range(&w, "blk.0.merged").1, merged);
        let granule = NonZeroU64::new(2 << 20).expect("nonzero");
        let allocated: BTreeSet<_> = shapes.iter().map(|&(name, _)| range(&w, name)).collect();
        assert_eq!(
            allocator_bytes(granule, allocated.iter().map(|&(_, bytes)| bytes)),
            allocator_bytes(granule, [planned, merged]),
        );
        let read = |w: &Weights, name: &str| match w.get(name) {
            Some(DevWeight::F32 { w, .. }) => w.buf().to_host_vec(&stream).expect("the read"),
            _ => panic!("{name}: resident f32 rows"),
        };
        for (n, &(name, dims)) in shapes.iter().enumerate() {
            assert_eq!(read(&w, name), values(n, dims), "{name}");
        }

        let err = w
            .relayout(&stream, &split, "blk.0.large", CardFormat::F32)
            .expect_err("a part of the slab is not freed");
        assert!(err.to_string().contains("slab"), "{err}");
        let first = at(&w, "blk.0.router");
        let parts = ["blk.0.router", "blk.0.router_tail"];
        w.join_rows(&stream, &parts, "derived.joint".to_string())
            .expect("the joint");
        assert_eq!(at(&w, "derived.joint"), first, "no copy");
        let mut want = values(3, [64, 33]);
        want.extend(values(0, [64, 1]));
        assert_eq!(read(&w, "derived.joint"), want);
        assert!(w.get("blk.0.router").is_none(), "the parts are the joint's");
    }

    /// A q6_K hyper-connection matrix in the card format its role gives it
    /// ([`CardFormat::Q8_0Planes`], `placement::card_format_of_role`) uploads as the Q8_0 planes of
    /// its f32 dequantization requantized to Q8_0 blocks ([`gguf::requant`]): the Qwen4
    /// `UD-IQ4_XS` file's `hc_*_up` shape (rows of 256 values, one q6_K block a row). The planes
    /// read back as those blocks' codes and scales, and the device bytes are the plan's
    /// (`CardFormat::resident_bytes`). Mutant: no requantizing arm, so the q6_K bytes are read as
    /// q8_0 records: the planes are refused as short or hold other codes.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_q6_k_matrix_uploads_as_the_q8_0_planes_of_its_dequantization() {
        let (_ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let (rows, k) = (6usize, 256usize);
        // 210 B a row: 208 bytes of codes and group scales from a fixed generator (every bit
        // pattern is a valid block), then the row's f16 scale.
        let mut state = 0x2545_f491_u32;
        let mut file = Vec::with_capacity(rows * 210);
        for r in 0..rows {
            for _ in 0..208 {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                file.push((state >> 24) as u8);
            }
            let d = 0.003 * (r + 1) as f32;
            file.extend_from_slice(&gguf::quant::f32_to_f16_bits(d).to_le_bytes());
        }
        let t = TensorInfo {
            name: "blk.0.hc_attn_up.weight".into(),
            ty: GgmlType::Q6_K,
            dims: vec![k as u64, rows as u64],
            offset: 0,
            nbytes: file.len() as u64,
        };
        let planned = CardFormat::Q8_0Planes
            .resident_bytes(GgmlType::Q6_K, k as u64, rows as u64)
            .expect("the plan sizes a q6_K matrix in q8_0 planes");
        let mut ring = UploadRing::new(&stream, planned as usize).expect("a ring");
        let w = upload_rows(
            &stream,
            &mut ring,
            "test",
            CardFormat::Q8_0Planes,
            &t,
            rows,
            &[&file[..]],
            None,
        )
        .expect("a q6_K matrix uploads in q8_0 planes");
        ring.finish(&stream).expect("the copies");
        assert_eq!(
            w.resident_bytes() as u64,
            planned,
            "the plan's device bytes"
        );
        let DevWeight::Q8_0 { qs, d, k: width } = &w else {
            panic!("a q8_0 weight, not another resident form");
        };
        assert_eq!(*width, k, "the row width");
        let want = gguf::requant::q8_0_of_rows(GgmlType::Q6_K, &file, rows, k)
            .expect("the file's rows requantize");
        let blocks: Vec<Q8Block> = want
            .bytes
            .as_chunks::<34>()
            .0
            .iter()
            .map(Q8Block::from_bytes)
            .collect();
        let (want_q, want_d) = q8_0_planes(&blocks);
        assert_eq!(qs.buf().to_host_vec(&stream).expect("the codes"), want_q);
        assert_eq!(d.buf().to_host_vec(&stream).expect("the scales"), want_d);
        assert!(
            want.max_abs_err > 0.0,
            "the planes are not the q6_K values exactly"
        );
    }

    /// An index pool's projection and a latent mixer's per-head matrix in the card format their roles
    /// give them ([`CardFormat::Q8_0Planes`], `placement::card_format_of_role`) upload as the Q8_0
    /// planes [`gguf::requant`] makes of their rows, at the plan's device bytes: the 128 x 128
    /// compressor matrices a llama.cpp-converted Hy4.1-flash file keeps in f32, and the same matrices
    /// and the 192-wide per-head keys its GSQ-RCO files keep in bf16. Mutant: the format left to the
    /// file's type (an f32 weight, which `Weights::q8_planes` refuses).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_float_projections_upload_as_the_q8_0_planes_their_roles_ask() {
        use ::model::placement::Role;
        let (_ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut state = 0x2545_f491_u32;
        for (name, ty, role, rows, k) in [
            (
                "blk.0.indexer_compressor_gate.weight",
                GgmlType::F32,
                Role::IndexPool,
                128usize,
                128usize,
            ),
            (
                "blk.0.indexer_compressor_gate.weight",
                GgmlType::BF16,
                Role::IndexPool,
                128,
                128,
            ),
            (
                "blk.0.attn_k_b.weight",
                GgmlType::BF16,
                Role::LatentHeads,
                512,
                192,
            ),
        ] {
            let mut file = Vec::with_capacity(rows * k * 4);
            for _ in 0..rows * k {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let v = (f64::from(state) / f64::from(u32::MAX) - 0.5) as f32;
                match ty {
                    GgmlType::BF16 => {
                        file.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
                    }
                    _ => file.extend_from_slice(&v.to_le_bytes()),
                }
            }
            let what = format!("{name} in {ty}");
            let t = TensorInfo {
                name: name.into(),
                ty,
                dims: vec![k as u64, rows as u64],
                offset: 0,
                nbytes: file.len() as u64,
            };
            let format = ::model::placement::card_format_of_role(ty, role).expect("a card format");
            let planned = format
                .resident_bytes(ty, k as u64, rows as u64)
                .unwrap_or_else(|| panic!("{what}: the plan sizes it in q8_0 planes"));
            assert_eq!(planned, (rows * k / 32 * 34) as u64, "{what}");
            let mut ring = UploadRing::new(&stream, file.len()).expect("a ring");
            let spans = [&file[..]];
            let w = upload_rows(&stream, &mut ring, "test", format, &t, rows, &spans, None)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            ring.finish(&stream).expect("the copies");
            assert_eq!(
                w.resident_bytes() as u64,
                planned,
                "{what}: the plan's bytes"
            );
            let DevWeight::Q8_0 { qs, d, k: width } = &w else {
                panic!("{what}: a q8_0 weight, not another resident form");
            };
            assert_eq!(*width, k, "{what}: the row width");
            let want = gguf::requant::q8_0_of_rows(ty, &file, rows, k)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            // Half a code of the block's step and the f16 scale's rounding, at |v| of a half at most.
            assert!(
                want.max_abs_err <= 0.5625 * 0.5 / 127.0,
                "{what}: {}",
                want.max_abs_err
            );
            let blocks = want.bytes.as_chunks::<34>().0.iter();
            let blocks: Vec<Q8Block> = blocks.map(Q8Block::from_bytes).collect();
            let (want_q, want_d) = q8_0_planes(&blocks);
            assert_eq!(
                qs.buf().to_host_vec(&stream).expect("the codes"),
                want_q,
                "{what}"
            );
            assert_eq!(
                d.buf().to_host_vec(&stream).expect("the scales"),
                want_d,
                "{what}"
            );
        }
    }

    /// The head is `output.weight` when the file has it, the token embedding
    /// when it has no output (tied), and `output.weight` again when it has
    /// neither, which every reader refuses by name as absent.
    #[test]
    fn the_head_is_the_output_else_the_tied_embedding() {
        let dir = std::env::temp_dir().join(format!("bloomery-head-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{e}"));
        let cases = [
            (&["token_embd.weight", "output.weight"][..], HEAD_TENSOR),
            (&["token_embd.weight"][..], "token_embd.weight"),
            (&["output.weight"][..], HEAD_TENSOR),
            (&["output_norm.weight"][..], HEAD_TENSOR),
        ];
        for (i, (names, want)) in cases.iter().enumerate() {
            let path = dir.join(format!("{i}.gguf"));
            write_file(&path, names);
            let split = Split::open(&path).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(head_tensor(&split), *want, "{names:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `insert_derived`'s guard, which runs before anything is filed: a name
    /// outside the `derived.` prefix is refused even when nothing holds it,
    /// and a `derived.` name already resident is refused.
    #[test]
    fn derived_slot_refuses_a_file_name_and_a_resident_name() {
        let mut by_name = BTreeMap::new();
        by_name.insert("output.weight".to_string(), ());
        by_name.insert("derived.a".to_string(), ());
        assert!(derived_slot_free(&by_name, "derived.b").is_ok());
        assert!(derived_slot_free(&by_name, "output_norm.weight").is_err());
        assert!(derived_slot_free(&by_name, "derived.a").is_err());
    }

    /// A file tensor in the derived namespace is refused by name, so it never
    /// stands in for a weight the engine derives (a nemotron_h zero conv
    /// bias); every other file name is taken.
    #[test]
    fn a_file_tensor_never_takes_a_derived_name() {
        let err = file_slot("derived.nemotron_h.zero_conv_bias")
            .expect_err("a derived name in the file")
            .to_string();
        assert!(err.contains("derived.nemotron_h.zero_conv_bias"), "{err}");
        assert!(file_slot("output.weight").is_ok());
    }

    #[test]
    fn malformed_part_sizes_are_refused_before_upload() {
        let mut accepted = Vec::new();
        for (dims, nbytes, spans) in [
            (vec![256, 1], 143, vec![&[0u8; 143][..]]),
            (vec![256, 1], 145, vec![&[0u8; 145][..]]),
            (vec![0, 1], 0, vec![]),
            (vec![256, 0], 0, vec![]),
            (vec![], 0, vec![]),
            (vec![257, 1], 144, vec![&[0u8; 144][..]]),
            (vec![256, u64::MAX], 144, vec![&[0u8; 144][..]]),
            (vec![256, 1], 144, vec![&[0u8; 143][..]]),
            (vec![256, 1], 144, vec![&[0u8; 145][..]]),
        ] {
            let part = TensorPart {
                info: TensorInfo {
                    name: "bad".into(),
                    dims: dims.clone(),
                    ty: GgmlType::Q4_K,
                    offset: 0,
                    nbytes,
                },
                spans,
                scale: None,
            };
            if !std::panic::catch_unwind(|| part_formats(&[part], |_| false, |_| None))
                .is_ok_and(|result| result.is_err())
            {
                accepted.push((dims, nbytes));
            }
        }
        assert!(accepted.is_empty(), "not refused safely: {accepted:?}");
        let part = TensorPart {
            info: TensorInfo {
                name: "good".into(),
                dims: vec![256, 1],
                ty: GgmlType::Q4_K,
                offset: 0,
                nbytes: 144,
            },
            spans: vec![&[0u8; 72], &[0u8; 72]],
            scale: None,
        };
        assert!(part_formats(&[part], |_| false, |_| None).is_ok());
    }

    /// Every type with a card format takes a part, and of the types a tensor scale multiplies only
    /// NVFP4, whose part carries its scale: a scaled type that gains a card format fails here
    /// until its part upload reads the scale.
    #[test]
    fn part_formats_follows_the_scale_rule() {
        for row in gguf::QROWS {
            let nbytes = gguf::tensor_bytes(row.blck, row.bytes, &[256, 2]).unwrap();
            let bytes = vec![0u8; usize::try_from(nbytes).unwrap()];
            let part = TensorPart {
                info: TensorInfo {
                    name: "part".into(),
                    dims: vec![256, 2],
                    ty: row.ty,
                    offset: 0,
                    nbytes,
                },
                spans: vec![&bytes],
                scale: row.ty.reads_scale().then(|| vec![1.0]),
            };
            let result = part_formats(&[part], |_| false, |_| None);
            if row.card.layout.is_some() && (!row.ty.reads_scale() || row.ty == GgmlType::NVFP4) {
                assert!(result.is_ok(), "{}: {result:?}", row.ty);
            } else {
                let error = result.unwrap_err().to_string();
                assert!(
                    error.contains("no part upload takes"),
                    "{}: {error}",
                    row.ty
                );
            }
        }
    }

    /// A part list is checked whole before any upload: a name given twice or held already, a
    /// derived name, a type with no part upload, and tensor scales a type reads missing, of
    /// another count or not finite, or given to a type that reads none, are refused by name;
    /// distinct parts of types with a card format pass, an NVFP4 part with its scale and a stack
    /// with one an expert among them, their staging bytes summed.
    #[test]
    fn a_part_list_is_refused_before_any_upload() {
        let part = |name: &str, ty: GgmlType, dims: &[u64], scale: Option<Vec<f32>>| {
            let nbytes =
                gguf::tensor_bytes(ty.blck_size().unwrap(), ty.type_size().unwrap(), dims).unwrap();
            TensorPart {
                info: TensorInfo {
                    name: name.to_string(),
                    dims: dims.to_vec(),
                    ty,
                    offset: 0,
                    nbytes,
                },
                spans: vec![&[0u8; 512][..nbytes as usize]],
                scale,
            }
        };
        let (q8, wide) = (GgmlType::Q8_0, GgmlType::F32);
        let row = [32, 2];
        let none = |_: &str| false;
        let ok = [part("a", q8, &row, None), part("b", wide, &row, None)];
        let (formats, budget) = part_formats(&ok, none, |_| None).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(formats.len(), 2);
        // Q8_0 [32, 2] stages 68 plane bytes, F32 [32, 2] 256.
        assert_eq!(budget, 68 + 256);
        let nv = |name, dims: &[u64], scale| part(name, GgmlType::NVFP4, dims, scale);
        let scaled = [
            nv("n", &[64, 2], Some(vec![0.5])),
            nv("s", &[64, 1, 3], Some(vec![0.5; 3])),
        ];
        assert!(part_formats(&scaled, none, |_| None).is_ok());
        for (bad, says) in [
            (
                vec![part("a", q8, &row, None), part("a", wide, &row, None)],
                "given twice",
            ),
            (vec![part("derived.x", wide, &row, None)], "derived"),
            (
                vec![part("r", GgmlType::F8E4M3_ROWS, &row, Some(vec![1.0]))],
                "no part upload takes",
            ),
            (
                vec![nv("n", &[64, 2], None)],
                "reads 1 finite tensor scales; the part carries none",
            ),
            (
                vec![nv("s", &[64, 1, 3], Some(vec![0.5]))],
                "reads 3 finite tensor scales; the part carries 1 values",
            ),
            (
                vec![nv("n", &[64, 2], Some(vec![f32::NAN]))],
                "the part carries 1 values, 0 finite",
            ),
            (
                vec![part("q", q8, &row, Some(vec![1.0]))],
                "reads 0 finite tensor scales",
            ),
        ] {
            let e = part_formats(&bad, none, |_| None)
                .map(|_| ())
                .unwrap_err()
                .to_string();
            assert!(e.contains(says), "{e}");
        }
        let e = part_formats(&ok[..1], |name| name == "a", |_| None)
            .map(|_| ())
            .unwrap_err();
        assert!(e.to_string().contains("a given twice"), "{e}");
    }
}
