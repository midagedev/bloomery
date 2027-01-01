//! The DSpark draft on the card, common to every family that drafts with
//! one: [`DsparkBody`] runs fc over the target's tapped rows (or the fused
//! mixes of a draft with no fc, [`fuse`]), keeps the
//! context ring's slots, stages a block, and runs the head chain (norm,
//! projection, then the Markov loop and the draft-to-target id map or the
//! selector, [`head::HeadTail`]) with one graph per width. The layers
//! between the embedded block and the head are a family's
//! ([`DraftLayers`]): V4.1's live in `bloomery-gpu-deepseek41`, the dense
//! Qwen3-shaped layer in [`dense`] (DFlash2's too, with [`conv`]), Inkling
//! 2's layer over its own context projections in [`ctx_dense`]. The
//! draft's geometry is [`bloomery_runtime::dspark::DsparkShape`].

use crate::DeviceBufferRaw;
use crate::checkpoint::saved::SaveLane;
use crate::checkpoint::sheet::{HostPlane, Pages, Place, Planes, Sheet};
use crate::draft_taps::CardTaps;
use std::mem::ManuallyDrop;
use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, DeviceCopy};
use gguf::GgmlType;
use model::arch::dspark::head_matrix;
use runtime::dspark::{
    BaseHead, Context, DraftVocab, DsparkShape, HeadKind, HeadMatrix, HeadPlace, append_cut,
};
use runtime::reach::{Rows, Write};

use crate::q8f32::{E4m3Scales, GemvOut, Q8_0GemvMcolArgs};
use crate::tensor::fill_u32_async;
use crate::weights::{DevWeight, Weights};
use crate::{DeviceTensor, Gpu, GpuError, Graph, WindowMut};

pub mod anchor_draft;
pub mod block_attn;
pub mod conv;
pub mod correction;
pub mod ctx_dense;
pub mod dense;
pub mod fold;
pub mod fuse;
pub mod head;
pub mod kv_planes;
pub mod latent_draft;
pub mod ring;
pub mod rnn;
pub mod selector;
pub mod stage;
pub mod w4a16;
pub mod wide;

use fuse::{FuseArgs, FuseKernels};
use head::{Head, HeadRows, HeadWeights};
use ring::Positions;
use stage::{Inbox, put_f32};
use w4a16::{Cols, Nv4Rows, Out, W4a16};
use wide::WideAppend;

const WHAT: &str = "dspark";

/// Q8_0 rows on the card in the form the Q8_0 row kernels take
/// (`q8f32::enqueue_q8_0_gemv_mcol`): the quants and the f16 scales apart.
pub struct Q8Rows {
    /// The quants, four to a word, row-major.
    pub qs: DeviceTensor<u32>,
    /// One f16 scale (its bits) per 32 values.
    pub d: DeviceTensor<u16>,
}

/// fc over the taps and the hidden norm after it: rows of
/// `taps.len() * hidden` floats in, `hidden` out.
pub struct FcWeights {
    /// fc's rows.
    pub fc: Q8Rows,
    /// The hidden norm's gain.
    pub norm: DeviceTensor<f32>,
    /// The hidden norm's epsilon.
    pub eps: f32,
}

/// fc as an NVFP4 matrix ([`w4a16`]) and the hidden norm after it: an
/// NVFP4 draft's [`FcWeights`].
pub struct Fc4Weights {
    /// fc's rows: `hidden` rows of `taps.len() * hidden` values.
    pub fc: Nv4Rows,
    /// The hidden norm's gain.
    pub norm: DeviceTensor<f32>,
    /// The hidden norm's epsilon.
    pub eps: f32,
}

/// A draft's fused context ([`Context::Fuse`]): the mixes' weights over the
/// taps (each a softmax of the file's row, [`fuse::mix_weights`]) and each
/// mix's norm gain, the draft layers' in order and the head's last.
pub struct FuseWeights {
    /// `mixes · taps` weights.
    pub mix: DeviceBuffer<f32>,
    /// `mixes · hidden` gains.
    pub gains: DeviceBuffer<f32>,
    /// The mixes' norm epsilon.
    pub eps: f32,
}

/// How an append turns tapped rows into the layers' context rows.
#[expect(
    clippy::large_enum_variant,
    reason = "one a draft, made once at load and never moved after"
)]
enum ContextIn {
    /// fc and the hidden norm, a group of rows at a time. With `pairs` (under
    /// layers of [`DraftLayers::reads_bf16`]) the group's rows as BF16 pairs
    /// there first, and the product over them.
    Fc {
        w: FcWeights,
        pairs: Option<DeviceBuffer<f32>>,
    },
    /// The same of an NVFP4 fc: the group's rows as bf16 columns, the W4A16
    /// product, the norm.
    Fc4 { w: Fc4Weights, k: W4a16, cols: Cols },
    /// Every mix of every row in one launch ([`fuse`]).
    Fuse {
        w: FuseWeights,
        k: FuseKernels,
        mixes: usize,
    },
}

/// A family's draft layers: everything between the embedded block rows and
/// the head's input, and the context rows' append. Each call that launches
/// is preceded by its stage call, outside any capture, so the per-width and
/// append graphs replay with this call's positions. The owner records its
/// graphs at load, before any stage call: the launches read their staged
/// inputs from device addresses and stand from the layers' construction.
pub trait DraftLayers {
    /// The most rows a block holds: the widest block these layers' scratch
    /// takes.
    const MAX_ROWS: usize;

    /// The most rows a block of this load holds, at most
    /// [`DraftLayers::MAX_ROWS`]: a load of narrower blocks than its type
    /// takes sizes and captures only its own. The owner records one block
    /// graph per row count in `1..=block_rows()` and sizes the head's rows
    /// by it.
    fn block_rows(&self) -> usize {
        Self::MAX_ROWS
    }

    /// The most context rows one append graph takes. The owner records one
    /// append graph per row count in `1..=APPEND_GROUP`; an append of more
    /// rows runs eager, a group at a time or the layers' wide one
    /// ([`DraftLayers::append_wide`]).
    const APPEND_GROUP: usize;

    /// The draft's hidden width: the rows [`DraftLayers::enqueue_block`]
    /// reads and writes.
    fn hidden(&self) -> usize;

    /// Stage the next [`DraftLayers::append_kv`]: `n` context rows at
    /// positions `first..first + n`. Never inside a capture. The owner stages
    /// one run of rows: `first` is the last stage's end, or any position
    /// after a [`DraftLayers::reset`] ([`DsparkBody::skip`] starts the
    /// context over rather than leave a gap after rows).
    fn stage_kv(&mut self, gpu: &Gpu, first: u32, n: usize) -> Result<(), GpuError>;

    /// Append the staged context rows to every layer's KV. Each row of `x` is
    /// already fc over the taps, then the hidden norm,
    /// [`DraftLayers::hidden`] floats; under a fused context ([`FuseWeights`])
    /// `x` holds one block of [`DraftLayers::APPEND_GROUP`] rows per mix, layer
    /// `l`'s mix from row `l · APPEND_GROUP`. The layer's own K/V projections and
    /// rotation are its own. Capturable.
    fn append_kv(&mut self, gpu: &Gpu, x: &DeviceBuffer<f32>, n: usize) -> Result<(), GpuError>;

    /// The rows the next [`DraftLayers::append_wide`] may hold: what is left to
    /// the ring's end, at most the rows this load's scratch takes, which a load
    /// with no context yet gives. 0, the default, for layers with no such
    /// append.
    fn wide_room(&self) -> usize {
        0
    }

    /// [`DraftLayers::append_kv`] of more than [`DraftLayers::APPEND_GROUP`]
    /// staged rows, at most [`DraftLayers::wide_room`], from the owner's
    /// quantized rows. Launched as it is called: no graph holds it.
    fn append_wide(&mut self, _gpu: &Gpu, _x: &WideAppend, _n: usize) -> Result<(), GpuError> {
        Err(GpuError::State {
            what: WHAT,
            missing: "layers with a wide append",
        })
    }

    /// Stage the next [`DraftLayers::enqueue_block`]: `m` rows after `last`,
    /// the token at the target's position `pos`, over `ctx` visible context
    /// rows. Under [`EmbedSource::Target`] the layers embed the rows here
    /// from `last` and the mask id; under [`EmbedSource::OwnHost`] the owner
    /// has written them to the block's input. Never inside a capture.
    fn stage_block(
        &mut self,
        gpu: &Gpu,
        last: u32,
        pos: u32,
        m: usize,
        ctx: usize,
    ) -> Result<(), GpuError>;

    /// The staged block pass: `m` rows through every layer, each attending to
    /// the visible context rows and to the block's rows under the file's
    /// mask. Leaves the last layer's output in `x`, `m` rows, before the
    /// head's norm. Capturable: the owner records one graph per `m`.
    fn enqueue_block(
        &mut self,
        gpu: &Gpu,
        x: &mut DeviceBuffer<f32>,
        m: usize,
    ) -> Result<(), GpuError>;

    /// Forget every context row: a new generation.
    fn reset(&mut self, gpu: &Gpu) -> Result<(), GpuError>;

    /// Whether these layers' slots count from the first row staged after a
    /// reset, whatever its position, and a block over fewer rows than the
    /// window reads those alone: a context may then start at any position
    /// ([`Positions::start`]). By default a block waits for a window of rows.
    fn starts_anywhere(&self) -> bool {
        false
    }

    /// Whether [`DraftLayers::cut`] is served; not by default.
    fn cuts(&self) -> bool {
        false
    }

    /// The context rows where they stand, for a copy a later [`DraftLayers::put`] gives back, or `None`
    /// for layers that take none back, the default.
    fn context(&self) -> Option<LayersContext<'_>> {
        None
    }

    /// Put back the context rows of `mark`, which these layers made. Waits for the card.
    fn put(&mut self, _gpu: &Gpu, _mark: &LayersMark) -> Result<(), GpuError> {
        Err(GpuError::State {
            what: WHAT,
            missing: "a context these layers can put back",
        })
    }

    /// Take back the last `n` context rows. The rows a later append wrote over are not brought back:
    /// up to `n` of the oldest rows a block reads are then of positions past the cut until as many
    /// rows have been appended.
    fn cut(&mut self, n: usize) -> Result<(), GpuError> {
        let _ = n;
        Err(GpuError::State {
            what: WHAT,
            missing: "a context these layers can cut",
        })
    }

    /// Whether [`DraftLayers::cut`] takes back all but the first of `rows` rows appended now, and every row a block then reads
    /// is still its own: the rows lie past the ones a block can read, or in a ring with room for them beside those. The default
    /// is layers that cannot say so.
    fn takes_ahead(&self, rows: usize) -> bool {
        let _ = rows;
        false
    }

    /// Whether the captured graphs replay what the layers would enqueue now.
    /// The owner stages that replay's rows, asks, then launches, and never
    /// asks before an eager pass. Layers whose captures bake in a setting a
    /// caller can change refuse by name; a replay no stage call has prepared
    /// refuses by name. The default says the captures always hold.
    fn replayable(&self) -> Result<(), GpuError> {
        Ok(())
    }

    /// Whether this load's Q8_0 products read their rows rounded to BF16: the
    /// owner's Q8_0 fc then reads its rows so too.
    fn reads_bf16(&self) -> bool {
        false
    }

    /// Card bytes these layers hold at `ctx` positions.
    fn card_bytes(&self, ctx: usize) -> u64;
}

/// A draft layers' context on the card ([`DraftLayers::context`]): where its rows start, how many, and
/// each layer's K and V planes.
pub struct LayersContext<'a> {
    pub base: Option<u32>,
    pub count: usize,
    pub planes: Vec<&'a DeviceBuffer<u16>>,
}

/// A [`LayersContext`] on the host.
pub struct LayersMark {
    pub base: Option<u32>,
    pub count: usize,
    pub planes: Vec<HostPlane<u16>>,
}

/// `planes` ([`LayersMark::planes`]) back into `held`, refused by name for buffers of other lengths. Waits
/// for the card.
pub fn planes_to_card(
    gpu: &Gpu,
    held: &[&DeviceBuffer<u16>],
    planes: &[HostPlane<u16>],
) -> Result<(), GpuError> {
    if held.len() != planes.len() || held.iter().zip(planes).any(|(p, m)| p.len() != m.len()) {
        return Err(GpuError::shape(WHAT, "a context of another draft put back"));
    }
    let stream = gpu.stream();
    let copied = held.iter().zip(planes).try_for_each(|(p, m)| {
        let m = m.values()?;
        // SAFETY: the plane holds `m`'s values, checked above, and `m` outlives the wait below, which a
        // copy that was refused reaches too.
        unsafe {
            cuda_core::memory::memcpy_htod_async(
                p.cu_deviceptr(),
                m.as_ptr(),
                size_of_val(m),
                stream.cu_stream(),
            )
        }
        .map_err(|source| GpuError::Driver {
            op: Some("cuMemcpyHtoDAsync_v2"),
            source,
        })
    });
    let waited = stream.synchronize();
    copied?;
    waited?;
    Ok(())
}

/// A draft's context where it stands ([`DsparkBody::context`]) and the stream that writes it.
pub struct DraftContext<'a> {
    positions: Positions,
    layers: LayersContext<'a>,
    stream: &'a CudaStream,
}

impl<'a> DraftContext<'a> {
    /// The context in the front of `sheet`'s copy, which keeps the order with the draft's own stream
    /// ([`Sheet::written_on`]). [`DraftPlaces::mark`] makes the mark of the planes.
    pub fn lay(self, sheet: &mut Sheet<'a>) -> Result<DraftPlaces, GpuError> {
        let LayersContext {
            base,
            count,
            planes,
        } = self.layers;
        sheet.written_on(self.stream);
        Ok(DraftPlaces {
            positions: self.positions,
            base,
            count,
            planes: (planes.into_iter())
                .map(|p| sheet.whole(p))
                .collect::<Result<_, _>>()?,
        })
    }

    /// The context on the host ([`Sheet::keep`]), in `pages` where it is not on `lane`.
    fn mark(self, lane: Option<&SaveLane>, pages: Vec<Pages>) -> Result<DraftMark, GpuError> {
        let stream = self.stream;
        let mut sheet = Sheet::default();
        let places = self.lay(&mut sheet)?;
        places.mark(&mut sheet.keep(lane, stream, pages)?)
    }
}

/// Where a sheet holds a draft's context ([`DraftContext::lay`]).
pub struct DraftPlaces {
    positions: Positions,
    base: Option<u32>,
    count: usize,
    planes: Vec<Place<u16>>,
}

impl DraftPlaces {
    /// The mark the sheet's `planes` hold.
    pub fn mark(self, planes: &mut Planes) -> Result<DraftMark, GpuError> {
        Ok(DraftMark {
            positions: self.positions,
            layers: LayersMark {
                base: self.base,
                count: self.count,
                planes: (self.planes.into_iter())
                    .map(|p| planes.get(p))
                    .collect::<Result<_, _>>()?,
            },
        })
    }
}

/// A draft's context on the host ([`DsparkBody::mark`]), at the position it was taken.
pub struct DraftMark {
    positions: Positions,
    layers: LayersMark,
}

impl DraftMark {
    /// The position the draft stood at.
    #[must_use]
    pub fn at(&self) -> u32 {
        self.positions.committed()
    }

    /// The host bytes it holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.layers.planes.iter().map(HostPlane::bytes).sum()
    }

    /// The mark's pageable memory, for the next to fill ([`DsparkBody::mark`]); none of a mark on a save
    /// lane, whose staging goes back to the lane here.
    #[must_use]
    pub fn into_pages(self) -> Vec<Pages> {
        let planes = self.layers.planes.into_iter();
        planes.filter_map(HostPlane::into_pages).collect()
    }

    /// Whether a draft put back here can stand at `to` ([`DsparkBody::go_back`]).
    #[must_use]
    pub fn returns(&self, to: u32) -> bool {
        self.positions.takes_back(to)
    }
}

/// Where the block's embedded rows come from.
#[derive(Debug)]
pub enum EmbedSource {
    /// The target's embedding rows: the layers embed them in
    /// [`DraftLayers::stage_block`].
    Target,
    /// The draft file's own table, kept on the host; the owner gathers the
    /// rows a pass needs there and widens them to f32.
    OwnHost(HostEmbed),
}

/// A draft's own embedding table on the host: `rows * cols` bf16 values,
/// row-major.
#[derive(Debug)]
pub struct HostEmbed {
    /// Ids the table holds (the target's vocabulary).
    pub rows: usize,
    /// The hidden width.
    pub cols: usize,
    /// The table's bf16 bits.
    pub bf16: Vec<u16>,
}

/// The target's output matrix as the draft's head borrows it: a copy on the
/// draft's card in the target file's type, each arm holding exactly its
/// planes, or the target's own resident matrix read in place on the target's
/// card. Each arm is a [`BaseHead`] of the runtime's plan ([`TargetHead::base`]);
/// the owner refuses by name a pair the plan refuses and a type its head chain
/// has no row kernel for.
pub enum TargetHead {
    /// Q6_K superblocks: the matrix's words.
    Q6K(DeviceTensor<u32>),
    /// The target's resident Q6_K matrix, read in place ([`InPlace`]): no
    /// copy, and none of its bytes the draft's.
    Q6KInPlace(InPlace),
    /// The target's resident Q4_K matrix, read in place: the super-blocks'
    /// words the K-quant gemv takes over the head's q8_1 rows.
    Q4KInPlace(InPlace),
    /// The target's resident Q5_K matrix, read in place: the file's blocks as words, over the head's
    /// q8_1 rows as the target's own head reads them
    /// ([`QuantSelKernels::enqueue_gemv_q5k_dense`]), or a list's rows of it.
    ///
    /// [`QuantSelKernels::enqueue_gemv_q5k_dense`]: crate::quant_sel::QuantSelKernels::enqueue_gemv_q5k_dense
    Q5KInPlace(InPlace),
    /// The target's resident NVFP4 matrix, read in place: its code and scale
    /// planes (`DevWeight::Nvfp4`) and the tensor's scale, which the NVFP4
    /// gemv takes over the head's q8_1 rows.
    Nvfp4InPlace { qs: InPlace, e: InPlace, scale: f32 },
    /// Q8_0 rows in the form the row kernel takes, copied: refused by the
    /// plan.
    Q8_0(Q8Rows),
    /// The target's resident Q8_0 matrix, read in place: its quants four to a
    /// word and its f16 scales apart, the form the Q8_0 row kernels take.
    Q8_0InPlace { qs: InPlace, d: InPlace<u16> },
    /// The target's resident BF16 matrix, read in place: two values to a word.
    Bf16InPlace(InPlace),
    /// The target's resident MXFP8, MXFP6 or FP8_B128 matrix, read in place: its code plane and
    /// its block scales, which `scales` names.
    E4m3InPlace {
        qs: InPlace,
        e: InPlace,
        scales: E4m3Scales,
    },
    /// The target's resident matrix in a type [`crate::raw_a16`] reads (Q3_K, Q2_K, Q2_0 and the
    /// I-quants), read in place: the file's own blocks as words, which one launch takes over up to
    /// [`Head::MAX_ROWS`] of the head's rows in BF16.
    LowBitInPlace { ty: GgmlType, w: InPlace },
}

impl TargetHead {
    /// The Q6_K words the head's row kernel reads: the copy's, or the
    /// target's in place; `None` for a type with no row kernel.
    pub(crate) fn q6k(&self) -> Option<&DeviceTensor<u32>> {
        match self {
            TargetHead::Q6K(w) => Some(w),
            TargetHead::Q6KInPlace(p) => Some(&p.w),
            TargetHead::Q4KInPlace(_)
            | TargetHead::Q5KInPlace(_)
            | TargetHead::Nvfp4InPlace { .. }
            | TargetHead::Q8_0(_)
            | TargetHead::Q8_0InPlace { .. }
            | TargetHead::Bf16InPlace(_)
            | TargetHead::E4m3InPlace { .. }
            | TargetHead::LowBitInPlace { .. } => None,
        }
    }

    /// Whether the projection reads the head's rows as q8_1 columns: a Q6_K,
    /// Q5_K, Q4_K or NVFP4 matrix, whose gemv the quantizer feeds.
    pub(crate) fn reads_q8_1(&self) -> bool {
        match self {
            TargetHead::Q6K(_)
            | TargetHead::Q6KInPlace(_)
            | TargetHead::Q4KInPlace(_)
            | TargetHead::Q5KInPlace(_)
            | TargetHead::Nvfp4InPlace { .. } => true,
            TargetHead::Q8_0(_)
            | TargetHead::Q8_0InPlace { .. }
            | TargetHead::Bf16InPlace(_)
            | TargetHead::E4m3InPlace { .. }
            | TargetHead::LowBitInPlace { .. } => false,
        }
    }

    /// The target's output matrix `name` of `w`, rows of `k` values, read in place by a head in `ctx`,
    /// the draft's context on the card `w` stands on: every type a target's own head opens with
    /// ([`head_matrix`]). `w` is the target's weights, or a copy of the matrix the caller holds on a
    /// draft's own card. A matrix of another width and a type with no row kernel are refused by name;
    /// the rows a block takes over it are [`Head::most_rows`]. Load-time only.
    ///
    /// # Safety
    ///
    /// As [`InPlace::new`], for every buffer of the matrix.
    pub unsafe fn in_place(
        w: &Weights,
        matrix: (&str, usize),
        ctx: &Arc<CudaContext>,
    ) -> Result<TargetHead, GpuError> {
        // SAFETY: the caller's contract is this one's.
        unsafe { TargetHead::in_place_over(w, matrix, None, ctx) }
    }

    /// [`TargetHead::in_place`] over the matrix's first `ids` rows: a matrix padded past the ids a
    /// head scores. More rows than it holds are refused by name.
    ///
    /// # Safety
    ///
    /// As [`InPlace::new`], for every buffer of the matrix.
    pub unsafe fn in_place_rows(
        w: &Weights,
        matrix: (&str, usize),
        ids: usize,
        ctx: &Arc<CudaContext>,
    ) -> Result<TargetHead, GpuError> {
        // SAFETY: the caller's contract is this one's.
        unsafe { TargetHead::in_place_over(w, matrix, Some(ids), ctx) }
    }

    /// Both above: every row, or the first `ids`.
    ///
    /// # Safety
    ///
    /// As [`InPlace::new`], for every buffer of the matrix.
    unsafe fn in_place_over(
        w: &Weights,
        (name, k): (&str, usize),
        ids: Option<usize>,
        ctx: &Arc<CudaContext>,
    ) -> Result<TargetHead, GpuError> {
        /// The window on `t`'s first `ids` rows, or on all of it.
        ///
        /// # Safety
        ///
        /// As [`InPlace::new`].
        unsafe fn over<T: DeviceCopy>(
            t: &DeviceTensor<T>,
            ids: Option<usize>,
            ctx: &Arc<CudaContext>,
        ) -> Result<InPlace<T>, GpuError> {
            // SAFETY: the caller's contract is this one's.
            unsafe {
                match ids {
                    Some(n) => InPlace::rows(t, n, ctx),
                    None => Ok(InPlace::new(t, ctx)),
                }
            }
        }
        let held = w
            .get(name)
            .ok_or_else(|| GpuError::tensor(WHAT, name, "resident on the target's card"))?;
        // SAFETY: the caller holds the matrix's buffers allocated and in place on `ctx`'s card.
        let words = |t: &DeviceTensor<u32>| unsafe { over(t, ids, ctx) };
        let refused = || {
            GpuError::shape(
                WHAT,
                format!(
                    "the target's {name} is no matrix of rows of {k} values a head reads in place (Q6_K, \
                     Q5_K, Q4_K, NVFP4, Q8_0, BF16 or E4M3 planes, or a low-bit type over rows of a \
                     multiple of 256)"
                ),
            )
        };
        match held {
            DevWeight::KQuant { ty, w, k: n } if *n == k => match head_matrix(*ty) {
                Some(HeadMatrix::Q6K) => Ok(TargetHead::Q6KInPlace(words(w)?)),
                Some(HeadMatrix::Q5K) => Ok(TargetHead::Q5KInPlace(words(w)?)),
                Some(HeadMatrix::Q4K) => Ok(TargetHead::Q4KInPlace(words(w)?)),
                Some(HeadMatrix::LowBit) if TargetHead::reads_low_bit(*ty, k) => {
                    Ok(TargetHead::LowBitInPlace {
                        ty: *ty,
                        w: words(w)?,
                    })
                }
                _ => Err(refused()),
            },
            DevWeight::Nvfp4 {
                qs, e, k: n, scale, ..
            } if *n == k => Ok(TargetHead::Nvfp4InPlace {
                qs: words(qs)?,
                e: words(e)?,
                scale: *scale,
            }),
            DevWeight::Q8_0 { qs, d, k: n } if *n == k => Ok(TargetHead::Q8_0InPlace {
                qs: words(qs)?,
                // SAFETY: as `words`.
                d: unsafe { over(d, ids, ctx) }?,
            }),
            DevWeight::Bf16 { w, k: n } if *n == k => Ok(TargetHead::Bf16InPlace(words(w)?)),
            DevWeight::Mxfp8 { k: n, .. }
            | DevWeight::Mxfp6 { k: n, .. }
            | DevWeight::Fp8B128 { k: n, .. }
                if *n == k =>
            {
                let e4m3 = w.e4m3(WHAT, name)?;
                Ok(TargetHead::E4m3InPlace {
                    qs: words(e4m3.qs)?,
                    e: words(e4m3.e)?,
                    scales: e4m3.scales,
                })
            }
            _ => Err(refused()),
        }
    }

    /// Whether a head reads a matrix of type `ty`, rows of `k` values, in the file's own low-bit blocks
    /// ([`TargetHead::LowBitInPlace`]).
    #[must_use]
    pub fn reads_low_bit(ty: GgmlType, k: usize) -> bool {
        crate::raw_a16::RawA16Kernels::takes(ty, k)
    }

    /// The matrix's type and place, in the plan's terms.
    #[must_use]
    pub fn base(&self) -> BaseHead {
        let (matrix, place) = match self {
            TargetHead::Q6K(_) => (HeadMatrix::Q6K, HeadPlace::Copy),
            TargetHead::Q6KInPlace(_) => (HeadMatrix::Q6K, HeadPlace::InPlace),
            TargetHead::Q4KInPlace(_) => (HeadMatrix::Q4K, HeadPlace::InPlace),
            TargetHead::Q5KInPlace(_) => (HeadMatrix::Q5K, HeadPlace::InPlace),
            TargetHead::Nvfp4InPlace { .. } => (HeadMatrix::Nvfp4, HeadPlace::InPlace),
            TargetHead::Q8_0(_) => (HeadMatrix::Q8_0, HeadPlace::Copy),
            TargetHead::Q8_0InPlace { .. } => (HeadMatrix::Q8_0, HeadPlace::InPlace),
            TargetHead::Bf16InPlace(_) => (HeadMatrix::Bf16, HeadPlace::InPlace),
            TargetHead::E4m3InPlace { scales, .. } => (
                match scales {
                    E4m3Scales::Mxfp8 => HeadMatrix::Mxfp8,
                    E4m3Scales::Mxfp6 => HeadMatrix::Mxfp6,
                    E4m3Scales::Fp8B128 | E4m3Scales::Fp8Rows => HeadMatrix::Fp8B128,
                },
                HeadPlace::InPlace,
            ),
            TargetHead::LowBitInPlace { .. } => (HeadMatrix::LowBit, HeadPlace::InPlace),
        };
        BaseHead { matrix, place }
    }
}

/// A window on a matrix the target holds on the draft's card: the launches
/// read it as a buffer of the draft's own, and dropping it frees nothing.
pub struct InPlace<T: DeviceCopy = u32> {
    w: ManuallyDrop<DeviceTensor<T>>,
}

impl<T: DeviceCopy> InPlace<T> {
    /// A window on `w`, a matrix the target holds, in `ctx`, the draft's
    /// context on the target's card.
    ///
    /// # Safety
    ///
    /// `w`'s buffer must be a buffer of the card `ctx` runs on and stay
    /// allocated and in place while the draft launches: a captured graph
    /// bakes the address in.
    #[must_use]
    pub unsafe fn new(w: &DeviceTensor<T>, ctx: &Arc<CudaContext>) -> InPlace<T> {
        // SAFETY: the span is `w`'s own `rows × cols` words, and the caller
        // holds them allocated and in place.
        let w = unsafe { DeviceTensor::window(w.buf().cu_deviceptr(), w.rows(), w.cols(), ctx) };
        InPlace { w }
    }
}

impl<T: DeviceCopy> InPlace<T> {
    /// A window on the first `rows` rows of `w`, a matrix the target holds,
    /// in `ctx`: a matrix padded past the rows a head scores. More rows than
    /// `w` holds are refused by name.
    ///
    /// # Safety
    ///
    /// As [`InPlace::new`].
    pub unsafe fn rows(
        w: &DeviceTensor<T>,
        rows: usize,
        ctx: &Arc<CudaContext>,
    ) -> Result<InPlace<T>, GpuError> {
        if rows == 0 || rows > w.rows() {
            return Err(GpuError::shape(
                WHAT,
                format!("a window of {rows} rows on a matrix of {}", w.rows()),
            ));
        }
        // SAFETY: the span is the first `rows × cols` words of `w`, which the
        // caller holds allocated and in place.
        let w = unsafe { DeviceTensor::window(w.buf().cu_deviceptr(), rows, w.cols(), ctx) };
        Ok(InPlace { w })
    }

    /// The window's rows.
    #[must_use]
    pub fn n_rows(&self) -> usize {
        self.w.rows()
    }
}

impl<T: DeviceCopy> Drop for InPlace<T> {
    fn drop(&mut self) {
        // SAFETY: `self.w` is not read again; giving a window back frees no
        // memory.
        DeviceTensor::release(ManuallyDrop::new(unsafe {
            ManuallyDrop::take(&mut self.w)
        }));
    }
}

/// Where the head's projection comes from.
pub enum HeadSource {
    /// The target's output matrix, borrowed (a draft over the target's full
    /// vocabulary).
    Target(TargetHead),
    /// The draft's own projection over its head's rows.
    Own(Q8Rows),
    /// The same in NVFP4: the draft's own, or its narrower copy of the target's matrix.
    Own4(Nv4Rows),
}

/// How a [`DsparkBody`] call reaches the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Submit {
    /// A replay of the graph captured at load for the call's shape, after
    /// [`DraftLayers::replayable`] says the captures hold. An append of more
    /// than [`DraftLayers::APPEND_GROUP`] rows has no graph and runs eager
    /// either way.
    Graph,
    /// Every launch enqueued one by one: the gates' twin of a replay.
    Eager,
}

/// What a queued block's readback holds beside its ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockTail {
    /// Nothing: no probabilities were asked for.
    Ids,
    /// The head's softmax of each id ([`Head::enqueue_p`]).
    Probabilities,
    /// A confidence head's word for each, read on the host ([`Head::tokens_conf`]).
    Confidence,
}

/// The graphs [`DsparkBody::new`] captures.
struct Graphs {
    /// The block pass of `m` rows at `m - 1`: the layers, the head and its
    /// tail.
    block: Vec<Graph>,
    /// The same over each of the head's lists ([`DsparkBody::add_list`]).
    listed: Vec<Vec<Graph>>,
    /// The append of `n` rows at `n - 1`: fc, the hidden norm and the layers'
    /// context append.
    append: Vec<Graph>,
}

/// Where the owner takes a block's embedded rows from, resolved at load.
enum Embed {
    /// The layers embed in [`DraftLayers::stage_block`].
    Layers,
    /// The owner gathers rows of the draft's own table.
    Host(HostEmbed),
}

/// The owner's own device buffers ([`DsparkBody::own_held`]), split as a
/// load's held count splits them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OwnHeld {
    /// Every weight buffer, in bytes: fc's quants and scales, its norm,
    /// then the head's ([`Head::weight_buffers`]).
    pub weights: Vec<u64>,
    /// The working buffers, in all.
    pub working: u64,
}

/// The common draft over a family's layers `L`: fc over the target's tapped
/// rows, the context ring's positions, a block's staging, the head chain and
/// the per-shape graphs.
///
/// One sequence, in this order:
///
/// 1. [`DsparkBody::reset`]: no committed position.
/// 2. [`DsparkBody::append_as`] of the tapped rows in order from position 0,
///    or from `to` after [`DsparkBody::skip`]: a draft that keeps a window
///    needs only the last window's rows of a long prompt.
/// 3. [`DsparkBody::propose_as`] after the token at the committed position.
/// 4. The target's verify pass, then [`DsparkBody::append_as`] of the rows it
///    kept, then step 3 again.
///
/// A rejected proposal leaves nothing behind: only appended rows enter the
/// context. Every call enqueues on the engine stream; an append returns
/// without waiting and a proposal returns once its ids are on the host. A
/// call writes its inputs into a pinned image, copies it to the card in one
/// transfer right before the replay (outside the graph, so the graphs hold
/// kernels only), stages the layers ([`DraftLayers::stage_kv`],
/// [`DraftLayers::stage_block`]) and replays.
pub struct DsparkBody<L: DraftLayers> {
    /// Declared first: dropped before the weights and buffers they name.
    graphs: Graphs,
    layers: L,
    head: Head,
    context: ContextIn,
    embed: Embed,
    shape: DsparkShape,
    positions: Positions,
    /// Floats of one tapped row: `taps.len() * hidden` of the target.
    feat: usize,
    /// The draft's hidden width.
    hidden: usize,
    /// The most rows one append takes.
    capacity: usize,
    /// The rows between fc and the head: an append's normed context rows (a
    /// fused context's mixes), and a block's rows in and out of the layers.
    x: DeviceBuffer<f32>,
    /// fc's output before its norm, one group's rows or a wide append's.
    fc_out: DeviceBuffer<f32>,
    /// The products of an append of more than a group's rows, over a Q8_0 fc
    /// and layers that take one ([`DraftLayers::wide_room`]).
    wide: Option<WideAppend>,
    /// An append's tapped rows, token-major.
    feats: Inbox,
    /// A block's inputs: the id after which it runs at word 0, then under
    /// [`EmbedSource::OwnHost`] its `hidden`-wide embedded rows.
    block_in: Inbox,
    /// The most block rows the head reads: rows `0 ..` the first drafting row
    /// plus the widest proposal the load takes. A block of more rows runs
    /// every row through the layers and the head over these alone.
    head_rows: usize,
    /// The head's lists ([`DsparkBody::add_list`]), and what the next proposals score.
    lists: Vec<DeviceBuffer<u32>>,
    rows: Rows,
}

impl<L: DraftLayers> DsparkBody<L> {
    /// Both counts at least 1: a draft that holds no block or no append has
    /// nothing to capture.
    const COUNTS: () = assert!(
        L::MAX_ROWS >= 1 && L::APPEND_GROUP >= 1,
        "DraftLayers::MAX_ROWS and APPEND_GROUP are at least 1"
    );

    /// The owner over `layers` for a draft of `shape`: its buffers, and one
    /// graph per block row count `1..=L::MAX_ROWS` and per append row count
    /// `1..=L::APPEND_GROUP`. Each shape and weight set a launch could not
    /// read is refused by name. Load-time only.
    ///
    /// The captures run [`DraftLayers::enqueue_block`] and
    /// [`DraftLayers::append_kv`] before any stage call, so the layers launch
    /// from construction.
    pub fn new(
        gpu: &Gpu,
        shape: &DsparkShape,
        layers: L,
        fc: FcWeights,
        head: HeadWeights,
        embed: EmbedSource,
    ) -> Result<DsparkBody<L>, GpuError> {
        let widest = shape.ids_per_block();
        Self::new_proposing(gpu, shape, layers, fc, head, embed, widest)
    }

    /// [`DsparkBody::new`] for proposals of at most `widest` ids (1..= the
    /// block's ids): the head reads the block's rows up to the first drafting
    /// row plus `widest`, its scratch and captures sized by them; the layers
    /// still run every row of a block. A wider proposal is refused by name.
    /// Load-time only.
    #[allow(
        clippy::too_many_arguments,
        reason = "DsparkBody::new's arguments and the widest proposal (rust-quality R8)"
    )]
    pub fn new_proposing(
        gpu: &Gpu,
        shape: &DsparkShape,
        layers: L,
        fc: FcWeights,
        head: HeadWeights,
        embed: EmbedSource,
        widest: usize,
    ) -> Result<DsparkBody<L>, GpuError> {
        let pairs = if layers.reads_bf16() {
            let feat = shape.taps.len() * shape.hidden;
            if feat == 0 || !feat.is_multiple_of(128) {
                return Err(GpuError::shape(
                    WHAT,
                    format!("fc over {feat} tapped values: BF16 rows of a multiple of 128"),
                ));
            }
            let words = L::APPEND_GROUP * feat / 2;
            Some(DeviceBuffer::zeroed(gpu.stream(), words)?)
        } else {
            None
        };
        let context = ContextIn::Fc { w: fc, pairs };
        Self::build(gpu, shape, layers, context, head, embed, widest)
    }

    /// [`DsparkBody::new_proposing`] for a draft whose fc is an NVFP4 matrix
    /// ([`Fc4Weights`]). Load-time only.
    #[allow(
        clippy::too_many_arguments,
        reason = "DsparkBody::new_proposing's arguments (rust-quality R8)"
    )]
    pub fn new_proposing_fc4(
        gpu: &Gpu,
        shape: &DsparkShape,
        layers: L,
        fc: Fc4Weights,
        head: HeadWeights,
        embed: EmbedSource,
        widest: usize,
    ) -> Result<DsparkBody<L>, GpuError> {
        let s = gpu.stream();
        let group = L::APPEND_GROUP.min(w4a16::COLS);
        let (rows, k) = fc.fc.shape();
        let cols = Cols::new(s, k)?;
        let k = W4a16::load(gpu.context(), s, w4a16::part_len(rows, k, group))?;
        let context = ContextIn::Fc4 { w: fc, k, cols };
        Self::build(gpu, shape, layers, context, head, embed, widest)
    }

    /// [`DsparkBody::new`] for a draft of a fused context ([`Context::Fuse`]):
    /// its mixes instead of fc. The head's last mix is its context row, so the
    /// head must take one. Load-time only.
    pub fn fused(
        gpu: &Gpu,
        shape: &DsparkShape,
        layers: L,
        fuse: FuseWeights,
        head: HeadWeights,
        embed: EmbedSource,
    ) -> Result<DsparkBody<L>, GpuError> {
        let Context::Fuse { mixes } = shape.context else {
            return Err(GpuError::shape(
                WHAT,
                format!("fused mixes for a draft of {:?}: it runs fc", shape.context),
            ));
        };
        let k = FuseKernels::load(gpu.context())?;
        let context = ContextIn::Fuse { w: fuse, k, mixes };
        let widest = shape.ids_per_block();
        Self::build(gpu, shape, layers, context, head, embed, widest)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the constructors' arguments and the widest proposal (rust-quality R8)"
    )]
    fn build(
        gpu: &Gpu,
        shape: &DsparkShape,
        layers: L,
        context: ContextIn,
        head: HeadWeights,
        embed: EmbedSource,
        widest: usize,
    ) -> Result<DsparkBody<L>, GpuError> {
        let () = Self::COUNTS;
        let refuse = |detail: String| GpuError::shape(WHAT, detail);
        shape.check().map_err(|e| refuse(e.to_string()))?;
        if let (Context::Fuse { mixes }, ContextIn::Fc { .. } | ContextIn::Fc4 { .. }) =
            (&shape.context, &context)
        {
            return Err(refuse(format!(
                "a context of {mixes} fused mixes of {} tapped rows loaded with fc",
                shape.taps.len()
            )));
        }
        head.check_against(gpu, &shape.head, &shape.vocab)?;
        let block_rows = layers.block_rows().min(L::MAX_ROWS);
        if shape.rows(1) > block_rows {
            return Err(refuse(format!(
                "a block of {} rows for the shortest proposal; the layers hold {block_rows}",
                shape.rows(1)
            )));
        }
        let hidden = layers.hidden();
        let feat = shape.taps.len() * shape.hidden;
        if hidden == 0 || !hidden.is_multiple_of(32) || !feat.is_multiple_of(32) {
            return Err(refuse(format!(
                "rows of {hidden} values from {feat} tapped: both multiples of 32"
            )));
        }
        match &context {
            ContextIn::Fc { w: fc, .. } => {
                let (qs, d) = (&fc.fc.qs, &fc.fc.d);
                if (qs.rows(), qs.cols()) != (hidden, feat / 4)
                    || (d.rows(), d.cols()) != (hidden, feat / 32)
                    || fc.norm.buf().len() != hidden
                {
                    return Err(refuse(format!(
                        "fc of {}x{} words and {}x{} scales, a norm of {} values; {hidden} rows \
                         over {feat} tapped values need {hidden}x{} words, {hidden}x{} scales, \
                         {hidden} gains",
                        qs.rows(),
                        qs.cols(),
                        d.rows(),
                        d.cols(),
                        fc.norm.buf().len(),
                        feat / 4,
                        feat / 32
                    )));
                }
            }
            ContextIn::Fc4 { w, .. } => {
                let (rows, k) = w.fc.shape();
                if (rows, k) != (hidden, feat)
                    || !w.fc.single()
                    || w.norm.buf().len() != hidden
                    || L::APPEND_GROUP > w4a16::COLS
                {
                    return Err(refuse(format!(
                        "an NVFP4 fc of {rows} rows of {k} (one matrix: {}), a norm of {} \
                         values, appends of {} rows; one matrix of {hidden} rows over {feat} \
                         tapped values, {hidden} gains, appends of at most {}",
                        w.fc.single(),
                        w.norm.buf().len(),
                        L::APPEND_GROUP,
                        w4a16::COLS
                    )));
                }
            }
            ContextIn::Fuse { w, mixes, .. } => {
                let taps = shape.taps.len();
                if shape.hidden != hidden
                    || w.mix.len() != mixes * taps
                    || w.gains.len() != mixes * hidden
                {
                    return Err(refuse(format!(
                        "{mixes} mixes of {taps} taps of {} into rows of {hidden}: weights {} \
                         (need {}), gains {} (need {}); a mix is as wide as a tap",
                        shape.hidden,
                        w.mix.len(),
                        mixes * taps,
                        w.gains.len(),
                        mixes * hidden
                    )));
                }
            }
        }
        let embed = match embed {
            EmbedSource::Target => Embed::Layers,
            EmbedSource::OwnHost(table) => {
                let rows = shape.vocab.n_target();
                if table.rows != rows
                    || table.cols != hidden
                    || table.bf16.len() != rows.saturating_mul(hidden)
                {
                    return Err(refuse(format!(
                        "an embedding table of {}x{} ({} values); {rows} ids of {hidden} values \
                         need {}",
                        table.rows,
                        table.cols,
                        table.bf16.len(),
                        rows.saturating_mul(hidden)
                    )));
                }
                Embed::Host(table)
            }
        };
        if !(1..=shape.ids_per_block()).contains(&widest) {
            return Err(refuse(format!(
                "proposals of up to {widest} ids; a block drafts 1..={}",
                shape.ids_per_block()
            )));
        }
        let head_rows = block_rows.min(shape.first_row() + widest);
        let head = Head::new(gpu, head, hidden, head_rows)?;
        if matches!(context, ContextIn::Fuse { .. }) != head.ctx_row().is_some() {
            return Err(refuse(
                "a fused context and a head that takes a context row come together: the head's \
                 row is the last mix"
                    .into(),
            ));
        }
        if head.n_vocab() != shape.vocab.rows() {
            return Err(refuse(format!(
                "a projection of {} rows for a draft vocabulary of {}",
                head.n_vocab(),
                shape.vocab.rows()
            )));
        }
        let wide_rows = match &context {
            ContextIn::Fc { .. } => layers.wide_room(),
            ContextIn::Fc4 { .. } | ContextIn::Fuse { .. } => 0,
        };
        let wide = match wide_rows {
            0 => None,
            rows => Some(WideAppend::new(gpu, rows, (feat, hidden))?),
        };
        let capacity = Self::capacity(shape, wide_rows);
        let [x, fc_out, feats, block_in] =
            Self::working_lens(shape, hidden, matches!(embed, Embed::Host(_)), wide_rows);
        let s = gpu.stream();
        let x = DeviceBuffer::zeroed(s, x)?;
        let fc_out = DeviceBuffer::zeroed(s, fc_out)?;
        let feats = Inbox::new(gpu, feats)?;
        let block_in = Inbox::new(gpu, block_in)?;
        let mut body = DsparkBody {
            graphs: Graphs {
                block: Vec::new(),
                listed: Vec::new(),
                append: Vec::new(),
            },
            layers,
            head,
            context,
            embed,
            shape: shape.clone(),
            positions: Positions::new(shape.window)?,
            feat,
            hidden,
            capacity,
            x,
            fc_out,
            wide,
            feats,
            block_in,
            head_rows,
            lists: Vec::new(),
            rows: Rows::Whole,
        };
        for m in 1..=block_rows {
            let g = gpu.capture(|_| body.enqueue_block(gpu, m, Rows::Whole))?;
            body.counted(&g, body.head.launches_of(m.min(head_rows)))?;
            body.graphs.block.push(g);
        }
        for n in 1..=L::APPEND_GROUP {
            let g = gpu.capture(|_| body.enqueue_append(gpu, n))?;
            body.counted(&g, body.fc_launches(n))?;
            body.graphs.append.push(g);
        }
        Ok(body)
    }

    /// Refuse a capture with fewer nodes than the owner's own launches: the
    /// layers' launches are theirs to count, the owner's are not optional.
    fn counted(&self, g: &Graph, own: usize) -> Result<(), GpuError> {
        if g.node_count() >= own {
            return Ok(());
        }
        Err(GpuError::shape(
            WHAT,
            format!(
                "a capture of {} nodes holds fewer than the owner's {own} launches",
                g.node_count()
            ),
        ))
    }

    /// Enqueue a block of `m` rows: the layers, then over the first
    /// [`DsparkBody::head_rows`] of them the head's norm and projection, and
    /// its tail (the Markov loop or the selector), both over `rows` of the head's
    /// matrix. Capturable.
    fn enqueue_block(&mut self, gpu: &Gpu, m: usize, rows: Rows) -> Result<(), GpuError> {
        self.layers.enqueue_block(gpu, &mut self.x, m)?;
        let h = m.min(self.head_rows);
        let rows = match rows {
            Rows::Whole => HeadRows::Whole,
            Rows::List(i) => self.lists.get(i).map(HeadRows::Listed).ok_or_else(|| {
                GpuError::shape(
                    WHAT,
                    format!("list {i} of {} the head has", self.lists.len()),
                )
            })?,
        };
        self.head.enqueue_logits_of(gpu, &self.x, h, rows)?;
        let first = self.block_in.u32s(0, 1)?;
        self.head.enqueue_tail_of(gpu, h, &first, rows)
    }

    /// Enqueue an append of `n` rows over the staged tapped rows: fc and the
    /// hidden norm a group at a time into `x`, then the layers' append.
    /// Capturable.
    fn enqueue_append(&mut self, gpu: &Gpu, n: usize) -> Result<(), GpuError> {
        let s = gpu.stream();
        let (group, hidden) = (L::APPEND_GROUP, self.hidden);
        match &mut self.context {
            ContextIn::Fc { w: fc, pairs } => {
                for r0 in (0..n).step_by(group) {
                    let rows = group.min(n - r0);
                    let feat = self.feats.f32s(r0 * self.feat, rows * self.feat)?;
                    if let Some(xb) = pairs.as_mut() {
                        let (values, sink) = (rows * self.feat, gpu.unlabelled_sink());
                        let w = (&fc.fc.qs, &fc.fc.d);
                        gpu.elem()
                            .enqueue_to_bf16_pairs(s, &feat, values, sink, xb)?;
                        gpu.q8f32()
                            .enqueue_q8_0_w8a16(s, w, xb, rows, &mut self.fc_out)?;
                    } else {
                        gpu.q8f32().enqueue_q8_0_gemv_mcol(
                            s,
                            Q8_0GemvMcolArgs {
                                qs: &fc.fc.qs,
                                d: &fc.fc.d,
                                x: &feat,
                                m: rows,
                                out: GemvOut::TokenMajor,
                                y: &mut self.fc_out,
                            },
                        )?;
                    }
                    let mut normed =
                        WindowMut::of_mut(&mut self.x, 4 * r0 * hidden, rows * hidden)?;
                    gpu.elem().enqueue_rms_norm(
                        s,
                        &self.fc_out,
                        fc.norm.buf(),
                        fc.eps,
                        hidden,
                        rows,
                        &mut normed,
                    )?;
                }
            }
            ContextIn::Fc4 { w, k, cols } => {
                for r0 in (0..n).step_by(group) {
                    let rows = group.min(n - r0);
                    let feat = self.feats.f32s(r0 * self.feat, rows * self.feat)?;
                    k.enqueue_cols(s, &feat, rows, cols)?;
                    k.enqueue_product(s, &w.fc, cols, rows, Out::One(&mut self.fc_out))?;
                    let mut normed =
                        WindowMut::of_mut(&mut self.x, 4 * r0 * hidden, rows * hidden)?;
                    gpu.elem().enqueue_rms_norm(
                        s,
                        &self.fc_out,
                        w.norm.buf(),
                        w.eps,
                        hidden,
                        rows,
                        &mut normed,
                    )?;
                }
            }
            ContextIn::Fuse { w, k, mixes } => {
                let feats = self.feats.f32s(0, n * self.feat)?;
                let last = self.head.ctx_row_mut().ok_or(GpuError::State {
                    what: WHAT,
                    missing: "the head's context row",
                })?;
                k.enqueue_fuse(
                    s,
                    FuseArgs {
                        feats: &feats,
                        mix: &w.mix,
                        gains: &w.gains,
                        taps: self.shape.taps.len(),
                        hidden,
                        n,
                        mixes: *mixes,
                        group,
                        eps: w.eps,
                        fault: gpu.unlabelled_sink(),
                        x: &mut self.x,
                        last,
                    },
                )?;
            }
        }
        self.layers.append_kv(gpu, &self.x, n)
    }

    /// Enqueue a wide append of `n` rows over the staged tapped rows: fc and
    /// the hidden norm of them all into `x`, then the layers' K and V.
    fn enqueue_append_wide(&mut self, gpu: &Gpu, n: usize) -> Result<(), GpuError> {
        let (ContextIn::Fc { w: fc, .. }, Some(wide)) = (&self.context, self.wide.as_mut()) else {
            return Err(GpuError::State {
                what: WHAT,
                missing: "the wide append's products",
            });
        };
        let feats = self.feats.f32s(0, n * self.feat)?;
        wide.fc(gpu, &fc.fc, (&feats, n), &mut self.fc_out)?;
        gpu.elem().enqueue_rms_norm(
            gpu.stream(),
            &self.fc_out,
            fc.norm.buf(),
            fc.eps,
            self.hidden,
            n,
            &mut self.x,
        )?;
        wide.quantize(gpu, &self.x, n)?;
        self.layers.append_wide(gpu, wide, n)
    }

    /// The rows the next append takes of `rest` a caller still has: a wide
    /// append's, as many as fit to the ring's end, where both pass a group;
    /// else a group's.
    #[must_use]
    pub fn next_append(&self, rest: usize) -> usize {
        append_cut(rest, L::APPEND_GROUP, self.wide_room())
    }

    /// Whether an append may hold more than a group's rows.
    #[must_use]
    pub fn appends_wide(&self) -> bool {
        self.wide.is_some()
    }

    /// The path a prompt's rows take into the layers, as a load's record names
    /// it, and the most rows one append of it holds: `wide`, the tensor cores'
    /// products over many rows ([`DraftLayers::append_wide`]), or `groups`, the
    /// captured append of a group.
    #[must_use]
    pub fn append_path(&self) -> (&'static str, usize) {
        if self.appends_wide() {
            ("wide", self.capacity)
        } else {
            ("groups", L::APPEND_GROUP)
        }
    }

    fn wide_room(&self) -> usize {
        self.wide.as_ref().map_or(0, |_| self.layers.wide_room())
    }

    /// Commit positions before `to` without their rows: a reader that keeps
    /// only a window's rows skips the older ones. A block that would read a
    /// skipped position before appended rows overwrite it is refused by
    /// [`DsparkBody::propose_as`]. Refused for a `to` below the committed
    /// position.
    ///
    /// A skip past appended rows starts the layers' context over at `to`
    /// ([`DsparkBody::reset`], then the skip from 0): those rows stand before
    /// the skipped positions, so a block that reads one also reads a skipped
    /// slot and is refused ([`Positions::check_block`]), and no block they
    /// could serve is lost. The layers so see one run of rows from where
    /// their context starts ([`DraftLayers::stage_kv`]): a server's prompt
    /// call cut at a message mark feeds the rows before the mark, then skips
    /// to the last window of the call's longer rest. Waits for the card when
    /// it starts over. Layers whose context may start anywhere
    /// ([`DraftLayers::starts_anywhere`]) start it at `to`, and a block runs
    /// after the first row there.
    pub fn skip(&mut self, gpu: &Gpu, to: u32) -> Result<(), GpuError> {
        if to > self.positions.committed() && self.positions.committed() > 0 {
            self.reset(gpu)?;
        }
        if self.layers.starts_anywhere() && self.positions.committed() == 0 {
            return self.positions.start(to);
        }
        self.positions.skip(to)
    }

    /// Context rows from tapped target rows (`shape.taps.len() * shape.hidden`
    /// floats each), the first at position `first`, which is the committed
    /// position: the rows [`DsparkBody::next_append`] gives, and never more than
    /// a wide append holds, or than the window on a load without one. Returns the
    /// rows appended. Enqueues on the engine stream and returns without waiting.
    pub fn append_as(&mut self, gpu: &Gpu, first: u32, taps: &[f32]) -> Result<usize, GpuError> {
        self.append_as_with(gpu, first, taps, Submit::Graph)
    }

    /// [`DsparkBody::append_as`], submitted as `submit` says. An append of
    /// more than [`DraftLayers::APPEND_GROUP`] rows has no graph and runs
    /// eager either way.
    pub fn append_as_with(
        &mut self,
        gpu: &Gpu,
        first: u32,
        taps: &[f32],
        submit: Submit,
    ) -> Result<usize, GpuError> {
        if !taps.len().is_multiple_of(self.feat) {
            return Err(GpuError::shape(
                WHAT,
                format!("{} values are not rows of {}", taps.len(), self.feat),
            ));
        }
        self.append_from(gpu, first, taps.len() / self.feat, submit, |s, feats| {
            put_f32(&mut feats.host_mut()?[..taps.len()], taps);
            feats.upload(s, taps.len())
        })
    }

    /// [`DsparkBody::append_as`] of rows that are on this card: the copy waits for the walk that laid them in, on the card.
    pub fn append_card(
        &mut self,
        gpu: &Gpu,
        first: u32,
        taps: CardTaps<'_>,
    ) -> Result<usize, GpuError> {
        let (n, width) = taps.shape();
        if width != self.feat {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "tapped rows of {width} values, the draft reads {}",
                    self.feat
                ),
            ));
        }
        self.append_from(gpu, first, n, Submit::Graph, |s, feats| {
            taps.lay(s, feats.dev_mut())
        })
    }

    /// An append of `n` rows that `fill` puts at the front of the tapped rows' image.
    fn append_from(
        &mut self,
        gpu: &Gpu,
        first: u32,
        n: usize,
        submit: Submit,
        fill: impl FnOnce(&CudaStream, &mut Inbox) -> Result<(), GpuError>,
    ) -> Result<usize, GpuError> {
        // No row of an append may stand in a slot an earlier row of it holds. A
        // wide append's rows end inside the layers' ring, which may be longer
        // than the window; without one the window bounds them.
        let limit = match (&self.wide, self.shape.window) {
            (None, Some(w)) => w.min(self.capacity),
            (Some(_), _) | (None, None) => self.capacity,
        };
        if n == 0 || n > limit {
            return Err(GpuError::shape(
                WHAT,
                format!("{n} tapped rows are not 1..={limit}"),
            ));
        }
        self.positions.check_append(first, n)?;
        let wide = n > L::APPEND_GROUP && self.wide.is_some();
        let graph = match submit {
            Submit::Graph => self.graphs.append.get(n - 1),
            Submit::Eager => None,
        };
        let s = gpu.stream();
        fill(s, &mut self.feats)?;
        self.layers.stage_kv(gpu, first, n)?;
        match graph {
            Some(g) => {
                self.layers.replayable()?;
                g.launch(s)?;
            }
            None if wide => self.enqueue_append_wide(gpu, n)?,
            None => self.enqueue_append(gpu, n)?,
        }
        self.positions.append(first, n)?;
        Ok(n)
    }

    /// One block after `last`, the token at position `pos` (the committed
    /// position): it writes `width` ids in the target's vocabulary to the
    /// front of `out`, and when `p` is not empty each id's probability under
    /// the draft, after the head's tail (a confidence head's word for it where
    /// the file has one the owner reads), to the front of `p`. `width` is in
    /// `1..=shape.ids_per_block()`, and its block rows within
    /// [`DraftLayers::MAX_ROWS`]. An empty `p` asks for no probabilities and
    /// launches nothing for them. Blocks until the ids are on the host.
    /// Returns the ids written.
    pub fn propose_as(
        &mut self,
        gpu: &Gpu,
        pos: u32,
        last: u32,
        width: usize,
        out: &mut [u32],
        p: &mut [f32],
    ) -> Result<usize, GpuError> {
        self.propose_as_under(gpu, pos, last, width, out, p, || Ok(()))
    }

    /// [`DsparkBody::propose_as`] with the caller's host work `under` the
    /// block: called once, when every launch of the block is queued and
    /// before its ids are waited for, so its time runs under the card's. It
    /// finds the draft's context bound and leaves it bound. The block is read
    /// whatever `under` returns; its error is the call's once the ids are
    /// here.
    #[allow(
        clippy::too_many_arguments,
        reason = "the contract's propose_as arguments and the caller's work: 8 with self, where R8 asks a struct past 8"
    )]
    pub fn propose_as_under(
        &mut self,
        gpu: &Gpu,
        pos: u32,
        last: u32,
        width: usize,
        out: &mut [u32],
        p: &mut [f32],
        under: impl FnOnce() -> Result<(), GpuError>,
    ) -> Result<usize, GpuError> {
        let (h, tail) =
            self.launch_block(gpu, (pos, last, width), (out.len(), p.len()), Submit::Graph)?;
        let under = under();
        self.read_block(gpu, (last, width), (h, tail), out, p)?;
        under.map(|()| width)
    }

    /// [`DsparkBody::propose_as`], submitted as `submit` says.
    #[allow(
        clippy::too_many_arguments,
        reason = "the contract's propose_as arguments and the submission: 8 with self, where R8 asks a struct past 8"
    )]
    pub fn propose_as_with(
        &mut self,
        gpu: &Gpu,
        pos: u32,
        last: u32,
        width: usize,
        out: &mut [u32],
        p: &mut [f32],
        submit: Submit,
    ) -> Result<usize, GpuError> {
        let (h, tail) = self.launch_block(gpu, (pos, last, width), (out.len(), p.len()), submit)?;
        self.read_block(gpu, (last, width), (h, tail), out, p)?;
        Ok(width)
    }

    /// The block after `last` at `pos` queued, its `width` ids' head with it,
    /// for a proposal with room for `room` ids and probabilities (0 of the
    /// second asks for none): the head's rows, and what
    /// [`DsparkBody::read_block`] reads of them. Every refusal of
    /// [`DsparkBody::propose_as`] but the ids' own is here, before the first
    /// launch.
    fn launch_block(
        &mut self,
        gpu: &Gpu,
        (pos, last, width): (u32, u32, usize),
        (ids_room, p_room): (usize, usize),
        submit: Submit,
    ) -> Result<(usize, BlockTail), GpuError> {
        self.positions.check_block(pos)?;
        let refuse = |detail: String| GpuError::shape(WHAT, detail);
        if width == 0 || width > self.shape.ids_per_block() {
            return Err(refuse(format!(
                "a proposal of {width} ids; 1..={}",
                self.shape.ids_per_block()
            )));
        }
        let m = self.shape.rows(width);
        let block_rows = self.layers.block_rows().min(L::MAX_ROWS);
        if m > block_rows {
            return Err(refuse(format!(
                "a proposal of {width} ids is a block of {m} rows; the layers hold {block_rows}"
            )));
        }
        // The head reads the rows up to the proposal's last; a block of more rows leaves the rest to the layers.
        let first = self.shape.first_row();
        let h = m.min(self.head_rows);
        if first + width > h {
            return Err(refuse(format!(
                "a proposal of {width} ids from block row {first}; the head reads {h} rows"
            )));
        }
        let asked = p_room > 0;
        if ids_room < width || (asked && p_room < width) {
            return Err(refuse(format!(
                "{ids_room} ids and {p_room} probabilities of room for a proposal of {width}"
            )));
        }
        let n_target = self.shape.vocab.n_target();
        if usize::try_from(last).map_or(true, |l| l >= n_target) {
            return Err(refuse(format!(
                "the token {last} before a block, past the target's {n_target} ids"
            )));
        }
        let graph = match (submit, self.rows) {
            (Submit::Graph, Rows::List(i)) => self.graphs.listed.get(i).and_then(|g| g.get(m - 1)),
            (Submit::Graph, Rows::Whole) => self.graphs.block.get(m - 1),
            (Submit::Eager, _) => None,
        };
        let s = gpu.stream();
        let host = self.block_in.host_mut()?;
        host[0] = last;
        let words = match &self.embed {
            Embed::Layers => 1,
            Embed::Host(table) => {
                let rows = 1 + m * self.hidden;
                put_embedded(&mut host[1..rows], table, last, self.shape.mask_id);
                rows
            }
        };
        self.block_in.upload(s, words)?;
        self.layers
            .stage_block(gpu, last, pos, m, self.positions.ring_rows())?;
        if let Embed::Host(_) = self.embed {
            let rows = self.block_in.f32s(1, m * self.hidden)?;
            let mut x = WindowMut::of_mut(&mut self.x, 0, m * self.hidden)?;
            x.copy_from_device_raw(&rows, s)?;
        }
        match graph {
            Some(g) => {
                self.layers.replayable()?;
                g.launch(s)?;
            }
            None => self.enqueue_block(gpu, m, self.rows)?,
        }
        Ok((
            h,
            match asked {
                true if self.head.conf_on_host() => BlockTail::Confidence,
                true => {
                    self.head.enqueue_p(gpu, h)?;
                    BlockTail::Probabilities
                }
                false => BlockTail::Ids,
            },
        ))
    }

    /// The block [`DsparkBody::launch_block`] queued read back: `width` ids
    /// in the target's vocabulary to the front of `out`, and their
    /// probabilities to the front of `p` where `tail` has them. Blocking.
    fn read_block(
        &self,
        gpu: &Gpu,
        (last, width): (u32, usize),
        (h, tail): (usize, BlockTail),
        out: &mut [u32],
        p: &mut [f32],
    ) -> Result<(), GpuError> {
        let s = gpu.stream();
        let first = self.shape.first_row();
        let (ids, probs) = match tail {
            BlockTail::Confidence => {
                let (ids, probs) = self.head.tokens_conf(s, h, last)?;
                (ids, Some(probs))
            }
            BlockTail::Probabilities => {
                let (ids, probs) = self.head.tokens_p(s, h)?;
                (ids, Some(probs))
            }
            BlockTail::Ids => (self.head.tokens(s, h)?, None),
        };
        // A row 0 that is only the anchor drafts no id: the ids start at the
        // shape's first drafting row.
        for (i, &d) in ids[first..first + width].iter().enumerate() {
            out[i] = self
                .shape
                .vocab
                .target(d)
                .map_err(|e| GpuError::shape(WHAT, e.to_string()))?;
        }
        if let Some(probs) = probs {
            p[..width].copy_from_slice(&probs[first..first + width]);
        }
        Ok(())
    }

    /// The gate's seat: commit `committed` positions as if that many rows
    /// had been appended, with no launch, for a gate that seats the layers'
    /// context from an oracle ([`DsparkBody::layers_mut`]) instead of
    /// appending it. Refused by name unless nothing is committed, and for 0.
    pub fn seat_positions(&mut self, committed: u32) -> Result<(), GpuError> {
        let held = self.positions.committed();
        if held != 0 || committed == 0 {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a seat of {committed} positions after {held} committed; a seat takes a \
                     reset draft and 1.. positions"
                ),
            ));
        }
        let n = usize::try_from(committed)
            .map_err(|_| GpuError::shape(WHAT, format!("a seat of {committed} positions")))?;
        self.positions.append(0, n)
    }

    /// The draft's context where it stands, for a copy [`DsparkBody::go_back`] gives back; `None` where
    /// the layers take none back.
    #[must_use]
    pub fn context<'a>(&'a self, gpu: &'a Gpu) -> Option<DraftContext<'a>> {
        self.layers.context().map(|layers| DraftContext {
            positions: self.positions.clone(),
            layers,
            stream: gpu.stream(),
        })
    }

    /// The draft's context on the host, for [`DsparkBody::go_back`]; `None` where the layers take none
    /// back. On `lane` where it has room for it, the draft's next work held back on the card until it is
    /// read; else waited for here, in `pages`, those of a mark of this draft no longer wanted
    /// ([`DraftMark::into_pages`]).
    pub fn mark(
        &self,
        gpu: &Gpu,
        lane: Option<&SaveLane>,
        pages: Vec<Pages>,
    ) -> Result<Option<DraftMark>, GpuError> {
        self.context(gpu).map(|c| c.mark(lane, pages)).transpose()
    }

    /// Whether the layers can take rows back ([`DraftLayers::cuts`]).
    #[must_use]
    pub fn cuts(&self) -> bool {
        self.layers.cuts()
    }

    /// Whether the draft can take back the positions from `to` on where it stands
    /// ([`DsparkBody::cut`]).
    #[must_use]
    pub fn takes_back(&self, to: u32) -> bool {
        self.layers.cuts() && self.positions.takes_back(to)
    }

    /// Whether a block may run where the draft stands ([`Positions::check_block`]): every row it reads was
    /// appended.
    #[must_use]
    pub fn sees_window(&self) -> bool {
        self.positions
            .check_block(self.positions.committed())
            .is_ok()
    }

    /// The context rows a block reads where the draft stands ([`Positions::ring_rows`]).
    #[must_use]
    pub fn context_rows(&self) -> usize {
        self.positions.ring_rows()
    }

    /// Whether an append of `rows` rows can be taken back to its first row ([`DsparkBody::cut`]).
    #[must_use]
    pub fn runs_ahead(&self, rows: usize) -> bool {
        self.layers.takes_ahead(rows) && rows <= self.capacity && self.positions.runs_ahead()
    }

    /// Take back the positions from `to` on ([`DraftLayers::cut`]). A cut to where the draft stands is
    /// nothing; any other is refused by name where [`DsparkBody::takes_back`] says no.
    pub fn cut(&mut self, to: u32) -> Result<(), GpuError> {
        let n = self.positions.committed().saturating_sub(to) as usize;
        self.positions.cut(to)?;
        if n > 0 {
            self.layers.cut(n)?;
        }
        Ok(())
    }

    /// Put back `mark`'s context and stand at `to`, at or before it. Waits for the card.
    pub fn go_back(&mut self, gpu: &Gpu, mark: &DraftMark, to: u32) -> Result<(), GpuError> {
        self.layers.put(gpu, &mark.layers)?;
        self.positions = mark.positions.clone();
        self.cut(to)
    }

    /// Forget the sequence: no committed position, the layers' context
    /// cleared. Waits for the card.
    pub fn reset(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        self.layers.reset(gpu)?;
        gpu.stream().synchronize()?;
        self.positions.reset();
        Ok(())
    }

    /// Positions committed so far.
    #[must_use]
    pub fn committed(&self) -> u32 {
        self.positions.committed()
    }

    /// The most rows one append takes: the wide append's `wide`, where the
    /// load has one (its layers refuse more); else the window in whole
    /// groups, or one group for a draft with no window or a fused context
    /// (its mixes stand in blocks of one group).
    fn capacity(shape: &DsparkShape, wide: usize) -> usize {
        let group = L::APPEND_GROUP;
        if wide > 0 {
            return wide;
        }
        if let Context::Fuse { .. } = shape.context {
            return group;
        }
        shape.window.map_or(group, |w| w.div_ceil(group) * group)
    }

    /// The lengths of the owner's working buffers for a draft of `shape`
    /// over rows of `hidden` values, `host` when it embeds the block's rows
    /// on the host and `wide` the rows of its wide append (0 for none), as
    /// [`DsparkBody::new`] allocates them: `x`, `fc_out`, the tapped rows'
    /// inbox and the block's, each of 4-byte elements.
    fn working_lens(shape: &DsparkShape, hidden: usize, host: bool, wide: usize) -> [usize; 4] {
        let capacity = Self::capacity(shape, wide);
        let feat = shape.taps.len() * shape.hidden;
        let block_words = 1 + if host { L::MAX_ROWS * hidden } else { 0 };
        let (x_rows, fc_out) = match shape.context {
            Context::Fc => (
                capacity.max(L::MAX_ROWS),
                L::APPEND_GROUP.max(wide) * hidden,
            ),
            Context::Fuse { mixes } => ((mixes * L::APPEND_GROUP).max(L::MAX_ROWS), 1),
        };
        [x_rows * hidden, fc_out, capacity * feat, block_words]
    }

    /// Card bytes of the owner's working buffers for a draft of `shape` over
    /// rows of `hidden` values, `host` when it embeds the block's rows on the
    /// host and `wide` the rows of its wide append
    /// ([`DraftLayers::wide_room`] of the load, 0 for none), before any load:
    /// [`OwnHeld::working`] less the head's scratch and, for layers that read
    /// BF16 rows, less the tapped rows' pairs beside the fc (`APPEND_GROUP`
    /// rows of `taps * hidden` values, 2 B each).
    #[must_use]
    pub fn working_bytes(shape: &DsparkShape, hidden: usize, host: bool, wide: usize) -> u64 {
        let words: usize = Self::working_lens(shape, hidden, host, wide).iter().sum();
        let feat = shape.taps.len() * shape.hidden;
        words as u64 * 4 + WideAppend::bytes_at(wide, (feat, hidden))
    }

    /// Card bytes the draft holds at `ctx` positions: the layers', and the
    /// owner's weights and buffers. Captured graphs are not counted.
    #[must_use]
    pub fn card_bytes(&self, ctx: usize) -> u64 {
        let own = self.own_held();
        self.layers.card_bytes(ctx) + own.weights.iter().sum::<u64>() + own.working
    }

    /// The owner's own device buffers, counted from the buffers themselves
    /// where they live: fc and the head's weights, the row buffers, the
    /// inboxes' card sides and the head's scratch. The layers' are theirs.
    #[must_use]
    pub fn own_held(&self) -> OwnHeld {
        let mut weights = match &self.context {
            ContextIn::Fc { w: fc, .. } => vec![
                fc.fc.qs.buf().num_bytes() as u64,
                fc.fc.d.buf().num_bytes() as u64,
                fc.norm.buf().num_bytes() as u64,
            ],
            ContextIn::Fc4 { w, .. } => {
                let [codes, scales] = w.fc.buffers();
                vec![codes, scales, w.norm.buf().num_bytes() as u64]
            }
            ContextIn::Fuse { w, .. } => {
                vec![w.mix.num_bytes() as u64, w.gains.num_bytes() as u64]
            }
        };
        weights.extend(self.head.weight_buffers());
        let fc_rows = match &self.context {
            ContextIn::Fc4 { k, cols, .. } => k.bytes() + cols.buf.num_bytes() as u64,
            ContextIn::Fc { pairs: Some(p), .. } => p.num_bytes() as u64,
            ContextIn::Fc { pairs: None, .. } | ContextIn::Fuse { .. } => 0,
        };
        let working = (self.x.num_bytes()
            + self.fc_out.num_bytes()
            + self.feats.device_bytes()
            + self.block_in.device_bytes()) as u64
            + self.head.scratch_bytes()
            + self.wide.as_ref().map_or(0, WideAppend::bytes)
            + fc_rows;
        OwnHeld { weights, working }
    }

    /// The layers.
    #[must_use]
    pub fn layers(&self) -> &L {
        &self.layers
    }

    /// The layers, writable: the gates' way to seat an oracle's rows. The
    /// graphs read the layers' buffers in place, so a replay sees what is
    /// seated.
    pub fn layers_mut(&mut self) -> &mut L {
        &mut self.layers
    }

    /// The head, for the gates' readouts.
    #[must_use]
    pub fn head(&self) -> &Head {
        &self.head
    }

    /// The rows the head reads of a block ([`DsparkBody::head`]'s columns):
    /// the first drafting row's and the widest proposal's.
    #[must_use]
    pub fn head_rows(&self) -> usize {
        self.head_rows
    }

    /// The head, writable: the gates' way to run its launches over rows of
    /// their own.
    pub fn head_mut(&mut self) -> &mut Head {
        &mut self.head
    }

    /// The `m` rows the layers left in the owner's `x`, before the head's
    /// norm, token-major. Blocking; gate use.
    pub fn block_rows_to_host(&self, stream: &CudaStream, m: usize) -> Result<Vec<f32>, GpuError> {
        if !(1..=L::MAX_ROWS).contains(&m) {
            return Err(GpuError::shape(
                WHAT,
                format!("a readout of {m} rows; the layers hold 1..={}", L::MAX_ROWS),
            ));
        }
        Ok(self.x.to_host_vec(stream)?[..m * self.hidden].to_vec())
    }

    /// Whether the head can score a list of its rows ([`DsparkBody::add_list`]): a selector over the target's ids whose matrix
    /// is read through a map. A list with no map could not take up the ids the context brings and the list lacks.
    #[must_use]
    pub fn takes_lists(&self) -> bool {
        matches!(self.shape.vocab, DraftVocab::Full { .. })
            && matches!(self.shape.head, HeadKind::Selector { .. })
            && self.head.mapped()
    }

    /// Give the head the list `ids` beside its whole vocabulary, one more [`Rows::List`], and capture the block graphs over
    /// it. Load-time only.
    pub fn add_list(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<(), GpuError> {
        let refuse = |detail: String| Err(GpuError::shape(WHAT, detail));
        if let Some(&id) = ids.iter().find(|&&id| id as usize >= self.head.n_vocab()) {
            return refuse(format!("a list names id {id} of {}", self.head.n_vocab()));
        }
        if !self.takes_lists() {
            return refuse("a list on a head that scores its whole vocabulary".into());
        }
        self.lists.push(DeviceBuffer::from_host(gpu.stream(), ids)?);
        let at = Rows::List(self.lists.len() - 1);
        let mut graphs = Vec::with_capacity(self.graphs.block.len());
        for m in 1..=self.graphs.block.len() {
            let g = gpu.capture(|_| self.enqueue_block(gpu, m, at))?;
            self.counted(&g, self.head.listed_launches(m.min(self.head_rows)))?;
            graphs.push(g);
        }
        self.graphs.listed.push(graphs);
        Ok(())
    }

    /// The ids of the rows the last proposal's head scored, in their order: row `v` of [`Head::logits`] is the `v`-th's.
    /// Blocking; gate use.
    pub fn scored_ids(&self, gpu: &Gpu) -> Result<Vec<u32>, GpuError> {
        match self.rows {
            Rows::Whole => Ok((0..self.head.n_vocab() as u32).collect()),
            Rows::List(i) => match self.lists.get(i) {
                Some(map) => Ok(map.to_host_vec(gpu.stream())?),
                None => Err(GpuError::shape(
                    WHAT,
                    format!("list {i} of {}", self.lists.len()),
                )),
            },
        }
    }

    /// Row `w.row` of list `w.list` names `w.id` from the next pass on.
    pub fn write_list(&mut self, gpu: &Gpu, w: Write) -> Result<(), GpuError> {
        match self.lists.get_mut(w.list) {
            Some(map) if (w.id as usize) < self.head.n_vocab() => {
                fill_u32_async(gpu.stream(), map, (w.row, 1), w.id)
            }
            _ => Err(GpuError::shape(
                WHAT,
                format!("{w:?}, on no list or past the vocabulary"),
            )),
        }
    }

    /// The rows the next proposals' head scores: the whole vocabulary at load.
    pub fn set_rows(&mut self, rows: Rows) {
        self.rows = rows;
    }

    /// The captured block pass of `m` rows.
    #[must_use]
    pub fn graph_block(&self, m: usize) -> Option<&Graph> {
        m.checked_sub(1).and_then(|i| self.graphs.block.get(i))
    }

    /// The captured append of `n` rows.
    #[must_use]
    pub fn graph_append(&self, n: usize) -> Option<&Graph> {
        n.checked_sub(1).and_then(|i| self.graphs.append.get(i))
    }

    /// Launches of the head over a block of `m` rows: the norm, the
    /// quantizer and the projection, then its tail's ([`Head::launches_of`]).
    #[must_use]
    pub fn head_launches(&self, m: usize) -> usize {
        self.head.launches_of(m.min(self.head_rows))
    }

    /// Launches of the owner's part of an append of `n` rows: fc (and its
    /// rows' rounding, where it reads BF16) and the hidden norm for each group
    /// of rows, or the one fuse launch.
    #[must_use]
    pub fn fc_launches(&self, n: usize) -> usize {
        match &self.context {
            ContextIn::Fc { pairs, .. } => {
                (2 + usize::from(pairs.is_some())) * n.div_ceil(L::APPEND_GROUP)
            }
            ContextIn::Fc4 { w, .. } => {
                let (rows, k) = w.fc.shape();
                let sum = usize::from(w4a16::plan(rows, k).0 > 1);
                (3 + sum) * n.div_ceil(L::APPEND_GROUP)
            }
            ContextIn::Fuse { .. } => 1,
        }
    }
}

/// A block's `m` embedded rows as f32 bits into `host` (`m · cols` words):
/// row 0 is the table's row of `last`, the others the mask token's. bf16
/// widens to f32 exactly, as `bits << 16`.
fn put_embedded(host: &mut [u32], table: &HostEmbed, last: u32, mask: u32) {
    let cols = table.cols;
    let row = |id: u32| {
        let at = id as usize * cols;
        &table.bf16[at..at + cols]
    };
    for (i, out) in host.chunks_exact_mut(cols).enumerate() {
        let src = row(if i == 0 { last } else { mask });
        for (w, &b) in out.iter_mut().zip(src) {
            *w = u32::from(b) << 16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::hold::Hold;
    use crate::checkpoint::saved::SaveLane;

    const STOOD: [u16; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

    fn context<'a>(plane: &'a DeviceBuffer<u16>, stream: &'a CudaStream) -> DraftContext<'a> {
        DraftContext {
            positions: Positions::new(None).expect("positions"),
            layers: LayersContext {
                base: Some(0),
                count: 1,
                planes: vec![plane],
            },
            stream,
        }
    }

    /// The context copied beside a sequence's rows, in a save given the
    /// sequence's stream alone: as it is saved on `lane`, or waited for.
    fn saved(context: DraftContext<'_>, engine: &CudaStream, lane: Option<&SaveLane>) -> DraftMark {
        let mut sheet = Sheet::default();
        let places = context.lay(&mut sheet).expect("places");
        let mut planes = match lane {
            Some(lane) => {
                let sent = sheet.send(lane, engine, Some(1)).expect("a copy");
                sent.expect("room for the plane").0
            }
            None => sheet.take(engine, Vec::new()).expect("a copy"),
        };
        places.mark(&mut planes).expect("the mark")
    }

    /// A draft writes its context on a stream of its own, which a save beside
    /// the sequence is not given: what the draft is given after the save waits
    /// until the copy has read the context. With the lane shut, the plane is
    /// zeroed on the draft's stream right after the save, and the mark still
    /// holds what stood. Mutants, each giving zeros: the writers not held back
    /// (`Sheet::send` without its `hold_back`), the draft's stream not named
    /// (`DraftContext::lay` without its `written_on`).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_saved_context_is_read_before_the_drafts_next_write() {
        let (ctx, engine) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let draft = ctx.new_stream().expect("the draft's stream");
        let mut plane = DeviceBuffer::from_host(&draft, &STOOD).expect("a plane");
        let lane = SaveLane::new(&ctx, 2 << 20).expect("a lane");
        draft.synchronize().expect("the plane is in");
        let hold = Hold::on(lane.stream()).expect("a held lane");
        let mark = saved(context(&plane, &draft), &engine, Some(&lane));
        plane.zero_raw(&draft).expect("the draft's next write");
        // Time for a write nothing holds back to reach the card.
        std::thread::sleep(std::time::Duration::from_millis(50));
        hold.open();
        let held = mark.layers.planes[0].values().expect("a landed copy");
        assert_eq!(held, STOOD, "the copy read the draft's later write");
        draft.synchronize().expect("the next write ran");
    }

    /// The context is copied as the draft's stream leaves it, whichever way the
    /// save is made: with that stream shut before a write of the plane, a save
    /// on the lane and one the caller waits for both read the written values.
    /// Mutants, each giving the values before the write: `SaveLane::run` after
    /// the engine's stream alone (`Sheet::send`), `Sheet::take` without its
    /// wait for the writers.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_saved_context_follows_the_drafts_pending_writes() {
        use std::time::Duration;
        let (ctx, engine) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let draft = ctx.new_stream().expect("the draft's stream");
        let lane = SaveLane::new(&ctx, 2 << 20).expect("a lane");
        for lane in [Some(&lane), None] {
            let mut plane = DeviceBuffer::from_host(&draft, &STOOD).expect("a plane");
            draft.synchronize().expect("the plane is in");
            let hold = Hold::on(&draft).expect("the draft's stream shut");
            plane.zero_raw(&draft).expect("a pending write");
            let mark = std::thread::scope(|scope| {
                scope.spawn(|| {
                    std::thread::sleep(Duration::from_millis(200));
                    hold.open();
                });
                saved(context(&plane, &draft), &engine, lane)
            });
            let held = mark.layers.planes[0].values().expect("a landed copy");
            assert_eq!(held, [0; 8], "on a lane: {}", lane.is_some());
        }
    }
}
