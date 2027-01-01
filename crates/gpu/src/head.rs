//! The GPU output head: `result_norm → lm_head → argmax` as one capturable
//! sequence over resident scratch (docs/gpu-design.md decisions 4 and 6). No
//! kernels of its own: after `rms_norm`, a K-quant head uses the shared
//! q8_1 quantizer and its format's gemv, then the spread argmax
//! ([`crate::argmax_spread`]); a Q5_K, IQ3_S or IQ4_XS head is the down `_sel` over
//! the matrix as one expert, whose token-major logits are copied into the argmax's
//! layout past one row; an NVFP4 head
//! the site's launch for its width ([`site::reads_at`]: `site::kgemv` on the
//! q8_1 rows, `site::nvfp4_sel32_gemv` on the 32-value rows), its token-major
//! logits copied into the argmax's layout past one row, then the same argmax.
//! Q8_0, BF16 and E4M3 heads read f32 activations through the shared gemvs.
//! The quantized path refuses non-finite inputs; the f32-activation path
//! refuses non-finite logits in the argmax, whose last block to finish copies
//! the word, so the readback carries every row's raise.
//!
//! A head carries `m` rows (1..=16), fixed at construction: the decode step
//! samples one position (`m = 1`), a k-token step every row. Past the eight
//! rows its gemv takes, a head that no arm reads the matrix once for runs the
//! gemv over eight rows at a time ([`Head::enqueue_in_turns`]). Each row's
//! normed vector, logits and token are bit for bit that row's `m = 1` head —
//! the norm and quantizer work per row, the Q6_K gemv keeps each column's
//! own accumulation order, and the argmax walks each row alone. The input
//! buffer is exposed mutable so the assembly round can have the last block's
//! residual store write straight into it, and `set_input` is the gate's way
//! in.
//!
//! A head's [`HeadNorm`] is its body's choice, never a guess from the file:
//! [`HeadNorm::Rms`] normalizes by `output_norm.weight` first,
//! [`HeadNorm::Mixed`] projects its input as it stands — a body whose own
//! last launch is the final norm (a hyper-connection head's mix) writes the
//! normed rows into the input. Its file carries no `output_norm`: the plan
//! refuses a qwen4exp file that does by name (the tensor has no role there,
//! `model::arch::qwen35moe::roles`), and a Mixed head reads none.
//!
//! The argmax also carries the card's fault (crate::fault) out: the readback
//! buffer holds the `m` tokens, then the first-layer word and that layer's
//! site mask, one copy, and a raised word turns the readback into
//! [`GpuError::Fault`] instead of a token.
//!
//! A plan that carries no head on a card leaves `output_norm.weight` and
//! `output.weight` on the host, read in place from the file
//! ([`HostHead`], [`Head::host`]): the head is one row and the chain's last
//! launch writes its input as for a card head, the head enqueues nothing, and
//! the readback ([`Head::token`], [`Head::logits_to_host`]) waits for the
//! stream, refuses a raised fault, copies the row to the host and runs the
//! final norm, the projection, the head's logit epilogue and the argmax there,
//! over the host's workers. The epilogue is the [`LogitMap`] the last launch
//! named ([`Head::enqueue_mapped`]); a device closure
//! ([`Head::enqueue_with_epilogue`]) has no card logits to run on and is
//! refused by name. The card holds no readback words of such a head, so a
//! chain that reads them on the card ([`Head::copy_tokens`]) is refused by
//! name.

use crate::Gpu;
use crate::GpuError;
use crate::argmax_spread::ArgmaxSpread;
use crate::cols4::{self, Q8Cols};
use crate::fault::{Fault, FaultSink, LAYER_HEAD};
use crate::head_rows::HeadRows;
use crate::mxfp4::{Nvfp4Kernels, W4A16_COLS};
use crate::q5::Q8Blocks32;
use crate::q8f32::{
    Bf16GemvIdsArgs, Bf16GemvMcolArgs, E4m3GemvArgs, E4m3Weight, GemvOut, Mxfp8GemvIdsArgs,
    Q8_0GemvIdsArgs, Q8_0GemvMcolArgs,
};
use crate::quant_sel::QuantSelKernels;
use crate::raw_a16::{A16_COLS, A16Order, RawA16Kernels};
use crate::site::{self, Form, KGemvKernels, SiteTy};
use crate::tensor::{DeviceTensor, Q8Act, Window, WindowMut};
use crate::token_major::TokenMajor;
use crate::weights::{DevWeight, HEAD_TENSOR, Weights};
use cuda_core::{CudaEvent, CudaStream, DeviceBuffer, PinnedHostBuffer};
use gguf::{GgmlType, Split, TensorInfo};
use model::Tensor2;
use model::arch::names::output_norm;
use model::ops::{f32_tensor, matmul_q, matmul_q_into, rms_norm, rms_norm_into};
use model::placement::heads::{self, HEAD_GEMV_ROWS, HeadForm, HeadLayout, MAX_HEAD_ROWS};
use model::placement::kernels::{self, HeadEntry};
use model::placement::parts::Parts;
use std::sync::{Arc, Mutex, PoisonError};

// A served head's one launch takes every row a head carries.
const _: () = assert!(MAX_HEAD_ROWS <= W4A16_COLS && MAX_HEAD_ROWS <= A16_COLS);

/// The lm_head weight (`output.weight`) in a format a gemv here reads: a
/// K-quant's or an i-quant's words over q8_1 rows, NVFP4's planes over q8_1 or 32-value rows,
/// E4M3 or Q8_0 planes, or BF16's words over the f32 rows.
enum OutW<'a> {
    Q6K(&'a DeviceTensor<u32>),
    Q4K(&'a DeviceTensor<u32>),
    Q3K(&'a DeviceTensor<u32>),
    /// Q5_K, IQ3_S or IQ4_XS: the down `_sel` over the matrix as one expert
    /// ([`QuantSelKernels::enqueue_gemv_one_expert`]).
    OneExpert {
        ty: GgmlType,
        w: &'a DeviceTensor<u32>,
    },
    Q8_0 {
        qs: &'a DeviceTensor<u32>,
        d: &'a DeviceTensor<u16>,
    },
    Bf16(&'a DeviceTensor<u32>),
    E4m3(E4m3Weight<'a>),
    /// NVFP4's planes and the tensor's scale, read as the site's launch for `form` reads them
    /// ([`site::reads_at`] at the head's width); `rows` is the vocabulary.
    Nvfp4 {
        rows: usize,
        form: Form,
    },
}

impl OutW<'_> {
    /// Its rows: the vocabulary.
    fn rows(&self) -> usize {
        match self {
            OutW::Q6K(w)
            | OutW::Q4K(w)
            | OutW::Q3K(w)
            | OutW::OneExpert { w, .. }
            | OutW::Bf16(w) => w.rows(),
            OutW::Q8_0 { d, .. } => d.rows(),
            OutW::E4m3(w) => w.qs.rows(),
            OutW::Nvfp4 { rows, .. } => *rows,
        }
    }

    /// The file type the plan's head forms read it by ([`HeadForm::of_type`]).
    fn ty(&self) -> GgmlType {
        match self {
            OutW::Q6K(_) => GgmlType::Q6_K,
            OutW::Q4K(_) => GgmlType::Q4_K,
            OutW::Q3K(_) => GgmlType::Q3_K,
            OutW::OneExpert { ty, .. } => *ty,
            OutW::Q8_0 { .. } => GgmlType::Q8_0,
            OutW::Bf16(_) => GgmlType::BF16,
            OutW::E4m3(w) => w.scales.ggml(),
            OutW::Nvfp4 { .. } => GgmlType::NVFP4,
        }
    }

    /// Whether its gemv reads f32 rows: the head then holds
    /// no q8_1 form and its argmax refuses a non-finite logit.
    fn reads_f32(&self) -> bool {
        matches!(self, OutW::Q8_0 { .. } | OutW::Bf16(_) | OutW::E4m3(_))
    }

    /// Whether its gemv reads the q8_1 rows the head quantizes its normed rows into: a K-quant or
    /// i-quant head, and an NVFP4 one at a width of whole super-blocks (an NVFP4 head of another width
    /// quantizes into the 32-value rows).
    fn reads_q8_1(&self) -> bool {
        match self {
            OutW::Nvfp4 { form, .. } => *form == Form::Q8x128,
            other => !other.reads_f32(),
        }
    }

    /// Whether its gemv writes token-major columns that a copy interleaves
    /// into the argmax's layout past one row: the one-expert `_sel` gemvs and NVFP4's.
    fn copies_rows(&self) -> bool {
        matches!(self, OutW::OneExpert { .. } | OutW::Nvfp4 { .. })
    }

    /// Whether its gemv writes row-major columns alone, which a head past [`HEAD_GEMV_ROWS`] rows
    /// copies token-major launch by launch: the K-quants' plain gemvs.
    fn row_major_alone(&self) -> bool {
        matches!(self, OutW::Q6K(_) | OutW::Q4K(_) | OutW::Q3K(_))
    }
}

/// The head's q8_1 form, refused by name on a head that holds none (its
/// projection reads the f32 rows).
fn held(act: &mut Option<Q8Act>) -> Result<&mut Q8Act, GpuError> {
    act.as_mut().ok_or_else(|| {
        GpuError::state("Head::enqueue", "a q8_1 form (a K-quant lm_head holds one)")
    })
}

/// The lm_head weight (`output.weight`) and its row width. The type is
/// checked, not assumed — a file whose lm_head is another format needs a
/// different gemv, and a silent plane reuse would misread its bytes: a word
/// plane runs by the kernel table's head entry for its type (`kernels::head`).
fn head_out_w(w: &Weights) -> Result<(OutW<'_>, usize), GpuError> {
    match w.get(HEAD_TENSOR) {
        Some(DevWeight::KQuant { ty, w, k }) => match kernels::head(*ty) {
            Some(HeadEntry::Q6k) => Ok((OutW::Q6K(w), *k)),
            Some(HeadEntry::Q4k) => Ok((OutW::Q4K(w), *k)),
            Some(HeadEntry::Q3k) => Ok((OutW::Q3K(w), *k)),
            Some(HeadEntry::Q5k | HeadEntry::Iq3s | HeadEntry::Iq4xs) => {
                Ok((OutW::OneExpert { ty: *ty, w }, *k))
            }
            Some(HeadEntry::Q8_0 | HeadEntry::Bf16 | HeadEntry::Nvfp4) | None => {
                Err(GpuError::shape(
                    "head_out_w",
                    format!(
                        "{HEAD_TENSOR} is {ty} words, which no head entry reads (kernels::head)"
                    ),
                ))
            }
        },
        Some(DevWeight::Q8_0 { qs, d, k }) => Ok((OutW::Q8_0 { qs, d }, *k)),
        Some(DevWeight::Bf16 { w, k }) => Ok((OutW::Bf16(w), *k)),
        Some(
            DevWeight::Mxfp8 { k, .. } | DevWeight::Mxfp6 { k, .. } | DevWeight::Fp8B128 { k, .. },
        ) => Ok((OutW::E4m3(w.e4m3("head_out_w", HEAD_TENSOR)?), *k)),
        Some(DevWeight::Nvfp4 { qs, k, .. }) => {
            let form = site::reads_at(SiteTy::Nvfp4, *k);
            Ok((
                OutW::Nvfp4 {
                    rows: qs.rows(),
                    form,
                },
                *k,
            ))
        }
        Some(_) => Err(GpuError::tensor(
            "head_out_w",
            HEAD_TENSOR,
            "K-quant or i-quant words, NVFP4, Q8_0 or E4M3 planes, or BF16 words",
        )),
        None => Err(GpuError::tensor(
            "head_out_w",
            HEAD_TENSOR,
            "resident — load Weights with globals",
        )),
    }
}

/// The Q6_K lm_head's word plane, for a chain that folds the projection
/// into its own launch ([`Head::enqueue_with_tail`]); another format is
/// refused by name.
fn head_q6k_w(w: &Weights) -> Result<&DeviceTensor<u32>, GpuError> {
    match head_out_w(w)?.0 {
        OutW::Q6K(w) => Ok(w),
        OutW::Q4K(_)
        | OutW::Q3K(_)
        | OutW::OneExpert { .. }
        | OutW::Q8_0 { .. }
        | OutW::Bf16(_)
        | OutW::E4m3(_)
        | OutW::Nvfp4 { .. } => Err(GpuError::tensor(
            "head_q6k_w",
            HEAD_TENSOR,
            "a Q6_K word plane: the tail this chain hands the head reads Q6_K rows",
        )),
    }
}

/// What stands between a head's input and its projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadNorm {
    /// The final RMS norm by `output_norm.weight`, then the projection.
    Rms,
    /// None: the input is the normed rows, which the body's own last launch
    /// wrote (a hyper-connection head's mix).
    Mixed,
}

/// A head's final norm with what it writes: the normed rows under
/// [`HeadNorm::Rms`], nothing under [`HeadNorm::Mixed`].
enum Final {
    Rms { normed: DeviceBuffer<f32> },
    Mixed,
}

/// Refuse the fault pair at the end of a head readback. The seeded (0, 0)
/// pair names a readback no argmax ever wrote — no `FaultSite` code is 0,
/// and a raise always ORs its bit into the mask, so no launch can store it —
/// and is a state error, not a fault; every other pair is
/// [`Fault::from_words`]'s answer, a raised pair [`GpuError::Fault`].
fn refuse_readback_fault(word: u32, sites: u32) -> Result<(), GpuError> {
    if word == 0 && sites == 0 {
        return Err(GpuError::state(
            "Head::tokens",
            "the head's readback was never written: no argmax launched for this row",
        ));
    }
    if let Some(fault) = Fault::from_words(word, sites) {
        return Err(GpuError::fault("Head::tokens", fault));
    }
    Ok(())
}

/// The first row's token of a readback of `what`.
fn first_token(what: &'static str, tokens: &[u32]) -> Result<u32, GpuError> {
    let first = tokens.first().copied();
    first.ok_or_else(|| GpuError::state(what, "the readback holds no tokens"))
}

/// Enqueue the final norm `fin` names over `m` rows of `hidden` in `x`, its
/// gain the tensor `gain.1` of the weights `gain.0`, and return the rows the
/// projection reads: its normed rows, or `x` itself.
fn norm_rows<'a>(
    gpu: &Gpu,
    gain: (&Weights, &str),
    fin: &'a mut Final,
    (eps, hidden, m): (f32, usize, usize),
    x: &'a DeviceBuffer<f32>,
) -> Result<&'a DeviceBuffer<f32>, GpuError> {
    match fin {
        Final::Rms { normed } => {
            let g = crate::model::f32_gain(gain.0, gain.1)?;
            gpu.elem()
                .enqueue_rms_norm(gpu.stream(), x, g, eps, hidden, m, normed)?;
            Ok(normed)
        }
        Final::Mixed => Ok(x),
    }
}

/// The launches [`Head::enqueue`] records past the final norm, by the type of
/// the `output.weight` it projects: the q8_1 quantization of a K-quant
/// projection's input rows, the projection, a one-expert projection's token-major
/// copy past one row, and the argmax. A body whose captured walk holds a head
/// counts it through [`HeadLaunches::at`], so the count follows the kernels
/// the head launches and not a copy of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadLaunches {
    quantizes: bool,
    copies_rows: bool,
    row_major_alone: bool,
}

impl HeadLaunches {
    /// The launches of the head over `out`'s `output.weight`.
    ///
    /// # Errors
    /// A weight no head entry reads, or none resident (as [`Head::with_gain`]).
    pub fn of(out: &Weights) -> Result<HeadLaunches, GpuError> {
        let (w, _) = head_out_w(out)?;
        Ok(HeadLaunches {
            quantizes: !w.reads_f32(),
            copies_rows: w.copies_rows(),
            row_major_alone: w.row_major_alone(),
        })
    }

    /// The launches of a head of `m` rows past its final norm, its served arm off.
    #[must_use]
    pub fn at(self, m: usize) -> usize {
        let gemv = usize::from(self.quantizes) + 1;
        if m > HEAD_GEMV_ROWS {
            let turn = gemv + usize::from(self.row_major_alone);
            return m.div_ceil(HEAD_GEMV_ROWS) * turn + 1 + 1;
        }
        gemv + usize::from(self.copies_rows && m > 1) + 1
    }
}

/// A logit epilogue that is a function of the logits alone: each logit times `scale` when one is
/// set, then `cap · tanh(x / cap)`. One type holds both runs of the rule. A card head launches the
/// `scale_rows` and `softcap_rows` kernels over its `n_vocab · m` logits between the projection and
/// the argmax ([`Head::enqueue_mapped`]), and a host head applies [`LogitMap::apply_host`] to the
/// logits it projects, so the argmax and the sampling read the mapped logits on either. The host's
/// `tanh` is the standard library's, which differs from the device's by ulps. A scale or cap that is
/// not finite and nonzero is refused by name when the map is made: the kernels refuse it too, and
/// it would read every logit as ±inf or NaN.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogitMap {
    scale: Option<f32>,
    cap: f32,
}

impl LogitMap {
    /// The softcap `cap · tanh(x / cap)` alone.
    ///
    /// # Errors
    /// A `cap` that is not finite and nonzero.
    pub fn softcap(cap: f32) -> Result<LogitMap, GpuError> {
        LogitMap::new(None, cap)
    }

    /// Each logit times `scale` (the model's output multiplier), then the softcap at `cap`.
    ///
    /// # Errors
    /// A `scale` or `cap` that is not finite and nonzero.
    pub fn scaled_softcap(scale: f32, cap: f32) -> Result<LogitMap, GpuError> {
        LogitMap::new(Some(scale), cap)
    }

    fn new(scale: Option<f32>, cap: f32) -> Result<LogitMap, GpuError> {
        for (name, v) in scale
            .map(|s| ("scale", s))
            .into_iter()
            .chain([("softcap", cap)])
        {
            if !v.is_finite() || v == 0.0 {
                return Err(GpuError::shape(
                    "LogitMap",
                    format!("the {name} {v} must be finite and nonzero"),
                ));
            }
        }
        Ok(LogitMap { scale, cap })
    }

    /// The map over the first `n` values of the card's `logits`, in place: the scale's launch, then
    /// the softcap's. Asynchronous, allocation-free, capturable.
    fn enqueue(&self, gpu: &Gpu, logits: &mut DeviceBuffer<f32>, n: usize) -> Result<(), GpuError> {
        let (elem, stream) = (gpu.elem(), gpu.stream());
        if let Some(scale) = self.scale {
            elem.enqueue_scale_rows(stream, logits, n, scale)?;
        }
        elem.enqueue_softcap_rows(stream, logits, n, self.cap)
    }

    /// The map over host `logits`, in place, each rounded as the card's launches round it.
    pub fn apply_host(&self, logits: &mut [f32]) {
        for v in logits {
            let x = *v;
            let scaled = self.scale.map_or(x, |s| x * s);
            *v = (scaled / self.cap).tanh() * self.cap;
        }
    }
}

/// What runs over the logits between a head's projection and its argmax.
enum Epilogue<'a> {
    /// Nothing.
    Plain,
    /// A function of the logits alone: a card head launches it, a host head applies it.
    Map(LogitMap),
    /// Launches over the card's logits: a host head holds none to run them on.
    Device(&'a mut dyn FnMut(&mut DeviceBuffer<f32>) -> Result<(), GpuError>),
}

/// The output head a plan reads on the host: `output_norm.weight` and `output.weight` of the
/// file, which the plan leaves where they lie ([`Head::host`]). One row: the decode step's.
pub struct HostHead {
    file: Arc<Split>,
    /// The shard `output.weight` lies in: the two tensors need not share one.
    shard: usize,
    out: TensorInfo,
    gain: Vec<f32>,
    eps: f32,
    n_vocab: usize,
    /// The projection's scratch and the row it was last made from. One lock per readback, taken
    /// by the one thread that reads the head.
    state: Mutex<HostState>,
}

/// What a [`HostHead`] reads into and keeps between readbacks, sized once at open.
struct HostState {
    /// Lazily allocated pinned staging buffer for copying `x` from the card.
    x_pin: Option<PinnedHostBuffer<f32>>,
    /// The input row as copied from the card.
    x: Tensor2,
    /// The input row `normed` and `logits` were made from; they hold it only while `held`.
    from: Vec<f32>,
    held: bool,
    /// The epilogue the last launch named: `logits` are the projection's under it, and a change
    /// of it ends `held`.
    map: Option<LogitMap>,
    normed: Tensor2,
    logits: Tensor2,
}

impl HostHead {
    /// The head of `file` with the final norm's epsilon `eps`. Refused by name: either tensor
    /// missing from the file, `output.weight` of other than two dimensions, a vocabulary of no
    /// rows, and a row width other than the gain's.
    pub fn open(file: Arc<Split>, eps: f32) -> Result<HostHead, GpuError> {
        const WHAT: &str = "HostHead::open";
        let norm = output_norm();
        let (gain_shard, gain_info) = file
            .find(&norm)
            .ok_or_else(|| GpuError::tensor(WHAT, norm.clone(), "in the file"))?;
        let gain_file = file
            .shard(gain_shard)
            .ok_or_else(|| GpuError::shape(WHAT, format!("no shard {gain_shard} in the file")))?;
        let gain = f32_tensor(gain_file, gain_info)?;
        let (shard, out) = file
            .find(HEAD_TENSOR)
            .map(|(s, t)| (s, t.clone()))
            .ok_or_else(|| GpuError::tensor(WHAT, HEAD_TENSOR, "in the file"))?;
        let &[k, n_vocab] = out.dims.as_slice() else {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{HEAD_TENSOR} is {:?}, want a width and a vocabulary",
                    out.dims
                ),
            ));
        };
        if n_vocab == 0 || usize::try_from(k).ok() != Some(gain.len()) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{HEAD_TENSOR} is {k} values wide over {n_vocab} rows, the norm gain is {}",
                    gain.len()
                ),
            ));
        }
        let n_vocab = usize::try_from(n_vocab)
            .map_err(|_| GpuError::shape(WHAT, format!("{n_vocab} rows past usize")))?;
        let hidden = gain.len();
        Ok(HostHead {
            file,
            shard,
            out,
            gain,
            eps,
            n_vocab,
            state: Mutex::new(HostState {
                x_pin: None,
                x: Tensor2 {
                    ne0: hidden,
                    ne1: 1,
                    data: vec![0.0; hidden],
                },
                from: vec![0.0; hidden],
                held: false,
                map: None,
                normed: Tensor2 {
                    ne0: hidden,
                    ne1: 1,
                    data: vec![0.0; hidden],
                },
                logits: Tensor2 {
                    ne0: n_vocab,
                    ne1: 1,
                    data: vec![0.0; n_vocab],
                },
            }),
        })
    }

    /// The epilogue the readback applies to the projected logits, from the last launch (`None`
    /// after a plain one). A change of it ends the held readback.
    fn set_map(&self, map: Option<LogitMap>) {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.map != map {
            st.map = map;
            st.held = false;
        }
    }

    /// `read` over the normed row and the logits of the card's input row `x`. The row is copied
    /// down, and the projection (the final RMS norm by the gain, then `output.weight`'s own type,
    /// `model::ops::matmul_q`, which quantizes the row into the format that type reads, then the
    /// epilogue of the last launch) runs only when it is not the row the held result was made
    /// from under that epilogue, so a second readback of one step is a copy. Refused by name: a
    /// row of another width than the head's and the projection's own refusals.
    fn with_row<R>(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        read: impl FnOnce(&[f32], &[f32]) -> R,
    ) -> Result<R, GpuError> {
        const WHAT: &str = "Head::tokens";
        if x.len() != self.gain.len() {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a row of {} values, the head takes {}",
                    x.len(),
                    self.gain.len()
                ),
            ));
        }
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let st = &mut *guard;
        let x_pin = match st.x_pin.as_mut() {
            Some(buf) => buf,
            None => st.x_pin.insert(crate::tensor::pinned_zeroed(
                stream.context(),
                x.len(),
                "cuMemAllocHost (the host head's input)",
            )?),
        };
        // SAFETY: `x_pin` has `x.len()` elements and `stream.synchronize()`
        // completes before `x_pin` is read or `HostState` is dropped.
        let sent = unsafe { x.copy_to_pinned_host_async(stream, x_pin) };
        let synced = stream.synchronize();
        sent?;
        synced?;
        let x_vals = x_pin.as_slice();
        let same = x_vals
            .iter()
            .zip(&st.from)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        if !(st.held && same) {
            st.held = false;
            st.x.data.copy_from_slice(x_vals);
            rms_norm_into(&st.x, &self.gain, self.eps, &mut st.normed);
            let gguf = self.file.shard(self.shard).ok_or_else(|| {
                GpuError::shape(WHAT, format!("no shard {} in the file", self.shard))
            })?;
            matmul_q_into(gguf, &self.out, &st.normed, &mut st.logits)?;
            if let Some(map) = st.map {
                map.apply_host(&mut st.logits.data);
            }
            st.from.copy_from_slice(&st.x.data);
            st.held = true;
        }
        Ok(read(&st.normed.data, &st.logits.data))
    }
}

/// The most rows one projection of a host head takes ([`Head::host_logits_rows`]).
pub const HOST_HEAD_ROWS: usize = 128;

impl HostHead {
    /// The logits of `rows` token-major rows at the start of the card's `x`, row-major (`rows`
    /// rows of `n_vocab`): the rows copied down, the final RMS norm by the gain on each, then one
    /// projection of every row by `output.weight`'s own type ([`matmul_q`], each column's dot the
    /// one-row call's), so the weight is read once for all of them, and `map` applied to every
    /// logit. Leaves the held row of [`HostHead::with_row`] as it was. Refused by name: no rows,
    /// more than [`HOST_HEAD_ROWS`], a buffer shorter than the rows, and the projection's own
    /// refusals.
    fn logits_rows(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        rows: usize,
        map: Option<LogitMap>,
    ) -> Result<Vec<f32>, GpuError> {
        const WHAT: &str = "Head::host_logits_rows";
        let hidden = self.gain.len();
        if rows == 0 || rows > HOST_HEAD_ROWS || x.len() < rows * hidden {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{rows} rows of {hidden} from a buffer of {} values: 1 to {HOST_HEAD_ROWS} \
                     rows a projection",
                    x.len()
                ),
            ));
        }
        let mut data = vec![0.0; rows * hidden];
        let window = crate::tensor::Window::<f32>::of(x, 0, rows * hidden)?;
        window.copy_to_host(stream, &mut data)?;
        let x = Tensor2 {
            ne0: hidden,
            ne1: rows,
            data,
        };
        let normed = rms_norm(&x, &self.gain, self.eps);
        let gguf = self
            .file
            .shard(self.shard)
            .ok_or_else(|| GpuError::shape(WHAT, format!("no shard {} in the file", self.shard)))?;
        let mut logits = matmul_q(gguf, &self.out, &normed)?;
        if (logits.ne0, logits.ne1) != (self.n_vocab, rows) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "the projection wrote {} x {}, the head's rows are {rows} of {} logits",
                    logits.ne0, logits.ne1, self.n_vocab
                ),
            ));
        }
        if let Some(map) = map {
            map.apply_host(&mut logits.data);
        }
        Ok(std::mem::take(&mut logits.data))
    }
}

/// The token of `logits`, one row: the first index of the largest value, the card argmax's rule.
/// A logit that is not finite is refused by name, as the card's argmax over f32 rows refuses it.
fn host_argmax(logits: &[f32]) -> Result<u32, GpuError> {
    const WHAT: &str = "Head::tokens";
    let mut best: Option<(usize, f32)> = None;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(GpuError::shape(
                WHAT,
                format!("logit {i} is {v}: the host head's argmax refuses a non-finite logit"),
            ));
        }
        if best.is_none_or(|(_, b)| v > b) {
            best = Some((i, v));
        }
    }
    let (i, _) = best.ok_or_else(|| GpuError::shape(WHAT, "a head of no logits"))?;
    u32::try_from(i).map_err(|_| GpuError::shape(WHAT, format!("token {i} past u32")))
}

/// `Head`'s lazily-allocated pinned host twin of `logits` and the completion
/// event behind its latest async copy.
struct PinnedLogits {
    vals: PinnedHostBuffer<f32>,
    at: CudaEvent,
}

/// The pinned host twin of a buffer of argmax words ([`Head::token_words`]'
/// layout: the results, then the fault word and its site mask) and the
/// completion event behind its latest copy. The copy is queued right behind the
/// launch that writes the words, so its reader waits for the card once, and for
/// nothing queued after the copy.
pub struct TokenReadback {
    words: PinnedHostBuffer<u32>,
    at: CudaEvent,
}

impl TokenReadback {
    /// A twin for a buffer of `len` words. Load-time only.
    pub fn new(gpu: &Gpu, len: usize) -> Result<TokenReadback, GpuError> {
        let ctx = gpu.context();
        Ok(TokenReadback {
            words: crate::tensor::pinned_zeroed(ctx, len, "cuMemAllocHost (the token readback)")?,
            at: ctx.new_event_with_flags(None)?,
        })
    }

    /// Enqueue the copy of `words`, as long as this twin, on the engine stream.
    /// Never inside a capture, whose replays would not record the event.
    pub fn send(&mut self, gpu: &Gpu, words: &DeviceBuffer<u32>) -> Result<(), GpuError> {
        const WHAT: &str = "TokenReadback::send";
        let (len, want) = (words.len(), self.words.as_slice().len());
        if len != want {
            return Err(GpuError::shape(
                WHAT,
                format!("a copy of {len} words into a twin of {want}"),
            ));
        }
        let stream = gpu.stream();
        // SAFETY: the twin is as long as `words` (above). The host reads it only once
        // `at`, recorded right below, has passed (`TokenReadback::read`; `send` takes the
        // twin exclusively, so no slice of an earlier read is held), and the drop waits
        // for that event before the twin is freed.
        unsafe { words.copy_to_pinned_host_async(stream, &mut self.words)? };
        self.at.record(stream)?;
        Ok(())
    }

    /// The results of the last copy sent, once it lands (within
    /// [`crate::host::ENGINE_BOUND`], past it [`GpuError::Stalled`] of `what`); a
    /// raised fault or words no argmax wrote are refused as [`Head::tokens`] refuses
    /// them.
    pub fn read(&self, what: &'static str) -> Result<&[u32], GpuError> {
        crate::host::await_done(what, || self.at.query())?;
        let [tokens @ .., word, sites] = self.words.as_slice() else {
            return Err(GpuError::state(what, "the readback holds no fault words"));
        };
        refuse_readback_fault(*word, *sites)?;
        Ok(tokens)
    }

    /// [`TokenReadback::send`] of `words`, then [`TokenReadback::read`]: the
    /// results of everything queued so far, for a reader with nothing to do
    /// meanwhile.
    pub fn fetch(
        &mut self,
        gpu: &Gpu,
        words: &DeviceBuffer<u32>,
        what: &'static str,
    ) -> Result<&[u32], GpuError> {
        self.send(gpu, words)?;
        self.read(what)
    }
}

impl Drop for TokenReadback {
    fn drop(&mut self) {
        // The twin outlives any copy still writing it. A failure on the drop path is
        // unreportable and ignored.
        let _ = self.at.synchronize();
    }
}

/// The resident output head for `m` rows: input `m * hidden` f32 (row-major,
/// one row per token), the normed rows, their q8_1 quantization, `n_vocab * m`
/// logits (`logits[v*m + c]`, the gemv's layout) and `m` argmax tokens. Every
/// buffer is allocated at construction and `enqueue` touches addresses only,
/// so a graph that captures it serves every input written into `x`.
pub struct Head {
    fin: Final,
    /// The gain tensor's name under [`HeadNorm::Rms`]: [`output_norm`], or
    /// the one the body's [`Head::with_gain`] named.
    gain: String,
    eps: f32,
    hidden: usize,
    n_vocab: usize,
    m: usize,
    /// The chain's input — the last block's output vector. The assembly round
    /// writes here through `input_mut`; the gate through `set_input`.
    x: DeviceBuffer<f32>,
    /// The q8_1 form a K-quant projection reads, of one gemv's rows; f32-activation heads hold none.
    act: Option<Q8Act>,
    logits: DeviceBuffer<f32>,
    /// The `m` argmax tokens, then the fault's first-layer word and that
    /// layer's site mask as the argmax found them. Seeded with the (0, 0)
    /// pair, which no raise can store: `tokens` refuses that pair as an
    /// unwritten readback rather than decode it as a fault.
    token_out: DeviceBuffer<u32>,
    /// `token_out`'s pinned twin and the event behind its last copy
    /// ([`Head::copy_tokens`], [`Head::token`], [`Head::tokens`]).
    copied: Mutex<TokenReadback>,
    /// Lazily-allocated pinned twin of `logits` for [`Head::logits_into_host`]
    /// and [`Head::logits_to_host`] (unallocated on greedy-only loads).
    copied_logits: Mutex<Option<PinnedLogits>>,
    /// The rows' argmax; `None` for a head on the host.
    argmax: Option<ArgmaxSpread>,
    /// The token-major logits of a gemv that writes them past one row, or of any past its launch's rows.
    rows: Option<TokenRows>,
    /// A one-expert head's gemv: the `_sel` kernels and the one expert's id.
    one_sel: Option<OneExpertHead>,
    /// An NVFP4 head's kernels and forms.
    nvfp4: Option<Nvfp4Head>,
    /// Loaded W4A16 kernels for a served Q4_K multi-row head (zero device bytes).
    q4k_w4: Option<Nvfp4Kernels>,
    /// A served one-expert or Q3_K head's BF16 arm, past one row (zero device bytes).
    raw_a16: Option<RawHead>,
    /// Whether `set_served(true)` is enabled for multi-row W4A16 heads.
    served: bool,
    /// The head of a plan that reads it on the host ([`Head::host`]): the card holds the input
    /// row alone, and the normed rows, logits and readback words here stay as allocated.
    host: Option<HostHead>,
}

/// The kernels a Q5_K, IQ3_S or IQ4_XS head's projection launches: the type's `_sel` gemv, which
/// reads the matrix as a stack of one expert (`one`: the expert's id, a slot
/// each of a launch's rows).
struct OneExpertHead {
    kernels: QuantSelKernels,
    one: DeviceBuffer<u32>,
    /// The normed rows' interleaved form, in place of the head's q8_1 form where the projection reads
    /// it ([`cols4::runs`]).
    cols: Option<Q8Cols>,
}

/// The BF16 arm of a head in the file's own low-bit blocks: the normed rows' pairs and the entry
/// that reads the matrix once for all of them.
struct RawHead {
    pairs: Nvfp4Kernels,
    raw: RawA16Kernels,
}

impl RawHead {
    /// The arm of a head of `m` rows over `out`; `None` where one row leaves nothing to share, no
    /// entry reads the matrix, or the head norms no rows of its own (the pairs take its input row's
    /// buffer once the norm has read it). Load-time only.
    fn new(
        gpu: &Gpu,
        out: &OutW<'_>,
        (m, hidden): (usize, usize),
        norm: HeadNorm,
    ) -> Result<Option<RawHead>, GpuError> {
        let raw = matches!(out, OutW::Q3K(_) | OutW::OneExpert { .. });
        if !raw || m < 2 || norm != HeadNorm::Rms || !RawA16Kernels::takes(out.ty(), hidden) {
            return Ok(None);
        }
        Ok(Some(RawHead {
            pairs: Nvfp4Kernels::load(gpu.context())?,
            raw: RawA16Kernels::load(gpu.context())?,
        }))
    }

    /// The row-major logits `y` of the `m` normed rows of `hidden` values over `weight`, the rows'
    /// BF16 pairs through `stage`.
    fn enqueue(
        &self,
        stream: &CudaStream,
        weight: (GgmlType, &DeviceTensor<u32>),
        (normed, stage): (&DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
        (m, hidden): (usize, usize),
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.pairs
            .enqueue_bf16_pairs(stream, normed, m * hidden, fault, stage)?;
        self.raw
            .enqueue(stream, weight, stage, (m, hidden), A16Order::RowMajor, y)
    }
}

/// The kernels an NVFP4 head's projection launches (the site's: [`site::kgemv`],
/// [`site::nvfp4_sel32_gemv`]), and the 32-value form of its normed rows at a width of no whole
/// super-blocks (the head's q8_1 form holds the others'), of one gemv's rows.
struct Nvfp4Head {
    kernels: KGemvKernels,
    act32: Option<Q8Blocks32>,
}

/// A head's logits token-major (`cols[c · n_vocab + v]`) and the copy into the interleaved layout the
/// argmax reads (`logits[v · m + c]`).
struct TokenRows {
    cols: DeviceBuffer<f32>,
    token_major: TokenMajor,
}

impl Head {
    /// The decode head, `m = 1`: [`Head::with_m`] with one row.
    pub fn new(gpu: &Gpu, w: &Weights, eps: f32) -> Result<Head, GpuError> {
        Head::with_m(gpu, w, eps, 1)
    }

    /// Cross-check the two weights against each other and allocate the
    /// scratch for `m` rows (1..=[`MAX_HEAD_ROWS`]). Load-time only.
    pub fn with_m(gpu: &Gpu, w: &Weights, eps: f32, m: usize) -> Result<Head, GpuError> {
        Head::with_norm(gpu, w, eps, m, HeadNorm::Rms)
    }

    /// The decode head of a body whose final norm is `norm`: [`Head::new`]
    /// for [`HeadNorm::Rms`].
    pub fn of(gpu: &Gpu, w: &Weights, eps: f32, norm: HeadNorm) -> Result<Head, GpuError> {
        Head::with_norm(gpu, w, eps, 1, norm)
    }

    /// [`Head::with_m`] with the final norm `norm`: under
    /// [`HeadNorm::Mixed`] the width is the projection's rows' and no
    /// `output_norm` is read. Load-time only.
    pub fn with_norm(
        gpu: &Gpu,
        w: &Weights,
        eps: f32,
        m: usize,
        norm: HeadNorm,
    ) -> Result<Head, GpuError> {
        Head::with_gain(gpu, (w, &output_norm()), w, eps, m, norm)
    }

    /// [`Head::with_norm`] over two weight sets: the norm's gain is the tensor
    /// `gain.1` of `gain.0`, the projection `output.weight` of `out` — a draft
    /// layer's own norm in front of the target's matrix, which it reads where
    /// it sits ([`Head::enqueue_over`] takes the same two sets). Load-time
    /// only.
    pub fn with_gain(
        gpu: &Gpu,
        gain: (&Weights, &str),
        out: &Weights,
        eps: f32,
        m: usize,
        norm: HeadNorm,
    ) -> Result<Head, GpuError> {
        const WHAT: &str = "Head::with_gain";
        if !(1..=MAX_HEAD_ROWS).contains(&m) {
            return Err(GpuError::shape(
                WHAT,
                format!("need 1 <= m <= {MAX_HEAD_ROWS}, got m={m}"),
            ));
        }
        let stream = gpu.stream();
        let (out_w, k) = head_out_w(out)?;
        let hidden = match norm {
            HeadNorm::Rms => crate::model::f32_gain(gain.0, gain.1)?.len(),
            HeadNorm::Mixed => k,
        };
        if k != hidden {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{HEAD_TENSOR} rows are {k} values wide, the norm \
                 gain is {hidden}"
                ),
            ));
        }
        let n_vocab = out_w.rows();
        if n_vocab == 0 {
            return Err(GpuError::shape(WHAT, format!("{HEAD_TENSOR} has no rows")));
        }
        // The rows one gemv launch takes: the quantized form and the ids are one launch's.
        let cols = m.min(HEAD_GEMV_ROWS);
        let one_sel = match out_w {
            OutW::OneExpert { ty, .. } => Some(OneExpertHead {
                kernels: QuantSelKernels::load(gpu.context(), gpu.fault_word())?,
                one: DeviceBuffer::zeroed(stream, cols)?,
                cols: cols4::runs(gpu, ty, m)
                    .then(|| Q8Cols::in_place_of(stream, m, hidden))
                    .transpose()?
                    .flatten(),
            }),
            _ => None,
        };
        let nvfp4 = match out_w {
            OutW::Nvfp4 { form, .. } => Some(Nvfp4Head {
                kernels: KGemvKernels::load(gpu)?,
                act32: (form == Form::Q8Blocks32)
                    .then(|| Q8Blocks32::new(stream, hidden, cols))
                    .transpose()?,
            }),
            _ => None,
        };
        let one_layout = if out_w.copies_rows() {
            1
        } else {
            HEAD_GEMV_ROWS
        };
        let rows = if m > one_layout {
            Some(TokenRows {
                cols: DeviceBuffer::zeroed(stream, m * n_vocab)?,
                token_major: TokenMajor::load(gpu.context())?,
            })
        } else {
            None
        };
        let q4k_w4 = match out_w {
            OutW::Q4K(_) if m > 1 => Some(Nvfp4Kernels::load(gpu.context())?),
            _ => None,
        };
        let raw_a16 = RawHead::new(gpu, &out_w, (m, hidden), norm)?;
        let x = DeviceBuffer::zeroed(stream, m * hidden)?;
        let fin = match norm {
            HeadNorm::Rms => Final::Rms {
                normed: DeviceBuffer::zeroed(stream, m * hidden)?,
            },
            HeadNorm::Mixed => Final::Mixed,
        };
        Ok(Head {
            fin,
            gain: gain.1.to_string(),
            eps,
            hidden,
            n_vocab,
            m,
            x,
            act: if out_w.reads_q8_1() && one_sel.as_ref().is_none_or(|q| q.cols.is_none()) {
                Some(Q8Act::with_k(stream, cols, hidden)?)
            } else {
                None
            },
            logits: DeviceBuffer::zeroed(stream, m * n_vocab)?,
            token_out: DeviceBuffer::from_host(stream, &vec![0u32; m + 2])?,
            copied: Mutex::new(TokenReadback::new(gpu, m + 2)?),
            copied_logits: Mutex::new(None),
            argmax: Some(ArgmaxSpread::new(gpu.context(), stream, m)?),
            rows,
            one_sel,
            nvfp4,
            q4k_w4,
            raw_a16,
            served: false,
            host: None,
        })
    }

    /// The decode head, `m = 1`, of a plan that leaves the head on the host: the input row on
    /// the card, written by the chain's last launch, and everything past it `host`'s
    /// ([`Head::enqueue`] launches nothing, and a [`LogitMap`] is only noted; the readback runs
    /// the norm, the projection, the map and the argmax on the host). Load-time only.
    pub fn host(gpu: &Gpu, host: HostHead) -> Result<Head, GpuError> {
        let stream = gpu.stream();
        let (hidden, n_vocab) = (host.gain.len(), host.n_vocab);
        // The host reads the norm and the projection into its own rows: the fields the card's head
        // reads stay one value each, and a caller that would read the normed rows on the card is
        // refused by name (`Head::reads_on_host`).
        Ok(Head {
            fin: Final::Rms {
                normed: DeviceBuffer::zeroed(stream, 1)?,
            },
            gain: output_norm(),
            eps: host.eps,
            hidden,
            n_vocab,
            m: 1,
            x: DeviceBuffer::zeroed(stream, hidden)?,
            act: None,
            logits: DeviceBuffer::zeroed(stream, 1)?,
            token_out: DeviceBuffer::from_host(stream, &[0u32; 3])?,
            copied: Mutex::new(TokenReadback::new(gpu, 3)?),
            copied_logits: Mutex::new(None),
            argmax: None,
            rows: None,
            one_sel: None,
            nvfp4: None,
            q4k_w4: None,
            raw_a16: None,
            served: false,
            host: Some(host),
        })
    }

    /// The name of the gain tensor the final norm reads ([`output_norm`], or
    /// what [`Head::with_gain`] was given); a [`HeadNorm::Mixed`] head reads
    /// none.
    pub fn gain(&self) -> &str {
        &self.gain
    }

    /// The hidden width the head's norm and projection take.
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// The vocabulary size, the logit count the projection writes per row.
    pub fn n_vocab(&self) -> usize {
        self.n_vocab
    }

    /// The rows this head was built for.
    pub fn m(&self) -> usize {
        self.m
    }

    /// Refused by name unless this head's card buffers ([`Head::resident_bytes`]) are the part the
    /// plan counts a head of its rows over `w`'s projection by, laid as `layout`
    /// ([`heads::layout_part`]): the plan's passes' heads term holds the heads a load makes after
    /// it opened, so a buffer the formula does not have, or a formula that is not the buffers,
    /// ends the make here. `row` is the row the head serves under [`HeadLayout::PerRow`] and the
    /// head's rows under [`HeadLayout::One`].
    pub(crate) fn check_planned(
        &self,
        w: &Weights,
        norm: HeadNorm,
        layout: HeadLayout,
        row: usize,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "GpuModel::make_heads";
        let (out_w, k) = head_out_w(w)?;
        let normed = matches!(norm, HeadNorm::Rms);
        let form = HeadForm::of_type(out_w.ty(), k, out_w.rows(), normed).ok_or_else(|| {
            GpuError::shape(
                WHAT,
                format!(
                    "{HEAD_TENSOR} is {}, which no planned head form reads",
                    out_w.ty()
                ),
            )
        })?;
        let part = heads::layout_part(layout, form, row);
        let name = part.name();
        Parts::new(vec![part])
            .check(WHAT, &[(name, self.resident_bytes() as u64)])
            .map_err(|e| GpuError::shape(WHAT, e.to_string()))
    }

    /// Whether a head of 2..=[`W4A16_COLS`] rows in NVFP4, Q4_K, Q3_K or an i-quant reads its normed
    /// rows as BF16 on the tensor cores (W4A16, [`site::w4a16_rm_on`], [`crate::raw_a16`]), the
    /// matrix once for all of them: a served arm, its logits the gemv's within the BF16 rounding
    /// and the tensor cores' order. Off (as made) the head keeps
    /// the gemv's rule; other heads hold no such arm and ignore it. For a served K-quant or i-quant head
    /// with [`HeadNorm::Rms`], `self.x` is reused as the BF16 stage after `rms_norm` writes `normed`.
    pub fn set_served(&mut self, on: bool) {
        self.served = on;
    }

    /// Whether the projection of `out` runs a served arm, one launch over all the head's rows
    /// ([`Head::set_served`]).
    fn reads_once(&self, out: &OutW<'_>) -> bool {
        let normed = matches!(self.fin, Final::Rms { .. });
        let rows = (2..=W4A16_COLS).contains(&self.m);
        self.served
            && match out {
                OutW::Q3K(_) | OutW::OneExpert { .. } => normed && self.raw_a16.is_some(),
                OutW::Q4K(_) => {
                    normed && rows && self.hidden.is_multiple_of(256) && self.q4k_w4.is_some()
                }
                // The rows' BF16 pairs take the token-major logits' buffer.
                OutW::Nvfp4 { .. } => {
                    rows && site::w4a16_fits(&[SiteTy::Nvfp4], self.hidden)
                        && (self.rows.as_ref())
                            .is_some_and(|r| r.cols.len() >= self.m * self.hidden / 2)
                }
                OutW::Q6K(_) | OutW::Q8_0 { .. } | OutW::Bf16(_) | OutW::E4m3(_) => false,
            }
    }

    /// Device bytes of the scratch (the weights are counted by their owner).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        let normed = match &self.fin {
            Final::Rms { normed } => normed.num_bytes(),
            Final::Mixed => 0,
        };
        self.x.num_bytes()
            + normed
            + self.logits.num_bytes()
            + self.token_out.num_bytes()
            + self.argmax.as_ref().map_or(0, ArgmaxSpread::bytes)
            + self.rows.as_ref().map_or(0, |r| r.cols.num_bytes())
            + self.one_sel.as_ref().map_or(0, |q| {
                q.one.num_bytes() + q.cols.as_ref().map_or(0, Q8Cols::device_bytes)
            })
            + self.nvfp4.as_ref().map_or(0, |n| {
                n.kernels.device_bytes()
                    + n.act32
                        .as_ref()
                        .map_or(0, |a| a.q.num_bytes() + a.s8.num_bytes() + a.d8.num_bytes())
            })
            + self.act.as_ref().map_or(0, Q8Act::device_bytes)
    }

    /// Enqueue normalization, projection and argmax for the rows in `x`.
    /// K-quant projections quantize the rows to q8_1; other formats read
    /// f32 rows. The argmax copies fault words after the tokens.
    /// Allocation-free and asynchronous, so capture records the same body.
    pub fn enqueue(&mut self, gpu: &Gpu, w: &Weights) -> Result<(), GpuError> {
        self.enqueue_over(gpu, w, w)
    }

    /// [`Head::enqueue`] with `epilogue` run over the logits between the
    /// projection and the argmax, for a chain whose logits take a function of
    /// their own (MultiMax, a padded vocabulary's tail): the projection and the
    /// argmax are those of the file's `output.weight` type, and the argmax reads
    /// what `epilogue` leaves. The logits are `n_vocab · m` values as the
    /// projection writes them. Allocation-free and asynchronous when `epilogue`
    /// is, so capture records the same body. A closure runs over the card's
    /// logits, which a head read on the host never holds: it is refused by name
    /// there, and an epilogue that is a function of the logits alone is a
    /// [`LogitMap`], [`Head::enqueue_mapped`].
    pub fn enqueue_with_epilogue<E>(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        mut epilogue: E,
    ) -> Result<(), GpuError>
    where
        E: FnMut(&mut DeviceBuffer<f32>) -> Result<(), GpuError>,
    {
        self.enqueue_over_with(gpu, w, w, Epilogue::Device(&mut epilogue))
    }

    /// [`Head::enqueue`] with `map` over the logits between the projection and
    /// the argmax: a card head launches it, a host head applies it on the logits
    /// its readback projects, so the argmax and the sampling read the mapped
    /// logits on either. A later plain launch ends the map. Asynchronous,
    /// allocation-free and capturable on a card head.
    pub fn enqueue_mapped(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        map: LogitMap,
    ) -> Result<(), GpuError> {
        self.enqueue_over_with(gpu, w, w, Epilogue::Map(map))
    }

    /// [`Head::enqueue_mapped`] with the Muse family's logit epilogue: each of the `n_vocab ·
    /// m` logits times `scale` (the model's output multiplier), then `cap · tanh(x / cap)`
    /// ([`LogitMap::scaled_softcap`]), before the argmax reads them. Two launches over the
    /// projection's logits on a card head, whatever file type `output.weight` is. A scale or cap
    /// that is not finite and nonzero is refused by name.
    pub fn enqueue_softcapped(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        (scale, cap): (f32, f32),
    ) -> Result<(), GpuError> {
        self.enqueue_mapped(gpu, w, LogitMap::scaled_softcap(scale, cap)?)
    }

    /// [`Head::enqueue`] with the norm's gain read from `gain` and the
    /// projection from `out`: the two sets [`Head::with_gain`] was made over.
    pub fn enqueue_over(
        &mut self,
        gpu: &Gpu,
        gain: &Weights,
        out: &Weights,
    ) -> Result<(), GpuError> {
        self.enqueue_over_with(gpu, gain, out, Epilogue::Plain)
    }

    /// The one body of the head's launches past the input row: the norm, the
    /// projection of `out`'s type, `epilogue` over the logits, the argmax. A
    /// host head launches nothing: its readback runs all of it, so the body
    /// notes the map there and refuses a closure.
    fn enqueue_over_with(
        &mut self,
        gpu: &Gpu,
        gain: &Weights,
        out: &Weights,
        epilogue: Epilogue<'_>,
    ) -> Result<(), GpuError> {
        if let Some(host) = &self.host {
            return match epilogue {
                Epilogue::Plain => {
                    host.set_map(None);
                    Ok(())
                }
                Epilogue::Map(map) => {
                    host.set_map(Some(map));
                    Ok(())
                }
                Epilogue::Device(_) => Err(GpuError::state(
                    "Head::enqueue_with_epilogue",
                    "a head whose logits are on the card: this one is read on the host, which \
                     runs no device epilogue (a function of the logits alone is a LogitMap, \
                     Head::enqueue_mapped)",
                )),
            };
        }
        let stream = gpu.stream();
        if let Final::Rms { normed } = &mut self.fin {
            let g = crate::model::f32_gain(gain, self.gain.as_str())?;
            gpu.elem().enqueue_rms_norm(
                stream,
                &self.x,
                g,
                self.eps,
                self.hidden,
                self.m,
                normed,
            )?;
        }
        let fault = gpu.fault_sink(LAYER_HEAD);
        // Whether the projection read f32 rows, whose argmax refuses a
        // non-finite logit.
        let out_w = head_out_w(out)?.0;
        let once = self.reads_once(&out_w);
        let finite_argmax = match out_w {
            out_w if self.m > HEAD_GEMV_ROWS && !once => {
                self.enqueue_in_turns(gpu, out, &out_w, fault)?;
                out_w.reads_f32()
            }
            OutW::Q6K(out_w) => {
                let rows = match &self.fin {
                    Final::Rms { normed } => normed,
                    Final::Mixed => &self.x,
                };
                let act = held(&mut self.act)?;
                gpu.enqueue_quantize_q8_1_head(rows, act)?;
                gpu.enqueue_gemv_q6k(out_w, &*act, &mut self.logits)?;
                false
            }
            OutW::Q3K(out_w) => {
                if once && let (Some(k), Final::Rms { normed }) = (&self.raw_a16, &self.fin) {
                    let rows = (normed, &mut self.x);
                    let dims = (self.m, self.hidden);
                    k.enqueue(
                        stream,
                        (GgmlType::Q3_K, out_w),
                        rows,
                        dims,
                        fault,
                        &mut self.logits,
                    )?;
                } else {
                    let rows = match &self.fin {
                        Final::Rms { normed } => normed,
                        Final::Mixed => &self.x,
                    };
                    let act = held(&mut self.act)?;
                    gpu.enqueue_quantize_q8_1_head(rows, act)?;
                    gpu.enqueue_gemv_q3k(out_w, &*act, &mut self.logits)?;
                }
                false
            }
            OutW::OneExpert { ty, w: out_w }
                if once && let (Some(k), Final::Rms { normed }) = (&self.raw_a16, &self.fin) =>
            {
                let rows = (normed, &mut self.x);
                let dims = (self.m, self.hidden);
                k.enqueue(stream, (ty, out_w), rows, dims, fault, &mut self.logits)?;
                false
            }
            OutW::OneExpert { ty, w: out_w } => {
                let rows = match &self.fin {
                    Final::Rms { normed } => normed,
                    Final::Mixed => &self.x,
                };
                let q = self.one_sel.as_mut().ok_or_else(|| {
                    GpuError::state(
                        "Head::enqueue",
                        "a one-expert head's kernels (made with the head)",
                    )
                })?;
                let y = match self.rows.as_mut() {
                    Some(r) => &mut r.cols,
                    None => &mut self.logits,
                };
                if let Some(act) = q.cols.as_mut() {
                    let cols4 = &q.kernels.cols4;
                    cols4.enqueue_quantize(stream, rows, self.m, act, fault)?;
                    cols4.enqueue(stream, ty, (out_w, &*act), y)?;
                } else {
                    let act = held(&mut self.act)?;
                    gpu.enqueue_quantize_q8_1_head(rows, act)?;
                    let dense = (out_w, &*act, &q.one);
                    q.kernels
                        .enqueue_gemv_one_expert(stream, ty, dense, fault, y)?;
                }
                if let Some(r) = self.rows.as_mut() {
                    // `logits[v · m + c] = cols[c · n_vocab + v]`: the
                    // copy of an `m`-row, `n_vocab`-column matrix with
                    // the two counts as `token_major`'s `rows` and `m`.
                    r.token_major.enqueue(
                        stream,
                        &r.cols,
                        self.m,
                        self.n_vocab,
                        &mut self.logits,
                    )?;
                }
                false
            }
            OutW::Q4K(out_w) => {
                if once && let (Some(k), Final::Rms { normed }) = (&self.q4k_w4, &self.fin) {
                    k.enqueue_bf16_pairs(stream, normed, self.m * self.hidden, fault, &mut self.x)?;
                    k.enqueue_q4k_w4a16_rm(
                        stream,
                        out_w,
                        &self.x,
                        (self.m, self.hidden),
                        &mut self.logits,
                    )?;
                } else {
                    let rows = match &self.fin {
                        Final::Rms { normed } => normed,
                        Final::Mixed => &self.x,
                    };
                    let act = held(&mut self.act)?;
                    gpu.enqueue_quantize_q8_1_head(rows, act)?;
                    gpu.enqueue_gemv_q4k(out_w, &*act, &mut self.logits)?;
                }
                false
            }
            OutW::Nvfp4 { form, .. } => {
                let rows = match &self.fin {
                    Final::Rms { normed } => normed,
                    Final::Mixed => &self.x,
                };
                let q = self.nvfp4.as_mut().ok_or_else(|| {
                    GpuError::state(
                        "Head::enqueue",
                        "an NVFP4 head's kernels (made with the head)",
                    )
                })?;
                let key = (SiteTy::Nvfp4, out, HEAD_TENSOR);
                // Served multi-row NVFP4 packs BF16 pairs into `r.cols` and writes row-major
                // logits directly into `self.logits`, skipping the `token_major` transpose.
                if once && let Some(r) = self.rows.as_mut() {
                    site::bf16_pairs_on(
                        stream,
                        &q.kernels,
                        rows,
                        self.m * self.hidden,
                        fault,
                        &mut r.cols,
                    )?;
                    site::w4a16_rm_on(
                        stream,
                        &q.kernels,
                        key,
                        &r.cols,
                        (self.m, self.hidden),
                        &mut self.logits,
                    )?;
                } else {
                    let y = match self.rows.as_mut() {
                        Some(r) => &mut r.cols,
                        None => &mut self.logits,
                    };
                    if form == Form::Q8Blocks32 {
                        let act = q.act32.as_mut().ok_or_else(|| {
                            GpuError::state(
                                "Head::enqueue",
                                "a Q8Blocks32 form (an NVFP4 head of a width past whole super-blocks)",
                            )
                        })?;
                        gpu.q5().enqueue_quantize_q8(stream, rows, act, fault)?;
                        site::nvfp4_sel32_gemv(gpu, &q.kernels, key, act, fault, y)?;
                    } else {
                        let act = held(&mut self.act)?;
                        gpu.enqueue_quantize_q8_1_head(rows, act)?;
                        site::kgemv(gpu, &q.kernels, key, &*act, fault, y)?;
                    }
                    if let Some(r) = self.rows.as_mut() {
                        r.token_major.enqueue(
                            stream,
                            &r.cols,
                            self.m,
                            self.n_vocab,
                            &mut self.logits,
                        )?;
                    }
                }
                false
            }
            OutW::Q8_0 { qs, d } => {
                let rows = match &self.fin {
                    Final::Rms { normed } => normed,
                    Final::Mixed => &self.x,
                };
                gpu.q8f32()
                    .enqueue_q8_0_gemv(stream, qs, d, rows, self.m, &mut self.logits)?;
                true
            }
            OutW::E4m3(w) => {
                let rows = match &self.fin {
                    Final::Rms { normed } => normed,
                    Final::Mixed => &self.x,
                };
                gpu.q8f32().enqueue_e4m3_gemv(
                    stream,
                    E4m3GemvArgs {
                        w,
                        x: rows,
                        m: self.m,
                        out: GemvOut::RowMajor,
                        y: &mut self.logits,
                    },
                )?;
                true
            }
            OutW::Bf16(out_w) => {
                let rows = match &self.fin {
                    Final::Rms { normed } => normed,
                    Final::Mixed => &self.x,
                };
                gpu.q8f32()
                    .enqueue_bf16_gemv(stream, out_w, rows, self.m, &mut self.logits)?;
                true
            }
        };
        match epilogue {
            Epilogue::Plain => {}
            Epilogue::Map(map) => map.enqueue(gpu, &mut self.logits, self.n_vocab * self.m)?,
            Epilogue::Device(launches) => launches(&mut self.logits)?,
        }
        let argmax = self.argmax.as_mut().ok_or(GpuError::state(
            "Head::enqueue",
            "a head whose logits are on the card",
        ))?;
        argmax.enqueue(
            stream,
            (&self.logits, self.n_vocab),
            finite_argmax,
            fault,
            &mut self.token_out,
        )
    }

    /// The projection of a head of more rows than its gemv takes ([`HEAD_GEMV_ROWS`]): a launch of that
    /// many rows at a time, the last over the head's last ones, some of which the launch before it may
    /// have projected to the same bits. Each row's logits are its one-row head's bit for bit. The
    /// columns gather token-major and are copied into the argmax's layout once; a gemv that writes
    /// row-major alone writes the head's logits first, which that copy then overwrites.
    fn enqueue_in_turns(
        &mut self,
        gpu: &Gpu,
        out: &Weights,
        out_w: &OutW<'_>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Head::enqueue_in_turns";
        const N: usize = HEAD_GEMV_ROWS;
        let stream = gpu.stream();
        let (k, vocab) = (self.hidden, self.n_vocab);
        let made = |missing| GpuError::state(WHAT, missing);
        let rows = match &self.fin {
            Final::Rms { normed } => normed,
            Final::Mixed => &self.x,
        };
        let TokenRows { cols, token_major } = (self.rows.as_mut())
            .ok_or_else(|| made("the token-major logits of a head past one gemv's rows"))?;
        for at in (0..self.m).step_by(N).map(|at| at.min(self.m - N)) {
            let x = Window::<f32>::of(rows, at * k * size_of::<f32>(), N * k)?;
            let mut y = WindowMut::<f32>::of_mut(cols, at * vocab * size_of::<f32>(), N * vocab)?;
            if out_w.reads_q8_1() {
                gpu.enqueue_quantize_q8_1_head(&x, held(&mut self.act)?)?;
            }
            match *out_w {
                OutW::Q6K(w) => {
                    gpu.enqueue_gemv_q6k(w, held(&mut self.act)?, &mut self.logits)?;
                }
                OutW::Q4K(w) => {
                    gpu.enqueue_gemv_q4k(w, held(&mut self.act)?, &mut self.logits)?;
                }
                OutW::Q3K(w) => {
                    gpu.enqueue_gemv_q3k(w, held(&mut self.act)?, &mut self.logits)?;
                }
                OutW::OneExpert { ty, w } => {
                    let q = (self.one_sel.as_ref())
                        .ok_or_else(|| made("a one-expert head's kernels (made with the head)"))?;
                    let dense = (w, &*held(&mut self.act)?, &q.one);
                    q.kernels
                        .enqueue_gemv_one_expert(stream, ty, dense, fault, &mut y)?;
                }
                OutW::Nvfp4 { form, .. } => {
                    let q = (self.nvfp4.as_mut())
                        .ok_or_else(|| made("an NVFP4 head's kernels (made with the head)"))?;
                    let key = (SiteTy::Nvfp4, out, HEAD_TENSOR);
                    if form == Form::Q8Blocks32 {
                        let act = (q.act32.as_mut())
                            .ok_or_else(|| made("the 32-value rows of an NVFP4 head's width"))?;
                        gpu.q5().enqueue_quantize_q8(stream, &x, act, fault)?;
                        site::nvfp4_sel32_gemv(gpu, &q.kernels, key, act, fault, &mut y)?;
                    } else {
                        let act = held(&mut self.act)?;
                        site::kgemv(gpu, &q.kernels, key, act, fault, &mut y)?;
                    }
                }
                OutW::Q8_0 { qs, d } => {
                    let a = Q8_0GemvMcolArgs {
                        qs,
                        d,
                        x: &x,
                        m: N,
                        out: GemvOut::TokenMajor,
                        y: &mut y,
                    };
                    gpu.q8f32().enqueue_q8_0_gemv_mcol(stream, a)?;
                }
                OutW::E4m3(w) => {
                    let a = E4m3GemvArgs {
                        w,
                        x: &x,
                        m: N,
                        out: GemvOut::TokenMajor,
                        y: &mut y,
                    };
                    gpu.q8f32().enqueue_e4m3_gemv(stream, a)?;
                }
                OutW::Bf16(w) => {
                    let a = Bf16GemvMcolArgs {
                        w,
                        x: &x,
                        m: N,
                        out: GemvOut::TokenMajor,
                        y: &mut y,
                    };
                    gpu.q8f32().enqueue_bf16_gemv_mcol(stream, a)?;
                }
            }
            if out_w.row_major_alone() {
                token_major.enqueue(stream, &self.logits, vocab, N, &mut y)?;
            }
        }
        // The copy of an `m`-row, `vocab`-column matrix, the two counts as `token_major`'s `rows`
        // and `m`.
        token_major.enqueue(stream, cols, self.m, vocab, &mut self.logits)
    }

    /// Enqueue the head with its projection and argmax handed to `tail`, for
    /// an architecture whose chain folds the two into one launch: the same
    /// rms_norm and q8_1 quantization [`Head::enqueue`] runs, then `tail(act,
    /// out_w, fault, logits, token_out)` over the quantized rows, the Q6_K
    /// lm_head, the head's fault sink and the two outputs the readbacks read
    /// (`logits` as `logits_to_host` takes them, `token_out` as the `m`
    /// tokens then the fault's two words). `tail` must write both as
    /// `enqueue`'s gemv and argmax do; [`Head::token`] and
    /// [`Head::logits_to_host`] are unchanged.
    /// Pure enqueues, so the same body is what a capture records. Public
    /// because an architecture crate's chain writes its own tail (a fused
    /// projection the shared one holds no launch of); a scale or softcap of
    /// the logits is [`Head::enqueue_mapped`]'s, another kernel over the head's
    /// own projection [`Head::enqueue_with_epilogue`]'s.
    pub fn enqueue_with_tail<F>(&mut self, gpu: &Gpu, w: &Weights, tail: F) -> Result<(), GpuError>
    where
        F: FnOnce(
            &Q8Act,
            &DeviceTensor<u32>,
            FaultSink,
            &mut DeviceBuffer<f32>,
            &mut DeviceBuffer<u32>,
        ) -> Result<(), GpuError>,
    {
        if self.m > HEAD_GEMV_ROWS {
            return Err(GpuError::shape(
                "Head::enqueue_with_tail",
                format!(
                    "a head of {} rows; its q8_1 form, which the tail reads, holds {HEAD_GEMV_ROWS}",
                    self.m
                ),
            ));
        }
        let shape = (self.eps, self.hidden, self.m);
        let rows = norm_rows(gpu, (w, self.gain.as_str()), &mut self.fin, shape, &self.x)?;
        let act = held(&mut self.act)?;
        gpu.enqueue_quantize_q8_1_head(rows, act)?;
        tail(
            &*act,
            head_q6k_w(w)?,
            gpu.fault_sink(LAYER_HEAD),
            &mut self.logits,
            &mut self.token_out,
        )
    }

    /// Enqueue the head over a list of the vocabulary's rows instead of all of
    /// it: the norm [`Head::enqueue_over`] runs with `gain`'s tensor, the
    /// list's rows of `out`'s matrix read in place, and the list's argmax,
    /// whose token lands in the list's own readback ([`HeadRows::words`]).
    /// The logits buffer's first [`HeadRows::rows`] values are the listed
    /// rows' logits, in the list's order; [`Head::token`] and
    /// [`Head::logits_to_host`] do not read this launch. Refused by name: a
    /// head of several rows, one read on the host, and a matrix of a type no
    /// row-list launch reads (`kernels::head_rows`).
    pub(crate) fn enqueue_listed(
        &mut self,
        gpu: &Gpu,
        gain: &Weights,
        out: &Weights,
        list: &mut HeadRows,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Head::enqueue_listed";
        if self.host.is_some() || self.m != 1 {
            return Err(GpuError::state(
                WHAT,
                "a head of one row whose matrix is on the card",
            ));
        }
        let shape = (self.eps, self.hidden, self.m);
        let gain = (gain, self.gain.as_str());
        let rows = norm_rows(gpu, gain, &mut self.fin, shape, &self.x)?;
        let (stream, fault) = (gpu.stream(), gpu.fault_sink(LAYER_HEAD));
        let (out_w, _) = head_out_w(out)?;
        match &out_w {
            OutW::Q6K(w) | OutW::Q4K(w) | OutW::OneExpert { w, .. }
                if kernels::head_rows(out_w.ty()) =>
            {
                let act = held(&mut self.act)?;
                gpu.enqueue_quantize_q8_1_head(rows, act)?;
                list.project(stream, (out_w.ty(), w), act, fault, &mut self.logits)?;
            }
            OutW::Q8_0 { qs, d } => gpu.q8f32().enqueue_q8_0_gemv_ids(
                stream,
                Q8_0GemvIdsArgs {
                    qs,
                    d,
                    ids: list.ids(),
                    rows: list.rows(),
                    x: rows,
                    m: 1,
                    y: &mut self.logits,
                },
                fault,
            )?,
            OutW::Bf16(w) => gpu.q8f32().enqueue_bf16_gemv_ids(
                stream,
                Bf16GemvIdsArgs {
                    w,
                    ids: list.ids(),
                    rows: list.rows(),
                    x: rows,
                    m: 1,
                    y: &mut self.logits,
                },
                fault,
            )?,
            OutW::E4m3(w) => gpu.q8f32().enqueue_mxfp8_gemv_ids(
                stream,
                Mxfp8GemvIdsArgs {
                    w: *w,
                    ids: list.ids(),
                    rows: list.rows(),
                    x: rows,
                    m: 1,
                    y: &mut self.logits,
                },
                fault,
            )?,
            OutW::Q6K(_)
            | OutW::Q4K(_)
            | OutW::Q3K(_)
            | OutW::OneExpert { .. }
            | OutW::Nvfp4 { .. } => {
                return Err(GpuError::shape(
                    WHAT,
                    format!("no row-list launch reads a {} {HEAD_TENSOR}", out_w.ty()),
                ));
            }
        }
        list.pick(stream, &self.logits, fault)
    }

    /// Write the chain's input from the host. Synchronizing copy on the
    /// engine stream; never inside a capture.
    pub fn set_input(&mut self, gpu: &Gpu, host: &[f32]) -> Result<(), GpuError> {
        if host.len() != self.m * self.hidden {
            return Err(GpuError::shape(
                "Head::set_input",
                format!(
                    "{} values, the head takes {} rows of {}",
                    host.len(),
                    self.m,
                    self.hidden
                ),
            ));
        }
        self.x.copy_from_host(gpu.stream(), host)?;
        Ok(())
    }

    /// The chain's input buffer — the write target of the step's last launch
    /// before the head, so that launch's output lands directly in the head.
    /// Public because an architecture crate's chain writes it too.
    pub fn input_mut(&mut self) -> &mut DeviceBuffer<f32> {
        &mut self.x
    }

    /// The chain's input row as it stands (the running residual of the
    /// layers a chain has run), the read side of [`Head::input_mut`].
    pub fn input(&self) -> &DeviceBuffer<f32> {
        &self.x
    }

    /// The normed rows of the last run (the dump's `result_norm` tap; under
    /// [`HeadNorm::Mixed`] the input, `result_embd`). Blocking read;
    /// gate/debug use.
    pub fn normed_to_host(&self, gpu: &Gpu) -> Result<Vec<f32>, GpuError> {
        if let Some(h) = &self.host {
            return self.host_row(gpu, h, |normed, _| normed.to_vec());
        }
        Ok(self.normed().to_host_vec(gpu.stream())?)
    }

    /// `read` over the normed row and the logits of the input row as it stands, a host head's
    /// readback: the engine stream waited for, a raised fault refused, the row copied and
    /// projected on the host, the last launch's [`LogitMap`] applied, unless the held projection
    /// is of it.
    fn host_row<R>(
        &self,
        gpu: &Gpu,
        h: &HostHead,
        read: impl FnOnce(&[f32], &[f32]) -> R,
    ) -> Result<R, GpuError> {
        const WHAT: &str = "Head::tokens";
        let stream = gpu.stream();
        crate::host::await_done(WHAT, || stream.query())?;
        if let Some(fault) = gpu.fault_settled()? {
            return Err(GpuError::fault(WHAT, fault));
        }
        h.with_row(stream, &self.x, read)
    }

    /// The logits of `rows` token-major rows at the start of `x` (a pass's final mix), row-major,
    /// projected on the host at once, when the head is the host's ([`HOST_HEAD_ROWS`] rows at
    /// most), `map` applied to each; `None` for a card head, whose rows a caller runs through
    /// [`Head::enqueue`] (or [`Head::enqueue_mapped`]) one at a time. A caller whose head has an
    /// epilogue names it here, as the launches of the card head would. Waits for the stream and
    /// refuses a raised fault first, as the host head's readback does.
    pub fn host_logits_rows(
        &self,
        gpu: &Gpu,
        x: &DeviceBuffer<f32>,
        rows: usize,
        map: Option<LogitMap>,
    ) -> Result<Option<Vec<f32>>, GpuError> {
        const WHAT: &str = "Head::host_logits_rows";
        let Some(h) = &self.host else {
            return Ok(None);
        };
        let stream = gpu.stream();
        crate::host::await_done(WHAT, || stream.query())?;
        if let Some(fault) = gpu.fault_settled()? {
            return Err(GpuError::fault(WHAT, fault));
        }
        h.logits_rows(stream, x, rows, map).map(Some)
    }

    /// The head is read on the host: its normed rows and logits are not on the card.
    pub(crate) fn reads_on_host(&self) -> bool {
        self.host.is_some()
    }

    /// [`Head::normed_to_host`]'s rows on the card, for a launch on the
    /// engine stream that reads them where they sit.
    pub(crate) fn normed(&self) -> &DeviceBuffer<f32> {
        match &self.fin {
            Final::Rms { normed } => normed,
            Final::Mixed => &self.x,
        }
    }

    /// Copy `logits` into the lazily-allocated pinned host buffer on the
    /// stream, wait once for the copy event, and pass the host slice to `read`.
    fn read_pinned_logits<R>(
        &self,
        gpu: &Gpu,
        read: impl FnOnce(&[f32]) -> R,
    ) -> Result<R, GpuError> {
        let stream = gpu.stream();
        let mut slot = self
            .copied_logits
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let pl = match slot.as_mut() {
            Some(pl) => pl,
            None => slot.insert(PinnedLogits {
                vals: crate::tensor::pinned_zeroed(
                    stream.context(),
                    self.logits.len(),
                    "cuMemAllocHost (the logits' copy)",
                )?,
                at: stream.context().new_event_with_flags(None)?,
            }),
        };
        // SAFETY: `pl.vals` has length `self.logits.len()`; the host reads it
        // only after `pl.at` passes below, and `Head::drop` synchronizes
        // `pl.at` before freeing `pl.vals`.
        unsafe {
            self.logits
                .copy_to_pinned_host_async(stream, &mut pl.vals)?
        };
        pl.at.record(stream)?;
        crate::host::await_done("Head::logits_into_host", || pl.at.query())?;
        Ok(read(pl.vals.as_slice()))
    }

    /// The logits of the last run (`n_vocab * m` f32, `[v*m + c]`). Blocking
    /// read; gate/debug use.
    pub fn logits_to_host(&self, gpu: &Gpu) -> Result<Vec<f32>, GpuError> {
        if let Some(h) = &self.host {
            return self.host_row(gpu, h, |_, logits| logits.to_vec());
        }
        self.read_pinned_logits(gpu, <[f32]>::to_vec)
    }

    /// The logits of the last run on the card (`n_vocab * m` f32, `[v*m + c]`).
    pub(crate) fn logits(&self) -> &DeviceBuffer<f32> {
        &self.logits
    }

    /// [`Head::logits_to_host`] into `out`, which holds exactly `n_vocab * m`
    /// f32: a caller reading every token reuses one buffer. Blocking read.
    pub fn logits_into_host(&self, gpu: &Gpu, out: &mut [f32]) -> Result<(), GpuError> {
        if let Some(h) = &self.host {
            return self.host_row(gpu, h, |_, logits| {
                if out.len() != logits.len() {
                    return Err(GpuError::shape(
                        "Head::logits_into_host",
                        format!("a buffer of {} f32 for {} logits", out.len(), logits.len()),
                    ));
                }
                out.copy_from_slice(logits);
                Ok(())
            })?;
        }
        if out.len() != self.logits.len() {
            return Err(GpuError::shape(
                "Head::logits_into_host",
                format!(
                    "a buffer of {} f32 for {} logits",
                    out.len(),
                    self.logits.len()
                ),
            ));
        }
        self.read_pinned_logits(gpu, |src| out.copy_from_slice(src))
    }

    /// The argmax token of the last run's first row: a blocking read — the
    /// decode step's single synchronize-shaped retrieval. A fault raised by
    /// any launch before the argmax is [`GpuError::Fault`], not a token.
    pub fn token(&self, gpu: &Gpu) -> Result<u32, GpuError> {
        match &self.host {
            Some(h) => self.host_row(gpu, h, |_, logits| host_argmax(logits))?,
            None => self.read_pinned(gpu, |tokens| first_token("Head::tokens", tokens)),
        }
    }

    /// The readback words on the card: the `m` argmax tokens, then the fault
    /// words ([`Head::tokens`]). A step chained behind a run reads its token
    /// from word 0; a round of several runs copies them on the stream into one
    /// buffer of that layout and reads it back once ([`TokenReadback`]).
    #[must_use]
    pub fn token_words(&self) -> &DeviceBuffer<u32> {
        &self.token_out
    }

    /// Enqueue the copy of the last run's readback words to the host on the
    /// card's stream, for [`Head::copied_token`]: the readback of a run with
    /// later work queued behind it. Never inside a capture.
    pub fn copy_tokens(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        if self.host.is_some() {
            return Err(GpuError::state(
                "Head::copy_tokens",
                "readback words on the card (this head reads on the host)",
            ));
        }
        self.copied
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .send(gpu, &self.token_out)
    }

    /// The first row's argmax [`Head::copy_tokens`] copied, once the copy
    /// lands (within [`crate::host::ENGINE_BOUND`], past it
    /// [`GpuError::Stalled`]); a raised fault or a readback no argmax wrote
    /// is refused as [`Head::tokens`] refuses it.
    pub fn copied_token(&self) -> Result<u32, GpuError> {
        let rb = self.copied.lock().unwrap_or_else(PoisonError::into_inner);
        first_token("Head::copied_token", rb.read("Head::copied_token")?)
    }

    /// The tokens of the copy [`Head::copy_tokens`] enqueued last, one a row, once it has arrived; its faults as
    /// [`Head::copied_token`]'s.
    pub(crate) fn copied_tokens(&self) -> Result<Vec<u32>, GpuError> {
        let rb = self.copied.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(rb.read("Head::copied_tokens")?.to_vec())
    }

    /// Copy `token_out` into this head's pinned twin asynchronously on the
    /// stream, wait once for the copy event, verify the fault words, and pass
    /// the token slice to `read`.
    fn read_pinned<R>(
        &self,
        gpu: &Gpu,
        read: impl FnOnce(&[u32]) -> Result<R, GpuError>,
    ) -> Result<R, GpuError> {
        let mut rb = self.copied.lock().unwrap_or_else(PoisonError::into_inner);
        read(rb.fetch(gpu, &self.token_out, "Head::tokens")?)
    }

    /// The argmax tokens of the last run, one per row.
    pub fn tokens(&self, gpu: &Gpu) -> Result<Vec<u32>, GpuError> {
        match &self.host {
            Some(h) => Ok(vec![
                self.host_row(gpu, h, |_, logits| host_argmax(logits))??,
            ]),
            None => self.read_pinned(gpu, |tokens| Ok(tokens.to_vec())),
        }
    }

    /// Each head's argmax token into `out`: when reading multiple card heads,
    /// all copies are enqueued before waiting on any readback.
    pub(crate) fn read_rows(
        heads: &mut [Head],
        gpu: &Gpu,
        out: &mut [u32],
    ) -> Result<(), GpuError> {
        if heads.len() > 1 && heads.iter().all(|h| !h.reads_on_host()) {
            for head in heads.iter_mut() {
                head.copy_tokens(gpu)?;
            }
            for (o, head) in out.iter_mut().zip(heads.iter()) {
                *o = head.copied_token()?;
            }
        } else {
            for (o, head) in out.iter_mut().zip(heads.iter()) {
                *o = head.token(gpu)?;
            }
        }
        Ok(())
    }
}

/// The tokens of `words`, a buffer laid out as a head's argmax words
/// ([`Head::token_words`]), through a twin of its own: a test's read.
#[cfg(test)]
pub(crate) fn read_tokens(gpu: &Gpu, words: &DeviceBuffer<u32>) -> Result<Vec<u32>, GpuError> {
    let mut twin = TokenReadback::new(gpu, words.len())?;
    Ok(twin.fetch(gpu, words, "Head::tokens")?.to_vec())
}

impl Drop for Head {
    fn drop(&mut self) {
        // The pinned twins outlive any copy still writing them. A failure on the
        // drop path is unreportable and ignored.
        let rb = self
            .copied
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        let _ = rb.at.synchronize();
        if let Some(pl) = self
            .copied_logits
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
        {
            let _ = pl.at.synchronize();
        }
    }
}

/// One rank's pick over its part of the vocabulary: `id`, the card's argmax
/// of `logits` (one row), with its value, as `(value, id)` with `id` counted
/// from `vocab_at`, the part's first id in the whole vocabulary. An id past
/// the row, or past `u32` from `vocab_at`, is refused by name.
pub fn local_pick(logits: &[f32], id: u32, vocab_at: u32) -> Result<(f32, u32), GpuError> {
    const WHAT: &str = "head::local_pick";
    let v = *logits.get(id as usize).ok_or_else(|| {
        GpuError::shape(WHAT, format!("pick {id} past the row's {}", logits.len()))
    })?;
    let at = vocab_at
        .checked_add(id)
        .ok_or_else(|| GpuError::shape(WHAT, format!("pick {id} from {vocab_at} past u32")))?;
    Ok((v, at))
}

/// The step's token from every rank's pick `(value, id)`, `id` in the whole
/// vocabulary: the largest value, and of equal values the lowest id, which is
/// the one-card argmax's rule (the first index of the largest value) over the
/// ranks' parts in vocabulary order. No pick, and a value that is not finite
/// (a part's argmax refuses one), are refused by name.
pub fn merge(picks: &[(f32, u32)]) -> Result<u32, GpuError> {
    const WHAT: &str = "head::merge";
    let mut best: Option<(f32, u32)> = None;
    for &(v, id) in picks {
        if !v.is_finite() {
            return Err(GpuError::shape(WHAT, format!("a pick of {v} at id {id}")));
        }
        best = match best {
            Some((bv, bid)) if bv > v || (bv == v && bid < id) => Some((bv, bid)),
            _ => Some((v, id)),
        };
    }
    best.map(|(_, id)| id)
        .ok_or_else(|| GpuError::shape(WHAT, "no rank's pick"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fault::{FAULT_NONE, FaultSite};
    use gguf::Split;
    use gguf::quant::{GgmlType, dequant_row};
    use gguf::write::{Layout, TensorDecl, Writer};

    /// Next value of a xorshift64 stream.
    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// `rows` rows of `k` values of `ty` as the file's block bytes: random
    /// codes, and each block's f16 fields, at the bytes `halves`, small and
    /// finite, so no dot is NaN or infinite.
    fn block_rows((ty, halves): (GgmlType, &[usize]), rows: usize, k: usize) -> Vec<u8> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let bb = ty.type_size().expect("a sized type") as usize;
        let values = ty.blck_size().expect("a block type") as usize;
        let mut out = vec![0u8; rows * (k / values) * bb];
        for block in out.chunks_exact_mut(bb) {
            for chunk in block.chunks_mut(8) {
                let v = next(&mut state).to_le_bytes();
                chunk.copy_from_slice(&v[..chunk.len()]);
            }
            for &at in halves {
                let (exp, mant) = (5 + next(&mut state) % 4, next(&mut state) & 0x3ff);
                let bits = u16::try_from(exp << 10 | mant).expect("an f16");
                block[at..at + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        out
    }

    /// An `output.weight` of each type whose rows the head reads as the file's
    /// blocks: the token-major Q5_K, IQ3_S and IQ4_XS, the row-major Q3_K, Q4_K
    /// and Q6_K, and Q8_0 and BF16 over the f32 rows. Mutants: the last turn of a
    /// head past eight rows left out (red at ten rows, rows 8 and 9); each turn's
    /// columns written from the first one's place (red at ten rows, row 0).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_head_of_each_block_type_projects_the_rows_it_reads() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        for ty in [
            (GgmlType::Q5_K, [0usize, 2].as_slice()),
            (GgmlType::Q3_K, &[108]),
            (GgmlType::IQ3_S, &[0]),
            (GgmlType::IQ4_XS, &[0]),
            (GgmlType::Q4_K, &[0, 2]),
            (GgmlType::Q6_K, &[208]),
            (GgmlType::Q8_0, &[0]),
            (GgmlType::BF16, &[0]),
        ] {
            head_projects_the_rows_it_reads(&gpu, ty);
        }
    }

    /// Each logit is the host's dot of the dequantized row with the normed
    /// input, within the q8_1 rounding of that input, and the argmax is the
    /// card's own logits' maximum; a head of three, ten and sixteen rows is the
    /// one-row head's rows, its projection one launch or two in turn.
    fn head_projects_the_rows_it_reads(gpu: &Gpu, (ty, halves): (GgmlType, &[usize])) {
        const K: usize = 512;
        const N_VOCAB: usize = 600;
        let rows = block_rows((ty, halves), N_VOCAB, K);
        let gain: Vec<u8> = (0..K).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        let path = write_file(
            &format!("{ty}-head"),
            &[
                (HEAD_TENSOR, vec![K as u64, N_VOCAB as u64], ty, &rows),
                (&output_norm(), vec![K as u64], GgmlType::F32, &gain),
            ],
        );
        let dir = path.parent().expect("the file's directory").to_path_buf();
        let split = Split::open(&path).expect("the file opens");
        let w = Weights::load_where(gpu.stream(), &split, |_| true).expect("resident");
        let _ = std::fs::remove_dir_all(&dir);

        let mut head = Head::new(gpu, &w, 1e-6).unwrap_or_else(|e| panic!("a {ty} head: {e}"));
        assert_eq!((head.hidden(), head.n_vocab()), (K, N_VOCAB));
        let x: Vec<f32> = (0..K)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
            .collect();
        head.set_input(gpu, &x).expect("the input");
        head.enqueue(gpu, &w).expect("the head");
        let normed = head.normed_to_host(gpu).expect("the normed row");
        let logits = head.logits_to_host(gpu).expect("the logits");
        assert_eq!(logits.len(), N_VOCAB);
        let row_bytes = rows.len() / N_VOCAB;
        let mut wv = vec![0.0f32; K];
        for (r, &got) in logits.iter().enumerate() {
            dequant_row(ty, &rows[r * row_bytes..(r + 1) * row_bytes], &mut wv)
                .expect("a row of the type");
            let terms = wv
                .iter()
                .zip(&normed)
                .map(|(&a, &b)| f64::from(a) * f64::from(b));
            let want: f64 = terms.clone().sum();
            let scale = terms.map(|t| t * t).sum::<f64>().sqrt();
            assert!(
                (f64::from(got) - want).abs() <= 0.03 * scale + 1e-6,
                "{ty} row {r}: the card's {got}, the host's {want} (the row's own scale {scale})"
            );
        }
        let best = (0..N_VOCAB)
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .expect("a vocabulary");
        assert_eq!(head.token(gpu).expect("the token") as usize, best);

        for m in [3, 10, MAX_HEAD_ROWS] {
            rows_are_the_one_row_heads(gpu, &w, (ty, m), &mut head);
        }
    }

    /// A head of `m` rows over `w`: row `c`'s logits and token are the one-row head `head`'s on that
    /// row, bit for bit (a token-major gemv's columns, and any gemv's past its launch's rows, reach the
    /// argmax's layout by a copy).
    fn rows_are_the_one_row_heads(
        gpu: &Gpu,
        w: &Weights,
        (ty, m): (GgmlType, usize),
        head: &mut Head,
    ) {
        let (k, n_vocab) = (head.hidden(), head.n_vocab());
        let inputs: Vec<Vec<f32>> = (0..m)
            .map(|c| {
                (0..k)
                    .map(|i| (((i + 7 * c) * 37 % 101) as f32 - 50.0 + c as f32) / 25.0)
                    .collect()
            })
            .collect();
        let mut multi = Head::with_m(gpu, w, 1e-6, m)
            .unwrap_or_else(|e| panic!("a {ty} head of {m} rows: {e}"));
        multi.set_input(gpu, &inputs.concat()).expect("the rows");
        multi.enqueue(gpu, w).expect("the head of the rows");
        let got = multi.logits_to_host(gpu).expect("the logits");
        let tokens = multi.tokens(gpu).expect("the tokens");
        assert_eq!((got.len(), tokens.len()), (m * n_vocab, m));
        for (c, input) in inputs.iter().enumerate() {
            head.set_input(gpu, input).expect("the input");
            head.enqueue(gpu, w).expect("the head");
            let want = head.logits_to_host(gpu).expect("the logits");
            for (v, &w1) in want.iter().enumerate() {
                assert_eq!(
                    got[v * m + c].to_bits(),
                    w1.to_bits(),
                    "{ty} row {c}, logit {v}: the head of {m} rows, the one-row head's"
                );
            }
            assert_eq!(
                tokens[c],
                head.token(gpu).expect("the token"),
                "{ty} row {c} of {m}"
            );
        }
    }

    /// A one-expert head's buffers are its planned part's at every row count of the interleaved form,
    /// whichever form the card reads, and at one past it, at a width that form fits and at the one it
    /// does not at two rows.
    /// Mutant: the head's form through `Q8Cols::new` (refused by name at three rows of 512 values).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_one_expert_heads_buffers_are_its_planned_part() {
        const N_VOCAB: usize = 600;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        for (ty, k) in [
            (GgmlType::Q5_K, 512),
            (GgmlType::Q5_K, 1_024),
            (GgmlType::IQ3_S, 1_024),
            (GgmlType::IQ4_XS, 2_560),
        ] {
            let rows = block_rows((ty, &[0]), N_VOCAB, k);
            let gain: Vec<u8> = (0..k).flat_map(|_| 1.0f32.to_le_bytes()).collect();
            let path = write_file(
                &format!("{ty}-{k}-planned-head"),
                &[
                    (HEAD_TENSOR, vec![k as u64, N_VOCAB as u64], ty, &rows),
                    (&output_norm(), vec![k as u64], GgmlType::F32, &gain),
                ],
            );
            let split = Split::open(&path).expect("the file opens");
            let w = Weights::load_where(gpu.stream(), &split, |_| true).expect("resident");
            let _ = std::fs::remove_dir_all(path.parent().expect("the file's directory"));
            for m in 1..=cols4::MOST_COLS + 1 {
                let head = Head::with_m(&gpu, &w, 1e-6, m).expect("a head");
                head.check_planned(&w, HeadNorm::Rms, HeadLayout::One, m)
                    .unwrap_or_else(|e| panic!("{ty}, {m} rows of {k} values: {e}"));
            }
        }
    }

    /// The Muse family's logit epilogue on an NVFP4 head, at one row and at three: each logit
    /// is `cap · tanh(scale · x / cap)` of the projection's own logit `x` (the plain head's, bit
    /// for bit the same projection), within the device `tanh`'s rounding, and the argmax reads
    /// the capped logits. The tensor's scale puts the scaled logits across the cap's knee, so a
    /// head that skips the epilogue, scales without capping or caps without scaling reads far
    /// off. Mutant: the epilogue over `n_vocab` logits, not `n_vocab · m` (red at three rows).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_an_nvfp4_head_applies_the_scale_and_softcap_epilogue() {
        use crate::test_gguf::{f32_tensor, nvfp4_random_scales, nvfp4_tensors};
        const K: usize = 256;
        const N_VOCAB: usize = 640;
        // A logit's rms is ~48 at a tensor scale of one (256 terms of a code's ~3 rms by a unit
        // normed value), so at 1.25 and the multiplier below the scaled logits have an rms near 12
        // against the cap's 20.
        const OUT_SCALE: f32 = 1.25;
        const MULT: f32 = 0.196_116_14;
        const CAP: f32 = 20.0;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let mut tensors = nvfp4_tensors(
            "output",
            (N_VOCAB, K),
            // Scale bytes in one octave (0x30..0x38), so a logit's spread is a few tens before the
            // tensor's scale.
            nvfp4_random_scales(
                N_VOCAB,
                K,
                &mut crate::test_gguf::Rng(0x2545_f491_4f6c_dd1d),
                0x30..0x38,
            ),
            OUT_SCALE,
        )
        .to_vec();
        tensors.push(f32_tensor(&output_norm(), &vec![1.0f32; K]));
        let path = crate::test_gguf::write_file("nvfp4-head-softcap", &tensors);
        let dir = path.parent().expect("the file's directory").to_path_buf();
        let split = Split::open(&path).expect("the file opens");
        let w = Weights::load_where(gpu.stream(), &split, |_| true).expect("resident");
        let _ = std::fs::remove_dir_all(&dir);

        // The rows in turn past one gemv's, by the site's launch over the q8_1 rows.
        let mut one = Head::with_m(&gpu, &w, 1e-6, 1).expect("an NVFP4 head");
        for m in [3, 10, MAX_HEAD_ROWS] {
            rows_are_the_one_row_heads(&gpu, &w, (GgmlType::NVFP4, m), &mut one);
        }

        for m in [1usize, 3] {
            let x: Vec<f32> = (0..m * K)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
                .collect();
            let mut plain = Head::with_m(&gpu, &w, 1e-6, m).expect("an NVFP4 head");
            plain.set_input(&gpu, &x).expect("the input");
            plain.enqueue(&gpu, &w).expect("the head");
            let raw = plain.logits_to_host(&gpu).expect("the logits");

            let mut capped = Head::with_m(&gpu, &w, 1e-6, m).expect("an NVFP4 head");
            capped.set_input(&gpu, &x).expect("the input");
            capped
                .enqueue_softcapped(&gpu, &w, (MULT, CAP))
                .expect("the capped head");
            let got = capped.logits_to_host(&gpu).expect("the capped logits");
            assert_eq!(got.len(), m * N_VOCAB);
            let (mut worst, mut knee) = (0.0f64, 0usize);
            for (i, (&g, &r)) in got.iter().zip(&raw).enumerate() {
                let scaled = f64::from(r) * f64::from(MULT);
                let want = f64::from(CAP) * (scaled / f64::from(CAP)).tanh();
                let err = (f64::from(g) - want).abs();
                worst = worst.max(err / (want.abs() + 1e-3));
                assert!(
                    err <= 2e-6 * want.abs() + 1e-6,
                    "m {m} logit {i}: the card's {g}, cap·tanh(scale·{r}/cap) = {want}"
                );
                knee += usize::from(scaled.abs() > 0.5 * f64::from(CAP));
            }
            // A fifth of the logits or more sit past the cap's half, where tanh is far from the line.
            assert!(
                knee * 5 >= got.len(),
                "m {m}: {knee} of {} logits past the knee",
                got.len()
            );
            let tokens = capped.tokens(&gpu).expect("the tokens");
            for (c, &t) in tokens.iter().enumerate() {
                let best = (0..N_VOCAB)
                    .max_by(|&a, &b| got[a * m + c].total_cmp(&got[b * m + c]).then(b.cmp(&a)))
                    .expect("a vocabulary");
                assert_eq!(t as usize, best, "m {m} row {c}");
            }
            eprintln!(
                "m {m}: worst relative error of the epilogue {worst:.3e}, {knee} logits past the knee"
            );
        }
    }

    /// The readback's seeded (0, 0) pair is an unwritten readback, not a
    /// fault: the error names the state, with no device fault in it.
    #[test]
    fn an_unwritten_readback_pair_is_a_state_error_not_a_fault() {
        let err = refuse_readback_fault(0, 0).unwrap_err();
        assert!(
            matches!(err, GpuError::State { .. }),
            "want a state error for the unwritten pair, got {err:?}"
        );
        assert_eq!(
            err.to_string(),
            "Head::tokens: the head's readback was never written: no argmax launched for this row"
        );
    }

    /// A raised pair still refuses as the fault it names, and a clean word
    /// passes.
    #[test]
    fn a_raised_readback_pair_still_refuses_as_its_fault() {
        let fault = Fault::at(3, FaultSite::CachePos);
        match refuse_readback_fault(fault.word(), fault.sites) {
            Err(GpuError::Fault { fault: raised, .. }) => assert_eq!(raised, fault),
            other => panic!("want the raised fault, got {other:?}"),
        }
        assert!(refuse_readback_fault(FAULT_NONE, 0).is_ok());
    }

    /// Bytes of one Q6_K super-block.
    const Q6K_BLOCK: usize = 210;

    /// `rows` rows of `k` values of Q6_K as the file's block bytes: random codes and scales, and
    /// each block's `d` (its last two bytes) a small finite f16, so no dot is NaN or infinite.
    fn q6k_rows(rows: usize, k: usize) -> Vec<u8> {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut out = vec![0u8; rows * (k / 256) * Q6K_BLOCK];
        for block in out.as_chunks_mut::<Q6K_BLOCK>().0 {
            for chunk in block[..Q6K_BLOCK - 2].chunks_mut(8) {
                let v = next(&mut state).to_le_bytes();
                chunk.copy_from_slice(&v[..chunk.len()]);
            }
            let (exp, mant) = (5 + next(&mut state) % 4, next(&mut state) & 0x3ff);
            let bits = u16::try_from(exp << 10 | mant).expect("an f16");
            block[Q6K_BLOCK - 2..].copy_from_slice(&bits.to_le_bytes());
        }
        out
    }

    /// A GGUF file of `tensors` (name, dims, type, bytes) in a fresh temp directory: the file's
    /// path, whose parent the caller removes.
    fn write_file(tag: &str, tensors: &[(&str, Vec<u64>, GgmlType, &[u8])]) -> std::path::PathBuf {
        let decls: Vec<TensorDecl> = tensors
            .iter()
            .map(|(name, dims, ty, bytes)| TensorDecl {
                name: (*name).to_string(),
                dims: dims.clone(),
                type_id: ty.as_u32(),
                nbytes: bytes.len() as u64,
            })
            .collect();
        let dir = std::env::temp_dir().join(format!("bloomery-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a temp dir");
        let path = dir.join("head.gguf");
        let layout = Layout::new(&[], decls.clone()).expect("a layout");
        let file = std::io::BufWriter::new(std::fs::File::create(&path).expect("the file"));
        let mut writer = Writer::new(file, layout).expect("a writer");
        for (decl, (_, _, _, bytes)) in decls.iter().zip(tensors) {
            writer.tensor(&decl.name, bytes).expect("a tensor");
        }
        writer.finish().expect("a finished file");
        path
    }

    /// A host head reads the rows it is handed: the normed row is the input scaled by the gain
    /// and the rms (the gain applied), each logit is the dot of the dequantized Q6_K row with
    /// that row within the q8 rounding of the activation, the token is the first largest logit,
    /// and the card holds no readback words to copy.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_host_head_projects_the_rows_it_reads() {
        const K: usize = 512;
        const N_VOCAB: usize = 600;
        const EPS: f32 = 1e-6;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let rows = q6k_rows(N_VOCAB, K);
        let gain: Vec<f32> = (0..K).map(|i| 0.5 + (i % 7) as f32 / 10.0).collect();
        let gain_bytes: Vec<u8> = gain.iter().flat_map(|g| g.to_le_bytes()).collect();
        let path = write_file(
            "host-head",
            &[
                (
                    HEAD_TENSOR,
                    vec![K as u64, N_VOCAB as u64],
                    GgmlType::Q6_K,
                    &rows,
                ),
                (
                    "output_norm.weight",
                    vec![K as u64],
                    GgmlType::F32,
                    &gain_bytes,
                ),
            ],
        );
        let split = Arc::new(Split::open(&path).expect("the file opens"));
        let w = Weights::load_where(gpu.stream(), &split, |n| n == output_norm())
            .expect("the gain resident");
        let host = HostHead::open(Arc::clone(&split), EPS).expect("a host head");
        let mut head = Head::host(&gpu, host).expect("a host head");
        assert_eq!(
            (head.hidden(), head.n_vocab()),
            (K, N_VOCAB),
            "the host head takes its width from the gain and its vocabulary from the rows"
        );
        let x: Vec<f32> = (0..K)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
            .collect();
        head.set_input(&gpu, &x).expect("the input");
        head.enqueue(&gpu, &w).expect("the head launches nothing");

        let normed = head.normed_to_host(&gpu).expect("the normed row");
        let mean_sq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / K as f64;
        let inv = 1.0 / (mean_sq + f64::from(EPS)).sqrt();
        for i in 0..K {
            let want = f64::from(x[i]) * f64::from(gain[i]) * inv;
            assert!(
                (f64::from(normed[i]) - want).abs() <= 1e-5 * want.abs().max(1.0),
                "normed[{i}] is {}, the gain-scaled row is {want}",
                normed[i]
            );
        }
        let logits = head.logits_to_host(&gpu).expect("the logits");
        assert_eq!(
            logits.len(),
            N_VOCAB,
            "one logit a row of the file's output tensor"
        );
        let row_bytes = K / 256 * Q6K_BLOCK;
        let mut wv = vec![0.0f32; K];
        for (r, &got) in logits.iter().enumerate() {
            dequant_row(
                GgmlType::Q6_K,
                &rows[r * row_bytes..(r + 1) * row_bytes],
                &mut wv,
            )
            .expect("a Q6_K row");
            let terms = wv
                .iter()
                .zip(&normed)
                .map(|(&a, &b)| f64::from(a) * f64::from(b));
            let want: f64 = terms.clone().sum();
            let scale = terms.map(|t| t * t).sum::<f64>().sqrt();
            assert!(
                (f64::from(got) - want).abs() <= 0.03 * scale + 1e-6,
                "row {r}: the host's {got}, the dequantized dot {want} (the row's own scale {scale})"
            );
        }
        let best = (0..N_VOCAB).fold(0, |b, i| if logits[i] > logits[b] { i } else { b });
        assert_eq!(
            head.token(&gpu).expect("the token") as usize,
            best,
            "the token is the first largest logit of the row the host read back"
        );
        assert_eq!(
            head.tokens(&gpu).expect("the tokens"),
            vec![best as u32],
            "a one-row head has one token, the same pick"
        );
        assert!(
            head.copy_tokens(&gpu).is_err(),
            "a host head has no readback words on the card"
        );
        let _ = std::fs::remove_dir_all(path.parent().expect("the temp dir"));
    }

    /// A Q6_K host head over `n_vocab` random rows of width `k` (a unit gain), the weights holding
    /// the gain beside it, and the file's path for the caller to remove.
    fn host_head_of(
        gpu: &Gpu,
        tag: &str,
        (k, n_vocab): (usize, usize),
    ) -> (Head, Weights, std::path::PathBuf) {
        let rows = q6k_rows(n_vocab, k);
        let gain_bytes: Vec<u8> = vec![1.0f32; k]
            .iter()
            .flat_map(|g| g.to_le_bytes())
            .collect();
        let path = write_file(
            tag,
            &[
                (
                    HEAD_TENSOR,
                    vec![k as u64, n_vocab as u64],
                    GgmlType::Q6_K,
                    &rows,
                ),
                (
                    "output_norm.weight",
                    vec![k as u64],
                    GgmlType::F32,
                    &gain_bytes,
                ),
            ],
        );
        let split = Arc::new(Split::open(&path).expect("the file opens"));
        let w = Weights::load_where(gpu.stream(), &split, |n| n == output_norm())
            .expect("the gain resident");
        let host = HostHead::open(Arc::clone(&split), 1e-6).expect("a host head");
        (Head::host(gpu, host).expect("a host head"), w, path)
    }

    /// The input row the host head tests read: the fixture's plain head over it, its logits, and a
    /// cap at 0.6 of their rms, which puts logits scaled by 0.75 at 1.25 caps rms.
    fn host_head_logits(head: &mut Head, gpu: &Gpu, w: &Weights, k: usize) -> (Vec<f32>, f32) {
        let x: Vec<f32> = (0..k)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
            .collect();
        head.set_input(gpu, &x).expect("the input");
        head.enqueue(gpu, w).expect("the plain host head");
        let raw = head.logits_to_host(gpu).expect("the raw logits");
        let rms =
            (raw.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / raw.len() as f64).sqrt();
        (raw, (0.6 * rms) as f32)
    }

    /// A host head reads its logits back on the host, so the scale and the softcap of
    /// [`Head::enqueue_softcapped`] run on the logits it projects: each is `cap · tanh(scale · x /
    /// cap)` of the plain head's own logit `x`, within the host `tanh`'s rounding, the cap set
    /// from the raw logits' spread so a fifth of them or more sit past its knee (a head that
    /// hands the sampler the raw logits reads far off). The logits are asserted, not the token:
    /// the softcap keeps the order, and a token is the same with or without it. Mutant: the
    /// epilogue dropped on the host (red at the first capped logit).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_host_head_applies_the_scale_and_softcap_epilogue() {
        const K: usize = 256;
        const N_VOCAB: usize = 640;
        const SCALE: f32 = 0.75;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let (mut head, w, path) = host_head_of(&gpu, "host-head-epilogue", (K, N_VOCAB));
        assert!(head.reads_on_host());
        let (raw, cap) = host_head_logits(&mut head, &gpu, &w, K);

        head.enqueue_softcapped(&gpu, &w, (SCALE, cap))
            .expect("the capped host head");
        let got = head.logits_to_host(&gpu).expect("the capped logits");
        assert_eq!(got.len(), N_VOCAB);
        let mut knee = 0usize;
        for (i, (&g, &r)) in got.iter().zip(&raw).enumerate() {
            let scaled = f64::from(r) * f64::from(SCALE);
            let want = f64::from(cap) * (scaled / f64::from(cap)).tanh();
            assert!(
                (f64::from(g) - want).abs() <= 2e-6 * want.abs() + 1e-6,
                "logit {i}: the host's {g}, cap·tanh(scale·{r}/cap) = {want}"
            );
            knee += usize::from(scaled.abs() > 0.5 * f64::from(cap));
        }
        assert!(
            knee * 5 >= N_VOCAB,
            "{knee} of {N_VOCAB} logits past the knee: the cap does not tell the epilogue from none"
        );
        let best = (0..N_VOCAB).fold(0, |b, i| if got[i] > got[b] { i } else { b });
        assert_eq!(
            head.token(&gpu).expect("the token") as usize,
            best,
            "the token is the first largest of the capped logits"
        );
        let _ = std::fs::remove_dir_all(path.parent().expect("the temp dir"));
    }

    /// The host head holds its readback by the input row, so a launch that changes the epilogue
    /// over the same row ends the hold: raw, then capped, on one head and one row, reads the
    /// capped logits the second time. Mutant: `set_map` leaving the readback held (red here).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_host_head_reads_a_new_epilogue_over_the_row_it_holds() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let (mut head, w, path) = host_head_of(&gpu, "host-head-held-map", (256, 640));
        let (raw, cap) = host_head_logits(&mut head, &gpu, &w, 256);
        head.enqueue_softcapped(&gpu, &w, (1.0, cap))
            .expect("the capped host head");
        let got = head.logits_to_host(&gpu).expect("the capped logits");
        let moved = got
            .iter()
            .zip(&raw)
            .filter(|(g, r)| (*g - *r).abs() > 1e-3)
            .count();
        assert!(
            moved * 5 >= raw.len(),
            "{moved} of {} logits moved: the capped read answered with the held raw logits",
            raw.len()
        );
        let _ = std::fs::remove_dir_all(path.parent().expect("the temp dir"));
    }

    /// A plain launch ends the epilogue of an earlier one: capped, then plain, on one head and one
    /// row, reads the first read's raw logits again, bit for bit. Mutant: a plain launch that
    /// leaves the stored epilogue (red here).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_plain_launch_ends_a_host_heads_epilogue() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let (mut head, w, path) = host_head_of(&gpu, "host-head-plain-after", (256, 640));
        let (raw, cap) = host_head_logits(&mut head, &gpu, &w, 256);
        head.enqueue_softcapped(&gpu, &w, (1.0, cap))
            .expect("the capped host head");
        let _ = head.logits_to_host(&gpu).expect("the capped logits");
        head.enqueue(&gpu, &w).expect("the plain host head again");
        let again = head.logits_to_host(&gpu).expect("the raw logits again");
        assert!(
            again
                .iter()
                .zip(&raw)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "a plain launch after a capped one reads the raw logits, the first read's bit for bit"
        );
        let _ = std::fs::remove_dir_all(path.parent().expect("the temp dir"));
    }

    /// A host head's batch of rows ([`Head::host_logits_rows`]) applies the epilogue it is handed
    /// to every logit once: the capped batch is the plain batch's logits through
    /// [`LogitMap::apply_host`], bit for bit, and a fifth of them or more moved. Mutant: the map
    /// ignored in `HostHead::logits_rows` (red at the capped batch).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_host_heads_row_batch_applies_the_epilogue_it_is_handed() {
        const K: usize = 256;
        const N_VOCAB: usize = 640;
        const ROWS: usize = 3;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let (mut head, w, path) = host_head_of(&gpu, "host-head-rows", (K, N_VOCAB));
        let (_, cap) = host_head_logits(&mut head, &gpu, &w, K);
        let x: Vec<f32> = (0..ROWS * K)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
            .collect();
        let rows = DeviceBuffer::from_host(gpu.stream(), &x).expect("the rows on the card");
        let map = LogitMap::scaled_softcap(0.75, cap).expect("a map");
        let batch = |map: Option<LogitMap>| {
            head.host_logits_rows(&gpu, &rows, ROWS, map)
                .expect("the rows")
                .expect("a host head")
        };
        let plain = batch(None);
        let capped = batch(Some(map));
        assert_eq!(
            (plain.len(), capped.len()),
            (ROWS * N_VOCAB, ROWS * N_VOCAB)
        );
        let mut want = plain.clone();
        map.apply_host(&mut want);
        assert!(
            capped
                .iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "the capped batch is the plain batch through the map, every row"
        );
        let moved = capped
            .iter()
            .zip(&plain)
            .filter(|(c, p)| (*c - *p).abs() > 1e-3)
            .count();
        assert!(
            moved * 5 >= capped.len(),
            "{moved} of {} logits moved: the batch answered with the raw logits",
            capped.len()
        );
        let _ = std::fs::remove_dir_all(path.parent().expect("the temp dir"));
    }

    /// A host head runs no device closure: [`Head::enqueue_with_epilogue`] on one is refused by
    /// name, not answered with the raw logits. Mutant: the early `Ok(())` for a host head.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_host_head_refuses_a_device_epilogue_by_name() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let (mut head, w, path) = host_head_of(&gpu, "host-head-closure", (256, 8));
        assert!(head.reads_on_host());
        let err = head
            .enqueue_with_epilogue(&gpu, &w, |_| Ok(()))
            .expect_err("a host head runs no device epilogue")
            .to_string();
        assert!(
            err.contains("Head::enqueue_with_epilogue") && err.contains("host"),
            "{err}"
        );
        let _ = std::fs::remove_dir_all(path.parent().expect("the temp dir"));
    }

    /// A [`LogitMap`] on host logits is the scale and then the softcap, in that order (the card's
    /// two launches), each logit `cap · tanh(scale · x / cap)` within the host `tanh`'s rounding; the
    /// softcap alone is the same with no scale; and a scale or cap that is not finite and nonzero
    /// is refused by name when the map is made, as the kernels refuse it. Mutants: the softcap
    /// before the scale (red at the scaled map's first logit past the knee), the scale ignored.
    #[test]
    fn a_logit_map_scales_then_caps_and_refuses_what_the_card_refuses() {
        let raw = [-90.0f32, -40.0, -12.0, -1.5, 0.0, 0.7, 6.0, 12.0, 90.0];
        let (scale, cap) = (0.25f32, 3.0f32);
        let check = |map: LogitMap, scale: f64| {
            let mut got = raw;
            map.apply_host(&mut got);
            for (&g, &r) in got.iter().zip(&raw) {
                let want = f64::from(cap) * (f64::from(r) * scale / f64::from(cap)).tanh();
                assert!(
                    (f64::from(g) - want).abs() <= 2e-6 * want.abs() + 1e-7,
                    "{map:?}: {r} maps to {g}, cap·tanh(scale·x/cap) = {want}"
                );
            }
            got
        };
        let capped = check(LogitMap::softcap(cap).expect("a softcap"), 1.0);
        let scaled = check(
            LogitMap::scaled_softcap(scale, cap).expect("a scaled softcap"),
            f64::from(scale),
        );
        assert!(
            capped.iter().zip(&scaled).any(|(a, b)| (a - b).abs() > 0.1),
            "the scale moves the capped logits: {capped:?} against {scaled:?}"
        );
        for bad in [0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for err in [
                LogitMap::softcap(bad).expect_err("a cap").to_string(),
                LogitMap::scaled_softcap(scale, bad)
                    .expect_err("a cap")
                    .to_string(),
            ] {
                assert!(
                    err.contains("softcap") && err.contains("finite and nonzero"),
                    "{bad}: {err}"
                );
            }
            let err = LogitMap::scaled_softcap(bad, cap)
                .expect_err("a scale")
                .to_string();
            assert!(
                err.contains("scale") && err.contains("finite and nonzero"),
                "{bad}: {err}"
            );
        }
    }

    /// The host head's argmax is the first index of the largest logit, ties included, and a
    /// logit that is not finite is refused by name rather than ranked.
    #[test]
    fn the_host_argmax_is_the_first_largest_and_refuses_a_non_finite_logit() {
        assert_eq!(
            host_argmax(&[1.0, 3.0, 2.0, 3.0, -1.0]).unwrap(),
            1,
            "the first of two equal maxima wins"
        );
        assert_eq!(
            host_argmax(&[-4.0, -2.0, -3.0, -2.0]).unwrap(),
            1,
            "an all-negative row ranks by value, ties to the first"
        );
        assert_eq!(
            host_argmax(&[0.0; 5]).unwrap(),
            0,
            "a flat row is a tie of every index, the first wins"
        );
        assert_eq!(
            host_argmax(&[7.0]).unwrap(),
            0,
            "a one-logit row has one index to name"
        );
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = host_argmax(&[1.0, bad, 2.0]).unwrap_err().to_string();
            assert!(
                err.contains("logit 1") && err.contains("non-finite"),
                "{bad} must be refused naming its index and that it is not finite: {err}"
            );
        }
        assert!(
            host_argmax(&[]).is_err(),
            "an empty row has no largest logit to name"
        );
    }

    /// A host head of a file that lacks a tensor or whose tensors disagree on the width is
    /// refused by name at the open, not at the first token.
    #[test]
    fn a_host_head_of_a_file_without_its_tensors_is_refused_by_name() {
        const K: usize = 256;
        let rows = q6k_rows(8, K);
        let gain = vec![0u8; 4 * K];
        let short = vec![0u8; 4 * (K / 2)];
        let head = |k: u64| (HEAD_TENSOR, vec![k, 8], GgmlType::Q6_K, rows.as_slice());
        let open = |tag: &str, tensors: &[(&str, Vec<u64>, GgmlType, &[u8])]| {
            let path = write_file(tag, tensors);
            let split = Arc::new(Split::open(&path).expect("the file opens"));
            let err = HostHead::open(split, 1e-6).err().map(|e| e.to_string());
            let _ = std::fs::remove_dir_all(path.parent().expect("the temp dir"));
            err
        };
        let no_gain = open("host-head-no-gain", &[head(K as u64)]).expect("a refusal");
        assert!(
            no_gain.contains("output_norm.weight") && no_gain.contains("in the file"),
            "a file without the gain is refused naming it and where it was looked for: {no_gain}"
        );
        let no_out = open(
            "host-head-no-out",
            &[("output_norm.weight", vec![K as u64], GgmlType::F32, &gain)],
        )
        .expect("a refusal");
        assert!(
            no_out.contains(HEAD_TENSOR),
            "a file without the output rows is refused naming them: {no_out}"
        );
        let wide = open(
            "host-head-wide",
            &[
                head(K as u64),
                (
                    "output_norm.weight",
                    vec![(K / 2) as u64],
                    GgmlType::F32,
                    &short,
                ),
            ],
        )
        .expect("a refusal");
        assert!(
            wide.contains(&format!("{K} values wide"))
                && wide.contains(&format!("gain is {}", K / 2)),
            "a gain of another width than the rows is refused naming both widths: {wide}"
        );
        let whole = open(
            "host-head-whole",
            &[
                head(K as u64),
                ("output_norm.weight", vec![K as u64], GgmlType::F32, &gain),
            ],
        );
        assert!(whole.is_none(), "a whole head opens: {whole:?}");
    }

    /// The merge of every split of a row into N = 1, 2 and 4 parts, each part's pick its
    /// [`super::local_pick`], is the row's first index of its largest value, ties across parts and
    /// within one included, whatever order the picks come in; no pick and a pick that is not
    /// finite are refused.
    #[test]
    fn the_merge_of_local_picks_is_the_whole_rows_argmax() {
        use super::{local_pick, merge};
        let rows: [&[f32]; 4] = [
            &[1.0, 3.0, 2.0, 3.0, 0.5, -1.0, 3.0, 2.5],
            &[-4.0, -2.0, -3.0, -2.0, -9.0, -2.5, -7.0, -8.0],
            &[0.0; 8],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 7.0],
        ];
        // The one-card argmax: the first index of the largest value.
        let argmax = |row: &[f32]| {
            row.iter()
                .enumerate()
                .fold(0, |b, (i, &x)| if x > row[b] { i } else { b }) as u32
        };
        for row in rows {
            let want = argmax(row);
            for n in [1usize, 2, 4] {
                let part = row.len() / n;
                let mut picks: Vec<(f32, u32)> = row
                    .chunks(part)
                    .enumerate()
                    .map(|(r, c)| local_pick(c, argmax(c), (r * part) as u32).unwrap())
                    .collect();
                assert_eq!(merge(&picks).unwrap(), want, "{row:?} in {n} parts");
                picks.reverse();
                assert_eq!(
                    merge(&picks).unwrap(),
                    want,
                    "{row:?} in {n} parts, reversed"
                );
            }
        }
        assert!(local_pick(&[], 0, 0).is_err() && local_pick(&[1.0], 1, 0).is_err());
        assert!(
            local_pick(&[1.0], 0, u32::MAX).is_ok()
                && local_pick(&[1.0, 2.0], 1, u32::MAX).is_err()
        );
        assert!(merge(&[]).is_err());
        assert!(merge(&[(1.0, 0), (f32::NAN, 1)]).is_err());
        assert!(merge(&[(f32::INFINITY, 0)]).is_err());
    }
}
