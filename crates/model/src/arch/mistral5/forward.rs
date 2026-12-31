//! The whole `mistral5` host forward: a Mistral 5 ("NemoChonk") model from a model file's tensors to logits, in f32, one token at a
//! time or as a prompt pass. It is the in-repo oracle a card body is gated against: it composes the owners of the pieces
//! ([`super::wide`], [`super::block`], [`super::gdp`], [`super::attn`], [`super::moe`]) and adds nothing to their math.
//!
//! # What it does
//!
//! * [`Model::bind`] reads the header's tensors from a [`Tensors`] source (a checkpoint folder's part source, a GGUF split, a
//!   test's map) and holds them as the owners take them: every dense tensor widened to f32 through [`gguf::quant::dequant_row`]
//!   (BF16 as stored; the MXFP8 blocks the folder's `Use::Mxfp8Scaled` made, which are the reference's `e4m3(w / scale) * scale`
//!   exactly), the embedding and the head as stored bytes (a row is widened where it is read), and each MoE block's two
//!   expert stacks as stored bytes, in MXFP4 49.6 GB over the 28 blocks of the released model, which no f32 copy could hold.
//! * [`Model::pass`] runs `n` tokens through the 40 blocks of the layout (the wide residual's embedding, [`block::block_step`]
//!   per block with the block's mixer as the closure, the readout, the final norm and the head's logits at the last position).
//!   One token is a decode step; the state ([`Session`]: each `M` block's [`gdp::State`], each `*` block's [`attn::Cache`], the
//!   position) carries across calls. A pass of `n` tokens and `n` steps run the same arithmetic in the same order: the pass
//!   equals the steps bit for bit (the gate asserts it; every parallel split below is over independent outputs).
//! * The experts. A MoE block's picks are known only after its router has read the block-start row, so [`Model::pass`] runs that
//!   router first (the same functions [`block::block_step`] then runs again: [`moe::prologue`], [`moe::route`]), widens the
//!   picked experts' two matrices to f32 into the session's scratch at their natural place in a full-size stack, and hands
//!   `block_step` that stack as [`moe::RoutedWeights`]: the routed branch is the owner's, unchanged. The scratch is allocated
//!   zeroed and only the picked experts' pages are written (about 306 of 512 experts a layer at 300 tokens, 10 at one token);
//!   after the block a pick outside the widened set is an error by name ([`ForwardError::ExpertNotWidened`]), never a zero.
//! * The taps ([`Taps`]) are the oracle's layout, `tools/ref/mistral5/README.md`: per sublayer of the pattern (index = the
//!   pattern character's position) the three streams after that sublayer's write at the last position, what the sublayer wrote,
//!   and per `E` sublayer the router's picks, weights and key margin at every position of the pass.
//!
//! # Precision
//!
//! The header's `residual.fp32` (`params.json` `residual_in_fp32`, which the reference defaults to False) says where the streams
//! round, and [`Options::residual`] overrides it: [`Precision::Bf16Served`] ([`wide`] states the rounding points) for bf16 streams,
//! [`Precision::F32`] for f32 ones: the reference's torch branch, which rounds nowhere. A tap set made with the oracle's `--streams fp32` is not that arithmetic: it keeps
//! bf16 weights and still rounds the read's mix and normed output to bf16 (`tools/ref/mistral5/dump_taps.py` `wide_read`), so a gate
//! that runs [`Precision::F32`] on such taps meets those two roundings in its bands. Everything inside a sublayer is f32 with
//! f64-accumulated dots, as the owners state; none of
//! the reference's bf16 roundings inside sublayers, and not its MXFP8 activation quantization, is modelled, so a gate against the
//! reference's taps carries a band that includes them.
//!
//! # Speed
//!
//! A by-product, not a goal. The dense products are the owners' f64-accumulated scalar dots, split by output row over the
//! process-wide pool ([`par_chunks`]) once a product is worth a dispatch; a row's value does not depend on the split.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::fmt;
use std::ops::Range;

use gguf::GgmlType;
use gguf::quant::{QuantError, dequant_row};

use super::attn::{self, AttnError};
use super::block::{
    self, BlockError, BlockSpec, BlockWeights, FfnKind, FfnPart, MoeFfn, block_step,
};
use super::gdp::{self, GdpError};
use super::hparams::Hparams;
use super::moe::{self, FfnWeights, MoeSpec, RoutedWeights};
use super::names;
use super::spec::{Block, Ffn, Mixer};
use super::wide::{Precision, Reader, RefError, WideSpec, Writer};
use crate::part::{Part, Planned, Source, Take};

// ------------------------------------------------------------------------------------------------ the pool

/// Multiply-adds under which a product stays on the calling thread: one pool dispatch costs about as much as this many
/// f64-accumulated multiply-adds (2^18, derived from a dispatch of a few microseconds against about 1 GMAC/s a core).
pub(super) const PAR_MIN_MACS: usize = 1 << 18;

/// `f` over `0..n` split into contiguous chunks on the pool when `macs` pays for a dispatch, else `f(0..n)` here. The chunks are
/// disjoint, so a caller that writes only inside its range through [`Shared`] writes every output once whatever the split.
pub(super) fn par_chunks(n: usize, macs: usize, f: impl Fn(Range<usize>) + Sync) {
    if macs < PAR_MIN_MACS || n < 2 {
        f(0..n);
    } else {
        threads::pool().for_each_chunk(n, f);
    }
}

/// A mutable slice that chunks of one [`par_chunks`] call write disjoint parts of.
pub(super) struct Shared<T>(*mut T, usize);

// SAFETY: `Shared` only hands out parts of the slice it was made from, and its users write each index from one chunk only
// ([`par_chunks`] gives every chunk its own range), so no two threads touch one value; `T: Send` lets the values move across.
unsafe impl<T: Send> Send for Shared<T> {}
// SAFETY: as above: a shared reference to `Shared` only calls `put` and `part`, whose contracts forbid overlapping writes.
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T: Copy> Shared<T> {
    pub(super) fn new(out: &mut [T]) -> Shared<T> {
        Shared(out.as_mut_ptr(), out.len())
    }

    /// `out[i] = v`.
    ///
    /// # Safety
    ///
    /// `i` is below the slice's length and no other thread reads or writes `out[i]` during the dispatch.
    pub(super) unsafe fn put(&self, i: usize, v: T) {
        debug_assert!(i < self.1, "put past the slice");
        // SAFETY: in bounds and unaliased by the caller's contract.
        unsafe { *self.0.add(i) = v };
    }

    /// `out[r]` as a mutable slice.
    ///
    /// # Safety
    ///
    /// `r` lies inside the slice and no other thread reads or writes any of it during the dispatch.
    pub(super) unsafe fn part<'a>(&self, r: Range<usize>) -> &'a mut [T] {
        debug_assert!(r.start <= r.end && r.end <= self.1, "part past the slice");
        // SAFETY: in bounds and unaliased by the caller's contract.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(r.start), r.end - r.start) }
    }
}

// ------------------------------------------------------------------------------------------------ errors

/// What the forward refused, by name.
#[derive(Debug, thiserror::Error)]
pub enum ForwardError {
    /// The source holds no tensor of that name (or refused its read).
    #[error("tensor {name}: {detail}")]
    Tensor { name: String, detail: String },
    /// A tensor that is not the type, dims or byte count the forward reads it as.
    #[error("tensor {name}: {detail}")]
    Shape { name: String, detail: String },
    /// A tensor's decode refused (a block scale outside its range, a type with no decode).
    #[error("tensor {name}: {source}")]
    Decode { name: String, source: QuantError },
    /// A header the forward does not run.
    #[error("{0}")]
    Unsupported(String),
    /// A token id past the vocabulary.
    #[error("token id {id} at position {at} is past the {vocab} rows of the embedding")]
    TokenId { id: u32, at: usize, vocab: usize },
    /// A pass of no tokens.
    #[error("a pass needs at least one token")]
    NoTokens,
    /// A session of another model, or one that a failed pass left half advanced.
    #[error("{0}")]
    Session(String),
    /// A block's router picked an expert the forward had not widened: the prefetch and the block disagree.
    #[error("block {block}: the router picked expert {expert}, which was not widened")]
    ExpertNotWidened { block: usize, expert: u32 },
    /// The residual's reference math refused.
    #[error(transparent)]
    Ref(#[from] RefError),
    /// A block refused, naming the block.
    #[error("block {block}: {source}")]
    Block {
        block: usize,
        source: BlockError<MixerError>,
    },
    /// The head or the embedding refused a non-finite value.
    #[error("{what}: a non-finite value at index {index}")]
    NonFinite { what: &'static str, index: usize },
}

/// A mixer's refusal inside a block.
#[derive(Debug, thiserror::Error)]
pub enum MixerError {
    #[error(transparent)]
    Gdp(#[from] GdpError),
    #[error(transparent)]
    Attn(#[from] AttnError),
}

// ------------------------------------------------------------------------------------------------ the source

/// Where the tensors come from: each by its header name, in the type and dims the header declares.
pub trait Tensors<'s> {
    /// The tensor `name`'s bytes.
    fn part(&self, name: &str) -> Result<Part<'s>, ForwardError>;
}

/// A [`Source`] (a checkpoint folder's part source, a GGUF split) as [`Tensors`]: every tensor planned whole from the headers.
pub struct SourceTensors<'s, S: Source> {
    source: &'s S,
    planned: BTreeMap<String, Planned>,
}

impl<'s, S: Source> SourceTensors<'s, S> {
    /// Plans every tensor of `source` whole.
    pub fn new(source: &'s S) -> Result<Self, ForwardError> {
        let whole =
            |_: &str, _: GgmlType, _: &[u64]| -> Result<Take, Infallible> { Ok(Take::Whole) };
        let planned = source.plan(whole).map_err(|e| ForwardError::Tensor {
            name: "(plan)".to_string(),
            detail: e.to_string(),
        })?;
        Ok(SourceTensors {
            source,
            planned: planned
                .into_iter()
                .map(|p| (p.info.name.clone(), p))
                .collect(),
        })
    }
}

impl<'s, S: Source> Tensors<'s> for SourceTensors<'s, S> {
    fn part(&self, name: &str) -> Result<Part<'s>, ForwardError> {
        let planned = self.planned.get(name).ok_or_else(|| ForwardError::Tensor {
            name: name.to_string(),
            detail: "is not in the source".to_string(),
        })?;
        let source: &'s S = self.source;
        source.read(planned).map_err(|e| ForwardError::Tensor {
            name: name.to_string(),
            detail: e.to_string(),
        })
    }
}

// ------------------------------------------------------------------------------------------------ weights

/// What a tensor's bytes are, as one slice: borrowed when the part is one run, joined when it is several.
fn joined<'a>(part: &'a Part<'_>) -> std::borrow::Cow<'a, [u8]> {
    let mut spans = part.spans();
    if spans.len() == 1 {
        std::borrow::Cow::Borrowed(spans.remove(0))
    } else {
        std::borrow::Cow::Owned(spans.concat())
    }
}

/// The tensor `part` widened to f32, in the order its bytes hold (dims[0] fastest). Rows are decoded on the pool.
fn dense(part: &Part<'_>) -> Result<Vec<f32>, ForwardError> {
    let info = &part.info;
    let n = info.dims.iter().product::<u64>() as usize;
    let k = info.dims.first().copied().unwrap_or(1) as usize;
    let (blck, tsz) = match (info.ty.blck_size(), info.ty.type_size()) {
        (Some(b), Some(t)) => (b as usize, t as usize),
        _ => {
            return Err(ForwardError::Decode {
                name: info.name.clone(),
                source: QuantError::Unsupported(info.ty),
            });
        }
    };
    if k == 0 || !k.is_multiple_of(blck) {
        return Err(ForwardError::Shape {
            name: info.name.clone(),
            detail: format!(
                "dims {:?}: a row is not whole {:?} blocks",
                info.dims, info.ty
            ),
        });
    }
    let row_bytes = k / blck * tsz;
    let rows = n / k;
    let bytes = joined(part);
    if bytes.len() != rows * row_bytes {
        return Err(ForwardError::Shape {
            name: info.name.clone(),
            detail: format!(
                "{} bytes, dims {:?} of {:?} are {}",
                bytes.len(),
                info.dims,
                info.ty,
                rows * row_bytes
            ),
        });
    }
    let mut out = vec![0.0f32; n];
    let failed = std::sync::Mutex::new(None);
    let shared = Shared::new(&mut out);
    par_chunks(rows, n, |r| {
        // SAFETY: the chunks of `par_chunks` are disjoint row ranges inside `0..rows`, so the value ranges are disjoint and
        // inside `out`.
        let dst = unsafe { shared.part(r.start * k..r.end * k) };
        let src = &bytes[r.start * row_bytes..r.end * row_bytes];
        for (d, s) in dst.chunks_exact_mut(k).zip(src.chunks_exact(row_bytes)) {
            if let Err(e) = dequant_row(info.ty, s, d) {
                failed
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get_or_insert(e);
                return;
            }
        }
    });
    if let Some(source) = failed
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        return Err(ForwardError::Decode {
            name: info.name.clone(),
            source,
        });
    }
    Ok(out)
}

/// One dense tensor of the expected dims, widened.
fn load<'s>(
    tensors: &impl Tensors<'s>,
    name: &str,
    dims: &[u64],
) -> Result<Vec<f32>, ForwardError> {
    let part = tensors.part(name)?;
    if part.info.dims != dims {
        return Err(ForwardError::Shape {
            name: name.to_string(),
            detail: format!(
                "has dims {:?}, the header's keys give {dims:?}",
                part.info.dims
            ),
        });
    }
    dense(&part)
}

/// The GDP mixer's tensors, widened.
struct GdpW {
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo_gate: Vec<f32>,
    wo: Vec<f32>,
    w_decay: Vec<f32>,
    w_beta: Vec<f32>,
    q_conv: Vec<f32>,
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    rate: Vec<f32>,
    dt_bias: Vec<f32>,
    o_norm: Vec<f32>,
}

impl GdpW {
    fn weights(&self) -> gdp::Weights<'_> {
        gdp::Weights {
            wq: &self.wq,
            wk: &self.wk,
            wv: &self.wv,
            wo_gate: &self.wo_gate,
            wo: &self.wo,
            w_decay: &self.w_decay,
            w_beta: &self.w_beta,
            q_conv: &self.q_conv,
            k_conv: &self.k_conv,
            v_conv: &self.v_conv,
            rate: &self.rate,
            dt_bias: &self.dt_bias,
            o_norm: &self.o_norm,
        }
    }
}

/// The attention mixer's tensors and its indexer's, widened.
struct DsaW {
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    q_norm: Vec<f32>,
    q_norm_bias: Vec<f32>,
    wq_b: Vec<f32>,
    ix_wk: Vec<f32>,
    ix_w: Vec<f32>,
    k_norm: Vec<f32>,
    k_norm_bias: Vec<f32>,
}

enum MixerW {
    Gdp(Box<GdpW>),
    Dsa(Box<DsaW>),
}

/// A MoE block's weights: the routed branch's dense parts widened, its experts' two stacks as stored.
struct MoeW<'s> {
    shortcut_read: Vec<f32>,
    shortcut_norm: Vec<f32>,
    gate: Vec<f32>,
    bias: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    norm: Vec<f32>,
    shared_w1: Vec<f32>,
    shared_w2: Vec<f32>,
    /// `ffn_up_exps.weight` as stored, `[latent, ff, n_expert]`: expert `e`'s rows are `ff` rows of `latent` values.
    stack_w1: Part<'s>,
    /// `ffn_down_exps.weight` as stored, `[ff, latent, n_expert]`.
    stack_w2: Part<'s>,
}

enum FfnW<'s> {
    Dense { w1: Vec<f32>, w2: Vec<f32> },
    Moe(Box<MoeW<'s>>),
}

struct FfnBlockW<'s> {
    norm: Vec<f32>,
    read: Vec<f32>,
    write: Vec<f32>,
    keep: Vec<f32>,
    kind: FfnW<'s>,
}

struct BlockW<'s> {
    attn_norm: Vec<f32>,
    attn_read: Vec<f32>,
    attn_write: Vec<f32>,
    attn_keep: Vec<f32>,
    mixer: MixerW,
    ffn: Option<FfnBlockW<'s>>,
}

/// What the forward varies: where the residual rounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// The residual streams' rounding ([`wide`]) in the place of the header's: without it, `residual.fp32` is [`Precision::F32`]
    /// and a header that does not set it [`Precision::Bf16Served`], as the reference reads a config with no `residual_in_fp32`.
    pub residual: Option<Precision>,
}

/// The model: the header's values and the weights as the owners take them. Immutable; every sequence's state is a [`Session`].
pub struct Model<'s> {
    hp: Hparams,
    options: Options,
    embed: Part<'s>,
    head: Part<'s>,
    out_norm: Vec<f32>,
    out_read: Vec<f32>,
    blocks: Vec<BlockW<'s>>,
    gdp: gdp::Checked,
    resident: u64,
}

/// The bytes of one row of `info`, whose type a row decode reads: refused by name where a row is no whole blocks, or the part
/// is not the rows its dims give.
fn row_bytes(info: &gguf::TensorInfo) -> Result<usize, ForwardError> {
    let (Some(blck), Some(size)) = (info.ty.blck_size(), info.ty.type_size()) else {
        return Err(ForwardError::Decode {
            name: info.name.clone(),
            source: QuantError::Unsupported(info.ty),
        });
    };
    let k = info.dims.first().copied().unwrap_or(0);
    let rows: u64 = info.dims.iter().skip(1).product();
    let row = k / blck * size;
    if k == 0 || !k.is_multiple_of(blck) || rows * row != info.nbytes {
        return Err(ForwardError::Shape {
            name: info.name.clone(),
            detail: format!(
                "{} bytes, dims {:?}: not whole rows of {} blocks",
                info.nbytes, info.dims, info.ty
            ),
        });
    }
    Ok(row as usize)
}

impl<'s> Model<'s> {
    /// The model `hp` describes from `tensors`: every trunk block's tensors widened, the stacks and the two vocabulary matrices
    /// kept as stored. A missing tensor, a tensor of other dims than the keys give, a type the forward does not read a tensor as
    /// and a header the forward does not run are refused by name.
    pub fn bind(
        hp: Hparams,
        tensors: &impl Tensors<'s>,
        options: Options,
    ) -> Result<Model<'s>, ForwardError> {
        let e = hp.n_embd as u64;
        if !hp.logits_fp32 {
            return Err(ForwardError::Unsupported(
                "logits_fp32 is false (params.json unemb_logits_in_fp32): the forward returns f32 logits and does not run the other case"
                    .to_owned(),
            ));
        }
        if hp.gdp.n_qk_heads != hp.gdp.n_v_heads {
            return Err(ForwardError::Unsupported(format!(
                "gdp.head_count {} and gdp.head_count_v {} differ: the reference runs equal head counts",
                hp.gdp.n_qk_heads, hp.gdp.n_v_heads
            )));
        }
        let gdp = gdp::check(gdp::Geom {
            dim: hp.n_embd,
            heads: hp.gdp.n_v_heads,
            qk_dim: hp.gdp.qk_dim,
            v_dim: hp.gdp.v_dim,
            steps: hp.gdp.steps,
            conv_taps: hp.gdp.conv_kernel,
            norm_eps: hp.rms_eps,
            decay_floor: hp.gdp.decay_floor,
        })
        .map_err(|e| ForwardError::Unsupported(e.to_string()))?;

        let rows = |name: String| -> Result<Part<'s>, ForwardError> {
            let part = tensors.part(&name)?;
            let dims = [e, hp.n_vocab as u64];
            if part.info.dims != dims {
                return Err(ForwardError::Shape {
                    name,
                    detail: format!("is {:?}; the forward reads {dims:?}", part.info.dims),
                });
            }
            row_bytes(&part.info)?;
            Ok(part)
        };
        let embed = rows(names::token_embd())?;
        let head = rows(names::output())?;
        let out_norm = load(tensors, &names::output_norm(), &[e])?;
        let out_read = load(
            tensors,
            &names::output_conn_read(),
            &[hp.wide.streams as u64],
        )?;

        let mut resident = embed.info.nbytes + head.info.nbytes;
        let mut blocks = Vec::with_capacity(hp.n_trunk);
        for (b, block) in hp.layout.blocks().iter().enumerate() {
            let w = Self::bind_block(&hp, tensors, b, block)?;
            resident += w.bytes();
            blocks.push(w);
        }
        let model = Model {
            hp,
            options,
            embed,
            head,
            out_norm,
            out_read,
            blocks,
            gdp,
            resident,
        };
        // The dims check above passes a header whose attention shape no layer runs (an FP8 K/V row over a head that is
        // not whole groups of 128, an FP8 indexer over other heads than 128), so each layer is built once here, and
        // [`Model::attn_layer`]'s `expect` is proven.
        for (b, w) in model.blocks.iter().enumerate() {
            if matches!(w.mixer, MixerW::Dsa(_)) {
                model.try_attn_layer(b).map_err(|e| {
                    ForwardError::Unsupported(format!("block {b}'s attention layer: {e}"))
                })?;
            }
        }
        Ok(model)
    }

    fn bind_block(
        hp: &Hparams,
        tensors: &impl Tensors<'s>,
        b: usize,
        block: &Block,
    ) -> Result<BlockW<'s>, ForwardError> {
        use super::roles::dims;
        let get = |stem: &str| -> Result<Vec<f32>, ForwardError> {
            let d = dims(hp, stem)
                .ok_or_else(|| ForwardError::Unsupported(format!("no dims for the stem {stem}")))?;
            load(tensors, &names::block_tensor(b, stem), &d)
        };
        let mixer = match block.mixer {
            Mixer::Gdp => MixerW::Gdp(Box::new(GdpW {
                wq: get(names::GDP_Q)?,
                wk: get(names::GDP_K)?,
                wv: get(names::GDP_V)?,
                wo_gate: get(names::GDP_Z)?,
                wo: get(names::GDP_OUT)?,
                w_decay: get(names::GDP_DECAY)?,
                w_beta: get(names::GDP_BETA)?,
                q_conv: get(names::GDP_Q_CONV)?,
                k_conv: get(names::GDP_K_CONV)?,
                v_conv: get(names::GDP_V_CONV)?,
                rate: get(names::GDP_RATE)?,
                dt_bias: get(names::GDP_DT_BIAS)?,
                o_norm: get(names::GDP_OUT_NORM)?,
            })),
            Mixer::Dsa => MixerW::Dsa(Box::new(DsaW {
                wq: get(names::ATTN_Q)?,
                wk: get(names::ATTN_K)?,
                wv: get(names::ATTN_V)?,
                wo: get(names::ATTN_OUTPUT)?,
                q_norm: get(names::INDEXER_Q_NORM)?,
                q_norm_bias: get(names::INDEXER_Q_NORM_B)?,
                wq_b: get(names::INDEXER_Q_B)?,
                ix_wk: get(names::INDEXER_K)?,
                ix_w: get(names::INDEXER_W)?,
                k_norm: get(names::INDEXER_K_NORM)?,
                k_norm_bias: get(names::INDEXER_K_NORM_B)?,
            })),
        };
        let ffn = match block.ffn {
            Ffn::None => None,
            Ffn::Dense | Ffn::Moe => {
                let kind = if block.ffn == Ffn::Dense {
                    FfnW::Dense {
                        w1: get(names::FFN_UP)?,
                        w2: get(names::FFN_DOWN)?,
                    }
                } else {
                    let stack = |stem: &str| -> Result<Part<'s>, ForwardError> {
                        let name = names::block_tensor(b, stem);
                        let d = dims(hp, stem).ok_or_else(|| {
                            ForwardError::Unsupported(format!("no dims for the stem {stem}"))
                        })?;
                        let part = tensors.part(&name)?;
                        if part.info.dims != d || part.spans().len() != 1 {
                            return Err(ForwardError::Shape {
                                name,
                                detail: format!(
                                    "is {:?} {:?} in {} runs; the forward reads one run of {d:?}",
                                    part.info.ty,
                                    part.info.dims,
                                    part.spans().len(),
                                ),
                            });
                        }
                        row_bytes(&part.info)?;
                        Ok(part)
                    };
                    FfnW::Moe(Box::new(MoeW {
                        shortcut_read: get(names::SHORTCUT_CONN_READ)?,
                        shortcut_norm: get(names::SHORTCUT_NORM)?,
                        gate: get(names::FFN_GATE_INP)?,
                        bias: get(names::EXP_PROBS_B)?,
                        down: get(names::FFN_LATENT_DOWN)?,
                        up: get(names::FFN_LATENT_UP)?,
                        norm: get(names::FFN_LATENT_NORM)?,
                        shared_w1: get(names::FFN_UP_SHEXP)?,
                        shared_w2: get(names::FFN_DOWN_SHEXP)?,
                        stack_w1: stack(names::FFN_UP_EXPS)?,
                        stack_w2: stack(names::FFN_DOWN_EXPS)?,
                    }))
                };
                Some(FfnBlockW {
                    norm: get(names::FFN_NORM)?,
                    read: get(names::FFN_CONN_READ)?,
                    write: get(names::FFN_CONN_WRITE)?,
                    keep: get(names::FFN_CONN_KEEP)?,
                    kind,
                })
            }
        };
        Ok(BlockW {
            attn_norm: get(names::ATTN_NORM)?,
            attn_read: get(names::ATTN_CONN_READ)?,
            attn_write: get(names::ATTN_CONN_WRITE)?,
            attn_keep: get(names::ATTN_CONN_KEEP)?,
            mixer,
            ffn,
        })
    }

    /// The header's values.
    #[must_use]
    pub fn hparams(&self) -> &Hparams {
        &self.hp
    }

    /// Bytes the bound model holds: the widened tensors at 4 bytes a value, the stacks and the two vocabulary matrices as stored.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.resident
    }

    /// A new sequence's state.
    #[must_use]
    pub fn new_session(&self) -> Session {
        let blocks = self.hp.layout.blocks();
        Session {
            gdp: blocks
                .iter()
                .map(|b| (b.mixer == Mixer::Gdp).then(|| gdp::State::new(self.gdp)))
                .collect(),
            attn: blocks
                .iter()
                .enumerate()
                .map(|(i, b)| (b.mixer == Mixer::Dsa).then(|| self.attn_layer(i).new_cache()))
                .collect(),
            pos: 0,
            poisoned: false,
            w1: Vec::new(),
            w2: Vec::new(),
        }
    }

    fn wide(&self) -> WideSpec {
        WideSpec {
            dim: self.hp.n_embd,
            streams: self.hp.wide.streams,
            norm_eps: self.hp.rms_eps,
            precision: self.options.residual.unwrap_or(if self.hp.wide.fp32 {
                Precision::F32
            } else {
                Precision::Bf16Served
            }),
        }
    }

    fn moe(&self) -> MoeSpec {
        MoeSpec {
            dim: self.hp.n_embd,
            latent: self.hp.moe.latent,
            n_experts: self.hp.moe.n_expert,
            n_used: self.hp.moe.top_k,
            expert_ff: self.hp.moe.ff,
            routed_scale: self.hp.moe.routed_scale,
            clamp_scale: self.hp.clamp_scale,
            norm_eps: self.hp.rms_eps,
            bias_space: self.hp.moe.bias_space,
        }
    }

    fn attn_shape(&self) -> attn::Shape {
        let a = &self.hp.attn;
        attn::Shape {
            hidden: self.hp.n_embd,
            n_heads: a.n_head,
            head_dim: a.head_dim,
            index_heads: a.indexer.n_head,
            index_head_dim: a.indexer.dim,
            top_k: a.indexer.top_k,
            index_norm_eps: a.indexer.eps,
        }
    }

    fn attn_precision(&self) -> attn::Precision {
        let a = &self.hp.attn;
        attn::Precision {
            indexer: if a.indexer.fp8 {
                attn::IndexRounding::Fp8
            } else {
                attn::IndexRounding::Exact
            },
            kv: if a.fp8_kv_cache {
                attn::KvRounding::Fp8DsMla
            } else {
                attn::KvRounding::Exact
            },
            floors: attn::Fp8Floors::NONE,
        }
    }

    /// Block `b`'s attention layer. [`Model::bind`] built every one, so a refusal here is a bug.
    fn attn_layer(&self, b: usize) -> attn::Layer<'_> {
        self.try_attn_layer(b)
            .expect("bind built this block's attention layer once")
    }

    /// Block `b`'s attention layer, or the refusal of the shape or weights the header gave it.
    fn try_attn_layer(&self, b: usize) -> Result<attn::Layer<'_>, attn::AttnError> {
        let MixerW::Dsa(w) = &self.blocks[b].mixer else {
            unreachable!("attn_layer is called on attention blocks");
        };
        attn::Layer::full(
            self.attn_shape(),
            attn::Weights {
                wq: &w.wq,
                wk: &w.wk,
                wv: &w.wv,
                wo: &w.wo,
            },
            attn::IndexerWeights {
                q_input_norm_weight: &w.q_norm,
                q_input_norm_bias: &w.q_norm_bias,
                wq_b: &w.wq_b,
                wk: &w.ix_wk,
                weights_proj: &w.ix_w,
                k_norm_weight: &w.k_norm,
                k_norm_bias: &w.k_norm_bias,
            },
            self.attn_precision(),
        )
    }

    /// Expert `e`'s two matrices widened into `w1` (`[ff][latent]`) and `w2` (`[latent][ff]`).
    fn widen_expert(
        &self,
        m: &MoeW<'_>,
        e: usize,
        w1: &mut [f32],
        w2: &mut [f32],
    ) -> Result<(), QuantError> {
        for (part, dst) in [(&m.stack_w1, w1), (&m.stack_w2, w2)] {
            // `bind` held the stack to `n_expert` equal matrices of whole rows in one run.
            let bytes = part.info.nbytes as usize / self.hp.moe.n_expert;
            let spans = part.spans();
            dequant_row(part.info.ty, &spans[0][e * bytes..(e + 1) * bytes], dst)?;
        }
        Ok(())
    }
}

impl BlockW<'_> {
    /// Bytes of the widened tensors (4 a value) and of the stacks as stored.
    fn bytes(&self) -> u64 {
        let f = |v: &[&Vec<f32>]| v.iter().map(|x| x.len() as u64 * 4).sum::<u64>();
        let mut n = f(&[
            &self.attn_norm,
            &self.attn_read,
            &self.attn_write,
            &self.attn_keep,
        ]);
        n += match &self.mixer {
            MixerW::Gdp(g) => f(&[
                &g.wq, &g.wk, &g.wv, &g.wo_gate, &g.wo, &g.w_decay, &g.w_beta, &g.q_conv,
                &g.k_conv, &g.v_conv, &g.rate, &g.dt_bias, &g.o_norm,
            ]),
            MixerW::Dsa(d) => f(&[
                &d.wq,
                &d.wk,
                &d.wv,
                &d.wo,
                &d.q_norm,
                &d.q_norm_bias,
                &d.wq_b,
                &d.ix_wk,
                &d.ix_w,
                &d.k_norm,
                &d.k_norm_bias,
            ]),
        };
        if let Some(ffn) = &self.ffn {
            n += f(&[&ffn.norm, &ffn.read, &ffn.write, &ffn.keep]);
            n += match &ffn.kind {
                FfnW::Dense { w1, w2 } => f(&[w1, w2]),
                FfnW::Moe(m) => {
                    f(&[
                        &m.shortcut_read,
                        &m.shortcut_norm,
                        &m.gate,
                        &m.bias,
                        &m.down,
                        &m.up,
                        &m.norm,
                        &m.shared_w1,
                        &m.shared_w2,
                    ]) + m.stack_w1.info.nbytes
                        + m.stack_w2.info.nbytes
                }
            };
        }
        n
    }
}

// ------------------------------------------------------------------------------------------------ state and taps

/// One sequence's state: each `M` block's recurrent and conv state, each `*` block's cache, the position, and the expert scratch.
pub struct Session {
    gdp: Vec<Option<gdp::State>>,
    attn: Vec<Option<attn::Cache>>,
    pos: usize,
    poisoned: bool,
    /// The widened experts of the block being run, at their natural place in a full stack (`[n_expert][ff][latent]`): allocated
    /// zeroed on the first MoE block, written only where a pick is.
    w1: Vec<f32>,
    w2: Vec<f32>,
}

impl Session {
    /// Tokens the session has run.
    #[must_use]
    pub fn position(&self) -> usize {
        self.pos
    }
}

/// What a pass keeps beyond the logits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capture {
    /// The per-sublayer taps ([`Taps`]).
    pub taps: bool,
    /// With `taps`: each sublayer's streams at every position of the pass, not the last alone ([`Taps::resid_all`]).
    pub all_positions: bool,
}

/// One position's router result at one `E` sublayer.
#[derive(Clone, Debug, PartialEq)]
pub struct PickRow {
    /// The picked experts, best key first.
    pub ids: Vec<u32>,
    /// Their weights.
    pub weights: Vec<f32>,
    /// The key of the 10th pick less the largest key of an expert not picked: how far the pick is from changing.
    pub margin: f32,
}

/// The router's rows at one `E` sublayer, one a position of the pass.
#[derive(Clone, Debug, PartialEq)]
pub struct RouterTap {
    /// The `E` character's index in the pattern.
    pub sublayer: usize,
    pub rows: Vec<PickRow>,
}

/// The oracle's tap layout (`tools/ref/mistral5/README.md`), by sublayer of the pattern.
#[derive(Clone, Debug, PartialEq)]
pub struct Taps {
    /// The streams (`[streams][dim]` flat) after sublayer `i`'s write, at the last position. A sublayer the pattern gives a
    /// block's second half (`-`, `E`) holds the streams after the whole block; a mixer that is followed by a feed-forward
    /// sublayer holds them between the two writes.
    pub resid: Vec<Vec<f32>>,
    /// What sublayer `i` wrote, at the last position: the mixer's output, the dense output, or for `E` the routed output plus
    /// the shared expert's (f32 sum).
    pub update: Vec<Vec<f32>>,
    /// With [`Capture::all_positions`]: sublayer `i`'s streams at every position, `[n][streams * dim]`.
    pub resid_all: Option<Vec<Vec<f32>>>,
    /// The router's rows at every `E` sublayer, in pattern order.
    pub router: Vec<RouterTap>,
}

/// One pass's result.
#[derive(Clone, Debug, PartialEq)]
pub struct Out {
    /// The streams read out and normed at the last position: the row the head multiplies.
    pub final_hidden: Vec<f32>,
    /// The head's f32 logits at the last position.
    pub logits: Vec<f32>,
    pub taps: Option<Taps>,
}

/// The key of the last pick less the best key outside the picks.
fn margin(spec: &MoeSpec, logits: &[f32], biases: &[f32], ids: &[u32]) -> f32 {
    let key = |e: usize| spec.bias_space.key(logits[e], biases[e]);
    let last = ids.last().map_or(0.0, |&e| key(e as usize));
    let best_out = (0..spec.n_experts)
        .filter(|e| !ids.contains(&(*e as u32)))
        .map(key)
        .fold(f32::NEG_INFINITY, f32::max);
    last - best_out
}
/// The last `width` values of `v`.
fn last_row(v: &[f32], width: usize) -> Vec<f32> {
    v[v.len() - width..].to_vec()
}

impl Model<'_> {
    /// One decode token: [`Model::pass`] of one id.
    pub fn step(
        &self,
        session: &mut Session,
        id: u32,
        capture: Capture,
    ) -> Result<Out, ForwardError> {
        self.pass(session, &[id], capture)
    }

    /// `ids` run as one pass from the session's position, which advances by their number. A refusal poisons the session (its
    /// state may be half advanced): every later call on it is refused until a new one is made.
    pub fn pass(
        &self,
        session: &mut Session,
        ids: &[u32],
        capture: Capture,
    ) -> Result<Out, ForwardError> {
        if session.poisoned {
            return Err(ForwardError::Session(
                "an earlier pass of this session was refused; its state is half advanced"
                    .to_string(),
            ));
        }
        if session.gdp.len() != self.blocks.len() {
            return Err(ForwardError::Session(
                "the session was made by another model".to_string(),
            ));
        }
        if ids.is_empty() {
            return Err(ForwardError::NoTokens);
        }
        if let Some((at, &id)) = ids
            .iter()
            .enumerate()
            .find(|&(_, &id)| id as usize >= self.hp.n_vocab)
        {
            return Err(ForwardError::TokenId {
                id,
                at: session.pos + at,
                vocab: self.hp.n_vocab,
            });
        }
        let out = self.run(session, ids, capture);
        if out.is_err() {
            session.poisoned = true;
        }
        out
    }

    /// The embedding rows of `ids` (each below the vocabulary: [`Model::pass`] checks) as the streams a pass starts from,
    /// `[n][streams * dim]`.
    fn embed(&self, ids: &[u32]) -> Result<Vec<f32>, ForwardError> {
        let d = self.hp.n_embd;
        let wide = self.wide();
        let bytes = joined(&self.embed);
        let stride = row_bytes(&self.embed.info)?;
        let mut buf = vec![0.0f32; d];
        let mut streams = Vec::with_capacity(ids.len() * wide.row_len());
        for &id in ids {
            let row = id as usize;
            dequant_row(
                self.embed.info.ty,
                &bytes[row * stride..(row + 1) * stride],
                &mut buf,
            )
            .map_err(|source| ForwardError::Decode {
                name: names::token_embd(),
                source,
            })?;
            streams.extend(wide.embed(&buf)?);
        }
        Ok(streams)
    }

    fn run(
        &self,
        session: &mut Session,
        ids: &[u32],
        capture: Capture,
    ) -> Result<Out, ForwardError> {
        let hp = &self.hp;
        let spec = BlockSpec {
            wide: self.wide(),
            moe: self.moe(),
        };
        let (d, row, n) = (hp.n_embd, spec.wide.row_len(), ids.len());
        let mut streams = self.embed(ids)?;

        let sublayers = hp.layout.sublayers();
        let mut taps = capture.taps.then(|| Taps {
            resid: vec![Vec::new(); sublayers],
            update: vec![Vec::new(); sublayers],
            resid_all: capture.all_positions.then(|| vec![Vec::new(); sublayers]),
            router: Vec::new(),
        });

        for (b, block) in hp.layout.blocks().iter().enumerate() {
            let bw = &self.blocks[b];
            let widened = match &bw.ffn {
                Some(FfnBlockW {
                    kind: FfnW::Moe(m), ..
                }) => Some(self.prefetch(m, &mut session.w1, &mut session.w2, &streams, n)?),
                _ => None,
            };
            let block_w = BlockWeights {
                attn_reader: Reader {
                    read: &bw.attn_read,
                },
                attn_writer: Writer {
                    write: &bw.attn_write,
                    keep: &bw.attn_keep,
                },
                attn_norm: &bw.attn_norm,
                ffn: bw
                    .ffn
                    .as_ref()
                    .map(|f| Self::ffn_part(f, &session.w1, &session.w2)),
            };
            let tap = match &bw.mixer {
                MixerW::Gdp(g) => {
                    let layer = gdp::Layer::new(self.gdp, g.weights())
                        .map_err(|e| ForwardError::Unsupported(e.to_string()))?;
                    let state = session.gdp[b]
                        .as_mut()
                        .expect("an M block has a recurrent state");
                    block_step(&spec, &block_w, &mut streams, n, |x| {
                        layer.pass(state, x).map_err(MixerError::Gdp)
                    })
                }
                MixerW::Dsa(_) => {
                    let layer = self.attn_layer(b);
                    let cache = session.attn[b]
                        .as_mut()
                        .expect("a * block has an attention cache");
                    block_step(&spec, &block_w, &mut streams, n, |x| {
                        let rows = layer.prompt(cache, x, None).map_err(MixerError::Attn)?;
                        Ok(rows.into_iter().flat_map(|r| r.y).collect())
                    })
                }
            }
            .map_err(|source| ForwardError::Block { block: b, source })?;

            if let Some(widened) = widened {
                for p in &tap.picks {
                    if let Some(&expert) = p.ids.iter().find(|e| widened.binary_search(e).is_err())
                    {
                        return Err(ForwardError::ExpertNotWidened { block: b, expert });
                    }
                }
            }
            if let Some(t) = taps.as_mut() {
                self.record(t, bw, block, &tap, &streams, n);
            }
        }
        session.pos += n;

        let hidden =
            self.wide()
                .readout(&streams[(n - 1) * row..], &self.out_read, &self.out_norm)?;
        let logits = self.logits(&hidden)?;
        debug_assert_eq!(
            hidden.len(),
            d,
            "the readout is one row of the model's width"
        );
        Ok(Out {
            final_hidden: hidden,
            logits,
            taps,
        })
    }

    /// Widens the experts block `m`'s router picks for any token of `streams` (the block's input) into the scratch `w1` and `w2`,
    /// and returns their ids, ascending. The router run here is [`block::block_step`]'s own (same functions, same inputs).
    fn prefetch(
        &self,
        m: &MoeW<'_>,
        w1: &mut Vec<f32>,
        w2: &mut Vec<f32>,
        streams: &[f32],
        n: usize,
    ) -> Result<Vec<u32>, ForwardError> {
        let spec = self.moe();
        let per = spec.latent * spec.expert_ff;
        let full = spec.n_experts * per;
        if w1.len() != full {
            *w1 = vec![0.0; full];
            *w2 = vec![0.0; full];
        }
        let wide = self.wide();
        let mut ids = std::collections::BTreeSet::new();
        {
            let routed = RoutedWeights {
                gate: &m.gate,
                biases: Some(&m.bias),
                down_proj: &m.down,
                w1,
                w2,
                norm: &m.norm,
                up_proj: &m.up,
            };
            for x in streams.chunks_exact(wide.row_len()).take(n) {
                let shortcut = wide.read_normed(
                    x,
                    Reader {
                        read: &m.shortcut_read,
                    },
                    &m.shortcut_norm,
                )?;
                let p = moe::prologue(&spec, &routed, &shortcut)?;
                ids.extend(moe::route(&spec, &p.logits, routed.biases)?.ids);
            }
        }
        let ids: Vec<u32> = ids.into_iter().collect();
        let failed = std::sync::Mutex::new(None);
        let (s1, s2) = (Shared::new(w1), Shared::new(w2));
        par_chunks(ids.len(), ids.len() * per * 2, |r| {
            for &e in &ids[r] {
                let e = e as usize;
                // SAFETY: an expert id appears once in `ids` (it comes from a set), the chunks are disjoint ranges of `ids`, and
                // expert `e`'s slab `e * per..(e + 1) * per` is inside the full stack, so no value is written twice.
                let (a, b) = unsafe {
                    (
                        s1.part(e * per..(e + 1) * per),
                        s2.part(e * per..(e + 1) * per),
                    )
                };
                if let Err(err) = self.widen_expert(m, e, a, b) {
                    failed
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .get_or_insert(err);
                    return;
                }
            }
        });
        match failed
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            None => Ok(ids),
            Some(source) => Err(ForwardError::Decode {
                name: names::FFN_UP_EXPS.to_string(),
                source,
            }),
        }
    }

    /// The block's feed-forward half in the owner's weight structs, the routed experts read from the widened scratch.
    fn ffn_part<'a>(f: &'a FfnBlockW<'_>, w1: &'a [f32], w2: &'a [f32]) -> FfnPart<'a> {
        let kind = match &f.kind {
            FfnW::Dense { w1, w2 } => FfnKind::Dense(FfnWeights { w1, w2 }),
            FfnW::Moe(m) => FfnKind::Moe(MoeFfn {
                shortcut_reader: Reader {
                    read: &m.shortcut_read,
                },
                shortcut_norm: &m.shortcut_norm,
                routed: RoutedWeights {
                    gate: &m.gate,
                    biases: Some(&m.bias),
                    down_proj: &m.down,
                    w1,
                    w2,
                    norm: &m.norm,
                    up_proj: &m.up,
                },
                shared: FfnWeights {
                    w1: &m.shared_w1,
                    w2: &m.shared_w2,
                },
            }),
        };
        FfnPart {
            reader: Reader { read: &f.read },
            writer: Writer {
                write: &f.write,
                keep: &f.keep,
            },
            norm: &f.norm,
            kind,
        }
    }

    /// Block `block`'s taps into `taps` (the oracle's layout, by sublayer of the pattern).
    fn record(
        &self,
        taps: &mut Taps,
        bw: &BlockW<'_>,
        block: &Block,
        tap: &block::BlockTap,
        streams: &[f32],
        n: usize,
    ) {
        let (d, row) = (self.hp.n_embd, self.wide().row_len());
        let after_mixer: &[f32] = if block.ffn == Ffn::None {
            streams
        } else {
            &tap.after_mixer
        };
        let at = block.mixer_at;
        taps.resid[at] = last_row(after_mixer, row);
        taps.update[at] = last_row(&tap.mixer_out, d);
        if let Some(all) = taps.resid_all.as_mut() {
            all[at] = after_mixer.to_vec();
        }
        let Some(ffn_at) = block.ffn_at else {
            return;
        };
        taps.resid[ffn_at] = last_row(streams, row);
        if let Some(all) = taps.resid_all.as_mut() {
            all[ffn_at] = streams.to_vec();
        }
        match (block.ffn, bw.ffn.as_ref().map(|f| &f.kind)) {
            (Ffn::Dense, _) => taps.update[ffn_at] = last_row(&tap.dense, d),
            (Ffn::Moe, Some(FfnW::Moe(m))) => {
                let routed = last_row(&tap.routed, d);
                let shared = last_row(&tap.shared, d);
                taps.update[ffn_at] = routed.iter().zip(&shared).map(|(r, s)| r + s).collect();
                let spec = self.moe();
                let rows = (0..n)
                    .map(|t| {
                        let logits =
                            &tap.router_logits[t * spec.n_experts..(t + 1) * spec.n_experts];
                        let p = &tap.picks[t];
                        PickRow {
                            ids: p.ids.clone(),
                            weights: p.weights.clone(),
                            margin: margin(&spec, logits, &m.bias, &p.ids),
                        }
                    })
                    .collect();
                taps.router.push(RouterTap {
                    sublayer: ffn_at,
                    rows,
                });
            }
            _ => unreachable!(
                "a block's feed-forward kind and its weights agree (bound from one layout)"
            ),
        }
    }

    /// The head's f32 logits for one hidden row: `output.weight` (`[dim, vocab]`, a row widened where it is read) times it, each logit a dot accumulated
    /// in f64 and rounded once.
    fn logits(&self, hidden: &[f32]) -> Result<Vec<f32>, ForwardError> {
        if let Some(index) = hidden.iter().position(|v| !v.is_finite()) {
            return Err(ForwardError::NonFinite {
                what: "the head's input",
                index,
            });
        }
        let (d, vocab) = (self.hp.n_embd, self.hp.n_vocab);
        let bytes = joined(&self.head);
        let stride = row_bytes(&self.head.info)?;
        let mut logits = vec![0.0f32; vocab];
        let failed = std::sync::Mutex::new(None);
        let shared = Shared::new(&mut logits);
        par_chunks(vocab, vocab * d, |r| {
            let mut row = vec![0.0f32; d];
            for v in r {
                let stored = &bytes[v * stride..(v + 1) * stride];
                if let Err(e) = dequant_row(self.head.info.ty, stored, &mut row) {
                    failed
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .get_or_insert(e);
                    return;
                }
                let dot = row
                    .iter()
                    .zip(hidden)
                    .fold(0.0f64, |a, (&w, &h)| a + f64::from(w) * f64::from(h));
                // SAFETY: `v` is inside this chunk's range of `0..vocab`, which no other chunk has.
                unsafe { shared.put(v, dot as f32) };
            }
        });
        match failed
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            Some(source) => Err(ForwardError::Decode {
                name: names::output(),
                source,
            }),
            None => Ok(logits),
        }
    }
}

impl fmt::Debug for Model<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Model")
            .field("blocks", &self.blocks.len())
            .field("resident_bytes", &self.resident)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::super::hparams::{Attn, Gdp, Indexer, Moe, Wide};
    use super::super::moe::BiasSpace;
    use super::super::spec::Layout;
    use super::*;
    use gguf::TensorInfo;

    /// A model of 3 blocks (`M-M*E`: a GDP block with a dense FFN, a GDP block alone, an attention block with a MoE) at widths a
    /// test can run in milliseconds. Every kind of block the released pattern has is in it.
    fn tiny() -> Hparams {
        Hparams {
            n_layer: 3,
            n_trunk: 3,
            n_nextn: 0,
            n_embd: 32,
            n_ctx: 128,
            n_vocab: 40,
            rms_eps: 1e-5,
            layout: Layout::parse("M-M*E").unwrap(),
            gdp: Gdp {
                n_qk_heads: 2,
                n_v_heads: 2,
                qk_dim: 8,
                v_dim: 4,
                conv_kernel: 4,
                steps: 3,
                decay_floor: None,
            },
            attn: Attn {
                n_head: 2,
                n_kv: 1,
                head_dim: 8,
                fp8_kv_cache: false,
                indexer: Indexer {
                    n_head: 2,
                    dim: 8,
                    top_k: 16,
                    eps: 1e-6,
                    fp8: false,
                },
            },
            dense_ff: 64,
            clamp_scale: 16.0,
            moe: Moe {
                n_expert: 8,
                top_k: 3,
                ff: 64,
                latent: 32,
                shared_ff: 64,
                routed_scale: 3.16,
                bias_space: BiasSpace::Score,
            },
            wide: Wide {
                streams: 3,
                fp32: false,
            },
            logits_fp32: true,
            mtp: None,
        }
    }

    struct Rng(u64);

    impl Rng {
        /// A value in `[-1, 1)`.
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        }
    }

    /// Every tensor of `hp`'s header with seeded values: F32, the two vocabulary matrices BF16 and the expert stacks MXFP4 with
    /// block scales of 2^-3.
    struct Made(BTreeMap<String, (GgmlType, Vec<u64>, Vec<u8>)>);

    impl Made {
        fn new(hp: &Hparams, seed: u64) -> Made {
            let mut rng = Rng(seed);
            let mut map = BTreeMap::new();
            for (name, dims) in hp.tensors() {
                let n = dims.iter().product::<u64>() as usize;
                let entry = if name.ends_with("_exps.weight") {
                    let mut bytes = vec![0u8; n / 32 * 17];
                    for blk in bytes.as_chunks_mut::<17>().0 {
                        blk[0] = 124;
                        for b in &mut blk[1..] {
                            *b = ((rng.next() + 1.0) * 127.5) as u8;
                        }
                    }
                    (GgmlType::MXFP4, dims, bytes)
                } else {
                    let scale = if dims.len() == 1 {
                        0.5
                    } else {
                        1.0 / (dims[0] as f32).sqrt()
                    };
                    let one = if name.ends_with("norm.weight") {
                        1.0
                    } else {
                        0.0
                    };
                    let vals: Vec<f32> = (0..n).map(|_| one + rng.next() * scale).collect();
                    if name == "token_embd.weight" || name == "output.weight" {
                        let bytes = vals
                            .iter()
                            .flat_map(|&v| gguf::quant::fp32_to_bf16_bits(v).to_le_bytes())
                            .collect();
                        (GgmlType::BF16, dims, bytes)
                    } else {
                        let bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                        (GgmlType::F32, dims, bytes)
                    }
                };
                map.insert(name, entry);
            }
            Made(map)
        }
    }

    impl Tensors<'static> for Made {
        fn part(&self, name: &str) -> Result<Part<'static>, ForwardError> {
            let (ty, dims, bytes) = self.0.get(name).ok_or_else(|| ForwardError::Tensor {
                name: name.to_string(),
                detail: "is not in the test's map".to_string(),
            })?;
            let info = TensorInfo {
                name: name.to_string(),
                dims: dims.clone(),
                ty: *ty,
                offset: 0,
                nbytes: bytes.len() as u64,
            };
            Ok(Part::made(info, bytes.clone(), None))
        }
    }

    fn model(options: Options) -> Model<'static> {
        let hp = tiny();
        let made = Made::new(&hp, 0x9E37_79B9_7F4A_7C15);
        Model::bind(hp, &made, options).unwrap()
    }

    const IDS: [u32; 6] = [3, 17, 5, 17, 39, 0];
    const ALL: Capture = Capture {
        taps: true,
        all_positions: true,
    };

    /// A prompt pass equals the same ids one step at a time, bit for bit: the logits, the hidden row, and every sublayer's streams
    /// at every position (a pass keeps all of them; the step at position `t` keeps its own last).
    #[test]
    fn a_pass_is_its_steps() {
        for options in [
            Options::default(),
            Options {
                residual: Some(Precision::F32),
            },
        ] {
            let m = model(options);
            let mut whole = m.new_session();
            let pass = m.pass(&mut whole, &IDS, ALL).unwrap();
            let mut one = m.new_session();
            let (d, row) = (32, 96);
            let mut last = None;
            for (t, &id) in IDS.iter().enumerate() {
                let step = m.step(&mut one, id, ALL).unwrap();
                let (pt, st) = (pass.taps.as_ref().unwrap(), step.taps.as_ref().unwrap());
                for s in 0..m.hp.layout.sublayers() {
                    let all = &pt.resid_all.as_ref().unwrap()[s];
                    assert_eq!(
                        &all[t * row..(t + 1) * row],
                        &st.resid[s][..],
                        "{options:?} sublayer {s} position {t}: streams differ between pass and steps"
                    );
                }
                last = Some(step);
            }
            let last = last.unwrap();
            assert_eq!(pass.logits, last.logits, "{options:?}: logits");
            assert_eq!(pass.final_hidden, last.final_hidden, "{options:?}: hidden");
            assert_eq!(
                pass.taps.as_ref().unwrap().update,
                last.taps.as_ref().unwrap().update
            );
            assert_eq!(whole.position(), IDS.len());
            assert_eq!(pass.final_hidden.len(), d);
            assert_eq!(pass.logits.len(), 40);
        }
    }

    /// The matrices of a file whose rows are in the types llama.cpp quantizes to (each tensor its own) give the logits of the
    /// same values in F32, bit for bit: every type is widened by `gguf::quant::dequant_row`, the embedding, the head and the
    /// expert stacks among them.
    #[test]
    fn rows_of_every_file_type_are_their_values() {
        const TYPES: [GgmlType; 11] = [
            GgmlType::IQ1_S,
            GgmlType::IQ1_M,
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
            GgmlType::IQ4_XS,
            GgmlType::Q4_K,
            GgmlType::Q8_0,
            GgmlType::BF16,
        ];
        let mut hp = tiny();
        // Rows of whole 256-value super-blocks.
        hp.n_embd = 256;
        hp.dense_ff = 256;
        (hp.moe.latent, hp.moe.ff, hp.moe.shared_ff) = (256, 256, 256);
        (hp.gdp.v_dim, hp.attn.head_dim) = (128, 128);
        for shift in 0..TYPES.len() {
            let mut rng = Rng(0x51 + shift as u64);
            let mut held = Made::new(&hp, 0x9E37_79B9_7F4A_7C15);
            let mut wide = Made::new(&hp, 0x9E37_79B9_7F4A_7C15);
            let mut n = shift;
            for (name, (ty, dims, bytes)) in &mut held.0 {
                let k = dims[0] as usize;
                if dims.len() < 2 || !k.is_multiple_of(256) {
                    continue;
                }
                let to = TYPES[n % TYPES.len()];
                n += 1;
                let rows = dims[1..].iter().product::<u64>() as usize;
                let (per, size) = (to.blck_size().unwrap(), to.type_size().unwrap());
                let row = k / per as usize * size as usize;
                let mut raw = Vec::with_capacity(rows * row);
                while raw.len() < rows * row {
                    let mut block: Vec<u8> = (0..size)
                        .map(|_| ((rng.next() + 1.0) * 127.5) as u8)
                        .collect();
                    match to {
                        GgmlType::BF16 => block = vec![block[0], 0x3c],
                        // Every block opens with its half-precision scale; a Q4_K's offsets follow it.
                        GgmlType::Q4_K => block[..4].copy_from_slice(&[0, 0x10, 0, 0x10]),
                        // An IQ1_M's scale is the top nibbles of its last four words.
                        GgmlType::IQ1_M => {
                            for (at, top) in [(49, 0), (51, 0), (53, 0x40), (55, 0x10)] {
                                block[at] = block[at] & 0xf | top;
                            }
                        }
                        _ => block[..2].copy_from_slice(&[0, 0x14]),
                    }
                    raw.extend(block);
                }
                let mut values = vec![0.0f32; rows * k];
                for (src, dst) in raw.chunks_exact(row).zip(values.chunks_exact_mut(k)) {
                    gguf::quant::dequant_row(to, src, dst).unwrap();
                }
                assert!(values.iter().all(|v| v.is_finite()), "{name} {to}");
                (*ty, *bytes) = (to, raw);
                let flat = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                *wide.0.get_mut(name).unwrap() = (GgmlType::F32, dims.clone(), flat);
            }
            assert!(n - shift > TYPES.len(), "each type at some tensor");
            let logits = |made: &Made| {
                let m = Model::bind(hp.clone(), made, Options::default()).unwrap();
                m.pass(&mut m.new_session(), &IDS, Capture::default())
                    .unwrap()
                    .logits
            };
            let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
            assert_eq!(bits(logits(&held)), bits(logits(&wide)), "shift {shift}");
        }
    }

    /// The header's bias space and decay floor reach the router and the delta-product mixers: the same weights pick by the
    /// key of the space named (each margin the gap of that key, so not negative), and a floor above a head's log decay moves
    /// the first mixer's update where one far below it moves nothing. Mutants: the space fixed to the score in `Model::moe`
    /// leaves the picks equal; the floor left out of `Model::bind` leaves the update equal.
    #[test]
    fn the_bias_space_and_the_decay_floor_are_the_headers() {
        let run = |edit: &dyn Fn(&mut Hparams)| {
            let mut hp = tiny();
            let made = Made::new(&hp, 0x9E37_79B9_7F4A_7C15);
            edit(&mut hp);
            let m = Model::bind(hp, &made, Options::default()).unwrap();
            let out = m.pass(&mut m.new_session(), &IDS, ALL).unwrap();
            out.taps.unwrap()
        };
        let score = run(&|_| {});
        let logit = run(&|hp| hp.moe.bias_space = BiasSpace::Logit);
        let ids = |t: &Taps| -> Vec<Vec<u32>> {
            t.router[0].rows.iter().map(|r| r.ids.clone()).collect()
        };
        assert_ne!(ids(&score), ids(&logit));
        assert!(logit.router[0].rows.iter().all(|r| r.margin >= 0.0));
        let far = run(&|hp| hp.gdp.decay_floor = Some(-20.0));
        let near = run(&|hp| hp.gdp.decay_floor = Some(-1e-3));
        assert_eq!(score.update[0], far.update[0]);
        assert_ne!(score.update[0], near.update[0]);
    }

    /// The taps are the oracle's layout: one entry per sublayer of the pattern, the router's rows at the `E` sublayer, picks
    /// distinct and in range, and a margin that is a key gap (not negative: the picks are the best keys).
    #[test]
    fn the_taps_have_the_oracles_layout() {
        let m = model(Options::default());
        let mut s = m.new_session();
        let out = m.pass(&mut s, &IDS, ALL).unwrap();
        let t = out.taps.unwrap();
        assert_eq!(t.resid.len(), 5);
        assert_eq!(t.update.len(), 5);
        assert!(t.resid.iter().all(|r| r.len() == 96));
        assert!(t.update.iter().all(|u| u.len() == 32));
        assert_eq!(t.router.len(), 1);
        assert_eq!(t.router[0].sublayer, 4);
        assert_eq!(t.router[0].rows.len(), IDS.len());
        for row in &t.router[0].rows {
            let mut ids = row.ids.clone();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(ids.len(), 3);
            assert!(ids.iter().all(|&e| e < 8));
            assert!(row.margin >= 0.0, "margin {}", row.margin);
            assert_eq!(row.weights.len(), 3);
        }
        // The MoE block's update is routed + shared, and the last write is the streams' last state.
        assert_ne!(t.update[4], vec![0.0; 32]);
    }

    /// A session starts from nothing: the expert scratch one sequence left behind changes no answer of another, because a pick is
    /// always widened before its block reads it.
    #[test]
    fn a_second_sequence_starts_clean() {
        let m = model(Options::default());
        let a = m
            .pass(&mut m.new_session(), &IDS, Capture::default())
            .unwrap();
        let mut s = m.new_session();
        m.pass(&mut s, &[1, 2, 3], Capture::default()).unwrap();
        // A second sequence on the same model starts clean and agrees with the first run of the same ids.
        let b = m
            .pass(&mut m.new_session(), &IDS, Capture::default())
            .unwrap();
        assert_eq!(a.logits, b.logits);
    }

    #[test]
    fn refusals_are_named() {
        let m = model(Options::default());
        let mut s = m.new_session();
        assert!(matches!(
            m.pass(&mut s, &[], Capture::default()),
            Err(ForwardError::NoTokens)
        ));
        let e = m.pass(&mut s, &[1, 40], Capture::default()).unwrap_err();
        assert!(
            matches!(
                e,
                ForwardError::TokenId {
                    id: 40,
                    at: 1,
                    vocab: 40
                }
            ),
            "{e}"
        );
        // A refusal before any state moves (no ids, an id past the vocabulary) leaves the session usable.
        assert_eq!(s.position(), 0);
        m.pass(&mut s, &[1], Capture::default()).unwrap();
        assert_eq!(s.position(), 1);

        // A refusal inside a pass poisons the session: row 5 of the embedding is +inf, which no block takes.
        let hp = tiny();
        let mut made = Made::new(&hp, 7);
        let embed = &mut made.0.get_mut("token_embd.weight").unwrap().2;
        for pair in embed[5 * 64..6 * 64].as_chunks_mut::<2>().0 {
            pair.copy_from_slice(&0x7F80u16.to_le_bytes());
        }
        let m = Model::bind(hp.clone(), &made, Options::default()).unwrap();
        let mut s = m.new_session();
        let e = m.pass(&mut s, &[5], Capture::default()).unwrap_err();
        assert!(e.to_string().contains("block 0"), "{e}");
        let e = m.pass(&mut s, &[1], Capture::default()).unwrap_err();
        assert!(
            e.to_string().contains("half advanced"),
            "a refused pass poisons the session: {e}"
        );

        let mut made = Made::new(&hp, 7);
        made.0.remove("blk.1.gdp_q.weight");
        let e = Model::bind(hp.clone(), &made, Options::default()).unwrap_err();
        assert!(
            e.to_string().contains("blk.1.gdp_q.weight")
                && e.to_string().contains("not in the test's map"),
            "{e}"
        );

        let mut made = Made::new(&hp, 7);
        let entry = made.0.get_mut("blk.2.ffn_up_exps.weight").unwrap();
        entry.2.truncate(entry.2.len() - 17);
        let e = Model::bind(hp.clone(), &made, Options::default()).unwrap_err();
        assert!(e.to_string().contains("blk.2.ffn_up_exps.weight"), "{e}");

        let mut made = Made::new(&hp, 7);
        let entry = made.0.get_mut("blk.0.ffn_up.weight").unwrap();
        entry.1 = vec![64, 32];
        let e = Model::bind(hp, &made, Options::default()).unwrap_err();
        assert!(
            e.to_string().contains("blk.0.ffn_up.weight") && e.to_string().contains("dims"),
            "{e}"
        );
    }

    /// A header the attention layer cannot run (an FP8 K/V row over a head of 8 values, an FP8 indexer over heads of 8)
    /// is refused at bind by name. The tensors of such a header have the dims it gives, so the dims check passes, and
    /// the first `new_session` used to panic through `attn_layer`'s `expect`.
    #[test]
    fn a_header_the_attention_layer_refuses_is_refused_at_bind() {
        let refusal = |edit: &dyn Fn(&mut Hparams)| {
            let mut hp = tiny();
            edit(&mut hp);
            let made = Made::new(&hp, 7);
            Model::bind(hp, &made, Options::default()).unwrap_err()
        };
        let e = refusal(&|hp| hp.attn.fp8_kv_cache = true);
        assert!(
            matches!(e, ForwardError::Unsupported(_))
                && e.to_string().contains("head_dim is a multiple of 128"),
            "{e}"
        );
        let e = refusal(&|hp| hp.attn.indexer.fp8 = true);
        assert!(
            matches!(e, ForwardError::Unsupported(_))
                && e.to_string().contains("heads of exactly 128 values"),
            "{e}"
        );
    }

    /// `unemb_logits_in_fp32 false` is refused at bind: the forward returns f32 logits whatever the header says, so a
    /// header that asks for the other case must not load as if it were run.
    #[test]
    fn a_header_that_turns_the_f32_logits_off_is_refused_at_bind() {
        let mut hp = tiny();
        hp.logits_fp32 = false;
        let made = Made::new(&hp, 7);
        let e = Model::bind(hp, &made, Options::default()).unwrap_err();
        assert!(
            matches!(e, ForwardError::Unsupported(_)) && e.to_string().contains("logits_fp32"),
            "{e}"
        );
    }

    /// The header keys a description writes refuse a count the header cannot hold by its key, in the crate's own error
    /// (R9: a public function of `model` does not return a `String`).
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_count_past_u32_is_refused_by_its_key() {
        let mut hp = tiny();
        hp.n_vocab = usize::try_from(u64::from(u32::MAX) + 1).expect("a 64-bit usize");
        let e = hp.keys().unwrap_err();
        assert!(
            matches!(&e, crate::placement::PlacementError::Metadata { key, .. } if key == "vocab_size"),
            "{e}"
        );
        assert!(e.to_string().contains("is not a u32"), "{e}");
    }

    /// Two models of different residual precision differ (the option reaches the arithmetic), and each is deterministic.
    #[test]
    fn the_residual_precision_is_an_option() {
        let served = model(Options::default());
        let exact = model(Options {
            residual: Some(Precision::F32),
        });
        let mut hp = tiny();
        hp.wide.fp32 = true;
        let made = Made::new(&hp, 0x9E37_79B9_7F4A_7C15);
        let by_header = Model::bind(hp, &made, Options::default()).unwrap();
        let a = served
            .pass(&mut served.new_session(), &IDS, Capture::default())
            .unwrap();
        let b = exact
            .pass(&mut exact.new_session(), &IDS, Capture::default())
            .unwrap();
        let a2 = served
            .pass(&mut served.new_session(), &IDS, Capture::default())
            .unwrap();
        assert_eq!(a.logits, a2.logits);
        assert_ne!(a.logits, b.logits);
        let c = by_header
            .pass(&mut by_header.new_session(), &IDS, Capture::default())
            .unwrap();
        assert_eq!(
            b.logits, c.logits,
            "the header's f32 streams are the option's"
        );
        let worst = a
            .logits
            .iter()
            .zip(&b.logits)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 0.5, "bf16 streams moved a logit by {worst}");
    }
}
