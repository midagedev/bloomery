//! The draft's head chain: the final norm, the projection
//! ([`super::HeadSource`]) and what follows it, by kind ([`HeadTail`]): V4.1's
//! Markov loop over the block's positions with the draft-to-target id map,
//! DFlash2's selector ([`super::selector`]), which scores each row's best
//! ids against the row before's and hands the host the lattice to walk, or
//! Hy4.1-flash's correction loop with its confidences ([`super::correction`]).
//!
//! [`Head`] launches the chain over a block's `m` folded rows: `rms_norm`
//! (the head's own gain and epsilon), then the projection, one launch each
//! over the `m` rows. The target's Q6_K matrix takes the shared q8_1
//! quantizer and its row kernel after the norm; the draft's own Q8_0 rows
//! take the norm's f32 rows straight into `q8f32`'s m-column row kernel
//! (`enqueue_q8_0_gemv_mcol`), so that head runs one launch fewer. Each row
//! is bit for bit its `m = 1` launch in both. The logits land in the gemv's
//! layout, `logits[v · m + c]`, which `ds41_markov`'s is: the Q8_0 kernel
//! writes row `v`'s column `c` at `v · y_row + c · y_col`, and
//! `GemvOut::RowMajor` is `(m, 1)`. The Markov loop is `m` serial steps
//! ([`MarkovKernels::enqueue_step`], or [`MarkovKernels::enqueue_step_reduced`]
//! for a reduced head): row 0's previous token is the block's first id, read
//! from the device where the pass's staging put it, row `c`'s the argmax the
//! step before wrote. The last step's argmax buffer holds the block's
//! proposal and, after it, the card's fault word, so [`Head::tokens`]' one
//! readback turns a fault any launch of the pass raised into
//! [`GpuError::Fault`], as [`crate::head::Head`] does for the target. The
//! probabilities of a proposal ([`Head::enqueue_p`]) are one launch of their
//! own, enqueued only for a caller that asks; a confidence head read on the
//! host ([`MarkovConf::Host`], Ling 3.3's) gives them with no launch.
//!
//! # The recurrent Markov loop
//!
//! A recurrent head ([`HeadTail::MarkovRnn`], Mistral Large 4's) caps the
//! projection's logits first when its file states a soft cap, then runs
//! [`super::rnn`]'s loop: a state carried down the rows, the correction
//! from it, the argmax; six launches a row, the module doc's order. Its
//! tables are Q8_0 rows over the target's vocabulary; it takes no map. The
//! loop launches two forms of the row, Mistral Large 4's ([`RnnTail::ROW`])
//! and Inkling 2's ([`RnnTail::ANCHOR`]: the anchor start, the head's context
//! row in the joint input, the folded correction and its constant, the soft
//! cap on the sum, `super::rnn`'s anchor form); a shape of another form is
//! refused by name.
//!
//! Five heads run: the target's K-quant, i-quant or NVFP4 matrix over the
//! target's vocabulary (V4.1's draft reads whichever its target holds; a
//! low-bit one, Q3_K and below and the i-quants, takes the rows in BF16 and is
//! read once for all of them, [`crate::raw_a16`]), the
//! target's resident Q8_0, BF16 or E4M3 matrix in place over
//! its first `n_head` rows (Inkling 2's draft over the target's unpadded
//! ids; the f32 rows go straight to the row kernel, no quantizer), the
//! draft's own Q8_0 rows over the same vocabulary, and
//! the draft's own rows over a reduced one. A reduced head scores `n_head`
//! ids, `markov_w2` and the logits have `n_head` rows, `markov_w1` has the
//! target's `n_prev`, and [`HeadWeights::to_target`] gives each head id its
//! target id. The map is read only inside the Markov loop, where the rows
//! after the first index `markov_w1` by their previous token's target id. The
//! head returns head ids ([`Head::tokens`], [`Head::tokens_p`]); the owner
//! maps them to target ids. [`Head::n_vocab`] counts the logits' rows,
//! `n_head`. A copy of the target's Q8_0 matrix, and any map over the
//! target's matrix (no file needs one), are refused by name.
//!
//! # The selector
//!
//! A selector head launches [`HeadTail::Selector`]'s chain after the
//! projection ([`Head::enqueue_tail`]): four launches, whatever the row
//! count. [`Head::tokens`] and [`Head::tokens_p`] read the lattice back,
//! walk it on the host ([`runtime::selector::walk_p`], no probability
//! floor: the caller cuts by the probability it gets) and return `m`
//! entries: row 0, the anchor, has no id (`u32::MAX`, a probability of NaN),
//! and rows `1..m` the walk's ids and their softmax. The head runs no
//! launch for the probabilities ([`Head::enqueue_p`] is a no-op), and none at
//! all for a block of the anchor alone. Ids are the target's own: a selector
//! head scores the whole vocabulary.
//!
//! # The Markov loop
//!
//! After the head's logits, position `i` of a block adds the bigram
//! correction of its previous token `p`, `logits_i[v] += markov_w2[v] ·
//! markov_w1[p]`, and its argmax is position `i + 1`'s previous token.
//! Serial over `i` by construction.
//!
//! Layouts. Both weights are the file's bf16 `[rank, rows]` as u32 words:
//! row `t` is `rank / 2` words long and starts at word `t * rank / 2`, value
//! `r` in word `r / 2`, the low half for even `r` (little-endian).
//! `markov_w1` has `n_prev` rows, one per previous token, in the target's
//! vocabulary; `markov_w2` has `n_head` rows, one per logit, in the head's.
//! V4.1's draft has one vocabulary (`n_prev = n_head`, [`MarkovWeights`]); a
//! reduced head has `n_head < n_prev` and a map `to_target` from each head id
//! to its target id ([`ReducedMarkovWeights`]). The logits are the head
//! gemv's `m`-row layout, `logits[v * m + c]` for row `c` and `v < n_head`
//! (one row is `m = 1`). A position's previous token is read on the device:
//! row 0's from `first[0]` (the block's last accepted token, a target id
//! already), row `c > 0`'s from `tok[c - 1]`, the argmax the step wrote for
//! row `c - 1`, a head id. With the map off that id is the `w1` row; with it
//! on the row is `to_target[tok[c - 1]]`, and row 0 never maps. A previous
//! token outside its table — a `w1` row at or past `n_prev`, and with the map
//! on a `tok[c - 1]` at or past `n_head` — raises `FaultSite::TokenId`,
//! reads no `w1` word, and makes the row's correction NaN, so every logit of
//! that row is NaN — no value the pass could take for a draft; the pass's
//! readback carries the fault. In a step only `first[0]` or a map entry can
//! be one: the argmax's are below `n_head`.
//!
//! The numeric rule `ds41_markov` holds, and the gate transcribes on the host:
//! bf16 widens to f32 as `bits << 16` (exact), and the dot for entry `v` is
//! `markov-accept`'s order: eight accumulators, `a[l] = fma(w2[v][8j + l],
//! e[8j + l], a[l])` from 0 over the octets `j` ascending, then
//! `((a0 + a4) + (a1 + a5)) + ((a2 + a6) + (a3 + a7))`; the result is added to
//! the logit once, `logit + delta`. One thread per `v`.
//!
//! A step is `ds41_markov` then the `argmax_rows_fault` of [`crate::elem`] over
//! all `m` rows of `n_head` ([`MarkovKernels::enqueue_step`],
//! [`MarkovKernels::enqueue_step_reduced`]): rows below `c` are
//! unchanged since their own step and give the same tokens again; rows above
//! `c` write a token their own step overwrites. The argmax copies the card's
//! fault to `tok[m]` (the first-layer word) and `tok[m + 1]` (its layer's
//! site mask) after the tokens, so the last step's readback of `tok[..m +
//! 2]` carries every fault the pass raised.

use crate::argmax_spread::ArgmaxSpread;
use crate::elem::ElemKernels;
use crate::head_rows::{RowListArgs, RowListKernels};
use crate::mtp::{ArgmaxPArgs, MtpKernels};
use crate::mxfp4::{NV_BLOCK_VALUES, Nvfp4Kernels, Nvfp4Weight};
use crate::q6k_ids::{Q6kIdsArgs, Q6kIdsKernels};
use crate::q8f32::{
    Bf16GemvIdsArgs, Bf16GemvMcolArgs, E4m3Scales, E4m3Weight, F32GemvMcolArgs, GemvOut,
    Mxfp8GemvIdsArgs, Q8_0GemvIdsArgs, Q8_0GemvMcolArgs,
};
use crate::quant_sel::QuantSelKernels;
use crate::raw_a16::{A16Order, RawA16Kernels};
use crate::token_major::TokenMajor;
use crate::{DeviceTensor, Fault, FaultSink, FaultSite, Gpu, GpuError, Q8Act, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;
use gguf::quant::GgmlType;
use std::sync::Arc;

use model::embed::EmbedTable;
use runtime::dspark::confidence::ConfidenceHead;
use runtime::dspark::{BaseHead, DraftVocab, HeadKind, RnnCap, RnnOut, RnnRow, RnnStart};
use runtime::selector::{Lattice, SelectorError, walk_p};

use super::correction::{self, CorrectionKernels, CorrectionTail};
use super::rnn::{self, RnnAnchorArgs, RnnInputArgs, RnnKernels};
use super::selector::{self, SelectArgs, Selector, SelectorTail};
use super::w4a16::{self, Cols, Out, W4a16};
use super::{HeadSource, Q8Rows, TargetHead};

const WHAT: &str = "dspark::head";
/// What the owner's checks name.
const OWNER: &str = "dspark";

/// The head's weights on the card.
pub struct HeadWeights {
    /// The final norm's gain.
    pub norm: DeviceTensor<f32>,
    /// The final norm's epsilon.
    pub eps: f32,
    /// The projection: the target's matrix or the draft's own Q8_0 rows.
    pub source: HeadSource,
    /// What follows the projection.
    pub tail: HeadTail,
}

/// The weights of what follows the head's projection, by kind.
pub enum HeadTail {
    /// V4.1's Markov head.
    Markov(MarkovTail),
    /// DFlash2's selector head.
    Selector(SelectorTail),
    /// Mistral Large 4's recurrent Markov head.
    MarkovRnn(RnnTail),
    /// Hy4.1-flash's low-rank correction head, its confidences with it ([`super::correction`]).
    Correction(Box<CorrectionTail>),
}

/// The recurrent Markov head's tables on the card ([`super::rnn`]), over the
/// target's vocabulary.
pub struct RnnTail {
    /// `markov_w1`: one Q8_0 row of `rank` values per target id (the previous
    /// token); at least a row per head id.
    pub w1: Q8Rows,
    /// The correction's rows, one Q8_0 row of `rank` values per head id: the
    /// file's `markov_w2`, or the folded `W2 = output · hidden_out`
    /// ([`super::fold`]).
    pub w2: Q8Rows,
    /// `joint_proj`: `3 · rank` Q8_0 rows over the row form's joint input
    /// ([`RnnRow::joint_in`]).
    pub joint: Q8Rows,
    /// `joint_proj.bias`: `3 · rank` values.
    pub joint_b: DeviceBuffer<f32>,
    /// The soft cap: on the projection's logits under [`RnnTail::ROW`] (the
    /// correction does not take it), on the sum under [`RnnTail::ANCHOR`];
    /// `None` for a file that states none.
    pub softcap: Option<f32>,
    /// The row form the loop launches: [`RnnTail::ROW`] or
    /// [`RnnTail::ANCHOR`].
    pub row: RnnRow,
    /// The folded correction's constant `c = output · b`, one value per head
    /// id: [`RnnTail::ANCHOR`]'s; `None` under [`RnnTail::ROW`].
    pub c: Option<DeviceBuffer<f32>>,
}

impl RnnTail {
    /// Mistral Large 4's row form: row 0 drafts, the joint row holds no
    /// context row, the cap is on the projection's logits and the correction
    /// is the file's own `markov_w2`.
    pub const ROW: RnnRow = RnnRow {
        start: RnnStart::Row0,
        ctx: false,
        cap: RnnCap::Projection,
        out: RnnOut::Own,
    };

    /// Inkling 2's row form: the loop starts after the anchor, the joint row
    /// holds the head's context row, the cap is on the sum and the correction
    /// runs through the target's output matrix, folded at load.
    pub const ANCHOR: RnnRow = RnnRow {
        start: RnnStart::Anchor,
        ctx: true,
        cap: RnnCap::Sum,
        out: RnnOut::Hidden,
    };

    /// The state's values: `markov_w1`'s row length.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.w1.d.cols() * 32
    }

    /// The loop's first row: 0, or 1 after the anchor.
    #[must_use]
    pub fn start(&self) -> usize {
        match self.row.start {
            RnnStart::Row0 => 0,
            RnnStart::Anchor => 1,
        }
    }

    /// Refuse by name tables the loop has no launch for, over a head of
    /// `n_head` ids and rows of `hidden` values: a row form the loop launches,
    /// `markov_w1` of at least a row per id and the correction a row per id,
    /// both of `rank` values, `joint_proj` and its bias of `3 · rank` rows over
    /// the form's joint input, a soft cap that is finite and not 0, and the
    /// anchor form's constant of a value per id and its cap.
    fn check(&self, n_head: usize, hidden: usize) -> Result<(), GpuError> {
        let refuse = |detail: String| GpuError::shape(WHAT, detail);
        let rank = self.rank();
        if self.row != RnnTail::ROW && self.row != RnnTail::ANCHOR {
            return Err(refuse(format!(
                "a recurrent row {:?}: the loop launches {:?} and {:?}",
                self.row,
                RnnTail::ROW,
                RnnTail::ANCHOR
            )));
        }
        let q8 = |q: &Q8Rows| (q.d.rows(), q.d.cols() * 32, q.qs.rows(), q.qs.cols());
        let w1_rows = self.w1.d.rows().max(n_head);
        for (name, t, rows, k) in [
            ("markov_w1", &self.w1, w1_rows, rank),
            ("markov_w2", &self.w2, n_head, rank),
            (
                "joint_proj",
                &self.joint,
                3 * rank,
                self.row.joint_in(rank, hidden),
            ),
        ] {
            let (d_rows, d_k, qs_rows, qs_cols) = q8(t);
            if rank == 0 || d_rows != rows || d_k != k || qs_rows != rows || qs_cols != k / 4 {
                return Err(refuse(format!(
                    "{name} is {d_rows} rows of {d_k} values ({qs_rows} x {qs_cols} words); a                      recurrent head of rank {rank} over {n_head} ids and rows of {hidden} needs                      {rows} rows of {k}"
                )));
            }
        }
        if self.joint_b.len() != 3 * rank {
            return Err(refuse(format!(
                "a joint_proj bias of {} values; rank {rank} needs {}",
                self.joint_b.len(),
                3 * rank
            )));
        }
        if let Some(cap) = self.softcap
            && (!cap.is_finite() || cap == 0.0)
        {
            return Err(refuse(format!(
                "a logit soft cap of {cap}: finite and not 0"
            )));
        }
        match (self.row == RnnTail::ANCHOR, &self.c) {
            (true, Some(c)) if c.len() == n_head && self.softcap.is_some() => Ok(()),
            (true, Some(c)) => Err(refuse(format!(
                "the anchor form's constant of {} values over {n_head} ids, cap {:?}: a value \
                 per id and a cap",
                c.len(),
                self.softcap
            ))),
            (true, None) => Err(refuse(
                "the anchor form without its folded constant c = output · b".into(),
            )),
            (false, Some(_)) => Err(refuse(
                "a folded constant on the file's own markov_w2: the form adds none".into(),
            )),
            (false, None) => Ok(()),
        }
    }

    /// The device bytes of each table buffer, as allocated: `markov_w1`'s
    /// quants and scales, `markov_w2`'s, `joint_proj`'s, then its bias.
    fn weight_buffers(&self) -> Vec<u64> {
        let mut out = Vec::with_capacity(7);
        for q in [&self.w1, &self.w2, &self.joint] {
            out.push(q.qs.buf().num_bytes() as u64);
            out.push(q.d.buf().num_bytes() as u64);
        }
        out.push(self.joint_b.num_bytes() as u64);
        if let Some(c) = &self.c {
            out.push(c.num_bytes() as u64);
        }
        out
    }
}

/// An NVFP4 matrix's projection, a head on one alone: the gemv over the
/// q8_1 rows (one weight read for up to eight columns), and the copy of its
/// token-major output into the logits' row-major layout.
struct NvProjection {
    gemv: Nvfp4Kernels,
    tm: TokenMajor,
    /// The gemv's output, token-major: `rows · n_head` values.
    stage: DeviceBuffer<f32>,
}

/// The draft's own NVFP4 projection ([`HeadSource::Own4`]): the walk's launches, its columns, and
/// the stage its token-major rows turn through.
struct Own4Projection {
    w4: W4a16,
    x: Cols,
    tm: TokenMajor,
    stage: DeviceBuffer<f32>,
}

/// The projection of a target's matrix over the block's rows in BF16, read once for all of them:
/// a Q4_K one (`q4k_w4a16_rm`) past one row, and a low-bit one ([`crate::raw_a16`], whose module is
/// `raw`) at any. `xb` is the rows' pairs, `rows · hidden / 2` words.
struct A16Projection {
    gemv: Nvfp4Kernels,
    raw: Option<RawA16Kernels>,
    xb: DeviceBuffer<f32>,
}

/// The projection of a Q5_K matrix ([`TargetHead::Q5KInPlace`]) over the head's q8_1 rows: the whole
/// of it as one expert, and past one row the copy of that launch's token-major output into the
/// logits' row-major layout; and for a head that scores lists the launch that reads the rows a list
/// names, row-major itself.
struct Q5kProjection {
    gemv: QuantSelKernels,
    /// The expert a row of the block reads of the matrix as one: 0 for each.
    ids: DeviceBuffer<u32>,
    turn: Option<Turn>,
    listed: Option<RowListKernels>,
}

/// A block's token-major logits, `rows · n_head` values, and the copy that turns them.
struct Turn {
    tm: TokenMajor,
    stage: DeviceBuffer<f32>,
}

impl Q5kProjection {
    /// The projection of blocks of up to `rows` rows over `n_head` ids, with the launch over a list's
    /// rows where `lists`. Load-time only.
    fn new(gpu: &Gpu, (rows, n_head): (usize, usize), lists: bool) -> Result<Self, GpuError> {
        let s = gpu.stream();
        let turn = if rows > 1 {
            Some(Turn {
                tm: TokenMajor::load(gpu.context())?,
                stage: DeviceBuffer::zeroed(s, rows * n_head)?,
            })
        } else {
            None
        };
        let listed = if lists {
            Some(RowListKernels::load(gpu.context())?)
        } else {
            None
        };
        Ok(Q5kProjection {
            gemv: QuantSelKernels::load(gpu.context(), gpu.fault_word())?,
            ids: DeviceBuffer::zeroed(s, rows)?,
            turn,
            listed,
        })
    }

    /// `y = w · act`, row-major over `act`'s columns: a block past one row reads each weight once for
    /// all of them ([`QuantSelKernels::enqueue_gemv_q5k_dense`]) and is turned.
    fn enqueue(
        &mut self,
        s: &CudaStream,
        w: &DeviceTensor<u32>,
        act: &Q8Act,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (m, dense) = (act.m(), (w, act, &self.ids));
        if m == 1 {
            return self.gemv.enqueue_gemv_q5k_dense(s, dense, fault, y);
        }
        let turn = self.turn.as_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "the Q5_K projection's stage (a head of more than one row holds it)",
        })?;
        self.gemv
            .enqueue_gemv_q5k_dense(s, dense, fault, &mut turn.stage)?;
        turn.tm.enqueue(s, &turn.stage, m, w.rows(), y)
    }

    /// The rows of `w` that `map` names, row-major over `act`'s columns.
    fn enqueue_listed(
        &self,
        s: &CudaStream,
        (w, map): (&DeviceTensor<u32>, &DeviceBuffer<u32>),
        act: &Q8Act,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let listed = self.listed.as_ref().ok_or(GpuError::State {
            what: WHAT,
            missing: "the Q5_K projection of listed rows (a selector's head holds it)",
        })?;
        let args = RowListArgs {
            w,
            act,
            map: Some(map),
            no_map: map,
            rows: map.len(),
            m: act.m(),
            y,
            fault,
        };
        listed.enqueue(s, GgmlType::Q5_K, args)
    }

    fn bytes(&self) -> u64 {
        let stage = self.turn.as_ref().map_or(0, |t| t.stage.num_bytes());
        (self.ids.num_bytes() + stage) as u64
    }
}

/// The correction loop's kernels and its buffers, a correction head's alone.
struct Correction {
    k: CorrectionKernels,
    nv: W4a16,
    top: ArgmaxSpread,
    /// The products' columns: the normed hidden rows, the previous ids' rows, the scaled low rows.
    xh: Cols,
    xs: Cols,
    /// The projection before the correction, `[id][row]`.
    base: DeviceBuffer<f32>,
    /// `norm_h` of the block's normed rows, `rows · hidden`.
    hn: DeviceBuffer<f32>,
    /// The hidden half of the gate and up product, `rows · 2 · inter`.
    gu: DeviceBuffer<f32>,
    /// The previous ids' table rows, `rows · hidden`.
    en: DeviceBuffer<f32>,
    /// Their half of the gate and up product, `rows · 2 · inter`.
    ge: DeviceBuffer<f32>,
    /// The gated products, `rows · inter`.
    act: DeviceBuffer<f32>,
    /// The down products and their scaled form, `rows · rank` each.
    low: DeviceBuffer<f32>,
    scaled: DeviceBuffer<f32>,
    /// The corrections, a row of one value a head id.
    delta: DeviceBuffer<f32>,
    /// The confidence product's rows, `rows · (hidden + rank)`, and its output, a value a row.
    cx: DeviceBuffer<f32>,
    conf: DeviceBuffer<f32>,
    conf_read: std::sync::Mutex<crate::tensor::PinnedRead<f32>>,
}

impl Correction {
    fn new(
        gpu: &Gpu,
        t: &CorrectionTail,
        (n_head, hidden, rows): (usize, usize, usize),
    ) -> Result<Correction, GpuError> {
        let z = |n: usize| DeviceBuffer::zeroed(gpu.stream(), n);
        let (rank, inter) = (t.rank(), t.inter());
        Ok(Correction {
            k: CorrectionKernels::load(gpu.context())?,
            nv: W4a16::load(
                gpu.context(),
                gpu.stream(),
                w4a16::part_len(2 * inter, hidden, rows).max(w4a16::part_len(n_head, rank, rows)),
            )?,
            top: ArgmaxSpread::new(gpu.context(), gpu.stream(), rows)?,
            xh: Cols::new(gpu.stream(), hidden)?,
            xs: Cols::new(gpu.stream(), rank)?,
            base: z(n_head * rows)?,
            hn: z(rows * hidden)?,
            gu: z(rows * 2 * inter)?,
            en: z(rows * hidden)?,
            ge: z(rows * 2 * inter)?,
            act: z(rows * inter)?,
            low: z(rows * rank)?,
            scaled: z(rows * rank)?,
            delta: z(rows * n_head)?,
            cx: z(rows * (hidden + rank))?,
            conf: z(rows)?,
            conf_read: std::sync::Mutex::new(crate::tensor::PinnedRead::new(gpu.context(), rows)?),
        })
    }

    fn bytes(&self) -> u64 {
        [
            &self.hn,
            &self.gu,
            &self.en,
            &self.ge,
            &self.act,
            &self.low,
            &self.scaled,
            &self.delta,
            &self.cx,
            &self.conf,
            &self.base,
        ]
        .iter()
        .map(|b| b.num_bytes() as u64)
        .sum::<u64>()
            + (self.xh.buf.num_bytes() + self.xs.buf.num_bytes()) as u64
            + self.nv.bytes()
            + self.top.bytes() as u64
    }
}

/// The recurrent loop's kernels and its buffers, a recurrent head's alone.
struct Rnn {
    k: RnnKernels,
    /// The joint input, `2 · rank + hidden` values.
    x: DeviceBuffer<f32>,
    /// `joint_proj`'s output, `3 · rank`.
    joint: DeviceBuffer<f32>,
    /// The state, `rank`.
    state: DeviceBuffer<f32>,
    /// The correction vector, `rank`.
    e: DeviceBuffer<f32>,
    /// The correction, one value per head id.
    delta: DeviceBuffer<f32>,
}

impl Rnn {
    fn bytes(&self) -> u64 {
        (self.x.num_bytes()
            + self.joint.num_bytes()
            + self.state.num_bytes()
            + self.e.num_bytes()
            + self.delta.num_bytes()) as u64
    }
}

/// The Markov head's tables on the card.
pub struct MarkovTail {
    /// The Markov term's input table, one row per target id (the previous
    /// token): bf16 values two to a word.
    pub markov_w1: DeviceTensor<u32>,
    /// The Markov term's output table, one row per head id: bf16 values two
    /// to a word.
    pub markov_w2: DeviceTensor<u32>,
    /// A reduced head's draft-to-target map on the card, `n_head` words: the
    /// Markov loop's rows after the first index `markov_w1` with it.
    pub to_target: Option<DeviceBuffer<u32>>,
    /// The file's confidence head.
    pub conf: Option<MarkovConf>,
}

/// A Markov draft's confidence head.
pub enum MarkovConf {
    /// The projection (hidden plus rank) and its bias, carried with the weights:
    /// nothing reads them, and a proposal's probabilities are the logits' softmax.
    Carried(DeviceTensor<f32>, f32),
    /// Read on the host ([`Head::tokens_conf`]): a proposal's probabilities are this
    /// head's, and no launch is made for them. The previous ids' rows are read from the
    /// file's `markov_w1` where it is mapped, a few a proposal.
    Host(ConfidenceHead, EmbedTable),
}

impl HeadTail {
    /// The draft-to-target map, a Markov head's alone.
    fn map(&self) -> Option<&DeviceBuffer<u32>> {
        match self {
            HeadTail::Markov(t) => t.to_target.as_ref(),
            HeadTail::Selector(_) | HeadTail::MarkovRnn(_) | HeadTail::Correction(_) => None,
        }
    }
}

impl MarkovTail {
    /// Refuse by name tables the Markov loop has no launch for, over a head
    /// of `n_head` ids: the rows and width of both tables and the map.
    fn check(&self, stream: &CudaStream, n_head: usize) -> Result<(), GpuError> {
        let refuse = |detail: String| GpuError::shape(WHAT, detail);
        let n_prev = if self.to_target.is_some() {
            self.markov_w1.rows()
        } else {
            n_head
        };
        for (name, t, need, ids) in [
            ("markov_w1", &self.markov_w1, n_prev, "previous-token"),
            ("markov_w2", &self.markov_w2, n_head, "head"),
        ] {
            if t.rows() != need || t.cols() != MARKOV_ROW_WORDS || need == 0 {
                return Err(refuse(format!(
                    "{name} is {} x {} words; the {need} {ids} ids need {need} x \
                     {MARKOV_ROW_WORDS}",
                    t.rows(),
                    t.cols()
                )));
            }
        }
        if let Some(map) = &self.to_target {
            if map.len() != n_head {
                return Err(refuse(format!(
                    "a draft-to-target map of {} words for a head of {n_head} ids",
                    map.len()
                )));
            }
            let host = map.to_host_vec(stream)?;
            if let Some((d, &t)) = host
                .iter()
                .enumerate()
                .find(|&(_, &t)| t as usize >= n_prev)
            {
                return Err(refuse(format!(
                    "head id {d} maps to target id {t}, past the {n_prev} ids of markov_w1"
                )));
            }
        }
        Ok(())
    }
}

impl HeadWeights {
    /// The kind these weights are, in a shape's terms.
    #[must_use]
    pub fn kind(&self) -> HeadKind {
        match &self.tail {
            HeadTail::Markov(t) => HeadKind::Markov {
                rank: 2 * t.markov_w1.cols(),
                confidence: t.conf.is_some(),
            },
            HeadTail::Selector(t) => HeadKind::Selector {
                rank: 4 * t.pred.qs.cols(),
                top_k: t.top_k,
            },
            HeadTail::MarkovRnn(t) => HeadKind::MarkovRnn {
                rank: t.rank(),
                row: t.row,
            },
            HeadTail::Correction(t) => HeadKind::Correction {
                rank: t.rank(),
                slots: t.slots(),
            },
        }
    }

    /// Refuse by name weights that are not the head `kind` and `vocab` of
    /// a shape ask for: the kind itself, the Markov rank the kernel is built
    /// for, the selector's rank and top-k, and a vocabulary and a
    /// draft-to-target map that are one map (the owner maps the head's ids
    /// through the shape's and the Markov step through the device's). Load-time
    /// only.
    pub fn check_against(
        &self,
        gpu: &Gpu,
        kind: &HeadKind,
        vocab: &DraftVocab,
    ) -> Result<(), GpuError> {
        let refuse = |detail: String| GpuError::shape(OWNER, detail);
        match (&self.tail, kind) {
            (HeadTail::Markov(t), HeadKind::Markov { rank, .. }) => {
                if *rank != MARKOV_RANK {
                    return Err(refuse(format!(
                        "a Markov rank of {rank}; the head's kernel takes {MARKOV_RANK}"
                    )));
                }
                match (vocab, &t.to_target) {
                    (DraftVocab::Full { .. }, None) => Ok(()),
                    (
                        DraftVocab::Reduced {
                            to_target,
                            n_target,
                        },
                        Some(map),
                    ) => {
                        if t.markov_w1.rows() != *n_target {
                            return Err(refuse(format!(
                                "markov_w1 of {} rows for a reduced vocabulary over the target's \
                                 {n_target} ids",
                                t.markov_w1.rows()
                            )));
                        }
                        if map.to_host_vec(gpu.stream())? != *to_target {
                            return Err(refuse(
                                "the head's draft-to-target map differs from the shape's".into(),
                            ));
                        }
                        Ok(())
                    }
                    (DraftVocab::Full { .. }, Some(_)) => Err(refuse(
                        "a draft-to-target map on the head of a full vocabulary".into(),
                    )),
                    (DraftVocab::Reduced { .. }, None) => Err(refuse(
                        "a reduced vocabulary whose head carries no draft-to-target map".into(),
                    )),
                }
            }
            (HeadTail::Selector(t), HeadKind::Selector { rank, top_k }) => {
                if *rank != selector::RANK || *top_k != t.top_k {
                    return Err(refuse(format!(
                        "a selector of rank {rank} and top-k {top_k} over tables of rank {} and \
                         top-k {}; the kernels take {} and {}",
                        4 * t.pred.qs.cols(),
                        t.top_k,
                        selector::RANK,
                        selector::TOP_K
                    )));
                }
                match vocab {
                    DraftVocab::Full { .. } => Ok(()),
                    DraftVocab::Reduced { .. } => Err(refuse(
                        "a selector head over a reduced vocabulary: its tables are the target's"
                            .into(),
                    )),
                }
            }
            (HeadTail::MarkovRnn(t), HeadKind::MarkovRnn { rank, row }) => {
                if *rank != t.rank() {
                    return Err(refuse(format!(
                        "a recurrent Markov rank of {rank} over tables of rank {}",
                        t.rank()
                    )));
                }
                if *row != t.row {
                    return Err(refuse(format!(
                        "a recurrent row {row:?} over tables of the row {:?}",
                        t.row
                    )));
                }
                match vocab {
                    DraftVocab::Full { .. } => Ok(()),
                    DraftVocab::Reduced { .. } => Err(refuse(
                        "a recurrent head over a reduced vocabulary: its tables are the target's"
                            .into(),
                    )),
                }
            }
            (HeadTail::Correction(t), HeadKind::Correction { rank, slots }) => {
                if (*rank, *slots) != (t.rank(), t.slots()) {
                    return Err(refuse(format!(
                        "a correction of rank {rank} over {slots} rows on tables of rank {} and {} \
                         scales",
                        t.rank(),
                        t.slots()
                    )));
                }
                match vocab {
                    DraftVocab::Full { .. } => Ok(()),
                    DraftVocab::Reduced { .. } => Err(refuse(
                        "a correction head over a reduced vocabulary: its tables are the target's"
                            .into(),
                    )),
                }
            }
            (HeadTail::Correction(_), kind) => Err(refuse(format!(
                "a shape with a {kind:?} head over correction weights"
            ))),
            (HeadTail::Markov(_), kind) => Err(refuse(format!(
                "a shape with a {kind:?} head over Markov weights"
            ))),
            (HeadTail::MarkovRnn(_), kind) => Err(refuse(format!(
                "a shape with a {kind:?} head over recurrent Markov weights"
            ))),
            (HeadTail::Selector(_), kind) => Err(refuse(format!(
                "a shape with a {kind:?} head over selector weights"
            ))),
        }
    }
}

/// The Markov rank this kernel is built for (`markov_w1`'s row length).
pub const MARKOV_RANK: usize = 256;
/// u32 words of one rank-long bf16 row.
pub const MARKOV_ROW_WORDS: usize = MARKOV_RANK / 2;
const MARKOV_THREADS: u32 = 256;
const _: () = assert!(MARKOV_ROW_WORDS <= MARKOV_THREADS as usize && MARKOV_RANK.is_multiple_of(8));

/// The two bf16 values of word `w`, widened: value `2i` then `2i + 1`.
#[inline(always)]
fn bf16_pair(w: u32) -> (f32, f32) {
    (f32::from_bits(w << 16), f32::from_bits(w & 0xffff_0000))
}

/// The dot of `w2` row `v` with `e` in the module doc's order.
///
/// SAFETY: `w2.len() >= (v + 1) * MARKOV_ROW_WORDS` and `e` points at
/// [`MARKOV_RANK`] readable f32.
#[inline(always)]
unsafe fn markov_dot(w2: &[u32], v: usize, e: *const f32) -> f32 {
    let base = v * MARKOV_ROW_WORDS;
    let mut a = [0.0f32; 8];
    let mut j = 0usize;
    while j < MARKOV_RANK / 8 {
        // SAFETY: base + 4j + 3 < base + 128 <= w2.len(), and 8j + 7 < 256,
        // by this fn's contract.
        let (w0, w1, w2v, w3, e8) = unsafe {
            let o = base + 4 * j;
            (
                *w2.get_unchecked(o),
                *w2.get_unchecked(o + 1),
                *w2.get_unchecked(o + 2),
                *w2.get_unchecked(o + 3),
                e.add(8 * j),
            )
        };
        let (x0, x1) = bf16_pair(w0);
        let (x2, x3) = bf16_pair(w1);
        let (x4, x5) = bf16_pair(w2v);
        let (x6, x7) = bf16_pair(w3);
        // SAFETY: e8 .. e8 + 8 is inside e's MARKOV_RANK values.
        unsafe {
            a[0] = x0.mul_add(*e8, a[0]);
            a[1] = x1.mul_add(*e8.add(1), a[1]);
            a[2] = x2.mul_add(*e8.add(2), a[2]);
            a[3] = x3.mul_add(*e8.add(3), a[3]);
            a[4] = x4.mul_add(*e8.add(4), a[4]);
            a[5] = x5.mul_add(*e8.add(5), a[5]);
            a[6] = x6.mul_add(*e8.add(6), a[6]);
            a[7] = x7.mul_add(*e8.add(7), a[7]);
        }
        j += 1;
    }
    ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]))
}

#[cuda_module]
mod markov_kernels {
    use super::*;

    /// Row `row`'s Markov correction (the module doc's rule): every block
    /// gathers the previous token's `w1` row into shared memory, widened, and
    /// thread `v < n_head` adds `w2[v] · e` into `logits[v * m + row]`. With
    /// `map` on and `row > 0` the previous token `tok[row - 1]` is a head id
    /// and `to_target` gives its `w1` row; `map` off reads no `to_target`
    /// word, and any buffer stands in for it. A previous token outside its
    /// table raises [`FaultSite::TokenId`] on `fault` (thread 0 of the grid)
    /// and gathers NaN instead of a row.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            w1.len() >= 128 * n_prev,
            w2.len() >= 128 * n_head,
            to_target.len() >= n_head * map,
            first.len() >= 1,
            tok.len() >= m,
            logits.len() >= n_head * m,
            row < m,
            n_prev >= 1,
            n_head >= 1,
            map <= 1
        )
    )]
    pub fn ds41_markov(
        w1: &[u32],
        w2: &[u32],
        to_target: &[u32],
        first: &[u32],
        tok: &[u32],
        n_prev: u32,
        n_head: u32,
        m: u32,
        row: u32,
        map: u32,
        fault: FaultSink,
        mut logits: DisjointSlice<f32>,
    ) {
        static mut E: SharedArray<f32, MARKOV_RANK> = SharedArray::UNINIT;

        let tid = thread::threadIdx_x() as usize;
        // SAFETY: E is this block's own shared allocation; thread tid <
        // 128 alone writes slots 2tid and 2tid + 1 before the barrier.
        let e = unsafe { SharedArray::as_raw_mut_ptr(&raw mut E) };
        if tid < MARKOV_ROW_WORDS {
            // The `w1` row: the previous token itself, or with the map on a
            // head id's target; `listed` is false for a head id past the map.
            //
            // SAFETY: first.len() >= 1 and row - 1 < m <= tok.len() by the
            // launch contract; to_target.len() >= n_head * map = n_head when
            // the map is on, and the read is of q < n_head.
            let (listed, p) = unsafe {
                let q = if row == 0 {
                    *first.get_unchecked(0)
                } else {
                    *tok.get_unchecked(row as usize - 1)
                };
                if map == 0 || row == 0 {
                    (true, q)
                } else if q < n_head {
                    (true, *to_target.get_unchecked(q as usize))
                } else {
                    (false, q)
                }
            };
            let (lo, hi) = if listed && p < n_prev {
                // SAFETY: p < n_prev, so word p*128 + tid < 128*n_prev <=
                // w1.len().
                bf16_pair(unsafe { *w1.get_unchecked(p as usize * MARKOV_ROW_WORDS + tid) })
            } else {
                if thread::index_1d().get() == 0 {
                    fault.raise(FaultSite::TokenId);
                }
                (f32::NAN, f32::NAN)
            };
            // SAFETY: the two slots are this thread's.
            unsafe {
                *e.add(2 * tid) = lo;
                *e.add(2 * tid + 1) = hi;
            }
        }
        thread::sync_threads();
        let v = thread::index_1d().get();
        if v >= n_head as usize {
            return;
        }
        // SAFETY: v < n_head, w2.len() >= 128*n_head; e holds 256 values
        // written before the barrier.
        let delta = unsafe { markov_dot(w2, v, e) };
        let at = v * m as usize + row as usize;
        // SAFETY: at < n_head*m <= logits.len(); one thread per v.
        unsafe {
            let l = logits.get_unchecked_mut(at);
            *l += delta;
        }
    }
}

/// The Markov head's weights on the card, the file's bf16 bits as words,
/// for a draft with one vocabulary (V4.1's): no map, `n_prev = n_head`.
pub struct MarkovWeights<'a> {
    /// `markov_w1`: `n_vocab` rows of [`MARKOV_ROW_WORDS`] words.
    pub w1: &'a DeviceTensor<u32>,
    /// `markov_w2`: the same shape.
    pub w2: &'a DeviceTensor<u32>,
}

/// The Markov head's weights of a reduced head, whose logits cover the head's
/// vocabulary but whose previous token is a target id.
pub struct ReducedMarkovWeights<'a> {
    /// `markov_w1`: `n_prev` rows of [`MARKOV_ROW_WORDS`] words, one per
    /// target id.
    pub w1: &'a DeviceTensor<u32>,
    /// `markov_w2`: `n_head` rows of [`MARKOV_ROW_WORDS`] words, one per head
    /// id (the logits' rows).
    pub w2: &'a DeviceTensor<u32>,
    /// Each head id's target id, `d + d2t[d]` in the file's terms: at least
    /// `n_head` words, the first `n_head` each below `n_prev`.
    pub to_target: &'a DeviceBuffer<u32>,
}

/// The tables of one launch; `to_target` is `None` for one vocabulary.
struct Tables<'a> {
    w1: &'a DeviceTensor<u32>,
    w2: &'a DeviceTensor<u32>,
    to_target: Option<&'a DeviceBuffer<u32>>,
}

/// The loaded Markov module. Owns no stream.
pub struct MarkovKernels {
    module: markov_kernels::LoadedModule,
}

impl MarkovKernels {
    /// Load this module's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<MarkovKernels, GpuError> {
        // SAFETY: this crate owns the embedded device bundle produced for the
        // module above; each launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(markov_kernels, ctx)? };
        Ok(MarkovKernels { module })
    }

    /// Enqueue row `row`'s correction (`ds41_markov`) into `logits` (`m`
    /// rows, `logits[v * m + c]`), its previous token `first[0]` for row 0
    /// and `tok[row - 1]` otherwise; a previous token past the vocabulary
    /// raises [`FaultSite::TokenId`] on `fault`. Asynchronous,
    /// allocation-free, capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "one launch's buffers, its row and the fault word, all distinct roles"
    )]
    pub fn enqueue_add(
        &self,
        stream: &CudaStream,
        w: &MarkovWeights<'_>,
        first: &DeviceBuffer<u32>,
        tok: &DeviceBuffer<u32>,
        m: usize,
        row: usize,
        fault: FaultSink,
        logits: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let t = Tables {
            w1: w.w1,
            w2: w.w2,
            to_target: None,
        };
        self.launch_add(
            "MarkovKernels::enqueue_add",
            stream,
            &t,
            first,
            tok,
            m,
            row,
            fault,
            logits,
        )
    }

    /// [`Self::enqueue_add`] for a reduced head: `w1` has `n_prev` rows and
    /// `w2` and the logits `n_head`, row `c > 0`'s previous token `tok[c - 1]`
    /// is a head id and indexes `w1` through `to_target`, and row 0's
    /// `first[0]` is a target id. A head id at or past `n_head`, or a target
    /// id at or past `n_prev`, raises [`FaultSite::TokenId`] on `fault`.
    /// Asynchronous, allocation-free, capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "one launch's buffers, its row and the fault word, all distinct roles"
    )]
    pub fn enqueue_add_reduced(
        &self,
        stream: &CudaStream,
        w: &ReducedMarkovWeights<'_>,
        first: &DeviceBuffer<u32>,
        tok: &DeviceBuffer<u32>,
        m: usize,
        row: usize,
        fault: FaultSink,
        logits: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let t = Tables {
            w1: w.w1,
            w2: w.w2,
            to_target: Some(w.to_target),
        };
        self.launch_add(
            "MarkovKernels::enqueue_add_reduced",
            stream,
            &t,
            first,
            tok,
            m,
            row,
            fault,
            logits,
        )
    }

    /// One launch of `ds41_markov`: `n_prev` is `w1`'s rows and `n_head`
    /// `w2`'s; without a map they are one vocabulary.
    #[allow(
        clippy::too_many_arguments,
        reason = "one launch's buffers, its row and the fault word, all distinct roles"
    )]
    fn launch_add(
        &self,
        what: &'static str,
        stream: &CudaStream,
        t: &Tables<'_>,
        first: &DeviceBuffer<u32>,
        tok: &DeviceBuffer<u32>,
        m: usize,
        row: usize,
        fault: FaultSink,
        logits: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (n_prev, n_head) = (t.w1.rows(), t.w2.rows());
        let map_len = t.to_target.map(DeviceBuffer::len);
        if (map_len.is_none() && n_prev != n_head)
            || map_len.is_some_and(|len| len < n_head)
            || t.w1.cols() != MARKOV_ROW_WORDS
            || t.w2.cols() != MARKOV_ROW_WORDS
            || n_prev == 0
            || n_head == 0
            || first.is_empty()
            || m == 0
            || row >= m
            || tok.len() < m
            || logits.len() < n_head * m
        {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "w1 {}x{} w2 {}x{} (need n_prev x {MARKOV_ROW_WORDS}, n_head x {MARKOV_ROW_WORDS}; \
                     one vocabulary without a map), map {map_len:?} (need {n_head}), first {}, \
                     m {m} row {row}, tok {}, logits {} (need {})",
                    t.w1.rows(),
                    t.w1.cols(),
                    t.w2.rows(),
                    t.w2.cols(),
                    first.len(),
                    tok.len(),
                    logits.len(),
                    n_head * m
                ),
            });
        }
        let grid = launch_u32(what, "grid", n_head.div_ceil(MARKOV_THREADS as usize))?;
        let (np, nh, mm, r) = (
            launch_u32(what, "n_prev", n_prev)?,
            launch_u32(what, "n_head", n_head)?,
            launch_u32(what, "m", m)?,
            launch_u32(what, "row", row)?,
        );
        // Map off: the kernel reads no `to_target` word, so `first` stands in.
        let (map, to_target) = t.to_target.map_or((0, first), |d| (1, d));
        let prep = self
            .module
            .prepare_ds41_markov(LaunchConfig1D::new(grid, MARKOV_THREADS, 0))?;
        self.module.ds41_markov(
            stream,
            &prep,
            t.w1.buf(),
            t.w2.buf(),
            to_target,
            first,
            tok,
            np,
            nh,
            mm,
            r,
            map,
            fault,
            logits,
        )?;
        Ok(())
    }

    /// One Markov step: [`Self::enqueue_add`] for row `row`, then
    /// `argmax_rows_fault` over the `m` rows into `tok[..m]` and `fault`'s
    /// two words into `tok[m..m + 2]` (`tok` holds `m + 2`) — `tok[row]` is
    /// then row `row + 1`'s previous token. `fault` is also what the correction's
    /// out-of-vocabulary previous token raises into. Asynchronous,
    /// allocation-free, capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "one step's buffers, its row and the fault word, all distinct roles"
    )]
    pub fn enqueue_step(
        &self,
        stream: &CudaStream,
        elem: &ElemKernels,
        w: &MarkovWeights<'_>,
        first: &DeviceBuffer<u32>,
        tok: &mut DeviceBuffer<u32>,
        m: usize,
        row: usize,
        fault: FaultSink,
        logits: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.enqueue_add(stream, w, first, tok, m, row, fault, logits)?;
        elem.enqueue_argmax_rows_fault(stream, logits, w.w2.rows(), m, fault, tok)
    }

    /// [`Self::enqueue_step`] for a reduced head: [`Self::enqueue_add_reduced`]
    /// for row `row`, then the argmax over the `n_head` rows of each of the
    /// `m` columns — `tok[row]` is a head id, the next row's previous token
    /// through `to_target`. Asynchronous, allocation-free, capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "one step's buffers, its row and the fault word, all distinct roles"
    )]
    pub fn enqueue_step_reduced(
        &self,
        stream: &CudaStream,
        elem: &ElemKernels,
        w: &ReducedMarkovWeights<'_>,
        first: &DeviceBuffer<u32>,
        tok: &mut DeviceBuffer<u32>,
        m: usize,
        row: usize,
        fault: FaultSink,
        logits: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.enqueue_add_reduced(stream, w, first, tok, m, row, fault, logits)?;
        elem.enqueue_argmax_rows_fault(stream, logits, w.w2.rows(), m, fault, tok)
    }
}

const _: () = assert!(Head::MAX_ROWS == selector::MAX_ROWS);

/// The head chain's buffers and weights, for blocks of up to
/// [`Head::MAX_ROWS`] rows.
pub struct Head {
    w: HeadWeights,
    markov: MarkovKernels,
    mtp: MtpKernels,
    normed: DeviceBuffer<f32>,
    /// The quantized rows, one scratch per row count (`Q8Act` fixes its
    /// columns). Empty for a head on the draft's own Q8_0 rows, whose row
    /// kernel takes the f32 rows.
    acts: Vec<Q8Act>,
    logits: DeviceBuffer<f32>,
    /// Each row's argmax, a head id, then the fault's first-layer word at
    /// `tok[m]` and its layer's site mask at `tok[m + 1]`; after the loop, the
    /// block's proposal. `rows + 2` words.
    tok: DeviceBuffer<u32>,
    /// [`Head::enqueue_p`]'s readback: each row's token, its probability's
    /// bits, then the fault's two words. `2 · rows + 2` words.
    probs: DeviceBuffer<u32>,
    /// Reusable pinned host readback buffers for `tok` and `probs`.
    tok_read: std::sync::Mutex<crate::tensor::PinnedRead<u32>>,
    probs_read: std::sync::Mutex<crate::tensor::PinnedRead<u32>>,
    /// The normed rows' readback, for a confidence head read on the host.
    normed_read: Option<std::sync::Mutex<crate::tensor::PinnedRead<f32>>>,
    /// That launch's ticket count: one word, zero between launches.
    done: DeviceBuffer<u32>,
    /// The stand-in for the row map the probabilities' argmax takes none of.
    no_map: DeviceBuffer<u32>,
    hidden: usize,
    rows: usize,
    /// Ids the head scores: the logits' rows and `markov_w2`'s.
    n_head: usize,
    /// The selector's launches and buffers: the selector kind's alone.
    sel: Option<Selector>,
    /// The recurrent loop's kernels and buffers: the recurrent kind's alone.
    rnn: Option<Rnn>,
    /// The correction loop's kernels and buffers: the correction kind's alone.
    cor: Option<Correction>,
    /// An NVFP4 matrix's projection: its gemv, which writes token-major,
    /// and the copy of a block's columns into the logits' row-major layout.
    nv: Option<NvProjection>,
    /// A Q5_K matrix's projection, over the whole matrix and over a list's rows.
    q5k: Option<Q5kProjection>,
    /// The own NVFP4 rows' projection.
    own4: Option<Own4Projection>,
    /// A Q4_K or low-bit matrix's projection over BF16 rows.
    a16: Option<A16Projection>,
    /// The Q6_K projection of listed rows, for a selector over such a matrix.
    q6k_ids: Option<Q6kIdsKernels>,
    /// The head's context row, `hidden` values: a recurrent head whose joint
    /// row reads one ([`RnnTail::ANCHOR`]). The owner's append writes it.
    ctx: Option<DeviceBuffer<f32>>,
}

/// The rows of the matrix a projection reads.
#[derive(Clone, Copy)]
pub enum HeadRows<'a> {
    /// Every row: the head's whole vocabulary.
    Whole,
    /// As many as the map's words; row `v` is id `map[v]`. A head with [`Head::mapped`] takes it.
    Listed(&'a DeviceBuffer<u32>),
}

impl HeadRows<'_> {
    /// The rows, of a head of `n` ids.
    fn count(&self, n: usize) -> usize {
        match self {
            HeadRows::Whole => n,
            HeadRows::Listed(map) => map.len(),
        }
    }
}

impl Head {
    /// The most rows a block holds: a DFlash2 block of 16 over Q8_0 rows, or over the target's Q4_K,
    /// NVFP4 or low-bit matrix in place ([`Head::NARROW_ROWS`] over any other projection).
    pub const MAX_ROWS: usize = 16;

    /// The most columns the q8_1 and f32 row kernels take. Q8_0 rows (the draft's own, or the
    /// target's in place) take [`Head::MAX_ROWS`] as launches of eight, and the target's Q4_K, NVFP4
    /// and low-bit matrices as one launch over BF16 rows; a block over any other holds this many.
    pub const NARROW_ROWS: usize = 8;

    /// Launches of a block of any row count before the Markov loop, on the
    /// target's Q6_K matrix (norm, quantizer, projection); the draft's own
    /// Q8_0 rows take one fewer, no quantizer.
    pub const LOGIT_LAUNCHES: usize = 3;

    /// The most rows of a block a head over `source` takes.
    #[must_use]
    pub fn most_rows(source: &HeadSource) -> usize {
        match source {
            HeadSource::Own(_)
            | HeadSource::Target(
                TargetHead::Q8_0InPlace { .. }
                | TargetHead::Q4KInPlace(_)
                | TargetHead::Nvfp4InPlace { .. }
                | TargetHead::LowBitInPlace { .. },
            ) => Head::MAX_ROWS,
            HeadSource::Target(_) | HeadSource::Own4(_) => Head::NARROW_ROWS,
        }
    }

    /// Buffers for blocks of `1..=rows` rows over `hidden`-wide folded rows,
    /// refusing by name a weight set the chain has no launch for. Load-time
    /// only.
    pub fn new(gpu: &Gpu, w: HeadWeights, hidden: usize, rows: usize) -> Result<Head, GpuError> {
        let refuse = |detail: String| GpuError::shape(WHAT, detail);
        let most = Head::most_rows(&w.source);
        if !(1..=most).contains(&rows) {
            return Err(refuse(format!(
                "blocks of up to {rows} rows; the head's projection kernels take 1..={most} \
                 over this matrix"
            )));
        }
        let n_head = match &w.source {
            HeadSource::Target(target) => {
                if w.tail.map().is_some() {
                    return Err(refuse(
                        "a draft-to-target map over the target's matrix: no draft needs one; \
                         a reduced head scores its own rows"
                            .into(),
                    ));
                }
                let base = target.base();
                BaseHead::plan(base.matrix, base.place).map_err(|e| refuse(e.to_string()))?;
                match target {
                    TargetHead::Q6K(w) => w.rows(),
                    TargetHead::Q6KInPlace(p) => p.w.rows(),
                    TargetHead::Nvfp4InPlace { qs, e, .. } => {
                        let (qs, e) = (&qs.w, &e.w);
                        if qs.rows() == 0
                            || qs.rows() != e.rows()
                            || !hidden.is_multiple_of(256)
                            || qs.cols() * 8 != hidden
                            || e.cols() * NV_BLOCK_VALUES != hidden
                        {
                            return Err(refuse(format!(
                                "an NVFP4 target matrix of {}x{} code words and {}x{} scale \
                                 words; {hidden}-wide rows (a multiple of 256) need n x {} and \
                                 n x {}",
                                qs.rows(),
                                qs.cols(),
                                e.rows(),
                                e.cols(),
                                hidden / 8,
                                hidden / NV_BLOCK_VALUES
                            )));
                        }
                        qs.rows()
                    }
                    TargetHead::Q4KInPlace(p) | TargetHead::Q5KInPlace(p) => {
                        let (ty, words) = match target {
                            TargetHead::Q5KInPlace(_) => ("Q5_K", 44),
                            _ => ("Q4_K", 36),
                        };
                        if p.w.rows() == 0
                            || !hidden.is_multiple_of(256)
                            || p.w.cols() != words * (hidden / 256)
                        {
                            return Err(refuse(format!(
                                "a {ty} target matrix of {}x{} words; {hidden}-wide rows need \
                                 n x {} words ({words} a super-block of 256)",
                                p.w.rows(),
                                p.w.cols(),
                                words * (hidden / 256)
                            )));
                        }
                        p.w.rows()
                    }
                    TargetHead::LowBitInPlace { ty, w } => {
                        if w.w.rows() == 0 || !TargetHead::reads_low_bit(*ty, hidden) {
                            return Err(refuse(format!(
                                "a {ty} target matrix of {} rows; no head reads {hidden}-wide rows of it",
                                w.w.rows()
                            )));
                        }
                        w.w.rows()
                    }
                    TargetHead::Q8_0InPlace { qs, d } => {
                        let (qs, d) = (&qs.w, &d.w);
                        if qs.rows() == 0
                            || qs.rows() != d.rows()
                            || qs.cols() * 4 != hidden
                            || d.cols() * 32 != hidden
                        {
                            return Err(refuse(format!(
                                "a Q8_0 target matrix of {}x{} words and {}x{} scales; \
                                 {hidden}-wide rows need n x {} words and n x {} scales",
                                qs.rows(),
                                qs.cols(),
                                d.rows(),
                                d.cols(),
                                hidden / 4,
                                hidden / 32
                            )));
                        }
                        qs.rows()
                    }
                    TargetHead::Bf16InPlace(p) => {
                        if p.w.rows() == 0 || p.w.cols() * 2 != hidden {
                            return Err(refuse(format!(
                                "a BF16 target matrix of {}x{} words; {hidden}-wide rows need \
                                 n x {}",
                                p.w.rows(),
                                p.w.cols(),
                                hidden / 2
                            )));
                        }
                        p.w.rows()
                    }
                    TargetHead::E4m3InPlace { qs, e, scales } => {
                        let w = E4m3Weight {
                            qs: &qs.w,
                            e: &e.w,
                            scales: *scales,
                        };
                        let (rows, k) = w.dimensions(WHAT)?;
                        if rows == 0 || k != hidden {
                            return Err(refuse(format!(
                                "a {:?} target matrix of {rows} rows of {k} values; the head's \
                                 rows hold {hidden}",
                                base.matrix
                            )));
                        }
                        rows
                    }
                    TargetHead::Q8_0(_) => {
                        return Err(refuse(format!(
                            "a {:?} target matrix {:?}: the head chain reads a Q8_0 matrix in \
                             place",
                            base.matrix, base.place
                        )));
                    }
                }
            }
            HeadSource::Own4(q) => {
                let (rows, k) = q.shape();
                if !q.single() || rows == 0 || k != hidden {
                    return Err(refuse(format!(
                        "own NVFP4 rows of {rows}x{k} (one matrix {}); {hidden}-wide rows need one \
                         matrix of n_head x {hidden}",
                        q.single()
                    )));
                }
                rows
            }
            HeadSource::Own(q) => {
                let (qs, d) = (&q.qs, &q.d);
                if d.rows() == 0
                    || qs.rows() != d.rows()
                    || d.cols() * 32 != hidden
                    || qs.cols() != d.cols() * 8
                {
                    return Err(refuse(format!(
                        "own rows of {}x{} words and {}x{} scales; {hidden}-wide Q8_0 rows need \
                         n_head x {} words and n_head x {} scales",
                        qs.rows(),
                        qs.cols(),
                        d.rows(),
                        d.cols(),
                        hidden / 4,
                        hidden / 32
                    )));
                }
                d.rows()
            }
        };
        if w.norm.buf().len() != hidden {
            return Err(refuse(format!(
                "a norm gain of {} values for rows of {hidden}",
                w.norm.buf().len()
            )));
        }
        let s = gpu.stream();
        let cor = match &w.tail {
            HeadTail::Correction(t) => {
                t.check(n_head, hidden)?;
                if rows > t.slots() {
                    return Err(refuse(format!(
                        "blocks of {rows} rows over {} slot scales",
                        t.slots()
                    )));
                }
                Some(Correction::new(gpu, t, (n_head, hidden, rows))?)
            }
            _ => None,
        };
        let (sel, rnn) = match &w.tail {
            HeadTail::Correction(_) => (None, None),
            HeadTail::Markov(t) => {
                t.check(s, n_head)?;
                (None, None)
            }
            HeadTail::Selector(t) => (
                Some(Selector::new(gpu.context(), s, t, n_head, hidden, rows)?),
                None,
            ),
            HeadTail::MarkovRnn(t) => {
                t.check(n_head, hidden)?;
                let rank = t.rank();
                (
                    None,
                    Some(Rnn {
                        k: RnnKernels::load(gpu.context())?,
                        x: DeviceBuffer::zeroed(s, t.row.joint_in(rank, hidden))?,
                        joint: DeviceBuffer::zeroed(s, 3 * rank)?,
                        state: DeviceBuffer::zeroed(s, rank)?,
                        e: DeviceBuffer::zeroed(s, rank)?,
                        delta: DeviceBuffer::zeroed(s, n_head)?,
                    }),
                )
            }
        };
        let acts = match &w.source {
            // Past the q8_1 kernels' columns every block runs the BF16 rows' launch.
            HeadSource::Target(target) if target.reads_q8_1() => (1..=rows.min(Head::NARROW_ROWS))
                .map(|m| Q8Act::with_k(s, m, hidden))
                .collect::<Result<Vec<_>, _>>()?,
            HeadSource::Target(_) | HeadSource::Own(_) | HeadSource::Own4(_) => Vec::new(),
        };
        let normed_read = match &w.tail {
            HeadTail::Markov(MarkovTail {
                conf: Some(MarkovConf::Host(c, table)),
                markov_w1,
                ..
            }) => {
                let of = (c.hidden(), table.n_vocab());
                if of != (hidden, markov_w1.rows()) {
                    return Err(refuse(format!(
                        "a confidence head over rows of {} and {} previous ids; the head's rows hold \
                         {hidden} values and markov_w1 {} ids",
                        of.0,
                        of.1,
                        markov_w1.rows()
                    )));
                }
                let read = crate::tensor::PinnedRead::new(gpu.context(), rows * hidden)?;
                Some(std::sync::Mutex::new(read))
            }
            _ => None,
        };
        let ctx = match &w.tail {
            HeadTail::MarkovRnn(t) if t.row.ctx => Some(DeviceBuffer::zeroed(s, hidden)?),
            _ => None,
        };
        let nv = match &w.source {
            HeadSource::Target(TargetHead::Nvfp4InPlace { .. }) => Some(NvProjection {
                gemv: Nvfp4Kernels::load(gpu.context())?,
                tm: TokenMajor::load(gpu.context())?,
                stage: DeviceBuffer::zeroed(s, rows * n_head)?,
            }),
            _ => None,
        };
        let q5k = match &w.source {
            HeadSource::Target(TargetHead::Q5KInPlace(_)) => {
                Some(Q5kProjection::new(gpu, (rows, n_head), sel.is_some())?)
            }
            _ => None,
        };
        let own4 = match &w.source {
            HeadSource::Own4(_) => Some(Own4Projection {
                w4: W4a16::load(gpu.context(), s, w4a16::part_len(n_head, hidden, rows))?,
                x: Cols::new(s, hidden)?,
                tm: TokenMajor::load(gpu.context())?,
                stage: DeviceBuffer::zeroed(s, rows * n_head)?,
            }),
            _ => None,
        };
        let a16 = |raw| -> Result<Option<A16Projection>, GpuError> {
            Ok(Some(A16Projection {
                gemv: Nvfp4Kernels::load(gpu.context())?,
                raw,
                xb: DeviceBuffer::zeroed(s, rows * (hidden / 2))?,
            }))
        };
        let a16 = match &w.source {
            HeadSource::Target(TargetHead::Q4KInPlace(_)) if rows > 1 => a16(None)?,
            HeadSource::Target(TargetHead::LowBitInPlace { .. }) => {
                a16(Some(RawA16Kernels::load(gpu.context())?))?
            }
            _ => None,
        };
        let q6k_ids = match &w.source {
            HeadSource::Target(t) if sel.is_some() && t.q6k().is_some() => {
                Some(Q6kIdsKernels::load(gpu.context())?)
            }
            _ => None,
        };
        Ok(Head {
            markov: MarkovKernels::load(gpu.context())?,
            mtp: MtpKernels::load(gpu.context())?,
            normed: DeviceBuffer::zeroed(s, rows * hidden)?,
            acts,
            logits: DeviceBuffer::zeroed(s, rows * n_head)?,
            tok: DeviceBuffer::zeroed(s, rows + 2)?,
            probs: DeviceBuffer::zeroed(s, 2 * rows + 2)?,
            tok_read: std::sync::Mutex::new(crate::tensor::PinnedRead::new(
                gpu.context(),
                rows + 2,
            )?),
            probs_read: std::sync::Mutex::new(crate::tensor::PinnedRead::new(
                gpu.context(),
                2 * rows + 2,
            )?),
            normed_read,
            done: DeviceBuffer::zeroed(s, 1)?,
            no_map: DeviceBuffer::zeroed(s, 1)?,
            hidden,
            rows,
            n_head,
            sel,
            rnn,
            cor,
            nv,
            q5k,
            own4,
            a16,
            q6k_ids,
            ctx,
            w,
        })
    }

    /// The head's context row, when its joint row reads one.
    #[must_use]
    pub fn ctx_row(&self) -> Option<&DeviceBuffer<f32>> {
        self.ctx.as_ref()
    }

    /// The head's context row, writable: the owner's append writes it.
    pub fn ctx_row_mut(&mut self) -> Option<&mut DeviceBuffer<f32>> {
        self.ctx.as_mut()
    }

    /// Launches of the norm and the projection over `m` rows: between them the
    /// quantizer or the rows' BF16 pairs on a K-quant, low-bit or NVFP4 matrix
    /// (an NVFP4 block of more than one row over its q8_1 rows adds its layout
    /// copy), none on a Q8_0, BF16 or E4M3 one. A block of more than one row of a
    /// Q5_K matrix is turned by one more ([`Head::turns`]).
    fn logit_launches(&self, m: usize) -> usize {
        match &self.w.source {
            HeadSource::Target(TargetHead::Q5KInPlace(_)) => Head::LOGIT_LAUNCHES + self.turns(m),
            HeadSource::Target(TargetHead::LowBitInPlace { .. }) => Head::LOGIT_LAUNCHES,
            HeadSource::Target(t) if t.reads_q8_1() => Head::LOGIT_LAUNCHES,
            HeadSource::Target(_) | HeadSource::Own(_) => Head::LOGIT_LAUNCHES - 1,
            // The norm, the columns, the product (and its spans' sum) and the turn.
            HeadSource::Own4(q) => {
                let (rows, k) = q.shape();
                Head::LOGIT_LAUNCHES + 1 + usize::from(w4a16::plan(rows, k).0 > 1)
            }
        }
    }

    /// The copy that turns a block of `m` rows over the whole of a Q5_K matrix ([`Q5kProjection`]).
    fn turns(&self, m: usize) -> usize {
        usize::from(self.q5k.is_some() && m > 1)
    }

    /// Rows of the logits: the ids the head scores. A reduced head's is its
    /// own `n_head`, not the target's vocabulary.
    #[must_use]
    pub fn n_vocab(&self) -> usize {
        self.n_head
    }

    /// The most rows a block of this head holds.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Launches of a Markov block of `m` rows: the norm, the quantizer and
    /// the projection, then the Markov loop's two a row. A head on the
    /// draft's own Q8_0 rows runs one fewer (no quantizer).
    #[must_use]
    pub fn launches(m: usize) -> usize {
        Head::LOGIT_LAUNCHES + 2 * m
    }

    /// Launches of a block of `m` rows of this head's kind and matrix:
    /// [`Head::launches`] for the Markov kind on a Q6_K matrix, the selector's
    /// four after the projection.
    #[must_use]
    pub fn launches_of(&self, m: usize) -> usize {
        match &self.w.tail {
            HeadTail::Markov(_) => self.logit_launches(m) + 2 * m,
            HeadTail::Selector(_) if m == 1 => self.logit_launches(m),
            HeadTail::Selector(_) => {
                self.logit_launches(m) + selector::launches(m) + (m.div_ceil(Head::NARROW_ROWS) - 1)
            }
            HeadTail::MarkovRnn(t) if t.row == RnnTail::ANCHOR => {
                self.logit_launches(m) + rnn::ROW_LAUNCHES * m.saturating_sub(t.start())
            }
            HeadTail::MarkovRnn(t) => {
                Head::LOGIT_LAUNCHES + usize::from(t.softcap.is_some()) + rnn::ROW_LAUNCHES * m
            }
            HeadTail::Correction(_) => {
                self.logit_launches(m)
                    + correction::BLOCK_LAUNCHES
                    + correction::PASS_LAUNCHES * correction::PASSES.min(m)
            }
        }
    }

    /// [`Head::launches_of`] over a list's rows ([`HeadRows::Listed`]), whose projection writes the
    /// logits in their own layout.
    #[must_use]
    pub fn listed_launches(&self, m: usize) -> usize {
        self.launches_of(m) - self.turns(m)
    }

    /// The kind this head is.
    #[must_use]
    pub fn kind(&self) -> HeadKind {
        self.w.kind()
    }

    /// The selector's buffers, for the gates' readouts: `None` for another
    /// kind.
    #[must_use]
    pub fn selector(&self) -> Option<&Selector> {
        self.sel.as_ref()
    }

    /// Device bytes of each weight buffer, as allocated: the norm's gain, the
    /// projection (its planes, for a Q8_0 matrix; none for the target's
    /// matrix read in place), then the Markov kind's two
    /// tables, its draft-to-target map and confidence projection when
    /// present, or the selector kind's three tables' planes.
    #[must_use]
    pub fn weight_buffers(&self) -> Vec<u64> {
        let tensor = |t: &DeviceTensor<u32>| t.buf().num_bytes() as u64;
        let mut out = vec![self.w.norm.buf().num_bytes() as u64];
        match &self.w.source {
            HeadSource::Target(TargetHead::Q6K(w)) => out.push(tensor(w)),
            // The target's buffer, not the draft's.
            HeadSource::Target(
                TargetHead::Q6KInPlace(_)
                | TargetHead::Q4KInPlace(_)
                | TargetHead::Q5KInPlace(_)
                | TargetHead::Nvfp4InPlace { .. }
                | TargetHead::Q8_0InPlace { .. }
                | TargetHead::Bf16InPlace(_)
                | TargetHead::E4m3InPlace { .. }
                | TargetHead::LowBitInPlace { .. },
            ) => {}
            HeadSource::Own4(q) => out.extend(q.buffers()),
            HeadSource::Target(TargetHead::Q8_0(q)) | HeadSource::Own(q) => {
                out.push(q.qs.buf().num_bytes() as u64);
                out.push(q.d.buf().num_bytes() as u64);
            }
        }
        match &self.w.tail {
            HeadTail::Markov(t) => {
                out.push(tensor(&t.markov_w1));
                out.push(tensor(&t.markov_w2));
                out.extend(t.to_target.iter().map(|m| m.num_bytes() as u64));
                if let Some(MarkovConf::Carried(c, _)) = &t.conf {
                    out.push(c.buf().num_bytes() as u64);
                }
            }
            HeadTail::Selector(t) => out.extend(Selector::weight_buffers(t)),
            HeadTail::MarkovRnn(t) => out.extend(t.weight_buffers()),
            HeadTail::Correction(t) => {
                for q in [&t.gu_h, &t.gu_e, &t.out] {
                    out.extend(q.buffers());
                }
                out.push(t.down.qs.buf().num_bytes() as u64);
                out.push(t.down.d.buf().num_bytes() as u64);
                out.push(t.hidden_norm.num_bytes() as u64);
                out.push(t.slot_scale.num_bytes() as u64);
                out.push(t.conf.buf().num_bytes() as u64);
            }
        }
        out
    }

    /// Device bytes of the scratch, as allocated: the normed rows, the q8_1
    /// rows of every row count, the logits, the argmax and probability
    /// words and the ticket and stand-in words.
    #[must_use]
    pub fn scratch_bytes(&self) -> u64 {
        (self.normed.num_bytes()
            + self.acts.iter().map(Q8Act::device_bytes).sum::<usize>()
            + self.logits.num_bytes()
            + self.tok.num_bytes()
            + self.probs.num_bytes()
            + self.done.num_bytes()
            + self.no_map.num_bytes()) as u64
            + self.sel.as_ref().map_or(0, Selector::scratch_bytes)
            + self.rnn.as_ref().map_or(0, Rnn::bytes)
            + self.cor.as_ref().map_or(0, Correction::bytes)
            + self.own4.as_ref().map_or(0, |p| {
                p.w4.bytes() + (p.x.buf.num_bytes() + p.stage.num_bytes()) as u64
            })
            + self.q5k.as_ref().map_or(0, Q5kProjection::bytes)
            + self.a16.as_ref().map_or(0, |q| q.xb.num_bytes() as u64)
            + self.ctx.as_ref().map_or(0, |c| c.num_bytes() as u64)
    }

    /// Whether the head's matrix has a launch that reads its rows through a map ([`HeadRows::Listed`]), for every block this
    /// head takes: those launches hold eight columns.
    #[must_use]
    pub fn mapped(&self) -> bool {
        self.sel.is_some()
            && self.rows <= Head::NARROW_ROWS
            && match &self.w.source {
                HeadSource::Own(_) => true,
                HeadSource::Own4(_) => false,
                HeadSource::Target(t) => match t {
                    TargetHead::Q6K(_) | TargetHead::Q6KInPlace(_) => self.q6k_ids.is_some(),
                    TargetHead::Q5KInPlace(_) => {
                        self.q5k.as_ref().is_some_and(|k| k.listed.is_some())
                    }
                    TargetHead::Q8_0InPlace { .. } | TargetHead::Bf16InPlace(_) => true,
                    TargetHead::E4m3InPlace { scales, .. } => *scales == E4m3Scales::Mxfp8,
                    TargetHead::Q4KInPlace(_)
                    | TargetHead::Nvfp4InPlace { .. }
                    | TargetHead::LowBitInPlace { .. }
                    | TargetHead::Q8_0(_) => false,
                },
            }
    }

    /// The projection of the matrix's rows `map` names, over the normed rows.
    fn enqueue_listed(
        &mut self,
        gpu: &Gpu,
        m: usize,
        map: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let (s, rows, fault) = (gpu.stream(), map.len(), gpu.unlabelled_sink());
        let (x, y) = (&self.normed, &mut self.logits);
        let (qs, d) = match &self.w.source {
            HeadSource::Own(q) => (&q.qs, &q.d),
            HeadSource::Target(TargetHead::Q8_0InPlace { qs, d }) => (&*qs.w, &*d.w),
            HeadSource::Target(TargetHead::Bf16InPlace(p)) => {
                return gpu.q8f32().enqueue_bf16_gemv_ids(
                    s,
                    Bf16GemvIdsArgs {
                        w: &p.w,
                        ids: map,
                        rows,
                        x,
                        m,
                        y,
                    },
                    fault,
                );
            }
            HeadSource::Target(TargetHead::E4m3InPlace { qs, e, scales }) => {
                return gpu.q8f32().enqueue_mxfp8_gemv_ids(
                    s,
                    Mxfp8GemvIdsArgs {
                        w: E4m3Weight {
                            qs: &qs.w,
                            e: &e.w,
                            scales: *scales,
                        },
                        ids: map,
                        rows,
                        x,
                        m,
                        y,
                    },
                    fault,
                );
            }
            HeadSource::Target(TargetHead::Q5KInPlace(p)) => {
                let k = self.q5k.as_ref().ok_or(GpuError::State {
                    what: WHAT,
                    missing: "the Q5_K projection's kernels",
                })?;
                let act = &mut self.acts[m - 1];
                gpu.enqueue_quantize_q8_1(x, act)?;
                return k.enqueue_listed(s, (&p.w, map), act, fault, y);
            }
            HeadSource::Own4(_) => {
                return Err(GpuError::State {
                    what: WHAT,
                    missing: "a projection that reads its rows through a map",
                });
            }
            HeadSource::Target(target) => {
                let (Some(w), Some(k)) = (target.q6k(), &self.q6k_ids) else {
                    return Err(GpuError::State {
                        what: WHAT,
                        missing: "a projection that reads its rows through a map",
                    });
                };
                let act = &mut self.acts[m - 1];
                gpu.enqueue_quantize_q8_1(x, act)?;
                return k.enqueue_gemv_q6k_ids(
                    s,
                    Q6kIdsArgs {
                        w,
                        act,
                        map: Some(map),
                        no_map: map,
                        rows,
                        m,
                        y,
                        fault,
                    },
                );
            }
        };
        gpu.q8f32().enqueue_q8_0_gemv_ids(
            s,
            Q8_0GemvIdsArgs {
                qs,
                d,
                ids: map,
                rows,
                x,
                m,
                y,
            },
            fault,
        )
    }

    /// The rows' count; refused past the head's, or other than all of them for a tail whose launches take the whole
    /// vocabulary.
    fn check_rows(&self, rows: &HeadRows<'_>) -> Result<usize, GpuError> {
        let n = rows.count(self.n_head);
        let part = self.sel.is_some() && (selector::TOP_K..=self.n_head).contains(&n);
        if part || matches!(rows, HeadRows::Whole) {
            Ok(n)
        } else {
            Err(GpuError::shape(
                WHAT,
                format!(
                    "a projection of {n} rows of {}; a selector takes {} or more, another head all",
                    self.n_head,
                    selector::TOP_K
                ),
            ))
        }
    }

    /// Refuse a row count the head holds no scratch for.
    fn check(&self, m: usize) -> Result<(), GpuError> {
        if (1..=self.rows).contains(&m) {
            Ok(())
        } else {
            Err(GpuError::shape(
                WHAT,
                format!("a block of {m} rows; the head holds 1..={}", self.rows),
            ))
        }
    }

    /// Enqueue the norm and the projection over `m` folded rows `x` (`m ·
    /// hidden`, token-major): the quantizer between them for the target's
    /// matrix, so three launches there and two on the draft's own rows.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_logits(
        &mut self,
        gpu: &Gpu,
        x: &DeviceBuffer<f32>,
        m: usize,
    ) -> Result<(), GpuError> {
        self.enqueue_logits_of(gpu, x, m, HeadRows::Whole)
    }

    /// [`Head::enqueue_logits`] over `rows` of the matrix: `logits[v · m + c]` for each of them, in their order and each the
    /// whole projection's bits, and the rest left as they were. Other rows than the whole matrix only for a selector, whose
    /// launches take them ([`Head::enqueue_tail_of`]).
    pub fn enqueue_logits_of(
        &mut self,
        gpu: &Gpu,
        x: &DeviceBuffer<f32>,
        m: usize,
        rows: HeadRows<'_>,
    ) -> Result<(), GpuError> {
        self.check(m)?;
        let ids = self.check_rows(&rows)?;
        let s = gpu.stream();
        gpu.elem().enqueue_rms_norm(
            s,
            x,
            self.w.norm.buf(),
            self.w.eps,
            self.hidden,
            m,
            &mut self.normed,
        )?;
        if let HeadRows::Listed(map) = rows {
            return self.enqueue_listed(gpu, m, map);
        }
        match &self.w.source {
            HeadSource::Own4(q) => {
                let p = self.own4.as_mut().ok_or(GpuError::State {
                    what: WHAT,
                    missing: "the own NVFP4 projection's kernels",
                })?;
                p.w4.enqueue_cols(s, &self.normed, m, &mut p.x)?;
                p.w4.enqueue_product(s, q, &p.x, m, Out::One(&mut p.stage))?;
                p.tm.enqueue(s, &p.stage, m, self.n_head, &mut self.logits)
            }
            HeadSource::Target(TargetHead::Q8_0InPlace { qs, d }) => {
                gpu.q8f32().enqueue_q8_0_gemv_wide(
                    s,
                    Q8_0GemvMcolArgs {
                        qs: &qs.w,
                        d: &d.w,
                        x: &self.normed,
                        m,
                        out: GemvOut::RowMajor,
                        y: &mut self.logits,
                    },
                )
            }
            HeadSource::Target(TargetHead::Bf16InPlace(p)) => gpu.q8f32().enqueue_bf16_gemv_mcol(
                s,
                Bf16GemvMcolArgs {
                    w: &p.w,
                    x: &self.normed,
                    m,
                    out: GemvOut::RowMajor,
                    y: &mut self.logits,
                },
            ),
            HeadSource::Target(TargetHead::E4m3InPlace { qs, e, scales }) => {
                gpu.q8f32().enqueue_e4m3_gemv(
                    s,
                    crate::q8f32::E4m3GemvArgs {
                        w: E4m3Weight {
                            qs: &qs.w,
                            e: &e.w,
                            scales: *scales,
                        },
                        x: &self.normed,
                        m,
                        out: GemvOut::RowMajor,
                        y: &mut self.logits,
                    },
                )
            }
            HeadSource::Target(TargetHead::Q4KInPlace(p)) => {
                if m >= 2
                    && self.hidden.is_multiple_of(256)
                    && let Some(q4) = self.a16.as_mut()
                {
                    q4.gemv.enqueue_bf16_pairs(
                        s,
                        &self.normed,
                        m * self.hidden,
                        gpu.unlabelled_sink(),
                        &mut q4.xb,
                    )?;
                    return q4.gemv.enqueue_q4k_w4a16_rm(
                        s,
                        &p.w,
                        &q4.xb,
                        (m, self.hidden),
                        &mut self.logits,
                    );
                }
                let act = &mut self.acts[m - 1];
                gpu.enqueue_quantize_q8_1(&self.normed, act)?;
                gpu.enqueue_gemv_q4k(&p.w, act, &mut self.logits)
            }
            HeadSource::Target(TargetHead::Q5KInPlace(p)) => {
                let k = self.q5k.as_mut().ok_or(GpuError::State {
                    what: WHAT,
                    missing: "the Q5_K projection's kernels",
                })?;
                let act = &mut self.acts[m - 1];
                gpu.enqueue_quantize_q8_1(&self.normed, act)?;
                k.enqueue(s, &p.w, act, gpu.unlabelled_sink(), &mut self.logits)
            }
            HeadSource::Target(TargetHead::LowBitInPlace { ty, w }) => {
                let state = |missing| GpuError::State {
                    what: WHAT,
                    missing,
                };
                let p = (self.a16.as_mut()).ok_or(state("the low-bit projection's rows"))?;
                let raw = (p.raw.as_ref()).ok_or(state("the low-bit projection's kernels"))?;
                let values = m * self.hidden;
                let fault = gpu.unlabelled_sink();
                p.gemv
                    .enqueue_bf16_pairs(s, &self.normed, values, fault, &mut p.xb)?;
                raw.enqueue(
                    s,
                    (*ty, &w.w),
                    &p.xb,
                    (m, self.hidden),
                    A16Order::RowMajor,
                    &mut self.logits,
                )
            }
            HeadSource::Target(TargetHead::Nvfp4InPlace { qs, e, scale }) => {
                let nv = self.nv.as_mut().ok_or(GpuError::State {
                    what: WHAT,
                    missing: "the NVFP4 projection's kernels",
                })?;
                let w = Nvfp4Weight {
                    qs: &qs.w,
                    e: &e.w,
                    scale: *scale,
                };
                // One column is the same in both layouts; for 2..=16 columns at
                // 128-aligned hidden width use the row-major BF16 tensor-core
                // W4A16 entry directly into `self.logits`, skipping `token_major`.
                if m == 1 {
                    let act = &mut self.acts[0];
                    gpu.enqueue_quantize_q8_1(&self.normed, act)?;
                    return nv.gemv.enqueue_gemv(s, w, act, &mut self.logits);
                }
                if self.hidden.is_multiple_of(128) && nv.stage.len() >= m * self.hidden / 2 {
                    nv.gemv.enqueue_bf16_pairs(
                        s,
                        &self.normed,
                        m * self.hidden,
                        gpu.unlabelled_sink(),
                        &mut nv.stage,
                    )?;
                    return nv.gemv.enqueue_w4a16_rm(
                        s,
                        w,
                        &nv.stage,
                        (m, self.hidden),
                        &mut self.logits,
                    );
                }
                let act = &mut self.acts[m - 1];
                gpu.enqueue_quantize_q8_1(&self.normed, act)?;
                nv.gemv.enqueue_gemv(s, w, act, &mut nv.stage)?;
                nv.tm.enqueue(s, &nv.stage, m, ids, &mut self.logits)
            }
            HeadSource::Target(target) => {
                let proj = target.q6k().ok_or(GpuError::State {
                    what: WHAT,
                    missing: "a projection with a row kernel",
                })?;
                let act = &mut self.acts[m - 1];
                gpu.enqueue_quantize_q8_1(&self.normed, act)?;
                gpu.enqueue_gemv_q6k(proj, act, &mut self.logits)
            }
            HeadSource::Own(q) => gpu.q8f32().enqueue_q8_0_gemv_wide(
                s,
                Q8_0GemvMcolArgs {
                    qs: &q.qs,
                    d: &q.d,
                    x: &self.normed,
                    m,
                    out: GemvOut::RowMajor,
                    y: &mut self.logits,
                },
            ),
        }
    }

    /// Enqueue what follows the projection, by kind: the Markov loop
    /// ([`Head::enqueue_markov`]) or the selector's four launches (module doc),
    /// the anchor `first[0]` (a target id) the first row's predecessor in
    /// both. Asynchronous, allocation-free, capturable.
    pub fn enqueue_tail(
        &mut self,
        gpu: &Gpu,
        m: usize,
        first: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        self.enqueue_tail_of(gpu, m, first, HeadRows::Whole)
    }

    /// [`Head::enqueue_tail`] over the logits of `rows` ([`Head::enqueue_logits_of`]).
    pub fn enqueue_tail_of(
        &mut self,
        gpu: &Gpu,
        m: usize,
        first: &DeviceBuffer<u32>,
        rows: HeadRows<'_>,
    ) -> Result<(), GpuError> {
        let ids = self.check_rows(&rows)?;
        let map = match rows {
            HeadRows::Listed(map) => Some(map),
            HeadRows::Whole => None,
        };
        match (&self.w.tail, self.sel.as_mut()) {
            (HeadTail::Markov(_), _) => self.enqueue_markov(gpu, m, first),
            (HeadTail::MarkovRnn(_), _) => self.enqueue_rnn(gpu, m, first),
            (HeadTail::Correction(_), _) => self.enqueue_correction(gpu, m, first),
            // A block of the anchor alone has no row to select from.
            (HeadTail::Selector(_), Some(_)) if m == 1 => Ok(()),
            (HeadTail::Selector(t), Some(sel)) => sel.enqueue(
                gpu,
                t,
                SelectArgs {
                    normed: &self.normed,
                    logits: &self.logits,
                    first,
                    done: &mut self.done,
                    m,
                    ids,
                    map,
                    fault: gpu.unlabelled_sink(),
                },
            ),
            (HeadTail::Selector(_), None) => Err(GpuError::State {
                what: WHAT,
                missing: "the selector's buffers",
            }),
        }
    }

    /// Enqueue the Markov loop over the `m` rows' logits, row 0's previous
    /// token `first[0]` (a target id): `m` steps of two launches. A reduced
    /// head's steps carry the map ([`MarkovKernels::enqueue_step_reduced`]);
    /// the others are V4.1's ([`MarkovKernels::enqueue_step`]), unchanged.
    /// A selector head has no Markov tables and is refused by name.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_markov(
        &mut self,
        gpu: &Gpu,
        m: usize,
        first: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        self.check(m)?;
        let HeadTail::Markov(t) = &self.w.tail else {
            return Err(GpuError::shape(
                WHAT,
                "the bigram Markov loop on a head of another kind: it has no bigram tables",
            ));
        };
        match &t.to_target {
            None => {
                let mw = MarkovWeights {
                    w1: &t.markov_w1,
                    w2: &t.markov_w2,
                };
                for row in 0..m {
                    self.markov.enqueue_step(
                        gpu.stream(),
                        gpu.elem(),
                        &mw,
                        first,
                        &mut self.tok,
                        m,
                        row,
                        gpu.unlabelled_sink(),
                        &mut self.logits,
                    )?;
                }
            }
            Some(to_target) => {
                let mw = ReducedMarkovWeights {
                    w1: &t.markov_w1,
                    w2: &t.markov_w2,
                    to_target,
                };
                for row in 0..m {
                    self.markov.enqueue_step_reduced(
                        gpu.stream(),
                        gpu.elem(),
                        &mw,
                        first,
                        &mut self.tok,
                        m,
                        row,
                        gpu.unlabelled_sink(),
                        &mut self.logits,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Enqueue the recurrent loop over the `m` rows' logits ([`super::rnn`]),
    /// the first row's previous token `first[0]` (a target id). Under
    /// [`RnnTail::ROW`], after the soft cap when the tail carries one: that
    /// cap's launch, then `m` rows of [`rnn::ROW_LAUNCHES`]. Under
    /// [`RnnTail::ANCHOR`], rows `1..m` of [`rnn::ROW_LAUNCHES`], the cap in
    /// each row's add. A head of another kind is refused by name.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_rnn(
        &mut self,
        gpu: &Gpu,
        m: usize,
        first: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        self.check(m)?;
        let Head {
            w,
            rnn,
            normed,
            logits,
            tok,
            hidden,
            n_head,
            ctx,
            ..
        } = self;
        let (HeadTail::MarkovRnn(t), Some(r)) = (&w.tail, rnn.as_mut()) else {
            return Err(GpuError::shape(
                WHAT,
                "the recurrent Markov loop on a head of another kind: it has no recurrent tables",
            ));
        };
        let (s, n_head, hidden, rank) = (gpu.stream(), *n_head, *hidden, t.rank());
        let fault = gpu.unlabelled_sink();
        let anchor = t.row == RnnTail::ANCHOR;
        if !anchor && let Some(cap) = t.softcap {
            gpu.elem()
                .enqueue_softcap_rows(s, logits, n_head * m, cap)?;
        }
        let start = t.start();
        for row in start..m {
            let base = RnnInputArgs {
                w1_qs: t.w1.qs.buf(),
                w1_d: t.w1.d.buf(),
                n_prev: t.w1.d.rows(),
                rank,
                first,
                tok: &*tok,
                state: &r.state,
                normed: &*normed,
                hidden,
                m,
                row,
                fault,
                x: &mut r.x,
            };
            if anchor {
                let ctx = ctx.as_ref().ok_or(GpuError::State {
                    what: WHAT,
                    missing: "the anchor form's context row",
                })?;
                r.k.enqueue_input_anchor(s, RnnAnchorArgs { base, ctx, start })?;
            } else {
                r.k.enqueue_input(s, base)?;
            }
            gpu.q8f32().enqueue_q8_0_gemv_mcol(
                s,
                Q8_0GemvMcolArgs {
                    qs: &t.joint.qs,
                    d: &t.joint.d,
                    x: &r.x,
                    m: 1,
                    out: GemvOut::RowMajor,
                    y: &mut r.joint,
                },
            )?;
            r.k.enqueue_gate(s, &r.joint, &t.joint_b, &r.x, rank, &mut r.state, &mut r.e)?;
            gpu.q8f32().enqueue_q8_0_gemv_mcol(
                s,
                Q8_0GemvMcolArgs {
                    qs: &t.w2.qs,
                    d: &t.w2.d,
                    x: &r.e,
                    m: 1,
                    out: GemvOut::RowMajor,
                    y: &mut r.delta,
                },
            )?;
            match (anchor, &t.c, t.softcap) {
                (true, Some(c), Some(cap)) => {
                    r.k.enqueue_add_cap(s, &r.delta, c, n_head, m, row, cap, logits)?;
                }
                (true, _, _) => {
                    return Err(GpuError::State {
                        what: WHAT,
                        missing: "the anchor form's constant and cap",
                    });
                }
                (false, _, _) => r.k.enqueue_add(s, &r.delta, n_head, m, row, logits)?,
            }
            gpu.elem()
                .enqueue_argmax_rows_fault(s, &*logits, n_head, m, fault, tok)?;
        }
        Ok(())
    }

    /// Enqueue the correction loop over the `m` rows' logits ([`super::correction`]), row 0's
    /// previous id `first[0]`: the hidden half of the gated product and the rows' own argmax, then
    /// [`correction::PASSES`] over every row, then the confidence product. A head of another kind is
    /// refused by name. Asynchronous, allocation-free, capturable.
    pub fn enqueue_correction(
        &mut self,
        gpu: &Gpu,
        m: usize,
        first: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        self.check(m)?;
        let Head {
            w,
            cor,
            normed,
            logits,
            tok,
            hidden,
            rows,
            n_head,
            ..
        } = self;
        let (HeadTail::Correction(t), Some(c)) = (&w.tail, cor.as_mut()) else {
            return Err(GpuError::shape(
                WHAT,
                "the correction loop on a head of another kind: it has no correction tables",
            ));
        };
        if m != *rows {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a correction over {m} rows of a block of {rows}: it takes the block whole"
                ),
            ));
        }
        let (s, n_head, hidden) = (gpu.stream(), *n_head, *hidden);
        let (rank, inter) = (t.rank(), t.inter());
        let fault = gpu.unlabelled_sink();
        gpu.elem()
            .enqueue_rms_norm(s, normed, &t.hidden_norm, t.eps, hidden, m, &mut c.hn)?;
        c.nv.enqueue_cols(s, &c.hn, m, &mut c.xh)?;
        c.nv.enqueue_product(s, &t.gu_h, &c.xh, m, Out::One(&mut c.gu))?;
        crate::copy_row(s, logits, &mut c.base, m * n_head)?;
        c.top.enqueue(s, (&*logits, n_head), false, fault, tok)?;
        for _ in 0..correction::PASSES.min(m) {
            c.k.enqueue_embed(s, &t.embed, (first, &*tok), m, fault, &mut c.en)?;
            c.nv.enqueue_cols(s, &c.en, m, &mut c.xh)?;
            c.nv.enqueue_product(s, &t.gu_e, &c.xh, m, Out::One(&mut c.ge))?;
            c.k.enqueue_gated(s, (&c.gu, &c.ge), (inter, m), &mut c.act)?;
            gpu.q8f32().enqueue_q8_0_gemv_mcol(
                s,
                Q8_0GemvMcolArgs {
                    qs: &t.down.qs,
                    d: &t.down.d,
                    x: &c.act,
                    m,
                    out: GemvOut::TokenMajor,
                    y: &mut c.low,
                },
            )?;
            c.k.enqueue_low(
                s,
                (&c.low, &t.slot_scale),
                normed,
                (hidden, rank, m),
                &mut c.scaled,
                &mut c.cx,
            )?;
            c.nv.enqueue_cols(s, &c.scaled, m, &mut c.xs)?;
            c.nv.enqueue_product(s, &t.out, &c.xs, m, Out::One(&mut c.delta))?;
            c.k.enqueue_sum(s, (&c.base, &c.delta), (n_head, m), logits)?;
            c.top.enqueue(s, (&*logits, n_head), false, fault, tok)?;
        }
        gpu.q8f32().enqueue_f32_gemv_mcol(
            s,
            F32GemvMcolArgs {
                w: &t.conf,
                x: &c.cx,
                m,
                out: GemvOut::TokenMajor,
                y: &mut c.conf,
            },
        )
    }

    /// The ids of a correction loop of `m` rows ([`Head::tokens`]) and each one's confidence,
    /// `sigmoid(product + bias)`, both copies behind one wait. A value that is not finite is refused
    /// by name. Blocking.
    fn corrected(&self, stream: &CudaStream, m: usize) -> Result<(Vec<u32>, Vec<f32>), GpuError> {
        let (HeadTail::Correction(t), Some(c)) = (&self.w.tail, &self.cor) else {
            return Err(GpuError::State {
                what: WHAT,
                missing: "a correction head's confidences",
            });
        };
        let mut rd = c
            .conf_read
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        rd.start(stream, &c.conf)?;
        let ids = self.tokens(stream, m)?;
        let conf = rd.landed()?[..m]
            .iter()
            .enumerate()
            .map(|(row, &v)| {
                let p = 1.0 / (1.0 + (-(v + t.conf_b)).exp());
                if p.is_finite() {
                    Ok(p)
                } else {
                    Err(GpuError::shape(
                        WHAT,
                        format!("row {row}'s confidence is not finite ({v})"),
                    ))
                }
            })
            .collect::<Result<_, _>>()?;
        Ok((ids, conf))
    }

    /// Whether a proposal's probabilities are a confidence head's read on the host
    /// ([`Head::tokens_conf`]), not [`Head::enqueue_p`]'s softmax.
    #[must_use]
    pub fn conf_on_host(&self) -> bool {
        self.normed_read.is_some()
    }

    /// The ids of a Markov block of `m` rows ([`Head::tokens`]) and each one's confidence, the file's
    /// head over the row's normed values and the id before it, `last` before the first
    /// ([`ConfidenceHead::of`]). Both copies behind one wait. A value that is not finite is refused by
    /// name. Blocking.
    pub fn tokens_conf(
        &self,
        stream: &CudaStream,
        m: usize,
        last: u32,
    ) -> Result<(Vec<u32>, Vec<f32>), GpuError> {
        self.check(m)?;
        let (HeadTail::Markov(t), Some(read)) = (&self.w.tail, &self.normed_read) else {
            return Err(GpuError::state(
                WHAT,
                "a Markov head with a confidence head read on the host",
            ));
        };
        let Some(MarkovConf::Host(conf, table)) = &t.conf else {
            return Err(GpuError::state(WHAT, "a confidence head on the host"));
        };
        let mut read = read
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        read.start(stream, &self.normed)?;
        let ids = self.tokens(stream, m)?;
        let prev: Vec<u32> = std::iter::once(last)
            .chain(ids.iter().copied())
            .take(m)
            .collect();
        let mut before = vec![0.0; m * conf.rank()];
        table.rows_into(&prev, &mut before)?;
        let p = conf
            .of(&read.landed()?[..m * self.hidden], &before)
            .map_err(|e| GpuError::shape(WHAT, e.to_string()))?;
        Ok((ids, p))
    }

    /// The scaled low rows of the last correction loop of `m` rows, `rank` values a row, for a gate.
    /// Blocking.
    pub fn low_rows(&self, stream: &CudaStream, m: usize) -> Result<Vec<f32>, GpuError> {
        self.check(m)?;
        let (HeadTail::Correction(t), Some(c)) = (&self.w.tail, &self.cor) else {
            return Err(GpuError::State {
                what: WHAT,
                missing: "a correction head's low rows",
            });
        };
        let all = c.cx.to_host_vec(stream)?;
        let row = self.hidden + t.rank();
        Ok(all[..m * row]
            .chunks_exact(row)
            .flat_map(|r| r[self.hidden..].iter().copied())
            .collect())
    }

    /// Enqueue each of the `m` rows' argmax with its probability: one
    /// launch over the logits the Markov loop left, after the loop. The
    /// probability is the largest of the row's softmax, `1 / Σ exp(x − max)`;
    /// a logit that is not finite raises [`FaultSite::Logit`]. The ids are
    /// head ids, as [`Head::tokens`]'. Asynchronous, allocation-free,
    /// capturable; the engine enqueues it only for a caller that asks, so a
    /// block's graph does not hold it. A selector head launches nothing
    /// ([`Head::tokens_p`] reads the walk's probabilities).
    pub fn enqueue_p(&mut self, gpu: &Gpu, m: usize) -> Result<(), GpuError> {
        self.check(m)?;
        if self.sel.is_some() || self.cor.is_some() {
            // The walk's probabilities come with the lattice, a correction's with its loop.
            return Ok(());
        }
        self.mtp.enqueue_argmax_p_rows_fault(
            gpu.stream(),
            ArgmaxPArgs {
                x: &self.logits,
                n: self.n_head,
                m,
                map: None,
                no_map: &self.no_map,
                vocab: self.n_head,
                fault: gpu.unlabelled_sink(),
                out: &mut self.probs,
                done: &mut self.done,
            },
        )
    }

    /// The `m` rows' normed input, token-major. Blocking; gate use.
    pub fn normed_to_host(&self, stream: &CudaStream, m: usize) -> Result<Vec<f32>, GpuError> {
        self.check(m)?;
        Ok(self.normed.to_host_vec(stream)?[..m * self.hidden].to_vec())
    }

    /// The first `m` columns of the logits as the last launch left them:
    /// `logits[v · m + c]` over [`Head::n_vocab`] rows `v`. After
    /// [`Head::enqueue_logits`] the projection's, after
    /// [`Head::enqueue_markov`] the corrected ones. Blocking.
    pub fn logits(&self, stream: &CudaStream, m: usize) -> Result<Vec<f32>, GpuError> {
        self.check(m)?;
        let mut out = self.logits.to_host_vec(stream)?;
        out.truncate(self.n_head * m);
        Ok(out)
    }

    /// The `m` rows' proposal, head ids: a reduced head's are its own, not
    /// the target's. A selector head's are the walk's (module doc), row 0's
    /// `u32::MAX`. Blocking. A fault the last step copied is
    /// [`GpuError::Fault`], not a proposal; it stays raised on the card until
    /// the `Gpu`'s owner clears it.
    pub fn tokens(&self, stream: &CudaStream, m: usize) -> Result<Vec<u32>, GpuError> {
        self.check(m)?;
        if let Some(sel) = &self.sel {
            return Ok(Head::walked(sel, stream, m)?.0);
        }
        let mut rd = self
            .tok_read
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let out = rd.read_all(stream, &self.tok)?;
        if let Some(fault) = Fault::from_words(out[m], out[m + 1]) {
            return Err(GpuError::fault("dspark::head::tokens", fault));
        }
        Ok(out[..m].to_vec())
    }

    /// The `m` rows' tokens (head ids) and probabilities after
    /// [`Head::enqueue_p`]. Blocking. A fault raised on the card is
    /// [`GpuError::Fault`].
    pub fn tokens_p(
        &self,
        stream: &CudaStream,
        m: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), GpuError> {
        self.check(m)?;
        if let Some(sel) = &self.sel {
            return Head::walked(sel, stream, m);
        }
        if self.cor.is_some() {
            return self.corrected(stream, m);
        }
        let mut rd = self
            .probs_read
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let out = rd.read_all(stream, &self.probs)?;
        if let Some(fault) = Fault::from_words(out[2 * m], out[2 * m + 1]) {
            return Err(GpuError::fault("dspark::head::tokens_p", fault));
        }
        let p = out[m..2 * m].iter().map(|&b| f32::from_bits(b)).collect();
        Ok((out[..m].to_vec(), p))
    }

    /// The selector's walk over the lattice the last block of `m` rows left
    /// (a block of one row, the anchor alone, has none): `m` entries, row 0's (the anchor's) an id of `u32::MAX` and a
    /// probability of NaN, then each row's id and softmax. A row the walk
    /// cannot take (every score −∞), a NaN score or a fault any launch
    /// raised is an error, not a short proposal. Blocking.
    fn walked(
        sel: &Selector,
        stream: &CudaStream,
        m: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), GpuError> {
        if m == 1 {
            return Ok((vec![u32::MAX], vec![f32::NAN]));
        }
        let refuse = |e: SelectorError| GpuError::shape("dspark::head::walk", e.to_string());
        let words = sel.lattice(stream, m)?;
        let lattice = Lattice::from_words(&words, m - 1, selector::TOP_K).map_err(refuse)?;
        let taken = walk_p(&lattice, 0.0).map_err(refuse)?;
        if taken.len() != m - 1 {
            return Err(GpuError::shape(
                "dspark::head::walk",
                format!(
                    "the walk took {} of {} ids: row {} has no finite score",
                    taken.len(),
                    m - 1,
                    taken.len() + 1
                ),
            ));
        }
        let ids = std::iter::once(u32::MAX)
            .chain(taken.iter().map(|t| t.id))
            .collect();
        let p = std::iter::once(f32::NAN)
            .chain(taken.iter().map(|t| t.p))
            .collect();
        Ok((ids, p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dspark::InPlace;
    use crate::dspark::dense::upload_blocks;
    use crate::dspark::fold::{fold, fold_sigma};
    use crate::test_gguf::{Rng, write_file};
    use crate::weights::Weights;
    use gguf::quant::{Q8Block, dequant_row, half_to_f32, quantize_q8_0};
    use gguf::{GgmlType, Split};

    const H: usize = 256;
    const R: usize = 64;
    /// Scored ids: the head's window on a matrix of [`PAD`] rows.
    const N: usize = 1000;
    const PAD: usize = 1024;
    const M: usize = 8;
    const CAP: f32 = 30.0;

    /// A seeded value in [-1, 1).
    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    /// `rows` rows of `k` seeded values times `amp`, quantized to Q8_0: the blocks and their
    /// values as the card reads them.
    fn q8(seed: &mut u64, rows: usize, k: usize, amp: f32) -> (Vec<Q8Block>, Vec<f64>) {
        let mut blocks = Vec::with_capacity(rows * k / 32);
        let mut deq = Vec::with_capacity(rows * k);
        let mut v = [0f32; 32];
        for _ in 0..rows * k / 32 {
            for x in &mut v {
                *x = amp * lcg(seed);
            }
            let b = quantize_q8_0(&v);
            let d = f64::from(half_to_f32(b.d));
            deq.extend(b.q.iter().map(|&q| d * f64::from(q)));
            blocks.push(b);
        }
        (blocks, deq)
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    /// A head over the target's Q5_K matrix in place, the whole of it: every logit of a
    /// block of 1 to 8 rows is the host's f64 dot of the matrix's dequantized row with that row's
    /// normed input, within the q8_1 rounding of the input ([`Q5K_BAND`]), in the
    /// row-major layout the Markov loop reads, and a block's row is the one-row block's, bit for bit.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_q5k_target_head_is_the_hosts_dot_in_every_block() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        // A Q5_K super-block's f16 fields stand at its bytes 0 and 2.
        target_head_is_the_hosts_dot(&gpu, GgmlType::Q5_K, &[0, 2]);
    }

    /// Of a dot's own scale, the root of its terms' squares: `head.rs`'s band for the same launches
    /// over the target's own rows. Another row's input moves a logit by 1.4 of that scale.
    const Q5K_BAND: f64 = 0.03;

    fn target_head_is_the_hosts_dot(gpu: &Gpu, ty: GgmlType, halves: &[usize]) {
        const K: usize = 512;
        const IDS: usize = 600;
        const NAME: &str = "output.weight";
        let s = gpu.stream();
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let block = ty.type_size().expect("a sized type") as usize;
        let mut bytes: Vec<u8> = (0..IDS * K / 256 * block)
            .map(|_| (rng.next() >> 32) as u8)
            .collect();
        for b in bytes.chunks_exact_mut(block) {
            for &at in halves {
                // f16 values in [2^-10, 2^-6): every row is finite.
                let h = ((5 + rng.below(4)) << 10 | rng.below(1 << 10)) as u16;
                b[at..at + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        let mut host = vec![0.0f32; IDS * K];
        for (src, dst) in bytes.chunks(K / 256 * block).zip(host.chunks_mut(K)) {
            dequant_row(ty, src, dst).expect("a row of the type");
        }
        let path = write_file(
            &format!("{ty}-draft-head"),
            &[(NAME.to_string(), vec![K as u64, IDS as u64], ty, bytes)],
        );
        let split = Split::open(&path).expect("the file opens");
        let w = Weights::load_where(s, &split, |_| true).expect("resident");
        drop(split);
        let _ = std::fs::remove_dir_all(path.parent().expect("the file's directory"));
        let gain: Vec<f32> = (0..K).map(|_| rng.uni(0.9, 1.1)).collect();
        // The Markov tables of the one rank the head takes: no launch of this test reads them.
        let table = || {
            DeviceTensor::upload(
                s,
                &vec![0u32; IDS * MARKOV_ROW_WORDS],
                IDS,
                MARKOV_ROW_WORDS,
            )
            .expect("a table")
        };
        // SAFETY: `w` lives to the end of the test, past the head and every launch.
        let target = unsafe { TargetHead::in_place(&w, (NAME, K), gpu.context()) }
            .unwrap_or_else(|e| panic!("a {ty} target matrix: {e}"));
        assert!(
            matches!(target, TargetHead::Q5KInPlace(_)),
            "{ty}: the head reads it as another form"
        );
        let weights = HeadWeights {
            norm: DeviceTensor::upload(s, &gain, 1, K).expect("norm"),
            eps: 1e-6,
            source: HeadSource::Target(target),
            tail: HeadTail::Markov(MarkovTail {
                markov_w1: table(),
                markov_w2: table(),
                to_target: None,
                conf: None,
            }),
        };
        let mut head = Head::new(gpu, weights, K, Head::NARROW_ROWS)
            .unwrap_or_else(|e| panic!("a {ty} draft head: {e}"));
        assert_eq!(head.n_vocab(), IDS);
        let x: Vec<f32> = (0..Head::NARROW_ROWS * K)
            .map(|_| rng.uni(-2.0, 2.0))
            .collect();
        let mut logits = |rows: &[f32]| -> Vec<f32> {
            let m = rows.len() / K;
            let xd = DeviceBuffer::from_host(s, rows).expect("x");
            head.enqueue_logits(gpu, &xd, m).expect("the logits");
            let out = head.logits(s, m).expect("the logits back");
            assert_eq!(out.len(), IDS * m);
            out
        };
        let alone: Vec<Vec<f32>> = x.chunks(K).map(&mut logits).collect();
        for (t, (row, got)) in x.chunks(K).zip(&alone).enumerate() {
            let ms = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / K as f64;
            let sc = 1.0 / (ms + 1e-6).sqrt();
            let normed: Vec<f64> = row
                .iter()
                .zip(&gain)
                .map(|(&v, &g)| f64::from(v) * sc * f64::from(g))
                .collect();
            for (v, (&card, wv)) in got.iter().zip(host.chunks(K)).enumerate() {
                let (sum, sq) = wv
                    .iter()
                    .zip(&normed)
                    .map(|(&a, &b)| f64::from(a) * b)
                    .fold((0.0, 0.0), |(sum, sq), p| (sum + p, sq + p * p));
                let off = (f64::from(card) - sum).abs();
                assert!(
                    off <= Q5K_BAND * sq.sqrt() + 1e-6,
                    "{ty} row {t}, id {v}: the card's {card}, the host's {sum} (the dot's own \
                     scale {})",
                    sq.sqrt()
                );
            }
        }
        for m in 2..=Head::NARROW_ROWS {
            let got = logits(&x[..m * K]);
            for (at, &card) in got.iter().enumerate() {
                let (v, t) = (at / m, at % m);
                assert_eq!(
                    card.to_bits(),
                    alone[t][v].to_bits(),
                    "{ty} block of {m} rows, id {v} row {t}: {card}, the one-row block's {}",
                    alone[t][v]
                );
            }
        }
    }

    /// The anchor form of the recurrent head against its rule on the host in f64 with the
    /// correction unfolded, `output · (hidden_out · e + b)` where the card reads the folded
    /// `W2 · e + c` ([`super::super::fold`]). Row 0 is the anchor: its logits are the projection's,
    /// which the loop leaves alone. Each later row runs from the state 0 and the anchor id
    /// (`first[0]`) on row 1 and the card's own previous id after, and its logits are
    /// `cap · tanh((base + bias) / cap)` within the fold's band: six times `fold_sigma` over that
    /// id's row of `W2` (the requantization's error, uniform within half a step, as a normal sum
    /// over the rank), plus the device tanh's 2^-10 of the value and 1e-4 of f32 sums.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_anchor_rnn_head_is_the_host_rule() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let s = gpu.stream();
        let mut seed = 0x1234_5678u64;
        let (out_blocks, out) = q8(&mut seed, PAD, H, 0.05);
        let target = upload_blocks(&gpu, &out_blocks, PAD, H).expect("the target's output");
        let ho: Vec<f32> = (0..H * R).map(|_| 0.1 * lcg(&mut seed)).collect();
        let hb: Vec<f32> = (0..H).map(|_| 0.5 * lcg(&mut seed)).collect();
        let (w1_blocks, w1) = q8(&mut seed, PAD, R, 0.5);
        let k = 2 * R + 2 * H;
        let (j_blocks, joint) = q8(&mut seed, 3 * R, k, 0.05);
        let jb: Vec<f32> = (0..3 * R).map(|_| 0.1 * lcg(&mut seed)).collect();
        let gain: Vec<f32> = (0..H).map(|_| 1.0 + 0.1 * lcg(&mut seed)).collect();
        let x: Vec<f32> = (0..M * H).map(|_| lcg(&mut seed)).collect();
        let ctx: Vec<f32> = (0..H).map(|_| lcg(&mut seed)).collect();
        let first = 7u32;

        // SAFETY: `target` lives to the end of the test, past the head and every launch.
        let source = unsafe {
            TargetHead::Q8_0InPlace {
                qs: InPlace::rows(&target.qs, N, gpu.context()).expect("qs"),
                d: InPlace::rows(&target.d, N, gpu.context()).expect("d"),
            }
        };
        let folded = fold(&gpu, &source, &ho, &hb, H, R).expect("the fold");
        let w2_scales: Vec<f32> = folded
            .w2
            .d
            .buf()
            .to_host_vec(s)
            .expect("W2's scales")
            .into_iter()
            .map(half_to_f32)
            .collect();
        let w = HeadWeights {
            norm: DeviceTensor::upload(s, &gain, 1, H).expect("norm"),
            eps: 1e-6,
            source: HeadSource::Target(source),
            tail: HeadTail::MarkovRnn(RnnTail {
                w1: upload_blocks(&gpu, &w1_blocks, PAD, R).expect("w1"),
                w2: folded.w2,
                joint: upload_blocks(&gpu, &j_blocks, 3 * R, k).expect("joint"),
                joint_b: DeviceBuffer::from_host(s, &jb).expect("joint b"),
                softcap: Some(CAP),
                row: RnnTail::ANCHOR,
                c: Some(folded.c),
            }),
        };
        let mut head = Head::new(&gpu, w, H, M).expect("the head");
        head.ctx_row_mut()
            .expect("the anchor form's context row")
            .copy_from_host(s, &ctx)
            .expect("ctx");
        let xd = DeviceBuffer::from_host(s, &x).expect("x");
        let fd = DeviceBuffer::from_host(s, &[first]).expect("first");
        head.enqueue_logits(&gpu, &xd, M).expect("logits");
        head.enqueue_rnn(&gpu, M, &fd).expect("the loop");
        let got = head.logits(s, M).expect("logits back");
        let tok = head.tokens(s, M).expect("ids back");

        let normed: Vec<Vec<f64>> = x
            .as_chunks::<H>()
            .0
            .iter()
            .map(|row| {
                let ms = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / H as f64;
                let sc = 1.0 / (ms + 1e-6).sqrt();
                row.iter()
                    .zip(&gain)
                    .map(|(&v, &g)| f64::from(v) * sc * f64::from(g))
                    .collect()
            })
            .collect();
        let at = |v: usize, t: usize| f64::from(got[v * M + t]);
        let base = |v: usize, t: usize| dot(&out[v * H..][..H], &normed[t]);

        let worst0 = (0..N)
            .map(|v| (at(v, 0) - base(v, 0)).abs())
            .fold(0.0, f64::max);
        println!("anchor row: max |card - projection| {worst0:.2e}");
        assert!(
            worst0 <= 1e-4,
            "row 0 (the anchor) is {worst0:.3e} off the projection's logits: the loop ran on it"
        );

        let ho: Vec<f64> = ho.iter().map(|&v| f64::from(v)).collect();
        let ctx: Vec<f64> = ctx.iter().map(|&v| f64::from(v)).collect();
        let mut state = vec![0f64; R];
        let mut worst = (0.0f64, 0, 0, 0.0, 0.0, 0.0);
        for t in 1..M {
            let prev = if t == 1 { first } else { tok[t - 1] } as usize;
            let input: Vec<f64> = state
                .iter()
                .chain(&w1[prev * R..][..R])
                .chain(&normed[t])
                .chain(&ctx)
                .copied()
                .collect();
            let a: Vec<f64> = (0..3 * R)
                .map(|r| dot(&joint[r * k..][..k], &input) + f64::from(jb[r]))
                .collect();
            let e: Vec<f64> = (0..R)
                .map(|r| {
                    let g = 1.0 / (1.0 + (-a[r]).exp());
                    let c = a[R + r].tanh();
                    state[r] = c + g * (state[r] - c);
                    a[2 * R + r].tanh()
                })
                .collect();
            let corr: Vec<f64> = (0..H)
                .map(|i| dot(&ho[i * R..][..R], &e) + f64::from(hb[i]))
                .collect();
            let e32: Vec<f32> = e.iter().map(|&v| v as f32).collect();
            for v in 0..N {
                let sum = base(v, t) + dot(&out[v * H..][..H], &corr);
                let want = f64::from(CAP) * (sum / f64::from(CAP)).tanh();
                let band = 6.0 * fold_sigma(&w2_scales[v * (R / 32)..][..R / 32], &e32)
                    + want.abs() / 1024.0
                    + 1e-4;
                let err = (at(v, t) - want).abs();
                if err / band > worst.0 {
                    worst = (err / band, t, v, at(v, t), want, band);
                }
            }
        }
        let (ratio, t, v, card, want, band) = worst;
        println!(
            "rows 1..{M}: worst |card - unfolded| / band {ratio:.3} (row {t} id {v}: {card:.5} \
             against {want:.5}, band {band:.2e})"
        );
        assert!(
            ratio <= 1.0,
            "row {t} id {v}: the card's {card} against the unfolded rule's {want}, band {band:.3e}"
        );
    }
}
