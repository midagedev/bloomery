//! The card leg of a routed layer's experts, common to every program that runs
//! experts on the card by the kernel table (`model::placement::kernels`):
//! the four launches from a layer's normed rows to its slots' down rows.
//!
//! One run covers `m` tokens of `slots_per_col` routed slots each:
//! - the normed rows in q8_1 (`m` columns, `Gpu::enqueue_quantize_q8_1_cols`);
//! - the gate·up `_sel` of the entry [`kernels::gate_up`] names for the
//!   stacks' type, the activation rule a launch argument, slot `s` against
//!   column `s / slots_per_col`, writing `h` (`ff` rows a slot);
//! - the q8_1 of the card slots' `h` columns in the form the down entry reads
//!   ([`DownAct`]: `Q4kSelKernels::enqueue_quantize_sel` for 128-value
//!   blocks, `Q5Kernels::enqueue_quantize_q8_sel` for 32-value blocks; a slot
//!   the run places off the card is left alone);
//! - the down `_sel` of the entry [`kernels::down`] names, writing `down`
//!   (`n` rows a slot).
//!
//! - optionally the card slots' weighted sum ([`LegSum`], `crate::card_slots`):
//!   a token's slots in slot order, written to a caller's `acc`.
//!
//! A slot's rows are what a one-token run writes for it, whatever `m`, so a
//! unit of a prompt batch and a decode step leave the same bits for the same
//! slot. One token's slots name each expert once and run slot-local launches.
//! Among several tokens' slots an expert can repeat, and a run of more than
//! one token takes the entries that read each distinct expert once and walk it
//! for every slot that names it: Q8_0, NVFP4 and MXFP8 on every device, Q4_K,
//! Q5_K, Q6_K and MXFP4 in the file's blocks (`crate::kquant::cols`) on a
//! device that allocates from host memory ([`CardLeg::read_once`]). The
//! i-quants, Q1_0, Q2_K, Q3_K, Q5_1, IQ4_NL and Q2_0 stay slot-local at every
//! `m`.
//!
//! The relu² form ([`Relu2Leg`]) is the same four launches for an expert with
//! no gate, `h = relu(up · x)²`, over the types [`kernels::relu2_leg_runs`]
//! admits alone, the 32-value-block types, NVFP4 in its planes, MXFP4 in the
//! file's blocks (`mxfp4_gemv_sel` over the 32-value activation) and IQ1_S
//! and IQ2_XXS in the file's blocks (`iq1_s_gemv_sel32`, `iq2_xxs_gemv_sel32`:
//! each 32-value sub-block against its own activation block,
//! [`kernels::relu2_iq_runs`]):
//! - the token's normed row in 32-value q8_1, once in the column of each of
//!   its slots (`Q5Kernels::enqueue_quantize_q8_rep`), so the up is a
//!   down-shaped `_sel` that reads column `s` for slot `s` ([`kernels::up`])
//!   and no `_sel` entry has a column rule of its own;
//! - the up `_sel`, writing `h` (`ff` rows a slot);
//! - the q8_1 of the card slots' `max(h, 0)²` in the form the down reads
//!   (`Q5Kernels::enqueue_quantize_q8_sel_relu_sqr`; a slot the run places
//!   off the card is left alone), or of `relu(s · tanh(h / s))²` for an
//!   expert whose square is clamped ([`Relu2Leg::enqueue_clamped`],
//!   [`crate::relu2_clamp`]);
//! - the down `_sel`;
//! - optionally ([`Relu2Leg::enqueue_post`]) the per-expert output norm: each
//!   card slot's down row normed, then multiplied by its expert's own gain
//!   row (`crate::card_slots::ExpertNormKernels`), into rows beside the
//!   down's;
//! - and, optionally, the card slots' weighted sum (of the normed rows where
//!   the run norms them).
//!
//! A clamped run over i-quant stacks ([`kernels::relu2_q8act_runs`]) is the
//! same four launches over the 128-value form: the token's row in the column
//! of each card slot (`Relu2ClampKernels::enqueue_quantize_rep`), the raw-block
//! `_sel` of the up's type, the clamped square's q8_1 of the card slots' rows
//! (`Relu2ClampKernels::enqueue_quantize_sel_clamp_sqr`), the `_sel` of the
//! down's. [`Relu2Stacks::act`] says which form a layer runs.
//!
//! The widths need not be multiples of 256 over the 32-value form: `n` and `ff`
//! are multiples of 32 there and of 256 over the 128-value one.
//!
//! What stays with the caller, because it is the family's: the slots' places
//! `sel` (the handoff's, or a batch's `CardSlotKernels::enqueue_places`), what
//! the sum is combined with (a shared expert, the residual, the host tier's
//! rows) or its own sum where the common one is not its rule (the expert
//! tier's rows beside the card's, another slot count or weight pitch), and
//! the routing weights. A caller whose down rows live in a buffer of its own
//! (the expert tier's staged rows) runs [`CardLeg::enqueue_rows`].
//!
//! The run launches the entries [`kernels::card_gate_up_runs`] and
//! [`kernels::card_down_runs`] admit, each stack by its role, and a Q8_0 gate
//! and up ([`GateUpEntry::Q8_0`]) for a program whose arms name it
//! ([`LegStacks::of_arms`]; the other families' constructors read the first two
//! tables and keep a Q8_0 gate·up on the host). The launchers read an
//! activation of more columns than a run uses (a [`LegBufs`] sized for `cap`
//! tokens serves a unit of fewer in one launch).
//! The buffers hold the down's activation in one form ([`LegBufs::for_down`])
//! or in both, for a caller whose layers' downs read either
//! ([`LegBufs::for_downs`]); a stack whose down entry reads a form they do not
//! hold is refused by name before the first launch.
//! A stack of any other type is refused by name when the stacks are read
//! ([`LegStacks::of`]), and an entry the table names but the run has no arm
//! for is refused by name at the launch. A gate and up reads the 128-value
//! columns whatever its type, a Q2_0 one among them, whose down reads the
//! 32-value form ([`DownAct`]).
//!
//! A prompt walk that runs a unit's card slots through a route table reads
//! each resident stack by the GEMM entry [`kernels::gemm`] names for its type
//! ([`StackW::route`], [`LegStacks::block`]); the table and the SwiGLU between
//! the launches stay with the walk, which runs the block as [`RouteBlock`]:
//! the gate and up GEMMs, the SwiGLU into the form the down GEMM reads, and the
//! down GEMM. The expert stream's ring holds a half of host experts in the
//! card stacks' forms, and every family's ring pass reads it through
//! [`with_ring`] as the same block.

use crate::arch::qwen3moe::routed::{RoutedGateUp, RoutedKernels, RoutedTy};
use crate::card_slots::{CardAcc, CardSlotKernels, CardSlots, ExpertNorm, ExpertNormKernels};
use crate::expert_input::{Protection, Slots};
use crate::fault::FaultSink;
use crate::gate_up_pair::GateUpPairKernels;
use crate::gemm::{
    GateUpArgs, GateUpKernels, Gemm32Args, Gemm32Kernels, Gemm32Weight, GemmAct, GemmAct32,
    GemmArgs, GemmInput, GemmKernels, GemmRoute, GemmWeight, RouteSet, place_map,
};
use crate::host::xstream::RingLayer;
use crate::iq_sel::{IqDown, IqGateUp, Q20Down};
use crate::kquant::down_join::{DownJoin, DownJoinKernels, DownJoinTy};
use crate::kquant::{Act, GateUpAct, SelDown};
use crate::mxfp4_sel::{Mxfp4SelKernels, Nvfp4Down, Nvfp4GateUp, Nvfp4SelKernels, Nvfp4Stack};
use crate::mxfp8_sel::{Mxfp8Down, Mxfp8GateUp, Mxfp8SelKernels, Mxfp8Stack};
use crate::q3k_sel::Q3kSelKernels;
use crate::q4k_sel::QuantSel;
use crate::q5::{Q5Kernels, Q8Blocks32};
use crate::q5_1_sel::{Q51SelDown, Q51SelKernels};
use crate::q6k_sel::Q6kSelKernels;
use crate::q8_0_sel32::{Q80SelDown, Q80SelKernels};
use crate::quant_sel::QuantSelKernels;
use crate::raw_down_join::raw_type;
use crate::raw_gate_up_q8::{self, RawGateUpQ8, RawGateUpQ8Kernels};
use crate::relu2_clamp::{CLAMP_SCALE, Relu2ClampKernels};
use crate::route_softmax::RouterOut;
use crate::weights::{DevWeight, Weights};
use crate::{DeviceTensor, Gpu, GpuError, Q8Act};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use gguf::GgmlType;
pub use model::ops::ExpertInput;
use model::placement::accepts::{self, LegArms};
use model::placement::kernels::{self, DownAct, DownEntry, DownForms, GateUpEntry, GemmEntry};
use std::sync::Arc;

/// What the leg's errors name.
const WHAT: &str = "CardLeg";

/// What a [`LegBufs`] is sized for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LegShape {
    /// Tokens (columns of the normed rows) one run covers at most.
    pub cap: usize,
    /// Routed slots a token carries: the gate·up's `slots_per_col`.
    pub slots_per_col: usize,
    /// The model's width: a normed row's values and a down slot's rows.
    pub n: usize,
    /// The routed experts' width: a gate·up slot's rows.
    pub ff: usize,
}

impl LegShape {
    /// Slots of a run of `cap` tokens.
    const fn slots(self) -> usize {
        self.cap * self.slots_per_col
    }
}

/// The card slots' q8_1 columns in each form the buffers hold.
struct ActForms {
    q8_act: Option<Q8Act>,
    blocks32: Option<Q8Blocks32>,
}

impl ActForms {
    /// The columns in the form `act`, `None` when the buffers hold none.
    fn of(&mut self, act: DownAct) -> Option<ActH<'_>> {
        match act {
            DownAct::Q8Act => self.q8_act.as_mut().map(ActH::Q8Act),
            DownAct::Q8Blocks32 => self.blocks32.as_mut().map(ActH::Blocks32),
        }
    }

    fn bytes(&self) -> usize {
        self.q8_act.as_ref().map_or(0, Q8Act::device_bytes)
            + self
                .blocks32
                .as_ref()
                .map_or(0, |a| a.q.num_bytes() + a.s8.num_bytes() + a.d8.num_bytes())
    }
}

/// The card slots' q8_1 columns in the form a run's down entry reads.
enum ActH<'b> {
    Q8Act(&'b mut Q8Act),
    Blocks32(&'b mut Q8Blocks32),
}

/// One run's buffers for up to `shape.cap` tokens: the normed rows' q8_1 form,
/// the gate·up's rows, the card slots' q8_1 columns in each form the buffers
/// hold and the down's rows.
pub struct LegBufs {
    shape: LegShape,
    act_x: Q8Act,
    h: DeviceBuffer<f32>,
    act_h: ActForms,
    down: DeviceBuffer<f32>,
    protection: Option<Protection>,
}

impl LegBufs {
    /// The gate·up's rows the last run left: `ff` values a slot, slot `r · slots_per_col + j` the
    /// activation the down reads for token `r`'s pick `j` (the importance collector's input).
    #[must_use]
    pub fn act_rows(&self) -> &DeviceBuffer<f32> {
        &self.h
    }

    /// The buffers for runs of `shape` whose down entries read [`DownAct::
    /// Q8Act`] (the K-quant, MXFP4 and IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M,
    /// IQ3_XXS, IQ3_S, IQ4_XS and Q1_0 downs).
    /// Load-time or first-prompt only.
    pub fn new(stream: &CudaStream, shape: LegShape) -> Result<LegBufs, GpuError> {
        LegBufs::for_down(stream, shape, DownAct::Q8Act)
    }

    /// The buffers for runs of `shape` whose down entries read `act`, the form
    /// [`kernels::down`] names for the stacks' type. Load-time or first-prompt
    /// only.
    pub fn for_down(
        stream: &CudaStream,
        shape: LegShape,
        act: DownAct,
    ) -> Result<LegBufs, GpuError> {
        LegBufs::for_downs(stream, shape, DownForms::of(act))
    }

    /// The buffers for runs of `shape` over layers whose down entries read
    /// either form of `downs`: the slots' columns in each, the rest shared, so
    /// one run's rows land in [`LegBufs::down`] whatever its down's form.
    /// Load-time or first-prompt only.
    pub fn for_downs(
        stream: &CudaStream,
        shape: LegShape,
        downs: DownForms,
    ) -> Result<LegBufs, GpuError> {
        let slots = shape.slots();
        let act_h = ActForms {
            q8_act: downs
                .holds(DownAct::Q8Act)
                .then(|| Q8Act::with_slots(stream, slots, shape.ff))
                .transpose()?,
            blocks32: downs
                .holds(DownAct::Q8Blocks32)
                .then(|| Q8Blocks32::with_slots(stream, shape.ff, slots))
                .transpose()?,
        };
        Ok(LegBufs {
            shape,
            act_x: Q8Act::with_tier_cols(stream, shape.cap, shape.n)?,
            h: DeviceBuffer::zeroed(stream, slots * shape.ff)?,
            act_h,
            down: DeviceBuffer::zeroed(stream, slots * shape.n)?,
            protection: None,
        })
    }

    /// Select the loaded down-input policy before capture or execution.
    pub fn set_expert_input(&mut self, gpu: &Gpu, policy: ExpertInput) -> Result<(), GpuError> {
        match policy {
            ExpertInput::Direct => self.protection = None,
            ExpertInput::AmaxF16 if self.protection.is_none() => {
                self.protection = Some(Protection::new(gpu, self.shape.slots())?);
            }
            ExpertInput::AmaxF16 => {}
        }
        Ok(())
    }

    /// The shape the buffers were made for.
    #[must_use]
    pub fn shape(&self) -> LegShape {
        self.shape
    }

    /// Device bytes of the buffers, as allocated: [`kernels::leg_bytes`] of
    /// their shape and forms.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.act_x.device_bytes()
            + self.h.num_bytes()
            + self.act_h.bytes()
            + self.down.num_bytes()
            + self.protection.as_ref().map_or(0, Protection::bytes)
    }

    /// The down rows of the last run: `n` values a slot, slot-major, the
    /// slots the run placed on the card (the rest are as an earlier run left
    /// them).
    #[must_use]
    pub fn down(&self) -> &DeviceBuffer<f32> {
        &self.down
    }

    /// The down rows for a route GEMM over the same slots to write its
    /// slots' rows into ([`RouteBlock::enqueue_rule`]), slot-major as a run
    /// leaves them, so the card sum reads both alike.
    pub(crate) fn down_mut(&mut self) -> &mut DeviceBuffer<f32> {
        &mut self.down
    }
}

/// Device bytes a [`LegBufs::new`] of `shape` allocates, counted before it
/// does: [`leg_bytes_for`] of the [`DownAct::Q8Act`] form.
#[must_use]
pub fn leg_bytes(shape: LegShape) -> usize {
    leg_bytes_for(shape, DownAct::Q8Act)
}

/// Device bytes a [`LegBufs::for_down`] of `shape` and `act` allocates,
/// counted before it does: [`kernels::leg_bytes`] of the one form, the one
/// formula of them (the normed rows' q8_1 form, `cap` columns of `n`; the
/// gate·up's rows; the card slots' q8_1 columns, `cap · slots_per_col` of
/// `ff`; the down's rows).
#[must_use]
pub fn leg_bytes_for(shape: LegShape, act: DownAct) -> usize {
    let b = kernels::leg_bytes(
        shape.cap as u64,
        shape.slots_per_col as u64,
        shape.n as u64,
        shape.ff as u64,
        DownForms::of(act),
    );
    usize::try_from(b).expect("the leg's bytes fit a usize")
}

/// A resident routed stack's device form: the file's blocks as words
/// (`DevWeight::KQuant`), NVFP4's planes and its experts' scales
/// (`DevWeight::Nvfp4Stack`), a Q5_0 stack in the `pack_q5_0` layout
/// (`DevWeight::Q5_0`), which `q5_0_gemv_sel` reads, or MXFP8's planes
/// (`DevWeight::Mxfp8`).
#[derive(Clone, Copy)]
pub(crate) enum StackW<'a> {
    Words(&'a DeviceTensor<u32>),
    Nvfp4(Nvfp4Stack<'a>),
    Q5_0(&'a DeviceTensor<u32>),
    Mxfp8(Mxfp8Stack<'a>),
}

impl<'a> StackW<'a> {
    /// The resident routed stack `name` of `w` and its file type, for a walk
    /// whose route GEMM reads it ([`StackW::route`]): the file's blocks as
    /// words, Q5_0 packed, NVFP4's planes (type [`GgmlType::NVFP4`]) or
    /// MXFP8's (type [`GgmlType::MXFP8`]). Any other weight is refused by name
    /// as `what`'s.
    pub(crate) fn resident(
        what: &'static str,
        w: &'a Weights,
        name: &str,
    ) -> Result<(GgmlType, StackW<'a>), GpuError> {
        match w.get(name) {
            Some(DevWeight::KQuant { ty, w, .. }) => Ok((*ty, StackW::Words(w))),
            Some(DevWeight::Q5_0 { w, .. }) => Ok((GgmlType::Q5_0, StackW::Q5_0(w))),
            Some(DevWeight::Nvfp4Stack { .. }) => {
                Ok((GgmlType::NVFP4, StackW::Nvfp4(w.nvfp4_stack(what, name)?)))
            }
            Some(DevWeight::Mxfp8 { qs, e, .. }) => {
                Ok((GgmlType::MXFP8, StackW::Mxfp8(Mxfp8Stack { qs, e })))
            }
            _ => Err(GpuError::tensor(
                what,
                name,
                "a resident routed stack (the file's blocks as words, Q5_0 packed, or NVFP4 or MXFP8 planes)",
            )),
        }
    }

    /// Rows the stack holds, every expert's.
    pub(crate) fn rows(&self) -> usize {
        match self {
            StackW::Words(w) | StackW::Q5_0(w) => w.rows(),
            StackW::Nvfp4(s) => s.qs.rows(),
            StackW::Mxfp8(s) => s.qs.rows(),
        }
    }

    /// The stack, of file type `ty`, as the route GEMM the kernel table names
    /// for that type reads it ([`kernels::gemm`]): a K-quant's or an
    /// i-quant's words through the grouped GEMM, the file's Q8_0, Q5_1,
    /// IQ4_NL or Q2_0 blocks, a Q5_0 stack's packed words and NVFP4's or MXFP8's planes
    /// through the 32-value GEMM. `None` for a type the table names no GEMM for, or a
    /// form that GEMM does not read.
    pub(crate) fn route(self, ty: GgmlType) -> Option<RouteW<'a>> {
        Some(match (kernels::gemm(ty)?, self) {
            (GemmEntry::Q8_0, StackW::Words(w)) => RouteW::Blocks32(Gemm32Weight::Q8_0File(w)),
            (GemmEntry::Q5_0, StackW::Q5_0(w)) => RouteW::Blocks32(Gemm32Weight::Q5_0Packed(w)),
            (GemmEntry::Q5_1, StackW::Words(w)) => RouteW::Blocks32(Gemm32Weight::Q5_1File(w)),
            (GemmEntry::Iq4nl, StackW::Words(w)) => RouteW::Blocks32(Gemm32Weight::Iq4NlFile(w)),
            (GemmEntry::Q2_0, StackW::Words(w)) => RouteW::Blocks32(Gemm32Weight::Q2_0File(w)),
            (GemmEntry::Nvfp4, StackW::Nvfp4(s)) => RouteW::Blocks32(Gemm32Weight::Nvfp4Planes(s)),
            (GemmEntry::Mxfp8, StackW::Mxfp8(s)) => RouteW::Blocks32(Gemm32Weight::Mxfp8Planes(s)),
            (entry, StackW::Words(w)) => RouteW::Grouped(GemmWeight::of_entry(entry)?, w),
            (_, StackW::Nvfp4(_) | StackW::Q5_0(_) | StackW::Mxfp8(_)) => return None,
        })
    }
}

/// A resident routed stack as a prompt walk's route GEMM reads it
/// ([`StackW::route`]).
#[derive(Clone, Copy)]
pub enum RouteW<'a> {
    /// The grouped GEMM's type and the stack's words, over the unit's q8_1
    /// rows of 128 values (`GemmAct`).
    Grouped(GemmWeight, &'a DeviceTensor<u32>),
    /// The 32-value GEMM's weight, over the unit's q8 rows of 32 values
    /// (`GemmAct32`).
    Blocks32(Gemm32Weight<'a>),
}

/// Where [`RouteBlock::enqueue_fused`] leaves the down's rows, a slot each: F32, or its BF16 bits
/// (`GemmKernels::enqueue_gemm_bf16`; the sum over them is
/// `CardSlotKernels::enqueue_card_acc_bf16`).
pub enum DownOut<'a> {
    F32(&'a mut DeviceBuffer<f32>),
    Bf16(&'a mut DeviceBuffer<u16>),
}

/// A routed block over a route table, the wide arm of a prompt walk that runs
/// a layer's card experts: the gate and up GEMMs, the SwiGLU into the form the
/// down GEMM reads, and the down GEMM, each as the kernel table's GEMM entry
/// of its stack's type reads it ([`StackW::route`]). The gate and up are one
/// type, so one input form; the down's form is its own.
pub struct RouteBlock<'a> {
    pub gate: RouteW<'a>,
    pub up: RouteW<'a>,
    pub down: RouteW<'a>,
    /// Rows an expert of the gate and up: the SwiGLU's values a column.
    pub ff: usize,
    /// Rows an expert of the down.
    pub hidden: usize,
}

/// The rows a [`RouteBlock`] reads and writes: the unit's normed rows in the
/// form the gate and up read (the other absent), the gate and up outputs, the
/// SwiGLU rows in the form the down reads (the other absent), and the down's
/// output.
pub struct RouteIo<'a> {
    pub x128: Option<&'a GemmAct>,
    pub x32: Option<&'a GemmAct32>,
    pub g: &'a mut DeviceBuffer<f32>,
    pub u: &'a mut DeviceBuffer<f32>,
    pub h128: Option<&'a mut GemmAct>,
    pub h32: Option<&'a mut GemmAct32>,
    pub y: &'a mut DeviceBuffer<f32>,
}

impl RouteBlock<'_> {
    /// Enqueue the block over `n_slots` slot columns of `route`'s table, the
    /// gate and up reading each slot's token column (`top_k` slots a token) and
    /// the down its own slot's: six launches. A form a stack reads that `io`
    /// lacks, a gate and up the table reads by two GEMMs, and a block whose
    /// gate and up are of two types are refused by name before the first
    /// launch. Asynchronous, allocation-free, capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "the card, the two GEMM kernel sets, the table and its column rule, the slots, the rows and the fault sink (rust-quality R8)"
    )]
    pub(crate) fn enqueue(
        &self,
        gpu: &Gpu,
        (gemm, g32): (&GemmKernels, &Gemm32Kernels),
        (route, top_k): (&GemmRoute, usize),
        n_slots: usize,
        io: RouteIo<'_>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        self.enqueue_rule(
            gpu,
            (Some(gemm), g32),
            (route, top_k),
            n_slots,
            (io, Act::SiluMul),
            fault,
        )
    }

    /// Whether the gate and up read the unit's rows as q8 blocks of 32 ([`RouteIo::x32`]), else as
    /// the grouped GEMM's q8_1 blocks of 128 ([`RouteIo::x128`]).
    pub(crate) fn reads_blocks32(&self) -> bool {
        matches!(self.gate, RouteW::Blocks32(_))
    }

    /// Whether [`RouteBlock::enqueue_fused`] runs this block: a gate and up of one type the fused
    /// launch reads, and a down over q8_1 blocks of 128.
    #[must_use]
    pub fn fuses(&self) -> bool {
        matches!(
            (self.gate, self.up, self.down),
            (RouteW::Grouped(ty, _), RouteW::Grouped(tu, _), RouteW::Grouped(..))
                if ty == tu && GateUpKernels::fuses(ty, self.ff)
        )
    }

    /// The block with the gate, the up, their rule and the down's quantizer in one launch
    /// (`gemm::GateUpKernels`) and the down in a second, the down rows [`RouteBlock::enqueue_rule`]
    /// leaves, or those rounded to BF16 ([`DownOut`]): `x` the unit's columns, `h` the slots' for the down. The gate and up rows are written
    /// nowhere. A block [`RouteBlock::fuses`] does not take is refused by name before the first
    /// launch. Asynchronous, allocation-free, capturable.
    pub fn enqueue_fused(
        &self,
        gpu: &Gpu,
        (fused, gemm): (&GateUpKernels, &GemmKernels),
        (route, top_k): (&GemmRoute, usize),
        (x, h, y): (&GemmAct, &mut GemmAct, DownOut<'_>),
        rule: Act,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let (RouteW::Grouped(ty, gate), RouteW::Grouped(_, up), RouteW::Grouped(td, down), true) =
            (self.gate, self.up, self.down, self.fuses())
        else {
            return Err(GpuError::shape(
                "card_leg::RouteBlock::enqueue_fused",
                "a gate and up the fused launch does not read, or a down over blocks of 32",
            ));
        };
        let stream = gpu.stream();
        fused.enqueue(
            stream,
            &GateUpArgs {
                ty,
                gate,
                up,
                rows_per_expert: self.ff,
                act: x,
                route,
                input: GemmInput::Shared { top_k },
                rule,
            },
            h,
            fault,
        )?;
        macro_rules! args {
            ($y:expr) => {
                GemmArgs {
                    ty: td,
                    w: down,
                    rows_per_expert: self.hidden,
                    act: h,
                    route,
                    input: GemmInput::PerSlot,
                    y: $y,
                }
            };
        }
        match y {
            DownOut::F32(y) => gemm.enqueue_gemm(stream, args!(y)),
            DownOut::Bf16(y) => gemm.enqueue_gemm_bf16(stream, args!(y)),
        }
    }

    /// [`RouteBlock::enqueue`] under the gate·up rule `rule` (`kquant::act`:
    /// `silu(g) · u`, ik's clamped SwiGLU or the OAI SwiGLU) between the
    /// gate and up GEMMs and the down's form, the same six launches
    /// ([`Act::SiluMul`] launches `enqueue`'s SwiGLU entries). A caller with
    /// no grouped GEMM kernels passes `None`: a block the grouped GEMM reads
    /// is then refused by name before the first launch.
    #[allow(
        clippy::too_many_arguments,
        reason = "the card, the two GEMM kernel sets, the table and its column rule, the slots, the rows and their rule, and the fault sink (rust-quality R8)"
    )]
    pub fn enqueue_rule(
        &self,
        gpu: &Gpu,
        (gemm, g32): (Option<&GemmKernels>, &Gemm32Kernels),
        (route, top_k): (&GemmRoute, usize),
        n_slots: usize,
        (io, rule): (RouteIo<'_>, Act),
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        self.enqueue_input(
            gpu,
            (gemm, g32),
            (route, top_k),
            n_slots,
            (io, rule),
            None,
            fault,
        )
    }

    /// The routed block under its loaded expert-input policy.
    #[allow(clippy::too_many_arguments, reason = "route execution contract")]
    pub(crate) fn enqueue_input(
        &self,
        gpu: &Gpu,
        (gemm, g32): (Option<&GemmKernels>, &Gemm32Kernels),
        (route, top_k): (&GemmRoute, usize),
        n_slots: usize,
        (io, rule): (RouteIo<'_>, Act),
        mut protection: Option<&mut Protection>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT_B: &str = "card_leg::RouteBlock";
        let stream = gpu.stream();
        let RouteIo {
            x128,
            x32,
            g,
            u,
            h128,
            h32,
            y,
        } = io;
        let lacks = |form: &'static str| {
            GpuError::shape(
                WHAT_B,
                format!("a block that reads {form}, which the rows lack"),
            )
        };
        let grouped_k = || {
            gemm.ok_or_else(|| {
                GpuError::shape(
                    WHAT_B,
                    "a block the grouped GEMM reads, beside no grouped GEMM kernels",
                )
            })
        };
        if [self.gate, self.up, self.down]
            .iter()
            .any(|w| matches!(w, RouteW::Grouped(..)))
        {
            grouped_k()?;
        }
        let input = GemmInput::Shared { top_k };
        match (self.gate, self.up) {
            (RouteW::Grouped(ty, wg), RouteW::Grouped(tu, wu)) if ty == tu => {
                let act = x128.ok_or_else(|| lacks("q8_1 blocks of 128 (the gate and up)"))?;
                let gemm = grouped_k()?;
                for (w, y) in [(wg, &mut *g), (wu, &mut *u)] {
                    gemm.enqueue_gemm(
                        stream,
                        GemmArgs {
                            ty,
                            w,
                            rows_per_expert: self.ff,
                            act,
                            route,
                            input,
                            y,
                        },
                    )?;
                }
            }
            (RouteW::Blocks32(wg), RouteW::Blocks32(wu)) => {
                let act = x32.ok_or_else(|| lacks("q8 blocks of 32 (the gate and up)"))?;
                for (w, y) in [(wg, &mut *g), (wu, &mut *u)] {
                    g32.enqueue_gemm32(
                        stream,
                        Gemm32Args {
                            w,
                            rows_per_expert: self.ff,
                            act,
                            route,
                            input,
                            y,
                        },
                    )?;
                }
            }
            _ => {
                return Err(GpuError::shape(
                    WHAT_B,
                    "a gate and an up the table does not read by one GEMM of one type",
                ));
            }
        }
        let (ids, counts) = route.expert_slots();
        let selected = Slots {
            ids,
            counts,
            routed: true,
            n_card: 0,
            len: n_slots,
        };
        if let Some(p) = protection.as_deref_mut() {
            p.kernels.normalize(
                gpu,
                (g, u, &mut p.scales),
                &selected,
                self.ff,
                Some(rule),
                fault,
            )?;
        }
        let per_slot = GemmInput::PerSlot;
        match self.down {
            RouteW::Grouped(ty, w) => {
                let act = h128.ok_or_else(|| lacks("q8_1 blocks of 128 (the down)"))?;
                let gemm = grouped_k()?;
                if protection.is_some() {
                    gpu.enqueue_quantize_gemm(g, n_slots, act, fault)?;
                } else {
                    gemm.enqueue_swiglu_act_quant(stream, g, u, rule, n_slots, act, fault)?;
                }
                gemm.enqueue_gemm(
                    stream,
                    GemmArgs {
                        ty,
                        w,
                        rows_per_expert: self.hidden,
                        act,
                        route,
                        input: per_slot,
                        y,
                    },
                )?;
            }
            RouteW::Blocks32(w) => {
                let act = h32.ok_or_else(|| lacks("q8 blocks of 32 (the down)"))?;
                if protection.is_some() {
                    g32.enqueue_quantize_gemm32(stream, g, n_slots, act, fault)?;
                } else {
                    match rule {
                        Act::SiluMul => {
                            g32.enqueue_swiglu_quant32(stream, g, u, n_slots, act, fault)?
                        }
                        _ => {
                            g32.enqueue_swiglu_act_quant32(stream, g, u, rule, n_slots, act, fault)?
                        }
                    }
                }
                g32.enqueue_gemm32(
                    stream,
                    Gemm32Args {
                        w,
                        rows_per_expert: self.hidden,
                        act,
                        route,
                        input: per_slot,
                        y,
                    },
                )?;
            }
        }
        if let Some(p) = protection {
            p.kernels
                .restore(gpu, y, &p.scales, &selected, self.hidden)?;
        }
        Ok(())
    }
}

/// One resident routed stack: its name, file type, device form and row width.
#[derive(Clone, Copy)]
struct LegStack<'a> {
    name: &'a str,
    ty: GgmlType,
    w: StackW<'a>,
    k: usize,
}

impl<'a> LegStack<'a> {
    /// The resident stack `name` of a type `runs` admits in its role,
    /// including plane-backed NVFP4 when admitted; `role` names a refusal.
    fn of(
        w: &'a Weights,
        name: &'a str,
        runs: fn(GgmlType) -> bool,
        role: &'static str,
    ) -> Result<LegStack<'a>, GpuError> {
        match w.get(name) {
            Some(DevWeight::KQuant { ty, w, k }) if runs(*ty) => Ok(LegStack {
                name,
                ty: *ty,
                w: StackW::Words(w),
                k: *k,
            }),
            Some(DevWeight::Q5_0 { w, k }) if runs(GgmlType::Q5_0) => Ok(LegStack {
                name,
                ty: GgmlType::Q5_0,
                w: StackW::Q5_0(w),
                k: *k,
            }),
            Some(DevWeight::Nvfp4Stack { k, .. }) if runs(GgmlType::NVFP4) => Ok(LegStack {
                name,
                ty: GgmlType::NVFP4,
                w: StackW::Nvfp4(w.nvfp4_stack(WHAT, name)?),
                k: *k,
            }),
            Some(DevWeight::Mxfp8 { qs, e, k }) if runs(GgmlType::MXFP8) => Ok(LegStack {
                name,
                ty: GgmlType::MXFP8,
                w: StackW::Mxfp8(Mxfp8Stack { qs, e }),
                k: *k,
            }),
            _ => Err(GpuError::Tensor {
                what: WHAT,
                name: name.to_owned(),
                need: role,
            }),
        }
    }

    /// Rows the stack holds, every expert's.
    fn rows(&self) -> usize {
        self.w.rows()
    }

    /// The stack in the form `w` of its type and row width: a ring window's
    /// ([`with_ring`]).
    fn with_w<'b>(&self, w: StackW<'b>) -> LegStack<'b>
    where
        'a: 'b,
    {
        LegStack {
            name: self.name,
            ty: self.ty,
            w,
            k: self.k,
        }
    }

    /// The stack's words, for an entry over the file's blocks.
    fn words(&self) -> Result<&'a DeviceTensor<u32>, GpuError> {
        match self.w {
            StackW::Words(w) => Ok(w),
            StackW::Nvfp4(_) | StackW::Q5_0(_) | StackW::Mxfp8(_) => Err(self.unrun()),
        }
    }

    /// The stack's `pack_q5_0` words, for the Q5_0 entry.
    fn q5_0(&self) -> Result<&'a DeviceTensor<u32>, GpuError> {
        match self.w {
            StackW::Q5_0(w) => Ok(w),
            StackW::Words(_) | StackW::Nvfp4(_) | StackW::Mxfp8(_) => Err(self.unrun()),
        }
    }

    /// The stack's planes and scales, for an NVFP4 entry.
    fn planes(&self) -> Result<Nvfp4Stack<'a>, GpuError> {
        match self.w {
            StackW::Nvfp4(s) => Ok(s),
            StackW::Words(_) | StackW::Q5_0(_) | StackW::Mxfp8(_) => Err(self.unrun()),
        }
    }

    /// The stack's two planes, for an MXFP8 entry.
    fn mxfp8(&self) -> Result<Mxfp8Stack<'a>, GpuError> {
        match self.w {
            StackW::Mxfp8(s) => Ok(s),
            StackW::Words(_) | StackW::Q5_0(_) | StackW::Nvfp4(_) => Err(self.unrun()),
        }
    }

    /// The stack's type has an entry in the table that this leg has no arm
    /// for.
    fn unrun(&self) -> GpuError {
        GpuError::Tensor {
            what: WHAT,
            name: self.name.to_owned(),
            need: "a type whose gate·up and down entries the card leg launches",
        }
    }
}

/// What a refusal of a gate or up stack the common card leg does not run says.
const GATE_UP: &str =
    "a resident routed gate or up stack of a type the card leg runs (`kernels::card_gate_up_runs`)";

/// The selected program admits the same resident stack roles on card and tier.
pub(crate) const STACK_ROLES: (&str, &str) = (
    "a resident routed gate or up stack the selected program's gate·up arm runs",
    "a resident routed down stack the selected program's down arm runs",
);

/// A layer's three resident routed stacks, the gate and up of one type or of a pair the arms run
/// together ([`LegArms`]' `mixed`).
#[derive(Clone, Copy)]
pub struct LegStacks<'a> {
    gate: LegStack<'a>,
    up: LegStack<'a>,
    down: LegStack<'a>,
}

impl<'a> LegStacks<'a> {
    /// The stacks named `[gate, up, down]` in `w`, each a resident
    /// `DevWeight::KQuant` or an NVFP4 stack in its planes: the gate and up of
    /// one type [`kernels::card_gate_up_runs`] or [`kernels::card_planes_runs`]
    /// admits, the down of a type [`kernels::card_down_runs`] or
    /// [`kernels::card_planes_runs`] admits (not necessarily the same one).
    /// Allocation-free on success.
    pub fn of(w: &'a Weights, names: [&'a str; 3]) -> Result<LegStacks<'a>, GpuError> {
        const DOWN: &str =
            "a resident routed down stack of a type the card leg runs (`kernels::card_down_runs`)";
        LegStacks::of_arms(
            w,
            names,
            LegArms {
                gate_up: accepts::planes_leg_gate_up,
                down: accepts::planes_leg_down,
                mixed: accepts::one_type,
            },
            (GATE_UP, DOWN),
        )
    }

    /// [`LegStacks::of`] for a body that loads every tensor in the format
    /// [`gguf::card::CardFormat::of`] names (`Weights::load`), whose downs may
    /// also be Q5_0 in the `pack_q5_0` layout ([`accepts::resident_down_runs`]).
    /// Allocation-free on success.
    pub fn of_resident(w: &'a Weights, names: [&'a str; 3]) -> Result<LegStacks<'a>, GpuError> {
        const DOWN: &str = "a resident routed down stack of a type a whole-file body's card leg \
                            runs (`kernels::card_down_runs` or Q5_0)";
        LegStacks::of_arms(
            w,
            names,
            LegArms {
                gate_up: accepts::planes_leg_gate_up,
                down: |ty| accepts::resident_down_runs(ty) || kernels::card_planes_runs(ty),
                mixed: accepts::one_type,
            },
            (GATE_UP, DOWN),
        )
    }

    /// [`LegStacks::of`] for a program whose card leg runs the types `arms`
    /// name ([`accepts::leg_arms`]): the one constructor behind the others,
    /// each a program's arms over the launches [`CardLeg`] has arms for. A
    /// stack of a type no arm of `arms` admits is refused by name (`roles`:
    /// the gate or up refusal's words, then the down's). Allocation-free on
    /// success.
    pub fn of_arms(
        w: &'a Weights,
        names: [&'a str; 3],
        arms: LegArms,
        roles: (&'static str, &'static str),
    ) -> Result<LegStacks<'a>, GpuError> {
        let [gate, up, down] = names;
        let (gate, up, down) = (
            LegStack::of(w, gate, arms.gate_up, roles.0)?,
            LegStack::of(w, up, arms.gate_up, roles.0)?,
            LegStack::of(w, down, arms.down, roles.1)?,
        );
        if up.ty != gate.ty && !(arms.mixed)(gate.ty, up.ty) {
            return Err(GpuError::Tensor {
                what: WHAT,
                name: up.name.to_owned(),
                need: "the gate stack's type, or one the selected program's leg runs beside it",
            });
        }
        Ok(LegStacks { gate, up, down })
    }

    /// The gate's type, which is the up's unless [`Self::mixed`].
    #[must_use]
    pub fn gate_up_ty(&self) -> GgmlType {
        self.gate.ty
    }

    /// The gate's, the up's and the down's types.
    #[must_use]
    pub fn types(&self) -> [GgmlType; 3] {
        [self.gate.ty, self.up.ty, self.down.ty]
    }

    /// Whether the gate and the up are of two types, which only the arms of
    /// [`CardLeg::load_pairs`] launch.
    #[must_use]
    pub fn mixed(&self) -> bool {
        self.gate.ty != self.up.ty
    }

    /// The down's type.
    #[must_use]
    pub fn down_ty(&self) -> GgmlType {
        self.down.ty
    }

    /// The activation form the down is read over at its row width
    /// ([`kernels::down_act`]); `None` for a down type the table names no
    /// entry for.
    #[must_use]
    pub fn down_act(&self) -> Option<DownAct> {
        kernels::down(self.down.ty).map(|_| kernels::down_act(self.down.ty, self.down.k as u64))
    }

    /// The gate's, up's and down's words, for kernels over the file's blocks
    /// (the grouped tiles); a stack in another layout is refused by name.
    pub fn words(&self) -> Result<[&'a DeviceTensor<u32>; 3], GpuError> {
        Ok([self.gate.words()?, self.up.words()?, self.down.words()?])
    }

    /// The three stacks as a prompt walk's route GEMMs read them
    /// ([`StackW::route`]): each stack's own type through the kernel table's
    /// GEMM entry, as one [`RouteBlock`] of `ff` rows a gate and up expert
    /// and `hidden` a down expert. A stack no route GEMM reads is refused by
    /// name.
    pub fn block(&self, ff: usize, hidden: usize) -> Result<RouteBlock<'a>, GpuError> {
        let one = |st: &LegStack<'a>| {
            st.w.route(st.ty).ok_or_else(|| GpuError::Tensor {
                what: WHAT,
                name: st.name.to_owned(),
                need: "a type some route GEMM reads (`kernels::gemm`)",
            })
        };
        Ok(RouteBlock {
            gate: one(&self.gate)?,
            up: one(&self.up)?,
            down: one(&self.down)?,
            ff,
            hidden,
        })
    }

    /// The stacks hold `n_card` experts of `shape` each: the gate's and up's
    /// `ff` rows of `n` values, the down's `n` rows of `ff`.
    pub fn check(&self, n_card: usize, shape: LegShape) -> Result<(), GpuError> {
        let LegShape { n, ff, .. } = shape;
        for (st, rows, k) in [(&self.gate, ff, n), (&self.up, ff, n), (&self.down, n, ff)] {
            if st.rows() != n_card * rows || st.k != k {
                return Err(GpuError::Tensor {
                    what: WHAT,
                    name: st.name.to_owned(),
                    need: "the rows of the layer's card experts, of the shape's width",
                });
            }
        }
        Ok(())
    }
}

/// `f` over a layer's three stacks on a half of the expert stream's ring `r`
/// as the route GEMMs read them ([`LegStacks::block`], `ff` rows a gate and
/// up expert, `hidden` a down expert), in the forms of the layer's card
/// stacks `card` (`n_card` experts each, which give each expert's rows and
/// each plane's row width): the half holds `r.half_slots` experts from each
/// part's first slot ([`RingLayer::parts`]), a stack of words one part a
/// matrix, an NVFP4 stack three (its codes, its block scales and its tensor
/// scale). The one ring pass's view of the half for every family, whatever
/// the card stacks' form; the windows are given back after `f`. Refused by
/// name: a half whose parts are not the card stacks' form, a Q5_0 stack (no
/// ring holds one), card stacks whose rows are not whole experts, and a stack
/// no route GEMM reads.
pub(crate) fn with_ring<T>(
    card: &LegStacks<'_>,
    n_card: usize,
    r: &RingLayer,
    ctx: &Arc<CudaContext>,
    (ff, hidden): (usize, usize),
    f: impl FnOnce(&RouteBlock<'_>) -> Result<T, GpuError>,
) -> Result<T, GpuError> {
    let whole = |rows: usize| n_card > 0 && rows.is_multiple_of(n_card);
    let stacks = [&card.gate, &card.up, &card.down];
    if let Some(st) = stacks.iter().find(|st| !whole(st.rows())) {
        return Err(GpuError::Tensor {
            what: WHAT,
            name: st.name.to_owned(),
            need: "whole experts of the layer's card count, beside the expert stream's ring",
        });
    }
    let half = r.half_slots;
    let rows = |t: &DeviceTensor<u32>| half * (t.rows() / n_card);
    match (r.planes, card.gate.w, card.up.w, card.down.w) {
        (1, StackW::Words(g), StackW::Words(u), StackW::Words(d)) => {
            // SAFETY: the half holds `half_slots` experts in each part from
            // the part's first slot at the layer's part bytes a slot, an
            // expert's rows of the card stack's row width
            // (`XStream::ring_layer`, the source's part bytes); the ring stays
            // allocated while the stream lives, past `f`'s launches, and the
            // windows are given back below.
            let ws = unsafe {
                [
                    DeviceTensor::<u32>::window(r.parts[0], rows(g), g.cols(), ctx),
                    DeviceTensor::<u32>::window(r.parts[1], rows(u), u.cols(), ctx),
                    DeviceTensor::<u32>::window(r.parts[2], rows(d), d.cols(), ctx),
                ]
            };
            let half = LegStacks {
                gate: card.gate.with_w(StackW::Words(&ws[0])),
                up: card.up.with_w(StackW::Words(&ws[1])),
                down: card.down.with_w(StackW::Words(&ws[2])),
            };
            let ran = half.block(ff, hidden).and_then(|blk| f(&blk));
            for w in ws {
                DeviceTensor::release(w);
            }
            ran
        }
        (3, StackW::Nvfp4(g), StackW::Nvfp4(u), StackW::Nvfp4(d)) => {
            // SAFETY: as the words' arm, each matrix in three parts: its codes
            // and its block scales of the card planes' row widths, and one
            // f32 tensor scale a slot.
            let (qs, scales) = unsafe {
                (
                    [
                        DeviceTensor::<u32>::window(r.parts[0], rows(g.qs), g.qs.cols(), ctx),
                        DeviceTensor::<u32>::window(r.parts[1], rows(g.e), g.e.cols(), ctx),
                        DeviceTensor::<u32>::window(r.parts[3], rows(u.qs), u.qs.cols(), ctx),
                        DeviceTensor::<u32>::window(r.parts[4], rows(u.e), u.e.cols(), ctx),
                        DeviceTensor::<u32>::window(r.parts[6], rows(d.qs), d.qs.cols(), ctx),
                        DeviceTensor::<u32>::window(r.parts[7], rows(d.e), d.e.cols(), ctx),
                    ],
                    [
                        DeviceTensor::<f32>::window(r.parts[2], half, 1, ctx),
                        DeviceTensor::<f32>::window(r.parts[5], half, 1, ctx),
                        DeviceTensor::<f32>::window(r.parts[8], half, 1, ctx),
                    ],
                )
            };
            let planes = |i: usize| {
                StackW::Nvfp4(Nvfp4Stack {
                    qs: &qs[2 * i],
                    e: &qs[2 * i + 1],
                    scales: &scales[i],
                })
            };
            let half = LegStacks {
                gate: card.gate.with_w(planes(0)),
                up: card.up.with_w(planes(1)),
                down: card.down.with_w(planes(2)),
            };
            let ran = half.block(ff, hidden).and_then(|blk| f(&blk));
            for w in qs {
                DeviceTensor::release(w);
            }
            for s in scales {
                DeviceTensor::release(s);
            }
            ran
        }
        _ => Err(GpuError::shape(
            WHAT,
            format!(
                "the expert stream's ring of {} parts a matrix beside card stacks of {} and {}: \
                 a ring holds a stack of words in one part a matrix and an NVFP4 stack in three",
                r.planes, card.gate.ty, card.down.ty
            ),
        )),
    }
}

/// What [`CardLeg::enqueue`] reads: layer `layer`'s `stacks`, `m` tokens'
/// normed rows `normed`, the slots' places `sel` (`m · slots_per_col` ids; an
/// id below `n_card` is a card expert, the rest are left alone) and the
/// activation rule.
pub struct LegRun<'a> {
    pub layer: usize,
    pub stacks: &'a LegStacks<'a>,
    pub normed: &'a DeviceBuffer<f32>,
    pub m: usize,
    pub sel: &'a DeviceBuffer<u32>,
    pub n_card: usize,
    pub rule: Act,
}

impl LegRun<'_> {
    /// The run's fields but its normed rows.
    fn common(&self) -> Common<'_> {
        Common {
            layer: self.layer,
            stacks: self.stacks,
            m: self.m,
            sel: self.sel,
            n_card: self.n_card,
            rule: self.rule,
        }
    }
}

/// What [`CardLeg::enqueue_rows_quantized`] reads: [`LegRun`]'s, the `m`
/// tokens' normed rows being the first `m` columns of `act`, already in q8_1.
pub struct QuantRun<'a> {
    pub layer: usize,
    pub stacks: &'a LegStacks<'a>,
    pub act: &'a Q8Act,
    pub m: usize,
    pub sel: &'a DeviceBuffer<u32>,
    pub n_card: usize,
    pub rule: Act,
}

impl QuantRun<'_> {
    fn common(&self) -> Common<'_> {
        Common {
            layer: self.layer,
            stacks: self.stacks,
            m: self.m,
            sel: self.sel,
            n_card: self.n_card,
            rule: self.rule,
        }
    }
}

/// What [`CardLeg::enqueue_rows_held`] reads: [`LegRun`]'s but the normed
/// rows, whose q8_1 columns [`CardLeg::enqueue_quantize`] left in the buffers.
pub struct HeldRun<'a> {
    pub layer: usize,
    pub stacks: &'a LegStacks<'a>,
    pub m: usize,
    pub sel: &'a DeviceBuffer<u32>,
    pub n_card: usize,
    pub rule: Act,
}

impl HeldRun<'_> {
    fn common(&self) -> Common<'_> {
        Common {
            layer: self.layer,
            stacks: self.stacks,
            m: self.m,
            sel: self.sel,
            n_card: self.n_card,
            rule: self.rule,
        }
    }
}

/// A run's fields besides where its normed rows come from.
struct Common<'a> {
    layer: usize,
    stacks: &'a LegStacks<'a>,
    m: usize,
    sel: &'a DeviceBuffer<u32>,
    n_card: usize,
    rule: Act,
}

/// Where a run's q8_1 normed rows come from: quantized from f32 rows in the
/// run's first launch, or already in q8_1.
enum Source<'a> {
    Normed(&'a DeviceBuffer<f32>),
    Quantized(&'a Q8Act),
    /// In the buffers' own columns ([`CardLeg::enqueue_quantize`]).
    Held,
}

/// How far [`CardLeg::launch`] runs.
enum Until<'a> {
    /// The down's rows, into the buffer.
    Down(&'a mut DeviceBuffer<f32>),
    /// The q8_1 columns of the gate·up's rows.
    Columns,
}

/// The card slots' sum a run ends with ([`CardLeg::enqueue`]): `w` the
/// slots' routing weights, `slots_per_col` a token and token-major, and `acc`
/// the sum, `m` rows of `n` values. A token's slots are summed in slot order
/// over the slots whose place is below `n_card`; `slots_per_col` is a count
/// the sum has an entry for ([`CardSlots::of`]), any other is refused by name
/// (the card sum's one refusal of a count) before the run launches anything.
pub struct LegSum<'a> {
    pub w: &'a DeviceBuffer<f32>,
    pub acc: &'a mut DeviceBuffer<f32>,
}

/// The modules the leg's launches run on.
pub struct CardLeg {
    quant: QuantSelKernels,
    q3k: Q3kSelKernels,
    q6k: Q6kSelKernels,
    mxfp4: Mxfp4SelKernels,
    nvfp4: Nvfp4SelKernels,
    mxfp8: Mxfp8SelKernels,
    q51: Q51SelKernels,
    q80: Q80SelKernels,
    down_join: DownJoinKernels,
    /// The gate·ups into q8_1 of [`CardLeg::quantizes`]; none on an integrated device.
    gate_up_q8: Option<RawGateUpQ8Kernels>,
    slots: CardSlotKernels,
    /// The gate·ups over two types, on a leg [`CardLeg::load_pairs`] loaded.
    pairs: Option<GateUpPairKernels>,
    /// Whether a run of several tokens reads a repeated expert once for the
    /// types of `crate::kquant::cols` ([`crate::reads_once`]).
    read_once: bool,
}

/// The buffers of a [`LegBufs`] a run writes besides its down rows.
struct Scratch<'a> {
    shape: LegShape,
    act_x: &'a mut Q8Act,
    h: &'a mut DeviceBuffer<f32>,
    act_h: &'a mut ActForms,
    protection: &'a mut Option<Protection>,
}

impl CardLeg {
    /// The modules on `gpu`. Load-time only.
    pub fn load(gpu: &Gpu) -> Result<CardLeg, GpuError> {
        let (ctx, word) = (gpu.context(), gpu.fault_word());
        Ok(CardLeg {
            quant: QuantSelKernels::load(ctx, word)?,
            q3k: Q3kSelKernels::load(ctx)?,
            q6k: Q6kSelKernels::load(ctx, word)?,
            mxfp4: Mxfp4SelKernels::load(ctx, word)?,
            nvfp4: Nvfp4SelKernels::load(ctx, word)?,
            mxfp8: Mxfp8SelKernels::load(ctx, word)?,
            q51: Q51SelKernels::load(ctx, word)?,
            q80: Q80SelKernels::load(ctx, word)?,
            down_join: DownJoinKernels::load(ctx)?,
            gate_up_q8: (!gpu.row_prefetch())
                .then(|| RawGateUpQ8Kernels::load(ctx))
                .transpose()?,
            slots: CardSlotKernels::load(ctx)?,
            pairs: None,
            read_once: crate::reads_once(ctx)?,
        })
    }

    /// [`CardLeg::load`], with the gate·ups over two types where `mixed`: some
    /// layer the leg runs is [`LegStacks::mixed`]. Load-time only.
    pub fn load_pairs(gpu: &Gpu, mixed: bool) -> Result<CardLeg, GpuError> {
        let mut leg = CardLeg::load(gpu)?;
        if mixed {
            leg.pairs = Some(GateUpPairKernels::load(gpu.context(), gpu.fault_word())?);
        }
        Ok(leg)
    }

    /// The modules the 32-value-block `_sel`s run on, the q5 module `gpu`'s.
    fn sel32<'a>(&'a self, gpu: &'a Gpu) -> Sel32<'a> {
        Sel32 {
            q5: gpu.q5(),
            q51: &self.q51,
            q80: &self.q80,
            iq: &self.quant,
            nvfp4: &self.nvfp4,
            mxfp4: &self.mxfp4,
        }
    }

    /// Enqueue on `gpu`'s stream the four launches (module doc) of `run` into
    /// `bufs`, and with `sum` the card slots' sum after them; `run.m` outside
    /// `1..=bufs.shape().cap`, a down entry that reads the other activation
    /// form than `bufs` holds, or a sum over a slot count the sum has no entry
    /// for, is refused by name before the first launch. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue(
        &self,
        gpu: &Gpu,
        bufs: &mut LegBufs,
        run: &LegRun<'_>,
        sum: Option<LegSum<'_>>,
    ) -> Result<(), GpuError> {
        let LegBufs {
            shape,
            act_x,
            h,
            act_h,
            down,
            protection,
        } = bufs;
        let shape = *shape;
        if sum.is_some() {
            check_sum(shape)?;
        }
        let scratch = Scratch {
            shape,
            act_x,
            h,
            act_h,
            protection,
        };
        self.launch(
            gpu,
            scratch,
            Source::Normed(run.normed),
            &run.common(),
            Until::Down(down),
        )?;
        let Some(sum) = sum else {
            return Ok(());
        };
        enqueue_sum(
            &self.slots,
            gpu,
            shape,
            (down, run.sel),
            (run.layer, run.m, run.n_card),
            sum,
        )
    }

    /// [`CardLeg::enqueue`]'s four launches, the down rows written to `down`
    /// (`shape.n` values a slot, slot-major, at least `m · slots_per_col`
    /// slots) instead of `bufs`'s own: for a caller whose rows live in a
    /// buffer of its own, and which sums them itself. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_rows(
        &self,
        gpu: &Gpu,
        bufs: &mut LegBufs,
        run: &LegRun<'_>,
        down: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let LegBufs {
            shape,
            act_x,
            h,
            act_h,
            protection,
            ..
        } = bufs;
        let scratch = Scratch {
            shape: *shape,
            act_x,
            h,
            act_h,
            protection,
        };
        self.launch(
            gpu,
            scratch,
            Source::Normed(run.normed),
            &run.common(),
            Until::Down(down),
        )
    }

    /// [`CardLeg::enqueue_rows`] over normed rows already in q8_1: the
    /// launches of the module comment but the first (the quantize of the
    /// normed rows), reading `run.act` in its place. For a caller whose
    /// norm writes the q8_1 form itself (the fused norm's, or the staged
    /// codes of an expert tier's block), the bits those columns hold being
    /// what the quantize launch writes. `bufs` holds the gate·up's rows and
    /// the card slots' columns; its own normed-rows planes are not used.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_rows_quantized(
        &self,
        gpu: &Gpu,
        bufs: &mut LegBufs,
        run: &QuantRun<'_>,
        down: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let LegBufs {
            shape,
            act_x,
            h,
            act_h,
            protection,
            ..
        } = bufs;
        let scratch = Scratch {
            shape: *shape,
            act_x,
            h,
            act_h,
            protection,
        };
        self.launch(
            gpu,
            scratch,
            Source::Quantized(run.act),
            &run.common(),
            Until::Down(down),
        )
    }

    /// The first launch of [`CardLeg::enqueue_rows`] alone, on `stream`: the
    /// first `m` rows of `x` into `bufs`'s q8_1 columns. It reads no slot, so
    /// a caller runs it beside the router and orders `stream` before
    /// [`CardLeg::enqueue_rows_held`]. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_quantize(
        &self,
        gpu: &Gpu,
        stream: &CudaStream,
        bufs: &mut LegBufs,
        x: &DeviceBuffer<f32>,
        m: usize,
        layer: usize,
    ) -> Result<(), GpuError> {
        gpu.enqueue_quantize_q8_1_cols_on(stream, x, &mut bufs.act_x, m, layer)
    }

    /// [`CardLeg::enqueue_rows`] but its first launch, over the columns
    /// [`CardLeg::enqueue_quantize`] left in `bufs`. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_rows_held(
        &self,
        gpu: &Gpu,
        bufs: &mut LegBufs,
        run: &HeldRun<'_>,
        down: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let LegBufs {
            shape,
            act_x,
            h,
            act_h,
            protection,
            ..
        } = bufs;
        let scratch = Scratch {
            shape: *shape,
            act_x,
            h,
            act_h,
            protection,
        };
        self.launch(gpu, scratch, Source::Held, &run.common(), Until::Down(down))
    }

    /// The card slots' sum ([`LegSum`]) of the down rows the runs over `bufs`
    /// left, each run without a sum of its own: for a caller whose slots ran
    /// in more than one run over different stacks. `sel` places every slot
    /// those runs wrote below `n_card`; a token's slots are summed in slot
    /// order. `m` outside `1..=bufs.shape().cap` and a slot count the sum has
    /// no entry for are refused by name. Asynchronous, allocation-free,
    /// capturable.
    pub fn sum_rows(
        &self,
        gpu: &Gpu,
        bufs: &LegBufs,
        sel: &DeviceBuffer<u32>,
        (layer, m, n_card): (usize, usize, usize),
        sum: LegSum<'_>,
    ) -> Result<(), GpuError> {
        let shape = bufs.shape;
        if m == 0 || m > shape.cap {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!("a sum of {m} tokens in buffers of {}", shape.cap),
            });
        }
        check_sum(shape)?;
        enqueue_sum(
            &self.slots,
            gpu,
            shape,
            (&bufs.down, sel),
            (layer, m, n_card),
            sum,
        )
    }

    /// The format of the joined down ([`CardLeg::enqueue_down_join`]) of a leg
    /// over `bufs` and a down stack of `ty`, `None` where it has none: eight
    /// slots a token, rows of 512 values, a type an entry reads (Q5_K, Q6_K and
    /// the raw types of `raw_down_join.rs`), no loaded down-input policy
    /// ([`LegBufs::set_expert_input`]).
    #[must_use]
    pub fn joined(bufs: &LegBufs, ty: GgmlType) -> Option<DownJoinTy> {
        let s = bufs.shape;
        if s.slots_per_col != 8
            || s.ff != 512
            || !s.n.is_multiple_of(4)
            || bufs.protection.is_some()
        {
            return None;
        }
        match kernels::down(ty) {
            Some((DownEntry::Q5k, DownAct::Q8Act)) => Some(DownJoinTy::Q5k),
            Some((DownEntry::Q6k, DownAct::Q8Act)) => Some(DownJoinTy::Q6k),
            Some((_, DownAct::Q8Act)) => raw_type(ty).map(|_| DownJoinTy::Raw(ty)),
            _ => None,
        }
    }

    /// [`CardLeg::enqueue_rows_held`] up to the q8_1 columns of its gate·up's
    /// rows, for [`CardLeg::enqueue_down_join`]: one launch less. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_gate_up_held(
        &self,
        gpu: &Gpu,
        bufs: &mut LegBufs,
        run: &HeldRun<'_>,
    ) -> Result<(), GpuError> {
        let LegBufs {
            shape,
            act_x,
            h,
            act_h,
            protection,
            ..
        } = bufs;
        let scratch = Scratch {
            shape: *shape,
            act_x,
            h,
            act_h,
            protection,
        };
        self.launch(gpu, scratch, Source::Held, &run.common(), Until::Columns)
    }

    /// Whether the gate·up of a run over `bufs` with gate and up stacks of
    /// `gate_up` and a down stack of `down` can leave its rows in q8_1 itself
    /// ([`CardLeg::enqueue_gate_up_q8`]): a discrete device, a raw type with
    /// an entry, the entry's widths, and a down that is a raw type's joined one
    /// ([`CardLeg::joined`]), the one reader of the two planes it writes.
    #[must_use]
    pub fn quantizes(&self, bufs: &LegBufs, gate_up: GgmlType, down: GgmlType) -> bool {
        let s = bufs.shape;
        self.gate_up_q8.is_some()
            && RawGateUpQ8Kernels::reads(gate_up)
            && (s.n, s.ff) == (raw_gate_up_q8::K, raw_gate_up_q8::FF)
            && matches!(Self::joined(bufs, down), Some(DownJoinTy::Raw(_)))
    }

    /// [`CardLeg::enqueue_gate_up_held`] of a run whose `sel` holds
    /// `ids_pitch` ids a token, the slots' first, that are the stacks' experts:
    /// the gate·up and the quantizer in one launch, the same bits in the planes
    /// [`CardLeg::enqueue_down_join`] reads of a raw down. Refused by name where
    /// [`CardLeg::quantizes`] is false. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_gate_up_q8(
        &self,
        gpu: &Gpu,
        bufs: &mut LegBufs,
        run: &HeldRun<'_>,
        ids_pitch: usize,
    ) -> Result<(), GpuError> {
        let st = run.stacks;
        let (gate_up, down) = (st.gate.ty, st.down.ty);
        let kernels = match &self.gate_up_q8 {
            Some(k) if !st.mixed() && self.quantizes(bufs, gate_up, down) => k,
            _ => {
                return Err(GpuError::state(
                    WHAT,
                    "a gate·up into q8_1 of a leg without the form",
                ));
            }
        };
        if run.m == 0 || run.m > bufs.shape.cap {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!("a run of {} tokens in buffers of {}", run.m, bufs.shape.cap),
            });
        }
        let a = RawGateUpQ8 {
            ty: gate_up,
            wg: st.gate.words()?,
            wu: st.up.words()?,
            act: &bufs.act_x,
            ids: run.sel,
            ids_pitch,
            m: run.m,
            rule: run.rule,
        };
        let Some(ActH::Q8Act(act)) = bufs.act_h.of(DownAct::Q8Act) else {
            return Err(st.down.unrun());
        };
        kernels.enqueue(gpu.stream(), &a, gpu.layer_sink(run.layer)?, act)
    }

    /// The routed gate·up's format over gate and up stacks of `ty`, `None`
    /// where it has no entry.
    #[must_use]
    pub fn routed(ty: GgmlType) -> Option<RoutedTy> {
        match kernels::gate_up(ty) {
            Some(GateUpEntry::Q4k) => Some(RoutedTy::Q4k),
            Some(GateUpEntry::Q5k) => Some(RoutedTy::Q5k),
            _ => None,
        }
    }

    /// [`CardLeg::enqueue_gate_up_held`] of one row, to its q8_1 columns, whose
    /// gate·up routes the logits in `route` itself and leaves the token's ids,
    /// weights and probabilities there. The ids are the stacks' experts. Two
    /// launches. Asynchronous, allocation-free, capturable.
    pub fn enqueue_gate_up_routed(
        &self,
        gpu: &Gpu,
        bufs: &mut LegBufs,
        (stacks, layer, rule): (&LegStacks<'_>, usize, Act),
        (kernels, route): (&RoutedKernels, &mut RouterOut),
    ) -> Result<(), GpuError> {
        let (gate, up) = (&stacks.gate, &stacks.up);
        let Some(ty) = Self::routed(gate.ty) else {
            return Err(gate.unrun());
        };
        let LegShape {
            slots_per_col, ff, ..
        } = bufs.shape;
        let fault = gpu.layer_sink(layer)?;
        let a = RoutedGateUp {
            ty,
            wg: gate.words()?,
            wu: up.words()?,
            act: &bufs.act_x,
            logits: &route.logits,
            rows_per_expert: ff,
            rule,
        };
        let out = (&mut route.probs, &mut route.ids, &mut route.weights);
        kernels.enqueue_gate_up(gpu.stream(), &a, fault, &mut bufs.h, out)?;
        let q = QuantSel {
            x: &bufs.h,
            cols: 0..slots_per_col,
            sel: &route.ids,
            n_card: gate.words()?.rows() / ff,
        };
        match bufs.act_h.of(DownAct::Q8Act) {
            Some(ActH::Q8Act(act)) => {
                gpu.q4k_sel()
                    .enqueue_quantize_sel(gpu.stream(), &q, fault, act)
            }
            _ => Err(stacks.down.unrun()),
        }
    }

    /// The down of the run [`CardLeg::enqueue_gate_up_held`] left in `bufs`,
    /// summed over a token's slots and joined with the shared expert's output,
    /// into `y` ([`DownJoinKernels::enqueue`]). One launch.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_down_join(
        &self,
        gpu: &Gpu,
        bufs: &mut LegBufs,
        stacks: &LegStacks<'_>,
        join: &DownJoin<'_>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let st = &stacks.down;
        let Some(ty) = Self::joined(bufs, st.ty) else {
            return Err(st.unrun());
        };
        let Some(ActH::Q8Act(act)) = bufs.act_h.of(DownAct::Q8Act) else {
            return Err(st.unrun());
        };
        self.down_join
            .enqueue(gpu.stream(), (ty, st.words()?), act, join, y)
    }

    /// The four launches of `run` into `scratch` and `down`, the first one
    /// but for a `src` already in q8_1.
    fn launch(
        &self,
        gpu: &Gpu,
        scratch: Scratch<'_>,
        src: Source<'_>,
        run: &Common<'_>,
        until: Until<'_>,
    ) -> Result<(), GpuError> {
        let Scratch {
            shape:
                LegShape {
                    cap,
                    slots_per_col,
                    n,
                    ff,
                },
            act_x,
            h,
            act_h,
            protection,
        } = scratch;
        if run.m == 0 || run.m > cap {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!("a run of {} tokens in buffers of {cap}", run.m),
            });
        }
        let st = run.stacks;
        let Some(form) = st.down_act() else {
            return Err(st.down.unrun());
        };
        let mut act_h = act_h.of(form).ok_or_else(|| GpuError::Shape {
            what: WHAT,
            detail: format!(
                "the down stack {} of {} reads {form:?} columns, which the buffers do not hold",
                st.down.name, st.down.ty
            ),
        })?;
        let stream = gpu.stream();
        let fault = gpu.layer_sink(run.layer)?;
        let slots = run.m * slots_per_col;
        let act_x: &Q8Act = match src {
            Source::Normed(normed) => {
                gpu.enqueue_quantize_q8_1_cols(normed, act_x, run.m, run.layer)?;
                act_x
            }
            Source::Quantized(act) => act,
            Source::Held => act_x,
        };
        let words = || -> Result<GateUpAct<'_>, GpuError> {
            Ok(GateUpAct {
                wg: st.gate.words()?,
                wu: st.up.words()?,
                act: act_x,
                sel: run.sel,
                n_slots: slots,
                rows_per_expert: ff,
                slots_per_col,
                rule: run.rule,
            })
        };
        // A run of more than one token, whose slots can name one expert, reads
        // each distinct expert once (the `_cols` entries), the slot-local
        // launch's rows bit for bit.
        let shared = run.m > 1 && self.read_once;
        let raw = || -> Result<IqGateUp<'_>, GpuError> {
            let a = words()?;
            Ok(IqGateUp {
                ty: st.gate.ty,
                wg: a.wg,
                wu: a.wu,
                act: a.act,
                sel: a.sel,
                n_slots: a.n_slots,
                rows_per_expert: a.rows_per_expert,
                slots_per_col: a.slots_per_col,
                rule: a.rule,
            })
        };
        match kernels::gate_up(st.gate.ty) {
            _ if st.mixed() => {
                let Some(pairs) = &self.pairs else {
                    return Err(GpuError::state(
                        WHAT,
                        "a gate and an up of two types on a leg loaded without their entries",
                    ));
                };
                pairs.enqueue_gate_up(stream, (&raw()?, st.up.ty), fault, h)?;
            }
            Some(GateUpEntry::Q4k) if shared => {
                self.quant
                    .enqueue_gate_up_q4k_cols(stream, &words()?, fault, h)?
            }
            Some(GateUpEntry::Q4k) => {
                self.quant
                    .enqueue_gate_up_q4k(stream, &words()?, fault, h)?
            }
            Some(GateUpEntry::Q5k) if shared => {
                self.quant
                    .enqueue_gate_up_q5k_cols(stream, &words()?, fault, h)?
            }
            Some(GateUpEntry::Q5k) => {
                self.quant
                    .enqueue_gate_up_q5k(stream, &words()?, fault, h)?
            }
            Some(GateUpEntry::Q8_0) if run.m > 1 => {
                self.q80
                    .enqueue_gate_up_q8_0_cols(stream, &words()?, fault, h)?
            }
            Some(GateUpEntry::Q8_0) => {
                self.quant
                    .enqueue_gate_up_q8_0(stream, &words()?, fault, h)?
            }
            Some(GateUpEntry::Q6k) if shared => {
                self.q6k.enqueue_gate_up_cols(stream, &words()?, fault, h)?
            }
            Some(GateUpEntry::Q6k) => self.q6k.enqueue_gate_up(stream, &words()?, fault, h)?,
            Some(GateUpEntry::Q3k) => self.q3k.enqueue_gate_up(stream, &words()?, fault, h)?,
            Some(GateUpEntry::Mxfp4) if shared => {
                self.mxfp4
                    .enqueue_gate_up_cols(stream, &words()?, fault, h)?
            }
            Some(GateUpEntry::Mxfp4) => self.mxfp4.enqueue_gate_up(stream, &words()?, fault, h)?,
            Some(GateUpEntry::Nvfp4) => {
                let a = Nvfp4GateUp {
                    gate: st.gate.planes()?,
                    up: st.up.planes()?,
                    act: act_x,
                    sel: run.sel,
                    n_slots: slots,
                    rows_per_expert: ff,
                    slots_per_col,
                    rule: run.rule,
                };
                self.nvfp4.enqueue_gate_up(stream, &a, fault, h)?;
            }
            Some(GateUpEntry::Mxfp8) => {
                let a = Mxfp8GateUp {
                    gate: st.gate.mxfp8()?,
                    up: st.up.mxfp8()?,
                    act: act_x,
                    sel: run.sel,
                    n_slots: slots,
                    rows_per_expert: ff,
                    slots_per_col,
                    rule: run.rule,
                };
                self.mxfp8.enqueue_gate_up(stream, &a, fault, h)?;
            }
            Some(
                GateUpEntry::Iq2xxs
                | GateUpEntry::Iq2xs
                | GateUpEntry::Iq2s
                | GateUpEntry::Iq1s
                | GateUpEntry::Iq1m
                | GateUpEntry::Q1_0
                | GateUpEntry::Q2k
                | GateUpEntry::Q2_0
                | GateUpEntry::Iq3xxs
                | GateUpEntry::Iq3s
                | GateUpEntry::Iq4xs,
            ) => {
                self.quant.enqueue_gate_up(stream, &raw()?, fault, h)?;
            }
            _ => return Err(st.gate.unrun()),
        }
        let down = match until {
            Until::Down(down) => Some(down),
            _ if protection.is_some() => {
                return Err(GpuError::state(
                    WHAT,
                    "a joined down over an unprotected stack",
                ));
            }
            Until::Columns => None,
        };
        let selected = Slots {
            ids: run.sel,
            counts: run.sel,
            routed: false,
            n_card: run.n_card,
            len: slots,
        };
        if let (Some(p), Some(down)) = (&mut *protection, &down) {
            p.kernels.normalize(
                gpu,
                // Gate/up already activated h; None leaves the second operand unread.
                (h, &**down, &mut p.scales),
                &selected,
                ff,
                None,
                fault,
            )?;
        }
        let q = QuantSel {
            x: h,
            cols: 0..slots,
            sel: run.sel,
            n_card: run.n_card,
        };
        match &mut act_h {
            ActH::Q8Act(act) => gpu.q4k_sel().enqueue_quantize_sel(stream, &q, fault, act)?,
            ActH::Blocks32(act) => gpu.q5().enqueue_quantize_q8_sel(stream, &q, act, fault)?,
        }
        let Some(down) = down else {
            return Ok(());
        };
        let (sel, rows_per_expert) = (run.sel, n);
        match (kernels::down(st.down.ty), &act_h) {
            (Some((DownEntry::Q3k, DownAct::Q8Act)), ActH::Q8Act(act)) => {
                let d = SelDown {
                    w: st.down.words()?,
                    act,
                    sel,
                    n_slots: slots,
                    rows_per_expert,
                };
                self.q3k.enqueue_down(stream, &d, fault, down)?;
            }
            (Some((DownEntry::Q4k, DownAct::Q8Act)), ActH::Q8Act(act)) if shared => {
                let d = SelDown {
                    w: st.down.words()?,
                    act,
                    sel,
                    n_slots: slots,
                    rows_per_expert,
                };
                self.quant.enqueue_gemv_q4k_cols(stream, &d, fault, down)?;
            }
            (Some((DownEntry::Q4k, DownAct::Q8Act)), ActH::Q8Act(act)) => {
                gpu.q4k_sel().enqueue_gemv_q4k_sel(
                    stream,
                    st.down.words()?,
                    act,
                    sel,
                    slots,
                    rows_per_expert,
                    down,
                )?;
            }
            (Some((DownEntry::Q5k, DownAct::Q8Act)), ActH::Q8Act(act)) => {
                let d = SelDown {
                    w: st.down.words()?,
                    act,
                    sel,
                    n_slots: slots,
                    rows_per_expert,
                };
                if shared {
                    self.quant.enqueue_gemv_q5k_cols(stream, &d, fault, down)?;
                } else {
                    self.quant.enqueue_gemv_q5k_sel(stream, &d, fault, down)?;
                }
            }
            (Some((DownEntry::Q6k, DownAct::Q8Act)), ActH::Q8Act(act)) if shared => {
                self.q6k.enqueue_gemv_q6k_sel_cols(
                    stream,
                    st.down.words()?,
                    act,
                    sel,
                    slots,
                    rows_per_expert,
                    down,
                )?;
            }
            (Some((DownEntry::Q6k, DownAct::Q8Act)), ActH::Q8Act(act)) => {
                self.q6k.enqueue_gemv_q6k_sel(
                    stream,
                    st.down.words()?,
                    act,
                    sel,
                    slots,
                    rows_per_expert,
                    down,
                )?;
            }
            (Some((DownEntry::Mxfp4, DownAct::Q8Act)), ActH::Q8Act(act)) => {
                let d = SelDown {
                    w: st.down.words()?,
                    act,
                    sel,
                    n_slots: slots,
                    rows_per_expert,
                };
                if shared {
                    self.mxfp4.enqueue_down_cols(stream, &d, fault, down)?;
                } else {
                    self.mxfp4.enqueue_down(stream, &d, fault, down)?;
                }
            }
            (Some((DownEntry::Mxfp4, DownAct::Q8Act)), ActH::Blocks32(act)) if shared => {
                self.mxfp4.enqueue_down32_cols(
                    stream,
                    (st.down.words()?, act),
                    (sel, slots),
                    rows_per_expert,
                    fault,
                    down,
                )?;
            }
            (Some((DownEntry::Mxfp4, DownAct::Q8Act)), ActH::Blocks32(act)) => {
                self.mxfp4.enqueue_down32(
                    stream,
                    (st.down.words()?, act),
                    (sel, slots),
                    rows_per_expert,
                    fault,
                    down,
                )?;
            }
            (Some((DownEntry::Nvfp4, DownAct::Q8Blocks32)), ActH::Blocks32(act)) => {
                let d = Nvfp4Down {
                    w: st.down.planes()?,
                    act,
                    sel,
                    n_slots: slots,
                    rows_per_expert,
                    slots_per_col,
                };
                self.nvfp4.enqueue_sel32(stream, &d, fault, down)?;
            }
            (Some((DownEntry::Mxfp8, DownAct::Q8Blocks32)), ActH::Blocks32(act)) => {
                let d = Mxfp8Down {
                    w: st.down.mxfp8()?,
                    act,
                    sel,
                    n_slots: slots,
                    rows_per_expert,
                    slots_per_col,
                };
                self.mxfp8.enqueue_sel32(stream, &d, fault, down)?;
            }
            (Some((entry, DownAct::Q8Blocks32)), ActH::Blocks32(act)) => {
                let run = Sel32Run {
                    entry,
                    stack: &st.down,
                    act,
                    sel,
                    n_slots: slots,
                    rows_per_expert,
                    slots_per_col,
                };
                self.sel32(gpu).enqueue(stream, &run, fault, down)?;
            }
            (
                Some((
                    DownEntry::Iq2xs
                    | DownEntry::Iq2s
                    | DownEntry::Iq1s
                    | DownEntry::Iq1m
                    | DownEntry::Q1_0
                    | DownEntry::Iq3xxs
                    | DownEntry::Iq3s
                    | DownEntry::Iq4xs
                    | DownEntry::Q2k,
                    DownAct::Q8Act,
                )),
                ActH::Q8Act(act),
            ) => {
                let d = SelDown {
                    w: st.down.words()?,
                    act,
                    sel,
                    n_slots: slots,
                    rows_per_expert,
                };
                self.quant
                    .enqueue_gemv_sel(stream, st.down.ty, &d, fault, down)?;
            }
            (Some((DownEntry::Iq2xxs, DownAct::Q8Act)), ActH::Q8Act(act)) => {
                // The shared-table down reads a column a run of
                // `slots_per_col` slots; a down is one column a slot.
                let d = SelDown {
                    w: st.down.words()?,
                    act,
                    sel,
                    n_slots: slots,
                    rows_per_expert,
                };
                self.quant
                    .enqueue_gemv_sel_cols(stream, st.down.ty, &d, 1, fault, down)?;
            }
            _ => return Err(st.down.unrun()),
        }
        if let Some(p) = protection {
            p.kernels.restore(gpu, down, &p.scales, &selected, n)?;
        }
        Ok(())
    }
}

/// The sum a run ends with is over a slot count the sum has an entry for:
/// refused by name before the run launches anything.
fn check_sum(shape: LegShape) -> Result<(), GpuError> {
    match CardSlots::of(shape.slots_per_col) {
        Some(_) => Ok(()),
        None => Err(GpuError::Shape {
            what: WHAT,
            detail: format!("the card sum: {}", CardSlots::refusal(shape.slots_per_col)),
        }),
    }
}

/// The card slots' weighted sum of `down` (the run's rows, `m` tokens of
/// `shape.slots_per_col` slots) under the places `sel`, after the run's
/// launches: [`LegSum`] says what it reads and writes. `(layer, m, n_card)` are
/// the run's.
fn enqueue_sum(
    slots: &CardSlotKernels,
    gpu: &Gpu,
    shape: LegShape,
    (down, sel): (&DeviceBuffer<f32>, &DeviceBuffer<u32>),
    (layer, m, n_card): (usize, usize, usize),
    sum: LegSum<'_>,
) -> Result<(), GpuError> {
    let LegSum { w, acc } = sum;
    let a = CardAcc {
        down,
        w,
        sel,
        n: shape.n,
        m,
        n_card,
        n_used: shape.slots_per_col,
        w_pitch: shape.slots_per_col,
        fault: gpu.layer_sink(layer)?,
    };
    slots.enqueue_card_acc(gpu.stream(), &a, acc)
}

/// The modules a 32-value-block `_sel` runs on, borrowed from a leg.
struct Sel32<'a> {
    q5: &'a Q5Kernels,
    q51: &'a Q51SelKernels,
    q80: &'a Q80SelKernels,
    iq: &'a QuantSelKernels,
    nvfp4: &'a Nvfp4SelKernels,
    mxfp4: &'a Mxfp4SelKernels,
}

/// One 32-value-block `_sel` launch: slot `s` writes the `rows_per_expert`
/// rows of expert `sel[s]` of `stack` dotted with column `s` of `act`, to
/// `y[s · rows_per_expert ..]`. `entry` is the table's row for the stack's
/// type, [`kernels::down`]'s for a down and [`kernels::up`]'s for an up (one
/// entry: an up is a down-shaped `_sel`). `slots_per_col` is the slots of a
/// token, which the NVFP4 and Q8_0 entries read to serve a run of tokens
/// whose slots can name one expert.
#[derive(Clone, Copy)]
struct Sel32Run<'a> {
    entry: DownEntry,
    stack: &'a LegStack<'a>,
    act: &'a Q8Blocks32,
    sel: &'a DeviceBuffer<u32>,
    n_slots: usize,
    rows_per_expert: usize,
    slots_per_col: usize,
}

impl Sel32<'_> {
    /// Enqueue the launch of `run`; an entry the table names that has no arm
    /// here is refused by name.
    fn enqueue(
        &self,
        stream: &CudaStream,
        run: &Sel32Run<'_>,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let Sel32Run {
            entry,
            stack,
            act,
            sel,
            n_slots,
            rows_per_expert,
            slots_per_col,
        } = *run;
        match entry {
            DownEntry::Q5_0 => self.q5.enqueue_gemv_q5_0_sel_at(
                stream,
                (stack.q5_0()?, act),
                (sel, n_slots),
                rows_per_expert,
                fault,
                y,
            ),
            DownEntry::Q5_1 => {
                let d = Q51SelDown {
                    w: stack.words()?,
                    act,
                    sel,
                    n_slots,
                    rows_per_expert,
                };
                self.q51.enqueue_gemv_q5_1_sel(stream, &d, fault, y)
            }
            DownEntry::Q8_0 => {
                let d = Q80SelDown {
                    w: stack.words()?,
                    act,
                    sel,
                    n_slots,
                    rows_per_expert,
                };
                if n_slots > slots_per_col {
                    self.q80.enqueue_gemv_q8_0_sel32_cols(stream, &d, fault, y)
                } else {
                    self.q80.enqueue_gemv_q8_0_sel32(stream, &d, fault, y)
                }
            }
            DownEntry::Iq4nl => {
                let d = IqDown {
                    w: stack.words()?,
                    act,
                    sel,
                    n_slots,
                    rows_per_expert,
                };
                self.iq.enqueue_down(stream, &d, fault, y)
            }
            DownEntry::Q2_0 => {
                let d = Q20Down {
                    w: stack.words()?,
                    act,
                    sel,
                    n_slots,
                    rows_per_expert,
                };
                self.iq.enqueue_down_q2_0(stream, &d, fault, y)
            }
            DownEntry::Nvfp4 => {
                let d = Nvfp4Down {
                    w: stack.planes()?,
                    act,
                    sel,
                    n_slots,
                    rows_per_expert,
                    slots_per_col,
                };
                self.nvfp4.enqueue_sel32(stream, &d, fault, y)
            }
            DownEntry::Mxfp4 => self.mxfp4.enqueue_down32(
                stream,
                (stack.words()?, act),
                (sel, n_slots),
                rows_per_expert,
                fault,
                y,
            ),
            DownEntry::Iq1s | DownEntry::Iq2xxs => {
                let d = IqDown {
                    w: stack.words()?,
                    act,
                    sel,
                    n_slots,
                    rows_per_expert,
                };
                self.iq.enqueue_gemv_sel32(stream, stack.ty, &d, fault, y)
            }
            _ => Err(stack.unrun()),
        }
    }
}

/// A layer's two resident routed stacks of an expert with no gate: the up and
/// the down, each of a type [`kernels::relu2_leg_runs`] admits (not
/// necessarily the same one), or for a clamped run of two types with one
/// activation form ([`kernels::relu2_clamped_act`]), and that form.
pub struct Relu2Stacks<'a> {
    up: LegStack<'a>,
    down: LegStack<'a>,
    act: DownAct,
}

impl<'a> Relu2Stacks<'a> {
    /// The stacks named `[up, down]` in `w`, each a resident
    /// `DevWeight::KQuant` of a 32-value-block type the relu² form runs, of
    /// MXFP4 (the file's 17-byte blocks as the word stream) or of IQ1_S or
    /// IQ2_XXS (the file's super-blocks as the word stream), for Q5_0 a
    /// `DevWeight::Q5_0` in the packed layout its entry reads, or for NVFP4 a
    /// `DevWeight::Nvfp4Stack` in its planes ([`kernels::relu2_leg_runs`]).
    /// Allocation-free on success.
    pub fn of(w: &'a Weights, names: [&'a str; 2]) -> Result<Relu2Stacks<'a>, GpuError> {
        const UP: &str = "a resident routed up stack of a type the relu² card leg runs (`kernels::relu2_leg_runs`)";
        const DOWN: &str = "a resident routed down stack of a type the relu² card leg runs (`kernels::relu2_leg_runs`)";
        let [up, down] = names;
        Ok(Relu2Stacks {
            up: LegStack::of(w, up, kernels::relu2_leg_runs, UP)?,
            down: LegStack::of(w, down, kernels::relu2_leg_runs, DOWN)?,
            act: DownAct::Q8Blocks32,
        })
    }

    /// [`Relu2Stacks::of`] for the clamped run ([`Relu2Leg::enqueue_clamped`]), which also reads the
    /// i-quants in the file's blocks over the 128-value activation
    /// ([`kernels::relu2_q8act_runs`]): the form is the two types' one
    /// ([`kernels::relu2_clamped_act`]), and a layer with none is refused by name.
    /// Allocation-free on success.
    pub fn of_clamped(w: &'a Weights, names: [&'a str; 2]) -> Result<Relu2Stacks<'a>, GpuError> {
        const NEED: &str = "a resident routed stack of a type the clamped relu² card leg runs (`kernels::relu2_clamped_runs`)";
        const FORM: &str =
            "a down of an activation form its up reads (`kernels::relu2_clamped_act`)";
        let [up, down] = names.map(|n| LegStack::of(w, n, kernels::relu2_clamped_runs, NEED));
        let (up, down) = (up?, down?);
        let act = kernels::relu2_clamped_act(up.ty, down.ty).ok_or_else(|| GpuError::Tensor {
            what: WHAT,
            name: down.name.to_owned(),
            need: FORM,
        })?;
        Ok(Relu2Stacks { up, down, act })
    }

    /// The activation form a run of the stacks reads.
    #[must_use]
    pub fn act(&self) -> DownAct {
        self.act
    }

    /// The stacks hold `n_card` experts of `shape` each: the up's `ff` rows of
    /// `n` values, the down's `n` rows of `ff`.
    pub fn check(&self, n_card: usize, shape: LegShape) -> Result<(), GpuError> {
        let LegShape { n, ff, .. } = shape;
        for (st, rows, k) in [(&self.up, ff, n), (&self.down, n, ff)] {
            if st.rows() != n_card * rows || st.k != k {
                return Err(GpuError::Tensor {
                    what: WHAT,
                    name: st.name.to_owned(),
                    need: "the rows of the layer's card experts, of the shape's width",
                });
            }
        }
        Ok(())
    }

    /// Whether both stacks have a route-GEMM form over the run's activation, so
    /// [`Relu2Leg::enqueue_clamped_gemm`] runs them: MXFP4's file blocks over the 32-value one, a
    /// type of the grouped GEMM over the 128-value one.
    #[must_use]
    pub fn gemm_runs(&self) -> bool {
        match self.act {
            DownAct::Q8Blocks32 => {
                relu2_gemm_weight(&self.up).is_some() && relu2_gemm_weight(&self.down).is_some()
            }
            DownAct::Q8Act => [&self.up, &self.down]
                .iter()
                .all(|st| GemmWeight::from_ggml(st.ty).is_ok()),
        }
    }
}

/// One relu² run's buffers for up to `shape.cap` tokens: the normed row's
/// 32-value q8_1 form once a slot, the up's rows, the card slots' q8_1 columns
/// of `max(h, 0)²` and the down's rows, and for a leg whose experts norm their
/// outputs ([`Relu2Bufs::with_post`]) the normed rows beside them. `shape.n`
/// and `shape.ff` are multiples of 32.
pub struct Relu2Bufs {
    shape: LegShape,
    act_x: Q8Blocks32,
    h: DeviceBuffer<f32>,
    act_h: Q8Blocks32,
    down: DeviceBuffer<f32>,
    post: Option<DeviceBuffer<f32>>,
    /// The 128-value forms of the normed row a slot and of the slots' activated up rows, for the
    /// runs of [`DownAct::Q8Act`]'s stacks ([`Relu2Bufs::clamped`]).
    act128: Option<[Q8Act; 2]>,
}

impl Relu2Bufs {
    /// The buffers for runs of `shape`. Load-time or first-prompt only.
    pub fn new(stream: &CudaStream, shape: LegShape) -> Result<Relu2Bufs, GpuError> {
        let slots = shape.slots();
        Ok(Relu2Bufs {
            shape,
            act_x: Q8Blocks32::with_slots(stream, shape.n, slots)?,
            h: DeviceBuffer::zeroed(stream, slots * shape.ff)?,
            act_h: Q8Blocks32::with_slots(stream, shape.ff, slots)?,
            down: DeviceBuffer::zeroed(stream, slots * shape.n)?,
            post: None,
            act128: None,
        })
    }

    /// The buffers for clamped runs of `shape` over stacks of the activation forms `forms`
    /// ([`Relu2Stacks::act`]): the 32-value form for as many tokens as `shape` where a stack reads
    /// it, one token's where none does, and the 128-value form for runs of up to `rows` tokens of
    /// the `_sel` pair ([`Relu2Leg::GEMM_ROWS`] and more run through [`Relu2Gemm`]'s own). A run past
    /// its form's rows is refused by name. Load-time only.
    pub fn clamped(
        stream: &CudaStream,
        shape: LegShape,
        forms: DownForms,
        rows: usize,
    ) -> Result<Relu2Bufs, GpuError> {
        let slots = shape.slots();
        let held = if forms.holds(DownAct::Q8Blocks32) {
            slots
        } else {
            shape.slots_per_col
        };
        let cols = shape.slots_per_col * rows.min(shape.cap);
        let q8 = |k: usize| Q8Act::with_slots(stream, cols, k);
        Ok(Relu2Bufs {
            shape,
            act_x: Q8Blocks32::with_slots(stream, shape.n, held)?,
            h: DeviceBuffer::zeroed(stream, slots * shape.ff)?,
            act_h: Q8Blocks32::with_slots(stream, shape.ff, held)?,
            down: DeviceBuffer::zeroed(stream, slots * shape.n)?,
            post: None,
            act128: forms
                .holds(DownAct::Q8Act)
                .then(|| Ok::<_, GpuError>([q8(shape.n)?, q8(shape.ff)?]))
                .transpose()?,
        })
    }

    /// [`Relu2Bufs::new`] with the rows of the per-expert output norm
    /// ([`Relu2Post`]): `n` values a slot beside the down's, which a run with
    /// a norm writes and its sum reads. Load-time or first-prompt only.
    pub fn with_post(stream: &CudaStream, shape: LegShape) -> Result<Relu2Bufs, GpuError> {
        let mut bufs = Relu2Bufs::new(stream, shape)?;
        bufs.post = Some(DeviceBuffer::zeroed(stream, shape.slots() * shape.n)?);
        Ok(bufs)
    }

    /// The shape the buffers were made for.
    #[must_use]
    pub fn shape(&self) -> LegShape {
        self.shape
    }

    /// Device bytes of the buffers: [`relu2_leg_bytes`] of their shape, and
    /// [`relu2_post_bytes`] with the norm's rows, as allocated; those of
    /// [`Relu2Bufs::clamped`] by the forms they hold.
    #[must_use]
    pub fn bytes(&self) -> usize {
        let q8 = |a: &Q8Blocks32| a.q.num_bytes() + a.s8.num_bytes() + a.d8.num_bytes();
        q8(&self.act_x)
            + self.h.num_bytes()
            + q8(&self.act_h)
            + self.down.num_bytes()
            + self.post.as_ref().map_or(0, DeviceBuffer::num_bytes)
            + self
                .act128
                .iter()
                .flatten()
                .map(Q8Act::device_bytes)
                .sum::<usize>()
    }

    /// The up rows of the last run: `ff` values a slot, slot-major, the slots
    /// the run placed on the card (the rest are as an earlier run left them).
    #[must_use]
    pub fn up(&self) -> &DeviceBuffer<f32> {
        &self.h
    }

    /// The card slots' 32-value q8_1 columns of the normed row the last run's
    /// up read: each slot's column its token's row, as quantized.
    #[must_use]
    pub fn act_x(&self) -> &Q8Blocks32 {
        &self.act_x
    }

    /// Mutable access to [`Relu2Bufs::act_x`], so a fused norm+quantize launch
    /// can populate column 0 directly before [`Relu2Leg::enqueue_prequant`].
    pub(crate) fn act_x_mut(&mut self) -> &mut Q8Blocks32 {
        &mut self.act_x
    }

    /// The card slots' 32-value q8_1 columns of `max(h, 0)²` the last run's
    /// down read: the squared ReLU of [`Relu2Bufs::up`], as quantized.
    #[must_use]
    pub fn act_h(&self) -> &Q8Blocks32 {
        &self.act_h
    }

    /// The down rows of the last run: `n` values a slot, slot-major, the slots
    /// the run placed on the card (the rest are as an earlier run left them).
    #[must_use]
    pub fn down(&self) -> &DeviceBuffer<f32> {
        &self.down
    }

    /// The normed rows of the last run with a norm ([`Relu2Bufs::with_post`]):
    /// each card slot's down row normed and multiplied by its expert's gain
    /// row, laid as [`Relu2Bufs::down`]; `None` for buffers made without them.
    #[must_use]
    pub fn post(&self) -> Option<&DeviceBuffer<f32>> {
        self.post.as_ref()
    }
}

/// Device bytes a [`Relu2Bufs::with_post`] of `shape` allocates beside
/// [`relu2_leg_bytes`]: the normed rows, `n` values a slot.
#[must_use]
pub fn relu2_post_bytes(shape: LegShape) -> usize {
    size_of::<f32>() * shape.slots() * shape.n
}

/// The per-expert output norm a relu² run applies to its card slots' down
/// rows before their sum (Ergo's `ffn_post_exp_norm`): `gain` the gain rows
/// of the layer's `n_card` card experts in the stacks' order (row `p` the
/// expert at place `p`, `n` values each) and `eps` the norm's epsilon
/// ([`ExpertNormKernels`]).
#[derive(Clone, Copy)]
pub struct Relu2Post<'a> {
    pub gain: &'a DeviceBuffer<f32>,
    pub eps: f32,
}

/// Device bytes a [`Relu2Bufs::new`] of `shape` allocates, counted before it
/// does: the normed row's q8_1 form and the card slots' (`cap · slots_per_col`
/// columns of `n` and of `ff`), the up's rows and the down's rows.
#[must_use]
pub fn relu2_leg_bytes(shape: LegShape) -> usize {
    let slots = shape.slots();
    let f = size_of::<f32>();
    let b32 = |k: usize| {
        usize::try_from(kernels::q8_blocks32_bytes(slots as u64, k as u64))
            .expect("the 32-value activation's bytes fit a usize")
    };
    b32(shape.n) + f * slots * shape.ff + b32(shape.ff) + f * slots * shape.n
}

/// What [`Relu2Leg::enqueue`] reads: layer `layer`'s `stacks`, `m` tokens'
/// normed rows `normed`, and the slots' places `sel` (`m · slots_per_col` ids;
/// an id below `n_card` is a card expert, the rest are left alone).
pub struct Relu2Run<'a> {
    pub layer: usize,
    pub stacks: &'a Relu2Stacks<'a>,
    pub normed: &'a DeviceBuffer<f32>,
    pub m: usize,
    pub sel: &'a DeviceBuffer<u32>,
    pub n_card: usize,
}

/// The modules the relu² form's launches run on, beside the quantizers of
/// `Gpu::q5`.
pub struct Relu2Leg {
    q51: Q51SelKernels,
    q80: Q80SelKernels,
    iq: QuantSelKernels,
    nvfp4: Nvfp4SelKernels,
    mxfp4: Mxfp4SelKernels,
    norm: ExpertNormKernels,
    slots: CardSlotKernels,
    clamp: Relu2ClampKernels,
}

/// The activation a relu² run quantizes its card slots' up rows through, as
/// the input of the down `_sel`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum SqAct {
    /// `max(h, 0)²` (`Q5Kernels::enqueue_quantize_q8_sel_relu_sqr`).
    Relu2,
    /// `relu(s · tanh(h / s))²` at the scale `s`
    /// (`Relu2ClampKernels::enqueue_quantize_q8_sel_clamp_sqr`).
    Clamped(f32),
}

impl Relu2Leg {
    /// The modules on `gpu`. Load-time only.
    pub fn load(gpu: &Gpu) -> Result<Relu2Leg, GpuError> {
        let (ctx, word) = (gpu.context(), gpu.fault_word());
        Ok(Relu2Leg {
            q51: Q51SelKernels::load(ctx, word)?,
            q80: Q80SelKernels::load(ctx, word)?,
            iq: QuantSelKernels::load(ctx, word)?,
            nvfp4: Nvfp4SelKernels::load(ctx, word)?,
            mxfp4: Mxfp4SelKernels::load(ctx, word)?,
            norm: ExpertNormKernels::load(ctx)?,
            slots: CardSlotKernels::load(ctx)?,
            clamp: Relu2ClampKernels::load(ctx)?,
        })
    }

    /// The modules the 32-value `_sel`s run on, the q5 module `gpu`'s.
    fn sel32<'a>(&'a self, gpu: &'a Gpu) -> Sel32<'a> {
        Sel32 {
            q5: gpu.q5(),
            q51: &self.q51,
            q80: &self.q80,
            iq: &self.iq,
            nvfp4: &self.nvfp4,
            mxfp4: &self.mxfp4,
        }
    }

    /// Enqueue on `gpu`'s stream the four launches (module doc) of `run` into
    /// `bufs`, and with `sum` the card slots' sum after them; `run.m` outside
    /// `1..=bufs.shape().cap`, or a sum over a slot count the sum has no entry
    /// for, is refused by name before the first launch. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue(
        &self,
        gpu: &Gpu,
        bufs: &mut Relu2Bufs,
        run: &Relu2Run<'_>,
        sum: Option<LegSum<'_>>,
    ) -> Result<(), GpuError> {
        self.enqueue_post(gpu, bufs, run, None, sum)
    }

    /// [`Relu2Leg::enqueue`] when the caller already quantized column 0 of the
    /// one token's normed row into `prequant_x` (or into `bufs.act_x` when
    /// `None`) via `enqueue_quantize_q8_cols`: skips `q5_quantize_q8_rep` and
    /// runs `q5_0_gemv_sel_shared` when the up stack is Q5_0 at `m == 1`,
    /// falling back to [`Relu2Leg::enqueue`] otherwise.
    pub(crate) fn enqueue_prequant(
        &self,
        gpu: &Gpu,
        bufs: &mut Relu2Bufs,
        run: &Relu2Run<'_>,
        prequant_x: Option<&Q8Blocks32>,
    ) -> Result<(), GpuError> {
        if run.m != 1 || run.stacks.up.ty != GgmlType::Q5_0 {
            return self.enqueue(gpu, bufs, run, None);
        }
        let Relu2Bufs {
            shape,
            act_x,
            h,
            act_h,
            down,
            ..
        } = bufs;
        let LegShape {
            cap,
            slots_per_col,
            n,
            ff,
        } = *shape;
        if cap == 0 {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: "a run of 1 token in buffers of 0".to_owned(),
            });
        }
        let st = run.stacks;
        let down_entry = kernels::relu2_entry(st.down.ty).ok_or_else(|| st.down.unrun())?;
        let stream = gpu.stream();
        let fault = gpu.layer_sink(run.layer)?;
        let slots = slots_per_col;
        let sel32 = self.sel32(gpu);
        let x_q8 = prequant_x.unwrap_or(&*act_x);
        gpu.q5().enqueue_gemv_q5_0_sel_shared(
            stream,
            (st.up.q5_0()?, x_q8),
            (run.sel, slots, slots_per_col),
            ff,
            fault,
            h,
        )?;
        let q = QuantSel {
            x: h,
            cols: 0..slots,
            sel: run.sel,
            n_card: run.n_card,
        };
        gpu.q5()
            .enqueue_quantize_q8_sel_relu_sqr(stream, &q, act_h, fault)?;
        let dn = Sel32Run {
            entry: down_entry,
            stack: &st.down,
            act: act_h,
            sel: run.sel,
            n_slots: slots,
            rows_per_expert: n,
            slots_per_col,
        };
        sel32.enqueue(stream, &dn, fault, down)
    }

    /// [`Relu2Leg::enqueue`] with, under `post`, the per-expert output norm
    /// ([`Relu2Post`]) after the down: one launch more, each card slot's down
    /// row normed and multiplied by its expert's gain row into the buffers'
    /// normed rows ([`Relu2Bufs::post`]), which the sum then reads in place of
    /// the down rows. A norm into buffers made without its rows
    /// ([`Relu2Bufs::new`]) is refused by name before the first launch, as is
    /// a gain short of the card's `n_card` rows. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_post(
        &self,
        gpu: &Gpu,
        bufs: &mut Relu2Bufs,
        run: &Relu2Run<'_>,
        post: Option<Relu2Post<'_>>,
        sum: Option<LegSum<'_>>,
    ) -> Result<(), GpuError> {
        self.enqueue_act(gpu, bufs, run, SqAct::Relu2, post, sum)
    }

    /// [`Relu2Leg::enqueue`] with the clamped square `relu(s · tanh(h / s))²`
    /// in place of `max(h, 0)²` between the up and the down (the activation of
    /// Mistral 5's routed experts, `squared_relu_tanh_clamp_scale` = `scale`;
    /// [`crate::relu2_clamp`]): the same four launches, the third the clamped
    /// quantizer. A scale the quantizer is not compiled for
    /// ([`crate::relu2_clamp::CLAMP_SCALE`]) is refused by name before the
    /// first launch, as are [`Relu2Leg::enqueue`]'s refusals. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_clamped(
        &self,
        gpu: &Gpu,
        bufs: &mut Relu2Bufs,
        run: &Relu2Run<'_>,
        scale: f32,
        sum: Option<LegSum<'_>>,
    ) -> Result<(), GpuError> {
        if scale.to_bits() != CLAMP_SCALE.to_bits() {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "a clamped relu² run at scale {scale}: the quantizer is compiled for \
                     {CLAMP_SCALE} alone"
                ),
            });
        }
        self.enqueue_act(gpu, bufs, run, SqAct::Clamped(scale), None, sum)
    }

    /// The four launches (module doc) of `run` into `bufs` through the
    /// activation `act`, with the per-expert output norm under `post` and the
    /// card slots' sum under `sum`.
    fn enqueue_act(
        &self,
        gpu: &Gpu,
        bufs: &mut Relu2Bufs,
        run: &Relu2Run<'_>,
        act: SqAct,
        post: Option<Relu2Post<'_>>,
        sum: Option<LegSum<'_>>,
    ) -> Result<(), GpuError> {
        let Relu2Bufs {
            shape,
            act_x,
            h,
            act_h,
            down,
            post: post_rows,
            act128,
        } = bufs;
        let LegShape {
            cap,
            slots_per_col,
            n,
            ff,
        } = *shape;
        if run.m == 0 || run.m > cap {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!("a run of {} tokens in buffers of {cap}", run.m),
            });
        }
        if sum.is_some() {
            check_sum(*shape)?;
        }
        if let Some(p) = post {
            if post_rows.is_none() {
                return Err(GpuError::State {
                    what: WHAT,
                    missing: "the normed rows of a relu² run with a per-expert output norm \
                              (Relu2Bufs::with_post)",
                });
            }
            if run.n_card == 0 || p.gain.len() < n * run.n_card {
                return Err(GpuError::Shape {
                    what: WHAT,
                    detail: format!(
                        "a per-expert output norm of {} gain values for {} card experts of {n} \
                         values each: a card expert or more, and a gain row each",
                        p.gain.len(),
                        run.n_card
                    ),
                });
            }
        }
        let st = run.stacks;
        let stream = gpu.stream();
        let fault = gpu.layer_sink(run.layer)?;
        let slots = run.m * slots_per_col;
        match st.act {
            DownAct::Q8Blocks32 => {
                let entry = |stack: &LegStack<'_>| {
                    kernels::relu2_entry(stack.ty).ok_or_else(|| stack.unrun())
                };
                let (up_entry, down_entry) = (entry(&st.up)?, entry(&st.down)?);
                let sel32 = self.sel32(gpu);
                let q = QuantSel {
                    x: run.normed,
                    cols: 0..slots,
                    sel: run.sel,
                    n_card: run.n_card,
                };
                gpu.q5()
                    .enqueue_quantize_q8_rep(stream, &q, slots_per_col, act_x, fault)?;
                let up = Sel32Run {
                    entry: up_entry,
                    stack: &st.up,
                    act: act_x,
                    sel: run.sel,
                    n_slots: slots,
                    rows_per_expert: ff,
                    slots_per_col,
                };
                sel32.enqueue(stream, &up, fault, h)?;
                let q = QuantSel {
                    x: h,
                    cols: 0..slots,
                    sel: run.sel,
                    n_card: run.n_card,
                };
                match act {
                    SqAct::Relu2 => gpu
                        .q5()
                        .enqueue_quantize_q8_sel_relu_sqr(stream, &q, act_h, fault)?,
                    SqAct::Clamped(scale) => self
                        .clamp
                        .enqueue_quantize_q8_sel_clamp_sqr(stream, &q, scale, act_h, fault)?,
                }
                let dn = Sel32Run {
                    entry: down_entry,
                    stack: &st.down,
                    act: act_h,
                    sel: run.sel,
                    n_slots: slots,
                    rows_per_expert: n,
                    slots_per_col,
                };
                sel32.enqueue(stream, &dn, fault, down)?;
            }
            DownAct::Q8Act => {
                let (SqAct::Clamped(scale), Some([x, hq])) = (act, act128.as_mut()) else {
                    return Err(GpuError::State {
                        what: WHAT,
                        missing: "a clamped run over buffers of the 128-value activation \
                                  (Relu2Bufs::clamped)",
                    });
                };
                let q = QuantSel {
                    x: run.normed,
                    cols: 0..slots,
                    sel: run.sel,
                    n_card: run.n_card,
                };
                self.clamp.enqueue_quantize_rep(
                    stream,
                    &q,
                    slots_per_col,
                    (&mut *x).into(),
                    fault,
                )?;
                let sel_run = |stack: &LegStack<'_>, act, rows_per_expert, y: &mut _| {
                    let d = SelDown {
                        w: stack.words()?,
                        act,
                        sel: run.sel,
                        n_slots: slots,
                        rows_per_expert,
                    };
                    self.iq.enqueue_gemv_sel(stream, stack.ty, &d, fault, y)
                };
                sel_run(&st.up, x, ff, h)?;
                let q = QuantSel { x: h, ..q };
                self.clamp.enqueue_quantize_sel_clamp_sqr(
                    stream,
                    &q,
                    scale,
                    (&mut *hq).into(),
                    fault,
                )?;
                sel_run(&st.down, hq, n, down)?;
            }
        }
        let rows: &DeviceBuffer<f32> = match (post, post_rows.as_mut()) {
            (Some(p), Some(normed)) => {
                let a = ExpertNorm {
                    down,
                    sel: run.sel,
                    gain: p.gain,
                    eps: p.eps,
                    n,
                    n_slots: slots,
                    n_card: run.n_card,
                    fault,
                };
                self.norm.enqueue(stream, &a, normed)?;
                &*normed
            }
            _ => &*down,
        };
        let Some(sum) = sum else {
            return Ok(());
        };
        enqueue_sum(
            &self.slots,
            gpu,
            *shape,
            (rows, run.sel),
            (run.layer, run.m, run.n_card),
            sum,
        )
    }
}

/// The relu² form's route-GEMM buffers ([`Relu2Leg::enqueue_clamped_gemm`]) for runs of up to
/// `shape.cap` tokens over card stacks of the expert counts the set was made for: one route table
/// a distinct count ([`RouteSet`]) and the place map of each ([`place_map`]: a slot's place in the
/// stack as its id, the host mark past the stack), the slots' places as the route's ids, and in
/// each activation form of the stacks the tokens' normed rows and the slots' activated up rows.
/// The up's rows and the down's are the [`Relu2Bufs`]' own, so a reader of the leg's down rows reads
/// either form's.
pub struct Relu2Gemm {
    routes: RouteSet,
    maps: Vec<DeviceBuffer<u32>>,
    ids: DeviceBuffer<u32>,
    act32: Option<[GemmAct32; 2]>,
    act128: Option<[GemmAct; 2]>,
}

impl Relu2Gemm {
    /// The buffers for runs of `shape` over card stacks of the expert counts `counts` (one route
    /// table each distinct nonzero count) and the activation forms `forms`
    /// ([`Relu2Stacks::act`]). Refused by name: no nonzero count, a count past a route table's
    /// experts, a shape past its slots. Load-time only.
    pub fn new(
        stream: &CudaStream,
        shape: LegShape,
        counts: impl IntoIterator<Item = usize>,
        forms: DownForms,
    ) -> Result<Relu2Gemm, GpuError> {
        let slots = shape.slots();
        let routes = RouteSet::new(stream, slots, counts)?;
        let maps = routes
            .counts()
            .map(|n| Ok(DeviceBuffer::from_host(stream, &place_map(n)?)?))
            .collect::<Result<Vec<_>, GpuError>>()?;
        if maps.is_empty() {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: "a relu² route GEMM over no card stack: a count above 0".to_string(),
            });
        }
        let act32 = || {
            Ok::<_, GpuError>([
                GemmAct32::new(stream, shape.cap, shape.n)?,
                GemmAct32::new(stream, slots, shape.ff)?,
            ])
        };
        let act128 = || {
            Ok::<_, GpuError>([
                GemmAct::new(stream, shape.cap, shape.n)?,
                GemmAct::new(stream, slots, shape.ff)?,
            ])
        };
        Ok(Relu2Gemm {
            routes,
            maps,
            ids: DeviceBuffer::zeroed(stream, slots)?,
            act32: forms.holds(DownAct::Q8Blocks32).then(act32).transpose()?,
            act128: forms.holds(DownAct::Q8Act).then(act128).transpose()?,
        })
    }

    /// Device bytes of the buffers.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.routes.bytes()
            + self.maps.iter().map(DeviceBuffer::num_bytes).sum::<usize>()
            + self.ids.num_bytes()
            + self
                .act32
                .iter()
                .flatten()
                .map(GemmAct32::bytes)
                .sum::<usize>()
            + self
                .act128
                .iter()
                .flatten()
                .map(GemmAct::bytes)
                .sum::<usize>()
    }
}

/// The 32-value GEMM form of a relu² stack: MXFP4 as the file's 17-byte blocks
/// ([`Gemm32Weight::Mxfp4File`]), the one type whose clamped relu² form a gate holds to the `_sel`
/// pair (`hw_the_relu2_gemm_form_is_the_sel_form_within_its_sum_order`, `gate_mistral5_block`).
/// `None` for any other: the `_sel` pair runs it, or the grouped GEMM over the 128-value form.
fn relu2_gemm_weight<'a>(st: &LegStack<'a>) -> Option<Gemm32Weight<'a>> {
    match (st.ty, st.w) {
        (GgmlType::MXFP4, StackW::Words(w)) => Some(Gemm32Weight::Mxfp4File(w)),
        _ => None,
    }
}

impl Relu2Leg {
    /// The least tokens a caller runs the route-GEMM form at
    /// ([`Relu2Leg::enqueue_clamped_gemm`]); fewer run the `_sel` pair. The `_sel` pair reads a
    /// card expert's rows once a slot, the GEMM once a 64-slot tile, and the GEMM's two launches
    /// more pay back past a few tokens [derived: Mistral 5 Nano's pass at 32 tokens runs 320
    /// slots over ~150 distinct card experts a block, ~2.1 slots an expert, so the GEMM reads about
    /// half the expert bytes of the `_sel` pair, which measured 1.38 µs a slot at 256 rows]. A
    /// caller's threshold, not enforced.
    pub const GEMM_ROWS: usize = 32;

    /// [`Relu2Leg::enqueue_clamped`] as route GEMMs over the card's stacks (`g32`'s 32-value
    /// family, or `g128`'s grouped GEMM for stacks of the 128-value form, whose clamped quantizer
    /// is the `_sel` form's own): the slots' places as the route's ids and the table of the layer's
    /// card count
    /// through its place map (a host slot in no tile), the tokens' normed rows in the GEMM form,
    /// the up GEMM over each slot's token row into the buffers' up rows, the clamped square of
    /// the card slots' up rows into the down's form (a host slot's row neither read nor
    /// quantized), the down GEMM over each slot's own row into the buffers' down rows — six
    /// launches; a host slot's up and down rows are left as they were. The quantizers' rule is
    /// the `_sel` form's (`q5_quant_group`'s), each block's term the same f32 value (`d_w` a power
    /// of two); the sum order differs (the GEMM adds a row's blocks in increasing k, the `_sel`
    /// pair in lane partials and a butterfly), so an up row is that form's within the sum's
    /// rounding and a down row within that and the q8 steps it moves (the band
    /// `hw_the_relu2_gemm_form_is_the_sel_form_within_its_sum_order` holds). Refused by name
    /// before the first launch, beside
    /// [`Relu2Leg::enqueue_clamped`]'s scale: a stack with no route GEMM over its form, a form the
    /// buffers were not made for, a run of no token, more than the buffers hold or no card expert, a
    /// card count the buffers hold no table of.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_clamped_gemm(
        &self,
        (gpu, g32, g128): (&Gpu, &Gemm32Kernels, &GemmKernels),
        (bufs, gemm): (&mut Relu2Bufs, &mut Relu2Gemm),
        run: &Relu2Run<'_>,
        scale: f32,
    ) -> Result<(), GpuError> {
        const WHAT_G: &str = "Relu2Leg::enqueue_clamped_gemm";
        if scale.to_bits() != CLAMP_SCALE.to_bits() {
            return Err(GpuError::Shape {
                what: WHAT_G,
                detail: format!(
                    "a clamped relu² run at scale {scale}: the quantizer is compiled for \
                     {CLAMP_SCALE} alone"
                ),
            });
        }
        let LegShape {
            cap,
            slots_per_col,
            n,
            ff,
        } = bufs.shape;
        if run.m == 0 || run.m > cap || run.n_card == 0 {
            return Err(GpuError::Shape {
                what: WHAT_G,
                detail: format!(
                    "a run of {} tokens over {} card experts in buffers of {cap}: a token and a \
                     card expert or more",
                    run.m, run.n_card
                ),
            });
        }
        let unmade = || {
            GpuError::state(
                WHAT_G,
                "route-GEMM buffers of the stacks' activation form (Relu2Gemm::new's forms)",
            )
        };
        let st = run.stacks;
        // The weights the stacks' form reads, refused before the first launch.
        enum Weights<'a> {
            Blocks32([Gemm32Weight<'a>; 2]),
            Grouped([(GemmWeight, &'a DeviceTensor<u32>); 2]),
        }
        let weights = match st.act {
            DownAct::Q8Blocks32 => Weights::Blocks32([
                relu2_gemm_weight(&st.up).ok_or_else(|| st.up.unrun())?,
                relu2_gemm_weight(&st.down).ok_or_else(|| st.down.unrun())?,
            ]),
            DownAct::Q8Act => Weights::Grouped([
                (GemmWeight::from_ggml(st.up.ty)?, st.up.words()?),
                (GemmWeight::from_ggml(st.down.ty)?, st.down.words()?),
            ]),
        };
        let at = gemm.routes.at(WHAT_G, run.layer, run.n_card)?;
        let stream = gpu.stream();
        let fault = gpu.layer_sink(run.layer)?;
        let slots = run.m * slots_per_col;
        let Relu2Gemm {
            routes,
            maps,
            ids,
            act32,
            act128,
        } = gemm;
        if !match st.act {
            DownAct::Q8Blocks32 => act32.is_some(),
            DownAct::Q8Act => act128.is_some(),
        } {
            return Err(unmade());
        }
        g32.enqueue_place_ids(stream, run.sel, (slots, run.n_card), ids)?;
        let route = routes.of_mut(WHAT_G, run.layer, run.n_card)?;
        g32.enqueue_route_remap(stream, ids, &maps[at], slots, route, fault)?;
        let route = &*route;
        let shared = GemmInput::Shared {
            top_k: slots_per_col,
        };
        let [(tu, wu), (td, wd)] = match weights {
            Weights::Grouped(w) => w,
            Weights::Blocks32([wu, wd]) => {
                let [x, hq] = act32.as_mut().ok_or_else(unmade)?;
                g32.enqueue_quantize_gemm32(stream, run.normed, run.m, x, fault)?;
                g32.enqueue_gemm32(
                    stream,
                    Gemm32Args {
                        w: wu,
                        rows_per_expert: ff,
                        act: x,
                        route,
                        input: shared,
                        y: &mut bufs.h,
                    },
                )?;
                g32.enqueue_quantize_gemm32_relu2_clamp_sel(
                    stream,
                    (&bufs.h, slots),
                    (run.sel, run.n_card),
                    scale,
                    hq,
                    fault,
                )?;
                return g32.enqueue_gemm32(
                    stream,
                    Gemm32Args {
                        w: wd,
                        rows_per_expert: n,
                        act: hq,
                        route,
                        input: GemmInput::PerSlot,
                        y: &mut bufs.down,
                    },
                );
            }
        };
        let [x, hq] = act128.as_mut().ok_or_else(unmade)?;
        gpu.enqueue_quantize_gemm(run.normed, run.m, x, fault)?;
        g128.enqueue_gemm(
            stream,
            GemmArgs {
                ty: tu,
                w: wu,
                rows_per_expert: ff,
                act: x,
                route,
                input: shared,
                y: &mut bufs.h,
            },
        )?;
        let q = QuantSel {
            x: &bufs.h,
            cols: 0..slots,
            sel: run.sel,
            n_card: run.n_card,
        };
        self.clamp
            .enqueue_quantize_sel_clamp_sqr(stream, &q, scale, (&mut *hq).into(), fault)?;
        g128.enqueue_gemm(
            stream,
            GemmArgs {
                ty: td,
                w: wd,
                rows_per_expert: n,
                act: hq,
                route,
                input: GemmInput::PerSlot,
                y: &mut bufs.down,
            },
        )
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::hybrid::HOST;
    use crate::q4k_sel::QuantSel;
    use crate::q5::pack_q5_0;
    use crate::raw_down_join;
    use gguf::Split;
    use gguf::write::{Layout, TensorDecl, Writer};
    use model::placement::CardFormat;
    use runtime::words::stream_words;

    /// The normed width: the gate·up stacks' K (eight super-blocks).
    const N: usize = 2048;
    /// The routed width: a gate·up slot's rows and the down stack's K (four
    /// super-blocks).
    const FF: usize = 1024;
    /// Experts the stacks hold.
    const N_CARD: usize = 4;
    /// Slots a token carries.
    const SPC: usize = 8;
    /// Tokens the leg's buffers are sized for.
    const CAP: usize = 3;
    /// What a slot the run leaves alone still holds.
    const SENT: f32 = 1.0e30;
    /// Buffers of both down forms.
    const BOTH: DownForms = DownForms::of(DownAct::Q8Act).with(DownAct::Q8Blocks32);
    /// Three tokens' places: duplicates, every card expert, and slots the
    /// card does not serve.
    const SEL: [u32; CAP * SPC] = [
        0, 1, 2, 3, 0, 1, HOST, 2, 3, 3, 1, 0, HOST, 2, 1, 0, 2, HOST, 0, 1, 3, 2, 1, 0,
    ];
    /// The shape of the small tests' buffers.
    const SHAPE: LegShape = LegShape {
        cap: CAP,
        slots_per_col: SPC,
        n: N,
        ff: FF,
    };

    /// Next value of a xorshift64 stream.
    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Write the f16 `d` (`bits`) of one block of `ty`: IQ1_M has no `d` field, its f16 is spread
    /// over the top nibbles of the four scale halfwords that close the block; every other type
    /// opens its block with it.
    fn put_d(ty: GgmlType, block: &mut [u8], bits: u16) {
        if ty == GgmlType::IQ1_M {
            for j in 0..4 {
                let top = u8::try_from((bits >> (4 * j)) & 0xf).expect("a nibble");
                block[49 + 2 * j] = (block[49 + 2 * j] & 0x0f) | (top << 4);
            }
        } else {
            block[..2].copy_from_slice(&bits.to_le_bytes());
        }
    }

    /// `rows` rows of `k` values of `ty` in the file's block bytes: every
    /// byte random but each block's scales, which are finite and small, so no
    /// dot is NaN or infinite — the f16 `d` (and `dmin` of Q4_K and Q5_K, `m`
    /// of Q5_1; Q3_K's and Q6_K's last in the block, as Q2_K's pair), IQ1_M's, which [`put_d`] spreads over its scale
    /// halfwords, or MXFP4's E8M0 byte. Every other byte of these types is a valid code, so any
    /// draw is a valid block.
    pub(crate) fn stack_bytes(ty: GgmlType, rows: usize, k: usize, seed: u64) -> Vec<u8> {
        let block = usize::try_from(ty.type_size().expect("a block size")).expect("a size");
        let width = usize::try_from(ty.blck_size().expect("a block width")).expect("a width");
        let f16s = if matches!(
            ty,
            GgmlType::Q2_K | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q5_1
        ) {
            2
        } else {
            1
        };
        let mut state = seed;
        let mut out = vec![0u8; rows * (k / width) * block];
        for b in out.chunks_exact_mut(block) {
            for chunk in b.chunks_mut(8) {
                let v = next(&mut state).to_le_bytes();
                chunk.copy_from_slice(&v[..chunk.len()]);
            }
            if ty == GgmlType::MXFP4 {
                b[0] = 118 + u8::try_from(next(&mut state) % 4).expect("a byte");
                continue;
            }
            if ty == GgmlType::IQ1_M {
                let (exp, mant) = (5 + next(&mut state) % 4, next(&mut state) & 0x3ff);
                put_d(ty, b, u16::try_from(exp << 10 | mant).expect("an f16"));
                continue;
            }
            // Q2_K's, Q3_K's and Q6_K's scales close the block; every other type's open it.
            let at = if matches!(ty, GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::Q6_K) {
                block - 2 * f16s
            } else {
                0
            };
            for scale in b[at..at + 2 * f16s].chunks_mut(2) {
                let (exp, mant) = (5 + next(&mut state) % 4, next(&mut state) & 0x3ff);
                let half = u16::try_from(exp << 10 | mant).expect("an f16");
                scale.copy_from_slice(&half.to_le_bytes());
            }
        }
        out
    }

    /// The little-endian words of a byte stream of `rows` rows as the card
    /// holds it (`runtime::words::stream_words`: zero-padded to whole words a
    /// row).
    pub(crate) fn words_of(bytes: &[u8], rows: usize) -> Vec<u32> {
        let total = stream_words(bytes.len() as u64, rows as u64).expect("a stack of rows");
        let mut w = vec![0u32; usize::try_from(total).expect("a word count")];
        for (word, c) in w.iter_mut().zip(bytes.chunks(4)) {
            let mut b = [0u8; 4];
            b[..c.len()].copy_from_slice(c);
            *word = u32::from_le_bytes(b);
        }
        w
    }

    /// The loader keeps a tensor of `ty` as the file's rows.
    fn loads_as_file_rows(ty: GgmlType) -> bool {
        CardFormat::of(ty) == Some(CardFormat::KQuant)
    }

    /// The resident name of the `role` stack of `ty` that [`weights`] files:
    /// the file's own tensor for the types the loader keeps as the file's
    /// rows, a derived weight for the rest.
    fn stack_name(role: &str, ty: GgmlType) -> String {
        if loads_as_file_rows(ty) {
            format!("{role}_{ty}")
        } else {
            format!("derived.{role}_{ty}")
        }
    }

    /// The stacks `<role>_<ty>` of each type in `tys`, one for each role the
    /// leg runs the type in — gate and up `N_CARD · ff` rows of `n`, the down
    /// `N_CARD · n` rows of `ff` — resident in a [`Weights`] as
    /// `DevWeight::KQuant`, named by [`stack_name`]. The types the loader
    /// keeps as the file's rows (Q4_K, Q5_K) come through a file written for
    /// them, so `tys` holds one; the other types' rows are the same word
    /// stream, filed as derived weights (Q5_0's in the loader's packed
    /// layout, `DevWeight::Q5_0`).
    fn weights(gpu: &Gpu, shape: LegShape, tys: &[GgmlType]) -> Weights {
        weights_for(gpu, shape, tys, |role, ty| match role {
            "down" => kernels::card_down_runs(ty),
            _ => kernels::card_gate_up_runs(ty),
        })
    }

    /// The seed of the `role` stack of the `i`-th type a [`weights_for`] call
    /// files: [`stack_bytes`] of it is that stack's bytes.
    fn stack_seed(i: usize, role: &str) -> u64 {
        0x9e37_79b9_7f4a_7c15 ^ ((i as u64) << 8 | role.len() as u64)
    }

    /// [`weights`] with the roles each type is filed in chosen by `admits`
    /// (`"gate"`, `"up"` or `"down"`, and the type).
    fn weights_for(
        gpu: &Gpu,
        shape: LegShape,
        tys: &[GgmlType],
        admits: impl Fn(&str, GgmlType) -> bool,
    ) -> Weights {
        let LegShape { n, ff, .. } = shape;
        let mut decls = Vec::new();
        let mut data = Vec::new();
        let mut derived = Vec::new();
        for (i, &ty) in tys.iter().enumerate() {
            for (role, rows, k) in [
                ("gate", N_CARD * ff, n),
                ("up", N_CARD * ff, n),
                ("down", N_CARD * n, ff),
            ] {
                if !admits(role, ty) {
                    continue;
                }
                let bytes = stack_bytes(ty, rows, k, stack_seed(i, role));
                let name = stack_name(role, ty);
                if !loads_as_file_rows(ty) {
                    derived.push((name, ty, rows, k, bytes));
                    continue;
                }
                decls.push(TensorDecl {
                    name,
                    dims: vec![k as u64, rows as u64],
                    type_id: ty.as_u32(),
                    nbytes: bytes.len() as u64,
                });
                data.push(bytes);
            }
        }
        // One file per call: the tests run on parallel threads, and a second
        // File::create of a path the first test still maps is a SIGBUS.
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("bloomery-card-leg-{}-{call}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a temp dir");
        let path = dir.join("stacks.gguf");
        let layout = Layout::new(&[], decls.clone()).expect("a layout");
        let file = std::io::BufWriter::new(std::fs::File::create(&path).expect("the file"));
        let mut w = Writer::new(file, layout).expect("a writer");
        for (d, bytes) in decls.iter().zip(&data) {
            w.tensor(&d.name, bytes).expect("a tensor");
        }
        w.finish().expect("a finished file");
        let split = Split::open(&path).expect("the file opens");
        let mut weights = Weights::load_where(gpu.stream(), &split, |_| true).expect("resident");
        let _ = std::fs::remove_dir_all(&dir);
        for (name, ty, rows, k, bytes) in derived {
            // The loader's layout for the type: Q5_0 packed, else the file's words.
            let dev = if CardFormat::of(ty) == Some(CardFormat::Q5_0) {
                let packed = pack_q5_0(&bytes, k, rows).expect("a packed stack");
                let w = DeviceTensor::upload(gpu.stream(), &packed, rows, packed.len() / rows)
                    .expect("the stack's packed words");
                DevWeight::Q5_0 { w, k }
            } else {
                let words = words_of(&bytes, rows);
                let w = DeviceTensor::upload(gpu.stream(), &words, rows, words.len() / rows)
                    .expect("the stack's words");
                DevWeight::KQuant { ty, w, k }
            };
            weights
                .insert_derived(name, dev)
                .expect("a free derived name");
        }
        weights
    }

    /// The resident words of the stack `name`: the file's blocks, or Q5_0's
    /// packed words.
    fn words<'a>(w: &'a Weights, name: &str) -> &'a DeviceTensor<u32> {
        match w.get(name) {
            Some(DevWeight::KQuant { w, .. } | DevWeight::Q5_0 { w, .. }) => w,
            _ => panic!("{name} is not a resident K-quant or packed Q5_0"),
        }
    }

    /// The leg's K-quant arms against the launches the table names, run by
    /// hand on buffers of exactly the run's slots: for each type, a run of
    /// every token its buffers hold and of fewer. The down of a run of fewer
    /// reads an activation of more columns than the run has slots. A slot the
    /// card serves must hold a finite value the run wrote, a slot it does not
    /// must still hold what it held, and the rows are the hand launches' bit
    /// for bit.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_leg_runs_the_kquant_arms_as_their_sel_launches() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let leg = CardLeg::load(&gpu).expect("the leg");
        let kq = QuantSelKernels::load(gpu.context(), gpu.fault_word()).expect("the kquant module");
        let tys = [GgmlType::Q4_K, GgmlType::Q5_K];
        let w = weights(&gpu, SHAPE, &tys);
        let host_normed: Vec<f32> = (0..CAP * N)
            .map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let normed = DeviceBuffer::from_host(stream, &host_normed).expect("the normed rows");
        let sel = DeviceBuffer::from_host(stream, &SEL).expect("the places");
        let shape = SHAPE;
        let rule = Act::SiluMul;
        for ty in tys {
            let names = [
                format!("gate_{ty}"),
                format!("up_{ty}"),
                format!("down_{ty}"),
            ];
            let stacks = LegStacks::of(&w, [&names[0], &names[1], &names[2]]).expect("the stacks");
            stacks.check(N_CARD, shape).expect("the stacks' shape");
            let mut bufs = LegBufs::new(stream, shape).expect("the leg's buffers");
            for m in [CAP, CAP - 1] {
                let case = format!("{ty}, {m} tokens");
                let slots = m * SPC;
                bufs.down
                    .copy_from_host(stream, &vec![SENT; CAP * SPC * N])
                    .expect("the sentinel");
                let run = LegRun {
                    layer: 0,
                    stacks: &stacks,
                    normed: &normed,
                    m,
                    sel: &sel,
                    n_card: N_CARD,
                    rule,
                };
                leg.enqueue(&gpu, &mut bufs, &run, None)
                    .unwrap_or_else(|e| panic!("{case}: the leg: {e}"));

                let mut act_x = Q8Act::with_tier_cols(stream, m, N).expect("act_x");
                let mut h = DeviceBuffer::<f32>::zeroed(stream, slots * FF).expect("h");
                let mut act_h = Q8Act::with_slots(stream, slots, FF).expect("act_h");
                let mut want =
                    DeviceBuffer::from_host(stream, &vec![SENT; slots * N]).expect("the rows");
                let sink = gpu.layer_sink(0).expect("a sink");
                gpu.enqueue_quantize_q8_1_cols(&normed, &mut act_x, m, 0)
                    .expect("q8_1");
                let a = GateUpAct {
                    wg: words(&w, &names[0]),
                    wu: words(&w, &names[1]),
                    act: &act_x,
                    sel: &sel,
                    n_slots: slots,
                    rows_per_expert: FF,
                    slots_per_col: SPC,
                    rule,
                };
                match ty {
                    GgmlType::Q4_K => kq.enqueue_gate_up_q4k(stream, &a, sink, &mut h),
                    _ => kq.enqueue_gate_up_q5k(stream, &a, sink, &mut h),
                }
                .unwrap_or_else(|e| panic!("{case}: the gate·up: {e}"));
                let q = QuantSel {
                    x: &h,
                    cols: 0..slots,
                    sel: &sel,
                    n_card: N_CARD,
                };
                gpu.q4k_sel()
                    .enqueue_quantize_sel(stream, &q, sink, &mut act_h)
                    .unwrap_or_else(|e| panic!("{case}: the quantizer: {e}"));
                let d = SelDown {
                    w: words(&w, &names[2]),
                    act: &act_h,
                    sel: &sel,
                    n_slots: slots,
                    rows_per_expert: N,
                };
                match ty {
                    GgmlType::Q4_K => gpu
                        .q4k_sel()
                        .enqueue_gemv_q4k_sel(stream, d.w, d.act, d.sel, slots, N, &mut want),
                    _ => kq.enqueue_gemv_q5k_sel(stream, &d, sink, &mut want),
                }
                .unwrap_or_else(|e| panic!("{case}: the down: {e}"));

                let want = want.to_host_vec(stream).expect("the hand rows");
                let got = bufs.down.to_host_vec(stream).expect("the leg's rows");
                assert!(
                    gpu.take_fault().expect("the fault word").is_none(),
                    "{case}"
                );
                assert_hand_rows(&case, &got, &want);
            }
        }
    }

    /// The joined down is the `_sel` down and the card sum's join bit for bit,
    /// for a stack of 512-value rows of every type it reads (Q5_K, Q6_K and the
    /// raw types), over places of the card and of the host; and each value is
    /// the f64 sum over the token's card slots of weight times the row's own
    /// dequantization (`dequant_row`) dotted with the slot's row, plus the gated
    /// shared row, within the activation's 8-bit rounding. A row with a value
    /// that is not finite faults and stores NaN, as the launches it replaces,
    /// and a place past the experts that is
    /// not the host's raises [`FaultSite::ExpertId`]. Refused by name: rows of
    /// another width. A leg with a down-input policy has no joined form.
    /// Mutants: the slots summed from the last to the first; the weight row of
    /// the second pair read at `row_w + t`; a raw row's super-block taken from
    /// `lane >> 3`; its slot's column read at `q_col` 0.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_joined_down_is_the_launches_it_replaces() {
        use crate::card_slots::{CardJoin, DownRows, SharedJoin};
        use crate::fault::FaultSite;
        const K: usize = 512;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let join = DownJoinKernels::load(gpu.context()).expect("the joined down");
        let types: Vec<(GgmlType, DownJoinTy)> = [
            (GgmlType::Q5_K, DownJoinTy::Q5k),
            (GgmlType::Q6_K, DownJoinTy::Q6k),
        ]
        .into_iter()
        .chain(
            raw_down_join::TYPES
                .iter()
                .map(|&(ty, ..)| (ty, DownJoinTy::Raw(ty))),
        )
        .collect();
        let slots_k = CardSlotKernels::load(gpu.context()).expect("the sums");
        let kq = QuantSelKernels::load(gpu.context(), gpu.fault_word()).expect("the kquant module");
        let q6 = Q6kSelKernels::load(gpu.context(), gpu.fault_word()).expect("the q6k module");
        let sink = gpu.layer_sink(0).expect("a sink");
        let shape = LegShape { ff: K, ..SHAPE };
        let sel = DeviceBuffer::from_host(stream, &SEL).expect("the places");
        let mut host: Vec<f32> = (0..CAP * SPC).flat_map(|s| row_of(s, K)).collect();
        let pitch = SPC + 1;
        let host_w: Vec<f32> = (0..CAP * pitch).map(|i| 0.03 + 0.017 * i as f32).collect();
        let weights = DeviceBuffer::from_host(stream, &host_w).expect("the weights");
        let host_sh: Vec<f32> = (0..CAP).flat_map(|t| row_of(t + 40, N)).collect();
        let sh = DeviceBuffer::from_host(stream, &host_sh).expect("the shared rows");
        for bad in [false, true] {
            if bad {
                // A value of token 0's first card slot.
                let slot = SEL
                    .iter()
                    .position(|&p| (p as usize) < N_CARD)
                    .expect("a card slot");
                host[slot * K + 200] = f32::NAN;
            }
            let h = DeviceBuffer::from_host(stream, &host).expect("the slots' rows");
            let mut act = Q8Act::with_slots(stream, CAP * SPC, K).expect("the activation");
            let q = QuantSel {
                x: &h,
                cols: 0..CAP * SPC,
                sel: &sel,
                n_card: N_CARD,
            };
            gpu.q4k_sel()
                .enqueue_quantize_sel(stream, &q, sink, &mut act)
                .expect("the quantizer");
            for &(ty, as_join) in &types {
                let w = weights_for(&gpu, shape, &[ty], |role, _| role == "down");
                let stack = words(&w, &stack_name("down", ty));
                let bytes = stack_bytes(ty, N_CARD * N, K, stack_seed(0, "down"));
                let row_bytes = bytes.len() / (N_CARD * N);
                for m in [CAP, 1] {
                    let slots = m * SPC;
                    let mut rows =
                        DeviceBuffer::<f32>::zeroed(stream, CAP * SPC * N).expect("rows");
                    let d = SelDown {
                        w: stack,
                        act: &act,
                        sel: &sel,
                        n_slots: slots,
                        rows_per_expert: N,
                    };
                    match ty {
                        GgmlType::Q5_K => kq.enqueue_gemv_q5k_sel(stream, &d, sink, &mut rows),
                        GgmlType::Q6_K => {
                            q6.enqueue_gemv_q6k_sel(stream, stack, &act, &sel, slots, N, &mut rows)
                        }
                        _ => kq.enqueue_gemv_sel(stream, ty, &d, sink, &mut rows),
                    }
                    .expect("the sel down");
                    let mut want =
                        DeviceBuffer::from_host(stream, &vec![SENT; CAP * N]).expect("y");
                    let a = CardJoin {
                        down: DownRows::F32(&rows),
                        w: &weights,
                        sel: &sel,
                        n: N,
                        m,
                        n_card: N_CARD,
                        n_used: SPC,
                        w_pitch: pitch,
                        shared: SharedJoin {
                            sh: &sh,
                            gate: Some(SPC),
                        },
                        fault: sink,
                    };
                    slots_k
                        .enqueue_card_join(stream, &a, &mut want)
                        .expect("the sum's join");
                    let want = want.to_host_vec(stream).expect("the sum");
                    let fault = gpu.take_fault().expect("the fault word");
                    assert_eq!(fault.is_some(), bad, "{ty}, {m} tokens: {fault:?}");
                    let case = format!("{ty}, {m} tokens, bad {bad}");
                    let mut got = DeviceBuffer::from_host(stream, &vec![SENT; CAP * N]).expect("y");
                    let j = DownJoin {
                        weights: &weights,
                        sel: &sel,
                        sel_pitch: SPC,
                        sh: &sh,
                        n: N,
                        m,
                        n_card: N_CARD,
                        w_pitch: pitch,
                        gate: Some(SPC),
                        fault: sink,
                    };
                    join.enqueue(stream, (as_join, stack), &act, &j, &mut got)
                        .unwrap_or_else(|e| panic!("{case}: {e}"));
                    let got = got.to_host_vec(stream).expect("the joined rows");
                    let fault = gpu.take_fault().expect("the fault word");
                    assert_eq!(fault.is_some(), bad, "{case}: {fault:?}");
                    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                            "{case}: value {} of token {}: {a} against {b}",
                            i % N,
                            i / N
                        );
                    }
                    assert_eq!(got[..N].iter().any(|v| v.is_nan()), bad, "{case}: token 0");
                    if bad {
                        continue;
                    }
                    // The oracle. A slot's row lies in [-1, 1], so its 8-bit reading is off by at
                    // most half a step, 0.5 / 127, a value; the f32 terms' rounding is far below.
                    let mut wv = vec![0.0f32; K];
                    for i in (0..m * N).step_by(13) {
                        let (t, r) = (i / N, i % N);
                        let mut sum = f64::from(host_sh[i]) * f64::from(host_w[t * pitch + SPC]);
                        let mut mass = 0.0f64;
                        for (slot, &place) in SEL.iter().enumerate().skip(t * SPC).take(SPC) {
                            let place = place as usize;
                            if place >= N_CARD {
                                continue;
                            }
                            let at = (place * N + r) * row_bytes;
                            gguf::quant::dequant_row(ty, &bytes[at..at + row_bytes], &mut wv)
                                .expect("a row");
                            let share = f64::from(host_w[t * pitch + slot % SPC]);
                            for (&a, &x) in wv.iter().zip(&host[slot * K..(slot + 1) * K]) {
                                sum += share * f64::from(a) * f64::from(x);
                                mass += share * f64::from(a).abs();
                            }
                        }
                        let bound = mass * (0.5 / 127.0) * 1.01 + 1e-6;
                        assert!(
                            (f64::from(got[i]) - sum).abs() <= bound,
                            "{case}: value {r} of token {t}: {} against {sum}, bound {bound}",
                            got[i]
                        );
                    }
                    // One place past the experts, then rows of four super-blocks.
                    let mut places = SEL.to_vec();
                    places[SPC - 1] = u32::try_from(N_CARD).expect("a count");
                    let past = DeviceBuffer::from_host(stream, &places).expect("the places");
                    let mut y = DeviceBuffer::from_host(stream, &vec![SENT; CAP * N]).expect("y");
                    let j = DownJoin { sel: &past, ..j };
                    join.enqueue(stream, (as_join, stack), &act, &j, &mut y)
                        .unwrap_or_else(|e| panic!("{case}: {e}"));
                    let site = gpu.take_fault().expect("the fault word").map(|f| f.site());
                    assert_eq!(
                        site,
                        Some(Some(FaultSite::ExpertId)),
                        "{case}: a place past"
                    );
                    let wide = Q8Act::with_slots(stream, CAP * SPC, 2 * K).expect("an activation");
                    let refused = join.enqueue(stream, (as_join, stack), &wide, &j, &mut y);
                    assert!(refused.is_err(), "{case}: rows of {} values", 2 * K);
                }
            }
        }
        let mut bufs = LegBufs::new(stream, shape).expect("the buffers");
        for &(ty, as_join) in &types {
            assert_eq!(CardLeg::joined(&bufs, ty), Some(as_join), "{ty}");
        }
        assert_eq!(CardLeg::joined(&bufs, GgmlType::Q4_K), None);
        bufs.set_expert_input(&gpu, ExpertInput::AmaxF16)
            .expect("the policy");
        assert_eq!(CardLeg::joined(&bufs, GgmlType::Q5_K), None);
    }

    /// The gate and up stacks `names` of `w` and the down stack `down` of `wd`.
    fn q8_stacks<'a>(
        (w, names): (&'a Weights, &'a [String; 2]),
        (wd, down): (&'a Weights, &'a str),
    ) -> LegStacks<'a> {
        let stack = |w, name| LegStack::of(w, name, |_| true, "a stack").expect("a stack");
        LegStacks {
            gate: stack(w, &names[0]),
            up: stack(w, &names[1]),
            down: stack(wd, down),
        }
    }

    /// The gate·up into q8_1 is the two launches it replaces, bit for bit in the
    /// planes the raw joined down reads, for every type it reads and runs of
    /// two rows and of every row the buffers hold; ids at the router's pitch,
    /// whose last column no slot reads. A row with a value that is not finite
    /// raises the product's fault and the column's and leaves the same columns,
    /// a place the card does not serve leaves its column alone, an id past the
    /// experts that is not the host's raises [`FaultSite::ExpertId`], and a leg
    /// of other widths or another down has no such form. Mutants: the next pair
    /// asked for a row further; the second stride's scale taken from the first;
    /// a warp's rows at `8 · lane`; the ids at the slots' pitch; the block's
    /// scale at part 0.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_gate_up_into_q8_1_is_the_two_launches_it_replaces() {
        use crate::fault::FaultSite;
        const K: usize = raw_gate_up_q8::FF;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        if gpu.row_prefetch() {
            eprintln!("skip: an integrated device keeps the two launches");
            return;
        }
        let stream = gpu.stream();
        let leg = CardLeg::load(&gpu).expect("the leg");
        let shape = LegShape { ff: K, ..SHAPE };
        let pitch = SPC + 1;
        let tys = [
            GgmlType::IQ1_S,
            GgmlType::IQ1_M,
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
            GgmlType::IQ4_XS,
        ];
        let sel = DeviceBuffer::from_host(stream, &SEL).expect("the places");
        let pitched = |places: &[u32]| -> Vec<u32> {
            let rows = places.chunks(SPC);
            rows.flat_map(|r| r.iter().copied().chain([7_777]))
                .collect()
        };
        let ids = DeviceBuffer::from_host(stream, &pitched(&SEL)).expect("the ids");
        let mut normed: Vec<f32> = (0..CAP).flat_map(|t| row_of(t, N)).collect();
        let mark = |bufs: &mut LegBufs| {
            let Some(ActH::Q8Act(act)) = bufs.act_h.of(DownAct::Q8Act) else {
                panic!("the down's columns");
            };
            let words = vec![0xa5a5_a5a5_u32; act.q4.len()];
            act.q4 = DeviceBuffer::from_host(stream, &words).expect("the marked words");
            act.d8 = DeviceBuffer::from_host(stream, &vec![SENT; act.d8.len()]).expect("scales");
        };
        let planes = |bufs: &mut LegBufs| -> (Vec<u32>, Vec<u32>) {
            let Some(ActH::Q8Act(act)) = bufs.act_h.of(DownAct::Q8Act) else {
                panic!("the down's columns");
            };
            let d = act.d8.to_host_vec(stream).expect("the scales");
            let d = d
                .iter()
                .map(|v| if v.is_nan() { u32::MAX } else { v.to_bits() });
            (act.q4.to_host_vec(stream).expect("the words"), d.collect())
        };
        for bad in [false, true] {
            if bad {
                normed[N + 300] = f32::INFINITY;
            }
            let x = DeviceBuffer::from_host(stream, &normed).expect("the normed rows");
            for &ty in &tys {
                let down = GgmlType::IQ3_S;
                let w = weights_for(&gpu, shape, &[ty], |role, _| role != "down");
                let wd = weights_for(&gpu, shape, &[down], |role, _| role == "down");
                let names = ["gate", "up"].map(|role| stack_name(role, ty));
                let down_name = stack_name("down", down);
                let stacks = q8_stacks((&w, &names), (&wd, &down_name));
                let mut bufs = LegBufs::new(stream, shape).expect("the buffers");
                assert!(leg.quantizes(&bufs, ty, down), "{ty}");
                for m in [2, CAP] {
                    let case = format!("{ty}, {m} tokens, bad {bad}");
                    leg.enqueue_quantize(&gpu, stream, &mut bufs, &x, m, 0)
                        .expect("the normed columns");
                    let _ = gpu.take_fault().expect("the fault word");
                    let run = HeldRun {
                        layer: 0,
                        stacks: &stacks,
                        m,
                        sel: &sel,
                        n_card: N_CARD,
                        rule: Act::SiluMul,
                    };
                    mark(&mut bufs);
                    leg.enqueue_gate_up_held(&gpu, &mut bufs, &run)
                        .expect("the two launches");
                    let want = planes(&mut bufs);
                    let first = gpu.take_fault().expect("the fault word");
                    assert_eq!(first.is_some(), bad, "{case}: {first:?}");
                    mark(&mut bufs);
                    let run = HeldRun { sel: &ids, ..run };
                    leg.enqueue_gate_up_q8(&gpu, &mut bufs, &run, pitch)
                        .expect("the one launch");
                    let got = planes(&mut bufs);
                    let fault = gpu.take_fault().expect("the fault word");
                    assert_eq!(fault.is_some(), bad, "{case}: {fault:?}");
                    assert!(got.1.iter().filter(|&&d| d == SENT.to_bits()).count() > 0);
                    assert_eq!(got.1, want.1, "{case}: the scales");
                    let off = got.0.iter().zip(&want.0).filter(|(g, w)| g != w).count();
                    assert_eq!(off, 0, "{case}: {off} words of {}", want.0.len());
                    assert_eq!(want.1.contains(&u32::MAX), bad, "{case}: a refused block");
                    if bad {
                        continue;
                    }
                    let mut past = SEL.to_vec();
                    past[SPC - 1] = u32::try_from(N_CARD).expect("a count");
                    let past = DeviceBuffer::from_host(stream, &pitched(&past)).expect("ids");
                    let run = HeldRun { sel: &past, ..run };
                    leg.enqueue_gate_up_q8(&gpu, &mut bufs, &run, pitch)
                        .expect("a launch");
                    let site = gpu.take_fault().expect("the fault word").map(|f| f.site());
                    assert_eq!(site, Some(Some(FaultSite::ExpertId)), "{case}: an id past");
                    let short = leg.enqueue_gate_up_q8(&gpu, &mut bufs, &run, SPC - 1);
                    assert!(short.is_err(), "{case}: a pitch under the slots");
                }
                assert!(
                    !leg.quantizes(&bufs, ty, GgmlType::Q5_K),
                    "{ty}: a Q5_K down"
                );
            }
        }
        let bufs = LegBufs::new(stream, shape).expect("the buffers");
        assert!(!leg.quantizes(&bufs, GgmlType::Q5_K, GgmlType::IQ3_S));
        let wide = LegBufs::new(stream, SHAPE).expect("the buffers");
        assert!(!leg.quantizes(&wide, GgmlType::IQ3_S, GgmlType::IQ3_S));
    }

    /// The joined down of a captured walk's block, set up while both launches it joins run, the
    /// gate·up into q8_1 on the main stream and a slow writer on a branch, leaves the bits it
    /// leaves when each launch ends before the next is made: both edges into it are
    /// programmatic, and its one wait is for the two. The slow launch writes the shared rows,
    /// or, in the place of the gate·up, the scales of the columns the join reads; what the two
    /// write holds other values before each replay. Mutants: the wait of `join_block` moved
    /// behind the slot's columns; a joined entry without its `still_written(d8)`; the edge from
    /// the branch left out of the wait by making it ordinary (a count short of the three).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_joined_down_waits_for_both_paths_it_joins() {
        use crate::graph::{Branch, Graph};
        use crate::overlap::tests::{HANDED, Slow, bits};
        use crate::raw_async::DeviceBufferRaw;
        use std::cell::RefCell;
        const K: usize = raw_gate_up_q8::FF;
        const TY: GgmlType = GgmlType::IQ3_S;
        const REPLAYS: usize = 20;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        if gpu.row_prefetch() {
            eprintln!("skip: an integrated device keeps the two launches");
            return;
        }
        let stream = gpu.stream();
        let leg = CardLeg::load(&gpu).expect("the leg");
        let shape = LegShape { ff: K, ..SHAPE };
        let (pitch, m) = (SPC + 1, CAP);
        let w = weights_for(&gpu, shape, &[TY], |_, _| true);
        let names = ["gate", "up"].map(|role| stack_name(role, TY));
        let down_name = stack_name("down", TY);
        let stacks = q8_stacks((&w, &names), (&w, &down_name));
        let rows: Vec<f32> = (0..CAP).flat_map(|t| row_of(t, N)).collect();
        let x = DeviceBuffer::from_host(stream, &rows).expect("the normed rows");
        let places: Vec<u32> = (0..m * pitch).map(|i| (i % N_CARD) as u32).collect();
        let ids = DeviceBuffer::from_host(stream, &places).expect("the ids");
        let share: Vec<f32> = (0..m * pitch).map(|i| 0.05 + 0.01 * i as f32).collect();
        let share = DeviceBuffer::from_host(stream, &share).expect("the weights");
        let slow = Slow::new(stream);
        let bufs = RefCell::new(LegBufs::new(stream, shape).expect("the buffers"));
        // Columns no launch of the graph writes but the slow one, their scales.
        let apart = RefCell::new(LegBufs::new(stream, shape).expect("the buffers"));
        let sh = RefCell::new(DeviceBuffer::<f32>::zeroed(stream, HANDED).expect("shared rows"));
        let y = RefCell::new(DeviceBuffer::<f32>::zeroed(stream, m * N).expect("y"));
        let quantize = |s: &CudaStream, bufs: &RefCell<LegBufs>| {
            leg.enqueue_quantize(&gpu, s, &mut bufs.borrow_mut(), &x, m, 0)
        };
        let gate_up = |bufs: &RefCell<LegBufs>| {
            let run = HeldRun {
                layer: 0,
                stacks: &stacks,
                m,
                sel: &ids,
                n_card: N_CARD,
                rule: Act::SiluMul,
            };
            leg.enqueue_gate_up_q8(&gpu, &mut bufs.borrow_mut(), &run, pitch)
        };
        let join = |bufs: &RefCell<LegBufs>| {
            let j = DownJoin {
                weights: &share,
                sel: &ids,
                sel_pitch: pitch,
                sh: &sh.borrow(),
                n: N,
                m,
                n_card: N_CARD,
                w_pitch: pitch,
                gate: Some(SPC),
                fault: gpu.unlabelled_sink(),
            };
            let (bufs, y) = (&mut bufs.borrow_mut(), &mut y.borrow_mut());
            leg.enqueue_down_join(&gpu, bufs, &stacks, &j, y)
        };
        let ended = || stream.synchronize().expect("a launch's end");
        quantize(stream, &bufs).expect("the normed columns");
        quantize(stream, &apart).expect("the normed columns apart");
        ended();
        slow.launch(&gpu, stream, &mut sh.borrow_mut())
            .expect("the shared rows");
        ended();
        gate_up(&bufs).expect("the gate·up");
        gate_up(&apart).expect("the gate·up of the columns apart");
        ended();
        let scales = |bufs: &mut LegBufs, f: &mut dyn FnMut(&mut DeviceBuffer<f32>)| {
            let Some(ActH::Q8Act(act)) = bufs.act_h.of(DownAct::Q8Act) else {
                panic!("the joined down's columns are in q8_1");
            };
            f(&mut act.d8);
        };
        scales(&mut apart.borrow_mut(), &mut |d8| {
            *d8 = DeviceBuffer::zeroed(stream, HANDED).expect("room for the slow launch");
        });
        let branch = RefCell::new(Branch::new(gpu.stream_handle()).expect("a branch"));
        for of_scales in [false, true] {
            let (late, joined) = if of_scales {
                ("the scales", &apart)
            } else {
                ("the shared rows", &bufs)
            };
            let slowly = |s: &CudaStream| {
                if !of_scales {
                    return slow.launch(&gpu, s, &mut sh.borrow_mut());
                }
                let mut done = Ok(());
                scales(&mut apart.borrow_mut(), &mut |d8| {
                    done = slow.launch(&gpu, s, d8);
                });
                done
            };
            slowly(stream).expect("the slow launch");
            ended();
            join(joined).expect("the join");
            let want = bits(stream, &y.borrow());
            assert!(want.iter().filter(|v| **v << 1 == 0).count() < want.len() / 8);
            let graph = Graph::capture(stream, |s| {
                quantize(s, &bufs)?;
                let mut branch = branch.borrow_mut();
                let fork = branch.fork()?;
                slowly(fork.stream())?;
                fork.leave();
                gate_up(&bufs)?;
                branch.rejoin()?;
                join(joined)
            })
            .expect("the capture");
            assert_eq!(graph.node_count(), 4);
            // The two into the join, and the slow launch's own, an early entry behind the quantizer.
            let early = 3 * usize::from(cfg!(bloomery_grid_wait));
            assert_eq!(graph.overlapped(), early, "the edges made programmatic");
            for r in 0..REPLAYS {
                if of_scales {
                    scales(&mut apart.borrow_mut(), &mut |d8| {
                        d8.zero_raw(stream).expect("zeros");
                    });
                } else {
                    sh.borrow_mut().zero_raw(stream).expect("zeros");
                    if let Some(ActH::Q8Act(act)) = bufs.borrow_mut().act_h.of(DownAct::Q8Act) {
                        act.q4.zero_raw(stream).expect("zeros");
                        act.d8.zero_raw(stream).expect("zeros");
                    }
                }
                graph.launch(stream).expect("a replay");
                let got = bits(stream, &y.borrow());
                let off = got.iter().zip(&want).filter(|(g, w)| g != w).count();
                assert_eq!(off, 0, "{late}, replay {r}: {off} of {} part", want.len());
            }
        }
        assert!(gpu.take_fault().expect("the fault word").is_none());
    }

    /// Prequantized inputs preserve the loaded protection policy and changed-input replay.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_prequantized_leg_preserves_protection_and_replay() {
        let gpu = Gpu::new().expect("a GPU");
        let stream = gpu.stream();
        let leg = CardLeg::load(&gpu).expect("the leg");
        let ty = GgmlType::Q5_K;
        let weights = weights(&gpu, SHAPE, &[ty]);
        let names = [
            stack_name("gate", ty),
            stack_name("up", ty),
            stack_name("down", ty),
        ];
        let stacks =
            LegStacks::of(&weights, [&names[0], &names[1], &names[2]]).expect("the stacks");
        let mut ordinary = LegBufs::new(stream, SHAPE).expect("ordinary buffers");
        let mut quantized = LegBufs::new(stream, SHAPE).expect("quantized buffers");
        let mut host = vec![0.0f32; CAP * N];
        let mut normed = DeviceBuffer::zeroed(stream, host.len()).expect("normed rows");
        let mut act = Q8Act::with_tier_cols(stream, CAP, N).expect("quantized input");
        let sel = DeviceBuffer::from_host(stream, &SEL).expect("places");
        let sentinel = vec![SENT; CAP * SPC * N];
        let mut expected = DeviceBuffer::from_host(stream, &sentinel).expect("ordinary output");
        let mut actual = DeviceBuffer::from_host(stream, &sentinel).expect("quantized output");
        for policy in [ExpertInput::Direct, ExpertInput::AmaxF16] {
            ordinary
                .set_expert_input(&gpu, policy)
                .expect("ordinary policy");
            quantized
                .set_expert_input(&gpu, policy)
                .expect("quantized policy");
            for m in [CAP, CAP - 1] {
                let graph = gpu
                    .capture(|_| {
                        gpu.enqueue_quantize_q8_1_cols(&normed, &mut act, m, 0)?;
                        leg.enqueue_rows_quantized(
                            &gpu,
                            &mut quantized,
                            &QuantRun {
                                layer: 0,
                                stacks: &stacks,
                                act: &act,
                                m,
                                sel: &sel,
                                n_card: N_CARD,
                                rule: Act::SiluMul,
                            },
                            &mut actual,
                        )
                    })
                    .expect("capture quantized input and protected leg");
                let amplitudes = match policy {
                    ExpertInput::Direct => [1.0f32, 2.0],
                    ExpertInput::AmaxF16 => [1.0f32, 8192.0],
                };
                for amplitude in amplitudes {
                    for (i, value) in host.iter_mut().enumerate() {
                        *value = (((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0) * amplitude;
                    }
                    normed.copy_from_host(stream, &host).expect("changed input");
                    expected
                        .copy_from_host(stream, &sentinel)
                        .expect("reference canaries");
                    actual
                        .copy_from_host(stream, &sentinel)
                        .expect("replay canaries");
                    leg.enqueue_rows(
                        &gpu,
                        &mut ordinary,
                        &LegRun {
                            layer: 0,
                            stacks: &stacks,
                            normed: &normed,
                            m,
                            sel: &sel,
                            n_card: N_CARD,
                            rule: Act::SiluMul,
                        },
                        &mut expected,
                    )
                    .expect("ordinary input with the same policy");
                    graph.launch(stream).expect("changed-input replay");
                    let want = expected.to_host_vec(stream).expect("ordinary rows");
                    let got = actual.to_host_vec(stream).expect("quantized rows");
                    assert!(gpu.take_fault().expect("fault word").is_none());
                    let active = m * SPC * N;
                    let case = format!("{policy:?}, {m} tokens, amplitude {amplitude}");
                    assert_hand_rows(&case, &got[..active], &want[..active]);
                    assert!(
                        got[active..].iter().all(|&value| value == SENT),
                        "{case}: tail"
                    );
                }
            }
        }
    }

    /// A gate and up of `ty` beside a Q4_K down, a combination the qwen35moe
    /// program's arms admit ([`accepts::leg_arms`]): the leg's rows are the
    /// hand launches' bit for bit (the table's gate·up entry, the quantizer
    /// and the Q4_K down), for a run of every token its buffers hold and of
    /// fewer, and the constructors of the families whose plan reads
    /// [`kernels::card_gate_up_runs`] refuse the stacks by name.
    fn leg_runs_gate_up_as_its_launch(ty: GgmlType) {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let leg = CardLeg::load(&gpu).expect("the leg");
        let kq = QuantSelKernels::load(gpu.context(), gpu.fault_word()).expect("the kquant module");
        let q6 = Q6kSelKernels::load(gpu.context(), gpu.fault_word()).expect("the q6k module");
        let tys = [ty, GgmlType::Q4_K];
        let w = weights_for(&gpu, SHAPE, &tys, |role, t| match role {
            "down" => t == GgmlType::Q4_K,
            _ => t == ty,
        });
        let names = [
            stack_name("gate", ty),
            stack_name("up", ty),
            stack_name("down", GgmlType::Q4_K),
        ];
        let names = [names[0].as_str(), names[1].as_str(), names[2].as_str()];
        assert!(
            matches!(
                LegStacks::of(&w, names),
                Err(GpuError::Tensor { what: WHAT, .. })
            ),
            "the common constructor keeps a {ty} gate and up off the card"
        );
        let arms = accepts::leg_arms(accepts::Program::Qwen35Body).expect("the body's arms");
        let stacks = LegStacks::of_arms(&w, names, arms, (GATE_UP, "a down the body's arms run"))
            .expect("the stacks");
        stacks.check(N_CARD, SHAPE).expect("the stacks' shape");
        let host_normed: Vec<f32> = (0..CAP * N)
            .map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let normed = DeviceBuffer::from_host(stream, &host_normed).expect("the normed rows");
        let sel = DeviceBuffer::from_host(stream, &SEL).expect("the places");
        let mut bufs = LegBufs::new(stream, SHAPE).expect("the leg's buffers");
        let rule = Act::SiluMul;
        for m in [CAP, CAP - 1] {
            let case = format!("{ty} gate·up, {m} tokens");
            let slots = m * SPC;
            let got = leg_rows(&gpu, &leg, &mut bufs, &stacks, &normed, &sel, m);

            let mut act_x = Q8Act::with_tier_cols(stream, m, N).expect("act_x");
            let mut h = DeviceBuffer::<f32>::zeroed(stream, slots * FF).expect("h");
            let mut act_h = Q8Act::with_slots(stream, slots, FF).expect("act_h");
            let mut want =
                DeviceBuffer::from_host(stream, &vec![SENT; slots * N]).expect("the rows");
            let sink = gpu.layer_sink(0).expect("a sink");
            gpu.enqueue_quantize_q8_1_cols(&normed, &mut act_x, m, 0)
                .expect("q8_1");
            let a = GateUpAct {
                wg: words(&w, names[0]),
                wu: words(&w, names[1]),
                act: &act_x,
                sel: &sel,
                n_slots: slots,
                rows_per_expert: FF,
                slots_per_col: SPC,
                rule,
            };
            match ty {
                GgmlType::Q8_0 => kq.enqueue_gate_up_q8_0(stream, &a, sink, &mut h),
                _ => q6.enqueue_gate_up(stream, &a, sink, &mut h),
            }
            .unwrap_or_else(|e| panic!("{case}: the gate·up: {e}"));
            let q = QuantSel {
                x: &h,
                cols: 0..slots,
                sel: &sel,
                n_card: N_CARD,
            };
            gpu.q4k_sel()
                .enqueue_quantize_sel(stream, &q, sink, &mut act_h)
                .unwrap_or_else(|e| panic!("{case}: the quantizer: {e}"));
            gpu.q4k_sel()
                .enqueue_gemv_q4k_sel(
                    stream,
                    words(&w, names[2]),
                    &act_h,
                    &sel,
                    slots,
                    N,
                    &mut want,
                )
                .unwrap_or_else(|e| panic!("{case}: the down: {e}"));
            let want = want.to_host_vec(stream).expect("the hand rows");
            assert!(
                gpu.take_fault().expect("the fault word").is_none(),
                "{case}"
            );
            assert_hand_rows(&case, &got, &want);
        }
    }

    /// A Q8_0 gate and up through the leg. Mutant: the arm launching the Q5_K
    /// gate·up for a Q8_0 stack — the rows part from the hand launch.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_leg_runs_a_q8_0_gate_up_as_its_sel_launch() {
        leg_runs_gate_up_as_its_launch(GgmlType::Q8_0);
    }

    /// A Q6_K gate and up through the leg. Mutant: the arm launching the Q8_0
    /// gate·up for a Q6_K stack — the stacks are refused by name or the rows
    /// part from the hand launch.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_leg_runs_a_q6k_gate_up_as_its_sel_launch() {
        leg_runs_gate_up_as_its_launch(GgmlType::Q6_K);
    }

    /// A Q4_K gate and up with a Q6_K down, the common leg's own stacks
    /// ([`LegStacks::of`]): the rows are the hand launches' bit for bit (the
    /// Q4_K gate·up, the quantizer, and `enqueue_gemv_q6k_sel` of the same
    /// weights), for a run of every token the buffers hold and of fewer.
    /// Mutant: the down arm launching the Q5_K `_sel` for a Q6_K stack — the
    /// rows part from the hand launch — or [`LegStacks::of`] refusing the stacks.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_leg_runs_a_q6k_down_as_its_sel_launch() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let leg = CardLeg::load(&gpu).expect("the leg");
        let kq = QuantSelKernels::load(gpu.context(), gpu.fault_word()).expect("the kquant module");
        let q6 = Q6kSelKernels::load(gpu.context(), gpu.fault_word()).expect("the q6k module");
        let (gate, down) = (GgmlType::Q4_K, GgmlType::Q6_K);
        let w = weights_for(&gpu, SHAPE, &[gate, down], |role, t| match role {
            "down" => t == down,
            _ => t == gate,
        });
        let names = [
            stack_name("gate", gate),
            stack_name("up", gate),
            stack_name("down", down),
        ];
        let names = [names[0].as_str(), names[1].as_str(), names[2].as_str()];
        let stacks = LegStacks::of(&w, names).expect("a Q4_K gate and up with a Q6_K down");
        stacks.check(N_CARD, SHAPE).expect("the stacks' shape");
        let host_normed: Vec<f32> = (0..CAP * N)
            .map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let normed = DeviceBuffer::from_host(stream, &host_normed).expect("the normed rows");
        let sel = DeviceBuffer::from_host(stream, &SEL).expect("the places");
        let mut bufs = LegBufs::new(stream, SHAPE).expect("the leg's buffers");
        let rule = Act::SiluMul;
        for m in [CAP, CAP - 1] {
            let case = format!("Q6_K down, {m} tokens");
            let slots = m * SPC;
            let got = leg_rows(&gpu, &leg, &mut bufs, &stacks, &normed, &sel, m);

            let mut act_x = Q8Act::with_tier_cols(stream, m, N).expect("act_x");
            let mut h = DeviceBuffer::<f32>::zeroed(stream, slots * FF).expect("h");
            let mut act_h = Q8Act::with_slots(stream, slots, FF).expect("act_h");
            let mut want =
                DeviceBuffer::from_host(stream, &vec![SENT; slots * N]).expect("the rows");
            let sink = gpu.layer_sink(0).expect("a sink");
            gpu.enqueue_quantize_q8_1_cols(&normed, &mut act_x, m, 0)
                .expect("q8_1");
            let a = GateUpAct {
                wg: words(&w, names[0]),
                wu: words(&w, names[1]),
                act: &act_x,
                sel: &sel,
                n_slots: slots,
                rows_per_expert: FF,
                slots_per_col: SPC,
                rule,
            };
            kq.enqueue_gate_up_q4k(stream, &a, sink, &mut h)
                .unwrap_or_else(|e| panic!("{case}: the gate·up: {e}"));
            let q = QuantSel {
                x: &h,
                cols: 0..slots,
                sel: &sel,
                n_card: N_CARD,
            };
            gpu.q4k_sel()
                .enqueue_quantize_sel(stream, &q, sink, &mut act_h)
                .unwrap_or_else(|e| panic!("{case}: the quantizer: {e}"));
            q6.enqueue_gemv_q6k_sel(
                stream,
                words(&w, names[2]),
                &act_h,
                &sel,
                slots,
                N,
                &mut want,
            )
            .unwrap_or_else(|e| panic!("{case}: the down: {e}"));
            let want = want.to_host_vec(stream).expect("the hand rows");
            assert!(
                gpu.take_fault().expect("the fault word").is_none(),
                "{case}"
            );
            assert_hand_rows(&case, &got, &want);
        }
    }

    /// `q6k_gate_up_sel` against its parts: the gate and up rows of a slot are
    /// the two dots `q6k_gemv_sel` writes for the slot's column (the same row
    /// walk, bit for bit, one activation column a slot), and `h` is the rule
    /// over them — within the device's fused multiply-adds of the host's
    /// transcription ([`crate::kquant::act::apply`]), for a run of every token the
    /// activation holds and of fewer; a slot the card does not serve keeps
    /// its sentinel, and an id past the stack's experts that is not the host's
    /// raises [`FaultSite::ExpertId`] and writes NaN into its rows. Mutant: the
    /// up sum read from the gate stack — `h` is `silu(g) · g`.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_q6k_gate_up_is_its_two_dots_and_the_rule() {
        use crate::fault::{FaultSite, LAYER_NONE};
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let q6 = Q6kSelKernels::load(gpu.context(), gpu.fault_word()).expect("the q6k module");
        let w = weights_for(&gpu, SHAPE, &[GgmlType::Q6_K], |role, _| role != "down");
        let (wg, wu) = (
            words(&w, &stack_name("gate", GgmlType::Q6_K)),
            words(&w, &stack_name("up", GgmlType::Q6_K)),
        );
        let rows_of = |t: usize| row_of(t, N);
        let (code, limit) = Act::SiluMul.code("test").expect("the rule's code");
        for m in [CAP, CAP - 1] {
            let slots = m * SPC;
            let case = format!("q6_K gate·up, {m} tokens");
            let normed_host: Vec<f32> = (0..m).flat_map(rows_of).collect();
            let normed = DeviceBuffer::from_host(stream, &normed_host).expect("the normed rows");
            // One column a slot for the hand dots: the slot's token's row.
            let by_slot: Vec<f32> = (0..slots).flat_map(|s| rows_of(s / SPC)).collect();
            let by_slot = DeviceBuffer::from_host(stream, &by_slot).expect("the rows a slot");
            let mut act_x = Q8Act::with_tier_cols(stream, m, N).expect("act_x");
            let mut act_s = Q8Act::with_slots(stream, slots, N).expect("act_s");
            gpu.enqueue_quantize_q8_1_cols(&normed, &mut act_x, m, 0)
                .expect("q8_1");
            gpu.enqueue_quantize_q8_1_cols(&by_slot, &mut act_s, slots, 0)
                .expect("q8_1 a slot");
            let sel = DeviceBuffer::from_host(stream, &SEL[..slots]).expect("the places");
            let sink = gpu.layer_sink(0).expect("a sink");
            let mut h = DeviceBuffer::from_host(stream, &vec![SENT; slots * FF]).expect("h");
            let a = GateUpAct {
                wg,
                wu,
                act: &act_x,
                sel: &sel,
                n_slots: slots,
                rows_per_expert: FF,
                slots_per_col: SPC,
                rule: Act::SiluMul,
            };
            q6.enqueue_gate_up(stream, &a, sink, &mut h)
                .unwrap_or_else(|e| panic!("{case}: the gate·up: {e}"));
            let mut g = DeviceBuffer::from_host(stream, &vec![SENT; slots * FF]).expect("g");
            let mut u = DeviceBuffer::from_host(stream, &vec![SENT; slots * FF]).expect("u");
            q6.enqueue_gemv_q6k_sel(stream, wg, &act_s, &sel, slots, FF, &mut g)
                .unwrap_or_else(|e| panic!("{case}: the gate dots: {e}"));
            q6.enqueue_gemv_q6k_sel(stream, wu, &act_s, &sel, slots, FF, &mut u)
                .unwrap_or_else(|e| panic!("{case}: the up dots: {e}"));
            let (h, g, u) = (
                h.to_host_vec(stream).expect("h"),
                g.to_host_vec(stream).expect("g"),
                u.to_host_vec(stream).expect("u"),
            );
            assert!(
                gpu.take_fault().expect("the fault word").is_none(),
                "{case}"
            );
            for (s, &place) in SEL[..slots].iter().enumerate() {
                for r in s * FF..(s + 1) * FF {
                    if place == HOST {
                        assert_eq!(h[r].to_bits(), SENT.to_bits(), "{case}: host slot {s}");
                        continue;
                    }
                    let want = crate::kquant::act::apply(code, limit, g[r], u[r]);
                    assert!(
                        want.is_finite() && (h[r] - want).abs() <= 2e-6 * (1.0 + want.abs()),
                        "{case}: slot {s} row {}: kernel {} against the rule over the two dots {want}",
                        r - s * FF,
                        h[r]
                    );
                }
            }
        }
        // An id past the stack: fault and NaN, the other slot untouched.
        let bad = DeviceBuffer::from_host(stream, &[N_CARD as u32 + 5, 1]).expect("the places");
        let normed_host: Vec<f32> = rows_of(0);
        let normed = DeviceBuffer::from_host(stream, &normed_host).expect("the normed row");
        let mut act_x = Q8Act::with_tier_cols(stream, 1, N).expect("act_x");
        gpu.enqueue_quantize_q8_1_cols(&normed, &mut act_x, 1, 0)
            .expect("q8_1");
        let mut h = DeviceBuffer::from_host(stream, &vec![SENT; 2 * FF]).expect("h");
        let a = GateUpAct {
            wg,
            wu,
            act: &act_x,
            sel: &bad,
            n_slots: 2,
            rows_per_expert: FF,
            slots_per_col: 2,
            rule: Act::SiluMul,
        };
        q6.enqueue_gate_up(stream, &a, gpu.unlabelled_sink(), &mut h)
            .expect("the launch");
        let h = h.to_host_vec(stream).expect("h");
        let fault = gpu.take_fault().expect("the fault word");
        assert!(
            fault.is_some_and(|f| f.code == FaultSite::ExpertId as u32 && f.layer == LAYER_NONE),
            "an id past the stack raises ExpertId, got {fault:?}"
        );
        assert!(
            h[..FF].iter().all(|v| v.is_nan()),
            "the bad slot's rows are NaN"
        );
        assert!(
            h[FF..].iter().all(|v| v.is_finite() && *v != SENT),
            "the good slot is written"
        );
    }

    #[test]
    #[ignore = "needs a CUDA card"]
    fn hw_gate_up_sums_fault_before_activation() {
        use crate::fault::{Fault, FaultSite, LAYER_NONE};
        use crate::iq_sel::IqGateUp;
        use crate::kquant::{
            EntryPlanes, GateUpAt, KquantTileKernels, TileGather, TileTable, TiledGateUpAct,
        };
        const K: usize = 256;
        const ROWS: usize = 8;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let sink = gpu.unlabelled_sink();
        let kernels = QuantSelKernels::load(gpu.context(), gpu.fault_word()).expect("kernels");
        let tiles = KquantTileKernels::load(gpu.context(), gpu.fault_word()).expect("tiles");
        let x = DeviceBuffer::from_host(stream, &[1e38f32; K]).expect("x");
        let mut act = Q8Act::with_k(stream, 1, K).expect("act");
        gpu.enqueue_quantize_q8_1(&x, &mut act).expect("quantize");
        let sel = DeviceBuffer::from_host(stream, &[0u32]).expect("sel");
        let start = DeviceBuffer::from_host(stream, &[0u32, 1]).expect("start");
        let mut table_tiles =
            DeviceBuffer::zeroed(stream, crate::q4k_sel::tile_cap(1, 1) + 1).expect("tiles");
        gpu.q4k_sel()
            .enqueue_grouped_tiles(stream, &start, 1, 1, sink, &mut table_tiles)
            .expect("tile table");
        let table = || TileTable {
            order: &sel,
            start: &start,
            tiles: &table_tiles,
            n_experts: 1,
            n_slots: 1,
        };
        let mut planes = EntryPlanes::new(stream, 1, K).expect("planes");
        tiles
            .enqueue_card_gather(
                stream,
                &TileGather {
                    x: &act,
                    cols: 1,
                    slots_per_col: 1,
                    table: table(),
                },
                sink,
                &mut planes,
            )
            .expect("gather");
        assert_eq!(gpu.take_fault().expect("input fault"), None);
        let mut failures = Vec::new();
        for ty in [
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q8_0,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ1_S,
            GgmlType::IQ1_M,
            GgmlType::Q1_0,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
            GgmlType::IQ4_XS,
        ] {
            let mut bytes = stack_bytes(ty, ROWS, K, 42);
            let bb = ty.type_size().expect("block bytes") as usize;
            for block in bytes.chunks_exact_mut(bb) {
                put_d(ty, block, 0x7bff);
            }
            let up = words_of(&bytes, ROWS);
            let gate = vec![0u32; up.len()];
            let wg = DeviceTensor::upload(stream, &gate, ROWS, gate.len() / ROWS).expect("gate");
            let wu = DeviceTensor::upload(stream, &up, ROWS, up.len() / ROWS).expect("up");
            let arena = DeviceBuffer::from_host(stream, &[gate, up].concat()).expect("arena");
            let offs = DeviceBuffer::from_host(stream, &[0u64, (bytes.len() / 4) as u64, 0])
                .expect("offsets");
            let modes: &[&str] = match ty {
                GgmlType::Q4_K => &["sel", "sel_gate", "arena", "tiles"],
                GgmlType::Q5_K => &["sel", "arena", "tiles"],
                _ => &["sel"],
            };
            let rules = [
                Act::SwigluClamp { limit: 7.0 },
                Act::SwigluOai {
                    alpha: crate::kquant::act::SWIGLU_OAI_ALPHA,
                    limit: 7.0,
                },
            ];
            for (&mode, rule) in modes.iter().flat_map(|m| rules.map(|r| (m, r))) {
                let (gate, up) = if mode == "sel_gate" {
                    (&wu, &wg)
                } else {
                    (&wg, &wu)
                };
                let mut h = DeviceBuffer::zeroed(stream, ROWS).expect("h");
                let a = GateUpAct {
                    wg: gate,
                    wu: up,
                    act: &act,
                    sel: &sel,
                    n_slots: 1,
                    rows_per_expert: ROWS,
                    slots_per_col: 1,
                    rule,
                };
                match mode {
                    "arena" => {
                        let a = GateUpAt {
                            arena: &arena,
                            offs: &offs,
                            act: &act,
                            n_slots: 1,
                            rows_per_expert: ROWS,
                            slots_per_col: 1,
                            rule,
                        };
                        match ty {
                            GgmlType::Q4_K => {
                                kernels.enqueue_gate_up_q4k_at(stream, &a, sink, &mut h)
                            }
                            _ => kernels.enqueue_gate_up_q5k_at(stream, &a, sink, &mut h),
                        }
                    }
                    "tiles" => tiles.enqueue_gate_up_tiles(
                        stream,
                        ty,
                        &TiledGateUpAct {
                            wg: &wg,
                            wu: &wu,
                            act: &planes,
                            table: table(),
                            rows_per_expert: ROWS,
                            rule,
                        },
                        sink,
                        &mut h,
                    ),
                    _ => match ty {
                        GgmlType::Q4_K => kernels.enqueue_gate_up_q4k(stream, &a, sink, &mut h),
                        GgmlType::Q5_K => kernels.enqueue_gate_up_q5k(stream, &a, sink, &mut h),
                        GgmlType::Q8_0 => kernels.enqueue_gate_up_q8_0(stream, &a, sink, &mut h),
                        _ => kernels.enqueue_gate_up(
                            stream,
                            &IqGateUp {
                                ty,
                                wg: &wg,
                                wu: &wu,
                                act: &act,
                                sel: &sel,
                                n_slots: 1,
                                rows_per_expert: ROWS,
                                slots_per_col: 1,
                                rule,
                            },
                            sink,
                            &mut h,
                        ),
                    },
                }
                .expect("gate up");
                let fault = gpu.take_fault().expect("fault");
                let rows = h.to_host_vec(stream).expect("rows");
                let ok = fault == Some(Fault::at(LAYER_NONE, FaultSite::F32Product))
                    && rows.iter().all(|v| v.is_nan());
                println!(
                    "{ty:?} {mode} {rule:?}: fault={fault:?} nan={} {ok}",
                    rows.iter().filter(|v| v.is_nan()).count()
                );
                if !ok {
                    failures.push(format!("{ty:?} {mode} {rule:?}: {fault:?} {rows:?}"));
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// An NVFP4 stack of `N_CARD` experts of `rows` rows of `k` values in its
    /// planes, random codes under small UE4M3 scale bytes, and a scale an
    /// expert that differs between experts, filed as derived weight `name`.
    fn nvfp4_stack(gpu: &Gpu, w: &mut Weights, name: &str, rows: usize, k: usize, seed: u64) {
        let mut state = seed;
        let mut bytes = vec![0u8; N_CARD * rows * k / 64 * 36];
        for b in bytes.as_chunks_mut::<36>().0 {
            for (i, v) in b.iter_mut().enumerate() {
                let r = u8::try_from(next(&mut state) & 0xff).expect("a byte");
                *v = if i < 4 { 0x30 | (r & 0x0f) } else { r };
            }
        }
        let p = crate::mxfp4::repack::<crate::mxfp4::Nvfp4>(&bytes, N_CARD * rows, k)
            .expect("the planes");
        let scales: Vec<f32> = (0..N_CARD).map(|e| 0.75 + 0.125 * e as f32).collect();
        let stream = gpu.stream();
        let stack = DevWeight::Nvfp4Stack {
            qs: DeviceTensor::upload(stream, &p.qs, N_CARD * rows, k / 8).expect("qs"),
            e: DeviceTensor::upload(stream, &p.e, N_CARD * rows, k / 64).expect("e"),
            scales: DeviceTensor::upload(stream, &scales, N_CARD, 1).expect("the scales"),
            k,
        };
        w.insert_derived(name.to_owned(), stack)
            .expect("a free derived name");
    }

    /// The leg's NVFP4 arms against the launches the table names, run by hand
    /// on buffers of exactly the run's slots: the gate·up over a `Q8Act`, the
    /// down over the 32-value form of buffers that hold both forms (a load
    /// whose layers' downs read either), for a run of every token the buffers
    /// hold and of fewer. A slot the card serves holds a
    /// finite value the run wrote, a host slot what it held, and the rows are
    /// the hand launches' bit for bit; the up and down stacks the leg holds in
    /// planes are the relu² form's as well, of the shape's rows and widths.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_leg_runs_the_nvfp4_arms_as_their_sel_launches() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let leg = CardLeg::load(&gpu).expect("the leg");
        let nv = Nvfp4SelKernels::load(gpu.context(), gpu.fault_word()).expect("the nvfp4 module");
        let mut w = weights(&gpu, SHAPE, &[]);
        let names = ["derived.gate_nv", "derived.up_nv", "derived.down_nv"];
        nvfp4_stack(&gpu, &mut w, names[0], FF, N, 0x11);
        nvfp4_stack(&gpu, &mut w, names[1], FF, N, 0x22);
        nvfp4_stack(&gpu, &mut w, names[2], N, FF, 0x33);
        let stacks = LegStacks::of(&w, names).expect("the stacks");
        stacks.check(N_CARD, SHAPE).expect("the stacks' shape");
        Relu2Stacks::of(&w, [names[1], names[2]])
            .expect("the relu² form's stacks")
            .check(N_CARD, SHAPE)
            .expect("the relu² stacks' shape");
        // A prompt walk's route GEMM reads a resident NVFP4 stack as its planes.
        let (ty, stack) = StackW::resident(WHAT, &w, names[1]).expect("a resident NVFP4 stack");
        assert_eq!(ty, GgmlType::NVFP4);
        assert!(
            matches!(
                stack.route(ty),
                Some(RouteW::Blocks32(Gemm32Weight::Nvfp4Planes(_)))
            ),
            "the 32-value GEMM reads an NVFP4 stack as its planes"
        );
        let host_normed: Vec<f32> = (0..CAP * N)
            .map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let normed = DeviceBuffer::from_host(stream, &host_normed).expect("the normed rows");
        let sel = DeviceBuffer::from_host(stream, &SEL).expect("the places");
        let rule = Act::SwigluClamp { limit: 7.0 };
        let mut bufs = LegBufs::for_downs(stream, SHAPE, BOTH).expect("the leg's buffers");
        let plane = |name: &str| w.nvfp4_stack(WHAT, name).expect("a resident stack");
        for m in [CAP, CAP - 1] {
            let case = format!("NVFP4, {m} tokens");
            let slots = m * SPC;
            bufs.down
                .copy_from_host(stream, &vec![SENT; CAP * SPC * N])
                .expect("the sentinel");
            let run = LegRun {
                layer: 0,
                stacks: &stacks,
                normed: &normed,
                m,
                sel: &sel,
                n_card: N_CARD,
                rule,
            };
            leg.enqueue(&gpu, &mut bufs, &run, None)
                .unwrap_or_else(|e| panic!("{case}: the leg: {e}"));

            let mut act_x = Q8Act::with_tier_cols(stream, m, N).expect("act_x");
            let mut h = DeviceBuffer::<f32>::zeroed(stream, slots * FF).expect("h");
            let mut act_h = Q8Blocks32::with_slots(stream, FF, slots).expect("act_h");
            let mut want =
                DeviceBuffer::from_host(stream, &vec![SENT; slots * N]).expect("the rows");
            let sink = gpu.layer_sink(0).expect("a sink");
            gpu.enqueue_quantize_q8_1_cols(&normed, &mut act_x, m, 0)
                .expect("q8_1");
            let a = Nvfp4GateUp {
                gate: plane(names[0]),
                up: plane(names[1]),
                act: &act_x,
                sel: &sel,
                n_slots: slots,
                rows_per_expert: FF,
                slots_per_col: SPC,
                rule,
            };
            nv.enqueue_gate_up(stream, &a, sink, &mut h)
                .unwrap_or_else(|e| panic!("{case}: the gate·up: {e}"));
            let q = QuantSel {
                x: &h,
                cols: 0..slots,
                sel: &sel,
                n_card: N_CARD,
            };
            gpu.q5()
                .enqueue_quantize_q8_sel(stream, &q, &mut act_h, sink)
                .unwrap_or_else(|e| panic!("{case}: the quantizer: {e}"));
            let d = Nvfp4Down {
                w: plane(names[2]),
                act: &act_h,
                sel: &sel,
                n_slots: slots,
                rows_per_expert: N,
                slots_per_col: SPC,
            };
            nv.enqueue_sel32(stream, &d, sink, &mut want)
                .unwrap_or_else(|e| panic!("{case}: the down: {e}"));

            let want = want.to_host_vec(stream).expect("the hand rows");
            let got = bufs.down.to_host_vec(stream).expect("the leg's rows");
            assert!(
                gpu.take_fault().expect("the fault word").is_none(),
                "{case}"
            );
            assert_hand_rows(&case, &got, &want);
        }
    }

    /// Tokens the wide test's buffers hold: more than a warp's 32 columns.
    const WIDE_CAP: usize = 40;
    /// The wide test's normed width: ten super-blocks, so the last group of
    /// four in each column's q8_1 planes is partial.
    const WIDE_N: usize = 2560;
    /// The wide test's routed width: five super-blocks and forty 32-value
    /// blocks, a partial last group in both forms of the down's activation.
    const WIDE_FF: usize = 1280;
    /// The shape of the wide test's buffers.
    const WIDE_SHAPE: LegShape = LegShape {
        cap: WIDE_CAP,
        slots_per_col: SPC,
        n: WIDE_N,
        ff: WIDE_FF,
    };
    /// The tokens of the wide test's runs: one, one past a group of eight
    /// columns, and the buffers' cap.
    const WIDE_RUNS: [usize; 3] = [1, 9, WIDE_CAP];
    /// The wide test's cases, `(gate·up type, down type)`: the types of
    /// `kernels::card_gate_up_runs` each as a gate·up beside a down of its own
    /// type, then the 32-value downs and the Q6_K and Q3_K downs
    /// (`kernels::card_down_runs`) beside a gate·up of another.
    // PIN(2026-10-22): Q6_K joined `card_down_runs`, so the cases gain a Q5_K
    // gate·up over a Q6_K down. The set was the ten rows without that pair.
    // PIN(2026-10-23): IQ2_XXS joins both sets with its gate·up (`iq2_xxs_gate_up_sel`)
    // and down (`iq2_xxs_gemv_sel`); the set was the eleven rows without its
    // own-type pair.
    // PIN(2026-10-25): IQ2_S, IQ1_S and IQ1_M join both sets with their `_sel` gate·up and
    // down; the set was the twelve rows without their own-type pairs.
    // PIN(2026-11-14): Q2_0 joined `card_down_runs` (`q2_0_gemv_sel32`, a 32-value down), so the
    // cases gain an IQ4_XS gate·up over a Q2_0 down, the pair a Dynamic V3.1 low-bit file holds; the
    // set was the fifteen rows without it.
    // PIN(2026-12-24): Q3_K joined `card_down_runs` (`q3k_down_sel`), so the cases gain an IQ2_XXS
    // gate·up over a Q3_K down, the pair of GLM-5.4's experts; the set was the sixteen rows without it.
    // PIN(2026-12-31): Q1_0 and Q2_K join both sets with their `_sel` gate·up and down, and Q3_K
    // (`q3k_gate_up_sel`) and Q2_0 (`q2_0_gate_up_sel`, over the 128-value form beside its 32-value
    // down) the gate·up set; the set was the seventeen rows without their own-type pairs.
    const WIDE_CASES: [(GgmlType, GgmlType); 21] = [
        (GgmlType::Q4_K, GgmlType::Q4_K),
        (GgmlType::Q5_K, GgmlType::Q5_K),
        (GgmlType::MXFP4, GgmlType::MXFP4),
        (GgmlType::IQ2_XXS, GgmlType::IQ2_XXS),
        (GgmlType::IQ2_XS, GgmlType::IQ2_XS),
        (GgmlType::IQ2_S, GgmlType::IQ2_S),
        (GgmlType::IQ1_S, GgmlType::IQ1_S),
        (GgmlType::IQ1_M, GgmlType::IQ1_M),
        (GgmlType::Q1_0, GgmlType::Q1_0),
        (GgmlType::Q2_K, GgmlType::Q2_K),
        (GgmlType::Q3_K, GgmlType::Q3_K),
        (GgmlType::Q2_0, GgmlType::Q2_0),
        (GgmlType::IQ3_XXS, GgmlType::IQ3_XXS),
        (GgmlType::IQ3_S, GgmlType::IQ3_S),
        (GgmlType::IQ4_XS, GgmlType::IQ4_XS),
        (GgmlType::Q4_K, GgmlType::Q5_1),
        (GgmlType::Q5_K, GgmlType::Q8_0),
        (GgmlType::IQ4_XS, GgmlType::IQ4_NL),
        (GgmlType::Q5_K, GgmlType::Q6_K),
        (GgmlType::IQ4_XS, GgmlType::Q2_0),
        (GgmlType::IQ2_XXS, GgmlType::Q3_K),
    ];
    /// The wide test's case of a stack in its planes (`kernels::card_planes_runs`):
    /// NVFP4, whose runs of more than one token run each expert's rows on the
    /// warp of the first slot that names it, for every slot that names it.
    const WIDE_PLANES: [(GgmlType, GgmlType); 1] = [(GgmlType::NVFP4, GgmlType::NVFP4)];

    /// Token `t`'s normed row: a function of `t` alone, so a column holds the
    /// same values at every `m`.
    fn wide_row(t: usize) -> Vec<f32> {
        row_of(t, WIDE_N)
    }

    /// Token `t`'s normed row of `n` values, a function of `t` alone.
    fn row_of(t: usize, n: usize) -> Vec<f32> {
        let mut state = (t as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (0..n)
            .map(|_| ((next(&mut state) >> 33) % 2001) as f32 / 1000.0 - 1.0)
            .collect()
    }

    /// Token `t`'s places, a function of `t` alone: slot `j` serves expert
    /// `(j + t) % N_CARD`, but the slot `(3t + 1) % SPC`, which the card does
    /// not serve. A run of any `m` therefore mixes duplicates (seven expert
    /// slots of four experts a token), every card expert and host slots.
    fn wide_places(t: usize) -> [u32; SPC] {
        places_of(t)
    }

    /// [`wide_places`] for tokens of `S` slots.
    fn places_of<const S: usize>(t: usize) -> [u32; S] {
        std::array::from_fn(|j| {
            if j == (3 * t + 1) % S {
                HOST
            } else {
                ((j + t) % N_CARD) as u32
            }
        })
    }

    /// `sel` repeats a card expert, names every card expert, and holds a slot
    /// the card does not serve.
    fn mixes(sel: &[u32]) -> bool {
        let mut seen = [0usize; N_CARD];
        for &place in sel {
            if let Some(count) = seen.get_mut(place as usize) {
                *count += 1;
            }
        }
        seen.iter().all(|&c| c > 0) && seen.iter().any(|&c| c > 1) && sel.contains(&HOST)
    }

    /// What a run's rows of one slot must hold: a host slot's are the
    /// sentinel, a card slot's are finite, not the sentinel and not all zero.
    fn slot_state(rows: &[f32], place: u32) -> Result<(), &'static str> {
        if place == HOST {
            if rows.iter().all(|v| *v == SENT) {
                return Ok(());
            }
            return Err("a host slot was written");
        }
        if !rows.iter().all(|v| v.is_finite() && *v != SENT) {
            return Err("a card slot holds no finite row the run wrote");
        }
        if rows.iter().all(|v| *v == 0.0) {
            return Err("a card slot's rows are all zero");
        }
        Ok(())
    }

    fn assert_hand_rows(case: &str, got: &[f32], want: &[f32]) {
        for (s, &place) in SEL[..want.len() / N].iter().enumerate() {
            let rows = s * N..(s + 1) * N;
            slot_state(&got[rows.clone()], place)
                .unwrap_or_else(|why| panic!("{case}: slot {s} (place {place}): {why}"));
            if let Some(r) = rows
                .clone()
                .find(|&r| got[r].to_bits() != want[r].to_bits())
            {
                panic!(
                    "{case}: slot {s} row {}: leg {:#010x}, hand {:#010x}",
                    r - rows.start,
                    got[r].to_bits(),
                    want[r].to_bits()
                );
            }
        }
        assert!(
            got[want.len()..].iter().all(|v| *v == SENT),
            "{case}: the leg wrote past its run's slots"
        );
    }

    /// The down rows of a run of the first `m` tokens of `normed` against
    /// `sel` in `bufs`, filled with the sentinel before it, synchronized and
    /// fault-free.
    fn leg_rows(
        gpu: &Gpu,
        leg: &CardLeg,
        bufs: &mut LegBufs,
        stacks: &LegStacks<'_>,
        normed: &DeviceBuffer<f32>,
        sel: &DeviceBuffer<u32>,
        m: usize,
    ) -> Vec<f32> {
        let stream = gpu.stream();
        let LegShape {
            cap,
            slots_per_col,
            n,
            ..
        } = bufs.shape();
        bufs.down
            .copy_from_host(stream, &vec![SENT; cap * slots_per_col * n])
            .expect("the sentinel");
        let run = LegRun {
            layer: 0,
            stacks,
            normed,
            m,
            sel,
            n_card: N_CARD,
            rule: Act::SiluMul,
        };
        leg.enqueue(gpu, bufs, &run, None)
            .unwrap_or_else(|e| panic!("a run of {m} tokens: the leg: {e}"));
        let rows = bufs.down.to_host_vec(stream).expect("the leg's rows");
        assert!(
            gpu.take_fault().expect("the fault word").is_none(),
            "a run of {m} tokens raised a fault"
        );
        rows
    }

    /// A slot's rows are what a one-token run writes for it, whatever `m`
    /// (the module doc), for every type [`kernels::card_gate_up_runs`] and
    /// [`kernels::card_down_runs`] admit, in twenty-one cases (`WIDE_CASES`), and for
    /// NVFP4's planes (`WIDE_PLANES`). Runs of
    /// `m` in `WIDE_RUNS` tokens of eight slots go through fresh buffers of
    /// `WIDE_CAP` tokens, so the run's columns beyond the eighth, and beyond a
    /// warp's 32, are read through the leg's own quantize steps and buffers;
    /// the places and rows are functions of the token, so the same token holds
    /// the same slots in every run. The oracle is the leg's own run of that one
    /// token in buffers of one token and its down's one form; the runs' buffers
    /// hold both forms ([`LegBufs::for_downs`]), so each down reads the columns
    /// of its own form beside the other's. Each card slot's rows must equal its
    /// oracle's bit for bit, a host slot must keep its sentinel, and nothing
    /// past the run's slots may be written. Every case and `m` is judged, and
    /// the failures are listed together, each naming the slot and its column.
    ///
    /// The K-quant test above holds the leg's Q4_K and Q5_K arms to the launches
    /// the table names at one `m`; this one holds each arm's slots to the
    /// one-token run across `m`. For the types whose runs read an expert once
    /// (`kquant::cols`) the slots after an expert's first are the ones at
    /// stake: a walk that keeps the first slot's column, or that stops after
    /// it, fails here on a slot whose place an earlier slot already names.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_leg_writes_each_slots_one_token_rows_at_any_m() {
        let ids = |tys: Vec<GgmlType>| {
            let mut ids: Vec<u32> = tys.into_iter().map(GgmlType::as_u32).collect();
            ids.sort_unstable();
            ids.dedup();
            ids
        };
        let admitted = |runs: fn(GgmlType) -> bool| {
            ids((0..64)
                .map(GgmlType::from_u32)
                .filter(|&ty| runs(ty))
                .collect())
        };
        assert_eq!(
            ids(WIDE_CASES.iter().map(|c| c.0).collect()),
            admitted(kernels::card_gate_up_runs),
            "the cases' gate·up types are not the types the leg admits"
        );
        assert_eq!(
            ids(WIDE_CASES.iter().map(|c| c.1).collect()),
            admitted(kernels::card_down_runs),
            "the cases' down types are not the types the leg admits"
        );
        let sel_all: Vec<u32> = (0..WIDE_CAP).flat_map(wide_places).collect();
        for m in WIDE_RUNS {
            assert!(
                mixes(&sel_all[..m * SPC]),
                "the places of {m} tokens must mix duplicates, every card expert and host slots"
            );
        }

        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let mut leg = CardLeg::load(&gpu).expect("the leg");
        let mut tys: Vec<GgmlType> = WIDE_CASES.iter().flat_map(|&(g, d)| [g, d]).collect();
        tys.sort_by_key(|ty| ty.as_u32());
        tys.dedup();
        let mut w = weights(&gpu, WIDE_SHAPE, &tys);
        for (gu, _) in WIDE_PLANES {
            assert!(kernels::card_planes_runs(gu), "{gu} is not a planes type");
            for (role, rows, k, seed) in [
                ("gate", WIDE_FF, WIDE_N, 0x41),
                ("up", WIDE_FF, WIDE_N, 0x42),
                ("down", WIDE_N, WIDE_FF, 0x43),
            ] {
                nvfp4_stack(&gpu, &mut w, &stack_name(role, gu), rows, k, seed);
            }
        }
        let host_normed: Vec<f32> = (0..WIDE_CAP).flat_map(wide_row).collect();
        let normed = DeviceBuffer::from_host(stream, &host_normed).expect("the normed rows");
        let sel = DeviceBuffer::from_host(stream, &sel_all).expect("the places");
        let one = LegShape {
            cap: 1,
            ..WIDE_SHAPE
        };

        let mut failures = Vec::new();
        for (gu, dn) in WIDE_CASES.into_iter().chain(WIDE_PLANES) {
            let names = [
                stack_name("gate", gu),
                stack_name("up", gu),
                stack_name("down", dn),
            ];
            let stacks = LegStacks::of(&w, [&names[0], &names[1], &names[2]]).expect("the stacks");
            stacks.check(N_CARD, WIDE_SHAPE).expect("the stacks' shape");
            let form = kernels::down(dn).expect("the down's entry").1;
            let mut one_bufs = LegBufs::for_down(stream, one, form).expect("one token's buffers");
            let oracle: Vec<Vec<f32>> = (0..WIDE_CAP)
                .map(|t| {
                    let row = DeviceBuffer::from_host(stream, &wide_row(t)).expect("a normed row");
                    let places = wide_places(t);
                    let sel_t = DeviceBuffer::from_host(stream, &places).expect("a token's places");
                    let rows = leg_rows(&gpu, &leg, &mut one_bufs, &stacks, &row, &sel_t, 1);
                    for (j, &place) in places.iter().enumerate() {
                        if let Err(why) = slot_state(&rows[j * WIDE_N..(j + 1) * WIDE_N], place) {
                            panic!("{gu}/{dn}: the one-token run of token {t}, slot {j}: {why}");
                        }
                    }
                    rows
                })
                .collect();

            for (read_once, m) in [true, false]
                .into_iter()
                .flat_map(|once| WIDE_RUNS.map(|m| (once, m)))
            {
                leg.read_once = read_once;
                let mut bufs = LegBufs::for_downs(stream, WIDE_SHAPE, BOTH).expect("the buffers");
                let got = leg_rows(&gpu, &leg, &mut bufs, &stacks, &normed, &sel, m);
                let slots = m * SPC;
                let mut bad = Vec::new();
                for (s, &place) in sel_all[..slots].iter().enumerate() {
                    let (token, j) = (s / SPC, s % SPC);
                    let got_rows = &got[s * WIDE_N..(s + 1) * WIDE_N];
                    let want_rows = &oracle[token][j * WIDE_N..(j + 1) * WIDE_N];
                    let first_diff = (0..WIDE_N)
                        .find(|&r| got_rows[r].to_bits() != want_rows[r].to_bits())
                        .map(|r| {
                            format!(
                                "row {r}: {:#010x}, the one-token run's {:#010x}",
                                got_rows[r].to_bits(),
                                want_rows[r].to_bits()
                            )
                        });
                    let why = match slot_state(got_rows, place) {
                        Err(why) => Some(why.to_string()),
                        Ok(()) => first_diff,
                    };
                    if let Some(why) = why {
                        let at = match place {
                            HOST => "host".to_string(),
                            expert => format!("expert {expert}"),
                        };
                        bad.push(format!("slot {s} (column {token}, {at}): {why}"));
                    }
                }
                if got[slots * WIDE_N..].iter().any(|v| *v != SENT) {
                    bad.push("the run wrote past its slots".to_string());
                }
                let verdict = if bad.is_empty() { "ok" } else { "FAIL" };
                println!(
                    "leg_wide[gate·up {gu}, down {dn}, m = {m}, read once {read_once}] {verdict}"
                );
                if let Some(first) = bad.first() {
                    failures.push(format!(
                        "gate·up {gu}, down {dn}, m = {m}, read once {read_once}: {} of {slots} \
                         slots; first: {first}",
                        bad.len()
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "\n{}", failures.join("\n"));
    }

    /// The buffers of each activation form hold the bytes [`leg_bytes_for`]
    /// counts for their shape, and buffers of both forms the bytes
    /// [`kernels::leg_bytes`] counts for the pair: each form's columns beside
    /// one set of the rest.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_buffers_hold_the_counted_bytes_of_each_form() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let shape = SHAPE;
        for form in [DownAct::Q8Act, DownAct::Q8Blocks32] {
            let bufs = LegBufs::for_down(gpu.stream(), shape, form).expect("the buffers");
            assert_eq!(bufs.bytes(), leg_bytes_for(shape, form), "{form:?}");
        }
        let bufs = LegBufs::new(gpu.stream(), shape).expect("the buffers");
        assert_eq!(bufs.bytes(), leg_bytes(shape));
        let both = LegBufs::for_downs(gpu.stream(), shape, BOTH).expect("the buffers");
        let b32_cols = kernels::q8_blocks32_bytes((CAP * SPC) as u64, FF as u64);
        assert_eq!(both.bytes() as u64, leg_bytes(shape) as u64 + b32_cols);
        assert_eq!(
            both.bytes() as u64,
            kernels::leg_bytes(CAP as u64, SPC as u64, N as u64, FF as u64, BOTH)
        );
    }

    /// A stack routes by the GEMM entry the kernel table names for its type
    /// (`kernels::gemm`): a K-quant's or an i-quant's words through the
    /// grouped GEMM in the type that GEMM decodes (`GemmWeight::from_ggml`),
    /// the file's Q8_0, Q5_1 and IQ4_NL blocks, a Q5_0 stack's packed words and
    /// NVFP4's planes through the 32-value GEMM in their own weights; a stack
    /// in the other form, and a type the table names no GEMM for, has no route.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_stack_routes_by_the_tables_gemm_entry() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let qs = DeviceTensor::upload(stream, &[0u32; 4], 1, 4).expect("the words");
        let e = DeviceTensor::upload(stream, &[0u32], 1, 1).expect("the exponents");
        let scales = DeviceTensor::upload(stream, &[1.0f32], 1, 1).expect("the scales");
        let planes = StackW::Nvfp4(Nvfp4Stack {
            qs: &qs,
            e: &e,
            scales: &scales,
        });
        let words = StackW::Words(&qs);
        // PIN(2026-10-21): IQ2_XXS's words join the grouped routes with the
        // table's GEMM row for the type (`gemm_iq2xxs`).
        // PIN(2026-10-22): IQ3_S's words join them with its row (`gemm_iq3s`).
        for ty in [
            GgmlType::Q1_0,
            GgmlType::Q2_K,
            GgmlType::Q3_K,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::IQ2_XXS,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
            GgmlType::IQ4_XS,
        ] {
            let want = GemmWeight::from_ggml(ty).expect("a type the grouped GEMM decodes");
            assert!(
                matches!(words.route(ty), Some(RouteW::Grouped(t, _)) if t == want),
                "{ty}"
            );
            assert!(planes.route(ty).is_none(), "{ty} in planes");
        }
        fn blocks32(st: StackW<'_>, ty: GgmlType) -> Option<Gemm32Weight<'_>> {
            match st.route(ty) {
                Some(RouteW::Blocks32(w)) => Some(w),
                Some(RouteW::Grouped(..)) | None => None,
            }
        }
        assert!(matches!(
            blocks32(words, GgmlType::Q8_0),
            Some(Gemm32Weight::Q8_0File(_))
        ));
        assert!(matches!(
            blocks32(words, GgmlType::Q5_1),
            Some(Gemm32Weight::Q5_1File(_))
        ));
        // PIN(2026-10-22): a Q5_0 stack's packed words join the 32-value
        // routes with the table's GEMM row for the type (`gemm_q5_0p`); the
        // file's blocks as words have no route.
        assert!(matches!(
            blocks32(StackW::Q5_0(&qs), GgmlType::Q5_0),
            Some(Gemm32Weight::Q5_0Packed(_))
        ));
        assert!(words.route(GgmlType::Q5_0).is_none(), "Q5_0 as words");
        assert!(matches!(
            blocks32(words, GgmlType::IQ4_NL),
            Some(Gemm32Weight::Iq4NlFile(_))
        ));
        assert!(matches!(
            blocks32(words, GgmlType::Q2_0),
            Some(Gemm32Weight::Q2_0File(_))
        ));
        assert!(matches!(
            blocks32(planes, GgmlType::NVFP4),
            Some(Gemm32Weight::Nvfp4Planes(_))
        ));
        for ty in [
            GgmlType::Q8_0,
            GgmlType::Q5_1,
            GgmlType::IQ4_NL,
            GgmlType::Q2_0,
        ] {
            assert!(planes.route(ty).is_none(), "{ty} in planes");
        }
        assert!(words.route(GgmlType::NVFP4).is_none(), "NVFP4 as words");
        for ty in [GgmlType::MXFP4, GgmlType::F32] {
            assert!(kernels::gemm(ty).is_none(), "{ty} has a GEMM row");
            assert!(words.route(ty).is_none(), "{ty}");
        }
    }

    /// A run whose down entry reads the other activation form than the
    /// buffers hold is refused by name before the first launch (the down's
    /// rows stay as they were), and [`CardLeg::enqueue_rows`] writes the rows
    /// [`CardLeg::enqueue`] writes into the caller's buffer, leaving the
    /// buffers' own as they were.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_leg_refuses_the_other_form_and_writes_the_callers_rows() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let leg = CardLeg::load(&gpu).expect("the leg");
        let ty = GgmlType::Q4_K;
        let w = weights(&gpu, SHAPE, &[ty, GgmlType::Q5_K]);
        let names = [
            format!("gate_{ty}"),
            format!("up_{ty}"),
            format!("down_{ty}"),
        ];
        let stacks = LegStacks::of(&w, [&names[0], &names[1], &names[2]]).expect("the stacks");
        let host_normed: Vec<f32> = (0..CAP * N)
            .map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let normed = DeviceBuffer::from_host(stream, &host_normed).expect("the normed rows");
        let sel = DeviceBuffer::from_host(stream, &SEL).expect("the places");
        let shape = SHAPE;
        let run = LegRun {
            layer: 0,
            stacks: &stacks,
            normed: &normed,
            m: CAP,
            sel: &sel,
            n_card: N_CARD,
            rule: Act::SiluMul,
        };
        let sentinel = vec![SENT; CAP * SPC * N];

        let mut other = LegBufs::for_down(stream, shape, DownAct::Q8Blocks32).expect("buffers");
        other
            .down
            .copy_from_host(stream, &sentinel)
            .expect("sentinel");
        let refused = leg.enqueue(&gpu, &mut other, &run, None);
        assert!(
            matches!(&refused, Err(GpuError::Shape { what: WHAT, .. })),
            "a Q8Blocks32 buffer for a Q4_K down: {refused:?}"
        );
        let rows = other.down.to_host_vec(stream).expect("the rows");
        assert!(rows.iter().all(|v| *v == SENT), "a refused run wrote rows");

        let mut own = LegBufs::new(stream, shape).expect("buffers");
        own.down
            .copy_from_host(stream, &sentinel)
            .expect("sentinel");
        leg.enqueue(&gpu, &mut own, &run, None).expect("the run");
        let want = own.down.to_host_vec(stream).expect("the rows");
        let mut elsewhere = LegBufs::new(stream, shape).expect("buffers");
        elsewhere
            .down
            .copy_from_host(stream, &sentinel)
            .expect("sentinel");
        let mut mine = DeviceBuffer::from_host(stream, &sentinel).expect("the caller's rows");
        leg.enqueue_rows(&gpu, &mut elsewhere, &run, &mut mine)
            .expect("the run into the caller's rows");
        let got = mine.to_host_vec(stream).expect("the rows");
        assert!(
            gpu.take_fault().expect("the fault word").is_none(),
            "a fault"
        );
        assert!(
            got.iter()
                .zip(&want)
                .all(|(g, w)| g.to_bits() == w.to_bits()),
            "enqueue_rows wrote other rows than enqueue"
        );
        let own_rows = elsewhere.down.to_host_vec(stream).expect("the rows");
        assert!(
            own_rows.iter().all(|v| *v == SENT),
            "enqueue_rows wrote the buffers' own rows"
        );
    }

    /// The relu² tests' normed width and routed width: neither a multiple of
    /// 256 (84 and 58 blocks of 32), the second with a partial last group of
    /// four blocks in the quantizers.
    const R2_N: usize = 2688;
    /// See [`R2_N`].
    const R2_FF: usize = 1856;
    /// Slots a token carries in the relu² tests.
    const R2_SPC: usize = 6;
    /// Tokens the relu² buffers hold: 54 slot columns, more than a warp's 32.
    const R2_CAP: usize = 9;
    /// The shape of the relu² tests' buffers.
    const R2_SHAPE: LegShape = LegShape {
        cap: R2_CAP,
        slots_per_col: R2_SPC,
        n: R2_N,
        ff: R2_FF,
    };
    /// The tokens of the relu² runs: one, a few, and the buffers' cap.
    const R2_RUNS: [usize; 3] = [1, 4, R2_CAP];
    /// The route-GEMM form's largest difference from the `_sel` form, as a fraction of the slot
    /// row's largest output [derived: both forms quantize with one rule and add the same block
    /// terms in another order, ~1e-5 of a row through the up; that moves the clamped square's q8
    /// code of a value lying within it of a rounding edge, ~0.5 a slot at these widths, and one
    /// such step moves a down output by `12 · d_h · d_w`, about 1e-3 of the row's largest at
    /// `R2_SHAPE`]. PIN(2026-12-18): 2^-9, two such steps landing on one output; measured 2.861e-4
    /// (RTX 5090, m 1/4/9), against 1.960e-2 with the clamp dropped from the down's quantizer and
    /// 1.555 with the MXFP4 nibble halves swapped.
    const R2_GEMM_REL: f64 = 1.0 / 512.0;
    /// The relu² cases, `(up type, down type)`: the four 32-value types
    /// `kernels::card_sel32_runs` admits, each in both roles, with the mixes a
    /// real file holds (an IQ4_NL up under an IQ4_NL, a Q8_0 and a Q5_1 down;
    /// a Q5_0 up under a Q5_1 and a Q8_0 down).
    const R2_CASES: [(GgmlType, GgmlType); 8] = [
        (GgmlType::IQ4_NL, GgmlType::IQ4_NL),
        (GgmlType::IQ4_NL, GgmlType::Q8_0),
        (GgmlType::IQ4_NL, GgmlType::Q5_1),
        (GgmlType::Q8_0, GgmlType::Q8_0),
        (GgmlType::Q5_1, GgmlType::Q5_1),
        (GgmlType::Q5_0, GgmlType::Q5_0),
        (GgmlType::Q5_0, GgmlType::Q5_1),
        (GgmlType::Q5_0, GgmlType::Q8_0),
    ];

    /// The launches the relu² form is made of, run by hand on buffers of
    /// exactly the run's slots: the plain quantizer over the rows repeated once
    /// a slot, the up and down `_sel` entries of the type, `elem`'s `relu_sqr`
    /// and the select quantizer.
    struct Hand {
        q51: Q51SelKernels,
        q80: Q80SelKernels,
        iq: QuantSelKernels,
    }

    impl Hand {
        fn load(gpu: &Gpu) -> Hand {
            let (ctx, word) = (gpu.context(), gpu.fault_word());
            Hand {
                q51: Q51SelKernels::load(ctx, word).expect("the q5_1 module"),
                q80: Q80SelKernels::load(ctx, word).expect("the q8_0 module"),
                iq: QuantSelKernels::load(ctx, word).expect("the iq module"),
            }
        }

        /// The `_sel` of the 32-value type `ty` over `act`.
        fn sel32(
            &self,
            gpu: &Gpu,
            (ty, w): (GgmlType, &DeviceTensor<u32>),
            (act, sel): (&Q8Blocks32, &DeviceBuffer<u32>),
            (n_slots, rows_per_expert): (usize, usize),
            y: &mut DeviceBuffer<f32>,
        ) {
            let (stream, sink) = (gpu.stream(), gpu.layer_sink(0).expect("a sink"));
            match ty {
                GgmlType::Q5_0 => {
                    gpu.q5()
                        .enqueue_gemv_q5_0_sel(stream, w, act, sel, n_slots, rows_per_expert, y)
                }
                GgmlType::Q5_1 => {
                    let d = Q51SelDown {
                        w,
                        act,
                        sel,
                        n_slots,
                        rows_per_expert,
                    };
                    self.q51.enqueue_gemv_q5_1_sel(stream, &d, sink, y)
                }
                GgmlType::Q8_0 => {
                    let d = Q80SelDown {
                        w,
                        act,
                        sel,
                        n_slots,
                        rows_per_expert,
                    };
                    self.q80.enqueue_gemv_q8_0_sel32(stream, &d, sink, y)
                }
                GgmlType::IQ4_NL => {
                    let d = IqDown {
                        w,
                        act,
                        sel,
                        n_slots,
                        rows_per_expert,
                    };
                    self.iq.enqueue_down(stream, &d, sink, y)
                }
                other => panic!("no hand launch for {other}"),
            }
            .unwrap_or_else(|e| panic!("the hand {ty} launch: {e}"));
        }

        /// The first `m` tokens of `normed` (host values, `R2_N` a token)
        /// through the whole form: `(act_x, act_h, rows)`, the rows of the
        /// card slots written and the sentinel elsewhere.
        fn run(
            &self,
            gpu: &Gpu,
            w: &Weights,
            names: [&str; 2],
            (up_ty, dn_ty): (GgmlType, GgmlType),
            (normed, sel): (&[f32], &DeviceBuffer<u32>),
            m: usize,
        ) -> (Q8Blocks32, Q8Blocks32, Vec<f32>) {
            let (stream, sink) = (gpu.stream(), gpu.layer_sink(0).expect("a sink"));
            let slots = m * R2_SPC;
            let rep: Vec<f32> = (0..slots)
                .flat_map(|s| normed[(s / R2_SPC) * R2_N..][..R2_N].to_vec())
                .collect();
            let x = DeviceBuffer::from_host(stream, &rep).expect("the repeated rows");
            let mut act_x = Q8Blocks32::with_slots(stream, R2_N, slots).expect("act_x");
            gpu.q5()
                .enqueue_quantize_q8(stream, &x, &mut act_x, sink)
                .expect("the plain quantizer");
            let mut h = DeviceBuffer::<f32>::zeroed(stream, slots * R2_FF).expect("h");
            self.sel32(
                gpu,
                (up_ty, words(w, names[0])),
                (&act_x, sel),
                (slots, R2_FF),
                &mut h,
            );
            let mut sq = DeviceBuffer::<f32>::zeroed(stream, slots * R2_FF).expect("relu²");
            gpu.elem()
                .enqueue_relu_sqr(stream, &h, slots * R2_FF, &mut sq)
                .expect("relu_sqr");
            let mut act_h = Q8Blocks32::with_slots(stream, R2_FF, slots).expect("act_h");
            let q = QuantSel {
                x: &sq,
                cols: 0..slots,
                sel,
                n_card: N_CARD,
            };
            gpu.q5()
                .enqueue_quantize_q8_sel(stream, &q, &mut act_h, sink)
                .expect("the select quantizer");
            let mut down =
                DeviceBuffer::from_host(stream, &vec![SENT; slots * R2_N]).expect("the rows");
            self.sel32(
                gpu,
                (dn_ty, words(w, names[1])),
                (&act_h, sel),
                (slots, R2_N),
                &mut down,
            );
            let rows = down.to_host_vec(stream).expect("the hand rows");
            (act_x, act_h, rows)
        }
    }

    /// The first difference between two quantized activations over the card
    /// slots' columns, named by plane and column, or `None`.
    fn blocks32_diff(
        gpu: &Gpu,
        (got, want): (&Q8Blocks32, &Q8Blocks32),
        places: &[u32],
    ) -> Option<String> {
        let (g, w) = (
            got.readback(gpu.stream()).expect("readback"),
            want.readback(gpu.stream()).expect("readback"),
        );
        let (q_stride, k_blocks) = (got.q_stride(), got.k() / 32);
        for (c, &place) in places.iter().enumerate() {
            if place == HOST {
                continue;
            }
            let q = c * q_stride..(c + 1) * q_stride;
            let b = c * k_blocks..(c + 1) * k_blocks;
            if g.q[q.clone()] != w.q[q] {
                return Some(format!("column {c}: the codes differ"));
            }
            if g.s8[b.clone()] != w.s8[b.clone()] {
                return Some(format!("column {c}: the block sums differ"));
            }
            if let Some(i) = b.clone().find(|&i| g.d8[i].to_bits() != w.d8[i].to_bits()) {
                return Some(format!("column {c}: block {} scale differs", i - b.start));
            }
        }
        None
    }

    /// The relu² form against the launches it is made of, run by hand on
    /// buffers of exactly the run's slots, for every 32-value-block type of both
    /// roles (`R2_CASES`: [`kernels::card_sel32_runs`]'s; the NVFP4 planes' arms
    /// are `hw_the_leg_runs_the_nvfp4_arms_as_their_sel_launches`'s) at
    /// Lightning's widths and `R2_RUNS` tokens of six slots
    /// through buffers of `R2_CAP`: the q8_1 columns after the repeating
    /// quantizer and after the squared-ReLU select quantizer are the plain
    /// quantizer's of the repeated rows and the select quantizer's of
    /// `elem`'s `relu_sqr`, bit for bit; the down rows are the hand launches'
    /// bit for bit and, token by token, the rows a one-token run writes; a
    /// host slot keeps its sentinel; the card sum is the sum entry's over the
    /// leg's own rows; nothing past the run's slots is written.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_relu2_leg_runs_its_launches_as_the_hand_launches() {
        let ids = |tys: Vec<GgmlType>| {
            let mut ids: Vec<u32> = tys.into_iter().map(GgmlType::as_u32).collect();
            ids.sort_unstable();
            ids.dedup();
            ids
        };
        let admitted = ids((0..64)
            .map(GgmlType::from_u32)
            .filter(|&ty| kernels::card_sel32_runs(ty))
            .collect());
        assert_eq!(
            ids(R2_CASES.iter().map(|c| c.0).collect()),
            admitted,
            "the cases' up types are not the types the relu² form admits"
        );
        assert_eq!(
            ids(R2_CASES.iter().map(|c| c.1).collect()),
            admitted,
            "the cases' down types are not the types the relu² form admits"
        );
        let sel_all: Vec<u32> = (0..R2_CAP).flat_map(places_of::<R2_SPC>).collect();
        for m in R2_RUNS {
            assert!(
                mixes(&sel_all[..m * R2_SPC]),
                "the places of {m} tokens must mix duplicates, every card expert and host slots"
            );
        }

        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let (stream, sink) = (gpu.stream(), gpu.layer_sink(0).expect("a sink"));
        let leg = Relu2Leg::load(&gpu).expect("the leg");
        let hand = Hand::load(&gpu);
        let slots_kernels = CardSlotKernels::load(gpu.context()).expect("the sum entries");
        let mut tys: Vec<GgmlType> = R2_CASES.iter().flat_map(|&(u, d)| [u, d]).collect();
        tys.sort_by_key(|ty| ty.as_u32());
        tys.dedup();
        let w = weights_for(&gpu, R2_SHAPE, &tys, |role, ty| {
            role != "gate" && kernels::card_sel32_runs(ty)
        });
        let host_normed: Vec<f32> = (0..R2_CAP).flat_map(|t| row_of(t, R2_N)).collect();
        let normed = DeviceBuffer::from_host(stream, &host_normed).expect("the normed rows");
        let sel = DeviceBuffer::from_host(stream, &sel_all).expect("the places");
        let route: Vec<f32> = (0..R2_CAP * R2_SPC)
            .map(|i| 0.0625 + (i % 7) as f32 / 16.0)
            .collect();
        let route = DeviceBuffer::from_host(stream, &route).expect("the routing weights");
        let one = LegShape { cap: 1, ..R2_SHAPE };

        let mut failures = Vec::new();
        for (up_ty, dn_ty) in R2_CASES {
            let names = [stack_name("up", up_ty), stack_name("down", dn_ty)];
            let stacks = Relu2Stacks::of(&w, [&names[0], &names[1]]).expect("the stacks");
            stacks.check(N_CARD, R2_SHAPE).expect("the stacks' shape");
            let mut one_bufs = Relu2Bufs::new(stream, one).expect("one token's buffers");
            let oracle: Vec<Vec<f32>> = (0..R2_CAP)
                .map(|t| {
                    let row = DeviceBuffer::from_host(stream, &row_of(t, R2_N)).expect("a row");
                    let sel_t = DeviceBuffer::from_host(stream, &places_of::<R2_SPC>(t))
                        .expect("a token's places");
                    one_bufs
                        .down
                        .copy_from_host(stream, &vec![SENT; R2_SPC * R2_N])
                        .expect("the sentinel");
                    let run = Relu2Run {
                        layer: 0,
                        stacks: &stacks,
                        normed: &row,
                        m: 1,
                        sel: &sel_t,
                        n_card: N_CARD,
                    };
                    leg.enqueue(&gpu, &mut one_bufs, &run, None)
                        .unwrap_or_else(|e| panic!("{up_ty}/{dn_ty}: token {t}: {e}"));
                    one_bufs.down.to_host_vec(stream).expect("the rows")
                })
                .collect();

            for m in R2_RUNS {
                let slots = m * R2_SPC;
                let mut bufs = Relu2Bufs::new(stream, R2_SHAPE).expect("the buffers");
                bufs.down
                    .copy_from_host(stream, &vec![SENT; R2_CAP * R2_SPC * R2_N])
                    .expect("the sentinel");
                let mut acc = DeviceBuffer::from_host(stream, &vec![SENT; R2_CAP * R2_N])
                    .expect("the sum's rows");
                let run = Relu2Run {
                    layer: 0,
                    stacks: &stacks,
                    normed: &normed,
                    m,
                    sel: &sel,
                    n_card: N_CARD,
                };
                let sum = LegSum {
                    w: &route,
                    acc: &mut acc,
                };
                leg.enqueue(&gpu, &mut bufs, &run, Some(sum))
                    .unwrap_or_else(|e| panic!("{up_ty}/{dn_ty}, m = {m}: the leg: {e}"));
                let got = bufs.down.to_host_vec(stream).expect("the leg's rows");
                let got_acc = acc.to_host_vec(stream).expect("the leg's sum");
                let (hx, hh, want) = hand.run(
                    &gpu,
                    &w,
                    [&names[0], &names[1]],
                    (up_ty, dn_ty),
                    (&host_normed, &sel),
                    m,
                );
                let mut want_acc = DeviceBuffer::from_host(stream, &vec![SENT; R2_CAP * R2_N])
                    .expect("the sum's rows");
                let a = CardAcc {
                    down: &bufs.down,
                    w: &route,
                    sel: &sel,
                    n: R2_N,
                    m,
                    n_card: N_CARD,
                    n_used: R2_SPC,
                    w_pitch: R2_SPC,
                    fault: sink,
                };
                slots_kernels
                    .enqueue_card_acc(stream, &a, &mut want_acc)
                    .expect("the hand sum");
                let want_acc = want_acc.to_host_vec(stream).expect("the hand sum");
                let faulted = gpu.take_fault().expect("the fault word");

                let mut bad = Vec::new();
                if let Some(f) = faulted {
                    bad.push(format!("the run raised {f:?}"));
                }
                let places = &sel_all[..slots];
                if let Some(d) = blocks32_diff(&gpu, (&bufs.act_x, &hx), places) {
                    bad.push(format!("the repeated q8_1 columns: {d}"));
                }
                if let Some(d) = blocks32_diff(&gpu, (&bufs.act_h, &hh), places) {
                    bad.push(format!("the relu² q8_1 columns: {d}"));
                }
                for (s, &place) in places.iter().enumerate() {
                    let (token, j) = (s / R2_SPC, s % R2_SPC);
                    let rows = s * R2_N..(s + 1) * R2_N;
                    if let Err(why) = slot_state(&got[rows.clone()], place) {
                        bad.push(format!("slot {s} (token {token}): {why}"));
                        continue;
                    }
                    let one_token = &oracle[token][j * R2_N..(j + 1) * R2_N];
                    for (what, other) in [
                        ("the hand launches'", &want[rows.clone()]),
                        ("the one-token run's", one_token),
                    ] {
                        if let Some(r) = (0..R2_N).find(|&r| {
                            place != HOST && got[rows.start + r].to_bits() != other[r].to_bits()
                        }) {
                            bad.push(format!(
                                "slot {s} (token {token}) row {r}: {:#010x}, {what} {:#010x}",
                                got[rows.start + r].to_bits(),
                                other[r].to_bits()
                            ));
                        }
                    }
                }
                if got[slots * R2_N..].iter().any(|v| *v != SENT) {
                    bad.push("the run wrote past its slots".to_string());
                }
                let sum_rows = m * R2_N;
                if let Some(i) =
                    (0..sum_rows).find(|&i| got_acc[i].to_bits() != want_acc[i].to_bits())
                {
                    bad.push(format!(
                        "card sum value {i}: {:#010x}, the sum entry's {:#010x}",
                        got_acc[i].to_bits(),
                        want_acc[i].to_bits()
                    ));
                }
                if got_acc[..sum_rows]
                    .iter()
                    .any(|v| !v.is_finite() || *v == SENT)
                {
                    bad.push("a card sum value is no finite value the run wrote".to_string());
                }
                if got_acc[sum_rows..].iter().any(|v| *v != SENT) {
                    bad.push("the sum wrote past its tokens".to_string());
                }
                let verdict = if bad.is_empty() { "ok" } else { "FAIL" };
                println!("leg_relu2[up {up_ty}, down {dn_ty}, m = {m}] {verdict}");
                if let Some(first) = bad.first() {
                    failures.push(format!(
                        "up {up_ty}, down {dn_ty}, m = {m}: {} findings; first: {first}",
                        bad.len()
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "\n{}", failures.join("\n"));
    }

    /// The relu² leg's route-GEMM form over MXFP4 stacks
    /// ([`Relu2Leg::enqueue_clamped_gemm`]) at one, a few and the buffers' cap of tokens: every
    /// card slot's down row finite and within [`R2_GEMM_REL`] of the `_sel` form's
    /// ([`Relu2Leg::enqueue_clamped`]) on the same places, every host slot's row and every row
    /// past the run's slots as it was, a rerun over NaN up rows the first run bit for bit (a host
    /// slot's up row is never read), no fault; then the refusals by name before a launch: a
    /// scale off the compiled one, a run past the buffers, a card count the buffers hold no
    /// table of.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_relu2_gemm_form_is_the_sel_form_within_its_sum_order() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let leg = Relu2Leg::load(&gpu).expect("the leg");
        let g32 = Gemm32Kernels::load(gpu.context()).expect("the 32-value GEMMs");
        let g128 = GemmKernels::load(gpu.context()).expect("the grouped GEMMs");
        let ty = GgmlType::MXFP4;
        let w = weights_for(&gpu, R2_SHAPE, &[ty], |role, _| role != "gate");
        let names = [stack_name("up", ty), stack_name("down", ty)];
        let stacks = Relu2Stacks::of(&w, [&names[0], &names[1]]).expect("the stacks");
        stacks.check(N_CARD, R2_SHAPE).expect("the stacks' shape");
        assert!(stacks.gemm_runs(), "MXFP4 stacks have a route-GEMM form");
        let sel_all: Vec<u32> = (0..R2_CAP).flat_map(places_of::<R2_SPC>).collect();
        let host_normed: Vec<f32> = (0..R2_CAP).flat_map(|t| row_of(t, R2_N)).collect();
        let normed = DeviceBuffer::from_host(stream, &host_normed).expect("the normed rows");
        let sel = DeviceBuffer::from_host(stream, &sel_all).expect("the places");
        let mut gemm = Relu2Gemm::new(
            stream,
            R2_SHAPE,
            [N_CARD],
            DownForms::of(DownAct::Q8Blocks32),
        )
        .expect("the GEMM's buffers");
        let all = R2_CAP * R2_SPC * R2_N;
        let fresh = || {
            let mut b = Relu2Bufs::new(stream, R2_SHAPE).expect("the buffers");
            b.down
                .copy_from_host(stream, &vec![SENT; all])
                .expect("the sentinel");
            b
        };
        let mut failures = Vec::new();
        let mut worst = 0.0f64;
        for m in R2_RUNS {
            let slots = m * R2_SPC;
            let run = Relu2Run {
                layer: 0,
                stacks: &stacks,
                normed: &normed,
                m,
                sel: &sel,
                n_card: N_CARD,
            };
            let mut sel_bufs = fresh();
            leg.enqueue_clamped(&gpu, &mut sel_bufs, &run, CLAMP_SCALE, None)
                .unwrap_or_else(|e| panic!("m = {m}: the _sel form: {e}"));
            let want = sel_bufs.down.to_host_vec(stream).expect("the _sel rows");
            let mut bufs = fresh();
            leg.enqueue_clamped_gemm(
                (&gpu, &g32, &g128),
                (&mut bufs, &mut gemm),
                &run,
                CLAMP_SCALE,
            )
            .unwrap_or_else(|e| panic!("m = {m}: the GEMM form: {e}"));
            let got = bufs.down.to_host_vec(stream).expect("the GEMM rows");
            // A NaN in every up row before the run: the card slots' rows are rewritten, the host
            // slots' are neither read nor quantized, so the rows are the first run's bit for bit
            // and nothing is raised.
            let mut stale = fresh();
            stale
                .h
                .copy_from_host(stream, &vec![f32::NAN; R2_CAP * R2_SPC * R2_FF])
                .expect("the stale up rows");
            leg.enqueue_clamped_gemm(
                (&gpu, &g32, &g128),
                (&mut stale, &mut gemm),
                &run,
                CLAMP_SCALE,
            )
            .unwrap_or_else(|e| panic!("m = {m}: the GEMM form over stale rows: {e}"));
            let again = stale.down.to_host_vec(stream).expect("the GEMM rows");
            let mut bad = Vec::new();
            if let Some(f) = gpu.take_fault().expect("the fault word") {
                bad.push(format!("the runs raised {f:?}"));
            }
            if let Some(i) = (0..all).find(|&i| again[i].to_bits() != got[i].to_bits()) {
                bad.push(format!(
                    "value {i} over stale up rows: {:#010x}, the first run's {:#010x}",
                    again[i].to_bits(),
                    got[i].to_bits()
                ));
            }
            for (s, &place) in sel_all[..slots].iter().enumerate() {
                let rows = s * R2_N..(s + 1) * R2_N;
                if let Err(why) = slot_state(&got[rows.clone()], place) {
                    bad.push(format!("slot {s}: {why}"));
                    continue;
                }
                if place == HOST {
                    continue;
                }
                let top = want[rows.clone()]
                    .iter()
                    .fold(0.0f64, |a, v| a.max(f64::from(v.abs())));
                for r in rows {
                    let d = (f64::from(got[r]) - f64::from(want[r])).abs() / top;
                    worst = worst.max(d);
                    if d > R2_GEMM_REL {
                        bad.push(format!(
                            "slot {s} row {}: {} against the _sel form's {} ({d:.2e} of the \
                             row's largest)",
                            r % R2_N,
                            got[r],
                            want[r]
                        ));
                    }
                }
            }
            if got[slots * R2_N..].iter().any(|v| *v != SENT) {
                bad.push("the run wrote past its slots".to_string());
            }
            let verdict = if bad.is_empty() { "ok" } else { "FAIL" };
            println!("leg_relu2_gemm[MXFP4, m = {m}] {verdict}");
            if let Some(first) = bad.first() {
                failures.push(format!("m = {m}: {} findings; first: {first}", bad.len()));
            }
        }
        println!("leg_relu2_gemm worst difference: {worst:.3e} of a row's largest output");

        let run = |m, n_card| Relu2Run {
            layer: 0,
            stacks: &stacks,
            normed: &normed,
            m,
            sel: &sel,
            n_card,
        };
        let mut bufs = fresh();
        for (case, r, scale, want) in [
            ("scale 8", run(1, N_CARD), 8.0, "compiled for 16 alone"),
            (
                "past the cap",
                run(R2_CAP + 1, N_CARD),
                CLAMP_SCALE,
                "in buffers of 9",
            ),
            (
                "no table",
                run(1, N_CARD - 1),
                CLAMP_SCALE,
                "the set holds [4]",
            ),
        ] {
            match leg.enqueue_clamped_gemm((&gpu, &g32, &g128), (&mut bufs, &mut gemm), &r, scale) {
                Ok(()) => failures.push(format!("{case}: not refused")),
                Err(e) if e.to_string().contains(want) => {}
                Err(e) => failures.push(format!("{case}: refused as {e}, not by \"{want}\"")),
            }
        }
        assert!(
            gpu.take_fault().expect("the fault word").is_none(),
            "a refusal launched"
        );
        assert!(failures.is_empty(), "\n{}", failures.join("\n"));
    }

    /// The relu² form's buffers hold the bytes [`relu2_leg_bytes`] counts, and
    /// its refusals are by name before the first launch: a stack of a type the
    /// form has no launch for, stacks of another shape, a run of no tokens or
    /// more than the buffers hold, a sum over seven slots, widths off the
    /// 32-value block. A NaN in a card slot's normed row raises `Q5Quant` from
    /// the repeating quantizer.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_relu2_leg_counts_its_bytes_and_refuses_by_name() {
        use crate::fault::FaultSite;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let leg = Relu2Leg::load(&gpu).expect("the leg");
        for shape in [
            R2_SHAPE,
            LegShape {
                cap: 2,
                slots_per_col: 7,
                n: 96,
                ff: 32,
            },
        ] {
            let bufs = Relu2Bufs::new(stream, shape).expect("the buffers");
            assert_eq!(bufs.bytes(), relu2_leg_bytes(shape), "{shape:?}");
        }
        for (n, ff) in [(R2_N - 16, R2_FF), (R2_N, R2_FF + 8)] {
            let shape = LegShape { n, ff, ..R2_SHAPE };
            let refused = Relu2Bufs::new(stream, shape);
            assert!(
                matches!(&refused, Err(GpuError::Shape { .. })),
                "n = {n}, ff = {ff} are not multiples of 32: {:?}",
                refused.map(|_| ())
            );
        }

        // Q4_K is no 32-value type: refused when the stacks are read, in
        // either role; the 32-value types come through.
        let mixed = weights_for(
            &gpu,
            SHAPE,
            &[GgmlType::Q4_K, GgmlType::IQ4_NL],
            |role, ty| role != "gate" && (kernels::card_sel32_runs(ty) || ty == GgmlType::Q4_K),
        );
        let (k_up, k_down) = (
            stack_name("up", GgmlType::Q4_K),
            stack_name("down", GgmlType::Q4_K),
        );
        let (nl_up, nl_down) = (
            stack_name("up", GgmlType::IQ4_NL),
            stack_name("down", GgmlType::IQ4_NL),
        );
        for (role, names) in [("up", [&k_up, &nl_down]), ("down", [&nl_up, &k_down])] {
            let refused = Relu2Stacks::of(&mixed, [names[0], names[1]]);
            assert!(
                matches!(&refused, Err(GpuError::Tensor { what: WHAT, .. })),
                "a Q4_K {role} stack: {:?}",
                refused.map(|_| ())
            );
        }
        Relu2Stacks::of(&mixed, [&nl_up, &nl_down]).expect("IQ4_NL stacks");

        // IQ2_XS has a gated down but no 32-value entry: refused when the
        // stacks are read, in either role, and by the launcher by name; IQ1_S
        // and IQ2_XXS come through.
        let iq = weights_for(
            &gpu,
            SHAPE,
            &[GgmlType::IQ2_XS, GgmlType::IQ1_S, GgmlType::IQ2_XXS],
            |role, _| role != "gate",
        );
        let iq_name = |role: &str, ty: GgmlType| stack_name(role, ty);
        let (xs_up, xs_down) = (
            iq_name("up", GgmlType::IQ2_XS),
            iq_name("down", GgmlType::IQ2_XS),
        );
        let (s_up, s_down) = (
            iq_name("up", GgmlType::IQ1_S),
            iq_name("down", GgmlType::IQ1_S),
        );
        for (role, names) in [("up", [&xs_up, &s_down]), ("down", [&s_up, &xs_down])] {
            let refused = Relu2Stacks::of(&iq, [names[0], names[1]]);
            assert!(
                matches!(&refused, Err(GpuError::Tensor { what: WHAT, .. })),
                "an IQ2_XS {role} stack: {:?}",
                refused.map(|_| ())
            );
        }
        Relu2Stacks::of(&iq, [&s_up, &s_down]).expect("IQ1_S stacks");
        Relu2Stacks::of(
            &iq,
            [
                &iq_name("up", GgmlType::IQ2_XXS),
                &iq_name("down", GgmlType::IQ1_S),
            ],
        )
        .expect("an IQ2_XXS up over an IQ1_S down");
        {
            let kq = QuantSelKernels::load(gpu.context(), gpu.fault_word()).expect("the module");
            let act = Q8Blocks32::with_slots(stream, N, SPC).expect("a 32-value activation");
            let ids = DeviceBuffer::from_host(stream, &[0u32; SPC]).expect("the ids");
            let mut y = DeviceBuffer::<f32>::zeroed(stream, SPC * FF).expect("the rows");
            let d = IqDown {
                w: words(&iq, &xs_up),
                act: &act,
                sel: &ids,
                n_slots: SPC,
                rows_per_expert: FF,
            };
            let sink = gpu.layer_sink(0).expect("a sink");
            let refused = kq.enqueue_gemv_sel32(stream, GgmlType::IQ2_XS, &d, sink, &mut y);
            assert!(
                matches!(&refused, Err(GpuError::Shape { .. }))
                    && format!("{refused:?}").contains("IQ1_S"),
                "the 32-value down of an IQ2_XS stack: {refused:?}"
            );
        }

        let tys = [GgmlType::IQ4_NL, GgmlType::Q8_0];
        let w = weights_for(&gpu, R2_SHAPE, &tys, |role, ty| {
            role != "gate" && kernels::card_sel32_runs(ty)
        });
        let names = [
            stack_name("up", GgmlType::IQ4_NL),
            stack_name("down", GgmlType::Q8_0),
        ];
        let stacks = Relu2Stacks::of(&w, [&names[0], &names[1]]).expect("the stacks");
        stacks.check(N_CARD, R2_SHAPE).expect("the stacks' shape");
        for (n_card, shape) in [
            (N_CARD + 1, R2_SHAPE),
            (
                N_CARD,
                LegShape {
                    ff: R2_FF - 32,
                    ..R2_SHAPE
                },
            ),
        ] {
            let refused = stacks.check(n_card, shape);
            assert!(
                matches!(&refused, Err(GpuError::Tensor { what: WHAT, .. })),
                "{n_card} experts of {shape:?}: {refused:?}"
            );
        }

        let host_normed: Vec<f32> = (0..R2_CAP).flat_map(|t| row_of(t, R2_N)).collect();
        let normed = DeviceBuffer::from_host(stream, &host_normed).expect("the normed rows");
        let sel_all: Vec<u32> = (0..R2_CAP).flat_map(places_of::<R2_SPC>).collect();
        let sel = DeviceBuffer::from_host(stream, &sel_all).expect("the places");
        let sentinel = vec![SENT; R2_CAP * R2_SPC * R2_N];
        let run = |m: usize| Relu2Run {
            layer: 0,
            stacks: &stacks,
            normed: &normed,
            m,
            sel: &sel,
            n_card: N_CARD,
        };
        let mut bufs = Relu2Bufs::new(stream, R2_SHAPE).expect("the buffers");
        bufs.down
            .copy_from_host(stream, &sentinel)
            .expect("the sentinel");
        for m in [0, R2_CAP + 1] {
            let refused = leg.enqueue(&gpu, &mut bufs, &run(m), None);
            assert!(
                matches!(&refused, Err(GpuError::Shape { what: WHAT, .. })),
                "a run of {m} tokens: {refused:?}"
            );
        }
        let route = DeviceBuffer::from_host(stream, &[0.5f32; 2 * 7]).expect("the weights");
        let mut acc = DeviceBuffer::<f32>::zeroed(stream, 2 * 96).expect("the sum");
        let seven = LegShape {
            cap: 2,
            slots_per_col: 7,
            n: 96,
            ff: 32,
        };
        let mut small = Relu2Bufs::new(stream, seven).expect("the buffers");
        let refused = leg.enqueue(
            &gpu,
            &mut small,
            &Relu2Run { m: 1, ..run(1) },
            Some(LegSum {
                w: &route,
                acc: &mut acc,
            }),
        );
        assert!(
            matches!(&refused, Err(GpuError::Shape { what: WHAT, .. })),
            "a sum over seven slots: {refused:?}"
        );
        assert!(
            bufs.down
                .to_host_vec(stream)
                .expect("the rows")
                .iter()
                .all(|v| *v == SENT),
            "a refused run wrote rows"
        );
        assert!(
            gpu.take_fault().expect("the fault word").is_none(),
            "a refusal raised a fault"
        );

        // A NaN in token 1's row: the repeating quantizer refuses the blocks
        // of its card slots' columns and raises Q5Quant.
        let mut nan_normed = host_normed;
        nan_normed[R2_N + 5] = f32::NAN;
        let nan_normed = DeviceBuffer::from_host(stream, &nan_normed).expect("the rows");
        leg.enqueue(
            &gpu,
            &mut bufs,
            &Relu2Run {
                normed: &nan_normed,
                ..run(2)
            },
            None,
        )
        .expect("the run");
        let fault = gpu.take_fault().expect("the fault word");
        assert!(
            fault
                .as_ref()
                .is_some_and(|f| f.sites & (1 << FaultSite::Q5Quant as u32) != 0 && f.layer == 0),
            "a NaN normed row raised {fault:?}"
        );
    }

    /// The relu² cases over the i-quants the leg reads by their 32-value
    /// `_sel` ([`kernels::relu2_iq_runs`]), `(up type, down type)`: each type
    /// in both roles, and the mixes of Amazon Ergo's 1.8 bpw file (an IQ2_XXS
    /// up over an IQ1_S down, and the other way).
    const IQ_CASES: [(GgmlType, GgmlType); 4] = [
        (GgmlType::IQ1_S, GgmlType::IQ1_S),
        (GgmlType::IQ2_XXS, GgmlType::IQ2_XXS),
        (GgmlType::IQ2_XXS, GgmlType::IQ1_S),
        (GgmlType::IQ1_S, GgmlType::IQ2_XXS),
    ];
    /// The i-quant cases' widths: whole 256-value super-blocks, nine and
    /// three, so neither fills the activation's last 1024-value window (the
    /// column's padded tail) and the down's 24 sub-blocks leave lanes idle.
    const IQ_N: usize = 2304;
    const IQ_FF: usize = 768;
    const IQ_SHAPE: LegShape = LegShape {
        cap: R2_CAP,
        slots_per_col: R2_SPC,
        n: IQ_N,
        ff: IQ_FF,
    };
    /// A card row's distance from its exact dot, over the dot's absolute
    /// mass `Σ |w·x|`: each 32-value sub-block's term is its exact integer
    /// sum times one rounded scale, folded by at most three fused adds a lane
    /// and the warp's five, so the distance is under `9 · 2^-24 ≈ 5.4e-7` of
    /// the mass [derived]; a weight value decoded wrong moves a row by its
    /// own `|w·x|`, about `1 / k` of the mass (4e-4 at the up's k).
    const IQ_EXACT: f64 = 1e-5;

    /// Row `r` of the `rows`-row matrix `w` (`k` values a row) dotted with
    /// `x` in f64, and the dot's absolute mass `Σ |w·x|`.
    fn dot64(w: &[f32], r: usize, k: usize, x: &[f64]) -> (f64, f64) {
        w[r * k..(r + 1) * k]
            .iter()
            .zip(x)
            .fold((0.0, 0.0), |(s, a), (&w, &x)| {
                let t = f64::from(w) * x;
                (s + t, a + t.abs())
            })
    }

    /// A place past the stacks' experts and not [`HOST`]: no expert either
    /// side serves it.
    const PAST: u32 = N_CARD as u32 + 5;

    /// What a launch leaves for a slot whose place is [`PAST`] (`iq_sel`'s
    /// module doc, Ids): the fault word
    /// [`ExpertId`](crate::fault::FaultSite::ExpertId) alone at layer 0, and
    /// each of the slot's row ranges the sentinel. The findings, none when it
    /// holds.
    fn stray_findings(
        what: &str,
        fault: Option<crate::fault::Fault>,
        rows: &[(&str, &[f32])],
    ) -> Vec<String> {
        use crate::fault::{Fault, FaultSite};
        let mut bad = Vec::new();
        if fault != Some(Fault::at(0, FaultSite::ExpertId)) {
            bad.push(format!(
                "{what}: the fault word reads {fault:?}, not ExpertId alone"
            ));
        }
        for (part, rows) in rows {
            if rows.iter().any(|v| *v != SENT) {
                bad.push(format!("{what}: wrote the slot's {part}"));
            }
        }
        bad
    }

    /// One hand launch of an IQ `_sel` entry over a stack with its one slot
    /// at [`PAST`]: `launch` writes the slot's `rows` rows into `y`, which
    /// holds the sentinel before it. The launch's findings
    /// ([`stray_findings`]), the fault word read after it.
    fn hand_stray(
        gpu: &Gpu,
        what: &str,
        rows: usize,
        launch: impl FnOnce(&mut DeviceBuffer<f32>),
    ) -> Vec<String> {
        let stream = gpu.stream();
        let mut y = DeviceBuffer::from_host(stream, &vec![SENT; rows]).expect("the rows");
        launch(&mut y);
        let y = y.to_host_vec(stream).expect("the rows");
        let fault = gpu.take_fault().expect("the fault word");
        stray_findings(what, fault, &[("rows", &y)])
    }

    /// The relu² leg over IQ1_S and IQ2_XXS stacks (`IQ_CASES`, random valid
    /// blocks: every byte a grid index, sign, delta or scale) for `R2_RUNS`
    /// tokens of six slots: every card slot's up row is the exact dot of the
    /// dequantized up rows (`gguf::quant::dequant_row`, exact in f32) with the
    /// slot's own q8_1 column of the repeated row, and its down row the exact
    /// dot of the dequantized down rows with the slot's q8_1 column of the
    /// squared ReLU, each within [`IQ_EXACT`] of its mass; a host slot's up
    /// and down rows keep their sentinel and raise nothing; each token's rows
    /// are a one-token run's bit for bit; nothing past the run's slots is
    /// written. A slot naming no expert of the stack ([`PAST`]) raises
    /// `ExpertId` alone and keeps its sentinel: in a run of the leg, whose
    /// quantizers raise for the slot before either entry reads it, and in
    /// each entry the IQ stacks run, launched by hand over one such slot on
    /// a plain quantizer's column (the 32-value up and down), where only the
    /// entry itself can raise. Mutants: the 32-value body reading a
    /// 128-value group's scale (`b >> 2`), a host slot read as expert 0, the
    /// raise alone of the body's id guard (the guard gone whole is the host
    /// slot's red: `HOST` too is an id past the stack, which the guard
    /// returns).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_relu2_leg_runs_the_iq_stacks_at_their_exact_dots() {
        let tys = [GgmlType::IQ1_S, GgmlType::IQ2_XXS];
        let admitted: Vec<GgmlType> = (0..64)
            .map(GgmlType::from_u32)
            .filter(|&ty| kernels::relu2_iq_runs(ty))
            .collect();
        for ty in admitted {
            assert!(
                tys.contains(&ty)
                    && IQ_CASES.iter().any(|c| c.0 == ty)
                    && IQ_CASES.iter().any(|c| c.1 == ty),
                "{ty:?}: an i-quant the relu² leg admits, in neither role of the cases"
            );
        }
        let sel_all: Vec<u32> = (0..R2_CAP).flat_map(places_of::<R2_SPC>).collect();
        assert!(mixes(&sel_all[..R2_SPC * R2_RUNS[1]]));

        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let leg = Relu2Leg::load(&gpu).expect("the leg");
        let w = weights_for(&gpu, IQ_SHAPE, &tys, |role, _| role != "gate");
        // The dequantized rows of the stacks `weights_for` filed: type `i` of
        // `tys`, `rows` rows of `k`.
        let dequant = |ty: GgmlType, role: &str, rows: usize, k: usize| -> Vec<f32> {
            let i = tys.iter().position(|&t| t == ty).expect("a filed type");
            let bytes = stack_bytes(ty, rows, k, stack_seed(i, role));
            let mut out = vec![0.0f32; rows * k];
            gguf::quant::dequant_row(ty, &bytes, &mut out).expect("valid blocks");
            out
        };
        let host_normed: Vec<f32> = (0..R2_CAP).flat_map(|t| row_of(t, IQ_N)).collect();
        let normed = DeviceBuffer::from_host(stream, &host_normed).expect("the normed rows");
        let sel = DeviceBuffer::from_host(stream, &sel_all).expect("the places");
        let one = LegShape { cap: 1, ..IQ_SHAPE };
        let cols = R2_CAP * R2_SPC;

        let mut failures = Vec::new();
        for (up_ty, dn_ty) in IQ_CASES {
            let names = [stack_name("up", up_ty), stack_name("down", dn_ty)];
            let stacks = Relu2Stacks::of(&w, [&names[0], &names[1]])
                .unwrap_or_else(|e| panic!("{up_ty}/{dn_ty}: the stacks: {e}"));
            stacks.check(N_CARD, IQ_SHAPE).expect("the stacks' shape");
            let up_w = dequant(up_ty, "up", N_CARD * IQ_FF, IQ_N);
            let dn_w = dequant(dn_ty, "down", N_CARD * IQ_N, IQ_FF);
            let mut one_bufs = Relu2Bufs::new(stream, one).expect("one token's buffers");
            let oracle: Vec<(Vec<f32>, Vec<f32>)> = (0..R2_CAP)
                .map(|t| {
                    let row = DeviceBuffer::from_host(stream, &row_of(t, IQ_N)).expect("a row");
                    let sel_t = DeviceBuffer::from_host(stream, &places_of::<R2_SPC>(t))
                        .expect("a token's places");
                    let run = Relu2Run {
                        layer: 0,
                        stacks: &stacks,
                        normed: &row,
                        m: 1,
                        sel: &sel_t,
                        n_card: N_CARD,
                    };
                    leg.enqueue(&gpu, &mut one_bufs, &run, None)
                        .unwrap_or_else(|e| panic!("{up_ty}/{dn_ty}: token {t}: {e}"));
                    (
                        one_bufs.h.to_host_vec(stream).expect("the up rows"),
                        one_bufs.down.to_host_vec(stream).expect("the down rows"),
                    )
                })
                .collect();
            for m in R2_RUNS {
                let slots = m * R2_SPC;
                let mut bufs = Relu2Bufs::new(stream, IQ_SHAPE).expect("the buffers");
                bufs.h
                    .copy_from_host(stream, &vec![SENT; cols * IQ_FF])
                    .expect("the sentinel");
                bufs.down
                    .copy_from_host(stream, &vec![SENT; cols * IQ_N])
                    .expect("the sentinel");
                let run = Relu2Run {
                    layer: 0,
                    stacks: &stacks,
                    normed: &normed,
                    m,
                    sel: &sel,
                    n_card: N_CARD,
                };
                leg.enqueue(&gpu, &mut bufs, &run, None)
                    .unwrap_or_else(|e| panic!("{up_ty}/{dn_ty}, m = {m}: the leg: {e}"));
                let up = bufs.h.to_host_vec(stream).expect("the up rows");
                let down = bufs.down.to_host_vec(stream).expect("the down rows");
                let ax = bufs.act_x.readback(stream).expect("the up's columns");
                let ah = bufs.act_h.readback(stream).expect("the down's columns");
                let mut bad = Vec::new();
                if let Some(f) = gpu.take_fault().expect("the fault word") {
                    bad.push(format!("the run raised {f:?}"));
                }
                let mut worst = (0.0f64, 0.0f64);
                for (s, &place) in sel_all[..slots].iter().enumerate() {
                    let (token, j) = (s / R2_SPC, s % R2_SPC);
                    let (u_rows, d_rows) = (s * IQ_FF..(s + 1) * IQ_FF, s * IQ_N..(s + 1) * IQ_N);
                    if place == HOST {
                        if !up[u_rows].iter().chain(&down[d_rows]).all(|v| *v == SENT) {
                            bad.push(format!("host slot {s} (token {token}) was written"));
                        }
                        continue;
                    }
                    let e = place as usize;
                    for (what, rows, got, act, k, wts, side) in [
                        ("up", IQ_FF, &up[u_rows.clone()], &ax, IQ_N, &up_w, 0),
                        ("down", IQ_N, &down[d_rows.clone()], &ah, IQ_FF, &dn_w, 1),
                    ] {
                        let (q, d8) = act.column(s, k, cols);
                        let x: Vec<f64> = q
                            .iter()
                            .enumerate()
                            .map(|(i, &c)| f64::from(c) * f64::from(d8[i / 32]))
                            .collect();
                        for (r, &g) in got.iter().enumerate().take(rows) {
                            let (exact, mass) = dot64(wts, e * rows + r, k, &x);
                            let dist = (f64::from(g) - exact).abs() / mass.max(1e-30);
                            let slot_worst = if side == 0 {
                                &mut worst.0
                            } else {
                                &mut worst.1
                            };
                            *slot_worst = slot_worst.max(dist);
                            if dist.is_nan() || dist > IQ_EXACT {
                                bad.push(format!(
                                    "slot {s} {what} row {r}: {g} against the exact {exact:e} \
                                     ({dist:.2e} of the mass {mass:e})"
                                ));
                                break;
                            }
                        }
                    }
                    let (o_up, o_down) = &oracle[token];
                    let same = up[u_rows]
                        .iter()
                        .zip(&o_up[j * IQ_FF..(j + 1) * IQ_FF])
                        .chain(down[d_rows].iter().zip(&o_down[j * IQ_N..(j + 1) * IQ_N]))
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    if !same {
                        bad.push(format!(
                            "slot {s} (token {token}): not the one-token run's rows"
                        ));
                    }
                }
                if up[slots * IQ_FF..].iter().any(|v| *v != SENT)
                    || down[slots * IQ_N..].iter().any(|v| *v != SENT)
                {
                    bad.push("the run wrote past its slots".to_string());
                }
                let verdict = if bad.is_empty() { "ok" } else { "FAIL" };
                println!(
                    "leg_relu2_iq[up {up_ty}, down {dn_ty}, m = {m}] worst up {:.2e} down {:.2e} \
                     of the mass (band {IQ_EXACT:e}) {verdict}",
                    worst.0, worst.1
                );
                if let Some(first) = bad.first() {
                    failures.push(format!(
                        "up {up_ty}, down {dn_ty}, m = {m}: {} findings; first: {first}",
                        bad.len()
                    ));
                }
            }

            // A slot naming no expert of the stack ([`PAST`]), token 0's last:
            // the leg raises `ExpertId` alone and the slot's up and down rows
            // keep their sentinel.
            let mut stray = places_of::<R2_SPC>(0);
            stray[R2_SPC - 1] = PAST;
            let stray = DeviceBuffer::from_host(stream, &stray).expect("the stray's places");
            one_bufs
                .h
                .copy_from_host(stream, &vec![SENT; R2_SPC * IQ_FF])
                .expect("the sentinel");
            one_bufs
                .down
                .copy_from_host(stream, &vec![SENT; R2_SPC * IQ_N])
                .expect("the sentinel");
            let run = Relu2Run {
                layer: 0,
                stacks: &stacks,
                normed: &normed,
                m: 1,
                sel: &stray,
                n_card: N_CARD,
            };
            leg.enqueue(&gpu, &mut one_bufs, &run, None)
                .unwrap_or_else(|e| panic!("{up_ty}/{dn_ty}: the stray's run: {e}"));
            let (up, down) = (
                one_bufs.h.to_host_vec(stream).expect("the up rows"),
                one_bufs.down.to_host_vec(stream).expect("the down rows"),
            );
            let last = R2_SPC - 1;
            let mut bad = stray_findings(
                "the leg",
                gpu.take_fault().expect("the fault word"),
                &[
                    ("up rows", &up[last * IQ_FF..][..IQ_FF]),
                    ("down rows", &down[last * IQ_N..][..IQ_N]),
                ],
            );
            // The leg's quantizers raise the site for that slot before either
            // entry reads it, so each entry the IQ stacks run is launched by
            // hand over one such slot as well, on a plain quantizer's column:
            // there only the entry itself can raise.
            let (sink, stray) = (
                gpu.layer_sink(0).expect("a sink"),
                DeviceBuffer::from_host(stream, &[PAST]).expect("the stray"),
            );
            let column = |k: usize| -> Q8Blocks32 {
                let mut act = Q8Blocks32::with_slots(stream, k, 1).expect("a column");
                let x = DeviceBuffer::from_host(stream, &row_of(0, k)).expect("a row");
                gpu.q5()
                    .enqueue_quantize_q8(stream, &x, &mut act, sink)
                    .expect("the plain quantizer");
                act
            };
            let (act_up, act_down) = (column(IQ_N), column(IQ_FF));
            for (what, ty, name, act, rows) in [
                ("the up entry", up_ty, &names[0], &act_up, IQ_FF),
                ("the down entry", dn_ty, &names[1], &act_down, IQ_N),
            ] {
                let a = IqDown {
                    w: words(&w, name),
                    act,
                    sel: &stray,
                    n_slots: 1,
                    rows_per_expert: rows,
                };
                bad.extend(hand_stray(&gpu, what, rows, |y| {
                    leg.iq
                        .enqueue_gemv_sel32(stream, ty, &a, sink, y)
                        .expect("the hand entry")
                }));
            }
            let verdict = if bad.is_empty() { "ok" } else { "FAIL" };
            let findings = if bad.is_empty() {
                String::new()
            } else {
                format!("; {}", bad.join("; "))
            };
            println!(
                "leg_relu2_iq[up {up_ty}, down {dn_ty}, a slot past the stack] {verdict}{findings}"
            );
            if let Some(first) = bad.first() {
                failures.push(format!(
                    "up {up_ty}, down {dn_ty}, a slot past the stack: {} findings; first: {first}",
                    bad.len()
                ));
            }
        }
        assert!(failures.is_empty(), "\n{}", failures.join("\n"));
    }

    /// The i-quants of the clamped run's 128-value form ([`kernels::relu2_q8act_runs`]); a case is
    /// each as the up beside the next as the down, so every type runs in both roles and every layer
    /// is of two types.
    const Q8ACT_TYS: [GgmlType; 8] = [
        GgmlType::IQ3_XXS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_S,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_XXS,
        GgmlType::IQ1_S,
        GgmlType::IQ1_M,
        GgmlType::IQ4_XS,
    ];

    /// Column `c`'s values of a 128-value activation whose codes stand in `codes` at `stride` words
    /// a column in the permutation `slot`: each code times its block's scale.
    fn values128(
        (codes, stride, slot): (&[u32], usize, fn(u32) -> u32),
        d8: &[f32],
        k: usize,
        c: usize,
    ) -> Vec<f64> {
        (0..k / 4)
            .flat_map(|v4| {
                let word = codes[c * stride + slot(v4 as u32) as usize];
                let d = f64::from(d8[c * (k / 128) + v4 / 32]);
                word.to_le_bytes()
                    .map(move |b| f64::from(b.cast_signed()) * d)
            })
            .collect()
    }

    /// The clamped relu² run over the i-quants ([`Q8ACT_TYS`], random valid blocks), for `R2_RUNS`
    /// tokens of six slots by the `_sel` pair and by the route GEMMs: every card slot's up row is
    /// the exact dot of the dequantized up rows with its token's quantized row, the activation the
    /// down read is `relu(16 · tanh(h / 16))²` of that row within half a code step, and its down row
    /// the exact dot of the dequantized down rows with those codes, each dot within [`IQ_EXACT`] of
    /// its mass; the token's codes are its row's within half a step. A host slot's rows keep their
    /// sentinel and raise nothing, whatever its up row held (NaN); nothing past the slots is written.
    /// A run of more tokens than the `_sel` form's rows and an i-quant beside MXFP4 are refused by
    /// name.
    ///
    /// Mutants: the clamped quantizer's load the plain square (the activation's clause); the
    /// repeated quantizer reading column `j` for slot `j` (the up's codes from the second slot on);
    /// the down launched in the up's type (the down's clause); the GEMM's input `PerSlot` for the up;
    /// a host slot's guard gone (`QuantColumn` from its NaN row).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_clamped_leg_runs_the_iq_stacks_at_their_exact_dots() {
        use crate::cores::{q4_slot, q6_slot};
        use crate::relu2_clamp::clamped_relu2;
        let admitted = (0..64)
            .map(GgmlType::from_u32)
            .filter(|&ty| kernels::relu2_q8act_runs(ty));
        for ty in admitted {
            assert!(Q8ACT_TYS.contains(&ty), "{ty:?}: in no case");
        }
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let leg = Relu2Leg::load(&gpu).expect("the leg");
        let g32 = Gemm32Kernels::load(gpu.context()).expect("the 32-value GEMMs");
        let g128 = GemmKernels::load(gpu.context()).expect("the grouped GEMMs");
        let w = weights_for(&gpu, IQ_SHAPE, &Q8ACT_TYS, |role, _| role != "gate");
        let dequant = |ty: GgmlType, role: &str, rows: usize, k: usize| -> Vec<f32> {
            let i = Q8ACT_TYS.iter().position(|&t| t == ty).expect("a type");
            let bytes = stack_bytes(ty, rows, k, stack_seed(i, role));
            let mut out = vec![0.0f32; rows * k];
            gguf::quant::dequant_row(ty, &bytes, &mut out).expect("valid blocks");
            out
        };
        let host_normed: Vec<f32> = (0..R2_CAP).flat_map(|t| row_of(t, IQ_N)).collect();
        let normed = DeviceBuffer::from_host(stream, &host_normed).expect("the normed rows");
        let sel_all: Vec<u32> = (0..R2_CAP).flat_map(places_of::<R2_SPC>).collect();
        let sel = DeviceBuffer::from_host(stream, &sel_all).expect("the places");
        let cols = R2_CAP * R2_SPC;
        let forms = DownForms::of(DownAct::Q8Act);
        let mut gemm =
            Relu2Gemm::new(stream, IQ_SHAPE, [N_CARD], forms).expect("the GEMM's buffers");
        let fresh = |rows: usize| {
            let mut bufs = Relu2Bufs::clamped(stream, IQ_SHAPE, forms, rows).expect("the buffers");
            // A host slot's up row is no number: nothing reads it.
            bufs.h
                .copy_from_host(stream, &vec![f32::NAN; cols * IQ_FF])
                .expect("the stale up rows");
            bufs.down
                .copy_from_host(stream, &vec![SENT; cols * IQ_N])
                .expect("the sentinel");
            bufs
        };
        // Whether `x` holds `want` in codes: each value within half a step of its block's scale,
        // which is the block's largest over 127, and the device tanh's rounding beside it.
        let codes_hold = |x: &[f64], want: &[f64]| {
            x.chunks(128).zip(want.chunks(128)).all(|(x, want)| {
                let top = want.iter().fold(0.0f64, |a, v| a.max(v.abs()));
                x.iter()
                    .zip(want)
                    .all(|(x, w)| (x - w).abs() <= top * (0.5 / 127.0 + 1e-5))
            })
        };

        let mut failures = Vec::new();
        for (i, &up_ty) in Q8ACT_TYS.iter().enumerate() {
            let dn_ty = Q8ACT_TYS[(i + 1) % Q8ACT_TYS.len()];
            let names = [stack_name("up", up_ty), stack_name("down", dn_ty)];
            let stacks = Relu2Stacks::of_clamped(&w, [&names[0], &names[1]])
                .unwrap_or_else(|e| panic!("{up_ty}/{dn_ty}: the stacks: {e}"));
            assert_eq!(stacks.act(), DownAct::Q8Act, "{up_ty}/{dn_ty}");
            assert!(stacks.gemm_runs(), "{up_ty}/{dn_ty}");
            stacks.check(N_CARD, IQ_SHAPE).expect("the stacks' shape");
            let up_w = dequant(up_ty, "up", N_CARD * IQ_FF, IQ_N);
            let dn_w = dequant(dn_ty, "down", N_CARD * IQ_N, IQ_FF);
            for (m, by_gemm) in R2_RUNS.into_iter().flat_map(|m| [(m, false), (m, true)]) {
                let case = format!(
                    "up {up_ty}, down {dn_ty}, m = {m}, {}",
                    if by_gemm { "GEMM" } else { "_sel" }
                );
                let slots = m * R2_SPC;
                let mut bufs = fresh(R2_CAP);
                let run = Relu2Run {
                    layer: 0,
                    stacks: &stacks,
                    normed: &normed,
                    m,
                    sel: &sel,
                    n_card: N_CARD,
                };
                // Each side's codes, the words a column of them and their permutation.
                type Side = (Vec<u32>, usize, fn(u32) -> u32, Vec<f32>);
                let sb = |k: usize| k / 256;
                let sides: [Side; 2] = if by_gemm {
                    let g = (&gpu, &g32, &g128);
                    leg.enqueue_clamped_gemm(g, (&mut bufs, &mut gemm), &run, CLAMP_SCALE)
                        .unwrap_or_else(|e| panic!("{case}: {e}"));
                    gemm.act128.as_ref().expect("the form").each_ref().map(|a| {
                        (
                            a.q6().to_host_vec(stream).expect("the codes"),
                            128 * sb(a.k()).div_ceil(2),
                            q6_slot as fn(u32) -> u32,
                            a.d8().to_host_vec(stream).expect("the scales"),
                        )
                    })
                } else {
                    leg.enqueue_clamped(&gpu, &mut bufs, &run, CLAMP_SCALE, None)
                        .unwrap_or_else(|e| panic!("{case}: {e}"));
                    bufs.act128.as_ref().expect("the form").each_ref().map(|a| {
                        (
                            a.q4.to_host_vec(stream).expect("the codes"),
                            256 * sb(a.k()).div_ceil(4),
                            q4_slot as fn(u32) -> u32,
                            a.d8.to_host_vec(stream).expect("the scales"),
                        )
                    })
                };
                let values = |side: usize, k: usize, c: usize| {
                    let (codes, stride, slot, d8) = &sides[side];
                    values128((codes, *stride, *slot), d8, k, c)
                };
                let up = bufs.h.to_host_vec(stream).expect("the up rows");
                let down = bufs.down.to_host_vec(stream).expect("the down rows");
                let mut bad = Vec::new();
                if let Some(f) = gpu.take_fault().expect("the fault word") {
                    bad.push(format!("the run raised {f:?}"));
                }
                let mut worst = [0.0f64; 2];
                for (s, &place) in sel_all[..slots].iter().enumerate() {
                    let token = s / R2_SPC;
                    let (u, d) = (&up[s * IQ_FF..][..IQ_FF], &down[s * IQ_N..][..IQ_N]);
                    if place == HOST {
                        if !u.iter().all(|v| v.is_nan()) || !d.iter().all(|v| *v == SENT) {
                            bad.push(format!("host slot {s} was written"));
                        }
                        continue;
                    }
                    let row: Vec<f64> = host_normed[token * IQ_N..][..IQ_N]
                        .iter()
                        .map(|&v| f64::from(v))
                        .collect();
                    let sq: Vec<f64> = u
                        .iter()
                        .map(|&v| f64::from(clamped_relu2(v, CLAMP_SCALE)))
                        .collect();
                    let x = values(0, IQ_N, if by_gemm { token } else { s });
                    let h = values(1, IQ_FF, s);
                    if !codes_hold(&x, &row) {
                        bad.push(format!(
                            "slot {s}: the up read other codes than its token's"
                        ));
                    }
                    if !codes_hold(&h, &sq) {
                        bad.push(format!(
                            "slot {s}: the down read no clamped square of its row"
                        ));
                    }
                    let e = place as usize;
                    for (side, got, wts, k, x) in
                        [(0, u, &up_w, IQ_N, &x), (1, d, &dn_w, IQ_FF, &h)]
                    {
                        for (r, &g) in got.iter().enumerate() {
                            let (exact, mass) = dot64(wts, e * got.len() + r, k, x);
                            let dist = (f64::from(g) - exact).abs() / mass.max(1e-30);
                            worst[side] = worst[side].max(dist);
                            if dist.is_nan() || dist > IQ_EXACT {
                                bad.push(format!(
                                    "slot {s} {} row {r}: {g} against the exact {exact:e} \
                                     ({dist:.2e} of the mass {mass:e})",
                                    ["up", "down"][side]
                                ));
                                break;
                            }
                        }
                    }
                }
                if down[slots * IQ_N..].iter().any(|v| *v != SENT) {
                    bad.push("the run wrote past its slots".to_string());
                }
                let verdict = if bad.is_empty() { "ok" } else { "FAIL" };
                println!(
                    "leg_clamped_iq[{case}] worst up {:.2e} down {:.2e} of the mass \
                     (band {IQ_EXACT:e}) {verdict}",
                    worst[0], worst[1]
                );
                if let Some(first) = bad.first() {
                    failures.push(format!("{case}: {} findings; first: {first}", bad.len()));
                }
            }
        }

        let name = |role, ty| stack_name(role, ty);
        let (up, down) = (name("up", GgmlType::IQ3_S), name("down", GgmlType::IQ2_S));
        let stacks = Relu2Stacks::of_clamped(&w, [&up, &down]).expect("the stacks");
        let run = Relu2Run {
            layer: 0,
            stacks: &stacks,
            normed: &normed,
            m: 2,
            sel: &sel,
            n_card: N_CARD,
        };
        let refused = leg.enqueue_clamped(&gpu, &mut fresh(1), &run, CLAMP_SCALE, None);
        assert!(refused.is_err(), "two tokens in the `_sel` form of one ran");
        let mixed = weights_for(
            &gpu,
            IQ_SHAPE,
            &[GgmlType::IQ3_S, GgmlType::MXFP4],
            |role, ty| {
                (role == "up" && ty == GgmlType::IQ3_S) || (role == "down" && ty == GgmlType::MXFP4)
            },
        );
        let down = name("down", GgmlType::MXFP4);
        let refused = Relu2Stacks::of_clamped(&mixed, [&up, &down]).map(|_| ());
        assert!(
            matches!(&refused, Err(GpuError::Tensor { name, .. }) if *name == down),
            "an IQ3_S up over an MXFP4 down: {refused:?}"
        );
        assert!(failures.is_empty(), "\n{}", failures.join("\n"));
    }

    /// The arena entries' cases, `(gate·up type, down type)`: each arena
    /// entry runs in one, in GLM's pairs.
    const AT_CASES: [(GgmlType, GgmlType); 2] = [
        (GgmlType::Q4_K, GgmlType::Q5_K),
        (GgmlType::Q5_K, GgmlType::Q6_K),
    ];

    /// The arena entries against the stack `_sel` launches of their format:
    /// each expert's three parts copied as their file bytes into pinned host
    /// memory the card maps, out of stack order and each at its own word
    /// skew, and a table naming them by slot. The gate·up rows and, from the
    /// stack run's q8_1 columns, the down rows are the stack launches' bit
    /// for bit; a skipped slot keeps what it held. A part one word past the
    /// arena raises `ExpertId`: the gate·up writes NaN, the down leaves the
    /// slot alone.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_an_arena_part_computes_as_its_stack_rows() {
        use crate::fault::FaultSite;
        use crate::graph::MappedHost;
        use crate::kquant::{
            ARENA_PARTS, ARENA_SKIP, GateUpAt, PART_DOWN, PART_GATE, PART_UP, SelDownAt,
        };
        use crate::q6k_sel::Q6kSelKernels;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let (stream, ctx) = (gpu.stream(), gpu.context());
        let kq = QuantSelKernels::load(ctx, gpu.fault_word()).expect("the kquant module");
        let q6 = Q6kSelKernels::load(ctx, gpu.fault_word()).expect("the q6k module");
        let host_normed: Vec<f32> = (0..CAP * N)
            .map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let normed = DeviceBuffer::from_host(stream, &host_normed).expect("the normed rows");
        let sel = DeviceBuffer::from_host(stream, &SEL).expect("the places");
        let slots = CAP * SPC;
        let rule = Act::SwigluClamp { limit: 0.25 };
        let sink = gpu.layer_sink(0).expect("a sink");
        let mut act_x = Q8Act::with_tier_cols(stream, CAP, N).expect("act_x");
        gpu.enqueue_quantize_q8_1_cols(&normed, &mut act_x, CAP, 0)
            .expect("q8_1");
        for (gty, dty) in AT_CASES {
            let case = format!("{gty} gate·up, {dty} down");
            // Per part: the stack's file bytes, rows a part, and the rows' k.
            let roles = [(gty, FF, N, 1u64), (gty, FF, N, 2), (dty, N, FF, 3)];
            let bytes: Vec<Vec<u8>> = roles
                .iter()
                .map(|&(ty, rows, k, seed)| stack_bytes(ty, N_CARD * rows, k, seed << 32 | 0x51))
                .collect();
            let stacks: Vec<DeviceTensor<u32>> = roles
                .iter()
                .zip(&bytes)
                .map(|(&(_, rows, _, _), b)| {
                    let words = words_of(b, N_CARD * rows);
                    let n = words.len();
                    DeviceTensor::upload(stream, &words, N_CARD * rows, n / (N_CARD * rows))
                        .expect("a stack")
                })
                .collect();
            let part_len: Vec<usize> = bytes.iter().map(|b| b.len() / N_CARD).collect();
            // Every expert's parts, down first, each 1..=11 words past the
            // previous one's end.
            let mut offs_of = [[0u64; ARENA_PARTS]; N_CARD];
            let mut cursor = 3usize;
            for (i, e) in [2usize, 0, 3, 1].into_iter().enumerate() {
                for p in [PART_DOWN, PART_GATE, PART_UP] {
                    offs_of[e][p] = cursor as u64;
                    cursor += part_len[p].div_ceil(4) + 1 + (5 * i + 3 * p) % 11;
                }
            }
            let arena_words = cursor;
            let widest = part_len.iter().max().expect("parts").div_ceil(4);
            let page =
                MappedHost::read_in_place(ctx, 4 * (arena_words + widest), "the test's arena")
                    .expect("pinned host memory the card maps");
            for (e, offs) in offs_of.iter().enumerate() {
                for p in 0..ARENA_PARTS {
                    let src = &bytes[p][e * part_len[p]..(e + 1) * part_len[p]];
                    // SAFETY: the part's bytes lie inside the allocation (the
                    // cursor kept every part below arena_words words), and no
                    // launch reads the page yet.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.as_ptr(),
                            page.host_at(4 * offs[p] as usize),
                            src.len(),
                        );
                    }
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            // SAFETY: arena_words words of the live allocation the card maps,
            // which outlives the window.
            let arena = unsafe { crate::tensor::window::<u32>(page.dev_at(0), arena_words, ctx) };
            let table = |past: Option<usize>| -> Vec<u64> {
                let mut t = Vec::with_capacity(slots * ARENA_PARTS);
                for (s, &id) in SEL.iter().enumerate() {
                    if id == HOST {
                        t.extend([ARENA_SKIP; ARENA_PARTS]);
                        continue;
                    }
                    let mut o = offs_of[id as usize];
                    if past == Some(s) {
                        for p in 0..ARENA_PARTS {
                            o[p] = (arena_words + 1 - part_len[p].div_ceil(4)) as u64;
                        }
                    }
                    t.extend(o);
                }
                t
            };
            let offs = DeviceBuffer::from_host(stream, &table(None)).expect("the table");

            let mut h_ref = DeviceBuffer::from_host(stream, &vec![SENT; slots * FF]).expect("h");
            let mut h_at = DeviceBuffer::from_host(stream, &vec![SENT; slots * FF]).expect("h");
            let a = GateUpAct {
                wg: &stacks[PART_GATE],
                wu: &stacks[PART_UP],
                act: &act_x,
                sel: &sel,
                n_slots: slots,
                rows_per_expert: FF,
                slots_per_col: SPC,
                rule,
            };
            let at = GateUpAt {
                arena: &arena,
                offs: &offs,
                act: &act_x,
                n_slots: slots,
                rows_per_expert: FF,
                slots_per_col: SPC,
                rule,
            };
            match gty {
                GgmlType::Q4_K => kq
                    .enqueue_gate_up_q4k(stream, &a, sink, &mut h_ref)
                    .and_then(|()| kq.enqueue_gate_up_q4k_at(stream, &at, sink, &mut h_at)),
                _ => kq
                    .enqueue_gate_up_q5k(stream, &a, sink, &mut h_ref)
                    .and_then(|()| kq.enqueue_gate_up_q5k_at(stream, &at, sink, &mut h_at)),
            }
            .unwrap_or_else(|e| panic!("{case}: the gate·up: {e}"));
            let mut act_h = Q8Act::with_slots(stream, slots, FF).expect("act_h");
            let q = QuantSel {
                x: &h_ref,
                cols: 0..slots,
                sel: &sel,
                n_card: N_CARD,
            };
            gpu.q4k_sel()
                .enqueue_quantize_sel(stream, &q, sink, &mut act_h)
                .unwrap_or_else(|e| panic!("{case}: the quantizer: {e}"));
            let mut y_ref = DeviceBuffer::from_host(stream, &vec![SENT; slots * N]).expect("y");
            let mut y_at = DeviceBuffer::from_host(stream, &vec![SENT; slots * N]).expect("y");
            let d_at = SelDownAt {
                arena: &arena,
                offs: &offs,
                act: &act_h,
                n_slots: slots,
                rows_per_expert: N,
            };
            let down_at = |d: &SelDownAt<'_>, y: &mut DeviceBuffer<f32>| match dty {
                GgmlType::Q5_K => kq.enqueue_gemv_q5k_sel_at(stream, d, sink, y),
                _ => q6.enqueue_gemv_q6k_sel_at(stream, d, sink, y),
            };
            match dty {
                GgmlType::Q5_K => {
                    let d = SelDown {
                        w: &stacks[PART_DOWN],
                        act: &act_h,
                        sel: &sel,
                        n_slots: slots,
                        rows_per_expert: N,
                    };
                    kq.enqueue_gemv_q5k_sel(stream, &d, sink, &mut y_ref)
                }
                _ => q6.enqueue_gemv_q6k_sel(
                    stream,
                    &stacks[PART_DOWN],
                    &act_h,
                    &sel,
                    slots,
                    N,
                    &mut y_ref,
                ),
            }
            .and_then(|()| down_at(&d_at, &mut y_at))
            .unwrap_or_else(|e| panic!("{case}: the down: {e}"));
            let (h_ref, h_got) = (
                h_ref.to_host_vec(stream).expect("h"),
                h_at.to_host_vec(stream).expect("h"),
            );
            let (y_ref, y_got) = (
                y_ref.to_host_vec(stream).expect("y"),
                y_at.to_host_vec(stream).expect("y"),
            );
            assert!(
                gpu.take_fault().expect("the fault word").is_none(),
                "{case}: a fault"
            );
            for (what, rpe, want, got) in [("h", FF, &h_ref, &h_got), ("down", N, &y_ref, &y_got)] {
                for (s, &id) in SEL.iter().enumerate() {
                    let rows = s * rpe..(s + 1) * rpe;
                    if id == HOST {
                        assert!(
                            got[rows].iter().all(|v| *v == SENT),
                            "{case}: {what} of slot {s} (skipped) was written"
                        );
                        continue;
                    }
                    assert!(
                        got[rows.clone()]
                            .iter()
                            .all(|v| v.is_finite() && *v != SENT)
                            && got[rows.clone()].iter().any(|v| *v != 0.0),
                        "{case}: {what} of slot {s} (expert {id}) holds no finite rows the \
                         entry wrote"
                    );
                    if let Some(r) = rows
                        .clone()
                        .find(|&r| got[r].to_bits() != want[r].to_bits())
                    {
                        panic!(
                            "{case}: {what} of slot {s} (expert {id}) row {}: arena {:#010x}, \
                             stack {:#010x}",
                            r - rows.start,
                            got[r].to_bits(),
                            want[r].to_bits()
                        );
                    }
                }
            }

            let past = DeviceBuffer::from_host(stream, &table(Some(0))).expect("the table");
            let mut h = DeviceBuffer::from_host(stream, &vec![SENT; slots * FF]).expect("h");
            let at = GateUpAt { offs: &past, ..at };
            match gty {
                GgmlType::Q4_K => kq.enqueue_gate_up_q4k_at(stream, &at, sink, &mut h),
                _ => kq.enqueue_gate_up_q5k_at(stream, &at, sink, &mut h),
            }
            .unwrap_or_else(|e| panic!("{case}: the gate·up past the arena: {e}"));
            let h = h.to_host_vec(stream).expect("h");
            let fault = gpu.take_fault().expect("the fault word");
            assert!(
                fault
                    .as_ref()
                    .is_some_and(|f| f.code == FaultSite::ExpertId as u32 && f.layer == 0),
                "{case}: a gate·up part past the arena raised {fault:?}"
            );
            assert!(
                h[..FF].iter().all(|v| v.is_nan()),
                "{case}: a gate·up part past the arena left rows that are not NaN"
            );
            let mut y = DeviceBuffer::from_host(stream, &vec![SENT; slots * N]).expect("y");
            down_at(
                &SelDownAt {
                    offs: &past,
                    ..d_at
                },
                &mut y,
            )
            .unwrap_or_else(|e| panic!("{case}: the down past the arena: {e}"));
            let y = y.to_host_vec(stream).expect("y");
            let fault = gpu.take_fault().expect("the fault word");
            assert!(
                fault
                    .as_ref()
                    .is_some_and(|f| f.code == FaultSite::ExpertId as u32 && f.layer == 0),
                "{case}: a down part past the arena raised {fault:?}"
            );
            assert!(
                y[..N].iter().all(|v| *v == SENT),
                "{case}: a down part past the arena wrote its slot"
            );
            // The window frees nothing; the page goes after every launch
            // that read it drained (the reads above).
            drop(std::mem::ManuallyDrop::into_inner(arena));
            drop(page);
        }
    }
}
