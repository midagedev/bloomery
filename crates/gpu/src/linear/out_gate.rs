//! The sigmoid output gate of a gated softmax-attention layer: `y = attn ·
//! sigmoid(g)` elementwise over `m` tokens of `n_head` heads of [`HEAD`]
//! values, `g` the gate projection's own output (its own buffer, not packed
//! into the query's rows). Its output is the input of `W_o`. Two entries by
//! the gate's shape: [`OutGate::Proj`], one `g` a value, `[m][n_head][HEAD]`
//! (`attn_out_gate_sigmoid`), and [`OutGate::ProjHead`], one `g` a head,
//! `[m][n_head]`, every value of the head gated alike
//! (`attn_out_gate_sigmoid_head`).
//!
//! Geometry: one thread per value, [`OUT_GATE_THREADS`] a block, no shared
//! memory. Value `v` of head `h` of token `t` sits at `(t·n_head + h)·HEAD +
//! v` of `attn` and `y`, and of `gate` under `Proj`; under `ProjHead` its gate
//! is `gate[t·n_head + h]`, index `i / HEAD` of the value's index `i`.
//!
//! Numeric contract (the host rule [`out_gate_host`] is this, `gate` expanded
//! to a value each under `ProjHead`): `y =` the product of `attn` and
//! [`sigmoid`]`(g)`, rounded once.
//!
//! No silent failure: a non-finite `attn` or `g`, or a product that is not
//! finite, raises [`FaultSite::F32Product`], and that value is written NaN.
//! Under `ProjHead` a non-finite `g` makes every value of its head NaN.
//!
//! A head wider than [`HEAD`] ([`OutGateKernels::enqueue_out_gate_head`]):
//! under `Proj` value `v` of head `h` of token `t` sits at
//! `(t·n_head + h)·head + v` of all three buffers, which is the same index walk
//! as `n_head·head / HEAD` heads of [`HEAD`], so the `Proj` entry runs it
//! unchanged (Hy4-flash's gate is 256 a head). Under `ProjHead` the gate's index is the head's, so a
//! head of another width is refused by name.

use super::{HEAD, sigmoid};
use crate::GpuError;
use crate::fault::{FaultSink, FaultSite};
use crate::gemm::{GemmAct, GemmAct32, quant32_group, round_block};
use crate::launch_u32;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::convert::cvt_bf16x2_f32;
use cuda_device::float::mul_rn_f32;
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, warp};
use cuda_host::cuda_module;
use model::arch::models::OutGate;
use std::sync::Arc;

const _: () = assert!(HEAD == 128);

/// Threads per block of the entry.
pub const OUT_GATE_THREADS: u32 = 256;
// The entry's `launch_bounds` and `launch_contract` block are literals.
const _: () = assert!(OUT_GATE_THREADS == 256);

#[cuda_module]
mod out_gate_kernels {
    use super::*;

    /// `y = attn · sigmoid(gate)` over `m` tokens of `n_head` heads of
    /// [`HEAD`] values (module doc). A non-finite input or product raises
    /// [`FaultSite::F32Product`] and the value is written NaN.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            attn.len() >= 128 * n_head * m,
            gate.len() >= 128 * n_head * m,
            y.len() >= 128 * n_head * m
        )
    )]
    pub fn attn_out_gate_sigmoid(
        attn: &[f32],
        gate: &[f32],
        n_head: u32,
        m: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        if i >= HEAD * n_head as usize * m as usize {
            return;
        }
        // SAFETY: i < HEAD·n_head·m <= attn.len(), gate.len() by the launch
        // contract.
        let (a, g) = unsafe { (*attn.get_unchecked(i), *gate.get_unchecked(i)) };
        let out = mul_rn_f32(a, sigmoid(g));
        let ok = a.is_finite() & g.is_finite() & out.is_finite();
        if !ok {
            fault.raise(FaultSite::F32Product);
        }
        // SAFETY: i < HEAD·n_head·m <= y.len() by the launch contract; one
        // thread per value.
        unsafe { *y.get_unchecked_mut(i) = if ok { out } else { f32::NAN } };
    }

    /// `y = attn · sigmoid(gate[i / HEAD])` over `m` tokens of `n_head` heads
    /// of [`HEAD`] values, one gate value a head (module doc). A non-finite
    /// input or product raises [`FaultSite::F32Product`] and the value is
    /// written NaN.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            attn.len() >= 128 * n_head * m,
            gate.len() >= n_head * m,
            y.len() >= 128 * n_head * m
        )
    )]
    pub fn attn_out_gate_sigmoid_head(
        attn: &[f32],
        gate: &[f32],
        n_head: u32,
        m: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        if i >= HEAD * n_head as usize * m as usize {
            return;
        }
        // SAFETY: i < HEAD·n_head·m <= attn.len() and i / HEAD < n_head·m <=
        // gate.len() by the launch contract.
        let (a, g) = unsafe { (*attn.get_unchecked(i), *gate.get_unchecked(i / HEAD)) };
        let out = mul_rn_f32(a, sigmoid(g));
        let ok = a.is_finite() & g.is_finite() & out.is_finite();
        if !ok {
            fault.raise(FaultSite::F32Product);
        }
        // SAFETY: i < HEAD·n_head·m <= y.len() by the launch contract; one
        // thread per value.
        unsafe { *y.get_unchecked_mut(i) = if ok { out } else { f32::NAN } };
    }

    /// Fused `y_bf16[i] = bf16x2(attn[2i]·sigmoid(gate[2i]), attn[2i+1]·sigmoid(gate[2i+1]))`
    /// under [`OutGate::Proj`] over `m` tokens of `n_head` heads of [`HEAD`] values,
    /// stored as `64 * n_head * m` packed BF16-pair words in f32 storage `y`.
    /// Any non-finite input or product raises [`FaultSite::F32Product`] and writes NaN
    /// in that half before BF16 conversion.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            attn.len() >= 128 * n_head * m,
            gate.len() >= 128 * n_head * m,
            y.len() >= 64 * n_head * m
        )
    )]
    pub fn attn_out_gate_sigmoid_bf16(
        attn: &[f32],
        gate: &[f32],
        n_head: u32,
        m: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        let pairs = (HEAD / 2) * n_head as usize * m as usize;
        if i >= pairs {
            return;
        }
        let j = 2 * i;
        // SAFETY: i < pairs => j + 1 < 128·n_head·m <= attn.len(), gate.len() by the
        // launch contract.
        let (a0, a1, g0, g1) = unsafe {
            (
                *attn.get_unchecked(j),
                *attn.get_unchecked(j + 1),
                *gate.get_unchecked(j),
                *gate.get_unchecked(j + 1),
            )
        };
        let out0 = mul_rn_f32(a0, sigmoid(g0));
        let out1 = mul_rn_f32(a1, sigmoid(g1));
        let ok0 = a0.is_finite() & g0.is_finite() & out0.is_finite();
        let ok1 = a1.is_finite() & g1.is_finite() & out1.is_finite();
        if !(ok0 & ok1) {
            fault.raise(FaultSite::F32Product);
        }
        let v0 = if ok0 { out0 } else { f32::NAN };
        let v1 = if ok1 { out1 } else { f32::NAN };
        // SAFETY: i < pairs = 64·n_head·m <= y.len() by the launch contract; one
        // thread per BF16 pair word.
        unsafe { *y.get_unchecked_mut(i) = f32::from_bits(cvt_bf16x2_f32(v0, v1)) };
    }
}

/// [`OutGateKernels::enqueue_out_gate`]'s arguments: `m` tokens of the
/// attention output `attn` (`[m][n_head][HEAD]`), the gate projection's output
/// `gate` (the same shape under [`OutGate::Proj`], `[m][n_head]` under
/// [`OutGate::ProjHead`]), and the output `y` of the attention's shape.
pub struct OutGateArgs<'a> {
    pub kind: OutGate,
    pub attn: &'a DeviceBuffer<f32>,
    pub gate: &'a DeviceBuffer<f32>,
    pub n_head: usize,
    pub m: usize,
    pub fault: FaultSink,
    pub y: &'a mut DeviceBuffer<f32>,
}

#[cuda_module]
mod out_gate_quant_kernels {
    use super::*;

    /// The four values `base .. base + 4` of `attn · sigmoid(gate)`, each as [`attn_out_gate_sigmoid`]
    /// computes it: a value that is not finite is NaN and raised as that entry's.
    ///
    /// # Safety
    /// `base + 4 <= attn.len()` and `<= gate.len()`.
    #[inline(always)]
    #[allow(
        clippy::needless_range_loop,
        reason = "a range `for` is the loop the unroller recognizes"
    )]
    unsafe fn gated4(attn: &[f32], gate: &[f32], base: usize, fault: FaultSink) -> [f32; 4] {
        let mut v = [0.0f32; 4];
        let mut ok = true;
        for i in 0..4usize {
            thread::__unroll_config::<0>();
            // SAFETY: base + i < base + 4, inside both inputs (the caller's contract).
            let (a, g) = unsafe { (*attn.get_unchecked(base + i), *gate.get_unchecked(base + i)) };
            let out = mul_rn_f32(a, sigmoid(g));
            let fine = a.is_finite() & g.is_finite() & out.is_finite();
            ok &= fine;
            v[i] = if fine { out } else { f32::NAN };
        }
        if !ok {
            fault.raise(FaultSite::F32Product);
        }
        v
    }

    /// `q8_1_32(attn · sigmoid(gate))` over `n_cols` columns of `32 · blocks` values, the gate's
    /// shape the attention's ([`OutGate::Proj`]): each value as [`attn_out_gate_sigmoid`] computes
    /// it, a value that is not finite NaN and raised as that entry's, the columns quantized by the
    /// 32-value quantizer's own body in its geometry (one warp a column and group of four blocks,
    /// eight warps a block).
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
            attn.len() >= n_cols * 32 * blocks,
            gate.len() >= n_cols * 32 * blocks,
            2 * steps >= blocks,
            q.len() >= n_cols * 16 * steps,
            d.len() >= n_cols * 2 * steps,
            s.len() >= n_cols * 2 * steps
        )
    )]
    pub fn attn_out_gate_sigmoid_quant32(
        attn: &[f32],
        gate: &[f32],
        n_cols: u32,
        blocks: u32,
        groups: u32,
        steps: u32,
        mut q: DisjointSlice<u32>,
        mut d: DisjointSlice<f32>,
        mut s: DisjointSlice<i32>,
        fault: FaultSink,
    ) {
        let grp = thread::index_1d().get() / 32;
        let groups = groups as usize;
        if grp >= n_cols as usize * groups {
            return; // warp-uniform
        }
        let col = grp / groups;
        let gi = grp - col * groups;
        let lane = warp::lane_id() as usize;
        let blocks = blocks as usize;
        let b = (4 * gi + (lane >> 3)).min(blocks - 1);
        let base = col * 32 * blocks + 32 * b + 4 * (lane & 7);
        // SAFETY: b < blocks, so base + 3 < (col + 1)·32·blocks, inside both inputs by the launch
        // contract.
        let v = unsafe { gated4(attn, gate, base, fault) };
        // SAFETY: the warp enters with one (col, gi), col < n_cols and gi < groups =
        // ceil(blocks / 4) (the launcher's); the planes' bounds are the launch contract's.
        let refused = unsafe {
            quant32_group(
                v,
                col,
                gi,
                blocks,
                steps as usize,
                lane,
                &mut q,
                &mut d,
                &mut s,
            )
        };
        if refused && lane & 7 == 0 {
            fault.raise(FaultSite::QuantColumn);
        }
    }

    /// [`attn_out_gate_sigmoid_quant32`] in q8_1's blocks of 128, the K-quant products' input:
    /// `n_cols` columns of `256 · n_sb` values, one warp a block, eight warps a launch block, the bytes
    /// `q3k_quantize_q8_1` leaves from the same product in the planes a GEMM reads
    /// ([`crate::gemm::round_block`]); `q3` and `q4`, which only a gemv reads, are not written.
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
            attn.len() >= n_cols * 256 * n_sb,
            gate.len() >= n_cols * 256 * n_sb,
            2 * half_it >= n_sb,
            q6.len() >= n_cols * 128 * half_it,
            s8.len() >= n_cols * 8 * n_sb,
            d8.len() >= n_cols * 2 * n_sb
        )
    )]
    pub fn attn_out_gate_sigmoid_quant128(
        attn: &[f32],
        gate: &[f32],
        n_cols: u32,
        n_sb: u32,
        half_it: u32,
        mut q6: DisjointSlice<u32>,
        mut s8: DisjointSlice<i32>,
        mut d8: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        let blk = thread::index_1d().get() / 32;
        let n_sb = n_sb as usize;
        let blocks = 2 * n_sb;
        if blk >= n_cols as usize * blocks {
            return; // warp-uniform
        }
        let col = blk / blocks;
        let b = blk - col * blocks;
        let lane = warp::lane_id() as usize;
        // SAFETY: b < 2·n_sb, so the four values lie in column `col` of both inputs (the launch
        // contract).
        let v = unsafe { gated4(attn, gate, (col * blocks + b) * 128 + 4 * lane, fault) };
        // SAFETY: col < n_cols and b < 2·n_sb, the planes' bounds are the launch contract's, and
        // one warp has this block, `v` the block's values 4·lane ..+4.
        let refused = unsafe {
            round_block(
                v,
                (col, b),
                (n_sb, half_it as usize),
                &mut q6,
                &mut s8,
                &mut d8,
            )
        };
        if refused && lane == 0 {
            fault.raise(FaultSite::QuantColumn);
        }
    }
}

/// The gate and the quantizer of its product in one launch, loaded into a context: the input of an
/// output projection that reads q8 blocks of 32 ([`GemmAct32`]) or of 128 ([`GemmAct`]), with the
/// product's f32 rows written nowhere.
pub struct OutGateQuantKernels {
    module: out_gate_quant_kernels::LoadedModule,
}

impl OutGateQuantKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<OutGateQuantKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for the module above; the
        // launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(out_gate_quant_kernels, ctx)? };
        Ok(OutGateQuantKernels { module })
    }

    /// Enqueue `act = q8_1_32(attn · sigmoid(gate))` over the first `m` columns of `act.k()` values:
    /// the planes [`OutGateKernels::enqueue_out_gate_head`] under [`OutGate::Proj`] and then
    /// `Gemm32Kernels::enqueue_quantize_gemm32` leave, bit for bit, and the faults they raise. Refused
    /// by name: a short input and what `GemmAct32::planes_mut` refuses. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        (attn, gate): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
        m: usize,
        act: &mut GemmAct32,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "out_gate::enqueue_quant";
        let n = m * act.k();
        if attn.len() < n || gate.len() < n {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "attn.len() {} / gate.len() {} (need {m} columns of {})",
                    attn.len(),
                    gate.len(),
                    act.k()
                ),
            ));
        }
        let (blocks, steps) = (act.blocks(), act.steps());
        let groups = blocks.div_ceil(4);
        let warps = launch_u32(WHAT, "warps", m * groups)?;
        let p = act.planes_mut(WHAT, m)?;
        let cfg = LaunchConfig1D::new(warps.div_ceil(8), OUT_GATE_THREADS, 0);
        let prep = self.module.prepare_attn_out_gate_sigmoid_quant32(cfg)?;
        self.module.attn_out_gate_sigmoid_quant32(
            stream,
            &prep,
            attn,
            gate,
            launch_u32(WHAT, "columns", m)?,
            launch_u32(WHAT, "blocks", blocks)?,
            launch_u32(WHAT, "groups", groups)?,
            launch_u32(WHAT, "steps", steps)?,
            p.q,
            p.d,
            p.s,
            fault,
        )?;
        Ok(())
    }

    /// [`OutGateQuantKernels::enqueue`] into blocks of 128: the planes a GEMM reads (`q6`, `s8`, `d8`) as
    /// the gate's launch and then [`crate::Gpu::enqueue_quantize_gemm`] leave them, bit for bit, and the
    /// faults they raise; `q3` and `q4` are left as they were. A column
    /// count past `act` or a short input is refused by name. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue128(
        &self,
        stream: &CudaStream,
        (attn, gate): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
        m: usize,
        act: &mut GemmAct,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "out_gate::enqueue_quant128";
        let n = m * act.k();
        if m == 0 || m > act.cols() || attn.len() < n || gate.len() < n {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "attn.len() {} / gate.len() {} for {m} columns of {}, 1 to {}",
                    attn.len(),
                    gate.len(),
                    act.k(),
                    act.cols()
                ),
            ));
        }
        let n_sb = act.n_sb();
        let warps = launch_u32(WHAT, "warps", 2 * m * n_sb)?;
        let cfg = LaunchConfig1D::new(warps.div_ceil(8), OUT_GATE_THREADS, 0);
        let prep = self.module.prepare_attn_out_gate_sigmoid_quant128(cfg)?;
        let p = act.planes_mut();
        self.module.attn_out_gate_sigmoid_quant128(
            stream,
            &prep,
            attn,
            gate,
            launch_u32(WHAT, "columns", m)?,
            launch_u32(WHAT, "super-blocks", n_sb)?,
            launch_u32(WHAT, "pairs", n_sb.div_ceil(2))?,
            p.q6,
            p.s8,
            p.d8,
            fault,
        )?;
        Ok(())
    }
}

/// The loaded module. Owns no stream: each enqueue takes the engine stream.
pub struct OutGateKernels {
    module: out_gate_kernels::LoadedModule,
}

impl OutGateKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<OutGateKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(out_gate_kernels, ctx)? };
        Ok(OutGateKernels { module })
    }

    /// Enqueue `y = attn · sigmoid(gate)` over `args.m` tokens of
    /// `args.n_head` heads of [`HEAD`] values under the gate `args.kind`,
    /// `Proj` or `ProjHead` (any other kind is refused by name): `⌈m·n_head·HEAD
    /// / 256⌉` blocks of 256 threads. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_out_gate(
        &self,
        stream: &CudaStream,
        args: OutGateArgs<'_>,
    ) -> Result<(), GpuError> {
        self.enqueue_out_gate_head(stream, args, HEAD)
    }

    /// [`OutGateKernels::enqueue_out_gate`] over heads of `head` values (module
    /// doc): `Proj` at a positive multiple of [`HEAD`], launched as
    /// `n_head·head / HEAD` heads of [`HEAD`]; `ProjHead` at [`HEAD`] only.
    /// Another width is refused by name before the launch.
    pub fn enqueue_out_gate_head(
        &self,
        stream: &CudaStream,
        args: OutGateArgs<'_>,
        head: usize,
    ) -> Result<(), GpuError> {
        let what = "enqueue_out_gate";
        let OutGateArgs {
            kind,
            attn,
            gate,
            n_head,
            m,
            fault,
            y,
        } = args;
        if n_head == 0 || m == 0 {
            return Err(GpuError::shape(
                what,
                format!("need n_head, m >= 1, got n_head={n_head} m={m}"),
            ));
        }
        let per_head = match kind {
            OutGate::Proj if head > 0 && head.is_multiple_of(HEAD) => false,
            OutGate::ProjHead if head == HEAD => true,
            OutGate::Proj | OutGate::ProjHead => {
                return Err(GpuError::shape(
                    what,
                    format!(
                        "{kind:?} at {head} values a head: Proj takes a positive multiple of \
                         {HEAD}, ProjHead {HEAD} (its gate is indexed by the {HEAD}-value head)"
                    ),
                ));
            }
            OutGate::None | OutGate::Packed | OutGate::QLatent => {
                return Err(GpuError::shape(
                    what,
                    format!(
                        "{kind:?} is not a gate of its own: this entry takes Proj and ProjHead"
                    ),
                ));
            }
        };
        // `Proj` at a wider head is the same elementwise walk over
        // `n_head·head / HEAD` heads of HEAD.
        let n_head = n_head * (head / HEAD);
        let n = n_head * m * HEAD;
        let gates = if per_head { n_head * m } else { n };
        let lens = [
            ("attn", attn.len(), n),
            ("gate", gate.len(), gates),
            ("y", y.len(), n),
        ];
        if let Some((name, got, need)) = lens.iter().find(|(_, got, need)| got < need) {
            return Err(GpuError::shape(
                what,
                format!("{name}.len() {got} < {need}"),
            ));
        }
        let grid = launch_u32(what, "grid", n.div_ceil(OUT_GATE_THREADS as usize))?;
        let n_head = launch_u32(what, "n_head", n_head)?;
        let m = launch_u32(what, "m", m)?;
        let cfg = LaunchConfig1D::new(grid, OUT_GATE_THREADS, 0);
        if per_head {
            let prep = self.module.prepare_attn_out_gate_sigmoid_head(cfg)?;
            self.module
                .attn_out_gate_sigmoid_head(stream, &prep, attn, gate, n_head, m, fault, y)?;
        } else {
            let prep = self.module.prepare_attn_out_gate_sigmoid(cfg)?;
            self.module
                .attn_out_gate_sigmoid(stream, &prep, attn, gate, n_head, m, fault, y)?;
        }
        Ok(())
    }

    /// Enqueue fused `y_bf16 = bf16x2(attn · sigmoid(gate))` under [`OutGate::Proj`]
    /// into `args.y` (holding at least `m · n_head · HEAD / 2` BF16-pair words as
    /// f32 storage), skipping the intermediate f32 `gated` buffer and `bf16_pairs`.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_out_gate_bf16(
        &self,
        stream: &CudaStream,
        args: OutGateArgs<'_>,
    ) -> Result<(), GpuError> {
        let what = "enqueue_out_gate_bf16";
        let OutGateArgs {
            kind,
            attn,
            gate,
            n_head,
            m,
            fault,
            y,
        } = args;
        if n_head == 0 || m == 0 {
            return Err(GpuError::shape(
                what,
                format!("need n_head, m >= 1, got n_head={n_head} m={m}"),
            ));
        }
        if kind != OutGate::Proj {
            return Err(GpuError::shape(
                what,
                format!("{kind:?} is not supported by attn_out_gate_sigmoid_bf16 (takes Proj)"),
            ));
        }
        let n = n_head * m * HEAD;
        let pairs = n / 2;
        if attn.len() < n || gate.len() < n || y.len() < pairs {
            return Err(GpuError::shape(
                what,
                format!(
                    "attn.len() {} / gate.len() {} (need {n}), y.len() {} (need {pairs})",
                    attn.len(),
                    gate.len(),
                    y.len()
                ),
            ));
        }
        let grid = launch_u32(what, "grid", pairs.div_ceil(OUT_GATE_THREADS as usize))?;
        let n_head = launch_u32(what, "n_head", n_head)?;
        let m = launch_u32(what, "m", m)?;
        let cfg = LaunchConfig1D::new(grid, OUT_GATE_THREADS, 0);
        let prep = self.module.prepare_attn_out_gate_sigmoid_bf16(cfg)?;
        self.module
            .attn_out_gate_sigmoid_bf16(stream, &prep, attn, gate, n_head, m, fault, y)?;
        Ok(())
    }
}

/// The host rule of [`OutGateKernels::enqueue_out_gate`]: the module doc's
/// numeric contract, op for op, over `attn.len()` values; a value whose
/// input or product is not finite is NaN.
///
/// # Panics
///
/// When `gate` is shorter than `attn`.
#[must_use]
pub fn out_gate_host(attn: &[f32], gate: &[f32]) -> Vec<f32> {
    attn.iter()
        .zip(gate)
        .map(|(&a, &g)| {
            let out = a * sigmoid(g);
            if a.is_finite() && g.is_finite() && out.is_finite() {
                out
            } else {
                f32::NAN
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::out_gate_host;
    use crate::linear::sigmoid;

    /// The host rule against `a / (1 + e^-g)` in f64: the exp polynomial's
    /// 2.5 ulp at most through `1 + e`, and the sum, the division and the
    /// product each half an ulp, under 8e-7 relative.
    #[test]
    fn out_gate_is_attn_times_sigmoid() {
        let n = 1u16 << 12;
        let a: Vec<f32> = (0..n).map(|i| (f32::from(i) * 0.37).sin() * 3.0).collect();
        let g: Vec<f32> = (0..n).map(|i| (f32::from(i) * 0.11).cos() * 9.0).collect();
        let y = out_gate_host(&a, &g);
        for (i, ((&a, &g), &y)) in a.iter().zip(&g).zip(&y).enumerate() {
            let want = f64::from(a) / (1.0 + (-f64::from(g)).exp());
            let err = (f64::from(y) - want).abs();
            assert!(err <= 8e-7 * want.abs() + 1e-30, "i={i}: {y} vs {want}");
            assert_eq!(y.to_bits(), (a * sigmoid(g)).to_bits());
        }
    }

    /// A non-finite input or product is NaN, never a plausible value: an
    /// infinite gate with a finite `attn` would otherwise pass `attn`
    /// through.
    #[test]
    fn out_gate_writes_nan_for_a_non_finite_value() {
        let y = out_gate_host(
            &[1.0, f32::NAN, 1.0, f32::INFINITY, 2.0],
            &[f32::INFINITY, 1.0, f32::NAN, 1.0, 0.5],
        );
        assert!(y[..4].iter().all(|v| v.is_nan()));
        assert!(y[4].is_finite());
    }
}
