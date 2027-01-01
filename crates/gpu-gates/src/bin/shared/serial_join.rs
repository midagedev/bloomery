//! `bench_picks`' other side of the card sum's join: the same value, one slot after another. A slot's place is read, its
//! row and weight, and their product waited for before the next slot's place, so a warp holds one row's read at a time
//! where `card_slots::card_acc_at` holds all of them. No engine path launches it.

use bloomery_gpu::card_slots::{CardJoin, DownRows};
use bloomery_gpu::hybrid::HOST;
use bloomery_gpu::q8f32::RowValues;
use bloomery_gpu::{FaultSink, FaultSite, Gpu, GpuError};
use bloomery_gpu_gates::GateError;
use cuda_core::{CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::float::{add_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

/// Slots a token the two entries sum.
pub const SLOTS: usize = 10;
/// Threads of a block, one a value.
const THREADS: u32 = 256;

/// Value `i` of the gated join of [`SLOTS`] slots a token.
///
/// # Safety
///
/// The entries' launch contract, and `i < n · m`.
#[inline(always)]
unsafe fn serial_value(
    i: usize,
    down: impl RowValues,
    (w, sel, sh): (&[f32], &[u32], &[f32]),
    (n, n_card): (usize, u32),
    fault: FaultSink,
) -> f32 {
    let (t, d) = (i / n, i % n);
    let mut acc = 0.0f32;
    for j in 0..SLOTS {
        thread::__unroll_config::<0>();
        let s = t * SLOTS + j;
        // SAFETY: t < m and j < SLOTS, inside the lengths of this fn's contract.
        let place = unsafe { *sel.get_unchecked(s) };
        if place < n_card {
            // SAFETY: as the place's, d < n.
            let (ws, ds) = unsafe { (*w.get_unchecked(t * (SLOTS + 1) + j), down.at(s * n + d)) };
            acc = ds.mul_add(ws, acc);
        } else if place != HOST {
            if d == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            acc = f32::NAN;
        }
    }
    // SAFETY: i < n · m <= sh.len(), and t's last weight is the gate.
    let (s, g) = unsafe {
        (
            *sh.get_unchecked(i),
            *w.get_unchecked(t * (SLOTS + 1) + SLOTS),
        )
    };
    let out = add_rn_f32(add_rn_f32(0.0, acc), mul_rn_f32(s, g));
    if !(acc.is_finite() & s.is_finite() & g.is_finite() & out.is_finite()) {
        fault.raise(FaultSite::F32Product);
    }
    out
}

#[cuda_module]
mod serial_join_kernels {
    use super::*;

    /// The join over F32 down rows, one thread a value.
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
            down.len() >= 10 * n * m,
            w.len() >= 11 * m,
            sel.len() >= 10 * m,
            sh.len() >= n * m,
            y.len() >= n * m
        )
    )]
    pub fn serial_join(
        down: &[f32],
        w: &[f32],
        sel: &[u32],
        sh: &[f32],
        n: u32,
        m: u32,
        n_card: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        if i >= n as usize * m as usize {
            return;
        }
        // SAFETY: i < n · m, and the launch contract is the helper's.
        let v = unsafe { serial_value(i, down, (w, sel, sh), (n as usize, n_card), fault) };
        // SAFETY: i < n · m <= y.len(); thread i is y[i]'s only writer.
        unsafe { *y.get_unchecked_mut(i) = v };
    }

    /// [`serial_join`] over BF16 down rows, each cell widened exactly.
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
            down.len() >= 10 * n * m,
            w.len() >= 11 * m,
            sel.len() >= 10 * m,
            sh.len() >= n * m,
            y.len() >= n * m
        )
    )]
    pub fn serial_join_bf16(
        down: &[u16],
        w: &[f32],
        sel: &[u32],
        sh: &[f32],
        n: u32,
        m: u32,
        n_card: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        if i >= n as usize * m as usize {
            return;
        }
        // SAFETY: i < n · m, and the launch contract is the helper's.
        let v = unsafe { serial_value(i, down, (w, sel, sh), (n as usize, n_card), fault) };
        // SAFETY: i < n · m <= y.len(); thread i is y[i]'s only writer.
        unsafe { *y.get_unchecked_mut(i) = v };
    }
}

/// The serial join's entries, loaded.
pub struct SerialJoin(serial_join_kernels::LoadedModule);

impl SerialJoin {
    pub fn load(gpu: &Gpu) -> Result<SerialJoin, GateError> {
        // SAFETY: the module is this crate's own `serial_join_kernels`, built with the binary.
        let m = unsafe { bloomery_gpu::shared_module!(serial_join_kernels, gpu.context())? };
        Ok(SerialJoin(m))
    }

    /// The join of `a` ([`SLOTS`] slots a token, the gate the weight behind them) into `y`; another shape and a buffer
    /// short of it are refused by name.
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        a: &CardJoin<'_>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "SerialJoin::enqueue";
        let nm = a.n * a.m;
        let ok = nm != 0
            && (a.n_used, a.w_pitch, a.shared.gate) == (SLOTS, SLOTS + 1, Some(SLOTS))
            && a.down.cells() >= SLOTS * nm
            && a.w.len() >= a.w_pitch * a.m
            && a.sel.len() >= SLOTS * a.m
            && a.shared.sh.len() >= nm
            && y.len() >= nm;
        if !ok {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} tokens of {} values, {} slots at a weights pitch of {}: {SLOTS} slots, their gate behind them, \
                     and buffers that hold them",
                    a.m, a.n, a.n_used, a.w_pitch
                ),
            ));
        }
        let word = |v: usize| {
            u32::try_from(v).map_err(|_| GpuError::shape(WHAT, format!("{v} is past a u32")))
        };
        let (n, m, n_card) = (word(a.n)?, word(a.m)?, word(a.n_card)?);
        let cfg = LaunchConfig1D::new(word(nm.div_ceil(THREADS as usize))?, THREADS, 0);
        let (k, sh) = (&self.0, a.shared.sh);
        match a.down {
            DownRows::F32(down) => {
                let prep = k.prepare_serial_join(cfg)?;
                k.serial_join(
                    stream, &prep, down, a.w, a.sel, sh, n, m, n_card, a.fault, y,
                )?;
            }
            DownRows::Bf16(down) => {
                let prep = k.prepare_serial_join_bf16(cfg)?;
                k.serial_join_bf16(
                    stream, &prep, down, a.w, a.sel, sh, n, m, n_card, a.fault, y,
                )?;
            }
        }
        Ok(())
    }
}
