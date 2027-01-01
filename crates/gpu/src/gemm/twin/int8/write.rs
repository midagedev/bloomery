//! The launch that writes a matrix's int8 planes from the file's bytes, an entry a file type.

use super::{RUN, Slot, round, row_scale_at, scales};
use crate::gemm::twin::encode::peak;
use crate::gemm::twin::entries::{SHARED, THREADS};
use crate::gemm::twin::rows::{Iq4Nl, Q2_0, TwinRow};
use crate::gemm::wide_rows::{
    Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs, Q2k, Q3k, Q4k, Q5k, Q6k,
};
use crate::tensor::DeviceTensor;
use crate::{Gpu, GpuError, launch_u32};
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::vector::U32x4;
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use gguf::GgmlType;
use std::sync::Arc;

/// Thread `t`'s sixteen values, sub-block `t` of the matrix in value order: their codes into `q`, and with the fifteen
/// threads beside it the super-block's scale into `s`; an outlier's block is added to word 0 of `over`.
///
/// # Safety
/// The entries' launch contract; `s` holds [`scales`] of the matrix; `sh` is the block's [`SHARED`] words.
#[inline(always)]
unsafe fn body<R: TwinRow>(
    t: usize,
    w: &[u32],
    (halves, k): (usize, usize),
    q: &mut DisjointSlice<u32>,
    s: &mut DisjointSlice<f32>,
    over: &mut DisjointSlice<u32>,
    sh: *mut u32,
) {
    // A thread past the last half runs that half again and stores nothing: the shuffles and the barrier need it. The
    // halves are even, so a live super-block has its sixteen threads.
    let live = t / 8 < halves;
    let half = if live { t / 8 } else { halves - 1 };
    let u = t % 8;
    let (x, hh, uu) = ((half / 2 * R::BB) as u32, (half % 2) as u32, u as u32);
    let r = R::load(w, x, hh, uu);
    let mut a = R::codes(&r, x, hh, uu);
    if !R::RUN {
        // SAFETY: `at` gives each of the half's 32 words to one unit's word, `t % THREADS / 8` is the half's place
        // among the block's 32, and every store is before the barrier.
        unsafe {
            let lines = sh.add(32 * (t % THREADS / 8));
            *lines.add(R::at(u, 0)) = a[0];
            *lines.add(R::at(u, 1)) = a[1];
            *lines.add(R::at(u, 2)) = a[2];
            *lines.add(R::at(u, 3)) = a[3];
        }
        thread::sync_threads();
        // SAFETY: words `4u .. 4u + 4` of the half, 16-byte aligned, written before the barrier.
        a = unsafe { (*sh.add(32 * (t % THREADS / 8) + 4 * u).cast::<U32x4>()).0 };
    }
    let so = R::affine(&r, x, hh, uu);
    // `max` drops a NaN, so a factor that is not finite is an infinite magnitude.
    let finite = so[0].is_finite() & so[1].is_finite();
    let mut amax = if finite { peak(a, so) } else { f32::INFINITY };
    amax = amax.max(warp::shuffle_xor_f32(amax, 1));
    amax = amax.max(warp::shuffle_xor_f32(amax, 2));
    amax = amax.max(warp::shuffle_xor_f32(amax, 4));
    amax = amax.max(warp::shuffle_xor_f32(amax, 8));
    let mut squares = round::energy(a, so);
    squares += warp::shuffle_xor_f32(squares, 1);
    squares += warp::shuffle_xor_f32(squares, 2);
    squares += warp::shuffle_xor_f32(squares, 4);
    squares += warp::shuffle_xor_f32(squares, 8);
    let (scale, inv) = round::scale(amax);
    let v = round::words(a, so, inv);
    if live {
        // SAFETY: sub-block `t < 8 · halves` owns words `4t .. 4t + 4`, 16-byte aligned from an aligned base, which the
        // launcher checks.
        unsafe { *q.as_mut_ptr().add(4 * t).cast::<U32x4>() = U32x4(v) };
        if t.is_multiple_of(16) {
            let blocks = k / RUN;
            let (row, b) = (half / 2 / blocks, half / 2 % blocks);
            // SAFETY: the plane's own index of (row, block), this thread's alone, by this fn's contract.
            unsafe { *s.get_unchecked_mut(row_scale_at(row, b, blocks)) = scale };
            if round::over(amax, squares) {
                // SAFETY: word 0 of the two the contract holds; every access to it is atomic.
                let count = unsafe { DeviceAtomicU32::from_ptr(over.as_mut_ptr()) };
                count.fetch_add(1, AtomicOrdering::Relaxed);
            }
        }
    }
}

macro_rules! write_entries {
    ($($entry:ident, $prepare:ident: $R:ty, $bb:literal, $ty:ident;)*) => {
        $(const _: () = assert!(<$R as TwinRow>::BB == $bb);)*

        #[allow(
            dead_code,
            reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
        )]
        #[cuda_module]
        mod int8_twin_kernels {
            use super::*;

            $(
                /// The matrix's int8 planes ([`body`]).
                #[kernel]
                #[launch_bounds(256)]
                #[launch_contract(
                    domain = 1,
                    block = (256, 1, 1),
                    requires = (
                        halves >= 2,
                        k >= 256,
                        8 * w.len() >= halves * $bb,
                        q.len() >= 32 * halves,
                        over.len() >= 2
                    )
                )]
                pub fn $entry(
                    w: &[u32],
                    halves: u32,
                    k: u32,
                    mut q: DisjointSlice<u32>,
                    mut s: DisjointSlice<f32>,
                    mut over: DisjointSlice<u32>,
                ) {
                    #[allow(
                        static_mut_refs,
                        reason = "shared-memory static accessed through its raw pointer"
                    )]
                    static mut SH: SharedArray<u32, SHARED, 16> = SharedArray::UNINIT;
                    let sh = (&raw mut SH).cast::<u32>();
                    let t = thread::index_1d().get();
                    let dims = (halves as usize, k as usize);
                    // SAFETY: the launch contract, and the scale plane's length, which the launcher checks; `SH` is the
                    // block's.
                    unsafe { body::<$R>(t, w, dims, &mut q, &mut s, &mut over, sh) }
                }
            )*
        }

        impl Kernels {
            /// The planes of the `rows × k` matrix `w` into `slot`, its outliers' blocks into `over`.
            pub(super) fn enqueue(
                &self,
                gpu: &Gpu,
                (ty, w): (GgmlType, &DeviceTensor<u32>),
                (rows, k): (usize, usize),
                slot: &mut Slot,
                over: &mut DeviceBuffer<u32>,
            ) -> Result<(), GpuError> {
                const WHAT: &str = "Int8Twin::write";
                // A matrix's bytes are addressed in 32 bits.
                launch_u32(WHAT, "matrix bytes", 4 * w.buf().len())?;
                if !slot.q.cu_deviceptr().is_multiple_of(16) || slot.s.len() < scales(rows, k) {
                    return Err(GpuError::state(WHAT, "a slot at a 16-byte address, a scale a run"));
                }
                let halves = rows * k / (RUN / 2);
                let blocks = launch_u32(WHAT, "blocks", (8 * halves).div_ceil(THREADS))?;
                let cfg = LaunchConfig1D::new(blocks, THREADS as u32, 0);
                let (halves, k) = (launch_u32(WHAT, "halves", halves)?, launch_u32(WHAT, "k", k)?);
                let (q, s) = (&mut slot.q, &mut slot.s);
                match ty {
                    $(GgmlType::$ty => {
                        let prep = self.module.$prepare(cfg)?;
                        self.module
                            .$entry(gpu.stream(), &prep, w.buf(), halves, k, q, s, over)?;
                    })*
                    ty => {
                        return Err(GpuError::shape(WHAT, format!("{ty}: a type with no int8 twin")));
                    }
                }
                Ok(())
            }
        }
    };
}

pub(super) struct Kernels {
    module: int8_twin_kernels::LoadedModule,
}

impl Kernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<Kernels, GpuError> {
        // SAFETY: this crate owns the embedded device bundle produced for the module below; the launcher checks its
        // launch contract.
        let module = unsafe { crate::shared_module!(int8_twin_kernels, ctx)? };
        Ok(Kernels { module })
    }
}

write_entries! {
    int8_twin_q2k, prepare_int8_twin_q2k: Q2k, 84, Q2_K;
    int8_twin_q3k, prepare_int8_twin_q3k: Q3k, 110, Q3_K;
    int8_twin_q4k, prepare_int8_twin_q4k: Q4k, 144, Q4_K;
    int8_twin_q5k, prepare_int8_twin_q5k: Q5k, 176, Q5_K;
    int8_twin_q6k, prepare_int8_twin_q6k: Q6k, 210, Q6_K;
    int8_twin_iq1s, prepare_int8_twin_iq1s: Iq1S, 50, IQ1_S;
    int8_twin_iq1m, prepare_int8_twin_iq1m: Iq1M, 56, IQ1_M;
    int8_twin_iq2xxs, prepare_int8_twin_iq2xxs: Iq2Xxs, 66, IQ2_XXS;
    int8_twin_iq2xs, prepare_int8_twin_iq2xs: Iq2Xs, 74, IQ2_XS;
    int8_twin_iq2s, prepare_int8_twin_iq2s: Iq2S, 82, IQ2_S;
    int8_twin_iq3xxs, prepare_int8_twin_iq3xxs: Iq3Xxs, 98, IQ3_XXS;
    int8_twin_iq3s, prepare_int8_twin_iq3s: Iq3S, 110, IQ3_S;
    int8_twin_iq4xs, prepare_int8_twin_iq4xs: Iq4Xs, 136, IQ4_XS;
    int8_twin_q2_0, prepare_int8_twin_q2_0: Q2_0, 72, Q2_0;
    int8_twin_iq4_nl, prepare_int8_twin_iq4_nl: Iq4Nl, 144, IQ4_NL;
}
