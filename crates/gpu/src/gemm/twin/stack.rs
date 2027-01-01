//! The NVFP4 twin of a layer's routed stacks, each expert with a tensor scale of its own.
//!
//! A stack's slots change hands between walks (the residency machine) and within one (the expert stream's ring), so no
//! load-time reading of its largest values holds. [`StackTwin::write`] reads them where it writes: one launch takes each
//! expert's largest magnitude, a second makes the planes under the power of two that magnitude gives and leaves it as the
//! expert's scale. Neither waits for the host. A slot whose bytes are no expert's has a scale of its own and moves no
//! other; one with no finite magnitude has a NaN scale, and so has every product that reads it.
//!
//! The rounding and the order of values are [`super`]'s: sixteen consecutive values a sub-block, over the stack's bytes as
//! one run. An expert is whole super-blocks of 256 values, whatever its row's width.

use super::{STEP, TwinPlanes};
use crate::tensor::DeviceTensor;
use crate::{DeviceBufferRaw, Gpu, GpuError};
use cuda_core::DeviceBuffer;
use gguf::GgmlType;

/// One stack's planes, scales and largest magnitudes.
struct Planes {
    q: DeviceBuffer<u32>,
    e: DeviceBuffer<u32>,
    scales: DeviceBuffer<f32>,
    peaks: DeviceBuffer<u32>,
}

/// The planes of a layer's three stacks (gate, up and down), which layers and halves take turns in.
pub(crate) struct StackTwin {
    #[cfg(bloomery_nvfp4_mma)]
    kernels: entries::Kernels,
    planes: [Planes; 3],
    /// Values an expert holds in each stack.
    values: usize,
    /// Experts a stack's planes have room for.
    room: usize,
}

impl StackTwin {
    /// Whether a stack of type `ty` has a twin on this build: the types of a Flash-Next GSQ-RCO file, its dense matrices'
    /// among them (a matrix is a stack of one expert).
    #[must_use]
    pub(crate) fn takes(ty: GgmlType) -> bool {
        crate::NATIVE_FP4
            && matches!(
                ty,
                GgmlType::IQ2_XXS
                    | GgmlType::IQ2_XS
                    | GgmlType::IQ2_S
                    | GgmlType::IQ3_XXS
                    | GgmlType::IQ3_S
                    | GgmlType::Q2_0
                    | GgmlType::IQ4_NL
                    | GgmlType::IQ4_XS
                    | GgmlType::Q4_K
                    | GgmlType::Q5_K
                    | GgmlType::Q6_K
            )
    }

    /// Room for three stacks of up to `room` experts of `values` values. Load-time only. Refused by name: a build without
    /// the native FP4 product, and an expert of no whole groups of four half super-blocks, which a warp reads at once.
    pub(crate) fn new(gpu: &Gpu, room: usize, values: usize) -> Result<StackTwin, GpuError> {
        const WHAT: &str = "StackTwin::new";
        if room == 0 || values == 0 || !values.is_multiple_of(512) {
            return Err(GpuError::shape(
                WHAT,
                format!("{room} experts of {values} values: whole pairs of super-blocks wanted"),
            ));
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = gpu;
            Err(GpuError::state(WHAT, "a build with the native FP4 product"))
        }
        #[cfg(bloomery_nvfp4_mma)]
        Ok(StackTwin {
            kernels: entries::Kernels::load(gpu.context())?,
            planes: StackTwin::cut(gpu, room, values)?,
            values,
            room,
        })
    }

    #[cfg(bloomery_nvfp4_mma)]
    fn cut(gpu: &Gpu, room: usize, values: usize) -> Result<[Planes; 3], GpuError> {
        let stream = gpu.stream();
        let one = || {
            Ok::<_, GpuError>(Planes {
                q: DeviceBuffer::zeroed(stream, room * values / 8)?,
                e: DeviceBuffer::zeroed(stream, room * values / STEP)?,
                scales: DeviceBuffer::zeroed(stream, room)?,
                peaks: DeviceBuffer::zeroed(stream, room)?,
            })
        };
        Ok([one()?, one()?, one()?])
    }

    /// Write the planes and scales of the stack `w` of type `ty`, `experts` of them, as stack `at` (0 the gate, 1 the up, 2
    /// the down): a fill and two launches on the engine stream, no allocation, no wait. The products that read them are
    /// enqueued behind it, before the next write of `at`.
    pub(crate) fn write(
        &mut self,
        gpu: &Gpu,
        at: usize,
        (ty, w): (GgmlType, &DeviceTensor<u32>),
        experts: usize,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "StackTwin::write";
        if !StackTwin::takes(ty) {
            return Err(GpuError::shape(
                WHAT,
                format!("stack {at} is {ty}: a type with no NVFP4 twin of a stack"),
            ));
        }
        if experts == 0 || experts > self.room {
            return Err(GpuError::shape(
                WHAT,
                format!("stack {at}: {experts} experts in room for {}", self.room),
            ));
        }
        let p = (self.planes.get_mut(at))
            .ok_or_else(|| GpuError::shape(WHAT, format!("stack {at} of a layer's three")))?;
        p.peaks.zero_raw(gpu.stream())?;
        #[cfg(bloomery_nvfp4_mma)]
        {
            let halves = self.values / 128;
            self.kernels
                .enqueue(gpu, (ty, w), (experts, halves), true, p)?;
            self.kernels
                .enqueue(gpu, (ty, w), (experts, halves), false, p)?;
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        let _ = w;
        Ok(())
    }

    /// The planes of stack `at`'s first `experts` experts, rows of `k` values, as the last [`StackTwin::write`] left them.
    pub(crate) fn planes(
        &self,
        at: usize,
        experts: usize,
        k: usize,
    ) -> Result<TwinPlanes<'_>, GpuError> {
        let p = &self.planes[at];
        let rows = experts * self.values / k;
        Ok(TwinPlanes {
            qs: DeviceTensor::window_of(&p.q, 0, rows, k / 8)?,
            e: DeviceTensor::window_of(&p.e, 0, rows, k / STEP)?,
            scales: DeviceTensor::window_of(&p.scales, 0, experts, 1)?,
        })
    }

    /// The scales of stack `at`, read back: a gate's.
    #[cfg(all(test, bloomery_nvfp4_mma))]
    pub(super) fn scales_host(&self, gpu: &Gpu, at: usize) -> Result<Vec<f32>, GpuError> {
        Ok(self.planes[at].scales.to_host_vec(gpu.stream())?)
    }
}

#[cfg(bloomery_nvfp4_mma)]
mod entries {
    use super::super::encode;
    use super::super::entries::{CardPack, SHARED, THREADS, global_max};
    use super::super::rows::{Iq4Nl, Q2_0, TwinRow};
    use super::Planes;
    use crate::gemm::wide_rows::{Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs, Q4k, Q5k, Q6k};
    use crate::tensor::DeviceTensor;
    use crate::{Gpu, GpuError};
    use cuda_core::{CudaContext, LaunchConfig1D};
    use cuda_device::vector::U32x4;
    use cuda_device::{
        DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
    };
    use cuda_host::cuda_module;
    use gguf::GgmlType;
    use std::sync::Arc;

    /// Thread `t`'s sub-block, sub-block `t` of the stack in value order, its expert the one of `per` halves it lies in:
    /// under `measure` the bits of the expert's largest magnitude into its word of `peak`; else its codes and scale byte
    /// into `q` and `e` under the frame of that magnitude, which the expert's first thread leaves in `scales`. The entry
    /// reads `t`: a plain function's `thread::index_1d` is the host's stub.
    ///
    /// # Safety
    /// The entries' launch contract, `per` a multiple of four; `sh` is the block's [`SHARED`] words; under `measure` off
    /// no launch writes `peak`.
    #[inline(always)]
    #[allow(
        clippy::too_many_arguments,
        reason = "an entry's arguments and its shared memory (rust-quality R8)"
    )]
    unsafe fn body<R: TwinRow>(
        t: usize,
        w: &[u32],
        halves: usize,
        per: usize,
        measure: bool,
        q: &mut DisjointSlice<u32>,
        e: &mut DisjointSlice<u32>,
        scales: &mut DisjointSlice<f32>,
        peak: &mut DisjointSlice<u32>,
        sh: *mut u32,
    ) {
        // A thread past the last half runs that half again and stores nothing: its warp's shuffles and the
        // block's barriers need it.
        let live = t / 8 < halves;
        let half = if live { t / 8 } else { halves - 1 };
        let u = t % 8;
        let (x, hh, uu) = ((half / 2 * R::BB) as u32, (half % 2) as u32, u as u32);
        let r = R::load(w, x, hh, uu);
        let mut a = R::codes(&r, x, hh, uu);
        if !R::RUN {
            // SAFETY: `at` gives each of the half's 32 words to one unit's word, `t % THREADS / 8` is the
            // half's place among the block's 32, and every store is before the barrier.
            unsafe {
                let rows = sh.add(32 * (t % THREADS / 8));
                *rows.add(R::at(u, 0)) = a[0];
                *rows.add(R::at(u, 1)) = a[1];
                *rows.add(R::at(u, 2)) = a[2];
                *rows.add(R::at(u, 3)) = a[3];
            }
            thread::sync_threads();
            // SAFETY: words `4u .. 4u + 4` of the half, 16-byte aligned, written before the barrier.
            a = unsafe { (*sh.add(32 * (t % THREADS / 8) + 4 * u).cast::<U32x4>()).0 };
        }
        let so = R::affine(&r, x, hh, uu);
        // The warp's four halves are one expert's, `per` being a multiple of four; past the last half, the last's.
        let expert = half / per;
        if measure {
            let mut top = encode::peak(a, so).to_bits();
            let mut d = 16;
            while d > 0 {
                top = top.max(warp::shuffle_xor(top, d));
                d /= 2;
            }
            if t % 32 == 0 {
                // SAFETY: `expert < halves / per <= peak.len()` by the launch contract; this launch only reduces
                // into it.
                unsafe { global_max(core::ptr::from_mut(peak.get_unchecked_mut(expert)), top) };
            }
            return;
        }
        // SAFETY: as above; no thread of this launch writes it.
        let frame =
            encode::frame_or_nan(f32::from_bits(unsafe { *peak.get_unchecked_mut(expert) }));
        let (codes, byte) = encode::sub_block::<CardPack>(a, so, frame);
        let mut word = byte << (8 * (u & 3));
        word |= warp::shuffle_xor(word, 1);
        word |= warp::shuffle_xor(word, 2);
        if live {
            // SAFETY: sub-block `t < 8 · halves` owns words `2t` and `2t + 1`.
            unsafe {
                *q.get_unchecked_mut(2 * t) = codes[0];
                *q.get_unchecked_mut(2 * t + 1) = codes[1];
            }
            if u & 3 == 0 {
                // SAFETY: the first of four sub-blocks owns their scale word.
                unsafe { *e.get_unchecked_mut(t / 4) = word };
            }
            if t == 8 * per * expert {
                // SAFETY: an expert's first thread owns its scale.
                unsafe { *scales.get_unchecked_mut(expert) = frame };
            }
        }
    }

    macro_rules! stack_entries {
        ($($entry:ident: $R:ty, $bb:literal;)*) => {
            $(const _: () = assert!(<$R as TwinRow>::BB == $bb);)*

            #[allow(
                dead_code,
                reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
            )]
            #[cuda_module]
            mod stack_twin_kernels {
                use super::*;

                $(
                    /// The stack's NVFP4 planes and scales, or its experts' largest magnitudes ([`body`]).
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
                            halves >= 1,
                            per >= 4,
                            8 * w.len() >= halves * $bb,
                            q.len() >= 16 * halves,
                            e.len() >= 2 * halves,
                            scales.len() * per >= halves,
                            peak.len() * per >= halves
                        )
                    )]
                    pub fn $entry(
                        w: &[u32],
                        halves: u32,
                        per: u32,
                        measure: u32,
                        mut q: DisjointSlice<u32>,
                        mut e: DisjointSlice<u32>,
                        mut scales: DisjointSlice<f32>,
                        mut peak: DisjointSlice<u32>,
                    ) {
                        #[allow(
                            static_mut_refs,
                            reason = "shared-memory static accessed through its raw pointer"
                        )]
                        static mut SH: SharedArray<u32, SHARED, 16> = SharedArray::UNINIT;
                        let sh = (&raw mut SH).cast::<u32>();
                        // SAFETY: the launch contract, and the host hands over whole experts of a multiple of four
                        // halves; `SH` is the block's.
                        unsafe {
                            body::<$R>(
                                thread::index_1d().get(),
                                w,
                                halves as usize,
                                per as usize,
                                measure != 0,
                                &mut q,
                                &mut e,
                                &mut scales,
                                &mut peak,
                                sh,
                            )
                        }
                    }
                )*
            }
        };
    }

    stack_entries! {
        stack_twin_iq2xxs: Iq2Xxs, 66;
        stack_twin_iq2xs: Iq2Xs, 74;
        stack_twin_iq2s: Iq2S, 82;
        stack_twin_iq3xxs: Iq3Xxs, 98;
        stack_twin_iq3s: Iq3S, 110;
        stack_twin_q2_0: Q2_0, 72;
        stack_twin_iq4_nl: Iq4Nl, 144;
        stack_twin_iq4xs: Iq4Xs, 136;
        stack_twin_q4k: Q4k, 144;
        stack_twin_q5k: Q5k, 176;
        stack_twin_q6k: Q6k, 210;
    }

    pub(super) struct Kernels {
        module: stack_twin_kernels::LoadedModule,
    }

    impl Kernels {
        /// Load this file's device bundle into `ctx`. Load-time only.
        pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<Kernels, GpuError> {
            // SAFETY: this crate owns the embedded device bundle produced for the module above; the launcher
            // checks its launch contract.
            let module = unsafe { crate::shared_module!(stack_twin_kernels, ctx)? };
            Ok(Kernels { module })
        }

        /// The largest magnitudes of the `experts` of `w`, `per` halves each, or under them its planes and scales.
        pub(super) fn enqueue(
            &self,
            gpu: &Gpu,
            (ty, w): (GgmlType, &DeviceTensor<u32>),
            (experts, per): (usize, usize),
            measure: bool,
            p: &mut Planes,
        ) -> Result<(), GpuError> {
            const WHAT: &str = "StackTwin::write";
            let as_u32 = |what: &'static str, n: usize| {
                u32::try_from(n)
                    .map_err(|_| GpuError::shape(WHAT, format!("a stack of {ty}: {what} {n}")))
            };
            // A stack's bytes are addressed in 32 bits.
            as_u32("bytes", 4 * w.buf().len())?;
            let halves = experts * per;
            let cfg = LaunchConfig1D::new(
                as_u32("blocks", (8 * halves).div_ceil(THREADS))?,
                THREADS as u32,
                0,
            );
            let (halves, per) = (
                as_u32("halves", halves)?,
                as_u32("an expert's halves", per)?,
            );
            macro_rules! launch {
                ($prepare:ident, $entry:ident) => {{
                    let prep = self.module.$prepare(cfg)?;
                    self.module.$entry(
                        gpu.stream(),
                        &prep,
                        w.buf(),
                        halves,
                        per,
                        u32::from(measure),
                        &mut p.q,
                        &mut p.e,
                        &mut p.scales,
                        &mut p.peaks,
                    )?;
                }};
            }
            match ty {
                GgmlType::IQ2_XXS => launch!(prepare_stack_twin_iq2xxs, stack_twin_iq2xxs),
                GgmlType::IQ2_XS => launch!(prepare_stack_twin_iq2xs, stack_twin_iq2xs),
                GgmlType::IQ2_S => launch!(prepare_stack_twin_iq2s, stack_twin_iq2s),
                GgmlType::IQ3_XXS => launch!(prepare_stack_twin_iq3xxs, stack_twin_iq3xxs),
                GgmlType::IQ3_S => launch!(prepare_stack_twin_iq3s, stack_twin_iq3s),
                GgmlType::Q2_0 => launch!(prepare_stack_twin_q2_0, stack_twin_q2_0),
                GgmlType::IQ4_NL => launch!(prepare_stack_twin_iq4_nl, stack_twin_iq4_nl),
                GgmlType::IQ4_XS => launch!(prepare_stack_twin_iq4xs, stack_twin_iq4xs),
                GgmlType::Q4_K => launch!(prepare_stack_twin_q4k, stack_twin_q4k),
                GgmlType::Q5_K => launch!(prepare_stack_twin_q5k, stack_twin_q5k),
                GgmlType::Q6_K => launch!(prepare_stack_twin_q6k, stack_twin_q6k),
                ty => {
                    return Err(GpuError::shape(
                        WHAT,
                        format!("a stack of {ty}: a type with no NVFP4 twin of a stack"),
                    ));
                }
            }
            Ok(())
        }
    }
}
