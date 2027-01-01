//! The MXFP8 twin of a low-bit matrix, dense or a routed stack, made on the card from the file's bytes.
//!
//! Thirty-two consecutive values of a row, two of [`super`]'s sub-blocks, take one UE8M0 scale, the least power of two
//! that brings their largest magnitude to 448 or under ([`ue8m0_block`]), and each value the nearest E4M3 one of it, ties
//! to even: the planes [`crate::q8f32::e4m3_planes`] cuts of an MXFP8 file. A scale holds any f32's octave, so a slot
//! needs no frame and no largest value read before it: one launch a matrix, whose experts are runs of its rows. A block
//! with a value that is not finite has the format's largest scale and the E4M3 codes the conversion gives it.

use crate::q8f32::{E4m3Scales, E4m3Weight};
use crate::tensor::{DeviceTensor, TensorWindow};
use crate::{Gpu, GpuError};
use cuda_core::DeviceBuffer;
use gguf::GgmlType;

/// Values an MXFP8 scale word covers.
const STEP: usize = 128;

struct Slot {
    q: DeviceBuffer<u32>,
    e: DeviceBuffer<u32>,
    values: usize,
}

/// Slots of MXFP8 planes, which matrices take turns in.
pub(crate) struct Fp8Twin {
    #[cfg(bloomery_nvfp4_mma)]
    kernels: entries::Kernels,
    slots: Vec<Slot>,
}

/// A matrix's planes in a slot.
pub(crate) struct Fp8Planes<'a> {
    qs: TensorWindow<'a, u32>,
    e: TensorWindow<'a, u32>,
}

impl Fp8Planes<'_> {
    /// The planes as a dense tile's weight.
    pub(crate) fn dense(&self) -> E4m3Weight<'_> {
        E4m3Weight {
            qs: &self.qs,
            e: &self.e,
            scales: E4m3Scales::Mxfp8,
        }
    }
}

impl Fp8Twin {
    /// Whether a matrix of type `ty` has a twin on this build.
    #[must_use]
    pub(crate) fn takes(ty: GgmlType) -> bool {
        crate::NATIVE_FP4
            && matches!(
                ty,
                GgmlType::Q2_K
                    | GgmlType::Q3_K
                    | GgmlType::Q4_K
                    | GgmlType::Q5_K
                    | GgmlType::Q6_K
                    | GgmlType::IQ1_S
                    | GgmlType::IQ1_M
                    | GgmlType::IQ2_XXS
                    | GgmlType::IQ2_XS
                    | GgmlType::IQ2_S
                    | GgmlType::IQ3_XXS
                    | GgmlType::IQ3_S
                    | GgmlType::IQ4_XS
                    | GgmlType::Q2_0
                    | GgmlType::IQ4_NL
            )
    }

    /// A slot of each of `values` values. Load-time only. Refused by name: a build without the native FP8 product, and a
    /// slot of no whole super-blocks.
    pub(crate) fn new(gpu: &Gpu, values: &[usize]) -> Result<Fp8Twin, GpuError> {
        const WHAT: &str = "Fp8Twin::new";
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = (gpu, values);
            Err(GpuError::state(WHAT, "a build with the native FP8 product"))
        }
        #[cfg(bloomery_nvfp4_mma)]
        {
            let slots = (values.iter())
                .map(|&values| Fp8Twin::cut(gpu, WHAT, values))
                .collect::<Result<_, _>>()?;
            Ok(Fp8Twin {
                kernels: entries::Kernels::load(gpu.context())?,
                slots,
            })
        }
    }

    #[cfg(bloomery_nvfp4_mma)]
    fn cut(gpu: &Gpu, what: &'static str, values: usize) -> Result<Slot, GpuError> {
        if values == 0 || !values.is_multiple_of(256) {
            return Err(GpuError::shape(
                what,
                format!("a slot of {values} values: whole super-blocks wanted"),
            ));
        }
        Ok(Slot {
            q: DeviceBuffer::zeroed(gpu.stream(), values / 4)?,
            e: DeviceBuffer::zeroed(gpu.stream(), values / STEP)?,
            values,
        })
    }

    /// Write the planes of the first `values` values of `w`, a matrix of type `ty`, into slot `at`: one launch on the
    /// engine stream, no allocation, no wait. The products that read them are enqueued behind it, before the slot's next
    /// write.
    pub(crate) fn write(
        &mut self,
        gpu: &Gpu,
        at: usize,
        (ty, w): (GgmlType, &DeviceTensor<u32>),
        values: usize,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Fp8Twin::write";
        if !Fp8Twin::takes(ty) {
            return Err(GpuError::shape(
                WHAT,
                format!("slot {at}: {ty}, a type with no MXFP8 twin"),
            ));
        }
        let slots = self.slots.len();
        let slot = (self.slots.get_mut(at))
            .ok_or_else(|| GpuError::shape(WHAT, format!("slot {at} of {slots}")))?;
        if values == 0 || values > slot.values || !values.is_multiple_of(256) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "slot {at}: {values} values of {ty} in room for {}",
                    slot.values
                ),
            ));
        }
        #[cfg(bloomery_nvfp4_mma)]
        self.kernels.enqueue(gpu, (ty, w), values / STEP, slot)?;
        #[cfg(not(bloomery_nvfp4_mma))]
        let _ = (gpu, w);
        Ok(())
    }

    /// Slot `at`'s planes as `rows` rows of `k` values, as the last [`Fp8Twin::write`] left them.
    pub(crate) fn planes(
        &self,
        at: usize,
        (rows, k): (usize, usize),
    ) -> Result<Fp8Planes<'_>, GpuError> {
        let slot = &self.slots[at];
        Ok(Fp8Planes {
            qs: DeviceTensor::window_of(&slot.q, 0, rows, k / 4)?,
            e: DeviceTensor::window_of(&slot.e, 0, rows, k / STEP)?,
        })
    }
}

/// The rounding of half a block, the same on the card and the host.
#[cfg(any(bloomery_nvfp4_mma, test))]
mod round {
    use super::super::encode::four;

    /// The E4M3 codes of `lo` (low byte) and `hi`: nearest, ties to even, past 448 the 448.
    pub(super) trait Round {
        fn pair(lo: f32, hi: f32) -> u32;
    }

    /// The four code words of sixteen values `s·A + o`, `A` the int8 values of `a` in value order, each times `inv`.
    /// Straight-line code, no loop: a loop over an indexed array keeps the array in a local depot.
    #[inline(always)]
    pub(super) fn words<R: Round>(a: [u32; 4], so: [f32; 2], inv: f32) -> [u32; 4] {
        let word = |a: u32| {
            let v = four(a, so);
            R::pair(v[0] * inv, v[1] * inv) | (R::pair(v[2] * inv, v[3] * inv) << 16)
        };
        [word(a[0]), word(a[1]), word(a[2]), word(a[3])]
    }

    /// A block's scale byte for its largest magnitude, and the inverse scale: `ue8m0_block`'s (`gemm/nvfp4mma.rs`), which
    /// a build without the native products has not.
    #[inline(always)]
    pub(super) fn scale(amax: f32) -> (u32, f32) {
        let bits = (amax * (1.0 / 448.0)).to_bits();
        let exp = ((bits >> 23) + u32::from(bits & 0x7f_ffff != 0)).clamp(10, 254);
        (exp, f32::from_bits((254 - exp) << 23))
    }
}

#[cfg(bloomery_nvfp4_mma)]
mod entries {
    use super::super::encode;
    use super::super::entries::{SHARED, THREADS};
    use super::super::rows::{Iq4Nl, Q2_0, TwinRow};
    use super::Slot;
    use super::round::{self, Round};
    use crate::gemm::wide_rows::{
        Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs, Q2k, Q3k, Q4k, Q5k, Q6k,
    };
    use crate::tensor::DeviceTensor;
    use crate::{Gpu, GpuError};
    use cuda_core::{CudaContext, LaunchConfig1D};
    use cuda_device::convert::cvt_rn_satfinite_e4m3x2_f32;
    use cuda_device::vector::U32x4;
    use cuda_device::{
        DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
    };
    use cuda_host::cuda_module;
    use gguf::GgmlType;
    use std::sync::Arc;

    /// The card's own E4M3 conversion.
    struct CardRound;

    impl Round for CardRound {
        #[inline(always)]
        fn pair(lo: f32, hi: f32) -> u32 {
            u32::from(cvt_rn_satfinite_e4m3x2_f32(lo, hi))
        }
    }

    /// Thread `t`'s sixteen values, sub-block `t` of the matrix in value order: their codes into `q` and, with the seven
    /// threads of its half, the half's four scale bytes into `e`. The entry reads `t`: a plain function's
    /// `thread::index_1d` is the host's stub.
    ///
    /// # Safety
    /// The entries' launch contract; `sh` is the block's [`SHARED`] words.
    #[inline(always)]
    unsafe fn body<R: TwinRow>(
        t: usize,
        w: &[u32],
        halves: usize,
        q: &mut DisjointSlice<u32>,
        e: &mut DisjointSlice<u32>,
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
        // A block of 32 is this thread's sixteen values and its pair's.
        let own = encode::peak(a, so);
        let (exp, inv) = round::scale(own.max(warp::shuffle_xor_f32(own, 1)));
        let v = round::words::<CardRound>(a, so, inv);
        let mut word = exp << (8 * (u / 2));
        word |= warp::shuffle_xor(word, 2);
        word |= warp::shuffle_xor(word, 4);
        if live {
            // SAFETY: sub-block `t < 8 · halves` owns words `4t .. 4t + 4`, 16-byte aligned from an aligned
            // base, which the launcher checks.
            unsafe { *q.as_mut_ptr().add(4 * t).cast::<U32x4>() = U32x4(v) };
            if u == 0 {
                // SAFETY: the first of a half's eight sub-blocks owns their scale word.
                unsafe { *e.get_unchecked_mut(t / 8) = word };
            }
        }
    }

    macro_rules! fp8_entries {
        ($($entry:ident: $R:ty, $bb:literal;)*) => {
            $(const _: () = assert!(<$R as TwinRow>::BB == $bb);)*

            #[allow(
                dead_code,
                reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
            )]
            #[cuda_module]
            mod fp8_twin_kernels {
                use super::*;

                $(
                    /// The matrix's MXFP8 planes ([`body`]).
                    #[kernel]
                    #[launch_bounds(256)]
                    #[launch_contract(
                        domain = 1,
                        block = (256, 1, 1),
                        requires = (
                            halves >= 1,
                            8 * w.len() >= halves * $bb,
                            q.len() >= 32 * halves,
                            e.len() >= halves
                        )
                    )]
                    pub fn $entry(
                        w: &[u32],
                        halves: u32,
                        mut q: DisjointSlice<u32>,
                        mut e: DisjointSlice<u32>,
                    ) {
                        #[allow(
                            static_mut_refs,
                            reason = "shared-memory static accessed through its raw pointer"
                        )]
                        static mut SH: SharedArray<u32, SHARED, 16> = SharedArray::UNINIT;
                        let sh = (&raw mut SH).cast::<u32>();
                        // SAFETY: the launch contract; `SH` is the block's.
                        unsafe {
                            body::<$R>(
                                thread::index_1d().get(),
                                w,
                                halves as usize,
                                &mut q,
                                &mut e,
                                sh,
                            )
                        }
                    }
                )*
            }
        };
    }

    fp8_entries! {
        fp8_twin_q2k: Q2k, 84;
        fp8_twin_q3k: Q3k, 110;
        fp8_twin_q4k: Q4k, 144;
        fp8_twin_q5k: Q5k, 176;
        fp8_twin_q6k: Q6k, 210;
        fp8_twin_iq1s: Iq1S, 50;
        fp8_twin_iq1m: Iq1M, 56;
        fp8_twin_iq2xxs: Iq2Xxs, 66;
        fp8_twin_iq2xs: Iq2Xs, 74;
        fp8_twin_iq2s: Iq2S, 82;
        fp8_twin_iq3xxs: Iq3Xxs, 98;
        fp8_twin_iq3s: Iq3S, 110;
        fp8_twin_iq4xs: Iq4Xs, 136;
        fp8_twin_q2_0: Q2_0, 72;
        fp8_twin_iq4_nl: Iq4Nl, 144;
    }

    pub(super) struct Kernels {
        module: fp8_twin_kernels::LoadedModule,
    }

    impl Kernels {
        /// Load this file's device bundle into `ctx`. Load-time only.
        pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<Kernels, GpuError> {
            // SAFETY: this crate owns the embedded device bundle produced for the module above; the launcher
            // checks its launch contract.
            let module = unsafe { crate::shared_module!(fp8_twin_kernels, ctx)? };
            Ok(Kernels { module })
        }

        /// The planes of the first `halves` runs of 128 values of `w` into `slot`.
        pub(super) fn enqueue(
            &self,
            gpu: &Gpu,
            (ty, w): (GgmlType, &DeviceTensor<u32>),
            halves: usize,
            slot: &mut Slot,
        ) -> Result<(), GpuError> {
            const WHAT: &str = "Fp8Twin::write";
            let as_u32 = |what: &'static str, n: usize| {
                u32::try_from(n)
                    .map_err(|_| GpuError::shape(WHAT, format!("a matrix of {ty}: {what} {n}")))
            };
            // A matrix's bytes are addressed in 32 bits.
            as_u32("bytes", 4 * w.buf().len())?;
            if !slot.q.cu_deviceptr().is_multiple_of(16) {
                return Err(GpuError::state(WHAT, "a slot at a 16-byte address"));
            }
            let cfg = LaunchConfig1D::new(
                as_u32("blocks", (8 * halves).div_ceil(THREADS))?,
                THREADS as u32,
                0,
            );
            let halves = as_u32("halves", halves)?;
            macro_rules! launch {
                ($prepare:ident, $entry:ident) => {{
                    let prep = self.module.$prepare(cfg)?;
                    self.module.$entry(
                        gpu.stream(),
                        &prep,
                        w.buf(),
                        halves,
                        &mut slot.q,
                        &mut slot.e,
                    )?;
                }};
            }
            match ty {
                GgmlType::Q2_K => launch!(prepare_fp8_twin_q2k, fp8_twin_q2k),
                GgmlType::Q3_K => launch!(prepare_fp8_twin_q3k, fp8_twin_q3k),
                GgmlType::Q4_K => launch!(prepare_fp8_twin_q4k, fp8_twin_q4k),
                GgmlType::Q5_K => launch!(prepare_fp8_twin_q5k, fp8_twin_q5k),
                GgmlType::Q6_K => launch!(prepare_fp8_twin_q6k, fp8_twin_q6k),
                GgmlType::IQ1_S => launch!(prepare_fp8_twin_iq1s, fp8_twin_iq1s),
                GgmlType::IQ1_M => launch!(prepare_fp8_twin_iq1m, fp8_twin_iq1m),
                GgmlType::IQ2_XXS => launch!(prepare_fp8_twin_iq2xxs, fp8_twin_iq2xxs),
                GgmlType::IQ2_XS => launch!(prepare_fp8_twin_iq2xs, fp8_twin_iq2xs),
                GgmlType::IQ2_S => launch!(prepare_fp8_twin_iq2s, fp8_twin_iq2s),
                GgmlType::IQ3_XXS => launch!(prepare_fp8_twin_iq3xxs, fp8_twin_iq3xxs),
                GgmlType::IQ3_S => launch!(prepare_fp8_twin_iq3s, fp8_twin_iq3s),
                GgmlType::IQ4_XS => launch!(prepare_fp8_twin_iq4xs, fp8_twin_iq4xs),
                GgmlType::Q2_0 => launch!(prepare_fp8_twin_q2_0, fp8_twin_q2_0),
                GgmlType::IQ4_NL => launch!(prepare_fp8_twin_iq4_nl, fp8_twin_iq4_nl),
                ty => {
                    return Err(GpuError::shape(
                        WHAT,
                        format!("{ty}: a type with no MXFP8 twin"),
                    ));
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::encode;
    use super::super::rows::{Iq4Nl, Q2_0, TwinRow};
    use super::super::tests::{IQ4_NL_D, stack, subs};
    use super::round::{self, Round};
    use crate::gemm::wide_rows::{Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Q2k, Q3k, Q4k, Q5k, Q6k};
    use gguf::GgmlType;

    /// An E4M3 code's value.
    fn value(code: u32) -> f64 {
        let (e, m) = ((code >> 3 & 15) as i32, f64::from(code & 7));
        let v = if e == 0 {
            m * 2f64.powi(-9)
        } else {
            (1.0 + m / 8.0) * 2f64.powi(e - 7)
        };
        if code & 0x80 == 0 { v } else { -v }
    }

    /// The nearest E4M3 code by the values themselves, ties to the even one: the card's `cvt.rn.satfinite` spelled out.
    struct HostRound;

    fn code(v: f32) -> u32 {
        let near = |c: &u32| (value(*c) - f64::from(v.abs())).abs();
        let c = (0..0x7f)
            .min_by(|a, b| near(a).total_cmp(&near(b)).then((a % 2).cmp(&(b % 2))))
            .expect("127 codes");
        c | (u32::from(v.is_sign_negative()) << 7)
    }

    impl Round for HostRound {
        fn pair(lo: f32, hi: f32) -> u32 {
            code(lo) | (code(hi) << 8)
        }
    }

    /// The planes the card's body makes of `n` super-blocks, thread by thread.
    pub(super) fn planes<R: TwinRow>(w: &[u32], n: usize) -> (Vec<u32>, Vec<u32>) {
        let subs = subs::<R>(w, n);
        let (mut q, mut e) = (Vec::new(), vec![0u32; 2 * n]);
        for (t, &(a, so)) in subs.iter().enumerate() {
            let pair = subs[t ^ 1];
            let (exp, inv) = round::scale(encode::peak(a, so).max(encode::peak(pair.0, pair.1)));
            q.extend(round::words::<HostRound>(a, so, inv));
            if t % 2 == 0 {
                e[t / 8] |= exp << (8 * (t % 8 / 2));
            }
        }
        (q, e)
    }

    /// Every value of the planes is the file's to half the distance of the E4M3 values about it in units of the block's
    /// scale, a sixteenth of itself or 2^-10 of the scale, and the scale the least that brings the block under 448.
    fn holds(ty: GgmlType, want: &[f32], (q, e): (&[u32], &[u32])) {
        assert_eq!(
            (q.len(), e.len()),
            (want.len() / 4, want.len() / 128),
            "{ty:?}"
        );
        for (b, want) in want.as_chunks::<32>().0.iter().enumerate() {
            let exp = (e[b / 4] >> (8 * (b % 4))) as i32 & 255;
            let s = 2f64.powi(exp - 127);
            let amax = want.iter().fold(0.0f64, |m, v| m.max(f64::from(v.abs())));
            // A block of zeros has the least scale of the format.
            let least = amax > 224.0 * s * 0.999_999 || (amax == 0.0 && exp == 10);
            assert!(
                amax <= 448.0 * s * 1.000_001 && least,
                "{ty:?} block {b}: scale {s:e} for {amax:e}"
            );
            for (i, &want) in want.iter().enumerate() {
                let got = value(q[8 * b + i / 4] >> (8 * (i % 4)) & 255) * s;
                let want = f64::from(want);
                let half = (want.abs() / 16.0).max(s * 2f64.powi(-10));
                assert!(
                    (got - want).abs() <= half * 1.000_1 + 3e-6 * amax,
                    "{ty:?} block {b} value {i}: {got:e}, file {want:e}, scale {s:e}"
                );
            }
        }
    }

    fn check<R: TwinRow>(ty: GgmlType, d_at: &[usize]) {
        const N: usize = 256;
        let (w, want) = stack(ty, R::BB, N, d_at);
        let (q, e) = planes::<R>(&w, N);
        holds(ty, &want, (&q, &e));
    }

    /// The planes the entries write hold the file's values in value order. Mutants: a block's scale from its first
    /// sixteen values alone, the scale bytes of a half in reverse, the pairs of a word swapped.
    #[test]
    fn an_fp8_twin_holds_the_files_values() {
        check::<Q2k>(GgmlType::Q2_K, &[80, 82]);
        check::<Q3k>(GgmlType::Q3_K, &[108]);
        check::<Q4k>(GgmlType::Q4_K, &[0, 2]);
        check::<Q5k>(GgmlType::Q5_K, &[0, 2]);
        check::<Q6k>(GgmlType::Q6_K, &[208]);
        check::<Iq2Xxs>(GgmlType::IQ2_XXS, &[0]);
        check::<Iq2Xs>(GgmlType::IQ2_XS, &[0]);
        check::<Iq2S>(GgmlType::IQ2_S, &[0]);
        check::<Iq3Xxs>(GgmlType::IQ3_XXS, &[0]);
        check::<Iq3S>(GgmlType::IQ3_S, &[0]);
        check::<Q2_0>(GgmlType::Q2_0, &[0, 18, 36, 54]);
        check::<Iq4Nl>(GgmlType::IQ4_NL, &IQ4_NL_D);
    }

    /// The card's planes are the host's ([`planes`]) bit for bit but for a zero's sign, in a matrix that ends inside a
    /// block of half super-blocks; those of the types the host cannot decode hold the file's values ([`holds`]); a second
    /// matrix written in the first's place takes nothing of it; and a type and a length with no twin are refused by name.
    /// Mutants: the pair's magnitude left out of the scale, `live` dropped from the scale word's store.
    #[cfg(bloomery_nvfp4_mma)]
    #[test]
    #[ignore = "needs a native FP4 card"]
    fn hw_an_fp8_twin_on_the_card_is_the_files_matrix() -> Result<(), crate::GpuError> {
        use super::Fp8Twin;
        type HostPlanes = fn(&[u32], usize) -> (Vec<u32>, Vec<u32>);
        const N: usize = 36;
        let types: [(GgmlType, usize, &[usize], Option<HostPlanes>); 15] = [
            (GgmlType::Q2_K, 84, &[80, 82], Some(planes::<Q2k>)),
            (GgmlType::Q3_K, 110, &[108], Some(planes::<Q3k>)),
            (GgmlType::Q4_K, 144, &[0, 2], Some(planes::<Q4k>)),
            (GgmlType::Q5_K, 176, &[0, 2], Some(planes::<Q5k>)),
            (GgmlType::Q6_K, 210, &[208], Some(planes::<Q6k>)),
            (GgmlType::IQ1_S, 50, &[0], None),
            (GgmlType::IQ1_M, 56, &[0], None),
            (GgmlType::IQ2_XXS, 66, &[0], Some(planes::<Iq2Xxs>)),
            (GgmlType::IQ2_XS, 74, &[0], Some(planes::<Iq2Xs>)),
            (GgmlType::IQ2_S, 82, &[0], Some(planes::<Iq2S>)),
            (GgmlType::IQ3_XXS, 98, &[0], Some(planes::<Iq3Xxs>)),
            (GgmlType::IQ3_S, 110, &[0], Some(planes::<Iq3S>)),
            (GgmlType::IQ4_XS, 136, &[0], None),
            (GgmlType::Q2_0, 72, &[0, 18, 36, 54], Some(planes::<Q2_0>)),
            (GgmlType::IQ4_NL, 144, &IQ4_NL_D, Some(planes::<Iq4Nl>)),
        ];
        let unsigned = |q: &[u32]| -> Vec<u32> {
            q.iter()
                .map(|&q| {
                    let some = (q & 0x7f7f_7f7f) + 0x7f7f_7f7f;
                    q & (0x7f7f_7f7f | some)
                })
                .collect()
        };
        let gpu = crate::Gpu::new()?;
        let stream = gpu.stream();
        let mut twin = Fp8Twin::new(&gpu, &[256 * N])?;
        for (ty, bb, d_at, host) in types {
            assert!(Fp8Twin::takes(ty), "{ty:?}");
            let (words, want) = stack(ty, bb, N, d_at);
            let w = crate::DeviceTensor::upload(stream, &words, 1, words.len())?;
            twin.write(&gpu, 0, (ty, &w), 256 * N)?;
            let p = twin.planes(0, (N, 256))?;
            let (q, e) = (
                p.qs.buf().to_host_vec(stream)?,
                p.e.buf().to_host_vec(stream)?,
            );
            holds(ty, &want, (&q, &e));
            if let Some(host) = host {
                let (hq, he) = host(&words, N);
                assert!(he == e, "{ty:?}: the scale bytes");
                assert!(unsigned(&hq) == unsigned(&q), "{ty:?}: the codes");
            }
        }
        let w = crate::DeviceTensor::upload(stream, &[0u32; 36], 1, 36)?;
        assert!(
            twin.write(&gpu, 0, (GgmlType::Q8_0, &w), 256).is_err(),
            "a type with no twin"
        );
        assert!(
            (twin.write(&gpu, 0, (GgmlType::Q4_K, &w), 256 * (N + 1))).is_err(),
            "a matrix past its slot"
        );
        Ok(())
    }
}
