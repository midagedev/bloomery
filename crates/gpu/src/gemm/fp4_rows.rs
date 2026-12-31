//! q8_1 rows rounded in place to what a native FP4 row holds: `BLOOMERY_PASS_WEIGHTS=fp4-rows`, the arm that
//! gives the rows' share of an NVFP4 prompt pass's distance apart from the weights'.
//!
//! A product over an NVFP4 twin ([`super::twin`]) rounds the matrix and the rows. This arm keeps the file's
//! matrix and its integer product, and gives that product rows whose values are the FP4 ones: sixteen
//! consecutive values take one scale, a sixth of their largest magnitude to four significant bits (ties to
//! even), each value the nearest E2M1 level of it, and the block of 128 is quantized to q8_1 again. It is
//! slower than the plain rows and serves no load by itself. The FP4 columns' smallest scales, thirteen octaves under a
//! column's largest, are kept here and zero there.

use super::{GemmAct, TWIN_ROWS};
use crate::{Gpu, GpuError};
use cuda_core::CudaStream;

/// What makes a [`GemmAct`]'s rows FP4 ones after each write, and whether it does now.
pub(super) struct Fp4Rows {
    #[cfg(bloomery_nvfp4_mma)]
    kernels: entries::Kernels,
    on: bool,
}

impl GemmAct {
    /// From here on a write of [`TWIN_ROWS`] columns or more leaves FP4 rows ([`GemmAct::round_fp4`]).
    /// Load-time only. Refused by name on a build with no native FP4 product, which has no such pass to measure.
    pub fn read_as_fp4(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        #[cfg(bloomery_nvfp4_mma)]
        {
            self.fp4 = Some(Fp4Rows {
                kernels: entries::Kernels::load(gpu.context())?,
                on: true,
            });
            Ok(())
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = gpu;
            Err(GpuError::state(
                "GemmAct::read_as_fp4",
                "a build with the native FP4 product",
            ))
        }
    }

    /// Whether the rows of [`GemmAct::read_as_fp4`] are rounded; nothing on a scratch without it.
    pub(crate) fn set_fp4(&mut self, on: bool) {
        if let Some(r) = self.fp4.as_mut() {
            r.on = on;
        }
    }

    /// Round the first `n_cols` columns, as the quantizer launch before this one left them, where the scratch
    /// reads its rows as FP4 and they are [`TWIN_ROWS`] or more; else nothing. Every launch that writes the
    /// planes for a wide product calls it once. A refused block stays refused. Asynchronous, capturable.
    pub(crate) fn round_fp4(&mut self, stream: &CudaStream, n_cols: usize) -> Result<(), GpuError> {
        let Some(r) = self.fp4.take() else {
            return Ok(());
        };
        #[cfg(bloomery_nvfp4_mma)]
        let done = if r.on && n_cols >= TWIN_ROWS {
            r.kernels.enqueue(stream, self, n_cols)
        } else {
            Ok(())
        };
        #[cfg(not(bloomery_nvfp4_mma))]
        let done = {
            let _ = (stream, n_cols >= TWIN_ROWS, r.on);
            Ok(())
        };
        self.fp4 = Some(r);
        done
    }
}

/// The rounding, the same on the card and the host.
#[cfg(any(bloomery_nvfp4_mma, test))]
mod round {
    /// The scale of sixteen values `code · d` whose largest code magnitude is `big`: `big · d / 6` to four
    /// significant bits, ties to even; 0 where that is under the least normal f32.
    #[inline(always)]
    pub(super) fn scale(big: u32, d: f32) -> f32 {
        let t = big as f32 * d / 6.0;
        if t < f32::MIN_POSITIVE {
            return 0.0;
        }
        let bits = t.to_bits();
        f32::from_bits((bits + 0x7_ffff + ((bits >> 20) & 1)) & !0xf_ffff)
    }

    /// The E2M1 level nearest `v >= 0` (0, 0.5, 1, 1.5, 2, 3, 4, 6), ties to the even code, past 6 the 6.
    #[inline(always)]
    pub(super) fn level(v: f32) -> f32 {
        let step = if v < 2.0 {
            0.5
        } else if v < 4.0 {
            1.0
        } else {
            2.0
        };
        // Adding 2^23 rounds to an integer, ties to even.
        let n = (v / step + 8_388_608.0).to_bits() - 0x4b00_0000;
        (n as f32 * step).min(6.0)
    }

    /// A word's four values under the sixteen's largest code magnitude `big` and the block's scale `d`; NaN in a
    /// refused block, whose `d` is: the bits of a card's NaN round up to a zero scale.
    #[inline(always)]
    pub(super) fn four(word: u32, big: u32, d: f32) -> [f32; 4] {
        if !d.is_finite() {
            return [f32::NAN; 4];
        }
        let s = scale(big, d);
        if s == 0.0 {
            return [0.0; 4];
        }
        let ratio = d / s;
        let v = |i: u32| {
            let c = f32::from((word >> (8 * i)) as i8) * ratio;
            let x = level(c.abs()) * s;
            if c < 0.0 { -x } else { x }
        };
        [v(0), v(1), v(2), v(3)]
    }

    /// The largest magnitude of a word's four codes.
    #[inline(always)]
    pub(super) fn largest(word: u32) -> u32 {
        let m = |i: u32| u32::from(((word >> (8 * i)) as i8).unsigned_abs());
        m(0).max(m(1)).max(m(2)).max(m(3))
    }
}

#[cfg(bloomery_nvfp4_mma)]
mod entries {
    use super::{GemmAct, round};
    use crate::cores::q6_slot;
    use crate::{GpuError, launch_u32};
    use cuda_core::{CudaContext, CudaStream, LaunchConfig1D};
    use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, warp};
    use cuda_host::cuda_module;
    use std::sync::Arc;

    #[allow(
        dead_code,
        reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
    )]
    #[cuda_module]
    mod fp4_row_kernels {
        use super::*;

        /// A q8_1 scratch's rows rounded in place, one warp a block of 128 values.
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
                q3.len() >= n_cols * 64 * half_it,
                q4.len() >= n_cols * 256 * quad_it,
                q6.len() >= n_cols * 128 * half_it,
                s8.len() >= n_cols * 8 * n_sb,
                d8.len() >= n_cols * 2 * n_sb
            )
        )]
        pub fn q8_1_rows_as_fp4(
            n_cols: u32,
            n_sb: u32,
            half_it: u32,
            quad_it: u32,
            mut q3: DisjointSlice<u64>,
            mut q4: DisjointSlice<u32>,
            mut q6: DisjointSlice<u32>,
            mut s8: DisjointSlice<i32>,
            mut d8: DisjointSlice<f32>,
        ) {
            let blk = thread::index_1d().get() / 32;
            let n_sb = n_sb as usize;
            let per_col = 2 * n_sb;
            if blk >= n_cols as usize * per_col {
                return; // warp-uniform: one warp per block
            }
            let (col, b) = (blk / per_col, blk % per_col);
            let lane = warp::lane_id() as usize;
            let at = col * 128 * half_it as usize + q6_slot((32 * b + lane) as u32) as usize;
            // SAFETY: `q6_slot` maps the column's value words onto its 128 · half_it slots and `b < 2 · n_sb`, so
            // both reads are inside column `col < n_cols` by the contract; the word is this lane's own and the
            // scale is read by lane 0 alone, and this warp is the only one that writes the block, after every
            // lane has read (the shuffles below wait for all of them).
            let (word, d) = unsafe {
                let d = if lane == 0 {
                    *d8.get_unchecked_mut(col * per_col + b)
                } else {
                    0.0
                };
                (*q6.get_unchecked_mut(at), d)
            };
            let d = warp::shuffle_f32(d, 0);
            let mut big = round::largest(word);
            big = big.max(warp::shuffle_xor(big, 1));
            big = big.max(warp::shuffle_xor(big, 2));
            // SAFETY: `(col, b)` is this warp's block with its lane, inside the planes the contract bounds; the
            // host passes n_sb.div_ceil(2) and div_ceil(4); the values are the lane's four of the block.
            let _refused = unsafe {
                crate::q8_1_quant_vals(
                    round::four(word, big, d),
                    col,
                    b,
                    n_sb,
                    half_it,
                    quad_it,
                    lane,
                    &mut q3,
                    &mut q4,
                    &mut q6,
                    &mut s8,
                    &mut d8,
                )
            };
        }
    }

    pub(super) struct Kernels {
        module: fp4_row_kernels::LoadedModule,
    }

    impl Kernels {
        /// Load this file's device bundle into `ctx`. Load-time only.
        pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<Kernels, GpuError> {
            // SAFETY: this crate owns the embedded device bundle produced for the module above; the launcher
            // checks its launch contract.
            let module = unsafe { crate::shared_module!(fp4_row_kernels, ctx)? };
            Ok(Kernels { module })
        }

        pub(super) fn enqueue(
            &self,
            stream: &CudaStream,
            a: &mut GemmAct,
            n_cols: usize,
        ) -> Result<(), GpuError> {
            const WHAT: &str = "GemmAct::round_fp4";
            if n_cols > a.cols {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{n_cols} columns of a scratch of {}", a.cols),
                ));
            }
            let n_sb = a.n_sb();
            let blocks = launch_u32(WHAT, "blocks", n_cols * n_sb * 2)?;
            let (m, n_sb) = (
                launch_u32(WHAT, "n_cols", n_cols)?,
                launch_u32(WHAT, "n_sb", n_sb)?,
            );
            let prep = (self.module).prepare_q8_1_rows_as_fp4(LaunchConfig1D::new(
                blocks.div_ceil(8),
                256,
                0,
            ))?;
            self.module.q8_1_rows_as_fp4(
                stream,
                &prep,
                m,
                n_sb,
                n_sb.div_ceil(2),
                n_sb.div_ceil(4),
                &mut a.q3,
                &mut a.q4,
                &mut a.q6,
                &mut a.s8,
                &mut a.d8,
            )?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::round;
    use crate::dspark::w4a16::e2m1_host;

    /// Four words of codes a block, each block's largest at its own octave.
    fn codes(n: usize) -> Vec<[u32; 4]> {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        (0..n)
            .map(|b| {
                [0; 4].map(|_: u32| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let shift = (b % 7) as u32;
                    u32::from_le_bytes(((s >> 32) as u32).to_le_bytes().map(|c| {
                        let c = (c as i8).max(-127) >> shift;
                        c as u8
                    }))
                })
            })
            .collect()
    }

    /// Every value is the E2M1 level nearest the code's own under the scale, no level nearer, and the scale the
    /// four-bit number nearest a sixth of the sixteen's largest. Mutants: `scale` without its tie bit (`>> 20) & 1`
    /// dropped), `level`'s step 1 up to 6, the sign dropped, the refused block's arm dropped.
    #[test]
    fn a_rounded_row_holds_the_nearest_levels() {
        for d in [1.0f32, 0.0173, 3.1e-9, 811.0] {
            for words in codes(4000) {
                let big = words.map(round::largest).into_iter().fold(0, u32::max);
                let s = round::scale(big, d);
                let want = f64::from(big) * f64::from(d) / 6.0;
                if big == 0 {
                    assert_eq!(words.map(|w| round::four(w, big, d)), [[0.0; 4]; 4]);
                    continue;
                }
                assert_eq!(s.to_bits() & 0xf_ffff, 0, "scale {s:e}");
                assert!(
                    (f64::from(s) - want).abs() <= want / 16.0 * 1.0001,
                    "scale {s:e} for {want:e}"
                );
                for w in words {
                    for (i, got) in round::four(w, big, d).into_iter().enumerate() {
                        let v = f64::from((w >> (8 * i)) as i8) * f64::from(d);
                        let near = |c: u8| (f64::from(e2m1_host(c)) * f64::from(s) - v.abs()).abs();
                        let least = (0..8).map(near).fold(f64::INFINITY, f64::min);
                        let far = (f64::from(got) - v).abs();
                        assert!(
                            far <= least + 1e-6 * f64::from(s),
                            "code {v:e} under {s:e}: {got:e}, {far:e} off where {least:e} is nearest"
                        );
                    }
                }
            }
        }
        // A sixth of 6.375 lies between two four-bit numbers: the even one.
        assert_eq!(round::scale(51, 0.125), 1.0);
        assert_eq!(round::scale(57, 0.125), 1.25);
        // The NaN a card's arithmetic makes: every bit under the sign.
        for nan in [f32::NAN, f32::from_bits(0x7fff_ffff)] {
            assert!(round::four(1, 1, nan).iter().all(|v| v.is_nan()));
        }
        for (v, l) in [
            (0.25, 0.0),
            (0.75, 1.0),
            (1.75, 2.0),
            (2.5, 2.0),
            (3.5, 4.0),
            (5.0, 4.0),
            (9.0, 6.0),
        ] {
            assert_eq!(round::level(v), l, "a tie at {v}");
        }
    }

    /// On the card a rounded scratch is the plain quantizer's of the host's rounded rows, all five planes bit
    /// for bit, a block that held a NaN still refused; and fewer columns than a twin is read at are left as they
    /// were. Mutants: `big` without its second shuffle, `d` of another lane.
    #[cfg(bloomery_nvfp4_mma)]
    #[test]
    #[ignore = "needs a native FP4 card"]
    fn hw_rounded_rows_are_the_hosts() -> Result<(), crate::GpuError> {
        use crate::cores::q6_slot;
        use crate::gemm::{GemmAct, TWIN_ROWS};
        use cuda_core::DeviceBuffer;
        const COLS: usize = TWIN_ROWS + 3;
        const K: usize = 768;
        let gpu = crate::Gpu::new()?;
        let stream = gpu.stream();
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut x: Vec<f32> = (0..COLS * K)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let v = (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                v * f32::powi(2.0, (i / 16 % 9) as i32 - 4)
            })
            .collect();
        x[5 * K + 300] = f32::NAN;
        let write = |act: &mut GemmAct, x: &[f32], m: usize| {
            let x = DeviceBuffer::from_host(stream, x)?;
            // The refused block raises the fault word: the test's own sink, read and dropped.
            gpu.enqueue_quantize_gemm(&x, m, act, gpu.unlabelled_sink())?;
            act.round_fp4(stream, m)?;
            stream.synchronize()?;
            gpu.fault()?;
            Ok::<_, crate::GpuError>(())
        };
        let new = || GemmAct::new(stream, COLS, K);
        let (mut plain, mut round, mut want) = (new()?, new()?, new()?);
        round.read_as_fp4(&gpu)?;
        write(&mut plain, &x, COLS)?;
        write(&mut round, &x, COLS)?;
        let (q6, d8) = (
            plain.q6().to_host_vec(stream)?,
            plain.d8().to_host_vec(stream)?,
        );
        let per_q6 = 128 * (K / 256).div_ceil(2);
        let mut rows = vec![0.0f32; COLS * K];
        for (at, sixteen) in rows.chunks_exact_mut(16).enumerate() {
            let (col, sub) = (at / (K / 16), at % (K / 16));
            let words: [u32; 4] =
                std::array::from_fn(|i| q6[col * per_q6 + q6_slot((4 * sub + i) as u32) as usize]);
            let big = words.map(round::largest).into_iter().fold(0, u32::max);
            let d = d8[col * (K / 128) + sub / 8];
            for (v, w) in sixteen.chunks_exact_mut(4).zip(words) {
                v.copy_from_slice(&round::four(w, big, d));
            }
        }
        write(&mut want, &rows, COLS)?;
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let nan = |v: Vec<f32>| v.iter().filter(|v| v.is_nan()).count();
        assert_eq!(nan(round.d8().to_host_vec(stream)?), 1);
        assert!(round.q3().to_host_vec(stream)? == want.q3().to_host_vec(stream)?);
        assert!(round.q4().to_host_vec(stream)? == want.q4().to_host_vec(stream)?);
        assert!(round.q6().to_host_vec(stream)? == want.q6().to_host_vec(stream)?);
        assert!(round.s8().to_host_vec(stream)? == want.s8().to_host_vec(stream)?);
        assert!(bits(round.d8().to_host_vec(stream)?) == bits(want.d8().to_host_vec(stream)?));
        assert!(
            round.q6().to_host_vec(stream)? != q6,
            "the rounding changed nothing"
        );
        write(&mut round, &x[..(TWIN_ROWS - 1) * K], TWIN_ROWS - 1)?;
        let short = (TWIN_ROWS - 1) * per_q6;
        assert!(round.q6().to_host_vec(stream)?[..short] == q6[..short]);
        Ok(())
    }
}
