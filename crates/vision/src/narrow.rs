//! bf16 narrowed to binary16, with the loss accounted. A device whose products take two binary16
//! operands (the Metal tower's GEMM: the product of two halves accumulates in f32 exactly) holds
//! a bf16 encoder file's matrices as binary16. The narrowing is not exact — binary16 has three
//! more mantissa bits than bf16 and a narrower exponent — so it is never silent: every value that
//! does not come back from binary16 as itself is counted, the error is summed against the
//! matrix's energy, and a matrix past [`BUDGET`] is refused by name ([`within_budget`]).
//!
//! The counts are the ways a value fails to round-trip:
//!
//! - **inexact**: it does not come back as itself;
//! - **flushed**: of those, its binary16 rounding is a signed zero (a magnitude under half of
//!   `2^-24`, the smallest binary16 subnormal);
//! - **subnormal**: of those, it lands in binary16's subnormal range (`2^-14` and below), where
//!   the significand shortens with the exponent — on a device that flushes subnormals to zero
//!   the error is the value itself; [`Loss::ratio_if_flushed`] is that loss, reported beside the
//!   one the budget reads.
//!
//! A value of magnitude `2^-14` or more in a bf16 file is always exact: bf16 keeps seven explicit
//! bits and a normal binary16 keeps ten (an f32 tensor's ordinary values round, by at most
//! `2^-11` of themselves). A value past binary16's finite range (65504), or one that is not
//! finite, refuses the matrix by name whatever the ratio: an infinity is not a weight.
//!
//! [`BUDGET`] PIN(2026-12-05), moved the same day after the first load of a real file through it.
//! Its first form held [`Loss::ratio_if_flushed`] to `2^-11`, and the real Qwen4 projector's
//! second patch kernel (`v.patch_embd.weight.1`, f32 in its file) was refused by it at `6.115e-4`
//! against `4.883e-4` (the first run of the tower's gate with `--real`, 2026-12-05). The form now
//! held is the loss as the values are narrowed, [`Loss::ratio`]: the Metal backend does not flush
//! binary16 subnormals (`gate_metal_vit_kernels`'s `subnormal` clause, measured by round mvit1:
//! `2^-20` and `2^-24` survive its GEMM on both operand paths), so the flushed figure is a loss
//! no device of this backend takes. The `2^-11` itself is [derived]: a bf16 tower — the
//! reference every tap band is drawn against — rounds each value it stores by up to half an ulp
//! of itself and in rms by about `2^-9.4` of a matrix's rms (the rounding error is uniform over
//! half an ulp and a value is uniform over its octave); a narrowed matrix whose error is at most
//! `2^-11` of itself adds less than a quarter of that to the distance between the f16 chain and
//! the bf16 reference, so the chain stays inside a band drawn for two bf16 evaluations of the
//! tower. Measured through it (2026-12-05): the real projector's whole file loses `2.958e-8` as
//! narrowed (`1.445e-4` with every subnormal flushed), the synthetic fixture's `1.673e-5`
//! (`5.865e-5` flushed). The move is accepted provisionally (the lead, 2026-12-05) on one
//! condition, which holds: the Metal tower's `frozen-taps` clause passes on the synthetic
//! projector narrowed through this budget — nine taps of the frozen set at ratios 0.82 to 0.99
//! of their controls, at most 4 allowed. FAIL-first of the form: the test
//! `the_budget_is_the_rounding_loss` goes red with `BUDGET` set to 1.

use std::fmt;

use gguf::quant::{bf16_bits_to_f32, f32_to_f16_bits, half_to_f32};

/// The largest `rms(error) / rms(matrix)` a narrowed matrix may have, as its values were
/// narrowed.
pub const BUDGET: f64 = 1.0 / 2048.0;

/// The loss of the matrices narrowed so far.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Loss {
    /// Values narrowed.
    pub values: u64,
    /// Values that do not come back from binary16 as themselves.
    pub inexact: u64,
    /// Of those, the ones binary16 rounds to a signed zero.
    pub flushed: u64,
    /// Of those, the ones that land in binary16's subnormal range.
    pub subnormal: u64,
    /// The energy, `Σ w²`.
    energy: f64,
    /// The squared rounding error, `Σ (w − f16(w))²`.
    error: f64,
    /// The part of it from the subnormal values.
    subnormal_error: f64,
    /// The energy of the subnormal values: what a device that flushes them loses.
    subnormal_energy: f64,
}

/// `sqrt(squared_error / energy)`, 0 where the energy is: no value carried any, so none lost any.
fn ratio_of(squared_error: f64, energy: f64) -> f64 {
    if energy == 0.0 {
        0.0
    } else {
        (squared_error / energy).sqrt()
    }
}

impl Loss {
    /// `rms(error) / rms(matrix)` as the values were narrowed. A matrix with no energy (nothing
    /// but zeros, or an f16 tensor's [`Loss::exact`] values, which add none) lost nothing, and
    /// its ratio is 0: a value only adds error where it adds energy.
    #[must_use]
    pub fn ratio(&self) -> f64 {
        ratio_of(self.error, self.energy)
    }

    /// The same with every binary16 subnormal read as zero — what a device that flushes subnormals
    /// would lose: the subnormals' whole energy, and the rounding of every other inexact value (a
    /// bf16 value of magnitude `2^-14` or more is never one; an f32 tensor's values are). Reported
    /// beside [`Loss::ratio`], which is what [`BUDGET`] reads.
    #[must_use]
    pub fn ratio_if_flushed(&self) -> f64 {
        ratio_of(
            self.error - self.subnormal_error + self.subnormal_energy,
            self.energy,
        )
    }

    /// Another matrix's loss added to this one.
    pub fn add(&mut self, other: &Loss) {
        self.values += other.values;
        self.inexact += other.inexact;
        self.flushed += other.flushed;
        self.subnormal += other.subnormal;
        self.energy += other.energy;
        self.error += other.error;
        self.subnormal_error += other.subnormal_error;
        self.subnormal_energy += other.subnormal_energy;
    }

    /// Account `values` values that were binary16 already (an f16 tensor): exact, and counted
    /// with the rest of the file's.
    pub fn exact(&mut self, values: u64) {
        self.values += values;
    }

    /// Account one value: `before` as it was, `after` its binary16 rounding widened back.
    fn account(&mut self, before: f64, after: f64) {
        self.values += 1;
        if before == 0.0 {
            return;
        }
        self.energy += before * before;
        if before.abs() < 2f64.powi(-14) {
            self.subnormal += 1;
            self.subnormal_energy += before * before;
            if after == 0.0 {
                self.flushed += 1;
            }
        }
        if before != after {
            self.inexact += 1;
            let squared = (before - after).powi(2);
            self.error += squared;
            if before.abs() < 2f64.powi(-14) {
                self.subnormal_error += squared;
            }
        }
    }
}

/// Why a matrix was not narrowed.
#[derive(Clone, Debug, PartialEq)]
pub enum NarrowError {
    /// A value is past binary16's finite range, or not finite at all.
    Range {
        /// The tensor.
        name: String,
        /// Where in it.
        index: usize,
        /// The value.
        value: f32,
    },
    /// The loss past the budget.
    Budget {
        /// The tensor.
        name: String,
        /// `rms(error) / rms(matrix)` as the values were narrowed.
        ratio: f64,
        /// The budget it passed.
        budget: f64,
        /// The matrix's loss.
        loss: Loss,
    },
}

impl fmt::Display for NarrowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Range { name, index, value } => write!(
                f,
                "{name}: value {index} is {value:e}; the tower keeps its matrices as finite \
                 binary16 (65504 at most)"
            ),
            Self::Budget {
                name,
                ratio,
                budget,
                loss,
            } => write!(
                f,
                "{name}: narrowing bf16 to binary16 loses {ratio:.3e} of the matrix's rms (budget \
                 {budget:.3e}); {} of {} values are not exact, {} in the subnormal range",
                loss.inexact, loss.values, loss.subnormal
            ),
        }
    }
}

impl std::error::Error for NarrowError {}

/// A matrix's loss against [`BUDGET`], refused by name past it.
pub fn within_budget(name: &str, loss: &Loss) -> Result<(), NarrowError> {
    let ratio = loss.ratio();
    if ratio.is_nan() || ratio > BUDGET {
        return Err(NarrowError::Budget {
            name: name.to_string(),
            ratio,
            budget: BUDGET,
            loss: *loss,
        });
    }
    Ok(())
}

/// One finite f32 value as binary16 bits, accounted into `loss`; `name` and `index` name a value
/// the range refuses.
fn narrow(name: &str, index: usize, before: f32, loss: &mut Loss) -> Result<u16, NarrowError> {
    let bits = f32_to_f16_bits(before);
    let after = half_to_f32(bits);
    if !before.is_finite() || !after.is_finite() {
        return Err(NarrowError::Range {
            name: name.to_string(),
            index,
            value: before,
        });
    }
    loss.account(f64::from(before), f64::from(after));
    Ok(bits)
}

/// One bf16 value (its bits) as binary16 bits, accounted into `loss`.
pub fn bf16_to_f16(
    name: &str,
    index: usize,
    bits: u16,
    loss: &mut Loss,
) -> Result<u16, NarrowError> {
    narrow(name, index, bf16_bits_to_f32(bits), loss)
}

/// An f16 tensor's bits, which the tower holds as they are: their loss is none (every value
/// counted exact), and the first value that is not finite refuses the matrix by name and index,
/// as a bf16 or f32 tensor's does — an infinity or a NaN is not a weight whatever type the file
/// stored it in.
pub fn check_f16(name: &str, bits: &[u16]) -> Result<Loss, NarrowError> {
    if let Some(index) = bits.iter().position(|&b| !half_to_f32(b).is_finite()) {
        return Err(NarrowError::Range {
            name: name.to_string(),
            index,
            value: half_to_f32(bits[index]),
        });
    }
    let mut loss = Loss::default();
    loss.exact(bits.len() as u64);
    Ok(loss)
}

/// A bf16 matrix (its bits) as binary16 bits with its loss, or the first value the range
/// refuses.
pub fn bf16_matrix(name: &str, bits: &[u16]) -> Result<(Vec<u16>, Loss), NarrowError> {
    let mut loss = Loss::default();
    let out = bits
        .iter()
        .enumerate()
        .map(|(index, &bits)| bf16_to_f16(name, index, bits, &mut loss))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((out, loss))
}

/// An f32 matrix as binary16 bits with its loss: an f32 tensor of a bf16 export (the converter
/// keeps the two patch kernels out of the narrow type).
pub fn f32_matrix(name: &str, values: &[f32]) -> Result<(Vec<u16>, Loss), NarrowError> {
    let mut loss = Loss::default();
    let out = values
        .iter()
        .enumerate()
        .map(|(index, &value)| narrow(name, index, value, &mut loss))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((out, loss))
}

#[cfg(test)]
mod tests {
    use super::{
        BUDGET, Loss, NarrowError, bf16_matrix, bf16_to_f16, check_f16, f32_matrix, within_budget,
    };
    use gguf::quant::{bf16_bits_to_f32, f32_to_f16_bits, half_to_f32};

    /// The bf16 bits of a value that is exact in bf16.
    fn bf16(x: f32) -> u16 {
        assert_eq!(
            f32::from_bits(x.to_bits() & 0xffff_0000),
            x,
            "{x} is not a bf16 value"
        );
        u16::try_from(x.to_bits() >> 16).expect("the top half of an f32 is sixteen bits")
    }

    fn widen(bits: u16) -> f64 {
        f64::from(half_to_f32(bits))
    }

    /// Every finite bf16 value of magnitude `2^-14` or more narrows exactly, and nothing there
    /// is counted.
    #[test]
    fn every_ordinary_bf16_value_is_exact() {
        let mut loss = Loss::default();
        let mut seen = 0;
        for bits in 0u16..=0xFFFF {
            let x = bf16_bits_to_f32(bits);
            if !x.is_finite() || x.abs() < 2f32.powi(-14) {
                continue;
            }
            if x.abs() > 65504.0 {
                assert!(bf16_to_f16("m", 0, bits, &mut loss).is_err(), "{bits:#06x}");
                continue;
            }
            let f16 = bf16_to_f16("m", bits as usize, bits, &mut loss).unwrap();
            assert_eq!(widen(f16), f64::from(x), "bits {bits:#06x}");
            seen += 1;
        }
        // Every exponent from 2^-14 up to the last whose values binary16 holds (2^15, of
        // 32768 ..= 65280): thirty of the 256, both signs, seven mantissa bits each.
        assert_eq!(
            seen,
            2 * 30 * 128,
            "the values of magnitude 2^-14 ..= 65280"
        );
        assert_eq!(loss.values, seen as u64);
        assert_eq!((loss.inexact, loss.flushed, loss.subnormal), (0, 0, 0));
        assert_eq!(loss.ratio(), 0.0);
        assert_eq!(loss.ratio_if_flushed(), 0.0);
    }

    /// The counts: a value under half the smallest subnormal is flushed (a tie to the even zero
    /// too), one in the subnormal range that rounds inside it is inexact and not flushed, and the
    /// zeros are exact.
    #[test]
    fn the_three_counts() {
        let mut loss = Loss::default();
        // 2^-20 is sixteen subnormal steps of 2^-24: exact, and subnormal.
        let tiny = bf16_to_f16("m", 0, bf16(2f32.powi(-20)), &mut loss).unwrap();
        assert_eq!(widen(tiny), 2f64.powi(-20));
        // 2^-26 is under half of 2^-24: a signed zero.
        let flushed = bf16_to_f16("m", 1, bf16(-2f32.powi(-26)), &mut loss).unwrap();
        assert_eq!(flushed, 0x8000);
        // 2^-25 is half of the step: a tie, to the even zero.
        let tie = bf16_to_f16("m", 2, bf16(2f32.powi(-25)), &mut loss).unwrap();
        assert_eq!(tie, 0x0000);
        // 1.5 steps is between 2^-24 and 2^-23, nearer 2^-23: inexact, subnormal, not flushed.
        let round = bf16_to_f16("m", 3, bf16(3.0 * 2f32.powi(-25)), &mut loss).unwrap();
        assert_eq!(widen(round), 2f64.powi(-23));
        let zeros = [
            bf16_to_f16("m", 4, 0x0000, &mut loss).unwrap(),
            bf16_to_f16("m", 5, 0x8000, &mut loss).unwrap(),
        ];
        assert_eq!(zeros, [0x0000, 0x8000]);
        assert_eq!(loss.values, 6);
        assert_eq!((loss.inexact, loss.flushed, loss.subnormal), (3, 2, 4));
        // The error: 2^-26 twice (the flushed value and the tie) and 2^-25 of the rounding; the
        // energy: every value's square, the zeros' apart.
        let error = 2f64.powi(-52) + 2.0 * 2f64.powi(-50);
        let energy = 2f64.powi(-40) + 2f64.powi(-52) + 10.0 * 2f64.powi(-50);
        let subnormal_energy = energy;
        assert_eq!(loss.error, error);
        assert_eq!(loss.energy, energy);
        assert_eq!(loss.subnormal_energy, subnormal_energy);
        assert_eq!(loss.ratio(), (error / energy).sqrt());
        assert_eq!(loss.subnormal_error, error);
        assert_eq!(
            loss.ratio_if_flushed(),
            1.0,
            "every value of this matrix is subnormal"
        );
    }

    /// With the subnormals flushed the loss is the whole value, and a matrix of nothing but
    /// flushed values is all lost; losses add.
    #[test]
    fn the_ratios() {
        let mut loss = Loss::default();
        for i in 0..4 {
            bf16_to_f16("m", i, bf16(2f32.powi(-26)), &mut loss).unwrap();
        }
        assert!((loss.ratio() - 1.0).abs() < 1e-15);
        assert!((loss.ratio_if_flushed() - 1.0).abs() < 1e-15);
        let mut loss = Loss::default();
        bf16_to_f16("m", 0, bf16(1.0), &mut loss).unwrap();
        bf16_to_f16("m", 1, bf16(2f32.powi(-20)), &mut loss).unwrap();
        assert_eq!(loss.ratio(), 0.0, "both are exact");
        let r = loss.ratio_if_flushed();
        let want = (2f64.powi(-40) / (1.0 + 2f64.powi(-40))).sqrt();
        assert!((r - want).abs() < 1e-15, "{r}");
        assert_eq!(loss.subnormal_energy, 2f64.powi(-40));
        let mut both = Loss::default();
        both.add(&loss);
        both.add(&loss);
        assert_eq!((both.values, both.subnormal), (4, 2));
        assert!((both.ratio_if_flushed() - want).abs() < 1e-15);
    }

    /// A value past the range, and one that is not finite, is refused by name at its index; the
    /// largest bf16 the range holds narrows, the first past it does not.
    #[test]
    fn past_the_range_is_refused() {
        let mut loss = Loss::default();
        let last = bf16_to_f16("w", 7, bf16(65280.0), &mut loss).unwrap();
        assert_eq!(widen(last), 65280.0);
        let err = bf16_to_f16("w", 8, bf16(65536.0), &mut loss).unwrap_err();
        assert_eq!(
            err,
            NarrowError::Range {
                name: "w".to_string(),
                index: 8,
                value: 65536.0
            }
        );
        assert_eq!(
            err.to_string(),
            "w: value 8 is 6.5536e4; the tower keeps its matrices as finite binary16 (65504 at most)"
        );
        let nan = bf16_to_f16("w", 9, 0x7fc0, &mut loss).unwrap_err();
        assert!(matches!(
            nan,
            NarrowError::Range { ref name, index: 9, value } if name == "w" && value.is_nan()
        ));
        assert_eq!(
            bf16_to_f16("w", 10, 0x7f80, &mut loss).unwrap_err(),
            NarrowError::Range {
                name: "w".to_string(),
                index: 10,
                value: f32::INFINITY
            }
        );
    }

    /// The budget is the loss as the values were narrowed (this backend keeps binary16
    /// subnormals): a matrix of flushed values is refused by name with its figure, one of exact
    /// subnormals passes though a device that flushed them would lose all of it, and one of
    /// ordinary values passes.
    #[test]
    fn the_budget_is_the_rounding_loss() {
        let tiny = vec![bf16(2f32.powi(-26)); 1000];
        let err = bf16_matrix("tiny", &tiny)
            .and_then(|(_, loss)| within_budget("tiny", &loss))
            .unwrap_err();
        assert_eq!(
            err.to_string(),
            "tiny: narrowing bf16 to binary16 loses 1.000e0 of the matrix's rms (budget 4.883e-4); 1000 of 1000 values are not exact, 1000 in the subnormal range"
        );
        let kept = vec![bf16(2f32.powi(-20)); 1000];
        let (_, loss) = bf16_matrix("kept", &kept).unwrap();
        within_budget("kept", &loss).unwrap();
        assert_eq!(loss.ratio(), 0.0);
        assert_eq!(
            loss.ratio_if_flushed(),
            1.0,
            "a device that flushed them would lose the matrix"
        );
        let plain = vec![bf16(0.25); 1000];
        let (bits, loss) = bf16_matrix("plain", &plain).unwrap();
        assert_eq!(bits.len(), 1000);
        within_budget("plain", &loss).unwrap();
        assert_eq!(BUDGET, 2f64.powi(-11));
        // Values a device that flushed subnormals would lose (here `2^-17`, exact in binary16):
        // the flushed figure is not what the budget reads, the rounding this device takes is.
        let mut mixed = vec![bf16(1.0); 1000];
        mixed.extend(vec![bf16(2f32.powi(-17)); 1000]);
        let (_, loss) = bf16_matrix("mixed", &mixed).unwrap();
        assert!(
            (loss.ratio_if_flushed() - (2f64.powi(-34) / (1.0 + 2f64.powi(-34))).sqrt()).abs()
                < 1e-12
        );
        within_budget("mixed", &loss).unwrap();
        // The largest bf16 of the range, a whole matrix of it: exact, and far from the budget.
        let big = vec![bf16(65280.0); 10];
        let (_, loss) = bf16_matrix("big", &big).unwrap();
        within_budget("big", &loss).unwrap();
    }

    /// A matrix of nothing but zeros has no energy and no error: it narrows exactly, its ratios
    /// are 0 (not the 0/0 of an empty division) and it passes the budget, whichever type the file
    /// held it in; so does the loss of nothing.
    #[test]
    fn a_matrix_of_zeros_narrows_exactly() {
        let zeros = [0x0000u16, 0x8000, 0x0000, 0x0000];
        let (bits, loss) = bf16_matrix("z", &zeros).unwrap();
        assert_eq!(bits, [0x0000, 0x8000, 0x0000, 0x0000]);
        assert_eq!((loss.values, loss.inexact), (4, 0));
        assert_eq!((loss.ratio(), loss.ratio_if_flushed()), (0.0, 0.0));
        within_budget("z", &loss).unwrap();
        let (_, loss) = f32_matrix("z", &[0.0, -0.0, 0.0]).unwrap();
        assert_eq!((loss.ratio(), loss.ratio_if_flushed()), (0.0, 0.0));
        within_budget("z", &loss).unwrap();
        let empty = Loss::default();
        assert_eq!((empty.ratio(), empty.ratio_if_flushed()), (0.0, 0.0));
        within_budget("empty", &empty).unwrap();
        // An f16 tensor's loss (`Loss::exact`, no energy) is the same: nothing was lost.
        let mut exact = Loss::default();
        exact.exact(1000);
        assert_eq!((exact.ratio(), exact.ratio_if_flushed()), (0.0, 0.0));
        within_budget("f16", &exact).unwrap();
    }

    /// An f16 tensor passes as it is with no loss; the first infinity or NaN refuses it by name
    /// and index, and the largest finite value (65504) and the subnormals pass.
    #[test]
    fn an_f16_tensor_is_held_as_it_is_and_finite() {
        // 1.0, 65504, -65504, 2^-24, -0.
        let loss = check_f16("h", &[0x3c00, 0x7bff, 0xfbff, 0x0001, 0x8000]).unwrap();
        assert_eq!((loss.values, loss.inexact), (5, 0));
        assert_eq!((loss.ratio(), loss.ratio_if_flushed()), (0.0, 0.0));
        within_budget("h", &loss).unwrap();
        assert_eq!(check_f16("h", &[]).unwrap().values, 0);
        let err = check_f16("h", &[0x3c00, 0x7c00, 0x7e00]).unwrap_err();
        assert_eq!(
            err,
            NarrowError::Range {
                name: "h".to_string(),
                index: 1,
                value: f32::INFINITY
            }
        );
        let err = check_f16("h", &[0x3c00, 0x3c00, 0xfc00]).unwrap_err();
        assert!(err.to_string().starts_with("h: value 2 is -inf;"), "{err}");
        let err = check_f16("h", &[0x7e01]).unwrap_err();
        assert!(err.to_string().starts_with("h: value 0 is NaN;"), "{err}");
    }

    /// A matrix stops at the first value the range refuses, naming it.
    #[test]
    fn a_matrix_names_its_first_value_past_the_range() {
        let bits = [bf16(1.0), bf16(2.0), bf16(65536.0)];
        assert_eq!(
            bf16_matrix("m", &bits).unwrap_err(),
            NarrowError::Range {
                name: "m".to_string(),
                index: 2,
                value: 65536.0
            }
        );
    }

    /// An f32 tensor narrows through the same account, and its ordinary values' rounding is part
    /// of what the budget sees: 0.3 is not a binary16 value.
    #[test]
    fn an_f32_tensors_rounding_counts() {
        let (_, loss) = f32_matrix("k", &[0.3f32; 1000]).unwrap();
        assert_eq!(
            (loss.values, loss.inexact, loss.flushed, loss.subnormal),
            (1000, 1000, 0, 0)
        );
        let err = f64::from(0.3f32 - half_to_f32(f32_to_f16_bits(0.3))).powi(2) * 1000.0;
        assert!((loss.error - err).abs() < 1e-15, "{} {err}", loss.error);
        let want = f64::from(0.3f32) - f64::from(half_to_f32(f32_to_f16_bits(0.3)));
        assert!(
            (loss.ratio() - want.abs() / f64::from(0.3f32)).abs() < 1e-12,
            "{}",
            loss.ratio()
        );
        assert!(
            loss.ratio() < 2f64.powi(-11),
            "a normal value's rounding is within 2^-11"
        );
        assert_eq!(
            loss.ratio_if_flushed(),
            loss.ratio(),
            "nothing here is subnormal"
        );
        // An ordinary f32 value rounds by about 2^-12 of itself: under the budget, which was
        // drawn for bf16 sources, with room.
        within_budget("k", &loss).unwrap();
        assert!(loss.ratio() < 2f64.powi(-12), "{}", loss.ratio());
    }

    /// An f32 tensor narrows through the same account: the patch kernels of a bf16 export.
    #[test]
    fn f32_values_narrow_through_the_same_account() {
        let values = [1.5f32, 2f32.powi(-26), -0.0, 0.1];
        let (bits, loss) = f32_matrix("k", &values).unwrap();
        assert_eq!(widen(bits[0]), 1.5);
        assert_eq!(bits[1], 0x0000);
        assert_eq!(bits[2], 0x8000);
        assert!((widen(bits[3]) - 0.1).abs() < 6e-5, "{}", widen(bits[3]));
        assert_eq!(
            (loss.values, loss.inexact, loss.flushed, loss.subnormal),
            (4, 2, 1, 1)
        );
        let err = f32_matrix("k", &[1.0, 1e6]).unwrap_err();
        assert!(err.to_string().contains("k: value 1 is 1e6"), "{err}");
        let err = f32_matrix("k", &[f32::NEG_INFINITY]).unwrap_err();
        assert!(err.to_string().contains("is -inf"), "{err}");
    }

    /// The bf16 and f32 entry points agree on a bf16 value: bf16 → f16 is the f32 → f16 of the
    /// widened value.
    #[test]
    fn the_two_entry_points_agree() {
        for bits in [
            0x0000u16, 0x8000, 0x3f80, 0xbf80, 0x3f7f, 0x3f81, 0x0080, 0x0001,
        ] {
            let mut a = Loss::default();
            let one = bf16_to_f16("m", 0, bits, &mut a).unwrap();
            let (two, b) = f32_matrix("m", &[bf16_bits_to_f32(bits)]).unwrap();
            let two = two[0];
            assert_eq!(one, two, "{bits:#06x}");
            assert_eq!(a.values, 1);
            assert_eq!(
                (a.inexact, a.flushed, a.subnormal),
                (b.inexact, b.flushed, b.subnormal)
            );
        }
    }
}
