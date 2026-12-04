//! The normed mix of Inkling 2's block attention residual: a threadgroup a
//! (vector, mix point) scores the banked block inputs and the running stream
//! against `nq` query rows, then a threadgroup a slab of columns takes the
//! softmax and writes the weighted sums of the RMS-normed states
//! (`kernels/res_mix.metal`). The two are dispatches with a barrier between,
//! which [`Kernels::res_mix_batch`] holds so that launches with nothing
//! between them share one pair of groups.
//!
//! The vectors are the `n_banks` banks, bank `i`'s row `t` at
//! `banks[i · stride + t · n ..]`, and the stream `cur`, the last vector. A
//! launch with no banks (the stream alone) passes none.

use bloomery_device::{DeviceError, Window, WindowMut};

use crate::device::MetalDevice;
use crate::encode::{Binding, Bindings, ComputeEncoder};
use crate::fault::MetalFaultWord;
use crate::inkling2_geom::{MIX_APPLY_THREADS, MIX_NQ, MIX_SCORE_ROW, MIX_VECS};

use super::{Kernels, check_window_len, pack, range, word};

const WHAT: &str = "res mix";

/// One mix launch.
pub struct ResMixParams<'w> {
    /// Values a vector: the hidden width.
    pub n: usize,
    /// Query rows scored, `1..=`[`MIX_NQ`].
    pub nq: usize,
    /// Mix points (rows).
    pub m: usize,
    /// Banked vectors; the stream is one more, [`MIX_VECS`] at most in all.
    pub n_banks: usize,
    /// Elements between banks' rows of one row index: at least `m · n`.
    pub stride: usize,
    /// The banks, `(n_banks − 1) · stride + m · n` elements at least; held
    /// exactly when `n_banks` is not zero.
    pub banks: Option<Window<'w, f32, MetalDevice>>,
    /// The running stream, `m · n`.
    pub cur: Window<'w, f32, MetalDevice>,
    /// The query rows, `nq · n`, shared by every mix point.
    pub queries: Window<'w, f32, MetalDevice>,
    /// The mixes, `m · nq · n`: row `t`'s query `q` at `(t · nq + q) · n`.
    pub y: WindowMut<'w, f32, MetalDevice>,
    /// The scores between the two dispatches, `m ·` [`MIX_SCORE_ROW`]: the
    /// launch's own, so launches of one batch name disjoint windows.
    pub scores: WindowMut<'w, f32, MetalDevice>,
    /// The RMS epsilon of the vectors' norm.
    pub eps: f32,
    /// The softmax's score scale, `1/√n` the caller derives.
    pub scale: f32,
    /// The fault word a raise lands in.
    pub faults: &'w MetalFaultWord,
    /// The layer a raise is recorded in.
    pub layer: u32,
}

fn refuse(detail: impl Into<String>) -> DeviceError {
    range(WHAT, detail)
}

impl Kernels {
    /// Encode one mix: [`Kernels::res_mix_batch`] of one launch.
    #[must_use = "a refused launch encoded nothing"]
    pub fn res_mix(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: ResMixParams<'_>,
    ) -> Result<(), DeviceError> {
        self.res_mix_batch(encoder, std::slice::from_ref(&p))
    }

    /// Encode the mixes of `launches`: every launch's scores (a threadgroup
    /// a vector of a mix point, a SIMD group an accumulator), a barrier, then
    /// every launch's apply (a threadgroup a slab of [`MIX_APPLY_THREADS`]
    /// columns of a mix point). The launches read nothing the others write.
    /// Every shape and window is checked first; a refused launch encodes
    /// nothing.
    #[must_use = "a refused launch encoded nothing"]
    pub fn res_mix_batch(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        launches: &[ResMixParams<'_>],
    ) -> Result<(), DeviceError> {
        if launches.is_empty() {
            return Err(refuse("a batch of no launches".to_string()));
        }
        for p in launches {
            check(p)?;
        }
        let args: Vec<[[u8; 4]; 8]> = launches
            .iter()
            .map(|p| {
                Ok([
                    word(WHAT, "n", p.n)?,
                    word(WHAT, "nq", p.nq)?,
                    word(WHAT, "m", p.m)?,
                    word(WHAT, "banks", p.n_banks)?,
                    word(WHAT, "stride", p.stride)?,
                    p.layer,
                    p.eps.to_bits(),
                    p.scale.to_bits(),
                ]
                .map(u32::to_ne_bytes))
            })
            .collect::<Result<_, DeviceError>>()?;
        encoder.set_pipeline(&self.ink2.res_mix_scores);
        for (p, words) in launches.iter().zip(&args) {
            let mut slot = Bindings::new(encoder);
            slot.set(Binding::of(p.banks.as_ref().unwrap_or(&p.cur))?)?;
            slot.set(Binding::of(&p.cur)?)?;
            slot.set(Binding::of(&p.queries)?)?;
            slot.set(Binding::of_mut(&p.scores)?)?;
            slot.set(Binding::bytes(pack(words))?)?;
            slot.dispatch_groups(p.n_banks + 1, p.m, 32 * (p.nq + 1))?;
        }
        // Hazard: the scores, the apply's input.
        encoder.memory_barrier();
        encoder.set_pipeline(&self.ink2.res_mix_apply);
        for (p, words) in launches.iter().zip(&args) {
            let mut slot = Bindings::new(encoder);
            slot.set(Binding::of(p.banks.as_ref().unwrap_or(&p.cur))?)?;
            slot.set(Binding::of(&p.cur)?)?;
            slot.set(Binding::of_mut(&p.scores)?)?;
            slot.set(Binding::of_mut(&p.y)?)?;
            slot.set(Binding::bytes(pack(words))?)?;
            slot.set(p.faults.binding())?;
            slot.dispatch_groups(p.n.div_ceil(MIX_APPLY_THREADS), p.m, MIX_APPLY_THREADS)?;
        }
        Ok(())
    }
}

/// A launch's shape and windows, refused by name.
fn check(p: &ResMixParams<'_>) -> Result<(), DeviceError> {
    if p.n == 0 || p.m == 0 {
        return Err(refuse(format!("{} values of {} rows", p.n, p.m)));
    }
    if !(1..=MIX_NQ).contains(&p.nq) {
        return Err(refuse(format!(
            "{} query rows, the kernel takes 1 to {MIX_NQ}",
            p.nq
        )));
    }
    if p.n_banks + 1 > MIX_VECS {
        return Err(refuse(format!(
            "{} vectors, the kernel takes at most {MIX_VECS}",
            p.n_banks + 1
        )));
    }
    if !(p.eps.is_finite() && p.eps > 0.0) || !(p.scale.is_finite() && p.scale > 0.0) {
        return Err(refuse(format!(
            "eps {} and scale {} are not finite and positive",
            p.eps, p.scale
        )));
    }
    let row =
        p.m.checked_mul(p.n)
            .ok_or_else(|| refuse(format!("{} rows of {} values wrap", p.m, p.n)))?;
    match (&p.banks, p.n_banks) {
        (None, 0) => {}
        (Some(banks), n_banks) if n_banks > 0 => {
            if p.stride < row {
                return Err(refuse(format!(
                    "stride {} is under the {row} values of a bank",
                    p.stride
                )));
            }
            let need = (n_banks - 1)
                .checked_mul(p.stride)
                .and_then(|v| v.checked_add(row))
                .ok_or_else(|| refuse("the banks wrap".to_string()))?;
            if banks.len().get() < need {
                return Err(refuse(format!(
                    "the banks window holds {} elements, the shape needs {need}",
                    banks.len().get()
                )));
            }
        }
        (Some(_), _) => return Err(refuse("banks given for no banks".to_string())),
        (None, n_banks) => return Err(refuse(format!("{n_banks} banks and no window"))),
    }
    check_window_len(WHAT, "cur", p.cur.len(), row)?;
    check_window_len(WHAT, "queries", p.queries.len(), p.nq * p.n)?;
    check_window_len(WHAT, "y", p.y.len(), row * p.nq)?;
    check_window_len(WHAT, "scores", p.scores.len(), p.m * MIX_SCORE_ROW)
}
