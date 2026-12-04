//! The tap band of the Metal tower's gate: the distance of our tensor from the reference's f32,
//! the controls the band is drawn from, the line a compared tap prints and the tap collector.
//! The rules are the CUDA tower gates' (`gpu-gates`'s `shared/vision_taps.rs`, the Qwen3-VL
//! tower's and the Qwen3.8 media gate's): a tap passes when `rms(ours − ref) / rms(ref)` is at
//! most [`K_TAP`] times the larger of three controls — the reference's own CPU-twin distance
//! from its device run, the distance of the reference rounded to bf16 from itself (the floor of
//! any bf16 tower), and, for a free-running tap, the network's sensitivity: our own encode
//! against our encode with the last bit of one patch value in sixteen flipped. This file is the
//! band half of that one for f32 taps (the Metal tower's stream is f32, the CUDA tower's bf16):
//! a second copy until the hoist of the band into `crates/refset` gives both one owner.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use bloomery_metal::vision::TapSink;

use super::oracle;

/// A tap passes when `rms(ours − ref) / rms(ref)` is at most this multiple of the larger of its
/// controls. PIN(2026-10-10, the CUDA tower's gate): fixed before the first run of the Qwen3-VL
/// tower against the Clef set; the design's prediction is a block output at about 1.6× the
/// rounding floor, so 4 leaves room for a free-running network's amplification without admitting
/// an order-one defect.
pub const K_TAP: f64 = 4.0;

/// A sensitivity run flips the last bit of every `NOISE_EVERY`-th input value (a 1-ulp noise of
/// the order of rounding the patches to bf16).
const NOISE_EVERY: usize = 16;

/// `ours` against `refv`: `max|Δ| / max|ref|` and `rms(Δ) / rms(ref)`.
#[derive(Clone, Copy, Debug)]
pub struct Dist {
    pub max_rel: f64,
    pub rms_rel: f64,
}

pub fn dist_f32(ours: &[f32], refv: &[f32]) -> Dist {
    let (mut max_d, mut max_r, mut sd, mut sr) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in ours.iter().zip(refv) {
        let (x, y) = (f64::from(a), f64::from(b));
        max_d = max_d.max((x - y).abs());
        max_r = max_r.max(y.abs());
        sd += (x - y) * (x - y);
        sr += y * y;
    }
    Dist {
        max_rel: max_d / max_r,
        rms_rel: (sd / sr).sqrt(),
    }
}

/// The reference rounded to bf16 against itself: the floor of any bf16 tower's distance.
pub fn floor(refv: &[f32]) -> f64 {
    let rounded: Vec<f32> = refv.iter().map(|&v| oracle::bf16_round(v)).collect();
    dist_f32(&rounded, refv).rms_rel
}

/// The last bit of every [`NOISE_EVERY`]-th bf16 value flipped, in place.
pub fn nudge(bits: &mut [u16]) {
    for (i, v) in bits.iter_mut().enumerate() {
        if i % NOISE_EVERY == 0 {
            *v ^= 1;
        }
    }
}

/// [`nudge`] on f32 rows that hold bf16 values (a reference tap): the bit that is a bf16's last.
pub fn nudge_f32(values: &mut [f32]) {
    for (i, v) in values.iter_mut().enumerate() {
        if i % NOISE_EVERY == 0 {
            *v = f32::from_bits(v.to_bits() ^ (1 << 16));
        }
    }
}

/// The network's sensitivity at a tap: the distance of the nudged run's tensor from the run's own.
pub fn sens(nudged: &[f32], run: &[f32]) -> f64 {
    dist_f32(nudged, run).rms_rel
}

/// One compared tap's line: `rms(ours − ref) / rms(ref)` against [`K_TAP`] times the larger of
/// its controls. `stem` names the image (or the forced step), `tap` the node.
pub fn band_check(
    stem: &str,
    tap: &str,
    ours: &[f32],
    refv: &[f32],
    twin: f64,
    floor: f64,
    sens: Option<f64>,
) -> bool {
    if ours.len() != refv.len() {
        println!(
            "tap {stem:<18} {tap:<14} FAIL: {} values, the set has {}",
            ours.len(),
            refv.len()
        );
        return false;
    }
    let d = dist_f32(ours, refv);
    let ctl = twin.max(floor).max(sens.unwrap_or(0.0));
    let pass = d.rms_rel.is_finite() && d.rms_rel <= K_TAP * ctl;
    println!(
        "tap {stem:<18} {tap:<14} max|rel| {:.3e}  rms rel {:.3e}  controls twin {twin:.2e} floor {floor:.2e} sens {}  ratio {:.2} (at most {K_TAP})  {}",
        d.max_rel,
        d.rms_rel,
        sens.map_or("-".to_string(), |s| format!("{s:.2e}")),
        d.rms_rel / ctl,
        verdict(pass)
    );
    pass
}

fn verdict(pass: bool) -> &'static str {
    if pass { "PASS" } else { "FAIL" }
}

/// Collects the named tensors of one encode: f32 rows in [`Collect::f32`], binary16 rows as
/// their bits in [`Collect::f16`] when `bits` is set.
pub struct Collect {
    want: HashSet<String>,
    bits: bool,
    pub f32: HashMap<String, Vec<f32>>,
    pub f16: HashMap<String, Vec<u16>>,
}

impl Collect {
    pub fn new(want: HashSet<String>, bits: bool) -> Collect {
        Collect {
            want,
            bits,
            f32: HashMap::new(),
            f16: HashMap::new(),
        }
    }

    /// A sink that asks for the same names and has taken none.
    pub fn again(&self) -> Collect {
        Collect::new(self.want.clone(), self.bits)
    }

    /// The tensor `name` as f32: an f32 tap as it is, a binary16 one widened exactly.
    pub fn widened(&self, name: &str) -> Result<Cow<'_, [f32]>, String> {
        if let Some(v) = self.f32.get(name) {
            return Ok(Cow::Borrowed(v));
        }
        match self.f16.get(name) {
            Some(bits) => Ok(Cow::Owned(
                bits.iter().map(|&b| gguf::quant::half_to_f32(b)).collect(),
            )),
            None => Err(format!("tap {name} was not taken")),
        }
    }

    /// The bits of the binary16 tensor `name`.
    pub fn bits(&self, name: &str) -> Result<&[u16], String> {
        self.f16
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| format!("binary16 tap {name} was not taken"))
    }
}

impl TapSink for Collect {
    fn wants(&self, name: &str) -> bool {
        self.want.contains(name)
    }
    fn take_f32(&mut self, name: &str, _cols: usize, values: Vec<f32>) {
        self.f32.insert(name.to_string(), values);
    }
    fn take_f16(&mut self, name: &str, _cols: usize, bits: Vec<u16>) {
        if self.bits {
            self.f16.insert(name.to_string(), bits);
        } else {
            self.f32.insert(
                name.to_string(),
                bits.iter().map(|&b| gguf::quant::half_to_f32(b)).collect(),
            );
        }
    }
}

/// A sink that keeps only the largest magnitude of each tensor it is asked for.
pub struct Maxima {
    want: HashSet<String>,
    pub max: HashMap<String, f32>,
}

impl Maxima {
    pub fn new(want: HashSet<String>) -> Maxima {
        Maxima {
            want,
            max: HashMap::new(),
        }
    }
}

impl TapSink for Maxima {
    fn wants(&self, name: &str) -> bool {
        self.want.contains(name)
    }
    fn take_f32(&mut self, name: &str, _cols: usize, values: Vec<f32>) {
        let m = values.iter().fold(0.0f32, |m, &v| peak(m, v.abs()));
        self.max.insert(name.to_string(), m);
    }
}

/// The larger of two magnitudes, and NaN if either is: `f32::max` answers the other operand for
/// a NaN, which would drop it from a maximum.
pub fn peak(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.max(b)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use bloomery_metal::vision::TapSink;

    use super::{Maxima, peak};

    fn sink(names: &[&str]) -> Maxima {
        Maxima::new(
            names
                .iter()
                .map(|n| (*n).to_string())
                .collect::<HashSet<_>>(),
        )
    }

    /// The largest magnitude of a tensor is kept; a NaN anywhere in it is kept as NaN (`f32::max`
    /// would hand back the other operand and the range clause would never see it), through the
    /// f32 and the binary16 entry, and an infinity stays an infinity.
    #[test]
    fn a_nan_is_not_dropped_from_the_maximum() {
        let mut m = sink(&["plain", "nan_f32", "nan_first", "nan_f16", "inf"]);
        m.take_f32("plain", 3, vec![1.0, -7.5, 3.0]);
        m.take_f32("nan_f32", 3, vec![1.0, f32::NAN, 3.0]);
        m.take_f32("nan_first", 3, vec![f32::NAN, 1.0, f32::INFINITY]);
        // binary16 bits: 1.0, a quiet NaN, 1.0.
        m.take_f16("nan_f16", 3, vec![0x3c00, 0x7e00, 0x3c00]);
        m.take_f32("inf", 2, vec![1.0, f32::NEG_INFINITY]);
        assert_eq!(m.max["plain"], 7.5);
        assert!(m.max["nan_f32"].is_nan(), "{}", m.max["nan_f32"]);
        assert!(m.max["nan_first"].is_nan(), "{}", m.max["nan_first"]);
        assert!(m.max["nan_f16"].is_nan(), "{}", m.max["nan_f16"]);
        assert_eq!(m.max["inf"], f32::INFINITY);
    }

    /// `peak` is `max` for numbers, in either order, and NaN for a NaN in either place.
    #[test]
    fn peak_is_max_except_for_nan() {
        assert_eq!(peak(1.0, 2.0), 2.0);
        assert_eq!(peak(2.0, 1.0), 2.0);
        assert_eq!(peak(0.0, f32::INFINITY), f32::INFINITY);
        assert!(peak(f32::NAN, 1.0).is_nan());
        assert!(peak(1.0, f32::NAN).is_nan());
        assert!(peak(f32::NAN, f32::NAN).is_nan());
    }
}
