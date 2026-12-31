//! The wide residual of Mistral 5 (`mistral5`): the token's state is `streams` rows of `dim` values, a
//! sublayer reads one mix of them and writes its output back into all of them.
//!
//! Reference: `nvidia/wide_residual.py` (the torch branch `WideResidualReadout.read` / `read_normed` and
//! `WideResidualConnection.write`, and the fused Triton kernel `_fused_wide_read_rms_norm_kernel` the served model runs) and
//! `nvidia/model.py:780-831` (the embedding row is repeated into every stream, the last read is the model's `readout`).
//!
//! - read: `mix = sum_s read_s * x_s`, then `rms_norm(mix) * weight` (no `1 + w`), per row.
//! - write: `x_s <- update * write_s + x_s * keep_s`.
//!   A producing sublayer writes with its own connection; a consuming sublayer reads with its own.
//!
//! The factors are what a header holds. The checkpoint trains their logits, which [`read_factor`], [`write_factor`] and
//! [`keep_factor`] turn into them where the checkpoint is read.
//!
//! [`Precision::F32`] rounds nowhere: the exact arithmetic of the reference's torch branch (not the oracle's `--streams fp32` taps,
//! whose read still rounds its mix and its output to bf16). [`Precision::Bf16Served`] adds the
//! rounding points of the fused kernel with bf16 streams, which is how Nano runs (`params.json` has no `residual_in_fp32`; the
//! reference defaults it to False, `model.py:700`): the read factor, the stored stream, the mix before the norm and the norm output
//! go to bf16, and the update is a bf16 value. The sublayers' own arithmetic is outside this module and stays f32.

use gguf::quant::{bf16_bits_to_f32, fp32_to_bf16_bits};

/// A refusal of the `mistral5` host reference math: a length that is not the spec's, a value that is not finite, or a
/// spec that cannot run.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RefError {
    /// A slice of the wrong length: what it is, the length the spec fixes, the length given.
    #[error("{what}: expected {want} values, got {got}")]
    Shape {
        what: &'static str,
        want: usize,
        got: usize,
    },
    /// A NaN or an infinity where the arithmetic is undefined: what, the token and the index in the row.
    #[error("{what}: a non-finite value at token {token}, index {index}")]
    NonFinite {
        what: &'static str,
        token: usize,
        index: usize,
    },
    /// A spec that no model has (a zero width, more picks than experts).
    #[error("{what}")]
    Spec { what: &'static str },
}

impl RefError {
    /// The same refusal naming the token it came from: a row function does not know its token.
    #[must_use]
    pub fn at_token(self, token: usize) -> RefError {
        match self {
            RefError::NonFinite { what, index, .. } => RefError::NonFinite { what, token, index },
            e @ (RefError::Shape { .. } | RefError::Spec { .. }) => e,
        }
    }
}

/// `got` must hold exactly `want` values.
pub(super) fn expect_len(what: &'static str, got: &[f32], want: usize) -> Result<(), RefError> {
    if got.len() == want {
        Ok(())
    } else {
        Err(RefError::Shape {
            what,
            want,
            got: got.len(),
        })
    }
}

/// No value of `xs` is NaN or infinite (token 0: the caller adds its token with [`RefError::at_token`]).
pub(super) fn ensure_finite(what: &'static str, xs: &[f32]) -> Result<(), RefError> {
    match xs.iter().position(|v| !v.is_finite()) {
        None => Ok(()),
        Some(index) => Err(RefError::NonFinite {
            what,
            token: 0,
            index,
        }),
    }
}

/// Where the arithmetic rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// No rounding point: the reference's torch branch in f32.
    F32,
    /// The fused kernel's rounding points with bf16 streams and a bf16 norm weight (the module doc names them).
    Bf16Served,
}

impl Precision {
    fn round(self, x: f32) -> f32 {
        match self {
            Precision::F32 => x,
            Precision::Bf16Served => round_bf16(x),
        }
    }
}

/// `x` rounded to the nearest bf16 (ties to even) and widened back.
#[must_use]
pub fn round_bf16(x: f32) -> f32 {
    bf16_bits_to_f32(fp32_to_bf16_bits(x))
}

/// The logistic function in f32, `1 / (1 + e^-x)`: the kernels' `tl.sigmoid`.
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// A stream's part of a read from the checkpoint's `*.reader.read_logit`: `sigmoid(l)`.
#[must_use]
pub fn read_factor(read_logit: f32) -> f32 {
    sigmoid(read_logit)
}

/// An update's part written into a stream, from `*.writer.write_logit`: `2 sigmoid(l)`.
#[must_use]
pub fn write_factor(write_logit: f32) -> f32 {
    sigmoid(write_logit) * 2.0
}

/// What a stream keeps of itself under a write, from `*.writer.discount.retention_logit` and
/// `wide_residual.retention.max_forget`: `1 - max_forget * sigmoid(-l)`, one fused multiply-add as in the kernel.
#[must_use]
pub fn keep_factor(retention_logit: f32, max_forget: f32) -> f32 {
    sigmoid(-retention_logit).mul_add(-max_forget, 1.0)
}

/// `x * rsqrt(mean(x^2) + eps) * weight`, the reference's norm in the kernel's order. The sum of squares is taken in f64
/// (`qdot::sum_sq_f64`, the owner `ops::rms_norm` uses), the mean narrowed to f32. Lengths are the caller's to check.
pub(super) fn rms_norm_row(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean = (qdot::sum_sq_f64(x) / x.len() as f64) as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    x.iter().zip(weight).map(|(&v, &w)| v * scale * w).collect()
}

/// One sublayer's reader: `read[streams]`, a factor a stream ([`read_factor`]).
#[derive(Clone, Copy, Debug)]
pub struct Reader<'a> {
    pub read: &'a [f32],
}

/// One sublayer's writer: `write[streams]` ([`write_factor`]) and `keep[streams]` ([`keep_factor`]).
#[derive(Clone, Copy, Debug)]
pub struct Writer<'a> {
    pub write: &'a [f32],
    pub keep: &'a [f32],
}

/// The residual's shape and arithmetic. A token's streams are `streams * dim` values, stream-major (`[stream][dim]`).
#[derive(Clone, Copy, Debug)]
pub struct WideSpec {
    /// `dim` (3072 for Nano).
    pub dim: usize,
    /// `wide_residual.num_residuals` (3; the MTP layer has 1).
    pub streams: usize,
    /// `norm_eps` (1e-5).
    pub norm_eps: f32,
    /// Where the arithmetic rounds.
    pub precision: Precision,
}

impl WideSpec {
    /// Values in one token's streams.
    #[must_use]
    pub fn row_len(&self) -> usize {
        self.dim * self.streams
    }

    pub(super) fn check(&self) -> Result<(), RefError> {
        if self.dim == 0 || self.streams == 0 {
            return Err(RefError::Spec {
                what: "wide residual: dim and streams are above 0",
            });
        }
        Ok(())
    }

    /// The streams a token starts with: its embedding row repeated into every stream (`model.py:798`).
    pub fn embed(&self, embedding_row: &[f32]) -> Result<Vec<f32>, RefError> {
        self.check()?;
        expect_len("embedding row", embedding_row, self.dim)?;
        Ok(embedding_row.repeat(self.streams))
    }

    /// `sum_s read_s * x_s` over one token's `streams`, before the norm.
    pub fn read_mix(&self, streams: &[f32], reader: Reader<'_>) -> Result<Vec<f32>, RefError> {
        self.check()?;
        expect_len("streams", streams, self.row_len())?;
        expect_len("read factors", reader.read, self.streams)?;
        let mut mix = vec![0.0f32; self.dim];
        for (stream, &read) in streams.chunks_exact(self.dim).zip(reader.read) {
            let factor = self.precision.round(read);
            for (m, &x) in mix.iter_mut().zip(stream) {
                *m = factor.mul_add(x, *m);
            }
        }
        Ok(mix)
    }

    /// A sublayer's input: the read of one token's `streams`, normed with the sublayer's norm weight.
    pub fn read_normed(
        &self,
        streams: &[f32],
        reader: Reader<'_>,
        norm_weight: &[f32],
    ) -> Result<Vec<f32>, RefError> {
        expect_len("norm weight", norm_weight, self.dim)?;
        let mut mix = self.read_mix(streams, reader)?;
        for m in &mut mix {
            *m = self.precision.round(*m);
        }
        let mut out = rms_norm_row(&mix, norm_weight, self.norm_eps);
        for o in &mut out {
            *o = self.precision.round(*o);
        }
        Ok(out)
    }

    /// The model's last read: the streams mixed by `wide_residual_readout`'s factors and normed by the final `norm.weight`
    /// (`model.py:831`); the hidden row that feeds `output.weight`.
    pub fn readout(
        &self,
        streams: &[f32],
        readout: &[f32],
        final_norm: &[f32],
    ) -> Result<Vec<f32>, RefError> {
        self.read_normed(streams, Reader { read: readout }, final_norm)
    }

    /// A sublayer's write into one token's `streams`, in place: `update` (plus `extra_update` where a block adds a second
    /// output, the MoE's shared expert) is scaled by `write_s` into stream `s`, whose old value is kept by
    /// `keep_s`. The product and the sum are one fused multiply-add, as in the kernel.
    pub fn write(
        &self,
        streams: &mut [f32],
        writer: Writer<'_>,
        update: &[f32],
        extra_update: Option<&[f32]>,
    ) -> Result<(), RefError> {
        self.check()?;
        expect_len("streams", streams, self.row_len())?;
        expect_len("write factors", writer.write, self.streams)?;
        expect_len("keep factors", writer.keep, self.streams)?;
        expect_len("update", update, self.dim)?;
        if let Some(extra) = extra_update {
            expect_len("extra update", extra, self.dim)?;
        }
        let total: Vec<f32> = update
            .iter()
            .enumerate()
            .map(|(i, &u)| {
                let u = self.precision.round(u);
                match extra_update {
                    Some(extra) => u + self.precision.round(extra[i]),
                    None => u,
                }
            })
            .collect();
        let connections = writer.write.iter().zip(writer.keep);
        for (stream, (&write, &keep)) in streams.chunks_exact_mut(self.dim).zip(connections) {
            for (x, &u) in stream.iter_mut().zip(&total) {
                *x = self.precision.round(u.mul_add(write, *x * keep));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) mod fixture {
    //! The checked-in oracle fixture (`crates/model/tests/mistral5_moe_fixture.{bin,json}`, written by
    //! `tools/ref/mistral5/moe_ref.py`): f32 little-endian arrays back to back and their index.

    use std::collections::HashMap;

    use serde_json::Value;

    use super::{keep_factor, read_factor, write_factor};

    const BIN: &[u8] = include_bytes!("../../../tests/mistral5_moe_fixture.bin");
    const JSON: &str = include_str!("../../../tests/mistral5_moe_fixture.json");

    pub(in crate::arch::mistral5) struct Fixture {
        doc: Value,
        floats: Vec<f32>,
        /// The factors of the checkpoint's logits, by the logits' array name.
        factors: HashMap<String, Vec<f32>>,
    }

    impl Fixture {
        pub(in crate::arch::mistral5) fn load() -> Fixture {
            let (words, rest) = BIN.as_chunks::<4>();
            assert!(rest.is_empty(), "the fixture holds whole f32 words");
            let floats = words.iter().map(|w| f32::from_le_bytes(*w)).collect();
            let mut f = Fixture {
                doc: serde_json::from_str(JSON).expect("the fixture index is JSON"),
                floats,
                factors: HashMap::new(),
            };
            let max_forget = f.spec_f32("max_forget");
            let names: Vec<String> = f.doc["arrays"]
                .as_object()
                .expect("the fixture's arrays")
                .keys()
                .cloned()
                .collect();
            for name in names {
                let factor: &dyn Fn(f32) -> f32 = match name.rsplit('.').next() {
                    Some("read_logit") => &read_factor,
                    Some("write_logit") => &write_factor,
                    Some("retention_logit") => &|l| keep_factor(l, max_forget),
                    _ => continue,
                };
                let made = f.get(&name).iter().map(|&l| factor(l)).collect();
                f.factors.insert(name, made);
            }
            f
        }

        /// The factors a header holds of the checkpoint's logits `name`.
        pub(in crate::arch::mistral5) fn factor(&self, name: &str) -> &[f32] {
            self.factors
                .get(name)
                .unwrap_or_else(|| panic!("fixture has no logits {name}"))
        }

        pub(in crate::arch::mistral5) fn spec_usize(&self, key: &str) -> usize {
            self.doc["spec"][key]
                .as_u64()
                .unwrap_or_else(|| panic!("fixture spec has no integer {key}")) as usize
        }

        pub(in crate::arch::mistral5) fn spec_f32(&self, key: &str) -> f32 {
            self.doc["spec"][key]
                .as_f64()
                .unwrap_or_else(|| panic!("fixture spec has no number {key}")) as f32
        }

        pub(in crate::arch::mistral5) fn get(&self, name: &str) -> &[f32] {
            let entry = &self.doc["arrays"][name];
            let off = entry["off"]
                .as_u64()
                .unwrap_or_else(|| panic!("fixture has no array {name}"))
                as usize;
            let len: usize = entry["shape"]
                .as_array()
                .expect("a shape")
                .iter()
                .map(|d| d.as_u64().expect("a dimension") as usize)
                .product();
            &self.floats[off..off + len]
        }

        pub(in crate::arch::mistral5) fn ints(&self, name: &str) -> Vec<u32> {
            self.doc["ints"][name]
                .as_array()
                .unwrap_or_else(|| panic!("fixture has no int array {name}"))
                .iter()
                .map(|v| v.as_u64().expect("a non-negative integer") as u32)
                .collect()
        }

        pub(in crate::arch::mistral5) fn fact(&self, name: &str) -> f64 {
            self.doc["facts"][name]
                .as_f64()
                .unwrap_or_else(|| panic!("fixture has no fact {name}"))
        }
    }

    /// The largest `|got - want|` over a tap, panicking past `band * max|want|`: the band is relative to the tap's own size so
    /// a tap of any magnitude is held to the same f32 budget. Returns the measured ratio for the report.
    pub(in crate::arch::mistral5) fn close(
        name: &str,
        got: &[f32],
        want: &[f32],
        band: f64,
    ) -> f64 {
        assert_eq!(got.len(), want.len(), "{name}: length");
        let scale = want.iter().fold(0.0f64, |m, &v| m.max(f64::from(v.abs())));
        let (worst, at) = got
            .iter()
            .zip(want)
            .enumerate()
            .map(|(i, (&g, &w))| ((f64::from(g) - f64::from(w)).abs(), i))
            .fold((0.0, 0), |m, x| if x.0 > m.0 { x } else { m });
        let ratio = worst / scale.max(f64::MIN_POSITIVE);
        assert!(
            ratio <= band,
            "{name}: worst |got - want| {worst:e} at {at} (got {}, want {}) is {ratio:e} of the tap's max {scale:e}, band {band:e}",
            got[at],
            want[at],
        );
        ratio
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::{Fixture, close};
    use super::*;

    /// Band, relative to the tap's max. Derived worst case: one f32 op is within 2^-24 = 6e-8 of exact, a 32-term sum within
    /// 32 * 6e-8 = 2e-6, and a write + read + norm is 4 dependent ops of that size, so 1e-5 bounds any input from above.
    /// Measured on the Spark (aarch64) 2026-12-18: 1.0e-7 on this fixture; the band is 10x the measurement. At this band a flipped
    /// retention sign is red (5e-2 of the tap max) and so is a norm that drops its eps (1.3e-6); a libm that differs by an ulp is not.
    const F32_BAND: f64 = 1e-6;

    fn spec(f: &Fixture, precision: Precision) -> WideSpec {
        WideSpec {
            dim: f.spec_usize("dim"),
            streams: f.spec_usize("streams"),
            norm_eps: f.spec_f32("norm_eps"),
            precision,
        }
    }

    fn rows(x: &[f32], len: usize) -> impl Iterator<Item = &[f32]> {
        x.chunks_exact(len)
    }

    #[test]
    fn wide_f32_matches_the_reference_torch_branch() {
        let f = Fixture::load();
        let s = spec(&f, Precision::F32);
        let (streams, update, extra) = (f.get("w.streams"), f.get("w.update"), f.get("w.extra"));
        let reader = Reader {
            read: f.factor("w.read_logit"),
        };
        let writer = Writer {
            write: f.factor("w.write_logit"),
            keep: f.factor("w.retention_logit"),
        };
        let norm = f.get("w.norm");
        let (mut written, mut written_normed) = (Vec::new(), Vec::new());
        let (mut two, mut two_normed, mut read_only, mut readout) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for ((row, u), e) in rows(streams, s.row_len())
            .zip(rows(update, s.dim))
            .zip(rows(extra, s.dim))
        {
            let mut r = row.to_vec();
            s.write(&mut r, writer, u, None).unwrap();
            written_normed.extend(s.read_normed(&r, reader, norm).unwrap());
            written.extend(r);
            let mut r2 = row.to_vec();
            s.write(&mut r2, writer, u, Some(e)).unwrap();
            two_normed.extend(s.read_normed(&r2, reader, norm).unwrap());
            two.extend(r2);
            read_only.extend(s.read_normed(row, reader, norm).unwrap());
            readout.extend(s.readout(row, reader.read, norm).unwrap());
        }
        let worst = [
            close("written streams", &written, f.get("w.written"), F32_BAND),
            close(
                "written normed",
                &written_normed,
                f.get("w.normed"),
                F32_BAND,
            ),
            close(
                "two updates, streams",
                &two,
                f.get("w.two_update_streams"),
                F32_BAND,
            ),
            close(
                "two updates, normed",
                &two_normed,
                f.get("w.two_update_normed"),
                F32_BAND,
            ),
            close("read only", &read_only, f.get("w.read_only"), F32_BAND),
            close("readout", &readout, f.get("w.readout"), F32_BAND),
        ]
        .into_iter()
        .fold(0.0, f64::max);
        eprintln!("wide f32: worst error {worst:e} of the tap max (band {F32_BAND:e})");
    }

    /// bf16 rows: a value is one bf16 step (2^-8 of itself) from the kernel's only where a pre-rounding difference of about
    /// 1e-7 crosses a rounding boundary, so every element is within one bf16 step and nearly all are equal. Measured on the
    /// Spark (aarch64) 2026-12-18: 0 elements differ in every row; the 2 % allowance is for another target's libm, and the
    /// bf16 stores dropped (FAIL-first) differ in 384 of 384.
    fn bf16_close(name: &str, got: &[f32], want: &[f32]) {
        let mut off = 0;
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let step = f64::from(w.abs()) / 128.0;
            assert!(
                (f64::from(g) - f64::from(w)).abs() <= step,
                "{name}[{i}]: got {g}, want {w}, more than one bf16 step apart"
            );
            off += usize::from(g != w);
        }
        assert!(
            off * 50 <= got.len(),
            "{name}: {off} of {} elements differ from the kernel's, more than 2 %",
            got.len()
        );
        eprintln!(
            "wide bf16 {name}: {off} of {} elements one step off",
            got.len()
        );
    }

    #[test]
    fn wide_bf16_served_matches_the_kernel_transcription() {
        let f = Fixture::load();
        let s = spec(&f, Precision::Bf16Served);
        let reader = Reader {
            read: f.factor("w.read_logit"),
        };
        let writer = Writer {
            write: f.factor("w.write_logit"),
            keep: f.factor("w.retention_logit"),
        };
        let (norm, streams, update) = (f.get("k.norm"), f.get("k.streams"), f.get("k.update"));
        let extra = f.get("k.extra");
        let (mut written, mut normed, mut read_only) = (Vec::new(), Vec::new(), Vec::new());
        let (mut written2, mut normed2) = (Vec::new(), Vec::new());
        for ((row, u), e) in rows(streams, s.row_len())
            .zip(rows(update, s.dim))
            .zip(rows(extra, s.dim))
        {
            let mut r = row.to_vec();
            s.write(&mut r, writer, u, None).unwrap();
            normed.extend(s.read_normed(&r, reader, norm).unwrap());
            written.extend(r);
            read_only.extend(s.read_normed(row, reader, norm).unwrap());
            let mut r2 = row.to_vec();
            s.write(&mut r2, writer, u, Some(e)).unwrap();
            normed2.extend(s.read_normed(&r2, reader, norm).unwrap());
            written2.extend(r2);
        }
        bf16_close("written streams", &written, f.get("k.written"));
        bf16_close("normed", &normed, f.get("k.normed"));
        bf16_close("read only", &read_only, f.get("k.read_only"));
        bf16_close("written with extra", &written2, f.get("k.written_extra"));
        bf16_close("normed with extra", &normed2, f.get("k.normed_extra"));
        assert!(
            written.iter().all(|&v| v == round_bf16(v)),
            "a bf16 stream holds only bf16 values"
        );
    }

    #[test]
    fn embed_repeats_the_row_into_every_stream() {
        let s = WideSpec {
            dim: 4,
            streams: 3,
            norm_eps: 1e-5,
            precision: Precision::F32,
        };
        let row = [1.0, -2.0, 3.0, 0.5];
        let streams = s.embed(&row).unwrap();
        assert_eq!(streams.len(), 12);
        for stream in streams.as_chunks::<4>().0 {
            assert_eq!(*stream, row);
        }
    }

    #[test]
    fn a_wrong_length_or_spec_is_refused_by_name() {
        let s = WideSpec {
            dim: 4,
            streams: 3,
            norm_eps: 1e-5,
            precision: Precision::F32,
        };
        let reader = Reader { read: &[0.0; 3] };
        assert_eq!(
            s.read_mix(&[0.0; 11], reader).unwrap_err(),
            RefError::Shape {
                what: "streams",
                want: 12,
                got: 11
            }
        );
        let mut streams = [0.0; 12];
        let writer = Writer {
            write: &[0.0; 3],
            keep: &[0.0; 2],
        };
        assert_eq!(
            s.write(&mut streams, writer, &[0.0; 4], None).unwrap_err(),
            RefError::Shape {
                what: "keep factors",
                want: 3,
                got: 2
            }
        );
        let empty = WideSpec { dim: 0, ..s };
        assert!(matches!(empty.embed(&[]), Err(RefError::Spec { .. })));
    }

    #[test]
    fn round_bf16_is_nearest_even() {
        assert_eq!(round_bf16(1.0), 1.0);
        // 1 + 2^-8 is the midpoint between 1 and 1 + 2^-7: ties to the even mantissa, 1.0.
        assert_eq!(round_bf16(1.0 + 2f32.powi(-8)), 1.0);
        assert_eq!(round_bf16(1.0 + 3.0 * 2f32.powi(-9)), 1.0 + 2f32.powi(-7));
        assert!(round_bf16(f32::NAN).is_nan());
    }
}
