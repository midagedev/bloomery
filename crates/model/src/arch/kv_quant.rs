//! Multi-tier quantized KV cache descriptors and shared FWHT-128 parameters.
//!
//! One pure-Rust owner shared between placement (`place_hybrid::KvLayout`), device kernels
//! (`gpu::kv_quant_h128`, `gpu::attention_h128`), sequence snapshots (`gpu_glimmer::seq`), and CLI
//! seats (`--cache-type-k` / `--cache-type-v`, `-ctk` / `-ctv`):
//!
//! - `f16` (`256 B/row`, 16.0 b/val): raw FP16, unrotated.
//! - `q8_0` (`136 B/row`, 8.5 b/val): block-32 symmetric INT8 (`32 × u32` codes + `4 × u16` f16 scales).
//! - `hq4_1` / `q4_1` (`80 B/row`, 5.0 b/val): randomized FWHT + block-32 asymmetric `[min, max]` 4-bit
//!   (`16 × u32` nibbles + `8 × u16` `(scale, min)` pairs).
//! - `hq4` / `q4_0` (`72 B/row`, 4.5 b/val): randomized FWHT + block-32 symmetric 4-bit
//!   (`16 × u32` nibbles + `4 × u16` f16 scales).
//! - `hq3` / `q3_0` (`56 B/row`, 3.5 b/val): randomized FWHT + block-32 symmetric 3-bit
//!   (`12 × u32` split `[lo0, lo1, hi]` words + `4 × u16` f16 scales).
//!
//! The randomized Hadamard transform `R(x) = D · H_128 · D · x` uses a fixed balanced Rademacher
//! sign vector `D` (`RADEMACHER_SIGN_BITS`). Because `D` and `H_128` are symmetric involutions,
//! `R^T = R` and `R^2 = I`: applying `R` to `Q` and `K` leaves `<R(q), R(k)> = <q, k>` invariant
//! with zero inner-loop rotation, and applying `R` to `V` on append and `R` once to attention
//! output `O` in the merge kernel recovers `O` in the original basis with zero extra launches.

use std::fmt;

/// Block size (values per quantization scale) shared across all quantized KV cache formats.
pub const KV_QUANT_BLOCK: usize = 32;

/// Fixed balanced 128-bit Rademacher sign mask (`64` ones, `64` zeros): bit `i` flips the sign of
/// coordinate `i` before and after the normalized Walsh-Hadamard transform `H_128`.
///
/// Generated deterministically; `count_ones` across the four words is verified by compile-time
/// assertion to equal `64`.
pub const RADEMACHER_SIGN_BITS: [u32; 4] = [
    0x96A5_3C69, // 16 ones
    0x5A36_C9A5, // 16 ones
    0xC369_A55A, // 16 ones
    0x39C6_6A93, // 16 ones
];

const _: () = assert!(
    RADEMACHER_SIGN_BITS[0].count_ones()
        + RADEMACHER_SIGN_BITS[1].count_ones()
        + RADEMACHER_SIGN_BITS[2].count_ones()
        + RADEMACHER_SIGN_BITS[3].count_ones()
        == 64
);

/// Storage format of one side (K or V) of a full-attention KV cache layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KvSideFmt {
    /// Raw FP16 (`2 B/val`, unrotated).
    #[default]
    F16,
    /// Block-32 symmetric Q8_0 (`34 B / 32 vals` = `8.5 bits/val`, unrotated).
    Q8_0,
    /// Randomized FWHT + block-32 asymmetric 4-bit `[min, max]` (`20 B / 32 vals` = `5.0 bits/val`).
    Hq4_1,
    /// Randomized FWHT + block-32 symmetric 4-bit (`18 B / 32 vals` = `4.5 bits/val`).
    Hq4,
    /// Randomized FWHT + block-32 symmetric 3-bit (`14 B / 32 vals` = `3.5 bits/val`).
    Hq3,
}

impl KvSideFmt {
    /// Allowed spellings printed in flag refusal messages.
    pub const VALID_WORDS: &'static str = "f16, q8_0, hq4_1 (q4_1), hq4 (q4_0), or hq3 (q3_0)";

    /// Parse a CLI format word (`--cache-type-k` / `--cache-type-v`, `-ctk` / `-ctv`).
    #[must_use]
    pub fn parse(word: &str) -> Option<KvSideFmt> {
        match word {
            "f16" => Some(KvSideFmt::F16),
            "q8_0" => Some(KvSideFmt::Q8_0),
            "hq4_1" | "q4_1" => Some(KvSideFmt::Hq4_1),
            "hq4" | "q4_0" => Some(KvSideFmt::Hq4),
            "hq3" | "q3_0" => Some(KvSideFmt::Hq3),
            _ => None,
        }
    }

    /// Canonical format name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            KvSideFmt::F16 => "f16",
            KvSideFmt::Q8_0 => "q8_0",
            KvSideFmt::Hq4_1 => "hq4_1",
            KvSideFmt::Hq4 => "hq4",
            KvSideFmt::Hq3 => "hq3",
        }
    }

    /// Compact kernel tag passed as a grid-uniform `u32` parameter to `kv_quant_h128` kernels.
    #[must_use]
    pub const fn tag(self) -> u32 {
        match self {
            KvSideFmt::F16 => 0,
            KvSideFmt::Q8_0 => 1,
            KvSideFmt::Hq4 => 2,
            KvSideFmt::Hq4_1 => 3,
            KvSideFmt::Hq3 => 4,
        }
    }

    /// Whether this side rotates heads via `R = D · H_128 · D` before quantizing.
    #[must_use]
    pub const fn is_rotated(self) -> bool {
        matches!(self, KvSideFmt::Hq4_1 | KvSideFmt::Hq4 | KvSideFmt::Hq3)
    }

    /// Number of `u32` code words per row of `head_dim` values, or `None` if `head_dim` is not a
    /// non-zero multiple of [`KV_QUANT_BLOCK`].
    #[must_use]
    pub const fn row_code_words(self, head_dim: usize) -> Option<usize> {
        if head_dim == 0 || !head_dim.is_multiple_of(KV_QUANT_BLOCK) {
            return None;
        }
        let blocks = head_dim / KV_QUANT_BLOCK;
        Some(match self {
            KvSideFmt::F16 => blocks * 16,
            KvSideFmt::Q8_0 => blocks * 8,
            KvSideFmt::Hq4 | KvSideFmt::Hq4_1 => blocks * 4,
            KvSideFmt::Hq3 => blocks * 3,
        })
    }

    /// Number of `u16` scale entries per row of `head_dim` values (`0` for `F16`), or `None` if
    /// `head_dim` is not a non-zero multiple of [`KV_QUANT_BLOCK`].
    #[must_use]
    pub const fn row_scale_u16s(self, head_dim: usize) -> Option<usize> {
        if head_dim == 0 || !head_dim.is_multiple_of(KV_QUANT_BLOCK) {
            return None;
        }
        let blocks = head_dim / KV_QUANT_BLOCK;
        Some(match self {
            KvSideFmt::F16 => 0,
            KvSideFmt::Q8_0 | KvSideFmt::Hq4 | KvSideFmt::Hq3 => blocks,
            KvSideFmt::Hq4_1 => blocks * 2,
        })
    }

    /// Exact device/host bytes stored per head row of `head_dim` values.
    #[must_use]
    pub const fn row_bytes(self, head_dim: u64) -> Option<u64> {
        if head_dim == 0 || !head_dim.is_multiple_of(KV_QUANT_BLOCK as u64) {
            return None;
        }
        let blocks = head_dim / KV_QUANT_BLOCK as u64;
        let per_block = match self {
            KvSideFmt::F16 => 64u64,
            KvSideFmt::Q8_0 => 34u64,
            KvSideFmt::Hq4_1 => 20u64,
            KvSideFmt::Hq4 => 18u64,
            KvSideFmt::Hq3 => 14u64,
        };
        blocks.checked_mul(per_block)
    }

    /// Effective bits per stored scalar value.
    #[must_use]
    pub const fn bits_per_value(self) -> f32 {
        match self {
            KvSideFmt::F16 => 16.0,
            KvSideFmt::Q8_0 => 8.5,
            KvSideFmt::Hq4_1 => 5.0,
            KvSideFmt::Hq4 => 4.5,
            KvSideFmt::Hq3 => 3.5,
        }
    }
}

impl fmt::Display for KvSideFmt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Independent K and V cache formats for full-attention layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct KvPair {
    pub k: KvSideFmt,
    pub v: KvSideFmt,
}

impl KvPair {
    /// Lossless FP16 K and V.
    pub const F16: KvPair = KvPair {
        k: KvSideFmt::F16,
        v: KvSideFmt::F16,
    };

    /// Whether both K and V are unquantized FP16.
    #[must_use]
    pub const fn is_f16(self) -> bool {
        matches!(
            self,
            KvPair {
                k: KvSideFmt::F16,
                v: KvSideFmt::F16
            }
        )
    }

    /// Resolve `--cache-type-k` (`k`) and `--cache-type-v` (`v`):
    /// - Neither set => `(f16, f16)`.
    /// - Only `--cache-type-k` set => both K and V use that format (matches bloomery's single-flag
    ///   convention on Qwen3/Qwen3.8).
    /// - Only `--cache-type-v` set => K stays `f16`, V uses that format.
    /// - Both set => independent K and V formats (e.g. `-ctk q8_0 -ctv hq4`).
    pub fn from_flags(k: Option<&str>, v: Option<&str>) -> Result<KvPair, String> {
        let parse_one = |flag: &str, word: &str| -> Result<KvSideFmt, String> {
            KvSideFmt::parse(word)
                .ok_or_else(|| format!("{flag} takes {}, not {word:?}", KvSideFmt::VALID_WORDS))
        };
        match (k, v) {
            (None, None) => Ok(KvPair::F16),
            (Some(kw), None) => {
                let fmt = parse_one("--cache-type-k", kw)?;
                Ok(KvPair { k: fmt, v: fmt })
            }
            (None, Some(vw)) => {
                let fmt = parse_one("--cache-type-v", vw)?;
                Ok(KvPair {
                    k: KvSideFmt::F16,
                    v: fmt,
                })
            }
            (Some(kw), Some(vw)) => Ok(KvPair {
                k: parse_one("--cache-type-k", kw)?,
                v: parse_one("--cache-type-v", vw)?,
            }),
        }
    }

    /// Exact bytes per sequence position for a full-attention GQA layer of `kv_heads` heads with key
    /// width `head_dim` and value width `value_dim`.
    #[must_use]
    pub const fn position_bytes(self, kv_heads: u64, head_dim: u64, value_dim: u64) -> Option<u64> {
        let Some(kb) = self.k.row_bytes(head_dim) else {
            return None;
        };
        let Some(vb) = self.v.row_bytes(value_dim) else {
            return None;
        };
        let Some(per_head) = kb.checked_add(vb) else {
            return None;
        };
        kv_heads.checked_mul(per_head)
    }
}

impl fmt::Display for KvPair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.k == self.v {
            write!(f, "{}", self.k)
        } else {
            write!(f, "k={}/v={}", self.k, self.v)
        }
    }
}

/// Host reference of the self-inverse randomized Walsh-Hadamard transform `R(x) = D · H_128 · D · x`.
#[must_use]
pub fn fwht_128_host(x: &[f32; 128]) -> [f32; 128] {
    const INV_SQRT_128: f32 = 0.088_388_35;
    let mut a = *x;
    for (i, v) in a.iter_mut().enumerate() {
        let bit = (RADEMACHER_SIGN_BITS[i >> 5] >> (i & 31)) & 1;
        *v = f32::from_bits(v.to_bits() ^ (bit << 31));
    }
    let mut len = 1usize;
    while len < 128 {
        let step = len * 2;
        let mut base = 0usize;
        while base < 128 {
            for j in 0..len {
                let u = a[base + j];
                let v = a[base + j + len];
                a[base + j] = u + v;
                a[base + j + len] = u - v;
            }
            base += step;
        }
        len = step;
    }
    for (i, v) in a.iter_mut().enumerate() {
        *v *= INV_SQRT_128;
        let bit = (RADEMACHER_SIGN_BITS[i >> 5] >> (i & 31)) & 1;
        *v = f32::from_bits(v.to_bits() ^ (bit << 31));
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_bytes_and_strides_agree_across_all_formats() {
        for (fmt, bytes, code_w, scale_u) in [
            (KvSideFmt::F16, 256, 64, 0),
            (KvSideFmt::Q8_0, 136, 32, 4),
            (KvSideFmt::Hq4_1, 80, 16, 8),
            (KvSideFmt::Hq4, 72, 16, 4),
            (KvSideFmt::Hq3, 56, 12, 4),
        ] {
            assert_eq!(fmt.row_bytes(128), Some(bytes), "{fmt}");
            assert_eq!(fmt.row_code_words(128), Some(code_w), "{fmt}");
            assert_eq!(fmt.row_scale_u16s(128), Some(scale_u), "{fmt}");
            assert_eq!(
                (code_w * 4 + scale_u * 2) as u64,
                bytes,
                "stride sum mismatch for {fmt}"
            );
        }
        assert_eq!(KvSideFmt::Hq4.row_bytes(0), None);
        assert_eq!(KvSideFmt::Hq4.row_bytes(96), Some(54));
        assert_eq!(KvSideFmt::Hq4.row_bytes(100), None);
    }

    #[test]
    fn parse_and_from_flags_cover_all_spellings_and_refusals() {
        assert_eq!(KvPair::from_flags(None, None).unwrap(), KvPair::F16);
        assert_eq!(
            KvPair::from_flags(Some("q8_0"), None).unwrap(),
            KvPair {
                k: KvSideFmt::Q8_0,
                v: KvSideFmt::Q8_0
            }
        );
        assert_eq!(
            KvPair::from_flags(None, Some("hq4")).unwrap(),
            KvPair {
                k: KvSideFmt::F16,
                v: KvSideFmt::Hq4
            }
        );
        assert_eq!(
            KvPair::from_flags(Some("q8_0"), Some("q4_0")).unwrap(),
            KvPair {
                k: KvSideFmt::Q8_0,
                v: KvSideFmt::Hq4
            }
        );
        assert_eq!(
            KvPair::from_flags(Some("q4_1"), Some("q3_0")).unwrap(),
            KvPair {
                k: KvSideFmt::Hq4_1,
                v: KvSideFmt::Hq3
            }
        );
        let err = KvPair::from_flags(Some("fp8"), None).unwrap_err();
        assert!(err.contains("--cache-type-k takes"), "{err}");
        assert!(err.contains("hq4"), "{err}");
        let err = KvPair::from_flags(Some("q8_0"), Some("q2_0")).unwrap_err();
        assert!(err.contains("--cache-type-v takes"), "{err}");
    }

    #[test]
    fn fwht_128_is_orthogonal_and_self_inverse() {
        let mut q = [0.0f32; 128];
        let mut k = [0.0f32; 128];
        for i in 0..128 {
            q[i] = ((i as f32 * 0.37).sin()) * if i == 17 { 15.0 } else { 1.0 };
            k[i] = ((i as f32 * 0.73).cos()) * if i == 64 { 20.0 } else { 1.0 };
        }
        let rq = fwht_128_host(&q);
        let rk = fwht_128_host(&k);
        // Involution: R(R(x)) == x.
        let rrq = fwht_128_host(&rq);
        let max_inv_err = q
            .iter()
            .zip(&rrq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_inv_err < 1e-5, "involution error {max_inv_err}");
        // Inner-product invariance: <R(q), R(k)> == <q, k>.
        let dot_orig: f32 = q.iter().zip(&k).map(|(a, b)| a * b).sum();
        let dot_rot: f32 = rq.iter().zip(&rk).map(|(a, b)| a * b).sum();
        assert!(
            (dot_orig - dot_rot).abs() < 1e-4,
            "dot_orig={dot_orig} dot_rot={dot_rot}"
        );
        // Outlier energy spread: max(|R(k)|) drops drastically vs max(|k|).
        let max_k = k.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let max_rk = rk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(max_rk < max_k * 0.25, "max_k={max_k} max_rk={max_rk}");
    }

    #[test]
    fn kv_layout_prices_only_full_layers_at_quantized_width() {
        use crate::arch::place_hybrid::KvLayout;
        use models::{Gqa, Mixer, OutGate, Rope, RopeMode};

        let make_gqa = |window: Option<u32>| {
            Mixer::Gqa(Gqa {
                heads: 32,
                kv_heads: 2,
                head_dim: 128,
                value_dim: 128,
                rope: Rope {
                    mode: if window.is_some() {
                        RopeMode::NormTail
                    } else {
                        RopeMode::None
                    },
                    base: 10_000.0,
                    dims: if window.is_some() { 128 } else { 0 },
                    factors: false,
                    yarn: None,
                },
                window,
                qk_norm: true,
                o_norm: false,
                sinks: false,
                out_gate: OutGate::Proj,
                select: None,
                value_scale: None,
            })
        };
        // Glimmer 1.5 geometry: 39 window(2048) + 13 full layers = 52 layers.
        let mixers: Vec<Mixer> = (0..52)
            .map(|i| make_gqa(if (i + 1) % 4 == 0 { None } else { Some(2048) }))
            .collect();
        let base = KvLayout::of(mixers.iter()).expect("glimmer layout");
        let ctx = 262_144u64;
        // Window layers: 39 * ring_rows(2048) * 2 * 256 * 2 = 39 * 2560 * 1024 = 102_236_160 B.
        let win_bytes = 39u64 * 2560 * 2 * (256 + 256);
        for (kv, full_row) in [
            (KvPair::F16, 2 * (256 + 256)),
            (
                KvPair {
                    k: KvSideFmt::Q8_0,
                    v: KvSideFmt::Q8_0,
                },
                2 * (136 + 136),
            ),
            (
                KvPair {
                    k: KvSideFmt::Q8_0,
                    v: KvSideFmt::Hq4,
                },
                2 * (136 + 72),
            ),
            (
                KvPair {
                    k: KvSideFmt::Hq4_1,
                    v: KvSideFmt::Hq4_1,
                },
                2 * (80 + 80),
            ),
            (
                KvPair {
                    k: KvSideFmt::Hq4,
                    v: KvSideFmt::Hq4,
                },
                2 * (72 + 72),
            ),
            (
                KvPair {
                    k: KvSideFmt::Hq3,
                    v: KvSideFmt::Hq3,
                },
                2 * (56 + 56),
            ),
        ] {
            let layout = base.clone().with_full_kv(kv).expect("quant layout");
            assert_eq!(layout.full_kv(), kv);
            let want = win_bytes + 13 * ctx * full_row;
            assert_eq!(layout.bytes(0..52, ctx), want, "kv={kv}");
            // Even when ctx < window (fixture ctx = 512), window layers stay FP16 while full
            // layers use `kv`.
            let short = 512u64;
            let want_short = 39 * short * 2 * (256 + 256) + 13 * short * full_row;
            assert_eq!(layout.bytes(0..52, short), want_short, "short kv={kv}");
        }
    }
}
