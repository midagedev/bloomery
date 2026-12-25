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

/// Fixed balanced 256-bit Rademacher sign mask (`128` ones, `128` zeros) for head-256 FWHT
/// (`R_256 = D · H_256 · D`, used by Qwen3.5 / Qwen3.6 / Qwen3.8 / Qwen4).
pub const RADEMACHER_SIGN_BITS_256: [u32; 8] = [
    0x96A5_3C69,
    0x5A36_C9A5,
    0xC369_A55A,
    0x39C6_6A93,
    0xA593_6C3A,
    0x6C5A_93C6,
    0x936C_5A96,
    0x59A6_C365,
];

const _: () = {
    let mut ones = 0u32;
    let mut i = 0usize;
    while i < 8 {
        ones += RADEMACHER_SIGN_BITS_256[i].count_ones();
        i += 1;
    }
    assert!(ones == 128);
};

/// Fixed balanced 512-bit Rademacher sign mask (`256` ones, `256` zeros) for 512-dim MLA latent
/// FWHT (`R_512 = D · H_512 · D`, shared by DeepSeek V4.1 and GLM-5.3-Flash).
pub const RADEMACHER_SIGN_BITS_512: [u32; 16] = [
    0x96A5_3C69,
    0x5A36_C9A5,
    0xC369_A55A,
    0x39C6_6A93,
    0xA593_6C3A,
    0x6C5A_93C6,
    0x936C_5A96,
    0x59A6_C365,
    0xC639_5A6C,
    0x3A65_96A3,
    0x65C9_3A59,
    0x9A53_C636,
    0x53CA_695C,
    0xAC35_95A6,
    0x369C_A653,
    0xC963_59CA,
];

const _: () = {
    let mut ones = 0u32;
    let mut i = 0usize;
    while i < 16 {
        ones += RADEMACHER_SIGN_BITS_512[i].count_ones();
        i += 1;
    }
    assert!(ones == 256);
};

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

    /// Packed contiguous row width in `u16` elements (`[codes | scales]`) for MLA latent caches
    /// (`width = 512`: `512` for `f16`, `272` for `q8_0`, `160` for `hq4_1`, `144` for `hq4`,
    /// `112` for `hq3`).
    #[must_use]
    pub const fn packed_row_u16s(self, width: usize) -> Option<usize> {
        let Some(bytes) = self.row_bytes(width as u64) else {
            return None;
        };
        if !bytes.is_multiple_of(2) {
            return None;
        }
        Some((bytes / 2) as usize)
    }

    /// Resolve `--cache-type-k` (`k`) and `--cache-type-v` (`v`) for an MLA architecture where K
    /// and V share a single latent row (`K == V`):
    /// - Neither set => `f16`.
    /// - One set => that format.
    /// - Both set and equal => that format.
    /// - Both set and different => named refusal explaining MLA shares one K=V latent plane.
    pub fn from_mla_flags(k: Option<&str>, v: Option<&str>) -> Result<KvSideFmt, String> {
        let parse_one = |flag: &str, word: &str| -> Result<KvSideFmt, String> {
            KvSideFmt::parse(word)
                .ok_or_else(|| format!("{flag} takes {}, not {word:?}", KvSideFmt::VALID_WORDS))
        };
        match (k, v) {
            (None, None) => Ok(KvSideFmt::F16),
            (Some(kw), None) => parse_one("--cache-type-k", kw),
            (None, Some(vw)) => parse_one("--cache-type-v", vw),
            (Some(kw), Some(vw)) => {
                let kf = parse_one("--cache-type-k", kw)?;
                let vf = parse_one("--cache-type-v", vw)?;
                if kf == vf {
                    Ok(kf)
                } else {
                    Err(format!(
                        "MLA shares one K=V latent cache: --cache-type-k {kf} and --cache-type-v \
                         {vf} must match (pass only --cache-type-k, or the same format for both)"
                    ))
                }
            }
        }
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
    fwht_host_impl::<128, 4>(x, &RADEMACHER_SIGN_BITS, INV_SQRT_128)
}

/// Host reference of the self-inverse randomized Walsh-Hadamard transform `R_256(x) = D · H_256 · D · x`.
#[must_use]
pub fn fwht_256_host(x: &[f32; 256]) -> [f32; 256] {
    const INV_SQRT_256: f32 = 0.062_5;
    fwht_host_impl::<256, 8>(x, &RADEMACHER_SIGN_BITS_256, INV_SQRT_256)
}

/// Host reference of the self-inverse randomized Walsh-Hadamard transform `R_512(x) = D · H_512 · D · x`.
#[must_use]
pub fn fwht_512_host(x: &[f32; 512]) -> [f32; 512] {
    const INV_SQRT_512: f32 = 0.044_194_174;
    fwht_host_impl::<512, 16>(x, &RADEMACHER_SIGN_BITS_512, INV_SQRT_512)
}

/// Host reference of a packed 512-value latent row in `fmt` ([`KvSideFmt::packed_row_u16s`]
/// values): what the device's reader stages, in f32 ahead of its rounding to f16. `None` for a row
/// of another length.
#[must_use]
pub fn unpack_latent_512_host(fmt: KvSideFmt, row: &[u16]) -> Option<[f32; 512]> {
    if fmt.packed_row_u16s(512) != Some(row.len()) {
        return None;
    }
    let half = |at: usize| gguf::quant::half_to_f32(row[at]);
    let nibble = |i: usize| f32::from((row[i / 4] >> (4 * (i % 4))) & 15);
    let mut x = [0.0f32; 512];
    for (i, v) in x.iter_mut().enumerate() {
        let (block, e) = (i / KV_QUANT_BLOCK, i % KV_QUANT_BLOCK);
        *v = match fmt {
            KvSideFmt::F16 => half(i),
            KvSideFmt::Q8_0 => {
                let code = (row[i / 2] >> (8 * (i % 2))) as u8 as i8;
                f32::from(code) * half(256 + block)
            }
            KvSideFmt::Hq4 => (nibble(i) - 7.5) * half(128 + block),
            KvSideFmt::Hq4_1 => {
                let at = 128 + 2 * block;
                nibble(i).mul_add(half(at), half(at + 1))
            }
            KvSideFmt::Hq3 => {
                let low = (row[6 * block + e / 8] >> (2 * (e % 8))) & 3;
                let high = (row[6 * block + 4 + e / 16] >> (e % 16)) & 1;
                (f32::from(low | (high << 2)) - 3.5) * half(96 + block)
            }
        };
    }
    Some(if fmt.is_rotated() {
        fwht_512_host(&x)
    } else {
        x
    })
}

fn fwht_host_impl<const N: usize, const W: usize>(
    x: &[f32; N],
    bits: &[u32; W],
    inv_sqrt: f32,
) -> [f32; N] {
    let mut a = *x;
    for (i, v) in a.iter_mut().enumerate() {
        let bit = (bits[i >> 5] >> (i & 31)) & 1;
        *v = f32::from_bits(v.to_bits() ^ (bit << 31));
    }
    let mut len = 1usize;
    while len < N {
        let step = len * 2;
        let mut base = 0usize;
        while base < N {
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
        *v *= inv_sqrt;
        let bit = (bits[i >> 5] >> (i & 31)) & 1;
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

    /// A row of one code everywhere unpacks to that code's value at its block's step, and a row of
    /// another format's length to nothing. The rotated formats read back through the transform,
    /// which is its own inverse.
    #[test]
    fn a_packed_latent_row_unpacks_by_its_own_layout() {
        // Steps of 0.5 and, for hq4_1, a floor of -1.
        let (step, floor) = (0x3800u16, 0xbc00u16);
        let row = |code: &[u16], codes: usize, scale: &[u16]| -> Vec<u16> {
            let codes = code.iter().copied().cycle().take(codes);
            codes.chain((0..16).flat_map(|_| scale.to_vec())).collect()
        };
        for (fmt, packed, want) in [
            (KvSideFmt::Q8_0, row(&[0xfd03], 256, &[step]), [1.5, -1.5]),
            (KvSideFmt::Hq4, row(&[0x9696], 128, &[step]), [-0.75, 0.75]),
            (
                KvSideFmt::Hq4_1,
                row(&[0x3131], 128, &[step, floor]),
                [-0.5, 0.5],
            ),
            // The codes 1 and 6: low bits 1 and 2, high bits 0 and 1.
            (
                KvSideFmt::Hq3,
                row(
                    &[0x9999, 0x9999, 0x9999, 0x9999, 0xaaaa, 0xaaaa],
                    96,
                    &[step],
                ),
                [-1.25, 1.25],
            ),
        ] {
            let got = unpack_latent_512_host(fmt, &packed).expect("a whole row");
            let got = if fmt.is_rotated() {
                fwht_512_host(&got)
            } else {
                got
            };
            for (i, v) in got.iter().enumerate() {
                assert!((v - want[i % 2]).abs() < 1e-5, "{fmt} value {i}: {v}");
            }
            assert_eq!(unpack_latent_512_host(fmt, &packed[1..]), None, "{fmt}");
        }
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
    fn fwht_256_and_512_are_orthogonal_self_inverse_and_pack_sizes_agree() {
        let mut x256 = [0.0f32; 256];
        let mut y256 = [0.0f32; 256];
        for i in 0..256 {
            x256[i] = (i as f32 * 0.29).sin() * if i == 41 { 18.0 } else { 1.0 };
            y256[i] = (i as f32 * 0.61).cos() * if i == 199 { 14.0 } else { 1.0 };
        }
        let rx256 = fwht_256_host(&x256);
        let ry256 = fwht_256_host(&y256);
        let rrx256 = fwht_256_host(&rx256);
        let inv256 = x256
            .iter()
            .zip(&rrx256)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(inv256 < 1e-5, "fwht_256 involution error {inv256}");
        let dot256: f32 = x256.iter().zip(&y256).map(|(a, b)| a * b).sum();
        let rdot256: f32 = rx256.iter().zip(&ry256).map(|(a, b)| a * b).sum();
        assert!((dot256 - rdot256).abs() < 1e-4, "{dot256} vs {rdot256}");

        let mut x512 = [0.0f32; 512];
        let mut y512 = [0.0f32; 512];
        for i in 0..512 {
            x512[i] = (i as f32 * 0.17).sin() * if i == 113 { 25.0 } else { 1.0 };
            y512[i] = (i as f32 * 0.43).cos() * if i == 407 { 22.0 } else { 1.0 };
        }
        let rx512 = fwht_512_host(&x512);
        let ry512 = fwht_512_host(&y512);
        let rrx512 = fwht_512_host(&rx512);
        let inv512 = x512
            .iter()
            .zip(&rrx512)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(inv512 < 1e-5, "fwht_512 involution error {inv512}");
        let dot512: f32 = x512.iter().zip(&y512).map(|(a, b)| a * b).sum();
        let rdot512: f32 = rx512.iter().zip(&ry512).map(|(a, b)| a * b).sum();
        assert!((dot512 - rdot512).abs() < 1e-3, "{dot512} vs {rdot512}");

        // Packed row u16 widths for MLA LATENT = 512.
        for (fmt, u16s) in [
            (KvSideFmt::F16, 512),
            (KvSideFmt::Q8_0, 272),
            (KvSideFmt::Hq4_1, 160),
            (KvSideFmt::Hq4, 144),
            (KvSideFmt::Hq3, 112),
        ] {
            assert_eq!(fmt.packed_row_u16s(512), Some(u16s), "{fmt}");
            assert_eq!(fmt.row_bytes(512), Some((u16s * 2) as u64), "{fmt}");
        }
        assert_eq!(
            KvSideFmt::from_mla_flags(None, None).unwrap(),
            KvSideFmt::F16
        );
        assert_eq!(
            KvSideFmt::from_mla_flags(Some("hq4"), None).unwrap(),
            KvSideFmt::Hq4
        );
        assert_eq!(
            KvSideFmt::from_mla_flags(Some("q4_0"), Some("hq4")).unwrap(),
            KvSideFmt::Hq4
        );
        let err = KvSideFmt::from_mla_flags(Some("q8_0"), Some("hq4")).unwrap_err();
        assert!(err.contains("MLA shares one K=V latent cache"), "{err}");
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
