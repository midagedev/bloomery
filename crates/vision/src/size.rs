//! The pixel size an image is brought to before it is cut into patches: llama.cpp's mtmd rule
//! shared by dynamic-size projectors (`img_tool::calc_size_preserved_ratio`), ported
//! operation for operation.
//!
//! Each side is rounded to a multiple of `align = patch * merge`; a size over the pixel limit is
//! scaled down by `beta = sqrt(h * w / max)` and floored to the multiple, a size under the other
//! limit is scaled up by `beta = sqrt(min / (h * w))` and ceiled. The arithmetic is f32 where the
//! C++ is (a `float` cast of an `int` is `as f32`, `std::round` rounds half away from zero, which
//! is `f32::round`), and the integers are widened to i64: llama.cpp's 32-bit pixel product is
//! undefined past its range, and this one is exact. The limits are in tokens, one token being
//! `align²` pixels.
//!
//! A projector whose HF processor rounds with Python's `round()` (mtmd's `image_round_half_even`:
//! the Qwen-VL family) takes [`SizeRule::aligned_half_even`]: the same plan, the first rounding of
//! `side / align` going to the even integer on a tie (`std::nearbyint` of the same `float`).

use crate::VisionError;

/// The default `--image-min-tokens` of mtmd for this projector.
const MIN_TOKENS: usize = 8;
/// The default `--image-max-tokens`.
const MAX_TOKENS: usize = 4096;
/// The largest side mtmd resizes to: it refuses a resize target past it (an image already at its
/// planned size is copied there). A plan past it is refused here for every image.
const MAX_SIDE: i64 = 65_536;

/// The bounds on how many tokens an image takes: at least `min`, at most `max`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenLimits {
    min: usize,
    max: usize,
}

impl TokenLimits {
    /// 8 and 4,096, mtmd's defaults for this projector.
    pub const DEFAULT: TokenLimits = TokenLimits {
        min: MIN_TOKENS,
        max: MAX_TOKENS,
    };

    /// `min` and `max` tokens; each at least 1 and `min` at most `max`.
    pub fn new(min: usize, max: usize) -> Result<TokenLimits, VisionError> {
        if min == 0 || max == 0 || min > max {
            return Err(VisionError::Limits {
                detail: format!("min {min} and max {max} tokens; need 1 <= min <= max"),
            });
        }
        Ok(TokenLimits { min, max })
    }

    /// The fewest tokens an image takes.
    #[must_use]
    pub fn min(self) -> usize {
        self.min
    }

    /// The most tokens an image takes.
    #[must_use]
    pub const fn max(self) -> usize {
        self.max
    }
}

/// The parameters of the size rule: the patch and merge sides and the token limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SizeRule {
    patch: usize,
    merge: usize,
    limits: TokenLimits,
}

impl SizeRule {
    /// The rule for `patch`-pixel patches merged `merge`×`merge`, with every pixel count the
    /// limits make fitting llama.cpp's 32-bit counts.
    pub fn new(patch: usize, merge: usize, limits: TokenLimits) -> Result<SizeRule, VisionError> {
        let limit_err = |detail: String| VisionError::Limits { detail };
        if patch == 0 || merge == 0 {
            return Err(limit_err(format!(
                "patch {patch} and merge {merge}; each must be at least 1"
            )));
        }
        let Some(align) = patch.checked_mul(merge).map(|a| a as u64) else {
            return Err(limit_err(format!(
                "patch {patch} times merge {merge} overflows"
            )));
        };
        let pixels = u64::try_from(limits.max)
            .ok()
            .and_then(|t| t.checked_mul(align * align));
        if pixels.is_none_or(|p| p > i32::MAX as u64) {
            return Err(limit_err(format!(
                "{} tokens of {align}x{align} pixels do not fit a 32-bit pixel count",
                limits.max
            )));
        }
        Ok(SizeRule {
            patch,
            merge,
            limits,
        })
    }

    /// Pixels per patch side.
    #[must_use]
    pub fn patch(&self) -> usize {
        self.patch
    }

    /// Patches per merge group side.
    #[must_use]
    pub fn merge(&self) -> usize {
        self.merge
    }

    pub(crate) fn max_tokens(&self) -> usize {
        self.limits.max()
    }

    /// Pixels a token covers on a side: `patch * merge`.
    #[must_use]
    pub fn align(&self) -> usize {
        self.patch * self.merge
    }

    /// The pixel size `(w̄, h̄)` an image of `width`×`height` is brought to: multiples of
    /// [`SizeRule::align`], at least one, in the token limits up to the rule's one rounding pass.
    /// The first rounding is `std::round` (ties away from zero), mtmd's default.
    pub fn aligned(&self, width: usize, height: usize) -> Result<(usize, usize), VisionError> {
        self.plan(width, height, false)
    }

    /// [`SizeRule::aligned`] for a projector whose reference is Python's `round()`
    /// (`image_round_half_even` in mtmd): a side that is exactly half way between two multiples
    /// of the alignment goes to the even one (144 / 32 = 4.5 → 4), where `aligned` takes 5. Every
    /// other step of the plan is `aligned`'s.
    pub fn aligned_half_even(
        &self,
        width: usize,
        height: usize,
    ) -> Result<(usize, usize), VisionError> {
        self.plan(width, height, true)
    }

    /// The plan of [`SizeRule::aligned`] and [`SizeRule::aligned_half_even`]: `half_even` picks
    /// how the first rounding treats a tie.
    fn plan(
        &self,
        width: usize,
        height: usize,
        half_even: bool,
    ) -> Result<(usize, usize), VisionError> {
        let size_err = |detail: String| VisionError::Size {
            width,
            height,
            detail,
        };
        if width == 0 || height == 0 {
            return Err(size_err(
                "an image with no pixels has no size to plan".into(),
            ));
        }
        let (Ok(w), Ok(h)) = (i32::try_from(width), i32::try_from(height)) else {
            return Err(size_err(
                "a side past what llama.cpp's 32-bit sizes hold".into(),
            ));
        };
        let (w, h) = (i64::from(w), i64::from(h));
        let align = self.align() as i64;
        let f = align as f32;
        let min_pixels = (self.limits.min as i64) * align * align;
        let max_pixels = (self.limits.max as i64) * align * align;
        let round_by = |x: f32| {
            let q = x / f;
            (if half_even {
                q.round_ties_even()
            } else {
                q.round()
            }) as i64
                * align
        };
        let ceil_by = |x: f32| (x / f).ceil() as i64 * align;
        let floor_by = |x: f32| (x / f).floor() as i64 * align;

        let mut w_bar = align.max(round_by(w as f32));
        let mut h_bar = align.max(round_by(h as f32));
        if h_bar * w_bar > max_pixels {
            let beta = ((h as f32 * w as f32) / max_pixels as f32).sqrt();
            h_bar = align.max(floor_by(h as f32 / beta));
            w_bar = align.max(floor_by(w as f32 / beta));
        } else if h_bar * w_bar < min_pixels {
            let beta = (min_pixels as f32 / (h as f32 * w as f32)).sqrt();
            h_bar = ceil_by(h as f32 * beta);
            w_bar = ceil_by(w as f32 * beta);
        }
        if w_bar > MAX_SIDE || h_bar > MAX_SIDE {
            return Err(size_err(format!(
                "the planned size {w_bar}x{h_bar} has a side past {MAX_SIDE}, where mtmd refuses \
                 to resize"
            )));
        }
        // Both are at least `align`, and at most MAX_SIDE.
        Ok((w_bar as usize, h_bar as usize))
    }

    /// The pixel size `(w̄, h̄)` of a projector that pads an image and never resizes it
    /// (`mtmd_image_preprocessor_inkling2v`): each side is raised to the next multiple of
    /// [`SizeRule::align`] (`MTMD_ALIGN`, at least one), the added pixels being the projector's own
    /// fill. An image whose padded size takes more than `max` tokens is refused by name, the one
    /// case where mtmd resizes; so is one under `min` tokens, which mtmd encodes as it is (the
    /// limits' `min` of such a projector is 1, and no image is under it).
    pub fn padded(&self, width: usize, height: usize) -> Result<(usize, usize), VisionError> {
        let size_err = |detail: String| VisionError::Size {
            width,
            height,
            detail,
        };
        if width == 0 || height == 0 {
            return Err(size_err(
                "an image with no pixels has no size to plan".into(),
            ));
        }
        let align = self.align();
        let side = |n: usize| n.div_ceil(align).checked_mul(align);
        let (Some(w_bar), Some(h_bar)) = (side(width), side(height)) else {
            return Err(size_err(format!(
                "a side that does not fit a multiple of {align} pixels"
            )));
        };
        let tokens = (w_bar / align) as u128 * (h_bar / align) as u128;
        let (min, max) = (self.limits.min as u128, self.limits.max as u128);
        if tokens > max {
            return Err(size_err(format!(
                "padded to {w_bar}x{h_bar} it takes {tokens} tokens of {align}x{align} pixels, \
                 over the limit of {max}; this projector pads an image and does not resize it"
            )));
        }
        if tokens < min {
            return Err(size_err(format!(
                "padded to {w_bar}x{h_bar} it takes {tokens} tokens of {align}x{align} pixels, \
                 under the limit of {min}; this projector pads an image and does not resize it"
            )));
        }
        Ok((w_bar, h_bar))
    }

    /// The merged-token grid `(nx, ny)` of an image planned at `w_bar`×`h_bar` pixels: one token
    /// per `align`×`align` block.
    #[must_use]
    pub fn grid(&self, w_bar: usize, h_bar: usize) -> (usize, usize) {
        (w_bar / self.align(), h_bar / self.align())
    }
}

#[cfg(test)]
mod tests {
    use super::{SizeRule, TokenLimits};
    use crate::VisionError;

    fn rule() -> SizeRule {
        SizeRule::new(16, 2, TokenLimits::DEFAULT).expect("rule")
    }

    /// The size plan on the worked examples, each computed by hand from the formula with
    /// `align = 32`, `min = 8 · 1024 = 8,192` and `max = 4096 · 1024 = 4,194,304` pixels
    /// (`(w, h) → (w̄, h̄)`, then the tokens `nx · ny`).
    #[test]
    fn worked_examples() {
        let r = rule();
        for ((w, h), want, tokens) in [
            // round(448/32) = 14 on both sides → 448x448 = 200,704, inside both limits.
            ((448, 448), (448, 448), 196),
            // round(96/32) = 3, round(64/32) = 2 → 96x64 = 6,144 < 8,192: β = sqrt(8192/6144) =
            // 1.1547; w̄ = ceil(96 · β / 32 = 3.46) = 4 → 128, h̄ = ceil(64 · β / 32 = 2.31) = 3 → 96.
            ((96, 64), (128, 96), 12),
            // round(1000/32 = 31.25) = 31 → 992, round(700/32 = 21.875) = 22 → 704; 698,368 is inside.
            ((1000, 700), (992, 704), 682),
            // round(777/32 = 24.28) = 24 → 768, round(513/32 = 16.03) = 16 → 512; 393,216 is inside.
            ((777, 513), (768, 512), 384),
            // round(2600/32 = 81.25) = 81 → 2592, round(1800/32 = 56.25) = 56 → 1792; 4,644,864 >
            // 4,194,304: β = sqrt(1800 · 2600 / 4,194,304) = 1.0563; w̄ = floor(2600 / β / 32 =
            // 76.92) = 76 → 2432, h̄ = floor(1800 / β / 32 = 53.25) = 53 → 1696.
            ((2600, 1800), (2432, 1696), 4028),
            // round(144/32 = 4.5) = 5, half away from zero (to even it would be 4) → 160x160 =
            // 25,600, inside.
            ((144, 144), (160, 160), 25),
            // round(1000/32) = 31 → 992; round(1/32 = 0.03) = 0, at least 32 → 32; 31,744 is inside.
            ((1000, 1), (992, 32), 31),
            // round(1/32) = 0, at least 32 → 32; round(8000/32) = 250 → 8000; 256,000 is inside.
            ((1, 8000), (32, 8000), 250),
            // round(2/32) = 0 and round(1/32) = 0, both at least 32 → 32x32 = 1,024 < 8,192:
            // β = sqrt(8192 / 2) = 64; w̄ = ceil(2 · 64 / 32 = 4) = 4 → 128, h̄ = ceil(1 · 64 / 32 = 2)
            // = 2 → 64.
            ((2, 1), (128, 64), 8),
            // round(700/32 = 21.875) = 22 → 704, round(1000/32 = 31.25) = 31 → 992; 698,368 is inside.
            ((700, 1000), (704, 992), 682),
        ] {
            let got = r.aligned(w, h).expect("plan");
            assert_eq!(got, want, "{w}x{h}");
            let (nx, ny) = r.grid(got.0, got.1);
            assert_eq!(nx * ny, tokens, "{w}x{h} tokens");
        }
    }

    /// PIN(2026-12-04): the ties-to-even plan of the Qwen-VL family. mtmd 171527522 sets
    /// `image_round_half_even = true` for `qwen3vl_merger` ("smart_resize uses Python round()",
    /// `mtmd-model.cpp:658-665`, the same lines at 59b7165) and rounds the `float` quotient with
    /// `std::nearbyint`; the HF processor's `round(h / factor)` is the same. Each row is computed by
    /// hand with `align = 32`, min 8,192 and max 4,194,304 pixels: a side that is an odd multiple of
    /// 16 is a tie, and it goes to the even multiple of 32 (`aligned`, ties away, takes the next
    /// one up where the even one is below).
    #[test]
    fn half_even_examples() {
        let r = rule();
        for ((w, h), want, tokens) in [
            // 144 / 32 = 4.5 → 4 → 128 on both sides (`aligned`: 5 → 160); 16,384 is inside.
            ((144, 144), (128, 128), 16),
            // 208 / 32 = 6.5 → 6 → 192 (`aligned`: 7 → 224); 144 / 32 = 4.5 → 4 → 128; 24,576 is
            // inside.
            ((208, 144), (192, 128), 24),
            // 112 / 32 = 3.5 → 4 → 128 and 240 / 32 = 7.5 → 8 → 256: the even neighbour is the
            // upper one, the plan is `aligned`'s; 32,768 is inside.
            ((112, 240), (128, 256), 32),
            // Not a tie: 1000 / 32 = 31.25 → 31 and 700 / 32 = 21.875 → 22, as `aligned`.
            ((1000, 700), (992, 704), 682),
            // A tie that reaches the minimum branch: 144 / 32 = 4.5 → 4 → 128 and 1 / 32 → 0, at
            // least 32 → 32; 128x32 = 4,096 < 8,192, β = sqrt(8192 / 144) = 7.5425, w̄ = ceil(144 ·
            // β / 32 = 33.94) = 34 → 1088, h̄ = ceil(β / 32 = 0.24) = 1 → 32 (`aligned` reads 160x32
            // = 5,120, also under the minimum, and plans the same).
            ((144, 1), (1088, 32), 34),
        ] {
            let got = r.aligned_half_even(w, h).expect("plan");
            assert_eq!(got, want, "{w}x{h}");
            let (nx, ny) = r.grid(got.0, got.1);
            assert_eq!(nx * ny, tokens, "{w}x{h} tokens");
        }
    }

    /// The two roundings part only where a side is exactly half way between two multiples of the
    /// alignment (`side % 32 == 16`): the first-pass sizes, and so the limit branch that reads
    /// them, are equal everywhere else.
    #[test]
    fn half_even_parts_from_away_only_on_a_tie() {
        let r = rule();
        let mut parted = 0;
        for w in (1..=3000).step_by(7) {
            for h in (1..=3000).step_by(11) {
                let (away, even) = (r.aligned(w, h), r.aligned_half_even(w, h));
                if w % 32 != 16 && h % 32 != 16 {
                    assert_eq!(away.expect("away"), even.expect("even"), "{w}x{h}");
                } else if away.expect("away") != even.expect("even") {
                    parted += 1;
                }
            }
        }
        assert!(parted > 0, "no tie parted the roundings");
    }

    /// 3377×2494 is where the arithmetic's width decides: w̄ = round(105.53) = 106 → 3392, h̄ =
    /// round(77.94) = 78 → 2496; 8,466,432 > 4,194,304, β = sqrt(2494 · 3377 / 4,194,304) =
    /// 1.4171, and 2494 / β / 32 is 55 to within one part in a million. In f32 the quotient rounds
    /// to 55.0 and h̄ = 55 · 32 = 1760; in f64 it is 54.99999 and h̄ would be 1728. w̄ =
    /// floor(3377 / β / 32 = 74.47) = 74 → 2368 either way.
    #[test]
    fn f32_arithmetic_decides_a_borderline() {
        assert_eq!(rule().aligned(3377, 2494).expect("plan"), (2368, 1760));
    }

    /// The limits are parameters: 448×448 under at least 1,024 tokens (min = 1,048,576 pixels) is
    /// β = sqrt(1,048,576 / 200,704) = 16/7 = 2.2857 and 448 · β / 32 = 32 → 1024x1024; under at
    /// most 100 tokens (max = 102,400) it is β = sqrt(200,704 / 102,400) = 1.4 and 448 / 1.4 / 32
    /// = 10 → 320x320.
    #[test]
    fn limits_move_the_plan() {
        let rule = |min, max| {
            SizeRule::new(16, 2, TokenLimits::new(min, max).expect("limits")).expect("rule")
        };
        assert_eq!(
            rule(1024, 4096).aligned(448, 448).expect("plan"),
            (1024, 1024)
        );
        assert_eq!(rule(8, 100).aligned(448, 448).expect("plan"), (320, 320));
    }

    /// Inkling's rule: 20-pixel patches merged 2×2 (a 40-pixel token), 1 to 4,096 tokens.
    fn pad_rule(min: usize, max: usize) -> SizeRule {
        SizeRule::new(20, 2, TokenLimits::new(min, max).expect("limits")).expect("rule")
    }

    /// A padding plan raises each side to the next multiple of 40 and never rounds down: the five
    /// images of the R0 set (`tools/ref/clefvis/images-inkling2.tsv`) plan to the `best_w`×`best_h`
    /// of the oracle's `# image` lines, where `aligned` would round 641×401 to 640×400.
    #[test]
    fn padded_plans_are_the_oracles_inkling2v() {
        let r = pad_rule(1, 4096);
        for ((w, h), want, tokens) in [
            ((640, 400), (640, 400), 160),
            ((641, 401), (680, 440), 187),
            ((320, 200), (320, 200), 40),
            ((1280, 720), (1280, 720), 576),
            ((70, 1500), (80, 1520), 76),
            ((1, 1), (40, 40), 1),
            ((2560, 2560), (2560, 2560), 4096),
        ] {
            let got = r.padded(w, h).expect("plan");
            assert_eq!(got, want, "{w}x{h}");
            let (nx, ny) = r.grid(got.0, got.1);
            assert_eq!(nx * ny, tokens, "{w}x{h} tokens");
        }
        assert_eq!(r.aligned(641, 401).expect("plan"), (640, 400));
    }

    /// An image over the token limit, one under it, and one with no pixels are each refused by
    /// name, the limit and the padded size stated; a padded image at the limit is not.
    #[test]
    fn padded_refusals_name_the_limit() {
        let r = pad_rule(1, 4096);
        let e = r.padded(2561, 2560).expect_err("over").to_string();
        assert_eq!(
            e,
            "image size 2561x2560: padded to 2600x2560 it takes 4160 tokens of 40x40 pixels, \
             over the limit of 4096; this projector pads an image and does not resize it"
        );
        assert!(r.padded(163_840, 40).is_ok());
        assert!(r.padded(163_841, 40).is_err());
        let e = pad_rule(4, 4096)
            .padded(10, 10)
            .expect_err("under")
            .to_string();
        assert!(
            e.contains("1 tokens") && e.contains("under the limit of 4"),
            "{e}"
        );
        for (w, h) in [(0, 5), (5, 0)] {
            assert!(
                matches!(r.padded(w, h), Err(VisionError::Size { .. })),
                "{w}x{h}"
            );
        }
        assert!(matches!(
            r.padded(usize::MAX, 1),
            Err(VisionError::Size { .. })
        ));
    }

    /// Every plan is a positive multiple of the alignment, over a sweep of sizes.
    #[test]
    fn plans_are_multiples_of_the_alignment() {
        let r = rule();
        for w in (1..=5000).step_by(97) {
            for h in (1..=5000).step_by(89) {
                let (pw, ph) = r.aligned(w, h).expect("plan");
                assert!(
                    pw >= 32 && ph >= 32 && pw % 32 == 0 && ph % 32 == 0,
                    "{w}x{h}"
                );
            }
        }
    }

    /// An image with no pixels, a side past 32 bits, a plan past mtmd's resize limit, a limit
    /// pair out of order and a rule with a zero side are each refused by name.
    #[test]
    fn refusals() {
        let r = rule();
        for (w, h) in [(0, 5), (5, 0), (1usize << 31, 8)] {
            assert!(
                matches!(r.aligned(w, h), Err(VisionError::Size { .. })),
                "{w}x{h}"
            );
        }
        // 70,000 / 32 = 2187.5 rounds to 2188 → 70,016 > 65,536.
        let e = r
            .aligned(70_000, 1)
            .expect_err("past the resize limit")
            .to_string();
        assert!(
            e.starts_with("image size 70000x1: the planned size 70016x32 has a side past 65536"),
            "{e}"
        );
        for (min, max) in [(0, 4096), (8, 0), (100, 50)] {
            assert!(
                matches!(TokenLimits::new(min, max), Err(VisionError::Limits { .. })),
                "{min}, {max}"
            );
        }
        let big = TokenLimits::new(8, 3_000_000).expect("limits");
        let e = SizeRule::new(16, 2, big)
            .expect_err("pixel count")
            .to_string();
        assert!(
            e.starts_with("image size limits: 3000000 tokens of 32x32 pixels do not fit"),
            "{e}"
        );
        assert!(SizeRule::new(0, 2, TokenLimits::DEFAULT).is_err());
        assert!(SizeRule::new(16, 0, TokenLimits::DEFAULT).is_err());
        assert!(SizeRule::new(usize::MAX, 2, TokenLimits::DEFAULT).is_err());
    }
}
