//! Clef's image input as the server's media layer sees it: the placeholder
//! `<|vision_start|><|image_pad|><|vision_end|>` whose `<|image_pad|>` is expanded to one id per
//! merged token (the delimiters are ordinary ids of the placeholder text), and the preprocessing
//! of an image (size plan, bicubic stretch to it, normalize, merge-order patches) as the prepare.
//! Its content parts join by llama-server's rule ([`PartJoin::LlamaServer`]).

use std::borrow::Cow;

use super::TEMPORAL_FRAMES;
use crate::GridPlan;
use crate::media::{MediaModel, PartJoin, Prepared};
use crate::preprocess::{PatchLayout, Patches, patchify};
use crate::resample::resize_bicubic;
use crate::size::SizeRule;
use crate::{Rgb8, VisionError};

/// The placeholder Clef's prompt carries for one image.
pub const IMAGE_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// `<|vision_start|>`, config.json's `vision_start_token_id`: the first id [`IMAGE_PLACEHOLDER`]
/// tokenizes to. The ids of this file belong to the text model's tokenizer, not to the encoder
/// file.
pub const VISION_START_ID: u32 = 248_053;

/// `<|vision_end|>`, config.json's `vision_end_token_id`: the last id [`IMAGE_PLACEHOLDER`]
/// tokenizes to.
pub const VISION_END_ID: u32 = 248_054;

/// `<|image_pad|>`, config.json's `image_token_id`: the id between the two, which
/// [`crate::media::expand_spans`] expands to one copy per merged token ([`Prepared::span_len`]).
pub const IMAGE_TOKEN_ID: u32 = 248_056;

/// An image to the encoder's input, as the HF processor and llama.cpp's mtmd (`qwen3vl_merger`:
/// `image_resize_pad = PAD_NONE`, `image_round_half_even = true`) make it: planned to a multiple of
/// `patch * merge` by the size rule with Python's `round()`, **stretched** to that size by Pillow's
/// bicubic resize (a size already the plan's is a copy), normalized, and cut in merge order with
/// each patch repeated over the temporal frames. No canvas, no pad: the aspect ratio moves by the
/// rounding, as the reference's does. The plan carries the pixel size and the merged-token grid.
pub fn preprocess(image: &Rgb8, rule: &SizeRule) -> Result<Patches, VisionError> {
    let (w_bar, h_bar) = rule.aligned_half_even(image.width, image.height)?;
    let stretched = resize_bicubic(image, w_bar, h_bar)?;
    let (nx, ny) = rule.grid(w_bar, h_bar);
    let plan = GridPlan {
        n_llm_h: ny,
        n_llm_w: nx,
        best_h: h_bar,
        best_w: w_bar,
    };
    let layout = PatchLayout {
        patch: rule.patch(),
        merge: rule.merge(),
        frames: TEMPORAL_FRAMES,
    };
    patchify(&stretched, plan, layout)
}

/// Clef's [`MediaModel`]: the size rule of its encoder file, the rest constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Media {
    rule: SizeRule,
}

impl Media {
    /// The media description of an encoder file whose size rule is `rule`
    /// ([`super::Hparams::size_rule`], after `Hparams::read` refused every value this crate does
    /// not run).
    #[must_use]
    pub fn new(rule: SizeRule) -> Media {
        Media { rule }
    }
}

impl MediaModel for Media {
    fn image_placeholder(&self, _index: usize) -> Cow<'_, str> {
        Cow::Borrowed(IMAGE_PLACEHOLDER)
    }

    fn image_marker(&self) -> &str {
        IMAGE_PLACEHOLDER
    }

    fn image_token(&self) -> Option<u32> {
        Some(IMAGE_TOKEN_ID)
    }

    fn part_join(&self) -> PartJoin {
        PartJoin::LlamaServer
    }

    fn prepare(&self, image: &Rgb8) -> Result<Prepared, VisionError> {
        let patches = preprocess(image, &self.rule)?;
        Ok(Prepared::of_grid(
            patches.plan.n_llm_h * patches.plan.n_llm_w,
            patches,
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use super::{IMAGE_PLACEHOLDER, Media, VISION_END_ID, VISION_START_ID};
    use crate::MropeSeq;
    use crate::Rgb8;
    use crate::media::{MediaModel, PartJoin};
    use crate::preprocess::{Patches, f32_to_bf16, normalize};
    use crate::size::{SizeRule, TokenLimits};

    fn media() -> Media {
        Media::new(SizeRule::new(16, 2, TokenLimits::DEFAULT).expect("rule"))
    }

    #[test]
    fn data_is_clefs() {
        let m = media();
        assert_eq!(m.image_placeholder(0), IMAGE_PLACEHOLDER);
        assert_eq!(
            m.image_placeholder(0),
            "<|vision_start|><|image_pad|><|vision_end|>"
        );
        assert!(matches!(
            m.image_placeholder(5),
            Cow::Borrowed(IMAGE_PLACEHOLDER)
        ));
        assert_eq!(m.image_marker(), IMAGE_PLACEHOLDER);
        assert_eq!(m.image_token(), Some(248_056));
        assert_eq!((VISION_START_ID, VISION_END_ID), (248_053, 248_054));
        assert_eq!(m.part_separator(), "\n");
        assert_eq!(m.part_join(), PartJoin::LlamaServer);
    }

    /// A 448×448 image is its own plan (14×14 merged tokens, 28×28 patches of 1,536 values), and
    /// a single-colour image gives three constant planes, repeated over the two frames.
    #[test]
    fn a_448_image_is_196_tokens() {
        let p = media()
            .prepare(&Rgb8::filled(448, 448, [10, 200, 30]))
            .expect("prepare");
        let patches = p.grid().expect("one grid");
        assert_eq!(p.span_len, 196);
        assert_eq!((patches.plan.best_w, patches.plan.best_h), (448, 448));
        assert_eq!((patches.plan.n_llm_w, patches.plan.n_llm_h), (14, 14));
        assert_eq!((patches.n_vit_h, patches.n_vit_w), (28, 28));
        assert_eq!(patches.patch_len, 1536);
        assert_eq!(patches.bf16.len(), 784 * 1536);
        let patch = &patches.bf16[..1536];
        for (frame, c, v) in [
            (0, 0, 10),
            (0, 1, 200),
            (0, 2, 30),
            (1, 0, 10),
            (1, 1, 200),
            (1, 2, 30),
        ] {
            let plane = &patch[frame * 768 + c * 256..frame * 768 + (c + 1) * 256];
            assert!(
                plane.iter().all(|&x| x == normalize(v)),
                "frame {frame} channel {c}"
            );
        }
    }

    /// 96×64 is planned to 128×96 (12 tokens) and stretched to it: a white image stays white in
    /// every patch, with no black row anywhere (the old canvas put 5 black rows above the image
    /// and 5 below).
    #[test]
    fn a_small_image_is_stretched_not_padded() {
        let p = media()
            .prepare(&Rgb8::filled(96, 64, [255, 255, 255]))
            .expect("prepare");
        let patches = p.grid().expect("one grid");
        assert_eq!(p.span_len, 12);
        assert_eq!((patches.plan.best_w, patches.plan.best_h), (128, 96));
        assert_eq!((patches.n_vit_h, patches.n_vit_w), (6, 8));
        let white = f32_to_bf16(1.0);
        assert!(
            patches.bf16.iter().all(|&v| v == white),
            "a pixel is not white"
        );
    }

    /// The plan lines of the size rule on the sizes the Qwen3-VL seats meet. 640×400 is the frozen
    /// OCR witness: round(400 / 32 = 12.5) is the even 12, so 640×384, 240 tokens, 960 patches
    /// (mtmd 171527522 plans it 20×12 [M: tools/ref/clefvis/images, mtmd_preproc `nx=20 ny=12`];
    /// the padded canvas was 640×416, 260 tokens). 1280×720 is 40 × 22.5 → 22 → 704: 880 tokens,
    /// 3,520 patches [derived].
    #[test]
    fn plan_lines() {
        for (w, h, aligned, grid, tokens, vit) in [
            (640, 400, (640, 384), (20, 12), 240, 960),
            (1280, 720, (1280, 704), (40, 22), 880, 3520),
        ] {
            let p = media()
                .prepare(&Rgb8::filled(w, h, [10, 200, 30]))
                .expect("prepare");
            let patches = p.grid().expect("one grid");
            assert_eq!(
                (patches.plan.best_w, patches.plan.best_h),
                aligned,
                "{w}x{h}"
            );
            assert_eq!(
                (patches.plan.n_llm_w, patches.plan.n_llm_h),
                grid,
                "{w}x{h}"
            );
            assert_eq!(p.span_len, tokens, "{w}x{h} tokens");
            assert_eq!(patches.n_vit_h * patches.n_vit_w, vit, "{w}x{h} patches");
        }
    }

    /// The value of channel `c` at canvas pixel `(x, y)` in frame 0 of a merge-order cut: merge
    /// group `(y / 32, x / 32)` of `n_vit_w / 2` per row, the patch of `(y / 16, x / 16)` inside it
    /// (row-major, 2×2), the pixel `(y % 16, x % 16)` of the channel's plane.
    fn at(p: &Patches, x: usize, y: usize, c: usize) -> u16 {
        let groups_per_row = p.n_vit_w / 2;
        let patch = ((y / 32) * groups_per_row + x / 32) * 4 + ((y / 16) % 2) * 2 + (x / 16) % 2;
        p.bf16[patch * 1536 + c * 256 + (y % 16) * 16 + x % 16]
    }

    /// PIN(2026-12-04): a tie, planned and stretched as the HF processor does, byte for byte.
    /// 144×208 has two ties (144 / 32 = 4.5 and 208 / 32 = 6.5, both to the even side) and is
    /// planned 128×192, not the 160×224 the half-away rounding gave. The pixels
    /// `(x * 7 + y * 13 + c * 50 + x * y / 5) % 256` are resized by Pillow 12.1.1
    /// `Image.resize((128, 192), Image.BICUBIC)`; the expected values are its output at eight
    /// pixels, the four corners among them (the edge taps).
    #[test]
    fn a_tie_is_planned_half_even_and_stretched_to_pillows_bytes() {
        let (w, h) = (144, 208);
        let mut image = Rgb8::filled(w, h, [0, 0, 0]);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    image.data[(y * w + x) * 3 + c] =
                        ((x * 7 + y * 13 + c * 50 + x * y / 5) % 256) as u8;
                }
            }
        }
        let p = media().prepare(&image).expect("prepare");
        let patches = p.grid().expect("one grid");
        assert_eq!((patches.plan.best_w, patches.plan.best_h), (128, 192));
        assert_eq!(p.span_len, 24);
        for ((x, y), rgb) in [
            ((0, 0), [1, 51, 101]),
            ((127, 0), [219, 29, 79]),
            ((0, 191), [133, 190, 209]),
            ((127, 191), [135, 185, 235]),
            ((64, 96), [36, 78, 128]),
            ((31, 17), [101, 151, 201]),
            ((100, 150), [159, 230, 113]),
            ((5, 180), [239, 105, 81]),
        ] {
            for (c, v) in rgb.into_iter().enumerate() {
                assert_eq!(
                    at(patches, x, y, c),
                    normalize(v),
                    "pixel ({x}, {y}) channel {c}"
                );
            }
        }
    }

    /// A one-row strip is stretched down its rows by replication (Pillow's edge taps of a
    /// one-pixel axis), not left on a black canvas: 1000×1 is planned 992×32, every row is the
    /// row of the image resized across, and no row is black. The values are Pillow 12.1.1's
    /// `Image.resize((992, 32), Image.BICUBIC)` of the pixels `(x * 3 + c * 80) % 256`.
    #[test]
    fn a_strip_is_replicated_down_its_rows() {
        let mut image = Rgb8::filled(1000, 1, [0, 0, 0]);
        for x in 0..1000 {
            for c in 0..3 {
                image.data[x * 3 + c] = ((x * 3 + c * 80) % 256) as u8;
            }
        }
        let p = media().prepare(&image).expect("prepare");
        let patches = p.grid().expect("one grid");
        assert_eq!((patches.plan.best_w, patches.plan.best_h), (992, 32));
        assert_eq!(p.span_len, 31);
        for ((x, y), rgb) in [
            ((0, 0), [0, 80, 160]),
            ((0, 31), [0, 80, 160]),
            ((500, 15), [232, 56, 136]),
            ((991, 31), [181, 5, 85]),
        ] {
            for (c, v) in rgb.into_iter().enumerate() {
                assert_eq!(
                    at(patches, x, y, c),
                    normalize(v),
                    "pixel ({x}, {y}) channel {c}"
                );
            }
        }
    }

    /// The grid a span hands the prompt follows the image's width: a landscape image has more
    /// tokens along a line than lines, a portrait one fewer, and the M-RoPE positions of its last
    /// token (`MropeSeq`, which reads the grid as `(nx, ny)`) are `ny - 1` down and `nx - 1`
    /// across. Planned by `Media::prepare`, the one planner both `qwen3vl_merger` seats call, at
    /// Clef's file rule (one token per 32×32 pixels); the expected grids are written out from the
    /// image's own size (`w → round(w / 32)` tokens), not read from the plan.
    #[test]
    fn a_spans_grid_runs_along_the_images_width() {
        for (w, h, across, down) in [
            // 640 / 32 = 20 tokens along a line, 320 / 32 = 10 lines; 204,800 pixels.
            (640, 320, 20, 10),
            (320, 640, 10, 20),
            // round(1000 / 32 = 31.25) = 31, round(700 / 32 = 21.875) = 22; 698,368 pixels.
            (1000, 700, 31, 22),
            (700, 1000, 22, 31),
        ] {
            let p = media()
                .prepare(&Rgb8::filled(w, h, [10, 200, 30]))
                .expect("prepare");
            let patches = p.grid().expect("one grid");
            let (nx, ny) = patches.plan.span_grid();
            assert_eq!((nx, ny), (across, down), "{w}x{h}");
            assert_eq!(nx > ny, w > h, "{w}x{h}: wider than tall");
            let mut seq = MropeSeq::new();
            seq.push(0, nx, ny).expect("push");
            assert_eq!(
                seq.pos(nx * ny - 1),
                (0, down - 1, across - 1),
                "{w}x{h}: the last token's (t, h, w)"
            );
        }
    }
}
