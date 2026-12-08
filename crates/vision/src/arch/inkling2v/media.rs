//! Inkling 2 Mini's image input as the server's media layer sees it: the placeholder
//! `<|content_image|><|unused_200054|>` the chat template writes for an image part, whose pad id
//! is expanded to one id per merged token the tower hands the text model ([`super::rows_of`]) —
//! no delimiter or newline row inside the span: mtmd's `img_beg` is the template's own
//! `<|content_image|>` ahead of it and the template's `<|end_message|>` follows it — and the
//! preprocessing of an image as the prepare. Its content parts are one block each
//! ([`PartJoin::Blocks`]).
//!
//! The preprocessing is `mtmd_image_preprocessor_inkling2v` (llama.cpp 59b716523), which is also
//! the reference's rule where the two meet: no resize; the 8-bit RGB image, its alpha dropped
//! (stb's decode, [`crate::Rgb8`]'s), set in the top-left of a canvas padded to a multiple of 40
//! pixels with −1 on the 8-bit scale ([`PAD_VALUE`]); every value `(v − mean·255) / (std·255)` in
//! f32 with the file's statistics, which is `(v − 127.5) / 127.5` ([`canvas`]); the canvas cut
//! into 20-pixel patches in merge order, a patch's values in channel, row, column order, rounded
//! to bf16 to nearest, ties to even ([`preprocess`]).
//!
//! The ids belong to the text model's tokenizer, not to the encoder file.

use std::borrow::Cow;

use super::rows_of;
use crate::media::{MediaModel, PartJoin, Prepared};
use crate::preprocess::{ChannelStats, GridPlan, PatchLayout, Patches, f32_to_bf16};
use crate::size::SizeRule;
use crate::{Rgb8, VisionError};

/// `<|unused_200054|>`: the token the template writes for an image part, which the prompt's
/// expansion makes one copy of a merged token.
pub const IMAGE_PAD: &str = "<|unused_200054|>";

/// The id of [`IMAGE_PAD`]: the id [`crate::media::expand_spans`] expands to one copy per row of
/// the image ([`Prepared::span_len`]).
pub const IMAGE_PAD_ID: u32 = 200_054;

/// `<|content_image|>`: the token before the pads (mtmd's `img_beg`, the template's own text).
pub const CONTENT_IMAGE: &str = "<|content_image|>";

/// The id of [`CONTENT_IMAGE`], as the oracle's chat ids hold it (R0's `ref_inkling2_vis_chatids`).
pub const CONTENT_IMAGE_ID: u32 = 200_005;

/// `<|end_message|>`: the token the template writes after an image's pads, which closes the
/// image's block (the oracle's chat ids hold it right after the span).
pub const END_MESSAGE: &str = "<|end_message|>";

/// The id of [`END_MESSAGE`], as the oracle's chat ids hold it (R0's `ref_inkling2_vis_chatids_i1`,
/// index 174, after the 160 pads at 14..174).
pub const END_MESSAGE_ID: u32 = 200_010;

/// What the template writes for one image part, after the block's header: the two tokens, whose
/// second the prompt's expansion repeats.
pub const IMAGE_PLACEHOLDER: &str = "<|content_image|><|unused_200054|>";

/// The value of a padded pixel on the 8-bit scale, ahead of the normalization (mtmd fills the
/// canvas with `-1.0f`): the padded value is `(−1 − 127.5) / 127.5`, −1.0078.
pub const PAD_VALUE: f32 = -1.0;

/// One value of `channel` as the oracle normalizes it: `(v − mean·255) / (std·255)`, each
/// operation rounded to f32 (`mtmd_image_f32::normalize` with the file's mean and std scaled to
/// the 8-bit range). `v` is a byte, or [`PAD_VALUE`].
fn value(v: f32, stats: &ChannelStats, channel: usize) -> f32 {
    (v - stats.mean[channel] * 255.0) / (stats.std[channel] * 255.0)
}

/// The padded canvas of an image as the oracle holds it (`inp_raw`): the image planned by
/// [`SizeRule::padded`], every value normalized, laid out by channel, then pixel row, then pixel
/// column — `3·h̄·w̄` f32 values — with the padded size `(w̄, h̄)`.
pub fn canvas(
    image: &Rgb8,
    rule: &SizeRule,
    stats: &ChannelStats,
) -> Result<(Vec<f32>, usize, usize), VisionError> {
    image.check()?;
    let (w_bar, h_bar) = rule.padded(image.width, image.height)?;
    let pad: [f32; 3] = std::array::from_fn(|c| value(PAD_VALUE, stats, c));
    let mut out = Vec::with_capacity(3 * w_bar * h_bar);
    for (c, &pad_c) in pad.iter().enumerate() {
        for y in 0..h_bar {
            for x in 0..w_bar {
                out.push(if y < image.height && x < image.width {
                    value(
                        f32::from(image.data[(y * image.width + x) * 3 + c]),
                        stats,
                        c,
                    )
                } else {
                    pad_c
                });
            }
        }
    }
    Ok((out, w_bar, h_bar))
}

/// An image to the encoder's input: planned to a multiple of `patch * merge` by the size rule's
/// padding (no resize), normalized with `stats` exactly as [`canvas`] does and rounded to bf16,
/// and cut in merge order one frame a patch. The plan carries the padded pixel size and the
/// merged-token grid; the padded pixels are the bf16 of the padded value.
pub fn preprocess(
    image: &Rgb8,
    rule: &SizeRule,
    stats: &ChannelStats,
) -> Result<Patches, VisionError> {
    image.check()?;
    let (w_bar, h_bar) = rule.padded(image.width, image.height)?;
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
        frames: 1,
    };
    let (s, m) = (layout.patch, layout.merge);
    let tables: [Vec<u16>; 3] = std::array::from_fn(|c| {
        (0..=255u8)
            .map(|v| f32_to_bf16(value(f32::from(v), stats, c)))
            .collect()
    });
    let pad: [u16; 3] = std::array::from_fn(|c| f32_to_bf16(value(PAD_VALUE, stats, c)));
    let (n_vit_h, n_vit_w) = (h_bar / s, w_bar / s);
    let mut bf16 = Vec::with_capacity(n_vit_h * n_vit_w * layout.patch_len());
    for gy in 0..n_vit_h / m {
        for gx in 0..n_vit_w / m {
            for dy in 0..m {
                for dx in 0..m {
                    let (ph, pw) = (gy * m + dy, gx * m + dx);
                    // the patch's pixels that are the image's: the rest of its row is padding
                    let real = image.width.saturating_sub(pw * s).min(s);
                    for c in 0..3 {
                        for py in 0..s {
                            let y = ph * s + py;
                            if y >= image.height {
                                bf16.extend(std::iter::repeat_n(pad[c], s));
                                continue;
                            }
                            let row = (y * image.width + pw * s) * 3;
                            bf16.extend(
                                (0..real)
                                    .map(|px| tables[c][usize::from(image.data[row + px * 3 + c])]),
                            );
                            bf16.extend(std::iter::repeat_n(pad[c], s - real));
                        }
                    }
                }
            }
        }
    }
    Ok(Patches {
        plan,
        n_vit_h,
        n_vit_w,
        patch_len: layout.patch_len(),
        bf16,
    })
}

/// Inkling 2 Mini's [`MediaModel`]: the size rule and the channel statistics of its encoder file,
/// the rest constants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Media {
    rule: SizeRule,
    stats: ChannelStats,
}

impl Media {
    /// The media description of an encoder file whose size rule is `rule` and whose pixels are
    /// normalized with `stats` ([`super::Hparams::size_rule`] and [`super::Hparams::stats`],
    /// after `Hparams::read` refused every value this crate does not run).
    #[must_use]
    pub fn new(rule: SizeRule, stats: ChannelStats) -> Media {
        Media { rule, stats }
    }
}

impl MediaModel for Media {
    fn image_placeholder(&self, _index: usize) -> Cow<'_, str> {
        Cow::Borrowed(IMAGE_PLACEHOLDER)
    }

    /// The pad token alone: a message's own text may carry neither it nor the whole placeholder,
    /// for a pad with no image behind it would pair with none.
    fn image_marker(&self) -> &str {
        IMAGE_PAD
    }

    fn image_token(&self) -> Option<u32> {
        Some(IMAGE_PAD_ID)
    }

    fn part_join(&self) -> PartJoin {
        PartJoin::Blocks
    }

    fn prepare(&self, image: &Rgb8) -> Result<Prepared, VisionError> {
        let patches = preprocess(image, &self.rule, &self.stats)?;
        let (nx, ny) = (patches.plan.n_llm_w, patches.plan.n_llm_h);
        Ok(Prepared::of_grid(rows_of(nx, ny), patches))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CONTENT_IMAGE_ID, IMAGE_PAD, IMAGE_PAD_ID, IMAGE_PLACEHOLDER, Media, PAD_VALUE, canvas,
        preprocess, value,
    };
    use crate::media::{MediaModel, PartJoin, expand_spans};
    use crate::preprocess::{ChannelStats, f32_to_bf16};
    use crate::size::{SizeRule, TokenLimits};
    use crate::{Rgb8, VisionError};

    /// mtmd's budget for the projector: 1 to 4,096 tokens of 40×40 pixels.
    fn rule() -> SizeRule {
        SizeRule::new(20, 2, TokenLimits::new(1, 4096).expect("limits")).expect("rule")
    }

    fn media() -> Media {
        Media::new(rule(), ChannelStats::HALF)
    }

    /// An image whose every pixel differs: the values walk the byte range on each channel.
    fn gradient(w: usize, h: usize) -> Rgb8 {
        let mut data = Vec::with_capacity(w * h * 3);
        for i in 0..w * h {
            data.extend([(i % 256) as u8, (i * 7 % 256) as u8, (255 - i % 256) as u8]);
        }
        Rgb8 {
            width: w,
            height: h,
            data,
        }
    }

    #[test]
    fn inkling2v_data_is_the_seats() {
        let m = media();
        assert_eq!(m.image_placeholder(0), "<|content_image|><|unused_200054|>");
        assert_eq!(m.image_placeholder(3), IMAGE_PLACEHOLDER);
        assert_eq!(m.image_marker(), IMAGE_PAD);
        assert_eq!(m.image_token(), Some(200_054));
        assert_eq!(m.part_join(), PartJoin::Blocks);
        assert_eq!(IMAGE_PAD_ID, 200_054);
    }

    /// The oracle's chat ids of the R0 request (`ref_inkling2_vis_chatids_i1`, 192 ids on
    /// llama.cpp 59b716523): the 14 ids ahead of the image's 160 pads and the 18 after them. The
    /// template's prompt carries one pad id, which the expansion makes 160, in the image's own
    /// block: `<|message_user|>`, `<|content_image|>`, the pads, `<|end_message|>`.
    #[test]
    fn inkling2v_the_oracles_chat_ids_expand_from_one_pad() {
        let head = [
            200_002,
            200_004,
            34_182,
            279,
            154_554,
            150_628,
            25,
            220,
            15,
            13,
            24,
            200_010,
            200_000,
            CONTENT_IMAGE_ID,
        ];
        let tail = [
            200_010, 200_000, 200_004, 30_777, 39_891, 149_876, 150_641, 149_881, 150_011, 156_021,
            149_880, 161_249, 150_093, 150_311, 149_941, 150_294, 13, 200_010,
        ];
        let prompt: Vec<u32> = head
            .iter()
            .copied()
            .chain([IMAGE_PAD_ID])
            .chain(tail)
            .collect();
        let tokens = media()
            .prepare(&Rgb8::filled(640, 400, [10, 20, 30]))
            .expect("prepare")
            .span_len;
        assert_eq!(tokens, 160);
        let got = expand_spans(&prompt, IMAGE_PAD_ID, &[tokens]).expect("expand");
        assert_eq!(got.ids.len(), 192);
        assert_eq!(got.spans, vec![14..174]);
        assert!(got.ids[14..174].iter().all(|&t| t == IMAGE_PAD_ID));
        assert_eq!(got.ids[13], CONTENT_IMAGE_ID);
        assert_eq!(got.ids[174], 200_010);
    }

    /// The five images of the R0 set plan, pad and cut as the oracle's `# image` lines state: the
    /// padded size, the merged-token grid, one prompt position a token, 20-pixel patches in
    /// merge order of 1,200 values.
    #[test]
    fn inkling2v_the_sets_images_prepare_as_the_oracle_does() {
        for (w, h, bw, bh, nx, ny) in [
            (640, 400, 640, 400, 16, 10),
            (641, 401, 680, 440, 17, 11),
            (320, 200, 320, 200, 8, 5),
            (1280, 720, 1280, 720, 32, 18),
            (70, 1500, 80, 1520, 2, 38),
        ] {
            let p = media()
                .prepare(&Rgb8::filled(w, h, [90, 120, 30]))
                .expect("prepare");
            assert_eq!(p.span_len, nx * ny, "{w}x{h}");
            let patches = p.grid().expect("one grid");
            assert_eq!(
                (patches.plan.best_w, patches.plan.best_h),
                (bw, bh),
                "{w}x{h}"
            );
            assert_eq!(
                (patches.plan.n_llm_w, patches.plan.n_llm_h),
                (nx, ny),
                "{w}x{h}"
            );
            assert_eq!((patches.n_vit_w, patches.n_vit_h), (bw / 20, bh / 20));
            assert_eq!(patches.patch_len, 1200);
            assert_eq!(patches.bf16.len(), 4 * nx * ny * 1200, "{w}x{h}");
        }
    }

    /// The patches are the bf16 rounding of the canvas the oracle holds, cut in merge order and
    /// channel, row, column order inside a patch; the padding, below and to the right of an image
    /// that is no multiple of 40, is the padded value on every channel. The reference cut is
    /// written here independently of `preprocess`.
    #[test]
    fn inkling2v_patches_are_the_rounded_canvas_cut_in_merge_order() {
        let stats = ChannelStats::HALF;
        for (w, h) in [(70, 50), (41, 41), (80, 40), (1, 1), (45, 130)] {
            let image = gradient(w, h);
            let (canvas, w_bar, h_bar) = canvas(&image, &rule(), &stats).expect("canvas");
            assert_eq!(canvas.len(), 3 * w_bar * h_bar);
            let patches = preprocess(&image, &rule(), &stats).expect("patches");
            let (pw, ph) = (w_bar / 20, h_bar / 20);
            let mut want = Vec::new();
            for gy in 0..ph / 2 {
                for gx in 0..pw / 2 {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            for c in 0..3 {
                                for py in 0..20 {
                                    for px in 0..20 {
                                        let y = (gy * 2 + dy) * 20 + py;
                                        let x = (gx * 2 + dx) * 20 + px;
                                        want.push(f32_to_bf16(canvas[(c * h_bar + y) * w_bar + x]));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(patches.bf16, want, "{w}x{h}");
            let pad = f32_to_bf16((PAD_VALUE - 127.5) / 127.5);
            for c in 0..3 {
                for y in 0..h_bar {
                    for x in 0..w_bar {
                        let v = canvas[(c * h_bar + y) * w_bar + x];
                        if y >= h || x >= w {
                            assert_eq!(v.to_bits(), ((-1.0f32 - 127.5) / 127.5).to_bits());
                            assert_eq!(f32_to_bf16(v), pad);
                        } else {
                            let byte = image.data[(y * w + x) * 3 + c];
                            assert_eq!(v.to_bits(), ((f32::from(byte) - 127.5) / 127.5).to_bits());
                        }
                    }
                }
            }
        }
    }

    /// The pixel arithmetic is `(v − 127.5) / 127.5` for the file's statistics, and the value of
    /// the padding is −1.0078431 in f32 and −1.0078125 in bf16.
    #[test]
    fn inkling2v_the_arithmetic_is_the_oracles() {
        let half = ChannelStats::HALF;
        assert_eq!(value(0.0, &half, 0), -1.0);
        assert_eq!(value(255.0, &half, 1), 1.0);
        assert_eq!(value(127.5, &half, 2), 0.0);
        assert_eq!(value(PAD_VALUE, &half, 0), -1.007_843_1);
        assert_eq!(f32_to_bf16(value(PAD_VALUE, &half, 0)), 0xBF81);
    }

    /// Over all 256 bytes of each channel and the padded value, the bf16 of the oracle's
    /// arithmetic is the bf16 of the shared `((v / 255) − 0.5) / 0.5` ([`ChannelStats::normalize`]),
    /// so a gate that reads either path reads the same patches; the two f32 values differ in the
    /// last place for some bytes, and the rounding to bf16 removes it.
    #[test]
    fn inkling2v_the_oracles_bf16_is_the_shared_normalizes_for_every_byte() {
        let half = ChannelStats::HALF;
        let mut f32_differs = 0;
        for c in 0..3 {
            for v in 0..=255u8 {
                let ours = value(f32::from(v), &half, c);
                assert_eq!(
                    f32_to_bf16(ours),
                    half.normalize(c, v),
                    "channel {c} byte {v}"
                );
                let shared = (f32::from(v) / 255.0 - 0.5) / 0.5;
                f32_differs += usize::from(shared.to_bits() != ours.to_bits());
            }
        }
        assert!(
            f32_differs > 0,
            "the two f32 formulas were expected to differ somewhere"
        );
        let shared_pad = f32_to_bf16((PAD_VALUE / 255.0 - 0.5) / 0.5);
        assert_eq!(f32_to_bf16(value(PAD_VALUE, &half, 0)), shared_pad);
    }

    /// An image over the token limit is refused by name before any pixel is read, and so is one
    /// with no pixels; at the limit it is prepared.
    #[test]
    fn inkling2v_an_image_over_the_limit_is_refused() {
        let small = Media::new(
            SizeRule::new(20, 2, TokenLimits::new(1, 4).expect("limits")).expect("rule"),
            ChannelStats::HALF,
        );
        assert_eq!(
            small
                .prepare(&Rgb8::filled(81, 80, [1, 2, 3]))
                .expect_err("6 tokens")
                .to_string(),
            "image size 81x80: padded to 120x80 it takes 6 tokens of 40x40 pixels, over the \
             limit of 4; this projector pads an image and does not resize it"
        );
        assert_eq!(
            small
                .prepare(&Rgb8::filled(80, 80, [1, 2, 3]))
                .expect("4 tokens")
                .span_len,
            4
        );
        assert!(matches!(
            small.prepare(&Rgb8::filled(0, 8, [0; 3])),
            Err(VisionError::Size { .. })
        ));
    }
}
