//! The image rule of Mistral's own tokenizer stack (`mistral_common.tokens.tokenizers.image.
//! ImageEncoder`, the reference Mistral 5 Nano's vLLM fork runs through
//! `MistralCommonImageProcessor`), as against llama.cpp's mtmd rule of [`super::media`]:
//!
//! 1. The image is read as RGB (a transparent pixel is composited on white by the reference; a
//!    caller whose decoder drops alpha says so, see [`crate::image`]).
//! 2. [`grid`]: the longest side is brought to at most [`MAX_SIZE`] by `round(side / ratio)` (half
//!    to even, at least one pixel), and each side is cut in cells of `patch · merge` = 28 pixels,
//!    the last partial: `(side - 1) / 28 + 1` cells.
//! 3. The ORIGINAL image is resized straight to `cols · 28` × `rows · 28` pixels, no pad, with
//!    OpenCV's `INTER_CUBIC` on float32 ([`resize_cubic`]) — the cells are covered by stretching,
//!    not by padding, so an image of 1000×700 takes 36×25 cells and is stretched to 1008×700.
//! 4. `(x / 255 - mean) / std` per channel in f32 with CLIP's statistics
//!    ([`MEAN`], [`STD`]: `DATASET_MEAN` / `DATASET_STD`), cut in merge order and rounded
//!    to bf16 (the reference hands the tower an f32 CHW tensor and the tower casts it to bf16).
//!
//! The prompt holds `([IMG] × cols + [IMG_BREAK]) × rows` with the last break an `[IMG_END]`
//! ([`ids`]); the tower's rows ([`super::rows_of`]: the merged tokens and a break row after each
//! grid row but the last) take the first `rows_of` positions, and `[IMG_END]` keeps its
//! embedding.

use std::borrow::Cow;

use super::media::{IMAGE_BREAK_ID, IMAGE_END_ID, IMAGE_TOKEN_ID};
use super::rows_of;
use crate::media::{MediaModel, PartJoin, Prepared};
use crate::preprocess::{GridPlan, PatchLayout, Patches, cut_patches, f32_to_bf16};
use crate::{Rgb8, VisionError};

/// Pixels per patch side and patches per merge group side: a cell is `PATCH · MERGE` = 28 pixels.
pub const PATCH: usize = 14;
pub const MERGE: usize = 2;

/// `DATASET_MEAN` and `DATASET_STD` of `mistral_common/tokens/tokenizers/image.py` (RGB), as the f32
/// values numpy makes of those Python floats.
pub const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
pub const STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// The longest side an image keeps (`params.json vision_encoder.max_image_size`, and the
/// `image` object of `tekken.json`).
pub const MAX_SIZE: usize = 1540;

/// `(columns, rows)` of merged tokens of a `width`×`height` image: mistral-common's
/// `_image_to_num_tokens`. Its `round(w / ratio)` is Python's float round-half-even; this is the
/// exact-integer form (the quotient rounded half to even), which equals it on 80,120 sizes
/// (`tokenizer::tekken::Image::grid`, whose goldens the tests below repeat).
///
/// # Panics
///
/// On a zero side: an image has none.
#[must_use]
pub fn grid(width: usize, height: usize) -> (usize, usize) {
    assert!(
        width > 0 && height > 0,
        "an image of {width}x{height} pixels"
    );
    let (mut w, mut h) = (width as u64, height as u64);
    let (max, longest) = (MAX_SIZE as u64, w.max(h));
    if longest > max {
        let scale = |side: u64| {
            let (q, r) = ((side * max) / longest, (side * max) % longest);
            let up = 2 * r > longest || (2 * r == longest && q % 2 == 1);
            (q + u64::from(up)).max(1)
        };
        (w, h) = (scale(w), scale(h));
    }
    let cell = (PATCH * MERGE) as u64;
    let cells = |side: u64| ((side - 1) / cell + 1) as usize;
    (cells(w), cells(h))
}

/// The ids of an image's positions: `([IMG] × cols + [IMG_BREAK]) × rows`, the last break an
/// `[IMG_END]` (`ImageEncoder.__call__`).
#[must_use]
pub fn ids(cols: usize, rows: usize) -> Vec<u32> {
    let mut ids = Vec::with_capacity((cols + 1) * rows);
    for _ in 0..rows {
        ids.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, cols));
        ids.push(IMAGE_BREAK_ID);
    }
    if let Some(last) = ids.last_mut() {
        *last = IMAGE_END_ID;
    }
    ids
}

/// The positions of [`ids`] the tower's rows take: all but the final `[IMG_END]`
/// ([`super::rows_of`] rows).
#[must_use]
pub const fn rows_span(cols: usize, rows: usize) -> usize {
    rows_of(cols, rows)
}

/// OpenCV's `cv2.resize(src, (dw, dh), interpolation=INTER_CUBIC)` on a float32 image of three
/// channels (`resizeGeneric_` with `HResizeCubic` and `VResizeCubic`, `imgproc/src/resize.cpp`):
/// the cubic of `A = -0.75`, source positions `(d + 0.5) · scale - 0.5` with `scale = 1 / (dst /
/// src)`, four taps with the border replicated, the horizontal pass first and its f32 rows read by
/// the vertical one, each sum `s0·a0 + s1·a1 + s2·a2 + s3·a3` left to right in f32. A size equal
/// to the source's is a copy, as OpenCV's. `src` is `sh · sw · 3` values, row-major, channel
/// fastest.
///
/// # Panics
///
/// On a source or target with a zero side, or a `src` that is not `sh · sw · 3` values.
#[must_use]
pub fn resize_cubic(src: &[f32], (sw, sh): (usize, usize), (dw, dh): (usize, usize)) -> Vec<f32> {
    assert!(
        sw > 0 && sh > 0 && dw > 0 && dh > 0,
        "a resize of {sw}x{sh} to {dw}x{dh}"
    );
    assert_eq!(
        src.len(),
        sw * sh * 3,
        "a {sw}x{sh} frame of three channels"
    );
    if (sw, sh) == (dw, dh) {
        return src.to_vec();
    }
    /// The four taps of one output position: the first source index (before the clamp) and the
    /// weights.
    fn taps(d: usize, scale: f64) -> (i64, [f32; 4]) {
        let fx = ((d as f64 + 0.5) * scale - 0.5) as f32;
        let s = fx.floor();
        let x = fx - s;
        const A: f32 = -0.75;
        let c0 = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
        let c1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
        let c2 = ((A + 2.0) * (1.0 - x) - (A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
        let c3 = 1.0 - c0 - c1 - c2;
        (s as i64 - 1, [c0, c1, c2, c3])
    }
    let scale_x = 1.0 / (dw as f64 / sw as f64);
    let scale_y = 1.0 / (dh as f64 / sh as f64);
    let xs: Vec<(i64, [f32; 4])> = (0..dw).map(|d| taps(d, scale_x)).collect();
    let ys: Vec<(i64, [f32; 4])> = (0..dh).map(|d| taps(d, scale_y)).collect();
    let clamp = |i: i64, n: usize| i.clamp(0, n as i64 - 1) as usize;
    // The horizontal pass of each source row a vertical tap reads, once.
    let mut needed = vec![false; sh];
    for (first, _) in &ys {
        for k in 0..4 {
            needed[clamp(first + k, sh)] = true;
        }
    }
    let mut rows: Vec<Vec<f32>> = vec![Vec::new(); sh];
    for (y, row) in rows.iter_mut().enumerate().filter(|(y, _)| needed[*y]) {
        let s = &src[y * sw * 3..(y + 1) * sw * 3];
        let mut out = vec![0f32; dw * 3];
        for (dx, (first, a)) in xs.iter().enumerate() {
            let at = [0, 1, 2, 3].map(|k| clamp(first + k, sw) * 3);
            for c in 0..3 {
                out[dx * 3 + c] = s[at[0] + c] * a[0]
                    + s[at[1] + c] * a[1]
                    + s[at[2] + c] * a[2]
                    + s[at[3] + c] * a[3];
            }
        }
        *row = out;
    }
    let mut dst = vec![0f32; dw * dh * 3];
    for (dy, (first, b)) in ys.iter().enumerate() {
        let r = [0, 1, 2, 3].map(|k| &rows[clamp(first + k, sh)]);
        for (x, v) in dst[dy * dw * 3..(dy + 1) * dw * 3].iter_mut().enumerate() {
            *v = r[0][x] * b[0] + r[1][x] * b[1] + r[2][x] * b[2] + r[3][x] * b[3];
        }
    }
    dst
}

/// An image as mistral-common hands it to the model: `(cols, rows, chw)`, the plan of [`grid`], the
/// original stretched to the cells ([`resize_cubic`] on its bytes read as f32) and normalized with
/// the statistics ([`MEAN`], [`STD`]) into `3 · (rows · 28) · (cols · 28)` f32 values, channel
/// slowest: the array `ImageEncoder.__call__` returns.
pub fn normalized_chw(image: &Rgb8) -> Result<(usize, usize, Vec<f32>), VisionError> {
    image.check()?;
    if image.width == 0 || image.height == 0 {
        return Err(VisionError::Size {
            width: image.width,
            height: image.height,
            detail: "an image has pixels in both axes".to_string(),
        });
    }
    let (cols, rows) = grid(image.width, image.height);
    let cell = PATCH * MERGE;
    let (w, h) = (cols * cell, rows * cell);
    let floats: Vec<f32> = image.data.iter().map(|&v| f32::from(v)).collect();
    let stretched = resize_cubic(&floats, (image.width, image.height), (w, h));
    let mut chw = vec![0f32; 3 * w * h];
    for (i, px) in stretched.as_chunks::<3>().0.iter().enumerate() {
        for (c, &v) in px.iter().enumerate() {
            chw[c * w * h + i] = ((v / 255.0) - MEAN[c]) / STD[c];
        }
    }
    Ok((cols, rows, chw))
}

/// The tower's patches of a normalized `3 × (rows · 28) × (cols · 28)` array ([`normalized_chw`]'s
/// or the reference's): cut in merge order and rounded to bf16, as the model casts the array to the
/// weights' type.
pub fn patches_of_chw(cols: usize, rows: usize, chw: &[f32]) -> Result<Patches, VisionError> {
    let cell = PATCH * MERGE;
    let (w, h) = (cols * cell, rows * cell);
    if cols == 0 || rows == 0 || chw.len() != 3 * w * h {
        return Err(VisionError::Size {
            width: w,
            height: h,
            detail: format!("{} values for a 3 x {h} x {w} array", chw.len()),
        });
    }
    let layout = PatchLayout {
        patch: PATCH,
        merge: MERGE,
        frames: 1,
    };
    let bf16 = cut_patches(w, h, layout, |c, y, x| {
        f32_to_bf16(chw[(c * h + y) * w + x])
    });
    Ok(Patches {
        plan: GridPlan {
            n_llm_h: rows,
            n_llm_w: cols,
            best_h: h,
            best_w: w,
        },
        n_vit_h: h / PATCH,
        n_vit_w: w / PATCH,
        patch_len: layout.patch_len(),
        bf16,
    })
}

/// An image as the tower reads it: [`normalized_chw`], then [`patches_of_chw`].
pub fn preprocess(image: &Rgb8) -> Result<Patches, VisionError> {
    let (cols, rows, chw) = normalized_chw(image)?;
    patches_of_chw(cols, rows, &chw)
}

/// The chunk the row's template writes for an image part (`[IMG]`, `render_content` of
/// `models::mistral5::CHAT_TEMPLATE`): the server expands it to the image's positions.
pub const IMAGE_PLACEHOLDER: &str = "[IMG]";

/// Mistral 5's [`MediaModel`] for a server: the template reads each content part as a block of its
/// own ([`PartJoin::Blocks`]) and writes `[IMG]` for an image part, which [`crate::media::expand_spans`]
/// expands to [`Prepared::span_len`] positions of the same id. The span is every position of the
/// image's ids ([`ids`]): the tower's rows ([`rows_span`]) and the closing `[IMG_END]`, whose row is
/// the text model's own embedding and which the seat's splice appends, so the ids the server tokenizes
/// carry `[IMG]` at the positions the reference writes `[IMG_BREAK]` and `[IMG_END]` at. Only the rows
/// reach the model, so the answer is that of the reference's ids.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Media;

/// The positions of an image of `cols × rows` merged tokens in a prompt: [`ids`]' length.
#[must_use]
pub const fn span_len(cols: usize, rows: usize) -> usize {
    rows_span(cols, rows) + 1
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
        PartJoin::Blocks
    }

    fn prepare(&self, image: &Rgb8) -> Result<Prepared, VisionError> {
        let patches = preprocess(image)?;
        let (cols, rows) = (patches.plan.n_llm_w, patches.plan.n_llm_h);
        Ok(Prepared::of_grid(span_len(cols, rows), patches))
    }
}

/// One image of a prompt's ids: where the tower's rows go and the grid they came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageSpan {
    /// The positions of the tower's rows: from the first `[IMG]` to the last `[IMG_BREAK]`, the
    /// `[IMG_END]` after them kept out (it takes the text model's own embedding).
    pub at: std::ops::Range<usize>,
    pub cols: usize,
    pub rows: usize,
}

fn run_err(at: usize, detail: impl Into<String>) -> VisionError {
    VisionError::Metadata {
        key: format!("image ids at position {at}"),
        detail: detail.into(),
    }
}

/// The images of a prompt written as [`ids`] writes them, in order. An `[IMG_BREAK]` or an
/// `[IMG_END]` outside such a run is an ordinary id and no span; a run that is cut (no
/// `[IMG_END]`), has rows of different widths or a row with no `[IMG]` is refused by name.
pub fn spans(prompt: &[u32]) -> Result<Vec<ImageSpan>, VisionError> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < prompt.len() {
        if prompt[i] != IMAGE_TOKEN_ID {
            i += 1;
            continue;
        }
        let start = i;
        let (mut cols, mut rows) = (None, 0usize);
        loop {
            let run = prompt[i..]
                .iter()
                .take_while(|&&t| t == IMAGE_TOKEN_ID)
                .count();
            if run == 0 {
                return Err(run_err(i, "a grid row with no [IMG]"));
            }
            if *cols.get_or_insert(run) != run {
                return Err(run_err(
                    i,
                    format!(
                        "a grid row of {run} [IMG] after rows of {}",
                        cols.unwrap_or(0)
                    ),
                ));
            }
            i += run;
            rows += 1;
            match prompt.get(i) {
                Some(&IMAGE_BREAK_ID) => i += 1,
                Some(&IMAGE_END_ID) => break,
                _ => {
                    return Err(run_err(
                        i,
                        "a grid row that ends in neither [IMG_BREAK] nor [IMG_END]",
                    ));
                }
            }
        }
        out.push(ImageSpan {
            at: start..i,
            cols: cols.unwrap_or(0),
            rows,
        });
        i += 1;
    }
    Ok(out)
}

/// `prompt` with each single `[IMG]` replaced by the ids of its image's grid ([`ids`]): `grids` are
/// the `(cols, rows)` of the images in order, one for each `[IMG]`, none left over.
pub fn expand(prompt: &[u32], grids: &[(usize, usize)]) -> Result<Vec<u32>, VisionError> {
    let mut out = Vec::with_capacity(prompt.len());
    let mut next = grids.iter();
    for (i, &t) in prompt.iter().enumerate() {
        if t != IMAGE_TOKEN_ID {
            out.push(t);
            continue;
        }
        let &(cols, rows) = next
            .next()
            .ok_or_else(|| run_err(i, "an [IMG] with no image left"))?;
        out.extend(ids(cols, rows));
    }
    if next.next().is_some() {
        return Err(run_err(prompt.len(), "an image with no [IMG]"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The grids the tokenizer round took from mistral-common 2.0 (`fixture-ids.json`
    /// `image_grids`), `(w, h) → (cols, rows)`.
    #[test]
    fn the_grid_is_mistral_commons() {
        for ((w, h), want) in [
            ((1, 1), (1, 1)),
            ((14, 14), (1, 1)),
            ((28, 28), (1, 1)),
            ((29, 29), (2, 2)),
            ((56, 84), (2, 3)),
            ((224, 224), (8, 8)),
            ((640, 480), (23, 18)),
            ((1540, 1540), (55, 55)),
            ((1541, 1541), (55, 55)),
            ((3080, 1540), (55, 28)),
            ((5000, 100), (55, 2)),
            ((4000, 3000), (55, 42)),
            ((100, 5000), (2, 55)),
            ((7, 3000), (1, 55)),
        ] {
            assert_eq!(grid(w, h), want, "{w}x{h}");
        }
    }

    /// The server's view of an image: one `[IMG]` block placeholder, and a span of every position of
    /// the reference's ids for the image's grid (the tower's rows and the `[IMG_END]`).
    #[test]
    fn the_server_expands_one_img_to_the_references_positions() {
        use crate::media::expand_spans;
        let m = Media;
        assert_eq!(m.image_placeholder(0), "[IMG]");
        assert_eq!(m.image_placeholder(7), "[IMG]");
        assert_eq!(m.image_marker(), "[IMG]");
        assert_eq!(m.image_token(), Some(10));
        assert_eq!(m.part_join(), PartJoin::Blocks);
        for (w, h) in [
            (1, 1),
            (28, 28),
            (640, 480),
            (1000, 700),
            (1540, 1540),
            (5000, 100),
        ] {
            let image = Rgb8::filled(w, h, [10, 200, 30]);
            let p = m.prepare(&image).expect("prepare");
            let (cols, rows) = grid(w, h);
            let reference = ids(cols, rows);
            assert_eq!(p.span_len, reference.len(), "{w}x{h}");
            assert_eq!(p.span_len, rows_of(cols, rows) + 1, "{w}x{h}");
            let patches = p.grid().expect("one grid");
            assert_eq!((patches.plan.n_llm_w, patches.plan.n_llm_h), (cols, rows));
            // [INST][IMG]question[/INST] as ids: the one [IMG] becomes the span.
            let got = expand_spans(&[3, IMAGE_TOKEN_ID, 99, 4], IMAGE_TOKEN_ID, &[p.span_len])
                .expect("expand");
            assert_eq!(got.ids.len(), 3 + p.span_len);
            assert_eq!(got.spans, vec![1..1 + p.span_len]);
            // The reference's ids differ from the server's only at the break and end positions.
            let theirs = expand(&[3, IMAGE_TOKEN_ID, 99, 4], &[(cols, rows)]).expect("expand");
            assert_eq!(theirs.len(), got.ids.len());
            for (i, (a, b)) in theirs.iter().zip(&got.ids).enumerate() {
                if a != b {
                    assert!(
                        matches!(*a, IMAGE_BREAK_ID | IMAGE_END_ID) && *b == IMAGE_TOKEN_ID,
                        "position {i}: {a} against {b}"
                    );
                }
            }
        }
    }

    /// The tokenizer round's chats with images (`requests.json`, ids from mistral-common 2.0.0rc1 on
    /// the real file, `fixture-ids.json`): the ids the reference wrote for each image are
    /// [`ids`] of its [`grid`], found again by [`spans`], and [`expand`] of the ids with one `[IMG]`
    /// each writes them back.
    #[test]
    fn the_tokenizer_rounds_image_chats_are_these_ids() {
        let requests: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../tokenizer/tests/fixtures/mistral5/requests.json"
        ))
        .expect("requests.json");
        let goldens: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../tokenizer/tests/fixtures/mistral5/fixture-ids.json"
        ))
        .expect("fixture-ids.json");
        let mut seen = 0;
        for chat in requests["chats"].as_array().expect("chats") {
            let Some(images) = chat["images"].as_array() else {
                continue;
            };
            let name = chat["name"].as_str().expect("a name");
            let golden: Vec<u32> = goldens["chats"][name]
                .as_array()
                .unwrap_or_else(|| panic!("{name}: no golden"))
                .iter()
                .map(|v| u32::try_from(v.as_u64().expect("an id")).expect("u32"))
                .collect();
            let grids: Vec<(usize, usize)> = images
                .iter()
                .map(|wh| {
                    let (w, h) = (
                        wh[0].as_u64().expect("w") as usize,
                        wh[1].as_u64().expect("h") as usize,
                    );
                    grid(w, h)
                })
                .collect();
            let found = spans(&golden).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(
                found.iter().map(|s| (s.cols, s.rows)).collect::<Vec<_>>(),
                grids,
                "{name}"
            );
            for (s, &(c, r)) in found.iter().zip(&grids) {
                assert_eq!(s.at.len(), rows_span(c, r), "{name}");
                assert_eq!(golden[s.at.end], IMAGE_END_ID, "{name}");
                let mut run = golden[s.at.clone()].to_vec();
                run.push(IMAGE_END_ID);
                assert_eq!(run, ids(c, r), "{name}");
            }
            // the ids with one [IMG] where each image stands, expanded
            let mut single = Vec::new();
            let mut k = 0;
            for (i, &t) in golden.iter().enumerate() {
                if k < found.len() && i == found[k].at.start {
                    single.push(IMAGE_TOKEN_ID);
                }
                if !found.iter().any(|s| (s.at.start..=s.at.end).contains(&i)) {
                    single.push(t);
                }
                if k < found.len() && i == found[k].at.end {
                    k += 1;
                }
            }
            assert_eq!(expand(&single, &grids).expect("expands"), golden, "{name}");
            seen += 1;
        }
        assert!(seen >= 3, "the image chats of the goldens: {seen}");
    }

    #[test]
    fn spans_refuse_a_cut_or_ragged_run_by_name() {
        let e = |ids: &[u32]| spans(ids).expect_err("refused").to_string();
        assert!(e(&[5, 10, 10, 12, 10, 10]).contains("neither [IMG_BREAK] nor [IMG_END]"));
        assert!(e(&[10, 10, 12, 10, 13]).contains("a grid row of 1 [IMG] after rows of 2"));
        assert!(e(&[10, 12, 12]).contains("a grid row with no [IMG]"));
        // a break or an end with no run before it is an ordinary id
        assert_eq!(spans(&[12, 13, 7]).expect("none"), vec![]);
        assert_eq!(
            spans(&[1, 10, 10, 12, 10, 10, 13, 2, 10, 13]).expect("two"),
            vec![
                ImageSpan {
                    at: 1..6,
                    cols: 2,
                    rows: 2
                },
                ImageSpan {
                    at: 8..8 + 1,
                    cols: 1,
                    rows: 1
                },
            ]
        );
        assert!(expand(&[10, 10], &[(1, 1)]).is_err());
        assert!(expand(&[10], &[(1, 1), (1, 1)]).is_err());
    }

    #[test]
    fn the_prompt_ids_are_the_encoders() {
        assert_eq!(ids(2, 1), [10, 10, 13][..]);
        assert_eq!(ids(2, 3), [10, 10, 12, 10, 10, 12, 10, 10, 13][..]);
        assert_eq!(ids(1, 1), [10, 13][..]);
        // the tower's rows cover every position but the last
        for (c, r) in [(1, 1), (2, 3), (37, 28), (55, 55)] {
            assert_eq!(ids(c, r).len(), rows_span(c, r) + 1);
        }
    }

    /// The statistics are the f32 values of the reference's Python floats, and CLIP's pair that
    /// the other projectors' files hold (`crate::preprocess::CLIP`) is the same f32 pair.
    #[test]
    fn the_statistics_are_the_references() {
        for c in 0..3 {
            let (m, s) = (
                [0.48145466f64, 0.4578275, 0.40821073][c],
                [0.26862954f64, 0.26130258, 0.27577711][c],
            );
            assert_eq!(MEAN[c], m as f32, "mean {c}");
            assert_eq!(STD[c], s as f32, "std {c}");
            assert_eq!(MEAN[c], crate::preprocess::CLIP.mean[c], "CLIP mean {c}");
            assert_eq!(STD[c], crate::preprocess::CLIP.std[c], "CLIP std {c}");
        }
    }

    #[test]
    fn an_equal_size_is_a_copy() {
        let src: Vec<f32> = (0..4 * 3 * 3).map(|v| v as f32).collect();
        assert_eq!(resize_cubic(&src, (4, 3), (4, 3)), src);
    }

    /// A constant image stays constant (the four weights sum to one) at any scale.
    #[test]
    fn a_constant_stays_constant() {
        let src = vec![77.0f32; 13 * 9 * 3];
        for dst in [(26, 18), (7, 5), (28, 28), (13, 28), (1, 1)] {
            let out = resize_cubic(&src, (13, 9), dst);
            assert!(out.iter().all(|&v| (v - 77.0).abs() < 1e-4), "{dst:?}");
        }
    }

    /// Doubling one row of three pixels by hand: dx = 0..5, scale 0.5, `fx = (d + 0.5) · 0.5 - 0.5
    /// = -0.25, 0.25, 0.75, 1.25, 1.75, 2.25`, taps at `floor(fx) - 1 ..` with the border
    /// replicated, weights from the cubic of `A = -0.75`.
    #[test]
    fn one_row_doubled_by_hand() {
        let src = [10.0f32, 10.0, 10.0, 20.0, 20.0, 20.0, 40.0, 40.0, 40.0];
        let out = resize_cubic(&src, (3, 1), (6, 1));
        // the weights at x = 0.75 (fx = -0.25: floor -1, x 0.75) and at x = 0.25
        let w = |x: f32| {
            const A: f32 = -0.75;
            let c0 = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
            let c1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
            let c2 = ((A + 2.0) * (1.0 - x) - (A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
            [c0, c1, c2, 1.0 - c0 - c1 - c2]
        };
        let a = w(0.75);
        // d = 0: floor(fx) = -1, taps -2, -1, 0, 1 -> 10, 10, 10, 20
        let want0 = 10.0 * a[0] + 10.0 * a[1] + 10.0 * a[2] + 20.0 * a[3];
        assert_eq!(out[0], want0);
        let b = w(0.25);
        // d = 1: fx = 0.25: floor 0, taps -1, 0, 1, 2 -> 10, 10, 20, 40
        let want1 = 10.0 * b[0] + 10.0 * b[1] + 20.0 * b[2] + 40.0 * b[3];
        assert_eq!(out[3], want1);
        // d = 5: fx = 2.25: floor 2, taps 1, 2, 3, 4 -> 20, 40, 40, 40 (replicated)
        let c = w(0.25);
        let want5 = 20.0 * c[0] + 40.0 * c[1] + 40.0 * c[2] + 40.0 * c[3];
        assert_eq!(out[15], want5);
        // channels do not mix
        assert_eq!(out[1], out[0]);
        assert_eq!(out[2], out[0]);
    }

    /// An image of 30×20 takes 2×1 cells and is stretched to 56×28; the plan and the patches are
    /// the cells'.
    #[test]
    fn a_small_image_is_stretched_to_its_cells() {
        let img = Rgb8::filled(30, 20, [10, 200, 30]);
        let p = preprocess(&img).expect("preprocess");
        assert_eq!((p.plan.n_llm_w, p.plan.n_llm_h), (2, 1));
        assert_eq!((p.plan.best_w, p.plan.best_h), (56, 28));
        assert_eq!((p.n_vit_h, p.n_vit_w, p.patch_len), (2, 4, 588));
        assert_eq!(p.bf16.len(), 8 * 588);
        // a constant image stays constant to the rounding of the f32 cubic: each channel's
        // bf16 is within one ulp of the byte's own
        for (c, v) in [(0usize, 10u8), (1, 200), (2, 30)] {
            let want = crate::preprocess::normalize_channel(v, MEAN[c], STD[c]);
            let got = p.bf16[c * 196];
            assert!(got.abs_diff(want) <= 1, "channel {c}: {got:#x} {want:#x}");
        }
    }
}
