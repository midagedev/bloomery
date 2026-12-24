//! GPU gate for Mistral 5 Nano's image input: the Pixtral tower on the card from the consolidated checkpoint
//! (`bloomery_gpu_vision::pixtral::Encoder::load_from` over `vision::arch::pixtral::consolidated`), mistral-common's image rule
//! on the host (`vision::arch::pixtral::mistral_common`), and the image rows placed in the prompt of the whole placed model
//! (`bloomery_gpu_mistral5::media`), against the reference's taps of four images (refset set `ref_mistral5_vision` of the family
//! `taps-mistral5-vision`, `tools/ref/mistral5/vision_taps.py`: mistral-common's `ImageEncoder` and tokenizer, a torch
//! transcription of the vLLM fork's Pixtral tower, the text oracle's passes with the adapter's rows at the `[IMG]` positions). No live
//! tree is read. The real tier only: the tower reads the real folder, and the recipe writes the folder as one GGUF file first (a
//! placed load cannot split a made stack, as `gate_mistral5_real`'s) and passes its path.
//!
//! Two phases, because the tower (3.34 GB) and the placed model (31.7 GB of the card's 32 GB) do not share the card: the tower
//! loads, encodes the four images, and is dropped; the model then loads and walks the image prompts with the rows it kept.
//!
//! 1. Host. Each image's grid and the placement of its ids: the prompt's `[IMG]`, `[IMG_BREAK]` and `[IMG_END]` run found by
//!    `mistral_common::spans` is the grid of the image's size, holds `rows_of(cols, rows)` positions and ends before an
//!    `[IMG_END]`, right after `[INST]`; the prompt rendered by the file's chat template over its tekken (the ids
//!    `generate_mistral5_image` runs) equal to the reference's `prompt_ids`. The host preprocessing (the grid rule, the cubic stretch, the f32 normalization) against
//!    the reference's processed array.
//! 2. Tower. From the reference's own array, each tapped op against the reference in the tower's merge order: the patch embedding,
//!    `ln_pre`, the blocks tapped, the pre-projector norm, the merger, the adapter, each as `rms(ours - ref) / rms(ref)` within
//!    [`K_TAP`] times the larger of the reference rounded to bf16 against itself and the network's sensitivity to one-ulp noise
//!    (the ML4 tower gate's band, for the same chain of 30 blocks); the rows the text model reads are the adapter's rows and the
//!    `[IMG_BREAK]` row (the text embedding's row 12) bit for bit; the host-preprocessed image's adapter rows within the same band.
//! 3. Model. Each image prompt as the reference's ids with the tower's rows spliced in (`MediaBody::prefill_media`), then four
//!    steps that feed the reference's ids: the logits (cosine, max |delta|, top 20, top 1 where the reference's gap allows) and the
//!    greedy ids, in the bands pinned from this gate's own measurements (the consts' PIN comments); three arms, the card's own rows
//!    with free routes (the product path: the prompt as the load's pass; the same prompt as steps is printed beside it, the
//!    `own_steps_*` classes), the reference's rows with its routes forced, and the same against the reference with the activation
//!    quantization off. The forced arms walk the prompt a step at a time (only the step reads forced routes) and read the taps
//!    back after every call: `*_routes_forced` is green only where the experts of every `E` block read the forced rows bit for bit
//!    at every call, so a position reached by a walk that does not read them is red here, where the logit bands (1.5 times what
//!    the walk measured) cannot tell. A prompt pass on taps armed forced is refused by name (`Body::prompt`).
//!
//! FAIL-first: the reference tower with one defect each (`ref_mistral5_vision_mut_*`: the patch flattened channel-last, the RoPE
//! halves swapped, the merger's block read column first, no pre-projector norm, every epsilon 1e-2) must be farther from the card's
//! adapter rows than [`K_TAP`] times the controls (every epsilon 1e-4 is printed, not judged: bf16 hides it at K = 4); the same
//! prompt with its rows one position late, and with no rows (the `[IMG]` ids' own embeddings), must turn a logit clause red, in the
//! forced arm and in the own arm; and a two-id prompt pass on the forced taps must be refused.

#[cfg(feature = "mistral5-chat")]
#[path = "shared/mistral5_image_prompt.rs"]
mod image_prompt;

#[cfg(feature = "mistral5-chat")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "mistral5-chat")]
#[path = "shared/mistral5_taps.rs"]
#[allow(
    dead_code,
    reason = "shared by the Mistral 5 gates; this one runs a part of it"
)]
mod mistral5_taps;

#[cfg(feature = "mistral5-chat")]
#[path = "shared/mistral5_drafts.rs"]
#[allow(
    dead_code,
    reason = "shared by the Mistral 5 gates; the taps module names it"
)]
mod mistral5_drafts;

#[cfg(feature = "mistral5-chat")]
#[path = "shared/vision_taps.rs"]
#[allow(
    dead_code,
    reason = "shared by the tower gates; each runs a part of it"
)]
mod vision_taps;

#[cfg(feature = "mistral5-chat")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with(gate::NAME, gate::run())
}

#[cfg(not(feature = "mistral5-chat"))]
fn main() {
    eprintln!(
        "gate_mistral5_vision needs the mistral5-chat feature (mistral5, hf, vision and the chat template)"
    );
    std::process::exit(2);
}

#[cfg(feature = "mistral5-chat")]
mod gate {
    use std::collections::{HashMap, HashSet};
    use std::path::Path;
    use std::time::Instant;

    use bloomery_gpu::GpuModel;
    use bloomery_gpu::media::{MediaBody, MediaSpan};
    use bloomery_gpu_gates::{GateError, checks_failed};
    use bloomery_gpu_mistral5::body::{Body, PASS_ROWS};
    use bloomery_gpu_mistral5::moe::N_USED;
    use bloomery_gpu_vision::f32_bf16;
    use bloomery_gpu_vision::pixtral::Encoder;
    use model::arch::mistral5::hparams::Hparams;
    use model::arch::mistral5::spec::Ffn;
    use model::placement::{PlanLevers, workstation};
    use refset::arch::mistral5::{self as taps, Prompt, TapSet};
    use vision::Rgb8;
    use vision::arch::pixtral::consolidated::{self, Consolidated};
    use vision::arch::pixtral::mistral_common as mc;
    use vision::arch::pixtral::rows_of;

    use super::gate_card;
    use super::image_prompt;
    use super::mistral5_taps::{Checks, cosine, max_abs, top20};
    use super::vision_taps::{Collect, K_TAP, band_check, dist, floor, nudged, sens, to_bf16};

    pub const NAME: &str = "gate_mistral5_vision";

    /// The question every image of the reference's sets was asked (`vision_taps.py`'s `--question` default).
    const QUESTION: &str = "Describe this image.";

    /// The images of the set and the files they were dumped from (repository paths, from the crate's directory).
    const IMAGES: [(&str, &str); 4] = [
        ("wide", "../../tools/ref/clefvis/images/vis-640x400.png"),
        ("tall", "../../tools/ref/clefvis/images/tall-70x1500.png"),
        ("small", "../../tools/ref/clefvis/images/small-200x200.png"),
        ("photo", "../../tools/ref/vision/scenes/photo-toaster.png"),
    ];
    /// Positions the placed plan holds: the photo's prompt (883 ids) and its four steps.
    const CTX: usize = 1024;
    const DIM: usize = 3072;
    /// The residual streams of the model's taps (as `gate_mistral5_real`'s).
    const STREAMS: usize = 3;
    /// The passes of a prompt: its prompt and four steps.
    const PASSES: usize = 5;
    /// `[INST]` and `[/INST]`.
    const INST: u32 = 3;
    const END_INST: u32 = 4;

    /// The processed array of the host preprocessing against the reference's: `max |delta|` over the values, which normalized are
    /// of order one. The port follows OpenCV's generic `resize` (`resizeGeneric_`, f32); the reference's `cv2` (5.1.0, the
    /// wheel) runs its IPP build of the same cubic, which differs from the generic one by up to the amounts below.
    /// PIN(2026-12-18): 5e-4. Measured with `cv2.ipp.setUseIPP(False)` against the default on the four images (ws, python):
    /// 8.542e-5 wide, 2.753e-4 tall, 5.034e-5 small, 7.271e-5 photo, and this gate's first run of the port against the
    /// reference's array read 8.553e-5, 2.751e-4, 5.037e-5 and 7.278e-5: the port is the generic path and the difference is IPP's.
    /// The band is 1.8 times the largest of them and 1/16 of a bf16 half-step at |x| near 1 (7.8e-3), so it admits no change of a
    /// patch value beyond the ones the two paths already flip (100 to 2,800 of 150,528 to 1,975,680 values an image, 0.1 % at most).
    const PREPROC_MAX_ABS: f64 = 5e-4;
    /// A host defect the band must refuse, measured on the small image as a multiple of the band: the channels in BGR order, and
    /// ImageNet's statistics (0.485, 0.456, 0.406 / 0.229, 0.224, 0.225) where CLIP's are the model's.
    const HOST_MUTANT_MIN: f64 = 10.0;
    const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

    /// What a walk's logits must satisfy against the reference's: the cosine of the logits, the largest absolute difference, the
    /// overlap of the top 20 ids, and (judged where the reference's gap is above [`TOP1_GAP`]) the top id and every greedy id.
    struct Bands {
        cosine_min: f64,
        max_abs: f64,
        top20_min: usize,
    }

    /// The reference's own image rows in the prompt with the reference's routes forced row by row: the placed model's arithmetic
    /// and the placement of the rows alone. `gate_mistral5_real` judges the same arm on text prompts at cosine 0.99734 and max
    /// |delta| 1.18; the image prompts sit a little farther in cosine and inside that in max |delta|, and [`FORCED_OFF`] says what
    /// most of it is: the same walk against the reference with its activation quantization off.
    /// PIN(2026-12-18): measured on the 5090 over four images and five passes each, on the sets re-dumped with the corrected
    /// `[MODEL_SETTINGS]` header (the first dump's header ids were the fixture vocabulary's, and the first pins were measured on
    /// it): worst 1 - cosine 3.651e-3, worst max |delta| 1.126, least top-20 overlap 18. Each band is 1.5 times its distance from
    /// the perfect value: cosine 1 - 1.5 * 3.651e-3 = 0.9945, max |delta| 1.5 * 1.126 = 1.69, overlap 20 - 1.5 * 2 = 17 (the real
    /// gate's floor). The rows one position late measured 1 - cosine 3.652e-2, max |delta| 4.883, overlap 16, and the missing rows
    /// 3.478e-1, 7.563 and 12: each is red on all three bands. Measured again on the merged tree (the prompt pass, a plan that
    /// reserves its rows) with the walk forced at every call: 3.740e-3, 1.089, 2 (the first pin's load reads 3.651e-3, 1.126, 2
    /// to four digits on it), inside these bands. The same tree with a placed load's one-id call taking the pass walk again
    /// (which reads the router's routes, not the forced rows), with the guard of [`Body::prompt`] off as well, read 5.550e-3,
    /// 1.274, 2: the image rows' positions took free routes, only 24 calls of each walk read the forced rows, four logit
    /// clauses sat just under their bands, and `*_routes_forced` and the guard's clause were red.
    /// PIN(2026-12-24): the cosine again, over the eight-bit words the split holds the delta-product matrices in since 8d96b41ce;
    /// the reference keeps the stored words. Worst 1 - cosine 4.113e-3 over a split of the stored words, 5.557e-3 over the
    /// eight-bit one (tall, pass 1; RTX 5090, the same tree and card), so 1 - 1.5 * 5.557e-3 = 0.9916. The planted defects on the
    /// small image are red at it: the rows one position late read 4.033e-2, the missing rows 3.726e-1. A walk whose image rows
    /// take free routes (5.550e-3 above) is `*_routes_forced`' to catch, not this band's.
    const FORCED: Bands = Bands {
        cosine_min: 0.9916,
        max_abs: 1.69,
        top20_min: 17,
    };
    /// The same walk as [`FORCED`] against the reference dumped with the text model's activation quantization off
    /// (`ref_mistral5_vision_acts_off`, its own routes and greedy ids): the model's arithmetic and the placement with the
    /// oracle's MXFP8 rounding of the GEMM inputs out of the comparison. It reads 4 times closer in 1 - cosine than the acts-on
    /// reference on the same rows and routes, which is where most of the image prompts' distance from [`FORCED`] comes from.
    /// PIN(2026-12-18): measured on the 5090 over four images and five passes each, on the corrected sets (see [`FORCED`]): worst
    /// 1 - cosine 9.172e-4 (against [`FORCED`]'s 3.651e-3 on the same rows and routes), worst max |delta| 0.7062, least top-20
    /// overlap 19. Each band is 1.5 times its distance from the perfect value: cosine 1 - 1.5 * 9.172e-4 = 0.9986, max |delta|
    /// 1.5 * 0.7062 = 1.06, overlap 20 - 1.5 * 1 = 18.5, taken as 18 (the integer below). Measured again on the merged tree with
    /// the walk forced at every call: 1.007e-3, 0.7082, 1 (the first pin's load: 9.172e-4, 0.7062, 1), inside these bands; with
    /// the image rows' calls on the pass walk (see [`FORCED`]) 2.197e-3, 0.822, 1.
    /// PIN(2026-12-24): the cosine again, for [`FORCED`]'s cause: worst 1 - cosine 9.902e-4 over a split of the stored words,
    /// 2.327e-3 over the eight-bit one (small, pass 0), so 1 - 1.5 * 2.327e-3 = 0.9965. The same planted defects are red at it
    /// (`failfirst_*_off`): the rows one position late read 4.436e-2, the missing rows 3.808e-1.
    const FORCED_OFF: Bands = Bands {
        cosine_min: 0.9965,
        max_abs: 1.06,
        top20_min: 18,
    };
    /// The card's tower rows in the prompt with the model's own routes, the product path. The rows differ from the reference's by
    /// the tower's bf16 noise (adapter rows 0.10 to 0.16 rms relative, the sensitivity the tower clauses measure), and the routes
    /// flip where the reference's margin is small, so the logits sit farther from the reference's than [`FORCED`]'s.
    /// PIN(2026-12-18, first pin; re-pinned the same day below): worst 1 - cosine 1.356e-2, worst max |delta| 3.072, least top-20
    /// overlap 17 over four images and five passes each, on the corrected sets, with the prompt walked as steps on a plan that
    /// held 269 card experts a routed block: cosine 0.9797, max |delta| 4.61, overlap 15.
    /// PIN(2026-12-18, re-pinned): the product path is now the load's prompt pass on a plan that reserves the pass's 384 rows
    /// (263 card experts a block), and its logits moved: worst 1 - cosine 2.093e-2 (tall, pass 0; the next is 1.075e-2, small,
    /// pass 0), worst max |delta| 3.177, least overlap 17. The cause is arithmetic, not a defect: the same rows, routes free,
    /// measured one variable at a time on this tree (`--rows`/`--plan-rows` arms of this gate, ws, 2026-12-18): the first pin's
    /// load (a plan of one row, steps) reads 1.356e-2 / 3.072 / 17 again to four digits, so the other changes since the first pin
    /// (the relu2 flush, the MXFP4 host leg, the drafts' GDP kernels, the image rows' overlay point) move nothing here; the plan
    /// with the pass's reserve, still walked as steps (6 experts a block go from the card to the host), reads 1.811e-2 / 3.273 /
    /// 17; the pass over that plan reads 2.093e-2 / 3.177 / 17 (the card's GEMM against its gemv and the host union over a
    /// unit's columns move the router's near-tie rows, as `gate_mistral5_real`'s `GDP_STATE_REL` says). The free routes make
    /// this arm's worst value one image's one pass (tall, pass 0, in every arm), which a different rounding moves by tens of
    /// percent. Each band is 1.5 times its distance from the perfect value: cosine 1 - 1.5 * 2.093e-2 = 0.9686, max |delta|
    /// 1.5 * 3.177 = 4.77, overlap 20 - 1.5 * 3 = 15.5, taken as 15 (the integer below). FAIL-first, measured on the small image
    /// against this band: no rows reads 1 - cosine 4.176e-1, max |delta| 14.86, overlap 8 (red on all three); the rows one
    /// position late read 7.111e-2, 4.526, 16 (red on cosine, 2.3 times its limit, not on the other two). This arm bounds the
    /// product path's distance from the reference; the forced arms carry the placement's.
    const OWN_ROWS: Bands = Bands {
        cosine_min: 0.9686,
        max_abs: 4.77,
        top20_min: 15,
    };
    /// A top-1 is judged where the reference's gap is above this (`gate_mistral5_real`'s).
    const TOP1_GAP: f64 = 0.36;

    /// `(vit tap, card tap, per-patch)` of the tower's taps the reference holds for every image, in chain order.
    const WHOLE: [(&str, &str, bool); 2] =
        [("patch_embed", "embed", true), ("ln_pre", "pre_ln", true)];
    const TAIL: [(&str, &str, bool); 3] = [
        ("pre_norm", "merger.norm", true),
        ("merged", "merger", false),
        ("adapter", "proj", false),
    ];

    /// The index, in the tower's merge order, of the patch at row `y`, column `x` of a grid `w` patches wide.
    fn merge_index(y: usize, x: usize, w: usize) -> usize {
        ((y / 2) * (w / 2) + x / 2) * 4 + (y % 2) * 2 + x % 2
    }

    /// The reference's raster-order rows of `dim` values put in merge order.
    fn to_merge(raster: &[f32], dim: usize, (h, w): (usize, usize)) -> Result<Vec<f32>, GateError> {
        if raster.len() != h * w * dim {
            return Err(format!(
                "{} values for a {h}x{w} grid of rows of {dim}",
                raster.len()
            )
            .into());
        }
        let mut out = vec![0f32; raster.len()];
        for y in 0..h {
            for x in 0..w {
                let (src, dst) = ((y * w + x) * dim, merge_index(y, x, w) * dim);
                out[dst..dst + dim].copy_from_slice(&raster[src..src + dim]);
            }
        }
        Ok(out)
    }

    /// The rows the text model reads for one image: the `cols * rows` adapter rows in raster order with the `[IMG_BREAK]` row `brk`
    /// between the grid rows (not after the last: an `[IMG_END]` follows it, which keeps its own embedding).
    fn with_breaks(tokens: &[u16], brk: &[u16], (cols, rows): (usize, usize)) -> Vec<u16> {
        let dim = brk.len();
        let mut out = Vec::with_capacity(rows_of(cols, rows) * dim);
        for r in 0..rows {
            out.extend_from_slice(&tokens[r * cols * dim..(r + 1) * cols * dim]);
            if r + 1 < rows {
                out.extend_from_slice(brk);
            }
        }
        out
    }

    struct Img {
        name: &'static str,
        rgb: Rgb8,
        cols: usize,
        rows: usize,
    }

    fn read(path: &str) -> Result<Rgb8, GateError> {
        let at = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
        let bytes = std::fs::read(&at).map_err(|e| format!("{}: {e}", at.display()))?;
        Ok(Rgb8::from_png(&bytes)?)
    }

    /// The host half: the grid and the placement of each image's ids, and the host preprocessing against the reference's array.
    fn host(ck: &mut Checks, set: &TapSet) -> Result<Vec<Img>, GateError> {
        let tekken = image_prompt::tekken_of(Path::new(taps::REAL_MODEL))?;
        let tok = tekken.tokenizer()?;
        let tok = &tok;
        let mut out = Vec::new();
        for (name, path) in IMAGES {
            let p = set.prompt(name)?;
            let rgb = read(path)?;
            let want = p.ids("grid")?;
            let (cols, rows) = mc::grid(rgb.width, rgb.height);
            ck.line(
                &format!("{name}_grid"),
                want == [cols as u32, rows as u32],
                &format!(
                    "{}x{} -> {cols}x{rows} (reference {want:?})",
                    rgb.width, rgb.height
                ),
            );
            let ids = p.ids("prompt_ids")?;
            let found = mc::spans(&ids)?;
            let one = found.len() == 1;
            let s = found.first();
            let placed = one
                && s.is_some_and(|s| {
                    s.cols == cols
                        && s.rows == rows
                        && s.at.len() == rows_of(cols, rows)
                        && ids[s.at.end] == mc::ids(cols, rows)[s.at.len()]
                        && ids[s.at.clone()] == mc::ids(cols, rows)[..s.at.len()]
                        && ids.get(s.at.start.wrapping_sub(1)) == Some(&INST)
                        && ids.last() == Some(&END_INST)
                });
            ck.line(
                &format!("{name}_placement"),
                placed,
                &format!(
                    "{} ids, spans {:?} (want one: {cols}x{rows}, {} positions after [INST], [IMG_END] after them)",
                    ids.len(),
                    found.iter().map(|s| (s.at.clone(), s.cols, s.rows)).collect::<Vec<_>>(),
                    rows_of(cols, rows)
                ),
            );
            // The product's prompt: the file's template over the file's tekken, one user turn of the question and this image
            // (`shared/mistral5_image_prompt.rs`, what `generate_mistral5_image` runs), ids for ids.
            let rendered = image_prompt::image_prompt(tok, QUESTION, (cols, rows))?;
            ck.line(
                &format!("{name}_prompt_render"),
                rendered == ids,
                &match rendered.iter().zip(&ids).position(|(a, b)| a != b) {
                    None if rendered.len() == ids.len() => {
                        format!("{} ids, equal to the reference's", ids.len())
                    }
                    first => format!(
                        "{} ids rendered, {} in the reference, first difference at {:?}: rendered {:?} reference {:?}",
                        rendered.len(),
                        ids.len(),
                        first,
                        &rendered[..rendered.len().min(14)],
                        &ids[..ids.len().min(14)]
                    ),
                },
            );
            let (c, r, chw) = mc::normalized_chw(&rgb)?;
            let reference = p.f32s("image")?;
            let d = if chw.len() == reference.len() {
                max_abs(&chw, &reference)
            } else {
                f64::INFINITY
            };
            let flips = {
                let mine = mc::patches_of_chw(c, r, &chw)?.bf16;
                let theirs = mc::patches_of_chw(c, r, &reference)?.bf16;
                mine.iter().zip(&theirs).filter(|(a, b)| a != b).count()
            };
            ck.band(
                &format!("{name}_preproc"),
                "preproc_max_abs",
                d,
                PREPROC_MAX_ABS,
            );
            if name == "small" {
                let mut bgr = rgb.clone();
                for px in bgr.data.as_chunks_mut::<3>().0.iter_mut() {
                    px.swap(0, 2);
                }
                let (_, _, wrong) = mc::normalized_chw(&bgr)?;
                let by_channels = max_abs(&wrong, &reference);
                let restated: Vec<f32> = chw
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        let c = i / (chw.len() / 3);
                        (v * mc::STD[c] + mc::MEAN[c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
                    })
                    .collect();
                let by_stats = max_abs(&restated, &reference);
                for (what, got) in [("bgr", by_channels), ("imagenet_stats", by_stats)] {
                    ck.line(
                        &format!("failfirst_host_{what}"),
                        got > HOST_MUTANT_MIN * PREPROC_MAX_ABS,
                        &format!(
                            "max |delta| {got:.3e} against the reference's array (red above {:.1e})",
                            HOST_MUTANT_MIN * PREPROC_MAX_ABS
                        ),
                    );
                }
            }
            println!(
                "{name}_preproc: {} values, {flips} bf16 patch values differ from the reference's (information)",
                chw.len()
            );
            out.push(Img {
                name,
                rgb,
                cols,
                rows,
            });
        }
        Ok(out)
    }

    /// The tap names a block of the set holds.
    fn block_taps(p: &Prompt, n_layer: usize) -> Vec<usize> {
        (0..n_layer)
            .filter(|b| p.has(&format!("blk.{b}")))
            .collect()
    }

    /// The small image's clean taps, their nudged twins and the projector's forced step, kept for the mutants' comparison.
    struct Small {
        got: HashMap<String, Vec<u16>>,
        nudged: HashMap<String, Vec<u16>>,
        tail: Vec<u16>,
        tail_nudged: Vec<u16>,
        /// The reference's last block output, which a defect of the projector alone leaves as it is.
        last_ref: Vec<f32>,
        grid: (usize, usize),
        blocks: Vec<usize>,
    }

    /// `(vit tap, card tap, per-patch)` of the whole chain: [`WHOLE`], each block tapped, [`TAIL`].
    fn tap_names(blocks: &[usize]) -> Vec<(String, String, bool)> {
        let own = |&(vit, card, per): &(&str, &str, bool)| (vit.to_string(), card.to_string(), per);
        let mut out: Vec<(String, String, bool)> = WHOLE.iter().map(own).collect();
        out.extend(
            blocks
                .iter()
                .map(|b| (format!("blk.{b}"), format!("blk{b}"), true)),
        );
        out.extend(TAIL.iter().map(own));
        out
    }

    /// Phase 1: the tower on the card; the rows of each image (the host-preprocessed one) kept for phase 2.
    fn tower(ck: &mut Checks, set: &TapSet, imgs: &[Img]) -> Result<Vec<Vec<u16>>, GateError> {
        let folder = Path::new(taps::REAL_MODEL);
        let params: serde_json::Value = serde_json::from_slice(
            &std::fs::read(folder.join("params.json")).map_err(|e| format!("params.json: {e}"))?,
        )
        .map_err(|e| format!("params.json: {e}"))?;
        let hp = consolidated::hparams(&params)?;
        let src = Consolidated::open(folder, &hp)?;
        let (ctx, stream) = bloomery_gpu::capsync::fresh_stream(0)?;
        let limits = hp.default_limits()?;
        let t = Instant::now();
        let mut enc = Encoder::load_from(&ctx, &stream, hp.clone(), &src, limits)?;
        println!(
            "tower: {} blocks loaded from the consolidated folder in {:.1} s; weights {} B (card::weights {} B), activations {} B at {} tokens",
            hp.n_layer,
            t.elapsed().as_secs_f64(),
            enc.weight_bytes(),
            bloomery_gpu_vision::pixtral::weight_bytes_of(&hp),
            enc.scratch_bytes(),
            limits.max()
        );
        ck.line(
            "tower_bytes",
            enc.weight_bytes() == bloomery_gpu_vision::pixtral::weight_bytes_of(&hp),
            &format!("{} B on the card", enc.weight_bytes()),
        );
        let mut kept = Vec::new();
        let mut small: Option<Small> = None;
        for img in imgs {
            let p = set.prompt(img.name)?;
            let chw = p.f32s("image")?;
            let patches = mc::patches_of_chw(img.cols, img.rows, &chw)?;
            let grid = (patches.n_vit_h, patches.n_vit_w);
            let blocks = block_taps(&p, hp.n_layer);
            let mut want: HashSet<String> = HashSet::new();
            for (_, card, _) in WHOLE.iter().chain(TAIL.iter()) {
                want.insert((*card).to_string());
            }
            for &b in &blocks {
                want.insert(format!("blk{b}"));
            }
            let mut sink = Collect::new(want);
            let rows = {
                let r = enc.encode_tapped(&patches, &mut sink)?;
                stream.synchronize()?;
                r.rows.buf().to_host_vec(&stream)?
            };
            // The same encode with one patch value in sixteen nudged by an ulp: the network's sensitivity at each tap.
            let mut nudge_in = patches.clone();
            nudge_in.bf16 = nudged(&patches.bf16);
            let mut nsink = sink.again();
            {
                let r = enc.encode_tapped(&nudge_in, &mut nsink)?;
                stream.synchronize()?;
                let _ = r.rows.buf().to_host_vec(&stream)?;
            }
            let compare = |ck: &mut Checks,
                           vit: &str,
                           card: &str,
                           per_patch: bool|
             -> Result<(), GateError> {
                let reference = p.f32s(vit)?;
                let reference = if per_patch {
                    to_merge(&reference, hp.dim, grid)?
                } else {
                    reference
                };
                let ours = sink
                    .got
                    .get(card)
                    .ok_or_else(|| format!("tap {card} was not taken"))?;
                let s = sens(&nsink.got[card], ours);
                let f = floor(&reference);
                let ok = band_check(K_TAP, img.name, vit, ours, &reference, 0.0, f, Some(s));
                ck.max("tower_tap_ratio", dist(ours, &reference).rms_rel / f.max(s));
                ck.clauses += 1;
                ck.failed += usize::from(!ok);
                Ok(())
            };
            for (vit, card, per_patch) in WHOLE {
                compare(ck, vit, card, per_patch)?;
            }
            for &b in &blocks {
                compare(ck, &format!("blk.{b}"), &format!("blk{b}"), true)?;
            }
            for (vit, card, per_patch) in TAIL {
                compare(ck, vit, card, per_patch)?;
            }
            // The projector alone from the reference's last block output: a step with no chain noise in front of it, whose control
            // is its own sensitivity (the same step on an input with one value in sixteen nudged by an ulp).
            let last = to_bf16(&to_merge(
                &p.f32s(&format!("blk.{}", hp.n_layer - 1))?,
                hp.dim,
                grid,
            )?);
            let (tail, _) = enc.forced_tail(grid, &last)?;
            let (tail_nudged, _) = enc.forced_tail(grid, &nudged(&last))?;
            let adapter = p.f32s("adapter")?;
            let ok = band_check(
                K_TAP,
                img.name,
                "forced tail adapter",
                &tail,
                &adapter,
                0.0,
                floor(&adapter),
                Some(sens(&tail_nudged, &tail)),
            );
            ck.clauses += 1;
            ck.failed += usize::from(!ok);
            ck.max(
                "tower_tap_ratio",
                dist(&tail, &adapter).rms_rel / floor(&adapter).max(sens(&tail_nudged, &tail)),
            );
            // The rows the text model reads: the adapter's rows, the break row between two grid rows, bit for bit.
            let proj = &sink.got["proj"];
            let brk: Vec<u16> = p.f32s("img_break")?.iter().map(|&v| f32_bf16(v)).collect();
            let exact = rows == with_breaks(proj, &brk, (img.cols, img.rows));
            ck.line(
                &format!("{}_rows", img.name),
                exact,
                &format!("{} rows: the adapter's tokens and the [IMG_BREAK] row between grid rows, bit for bit", rows_of(img.cols, img.rows)),
            );
            if img.name == "small" {
                small = Some(Small {
                    got: sink.got.clone(),
                    nudged: nsink.got.clone(),
                    tail,
                    tail_nudged,
                    last_ref: p.f32s(&format!("blk.{}", hp.n_layer - 1))?,
                    grid,
                    blocks: blocks.clone(),
                });
            }
            // The host-preprocessed image through the same tower: its adapter rows against the reference's.
            let host_patches = mc::preprocess(&img.rgb)?;
            let host_rows = {
                let r = enc.encode(&host_patches)?;
                stream.synchronize()?;
                r.rows.buf().to_host_vec(&stream)?
            };
            let mut host_proj: Vec<u16> = Vec::with_capacity(img.rows * img.cols * DIM);
            for r in 0..img.rows {
                for c in 0..img.cols {
                    host_proj
                        .extend_from_slice(&host_rows[(r * (img.cols + 1) + c) * DIM..][..DIM]);
                }
            }
            let want = p.f32s("adapter")?;
            let ok = band_check(
                K_TAP,
                img.name,
                "host preproc adapter",
                &host_proj,
                &want,
                0.0,
                floor(&want),
                Some(sens(&nsink.got["proj"], proj)),
            );
            ck.clauses += 1;
            ck.failed += usize::from(!ok);
            kept.push(host_rows);
        }
        // FAIL-first: the reference tower with one defect each must be farther from the card's clean taps than their controls allow,
        // at the tap where the defect first shows (the larger ratio of the chain's taps and, for a defect in the projector, the
        // projector's step from the reference's last block).
        let small = small.ok_or("the small image is not in the set")?;
        let names = tap_names(&small.blocks);
        for (mutant, judged) in [
            (taps::VIS_MUT_PATCH_ORDER, true),
            (taps::VIS_MUT_ROPE_SWAP, true),
            (taps::VIS_MUT_MERGE_ORDER, true),
            (taps::VIS_MUT_NO_PRE_NORM, true),
            (taps::VIS_MUT_NORM_EPS_BIG, true),
            (taps::VIS_MUT_NORM_EPS, false),
        ] {
            let set_m = TapSet::named(&taps::VISION_TAPS, mutant)?;
            let m = set_m.prompt("small")?;
            let (mut best, mut at) = (0.0f64, String::new());
            for (vit, card, per_patch) in &names {
                let wrong = m.f32s(vit)?;
                let wrong = if *per_patch {
                    to_merge(&wrong, hp.dim, small.grid)?
                } else {
                    wrong
                };
                let ours = &small.got[card];
                let ratio =
                    dist(ours, &wrong).rms_rel / floor(&wrong).max(sens(&small.nudged[card], ours));
                if ratio > best {
                    (best, at) = (ratio, vit.clone());
                }
            }
            // A defect that leaves the last block's output as the reference's has its own instrument: the projector's step from that
            // output, whose control is the step's sensitivity alone. A defect in the chain does not (the same step would read the
            // chain's noise as the defect).
            if m.f32s(&format!("blk.{}", hp.n_layer - 1))? == small.last_ref {
                let wrong = m.f32s("adapter")?;
                let ratio = dist(&small.tail, &wrong).rms_rel
                    / floor(&wrong).max(sens(&small.tail_nudged, &small.tail));
                if ratio > best {
                    (best, at) = (ratio, "forced tail adapter".to_string());
                }
            }
            let name = &mutant["ref_mistral5_vision_mut_".len()..];
            if judged {
                ck.max("mutant_min_ratio_inv", 1.0 / best);
                ck.line(
                    &format!("failfirst_{name}"),
                    best > K_TAP,
                    &format!("{best:.1} times the controls at {at} from the defective reference (red above {K_TAP})"),
                );
            } else {
                println!(
                    "{name} (information, not judged): {best:.2} times the controls at {at}, inside the {K_TAP} the gate refuses above: one decade of epsilon is at the edge of what bf16 shows"
                );
            }
        }
        drop(enc);
        stream.synchronize()?;
        Ok(kept)
    }

    /// What one pass left: the logits and the argmax.
    struct Seen {
        logits: Vec<f32>,
        argmax: u32,
    }

    /// `(plan rows, load rows)` from the arguments after the file: `--plan-rows N` (the pass's rows the plan reserves room for) and
    /// `--rows N` (the rows the load's passes take; 1 walks a prompt as steps), each [`PASS_ROWS`] unless given. One variable at
    /// a time attributes a distance to the plan or to the pass (the PIN comment of [`OWN_ROWS`]); a run with other than the
    /// defaults is not the product's, and says so in its first line.
    fn arms(rest: &[String]) -> Result<(usize, usize), GateError> {
        let mut arms = (PASS_ROWS, PASS_ROWS);
        let mut args = rest.iter();
        while let Some(flag) = args.next() {
            let slot = match flag.as_str() {
                "--plan-rows" => &mut arms.0,
                "--rows" => &mut arms.1,
                other => return Err(format!("{NAME}: unknown argument {other}").into()),
            };
            *slot = args
                .next()
                .and_then(|v| v.parse().ok())
                .filter(|&n| n >= 1)
                .ok_or_else(|| format!("{NAME}: {flag} takes a number of rows, at least 1"))?;
        }
        Ok(arms)
    }

    fn open(file: &str, (plan_rows, rows): (usize, usize)) -> Result<GpuModel<Body>, GateError> {
        let header = gguf::Split::open(file).map_err(|e| format!("open {file}: {e}"))?;
        let mut inputs = model::arch::mistral5::place::plan_inputs(&header, plan_rows)?;
        inputs.room = workstation::host_available_read()?;
        let machine = workstation::plan_on(gate_card::room()?, inputs.model.layers);
        let plan = inputs.plan(&machine, CTX as u64, &PlanLevers::default())?;
        let host = bloomery_levers::at_main(&[])?.host();
        let model = Body::open_placed(header, (&plan, &inputs), 0, host, (CTX, rows))?;
        println!("model: card experts a block {:?}", plan.n_l);
        Ok(model)
    }

    /// The image prompt `ids` with `rows` at `at` (none: the ids' own embeddings), then the steps that feed `fed`.
    fn walk(
        model: &mut GpuModel<Body>,
        (ids, fed): (&[u32], &[u32]),
        spliced: Option<(std::ops::Range<usize>, &[u16])>,
    ) -> Result<Vec<Seen>, GateError> {
        model.reset()?;
        let argmax = match spliced {
            Some((at, rows)) => Body::prefill_media(model, ids, &[MediaSpan { at, rows }])?,
            None => Body::prompt(model, ids)?,
        };
        let mut out = vec![Seen {
            logits: model.logits()?,
            argmax,
        }];
        for k in 1..PASSES.min(fed.len() + 1) {
            let argmax = model.step(&[fed[k - 1]])?;
            out.push(Seen {
                logits: model.logits()?,
                argmax,
            });
        }
        Ok(out)
    }

    /// Prompt id `id` at position `t` as one step, the span's row in place of its embedding where `t` is inside the span (a
    /// placed load's one-id call is its step: [`Body::prompt`]).
    fn step_at(
        model: &mut GpuModel<Body>,
        (t, id): (usize, u32),
        spliced: &Option<(std::ops::Range<usize>, &[u16])>,
    ) -> Result<u32, GateError> {
        match spliced {
            Some((at, rows)) if at.contains(&t) => {
                let row = &rows[(t - at.start) * DIM..(t - at.start + 1) * DIM];
                Ok(Body::prefill_media(
                    model,
                    &[id],
                    &[MediaSpan {
                        at: 0..1,
                        rows: row,
                    }],
                )?)
            }
            _ => Ok(model.step(&[id])?),
        }
    }

    /// [`walk`] with the prompt fed one id at a time, a step each: the arithmetic of the walk before the prompt pass, on the same
    /// rows and with free routes.
    fn walk_steps(
        model: &mut GpuModel<Body>,
        (ids, fed): (&[u32], &[u32]),
        spliced: Option<(std::ops::Range<usize>, &[u16])>,
    ) -> Result<Vec<Seen>, GateError> {
        model.reset()?;
        let mut argmax = 0;
        for (t, &id) in ids.iter().enumerate() {
            argmax = step_at(model, (t, id), &spliced)?;
        }
        let mut out = vec![Seen {
            logits: model.logits()?,
            argmax,
        }];
        for k in 1..PASSES.min(fed.len() + 1) {
            let argmax = model.step(&[fed[k - 1]])?;
            out.push(Seen {
                logits: model.logits()?,
                argmax,
            });
        }
        Ok(out)
    }

    /// The model's `E` blocks and sublayers, for the forced routes.
    struct Layout {
        blocks: usize,
        moe: Vec<(usize, usize)>,
        sublayers: usize,
    }

    fn layout(file: &str) -> Result<Layout, GateError> {
        let header = gguf::Split::open(file).map_err(|e| format!("open {file}: {e}"))?;
        let hp = Hparams::read(&header).map_err(|e| format!("{NAME}: header: {e}"))?;
        let blocks = hp.layout.blocks();
        Ok(Layout {
            blocks: blocks.len(),
            moe: blocks
                .iter()
                .enumerate()
                .filter(|(_, b)| b.ffn == Ffn::Moe)
                .map(|(i, b)| {
                    b.ffn_at
                        .map(|s| (i, s))
                        .ok_or("an E block with no FFN index")
                })
                .collect::<Result<_, _>>()?,
            sublayers: hp.layout.sublayers(),
        })
    }

    /// Pass `k`'s route row `t` of the reference `p`, written as the taps' forced rows (`[blocks][N_USED]`), and handed to the
    /// model for its next step.
    fn force(
        model: &mut GpuModel<Body>,
        lay: &Layout,
        p: &Prompt,
        (k, t): (usize, usize),
    ) -> Result<(Vec<u32>, Vec<f32>), GateError> {
        let (mut ids, mut w) = (
            vec![0u32; lay.blocks * N_USED],
            vec![0f32; lay.blocks * N_USED],
        );
        for &(b, sub) in &lay.moe {
            let want_ids = p.ids(&format!("pass{k}.router_ids.{sub}"))?;
            let want_w = p.f32s(&format!("pass{k}.router_w.{sub}"))?;
            let span = t * N_USED..(t + 1) * N_USED;
            if want_ids.len() < span.end || want_w.len() < span.end {
                return Err(format!("pass{k} sublayer {sub}: no route row {t}").into());
            }
            ids[b * N_USED..(b + 1) * N_USED].copy_from_slice(&want_ids[span.clone()]);
            w[b * N_USED..(b + 1) * N_USED].copy_from_slice(&want_w[span]);
        }
        let (gpu, _, body) = model.body_parts(NAME)?;
        body.taps_mut()?.force(gpu.stream(), &ids, &w)?;
        Ok((ids, w))
    }

    /// Whether every `E` block's experts of the call that just ran read the rows `force` wrote, ids and weights bit for bit
    /// (the taps hold the routes as the experts read them).
    fn routes_read(
        model: &GpuModel<Body>,
        lay: &Layout,
        (ids, w): (&[u32], &[f32]),
    ) -> Result<bool, GateError> {
        let taps = model.body(NAME)?.read_taps(model.gpu().stream())?;
        Ok(lay.moe.iter().all(|&(b, _)| {
            let at = b * N_USED..(b + 1) * N_USED;
            taps.ids[at.clone()] == ids[at.clone()]
                && taps.weights[at.clone()]
                    .iter()
                    .zip(&w[at])
                    .all(|(a, c)| a.to_bits() == c.to_bits())
        }))
    }

    /// What a forced walk's taps showed: the calls walked and the first whose experts did not read the forced rows.
    struct Forcing {
        calls: usize,
        unforced: Vec<usize>,
    }

    /// The `{label}_routes_forced` clause: every call of the walk read the forced rows. A walk that reaches a position through
    /// a path that does not read them (a prompt pass) is red here, where the logit bands could not tell: they are 1.5 times
    /// what the walk measured.
    fn forced_clause(ck: &mut Checks, label: &str, f: &Forcing) {
        ck.line(
            &format!("{label}_routes_forced"),
            f.unforced.is_empty(),
            &format!(
                "the experts read the forced rows at {} of {} calls (first call that did not: {:?})",
                f.calls - f.unforced.len(),
                f.calls,
                f.unforced.first()
            ),
        );
    }

    /// [`walk`] with the reference's routes forced at every row of every pass, the image rows spliced one position at a time (a
    /// forced route is set for one row, so the prompt is fed row by row, as `gate_mistral5_real`'s forced walk does), and the
    /// taps read after every call ([`Forcing`]).
    fn walk_forced(
        model: &mut GpuModel<Body>,
        lay: &Layout,
        p: &Prompt,
        (ids, fed): (&[u32], &[u32]),
        spliced: Option<(std::ops::Range<usize>, &[u16])>,
    ) -> Result<(Vec<Seen>, Forcing), GateError> {
        model.reset()?;
        let mut forcing = Forcing {
            calls: 0,
            unforced: Vec::new(),
        };
        let mut argmax = 0;
        for (t, &id) in ids.iter().enumerate() {
            let want = force(model, lay, p, (0, t))?;
            argmax = step_at(model, (t, id), &spliced)?;
            if !routes_read(model, lay, (&want.0, &want.1))? {
                forcing.unforced.push(t);
            }
            forcing.calls += 1;
        }
        let mut out = vec![Seen {
            logits: model.logits()?,
            argmax,
        }];
        for k in 1..PASSES.min(fed.len() + 1) {
            let want = force(model, lay, p, (k, 0))?;
            let argmax = model.step(&[fed[k - 1]])?;
            if !routes_read(model, lay, (&want.0, &want.1))? {
                forcing.unforced.push(ids.len() + k - 1);
            }
            forcing.calls += 1;
            out.push(Seen {
                logits: model.logits()?,
                argmax,
            });
        }
        Ok((out, forcing))
    }

    /// Every logit clause of one walk against the reference `p`; the number of red clauses.
    fn judge(
        ck: &mut Checks,
        (name, class): (&str, &str),
        p: &Prompt,
        seen: &[Seen],
        (b, record): (&Bands, bool),
    ) -> Result<usize, GateError> {
        let greedy = p.ids("gen_ids")?;
        let mut red = 0;
        for (k, s) in seen.iter().enumerate() {
            let at = format!("{name}_pass{k}");
            let want = p.f32s(&format!("pass{k}.logits"))?;
            let cos = cosine(&s.logits, &want);
            let dmax = max_abs(&s.logits, &want);
            let (mine, theirs) = (top20(&s.logits), p.i32s(&format!("pass{k}.top20_ids"))?);
            let tv = p.f32s(&format!("pass{k}.top20_val"))?;
            let gap = f64::from(tv[0] - tv[1]);
            let overlap = mine.iter().filter(|i| theirs.contains(i)).count();
            let clauses = [
                (
                    "logit_cosine",
                    cos >= b.cosine_min,
                    format!("{cos:.6} (at least {})", b.cosine_min),
                ),
                (
                    "logit_max_abs",
                    dmax <= b.max_abs,
                    format!("{dmax:.3e} (band {})", b.max_abs),
                ),
                (
                    "top1",
                    mine[0] == theirs[0] || gap <= TOP1_GAP,
                    format!(
                        "own {} reference {} (reference gap {gap:.3}; judged above {TOP1_GAP})",
                        mine[0], theirs[0]
                    ),
                ),
                (
                    "top20",
                    overlap >= b.top20_min,
                    format!("{overlap} of 20 (at least {})", b.top20_min),
                ),
                (
                    "greedy",
                    greedy.get(k) == Some(&s.argmax),
                    format!("own {} reference {:?}", s.argmax, greedy.get(k)),
                ),
            ];
            ck.max(&format!("{class}_1-cosine"), 1.0 - cos);
            ck.max(&format!("{class}_logit_max_abs"), dmax);
            ck.max(&format!("{class}_top20_missing"), (20 - overlap) as f64);
            for (clause, pass, detail) in clauses {
                if !pass {
                    red += 1;
                }
                if record {
                    ck.line(&format!("{at}_{clause}"), pass, &detail);
                } else {
                    println!(
                        "  {at}_{clause}: {detail} {}",
                        if pass { "ok" } else { "red" }
                    );
                }
            }
        }
        Ok(red)
    }

    /// Phase 2: the placed model with each image prompt, and the two placements that must be red.
    fn model_phase(
        ck: &mut Checks,
        file: &str,
        set: &TapSet,
        (imgs, rows): (&[Img], &[Vec<u16>]),
        arms: (usize, usize),
    ) -> Result<(), GateError> {
        let t = Instant::now();
        let lay = layout(file)?;
        if arms != (PASS_ROWS, PASS_ROWS) {
            println!(
                "model: an attribution arm, not the product's load: the plan reserves {} rows, the load's passes take {}",
                arms.0, arms.1
            );
        }
        let mut model = open(file, arms)?;
        println!(
            "model: placed in {:.1} s, resident {} bytes, ctx {CTX}",
            t.elapsed().as_secs_f64(),
            model.resident_bytes()
        );
        // The product path: the card tower's rows, the model's own routes.
        for (img, rows) in imgs.iter().zip(rows) {
            let p = set.prompt(img.name)?;
            let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
            let span = mc::spans(&ids)?.remove(0);
            let t = Instant::now();
            let seen = walk(&mut model, (&ids, &fed), Some((span.at, rows.as_slice())))?;
            println!(
                "{}_own: {} ids walked in {:.2} s",
                img.name,
                ids.len(),
                t.elapsed().as_secs_f64()
            );
            judge(
                ck,
                (&format!("{}_own", img.name), "own"),
                &p,
                &seen,
                (&OWN_ROWS, true),
            )?;
        }
        // The same rows and free routes with the prompt fed as steps, the walk the product took before the prompt pass: what
        // the pass's arithmetic adds to the own arm's distance (information; the classes `own_steps_*` of the summary).
        for (img, rows) in imgs.iter().zip(rows) {
            let p = set.prompt(img.name)?;
            let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
            let span = mc::spans(&ids)?.remove(0);
            let t = Instant::now();
            let seen = walk_steps(&mut model, (&ids, &fed), Some((span.at, rows.as_slice())))?;
            println!(
                "{}_own_steps: {} ids walked in {:.2} s",
                img.name,
                ids.len(),
                t.elapsed().as_secs_f64()
            );
            judge(
                ck,
                (&format!("{}_own_steps", img.name), "own_steps"),
                &p,
                &seen,
                (&OWN_ROWS, false),
            )?;
        }
        // The own arm's placements on the small image: the rows one position late and no rows, each of which must turn a logit
        // clause red.
        {
            let k = imgs
                .iter()
                .position(|i| i.name == "small")
                .ok_or("no small image")?;
            let p = set.prompt("small")?;
            let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
            let span = mc::spans(&ids)?.remove(0);
            let own = rows[k].as_slice();
            let late = span.at.start + 1..span.at.end + 1;
            for (label, spliced) in [("rows_one_late", Some((late, own))), ("no_rows", None)] {
                let seen = walk(&mut model, (&ids, &fed), spliced)?;
                let red = judge(
                    ck,
                    (&format!("failfirst_own_{label}"), &format!("own_{label}")),
                    &p,
                    &seen,
                    (&OWN_ROWS, false),
                )?;
                ck.line(
                    &format!("failfirst_own_{label}"),
                    red > 0,
                    &format!(
                        "{red} red logit clauses over the {} passes (at least one required)",
                        seen.len()
                    ),
                );
            }
        }
        // The model and the placement alone: the reference's rows and routes.
        {
            let (gpu, _, body) = model.body_parts(NAME)?;
            body.arm_taps(gpu, (lay.sublayers, STREAMS), true)?;
            model.capture_step()?;
        }
        let off = TapSet::named(&taps::VISION_TAPS, taps::VISION_ACTS_OFF)?;
        let mut small = None;
        for img in imgs {
            let p = set.prompt(img.name)?;
            let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
            let span = mc::spans(&ids)?.remove(0);
            let brk = to_bf16(&p.f32s("img_break")?);
            let reference = with_breaks(&to_bf16(&p.f32s("adapter")?), &brk, (img.cols, img.rows));
            let t = Instant::now();
            let (seen, forcing) = walk_forced(
                &mut model,
                &lay,
                &p,
                (&ids, &fed),
                Some((span.at.clone(), reference.as_slice())),
            )?;
            println!(
                "{}_forced: {} ids walked in {:.2} s",
                img.name,
                ids.len(),
                t.elapsed().as_secs_f64()
            );
            forced_clause(ck, &format!("{}_forced", img.name), &forcing);
            judge(
                ck,
                (&format!("{}_forced", img.name), "forced"),
                &p,
                &seen,
                (&FORCED, true),
            )?;
            // The same walk against the reference with the activation quantization off, with its own routes and ids.
            let p_off = off.prompt(img.name)?;
            let (ids_off, fed_off) = (p_off.ids("prompt_ids")?, p_off.ids("gen_ids")?);
            ck.line(
                &format!("{}_acts_off_same_prompt", img.name),
                ids_off == ids,
                "the acts-off set holds the same prompt ids",
            );
            let (seen, forcing) = walk_forced(
                &mut model,
                &lay,
                &p_off,
                (&ids_off, &fed_off),
                Some((span.at.clone(), reference.as_slice())),
            )?;
            forced_clause(ck, &format!("{}_forced_off", img.name), &forcing);
            judge(
                ck,
                (&format!("{}_forced_off", img.name), "forced_off"),
                &p_off,
                &seen,
                (&FORCED_OFF, true),
            )?;
            if img.name == "small" {
                small = Some(([(p, fed), (p_off, fed_off)], ids, span.at, reference));
            }
        }
        // FAIL-first on the placement, on the small image with the reference's routes: the rows one position late, and no rows.
        let (sets, ids, at, reference) = small.ok_or("no small image")?;
        // The walk's own guard: a prompt pass on taps armed forced would take the router's routes where the walk asks for the
        // forced rows, so it is refused by name.
        if arms.1 > 1 {
            model.reset()?;
            let said = match Body::prompt(&mut model, &ids[..2]) {
                Err(e) => e.to_string(),
                Ok(_) => String::from("walked"),
            };
            ck.line(
                "failfirst_pass_on_forced_taps_refused",
                said.contains("armed forced"),
                &format!("a two-id prompt pass on the forced taps: {said}"),
            );
        } else {
            println!(
                "failfirst_pass_on_forced_taps_refused: not run (a load of one-row passes has no pass to refuse)"
            );
        }
        for (label, spliced) in [
            (
                "rows_one_late",
                Some((at.start + 1..at.end + 1, reference.as_slice())),
            ),
            ("no_rows", None),
        ] {
            // Against the reference with its activation quantization on and off, each under its band: the logits' cosine red.
            for ((p, fed), (tag, bands)) in sets.iter().zip([("", &FORCED), ("_off", &FORCED_OFF)])
            {
                let name = format!("failfirst_{label}{tag}");
                let (seen, forcing) =
                    walk_forced(&mut model, &lay, p, (&ids, fed), spliced.clone())?;
                forced_clause(ck, &format!("{name}_walk"), &forcing);
                let red = judge(
                    ck,
                    (&name, &format!("{label}{tag}")),
                    p,
                    &seen,
                    (bands, false),
                )?;
                let mut worst = 1.0f64;
                for (k, s) in seen.iter().enumerate() {
                    worst = worst.min(cosine(&s.logits, &p.f32s(&format!("pass{k}.logits"))?));
                }
                ck.line(
                    &name,
                    worst < bands.cosine_min,
                    &format!(
                        "worst cosine {worst:.6} under {} red; {red} red logit clauses over the {} passes",
                        bands.cosine_min,
                        seen.len()
                    ),
                );
            }
        }
        Ok(())
    }

    pub fn run() -> Result<(), GateError> {
        let t0 = Instant::now();
        let args: Vec<String> = std::env::args().collect();
        let arg = args.get(1).ok_or(
            "usage: gate_mistral5_vision <the real folder written as one .gguf> [--plan-rows N] [--rows N] | --tower-only",
        )?;
        let arms = arms(&args[2..])?;
        let set = TapSet::named(&taps::VISION_TAPS, taps::VISION)?;
        let mut ck = Checks::default();
        let imgs = host(&mut ck, &set)?;
        let rows = tower(&mut ck, &set, &imgs)?;
        if arg == "--tower-only" {
            println!(
                "{NAME}: the model phase was not run (--tower-only): placement of the rows in the prompt is unjudged"
            );
        } else {
            model_phase(&mut ck, arg, &set, (&imgs, &rows), arms)?;
        }
        ck.summary(t0.elapsed().as_secs_f64());
        if ck.failed == 0 {
            println!("{NAME}: PASS");
            Ok(())
        } else {
            Err(checks_failed())
        }
    }
}
