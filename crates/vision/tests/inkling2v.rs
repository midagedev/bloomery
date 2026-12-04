//! Inkling 2 Mini's vision host gates against what llama.cpp's mtmd (59b716523) dumped for the R0
//! sets (`just dump-ref-ivis`, sets under `$BLOOMERY_DATA`) and against the encoder file and the
//! MLX folder the tower's weights come from. Every test here reads files this crate does not
//! carry, so each is `#[ignore]`d and fails by name when its file is absent: run them with
//! `cargo test -p bloomery-vision --test inkling2v -- --ignored`.
//!
//! * preprocess: the canvas of every image of the set (padded, normalized) equals the oracle's
//!   `inp_raw` bit for bit in f32, and the patches are its bf16 rounding in merge order;
//! * chat ids: the ids the chat path gave the request are one image block of the prompt's pad
//!   expanded to the image's tokens;
//! * mmproj: the file's header reads and all 422 tensors are named at their shapes and types
//!   (`$BLOOMERY_INKLING2_MMPROJ`, else the profile's path);
//! * MLX: the folder holds the same 422 tensors under the names [`names::mlx_name`] gives, at the
//!   shapes of the file's (`$BLOOMERY_INKLING2_MLX`, the folder of `model.safetensors.index.json`).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use gguf::Gguf;
use refset::arch::inkling2::vis::{CHATIDS, MMPROJ, MMPROJ_SHA256, PREPROC};
use refset::clefvis::ClefvisSet;
use sha2::{Digest, Sha256};
use vision::Rgb8;
use vision::arch::inkling2v::hparams::MAX_PIXELS;
use vision::arch::inkling2v::{self, Hparams, Media, canvas, names, preprocess, tensors};
use vision::media::{MediaModel, expand_spans};
use vision::preprocess::{ChannelStats, f32_to_bf16};
use vision::size::{SizeRule, TokenLimits};

const PREPROC_SET: &str = "ref_inkling2_vis_preproc";
const CHATIDS_SET: &str = "ref_inkling2_vis_chatids_i1";
const IMAGES: [&str; 5] = [
    "vis-640x400",
    "pad-641x401",
    "rgba-320x200",
    "free-1280x720",
    "tall-70x1500",
];

fn image_png(name: &str) -> (Vec<u8>, String) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/ref/clefvis/images")
        .join(format!("{name}.png"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let sha = format!("{:x}", Sha256::digest(&bytes));
    (bytes, sha)
}

fn rule() -> SizeRule {
    SizeRule::new(20, 2, TokenLimits::new(1, 4096).expect("limits")).expect("rule")
}

/// The merge-order cut of a planar canvas, independent of `preprocess`: groups of 2×2 patches in
/// raster order, patches raster inside a group, channel, row, column inside a patch, rounded to
/// bf16.
fn cut(raw: &[f32], w: usize, h: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(raw.len());
    for gy in 0..h / 40 {
        for gx in 0..w / 40 {
            for dy in 0..2 {
                for dx in 0..2 {
                    for c in 0..3 {
                        for py in 0..20 {
                            let y = (gy * 2 + dy) * 20 + py;
                            let x0 = (gx * 2 + dx) * 20;
                            out.extend(
                                raw[(c * h + y) * w + x0..(c * h + y) * w + x0 + 20]
                                    .iter()
                                    .map(|&v| f32_to_bf16(v)),
                            );
                        }
                    }
                }
            }
        }
    }
    out
}

#[test]
#[ignore = "reads the oracle set (BLOOMERY_DATA)"]
fn inkling2v_preprocess_matches_the_oracle_set() {
    let dir = PREPROC.path(PREPROC_SET);
    let set = ClefvisSet::open(&dir, &PREPROC).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        set.projector.image_max_pixels,
        Some(MAX_PIXELS as u64),
        "the module's bound is not the set's"
    );
    let stats = ChannelStats::HALF;
    for name in IMAGES {
        let row = set.image(name).unwrap_or_else(|e| panic!("{e}"));
        let (png, sha) = image_png(name);
        assert_eq!(
            sha, row.png_sha256,
            "{name}: the committed image is not the one the set was dumped from"
        );
        let image = Rgb8::from_png(&png).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((image.width, image.height), (row.w, row.h), "{name}");
        // the decoded RGB8 is the one stb_image gave the oracle (the alpha of an RGBA dropped)
        assert_eq!(
            format!("{:x}", Sha256::digest(&image.data)),
            row.rgb8_sha256,
            "{name}: the decoded pixels are not the oracle's"
        );

        let (got, w_bar, h_bar) = canvas(&image, &rule(), &stats).expect("canvas");
        assert_eq!((w_bar, h_bar), (row.best_w, row.best_h), "{name}: the plan");
        let want = set.inp_raw(name).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(got.len(), want.len(), "{name}");
        let differ = got
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            differ,
            0,
            "{name}: {differ} of {} f32 values differ",
            got.len()
        );

        let patches = preprocess(&image, &rule(), &stats).expect("patches");
        assert_eq!(
            (patches.plan.n_llm_w, patches.plan.n_llm_h),
            (row.nx, row.ny),
            "{name}: the token grid"
        );
        let rounded = cut(&want, w_bar, h_bar);
        assert_eq!(patches.bf16.len(), rounded.len(), "{name}");
        let differ = patches
            .bf16
            .iter()
            .zip(&rounded)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(differ, 0, "{name}: {differ} bf16 patch values differ");
        let media = Media::new(rule(), stats)
            .prepare(&image)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(media.span_len, row.n_tokens, "{name}: span");
        println!(
            "inkling2v preprocess {name}: {}x{} -> {w_bar}x{h_bar}, {} tokens, {} f32 pixels bit-identical, {} bf16 patch values equal",
            row.w,
            row.h,
            row.n_tokens,
            got.len(),
            patches.bf16.len()
        );
    }
}

#[test]
#[ignore = "reads the oracle set (BLOOMERY_DATA)"]
fn inkling2v_chat_ids_are_one_expanded_pad() {
    let set =
        ClefvisSet::open(&CHATIDS.path(CHATIDS_SET), &CHATIDS).unwrap_or_else(|e| panic!("{e}"));
    let ids = set.ids().unwrap_or_else(|e| panic!("{e}"));
    let pad = inkling2v::media::IMAGE_PAD_ID;
    let first = ids.iter().position(|&t| t == pad).expect("a pad id");
    let n = ids.iter().filter(|&&t| t == pad).count();
    assert_eq!(
        ids[first..first + n].iter().filter(|&&t| t == pad).count(),
        n,
        "one run"
    );
    assert_eq!(
        ids[first - 1],
        inkling2v::media::CONTENT_IMAGE_ID,
        "the id ahead of the run"
    );
    let (png, _) = image_png("vis-640x400");
    let image = Rgb8::from_png(&png).expect("png");
    let tokens = Media::new(rule(), ChannelStats::HALF)
        .prepare(&image)
        .expect("prepare")
        .span_len;
    assert_eq!(tokens, n, "the span is the image's tokens");
    // the prompt the template writes has the one pad: expanding it gives the oracle's ids
    let prompt: Vec<u32> = ids[..first]
        .iter()
        .copied()
        .chain([pad])
        .chain(ids[first + n..].iter().copied())
        .collect();
    let got = expand_spans(&prompt, pad, &[tokens]).expect("expand");
    assert_eq!(got.ids, ids);
    assert_eq!(got.spans, vec![first..first + n]);
    println!(
        "inkling2v chat ids: {} ids, one run of {n} pad ids at {first}, expansion of the one-pad prompt equal",
        ids.len()
    );
}

fn mmproj_path() -> PathBuf {
    std::env::var_os("BLOOMERY_INKLING2_MMPROJ")
        .map_or_else(|| PathBuf::from(MMPROJ), PathBuf::from)
}

#[test]
#[ignore = "reads the Mini's mmproj file (BLOOMERY_INKLING2_MMPROJ)"]
fn inkling2v_the_real_mmproj_checks_all_422_rows() {
    let path = mmproj_path();
    let mut file = std::fs::File::open(&path).unwrap_or_else(|e| {
        panic!(
            "{}: {e} (set BLOOMERY_INKLING2_MMPROJ to the Mini's mmproj-BF16.gguf)",
            path.display()
        )
    });
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf).expect("read");
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    assert_eq!(
        format!("{:x}", hasher.finalize()),
        MMPROJ_SHA256,
        "{}: not the file the sets were dumped with",
        path.display()
    );
    let gguf = Gguf::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let hp = Hparams::read(&gguf).unwrap_or_else(|e| panic!("{e}"));
    let n = tensors::check(
        &hp,
        gguf.iter_tensors()
            .map(|t| (t.name.as_str(), t.dims.as_slice(), t.ty)),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(n, 422);
    assert_eq!(gguf.tensor_count(), 422);
    let limits = hp.default_limits().expect("limits");
    let (card, media) = vision::arch::open(&gguf, limits).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(card.weights, 639_324_160);
    assert_eq!(media.image_token(), Some(inkling2v::media::IMAGE_PAD_ID));
    println!(
        "inkling2v mmproj {}: sha256 {MMPROJ_SHA256}, {n} tensor rows checked at their names, shapes and types, card {} B weights + {} B scratch at {}..{} tokens",
        path.display(),
        card.weights,
        card.scratch,
        limits.min(),
        limits.max()
    );
}

/// `(dtype, shape)` of every `model.vision_tower.*` tensor of one safetensors header, found by
/// scanning for the names: an object holds no nested object, so the next `}` closes it.
fn vision_tensors(header: &str, into: &mut BTreeMap<String, (String, Vec<u64>)>) {
    const PREFIX: &str = "\"model.vision_tower.";
    for (at, _) in header.match_indices(PREFIX) {
        let name_start = at + 1;
        let name_end = name_start + header[name_start..].find('"').expect("a closing quote");
        let name = &header[name_start..name_end];
        let body_end = name_end + header[name_end..].find('}').expect("a closing brace");
        let body = &header[name_end..body_end];
        let dtype_at = body.find("\"dtype\":\"").expect("a dtype") + "\"dtype\":\"".len();
        let dtype = &body[dtype_at..dtype_at + body[dtype_at..].find('"').expect("a quote")];
        let shape_at = body.find("\"shape\":[").expect("a shape") + "\"shape\":[".len();
        let shape: Vec<u64> = body
            [shape_at..shape_at + body[shape_at..].find(']').expect("a bracket")]
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse().expect("a dimension"))
            .collect();
        into.insert(name.to_string(), (dtype.to_string(), shape));
    }
}

#[test]
#[ignore = "reads the Mini's MLX folder (BLOOMERY_INKLING2_MLX)"]
fn inkling2v_the_mlx_folder_holds_the_same_422_rows() {
    let root = PathBuf::from(std::env::var_os("BLOOMERY_INKLING2_MLX").unwrap_or_else(|| {
        panic!("set BLOOMERY_INKLING2_MLX to the Inkling 2 Mini MLX folder (model.safetensors.index.json)")
    }));
    let index = std::fs::read_to_string(root.join("model.safetensors.index.json"))
        .unwrap_or_else(|e| panic!("{}: {e}", root.display()));
    let mut shards = BTreeSet::new();
    for (at, _) in index.match_indices("\"model-") {
        let end = at + 1 + index[at + 1..].find('"').expect("a quote");
        shards.insert(index[at + 1..end].to_string());
    }
    assert!(!shards.is_empty(), "the index names no shard");
    let mut found = BTreeMap::new();
    for shard in &shards {
        let mut f =
            std::fs::File::open(root.join(shard)).unwrap_or_else(|e| panic!("{shard}: {e}"));
        let mut len = [0u8; 8];
        f.read_exact(&mut len).expect("the header length");
        let mut header = vec![0u8; u64::from_le_bytes(len) as usize];
        f.read_exact(&mut header).expect("the header");
        vision_tensors(
            &String::from_utf8(header).expect("a utf-8 header"),
            &mut found,
        );
    }

    let hp = Hparams {
        n_layer: 23,
        dim: 1024,
        n_head: 16,
        ff: 4096,
        patch: 20,
        merge: 2,
        out_dim: 2304,
        eps: 1e-5,
        stats: ChannelStats::HALF,
    };
    let table = tensors::expected(&hp);
    let mut mapped = BTreeSet::new();
    for row in &table {
        let mlx = names::mlx_name(&row.name).unwrap_or_else(|| panic!("{}: no MLX name", row.name));
        assert!(mapped.insert(mlx.clone()), "{mlx} twice");
        let (dtype, shape) = found
            .get(&mlx)
            .unwrap_or_else(|| panic!("{} -> {mlx}: not in the folder", row.name));
        assert_eq!(dtype, "BF16", "{mlx}");
        if row.name == names::patch_embd_weight() {
            // the file holds the kernel as a convolution [dim, 3, p, p], the folder as the linear
            // weight [dim, p·p·3] (row, column, channel): same values, one axis fewer
            assert_eq!(*shape, vec![1024, 1200], "{mlx}");
            assert_eq!(row.dims, vec![20, 20, 3, 1024], "{}", row.name);
        } else {
            let mut want = row.dims.clone();
            want.reverse();
            assert_eq!(*shape, want, "{} -> {mlx}", row.name);
        }
    }
    assert_eq!(mapped.len(), 422);
    let folder: BTreeSet<String> = found.keys().cloned().collect();
    assert_eq!(
        folder, mapped,
        "the folder's vision tensors are not the file's"
    );
    println!(
        "inkling2v MLX {}: {} shards, {} vision tensors, every one the mapped name of a file row at its shape",
        root.display(),
        shards.len(),
        folder.len()
    );
}
