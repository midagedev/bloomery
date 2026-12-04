//! `qwen3vl::media::preprocess` against mainline mtmd's own tower input: the `inp_raw` of a `dump_mtmd` preproc set
//! (`# clefvis preproc`, `<image>_inp_raw.0.f32`, channel-planar f32 after mtmd's decode, size plan, resize and
//! `(u8/255 - 0.5)/0.5`), value by value in bf16, for every image the set's manifest lists.
//!
//! Opt-in: the set is dumped on the box (`just dump-ref-clefvis ref_clefvis_preproc`) at a mainline tree that stretches an
//! image to the aligned size (171527522 or later; `PAD_NONE`, bicubic, round half to even), `$BLOOMERY_DATA/ref_clefvis_preproc`
//! or the directory `BLOOMERY_QWEN3VL_PREPROC_SET` names. With no set there, the test prints a `SKIP` line naming the path and
//! passes; a set that is there and differs fails by image name. The images are the PNGs of `tools/ref/clefvis/images`.
//!
//! The merge-order patch layout of the bf16 patches (`[patch][3 channels][16][16]`, patches in 2x2 merge groups) is
//! undone by [`at`], so the comparison reads mtmd's planar canvas at the pixel each patch value came from.

use std::path::{Path, PathBuf};

use vision::Rgb8;
use vision::arch::qwen3vl::media::preprocess;
use vision::preprocess::{Patches, f32_to_bf16};
use vision::size::{SizeRule, TokenLimits};

/// The patch value of channel `c` at pixel (`x`, `y`) of the aligned canvas.
fn at(p: &Patches, x: usize, y: usize, c: usize) -> u16 {
    let groups_per_row = p.n_vit_w / 2;
    let patch = ((y / 32) * groups_per_row + x / 32) * 4 + ((y / 16) % 2) * 2 + (x / 16) % 2;
    p.bf16[patch * 1536 + c * 256 + (y % 16) * 16 + x % 16]
}

fn set_dir() -> PathBuf {
    std::env::var_os("BLOOMERY_QWEN3VL_PREPROC_SET").map_or_else(
        || {
            let data = std::env::var_os("BLOOMERY_DATA")
                .map_or_else(|| PathBuf::from("/root/bloomery-data"), PathBuf::from);
            data.join("ref_clefvis_preproc")
        },
        PathBuf::from,
    )
}

/// The `# image` rows of a manifest as (name, best_w, best_h), by the columns its `# image columns` line names.
fn manifest_images(text: &str) -> Vec<(String, usize, usize)> {
    let mut cols: Vec<&str> = Vec::new();
    let mut rows = Vec::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "# image columns" => cols = f[1].split(' ').collect(),
            "# image" => {
                let col = |name: &str| {
                    let i = cols
                        .iter()
                        .position(|c| *c == name)
                        .unwrap_or_else(|| panic!("the manifest's # image columns name no {name}"));
                    f[1 + i]
                };
                rows.push((
                    col("name").to_owned(),
                    col("best_w").parse().expect("best_w"),
                    col("best_h").parse().expect("best_h"),
                ));
            }
            _ => {}
        }
    }
    rows
}

#[test]
fn our_preprocess_equals_mtmds_tower_input() {
    let dir = set_dir();
    let manifest = dir.join("MANIFEST.tsv");
    let Ok(text) = std::fs::read_to_string(&manifest) else {
        println!(
            "SKIP qwen3vl_mtmd_preproc: no preproc set at {} (dump it with `just dump-ref-clefvis ref_clefvis_preproc`, \
             or name its directory in BLOOMERY_QWEN3VL_PREPROC_SET)",
            manifest.display()
        );
        return;
    };
    assert!(
        text.contains("# clefvis\tpreproc"),
        "{} is not a preproc set",
        manifest.display()
    );
    let images_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/ref/clefvis/images");
    let rule = SizeRule::new(16, 2, TokenLimits::DEFAULT).expect("the Qwen3-VL size rule");
    let rows = manifest_images(&text);
    assert!(!rows.is_empty(), "{}: no # image rows", manifest.display());
    let mut bad = Vec::new();
    for (name, best_w, best_h) in &rows {
        let png = std::fs::read(images_dir.join(format!("{name}.png")))
            .unwrap_or_else(|e| panic!("{name}.png: {e}"));
        let img = Rgb8::from_png(&png).unwrap_or_else(|e| panic!("{name}.png: {e}"));
        let p = preprocess(&img, &rule).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (w, h) = (p.plan.best_w, p.plan.best_h);
        if (w, h) != (*best_w, *best_h) {
            println!("PIX {name}: ours plans {w}x{h}, mtmd's set says {best_w}x{best_h}");
            bad.push(name.clone());
            continue;
        }
        let raw = std::fs::read(dir.join(format!("{name}_inp_raw.0.f32")))
            .unwrap_or_else(|e| panic!("{name}_inp_raw.0.f32: {e}"));
        assert_eq!(
            raw.len(),
            3 * w * h * 4,
            "{name}: inp_raw is not {w}x{h}x3 f32"
        );
        let f = |i: usize| f32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().expect("4 bytes"));
        let mut differing = 0usize;
        for c in 0..3 {
            for y in 0..h {
                for x in 0..w {
                    if at(&p, x, y, c) != f32_to_bf16(f(c * w * h + y * w + x)) {
                        differing += 1;
                    }
                }
            }
        }
        println!(
            "PIX {name}: {}x{} -> {w}x{h} ({} tokens): {differing} of {} values differ",
            img.width,
            img.height,
            w * h / 1024,
            3 * w * h
        );
        if differing > 0 {
            bad.push(name.clone());
        }
    }
    assert!(
        bad.is_empty(),
        "our preprocess differs from mtmd's tower input on: {bad:?}"
    );
}
