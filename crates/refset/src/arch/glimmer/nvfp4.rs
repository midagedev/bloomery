//! The Muse Glimmer 1.5 NVFP4 oracle: the f32 forward of the vendor's ModelOpt NVFP4 folder, on the CPU, one decoder layer
//! dequantized at a time (`tools/ref/glimmer-nvfp4-oracle.py`, run by `tools/ref/glimmer-nvfp4-dump.sh`). Its sets are in
//! dump_ref's layout and carry mainline's tap names ([`super`]), so a gate reads them as it reads [`super::LCPP`]'s, with the
//! ids of `tools/ref/data/glimmer/<sequence>.full.ids`, which the reader holds a set's `# tokens` to id by id: each prompt
//! followed by the tokens llama.cpp continued it with (24 of its dump for a, b and c, 8 of its server for d), and for `e` the two
//! ids of a scan, which no prompt gives.
//!
//! A sequence is dumped in two arms, [`ARMS`]: `w4a16` keeps every activation f32, and `w4a4` puts the MLP's inputs through the
//! vendor's static-`input_scale` NVFP4 quantization (the form the checkpoint is calibrated for). A third arm, dynamic per-token
//! scales, is the oracle's own flag away and is not frozen. Every set holds `embd_norm`, `l_out-N` at every layer and
//! `result_norm` and `result_output` at the continuation's rows; [`OPTIONAL_TAPS`] are held at [`TAP_LAYERS`], the sliding layers
//! 0 to 2 and the first full one, and, on the real folder, at layers 36 to 41 as well, where the BOS position's `ffn_out` has the
//! smallest mean square of the stack and so the post norm's epsilon moves it most. [`FX`] holds the same sets of the oracle on
//! the profile's cut (`tools/fixture-cuts/glimmer-nvfp4.json`, layers 0 to 3), the fixture tier's.
//!
//! The sets are held to what each wrong graph moves: the sequence `e` (the BOS and one id) is the one whose layer-2 attention
//! output has the smallest mean square the cut's four layers give, so a post norm that reads 1e-5 where the graph has 1e-8
//! shows in `attn_post_norm-2` by 4.9e-3 of its row; `d` is the only context past the 2,048-position window; rope on the full
//! layers moves every tap from layer 3 on. `tools/ref/glimmer-mutants.py` runs each wrong graph and states what it moved.

use super::{ARCH, HIDDEN, LAYERS, VOCAB, check_ids};
use crate::RefError;
use crate::family::{Build, Family, Identity};
use crate::ik::RefManifest;

/// The checkpoint folder every real set states in its `# model` line, as the node's model store mounts it.
pub const MODEL: &str = "/models/Muse-Glimmer-1.5-30B-NVFP4";

/// The md5 of `tools/ref/glimmer-nvfp4-oracle.py`, the sets' writer, which states it in each set's `# build` line.
// PIN(2026-12-19): the writer that dequantizes one decoder layer at a time, takes `--tap-layers` and `--tap-rows from:N`, writes
// the arm, the tap layers, the first tapped position and the layer count it ran of the config's, and reads a cut of the folder as
// the fixture tier's model only under the `# fixture` line of that cut's first shard (held to it by tools/bloomery/manifest.py's
// shared check); `the_oracle_writer_pin_is_the_source_in_the_tree` holds it to the tree.
pub const HARNESS: &str = "3d06d683c5d466d3586d83534781c743";

/// The model profile whose cut [`FX`]'s sets are dumped from (`tools/fixture-dirs.tsv`).
pub const PROFILE: &str = ARCH;

/// The decoder layers of the cut, and of a complete fixture set.
pub const CUT_LAYERS: u32 = 4;

/// The two arms every sequence is dumped in.
pub const ARMS: [&str; 2] = ["w4a16", "w4a4"];

/// The taps held beside `embd_norm`, `l_out-N`, `result_norm` and `result_output`, at [`TAP_LAYERS`] only.
pub const OPTIONAL_TAPS: [&str; 7] = [
    "attn_norm",
    "attn_o_proj",
    "attn_post_norm",
    "ffn_inp",
    "ffn_norm",
    "ffn_out",
    "ffn_post_norm",
];

/// The layers of [`OPTIONAL_TAPS`] in the cut's sets and in the real sequence `d`.
pub const TAP_LAYERS: &str = "0,1,2,3";
/// The layers of [`OPTIONAL_TAPS`] in the real sequences other than `d`: [`TAP_LAYERS`] and 36 to 41.
pub const WIDE_TAP_LAYERS: &str = "0,1,2,3,36,37,38,39,40,41";

/// One dumped sequence: its name, the prompt's ids, all its ids (the prompt and llama.cpp's continuation), the first position
/// the taps cover, and the text of `tools/ref/data/glimmer/<name>.full.ids`, the `tokens` ids a set of it is dumped on.
#[derive(Debug, Clone, Copy)]
pub struct Seq {
    pub name: &'static str,
    pub prompt: usize,
    pub tokens: usize,
    pub tap_from: usize,
    pub ids: &'static str,
}

/// The sequences, in the order the dump writes them: three short prompts (English, Korean, Python) with 24 greedy tokens, the
/// first 2,200 ids of the repository README with 8 (its taps from 2,040: the positions where the window starts to drop the
/// BOS), and the two-id sequence of the post norm's epsilon.
pub const SEQS: [Seq; 5] = [
    Seq {
        name: "a",
        prompt: 16,
        tokens: 40,
        tap_from: 0,
        ids: include_str!("../../../../../tools/ref/data/glimmer/a.full.ids"),
    },
    Seq {
        name: "b",
        prompt: 11,
        tokens: 35,
        tap_from: 0,
        ids: include_str!("../../../../../tools/ref/data/glimmer/b.full.ids"),
    },
    Seq {
        name: "c",
        prompt: 14,
        tokens: 38,
        tap_from: 0,
        ids: include_str!("../../../../../tools/ref/data/glimmer/c.full.ids"),
    },
    Seq {
        name: "d",
        prompt: 2200,
        tokens: 2208,
        tap_from: 2040,
        ids: include_str!("../../../../../tools/ref/data/glimmer/d.full.ids"),
    },
    Seq {
        name: "e",
        prompt: 2,
        tokens: 2,
        tap_from: 0,
        ids: include_str!("../../../../../tools/ref/data/glimmer/e.full.ids"),
    },
];

impl Seq {
    /// The row of a tap at position `pos` (`embd_norm`, `l_out-N`, the optional taps), `None` before the first tapped position or
    /// past the sequence's end.
    #[must_use]
    pub fn tap_row(&self, pos: usize) -> Option<usize> {
        (self.tap_from..self.tokens)
            .contains(&pos)
            .then(|| pos - self.tap_from)
    }

    /// The row of `result_norm` and `result_output` at position `pos`: the rows start at the prompt's last position (the one
    /// whose logits give the first continuation token).
    #[must_use]
    pub fn logit_row(&self, pos: usize) -> Option<usize> {
        (self.prompt - 1..self.tokens)
            .contains(&pos)
            .then(|| pos - (self.prompt - 1))
    }
}

/// The ten sets of a sequence and arm each, under directory `$dir`.
macro_rules! sets {
    ($dir:literal) => {
        &[
            concat!($dir, "/hf_glimmer_nvfp4_a_w4a16"),
            concat!($dir, "/hf_glimmer_nvfp4_a_w4a4"),
            concat!($dir, "/hf_glimmer_nvfp4_b_w4a16"),
            concat!($dir, "/hf_glimmer_nvfp4_b_w4a4"),
            concat!($dir, "/hf_glimmer_nvfp4_c_w4a16"),
            concat!($dir, "/hf_glimmer_nvfp4_c_w4a4"),
            concat!($dir, "/hf_glimmer_nvfp4_d_w4a16"),
            concat!($dir, "/hf_glimmer_nvfp4_d_w4a4"),
            concat!($dir, "/hf_glimmer_nvfp4_e_w4a16"),
            concat!($dir, "/hf_glimmer_nvfp4_e_w4a4"),
        ]
    };
}

/// The real sets, a directory `hf-glimmer-nvfp4` of a set each sequence and arm.
pub const SETS: &[&str] = sets!("hf-glimmer-nvfp4");
/// [`SETS`] on the cut.
pub const FX_SETS: &[&str] = sets!("fx_hf-glimmer-nvfp4");

/// [`MODEL`], as the family's `runs`.
fn model() -> Result<String, RefError> {
    Ok(MODEL.to_string())
}

/// The cut's first shard, as [`FX`]'s `runs`.
fn cut() -> Result<String, RefError> {
    crate::fixture::first_shard(PROFILE)
}

/// The NVFP4 checkpoint's forward sets. The body gate reads the cut's twin ([`FX`]) at the fixture tier; the real sets join its
/// real tier, which has not run.
pub static HF: Family = Family {
    name: "hf-glimmer-nvfp4",
    sets: SETS,
    resolve: None,
    recipe: "just dump-ref-glimmer-nvfp4",
    identity: Identity::Manifest,
    arch: Some(ARCH),
    build: Some(Build::Is(HARNESS)),
    runs: Some(model),
    draft_runs: None,
    consumers: &["gate-gpu-glimmer-body"],
};

/// [`HF`] on the profile's cut: the same writer, its `# model` the cut's first shard and its `# fixture` line the cut's.
pub static FX: Family = Family {
    name: "fx-hf-glimmer-nvfp4",
    sets: FX_SETS,
    resolve: None,
    recipe: "BLOOMERY_TIER=fixture just dump-ref-glimmer-nvfp4",
    identity: Identity::FixtureManifest,
    arch: Some(ARCH),
    build: Some(Build::Is(HARNESS)),
    runs: Some(cut),
    draft_runs: None,
    consumers: &["gate-gpu-glimmer-body"],
};

/// A set name taken apart: whether it is the cut's, its sequence and its arm; `None` for a name of no set of the family.
#[must_use]
pub fn parse(set: &str) -> Option<(bool, &'static Seq, &'static str)> {
    let (dir, leaf) = set.split_once('/')?;
    let fx = match dir {
        "hf-glimmer-nvfp4" => false,
        "fx_hf-glimmer-nvfp4" => true,
        _ => return None,
    };
    let (name, arm) = leaf.strip_prefix("hf_glimmer_nvfp4_")?.split_once('_')?;
    let seq = SEQS.iter().find(|s| s.name == name)?;
    let arm = ARMS.iter().find(|&&a| a == arm)?;
    Some((fx, seq, arm))
}

/// The value of header line `# key` of the set, `None` when it has none.
fn line<'a>(man: &'a RefManifest, key: &str) -> Option<&'a str> {
    let head = format!("# {key}\t");
    man.header
        .other
        .iter()
        .find_map(|l| l.strip_prefix(head.as_str()))
}

/// The set the oracle wrote for `set` (a name of [`SETS`] or [`FX_SETS`]) is whole: its sequence's ids (those of the sequence's
/// `tools/ref/data/glimmer/<name>.full.ids`, id by id) and prompt, its arm, the layers it ran of the folder's all (the cut's four
/// of four, never a prefix of the real stack), the taps and the layers they were written at, and every tap row of the dimensions
/// the sequence gives, none beyond them. `Family::check_set` runs it on a set whose path ends in one of the family's set names,
/// after the family's identity check, which refuses a set a mutated oracle wrote (`# mutant`).
pub fn check_inputs(man: &RefManifest, set: &str) -> Result<(), RefError> {
    let bad = |why: String| RefError::malformed(set, why);
    let (fx, seq, arm) =
        parse(set).ok_or_else(|| bad("unknown Glimmer NVFP4 oracle set".into()))?;
    let want = |key: &str, value: String| match line(man, key) {
        Some(got) if got == value => Ok(()),
        got => Err(bad(format!("`# {key}` is {got:?}, want {value:?}"))),
    };
    let layers = if fx { CUT_LAYERS } else { LAYERS };
    let tap_layers: Vec<u32> = if fx || seq.name == "d" {
        TAP_LAYERS
    } else {
        WIDE_TAP_LAYERS
    }
    .split(',')
    .map(|l| l.parse().expect("a layer list"))
    .collect();
    want("prompt", seq.prompt.to_string())?;
    want("logit_rows", (seq.prompt - 1).to_string())?;
    if man.header.tokens_count != Some(seq.tokens as u64) {
        return Err(bad(format!(
            "`# tokens_count` is {:?}, want {}",
            man.header.tokens_count, seq.tokens
        )));
    }
    want("arm", arm.to_string())?;
    want("tap_from", seq.tap_from.to_string())?;
    want("taps", OPTIONAL_TAPS.join(","))?;
    want(
        "tap_layers",
        tap_layers
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(","),
    )?;
    want("layers", format!("{layers} of {layers}"))?;
    let Some(tokens) = man.header.tokens.as_deref() else {
        return Err(bad("no `# tokens` line".into()));
    };
    check_ids(set, tokens, &format!("{}.full.ids", seq.name), seq.ids)?;
    let tapped = (seq.tokens - seq.tap_from) as u64;
    let rows = (seq.tokens - (seq.prompt - 1)) as u64;
    let row = |name: String, ne0: u64, ne1: u64| {
        man.tensor(&name, 0)
            .map_err(|e| bad(e.to_string()))?
            .expect(set, "f32", [ne0, ne1, 1, 1], "hf")
    };
    row("embd_norm".into(), HIDDEN, tapped)?;
    for l in 0..layers {
        row(format!("l_out-{l}"), HIDDEN, tapped)?;
    }
    for &l in &tap_layers {
        for t in OPTIONAL_TAPS {
            row(format!("{t}-{l}"), HIDDEN, tapped)?;
        }
    }
    row("result_norm".into(), HIDDEN, rows)?;
    row("result_output".into(), VOCAB, rows)?;
    let held = 1 + layers as usize + OPTIONAL_TAPS.len() * tap_layers.len() + 2;
    if man.tensors.len() != held {
        return Err(bad(format!(
            "{} tensor rows, want the {held} the sequence and its taps give",
            man.tensors.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::tests::{data_ids, tokens_line};
    use super::super::{BOS, LCPP, MODEL as GGUF, ids_of};
    use super::{
        ARMS, CUT_LAYERS, FX, FX_SETS, HARNESS, HF, HIDDEN, LAYERS, MODEL, OPTIONAL_TAPS, SEQS,
        SETS, TAP_LAYERS, VOCAB, WIDE_TAP_LAYERS, check_inputs, parse,
    };
    use crate::RefError;
    use crate::ik::RefManifest;
    use std::path::{Path, PathBuf};

    /// The writer's pin is the source in the tree: an edit of the writer without new sets and a new pin is red.
    #[test]
    fn the_oracle_writer_pin_is_the_source_in_the_tree() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/ref/glimmer-nvfp4-oracle.py");
        let source = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(
            crate::md5::hex_of(&source),
            HARNESS,
            "tools/ref/glimmer-nvfp4-oracle.py changed: write the sets again (just \
             dump-ref-glimmer-nvfp4, in both tiers) and pin the new md5"
        );
    }

    /// The lines of the manifest the oracle writes for `set`, from the sequence table: the expected form, which the refusal
    /// tests then break one line at a time.
    fn lines(set: &str) -> Vec<String> {
        let (fx, seq, arm) = parse(set).expect("a set of the family");
        let layers = if fx { CUT_LAYERS } else { LAYERS };
        let tap_layers = if fx || seq.name == "d" {
            TAP_LAYERS
        } else {
            WIDE_TAP_LAYERS
        };
        let model = if fx {
            "/models/fixtures/glimmer-nvfp4/model-00001-of-00001.safetensors"
        } else {
            MODEL
        };
        let ids = data_ids(&format!("{}.full.ids", seq.name));
        let mut out = vec![
            "# hf_dump: f32 forward of the ModelOpt NVFP4 folder of Muse Glimmer 1.5 30B".into(),
            format!("# model\t{model}"),
            format!("# build\t{HARNESS}"),
            "# arch\tmuse-glimmer".into(),
            tokens_line(&ids),
            format!("# tokens_count\t{}", seq.tokens),
            format!("# prompt\t{}", seq.prompt),
            format!("# logit_rows\t{}", seq.prompt - 1),
            format!("# arm\t{arm}"),
            format!("# tap_from\t{}", seq.tap_from),
            format!("# taps\t{}", OPTIONAL_TAPS.join(",")),
            format!("# tap_layers\t{tap_layers}"),
            format!("# layers\t{layers} of {layers}"),
            "# kind\tname\toccurrence\ttype\tne0\tne1\tne2\tne3\tbytes\tsum\top\tcontig\tlogical\tsrc0\tsrc1".into(),
        ];
        let tapped = seq.tokens - seq.tap_from;
        let rows = seq.tokens - (seq.prompt - 1);
        let mut row = |name: String, ne0: u64, ne1: usize| {
            out.push(format!(
                "tensor\t{name}\t0\tf32\t{ne0}\t{ne1}\t1\t1\t{}\t0\thf\t1\t0\t-\t-",
                ne0 * ne1 as u64 * 4
            ));
        };
        row("embd_norm".into(), HIDDEN, tapped);
        for l in 0..layers {
            row(format!("l_out-{l}"), HIDDEN, tapped);
        }
        for l in tap_layers.split(',') {
            for t in OPTIONAL_TAPS {
                row(format!("{t}-{l}"), HIDDEN, tapped);
            }
        }
        row("result_norm".into(), HIDDEN, rows);
        row("result_output".into(), VOCAB, rows);
        out
    }

    /// `lines` and their trailer as the MANIFEST.tsv of `dir`, made if it is not there.
    fn write_at(dir: &Path, lines: &[String]) -> Result<(), RefError> {
        std::fs::create_dir_all(dir).map_err(|e| RefError::missing(dir, e.to_string()))?;
        let n = lines.iter().filter(|l| l.starts_with("tensor\t")).count();
        let path = dir.join("MANIFEST.tsv");
        std::fs::write(&path, format!("{}\n# complete\t{n}\t0\n", lines.join("\n")))
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        Ok(())
    }

    /// A manifest of `lines` and its trailer, in a directory of its own.
    fn manifest(tag: &str, lines: &[String]) -> Result<(PathBuf, RefManifest), RefError> {
        let dir = std::env::temp_dir().join(format!(
            "bloomery-refset-glimmer-{tag}-{}",
            std::process::id()
        ));
        write_at(&dir, lines)?;
        let man = RefManifest::read(&dir)?;
        Ok((dir, man))
    }

    /// Every set of both tiers passes in its expected form.
    #[test]
    fn every_set_of_a_sequence_and_arm_is_taken_in_its_expected_form() -> Result<(), RefError> {
        assert_eq!(SETS.len(), SEQS.len() * ARMS.len());
        assert_eq!(FX_SETS.len(), SETS.len());
        for set in SETS.iter().chain(FX_SETS) {
            let (dir, man) = manifest("ok", &lines(set))?;
            check_inputs(&man, set)?;
            std::fs::remove_dir_all(&dir).map_err(|e| RefError::missing(&dir, e.to_string()))?;
        }
        Ok(())
    }

    /// Each of these is a way a set is not the sequence's, the arm's or the writer's complete run; each is refused naming
    /// the set and what is wrong. `from` starts the expected line and `to` replaces it, an empty `to` dropping it.
    #[test]
    fn a_set_that_is_not_the_sequences_whole_run_is_refused() -> Result<(), RefError> {
        let real = "hf-glimmer-nvfp4/hf_glimmer_nvfp4_a_w4a16";
        let cut = "fx_hf-glimmer-nvfp4/hf_glimmer_nvfp4_e_w4a4";
        let long = "hf-glimmer-nvfp4/hf_glimmer_nvfp4_d_w4a4";
        let tensor = |name: &str, ne0: u64, ne1: u64, op: &str| {
            format!("tensor\t{name}\t0\tf32\t{ne0}\t{ne1}\t1\t1\t1\t0\t{op}\t1\t0\t-\t-")
        };
        // the sequence's length and its BOS, one id of the greedy continuation another: no set of the ids the oracle was given
        let moved = {
            let mut ids = data_ids("a.full.ids");
            ids[20] += 1;
            tokens_line(&ids)
        };
        let cases: [(&str, &str, String, &str); 15] = [
            (real, "# arm\t", "# arm\tw4a4".into(), "arm"),
            (real, "# prompt\t", "# prompt\t15".into(), "prompt"),
            (
                real,
                "# layers\t",
                "# layers\t4 of 52 (fixture-size run)".into(),
                "layers",
            ),
            (cut, "# layers\t", "# layers\t52 of 52".into(), "layers"),
            (
                real,
                "# tap_layers\t",
                "# tap_layers\t0,1,2,3".into(),
                "tap_layers",
            ),
            (long, "# tap_from\t", "# tap_from\t0".into(), "tap_from"),
            (
                long,
                "# taps\t",
                "# taps\tattn_norm,attn_o_proj".into(),
                "taps",
            ),
            (
                real,
                "# tokens_count\t",
                "# tokens_count\t39".into(),
                "tokens_count",
            ),
            (real, "# tokens\t", "# tokens\t1,2,3".into(), "tokens"),
            (real, "# tokens\t", moved, "position 20"),
            (
                cut,
                "# tokens\t",
                tokens_line(&data_ids("e.full.ids")[..1]),
                "one is the other's prefix",
            ),
            (
                cut,
                "tensor\tattn_o_proj-2\t",
                String::new(),
                "attn_o_proj-2",
            ),
            (
                real,
                "tensor\tl_out-51\t",
                tensor("l_out-51", HIDDEN, 39, "hf"),
                "l_out-51",
            ),
            (
                real,
                "tensor\tresult_output\t",
                tensor("result_output", VOCAB, 24, "hf"),
                "result_output",
            ),
            (
                cut,
                "tensor\tresult_norm\t",
                tensor("result_norm", HIDDEN, 1, "in"),
                "result_norm",
            ),
        ];
        for (set, from, to, expect) in cases {
            let mut text = lines(set);
            let at = text
                .iter()
                .position(|l| l.starts_with(from))
                .unwrap_or_else(|| panic!("no line {from:?}"));
            if to.is_empty() {
                text.remove(at);
            } else {
                text[at] = to;
            }
            let (dir, man) = manifest("bad", &text)?;
            let err = check_inputs(&man, set).expect_err(expect);
            let msg = err.to_string();
            assert!(
                msg.contains(set) && msg.contains(expect),
                "{set} with {from:?} changed: {msg}"
            );
            std::fs::remove_dir_all(&dir).map_err(|e| RefError::missing(&dir, e.to_string()))?;
        }
        let (dir, man) = manifest("extra", &{
            let mut t = lines(real);
            t.push("tensor\tattn_gated-0\t0\tf32\t6656\t40\t1\t1\t1\t0\thf\t1\t0\t-\t-".into());
            t
        })?;
        let err = check_inputs(&man, real).expect_err("a tap beyond the sequence's");
        assert!(err.to_string().contains("tensor rows"), "{err}");
        let err = check_inputs(&man, "hf-glimmer-nvfp4/hf_glimmer_nvfp4_z_w4a16")
            .expect_err("an unknown sequence");
        assert!(err.to_string().contains("unknown"), "{err}");
        std::fs::remove_dir_all(&dir).map_err(|e| RefError::missing(&dir, e.to_string()))
    }

    /// A directory `<root>/<set>` holding `lines` as the MANIFEST.tsv, `root` made for it: the path a family's check names a set by.
    fn named_set(tag: &str, set: &str, lines: &[String]) -> Result<(PathBuf, PathBuf), RefError> {
        let root = std::env::temp_dir().join(format!(
            "bloomery-refset-glimmer-named-{tag}-{}",
            std::process::id()
        ));
        let dir = root.join(set);
        write_at(&dir, lines)?;
        Ok((root, dir))
    }

    /// A set of a mutated oracle (`# mutant`, the line `tools/ref/glimmer-mutants.py` has the oracle write) is refused by the
    /// family's check of both tiers, naming the mutant and the set; the same set without the line passes (the real family's: the
    /// cut's identity is the file of the fixture root). A family whose check stopped at the set's identity and `# build` took it,
    /// as the mutants tool's sets, which stated the harness's build, were taken for the frozen ones.
    #[test]
    fn a_set_of_a_mutated_oracle_is_refused_by_the_family_check() -> Result<(), RefError> {
        for (family, set) in [(&HF, SETS[0]), (&FX, FX_SETS[8])] {
            let text = lines(set);
            let (root, dir) = named_set("mutant", set, &text)?;
            if family.name == HF.name {
                family.check_set(&dir)?;
            }
            let mut mutated = text;
            mutated.insert(1, "# mutant\trope_full".into());
            write_at(&dir, &mutated)?;
            let err = family
                .check_set(&dir)
                .expect_err("a mutated oracle's set")
                .to_string();
            assert!(
                err.contains(&dir.display().to_string()) && err.contains("`rope_full`"),
                "{}: {err}",
                family.name
            );
            std::fs::remove_dir_all(&root).map_err(|e| RefError::missing(&root, e.to_string()))?;
        }
        Ok(())
    }

    /// The family's check reads a set it can name by its content, as `check_inputs` does: the sequence's ids, its rows. A set under
    /// the name of `a` that holds `e`'s rows or one id moved is refused by `check_set` naming the set; a copy under another
    /// directory name is read by its identity only, which `refset-check <family> <path>` takes to be a set of the family.
    #[test]
    fn the_family_check_reads_a_set_by_the_name_of_its_directory() -> Result<(), RefError> {
        let set = SETS[0];
        let (root, dir) = named_set("content", set, &lines(set))?;
        HF.check_set(&dir)?;
        let mut moved = lines(set);
        let at = moved
            .iter()
            .position(|l| l.starts_with("# tokens\t"))
            .expect("a tokens line");
        let mut ids = data_ids("a.full.ids");
        ids[3] += 1;
        moved[at] = tokens_line(&ids);
        write_at(&dir, &moved)?;
        let err = HF.check_set(&dir).expect_err("a moved id").to_string();
        assert!(err.contains(set) && err.contains("position 3"), "{err}");
        let other = SETS[8];
        write_at(&dir, &lines(other))?;
        let err = HF
            .check_set(&dir)
            .expect_err("another sequence's set")
            .to_string();
        assert!(err.contains(set), "{err}");
        let elsewhere = root.join("elsewhere");
        write_at(&elsewhere, &moved)?;
        HF.check_set(&elsewhere)?;
        std::fs::remove_dir_all(&root).map_err(|e| RefError::missing(&root, e.to_string()))
    }

    /// The ids a reader holds are the files of the tree, by name (read here, not through the reader's constant): each file opens
    /// with the BOS and has the sequence's length, a, b, c and d continue the prompt file of the llama.cpp sets, and the two ids
    /// of `e` have none.
    #[test]
    fn each_sequences_pinned_ids_are_its_file_in_the_tree() {
        for seq in &SEQS {
            let file = data_ids(&format!("{}.full.ids", seq.name));
            assert_eq!(
                ids_of(seq.ids),
                file,
                "{}: the reader holds other ids",
                seq.name
            );
            assert_eq!(file.len(), seq.tokens, "{}: length", seq.name);
            assert_eq!(file[0], BOS, "{}: opens with the BOS", seq.name);
            if seq.name == "e" {
                assert_eq!(seq.prompt, seq.tokens, "e has no continuation");
            } else {
                let prompt = data_ids(&format!("{}.ids", seq.name));
                assert_eq!(prompt.len(), seq.prompt, "{}: prompt length", seq.name);
                assert_eq!(file[..seq.prompt], prompt[..], "{}: the prompt", seq.name);
            }
        }
    }

    /// The family takes a set of the folder and the writer and refuses the GGUF's or another writer's.
    #[test]
    fn the_family_takes_a_set_of_its_folder_and_writer() -> Result<(), RefError> {
        let set = SETS[0];
        let check = |model: &str, build: &str| {
            let mut text = lines(set);
            text[1] = format!("# model\t{model}");
            text[2] = format!("# build\t{build}");
            let (dir, _) = manifest("fam", &text)?;
            let got = HF.check_set(&dir);
            std::fs::remove_dir_all(&dir).map_err(|e| RefError::missing(&dir, e.to_string()))?;
            got
        };
        let p = check(MODEL, HARNESS)?;
        assert_eq!(
            (p.dumped_from.as_str(), p.build.as_deref()),
            (MODEL, Some(HARNESS))
        );
        let gguf = check(GGUF, HARNESS).expect_err("a set of the GGUF");
        assert!(gguf.to_string().contains(GGUF), "{gguf}");
        let other = check(MODEL, "0123").expect_err("a set of another writer");
        assert!(other.to_string().contains("0123"), "{other}");
        Ok(())
    }

    /// A position's row in a tap and in the logits, from the sequence's table: the long sequence's taps start at 2,040 and its
    /// logits at the prompt's last position, the short ones' taps at 0.
    #[test]
    fn a_positions_rows_follow_the_sequences_table() {
        let seq = |set: &str| *parse(set).expect("a set of the family").1;
        let d = seq("hf-glimmer-nvfp4/hf_glimmer_nvfp4_d_w4a16");
        assert_eq!(
            (d.tap_row(2039), d.tap_row(2040), d.tap_row(2207)),
            (None, Some(0), Some(167))
        );
        assert_eq!(
            (d.tap_row(2208), d.logit_row(2198), d.logit_row(2199)),
            (None, None, Some(0))
        );
        assert_eq!(d.logit_row(2207), Some(8));
        let a = seq("fx_hf-glimmer-nvfp4/hf_glimmer_nvfp4_a_w4a4");
        assert_eq!(
            (a.tap_row(0), a.tap_row(39), a.tap_row(40)),
            (Some(0), Some(39), None)
        );
        assert_eq!(
            (a.logit_row(14), a.logit_row(15), a.logit_row(39)),
            (None, Some(0), Some(24))
        );
    }

    /// The fixture family mirrors the real one as every fixture family does: the same writer pin and architecture, the fixture
    /// twin of its identity, and each set the real family's behind `fx_`. Neither is the architecture's node dump.
    #[test]
    fn the_fixture_family_mirrors_the_real_one() {
        assert_eq!((FX.arch, FX.build), (HF.arch, HF.build));
        assert_eq!(FX.consumers, HF.consumers);
        let twins: Vec<String> = FX_SETS
            .iter()
            .map(|s| s.strip_prefix("fx_").expect("fx_").to_string())
            .collect();
        assert_eq!(twins, SETS);
        assert_ne!(LCPP.name, HF.name);
    }
}
