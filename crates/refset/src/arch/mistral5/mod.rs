//! The Mistral 5 family (`mistral5`): the reference's taps, dumped by `tools/ref/mistral5/dump_taps.py` (the vLLM fork's own model
//! code run in torch, [`DUMPER`]) and frozen here as tap sets. A set is a directory under [`crate::data_dir`]: one
//! `<prompt>.safetensors` and its `<prompt>.json` a prompt, and a `MANIFEST.tsv` that states what the set was dumped from (`# model`,
//! the folder's full path), the architecture (`# arch`), the dumper (`# build`), the path the dump ran (`# path`: the residual
//! streams' dtype, the activation quantization, a mutation), and the sha256 of every file (`file\t<name>\t<sha256>`), closed by
//! `# complete`. [`TapSet::open`] refuses a set whose manifest names another folder, architecture or dumper, or whose files moved.
//! `tools/ref/mistral5/freeze-taps.sh` writes a set from a dump directory.
//!
//! A prompt's tensors (`dump_taps.py`'s README): `prompt_ids`, `gen_ids` (the ids each decode pass feeds, teacher-forced), then per
//! pass `k` (0 is the prompt pass, 1..=4 one id each) `passK.resid` (`[sublayers][3][dim]`, the streams after each sublayer's write
//! at the last position, bf16 values as f32), `passK.update` (`[sublayers][dim]`, what each sublayer wrote; an `E` sublayer's is
//! the routed and shared sum), `passK.final_hidden`, `passK.logits`, `passK.top20_ids`, `passK.top20_val`, and for each `E`
//! sublayer `s` `passK.router_ids.s`, `passK.router_w.s` (the weights the experts take, the routed scale applied) and
//! `passK.router_margin.s` (the 10th key less the 11th) at every position of the pass.
//!
//! Two families: [`TAPS`], the cut fixture's own dumps ([`MODEL`]), which the body gate compares whole; and [`REAL`], the whole
//! model's variant and mutant dumps ([`REAL_MODEL`]), whose first seven sublayers the cut reproduces bit for bit on the same ids (the
//! oracle's `compare real cut --sublayers 7`: 15 rows, 0 mismatching), so a gate on the cut reads their sublayers 0..6.

use std::path::{Path, PathBuf};

use safetensors::Safetensors;

use crate::RefError;
use crate::arch::BesideDraft;
use crate::arch::draft::DraftFile;
use crate::family::{Build, Family, Identity};

/// The architecture every set names in its `# arch` line.
pub const ARCH: &str = "mistral5";

/// The next-token block of Mistral 5 Nano as a GGUF of its own, which
/// `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` holds beside its trunks. The path is
/// the file name alone, which is all the `--hf` resolve reads; an open of the trunk finds the
/// file by its header, whatever its name (`gguf::Split::open`), and no lever names another.
pub static BESIDE: BesideDraft = BesideDraft {
    arch: ARCH,
    file: DraftFile::Fixed("mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"),
    lever: "the trunk's folder",
};

/// The cut fixture every [`TAPS`] set is dumped from and the body gate loads: the first seven sublayers of the checkpoint
/// (`M-M-M*E`), every expert, the vocabulary cut to the ids the prompts and their greedy continuations use (1,336).
pub const MODEL: &str = "/models/fixtures/mistral5-cut";

/// The checkpoint every [`REAL`] set is dumped from.
pub const REAL_MODEL: &str = "/models/NemoChonk-Nano-95B-A7B-Preview";

/// The dumper the [`TAPS`] and [`REAL`] sets name: `dump_taps-` and the first 12 hex digits of the sha256 of
/// `tools/ref/mistral5/dump_taps.py`, which each prompt's JSON records whole (`source_sha256`).
// PIN(2026-12-22): 8237b11c04d465f223c2c1649dc777ca8b8cc0040d5bb870c34465e6eadbe2bf, the first dumper with `--weights mxfp8`: the
// loads hold the delta-product matrices as MXFP8, so their reference multiplies by the same rounded values, which
// the dumper rounds by the format's rule on its own (`fit.sha256.*` are their digests). A changed dumper writes new sets.
pub const DUMPER: &str = "dump_taps-8237b11c04d4";

/// The dumper of the [`SIX_TAPS`] and [`SIX_REAL`] sets, over the six-bit words.
// PIN(2026-12-24): d48e7397f4c7162e6362bf268689d292e20779e2d33b9b5c724a186877ce04bf, the first dumper with `--weights e2m3`: a load
// whose card reads MXFP6 holds every dense matrix of a step so, and the dumper fits them by the format's rule on its own.
pub const SIX_DUMPER: &str = "dump_taps-d48e7397f4c7";

/// The dumper of the [`STORED_TAPS`] and [`STORED_REAL`] sets, over the checkpoint's own BF16 words.
// PIN(2026-12-18): the dumper the chonk oracle round ran (477ab1d2388258d34f42eb3696ab03e0594c33c69762afbe9b17fc7b094b5544). A
// changed dumper writes new sets.
pub const STORED_DUMPER: &str = "dump_taps-477ab1d23882";

/// The tap a fitted set holds a matrix's digest under, before the checkpoint's name of it: the sha256 of the rounded matrix's
/// BF16 words, row-major and little-endian, as eight i32 of its 32 bytes in order.
pub const FIT_SHA256: &str = "fit.sha256.";

/// The cut's taps on the served path: bf16 streams, MXFP8 activation quantization on (p8, p64, p300).
pub const CUT: &str = "ref_mistral5_fit_cut";
/// The whole model on the served path: bf16 streams, MXFP8 activation quantization on (p8, p64, p300, all 72 sublayers and four
/// teacher-forced steps), which the real-tier gate compares a placed load with.
pub const REAL_SERVED: &str = "ref_mistral5_fit_real";
/// The whole model with activation quantization off (p8, p64, p300).
pub const ACTS_OFF: &str = "ref_mistral5_fit_acts_off";
/// The whole model with one Householder step a token in place of three (p8, the prompt pass).
pub const MUT_GDP_STEPS1: &str = "ref_mistral5_fit_mut_gdp_steps1";
/// The whole model with the MXFP4 experts' nibbles swapped (p8, the prompt pass).
pub const MUT_NIBBLE: &str = "ref_mistral5_fit_mut_nibble";
/// The whole model with the wide residual's retention at 1 (p8, the prompt pass).
pub const MUT_NO_RETENTION: &str = "ref_mistral5_fit_mut_no_retention";
/// The whole model with the `E` block's shortcut row read after the mixer instead of before it (p8, the prompt pass).
pub const MUT_SHORTCUT_POST: &str = "ref_mistral5_fit_mut_shortcut_post";
/// The cut with one MXFP8 block of block 0's query matrix under a scale one power too high (p8, the prompt pass).
pub const MUT_FIT_SCALE: &str = "ref_mistral5_fit_mut_scale";

/// [`CUT`] over the six-bit words (`tools/ref/mistral5/dump-six.sh` writes this set and the others over them).
pub const SIX_CUT: &str = "ref_mistral5_fit6_cut";
/// [`MUT_FIT_SCALE`] over the six-bit words.
pub const SIX_MUT_FIT_SCALE: &str = "ref_mistral5_fit6_mut_scale";
/// [`REAL_SERVED`] over the six-bit words.
pub const SIX_REAL_SERVED: &str = "ref_mistral5_fit6_real";
/// [`ACTS_OFF`] over the six-bit words.
pub const SIX_ACTS_OFF: &str = "ref_mistral5_fit6_acts_off";
/// [`MUT_GDP_STEPS1`] over the six-bit words.
pub const SIX_MUT_GDP_STEPS1: &str = "ref_mistral5_fit6_mut_gdp_steps1";
/// [`MUT_NIBBLE`] over the six-bit words.
pub const SIX_MUT_NIBBLE: &str = "ref_mistral5_fit6_mut_nibble";
/// [`MUT_NO_RETENTION`] over the six-bit words.
pub const SIX_MUT_NO_RETENTION: &str = "ref_mistral5_fit6_mut_no_retention";
/// [`MUT_SHORTCUT_POST`] over the six-bit words.
pub const SIX_MUT_SHORTCUT_POST: &str = "ref_mistral5_fit6_mut_shortcut_post";

/// [`CUT`] over the stored BF16 words.
pub const STORED_CUT: &str = "ref_mistral5_cut";
/// [`REAL_SERVED`] over the stored words.
pub const STORED_REAL_SERVED: &str = "ref_mistral5_real";
/// [`ACTS_OFF`] over the stored words.
pub const STORED_ACTS_OFF: &str = "ref_mistral5_acts_off";
/// [`MUT_GDP_STEPS1`] over the stored words.
pub const STORED_MUT_GDP_STEPS1: &str = "ref_mistral5_mut_gdp_steps1";
/// [`MUT_NIBBLE`] over the stored words.
pub const STORED_MUT_NIBBLE: &str = "ref_mistral5_mut_nibble";
/// [`MUT_NO_RETENTION`] over the stored words.
pub const STORED_MUT_NO_RETENTION: &str = "ref_mistral5_mut_no_retention";
/// [`MUT_SHORTCUT_POST`] over the stored words.
pub const STORED_MUT_SHORTCUT_POST: &str = "ref_mistral5_mut_shortcut_post";

/// The dumper of the [`MTP`] sets: `dump_taps-` (the prefix `freeze-taps.sh` writes) and the first 12 hex digits of the sha256 of
/// `tools/ref/mistral5/dump_mtp.py`, which imports `dump_taps.py`'s trunk unchanged.
// PIN(2026-12-22): e527ff7436a719602646e0b12d722505e0a6724f4a97e426049f23f1e2d91765, the first with `--weights mxfp8` (the
// trunk's fitted matrices, as [`DUMPER`]). A changed dumper writes new sets.
pub const MTP_DUMPER: &str = "dump_taps-e527ff7436a7";

/// The dumper of the [`SIX_MTP`] set.
// PIN(2026-12-24): 6623b88c4b77a6ef2890655b62a4e65e407ebf265aa9d74be5fb4258d9535662, the first with `--weights e2m3`.
pub const SIX_MTP_DUMPER: &str = "dump_taps-6623b88c4b77";

/// The next-token block's taps over the whole model's trunk on the served path (p8, p64, p300): its output rows and logits at
/// depths 1..=3 off the prompt's last row and the trunk's first id (`mtp.out.d<j>`, `mtp.logits.d<j>`, `mtp.draft_ids`), its
/// prompt pass's output rows (`mtp.out_all`) and the trunk's first id (`trunk.first`).
pub const MTP_SERVED: &str = "ref_mistral5_fit_mtp";
/// [`MTP_SERVED`] over the six-bit words, the block's own among them.
pub const SIX_MTP_SERVED: &str = "ref_mistral5_fit6_mtp";

/// The cut's prompts, in the order the dump writes them.
pub const PROMPTS: &[&str] = &["p8", "p64", "p300"];

/// [`MODEL`], as a family's `runs`.
fn cut() -> Result<String, RefError> {
    Ok(MODEL.to_string())
}

/// [`REAL_MODEL`], as a family's `runs`.
fn real() -> Result<String, RefError> {
    Ok(REAL_MODEL.to_string())
}

/// The cut fixture's taps, which the body gate compares whole.
pub static TAPS: Family = Family {
    name: "taps-mistral5",
    sets: &[CUT, MUT_FIT_SCALE],
    resolve: None,
    recipe: "bash tools/ref/mistral5/freeze-taps.sh",
    identity: Identity::Taps,
    arch: Some(ARCH),
    build: Some(Build::Is(DUMPER)),
    runs: Some(cut),
    draft_runs: None,
    consumers: &["gate-gpu-mistral5-body"],
};

/// The cut's taps over the six-bit words, which the body gate's six arm compares whole.
pub static SIX_TAPS: Family = Family {
    name: "taps-mistral5-six",
    sets: &[SIX_CUT, SIX_MUT_FIT_SCALE],
    recipe: "bash tools/ref/mistral5/dump-six.sh",
    build: Some(Build::Is(SIX_DUMPER)),
    ..TAPS
};

/// The cut's taps over the stored words, which the body gate's stored arm compares whole.
pub static STORED_TAPS: Family = Family {
    name: "taps-mistral5-stored",
    sets: &[STORED_CUT],
    build: Some(Build::Is(STORED_DUMPER)),
    consumers: &["gate-gpu-mistral5-body"],
    ..TAPS
};

/// The whole model's served, variant and mutant taps: the real-tier gate reads them whole, the body gate sublayers 0..6 of the
/// variants and mutants.
pub static REAL: Family = Family {
    name: "taps-mistral5-real",
    sets: &[
        REAL_SERVED,
        ACTS_OFF,
        MUT_GDP_STEPS1,
        MUT_NIBBLE,
        MUT_NO_RETENTION,
        MUT_SHORTCUT_POST,
    ],
    resolve: None,
    recipe: "bash tools/ref/mistral5/freeze-taps.sh",
    identity: Identity::Taps,
    arch: Some(ARCH),
    build: Some(Build::Is(DUMPER)),
    runs: Some(real),
    draft_runs: None,
    consumers: &["gate-gpu-mistral5-body", "gate-gpu-mistral5-real"],
};

/// [`REAL`] over the six-bit words: the two gates' six arms.
pub static SIX_REAL: Family = Family {
    name: "taps-mistral5-real-six",
    sets: &[
        SIX_REAL_SERVED,
        SIX_ACTS_OFF,
        SIX_MUT_GDP_STEPS1,
        SIX_MUT_NIBBLE,
        SIX_MUT_NO_RETENTION,
        SIX_MUT_SHORTCUT_POST,
    ],
    recipe: "bash tools/ref/mistral5/dump-six.sh",
    build: Some(Build::Is(SIX_DUMPER)),
    ..REAL
};

/// [`REAL`] over the stored words: the two gates' stored arms.
pub static STORED_REAL: Family = Family {
    name: "taps-mistral5-real-stored",
    sets: &[
        STORED_REAL_SERVED,
        STORED_ACTS_OFF,
        STORED_MUT_GDP_STEPS1,
        STORED_MUT_NIBBLE,
        STORED_MUT_NO_RETENTION,
        STORED_MUT_SHORTCUT_POST,
    ],
    build: Some(Build::Is(STORED_DUMPER)),
    ..REAL
};

// --- mistral5-vision (round chonk-vision) ---

/// The dumper of the image sets: `dump_taps-` and the first 12 hex digits of the sha256 of `tools/ref/mistral5/dump_taps.py` as the
/// vision round's tree held it, whose `Oracle` `tools/ref/mistral5/vision_taps.py` runs for the language-model passes.
// PIN(2026-12-18): 1cc34c933f3c, the file `vision_taps.py` imported when the sets below were dumped. It is not [`DUMPER`]'s 477ab1d2388258d3:
// the file changed after that pin (the indexer round's work), and the sets of [`TAPS`] and [`REAL`] were dumped by the earlier one; a
// changed dumper writes new sets.
pub const VISION_DUMPER: &str = "dump_taps-1cc34c933f3c";

/// Four images (`wide` 640x400, `tall` 70x1500, `small` 200x200, `photo` 960x661) through the whole model
/// (`tools/ref/mistral5/vision_taps.py dump`, one `<image>.safetensors` each): the processed
/// image, the tower's taps in its raster patch order (`patch_embed`, `ln_pre`, `blk.B` for every block of an image of at most 512
/// patches and every fourth plus the last above that, `pre_norm`, `merged`, `adapter`), the `[IMG_BREAK]` row, and the language
/// model's passes on the image prompt (`prompt_ids`, `gen_ids`, `pass0..4`, as [`REAL_SERVED`]'s keys). Acts on, bf16 streams.
pub const VISION: &str = "ref_mistral5_vision";

/// [`VISION`]'s four prompts again with the text model's activation quantization off (`vision_taps.py dump --acts off`): the
/// language model's logits and routes without the oracle's MXFP8 rounding of the GEMM inputs, which on an image prompt move the
/// logits and, for the wide image, the first greedy ids (`I need describe` where acts on write `The image is`).
pub const VISION_ACTS_OFF: &str = "ref_mistral5_vision_acts_off";

/// The tower with one defect each, taps of the small image only (`vision_taps.py dump --no-lm --mutate NAME`): the patch
/// flattened channel-last, the RoPE halves swapped, the merger's block read column first, no pre-projector norm, every
/// epsilon 1e-4 (the gate prints what it measures, 2.6 times its controls at the first block, and does not judge it) and
/// every epsilon 1e-2.
pub const VIS_MUT_PATCH_ORDER: &str = "ref_mistral5_vision_mut_patch_order";
pub const VIS_MUT_ROPE_SWAP: &str = "ref_mistral5_vision_mut_rope_swap";
pub const VIS_MUT_MERGE_ORDER: &str = "ref_mistral5_vision_mut_merge_order";
pub const VIS_MUT_NO_PRE_NORM: &str = "ref_mistral5_vision_mut_no_pre_norm";
pub const VIS_MUT_NORM_EPS: &str = "ref_mistral5_vision_mut_norm_eps";
pub const VIS_MUT_NORM_EPS_BIG: &str = "ref_mistral5_vision_mut_norm_eps_big";

/// The image sets of the whole model: the tower and the image prompt's passes the gate compares a card load with.
pub static VISION_TAPS: Family = Family {
    name: "taps-mistral5-vision",
    sets: &[
        VISION,
        VISION_ACTS_OFF,
        VIS_MUT_PATCH_ORDER,
        VIS_MUT_ROPE_SWAP,
        VIS_MUT_MERGE_ORDER,
        VIS_MUT_NO_PRE_NORM,
        VIS_MUT_NORM_EPS,
        VIS_MUT_NORM_EPS_BIG,
    ],
    resolve: None,
    recipe: "bash tools/ref/mistral5/freeze-taps.sh",
    identity: Identity::Taps,
    arch: Some(ARCH),
    build: Some(Build::Is(VISION_DUMPER)),
    runs: Some(real),
    draft_runs: None,
    consumers: &["gate-gpu-mistral5-vision"],
};
// --- end mistral5-vision ---

/// The whole model's next-token block (`tools/ref/mistral5/dump_mtp.py`), which the real-tier gate's draft arm reads.
pub static MTP: Family = Family {
    name: "taps-mistral5-mtp",
    sets: &[MTP_SERVED],
    resolve: None,
    recipe: "bash tools/ref/mistral5/freeze-taps.sh",
    identity: Identity::Taps,
    arch: Some(ARCH),
    build: Some(Build::Is(MTP_DUMPER)),
    runs: Some(real),
    draft_runs: None,
    consumers: &["gate-gpu-mistral5-real"],
};

/// [`MTP`] over the six-bit words.
pub static SIX_MTP: Family = Family {
    name: "taps-mistral5-mtp-six",
    sets: &[SIX_MTP_SERVED],
    recipe: "bash tools/ref/mistral5/dump-six.sh",
    build: Some(Build::Is(SIX_MTP_DUMPER)),
    ..MTP
};

/// The architecture's families, in the order `refset-check` lists them.
pub static FAMILIES: &[&Family] = &[
    &TAPS,
    &REAL,
    &SIX_TAPS,
    &SIX_REAL,
    &STORED_TAPS,
    &STORED_REAL,
    &VISION_TAPS,
    &MTP,
    &SIX_MTP,
];

/// A tap set's `MANIFEST.tsv`, checked against its family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TapSet {
    /// The set's directory.
    pub dir: PathBuf,
    /// `# model`.
    pub model: Option<String>,
    /// `# arch`.
    pub arch: Option<String>,
    /// `# build`.
    pub build: Option<String>,
    /// `# path`: the dump's path (`streams=… acts=… mutate=…`).
    pub path: Option<String>,
    /// `file` rows: name and sha256.
    pub files: Vec<(String, String)>,
    /// Whether `# complete` closed the manifest.
    pub complete: bool,
}

impl TapSet {
    /// The manifest of the set at `dir`, read with no check. A line that is no header, no `file` row and not blank is refused by
    /// name.
    pub fn read(dir: &Path) -> Result<TapSet, RefError> {
        let at = dir.join("MANIFEST.tsv");
        let text = std::fs::read_to_string(&at).map_err(|e| RefError::Missing {
            path: at.clone(),
            what: format!("a tap set's manifest ({e})"),
        })?;
        let mut set = TapSet {
            dir: dir.to_path_buf(),
            model: None,
            arch: None,
            build: None,
            path: None,
            files: Vec::new(),
            complete: false,
        };
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let malformed = || RefError::Malformed {
                at: at.display().to_string(),
                what: format!("a line that is no header and no file row: {line:?}"),
            };
            if line == "# complete" {
                set.complete = true;
                continue;
            }
            if let Some(head) = line.strip_prefix("# ") {
                let (key, value) = head.split_once('\t').ok_or_else(malformed)?;
                let slot = match key {
                    "model" => &mut set.model,
                    "arch" => &mut set.arch,
                    "build" => &mut set.build,
                    "path" => &mut set.path,
                    _ => continue,
                };
                *slot = Some(value.to_string());
                continue;
            }
            match line.split('\t').collect::<Vec<_>>()[..] {
                ["file", name, sha] if sha.len() == 64 && !name.contains('/') => {
                    set.files.push((name.to_string(), sha.to_string()));
                }
                _ => return Err(malformed()),
            }
        }
        Ok(set)
    }

    /// The set at `dir` checked against `family` ([`Identity::Taps`]): closed by `# complete`, the folder, architecture and dumper
    /// the family pins, and every file it lists present with its sha256.
    pub fn open(dir: &Path, family: &Family) -> Result<TapSet, RefError> {
        let set = TapSet::read(dir)?;
        if !set.complete {
            return Err(RefError::Unfinished {
                set: dir.display().to_string(),
            });
        }
        family.check_file(dir, "# model", set.model.as_deref())?;
        family.check_arch(dir, set.arch.as_deref())?;
        family.check_build(dir, set.build.as_deref())?;
        if set.files.is_empty() {
            return Err(RefError::Malformed {
                at: dir.join("MANIFEST.tsv").display().to_string(),
                what: "a tap set that lists no file".to_string(),
            });
        }
        for (name, want) in &set.files {
            let path = dir.join(name);
            let got = gguf::digest::sha256_file(&path).map_err(|e| RefError::Missing {
                path: path.clone(),
                what: format!("a file the manifest lists ({e})"),
            })?;
            if &got != want {
                return Err(RefError::Malformed {
                    at: path.display().to_string(),
                    what: format!("sha256 {got}; the manifest froze {want}"),
                });
            }
        }
        Ok(set)
    }

    /// The set `name` of `family` under [`crate::data_dir`], checked ([`TapSet::open`]).
    pub fn named(family: &Family, name: &str) -> Result<TapSet, RefError> {
        TapSet::open(&family.path(name), family)
    }

    /// The tensors of prompt `prompt` (`<prompt>.safetensors`, a file the manifest lists).
    pub fn prompt(&self, prompt: &str) -> Result<Prompt, RefError> {
        let name = format!("{prompt}.safetensors");
        if !self.files.iter().any(|(f, _)| *f == name) {
            return Err(RefError::Missing {
                path: self.dir.join(&name),
                what: "a prompt the set's manifest does not list".to_string(),
            });
        }
        let path = self.dir.join(&name);
        let st = Safetensors::open(&path).map_err(|e| RefError::Malformed {
            at: path.display().to_string(),
            what: e.to_string(),
        })?;
        Ok(Prompt { path, st })
    }
}

/// One prompt's tensors.
pub struct Prompt {
    path: PathBuf,
    st: Safetensors,
}

impl Prompt {
    fn bytes(&self, name: &str, dtype: &str) -> Result<Vec<[u8; 4]>, RefError> {
        let raw = self.st.raw(name).map_err(|e| RefError::Missing {
            path: self.path.clone(),
            what: format!("the tensor {name} ({e})"),
        })?;
        if raw.dtype.name() != dtype {
            return Err(RefError::Malformed {
                at: format!("{}:{name}", self.path.display()),
                what: format!("{}; the reader takes {dtype}", raw.dtype.name()),
            });
        }
        Ok(raw.bytes.as_chunks::<4>().0.to_vec())
    }

    /// The f32 tensor `name`.
    pub fn f32s(&self, name: &str) -> Result<Vec<f32>, RefError> {
        Ok(self
            .bytes(name, "F32")?
            .into_iter()
            .map(f32::from_le_bytes)
            .collect())
    }

    /// The i32 tensor `name`.
    pub fn i32s(&self, name: &str) -> Result<Vec<i32>, RefError> {
        Ok(self
            .bytes(name, "I32")?
            .into_iter()
            .map(i32::from_le_bytes)
            .collect())
    }

    /// The i32 tensor `name` as ids, a negative one refused by name.
    pub fn ids(&self, name: &str) -> Result<Vec<u32>, RefError> {
        self.i32s(name)?
            .into_iter()
            .map(|v| {
                u32::try_from(v).map_err(|_| RefError::Malformed {
                    at: format!("{}:{name}", self.path.display()),
                    what: format!("the id {v}"),
                })
            })
            .collect()
    }

    /// The names of the prompt's tensors.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.st.names()
    }

    /// Whether the prompt holds the tensor `name`.
    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.st.entry(name).is_some()
    }
}
