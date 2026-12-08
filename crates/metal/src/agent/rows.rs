//! The rows the Mac server starts by name: data only, no per-model code. The "which files run"
//! table of `docs/mac.md` holds the same rows, and a test holds the two together. A size is the
//! bytes of the files in the repo's listing; a start reads the listing again. A row is verified
//! where a gate runs its shape (`docs/contrib/mac.md`, section 1.1) and unverified where the file
//! only runs: a start that names no variant never takes an unverified row.

use hf::catalog::{Kind, Status};

use super::pick::{Model, Row};

const MLX_GATE: &str =
    "an MLX 4-bit folder of a shape the Metal gate checks on its 4-layer fixture split";

const INKLING_GATE: &str =
    "an MLX 4-bit folder whose cut the Metal gate checks against mlx-lm's own modules";

const CUT_GATE_4: &str =
    "an MLX 4-bit folder whose four-layer cut the Metal gate holds to mlx-lm's logits in f32";

const CUT_GATE_8: &str =
    "an MLX 8-bit folder whose four-layer cut the Metal gate holds to mlx-lm's logits in f32";

const RUNS: Status = Status::Unverified {
    why: "the file runs; no gate checks its shape",
};

/// The folders whose plan reads tensor data, not only the header: a header-only copy holds zeros
/// where the data is, and the seat refuses a zero scale. Such a folder is planned from its whole
/// files, so a pick whose cache lacks them decides it from its bytes alone ([`super::pick::estimate`]).
/// Inkling 2 Mini's NVFP4 experts carry a global scale each as a tensor.
pub(super) static WHOLE_FILES: &[&str] = &["mlx-community/Inkling-2-Mini-4bit"];

/// The folders that hold their model's own image tower (`model.vision_tower.*`): a start by name
/// opens it beside the session unless `--no-mmproj` says otherwise, so the pick asks its bytes of
/// the room ([`super::pick::Model::opens_folder_tower`]). Inkling 2 Mini's, whose tower
/// `vision::inkling2v::seat::mini_device_bytes` sizes.
pub(super) static FOLDER_TOWER: &[&str] = &["mlx-community/Inkling-2-Mini-4bit"];

pub(super) static MODELS: &[Model] = &[
    Model {
        name: "qwen3.6-35b-a3b",
        aliases: &[],
        rows: &[
            Row {
                variant: "mlx-4bit",
                kind: Kind::Folder,
                repo: "mlx-community/Qwen3.6-35B-A3B-4bit",
                bytes: 20_429_169_263,
                status: Status::Verified { evidence: MLX_GATE },
            },
            Row {
                variant: "Q4_K_M",
                kind: Kind::Gguf,
                repo: "lmstudio-community/Qwen3.6-35B-A3B-GGUF",
                bytes: 21_166_757_728,
                status: RUNS,
            },
            Row {
                variant: "UD-Q4_K_XL",
                kind: Kind::Gguf,
                repo: "unsloth/Qwen3.6-35B-A3B-GGUF",
                bytes: 22_360_456_160,
                status: RUNS,
            },
        ],
    },
    Model {
        name: "qwen3-30b-a3b-instruct-2507",
        aliases: &["qwen3"],
        rows: &[
            Row {
                variant: "mlx-4bit",
                kind: Kind::Folder,
                repo: "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit",
                bytes: 17_197_087_380,
                status: Status::Verified { evidence: MLX_GATE },
            },
            Row {
                variant: "Q4_K_M",
                kind: Kind::Gguf,
                repo: "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
                bytes: 18_556_686_752,
                status: RUNS,
            },
        ],
    },
    Model {
        name: "qwen3-coder-30b-a3b-instruct",
        aliases: &["qwen3-coder"],
        rows: &[Row {
            variant: "mlx-4bit",
            kind: Kind::Folder,
            repo: "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit",
            bytes: 17_197_118_924,
            status: Status::Verified { evidence: MLX_GATE },
        }],
    },
    Model {
        name: "qwen3.8-27b",
        aliases: &[],
        rows: &[Row {
            variant: "mlx-4bit",
            kind: Kind::Folder,
            repo: "mlx-community/Qwen3.8-27B-4bit",
            bytes: 16_074_310_928,
            status: Status::Verified { evidence: MLX_GATE },
        }],
    },
    Model {
        name: "lfm3-1.7b",
        aliases: &[],
        rows: &[Row {
            variant: "mlx-4bit",
            kind: Kind::Folder,
            repo: "LiquidAI/LFM3-1.7B-MLX-4bit",
            bytes: 991_133_347,
            status: Status::Verified { evidence: MLX_GATE },
        }],
    },
    Model {
        name: "qwen3.5-4b",
        aliases: &[],
        rows: &[Row {
            variant: "mlx-4bit",
            kind: Kind::Folder,
            repo: "mlx-community/Qwen3.5-4B-MLX-4bit",
            bytes: 3_061_132_920,
            status: Status::Verified {
                evidence: CUT_GATE_4,
            },
        }],
    },
    Model {
        name: "kestrel-4b-coder",
        aliases: &["kestrel"],
        rows: &[Row {
            variant: "mlx-4bit",
            kind: Kind::Folder,
            repo: "mlx-community/Kestrel-4B-Coder-4bit",
            bytes: 3_063_021_571,
            status: Status::Verified {
                evidence: CUT_GATE_4,
            },
        }],
    },
    Model {
        name: "qwen2.5-coder-7b-instruct",
        aliases: &["qwen2.5-coder"],
        rows: &[Row {
            variant: "mlx-4bit",
            kind: Kind::Folder,
            repo: "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
            bytes: 4_295_890_004,
            status: Status::Verified {
                evidence: CUT_GATE_4,
            },
        }],
    },
    Model {
        name: "qwen3.5-9b",
        aliases: &[],
        rows: &[
            Row {
                variant: "mlx-8bit",
                kind: Kind::Folder,
                repo: "mlx-community/Qwen3.5-9B-MLX-8bit",
                bytes: 10_453_446_077,
                status: Status::Verified {
                    evidence: CUT_GATE_8,
                },
            },
            Row {
                variant: "mlx-4bit",
                kind: Kind::Folder,
                repo: "mlx-community/Qwen3.5-9B-MLX-4bit",
                bytes: 5_977_074_591,
                status: Status::Verified {
                    evidence: CUT_GATE_4,
                },
            },
        ],
    },
    Model {
        name: "inkling-2-mini",
        aliases: &["inkling2"],
        rows: &[Row {
            variant: "mlx-4bit",
            kind: Kind::Folder,
            repo: "mlx-community/Inkling-2-Mini-4bit",
            bytes: 17_334_682_159,
            status: Status::Verified {
                evidence: INKLING_GATE,
            },
        }],
    },
    Model {
        name: "ornith-1.5-35b-a3b",
        aliases: &[],
        rows: &[Row {
            variant: "Q4_K_M",
            kind: Kind::Gguf,
            repo: "ornith-ai/Ornith-1.5-35B-A3B-GGUF",
            bytes: 21_713_463_040,
            status: RUNS,
        }],
    },
    Model {
        name: "minicpm-v-4.7-35b-a3b",
        aliases: &[],
        rows: &[Row {
            variant: "Q4_K_M",
            kind: Kind::Gguf,
            repo: "openbmb/MiniCPM-V-4.7-35B-A3B-gguf",
            bytes: 21_166_255_008,
            status: RUNS,
        }],
    },
    Model {
        name: "sage-a1.5",
        aliases: &[],
        rows: &[Row {
            variant: "Q4_K_M",
            kind: Kind::Gguf,
            repo: "InternScience/Sage-A1.5-Q4_K_M-GGUF",
            bytes: 21_713_463_520,
            status: RUNS,
        }],
    },
];

#[cfg(test)]
mod tests {
    use hf::catalog::Kind;

    use super::*;

    /// The page the rows are documented on.
    const MAC_MD: &str = include_str!("../../../../docs/mac.md");

    /// A row as the table holds it: the model's name, the variant, the repo and whether the state
    /// says verified.
    type Entry = (String, String, String, bool);

    /// The rows of the table under "Which files run" in `docs/mac.md`.
    fn documented() -> Vec<Entry> {
        let section = MAC_MD
            .split("\n## ")
            .find(|s| s.starts_with("Which files run"))
            .expect("the page has a section Which files run");
        let mut rows = Vec::new();
        for line in section.lines().filter(|l| l.starts_with('|')).skip(2) {
            let cells: Vec<&str> = line
                .trim()
                .trim_start_matches('|')
                .trim_end_matches('|')
                .split('|')
                .map(str::trim)
                .collect();
            assert_eq!(cells.len(), 4, "{line}");
            let ticked = |cell: &str, nth: usize| -> String {
                cell.split('`')
                    .nth(nth * 2 + 1)
                    .unwrap_or_else(|| panic!("{cell}: no `code` span"))
                    .to_owned()
            };
            let name = cells[0].rsplit('`').nth(1).expect("a name").to_owned();
            let repo = ticked(cells[2], 0);
            assert!(
                cells[2].ends_with(&format!("](https://huggingface.co/{repo})")),
                "{line}: the link is the repo's page"
            );
            let verified = cells[3].starts_with("verified");
            assert!(
                verified || cells[3].starts_with("runs, unverified"),
                "{line}: the state starts with verified or runs, unverified"
            );
            rows.push((name, ticked(cells[1], 0), repo, verified));
        }
        rows
    }

    fn held() -> Vec<Entry> {
        MODELS
            .iter()
            .flat_map(|model| {
                model.rows.iter().map(|row| {
                    (
                        model.name.to_owned(),
                        row.variant.to_owned(),
                        row.repo.to_owned(),
                        row.status.is_verified(),
                    )
                })
            })
            .collect()
    }

    /// The table of `docs/mac.md` and the rows are one set: the same models by name, variants,
    /// repos and verified state. Mutant: a row whose repo or state is edited in one place only.
    #[test]
    fn the_docs_table_holds_the_rows() {
        let (mut doc, mut data) = (documented(), held());
        doc.sort();
        data.sort();
        assert_eq!(doc, data);
    }

    /// The folders planned only from their whole files are rows of the table, and a GGUF set is
    /// planned from its header whatever it is. Mutant: a repo listed here that no row names.
    #[test]
    fn the_whole_files_folders_are_rows_of_the_table() {
        for repo in WHOLE_FILES {
            let row = MODELS
                .iter()
                .flat_map(|model| model.rows)
                .find(|row| row.repo == *repo)
                .unwrap_or_else(|| panic!("{repo} names no row"));
            assert_eq!(row.kind, Kind::Folder, "{repo}");
            assert!(!row.plans_from_header(), "{repo}");
        }
        for row in MODELS.iter().flat_map(|model| model.rows) {
            assert_eq!(
                row.plans_from_header(),
                !WHOLE_FILES.contains(&row.repo),
                "{}",
                row.repo
            );
        }
    }

    /// The folders that hold their model's own image tower are folder rows of the table, and only
    /// Inkling 2 Mini opens one by name. Mutant: a repo listed here that no row names, a GGUF
    /// repo listed.
    #[test]
    fn the_folder_tower_repos_are_folder_rows_of_the_table() {
        for repo in FOLDER_TOWER {
            let row = MODELS
                .iter()
                .flat_map(|model| model.rows)
                .find(|row| row.repo == *repo)
                .unwrap_or_else(|| panic!("{repo} names no row"));
            assert_eq!(row.kind, Kind::Folder, "{repo}");
        }
        let opens: Vec<&str> = MODELS
            .iter()
            .filter(|model| model.opens_folder_tower())
            .map(|model| model.name)
            .collect();
        assert_eq!(opens, ["inkling-2-mini"]);
    }

    /// A model's rows are in rank order: every verified row before any unverified one, so the
    /// first verified row that holds is the best; a variant is named once; a model's name and
    /// aliases are unique across the table; a GGUF variant is a quant tag and a folder is
    /// `mlx-4bit`, or (2026-12-08) `mlx-8bit` where the row is verified by a gate that ran that
    /// folder's weight type: the evidence names the same width as the variant (the 8-bit affine
    /// weights reach their own mat-vec, so a 4-bit gate holds no 8-bit folder). Mutant: an
    /// `mlx-8bit` row with the 4-bit evidence, or unverified.
    #[test]
    fn the_rows_are_ranked_and_named_once() {
        let mut names = Vec::new();
        for model in MODELS {
            names.push(model.name);
            names.extend(model.aliases);
            let verified: Vec<bool> = model.rows.iter().map(|r| r.status.is_verified()).collect();
            assert!(
                verified.windows(2).all(|w| w[0] >= w[1]),
                "{}: an unverified row ranks above a verified one",
                model.name
            );
            let mut variants: Vec<&str> = model.rows.iter().map(|r| r.variant).collect();
            variants.sort_unstable();
            variants.dedup();
            assert_eq!(variants.len(), model.rows.len(), "{}", model.name);
            for row in model.rows {
                match row.kind {
                    Kind::Folder => match (row.variant, &row.status) {
                        ("mlx-4bit", _) => {}
                        ("mlx-8bit", Status::Verified { evidence }) => assert!(
                            evidence.contains("8-bit"),
                            "{}: an mlx-8bit row's gate ran another width: {evidence}",
                            model.name
                        ),
                        (other, _) => panic!(
                            "{}: the folder variant {other} has no gate that ran its weights",
                            model.name
                        ),
                    },
                    Kind::Gguf => assert!(row.variant.contains("Q4_K"), "{}", model.name),
                }
            }
        }
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "{names:?}");
    }
}
