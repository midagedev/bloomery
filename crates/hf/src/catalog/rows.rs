//! The catalog's rows: data only, no per-model code. A revision is a commit read from a table the repo
//! already carries (`tools/census/stubs.tsv`, a registry fixture row, a profile or a header README) or
//! from the hub's listing, as the row's note says; a row without one is [`FLOATING`](super::FLOATING) and
//! unverified. A size is a decimal byte count: exact where one of those holds the file, else the docs'
//! figure at 0.1 GB, an estimate the listing replaces.

use super::{Format, Kind, Model, Row, Status};

pub(super) static MODELS: &[Model] = &[
    Model {
        name: "deepseek-v4.1-flash",
        aliases: &["ds41"],
        seat: "ds41",
        arch: "deepseek41",
        rows: &[
            Row {
                variant: "bq3km",
                kind: Kind::Gguf,
                repo: "midagedev/DeepSeek-V4.1-Flash-1017-GGUF",
                revision: "480bb14b8d9a18310d7b760de607d32e0c1c1ee7",
                format: Format::Gguf3,
                bytes: Some(347_428_899_424),
                status: Status::Verified {
                    evidence: "README Use table and docs/models.md recommend this file (bloomery-quantize with the engine's imatrix: lower KLD than the Q3_K_M on English, Korean and code at the same speed, docs/cards/bq3km-ship.card); revision and size from the hub listing",
                },
            },
            Row {
                variant: "Q3_K_M",
                kind: Kind::Gguf,
                repo: "vcruz305/DeepSeek-V4.1-Flash-GGUF",
                revision: "c4a085541cb53f67ee5e57b63d255e80cef286e7",
                format: Format::Gguf3,
                bytes: Some(347_271_472_288),
                status: Status::Unverified {
                    why: "explicit only: the previous default, the reference sets' file; revision and size from tools/census/stubs.tsv",
                },
            },
            Row {
                variant: "Q8_0",
                kind: Kind::Gguf,
                repo: "vcruz305/DeepSeek-V4.1-Flash-GGUF",
                revision: "c4a085541cb53f67ee5e57b63d255e80cef286e7",
                format: Format::Gguf8,
                bytes: Some(507_954_227_008),
                status: Status::Unverified {
                    why: "explicit only: revision and size from tools/census/stubs.tsv; no doc or gate names this file",
                },
            },
            Row {
                variant: "UD-IQ3_XXS",
                kind: Kind::Gguf,
                repo: "unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
                revision: "2688c0c3c2c3b052ec4f6d10a8417b0ef7ee4eba",
                format: Format::Gguf3,
                bytes: Some(394_736_596_867),
                status: Status::Unverified {
                    why: "explicit only: revision and size from the hub listing and the files as served; no stubs.tsv row, no gate names this file",
                },
            },
        ],
    },
    Model {
        name: "glm-5.3-flash",
        aliases: &["glm"],
        seat: "glm",
        arch: "glm5next",
        rows: &[
            Row {
                variant: "UD-Q4_K_XL",
                kind: Kind::Gguf,
                repo: "unsloth/GLM-5.3-Flash-GGUF",
                revision: "a38483c8cd5df544f53d70fb281afe97369d5ab6",
                format: Format::Gguf4,
                bytes: Some(199_707_321_472),
                status: Status::Verified {
                    evidence: "README Use table and docs/models.md recommend this file; revision and size from tools/census/stubs.tsv",
                },
            },
            Row {
                variant: "Q8_0",
                kind: Kind::Gguf,
                repo: "unsloth/GLM-5.3-Flash-GGUF",
                revision: "a38483c8cd5df544f53d70fb281afe97369d5ab6",
                format: Format::Gguf8,
                bytes: Some(340_981_966_208),
                status: Status::Unverified {
                    why: "explicit only: revision and size from tools/census/stubs.tsv; no doc or gate names this file",
                },
            },
        ],
    },
    Model {
        name: "qwen3.8-flash-next",
        aliases: &["qwen38"],
        seat: "qwen38",
        arch: "qwen4exp",
        rows: &[
            Row {
                variant: "UD-Q4_K_XL",
                kind: Kind::Gguf,
                repo: "unsloth/Qwen3.8-Flash-Next-GGUF",
                revision: "766911a6b7369840a91dbcd95f9f997acaab6cd6",
                format: Format::Gguf4,
                bytes: Some(111_334_654_784),
                status: Status::Verified {
                    evidence: "README Use table and docs/models.md recommend this file; revision and size from tools/census/stubs.tsv",
                },
            },
            Row {
                variant: "UD-Q3_K_XL",
                kind: Kind::Gguf,
                repo: "unsloth/Qwen3.8-Flash-Next-GGUF",
                revision: "766911a6b7369840a91dbcd95f9f997acaab6cd6",
                format: Format::Gguf3,
                bytes: Some(89_986_353_824),
                status: Status::Verified {
                    evidence: "docs/models.md says this file runs; revision and size from tools/census/stubs.tsv",
                },
            },
            Row {
                variant: "nvfp4",
                kind: Kind::Folder,
                repo: "nvidia/Qwen3.8-Flash-Next-NVFP4",
                revision: "fc694b54fb0174e0913e6adf86691ef85a4ead47",
                format: Format::Nvfp4,
                bytes: Some(132_700_000_000),
                status: Status::Verified {
                    evidence: "README Use table; gate-gpu-qwen4exp-nvfp4 runs this folder; revision from crates/hf/tests/fixtures/quant-configs/README.md, size from docs/dgx-spark.md (rounded to 0.1 GB)",
                },
            },
            Row {
                variant: "fp4-local",
                kind: Kind::Folder,
                repo: "nvidia/Qwen3.8-Flash-Next-FP4-Local",
                revision: "b9ce18a6887e18c089fdea8509a33e63429a3300",
                format: Format::Fp4Local,
                bytes: Some(102_300_000_000),
                status: Status::Verified {
                    evidence: "README Use table; revision from crates/hf/tests/fixtures/quant-configs/README.md, size from docs/dgx-spark.md (rounded to 0.1 GB)",
                },
            },
            Row {
                variant: "Q8_0",
                kind: Kind::Gguf,
                repo: "unsloth/Qwen3.8-Flash-Next-GGUF",
                revision: "766911a6b7369840a91dbcd95f9f997acaab6cd6",
                format: Format::Gguf8,
                bytes: Some(188_225_033_248),
                status: Status::Unverified {
                    why: "explicit only: revision and size from tools/census/stubs.tsv; no doc or gate names this file",
                },
            },
        ],
    },
    Model {
        name: "qwen3.8-27b",
        aliases: &[],
        seat: "qwen3",
        arch: "qwen35",
        rows: &[
            Row {
                variant: "Q4_K_M",
                kind: Kind::Gguf,
                repo: "lmstudio-community/Qwen3.8-27B-GGUF",
                revision: "5a7da681f60570ab5b439a587e912d2e5eddb582",
                format: Format::Gguf4,
                bytes: Some(16_810_714_336),
                status: Status::Verified {
                    evidence: "the qwen38d profile's file (tools/ref/models/qwen38d.sh); revision and size from tools/ref/dense-logits.py",
                },
            },
            Row {
                variant: "nvfp4",
                kind: Kind::Folder,
                repo: "nvidia/Qwen3.8-27B-NVFP4",
                revision: "482ca0f3832238542f8f5295dde86b5f22711d80",
                format: Format::Nvfp4,
                bytes: None,
                status: Status::Verified {
                    evidence: "the qwen3 seat serves this folder (the dense gate's NVFP4 cut); revision from crates/hf/tests/fixtures/checkpoint-headers/README.md; size not recorded",
                },
            },
        ],
    },
    Model {
        name: "qwen3.6-35b-a3b",
        aliases: &[],
        seat: "qwen3",
        arch: "qwen35moe",
        rows: &[Row {
            variant: "Q4_K_M",
            kind: Kind::Gguf,
            repo: "lmstudio-community/Qwen3.6-35B-A3B-GGUF",
            revision: "68a34855558af61cbef0324d31f411be8a506b08",
            format: Format::Gguf4,
            bytes: Some(21_166_757_728),
            status: Status::Verified {
                evidence: "docs/models.md recommends this file; revision from crates/model/src/arch/registry.rs, size from crates/hf/tests/fixtures/lmstudio-community-qwen3-6-35b-a3b-gguf.json",
            },
        }],
    },
    Model {
        name: "qwen3-30b-a3b-instruct-2507",
        aliases: &["qwen3"],
        seat: "qwen3",
        arch: "qwen3moe",
        rows: &[
            Row {
                variant: "Q4_K_M",
                kind: Kind::Gguf,
                repo: "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
                revision: "eea7b2be5805a5f151f8847ede8e5f9a9284bf77",
                format: Format::Gguf4,
                bytes: Some(18_556_686_752),
                status: Status::Verified {
                    evidence: "README Use table and docs/models.md recommend this file; revision and size from tools/census/stubs.tsv",
                },
            },
            Row {
                variant: "Q8_0",
                kind: Kind::Gguf,
                repo: "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
                revision: "eea7b2be5805a5f151f8847ede8e5f9a9284bf77",
                format: Format::Gguf8,
                bytes: Some(32_483_932_576),
                status: Status::Unverified {
                    why: "explicit only: revision and size from tools/census/stubs.tsv; no doc or gate names this file",
                },
            },
        ],
    },
    Model {
        name: "minicpm-v-4.7-35b-a3b",
        aliases: &[],
        seat: "qwen3",
        arch: "qwen35moe",
        rows: &[Row {
            variant: "Q4_K_M",
            kind: Kind::Gguf,
            repo: "openbmb/MiniCPM-V-4.7-35B-A3B-gguf",
            revision: "main",
            format: Format::Gguf4,
            bytes: None,
            status: Status::Unverified {
                why: "no revision is pinned in the repo's tables; docs/models.md names this file; size not recorded",
            },
        }],
    },
    Model {
        name: "sage-a1.5",
        aliases: &[],
        seat: "qwen3",
        arch: "qwen35moe",
        rows: &[Row {
            variant: "Q4_K_M",
            kind: Kind::Gguf,
            repo: "InternScience/Sage-A1.5-Q4_K_M-GGUF",
            revision: "main",
            format: Format::Gguf4,
            bytes: Some(21_700_000_000),
            status: Status::Unverified {
                why: "no revision is pinned in the repo's tables; docs/models.md names this file and its size (rounded to 0.1 GB)",
            },
        }],
    },
    Model {
        name: "mimo-v2.6-flash",
        aliases: &["mimo2"],
        seat: "mimo2",
        arch: "mimo2",
        rows: &[Row {
            variant: "MXFP4",
            kind: Kind::Gguf,
            repo: "ggml-org/MiMo-V2.6-Flash-MOPD-GGUF",
            revision: "e6d4bced739310a721eefad4c247ec7e0247c89d",
            format: Format::Mxfp4,
            bytes: Some(167_369_465_152),
            status: Status::Verified {
                evidence: "README Use table and docs/models.md recommend this file; revision and size from tools/census/stubs.tsv",
            },
        }],
    },
    Model {
        name: "minimax-m3.1-flash",
        aliases: &["minimaxm3"],
        seat: "minimaxm3",
        arch: "minimax-m3",
        rows: &[Row {
            variant: "nvfp4",
            kind: Kind::Folder,
            repo: "MiniMaxAI/MiniMax-M3.1-Flash",
            revision: "76faee1b4ac0f412e547781172e94548a6526a88",
            format: Format::Nvfp4,
            bytes: Some(250_100_000_000),
            status: Status::Verified {
                evidence: "docs/models.md lists this folder; revision from tools/fixture-cuts/minimaxm31.json, size from docs/models.md (rounded to 0.1 GB)",
            },
        }],
    },
    Model {
        name: "minimax-m3",
        aliases: &[],
        seat: "minimaxm3",
        arch: "minimax-m3",
        rows: &[Row {
            variant: "UD-IQ4_XS",
            kind: Kind::Gguf,
            repo: "unsloth/MiniMax-M3-GGUF",
            revision: "main",
            format: Format::Gguf4,
            bytes: Some(208_500_000_000),
            status: Status::Unverified {
                why: "docs/models.md says no gate runs on this file; no revision is pinned; size from docs/models.md (rounded to 0.1 GB)",
            },
        }],
    },
    Model {
        name: "muse-spark-open-816b-a42b",
        aliases: &["musespark"],
        seat: "musespark",
        arch: "muse-spark",
        rows: &[Row {
            variant: "UD-IQ2_XXS",
            kind: Kind::Gguf,
            repo: "unsloth/Muse-Spark-Open-816B-A42B-GGUF",
            revision: "c00670568b6c",
            format: Format::Gguf2,
            bytes: Some(225_600_000_000),
            status: Status::Unverified {
                why: "the revision is known only as the 12-character prefix in crates/model/src/arch/registry.rs; size from tools/ref/models/muse-spark.sh (rounded to 0.1 GB)",
            },
        }],
    },
    Model {
        name: "nemotron-3-nano-4b",
        aliases: &["nemotron"],
        seat: "nemotron",
        arch: "nemotron_h",
        rows: &[Row {
            variant: "Q4_K_M",
            kind: Kind::Gguf,
            repo: "nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF",
            revision: "ba223d14e45525f7fae81db77ea8cabeb2fc6c25",
            format: Format::Gguf4,
            bytes: Some(2_837_072_864),
            status: Status::Verified {
                evidence: "docs/models.md lists this file; revision and size from crates/model/src/arch/registry.rs",
            },
        }],
    },
    Model {
        name: "nemotron-3.5-bolt-74b-a9b",
        aliases: &[],
        seat: "nemotron",
        arch: "nemotron_h_moe",
        rows: &[Row {
            variant: "24GB",
            kind: Kind::Gguf,
            repo: "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF",
            revision: "e0fecb69cb3e5e4c5e8a056fa2aec98c78e91246",
            format: Format::Gguf2,
            bytes: None,
            status: Status::Unverified {
                why: "crates/model/src/arch/registry.rs: the maintainers' copy was not compared with this revision; size not recorded",
            },
        }],
    },
    Model {
        name: "nemotron-3.5-lightning-30b-a3b",
        aliases: &[],
        seat: "nemotron",
        arch: "nemotron_h_moe",
        rows: &[Row {
            variant: "UD-Q4_K_XL",
            kind: Kind::Gguf,
            repo: "unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
            revision: "f2d3fe3694501008786e81e5f20360cbf715496a",
            format: Format::Gguf4,
            bytes: None,
            status: Status::Unverified {
                why: "revision from a header fixture (crates/hf/tests/fixtures/checkpoint-headers/README.md), the maintainers' copy was not compared with it; size not recorded",
            },
        }],
    },
    Model {
        name: "solar-open2-250b",
        aliases: &["solar2"],
        seat: "solar2",
        arch: "solar-open2",
        rows: &[Row {
            variant: "Q4_K_M",
            kind: Kind::Gguf,
            repo: "llamaraspberryrabbit/Solar-Open2-250B-GGUF",
            revision: "6e78cf22866264a9e3052c2f02ca056bf79c9ac9",
            format: Format::Gguf4,
            bytes: Some(151_800_000_000),
            status: Status::Verified {
                evidence: "README Use table and docs/models.md; revision from crates/model/src/arch/registry.rs, size from docs/models.md (rounded to 0.1 GB)",
            },
        }],
    },
    Model {
        name: "ernie-5.5-flash-preview",
        aliases: &["ernie55"],
        seat: "ernie55",
        arch: "ernie5_5",
        rows: &[
            Row {
                variant: "F8M4",
                kind: Kind::Gguf,
                repo: "midagedev/ERNIE-5.5-Flash-Preview-GGUF",
                revision: "fa6330082b8d786502cabbdd7b95cdafa26e298b",
                format: Format::Fp8Mxfp4,
                bytes: Some(155_077_929_376),
                status: Status::Verified {
                    evidence: "the 0.3.17 release sitting and its real-file looks served this file; bloomery-quantize's lossless repack of the folder row below (docs/quantize.md); revision and size from the upload",
                },
            },
            Row {
                variant: "fp8-mxfp4",
                kind: Kind::Folder,
                repo: "baidu/ERNIE-5.5-Flash-Preview",
                revision: "ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe",
                format: Format::Fp8Mxfp4,
                bytes: Some(165_882_599_176),
                status: Status::Unverified {
                    why: "the ernie55 seat has not served this folder on a card; revision and the tensors' data bytes (the safetensors headers not counted) from tools/fixture-cuts/ernie55.json",
                },
            },
        ],
    },
    Model {
        name: "inkling-2-mini",
        aliases: &["inkling2"],
        seat: "inkling2",
        arch: "inkling2",
        rows: &[Row {
            variant: "UD-Q4_K_XL",
            kind: Kind::Gguf,
            repo: "unsloth/Inkling-2-Mini-GGUF",
            // The root file of this commit is the one the maintainers run; the repo's head holds
            // another build under the same name (llama.cpp mainline's), so the row never floats.
            // The repo's DSpark draft files are no part of the row: a start fetches the set alone.
            revision: "ae9327c5fbc7333116ba32eee78bb5d2bbefae4f",
            format: Format::Gguf4,
            bytes: Some(17_629_759_456),
            status: Status::Verified {
                evidence: "the 0.3.18 release sitting's RTX 5090 rows (README Status) served this file, and its sha256 is the hub's at this revision (read on the maintainers' two machines); revision, size and digest from the hub listing (crates/hf/tests/fixtures/unsloth-inkling-2-mini-gguf.json)",
            },
        }],
    },
    Model {
        name: "glm-5.4",
        aliases: &["glmloop"],
        seat: "glmloop",
        arch: "glm-loop",
        rows: &[Row {
            variant: "IQ2_XXS-Q3_K",
            kind: Kind::Gguf,
            repo: "midagedev/GLM-5.4-GGUF",
            revision: "f834a7eaa249d57b57063cd030dfe2dfe79b6495",
            format: Format::Gguf2,
            bytes: Some(240_252_006_112),
            status: Status::Verified {
                evidence: "docs/models.md recommends this file; at full size it answered five prompts in bloomery-serve on one RTX 5090 with 251 GiB of RAM (pull request 1461, docs/cards/glm54-conv-forms.card); revision and size from the hub listing, the maintainers' copy has the listed sizes and equals the hub's file in four 64 KiB reads a shard",
            },
        }],
    },
    Model {
        name: "qwen4-35b-a3b",
        aliases: &[],
        seat: "qwen38",
        arch: "qwen4exp",
        rows: &[Row {
            variant: "UD-Q4_K_XL",
            kind: Kind::Gguf,
            repo: "unsloth/Qwen4-35B-A3B-GGUF",
            revision: "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
            format: Format::Gguf4,
            bytes: Some(36_239_364_384),
            status: Status::Verified {
                evidence: "docs/models.md recommends this file; the 0.4.15 release sitting served it on one RTX 5090 (docs/numbers.md, docs/cards/rel0415-q4.card); revision and size from the hub listing, the maintainers' copy has the listed sizes and equals the hub's file in four 64 KiB reads a shard",
            },
        }],
    },
    Model {
        name: "mistral-5-nano",
        aliases: &["mistral5"],
        seat: "mistral5",
        arch: "mistral5",
        rows: &[Row {
            variant: "mxfp4",
            kind: Kind::Folder,
            repo: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            // The hub answers mistralai/Mistral-5-Nano-95B with a redirect to this repo.
            revision: "001e8a39c5a0559a4da5683056bcc5547f0a2a18",
            format: Format::Mxfp4,
            bytes: Some(63_329_284_335),
            status: Status::Verified {
                evidence: "the README's RTX 5090 and DGX Spark rows and docs/models.md name this folder; the 0.4.15 release sitting served it (docs/numbers.md, docs/cards/rel0415-m5.card); revision and size from the hub listing, the four shards' sha256 are the maintainers' copy's",
            },
        }],
    },
    Model {
        name: "muse-glimmer-1.5-30b",
        aliases: &["muse-glimmer-1.5", "glimmer"],
        seat: "glimmer",
        arch: "muse-glimmer",
        rows: &[
            Row {
                variant: "nvfp4",
                kind: Kind::Folder,
                repo: "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
                revision: "10be8b0abc62ea899ac715f7d9ad29517b203604",
                format: Format::Nvfp4,
                bytes: Some(17_430_112_590),
                status: Status::Verified {
                    evidence: "the README's RTX 5090 and DGX Spark rows and docs/models.md name this folder; the 0.4.15 release sitting served it (docs/numbers.md); revision and size from the hub listing, the shards' sha256 are the maintainers' copy's",
                },
            },
            Row {
                variant: "Q4_K",
                kind: Kind::Gguf,
                repo: "meta-models/Muse-Glimmer-1.5-30B-GGUF",
                revision: "916bf4e6737f6e99751310a7d4c569f21da516aa",
                format: Format::Gguf4,
                bytes: Some(15_686_273_440),
                status: Status::Verified {
                    evidence: "the README's RTX 5090 rows and docs/models.md name this file; the 0.4.15 release sitting served it (docs/numbers.md); revision and size from the hub listing, its sha256 is the maintainers' copy's",
                },
            },
        ],
    },
    Model {
        name: "hy4.1-flash",
        aliases: &["hy4"],
        seat: "hy4",
        arch: "hy_v4_flash",
        rows: &[
            Row {
                variant: "FAST",
                kind: Kind::Gguf,
                repo: "midagedev/Hy4.1-flash-GGUF",
                revision: "592c2e9d849326a004e3840723b4ccd7b9876ed7",
                format: Format::Gguf4,
                bytes: Some(152_207_229_888),
                status: Status::Verified {
                    evidence: "docs/models.md names this file for a start by name; the 0.4.15 archives served it on one RTX 5090 and on a DGX Spark (docs/numbers.md, docs/cards/rel0415-hy41-code.card); revision and size from the hub listing, the maintainers' copy has the listed sizes and equals the hub's file in four 64 KiB reads a shard",
                },
            },
            Row {
                variant: "Q4_K_M",
                kind: Kind::Gguf,
                repo: "Xylolabs/Hy4.1-flash-GGUF",
                revision: "0ae931e3a7aa20fc261a473268574b54d087a0fb",
                format: Format::Gguf4,
                bytes: Some(133_453_292_576),
                status: Status::Unverified {
                    why: "explicit only: the publisher rebuilt this file on 2026-12-25 with other expert types and the commit the maintainers ran (docs/cards/hy41s-final.card) is gone, so no run of this one is recorded; text only; revision and size from the hub listing",
                },
            },
        ],
    },
    Model {
        name: "hy4-flash",
        aliases: &[],
        seat: "hy4",
        arch: "hy_v4_flash",
        rows: &[Row {
            variant: "Q4_K_M",
            kind: Kind::Gguf,
            repo: "AngelSlim/Hy4-flash-GGUF",
            revision: "c50d4dd30be42f2b91138e5731de0e2f32ad56b2",
            format: Format::Gguf4,
            bytes: Some(168_347_133_632),
            status: Status::Verified {
                evidence: "docs/models.md recommends this file; it ran whole on a DGX Spark (docs/numbers.md, docs/cards/hy41s-final.card); revision and size from the hub listing, the maintainers' copy has the listed sizes and equals the hub's file in four 64 KiB reads a shard",
            },
        }],
    },
    Model {
        name: "amazon-ergo",
        aliases: &["ergo"],
        seat: "ergo",
        arch: "ergo",
        rows: &[Row {
            variant: "mixed",
            kind: Kind::Gguf,
            repo: "midagedev/Amazon-Ergo-GGUF",
            revision: "3b681699ce8ae8101df1cf1fa5fbb3a4b4d9d3b4",
            format: Format::Gguf2,
            bytes: Some(336_043_776_352),
            status: Status::Verified {
                evidence: "docs/models.md recommends this file; it ran on one RTX 5090 with 251 GiB of RAM (docs/numbers.md, docs/cards/ergo-mixed-ws.card); revision and size from the hub listing",
            },
        }],
    },
    Model {
        name: "ling-3.3-flash",
        aliases: &["ling33"],
        seat: "ling33",
        arch: "bailingmoe3",
        rows: &[Row {
            variant: "IQ2_XXS-Q3_K",
            kind: Kind::Gguf,
            repo: "midagedev/Ling-3.3-flash-GGUF",
            revision: "27f7524a844dd541a0cc7776cc3ec71147bb968f",
            format: Format::Gguf2,
            bytes: Some(183_178_957_184),
            status: Status::Verified {
                evidence: "docs/models.md names this file and docs/numbers.md has its speed rows on one RTX 5090; the revision is the maintainers' upload and the size is the sum of the 12 shards it holds",
            },
        }],
    },
];
