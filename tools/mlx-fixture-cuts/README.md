# Metal-only MLX fixture cuts

Rules files for `fixture cut` of a hub checkpoint folder into a Metal fixture: an MLX folder cut in its stored bits, written as `<family>-mlx` under the fixture root, whose `prepare` split is `<family>-mlxsplit`. The Metal gates open both by name (`crates/metal/src/bin/shared/mlx_split.rs`).

The CUDA fixture tier does not read this directory. A cut with a registry row keeps its rules in `tools/fixture-cuts/` (one file per row, held by `a_cut_fixture_is_its_rules_file`) and its directory in `tools/fixture-dirs.tsv`; the files here have neither a row nor a table entry.

    fixture cut <source folder> <out dir> --spec tools/mlx-fixture-cuts/<name>.json

Each file is held to its source's real shard headers and `config.json` by a test in `crates/model-hf/src/cut.rs`.

| file | source | cut |
|---|---|---|
| `qwen38d-mlx.json` | `mlx-community/Qwen3.8-27B-4bit` at `10c35caafbb80f7dc6a7a432cdd11af10a6d4818` | layers 0 to 3 (three delta layers, one full-attention layer), the embedding, the head and the final norm; no vision tower |
| `llama-mlx.json` | `mlx-community/Llama-3.1-8B-Instruct-4bit` at `90215b22ec18e72f623dde2ea7af4097025160e2` | layers 0 to 3 (every layer alike: GQA, SwiGLU), the embedding, the untied head and the final norm |
| `qwen3-mlx.json` | `mlx-community/Qwen3-8B-4bit` at `545dc4251c05440727734bcd94334791f6ab0192` | layers 0 to 3 (every layer alike: GQA with the per-head q/k norms, SwiGLU), the embedding, the untied head and the final norm |
| `qwen3t-mlx.json` | `mlx-community/Qwen3-4B-Instruct-2507-4bit` at `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b` | layers 0 to 3 (every layer alike: GQA with the per-head q/k norms, SwiGLU), the embedding and the final norm; the head is the embedding (the folder has no `lm_head`, its config `tie_word_embeddings` true) |
| `qwen2-mlx.json` | `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` at `019cc73c45c770444708a6dd8690c66243cc5c80` | layers 0 to 3 (every layer alike: GQA of 28 heads over 4 key heads of 128 values with a bias on the q, k and v projections and no head norm, SwiGLU), the embedding, the untied head and the final norm |
| `qwen35d4-mlx.json` | `mlx-community/Qwen3.5-4B-MLX-4bit` at `32f3e8ecf65426fc3306969496342d504bfa13f3` | layers 0 to 3 (three delta layers, one full-attention layer, a dense FFN in each), the embedding and the final norm; the head is the embedding (no `lm_head`, `tie_word_embeddings` true); no vision tower. 119 of 1,221 tensors, 608,777,536 of 3,034,147,328 bytes |
| `kestrel-mlx.json` | `mlx-community/Kestrel-4B-Coder-4bit` at `ba76aeaa3ecce1f7beb1473b7ff833dc31399f0c` | the same cut of the Qwen3.5-4B fine-tune, whose tensor table equals the 4B's (1,221 tensors, 3,034,147,328 bytes); its `config.json` carries the six Unsloth keys the converter ignores by name |
| `qwen35d9-mlx.json` | `mlx-community/Qwen3.5-9B-MLX-4bit` at `938d8919941c6e7efd3c7150eff7fe9d12afa631` | the same layers and a head of its own (`lm_head`), two shards in the folder, one in the cut. 122 of 1,260 tensors, 1,630,988,608 of 5,950,062,560 bytes |
| `qwen35d9q8-mlx.json` | `mlx-community/Qwen3.5-9B-MLX-8bit` at `84f7c2deea248d8df56240f88102def51c7ed5d6` | the 9B's cut over MLX's affine 8-bit weights. 122 of 1,260 tensors, 3,080,513,856 of 10,426,433,504 bytes |
| `inkling2-mlx.json` | `mlx-community/Inkling-2-Mini-4bit` at `9856dc53edead71405f8348930937c3638ff21a2` | 13 of the 24 language layers, every one with all 128 experts, in the GGUF fixture's loop shape: the stem 0-5 (global layer 5), the core 6-11 run three times (global layer 11, a pass boundary each time it closes, the message-gate controllers on the second and third passes) and the coda's layer 20 (MXFP8; layers 0-11 are NVFP4 with a global scale), 25 visits; the model-level message queries sliced to the six core layers, the config's `local_layer_ids` and `loop_config.core_end` set to the cut, the embedding, the untied head, the norms and the final query; no vision tower (`vision_config` null). 615 tensors, 8,708,318,336 bytes |

## The Metal e2e gate's pin of a cut

A row of `crates/metal/src/bin/gate_metal_qwen35moe_e2e` that opens one of these cuts (`Model::Folder`) holds the session's logits to a committed dump of the same cut, `pins/<family>.txt` and `.f32`. The dump is mlx-lm's own modules in f32 over the exact dequant of the cut's 4-bit weights, written on a Mac with mlx-lm (the Metal gates run on the second M1 Pro, `/Users/d1-mac1/venv-mlx/bin/python`):

    tools/mlx-logits.py dump $BLOOMERY_FIXTURE_ROOT/<family>-mlx <family> --ids ID,ID,… --positions 0,1,… --out DIR

The two files go into `pins/`; a hand-written tail of provenance lines (the folder's revision, the command, the mlx-lm and mlx versions) follows the text's `argmax` line, which the gate's reader ignores. The row's band is derived in `row.rs` from the pin's largest logit and held under half the pin's smallest top-2 gap.

## Two rows of one shape: which clauses are the shape's and which the folder's (2026-12-08)

`instance::GATED` holds the keys of the dense rows: `qwen35d4` and `kestrel` share one (Qwen3.5-4B and its fine-tune:
the same tensor table to the byte), `qwen35d9` and `qwen35d9q8` share one (the 9B at 4 and 8 bits), `qwen2` is alone, and so are the
rows that predate the table (added 2026-12-08, so that no verified shape's start says that no gate checked it): `qwen38d`,
`qwen3`, `qwen3t`, `llama` and `lfm3` (the whole folder, not a cut). A key holds no weight type, so each entry names the
width its row ran and a start prints it beside the row (`qwen35d9 (4-bit) and qwen35d9q8 (8-bit)`): a folder of the same
shape at another width reads which widths the gate ran.
By what a clause reads:

- **The folder's** (a row's own): `open` (its config, its tensor map, and the row's key against the key the file
  opens at), `m_mlx` and `m_logits` (this folder's weights against the frozen mlx-lm pin of this row, `pins/<row>.*`).
- **The weight type's**: the 9B's 4-bit and 8-bit folders reach different mat-vec kernels (`quant.metal`: `A4` and
  `A8T`), so every clause runs on each; one 4-bit row does not hold an 8-bit folder (the `rows.rs` test says so).
- **The shape's** (the key and the kernels it compiles; the reference is the same row's own plain run): `d_count`,
  `b_chain`, `c_resume`, `q_*`, `v_*`, `k_cache*`. Kestrel runs them all as well (a clause is a few seconds on a cut),
  but its own reach is the config open, the tensor open and `m_logits` on its own pin.

A clause whose walk the weights' content decides (the plain session's picks, not the shape) can be red on one row of a
key and green on the other: `row.rs`'s `QWEN35D4_SKIPS`, `QWEN35D9_SKIPS` and `QWEN35D9Q8_SKIPS` name each such clause
with the measured red line, and the sibling row holds the clause for the key. The four-layer cuts' logits are flat:
their greedy picks are whitespace and the end-of-text id, which is why a walk can meet a tie or a stop.
