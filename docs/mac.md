# bloomery on Apple Silicon

bloomery runs on a Mac's GPU through its own Metal backend: `bloomery-serve-metal` serves the llama-server HTTP API,
and `generate_metal` runs one prompt from the command line. The host side is Rust; the kernels are Metal Shading
Language. Two architectures run on a build after 0.3.9: `qwen35moe` (Qwen3.6-35B-A3B and files with its shapes) and
`qwen3moe` (Qwen3-30B-A3B); a build after 0.3.10 adds `lfm3` (LFM3-1.7B) and a build after 0.3.15 adds `inkling2` (Inkling 2 Mini) ([which files](#which-files-run)). The release carries a signed and notarized Apple
Silicon build; building from source works too. The port's map and design are in [`contrib/mac.md`](contrib/mac.md) and issue
[#593](https://github.com/midagedev/bloomery/issues/593).

## What you need

- An Apple Silicon Mac with macOS 26.2 or newer; an older macOS is refused by name at the start
  (`crates/metal/src/device.rs`). Run on an M1 Pro and an M4 Pro 48 GB here, and on an M3 Ultra and an M5 Ultra by
  [@avlp12](https://github.com/avlp12) (#593).
- Memory: after the open, the model holds 20.3 GB (MLX 4-bit) or 21.8 GB (Q4_K_M) of device memory at a 4,096-row
  context, measured on the M4 Pro. A 48 GB Mac is tested. A 32 GB Mac (M1 Pro) opened and decoded two other Q4_K_M
  files of this shape ([below](#which-files-run)). The GPU working set Metal reports was 0.78 × RAM on the three Macs
  measured (24.96 GiB on an M1 Pro 32 GB, 37.44 GiB on an M4 Pro 48 GB); above 48 GB it is unverified.
- To build from source: [rustup](https://rustup.rs), whose `cargo` comes first in `PATH` (Homebrew's `rust` builds
  with its stable compiler and fails on the pinned crates). `rust-toolchain.toml` pins the toolchain (stable 1.99.1), and
  rustup installs it on the first build. The Metal backend links no CUDA code, so plain `cargo` builds it. Xcode's Metal toolchain is
  optional: with `xcrun metal` the build writes a metallib, and without it the kernels compile from their embedded
  source when the binary starts (the release's binaries do this). Every number and gate here ran the source path;
  the metallib path builds, and its gates have not run on the maintainers' Macs. If you have the toolchain (`xcodebuild -downloadComponent MetalToolchain`),
  please run `just lab-metal` and report the output (why: [`contrib/mac.md`](contrib/mac.md), section 1.3).

## Install

```sh
brew install midagedev/tap/bloomery
# or the installer: the latest release, sha256-checked, symlinks into ~/.local/bin
curl -fsSL https://raw.githubusercontent.com/midagedev/bloomery/main/tools/release/install.sh | sh
```

Both install `bloomery-serve-metal`, `generate_metal` and the converter as `bloomery-prepare`. The tarball
`bloomery-<version>-macos-arm64-metal.tar.gz` on the [releases page](https://github.com/midagedev/bloomery/releases)
holds the same three binaries under `bin/` (the converter as `prepare`). The commands below spell the source build's
`target/release/` paths; a Homebrew binary runs by its name, and an installer one as `~/.local/bin/<name>` unless
`~/.local/bin` is on your `PATH`.

If Homebrew stops with "Your Command Line Tools are too outdated", update the Command Line Tools in Software Update,
or use the installer line, which needs no build tools. The formula has no bottle, so Homebrew checks the build tools
before it installs it. This was seen on macOS 27.0.1 with Command Line Tools 26.5.

## Build from source

```sh
git clone https://github.com/midagedev/bloomery && cd bloomery
cargo build --release -p bloomery-metal --bin bloomery-serve-metal --bin generate_metal \
  -p bloomery-model-hf --bin prepare
```

## Which files run

`bloomery-serve-metal --model NAME` starts a model of this table by its name: the first verified row that fits this
Mac's memory ([Serve](#serve)). A row whose state is "runs, unverified" starts only when named, `--model NAME:VARIANT`.
`crates/metal/src/agent/rows.rs` holds these rows as data, and a test holds this table to it.

| Model (`--model`) | Variant | Repo | State |
|---|---|---|---|
| Qwen3.6-35B-A3B (`qwen3.6-35b-a3b`) | `mlx-4bit` | [`mlx-community/Qwen3.6-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit) | verified on the 4-layer fixture split; the numbers are below |
| Qwen3.6-35B-A3B (`qwen3.6-35b-a3b`) | `Q4_K_M` | [`lmstudio-community/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/lmstudio-community/Qwen3.6-35B-A3B-GGUF) | runs, unverified |
| Qwen3.6-35B-A3B (`qwen3.6-35b-a3b`) | `UD-Q4_K_XL` | [`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | runs, unverified, text only. Release 0.3.9 refuses it: its Q8_0, Q5_K and f32 tensors |
| Qwen3-30B-A3B-Instruct-2507 (`qwen3-30b-a3b-instruct-2507`) | `mlx-4bit` | [`mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit`](https://huggingface.co/mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit) | verified on the 4-layer fixture split, on a build after 0.3.9, text only. Release 0.3.9 refuses it: architecture `qwen3moe` |
| Qwen3-30B-A3B-Instruct-2507 (`qwen3-30b-a3b-instruct-2507`) | `Q4_K_M` | [`unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF`](https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF) | runs, unverified, text only |
| Qwen3-Coder-30B-A3B-Instruct (`qwen3-coder-30b-a3b-instruct`) | `mlx-4bit` | [`mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit) | verified on a build after 0.3.10, text only, on Qwen3-30B-A3B's 4-layer fixture split: it has those shapes (`qwen3moe`), and the gate does not open its folder. Its XML tool calls parse into OpenAI `tool_calls` |
| Qwen3.8-27B (`qwen3.8-27b`) | `mlx-4bit` | [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) | verified on a build after 0.3.10, text only, on a 4-layer cut of the folder in its stored bits (three delta layers, one attention layer, a dense FFN in each): its logits at positions 0 to 3 match mlx-lm's in f32 within 0.01 |
| Qwen3.5-4B (`qwen3.5-4b`) | `mlx-4bit` | [`mlx-community/Qwen3.5-4B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit) | verified on the 0.4.6 tree, text only (the vision tower is skipped), on a 4-layer cut of the folder in its stored bits (three delta layers, one attention layer, a dense FFN in each; gate row `qwen35d4`): its logits at the pin's four steps match mlx-lm's in f32 within 0.015 (worst measured 2.1e-3, every pick the pin's argmax), and the gate's pass, verify, lookup-draft, prompt-cache, cache-file, slot-file and restore clauses hold the cut to its own plain session. It thinks by default: `"reasoning_effort": "none"` turns that off. The folder holds no MTP tensor, so there is no MTP draft |
| Kestrel-4B-Coder (`kestrel-4b-coder`) | `mlx-4bit` | [`mlx-community/Kestrel-4B-Coder-4bit`](https://huggingface.co/mlx-community/Kestrel-4B-Coder-4bit) | verified on the 0.4.6 tree, text only, Apache-2.0, a coding model (`--model kestrel` too): a 2026-11 fine-tune of Qwen3.5-4B with that model's tensor table to the byte, on a 4-layer cut of the folder (gate row `kestrel`, the `qwen35d4` row's shape over its own weights): its logits at the pin's four steps match mlx-lm's in f32 within 0.015 (worst measured 1.2e-3). Its config carries six keys the open ignores by name (`model_name`, `num_nextn_predict_layers`, `pad_token_id`, `unsloth_fixed_mtp`, `unsloth_version`, the text config's `torch_dtype`); `num_nextn_predict_layers` is 1 and the folder holds no tensor of that layer, so the start line says the trunk is read, the trunk does not depend on it, and no MTP draft exists. An unknown seventh key still refuses the folder. It thinks by default as Qwen3.5-4B does |
| Qwen2.5-Coder-7B-Instruct (`qwen2.5-coder-7b-instruct`) | `mlx-4bit` | [`mlx-community/Qwen2.5-Coder-7B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit) | verified on the 0.4.6 tree, text only, a coding model (`--model qwen2.5-coder` too), on a 4-layer cut of the folder in its stored bits (28 heads over 4 key heads of 128 with a bias on q, k and v, a dense FFN of 18944; gate row `qwen2`): its logits at the pin's steps match mlx-lm's in f32 within 0.02 (worst measured 1.7e-2), and the pass, prompt-cache, cache-file and slot-file clauses hold the cut to its own plain session. The verify pass does not serve it (its biased 4-bit P1 has no M-row mat-vec), so it takes no lookup or MTP draft and the gate skips the verify and lookup clauses by name. It does not think |
| Qwen3.5-9B (`qwen3.5-9b`) | `mlx-8bit` | [`mlx-community/Qwen3.5-9B-MLX-8bit`](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-8bit) | verified on the 0.4.6 tree, text only, on a 4-layer cut of the folder in its stored 8-bit bits (gate row `qwen35d9q8`: the 8-bit affine weights reach their own mat-vec, so the 4-bit row does not hold this folder): its logits at the pin's four steps match mlx-lm's in f32 within 0.024 (worst measured 5.1e-4), and the gate's pass, verify, lookup-draft, restore, cache-file and slot-file clauses hold the cut to its own plain session, except the two prompt-cache clauses (`k_cache`, `k_cache_lookup`) this row skips by name: on this cut the plain session's third pick is the end-of-text id, where a server request ends (3 of the 16 ids the clause compares). The 4-bit row holds those clauses for the shape, but its weights reach other kernels, so this folder's prompt cache has no gate of its own. It thinks by default. The repo [`mlx-community/Qwen3.5-9B-8bit`](https://huggingface.co/mlx-community/Qwen3.5-9B-8bit) holds the same weights (checked 2026-12-08 against the hub's file listings: the two shards' LFS hashes, the config, the index and the tokenizer are identical; only the README differs, so the row's bytes are this repo's by 1,422) |
| Qwen3.5-9B (`qwen3.5-9b`) | `mlx-4bit` | [`mlx-community/Qwen3.5-9B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit) | verified on the 0.4.6 tree, text only, on a 4-layer cut of the folder in its stored bits (gate row `qwen35d9`): its logits at the pin's four steps match mlx-lm's in f32 within 0.024 (worst measured 4.0e-4), and the gate's pass, verify, lookup-draft, prompt-cache, cache-file and slot-file clauses hold the cut to its own plain session, except three restore clauses (`v_restore_serve`, `v_restore_to_plain`, `v_restore_from_plain`) this row skips by name: on this cut a continuation restored after one kept id and a prompt call of nine picks the end-of-text id first where the cold run picks 12 (a tie, not a restore: the cold pass's two top logits there differ by 1.0e-4 (five digits), and the step the served walk runs in place of a pass row moves that row by up to 1.5e-3, measured 2026-12-08; the 8-bit row, the same shape, runs the three green). It thinks by default |
| LFM3-1.7B (`lfm3-1.7b`) | `mlx-4bit` | [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | verified on a build after 0.3.10, text only, on the whole folder: its logits at positions 0 to 3 match mlx-vlm's `lfm3` in f32 within 0.06, and at seven steps from 255 to 599 of a 600-id walk (past its 256-key sliding window) within 0.02, with the same argmax |
| Inkling 2 Mini (`inkling-2-mini`) | `mlx-4bit` | [`mlx-community/Inkling-2-Mini-4bit`](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit) | verified on a build after 0.3.15 on a 13-layer cut of the folder in its stored bits (the affine 4-bit dense weights, the NVFP4 experts with their global scale and the MXFP8 coda): its logits at the six steps of the gate's pin match mlx-lm's `inkling2` modules in f32 within 0.014. Its images go through the folder's own vision tower (`model.vision_tower.*`, unsloth's `inkling2v` projector bit for bit, which `--mmproj` also takes) ([Serve](#serve)), where one picture's frozen tower rows give mlx-lm's 200 picks on the folder at revision 9856dc53 (`gate_metal_inkling2_media`; the pins and the gate hold the folder to that revision's files, and a pick fetches the repo's `main`, which has moved on since: its `config.json` was 3,315 B on 2026-12-08, that revision's 3,196 B). It takes no draft: `--draft` is refused. Until the cache holds it, a pick judges it on its bytes alone (`fit: estimate`) |
| Ornith-1.5-35B (`ornith-1.5-35b-a3b`) | `Q4_K_M` | [`ornith-ai/Ornith-1.5-35B-A3B-GGUF`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF) | runs, unverified, text only: it has Qwen3.6's shapes, and its next-token layer is not read |
| MiniCPM-V 4.7 35B-A3B (`minicpm-v-4.7-35b-a3b`) | `Q4_K_M` | [`openbmb/MiniCPM-V-4.7-35B-A3B-gguf`](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf) | runs, unverified, text only: its `mmproj` is not read. Release 0.3.9 refuses it: `qwen35moe arena: a vocabulary of 248144; the head reads 248320` |
| Sage-A1.5 (`sage-a1.5`) | `Q4_K_M` | [`InternScience/Sage-A1.5-Q4_K_M-GGUF`](https://huggingface.co/InternScience/Sage-A1.5-Q4_K_M-GGUF) | runs, unverified; no Mac run is recorded on this page. It has Qwen3.6's shapes |

The mat-vec kernels run Q4_K, Q5_K, Q6_K, Q8_0 and MLX 4-bit weights, and f32 at the delta layers' `ssm_alpha` and
`ssm_beta`. The gate verifies the MLX 4-bit path on the 4-layer fixture splits of Qwen3.6-35B-A3B and Qwen3-30B-A3B:
their logits at positions 0 to 3 match mlx-lm's in f32 within 0.01. It opens no full folder. A full folder opens with the
same code path. A GGUF file runs, unverified. A shared expert may have another type than its routed stacks. The router
and the shared-expert gate may be F32 or MLX 8-bit, which the open dequantizes. Any other type is refused when the file
opens, and the error names the tensor.
A file whose shapes the kernels take but no build has registered compiles its kernels when it opens, and the server
says so: either that no gate checked that shape, or, where the e2e gate holds the shape on a four-layer cut of a real
folder or on the whole of a small one (the dense Qwen3.5 shapes, Qwen3.8-27B's, Qwen3's, Qwen2.5-Coder-7B's, Llama's and LFM3-1.7B's: `instance::GATED`), the rows of the gate that did, with the width of weights each ran.
The evidence for each row is in [`contrib/mac.md`](contrib/mac.md), section 1.1.

## What the gate does not check on a row

A start of a gated shape names, row by row, the clauses of the e2e gate that skip or fail on that row, by name
(`instance::GATED`; the gate's last clause, `gated`, holds each entry to the row's own run, and a test holds this table
to the entries). A row "checked" a shape only where its clauses passed. The paths:

- *the prompt cache, cache files and slot files through the server's routes*: `k_cache`, the one clause that walks
  `POST /cache/save`, `/cache/load` and `/slots/0?action=save|restore` on a server with no draft;
- *the lookup draft*: `v_forced`, `v_count`, `v_segments`, `v_lookup`, `v_lookup_serve`, `v_cut`, and `k_cache_lookup`
  (the prompt cache and the files over `--draft lookup`). Where the verify pass does not serve a file, `--draft lookup`
  is refused at the start;
- *a slot or cache file restored beside a draft*: `v_restore_serve`, `v_restore_to_plain`, `v_restore_from_plain`;
- *the MTP draft*: `v_mtp`, `v_mtp_serve`, `v_mtp_point`, `k_cache_mtp`. They run on the row whose gate run names a
  sidecar folder (`--mtp SIDECAR`: Qwen3.8-27B's) and skip on every other row, where the gate names none. A sidecar of
  the model can exist beside a row that skips (the hub lists `mlx-community/Qwen3.5-4B-MTP-4bit` and
  `mlx-community/Qwen3.5-9B-MTP-4bit`, listings read 2026-12-08), so a skip here says the gate did not run the draft, not
  that no draft exists.

`[red]` marks a clause that fails on the row at its last run: the row is red until it passes.

| Gate row | Weights | Opens | Not checked on the row |
|---|---|---|---|
| `qwen35d4` | 4-bit | four-layer cut | the MTP draft (v_mtp, v_mtp_serve, v_mtp_point, k_cache_mtp) |
| `kestrel` | 4-bit | four-layer cut | the MTP draft (v_mtp, v_mtp_serve, v_mtp_point, k_cache_mtp) |
| `qwen35d9` | 4-bit | four-layer cut | a slot or cache file restored beside a draft (v_restore_serve, v_restore_to_plain, v_restore_from_plain); the MTP draft (v_mtp, v_mtp_serve, v_mtp_point, k_cache_mtp) |
| `qwen35d9q8` | 8-bit | four-layer cut | the prompt cache, cache files and slot files through the server's routes (k_cache); the lookup draft (k_cache_lookup); the MTP draft (v_mtp, v_mtp_serve, v_mtp_point, k_cache_mtp) |
| `qwen2` | 4-bit | four-layer cut | the lookup draft (v_forced, v_count, v_segments, v_lookup, v_lookup_serve, v_cut, k_cache_lookup); a slot or cache file restored beside a draft (v_restore_serve, v_restore_to_plain, v_restore_from_plain); the MTP draft (v_mtp, v_mtp_serve, v_mtp_point, k_cache_mtp) |
| `qwen38d` | 4-bit | four-layer cut | nothing (its MTP clauses run where the sidecar folder is there) |
| `qwen3` | 4-bit | four-layer cut | the MTP draft (v_mtp, v_mtp_serve, v_mtp_point, k_cache_mtp) |
| `qwen3t` | 4-bit | four-layer cut | the MTP draft (v_mtp, v_mtp_serve, v_mtp_point, k_cache_mtp) |
| `llama` | 4-bit | four-layer cut | the lookup draft (v_forced, v_count, v_segments, v_lookup, v_lookup_serve, v_cut, k_cache_lookup); a slot or cache file restored beside a draft (v_restore_serve, v_restore_to_plain, v_restore_from_plain); the MTP draft (v_mtp, v_mtp_serve, v_mtp_point, k_cache_mtp) |
| `lfm3` | 4-bit | whole folder | the lookup draft (v_forced, v_count, v_segments, v_lookup, v_lookup_serve, v_cut, k_cache_lookup); a slot or cache file restored beside a draft (v_restore_serve, v_restore_to_plain, v_restore_from_plain); the MTP draft (v_mtp, v_mtp_serve, v_mtp_point, k_cache_mtp) |

## Get a model

- **An MLX 4-bit folder opens as downloaded**, with no conversion step first. `--hf mlx-community/<repo>` fetches the
  repo into the cache (`$BLOOMERY_CACHE`, else `~/.cache/bloomery/hf`) and opens it; `-m <folder>` opens a folder you
  already have. Three folders run:
  - [`mlx-community/Qwen3.6-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit): 19.5 GB of
    weights, text only (the vision tower is skipped).
  - [`mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit`](https://huggingface.co/mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit):
    17.2 GB of weights.
  - [`mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit):
    17.2 GB of weights, text only. The folder's chat template is the server's; a plain chat works.

  The mid-size ladder, for a Mac with 16 to 24 GB or a bigger one with other things open (`--model <name>` fetches
  the folder; the sizes are the repos' files):
  - `qwen3.5-4b`: [`mlx-community/Qwen3.5-4B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit),
    3.06 GB, text only (the vision tower is skipped).
  - `kestrel-4b-coder`: [`mlx-community/Kestrel-4B-Coder-4bit`](https://huggingface.co/mlx-community/Kestrel-4B-Coder-4bit),
    3.06 GB, Apache-2.0, a coding fine-tune of Qwen3.5-4B. Its config names one next-token layer and the folder holds
    none of its tensors: the open ignores those keys by name and the trunk's output does not depend on them, so it
    takes no MTP draft.
  - `qwen2.5-coder-7b-instruct`:
    [`mlx-community/Qwen2.5-Coder-7B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit),
    4.30 GB.
  - `qwen3.5-9b`: [`mlx-community/Qwen3.5-9B-MLX-8bit`](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-8bit)
    (10.45 GB, the first pick where the room holds it) and
    [`mlx-community/Qwen3.5-9B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit) (5.98 GB),
    text only.

  The open picks the map by the folder's `model_type`, keeps MLX's 4-bit and 8-bit weights as they are stored, and
  checks the tokenizer against the folder's. It writes nothing to disk.
- **A Q4_K_M GGUF opens directly**, for example `Qwen3.6-35B-A3B-Q4_K_M.gguf` from
  [`lmstudio-community/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/lmstudio-community/Qwen3.6-35B-A3B-GGUF), by `-m`
  or by `--hf owner/name:Q4_K_M`.

`prepare` is optional. It writes a folder as one GGUF split, for those who want a single file. A split and its folder
open with the same weights. The split is the folder's size (19.5 GB or 17.2 GB), and the conversion needs that much
free disk plus about 10 %.

```sh
target/release/prepare PATH/Qwen3.6-35B-A3B-4bit --plan            # prints the plan, writes nothing
target/release/prepare PATH/Qwen3.6-35B-A3B-4bit OUT/qwen36-mlx4    # writes OUT/qwen36-mlx4-00001-of-00001.gguf
```

A quick check from the command line (the rates print on stderr, `decode_tok_s=`):

```sh
target/release/generate_metal --hf mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit \
  --prompt "The capital of France is" -n 32
target/release/generate_metal -m PATH/Qwen3-30B-A3B-Instruct-2507-4bit --prompt "The capital of France is" -n 32
```

`BLOOMERY_REF_MODEL` names the model too, as the CUDA binaries read it. The model is named once: `-m` beside `--hf`,
either flag twice, or a flag that differs from the variable is refused by name.

`generate_metal --ignore-eos` stops nothing at an end-of-generation id (off by default; the picks stay the device's
argmax, so a decode timed on real text is not cut short), and `--repeat N` runs the prompt N times on one open (the session
reset the server takes between runs), each run with its own summary block; a run whose ids differ from the first's ends
the process with a named error.

`generate_metal --draft lookup` (off by default) runs the loop over the lookup draft: a pass proposes the one id the
context's n-grams name and verifies it with the token at the position in one pass of two rows, keeping the rows the
model's own argmax agrees with. The draft runs behind the width chooser the CUDA family's lookup runs behind
(`runtime::width::Choosing`): `BLOOMERY_MTP_WIDTH=cost` (unset) reads each step's and each verify's wall off the host clock
and verifies a proposal only while the rows the proposals keep repay the verify's extra wall, a step in its place
otherwise; `BLOOMERY_MTP_WIDTH=fixed` verifies every proposal, the same-binary arm. The ids are the plain run's, bit for bit, in
both modes, so `--print-ids` of the runs is one compare. Only a dense model whose layers the two-row pass serves takes
it (a dense feed-forward block, attention and delta layers, 4-bit weights); any other file is refused by name before the
run, and `BLOOMERY_MTP_WIDTH` set beside no `--draft` is refused by name. The run's summary adds the accept counts and the verify
pass's wall beside the step's, and under `cost` the chooser's gate (`draft_gate`, `draft_closed`, `draft_costs`,
`draft_a`, `draft_rates`), development-loop numbers. A pass that verifies no proposal is a host-fed step, so no token a
chained step ran ahead is dropped by a verify that follows. With `--profile [N]` the run adds the verify's own profile:
`vprof` lines (each group of N two-row verifies on a command buffer of its own, GPU time and bytes, `--profile-layers`
a layer each), `vtimes` lines (N verifies as the session runs them, one command buffer per verify: the buffers, the host's
waits, the GPU's gaps between buffers and the wall split by what ran in it) and one `vcompare` line.

To learn whether a model opens before it loads: `generate_metal [-m PATH | --hf REPO] --plan [--ctx C]` reads only the
header and tensor table, a folder's or a GGUF file's. It prints every refusal, not only the first, the bytes the open
would allocate, the device's working set and the host's free memory. It exits 0 when the header's checks pass, 3 when it
is refused and 64 when the header cannot be read; exit 0 does not prove the load fits at run time. With `--hf` the
fetch comes first, and it downloads what the cache lacks. A 24 MB cut of a Hub GGUF file is enough.

## Serve

```sh
target/release/bloomery-serve-metal --recommend --json            # what this Mac serves: one JSON document
target/release/bloomery-serve-metal --model qwen3-coder --port 8080
# or a repo, or a folder or a GGUF file you have
target/release/bloomery-serve-metal --hf mlx-community/Qwen3.6-35B-A3B-4bit --port 8080
target/release/bloomery-serve-metal -m PATH/Qwen3.6-35B-A3B-4bit --port 8080

curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "What is the capital of France?"}], "max_tokens": 256}'
```

The model thinks first: its reasoning comes back in `reasoning_content`, so leave `max_tokens` room for the answer.
The Qwen3.5 rows (`qwen3.5-4b`, `qwen3.5-9b`, `kestrel-4b-coder`) think by default too: a short `max_tokens` can return the
reasoning in `reasoning_content` and no answer in `content`; `"reasoning_effort": "none"` in the request turns the
thinking off.
`/health`, `/v1/models`, `/v1/chat/completions` and `/completion` answer as llama-server's do, and `/v1/messages`
as Anthropic's, so Claude Code runs on the model: [`claude-code.md`](claude-code.md).

A start by name (`--model NAME[:VARIANT]`, a name from [the table](#which-files-run)) picks the first verified row that
fits this Mac's memory and fetches it into the cache; `--model NAME:VARIANT` starts the row you name, verified or not.
`--recommend [--json]` prints the pick of every model (or of the one `--model` names) and stops; `--dry-run [--json]`
prints one model's pick, with the bytes it would download and the arguments a start runs, and stops with nothing
downloaded. A row's fit is judged by this Mac's memory: the GPU working set less what this process holds, capped by
the host's available memory (its free and inactive pages; the same reading is `machine.host.room`, and one that fails
is `refused`, not `no-device`). That is the room **now**, and it is what `pick` is judged in. `--recommend` and
`--dry-run` print the same plan once more over the room the Mac has with nothing else holding it (the working set,
`machine.cards[0].total`): `machine_pick`, with the `need`, the `room` now (the free bytes, less the bytes an
`--mmproj` image tower takes first) and the `short` bytes between them. A row
that holds the Mac and not the room now is `plan:no-fit-now`; `plan:no-fit` is now only a row the Mac cannot hold even
empty ([`agents.md`](agents.md#1-what-this-machine-serves) has the contract and a worked example). The refusal of a
start that lacks room carries the same `need`, `room` and `short`, and `ctx_fits`, the largest `--ctx-size` that holds
in the room now where one does, all of the one row the room came nearest to holding. Memory and disk are two verdicts: a
file the cache's volume cannot take is planned by memory all the same, and a better-ranked row that lacks the volume
gives way to one that fits both (`disk-short` in `rejected`, with `disk_short`). Where no row fits it, `disk_short` says
the bytes the volume lacks (the document's `disk` names the volume and its free bytes), a dry run prints the pick with
no `start`, and a dry run and a start both end 82 `disk-short`. A `fit: estimate` row's `need` is the weights' bytes
alone, a lower bound. Every row is planned from its file's header (`fit: planned`, with `ctx`): the cache's
own file when it holds the row whole, otherwise a header-only copy read by range from the hub into
`$BLOOMERY_CACHE/headers`. The plan is the start's own, so a row the plan refuses is refused before any download, with
the class the start ends in: 80 for a room it cannot fit, 64 for a count past the file's training, 65 for a file it
does not run. `--ctx`, `--draft` and the levers `BLOOMERY_METAL_MX8` and `BLOOMERY_MTP_WIDTH` are judged there too,
and a missing `--chat-template-file` or `--mtp` sidecar is 66. The rows follow `main` of each repo, so the headers
are read again on every pick. Inkling 2 Mini's folder is the one exception to a header plan: its experts' global scales
are tensors, so a header-only copy cannot be planned. While the cache lacks it, the pick decides it from its bytes
against the free memory (`fit: estimate`, `ctx` null), and the start plans the folder once it is downloaded, judging
`--ctx` and `--draft` then. The events, the `/health` phases and the exit codes are the CUDA server's, and
[`agents.md`](agents.md#on-a-mac) says how an agent reads them, a stop before `ready` included.

The flags it takes: `--model NAME[:VARIANT]` (a catalog name, never a path), `-m`/`--model-file` or `--hf` (one of the
three), `--recommend`, `--dry-run`, `--json`, `--host`, `--port`, `--ctx` (also `--ctx-size` and `-c`; unset, the
smaller of 32,768 and the file's `context_length`), `--chat-template-file`, `--alias` (unset: the catalog name of a
start by name, else the file's `general.name`, else the folder's name, else the repo's), `--queue-depth`, `--parallel` (`-np`; slots in turns, below), `--api-key`
and `--api-key-file`, the speculative drafts and the image input below. A `--model` value that is an existing path is
refused with 64 and a `next` that offers `-m PATH`. Any other flag, `--place`, `-ngl` and `--flash-attn`
among them, is refused by name with exit 64 and an `error` event. With no argument it prints the usage and the models
and exits 0.

`--draft lookup` and `--draft mtp --mtp SIDECAR` (off by default) serve with a draft, as `generate_metal --draft` runs it:
the shared window (`serve::TargetEngine::drafted` over `runtime::Speculative` behind the width chooser, two rows a pass),
`BLOOMERY_MTP_WIDTH=cost|fixed` as above. A greedy request is verified in passes and returns the plain server's ids, bit for bit;
a request that samples runs plain steps, and a greedy one with tools is verified in passes while its reply is free text and steps its calls. The lookup draft needs no model: its context follows the target by position, so a
request cut back to a checkpoint and one that samples both keep drafting. The MTP draft needs the sidecar folder; it
rejoins a request that cuts back to a checkpoint because each checkpoint a prompt call takes keeps the target's hidden row
of the position before it (one row of `hidden` values, written to the step arena by the cut). It goes on after a tool call: a
step that reads the logits row leaves the target's hidden row where a greedy step leaves it, so each of the call's steps walks one
row of the draft's store, and the next free text and the next turn are drafted. In a request that takes no pass (one that samples)
such a step turns it off until the next reset. `--cache-ram` is taken beside either draft: a state the engine saves (host
cache, slot file, cache file) carries the draft's side after the target's bytes (the MTP draft's K/V store through the
positions it walked, the rows waiting for its next walk and their hidden rows; the lookup's context ids), so a restore
leaves the draft where the saved sequence's stood and it proposes from the first decode step after the restoring
request's prompt call; a state with no side (saved with no draft, or with the MTP draft off) leaves the MTP draft skipped,
named in the join line and in `GET /slots` and the request's `timings` (`draft: "off"`, `draft_why`: `no-side`, `other-kind`, `saved-off`), until the first request that starts at position 0 (`docs/serving.md` says why the draft cannot be rebuilt sooner). `--draft mtp` without `--mtp`, `--mtp` without `--draft mtp`, `--draft lookup`
with `--mtp` and any other `--draft` word (DSpark has no Metal draft model) are refused by name with exit 64,
`BLOOMERY_MTP_WIDTH` beside no draft (or with a value other than `cost` or `fixed`) with exit 78, and a file the two-row
pass does not serve before the server listens. `/props`' `engine.draft`
names the draft, and each request's passes are one `draft:` line on stderr when the next request opens.

`/props`' `engine.model` names the file every Mac seat serves, as it does on the CUDA seats: `format` (`gguf`, or
`safetensors` for a checkpoint folder), `arch`, `quant`, `bytes` and `files` (the shards on disk; a folder's
`.safetensors` files), `n_layers`, `n_experts`, `n_experts_used`, `ctx_train` and `trust`. A GGUF's `quant` is the type
that holds the most bytes of the tensors a step reads; a folder's is its `config.json`'s MLX bits and group
(`mlx-4bit-g64`). A fact the file does not state is left out of the object, and the server prints one line on stderr
naming it and why (`/props engine.model leaves out ...`). The desktop app keeps a conversation's engine state only
against a server that names its model this way.

`--mmproj FILE` (off by default) takes images with a Qwen4-35B-A3B GGUF (architecture `qwen4exp`); the file is its
`qwen3vl_merger` projector, the `mmproj-BF16.gguf` llama.cpp reads. An OpenAI `image_url` part (a data URL) or an
Anthropic `image` block becomes the image's span in the prompt, the tower encodes it on this Mac's GPU (binary16
weights, narrowed from the file's bf16 at load) and the session splices its rows over the span's embedding rows. An
image is stretched to the 32-pixel grid as mtmd does it: a 640x400 picture is 20x12 = 240 tokens, mtmd's count.
`--image-min-tokens N` and `--image-max-tokens N` bound an image's merged tokens (8 and 1,024 unset, 4,096 at most);
the tower's bytes (its weights, its activations sized for the maximum and the rows of the last 8 images it keeps) are
taken from the device's room before the session is fitted, and the open prints them. A maximum past 4,096, a minimum
above the maximum, a limit beside `--no-mmproj`, a limit on a start that opens no image tower (a model that takes no
image, or no projector and no tower found), and `--mmproj` beside `--no-mmproj` or beside another family's file are
refused with exit 64; an image sent to a server started without `--mmproj` gets the server's own 400.

A request that shares an image with the slot's cached prefix keeps the prompt through the image's block and runs no
encoder: the prefix rule keys an image by its file's sha256, and a keep never ends inside an image, so its `cache_n`
is the latest kept point at or below the shared prefix (the end of the image's block, which the call keeps, or another
kept point) and its answer is a cacheless run's bit for bit (`gate_metal_qwen4_media`, `reuse-same`).
Another image at the same place keeps only the positions before it and feeds the new image from its start. Limits:
one slot; the image's block end stays keepable while the checkpoint ledger holds it (a 32,768-row cache has 9 slots;
past them an older point is evicted and the next request resumes earlier, feeding the image again); video and audio
parts are not read.

The saved prompt cache (`--cache-ram`, the slot files) is another store than that kept prefix: on Qwen4 a conversation
that holds an image keeps no entry in it, the text before the image included, because the byte form carries no image,
so the whole sequence's save is refused by name (409) and the server notes the skipped copy and goes on.

Inkling 2 Mini (architecture `inkling2`, the MLX folder) takes images the same way with its `inkling2v` projector, the
`mmproj-BF16.gguf` of [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF); with
neither `--mmproj` nor `--no-mmproj`, the one such file in the model's folder or in the directory that holds it is
taken, and a line names it. The tower joins 2x2 patches of 20 pixels into a token (a 480x720 picture is 12x18 = 216
tokens) on this Mac's GPU, and the image's rows stand in for the embedded rows of its pad ids
(`<|content_image|><|unused_200054|>`, the pad repeated once a token), each row at the next position as text is (no
M-RoPE). The refusals and the kept-prefix rule are the Qwen4 rows' above. The limits are the same two flags, and they
bound the tower a start finds as they bound `--mmproj`'s file (`--image-max-tokens 512` with no `--mmproj` bounds the
folder's own tower), over the default of the tower that opens: 1 and 1,024 for an Inkling 2 tower found with no
`--mmproj` (a file beside the model, or the folder's own), 8 and 1,024 for an `--mmproj` file; a flag moves only the
limit it names. A pick by name asks the folder's tower's bytes of the room with the folder's (929,847,552 B at 1 to 1,024
tokens [derived: weights 639,352,832 B, activations 214,997,248 B, 8 kept images' rows 75,497,472 B]; `--no-mmproj` asks
none), so a Mac whose free bytes cannot hold both is refused (80) at `--dry-run`, before the 17 GB fetch. A tower the start
found itself and refuses (a folder or a sibling file of another width than the text model's) is a refusal that names
`--no-mmproj`. A follow-up on the same
conversation keeps the prompt through the image (its `cache_n` is the first prompt's call end, one short of its
`prompt_n`, the last id being fed by a step). A sequence that holds an image has no byte form here either: a slot save
answers 409 `Unable to save slot: a sequence that holds 1 image(s) has no byte form…`, a cache-file save 409
`cache_unsavable`, and the prompt cache's copy is skipped with a `cache skip … no byte form` line; a sequence of text
alone saves and restores as before. With neither flag and no such file, the folder's own `model.vision_tower.*` tensors
are the tower (the projector's weights bit for bit) and a line says so; `--no-mmproj` opens text only.

`gate_metal_inkling2_media` runs by hand: `just lab-metal-inkling2-media MODEL` takes the Inkling 2 Mini MLX folder
(about 17 GB) and the frozen sets `ref_inkling2_vis_taps` and `ref_inkling2_vis_chatids_i1` under `$BLOOMERY_DATA`. It
feeds the frozen tower rows of one 640x400 picture in llama-server's request and holds the 200 picks to mlx-lm's own
`inkling2` on the same folder and rows (frozen pins beside the gate, their provenance in `pins/PROVENANCE`; the gate
runs no mlx), and holds the engine invariants of an image call (the text path bit for bit, a step and a pass alike, no
cut inside an image, no save of a sequence holding one, a reset leaving no trace). The tower's own gate is
`just lab-metal-inkling2v-tower MMPROJ [FOLDER]` (with FOLDER, the folder's tower held to the file's). Run both when
the inkling2 session's image path, `session/media.rs` or the tower changes.

`gate_metal_qwen4_media` runs by hand: `just lab-metal-qwen4-media MODEL MMPROJ` takes the real Qwen4 file and its
projector (about 20 GB; no fixture holds this model's shapes), so `lab-metal` builds the gate and does not run it, and no
landing batch selects it (the box has no Metal device). Run it on a Mac with both files when `session/media.rs`, the
qwen4exp session's image path or serve's media seam changes.

The Qwen4 session's sequence byte form and its prompt cache (the `qwen38` row's clauses `k_state` and `k_cache`) run in
`just lab-metal-e2e` on a synthetic four-layer file, not on a model: `tools/ref/synth-qwen4.py` makes it from nothing
under `$BLOOMERY_FIXTURE_ROOT/qwen4exp-synth4/` (the recipe runs it first; a file already there is held to the script's
pinned SHA-256; `--self-test` checks the pins without the 2.9 GB). The clauses compare the session with itself and read no
reference; the pinned state sizes (9,201,996, 16,585,548 and 33,278,796 bytes at 601, 4,097 and 12,001 positions) are those
of the file's shapes. The weights are random, so `k_cache` is not free of luck: a pick can sit within the numeric noise of a
tie between a cold prompt call and a cached run's chunks, and the script's seed is one that passed on an M1 Pro (seed 1 did not);
a new seed or a new kind of Mac is a new `--row qwen38` run. The row has no kernel mutants (`--mutants-all` is refused on it). The
`qwen38d` row's MTP clauses (`v_mtp`, `v_mtp_serve`, the MTP half of `v_restore_serve`, `v_restore_to_plain` and `v_restore_from_plain`) run in the same recipe when the
sidecar folder of `mlx-community/Qwen3.8-27B-MTP-4bit` is at `$BLOOMERY_MTP_SIDECAR` (set to a missing folder: an error)
or, with that unset, at `$BLOOMERY_FIXTURE_ROOT/qwen38d-mtp`. With neither, the recipe prints a `SKIP the MTP clauses of
row qwen38d` line naming both places and the row's own clauses print their SKIP lines: a skip by name, never a pass.

## What it does and does not do yet

- One session, one sequence on the device. A request keeps the prefix it shares with the slot back to the last
  checkpoint of the model's recurrent state; a checkpoint is taken at each message start, so a follow-up turn reads
  only its new messages. Any other prompt runs from position 0.
- `--parallel N` (`-np N`, default 1) gives every family N slots that take the one session in turns
  (`serve::SwapEngine`; `bloomery-serve-metal` is the only shipped binary that starts it): a request on
  a free slot starts while another request is running, and the two take the session in turns of 64 tokens, the shorter
  prompt first. A turn parks the state the session leaves, as the saved sequence a cache file holds, on the host, and puts
  the next slot's back, so the session runs one request at a time. N buys concurrency, not tokens a second: the
  aggregate rate is not above one request's. Every slot has the whole `--ctx`. The parked states take N saved sequences at
  most (the sequence's own bytes at `--ctx` rows, a draft's side and 1 MiB each) out of the room the load leaves, before
  the prompt cache reads what is left; the start line says the budget (`slots N, in turns ... park budget B bytes`). With
  `--ctx` unset the rows are cut until the load and the N states fit, and a line names the cut (`--ctx unset: a cache of R
  rows, the largest whose session and the parked states of its N slots fit ...`). An N the room cannot hold at an asked
  `--ctx` is refused by name (`no-fit`, exit 80, as any other lack of room) with the most slots that fit at it and the
  most `--ctx` rows that hold N (`next` offers `--ctx R`); where no count of rows holds N it says so. A GGUF file is
  judged from its header before it is loaded, and before anything is fetched for a start by name; an MLX folder row is
  planned by its bytes and judged after its download (so is a `--hf` repo), still before the load; a draft's side is
  counted once the draft is open, so a start with a draft the rows left no room for refuses there, after the load, with
  the most slots that fit and no count of rows. A draft keeps drafting and an image tower keeps taking images, but a
  sequence that holds an image cannot be parked: a request that starts while an image request runs is refused with a
  `503` that names that, and a request already waiting for its turn waits, with no error, until the image request ends.
  The e2e gate's clause `v_slots_turns` holds this on the Qwen3.5/Qwen3 rows; Inkling 2 Mini had one real start's
  check (two requests at once, both 200) and the Qwen4 seat none; neither has a gate clause yet.
`generate_metal --mtp SIDECAR` (off by default) opens the MTP draft layer of a Qwen3.5-family file beside the model: the folder of
`mlx-community/Qwen3.8-27B-MTP-4bit` (MLX's folders strip `mtp.*`, so it is a separate download of 239 MB). `--draft-step-times [N]` times N
draft steps, and `--mtp-check DIR/FAMILY` holds the draft step to a `tools/mlx-logits.py mtp-dump` reference. `--draft mtp` (with `--mtp`) runs
the decode loop over that draft: the shared MTP window (`runtime::mtp`) with the session as its host behind the width chooser, one proposed
id a pass, verified in a pass of two rows. The ids are the plain run's; the summary adds `draft_accept_rate` beside the lookup draft's lines.

- A long prompt runs in batched passes (flash attention over the pass, the experts over its rows); decode runs one id a
  step.
- A saved prompt cache across slots and slot files are every family's (`--cache-ram`, `--slot-save-path`; the cache is on
  by default, at the least of 8 GiB, an eighth of this Mac's memory and half the room the load leaves, and the start line
  says which; `--cache-ram 0` turns it off; a `--draft` start takes it like any other, see `docs/serving.md` section 6). No
  embeddings side model (the 501 of
  `/v1/embeddings` says the server has none and names no flag). Image input is a Qwen4 file's with `--mmproj`, or an Inkling 2 model's (`--mmproj`, else its MLX folder's own tower) (above);
  MiniCPM-V's `mmproj` is not read. The
  server drafts only under `--draft lookup|mtp` (above); a request that samples is never drafted by the MTP layer.
- On an M5 (Metal 4, GPU family 17 or newer) the device picks the neural accelerators' tensor-op GEMMs for prompts
  (`gemm_path=tensor` in the stats); M1 to M4 run the SIMD-group GEMMs (`gemm_path=simdgroup`). On an M5 Ultra the
  tensor path took a 2,048-row prompt pass's GEMM class from 203.51 to 92.73 ms (@avlp12, #593). Its sums run in another
  order, so a greedy answer can differ from an M1–M4's after many tokens.

## Numbers

Development-loop numbers from one M4 Pro (48 GB, 20-core GPU, macOS 27.0.1), 2026-10-25, Qwen3.6-35B-A3B, three
rounds, tok/s. The Mac has no timing runner (no lease, no witness blocks), so these are not landing evidence.

| File | Prompt, 512 ids | Prompt, 4,096 ids | Decode, depth about 0 |
|---|---|---|---|
| MLX 4-bit, converted by `prepare` | 943.0 | 1,076.5 | 101.2 |
| Q4_K_M GGUF | 905.3 | 1,044.5 | 85.6 |

mlx-lm and llama.cpp ran on the same files in the same sitting; their rows, every command and flag, and the per-round
tables are in [rig-log](https://github.com/midagedev/rig-log/blob/main/log/2026-10-25.md#mac-m4pro-xeng).

One more Mac, a development-loop number: an Apple M1 Pro 32 GB, macOS 27.0.1, `generate_metal --prompt "The capital of
France is" -n 32`, greedy, with a download running on the same Mac. MiniCPM-V 4.7 and Ornith-1.5-35B (Q4_K_M) each
decoded at 43.4 tok/s ([PR #805's comment](https://github.com/midagedev/bloomery/pull/805) has the commands and output). It is a different chip and different files from the table above.

**Contributors' Macs**: measured by [@avlp12](https://github.com/avlp12) on an M3 Ultra and an M5 Ultra, 2026-10-25, at
main bd0c61345 (its `crates/metal` is 0.3.9's), Qwen3.6-35B-A3B `Q4_K_M`, `generate_metal --tokens <seeded random ids>
-n 128 --ctx 8192`, the mean of two runs after one unscored run, tok/s. The M5 Ultra runs the tensor-op GEMMs, the M3
Ultra the SIMD-group ones. Chat: `bloomery-serve-metal -c 8192`, greedy, a 3,982-id first turn, TTFT on the client.
Their conditions, the engines they ran beside it and the per-op pass times are on
[#593](https://github.com/midagedev/bloomery/issues/593#issuecomment-6391771313).

| Mac | Prompt, 512 ids | Prompt, 4,096 ids | Decode after 512 ids | Chat: first turn TTFT, second turn TTFT |
|---|---|---|---|---|
| M3 Ultra | 2,570.4 | 3,300.0 | 141–142 | 1.26 s, 0.12 s |
| M5 Ultra | 4,248.9 | 5,971.8 | 211–212 | 0.70 s, 0.08 s |
