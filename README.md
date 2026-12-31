<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <img src="docs/assets/banner.svg" width="680" alt="bloomery">
  </picture>
</p>

<p align="center">
  <b>Run frontier LLMs on one workstation or a Mac — fast on-GPU, and larger than your VRAM.</b><br>
  Drop-in <code>llama-server</code> (OpenAI &amp; Anthropic API), written in pure Rust from HTTP to CUDA and Metal kernels.
</p>

<p align="center">
  <b>English</b> · <a href="README.ko.md">한국어</a>
  &nbsp;|&nbsp;
  <a href="#quick-start">Quick Start</a> ·
  <a href="#status-0420">Benchmarks</a> ·
  <a href="#models">Models</a> ·
  <a href="#install">Install</a> ·
  <a href="#docs">Docs</a> ·
  <a href="https://github.com/midagedev/bloomery/releases/tag/v0.4.21">v0.4.21</a>
</p>

---

## Quick Start

No CUDA toolkit and no Rust toolchain required. Leave placement flags unset — bloomery auto-sizes GPU, RAM, NVMe, and context for your machine.

**NVIDIA GPU (Linux x86-64 / WSL2 / DGX Spark):**

```sh
curl -fsSL https://raw.githubusercontent.com/midagedev/bloomery/main/tools/release/install.sh | sh

# Fast whole-card model (Qwen4-35B-A3B)
~/.local/bin/bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL

# Larger-than-VRAM frontier MoE on 1 GPU + RAM (DeepSeek-V4.1-Flash, native 262K ctx)
~/.local/bin/bloomery-serve --hf midagedev/DeepSeek-V4.1-Flash-1214-GGUF:PyramidB --ctx 262144
```

**Apple Silicon Mac (Metal):**

```sh
brew install midagedev/tap/bloomery
bloomery-serve-metal --hf mlx-community/Qwen3.6-35B-A3B-4bit
```

**Connect Claude Code, coding agents, or any OpenAI client:**

```sh
# Claude Code (Anthropic Messages API)
ANTHROPIC_BASE_URL=http://localhost:8080 claude

# OpenAI-compatible chat completions
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'

# Let an agent inspect what fits this rig, ranked by speed
bloomery-serve --recommend --json
```

---

## Why bloomery?

- **Run models larger than your VRAM (and RAM).** Experts are spread over the GPU, system RAM and NVMe by themselves, and the busy ones move onto the GPU while you chat.
- **Faster than the reference engines.** On an RTX 5090, Muse Glimmer 1.5 is 9 % ahead of Meta's `muse-inference`, and Nemotron Cascade 3 is 14 % ahead of `llama.cpp`.
- **Load checkpoints as downloaded, with no conversion.** GGUF files, NVIDIA NVFP4 / MXFP4 folders and Apple MLX 4-bit folders open in place. Image projectors and drafts beside them are found by themselves.
- **Built for coding agents.** OpenAI and Anthropic APIs, a prompt cache that lasts across turns, and a compressed K/V cache (`-ctk`, `-ctv`) that fits 1M tokens of Qwen4-35B-A3B in 4 GB instead of 21.
- **Clean Korean.** `--output-lang ko` keeps stray Chinese, Japanese and Cyrillic letters out of the answer.
- **No silent failure.** The kernels are Rust, on CUDA and on Metal, and an input the engine cannot handle is refused by name.

---

## Status (0.4.21)

**What's new in [v0.4.21](https://github.com/midagedev/bloomery/releases/tag/v0.4.21):**
- **Tool calls keep their arguments.** When the model wrote a call's optional arguments in its own order, a value could end up under another argument's name. They now come in any order. One unusual tool schema also no longer switches the checking off for all the other tools.
- **Tool calls are written at full speed.** Qwen4 writes a long file through one simple tool at 560 tokens a second on an RTX 5090 (299 in 0.4.20).
- **A full graphics card no longer stops the server** on Qwen3.8 and Qwen4. Idle conversations move to system memory first. If that is not enough, only the new request is refused.
- **A long prompt beside idle conversations is no longer slow** when they fill the card: a 42,000-token prompt on Qwen4 took 78 s and now takes 3.4 s.

**[v0.4.20](https://github.com/midagedev/bloomery/releases/tag/v0.4.20) made several chats at once faster on Muse Glimmer 1.5:** four chats make 268 tokens a second in total on an RTX 5090 (90 in 0.4.19) and 42 on a DGX Spark (12.7), with `--parallel 2` or more and no draft.

**[v0.4.19](https://github.com/midagedev/bloomery/releases/tag/v0.4.19) fixed a security problem in DeepSeek's tool calls.** Please update if you use DeepSeek with tools on 0.4.18 or older.

**What's new in [v0.4.18](https://github.com/midagedev/bloomery/releases/tag/v0.4.18)** (one RTX 5090, 600 W, and system memory unless a line says otherwise):
- **Security fixes: please update** if other people or programs can reach your server. The [release notes](https://github.com/midagedev/bloomery/releases/tag/v0.4.18) list them.
- **Hy4.1 reads long prompts about twice as fast:** 1,104 tokens a second at 4,096 tokens (634 in 0.4.17), and 2,799 at 16,384, 3.8 times the old path's 737.
- **Hy4.1 and GLM-5.4 keep conversations.** One you come back to after another chat reads only what is new: GLM-5.4 answers in 2.7 s where a 12,800-token conversation took 48 s. Both also save a conversation to a file.
- **Qwen4 reads very long prompts 4.9 times as fast:** 245,000 tokens at 8,327 tokens a second, 1,704 in 0.4.17.
- **Restarts are faster** where the computer has memory to spare: Hy4.1 is ready in 14 s instead of 45.
- **A long prompt holds the other conversations up for less time** with `--parallel 2` or more: beside a 32,768-token prompt the longest pause was 5.6 s on DeepSeek-V4.1 (9.6 before) and 12.7 s on Ling 3.3 (25.1).

Every number, with its conditions: [release notes](https://github.com/midagedev/bloomery/releases/tag/v0.4.18) · [`docs/numbers.md`](docs/numbers.md).

### Headline Benchmarks

Tokens per second. **Writes** is generation, **Reads** is a prompt of about 4,000 tokens. Measured on our machines and contributors', one job at a time.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-rtx5090-dark.svg">
    <img src="docs/assets/bench-rtx5090.svg" width="560" alt="RTX 5090: tokens per second for ten models. The same numbers are in the table below.">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-spark-mac-dark.svg">
    <img src="docs/assets/bench-spark-mac.svg" width="560" alt="DGX Spark and Mac: tokens per second for eleven rows. The same numbers are in the table below.">
  </picture>
</p>

<details>
<summary><b>The full table</b>: formats, placement, drafts and other engines</summary>

| Machine | Model | Placement | Prefill (4k) | Decode (tok/s) |
|---|---|---|---:|---:|
| **RTX 5090 32 GB** | **Muse Glimmer 1.5** `NVFP4` *(draft 0.4.11)* | Whole card | **9,428** *(6,989 with DFlash-2 loaded)* | 95.4 plain / **260.8** *(DFlash-2; +9.4 % vs `muse-inference` 238.5)* |
| **RTX 5090 32 GB** | **Muse Glimmer 1.5** `Q4_K` GGUF *(0.4.11)* | Whole card | **3,700** | 89.1 plain / **231.3** *(NVFP4 draft, +42.7 %)* / **222.0** *(Q8_0 draft, +53.0 %)* |
| **RTX 5090 32 GB** | **Nemotron Cascade 3** `Q4_K_M` *(0.4.11)* | Whole card | **20,713** | **431.1** plain *(+14.0 % vs `llama.cpp`)* / **387.8** dense8 *(+15.7 %)* |
| **RTX 5090 32 GB** | **Qwen4-35B-A3B** `NVFP4` / `UD-Q4_K_XL` | Whole card | **13,587–14,097** *(11,760 with DFlash-2 loaded)* | 282–290 plain / **493** *(`UD-Q4_K_XL` with DFlash-2, conversation)* / **614** *(`UD-Q4_K_XL` with MTP, its default, structured text; the `NVFP4` folder has no MTP draft)* / **1,109** *(`UD-Q4_K_XL` with DFlash-2, structured text)* |
| **RTX 5090 32 GB** | **Mistral 5 Nano** `MXFP4` folder | Card + CPU | **7,258** *(4.9k)* | 225–244 plain / **290.1** *(MTP, the default, conversation)* / **448.4** *(structured text)* |
| **RTX 5090 32 GB** | **NemoChonk-Flash 422B** `MXFP4` folder *(0.4.15)* | Card + CPU | 772 *(4.9k; 1,170 with the draft off)* | 31–37 plain / **33.5** *(MTP, the default, conversation)* / **48.8** *(structured text)*; side by side on short texts 32.0 against `llama.cpp`'s 20.8 |
| **RTX 5090 32 GB** | **Qwen3.8-Flash-Next** `UD-Q4_K_XL` *(MTP)* | Card + CPU | 1,821 | **114.9** *(@ 512)* / **127.6** *(@ 4,096)* |
| **RTX 5090 32 GB** | **DeepSeek-V4.1-Flash** `1214` Q3_K_M *(0.4.15)* | Card + CPU | 519 / **1,457** *(16k)* | **90.9** *(@ 512)* / **64.8** *(@ 4k)* / **77.2** *(@ 16k)* |
| **RTX 5090 32 GB** | **Hy4.1-flash** [our file](https://huggingface.co/midagedev/Hy4.1-flash-GGUF) *(0.4.15)* | Card + CPU | **1,104** / **2,799** *(16k)* *(0.4.18)* | 58.8 plain / **69.0** *(DFly2.1, the default; the mean of ten texts)* / 64.4 *(conversation)* |
| **RTX 5090 32 GB** | **GLM-5.4** [our file](https://huggingface.co/midagedev/GLM-5.4-GGUF) *(0.4.16)* | Card + CPU | 269 | 13.0 plain *(262,144 positions offered; `llama.cpp` 12.1 at 32,768, its cache sized by hand)* |
| **RTX 5090 32 GB** | **Ling 3.3 Flash** [our file](https://huggingface.co/midagedev/Ling-3.3-flash-GGUF) *(0.4.17)* | Card + CPU | 675 | 43.0 plain / **58.9** *(DSpark, the default; geometric mean of a proof, code, an English chat and a Korean text, 256 tokens each)* |
| **DGX Spark GB10** | **Hy4.1-flash** [our file](https://huggingface.co/midagedev/Hy4.1-flash-GGUF) *(0.4.15)* | Whole card | **1,266** *(3k; `llama.cpp` 811)* | 24.4 plain *(19.3)* / **28.1** *(DFly2.1, the default, conversation; 22.2)* / **44.1** *(writing code, thinking off; 32.7)*, against Tencent's `llama.cpp` and its `SPARK-4Bit` file |
| **DGX Spark GB10** | **Nemotron Cascade 3** `Q4_K_M` dense8 *(0.4.11)* | Whole card | **4,456** | **64.1** *(@ 128; +2.4 % vs 0.4.10, 1.96× pp vs `llama.cpp`)* |
| **DGX Spark GB10** | **Muse Glimmer 1.5** `NVFP4` *(0.4.11)* | Whole card | 550 | 14.3 plain / **43.6** *(DFlash-2 mean; **53.8** code, 3.06×)* |
| **DGX Spark GB10** | **Qwen4-35B-A3B** `NVFP4` folder | Whole card | 4,006 *(pp2k)* | 61.0 plain / **153.9** *(DFlash-2)* |
| **DGX Spark GB10** | **Mistral 5 Nano** `MXFP4` folder | Whole card | 851 | **25.9** *(@ 0)* / **25.7** *(@ 4k)* |
| **Apple Silicon** | **Qwen3.6-35B-A3B** *(Metal, 0.3.9)* | Unified mem | 1,077 *(M4 Pro)* / **5,972** *(M5 Ultra)* | **101.2** *(M4 Pro MLX)* / **211–212** *(M5 Ultra)* |
| **Apple M4 Pro 48 GB** | **Qwen4-35B-A3B** `UD-Q4_K_XL` *(0.4.2)* | Unified mem | 406 *(2k)* | **50.6** *(plain; reads images too)* |
| **Apple M4 Pro 48 GB** | **Inkling 2 Mini** `MLX 4-bit` *(0.3.16; `mlx-lm` 29.0 on the same request)* | Unified mem | 450 *(512)* | **39.9** *(plain; reads images too)* |
| **Apple M3 Ultra** | **Qwen3.6-35B-A3B** `Q4_K_M` *(by [@avlp12](https://github.com/avlp12))* | Unified mem | **3,300** | **141–142** |
| **Apple M1 Pro 32 GB** | **LFM3-1.7B** `MLX 4-bit` *(0.3.11; `mlx-vlm` 119.6 and 912 in the same sitting)* | Unified mem | **1,138** | **141.4** |

</details>

---

## Models

Run `bloomery-serve --support` (or `bloomery-serve-metal --support`) to see every attached feature in your binary with zero downloads. Full memory/disk table: [`docs/models.md`](docs/models.md) · feature matrix: [`docs/support.md`](docs/support.md).

| Category | Model families | Formats |
|---|---|---|
| **30B–95B Daily Drivers** | **Muse Glimmer 1.5 30B**, **Nemotron-Labs-Cascade-3-30B-A3B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B / Qwen3-30B-A3B**, **Mistral 5 Nano**, **Nemotron 3.5 Bolt 74B-A9B**, **Inkling 2 Mini** | GGUF, NVFP4, MXFP4, MLX 4-bit *(Mac)* |
| **100B–816B Frontier MoE** | **DeepSeek-V4.1-Flash**, **Hy4.1-flash / Hy4-flash**, **NemoChonk-Flash 422B**, **Qwen3.8-Flash-Next**, **GLM-5.4**, **Ling 3.3 Flash**, **GLM-5.3-Flash**, **MiMo-V2.6-Flash**, **MiniMax-M3.1-Flash**, **Inkling 2 Small**, **Muse Spark Open 816B-A42B**, **Mistral Large 4**, **Solar-Open2-250B**, **Amazon Ergo** | GGUF, NVFP4, FP4-Local |
| **Vision & Multimodal** | **Qwen4-35B-A3B / Qwen3.8-Flash-Next**, **Mistral 5 Nano**, **MiniCPM-V 4.7 35B-A3B**, **Sage-A1.5**, **Inkling 2 Mini** | Auto-discovered `mmproj` or `--mmproj` |
| **Decision & Standard GGUF** | **Nemotron 3.5 Decision 8B**, **Clef-Flash**, **lev**, plus standard GGUF dialects *(Mistral, Mixtral, Yi, OLMo, SmolLM, StarCoder2, …)* | GGUF, NVFP4 *(capability-matched loader)* |

**Everyday recipes:**

```sh
# Concurrent multi-slot serving (auto-sizes up to 8 slots from free memory)
bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --parallel auto

# Long-context / multi-slot Hadamard KV quantization (-ctk/-ctv: f16, q8_0, hq4_1, hq4, hq3)
bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --parallel 4 --slot-ctx 262144 -ctk q8_0 -ctv hq4
bloomery-serve --hf unsloth/GLM-5.3-Flash-GGUF:UD-Q4_K_XL --ctx 131072 -ctk hq4

# Decode-time Korean script guard (blocks stray Hanja/kana/Cyrillic; overridable per request)
bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --output-lang ko

# Serve a local NVFP4 / MXFP4 / MLX folder directly (no conversion)
bloomery-serve --model glimmer -m /models/Muse-Glimmer-1.5-30B-NVFP4

# GPU expert quantizer (IQ1_S / IQ2_XXS, llama-quantize compatible)
bloomery-quantize --help   # see docs/quantize.md
```

---

## Install

Prebuilt archives are on the [releases page](https://github.com/midagedev/bloomery/releases) ([v0.4.21](https://github.com/midagedev/bloomery/releases/tag/v0.4.21)). Build from source: [`docs/BUILD.md`](docs/BUILD.md) (Linux/Windows) · [`docs/mac.md`](docs/mac.md#build-from-source) (macOS).

| Platform | Requirements | Recommended | Guide |
|---|---|---|---|
| **Linux x86-64 / WSL2** | AVX2 CPU, glibc ≥ 2.34, NVIDIA cc ≥ 8.6, driver R580+ (CUDA 13) | `install.sh` *(auto-picks `sm120a` on RTX 50, `sm86` on RTX 30/40)* | [`docs/serving.md`](docs/serving.md) |
| **DGX Spark (GB10)** | DGX OS 7 (Ubuntu 24.04), driver R580+ (CUDA 13) | `install.sh` or Docker *(`linux-aarch64-cuda-sm121a`)* | [`docs/dgx-spark.md`](docs/dgx-spark.md) |
| **Apple Silicon** | macOS 26.2+ (signed & notarized `bloomery-serve-metal`) | `brew install midagedev/tap/bloomery` | [`docs/mac.md`](docs/mac.md) |
| **Windows / Desktop** | Windows 10/11 x64 + CUDA 13.1+ *(native preview)*; macOS/Win app ([v0.4.1](https://github.com/midagedev/bloomery/releases/tag/v0.4.1)) | Release zip or WSL2 | [`docs/windows-build.md`](docs/windows-build.md) |

<details>
<summary><b>Docker, tarball, Homebrew, and Windows PowerShell commands</b></summary>

```sh
# Docker (Linux x86-64: images from v0.4.13 pick sm_120a on RTX 50 and sm_86 elsewhere at start; DGX Spark arm64; requires NVIDIA Container Toolkit)
docker run --gpus all -p 8080:8080 -v bloomery-cache:/root/.cache/bloomery \
  ghcr.io/midagedev/bloomery --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M

# Plain tarball (RTX 50 / Blackwell users should pick the sm120a archive)
tar -xzf bloomery-0.4.21-linux-x86_64-cuda-sm86.tar.gz && cd bloomery-0.4.21-linux-x86_64-cuda-sm86
bin/bloomery-serve --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M
```

```powershell
# Windows native preview (RTX 50: sm120a; RTX 30/40: sm86 or WSL2)
Expand-Archive bloomery-0.4.8-windows-x86_64-cuda-sm120a.zip -DestinationPath .
cd bloomery-0.4.8-windows-x86_64-cuda-sm120a
bin\bloomery-serve.exe --recommend --json
```

</details>

---

## Good to Know

- **GPUs supported:** NVIDIA (`sm_86+`, driver R580+ / CUDA 13) and Apple Silicon Metal (macOS 26.2+). AMD GPUs are not supported yet.
- **Multi-slot concurrency:** the CUDA seats support resident multi-slot serving (`--parallel N|auto`, `--slot-ctx S`), except GLM-5.4, which holds one conversation; see `bloomery-serve --support` or [`docs/serving.md` §12](docs/serving.md#12-limits) for per-seat batching and prompt-cache details.
- **NVMe paging:** Models exceeding host RAM are bounded by NVMe read throughput; dual-NVMe mirrored shards recover +32–49 % decode ([`docs/numbers.md`](docs/numbers.md#dual-nvme-mirrored-shards-0313-rtx-a6000--rtx-3090)).

---

## Docs

| Topic | Guides |
|---|---|
| **Getting started** | [`docs/evaluating.md`](docs/evaluating.md) · [`docs/models.md`](docs/models.md) · [`docs/serving.md`](docs/serving.md) · [`docs/support.md`](docs/support.md) |
| **Coding agents** | [`docs/agents.md`](docs/agents.md) · [`docs/claude-code.md`](docs/claude-code.md) · [`docs/pi.md`](docs/pi.md) · [`docs/dsh.md`](docs/dsh.md) |
| **Platforms** | [`docs/dgx-spark.md`](docs/dgx-spark.md) · [`docs/mac.md`](docs/mac.md) · [`docs/windows-build.md`](docs/windows-build.md) · [`docs/HARDWARE.md`](docs/HARDWARE.md) |
| **Benchmarks & internals** | [`docs/numbers.md`](docs/numbers.md) · [`docs/performance.md`](docs/performance.md) · [`docs/quantize.md`](docs/quantize.md) · [`docs/BUILD.md`](docs/BUILD.md) · [rig-log](https://github.com/midagedev/rig-log) |

## Contributing & License

Issues and PRs are welcome in English or Korean ([`CONTRIBUTING.md`](CONTRIBUTING.md) · [한국어](CONTRIBUTING.ko.md) · [`good first issue`](https://github.com/midagedev/bloomery/labels/good%20first%20issue) · [Discussions](https://github.com/midagedev/bloomery/discussions)). Thanks to [all our contributors](https://github.com/midagedev/bloomery/graphs/contributors) and everyone who filed benchmarks and bug reports:

<a href="https://github.com/midagedev/bloomery/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=midagedev/bloomery" alt="bloomery contributors" />
</a>

Numerically verified against [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) and ggml; CUDA kernels compile with [cuda-oxide](https://github.com/NVIDIA/cuda-rust) (Apache-2.0). Licensed under **MIT** ([`LICENSE`](LICENSE) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
