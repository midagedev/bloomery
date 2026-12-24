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
  <a href="#status-0412">Benchmarks</a> ·
  <a href="#models">Models</a> ·
  <a href="#install">Install</a> ·
  <a href="#docs">Docs</a> ·
  <a href="https://github.com/midagedev/bloomery/releases/tag/v0.4.15">v0.4.15</a>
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

- **Run models larger than your VRAM (and RAM).** Routed MoE experts automatically tier across GPU, host RAM, and NVMe — while live adaptive residency promotes hot experts onto your GPU on the fly (`DeepSeek-V4.1-Flash` **68.8 tok/s**, `Qwen3.8-Flash-Next` **120.4 tok/s**, `Mistral 5 Nano` **257.6 tok/s** on 1× RTX 5090 + RAM).
- **Beat reference engines on whole-card models.** On RTX 5090, **Muse Glimmer 1.5** hits **260.8 tok/s** mean with DFlash-2 (**302.9** agentic / **288.1** code / **191.4** prose), **+9.4 %** faster than Meta's `muse-inference` (**238.5**), while Q4_K GGUF jumps to **231.3 tok/s** (**+42.7 %** vs 0.4.10); **Nemotron Cascade 3** hits **431.1 tok/s** plain (**+14.0 %** vs `llama.cpp` 378.3) and **387.8 tok/s** dense8 (**+15.7 %** vs `llama.cpp` 335.0); **Qwen4-35B-A3B** reaches **588 tok/s** drafted (**+40.9 %** prefill / **+19.7 %** decode vs `llama.cpp`).
- **Load checkpoints as downloaded — zero conversion.** Open GGUF, NVIDIA NVFP4 / MXFP4 safetensors folders, and Apple MLX 4-bit folders directly in place. Vision projectors (`mmproj`) and speculative drafts are discovered automatically.
- **Built for real coding agents & clean Korean.** Drop-in OpenAI/Anthropic HTTP APIs, persistent host-RAM prompt cache across turns, engine-wide Hadamard-rotated KV quantization (`-ctk`/`-ctv` `f16|q8_0|hq4_1|hq4|hq3`, shrinking 1M-token `Qwen4-35B-A3B` KV from **20.80 → 4.03 GB** `-80.6 %` and lifting `GLM-5.3-Flash` GPU experts by **+71–78**), `--output-lang ko` decode-time script guard (`7/10 → 0/10` stray Hanja/kana leaks on `Qwen4-35B-A3B`), and pure-Rust CUDA (`cuda-oxide`) + Metal kernels with explicit trust tiers and zero silent corruption.

---

## Status (0.4.15)

**What's new in [v0.4.15](https://github.com/midagedev/bloomery/releases/tag/v0.4.15)** (RTX 5090, 600 W; every pair from one lease):
- **Hy4.1-flash runs** (`--model hy4`), from Tencent's official GGUF and from the community one, with tools, thinking and (official file) images. 
- **NemoChonk-Flash 422B runs on one RTX 5090 and system memory** (`--model mistral5`), from Mistral's own folder. With its draft, conversation reads **32.0 tok/s**, structured text **37.4** and prose **36.1**; llama.cpp's best on the same machine is 20.8, 23.1 and 22.7. A 4K prompt reads at 984 against 378.
- **DeepSeek-V4.1-Flash writes 36 % faster after a long prompt**: 56.8 → **77.1 tok/s** at a depth of 16K (`1214` Q3_K_M, the step alone). A tie between experts of nearly the same score now goes to the one that is on the card. The answer stays close to the exact choice (KL 0.035, the same first token at 92.9 % of positions; Korean 90.2 %). `BLOOMERY_ROUTE_RESIDENT_BONUS=0.1` is the former setting and `0` the exact one.
- **Muse Glimmer 1.5 `NVFP4` reads prompts 29 % faster**: 4,096 ids 7,067 → **9,090 tok/s**, 16,384 ids 6,661 → **8,490**. With DFlash 2 loaded, 5,732 → 6,989.
- **Mistral 5 Nano writes 4 to 13 % faster with its draft and 13 to 15 % faster without**, from six-bit dense weights: conversation 256.6 → **268.4 tok/s**, prose 265.3 → **298.7**. KLD to the folder's 16-bit weights goes from 0.0032 to 0.0037; `BLOOMERY_MXFP6=off` keeps eight bits.
- **Qwen4-35B-A3B with DFlash 2 writes 3 to 8 % faster**: conversation 475.5 → **492.8 tok/s**, structured text 1,075 → **1,103**, Korean 314.8 → **338.7**.

### Headline Benchmarks

Measured throughput in **tok/s** across representative machines (lease-guarded `tools/ref/` runs or contributor evidence; RTX 5090, DGX Spark, and Apple Silicon measured independently). Full corpus splits, cards, and same-lease A/B proofs live in [`docs/numbers.md`](docs/numbers.md) and [`docs/performance.md`](docs/performance.md).

| Machine | Model | Placement | Prefill (4k) | Decode (tok/s) |
|---|---|---|---:|---:|
| **RTX 5090 32 GB** | **Muse Glimmer 1.5** `NVFP4` *(draft 0.4.11)* | Whole card | **9,090** | 95.6 plain / **260.8** *(DFlash-2; +9.4 % vs `muse-inference` 238.5)* |
| **RTX 5090 32 GB** | **Muse Glimmer 1.5** `Q4_K` GGUF *(0.4.11)* | Whole card | **3,700** | 89.1 plain / **231.3** *(NVFP4 draft, +42.7 %)* / **222.0** *(Q8_0 draft, +53.0 %)* |
| **RTX 5090 32 GB** | **Nemotron Cascade 3** `Q4_K_M` *(0.4.11)* | Whole card | **20,713** | **431.1** plain *(+14.0 % vs `llama.cpp`)* / **387.8** dense8 *(+15.7 %)* |
| **RTX 5090 32 GB** | **Qwen4-35B-A3B** `NVFP4` / `UD-Q4_K_XL` | Whole card | **15,428–15,628** | 284 plain / **614** *(`UD-Q4_K_XL` with MTP, its default, structured text; the `NVFP4` folder has no MTP draft)* / **977** *(`UD-Q4_K_XL` with DFlash-2, structured text)* |
| **RTX 5090 32 GB** | **Mistral 5 Nano** `MXFP4` folder | Card + CPU | **7,357** *(4.8k)* | 193–203 plain / **257.6** *(MTP, the default, conversation)* / **419.9** *(structured text)* |
| **RTX 5090 32 GB** | **NemoChonk-Flash 422B** `MXFP4` folder *(0.4.15)* | Card + CPU | 984 | 28–32 plain / **32.0** *(MTP, conversation; `llama.cpp` 20.8)* / **37.4** *(structured text; 23.1)* |
| **RTX 5090 32 GB** | **Qwen3.8-Flash-Next** `UD-Q4_K_XL` *(MTP)* | Card + CPU | 1,755 | **112.0** *(@ 512)* / **120.4** *(@ 4,096)* |
| **RTX 5090 32 GB** | **DeepSeek-V4.1-Flash** `bq3km` + r8 *(0.4.6)* | Card + CPU | 494 / **1,411** *(16k, `1214` Q3_K_M)* | **68.8** *(@ 512)* / **77.1** *(@ 16k, `1214` Q3_K_M, the step alone)* |
| **DGX Spark GB10** | **Nemotron Cascade 3** `Q4_K_M` dense8 *(0.4.11)* | Whole card | **4,456** | **64.1** *(@ 128; +2.4 % vs 0.4.10, 1.96× pp vs `llama.cpp`)* |
| **DGX Spark GB10** | **Muse Glimmer 1.5** `NVFP4` *(0.4.11)* | Whole card | 550 | 14.3 plain / **43.6** *(DFlash-2 mean; **53.8** code, 3.06×)* |
| **DGX Spark GB10** | **Qwen4-35B-A3B** `NVFP4` folder | Whole card | 4,006 *(pp2k)* | 61.0 plain / **153.9** *(DFlash-2)* |
| **DGX Spark GB10** | **Mistral 5 Nano** `MXFP4` folder | Whole card | 851 | **25.9** *(@ 0)* / **25.7** *(@ 4k)* |
| **Apple Silicon** | **Qwen3.6-35B-A3B** *(Metal)* | Unified mem | 1,077 *(M4 Pro)* / **5,972** *(M5 Ultra)* | **101.2** *(M4 Pro MLX)* / **211–212** *(M5 Ultra)* |

---

## Models

Run `bloomery-serve --support` (or `bloomery-serve-metal --support`) to see every attached feature in your binary with zero downloads. Full memory/disk table: [`docs/models.md`](docs/models.md) · feature matrix: [`docs/support.md`](docs/support.md).

| Category | Model families | Formats |
|---|---|---|
| **30B–95B Daily Drivers** | **Muse Glimmer 1.5 30B**, **Nemotron-Labs-Cascade-3-30B-A3B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B / Qwen3-30B-A3B**, **Mistral 5 Nano**, **Nemotron 3.5 Bolt 74B-A9B**, **Inkling 2 Mini** | GGUF, NVFP4, MXFP4, MLX 4-bit *(Mac)* |
| **100B–816B Frontier MoE** | **DeepSeek-V4.1-Flash**, **Hy4.1-flash / Hy4-flash**, **NemoChonk-Flash 422B**, **Qwen3.8-Flash-Next**, **GLM-5.3-Flash**, **MiMo-V2.6-Flash**, **MiniMax-M3.1-Flash**, **Inkling 2 Small**, **Muse Spark Open 816B-A42B**, **Mistral Large 4**, **Solar-Open2-250B**, **Amazon Ergo** | GGUF, NVFP4, FP4-Local |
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

Prebuilt archives are on the [releases page](https://github.com/midagedev/bloomery/releases) ([v0.4.15](https://github.com/midagedev/bloomery/releases/tag/v0.4.15)). Build from source: [`docs/BUILD.md`](docs/BUILD.md) (Linux/Windows) · [`docs/mac.md`](docs/mac.md#build-from-source) (macOS).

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
tar -xzf bloomery-0.4.15-linux-x86_64-cuda-sm86.tar.gz && cd bloomery-0.4.15-linux-x86_64-cuda-sm86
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
- **Multi-slot concurrency:** All 19 CUDA seats support resident multi-slot serving (`--parallel N|auto`, `--slot-ctx S`); see `bloomery-serve --support` or [`docs/serving.md` §12](docs/serving.md#12-limits) for per-seat batching and prompt-cache details.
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
