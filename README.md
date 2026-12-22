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
  <a href="https://github.com/midagedev/bloomery/releases/tag/v0.4.12">v0.4.12</a>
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

- **Run models larger than your VRAM (and RAM).** Routed MoE experts automatically tier across GPU, host RAM, and NVMe — while live adaptive residency promotes hot experts onto your GPU on the fly (`DeepSeek-V4.1-Flash` **68.8 tok/s**, `Qwen3.8-Flash-Next` **118.8 tok/s** on 1× RTX 5090 + RAM).
- **Beat reference engines on whole-card models.** On RTX 5090, **Muse Glimmer 1.5** hits **260.8 tok/s** mean with DFlash-2 (**302.9** agentic / **288.1** code / **191.4** prose), **+9.4 %** faster than Meta's `muse-inference` (**238.5**), while Q4_K GGUF jumps to **231.3 tok/s** (**+42.7 %** vs 0.4.10); **Nemotron Cascade 3** hits **431.1 tok/s** plain (**+14.0 %** vs `llama.cpp` 378.3) and **387.8 tok/s** dense8 (**+15.7 %** vs `llama.cpp` 335.0); **Qwen4-35B-A3B** reaches **588 tok/s** drafted (**+40.9 %** prefill / **+19.7 %** decode vs `llama.cpp`).
- **Load checkpoints as downloaded — zero conversion.** Open GGUF, NVIDIA NVFP4 / MXFP4 safetensors folders, and Apple MLX 4-bit folders directly in place. Vision projectors (`mmproj`) and speculative drafts are discovered automatically.
- **Built for real coding agents & clean Korean.** Drop-in OpenAI/Anthropic HTTP APIs, persistent host-RAM prompt cache across turns, engine-wide Hadamard-rotated KV quantization (`-ctk`/`-ctv` `f16|q8_0|hq4_1|hq4|hq3`, shrinking 1M-token `Qwen4-35B-A3B` KV from **20.80 → 4.03 GB** `-80.6 %` and lifting `GLM-5.3-Flash` GPU experts by **+71–78**), `--output-lang ko` decode-time script guard (`7/10 → 0/10` stray Hanja/kana leaks on `Qwen4-35B-A3B`), and pure-Rust CUDA (`cuda-oxide`) + Metal kernels with explicit trust tiers and zero silent corruption.

---

## Status (0.4.12)

**What's new in [v0.4.12](https://github.com/midagedev/bloomery/releases/tag/v0.4.12):**
- **Engine-wide Hadamard-rotated KV cache quantization (RTX 5090):** Self-inverse randomized FWHT (`H_128`/`H_256`/`H_512`) + `--cache-type-k`/`-ctk` & `--cache-type-v`/`-ctv` (`f16`, `q8_0`, `hq4_1`, `hq4`, `hq3`) across **Glimmer 1.5**, **Flint / K-EXAONE**, **Ergo**, **DeepSeek-V4.1-Flash**, **GLM-5.3-Flash**, and **Qwen3 / 3.5 / 3.6 / 3.8 / Qwen4** (including QSA sparse + MTP38 + `--cache-ram`). On RTX 5090: `Qwen4-35B-A3B` 4×256K (1M) KV drops `20.80 → 8.05 GB` (`q8_0/hq4`, **374.6–397.6 tok/s**), `5.37 GB` (`hq4`, **−74.2 %**), `4.03 GB` (`hq3`, **−80.6 %**); `GLM-5.3-Flash` 128K gains **+71–78 GPU experts** (`25.6–26.5 → 26.6–28.2 tok/s` `hq4_1`/`hq3`); `DeepSeek-V4.1-Flash` holds **40.8 / 53.9 tok/s** (`hq4`) and **508.7 tok/s** prefill (`hq3`), all 4/4 exact recall ([details](docs/numbers.md#hadamard-rotated-kv-cache-quantization-rtx-5090-32-gb)).
- **Multi-slot concurrency across every CUDA seat & on-demand vision offloading:** Resident multi-slot serving (`--parallel N|auto`, `--slot-ctx S`) now spans all 19 CUDA seats — adding **Muse Glimmer 1.5**, **Nemotron / Cascade-3**, **Mistral 5**, **Inkling 2**, **Ergo**, **Solar-Open2**, **Muse Spark**, **Ernie 5.5**, **Kimi K3**, and **Raon 1** — alongside automatic on-demand vision-tower offloading (`--vision-offload auto|gpu|cpu`).
- **Session cache release & K/V give-back across every K/V-floored seat (`cache_release: 1`, `POST /cache/release`, `--kv-giveback reset`):** Generation routes (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/completion`, `/v1/completions`) accept a per-session `"cache_key"` without altering prompt tokens or outputs; `POST /cache/release` drops that session's prompt-cache states (keeping one unclaimed shared-prefix trunk), erases its idle slots through `--kv-giveback reset`, defers busy slots without blocking, and exports Prometheus release counters on `/metrics`. (`--kv-giveback reset`, `off` by default) is now attached to all five K/V-floored CUDA seats (`inkling2`, `qwen38`, `ds41`, `kimik3`, `hy4`), unmapping K/V pages past `--kv-floor` and restoring demoted GPU experts on reset ([`docs/serving.md`](docs/serving.md#6-the-prompt-cache-and-named-caches)). Also fixes Muse Glimmer / Muse Spark streaming tool-call parsing (`MuseScan` waits for `<atem:invoke name="…">` and normalizes doubled `NAME.NAME` invokes).
- **Inkling 2 Mini split residency & MXFP8 host kernels + Qwen4-35B-A3B `Q5_0` PLE / K-quant shared down (PR #1407, PR #1409 by [@arkady-emelyanov](https://github.com/arkady-emelyanov)):** AVX2 `qdot::mxfp8` host kernels (measured `tile_units`), looped-trunk residency placement for Inkling 2 Mini, and `Q5_0` PLE / K-quant shared-down loading for `Qwen4-35B-A3B`.

### Headline Benchmarks

Measured throughput in **tok/s** across representative machines (lease-guarded `tools/ref/` runs or contributor evidence; RTX 5090, DGX Spark, and Apple Silicon measured independently). Full corpus splits, cards, and same-lease A/B proofs live in [`docs/numbers.md`](docs/numbers.md) and [`docs/performance.md`](docs/performance.md).

| Machine | Model | Placement | Prefill (4k) | Decode (tok/s) |
|---|---|---|---:|---:|
| **RTX 5090 32 GB** | **Muse Glimmer 1.5** `NVFP4` *(0.4.11)* | Whole card | 3,384 | 95.6 plain / **260.8** *(DFlash-2; +9.4 % vs `muse-inference` 238.5)* |
| **RTX 5090 32 GB** | **Muse Glimmer 1.5** `Q4_K` GGUF *(0.4.11)* | Whole card | 2,769 | 89.1 plain / **231.3** *(NVFP4 draft, +42.7 %)* / **222.0** *(Q8_0 draft, +53.0 %)* |
| **RTX 5090 32 GB** | **Nemotron Cascade 3** `Q4_K_M` *(0.4.11)* | Whole card | **20,713** | **431.1** plain *(+14.0 % vs `llama.cpp`)* / **387.8** dense8 *(+15.7 %)* |
| **RTX 5090 32 GB** | **Qwen4-35B-A3B** `NVFP4` / `UD-Q4_K_XL` | Whole card | **15,428–15,628** | 267 plain / **588** *(DFlash-2; +40.9 % pp vs `llama.cpp`)* |
| **RTX 5090 32 GB** | **Mistral 5 Nano** `MXFP4` folder | Card + CPU | 1,870 | **108.0** plain / **131.8** *(MTP CLI)* |
| **RTX 5090 32 GB** | **Qwen3.8-Flash-Next** `UD-Q4_K_XL` *(MTP)* | Card + CPU | 1,739 | **110.5** *(@ 512)* / **118.8** *(@ 4,096)* |
| **RTX 5090 32 GB** | **DeepSeek-V4.1-Flash** `bq3km` + r8 | Card + CPU | 494 | **68.8** *(@ 512)* / **51.1** *(@ 4,096)* |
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
| **100B–816B Frontier MoE** | **DeepSeek-V4.1-Flash**, **Qwen3.8-Flash-Next**, **GLM-5.3-Flash**, **MiMo-V2.6-Flash**, **MiniMax-M3.1-Flash**, **Inkling 2 Small**, **Muse Spark Open 816B-A42B**, **Mistral Large 4**, **Solar-Open2-250B**, **Amazon Ergo** | GGUF, NVFP4, FP4-Local |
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

Prebuilt archives are on the [releases page](https://github.com/midagedev/bloomery/releases) ([v0.4.12](https://github.com/midagedev/bloomery/releases/tag/v0.4.12)). Build from source: [`docs/BUILD.md`](docs/BUILD.md) (Linux/Windows) · [`docs/mac.md`](docs/mac.md#build-from-source) (macOS).

| Platform | Requirements | Recommended | Guide |
|---|---|---|---|
| **Linux x86-64 / WSL2** | AVX2 CPU, glibc ≥ 2.34, NVIDIA cc ≥ 8.6, driver R580+ (CUDA 13) | `install.sh` *(auto-picks `sm120a` on RTX 50, `sm86` on RTX 30/40)* | [`docs/serving.md`](docs/serving.md) |
| **DGX Spark (GB10)** | DGX OS 7 (Ubuntu 24.04), driver R580+ (CUDA 13) | `install.sh` or Docker *(`linux-aarch64-cuda-sm121a`)* | [`docs/dgx-spark.md`](docs/dgx-spark.md) |
| **Apple Silicon** | macOS 26.2+ (signed & notarized `bloomery-serve-metal`) | `brew install midagedev/tap/bloomery` | [`docs/mac.md`](docs/mac.md) |
| **Windows / Desktop** | Windows 10/11 x64 + CUDA 13.1+ *(native preview)*; macOS/Win app ([v0.4.1](https://github.com/midagedev/bloomery/releases/tag/v0.4.1)) | Release zip or WSL2 | [`docs/windows-build.md`](docs/windows-build.md) |

<details>
<summary><b>Docker, tarball, Homebrew, and Windows PowerShell commands</b></summary>

```sh
# Docker (Linux x86-64: images after v0.4.12 pick sm_120a on RTX 50 and sm_86 elsewhere at start; DGX Spark arm64; requires NVIDIA Container Toolkit)
docker run --gpus all -p 8080:8080 -v bloomery-cache:/root/.cache/bloomery \
  ghcr.io/midagedev/bloomery --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M

# Plain tarball (RTX 50 / Blackwell users should pick the sm120a archive)
tar -xzf bloomery-0.4.12-linux-x86_64-cuda-sm86.tar.gz && cd bloomery-0.4.12-linux-x86_64-cuda-sm86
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
