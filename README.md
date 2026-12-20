<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <img src="docs/assets/banner.svg" width="720" alt="bloomery">
  </picture>
</p>

<p align="center">
  <b>Run frontier MoE models larger than your GPU — on one workstation or a Mac.</b><br>
  A drop-in <a href="https://github.com/ggml-org/llama.cpp/blob/master/tools/server">llama-server</a> (OpenAI &amp; Anthropic API), written in Rust from the HTTP server down to the CUDA and Metal kernels.
</p>

<p align="center">
  <b>English</b> · <a href="README.ko.md">한국어</a>
  &nbsp;|&nbsp;
  <a href="https://github.com/midagedev/bloomery/releases/tag/v0.4.10">v0.4.10 Release Notes</a> ·
  <a href="#status-0410">Benchmarks</a> ·
  <a href="#install">Install</a> ·
  <a href="docs/models.md">Models</a> ·
  <a href="docs/serving.md">Serving</a> ·
  <a href="docs/agents.md">Agents</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

## 30-second quick start

**Linux x86-64 / WSL2 / DGX Spark (NVIDIA GPU):**

```sh
curl -fsSL https://raw.githubusercontent.com/midagedev/bloomery/main/tools/release/install.sh | sh

# Whole-card speed (Qwen4-35B-A3B)
~/.local/bin/bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL

# Larger-than-VRAM frontier MoE on 1 GPU + host RAM (DeepSeek-V4.1-Flash-1214, 100+ tok/s, native 262K ctx)
~/.local/bin/bloomery-serve --hf midagedev/DeepSeek-V4.1-Flash-1214-GGUF:PyramidB --ctx 262144
```

**Apple Silicon Mac (Metal):**

```sh
brew install midagedev/tap/bloomery
bloomery-serve-metal --hf mlx-community/Qwen3.6-35B-A3B-4bit
```

**Connect any OpenAI client or Claude Code immediately:**

```sh
# OpenAI-compatible API
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64}'

# Claude Code on your local model (Anthropic Messages API)
ANTHROPIC_BASE_URL=http://localhost:8080 claude
```

**Let an agent pick what fits this machine** ([`docs/agents.md`](docs/agents.md)):

```sh
bloomery-serve --recommend --json                           # what fits here, ranked by speed
bloomery-serve --model qwen3.8-flash-next --dry-run --json  # exact plan, downloads nothing
bloomery-serve --model qwen3.8-flash-next --port 0          # JSON events on stdout until "ready"
```

---

## Why bloomery?

- **Models larger than your VRAM — and larger than your RAM.** Routed experts split automatically across GPU, host RAM, and NVMe. While serving, bloomery tracks routing statistics and promotes the hottest experts onto the GPU live. Serve 200B–816B MoE models (DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, MiniMax-M3.1-Flash, Muse Spark Open, Amazon Ergo) on a single workstation.
- **Measured speed — both larger-than-VRAM and whole-card.** On a single RTX 5090 + CPU split, **DeepSeek-V4.1-Flash** decodes at **68.8 tok/s** (@ 512, with adaptive residency and dual-batch GPU+CPU prefill) and **Qwen3.8-Flash-Next** reaches **118.8 tok/s** (@ 4,096; **1,739 tok/s** prefill). When the model fits on the card, **Qwen4-35B-A3B** hits **15,428 tok/s** prefill (+40.9 % vs `llama.cpp`) and **267 tok/s** plain decode (+19.7 %) — up to **588 tok/s** with causal DFlash2 speculative decoding.
- **Load checkpoints as downloaded — no conversion rituals.** Open GGUF files, NVIDIA NVFP4 / FP4-Local safetensors folders, and Apple Silicon MLX 4-bit folders directly. Vision projectors (`mmproj`) and MTP drafts beside the model are discovered by header content automatically, and unsupported dense quantizations requantize cleanly at load time.
- **Drop-in `llama-server` + persistent prompt cache.** Speaks OpenAI and Anthropic HTTP APIs and llama placement flags (`-dev`, `-ts`, `-ngl`, `--cpu-moe`, `-ot`, `--fit`). Saved prompt prefixes live in host RAM and survive intervening requests ([recorded session](https://tape.midagedev.com/r/u8fnay7pn4djqmy6vvaq)). Works out of the box with Claude Code, OpenCode, `pi`, and `dsh`.
- **Decode-time Korean script guard (`--output-lang ko`).** Stops stray Chinese characters, kana, and Cyrillic from leaking into Korean replies without touching model weights (`7/10 → 0/10` leaked prompts on `Qwen4-35B-A3B` with soft bias `-5.0`, while still allowing explicit Chinese/Japanese requests).
- **Pure Rust & no silent failures.** Every CUDA kernel is written in Rust via [cuda-oxide](https://github.com/NVIDIA/cuda-rust); Apple Silicon uses a native Rust + Metal backend. Every model reports an explicit trust tier (`verified`, `capability-matched`, or named refusal), and GPU kernels raise a fault word instead of returning corrupted text.

```mermaid
flowchart LR
  Client["OpenAI / Anthropic Clients (Claude Code, curl)"] --> Server["bloomery-serve (Rust HTTP + Prompt Cache)"]
  Loader["Content Loader (GGUF · NVFP4 · MLX · mmproj/MTP)"] --> Server

  subgraph CUDA["NVIDIA CUDA Engine (Rust + cuda-oxide)"]
    GPU["GPU Tier: Trunk + Hot Experts · DFlash2 / MTP"]
    RAM["Host RAM Tier: AVX2 / AVX-512 Experts"]
    NVME["NVMe Tier: Paged Shards + Dual Mirror"]
    GPU <-->|"Adaptive Residency"| RAM
    RAM <-->|"Prefetch"| NVME
  end

  subgraph Metal["Apple Silicon Engine (Rust + Metal)"]
    M["Unified Memory: MLX 4-bit · GGUF · Qwen4 Vision"]
  end

  Server --> GPU
  Server --> M
  GPU --> Guard["Sampler + Output-Language Guard"]
  M --> Guard
```

---

## Status (0.4.10)

0.4.10 adds **Muse Glimmer 1.5 30B** (served whole on one 32 GB+ card from Meta's published NVFP4 safetensors folder or Meta's Q4_K GGUF, with DFlash-2 and lookup speculative decoding in `bloomery-serve --model glimmer`) and **Nemotron-Labs-Cascade-3-30B-A3B** (Mamba-2 state checkpoints for multi-turn agent prefix reuse, non-256-multiple `Q4_K_M` widths, and forced-text tool-call prefix fix). On one RTX 5090 (32 GB), Glimmer 1.5 NVFP4 decodes at **95.6 tok/s** plain and **242.3 tok/s** mean with its NVFP4 assistant DFlash-2 drafter (prose 173.6 / code 274.9 / agentic 278.3 tok/s @ n=512, 2 runs/cell; Q4_K target + NVFP4 assistant **162.6 tok/s** mean), exceeding Meta's `muse-inference` baseline (91.6 plain / 238.5 drafted). On DGX Spark (GB10, serving defaults, 3 rounds), Cascade-3 dense8 runs **62.1 / 61.4 tok/s** decode (@ 0 / 4,096) and **4,456 tok/s** pp4k (1.96× vs `llama.cpp e922afc` default 2,281, 1.24× vs `-b/-ub 4096` 3,587), Mistral 5 Nano runs **25.9 / 25.7 tok/s** and **851 tok/s** pp4k, and Glimmer 1.5 NVFP4 runs **14.4 / 14.3 tok/s** plain and **550 tok/s** pp4k. Server reliability and speed fixes include cancelling non-streamed requests on client disconnect (#1393), a text index for constrained-decoding forced spans (4 ms → 0.04 ms/decision) and full tool-prefix spelling admission (#1400), GGUF 4-dim and MLX MXFP8 reader fixes (#1376, #1378), and Jinja `lstrip_blocks` (#1377).

Headline throughput in **tok/s** across representative machines. Every number is measured by `tools/ref/` or a contributor with full evidence. For full corpus tables, small-RAM RTX 3060 runs, dual-NVMe mirror A/B, `--output-lang` sweeps, Inkling 2 Small A/B, Amazon Ergo, and older cards, see [`docs/numbers.md`](docs/numbers.md).

### At a glance

| Flagship workload | Hardware | Prefill (tok/s) | Decode (tok/s) |
|---|---|---:|---:|
| **DeepSeek-V4.1-Flash** `bq3km` + r8 *(Card + CPU)* | 1× RTX 5090 32 GB + RAM | 494 *(pp4096)* | **68.8** *(@ 512)* |
| **Qwen4-35B-A3B** `NVFP4` / `UD-Q4_K_XL` | 1× RTX 5090 32 GB | **15,428–17,271** *(+40.9–58.6 % vs llama.cpp)* | 267–268 plain / **588** *(DFlash2)* |
| **Qwen4-35B-A3B** `NVFP4` folder | DGX Spark GB10 128 GB | **4,006** *(pp2048)* | 61.0 plain / **153.9** *(DFlash2)* |
| **Qwen4-35B-A3B** / **Qwen3.6-35B-A3B** | Apple M4 Pro / M5 Ultra *(Metal)* | 405.7 *(M4 Pro)* / **5,972** *(M5 Ultra)* | **50.6** *(M4 Pro)* / **211–212** *(M5 Ultra)* |

### One RTX 5090 32 GB (Linux workstation)

32-core AVX2 host, 256 GB RAM, 600 W card (driver 615.71.09). Rows for `DeepSeek-V4.1-Flash`, `Qwen3.8-Flash-Next`, `Nemotron`, `Inkling 2` Mini and Small, `Hy4-flash`, `ERNIE` and `GLM-5.3-Flash` are the 0.4.6 release sitting: `bloomery-serve 0.4.6 (09501eccd)` from the `sm_120a` archive at the serving defaults (`ctx=262144`, 2 warm rounds, means; full 2-decimal table, first-request checks and conditions in [`docs/numbers.md`](docs/numbers.md#one-rtx-5090-32-gb-at-the-serving-defaults-046-09501eccd)). Not re-measured for 0.4.6, so they keep their own conditions: `Qwen4-35B-A3B` rows measured on 0.4.2 (`ctx=32768 --autotune on`) and `Qwen3.6` on `e7180ea9` (`ctx=16896`, MTP on, range across Code / EN / KO).

| Model | Placement | Prefill (512) | Prefill (4,096) | Decode @ 512 | Decode @ 4,096 |
|---|---|---:|---:|---:|---:|
| **DeepSeek-V4.1-Flash** `bq3km` + r8 ² | Card + CPU | 306 | 494 | **68.8** | **51.1** |
| **Qwen3.8-Flash-Next** `UD-Q4_K_XL` *(MTP)* | Card + CPU | 884 | 1,739 | **110.5** | **118.8** |
| **Qwen4-35B-A3B** `UD-Q4_K_XL` ¹ | Whole card | 9,994 | 15,428 | 267–268 / **528** *(DFlash2)* | 262.6 / **481.0** *(DFlash2)* |
| **Qwen4-35B-A3B** `NVFP4` folder ¹ | Whole card | 10,362 | 15,628 *(17,271 @ 2k)* | 251–252 / **588** *(DFlash2)* | 247.5 / **396.2** *(DFlash2)* |
| **Qwen3.6-35B-A3B** `UD-Q4_K_M` *(MTP)* | Whole card | 7,922–8,326 | 11,223–11,245 | 273.8–296.0 | 244.5–294.3 |
| **Nemotron 3.5 Bolt 74B-A9B** `24GB` | Whole card | 5,113 | 7,347 | 201.1 | 198.6 |
| **Inkling 2 Mini** `UD-Q4_K_XL` *(recall)* ³ | Whole card | 7,062 | 6,804 | **251.8** | 165.7 |
| **Inkling 2 Small** `UD-Q2_K_XL` | Card + CPU | 192 | 191 | 38.8 | 37.2 |
| **Hy4-flash** `Q4_K_M` | Card + CPU | 462 | 479 | 45.9 | 45.0 |
| **ERNIE 5.5 Flash Preview** `F8M4` | Card + CPU | 196 | 173 | 46.1 | 38.6 |
| **GLM-5.3-Flash** `UD-Q4_K_XL` *(MTP)* | Card + CPU | 200 | 214 | 30.8 | 26.7 |

¹ Against `llama.cpp 59b7165` on the same card and `UD-Q4_K_XL` file, at this row's 0.4.2 conditions: prefill **+40.9 %** (15,428 vs 10,949), plain decode **+19.7 %** (267–268 vs 223.5), Korean chat **+23.1 %** (265.4 vs 215.6). Exact default-flag rows at `ctx=262144`, plain: `UD-Q4_K_XL` 14,811 pp4096 / 262.7 (0.4.6 `09501eccd`, 2 warm rounds); `NVFP4` 11,211 pp4096 [2 rounds: 9,017–13,404] / 248.9 (`main 735102192`, not re-measured for 0.4.6). 2-decimal rows: [`docs/numbers.md`](docs/numbers.md#one-rtx-5090-32-gb-at-the-serving-defaults-046-09501eccd) and [`docs/numbers.md`](docs/numbers.md#one-rtx-5090-32-gb-and-one-dgx-spark-gb10-128-gb-at-the-serving-defaults-main-735102192); DFlash2 domain breakdown: [`docs/numbers.md`](docs/numbers.md#qwen4-35b-a3b-cross-engine--causal-dflash2-042--043).
² Default resident router bonus (`lambda=0.100`, `BLOOMERY_ROUTE_RESIDENT_BONUS=0` turns it off); perplexity/task audit in [`docs/research/route-dials.md`](docs/research/route-dials.md).
³ Serving-default recall speculative draft (`draft 143/95` @ 512, `115/39` @ 4,096 on raw prose continuation). At 4,096 the draft decodes slower than plain: 165.7 here against 181.4 in the 0.4.3 sitting (`10b79c31edb0`), where the draft proposed nothing, **-8.7 %** [derived from two sittings, not a same-binary A/B]; the HF folder row reads 164.1 against 178.9 (-8.3 %). HF folder row: [`docs/numbers.md`](docs/numbers.md#one-rtx-5090-32-gb-at-the-serving-defaults-046-09501eccd).

### DGX Spark (GB10, 128 GB unified memory)

Every model wholly on the GB10 (`sm_121a`). `Qwen4-35B-A3B` on 0.4.2 (`ctx=32768 --autotune on`); `Qwen3.6` measured by [@juliankang4](https://github.com/juliankang4) at `e7180ea9` (`ctx=16896`, MTP on, range across Code / EN / KO; full 3-corpus table in [`docs/numbers.md`](docs/numbers.md#dgx-spark--rtx-5090-three-corpus-breakdown-e7180ea9-by-juliankang4)); `Qwen3.8-Flash-Next` rows on `main 735102192` (`sm_121a` cubin-packed, driver 580.178.04) at serving defaults (`ctx=262144`, warm rounds; full 8-row Spark table including `ctx=262144` `Qwen4-35B-A3B` defaults in [`docs/numbers.md`](docs/numbers.md#one-rtx-5090-32-gb-and-one-dgx-spark-gb10-128-gb-at-the-serving-defaults-main-735102192)).

| Model | Prefill | Decode (plain / draft) |
|---|---:|---:|
| **Qwen4-35B-A3B** `NVFP4` folder ¹ | 4,006 *(pp2048)* | 61.0 plain / **153.9** *(DFlash2)* |
| **Qwen4-35B-A3B** `UD-Q4_K_XL` ¹ | 3,552 *(pp2048)* | 61.6–62.1 plain / **130.4** *(DFlash2)* |
| **Qwen3.6-35B-A3B** `UD-Q4_K_M` *(MTP)* | 2,826–2,848 *(pp4096)* | 78.0–84.4 *(@ 512)* / 68.0–83.8 *(@ 4096)* |
| **Qwen3.8-Flash-Next** `NVFP4` folder *(MTP)* | 2,039 *(pp4096)* | **64.7** *(@ 512)* / 49.6 *(@ 4096)* |
| **Qwen3.8-Flash-Next** `FP4-Local` folder *(MTP)* | 2,249 *(pp4096)* | 54.6 *(@ 512)* / **51.8** *(@ 4096)* |
| **Qwen3.8-Flash-Next** `UD-Q4_K_XL` *(plain / MTP)* | 1,775 / 1,721 *(pp4096)* | 29.3 plain / **54.8** *(@ 512)*, 45.3 *(@ 4096)* *(MTP)* |
| **Nemotron-Labs-Cascade-3-30B-A3B** `Q4_K_M` dense8 *(0.4.10)* | **4,456** *(pp4096)* | **62.1** *(@ 0)* / **61.4** *(@ 4096)* |
| **Mistral 5 Nano** `MXFP4` folder *(0.4.10)* | 851 *(pp4096)* | **25.9** *(@ 0)* / **25.7** *(@ 4096)* |
| **Muse Glimmer 1.5 30B** `NVFP4` folder *(0.4.10)* | 550 *(pp4096)* | **14.4** *(@ 0)* / **14.3** *(@ 4096)* |

¹ At `main 735102192` serving defaults (`ctx=262144`, plain): `NVFP4` prefill 3,700 *(pp4096)* / decode 58.9 *(@ 512)*, 56.9 *(@ 4096)*; `UD-Q4_K_XL` prefill 3,257 *(pp4096)* / decode 59.5 *(@ 512)*, 57.6 *(@ 4096)*.

### Apple Silicon (Metal)

| Machine | Model | Prefill | Decode |
|---|---|---:|---:|
| **M5 Ultra** *(@avlp12, 0.3.9)* | **Qwen3.6-35B-A3B** | 5,972 *(pp4096)* | **211–212** *(@ 512)* |
| **M3 Ultra** *(@avlp12, 0.3.9)* | **Qwen3.6-35B-A3B** | 3,300 *(pp4096)* | **141–142** *(@ 512)* |
| **M4 Pro 48 GB** | **Qwen3.6-35B-A3B** `MLX 4-bit` / `Q4_K_M` | 1,076.5 / 1,044.5 *(pp4096)* | **101.2** / 85.6 |
| **M4 Pro 48 GB** *(0.4.2, ctx=8192)* | **Qwen4-35B-A3B** `UD-Q4_K_XL` | 405.7 *(pp2048)* | **50.6** *(50.0 KO CoT)* |

---

## Install

Prebuilt releases need **no CUDA toolkit and no Rust toolchain**. Every archive is on the [releases page](https://github.com/midagedev/bloomery/releases) ([v0.4.10](https://github.com/midagedev/bloomery/releases/tag/v0.4.10)). To build from source: [`docs/BUILD.md`](docs/BUILD.md) (Linux/Windows) or [`docs/mac.md`](docs/mac.md#build-from-source) (macOS).

| Platform | Requirements | Recommended install | Details |
|---|---|---|---|
| **Linux x86-64 / WSL2** | AVX2 CPU, glibc ≥ 2.34, NVIDIA cc ≥ 8.6, driver R580+ (CUDA 13) | `install.sh` *(auto-picks `sm120a` on RTX 50 / Blackwell, `sm86` on RTX 30/40)* | Docker, Homebrew, tarball below |
| **DGX Spark (GB10)** | DGX OS 7 (Ubuntu 24.04), driver R580+ (CUDA 13) | `install.sh` or Docker *(auto-picks `linux-aarch64-cuda-sm121a`)* | [`docs/dgx-spark.md`](docs/dgx-spark.md) |
| **Apple Silicon** | macOS 26.2+ (signed & notarized `bloomery-serve-metal`) | `brew install midagedev/tap/bloomery` or `install.sh` | [`docs/mac.md`](docs/mac.md) |
| **Windows (native)** | Windows 10/11 x64 (AVX2), CUDA 13.1+ driver *(preview)* | Unpack `bloomery-0.4.8-windows-x86_64-cuda-sm120a.zip` (or `sm86.zip`) | [`docs/windows-build.md`](docs/windows-build.md) |
| **Desktop app** | Windows x64 or Apple Silicon Mac *(first release, v0.4.1)* | Separate download on [v0.4.1 release](https://github.com/midagedev/bloomery/releases/tag/v0.4.1) | Built-in engine, chat & web assistant |

<details>
<summary><b>All install commands (Installer, Homebrew, Docker, Tarball, Windows PowerShell)</b></summary>

```sh
# Linux x86-64, WSL2, DGX Spark, or macOS (sha256-checked, links into ~/.local/bin)
curl -fsSL https://raw.githubusercontent.com/midagedev/bloomery/main/tools/release/install.sh | sh

# Homebrew (macOS Apple Silicon & Linux sm_86)
brew install midagedev/tap/bloomery

# Docker (Linux x86-64 sm_86 & DGX Spark arm64; requires NVIDIA Container Toolkit)
docker run --gpus all -p 8080:8080 -v bloomery-cache:/root/.cache/bloomery \
  ghcr.io/midagedev/bloomery --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M

# Plain tarball (Linux x86-64; RTX 50 / Blackwell users should take the sm120a archive)
tar -xzf bloomery-0.4.10-linux-x86_64-cuda-sm86.tar.gz && cd bloomery-0.4.10-linux-x86_64-cuda-sm86
bin/bloomery-serve --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M
```

```powershell
# Windows native preview (RTX 50 / Blackwell: sm120a; RTX 30/40: sm86 or WSL2)
Expand-Archive bloomery-0.4.8-windows-x86_64-cuda-sm120a.zip -DestinationPath .
cd bloomery-0.4.8-windows-x86_64-cuda-sm120a
bin\bloomery-serve.exe --recommend --json
bin\bloomery-serve.exe --model inkling-2-mini --port 8080
```

</details>

---

## Use

Every flag has a sensible default — leave `--place` and `BLOOMERY_*` unset at first so bloomery picks the optimal GPU/CPU/NVMe split and context for your hardware. The server listens on `127.0.0.1:8080` and answers `200` on `GET /health` when ready.

### Supported models

| Model family | Formats | Quick start | Highlights |
|---|---|---|---|
| **DeepSeek-V4.1-Flash** | GGUF | `bloomery-serve --hf midagedev/DeepSeek-V4.1-Flash-1017-GGUF:bq3km` | Adaptive GPU residency, dual-batch card+CPU prefill, NVMe paging, multi-slot, `dsh` ready |
| **Qwen4-35B-A3B** / **Qwen3.8-Flash-Next** | GGUF, NVFP4, FP4-Local | `bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` | Vision (`--mmproj` or auto-discovered), causal DFlash2 / MTP draft, CUDA + Metal |
| **Qwen3.6-35B-A3B** / **Qwen3-30B-A3B** / **MiniCPM-V 4.7 35B-A3B** / **Sage-A1.5** | GGUF, MLX 4-bit *(Mac)* | `bloomery-serve --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M` | Vision on Sage-A1.5, multi-slot CUDA + native Metal (`bloomery-serve-metal`) |
| **GLM-5.3-Flash** | GGUF | `bloomery-serve --hf unsloth/GLM-5.3-Flash-GGUF:UD-Q4_K_XL` | Multi-slot, MTP draft on by default, NVMe paging |
| **MiMo-V2.6-Flash** | GGUF | `bloomery-serve --hf ggml-org/MiMo-V2.6-Flash-MOPD-GGUF:MXFP4` | Multi-slot CUDA serving |
| **Inkling 2 Mini** / **Inkling 2 Small** | GGUF, checkpoint folder, MLX *(Mac)* | `bloomery-serve --model inkling-2-mini` | Prompt stream, K/V floor, recall/DSpark draft, vision on Mini (CUDA, and Metal on the Mac) |
| **MiniMax-M3.1-Flash** | NVFP4 safetensors folder | `bloomery-serve -m /models/MiniMax-M3.1-Flash-NVFP4` | Direct vendor NVFP4 load, adaptive residency, NVMe paging |
| **Nemotron 3 Nano 4B** / **Nemotron-3.5-Lightning 30B-A3B** / **Nemotron 3.5 Bolt 74B-A9B** / **Nemotron-Labs-Cascade-3-30B-A3B** | GGUF | `bloomery-serve -m <nemotron.gguf>` | Whole-card or hybrid card+CPU |
| **Muse Glimmer 1.5 30B** | NVFP4 safetensors folder, GGUF | `bloomery-serve --model glimmer -m /models/Muse-Glimmer-1.5-30B-NVFP4` | Whole on one 32 GB+ card, DFlash-2 (`BLOOMERY_DRAFT=dspark`) & lookup drafts (242.3 tok/s mean on RTX 5090) |
| **Mistral 5 Nano** | MXFP4 safetensors folder | `bloomery-serve -m /models/NemoChonk-Nano-95B-A7B-Preview` | MXFP4 experts in place, vision (`--mmproj`), prompt cache, MTP draft |
| **Muse Spark Open 816B-A42B** / **Mistral Large 4** / **Solar-Open2-250B** / **Amazon Ergo** | GGUF | `bloomery-serve -m <first-shard.gguf>` | Workstation-scale GPU + RAM + NVMe paging ([`docs/models.md`](docs/models.md)) |
| **Clef-Flash** / **lev** *(decision models)* | GGUF | `bloomery-serve --hf bartowski/Cloudflare_clef-flash-GGUF:Q5_K_M` | Structured decision endpoint |
| **Nemotron 3.5 Decision 8B** *(decision model)* | NVFP4 safetensors folder, GGUF | `bloomery-serve -m /models/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` | Direct vendor NVFP4 load, text of up to 131,072 tokens |
| **Standard GGUF dialects** *(Mistral, Mixtral, Yi, OLMo, SmolLM, StarCoder2, …)* | GGUF | `bloomery-serve-metal -m <model.gguf>` | Capability-matched loader (`trust=capability-matched`), strict feature refusal |

Check the live feature matrix compiled into your binary with zero downloads:

```sh
bloomery-serve --support           # or bloomery-serve-metal --support
```

### Everyday recipes

```sh
# Serve multiple concurrent requests (auto-sizes up to 8 slots from available memory)
bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --parallel auto

# Keep Korean replies clean (blocks stray Hanja/kana/Cyrillic at decode time; per-request override via output_lang)
bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --output-lang ko

# Serve a local NVFP4 / FP4-Local / MLX folder directly (no conversion)
bloomery-serve -m /models/Qwen3.8-Flash-Next-FP4-Local

# Quantize routed experts to IQ1_S / IQ2_XXS on GPU (byte-identical metadata to llama-quantize)
bloomery-quantize --help   # see docs/quantize.md
```

Full serving guide (slots, context, drafts, placement, dual-NVMe mirror sidecars, API keys, every route): [`docs/serving.md`](docs/serving.md). Hardware memory & disk matrix per model: [`docs/models.md`](docs/models.md).

---

## Hardware

| Platform | Verified on maintainer hardware | Reported by contributors |
|---|---|---|
| **NVIDIA CUDA** | RTX 5090 (Linux & native Windows), RTX 3060 12 GB (WSL2), RTX 3090 & RTX A6000 *(through 0.3.14)* | RTX 5090 ([#2](https://github.com/midagedev/bloomery/issues/2)), DGX Spark GB10 ([`docs/dgx-spark.md`](docs/dgx-spark.md)), multi-Spark node tier |
| **Apple Silicon** | M1 Pro, M4 Pro 48 GB | M3 Ultra, M5 Ultra ([#593](https://github.com/midagedev/bloomery/issues/593)) |

Ada cards (`sm_89`) have no community report yet, and AMD GPUs are not supported yet. On Apple M5, Metal automatically routes prompt GEMMs through the neural accelerators. Cost breakdown per decode step: [`docs/HARDWARE.md`](docs/HARDWARE.md).

---

## Why it is fast

Every item below is backed by same-engine A/B sittings in [`docs/performance.md`](docs/performance.md#why-it-is-fast) and [`docs/numbers.md`](docs/numbers.md):

- **Adaptive expert residency.** The engine counts routing hits live and promotes hot experts onto the GPU (`DeepSeek-V4.1` decode `29.48 → 43.86`, `MiniMax-M3.1-Flash` `16.52 → 21.97`, `Inkling 2 Small` `21.20 → 26.59 tok/s`).
- **Overlapped GPU + CPU prompt passes.** Prompt walks pre-promote active experts onto the card and run card and host batches concurrently (`Qwen3.8` P=4096 `733 → 1,258 tok/s` on A6000; `Inkling 2 Small` P=512 `80.1 → 170.3 tok/s` on RTX 5090).
- **Tensor-core GEMM prefills.** Native int8, NVFP4, and Metal neural-accelerator prefill kernels (`Qwen` int8 took P=4096 from `357 → 2,615 tok/s`).
- **Memory-speed CPU experts.** Hand-tuned AVX2 / AVX-512 VNNI kernels operating directly on stored quantizations with grouped dispatch on a pinned worker pool.
- **Single CUDA graph per decode step.** Host expert dispatch runs inside the step graph alongside causal DFlash2 and MTP speculative decoding.
- **Verified layer by layer.** Numerics are checked against `ik_llama.cpp` (`V4.1`: PPL `2.2401` vs `2.2378`, `97.46 %` identical top token), and gates prove failure on injected defects before fixes land ([`docs/performance.md`](docs/performance.md#how-it-is-verified)).

### Honest limits

bloomery prefers a named refusal over silent degradation. Run `bloomery-serve --support` (or read [`docs/support.md`](docs/support.md) and [`docs/serving.md` §12](docs/serving.md#12-limits)) for the exact per-model matrix. Key caveats to know up front:

- **GPU support:** NVIDIA (`sm_86+`, driver R580+ / CUDA 13) and Apple Silicon Metal (macOS 26.2+) only; AMD GPUs are not yet supported.
- **Concurrency:** `qwen38`, `qwen3`, `glm`, `ds41`, and `mimo2` batch parallel slots; several single-sequence families (`ergo`, `nemotron`, `musespark`, `inkling2` on CUDA, etc.) currently serve one slot (`--parallel 1`). `bloomery-serve-metal` takes `--parallel N` as N slots that take one session in turns: concurrency, not more tokens a second ([`docs/mac.md`](docs/mac.md)).
- **Windows native & Desktop app:** First previews (native Windows zip tested on RTX 5090; older cards should use WSL2; RDMA node tier is Linux-only; the desktop app drives other apps' windows on Windows and macOS).
- **Small-RAM / NVMe paging:** When a model overflows RAM, decode speed is bounded by NVMe read throughput; mirrored dual-NVMe shards recover +32–49 % decode and +55–78 % prefill ([`docs/numbers.md`](docs/numbers.md#dual-nvme-mirrored-shards-0313-rtx-a6000--rtx-3090)).
- **Output language filter (`--output-lang ko`):** Strips non-target scripts (Hanja, kana, Cyrillic) at decode time; does not rewrite phrasing already in Hangul. Use `"ko,hanja"` or `"ko,en"` when you want Hanja or accented Latin allowed.

---

## Docs

| Area | Pages |
|---|---|
| **Get started** | [`docs/evaluating.md`](docs/evaluating.md) · [`docs/models.md`](docs/models.md) · [`docs/serving.md`](docs/serving.md) · [`docs/support.md`](docs/support.md) |
| **Coding agents** | [`docs/agents.md`](docs/agents.md) · [`docs/claude-code.md`](docs/claude-code.md) · [`docs/pi.md`](docs/pi.md) · [`docs/dsh.md`](docs/dsh.md) |
| **Platforms** | [`docs/dgx-spark.md`](docs/dgx-spark.md) · [`docs/mac.md`](docs/mac.md) · [`docs/windows-build.md`](docs/windows-build.md) · [`docs/HARDWARE.md`](docs/HARDWARE.md) |
| **Benchmarks & tools** | [`docs/numbers.md`](docs/numbers.md) · [`docs/performance.md`](docs/performance.md) · [`docs/quantize.md`](docs/quantize.md) · [rig-log](https://github.com/midagedev/rig-log) *(Korean logs)* |
| **Build & internals** | [`docs/BUILD.md`](docs/BUILD.md) · [`docs/cuda-oxide.md`](docs/cuda-oxide.md) · [`docs/upstream/`](docs/upstream/) · [`AGENTS.md`](AGENTS.md) · [`docs/README.md`](docs/README.md) |

## Contributing

Issues and pull requests are welcome in English or Korean: [`CONTRIBUTING.md`](CONTRIBUTING.md) ([한국어](CONTRIBUTING.ko.md)). High-impact areas: new model architectures ([`docs/contrib/new-model.md`](docs/contrib/new-model.md)), DGX Spark ([`docs/contrib/dgx-spark.md`](docs/contrib/dgx-spark.md)), Apple Silicon ([`docs/contrib/mac.md`](docs/contrib/mac.md)), and hardware we do not own. Starter tasks carry [`good first issue`](https://github.com/midagedev/bloomery/labels/good%20first%20issue); questions go to [Discussions](https://github.com/midagedev/bloomery/discussions). AI-assisted PRs are welcome — reviews check for one owner per shared rule, no silent failure, and solid tests.

Thanks to [@juliankang4](https://github.com/juliankang4) (DGX Spark, NVFP4/FP4-Local, multi-slot serving, start screen), [@Burntgogi](https://github.com/Burntgogi) (shared owners across models, Flint), [@avlp12](https://github.com/avlp12) (M3 Ultra & M5 Ultra benchmarks), and everyone who filed an issue.

## References & license

Numerical accuracy is validated against [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) and ggml; [exllamav3](https://github.com/turboderp-org/exllamav3) and [mistral.rs](https://github.com/EricLBuehler/mistral.rs) are cited design references (all MIT). CUDA kernels compile with [cuda-oxide](https://github.com/NVIDIA/cuda-rust) (Apache-2.0). AI assistants helped write code and docs; every published number was measured with `tools/ref/` or contributor evidence.

Licensed under **MIT** ([`LICENSE`](LICENSE)). `crates/oxide-ice-unroll` carries NVIDIA Apache-2.0 headers. Third-party notices: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
