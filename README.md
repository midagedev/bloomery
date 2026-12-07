<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <img src="docs/assets/banner.svg" width="720" alt="bloomery">
  </picture>
</p>

<p align="center">
  <b>bloomery is a fast LLM inference server for mixture-of-experts models that are larger than the GPU.</b><br>
  It runs on NVIDIA cards, the DGX Spark included, and on Apple Silicon through Metal.<br>
  A drop-in <a href="https://github.com/ggml-org/llama.cpp/blob/master/tools/server">llama-server</a>, in Rust from the HTTP server down to the CUDA kernels.
</p>

<p align="center">
  <a href="https://github.com/midagedev/bloomery/releases/tag/v0.4.5">0.4.5 release notes</a> ·
  <a href="docs/models.md">Models</a> ·
  <a href="docs/serving.md">Serving</a> ·
  <a href="docs/agents.md">Agents</a> ·
  <a href="docs/evaluating.md">Evaluating</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

```sh
curl -fsSL https://raw.githubusercontent.com/midagedev/bloomery/main/tools/release/install.sh | sh
~/.local/bin/bloomery-serve --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M
```

These two commands install the latest release on Linux x86-64 with an NVIDIA GPU (or on Windows inside WSL2) and
serve Qwen3-30B-A3B on port 8080; [Use](#use) sends it a first request. The same installer takes the GB10 archive on a
DGX Spark ([DGX Spark](#dgx-spark-and-other-gb10-machines)), an Apple Silicon Mac runs `bloomery-serve-metal`
([Apple Silicon](#apple-silicon)), and an RTX 50 series card on Windows runs the Windows archive's `bloomery-serve.exe`
([Windows](#windows-native)). Homebrew, Docker and the plain tarball are under [Install](#install).

**From an agent.** Hand Claude Code, Codex or a script [`docs/agents.md`](docs/agents.md). The agent asks the machine
what fits, then starts the model by its name. stdout carries JSON, and every refusal ends with a named exit code and
the command to run next:

```sh
bloomery-serve --recommend --json                           # what this machine serves, and the fastest variant of each
bloomery-serve --model qwen3.8-flash-next --dry-run --json  # the start it would run; downloads nothing
bloomery-serve --model qwen3.8-flash-next --port 0          # start it: one JSON event a line, then "ready" with the url
```

On a Mac the server is `bloomery-serve-metal`, and the agent follows the "On a Mac" steps in the same page. To run a
coding agent on the model you just started — pi on a Mac, dsh on DeepSeek-V4.1-Flash, Claude Code or OpenCode on a
fast card set, see [Which coding agent](docs/agents.md#which-coding-agent).

## What it does

- **Models larger than the cards, and larger than the host's RAM.** The routed experts live on the cards and in host
  RAM, and the engine moves the experts it calls most onto the card while it runs. bloomery serves Muse Spark Open
  816B-A42B (225.6 GB of weights) and MiniMax-M3.1-Flash (250.1 GB, or 143.9 GB as Unsloth's 2-bit GGUF) on two cards
  with 72 GB between them, and Amazon Ergo (336.04 GB) on one RTX 5090 with host RAM and NVMe. When the RAM
  cannot hold the host's share either, Qwen3.8, GLM-5.3-Flash, DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash, Muse Spark
  Open, Solar-Open2, Amazon Ergo and the Nemotron-3.5 MoE models page the rest from NVMe.
- **Checkpoint folders as downloaded.** MiniMax-M3.1-Flash loads from its vendor's NVFP4 safetensors folder, and
  Qwen3.8 / Qwen4-35B-A3B from their NVFP4 or FP4-Local folders, with no conversion and no requant. Everything else loads from GGUF.
- **Apple Silicon.** A Metal backend serves Qwen4-35B-A3B, Qwen3.6-35B-A3B, and Qwen3-30B-A3B on a Mac GPU. The verified path is
  mlx-community's 4-bit folders as downloaded. Q4_K_M / UD-Q4_K_XL GGUF files run (Qwen4-35B-A3B `UD-Q4_K_XL`, Qwen3.6 `UD-Q4_K_XL`,
  Ornith-1.5-35B and MiniCPM-V 4.7 35B-A3B text only). Prompts run in batched passes, and a
  follow-up turn reads only its new messages ([below](#apple-silicon)).
- **Native Windows and a desktop app.** An RTX 50 series card runs `bloomery-serve.exe` from the Windows zip, and an
  app for Windows and Apple Silicon starts the engine and chats with it ([Windows](#windows-native),
  [Desktop app](#desktop-app)). Both are first releases.
- **A quantizer that writes the final set.** `bloomery-quantize` writes a GGUF set's routed-expert stacks as IQ1_S or
  IQ2_XXS on the card and every other tensor by the host's K-quant rules, the metadata and shard layout as
  `llama-quantize` writes them, byte-identical to its output for the same input and options ([`docs/quantize.md`](docs/quantize.md)).
- **llama-server compatible.** The same HTTP API (OpenAI and Anthropic), GGUF files and flag spellings, including the
  placement flags (`-dev`, `-ts`, `-ngl`, `--cpu-moe`, `-ot`, `--fit`) with llama's meaning. Your client works
  unchanged ([Use](#use)).
- **A prompt cache that survives other requests.** Saved prompt states stay in host RAM: a request that shares a prefix
  with an earlier one restores it, even after another request used the slot
  ([recorded on tape](https://tape.midagedev.com/r/u8fnay7pn4djqmy6vvaq)).
- **Several requests in one pass** (on the `qwen38`, `qwen3`, `glm`, `ds41` and `mimo2` seats), speculative decoding (MTP, DSpark) on by default where a model has a draft, and
  one CUDA graph per decode step with the CPU experts inside it.
- **Rust all the way down.** Every CUDA kernel is written in Rust and compiled with
  [cuda-oxide](https://github.com/NVIDIA/cuda-rust); the Metal backend's host side is Rust, its kernels Metal
  Shading Language.

## Install

Every path below installs a prebuilt release: no CUDA toolkit and no Rust toolchain. The installer, the Docker image
and Homebrew all take the latest release. To build from source instead: [`docs/BUILD.md`](docs/BUILD.md) on Linux,
[`docs/mac.md`](docs/mac.md#build-from-source) on a Mac.

### DGX Spark and other GB10 machines

The release carries a GB10 archive (`linux-aarch64-cuda-sm121a`, built for the GB10's FP4 tensor cores, its GPU code
compiled ahead) and a linux/arm64 variant of the Docker image `ghcr.io/midagedev/bloomery` made from it. On a GB10
the installer picks that archive and Docker pulls that variant by itself. The machine needs DGX OS 7 (Ubuntu 24.04,
glibc 2.39) and an NVIDIA driver of R580 or newer (CUDA 13). When a release's GB10 archive is not there yet, the installer stops at
its download by name; `install.sh --version <tag>` installs an earlier release.

```sh
# Docker (needs the host's NVIDIA Container Toolkit; model downloads live in the bloomery-cache volume)
docker run --gpus all -p 8080:8080 -v bloomery-cache:/root/.cache/bloomery \
  ghcr.io/midagedev/bloomery --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M

# or the installer: it checks that every GPU is a GB10 and links bloomery-serve into ~/.local/bin
curl -fsSL https://raw.githubusercontent.com/midagedev/bloomery/main/tools/release/install.sh | sh
~/.local/bin/bloomery-serve --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M
```

A 128 GB GB10 holds every routed expert of Qwen3.8-Flash-Next on the GPU, and NVIDIA's FP4-Local and NVFP4 checkpoint
folders serve as downloaded: `bloomery-serve -m <folder>`. In Docker, mount the folder and name it inside the
container, for example `-v /path/to/models:/models ... ghcr.io/midagedev/bloomery -m
/models/Qwen3.8-Flash-Next-FP4-Local`. Which folder to pick, the slots, the context, the MTP draft and the memory each
start takes: [`docs/dgx-spark.md`](docs/dgx-spark.md).

### Linux x86-64

The machine needs an x86-64 CPU with AVX2, FMA and BMI2 (x86-64-v3), glibc 2.34 or newer, an NVIDIA GPU of compute
capability 8.6 or newer and driver R580 or newer (CUDA 13). An older driver is refused at the start.

```sh
# the installer: latest release, sha256-checked, symlink into ~/.local/bin
curl -fsSL https://raw.githubusercontent.com/midagedev/bloomery/main/tools/release/install.sh | sh

# or Homebrew
brew install midagedev/tap/bloomery

# or Docker (needs the host's NVIDIA Container Toolkit; model downloads live in the bloomery-cache volume)
docker run --gpus all -p 8080:8080 -v bloomery-cache:/root/.cache/bloomery \
  ghcr.io/midagedev/bloomery --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M

# or the plain tarball
tar -xzf bloomery-0.4.5-linux-x86_64-cuda-sm86.tar.gz && cd bloomery-0.4.5-linux-x86_64-cuda-sm86
bin/bloomery-serve --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M
```

The tarballs are on the [releases page](https://github.com/midagedev/bloomery/releases)
([0.4.5](https://github.com/midagedev/bloomery/releases/tag/v0.4.5)).

From 0.3.11 the release carries an archive for the RTX 50 series (`linux-x86_64-cuda-sm120a`, compute capability 12.0:
the RTX 5090 and the RTX PRO Blackwell cards), built for the Blackwell FP4 and FP8 tensor cores. The installer takes it
when every GPU the machine lists is compute capability 12.0, and the `linux-x86_64-cuda-sm86` archive on any other
machine, or from a release without the new one. Docker and Homebrew stay on the sm_86 archive. That build has no native
FP4 products, so an RTX 5090 runs it as an Ampere card, and the model pick (`--model NAME`) then ranks GGUF files
before FP4 folders. On a 12.0 card take the sm_120a archive: the installer does, or download
`bloomery-<version>-linux-x86_64-cuda-sm120a.tar.gz` from the releases page. The maintainer's workstation is one
RTX 5090 (compute capability 12.0). To take the sm_86 archive on such a card, download it by name from the releases
page.

### Windows (native)

From 0.4.1 the release carries a Windows archive, `bloomery-0.4.5-windows-x86_64-cuda-sm120a.zip` in this release, on the
[releases page](https://github.com/midagedev/bloomery/releases/tag/v0.4.5) with its `.sha256`. It is a preview: it has
run on one RTX 5090 (Windows 11) and loads on no other kind of card.

The machine needs Windows 10 or 11 on x86-64 with AVX2 and FMA, an NVIDIA card of compute capability 12.0 (the RTX 50
series and the RTX PRO Blackwell cards) and a driver for CUDA 13.1 or newer (an older one is refused at the start). The
archive carries its own Visual C++ runtime DLL, and no CUDA toolkit is needed. The installer, Homebrew and Docker do not
take this archive: unpack the zip.

From 0.4.3 the release also carries `bloomery-0.4.5-windows-x86_64-cuda-sm86.zip`, for a card of compute capability 8.6
or newer (the RTX 30 series on; the driver compiles its PTX for the card on the first start). It has started and answered
a request on one RTX 5090 (Windows 11); no RTX 30 or 40 card has run it yet. `tools/release/build-windows.sh` builds it
with `BLOOMERY_ARCH=sm_86`.

```powershell
Expand-Archive bloomery-0.4.5-windows-x86_64-cuda-sm120a.zip -DestinationPath .
cd bloomery-0.4.5-windows-x86_64-cuda-sm120a
bin\bloomery-serve.exe --recommend --json                    # what this machine can serve
bin\bloomery-serve.exe --model inkling-2-mini --port 8080    # or -m C:\models\model.gguf for a file you have
```

The server prints one JSON event a line (`bound`, `ready`, `stopped`, or `error` with its exit code), and `GET /health`
answers 503 with the load's phase until it is ready. Ctrl-Break or `POST /shutdown` stops it with exit code 0. What
differs from Linux:

- The archive carries the GPU code as PTX. The driver compiles it for the card at the first start and caches it, so the
  first start is the slow one; `CUDA_CACHE_DISABLE=1` makes every start compile again.
- The card runs under the Windows display driver (WDDM). Windows resets a card whose kernel runs past its timeout
  (System event 4101); bloomery's kernels are short, and a reset is a bug to report. Another program's use of the card
  is not refused either: Windows moves part of the server's memory to host memory, and the server slows down with
  no record of it. Give a large model the card alone.
- The caches are under `%USERPROFILE%\.cache\bloomery`. The RDMA expert tier is Linux only, and a TCP tier link runs
  without busy polling.
- No Windows timing sitting has run: no number in this README is a Windows number.

[`docs/windows-build.md`](docs/windows-build.md) has what was run on it, the limits and how to build it.

### Windows (WSL2)

Run the Linux x86-64 release inside WSL2: `wsl --install` from an administrator PowerShell, reboot, then run the
Linux x86-64 commands above in the WSL shell. The binary reaches the GPU through the Windows driver. WSL2 is also the
way to run on a card older than the RTX 50 series under Windows.

### Apple Silicon

The Mac needs macOS 26.2 or newer; the binaries are signed and notarized. The server is `bloomery-serve-metal`.

```sh
# Homebrew
brew install midagedev/tap/bloomery
bloomery-serve-metal -m PATH/Qwen3.6-35B-A3B-Q4_K_M.gguf

# or the same installer as on Linux (bloomery-0.4.5-macos-arm64-metal.tar.gz on the releases page)
curl -fsSL https://raw.githubusercontent.com/midagedev/bloomery/main/tools/release/install.sh | sh
~/.local/bin/bloomery-serve-metal -m PATH/Qwen3.6-35B-A3B-Q4_K_M.gguf
```

Three architectures run, `qwen4exp` (Qwen4-35B-A3B), `qwen35moe` (Qwen3.6-35B-A3B and files with its shapes) and `qwen3moe` (Qwen3-30B-A3B), from
GGUF files, one slot (plus `lfm3` and `inkling2` from MLX folders). Qwen4-35B-A3B takes images with `--mmproj mmproj-BF16.gguf`
(8 to 1,024 tokens an image unless `--image-min-tokens`/`--image-max-tokens` say otherwise, 4,096 at most); a follow-up
request about the same image keeps it in the prefix and runs no encoder. The other families are text only. From 0.3.11 an mlx-community 4-bit folder also opens as downloaded
(`--hf mlx-community/<repo>` or `-m <folder>`; 0.3.10 converted it once with `bloomery-prepare`), and the MLX folders
of LFM3-1.7B, the dense Qwen3.8-27B and Qwen3-Coder-30B-A3B run too. Every file that runs,
the flags and the limits: [`docs/mac.md`](docs/mac.md).

### Desktop app

0.4.1 also has a desktop app for Windows (x64) and Apple Silicon Macs, a separate download on the
[release page](https://github.com/midagedev/bloomery/releases/tag/v0.4.1) and a first release. It carries the engine
(`bloomery-serve.exe` or `bloomery-serve-metal`) and starts it: on the first run it plans every model of the catalog for
the machine, and one button downloads and starts one. A chat window sits over the running engine, with the engine's own
rates under each answer and a pane that shows where the model runs. An assistant works from a request: it browses the
web in a clean browser of its own, shows each step and ends with an answer that names its sources, and on Windows it can
also work other apps' windows (Notepad, Calculator, File Explorer folders, some Settings pages) through their
accessibility controls. Risky steps are asked first: anything that sends something out, a change in Settings, the
wallpaper, a file dialog's commit. The app reaches the engine over loopback only, sends no usage data and has no
updater. On Windows its engine is the archive above, so it needs the same cards and driver
([Windows (native)](#windows-native)); on a Mac it needs what [Apple Silicon](#apple-silicon) lists.

## Use

Start the server with a model, then send it a request from another shell. After the installer, run it as
`~/.local/bin/bloomery-serve` unless `~/.local/bin` is on your `PATH`. Every flag has a default, so a model is all a
start needs.

```sh
bloomery-serve --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M

curl -s http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64}'
```

The server listens on `127.0.0.1:8080` and is ready when `GET /health` answers 200. The first start downloads the
model into `~/.cache/bloomery/hf` and compiles the GPU code for the card once. `-m PATH` serves a file or folder you
already have. OpenAI clients take the base URL `http://localhost:8080/v1`, and Claude Code runs with
`ANTHROPIC_BASE_URL=http://localhost:8080`. In Docker, the arguments after the image name go to `bloomery-serve`.

Leave `--place` and the `BLOOMERY_*` variables unset at first: the load picks the cards and the split onto the CPU, and
its plan line names what it picked. The file's architecture picks the seat (the model family's engine):

| Seat | Serves | One command |
|---|---|---|
| `ds41` | [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | `bloomery-serve --hf midagedev/DeepSeek-V4.1-Flash-1017-GGUF:bq3km` |
| `glm` | [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | `bloomery-serve --hf unsloth/GLM-5.3-Flash-GGUF:UD-Q4_K_XL` |
| `qwen38` | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | `bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` |
| `qwen3` | [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507), [MiniCPM-V 4.7 35B-A3B](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf), [Sage-A1.5](https://huggingface.co/InternScience/Sage-A1.5) (images with `--mmproj`) | `bloomery-serve --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M` |
| `mimo2` | [MiMo-V2.6-Flash](https://huggingface.co/ggml-org/MiMo-V2.6-Flash-MOPD-GGUF) | `bloomery-serve --hf ggml-org/MiMo-V2.6-Flash-MOPD-GGUF:MXFP4` |
| `decide` | [Clef-Flash](https://huggingface.co/Cloudflare/clef-flash) and [lev](https://huggingface.co/ggml-org/lev-GGUF) (decision models) | `bloomery-serve --hf bartowski/Cloudflare_clef-flash-GGUF:Q5_K_M` |

These seats serve a file or a checkpoint folder on disk (`-m PATH`):

| Seat | Serves | The file |
|---|---|---|
| `minimaxm3` | MiniMax-M3.1-Flash | the vendor's NVFP4 safetensors folder as downloaded (MiniMax-M3: unverified) |
| `musespark` | Muse Spark Open 816B-A42B | `Muse-Spark-Open-816B-A42B-UD-IQ2_XXS-00001-of-00006.gguf` |
| `qwen38` | Qwen4-35B-A3B, Qwen3.8-Flash-Next, checkpoint folders | NVFP4 or FP4-Local folder (`RadixArk/Qwen4-35B-A3B-NVFP4`, `nvidia/Qwen3.8-Flash-Next-NVFP4`), no conversion; optional causal DFlash2 draft via `BLOOMERY_DRAFT=dspark BLOOMERY_DSPARK_MODEL=<dflash2.gguf>` |
| `nemotron` | Nemotron 3 Nano 4B, Nemotron 3.5 Bolt 74B-A9B, Nemotron-3.5-Lightning 30B-A3B | the GGUF |
| `solar2` | Solar-Open2-250B, two cards | the GGUF, with `--place bp` |
| `mistrallarge4` | Mistral Large 4 (1T, 52B active) | unsloth's `UD-IQ1_S` or Mix-256G GGUF; `--place a` on one 24 GB card |
| `raon1` | Raon-1-mini-preview | `raon-1-mini-preview-Q4_K_M.gguf`, its DFlash2 draft file beside it |
| `ergo` | [Amazon Ergo](https://huggingface.co/midagedev/Amazon-Ergo-GGUF) (our unofficial GGUF, 336.04 GB in 13 shards) | `Amazon-Ergo-mixed-00001-of-00013.gguf` |

The server has one slot, so a second request waits for the first. `--parallel 4 --slot-ctx 32768` serves four
requests at once with 32,768 positions each; unset, a slot takes 262,144 positions where its plan holds them, and
below that the largest context it holds, in coarse steps (from 0.4.3; through 0.4.2 the unset context grew to the model's
limit). A larger context is asked with `--ctx-size`; the start's `ctx` line names the most the plan can hold. `--parallel auto`
serves the most slots, up to 8, that memory holds at one request's context. On the `minimaxm3`, `mistrallarge4`, `hy4`
and `flint` seats the slots step in turn, so their combined rate is about one slot's ([`docs/serving.md` 9.1](docs/serving.md#91-flags-by-seat)
lists each seat's pass). A request field the server does not know is ignored, as in llama-server, so a misspelled sampling field runs at its default.
[`docs/serving.md`](docs/serving.md) is the serving guide: slots and context, drafts, placement, the settings file,
API keys and every route.

A Korean answer that must stay Korean: `--output-lang ko` keeps Chinese characters, kana, Cyrillic and fullwidth CJK
punctuation out of it as it is written, and a request's `output_lang` sets or turns it off for one call. The flags, the
presets and their limits are in [`docs/serving.md`](docs/serving.md), and the rows under [Status](#status-045).

```sh
bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --output-lang ko
```

An agent or a script starts the server by a model's name: [`docs/agents.md`](docs/agents.md) has the exact commands,
the events to wait on and every exit code.

What each model needs in GPU memory, RAM and disk is in [`docs/models.md`](docs/models.md). In short: Qwen3-30B and
Qwen3.6 run on a 24 GB card (or 12 to 16 GB, split onto the CPU by itself); Qwen3.8 wants 128 GB of RAM, GLM-5.3 and
V4.1 256 GB, and less RAM runs with the overflow paged from NVMe. Qwen4-35B-A3B on a 12 GB card with 32 GB of RAM or
less is the small-machine case below.

A paged run reads faster from two NVMe drives than from one: a byte-identical copy of the shards on a second drive,
named by a `<prefix>.shard-dirs` sidecar beside the first shard ([`docs/serving.md` 5.4](docs/serving.md#54-when-the-host-cannot-hold-the-experts-either)),
lets the NVMe tier's reader pick each expert's drive by id, so a layer's misses land on both drives at once. Measured
on the 0.3.13 tarball's `bloomery-serve`, RTX A6000 + RTX 3090, one cold request of 512 ids then 128 generated, three
rounds each, the host room pinned so the plan pages (`BLOOMERY_HOST_ROOM`), the same set with and without the sidecar
(`docs/cards/mirror-ab-*.card`):

| Model | Room | `--place` | Decode tok/s, one drive → two | Prompt tok/s, one drive → two |
|---|---|---|---|---|
| DeepSeek V4.1-Flash Q3_K_M | 80G | `bp` | 16.9 → 22.4 (+32 %) | 26.1 → 40.5 (+55 %) |
| Mistral Large 4 UD-IQ1_S | 80G | `a` | 3.02 → 4.23 (+40 %) | 13.5 → 21.5 (+59 %) |
| GLM-5.3-Flash UD-Q4_K_XL | 48G | `bp` | 5.51 → 8.22 (+49 %) | 30.3 → 54.0 (+78 %) |
| Kimi K3.1 Pro IQ1_S | 232G | `bp` | 2.94 with two drives (0.3.13's binary, the prompt pass, the default; known limits give the pass on main); 4.99 under `--prefill steps`, in the [0.3.13 notes](https://github.com/midagedev/bloomery/releases/tag/v0.3.13) | 12.5; 3.80 under `--prefill steps` |

One drive reads at ~4.2–4.7 GB/s on these runs and two at ~5.9–7.2 GB/s. The sidecar does nothing when the plan
pages through the file mapping instead of the tier's arena (a room that moves under half the host leg's bytes prints
`arena=0`); the gain is in the paged part of the step, so a plan that pages little reads near 0.

**A 12 GB card and a small RAM (Qwen4-35B-A3B).** Start it with no flags. On an RTX 3060 12 GB machine (WSL2, 27.4 GiB
of RAM) the `UD-IQ4_NL` file's plan puts 3,610 of its 10,240 routed experts on the card at `-ub 512` and 2,250 at the
default `-ub 4096`, and the host holds the rest. 0.4.2 refused that start: the host room read 19.8 GB (19 GiB of
`MemAvailable` with another job up; the later runs, with no other job seen, read 23.3 to 23.5 GiB, still under the floor
[derived]), under the NVMe expert tier's floor of 27.2 GB, and `--plan` ended `no-fit` (exit 80). From 0.4.3 an unset
`--ctx-size` starts at 262,144 where the plan holds it and otherwise steps down, in coarse steps, to the largest context
the host room holds with the residency pool still in it (the `ctx` line reads `rule=fitted`), and a set one that does
not fit is refused with the largest one that does. On a mirror of a 12 GB card and a 20 GB room (an
RTX 5090 under a cgroup `MemoryMax` and `BLOOMERY_CARD_MARGIN`, not a 12 GB card) the build before this change ended
`no-fit` and this one planned `ctx=675840` and reached `listening`. On the 3060 machine the 0.4.3 candidate (before the
262,144 cap) started with no flags at a context of 1,011,712 and 995,328 in two starts, and was the slowest start there:
41.3 / 41.6 tok/s decode and 511 / 526 tok/s prompt (Korean / code, 4K prompts, n=6 requests each), because that context
left no room for the residency pool. The same binary with `--ctx-size 262144` decoded at 53.8 / 53.7 and read the prompt
at 1,236 / 1,188 tok/s, and with `--ctx-size 32768` at 56–57 and 1,500–1,640. That is why the unset context now stops at
262,144; the final 0.4.3 binary's no-flags start was not re-run on that machine. An unset draft
that does not match its target (Qwen3.8's MTP file beside a Qwen4 GGUF) is skipped and the load prints `load draft=off`
with the reason; a named draft that does not match is still refused.

A plan that pages host experts through the file mapping (the room is under the experts' bytes and no arena takes them)
now says so at the start: one `paged experts` record with the paged bytes, the room, the unpaged need and the levers
that close it. From 0.4.3 it also asks the kernel for a step's absent expert ranges in one batch
(`BLOOMERY_HINT_STEP`, on by default on Linux; `0` turns it off). Qwen4-35B-A3B `UD-IQ4_NL`, one RTX 5090 with
`BLOOMERY_CARD_BUDGET=11G BLOOMERY_HOST_ROOM=10G`, `-ub 512`, `BLOOMERY_DRAFT=off`, the host held to a cgroup
`MemoryMax` (the shards dropped from the page cache before each server), a 4,032-id prompt, 128 tokens at temperature 0,
one fresh server a row, no row flagged `[cpu-busy]`, `[other-busy]` or `[cold]`. Decode tok/s, mean of 4 rounds at 12G
and 3 at 16G; the change carries its 95 % interval:

| Cap | Prompt | Hint off | Hint on (default) | Change |
|---|---|---:|---:|---|
| 12G | code | 51.90 | 65.31 | +25.8 % ± 10.0 |
| 12G | Korean | 75.27 | 88.67 | +17.8 % ± 12.8 |
| 16G | code | 113.18 | 120.04 | +6.1 % ± 1.2 |
| 16G | Korean | 125.78 | 127.76 | +1.6 % ± 2.6 (inside the ruler) |

These rows are of the round's build before its review fixes (the hint thread's queue, its counters and its start
conditions changed after them). One 12G code row on the fixed build read 58.13 tok/s (n=1), under the four rounds' range
of 63.05 to 68.91; its cause is not read. The prompt rate did not move (code 592 and 606 tok/s, Korean 595 and 573 at
12G). A plan that pages nothing starts no hint thread, and it read the same: with memory free the 11G placement read
+2.2 % ± 3.9 and the default placement (the whole model on the card) −1.1 % ± 2.1, 3 rounds each.

`BLOOMERY_CKPT_BUDGET` caps the host bytes one sequence's checkpoints may hold (4 GiB unset). At `1G` under the 12G cap
the plan pages 3.24 GB instead of 6.08 GB and opens a context of 266,240 instead of 122,880. Against the hint's default,
decode went from 65.31 to 80.36 tok/s on the code prompt and from 88.67 to 101.37 on the Korean one, and the prompt from
606 to 1,134 and from 573 to 1,102 tok/s; the code row's drive read per prompt fell from 13.7 to 5.4 GB (4 rounds each,
the code arm's sd 12.3 %). It stays off by default: with memory free, one comparison read the prompt about 8 % lower
(cold rows, 2 baseline rounds against 3; counting the baseline's first round it read the same), and the context it opens
is larger than the unset rule gives.

The same file on the RTX 3060 machine, the 0.4.2 archive's `bloomery-serve`, `--ctx-size 32768`, `BLOOMERY_DRAFT=off` on
the first two starts and unset on the third, a chat prompt of about 4K tokens (4,007 Korean, 3,915 code), 300 tokens at
temperature 0, the median of three requests on one server, Korean / code:

| Start | Decode tok/s | Prompt tok/s |
|---|---|---|
| `BLOOMERY_HOST_ROOM=10G -ub 512` (pages 3.02 GB) | 55.22 / 57.41 | 786.8 / 859.2 |
| `-ub 512`, room unset (pages none) | 52.07 / 52.30 | 831.3 / 830.8 |
| no lever (`-ub 4096`) | 54.77 / 54.19 | 1,556.4 / 1,524.7 |

Code decoded as fast as Korean on this machine, so the 22.7 against 60.8 tok/s that an outside report measured on its
own machine did not reproduce here. The larger ubatch holds fewer experts on the card, decoded at about the same rate
(54.2 to 54.8 tok/s against 52.1 to 57.4), and read the prompt nearly twice as fast. The first request of a server reads
experts from the drive: its Korean prompt read 2.7, 5.9 and 4.3 GB in the three starts, at 517, 359 and 669 tok/s.

On that machine the hint helps the first request of a server only: with a 10G room and `-ub 512` it cut that request's
major faults from 57–61 to 31–33 a token (Korean) and its decode was 2.8 % (Korean) and 1.5 % (code) faster (n=2 starts);
later requests moved by less than the 3 % run-to-run spread, because the machine's page cache keeps the paged experts
after the first one. With the same flags the 0.4.3 candidate and 0.4.2 decoded and read the prompt within 2.2 % of each
other. `UD-IQ4_XS` there decoded at 60.9 / 60.6 tok/s (10G room, `-ub 512`), 7.3 % and 4.7 % faster than `UD-IQ4_NL`.

`UD-IQ4_XS` loads. Its 80 trunk `hc_*_up` hyper-connection matrices are Q6_K, which the kernels do not run, and 0.4.2
refused the file by name. The load now requantizes them once to Q8_0 (137,625,600 B to 178,257,920 B, max |err| 2.890e-2
against the f32 dequant, 0.70 s on the host, RTX 5090) and prints a `requantized at load` line. Its routed experts run
on the card (IQ4_XS gate and up, Q4_K down). It was run through `generate_qwen3moe` with `BLOOMERY_DRAFT=off` (24 tokens
of a short prompt read right), not through `bloomery-serve`, and no speed is measured.

## Hardware

What each platform needs is under [Install](#install), and what each model needs in GPU memory, RAM and disk is in
[`docs/models.md`](docs/models.md). These machines have run it:

| What runs | Run here | Run by users |
|---|---|---|
| NVIDIA cards | RTX 5090 (also on native Windows: [`docs/windows-build.md`](docs/windows-build.md); the RTX 3090 and RTX A6000 ran here through 0.3.14: [`docs/numbers.md`](docs/numbers.md)), RTX 3060 (WSL2) | RTX 5090 ([#2](https://github.com/midagedev/bloomery/issues/2)), DGX Spark (GB10: [`docs/dgx-spark.md`](docs/dgx-spark.md)), one model across several Sparks |
| Apple Silicon | M1 Pro, M4 Pro 48 GB | M3 Ultra, M5 Ultra ([#593](https://github.com/midagedev/bloomery/issues/593)) |

Ada cards (sm_89) have no report yet, and AMD GPUs are not supported yet. On an M5 the device picks the neural
accelerators for the prompt's GEMMs. What each part of the machine costs in a decode step:
[`docs/HARDWARE.md`](docs/HARDWARE.md).

## Status (0.4.5)

Four common machines, one table each, tok/s. Every other record (two cards, the RTX 3090 and RTX A6000 that left our
workstation, older releases, other cards and Macs, the reference engines) is in [`docs/numbers.md`](docs/numbers.md),
with its machine and conditions. Each table names the release or commit it was measured on; the rows this table carried
through 0.3.17 (the 0.3.15, 0.3.16 and 0.3.17 binaries) are in the
[0.3.17 README](https://github.com/midagedev/bloomery/blob/v0.3.17/README.md#status-0317).

0.4.5 adds `--output-lang`, a decode-time filter that keeps other scripts out of a Korean answer, and makes **Inkling 2
Small** faster on one RTX 5090.

**`--output-lang`.** A Korean answer from a model sometimes holds a Chinese character, a Cyrillic word or a kana.
`bloomery-serve --output-lang ko` stops that while the answer is written: before each token is chosen, the server lowers
the score of every token that would write a script the answer should not hold (Chinese characters, kana, Cyrillic and
other foreign scripts, fullwidth CJK punctuation). It tracks a character that the tokenizer splits into bytes, so a
split Chinese character does not pass. It changes no weight and needs no fine-tuning. Hangul, ASCII (code, English
terms, Markdown), Greek and math symbols and emoji stay allowed. The default bias is −5.0, a soft push, so a request
that asks for Chinese or Japanese still gets it; `--output-lang-bias hard` bans the tokens. By default the filter reads
the answer and leaves the `<think>` span alone (`--output-lang-scope all` reads both). It is off unless a server flag or
a request's `output_lang` asks for it, and `"output_lang": "off"` turns a server default off for one request. The CUDA
seats and `bloomery-serve-metal` take the flags. [`docs/serving.md`](docs/serving.md) has the request fields, and
[`docs/research/output-lang-filter.md`](docs/research/output-lang-filter.md) the design, the bias sweep and every row
below (commit 6b50c9f56; 4b66a687f lets the Korean set write symbols such as ㎡ and ㈜).

Measured on one DGX Spark (GB10, driver 580.178.04), not under the timing lease: `ctx=8192`, f16 cache, temperature 0.6,
top-p 0.95, top-k 20, seed 42, 320 tokens, thinking off, `cache_prompt` false, the same 10 Korean prompts a model. A
count is the prompts whose answer held a character of another script (Chinese, Cyrillic or kana):

| Model | Draft | Filter off | Default bias (−5.0) | `hard` |
|---|---|---|---|---|
| Qwen4-35B-A3B `UD-Q4_K_XL` | off, lookup | 7 of 10 (45 characters: 39 Chinese, 6 Cyrillic) | 0 of 10 | 0 of 10 |
| Qwen3.8-Flash-Next `UD-Q4_K_XL` | mtp | 1 of 10 (9 Chinese characters) | 0 of 10 | 0 of 10 |
| Inkling 2 Mini `UD-Q4_K_XL` | recall | 0 of 10 | 0 of 10 (the same output as off) | 0 of 10 |

No answer held a U+FFFD replacement character. Two explicit requests for Chinese and Japanese text, at temperature 0 on
Qwen4-35B-A3B, passed under the default bias. The tapes of Qwen4-35B-A3B on three of the prompts:
[filter off](https://tape.midagedev.com/r/2wupf6ib2i8ie693mt7n) (32 foreign characters),
[`--output-lang ko`](https://tape.midagedev.com/r/pt9kq726gz5w4e8rbrqx) (none) and
[the explicit requests](https://tape.midagedev.com/r/tujgi4d59zfuqggbbrgp). Speed, Qwen4-35B-A3B with no draft, three
interleaved rounds of 200 tokens at a prompt depth of about 16 to 40: 58.49 → 58.18 tok/s (−0.53 %) at temperature 0.7
and 60.97 → 58.71 (−3.71 %) at temperature 0. Reading the logits on the host switches off `next_ahead` pipelining, which
is the greedy loss; with the filter off there is no cost. With the lookup draft the same A/B read +0.13 % and +0.80 %,
and with Qwen3.8-Flash-Next's MTP draft +2.46 % and +0.02 %.

**Inkling 2 Small** (`UD-Q2_K_XL`) reads a prompt faster and decodes faster on one RTX 5090, from two changes. Each was
measured in its own sitting against the same binary with that change left out, so the two gains are not multiplied:

- The prompt pass takes the common prompt stream, which V4.1 already used (commit 139ce4ba3). Each 512-row walk moves
  the residency pool toward the host experts the walk uses most before the card runs its share, and
  `BLOOMERY_XSTREAM=off` leaves it out. In the gate's run on the real file (a 2,048-position plan, 1,024 prose ids) the
  card served 0.079 of the router's picks without the stream and 0.553 with it.
- The plan puts card experts at a K/V floor of 8,192 positions, not at the context. At the serving defaults (context
  262,144) it holds 2,300 experts on the card where the plan at the context holds 1,531 (`BLOOMERY_KV_FLOOR=off`). A
  request that runs past the floor takes the K/V room it needs by sending card experts back to the host (commit
  770553977). The experts do not come back until the server restarts, so after a long request the Small serves short
  ones at the slower rate of the plan at the context.

Both sittings: `bloomery-serve` at the serving defaults (`--place` unset, context 262,144), one RTX 5090 at 600 W, the
first D ids of a prose corpus as the prompt, then 128 tokens at temperature 0, one fresh server a row, four rounds under
the timing lease, no row flagged `[cold]`, `[cpu-busy]` or `[other-busy]`. tok/s, with the 95 % interval of the change.
The prompt stream, `BLOOMERY_XSTREAM=off` against unset:

| Row | Off | On | Change |
|---|---|---|---|
| Prompt, 512 ids | 80.13 | 170.29 | +112.53 % ± 1.14 % |
| Prompt, 4,096 ids | 82.84 | 154.17 | +86.11 % ± 0.74 % |
| Decode at depth 512 | 29.75 | 35.76 | +20.19 % ± 0.58 % |
| Decode at depth 4,096 | 26.68 | 32.31 | +21.08 % ± 0.50 % |

The K/V floor, `BLOOMERY_KV_FLOOR=off` against unset, the prompt stream on in both arms:

| Depth | Prompt, off → floor | Change | Decode, off → floor | Change |
|---|---|---|---|---|
| 512 | 172.76 → 185.07 | +7.12 % ± 0.94 % | 36.09 → 38.72 | +7.27 % ± 1.13 % |
| 4,096 | 155.93 → 180.70 | +15.89 % ± 0.18 % | 32.65 → 36.44 | +11.62 % ± 1.97 % |
| 32,768 | 149.60 → 179.18 | +19.77 % ± 0.18 % | 32.45 → 35.99 | +10.93 % ± 1.33 % |

**Inkling 2 Mini**'s prompt rate is back. The 0.4.4 re-release made each prefix checkpoint copy a window of K/V rows (so
a conversation survives a long answer), and the copy ran in front of the logits read: pp512 read 6,494.36 tok/s against
the first 0.4.4's 7,018.26. The copy now runs on its own stream under the first decode step (commit 4f21d17b0). `UD-Q4_K_XL`,
the same conditions as above, four rounds, main c75347b8c against this change: prompt 512 ids 6,464.65 → 7,013.56 tok/s
(+8.49 % ± 0.69 %), prompt 4,096 ids 6,620.75 → 6,665.04 (+0.67 % ± 0.77 %), decode at depth 512 184.62 → 184.81 and at
depth 4,096 178.55 → 179.16.

**The support table.** `bloomery-serve --support [--json]` (and `bloomery-serve-metal --support`) prints, with no model
read, which common features each model family attaches on each backend: the host and NVMe tiers, the prompt stream,
expert residency, checkpoints, drafts, parallel slots, tool calls, images and the rest. [`docs/support.tsv`](docs/support.tsv)
holds the same table, and `tools/support.py check` holds it to the code in 0.2 s. The release script
refuses a release that lost an attach since the last tag, and the release notes list every missing cell.

0.4.4 is the first release that serves **Amazon Ergo**: `bloomery-serve --model ergo -m Amazon-Ergo-mixed-00001-of-00013.gguf`,
one slot, its chat template read from the file, tool calls returned as `tool_calls` (OpenAI) and `tool_use` (Anthropic).
The engine runs its forward pass on the card and the host tier, reads routed expert stacks of IQ1_S,
IQ2_XXS and Q3_K, reads a prompt in batched passes of 512 rows, and pages the experts the host's RAM cannot hold from
NVMe. Our GGUF is unofficial (it is not an Amazon release): [`midagedev/Amazon-Ergo-GGUF`](https://huggingface.co/midagedev/Amazon-Ergo-GGUF),
336.04 GB in 13 shards, written by `bloomery-quantize` from ggml-org's MXFP4 file with an importance matrix the engine
collected on Ergo's own decode steps. On our workstation (one RTX 5090 32 GB, the file on NVMe) `generate_ergo`'s plan
at a context of 2,048 keeps 474 of the 16,128 routed experts on the card, 243.0 GB of experts in host RAM and 60.96 GB
on the NVMe tier. Greedy, 128 tokens, one load a row, through a source build's `generate_ergo` (not through
`bloomery-serve`), at a context of 2,048 for the 512-id rows and 8,192 for the others. The synthetic-id rows generate a
repeated control token, so they time a step, not an answer:

| Prompt | Prompt tok/s | Decode tok/s |
|---|---|---|
| 512 synthetic ids, two loads | 29.9 / 29.4 | 6.66 / 6.30 |
| 4,096 synthetic ids | 32.7 | 7.03 |
| the first 4,096 ids of this README | 26.0 | 7.15 |

A Korean chat prompt of 65 ids decoded at 6.53 tok/s. Through `bloomery-serve` the file has one untimed run: at
`--ctx 32768` the plan kept 317 of the routed experts on the card, the load took 44.3 s, and one English and one Korean
chat were answered. Its limits are the first ones under Known limits.

0.4.4 made **Inkling 2 Small** decode faster on one RTX 5090. Its mixed load (`UD-Q2_K_XL`, 2,228 experts on the card)
runs adaptive expert residency by default: after a 512-id prompt, 128 tokens at temperature 0, `--ctx-size 32768`, one fresh
server a row, six rounds, decode read 21.20 tok/s with `BLOOMERY_RESIDENCY=off` and 26.59 tok/s at the default
(+25.4 % ± 3.6 %), and the prompt rate did not move (83.22 against 82.83 tok/s). The serve seats then pin their engine
thread to the worker pool's dispatcher slot: a second sitting on the same conditions read 26.88 → 30.48 tok/s
(+13.38 % ± 3.58 %) and prompt 81.96 → 84.79 tok/s (+3.45 %). The two readings are separate sittings and are not
multiplied. With residency on, the Small's tokens depend on the request history, as on V4.1 and GLM-5.3; the lever at
`off` gives repeatable tokens. Every seat but the CPU, `decide` and `raon1` ones pins its thread, and
`BLOOMERY_PIN_MAIN=0` leaves it floating.

0.4.3 is a fix release. An outside report of Qwen4-35B-A3B on a 12 GB card with a small RAM drove it: a start with no
flags on a small host fits the context instead of refusing, an unset context stops at 262,144 so it no longer turns the
residency pool and the prompt stream off, a plan that pages host experts says so at the start and hints each step's
absent expert ranges in one batch, and `UD-IQ4_XS` loads (the rows and conditions are under [Use](#use), "A 12 GB card
and a small RAM"). A Qwen4 or Qwen3.8 request resumed from the prompt cache now answers exactly as the same request on a
fresh server (through 0.4.2 a resumed call could run its last positions on another kernel path, and a near tie could
flip the text).

Qwen4-35B-A3B reads images with `--mmproj mmproj-BF16.gguf`, on CUDA (`bloomery-serve`) and on a Mac
(`bloomery-serve-metal`, the first image input on Metal). An image stays in the prompt cache: a follow-up question about
the same image runs no encoder and reads only the new tokens, and another image in its place reuses only the tokens before
it. Inkling 2 reads images on CUDA (checked on the Mini), and the Small carries routed experts on the card. The tables
below keep the rows of the builds they name.

0.4.2 adds **Qwen4-35B-A3B** (`qwen4exp`: CUDA GGUF + NVFP4 with load-time Q8_0 dense weights + causal DFlash2 speculative decoding,
DGX Spark `sm_121a`, plus Apple Silicon Metal) and hoisted multi-column Q8_0 / vectorized BF16 GEMV kernels benefiting all models.
The Qwen4-35B-A3B rows below were measured on the 0.4.2 build on the maintainer's RTX 5090 (driver 615.71.09, CUDA 13.3, `ctx=32768`,
`--autotune on`, all 10,240 experts on card), DGX Spark GB10 (driver 580.178.04, `sm_121a` cubin-packed, `ctx=32768`), and
Apple M4 Pro 48 GB (`bloomery-serve-metal`, `ctx=8192`); the other rows in the one-card table remain the 0.3.18 binary's.

**One RTX 5090 32 GB**, on our workstation (32-core AVX2 host, 256 GB of RAM, the card at its 600 W limit): the 0.3.18
binary (the `sm120a` archive's `bloomery-serve`, in the release's sitting) at the serving defaults (`--place` unset,
every lever unset, speculative drafts on where a model has one, no `--parallel`, no `--ctx-size`: the unset rule picks
the context; under that binary's rule it grew to the model's limit, 1,048,576 positions for Hy4-flash (footnote 3), and
0.4.3's unset context stops at 262,144). Means of two rounds, every row of every model in one sitting. "Where it runs" is what each file's
`--plan` prints on this card.

| Model | Where it runs | Prompt, 512 tokens | Prompt, 4,096 tokens | Decode at depth 512 | Decode at depth 4,096 |
|---|---|---|---|---|---|
| Qwen4-35B-A3B `UD-Q4_K_XL` ⁶ | the whole model on the card | 9,994.11 | 15,428.00 | 267–268 (plain) / 408–528 (DFlash2) | 262.60 (plain) / 480.95 (DFlash2) |
| Qwen4-35B-A3B `NVFP4` folder ⁶ | the whole model on the card | 10,361.54 | 15,628.22 (17,271.17 @ 2k) | 251–252 (plain) / 407–588 (DFlash2) | 247.47 (plain) / 396.18 (DFlash2) |
| DeepSeek-V4.1-Flash `bq3km` with its r8 sidecar ⁵ | card + CPU | 305.23 | 496.79 | 71.53 | 50.30 |
| Qwen3.8-Flash-Next `UD-Q4_K_XL` | card + CPU | 880.95 ¹ | 1,467.93 | 118.70 ² | 123.47 ² |
| Hy4-flash `Q4_K_M` | card + CPU | 438.16 ³ | 462.22 ³ | 48.94 | 41.39 |
| GLM-5.3-Flash `UD-Q4_K_XL` | card + CPU | 184.08 | 205.20 | 29.34 ² | 26.15 ² |
| Nemotron 3.5 Bolt 74B-A9B `24GB` | the whole model on the card | 4,965.82 | 7,114.83 | 195.75 | 194.88 |
| ERNIE 5.5 Flash Preview `F8M4` (our GGUF) | card + CPU | 158.78 | 140.32 | 43.03 | 35.77 |
| Inkling 2 Mini `UD-Q4_K_XL` ⁴ | the whole model on the card | 7,051.53 | 6,700.75 | 187.81 | 180.88 |
| Inkling 2 Mini, the official checkpoint folder ⁴ | the whole model on the card | 4,949.88 | 4,773.73 | 186.46 | 180.81 |

¹ rounds 851.00 and 910.90.

² with the file's MTP draft, which `bloomery-serve` turns on by default (`BLOOMERY_DRAFT=off` serves without it).

³ at the unset context (1,048,576 positions) the plan holds 4,416 of Hy4-flash's 20,992 routed experts on the card and
the prompt pass's reserve, so the prompt runs as a pass. Through 0.3.17 this row read 31.75 and 31.48, on a plan that
held 2,004 experts on the card.

⁴ the default draft is loaded (a DSpark file sits beside the GGUF on this machine; the folder carries its own) and
proposes nothing on the sitting's request: the Inkling 2 seat drafts a request whose prompt leaves the model inside its
think span (a chat request with thinking on), and the sitting sends token ids to `/completion`. Both rows are the
draft-less path with the draft's 1.9 GB on the card. The folder's dense weights are written as Q8_0 at load (the
default; `BLOOMERY_INK2_DENSE=bf16` keeps them as stored).

⁵ with the router's resident bonus at its default (`BLOOMERY_ROUTE_RESIDENT_BONUS` unset is 0.1 on this load; the
server's record reads `route bonus lambda=0.100 why=default`): at a near tie the router picks an expert that is already
on the card. [`docs/research/route-dials.md`](docs/research/route-dials.md) has its perplexity and task scores; `=0`
turns it off. 0.3.17's sitting read 30.61 and 30.48 tok/s of decode on this row.

⁶ measured on the 0.4.2 build (`--ctx-size 32768 --autotune on`, all 40 layers and 10,240 experts on card, RTX 5090 32 GB, driver 615.71.09). At the serving defaults (no flags: the unset rule's `ctx=262144`, autotune off, no draft) the 0.4.3 archive's `bloomery-serve` (e1babd764) reads pp 8,224.32 / 14,572.37 and plain decode 246.10 / 240.85 tok/s at depth 512 / 4,096 (the mean of two rounds, one fresh server a row, same card and driver; the release sitting's first-request checks pass, the replay check included).
Against `llama.cpp 59b7165` on the same card and `UD-Q4_K_XL` GGUF: prefill +40.9 % at 4,096 tokens (15,428 vs 10,949 tok/s; +42.0 % at 2,048 tokens: 15,465 vs 10,889 tok/s; `NVFP4` reaches 17,271 tok/s at 2,048 tokens, +58.6 %),
plain decode +19.7 % (267–268 vs 223.5 tok/s; +22.5 % at depth 4,096: 262.6 vs 214.3 tok/s), and +23.1 % on 20 Korean chat prompts (`d2-prompts-ko.tsv`: 265.4 vs 215.6 tok/s).
With causal DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2` Q8_0, `BLOOMERY_DRAFT=dspark`): `NVFP4` (default load-time Q8_0 dense weights) reaches 588.3 tok/s (`tg128 @ pp~2048`), 445.9 tok/s Korean math CoT, 425.7 tok/s Korean code, and 407.5 tok/s English math CoT; `UD-Q4_K_XL` reaches 528.1 tok/s (`tg128 @ pp~2048`), 443.7 tok/s Korean code, 433.9 tok/s Korean math CoT, and 408.1 tok/s English math CoT.
On **DGX Spark (GB10, 128 GB, `sm_121a`)** at 0.4.2 (`ctx=32768 --autotune on`): `NVFP4` hits 4,006 tok/s prefill (`pp~2048`) / 61.0 tok/s plain decode, and up to **153.9 tok/s** (`tg64 @ pp~2048`, 117.3 tok/s Korean math CoT, 107.5 tok/s English math CoT, 104.0 tok/s Korean code) with causal DFlash2; `UD-Q4_K_XL` hits 3,552 tok/s prefill / 61.6–62.1 tok/s plain / **130.4 tok/s** with causal DFlash2.
On **Apple M4 Pro (48 GB, Metal)** at 0.4.2 (`bloomery-serve-metal`, `ctx=8192`, 24.49 GB allocated): `Qwen4-35B-A3B-UD-Q4_K_XL` hits **50.6 tok/s** decode (`50.0 tok/s` Korean math CoT, `47.5 tok/s` English math CoT, `45.5 tok/s` Korean code) and **405.7 tok/s** prefill (`pp~2048`) with multi-turn KV/PLE prefix reuse.

The DeepSeek-V4.1-Flash, Hy4-flash and ERNIE 5.5 cells were re-run in the same sitting (`sitting.sh --resume --only`,
Hy4-flash twice) after rows of theirs read cold (major faults after another model's load evicted their files from the
page cache).

The DGX Spark and RTX 5090 tables were measured by [@juliankang4](https://github.com/juliankang4) at main
`e7180ea9`, on the same four models with the MTP draft on: NVIDIA's FP4-Local and NVFP4 folders as downloaded (their
own MTP layer), Unsloth's Qwen3.8 `UD-Q4_K_XL` with its shared Q8_0 draft file, and Unsloth's Qwen3.6 `UD-Q4_K_M` with
its in-file MTP layer. Each server ran one slot of 16,896 positions (`--parallel 1 --ctx-size 16896`) with
`BLOOMERY_HOST_ROOM=96G`. A row is one request of a 512 or 4,096-id prompt from a code, an English prose or a Korean
prose corpus, sent as token ids to `/completion` with streaming, `cache_prompt` false, `temperature` 0, `top_k` 1 and
128 tokens. Prefill and decode are the server's timings, and first token is the client's time from sending the request
to the first streamed token. Each value is the median of three rounds; each round started a new server and sent two
warm-up requests first.

**DGX Spark (GB10, 128 GB)**, every model wholly on the GB10. Earlier Spark rows are in
[`docs/numbers.md`](docs/numbers.md#dgx-spark-qwen38-flash-next-on-the-fp4-local-and-nvfp4-folders-0310).

| Model | Prompt | Prefill tok/s, 512 ids | Prefill tok/s, 4,096 ids | Decode tok/s, 512 ids | Decode tok/s, 4,096 ids | First token ms, 512 ids | First token ms, 4,096 ids |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next, FP4-Local folder | Code | 1,317 | 2,840 | 59.1 | 69.6 | 393 | 1,448 |
|  | English prose | 1,651 | 2,894 | 54.8 | 39.4 | 314 | 1,421 |
|  | Korean prose | 1,447 | 2,850 | 49.4 | 49.5 | 359 | 1,443 |
| Qwen3.8-Flash-Next, NVFP4 folder | Code | 1,225 | 2,544 | 45.3 | 54.8 | 423 | 1,615 |
|  | English prose | 1,526 | 2,596 | 38.4 | 29.5 | 340 | 1,583 |
|  | Korean prose | 1,334 | 2,558 | 36.0 | 33.8 | 388 | 1,607 |
| Qwen3.8-Flash-Next `UD-Q4_K_XL` | Code | 824 | 1,708 | 46.4 | 48.8 | 626 | 2,403 |
|  | English prose | 1,086 | 1,747 | 45.1 | 38.6 | 476 | 2,351 |
|  | Korean prose | 929 | 1,718 | 47.3 | 41.6 | 556 | 2,390 |
| Qwen3.6-35B-A3B `UD-Q4_K_M` | Code | 1,860 | 2,848 | 78.0 | 83.8 | 279 | 1,444 |
|  | English prose | 2,189 | 2,828 | 84.4 | 68.0 | 238 | 1,454 |
|  | Korean prose | 2,090 | 2,826 | 81.6 | 75.3 | 249 | 1,454 |

**RTX 5090 32 GB**, on native Linux. The Qwen3.8 models do not fit the card: it holds part of the routed experts and
reads the rest from host RAM ("card + host RAM"). Qwen3.6 runs wholly on the card. Earlier RTX 5090 rows are in
[`docs/numbers.md`](docs/numbers.md#rtx-5090-qwen36-35b-a3b-with-its-mtp-draft-by-juliankang4).

| Model | Prompt | Prefill tok/s, 512 ids | Prefill tok/s, 4,096 ids | Decode tok/s, 512 ids | Decode tok/s, 4,096 ids | First token ms, 512 ids | First token ms, 4,096 ids |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next, FP4-Local folder, card + host RAM | Code | 558 | 1,382 | 73.7 | 82.9 | 920 | 2,966 |
|  | English prose | 659 | 1,522 | 53.7 | 52.3 | 780 | 2,694 |
|  | Korean prose | 528 | 1,602 | 49.1 | 55.7 | 973 | 2,560 |
| Qwen3.8-Flash-Next, NVFP4 folder, card + host RAM | Code | 554 | 1,187 | 59.5 | 63.9 | 927 | 3,454 |
|  | English prose | 644 | 1,378 | 48.1 | 46.7 | 798 | 2,975 |
|  | Korean prose | 523 | 1,476 | 46.0 | 46.4 | 981 | 2,779 |
| Qwen3.8-Flash-Next `UD-Q4_K_XL`, card + host RAM | Code | 517 | 1,124 | 67.6 | 64.8 | 992 | 3,647 |
|  | English prose | 616 | 1,284 | 49.1 | 44.9 | 833 | 3,193 |
|  | Korean prose | 509 | 1,385 | 52.0 | 50.6 | 1,008 | 2,961 |
| Qwen3.6-35B-A3B `UD-Q4_K_M` | Code | 7,922 | 11,223 | 273.8 | 294.3 | 67 | 368 |
|  | English prose | 8,326 | 11,238 | 296.0 | 244.5 | 64 | 367 |
|  | Korean prose | 8,182 | 11,245 | 274.9 | 275.0 | 65 | 367 |

**M5 Ultra**, measured by [@avlp12](https://github.com/avlp12) at 0.3.9's Metal code
([#593](https://github.com/midagedev/bloomery/issues/593); conditions in [`docs/mac.md`](docs/mac.md#numbers)).

| Model | Prompt, 4,096 ids | Decode after 512 ids |
|---|---|---|
| Qwen3.6-35B-A3B | 5,972 | 211–212 |

The release notes hold the commits, the release check on the tagged binary, every off cell and the contributors' work.

## Why it is fast

Each point has a same-engine measurement in [`docs/performance.md`](docs/performance.md#why-it-is-fast) or a
release's check:

- **Experts move to where they are used.** The engine counts its own routing and seats the experts decode calls most
  on the card: V4.1 decode 29.48 → 43.86 tok/s, MiniMax-M3.1-Flash 16.52 → 21.97 at depth 512 (0.3.9).
- **The card and the CPU work on a prompt at once** (V4.1): two batches in flight, 1.20× at P = 4096.
- **A prompt's CPU experts move to the card** (Qwen3.8): each layer seats the experts the prompt uses most, and they
  stay for the answer; P = 4096 from 733 to 1,258 tok/s on the A6000.
- **Prompts as tensor-core GEMMs**: Qwen's int8 path took P = 4096 from 357 to 2,615 tok/s; MiniMax-M3.1-Flash's card
  experts run [@juliankang4](https://github.com/juliankang4)'s NVFP4 kernels.
- **CPU experts at memory speed**: AVX2 kernels on the stored quantization (Q4_K switches to AVX-512 VNNI on a CPU that
  has it), grouped dispatch on a pinned pool; the host's NVFP4 products run a column tile, MiniMax-M3.1-Flash's
  512-token prompt 88.35 → 124.19 tok/s (0.3.9).
- **One CUDA graph a decode step**, with the CPU experts inside it, and speculative decoding (MTP, DSpark).

Output is checked layer by layer against ik_llama.cpp (V4.1: PPL 2.2401 against 2.2378, same top token 97.46 %), and
every gate is shown to fail on its defect before the fix lands ([how](docs/performance.md#how-it-is-verified)).

## Known limits (0.4.5)

Which common features each model family attaches on each backend, and which it does not yet, is printed by
`bloomery-serve --support` (`bloomery-serve-metal --support` on a Mac) from the source, with no model read
([`docs/support.tsv`](docs/support.tsv)); the flag is in 0.4.5 and later. The release notes list every cell that is
missing.

- `--output-lang` removes characters of other scripts, not poor Korean: it does not rewrite translationese or weak word
  choice already written in Hangul, and it cannot tell apart languages that share the Latin alphabet. Under `ko`, accented
  Latin letters (`é`, `ü`) are penalized too; `"output_lang": "ko,en"` keeps them. Under `hard`, a Chinese or Japanese
  string inside code (an i18n test) is blocked. Under the default bias, a request for Hanja in parentheses usually passes,
  but a character can be dropped or mixed; `"ko,hanja"` allows Hanja and still blocks kana, Cyrillic and Chinese
  punctuation. `--output-lang-scope all` made one reasoning trace 62 % longer (3,193 to 5,171 characters, bias −6.0, one prompt),
  which is why the answer-only scope is the default.
- The `--output-lang` rows are one machine's (a DGX Spark, not under the lease): three models, 10 prompts each, one seed,
  and speed from three rounds of 200 tokens. The Metal server takes the flags, and no run of the filter on a Mac, on
  Windows or on an RTX 5090 is recorded.
- Inkling 2 Small's prompt pass still serves part of its expert picks on the host: the card served 0.553 of the router's
  picks in the gate's run, and a 4,096-id prompt reads at 154.17 tok/s. A prompt past the K/V floor of 8,192 positions
  takes card experts back to the host for its K/V room (about 1 GiB at 32,768 ids), and no row is deeper than 32,768
  positions.

- **Amazon Ergo's GGUF is ours, not Amazon's.** It is an unofficial quantization, and it has run on bloomery only.
- **Amazon Ergo drifts more in Korean than in English and code.** Against ggml-org's MXFP4 file, the same tensor recipe
  reads KL 0.85 on one Korean prompt against 0.30 (English) and 0.10 (code), teacher-forced on the original's answer to
  each prompt. That is three prompts, not a benchmark; most of the Korean drift comes from the IQ1_S layers (31 to 63).
  A smaller recipe (269.6 GB, IQ2_XXS in place of the Q3_K band) was tried and rejected: it echoed its system prompt
  instead of answering.
- **Amazon Ergo is slow, and 336 GB needs NVMe paging.** It decodes at about 7 tok/s on one RTX 5090 with 251 GiB of
  RAM, reading about 9.5 GB of experts from RAM a token [derived]. The host's RAM holds 243.0 to 245.4 GB of the
  experts and about 61 GB are paged through the file mapping with no arena (the two plans in Status), so a step reads
  from the drive when the page cache has dropped part of the tail. The speed rows are `generate_ergo`'s on one machine;
  no speed through `bloomery-serve` is measured, and a smaller host, a second card and a Mac have no run recorded.
- **The `ergo` seat serves one sequence.** `--parallel` above 1 is refused by name. It keeps no prompt cache: a
  snapshot and a resume are refused, and a request reuses what the slot holds only within the attention window's reach
  (513 positions [derived]), so a longer cut feeds the whole prompt again.
- Qwen4-35B-A3B image input: an image stays in the prompt cache only while the checkpoint at its end is kept. A slot
  keeps one checkpoint per 4,096 positions plus one, oldest first, so after a few turns, or at a small `--ctx-size`
  (4,096 keeps two), the next question about the same image encodes it again. The cache matches an image by its file
  bytes: the same picture sent re-encoded is a new image. On a Mac the server has one slot and reads no video or audio.
  Image requests beside a draft were not run (Qwen4 serves with no draft by default).
- The resumed-call fix covers the Qwen4/Qwen3.8 seat. The Qwen3.5/3.6 seat (`qwen35moe` on CUDA) and the Metal prompt
  path still choose a kernel path by the call's length, so a request resumed from the cache can differ from a fresh one
  at a near tie (by reading the code; not measured there).
- Native Windows is a preview. The zip loads on compute capability 12.0 cards only (older cards run the Linux archive in
  WSL2). Its recorded runs are on one RTX 5090 with Inkling 2 Mini and Qwen3.8-Flash-Next
  ([`docs/windows-build.md`](docs/windows-build.md)); this repository records no run of another model there. A look
  at prefill on one RTX 5090 read slower under Windows than on Linux, and the cause is not found.
  Another program's use of the card slows a running server without a refusal (WDDM). The RDMA expert tier is Linux only.
- The desktop app is a first release. A Mac has the web assistant and chat only; working other apps' windows is
  Windows only, and its runs are on one Windows 11 machine at a 1024x768 desktop with Inkling 2 Mini. Windows does not
  let a background app bring itself forward, so while a question waits behind another window the app flashes its
  taskbar button instead. A web lookup that needs many page scrolls can run out of turns: the package-lookup example
  completed in 0 of 10 runs on that machine. The rule that asks before a delete in File Explorer reads the control's
  id and was not checked against a recorded Explorer window. The Windows installer is not signed (Windows shows its
  unknown-publisher warning), and a Microsoft Store build is not up yet.
- Qwen4-35B-A3B on a small machine: a plan that pages host experts through the file mapping reads the drive on every
  prompt and many steps. Under the 12G cap of the table under [Use](#use), decode is 65 (code) and 89 (Korean) tok/s
  with the hint and the prompt 606 and 573 tok/s, against 120 and 128 tok/s and 1,379 and 1,431 tok/s at 16G. The
  first request of a server reads more from the drive than the later ones. A start's fitted context is read from the
  free memory at that start, so it can differ from the last start's.
- The step hint (`BLOOMERY_HINT_STEP`) is measured with Qwen4-35B-A3B on Linux only. Its thread does not keep up with
  every layer: in one 12G code row (n=1) it read 4.75 ms busy a token and dropped 29.1 % of its jobs, and a dropped
  layer faults on the step thread as before. Off Linux it is off unless the lever asks. Windows paging is not run: the
  load says what a Windows host pages (with no arena the working set stays above the room; with an arena and direct
  reads the experts it does not hold are re-read from the drive), and `BLOOMERY_NVTIER_READ=buffered` and a hard
  working-set limit are untried there. A model file the kernel's `mincore` cannot see (owned by another user and not
  writable by the server, as on a read-only container volume) starts no hint, and the start says so by name. A node-tier
  host starts no hint thread.
- A Windows start was refused once by `host::union_costs` (`column -3.595`). 0.4.3 times its four shapes in interleaved
  rounds and re-measures once before a refusal. The cause on that machine is not reproduced, and the cold-start check on
  Windows (10 starts, a new cost store each) did not run. A cost store an earlier build wrote keeps its stored fit: the
  key carries no schedule version.
- The MTP file made for llama.cpp from Qwen4-35B-A3B (Unsloth's `mtp-Qwen4-35B-A3B-Q8_0.gguf`: its own `token_embd` and
  `output`, a selecting layer) is not a draft `bloomery-serve` reads. An unset draft is skipped with a `load draft=off`
  line, and a named one is refused. (By reading the code of 0.4.2's `place.rs` and `mtp.rs`.)
- Inkling 2 on CUDA restarts from a shared conversation prefix at the chat template's user mark only while the shipped
  DSpark draft is not attached; with it attached, the one request pair measured read the whole prompt again each time.
  On a Mac the seat has no draft and restarts from the mark.
- A request with tools to Inkling 2 can ask thinking off but cannot bound it: a turn can reason up to the token limit.
- Inkling 2 image input is checked on the Mini (`UD-Q4_K_XL` with `mmproj-BF16`, one RTX 5090) and reads images in user
  messages only: an image in a tool result (an Anthropic `tool_result` block) ends in HTTP 400. Under `--mmproj` the
  unset draft word drafts text requests with `recall` and serves image requests plain, an explicit draft word beside an
  image is refused by name, and `BLOOMERY_RECALL_WIDE` is refused. A Mac reads no Inkling 2 image. (The 400 and the
  refusal of `BLOOMERY_RECALL_WIDE` are by reading the code.)
- A tool call the server cannot read (bad arguments, a block with no close) ends in HTTP 500 and the client loses the
  generation; the one case returned as content instead is an Inkling 2 block that names no function
  ([`serving.md` 11.3](docs/serving.md#113-tool-calls-and-reasoning)).
- Inkling 2 Mini's draft serves greedy requests only (temperature 0, no `logit_bias`, no `ignore_eos`, no
  `logprobs`). A sampled request takes the draft-less path, about 3 % slower than `BLOOMERY_DRAFT=off` on one RTX 5090
  while the draft is loaded. The draft is CUDA only; on a Mac the model serves without one.
- Hy4-flash's prompt runs as a pass only where the plan holds the pass's reserve (it does on one RTX 5090 at the unset
  context); a plan that does not walks the prompt one id a step.
- Hy4-flash turns thinking off on `reasoning_effort: "none"`; `chat_template_kwargs: {"enable_thinking": false}` is not
  read for it (its template has no such switch).
- DeepSeek V4.1 on two cards (`--place bp`) is not faster than one card (`--place a`). Unset `--place` picks `a`.
- The `nemotron`, `raon1`, `solar2`, `musespark`, `ergo`, `ernie55`, `kimik3` and `inkling2` seats and the host seat
  (`--model host`) serve one slot: `--parallel` above 1 or `auto` is refused by name (`--parallel 2: the ergo body holds
  one sequence and no resident slots; the seat serves --parallel 1`), and `bloomery-serve-metal` refuses `--parallel`
  too. The `ergo`, `nemotron`, `raon1`, `solar2`, `hy4`, `flint`, `ernie55`, `kimik3` and `inkling2` seats and the host
  seat keep no saved prompt states.
- `--place bp` is refused by name on the `nemotron` seat, Qwen3.6 and Qwen3-30B; they run one card plus the host tier.
- Nemotron-3.5-Lightning `UD-Q4_K_XL` is a placed load: its whole-card expert body is IQ2_XXS, and the other expert
  types stay on the host.
- Muse Spark Open always thinks: a turn's first tokens are its reasoning, so a short `max_tokens` can end with empty
  `content`.
- MiniMax-M3 (not M3.1) was not checked for 0.3.13 or 0.3.14; each family's newest model was.
- Flint's greedy text has no CPU or llama.cpp referee yet; the card path's gates and the serving checks hold it.
- DeepSeek V4.1 runs routed experts on a card only as Q3_K gate·up with a Q4_K down; other expert types (ISTA-DASLab's
  IQ1_M, IQ2_XXS and IQ2_XS) run on the host tier.
- DeepSeek V4.1 on one 24 GB card from a file with an r8 sidecar beside it, where the plan pages routed experts to the
  NVMe tier: `bloomery-serve` reads the source file instead (the tier does not fill from the sidecar yet; it says so at
  the start, same bits); the other front ends and a set `BLOOMERY_R8=on` are refused at the load by name
  (`BLOOMERY_R8=off` reads the source file).
- GLM-5.3 holds at most 262,144 positions a slot; a `--ctx-size` whose slot share is larger is refused at the start.
- Kimi K3.1 Pro (our `IQ1_S` set, a Q4_K trunk) loads at `--place bp` only (two cards, the host and the NVMe expert
  tier). Past the lightning indexer's top-k (2,048 positions) the latent layers attend the rows the indexer picks,
  so `--ctx-size` is not held to the top-k. The seat runs a prompt as placed passes; the pass holds its buffers on the stage
  card and fills the NVMe arena with each pass's experts, so a step decodes a little slower than under
  `--prefill steps` (4.46 against 4.99 tok/s, the prompt 10.2 against 3.80, at 512 ids and 512 generated, one cold
  request each, after 0.3.13): steps is the faster pick when the reply is longer than about 7 times the prompt
  [derived from those rates]. The seat serves the model's think span as plain text. The set's chat template is unsloth's
  Kimi-K3 template (the checkpoint ships none), and its importance matrix came from `llama-imatrix`; the quantization
  itself was written by `bloomery-quantize`. Kimi K3 (unsloth's `UD-IQ1_S`, 594 GB) does not load at this tag: its
  dense trunk is 51.4 GB, past one 48 GB card.
- K-EXAONE-2.0-750B-A37B runs on the `flint` seat from our `IQ2_XXS` set on one 48 GB card and a 256 GB host; a 24 GB
  card and two cards were not tried. Its next-token (MTP) layer drafts one token a step under `BLOOMERY_DRAFT=mtp`
  (one slot; off by default this release). With thinking off and
  a one-letter answer it leans to the last option on multiple-choice questions it is unsure of; llama.cpp on the same
  file leans the same way.
- The expert tier on another machine (`BLOOMERY_TIER_NODES`, `tier_server`) was run on this release with DeepSeek
  V4.1-Flash only ([its rows](docs/numbers.md#one-rtx-5090-with-a-dgx-spark-as-the-expert-tier-0318)): over
  `BLOOMERY_TIER_LINK=rdma` it is 6 to 8 % faster on the prompt and about even on decode against one card, and over
  `tcp` its decode is slower than one card alone. GLM-5.3's first prompt with a node tier is refused by name, the
  Qwen3.8 seat does not start with one on a machine of one card, and Kimi K3 / K3.1's prompt pass has GLM's defect by
  the code (not run); the other families were not run with a node. Set `BLOOMERY_CARD_BUDGET` beside the node: unset,
  the plan asks the node for all its memory, and the node can refuse the load. The RAM arena (`BLOOMERY_NVME_ARENA`)
  refuses a plan with a rank file (`BLOOMERY_EXPERT_RANK`) by name.

Every limit, by seat: [`docs/serving.md`](docs/serving.md#12-limits).

## Contributing

Issues and pull requests are welcome, in Korean or English: [`CONTRIBUTING.md`](CONTRIBUTING.md)
([한국어](CONTRIBUTING.ko.md)). Tracks we hope for: a new model architecture
([`docs/contrib/new-model.md`](docs/contrib/new-model.md)), the NVIDIA DGX Spark
([`docs/contrib/dgx-spark.md`](docs/contrib/dgx-spark.md)), Apple Silicon ([`docs/contrib/mac.md`](docs/contrib/mac.md)),
and hardware we do not have. Starter work carries the
[good first issue](https://github.com/midagedev/bloomery/labels/good%20first%20issue) label; questions go to
[Discussions](https://github.com/midagedev/bloomery/discussions). Review looks first at code shape: one owner for
shared logic, no second copy, no silent failure. AI-assisted pull requests are welcome.

Thanks to [@juliankang4](https://github.com/juliankang4) (DGX Spark, NVFP4 and FP4-Local, several requests at once, the
start screen), [@Burntgogi](https://github.com/Burntgogi) (the common owners every model shares, Flint) and
[@avlp12](https://github.com/avlp12) (M3 Ultra and M5 Ultra measurements), and to everyone who filed an issue.

## Docs

| Page | What it covers |
|---|---|
| [`docs/evaluating.md`](docs/evaluating.md) | A checklist to run it and compare it fairly; hardware reports |
| [`docs/serving.md`](docs/serving.md) | The serving guide: start, slots and context, drafts, placement, settings, API keys, every route, limits |
| [`docs/agents.md`](docs/agents.md) | Starting the server from an agent or a script: the picks, the events, the exit codes |
| [`docs/claude-code.md`](docs/claude-code.md) | Claude Code on a local model, on an NVIDIA card or a Mac, with measured first-turn times |
| [`docs/pi.md`](docs/pi.md) | pi on a local model: the smallest first request of the surveyed agents, on an NVIDIA card or a Mac |
| [`docs/dsh.md`](docs/dsh.md) | DeepSeek Harness (dsh) on DeepSeek-V4.1-Flash: the server, the profile patch, what to expect |
| [`docs/quantize.md`](docs/quantize.md) | `bloomery-quantize`: the final quantized set in one pass (IQ1_S and IQ2_XXS experts on the card, the trunk by the host's K-quant rules), how its bytes are proved, the resource timeline |
| [`docs/models.md`](docs/models.md) | Recommended files and what each model needs |
| [`docs/support.md`](docs/support.md) | What each model supports: tiers, drafts, cache, slots, images |
| [`docs/numbers.md`](docs/numbers.md) | Every measured table beyond the Status tables: two cards, older releases, other cards and Macs |
| [`docs/performance.md`](docs/performance.md) | Number conditions, why it is fast, verification, recorded sessions |
| [`docs/dgx-spark.md`](docs/dgx-spark.md) | DGX Spark (GB10): install, Qwen3.8's checkpoint folders, slots, context and memory, speed |
| [`docs/mac.md`](docs/mac.md) | Apple Silicon: build, open an MLX folder, serve, limits |
| [`docs/BUILD.md`](docs/BUILD.md), [`docs/windows-build.md`](docs/windows-build.md), [`docs/cuda-oxide.md`](docs/cuda-oxide.md) | Building from source, on native Windows too; what ran on Windows and its limits; the kernels in Rust |
| [`docs/upstream/`](docs/upstream/) | The toolchain-defect ledger; our upstream pull-request drafts are in [rig-log](https://github.com/midagedev/rig-log/tree/main/docs/bloomery/upstream) |
| [`docs/README.md`](docs/README.md) | Every other page and the design records |

Measurements and command lines: [rig-log](https://github.com/midagedev/rig-log) (Korean). Working contract:
[`AGENTS.md`](AGENTS.md).

## References and credits

[ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) and ggml are the numerical reference: the kernels were written
by reading ggml's k-quant code and ik_llama.cpp's `iqk_mul_mat`, and accuracy is defined against their output.
[exllamav3](https://github.com/turboderp-org/exllamav3) and [mistral.rs](https://github.com/EricLBuehler/mistral.rs)
are design references, cited where used. All four are MIT. The GPU kernels compile with
[cuda-oxide](https://github.com/NVIDIA/cuda-rust) (Apache-2.0).

AI assistants helped write the code and the documentation. Every number here was measured by the runners in
`tools/ref/`, or by a contributor on their own machine with its evidence.

## License

MIT, see [`LICENSE`](LICENSE). `crates/oxide-ice-unroll` carries NVIDIA's Apache-2.0 headers. Third-party notices are
in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
