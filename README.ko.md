<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <img src="docs/assets/banner.svg" width="680" alt="bloomery">
  </picture>
</p>

<p align="center">
  <b>워크스테이션 한 대 또는 맥에서 프론티어 LLM을 가장 빠르게 — VRAM을 넘는 모델까지 바로 서빙.</b><br>
  HTTP 서버부터 CUDA·Metal 커널까지 100% Rust로 작성된 <code>llama-server</code> 드롭인 대체 엔진 (OpenAI &amp; Anthropic API).
</p>

<p align="center">
  <a href="README.md">English</a> · <b>한국어</b>
  &nbsp;|&nbsp;
  <a href="#빠른-시작">빠른 시작</a> ·
  <a href="#현황-및-벤치마크-0417">벤치마크</a> ·
  <a href="#지원-모델">지원 모델</a> ·
  <a href="#설치">설치</a> ·
  <a href="#문서">문서</a> ·
  <a href="https://github.com/midagedev/bloomery/releases/tag/v0.4.18">v0.4.18</a>
</p>

---

## 빠른 시작

CUDA 툴킷도 Rust 툴체인도 필요 없습니다. 배치 플래그를 비워 두면 현재 머신의 VRAM·RAM·NVMe에 맞춰 최적 분할과 컨텍스트를 자동으로 잡습니다.

**NVIDIA GPU (Linux x86-64 / WSL2 / DGX Spark):**

```sh
curl -fsSL https://raw.githubusercontent.com/midagedev/bloomery/main/tools/release/install.sh | sh

# 단일 GPU 초고속 서빙 (Qwen4-35B-A3B)
~/.local/bin/bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL

# VRAM을 넘는 프론티어 MoE를 GPU 1장 + RAM으로 서빙 (DeepSeek-V4.1-Flash, 네이티브 262K ctx)
~/.local/bin/bloomery-serve --hf midagedev/DeepSeek-V4.1-Flash-1214-GGUF:PyramidB --ctx 262144
```

**Apple Silicon Mac (Metal):**

```sh
brew install midagedev/tap/bloomery
bloomery-serve-metal --hf mlx-community/Qwen3.6-35B-A3B-4bit
```

**Claude Code, 코딩 에이전트, OpenAI 클라이언트에 바로 연결:**

```sh
# Claude Code (Anthropic Messages API)
ANTHROPIC_BASE_URL=http://localhost:8080 claude

# OpenAI 호환 Chat Completions API
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"안녕하세요"}],"max_tokens":64}'

# 내 머신에서 돌아가는 모델과 예상 속도 순위 조회
bloomery-serve --recommend --json
```

---

## 왜 bloomery인가?

- **VRAM과 RAM보다 큰 모델도 한 대로 돌립니다.** expert를 GPU, 시스템 RAM, NVMe에 알아서 나눠 두고, 자주 쓰이는 것은 대화하는 동안 GPU로 옮깁니다.
- **기준 엔진보다 빠릅니다.** RTX 5090에서 Muse Glimmer 1.5는 Meta의 `muse-inference`보다 9 %, Nemotron Cascade 3는 `llama.cpp`보다 14 % 빠릅니다.
- **받은 파일을 변환 없이 엽니다.** GGUF 파일, NVIDIA NVFP4 / MXFP4 폴더, Apple MLX 4-bit 폴더를 그대로 엽니다. 옆에 있는 이미지 프로젝터와 드래프트도 알아서 찾습니다.
- **코딩 에이전트에 맞췄습니다.** OpenAI와 Anthropic API, 대화가 이어져도 남는 프롬프트 캐시, 압축한 K/V 캐시(`-ctk`, `-ctv`)를 씁니다. Qwen4-35B-A3B의 1M 토큰 K/V가 21 GB에서 4 GB로 줄어듭니다.
- **깔끔한 한국어.** `--output-lang ko`를 켜면 한자, 가나, 키릴 문자가 답에 섞이지 않습니다.
- **조용히 틀리지 않습니다.** 커널까지 Rust로 썼고(CUDA, Metal), 처리하지 못하는 입력은 이유를 밝히고 거절합니다.

---

## 현황 및 벤치마크 (0.4.18)

**[v0.4.18](https://github.com/midagedev/bloomery/releases/tag/v0.4.18) 주요 변경** (따로 적지 않으면 RTX 5090 한 장, 600 W와 시스템 메모리 기준):
- **보안 수정이 들어 있습니다.** 다른 사람이나 다른 프로그램이 서버에 접속할 수 있다면 업데이트해 주세요. 요청 하나로 서버를 끝내거나 멈춰 세울 수 있었습니다. 목록은 [릴리스 노트](https://github.com/midagedev/bloomery/releases/tag/v0.4.18)에 있습니다.
- **Hy4.1이 긴 프롬프트를 약 두 배 빠르게 읽습니다.** 4,096토큰은 1,236 tok/s(0.4.17은 634), 16,384토큰은 2,467 tok/s입니다.
- **Hy4.1과 GLM-5.4가 대화를 기억합니다.** 다른 대화를 하다가 돌아오면 새로 더한 부분만 읽습니다. GLM-5.4는 12,800토큰 대화에 48초 걸리던 답이 2.7초에 나옵니다. 두 모델 모두 대화를 파일로도 저장합니다.
- **Qwen4가 아주 긴 프롬프트를 3.7배 빠르게 읽습니다.** 245,000토큰을 8,437 tok/s로 읽습니다(전에는 2,259).
- **다시 켜는 시간이 줄었습니다.** 메모리에 여유가 있는 컴퓨터에서 Hy4.1은 58초에서 10초로, Qwen4는 13초에서 8초로 줄었습니다.
- **긴 프롬프트가 다른 대화를 덜 멈춰 세웁니다.** `--parallel 2` 이상에서 32,768토큰 프롬프트를 읽는 동안 다른 대화가 가장 오래 멈춘 시간이 DeepSeek-V4.1은 9.6초에서 5.6초로, Ling 3.3은 25.1초에서 12.7초로 줄었습니다.

모든 수치와 측정 조건: [릴리스 노트](https://github.com/midagedev/bloomery/releases/tag/v0.4.18) · [`docs/numbers.md`](docs/numbers.md).

---

## 지원 모델

모델 다운로드 없이 `bloomery-serve --support`(macOS는 `bloomery-serve-metal --support`)로 현재 바이너리의 기능 매트릭스를 바로 조회할 수 있습니다. 모델별 메모리·디스크 표: [`docs/models.md`](docs/models.md) · 기능 매트릭스: [`docs/support.md`](docs/support.md).

| 구분 | 지원 모델 계열 | 지원 포맷 |
|---|---|---|
| **30B–95B 주력 모델** | **Muse Glimmer 1.5 30B**, **Nemotron Cascade 3 30B-A3B**, **Qwen4-35B-A3B**, **Qwen3.6 / Qwen3 30B-A3B**, **Mistral 5 Nano 95B**, **Nemotron 3.5 Bolt 74B**, **Inkling 2 Mini** | GGUF, NVFP4, MXFP4, MLX 4-bit *(Mac)* |
| **100B–816B 프론티어 MoE** | **DeepSeek-V4.1-Flash**, **Hy4.1-flash / Hy4-flash**, **NemoChonk-Flash 422B**, **Qwen3.8-Flash-Next**, **GLM-5.4**, **Ling 3.3 Flash**, **GLM-5.3-Flash**, **MiMo-V2.6-Flash**, **MiniMax-M3.1-Flash**, **Inkling 2 Small**, **Muse Spark Open 816B**, **Mistral Large 4**, **Solar-Open2 250B**, **Amazon Ergo** | GGUF, NVFP4, FP4-Local |
| **비전 & 멀티모달** | **Qwen4 / Qwen3.8**, **Mistral 5 Nano**, **MiniCPM-V 4.7**, **Sage-A1.5**, **Inkling 2 Mini** | `mmproj` 자동 탐지 또는 `--mmproj` |
| **의사결정 & 표준 GGUF** | **Nemotron 3.5 Decision 8B**, **Clef-Flash**, **lev**, 표준 GGUF 방언 *(Mistral, Mixtral, Yi, OLMo, SmolLM, StarCoder2 등)* | GGUF, NVFP4 *(커널 능력 매칭 로더)* |

**자주 쓰는 명령어:**

```sh
# 동시 요청 멀티 슬롯 서빙 (여유 메모리에 맞춰 최대 8슬롯 자동 설정)
bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --parallel auto

# 초장문·멀티 슬롯용 Hadamard KV 양자화 (-ctk/-ctv: f16, q8_0, hq4_1, hq4, hq3)
bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --parallel 4 --slot-ctx 262144 -ctk q8_0 -ctv hq4
bloomery-serve --hf unsloth/GLM-5.3-Flash-GGUF:UD-Q4_K_XL --ctx 131072 -ctk hq4

# 한국어 답변 외래 문자(한자·가나·키릴) 혼입 차단 (요청별 output_lang 덮어쓰기 가능)
bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --output-lang ko

# 로컬 NVFP4 / MXFP4 / MLX 폴더 변환 없이 바로 서빙
bloomery-serve --model glimmer -m /models/Muse-Glimmer-1.5-30B-NVFP4

# GPU 전문가 양자화 도구 (IQ1_S / IQ2_XXS, llama-quantize 호환)
bloomery-quantize --help   # docs/quantize.md 참고
```

---

## 설치

미리 빌드된 아카이브는 [릴리즈 페이지](https://github.com/midagedev/bloomery/releases)([v0.4.18](https://github.com/midagedev/bloomery/releases/tag/v0.4.18))에 있습니다. 소스 빌드: [`docs/BUILD.md`](docs/BUILD.md) (Linux/Windows) · [`docs/mac.md`](docs/mac.md#build-from-source) (macOS).

| 플랫폼 | 요구 사양 | 권장 설치 | 가이드 |
|---|---|---|---|
| **Linux x86-64 / WSL2** | AVX2 CPU, glibc ≥ 2.34, NVIDIA cc ≥ 8.6, 드라이버 R580+ (CUDA 13) | `install.sh` *(RTX 50은 `sm120a`, RTX 30/40은 `sm86` 자동 선택)* | [`docs/serving.md`](docs/serving.md) |
| **DGX Spark (GB10)** | DGX OS 7 (Ubuntu 24.04), 드라이버 R580+ (CUDA 13) | `install.sh` 또는 Docker *(`linux-aarch64-cuda-sm121a`)* | [`docs/dgx-spark.md`](docs/dgx-spark.md) |
| **Apple Silicon** | macOS 26.2+ (Apple 공증된 `bloomery-serve-metal`) | `brew install midagedev/tap/bloomery` | [`docs/mac.md`](docs/mac.md) |
| **Windows / 데스크톱 앱** | Windows 10/11 x64 + CUDA 13.1+ *(네이티브 프리뷰)* · 앱 ([v0.4.1](https://github.com/midagedev/bloomery/releases/tag/v0.4.1)) | 릴리즈 zip 또는 WSL2 | [`docs/windows-build.md`](docs/windows-build.md) |

<details>
<summary><b>Docker, 타르볼, Homebrew, Windows PowerShell 설치 명령어</b></summary>

```sh
# Docker (Linux x86-64: v0.4.13 이미지부터 시작할 때 RTX 50은 sm_120a, 그 밖은 sm_86을 고름. DGX Spark arm64. NVIDIA Container Toolkit 필요)
docker run --gpus all -p 8080:8080 -v bloomery-cache:/root/.cache/bloomery \
  ghcr.io/midagedev/bloomery --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M

# 타르볼 직접 설치 (RTX 50 / Blackwell 카드는 sm120a 아카이브 권장)
tar -xzf bloomery-0.4.18-linux-x86_64-cuda-sm86.tar.gz && cd bloomery-0.4.18-linux-x86_64-cuda-sm86
bin/bloomery-serve --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M
```

```powershell
# Windows 네이티브 프리뷰 (RTX 50: sm120a, RTX 30/40: sm86 또는 WSL2 권장)
Expand-Archive bloomery-0.4.8-windows-x86_64-cuda-sm120a.zip -DestinationPath .
cd bloomery-0.4.8-windows-x86_64-cuda-sm120a
bin\bloomery-serve.exe --recommend --json
```

</details>

---

## 알아두면 좋은 제한사항

- **지원 GPU:** NVIDIA(`sm_86+`, 드라이버 R580+ / CUDA 13)와 Apple Silicon Metal(macOS 26.2+)만 지원하며 AMD GPU는 미지원입니다.
- **동시 슬롯:** CUDA 시트에서 상주 멀티 슬롯(`--parallel N|auto`, `--slot-ctx S`)을 지원합니다. GLM-5.4만 대화를 하나씩 처리합니다(시트별 배칭·프롬프트 캐시 지원 여부는 `bloomery-serve --support` 또는 [`docs/serving.md` §12](docs/serving.md#12-limits) 참고).
- **NVMe 페이징:** 호스트 RAM을 넘는 모델은 NVMe 읽기 속도가 병목이며, 듀얼 NVMe 미러링 시 decode +32–49 %를 회복합니다([`docs/numbers.md`](docs/numbers.md#dual-nvme-mirrored-shards-0313-rtx-a6000--rtx-3090)).

---

## 문서

| 주제 | 가이드 |
|---|---|
| **시작하기** | [`docs/evaluating.md`](docs/evaluating.md) · [`docs/models.md`](docs/models.md) · [`docs/serving.md`](docs/serving.md) · [`docs/support.md`](docs/support.md) |
| **코딩 에이전트** | [`docs/agents.md`](docs/agents.md) · [`docs/claude-code.md`](docs/claude-code.md) · [`docs/pi.md`](docs/pi.md) · [`docs/dsh.md`](docs/dsh.md) |
| **플랫폼별 가이드** | [`docs/dgx-spark.md`](docs/dgx-spark.md) · [`docs/mac.md`](docs/mac.md) · [`docs/windows-build.md`](docs/windows-build.md) · [`docs/HARDWARE.md`](docs/HARDWARE.md) |
| **벤치마크 & 내부 구조** | [`docs/numbers.md`](docs/numbers.md) · [`docs/performance.md`](docs/performance.md) · [`docs/quantize.md`](docs/quantize.md) · [`docs/BUILD.md`](docs/BUILD.md) · [rig-log](https://github.com/midagedev/rig-log) |

## 기여 및 라이선스

한국어·영어 모두 이슈와 PR을 환영합니다([`CONTRIBUTING.ko.md`](CONTRIBUTING.ko.md) · [English](CONTRIBUTING.md) · [`good first issue`](https://github.com/midagedev/bloomery/labels/good%20first%20issue) · [Discussions](https://github.com/midagedev/bloomery/discussions)). 코드·벤치마크·버그 리포트로 함께해 주신 [모든 기여자분들](https://github.com/midagedev/bloomery/graphs/contributors)께 감사드립니다:

<a href="https://github.com/midagedev/bloomery/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=midagedev/bloomery" alt="bloomery contributors" />
</a>

수치 정확도는 [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) 및 ggml 기준으로 검증하며, CUDA 커널은 [cuda-oxide](https://github.com/NVIDIA/cuda-rust)(Apache-2.0)로 컴파일합니다. 라이선스는 **MIT**([`LICENSE`](LICENSE) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md))입니다.
