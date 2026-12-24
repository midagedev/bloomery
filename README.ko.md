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
  <a href="#현황-및-벤치마크-0412">벤치마크</a> ·
  <a href="#지원-모델">지원 모델</a> ·
  <a href="#설치">설치</a> ·
  <a href="#문서">문서</a> ·
  <a href="https://github.com/midagedev/bloomery/releases/tag/v0.4.15">v0.4.15</a>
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

- **VRAM과 RAM을 넘는 초대형 MoE도 한 대로.** MoE 전문가를 GPU·호스트 RAM·NVMe에 자동 배치하고, 실행 중 자주 호출되는 전문가를 실시간으로 GPU에 승격합니다(Adaptive Residency). RTX 5090 1장 + RAM에서 `DeepSeek-V4.1-Flash` **68.8 tok/s**, `Qwen3.8-Flash-Next` **120.4 tok/s**, `Mistral 5 Nano` **257.6 tok/s**를 냅니다.
- **단일 GPU 모델은 공식·기준 엔진보다 빠릅니다.** RTX 5090에서 **Muse Glimmer 1.5**는 DFlash-2 평균 **260.8 tok/s**(Agentic **302.9** / Code **288.1** / Prose **191.4**)로 Meta의 `muse-inference`(**238.5**)를 **+9.4 %** 앞서며 Q4_K GGUF도 **231.3 tok/s**(**+42.7 %**)까지 올라갔습니다. **Nemotron Cascade 3**는 일반 `Q4_K_M` **431.1 tok/s**(`llama.cpp` 378.3 대비 **+14.0 %**) · dense8 **387.8 tok/s**(`llama.cpp` 335.0 대비 **+15.7 %**), **Qwen4-35B-A3B**는 `llama.cpp` 대비 prefill **+40.9 %** · decode **+19.7 %**(드래프트 **588 tok/s**)를 기록합니다.
- **변환 없이 받은 체크포인트 그대로 실행.** GGUF, NVIDIA NVFP4 / MXFP4 safetensors 폴더, Apple MLX 4-bit 폴더를 변환 없이 바로 엽니다. 비전 프로젝터(`mmproj`)와 투기 드래프트 파일도 자동 탐지합니다.
- **코딩 에이전트와 깔끔한 한국어를 위한 설계.** OpenAI·Anthropic 드롭인 API, 요청이 바뀌어도 유지되는 RAM 프롬프트 캐시, 엔진 전반의 Hadamard 회전 KV 양자화(`-ctk`/`-ctv` `f16|q8_0|hq4_1|hq4|hq3`, `Qwen4-35B-A3B` 1M 컨텍스트 KV **20.80 → 4.03 GB** `-80.6 %`, `GLM-5.3-Flash` GPU 전문가 **+71–78개** 추가 상주), 디코드 시점 한국어 스크립트 가드(`--output-lang ko`, `Qwen4-35B-A3B` 한자·가나 혼입 `7/10 → 0/10`), 그리고 Rust CUDA(`cuda-oxide`)·Metal 커널과 명시적 오류 보고로 조용한 출력 깨짐을 막습니다.

---

## 현황 및 벤치마크 (0.4.15)

**[v0.4.15](https://github.com/midagedev/bloomery/releases/tag/v0.4.15) 주요 변경** (RTX 5090, 600 W. 전후 비교는 같은 조건에서 연달아 잰 값입니다):
- **Hy4.1-flash를 지원합니다**(`--model hy4`). Tencent 공식 GGUF와 커뮤니티 GGUF를 모두 열고, 도구 호출과 생각 모드를 씁니다. 이미지는 공식 파일에서 됩니다. 
- **NemoChonk-Flash 422B가 RTX 5090 한 장과 시스템 메모리에서 돌아갑니다**(`--model mistral5`). 드래프트를 켜면 대화 **32.0 tok/s**, 구조화된 텍스트 **37.4**, 산문 **36.1**입니다. 같은 기계에서 llama.cpp의 가장 좋은 값은 20.8, 23.1, 22.7입니다. 4K 프롬프트는 984 대 378입니다.
- **DeepSeek-V4.1-Flash가 긴 프롬프트 뒤에 36 % 빨리 씁니다.** 16K 깊이에서 56.8 → **77.1 tok/s**입니다(`1214` Q3_K_M, 생성 단계만 잰 값). 점수가 거의 같은 expert끼리는 이미 카드에 있는 쪽을 고릅니다. 정확한 선택과의 차이는 KL 0.035이고, 첫 번째로 고르는 토큰이 92.9 %(한국어 90.2 %) 같습니다. `BLOOMERY_ROUTE_RESIDENT_BONUS=0.1`이 예전 설정, `0`이 정확한 설정입니다.
- **Muse Glimmer 1.5 `NVFP4`가 프롬프트를 29 % 빨리 읽습니다.** 4,096토큰 7,067 → **9,090 tok/s**, 16,384토큰 6,661 → **8,490**. DFlash 2를 함께 올리면 5,732 → 6,989입니다.
- **Mistral 5 Nano가 드래프트를 켜고 4–13 %, 끄고 13–15 % 빨리 씁니다.** 통째로 읽는 가중치를 6비트로 둡니다. 대화 256.6 → **268.4 tok/s**, 산문 265.3 → **298.7**. 16비트 가중치와의 KLD는 0.0032에서 0.0037이 됩니다. `BLOOMERY_MXFP6=off`로 8비트를 씁니다.
- **Qwen4-35B-A3B가 DFlash 2와 함께 3–8 % 빨리 씁니다.** 대화 475.5 → **492.8 tok/s**, 구조화된 텍스트 1,075 → **1,103**, 한국어 314.8 → **338.7**.

### 대표 벤치마크

대표 머신 실측 처리량(**tok/s**, `tools/ref/` 리스 측정 및 기여자 검증 기록). 코퍼스별 전체 표와 예측 카드·동일 리스 A/B 검증은 [`docs/numbers.md`](docs/numbers.md)와 [`docs/performance.md`](docs/performance.md)에 있습니다.

| 머신 | 모델 | 배치 | Prefill (4k) | Decode (tok/s) |
|---|---|---|---:|---:|
| **RTX 5090 32 GB** | **Muse Glimmer 1.5** `NVFP4` *(드래프트 0.4.11)* | 전체 GPU | **9,090** | 95.6 일반 / **260.8** *(DFlash-2, `muse-inference` 238.5 대비 +9.4 %)* |
| **RTX 5090 32 GB** | **Muse Glimmer 1.5** `Q4_K` GGUF *(0.4.11)* | 전체 GPU | **3,700** | 89.1 일반 / **231.3** *(NVFP4 드래프트, +42.7 %)* / **222.0** *(Q8_0 드래프트, +53.0 %)* |
| **RTX 5090 32 GB** | **Nemotron Cascade 3** `Q4_K_M` *(0.4.11)* | 전체 GPU | **20,713** | **431.1** 일반 *(`llama.cpp` 대비 +14.0 %)* / **387.8** dense8 *(+15.7 %)* |
| **RTX 5090 32 GB** | **Qwen4-35B-A3B** `NVFP4` / `UD-Q4_K_XL` | 전체 GPU | **15,428–15,628** | 284 일반 / **614** *(기본 MTP, 구조화된 텍스트)* / **977** *(DFlash-2, 구조화된 텍스트)* |
| **RTX 5090 32 GB** | **Mistral 5 Nano** `MXFP4` 폴더 | GPU + CPU | **7,357** *(4.8k)* | 193–203 일반 / **257.6** *(기본 MTP, 대화)* / **419.9** *(구조화된 텍스트)* |
| **RTX 5090 32 GB** | **NemoChonk-Flash 422B** `MXFP4` 폴더 *(0.4.15)* | GPU + CPU | 984 | 28–32 일반 / **32.0** *(MTP, 대화. `llama.cpp` 20.8)* / **37.4** *(구조화된 텍스트. 23.1)* |
| **RTX 5090 32 GB** | **Qwen3.8-Flash-Next** `UD-Q4_K_XL` *(MTP)* | GPU + CPU | 1,755 | **112.0** *(@ 512)* / **120.4** *(@ 4,096)* |
| **RTX 5090 32 GB** | **DeepSeek-V4.1-Flash** `bq3km` + r8 *(0.4.6)* | GPU + CPU | 494 / **1,411** *(16k, `1214` Q3_K_M)* | **68.8** *(@ 512)* / **77.1** *(@ 16k, `1214` Q3_K_M, 생성 단계만)* |
| **DGX Spark GB10** | **Nemotron Cascade 3** `Q4_K_M` dense8 *(0.4.11)* | 전체 GPU | **4,456** | **64.1** *(@ 128, `0.4.10` 대비 +2.4 %, `llama.cpp` 대비 pp 1.96배)* |
| **DGX Spark GB10** | **Muse Glimmer 1.5** `NVFP4` *(0.4.11)* | 전체 GPU | 550 | 14.3 일반 / **43.6** *(DFlash-2 평균, Code **53.8**, 3.06배)* |
| **DGX Spark GB10** | **Qwen4-35B-A3B** `NVFP4` 폴더 | 전체 GPU | 4,006 *(pp2k)* | 61.0 일반 / **153.9** *(DFlash-2)* |
| **DGX Spark GB10** | **Mistral 5 Nano** `MXFP4` 폴더 | 전체 GPU | 851 | **25.9** *(@ 0)* / **25.7** *(@ 4k)* |
| **Apple Silicon** | **Qwen3.6-35B-A3B** *(Metal)* | 통합 메모리 | 1,077 *(M4 Pro)* / **5,972** *(M5 Ultra)* | **101.2** *(M4 Pro MLX)* / **211–212** *(M5 Ultra)* |

---

## 지원 모델

모델 다운로드 없이 `bloomery-serve --support`(macOS는 `bloomery-serve-metal --support`)로 현재 바이너리의 기능 매트릭스를 바로 조회할 수 있습니다. 모델별 메모리·디스크 표: [`docs/models.md`](docs/models.md) · 기능 매트릭스: [`docs/support.md`](docs/support.md).

| 구분 | 지원 모델 계열 | 지원 포맷 |
|---|---|---|
| **30B–95B 주력 모델** | **Muse Glimmer 1.5 30B**, **Nemotron Cascade 3 30B-A3B**, **Qwen4-35B-A3B**, **Qwen3.6 / Qwen3 30B-A3B**, **Mistral 5 Nano 95B**, **Nemotron 3.5 Bolt 74B**, **Inkling 2 Mini** | GGUF, NVFP4, MXFP4, MLX 4-bit *(Mac)* |
| **100B–816B 프론티어 MoE** | **DeepSeek-V4.1-Flash**, **Hy4.1-flash / Hy4-flash**, **NemoChonk-Flash 422B**, **Qwen3.8-Flash-Next**, **GLM-5.3-Flash**, **MiMo-V2.6-Flash**, **MiniMax-M3.1-Flash**, **Inkling 2 Small**, **Muse Spark Open 816B**, **Mistral Large 4**, **Solar-Open2 250B**, **Amazon Ergo** | GGUF, NVFP4, FP4-Local |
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

미리 빌드된 아카이브는 [릴리즈 페이지](https://github.com/midagedev/bloomery/releases)([v0.4.15](https://github.com/midagedev/bloomery/releases/tag/v0.4.15))에 있습니다. 소스 빌드: [`docs/BUILD.md`](docs/BUILD.md) (Linux/Windows) · [`docs/mac.md`](docs/mac.md#build-from-source) (macOS).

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
tar -xzf bloomery-0.4.15-linux-x86_64-cuda-sm86.tar.gz && cd bloomery-0.4.15-linux-x86_64-cuda-sm86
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
- **동시 슬롯:** 19개 전체 CUDA 시트에서 상주 멀티 슬롯(`--parallel N|auto`, `--slot-ctx S`)을 지원합니다(시트별 배칭·프롬프트 캐시 지원 여부는 `bloomery-serve --support` 또는 [`docs/serving.md` §12](docs/serving.md#12-limits) 참고).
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
