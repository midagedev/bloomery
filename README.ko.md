<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <img src="docs/assets/banner.svg" width="720" alt="bloomery">
  </picture>
</p>

<p align="center">
  <b>GPU보다 큰 초대형 MoE 모델을 워크스테이션 한 대, 또는 맥에서 바로 돌리는 LLM 추론 엔진.</b><br>
  HTTP 서버부터 CUDA·Metal 커널까지 Rust로 작성된 <a href="https://github.com/ggml-org/llama.cpp/blob/master/tools/server">llama-server</a> 드롭인 대체 엔진 (OpenAI &amp; Anthropic API).
</p>

<p align="center">
  <a href="README.md">English</a> · <b>한국어</b>
  &nbsp;|&nbsp;
  <a href="https://github.com/midagedev/bloomery/releases/tag/v0.4.10">v0.4.10 릴리즈 노트</a> ·
  <a href="#현황-및-벤치마크-0410">벤치마크</a> ·
  <a href="#설치">설치</a> ·
  <a href="docs/models.md">지원 모델</a> ·
  <a href="docs/serving.md">서빙 가이드</a> ·
  <a href="docs/agents.md">에이전트 연동</a> ·
  <a href="CONTRIBUTING.ko.md">기여하기</a>
</p>

---

## 30초 빠른 시작

**Linux x86-64 / WSL2 / DGX Spark (NVIDIA GPU):**

```sh
curl -fsSL https://raw.githubusercontent.com/midagedev/bloomery/main/tools/release/install.sh | sh

# 단일 GPU 초고속 서빙 (Qwen4-35B-A3B)
~/.local/bin/bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL

# VRAM을 넘는 대형 프론티어 MoE를 GPU 1장 + 호스트 RAM으로 서빙 (DeepSeek-V4.1-Flash-1214, 100+ tok/s, 네이티브 262K ctx)
~/.local/bin/bloomery-serve --hf midagedev/DeepSeek-V4.1-Flash-1214-GGUF:PyramidB --ctx 262144
```

**Apple Silicon Mac (Metal):**

```sh
brew install midagedev/tap/bloomery
bloomery-serve-metal --hf mlx-community/Qwen3.6-35B-A3B-4bit
```

**기존 OpenAI 클라이언트나 Claude Code에 바로 연결:**

```sh
# OpenAI 호환 API
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages": [{"role": "user", "content": "안녕하세요"}], "max_tokens": 64}'

# 로컬 모델로 Claude Code 실행 (Anthropic Messages API)
ANTHROPIC_BASE_URL=http://localhost:8080 claude
```

**에이전트가 현재 머신에 맞는 모델을 자동으로 고르고 실행** ([`docs/agents.md`](docs/agents.md)):

```sh
bloomery-serve --recommend --json                           # 이 머신에서 돌아가는 모델과 속도 순위
bloomery-serve --model qwen3.8-flash-next --dry-run --json  # 다운로드 없이 실행 계획만 확인
bloomery-serve --model qwen3.8-flash-next --port 0          # stdout JSON 이벤트 → "ready"로 URL 수신
```

---

## 왜 bloomery인가?

- **VRAM보다 큰 모델, 심지어 RAM보다 큰 모델까지 한 대로.** MoE 라우팅 expert를 GPU·호스트 RAM·NVMe 3단 계층에 자동 배치하고, 실행 중 자주 호출되는 expert를 실시간으로 GPU에 승격합니다(Adaptive Residency). DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, MiniMax-M3.1-Flash, Muse Spark Open(816B), Amazon Ergo 같은 초대형 모델을 워크스테이션 한 대에서 서빙합니다.
- **VRAM 초과 대형 MoE부터 단일 GPU 모델까지 실측으로 검증된 속도.** RTX 5090 1장 + CPU 하이브리드 구성에서 **DeepSeek-V4.1-Flash**가 **68.8 tok/s**(@ 512, Adaptive Residency + GPU·CPU 동시 프리필), **Qwen3.8-Flash-Next**가 **118.8 tok/s**(@ 4,096, prefill **1,739 tok/s**)로 동작합니다. GPU 단독 상주 시에는 **Qwen4-35B-A3B**가 prefill **15,428 tok/s**(`llama.cpp` 대비 +40.9 %), 일반 decode **267 tok/s**(+19.7 %), causal DFlash2 투기 디코딩 시 최대 **588 tok/s**를 기록합니다.
- **변환 없이 받은 폴더 그대로 실행.** GGUF는 물론 NVIDIA NVFP4 / FP4-Local safetensors 폴더와 Apple Silicon MLX 4-bit 폴더를 변환 없이 바로 엽니다. 모델 옆의 비전 프로젝터(`mmproj`)와 MTP 드래프트 파일도 파일명이 아닌 헤더 내용으로 자동 탐지하며, 커널 미지원 dense 양자화는 로드 시점에 `Q8_0`으로 자동 변환합니다.
- **`llama-server` 드롭인 + 사라지지 않는 프롬프트 캐시.** OpenAI·Anthropic HTTP API와 llama 배치 플래그(`-dev`, `-ts`, `-ngl`, `--cpu-moe`, `-ot`, `--fit`)를 그대로 지원합니다. 저장된 프롬프트 prefix는 호스트 RAM에 유지되어 다른 요청이 슬롯을 쓰고 지나가도 복원됩니다([녹화 세션](https://tape.midagedev.com/r/u8fnay7pn4djqmy6vvaq)). Claude Code, OpenCode, `pi`, `dsh`와 바로 연결됩니다.
- **한국어 스크립트 가드 (`--output-lang ko`).** 가중치 수정이나 파인튜닝 없이 디코드 시점에 뜬금없는 한자·가나·키릴 문자 혼입을 차단합니다(`Qwen4-35B-A3B` 기준 외래 문자 혼입 프롬프트 `7/10 → 0/10`, 기본 soft bias `-5.0`이라 사용자가 명시적으로 중국어·일본어를 요청하면 그대로 응답).
- **끝까지 Rust, 침묵하는 실패 없음.** 모든 CUDA 커널을 [cuda-oxide](https://github.com/NVIDIA/cuda-rust)로 Rust에서 직접 컴파일하고, macOS는 네이티브 Rust + Metal 백엔드를 사용합니다. 모든 모델은 명시적인 신뢰 등급(`verified` / `capability-matched` / 명시적 거부)을 보고하며, GPU 커널 오류 시 깨진 텍스트를 내보내는 대신 fault word를 올려 즉시 중단합니다.

```mermaid
flowchart LR
  Client["OpenAI / Anthropic 클라이언트 (Claude Code, curl)"] --> Server["bloomery-serve (Rust HTTP + 프롬프트 캐시)"]
  Loader["콘텐츠 로더 (GGUF · NVFP4 · MLX · mmproj/MTP)"] --> Server

  subgraph CUDA["NVIDIA CUDA 엔진 (Rust + cuda-oxide)"]
    GPU["GPU 계층: 트렁크 + 핫 Experts · DFlash2 / MTP"]
    RAM["호스트 RAM 계층: AVX2 / AVX-512 Experts"]
    NVME["NVMe 계층: 페이징 샤드 + 듀얼 미러링"]
    GPU <-->|"Adaptive Residency"| RAM
    RAM <-->|"프리페치"| NVME
  end

  subgraph Metal["Apple Silicon 엔진 (Rust + Metal)"]
    M["통합 메모리 GPU: MLX 4-bit · GGUF · Qwen4 비전"]
  end

  Server --> GPU
  Server --> M
  GPU --> Guard["샘플러 + 출력 언어 가드"]
  M --> Guard
```

---

## 현황 및 벤치마크 (0.4.10)

0.4.10은 **Muse Glimmer 1.5 30B**(Meta 공개 NVFP4 safetensors 폴더 및 Q4_K GGUF를 32 GB+ 카드 한 장에서 변환 없이 서빙, `bloomery-serve --model glimmer`에서 DFlash-2·lookup 투기 디코딩 지원)와 **Nemotron-Labs-Cascade-3-30B-A3B**(멀티턴 에이전트 prefix 재사용을 위한 Mamba-2 상태 체크포인트, 256 비배수 `Q4_K_M` 지원, 도구 호출 강제 텍스트 prefix 수정)를 추가합니다. RTX 5090 1장(32 GB)에서 Glimmer 1.5 NVFP4는 일반 디코드 **95.6 tok/s**, NVFP4 assistant DFlash-2 드래프터 적용 시 평균 **242.3 tok/s**(산문 173.6 / 코드 274.9 / 에이전틱 278.3 tok/s, n=512, 셀당 2회; Q4_K 타깃 + NVFP4 assistant 평균 **162.6 tok/s**)로 Meta의 `muse-inference`(일반 91.6 / 드래프트 238.5)를 앞섭니다. DGX Spark(GB10, 서빙 기본값, 3라운드)에서는 Cascade-3 dense8이 디코드 **62.1 / 61.4 tok/s**(@ 0 / 4,096) 및 pp4k **4,456 tok/s**(`llama.cpp e922afc` 기본값 2,281 대비 1.96배, `-b/-ub 4096` 3,587 대비 1.24배), Mistral 5 Nano가 **25.9 / 25.7 tok/s** 및 pp4k **851 tok/s**, Glimmer 1.5 NVFP4가 일반 **14.4 / 14.3 tok/s** 및 pp4k **550 tok/s**를 기록했습니다. 그 외 비스트리밍 요청의 클라이언트 연결 종료 시 즉시 취소(#1393), 제약 디코딩 강제 텍스트 인덱스(판정당 4 ms → 0.04 ms) 및 도구 prefix 전체 표기 허용(#1400), GGUF 4차원·MLX MXFP8 로더 수정(#1376, #1378), Jinja `lstrip_blocks` 수정(#1377)이 포함되었습니다.

대표 머신의 **tok/s** 실측 요약입니다. 모든 수치는 `tools/ref/` 러너 또는 기여자의 검증된 실행 기록에서 가져왔습니다. 코퍼스별 전체 표, RTX 3060 소형 RAM 실행, 듀얼 NVMe 미러링 A/B, `--output-lang` 측정, Inkling 2 Small A/B, Amazon Ergo 및 이전 카드 기록은 [`docs/numbers.md`](docs/numbers.md)에 있습니다.

### 한눈에 보기

| 대표 워크로드 | 하드웨어 | Prefill (tok/s) | Decode (tok/s) |
|---|---|---:|---:|
| **DeepSeek-V4.1-Flash** `bq3km` + r8 *(GPU + CPU)* | RTX 5090 32 GB 1장 + RAM | 494 *(pp4096)* | **68.8** *(@ 512)* |
| **Qwen4-35B-A3B** `NVFP4` / `UD-Q4_K_XL` | RTX 5090 32 GB 1장 | **15,428–17,271** *(llama.cpp 대비 +40.9–58.6 %)* | 267–268 일반 / **588** *(DFlash2)* |
| **Qwen4-35B-A3B** `NVFP4` 폴더 | DGX Spark GB10 128 GB | **4,006** *(pp2048)* | 61.0 일반 / **153.9** *(DFlash2)* |
| **Qwen4-35B-A3B** / **Qwen3.6-35B-A3B** | Apple M4 Pro / M5 Ultra *(Metal)* | 405.7 *(M4 Pro)* / **5,972** *(M5 Ultra)* | **50.6** *(M4 Pro)* / **211–212** *(M5 Ultra)* |

### RTX 5090 32 GB 1장 (Linux 워크스테이션)

32코어 AVX2 호스트, 256 GB RAM, 600 W 카드(드라이버 615.71.09) 기준. `Qwen4-35B-A3B`는 0.4.2(`ctx=32768 --autotune on`), `Qwen3.6`은 `e7180ea9`(`ctx=16896`, MTP 활성, 코드/영어/한국어 범위), 그 외 행은 0.4.6 릴리즈 측정(`bloomery-serve 0.4.6 (09501eccd)`, `sm_120a` 아카이브, 서빙 기본값 `ctx=262144`, warm 2라운드 평균; 소수점 둘째 자리 전체 표, 첫 요청 검사, 조건은 [`docs/numbers.md`](docs/numbers.md#one-rtx-5090-32-gb-at-the-serving-defaults-046-09501eccd)) 기준입니다. `Qwen4-35B-A3B`와 `Qwen3.6` 행은 0.4.6에서 다시 재지 않아 각자의 조건을 그대로 둡니다.

| 모델 | 배치 | Prefill (512) | Prefill (4,096) | Decode @ 512 | Decode @ 4,096 |
|---|---|---:|---:|---:|---:|
| **DeepSeek-V4.1-Flash** `bq3km` + r8 ² | GPU + CPU | 306 | 494 | **68.8** | **51.1** |
| **Qwen3.8-Flash-Next** `UD-Q4_K_XL` *(MTP)* | GPU + CPU | 884 | 1,739 | **110.5** | **118.8** |
| **Qwen4-35B-A3B** `UD-Q4_K_XL` ¹ | 전체 GPU | 9,994 | 15,428 | 267–268 / **528** *(DFlash2)* | 262.6 / **481.0** *(DFlash2)* |
| **Qwen4-35B-A3B** `NVFP4` 폴더 ¹ | 전체 GPU | 10,362 | 15,628 *(2k에서 17,271)* | 251–252 / **588** *(DFlash2)* | 247.5 / **396.2** *(DFlash2)* |
| **Qwen3.6-35B-A3B** `UD-Q4_K_M` *(MTP)* | 전체 GPU | 7,922–8,326 | 11,223–11,245 | 273.8–296.0 | 244.5–294.3 |
| **Nemotron 3.5 Bolt 74B-A9B** `24GB` | 전체 GPU | 5,113 | 7,347 | 201.1 | 198.6 |
| **Inkling 2 Mini** `UD-Q4_K_XL` *(recall)* ³ | 전체 GPU | 7,062 | 6,804 | **251.8** | 165.7 |
| **Inkling 2 Small** `UD-Q2_K_XL` | GPU + CPU | 192 | 191 | 38.8 | 37.2 |
| **Hy4-flash** `Q4_K_M` | GPU + CPU | 462 | 479 | 45.9 | 45.0 |
| **ERNIE 5.5 Flash Preview** `F8M4` | GPU + CPU | 196 | 173 | 46.1 | 38.6 |
| **GLM-5.3-Flash** `UD-Q4_K_XL` *(MTP)* | GPU + CPU | 200 | 214 | 30.8 | 26.7 |

¹ 이 행의 0.4.2 조건에서, 동일 RTX 5090 및 `UD-Q4_K_XL` 파일 기준 `llama.cpp 59b7165` 대비 prefill **+40.9 %**(15,428 vs 10,949), 일반 decode **+19.7 %**(267–268 vs 223.5), 한국어 채팅 20문항 **+23.1 %**(265.4 vs 215.6). 서빙 기본값(`ctx=262144`, 일반): `UD-Q4_K_XL` pp4096 **14,811** / **262.7**(0.4.6 `09501eccd`, warm 2라운드, [`docs/numbers.md`](docs/numbers.md#one-rtx-5090-32-gb-at-the-serving-defaults-046-09501eccd)), `NVFP4` pp4096 11,211 [2라운드 9,017–13,404] / 248.9(`main 735102192`, 0.4.6에서 다시 재지 않음, [`docs/numbers.md`](docs/numbers.md#one-rtx-5090-32-gb-and-one-dgx-spark-gb10-128-gb-at-the-serving-defaults-main-735102192)). DFlash2 상세 기록: [`docs/numbers.md`](docs/numbers.md#qwen4-35b-a3b-cross-engine--causal-dflash2-042--043).
² 기본 상주 라우터 보너스(`lambda=0.100`, `BLOOMERY_ROUTE_RESIDENT_BONUS=0`으로 해제 가능) 적용. PPL/태스크 검증: [`docs/research/route-dials.md`](docs/research/route-dials.md).
³ 서빙 기본 recall 투기 디코딩 활성(산문 이어쓰기 기준 D=512 `draft 143/95`, D=4096 `115/39`). 4,096에서는 draft가 일반 디코딩보다 느립니다: 여기서 165.7, draft가 아무것도 제안하지 않았던 0.4.3 측정(`10b79c31edb0`)에서 181.4로 **-8.7 %**[두 측정에서 계산한 값이며, 같은 바이너리 A/B가 아님]. HF 폴더 행은 164.1 대 178.9(-8.3 %)이며 [`docs/numbers.md`](docs/numbers.md#one-rtx-5090-32-gb-at-the-serving-defaults-046-09501eccd) 참고.

### DGX Spark (GB10, 128 GB 통합 메모리)

모든 모델을 GB10(`sm_121a`)에 단독 상주. `Qwen4-35B-A3B`는 0.4.2(`ctx=32768 --autotune on`), `Qwen3.6`은 [@juliankang4](https://github.com/juliankang4) 측정(`e7180ea9`, `ctx=16896`, MTP 활성, 코드/영어/한국어 범위; 전체 표: [`docs/numbers.md`](docs/numbers.md#dgx-spark--rtx-5090-three-corpus-breakdown-e7180ea9-by-juliankang4)), `Qwen3.8-Flash-Next` 행은 `main 735102192`(`sm_121a` cubin 패키징, 드라이버 580.178.04) 서빙 기본값(`ctx=262144`, warm 라운드; `ctx=262144` `Qwen4-35B-A3B` 기본값을 포함한 8행 전체 표: [`docs/numbers.md`](docs/numbers.md#one-rtx-5090-32-gb-and-one-dgx-spark-gb10-128-gb-at-the-serving-defaults-main-735102192)) 기준입니다.

| 모델 | Prefill | Decode (일반 / 투기 디코딩) |
|---|---:|---:|
| **Qwen4-35B-A3B** `NVFP4` 폴더 ¹ | 4,006 *(pp2048)* | 61.0 일반 / **153.9** *(DFlash2)* |
| **Qwen4-35B-A3B** `UD-Q4_K_XL` ¹ | 3,552 *(pp2048)* | 61.6–62.1 일반 / **130.4** *(DFlash2)* |
| **Qwen3.6-35B-A3B** `UD-Q4_K_M` *(MTP)* | 2,826–2,848 *(pp4096)* | 78.0–84.4 *(@ 512)* / 68.0–83.8 *(@ 4096)* |
| **Qwen3.8-Flash-Next** `NVFP4` 폴더 *(MTP)* | 2,039 *(pp4096)* | **64.7** *(@ 512)* / 49.6 *(@ 4096)* |
| **Qwen3.8-Flash-Next** `FP4-Local` 폴더 *(MTP)* | 2,249 *(pp4096)* | 54.6 *(@ 512)* / **51.8** *(@ 4096)* |
| **Qwen3.8-Flash-Next** `UD-Q4_K_XL` *(일반 / MTP)* | 1,775 / 1,721 *(pp4096)* | 29.3 일반 / **54.8** *(@ 512)*, 45.3 *(@ 4096)* *(MTP)* |
| **Nemotron-Labs-Cascade-3-30B-A3B** `Q4_K_M` dense8 *(0.4.10)* | **4,456** *(pp4096)* | **62.1** *(@ 0)* / **61.4** *(@ 4096)* |
| **Mistral 5 Nano** `MXFP4` 폴더 *(0.4.10)* | 851 *(pp4096)* | **25.9** *(@ 0)* / **25.7** *(@ 4096)* |
| **Muse Glimmer 1.5 30B** `NVFP4` 폴더 *(0.4.10)* | 550 *(pp4096)* | **14.4** *(@ 0)* / **14.3** *(@ 4096)* |

¹ `main 735102192` 서빙 기본값(`ctx=262144`, 일반) 기준: `NVFP4` prefill 3,700 *(pp4096)* / decode 58.9 *(@ 512)*, 56.9 *(@ 4096)*; `UD-Q4_K_XL` prefill 3,257 *(pp4096)* / decode 59.5 *(@ 512)*, 57.6 *(@ 4096)*.

### Apple Silicon (Metal)

| 머신 | 모델 | Prefill | Decode |
|---|---|---:|---:|
| **M5 Ultra** *(@avlp12, 0.3.9)* | **Qwen3.6-35B-A3B** | 5,972 *(pp4096)* | **211–212** *(@ 512)* |
| **M3 Ultra** *(@avlp12, 0.3.9)* | **Qwen3.6-35B-A3B** | 3,300 *(pp4096)* | **141–142** *(@ 512)* |
| **M4 Pro 48 GB** | **Qwen3.6-35B-A3B** `MLX 4-bit` / `Q4_K_M` | 1,076.5 / 1,044.5 *(pp4096)* | **101.2** / 85.6 |
| **M4 Pro 48 GB** *(0.4.2, ctx=8192)* | **Qwen4-35B-A3B** `UD-Q4_K_XL` | 405.7 *(pp2048)* | **50.6** *(한국어 수학 CoT 50.0)* |

---

## 설치

미리 빌드된 릴리즈를 사용하면 **CUDA 툴킷도, Rust 툴체인도 필요 없습니다.** 모든 아카이브는 [릴리즈 페이지](https://github.com/midagedev/bloomery/releases)([v0.4.10](https://github.com/midagedev/bloomery/releases/tag/v0.4.10))에 있습니다. 소스 빌드 방법: [`docs/BUILD.md`](docs/BUILD.md) (Linux/Windows), [`docs/mac.md`](docs/mac.md#build-from-source) (macOS).

| 플랫폼 | 요구 사양 | 권장 설치 방법 | 상세 문서 |
|---|---|---|---|
| **Linux x86-64 / WSL2** | AVX2 CPU, glibc ≥ 2.34, NVIDIA cc ≥ 8.6, 드라이버 R580+ (CUDA 13) | `install.sh` *(RTX 50/Blackwell은 `sm120a`, RTX 30/40은 `sm86` 자동 선택)* | 아래 Docker·Homebrew·타르볼 참고 |
| **DGX Spark (GB10)** | DGX OS 7 (Ubuntu 24.04), 드라이버 R580+ (CUDA 13) | `install.sh` 또는 Docker *(`linux-aarch64-cuda-sm121a` 자동 선택)* | [`docs/dgx-spark.md`](docs/dgx-spark.md) |
| **Apple Silicon** | macOS 26.2+ (공증된 `bloomery-serve-metal`) | `brew install midagedev/tap/bloomery` 또는 `install.sh` | [`docs/mac.md`](docs/mac.md) |
| **Windows (네이티브)** | Windows 10/11 x64 (AVX2), CUDA 13.1+ 드라이버 *(프리뷰)* | `bloomery-0.4.8-windows-x86_64-cuda-sm120a.zip` (또는 `sm86.zip`) 압축 해제 | [`docs/windows-build.md`](docs/windows-build.md) |
| **데스크톱 앱** | Windows x64 / Apple Silicon Mac *(첫 릴리즈, v0.4.1)* | [v0.4.1 릴리즈](https://github.com/midagedev/bloomery/releases/tag/v0.4.1)에서 별도 다운로드 | 엔진 내장, 채팅 및 웹 어시스턴트 |

<details>
<summary><b>전체 설치 명령어 보기 (인스톨러, Homebrew, Docker, 타르볼, Windows PowerShell)</b></summary>

```sh
# Linux x86-64, WSL2, DGX Spark, macOS (sha256 검증 후 ~/.local/bin에 심볼릭 링크)
curl -fsSL https://raw.githubusercontent.com/midagedev/bloomery/main/tools/release/install.sh | sh

# Homebrew (macOS Apple Silicon 및 Linux sm_86)
brew install midagedev/tap/bloomery

# Docker (Linux x86-64 sm_86 및 DGX Spark arm64; NVIDIA Container Toolkit 필요)
docker run --gpus all -p 8080:8080 -v bloomery-cache:/root/.cache/bloomery \
  ghcr.io/midagedev/bloomery --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M

# 타르볼 직접 설치 (RTX 50 / Blackwell 카드는 sm120a 아카이브 사용 권장)
tar -xzf bloomery-0.4.10-linux-x86_64-cuda-sm86.tar.gz && cd bloomery-0.4.10-linux-x86_64-cuda-sm86
bin/bloomery-serve --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M
```

```powershell
# Windows 네이티브 프리뷰 (RTX 50/Blackwell: sm120a, RTX 30/40: sm86 또는 WSL2 권장)
Expand-Archive bloomery-0.4.8-windows-x86_64-cuda-sm120a.zip -DestinationPath .
cd bloomery-0.4.8-windows-x86_64-cuda-sm120a
bin\bloomery-serve.exe --recommend --json
bin\bloomery-serve.exe --model inkling-2-mini --port 8080
```

</details>

---

## 사용법

모든 플래그에 기본값이 있으므로 처음에는 `--place`나 `BLOOMERY_*` 환경변수를 비워 두는 것이 가장 좋습니다. 현재 머신의 VRAM·RAM에 맞춰 최적의 GPU/CPU/NVMe 분할과 컨텍스트 길이를 자동으로 잡습니다. 서버는 `127.0.0.1:8080`에서 대기하며 준비가 끝나면 `GET /health`가 `200`을 반환합니다.

### 주요 지원 모델

| 모델 계열 | 지원 포맷 | 빠른 실행 예시 | 특징 |
|---|---|---|---|
| **DeepSeek-V4.1-Flash** | GGUF | `bloomery-serve --hf midagedev/DeepSeek-V4.1-Flash-1017-GGUF:bq3km` | Adaptive GPU 상주, GPU+CPU 동시 prefill, NVMe 페이징, 멀티 슬롯, `dsh` 연동 |
| **Qwen4-35B-A3B** / **Qwen3.8-Flash-Next** | GGUF, NVFP4, FP4-Local | `bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` | 비전(`--mmproj` 또는 자동 탐지), causal DFlash2 / MTP 드래프트, CUDA + Metal |
| **Qwen3.6-35B-A3B** / **Qwen3-30B-A3B** / **MiniCPM-V 4.7** / **Sage-A1.5** | GGUF, MLX 4-bit *(Mac)* | `bloomery-serve --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M` | Sage-A1.5 비전, 멀티 슬롯 CUDA + 네이티브 Metal (`bloomery-serve-metal`) |
| **GLM-5.3-Flash** | GGUF | `bloomery-serve --hf unsloth/GLM-5.3-Flash-GGUF:UD-Q4_K_XL` | 멀티 슬롯, 기본 MTP 드래프트, NVMe 페이징 |
| **MiMo-V2.6-Flash** | GGUF | `bloomery-serve --hf ggml-org/MiMo-V2.6-Flash-MOPD-GGUF:MXFP4` | 멀티 슬롯 CUDA 서빙 |
| **Inkling 2** *(Mini / Small)* | GGUF, 체크포인트 폴더, MLX *(Mac)* | `bloomery-serve --model inkling-2-mini` | Prompt stream, K/V floor, recall/DSpark 드래프트, CUDA Mini 비전 |
| **MiniMax-M3.1-Flash** | NVFP4 safetensors 폴더 | `bloomery-serve -m /models/MiniMax-M3.1-Flash-NVFP4` | 공식 NVFP4 폴더 무변환 로드, Adaptive 상주, NVMe 페이징 |
| **Nemotron 3 / 3.5** *(Nano 4B, Lightning 30B, Bolt 74B)* · **Nemotron-Labs-Cascade-3 30B-A3B** | GGUF | `bloomery-serve -m <nemotron.gguf>` | 전체 GPU 또는 GPU+CPU 하이브리드 |
| **Muse Glimmer 1.5 30B** | NVFP4 safetensors 폴더, GGUF | `bloomery-serve --model glimmer -m /models/Muse-Glimmer-1.5-30B-NVFP4` | 32 GB+ 카드 단독 상주, DFlash-2(`BLOOMERY_DRAFT=dspark`)·lookup 드래프트 (RTX 5090 평균 242.3 tok/s) |
| **Mistral 5 Nano** | MXFP4 safetensors 폴더 | `bloomery-serve -m /models/NemoChonk-Nano-95B-A7B-Preview` | MXFP4 전문가 무변환 로드, 비전(`--mmproj`), 프롬프트 캐시, MTP 드래프트 |
| **Muse Spark Open 816B** / **Mistral Large 4 (1T)** / **Solar-Open2 250B** / **Amazon Ergo** | GGUF | `bloomery-serve -m <first-shard.gguf>` | 워크스테이션급 GPU + RAM + NVMe 페이징 ([`docs/models.md`](docs/models.md)) |
| **Clef-Flash** / **lev** *(의사결정 모델)* | GGUF | `bloomery-serve --hf bartowski/Cloudflare_clef-flash-GGUF:Q5_K_M` | 구조화 의사결정 엔드포인트 |
| **Nemotron 3.5 Decision 8B** *(의사결정 모델)* | NVFP4 safetensors 폴더, GGUF | `bloomery-serve -m /models/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` | NVIDIA의 NVFP4 파일을 변환 없이 바로 로드, 최대 131,072토큰의 텍스트 |
| **표준 GGUF 방언** *(Mistral, Mixtral, Yi, OLMo, SmolLM, StarCoder2 등)* | GGUF | `bloomery-serve-metal -m <model.gguf>` | 커널 능력 매칭 로드(`trust=capability-matched`), 미지원 기능 명시적 거부 |

현재 바이너리가 지원하는 모델별 기능 매트릭스는 모델 다운로드 없이 바로 조회할 수 있습니다:

```sh
bloomery-serve --support           # macOS에서는 bloomery-serve-metal --support
```

### 자주 쓰는 레시피

```sh
# 동시 요청 서빙 (메모리에 맞춰 최대 8슬롯 자동 설정)
bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --parallel auto

# 한국어 답변에서 한자·가나·키릴 혼입 차단 (요청별 output_lang 필드로 덮어쓰기 가능)
bloomery-serve --hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --output-lang ko

# NVFP4 / FP4-Local / MLX 폴더 변환 없이 바로 서빙
bloomery-serve -m /models/Qwen3.8-Flash-Next-FP4-Local

# GPU에서 routed expert를 IQ1_S / IQ2_XXS로 양자화 (llama-quantize와 바이트 호환)
bloomery-quantize --help   # docs/quantize.md 참고
```

슬롯·컨텍스트·드래프트·배치 플래그·듀얼 NVMe 미러 사이드카·API 키 등 전체 서빙 가이드는 [`docs/serving.md`](docs/serving.md), 모델별 메모리·디스크 요구량은 [`docs/models.md`](docs/models.md)에 정리되어 있습니다.

---

## 검증된 하드웨어

| 플랫폼 | 메인테이너 직접 검증 | 커뮤니티 보고 |
|---|---|---|
| **NVIDIA CUDA** | RTX 5090 (Linux & Windows 네이티브), RTX 3060 12 GB (WSL2), RTX 3090 & RTX A6000 *(0.3.14까지)* | RTX 5090 ([#2](https://github.com/midagedev/bloomery/issues/2)), DGX Spark GB10 ([`docs/dgx-spark.md`](docs/dgx-spark.md)), 멀티 Spark 노드 티어 |
| **Apple Silicon** | M1 Pro, M4 Pro 48 GB | M3 Ultra, M5 Ultra ([#593](https://github.com/midagedev/bloomery/issues/593)) |

Ada(`sm_89`) 카드는 아직 커뮤니티 리포트가 없으며, AMD GPU는 미지원 상태입니다. Apple M5에서는 Metal 백엔드가 프롬프트 GEMM을 자동으로 뉴럴 액셀러레이터로 라우팅합니다. 디코드 스텝당 하드웨어 비용 분석: [`docs/HARDWARE.md`](docs/HARDWARE.md).

---

## 왜 빠른가

모든 최적화는 [`docs/performance.md`](docs/performance.md#why-it-is-fast)와 [`docs/numbers.md`](docs/numbers.md)의 동일 엔진 A/B 측정으로 입증됩니다:

- **Adaptive Expert Residency:** 실행 중 라우팅 빈도를 추적해 핫 expert를 GPU로 자동 승격 (`DeepSeek-V4.1` decode `29.48 → 43.86`, `MiniMax-M3.1-Flash` `16.52 → 21.97`, `Inkling 2 Small` `21.20 → 26.59 tok/s`).
- **GPU + CPU 동시 프롬프트 패스:** 프롬프트 처리 중 자주 쓰이는 expert를 먼저 카드로 옮기고 GPU·호스트 배치를 겹쳐 실행 (`Qwen3.8` P=4096 `733 → 1,258 tok/s` on A6000, `Inkling 2 Small` P=512 `80.1 → 170.3 tok/s` on RTX 5090).
- **텐서코어 GEMM 프리필:** int8, NVFP4, Apple M5 뉴럴 액셀러레이터 프리필 커널 (`Qwen` int8 경로로 P=4096 `357 → 2,615 tok/s`).
- **메모리 대역폭 한계의 CPU Expert:** 저장된 양자화 포맷을 직접 연산하는 AVX2 / AVX-512 VNNI 커널과 고정 워커 풀 그룹 디스패치.
- **디코드 스텝당 단일 CUDA Graph:** CPU expert 디스패치까지 그래프 안에 통합하고 causal DFlash2 / MTP 투기 디코딩 결합.
- **레이어별 수치 검증:** `ik_llama.cpp` 대비 레이어 단위로 검증(`V4.1`: PPL `2.2401` vs `2.2378`, top-1 토큰 일치율 `97.46 %`)하며, 게이트 테스트가 결함 주입 시 반드시 실패함을 확인한 뒤 수정 반영 ([`docs/performance.md`](docs/performance.md#how-it-is-verified)).

### 솔직한 한계

bloomery는 조용히 틀린 답을 내느니 이름으로 명시적 거부를 선택합니다. 전체 모델별 한계는 `bloomery-serve --support`, [`docs/support.md`](docs/support.md), [`docs/serving.md` §12](docs/serving.md#12-limits)에서 확인할 수 있습니다:

- **GPU 지원 범위:** NVIDIA(`sm_86+`, 드라이버 R580+ / CUDA 13)와 Apple Silicon Metal(macOS 26.2+)만 지원하며 AMD GPU는 아직 미지원입니다.
- **동시 슬롯:** `qwen38`, `qwen3`, `glm`, `ds41`, `mimo2`는 멀티 슬롯 배칭을 지원하지만, 일부 단일 시퀀스 모델(`ergo`, `nemotron`, `musespark`, CUDA의 `inkling2` 등)은 현재 `--parallel 1`만 지원합니다. `bloomery-serve-metal`은 `--parallel N`을 세션 하나를 번갈아 쓰는 N개 슬롯으로 받으며, 동시성이 늘 뿐 초당 토큰이 늘지는 않습니다([`docs/mac.md`](docs/mac.md)).
- **Windows 네이티브 & 데스크톱 앱:** 첫 프리뷰 단계입니다(Windows zip은 RTX 5090에서 검증, 구형 카드는 WSL2 권장, RDMA 노드 티어는 Linux 전용, 데스크톱 앱의 다른 앱 창 제어는 Windows와 macOS에서 동작).
- **RAM 초과 / NVMe 페이징:** RAM을 넘는 모델은 NVMe 읽기 속도가 병목이 됩니다. 두 번째 NVMe에 샤드를 미러링하면 decode +32–49 %, prefill +55–78 %까지 회복됩니다([`docs/numbers.md`](docs/numbers.md#dual-nvme-mirrored-shards-0313-rtx-a6000--rtx-3090)).
- **출력 언어 필터 (`--output-lang ko`):** 디코드 시점에 외래 문자(한자·가나·키릴)를 막는 기능이며, 이미 한글로 작성된 번역투 문장을 고쳐주지는 않습니다. 괄호 한자나 악센트 라틴 문자를 허용하려면 `"ko,hanja"` 또는 `"ko,en"`을 사용하세요.

---

## 문서 안내

| 분류 | 문서 |
|---|---|
| **시작하기** | [`docs/evaluating.md`](docs/evaluating.md) · [`docs/models.md`](docs/models.md) · [`docs/serving.md`](docs/serving.md) · [`docs/support.md`](docs/support.md) |
| **코딩 에이전트** | [`docs/agents.md`](docs/agents.md) · [`docs/claude-code.md`](docs/claude-code.md) · [`docs/pi.md`](docs/pi.md) · [`docs/dsh.md`](docs/dsh.md) |
| **플랫폼별 가이드** | [`docs/dgx-spark.md`](docs/dgx-spark.md) · [`docs/mac.md`](docs/mac.md) · [`docs/windows-build.md`](docs/windows-build.md) · [`docs/HARDWARE.md`](docs/HARDWARE.md) |
| **벤치마크 & 도구** | [`docs/numbers.md`](docs/numbers.md) · [`docs/performance.md`](docs/performance.md) · [`docs/quantize.md`](docs/quantize.md) · [rig-log](https://github.com/midagedev/rig-log) *(한국어 실험 로그)* |
| **빌드 & 내부 구조** | [`docs/BUILD.md`](docs/BUILD.md) · [`docs/cuda-oxide.md`](docs/cuda-oxide.md) · [`docs/upstream/`](docs/upstream/) · [`AGENTS.md`](AGENTS.md) · [`docs/README.md`](docs/README.md) |

## 기여하기

한국어 또는 영어로 이슈와 PR을 환영합니다: [`CONTRIBUTING.ko.md`](CONTRIBUTING.ko.md) ([English](CONTRIBUTING.md)). 새로운 모델 아키텍처([`docs/contrib/new-model.md`](docs/contrib/new-model.md)), DGX Spark([`docs/contrib/dgx-spark.md`](docs/contrib/dgx-spark.md)), Apple Silicon([`docs/contrib/mac.md`](docs/contrib/mac.md)), 미보유 하드웨어 리포트를 특히 환영합니다. 입문 과제는 [`good first issue`](https://github.com/midagedev/bloomery/labels/good%20first%20issue), 질문은 [Discussions](https://github.com/midagedev/bloomery/discussions)를 이용하세요. AI 보조 PR도 환영하며, 리뷰에서는 공통 로직의 단일 소유자 원칙·무음 실패 금지·탄탄한 테스트를 중점적으로 봅니다.

기여해 주신 [@juliankang4](https://github.com/juliankang4) (DGX Spark, NVFP4/FP4-Local, 멀티 슬롯 서빙, 시작 화면), [@Burntgogi](https://github.com/Burntgogi) (모델 공통 소유자 정리, Flint), [@avlp12](https://github.com/avlp12) (M3 Ultra & M5 Ultra 벤치마크), 그리고 이슈를 남겨주신 모든 분들께 감사드립니다.

## 참고 및 라이선스

수치 정확도는 [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) 및 ggml을 기준으로 검증하며, [exllamav3](https://github.com/turboderp-org/exllamav3)와 [mistral.rs](https://github.com/EricLBuehler/mistral.rs)를 설계 참고로 인용했습니다(모두 MIT). CUDA 커널은 [cuda-oxide](https://github.com/NVIDIA/cuda-rust) (Apache-2.0)로 컴파일합니다. 코드와 문서 작성에 AI 어시스턴트의 도움을 받았으며, 공개된 모든 수치는 `tools/ref/` 또는 기여자의 검증된 실측 결과입니다.

라이선스는 **MIT**([`LICENSE`](LICENSE))입니다. `crates/oxide-ice-unroll`에는 NVIDIA Apache-2.0 헤더가 포함되어 있으며, 서드파티 고지는 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)에 있습니다.
