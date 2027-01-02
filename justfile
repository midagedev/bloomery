# bloomery 작업 목록. 모든 타깃은 맥에서 치고 박스에서 돈다(tools/box.sh가 rsync한다).
# 맥은 arm64라 CPU 커널이 아예 빌드되지 않는다. 로컬 cargo로 게이트를 돌리려 하지 말 것.
#
# 레시피는 절대 `cd ~/repo/bloomery`를 쓰지 않는다. box.sh가 이미 $REMOTE로 들어가고 그 값은
# 워크트리 이름에서 유도된다 — 레시피가 다시 cd하면 워크트리 라운드가 메인 트리를 재게 된다
# (2026-09-19 ffn 라운드가 보고: "gate-ffn은 ~/repo/bloomery로 가는데 이 워크트리는
# ~/repo/bloomery-ffn으로 rsync된다. 둘 다 박스에 있어서 엉뚱한 트리를 시험한다").

# The card check a timed recipe runs first in its box command, before any build (tools/ref/card-precheck.sh).
precheck := 'bash tools/ref/card-precheck.sh'

# The device arch is the machine's that builds, and `just` on a machine with no card (the Mac) has none to offer: a recipe's
# `{{arch}}` is the word `$BLOOMERY_ARCH`, which the box command expands where it runs, and tools/box.sh selects it there
# (tools/arch.sh on that machine's environment file and cards) and exports it to the command and the tools it starts. A caller
# that names BLOOMERY_ARCH builds for that arch instead. The justfile exports none: a guess exported would read as a name.
# PIN(2026-11-17): it was `arch := `bash tools/arch.sh`` with `export BLOOMERY_ARCH := arch`, the arch of the machine running
# just, so every recipe a Mac sent to the RTX 5090 box built the Mac's default there (tools/check-recipes.sh's arch owner holds this shape).
arch := '$BLOOMERY_ARCH'

# A recipe that builds a shipped bin (tools/release/build.sh's BINS) builds it with that file's
# feature list, spelled out: the gates of a shipped bin run the binary the release packs, a recipe parameter in a
# `--features` hides the crates from the gate selection and the ledger key, and a bin takes one feature set across
# the recipes (tools/recipes.py's bin check). A gate bin that needs other features goes on a cargo line of its own.
# `just check-recipes` fails a recipe by name.

# serve-qwen38's placement and the card it puts in box.sh's view on the box (a the A6000, gate the 3090). Local mode
# (BLOOMERY_BOX_LOCAL=1) runs on the cards in view whatever the word (tools/box.sh).
serve_place := env_var_or_default('SERVE_PLACE', 'a')
serve_card := if serve_place == 'gate' { '3090' } else { 'a6000' }

default:
    @just --list

# `--features gpu`(R26): 피처 뒤에 본체가 숨은 바이너리는 그 피처를 켜야 검사된다 —
# gpu-gates 바이너리의 GPU 본체가 끄면 통째로 안 보인다.
# 빠른 루프: 타입 검사만, 커널은 안 만든다. 의존을 고친 뒤 cargo가 박스 쪽 Cargo.lock을 고쳐 쓰면 lock-back.sh가
# 그것을 이 트리로 가져온다 — box.sh는 한 방향으로만 싣는다.
check:
    BLOOMERY_BOX_GET=Cargo.lock ./tools/box.sh 'cargo check --workspace --all-targets --features gpu,bloomery-metal/pipeline-scan,bloomery-metal/encode-trace,bloomery-gpu-gates/deepseek41,bloomery-gpu-gates/vision,bloomery-gpu-gates/glm5next,bloomery-gpu-gates/mimo2,bloomery-gpu-gates/solar2,bloomery-gpu-gates/minimaxm3,bloomery-gpu-gates/flint,bloomery-gpu-gates/kimik3,bloomery-gpu-gates/gemma-embedding2,bloomery-gpu-gates/gemma4a,bloomery-gpu-gates/mistrallarge4,bloomery-gpu-gates/glmloop,bloomery-gpu-gates/ling33,bloomery-gpu-gates/hy4,bloomery-gpu-gates/ernie55,bloomery-gpu-gates/clef,bloomery-gpu-gates/ergo,bloomery-gpu-gates/glimmer,bloomery-gpu-gates/mistral5-chat,bloomery-gpu-gates/hf,bloomery-gpu-gates/glm5next-hf,bloomery-gpu-glm5next/hf,bloomery-decision/safetensors'
    BLOOMERY_BOX_GET=Cargo.lock ./tools/lock-back.sh

# check와 같은 이유로 `--features gpu`. 이 피처를 켠 것이 기준 계기다(R26). V4.1 op 게이트의 피처
# `deepseek41`도 켠다 — 그 바이너리들은 이 피처가 있어야 컴파일된다. clippy는 디바이스 코드를 만들지 않으므로
# V4.1 커널의 컴파일러 결함은 여기가 아니라 op 게이트 빌드에서 드러난다.
# lint. 에러 0이 계약이고 경고 수는 RESULTS/AGENTS에 적힌 기준선과 비교한다.
lint:
    ./tools/box.sh 'cargo clippy --workspace --all-targets --features gpu,bloomery-metal/pipeline-scan,bloomery-metal/encode-trace,bloomery-gpu-gates/deepseek41,bloomery-gpu-gates/vision,bloomery-gpu-gates/glm5next,bloomery-gpu-gates/mimo2,bloomery-gpu-gates/solar2,bloomery-gpu-gates/minimaxm3,bloomery-gpu-gates/flint,bloomery-gpu-gates/kimik3,bloomery-gpu-gates/gemma-embedding2,bloomery-gpu-gates/gemma4a,bloomery-gpu-gates/mistrallarge4,bloomery-gpu-gates/glmloop,bloomery-gpu-gates/ling33,bloomery-gpu-gates/hy4,bloomery-gpu-gates/ernie55,bloomery-gpu-gates/clef,bloomery-gpu-gates/ergo,bloomery-gpu-gates/glimmer,bloomery-gpu-gates/mistral5-chat,bloomery-gpu-gates/hf,bloomery-gpu-gates/glm5next-hf,bloomery-gpu-glm5next/hf,bloomery-decision/safetensors'

# The build without `vision` of the bins that refuse an image request by name — serve_seats/ds41.rs:444 and glm.rs:825 (--mmproj),
# decide.rs:545 (the Qwen3.5 seat's encoder), gate_glm5next_e2e.rs:5146 (--only media-seat). One bin takes one feature set (tools/recipes.py's
# bin check), and every recipe that builds these bins builds them with `vision`, so only this check compiles the
# `cfg(not(feature = "vision"))` branches. A cargo check writes no executable, so it replaces no bin another lane runs. mac-combos runs this shape.
check-no-vision:
    ./tools/box.sh 'cargo check -p bloomery-gpu-gates --features glm5next,clef,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --bin bloomery-serve --bin bloomery-serve-ds41 --bin gate_glm5next_e2e'

# fmt는 맥에서 돈다. box.sh의 rsync가 단방향이라 박스에서 포맷하면 결과가 돌아오지
# 않고 다음 명령에 덮여 사라진다(2026-09-19에 그렇게 한 번 날렸다). cargo fmt는 컴파일을
# 하지 않고 파싱만 하므로 arm64 맥에서 정상 동작한다 — AGENTS.md의 "맥에서 게이트 금지"는
# 빌드가 필요한 것에 대한 규칙이고, 판정은 박스의 fmt-check가 한다. rustfmt는 rust-toolchain.toml이 고정한
# 나이틀리의 것이다 — PATH의 Homebrew rustfmt는 다른 판이다. 명령은 fmt-check의 것에서 `-- --check`를 뺀 것이고
# 툴체인을 고르는 것은 tools/mac-check.sh다.
fmt:
    ./tools/mac-check.sh fmt

fmt-check:
    ./tools/box.sh 'cargo fmt --all -- --check'

# 정적 계층을 맥에서 돈다: check 레시피의 박스 명령에 `--target x86_64-unknown-linux-gnu`를 붙인 교차 검사(링크 없음).
mac-check:
    ./tools/mac-check.sh check

# lint의 `^warning:` 수를 tools/lint-ratchet.txt의 기준값과 비교한다. 넘으면 빨강.
mac-lint:
    ./tools/mac-check.sh lint

# fmt-check를 맥에서, 고정 나이틀리의 rustfmt로 돈다.
mac-fmt-check:
    ./tools/mac-check.sh fmt-check

# 순수 크레이트(tools/verify.py pure-crates가 크레이트 그래프와 소스로 고른 것)의 `cargo test -p`를 맥에서 네이티브로 돈다.
# 개발 루프의 증거이고, 착륙의 증거는 박스의 기록이다.
mac-test:
    ./tools/mac-check.sh test

# The Metal backend's gate, on an Apple Silicon Mac: the device contract's clauses on this Mac's Metal device, run by
# tools/mac-gate.sh (the Metal lock, the bound, the refusals). crates/metal links no cuda-oxide, so plain cargo builds it.
# The crate's lib tests (the qwen35moe session's dispatch counts) and its bins' unit tests first, the lib's and
# metal_scan's with encode-trace so the trace's numbering tests run beside every default one, then the device
# gate, then the two vision kernel gates, then the Qwen3-VL tower's (the synthetic projector it writes itself; its
# `frozen-taps` clause reads the fixture tier's tap set `fx_ref_qwen35moe_vis_taps` and its `.cpu` twin from
# $BLOOMERY_DATA, else the box's /root/bloomery-data, and a set that is not there fails that clause by name; a second Mac
# points BLOOMERY_DATA at its refsets directory, as `lab-metal-e2e` does; its `range` clause skips without `--real PATH`,
# so name a real projector by hand: `./tools/mac-gate.sh gate_metal_qwen3vl_tower --real <mmproj-BF16.gguf>`), then the
# qwen35moe kernels' gate (the qwen35moe fixture under $BLOOMERY_FIXTURE_ROOT, or --fixture), then that
# gate's mutants, each of which its clause must catch. A lab-* recipe, not a gate-* one: the box has no Metal device, so no landing batch
# selects it. The gate and its mutants step each run every registered instance in one process under one bound;
# PIN(2026-11-02): on an M1 Pro (16-core GPU) at fourteen instances the gate took 1185 s and the mutants step (780 mutants)
# 5461 s, over the 900 s default, so they run at 1800 and 8400 (each about 1.5 times its wall).
lab-metal:
    cargo test -p bloomery-metal --lib --features encode-trace && cargo test -p bloomery-metal --features pipeline-scan,encode-trace --bin metal_scan && cargo test -p bloomery-metal --bin metal_attention_time --bin metal_gemm_time --bin metal_matvec_time --bin generate_metal --bin gate_metal_qwen35moe_kernels --bin gate_metal_qwen35moe_e2e --bin gate_metal_qwen3vl_tower --bin gate_metal_inkling2v_tower --bin gate_metal_inkling2_media --bin bloomery-serve-metal && cargo build --release -p bloomery-metal --bin gate_metal_device --bin gate_metal_qwen35moe_kernels --bin gate_metal_vit_attn --bin gate_metal_vit_kernels --bin gate_metal_qwen3vl_tower --bin gate_metal_inkling2v_tower --bin gate_metal_qwen4_media && ./tools/mac-gate.sh gate_metal_device && ./tools/mac-gate.sh gate_metal_vit_attn && ./tools/mac-gate.sh gate_metal_vit_kernels && ./tools/mac-gate.sh gate_metal_qwen3vl_tower && BLOOMERY_GATE_BOUND=1800 ./tools/mac-gate.sh gate_metal_qwen35moe_kernels && BLOOMERY_GATE_BOUND=8400 ./tools/mac-gate.sh gate_metal_qwen35moe_kernels --mutants-all

# The Qwen4 media hook's gate on an Apple Silicon Mac: gate_metal_qwen4_media over a Qwen4-35B-A3B GGUF (MODEL, its
# first shard) and its qwen3vl_merger projector (MMPROJ), one session opened once — no image leaves the text path bit
# for bit, the pass edges do not move an image's logits, a reset or a cut writes the rotation rows back, the PLE rows
# are the media hash's, a cut never lands inside an image, and the server's prefix reuse over an image (the same image
# kept whole and bit for bit a cacheless run's, another image resumed at its start). No fixture holds this model's
# shapes, so the recipe takes the real files by path; `lab-metal` builds the gate only. Run by hand, on a Mac with both
# files (about 20 GB), when session/media.rs, the qwen4exp session's image path or serve's media seam changes: no lab-metal
# step and no landing batch (the box has no Metal device) runs it.
lab-metal-qwen4-media MODEL MMPROJ:
    cargo build --release -p bloomery-metal --bin gate_metal_qwen4_media && ./tools/mac-gate.sh gate_metal_qwen4_media --model {{MODEL}} --mmproj {{MMPROJ}}

# The Inkling 2 media hook's gate on an Apple Silicon Mac: gate_metal_inkling2_media over an Inkling 2 Mini file (MODEL,
# the MLX folder) fed the oracle's frozen tower rows (ref_inkling2_vis_taps `vis-640x400/embd`) in the oracle's request
# (ref_inkling2_vis_chatids_i1), both read under $BLOOMERY_DATA, one session opened once: the picks of mlx-lm's own
# inkling2 on the same folder and rows (tools/mlx-ink2-media.py, the pins beside the gate) by the margin rule, the text
# path bit for bit with media on, a step and a pass put the rows in alike, a cut never lands inside an image, a sequence
# holding one is not saved, a reset or a cut to the image's start leaves no trace. The tower is not in it (the tower
# gate's); run by hand, on a Mac with the folder (about 17.3 GB), when the inkling2 session's image path or
# session/media.rs changes: no lab-metal step and no landing batch (the box has no Metal device) runs it.
lab-metal-inkling2-media MODEL:
    cargo build --release -p bloomery-metal --bin gate_metal_inkling2_media && ./tools/mac-gate.sh gate_metal_inkling2_media --model {{MODEL}}

# The Inkling 2 image tower's gate on an Apple Silicon Mac: gate_metal_inkling2v_tower over the Mini's projector (MMPROJ,
# mmproj-BF16.gguf, held to the sets' sha256) against llama.cpp mainline's mtmd tower (ref_inkling2_vis_taps and its
# CPU twin under $BLOOMERY_DATA): the verdict shown to fail on the twin's rows with one fact flipped (no device), the
# load figures, the refusals, one command buffer and bit-identical encodes, and 27 nodes of five images within the CUDA
# tower gate's pins. FOLDER, an Inkling 2 MLX folder (optional), adds the folder's own tower: its weights the file's
# bit for bit on the host (shown to fail with its patch relayout skipped) and its rows the file's tower's on the device.
# No fixture holds this projector, so the recipe takes the real file by path; `lab-metal` builds the gate and runs its
# verdict tests only. Run by hand when vision/inkling2v or kernels/vit.metal changes (7 s a run after the build, with
# the folder, 2026-12-08 on an M4 Pro).
lab-metal-inkling2v-tower MMPROJ FOLDER="":
    cargo build --release -p bloomery-metal --bin gate_metal_inkling2v_tower && ./tools/mac-gate.sh gate_metal_inkling2v_tower --mmproj {{MMPROJ}} {{ if FOLDER == "" { "" } else { "--folder " + FOLDER } }}

# The host crates' tests on an x86_64 Windows host under Git Bash, their cfg(windows) arms with them: tools/win-gate.sh
# refuses any other host by name and hands the call to tools/gate.sh (the build and run bounds, the exit code). Plain
# cargo, so no device crate (`lab-windows-gpu` runs the device tests). A lab-, not gate-, recipe: the box runs Linux, so no
# landing selects it. tools/recipes.py reads its tests under x86_64-pc-windows-msvc's cfg: a cfg(windows) test in a crate
# no Windows recipe runs is an orphan.
# bloomery-serve has a call of its own: one cargo call unifies the features of every package in it, and serve's
# serde_json `arbitrary_precision` would change how the embed oracle's float answers print.
lab-windows:
    BLOOMERY_GATE_BOUND=1800 ./tools/win-gate.sh -p bloomery-decision -p bloomery-device -p bloomery-embed -p bloomery-engram -p bloomery-gguf -p bloomery-hf -p bloomery-jinja -p bloomery-levers -p bloomery-model -p bloomery-model-hf -p bloomery-models -p bloomery-os -p bloomery-placement -p bloomery-qdot -p bloomery-quantize -p bloomery-record -p bloomery-refset -p bloomery-runtime -p bloomery-safetensors -p bloomery-sampler -p bloomery-threads -p bloomery-tokenizer -p bloomery-verbs -p bloomery-vision -p bloomery-warp-sim && BLOOMERY_GATE_BOUND=1800 ./tools/win-gate.sh -p bloomery-serve

# The device tests the Windows port owns, on an x86_64 Windows host under Git Bash with a CUDA card: bloomery-gpu's lib test
# of the Windows release's PTX (`hw_a_refused_cubin_loads_the_bundles_ptx_on_windows`: a PE keeps its PTX as the bundle
# itself, so after a refused cubin the load reads that bundle's PTX and every kernel entry resolves). tools/win-gate.sh --oxide
# builds it with `cargo oxide test` (the pin's cargo-oxide, tools/oxide-host.sh's checks) outside the card's lock, then runs
# it under the lock (`WIN_GATE_CARD_LOCK`, a helper script; unset, no lock) and gives the lock back on every end; plain cargo
# cannot build a device crate, so `lab-windows` has no such test. A lab-, not gate-, recipe: no landing selects it, as the box
# runs Linux. tools/recipes.py reads its tests under x86_64-pc-windows-msvc's cfg, so the cfg(windows) test is run by a
# recipe. One exact name keeps the filter from running any other ignored test of the lib on this host (gate.sh ends 78 when
# the name matches no test).
lab-windows-gpu:
    ./tools/win-gate.sh --oxide -p bloomery-gpu --release --lib -- --ignored --exact context_tests::hw_a_refused_cubin_loads_the_bundles_ptx_on_windows

# Inkling 2 Mini's MLX folder read back on an Apple Silicon Mac: every tensor's span summed per shard and in all, against
# the resident bytes the Metal plan names. It reads the machine's own copy of the folder, `$BLOOMERY_REF_MODEL`, after
# the device gate holds the Metal lock's checks (tools/mac-gate.sh). Unset, the test fails naming the variable.
lab-metal-ink2-bytes:
    cargo build --release -p bloomery-metal --bin gate_metal_device && ./tools/mac-gate.sh gate_metal_device && cargo test -p bloomery-metal --lib --features encode-trace -- --ignored --exact arch::inkling2::layout::tests::hw_inkling2_mini_mlx4_resident_bytes

# The Metal session's e2e gate on an Apple Silicon Mac, run by tools/mac-gate.sh over ten rows (`--row`): the qwen35moe
# MLX split, then the qwen3moe MLX split (attention layers only, no shared expert, no recurrent store; the clauses that
# hold a delta contract print SKIP with their reason), then the qwen38d MLX split (Qwen3.8-27B's fixture: a dense FFN in
# every layer, so the clause that walks a router's picks prints SKIP), then the lfm3 checkpoint folder (LFM3-1.7B's
# MLX 4-bit folder, `$BLOOMERY_FIXTURE_ROOT/lfm3-mlx`: a short conv beside the attention layers, a sandwich residual, a
# dense FFN and a tied head; no `prepare` map reads it, so the folder is the model, and the clause that tells a folder
# from its split prints SKIP), then the llama checkpoint folder (Llama-3.1-8B-Instruct's MLX 4-bit folder cut to four
# layers, `$BLOOMERY_FIXTURE_ROOT/llama-mlx`: grouped-query attention with no head norm and NORM rope pairs, a dense
# SwiGLU and a head of its own; the folder is the model there too), then the qwen3 checkpoint folder (Qwen3-8B's MLX
# 4-bit folder cut to four layers, `$BLOOMERY_FIXTURE_ROOT/qwen3-mlx`: grouped-query attention of 32 heads over 8 key
# heads of 128 values with a q and a k head norm and the NEOX rope, a dense SwiGLU in every layer and a head of its
# own; the clauses of a delta layer or a router print SKIP), then the qwen3t checkpoint folder (Qwen3-4B-Instruct-2507's
# MLX 4-bit folder cut to four layers, `$BLOOMERY_FIXTURE_ROOT/qwen3t-mlx`: the qwen3 row's attention at hidden width 2560 with
# the head tied to the embedding, no `lm_head` in the folder), then the qwen2 checkpoint folder (Qwen2.5-Coder-7B-Instruct's
# MLX 4-bit folder cut to four layers, `$BLOOMERY_FIXTURE_ROOT/qwen2-mlx`: grouped-query attention of 28 heads over 4 key
# heads of 128 values with a bias on the q, k and v projections, the NEOX rope and no head norm, a dense SwiGLU and a head
# of its own), then the inkling2 row (the family's own session, no split) and the qwen38 row (the Qwen4 family's session on
# the synthetic four-layer GGUF file tools/ref/synth-qwen4.py makes under `$BLOOMERY_FIXTURE_ROOT/qwen4exp-synth4`: its sequence byte form
# (k_state) and its prompt cache through the server's routes (k_cache); the weights are the file's own, no reference pin is read). The qwen38d
# row also runs its MTP clauses when a sidecar folder is there (`$BLOOMERY_MTP_SIDECAR`, else `$BLOOMERY_FIXTURE_ROOT/qwen38d-mtp`), else
# the recipe prints a SKIP line naming both. A split row opens
# `$BLOOMERY_FIXTURE_ROOT/<family>-mlxsplit`: the token's encoded count, the fault path of a bad token id, the
# generation core the CLI runs (ids, stops, sink), the
# profile step (its picks and logits equal the plain step's, its group tags covering the count's groups, its weight
# bytes equal the file's own tensors), the MLX folder opened as it is, which must tell what its prepared split tells
# (m_mlx_folder; before the gate, model-hf's hw_a_ tests hold the two files' tensor bytes equal), and the first-step
# logits against the committed mlx-lm dump (m_logits, and for the lfm3 row m_logits_deep over its deep pin, past the
# sliding window); then the gate's kernel mutants of the qwen35moe row, of the qwen38d row, of the lfm3 row, of the
# llama row, of the qwen3 row, of the qwen3t row and of the qwen2 row, each of which its clause must catch; then the generate_metal CLI's smoke on the qwen35moe split (and, for
# the ids and the text prompt, on the qwen3moe and qwen38d splits). The prompt ids through --tokens must print the ids
# pinned here, a text prompt must decode to non-empty stdout, and the decode rate and the profile's decode_ms must count the loop's passes (none for a one-token
# run, 7 for eight tokens). The GGUF fixture smoke left with the ik clauses.
# PIN(2026-10-28): removed, user decision, Metal verifies MLX only; the GGUF path runs unverified
# A lab-* recipe: the box has no Metal device, so no landing batch selects it.
lab-metal-e2e:
    #!/usr/bin/env bash
    set -euo pipefail
    die() { echo "lab-metal-e2e: $*" >&2; exit 1; }
    # A step that fails ends the recipe with its own exit code, named by its command line.
    run() { "$@" || { rc=$?; echo "lab-metal-e2e: '$*' failed (rc $rc)" >&2; exit "$rc"; }; }
    run cargo build --release -p bloomery-metal --bin gate_metal_qwen35moe_e2e --bin generate_metal --bin bloomery-serve-metal
    # model-hf's hw_a_ tests are #[ignore]d for the fixture root's MLX folders and their splits, which only this recipe has.
    cargo test -p bloomery-model-hf --lib -- --ignored hw_a_
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen3moe
    # The qwen38d row's MTP clauses (`v_mtp`, `v_mtp_serve`, the MTP half of `v_restore_serve`, `v_restore_to_plain` and `v_restore_from_plain`) read the draft's sidecar: the folder of
    # mlx-community/Qwen3.8-27B-MTP-4bit, named by $BLOOMERY_MTP_SIDECAR (set and not a folder: an error) or, unset, at
    # $BLOOMERY_FIXTURE_ROOT/qwen38d-mtp. With neither the row runs without it and this step says so: a SKIP line naming both places.
    if [ -n "${BLOOMERY_MTP_SIDECAR:-}" ]; then
        [ -d "$BLOOMERY_MTP_SIDECAR" ] || die "BLOOMERY_MTP_SIDECAR='$BLOOMERY_MTP_SIDECAR' is not a folder"
        mtp="$BLOOMERY_MTP_SIDECAR"
    else
        mtp="${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/qwen38d-mtp"
    fi
    if [ -d "$mtp" ]; then
        run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen38d --mtp "$mtp"
    else
        echo "lab-metal-e2e: SKIP the MTP clauses of row qwen38d: no sidecar folder at '$mtp' (BLOOMERY_MTP_SIDECAR is unset; put the folder of mlx-community/Qwen3.8-27B-MTP-4bit there or name it)" >&2
        run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen38d
    fi
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row lfm3
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row llama
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen3
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen3t
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen2
    # The Qwen3.5 dense rows (the 4B folder, Kestrel-4B-Coder's, the 9B folder at 4 and at 8 bits) open their folders' four-layer cuts (tools/mlx-fixture-cuts/qwen35d*-mlx.json) under $BLOOMERY_FIXTURE_ROOT.
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen35d4
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row kestrel
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen35d9
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen35d9q8
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row inkling2
    # The qwen38 row (the Qwen4 family's session on a GGUF file) opens a synthetic four-layer file that tools/ref/synth-qwen4.py makes from
    # nothing under $BLOOMERY_FIXTURE_ROOT/qwen4exp-synth4/ (its SHA-256 is pinned in the script; a file already there is held to the pin).
    # The row has no kernel mutants, so no `--mutants-all` follows it.
    run python3 tools/ref/synth-qwen4.py --self-test
    run python3 tools/ref/synth-qwen4.py
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen38 --model "${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/qwen4exp-synth4/qwen4exp-synth4.gguf"
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --mutants-all
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen38d --mutants-all
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row lfm3 --mutants-all
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row llama --mutants-all
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen3 --mutants-all
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen3t --mutants-all
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen2 --mutants-all
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen35d4 --mutants-all
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row kestrel --mutants-all
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen35d9 --mutants-all
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row qwen35d9q8 --mutants-all
    run ./tools/mac-gate.sh gate_metal_qwen35moe_e2e --row inkling2 --mutants-all
    # The smoke opens the MLX split's first shard, the same file the e2e gate opens.
    shard() {
        local dir="${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/$1-mlxsplit" found=()
        shopt -s nullglob
        found=("$dir"/*-00001-of-*.gguf)
        shopt -u nullglob
        [ "${#found[@]}" -eq 1 ] || die "$1-mlxsplit has ${#found[@]} first shards under $dir"
        printf '%s\n' "${found[0]}"
    }
    fx="$(shard qwen35moe)"
    want="95971,52281,135771,76423,11251,224948,16570,68738"
    ids="$(BLOOMERY_REF_MODEL="$fx" ./target/release/generate_metal --tokens 760,6511,314 -n 8 --print-ids)" || die "generate_metal smoke: the run failed (rc $?)"
    [ "$ids" = "$want" ] || die "generate_metal smoke: ids $ids; $want is expected"
    # The qwen3moe split's prompt is 785,6722,315: the CLI picks the library of the file's instance.
    fx3="$(shard qwen3moe)"
    want3="54792,120829,120829,120829,120829,54792,54792,14152"
    ids3="$(BLOOMERY_REF_MODEL="$fx3" ./target/release/generate_metal --tokens 785,6722,315 -n 8 --print-ids)" || die "generate_metal qwen3moe smoke: the run failed (rc $?)"
    [ "$ids3" = "$want3" ] || die "generate_metal qwen3moe smoke: ids $ids3; $want3 is expected"
    out3="$(BLOOMERY_REF_MODEL="$fx3" ./target/release/generate_metal --prompt "The quick brown fox" -n 8)" || die "generate_metal qwen3moe text smoke: the run failed (rc $?)"
    [ -n "$out3" ] || die "generate_metal qwen3moe text smoke: empty stdout"
    # The qwen38d split's dense FFN runs the prompt as dense GEMMs: the same prompt ids as the qwen35moe split's (one vocabulary).
    # Four of the 27B's layers pick the space token every step: the smoke holds the CLI path, m_logits holds the numbers.
    fx38="$(shard qwen38d)"
    want38="220,220,220,220,220,220,220,220"
    ids38="$(BLOOMERY_REF_MODEL="$fx38" ./target/release/generate_metal --tokens 760,6511,314 -n 8 --print-ids)" || die "generate_metal qwen38d smoke: the run failed (rc $?)"
    [ "$ids38" = "$want38" ] || die "generate_metal qwen38d smoke: ids $ids38; $want38 is expected"
    out38="$(BLOOMERY_REF_MODEL="$fx38" ./target/release/generate_metal --prompt "The quick brown fox" -n 8)" || die "generate_metal qwen38d text smoke: the run failed (rc $?)"
    [ -n "$out38" ] || die "generate_metal qwen38d text smoke: empty stdout"
    out="$(BLOOMERY_REF_MODEL="$fx" ./target/release/generate_metal --prompt "The quick brown fox" -n 8)" || die "generate_metal text smoke: the run failed (rc $?)"
    [ -n "$out" ] || die "generate_metal text smoke: empty stdout"
    one="$(BLOOMERY_REF_MODEL="$fx" ./target/release/generate_metal --tokens 760,6511,314 -n 1 --print-ids --profile 2 2>&1 >/dev/null)" || die "generate_metal rate smoke: the one-token run failed (rc $?)"
    { grep -qx 'decode_passes=0' <<<"$one" && grep -qx 'decode_tok_s=none' <<<"$one" && grep -q '^prof total .* decode_ms=none$' <<<"$one"; } || die "generate_metal rate smoke: a one-token run must print decode_passes=0, decode_tok_s=none and the profile's decode_ms=none"
    many="$(BLOOMERY_REF_MODEL="$fx" ./target/release/generate_metal --tokens 760,6511,314 -n 8 --print-ids --profile 2 2>&1 >/dev/null)" || die "generate_metal rate smoke: the eight-token run failed (rc $?)"
    tr ' ' '\n' <<<"$many" | awk -F= '$1=="decode_passes"{p=$2} $1=="decode_s"{s=$2} $1=="decode_tok_s"{r=$2} $1=="decode_ms"{m=$2} END{ok = p==7 && s>0 && r/(p/s)>0.97 && r/(p/s)<1.03 && m/(s/p*1e3)>0.97 && m/(s/p*1e3)<1.03; exit !ok}' || die "generate_metal rate smoke: an 8-token run must count 7 passes, and decode_tok_s and the profile's decode_ms must be per pass"

# The Metal backend's move proof, on an Apple Silicon Mac (`just ptx-compare`'s analogue; AGENTS.md's change-class table, the move row): a
# change that should leave a model's speed alone leaves the program alone. BASE (a commit, read through `git archive`) and this tree (or
# `--head REV`, or `--here DIR`) each build `metal_scan` and `generate_metal` with the `pipeline-scan` and `encode-trace` features, then on
# the qwen35moe fixture ($BLOOMERY_FIXTURE_ROOT): `metal_scan` builds every compute pipeline the engine builds from both GEMM programs,
# serializes each into a binary archive and hashes it (what the device compiler makes of each kernel, one row per pipeline), and
# `generate_metal --encode-trace` writes every dispatch, binding, `setBytes` value, barrier and commit/wait/event at depth ~0 and at depth 600.
# Prints both tables (`metal_scan --compare`, `--compare-trace`: the first differing dispatch). Exit 0 only when every pipeline hash, both
# traces and the generated ids are identical; 3 something existing moved or a trace differs (a trace equal only after numbering each
# side's buffers by first use is said so, and still differs), 4 a pipeline was removed, 5 both, 6 only pipelines were added, 2 a side
# refused by name (no instrument and none applies), 1 a build or run failed. A side older than the commit
# that added the instrument gets it laid over. Runs no gate and takes no lock; the owner is tools/metal-compare.sh.
[arg("HEAD", long="head")]
[arg("HERE", long="here")]
[arg("OUT", long="out")]
metal-compare BASE HEAD='' HERE='' OUT='':
    ./tools/metal-compare.sh {{BASE}} {{ if HEAD != '' { '--head "' + HEAD + '"' } else { '' } }} {{ if HERE != '' { '--here "' + HERE + '"' } else { '' } }} {{ if OUT != '' { '--out "' + OUT + '"' } else { '' } }}

# clippy on the Metal backend's macOS body, which the static tier's x86_64-linux cross check compiles as an empty crate.
mac-metal-lint:
    cargo clippy -p bloomery-device -p bloomery-metal --all-targets --features bloomery-metal/pipeline-scan,bloomery-metal/encode-trace

# 빠른 맥 로컬 검증 (수 초): fmt-check + 0.2초 check-recipes + 변경된 순수 크레이트 테스트.
mac-static *ARGS:
    ./tools/mac-static.sh {{ARGS}}

# 오프박스 빠른 검증: fmt + check-recipes + 순수 크레이트 테스트 (단일 cargo 호출; `--base REF`로 변경분만).
contrib-check *ARGS:
    ./tools/contrib-check.sh {{ARGS}}

# justfile 기본 문법·종료 코드 삼킴 검사 (<0.2s).
check-recipes:
    ./tools/check-recipes.sh

# BASE 대비 변경된 크레이트와 권장 빠른 테스트 명령을 출력 (<0.1s).
affected BASE='origin/main' *ARGS:
    python3 tools/verify.py changed {{BASE}} {{ARGS}}

# Mistral 5 Nano's `*` sublayer on the card (gate_mistral5_attn's doc): the 4-head FP8 indexer (key append, score, top-k) and the sparse MQA attention over
# the listed rows, q8_0 K/V planes, at Nano's shapes with the hidden size cut to 64, against the host layer `model::arch::mistral5::attn` run live over the
# fixture's seeded rows: the e4m3 codec and scale tables, the index-key rows' digest, the q8_0 planes, the step form and the prompt form at the fixture's
# rows (scores, list, attention, output), the token's own projections on the card, the f16 planes' entry, the faults; then the Flash's heads (32 query
# heads in two packs, 8 index heads) over the same rows, its clauses named `flash ...`. [measured: the run 5 to 65 s over five runs; no timing lease]
gate-gpu-mistral5-attn:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_mistral5_attn && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistral5_attn'

# `[group('v41-load')]`: 바이너리가 V4.1 전체를 적재하는(body::open — 호스트 세트 populate) 레시피. 지워진 tools/gate-batch.sh(eae0d60f2)가 한 레인(A)에 차례로 세웠다.
# GPU 게이트 바이너리는 tools/gpu-gate.sh 아래에서 카드마다 하나인 게이트 락에 줄을 선다(빌드는 병렬, 실행만 직렬).
# 게이트 하나가 모델을 12 GB 올리므로 둘이 같은 카드에 겹치면 OOM이다. 시간 러너의 임대(/root/bloomery-cpu.lock)와는
# 다른 락이다.
#
# GPU 커널 게이트 P1–P3: 트랙마다 자기 바이너리 하나(crates/gpu-gates/src/bin/gate_pN.rs).
# 참조는 bloomery_gpu_gates(gguf 디퀀트 + f64 내적), 밴드는 KERNEL_BAND = 1e-5. 정확성 실행이고 측정이 아니다.
gate-gpu-p1:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-p1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_p1 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_p1'

gate-gpu-p2:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-p2 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_p2 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_p2'

gate-gpu-p3:
    ./tools/box.sh 'bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features gpu --bin gate_p3 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_p3 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_p3'

gate-gpu-p4:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-p4 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_p4 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_p4'

gate-gpu-p5:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_p5 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_p5'

gate-gpu-p6:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_p6 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_p6'

gate-gpu-p9:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-p9 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_p9 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_p9'

# B6: q4k_gemv_sel — 슬롯마다 그 expert 하나로 돈 q4k_gemv와 비트 동일, 범위 밖 id는 슬롯을 건드리지 않는다.
gate-gpu-q4k-sel:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_q4k_sel && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_q4k_sel'

# 모델 없는 K-quant expert 계열(bloomery_gpu::kquant): Q5_K `_sel` down과 gate·up(act 런타임 인자)을 합성 스택에서
# f64 참조의 밴드, 슬롯·m열·폴트·act 절로 보고, 같은 워크의 Q4_K 형제가 q4k_gemv_sel과 비트 동일한지 본다. relu² 전문가 카드 레그의
# 양자화기 둘(열 복제와 relu² 접힘)이 Lightning 형상에서 호스트 규칙과 비트 동일한지도 본다(절 13). 모델 파일 없음.
gate-gpu-kquant:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_kquant && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_kquant'

# 두 단계 후보 선택(bloomery_gpu::cand, V4.1 후보 마스크의 커널 넷)을 모델 없이 합성 점수로 호스트 규칙과 비트 대조한다: 블록 키,
# 참조 select_candidate_blocks의 선택(핀, 동점은 낮은 블록, ±0 동점), 경계 이하 무작업, 압축·히스토그램·카운트 뷰, remap, 폴트, 캡처 재생.
gate-gpu-cand:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_cand && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_cand'

# Qwen3.8의 gated-residual hyper-connection(bloomery_gpu::hc_gated)을 모델 없이 파일 모양(4×2560, rank 320)의 합성
# 입력으로 본다: f64 규칙의 밴드, 단계마다 카드 규칙과 비트 동일, 8열과 1열, combine·init, 이름 붙은 거부, 폴트, 로컬 depot,
# 가중치를 기다림보다 먼저 부르는 형식(MixForm::Ahead)과 그렇지 않은 형식의 비트 동일(1~8열, 그래프로 묶은 네 mix 포함).
gate-gpu-hc-gated:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_hc_gated && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_hc_gated'

# The Mamba-2 decode step (bloomery_gpu::mamba2: conv ring, bias, SiLU, scan at state 128, D, z gate, grouped norm — one fused launch) against the
# host twin model::mamba2::step_token, with no model file, at the 4B widths: bit for bit where the device library is not asked for a value libm
# gives differently, within the derived band where it is; state 96/256 refused by name, the non-finite-y fault, eager = captured replay.
gate-gpu-mamba2:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_mamba2 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mamba2'

# The chunked SSD prompt scan (bloomery_gpu::mamba2_ssd: one launch per pass, f16 tensor-core products, f32 sums) against an f64 twin of the
# scan rule and beside the engine's f32 pass, at the Bolt widths with no model file: every y and the final state within the derived f16 bound
# (1 to 2048 tokens, two passes in a row), bit-identical reruns, the non-finite fault and its reach, named refusals, no local depot.
gate-gpu-mamba2-ssd:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_mamba2_ssd && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mamba2_ssd'

# NVFP4 dense gemv (bloomery_gpu::mxfp4, Nvfp4Kernels) at Bolt's ssm_in / ssm_out shapes, synthetic tensors loaded through
# Weights::load_where and run through site::kgemv: every output written, within the derived band of the host dequant
# times the tensor's scale, bit for bit the host rule; the load's refusals by name. The routed pair (bloomery_gpu::mxfp4_sel)
# at Qwen3.8's widths on stacks with a scale an expert, loaded on a plan row's card experts: the same clauses, ids past the
# stack raised by name. `gate_nvfp4 --bench-kernels` prices the dense gemv and the routed pair.
gate-gpu-nvfp4:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_nvfp4 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_nvfp4'

# MXFP8 dense gemv and wide tile (bloomery_gpu::q8f32, Gemm32Kernels) at attn_q_b / attn_output / ssm_f_b shapes of a 4,096-wide model,
# synthetic tensors loaded through Weights::load_where: every output written, within the derived band of the host dequant, bit for
# bit the host walk; the Q8_0 site gemv and the F32 tile bit for bit their rules; every kernel over six-bit words bit for bit its
# eight-bit twin on the same codes; the load's refusals by name.
# `gate_mxfp8 --bench-kernels` prices the gemv beside Q8_0.
gate-gpu-mxfp8:
    ./tools/box.sh 'bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features gpu --bin gate_mxfp8 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_mxfp8 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mxfp8'

# The bulk prompt's products (bloomery_gpu::gemm::bulk): a chunk's MXFP8 rows, the dense W8A8 product and the grouped expert
# products over them on synthetic planes — the form against the host quantizer, exact and random products against the host's sums,
# partial tiles, BF16 cells, non-finite rows, refusals by name. `gate_bulk --bench-kernels` prices the dense launches under the lease.
gate-gpu-bulk:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_bulk && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_bulk'

# BF16 weights in their words (bloomery_gpu::q8f32's bf16 gemv, row list and tile, the head, q38's embedding lookup) on
# synthetic tensors loaded through the placed path: every output written, within the derived band, bit for bit the F32
# rule over the widened values and the F32 site's outputs; the Q8_0 head and embedding bit for bit their rules.
gate-gpu-bf16:
    ./tools/box.sh 'bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features gpu --bin gate_bf16 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_bf16 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_bf16'

# nemotron_h (Nemotron 3 Nano 4B Q4_K_M) end-to-end gate, one card: the captured step's entries against the layer kinds the header derives
# (the scans, the squared ReLUs, the group-5 flash passes, the appends, the Q5_0 embedding row; no group-8 flash entry, no host node), eager =
# captured replay bit for bit over 16 tokens, reset rewinds the ids and the logits bits, the scan state carries (layer 0 nonzero, the last
# token's logits differ from the token alone), the fault word clean. A step that raises the fault word fails the clause naming it. Against
# mainline's last-position logits (ref-nemotron-logits, `just dump-ref-nemotron`): the body's argmax is the set's on every prompt, and
# each prompt's cosine keeps the floor with the same top-5 ids; the max |delta| and cosine print per prompt. A set the box lacks fails by name.
# Real tier only: the set is the real file's and the Nano has no fixture twin of it, so the fixture tier defers the gate by name.
gate-gpu-nemotron-e2e:
    BLOOMERY_MODEL=nemotron_h ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-nemotron-e2e && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_nemotron_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_nemotron_e2e'

# nemotron_h_moe (Nemotron 3.5 Bolt) end-to-end gate, one card, on the fixture tier's four layers (or the real file's eighty-eight
# under the real tier): the captured step's entries against the layer kinds the header derives (the group-16 attention, the MoE
# layers' routers at their own counts and the four iq2_xxs_gemv_sel a MoE layer), eager = replay, reset rewinds, the scan state
# carries; in the fixture tier mainline's set (fx_ref-nemotron-moe-logits): the cosine floor, the argmax above the band and
# each MoE layer's kept experts on every prompt.
gate-gpu-nemotron-h-moe-e2e:
    BLOOMERY_MODEL=nemotron_h_moe ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_nemotron_h_moe_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_nemotron_h_moe_e2e'

# Muse Spark Open's end-to-end gate (gate_musespark_e2e's doc). Fixture tier: the whole decode chain of the fixture's four
# layers (pattern [T,F,T,T], so layers 0→1 and 1→2 are the SWA→full transitions) against mainline's node dumps
# (BLOOMERY_TIER=fixture just dump-ref-musespark writes fx_ref_musespark_{a,b,c,e} first): the structure clause's entries, eager =
# replay, reset rewinds, the K/V rows carry, a NaN router lane raises the fault word, moe_is_its_rule, then every compared node
# at every layer and position within the bands, set e's positions past the 2,048 window, the greedy continuation's argmax above
# the band, and the placed arms (card, mid, host: the card arm bit-identical to the whole-card load, layer 0 of the first token
# near it on the other two). Real tier: the real file as the placed load of the gate plan (the 3090's bytes on the card in
# view, nearly every routed expert on the host tier: ~204e9 host bytes, alone), the same own-contract clauses, the three oracle
# clauses against ref_musespark_{a,b,c,e} (just dump-ref-musespark) and the host-only arm. Wall [derived]: 8-10 min.
[group('solo-real')]
gate-gpu-musespark-e2e:
    BLOOMERY_MODEL=muse-spark ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_musespark_e2e && BLOOMERY_GATE_BOUND=1800 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_musespark_e2e'

# Mistral Large 4's end-to-end gate (gate_mistrallarge4_e2e's doc): the placed load of the gate plan (the
# gate card's bytes, the routed experts the card does not hold on the host tier). Fixture tier: the whole
# one-token decode chain of the fixture's five layers (dense lead, roped full indexer, roped shared indexer,
# NoPE owner, NoPE reader of the owner's cache) under a half-experts budget, so both legs run, against
# mainline's node dumps (BLOOMERY_TIER=fixture just dump-ref-mistrallarge4 writes fx_ref_mistrallarge4e128_{a,b}
# first): the structure clause's entries by layer kind, eager = replay, reset rewinds, the cache rows carry, a
# NaN router lane raises the fault word, the selection rule at every position past the fixture's top-k 16,
# every compared node at every layer and position within the bands, and the greedy 32 of both sets above the
# band. Real tier: the same chain on the file in view (~209e9 host bytes, alone) against its family's sets
# (ref_mistrallarge4_{a,b,d3k_scores} or ref_mistrallarge4_mix256g_{a,b,d3k}; `just dump-ref-mistrallarge4 d3k-scores` writes
# the UD-IQ1_S file's deep set) at the real tier's bands, the deep set's clause (nodes_near_mainlines_deep) walking its 3,000 prefill ids on the
# engine's own layers and reading the selection rule at every position past the indexer's top-k 2,048 and every layer
# at the step on its last id. Wall [derived: the fixture loads in under a minute, ~900 eager steps of five layers, 10-15
# min; the real file's load 1-5 min, then ~1,500 steps of 75-95 ms and the per-layer reads, 10-20 min, and the deep
# clause's ~3,000 steps at the same step cost, 3.4-4.3 min, plus ~1,000 selection reads of ~15 ms, ~15 s].
[group('solo-real')]
gate-gpu-mistrallarge4-e2e:
    BLOOMERY_MODEL=mistral-large4 ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistrallarge4 --release --bin gate_mistrallarge4_e2e && BLOOMERY_GATE_BOUND=1800 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistrallarge4_e2e'

# Mistral Large 4's load gate (gate_mistrallarge4_load's doc): the body's placed load of the gate plan proven against its
# plan — every routed expert in one place and the stack bytes the file's, each segment on the card resident at the plan's
# buffers and nothing else, the sampled routed layers' first n_l experts, norms and routers the file's bytes, the slot map
# the ids' prefix with no row for the dense lead, the load inside the plan. Fixture tier: the fixture's card under a
# half-experts budget. Real tier: ~209e9 host bytes, alone. Wall [derived: the fixture under a minute; the real file's
# load 1-5 min].
[group('solo-real')]
gate-gpu-mistrallarge4-load:
    BLOOMERY_MODEL=mistral-large4 ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistrallarge4 --release --bin gate_mistrallarge4_load && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistrallarge4_load'

# Mistral Large 4's DSpark draft (gate_mistrallarge4_dspark's doc): the draft's load against its file's statement, its
# first proposal on each of the set's 32 prompts against upstream llama.cpp's (the set of refset's
# lcpp-dspark-mistrallarge4 family, tools/ref/dump-ml4-dspark.sh), and the acceptance as a reading. Real tier only: the
# set is upstream's run on the real target and draft. The draft's card holds its 2.2e9 weight bytes and the target's
# 1.0e9-byte output; the target's other tensors are not loaded. Wall [derived: the load under a minute, 32 prompts'
# appends and proposals in seconds].
gate-gpu-mistrallarge4-dspark:
    BLOOMERY_MODEL=mistral-large4 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-mistrallarge4-dspark && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistrallarge4 --release --bin gate_mistrallarge4_dspark && . tools/ref/ref-paths.sh && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistrallarge4_dspark --draft "$DSPARK"'

# Mistral Large 4's DSpark oracle tree: llama.cpp at 785322d17 (graph_mistral_large4 in src/models/dflash.cpp) with
# tools/ref/ml4-dspark-dump.patch, the CUDA build, in /home/user/llama.cpp-ml4dspark, by the Qwen tree's script
# (tools/ref/qvis/build-lcpp-qvis.sh) with the pin, tree, sentinel directory, patch and targets by environment; detached,
# pid, log and rc under /root/lcpp-ml4dspark.
build-ml4-dspark-lcpp:
    BLOOMERY_BOX_ENV='LCPP_BUILD_PIN=785322d17f2d51e5185cf996a1f4e46d87640841 LCPP_BUILD_TREE=/home/user/llama.cpp-ml4dspark LCPP_BUILD_DIR=/root/lcpp-ml4dspark LCPP_BUILD_PATCH=tools/ref/ml4-dspark-dump.patch LCPP_BUILD_TARGETS=llama,mtmd,llama-common,llama-speculative-simple' ./tools/box.sh '[ "$(id -u)" = 0 ] || { echo "build-ml4-dspark-lcpp: this recipe requires root on the box (/root/lcpp-ml4dspark and /home/user)" >&2; exit 2; }; setsid -f bash tools/ref/qvis/build-lcpp-qvis.sh </dev/null >/dev/null 2>&1'

# The set gate-gpu-mistrallarge4-dspark reads (tools/ref/dump-ml4-dspark.sh): upstream's draft on each prompt of
# tools/ref/ml4-dspark-prompts.txt into $BLOOMERY_DATA/ref-draft/ml4_dspark.
dump-ml4-dspark:
    BLOOMERY_MODEL=mistral-large4 BLOOMERY_CARD=both ./tools/box.sh 'bash tools/ref/dump-ml4-dspark.sh'

# Mistral Large 4's prompt batch gate (gate_mistrallarge4_prefill's doc): the batch against the one-token steps at P = 1, 7,
# 16, 17, 40, 512, 513 and 529 ids (the fixture's top-k 16 and the unit's 512 on both sides) — layer 0's output within the
# ceiling, the store list and the position, the step after the prompt, group 2 bit for bit against group 1 at 529 — and the
# body's own clauses: each full layer's list the rule's top-k of the batch's own scores, layer 0's scores and layers 0 and
# 1's store rows near the steps', the logits row the head's own projection under the file's softcap. Every clause is a
# self-consistency clause, so both tiers run them all. Fixture tier: the fixture's five layers under a half-experts budget;
# real tier: the gate plan, alone (~209e9 host bytes). Wall [derived: ~3,800 eager steps and ~20 prompt calls; the fixture
# 5-15 min; the real file's load 1-5 min, the steps at 75-95 ms 5-6 min, the prompt calls ~3 min: 10-15 min].
[group('solo-real')]
gate-gpu-mistrallarge4-prefill:
    BLOOMERY_MODEL=mistral-large4 ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistrallarge4 --release --bin gate_mistrallarge4_prefill && BLOOMERY_GATE_BOUND=1800 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistrallarge4_prefill'

# Mistral Large 4's verify gate (gate_mistrallarge4_verify's doc): the body's pass of two rows through Session's Verify on the
# placed load of the gate plan — each row's id and logits the plain steps' bit for bit at prompts of 1, 17 and 513 ids, a
# commit of one or both rows leaving the plain run's ids, logits and store rows, every host layer served once a row, the
# feature tap's rows (the rows entering layer 1, the middle layer and the last layer's output) of a verify's two rows the plain
# steps' bit for bit at prompts of 1 and 17 ids, a tapped prompt call of 17 and 513 ids the plain call's bits with the window's
# rows handed over once each in order, and a lookup draft's 64 tokens the plain run's on three prompts — graph and eager.
# Every clause is a self-consistency clause, so both tiers run them all, the tap attached for all of them. Fixture tier: the
# fixture's five layers under a half-experts budget; real tier: the gate plan, alone (~209e9 host bytes). Wall [derived: ~1,000
# steps and ~40 prompt calls; the fixture's steps at the prefill gate's 0.1-0.2 s, 3-5 min with its load; the real file's load
# 1-5 min, the steps at 75-95 ms ~1.5 min, the 513-id prompts under a minute and a half: 4-9 min].
[group('solo-real')]
gate-gpu-mistrallarge4-verify:
    BLOOMERY_MODEL=mistral-large4 ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistrallarge4 --release --bin gate_mistrallarge4_verify && BLOOMERY_GATE_BOUND=1800 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistrallarge4_verify'

# Mistral Large 4 on plan (b′) (gate_mistrallarge4_twocard's doc): the stage on the A6000 and the expert tier on the 3090 against
# the same plan with every tier segment moved onto the stage card (the A6000 alone, no tier code), both planned under one card
# budget the gate sets, on a fixed walk whose routing is checked to reach every tier layer: the load's tier on the 3090 holding
# the plan's experts by layer, the walk run eager and as the captured step graph's replays reading the reference's ids and
# logits bit for bit, and every tier layer sent a routed slot. Every clause is a self-consistency clause, so the fixture
# tier runs them all (the stage keeps half of the fixture's routed expert bytes, the tier the other half). Both cards in
# view (BLOOMERY_CARD=both: both gate locks, alone in a batch), two loads of the model in turn under the big-load lock the
# V4.1 loads take. Predicted wall [derived: gate-gpu-mistrallarge4-e2e's fixture loads in under
# a minute and its real file's load 1-5 min, a decode step 75-95 ms on the real file]: the fixture tier two loads of under a
# minute each and three walks of 80 steps of five layers, 1-3 min; the real tier two loads of 1-5 min each and three walks of
# 80 steps, 5-15 min; the bound is 1800 s.
# Group solo, reason r2 (both cards: the plan (b′) holds the stage on the A6000 and the tier on the 3090 at once): a
# fixture-tier run keeps it, so it stays `solo`, not `solo-real`.
[group('solo')]
[group('v41-load')]
gate-gpu-mistrallarge4-twocard:
    BLOOMERY_MODEL=mistral-large4 BLOOMERY_CARD=both ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistrallarge4 --release --bin gate_mistrallarge4_twocard && BLOOMERY_GATE_BOUND=1800 bash tools/gpu-gate.sh gate_mistrallarge4_twocard'

# Mistral Large 4's expert tier on a node (gate_mistrallarge4_twocard's `--node` arm, the node arm of its doc): the clauses node_load,
# node_step_bits and node_tier_sent. The plan (b′) the gate sets under one card budget, its one expert tier opened on a loopback
# tier_server (built here with the `mistrallarge4` feature, beside the gate, with deepseek41 and flint: the one feature set every
# recipe builds it with) through BLOOMERY_TIER_NODES, against the same plan with every tier segment on the stage card and no node
# lever: the load's tier on the node holding the plan's experts by layer, the walk run eager and as the captured step graph's
# replays reading the no-node load's ids and logits bit for bit, and every tier layer sent a routed slot. The two loads are two
# runs of the gate binary (`--union`, `--node0`), each a process of its own, since the node lever is read at every load. One card
# in view is enough: the tier node's card is the stage's own, so the plan's card budget splits the device. Every clause is a
# self-consistency clause, so the fixture tier runs them all (the stage keeps half of the fixture's routed expert bytes, the node
# the other half). Under the big-load lock the V4.1 loads take. Predicted wall [derived: the fixture load of gate-gpu-mistrallarge4-
# twocard's reference under a minute; the first measured fixture run of this arm 3-4 s once the lock is held]: the fixture tier a
# minute at most with the build cached; the real tier two loads of 1-5 min each, the node's tier open and three walks of 80 steps at
# 75-95 ms, 5-15 min [unmeasured: the real file is not run in the round that adds this arm]; the bound is 1800 s.
# Group solo-real, reason r1 (the whole host set under the big-load lock on the real tier, the fixture's on a fixture; not both
# cards, no host-memory pin): alone in the real tier, balanced in the fixture tier.
[group('solo-real')]
[group('v41-load')]
gate-gpu-mistrallarge4-node:
    BLOOMERY_MODEL=mistral-large4 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistrallarge4 --release --bin gate_mistrallarge4_twocard && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu,deepseek41,flint,mistrallarge4 --release --bin tier_server && BLOOMERY_GATE_BOUND=1800 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistrallarge4_twocard --node'

# Mistral Large 4's prompt-call host streaming (gate_mistrallarge4_xstream's doc, `BLOOMERY_XSTREAM`): two placed loads under a
# residency machine. Plan (a) (the A6000 alone) with the stream's ring in the plan's prompt reserve: a 1,024-id prompt (one walk of
# the default group's two units of 512 rows) from a reset, `off`, `split` twice and `admit`, then 8 greedy steps each: the stream
# starts, the records and counts agree with the serve's left-out slots, the two split runs repeat bit for bit, the split run's
# ids are the unstreamed run's (or part at a near tie), admit opens a call at the floor and none below it. Plan (b′) (the A6000
# stage, the 3090 an expert tier): `split` is refused by name beside the tier, `admit` runs. Every clause is a self-consistency
# clause, so the fixture tier runs them all (the stage keeps half of the fixture's routed expert bytes). Both cards in view
# (BLOOMERY_CARD=both: both gate locks, alone in a batch), two loads of the model in turn under the big-load lock the V4.1 loads
# take. Predicted wall [derived: gate-gpu-mistrallarge4-e2e's fixture loads in under a minute and its real file's load 1-5 min;
# a 1,024-id prompt on the real file 19-32 s unstreamed and 6-7 s split]: the fixture tier two loads of under a minute each and
# ten short runs, 3-6 min; the real tier two loads of 3-8 min each and nine runs of 10-40 s, 12-20 min; the bound is 2400 s.
# Group solo, reason r2 (both cards: plan (b′) holds the stage on the A6000 and the tier on the 3090 at once): a fixture-tier
# run keeps it, so it stays `solo`, not `solo-real`.
[group('solo')]
[group('v41-load')]
gate-gpu-mistrallarge4-xstream:
    BLOOMERY_MODEL=mistral-large4 BLOOMERY_CARD=both ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistrallarge4 --release --bin gate_mistrallarge4_xstream && BLOOMERY_GATE_BOUND=2400 bash tools/gpu-gate.sh gate_mistrallarge4_xstream'

# The Mistral Large 4 seat of bloomery-serve (gate_mistrallarge4_serve's doc): the seat plans its slots (a round of several is a select and a step
# each), plans the expert tier card where two cards are in view, honours BLOOMERY_RESIDENCY (a set word as given, the serving word resolved by the
# plan unset, off on gate), BLOOMERY_XSTREAM (the ring planned out of the expert budget, the word resolved by the common rule at the open) and
# BLOOMERY_PREFILL_GROUP (the load record names the group the body holds), holds --mmproj to its file before the plan, loads the file at the
# context it was asked for, answers a chat turn with its reasoning split at the file's [THINK] tags, keeps each slot's rows apart, restores a slot
# file bit for bit, parses a tool call by the file's template (the real tier's, Tag::FileBound) and serves an image request when the box holds the
# Pixtral projector. Two loads of the whole model, one after the other, under the big-load lock the V4.1 loads take, on the card the gate lock
# grants. A prompt, an image's rows among its ids, is fed in batches of rows through the common walk: a unit of up to 512 rows reads each host
# expert it routes to once a layer, so a prompt costs its ids times the decode step's 70 ms up to one unit's 8.5 to 14 s [derived: ml4r5f's
# pp512 band of 36 to 60 tok/s on plan (a)]; the 271-row image takes one unit, where the steps took it 19 to 20 s. Predicted wall [derived:
# gate-gpu-mistrallarge4-twocard's loads, 40-80 s for the 233 GB set at 3-6 GB/s from the root drive, and prompts that cost no more than the steps
# they replaced]: the fixture tier about 2 min; the real tier about 11 min (two loads of about 3 min each, the shared clauses' prompts and answers
# at 70 ms a step, the slot clauses' eight-token answers, a tool call of at most 192 tokens, the 271-row image 9 to 14 s); the bound is 1800 s.
# The one-slot server runs the residency default, which holds the host set and the churn pool: the host need is the residency row's.
# With the DSpark draft file in place (the profile's DSPARK, the real tier only) the gate also plans the draft's card bytes before the
# context's fit and serves one more server under BLOOMERY_DRAFT=dspark at the default context (about a minute more [derived: three
# plans, one load of 10 to 15 s and a short completion]).
[group('solo-real')]
[group('v41-load')]
gate-gpu-mistrallarge4-serve:
    BLOOMERY_MODEL=mistral-large4 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_mistrallarge4_serve && D=target/mistrallarge4-serve-gate && rm -rf $D && mkdir -p $D && M=/models/Mistral-Large-4-1T-A52B-UD-IQ1_S/mmproj-BF16.gguf && if test -f $M; then P="--mmproj $M"; else P=""; fi && . tools/ref/ref-paths.sh && if test -f "$DSPARK"; then P="$P --draft $DSPARK"; fi && BLOOMERY_GATE_BOUND=1800 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistrallarge4_serve --dir $D $P'

# Mistral Large 4's adaptive expert residency (gate_mistrallarge4_residency's doc, `BLOOMERY_RESIDENCY`): three placed loads in turn.
# Plan (a) (the A6000 alone) under `off` and under the word the unset rule resolves on its plan (`mid-p0-s1` where the plan has room),
# plan (b′) (the A6000 the stage, the 3090 an expert tier) under the rule's word on its plan. A history is a 6-id prompt call then 192
# greedy steps in 4 windows of 48 from a reset and the residency's seed: the boundaries end none, the prompt call and each step, the
# history twice is the same bit for bit (and in the real tier lands flips), the reset restores the seed, the `mid` ids are the `off`
# ids (or part at a near tie), the expert tier's slot map stays, and each window's `tier census` record counts the steps' picks and
# prints the hit rate beside the plan's share at uniform routing. The real tier adds the same history over the first 4,096 prose ids on
# each `mid` load, and reads its prose ids from $BLOOMERY_DATA/mistrallarge4/corpus-prose.ids, one decimal id a line, made once on the
# box with the mainline tree's tokenizer on the oracle's prose text (not run yet): `D=$BLOOMERY_DATA; mkdir -p $D/mistrallarge4 &&
# CUDA_VISIBLE_DEVICES= /home/user/llama.cpp-ml4/build/bin/llama-tokenize -m <shard 1 of the UD-IQ1_S file> -f $D/tokenizer-qwen3moe/prose.txt
# --ids --log-disable --no-bos --no-parse-special | tr -d '[] ' | tr ',' '\n' | grep -v '^$' > $D/mistrallarge4/corpus-prose.ids` (the
# vocabulary load is under a second, the text a few hundred KB; the file needs 4,096 ids at least). Every clause but the depth run is a
# self-consistency clause, so the fixture tier runs them (the stage keeps half of the fixture's routed expert bytes). Both cards in view
# (BLOOMERY_CARD=both: both gate locks, alone in a batch), three loads of the model in turn under the big-load lock the V4.1 loads take.
# Predicted wall [derived: gate-gpu-mistrallarge4-xstream's loads, 3-8 min each in the real tier, and 48 steps a window at the plan's
# 56-85 ms a step]: the fixture tier three loads of under a minute each and four short histories, 3-7 min; the real tier three loads of
# 3-8 min, four histories of 192 steps (11-16 s each) and two 4,096-id prompts (64-132 s each), 14-32 min; the bound is 2700 s.
# Group solo, reason r2 (plan (b′) holds the stage on the A6000 and the tier on the 3090 at once): a fixture-tier run keeps it, so it
# stays `solo`, not `solo-real`.
[group('solo')]
[group('v41-load')]
gate-gpu-mistrallarge4-residency:
    BLOOMERY_MODEL=mistral-large4 BLOOMERY_CARD=both ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistrallarge4 --release --bin gate_mistrallarge4_residency && BLOOMERY_GATE_BOUND=2700 bash tools/gpu-gate.sh gate_mistrallarge4_residency'

# Muse Spark Open's prompt batch gate (gate_musespark_prefill's doc): the batch against the one-token steps over prompt lengths
# spanning the 2048 window, in the logits row, layer 0's output and the stores, then a step after the batch; passes of 7 rows
# against the load's bit for bit; every layer alone on the steps' own input within the band. Fixture tier: the whole-card and
# the half-budget placed arms; real tier: the gate plan, alone (~204e9 host bytes). Wall [derived]: ~15 min fixture, 26-32 min
# real.
[group('solo-real')]
gate-gpu-musespark-prefill:
    BLOOMERY_MODEL=muse-spark ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_musespark_prefill && BLOOMERY_GATE_BOUND=2400 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_musespark_prefill'

# Muse Spark Open on plan (b′) (gate_musespark_prefill's doc, its two-card arm, `--two-card`): the A6000 the stage card, the 3090
# the expert tier, the host the rest, under one card budget. The load's tier on the 3090 as planned, 16 steps eager = replay, the
# first token's layers and a two-pass prompt's last row within 1e-3 of the union on the A6000 alone (opened first and released),
# then the common prompt clauses on the two cards with the tier serving their batches; then the seat's gate (gate_musespark_serve)
# with both cards in view: `--place bp` plans the tier card, `--place` unset takes bp exactly when its plan puts the family's
# break-even (845 experts) on the tier, and the server loads and answers.
# Fixture tier: half the experts on each card. Real tier: ~2 GiB of experts on the stage, the 3090's room on the tier, the rest on
# the host, alone. Wall [derived]: the prefill gate's one arm plus two loads and the seat's gate, ~10 min fixture, 30-40 min real.
[group('solo')]
[group('v41-load')]
gate-gpu-musespark-twocard:
    BLOOMERY_MODEL=muse-spark BLOOMERY_CARD=both ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_musespark_prefill && BLOOMERY_GATE_BOUND=2400 bash tools/gpu-gate.sh gate_musespark_prefill --two-card && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_musespark_serve && D=target/musespark-serve-twocard && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=1800 bash tools/gpu-gate.sh gate_musespark_serve --dir $D'

# Muse Spark Open with its expert tier on a node (gate_musespark_prefill's doc, its node arm, `--node`): a `tier_server` the gate starts on this
# machine's card serves the tier (BLOOMERY_TIER_NODES, BLOOMERY_TIER_LINK=tcp, each process its own page), so one card in view is
# enough. The whole model on the card is read first and released (the no-node load); then plan (b′) opens at half the routed experts on
# the stage card and the rest on the node. The load's tier is on the node and holds the plan's experts by layer; 16 steps eager = replay;
# the first token's layers (each on the reference's input) within 1e-5 of the no-node load and the prompt's last rows (each layer alone
# as the batch) bit-equal to the host-tier load's (the batch's host serves a node's experts as it serves the host tier's); the node
# sent the prompt no batch service; the common prompt
# clauses then run on the node load with the node crossed by every tier layer; the node exits 0 once the load closed. Fixture-only
# (tools/ref/fixture-only.sh): the real file's plan puts experts on the host, so the no-node reference does not fit one card, and the
# arm leaves its clauses by name there. Predicted wall [derived: gate-gpu-musespark-twocard's fixture arm plus a loopback node]: ~5 min
# after a warm build; the bound is 1800 s.
gate-gpu-musespark-node:
    BLOOMERY_MODEL=muse-spark ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-musespark-node && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_musespark_prefill && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu,deepseek41,flint,mistrallarge4 --release --bin tier_server && BLOOMERY_GATE_BOUND=1800 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_musespark_prefill --node'

# Muse Spark Open's load gate (gate_musespark_load's doc): the body's placed load of the gate plan proven against its plan —
# every expert in one place and the stack bytes the file's, each segment on the card resident at the plan's buffers and nothing
# else, the routed stacks' first n_l experts and sampled norms the file's bytes, the slot map the ids' prefix, the load inside
# the plan. Fixture tier: the fixture's card under a half-experts budget. Real tier: ~204e9 host bytes, alone.
[group('solo-real')]
gate-gpu-musespark-load:
    BLOOMERY_MODEL=muse-spark ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_musespark_load && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_musespark_load'

# The Muse Spark seat of bloomery-serve (gate_musespark_serve's doc): the seat plans one slot, serves two that answer as each does alone, refuses a tier card, runs the common
# residency machine and plans the expert stream's ring by the common rule, loads the file at the context it was asked for and answers one chat turn
# with its reasoning split out of the recipient protocol and its turn ending at the model's own end token (the last two chat clauses are the real
# tier's, Tag::FileBound). Loads the whole model once, under the big-load
# lock the V4.1 loads take. Predicted wall [derived: gate-gpu-minimaxm3-serve's fixture rows, 50 to 53 s]: about 1 min on the fixture; the real file
# about 3 min (load 40 to 110 s, a 175-id prompt as steps at ~78 ms, the answer); the bound is 1800 s.
# The A6000 by box.sh's pick (`BLOOMERY_CARD=a6000`): `stream_ring_is_planned` needs the ring's plan to fit, and at the real file's
# context it takes 26,362,195,740 B, which the 3090's 25,073,352,704 B free cannot hold (the seat then plans without the ring, the unset
# plan equals `off`, and the clause prints the seat's `xstream ring:` line saying so). Group solo-real, so the real tier keeps it alone
# and the fixture tier fixes it to lane B, the A6000's.
[group('solo-real')]
[group('v41-load')]
gate-gpu-musespark-serve:
    BLOOMERY_MODEL=muse-spark BLOOMERY_CARD=a6000 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_musespark_serve && D=target/musespark-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=1800 bash tools/gpu-gate.sh gate_musespark_serve --dir $D'


# Solar-Open2-250B end-to-end gate (gate_solar2_e2e's doc): the 36 KDA layers (beta = 2 sigmoid, softplus decay) and 12 NoPE gated GQA
# layers with their 320-expert routed blocks, one prompt a step, against the PAI tree's CPU dump of the same file (refset family
# pai-solar2, `just dump-ref-solar2`): every layer's output at the last position within the relative ceiling, in the real tier the 40 top
# logprobs of each of four prompts within the band derived from the family's sigma with the argmax PAI's or a named tie, and PAI's
# 64 greedy tokens of three prompts teacher-forced with the clear-margin disagreements within the pin derived from their margins. The
# fixture tier runs the self-consistency clauses and the layer outputs against the `fx_` sets and leaves the logprob and greedy
# clauses to the real tier by name. Loads the whole model once: alone in a batch in the real tier, under the big-load lock.
[group('solo-real')]
[group('v41-load')]
gate-gpu-solar2-e2e:
    BLOOMERY_MODEL=solar-open2 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features solar2 --release --bin gate_solar2_e2e && BLOOMERY_GATE_BOUND=1200 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_solar2_e2e'

# Solar-Open2-250B prefill gate (gate_solar2_prefill's doc): the prompt batch is the steps within the error model's band — the last
# logits row and the step after a prompt by z against the logit sigma, every layer's output under the two-implementation ceilings,
# the stores' list — at P = 1, 7, 512 and 513 ids; the group clauses are bit for bit. Every clause is a self-consistency clause, so
# the fixture tier runs them all on the fixture's four layers.
[group('solo-real')]
[group('v41-load')]
gate-gpu-solar2-prefill:
    BLOOMERY_MODEL=solar-open2 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features solar2 --release --bin gate_solar2_prefill && BLOOMERY_GATE_BOUND=1200 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_solar2_prefill'

# Solar-Open2-250B on plan (b′) (gate_solar2_twocard's doc): the stage on the A6000 and the expert tier on the 3090 against the same
# plan with every tier segment moved onto the stage card (the A6000 alone, no tier code), both planned under one card budget the gate
# sets, on a fixed walk whose routing is checked to reach every tier layer: the step leg's tokens and logits rows, the prompt call's
# token and logits row, the group leg's call at groups of two against groups of one, and the stage graph's node count. Every clause is
# a self-consistency clause, so the fixture tier runs them all (the fixture's header budget puts about half of each card-eligible
# layer's experts on a card). Both cards in view (BLOOMERY_CARD=both: both gate locks, alone in a batch), two loads of the model in
# turn under the big-load lock the V4.1 loads take. Predicted wall [derived: gate-gpu-solar2-e2e's loads measured 9 to 28 s warm, a
# decode step about 41 ms; glm5next-twocard at the fixture tier is 49 s median]: two loads of 10 to 60 s, the step leg's 80 steps about
# 3 s, the call leg 512 ids and the group leg 2 x 1024 ids a few seconds each: 40 s to 3 min warm after a warm build; the bound is
# 1200 s.
[group('solo')]
[group('v41-load')]
gate-gpu-solar2-twocard:
    BLOOMERY_MODEL=solar-open2 BLOOMERY_CARD=both ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features solar2 --release --bin gate_solar2_twocard && BLOOMERY_GATE_BOUND=1200 bash tools/gpu-gate.sh gate_solar2_twocard'

# The Solar-Open2 seat of `bloomery-serve` (gate_solar2_serve's doc): `--parallel 2` refused by name before any plan, one server at
# --ctx 4096 loading the file and listening (its `load` and `listening` records name the architecture, one slot, the file's layers and
# the context), and one chat turn at temperature 0 with a reasoning budget of 16 answered with reasoning and content both, split at the
# model's own `<|think:start|>` / `<|think:end|>` (the seat reads the pair from the model's description), neither tag left in either.
# Loads the whole model once, under the big-load lock the V4.1 loads take. Predicted wall [derived: gate-gpu-solar2-e2e's loads measured
# 9 to 28 s warm, a decode step about 41 ms]: one `--plan` refusal of about 1 s, the load 9 to 28 s warm (up to about 3 min cold, 151.8 GB
# at 1 to 3 GB/s from the drive), the chat's prompt call about 2 s and its 64 steps about 2.6 s: 15 to 40 s warm after a warm build;
# the bound is 600 s. Measured on the A6000, the page cache warm: 24 s on a start whose GPU code was cached (the load record 16.9 s,
# listening at 18.1 s), 49 s on the first start of a new binary (the load record 22.9 s, listening at 39.8 s: the 15.7 s outside the
# load record, against 1.2 s on the second start, is not decomposed; the start note names a first start's GPU code compile); the lock
# waits are the gate runner's and are in neither.
[group('solo-real')]
[group('v41-load')]
gate-gpu-solar2-serve:
    BLOOMERY_MODEL=solar-open2 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_solar2_serve && D=target/solar2-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=600 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_solar2_serve --dir $D'

# The nemotron seat of bloomery-serve on Nemotron 3 Nano 4B Q4_K_M (gate_nemotron_serve's doc): `--plan` with no flag names its
# default context (the ladder's rung, held by the ctx line and the rung above refused) and exits before any load; two
# slots answer as each does alone (the shared slot clauses, two more loads); one server with no flag listens at the context its ctx line named, answers
# /completion at temperature 0 with the ids NemotronHModel gives stepped directly on the same ids (prose, and the chat turn the
# server's template renders), serves that turn on /v1/chat/completions (usage counts its ids), resends an edited prompt as a
# fresh run that keeps nothing and an extended one that keeps the held positions, and, for each of five pairs of prompts (one
# call, one call off the scan's chunk grid, and three of a prompt cut at its message starts), restarts the second from the
# standing checkpoint at or below what it shares (the call's end, or a message start) with the session's run of the same split
# bit for bit in its ids and logits, the Nano's and the chunk-aligned pair's equal to the whole prompt's. One card.
gate-gpu-nemotron-serve:
    BLOOMERY_MODEL=nemotron_h ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,vision,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_nemotron_serve && D=target/nemotron-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_nemotron_serve --dir $D'

# The same seat gate on the moe body (gate_nemotron_serve's doc, every clause one path over both
# bodies): the Bolt fixture under the fixture tier (nemotron_h_moe, the fixture's four layers, any
# card), the arch word and the layer count read from the file, the session's prompt call the body's
# batched `GpuModel::prefill` (several ids; one id is a step). One card.
gate-gpu-nemotron-h-moe-serve:
    BLOOMERY_TIER=fixture BLOOMERY_MODEL=nemotron_h_moe ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,vision,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_nemotron_serve && D=target/nemotron-h-moe-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_nemotron_serve --dir $D'

# The host seat of bloomery-serve on DeepSeek-V2-Lite (gate_host_serve's doc), with no card visible: the gate opens no card and
# takes no card lock, so it runs under tools/host-gate.sh, the lock-free runner. `--model host --plan` names the host stage, the
# ctx line and the need; `--parallel 2` and `--ctx` past the trained context are refused by name; `-ngl 0` and `-dev none` plan on
# the host seat with no model word while `-ngl <block_count>` keeps its refusal; one server with no model word listens at the ctx
# its load named and answers /completion with the ids bloomery-decode gives on the same ids (bit for bit) and ik's first argmax
# (the divergence set pinned empty); the Qwen3.6 file (its profile's, read on the box) ends 65 with the host coverage list.
# Real tier only: the deepseek2 family has no fixture file.
gate-host-serve:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-host-serve && q36=$(env -u BLOOMERY_REF_MODEL -u BLOOMERY_REF_MODEL_PROFILE BLOOMERY_MODEL=qwen35moe bash -c ". tools/ref/ref-paths.sh && printf %s \"\$MODEL\"") && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,vision,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_host_serve && D=target/host-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=1200 bash tools/host-gate.sh gate_host_serve --dir $D --qwen36 "$q36"'

# GLM-5.3-Flash 라우터(288개 중 8개, sigmoid, ×2.5 — `router::glm5next`)를 모델 없이 합성 입력으로 호스트 규칙과 맞춘다.
# 규칙마다 절이 하나다: logits·ids·weights·batch는 비트, scores는 sigmoid 밴드, ties·guard·fault·graph는 명시한 값.
gate-gpu-glm-router:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_glm5next_router && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm5next_router'

# IQ2_XXS·IQ2_XS·IQ3_XXS·IQ4_XS·Q2_K 행 코어(bloomery_gpu::iq): ref-synth 합성 행(gate-1-1이 덤프; IQ2_XXS는 시드 블록)을 q8_1
# 8열과 곱해 호스트 규칙과 비트 동일한지, ggml 디퀀트 × f32 기준 대비 유도 한계와 핀 안인지 본다. K = 4096과 꼬리가 남는
# K = 2304 두 형상, IQ2_XXS는 Bolt 공유 전문가(4096 → 5376, 5376 → 4096)도.
gate-gpu-iq:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_iq && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_iq'

# i-quant expert select entries (bloomery_gpu::iq_sel) over the file's own block word stream, on synthetic stacks
# (ref-synth + seeded IQ4_NL and IQ2_XXS): the IQ2_XS, IQ3_XXS and IQ4_XS gate·ups, the IQ4_NL down `_sel32`, the IQ2_XXS,
# IQ2_XS, IQ3_XXS and IQ4_XS downs over Q8Act (GLM UD-Q2_K_XL's) and IQ2_XXS's routed up and down at Nemotron 3.5 Bolt's shapes.
# Bit-equal to the host rule and the plane kernels, the f64 band and pins, the silu rule band, faults, NaN d, a wide
# activation, capture and named refusals. The IQ4_NL down `_sel32` also runs at Lightning's two shapes (K = 2688 and 1856, ten
# slots on a repeated column) for the relu² card leg's ungated up.
gate-gpu-iq-sel *ARGS:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_iq_sel && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_iq_sel {{ARGS}}'

# bloomery-quantize (the card's IQ1_S and IQ2_XXS quantizer, bloomery_gpu::iq_quant) as a process over seeded inputs: a two-shard set
# (metadata, order and copies the input's, the stacks' types the rules give, the host K-quant rule's trunk bytes, `--cpu` equal to the card, `--check` on
# and its mismatch named, a plan that lacks a tensor, Inf, NaN, negative-importance and uncovered-type refusals named with no file left).
# 2026-11-27: the comparisons with ggml moved to `just lab-iq-quant-ref` below with the reference trees gone (no live reference trees, 2026-11-24): the
# card's IQ1_S and IQ2_XXS bytes row for row against iq_quant_ref (linked to the K3.1 quantization tree's libggml-base) on MXFP4, F32, F16 and BF16
# sources, the host rule (gguf::iq_quant) on two rows of each, the set's stacks against ggml's bytes, and the K3 fixture's set equal to llama-quantize's
# alone byte for byte. No gate pins the card's IQ bytes against ggml's now; the unit tests of gguf::iq_quant (the host rule) and this gate's `--cpu` = card
# clause (the card against the host rule) pin them against themselves. Follow-up: freeze iq_quant_ref's outputs over the seeded row families and
# llama-quantize's output over the K3 fixture as stored sets (a refset family) and read them back here.
gate-gpu-iq-quant:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_iq_quant && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-quantize && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_iq_quant'

# gate-gpu-iq-quant's live part (`gate_iq_quant --ref`, which runs every clause of the gate and these besides): the card's IQ1_S and IQ2_XXS bytes (bloomery_gpu::iq_quant) against ggml's, iq_quant_ref linked to
# the K3.1 quantization tree's libggml-base (just build-iq-quant-ref), on MXFP4 rows over two experts and seven f32 cases, row for row, on F32, F16, BF16 and
# MXFP4 sources; the host rule (gguf::iq_quant) on two rows of each; bloomery-quantize over a two-shard set with the stacks ggml's on the card and with
# --cpu; and the K3 fixture's set, then the K3.1 quantization tree's llama-quantize, equal to llama-quantize alone, byte for byte (`gate_iq_quant --ref`, the
# bin's doc). A lab-* recipe: no landing selects it. Opens with one named refusal (tools/ref/need-tree.sh, rc 66) for a missing tree or oracle:
# `just build-k3-quant-tree` builds the tree, `just build-iq-quant-ref` the oracle.
lab-iq-quant-ref:
    ./tools/box.sh '. tools/ref/ref-paths.sh && bash tools/ref/need-tree.sh --check lab-iq-quant-ref K3QUANT "$K3QUANT/build/bin/llama-quantize" "just build-k3-quant-tree builds the tree" && bash tools/ref/need-tree.sh --check lab-iq-quant-ref iq_quant_ref "$BLOOMERY_DATA/bin/iq_quant_ref" "just build-iq-quant-ref builds the oracle" && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_iq_quant && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-quantize && K3Q_TREE=$K3QUANT BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_iq_quant --ref'


# bloomery-quantize's host side (crates/quantize, no card): the type-rule matcher on llama-quantize's K3.1 rule shapes, the
# finite scan of every source type, --check's row comparison, the plan's per-tensor decisions and refusals, the argument parser,
# and --resume over a synthetic split set (the kept shards, a foreign shard's refusal, a failure's partial), and --fit's
# selection, byte model and rules over a synthetic exaone-moe set (tests/fit.rs).
gate-quantize:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-quantize --lib --test check --test fit --test resolve --test rules --test resume --test stream && bash tools/quant-follow.sh --self-test'

# The host K-quant rules, the K3 fixture's whole file and the resolved plan against ggml itself: the only proof that the GGUFs we publish
# carry ggml's bytes. 2026-11-27: gate-quantize-oracle, gate-quantize-e2e and gate-quantize-plan became these lab recipes when no gate may read a live
# reference tree (no live reference trees, 2026-11-24): each runs a binary of the K3.1 quantization tree (and, for the oracle, `iq_quant_ref`), which
# the box does not keep. A lab-* recipe, so no landing selects it. Each opens with one named refusal (tools/ref/need-tree.sh, rc 66) naming the
# script that builds what is missing: `just build-k3-quant-tree`, `just build-iq-quant-ref`. Until ggml's outputs are frozen as a set (a refset family,
# per quant type and fixture), nothing pins these bytes in a gate; run a lab before a quantizer change ships a file.
# lab-quantize-oracle: the host K-quant rules (gguf::kquant: Q3_K, Q4_K, Q5_K, Q6_K, Q8_0) against iq_quant_ref's ggml bytes, with and without an
# importance matrix, row for row over seeded row families. No card; the box's cores.
lab-quantize-oracle:
    ./tools/box.sh '. tools/ref/ref-paths.sh && bash tools/ref/need-tree.sh --check lab-quantize-oracle K3QUANT "$K3QUANT/build/bin/llama-quantize" "just build-k3-quant-tree builds the tree" && bash tools/ref/need-tree.sh --check lab-quantize-oracle iq_quant_ref "$BLOOMERY_DATA/bin/iq_quant_ref" "just build-iq-quant-ref builds the oracle" && export BLOOMERY_DATA K3Q_TREE=$K3QUANT && bash tools/gate.sh --release -p bloomery-quantize --test hw_kquant_oracle -- --ignored --nocapture --test-threads=1'

# The K3 fixture end to end through the host writer (--cpu): bloomery-quantize's output equals llama-quantize's, whole file by sha256. No card; the
# box's cores.
lab-quantize-e2e:
    ./tools/box.sh '. tools/ref/ref-paths.sh && bash tools/ref/need-tree.sh --check lab-quantize-e2e K3QUANT "$K3QUANT/build/bin/llama-quantize" "just build-k3-quant-tree builds the tree" && bash tools/ref/need-tree.sh --check lab-quantize-e2e K3QUANT "$K3QUANT/build/bin/llama-gguf-split" "just build-k3-quant-tree builds the tree" && export BLOOMERY_DATA K3Q_TREE=$K3QUANT && bash tools/gate.sh --release -p bloomery-quantize --test hw_fixture_e2e -- --ignored --nocapture --test-threads=1'

# Plan equality: bloomery-quantize's resolution of every tensor's type and size against llama-quantize --dry-run's, tensor for tensor, on the K3 fixture
# and, when K3Q_PLAN_IN (the K3-shaped set's first shard) and K3Q_PLAN_RULES (the tight map's rules file) name files on the box, the K3.1 type maps
# over that set. Headers only; no card.
lab-quantize-plan:
    ./tools/box.sh '. tools/ref/ref-paths.sh && bash tools/ref/need-tree.sh --check lab-quantize-plan K3QUANT "$K3QUANT/build/bin/llama-quantize" "just build-k3-quant-tree builds the tree" && export BLOOMERY_DATA K3Q_TREE=$K3QUANT && bash tools/gate.sh --release -p bloomery-quantize --test hw_plan_equal -- --ignored --nocapture --test-threads=1'

# bloomery-quantize --fit's measurement driver (tools/ref/qfit.py, docs/research/quant-fit.md §2): builds the quantizer, the
# loss tool (ppl_exaone) and kld_diff, then runs `qfit.py ARGS` (`measure` writes the sensitivity table `--fit` reads, `verify`
# scores the picked mix against it). The loss tool walks on the A6000 under a card's gate lock, not the timing lease; no number
# of it is a timing. Its outputs go where ARGS say (--work, --out): the box's disk is the caller's to name.
qfit *ARGS:
    BLOOMERY_MODEL=exaone-moe BLOOMERY_CARD=a6000 ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-quantize && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features flint --release --bin ppl_exaone && cargo build --release -p bloomery-gpu-gates --bin kld_diff && python3 tools/ref/qfit.py {{ARGS}}'

# The 2-layer cut of the real Kimi K3.1 folder (layers 0 and 3, the routed width 256, tools/quant-fixture-cuts/kimik31q.json)
# into /models/fixtures/kimik31q (nvme0, about 9 GB; `fixture cut` refuses an existing directory): what gate-quantize-hf reads.
cut-kimik31q:
    ./tools/box.sh 'cargo build --release -p bloomery-model-hf --bin fixture && target/release/fixture cut ${K3Q_HF_FOLDER:-/data/models/Kimi-K3.1-Pro} /models/fixtures/kimik31q --spec tools/quant-fixture-cuts/kimik31q.json'

# bloomery-quantize --hf (crates/quantize `Source`, crates/model-hf `quantize_source`): the checkpoint folder read as the split
# `prepare` writes of it, without writing it. On a toy K3.1 folder and on the kimik31q cut (`just cut-kimik31q`): (a) the folder's
# header is the prepared split's, key by key and tensor by tensor; (b) the set written from --hf equals, sha256 per shard, the set
# written from the prepared split, same plan and imatrix; (c) a missing shard, a weight_scale with no weight and an E8M0 byte of
# 255 each end at 1 by name with no file left. Host only (--cpu), the box's cores; K3Q_WORK is where the sets are written.
gate-quantize-hf:
    ./tools/box.sh '. tools/ref/ref-paths.sh && export BLOOMERY_DATA K3Q_WORK=/models/qhf-work && mkdir -p "$K3Q_WORK" && bash tools/gate.sh --release -p bloomery-model-hf --test quantize_hf -- --include-ignored --nocapture --test-threads=1'

# The IQ quantizer's ggml oracle for `lab-iq-quant-ref`, `lab-quantize-oracle`, `iq-quant-probe --check` and a session that freezes ggml's outputs as
# stored sets: tools/ref/iq_quant_ref.cpp linked to the K3.1 quantization tree's libggml-base (just build-k3-quant-tree; ends 66 by name while the
# tree is not there), into $BLOOMERY_DATA/bin with the tree's commit and the library's md5 beside it. CPU only, no lease.
build-iq-quant-ref:
    ./tools/box.sh 'bash tools/ref/build-iq-quant-ref.sh'

# One tensor of a GGUF set quantized to IQ1_S or IQ2_XXS on the card in batches of experts, its read and card time, and the
# bytes of the experts --check names against ggml's (iq_quant_ref). A tool run, not a gate: it reads the set's tensor and
# writes only the oracle's files under --scratch. ARGS: <first shard> --tensor NAME --type iq1_s|iq2_xxs [--imatrix FILE]
# [--batch N] [--check E,E] [--scratch DIR].
iq-quant-probe *ARGS:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin iq_quant_probe && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh iq_quant_probe {{ARGS}}'

# The card quantizer's rate on one real routed-expert stack under the machine-wide lease, lead-only (tools/ref/quant-measure.sh): per
# type the quantize call's weights/s with the card, PCIe and host terms apart, on the A6000, under docs/cards/quant-measure.card.
# ARGS: <gguf file with the stack> [--tensor NAME] [--types iq1_s,iq2_xxs] [--batch N].
quant-measure *ARGS:
    ./tools/box.sh '{{precheck}} && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin iq_quant_probe && BLOOMERY_LEASE_CARD=docs/cards/quant-measure.card bash tools/ref/quant-measure.sh {{ARGS}}'

# bloomery-quantize (docs/quantize.md; k31-quant.sh --gpu-quant runs it): the input set's shards again under the output
# prefix, each routed-expert stack the rules type IQ1_S or IQ2_XXS quantized to ggml's bytes on the card, the rest copied.
# ARGS: <first shard> <out prefix> --imatrix FILE --tensor-type-file FILE [--type T] [--plan] [--check N] [--cpu] [--card N].
quantize *ARGS:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-quantize && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh bloomery-quantize {{ARGS}}'

# 행 사상 Q6_K gemv(bloomery_gpu::q6k_ids): MTP 드래프트가 빌리는 Q6_K `output` 머리. 합성 70,000행 "어휘"(K = 2,560,
# UD-Q3_K_XL 머리의 형상)를 고정 시드로 짓고, m ∈ {1,2,4,8} × (1·7·65,536 정렬 id 맵 + 맵 없음)의 매 로짓을
# enqueue_gemv_q6k의 모은 행 스택과 비트 대조하고, ggml 디퀀트 × f32의 f64 합 대비 유도 밴드(PIN), id 범위 밖의 이름 붙은
# 폴트와 NaN 행, 캡처 재생, 런처의 이름 붙은 거부를 본다. 모델 파일 없음.
gate-gpu-q6k-ids:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_q6k_ids && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_q6k_ids'

# 종단 게이트: 27층 + lm_head + argmax 전체 사슬을 ik CUDA greedy(33프롬프트 × 32스텝)와 대조하고,
# 그래프 재생이 즉시 실행과 토큰 단위로 같은지 본다(정확성 실행, 측정 아님). 이름이 pN이 아닌 이유는
# gate_e2e.rs 머리글 — P9·P10은 커널 꾸러미로 이미 쓰이고 있다.
gate-gpu-e2e *ARGS:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_e2e {{ARGS}}'

# 하이브리드 MoE 경계 게이트: V2-Lite를 n_l 32와 0(n_l 밖 expert는 호스트)으로 올려 전부 카드인 모델과 대조한다.
# 캡처 노드 수, eager = 재생, 층별 카드 슬롯 비트 동일·호스트 합 밴드, argmax 뒤집힘 밴드, 겹침 레버는 순서만 바꾸는지.
[group('pool')]
gate-gpu-hybrid *ARGS:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-hybrid && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_hybrid && bash tools/gpu-gate.sh gate_hybrid {{ARGS}}'

# 적응형 residency 기계 게이트(모델 파일 없음, 합성 스택): 같은 이력 = 같은 값(복사 시점과 무관), 정적 재배치와 비트 동일,
# 늦은 복사는 스트림이 기다림, 호스트·카드 맵이 한 id를 두 번 또는 0번 서비스하지 않음, reset은 시드로, 호스트 비상주
# 희생자는 이름으로 거부, 고정 시드는 움직이지 않음(adaptres §4 c1–c5·c7).
[group('pool')]
gate-gpu-swap *ARGS:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_swap && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_swap {{ARGS}}'

# The expert stream's gate (no model file, a synthetic source): the stream is the rule's set cut at the ring's half in
# rank order, its rows and exclusion set say so, the engine stream reads a slot only once its copy landed, a half's next
# stream waits for the half's read, an unread stream refuses the call's end, a stuck lane is a named error within its
# deadline, a ring with no room, or capped at no bytes, is refused by its own name.
gate-gpu-xstream *ARGS:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_xstream && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_xstream {{ARGS}}'

# 양자화 모델의 정확한 수학(가중치는 정확히 역양자화, 활성·어텐션은 f64, q8·f16 반올림 없음)으로 교사 강제 자의
# 한 프롬프트를 푼다: 스텝마다 정확 top1·마진·ik 토큰 격차. 두 엔진(우리, ik)이 갈리는 자리의 심판이다.
# CPU 64스레드를 쓰므로 기계 전역 임대를 잡는다. 예: `just exact-ref 12 --steps 23`, `--kv f16`은 캐시 f16 반올림 팔.
exact-ref ID *ARGS:
    ./tools/box.sh '{{precheck}} docs/cards/exact-ref.card && cargo build --release -p bloomery-gpu-gates --bin exact_ref && bash tools/ref/lease-hold.sh --card docs/cards/exact-ref.card --no-card -- ./target/release/exact_ref --prompt-id {{ID}} {{ARGS}}'

# gate-gpu-e2e 교사 강제 팔의 참값 파일: prompts.tsv의 프롬프트마다 exact_ref --emit(32스텝 전부)을 돌려
# $BLOOMERY_DATA/exact-forced-32.tsv 하나로 모은다. 머리 주석에 모델 경로, 강제 토큰 파일(greedy-ik-cuda-32.tsv)의
# sha256, exact_ref 빌드 커밋(맥 워크트리의 git describe — 박스 트리에는 .git이 없다)과 실행한 바이너리의 sha256.
# 임대는 프롬프트마다 따로 잡는다(전체 약 50분 — 다른 라운드가 그 사이에 끼어들 수 있게). 실행하는 바이너리는
# 조각 디렉터리로 복사한 사본이라 도중의 다른 빌드가 바꾸지 못한다. 최종 파일은 .tmp.<pid>에 쓰고 rename한다.
# 강제 토큰 파일을 다시 만들었으면(greedy-ref-cuda) 이것도 다시 — 게이트가 sha256으로 낡은 참값을 거부한다.
build-exact-forced:
    #!/usr/bin/env bash
    set -euo pipefail
    commit=$(git describe --always --dirty --abbrev=12)
    script=$(cat <<'EOF'
    set -euo pipefail
    {{precheck}} docs/cards/exact-ref.card
    cargo build --release -p bloomery-gpu-gates --bin exact_ref
    out="$BLOOMERY_DATA/exact-forced-32.tsv"
    forced="$BLOOMERY_DATA/greedy-ik-cuda-32.tsv"
    ids=$(grep -v -e '^#' -e '^$' tools/ref/prompts.tsv | cut -f1)
    parts="$out.parts.$$"
    mkdir -p "$parts"
    cp target/release/exact_ref "$parts/exact_ref"
    for id in $ids; do
      bash tools/ref/lease-hold.sh --card docs/cards/exact-ref.card --no-card -- "$parts/exact_ref" --prompt-id "$id" --emit "$parts/p$id.tsv" > "$parts/p$id.log"
      echo "exact-forced p$id rows=$(grep -vc '^#' "$parts/p$id.tsv")"
    done
    heads=$(for id in $ids; do head -n 1 "$parts/p$id.tsv"; done | sort -u)
    [ "$(printf '%s\n' "$heads" | wc -l)" = 1 ] || { echo "build-exact-forced: parts disagree: $heads" >&2; exit 1; }
    tmp="$out.tmp.$$"
    {
      echo "$heads forced=greedy-ik-cuda-32.tsv forced_sha256=$(sha256sum "$forced" | cut -d' ' -f1) exact_ref_commit=$COMMIT exact_ref_sha256=$(sha256sum "$parts/exact_ref" | cut -d' ' -f1)"
      printf '#id\tstep\texact_top1\texact_top2\texact_margin\n'
      for id in $ids; do grep -v '^#' "$parts/p$id.tsv"; done
    } > "$tmp"
    mv "$tmp" "$out"
    rm -rf "$parts"
    echo "build-exact-forced: wrote $out rows=$(grep -vc '^#' "$out")"
    EOF
    )
    ./tools/box.sh "COMMIT=$commit; $script"

# 한 강제 위치에서 우리 GPU 기본 패스(텐서 코어 flash)의 층·탭별 상대 거리를 세 심판 팔에 대해 한 번에 찍는다: f64(정확),
# ours(우리 활성 양자화 규칙만 흉내 낸 f64 사슬 — K-quant 입력 128값 블록), ik(ik 규칙 — 전부 32값 블록).
# exact_ref가 세 팔을 CPU 임대 아래 차례로 덤프하고(프롬프트당 팔 하나 약 1.5분), forced_probe가 그 셋과 대조한다.
# 덤프와 exact_ref 로그는 박스 target/exact-taps/ID-STEP/. 예: `just exact-taps 12 23`.
exact-taps ID STEP:
    ./tools/box.sh '{{precheck}} docs/cards/exact-ref.card && cargo build --release -p bloomery-gpu-gates --bin exact_ref && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin forced_probe && D=target/exact-taps/{{ID}}-{{STEP}} && mkdir -p $D && bash tools/ref/lease-hold.sh --card docs/cards/exact-ref.card --no-card -- ./target/release/exact_ref --prompt-id {{ID}} --steps {{STEP}} --act f64 --dump $D/f64 > $D/f64.log && bash tools/ref/lease-hold.sh --card docs/cards/exact-ref.card --no-card -- ./target/release/exact_ref --prompt-id {{ID}} --steps {{STEP}} --act ours --dump $D/ours > $D/ours.log && bash tools/ref/lease-hold.sh --card docs/cards/exact-ref.card --no-card -- ./target/release/exact_ref --prompt-id {{ID}} --steps {{STEP}} --act ik --dump $D/ik > $D/ik.log && grep -H "top5" $D/f64.log $D/ours.log $D/ik.log && bash tools/gpu-gate.sh forced_probe --prompt-id {{ID}} --step {{STEP}} --dump $D/engine --against $D/f64,$D/ours,$D/ik'

# 얇은 끝-끝 디코드 CLI(greedy, 토큰 하나씩, 프리필 커널 없음). `--time` 없이 토큰만 찍는 것은
# 평범한 실행이고, `--time`은 측정이라 임대가 필요하다 — time-gpu-generate가 그쪽이다.
generate *ARGS:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate && ./target/release/generate {{ARGS}}'

# generate의 스텝당 ms(리드 전용): 기계 전역 임대 아래, 증인 블록 전후. 기록이 되는 것은 graph 모드의
# 푸터이고 eager 모드는 호스트 제출 경로의 값이다.
time-gpu-generate *ARGS:
    ./tools/box.sh '{{precheck}} && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate && bash tools/ref/time-gate.sh generate {{ARGS}} --time'

# P0b: 블록 0 FFN 융합 스파이크 — 융합 4런치가 op 8런치와 비트 동일한지(정확성 실행).
gate-gpu-p0b *ARGS:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-p0b && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_p0b && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_p0b {{ARGS}}'

# P8a 블록 0 스텝(ctx_max 64에서 21노드 — fuse1 뒤; 한 구간보다 큰 캐시에서는 flash_merge가 붙어 22)의 재생 µs — 임대·증인, 리드 전용.
time-gpu-p8:
    ./tools/box.sh '{{precheck}} && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_p8 && bash tools/ref/time-gate.sh gate_p8'

# P8 op별 프로파일(리드 전용): 스텝을 op 단위로 동기 분해한 µs 표(ops=그래프 노드 수와 동일) + sync_floor
# 보정 + refresh_params 호스트 시간 + 같은 프로세스의 그래프 재생 µs + 어텐션/FFN 분할. 임대·증인은 time-gate.sh 소유.
prof-gpu-p8:
    ./tools/box.sh '{{precheck}} && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_p8 && bash tools/ref/time-gate.sh gate_p8 --profile'

# 커널 런치당 실제 비용(리드 전용): op별 표가 답할 수 없는 것 — 한 행의 net_us가 디바이스 시간인지
# 프로파일 자신의 제출 경로인지 — 를 두 갈래로 가른다. eager는 N런치 뒤 동기화 하나(호스트 제출과
# 디바이스 시간 중 큰 쪽), graph는 같은 N런치를 그래프 하나로 캡처해 재생(스텝의 그래프 노드가 실제로
# 무는 값). 빈 커널 touch가 둘의 바닥이고, f32 gemv는 행 수 셋에서 같은 프로세스로 잰다. 이어서 그룹 int8 GEMM의
# 팔들을 `gate_gemm --bench-kernels`로 잰다(ARGS, 예를 들어 `--bench-arm`은 이쪽으로 간다). 임대·증인은 time-gate.sh 소유.
bench-gpu-kernels *ARGS:
    ./tools/box.sh '{{precheck}} && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_p8 --bin gate_gemm && bash tools/ref/time-gate.sh gate_p8 --bench-kernels && bash tools/ref/time-gate.sh gate_gemm --bench-kernels {{ARGS}}'

# A Gated DeltaNet prompt's scan (`gate_linear --bench-prompt`): one call's time, its three launches, over 4,096, 2,048 and 60 rows
# at Qwen3.8-Flash-Next's shape, under the lease and the card BLOOMERY_LEASE_CARD names (docs/cards/delta-round.card). Lead-only on
# the box.
bench-gpu-delta-prompt:
    ./tools/box.sh '{{precheck}} && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_linear && bash tools/ref/time-gate.sh gate_linear --bench-prompt'

# The Glimmer-sized dense NVFP4 arms (`gate_nvfp4 --bench-kernels --bench-arm nvfp4_glim`, shared/bench_glimmer.rs): an MLP unit, the
# attention projections and the single gate, down and head products at one, eight and sixteen columns through the gemv, the native
# FP4 MMA and the dp4a wide path, under the lease and the card BLOOMERY_LEASE_CARD names (docs/cards/glimmer-nvfp4-m16.card).
# `bash tools/gpu-gate.sh gate_nvfp4 --bench-check` runs every arm once untimed and judges it. Lead-only on the box.
bench-gpu-nvfp4-glimmer *ARGS:
    ./tools/box.sh '{{precheck}} && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_nvfp4 && bash tools/ref/time-gate.sh gate_nvfp4 --bench-kernels --bench-arm nvfp4_glim {{ARGS}}'

# The counters of one Glimmer-sized dense NVFP4 arm (ncu, RTX 5090, under the lease and the card BLOOMERY_LEASE_CARD names, lead-only):
# gate_nvfp4 --bench-kernels --bench-arm ARM, 16 of its eager launches after the 64-launch warm-up burst, at the card's own clocks; the
# form's levers are in the header of tools/ref/ncu-gpu.sh (the gemm form: BLOOMERY_NCU_KERNELS, BLOOMERY_NCU_SOURCE=1). BUILD=yes builds
# gate_nvfp4 first; the default profiles the binary on the box (assert_fresh_binary refuses one older than its sources).
ncu-gpu-nvfp4 ARM='nvfp4_glim_head_fp4_m16' BUILD='no':
    ./tools/box.sh '{{precheck}} && if [ -z "${BLOOMERY_DRY:-}" ] && [ "{{BUILD}}" = yes ]; then cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_nvfp4; fi && BLOOMERY_NCU_FORM=gemm BLOOMERY_NCU_GEMM_ARM={{ARM}} bash tools/ref/ncu-gpu.sh'

# The kernel-pick calibration bench (lead-only; docs/research/kernel-picks.md section 6 step 0): each candidate of a pick pair
# forced on the same real shape and timed against its partner and an A/A arm of itself, on the A6000 under the lease and a
# prediction card (`BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/kcal-a6000.card'`). The pairs: the MXFP8 gemv's plain walk
# against the staged walks, the Q8_0-plane GEMM's two entries, and the exact F32/BF16 tile against the gemv repeated. ARGS go to
# the bin (default `--time`; `--arm PREFIX` keeps one label prefix); tools/ref/kernel-model.py reads its `kcal` rows. On a machine
# with one card, run it under tools/box.sh's local mode: the runner takes the lease in BLOOMERY_LOCK_DIR.
bench-picks *ARGS:
    ./tools/box.sh '{{precheck}} && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin bench_picks && bash tools/ref/bench-picks.sh {{ARGS}}'

# The verify-cost bench (DSpine R0b, lead-only on the box; contributors under tools/box.sh's local mode): one plain step, the
# captured `step_rows::<M>` passes for M = 2..8 and the wide arm's 9..16-row units (eager) on the dense Qwen3.8-27B (`qwen35`,
# the model from BLOOMERY_REF_MODEL or `--model`) at seeded depths 6 / 1024 / 4096, interleaved over 5 repeats with a discarded
# warm-up, under the lease and the prediction card docs/cards/dspine-verify-k.card (BLOOMERY_VERIFY_CARD names another). Prints `verify rows` records (median, spread,
# c_v = unit / step) and the card's `verify witness` records; ARGS go to the bin (`--depths`, `--ks`, `--ctx`, `--model`).
verify_card := env_var_or_default('BLOOMERY_VERIFY_CARD', 'docs/cards/dspine-verify-k.card')
bench-verify-rows *ARGS:
    ./tools/box.sh '{{precheck}} {{verify_card}} && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin bench_verify_rows && BLOOMERY_LEASE_CARD={{verify_card}} bash tools/ref/bench-verify-rows.sh {{ARGS}}'

# The verify-cost bench of a placed Hy4-flash load (lead-only on the box): a decode step and `runtime::Verify` passes of 2, 4, 6 and 8
# rows with their commits over the same greedy ids after a 512-id prompt, on the seat's plan (`bench_hy4_verify`'s doc), under the lease
# and the prediction card docs/cards/hy4-verify-k.card (BLOOMERY_HY4_VERIFY_CARD names another). Prints a `verify rows` record a width
# and a `hy4 verify` line (the host leg's ms, the host picks and the distinct host experts of a pass). ARGS go to the bin: `--model`
# (the released file; BLOOMERY_REF_MODEL otherwise), `--ctx`, `--depth`, `--ids`, `--ks`, `--text`.
hy4_verify_card := env_var_or_default('BLOOMERY_HY4_VERIFY_CARD', 'docs/cards/hy4-verify-k.card')
bench-hy4-verify *ARGS:
    BLOOMERY_MODEL=hy_v4_flash ./tools/box.sh '{{precheck}} {{hy4_verify_card}} && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features hy4 --release --bin bench_hy4_verify && BLOOMERY_LEASE_CARD={{hy4_verify_card}} BLOOMERY_VERIFY_BIN=bench_hy4_verify bash tools/ref/bench-verify-rows.sh {{ARGS}}'

# The bench's bit check alone, on any card and with no timing lease: every pair's candidates give the same bits.
bench-picks-check *ARGS:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin bench_picks && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh bench_picks --check {{ARGS}}'

# The grouped GEMM's counters (ncu, A6000, under the lease, lead-only): gate_gemm --bench-kernels --bench-arm ARM (default
# gemm_q4k_moe_t4096: 128 experts of 768 x 2048 Q4_K, top-8, T = 4096) runs that one arm, and ncu takes 16 of its eager
# gemm_q4k launches after the 64-launch warm-up burst; the form and its levers are in the header of tools/ref/ncu-gpu.sh.
# Expected on main [derived, https://github.com/midagedev/rig-log/blob/main/docs/bloomery/research/q3next-design-report.md sections 3 and 6; not numbers of record]: L1TEX
# 55-65 % and the top unit, about 1.29e8 LSU data-pipe wavefronts a launch, issue-active 35-40 %, tensor 22-26 %, DRAM
# 10-15 %. Under BLOOMERY_BOX_ENV=BLOOMERY_DRY=1 nothing is built and the runner prints its command line.
ncu-gpu-gemm ARM='gemm_q4k_moe_t4096':
    ./tools/box.sh '{{precheck}} && if [ -z "${BLOOMERY_DRY:-}" ]; then cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_gemm; fi && BLOOMERY_NCU_FORM=gemm BLOOMERY_NCU_GEMM_ARM={{ARM}} bash tools/ref/ncu-gpu.sh'

# The V4.1 prompt projections' counters (ncu, A6000, under the lease, lead-only): one launch each of the joined qkv, q_b,
# wo_a heads and wo_b at m = 8 in the middle full chunk of a layer >= 2 of a P-token prompt (default 512). The launch skip
# comes from the newest nsys-gpu-ds41-prefill trace of the same P (run that first; it must be of this binary),
# and the profiled launches' names, grids, blocks and column counts are checked before the summary: per launch the
# block-step cycles and each unit's demand in cycles. The header of tools/ref/ncu-gpu.sh has the form. Under
# BLOOMERY_BOX_ENV=BLOOMERY_DRY=1 nothing is built and the runner prints its command line.
ncu-gpu-ds41-pp P='512':
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh '{{precheck}} && if [ -z "${BLOOMERY_DRY:-}" ]; then cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin generate_ds41; fi && BLOOMERY_NCU_FORM=ds41pp BLOOMERY_NCU_PROMPT={{P}} bash tools/ref/ncu-gpu.sh'

# The Qwen3 prompt's counters (ncu, A6000, under the lease, lead-only): one KERNEL launch (gqa_prefill_flash, the one the
# form's table holds) in layer LAYER of a P-token prompt, in the process of depth-qwen3moe.sh's `<P>` arm (-n 1), at the
# card's own clock. The launch skip is derived from the code (tools/ref/q3pp.py plan: 24 at P = 4096) and the profiled
# launch is proved before the summary: the run's load and plan lines, the name, grid (2,048 x 128 at P = 4096) and the
# tensor pipe's HMMA count, which depends on the ubatch's rows and position (34,078,720). Then the clock, the step's
# cycles and each unit's demand beside them, and the stall composition. BLOOMERY_NCU_BIN=<absolute path> profiles
# another tree's generate_qwen3moe instead (nothing is built). Expected on main for gqa_prefill_flash at P = 4096 [derived,
# https://github.com/midagedev/rig-log/blob/main/docs/bloomery/research/q3tail-design-report.md 3.2 and 4; not numbers of record]: SM clock 1.46-1.55 GHz, tensor pipe 56-60 %,
# issue 0.36-0.40 a scheduler, 3,400-3,620 SM cycles a block-step. The header of tools/ref/ncu-gpu.sh has the form.
# Under BLOOMERY_BOX_ENV=BLOOMERY_DRY=1 nothing is built and the runner prints the derivation and its command line.
ncu-gpu-qwen3-pp P='4096' LAYER='24' KERNEL='gqa_prefill_flash':
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh '{{precheck}} && if [ -z "${BLOOMERY_DRY:-}" ] && [ -z "${BLOOMERY_NCU_BIN:-}" ]; then cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate_qwen3moe; fi && BLOOMERY_NCU_FORM=q3pp BLOOMERY_NCU_PROMPT={{P}} BLOOMERY_NCU_LAYER={{LAYER}} BLOOMERY_NCU_KERNEL={{KERNEL}} bash tools/ref/ncu-gpu.sh'

# 캡처된 그래프의 노드당 값, 비용 모형의 `c_node`(리드 전용): cnode_probe --time이 빈 `touch` 노드 784개와 504개짜리
# 그래프를 잡아, 그래프마다 노드 수와 재생 한 번의 기록을 먼저 확인한 뒤 `touch_us_min`·`touch_us_mean`·
# `touch_us_per_node`를 찍는다. 정확성만 볼 때는 `bash tools/gpu-gate.sh cnode_probe --check`. 임대·증인·A6000 고정은
# time-gate.sh가 쥔다.
time-gpu-cnode:
    ./tools/box.sh '{{precheck}} && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin cnode_probe && bash tools/ref/time-gate.sh cnode_probe'

# 호스트 → 카드 링크(리드 전용): `nvidia-smi topo -m`과 카드마다 PCI 주소·sysfs 경로·링크를 찍고, A6000에서 1 GiB pinned와
# pageable(https://github.com/midagedev/rig-log/blob/main/docs/bloomery/facts.md의 교정값), 1.6 GB pinned 복사 48회 연속(복사마다 GB/s의 퍼짐, 복사 중에 읽은 링크)을 잰다.
# BLOOMERY_CARD=both면 3090 단독과 두 카드 동시 복사(카드별 율과 합)도 잰다. 임대·증인·Xid 수는 tools/ref/h2d-pcie.sh가
# 쥐고, 카드는 docs/cards/pcie-a6000.card다. 예: `BLOOMERY_CARD=both BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/pcie-a6000.card' just time-gpu-h2d`.
time-gpu-h2d:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh '{{precheck}} && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin h2d_probe && bash tools/ref/h2d-pcie.sh'

# 호스트 → 카드 복사가 호스트 티어의 DRAM 읽기에서 뺏는 몫(리드 전용): bench_v41_host --time을 단독으로, h2d_probe의
# pageable-loop 옆에서, staged-loop(스트리밍 설계의 pinned 링) 옆에서 라운드마다 번갈아 돌린다. 복사는 벤치가 비워 둔 코어에
# 고정하고, 라운드마다 두 율과 k = (U_alone − U_with) / C_with를 찍는다. ARGS는 tools/ref/dma-dram-share.sh로 간다(--arms는
# 벤치의 팔을 그대로 넘기고 --rounds, --seconds, --chunk, --fill-threads …). 카드는 docs/cards/dma-dram-share.card다.
# 예: `BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/dma-dram-share.card' just time-dma-dram --arms engine:6`.
time-dma-dram *ARGS:
    BLOOMERY_MODEL=${BLOOMERY_MODEL:-deepseek41} ./tools/box.sh '{{precheck}} && cargo build --release -p bloomery-model --bin bench_v41_host && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin h2d_probe && bash tools/ref/dma-dram-share.sh {{ARGS}}'

# 유휴 상태 A/B(리드 전용): 가장 깊은 cpuidle 상태(이 박스의 C2, 깨는 데 18 µs)를 모든 CPU에서 켠 팔과 끈 팔을
# 한 임대 안에서 번갈아 잰다. 명령은 A6000에 고정돼 라운드마다 팔 순서를 바꿔 돌고, 원래 값은 모든 종료 경로에서
# 되돌린다. 예: `just cstate-ab 6 env BLOOMERY_HYBRID_NL=32 target/release/generate -n 64 --time`.
cstate-ab ROUNDS *CMD:
    ./tools/box.sh '{{precheck}} && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate && bash tools/ref/cstate-ab.sh {{ROUNDS}} {{CMD}}'

# P8: 조립된 디코드 스텝(블록 0부터)을 덤프와 대조 — 엔진 자신의 탭.
gate-gpu-p8 *ARGS:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_p8 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_p8 {{ARGS}}'

# MoE 융합(P8 준비): 전문가 여섯의 gate·up·swiglu 한 런치 + 결합 한 런치가 op 경로와 비트 동일한지(정확성 실행).
gate-gpu-moe:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-moe && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_moe_fused && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_moe_fused'

# V4.1 라우터와 전문가(B4 J·K): 라우터, 라우팅·공유 전문가의 클램프 SwiGLU, combine을 우리 규칙의 호스트 옮겨 적기에 층마다
# 시드한 입력으로 대조한다(ik 덤프와의 대조는 실제 파일의 ik 세트와 함께 은퇴). 클램프는 합성 입력으로 한계 너머까지 따로 본다.
gate-gpu-ds41-moe:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-ds41-moe && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_deepseek41_moe && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_deepseek41_moe'

# V4.1 MoE 조각(B5 1단계, chain G1): 40층 전부에서 시드한 입력으로 라우터·카드 expert·공유 expert·호스트 티어 합류·combine·
# HC_POST(+접기)를 한 프로세스 안에서 돈다 — op 경로와 비트 동일, 재생 = eager(층마다 호스트가 서비스), 종류별 노드 수(ik 덤프와의
# 대조는 실제 파일의 ik 세트와 함께 은퇴).
gate-gpu-ds41-chain-ffn:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-ds41-chain-ffn && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_deepseek41_chain_ffn && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_deepseek41_chain_ffn'

# P7 뒤 절반: 블록·종단 게이트 하네스의 자기 검증(호스트 전용 — 두 오라클 사이의 알려진 거리를 재현해야 한다).
gate-gpu-block:
    ./tools/box.sh 'cargo build --release -p bloomery-gpu-gates --bin gate_block && bash tools/host-gate.sh gate_block'

# P10: 가중치 상주 — 모델 파일의 모든 텐서를 커널이 먹는 디바이스 형식으로 올린다(정확성 실행, 측정 아님).
gate-gpu-p10:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-p10 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_p10 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_p10'

# V4.1 적재 게이트 ②: 배치 계획이 카드마다 두는 세그먼트를, 이름으로 찾은 카드에 올리고 계획과 바이트 단위로 대조한다.
# 할당기 반올림도 계획의 항과 바이트까지 같아야 한다. 정확성 실행이지 측정이 아니다. 계획 a는 --plan a.
# 착륙 묶음이 고르지 않는 opt-in이다(gate-* 레시피가 아니라 `just affected`에 잡히지 않는다). 호스트 세트의 populate·lock
# 경로나 두 카드 staging이 바뀌면 이름으로 돌린다 — 계획 (b)가 트리에서 유일한 두 카드 적재다. `--plan bp`는 계획 (b′)
# (A6000은 계획 (a), 3090은 전문가 층)이고, 드래프트 예약을 위해 프로필의 DSPARK_MODEL을 `--draft`로 넘긴다.
[group('solo')]
[group('v41-load')]
stage-gpu-load-v41 *ARGS='--plan b':
    BLOOMERY_MODEL=deepseek41 BLOOMERY_CARD=both ./tools/box.sh 'bash tools/ref/real-only.sh stage-gpu-load-v41 && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_load_v41 && __d=$(. tools/ref/ref-paths.sh && dspark_model) && case " {{ARGS}} " in *" --plan bp "*) set -- --draft "$__d" ;; *) set -- ;; esac && bash tools/gpu-gate.sh gate_load_v41 {{ARGS}} "$@"'

# 같은 게이트 ②의 호스트 절반: 계획 (b)의 호스트 세그먼트 전부(유도 약 196 GB)를 샤드 매핑째 잠근다. 리드 전용이고,
# RAM을 크게 쓰는 트랙이 없을 때만 돈다.
# stage-gpu-load-v41처럼 opt-in이고, 같은 변경에서 이름으로 돌린다.
[group('solo')]
[group('v41-load')]
stage-gpu-load-v41-lock:
    BLOOMERY_MODEL=deepseek41 BLOOMERY_CARD=both ./tools/box.sh 'bash tools/ref/real-only.sh stage-gpu-load-v41-lock && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_load_v41 && BLOOMERY_HOST_LOCK=1 bash tools/gpu-gate.sh gate_load_v41 --plan b --lock'

# qdot 커널률(리드 전용): ik 자신의 x4 커널과 Rust qdot-rate를 같은 CPU 임대 안에서 한 코어에 고정해 번갈아 돈다.
# ik 하네스는 build-ref가 짓는다. 인자는 라운드 수(기본 3).
measure-qdot-rate *ARGS:
    ./tools/box.sh '{{precheck}} && cargo build --release -p bloomery-qdot --bin qdot-rate && bash tools/ref/qdot-rate.sh {{ARGS}}'

# The qdot MT streaming ceiling (lead-only): qdot-rate-mt inside the machine-wide CPU lease, with
# the witness blocks around it. The shapes are the binary's SHAPES table, keyed by (qtype, k);
# ARGS go to the binary (--granularity, --only TYPE[,TYPE...], --iq1s-generic / --iq1m-generic for the
# IQ1_S / IQ1_M pre-hand-kernel arms, one a run).
measure-qdot-rate-mt *ARGS:
    ./tools/box.sh '{{precheck}} && cargo build --release -p bloomery-qdot --bin qdot-rate-mt && . tools/ref/ref-paths.sh && . tools/ref/lease.sh && WITNESS=(head loadavg pressure-cpu pressure-io gpus lock-holder cpu cpu-freq) && lease_take && { witness pre || exit $?; rc=0; lease_bounded 3600 target/release/qdot-rate-mt {{ARGS}} || rc=$?; witness post || exit $?; lease_release; exit $rc; }'

# V4.1 호스트 expert 다리의 벤치(bench_v41_host) — 정확성 실행이다. 실제 V4.1 파일을 mmap해 층마다 엔진의 디스패치
# (gate+up 묶음 하나, swiglu를 품은 down 하나)를 돌리고, 층 여덟의 expert마다 gate·up·swiglu·down 여섯 행을 같은 바이트의
# f64 참조와 대조한다(밴드 1e-5). 층마다 샤드 지도와 작업 집합의 상주율도 찍는다. 모델은 Mac 쪽 BLOOMERY_MODEL이고
# 없으면 deepseek41이다. BLOOMERY_MODEL=qwen4exp면 Qwen3.8의 routed expert를 같은 벤치로 연다.
bench-cpu-v41-host-check:
    BLOOMERY_MODEL=${BLOOMERY_MODEL:-deepseek41} ./tools/box.sh 'bash tools/ref/real-only.sh bench-cpu-v41-host-check && cargo build --release -p bloomery-model --bin bench_v41_host && bash tools/host-gate.sh bench_v41_host --check'

# 같은 벤치의 시간(리드 전용): 스레드 8·16·24·30·32마다 팔 넷(엔진 모양 n_host 6·5·3, 행렬별 디스패치 6)의 토큰당 ms·GB/s,
# 디스패치 수, 상주율. CPU 임대·증인·낡은 바이너리 거부는 host-rate.sh가 쥔다. 조용한 틈에 돈다 — 빌드가 도는 동안 잰
# 수는 증인이 받지 않는다. 모델은 위 레시피와 같이 BLOOMERY_MODEL이고 없으면 deepseek41이다.
time-cpu-v41-host *ARGS:
    BLOOMERY_MODEL=${BLOOMERY_MODEL:-deepseek41} ./tools/box.sh '{{precheck}} && cargo build --release -p bloomery-model --bin bench_v41_host && bash tools/ref/host-rate.sh {{ARGS}}'

# The NVMe tier's reader (lead-only): probe_nvread over Qwen3.8's routed experts, cold, at k = 1, 2, 3 experts a
# batch from distinct layers and over one layer's range from an id, each read by the page-cache path (WILLNEED, then
# POPULATE_READ split across threads) and by O_DIRECT preads of the same runs, each batch dropped and checked cold by
# mincore before and resident after. The rows' header is the probe's, the lease, the witness blocks with the drive's
# read counters, the drive's queue and the reconcile line are tools/ref/nvtier-read.sh's; the card is
# docs/cards/nvtier-read.card. ARGS go to the runner (--rounds, --seed, --range-from, then the probe's own: --batches,
# --threads, ...). Example: `BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/nvtier-read.card' just time-nvread`.
time-nvread *ARGS:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh '{{precheck}} && cargo build --release -p bloomery-gpu-gates --bin probe_nvread && bash tools/ref/nvtier-read.sh {{ARGS}}'

# 2026-09-20 사고(q_nope2 무한루크가 gate-mt를 매달아 병렬 에이전트 둘을 '무활동'으로 죽임)의
# 보강. 이 트랙 원격 디렉터리 아래 실행 파일을 물고 있는 고아 프로세스를 찾아 죽인다.
# 고르는 축은 /proc/<pid>/exe이지 cmdline이 아니다 — `pgrep -f "<dir>/target"`은 그 패턴을
# 자기 argv에 든 셸(스캔하는 셸 자신, ssh 핸들러)도 같이 고른다. 자신과 조상 pid는 접두
# 비교 전에 제외한다. 죽이는 것은 TERM → 5초 → KILL. 목록만 보려면 `just box-gc --dry-run`.
# 이 트랙 원격 디렉터리 아래 실행 파일을 문 고아 프로세스를 죽인다. 병렬 트랙 시작·끝에 한 번씩.
# 시팅의 가드를 지나간다(BLOOMERY_BOX_READONLY=1): 아무것도 빌드하지 않고, 찾는 고아가 임대를 쥔 그 프로세스일 수 있다.
# 읽기는 아무것도 동기화하지 않으므로 스크립트를 stdin으로 보낸다: 이 트리의 box-gc.sh가 원격 디렉터리에서 있는 그대로 돈다.
# 한 번도 동기화하지 않은 트랙에는 원격 디렉터리가 없다(box.sh의 66). 거기서 돈 것이 없으니 거둘 것도 없다.
box-gc *ARGS='--kill':
    #!/usr/bin/env bash
    set -uo pipefail
    BLOOMERY_BOX_READONLY=1 ./tools/box.sh 'bash -s -- {{ARGS}}' < tools/box-gc.sh
    rc=$?
    if [ "$rc" = 66 ]; then echo "box-gc: this track has no remote directory on the box (box.sh rc 66): nothing ran there, nothing to collect"; rc=0; fi
    exit "$rc"

# Dry run of the reference-set dataset's publisher on the box: every `fx_` set's family, files, bytes and sha256 under $BLOOMERY_DATA,
# the sets left out and why. Writes into /tmp on the box only, uploads nothing, opens no card, builds nothing; it syncs the script, so it
# waits for a sitting like any box command (tools/refset-publish.sh).
refset-publish-dry:
    ./tools/box.sh 'bash tools/refset-publish.sh --dry-run --out /tmp/refset-publish-dry'

# The hold on this side: `just box-hold up <owner> [reason]` makes ~/.cache/bloomery/box-hold/<owner>, `just box-hold down <owner>` removes it. While
# it is up, a tools/box.sh call that is not a read (BLOOMERY_BOX_READONLY=1) and not that owner's (BLOOMERY_HOLD_OWNER) ends 75 before it syncs or
# sends anything. The rule is tools/box.sh's header; this recipe reaches no box.
box-hold ACTION OWNER *REASON:
    ./tools/box.sh --hold {{quote(ACTION)}} {{quote(OWNER)}} {{quote(REASON)}}

# 박스에 남은 트랙 디렉터리를 로컬 워크트리와 대조한다. 인자 없이 목록, `just box-tracks --remove NAME…`로 준 이름만 삭제(그때도 stale일 때).
box-tracks *ARGS:
    ./tools/box-tracks.sh {{ARGS}}

# 이 Mac의 워크트리마다 크기와 착륙 상태를 보인다. 인자 없이 목록, `just mac-disk clean|retire NAME…`로 준 이름만 정리(retire는 LANDED·PRUNABLE일 때만).
mac-disk *ARGS:
    python3 tools/mac-disk.py {{ARGS}}

# A round's worktree on this Mac (tools/wt.sh): added at BASE (default HEAD), main's CLAUDE.local.md copied in, target/ seeded from the nearest warm tree.
wt-new NAME BASE='':
    bash tools/wt.sh new {{NAME}} {{BASE}}

# Retire a round's worktree through tools/mac-disk.py retire (LANDED or PRUNABLE only), refused while a batch or static run is in flight.
wt-retire NAME:
    bash tools/wt.sh retire {{NAME}}

# Retire every LANDED or PRUNABLE worktree beside the main tree (tools/sweep.sh: mac-disk retire, then the box's track dirs of
# those names and the second Mac's stale clones); `--dry-run` changes nothing. 75: a run is in flight, the next sweep retries.
sweep *ARGS:
    bash tools/sweep.sh {{ARGS}}

# 1-4의 첫 tok/s. 같은 임대 안에서 ik를 같은 파일·같은 조건으로 한 번 더 잰다.
# The prebuilt Linux release (tools/release/build.sh's header: the checks it runs on the binaries before it packs):
# built on the box from a committed tree, with this commit as the binaries' --version. The tarball lands in the box
# remote dir's target/release-dist/. The box's platform picks the archive: the x86-64 one on the box, the GB10 one on a
# GB10 (run there with BLOOMERY_BOX_LOCAL=1: box.sh's remote guard reads /root's lease); BLOOMERY_ARCH naming the RTX 50
# series' arch builds its x86-64 archive on the box, beside the first (tools/release/build.sh's header names the archs).
# BLOOMERY_RELEASE_TARGET=aarch64 builds the GB10 archive on the box itself, cross, its cubins from the toolkit's ptxas; the
# box names the aarch64 sysroot qemu-aarch64 runs the binary's --version in as QEMU_LD_PREFIX (its environment file, or
# BLOOMERY_BOX_ENV), and build.sh refuses by name what the box lacks.
# Before the box is touched, publish.sh --tree-check refuses a README or version that does not name VERSION, publish.sh --support-check
# refuses a support table that lost an attach since the last tag or ships a new family's gap without a waiver (and writes the notes'
# "Off in this release" section), and tools/release/carry.sh refuses a commit that lacks a fix tools/release/carry.tsv lists
# (here, where .git is).
release-build VERSION:
    test -z "$(git status --porcelain --untracked-files=no)" || { echo "release-build: the tree has uncommitted changes" >&2; exit 1; }
    ./tools/release/publish.sh --tree-check {{VERSION}}
    ./tools/release/publish.sh --support-check {{VERSION}}
    ./tools/release/carry.sh
    ./tools/box.sh "${BLOOMERY_RELEASE_TARGET:+BLOOMERY_RELEASE_TARGET=$BLOOMERY_RELEASE_TARGET }bash tools/release/build.sh {{VERSION}} $(git rev-parse --short=12 HEAD)"

# The prebuilt Windows release (tools/release/build-windows.sh's header: the checks it runs on the binaries before it packs):
# run on a Windows host in Git Bash with cargo oxide set up (docs/windows-build.md). ARGS are `[--allow-dirty] VERSION
# [COMMIT]`: the commit is the tree's HEAD (the binaries' --version names it), and a tree with uncommitted changes is
# refused without --allow-dirty; the zip lands in target/release-dist/. One archive a run, as release-build: the sm_120a zip
# (BLOOMERY_ARCH unset or sm_120a) or, with BLOOMERY_ARCH=sm_86, the sm_86 zip; a release is two runs.
release-build-windows *ARGS:
    bash tools/release/build-windows.sh {{ARGS}}

# The release sitting (tools/release/sitting.sh's header: the cells file, the order, the hold, the verdict): every cell of the
# release's table timed and checked on one binary inside one hold. CELLS is a cells file on the box (or under the synced tree);
# ARGS are the script's: `--binary portable --tarball target/release-dist/bloomery-<v>-linux-x86_64-cuda-sm86.tar.gz` for the
# release's verdict (the tarball's own bloomery-serve), `--binary tree` for an iteration's (this recipe builds the tree's
# bloomery-serve first, as depth-serve does), `--dry-run`, `--keep-going`. BLOOMERY_LEASE_CARD (BLOOMERY_BOX_ENV) names the
# sitting's prediction card; BLOOMERY_HOLD_OWNER (default rel) owns the box-side hold and passes box.sh's guard. The verdict
# lands beside the tarball (<tarball>.sitting; a tree stage's is target/release-dist/<version>-<tree>-tree.sitting), where
# tools/release/publish.sh reads it. The portable stage also records each row's tape (toktape, tools/release/tape.py; --no-tape
# is the explicit off, --tape turns it on at the tree stage; a toktape missing or too old is rc 2 before the hold): the verdict's
# `<verdict>.d/tapes/` holds them, and publishing is the maintainer's own command, never this recipe's:
# `python3 tools/release/tape.py publish <verdict> [--dry-run]` (docs/performance.md, "A headline number's tape").
release-sitting VERSION CELLS *ARGS:
    ./tools/box.sh '{{precheck}} && case " {{ARGS}} " in *" --binary tree "*) cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,vision,gemma-embedding2,hf,checkpoint,ergo,mistral5-chat,glimmer,glmloop,ling33 --release --bin bloomery-serve;; esac && bash tools/release/sitting.sh --version {{VERSION}} --cells {{CELLS}} --hold-owner {{env_var_or_default("BLOOMERY_HOLD_OWNER", "rel")}} {{ARGS}}'

build-decode:
    ./tools/box.sh 'cargo build --release -p bloomery-model --bin bloomery-decode'

measure-decode: build-decode
    ./tools/box.sh 'bash tools/ref/decode-measure.sh'

# 스레드 스윕. 같은 임대 안에서 1/8/16/32를 연달아 돌린다 — https://github.com/midagedev/rig-log/blob/main/docs/bloomery/plan.md의 "스레드 수는
# 재서 정한다"가 이것이고, 답은 이 티어가 대역폭에 닿는 지점이다.
measure-sweep: build-decode
    ./tools/box.sh 'NOCACHE=0 SWEEP="1 8 16 32 64" bash tools/ref/decode-measure.sh'

# 시간 귀속. 러너가 임대와 증인을 소유한다 — 프로파일 표도 측정이고, 옆에서 빌드
# 하나만 돌아도 site 간 비율이 흔들린다. 레벨 1(배분)과 2(단계)를 연달아 찍는다.
# 같은 임대 안 A/B: `just ab-decode bloomery-<track> ...` (각 트리는 미리 build-decode).
# 인자는 박스 `~/repo/` 아래 **디렉터리 이름**이다 — 맥 절대경로를 줘도 basename으로 바꾼다.
# 맥 셸의 BLOOMERY_AB_ROUNDS·BLOOMERY_AB_ENVS·BLOOMERY_AB_IK는 ssh를 그냥 넘지 않으므로 여기서
# 원격 명령줄 앞에 K=V로 실어 보낸다. BLOOMERY_AB_ENVS는 작은따옴표로 싸서 넘기므로 값 안의
# 작은따옴표 하나가 그 인용을 깬다 — `K=V;K2=V2` 형태(이 변수의 문법 전부)는 안전하다.
#   BLOOMERY_AB_ROUNDS=6 BLOOMERY_AB_ENVS="BLOOMERY_SPIN=0" just ab-decode bloomery-foo
# BLOOMERY_AB_DEPTH=d 는 깊이 d 의 프롬프트를 먼저 프리필한다(러너 머리말) — 어텐션 레버는 깊은 행에서만 보인다.
ab-decode *DIRS: build-decode
    #!/usr/bin/env bash
    set -euo pipefail
    names=
    for d in {{DIRS}}; do names="$names $(basename "$d")"; done
    ./tools/box.sh "${BLOOMERY_AB_ROUNDS:+BLOOMERY_AB_ROUNDS=$BLOOMERY_AB_ROUNDS} ${BLOOMERY_AB_DEPTH:+BLOOMERY_AB_DEPTH=$BLOOMERY_AB_DEPTH} ${BLOOMERY_AB_ENVS:+BLOOMERY_AB_ENVS='$BLOOMERY_AB_ENVS'} ${BLOOMERY_AB_IK:+BLOOMERY_AB_IK=$BLOOMERY_AB_IK} bash tools/ref/ab-decode.sh$names"

# The model load's wall, one start per arm per round under the lease, each stopped at its `load phases` record (lead-only):
# the arms are trees under ~/repo/ on the box whose generate_ds41 was built there (as time-gpu-ds41 builds it), the first
# the base; the model file is evicted from the page cache before each timed start, `--warm` leaves it. tools/ref/load-ab.sh's
# header has the rows and the paired effects. The card and the rounds go through BLOOMERY_BOX_ENV:
#   BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/cflra-load.card BLOOMERY_AB_ROUNDS=3' just load-ab bloomery-base bloomery-new
load-ab *ARGS:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh '{{precheck}} && bash tools/ref/load-ab.sh {{ARGS}}'

# The Mac shell's BLOOMERY_PROFILE_DEPTH and BLOOMERY_PROFILE_LEVELS ride in front of the remote command, as in
# ab-decode; lever env goes through BLOOMERY_BOX_ENV:
#   BLOOMERY_BOX_ENV="BLOOMERY_FLASH_SEGMENTS=8" BLOOMERY_PROFILE_DEPTH=1024 just measure-profile
measure-profile: build-decode
    ./tools/box.sh "${BLOOMERY_PROFILE_DEPTH:+BLOOMERY_PROFILE_DEPTH=$BLOOMERY_PROFILE_DEPTH} ${BLOOMERY_PROFILE_LEVELS:+BLOOMERY_PROFILE_LEVELS='$BLOOMERY_PROFILE_LEVELS'} bash tools/ref/profile-measure.sh"

# 디코드 스텝의 스레드별 perf 표(리드 전용): 임대·증인 아래, 프리필이 끝난 뒤 pid에 붙어 cpu-clock으로 뜬다.
# `perf report --tid`는 메인 스레드의 dot 커널을 통째로 빼고 스핀만 보여 줬으므로(perf 6.8) `perf script`로 집계한다.
# PERF_SECS(기본 2.0)·PERF_TOP·PERF_ANNOTATE·PERF_CALLERS·PERF_KEEP.
perf-decode *ARGS: build-decode
    ./tools/box.sh 'bash tools/ref/perf-decode.sh {{ARGS}}'

# The reference harnesses (C++ linked to ggml), run to write the dumps gate-qdot reads. gate-qdot runs no harness and
# reads no tree, only the stored dumps; this recipe needs a clone of the reference tree at its pin, so it runs at
# onboarding or when the pin moves. build-qdot-ref.sh builds the x4 harness row linked to ik's kernel tables and runs
# the reference harnesses: the *-ik-dot.txt dumps and the q5_K to_float rows under $BLOOMERY_DATA/ref/ are its output.
# q5_K is not in V2-Lite, so it reads the V4.1 first shard. The *_rate harnesses are only built: running them is a
# measurement.
build-ref:
    ./tools/box.sh 'bash tools/ref/build-qdot-ref.sh'

# The IQ4_XS reference alone: its own ik tree at the commit of tools/ref/iq4xs-ik.pin (made once by
# tools/ref/ik-pin-tree.sh, CPU only), iq4xs_ref linked to it, and the dump with the meta that names the commit.
# It runs only to re-dump the pair (a moved pin), never from a gate; gate-qdot's IQ4_XS clauses read the stored pair
# through the pair reader, and no other dump is touched.
build-ref-iq4xs:
    ./tools/box.sh 'bash tools/ref/build-qdot-ref.sh iq4xs_ref'

# The V4.1 file's r8 sidecar (model::r8file): builds r8conv, then tools/ref/r8-sidecar.sh converts and
# verifies it under the CPU lease — 155.7 GB written beside the source on /models. A tool run, not a
# gate; the user decides when. ARGS: `verify` checks an existing sidecar again without converting.
r8-sidecar *ARGS:
    ./tools/box.sh '{{precheck}} && cargo build --release -p bloomery-model --bin r8conv && bash tools/ref/r8-sidecar.sh {{ARGS}}'

# 의존성 감사. cuda-oxide가 rev로 고정돼 있는지가 핵심이다.
deny:
    ./tools/box.sh 'cargo deny check'

# 오라클 계측기. 1-2부터의 게이트가 읽는 참조 텐서를 $BLOOMERY_DATA/ref/에 만든다.
# ik 빌드가 바뀌면 다시 돌린다 — 참조는 그 빌드의 출력이다.
build-ref-dump:
    ./tools/box.sh 'bash tools/ref/build-dump.sh'

dump-ref:
    ./tools/box.sh 'bash tools/ref/dump.sh'

# GPU 엔진의 오라클: 같은 계측기를 -ngl 99로, $BLOOMERY_DATA/ref_cuda/에. CPU 참조는 건드리지 않는다.
dump-ref-cuda:
    ./tools/box.sh 'BLOOMERY_REF_BACKEND=cuda bash tools/ref/dump.sh'

# V4.1 오라클(B0c): 같은 계측기를 deepseek41 프로필로 돌려 $BLOOMERY_DATA/ref_deepseek41/에 쓴다. CPU 백엔드만
# 쓴다. 프로필의 --defer-experts가 파일 세트 전체의 populate를 건너뛰어 그래프가 닿는 것만 읽는다(page cache가
# 찬 상태에서 1.27 GB; 콜드 읽기량은 재지 않았다). VARIANT(step4, d1, d2와 접미사 -unfused, -every-node)는
# 조용한 프리필 뒤 디코드 한 스텝을 자기 세트에 덤프한다 — models/deepseek41.sh.
dump-ref-v41 *VARIANT:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/dump.sh {{VARIANT}}'

# qwen3moe(Qwen3-30B-A3B-2507) 오라클: 같은 계측기를 qwen3moe 프로필로 돌려 $BLOOMERY_DATA/ref_qwen3moe/에 쓴다(CPU,
# 5토큰). VARIANT(step4, d1k, d4k와 접미사 -every-node)는 조용한 프리필 뒤 디코드 한 스텝을 자기 세트에 덤프한다 —
# models/qwen3moe.sh. d1k·d4k는 $BLOOMERY_DATA/qwen3moe/corpus-prose.ids의 앞 1,025·4,097개 id를 읽는다(sha256 고정).
dump-ref-qwen3moe *VARIANT:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh 'bash tools/ref/dump.sh {{VARIANT}}'

# 같은 5토큰의 ik CUDA 덤프(-ngl 99, box env가 핀한 3090)를 $BLOOMERY_DATA/ref_cuda_qwen3moe/에. 가중치 17.5 GiB가 카드에
# 올라가므로 3090에 다른 프로세스가 없을 때 친다.
dump-ref-qwen3moe-cuda:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh 'BLOOMERY_REF_BACKEND=cuda bash tools/ref/dump.sh'

# Qwen3.6-35B-A3B(qwen35moe) 오라클: ik가 lmstudio Q4_K_M 파일을 CPU로 돌린 노드 덤프(5토큰 배치 세트).
# VARIANT를 주면 조용한 프리필 뒤 디코드 한 스텝을 제 세트로 뜬다(step4, d1k, u1s4, u1s5와 -every-node —
# tools/ref/models/qwen35moe.sh). CPU 임대 아래서 돌므로 카드(docs/cards/q35oracle-dump.card)가 있어야 한다.
dump-ref-qwen35moe *VARIANT:
    BLOOMERY_MODEL=qwen35moe ./tools/box.sh 'bash tools/ref/dump.sh {{VARIANT}}'

# The Qwen3.5 dense (qwen35, Clef's backbone) hidden-state oracle: hidden_ref linked against llama.cpp mainline's build
# (tools/ref/build-hidden.sh), then llama.cpp's result_norm of every position of the first 64, 600 and 4,096 prose ids
# into $BLOOMERY_DATA/ref_qwen35_hidden_p{64,600,4096}/ (the 27B Q4_K_M file; refset family hidden-qwen35) and
# $BLOOMERY_DATA/ref_qwen35_flashq8_hidden_p{64,600,4096}/ (Clef-Flash at bartowski's Q8_0; hidden-qwen35-flash-q8) and
# $BLOOMERY_DATA/ref_qwen35_lev_hidden_p{64,600,4096}/ (lev at ggml-org's Q4_K_M, the 4B geometry with a tied head; hidden-qwen35-lev),
# tools/ref/hidden.sh. Each dump puts its whole file on the card box.sh puts in view; no lease (a functional oracle). `--cpu-twin` writes each
# set's CPU twin into <set>.cpu/ instead (no card, 16 threads): the oracle's own floor the gate's bands come from.
build-ref-hidden:
    BLOOMERY_MODEL=qwen35 ./tools/box.sh 'bash tools/ref/build-hidden.sh'

dump-hidden-qwen35 *SETS:
    BLOOMERY_MODEL=qwen35 ./tools/box.sh 'bash tools/ref/hidden.sh {{SETS}}'

# The dense Qwen3.8-27B (qwen38d: general.architecture qwen35, lmstudio's Q4_K_M) logits oracle's binary: dense_logits_ref
# (tools/ref/dense_logits_ref.cpp) linked against llama.cpp mainline's build in the qwen35 profile's tree, which
# tools/ref/emb2/oracle-tree.sh proves is the pinned commit's build (nothing is built in the tree); into target/release of the
# box's directory, where tools/gpu-gate.sh runs it (tools/ref/build-dense-logits.sh).
build-dense-logits-ref:
    BLOOMERY_MODEL=qwen38d ./tools/box.sh 'bash tools/ref/build-dense-logits.sh'

# The qwen38d logits oracle sets (tools/ref/dense-logits.sh): mainline's logits after the first 64 and 4,096 prose ids and after
# each of the 32 ids that follow them (teacher forced), into $BLOOMERY_DATA/ref_qwen38d_logits_p{64,4096}/ (refset family
# logits-qwen38d). Each dump puts the whole file on the card (the A6000 unless BLOOMERY_CARD says otherwise; its gate lock); no
# lease (a functional oracle). `--cpu-twin` writes each set's CPU twin into <set>.cpu/ instead (no card, 16 threads): the oracle's
# own floor a gate's band is derived from (`python3 tools/ref/dense-logits.py floor <set>`).
dump-logits-qwen38d *SETS:
    case " {{SETS}} " in *" --cpu-twin "*) card=3090 ;; *) card=${BLOOMERY_CARD:-a6000} ;; esac; BLOOMERY_CARD=$card BLOOMERY_MODEL=qwen38d ./tools/box.sh 'bash tools/ref/dense-logits.sh {{SETS}}'

# The qwen38nv logits oracle sets (tools/ref/dense-logits.sh, profile tools/ref/models/qwen38nv.sh): mainline's logits on the GGUF twin
# of the Qwen3.8-27B NVFP4 fixture cut after the first 64 and 4,096 prose ids and after each of the 32 ids that follow them (teacher
# forced), into $BLOOMERY_DATA/ref_qwen38nv_logits_p{64,4096}/ (refset family logits-qwen38nv). The same dense_logits_ref binary as
# build-dense-logits-ref, and the twin's size and sha256 pinned in tools/ref/dense-logits.py TARGETS first. Each dump puts the whole
# file on the card (the A6000 unless BLOOMERY_CARD says otherwise; its gate lock); no lease (a functional oracle). `--cpu-twin`
# writes each set's CPU floor into <set>.cpu/ instead (no card, 16 threads), what the fixture gate's band is derived from
# (`python3 tools/ref/dense-logits.py floor <set>`).
dump-logits-qwen38nv *SETS:
    case " {{SETS}} " in *" --cpu-twin "*) card=3090 ;; *) card=${BLOOMERY_CARD:-a6000} ;; esac; BLOOMERY_CARD=$card BLOOMERY_MODEL=qwen38nv ./tools/box.sh 'bash tools/ref/dense-logits.sh {{SETS}}'

# Nanbeige4.3-33B (nanbeige43: general.architecture llama, bartowski's Q4_K_M) logits oracle's binary: the same dense_logits_ref as
# build-dense-logits-ref (one source, one mainline tree and pin; the device arch comes from the writer's target), built under this profile
# (tools/ref/models/nanbeige43.sh) into target/release of the box's directory (tools/ref/build-dense-logits.sh).
build-dense-logits-ref-nanbeige43:
    BLOOMERY_MODEL=nanbeige43 ./tools/box.sh 'bash tools/ref/build-dense-logits.sh'

# The nanbeige43 logits oracle sets (tools/ref/dense-logits.sh): mainline's logits after the first 64 and 4,096 prose ids of this
# vocabulary ($BLOOMERY_DATA/nanbeige43/corpus-prose.ids) and after each of the 32 ids that follow them (teacher forced), into
# $BLOOMERY_DATA/ref_nanbeige43_logits_p{64,4096}/ (refset family logits-nanbeige43). Each dump puts the whole file on the card (the
# A6000 unless BLOOMERY_CARD says otherwise; its gate lock); no lease (a functional oracle). `--cpu-twin` writes each set's CPU twin
# into <set>.cpu/ instead (no card, 16 threads): the oracle's own floor a gate's band is derived from
# (`python3 tools/ref/dense-logits.py floor <set>`).
dump-logits-nanbeige43 *SETS:
    case " {{SETS}} " in *" --cpu-twin "*) card=3090 ;; *) card=${BLOOMERY_CARD:-a6000} ;; esac; BLOOMERY_CARD=$card BLOOMERY_MODEL=nanbeige43 ./tools/box.sh 'bash tools/ref/dense-logits.sh {{SETS}}'

# Clef-Flash image input, the oracle's binary: dump_mtmd (tools/ref/clefvis/dump_mtmd.cpp) linked against llama.cpp mainline's libmtmd in the qwen35 profile's tree (tools/ref/clefvis/build-clefvis.sh).
build-clefvis-ref:
    BLOOMERY_MODEL=qwen35 ./tools/box.sh 'bash tools/ref/clefvis/build-clefvis.sh'

# Clef-Flash image input, the oracle sets (tools/ref/clefvis/clefvis.sh): mainline mtmd's preprocess (ref_clefvis_preproc), tower taps (ref_clefvis_taps), hidden states of three prompts (ref_clefvis_hidden_c*, with the prose control ref_clefvis_prose_c* and the bf16-rows control ref_clefvis_bf16rows_c*) into $BLOOMERY_DATA; SETS names base sets, `--cpu-twin` writes the CPU twins (<set>.cpu) and `--ids` the prompts' ids by the release's tokenizer (both without a card), `--ref-d` set D: the release's answers on the A6000. The card runs go through the A6000's gate lock; no lease.
dump-ref-clefvis *ARGS:
    case " {{ARGS}} " in *" --ids "*|*" --cpu-twin "*) card=3090 ;; *) card=${BLOOMERY_CARD:-a6000} ;; esac; BLOOMERY_CARD=$card BLOOMERY_MODEL=qwen35 ./tools/box.sh 'bash tools/ref/clefvis/clefvis.sh {{ARGS}}'

# Qwen3.6 / Qwen3.8 image input, the oracle's tree: llama.cpp mainline at 36a73916e in /home/user/llama.cpp-36a73916 (tools/ref/qvis/build-lcpp-qvis.sh; detached, pid, log and rc under /root/lcpp-qvis), beside Clef's 53ed051ce tree.
build-qvis-lcpp:
    ./tools/box.sh 'setsid -f bash tools/ref/qvis/build-lcpp-qvis.sh </dev/null >/dev/null 2>&1'

# MiniCPM-V 4.7 image input, the oracle's tree: llama.cpp mainline at 358a420e in /home/user/llama.cpp-358a420e, the same script as the Qwen tree (tools/ref/qvis/build-lcpp-qvis.sh) with the pin, tree and sentinel directory by environment; detached, pid, log and rc under /root/lcpp-mc47. Mainline gained `minicpmv4_7` at 69f201a20; the Qwen tree (36a73916e) has none.
build-mc47-lcpp:
    BLOOMERY_BOX_ENV='LCPP_BUILD_PIN=358a420ec4ed59b6b0be08b1d1f71dd478b99a99 LCPP_BUILD_TREE=/home/user/llama.cpp-358a420e LCPP_BUILD_DIR=/root/lcpp-mc47' ./tools/box.sh 'setsid -f bash tools/ref/qvis/build-lcpp-qvis.sh </dev/null >/dev/null 2>&1'

# Qwen3.6 / Qwen3.8 / GLM-5.3-Flash image input, the oracle's binary: dump_mtmd linked against that tree's libmtmd and libllama-common, with its chat mode (tools/ref/clefvis/build-clefvis.sh). One binary, $BLOOMERY_DATA/bin/dump_mtmd_qvis, serves all three seats; CLEFVIS_OUT=<dir> (in BLOOMERY_BOX_ENV) builds into another directory for a test.
build-qvis-ref:
    BLOOMERY_TIER=fixture BLOOMERY_MODEL=qwen35moe ./tools/box.sh 'bash tools/ref/clefvis/build-clefvis.sh'

# Qwen3.6 (MODEL qwen35moe, the fixture tier: the seat's real file retired 2026-11-18, so its sets are the fixture's, fx_ref_qwen35moe_vis_*, dumped from the fixture text model and the synthetic mmproj; the real qwen35moe_vis_* sets are still in place for refset-check until they are deleted with their families) or Qwen3.8 (qwen4exp, the real tier) image input, the oracle sets (tools/ref/clefvis/clefvis.sh, tools/ref/qvis/cases.tsv): the tower's output end (<pfx>_taps), hidden states of three chat prompts (…_hidden_c*, with the prose control …_prose_c* — Qwen3.8 only, the fixture seat's gate reads none — and the bf16-rows control …_bf16rows_c*) and 32 greedy decode steps after two of them (…_decode_c*) into $BLOOMERY_DATA; SETS names base sets, `--cpu-twin` writes the CPU twins (<set>.cpu) and `--ids` the chat ids of every request by llama-server's own path (…_chatids_*, both without a card). The card runs go through the card's gate lock (CLEFVIS_BOUND is the whole call's bound); no lease.
dump-ref-qvis MODEL *ARGS:
    tier=real; if [ {{MODEL}} = qwen35moe ]; then tier=fixture; fi; case " {{ARGS}} " in *" --ids "*|*" --cpu-twin "*) card=3090 ;; *) card=${BLOOMERY_CARD:-a6000} ;; esac; BLOOMERY_TIER=$tier BLOOMERY_CARD=$card BLOOMERY_MODEL={{MODEL}} ./tools/box.sh 'bash tools/ref/clefvis/clefvis.sh {{ARGS}}'

# The synthetic qwen3vl encoder file of the Qwen3.6 image-input seat's fixture tier (vision::arch::qwen3vl::fixture): the loader's own header and tensor table with seeded values, 334 tensors at the qwen35moe fixture's width 2,048, written to /models/fixtures-mainline/qwen35moe (ARGS: another --out path, --seed N). The bytes are a function of the seed alone, and the digest test of `cargo test -p bloomery-vision` pins them; the closing line's sha256 is what the seat's fx families and tools/ref/clefvis/profile.sh pin. Plain cargo (the vision crate links no device code); no card, no lease.
fixture-mmproj *ARGS:
    ./tools/box.sh 'cargo build --release -p bloomery-vision --bin fixture_mmproj && mkdir -p /models/fixtures-mainline/qwen35moe && target/release/fixture_mmproj /models/fixtures-mainline/qwen35moe/mmproj-fixture-bf16.gguf {{ARGS}}'

# MiniCPM-V 4.7 image input, the oracle's binary: dump_mtmd (tower, hidden and chat arms) linked against the 358a420e tree's libmtmd and libllama-common (tools/ref/clefvis/build-clefvis.sh, the minicpmv47 row of tools/ref/clefvis/profile.sh) into $BLOOMERY_DATA/bin/dump_mtmd_mc47; CLEFVIS_OUT=<dir> (in BLOOMERY_BOX_ENV) builds into another directory for a test.
build-mc47-ref:
    BLOOMERY_MODEL=minicpmv47 ./tools/box.sh 'bash tools/ref/clefvis/build-clefvis.sh'

# MiniCPM-V 4.7 image input, the oracle sets (tools/ref/clefvis/clefvis.sh, the minicpmv47 seat of profile.sh, images tools/ref/clefvis/images-minicpmv47.tsv, cases cases-minicpmv47.tsv, requests requests-minicpmv47.jsonl): the tiles' preprocess (ref_minicpmv47_vis_preproc) and the tower's graph nodes of every tile (ref_minicpmv47_vis_taps; a row <image>/t<k>/<node>, k = 0 the overview, 1.. the slices), the hidden states of three chat prompts (ref_minicpmv47_vis_hidden_mc1..3; result_norm of every position and the four position lanes) and, with `--ids`, the ids llama-server's chat path gives each request (ref_minicpmv47_vis_chatids_mc1..3, the ids files the hidden sets read) into $BLOOMERY_DATA; SETS names base sets, `--cpu-twin` writes the CPU twins (<set>.cpu, no card). The card run goes through the card's gate lock (CLEFVIS_BOUND is the whole call's bound); no lease.
dump-ref-mcvis *ARGS:
    case " {{ARGS}} " in *" --ids "*|*" --cpu-twin "*) card=3090 ;; *) card=${BLOOMERY_CARD:-a6000} ;; esac; BLOOMERY_CARD=$card BLOOMERY_MODEL=minicpmv47 ./tools/box.sh 'bash tools/ref/clefvis/clefvis.sh {{ARGS}}'

# Inkling 2 Mini image input, the oracle's binary: dump_mtmd (the tower, ids and chat arms) linked against llama.cpp mainline's libmtmd and libllama-common at 59b716523 (a CUDA build; tools/ref/clefvis/build-clefvis.sh, the inkling2 row of tools/ref/clefvis/profile.sh) into $BLOOMERY_DATA/bin/dump_mtmd_ink2v. The tree is the profile's INK2V_LCPP: name it in BLOOMERY_BOX_ENV='INK2V_LCPP=<tree>' on a machine whose tree is elsewhere (this recipe holds no path); CLEFVIS_OUT=<dir> (in BLOOMERY_BOX_ENV) builds into another directory for a test. One compile, no card. [measured once, ws: 5.8 s]
build-ink2v-ref:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=90 BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/clefvis/build-clefvis.sh'

# Inkling 2 Mini image input (mtmd `inkling2v`), the oracle sets (tools/ref/clefvis/clefvis.sh, the inkling2 seat of profile.sh, images tools/ref/clefvis/images-inkling2.tsv, request tools/ref/clefvis/requests-inkling2.jsonl; refset families in crates/refset/src/arch/inkling2/vis.rs): the padded canvas of five images (ref_inkling2_vis_preproc), the tower's 27 nodes of each in the oracle's raster row order (ref_inkling2_vis_taps: patch_embd, embeddings, pre_ln, layer_out-0..22 and projected) and, with `--ids`, the ids llama-server's chat path gives the request (ref_inkling2_vis_chatids_i1) into $BLOOMERY_DATA; SETS names base sets, `--cpu-twin` writes the CPU twins (<set>.cpu, no card). The card run goes through the card's gate lock (CLEFVIS_BOUND is the whole call's bound); no lease. The text file is opened for its vocabulary only. [measured once, ws's one card: tower 2.8 s, CPU twin 8.9 s]
dump-ref-ivis *ARGS:
    case " {{ARGS}} " in *" --ids "*|*" --cpu-twin "*) lane=none ;; *) lane=any ;; esac; BLOOMERY_Q_CARD=$lane BLOOMERY_Q_PRED_S=60 BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/clefvis/clefvis.sh {{ARGS}}'

# The exaone-moe oracle (the patched llama.cpp tree, tools/ref/models/exaone-moe.sh): the fixture GGUF's node dumps
# (4 prompts, 32 greedy tokens each) into $BLOOMERY_DATA/ref_exaone_{a,b,c,d}, under docs/cards/exaone-dump.card.
dump-ref-exaone-moe:
    BLOOMERY_MODEL=exaone-moe ./tools/box.sh 'bash tools/ref/exaone-moe-dump.sh'

# links tools/ref/cb_dump.cpp against the exaone-moe oracle tree (models/exaone-moe.sh names it and its patch)
build-exaone-lcpp:
    BLOOMERY_MODEL=exaone-moe ./tools/box.sh 'bash tools/ref/exaone-moe-dump.sh --build'

# The Amazon Ergo oracle's tree (tools/ref/models/ergo.sh LCPP, LCPP_COMMIT): mainline llama.cpp at 9cc2807ba, fetched and built out of tree
# once (tools/ref/build-lcpp-commit.sh: CPU, shared libraries, llama-tokenize and llama-completion; a tree at another commit is refused,
# the lease is probed and never taken, 75 while a sitting runs). Prints the libllama md5 the sets' `# build` line names.
# Predicted wall [derived: no earlier CPU build of a mainline tree on this box was timed in these cards; ~150 compile units of
# libllama, ggml-cpu and the two tools at 16 niced jobs]: 4-12 min, bound 30 min.
build-ergo-lcpp:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=720 BLOOMERY_MODEL=ergo ./tools/box.sh '. tools/ref/ref-paths.sh && bash tools/ref/build-lcpp-commit.sh build "$LCPP" "$LCPP_COMMIT"'

# links tools/ref/cb_dump.cpp against the ergo oracle tree (models/ergo.sh names it): seconds, no lease
build-ergo-dumper:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=60 BLOOMERY_MODEL=ergo ./tools/box.sh 'bash tools/ref/ergo-dump-build.sh'

# The Amazon Ergo oracle sets (refset family lcpp-ergo; tools/ref/ergo-dump.sh has the layout and the taps): mainline on the CPU over the
# five prompts of tools/ref/data/ergo from one load of the cut's GGUF twin (`just cut-ergo-gguf`, 9.1 GB), into
# $BLOOMERY_DATA/ref_ergo_{a,b,c,d,e}: every tap for a, the layer taps for b, c and d, the window's edge for e (the one prompt past the
# 512-key sliding window), the top-40 logprobs and 32 greedy tokens (16 for e). Run `just build-ergo-lcpp` and `just build-ergo-dumper`
# first. Under the CPU lease and its exclusive card: BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/ergo-dump.card' just dump-ref-ergo;
# DUMP_DRY=1 in that variable prints the dump and stops before the lease. The sets are the GGUF's, one file in every tier:
# BLOOMERY_TIER=fixture is refused by name. Predicted wall 0.5-4 min (docs/cards/ergo-dump.card).
dump-ref-ergo:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=180 BLOOMERY_MODEL=ergo ./tools/box.sh 'bash tools/ref/ergo-dump.sh'

# EmbeddingGemma 2 (gemma-embedding2, its tower gemma4v), the oracle's tree: llama.cpp mainline at 6868a52cb in /home/user/llama.cpp-6868a52c, the same script as the Qwen tree (tools/ref/qvis/build-lcpp-qvis.sh) with the pin, tree, sentinel directory and targets by environment (llama-server and llama-tokenize besides the libraries); detached, pid, log and rc under /root/lcpp-emb2.
build-emb2-lcpp:
    BLOOMERY_BOX_ENV='LCPP_BUILD_PIN=6868a52cb337450658006ad2f9281c2eb63f1666 LCPP_BUILD_TREE=/home/user/llama.cpp-6868a52c LCPP_BUILD_DIR=/root/lcpp-emb2 LCPP_BUILD_TARGETS=llama,mtmd,llama-common,llama-server,llama-tokenize' ./tools/box.sh '[ "$(id -u)" = 0 ] || { echo "build-emb2-lcpp: this recipe requires root on the box (/root/lcpp-emb2 and /home/user); run build-lcpp-qvis.sh directly with writable LCPP_BUILD_DIR and LCPP_BUILD_TREE on a local machine" >&2; exit 2; }; setsid -f bash tools/ref/qvis/build-lcpp-qvis.sh </dev/null >/dev/null 2>&1'

# Mistral Large 4 (mistral-large4), the oracle's tree: llama.cpp mainline at 78feec062 (the merge of PR 31376) in /home/user/llama.cpp-ml4, the same script as the Qwen tree (tools/ref/qvis/build-lcpp-qvis.sh) with the pin, tree, sentinel directory and targets by environment, the CPU backend alone (LCPP_BUILD_CPU_ONLY=1) and the tools the smoke and the tokenizer oracle run (llama-cli, llama-completion, llama-tokenize); detached, pid, log and rc under /root/lcpp-ml4. The node dumper links this tree's libraries (`just build-ref-mistrallarge4`).
build-ml4-lcpp:
    BLOOMERY_BOX_ENV='LCPP_BUILD_PIN=78feec062d50ec9e8940244cac918ac4480b60cb LCPP_BUILD_TREE=/home/user/llama.cpp-ml4 LCPP_BUILD_DIR=/root/lcpp-ml4 LCPP_BUILD_CPU_ONLY=1 LCPP_BUILD_TARGETS=llama,llama-common,llama-cli,llama-completion,llama-tokenize' ./tools/box.sh '[ "$(id -u)" = 0 ] || { echo "build-ml4-lcpp: this recipe requires root on the box (/root/lcpp-ml4 and /home/user); run build-lcpp-qvis.sh directly with writable LCPP_BUILD_DIR and LCPP_BUILD_TREE on a local machine" >&2; exit 2; }; setsid -f bash tools/ref/qvis/build-lcpp-qvis.sh </dev/null >/dev/null 2>&1'

# EmbeddingGemma 2, the oracle's binary: dump_emb2 (tools/ref/emb2/dump_emb2.cpp) linked against that tree's libmtmd and libllama (tools/ref/clefvis/build-clefvis.sh, the gemma-embedding2 row of tools/ref/clefvis/profile.sh) into $BLOOMERY_DATA/bin/dump_emb2; CLEFVIS_OUT=<dir> (in BLOOMERY_BOX_ENV) builds into another directory for a test.
build-emb2-ref: (build-embedding-ref "gemma-embedding2")

# EmbeddingGemma v1 links the common dumper against the same mainline tree as v2.
build-emb1-ref: (build-embedding-ref "gemma-embedding")

# The model profile owns the files and oracle tree; both encoders share this build.
build-embedding-ref MODEL:
    BLOOMERY_MODEL={{MODEL}} ./tools/box.sh 'bash tools/ref/clefvis/build-clefvis.sh'

# EmbeddingGemma 2, the oracle sets (tools/ref/emb2/emb2.sh; refset families in crates/refset/src/arch/gemma_embedding2) into $BLOOMERY_DATA: every text case's token rows, pooled vector and layer taps (ref_gemma_embedding2_text), the image cases' tower taps and rows (ref_gemma_embedding2_tower), llama-server's /v1/embeddings vectors of both (ref_gemma_embedding2_server), and the CPU twins of all three (.cpu). The text cases and their ids are the tokenizer oracle's gemma4 set: `just dump-ref-tokenizer gemma4` first. STEPS names some of text, tower, server, text.cpu, tower.cpu and server.cpu (none: all six). The card steps go through the card's gate lock (EMB2_BOUND is the call's and each step's bound); no lease.
dump-ref-emb2 *STEPS: (dump-ref-embedding "gemma-embedding2" STEPS)

# Gemma4a host mel from synthetic decoded PCM, using the existing pinned mainline tree.
dump-ref-emb2-mel:
    ./tools/box.sh 'bash tools/ref/emb2/mel.sh'

# Gemma4a soft rows from the pinned audio projector, using the E9 mel set.
dump-ref-emb2-audio:
    ./tools/box.sh 'bash tools/ref/emb2/audio.sh'

# Audio tower: bounded mel chunks, Conformer soft rows and clean/tapped equality.
gate-gpu-gemma4a:
    ./tools/box.sh 'bash tools/gate.sh --gpu --oxide --release -p bloomery-gpu-gemma4a --lib -- --include-ignored'
    ./tools/box.sh 'bash tools/gate.sh --oxide --release -p bloomery-gpu-gates --features gemma4a --bin gate_gemma4a'
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gemma4a --release --bin gate_gemma4a && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_gemma4a'

# Host-only audio preprocessing: mel bits, chunk boundaries and tower token counts.
gate-emb2-mel:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-vision --lib --test gemma4a -- --include-ignored --nocapture'

# EmbeddingGemma v1: text, server and text.cpu sets; no image tower.
dump-ref-emb1 *STEPS: (dump-ref-embedding "gemma-embedding" STEPS)

# The common EmbeddingGemma writer, selected by model architecture.
dump-ref-embedding MODEL *STEPS:
    BLOOMERY_MODEL={{MODEL}} ./tools/box.sh 'bash tools/ref/emb2/emb2.sh {{STEPS}}'

# GLM-5.3-Flash image input (mtmd `glm5v`), the oracle sets on the fixture tier (tools/ref/clefvis/clefvis.sh, the glm5next seat of profile.sh): the preprocess (fx_ref_glm5next_vis_preproc) and the tower's output nodes (…_taps), hidden states of three chat prompts (…_hidden_c*) and 32 greedy decode steps after two of them (…_decode_c*), the chat ids (…_chatids_*, with --ids), into $BLOOMERY_DATA. The text model is the fixture's copy in mainline's spelling, /models/fixtures-mainline/glm5next (tools/ref/gguf-respell.py); SETS names base sets, `--cpu-twin` writes the CPU twins and `--ids` the chat ids (both without a card). The card runs go through the card's gate lock; no lease.
dump-ref-glmv *ARGS:
    case " {{ARGS}} " in *" --ids "*|*" --cpu-twin "*) card=3090 ;; *) card=${BLOOMERY_CARD:-a6000} ;; esac; BLOOMERY_TIER=fixture BLOOMERY_CARD=$card BLOOMERY_MODEL=glm5next ./tools/box.sh 'bash tools/ref/clefvis/clefvis.sh {{ARGS}}'

# Nemotron 3.5 Bolt image input, the oracle's binary: dump_mtmd (the tower arm) linked against the mainline tree cd0a5b6a1 (the nemotron_h_moe profile's, a CPU build) in /home/user/llama.cpp-mainline-bolt (tools/ref/clefvis/build-clefvis.sh, the nemotron_h_moe row of tools/ref/clefvis/profile.sh) into $BLOOMERY_DATA/bin/dump_mtmd_l5, the binary every seat of that tree shares; CLEFVIS_OUT=<dir> (in BLOOMERY_BOX_ENV) builds into another directory for a test, and a run of the sets then names it the same way.
build-bolt-ref:
    BLOOMERY_MODEL=nemotron_h_moe ./tools/box.sh 'bash tools/ref/clefvis/build-clefvis.sh'

# Nemotron 3.5 Bolt image input (mtmd `nemotron_omni`, the RADIO tower), the oracle sets (tools/ref/clefvis/clefvis.sh, the nemotron_h_moe seat of profile.sh, images tools/ref/clefvis/images-bolt.tsv; refset families in crates/refset/src/arch/nemotron_h_moe/vis.rs): the preprocess (ref_nemotron_h_moe_vis_preproc) and the tower's per-block nodes (ref_nemotron_h_moe_vis_taps) into $BLOOMERY_DATA. The oracle tree has no CUDA backend, so a set is the CPU run (`--cpu`, the default of this recipe): no card lock, no twin, no lease; the 24 GB text file is read for its vocabulary only.
dump-ref-boltvis *ARGS:
    BLOOMERY_MODEL=nemotron_h_moe ./tools/box.sh "bash tools/ref/clefvis/clefvis.sh --cpu {{ARGS}}"

# Mistral Large 4 image input, the oracle's binary: dump_mtmd (the tower arm) linked against the mainline tree 78feec062 in /home/user/llama.cpp-ml4 (the model profile's LCPP, a CPU build; tools/ref/clefvis/build-clefvis.sh, the mistral-large4 row of tools/ref/clefvis/profile.sh) into $BLOOMERY_DATA/bin/dump_mtmd_ml4; CLEFVIS_OUT=<dir> (in BLOOMERY_BOX_ENV) builds into another directory for a test. One compile, no card.
build-ml4vis-ref:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=90 BLOOMERY_MODEL=mistral-large4 ./tools/box.sh 'bash tools/ref/clefvis/build-clefvis.sh'

# Mistral Large 4 image input (mtmd `pixtral`), the oracle sets (tools/ref/clefvis/clefvis.sh, the mistral-large4 seat of profile.sh, images tools/ref/clefvis/images-ml4.tsv; refset families in crates/refset/src/arch/mistrallarge4/vis.rs): the preprocess (ref_mistrallarge4_vis_preproc) and the tower's output end, the last block's `layer_out` and `embd` (ref_mistrallarge4_vis_taps), into $BLOOMERY_DATA. The oracle tree has no CUDA backend, so a set is the CPU run (`--cpu`, the default of this recipe): no card lock, no twin, no lease; the 223 GB text file is read for its vocabulary only.
dump-ref-ml4vis *ARGS:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=600 BLOOMERY_MODEL=mistral-large4 ./tools/box.sh "bash tools/ref/clefvis/clefvis.sh --cpu {{ARGS}}"

# GLM-5.3-Flash(glm5next) 오라클: 같은 덤프 도구를 glm5next 프로필로, ik를 CPU로 돌려 5토큰 배치 세트를
# $BLOOMERY_DATA/ref_glm5next/에 뜬다. VARIANT(step4, d1k, d3kdsa, d16kdsa, d256kdsa와 -every-node 접미사)를 주면 조용한 프리필 뒤 디코드 한 스텝을
# 제 세트로 뜬다 — models/glm5next.sh. d1k는 $BLOOMERY_DATA/glm5next/corpus-prose.ids의 첫 1,025개 id를 읽는다(sha256 핀);
# d256kdsa는 fixture에서만 뜬다(`just dump-ref-fixture glm5next d256kdsa`): 실제 파일의 262,142 CPU 프리필은 덤프 상한을 넘으므로 이 레시피는 이름으로 거절한다.
# 덤프마다 199.7 GB 샤드 집합 전체를 CPU 임대 아래서 올리므로 카드가 있어야 한다
# (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/glmref-dump.card').
dump-ref-glm5next *VARIANT:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'bash tools/ref/real-only.sh dump-ref-glm5next && bash tools/ref/dump.sh {{VARIANT}}'

# 같은 5개 id를 ik의 CUDA 백엔드로 $BLOOMERY_DATA/ref_cuda_glm5next/에, TF32는 끈다(NVIDIA_TF32_OVERRIDE=0: 없으면 이 모델에서
# ik CUDA의 top-1 일치가 0.896이었다, rig-log 2026-09-15). 이대로는 돌 수 없다: dump.sh의 -ngl 99가 199.7 GB 파일을 카드 한 장에
# 올리므로 CUDA 세트에는 배치 계획이 먼저 필요하다. GPU 소비자는 아직 없다.
dump-ref-glm5next-cuda:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'bash tools/ref/real-only.sh dump-ref-glm5next-cuda && NVIDIA_TF32_OVERRIDE=0 BLOOMERY_REF_BACKEND=cuda bash tools/ref/dump.sh'

# The GLM HF map oracle (tools/ref/glm5next-hf-map.py) into $BLOOMERY_DATA/ref-glm5next-hf-map, by HTTP range reads of
# nvidia/GLM-5.3-Flash-NVFP4 and unsloth's GLM-5.3-Flash UD-Q4_K_XL at the revisions the family pins: the checkpoint's shard
# headers and small F32/BF16 tensors, the GGUF's tensor table and the same tensors. About 30 MB; no lease, no card.
# `just gate-glm5next-hf-map` reads it. The writer refuses an existing set directory.
dump-ref-glm5next-hf-map:
    ./tools/box.sh 'bash tools/ref/real-only.sh dump-ref-glm5next-hf-map && python3 tools/ref/glm5next-hf-map.py "$BLOOMERY_DATA/ref-glm5next-hf-map"'

# The Qwen3.8 NVFP4 oracle (tools/ref/qwen4exp-nvfp4-oracle.py, refset family hf-qwen4exp-nvfp4) into
# $BLOOMERY_DATA/hf-qwen4exp-nvfp4/: the forward of nvidia/Qwen3.8-Flash-Next-NVFP4 at the family's revision in transformers'
# qwen4_exp, f32 on the CPU, with the weights the prepared split holds, on the batch set's ids and on IDS, a file of the 3,001
# ids of ref_qwen4exp_d3k (its `# tokens` line). One decoder layer is resident at a time (about 13 GiB of the folder read a
# layer); no card. QWEN4EXP_NVFP4_PY (in BLOOMERY_BOX_ENV) names a Python with torch, numpy, safetensors and transformers at the
# script's TRANSFORMERS_REV. `just gate-gpu-qwen4exp-nvfp4` reads the sets. BLOOMERY_TIER=fixture runs the same forward on the
# profile's cut of four layers (tools/fixture-cuts/qwen38nvfp4.json) into $BLOOMERY_DATA/fx_hf-qwen4exp-nvfp4/ (refset family
# fx-hf-qwen4exp-nvfp4), each set naming the cut's first shard and its `# fixture` line.
dump-ref-qwen4exp-nvfp4 IDS *ARGS:
    BLOOMERY_MODEL=qwen4exp-nvfp4 ./tools/box.sh 'if [ "${BLOOMERY_TIER:-real}" = fixture ]; then . tools/ref/ref-paths.sh && fixture_dump_tier dump-ref-qwen4exp-nvfp4 && __l=$(fixture_line dump-ref-qwen4exp-nvfp4) && set -- --model "$MODEL" --out "$BLOOMERY_DATA/${SET_PREFIX}hf-qwen4exp-nvfp4" --fixture-line "$__l"; else set -- --model /models/nvidia__Qwen3.8-Flash-Next-NVFP4/fc694b54fb0174e0913e6adf86691ef85a4ead47 --out "$BLOOMERY_DATA/hf-qwen4exp-nvfp4"; fi && "${QWEN4EXP_NVFP4_PY:-python3}" tools/ref/qwen4exp-nvfp4-oracle.py "$@" --prose {{IDS}} {{ARGS}}'

# ik's node dump of a family's fixture file (glm5next, qwen4exp, qwen35moe, deepseek41), into $BLOOMERY_DATA/fx_<the real twin's set>
# (refset's fixture families): the same dumper and profile as the family's real recipe, the fixture first shard as the model,
# the fixture file's `# fixture` line in the header (refset-check --fixture-line), and in the long variants (d1k, d3k, d3kdsa,
# d16kdsa, d256kdsa) ik's routes for the prefill's positions (dump_ref --prefill-routes). No VARIANT is the batch set; a VARIANT is the
# real recipe's (step4, step4-every-node, d1k, d3k, d3kdsa, d16kdsa, d256kdsa; deepseek41: step4-every-node, d1n-every-node,
# d1-every-node, d2-every-node). BLOOMERY_TIER=fixture is required (in the real tier: exit 64; the real sets have their own
# recipes). Under the CPU lease and a card (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/fxoracle-dump.card'); DUMP_DRY=1 in
# that variable prints the dump and stops before the lease. Under BLOOMERY_FIXTURE_VARIANT=<tag> (tools/fixture-variants.tsv; not the
# VARIANT argument) the model is that fixture variant's file and the sets are fx_<tag>_<the real twin's set>, beside the base's.
dump-ref-fixture FAMILY *VARIANT:
    BLOOMERY_MODEL={{FAMILY}} ./tools/box.sh '[ "${BLOOMERY_TIER:-real}" = fixture ] || { echo "dump-ref-fixture: this recipe needs BLOOMERY_TIER=fixture, got ${BLOOMERY_TIER:-real}; it dumps the fixture files, and the real sets have their own recipes (exit 64)" >&2; exit 64; } && bash tools/ref/dump.sh {{VARIANT}}'

# The fixture variant TAG of FAMILY's fixture (tools/fixture-variants.tsv: glm5next iq4xs): the fixture requantized by ik's
# llama-quantize to the tag's type map, every other tensor bit for bit, into /models/fixture-variants/TAG/<fixture dir>/
# (tools/ref/fixture-requant.sh has the steps and the refusals; `fixture variant-check` holds the written file to its source;
# an existing output is refused). The variant is then run with BLOOMERY_FIXTURE_VARIANT=TAG under BLOOMERY_TIER=fixture, and its
# oracle sets are dumped by the recipes below under the same two variables (their sets carry the tag: fx_TAG_...).
# BLOOMERY_BOX_ENV='REQUANT_SRC=<file.gguf> …' requantizes that file in the fixture's place, for a family whose fixture is a folder
# (muse-glimmer glimgsq); its gate names the variant's file itself.
fixture-requant FAMILY TAG:
    env -u BLOOMERY_FIXTURE_VARIANT BLOOMERY_MODEL={{FAMILY}} BLOOMERY_TIER=fixture ./tools/box.sh 'bash tools/ref/fixture-requant.sh {{FAMILY}} {{TAG}}'

# The V4.1 fixture's upstream twin and its per-site counterpart (tools/ref/fixture-engram-upstream.sh has the steps): the
# fixture with its Engram in llama.cpp's layout, its table rows and kv transcoded exactly to Q6_K
# (tools/ref/engram-relayout.py), and the fixture's own layout carrying the twin's numbers (`relayout --per-site`), each
# with its card budget planned on its own file, into fixture-variants/engram-upstream/<fixture dir>/ and its per-site/
# beside the variants (`engram-relayout.py twin`; no variant tag names them). gate-gpu-ds41-engram-layout reads them. An
# existing twin is refused.
fixture-engram-upstream:
    env -u BLOOMERY_FIXTURE_VARIANT BLOOMERY_MODEL=deepseek41 BLOOMERY_TIER=fixture ./tools/box.sh 'bash tools/ref/fixture-engram-upstream.sh'

# The Inkling 2 fixture as llama.cpp master's converter spells the same model (`inkling2_loop`: `fixture other-form`, every weight's
# bytes the fixture's), beside it as <stem>.llama-cpp.gguf, which gate-inkling2-e2e's clause master_form_is_the_same_model loads.
# Under BLOOMERY_FIXTURE_VARIANT the variant's file and its own twin. A file that is there already is kept when it is the same.
fixture-inkling2-llama-cpp:
    BLOOMERY_MODEL=inkling2 BLOOMERY_TIER=fixture ./tools/box.sh '. tools/ref/ref-paths.sh && cargo build --release -p bloomery-model-hf --bin fixture && target/release/fixture other-form "$FIXTURE_FILE" "${FIXTURE_FILE%-00001-of-00001.gguf}.llama-cpp.gguf"'

# The V4.1 original-format fixture folder at <fixture root>/v41-folder (the reader gate-gpu-ds41-tp opens), written by
# `fixture ds41-folder` from the Hub repo at the pinned revision: each shard a sparse file of its listed size with its
# header at the front, read by HTTP Range into a temporary folder beside the output and removed after the write, so
# nothing but the fixture is stored. The revision is the one /models/DeepSeek-V4.1-Flash-fp8's MANIFEST holds (all 48
# shard digests match the listing at it). The header read is seconds and megabytes; the write is the writer's own
# (Shape::default: nine layers, every expert, ff 1024; the summary line prints its exact data bytes).
fixture-ds41-folder:
    ./tools/box.sh 'cargo build --release -p bloomery-model-hf --bin fixture && ./target/release/fixture ds41-folder deepseek-ai/DeepSeek-V4.1-Flash@314113f8a7dadb388215396ba5fbee2c610a04d6 "${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/v41-folder"'

# The MTP draft oracles' dumper, GLM-5.3-Flash's and Qwen3.8-Flash-Next's: dump_mtp linked against the ik tree that
# carries the glm5next MTP graph on upstream's qwen4exp one (the glm5next profile's GLM_MTP_IK at GLM_MTP_SHA, checked
# clean); `cmake --build` of its libllama and libcommon first (nothing to do when current). Under the CPU lease:
# BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/glmmtpref-dump.card'.
build-ref-dump-mtp:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'bash tools/ref/build-dump-mtp.sh'

# Every node ik's MTP context computes while the target decodes 64 positions after the first 64 prose ids, one draft
# token a round, into $BLOOMERY_DATA/ref-mtp/prose64_n64_k1/ (refset family mtp-glm5next). ik on the CPU, CUDA hidden,
# under the CPU lease and the same card; the set is installed from staging only with its `# complete` trailer.
dump-ref-mtp-glm5next:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'bash tools/ref/dump-mtp.sh'

# Qwen3.8-Flash-Next MTP draft oracle: the same dump_mtp (built by `just build-ref-dump-mtp`) under the qwen4exp profile,
# the shared draft file beside the target (-md): every node ik's MTP context computes while the target decodes 64
# positions after the first 64 prose ids, one draft token a round, into $BLOOMERY_DATA/ref-mtp/qwen4exp_prose64_n64_k1/
# (refset family mtp-qwen4exp). ik on the CPU, CUDA hidden, under the CPU lease and its card
# (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/mtp-qwen4exp-dump.card'); installed from staging only with its
# `# complete` trailer.
dump-ref-mtp-qwen4exp:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh 'bash tools/ref/dump-mtp.sh'

# The MTP draft oracle of a family's fixture file (glm5next, qwen4exp), into $BLOOMERY_DATA/ref-mtp/fx_<the real twin's set>:
# dump-mtp.sh with the fixture first shard as the target, the fixture file's `# fixture` line in the header and, for qwen4exp, the
# draft file beside the fixture target (GLM's draft is the target itself). Needs dump_mtp built from this tree
# (`just build-ref-dump-mtp`). BLOOMERY_TIER=fixture is required (in the real tier: exit 64; `just dump-ref-mtp-glm5next` and
# `dump-ref-mtp-qwen4exp` are the real sets'). Under the CPU lease and a card, as every dump; DUMP_DRY=1 in BLOOMERY_BOX_ENV
# prints the dump and stops before the lease. Under BLOOMERY_FIXTURE_VARIANT=<tag> the target is that fixture variant's file and the
# set is ref-mtp/fx_<tag>_<the real twin's set>.
dump-ref-mtp-fixture FAMILY:
    BLOOMERY_MODEL={{FAMILY}} ./tools/box.sh '[ "${BLOOMERY_TIER:-real}" = fixture ] || { echo "dump-ref-mtp-fixture: this recipe needs BLOOMERY_TIER=fixture, got ${BLOOMERY_TIER:-real}; it dumps the fixture files, and the real sets have their own recipes (exit 64)" >&2; exit 64; } && bash tools/ref/dump-mtp.sh'

# Qwen3.8-Flash-Next(qwen4exp) 오라클: 같은 덤프 도구를 qwen4exp 프로필로, ik를 CPU로 돌려 5토큰 배치 세트를
# $BLOOMERY_DATA/ref_qwen4exp/에 뜬다. VARIANT(step4, d1k, d3k와 -every-node 접미사)를 주면 조용한 프리필 뒤 디코드 한 스텝을
# 제 세트로 뜬다 — models/qwen4exp.sh. d1k와 d3k는 $BLOOMERY_DATA/qwen4exp/corpus-prose.ids의 첫 1,025개와 3,001개 id를
# 읽는다(sha256 핀). d3k의 스텝은 위치 3,000이라 QSA 층이 인덱서가 고른 셀만 본다.
# 덤프마다 111.3 GB 샤드 집합 전체를 CPU 임대 아래서 올리므로 카드가 있어야 한다
# (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/q38ref-dump.card').
dump-ref-qwen4exp *VARIANT:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh 'bash tools/ref/dump.sh {{VARIANT}}'

# The MiMo-V2.6-Flash (mimo2) oracle tree: /home/user/ik-mimo2, ik 043ced9a (the fused attn_qkv load) with the
# one shared-oracle commit upstream lacks cherry-picked, checked by patch-id and configured as that tree, built under
# the CPU lease, then dump_ref linked against it into $BLOOMERY_DATA/bin-mimo2 (tools/ref/build-ik-mimo2.sh; it
# writes the tree's PROVENANCE). BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/ikmimo2-build.card'.
build-ref-dump-mimo2:
    BLOOMERY_MODEL=mimo2 ./tools/box.sh 'bash tools/ref/build-ik-mimo2.sh'

# The mimo2 oracle: the same dumper under the mimo2 profile, ik on the CPU, the 5-id batch set into
# $BLOOMERY_DATA/ref_mimo2/. A VARIANT (step4, d1k, d4096, each with an -every-node suffix) dumps one decode
# step after a quiet prefill into a set of its own (models/mimo2.sh); d1k and d4096 read the first 1,025 and
# 4,097 ids of $BLOOMERY_DATA/mimo2/corpus-prose.ids (sha256 pin): d1k is the first depth past the 128-id
# sliding window, d4096 runs the nine full-attention layers over a deep context. Each dump pages in the whole
# 167.4 GB split set under the CPU lease, so it needs a card
# (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/mimoref-dump.card'). The profile's tree is the mimo2
# oracle tree and its dump_ref the one in bin-mimo2 (build-ref-dump-mimo2).
dump-ref-mimo2 *VARIANT:
    BLOOMERY_MODEL=mimo2 ./tools/box.sh 'bash tools/ref/dump.sh {{VARIANT}}'

# The same 5 ids on ik's CUDA backend into $BLOOMERY_DATA/ref_cuda_mimo2/. Not runnable as it stands: dump.sh's
# -ngl 99 puts the 167.4 GB file on one card, so a CUDA set needs a placement first. No GPU consumer yet.
dump-ref-mimo2-cuda:
    BLOOMERY_MODEL=mimo2 ./tools/box.sh 'BLOOMERY_REF_BACKEND=cuda bash tools/ref/dump.sh'

# ref_io.h's option parser, token reader and raw writer (tools/ref/ref_io_test.cpp). No card, no llama.cpp.
test-ref-io:
    g++ -std=c++17 -Wall -o "${TMPDIR:-/tmp}/ref_io_test" tools/ref/ref_io_test.cpp && "${TMPDIR:-/tmp}/ref_io_test"

# Nemotron 3 Nano 4B last-position logits, mainline on the CPU (ik has no nemotron_h). nemotron_ref
# links the existing mainline build (tools/ref/build-nemotron-ref.sh, run under either nemotron profile; it does not rebuild it) and
# writes $BLOOMERY_DATA/ref-nemotron-logits (refset family ref-nemotron-logits). CUDA stays hidden.
# No card: the lane is none.
build-ref-nemotron:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=90 BLOOMERY_MODEL=nemotron_h ./tools/box.sh 'bash tools/ref/build-nemotron-ref.sh'

dump-ref-nemotron:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=600 BLOOMERY_MODEL=nemotron_h ./tools/box.sh 'bash tools/ref/dump-nemotron.sh'

# Mainline llama.cpp's chat layer as an oracle: tools/ref/chat_parse_ref.cpp renders one user turn through a chat
# template and parses a generation as llama-server parses it (content, reasoning, tool calls). It links mainline's
# existing build (tools/ref/build-chat-parse-ref.sh) into $BLOOMERY_DATA/bin/chat_parse_ref. No card: the lane is none.
build-ref-chat-parse:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=60 ./tools/box.sh 'bash tools/ref/build-chat-parse-ref.sh'

# Nemotron 3.5 Bolt (nemotron_h_moe) last-position logits: the same scripts as the Nano's under the nemotron_h_moe profile, which names its
# own mainline tree (/home/user/llama.cpp-mainline-bolt, cd0a5b6a1) and so its own binary (nemotron_ref_moe). The 22 GB file on the CPU
# into $BLOOMERY_DATA/ref-nemotron-moe-logits (refset family ref-nemotron-moe-logits). `BLOOMERY_TIER=fixture just dump-ref-nemotron-moe`
# dumps the same prompts on the Bolt fixture into $BLOOMERY_DATA/fx_ref-nemotron-moe-logits (fx-ref-nemotron-moe-logits), with each
# MoE layer's last-position experts.
build-ref-nemotron-moe:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=90 BLOOMERY_MODEL=nemotron_h_moe ./tools/box.sh 'bash tools/ref/build-nemotron-ref.sh'

dump-ref-nemotron-moe:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=312 BLOOMERY_MODEL=nemotron_h_moe ./tools/box.sh 'bash tools/ref/dump-nemotron.sh'

# LFM3-1.7B oracle: llama.cpp mainline at 19cce6919, the commit that added `lfm3` (ik has none), in a tree of its own,
# /home/user/llama.cpp-19cce691: the same script as the Qwen tree (tools/ref/qvis/build-lcpp-qvis.sh) with the pin, tree, sentinel
# directory and targets by environment, so the md5s the nemotron_h logits family pins stay where they are. Detached, pid, log and rc
# under /root/lcpp-lfm3; the rc file is the end (0 built). The pin and tree are the lfm3 profile's (tools/ref/models/lfm3.sh).
build-lfm3-lcpp:
    BLOOMERY_BOX_ENV='LCPP_BUILD_PIN=19cce6919992fdffd92e0ac152caaf1e2b8f254e LCPP_BUILD_TREE=/home/user/llama.cpp-19cce691 LCPP_BUILD_DIR=/root/lcpp-lfm3 LCPP_BUILD_TARGETS=llama,mtmd,llama-common,llama-tokenize,llama-bench' ./tools/box.sh '[ "$(id -u)" = 0 ] || { echo "build-lfm3-lcpp: this recipe requires root on the box (/root/lcpp-lfm3 and /home/user); run build-lcpp-qvis.sh directly with writable LCPP_BUILD_DIR and LCPP_BUILD_TREE on a local machine" >&2; exit 2; }; setsid -f bash tools/ref/qvis/build-lcpp-qvis.sh </dev/null >/dev/null 2>&1'

# LFM3-1.7B's three GGUF files (Q4_K_M, Q8_0, BF16) at the profile's Hugging Face revision into /data/models/LFM3-1.7B-GGUF, checked against
# the table's bytes and sha256, and the REVISION file beside them (tools/ref/fetch-lfm3.sh). A file that matches stays. The queue's
# 300 s is derived (6.41 GB at an assumed 100 MB/s plus the sha256 pass); the box's link is not measured.
fetch-lfm3:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=300 BLOOMERY_MODEL=lfm3 ./tools/box.sh 'bash tools/ref/fetch-lfm3.sh'

# LFM3-1.7B last-position logits, mainline on the CPU: nemotron_ref (tools/ref/nemotron_ref.cpp) linked against the lfm3 tree's
# build (tools/ref/build-nemotron-ref.sh under the lfm3 profile; it does not rebuild the tree) into $BLOOMERY_DATA/bin/nemotron_ref_lfm3,
# and its `build` line is the two md5s crates/refset/src/arch/lfm3 pins. Run after build-lfm3-lcpp's rc is 0. No card: the lane is none.
build-ref-lfm3:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=90 BLOOMERY_MODEL=lfm3 ./tools/box.sh 'bash tools/ref/build-nemotron-ref.sh'

# The three sets of the three files, one after the other (tools/ref/dump-lfm3.sh over tools/ref/dump-nemotron.sh): ten prompts each,
# into $BLOOMERY_DATA/ref-lfm3-logits (Q4_K_M), ref-lfm3-q8-logits and ref-lfm3-bf16-logits (refset families of those names). CUDA
# stays hidden. The queue's 600 s is derived, not measured: 6,499 prompt tokens a file at about 2.9 GFLOP a token (the header's
# shapes), over an assumed 80 prompt tokens/s for the Q4_K_M file at -t 8 and slower for Q8_0 and BF16; that rate is the one term
# the run measures.
dump-ref-lfm3:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=600 BLOOMERY_MODEL=lfm3 ./tools/box.sh 'bash tools/ref/dump-lfm3.sh'

# Solar-Open2-250B oracle: solar2_dump linked against the existing PAI build (llama.cpp 6ea215d17 + prometheusAIR's solar_open2 patch,
# /home/user/llama.cpp-solar2), which this does not rebuild (tools/ref/solar2-dump-build.sh); the binary and its build record land in
# $BLOOMERY_DATA/bin.
build-ref-solar2:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=60 BLOOMERY_MODEL=solar-open2 ./tools/box.sh 'bash tools/ref/solar2-dump-build.sh'

# The Solar-Open2 oracle sets (refset family pai-solar2; tools/ref/solar2-dump.sh has the layout): the PAI tree on the CPU over the
# four prompts of tools/ref/data/solar2 from one load of the 151.8 GB Q4_K_M file, into $BLOOMERY_DATA/ref_solar2_{a,b,c,d}: each layer's
# taps for a, each layer output for b and c, the last logits row for all four, the top-40 logprobs and 64 greedy tokens. Predicted wall
# 2-4 min, under the CPU lease and its card (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/solar2-dump.card'); DUMP_DRY=1 in
# that variable prints the dump and stops before the lease. `BLOOMERY_TIER=fixture just dump-ref-solar2` dumps the same prompts on the
# fixture into $BLOOMERY_DATA/fx_ref_solar2_{a,b,c,d}.
dump-ref-solar2:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=240 BLOOMERY_MODEL=solar-open2 ./tools/box.sh 'bash tools/ref/solar2-dump.sh'

# MiniMax-M3-UD-IQ4_XS oracle: minimaxm3_dump (the shared tools/ref/cb_dump.cpp, the Solar-Open2 dumper's source) linked against the
# existing mainline build (llama.cpp cd0a5b6a1, CPU, no patch, /home/user/llama.cpp-mainline-bolt, whose tracked files must be clean),
# which this does not rebuild (tools/ref/minimaxm3-dump-build.sh); the binary and its build record land in $BLOOMERY_DATA/bin.
build-ref-minimaxm3:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=60 BLOOMERY_MODEL=minimax-m3 ./tools/box.sh 'bash tools/ref/minimaxm3-dump-build.sh'

# The MiniMax-M3 oracle sets (refset family lcpp-minimaxm3; tools/ref/minimaxm3-dump.sh has the layout and the taps): mainline on the
# CPU over the five prompts of tools/ref/data/minimaxm3 from one load of the 208.5 GB UD-IQ4_XS file, into
# $BLOOMERY_DATA/ref_minimaxm3_{a,b,c,d,e}: each layer's taps for a, each layer output and the router's expert ids for b and c, the last
# logits row for d, the sparse attention's block scores and selection for e (the only context past 2,048 positions), the top-40 logprobs
# and 64 greedy tokens for a, b and c. Predicted wall 3-10 min, under the CPU lease and its card
# (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/minimaxm3-dump.card'); DUMP_DRY=1 in that variable prints the dump and stops before
# the lease. The file has no fixture: BLOOMERY_TIER=fixture is refused by name. The profile's own model is the M3.1 checkpoint folder, so the
# recipe names the GGUF's first shard as BLOOMERY_REF_MODEL; this route is kept as code and is unverified for M3.1 (`dump-ref-minimaxm31`).
dump-ref-minimaxm3:
    BLOOMERY_REF_MODEL=/models/MiniMax-M3-UD-IQ4_XS/MiniMax-M3-UD-IQ4_XS-00001-of-00006.gguf BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=330 BLOOMERY_MODEL=minimax-m3 ./tools/box.sh 'bash tools/ref/minimaxm3-dump.sh'

# The MiniMax-M3.1-Flash oracle sets (refset family tf-minimaxm31; tools/ref/mm31-dump.sh has the layout and the phases): transformers' own
# MiniMaxM3VL decoder layers in f32 on the CPU over the vendor's checkpoint folder (tools/ref/mm31/dump_tf.py: one layer resident at a time,
# the MXFP8 and NVFP4 matrices dequantized on the fly and checked bit for bit against their libraries), over the five prompts of
# tools/ref/data/minimaxm3, into $BLOOMERY_DATA/ref_minimaxm31_{a,b,c,d,e,e_perhead} (e under the vendor's selection rule, e_perhead under the card
# kernel's); BLOOMERY_TIER=fixture dumps the fixture cut's sets as fx_ref_minimaxm31_*. PHASE is `prefill` (the layer-major pass), `greedy` (the
# token-major continuation of a, b and c, after which every set is installed; a job cut at its bound continues with MM31_RESUME=1 in
# BLOOMERY_BOX_ENV), `all` (both in one job: the cut's) or `selftest` (the dequantization check alone). Each job takes the CPU lease and its card
# (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/minimaxm31-dump.card', the cut's docs/cards/minimaxm31-dump-fixture.card); DUMP_DRY=1 in that
# variable prints the plan and stops before the lease. Predicted wall [derived: the card]: prefill 900 s, greedy 2100 s, the rest 600 s.
dump-ref-minimaxm31 PHASE:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S={{ if PHASE == 'prefill' { '900' } else if PHASE == 'greedy' { '2100' } else { '600' } }} BLOOMERY_MODEL=minimax-m3 ./tools/box.sh 'bash tools/ref/mm31-dump.sh {{PHASE}}'

# Muse-Spark-Open oracle: musespark_dump (the shared tools/ref/cb_dump.cpp) linked against the existing mainline
# build (llama.cpp ba3c05f71, PR 30616's merge, CPU, no patch, /home/user/llama.cpp-muse, whose tracked files
# must be clean), which this does not rebuild (tools/ref/musespark-dump-build.sh); the binary and its build
# record land in $BLOOMERY_DATA/bin.
build-ref-musespark:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=60 BLOOMERY_MODEL=muse-spark ./tools/box.sh 'bash tools/ref/musespark-dump-build.sh'

# The Muse-Spark-Open oracle sets (refset family lcpp-musespark; tools/ref/musespark-dump.sh has the layout and
# the taps): mainline on the CPU over the five prompts of tools/ref/data/musespark from one load of the
# 225.6 GB UD-IQ2_XXS file, into $BLOOMERY_DATA/ref_musespark_{a,b,c,d,e}: every per-layer tap for a, each
# layer output and the router's expert ids for b and c, the last logits row for d, the past-the-window
# context e (2,560 ids against the 2,048 window), the top-40 logprobs and greedy tokens. The prompt ids are
# the muse tree's llama-tokenize on the file (the script's header has the command); they are taken once and
# kept in tools/ref/data/musespark. Predicted wall 10-15 min [derived: the script's header], under the CPU
# lease and its card (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/musespark-dump.card'); DUMP_DRY=1 in
# that variable prints the dump and stops before the lease. `BLOOMERY_TIER=fixture just dump-ref-musespark`
# dumps the same prompts on the fixture into $BLOOMERY_DATA/fx_ref_musespark_{a,b,c,d,e}.
dump-ref-musespark:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=900 BLOOMERY_MODEL=muse-spark ./tools/box.sh 'bash tools/ref/musespark-dump.sh'

# Muse Glimmer 1.5 oracle: glimmer_dump (the shared tools/ref/cb_dump.cpp) linked against the existing mainline build (llama.cpp
# e922afc6e, PR 35153's merge, CPU, no patch, /root/llamacpp-glimmer, whose tracked files must be clean and whose build directory is
# the profile's LCPP_BUILD_DIR), which this does not rebuild (tools/ref/glimmer-dump-build.sh); the binary and its build record land
# in $BLOOMERY_DATA/bin.
build-ref-glimmer:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=60 BLOOMERY_MODEL=muse-glimmer ./tools/box.sh 'bash tools/ref/glimmer-dump-build.sh'

# The Muse Glimmer 1.5 oracle sets of mainline llama.cpp (refset family lcpp-glimmer; tools/ref/glimmer-dump.sh has the layout and
# the taps): the CPU forward over the four prompts of tools/ref/data/glimmer on Meta's INT4 Q4_K file, from one load, into
# $BLOOMERY_DATA/ref_glimmer_{a,b,c,d}: every per-layer tap for a, each layer's output for b and c, d (2,200 ids, a decode-step
# prompt past the 2,048 window) each layer's output and attention output at its last position, the top-40 logprobs and the 24 greedy
# tokens. No lease (a functional dump, nothing in it timed; REF_DUMP_LEASE=1 in BLOOMERY_BOX_ENV takes it). The file is GGUF, which
# the fixture tier cannot cut: BLOOMERY_TIER=fixture stops by name (the cut's oracle is `just dump-ref-glimmer-nvfp4`).
dump-ref-glimmer:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=300 BLOOMERY_MODEL=muse-glimmer ./tools/box.sh 'bash tools/ref/real-only.sh dump-ref-glimmer && bash tools/ref/glimmer-dump.sh'

# The Muse Glimmer 1.5 NVFP4 oracle (tools/ref/glimmer-nvfp4-oracle.py, refset family hf-glimmer-nvfp4): the f32 CPU forward of the
# vendor's ModelOpt NVFP4 folder, one decoder layer dequantized at a time, on five sequences (tools/ref/data/glimmer), in two arms
# (w4a16: f32 activations; w4a4: the MLP's inputs through the vendor's static input_scale quantization), into
# $BLOOMERY_DATA/hf-glimmer-nvfp4/hf_glimmer_nvfp4_<sequence>_<arm> (tools/ref/glimmer-nvfp4-dump.sh has the sequences and taps).
# BLOOMERY_TIER=fixture runs the same forward on the profile's cut of four layers (tools/fixture-cuts/glimmer-nvfp4.json) into
# $BLOOMERY_DATA/fx_hf-glimmer-nvfp4/ (refset family fx-hf-glimmer-nvfp4), each set naming the cut's first shard and its `# fixture`
# line. CPU only, no card, no lease. GLIMMER_PY (in BLOOMERY_BOX_ENV) names a Python with torch (CPU), numpy and safetensors; `python3` when unset.
# Wall [measured]: real 4 min (1.6 GB), the cut 25 s (610 MB).
dump-ref-glimmer-nvfp4:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=300 BLOOMERY_MODEL=muse-glimmer ./tools/box.sh 'bash tools/ref/glimmer-nvfp4-dump.sh'

# Mistral Large 4 oracle: mistrallarge4_dump (the shared tools/ref/cb_dump.cpp) linked against the existing mainline
# build (llama.cpp 78feec062, PR 31376's merge, CPU, no patch, /home/user/llama.cpp-ml4, `just build-ml4-lcpp`, whose
# tracked files must be clean), which this does not rebuild (tools/ref/mistrallarge4-dump.sh --build); the binary and its
# build record land in $BLOOMERY_DATA/bin.
build-ref-mistrallarge4:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=60 BLOOMERY_MODEL=mistral-large4 ./tools/box.sh 'bash tools/ref/mistrallarge4-dump.sh --build'

# The Mistral Large 4 oracle sets (refset family lcpp-mistrallarge4; tools/ref/mistrallarge4-dump.sh has the layout and
# the taps): mainline on the CPU over the two prompts of tools/ref/data/mistrallarge4 (18 and 42 ids, the text beside the
# ids) from one load of the 223 GB UD-IQ1_S file, into $BLOOMERY_DATA/ref_mistrallarge4_{a,b}: every per-layer tap, the
# top-40 logprobs and 32 greedy tokens. The prompt ids are the ml4 tree's llama-tokenize on the file (the script's header
# has the command); they are taken once and kept in tools/ref/data/mistrallarge4. Predicted wall 1-4 min
# [derived: docs/cards/mistrallarge4-dump.card], under the CPU lease and its card
# (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/mistrallarge4-dump.card'); DUMP_DRY=1 in that variable prints the
# dump and stops before the lease. `BLOOMERY_TIER=fixture just dump-ref-mistrallarge4` dumps the same prompts on the
# fixture (model::arch::mistrallarge4::fixture: five real layers at a mini width with all 128 experts, `fixture generate`'s
# file under /models/fixtures/mistrallarge4-e128) into $BLOOMERY_DATA/fx_ref_mistrallarge4e128_{a,b}.
# `just dump-ref-mistrallarge4 d3k` dumps the deep set ref_mistrallarge4_d3k instead (real tier only): a quiet prefill of the
# first 3,000 ids of the tokenizer oracle's prose (`just dump-ref-tokenizer mistrallarge4` first) and the nodes of the one step
# at position 3,000, past the indexer's top-k 2,048, so the e2e gate's real tier reads a selection that is a cut. Predicted wall
# 5-13 min [derived: docs/cards/mistrallarge4-d3k-dump.card] (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/mistrallarge4-d3k-dump.card').
# `just dump-ref-mistrallarge4 d3k-scores` dumps the same step into ref_mistrallarge4_d3k_scores with the lightning indexer's
# per-row score (`indexer_score`) among the taps, which the e2e gate's deep clause reads (BLOOMERY_LEASE_CARD=docs/cards/
# mistrallarge4-d3k-scores-dump.card, 5-13 min [derived]).
dump-ref-mistrallarge4 *VARIANT:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S={{ if VARIANT == '' { '300' } else { '540' } }} BLOOMERY_MODEL=mistral-large4 ./tools/box.sh 'bash tools/ref/mistrallarge4-dump.sh {{VARIANT}}'

# The same two oracle sets on the Mix-256G file (refset family lcpp-mistrallarge4-mix256g; 233 GB in six shards,
# /data/moved/models/Mistral-Large-4-1T-A52B-Mix-256G): the profile's file moved by BLOOMERY_REF_MODEL and the sets named
# $BLOOMERY_DATA/ref_mistrallarge4_mix256g_{a,b} by MISTRALLARGE4_TAG, the dumper, tree, prompts and taps the UD-IQ1_S
# recipe's. Predicted wall 1-5 min [derived: docs/cards/mistrallarge4-mix256g-dump.card], under the CPU lease and its card
# (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/mistrallarge4-mix256g-dump.card'); DUMP_DRY=1 in that variable prints
# the dump and stops before the lease. `just dump-ref-mistrallarge4-mix256g d3k` dumps its deep set
# ref_mistrallarge4_mix256g_d3k, [dump-ref-mistrallarge4]'s over the same ids; predicted wall 6-14 min [derived:
# docs/cards/mistrallarge4-mix256g-d3k-dump.card].
dump-ref-mistrallarge4-mix256g *VARIANT:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S={{ if VARIANT == '' { '300' } else { '600' } }} BLOOMERY_MODEL=mistral-large4 BLOOMERY_REF_MODEL=/data/moved/models/Mistral-Large-4-1T-A52B-Mix-256G/Mistral-Large-4-1T-A52B-Mix-256G-00001-of-00006.gguf ./tools/box.sh 'MISTRALLARGE4_TAG=mix256g bash tools/ref/mistrallarge4-dump.sh {{VARIANT}}'

# The V4.1 candidate-mask oracle: ik ed27bf7e (its separate V4.1 graph, V41_SEPARATE) with #2507's fix cherry-picked, at
# /home/user/ik-cand, and a dump_ref linked against it in $BLOOMERY_DATA/bin-cand; the ik build runs under the CPU lease
# (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/candref-build.card'). `just dump-ref-v41 d1c-unfused-every-node` and the
# `-sep` variants dump from it (tools/ref/models/deepseek41.sh).
build-ref-ik-cand:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/build-ik-cand.sh'

# 오라클 세트의 정수 사본 검사(B0c): 정수 텐서마다 무손실 사본이 있고, f32 파일이 그 값의 RNE인가.
# 인자는 세트 디렉터리(기본 $BLOOMERY_DATA/ref). V2-Lite의 ref는 v1이라 사본이 없어 빨강이다 — just gate에 넣지 않는다.
check-int-twins *ARGS:
    ./tools/box.sh 'python3 tools/ref/check-int-twins.py {{ARGS}}'

# V4.1 라우터 추적(B10): 토큰 스트림을 프리필로 흘려, 층마다 토큰별로 고른 expert 여섯을 $BLOOMERY_DATA/router/<이름>/에
# 쓴다. CPU 임대 안에서 돌고 30분에서 끊는다. CORPUS가 `oracle`이면 오라클의 다섯 토큰으로 돌려 덤프의 id와 정수로
# 맞춰 본다. 인자는 러너 머리글 참조(--name, --chunk, --max-tokens, --top-k-only).
trace-router CORPUS *ARGS:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/router-trace.sh {{CORPUS}} {{ARGS}}'

# GLM-5.3-Flash의 라우터 추적: trace-router와 같고, 코퍼스는 $BLOOMERY_DATA/glm5next/corpus-<이름>.ids(GLM 토크나이저),
# 세트 이름은 glm5next-<이름>이다(V4.1 세트와 한 디렉터리를 쓴다).
trace-router-glm5next CORPUS *ARGS:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'bash tools/ref/router-trace.sh {{CORPUS}} {{ARGS}}'

# Qwen3.8-Flash-Next의 라우터 추적: trace-router와 같고, 코퍼스는 $BLOOMERY_DATA/qwen4exp/corpus-<이름>.ids(Qwen3.8 토크나이저),
# 세트 이름은 qwen4exp-<이름>이다.
trace-router-qwen4exp CORPUS *ARGS:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh 'bash tools/ref/router-trace.sh {{CORPUS}} {{ARGS}}'

# MiMo-V2.6-Flash의 라우터 추적: trace-router와 같고, 코퍼스는 $BLOOMERY_DATA/mimo2/corpus-<이름>.ids(MiMo 토크나이저),
# 세트 이름은 mimo2-<이름>이다. 0번 층이 dense라 세트는 1–47층을 담는다(router-coverage.py는 --layers 1-47).
# 마지막 층의 attention이 출력 행만 남기고 FFN이 도므로 프로파일(models/mimo2.sh)이 --all-logits를 붙인다.
trace-router-mimo2 CORPUS *ARGS:
    BLOOMERY_MODEL=mimo2 ./tools/box.sh 'bash tools/ref/router-trace.sh {{CORPUS}} {{ARGS}}'

# ik 트리 하나의 wikitext-2 퍼플렉서티(c2048, 4청크, CPU만)를 서빙하는 V4.1 파일로 CPU 임대 아래서 잰다.
# 두 트리를 연달아 돌리면 포트의 A/B다. ARGS: --chunks N.
# 그 밖의 ARGS: --ctx N, --batch N, --ubatch N, --kld-base(KLD 기준 파일을 쓴다), --kld <기준 태그>(그 파일에 대한 KLD) — 러너 머리글.
ik-ppl TREE TAG *ARGS:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/ik-ppl.sh {{TREE}} {{TAG}} {{ARGS}}'

# 1단계 서브블록 게이트. 각 라운드가 자기 것 하나만 소유한다. gate-ops는 bloomery-model 라이브러리의 단위 시험도
# 같이 돈다(--lib, --include-ignored) — 그것을 도는 레시피가 따로 없다.
gate-ops:
    ./tools/box.sh 'bash tools/gate.sh -p bloomery-model --lib --test ops -- --include-ignored --nocapture'

# The V2-Lite sub-block gates that run in the debug profile (their debug_assert!s are coverage), one cargo call that runs every
# target even when an earlier one is red: the MLA attention (attn), the dense FFN and the shared expert (ffn), the MoE block
# (moe) and the output head (head), each against the oracle's staged tensors.
gate-ds2-debug:
    ./tools/box.sh 'bash tools/gate.sh -p bloomery-model --no-fail-fast --test attn --test ffn --test moe --test head -- --ignored --nocapture'

# The V2-Lite assembled-model gates, one cargo call in the release profile that runs every target even when an earlier one is red:
# the 27 blocks end to end in a debug build would take minutes, and Rust does not reassociate f32, so the numbers do not depend
# on the profile.
# forward: 1-4 조립 게이트.
# kv: 1-5 KV 캐시 게이트: 캐시가 있는 경로와 없는 경로의 로짓이 비트 동일한가.
# derived: Derived 게이트: 토큰과 무관한 wk_b Q8_0 재양자화를 로드시 한 번으로 옮겼다 —
# 사전 계산이 값을 바꾸지 않는다. 블록은 참조 구현(테스트 안의 예전 두 루프)과
# 바이트 동일, step(명시적 Derived)과 forward(래퍼)의 로짓은 비트 동일.
# prompts: 1-4 판정 게이트: 프롬프트 32개의 argmax를 ik와 대조한다. just argmax-ref가 먼저다.
gate-ds2-release:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --no-fail-fast --test forward --test kv --test derived --test prompts -- --ignored --nocapture'

# The CPU engine's host gates in the release profile: one cargo call for the three that take libtest's default threads (alloc, mt,
# r8file; --include-ignored because most of r8file's tests are not ignored), then profile's own call, whose --test-threads=1 keeps
# the gate body's set_var from racing its child helper tests (the test file's SAFETY comment). Both calls run, and the recipe is
# red when either is.
# alloc: 할당 게이트: 정상 상태 디코드 스텝 하나가 할당자를 몇 번 부르는가(전 스레드 합).
# 속도를 지키는 게이트는 없지만 이 원인 하나는 정수로 환원된다 — 메인 스레드가
# 할당·0 채우기를 하는 동안 워커 전부가 논다.
# mt: 행 병렬 게이트: 스레드 수(1/3/32)가 로짓을 한 비트도 안 바꾸는가. BLOOMERY_THREADS는
# 프로세스당 한 번 읽히므로 자식 프로세스 재실행으로 덤프를 뽑아 바이트 비교한다
# (tests/mt.rs의 패턴 설명 참조).
# r8file: r8 사이드카(model::r8file) 게이트: gguf::write로 쓴 합성 두 샤드 원본에서 변환, Sidecar::open, verify가
# 통과하고, 원본과의 식별 차이와 변환 거부는 모두 이름으로 거부된다. r8conv 바이너리는 변환부터 검증까지
# 끝까지 돈다. 호스트 티어 적재는 원본이 달라진 사이드카를, 호스트 층은 down까지 담은 사이드카를 이름으로
# 거부한다. 모델 파일은 읽지 않는다.
# profile: 1-5 프로파일러 게이트: 계측이 로짓을 한 비트도 안 바꾸고, 스텝 시간의 80% 이상을 커버하며,
# 세 site가 전부 살아 있는가.
gate-model-host:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --no-fail-fast --test alloc --test mt --test r8file -- --include-ignored --nocapture; multi=$?; bash tools/gate.sh --release -p bloomery-model --test profile -- --ignored --nocapture --test-threads=1; single=$?; echo "gate-model-host rc: multi $multi single $single"; [ "$multi" = 0 ] && [ "$single" = 0 ]'

# B1a 배치 게이트: V4.1 샤드 아홉의 헤더만으로 텐서마다 역할·장치·형식·상주 바이트를 정하고, 설계 §5의 두 안
# ((a) A6000 + DDR4, (b) A6000 0–19층 + 3090 20–39층)이 설계의 핀과 같은지 본다. 텐서 바이트·GPU·임대 없이 초 단위다.
# BLOOMERY_PLACEMENT_TABLE=1이면 텐서별 표도 찍는다. (b′) 시험은 DSpark 드래프트 헤더에서 3090 예약을 읽으므로
# 프로필의 DSPARK_MODEL을 내보낸다.
gate-placement:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-placement && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && bash tools/gate.sh --release -p bloomery-model --test placement -- --include-ignored --nocapture && bash tools/gate.sh --release -p bloomery-placement --lib -- --include-ignored --nocapture'

# B5 메타 게이트. 먼저 층 표 단위 시험을 돌린다: 일부러 깨뜨린 층 표 일곱 개를 ik 적재기의 검사 넷과 우리 거부 둘이
# 각각 깨진 그 층에서 거부해야 한다. 이어서 V4.1의 하이퍼파라미터·텐서 이름(arch/deepseek41/{hparams,names}.rs)을
# ik가 같은 파일에서 읽은 값(적재 출력과 헤더)과 파일의 텐서 목록에 대조한다(층 종류를 ik가 지은 그래프에 대조하던 절은 실제
# 파일의 ik 세트와 함께 은퇴). 헤더만 읽으므로 몇 초면 끝난다.
gate-ds41-meta:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-ds41-meta && bash tools/gate.sh --release -p bloomery-model --lib -- arch::deepseek41 arch::tests --nocapture && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && bash tools/gate.sh --release -p bloomery-model --test ds41_meta -- --ignored --nocapture'

# A published V4.1 set opens as it is: the header's facts under any publisher's spelling, the Engram hash constants as keys or
# tensors, and the Engram tables in the file a header names for them. Headers only, seconds. The pins are the 1017 Q3_K_M set's,
# so BLOOMERY_V41_MODEL=<first shard> opens another publisher's set of the model (ISTA-DASLab's 2.00 bpw shards state the
# same facts), and BLOOMERY_V41_ENGRAM names the companion file when it is not beside the model.
gate-ds41-open:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-ds41-open && bash tools/gate.sh --release -p bloomery-model --test ds41_open -- --ignored --nocapture'

# GLM HF names/dims and converted F32/BF16 values against the map oracle $BLOOMERY_DATA/ref-glm5next-hf-map
# (`just dump-ref-glm5next-hf-map`). The set opens through its refset family (crates/refset/src/arch/glm5next), which
# refuses by name a set of another checkpoint, GGUF or writer, with a file that is not the one written, or never finished.
# No fixture-tier conversion.
gate-glm5next-hf-map:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-glm5next-hf-map && bash tools/gate.sh -p bloomery-model-hf --test glm5next_map -- --ignored hw_glm_map_matches_the_unsloth_gguf --nocapture'

# qwen3moe 메타 게이트: 하이퍼파라미터 거부 단위 시험(합성 헤더) 뒤, arch/qwen3moe가 파일에서 읽은 값을 ik 그래프
# (ref_qwen3moe 매니페스트의 노드 형상·op)와 헤더에 대조하고, 텐서 전부가 역할과 허용 타입을 갖는지 본다. 헤더만, 초 단위.
gate-qwen3moe-meta:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh 'bash tools/ref/real-only.sh gate-qwen3moe-meta && bash tools/gate.sh --release -p bloomery-model --lib -- arch::qwen3moe --nocapture && bash tools/gate.sh --release -p bloomery-model --test qwen3moe_meta -- --ignored --nocapture'

# Muse Spark Open's header gate: the family's unit tests, then the reader on the first shard of the UD-IQ2_XXS file
# (headers only, seconds; the muse-spark profile names it, BLOOMERY_REF_MODEL moves it). No fixture-tier conversion: the
# header test pins the real file's description (its first shard's bytes, 62 layers, hidden 8192), and the fixture tier's
# plan clause is gate-gpu-musespark-load's plan_places_every_expert.
gate-musespark-meta:
    BLOOMERY_MODEL=muse-spark ./tools/box.sh 'bash tools/ref/real-only.sh gate-musespark-meta && bash tools/gate.sh --release -p bloomery-model --lib -- arch::musespark --nocapture && bash tools/gate.sh --release -p bloomery-model --test musespark_meta -- --ignored --nocapture'

# qwen35moe(Qwen3.6-35B-A3B) 헤더 게이트: 리더가 읽은 파일의 서술과 커버리지 검사의 목록(트리가 아직 못 돌리는 인스턴스, 층별).
gate-qwen35moe-meta:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --test qwen35moe_meta -- --ignored --nocapture'

# llama(Nanbeige4.3-33B) header gate: the unit tests of the synthetic headers, then what the reader resolves from the real file
# (the description line by line), what the model needs of a program, and what the coverage check lists for it. Headers only: seconds.
gate-llama-meta:
    BLOOMERY_MODEL=nanbeige43 ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::llama --nocapture && bash tools/gate.sh --release -p bloomery-model --test llama_meta -- --ignored --nocapture'

# lfm3 (LFM3-1.7B Q4_K_M) header gate: the reader's refusals on synthetic headers (a missing key, a wrong conv width, a wrong layer
# pattern, a rope factor table of the wrong length or type, a missing or unclaimed tensor), the roles and the store bytes of each
# layer kind, then what the reader resolves from the real file (the description line by line, the coverage list naming each part
# no program runs, the rope factors' 32 x 1 and 32 x 1e30). Headers only, seconds. No program runs the description yet, so the
# coverage list is printed and its new parts pinned, not empty. No fixture-tier conversion: the file is the fixture (`self`).
gate-lfm3-meta:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::lfm3 arch::classify --nocapture && bash tools/gate.sh --release -p bloomery-model --test lfm3_meta -- --ignored --nocapture'

# mistral-large4 (Mistral Large 4 1T-A52B, unsloth UD-IQ1_S) header gate: the reader's refusals on synthetic headers (a missing key,
# a wrong kv-head count, gating func, index head count, rope scaling, rope width or YaRN log multiplier, a shared first indexer, a KV
# source above its layer, itself a reader or of another rope-ness, a q_lora, a missing, misshaped or unclaimed tensor — a vision
# projector's or a DSpark stage's), the [rope | nope] row permutation, then what the reader resolves from the real shard-1 header,
# checked in beside the test as the fetch's kv/tensor tables and built into a header-only GGUF in the test: the description layer by
# layer (72 layers, 18 NoPE, 9 KV readers of layer 35, 44 full indexers), the coverage list naming each part no program runs, and
# the context bound (2048, the indexer's own top-k); and the fixture clause: the plan of the fixture of the five real layers
# [0, 1, 17, 35, 39] (model::arch::mistrallarge4::fixture) on that header, read back through the reader as the cut (the
# arrays rope [T,T,T,F,F], indexer [T,T,F,T,T], cache map [0,1,2,3,3]) with a map, an array, a key and a type that differ
# refused by name. The DSpark draft's reader on the draft file's own header (`mistrallarge4_dspark`): the 41-tensor statement and its
# bytes, the keys, the fit to the target, and the other two drafts' readers refusing the file by name. Headers only, seconds; the
# 233 GB file itself is not read.
gate-mistrallarge4-meta:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::mistrallarge4 --nocapture && bash tools/gate.sh --release -p bloomery-model --test mistrallarge4_meta -- --nocapture && bash tools/gate.sh --release -p bloomery-model --test mistrallarge4_dspark -- --nocapture'

# Kimi K3's metadata gate (crates/model/tests/kimi_k3_meta.rs): what the header reader resolves from the real file's headers,
# checked in beside the test as the key table of its first shard and the tensor table of its 14 shards (kimi_k3_hdr.kv.json,
# kimi_k3_tensors.tsv) and built into a header-only GGUF in the test: the description layer by layer (93 layers, 24 latent, a bank
# every 12th), the roles of the latent experts' pair and the residual's scores, the quant types by stem, and the fixture clause:
# the plan of the fixture of the four real layers [0, 46, 83, 84] (model::arch::kimi_k3::fixture) on that header, read back
# through the reader as the cut, with a map, a key, a tensor and a type that differ refused by name; the library tests are the
# reader's own (arch::kimi_k3: the keys, dims, types and roles refused by name, the table of types), and the placement's
# (arch::kimi_k3::place: a KDA layer's state and conv ring, a latent layer's 576-wide row a position, an expert's bytes by its
# stacks' types, the tier card and the missing program refused by name; kimi_k3_places_on_the_box: the real header's per-layer
# stores, the file's bytes by home on the box's two cards at both host rooms, and the coverage rows the engine refuses until a
# body runs it). Headers only, seconds; the 14-shard file itself is not read.
gate-kimi-k3-meta:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::kimi_k3 --nocapture && bash tools/gate.sh --release -p bloomery-model --test kimi_k3_meta -- --nocapture'

# Hy4-flash's metadata gate (crates/model/tests/hy4_meta.rs): what the header reader resolves from Tencent's Q4_K_M file's headers,
# checked in beside the test as the key table of its first shard and the tensor table of its two shards (hy4_hdr.kv.json,
# hy4_tensors.tsv) and built into a header-only GGUF in the test: the description layer by layer (42 trunk layers, 12 sparse-attention
# and 30 window, the engram sites 1, 11, 21, 31), the roles (the next-token block unused, the per-layer table gathered), the quant
# types by stem (the table is the scale-less F8_E4M3, id 43), the refusals by name, and the engram hash against a transcription of
# llama.cpp's engram_hash; the fixture clause (crates/model/tests/hy4_fixture.rs): the plan of the five-layer cut [0, 1, 6, 11, 41] of that
# header (model::arch::hy4::fixture) as a header-only file, read by the engine's reader as the cut (the kinds, the minified widths, the
# engram table's primes and its id-43 wire type, every tensor the real layer's in its type) and its refusals by name; the library tests are the
# reader's own (arch::hy4: keys, dims, roles, the stem table; the gguf crate's stem types and id 43; the engram crate's hash).
# Headers only, seconds; the file itself is not read.
gate-hy4-meta:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::hy4 --nocapture && bash tools/gate.sh --release -p bloomery-gguf --lib -- arch::hy_v4_flash id43 --nocapture && bash tools/gate.sh --release -p bloomery-engram --lib -- hash:: --nocapture && bash tools/gate.sh --release -p bloomery-model --test hy4_meta --test hy4_fixture -- --nocapture'

# Cache append safety contracts and model-less plane/ring writer refusals.
gate-gpu-rope-writers:
    ./tools/box.sh 'bash tools/gate.sh --oxide -p bloomery-gpu --release --doc rope_neox::RopeNeoxKernels && bash tools/gate.sh --oxide -p bloomery-gpu-gates --features gpu,mimo2 --release --lib --bin gate_qwen35moe_attn --bin gate_mimo2_flash -- --include-ignored writers --nocapture'

# qwen3moe 커널 게이트 여섯을 한 프로세스(`gate_qwen3moe_kernels`)에서 차례로 돈다(ik CPU 덤프 네 세트: 5토큰 프리필, 깊이
# 4·1,024·4,096의 디코드 스텝). 게이트는 그 바이너리의 모듈(`shared/qwen3moe_<이름>_gate.rs`)이고, 하나가 빨강이어도 나머지는
# 돈다. ARGS에 게이트 이름(rope router down head flash experts)을 주면 그것만 돈다. `rope`는 헤드별 QK RMS 노름과 NEOX 로프·K/V
# 캐시 쓰기(한 런치)를 두 절로, `router`는 소프트맥스 라우터 128/8과 재정규화, 그리고 ubatch 라우터를, `down`은 다운 `_sel`
# (Q6_K, Q4_K)을, `head`는 argmax를 접은 Q6_K 헤드를, `flash`는 GQA 플래시 디코드 두 패스(스칼라·텐서 코어)를, `experts`는
# 체인 커널 셋(Q4_K 임베딩 행(dequant_row·ik inp_embd와 비트 동일), expert gate·up·SwiGLU `_sel`(ffn_moe_gate_par 대조),
# combine(routed_out 대조))을 잰다. 레시피 하나가 바이너리 하나를 돌고, 그 바이너리가 이 게이트들을 모듈로 품는다.
gate-gpu-qwen3moe-kernels *ARGS:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-qwen3moe-kernels && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen3moe_kernels && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen3moe_kernels {{ARGS}}'

# Qwen3.6-35B-A3B MoE 블록: 257행 게이트 라우터(전문가 256 + 공유 전문가 게이트 행), 조인된 257-전문가 스택, K=512 down `_sel`,
# 아홉 슬롯 FFN과 ubatch 경로를 호스트 규칙과 ik 밴드에 맞춘다. ARGS는 `--case <이름>[,…]`.
gate-gpu-qwen35moe-moe *ARGS:
    BLOOMERY_MODEL=qwen35moe ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen35moe_moe && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen35moe_moe {{ARGS}}'

# Qwen3.6-35B-A3B 전 체인 게이트(한 장): 노드 수 핀(디코드 520, 패스 537 + 4m), 디코드 다섯 스텝 = 다섯 행 패스 = eager
# = 리셋 뒤 반복(logits·저장소 비트 동일), 층별 teacher-forced 탭(GDN·어텐션·MoE)과 자유 주행 l_out을 ik 배치 세트에,
# step4·d1k 세트는 ik의 프리필 상태(cache_s·cache_k·cache_v)를 실어 한 스텝을 댄다.
[group('pool')]
gate-gpu-qwen35moe-e2e:
    BLOOMERY_MODEL=qwen35moe ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen35moe_e2e --bin generate_qwen3moe && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen35moe_e2e && bash tools/gate.sh --gpu --oxide -p bloomery-gpu-gates --features gpu --release --bin generate_qwen3moe -- --ignored hw_last_step_keeps_pass_path --nocapture'

# Qwen3.6's placed load on the common card leg's types (`gate_qwen35moe_e2e --common-placed-only`, clause (o9)): the file planned
# with no card expert (the host tier's chain) and at (o)'s budget, the card running every layer's experts by the leg its types name
# (`accepts::qwen35_leg`). Asserted: the planner's counted arena is the load's, the common layers hold card experts, the prompt
# call is the fifth step's bits, each layer's output after five steps stays within the host tier's arithmetic band, and a wide
# unit's logits stand within the band of the host tier's and of the same load's one-token steps. Runs on the fixture variants whose
# routed stacks are a type the dispatch's launches do not run (tools/fixture-variants.tsv); the base fixture runs the dispatch's.
[group('pool')]
gate-gpu-qwen35moe-leg:
    BLOOMERY_MODEL=qwen35moe ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen35moe_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen35moe_e2e --common-placed-only'

# The Qwen3.6 verify gate (one card): a load opened to verify drafted rows (`open_verifying`: a verify record of 8 rows
# beside each delta layer's lane) commits every `accepted` in 1..=m of a verify of m = 4 and 8 rows with no re-feed and no
# copy, and the 16 steps after it give the plain load's ids and last logits bit for bit (graph and eager, a chain of
# commits too); a lookup draft over `Session<Body35>` emits the plain run's 64 ids with partial commits; the plain load's
# store bytes, plan layout bytes and graph node counts equal their header derivation and the verifying load adds exactly
# the records (11,796,480 B); a cut to a checkpoint after a commit; the refusals by name. The real Qwen3.6 file.
[group('pool')]
gate-gpu-qwen35moe-verify:
    BLOOMERY_MODEL=qwen35moe ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-qwen35moe-verify && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen35moe_verify && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen35moe_verify'

# The next-token layer a qwen35 family file carries, as a draft through Body35's layer path, on two files in one run (one load
# and every clause each): Qwen3.6's own (the unsloth UD-Q4_K_M file that carries `blk.40`, a routed MoE; named by
# BLOOMERY_MTP_MODEL and pinned by its general.name and size) and Qwen3.8-27B's (`blk.64`, the trunk's dense SwiGLU; the qwen38d
# profile's MODEL, BLOOMERY_MTP_DENSE_MODEL moves it, pinned by its architecture and size). Per file: the refusals by name at
# open (for Qwen3.6 the plain file, BLOOMERY_REF_MODEL, with no next-token layer; a media load on both), the draft's resident
# bytes against the plan's figure (with the bf16 widening named where the layer has one), the target's token_embd and output
# read in place at their addresses and copied nowhere, the input join at one stream against the host's rounding band and
# its refused stream counts, the draft's token equal to the host argmax of its logits, the refusals on the live draft, and
# how often the draft's token is the target's own next token over a 64-id prompt against a wiring floor. The real files only:
# it needs BLOOMERY_MTP_MODEL (tools/ref/needs-env.sh), which a batch gives as the item's `@BLOOMERY_MTP_MODEL=<path>`, else it
# defers the recipe by name.
[group('pool')]
gate-gpu-qwen35moe-mtp:
    BLOOMERY_MODEL=qwen35moe ./tools/box.sh 'bash tools/ref/needs-env.sh gate-gpu-qwen35moe-mtp BLOOMERY_MTP_MODEL && Q38=$(sed -n "s/^MODEL=\${BLOOMERY_REF_MODEL:-\(.*\)}$/\1/p" tools/ref/models/qwen38d.sh) && test -n "$Q38" && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen35moe_mtp && BLOOMERY_MTP_DENSE_MODEL=${BLOOMERY_MTP_DENSE_MODEL:-$Q38} BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen35moe_mtp'

# The qwen3 serve seat's served drafts: BLOOMERY_DRAFT=dspark on the target BLOOMERY_REF_MODEL names (the
# qwen35moe fixture in the fixture tier), on the renamed copy of it (a file whose general.name differs: a
# draft fits a target by its shapes, not by its name) and with the full-vocabulary synthetic draft
# (borrowing the target's Q6_K head and embedding rows), each target greedy with and without the draft on
# the same prompt, the chat surface under the draft, BLOOMERY_DRAFT=lookup on the target, and the
# cross-target (the mismatched draft), placed, --parallel 2 and qwen3moe refusals. The drafts, the renamed
# copy and the qwen3moe file are the fixture tier's (`fixture dspark` writes the drafts and the copy beside
# the qwen35moe fixture's shards; the real drafts and fine-tunes are gone). No card pin: a fixture's
# whole-card load and its draft fit any card the box holds.
# The card budget the fixture tier exports is unset: every arm plans under the budget it names itself.
gate-gpu-qwen3-dspark:
    BLOOMERY_MODEL=qwen35moe ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_qwen3_dspark && D=target/qwen3-dspark-gate && rm -rf $D && mkdir -p $D && unset BLOOMERY_CARD_BUDGET && bash tools/gpu-gate.sh gate_qwen3_dspark --dir $D'

# A Qwen3.6 DSpark draft (an HF directory; `--draft DIR` names another, else $BLOOMERY_DSPARK_MODEL, else the
# reduced synthetic draft beside the target): the dense layers on the card against a host f64 computation of
# the same layers from the file's bf16 weights (a block of 8 rows over 3 and over 2,100 context rows, the
# window 2,048), the captured pass replaying to the eager bits, the loader's card bytes, the lossless run
# (the drafted ids are the plain run's), the production taps against the eager instrument's layer outputs,
# and the proposed ids through the file's id map. The draft is the fixture tier's (`fixture dspark` writes
# it beside the qwen35moe fixture's shards); the gate lock.
gate-gpu-qwen35-dspark:
    BLOOMERY_MODEL=qwen35moe ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu,dspark-hf --release --bin gate_qwen35_dspark && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen35_dspark'

# The same bin on the MiniCPM-V 4.7 35B-A3B text model (a qwen35moe file with its own vocabulary and a declared, stripped next-token
# layer; profile minicpmv47). ik refuses the file as it is and no ik set was dumped from it, so the gate takes its text path: the
# clauses that read no set (node-count pins, decode = pass = eager = reset bit for bit, the gemv arm, the wide plan, refusals,
# checkpoints, resident slots, the q8_0 cache arm) on the file, the first 32 greedy ids of three prompts (English, Korean, code)
# against ik's on a header-corrected copy, and a `SKIPPED (<clause>)` line for every clause that reads a set. Real file only (no
# fixture of it); the gate lock.
[group('pool')]
gate-gpu-minicpm-text:
    BLOOMERY_MODEL=minicpmv47 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-minicpm-text && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen35moe_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen35moe_e2e'

# The Clef backbone (Qwen3.5 dense, qwen35) gate: the tensor-core decode flash refused at group 6 before any upload,
# then the prompt call's final-norm hidden states (Tail::Hidden) of the first 64, 600 and 4,096 prose ids, each from a
# reset as one GEMM ubatch (the 64 also as eight passes: the gemv arm), against llama.cpp mainline's result_norm on the
# same file (`just dump-hidden-qwen35`), every position within the derived band: the 27B Q4_K_M file (16.5 GB), then
# Clef-Flash at bartowski's Q8_0 (9.5 GB: every site through the launch its type picks), then lev at Q4_K_M (3 GB, the
# 4B geometry with its head tied to the token embedding). Fits either card.
gate-gpu-clef-hidden:
    BLOOMERY_MODEL=qwen35 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-clef-hidden && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_clef_hidden && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_clef_hidden'

# The dense Qwen3.8-27B generation gate (qwen35, either card). Real tier, lmstudio's Q4_K_M (16.5 GB): the load against the header
# derivation without blk.64, the prompt call and forced decode steps' logits rows against mainline's (`just dump-logits-qwen38d`)
# within the bands the oracle's own CPU twin gives, graph = eager = pass, reset, the checkpoint cut with its re-fed tail, and two
# resident slots in one pass against each alone. Fixture tier, the NVFP4 cut folder (tools/fixture-cuts/qwen38nv.json) and its
# GGUF twin: ours on the twin against mainline's logits rows (`just dump-logits-qwen38nv`) within the bands the activation rule's
# derived term and the oracle's own CPU floor give, ours on the folder with its FP8 projections read as Q8_0 equal bit for bit to
# ours on the twin, and ours on the folder as a server opens it (FP8 kept on a card with FP8 products) within the FP8 products'
# own derived band of the twin. The real tier ends with the clauses that read no set and take any file of the family by
# BLOOMERY_REF_MODEL, each alone by its word behind the bin's name: `--only t`, the prompt pass over NVFP4 twins, and `--only s`, the
# dense blocks' products that read two to four rows side by side against the one-row steps, bit for bit. The gate lock; no lease.
gate-gpu-qwen38d:
    BLOOMERY_MODEL=qwen38d ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu,checkpoint --release --bin gate_qwen35_dense && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen35_dense'

# The dense Nanbeige4.3-33B generation gate (llama, bartowski's Q4_K_M, either card, real tier): the same clauses as
# gate-gpu-qwen38d over the Body35 chain on a trunk of attention layers alone (52 layers of 56/8 heads of 128, NORM rope, no head
# norm): the load against the header derivation, the prompt call and forced decode steps' logits rows against mainline's
# (`just dump-logits-nanbeige43`) within the bands the oracle's own CPU twin gives, graph = eager = pass, reset, the cut to any
# position with its re-fed tail (no layer holds a store to copy, so no checkpoint), and two resident slots in one pass against
# each alone. The group of 7 query heads a KV head runs the tensor-core flash only. The gate lock; no lease. The whole-fit verdict's
# cache term is the description layout's sum (`KvLayout::trunk_bytes`); the `kv_planes::` unit tests run first (host only, no card).
# Real tier only until the logits sets are dumped on the nanbeige43 fixture (model::arch::llama::fixture; `fixture fetch nanbeige43`): the
# fixture-dirs row of the profile now names the fixture, and the sets name the real file; the opener goes with the fixture sets' dump.
gate-gpu-llama-dense:
    BLOOMERY_MODEL=nanbeige43 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-llama-dense && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features gpu --lib -- kv_planes:: && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_llama_dense && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_llama_dense'

# The qwen3 seat of bloomery-serve on Nanbeige4.3-33B's Q4_K_M, a `llama` file, with no seat word: `--plan` picks the seat by the
# program that runs the file's description (and `--model ds41` is refused naming `--model qwen3`); one server at ctx 4096 prints the
# qwen3 seat's load and listening records naming `llama`, renders the file's ChatML with one leading <|im_start|> and no added BOS
# (the raw /tokenize door adds it), splits the reply at the <think> span the generation prompt opens (thinking off: no span), renders
# a tool request's block with the file's template (the chat door counts the ids of that rendering) and parses a scripted XML call
# through a scripted engine behind the same template, and answers /completion at temperature 0 with the ids generate_qwen3moe --last-step prints for the
# same ids (run once the server has stopped, the file does not fit a card twice). One card; the gate lock.
gate-gpu-llama-serve:
    BLOOMERY_MODEL=nanbeige43 ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,vision,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_llama_serve && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate_qwen3moe && D=target/llama-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_llama_serve --dir $D'

# Body35's image rows on Clef-Flash at bartowski's Q8_0 (9.5 GB, either card), against the clefvis sets (set B's tower rows
# as the spans' rows; set C's three prompts, their CPU twins and the C'' runs): the unit rows and the text rows a media call
# leaves (a span a unit boundary cuts, at the cut units and at one), set C's positions against ours and the rotation table
# they gather, the table against the host rebuild, a text request on the media load against the text load's (fresh and after
# an image call), a media call on a capturing stream, a call that starts inside an image, the cut back to an image's start
# and a cut inside one, the sequence's record saved and restored, a pass of an image slot and a text slot, a parked sequence
# resumed, a step graph captured at load and replayed after an image call, and the hidden band of set C per region. Real
# file only (the clefvis sets are dumped from it); the gate lock.
gate-gpu-qwen35-media:
    BLOOMERY_MODEL=qwen35 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-qwen35-media && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features vision --release --bin gate_qwen35_media && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen35_media'

# The same bin on the qwen35moe profile's seat, the fixture tier (the real Qwen3.6 seat retired 2026-11-18: the file left
# /models and the verification policy moved its coverage to fixtures): Body35's image rows on the qwen35moe fixture (the
# four-layer cut, whole on one card, refused by name when the whole-fit verdict does not take it) against the fx_ seat's
# oracle sets (mainline's mtmd on the same fixture text model and the synthetic mmproj, `just dump-ref-qvis qwen35moe`):
# set B's tower rows as the spans' rows; set C's three prompts, their CPU twins and the C'' runs for the unit rows, set C's
# positions against ours and the rotation table they gather, the text request on the media load against the text load's, a
# step graph captured at load and replayed after an image call, and the hidden band per region (the real seats'
# multipliers); set F's two decodes (32 greedy steps after c1 and c2): the positions and table rows the steps read against
# F's n_past, and the steps' logits against the same ids through passes of two rows. The exact ids and the decode band are
# the real seats' clauses: the fixture's own CPU twin leaves the CUDA run's ids at step 0, so neither is measurable on
# seeded weights (the gate prints the twin's first divergence instead). Not repeated here: Body35's slot and cache clauses (the dense seat closes them). The gate lock.
# The card budget the fixture tier exports is unset: the seat loads the fixture whole on one card.
gate-gpu-qwen35moe-media:
    BLOOMERY_TIER=fixture BLOOMERY_MODEL=qwen35moe ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-qwen35moe-media && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features vision --release --bin gate_qwen35_media && unset BLOOMERY_CARD_BUDGET && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen35_media'

# Qwen3.8's image input (gate_qwen38_media's doc): Body38's media call on the ubatch walk (`enable_media`, the media load's
# own rotation table) on the UD-Q4_K_XL file, its routed experts on the card's id prefix and the host beyond it, against
# the qwen4exp-vis sets (mainline's mtmd on the same file, `just dump-ref-qvis qwen4exp`): (A) the unit rows of an image
# call (the widened bf16 rows of set B at image positions, a no-span call's rows elsewhere, a span a unit boundary cuts
# read in each unit), (B) set C's positions against ours and the table they gather, (C) the encoder file's identity
# against the text file through the seat's own check (Qwen3.6's projector refused by name, Qwen3.8's accepted), (D) the
# text request on the media load against the text load's, the call-start refusal inside a held image, the cut back to an
# image's start and its refusal inside one, a media call while capturing, the text load's refusals and a step graph
# captured at load and replayed after an image call, (E) set F's two decodes (ids on the prefix its CPU twin agrees on, the
# positions the steps read), (F) the tower's rows through the seat's resident encoder against set B within the tower
# gate's band, and (G) one served answer (`bloomery-serve --model qwen38 --mmproj`: set E's prompt ids, set F's ids or a
# near tie, and the 400 of a server with no --mmproj). The plan runs on the gate card's bytes less the tower's and the
# rotation tables'. Real file only (the sets are dumped from it). A chain member (v41-load, not solo): the host set (the most
# of the file) loads under the big-load lock four times, the text load, the media load and the two servers one after the
# other, and the gate's own plans take the workstation's plan room (PLAN_ROOM), so a neighbour's load moves none of them;
# the two servers plan on the host's reading, which no admitted neighbour (a lane item beside the chain) lowers to the need.
[group('v41-load')]
gate-gpu-qwen38-media:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-qwen38-media && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_qwen38_media && D=target/qwen38-media-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=2400 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen38_media --dir $D'

# The decide seat of bloomery-serve (gate_clef_serve's doc): Clef-Flash at bartowski's Q5_K_M (6.9 GB, the
# `qwen35` file of rev d7f376ea) with the release's head; the six refusals (a qwen35 file with no head, --model
# decide with no head, --model qwen3 with --head, a head config no row knows, a head narrower than the backbone,
# a GGUF of llama.cpp's Clef layout with no decision head) exit before any backbone load, then one
# server answers the suite's first request on its row's route only, speaks llama.cpp's /v1/systemone wire (the
# answer's model is the server's, /v1/models, the engine object, an image with no encoder a 501 with llama.cpp's
# hint), the same body again; then the same quantization in llama.cpp's Clef layout (bartowski's current upload,
# 6.98 GB, the head inside the GGUF in Q8_0; fetched into /root/models/clef-flash/) serves the request with no head
# flag, and its answers equal the same file's with the release's head (the one difference: the head's dtype); then
# the image input on Clef-Flash's Q8_0 file with its bf16 encoder (/root/models/clef-flash/mmproj-*-bf16.gguf): the
# text control with no encoder, the encoder's `vision` record, set D's six requests (the clefvis oracle's, real file
# only: $BLOOMERY_DATA/clefvis/ref) answered in the release's shape and top options, the text bodies unmoved by the
# media load, the image refusals, and the first image request again; ARGS `--hf bartowski/Cloudflare_clef-flash-GGUF:Q5_K_M`
# adds the clauses that start the seat from the hub with no projector flag (it fetches the repo's own projector and
# serves images) and with --no-mmproj (it serves none): a network read. Either card.
gate-gpu-clef-serve *ARGS:
    BLOOMERY_MODEL=qwen35 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-clef-serve && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,vision,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_clef_serve && D=target/clef-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_clef_serve --model /data/moved/models/clef-flash/Cloudflare_clef-flash-Q5_K_M.gguf --head /data/moved/models/clef-flash/hf/joint_head.safetensors --clef-model /root/models/clef-flash/Cloudflare_clef-flash-Q5_K_M.gguf --image-model /data/moved/models/clef-flash/Cloudflare_clef-flash-Q8_0.gguf --mmproj /root/models/clef-flash/mmproj-Cloudflare_clef-flash-bf16.gguf --dir $D {{ARGS}}'

# The decide seat of bloomery-serve on lev (gate_lev_serve's doc): ggml-org/lev-GGUF's Q4_K_M (3.0 GB, a `qwen35`
# file with `qwen35.decision.type = lev`, fetched into /root/models/lev-4b/) with no head flag; five refusals before
# any backbone load (--head beside a lev file, --model decide --head beside one, a GGUF whose decision type is kev,
# a qwen35 file with no decision keys, --help's table), then one server answers the 14 requests of tools/ref/lev/
# against llama.cpp mainline's server (`just dump-lev`): the same body shape and top options, usage the sum of the
# prompts' ids; ARGS `--hf ggml-org/lev-GGUF:Q4_K_M` adds the clause that serves the file from the hub, no head flag, and
# answers the first request as the `-m` server does (a network read). Either card.
gate-gpu-lev-serve *ARGS:
    BLOOMERY_MODEL=qwen35 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-lev-serve && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,vision,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_lev_serve && D=target/lev-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_lev_serve --model /root/models/lev-4b/lev-Q4_K_M.gguf --head /data/moved/models/clef-flash/hf/joint_head.safetensors --ref $BLOOMERY_DATA/lev/4b/ref --dir $D {{ARGS}}'

# clef_hidden on the box (ARGS as its doc: --model, --ids, --out, ...): a qwen35 file's prompt-only pass, every
# position's final-norm hidden state to a file and a `clef hidden` record with the call's functional wall.
clef-hidden *ARGS:
    BLOOMERY_MODEL=qwen35 ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin clef_hidden && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh clef_hidden {{ARGS}}'

# Qwen3.8-Flash-Next (qwen4exp) whole-program gate on the 3090's plan (either card, shared/gate_card.rs): the step's
# node count, graph = eager = one pass (logits and every store bit for bit), reset clears, every layer's streams on the
# batch set within the borrowed band with the router's flips named, the step after each set's prompt (4, 1,024 and
# 3,000 positions; D3K's fed by ubatches), D1K's prompt by passes = by steps, windows over D3K's selector region by
# passes = by steps, and the refusals. Loads the whole host set: alone in a batch, under the big-load lock.
# solo-real, reason r1 (the whole host set under the big-load lock; not both cards, no host-memory pin): the fixture tier balances it.
[group('solo-real')]
[group('v41-load')]
gate-gpu-qwen4exp-e2e:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen4exp_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen4exp_e2e'

# The e2e gate's clause (pw) alone: a long prompt's dense matrices as 8-bit planes (BLOOMERY_PASS_WEIGHTS fp8-shared, fp8 and
# int8, the last Qwen3.8-Flash-Next's default), written once a walk, a unit of 127 rows the file's, and the stores each word
# moves. The family's own fixture is Q8_0 there and has no such matrix, so the gate runs on the variants that do: GSQ-RCO's types
# (q38gsq), Q4_K to Q6_K (q38dense) and the V3.1 files' (q38v31, whose shared expert is Q8_0 and gives `fp8-shared` nothing). The
# recipe names each variant's words and the gate holds them against the file: a word that would run on nothing is red, and so is
# one left out. `connections` behind them says that the file's hyper-connections are BF16, which `int8` reads as planes too: q38gsq's
# alone, and a q38gsq cut before they were (2027-01-02) is red there by name (`just fixture-requant qwen4exp q38gsq` makes it again,
# once the old directory is removed). One box command a variant; BLOOMERY_FIXTURE_VARIANT names one of them alone.
gate-gpu-qwen4exp-pass-weights:
    for v in ${BLOOMERY_FIXTURE_VARIANT:-q38gsq q38dense q38v31}; do BLOOMERY_MODEL=qwen4exp BLOOMERY_TIER=${BLOOMERY_TIER:-fixture} BLOOMERY_FIXTURE_VARIANT=$v ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-qwen4exp-pass-weights && case "${BLOOMERY_FIXTURE_VARIANT:-}" in q38gsq) words="fp8-shared fp8 int8 connections" ;; q38dense) words="fp8-shared fp8 int8" ;; q38v31) words="fp8 int8" ;; *) echo "gate-gpu-qwen4exp-pass-weights: it runs on the fixture variants q38gsq, q38dense and q38v31, got \"${BLOOMERY_FIXTURE_VARIANT:-}\" (exit 66)" >&2; exit 66 ;; esac && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen4exp_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen4exp_e2e --pass-weights $words' || exit $?; done

# The Qwen4 family's BF16 arm (BLOOMERY_QWEN38_NARROW=bf16) on the shape it is the default for, hidden 2,048 and mixes of
# rank 256: the tensor-core mix, its pairs held for the block's sites and the router over them, which the e2e gate's
# Qwen3.8 shape (rank 320) never runs. The captured step's and verifies' launches counted by kernel, every dense launch
# the f64 product of its own BF16 operands, a verify of 2, 4 and 8 rows and a pass of two slots' four rows bit for bit the
# steps', and off again the f32 arm's bits. The file is tools/ref/synth-qwen4.py's four layers (2.9 GB of noise its
# script pins by SHA-256, made under $BLOOMERY_FIXTURE_ROOT/qwen4exp-synth4 when absent); it needs no reference, holds
# every expert on the card, and carries no fixture key, so the recipe names it under the real tier. The second run is the
# script's `--routed` file (2.1 GB, qwen4exp-synth4-routed.gguf): Q2_0, Q3_K and Q2_K routed gates and ups in one load, so clause
# (g)'s ubatch walk reads both activation forms of the prompt GEMM against the step's launches. Both files' ple_key and
# ple_value are BF16: clause (e) reads off the captured graphs' edges that the two products run ahead of the PLE site's layer
# and that the site's gate waits for both (the e2e gate's Q8_0 pair stays in the chain).
[group('solo-real')]
gate-gpu-qwen4exp-narrow:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh 'S=${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/qwen4exp-synth4 && python3 tools/ref/synth-qwen4.py "$S" && python3 tools/ref/synth-qwen4.py --routed "$S" && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen4exp_narrow && BLOOMERY_TIER=real BLOOMERY_REF_MODEL="$S/qwen4exp-synth4.gguf" BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen4exp_narrow && BLOOMERY_TIER=real BLOOMERY_REF_MODEL="$S/qwen4exp-synth4-routed.gguf" BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen4exp_narrow'

# The e2e gate's clause (bk2) alone: a long prompt that reads whole layers as a load arms it by itself, the experts of two
# layers ahead in the card's own expert slots. A layer lends the upper half of its slots, so the fixture's four layers
# hold no such loan: the file is tools/ref/synth-qwen4.py's `--deep`, eight layers of noise (5.0 GB, its SHA-256 pinned in
# the script, made under $BLOOMERY_FIXTURE_ROOT/qwen4exp-synth4 when absent). A load whose card holds every expert is the
# reference, and the file carries no fixture key, so the recipe names it under the real tier, without the card budget
# tools/box.sh exports for the family's own fixture.
[group('solo-real')]
gate-gpu-qwen4exp-two-segments:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh 'S=${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/qwen4exp-synth4 && python3 tools/ref/synth-qwen4.py --deep "$S" && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen4exp_e2e && unset BLOOMERY_CARD_BUDGET && BLOOMERY_TIER=real BLOOMERY_REF_MODEL="$S/qwen4exp-synth8.gguf" BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen4exp_e2e --two-segments "$S/qwen4exp-synth8.gguf"'

# Qwen3.8 UD-Q3_K_XL's i-quant routed experts (IQ3_XXS and IQ4_XS gate/up, IQ4_NL down) through the threaded host leg
# on the 3090's plan (either card, shared/gate_card.rs): the leg's per-expert gate, up, combine and down and its union
# call's tile equal an independent recompute from the file's rows by qdot's dot bit for bit on a sampled set of layers
# and host-served experts; the 512-position prompt's ubatch walk lists host slots on every layer holding an i-quant
# stack, the load naming the three types on path=fused; and the same prompt and 8 decode steps at the pool's default
# width and at width 1 (two processes, each loading the file, BLOOMERY_POISON=1) leave the same ids and logits bit for
# bit. Fixture-only (the real file left /models, 2026-11-18): the file is the fixture variant q38iq3 (tools/fixture-variants.tsv:
# the Qwen3.8 fixture's four layers at UD-Q3_K_XL's routed types, one IQ4_XS gate/up layer beside three IQ3_XXS/IQ4_NL ones, and
# its Q6_K head), the plain fixture's item declares the no-layout-layer deferral, and the real tier has no run of it (the
# headline file holds no i-quant stack). Loads the variant twice (7 GiB each): balanced over the cards.
gate-gpu-qwen4exp-iqleg:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-qwen4exp-iqleg && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen4exp_iqleg && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen4exp_iqleg'

# Qwen3.8-Flash-Next from the NVIDIA NVFP4 checkpoint (the split `prepare` writes from nvidia/Qwen3.8-Flash-Next-NVFP4) on
# one card whose plan holds every routed expert (`--place a`; a DGX Spark's GB10): the load puts no expert on the host; the
# batch set's eager steps hold every layer's streams within the e2e gate's band of the checkpoint's own forward (refset
# hf-qwen4exp-nvfp4, the sets of the split's dense form: BF16 as stored, or the Q8_0 of BLOOMERY_PREPARE_Q8=1), the
# router's flips named, and its last argmax; the batch set by one ubatch and D3K's step after its prefill by ubatches hold
# the oracle's argmax (D3K's a named tie allowed); the distances to the other form's sets are recorded. The same plan
# under a card budget 8 GiB short splits each layer's experts between the card and the host, and its eager steps hold
# the same band; under a small `mid` residency, every layer's card set reseeded to its highest ids, the machine stages
# those host experts onto the card, every part of each (an NVFP4 stack's codes, block scales and tensor scale) the bytes a
# static load uploads, and the eager steps hold the band again. The bin's unit
# test, which holds the choice of sets to the split's dense form, runs first. BLOOMERY_REF_MODEL moves the split from
# the profile's model path (tools/ref/models/qwen4exp-nvfp4.sh), including to prepare's stored-form output, or names the
# checkpoint folder itself, which the load reads as stored (no prepare). Needs BLOOMERY_CARD_ALL_EXPERTS: only a card of 128
# GB or more holds the whole file's plan, so the maintainers' box defers it by name; `just gate-gpu-qwen4exp-nvfp4-cut` runs
# the same clauses on a cut that any card holds.
gate-gpu-qwen4exp-nvfp4:
    BLOOMERY_MODEL=qwen4exp-nvfp4 ./tools/box.sh 'bash tools/ref/needs-env.sh gate-gpu-qwen4exp-nvfp4 BLOOMERY_CARD_ALL_EXPERTS && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features gpu,checkpoint --bin gate_qwen4exp_nvfp4 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu,checkpoint --release --bin gate_qwen4exp_nvfp4 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen4exp_nvfp4'

# The Qwen3.8 NVFP4 gate's fixture tier on any card: gate_qwen4exp_nvfp4's clauses on the qwen4exp-nvfp4 profile's cut (four
# layers of nvidia/Qwen3.8-Flash-Next-NVFP4 in their stored bits, tools/fixture-cuts/qwen38nvfp4.json) against the oracle's
# sets of that cut (fx_hf-qwen4exp-nvfp4, `BLOOMERY_TIER=fixture just dump-ref-qwen4exp-nvfp4 IDS`), every plan under the card
# budget the cut records, which holds every routed expert, (v)'s captured verifies of 2 to 8 rows against the steps of those
# rows, and (s) short of (l)'s card bytes by an eighth of them; then (l),
# the route taps of (c) and (rt) on the qwen4exp-fp4l profile's cut, the same layers of FP4-Local with its csf block scales
# (tools/fixture-cuts/qwen38fp4l.json). Fixture-only (tools/ref/fixture-only.sh): the real tier is
# `just gate-gpu-qwen4exp-nvfp4`'s, behind its card requirement.
gate-gpu-qwen4exp-nvfp4-cut:
    BLOOMERY_MODEL=qwen4exp-nvfp4 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-qwen4exp-nvfp4-cut && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features gpu,checkpoint --bin gate_qwen4exp_nvfp4 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu,checkpoint --release --bin gate_qwen4exp_nvfp4 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen4exp_nvfp4'

# Qwen3.8's MTP draft program on the 3090 beside the target: first, before any walk, the draft's load — its weights,
# store and row map hold its plan's bytes, its token_embd and output are the target's own buffers at their addresses,
# and Mtp38::open's refusals — then every graph of ik's MTP draft set (mtp-qwen4exp) replayed teacher-forced — eh_proj,
# l_out and the head's logits within their derived bands, the router's flips named, the argmax ik's where its margin
# clears the band — the row-list head against the full head, the switch and the tails of a head of two lists, the
# target's streams paired with ik's hidden rows, the captured walks = the eager ones, and the refusals and the NaN
# fault. Loads the whole host set: alone in a batch, under the big-load lock. On the fixture variant q38glue
# (BLOOMERY_FIXTURE_VARIANT) the draft borrows a Q4_K embedding and a Q5_K output, over which the unset head is the
# widened list of 132,956 rows. A list over a Q3_K output, which no row-list launch reads, is refused by name on the
# target's header with its output's type changed.
# solo-real, reason r1 (the whole host set under the big-load lock; not both cards, no host-memory pin): the fixture tier balances it.
[group('solo-real')]
[group('v41-load')]
gate-gpu-qwen4exp-mtp:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen4exp_mtp && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen4exp_mtp'

# Qwen3.8's shared draft store: each walk detaches its written pages, and a reset releases
# shared mappings before whole-state and prefix put-backs. No reference set is needed.
[group('v41-load')]
gate-gpu-qwen4exp-mtp-share:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && bash tools/gate.sh --gpu --oxide -p bloomery-gpu-gates --release --features gpu --bin gate_qwen4exp_mtp -- --ignored hw_mtp_shared_store --nocapture'

# Qwen3.8's MTP input boundary on a checkpoint folder (BLOOMERY_QWEN38_FOLDER names a Qwen3.8-Flash-Next folder with its MTP layer,
# such as FP4-Local): MTP reads only target hidden rows the last layer completed, in both prompt walks, and refuses the rows of a
# tapped call that failed past its launch; the draft's own row runs only at the refreshed walk's next position and is refused after
# a state adoption, reset, store walk, slot exchange or cut; the drafted greedy ids equal the plain ones. Then the serve seat's closing
# call (hw_close_fold): a prompt's last call that runs its last id as its last row, cut anywhere or kept by a cache, gives the one
# call's first token and its bits (and the later steps' unless that id completes a delta chunk, which the next step folds), its end
# mark before that id. Then a prompt resumed at k (hw_resume_close: k = n-1, n-8, n-9 and a ubatch edge, cut back to the
# end mark of an earlier request as the cache keeps it) gives the prompt sent whole bit for bit: argmax, logits and three
# steps. Then the serve seat's prompt quantum (hw_quantum_cuts): a prompt cut at the multiples of
# CHECKPOINT_EVERY, its first and last calls shorter than a ubatch walk's fewest ids, gives the one call's first token, bits,
# steps and checkpoints. The whole model on one card, one test at a time: without BLOOMERY_QWEN38_FOLDER a batch
# defers it by name (needs-env).
[group('v41-load')]
gate-gpu-qwen4exp-mtp-input:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh 'bash tools/ref/needs-env.sh gate-gpu-qwen4exp-mtp-input BLOOMERY_QWEN38_FOLDER && export BLOOMERY_GATE_V41_LOAD=1 && BLOOMERY_REF_MODEL="$BLOOMERY_QWEN38_FOLDER" bash tools/gate.sh --gpu --oxide -p bloomery-gpu-gates --release --features gpu,checkpoint --bin gate_qwen4exp_mtp -- --ignored hw_mtp_input_validity hw_close_fold hw_resume_close hw_quantum_cuts --nocapture --test-threads 1'

# 그룹 int8 텐서코어 GEMM(bloomery_gpu::gemm): 실파일 Qwen3 gate(Q4_K)·down(Q4_K, Q6_K) 스택과 V4.1 routed gate(Q3_K)
# 하나, 같은 형상의 합성 스택(+ Q5_K), T ∈ {1,15,16,17,64,511,512,4096} × 라우팅 넷을 f64 참조의 유도 밴드에 대고 잰다.
# fault·거부·그래프 재생 포함. ARGS는 `--case <부분문자열>` 필터. `--bench-kernels`는 판정 대신 런치 값을 잰다
# (리드 전용, `bench-gpu-kernels`). relu² 접힌 32값 블록 양자화기(`g32_relu_sqr`)는 relu_sqr 다음 quantize_gemm32와 비트 동일.
gate-gpu-gemm *ARGS:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-gemm && bash tools/gate.sh --oxide --release -p bloomery-gpu-gates --features gpu --bin gate_gemm -- workers_must_complete kquant_contract_keeps_a_subnormal_step_exact nan_bits_equal_takes_the_length_and_any_nan'
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-gemm && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_gemm && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_gemm {{ARGS}}'

# 선형 어텐션(Gated DeltaNet) 카드 커널 셋 — conv+준비, delta 스텝, 게이트 노름 — 을 호스트 규칙과 비트로 맞춘다.
# 모델 없이 Qwen3.6-35B-A3B 형상의 합성 입력으로 돌고, fault 사이트, 한 토큰의 그래프, 깊이 4,096의 f64 drift 보고를 함께 찍는다.
# ARGS `--case kda_ik`는 그 대신 KDA 층마다 conv·준비·delta·게이트 노름을 ik GLM 배치 세트(ref_glm5next)의 입력에 대 본다.
gate-gpu-linear *ARGS:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_linear && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_linear {{ARGS}}'

# The delta prompt walk's digits on a real model's rows: 4,096 tokens of prose through the first, the middle and the last
# delta layer of Qwen3.6-35B-A3B, the staged scan against an f64 scan, one line a layer with the one-lane rule's error, the
# error the digits are derived to leave and the key channels' spread. Real tier only: the fixture's weights are random.
# Opens the profile's file (Q4_K_M, 21.2 GB; BLOOMERY_REF_MODEL names another qwen35moe file) and the corpus-prose ids of
# ref_qwen4exp. About 2 min after the build (119 s measured on the RTX 5090). It is lab-, not gate-: red when a layer's `o` or
# state is over 2e-6, and no landing waits on it.
lab-gpu-delta-scan:
    BLOOMERY_MODEL=qwen35moe ./tools/box.sh 'bash tools/ref/real-only.sh lab-gpu-delta-scan && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_linear && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_linear --case model_scan'

# Mistral 5's Gated DeltaProduct kernels (bloomery_gpu_mistral5::gdp: conv and prep, then the three-step delta rule with its
# gated group norm) at Nano's M-layer shape on one synthetic BF16 layer, no model file, against the host reference
# model::arch::mistral5::gdp: passes of 1, 4, 64 and 300 tokens and 300 as 7+100+1+192 chained calls (every tap and both
# states within the derived bands, the split and four one-token steps bit for bit the one call), the layer through the BF16
# dense site, planted faults, launcher refusals, no local depot; then the passes and the layer at the Flash's shape (dim 5,632, 40
# heads, a decay floor of -20 that binds on part of the rows).
gate-gpu-mistral5-gdp:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistral5 --release --bin gate_mistral5_gdp && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistral5_gdp'

# Qwen3.6-35B-A3B full-attention 카드 커널 — rope-256(q/k 노름 + 앞 64차원 NEOX), 디코드 flash 256(두 패스),
# 프리필 flash 256, 게이트 접은 o-proj 양자화기 — 을 모델 없이 16/2×256, n_rot 64, θ 1e7 합성 입력으로 호스트 규칙에 맞추고,
# ik 배치 세트의 층 3 탭 넷과 비교한다.
gate-gpu-qwen35moe-attn:
    BLOOMERY_MODEL=qwen35moe ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen35moe_attn && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen35moe_attn'

# EmbeddingGemma 2 global 층의 카드 커널 둘, rope-512(q/k 노름, 512차원 전체 NEOX, f16 추가)와 프리필 flash 512(p4,
# V 반쪽 둘, 32키 타일)를 모델 없이 합성 입력(rope 4/1·8/2, flash 4/1·16/2 헤드×512, θ 1e6, 스케일 1)으로 호스트 규칙과 f64 정확 어텐션 band에 맞춘다.
gate-gpu-gemma-embedding2-head512:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_gemma_embedding2_head512 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_gemma_embedding2_head512'

# MiniMax-M3's attention head kernel (head 128, the first 64 values turned: norm, partial NEOX rope, f16 append), model-less at
# the model's shapes (64/4 and 8/2 heads, θ 5e6): bit for bit the shared host transcription, the cache-position and overflow faults.
gate-gpu-minimaxm3-rope:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_minimaxm3_rope && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_minimaxm3_rope'

# MiniMax-M3's sparse attention (MSA), model-less at the model's shapes (4 index heads, blocks of 128, 16 kept, 64/4 heads of 128):
# the index heads, the block selection bit for bit against its host twin at the counts across the block boundaries up to 32k, the tie
# rule, the forced own block, a NaN key; the selected flash against the dense pass at every block kept and within the f64 band past
# it; the flash's faults.
gate-gpu-minimaxm3-msa:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features minimaxm3 --release --bin gate_minimaxm3_msa && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_minimaxm3_msa'

# MiniMax-M3.1-Flash end-to-end gate (gate_minimaxm3_e2e's doc): the whole decode chain read from the checkpoint folder in its stored
# formats (MXFP8 projections, NVFP4 routed experts, BF16 embedding and head: every layer a grouped-query attention layer with a per-head
# q/k norm and a partial rope, the sparse layers attending the blocks their indexer picks, the dense lead, the routed blocks with a shared
# expert), one prompt a step, against transformers' f32 dump of the same folder (refset family tf-minimaxm31, `just dump-ref-minimaxm31`;
# the one context past 2,048 positions is read under the card kernel's per-head selection rule). The real tier holds every layer's output
# at the last position within the relative ceiling (the sets that hold it) and the greedy tokens of three prompts teacher-forced with the
# clear-margin disagreements within the pin derived from their margins; the top-logprob clause is deferred by name. The fixture tier runs the
# fixture cut (`fixture cut`: the folder's layers 0, 3 and 59 at routed width 512, /models/fixtures/minimaxm31) against its own dump
# (`BLOOMERY_TIER=fixture just dump-ref-minimaxm31 all`: fx_ref_minimaxm31_*) with the self-consistency clauses and the layer outputs, and leaves
# the other clauses to the real tier by name. The M3 GGUF route (llama.cpp's dump of MiniMax-M3-UD-IQ4_XS, family lcpp-minimaxm3) is code only and
# unverified. Loads the whole model once and feeds about 4,500 single-token steps [derived: the five prompts' 4,308 ids and the teacher-forced greedy's 192]: alone in the real tier, under the big-load lock. `--plan` (host
# only: the gate plan's experts a layer and its bytes by term), `--smoke` (load, a short greedy decode, no pins) and `--route-trace DIR SET` (the
# host tier's route trace of prompt a, b or c into a new DIR, to hold against the set's `ffn_moe_topk-*.logical.i32`) reach the same binary
# through ARGS.
[group('solo-real')]
[group('v41-load')]
gate-gpu-minimaxm3-e2e *ARGS:
    BLOOMERY_MODEL=minimax-m3 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features minimaxm3,checkpoint --release --bin gate_minimaxm3_e2e && BLOOMERY_GATE_BOUND=1800 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_minimaxm3_e2e {{ARGS}}'

# MiniMax-M3.1-Flash prefill gate (gate_minimaxm3_prefill's doc): the prompt batch against the one-token steps over the four prompt lengths,
# in the logits row, the layer outputs and the stores, on the checkpoint folder in the real tier and on the fixture cut in the fixture tier.
# Every clause is a self-consistency clause, so the fixture tier runs them all. Loads the whole model once, under the big-load lock.
[group('solo-real')]
[group('v41-load')]
gate-gpu-minimaxm3-prefill:
    BLOOMERY_MODEL=minimax-m3 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features minimaxm3,checkpoint --release --bin gate_minimaxm3_prefill && BLOOMERY_GATE_BOUND=1800 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_minimaxm3_prefill'

# The MiniMax-M3.1 seat of bloomery-serve (gate_minimaxm3_serve's doc): the seat opens the checkpoint folder, serves two slots in turn,
# refuses a placement that hangs an expert tier card, loads at the context it was asked for and answers one chat turn with its
# reasoning split at the model's own tags and its turn ending at the model's own end token. The fixture tier runs on the cut folder,
# where the chat clauses are file-bound and left to the real tier. Loads the whole model once, under the big-load lock the V4.1 loads
# take. Predicted wall [derived: the folder's load about 25 s cold, the chat's prompt call and 64 steps about 2 min]: about 3 min; the
# bound is 1800 s.
[group('solo-real')]
[group('v41-load')]
gate-gpu-minimaxm3-serve:
    BLOOMERY_MODEL=minimax-m3 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_minimaxm3_serve && D=target/minimaxm3-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=1800 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_minimaxm3_serve --dir $D'

# MiniMax-M3.1-Flash on plan (b′) (gate_minimaxm3_prefill's doc, its `--arm bp`): the stage on the A6000 and the expert tier on the 3090,
# both planned under one card budget the gate sets, against the same plan with every tier segment on the stage card (the A6000 alone, no
# tier code): the load's tier experts by layer the plan's, a walk's decode ids and logits rows bit for bit the reference's and its eager
# steps the captured graph's, every tier layer sent a slot; then the common prefill clauses on the two-card load, which must send the tier
# their batches; then the serve gate with both cards in view (`place_bp_follows_the_cards`). Real tier only: the fixture cut's three layers
# leave the tier no expert at its budget. Both cards in view (BLOOMERY_CARD=both: both gate locks, alone in a batch), three loads of the
# folder in turn under the big-load lock. Predicted wall [derived: the folder's load measured about 135 s, the prefill gate's clauses about
# 2 min, the serve gate about 3 min]: about 12 min warm after a warm build; the bounds are 2400 s and 1800 s.
[group('solo')]
[group('v41-load')]
gate-gpu-minimaxm3-twocard:
    BLOOMERY_MODEL=minimax-m3 BLOOMERY_CARD=both ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-minimaxm3-twocard && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features minimaxm3,checkpoint --release --bin gate_minimaxm3_prefill && BLOOMERY_GATE_BOUND=2400 bash tools/gpu-gate.sh gate_minimaxm3_prefill --arm bp && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_minimaxm3_serve && D=target/minimaxm3-serve-twocard && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=1800 bash tools/gpu-gate.sh gate_minimaxm3_serve --dir $D'

# Nemotron-H MoE (Lightning) with its 32-value experts on the card (Relu2Leg for the step, the 32-value GEMM for the
# prompt): host, card (the experts capped at half of those a card form runs, so every layer runs the card's share beside the
# host's) and whole (the card in view's own room) arms near the host path, on the nemotron-light profile's fixture
# (nemlight: crates/model/src/arch/nemotron_h_moe/fixture.rs `light_spec`, made from the hub's UD-Q4_K_XL header by
# `fixture fetch nemlight`), on its `nemmx` variant (MXFP4 ups: no card form, every expert on the host, the placed arm
# beside the host's; `just fixture-requant nemotron-light nemmx`) and on the variants of a plain llama-quantize Q4_K_M
# (cas5a: the Q5_0 token embedding and Mamba-2 input with the Q4_K Mamba-2 output; cas5b: the Q5_0 attention q, k, v and
# Q4_K attention output; cas5c: the Q5_0 shared expert; cas5: all of them at once, whose prompt-against-steps floor is
# pinned, shared/nemotron_h_moe_arm.rs). A cas5 variant's requant needs a llama.cpp llama-quantize:
# `BLOOMERY_BOX_ENV='REQUANT_FLAVOR=mainline REQUANT_QUANT=<llama-quantize>' just fixture-requant nemotron-light cas5`
# [derived: 4..8 min, mostly the build; 2.9 GB loads].
# The whole arm's plan is read before it loads: a card whose plan keeps an expert on the host leaves the clauses that read the arm
# (`deferred(real) no-card-room`). Fixture-only (tools/ref/fixture-only.sh): since 2026-11-18 no gate loads Lightning's file
# (the UD-Q4_K_XL and MXFP4_MOE files left /models); a contributor's own file runs the binary under BLOOMERY_REF_MODEL.
gate-gpu-nemotron-h-moe-card32:
    BLOOMERY_MODEL=nemotron-light ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-nemotron-h-moe-card32 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_nemotron_h_moe_card32 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_nemotron_h_moe_card32'

# Nemotron-H MoE (Lightning) read from its ModelOpt checkpoint folder (NVFP4 routed experts, the dense projections
# made at load) on the nemotron-light-folder profile's cut (nemlightf: layers 0, 1 and 5 of the folder in their stored
# bits, tools/fixture-cuts/nemlightf.json): host (every expert on the host, read from the folder in place), split (the whole
# plan's card bytes less half its routed experts', so about half stay on the host) and whole (the card in view's own room, left by
# name where its plan keeps an expert on the host) arms near the host path, the prompt path near its steps [derived: three
# loads of a 1.7 GB cut, 4..8 min]. The diagnostic against the UD-Q4_K_XL twin (`--twin`, two real files) is retired for the
# recipe on 2026-11-18, neither file staying on /models; the binary keeps the flag for a contributor's own pair.
# Fixture-only (tools/ref/fixture-only.sh).
gate-gpu-nemotron-h-moe-folder:
    BLOOMERY_MODEL=nemotron-light-folder ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-nemotron-h-moe-folder && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu,checkpoint --release --bin gate_nemotron_h_moe_folder && BLOOMERY_GATE_BOUND=1800 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_nemotron_h_moe_folder'

# Nemotron-H MoE (Nemotron 3.5 Super VL, its text model) read from its ModelOpt checkpoint folder on the
# nemotron-super-folder profile's cut (nemsvlf: layers 0, 1 and 7 of the folder in their stored bits, a latent MoE of 512
# experts at top 22; tools/fixture-cuts/nemsvlf.json), the same binary and clauses as gate-gpu-nemotron-h-moe-folder
# [derived: three loads of a 3.2 GB cut, 4..10 min]. Fixture-only (tools/ref/fixture-only.sh).
gate-gpu-nemotron-super-folder:
    BLOOMERY_MODEL=nemotron-super-folder ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-nemotron-super-folder && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu,checkpoint --release --bin gate_nemotron_h_moe_folder && BLOOMERY_GATE_BOUND=1800 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_nemotron_h_moe_folder'

# MiMo-V2 plan (b') on the A6000 and the 3090 (the 3090 an expert tier): the load, the walk equal to the union bit for
# bit, eager equal to replay, the batch equal to the union and sent [derived: about 8..12 min warm]; the bound is
# 2400 s.
[group('solo')]
[group('v41-load')]
gate-gpu-mimo2-twocard:
    BLOOMERY_MODEL=mimo2 BLOOMERY_CARD=both ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-mimo2-twocard && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mimo2 --release --bin gate_mimo2_e2e && BLOOMERY_GATE_BOUND=2400 bash tools/gpu-gate.sh gate_mimo2_e2e --two-card'

# Head-256 pack-one prefill, whole inputs and symmetric windows, against the f64 attention band.
gate-gpu-gemma-embedding-head256:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_gemma_embedding_head256 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_gemma_embedding_head256'

# EmbeddingGemma 2 beside Qwen3-30B-A3B Q4_K_M: server vectors, placement cost, pool reserve,
# greedy tokens with embedding calls in flight, and named refusals; the runner holds one card.
[group('pool')]
gate-gpu-gemma-embedding2-serve *ARGS:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-gemma-embedding2-serve && bash tools/gate.sh -p bloomery-gpu-gates --features hf --test sentence_prompts && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_gemma_embedding2_serve && D=target/embedding2-serve-gate-$(date +%s)-$$ && mkdir -p "$D" && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_gemma_embedding2_serve --dir "$D" {{ARGS}} && if [ -z "{{ARGS}}" ]; then BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_gemma_embedding2_serve --dir "$D/audio" --audio; fi'

# Nemotron 3.5 Decision's encoder (gpu-nemotron-decision) on a four-layer cut of NVIDIA's NVFP4 release (one layer of
# each projection mix): every layer's rows and the readout row of six reads against the release's own code
# (tools/ref/nemotron_decision_layers.py, into $BLOOMERY_DATA/nemotron-decision/layers), and the first read again bit
# for bit after a longer one.
gate-gpu-nemotron-decision *ARGS:
    ./tools/box.sh 'bash tools/gate.sh --gpu --oxide --release -p bloomery-gpu-nemotron-decision --lib -- --include-ignored {{ARGS}}'

# The decide seat of bloomery-serve on Nemotron 3.5 Decision (gate_nemotron_decision_serve's doc): NVIDIA's NVFP4 folder
# and an NVFP4 GGUF of it, each served with no flag but its path, every request of
# $BLOOMERY_DATA/nemotron-decision/answers.jsonl (tools/ref/nemotron_decision_answers.py: the release's weights run whole)
# held by its tops and probabilities, one a read past 32,768 tokens; a read past the context, an image and the flags it takes
# none of. ARGS `--model PATH` adds a model.
gate-gpu-nemotron-decision-serve *ARGS:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-nemotron-decision-serve && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,vision,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_nemotron_decision_serve && D=target/nemotron-decision-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_nemotron_decision_serve --model /models/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 --model /models/NVIDIA-Nemotron-3.5-Decision-8B-GGUF/Nemotron-3.5-Decision-8B-NVFP4.gguf --answers $BLOOMERY_DATA/nemotron-decision/answers.jsonl --dir $D {{ARGS}}'

# EmbeddingGemma 2's encoder (gpu-gemma-embedding2) end to end on the Q8_0 file the sets are dumped from
# (refset's gemma_embedding2::MODEL, held to its sha256; the sets' `# model` line names the same path): every
# text case of mainline's card set (just dump-ref-emb2) through one pass, its taps within the CPU twin's band,
# a rerun bit for bit, and the refusals by name. The
# key bounds first hold every key of the symmetric mask, independently of the tap bands.
# Both text encoders use the same pass and serving gates, with their own pinned sets.
gate-gpu-gemma-embedding-e2e:
    BLOOMERY_MODEL=gemma-embedding ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gemma-embedding2,vision,deepseek41 --release --bin gate_gemma_embedding2_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_gemma_embedding2_e2e --v1'

gate-gpu-gemma-embedding-serve:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-gemma-embedding-serve && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_gemma_embedding2_serve && D=target/embedding-serve-gate-$(date +%s)-$$ && mkdir -p "$D" && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_gemma_embedding2_serve --v1 --dir "$D"'

gate-gpu-gemma-embedding2-e2e *ARGS:
    ./tools/box.sh 'bash tools/gate.sh --gpu --oxide --release -p bloomery-gpu-gemma-embedding2 --lib -- --include-ignored'
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::gemma_embedding2::spec::tests::key_bounds_are_the_symmetric_mask --exact'
    ./tools/box.sh 'bash tools/gate.sh --oxide --release -p bloomery-gpu-gates --features gemma-embedding2,vision,deepseek41 --bin gate_gemma_embedding2_e2e'
    BLOOMERY_MODEL=gemma-embedding2 ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gemma-embedding2,vision,deepseek41 --release --bin gate_gemma_embedding2_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_gemma_embedding2_e2e {{ARGS}}'

# Gemma4 vision's mainline card and CPU sets, including every block's rows.
# Every layer and projected row is held to its CPU/card twin distance.
gate-gpu-gemma4v-tower:
    BLOOMERY_MODEL=gemma-embedding2 ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features vision --release --bin gate_gemma4v_tower && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_gemma4v_tower'

# GLM-5.3-Flash MLA 층의 카드 부분 — 잠재 RMS + f16 추가, 인덱서 키 LayerNorm + [키; 게이트] 추가(`latent`),
# 창 0·싱크 −∞·스케일 1/16으로 다시 쓰는 V4.1 어텐션 — 을 모델 없이 합성 입력으로 호스트 규칙에 맞춘다.
# 추가는 캐시 비트, 어텐션은 오차 모형에서 끌어낸 밴드, 싱크 −∞는 분할 부분합의 무싱크 접기와 비트로 본다.
gate-gpu-glm-mla:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_glm_mla && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm_mla'

# GLM-5.3-Flash's k-pool selector on the card (`latent::index_pool`, `kpool::kpool_score`, `qsa::qsa_topk_high`, the
# V4.1 attention over the list): synthetic clauses against the host rules and the exact rule's bands, then every
# latent layer teacher-forced on ik's --dsa step sets (refset `ik-glm5next-dsa`, `just dump-ref-glm5next d3kdsa` and
# `d16kdsa`; the fixture adds `d256kdsa`). Reads no weight but the file's `indexer_compressor_ape`. The --dsa sets are ik's: Oracle
# clauses, deferred to the real tier by name in the fixture tier; the synthetic clauses run on either file.
gate-gpu-glm-sel:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_glm_sel && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm_sel'

# GLM-5.3-Flash's prompt projections on the tensor-core GEMM (`gpu-glm5next/src/gemm.rs`, no engine caller yet): a KDA
# layer's seven and a latent layer's stack over 512 fixed-seed columns, on the file's own weights (only those tensors
# resident, about 0.3 GB), every output bit for bit the host transcription of `gemm_q8_0p`'s contract
# (`gpu-gates/src/gemm32.rs`); one quantize per input; the refusals by name. Every clause is a self-consistency clause,
# so the fixture tier runs them all on the fixture's layers.
gate-gpu-glm5next-gemm:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next --release --bin gate_glm5next_gemm && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm5next_gemm'

# MiMo-V2's attention kernels: the rope-only append and the K192/V128 scalar flash with the window and the sinks
# (A1-A2, F0-F9 on seeded data; G1-G2 on ik's ref_mimo2* sets, each opened through the ik-mimo2 family check against
# the mimo2 profile's model file).
gate-gpu-mimo2-flash *ARGS:
    BLOOMERY_MODEL=mimo2 ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_mimo2_flash && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mimo2_flash {{ARGS}}'

# Flint's head-128 flash with a window and sinks, and the no-rope q/k RMS append.
# Model-free: random inputs against an f64 reference. No model file.
gate-gpu-flint-attn:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_flint_attn && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_flint_attn'

# Flint's floor-normalized top-six router: optional selection bias, rows and captured replay.
gate-gpu-flint-router:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_flint_router && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_flint_router'

# Hy4-flash's common card kernels: the identity hyper-connections (pre, head, post), the engram delta (rows norm, kv bias, the ROW
# 3072 key and gate, delta and mask) and the 512/16 floor router. Model-free: synthetic inputs against f64 and f32 rules.
gate-gpu-hy4-hc:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_hy4_hc && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_hy4_hc'

# LFM3's head-128 flash at a group of four query heads a key head (window 256 and none, plane and ring, no sinks), against an f64
# reference and bit for bit against the group of eight; and at a group of sixteen (Muse Glimmer's 32 over 2, as two packs of eight
# over each key head's plane: window 2048 on the plane and the 2,560-row ring, none to depth 4,160), against the same reference and
# bit for bit against the group of eight over planes held twice. Model-free: seeded inputs. No model file.
gate-gpu-lfm3-kernels:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_lfm3_kernels && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_lfm3_kernels'

# Eager/captured, resident-slot and ring-retention consumer transitions. Both tiers: the complete Flint GGUF is the flint profile's
# (tools/ref/models/flint.sh), and under BLOOMERY_TIER=fixture the family's fixture (model::arch::flint::fixture: nine layers, both
# attention kinds with the 513-position window, every routed type); the test reads it as BLOOMERY_MODEL, its name for a model path.
gate-gpu-flint-lib:
    BLOOMERY_MODEL=flint ./tools/box.sh 'BLOOMERY_MODEL="$BLOOMERY_REF_MODEL" bash tools/gate.sh --gpu --oxide --release -p bloomery-gpu-flint --lib -- --include-ignored --exact tests::hw_full_file_capture_slots_reset_and_ring_boundary'

# Two-card top-six prompt/decode, union reference, capture and tier fault recovery. Both tiers: the complete Flint GGUF (its size and
# sha256 pinned) or, under BLOOMERY_TIER=fixture, the family's fixture, whose recorded card budget holds half of every routed layer's
# experts on the stage card; the test reads it as BLOOMERY_MODEL, its name for a model path. Needs exactly two visible CUDA devices.
[group('solo')]
[group('v41-load')]
gate-gpu-flint-twocard:
    BLOOMERY_MODEL=flint BLOOMERY_CARD=both ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && BLOOMERY_MODEL="$BLOOMERY_REF_MODEL" bash tools/gate.sh --gpu --oxide --release -p bloomery-gpu-flint --lib -- --include-ignored --exact two_card_tests::hw_two_card_full_file_union_capture_publication_fault_reset'

# Muse Spark's 256-expert top-8 sigmoid router (`sigmoid_256_8`). Model-free like the Flint one,
# plus the bias clause: the selection follows the biased scores, the weights the unbiased ones.
gate-gpu-muse-router:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_muse_router && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_muse_router'

# qwen3moe 전 체인 게이트(3090 한 장): 노드 수 핀, 층별 teacher-forced·자유 주행 l_out 대조, greedy(ik-greedy-qwen3moe의
# 파일), graph = eager. 텐서 코어 플래시(엔진 경로)로 한 번 돈다. 스칼라 패스는 (u)의 자로 eager 안에서만 돈다.
[group('pool')]
gate-gpu-qwen3moe-e2e:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-qwen3moe-e2e && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen3moe_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen3moe_e2e'

# The qwen3moe e2e gate's (y) arm alone (`gate_qwen3moe_e2e --q5-only`, the gate's header): the Q5_K
# launch families — attention q/k/o and v, the token embedding, the routed gate·up and down — on the
# fixture variant q3q5k (tools/fixture-variants.tsv: the qwen3moe fixture requantized to the Qwen3-Coder
# Q5_K_M map the real file of the arm was). The census, the derived node pins, graph = eager, the pass
# prefill = the one-token path, the GEMM prefill under the margin floor and the placed split with its
# host tier. Fixture-only (the real file is gone): the plain fixture's item declares the no-layout-layer
# deferral, and the real tier has no run of it; the item env names the tag:
# gate-gpu-qwen3moe-q5@BLOOMERY_FIXTURE_VARIANT=q3q5k.
# The card budget the fixture tier exports is unset: every arm plans under the budget it names itself.
[group('pool')]
gate-gpu-qwen3moe-q5:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-qwen3moe-q5 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen3moe_e2e && unset BLOOMERY_CARD_BUDGET && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen3moe_e2e --q5-only'

# The qwen3moe e2e gate's (z) arm alone (`gate_qwen3moe_e2e --common-only`): the common card leg on
# every layer whose three routed stacks are one type the FFN dispatch's own launches do not run, on the
# fixture variants q3q80 and q3q6k (tools/fixture-variants.tsv: the qwen3moe fixture's stacks at the
# Qwen3-30B-A3B-Instruct-2507 Q8_0 and Q6_K one-type maps the real files of the clause were). The
# host-only and the split placed load, the planner's counted scratch, the host slots the card served and
# the pass and wide prefills against the host-only load's. Fixture-only (the real files are gone): the
# plain fixture's Q4_K stacks the dispatch runs, so its item declares the no-layout-layer deferral and
# the real tier has no run of it; the items name their tags:
# gate-gpu-qwen3moe-common@BLOOMERY_FIXTURE_VARIANT=q3q80 | q3q6k.
# The card budget the fixture tier exports is unset: every arm plans under the budget it names itself.
[group('pool')]
gate-gpu-qwen3moe-common:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-qwen3moe-common && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen3moe_e2e && unset BLOOMERY_CARD_BUDGET && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen3moe_e2e --common-only'

# qwen3moe routed types under the --place-unset defaults: for every type the host's routed kernels run, a crafted
# two-layer header planned by the CLI's and the serve seat's defaults. A refusal, or card experts of a type the card
# table does not run, fails by name. The synthetic layout with MXFP8 attention also loads whole and placed;
# no external model file is needed, so the fixture tier runs it, under the default profile: no family fixture's card budget applies.
gate-gpu-qwen3moe-types:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen3moe_types && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen3moe_types'

# routed card layers vs the card leg, over the census stubs: every family's (qwen3moe, qwen35moe, qwen4exp, glm5-next,
# mimo2, deepseek41) --place-unset production defaults (the CLI's and the serve seat's, per family) plan each set's
# header-only stub at derived card rooms (the floor of a CardBudgetFloor refusal, then floor + f·E), and every layer a
# plan gives card experts must be one leg_runs runs for the file's own architecture; one set per family is retyped
# through the sweep triples (127 headers: every T×T×T of five types plus the two gate≠up mixed triples, the
# block-mis-dividing ones skipped by name; V4.1 also its exact leg and the Q6_K down) and planned the same way. Where a
# family's loader reads a plan-time stack table (Qwen3.8's swap38::stacks, MiMo's mimo2::swap::stacks) it must take
# every plan L1 passes. Plan only: no weight loaded, no card opened, no model file opened (the census manifest names the
# stubs, by default tools/census/stubs.tsv under /models), so the fixture tier runs it as the real tier does. The gate
# runs on the 3090 (gpu-gate.sh's default pin, lane A in a batch): the arms plan on the census they see, and an `any`
# run on the A6000 would plan its bytes instead of the gate machine's. The recipe's ARGS carry the bin's
# --manifest/--root.
gate-gpu-routed-legs *ARGS:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,mimo2 --release --bin gate_routed_legs && bash tools/gpu-gate.sh gate_routed_legs {{ARGS}}'

# ik CPU의 greedy 연속(프롬프트 0–7, 32토큰)을 $BLOOMERY_DATA/qwen3moe/greedy/에. 프롬프트마다 CPU 임대를 잡는다.
ik-greedy-qwen3moe:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh 'for p in 0 1 2 3 4 5 6 7; do GEN=32 PROMPT=$p bash tools/ref/ik-greedy.sh || exit $?; done'

# ik KLD 기준 파일 TAG에 대한 qwen3moe 체인의 NLL·KLD·top-1(출력만, 판정 없음).
run-qwen3moe-ppl TAG:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen3moe_e2e && BLOOMERY_GATE_BOUND=1680 bash tools/gpu-gate.sh gate_qwen3moe_e2e --ppl {{TAG}}'

# ik-ppl을 qwen3moe 파일에(MODEL을 프로필 값으로 넘긴다). ARGS는 ik-ppl.sh 머리글.
ik-ppl-qwen3moe TREE TAG *ARGS:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh 'MODEL=$BLOOMERY_REF_MODEL bash tools/ref/ik-ppl.sh {{TREE}} {{TAG}} {{ARGS}}'

# qwen3moe 생성 CLI(3090): --prompt 텍스트 또는 --tokens id 목록, -n, --ctx, --mode, --time.
gen-qwen3moe *ARGS:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate_qwen3moe && bash tools/gpu-gate.sh generate_qwen3moe {{ARGS}}'

# V4.1 호스트 expert 티어 게이트(B5). moe::Meta가 파일의 expert 384개를 Hparams와 같게 읽는지 확인한 뒤, 모든 routed 층에서
# 시드한 활성 열과 시드한 라우팅(토큰마다 서로 다른 expert n_used개, 양의 가중치)으로 두 팔을 본다: 클램프를 층마다 합성
# 입력으로 한계 너머까지 본다(토큰 0의 라우팅을 그대로 두고 입력 행을 2의 거듭제곱으로 키워 silu(g) > L, u > L, u < −L을 모두
# 넘긴 뒤 combine이 qdot::swiglu_clamp와 비트 동일하고 f64 서술 안인지 확인한다), r8 사이드카의 부분합이 파일의 것과 비트
# 동일한지 본다. ik 덤프와의 대조는 없다(실제 파일의 ik 세트는 은퇴). 끝으로 크레이트 doctest —
# ops::ShardTensor의 compile_fail(다른 샤드를 가리키는 핸들은 만들 수 없다).
gate-ds41-host:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --test ds41_host -- --ignored --nocapture && bash tools/gate.sh --release -p bloomery-model --doc'

# 호스트 합집합 호출 게이트: moe::HostLayer::experts_union_into가 토큰 열 k = 1·2·3·6에서 열마다
# experts_into(그 열, 그 열의 목록)와 비트까지 같은지를 V4.1 라우팅 층 40개 전부(시드한 활성값·라우팅: 2026-11-18부터 ik 세트 없이)에서
# 지연 팔 둘로 재고, 파일 하나를 받는 진입은 V2-Lite 블록 1에서, 이름 붙은 거부 여섯은 각각 확인한다.
# r8 배치: gate·up을 r8 사이드카에서 행-레인 타일로 읽는 층이 파일 행을 읽는 층과 열마다 비트까지 같다
# (합성 층 하나, 모델 파일 없이 박스 CPU의 AVX2에서).
# --test-threads=1: 두 테스트가 프로세스 전역 지연 레버(ops::set_defer_quant)를 뒤집는다.
gate-union:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --test union -- --ignored --nocapture --test-threads=1'

# The gate fixture generator (model::fixture, bin fixture of crates/model-hf) on the V4.1 spec (model::arch::deepseek41::fixture) against
# the real file's header and the real DSpark draft's: the plan (the map's nine layers, the metadata overrides, the engine
# reading the header-only files as the source's layer kinds), determinism, every sampled block's scales and RMS, small
# subset files written, opened and verified end to end (under 1 GB each, removed), and the named refusals. The Qwen3.8 spec
# (model::arch::qwen35moe::fixture) against the Qwen3.8 file's header and the shared MTP draft's, at the profile's paths:
# the four-layer plan read back by the engine's hparams at interval 2, the planned card budget (the written file's plan
# under it holds half the experts on every layer the card loads), and the ik-silent traps refused by name. The Qwen3.6 spec
# (model::arch::qwen35moe::fixture::qwen35moe, the lmstudio Q4_K_M file) against its header: the four-layer plan read back by
# the engine's hparams at interval 2 (the shared expert's gate at 1/sqrt(2048), the split keys of the one-file source, a draft
# refused by name), the planned card budget (the written file's plan under it holds 128 of the 256 experts on every layer)
# and the source traps its rules refuse by name (no interval, another width, an uncovered key); its rules and its map's layer
# kinds are also the model lib's tests (gate-ops). The V4.1 spec's
# ff 512 (the plan, the draft's ff, the routed stacks and the r8 sidecar's stacks), its planned budget (half the experts
# at the gate machine, ctx 32768) and its two router biases that differ between experts (the family's header check refuses
# zeros, equal and a constant shift); the GLM-5.3-Flash spec (model::arch::glm5next::fixture) against the GLM file's
# header: the seven-layer plan read back by the engine's hparams (kinds, dense prefix, NextN believed), the planned budget
# under the NextN load (half the experts on each card-eligible layer) and the traps its reader and the kernels' constants
# fall into, refused by name; the Nemotron 3 Nano 4B spec (model::arch::nemotron_h::fixture) against the Nemotron file's
# header: the five-layer plan read back by the engine's hparams (kinds, every stem and type pair of the source), the written
# fixture (about 0.93 GB) verified against it, and the maps that lose a kind or a pair refused by name; the Nemotron 3.5 Bolt
# spec (model::arch::nemotron_h_moe::fixture) against the Bolt file's header: the four-layer plan read back by the engine's
# hparams (kinds, the two MoE layers' expert shapes, expert_count the map's largest router, every stem and type pair of the
# source), the written fixture (about 2.16 GB) verified against it, and the maps that lose a kind or the two shapes refused
# by name; the Solar-Open2-250B spec (model::arch::solar2::fixture) against the Solar file's header: the four-layer plan read
# back by the engine's hparams (kinds, KV heads, every stem and type pair of the source), the planned budget (half the
# experts on each card-eligible layer, none on the Q6_K-down layers), and on a small synthetic source the written fixture's
# constants and the maps that lose a mixer or a pair refused by name; the Qwen3-30B-A3B spec (model::arch::qwen3moe::fixture)
# against the Instruct-2507 Q4_K_M file's header: the four-layer plan read back by the engine's hparams (every stem and type
# pair of the source, the Q6_K layers kept), the written fixture (about 1.95 GB) verified against it with a flipped byte
# refused by name, and the maps that lose a pair refused by name; and a toy family's r8 sidecar written, checked and
# refused when absent, other or flipped; and the Nanbeige4.3-33B (llama), LFM3-1.7B and Flint Preview specs (tests/fixture_families2.rs)
# on small synthetic sources: written and verified (Flint's IQ3_S and IQ4_XS blocks included), read back by the engine's reader, and the maps
# that lose a kind or a pair refused by name.
# Reads headers only; writes only under this tree's target/tmp (the Nemotron clause writes its one 0.93 GB file there, the
# Qwen3-30B-A3B clause its one 1.95 GB file).
gate-fixture:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-fixture && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && bash tools/gate.sh --release -p bloomery-model-hf --test fixture --test fixture_families2 --bin fixture -- --include-ignored --nocapture --test-threads=1'

# Every fixture written under /models/fixtures (BLOOMERY_FIXTURE_ROOT) holds the card budget its header records: for each
# family with a planned budget, the plan of the written file under it is half the experts on every card-eligible layer
# (model::fixture::check_budget, the re-plan `fixture verify` runs, here from the written header alone: no source file, no
# bytes, no card). A plan term that moves after a fixture was written (a table the card holds, a reserve) leaves the
# recorded number a granule short and every gate that plans under the header sees a layer one expert off; this names the
# family and the counts. Either tier: it reads the files as they are.
gate-fixture-budget:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model-hf --bin fixture -- --ignored hw_the_written_fixtures_hold_their_recorded_budget --nocapture'

# A rank's read-set of an original DeepSeek-V4.1 folder (model_hf::arch::deepseek41::rank_reads) on a fixture folder written
# from the 1017 headers in crates/hf's fixtures: the preflight ledgers at 1, 2 and 4 ranks (each rank's row cache every
# page a row's value and scale planes can touch), no two runs of one file within
# READ_GAP, and for each of 4 ranks a sparse folder holding only its reads gives the same parts, bytes and scales, as the
# whole folder. Writes about a GiB under the temporary directory and removes it. No card.
gate-ds41-reads:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model-hf --lib -- --ignored hw_rank_read_set --nocapture'

# The architecture registry (crates/model/src/arch/registry.rs): every architecture string is in one row and every `Arch`
# in one row, a fixture row declares its row's architecture, the draft rules are the three rows that have one,
# tools/arch-registry.tsv (which tools/hf-arch-check.py reads) is the registry's print, and each family's written fixture
# (the nine GGUF ones under /models/fixtures, BLOOMERY_FIXTURE_ROOT; a cut folder is read by its own reader) reads through the registry exactly as its family's own reader
# does. Headers only, no card. Either tier: it reads the fixtures as they are. The kcover table (tests/kcover.rs: what each
# fixture cannot reach of its real file, from the checked-in headers) runs with it.
gate-arch-registry:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::registry --include-ignored --nocapture && bash tools/gate.sh --release -p bloomery-model --test kcover -- --nocapture'

# 1-5 스레드 풀 게이트: 상주 워커 풀의 분할 전수·커버리지·반복 호출·패닉 전파.
# hw_ 토폴로지 테스트는 #[ignore]라 --include-ignored로 같이 돈다. The pool's own unit tests (--lib: the L3 size
# reading, the CCD map's pin condition) run with it.
gate-threads:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-threads --lib --test pool --test hot --test helper -- --include-ignored --nocapture'

# The OS-call owner (crates/os, host only): each call's Linux body runs here; its macOS bodies and their named
# refusals run on a Mac through `just mac-test`.
gate-os:
    ./tools/box.sh 'bash tools/gate.sh -p bloomery-os --lib -- --nocapture'

# The device contract's pure arithmetic and its compile-fail doc tests: window ranges and split_at, Elems against Bytes, the fault word's
# rules on a host model of the word. No card.
gate-device:
    ./tools/box.sh 'bash tools/gate.sh -p bloomery-device'

# The record core (crates/record, host only): the one owner of a line's syntax, its schema and its reader.
gate-record:
    ./tools/box.sh 'bash tools/gate.sh -p bloomery-record --lib'

# The device contract's clauses on the card (bloomery_device::conformance, the set gate_metal_device runs on a Mac): buffers,
# windows and casts, copies in stream order, the shared pages a kernel sees, events and a held stream, the fault word against
# the contract's host model, the census. No model file.
gate-gpu-device:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_gpu_device && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_gpu_device'

# The chain plans' lib tests (crates/chain, host only): a layer's kind and the refusals that name what no kernel runs.
gate-chain:
    ./tools/box.sh 'bash tools/gate.sh -p bloomery-chain --lib -- --nocapture'

# 레버 레지스트리 게이트(crates/levers, 호스트만): 모든 행이 형식에 맞는가, 종류가 받지 않는 값과 은퇴한 이름을
# 이름을 대고 거부하는가, 제자리 행과 tools/levers-direct.txt가 서로 맞는가. 레지스트리를 마크다운 표로 찍는다.
[group('canary')]
gate-levers:
    ./tools/box.sh 'bash tools/gate.sh -p bloomery-levers --lib -- --nocapture'

# 샘플러 게이트: greedy·top-k=1이 엔진 argmax와 같고, top-p·min-p·반복 벌점이 참조의 정의대로 자르고,
# 추첨 빈도가 소프트맥스를 따르며, 같은 시드는 같은 토큰을 내고, 첫 호출 뒤 할당이 0인가. 박스 자원 불필요.
gate-sampler:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-sampler --lib --test sampler --test pinned --test samplers -- --nocapture'

# The generation loop (crates/runtime, host only): the stop rule, the lookup draft, and the drafts'
# pick/commit arithmetic against a mock target — plain = draft tokens, a rejected row taken back,
# only kept tokens in the lookup's context, a failed call not run again.
[group('canary')]
gate-runtime:
    ./tools/box.sh 'bash tools/gate.sh -p bloomery-runtime --lib -- --nocapture'

# The model description crate (crates/models, host only): the shape selector's rows — every model
# the tree runs selects its router and flash instance, a shape between or outside the rows is
# refused by name, no two rows overlap — and the two shipped MTP head lists' miss rate on the held-out
# language sets each scores (tests/head_coverage.rs: under the break-even, held-out text no input of
# the build); then which of the two scores each language, and when a text changes it (the model crate's
# tests/head_switch.rs).
[group('canary')]
gate-models:
    ./tools/box.sh 'bash tools/gate.sh -p bloomery-models --lib --test head_coverage -- --nocapture && bash tools/gate.sh -p bloomery-model --test head_switch -- --nocapture'

# The session crate's host tests (crates/app, a device-linked crate, so cargo oxide test): a fault
# read at a step, a group end or a call end is one SessionError::Fault; with the `dspark` feature, the draft's
# construction refusals (`app::dspark`'s tests). They open no card (host group).
[group('canary')]
[group('host')]
gate-app:
    ./tools/box.sh 'bash tools/gate.sh --oxide -p bloomery-app --features dspark --release --lib'

# The Qwen planner's host-only default-context refusal and fit contract, and the verify-cost bench's refusals and arithmetic
# (`bench_verify_rows`'s unit tests). Opens no card.
[group('host')]
gate-qwen3-plan:
    ./tools/box.sh 'bash tools/gate.sh --oxide -p bloomery-gpu-gates --features gpu --release --bin generate_qwen3moe --bin bench_verify_rows'

# 2단계 qdot 게이트: Q3_K×Q8_K 융합 커널이 현재 경로(dequant+roundtrip+f32)와
# 1e-5 안팎에서 일치하고, 정확해(f64)에 더 가깝고, 스칼라 폴백과 비트 동일인가.
# 순수 게이트(rejects_unaligned_k)는 #[ignore]가 아니라 --include-ignored로 같이 돈다.
# `--test generic` holds the generic host dot (qdot::generic) to the hand kernels' bits and the type rows' activation
# forms to the kernel list.
# `hw_iq3xxs_kernel_predicts_ik` is a named `deferred(stale reference)` line and `--skip`: its ik dump ($BLOOMERY_DATA/ref/iq3xxs-ik-dot.txt)
# is of the Qwen3.8 UD-Q3_K_XL shard that left the box with the old HDD, and the test now reads the Inkling-2-Mini UD-IQ3_XXS file;
# `bash tools/ref/build-qdot-ref.sh iq3xxs_ref` (ik, lab) dumps the pair again and lifts the skip.
gate-qdot:
    ./tools/box.sh 'echo "deferred(stale reference): qdot hw_iq3xxs_kernel_predicts_ik compares with the ik dump of the Qwen3.8 UD-Q3_K_XL shard, which the box no longer has; build-qdot-ref.sh iq3xxs_ref dumps the file the test now reads" && bash tools/gate.sh --release -p bloomery-qdot --test qdot --test generic -- --include-ignored --nocapture --skip hw_iq3xxs_kernel_predicts_ik'

# The quant gate: every gguf::QROWS row against llama.cpp mainline's quant oracle ($BLOOMERY_DATA/ref-quant, `just dump-ref-quant`):
# (a) the sizes the harness wrote, (b) dequant_row bit-equal to to_float, (c) the host activation encoder bit-equal to from_float
# of ggml's vec_dot_type where the row's host_act is ggml's, (d) qdot's scalar and AVX2 dots against vec_dot, bit-equal for the
# types listed in BIT_EQUAL and within the band derived in crates/qdot/tests/quant_rows.rs for the rest. The set's table of ggml's
# types is held both ways: a QROWS row ggml's table does not name, and a type it names with no QROWS row, are red by name; a type
# the table states skipped (no to_float, no vec_dot) must be a row with no decoder and no CPU matmul. `just gate-quant q4_K` takes
# one type's rows (ggml's type name, comma-separated for several) through QUANT_ONLY; a name that is neither a row nor a type of
# the table ends the test with a named error. No model file, no card.
gate-quant TYPE='':
    ./tools/box.sh 'export QUANT_ONLY={{TYPE}} && bash tools/gate.sh --release -p bloomery-qdot --test quant_rows -- --include-ignored --nocapture'

# B3 engram 게이트: V4.1의 NVMe 테이블에서 매핑으로 읽은 행이 같은 오프셋의 pread와
# 바이트 동일이고(선행 읽기를 걸어도 같고), 행 간격이 텐서를 정확히 타일링하는가.
# 정확성 실행이라 임대는 필요 없다 — 속도는 engram-rate가 임대 안에서 잰다. --lib은 prefetch의 helper 배치
# 단위 테스트(한 cpu 마스크를 물려받은 float helper가 마스크를 넓히는가)를 같은 게이트에 넣는다.
gate-engram:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-engram --lib --test engram -- --include-ignored --nocapture'

# The tokenizer gate: our ids equal `llama-tokenize`'s on every engram corpus text and every case of
# crates/tokenizer/tests/cases.txt, in both parse modes, and the reference's ids decode back to the text, for
# the nine vocabularies the engine runs: V4.1 (deepseek-v3), Qwen3-MoE (qwen2), GLM-5.3-Flash (glm4),
# Qwen3.8-Flash-Next (qwen35), Nemotron 3 Nano 4B (pixtral), MiniMax-M3 (minimax-m2), Muse-Spark-Open
# (gpt-4o), Mistral Large 4 (tekken-num3, with its own digit-run and special-token cases) and DeepSeek-V2-Lite-Chat
# (deepseek-llm, with its own cases for the edges of its six regexes). It only reads the sets: each opens through its refset family
# (crates/refset/src/arch/tokenizer.rs), which refuses by name a set written from another reference tree (commit or patch), from
# another vocabulary file or other cases, with a text that is not the one dumped, or never finished.
# `just dump-ref-tokenizer` writes them. EmbeddingGemma v1's llama SentencePiece cases also compare with
# BOS/EOS, in both parse modes, against the pinned mainline set and its extra cases.
# The Llama-3 BPE vector test reads llama.cpp mainline 6868a52cb's models/ggml-vocab-llama-bpe.gguf with its .inp and
# .out, copied into $BLOOMERY_DATA/vocab-llama-bpe/.
gate-tokenizer:
    ./tools/box.sh 'BLOOMERY_LLAMA_BPE_GGUF=$BLOOMERY_DATA/vocab-llama-bpe/ggml-vocab-llama-bpe.gguf bash tools/gate.sh --release -p bloomery-tokenizer --lib --test tokenizer --test inkling2 -- --include-ignored --nocapture'
# The tokenizer oracle's sets, once per change of the reference trees, the vocabulary files, cases.txt or the
# docs/ the Korean text is gathered from: `llama-tokenize`'s ids per vocabulary into $BLOOMERY_DATA/ref-tokenizer-<v>/
# (crates/tokenizer/tools/oracle.sh; VOCAB is v41, qwen3moe, glm5next, qwen38, nemotron, minimaxm3, musespark, mistrallarge4, ds2, gemma4, llama or
# all, every one but gemma4 and llama). No lease, no GPU. gemma4 (EmbeddingGemma 2) and llama (v1) use mainline 6868a52cb
# (`just build-emb2-lcpp`), with their profile's EMBED_CASES after cases.txt. The EmbeddingGemma oracle sets read those ids.
# Every vocabulary is held to the tree it is read by: before the dump the tree's commit, its patch and its build are checked against
# the pin crates/tokenizer/tools/oracle.sh names (tools/ref/emb2/oracle-tree.sh), and the manifest's `# build` line states it
# (`<commit>`, or `<commit>+<patch>` for the two ik side trees) for the refset family to pin, which any rebuild of that tree keeps.
# A re-dump on a moved tree changes that pin in oracle.sh and crates/refset/src/arch/tokenizer.rs: the gate names which.
# llama's corpora go in rows of at most 1 MB, its tokenizer being quadratic in a text.
# V4.1's reference is a side tree (/home/user/ik-tilde: ik main plus the one line that puts `~` in the S class,
# ik#2528) and Qwen3-MoE, GLM-5.3-Flash and Qwen3.8 use /home/user/ik-tokref (the ik-idxkey commit plus the
# unicode_tolower fix, ik#2520). Nemotron uses /home/user/llama.cpp-19cce691: ik-tokref has no nemotron_h
# architecture, and mainline reads its `pixtral` pre as TEKKEN from e197cef45 on. MiniMax-M3 uses /home/user/llama.cpp-solar2
# (mainline 6ea215d17 plus the Solar-Open2 patch), whose lenient UTF-8 decoder the crate follows. ds2 (DeepSeek-V2-Lite-Chat) uses
# /home/user/ik_llama.cpp itself (ik main c10fbbcc, no patch), whose std::wregex runs five of the deepseek-llm pre's six regexes.
# Pass --cases-only to dump the fixed texts without the large corpus snapshots.
dump-ref-tokenizer VOCAB='all' *ARGS:
    ./tools/box.sh 'timeout --kill-after=10 900 bash crates/tokenizer/tools/oracle.sh {{VOCAB}} {{ARGS}}'
# Embedding pooling, request parsing and response bytes against the pinned llama.cpp fixtures, no card.
[group('canary')]
gate-embed:
    ./tools/box.sh 'bash tools/gate.sh -p bloomery-embed --lib --test request --test oracle -- --nocapture'

# Clef's, lev's and Nemotron 3.5 Decision's host gates (crates/decision, host only), one cargo call in the release profile at the feature set the Clef head
# reads its weights with: the lib's tests, then every test target, each run even when an earlier one is red.
# clef: Clef's request encoder, joint schema head and SystemOne answer against the
# release's own Python (tools/ref/clef_ref.py's files under $BLOOMERY_DATA/clef/flash/ref): ids and spans
# exact, f32 logits inside the derived band of the f64 referee, the body's shape and top options.
# lev: lev's label readout against llama.cpp mainline's server (tools/ref/lev_ref.py's files
# under $BLOOMERY_DATA/lev/4b/ref): the label list and every prompt's ids of the 14 requests equal the server's, the
# answer math by hand-computed cases (temperatures, buckets, the variants' softmax average, the rating scale), and the
# policy (option order, prompt shape, refusals).
# nemotron: Nemotron 3.5 Decision's reads against the release's own code (tools/ref/nemotron_decision_ref.py's files
# under $BLOOMERY_DATA/nemotron-decision), the label ids and the requests it refuses.
gate-decision:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-decision --features safetensors --no-fail-fast --lib --test clef --test lev --test nemotron -- --include-ignored --nocapture'
# lev's oracle: the patched mainline server answering tools/ref/lev/{suite,edge}.jsonl on the lev file, its prompts' ids
# and bodies into $BLOOMERY_DATA/lev/4b/ref (tools/ref/lev_ref.py; the server is built by tools/ref/build-lcpp-lev.sh,
# the file fetched into /root/models/lev-4b/). A functional dump, no lease: the server runs through tools/gpu-gate.sh
# (tools/ref/lev-dump.sh), under a card's gate lock and its bound, on the card the runner picks. OUT is the directory
# written (another one shows the dump is the same without replacing the gates' files).
dump-lev OUT='$BLOOMERY_DATA/lev/4b/ref':
    BLOOMERY_MODEL=qwen35 ./tools/box.sh 'mkdir -p {{OUT}} && bash tools/ref/lev-dump.sh --suite tools/ref/lev/suite.jsonl --edge tools/ref/lev/edge.jsonl --out {{OUT}}'
# HTTP 서버 게이트(모의 엔진): llama-server JSON 형태, SSE 프레이밍, 정지 규칙(정지 id 목록 전부), V4.1·GLM 채팅 템플릿 렌더링,
# GLM 도구 호출 파서(glmxml), Qwen3의 헤르메스 호출·모델이 여는 생각 범위(hermes), 연결 상한·유휴 연결 종료·컨텍스트 끝의 정지(limits). 박스 자원 불필요.
# Anthropic's Messages API on the chat path (anthropic). Qwen3.6's and Qwen3.8's XML tool calls, and every seat
# template's tool-call markup mapped to its parser (qwenxml). A tool call's streamed fragments in every markup
# (callstream). The repetition, frequency and presence penalties as llama-server takes them (penalty). A sampled
# request's drafted passes against its plain steps (sampdraft). Inkling 2's two chat templates against the reference's own
# renders, its block protocol's parser and the server's split of a reply into reasoning, content and calls (inkling2).
# Amazon Ergo's chat template against its own jinja2 renders, its `<ctrl3>` JSON calls parsed back at every chunk boundary, a
# malformed call as a named error, and `tool_choice` none/auto/required/named through the server (ergocall).
# The cache time to live (`--cache-ttl`, cache_ttl) end to end through the engine thread's idle wait on the mock engine: a prompt-cache
# state and an idle slot's sequence dropped once they idled that long with no request to wake the thread, the next request prefills
# again, `/metrics` counts both, and with no time to live nothing idles out.
# Mistral 5's chat on the fixture cut of its tekken vocabulary (mistral5): the 23 text chats' prompt ids against mistral-common's, the reply split into
# reasoning, content and calls, and the effort words, through the request preparation the row's template is served with.
# Ling 3.3's chat on its publisher's template (ling33): GLM's call tags a line each, parsed at every cut of the reply and rendered back
# to the reply's own bytes, the thinking switch in each spelling, image and video parts refused by name, and a raw prompt held to the seat's rule.
# A chat clip and an embeddings clip against a mock decoder (src/media, src/api, src/arch/gemma4v): both part spellings, the
# plan before the text, the placeholders paired by id and order, an embeddings input's images and audio charged before its clips
# are planned, every named refusal, `/props` `modalities.video`. The decoder's own subprocess rules (src/video): an ffprobe past
# its limit and an ffmpeg that does not end after its last frame are killed and named; a decode is taken only when ffmpeg ended well.
gate-serve:
    ./tools/box.sh 'bash tools/gate.sh -p bloomery-serve --lib --test serve --test dsml --test glmxml --test hermes --test qwenxml --test mistral --test callstream --test limits --test fields --test samplers --test anthropic --test penalty --test sampdraft --test contract --test hy4 --test inkling2 --test ergocall --test cache_ttl --test jsonstart --test mistral5 --test ling33 -- --include-ignored --nocapture'

# The server's video decode against a real ffmpeg (crates/serve/tests/video.rs): a lossless clip whose every frame is one colour
# naming its index, probed (its frame count counted by decoding where the container states none), planned by a tick rule
# and a linspace rule and decoded at the plan's indices at one and four threads, the same frames; a clip with audio longer than
# its video probes the video's frames; a decode past the file's end and a file that is no video as named errors; a two-stream
# clip decodes the stream the probe measured; a clip with one damaged packet, its header intact, is a named error with no
# frame handed on; a 60 s 1080p H.264 clip's plan arrives whole and in order. Needs ffmpeg and
# ffprobe 5.1 or newer on PATH (the gate fails by name without them). No card, no lease.
gate-serve-video:
    ./tools/box.sh 'bash tools/gate.sh -p bloomery-serve --test video -- --include-ignored --nocapture'

# The template engine (crates/jinja, host only): its unit tests, the HF environment's whitespace control, scoping,
# macros, filters and tests, Python's `str()` and slicing rules, and the V4.1 template rendered by hand. The engine's
# jinja2-parity cases are gate-serve's. No network, no card.
[group('canary')]
gate-jinja:
    ./tools/box.sh 'bash tools/gate.sh -p bloomery-jinja --lib -- --nocapture'

# engram IO 실험실의 시험(crates/engram-lab, 엔진 사용처 없음): 컨텍스트 창의 슬롯 순서, 행 캐시의 LRU를 스택
# 거리 모의와 대조, 캐시가 내주는 바이트. 이름이 gate-가 아니라 lab-이라 `just affected`가 엔진 착륙에서 고르지
# 않는다. V4.1 분할 파일과 engram-corpus 스트림이 있어야 돈다.
lab-engram:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-engram-lab --test lab -- --include-ignored --nocapture'

# The parser fuzz crate (fuzz/, excluded from the workspace): its own tests, then each target for 60 s on its
# seeds, as fuzz/README.md runs them (tools/fuzz-lab.sh). The name is lab-, not gate-, so `just affected` never
# selects it, and a finding is a bug to fix, not a landing's red. Needs `cargo install cargo-fuzz --locked` on
# the box (the pinned toolchain and a C++ compiler it has); derived wall ~6 min of fuzzing (six 60 s targets) plus
# the test build and one sanitizer build, cold. `just deny` does not scan fuzz/, so fuzz/Cargo.lock is outside
# its advisory and license check; libfuzzer-sys is NCSA, which deny.toml does not allow, and nothing ships from
# fuzz/.
lab-fuzz:
    ./tools/box.sh 'bash tools/fuzz-lab.sh'

# engram-rate 바이너리. 측정은 tools/ref/engram-rate.sh가 임대 안에서 돌린다 —
# 이 레시피는 빌드만 한다(러너가 낡은 바이너리를 재는 것을 막는 단계).
build-engram:
    ./tools/box.sh 'cargo build --release -p bloomery-engram-lab --bin engram-rate'

# engram 토큰당 비용 표(기본 팔 여덟 — 캐시 팔은 --ids와 함께 --arms로 부를 때만 돈다). 기계 전역 임대를
# 잡으므로 리드가 조용한 시점에 친다.
measure-engram *ARGS: build-engram
    ./tools/box.sh 'bash tools/ref/engram-rate.sh {{ARGS}}'

# engram-reuse가 읽을 토큰 스트림. 참조 엔진의 토크나이저가 vocab만 읽는다 —
# 측정이 아니라서 임대도, 조용한 기계도 필요 없다(초 단위).
engram-corpus *ARGS:
    ./tools/box.sh 'bash tools/ref/engram-corpus.sh {{ARGS}}'

# ik의 답(프롬프트 32개의 greedy 다음 토큰). 오라클과 달리 파일 하나만 쓰고
# $BLOOMERY_DATA/ref는 건드리지 않는다 — argmax.sh가 끝에서 매니페스트 해시로 확인한다.
build-argmax:
    ./tools/box.sh 'bash tools/ref/build-argmax.sh'

argmax-ref:
    ./tools/box.sh 'bash tools/ref/argmax.sh'

# kv-clear / warmup 재현자. ik가 문맥의 n_eval이 0인 동안 들어온 "BOS 한 토큰" 디코드를
# 워밍업 그래프로 지어 전문가를 전부(64개) 돌린다 — 그 그래프가 쓴 KV가 그 시퀀스 전체를
# 바꾼다. 팔마다 그 술어의 접속사 하나씩만 뒤집는다. 산출물은 스크래치로만 간다.
build-kvclear:
    ./tools/box.sh 'bash tools/ref/build-kvclear.sh'

kvclear-probe *ARGS:
    ./tools/box.sh 'source tools/ref/ref-paths.sh && CUDA_VISIBLE_DEVICES= /root/bloomery-scratch/ikclear/bin/kvclear_probe -m "$MODEL" --prompts tools/ref/prompts.tsv -ngl 0 -c 512 -t 32 {{ARGS}}'

# Stage 1-1 gate: the dequantization oracle's sets against the gguf crate's hw tests: types, tensors and rows of
# the V2-Lite file and of the V4.1 file's first shard, and the synthetic rows of the types no model file on the box
# holds (q2_K, iq2_xs, iq3_xxs, iq4_xs), each bit for bit against ggml's `to_float`; --include-ignored brings the
# split reader's and the inventory's plain tests along. The sets open through their refset families
# (crates/refset/src/arch/dequant.rs), which refuse by name a set written by another harness or ggml build, from
# another model file, with a file that is not the one dumped, or never finished; `just dump-ref-dequant` writes
# them. gen-iq-tables.py --check holds each i-quant codebook of iq_tables.rs to the md5 its doc line records and
# reads no tree; its `--ik DIR` form (a tree cloned at the pin, for onboarding only) compares the file with a
# fresh extraction from that tree's headers byte for byte.
gate-1-1:
    ./tools/box.sh 'python3 tools/ref/gen-iq-tables.py --check && bash tools/gate.sh -p bloomery-gguf -- --include-ignored --nocapture'
# The dequantization oracle's sets, once per change of the ggml build, dequant_ref.cpp or the model files: builds
# the harness (tools/ref/build-dequant.sh) and dumps $BLOOMERY_DATA/ref-dequant-v2lite (V2-Lite),
# ref-dequant-v41<suffix> (the V4.1 file) and ref-synth (`--synthetic`), each with its DEQUANT.tsv
# (tools/ref/dump-dequant.sh). No lease, no GPU.
dump-ref-dequant:
    ./tools/box.sh 'bash tools/ref/dump-dequant.sh'

# The quant oracle's harness (tools/ref/quant_oracle.cpp) linked against llama.cpp mainline's libggml-base and libggml-cpu in the
# Qwen image-input oracle's tree (`just build-qvis-lcpp`; checked at its pin, never rebuilt here) into
# $BLOOMERY_DATA/bin/quant_oracle (tools/ref/quant-oracle.sh). No lease, no card.
build-quant-oracle:
    ./tools/box.sh 'bash tools/ref/quant-oracle.sh build'

# The quant oracle's set, once per change of quant_oracle.cpp or the mainline tree: for each ggml weight type and row length,
# seeded weight rows (quantized by ggml and random-code rows), their to_float, activation rows in the type's vec_dot_type and
# every vec_dot, under $BLOOMERY_DATA/ref-quant with its QUANT.tsv. The set opens through its refset family
# (crates/refset/src/arch/quant.rs), which refuses by name a set of another harness or mainline commit, of a model file, with a
# file that is not the one dumped, or never finished. Builds the harness first. No lease, no card; `just gate-refset` reads it.
dump-ref-quant:
    ./tools/box.sh 'bash tools/ref/quant-oracle.sh dump'

# 커밋 전 빠른 검증 (~수 초~1분): fmt + check-recipes + 변경된 순수 크레이트 테스트.
gate BASE='origin/main':
    ./tools/contrib-check.sh --tier t0 --base {{BASE}}

# The one fast GPU smoke (AGENTS.md "Fast Verification"): the qwen35moe whole-chain gate on the family's fixture, one run.
# The fixture tier needs a gate whose family has a fixture directory in tools/fixture-dirs.tsv. `gate-gpu-e2e` has none: its
# deepseek2 row is `self`, so under BLOOMERY_TIER=fixture it opens the real file and the gate fence (Tier::check_file) refuses it.
# qwen35moe's fixture is the one `fixture fetch qwen35moe` writes, and its fx_ sets are in the published reference-set dataset
# (tools/refset-publish/sources.tsv). tools/check-recipes.sh reads this one line and refuses a gate the fixture tier cannot
# run (a `self` or missing fixture row, a real-only.sh recipe).
smoke:
    BLOOMERY_TIER=fixture just gate-gpu-qwen35moe-e2e

# Every `weekly-*` recipe, one after another in this file's order (tools/weekly.py): the gates too long for a change's own run,
# most of them on a model's real file. A red one stops nothing; each exit code and wall is printed, and the exit is 1 when any
# was not 0. weekly-gpu-ds41-lost and weekly-gpu-glm5next-media-serve each have a command for two cards (BLOOMERY_CARD=both),
# which tools/box.sh refuses on a machine with one card, so there this recipe ends red and names them.
weekly:
    python3 tools/weekly.py

# B0b V4.1 인벤토리: 분할 GGUF의 헤더만 읽어 텐서 표를 뽑는다(임대 불필요, 텐서 바이트 미접촉).
# 표는 박스의 /tmp에 쓰고 scp로 회수한다 — 박스 작업 트리에 쓰면 다음 box.sh의 rsync --delete가 지운다.
# 회수한 표는 OUT(기본 target/v41-inventory.md)에 놓인다. 문서 사본(https://github.com/midagedev/rig-log/blob/main/docs/bloomery/v41-inventory.md)은 rig-log docs/bloomery/에 있고
# 이 트리에 쓰지 않는다.
inventory-v41 OUT='target/v41-inventory.md':
    ./tools/box.sh 'cargo run --release -p bloomery-gguf --bin gguf-inventory -- --markdown /tmp/v41-inventory.md "$BLOOMERY_V41_DIR"/*-of-*.gguf'
    mkdir -p "$(dirname {{OUT}})"
    scp "${BLOOMERY_BOX:-ws}:/tmp/v41-inventory.md" {{OUT}}

# GPU 헤드(P8의 head 조각): result_norm → lm_head(Q6_K) → argmax를 그래프 하나로 잡아
# 덤프의 마지막 토큰과 대조(정확성 실행, 핀된 헤드 밴드 안).
gate-gpu-head:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-head && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_head_gpu && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_head_gpu'

# m열 커널(q8_0·q8_0 heads·K-quant q3_K·q4_K·q5_K·q6_K·블록 대각 heads·공유 expert gate·up·헤드 argmax): m열 런치의 열 c가
# 그 열 하나를 m = 1로 쏜 결과와 비트 동일한지를 파일의 형식으로 고른 V4.1 실제 행과 합성 K(≤ 8192)에서 m = 1..8 전부
# 본다 — k토큰 스텝이 k개 순차 스텝과 비트 동일하려면 이것이 서야 한다.
gate-gpu-mcol:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-mcol && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_mcol && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mcol'

# bloomery-gpu's lib tests compile without a lock, then tools/gate.sh --gpu runs the compiled
# test executable under tools/gpu-gate.sh's shared card lock and runtime bound. The hw_ tests
# (graph.rs' capture, replay, host flags and node kinds; checkpoint.rs; host/step.rs' boundary) use device 0.
# A test that holds a stream shut (checkpoint.rs' Hold) or parks one on a wait it opens only after a driver call (host/tier.rs' parking_work) is named
# hw_held_ and runs in a second pass, one at a time: a device-wide sync in a parallel test (any cuMemFree) takes the
# driver's lock while it waits for that stream, and the call that would open it queues behind it. A test that waits for cuda-core's
# one retirement thread (tensor::settle_retirements, settled_handles) is hw_held_ too: in the parallel pass that thread runs every other
# test's frees first, and a wait there read 9.5 s of its old 10 s bound and past 30 s once (2026-12-08). hold::require_serial_pass
# refuses by name anywhere else. Then the lib tests of bloomery-verbs, the RDMA link's verbs, which open no NIC. just gate
# runs it. The three runs are independent: each runs whatever the one before returned (a red in the parallel pass no longer
# hides the held pass and the verbs, 2026-12-09: a `&&` chain stopped at the first red and the tail was run by hand), a line
# names each one's exit code, and the recipe ends with the first red's own.
[group('canary')]
gate-gpu-lib:
    ./tools/box.sh 'bash tools/gate.sh --gpu --oxide -p bloomery-gpu --release --lib -- --include-ignored --skip hw_held_; par=$?; RUST_TEST_THREADS=1 bash tools/gate.sh --gpu --oxide -p bloomery-gpu --release --lib -- --include-ignored hw_held_; held=$?; bash tools/gate.sh --release -p bloomery-verbs --lib; verbs=$?; echo "gate-gpu-lib rc: parallel $par held $held verbs $verbs"; rc=$par; if [ $rc = 0 ]; then rc=$held; fi; if [ $rc = 0 ]; then rc=$verbs; fi; exit $rc'

# bloomery-gpu-gates 라이브러리의 단위 시험(호스트 전용, 카드·게이트 락 없음). ptx.rs의 컨테이너 판독 계약 —
# 8의 배수 길이 페이로드의 마지막 본문, 번들 경계, 파서가 거부한 섹션은 빈 표가 아니라 오류 — 이 여기서 돈다.
# gpu 피처 없이 빌드하므로 디바이스 크레이트를 컴파일하지 않고, 그래서 평범한 cargo다. just gate가 부른다.
# probe_nvread's helper tests (batch split, quantiles, aligned spans, the seeded layer draw) run here too: the bin takes no feature.
# The lib runs with the `hf` feature, which adds the model file's fetch (model_file::fetch) and its tests.
[group('canary')]
gate-gpu-gates-lib:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-gpu-gates --features hf --lib && bash tools/gate.sh --release -p bloomery-gpu-gates --bin probe_nvread && bash tools/gate.sh --release -p bloomery-gpu-gates --bin oxart_ptxas -- --include-ignored'

# V4.1 오라클 세트(픽스처 파일의 ik 덤프 디코드 스텝 세트 fx_ref_deepseek41_{step4,d1n,d1,d2}_every_node)의 모든 행과 헤더를
# 하니스가 읽는지 본다. 세트는 어느 티어에서나 같은 데이터 디렉터리의 것이다(실제 파일의 ik 세트는 은퇴). 호스트 전용이라
# 카드도 게이트 락도 쓰지 않는다. 시험 둘의 출력이 섞이지 않게 한 스레드로 돈다.
gate-ds41-oracle:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-gpu-gates --lib -- --ignored hw_ds41_oracle --nocapture --test-threads=1'

# The --hf resolver (crates/hf, host only): the repo string, set selection from captured API listings (a split-file
# repo, mmproj and imatrix left out, zero and two matches refused), cache paths, the model named once, and the fetch
# through curl on file:// URLs (a resume from a truncated file, a refetch-free second start, size and digest refusals),
# and the offline start (a refused connection lets the one verified cached set stand in; zero or two, or an HTTP error
# from a local port, are refused). The pre-tokenizer rows' reading (`minimax_encode`: every row of the vocabulary table opens in the
# tokenizer as Hugging Face's `tokenizers` reads it, or is refused by name) runs with it. No network, no card.
[group('canary')]
gate-hf:
    ./tools/box.sh 'bash tools/gate.sh -p bloomery-hf --lib --test minimax_encode -- --nocapture'

# The Qwen3.8-Flash-Next vocabulary the folder reader derives (crates/hf, host only; BLOOMERY_QWEN38_HF names nvidia/Qwen3.8-Flash-Next-NVFP4's
# folder, of which it reads the tokenizer files and config.json): the digest of every key `hf::vocab::keys` derives is the one the reader gave
# before the pre-tokenizer rows, and the pre-tokenizer is still `qwen35`. No card.
gate-hf-vocab-qwen38:
    ./tools/box.sh 'bash tools/ref/needs-env.sh gate-hf-vocab-qwen38 BLOOMERY_QWEN38_HF && bash tools/gate.sh --release -p bloomery-hf --lib hw_the_qwen38_vocabulary_is_unchanged -- --ignored --nocapture'

# The Kimi K3 vocabulary the folder reader derives (crates/hf, host only; BLOOMERY_KIMI_K3_HF names moonshotai/Kimi-K3's folder, of which it
# reads the tokenizer files and config.json; BLOOMERY_KIMI_K3_GGUF names the K3 GGUF whose first shard's header it is held to, the box's
# UD-IQ1_S by default): every token, type and merge, the model and pre-tokenizer names and the bos, eos and padding ids are the header
# llama.cpp's converter wrote, and the keys pass the checks the folder map makes of serving's tokenizer. No card.
gate-hf-vocab-kimi-k3:
    ./tools/box.sh 'bash tools/ref/needs-env.sh gate-hf-vocab-kimi-k3 BLOOMERY_KIMI_K3_HF && bash tools/gate.sh --release -p bloomery-hf --lib hw_the_kimi_k3_folder_derives_the_gguf_header_vocabulary -- --ignored --nocapture'

# Inkling 2's DSpark draft from the Mini's folder (crates/hf, host only; BLOOMERY_INKLING2_HF names the folder, of which it reads
# config.json and the header of mtp.safetensors): the config reads as the common shape (the anchor form of the recurrent head, the fused
# context, the taps at the looped target's applications, the last the final row), the header holds every tensor the draft reads in BF16
# at its shape and nothing else, and the load's plan (the target's Q8_0 or BF16 head in place, the fold's W2 and c, the fuse and rnn_proj
# shapes) is the design's. No card.
gate-hf-draft-inkling2:
    ./tools/box.sh 'bash tools/ref/needs-env.sh gate-hf-draft-inkling2 BLOOMERY_INKLING2_HF && bash tools/gate.sh --release -p bloomery-hf --lib hw_the_inkling2_draft_header_plans -- --ignored --nocapture'

# MiniMax-M3.1-Flash's vocabulary from its checkpoint folder (crates/hf, host only; BLOOMERY_MM31_HF names the folder, of which it reads the
# tokenizer files, config.json and the chat template): the vocabulary `hf::vocab::keys` derives is MiniMax-M3's GGUF vocabulary (the
# `minimax-m2` pre-tokenizer, tokens, token types and merges at their digests, the bos, eos, padding and unknown ids and the stop list; id
# 16474 is the one difference), and the tokenizer serving builds from it encodes the 15,621 texts of the pinned corpus to the ids Hugging
# Face's `tokenizers` gives. No card.
gate-hf-minimax:
    ./tools/box.sh 'bash tools/ref/needs-env.sh gate-hf-minimax BLOOMERY_MM31_HF && bash tools/gate.sh --release -p bloomery-hf --lib hw_the_minimax_folder_derives_the_m3_gguf_vocabulary -- --ignored --nocapture && bash tools/gate.sh --release -p bloomery-hf --test minimax_encode -- --ignored --nocapture'

# The shared mapped checkpoint reader's dtype, span, shard and conversion contracts. No model or card.
[group('canary')]
gate-safetensors:
    ./tools/box.sh 'bash tools/gate.sh -p bloomery-safetensors --lib -- --nocapture'

# The shared checkpoint preparer's shard and tokenizer checks, without model files, and its split of a toy Kimi K3 and
# K3.1 folder (the whole folder, the K3-shaped file without the indexer, the indexer alone, the flags' refusals).
gate-prepare:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model-hf --bin prepare --test prepare_kimi -- --nocapture'

# The served tokenizer against the pinned HF corpus; BLOOMERY_QWEN38_HF names its checkpoint folder.
gate-prepare-corpus:
    ./tools/box.sh 'bash tools/ref/needs-env.sh gate-prepare-corpus BLOOMERY_QWEN38_HF && bash tools/gate.sh --release -p bloomery-model-hf --bin prepare hw_the_served_tokenizer_encodes_the_corpus_as_hf -- --ignored --nocapture'

# What the model description does with the hub (crates/model-hf, host only): the fixture fetch's header reads by range
# into sparse files, the refusal of a header that outruns its listing or a short range, and GLM-5.3-Flash's checkpoint
# map and tensor-parallel cuts on synthetic headers and the hf crate's checkpoint fixtures. No network, no card. The
# `fixture` bin's tests run in gate-fixture, the map against the real checkpoint in gate-glm5next-hf-map.
[group('canary')]
gate-model-hf:
    ./tools/box.sh 'bash tools/gate.sh -p bloomery-model-hf --lib -- --nocapture'

# MiniMax-M3.1-Flash's checkpoint map on a real folder (crates/model-hf, host only; BLOOMERY_MM31_FOLDER names the vendor's folder or its
# fixture cut): headers and tokenizer, no tensor bytes. Every tensor the folder stores is read, skipped (the vision tower, the projector) or a
# companion; the M3 reader reads the header the map writes and classifies every tensor; the counts and bytes are those the map's tables derive
# (the real folder: 60 layers, 89,632 stored tensors, 1,359 planned, 248,369,266,176 text bytes; the cut: 3 layers). No card.
gate-minimax31-folder:
    ./tools/box.sh 'bash tools/ref/needs-env.sh gate-minimax31-folder BLOOMERY_MM31_FOLDER && bash tools/gate.sh -p bloomery-model-hf --lib -- --ignored hw_the_minimax_folder_opens_as_the_m3_reader_reads_it --nocapture'

# ERNIE 5.5 Flash Preview's whole program on one card (gate_ernie55_e2e's doc) over the fixture cut (layers 0, 1 and 7 of the released
# folder: HCA with the dense lead, HCA routed, MLA-DSA routed), in three arms of one placement rule: the card's plan (every expert on the
# card, the prompt as the pass's units); the same card under a card-experts cap of half the routed experts (each routed layer's rest
# through the common host tier: a step around its go and wait, a prompt unit's rows around its batch port, the host experts read once a
# unit), opened from the cut's GGUF that bloomery-quantize writes (the profile's GGUF_MODEL, tools/ref/models/ernie5_5.sh, which
# ref-paths.sh's gguf_model resolves for the tier: a folder's MXFP4 stacks are made at load, so no load from the folder hosts one; a
# missing file ends the command by name before the build, never the card arm alone); and that hosted file opened again under the
# residency a server runs by default (every routed layer reseeded to the experts a first prompt picked, experts the plan left on the host
# promoted into slots below the card count). Against the numpy writer's sets `fx-np-ernie55` (short 34 ids, long 2,328 ids past the
# indexer's top-k): every layer's streams at the prompt's last rows, the routed picks as sets and their weights, the MLA-DSA selection
# (long), the logits before and after MultiMax, the teacher-forced greedy ids, each arm's step chain layer by layer; the hosted arms'
# prompts served by the batch port and not stepped; the graph against the eager chain; a reset model writing a fresh open's bits and
# holding its caches cleared; the promoted experts read within the same bands; the residency's own clauses: the unset word on each arm's
# plan (the serving word where the plan hosts experts, off beside a fixed placement, the step feed and a plan with none), the mid load's
# machine and source with each layer seeded by its plan, a history's boundaries (none, the prompt call, each step), the history twice
# with flips landing and the same bits, and a session's clear returning the machine to its seed.
# Fixture-only (tools/ref/fixture-only.sh): the released folder's sets have no family yet. Predicted wall [derived: the gate's three
# arms ran 26 s on the 5090; a warm build, and one that recompiles bloomery-device and what links it took 3.5 min; the histories add two
# runs of 192 steps and three clears, about 2 s at the arms' step rate]: under 4 min.
gate-gpu-ernie55-e2e:
    BLOOMERY_MODEL=ernie5_5 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-ernie55-e2e && __g=$(. tools/ref/ref-paths.sh && gguf_model) && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features ernie55,checkpoint --release --bin gate_ernie55_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ernie55_e2e --hosted-gguf "$__g"'

# The glm_loop body (crates/gpu-glmloop) end to end on the cut's GGUF, against the four reference sets of the Hugging Face forward
# (`fx-tf-glm54`; tools/ref/glm54-dump.sh), a token a step and a prompt in units of up to 512 rows: every visit's row, both walks' damp
# values and committed rows, each full layer's list, the routed picks, the last logits and the 16 greedy ids, over the experts on the card,
# on the host, half on each, a selection of 64 rows, and the card's again with the cached latents in q8_0; the cut of Q3_K experts
# (GGUF_FIXTURE_MIX) with them on the host and half of each layer paged through the NVMe tier; the cut in the served file's experts (GGUF_FIXTURE_LOWBIT: IQ2_XXS gate and up, Q3_K down) on the host
# and half on the card, visit by visit; the cut in the published files' types (GGUF_FIXTURE_PUBLISHED: IQ2_S gate, IQ2_XS up and down,
# Q6_K projections) the same two ways, and that model as llama.cpp's converter writes it (GGUF_FIXTURE_LLAMA_CPP) to the same bits; the
# units against the steps, and the same bits at any width of a unit; one prompt's logits between the loads; the captured chain against
# the eager one, a cut inside the second walk's ring and one past it back to a checkpoint, and the importance collector's counts over a
# looped layer's two visits, by steps and by units. The recipe also builds the family's two command-line tools. Its five files are read
# from the page cache.
# Fixture-only (tools/ref/fixture-only.sh): the sets are the cut's.
gate-gpu-glmloop-e2e:
    BLOOMERY_MODEL=glm_loop ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-glmloop-e2e && __g=$(. tools/ref/ref-paths.sh && gguf_model) && __m=$(. tools/ref/ref-paths.sh && echo "${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/$GGUF_FIXTURE_MIX") && __l=$(. tools/ref/ref-paths.sh && echo "${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/$GGUF_FIXTURE_LOWBIT") && __p=$(. tools/ref/ref-paths.sh && echo "${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/$GGUF_FIXTURE_PUBLISHED") && __c=$(. tools/ref/ref-paths.sh && echo "${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/$GGUF_FIXTURE_LLAMA_CPP") && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glmloop --release --bin gate_glmloop_e2e --bin generate_glmloop --bin ppl_glmloop && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glmloop_e2e "$__g" "$__m" "$__l" "$__p" "$__c"'

# The Ling 3.3 body (crates/gpu-ling33) end to end on the cut's GGUFs, against the reference sets of the publisher's forward
# (`fx-tf-ling33`; tools/ref/ling33-dump.sh): gate_ling33_e2e's doc names its loads and clauses.
# Fixture-only (tools/ref/fixture-only.sh): the sets are the cut's.
gate-gpu-ling33-e2e:
    BLOOMERY_MODEL=bailingmoe3 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-ling33-e2e && . tools/ref/ref-paths.sh && __g=$(gguf_model) && __r="${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}" && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features ling33 --release --bin gate_ling33_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ling33_e2e "$__g" "$__r/$GGUF_FIXTURE_Q8" "$__r/$GGUF_FIXTURE_IQ3" "$__r/$GGUF_FIXTURE_IQ2"'

# The GLM-5.4 seat of bloomery-serve on the cut's GGUF (gate_glmloop_serve's doc): one server at ctx 4096 loads (arch glm_loop, one slot),
# listens, answers a chat turn and keeps the prefix a request shares with the slot, by position within the rings' reach or back to a prompt
# call's checkpoint; a server at the serving defaults with a sixth of the experts on the host reads long prompts by whole layers (from the
# least length on, on a kept prefix, after a client that left), against one with every expert on the card; a server over a scripted
# engine parses a call in the template's own markup. The reasoning-split and turn-end clauses
# read the model's text and are the real file's (Tag::FileBound). Fixture-only (tools/ref/fixture-only.sh): the real file's serve is a hand
# check. One card (any idle one). Wall read 2026-12-24 (RTX 5090), lock waits apart: a 29 s warm build and a 12 s gate; the first server start
# of a newly built binary took 61 s to listen, a later one 3 s.
gate-gpu-glmloop-serve:
    BLOOMERY_MODEL=glm_loop ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-glmloop-serve && __g=$(. tools/ref/ref-paths.sh && gguf_model) && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint,glmloop --release --bin bloomery-serve --bin gate_glmloop_serve && D=target/glmloop-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_REF_MODEL="$__g" BLOOMERY_GATE_BOUND=900 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glmloop_serve --dir $D'

# The Ling 3.3 seat of bloomery-serve on the cut in the mix of the smaller file (gate_ling33_serve's doc): one server at ctx 4096 loads
# (arch bailingmoe3), listens, answers a chat turn, keeps the prefix a request shares with the slot at the slot's end or back at a
# prompt call's checkpoint, and refuses a raw prompt with a media placeholder by name; two servers over one folder keep every id before an
# edited message and before another conversation's first, and answer from the first one's cache and slot files; servers at the serving defaults with some of the
# experts on the host move them, plan without the bulk prompt where the card cannot lend its segments, read long prompts by whole layers and
# grow the cache past its floor; the lookup draft answers the plain ids, and two slots answer together as each alone; a server over a
# scripted engine parses a call in the template's own markup. The reasoning-split and
# turn-end clauses read the model's text and are the real file's (Tag::FileBound). Fixture-only (tools/ref/fixture-only.sh). One card.
gate-gpu-ling33-serve:
    BLOOMERY_MODEL=bailingmoe3 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-ling33-serve && __g=$(. tools/ref/ref-paths.sh && echo "${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/$GGUF_FIXTURE_IQ2") && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint,glmloop,ling33 --release --bin bloomery-serve --bin gate_ling33_serve && D=target/ling33-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_REF_MODEL="$__g" BLOOMERY_GATE_BOUND=900 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ling33_serve --dir $D'

# The Ling 3.3 seat with its DSpark draft on the cut (gate_ling33_serve --draft; the draft is the released one reading the cut's
# layers, GGUF_FIXTURE_DSPARK of tools/ref/models/bailingmoe3.sh, which holds the command that makes it): one server with the draft and
# one without answer the same six requests with the same ids, and the draft's context, read off its `draft context` records, is the whole
# prompt behind an edited message and the ids since the kept prefix behind a conversation put back from the prompt cache. Fixture-only
# (tools/ref/fixture-only.sh). One card.
gate-gpu-ling33-serve-draft:
    BLOOMERY_MODEL=bailingmoe3 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-ling33-serve-draft && __g=$(. tools/ref/ref-paths.sh && echo "${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/$GGUF_FIXTURE_IQ2") && __d=$(. tools/ref/ref-paths.sh && echo "${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/$GGUF_FIXTURE_DSPARK") && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint,glmloop,ling33 --release --bin bloomery-serve --bin gate_ling33_serve && D=target/ling33-serve-draft-gate && rm -rf $D && mkdir -p $D && BLOOMERY_REF_MODEL="$__g" BLOOMERY_GATE_BOUND=900 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ling33_serve --dir $D --draft "$__d"'

# bloomery-quantize on ERNIE 5.5 Flash Preview (crates/model-hf/tests/ernie55_quantize.rs; docs/quantize.md's ERNIE rows), host only
# (--cpu, no card): a toy folder of the three layer kinds in every stored format through the plan (the FP8 128-block projections Q8_0 by
# ggml's reference rule over the loader's values, the MXFP4 stacks the loader's bytes and the OCP decode of the stored planes, the
# description reading the GGUF as the folder, the experts the file's mapped runs), `--hf` reading a folder as `prepare` does, and a cut
# folder's bloomery.fixture.* keys landing in the GGUF so the fixture tier opens it; then the fixture cut twice (its folder is the fixture
# root's ernie55, E55Q_CUT names another): under the file type Q8_0, and under the lossless rule `\.weight$=fp8_b128` (the rule a hosted
# load's file is written with, gate-gpu-ernie55-e2e): no tensor Q8_0, every tensor of the GGUF byte for byte the folder loader's made
# tensor, nothing converted. The GGUFs go under the temp dir and are removed (E55Q_WORK moves them; E55Q_OUT, E55Q_OUT_FP8 keep one).
# Fixture-only (tools/ref/fixture-only.sh): the cut is three layers, the vendor's 43-layer folder is refused by name. Predicted wall
# [derived: the test's release build 32 s on a warm tree; its five tests 58 s, the two runs over the 5.5 GB cut 10.5 s and 7.0 s of
# them]: under 4 min.
gate-ernie55-quant:
    BLOOMERY_MODEL=ernie5_5 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-ernie55-quant && bash tools/gate.sh --release -p bloomery-model-hf --test ernie55_quantize -- --include-ignored --nocapture --test-threads=1'

# The Amazon Ergo fixture cut (tools/fixture-cuts/ergo.json; tools/ref/models/ergo.sh): the folder's first four layers (the dense block, two
# window-512 layers, the full NoPE layer) with the dense width 1,024 and the expert width 512, every plane cut on whole 32-value MXFP4 blocks,
# into /models/fixtures/ergo (`fixture cut` refuses an existing directory), then `fixture verify` against the source. ERGO_HF_FOLDER names
# the source (required: the box does not keep the released MXFP4 folder, so with none set the recipe ends by name). The reads are the shards of
# layers 0 to 3 and the unlayered tensors, from the drive that holds the folder. Predicted wall [derived: 12.9 GB of embedding and head and four layers' shards of 9.7 GB at the HDD's sequential
# rate, a cut writing 18.4 GB]: under 10 min.
cut-ergo:
    BLOOMERY_MODEL=ergo ./tools/box.sh 'cargo build --release -p bloomery-model-hf --bin fixture && target/release/fixture cut ${ERGO_HF_FOLDER:?ERGO_HF_FOLDER names the vendor Ergo folder, which the box does not keep} /models/fixtures/ergo --spec tools/fixture-cuts/ergo.json --card-budget 12G && target/release/fixture verify /models/fixtures/ergo --source ${ERGO_HF_FOLDER:?ERGO_HF_FOLDER names the vendor Ergo folder, which the box does not keep}'

# The Amazon Ergo cut's GGUF twin, the file tools/ref/models/ergo.sh names in GGUF_FIXTURE and the oracle (`just dump-ref-ergo`) reads:
# /models/fixtures/ergo-gguf/ergo-cut.gguf, written from the cut folder (`just cut-ergo`) by the quantize gate's cut test
# (crates/model-hf/tests/ergo_quantize.rs: ERGOQ_OUT keeps the file, so the test's clauses prove it on the way): the routed stacks MXFP4
# byte for byte, every other matrix Q8_0, the vectors F32, the cut's `bloomery.fixture.*` keys carried in. ERGO_GGUF_OUT names another path
# (its directory is made). An existing file is never replaced: the write ends at the quantizer's own refusal. Size [derived]: 9.1 GB (the
# Q8_0 trunk, embedding and head 5.65 GB, three routed layers at 512 wide 3.42 GB, the vectors 0.05 GB). Predicted wall [derived: the
# gate's cold build on a track's first cargo run, minutes, then the cut test inside the gate's 151 s]: under 10 min.
cut-ergo-gguf:
    BLOOMERY_MODEL=ergo ./tools/box.sh 'out=${ERGO_GGUF_OUT:-/models/fixtures/ergo-gguf/ergo-cut.gguf} && mkdir -p "$(dirname "$out")" && ERGOQ_OUT="$out" bash tools/gate.sh --release -p bloomery-model-hf --test ergo_quantize -- --include-ignored --exact hw_the_ergo_cut_quantizes_to_the_gguf_of_the_ggml_org_file --nocapture'

# bloomery-quantize on Amazon Ergo (crates/model-hf/tests/ergo_quantize.rs; docs/quantize.md's Ergo section), host only (--cpu, no card): a
# toy folder of both block kinds in every stored format through `--hf --hf-arch ergo` and the rule `ffn_(up|down)_exps\.weight$=mxfp4`
# (the ggml-org file's tensors, names, dims and types; every routed plane the checkpoint's block for block and its OCP MXFP4 value; every
# Q8_0 matrix ggml's reference rule over the checkpoint's values; the F32 vectors and the residual gate's fold; the keys), the plan
# printing and writing nothing, a folder whose shards are still arriving planned from its config, every refusal by name; then the fixture
# cut (`just cut-ergo`, the fixture root's ergo, ERGOQ_CUT names another) written to a GGUF and held to the same clauses and to its
# `bloomery.fixture.*` keys. The GGUF goes under the temp dir and is removed (ERGOQ_WORK moves it; ERGOQ_OUT keeps one). Fixture-only
# (tools/ref/fixture-only.sh): the cut is four layers, the vendor's 64-layer folder is refused by name. Its one clause that reads the vendor's
# folder, hw_the_full_folder_plan_prints_types_and_bytes, is a named `deferred(no vendor folder)` line and `--skip`: the box does not keep the
# folder and this recipe has no real tier, so no automatic run covers the clause; run it by hand with ERGOQ_FULL=<folder>. Predicted wall [derived:
# the ERNIE gate's build 32 s and its two runs over a 5.5 GB cut 17.5 s, scaled by bytes to this 18.4 GB cut]: under 5 min.
gate-ergo-quant:
    BLOOMERY_MODEL=ergo ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-ergo-quant && echo "deferred(no vendor folder): ergo_quantize hw_the_full_folder_plan_prints_types_and_bytes reads the released folder, which the box does not keep (ERGOQ_FULL names it by hand); no automatic run covers it" && bash tools/gate.sh --release -p bloomery-model-hf --test ergo_quantize -- --include-ignored --nocapture --test-threads=1 --skip hw_the_full_folder_plan_prints_types_and_bytes'

# ERNIE 5.5 Flash Preview's two halves in one pass (host only, no card; the model folder is the profile's, tools/ref/models/ernie5_5.sh:
# /data/models/ERNIE-5.5-Flash-Preview in the real tier, the cut tools/fixture-cuts/ernie55.json makes in /models/fixtures/ernie55 in the fixture tier).
# The description: the config's keys, the header's reading, the layers' stores, the plan on one 32 GB card, the stems both halves name and the
# refusals by name (crates/model/tests/ernie55_desc.rs and arch::ernie55, on a header built here from the loader's stem table). The loader: the
# quantization config's 128 by 128 FP8 scales (a bare `linear_o_group_proj` among them) and MXFP4 experts (crates/hf), the `ernie5` pre-tokenizer
# row and its bare BOS template, the gguf descriptor's stem types, and the checkpoint map on a toy folder of the three layer kinds with every
# refusal by name. The seam (crates/model-hf/tests/ernie55_meta.rs): the folder's header through the map, read by the description's reader and
# planned on a 5090 to the figures the description pinned (real: 3,347 card experts at 32,768 and 3,028 at 262,144; the cut: its 1,024), and the
# folder's tokenizer open as `ernie5` with BOS id 2. Real tier only: the 140,457 tensor headers planned with no refusal into 1,552 tensors of
# 155,069,470,588 bytes in 55 roles with the draft's 4,716 skipped. Both tiers: our ids equal the `tokenizers` package's on 117 cases (the cut's
# tokenizer.json is the folder's file). Headers and the vocabulary only, no tensor byte. Predicted wall [derived: 128 header reads ~5 s measured,
# a vocabulary load ~1 s, 117 short encodes, the description's tests under 1 s, a warm build]: under 2 min in the real tier, under 1 min in the fixture tier.
gate-ernie55-meta:
    BLOOMERY_MODEL=ernie5_5 ./tools/box.sh '. tools/ref/ref-paths.sh && export BLOOMERY_REF_MODEL=$MODEL && bash tools/gate.sh -p bloomery-gguf --lib -- arch::ernie55 --nocapture && bash tools/gate.sh -p bloomery-model --lib -- arch::ernie55 --nocapture && bash tools/gate.sh -p bloomery-model --test ernie55_desc -- --nocapture && bash tools/gate.sh -p bloomery-hf --lib -- ernie unk_or_byte --nocapture && if [ "${BLOOMERY_TIER:-real}" = fixture ]; then bash tools/gate.sh -p bloomery-model-hf --lib -- arch::ernie55 --nocapture; else bash tools/gate.sh -p bloomery-model-hf --lib -- --include-ignored arch::ernie55 --nocapture; fi && bash tools/gate.sh -p bloomery-model-hf --test ernie55_meta -- --include-ignored --nocapture && bash tools/gate.sh --release -p bloomery-tokenizer --lib -- pretok::tests::ernie5 --nocapture && bash tools/gate.sh --release -p bloomery-tokenizer --test ernie55 -- --include-ignored --nocapture && bash tools/gate.sh -p bloomery-serve --test ernie55 -- --include-ignored --nocapture'
# ERNIE 5.5's HCA attention sub-layer on the card at the released file's shapes (hidden 4096, 64 heads of 512, window 128, ratio 128,
# eight output groups, the query latent, YaRN on the rope tail) over bloomery-gpu's window ⧺ compressed attention, compressor and
# tail rope, with the VHA head mix, the grouped output and the sigmoid gate, against an f64 rule of the reference formula
# (gate_ernie55_hca's doc), seeded inputs, no model file: the step at positions across the window and block boundaries, the
# prompt form as the step's rows bit for bit (an aligned and an unaligned start), the head mix (the identity's bits, a seeded
# mix in band), the output gate's bits, the refusals.
gate-ernie55-hca:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features ernie55 --release --bin gate_ernie55_hca && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ernie55_hca'

# ERNIE 5.5 Flash Preview's MLA-DSA layer on the card at the released shapes (gate_ernie55_mla's doc: 64 heads of 192 + 64, v 256, kv_lora 512,
# the lightning indexer of 64 heads of 128 with top_k 2048 and a 128-cell window, the sigmoid output gate of the q latent), seeded inputs in a
# synthetic FP8_B128 / BF16 / F32 file, no model file, against an f64 rule of llama.cpp PR #31925: the k_b/v_b repack from the file's 448-row
# head blocks, the dense step below the cut at counts 1, 64 and 2,176, the selected step above it (the indexer's top-2048 ids exact, the output
# over that list), the prompt form's rows the step form's bits, a captured step replayed at other positions, the gate, the faults and the
# refusals by name. [predicted wall: ~16,000 one-token steps of ~0.35 ms and the host rule's ~15 s, under 1 min after a warm build]
gate-ernie55-mla:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features ernie55 --release --bin gate_ernie55_mla && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ernie55_mla'

# ERNIE 5.5 Flash Preview's latent mixture of experts on the card (gate_ernie55_moe's doc), seeded inputs at the released file's shapes
# (hidden 4096, latent 2048, 512 experts, the top 10, expert width 2048, then the fixture's 512), no model file: the two-router sigmoid
# selection with the bias for the pick only, the renormalized weights and the learned per-expert scale (ids equal, weights banded, the floor,
# zero and ties edges), the block's stages on the common card leg over MXFP4 stacks (the latent down, the SiTU gate and up, the down, the
# slot sum, the routed sum's norm, the latent up, the shared expert) against f64 rules, the prompt form against the step form, the same picks
# split between the card and the common host tier, the fault word on a NaN row, and the refusals by name. [predicted wall: derived from the
# bytes, the synthetic file's 3.4 GB written and uploaded twice at the released width, 16 steps and a 16-row unit of 40 launches a layer, the
# f64 rules on the host cores: under 5 min after a warm build]
gate-ernie55-moe:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features ernie55 --release --bin gate_ernie55_moe && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ernie55_moe'

# ERNIE 5.5 Flash Preview's trunk on one card (gate_ernie55_trunk's doc): the mHC mix with the RMS factor `1 / (sqrt(mean x^2) + eps)` over four
# streams of 4,096 values (F32 `hc_fn` [24, 16384] in pieces, the Sinkhorn split, the post and the fold), told from V4.1's `rsqrt(mean + eps)`; the
# head's four-row mix under V4's factor and its fold; MultiMax at 201,216 logits (each of the four terms alone, a non-finite logit refused, a
# captured replay); and `ernie55::Trunk` / `ernie55::Head` over a synthetic one-layer file at the released widths (the embedding repeated into
# the four streams, a site's pre and post, the dense SiTU block on FP8_B128 at 5 and 13 tokens, the head's normed rows and MultiMax logits).
# Seeded inputs against f64 rules, no model file.
gate-ernie55-trunk:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features ernie55 --release --bin gate_ernie55_trunk && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ernie55_trunk && bash tools/gate.sh --gpu --oxide --release -p bloomery-gpu-ernie55 --lib'

# --- ernie55serve ---

# The ERNIE 5.5 Flash seat of bloomery-serve on the fixture cut (gate_ernie55_serve's doc): the hybrid owner's seat over the placed body, the
# checkpoint folder opened once on the main thread and loaded from its header and part source. Two slots answer as each does alone (the shared
# slot clauses, two more loads); one server at ctx 4096 loads (arch ernie5_5, one slot, the cut's layers), listens, answers a chat turn and keeps the
# prefix a request shares with the slot up to the last prompt call's end (a checkpoint of the HCA window and compressor rings; the first
# reply wraps both rings, and the extended request's ids equal the same request's on an empty slot); a server under the router's resident bonus
# and the census answers and writes the census. The reasoning-split and turn-end clauses read the model's text and are the real folder's (Tag::FileBound). Fixture-only
# (tools/ref/fixture-only.sh): the real folder's serve is the milestone's hand check. One card (any idle one). Predicted wall [derived: two
# plan-only starts, one fixture load of the three-layer cut, the max-ctx arm's and the router levers', and a first start of the new binary's GPU code ~25 s (the
# solar2 seat's first-start measure)]: under 4 min after a warm build.
gate-gpu-ernie55-serve:
    BLOOMERY_MODEL=ernie5_5 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-ernie55-serve && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_ernie55_serve && D=target/ernie55-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=600 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ernie55_serve --dir $D'

# --- end ernie55serve ---


# ERNIE 5.5 Flash Preview's oracle sets (the fixture tier's refset family fx-np-ernie55; tools/ref/ernie55-dump.sh has the layout and the rows): the
# numpy reference tools/ref/ernie55_ref.py's f32 forward of the checkpoint folder on the CPU (one layer resident at a time; no llama.cpp, no
# transformers, no card) over the two prompts of tools/ref/data/ernie55 (34 ids and 2,328 ids, the second past the DSA indexer's top-k threshold), 8
# greedy steps each. BLOOMERY_TIER=fixture dumps the cut's sets as fx_ref_ernie55_{short,long}; the real tier's ref_ernie55_{short,long} have no
# refset family yet. A set's `# model` line is the folder's first shard, a cut's `# fixture` line is refset's, and its `# build` line names the
# writer by its md5, which the family pins: an edit of the writer moves the pin and the sets are dumped again. Under the CPU lease and its card
# (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/<slug>.card'; no card is in the tree for this dump yet, so write one before the first leased
# run); DUMP_DRY=1 in that variable prints the dump and stops before the lease. Predicted wall [derived: prefill and the steps are linear in the
# layer count and the prompt's tokens at the writer's threads; the cut's three layers take seconds, the real folder's 43 at their full widths take
# minutes]: seconds in the fixture tier, under 5 min in the real tier at the writer's default threads; bound BLOOMERY_DUMP_BOUND.
dump-ref-ernie55:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=300 BLOOMERY_MODEL=ernie5_5 ./tools/box.sh 'bash tools/ref/ernie55-dump.sh'

# Reference sets (crates/refset, host only): the readers' unit tests, then every family's sets in place
# against the family table — each complete, dumped from the file the tree runs, of the family's ik build.
# The draft set's family needs the profile's DSPARK_MODEL, exported as the dspark recipes do.
gate-refset:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-refset && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && bash tools/gate.sh --release -p bloomery-refset --lib -- --include-ignored --nocapture'

# Which reference sets are stale, one line each: with no arguments every family's sets in place, else
# `<family> <path>...` reads the sets at the paths as sets of that family (host only, reads only).
refset-check *ARGS:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh refset-check && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && cargo build --release -p bloomery-refset --bin refset-check && bash tools/host-gate.sh refset-check {{ARGS}}'

# The type census's header stubs: from tools/census/stubs.tsv (`python3 tools/type-census.py pin` writes it), the first
# header_bytes bytes of each real file are fetched from the hub at the row's revision, checked against header_sha256,
# written at ROOT/<org>/<repo>/<file> as a sparse file of file_bytes, and read back and checked again. ROOT is a
# directory on the box that does not exist or is empty (e.g. /models/census-stubs-<revision tag>): a rebuild goes to a
# new one. It reads the hub only: no card, no lock, not timed.
census-stubs ROOT:
    ./tools/box.sh 'python3 tools/type-census.py build "{{ROOT}}" tools/census/stubs.tsv'

# V4.1 호스트 스텝 계획: 디코드 걷기 단위 시험(위치 2,101개)을 돈 뒤, 픽스처 파일의 ik 덤프 디코드 스텝 세트
# (fx_ref_deepseek41_{step4,d1n,d1,d2}_every_node)의 그래프 입력 전부를 계획과 비트 단위로 대조한다(픽스처 오라클 절: 실제 티어는
# 이 절을 픽스처 티어에 넘긴다). 어떤 검사도 맡지 않은 입력은 빨강이다. 호스트 전용(카드·게이트 락 없음).
gate-ds41-plan:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::deepseek41::plan --nocapture && cargo build --release -p bloomery-gpu-gates --bin gate_deepseek41_plan && bash tools/host-gate.sh gate_deepseek41_plan'

# V4.1 어텐션 쪽 게이트 여섯을 한 프로세스(`gate_deepseek41_kernels`)에서 차례로 돈다. 게이트는 그 바이너리의 모듈
# (`shared/ds41_<이름>_gate.rs`)이고, 하나가 빨강이어도 나머지는 돈다. ARGS에 게이트 이름(hc comp index engram attn chain_attn)을
# 주면 그것만 돈다. 어느 절도 ik 덤프 세트를 읽지 않는다(실제 파일의 ik 세트는 은퇴): 파일의 텐서와 메타데이터에 시드한 입력,
# 합성 입력을 이 바이너리가 옮겨 쓴 우리 규칙과 대조한다. 게이트마다 V4.1 파일의 메타데이터를 읽으므로 모델을 고정한다.
# - hc: V4.1 하이퍼커넥션(B4): 사슬 커널(RMS·분할 K hc_fn gemv·HC_PRE), HC_POST와 접기를 서브층마다 시드한 스트림(5토큰·1토큰)에서
#   우리 규칙의 옮겨 쓴 판과 비트 대조한다. 비유한 값의 fault word(HcQuant·F32Product)도 본다.
# - comp: 입력에서 키를 투영하는 층의 인덱스 키(`ds41_index_key_input`)를 고정 시드의 합성 행에서 우리 규칙과 비트 대조하고, 거부와
#   fault를 본다.
# - index: V4.1 인덱서(op F: 쿼리·가중치·점수·top-k 목록)를 파일의 투영 가중치와 시드한 입력으로 내는 층 전부에서 우리 규칙과 대조한다.
#   위치 301의 항등 목록과 그 위의 attention을 접두 경로와 비트 대조하고, 16,384·32,768행의 합성 깊이 케이스(심어 둔 동점 포함),
#   재실행 비트 동일과 캡처된 재생까지 본다. 목록은 행 오름차순, 동점은 낮은 행.
# - engram: V4.1 engram 호스트 쪽: 스텝의 도우미 스레드가 읽는 행과 호출 스레드가 읽는 행이 같은 id의 같은 바이트이고(스텝마다
#   쌍의 맞는 버퍼), 한 rank의 열이 전체의 그 열인지 합성 토큰 열로 본다. 커널은 발사하지 않는다.
# - attn: V4.1 어텐션(B4): 텐서코어 세그먼트 패스(압축 접두와 인덱서가 고른 행 두 경로)와 머리별 sink 병합을 모델의 머리 수·창·sink와
#   고정 시드의 합성 행으로 우리 f64 규칙과 KERNEL_BAND 안에서 대조한다. 압축 출처마다 깊이 케이스, 범위 밖 선택 행의 fault, 그래프 재생.
#   sink를 읽으려고 V4.1 모델 파일을 연다.
# - chain_attn: V4.1 attention 조각(B5 1단계, chain G1): 위치 4와 301의 40층 전부에 시드한 입력(스트림·접은 입력·창 링·압축 행·
#   압축기 링)을 주고, 단계 이미지의 words, 재생 = eager와 층 종류별 노드 수, 후보(G2s) 절을 본다.
gate-gpu-ds41-kernels *ARGS:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-ds41-kernels && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_deepseek41_kernels && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_deepseek41_kernels {{ARGS}}'

# V4.1 device-linked lib tests: rope tables match ggml even at positions outside the oracle set.
# Include ignored hw_ checks for pre-activation gate/up errors under the common GPU card lock.
[group('canary')]
gate-gpu-ds41-lib:
    ./tools/box.sh 'bash tools/gate.sh --gpu --oxide -p bloomery-gpu-deepseek41 --release --lib -- --include-ignored'

# V4.1 서버 엔진 결합(gpu-gates의 bind, deepseek41 기능 뒤에 있어 gate-gpu-gates-lib가 빌드하지 않는다)과 모든 서버 좌석이 나눠 쓰는
# 비전 좌석(vision_seat: 플래그, 투영기↔텍스트 검사, 인코더 자리와 reserve, 표의 위치당 바이트, `vision` 레코드)과 임베딩 모델의
# 사이드 좌석(side_seat: 플래그)의 호스트 단위 시험:
# 샘플링 스텝이 엔진의 로짓 버퍼 하나를 빌려 쓰고, 길이가 다른 호출자 버퍼는 이름 붙은 오류다. 카드·게이트 락 없음.
# With `checkpoint` on, model_file::fetch's admission test runs too: a checkpoint build's `--hf` takes a checkpoint
# repo, and the side seat, which opens GGUF only, refuses it before any shard download. The start's agent half
# (start::, behind the same feature: the class an error of the start path names, the plan line a seat's notes make, the
# early listener's hand-over) runs here, since gate-gpu-gates-lib builds without it.
# The set has no `vision`, so the build-without-tower arm of the image flags' check (`check_before_model_refuses_images_in_a_build_without_vision`,
# `the_side_models_image_flags_are_refused_in_a_build_without_vision`) runs here, before any model path; gate-serve-draft-rules holds the seats
# at the build with it.
[group('host')]
gate-ds41-bind:
    ./tools/box.sh 'bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features deepseek41,hf --lib -- vision_seat:: && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features deepseek41,hf --lib -- side_seat:: && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features deepseek41,checkpoint --lib -- model_file::fetch::tests::checkpoint_support_is_checked_before_download --nocapture && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features deepseek41,hf --lib -- bind:: && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features deepseek41,hf --lib -- start::'

# The Qwen3.8 serve seat's feed rules (bloomery-serve-qwen38's own unit tests, behind the deepseek41 feature like bind):
# the route trace takes only the step feed, no MTP draft, one slot and no residency word but off; the step feed takes
# no MTP draft and no such word; a step-fed prompt is never cut at a message start; the one levers list the server and its
# gate parse (shared/qwen38_levers.rs) holds exactly the levers the seat reads; the default slot count's floor fallback
# answers the NVMe tier floor's refusal and a unified pool's PoolBudget, and no other; a checkpoint folder's plan holds
# its least part reads on the NVMe tier arena's floor, and on a unified pool an unset context fits under them while a
# set one is refused. The shared serve client
# holds the reply evidence; serve_config holds the settings file's overrides and named refusals. The V4.1 soak's
# readers of the same replies refuse a served answer they cannot read (soak_ds41_serve's own unit tests), and the
# decide seat gate reads set D's grids and spans whole or refuses them by name (gate_clef_serve's own unit tests).
# The seat's `mtp width` record and the `mtp summary` it shares carry the width chooser's
# state in their pinned shape (record::tests::width_records). Host only, no card or gate lock.
[group('host')]
gate-q38-serve-rules:
    ./tools/box.sh 'bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features deepseek41,gemma-embedding2,hf --lib -- serve_client:: && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features deepseek41,gemma-embedding2,hf --lib -- serve_config:: && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features deepseek41,gemma-embedding2,hf --lib -- record::tests::width_records && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features deepseek41,gemma-embedding2,hf --bin bloomery-serve-qwen38 && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features deepseek41 --bin soak_ds41_serve && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features glm5next,clef,mimo2,solar2,minimaxm3,flint,vision,gemma-embedding2,hf,checkpoint --bin gate_clef_serve'

# The shared draft's prompt boundaries and per-slot costs in the other serve targets that include it, and the Raon seat's
# unset draft rule: a request drafts while its think span is open, up to the tag that closes it; and the Mistral 5 seat's own
# (its cache files' identity, its template). The launcher's checks
# before the fetch (`gate_serve_preflight`, `shared/serve_preflight_tests.rs`) start the seat binaries the recipe builds first, each at the feature
# set the other gates build it at (`bloomery-serve` at the release list, with `vision`; the stand-alone ds41 and qwen38 seats at theirs), so the
# files in target/release are the ones every lane runs. The clauses are unit tests of one bin (`--bin`): a `--test` target would compile and
# link every bin of the package under its call's set and replace the ones other lanes run. The two bins' own unit tests run first at the
# set without `vision` (a test of a bin's own tests writes nothing to target/release). The without-`vision` clauses moved, 2026-11-16:
# `a_build_without_vision_refuses_images_before_the_fetch` and the without-`vision` arm of `disabled_images_refuse_limits_before_the_fetch`
# need a `bloomery-serve` built without `vision`, and `bloomery-serve` is a shipped bin, held to the release list (with `vision`) in every
# target dir (check-recipes). They are now in-process tests of the check every seat calls before its fetch
# (`vision_seat::Flags::check_before_model`, and the side seat's `--embd-` wrap of it) that `gate-ds41-bind` runs as `--lib` at its set
# without `vision` (`deepseek41,hf`): a `--lib` call builds the library's test harness and links no bin, and a `--lib` call here would
# widen this gate's reach to every file of the lib. Host only, no card or gate lock.
[group('host')]
gate-serve-draft-rules:
    ./tools/box.sh 'bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features glm5next,clef,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint,glmloop,ling33,mistral5,glimmer --bin bloomery-serve --bin bloomery-serve-ds41 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint,glmloop,ling33 --release --bin bloomery-serve && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41,vision,gemma-embedding2,hf --release --bin bloomery-serve-ds41 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41,gemma-embedding2,hf --release --bin bloomery-serve-qwen38 && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint,glmloop,ling33 --bin gate_serve_preflight'

# The V4.1 binaries' `--place` word (`generate::Place`, behind the deepseek41 feature like bind): each alias and its card
# list (`a6000+3090` is `bp`) planning the machine its plan function makes, a list word planning its own cards, and every
# refusal by name before any plan. The GLM generator's TP plan holds rank order and bytes at N = 1, 2 and 4. Every
# --place word llama-server's flags make (llama_place) parses at the seats and resolves on the census. The V4.1
# generator's `--preflight` (ds41_preflight, behind `checkpoint` too) counts its ranks only against a unified pool.
# Host only, no card or gate lock.
[group('host')]
gate-ds41-place:
    ./tools/box.sh 'bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features deepseek41 --lib -- generate:: && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features deepseek41 --lib -- llama_place::seat_words && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features deepseek41 --lib -- llama_launch:: && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features glm5next-hf --bin generate_glm5next && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features deepseek41,checkpoint --lib -- ds41_preflight::'

# A PLE site's two kernels (Qwen3.8's layer 1, bloomery_gpu::ple) on synthetic inputs, no model: the gate bit for bit
# against its host rule and within a derived per-value bound of the exact f64 values; the dilated conv bit for bit
# against its host rule; then the m-column, ring-wrap, rollback, reset, fault and refusal clauses.
gate-gpu-ple:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_ple && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ple'

# 조립된 V4.1 스텝(B5 1단계, pos < 512·선택 없음)을 게이트 배치로 엔진 입구를 거쳐 돌린다. --structure: 캡처된 스텝의
# 커널·메모리 연산 배치 수가 조각들이 예측한 수와 같고, 코퍼스 id를 step4·d1·d2의 위치까지 걸은 스텝의 재생이 eager 실행과
# 비트까지 같다(두 티어 모두; 세트의 상태 주입은 없다).
# --sets (픽스처 오라클 절, 실제 티어는 픽스처 티어에 넘긴다): 픽스처 파일의 ik 덤프 step4·d1n 세트에서 층마다 덤프의 상태를
# 주입해 eager 스텝 하나 — engram 행 id와 라우터 id는 정확히(근접 동률은 면제), 서브층마다 스트림은 전파 밴드 안,
# result_output의 argmax는 동률 밴드. 3090, 게이트 락.
# --select(2단계, 같은 픽스처 오라클 절): d1(top_k 64)·d2 세트, 인덱서 층마다 선택이 실제로 일어나는 자리 — 리스트가 그 층
# 점수의 정확한 top-k인지, 인덱서의 쿼리·가중치가 포락선 안인지, ik 리스트와의 차이가 동률 밴드 안뿐인지; 리스트를 바꿔 끼웠을 때
# 어텐션이 받는 영향은 포락선에 합쳐 잰다.
# --kld-walk (both tiers): the V4.1 loss tool's walk (ppl_ds41, shared/ds41_ppl.rs) over the prose corpus's first 128 ids as two chunks
# of 64, twice: the same bytes (a reset that leaves state behind makes the second walk another file), and `score_ppl` of the file
# against the same model reads KLD within the band the records' storage derives, every top id the record's but a close pair's.
# --skew-structure, --skew-sets, --skew-api (C4 ktok-skew, shared/ds41_skew.rs), on the same load after those, from a
# reset: tokens t and t+1 as two rows one layer apart on one stream against two one-token steps, bit for bit.
# --skew-structure: the captured nodes exactly twice the step's by kind and kernel name, the batch order, each row's
# shadow table. --skew-sets (fixture-oracle clause: the real tier leaves it to the fixture tier): after the fixture sets step4 and d1 are injected, both rows' logits, streams, folds and lists and every
# cache, compressor state and history equal the steps in turn, eager and replayed, and after a rollback (t+1 refused)
# one step of another token equals the steps. --skew-api: the engine's entry (step_pair, rollback), graph and eager,
# then the deep cuts. One load.
# --feed, alone after --slots, on a load at the default levers: a file whose batch-read tensors are all Q3_K, or in the other
# formats the batch reads (BLOOMERY_FIXTURE_VARIANT=istadense: ISTA's dense types), is fed by the prompt batch with no refusal
# and its prompt call answers the same last token the ids stepped one by one do (each side's top-1−top-2 margin printed: the
# batch is held to the reference in bands, so a near-tie flip is the oracle's known one); a file with a tensor neither the
# batch nor the step reads is fed as steps, `Body::batch_refusal` names a tensor that decided it. Under
# BLOOMERY_FIXTURE_VARIANT=istadense every clause above reads that file's own oracle sets, `fx_istadense_...`.
# --imatrix DIR, alone after --feed (fixture tier; the real tier decides nothing here): the V4.1 importance collection (ppl_ds41 --imatrix,
# shared/ds41_imatrix.rs: the prompt batch with the prompt triangle off) over two chunks of 512 ids of AGENTS.md: ours opens through the
# quantizer's reader, a dense weight's count is the rows walked, a routed stack's the rows times the picks, a gate weight is its up weight
# (counts); and a second walk from a reset collector writes the first's bytes (repeat). One load.
# 2026-11-27: the live comparison with ik's llama-imatrix on the same fixture and text (names: the weights both files hold; means: every column
# within the band ik's mean-of-squares allows) moved to `just lab-ds41-imatrix-ref` with the reference trees gone (no live reference trees,
# 2026-11-24: the box keeps no ik tree, and this tail ended 1 with llama-imatrix missing). No gate pins our V4.1 importance matrix against ik's now;
# counts and repeat are what still pin the collector. Follow-up: freeze ik's imatrix of the V4.1 fixture over this text (a refset family) and put
# names and means back against the file.
[group('v41-load')]
gate-gpu-ds41-step *ARGS='--structure --sets --select --kld-walk --skew-structure --skew-sets --skew-api':
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_deepseek41_step && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_deepseek41_step {{ARGS}} && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_deepseek41_step --slots && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_deepseek41_step --feed && D=target/ds41-imatrix-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_deepseek41_step --imatrix $D'

# gate-gpu-ds41-step's `--imatrix DIR` with the live part (`--imatrix DIR --ref`: shared/ds41_imatrix_gate.rs): the V4.1 importance collection over two chunks of
# 512 ids of AGENTS.md against ik's llama-imatrix on the same fixture and text (IK, the V4.1 oracle tree; the CPU reads it while the card walks): ours opens
# through the quantizer's reader and holds every weight of ik's but the listed ones, none of ik's lacks but the listed ones (names); a dense weight's count
# is the rows walked, a routed stack's the rows times the picks, a gate weight is its up weight (counts); every column of the means within the band ik's
# mean-of-squares allows (means); and a second walk from a reset collector writes the first's bytes (repeat). Fixture tier. A lab-* recipe: no landing
# selects it. Opens with one named refusal (tools/ref/need-tree.sh, rc 66) when the ik tree has no llama-imatrix: the tree is models/deepseek41.sh's IK
# (ik-idxkey, a worktree of ik_llama.cpp on v41/idxkey-fix) and `cmake --build build --target llama-imatrix` in it builds the binary. One load.
[group('v41-load')]
lab-ds41-imatrix-ref:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh '. tools/ref/ref-paths.sh && bash tools/ref/need-tree.sh --check lab-ds41-imatrix-ref IK "$IK/build/bin/llama-imatrix" "the V4.1 oracle tree (models/deepseek41.sh IK) needs llama-imatrix built in it: cmake --build build --target llama-imatrix" && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_deepseek41_step && export IK && D=target/ds41-imatrix-ref && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_deepseek41_step --imatrix $D --ref'


# The tensor-parallel V4.1 body (`body::open_rank`) on the original-format fixture folder, one, two and four ranks on
# the one visible card, past one rank each a process of its own in a rank group over TCP ends on the loopback (the
# bin's doc lists the clauses). The card budget is unset: a rank holds every expert on the card. Fixture-only (tools/ref/fixture-only.sh): the real file's ranks are loaded across
# nodes, not on one card.
# A rank holds every expert of the v41-folder fixture on the one card, so the card's room is the gate's fact: (n1) asks the
# usable bytes of the least card it is measured green on and (n2), (n4) those of the one card the rank groups are (the bin's
# ONE_RANK_ROOM and RANKS_ROOM, each a dated PIN); a card with less leaves the clause by name (`deferred(real) no-card-room`),
# never loads to find out. The lane word `BLOOMERY_CARD=a6000` keeps a box's A6000 (the card in view on a one-card machine).
gate-gpu-ds41-tp:
    BLOOMERY_MODEL=deepseek41 BLOOMERY_CARD=a6000 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-ds41-tp && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41,checkpoint --release --bin gate_deepseek41_tp && unset BLOOMERY_CARD_BUDGET && bash tools/gpu-gate.sh gate_deepseek41_tp'

# V4.1 전문가 층(host/tier.rs, twoeng R3)의 루프백: 스테이지와 층을 한 카드(3090, 게이트 배치)의 Gpu 둘에 올린다.
# The gate plan puts each layer's id prefix [0, n_l) on the card; the tier plan moves its last 23 ids (n_l−23 … n_l) to
# device 1 (the tier), the (b′) shape. 기준은 게이트 계획 자체(합집합이 한 카드에)다. 두 적재는
# 차례로, 기준 먼저. --union(T1): 산문 프롬프트 16위치를 한 스텝씩, 탐욕 32스텝, 쌍 4번(그래프),
# 프롬프트와 4스텝(eager)이 기준과 argmax·logits 비트까지 같고 스테이지 그래프 노드 수가 같다; 전제: 층이 가진 층마다
# 라우팅된 슬롯이 한 번 이상 갔다. --fault(T2): 층 카드 폴트가 스텝의 오류·독, 리셋 뒤 기준과 같다. --lost(T3): 층
# 스트림을 호스트 플래그 뒤에 묶으면 데드라인 안에 카드 상실 이름, CardLost 독, 다음 스텝·리셋 거절. --two(T7): 두 장치에
# 같은 전문가가 있는 계획은 업로드 전에 이름으로 거절. 프롬프트 배치(tierbatch, twoeng R4): --batch(B7) P = 64 배치 하나가
# 같은 적재에서 스텝으로 먹인 것과 logits 밴드(logits_band::walk: clear top-1 같음, max·rms 핀) 안이다; --batch2(B7 그룹) P = 1024
# 배치 둘을 한 그룹으로 돌린 것이 기준 적재의 배치 호출과 토큰·logits 비트까지 같고(층 전문가도 기준도 같은 GEMM) 그룹이 실제로 둘이었다; --bfault(B2) 층 카드 폴트를 올린 뒤의 프롬프트 호출이 같은 폴트로 끝나고 독,
# 리셋 뒤 스텝과 같은 밴드 안이다; --blost(B3) 층 스트림을 묶은 채 프롬프트 호출이 데드라인 안에 카드 상실 이름과 CardLost 독으로 끝난다.
# --bfeat(B8) 따로 한 번 더 적재해, 적재가 배치 버퍼를 만든 뒤 드래프트 특징 탭을 붙이고 prepare_prefill을 다시 부른다(--place bp가
# 드래프트를 여는 순서). 같은 id의 프롬프트 호출이 드래프트 창으로 넘긴 특징이 전 위치를
# 넘긴 호출의 것과 위치·값 비트까지 같고, 전 위치 호출의 특징은 P = 513 스텝의 특징과 FEATURE_REL_PIN 안이다; 전제: 배치 둘이 한 그룹, 넓은 호출은 두 배치 모두에서 행을 넘겼다. 드래프트 헤더는 프로필의 DSPARK_MODEL.
# B7 feeds 64 positions and B8 513 (two batches): the batch call's depth against the steps is gate-gpu-ds41-prefill's oracle, so
# these keep only what the tier loopback load shows. The lost-card clauses --lost (T3), --blost (B3) and --bfirst (B3f) are not
# in the landing run: weekly-gpu-ds41-lost runs them. The 3090's plan on either card (shared/gate_card.rs), gate lock.
# --bnode (B9) serves the tier from a loopback tier_server child, the binary beside the gate, and feeds B7's prompt as one
# batch: within B7's band of the same load's steps, the node computing its block of every tiered layer-batch (the slots the
# host leaves to its leg are its routed slots). It runs
# in the default list; the recipe builds tier_server beside the gate (with deepseek41, flint and mistrallarge4, the one feature set every recipe builds it with).
# --rank (B10) plans under a router-rank file the gate writes (BLOOMERY_EXPERT_RANK, set on a child of the gate alone): the child's plan
# names the file, keeps the plan's counts and holds each layer's hottest n_l ranked ids on the card instead of its id prefix; under it T1
# holds (the tiered carve answers the reference load of that plan bit for bit), and the prompt fed one step a position sits within the
# logits band of the same steps over the plan without the file (a card expert and a host expert are not one result bit for bit).
# It runs in the default list.
[group('v41-load')]
gate-gpu-ds41-tier *ARGS='--union --fault --two --batch --batch2 --bfault --bfeat --bnode --bnodeskip --rank':
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41,flint,mistrallarge4 --release --bin gate_deepseek41_tier --bin tier_server && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_deepseek41_tier {{ARGS}}'

# V4.1 plan (b′) on both cards (--place bp): the stage on the A6000, the expert tier and the DSpark draft on the 3090.
# The reference is the same plan with every tier set joined to the stage card's (one card, no tier code); --loopback, by
# name only, adds the plan with the tier on the A6000 beside the stage (two Gpus on one card). The draft is on the 3090
# in every load; the plans are made under a card budget so the A6000 holds both sets; the stage keeps each layer's id
# prefix and the tier the next ids. --union: the prose prompt (32 ids, from the corpus id the gate pins) step by step, 48 greedy steps, then the prompt
# through the draft and 16 DSpark passes: the stepped part's tokens and logits rows bit for bit the reference's, the call and
# passes within the logits band (logits_band::walk_at; the call's tier experts and the reference's on the grouped GEMM) and their accepted
# proposals within a pin of the reference's over the walked passes, the stage graph's node count the reference's; precondition: every tier layer sent 3 or more routed slots, the passes kept and rejected a proposal.
# --windows N: no clause, the evidence for the pinned corpus id: the first N starts at stride 1024, each one's per-layer hits and clause numbers.
# --lost: the tier's stream held behind a host flag, the step named as a lost card within the deadline, no token,
# CardLost, the next step refused; not in the landing run: weekly-gpu-ds41-lost runs it. Two loads, one after the
# other. Both cards (BLOOMERY_CARD=both: both gate locks), alone in a batch.
# Group solo, reason r2 (both cards: the plan (b′) holds the stage on the A6000 and the tier and the draft on the 3090 at once): a
# fixture-tier run keeps it, so it stays `solo`, not `solo-real`.
[group('solo')]
[group('v41-load')]
gate-gpu-ds41-twocard *ARGS='--union':
    BLOOMERY_MODEL=deepseek41 BLOOMERY_CARD=both ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_deepseek41_twocard && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && bash tools/gpu-gate.sh gate_deepseek41_twocard {{ARGS}}'

# The lost-card clauses: gate_deepseek41_tier --bfirst --blost --lost (B3f, B3 and T3: the loopback's tier stream held
# behind a host flag before a fresh load's first prompt call, before a prompt call, before a step, on the 3090, each on
# a load of its own) and gate_deepseek41_twocard --lost (before a step on plan (b′), both cards, one load): the call or
# the step fails within the go deadline and its grace naming the lost card, the host tier is poisoned as a lost card
# (CardLost), the next call or step is refused by that poison and a reset by name. Then the tier gate's T1, T2, B7, B2 and
# the same three lost-card clauses again over BLOOMERY_TIER_LINK=loopback (two pages on one card and the host pump that
# carries each go and done between them, host/link/pump.rs), and again over BLOOMERY_TIER_LINK=tcp (the same two pages,
# each end's posts framed over one loopback TCP stream and landed by a receiver thread, host/link/tcp.rs): every clause
# as over the shared page. Weekly: `just weekly`
# runs it, and `just affected` names it when a file its triggers in tools/gate-paths.tsv match changes. Alone in a batch.
# Group solo, reason r2 (the twocard leg holds both cards): a fixture-tier run keeps it, so it stays `solo`, not `solo-real`.
[group('solo')]
[group('v41-load')]
weekly-gpu-ds41-lost:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41,flint,mistrallarge4 --release --bin gate_deepseek41_tier && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && bash tools/gpu-gate.sh gate_deepseek41_tier --bfirst --blost --lost && BLOOMERY_TIER_LINK=loopback bash tools/gpu-gate.sh gate_deepseek41_tier --union --fault --batch --batch2 --bfault && BLOOMERY_TIER_LINK=loopback bash tools/gpu-gate.sh gate_deepseek41_tier --bfirst --blost --lost && BLOOMERY_TIER_LINK=tcp bash tools/gpu-gate.sh gate_deepseek41_tier --union --fault --batch --batch2 --bfault && BLOOMERY_TIER_LINK=tcp bash tools/gpu-gate.sh gate_deepseek41_tier --bfirst --blost --lost'
    BLOOMERY_MODEL=deepseek41 BLOOMERY_CARD=both ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_deepseek41_twocard && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && bash tools/gpu-gate.sh gate_deepseek41_twocard --lost'

# 상주 교체의 r8 → Q3_K 풀기(`ds41_r8_q3k_groups`, 그룹 하나를 블록 하나가 제자리에서): 무작위 r8 워드를 V4.1 파트
# 모양(2304행 × 20 슈퍼블록)과 홀수 폭 작은 모양으로 풀어 참조 커널 `ds41_r8_q3k`와 `qdot::unpack_q3k_r8`의 바이트와
# 같고 파트 밖 보호 워드를 건드리지 않으며 창이 잡은 컨텍스트 핸들을 돌려주는지, 잘못된 파트(16바이트 경계 밖, 21 슈퍼블록,
# 반 그룹)는 이름 붙은 오류인지 본다.
# 모델 파일 없음.
gate-gpu-ds41-unpack:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_deepseek41_unpack && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_deepseek41_unpack'

# V4.1 host streaming in a prompt call (BLOOMERY_HOSTSTREAM, set on in the gate) over the residency at mid-p<P>-s1 (P half
# the fewest routed experts the plan's stage card holds in a layer; a card with fewer than two leaves its clauses by name), plan
# (b′), groups of 2, the host set locked, both cards, one load. First the residency's own clauses (shared/ds41_residency.rs,
# streaming off): the host-set refusal at load (a host one byte short of the churn pool, named, before the load), then on
# the load c6 (a DSpark pair pass keeping one row folds what one step folds), c1 (the prose history twice, same tokens and
# logits, flips landed), the admitted experts' slots byte for byte a static load's (the r8 unpack), the host set's
# residency answers, the tier entries unmoved, the passes' kinds and kept rows (the prompt call one pass, 0 kept), c3
# (the copy stream held 1 s, same history), the serve seat's reset leaving the residency, c7 (a reset back to the seed,
# no host byte released). Then, streaming on: s2 (a call that streams, then the same call on the placement it left admits
# nothing and gives the same argmax and logits), s1 (a 1,536-id call and 8 steps free and with the copy stream held 1 s:
# the same picks per group and layer, tokens and logits), s3 (4 prose and 4 code windows of 512 ids, streaming off and
# on: where they first differ, on's top-1 margin below 1.5). Both cards, alone in a batch; `--place a` runs every
# clause on the stage card alone, with no tier batch.
# Group solo, reason r2 (both cards: plan (b′) on the A6000 and the 3090 at once): a fixture-tier run keeps it, so it stays `solo`.
[group('solo')]
[group('v41-load')]
gate-gpu-ds41-callstream *ARGS:
    BLOOMERY_MODEL=deepseek41 BLOOMERY_CARD=both ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_ds41_callstream && bash tools/gpu-gate.sh gate_ds41_callstream {{ARGS}}'

# The same residency clauses on plan (a), the serving plan: every layer and the head on the largest card in view, no tier card
# (gate_ds41_callstream --place a --only residency; the tier clause asks that the host map holds no tier entry), and
# the static clause, whose load of the dumped card table follows the residency load's teardown, then the serving
# default's load: the word the V4.1 seat runs with BLOOMERY_RESIDENCY unset on this plan (mid-p0-s1 where the host takes
# its churn pool, else the first P whose pool fits), its pinned count and c1. The card alone, the host set locked, one
# load at a time, alone in a batch. The binary plans the device it finds (`Place::on_host`), never a card by name.
# Group solo-real, reason r1 (its host set is locked under the big-load lock: the whole file on the real tier, ~15 GB on a fixture)
# on one card, the lane word `BLOOMERY_CARD=a6000` (the A6000 where a box has one, else the card in view): alone in the real tier,
# and in the fixture tier fixed to lane B.
[group('solo-real')]
[group('v41-load')]
gate-gpu-ds41-residency-a:
    BLOOMERY_MODEL=deepseek41 BLOOMERY_CARD=a6000 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_ds41_callstream && bash tools/gpu-gate.sh gate_ds41_callstream --place a --only residency'

# V4.1's attach of the NVMe expert tier (shared/nvtier_family.rs, whose clauses a second family calls): a paged arm
# against an all-RAM arm on the same file, plan (a), the residency off, the r8 pair off — the paged plan's arena is
# the given slots, the tier built and covering every paged layer, one prompt call and greedy steps bit for bit the
# all-RAM arm's, the tier's card leg unattached, the room under the floor, the arena under its floor and the r8
# sidecar on a paged plan each refused by name, and the unset residency `off` with why `paged`. Each arm's room and
# arena reach the plan through PlanInputs, so no environment crosses the tiers. The largest card in view alone, one load at a
# time; the binary plans the device it finds (`Place::on_host`), never a card by name.
# Group solo-real, reason r1 (its host set is the whole file on the real tier, ~15 GB on a fixture) on one card, the lane word
# `BLOOMERY_CARD=a6000` (the A6000 where a box has one, else the card in view): alone in the real tier, and in the fixture tier
# fixed to lane B.
[group('solo-real')]
[group('v41-load')]
gate-gpu-ds41-nvtier:
    BLOOMERY_MODEL=deepseek41 BLOOMERY_CARD=a6000 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features deepseek41 --bin gate_ds41_nvtier && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_ds41_nvtier && bash tools/gpu-gate.sh gate_ds41_nvtier'

# V4.1 long runs on the gate placement, three arms on one load, the host set populated and locked
# (BLOOMERY_HOST_LOCK=1 unless the environment says otherwise: populated pages alone are reclaimed under
# another process's reads). --faults first, the process's first steps after the load: 32 greedy graph
# steps after a reset, each step's faults outside the engram helper read around it; from step 2 on no
# major fault and at most the pinned minor ones. Then, every position through the finite probe before the
# engine steps it: --free, the prompt "Once upon a time" (prompts.tsv row 7, tokenized by the file's own
# vocabulary) then up to 330 greedy tokens; --trigger, prompt row 0 plus the 311
# fed ids whose last position selects six layer-34 experts that all score 0, then 16 greedy tokens. Red on
# a fault over the pin, a non-finite stream at any seam, a run of 8 equal generated tokens, or an eager argmax
# that is not the engine's token. Solo: its fault pin is a host-memory count another lane's model load moves. ARGS go after the three
# arms (`-n N`). FAIL-first for the faults arm: BLOOMERY_BOX_ENV="BLOOMERY_HOST_POPULATE=0 BLOOMERY_HOST_LOCK=0".
# The 3090's plan on either card (shared/gate_card.rs), gate lock.
# PIN(2026-11-18): the real-file ik set retired; ik cannot read bq3km's engram schema; no fixture set carries this clause
[group('solo')]
[group('v41-load')]
gate-gpu-ds41-long *ARGS:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-ds41-long && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_deepseek41_long && BLOOMERY_HOST_LOCK=${BLOOMERY_HOST_LOCK:-1} BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_deepseek41_long --faults --free --trigger {{ARGS}}'

# The candidate mask past the 16,384 positions where it first selects, on the live model at the serving context (gate
# placement, 3090), two loads one after the other. G2, gate_deepseek41_long --candidates: 16,448 prose ids through the
# prompt batch, then 32 eager steps with the attention piece's candidate tap armed; at every step layer 20's kept blocks
# are the reference's selection over its own scores and each consumer's compaction and list hold to them, and some list
# the mask changed. G2b, gate_deepseek41_prefill --cand: positions 16,300-16,500 as one batch call and as 200 steps
# from the same keep point, every ring, compressor state, compressed row, index key and the last logits bit for bit.
# The landing batch runs no model-load prefill past 16,384: the wiring at depth lands on the chain_attn gate of
# gate-gpu-ds41-kernels (synthetic G2s), and below the bound every candidate launch is a no-op, so the batch-set indexing
# past it is proved here alone. Weekly: `just weekly` runs it, and `just affected` names it when a file its triggers in
# tools/gate-paths.tsv match changes. Alone in a batch.
[group('solo')]
[group('v41-load')]
weekly-gpu-ds41-cand:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh weekly-gpu-ds41-cand && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_deepseek41_long --bin gate_deepseek41_prefill && BLOOMERY_HOST_LOCK=${BLOOMERY_HOST_LOCK:-1} BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_deepseek41_long --candidates && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_deepseek41_prefill --cand'

# ik가 V4.1 파일로 prompts.tsv의 행 PROMPT를 greedy로 잇는다(CPU, 디코드마다 토큰 하나, CPU 임대 안). 읽는 게이트는 없다:
# ik가 읽지 못하는 V4.1 파일은 러너가 이름으로 거부한다(ik_opens_model). 러너 머리말 참조.
ik-greedy-ds41 PROMPT='0':
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'PROMPT={{PROMPT}} bash tools/ref/ik-greedy.sh'

# V4.1 decode CLI, functional run (no timing): generate_ds41 feeds the prompt one real step per id, then greedy
# -n tokens, and prints them. The recipe loads the step gate's placement on the 3090 (--place gate); generate_ds41 runs
# the routing bonus's default there, so its tokens are comparable with gate-gpu-ds41-long's free arm only under
# `BLOOMERY_BOX_ENV=BLOOMERY_ROUTE_RESIDENT_BONUS=0 just gen-ds41` (a bare lever in the environment does not cross box.sh);
# later arguments override the placement (a flag given twice takes its last value) —
# `BLOOMERY_CARD=a6000 just gen-ds41 --place a …` loads the serving placement (a) on the A6000. 3090, gate lock.
[group('v41-load')]
gen-ds41 *ARGS:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gen-ds41 && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin generate_ds41 && bash tools/gpu-gate.sh generate_ds41 --place gate {{ARGS}}'

# The V4.1 binaries' record schemas (crates/gpu-gates/src/record.rs) into tools/bloomery/schema/, which record.rs's
# checked_in_schemas_are_current holds to the binaries', and the engine's plans the flow model reads
# (generate_ds41 --plan, placement (a), P 128/256/384/512/1536/4096/16384, CED on and off) into tools/flow/plans/:
# P 1536 is weekly-gpu-ds41-flowcounts' three-batch arm, P 16384 the prefill headline's prompt. Loads nothing onto a card;
# runs with the A6000 in view, since --place a plans the stage on the largest visible card. Each plan runs at the plan
# room (tools/ref/plan-room.sh: BLOOMERY_HOST_ROOM pinned); a plan that moves with the room turns the refresh red.
records-refresh:
    #!/usr/bin/env bash
    set -euo pipefail
    BLOOMERY_MODEL=deepseek41 BLOOMERY_CARD=a6000 ./tools/box.sh 'bash tools/ref/real-only.sh records-refresh && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin generate_ds41 --bin bloomery-chat --bin gate_deepseek41_prefill >&2 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41,gemma-embedding2,hf --release --bin bloomery-serve-qwen38 >&2 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41,vision,gemma-embedding2,hf --release --bin bloomery-serve-ds41 >&2 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,vision,hf,glm5next-hf --release --bin generate_glm5next >&2 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate_qwen3moe --bin clef_hidden >&2 && cargo build --release -p bloomery-gpu-gates --bin probe_nvread >&2 && for b in generate_ds41 bloomery-chat bloomery-serve-ds41 bloomery-serve-qwen38 gate_deepseek41_prefill generate_glm5next generate_qwen3moe clef_hidden probe_nvread; do target/release/$b --records-schema; done && for P in 128 256 384 512 1536 4096 16384; do for c in on off; do echo "#> tools/flow/plans/ds41-p$P-ced-$c.rec generate_ds41 --plan --depth $P --place a under BLOOMERY_CED=$c at the plan room" && bash tools/ref/plan-room.sh $P $c; done; done' | python3 tools/bloomery/records.py refresh

# The flow model's queue entries held to the engine's (3090, placement gate): generate_ds41 -n 2 under
# BLOOMERY_STEP_STATS=1 prints its counter (`stat prefill front`, `stat prefill lb`), at --depth 512 once at the default
# group and once under BLOOMERY_PREFILL_GROUP=1, and at --depth 1536 at the default group: three configs, which the
# group lever of 2 runs as one group (a lone last batch joins the group before it), so the model's group wrap and its
# fold are held too. The two default-group configs are one --arm list of one load and one process — 512/2, 1536/2,
# then 512/2 again: the third arm repeats the first, so a state that leaks across the session's clear between arms
# shows — and before each arm after the first generate_ds41 asserts the model came back (position 0, not poisoned,
# each card's free bytes). The group arm keeps its own process: the group lever is load-level on V4.1. Each is a
# tools/gpu-gate.sh run whose log goes to a file; then tools/flow/ds41_prefill.py --counts on each log, which compares
# it layer-batch by layer-batch with the model's config for each arm's own `call plan` (PG2 or PG1) over the engine's
# plan of that P (tools/flow/plans/, `just records-refresh`). Red unless both run rc 0, the arm log prints three
# `arm <k>: counts: equal` lines (one an arm) and its repeat verdict `repeat of arm 0: equal`, the group log its one
# `counts: equal`, and the arm run's stderr two `state back at arm <i>: ok` lines (one a checked boundary). Two loads;
# generate_ds41 names the arm list's order first (`arms in order:`). The arm run's stderr goes to a file and is printed
# whole after it, its rc kept; logs and --counts output in target/flowcounts-gate/.
# Weekly: `just weekly` runs it, and `just affected` names it when a file its triggers in tools/gate-paths.tsv match
# changes.
[group('v41-load')]
weekly-gpu-ds41-flowcounts:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh weekly-gpu-ds41-flowcounts && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin generate_ds41 && D=target/flowcounts-gate && rm -rf $D && mkdir -p $D && { BLOOMERY_STEP_STATS=1 bash tools/gpu-gate.sh generate_ds41 --place gate --arm 512/2 --arm 1536/2 --arm 512/2 > $D/g-arms.log 2> $D/g-arms.err; ga=$?; cat $D/g-arms.err; (exit $ga); } && BLOOMERY_STEP_STATS=1 BLOOMERY_PREFILL_GROUP=1 bash tools/gpu-gate.sh generate_ds41 --place gate --depth 512 -n 2 > $D/g1.log && { python3 tools/flow/ds41_prefill.py --counts $D/g-arms.log > $D/g-arms.counts; ra=$?; python3 tools/flow/ds41_prefill.py --counts $D/g1.log > $D/g1.counts; r1=$?; cat $D/g-arms.counts $D/g1.counts; echo "--counts rc: the --arm list (512, 1536, 512 again) $ra, BLOOMERY_PREFILL_GROUP=1 $r1"; [ "$ra" = 0 ] && [ "$r1" = 0 ] && [ "$(grep -c "^arm [0-9]*: counts: equal$" $D/g-arms.counts)" = 3 ] && grep -q "^repeat of arm 0: equal$" $D/g-arms.counts && grep -qx "counts: equal" $D/g1.counts && [ "$(grep -c "^state back at arm [0-9]*: ok$" $D/g-arms.err)" = 2 ] && echo "the state back: ok before arms 1 and 2" && echo "weekly-gpu-ds41-flowcounts: PASS"; }'

# The served draft, bit for bit (3090, placement gate): generate_ds41 under BLOOMERY_DRAFT=lookup must emit the plain
# run's tokens. One prompt, both arms, -n 64: the first 128 ids of the code corpus. Red unless the two `tokens` lines are
# identical and the draft arm both kept and rejected a proposal (0 < accepts < proposals in its draft summary).
# The draft arm runs at BLOOMERY_MTP_WIDTH=fixed: the gate pins the draft's tokens, and the width chooser's `cost` mode
# decides on host wall time, so under load it verifies only its warm-up passes.
# Both arms run at BLOOMERY_ROUTE_RESIDENT_BONUS=0, the file's own routing; gate_serve_start's (s11) holds the unset default, the same
# beside a draft as without one.
# Two loads, each its own tools/gpu-gate.sh run: the gate compares the CLI's two arms as shipped; logs in target/draft-gate/.
[group('v41-load')]
gate-gpu-ds41-draft:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-ds41-draft && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin generate_ds41 && D=target/draft-gate && rm -rf $D && mkdir -p $D && C=$(head -n 128 "$BLOOMERY_DATA/engram/corpus-code.ids" | paste -sd, -) && BLOOMERY_ROUTE_RESIDENT_BONUS=0 bash tools/gpu-gate.sh generate_ds41 --place gate --tokens "$C" -n 64 > $D/code-plain.log && BLOOMERY_MTP_WIDTH=fixed BLOOMERY_ROUTE_RESIDENT_BONUS=0 BLOOMERY_DRAFT=lookup bash tools/gpu-gate.sh generate_ds41 --place gate --tokens "$C" -n 64 > $D/code-draft.log && grep -h "^draft summary " $D/code-draft.log && grep "^tokens " $D/code-plain.log > $D/code-plain.tok && grep "^tokens " $D/code-draft.log > $D/code-draft.tok && echo "code plain $(cat $D/code-plain.tok)" && echo "code draft $(cat $D/code-draft.tok)" && cmp $D/code-plain.tok $D/code-draft.tok && echo "code: tokens identical" && S=$(grep "^draft summary " $D/code-draft.log) && P=$(echo "$S" | sed -n "s/.*proposals=\([0-9]*\).*/\1/p") && A=$(echo "$S" | sed -n "s/.* accepts=\([0-9]*\).*/\1/p") && [ "$A" -gt 0 ] && [ "$A" -lt "$P" ] && echo "code: accepts $A of $P proposals: both branches ran" && echo "gate-gpu-ds41-draft: PASS"'

# The DSpark loop (3090, placement gate). gate_deepseek41_dsloop: the target's feature tap of the draft's target_layers
# (header only) — node counts equal the step's predicted nodes plus the taps, each mean right after the MoE join before
# its tapped layer, and its features equal, bit for bit, the host mean of the eagerly read streams for the eager step,
# the graph step and both rows of a pair pass. Then generate_ds41 prompt row 0, -n 64, plain and BLOOMERY_DRAFT=dspark,
# both under the same card budget (BLOOMERY_CARD_BUDGET=21542M), which holds the draft's seat as a reserve on the 3090
# inside the plan, the plain run planning the draft's seat (--seat-dspark) so both runs plan the same card experts.
# PIN(2026-11-03): was 13G, set when the draft sat beside the plan; the seat's 8230M now sits inside the budget, so the
# budget is the floor with the seat plus the room 13G left the experts (467 card experts): 13G + 8230M = 21542M.
# Red unless the tokens lines are identical and the draft summary's proposals equal its passes (the draft arm runs at
# BLOOMERY_MTP_WIDTH=fixed: the gate pins the draft's tokens on every pass, not the width chooser, whose `cost` mode
# decides on host wall time) and its accepts are neither 0 nor every proposal. Every arm runs at BLOOMERY_ROUTE_RESIDENT_BONUS=0,
# the file's own routing (gate_serve_start's (s11) holds the unset default, the same beside a draft as without one).
# Logs in target/dsloop-gate/.
# Then gate_deepseek41_dsloop --draft-load reads the draft arm's `load draft=dspark` record (no card, no gate lock; the
# arm ran on a gate card under its lock, where no other process runs): the card's loss around the load past the draft's
# counted buffers, taken - (resident - working), must be within the formula's scratch allowance, SCRATCH_ALLOWANCE
# (64 MiB). The runtime refuses on the load's own count and never on taken, which another process's allocation would
# move; the captured graphs and kernel modules are held by this clause.
# In the fixture tier, whose arms run at --place a with the residency machine, --drafts-ahead then reads the draft arm's
# `residency pass` records: every boundary between two drafted rounds was made under the later round's block. The real
# tier's --place gate runs no machine.
# Fixture tier (BLOOMERY_TIER=fixture): every step runs on the one card the runner takes, generate_ds41 at --place a under
# the fixture's header budget (the one box.sh exports, the draft beside the target on that card), and the draft's accept
# rate, which the fixture's random draft does not have, is left to the real tier by a deferred line.
# Lane A (fixed 3090) in both tiers: the real tier's generate_ds41 calls are --place gate, which takes the 3090 on the box.
[group('v41-load')]
gate-gpu-ds41-dspark-loop:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin generate_ds41 --bin gate_deepseek41_dsloop && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_deepseek41_dsloop --structure --tap && D=target/dsloop-gate && rm -rf $D && mkdir -p $D && if [ "${BLOOMERY_TIER:-real}" = fixture ]; then BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} BLOOMERY_ROUTE_RESIDENT_BONUS=0 bash tools/gpu-gate.sh generate_ds41 --place a --prompt-id 0 --ctx 4096 -n 64 --seat-dspark > $D/plain.log && BLOOMERY_MTP_WIDTH=fixed BLOOMERY_ROUTE_RESIDENT_BONUS=0 BLOOMERY_DRAFT=dspark BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh generate_ds41 --place a --prompt-id 0 --ctx 4096 -n 64 > $D/dspark.log; else export BLOOMERY_CARD_BUDGET=21542M && BLOOMERY_ROUTE_RESIDENT_BONUS=0 bash tools/gpu-gate.sh generate_ds41 --place gate --prompt-id 0 --ctx 4096 -n 64 --seat-dspark > $D/plain.log && BLOOMERY_MTP_WIDTH=fixed BLOOMERY_ROUTE_RESIDENT_BONUS=0 BLOOMERY_DRAFT=dspark bash tools/gpu-gate.sh generate_ds41 --place gate --prompt-id 0 --ctx 4096 -n 64 > $D/dspark.log; fi && grep -h "^load draft=\|^draft summary " $D/dspark.log && target/release/gate_deepseek41_dsloop --draft-load $D/dspark.log && { [ "${BLOOMERY_TIER:-real}" != fixture ] || target/release/gate_deepseek41_dsloop --drafts-ahead $D/dspark.log; } && grep "^tokens " $D/plain.log > $D/plain.tok && grep "^tokens " $D/dspark.log > $D/dspark.tok && echo "plain $(cat $D/plain.tok)" && echo "dspark $(cat $D/dspark.tok)" && cmp $D/plain.tok $D/dspark.tok && echo "tokens identical" && S=$(grep "^draft summary " $D/dspark.log) && P=$(echo "$S" | sed -n "s/.*proposals=\([0-9]*\).*/\1/p") && A=$(echo "$S" | sed -n "s/.* accepts=\([0-9]*\).*/\1/p") && N=$(echo "$S" | sed -n "s/.* passes=\([0-9]*\).*/\1/p") && [ -n "$N" ] && [ "$P" = "$N" ] && echo "proposals $P = passes $N: every pass verified a proposal" && if [ "${BLOOMERY_TIER:-real}" = fixture ]; then echo "deferred(real) file-bound: accepts $A of $P proposals (the real draft accept rate)"; else [ "$A" -gt 0 ] && [ "$A" -lt "$P" ] && echo "accepts $A of $P proposals: both branches ran"; fi && echo "gate-gpu-ds41-dspark-loop: PASS"'

# The V4.1 Engram in both layouts, bit for bit: the fixture's upstream twin (tools/ref/fixture-engram-upstream.sh: one
# per_layer_token_embd table, engram_gate = q * k in f32, engram_kv, the ple.* keys, the rows and the kv Q6_K transcoded
# exactly from the fixture's Q3_K) and its per-site counterpart (the fixture's layout and keys with the twin's numbers: the
# same Q6_K tables and wkv, engram_q the twin's gate, engram_k F32 ones), each through generate_ds41 at --place a on the
# first five ids of corpus-prose.ids and eight decode steps (-n 9: the prompt call's row and the steps'), both under the
# twin's header budget. Red unless both sets are the current fixture's (engram-relayout.py check), the two runs place the
# same experts on the card and the host, their tokens lines are identical and every logits row is bit-equal
# (tools/bloomery/rows.py diff). The sets carry the same values, so what the gate holds is each layout's reader: the one
# table's base rows and the ple.* offsets against the per-site tables, the folded gate read as the query gain with a key
# gain of ones. The fixture itself rounds its bf16 gains apart (the fold rounds q * k once) and reads Q3_K rows: lab-engram
# holds its rows to the twin's, bit for bit.
# Fixture-only (tools/ref/fixture-only.sh): the public files are in the upstream layout alone, so the real tier has no
# per-site twin to hold them to; the real file's open is generate_ds41's. Logs in target/engram-layout-gate/.
[group('v41-load')]
gate-gpu-ds41-engram-layout:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-ds41-engram-layout && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin generate_ds41 && D=target/engram-layout-gate && rm -rf $D && mkdir -p $D && F=$(. tools/ref/ref-paths.sh && printf %s "$FIXTURE_FILE") && T=$(. tools/ref/ref-paths.sh && python3 -I tools/ref/engram-relayout.py twin "$FIXTURE_DIR") && U=$(find "$T" -maxdepth 1 -name "*-00001-of-*.gguf" 2>/dev/null) && P=$(find "$T/per-site" -maxdepth 1 -name "*-00001-of-*.gguf" 2>/dev/null) && if [ -z "$U" ] || [ -z "$P" ] || [ "$(printf "%s\n" "$U" | wc -l)" != 1 ] || [ "$(printf "%s\n" "$P" | wc -l)" != 1 ]; then echo "gate-gpu-ds41-engram-layout: $T and $T/per-site do not hold one first shard each: just fixture-engram-upstream writes them (exit 66)" >&2; exit 66; fi && python3 -I tools/ref/engram-relayout.py check "$U" --source "$F" && python3 -I tools/ref/engram-relayout.py check "$P" --source "$F" && UB=$(. tools/ref/ref-paths.sh && FIXTURE_FILE=$U fixture_budget) && IDS=$(head -n 5 "$BLOOMERY_DATA/engram/corpus-prose.ids" | paste -sd, -) && echo "prompt ids $IDS; per-site $P; twin $U (budget $UB for both)" && arm() { BLOOMERY_CARD_BUDGET=$UB BLOOMERY_V41_MODEL=$1 BLOOMERY_REF_MODEL=$1 BLOOMERY_FIXTURE_MODEL=$1 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh generate_ds41 --place a --ctx 4096 --tokens "$IDS" -n 9 --top2 9 --rows $D/$2.rows > $D/$2.log && sed -n "s/^plan .*\(card_experts=.* layers\) card_budget=.*/\1/p" $D/$2.log > $D/$2.plan && grep "^tokens " $D/$2.log > $D/$2.tok && echo "$2 $(cat $D/$2.plan)" && echo "$2 $(cat $D/$2.tok)"; } && arm "$P" persite && arm "$U" upstream && [ -s $D/persite.plan ] && cmp $D/persite.plan $D/upstream.plan && echo "plan: the same experts on the card and the host" && cmp $D/persite.tok $D/upstream.tok && echo "tokens: identical" && N=$(sed -n "s/^rows .* n=\([0-9]*\).*/\1/p" $D/persite.log) && python3 -I tools/bloomery/rows.py diff $D/persite.rows $D/upstream.rows --n "$N" && echo "gate-gpu-ds41-engram-layout: PASS"'

# V4.1 배치 프리필(`body::prefill`)을 게이트 배치에서: corpus-prose.ids 앞부분으로 3001스텝 디코드 오라클을 한 번 뜨고(DSpark
# 드래프트의 특징 탭 포함), P ∈ {1, 127, 128, 129, 511, 512, 513, 2300}과 분할 700+400·1800+1000·300+2700마다 모든 층의 창 링·
# 섀도 행·압축 행·인덱스 키·압축기 상태, 탭 행, logits가 P번 스텝과 비트 동일해야 한다. The 3090's plan on either card, gate lock. `--cases a,b`·
# `--no-split`은 FAIL-first용 부분 실행, `--seams P`는 판정이 아니라 첫 어긋난 이음매를 찾는 로케이터.
[group('v41-load')]
gate-gpu-ds41-prefill *ARGS='':
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_deepseek41_prefill && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_deepseek41_prefill {{ARGS}}'

# V4.1's bulk prompt pass (`BLOOMERY_PREFILL_BULK`, the routed experts the card does not hold streamed over the link, every expert on the
# card) against the decode steps: calls of 2700 and 4096 ids and the split 700+2900, the last logits within the prefill gate's band, the
# taps and the cuts exact; before them one call by how a sub-layer moves every position's streams, the first routed experts against plain
# calls of its ids and, the residency off, the first attention of each kind and the Engram, their projections batch-wide against by chunk, and
# the lent slots read back before a step; the lane's own count of the layers and experts it ran, a fault inside a pass, and a call that fails in a pass with no fault (an observer's error, a copy the lane cannot stage, a layer's copies whose failure is recorded behind the last of them) and then
# runs again with no reset. Four arms: the residency off, the pass's room its own, at 4,096 rows, which a call fills to the last, and at
# 8,192, whose first call joins a layer in two chunks (a chunk is 4,096); `mid-p0-s1`, the room lent by the card's experts, their pick under the call's last pass and behind it, a failed call's experts back where they were, and a give-back that fails; and the
# same at 2,048 rows, so each call runs two passes, the late layers without a row in the first. Two more, `--bulk-grow`, are the pass as a server runs it, its lever unset and
# then 4,096 rows, under a K/V floor of 1,024: a second slot whose first pages take the experts' slots inside its call, a call on the slots left, two passes where
# fewer are (a named lever's), the default groups where too few are, and a reset that gives them all back. A last one, `--bulk-yield`, at a host room short of
# the plan's growth: the host experts that yield to the pass's host half, and a call past what the plan counts, in the default groups by name. Fixture tier: the arm's third word caps the
# card's experts, so some stay on the host for the lane to copy. A lent room takes whole 2 MiB pages of the upper halves of the stacks: 1,058
# at 4,096 rows, 770 at 2,048 [derived from the fixture's header]. 1,440 experts are 160 a layer; the last two arms take slots one a layer at
# a time and find the 4,096 rows gone at 147 a layer and the 2,048 at 102, so about 1,340 is the least cap of the third arm.
# The arm without a machine keeps 400: its own room, 2.9 GB at 8,192 rows [derived], comes out of the same card budget. Any card, gate lock.
[group('v41-load')]
gate-gpu-ds41-bulk:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_deepseek41_prefill && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && for a in off:4096:400 off:8192:400 mid-p0-s1:4096:1440 mid-p0-s1:2048:1440 mid-p0-s1::1440:1024 mid-p0-s1:4096:1440:1024 mid-p0-s1::1440:1024:yield; do IFS=: read -r res rows n floor what <<< "$a"; cap=$([ "$BLOOMERY_TIER" = fixture ] && echo BLOOMERY_CARD_EXPERTS_CAP=$n || echo BLOOMERY_R8=${BLOOMERY_R8:-off}); BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} env "$cap" BLOOMERY_RESIDENCY=$res ${rows:+BLOOMERY_PREFILL_BULK=$rows} ${floor:+BLOOMERY_KV_FLOOR=$floor} bash tools/gpu-gate.sh gate_deepseek41_prefill --bulk${floor:+-${what:-grow}} || exit $?; done'

# The bulk clause of gate-gpu-ds41-bulk (its header; the same cases, the same band) over routed experts of mixed I-quants: the
# fixture variant istamix (tools/fixture-variants.tsv), whose layers differ in type, each of IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS and IQ2_S
# on a gate and up and on a down, one layer of three types, and the Engram projection Q5_K. Two arms: the residency off at 4,096 rows, and the room lent by the card's
# experts (`mid-p0-s1`) at 2,048, so a call runs two passes. The caps [derived from the variant's types]: eight of its nine layers take
# card experts, 1,536 under the budget its header records (half a layer's). A room lent at 2,048 rows, the tap's rows in it, is
# 1.77 GB, the 2 MiB pages of the upper halves of 1,261 experts' stacks: the second arm holds 1,360. At 4,096 rows it is 2.53 GB, which the
# first arm takes beside 320 experts (0.90 GB) out of the 4.32 GB the budget has for them. A lent room of 4,096 would want 1,802.
# The variant istaq1 is the same gate over Q1_0 and Q2_K stacks, on the same eight layers. The arms give each 40 and 185 experts, and
# layer 5 (Q2_K on all three stacks) needs some: no other layer's block starts where the gate's group fault wants it. Its experts are
# smaller (a mean of 2.70 MB against 2.81), so the second arm's room takes the upper halves of about 1,320 experts' stacks and the arm
# holds 1,480, 3.99 GB of the 4.14 GB the budget has for them [derived: the planner over a header of the row's types].
# On the variant istadense (ISTA's dense types: q_a and the latent projection Q8_0, q_b, wo_a and wo_b Q5_K, the compressor and the indexer BF16) one arm, the
# residency off at 4,096 rows beside gate-gpu-ds41-bulk's own cap: its attention case holds the batch-wide projections of those types, at one layer of each
# kind, to the default launches', and is red where a layer's types send it to the default launches (`two paths FAIL`).
# Fixture-only and of these three variants: another fixture is refused by name. Any card, gate lock.
[group('v41-load')]
gate-gpu-ds41-bulk-mixed:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-ds41-bulk-mixed && case "${BLOOMERY_FIXTURE_VARIANT:-}" in istamix) arms="off:4096:320 mid-p0-s1:2048:1360" ;; istaq1) arms="off:4096:320 mid-p0-s1:2048:1480" ;; istadense) arms=off:4096:400 ;; *) echo "gate-gpu-ds41-bulk-mixed: it runs on the fixture variants istamix, istaq1 and istadense, got \"${BLOOMERY_FIXTURE_VARIANT:-}\": set BLOOMERY_FIXTURE_VARIANT to one of them (exit 66)" >&2; exit 66 ;; esac && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_deepseek41_prefill && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && for a in $arms; do IFS=: read -r res rows n <<< "$a"; BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} env BLOOMERY_CARD_EXPERTS_CAP=$n BLOOMERY_RESIDENCY=$res BLOOMERY_PREFILL_BULK=$rows bash tools/gpu-gate.sh gate_deepseek41_prefill --bulk || exit $?; done'

# V4.1 텍스트 쪽 이미지 주입(`body::prefill_media`, `Session::prompt_media`)을 게이트 배치에서: 공식 비전 오라클 세트
# (deepseek41v, `grad-448`)의 aligner 행과 mmproj 구분자 행으로 스팬을 만들어 세 배치(프롬프트 한가운데, T_MAX 경계를
# 걸침, 프롬프트를 닫음)에 먹이고 조항 (i)–(vi)을 본다: 미디어 자리 임베딩=행 넓힌 값·텍스트 자리=스팬 없는 호출(비트),
# 라우터 id=카드 자체 점수의 호스트 select_n(bias_vl/bias, 커버리지 단언 포함), engram 층의 스트림 항등(−0 예외),
# 분할 불변(한 호출=스팬 앞 텍스트에서 끊은 두 호출, 상태 해시+24 디코드), 이미지로 끝나는 프롬프트 뒤 창의 dead와
# 스냅숏/바이트 재개, 세 거부의 이름. Clause (vii) holds the serve seat's media call (two different images of the set in
# one prompt, `grad-448` and the non-square `pad-600x451`; `vision_seat::span_rows_of` + `Encoded::prompt` over `ds41_media`'s
# splice and builder, no tower) to the body's: same argmax, bit-identical last hidden row, and the builder's spans equal the
# gate's own; its control: the same ids with no spans differ from the media call. The 3090's plan on either card
# (shared/gate_card.rs), gate lock.
[group('v41-load')]
gate-gpu-ds41-media *ARGS='':
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_ds41_media && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ds41_media {{ARGS}}'

# Text in, text out (3090, placement gate). One bloomery-chat load runs four --then runs, ordered
# seed 7 a (row 0, --seed 7), row 0 --greedy, row 7 --greedy, seed 7 b: the two seed-7 runs bracket the
# greedy ones, so a state carried from any run into a later one, or a sampler reused instead of one a
# run, turns "seed 7: ids identical" red. Prompt rows 0 and 7 (the texts of tools/ref/prompts.tsv): the
# row 0 --greedy run must tokenize to the profile's REF_TOKENS and stop at the end-of-generation id
# (stop=eog); on row 7 its ids
# must be the start of BLOOMERY_PREFILL=steps generate_ds41 --tokens <the ids that run tokenized> -n 16, and it must run
# to stop=length, so that leg compares every id; the streamed text must equal the vocabulary's one-shot
# decode (text_consistent=true). The generate arm feeds the prompt one step per id, the chat's own feed,
# and its `load` line must say prefill=steps: the batched call is held to its steps within the prefill
# gate's logits band, not bit for bit, so a batched arm is not the chat's ids. The chat's stderr splits
# one file a run at each `chat:` record (run k's the lines after run k-1's `chat:` line, through its
# own), every check on its run's file; exactly four `chat:` records, and exactly three `state back at run
# <i>: ok` lines (one a checked boundary). Then generate_ds41 on the ids the row 7 run tokenized, as its own
# process, the gate comparing the two binaries. Two loads. The chat
# names its runs' order first (`runs in order:`); that line, the state-back lines, a failed run's own lines and
# gpu-gate.sh's `waited N s` for a lock, which a batch runner takes off the item's time, are copied from its
# stderr into the recipe's output whatever its rc, and the rc kept. generate_ds41 runs at BLOOMERY_ROUTE_RESIDENT_BONUS=0: the chat
# binary does not act on the lever, so it runs the router's own picks, and its comparator is pinned to them.
# Logs in target/chat-gate/.
# PIN(2026-11-18): the real-file ik set retired; ik cannot read bq3km's engram schema; no fixture set carries this clause
[group('v41-load')]
gate-gpu-ds41-chat:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-ds41-chat && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin generate_ds41 --bin bloomery-chat && D=target/chat-gate && rm -rf $D && mkdir -p $D && T0=$(grep -P "^0\t" tools/ref/prompts.tsv | cut -f2) && T7=$(grep -P "^7\t" tools/ref/prompts.tsv | cut -f2) && test -n "$T0" && test -n "$T7" && R0=$(. tools/ref/ref-paths.sh && echo $REF_TOKENS) && test -n "$R0" && echo "[$R0]" | sed "s/,/, /g" > $D/p0-ref.ids && { bash tools/gpu-gate.sh bloomery-chat --place gate --seed 7 --prompt "$T0" -n 16 --then --greedy --prompt "$T0" -n 16 --then --greedy --prompt "$T7" -n 16 --then --seed 7 --prompt "$T0" -n 16 > $D/chat.out 2> $D/chat.err; rc=$?; sed -n "/^gpu-gate\.sh: waited /p; /^runs in order: /p; /^state back at /p; /^bloomery-chat: /p; /^GPU GATE /p" $D/chat.err; (exit $rc); } && awk -v d=$D "{ print > sprintf(\"%s/run%d.err\", d, n) } /^chat: /{ n++ }" $D/chat.err && sed -n "s/^prompt_ids //p" $D/run1.err > $D/p0-chat.ids && sed -n "s/^ids //p" $D/run1.err > $D/p0-chat.tok && sed -n "s/^prompt_ids //p" $D/run2.err > $D/p7-chat.ids && sed -n "s/^ids //p" $D/run2.err > $D/p7-chat.tok && I7=$(tr -d "[] " < $D/p7-chat.ids) && test -n "$I7" && BLOOMERY_PREFILL=steps BLOOMERY_ROUTE_RESIDENT_BONUS=0 bash tools/gpu-gate.sh generate_ds41 --place gate --tokens "$I7" -n 16 > $D/p7-gen.log && sed -n "s/^tokens //p" $D/p7-gen.log > $D/p7-gen.tok && sed -n "s/^ids //p" $D/run0.err > $D/seed7a.tok && sed -n "s/^ids //p" $D/run3.err > $D/seed7b.tok && echo "p0 ref ids     $(cat $D/p0-ref.ids)" && echo "p0 chat ids    $(cat $D/p0-chat.ids)" && echo "p0 chat greedy $(cat $D/p0-chat.tok)" && echo "p7 chat ids    $(cat $D/p7-chat.ids)" && echo "p7 chat greedy $(cat $D/p7-chat.tok)" && echo "p7 generate    $(cat $D/p7-gen.tok)" && echo "seed 7 a $(cat $D/seed7a.tok)" && echo "seed 7 b $(cat $D/seed7b.tok)" && echo "chat texts: $(cat $D/chat.out)" && cmp $D/p0-ref.ids $D/p0-chat.ids && echo "p0 prompt ids: identical to the profile REF_TOKENS" && test -s $D/p0-chat.tok && grep -q "^chat: .* stop=eog$" $D/run1.err && echo "p0: stopped at the end-of-generation id" && grep -qx "text_consistent=true" $D/run1.err && echo "p0 text: consistent with the decode" && test -s $D/p7-chat.tok && grep -q "^load .* prefill=steps " $D/p7-gen.log && echo "p7 generate: prefill=steps, the chat feed of one step per id" && case "$(tr -d "[] " < $D/p7-gen.tok)," in "$(tr -d "[] " < $D/p7-chat.tok),"*) echo "p7 greedy ids: a prefix of generate_ds41 (the whole of it unless stop=eog)" ;; *) false ;; esac && grep -qx "text_consistent=true" $D/run2.err && echo "p7 text: consistent with the decode" && grep -q "^chat: .* stop=length$" $D/run2.err && echo "p7: ran to -n, every id compared" && grep -qx "text_consistent=true" $D/run0.err && grep -qx "text_consistent=true" $D/run3.err && test -s $D/seed7a.tok && cmp $D/seed7a.tok $D/seed7b.tok && echo "seed 7: ids identical" && [ "$(grep -c "^chat: " $D/chat.err)" = 4 ] && echo "chat: four runs on one load" && [ "$(grep -c "^state back at run [0-9]*: ok$" $D/chat.err)" = 3 ] && echo "the state back: ok before runs 1, 2 and 3" && echo "gate-gpu-ds41-chat: PASS"'

# The HTTP server on the V4.1 engine (3090, placement gate). Prompt row 0 (the text of tools/ref/prompts.tsv, the ids
# the profile's REF_TOKENS): generate_ds41 --tokens <those ids> -n 16
# under its own gate-lock hold, then gate_ds41_serve under another: it starts bloomery-serve-ds41 --port 0 --place gate,
# and checks /completion's ids at temperature 0 against generate_ds41's (all 16, or a prefix ending in the
# end-of-generation id), a chat turn streamed and not streamed (same content, [DONE] last), /tokenize of the row's text
# against the row's ids, the same /completion again after those (reset leaves nothing behind), and /props' engine
# object (name and version, the file's header facts, each device's bytes = the plan's, the KV bytes); then kills the
# server it spawned and waits for it. Then the same server under BLOOMERY_DRAFT=dspark with the draft on the A6000
# (BLOOMERY_DSPARK_CARD=A6000, the profile's DSPARK_MODEL): gate_ds41_serve --plain holds its greedy ids to the plain
# server's and generate_ds41's, and checks /props' draft object and row, the draft counts in timings and /metrics, the
# sampled and ignore_eos requests served by plain steps with no draft counted, and prefix reuse under the draft
# (a continuation, a cut, a resume) against
# cache_prompt: false. Then the image clauses (gate_ds41_serve --mmproj: the server built with the vision feature, the
# same build gate-gpu-vision and gate-gpu-ds41-media's encoder file): /props vision on, the encoder's seat and bytes on
# its `vision` record (the off-plan card under the gate placement), the bar-chart scene's values read from a data URL, the
# same image's span kept through the prompt cache, the reserve path under --place bp (the plan's bytes carry the
# encoder's reserve), and the plain server's no-vision no-reserve /props. Then plan (b′) with the draft (--place bp: the
# A6000 plan (a), the 3090 the expert tier and the draft): generate_ds41 --place bp under the draft, then
# gate_ds41_serve --place bp holds the server's greedy ids to it (where they part, at a near tie by the logits
# band's rule: the reference's `--top2 16` rows against the server's steps rows)
# (both under BLOOMERY_RESIDENCY=off: the fixed placement, whose card and host rounding do not move with a flip's timing; every
# arm runs at BLOOMERY_ROUTE_RESIDENT_BONUS=0, the file's own routing) and
# checks /props (the A6000, the tier card with the plan's tier bytes and the draft's class, the host) and the draft counts
# in timings. The main arm (plain, and the context-ladder and props clauses) runs on the one card the box has; the
# mmproj arm is the real tier's (the projector file), and the draft and `--place bp` arms need two cards in view
# (BLOOMERY_CARD=both: gpu-gate.sh takes both cards' gate locks) and are named `deferred(two cards)` otherwise. Eight loads; logs and the raw stream in target/serve-gate/, the draft run's in target/serve-gate/draft/, the
# image runs' in target/serve-gate/{mmproj,mmproj-bp,no-mmproj}/ plus the unset-ctx bp --plan run
# (target/serve-gate/mmproj-ctx, before the load), the two-card run's in target/serve-gate/bp/. Weekly:
# `just weekly` runs it, and `just affected` names it when a file its
# triggers in tools/gate-paths.tsv match changes.
# The first generate_ds41 runs at --ctx 10240 (the server's card expert count, 1095) and feeds the prompt as the server does (--serve-feed):
# the third id of prompt 0 is a near tie on the 1017-bq3km file (margins 0.017 and 0.066, 2026-12-31), which the feed alone turns.
[group('solo')]
[group('v41-load')]
weekly-gpu-ds41-serve:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin generate_ds41 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41,vision,gemma-embedding2,hf --release --bin bloomery-serve-ds41 --bin gate_ds41_serve && D=target/serve-gate && rm -rf $D && mkdir -p $D && T=$(grep -P "^0\t" tools/ref/prompts.tsv | cut -f2) && I=$(. tools/ref/ref-paths.sh && echo $REF_TOKENS) && test -n "$T" && test -n "$I" && G=any && if [ "${BLOOMERY_BOX_CARD:-}" = both ]; then G=both; fi && BLOOMERY_ROUTE_RESIDENT_BONUS=0 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-$G} bash tools/gpu-gate.sh generate_ds41 --place gate --tokens "$I" -n 16 --ctx 10240 --serve-feed > $D/gen.log && BLOOMERY_ROUTE_RESIDENT_BONUS=0 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-$G} bash tools/gpu-gate.sh gate_ds41_serve --gen $D/gen.log --prompt "$T" --ids "$I" --dir $D && if [ "${BLOOMERY_TIER:-real}" = fixture ]; then echo "deferred(real tier) weekly-gpu-ds41-serve mmproj, draft and bp arms: the projector, the DSpark draft file and the two-card census belong to the real tier"; else BLOOMERY_ROUTE_RESIDENT_BONUS=0 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-$G} bash tools/gpu-gate.sh gate_ds41_serve --mmproj --gen $D/gen.log --prompt "$T" --ids "$I" --dir $D && if [ "${BLOOMERY_BOX_CARD:-}" = both ]; then __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && BLOOMERY_ROUTE_RESIDENT_BONUS=0 BLOOMERY_DRAFT=dspark BLOOMERY_DSPARK_CARD=A6000 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-$G} bash tools/gpu-gate.sh gate_ds41_serve --gen $D/gen.log --prompt "$T" --ids "$I" --dir $D/draft --plain $D && mkdir -p $D/bp && BLOOMERY_RESIDENCY=off BLOOMERY_ROUTE_RESIDENT_BONUS=0 BLOOMERY_DRAFT=dspark BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-$G} bash tools/gpu-gate.sh generate_ds41 --place bp --tokens "$I" -n 16 --top2 16 > $D/bp/gen.log && BLOOMERY_RESIDENCY=off BLOOMERY_ROUTE_RESIDENT_BONUS=0 BLOOMERY_DRAFT=dspark BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-$G} bash tools/gpu-gate.sh gate_ds41_serve --place bp --gen $D/bp/gen.log --prompt "$T" --ids "$I" --dir $D/bp; else echo "deferred(two cards) weekly-gpu-ds41-serve draft and bp arms: the box card pick is not both (BLOOMERY_CARD=both with two cards in view runs them; one card in view cannot)"; fi; fi'

# nvtier R2의 게이트: 페이지드 계획(방 27 GiB — 분할 다이얼이 아레나를 준다)의 NVMe 전문가 티어 램 아레나를
# 상주 전 계획과 같은 파일에서 적재해, 설계 §7의 조항들을 본다 — 비트 동일성(512 프롬프트 + 96 탐욕 스텝),
# 아레나의 계수(미스·채움·축출 > 0, 상주 바이트 ≤ 예산, 버퍼드 읽기 0), --audit의 슬롯 대 pread memcmp,
# 이름 붙은 거부(바닥, 직독 탐침, 한 슬롯 못 되는 예산), 그리고 레지던시 조항(풀 0의 mid, unresident·faulting 0).
# sittings 조항은 split 아래 페이지드 계획을 두 번 적재해(두 번째는 호스트 메모리 복사 부하 옆) 레인 탐침이 달라도
# 픽·토큰·로짓이 비트 동일한지 본다.
# 아레나가 모델 매핑을 결코 advise하지 않음을 조항이 지킨다(gate_nvtier.rs의 advice_disjoint). 2026-10-08에
# 페이지드 티어의 두 이름 붙은 거부(HOST_LOCK 병행, r8 상주 사본)를 뺐다 — 커버리지 변경, 게이트 머리말에 근거.
# 계획은 gate_card의 3090 바이트로 서므로 어느 카드든 같은 핀이 선다 — 카드를 고정할 사실이 없어 any.
# Real-only (no fixture conversion): under the fixture tier box.sh exports the qwen4exp fixture's BLOOMERY_CARD_BUDGET, and
# gate_nvtier refuses it as a lever it does not act on. A chain member (v41-load, not solo): the all-RAM arm's plan takes the
# workstation's plan room (PLAN_ROOM), the paged arms and the grant children set their rooms, so a neighbour's load moves no plan.
[group('v41-load')]
gate-gpu-nvtier:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-nvtier && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_nvtier && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_nvtier'

# Qwen3.8's adaptive expert residency on one card (BLOOMERY_RESIDENCY set in the gate at mid-p<P>-s1, P from the plan's
# card experts): the churn pool's host refusal at load, a verify keeping its counted rows only, the same history twice
# with flips landed, every admitted slot byte for byte a static load's, the passes' kinds and kept rows (the prompt one
# pass keeping 0, each step 1, a verify its accepted rows), and a reset back to the seed. Plan (a) on the card in view
# (the gate plans `a` from the census, under the largest budget whose plan leaves every card layer the residency's experts
# and the host the churn pool: a unified card's pool holds both). Loads the whole host set under the big-load lock: a chain
# member (v41-load, not solo) on any card (no fact pins it), its plan room the workstation's own (PLAN_ROOM, which a unified
# pool caps), so a neighbour's load moves no plan. Real-only: no fixture tier yet (the router double, R4); it opens the
# real file whatever the tier names.
[group('v41-load')]
gate-gpu-qwen38-residency:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-qwen38-residency && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen38_residency && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen38_residency'

# Qwen3.8 plan (b′) on both cards (--place bp): the stage on the stage card, the expert tier on the tier card (the real
# tier plans the A6000's and the 3090's bytes on the two cards in view, the fixture tier the cards as they report), its
# decode walks (a step and the 2-, 3- and 4-row verifies) and its ubatch prompt walk serving the tier. The reference is
# the same plan with every tier set joined to the stage card's (one card, no tier code), the plans made under a card
# budget so the stage card holds both sets. --union: 32 prose ids step by step, greedy steps, six verifies, greedy steps, then a 600-id
# prompt call and 8 greedy steps, every token and logits row bit for bit the reference's; the stage graphs' nodes the
# reference's less one a tier layer, the tier's graphs eight a tier layer and the fault copy; preconditions: every tier
# layer sent a routed slot, the prompt's tier services one a tier layer. --residency: the tier load under mid-p<P>-s1,
# the history twice the same with flips landed, its ids the residency-off run's or parted at a near tie, the streamed
# 600-id prompt call by the same rule, the tier's set the live map's tier rows, no tier expert's bytes in the host set.
# --prompt4k: plan (b′) and its union at 4,352 positions, a 4,096-id prompt call (the full ubatch window) and 8 greedy
# steps bit for bit. --lost: the tier's stream held behind a host flag, the step named as a lost card, CardLost, the
# next step refused. Up to five loads, one after the other. Both cards (BLOOMERY_CARD=both: both gate locks), alone in a
# batch.
# solo, reason r2 (both cards, both gate locks; no host-memory pin): stays solo in the fixture tier, which runs it in lane X in seconds.
[group('solo')]
[group('v41-load')]
gate-gpu-qwen38-twocard *ARGS='--union --residency --prompt4k --slots':
    BLOOMERY_MODEL=qwen4exp BLOOMERY_CARD=both ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen38_twocard --bin generate_qwen3moe && bash tools/gpu-gate.sh gate_qwen38_twocard {{ARGS}}'

# Qwen3-30B and Qwen3.6 on plan (b′) (gate_qwen3moe_twocard's doc): the stage on the A6000 and one expert tier on the
# 3090 against the same plan with every tier segment joined onto the stage card. The real tier's card budget is the
# gate's, and it is what puts experts on the tier. Step tokens and logits rows, bit for bit the joined reference. The
# Qwen3-30B arm is real-file only: the fixture tier checks that file's header and runs the Qwen3.6 arm. Both cards
# (BLOOMERY_CARD=both: both gate locks), two loads of one file then two of the other, under the big-load lock the V4.1
# loads take. The bound is the solar2 two-card recipe's, copied with that recipe's shape. Both
# profiles' model paths are resolved inside the box command: the qwen35moe one through the box's
# own profile, the qwen3moe one with the box's profile exports unset so it reads its own profile.
[group('solo')]
[group('v41-load')]
gate-gpu-qwen3moe-twocard:
    BLOOMERY_MODEL=qwen35moe BLOOMERY_CARD=both ./tools/box.sh "q3=\$(env -u BLOOMERY_REF_MODEL -u BLOOMERY_REF_MODEL_PROFILE BLOOMERY_MODEL=qwen3moe bash -c '. tools/ref/ref-paths.sh && printf %s \"\$MODEL\"') && q35=\$(. tools/ref/ref-paths.sh && printf %s \"\$MODEL\") && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch \{{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_qwen3moe_twocard && BLOOMERY_GATE_BOUND=1200 bash tools/gpu-gate.sh gate_qwen3moe_twocard \"\$q3\" \"\$q35\""

# Qwen3.8's plan (b′) with its expert tier on a tier node (docs/contrib/dgx-spark.md 9.5 items 5 and 6): node 0, a child
# of the gate with BLOOMERY_TIER_NODES set, and node 1, tier_server, over loopback on this machine's card, the tier's page
# one /dev/shm file both map. Node 1's census read over the channel (node_cards, the load's own reader) is the plan's tier
# card. The clauses cover that census; refused opens for swapped experts and six invalid bounds; a refused open of
# a copy whose tier row holds other bytes; a refused symlink bind with its target unchanged after disconnect; the
# history (32 prose ids step by step, greedy steps, six verifies, greedy steps) bit for bit against the same plan in
# one process, the stage graph nodes equal and the tier graphs eight a tier layer plus the fault copy; stopped node 1;
# and node 0 killed or stopped. The history also kills node 1: node 0's next step names the lost node, CardLost, and
# refuses the next step and a reset. Stopped node 1, continued after node 0 fails, ends naming the loss. Node 0 killed
# or stopped mid-step: node 1 releases its own counters and go words, drains and exits naming the loss; stopped node 0,
# continued, fails its held step naming the release and the lost card. Each budget at most 16 GiB, sized for both
# processes on one card: on the box the A6000 by box.sh's pick (`BLOOMERY_CARD=a6000`), as two 16 GiB budgets pass the
# 3090's 24 GB. The binary's cleanup unit tests run through tools/gate.sh before the card gate. The gate runs --seat first: the Qwen3.8 seat
# (bloomery-serve-qwen38 --place bp --plan) with its tier on a node of another host, a stand-in listener on this machine's own
# address that sends the census of a card no process here sees: the seat plans and ends zero without holding that card.
[group('v41-load')]
gate-gpu-qwen38-nodes *ARGS='':
    BLOOMERY_MODEL=qwen4exp BLOOMERY_CARD=a6000 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features gpu --bin gate_qwen38_nodes && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features gpu --bin gate_qwen38_nodes -- --ignored hw_census_clause_requires_the_remote_census && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41,flint,mistrallarge4 --release --bin gate_qwen38_nodes --bin tier_server && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41,gemma-embedding2,hf --release --bin bloomery-serve-qwen38 && bash tools/gpu-gate.sh gate_qwen38_nodes --seat && bash tools/gpu-gate.sh gate_qwen38_nodes {{ARGS}}'

# A refused replay on a separate tier node resets to its fresh history. Requires BLOOMERY_TIER_NODES
# and BLOOMERY_TIER_LINK=rdma, with tier_server already serving the same model on that node. Without
# BLOOMERY_TIER_NODES a batch defers it by name (needs-env); a run by hand exits 67 before a build.
# Set it through BLOOMERY_BOX_ENV='BLOOMERY_TIER_NODES=192.0.2.10:9000'.
[group('v41-load')]
gate-gpu-qwen38-nodes-remote:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh 'bash tools/ref/needs-env.sh gate-gpu-qwen38-nodes-remote BLOOMERY_TIER_NODES && export BLOOMERY_GATE_V41_LOAD=1 && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features gpu --bin gate_qwen38_nodes -- --ignored hw_a_refused_remote_replay_resets_to_its_fresh_history --nocapture'

# The HTTP server on the Qwen3.8 engine (placement gate: the 3090's bytes on the card in view). The prompt is the profile's five-id text
# ("The capital of France is") and its ids the profile's REF_TOKENS — ik's llama-tokenize on this model's
# vocabulary, never our own tokenizer (the derivation command is the profile comment's) — and five is at most the
# eight the gate needs: below Prompt38::GEMM_FROM both engines feed the prompt by bit-for-bit passes, so the
# server's greedy ids are generate_qwen3moe's; at nine or more the server runs the last id as the ubatch walk's last
# row as the CLI does, a delta chunk it completes left to the next step to fold. generate_qwen3moe --tokens <those ids> -n 16 under its own gate-lock hold,
# then gate_qwen38_serve as three processes under another, the arms one after another, each run whatever the one
# before it answered (the recipe exits with the first red arm's code after all three). --arm plain first: it starts
# bloomery-serve-qwen38 --port 0 --place gate with BLOOMERY_DRAFT=off BLOOMERY_RESIDENCY=off, and checks /props'
# engine object against its own plan of the file (architecture qwen4exp, each device's bytes = the plan's, the KV
# bytes), /completion's ids at temperature 0 against generate_qwen3moe's (all 16, or a prefix ending in the
# end-of-generation id), the same /completion once more after a chat turn, the served context in /props, and the
# plain cache clause; then its own servers one at a time: the ctx clause's flagless, refused and one-slot servers
# (they stop before the load), the slots pair (the gate's own --parallel 2 shape, which also holds the drafted
# off-slot and late-request clauses, and the seat under its own defaults but BLOOMERY_DRAFT=mtp, which also holds
# the residency and width-chooser wiring and the reset route) and the sampled rounds one. --arm drafted second: the main server
# under BLOOMERY_DRAFT=mtp BLOOMERY_RESIDENCY=off (the fixed window), /props' draft object against the gate's
# drafted plan, the greedy pass's ids and its draft counts, the continued requests (each keeps the held prefix,
# one `mtp prompt` record a prompt call past it, the plain ids), the sampled ones (a sampled /completion drafts;
# the same at top_k 1 gives this server's greedy ids) and the cache clause's drafted half. The gate's header names
# the clauses other tests hold. Logs and the raw stream in target/q38-serve-gate/{plain,drafted}/ (the gen log at
# its root).
# The build takes the deepseek41 feature, not the qwen family's plain gpu:
# the server surface it links (gpu-gates' bind, serve_client; the serve and sampler crates) sits behind
# that feature today — `just affected` and the recipes.py pins scope it so.
# Every server and generate call runs under BLOOMERY_PASS_WEIGHTS=file, unless BLOOMERY_BOX_ENV names another word: the gate compares
# answers over prompts cut into calls at other places, and a call of fewer than 128 rows reads the file's values under every word. The
# seat under its own defaults alone runs with the word unset (slots_default_pass_weights_are_the_unset_word).
# Stays solo, reason: the host set loads under the big-load lock, and the seat's unset residency pick reads MemAvailable against the churn pool, so a neighbour's load moves it.
# Never solo-real: the generate call and the two main servers pass `--place gate` (the 3090's bytes on the smallest card with the room for them: the 3090 on the box), the unset-place servers plan on the one card in view, and the gate plans on the card each server resolves (no shared/gate_card.rs); its gpu-gate.sh calls name no card (the 3090's lock on the box), and solo-real balances on `any`.
# The three arms leave BLOOMERY_QWEN38_NARROW unset, so every load takes the arm its users get: f32 on this file. The fourth run, `drafted-bf16`, is the drafted arm with the lever on `bf16` against a generate_qwen3moe log of the same arm (a load on each arm rounds otherwise). The plain arm's `dense_rule` clause reads the rule itself from the servers, on this file and on the headers of the trunk it answers bf16 for.
[group('solo')]
[group('v41-load')]
gate-gpu-qwen38-serve:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 BLOOMERY_PASS_WEIGHTS=${BLOOMERY_PASS_WEIGHTS:-file} && unset BLOOMERY_QWEN38_NARROW && . tools/ref/ref-paths.sh && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41,gemma-embedding2,hf --release --bin bloomery-serve-qwen38 --bin gate_qwen38_serve && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate_qwen3moe && D=target/q38-serve-gate && rm -rf $D && mkdir -p $D && T="The capital of France is" && I=$REF_TOKENS && echo "prompt: $T" && echo "ids: $I" && bash tools/gpu-gate.sh generate_qwen3moe --place gate --tokens "$I" -n 16 > $D/gen.log && BLOOMERY_QWEN38_NARROW=bf16 bash tools/gpu-gate.sh generate_qwen3moe --place gate --tokens "$I" -n 16 > $D/gen-bf16.log && { bash tools/gpu-gate.sh gate_qwen38_serve --arm plain --gen $D/gen.log --prompt "$T" --ids "$I" --dir $D/plain; p=$?; bash tools/gpu-gate.sh gate_qwen38_serve --arm drafted --gen $D/gen.log --prompt "$T" --ids "$I" --dir $D/drafted; d=$?; bash tools/gpu-gate.sh gate_qwen38_serve --arm lookup --gen $D/gen.log --prompt "$T" --ids "$I" --dir $D/lookup; l=$?; BLOOMERY_QWEN38_NARROW=bf16 bash tools/gpu-gate.sh gate_qwen38_serve --arm drafted --gen $D/gen-bf16.log --prompt "$T" --ids "$I" --dir $D/drafted-bf16; b=$?; echo "gate_qwen38_serve arms: plain rc=$p drafted rc=$d lookup rc=$l drafted-bf16 rc=$b"; (exit $p) && (exit $d) && (exit $l) && (exit $b); }'

# The qwen3 seat of bloomery-serve (--model qwen3 -m <file>) against generate_qwen3moe, on one file a
# family: the qwen3moe profile's own (the MODEL box.sh exports under BLOOMERY_MODEL=qwen3moe), the
# qwen35moe profile's and the qwen38d profile's, each the tier's — tools/ref/ref-paths.sh resolves each
# under its own profile in a subshell (box.sh's qwen3moe exports unset first, so every family resolves
# its own), the real files in the real tier and the families' fixtures in the fixture tier. The dense
# qwen38d seat runs in the real tier only: its fixture is a checkpoint folder, and every server this
# gate starts takes the GGUF the gate reads, which a cut has only as a prepare twin with no fixture key
# (the fixture fence refuses it): per file, one server, then one CLI, one process at a time under
# one gate-lock hold. The server's /completion of a chat turn rendered by its own template (past the
# eight ids a pass takes) gives generate_qwen3moe --tokens <those ids> -n 64 --last-step's ids, and its
# /v1/chat/completions of the same turn is those ids (gate_qwen3_serve's header has the clauses). Logs
# in target/qwen3-serve-gate/<n>/. The build takes glm5next: bloomery-serve links every seat's device
# bundle. The fixture tier defers the two clauses whose premise is a real file's size (a 12 GB card it
# does not fit) and searches the placed arms' split budget (the gate's placed_budget); --images is
# gate-gpu-qwen3-serve-images, the real tier's own recipe (the vision oracle sets have no fixture).
# The card budget the fixture tier exports is unset: every arm plans under the budget it names itself.
[group('pool')]
gate-gpu-qwen3-serve:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,vision,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_qwen3_serve && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate_qwen3moe && D=target/qwen3-serve-gate && rm -rf $D && mkdir -p $D && Q36=$( (unset BLOOMERY_REF_MODEL BLOOMERY_REF_MODEL_PROFILE; BLOOMERY_MODEL=qwen35moe . ./tools/ref/ref-paths.sh && printf %s "$MODEL") ) && test -n "$Q36" && DENSE=; if [ "${BLOOMERY_TIER:-real}" = real ]; then Q38D=$(sed -n "s/^MODEL=\${BLOOMERY_REF_MODEL:-\(.*\)}$/\1/p" tools/ref/models/qwen38d.sh) && test -n "$Q38D" && DENSE="--model $Q38D"; fi && unset BLOOMERY_CARD_BUDGET && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen3_serve --model "$BLOOMERY_REF_MODEL" --model "$Q36" $DENSE --dir $D'

# The qwen3 serve gate's image clauses alone (gate_qwen3_serve --only-images, the gate's header): the
# qwen35moe file's encoder under --mmproj against the oracle sets of refset::arch::qwen35moe::vis —
# llama.cpp mainline's mtmd on the same model file and the family's bf16 projector, which have no
# fixture — and the qwen3moe file's --mmproj refusal. Real-only: the same three real files the serve
# gate's real tier takes, read from the profiles by the same subshell; the fixture tier defers the
# recipe by name and the vision coverage stays this recipe's one run.
[group('pool')]
gate-gpu-qwen3-serve-images:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-qwen3-serve-images && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,vision,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_qwen3_serve && D=target/qwen3-serve-images-gate && rm -rf $D && mkdir -p $D && Q36=$( (unset BLOOMERY_REF_MODEL BLOOMERY_REF_MODEL_PROFILE; BLOOMERY_MODEL=qwen35moe . ./tools/ref/ref-paths.sh && printf %s "$MODEL") ) && test -n "$Q36" && Q38D=$( (unset BLOOMERY_REF_MODEL BLOOMERY_REF_MODEL_PROFILE; BLOOMERY_MODEL=qwen38d . ./tools/ref/ref-paths.sh && printf %s "$MODEL") ) && test -n "$Q38D" && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen3_serve --model "$BLOOMERY_REF_MODEL" --model "$Q36" --model "$Q38D" --dir $D --only-images'

# bloomery-serve-qwen38 on the box, for a person to attach a client to (toktape records from it): the A6000 by
# default (SERVE_PLACE=gate for the 3090), in local mode the cards in view, the port 8080 unless SERVE_PORT, a
# four-hour gate bound unless BLOOMERY_GATE_BOUND, further ARGS pass through (--alias, --ctx-size,
# --chat-template-file, and the Qwen3.8 levers through the environment). gpu-gate.sh takes the card's gate lock, so no other gate lands on the card it serves
# from, and bounds the run; the address is on the server's stderr.
serve-qwen38 *ARGS:
    BLOOMERY_MODEL=qwen4exp BLOOMERY_CARD={{serve_card}} ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41,gemma-embedding2,hf --release --bin bloomery-serve-qwen38 && BLOOMERY_GATE_BOUND=${BLOOMERY_GATE_BOUND:-14400} bash tools/gpu-gate.sh bloomery-serve-qwen38 --port ${SERVE_PORT:-8080} --place {{serve_place}} {{ARGS}}'

# The same CLI's per-step ms (lead-only): placement (a) on the A6000 under the machine-wide lease, witness blocks
# around it (tools/ref/time-gate.sh). Example: `just time-gpu-ds41 --depth 6 -n 96`.
time-gpu-ds41 *ARGS:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh '{{precheck}} && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin generate_ds41 && bash tools/ref/time-gate.sh generate_ds41 {{ARGS}} --time'

# ik's V4.1 decode on the first 512 ids of corpus-<CORPUS>.ids, plain or with the DSpark draft, under the lease on
# the A6000 (lead-only): the ik twin of `just time-gpu-ds41 --tokens <those ids> -n N`. tools/ref/ik-draft.sh's header
# has the prompt round-trip checks, ik's command line and the summary line. Example: `just time-ik-draft prose 96 dspark`.
time-ik-draft CORPUS N ARM="dspark":
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh '{{precheck}} && cargo build --release -p bloomery-tokenizer --bin bloomery-tokenize && bash tools/ref/ik-draft.sh {{CORPUS}} {{N}} {{ARM}}'

# mainline llama.cpp(V4.1 포트, 프로필의 LCPP)로 같은 corpus-<CORPUS>.ids 첫 512 id 프롬프트를 A6000에서 임대 안에 디코드한다(리드 전용):
# `just time-gpu-ds41 --tokens <그 id> -n N`의 mainline 쌍둥이, llama-completion에 LCPP_CLI_FLAGS. 프롬프트 왕복 검사 둘과 요약 줄은
# tools/ref/ik-draft.sh의 lcpp 팔 그대로다. 예: `just time-lcpp-prompt prose 96`.
time-lcpp-prompt CORPUS N:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh '{{precheck}} && cargo build --release -p bloomery-tokenizer --bin bloomery-tokenize && bash tools/ref/ik-draft.sh {{CORPUS}} {{N}} lcpp'

# V4.1 decode by depth, three engines in one lease on the A6000 (lead-only): our arms `<D>` (generate_ds41 --depth D,
# placement (a)), ik's `ik:<D>` (llama-bench -gp D,96 at the profile's IK_GPU_FLAGS) and mainline's `lcpp:<D>`
# (llama-bench -d D at LCPP_GPU_FLAGS; `lcpp<K>:<D>` sweeps --n-cpu-moe K), alternated, rounds rotated, with per-depth
# ours/reference ratios. tools/ref/depth-ds41.sh's header has the arms, the placement difference and the environment levers.
# BLOOMERY_BOX_ENV='BLOOMERY_AB_ORDER=blocks' runs the arms in engine blocks instead (ours, each corpus, each bin:,
# lcpp, ik), each block's rounds together with its arms rotated inside it, and one discarded DISCARD r0 process first
# (a reference block's arm with the most token draws at its largest --n-cpu-moe, so its engram rows are warm; ours'
# longest prompt); the preheat is then off unless BLOOMERY_PREHEAT=1. The recipe passes BLOOMERY_AB_ROUNDS alone from
# the Mac's environment: every other runner variable goes through BLOOMERY_BOX_ENV.
# Prefill: every `<D>` row also carries pp_tok/s from generate_ds41's `time prompt` row (the D fed steps), and
# `ikpp:<P>`/`lcpppp:<P>` run llama-bench -p P -n 0 at the same flags (`ikpp<U>`/`lcpppp<U>`: -ub U), with a per-P table.
# `prose:<P>[@NAME=VALUE,...]` is ours on the first P ids of corpus-prose.ids (--tokens), in prose-only tables;
# `code:<P>` the same on corpus-code.ids. BLOOMERY_GEN_PLACE=a|gate picks our arms' --place (gate: the 3090 as
# BLOOMERY_TIMING_GPU); under the default order each reference arm's host set is preheated first (BLOOMERY_PREHEAT=0:
# off), rows carry majflt with the measured window's count (lcpp arms through llama-bench --progress) and [cold], and a
# failed arm is a FAIL row the runner goes past (rc 1 at the end). An ours arm under --place a or bp with no
# BLOOMERY_RESIDENCY runs the residency and prompt streaming (the lever's placement default; `@BLOOMERY_RESIDENCY=off`
# is the fixed placement's arm), and the runner holds each arm to what its binary's `residency host` record says.
# With no ours arm generate_ds41 is not built, nor under BLOOMERY_BOX_ENV=BLOOMERY_DRY=1 (the command lines, no lease);
# no arms means the runner's default (6 ik:6), which builds.
depth-gpu-ds41 *ARMS:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh "${BLOOMERY_AB_ROUNDS:+export BLOOMERY_AB_ROUNDS=$BLOOMERY_AB_ROUNDS && }"'{{precheck}} && { ours=; [ -n "{{ARMS}}" ] || ours=1; for a in {{ARMS}}; do case $a in prose:* | code:*) ours=1 ;; *:*) ;; *) ours=1 ;; esac; done; if [ -n "$ours" ] && [ -z "${BLOOMERY_DRY:-}" ]; then cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin generate_ds41; fi; } && bash tools/ref/depth-ds41.sh {{ARMS}}'

# Qwen3-30B-A3B 전 카드 디코드를 깊이별로(A6000, 한 임대, 리드 전용): 우리 `<D>`(프롬프트를 실제 D스텝으로 먹임), ik `ik:<D>`(-gp D,96, 프로필
# 플래그)·`ikdef:<D>`(llama-bench 기본값), mainline `lcpp:<D>`(-d D)를 바퀴마다 순서를 돌려 번갈아 재고, 깊이마다 ours/각 참조 비율을 찍는다.
# 팔·플래그 근거·뺀 플래그는 tools/ref/depth-qwen3moe.sh 머리에. 우리 팔이 없으면 generate_qwen3moe를 빌드하지 않는다; 인자 없으면 6 ik:6 lcpp:6.
# mistral.rs arms: `mrs:<D>` (mistralrs bench --depth D, PagedAttention pool at the cache height) and `mrspa0:<D>` (--paged-attn off).
# Prefill: every `<D>` row also carries pp_tok/s from generate_qwen3moe's `time prompt` row, and `ikpp:<P>`/`lcpppp:<P>`
# (llama-bench -p P -n 0; `ikpp<U>`/`lcpppp<U>`: -ub U) and `mrspp:<P>` (mistralrs bench --prompt-len P) with a per-P table.
# `prose:<P>[@NAME=VALUE,...]`는 우리 팔이다. 이 프로필의 $BLOOMERY_DATA/qwen3moe/corpus-prose.ids에서 앞 P개 id를
# --tokens로 넣는다(행 라벨 ours@prose). prose 팔은 같은 P의 prose 팔하고만, 자기 표에서 비교한다.
# Under BLOOMERY_BOX_ENV=BLOOMERY_DRY=1 the runner prints the command lines and exits before the lease, and nothing is built.
depth-gpu-qwen3moe *ARMS:
    BLOOMERY_MODEL="${BLOOMERY_MODEL:-qwen3moe}" ./tools/box.sh "${BLOOMERY_AB_ROUNDS:+export BLOOMERY_AB_ROUNDS=$BLOOMERY_AB_ROUNDS && }"'{{precheck}} && { ours=; [ -n "{{ARMS}}" ] || ours=1; for a in {{ARMS}}; do case $a in prose:*) ours=1 ;; *:*) ;; *) ours=1 ;; esac; done; if [ -n "$ours" ] && [ -z "${BLOOMERY_DRY:-}" ]; then cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate_qwen3moe; fi; } && bash tools/ref/depth-qwen3moe.sh {{ARMS}}'

# Qwen3.6-35B-A3B(qwen35moe) 같은 표: depth-gpu-qwen3moe의 러너·팔·표를 qwen35moe 프로필로 돈다. 우리 팔은 같은
# generate_qwen3moe가 파일 헤더에서 아키텍처를 읽어 Body35로 연다.
# Its prompt runs as its `--prefill` default (auto: ubatches for nine ids or more, `kind=` in the row names the path).
# `<D>@prefill=<auto|pass|gemm>` (and `prose:<P>@prefill=…`) runs one arm's prompt at that `--prefill` in a load of its own:
# `512 512@prefill=pass` is the same-binary A/B of the ubatch prompt against its eight-position passes (header: Prefill path).
# `prose:<P>`는 depth-gpu-qwen3moe의 prose 팔과 같다. 이 프로필의
# $BLOOMERY_DATA/qwen35moe/corpus-prose.ids 앞 P개 id를 --tokens로 넣고(행 라벨 ours@prose), prose 표에서만 비교한다.
# 참조 트리와 플래그는 tools/ref/models/qwen35moe.sh. BLOOMERY_DRY=1이면 명령줄만, 빌드 없음.
depth-gpu-qwen35moe *ARMS:
    BLOOMERY_MODEL=qwen35moe ./tools/box.sh "${BLOOMERY_AB_ROUNDS:+export BLOOMERY_AB_ROUNDS=$BLOOMERY_AB_ROUNDS && }"'{{precheck}} && { ours=; [ -n "{{ARMS}}" ] || ours=1; for a in {{ARMS}}; do case $a in prose:*) ours=1 ;; *:*) ;; *) ours=1 ;; esac; done; if [ -n "$ours" ] && [ -z "${BLOOMERY_DRY:-}" ]; then cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate_qwen3moe; fi; } && bash tools/ref/depth-qwen3moe.sh {{ARMS}}'

# Qwen3.8-Flash-Next (qwen4exp), the same table: depth-gpu-qwen3moe's runner, arms and tables under the qwen4exp
# profile. Our arm is generate_qwen3moe opening Body38 on the A6000, each layer's routed expert prefix on the card as
# its budget holds (BLOOMERY_QWEN38_EXPERTS unset is `card`; `@BLOOMERY_QWEN38_EXPERTS=host` puts every routed expert
# on the host tier), its prompt as its `--prefill` default runs it (`kind=` in the row); the reference is mainline
# llama.cpp, hand-set -ncmoe and fit (models/qwen4exp.sh).
# `prose:<P>[@NAME=VALUE,...]` is ours on the first P ids of $BLOOMERY_DATA/qwen4exp/corpus-prose.ids (--tokens), row
# label ours@prose, compared only with prose arms of the same P in prose's own tables — the lcg prompt's pseudo-random
# ids route heavily skewed, so a lever tuned on it can mean nothing on real text. Each arm pages the ~111 GB host set
# in when it is cold. BLOOMERY_DRY=1 prints the command lines only, nothing built.
depth-gpu-qwen4exp *ARMS:
    BLOOMERY_MODEL=qwen4exp ./tools/box.sh "${BLOOMERY_AB_ROUNDS:+export BLOOMERY_AB_ROUNDS=$BLOOMERY_AB_ROUNDS && }"'{{precheck}} && { ours=; [ -n "{{ARMS}}" ] || ours=1; for a in {{ARMS}}; do case $a in prose:*) ours=1 ;; *:*) ;; *) ours=1 ;; esac; done; if [ -n "$ours" ] && [ -z "${BLOOMERY_DRY:-}" ]; then cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate_qwen3moe; fi; } && bash tools/ref/depth-qwen3moe.sh {{ARMS}}'

# Nemotron 3 Nano 4B (nemotron_h), the same table: depth-gpu-qwen3moe's runner and tables under the nemotron_h
# profile (tools/ref/models/nemotron_h.sh). Our arm is the same generate_qwen3moe, which reads the architecture from
# the file's header and runs the whole model on one card, its prompt by the body's prompt call (`kind=gemm`, passes of
# up to 512 ids) or, under `<D>@prefill=pass`, as steps (`kind=step`): `512 512@prefill=pass` is the same-binary A/B of
# the two. `--seed-depth` is refused, so a depth D arm feeds D ids. The references are mainline llama.cpp's arms (lcpp:,
# lcpppp:); ik and mistral.rs arms are refused by name. BLOOMERY_DRY=1 prints the command lines and builds nothing. A
# BLOOMERY_MODEL other than nemotron_h is refused by name (exit 64), not overridden: the Bolt profile runs through
# depth-gpu-qwen3moe.
depth-gpu-nemotron *ARMS:
    case "${BLOOMERY_MODEL:-nemotron_h}" in nemotron_h) ;; *) echo "depth-gpu-nemotron: BLOOMERY_MODEL=$BLOOMERY_MODEL: this recipe times the nemotron_h profile; another profile runs through depth-gpu-qwen3moe (BLOOMERY_MODEL=$BLOOMERY_MODEL just depth-gpu-qwen3moe ...)" >&2; exit 64 ;; esac && BLOOMERY_MODEL=nemotron_h just depth-gpu-qwen3moe {{ARMS}}

# GLM-5.3-Flash 디코드를 깊이별로, 프리필을 길이별로(A6000, 한 임대, 리드 전용):
# ours `<D>` (the first D prose ids, run as the binary's `--prefill` default, batches; `kind=` in the row names the feed),
# llama.cpp PR 두 가지 `lcpp27752:<D>`·`lcpp27754:<D>`(-d D)와 `…pp[<U>]:<P>`,
# llama-server 한 요청으로 재는 `…srv:<D>`·`…mtp:<D>`(MTP 초안, 서버가 찍는 draft acceptance 줄을 행에 그대로 싣는다),
# exllamav3 `exl3:<D>`·`exl3pp:<P>`(perf.py, EXL3 4.05 bpw — 다른 양자화라 비율 표에 넣지 않는다). GGUF 팔은 바퀴마다 순서를
# 돌리고 exllamav3 팔은 그 뒤 한 덩어리로 돈다. 팔·플래그 근거는 tools/ref/depth-glm5next.sh와 models/glm5next.sh 머리에.
# 우리 팔이 없거나 BLOOMERY_BOX_ENV=BLOOMERY_DRY=1이면 generate_glm5next를 빌드하지 않는다; 인자 없으면 512 lcpp27754:512.
depth-gpu-glm5next *ARMS:
    BLOOMERY_MODEL=glm5next ./tools/box.sh "${BLOOMERY_AB_ROUNDS:+export BLOOMERY_AB_ROUNDS=$BLOOMERY_AB_ROUNDS && }"'{{precheck}} && { ours=; [ -n "{{ARMS}}" ] || ours=1; for a in {{ARMS}}; do case $a in *:*) ;; *) ours=1 ;; esac; done; if [ -n "$ours" ] && [ -z "${BLOOMERY_DRY:-}" ]; then cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,vision,hf,glm5next-hf --release --bin generate_glm5next; fi; } && bash tools/ref/depth-glm5next.sh {{ARMS}}'

# Any model's decode and prompt rate through `bloomery-serve`, one fresh server an arm and a round (A6000, or this
# machine's card under tools/box.sh's local mode; one lease, lead-only): `<tree>:<D>` is ~/repo/<tree>'s bloomery-serve
# on the first D ids of the model's prose corpus, `env=K=V,K=V:<tree>:<D>`
# sets levers for that arm's server only, the arms rotate every round (BLOOMERY_AB_ROUNDS, default 4). Rows: tg and pp tok/s
# from the server's own `timings`, the load seconds and the major faults; then per arm the mean and, against the first arm of
# its D, the difference with its 95 % interval. BLOOMERY_MODEL names the profile (tools/ref/models/<name>.sh) and is required.
# The context, n_predict and port ride BLOOMERY_BOX_ENV as DEPTH_SERVE_CTX, DEPTH_SERVE_N and DEPTH_SERVE_PORT (defaults: the
# serving default's context, 128, 18180; a set context must hold D + n_predict - 1); the header of tools/ref/depth-serve.sh has the arms, the rates and the
# refusals. The binary requires the features of every seat (`required-features` of the bin), whatever the model: an arm that
# names this tree builds it here, an arm of another tree needs that tree's own build of this line. Under
# BLOOMERY_BOX_ENV=BLOOMERY_DRY=1 nothing is built and no lease is taken: the plan and each binary's state.
depth-serve *ARMS:
    @[ -n "${BLOOMERY_MODEL:-}" ] || { echo "depth-serve: BLOOMERY_MODEL is unset: name the model profile (tools/ref/models/<name>.sh), e.g. BLOOMERY_MODEL=mimo2 just depth-serve <tree>:<D>" >&2; exit 64; }
    ./tools/box.sh "${BLOOMERY_AB_ROUNDS:+export BLOOMERY_AB_ROUNDS=$BLOOMERY_AB_ROUNDS && }"'{{precheck}} && { here=$(basename "$PWD"); ours=; for a in {{ARMS}}; do t=${a#env=*:}; [ "${t%%:*}" != "$here" ] || ours=1; done; if [ -n "$ours" ] && [ -z "${BLOOMERY_DRY:-}" ]; then cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,vision,gemma-embedding2,hf,checkpoint,glimmer --release --bin bloomery-serve; fi; } && bash tools/ref/depth-serve.sh {{ARMS}}'

# The schemajump against Clef-Flash sitting: the Clef decide seat and a Qwen3.6 seat, both bloomery-serve, one lease on
# the A6000, the arms alternating request by request (the design's §4; the cards are docs/cards/sj-*.card). Two windows
# of one lease: window 1 is Clef + the Qwen3.6 jump arm, window 2 is Clef + the same binary with the jump
# arm's lever off (the step arm; the runner names the lever), the Clef arm repeated in both as the anchor. The runner is
# tools/ref/sj-vs-clef.sh (its header has the windows, the requests and the tables); the requests are the SystemOne
# suites' converted to the Qwen seat's response_format, and the tables are the client wall (p50, p95 per suite and
# per bucket) beside the server's own split, the agreement against the official BF16 rows and against the Clef arm
# served, and the jump arm against the step arm. The knobs (the two model files, the ports, the rounds) ride
# BLOOMERY_BOX_ENV as SJ_CLEF_MODEL, SJ_QWEN_MODEL, SJ_CLEF_PORT, SJ_QWEN_PORT, SJ_ROUNDS and SJ_ROUNDS_LONG (the bounds
# of the servers and the request run, SJ_SERVER_BOUND and SJ_RUN_BOUND, are in the runner's header); the
# card is BLOOMERY_LEASE_CARD (docs/cards/sj-vs-clef-a6000.card for the baseline sitting, sj-jump-vs-step-a6000.card
# for the ab one) and the lease's card check reads the rounds from BLOOMERY_AB_ROUNDS. Under
# BLOOMERY_BOX_ENV=BLOOMERY_DRY=1 nothing is built, no lease is taken: the plan, with the card pick. Both servers run
# on the timing card (the A6000; BLOOMERY_TIMING_GPU names another, tools/ref/timing-card.sh): the runner pins it, waits out
# a compute process on it before each window, and reads it and the servers' logs after. SJ_WINDOWS names other windows
# (`ds41:on` and `ds41:off`: the V4.1-Flash server alone with the jump lever on or off, on the cards and placement
# bloomery-serve-ds41 picks, with SJ_DS41_MODEL; this recipe builds that binary when the windows name it) and SJ_SUITES
# other suite files (`tools/ref/clef/suite-hard.jsonl`, scored against its `.gold.jsonl`); the header of the runner has both.
sj-vs-clef:
    ./tools/box.sh "${BLOOMERY_AB_ROUNDS:+export BLOOMERY_AB_ROUNDS=$BLOOMERY_AB_ROUNDS && }"'{{precheck}} && if [ -z "${BLOOMERY_DRY:-}" ]; then case " $(printf %s "${SJ_WINDOWS:-qwen:on qwen:off}" | tr , " ") " in *" qwen:"*) cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,vision,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve;; esac && case " $(printf %s "${SJ_WINDOWS:-}" | tr , " ") " in *" ds41:"*) cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41,vision,gemma-embedding2,hf --release --bin bloomery-serve-ds41;; esac; fi && bash tools/ref/sj-vs-clef.sh'

# Qwen3-30B-A3B decode-step kernel timeline (nsys, A6000, under the lease, lead-only): generate_qwen3moe's seed form at each
# depth (default 6 4096), one prefill pass + BLOOMERY_NSYS_N - 1 replays, the cache height depth-qwen3moe.sh uses. The
# header of tools/ref/nsys-gpu.sh has the boundary and the windows. Under BLOOMERY_BOX_ENV=BLOOMERY_DRY=1 nothing is built.
nsys-gpu-qwen3moe *DEPTHS:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh '{{precheck}} && if [ -z "${BLOOMERY_DRY:-}" ]; then cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate_qwen3moe; fi && BLOOMERY_NSYS_DEPTHS="{{DEPTHS}}" bash tools/ref/nsys-gpu.sh'

# Qwen3.6-35B-A3B (qwen35moe) decode-step kernel timeline (nsys, A6000, under the lease, lead-only): the seed form of
# nsys-gpu-qwen3moe on the qwen35moe profile, generate_qwen3moe opening the file as Body35. A depth entry is `D` or
# `D@model=<absolute path>` for another file of the family (the profile's own is the Q4_K_M); each profile takes its
# boundary entry from its file's token_embd type, so one lease can profile the Q4_K_M and the UD-Q4_K_XL. The header of
# tools/ref/nsys-gpu.sh has the boundary and the windows. Under BLOOMERY_BOX_ENV=BLOOMERY_DRY=1 nothing is built and no
# lease is taken.
nsys-gpu-qwen35moe *DEPTHS:
    BLOOMERY_MODEL=qwen35moe ./tools/box.sh '{{precheck}} && if [ -z "${BLOOMERY_DRY:-}" ]; then cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate_qwen3moe; fi && BLOOMERY_NSYS_DEPTHS="{{DEPTHS}}" bash tools/ref/nsys-gpu.sh'

# Qwen3-30B-A3B prefill kernel table (nsys, A6000, under the lease, lead-only): generate_qwen3moe's timed prompt (the
# depth runner's `<P>` arm) at each length P (default 4096, one ubatch at the default ubatch size), then
# BLOOMERY_NSYS_N - 1 replays; the table is the prompt's window, its units and the head, per kernel, with the grouped
# GEMM summed. The header of tools/ref/nsys-gpu.sh has the boundary. Expected at P = 4096 on main [derived,
# https://github.com/midagedev/rig-log/blob/main/docs/bloomery/research/q3next-design-report.md; not numbers of record]: gemm_q4k + gemm_q6k about 62 % of the prompt,
# softmax_router_logits 0.36-0.54 ms a launch. Under BLOOMERY_BOX_ENV=BLOOMERY_DRY=1 nothing is built.
nsys-gpu-qwen3moe-prefill *PROMPTS:
    BLOOMERY_MODEL=qwen3moe ./tools/box.sh '{{precheck}} && if [ -z "${BLOOMERY_DRY:-}" ]; then cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate_qwen3moe; fi && BLOOMERY_NSYS_FORM=prefill BLOOMERY_NSYS_DEPTHS="{{PROMPTS}}" bash tools/ref/nsys-gpu.sh'

# V4.1 디코드 스텝의 커널 타임라인(nsys, A6000, 임대 안, 리드 전용): 깊이마다 커널 합 대 호스트 합류 빈틈. 인자는 깊이 목록
# 또는 말뭉치 팔(prose:<P>, code:<P> — depth-ds41.sh의 말뭉치 팔이 먹이는 같은 id). BLOOMERY_GEN_PLACE(a|gate|bp)와
# BLOOMERY_TIMING_CARDS=a6000+3090(bp의 두 카드 모드), BLOOMERY_RESIDENCY 등 BLOOMERY_BOX_ENV로 실은 레버가
# 프로파일 대상에 그대로 전해지고 [levers] 줄로 찍힌다; 레지던시가 켜진 실행은 엔진 스트림 옆 복사 스트림 표
# (tools/ref/ds41copy.py)를 더한다. BLOOMERY_BOX_ENV=BLOOMERY_DRY=1이면 빌드도 임대도 없이 명령줄만 찍는다.
nsys-gpu-ds41 *DEPTHS:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh '{{precheck}} && if [ -z "${BLOOMERY_DRY:-}" ]; then cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin generate_ds41; fi && bash tools/ref/nsys-ds41.sh {{DEPTHS}}'

# K3.1 bp decode chain timeline (nsys, both cards, no lease: a trace, not a timing; tools/ref/nsys-k3.sh takes
# /root/k31-probe.lock like k31-step-stats.sh): generate_kimi_k3 --place bp over the first K31_NS_D prose ids, -n K31_NS_N,
# under BLOOMERY_STEP_STATS=1; per hosted layer the shadow, the host wait, the chain from the wait's end to the next
# handoff (kernels, busy, launch gaps) and the tier card's slack, over the last K31_NS_W steps. The header has the cut.
nsys-gpu-kimik3 OUT="/root/k31-nsys":
    BLOOMERY_MODEL=kimi-k3 BLOOMERY_CARD=both ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate_kimi_k3 && bash tools/ref/nsys-k3.sh {{OUT}}'

# V4.1 prompt batch timeline (nsys, A6000, under the lease, lead-only): generate_ds41 --depth P -n 2 --mode graph --time at
# each prompt length P (default 512), the window from the prompt's first kernel to the first replay, cut into layer-batches
# at ds41_ffn_places and the joins against the run's stat lines; per layer-batch the route window, the union gap and the
# post, the kernel terms of one layer-batch (BLOOMERY_NSYS_LAYER, default 2) and of layers 2-39, the card's idle time and the
# launch queue from the CUDA API trace. The
# header of tools/ref/nsys-ds41.sh and tools/ref/ds41pp.py have the cut. Under BLOOMERY_BOX_ENV=BLOOMERY_DRY=1 nothing is built.
nsys-gpu-ds41-prefill *PROMPTS:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh '{{precheck}} && if [ -z "${BLOOMERY_DRY:-}" ]; then cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin generate_ds41; fi && BLOOMERY_NSYS_FORM=prefill bash tools/ref/nsys-ds41.sh {{PROMPTS}}'

# ik KLD 기준 파일 둘을 위치마다 비교한다(P = A, Q = B, 태그는 $BLOOMERY_DATA/ikppl 아래, 호스트만).
# ARGS: --ubatch N(여러 번 줄 수 있다), --ik <ik-ppl --kld 태그>(ik가 찍은 요약과 밴드 안에서 맞는지).
kld-diff A B *ARGS:
    ./tools/box.sh 'cargo build --release -p bloomery-gpu-gates --bin kld_diff && bash tools/host-gate.sh kld_diff "$BLOOMERY_DATA/ikppl/{{A}}.kld" "$BLOOMERY_DATA/ikppl/{{B}}.kld" {{ARGS}}'

# V4.1 본체를 게이트 배치(모든 층과 헤드, 예산 안에서 가장 큰 expert 접두)대로 엔진 입구를 거쳐 두 번 올린다
# (the 3090's plan on either card, shared/gate_card.rs).
# 세그먼트는 계획의 바이트대로, 슬롯 맵은 그 접두대로 올라가야 하고(카드 사본과 호스트 티어 사본이 같아야 한다), 층마다
# 상태는 KvLayout의 바이트와 같아야 한다. 위치 4·301·1025의 스텝 이미지를 되읽어 계획의 정수·RopeTable의 표와 맞춘다.
# 체인은 캡처돼야 하고(노드 수는 step 게이트의 몫) 합성 깊이는 거부돼야 한다. 두 번째 적재는 첫 번째와 같은 양을 가져가고,
# 드롭은 컨텍스트의 첫 캡처가 쥔 몫만 빼고 전부 돌려줘야 한다. 측정이 아니라 정확성 실행이다(파일 중 카드 몫을 두 번 읽는다).
# Then two loads more, the host tier reading the source (BLOOMERY_R8=off: no sidecar byte in its host set) and then the
# r8 sidecar, each fed 16 prose ids and a greedy step: the same argmax and logits bit for bit. The source load's populate
# reads the routed gates and ups from the file, and the r8 load, last, leaves the sidecar's pages cached.
[group('v41-load')]
gate-ds41-load:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_deepseek41_load && CUDA_MODULE_LOADING=EAGER BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_deepseek41_load'

# ik의 CUDA 답(프롬프트 33개의 다음 토큰): GPU 엔진 종단 게이트의 참조. 카드 선택과 오프로드
# 깊이는 dump.sh와 같다(박스 env의 3090 핀, -ngl 99). ik의 CUDA는 ubatch 하나에 9토큰 이상이
# 들어가면 쓰레기를 낸다(upstream의 MMQ 경로, mainline이 양자화한 파일에서만). 그래서 argmax.sh가 --step-prefill(M=1 경로)로 먹인다 —
# 사정과 되돌리는 법(BLOOMERY_REF_BATCH_PREFILL=1)은 argmax.sh 머리글. 8 GB 모델을 1분 안에
# 올렸다 내리는 정확성 실행이라 임대는 필요 없다. 카드에 다른 컴퓨트 프로세스가 있으면
# 끝나기를 기다린다 — 죽이지 않는다.
argmax-ref-cuda:
    ./tools/box.sh 'BLOOMERY_REF_BACKEND=cuda bash tools/ref/argmax.sh'

# 위의 greedy 연속(프롬프트 다음 토큰부터 32스텝, argmax_ref --gen): gen_ids·gen_margins
# 열을 가진 greedy-ik-cuda-32.tsv를 쓴다. 종단 게이트(gpu-gates::prompts)가 읽는 참조다.
greedy-ref-cuda:
    ./tools/box.sh 'BLOOMERY_REF_BACKEND=cuda BLOOMERY_REF_GEN=32 bash tools/ref/argmax.sh'

# P8b: 조립된 MoE 층(층 1) 스텝을 덤프와 대조 — 어텐션 절반 + 라우터·전문가 여섯·공유 전문가·결합.
# 입력은 오라클의 l_out-0, KV는 오라클의 kv_cache-1 앞 다섯 행. 밴드는 핀하지 않고 표만 찍는다.
gate-gpu-p8b *ARGS:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_p8b && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_p8b {{ARGS}}'

# PTX 스캔(계측기, 게이트 아님): 게이트 바이너리가 싣고 있는 디바이스 코드의 엔트리별
# 디포·로컬 왕복·블록 폭 표. 디포를 가진 엔트리가 먼저 나온다. 단언은 gate_p5/gate_p4가 한다 — 머리글 참조.
# 바이너리의 cargo 피처는 `--features`로 준다(기본 gpu). V4.1 게이트 바이너리는 `--features deepseek41`.
# The jit_regs and jit_local columns are the values the driver JIT actually assigned; the ld.global.scalar, ld.global.v2 and
# ld.global.v4 columns follow them. oxart_jit loads the modules onto the card to read them, so a full scan runs under the
# gate lock (tools/gpu-gate.sh).
# `--no-jit`: the driver JIT is not built or run, so the scan takes no card lock and waits on no landing batch's GPU hold.
# The banner names `jit=skipped(no-jit)` and both JIT columns read `skipped(no-jit)`. The md5 block and the ptxas columns
# are as in a full scan: that proves a move (`just affected --narrow` reads such a pair as identical or refuses it by name).
# The add and occupancy classes and gate-ptx-spill need the full scan. `-- --no-jit` among the words does the same.
# BIN 뒤의 말은 ptx-scan.sh의 엔트리 부분 문자열 하나뿐이다. 자리로 준 피처(`gpu,deepseek41`, 피처 이름)나 플래그는
# 빌드 전에 거절한다(tools/scan-args.sh, 세 스캔 레시피 공용) — ARGS로 흘러 기본 피처로 빌드되면 트랙의 바이너리를
# 호스트 전용으로 덮어쓴다.
[arg("FEATURES", long="features")]
[arg("NOJIT", long="no-jit", value="--no-jit")]
ptx-scan BIN FEATURES='gpu' NOJIT='' *ARGS:
    @bash tools/scan-args.sh ptx {{BIN}} {{NOJIT}} {{ARGS}}
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features {{FEATURES}} --release --bin {{BIN}} {{ if (NOJIT + " " + ARGS) =~ "(^| )--no-jit( |$)" { "" } else { "--bin oxart_jit" } }} && cargo build --release -p bloomery-gpu-gates --bin oxart_ptx && bash tools/ptx-scan.sh {{NOJIT}} {{BIN}} {{ARGS}}'

# PTX 스필 래칫 — 빌드 시점 게이트. generate_ds41(deepseek41)의 ptx-scan 표에서 엔트리마다
# spill(ptxas 스필 저장 바이트)·jit_local(드라이버 JIT의 스레드당 로컬 바이트)을 tools/ref/ptx-shapes.tsv와 tools/ref/ptx-shapes/의 표 중 스캔의 arch와 cc에 맞는 표의 핀과 대조한다.
# 핀 위든 아래든 다른 값, 핀 없는 새 엔트리, 스캔에서 사라진 핀 행이 전부 빨강이다 — 스필은 비트를 안 바꾸고 속도만
# 바꿔 비트 게이트가 전부 지나가므로(ds41_attn_seg_sel의 8 B 스필을 눈으로 찾았다), 0이 아닌 핀은 PIN 줄로 사유를 단다.
# The second binary, gate_qwen3vl_tower (--features vision), is scanned for the `vis_` entries of the image tower crate only
# (bloomery-gpu-vision, V4.1's six, the Qwen3-VL tower's five and the glm5v tower's three); the bloomery-gpu entries of the same bundle are pinned by
# generate_ds41. One binary covers bloomery-gpu because gate_e2e, the other binary that links it, carries the same bundle: it links
# no device crate generate_ds41 does not, with the same features on each, and declares no kernel of its own.
# The third, generate_mistral5 (--features mistral5,hf), is scanned for bloomery-gpu-mistral5's own eight entries (`gdp_conv_prep`,
# `gdp_delta`, `latent_sum_norm`, `latent_sum_norm_hsum`, `latent_sum_norm_hsum_768`, `wide_write_read`, `wide_write_read_3x3072`,
# `route_rows_512_10`), one filter each name stem.
# [group('canary')]: the removed tools/gate-batch.sh (eae0d60f2) ran the canary recipes first in their lanes and stopped the batch at the first red one;
# the group names the recipes that tool ran first: gate-ptx-spill and the lib-test gates of the crates carry it, the gates a half-applied change turns red first.
[group('canary')]
gate-ptx-spill:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu,deepseek41 --release --bin generate_ds41 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features vision --release --bin gate_qwen3vl_tower --bin oxart_jit && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistral5,hf --release --bin generate_mistral5 && cargo build --release -p bloomery-gpu-gates --bin oxart_ptx && bash tools/ptx-spill-check.sh tools/ref/ptx-shapes.tsv tools/ref/ptx-shapes/ generate_ds41 gate_qwen3vl_tower:vis_ generate_mistral5:gdp_ generate_mistral5:latent_sum_norm generate_mistral5:wide_write_read generate_mistral5:route_rows'

# 인자: `<엔트리> n,t,…`(분기 결정 한 줄을 따라간 경로), `<엔트리> list`(목록).
# SASS 스캔(ptx-scan의 짝, 계측기): 첫 대기 전에 발행된 전역 로드 수를 루프마다, 그리고 한 경로를 따라 센다.
# 자리로 준 피처와 sass-scan.sh가 받지 않는 플래그는 ptx-scan처럼 빌드 전에 거절한다(tools/scan-args.sh).
[arg("FEATURES", long="features")]
sass-scan BIN FEATURES='gpu' *ARGS:
    @bash tools/scan-args.sh sass {{BIN}} {{ARGS}}
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features {{FEATURES}} --release --bin {{BIN}} && cargo build --release -p bloomery-gpu-gates --bin oxart_ptx && bash tools/sass-scan.sh {{BIN}} {{ARGS}}'

# 공유 로드·스필 스캔(계측기, 게이트 아님): 엔트리마다 PTX 본문의 ld.shared(폭별)·ld.global·st.shared·shfl·fma·
# cvt.f16 수와, ptxas가 만든 SASS의 STL·LDL·LDS(폭별) 수를 한 줄에 센다. ptx-scan의 spill 열(저장+적재 바이트)이
# 어느 쪽에서 왔는지, 공유 로드가 벡터로 합쳐졌는지를 명령 한 줄로 가른다. 카드가 필요 없다(ptxas·cuobjdump만).
# 자리로 준 피처는 ptx-scan처럼 빌드 전에 거절한다(tools/scan-args.sh). 예: `just lds-scan gate_hc_gated hc_gated_up_mix`.
[arg("FEATURES", long="features")]
lds-scan BIN FEATURES='gpu' *ARGS:
    @bash tools/scan-args.sh lds {{BIN}} {{ARGS}}
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features {{FEATURES}} --release --bin {{BIN}} && cargo build --release -p bloomery-gpu-gates --bin oxart_ptx && bash tools/lds-scan.sh {{BIN}} {{ARGS}}'

# 판정 비교(맥에서 돈다): 두 트리에서 같은 레시피를 돌리고, 빌드 줄·시간·pid·스레드 id를 가린 뒤 출력을 비교한다.
verdict-diff *ARGS:
    python3 tools/verdict-diff.py {{ARGS}}

# 바퀴마다 팔 순서를 돌리고, 임대는 기존 러너가 잡는다. `run --dry-run`은 계획만 찍는다.
# GPU A/B(리드 전용): (트리, env) 팔을 시간 레시피로 번갈아 돌리고 팔별 평균·SD·첫 팔 대비 차와 그 구간을 낸다.
gpu-ab *ARGS:
    python3 tools/gpu-ab.py {{ARGS}}

# DSpark 드래프트 파일 읽기: MXFP4 디코드 단위 시험(스케일 바이트 256개 × 코드 16개 전부)을 돈 뒤, 엄격한 리더로
# 드래프트를 열어 hparams·텐서 표·바이트 타일링을 보고, mxfp4_ref 덤프(just build-ref)와 비트 대조하고, 전문가 스케일
# 바이트를 전부 훑는다. 바이트 표를 찍는다. 대상 쪽 텐서(token_embd·output)를 읽으려고 V4.1 프로필로 돈다. 호스트 전용.
gate-dspark-read:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-dspark-read && bash tools/gate.sh --release -p bloomery-gguf --lib -- quant --nocapture && cargo build --release -p bloomery-gpu-gates --bin gate_dspark_read && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && bash tools/host-gate.sh gate_dspark_read'

# DSpark 드래프트의 두 커널(f32 가중치 HC_PRE, bf16 Markov 헤드 + argmax)을 카드에서 호스트 규칙과 비트 단위로 대조한다.
gate-gpu-dspark-hc:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-dspark-hc && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features deepseek41 --bin gate_dspark_hc && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_dspark_hc && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_dspark_hc'

# DSpark 드래프트의 routed MoE(MXFP4 expert gate·up·SwiGLU와 down+결합, 128개 중 3개 라우터)를 카드에서 호스트 규칙과
# 비트 단위로, f32 참조와는 q8_1 한계와 핀으로 대조한다.
gate-gpu-dspark-experts:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-dspark-experts && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_dspark_experts && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_dspark_experts'

# DSpark 드래프트를 3090에 올리고(텐서별 카드 형식, 그룹별 바이트 = 인벤토리, cuMemGetInfo 증감), 특징→KV 그래프를
# 시드 입력 블록 0–3으로 돌린다: 체인의 행이 유한하고, 체인의 main_x 위에서 층만 다시 돌린 행이 비트 단위로 같고, 링이
# 모든 append를 그대로 담는다.
gate-gpu-dspark-kv:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-dspark-kv && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_dspark_kv && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_dspark_kv'

# DSpark 드래프트의 블록 패스와 헤드를 시드 입력 블록으로 돌린다. w=5 재실행 비트 동일(ik 규칙 arm은 앞 3행이 w=3과 비트
# 동일), 캡처 노드 수 = 커널 목록(패스 79 + 2w, 링 append 8). DraftBody가 로드 때 잡은 그래프는 블록 0–2·폭 1–5에서 eager와
# 비트 동일, 시드 블록 전체에서 id와 링이 eager 쌍둥이와 같다. ik 규칙 arm의 그래프 재생은 이름으로 거부된다.
gate-gpu-dspark-graph:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-dspark-graph && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin gate_dspark_graph && __s=$(. tools/ref/ref-paths.sh && dspark_model) && export BLOOMERY_DSPARK_MODEL="$__s" && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_dspark_graph'

# DSpark Markov 헤드 단독 초안(E6)의 오프라인 수락률 — 시간을 재지 않는 CPU 실행이고 임대를 잡지 않는다. 먼저 self-test,
# 다음 코퍼스 스트림마다 앞 50k토큰의 acc/positions·top-2·top-4와 E5 markov1 재계산, 이전 토큰별 argmax 표의 해시와
# 위치별 경로와의 불일치 수(0이어야 한다)를 찍는다. 목표는 코퍼스 텍스트 자체다. 인자는 bin에 그대로 간다(--tokens N).
markov-accept *ARGS:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/real-only.sh markov-accept && cargo build --release -p bloomery-model --bin markov-accept && bash tools/host-gate.sh markov-accept --self-test && S=$(. tools/ref/ref-paths.sh && dspark_model) && D=$BLOOMERY_DATA/engram && bash tools/host-gate.sh markov-accept "$S" $D/corpus-code.ids $D/corpus-prose.ids $D/corpus-prose-all.ids $D/corpus-korean.ids $D/corpus-threads.ids {{ARGS}}'

# V4.1 비전 오라클(V0): 공식 체크포인트의 image_processor.py·vision.py를 박스 torch로 3090에서(게이트 락 아래)
# tools/ref/vision/images/에 돌려 $BLOOMERY_DATA/ref-vision/deepseek41v/에 쓴다. 두 번 돌려 바이트 동일할 때만 설치하고,
# MANIFEST에 리비전·샤드 sha256·torch·Pillow·카드·mmproj를 적는다.
dump-ref-vision:
    ./tools/box.sh 'bash tools/ref/vision/dump-vision.sh'

# The V4.1 vision fork comparison (tools/ref/vision/): smalinin's llama.cpp fork at its pin, built under
# ~/repo/bloomery-visref-fork on the box with its row-injection harness visref_fork (build-fork.sh, CPU only, ~4 min).
build-visref-fork:
    ./tools/box.sh 'bash tools/ref/vision/build-fork.sh'

# The fork comparison's set: the official encoder's rows of tools/ref/vision/scenes/ (dump-vision.sh, set
# deepseek41v-scenes), then the fork's greedy answers and logits on each scene and two text controls per scene
# (visref.sh) into $BLOOMERY_DATA/ref-visref/deepseek41-scenes, family visref-deepseek41. Not timed, no lease; the
# fork runs under the card's gate lock and the V4.1 load lock.
dump-ref-visref:
    ./tools/box.sh 'BLOOMERY_VISION_SET=deepseek41v-scenes VISION_IMAGES=tools/ref/vision/scenes bash tools/ref/vision/dump-vision.sh && bash tools/ref/vision/visref.sh'

# JPEG decoder fixtures: dump-jpeg.py on the box encodes crops of tools/ref/vision/images/ with the system Pillow and
# decodes each file the way the reference does (its header lists the files); the set comes back whole into
# crates/vision/tests/fixtures/jpeg/, which the image tests read. Another libjpeg writes other bytes: commit the set whole.
dump-ref-jpeg:
    #!/usr/bin/env bash
    set -euo pipefail
    out=/tmp/$(basename "$PWD")-dump-jpeg
    ./tools/box.sh "rm -rf $out && /home/user/ft/bin/python3 tools/ref/vision/dump-jpeg.py --out $out"
    got=$(mktemp -d) && chmod 755 "$got"
    BLOOMERY_BOX_READONLY=1 ./tools/box.sh "tar -C $out -cf - ." | tar -C "$got" -xf -
    grep -q '^# complete' "$got/MANIFEST.tsv"
    rm -rf crates/vision/tests/fixtures/jpeg
    mkdir -p crates/vision/tests/fixtures
    mv "$got" crates/vision/tests/fixtures/jpeg
    ls -l crates/vision/tests/fixtures/jpeg

# V4.1 비전 호스트 게이트(V1): 리사이즈 플랜과 패드 기하, 패드된 u8 이미지와 bf16 패치(리샘플 유무 모두 비트 동일),
# 스팬 id·타입을 그 세트와 대조하고, mmproj 헤더의 hparams와 모든 텐서의 이름을 검사한다.
# It also runs tests/jpeg.rs: the JPEG decoder against Pillow on the fixtures of dump-ref-jpeg, within the pinned frontier.
# The video planner (src/video.rs) on synthetic probes: numpy's linspace rounding, the tick counts, overflow, the tail, the stamps,
# the budget's order (size first, then frames) and the named refusals; the temporal patch cut's frame order (src/preprocess.rs).
gate-vision:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-vision --lib --test vision --test jpeg -- --include-ignored --nocapture'

# V4.1 이미지 인코더 카드 게이트(V2): 전체 사슬(ViT 32블록 + aligner, bf16 텐서코어 GEMM, 비인과 어텐션, 2D RoPE)을
# 비전 오라클 세트의 모든 이미지에 돌려 공식 vision.py와 탭별로 대조한다 — embed·blk0·forced 탭은 절대 핀, 자유 실행 탭은
# 참조의 자기 민감도 행(MANIFEST `# sensitivity`)의 K배 안; 블록 0은 crates/gpu-vision의 호스트 규칙과 연산별로 대조. 3090, 게이트 락.
# grad-448 이미지가 없는 세트는 이름을 대고 거부한다; 그 단위 시험이 tools/gate.sh로 먼저 돈다.
gate-gpu-vision:
    ./tools/box.sh 'bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features vision --bin gate_vision_encoder && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features vision --release --bin gate_vision_encoder && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_vision_encoder'

# The Qwen3-VL image tower on the card (the `qwen3vl_merger` mmproj of Clef-Flash, Qwen3.6 and Qwen3.8): 27 blocks (heads of 72,
# LayerNorm, tanh GELU, the learned position table resized to the grid, 2D RoPE) and the 2x2 merger against every tap of the Clef
# set B (ref_clefvis_taps: mainline mtmd's graph nodes, with the CPU twin). A tap is held to K times the larger of the reference's
# rounding floor, its CPU twin's distance and the network's sensitivity to 1-ulp input noise; a one-step tap to K times the floor.
# Block 0 and the merger are held to their host rules op by op (position rows, norms and RoPE bit for bit, GEMMs inside the
# accumulation-order bound, attention inside its f32 bound, the tanh GELU at a pinned count). Also the card bytes (weights
# 924,123,136 B, scratch 570,949,632 B at 4096 tokens), 249 launches an image, and reuse after the largest image bit for bit. The
# Qwen3.6 and Qwen3.8 arms end in a named deferred line while their family's set is not in the tree (a deferral is not a pass).
# A set without the full-tap image is refused by name; the binary's unit test of that runs through tools/gate.sh first.
# Real file only; the gate lock.
gate-gpu-qwen3vl-tower:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-qwen3vl-tower && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features vision --bin gate_qwen3vl_tower && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features vision --release --bin gate_qwen3vl_tower && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_qwen3vl_tower'

# The MiniCPM-V image tower on the card (the mmproj of MiniCPM-V 4.7: the Qwen3-VL block set plus a vit_merger of windowed attention and a
# 2x2 mean-residual down-sample, and a 2x2 MLP merger). The two kernels it adds, each against its host rule on seeded synthetic inputs:
# the windowed attention (16 heads of 72 inside consecutive windows of rows, every value inside the f32 bound of attn_bound around the
# exact attention of its own window, the count over it pinned at 0) and the group mean (bf16 in and out, ((p0 + p1) + p2) + p3 then
# x 0.25 then one rounding, bit for bit, with a control that the inputs exercise the sum's order), swept over 4, 64 and 1024 rows;
# the named refusal of a row count that is not a whole number of windows. Then the tower on the real mmproj: the card bytes (weights
# 1,101,559,552 B, scratch per patch of a tile), 230 launches a tile, the narrowed tensor; the vit_merger and the final merger
# teacher-forced against their f32 host twins on a real image's own taps (the erf GELU inside its libm bound); three images (448x448,
# a sliced 1000x700, 200x200) with finite rows, the rows each grid gives and reuse after the largest bit for bit. Then the tower against
# mainline's own nodes (the card's set ref_minicpmv47_vis_taps with its CPU twin and ref_minicpmv47_vis_preproc, under $BLOOMERY_DATA; the
# mmproj's sets, refused by name when dumped for another file): each tile of its three images fed mainline's own pixels, eleven taps from
# the patch embedding to the final merger's rows and the embd rows (merger rows then the tile's separator rows, which equal mainline's
# bit for bit) in a band of K_MARGIN x sqrt(N) times the larger of the twin's distance, the bf16 floor and the nudge sensitivity; our plan
# and canvas equal the set's. Real file only; the gate lock.
gate-gpu-minicpmv-tower:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-minicpmv-tower && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features vision --release --bin gate_minicpmv_tower && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_minicpmv_tower'

# The image-tower crate's host tests (crates/gpu-vision, a device-linked crate, so cargo oxide test): the MiniCPM-V tower's merge-order
# rows and position buckets, the host twins of its two mergers, and its card bytes held equal to the plan's figure. They open no card
# (host group).
[group('canary')]
[group('host')]
gate-gpu-vision-lib:
    ./tools/box.sh 'bash tools/gate.sh --oxide -p bloomery-gpu-vision --release --lib'

# The image-tower crate's `hw_` tests, which open a card (the lib recipe above runs the rest): the Gemma4 tower's fused 3x3 pooling
# mean against the gather followed by the group mean, bit for bit, and the tower's held scratch bytes against its card figure. The
# shared GPU runner owns card selection and the runtime lock.
gate-gpu-vision-hw:
    ./tools/box.sh 'bash tools/gate.sh --gpu --oxide -p bloomery-gpu-vision --release --lib -- --ignored'

# The glm5v image tower on the card (the mmproj of GLM-5.3-Flash: llama.cpp's `glm4v` graph with a per-head q/k norm, a clamped
# SwiGLU and an erf GELU; 24 blocks of heads of 64, a 2x2 convolution merger) against the glm5next vision seat's tap set B
# (fx_ref_glm5next_vis_taps, with its CPU twin: mainline mtmd's `vit_out`, `after_fc_proj`, `after_ffn_proj` and `embd` of nine
# images). A tap is held to K times the larger of the reference's rounding floor, its CPU twin's distance and the network's
# sensitivity to 1-ulp input noise; the merger and projector MLP are held teacher-forced on the reference's `vit_out`. Block 0 and
# the merger are held to their host rules op by op (norms, per-head norms and RoPE bit for bit, GEMMs inside the
# accumulation-order bound, the merger's convolution against a host convolution of the file's weight, attention inside its f32
# bound, the clamped SwiGLU at pinned counts and the erf GELU inside its libm bound, on sweeps and in the chain). Also the card bytes (weights
# 1,128,026,112 B, scratch 2,016,768,000 B at 8000 tokens), 273 launches an image, and reuse after the largest image bit for bit.
# Fixture-only (tools/ref/fixture-only.sh): no real GLM-5.3-Flash vision encoder file or real-tier set exists yet, so a real-tier batch
# defers the recipe by name; run by hand on the real tier, the bin ends by name with 0 clauses run, never green on nothing. Drop the
# call when a real-tier set exists.
gate-gpu-glm5v-tower:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-glm5v-tower && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features vision --release --bin gate_glm5v_tower && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm5v_tower'

# The RADIO image tower on the card (the `nemotron_omni` mmproj of Nemotron 3.5 Bolt: 32 blocks of heads of 80, LayerNorm, erf GELU, a
# learned 128x128 position table resized half-pixel, ten class and register rows that attend and are dropped, a 2x2 pixel-shuffle
# projector with an RMS norm and a ReLU-squared MLP) against the Bolt vision seat's sets (ref_nemotron_h_moe_vis_preproc and
# ref_nemotron_h_moe_vis_taps: mainline mtmd's graph nodes and `embd` of nine images; the oracle is a CPU build, so there is no card run
# and no CPU twin). The host preprocess is held to set A bit for bit; a tap is held to K times the larger of the reference's
# rounding floor and the network's sensitivity to 1-ulp input noise; block 0, block 1 and the projector are held teacher-forced on the
# reference's own inputs. Block 0 and the projector are held to their host rules op by op (norms and epilogues bit for bit, GEMMs inside
# the accumulation-order bound, attention inside its f32 bound, the erf GELU inside its libm bound, ReLU-squared bit for bit, the
# position rows against the table and the rule). Also the card bytes (weights 1,723,781,120 B, scratch 593,251,328 B at 3,328 tokens),
# 230 launches an image, and reuse after the largest image bit for bit. Real file only; the gate lock.
gate-gpu-radio-tower:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-radio-tower && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features vision --release --bin gate_radio_tower && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_radio_tower'

# The Pixtral image tower on the card (the `pixtral` mmproj of Mistral Large 4: 30 blocks of heads of 128, RMS norm, a SiLU-gated MLP,
# no bias, a 2D RoPE of adjacent pairs, a 2x2 patch merger, a GELU MLP to the text width and an `[IMG_BREAK]` row between grid rows)
# against the Mistral Large 4 vision seat's sets (ref_mistrallarge4_vis_preproc and ref_mistrallarge4_vis_taps: mainline mtmd's last
# block `layer_out` and `embd` of nine images; the oracle is a CPU build, so there is no card run and no CPU twin). The host preprocess
# is held to set A bit for bit; the ViT's output and the rows are held to K times the larger of the reference's rounding floor and the
# network's sensitivity to 1-ulp input noise, the projector teacher-forced on the reference's ViT output, and the break rows bit for
# bit. Block 0 and the projector are held to their host rules op by op on one image (norms and epilogues bit for bit, GEMMs inside
# the accumulation-order bound against the file's own matrices, the RoPE against llama.cpp's build_rope_2d transcribed, attention
# inside its f32 bound, the SiLU gate and the tanh GELU bit for bit). Also the card bytes, the launches an image, and reuse after the
# largest image bit for bit. Real file only; the gate lock.
gate-gpu-pixtral-tower:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-pixtral-tower && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features vision --release --bin gate_pixtral_tower && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_pixtral_tower'

# glm5next (GLM-5.3-Flash) header gate: the reader's refusals on synthetic headers, then its description of the
# file and the coverage check's list. Headers only, seconds; needs all six shards.
gate-glm5next-meta:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::glm5next --nocapture && bash tools/gate.sh --release -p bloomery-model --test glm5next_meta -- --ignored --nocapture'

# mimo2 (MiMo-V2.6-Flash) header gate: first a scalar KV-head count applies to every layer, and synthetic headers are
# refused by name (short per-layer arrays, the two QKV forms, wrong dimensions); then the RL file's header is pinned: the
# per-layer KV-head and window arrays, the two head widths (key 192, value 128), the window, sinks and value scale
# per layer, the rope base per layer kind, the sigmoid noaux_tc router, the coverage list and the KV values per
# layer. A doctored real shard 0 with one KV array entry cut is refused by name, and so is the MTP-only file. Its
# lib run holds the program's unit tests too (`arch::mimo2::program`: the step's node and memory-operation counts, each
# layer's attention arguments and each block's from its description, a layer or a block the kernels do not run
# refused by name), which need no card. Headers only, seconds.
gate-mimo2-meta:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::mimo2 --nocapture && bash tools/gate.sh --release -p bloomery-model --test mimo2_meta -- --ignored --nocapture'

# solar-open2 (Solar-Open2-250B) header gate: the reader's refusals on synthetic headers (an unread dense lead, a KDA layer
# with the GQA gate projection, `ssm_a` in ik's layout, a router or expert tensor of other dims), then the description of the
# Q4_K_M and IQ4_XS files: the GQA and KDA layer lines, the keys left unread, the tensors by role and type and the coverage
# list. The lib half is what runs the synthetic refusals, the common noaux block and the shared role walk that MiniMax-M3 reads
# through too; the test half is the files under /models. Headers only, seconds.
gate-solar-open2-meta:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::solar2 arch::noaux arch::classify arch::minimaxm3 --nocapture && bash tools/gate.sh --release -p bloomery-model --test solar_open2_meta -- --ignored --nocapture'

# nemotron_h (Nemotron 3 Nano 4B) header gate: the reader's refusals on synthetic headers (a Mamba
# layer read as attention, nemotron_h_moe, a missing ssm key, a rope need on an attention layer, a
# state width other than 128), then the reader's description of the Q4_K_M file. Headers only,
# seconds. The lib half is what runs the synthetic refusals; the test half is the file.
gate-nemotron-meta:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::nemotron_h --nocapture && bash tools/gate.sh --release -p bloomery-model --test nemotron_meta -- --ignored --nocapture'

# nemotron_h_moe (Nemotron 3.5 Bolt 74B-A9B) header gate: the reader's refusals on synthetic headers (a missing
# moe_latent_size, a per-layer array of the wrong length, a routed stack or bias whose expert dim is not its layer's
# router's, routed arrays off their layer's kind, expert_count not the largest router's, a MoE key missing or of a
# value the description cannot hold, a projection scale that is not one f32) and the coverage items of a latent MoE
# layer; the plan's three places for the routed experts (Experts::Card, Placed, Host) on the fixture layout (a card that
# holds every expert plans Placed as Card, a small card keeps each layer's id prefix and hosts the rest, the Host arm keeps
# none on the card, a context of no position, a tier card and a second card are refused under every arm); then the
# reader's description of the 24GB GGUF at the box's path (the test reads one fixed path) and, on its real header, the
# host tier's plans: whether the 3090 holds every routed expert, a partial plan, the 12 GiB room and all-host, each
# layer's prefix on the card and the rest on the host. Headers only, seconds.
gate-nemotron-h-moe-meta:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::nemotron_h_moe --nocapture && bash tools/gate.sh --release -p bloomery-model --test nemotron_h_moe_meta -- --ignored --nocapture'

# The Bolt file's routed experts on the host tier (arch::nemotron_h_moe::host, the relu² form of the common union): every
# layer of the 24GB GGUF at the box's path through `host::layer` (a MoE layer builds as relu² at its own expert count and
# width, a Mamba-2 or attention layer as none, a layer past the model refused by name), then the file's narrowest and widest
# MoE layer through one union scratch made for the widest, at one column and nine, equal to experts_into bit for bit under
# both deferral arms. Reads the stacks of the experts the columns list: seconds.
gate-nemotron-h-moe-host:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --test nemotron_h_moe_host -- --ignored --nocapture'

# gemma-embedding2 (EmbeddingGemma 2) header gate: the reader's refusals on synthetic headers (a full
# layer at the sliding head, a missing tensor, another pooling, causal attention, a key head count
# that does not divide the heads, an odd rope, another tokenizer, a missing key) and the coverage
# items of an encoder, then the reader's description of the Q8_0 file at the box's path
# (BLOOMERY_BOX_ENV='BLOOMERY_MODEL=<path>' names another). Headers only, seconds.
gate-gemma-embedding2-meta:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::gemma_embedding2 --nocapture && bash tools/gate.sh --release -p bloomery-model --test gemma_embedding2_meta -- --ignored --nocapture'

# gemma-embedding (EmbeddingGemma) header gate: architecture-derived bidirectional
# attention and the six-layer window pattern, the dense head and named refusals on
# synthetic headers, then the Q8_0 header. BLOOMERY_BOX_ENV can override BLOOMERY_MODEL.
gate-gemma-embedding-meta:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::gemma_embedding:: --nocapture && bash tools/gate.sh --release -p bloomery-model --test gemma_embedding_meta -- --ignored --nocapture'

# Flint header-only reader and coverage refusals. BLOOMERY_MODEL names the pinned
# UD-Q4_K_XL GGUF or a prefix through its padded header; no payload or GPU is read. No profile
# holds the file, so a batch defers the recipe by name (needs-env) until BLOOMERY_BOX_ENV or the
# item's env sets BLOOMERY_MODEL to it; the reader's unit tests also run in gate-ops.
gate-flint-meta:
    ./tools/box.sh 'bash tools/ref/needs-env.sh gate-flint-meta BLOOMERY_MODEL && bash tools/gate.sh --release -p bloomery-model --lib -- arch::flint --nocapture && bash tools/gate.sh --release -p bloomery-model --test flint_meta -- --ignored --nocapture'

# mimo2 (MiMo-V2.6-Flash) end-to-end: the program loaded once by the gate placement, the 3090's bytes on either card
# (every routed expert on the host tier, the host set derived at about 161.5 GB), against ik's sets (refset `ik-mimo2`,
# dumped from the MOPD file): (s) the step's node count and its memory operations, the layer kinds, each layer's
# attention arguments against its description's and the file's pins, the stores' bytes and no routed expert on a card;
# (p) graph = eager bit for bit on the batch set; (c) the batch set's last argmax ik's or a named tie, each layer's
# output distance printed; (t) the argmax after each step set's prompt (the two 4-token sets, then the 1,024- and
# 4,096-position ones) ik's or a named tie. There is no fixture file for it yet, so it is a weekly (selected by its
# trigger rows in tools/gate-paths.tsv and its own text) and a fixture-tier run is refused by name (66). `--only
# s|p|c|t` runs one clause on the load, `--only r` the residency machine's clauses on a load of their own, and
# `--step-sets short|long` takes (t)'s sets by length. Loads the whole host
# set: alone in a batch, and under the big-load lock the V4.1 loads take.
[group('solo')]
[group('v41-load')]
weekly-gpu-mimo2-e2e *ARGS:
    BLOOMERY_MODEL=mimo2 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mimo2 --release --bin gate_mimo2_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mimo2_e2e {{ARGS}}'

# glm5next (GLM-5.3-Flash) end-to-end: the program loaded once by the gate placement on the card the runner puts in view
# (the 3090's bytes; every routed expert on the host tier, the host set of about 185 GB populated), against ik's sets
# (refset `ik-glm5next`): the step's node count, graph = eager bit for bit, every layer's streams on the batch set within
# the derived band, and the argmax after each step set's prompt — here the two 4-token step sets (`--step-sets short`);
# the 1,024- and 3,070-position sets are weekly-gpu-glm5next-e2e-long's. Right after the load, before those, the card
# experts (shared/glm5next_card.rs): the slot map holds each layer's id prefix [0, n_l) in ascending order, only on layers
# whose stacks the card reads; at slots 0, n/2 and n-1 each stack's `_sel` and the gate·up are that expert's own upload
# from the file, bit for bit; the card copy of the map is the host map at its row offsets. In the fixture tier the real
# file's clauses that read ik's sets (free, forced, the step sets) are Oracle clauses, deferred to the real tier by name,
# and ik's sets dumped on the fixture file (`fx_ref_glm5next*`) take their place: free, ik-routed (ik's picks and weights
# planted), forced and the two 4-token step sets, each a fixture-oracle clause the gate declares, held to bands counted
# for the fixture's random weights, an argmax as a tie band; every other clause runs on the fixture. Loads the whole
# model: alone in a batch in the real tier, under the big-load lock the V4.1 loads take; balanced over the cards in the
# fixture tier, which takes no lock. The slots arm's (sdm) holds the NextN draft over a media call: at a span's positions
# it reads the span's row, the row the target consumed there, in place of the image token's embedding (feed B, the
# reference's: llama.cpp's MTP draft adds the target's vision row at an image position).
# PIN(2026-10-09): its own bound, 1200 s. The measured median is 773 s (train028b/028c/028f's times rows), past 0.75 x
# the default 900 the batch's budget refusal names; the gate's arms admit no smaller split (`--only` takes one arm and
# `--only slots` runs the stagger's loads too, so main, pp and slots are three items). A split pays no cold load per
# item: the cold first load, 50.7 s, is the batch's first GLM process's alone (train029a's 3090 log, inside its main
# arm of 316 s); a later process's first load there took 18.2-24.9 s (residency, stagger) against 16.0-18.9 s for a warm
# load inside one process, so the two added items cost at most 2 x (24.9 - 16.0) = 17.8 s [derived] of load plus their
# process starts, and the chain, which runs one item at a time under the V4.1 load lock, takes nothing back: one item
# stays. The slots arm's (sd), (s3) and (sdm) run on the harness's load, 16.4 s of load less (the same log), so about
# 773 - 16.4 = 757 s [derived], still past 675 s. 1200 keeps the kill at 1.55 x the median while the budget check reads
# 900 s, the default bound itself.
[group('solo-real')]
[group('v41-load')]
gate-gpu-glm5next-e2e:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,vision --release --bin gate_glm5next_e2e && BLOOMERY_GATE_BOUND=1200 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm5next_e2e --step-sets short'

# The same gate's drafted slots pass (`--only stagger-draft`, (h1)-(h4)) on a NextN load of its own at SLOT_CTX, its plan
# counting two slots: each slot's verify rows, two a slot, as one pass of four (`GpuModel::verify_slots` and
# `commit_slots`) against each slot's drafted run alone, in graph and eager mode; forced kept rows; the refusals while a
# pass waits for its commit and of the passes a NextN load does not run, a pass that keeps every row
# (`GpuModel::step_slots`) among them; the captured four-row pass against the verify pair's. The gate's run with no
# `--only` leaves these clauses out. Loads the whole model once: alone in a batch in the real tier, under the big-load
# lock the V4.1 loads take; balanced over the cards in the fixture tier, which takes no lock.
[group('solo-real')]
[group('v41-load')]
gate-gpu-glm5next-stagger:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,vision --release --bin gate_glm5next_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm5next_e2e --only stagger-draft'

# GLM-5.3-Flash's prompt batch takes image rows (`gpu-glm5next/src/media.rs`, `prefill_media`): the crate's host tests
# (the position rule, the image-token check, the bf16 rows widened into the four streams), then (im) of
# gate_glm5next_e2e (`--only media`, `shared/glm5next_media.rs`): the fixture's prompts c1-c3 fed mainline's own tower
# rows of the image-input sets (`fx_ref_glm5next_vis_*`, `just dump-ref-glmv`), the last position's `result_norm` held
# within the CPU twin's distance of the CUDA run and nearer it than the text-only control, and the media refusals by
# name with the model unmoved. Fixture-only (tools/ref/fixture-only.sh): no real GLM-5.3-Flash vision encoder file or real-tier set
# exists yet, so a real-tier batch defers the recipe by name; run by hand on the real tier, the bin fails by name before any load (0
# clauses). Drop the call when a real-tier set exists. Loads the fixture once, on either card.
gate-gpu-glm5next-media:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-glm5next-media && bash tools/gate.sh --oxide -p bloomery-gpu-glm5next --release --lib && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,vision --release --bin gate_glm5next_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm5next_e2e --only media'

# The tensor-parallel GLM-5.3-Flash body (`gpu-glm5next/src/tp`): the crate's tests with its `hf` feature (each rank's
# part of a tensor, the head's merge, and a checkpoint folder's rank parts joined into the whole on the card), then
# gate_glm5next_tp, one, two and four ranks on the one visible card, each a context of its own,
# their parts carried by a loopback: one rank against the one-card body, every rank alike and within the fixture's bands
# of one rank, a rerun bit for bit, and each run against ik's batch set (the bin's doc lists the clauses). The fixture's
# card budget is unset: the one-card body (n1) compares against holds every expert its plan admits on the card, and the
# bin refuses the lever. Fixture-only (tools/ref/fixture-only.sh): the real file's ranks are loaded across nodes, not on
# one card.
gate-gpu-glm5next-tp:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-glm5next-tp && bash tools/gate.sh --gpu --oxide -p bloomery-gpu-glm5next --release --features hf --lib -- --include-ignored tp:: && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features glm5next --bin gate_glm5next_tp -- --include-ignored && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next --release --bin gate_glm5next_tp && unset BLOOMERY_CARD_BUDGET && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm5next_tp'

# The serve seat's media call of the same fixture (`bloomery-serve --mmproj` on a GLM file), gate_glm5next_e2e's `--only media-seat`
# ((sm), `shared/glm5next_media.rs`'s `seat`, built with the `vision` feature the other recipes leave out): the encoder file of
# the fixture's image sets, seated as the seat seats it and loaded as its resident tower; two procedural images of known grids
# encoded on it and spliced through the seat's own steps (`Resident::encode`, `Encoded::prompt`), held to
# `prefill_media` called with spans put together from the images' sizes, the same argmax and a bit-identical last hidden row; a
# control without the rows that lies away from it; and the tower's refusal by name of a grid past its cap. No oracle: the
# numbers' quality is the tower's gate's and (im)'s. Fixture-only (tools/ref/fixture-only.sh): the real tier has no clauses for it, so a
# real-tier batch defers the recipe by name; run by hand on the real tier, the bin fails by name before any load (0 clauses). Loads the
# fixture once, on either card.
gate-gpu-glm5next-media-seat:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-glm5next-media-seat && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,vision --release --bin gate_glm5next_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm5next_e2e --only media-seat'

# The same gate's long step sets (`--only main --step-sets long`): the load at CTX and its clauses, with the 1,024-position
# set and the 3,070-position `--dsa` set, the only comparisons with ik past 4 positions and the only end-to-end run past
# the dense limit. Weekly: `just weekly` runs it, and `just affected` names it when a file its triggers in
# tools/gate-paths.tsv match changes. In the fixture tier the same load runs ik's sets dumped on the fixture file
# (`fx_ref_glm5next_d1k`, `fx_ref_glm5next_d3kdsa`) as fixture-oracle clauses, the prefill and the step planted with ik's
# routes and held to bands counted for the fixture's random weights: those two clauses are all this run adds to
# gate-gpu-glm5next-e2e's main arm, whose other clauses it repeats.
[group('solo')]
[group('v41-load')]
weekly-gpu-glm5next-e2e-long:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,vision --release --bin gate_glm5next_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm5next_e2e --only main --step-sets long'

# glm5next (GLM-5.3-Flash) NextN draft: the target loaded twice by its NextN plan on the card the runner puts in view
# (the 3090's bytes in the real tier), without the next-token layer and with it (`Body::open_placed_nextn`), against ik's MTP
# draft set (refset `mtp-glm5next`): the set's MTP input (no position mask), the walk's refusals, every graph of the set
# replayed from ik's inputs with each block's proposal the set's draft, the two loads' plain runs bit for bit, and the
# drafted windows (`MtpDraft<Body>`) the plain run's ids with a rejected and an accepted row, the prompt in batches and by
# steps. In the fixture tier the clauses that read ik's set are Oracle clauses and the ones that need the file's trained
# draft (a window that accepts a proposal, two slots keeping different counts) are file-bound premises, all deferred to
# the real tier by name; the plain-run, drafted-ids, state-byte and slot clauses run on the fixture. Loads the whole model
# twice: alone in a batch in the real tier, under the big-load lock the V4.1 loads take; balanced over the cards in the
# fixture tier, which takes no lock.
[group('solo-real')]
[group('v41-load')]
gate-gpu-glm5next-mtp:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next --release --bin gate_glm5next_mtp && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm5next_mtp'

# glm5next (GLM-5.3-Flash)'s attach of the NVMe expert tier (shared/nvtier_family.rs, whose clauses V4.1's gate calls first): a
# paged arm against an all-RAM arm on the same file on the gate placement, the residency off — the paged plan's arena is the
# given slots (sized from the file: at most 64, fewer where the need leaves less above the floor), the tier built and covering
# every paged layer, one prompt call and greedy steps on the host leg's paged arm bit for bit the all-RAM arm's, the card
# leg's paged arm (a pinned arena: on an integrated device by default, else a child of the gate at BLOOMERY_NVTIER_MEM=pinned)
# claiming on the step port only the ids the leg held and replaying its eager steps bit for bit, the
# room under the floor and the arena under its floor each refused by name, the NextN plan refused at the room the draft
# layer's routed experts leave under the floor and planned above it, and the unset residency as the plan's numbers say,
# never why `paged`.
# Each arm's room and arena reach the plan through PlanInputs, so no environment crosses the tiers; the one variable the gate
# sets is its arm child's BLOOMERY_NVTIER_MEM. The fixture tier runs on the plain fixture under the least card budget its own
# plan accepts (derived in the gate off the plan's CardBudgetFloor: no routed expert on the card, so every routed layer's
# experts are the host's and the tier pages them). Group solo-real, reason r1 (the real tier loads the whole file three
# times, one load at a time), balanced over the cards in the fixture tier, under the big-load lock the V4.1 loads take.
[group('solo-real')]
[group('v41-load')]
gate-gpu-glm5next-nvtier:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features glm5next --bin gate_glm5next_nvtier && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next --release --bin gate_glm5next_nvtier && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm5next_nvtier'

# glm5next (GLM-5.3-Flash) on plan (b′): the stage on the A6000, the expert tier on the 3090 (`app::arch::glm5next::open_pair`
# at --place bp, two KDA lanes, under a card budget on both cards: 16 GiB in the real tier, the header's in the fixture
# tier), against a reference load of the same plan whose
# A6000 holds the stage's and the tier's experts with no tier: the step leg (32 prompt steps, 48 greedy), the pair leg (16
# verifies of two rows, a third rejected) and the call leg (one 512-position prompt batch, 4 steps after) bit for bit the
# reference's, tokens, kept counts and logits rows; the stage's step graph of the reference's node count; every tier layer
# sent a routed slot by each leg, the call's batch served by the tier. Two loads, one after the other. Then two more
# runs, each under its own bound: --residency (the plain and the NextN load under mid-p0-s1 beside the tier: the same
# history twice with flips landed, and no tier expert moved — the host map's tier entries, the tier's set and the stage
# card's copy of the map), and --nextn (a NextN plan with a next-token expert on the tier refused by name before any
# upload, then the drafted ids and windows on the two cards against the one-card NextN load of the union, the walk on
# the stage card). Two loads each. Then --records: generate_glm5next's load record names the A6000 alone under --place a
# and the A6000 then the 3090 (with the tier's experts) under bp, one child process a placement. Then --node (node_load,
# node_batch, node_call_bits): the plan's one expert tier on a loopback node of the gate binary's own (--node-serve, no model file: a fed open
# over BLOOMERY_TIER_LINK=tcp), the load a run of the binary under BLOOMERY_TIER_NODES (--node0): the node's tier holds experts,
# the 512-position prompt batch is served (a node tier has no block leg, so the batch's host serves its experts: the batch view,
# HostTier::batch_slots, which the body's route reads through BatchLeg::tier_k) and then 4 greedy steps over the node, every
# token in the vocabulary and every logits row finite; the batch's token and logits row bit for bit the stage-only load's (the
# host serving every expert past the stage's). One card in view is enough in the fixture tier (the node's card is the
# stage's own, the card budget splits the device); the real tier needs two and is left by name on one. Both cards
# (BLOOMERY_CARD=both: both gate locks), alone in a batch, in both tiers: a tier is two cards by construction. In the
# fixture tier the clauses that need the file's trained weights (a pair that accepts a proposal, flips landed and an
# expert admitted, the plan with no budget leaving the tier experts, the unset rule's bp at the real file's tier size)
# are file-bound premises deferred to the real tier by name; every bit-for-bit clause runs on the fixture.
[group('solo')]
[group('v41-load')]
gate-gpu-glm5next-twocard:
    BLOOMERY_MODEL=glm5next BLOOMERY_CARD=both ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,vision,hf,glm5next-hf --release --bin gate_glm5next_twocard --bin generate_glm5next && bash tools/gpu-gate.sh gate_glm5next_twocard && bash tools/gpu-gate.sh gate_glm5next_twocard --residency && bash tools/gpu-gate.sh gate_glm5next_twocard --nextn && bash tools/gpu-gate.sh gate_glm5next_twocard --records && bash tools/gpu-gate.sh gate_glm5next_twocard --node'

# GLM's adaptive expert residency on the gate placement (BLOOMERY_RESIDENCY set in the gate at mid-p<P>-s1, P half the
# plan's least card slots a layer): the churn pool's host refusal at load, the batch prompt one pass keeping 0 and each
# step 1, every admitted slot byte for byte the file's on a Q4_K layer and on the Q5_K gate/up layer (per-layer parts),
# the steps prompt refused by name, the same history twice with flips landed, and a reset back to the seed. Every clause
# runs on the fixture but the one that needs the file's routing skew (flips landed and an expert admitted), a file-bound
# premise deferred to the real tier by name. Loads the whole host set: the e2e gates' batching rule.
[group('solo-real')]
[group('v41-load')]
gate-gpu-glm5next-residency:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next --release --bin gate_glm5next_residency && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm5next_residency'

# The GLM seat of bloomery-serve (--model glm) on the gate placement, against generate_glm5next on the same card
# (gate_glm5next_serve's header has the clauses). Two processes, each under its own gate-lock hold and bound, the loads
# one after the other: --arm plain first runs the seat with both levers unset and --plan at --place a and gate (the
# unset rule's records, no load), then holds the served greedy ids of one chat turn's prompt to the plain CLI's under
# BLOOMERY_DRAFT=off BLOOMERY_RESIDENCY=off and under BLOOMERY_DRAFT=mtp BLOOMERY_RESIDENCY=off (three loads); --arm
# drafted (BLOOMERY_DRAFT=mtp BLOOMERY_RESIDENCY=mid-p0-s1, the clip's levers) holds the draft's records and counts, the
# residency's records, its reset and the same ids after it, and the ids against the CLI under the same levers through
# the first landed flip (two loads). --arm plain ends with the seat as a user starts it (no --place, --ctx or
# --parallel, no lever set: bp on the two cards), holding the unset rules' words at the load (draft mtp, residency
# mid-p0-s1, pinned 0) and a chat turn served. Logs in target/glm-serve-gate/{plain,plain/mtp,plain/unset,drafted}/.
# Loads the whole host set: alone in a batch, under the big-load lock. One card (BLOOMERY_GATE_CARD, `any` by default: the
# box has one RTX 5090; the recipe asks no BLOOMERY_CARD=both, which tools/box.sh refuses on one card): the loads run on the
# gate placement's card (--place gate, the 3090's bytes laid on the card in view), and the clauses that read a `--place bp`
# plan (a stage card and an expert tier card) are named `deferred(two cards)` where the census holds one card, with the
# `place unset` rule's census pick left to the card count.
# The fixture tier runs `--arm plain-slots` alone (the common two-slot clause, `slots_together_as_alone`, on the glm5next
# fixture: the clauses that state the real file's numbers are the real tier's, BP_TIER_EXPERTS and BREAK_EVEN, a draft that
# accepts, flips landed under the drafted arm's residency, the slots' kept-row bounds); the real tier runs `plain` and
# `drafted`.
[group('solo')]
[group('v41-load')]
gate-gpu-glm5next-serve:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_glm5next_serve && D=target/glm-serve-gate && rm -rf $D && mkdir -p $D && if [ "${BLOOMERY_TIER:-real}" = fixture ]; then BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm5next_serve --arm plain-slots --dir $D/plain-slots; else cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,hf,glm5next-hf --release --bin generate_glm5next && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm5next_serve --arm plain --dir $D/plain && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glm5next_serve --arm drafted --dir $D/drafted; fi'

# The GLM seat's image input beside its draft (gate_glm5next_serve --arm media): one server of --parallel 2 under
# BLOOMERY_DRAFT=mtp BLOOMERY_RESIDENCY=off with --mmproj, the GLM-5.3 projector, then an image chat on one slot and a
# text chat on the other. (m1) the `vision` record names the card the gate placement leaves off (the A6000), seat=off-plan;
# (m2) the image chat is a 200 whose timings carry draft counts (the draft's media prompt call keeps its slot's draft on)
# and the seat prints no `mtp prompt` record naming a skipped why for it; (m3) the text chat is a 200 that drafts; (m4) no
# `mtp prompt` record of the scenario names a skipped why. Both chats print draft_n_accepted / draft_n. Logs in
# target/glm-media-gate/media/. One load of the whole host set: alone in a batch, under the
# big-load lock. Real-only: the gate states its clauses against the real file and the real projector, so the fixture tier
# defers the recipe by name (tools/ref/real-only.sh); a weekly, selected by its trigger rows in tools/gate-paths.tsv and
# its own text, and not part of gate-gpu-glm5next-serve. BLOOMERY_CARD=both: both gate locks, the tower on the A6000.
[group('solo')]
[group('v41-load')]
weekly-gpu-glm5next-media-serve:
    BLOOMERY_MODEL=glm5next BLOOMERY_CARD=both ./tools/box.sh 'bash tools/ref/real-only.sh weekly-gpu-glm5next-media-serve && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,vision,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_glm5next_serve && D=target/glm-media-gate && rm -rf $D && mkdir -p $D && bash tools/gpu-gate.sh gate_glm5next_serve --arm media --dir $D --mmproj /models/mmproj/unsloth--GLM-5.3-Flash-GGUF/mmproj-BF16.gguf'

# The shipped `bloomery-serve` started once per image flag on the GLM-5.3 fixture, then by catalog name and through the agent contract
# (gate_serve_start's header has the clauses): (s1) `-m <fixture>` with the serving defaults and one text chat; (s2) `--place a --mmproj
# <unsloth's mmproj-BF16.gguf>`, the tower's `vision` record and one image chat (free-448x448.png) answered with its 16 x 16 + 2 positions;
# (s3) `--hf bloomery-fixture/glm5next:fixture` offline from a cache of symlinks to the fixture and the projector, each beside a `.verified`
# marker holding the file's sha256; (s4) no server stderr of the run holds "does not print this kind" or "panicked"; (s5) `--chat-template-file`
# with the fixture's own template behind a marker: its call-carrying conversation renders the marker and then exactly what (s1) rendered;
# (s6) the need hook (`BLOOMERY_NEED_HOOK`): exit 75 ends the start before it listens with the hook's input the `need` record, exit 0
# lets it listen; (s7) `--model <catalog name>` offline from a cache laid out as the catalog row's repo: the `pick`, `bound` and `ready`
# events in order, a chat, stdout holding events only, and a SIGTERM ending it with exit 0 and a `stopped` event; (s8) `--model <name>
# --dry-run --json`: one document whose pick is the cached row, and a `start` that replays the pick by name (the same row, revision and
# context: its `--plan --json` equals the pick and the fixture file's); (s9) the loading window of (s7): `/health` is 503 `loading` from
# the `bound` event until the first 200, none before `ready` is printed and none after; (s10) the exit table on the refusals a start
# meets: an unknown name 64, a path given as a name 64 with `-m` in `next`, an embedding file 65, a card budget below the floor 80, a bad
# lever 78, a held port 83 found before the load, each ending in an `error` event of its code. The launcher's checks (`gate_serve_preflight`) run beside it: the normal inputs reaching the fetch, and a seat word alone starting by name and refusing offline as `network`. Each of (s1) to (s3) is preceded by a `--plan`
# run of its arguments. It holds the image-flag starts at the fixture tier, which the real-tier seat gates do not. The bloomery-serve built is the release's
# (--features glm5next,clef,vision,mimo2,solar2). One card in view: the tower's bytes are a reserve of the stage card's plan, and a projector
# the repo brought runs on demand. With `BLOOMERY_CARD=both` (both gate locks, alone in a batch) `--place a` leaves the other card off the
# plan and the tower sits there; the gate reads the cards in view and wants the seat that goes with them. Fixture-only
# (tools/ref/fixture-only.sh): the real tier would hash the real shards and start the real model three times, so a real-tier batch
# defers the recipe by name. Predicted wall [derived from gate-times.tsv: glm5next-twocard at the fixture tier is 49 s median over eight
# loads, qwen38-serve 89 s over ten-plus spawns]: four starts of about 8 s, three `--plan` runs of about 2 s, a warm build, the sha256 of the
# 8.6 GB set and the 1.2 GB projector in threads beside the first two starts: 53 to 98 s warm; (s7) to (s10) add about 25 s [derived: (s7)
# one start of about 8 s, the pick's `--plan` child of about 2 s and the stop, 11 s; (s8) three `--plan` runs and a dry run, 9 s; (s10) six
# refusals, the no-fit one with a pick's child, 6 s]; the bound is the runner's 900 s.
# The three `gate_serve_preflight` calls run the launcher's `hw_` clauses (`shared/serve_preflight_tests.rs`) as unit tests of that one bin
# (`--bin`: no other bin of the package is compiled or linked) against the `bloomery-serve` the first command built.
[group('solo')]
gate-gpu-serve-start-glm:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-serve-start-glm && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_serve_start && D=target/serve-start-gate/glm && rm -rf $D && mkdir -p $D && bash tools/gpu-gate.sh gate_serve_start --family glm --dir $D'
    ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-serve-start-glm && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --bin gate_serve_preflight -- --ignored --exact preflight::hw_a_device_list_alias_reaches_the_selected_seat'
    ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-serve-start-glm && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --bin gate_serve_preflight -- --ignored --exact preflight::hw_preflight_normal_inputs_reach_the_fetch'
    ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-serve-start-glm && bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --bin gate_serve_preflight -- --ignored --exact preflight::hw_a_seat_word_alone_starts_by_name_and_refuses_offline'

# The same gate on the V4.1 fixture, clauses (s1) to (s10) (the file's architecture picks the seat; (s1) to (s3) read its plan from each
# start's own log, and (s8)'s `--plan --json` runs end through `start::plan_exit`). The projector is the `# mmproj` line of the V4.1 vision set
# ($BLOOMERY_DATA/ref-vision/deepseek41v, `just dump-ref-vision`), the file the V4.1 image gates load. The serving defaults are the seat's own
# (context 32768, two slots), planned under the fixture's card budget. A fourth start takes `--chat-template-file` (the fixture's own template
# behind a marker): its call-carrying conversation renders the marker and then exactly what the plain start rendered, so the seat's respell of
# V4's DSML spelling reached the file's text. (s7) to (s10) start by catalog name, read `--dry-run --json` and refuse as the exit table says
# (the GLM recipe above lists them).
# Predicted wall [derived, as above]: four starts of about 12 s over the 15 GB host set, the sha256 of the set and the projector in threads
# beside the first two starts, a warm build: 72 to 132 s warm; (s7) to (s10) add about 30 s [derived: the starts of about 12 s and the
# `--plan` runs of about 3 s over the same set, 14 s + 10 s + 6 s]; the bound is the runner's 900 s.
[group('solo')]
gate-gpu-serve-start-ds41:
    BLOOMERY_MODEL=deepseek41 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-serve-start-ds41 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_serve_start && D=target/serve-start-gate/ds41 && rm -rf $D && mkdir -p $D && bash tools/gpu-gate.sh gate_serve_start --family ds41 --dir $D'

# The MiMo seat of `bloomery-serve` (gate_mimo2_serve): the refusals before any load (--plan's default context, the one
# slot, the tier card), one server at --ctx 4160 --parallel 1 holding its load and listening records, the three prompts'
# ids (the batch set's, a prose, the chat turn rendered by the server's template), the chat answer inside those ids, the
# edit and extension prefix clauses (the seat keeps any held position), and then the same file opened in process at the
# same context answering the server's ids bit for bit, the batch prompt's first id ik's or a named tie. Logs in
# target/mimo2-serve-gate/<server>/. Loads the whole host set twice (the server, then the session): alone in a batch, and
# under the big-load lock the V4.1 loads take. The recipe is a weekly, selected by its trigger rows in tools/gate-paths.tsv
# and its own text. The bound is 28 min (the default 900 s is under two cold loads). One card (BLOOMERY_GATE_CARD, `any` by
# default: the box has one RTX 5090): the plan, refusal and prefix clauses run on any census, the `--place bp` tier-card
# refusal where two cards are in view. A reference set dumped from a file that has since moved (`ref_mimo2` names
# /models/MiMo…, now under /data/moved) is a named `deferred(stale reference)` of the clauses that read it, with the
# set's own path and the file's, never a symlink; the fixture tier runs the clauses no reference set reads. The gate's module
# doc has the census rules.
[group('solo')]
[group('v41-load')]
weekly-gpu-mimo2-serve:
    BLOOMERY_MODEL=mimo2 ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,vision,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_mimo2_serve && D=target/mimo2-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=1680 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mimo2_serve --dir $D'

# glm5next decode CLI, functional run (no timing): generate_glm5next feeds --tokens one step per id, then greedy -n
# tokens. The gate placement on the 3090 unless --place a (and BLOOMERY_CARD=a6000). 3090, gate lock.
[group('v41-load')]
gen-glm5next *ARGS:
    BLOOMERY_MODEL=glm5next ./tools/box.sh 'export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,mimo2,vision,hf,glm5next-hf --release --bin generate_glm5next && bash tools/gpu-gate.sh generate_glm5next --place gate {{ARGS}}'

# qwen4exp(Qwen3.8-Flash-Next) 헤더 게이트: qwen35moe 리더의 변형 행이 합성 헤더에서 이름으로 거절하는 것들, 그다음 파일의
# 서술·역할별 텐서·커버리지 검사의 목록과 헤더에서 세운 계획(카드·호스트·캐시 바이트). 헤더만, 초 단위. 마지막 호출은
# 호스트 티어가 48층을 모두 서빙하는지와 네 층의 단계별 밴드다(네 층에서 expert 30개의 행을 읽는다, 초 단위). 샤드 넷이 다 있어야 한다.
# 그 사이에 MTP 초안 파일 둘(shared와 아닌 것)을 타깃 헤더에 대어 읽은 서술을 고정한다. 앞 호출이 빨개도 뒤 호출은 모두 돌고,
# 종료 코드는 어느 하나라도 0이 아니면 0이 아니다.
# The drafted plan's card bound on a synthetic file (qwen4exp_mtp_reserve, no file read) runs after the lib tests.
gate-qwen4exp-meta:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::qwen35moe arch::tests::a_qwen4exp --nocapture; lib=$?; bash tools/gate.sh --release -p bloomery-model --test qwen4exp_mtp_reserve -- --nocapture; reserve=$?; bash tools/gate.sh --release -p bloomery-model --test qwen4exp_meta -- --ignored --nocapture; meta=$?; QWEN4_TARGET=${QWEN4_TARGET:-/models/Qwen4-35B-A3B-GGUF-1207/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf} QWEN4_MTP=${QWEN4_MTP:-/models/Qwen4-35B-A3B-GGUF-1207/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf} bash tools/gate.sh --release -p bloomery-model --test qwen4exp_mtp_meta -- --ignored --nocapture; mtp=$?; bash tools/gate.sh --release -p bloomery-model --test qwen4exp_host -- --ignored --nocapture; host=$?; bash tools/gate.sh --release -p bloomery-model --test qwen3_bp_plan -- --nocapture; bp=$?; echo "gate-qwen4exp-meta rc: lib $lib reserve $reserve meta $meta mtp $mtp host $host bp $bp"; [ "$lib" = 0 ] && [ "$reserve" = 0 ] && [ "$meta" = 0 ] && [ "$mtp" = 0 ] && [ "$host" = 0 ] && [ "$bp" = 0 ]'

# The chat route trace (D2's input, not a gate, lead-only, in the lead's A6000 window): one bloomery-serve-ds41
# process (one load, plan (a) on the A6000) with BLOOMERY_ROUTE_TRACE=OUT and the step feed runs every prompt row of
# PROMPTS in file order, greedy (/apply-template, /tokenize, /completion at temperature 0, n_predict 256,
# cache_prompt false), and the engine writes every position's routed ids per layer into OUT, a new directory, as a
# router set with the slot kinds and a call row per prompt call; the driver seals it once the server has exited
# (route_trace.py seal) and joins contexts.tsv (one row per request). OUT is an absolute path or target/…: a path
# elsewhere in the remote tree is refused by name, since the next sync (rsync --delete) removes it. tools/ref/route-trace-chat.py's header has the contract. Predicted wall about 13-15 min [derived]. It
# takes neither the A6000 gate lock nor the V4.1 load lock (the driver is not a target/release binary
# tools/gpu-gate.sh can run): run it inside a hold. The server runs under the driver's own bound (--bound, 1800 s),
# and every request under an HTTP timeout, so the driver ends when the server does.
# The server starts at BLOOMERY_ROUTE_RESIDENT_BONUS=0: the trace is the reference of the router's own picks (the
# set D2 trains on), bloomery-serve-ds41 acts on the lever, and under plan (a), which leaves host experts, an
# unset bonus is 0.3 (0.1 beside a tier card) where the load keeps a hot subset on the card, which moves the picks the
# trace records (docs/research/route-dials.md says the same of a census). A reference trace, not a gate: its
# defaults twins row is a dated none.
route-trace-chat OUT PROMPTS='tools/ref/data/d2-prompts-ko.tsv,tools/ref/data/d2-prompts-en-code.tsv':
    BLOOMERY_MODEL=deepseek41 BLOOMERY_CARD=a6000 ./tools/box.sh 'bash tools/ref/real-only.sh route-trace-chat && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41,vision,gemma-embedding2,hf --release --bin bloomery-serve-ds41 && BLOOMERY_ROUTE_RESIDENT_BONUS=0 python3 tools/ref/route-trace-chat.py run --server target/release/bloomery-serve-ds41 --out {{OUT}} --prompts {{PROMPTS}}'

# The chat route trace of Qwen3.8 (D2's input for the second family, not a gate, lead-only, in the lead's A6000 window):
# route-trace-chat with one bloomery-serve-qwen38 process (one load, plan (a) on the A6000) instead of the V4.1 server.
# The server takes BLOOMERY_ROUTE_TRACE=OUT and BLOOMERY_PREFILL=steps from the driver (the trace records the step feed),
# serves one slot with the draft and the residency off under the trace, and the driver, its prompts, its join and its
# seal are route-trace-chat's (tools/ref/route-trace-chat.py's header has the contract; OUT is an absolute path or
# target/…). Wall: at most 48 × 256 generated and about 4,300 prompt ids, 16.6k positions, each a step. ~~About 5-6 min
# of requests at 18.9 ms a step (the plain step on plan (a) with the residency off, prose:512, docs/cards/q38res-ab.card)
# [derived]~~ missed: the three-prompt run took 800 positions in 55.7 s, 101, 77 and 30 ms a position per request, falling
# (a cold host set is the likely cause; majflt was not read), and the load 102 s from spawn to listening. The 48 prompts
# take about 8 min at the last request's 30 ms and 19 min at the run's 70 ms mean, plus the build [derived from that one
# run]. It takes neither the A6000 gate lock nor the V4.1 load lock (the driver is not a target/release binary
# tools/gpu-gate.sh can run): run it inside a hold. The server runs under the driver's own bound (--bound, 1800 s), and every request under an
# HTTP timeout, so the driver ends when the server does.
route-trace-chat-q38 OUT PROMPTS='tools/ref/data/d2-prompts-ko.tsv,tools/ref/data/d2-prompts-en-code.tsv':
    BLOOMERY_MODEL=qwen4exp BLOOMERY_CARD=a6000 ./tools/box.sh 'bash tools/ref/real-only.sh route-trace-chat-q38 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41,gemma-embedding2,hf --release --bin bloomery-serve-qwen38 && python3 tools/ref/route-trace-chat.py run --server target/release/bloomery-serve-qwen38 --out {{OUT}} --prompts {{PROMPTS}}'

# 서버 soak(M2, 리드 전용, 게이트 아님): bloomery-serve-ds41을 A6000에 배치 (a)로 띄우고, 시드를 고정한 요청 묶음을
# MINUTES분 보낸다. 30초마다 표본을 떠서 메모리 누수를 판정한다. 상한은 MINUTES분에 900초를 더한 값이다.
[group('solo')]
[group('v41-load')]
soak-ds41 MINUTES='30':
    BLOOMERY_MODEL=deepseek41 BLOOMERY_CARD=a6000 ./tools/box.sh 'bash tools/ref/real-only.sh soak-ds41 && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41,vision,gemma-embedding2,hf --release --bin bloomery-serve-ds41 --bin soak_ds41_serve && D=target/soak && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=$(( {{MINUTES}} * 60 + 900 )) bash tools/gpu-gate.sh soak_ds41_serve --minutes {{MINUTES}} --dir $D'

# --- raon-ref (Raon-1-mini-preview oracle) -------------------------------------------------------------------------------------------

# Raon-1-mini-preview oracle: raon1_dump (the shared tools/ref/cb_dump.cpp) linked against KRAFTON's llama.cpp branch raon-1-mini-preview
# at fb895662d (CPU, no patch, /home/user/llama.cpp-raon, whose tracked files must be clean), which this does not rebuild: the tree is
# built once by tools/ref/raon1-tree.sh (a background job; its header has the command). tools/ref/raon1-dump-build.sh is the call; the
# binary and its build record land in $BLOOMERY_DATA/bin.
build-ref-raon1:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=60 BLOOMERY_MODEL=raon1 ./tools/box.sh 'bash tools/ref/raon1-dump-build.sh'

# The Raon-1-mini-preview oracle sets (refset family lcpp-raon1; tools/ref/raon1-dump.sh has the layout and the taps): the vendor branch
# on the CPU over the four prompts of tools/ref/data/raon1 from one load of the Q4_K_M file, into $BLOOMERY_DATA/ref_raon1_{a,b,c,d}: each
# layer's taps for a, each layer output and the router's expert ids for b and c, the last logits row for d, the top-40 logprobs and 32
# greedy tokens for a, b and c. Predicted wall 1-5 min, under the CPU lease and its card
# (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/raon1-dump.card'); DUMP_DRY=1 in that variable prints the dump and stops before the
# lease. The file has no fixture yet: BLOOMERY_TIER=fixture is refused by name.
dump-ref-raon1:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=240 BLOOMERY_MODEL=raon1 ./tools/box.sh 'bash tools/ref/raon1-dump.sh'

# --- end raon-ref ---

# --- raon-body (Raon-1-mini chain) ---------------------------------------------------------------------------------------------------

# Raon-1-mini end-to-end gate (gate_raon1_e2e's doc): the whole step on one card (RDA and gated latent layers, Raon_mHC's four streams,
# the dense and routed SiTU blocks), one prompt id a step, against the vendor branch's sets (refset family lcpp-raon1, `just
# dump-ref-raon1`): on each of the English, Korean and Rust sets the argmax after the prompt and the 32-token greedy continuation id for
# id; then, in the verifying load, the rows pass, verifies, commits and taps against the steps bit for bit, and with the DFlash2 draft
# beside the file the drafted greedy run is the plain one id for id. The file has no fixture yet, so the gate runs in the real tier
# only.
gate-gpu-raon1-e2e:
    BLOOMERY_MODEL=raon1 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-raon1-e2e && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_raon1_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_raon1_e2e'

# --- end raon-body ---

# --- dfl-wire (Raon-1's DFlash2 draft) -----------------------------------------------------------------------------------------------

# Raon-1's DFlash2 draft on one card (gate_raon1_dflash's doc): the draft file beside the Q4_K_M target loads; V4.1's DSpark draft (the
# deepseek41 profile's DSPARK_MODEL, read in a shell of its own so the raon1 profile stays the command's) is refused by name; and on set
# a the first block after the prompt, fed the vendor's own taps, proposes the host oracle's 7 ids. The target model is not loaded: the
# draft borrows its file's output and embedding rows. The file has no fixture yet, so the gate runs in the real tier only.
gate-gpu-raon1-dflash:
    BLOOMERY_MODEL=raon1 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-raon1-dflash && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_raon1_dflash && __v=$(env -u BLOOMERY_REF_MODEL_PROFILE -u BLOOMERY_REF_MODEL -u BLOOMERY_DSPARK_MODEL BLOOMERY_MODEL=deepseek41 bash -c ". tools/ref/ref-paths.sh && dspark_model") && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_raon1_dflash --v41-draft "$__v"'

# --- end dfl-wire ---

# --- raon-attn (Raon-1-mini attention layers) ------------------------------------------------------------------------------------------

# Raon-1's RDA step (conv prep, write gate, KDA delta) and gated latent attention (`latent_gated::attend`) on the card at the model's
# shapes against the HF model in f64 (gate_raon1_attn's doc), seeded inputs, no model file; each with an in-gate separation.
gate-gpu-raon1-attn:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_raon1_attn && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_raon1_attn'

# --- end raon-attn ---

# --- raon-model ---
# raon1 (Raon-1-mini-preview) header gate: the reader's refusals on synthetic headers (a latent layer read as delta, a head
# count of 2, a missing or off-width latent row, the hyper-connection mix of another width, a tensor of the other kind), the
# common KDA, noaux and hybrid-plan owners it reads through, then the description of the Q4_K_M file: the delta and latent
# layer lines, the keys left unread, the tensors by role and type, the coverage list and the stores of the layers. The lib
# half is what runs the synthetic refusals; the test half is the file under /models. Headers only, seconds.
gate-raon1-meta:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::raon1 arch::kda arch::noaux arch::classify arch::place_hybrid arch::solar2 arch::glm5next --nocapture && bash tools/gate.sh --release -p bloomery-model --test raon1_meta -- --ignored --nocapture'

# --- ergo-model ---
# ergo (Amazon Ergo, the ggml-org MXFP4 GGUF) header gate: the reader's refusals on synthetic headers (a required key absent, every
# one by its name; a wrong layer pattern — another length, a non-bool item, a dense lead the tensors contradict, one above the trunk;
# the q, k and v projections spelled two ways over the trunk, both ways on a layer, or neither; the residual gate left unfolded; a
# value the reader does not run), the registry and the description-row owners it reads through, then the description of the file
# itself: `crates/model/tests/ergo_meta.rs` reads the ggml-org header checked in beside it (shard 1's 56 keys with the tokenizer's
# three tables summarized to their lengths, the seven shards' 1,149 tensors by name, type and dims, read by HTTP Range), so the gate
# needs no file on the box: the layer lines (the 48 windowed layers in NORM pairs, the 16 full ones NoPE, the dense block, the routed
# mixture with each expert's own output norm beside the shared expert's norm, the gated residual), the defaults with their sources,
# the keys left unread, the tensors by role and type, the weights and the stores, and the coverage work list pinned exactly (eight
# items). The vocabulary's own tests (the per-expert norm order, the shared norm, the gated residual) run with `bloomery-models`.
# Headers only, seconds; a warm build.
gate-ergo-meta:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::ergo arch::registry arch::rules --nocapture && bash tools/gate.sh --release -p bloomery-model --test ergo_meta -- --nocapture && bash tools/gate.sh --release -p bloomery-models --lib -- need:: --nocapture'
# --- end ergo-model ---

# --- ergo-block (round ergo6) ---
# Amazon Ergo's block epilogue (gate_ergo_block's doc): the two gated residual joins of a layer, fused on the card
# (`ElemKernels::enqueue_gated_join` after the attention, `enqueue_gated_join_sum` after the feed-forward block) and the host form
# (`model::ops::GatedJoin`), against the frozen sets ref_ergo_{a..d}: the probe on `rms_norm` and `mix_rows` alone, `attn_post_norm`
# and `ffn_inp` from `kqv_out` (set a), `ffn_out` (bit for bit), `ffn_post_norm` and `l_out` of layers 0 to 3 in a bound derived from
# the rounding counts, the fused kernels against the chains of existing kernels bit for bit, synthetic widths, the fences. Fixture-only
# (tools/ref/fixture-only.sh): the sets are dumped from the cut's GGUF twin, which the fixture tier's `gguf_model` names. One card
# (any idle one). The gate plans no placement, so the fixture tier's card budget and model lever are left out of its environment
# (the levers refuse a lever the binary does not act on). Predicted wall [derived: one warm build, 30-60 s, and a run of under 5 s over 4 sets of at most 35 rows]: under 3 min.
gate-gpu-ergo-block:
    BLOOMERY_MODEL=ergo ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-ergo-block && __g=$(. tools/ref/ref-paths.sh && gguf_model) && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_ergo_block && env -u BLOOMERY_CARD_BUDGET -u BLOOMERY_FIXTURE_MODEL BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ergo_block --gguf "$__g"'
# --- end ergo-block ---

# --- ergo-moe ---
# ergo's routed block on the card and the host tier (gate_ergo_moe's doc), against mainline llama.cpp's frozen node dumps of the
# fixture GGUF (refset family lcpp-ergo, `just dump-ref-ergo`), sets a to d, the routed layers 1 to 3: the common biased sigmoid
# router at 256/8 (ids, the weights at scale 1 and at the file's), the relu² experts' MXFP4 stacks through the common card leg with
# each expert's own output norm (up, the squared ReLU's q8_1 columns, down, the normed rows, the norm against the host's rule), the
# card slots' sum, a step against the batch bit for bit, the same picks through the host leg (`HostLayer::build_relu2` with
# `PostNorm::per_expert`), the shared expert with its norm, and the refusals by name. Fixture-only (tools/ref/fixture-only.sh): the
# family's sets are the fixture GGUF's. One card (any idle one). Predicted wall [derived: the leg's build over a warm tree ~4 min as
# gate_nvfp4's, the 9.1 GB file read once ~10 s from the page cache, the host legs' 98 token-layers at ~0.3 s each]: under 6 min.
gate-gpu-ergo-moe:
    BLOOMERY_MODEL=ergo ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-ergo-moe && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_ergo_moe && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ergo_moe'
# --- end ergo-moe ---

# --- ergo-e2e (round ergo7) ---
# Amazon Ergo end to end (gate_ergo_e2e's doc): the Ergo body (crates/gpu-ergo) — the dense lead, the routed layers' card leg with
# each expert's own norm, the host tier, the shared expert, the window ring and the NoPE plane, the gated joins, the head — fed one
# id a step against mainline llama.cpp's frozen node dumps of the fixture GGUF (refset family lcpp-ergo, sets a-e): each layer's
# output and the logits row at the last position of sets a-d on five placement arms (every expert on the card; the load's floor
# and 1 GB, a quarter of the experts on the card and the rest on the host tier; that plan with the card's experts the id tail, its
# gain rows gathered; the floor alone, no expert on the card; the second plan with each layer's host id tail on the NVMe tier
# through an arena of the floor's slots, bit for bit the host arm and the tier's misses, fills and evictions counted, round
# ergo8a), with the oracle's routes planted where a near tie would part the
# chain, set e's ring past 512 keys, the oracle's 32 greedy tokens teacher-forced on the captured step (a gross-defect floor, the
# strict band deferred), a plant against a graph capture, a reset rewinding bit for bit; then the I-quant fixture's `iq_*` arms (the cut's routed
# layers retyped IQ2_XXS/IQ1_S as the 1.8 bpw file's, tools/ref/ergo-iq-fixture.sh, the profile's GGUF_FIXTURE_IQ): host, whole-card, zero and NVMe-paged plans, no
# routed expert on the card, the captured chain the eager walk's bit for bit, the four plans bit for bit one another; last the importance
# collector's clauses (round ergo8bfix: set a's ids on the `zero` plan with the collector attached, `bloomery_gpu_ergo::collect`: the file opens
# through the quantizer's reader and names the weights the step feeds and those alone, a dense count is the steps walked and every routed
# stack's counts the probes' picks expert by expert, each up entry is the summed squares of the normed rows over each expert's picks, each
# down entry the summed squares of the squared-ReLU rows the host leg forms for the same picks and rows, and a second walk from a reset
# collector writes the first file's bytes). Fixture-only (tools/ref/fixture-only.sh): the sets are the fixture GGUF's. One
# card (any idle one). The gate's levers are its own (the floor probe), so the fixture tier's card budget and model lever are left
# out of its environment. Predicted wall [derived: the ergo feature's build over a warm tree ~5 min as gate_ergo_moe's, ten loads
# of the 9.1 GB file (five arms, the I-quant fixture's four plans and the collector's one; 1.1-2.2 s each measured from the page
# cache, round ergo8b's f01-e2e.log), the arms' walks at ~10 ms a step]: under 10 min.
gate-gpu-ergo-e2e:
    BLOOMERY_MODEL=ergo ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-ergo-e2e && __g=$(. tools/ref/ref-paths.sh && gguf_model) && __iq=$(. tools/ref/ref-paths.sh && echo "${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/$GGUF_FIXTURE_IQ") && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features ergo --release --bin gate_ergo_e2e && env -u BLOOMERY_CARD_BUDGET -u BLOOMERY_FIXTURE_MODEL BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ergo_e2e --gguf "$__g" --iq "$__iq"'
# --- end ergo-e2e ---

# --- ergo-prefill (round ergopp) ---
# Amazon Ergo's batched prompt pass (gate_ergo_prefill's doc): the Ergo body's pass (crates/gpu-ergo/src/pass.rs: a prompt as units
# of up to 512 rows, each unit through every layer at once over the host tier's batch port, one union a routed layer a unit) on the
# fixture GGUF, three placement arms (every expert on the card; the load's floor and 1 GB; the floor alone): the pass's bytes inside
# the plan's prompt reserve (the user path's plan, generate_ergo's under BLOOMERY_PREFILL=batch) and a reserve of none refused by
# name before its first buffer; units of one row against the steps bit for bit, the prompt and the steps after it; one call of three
# units against three calls bit for bit; units of 512 and of 300 against the steps bit for bit; each layer's output and the logits
# row against the frozen sets b-d and set e at positions 511, 1,023 and 1,206 (the window ring past 512 keys); the batch port's
# census (one serve a routed layer a unit, every column, the arm's host slots, no step service); the refusals by name, an id past
# the vocabulary in a third unit among them, refused with no unit served; the serving order with the taps off (the pass, then greedy
# steps on the captured chain against the steps feed's, and the pass again on the first's capture). Fixture-only
# (tools/ref/fixture-only.sh): the sets are the fixture GGUF's. One card (any idle one). The gate's levers are its own (the floor
# probe), so the fixture tier's card budget and model lever are left out of its environment. Wall: the build (3 m 58 s cold into a
# new remote directory, round ergoppfix) and the run, 44 s for the three arms on the RTX 5090 (2026-12-06, round ergoppfix,
# untimed).
gate-gpu-ergo-prefill:
    BLOOMERY_MODEL=ergo ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-ergo-prefill && __g=$(. tools/ref/ref-paths.sh && gguf_model) && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features ergo --release --bin gate_ergo_prefill && env -u BLOOMERY_CARD_BUDGET -u BLOOMERY_FIXTURE_MODEL BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ergo_prefill --gguf "$__g"'
# --- end ergo-prefill ---

# --- glimmer-body (round g3b) ---
# The Muse Glimmer body's gate on the cut of the NVFP4 folder (tools/fixture-cuts/glimmer-nvfp4.json, layers 0 to 3) against the
# frozen f32 oracle's W4A16 sets (refset::arch::glimmer::nvfp4, FX): the steps and the prompt pass against the oracle's taps and
# logits, the join recomputed from the body's taps, the pass against the steps, the window ring's wrap, the rollback's reach, the
# refusals; and on the cut of Meta's Q4_K file (tools/ref/glimmer-q4k-cut.py, /models/fixtures/glimmer-q4k/) the taps of its
# four layers against mainline llama.cpp's frozen node dumps (refset family lcpp-glimmer); and on that cut's variant of a type a site
# (glimgsq, tools/fixture-variants.tsv: the row has the command that writes it) the same walks against `dequant_row`'s products and
# the host's layers. Fixture tier only. One card (any idle one).
# The crate's own lib tests (host only: the pass's reserve arithmetic, the store's marks) run before the build.
gate-gpu-glimmer-body:
    BLOOMERY_MODEL=muse-glimmer ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-glimmer-body && bash tools/gate.sh --oxide --release -p bloomery-gpu-glimmer --lib && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glimmer --release --bin gate_glimmer_body && env -u BLOOMERY_CARD_BUDGET -u BLOOMERY_FIXTURE_MODEL BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glimmer_body'
# --- end glimmer-body ---

# --- glimmer-host ---
# Muse Glimmer's first layers on the host (`--host-layers`, gate_glimmer_host's doc): a ten-layer cut of Meta's Q4_K file
# (tools/ref/glimmer-q4k-cut.py --layers 10, /models/fixtures/glimmer-q4k/) split five and five, against the same file whole on the
# card and mainline llama.cpp's frozen node dumps (refset family lcpp-glimmer). Fixture tier only. One card (any idle one, 12 GB or more).
gate-gpu-glimmer-host:
    BLOOMERY_MODEL=muse-glimmer ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-glimmer-host && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glimmer --release --bin gate_glimmer_host && env -u BLOOMERY_CARD_BUDGET -u BLOOMERY_FIXTURE_MODEL BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glimmer_host'
# --- end glimmer-host ---

# --- glimmer-dflash (round g5) ---------------------------------------------------------------------------------------------------------
# Muse Glimmer's verify of 16 rows behind the session (gate_glimmer_dflash's doc): on the NVFP4 fixture cut, a replay draft that
# proposes the plain run's own ids (one wrong every third pass) decodes the plain run's ids. Meta's DFlash2 draft beside the Q4_K
# target is the real tier's: `gate_glimmer_dflash --target <gguf> --draft <dflash gguf> --prompt-ids <file>`.
gate-gpu-glimmer-dflash:
    BLOOMERY_MODEL=muse-glimmer ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-glimmer-dflash && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glimmer --release --bin gate_glimmer_dflash && env -u BLOOMERY_CARD_BUDGET -u BLOOMERY_FIXTURE_MODEL BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glimmer_dflash && env -u BLOOMERY_CARD_BUDGET -u BLOOMERY_FIXTURE_MODEL BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_glimmer_dflash --prompt-ids tools/ref/data/glimmer/d.full.ids'
# --- end glimmer-dflash ---

# --- ergo-serve (round ergoserve) ---
# The ergo seat of bloomery-serve on the fixture's GGUF twin (gate_ergo_serve's doc): the seat serves its sequences in turns on one card and
# feeds its prompt through the body's batched pass. `--plan` names the default context and prices the pass (`prompt_pass`), and
# under BLOOMERY_PREFILL=steps plans no pass; two slots answer as each does alone (the shared slot clauses). One server as a user starts it loads pinned at the
# context its line named (`pin_main` on, `pinned`), tokenizes an English and a Korean sentence as the file's own vocabulary does,
# renders the file's chat template (one turn, a system turn, a history), answers a chat on /v1/chat/completions and /v1/messages with
# the reasoning split off, keeps a resent answer's held sequence, keeps a prefix cut within the window rings' reach and none below it
# (the slot is reset and the prompt fed again); `generate_ergo` beside the gate answers the server's ids on the same prompts; the body
# opened as the seat opens it answers them too and refuses a rollback past the reach by name; a server under BLOOMERY_PIN_MAIN=0
# leaves its engine thread floating, and one under BLOOMERY_PREFILL=steps serves the pass server's ids. The server is built with the
# seats' release feature list beside `ergo` (its bin requires them: crates/gpu-gates/Cargo.toml). Fixture-only
# (tools/ref/fixture-only.sh): the file is the cut's GGUF twin, which the fixture tier's gguf_model names. One card (any idle one).
# Predicted wall [derived: a cold build over a new remote directory as the sibling serve gates' (every seat's device crate), then
# three server loads, two generate_ergo loads and one in-process load of the 9.1 GB fixture at 1-2 s each from the page cache, and
# about 30 requests at a few ms a step]: under 30 min.
gate-gpu-ergo-serve:
    BLOOMERY_TIER=fixture BLOOMERY_MODEL=ergo ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-ergo-serve && __g=$(. tools/ref/ref-paths.sh && gguf_model) && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint,ergo --release --bin bloomery-serve --bin gate_ergo_serve --bin generate_ergo && D=target/ergo-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ergo_serve --gguf "$__g" --dir $D'
# --- end ergo-serve ---

# --- slots-serve (round slotgate) ---
# The slot clauses of the bloomery-serve seats with no serve gate of their own (gate_slots_serve's doc): `--parallel 2` is planned
# and loaded, and two requests in flight at once answer the ids each answers alone and one slot answers in turn, so a slot switch
# carries every store a step reads. Fixture-only (tools/ref/fixture-only.sh). One card (any idle one). Predicted wall [derived: two
# plan-only starts and two fixture loads, and a first start of the new binary's GPU code ~25 s]: under 3 min after a warm build.
gate-gpu-raon1-slots:
    BLOOMERY_TIER=fixture BLOOMERY_MODEL=raon1 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-raon1-slots && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_slots_serve && D=target/raon1-slots-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=600 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_slots_serve --model raon1 --dir $D'

# Glimmer's two slots run as one pass, whose default rows round otherwise than a step's (gate_glimmer_body holds them to a band):
# the ids are compared under BLOOMERY_SLOT_ROWS=exact. The rows a server runs unset are held by slots_together_own: where a chat's ids
# part from its ids alone, its id is a near tie there.
gate-gpu-glimmer-slots:
    BLOOMERY_TIER=fixture BLOOMERY_MODEL=muse-glimmer ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-glimmer-slots && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint,glimmer --release --bin bloomery-serve --bin gate_slots_serve && D=target/glimmer-slots-gate && rm -rf $D && mkdir -p $D && BLOOMERY_SLOT_ROWS=exact BLOOMERY_GATE_BOUND=600 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_slots_serve --model glimmer --dir $D'
# --- end slots-serve ---

# --- inkling2-model ---
# inkling2 (the Mini and the Small, one program) header gate: the reader's refusals on synthetic headers (a loop that is not
# the fixed loop of whole blocks inside the trunk, a visit disagreeing with its layer's first visit, the two dialects' loop
# keys and stems mixed, a misshapen tensor of either layer kind), the registry, rules and hybrid-plan owners it reads
# through (the placement's per-visit stores are place_hybrid's), the fixture spec's round trip on synthetic sources (both
# cases: the looped map's keys moved with it, the loopless spec's refusal of a looped source), then the descriptions of the
# two files under /models: the looped Mini's and the loopless Small's layer lines, the description row's facts as defaults,
# the keys left unread, the tensors by role and type, the coverage work queue, the layer visits and cache slots and the
# placement's own print (weights once a stored layer, stores once a visit at three depths, the host-routed plan on the gate
# machine), printed. The fixture clause (`hw_inkling2_fixture`) reads the family's planted fixture — the profile names it
# (BLOOMERY_MODEL=inkling2), the fixture tier resolving the same file — and is red until the landing plants it
# (`fixture generate ... /models/fixtures/inkling2`). The lib half runs the synthetic refusals (the master dialect's too,
# whose published headers `cargo test -p bloomery-model --test inkling2_gsq` reads with no file); the test half is the files under /models and, with them (`--include-ignored`), the two
# clauses on the Small's header checked in beside the test (`inkling2_small_*`: it reads as the file does, and it stops at the
# coverage list), which need no file. Headers only, seconds.
gate-inkling2-meta:
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-model --lib -- arch::inkling2 arch::place_hybrid arch::registry arch::rules --nocapture && bash tools/gate.sh --release -p bloomery-model --test inkling2_meta -- --include-ignored --nocapture'

# The official Inkling 2 Mini folder (thinkingmachines/Inkling-2-Mini: ModelOpt `inkling2` parameter groups, NVFP4 experts of layers 0
# to 19, MXFP8 of the coda, BF16 dense) read as the GGUF twin (the profile's UD-Q4_K_XL file): the folder opens, tokenizer included,
# and every tensor the map makes of it is the twin's byte for byte where the twin holds the same type — the NVFP4 stacks with their
# `.scale` an expert and the fused gate·up rows in the file's order, the F32 and BF16 tensors, and in a read that asks for Q8_0 the
# dense projections; a read that keeps BF16 holds each dense tensor two bytes a weight. Host only, no card; BLOOMERY_INK2_OFFICIAL
# names the folder (the gate is deferred by name where it is unset).
gate-inkling2-official:
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/needs-env.sh gate-inkling2-official BLOOMERY_INK2_OFFICIAL && . tools/ref/ref-paths.sh && export BLOOMERY_INK2_GGUF=$MODEL && bash tools/gate.sh --release -p bloomery-model-hf --lib -- --ignored hw_the_official_folder_reads_as_the_served_gguf --nocapture'

# inkling2-moe: Inkling 2's routed block on the card (gate_inkling2_moe's doc): the biased sigmoid router at 128 experts and the
# top 8 (the +1e-20 selected-sum rule, the file's route scale), the fused ffn_gate_up_exps split at upload into gate and up
# stacks sharing the per-expert scale, and the NVFP4 and Q8_0 expert legs under situ at the file's betas, against the oracle
# node dumps of whichever tier this run holds — every set's picks and weights, set a's router ladder and both quant legs'
# whole expert ladder (the raw halves, the situ rows, the down rows, the weighted sum). BLOOMERY_TIER=fixture runs the
# fixture file and its fx_ref_inkling2_* sets; the real tier the Mini's file and ref_inkling2_*.
gate-inkling2-moe:
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_inkling2_moe && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2_moe'

# Inkling 2's whole decode step on one card (gate_inkling2_e2e's doc): the card body's visits of the looped trunk, the message bank at the
# pass edges and the head's mix, one prompt id a step, against the node dumps of whichever tier this run holds (BLOOMERY_TIER=fixture: the
# fixture file and its fx_ref_inkling2_* sets, and the same model as `just fixture-inkling2-llama-cpp` wrote it, to the same bits; the real
# tier: the Mini's file and ref_inkling2_*), the teacher-forced argmax against the
# greedy tables, the captured step's node count against the walk's and the graph against the eager chain.
gate-inkling2-e2e:
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_inkling2_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2_e2e'

# The Inkling 2 Small's real file (UD-Q2_K_XL, six shards) on one card with a share of every layer's routed experts on the card leg and the
# rest on the host tier (gate_inkling2_small's doc): the placement (the plan's split of every layer's experts, pinned: the card leg reads the
# i-quant downs at the expert width 2,304), set d's logits row against the oracle's node dump and the teacher-forced argmax against its greedy
# table; with BLOOMERY_ROUTE_TRACE=<a new directory>, the route trace of the corpus the directory's last word names. Real tier only: the Small's
# quant mix has no fixture, and the gate names its file itself (refset::arch::inkling2::small::MODEL).
# quant mix has no fixture, and the gate names the file itself (refset::arch::inkling2::small::MODEL). Two arms, a load of the file each:
#   `unset` — BLOOMERY_RESIDENCY out of the environment (`env -u`), the Inkling 2 seat's default for its mixed load: the `residency lever`
#     record read back as mid-p0-s1 why=place, the seat's holds on the plan, the residency machine's clauses on that load, and set d's decode
#     on it (it serves);
#   `off` — BLOOMERY_RESIDENCY=off, every expert where the plan placed it: set d's decode on that load. Each arm's word goes through
#     `env`, so a LOAD prefix (a command, not a shell) still sees it.
# LOAD is a command prefix each arm's gate runs under, none by default: the box's parallel rounds pass its RAM lock (one real-model load at a
# time over the host's page cache), `just gate-inkling2-small-host 'flock -w 7200 /root/bloomery-ram.lock'`. The `unset` arm runs under
# BLOOMERY_GATE_BOUND 1800 s. The default 900 cut it off in the floor clauses after the give-back's clause joined them [measured
# 2026-12-07, R3 (commit d6eec79a5): gate_inkling2_small ran 902 s, exit 124, in small_floor_grows_by_demotion's tail]; with the long
# request of small_floor_gives_back shortened the same gate read 798 s [measured, same round], 102 s inside the cut. 1800 is twice the
# default, not a prediction: the bound only cuts a hang, and the gate keeps growing clauses (cache046 give1 adds the poisoned-reset walk).
gate-inkling2-small-host LOAD='':
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/real-only.sh gate-inkling2-small-host && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_inkling2_small && {{LOAD}} env -u BLOOMERY_RESIDENCY BLOOMERY_GATE_BOUND=${BLOOMERY_GATE_BOUND:-1800} BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2_small && {{LOAD}} env BLOOMERY_RESIDENCY=off BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2_small'

# A Unsloth UD file as downloaded (an i-quant fused gate·up stack with its per-expert `.scale` tensor beside it, folded into the blocks' `d`
# at load) against its scale-folded copy (gate_inkling2_fold's doc): both on the card one after the other, the same seeded prompt and
# greedy ids, the same prompt logits row, and each file's prompt pass held to its steps. Real tier only (the gate refuses the fixture tier by
# name); BLOOMERY_INK2_FOLD is `<raw file>,<folded copy>`, and the gate is deferred by name where it is unset.
gate-inkling2-fold:
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/needs-env.sh gate-inkling2-fold BLOOMERY_INK2_FOLD && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_inkling2_fold && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2_fold --raw "${BLOOMERY_INK2_FOLD%%,*}" --folded "${BLOOMERY_INK2_FOLD#*,}"'

# Inkling 2 Mini's UD-IQ3_XXS file under a 12 GB card budget (a 3060's), a share of every layer's routed experts on the card and the rest
# on the host tier (gate_inkling2_mix's doc): the plan's split, then the file's whole-card load and its mixed load on the same seeded
# prompt, the prompt's logits row within a band and the whole card's greedy ids fed to the mixed load within the Gaussian pin; the mixed load's
# prompt as the batched pass over the host tier (forced card, host and mixed picks against the whole card's pass and against the placed
# steps, the host's slot count, a dev pp tok/s print beside the step's). Real tier only;
# the file is the raw one of BLOOMERY_INK2_FOLD (`<raw file>,<folded copy>`), and the gate is deferred by name where it is unset.
gate-inkling2-mix:
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/needs-env.sh gate-inkling2-mix BLOOMERY_INK2_FOLD && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_inkling2_mix && BLOOMERY_CARD_BUDGET=12G BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2_mix --file "${BLOOMERY_INK2_FOLD%%,*}"'

# Inkling 2 Small with a share of every layer's routed experts on the card and the rest on the host tier (gate_inkling2_mix's --placed-only arm: a file
# no card holds whole has no whole-card load, so the mixed load's own stepped prompt is the reference): the plan's split (the card leg reads the
# i-quant downs at the expert width 2,304), the mixed load's prompt pass within the band of its own steps under the card, host and any forced tables, and the
# host tier's batch service computing exactly each table's host slots. Real tier only; the gate names the file itself (refset::arch::inkling2::small::MODEL),
# planned at the gate plan's bytes.
gate-inkling2-mix-small:
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/real-only.sh gate-inkling2-mix-small && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_inkling2_mix && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2_mix --file /data/models/Inkling-2-Small-GGUF/UD-Q2_K_XL/Inkling-2-Small-UD-Q2_K_XL-00001-of-00006.gguf --placed-only'

# The official Inkling 2 Mini folder on the card (gate_inkling2_official's doc): the folder opened in both arms of
# BLOOMERY_INK2_DENSE (bf16: the dense as stored, q8_0: written as Q8_0 at load); the arms' dense types and resident bytes
# apart, and each arm's teacher-forced argmax over the Mini's greedy tables (ref_inkling2_*) within the pin of the Gaussian
# error model, its first 32 greedy ids of set a printed. Real tier only (the folder has no fixture); BLOOMERY_INK2_OFFICIAL
# names the folder (the gate is deferred by name where it is unset). BLOOMERY_INK2_VARLOOP names the variable-loop sibling
# (TML-d24-varloop-research; box.sh hands it to the gate): its clause loads it at its own count and at 3, 2 and 1 passes, the plan lines name the passes and
# the visits, the folder's own count is the 3-pass load byte for byte, and each count's greedy ids and agreement with 3 print
# (the clause is deferred by name where it is unset).
gate-inkling2-official-card:
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/needs-env.sh gate-inkling2-official-card BLOOMERY_INK2_OFFICIAL && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu,checkpoint --release --bin gate_inkling2_official && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2_official --folder "$BLOOMERY_INK2_OFFICIAL"'

# Inkling 2's DSpark draft on the card (gate_inkling2_draft's doc): the common owner over the draft's three layers (the group-3
# block attention over its own context rows), the fused context and the anchor form of the recurrent head, its correction
# folded through the target's Q8_0 output, beside the Mini's file in the target's shadow: per corpus, τ of a width-7
# schedule over the greedy continuation (up to 1024 ids or its end of generation) within 15 % of the reference's. Real
# tier only: the draft is the official folder's (the profile's DSPARK_HF), the prompts the reference tokenizer's ids under
# $BLOOMERY_DATA/inkling2-draft-prompts. Wall [derived: the load under a minute, about thirteen thousand one-id target
# steps and as many appends].
gate-gpu-inkling2-draft:
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-inkling2-draft && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu,dspark-hf --release --bin gate_inkling2_draft && . tools/ref/ref-paths.sh && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2_draft --draft "$DSPARK_HF" --prompts "$BLOOMERY_DATA/inkling2-draft-prompts"'

# Inkling 2's DSpark draft opened from its GGUF (crates/gpu-gates/src/bin/gate_inkling2_draft_gguf.rs): the one dspark-*.gguf beside the
# Mini's file (refset::arch::draft::dspark_beside), its Q8_0 matrices on the card as the file's blocks, against the same draft from the
# official folder (the profile's DSPARK_HF), both on one target load in its shadow. The GGUF's keys state the folder's draft and its
# tensors are the folder's (F32/BF16 bit for bit, Q8_0 within half a code and the scale's rounding); the first proposed id agrees with the
# folder draft's at 98 % or more; per corpus its τ is within 15 % of the reference's. Real tier only: the files and the prompts
# ($BLOOMERY_DATA/inkling2-draft-prompts) are gate-gpu-inkling2-draft's. GGUF names another file of the draft to hold in the same clauses, by
# its full path on the box: the one llama.cpp's converter writes with its tables ready, which a K-quant target takes. Wall [derived: the load
# under a minute, about thirteen thousand one-id target steps, twice as many appends and two proposals a step].
gate-gpu-inkling2-draft-gguf GGUF='':
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-inkling2-draft-gguf && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu,dspark-hf --release --bin gate_inkling2_draft_gguf && . tools/ref/ref-paths.sh && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2_draft_gguf --draft "$DSPARK_HF" --prompts "$BLOOMERY_DATA/inkling2-draft-prompts" {{ if GGUF == "" { "" } else { "--gguf " + GGUF } }}'

# The recall draft on the Inkling 2 seat of bloomery-serve over the Mini's real file (crates/gpu-gates/src/bin/gate_inkling2_recall.rs): one server
# under BLOOMERY_DRAFT=off and one under recall answer three prompts at temperature 0 from an empty cache; the repeating prompt's answer carries
# proposals and the records count a window that kept all eight rows, the short question's answer carries a rejected proposal and the records a window
# that took rows back, and every prompt's ids are the off server's. Real tier only: the fixture's random weights repeat no id, so a recall server
# on it proposes nothing (gate-inkling2-serve holds that case). Wall [derived: two loads under a minute each, three prompts of 256 greedy ids on each].
gate-inkling2-recall:
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/real-only.sh gate-inkling2-recall && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_inkling2_recall && D=target/inkling2-recall-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=600 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2_recall --dir $D'

# --- inkling2-ref (Inkling 2's oracle: the patched PR tree and its node dumps) --------------------------------------------------------
# Inkling 2's oracle tree: llama.cpp PR #32695 at its head 6196d9802 (the naming the Mini's file uses) carrying tools/ref/inkling2-scale.patch —
# upstream master's own a1f422260 ("model : load ffn_gate_up_exps scales", #32657) unedited, which the PR branch lacks: without it the loader
# refuses both the Mini's and the fixture's files at the tensor count. The CPU build (the Hy4-flash oracle tree's backend), in its own directory
# /home/user/llama.cpp-pr32695-scale — the unpatched /home/user/llama.cpp-pr32695 (build-lcpp-pr.sh `build 32695 cpu`) stays at the plain head —
# by the Qwen tree's script (tools/ref/qvis/build-lcpp-qvis.sh) with the pin, tree, sentinel directory, patch and targets by environment; detached,
# pid, log and rc under /root/lcpp-pr32695-scale.
build-inkling2-lcpp:
    BLOOMERY_BOX_ENV='LCPP_BUILD_PIN=6196d9802e0757a5218f16f91d9a6830793ba800 LCPP_BUILD_TREE=/home/user/llama.cpp-pr32695-scale LCPP_BUILD_DIR=/root/lcpp-pr32695-scale LCPP_BUILD_PATCH=tools/ref/inkling2-scale.patch LCPP_BUILD_CPU_ONLY=1 LCPP_BUILD_TARGETS=llama,mtmd,llama-common,llama-completion,llama-tokenize' ./tools/box.sh '[ "$(id -u)" = 0 ] || { echo "build-inkling2-lcpp: this recipe requires root on the box (/root/lcpp-pr32695-scale and /home/user)" >&2; exit 2; }; setsid -f bash tools/ref/qvis/build-lcpp-qvis.sh </dev/null >/dev/null 2>&1'

# inkling2_dump (the shared tools/ref/cb_dump.cpp) linked against that tree, whose tracked changes must be exactly the patch; tools/ref/
# inkling2-dump-build.sh is the call, the binary and its build record land in $BLOOMERY_DATA/bin. No lease: a g++ link of one file, seconds.
inkling2-dump-build:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=60 BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/inkling2-dump-build.sh'

# The Inkling 2 oracle sets (refset family lcpp-inkling2; tools/ref/inkling2-dump.sh has the layout and the taps): the patched PR tree's forward
# pass over the five prompts of tools/ref/data/inkling2 from ONE load, into ref_inkling2_{a..e}, each with 32 greedy tokens; prompt e (1,038 ids)
# is the one past the 1,024 window. BLOOMERY_TIER=fixture dumps the fixture file's twin sets fx_ref_inkling2_{a..e}. Both tiers run under the CPU
# lease and its card (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/inkling2-dump.card', the fixture's inkling2-fx-dump.card); DUMP_DRY=1 in
# that variable prints the dump and stops before the lease. Walls: docs/cards/inkling2-dump.card (the real file, ~41 s) and
# docs/cards/inkling2-fx-dump.card (the fixture, ~19 s).
dump-ref-inkling2:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=90 BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/inkling2-dump.sh'

# The Small's oracle sets (refset family lcpp-inkling2s): the same tree, patch, prompts and taps on the UD-Q2_K_XL file (191 GB, six shards, no loop)
# into ref_inkling2s_{a..e}. DUMP_ONLY="d" and DUMP_SKIP_DONE=1 in BLOOMERY_BOX_ENV run one prompt a call and restart; wall: docs/cards/inkling2s-dump.card.
dump-ref-inkling2s:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=600 BLOOMERY_MODEL=inkling2 ./tools/box.sh 'BLOOMERY_DUMP_BOUND=5400 bash tools/ref/inkling2-dump.sh --small'

# --- end inkling2-ref ---

# --- inkling2-step (Inkling 2's visit pipeline kernels) -------------------------------------------------------------------------------

# Inkling 2's visit pipeline on the card (gate_inkling2_step's doc): the normed block-attention residual mix (the scaled,
# many-query entry beside kimi's raw one), the looped core's message controller and the residual short convolutions (static
# and dynamic taps over the visit's one conv ring), seeded against f64 rules of the PR's `mix`/`control`/`convolve` and the
# whole forced mix-and-controller chain of a pass-1 visit against the fixture's own node dumps (fx_ref_inkling2_a: the norm,
# loop_q_inp, loop_ffn_inp and result_norm rows). The conv's own inputs (the wk/wv rows) are not tapped, so its clauses are
# the seeded ones. Fixture-only (tools/ref/fixture-only.sh): the stages the gate replays read the fixture's taps and weights.
gate-inkling2-step:
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-inkling2-step && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_inkling2_step && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2_step'

# --- end inkling2-step ---

# The raon vocabulary: our ids equal the reference tree's `llama-tokenize` on every case of crates/tokenizer/tests/cases.txt and
# cases-raon.txt, in both parse modes (the pins are tests/raon-ids.tsv, written by crates/tokenizer/tools/raon-oracle.sh from the
# krafton-ai llama.cpp tree whose pre-tokenizer `raon` and NFC normalizer exist there only), and the header's two end tokens end
# generation. The vocabulary only: seconds.
gate-raon1-tokenizer:
    ./tools/box.sh 'BLOOMERY_LLAMA_BPE_GGUF=$BLOOMERY_DATA/vocab-llama-bpe/ggml-vocab-llama-bpe.gguf bash tools/gate.sh --release -p bloomery-tokenizer --lib --test raon -- --include-ignored --nocapture'

# --- end raon-model ---

# --- exaone-moe (K-EXAONE-2.0) ---

# The exaone-moe vocabulary: our ids equal mainline llama-tokenize's on every NFC case of crates/tokenizer/tests/cases.txt and
# cases-exaone.txt, in both parse modes (tests/exaone-ids.tsv), and Hugging Face tokenizers' on the cases that are not NFC
# (tests/exaone-nfc-ids.tsv: the model's tokenizer.json normalizes them, the reference does not), and the header's end tokens end
# generation; both pin files are written by crates/tokenizer/tools/exaone-oracle.sh. The vocabulary only: seconds.
gate-exaone-tokenizer:
    ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-tokenizer --test exaone -- --include-ignored --nocapture'

# K-EXAONE-2.0's metadata gate (crates/model/tests/exaone_meta.rs): the fixture GGUF's header pinned — its identity (the header
# prefix's bytes and sha256), every architecture key, the description layer by layer (the window/rope/act table of the six trunk
# layers, the biased sigmoid router at 256/top-8 with the 2.5 scale, the MTP block in spec.mtp), the plan's own values (the one
# routed width, the one rope, the router instance, the store rows each layer's window counts) and every tensor's name, role, type
# and shape; the reader's refusals beside them in the library tests (arch::flint::exaone_tests: a wrong window array, a
# disagreeing pattern, a clamp under a clampless row, a tensor in a type the stem table does not hold — the Q4_K nextn.eh_proj
# the quantizer's first rules wrote). Headers only: the 8.5 GB payload is not read; seconds.
gate-exaone-meta:
    BLOOMERY_MODEL=exaone-moe ./tools/box.sh 'bash tools/ref/real-only.sh gate-exaone-meta && bash tools/gate.sh --release -p bloomery-model --lib -- arch::flint::exaone_tests --nocapture && bash tools/gate.sh --release -p bloomery-model --test exaone_meta -- --ignored --nocapture'

# K-EXAONE-2.0's whole decode chain of the composed program (gate_exaone_e2e's doc): the dense lead, four routed 256-expert
# top-8 blocks, the head, one prompt id a step, opened through ExaoneBody over the fixture GGUF, against the patched llama.cpp
# tree's node dumps of that file (refset family lcpp-exaone-moe, `just dump-ref-exaone-moe`): the free chain's layer outputs, the
# shared top logprobs, the teacher-forced argmax pin, the head alone on the oracle's own row, and the prompts fed by the prompt
# batch. Real-only (tools/ref/real-only.sh): the family's file is the fixture GGUF itself and its sets are the real tier's, so
# BLOOMERY_TIER=fixture does not run it. One card (any idle one).
gate-gpu-exaone-e2e:
    BLOOMERY_MODEL=exaone-moe ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-exaone-e2e && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features flint --release --bin gate_exaone_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_exaone_e2e'

# K-EXAONE-2.0's prompt batch (gate_exaone_pp's doc): the fixture GGUF's four prompt sets as passes of 8 and 5 rows and as one
# whole-prompt call, each pass's last logits row and argmax bit for bit the decode steps' at that position, the steps after the
# passes and after the whole call the reference's bit for bit, that call's last row within the e2e gate's band of the oracle's,
# and the calls the body does not take refused by name. Real-only, as gate-gpu-exaone-e2e. One card (any idle one).
gate-gpu-exaone-pp:
    BLOOMERY_MODEL=exaone-moe ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-exaone-pp && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features flint --release --bin gate_exaone_pp && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_exaone_pp'

# K-EXAONE-2.0's verify pass of two rows (gate_exaone_verify's doc): the fixture GGUF's pass through the engine's session, row 0
# the token at the position and row 1 a drafted one (accepted or rejected), each row's id and logits bit for bit two decode steps' in
# the captured graph and eager, a commit of one or both rows and the steps after it the plain run's ids and last logits, a lookup
# draft over the pass emitting the plain run's tokens, and on a second load of the file with its MTP layer beside the target the
# window loop emitting the plain run's tokens and the draft proposing the same id at a position whether the target stepped or
# verified to reach it; the plain and the drafted load run again on a plan that holds about a quarter of the routed experts on
# the card and the rest on the host (the pair chain over the host tier), the same four clauses there. The gate runs twice: on the
# Q4_K fixture and on the IQ2_XXS fixture (routed gate and up IQ2_XXS, downs Q4_K: the real second quant's mix, written by
# tools/ref/exaone-iq2-fixture.sh into /models/fixtures/exaoneh-iq2-gguf), the card's and the host tier's IQ2_XXS routed paths
# under the same clauses. Real-only, as gate-gpu-exaone-e2e. One card (any idle one).
gate-gpu-exaone-verify:
    BLOOMERY_MODEL=exaone-moe ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-exaone-verify && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features flint --release --bin gate_exaone_verify && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_exaone_verify && BLOOMERY_REF_MODEL=/models/fixtures/exaoneh-iq2-gguf/exaoneh-iq2-fixture-00001-of-00001.gguf BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_exaone_verify'

# K-EXAONE-2.0's loss tool's walk (gate_exaone_kld's doc): ppl_exaone's write_base on the fixture GGUF over the oracle prompts'
# ids, each record the log-softmax of the row an independent run leaves (the serve seat's own load, a decode step a position), the walk
# run twice writing the same bytes (KLD exactly 0, every top id the same), and over a copy whose logits are moved by +-1 a KLD equal to
# the exact one of the two rows within the band the records' storage derives. The gate runs twice: on the Q4_K fixture and on the
# IQ2_XXS fixture (tools/ref/exaone-iq2-fixture.sh). Real-only, as gate-gpu-exaone-e2e. One card (any idle one).
gate-gpu-exaone-kld:
    BLOOMERY_MODEL=exaone-moe ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-exaone-kld && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features flint --release --bin gate_exaone_kld && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_exaone_kld && BLOOMERY_REF_MODEL=/models/fixtures/exaoneh-iq2-gguf/exaoneh-iq2-fixture-00001-of-00001.gguf BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_exaone_kld'

# K-EXAONE-2.0's loss tool (ppl_exaone's doc): the model BLOOMERY_REF_MODEL names (the first shard; the profile's fixture without it)
# over the first CTX x CHUNKS ids of IDS (one decimal id a line) for each RUN (`CTX[xCHUNKS]=OUT.kld`, one load serves them all),
# written as ik's KL-divergence base files on the box. `kld_diff A.kld B.kld` (build it with `cargo build --release -p
# bloomery-gpu-gates --bin kld_diff`, host only) prints the loss of B against A. On the A6000 alone (a card's lock, not the timing
# lease; no number of it is a timing). The run is bounded at 30 minutes.
exaone-kld IDS +RUNS:
    BLOOMERY_MODEL=exaone-moe BLOOMERY_CARD=a6000 ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features flint --release --bin ppl_exaone && runs=""; for r in {{RUNS}}; do runs="$runs --run $r"; done; BLOOMERY_GATE_BOUND=${BLOOMERY_GATE_BOUND:-1800} bash tools/gpu-gate.sh ppl_exaone --ids {{IDS}} $runs'

# V4.1's loss tool (ppl_ds41's doc): the file BLOOMERY_V41_MODEL names (its first shard; unset, the profile's file; that variable
# alone picks the V4.1 file, gguf::v41) over the ids of an ik base (`--ids-of BASE.kld`) or of a file (`--ids FILE`, one id a line)
# for each `--run CTX[xCHUNKS]=OUT.kld` (one load serves them all), written as ik's KL-divergence base files on the box; `--place`, `--plan-ctx` and `--plan` (the plan
# records alone, no load) as the doc says. `kld_diff A.kld B.kld` (build it with `cargo build --release -p bloomery-gpu-gates --bin
# kld_diff`, host only) prints the loss of B against A. On the A6000 alone (a card's lock and the V4.1 load lock, not the timing
# lease; no number of it is a timing). The run is bounded at 60 minutes (BLOOMERY_GATE_BOUND). Real tier only (the fixture
# tier's file is no file to score).
[group('v41-load')]
ds41-kld +ARGS:
    BLOOMERY_MODEL=deepseek41 BLOOMERY_CARD=a6000 ./tools/box.sh 'bash tools/ref/real-only.sh ds41-kld && export BLOOMERY_GATE_V41_LOAD=1 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features deepseek41 --release --bin ppl_ds41 && BLOOMERY_GATE_BOUND=${BLOOMERY_GATE_BOUND:-3600} bash tools/gpu-gate.sh ppl_ds41 {{ARGS}}'

# Hy4-flash's and Hy4.1-flash's loss tool (ppl_hy4's doc): the file BLOOMERY_REF_MODEL names (its first shard) over the ids of
# `--ids FILE` (one id a line) or of another base (`--ids-of BASE.kld`) for each `--run CTX[xCHUNKS]=OUT.kld`, written as ik's
# KL-divergence base files on the box. `kld_diff A.kld B.kld [--groups N[,N...]]` prints the loss of B against A, and each group of
# chunks beside the whole. The n-gram table is read at random rows for every id, so its shard belongs on an SSD. One card (its gate
# lock, not the timing lease; no number of it is a timing). Real tier only. The run is bounded at 60 minutes (BLOOMERY_GATE_BOUND).
hy4-kld +ARGS:
    BLOOMERY_MODEL=hy_v4_flash ./tools/box.sh 'bash tools/ref/real-only.sh hy4-kld && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features hy4 --release --bin ppl_hy4 --bin kld_diff && BLOOMERY_GATE_BOUND=${BLOOMERY_GATE_BOUND:-3600} BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh ppl_hy4 {{ARGS}}'

# Hy4-flash's importance collection on the fixture (gate_hy4_imatrix's doc): two chunks of 256 ids by the prompt pass and by steps, each
# file's names, counts and sums against the fixture's own weights, and the two files against each other. Fixture-only. One card.
# [predicted wall: two loads of the fixture and 512 steps of a few ms; under a minute after a warm build]
gate-gpu-hy4-imatrix:
    BLOOMERY_MODEL=hy_v4_flash ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-hy4-imatrix && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features hy4 --release --bin gate_hy4_imatrix --bin generate_hy4 && D=target/hy4-imatrix-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_hy4_imatrix --dir $D'

# Hy4-flash's and Hy4.1-flash's importance matrix (generate_hy4's doc): `--imatrix OUT --ids IDS --ctx N` over the file
# BLOOMERY_REF_MODEL names, written every `--save-every K` chunks and taken up again with `--resume`. One card (its gate lock). Real
# tier only. The run is bounded at 60 minutes (BLOOMERY_GATE_BOUND); a collection longer than that goes on with `--resume`.
hy4-imatrix +ARGS:
    BLOOMERY_MODEL=hy_v4_flash ./tools/box.sh 'bash tools/ref/real-only.sh hy4-imatrix && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features hy4 --release --bin generate_hy4 && BLOOMERY_GATE_BOUND=${BLOOMERY_GATE_BOUND:-3600} BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh generate_hy4 {{ARGS}}'

# The verify pass's cost in decode steps (gate_exaone_verify's `--time`): one plain step and one pass of two rows over the plain
# run's own next ids, medians, c_v = pass / step, under the timing lease (tools/ref/time-gate.sh) on the timing card. The model is
# the profile's file, or the real one through BLOOMERY_REF_MODEL (a prediction card in BLOOMERY_BOX_ENV names the run).
time-gpu-exaone-verify:
    BLOOMERY_MODEL=exaone-moe ./tools/box.sh 'bash tools/ref/real-only.sh time-gpu-exaone-verify && {{precheck}} && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features flint --release --bin gate_exaone_verify && bash tools/ref/time-gate.sh gate_exaone_verify --time'

# The exaone-moe seat of bloomery-serve on the fixture GGUF (gate_exaone_serve's doc): the flint seat, the file's router row
# picking K-EXAONE's body. `--parallel 2` is refused by name before any plan; one server at ctx 4096 loads (arch exaone-moe, one
# slot, the trunk's six layers), listens and answers a chat turn with its reasoning split at the model's own <think> tags and its
# turn ending at <|endofturn|>; a request that carries tools is answered with a completion (the template's tool-declare section),
# and one tool call round-trips through the file's own template over a scripted engine; a server under BLOOMERY_DRAFT=mtp on one
# slot answers the same greedy completion as the plain one with the same ids and draft counts of its own, and two slots beside it
# are refused by name; the lever unset drafts too, and with `--parallel 2` serves plain saying why (every other server says off);
# with about a quarter of the routed experts on the card and the rest on the host, two chats that share a
# prefix keep it and the draft joins the second one cut (one id fewer kept than the plain server keeps) and proposes in both,
# under residency off with the plain server's ids bit for bit, under the plan's own residency (the swap machine and its tally
# beside the verify pass) within a near tie, and at the default width chooser; and the seat acts on BLOOMERY_STEP_STATS=1
# (step_stats_acts_on_the_flint_seat: a stat step for each pass with the host tier's counters, none with the lever off, the same
# ids), after the library tests of the statistics' arithmetic (host_stats::: a step's deltas, the node trip mean, the summary and its
# flush). The real tier runs the profile's file (the exaoneh cut's GGUF twin, arch exaone-moe) and every clause. The fixture tier
# runs the flint fixture (BLOOMERY_MODEL=flint: the exaoneh cut folder has no fixture header, so ref-paths.sh refuses it with exit 65):
# its load record names arch flint, and it holds no MTP layer, so the five draft clauses (mtp_serves_the_plain_ids and
# mtp_refuses_two_slots, mtp_survives_a_cut_on_the_host_tier, _with_residency, _at_the_default_width) print `deferred(no MTP
# layer)` by name and run in the real tier only, as does tool_call_round_trips (`deferred(flint fixture)`: the clause scripts the
# K-EXAONE template's call). One card (any idle one).
gate-gpu-exaone-serve:
    M=exaone-moe; if [ "${BLOOMERY_TIER:-}" = fixture ]; then M=flint; fi; BLOOMERY_MODEL=$M ./tools/box.sh 'bash tools/gate.sh --oxide -p bloomery-gpu-gates --release --features gpu --lib -- host_stats:: && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_exaone_serve && D=target/exaone-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=600 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_exaone_serve --dir $D'

# The exaone-moe seat's expert tier card on the two cards (gate_exaone_serve's `--tier`, both cards in view): `--place bp` plans the
# 3090 as the tier beside the A6000's stage and, at a card budget that leaves the stage a part of the fixture GGUF's routed experts,
# holds experts on it (place_bp_follows_the_cards); then three servers answer the same two chats that share a prefix at that budget
# under residency off, the plain and the drafted (BLOOMERY_DRAFT=mtp) ones on `--place bp`, a host-only one on plan (a): the
# drafted ids are the plain tier load's bit for bit and the draft joins the second request one id fewer kept, the tier load's first id
# of each request is the host-only load's and its host serves the picks of the experts left to it, fewer than the host-only load's by
# the ratio of the two plans' host experts (mtp_survives_a_cut_on_the_tier); and a prompt batch (17 ids, past the one id a decode step
# feeds) answers 24 ids over a loopback tier_server on the 3090 alone with the stage on the A6000 alone, the in-process tier's ids
# (node_tier_serves_a_prompt_batch: the batch's host serves the experts the node takes no block of); and a greedy completion over the
# same loopback node under BLOOMERY_STEP_STATS=1 prints a stat step a pass whose node fields are read (step_stats_read_a_node_tier:
# the layers asked, the slots the tier computed, the node layers answered and each layer's request to answer). Real-only, as gate-gpu-exaone-serve (the profile's file is
# the fixture GGUF itself). Both cards in view (BLOOMERY_CARD=both: both gate locks, alone in a batch); the same bins and features as
# gate-gpu-exaone-serve. Wall: the run after a warm build took 76 s with the third clause [measured once, 2026-11-14, A6000 + 3090; 25 s before it; the fourth clause, step_stats_read_a_node_tier, is not timed]; the bound is 600 s.
[group('solo')]
gate-gpu-exaone-twocard:
    BLOOMERY_MODEL=exaone-moe BLOOMERY_CARD=both ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-exaone-twocard && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_exaone_serve && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu,deepseek41,flint,mistrallarge4 --release --bin tier_server && D=target/exaone-twocard-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=600 bash tools/gpu-gate.sh gate_exaone_serve --dir $D --tier'

# --- end exaone-moe ---

# --- kimik3-mla (Kimi K3's gated MLA layer) --------------------------------------------------------------------------------------------

# Kimi K3's gated no-RoPE MLA layer on the card at the layer's shapes (2 and 96 heads, nope 128, 64 unrotated rope lanes beside the
# 512 latent, value 128) against llama.cpp's `build_mla_layer` in f64 (gate_kimi_k3_mla's doc), seeded inputs, no model file: decode at
# 1, 7, 64, 65 and 300 keys, an 8-row pass equal to 8 decode steps, each clause's in-gate separation, the shapes the launches refuse.
# The launches are `latent_gated::attend` and `attend_rows`; the gate adds no kernel.
gate-gpu-kimik3-mla:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_kimi_k3_mla && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_kimi_k3_mla'

# --- end kimik3-mla ---
# --- kimik3-dsa (Kimi K3.1's selected attention) ---------------------------------------------------------------------------------------

# Kimi K3.1's selected attention on the card at the released file's indexer (32 heads of 128, top-k 2048) over a 4096-row cache and the
# gated latent layer at 2 heads, seeded inputs, no model file (gate_kimi_k3_dsa's doc): the index key rows bit for bit, the list the
# exact top-k of the card's scores and the graph's outside the tie band, the selected step bit-identical to the dense one below top-k,
# the selected heads against llama.cpp's `build_dsa_layer` in f64 past it, the faults the launches raise, the shapes they refuse.
# The launches are `arch::kimi_k3`'s `enqueue_keys`, `enqueue_pick` and `latent_gated::attend_sel`; the gate adds no kernel.
gate-gpu-kimik3-dsa:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_kimi_k3_dsa && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_kimi_k3_dsa'

# --- end kimik3-dsa ---
# --- kimik3kda (Kimi K3's KDA layer on the card) ---------------------------------------------------------------------------------------

# Kimi K3's KDA layer through `mixer_kda::enqueue` (the bounded sigmoid decay at -5, the joined q/k/v convs, the full-rank gate, one step
# and a prompt batch) at 2 and 96 heads of 128 against llama.cpp's `build_kda_layer` in f64 (gate_kimi_k3_kda's doc), seeded inputs, no
# model file; the file's numbers a kernel does not tile are refused by name, and the gate's own clause sees a gate mutated to 1.
gate-gpu-kimik3-kda:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_kimi_k3_kda && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_kimi_k3_kda'

# --- end kimik3kda ---
# --- kimik3-tokenizer ---

# Kimi K3's vocabulary: our ids equal mainline `llama-tokenize` on every case of crates/tokenizer/tests/cases.txt and cases-kimik2.txt, in
# both parse modes (the pins are tests/kimik2-ids.tsv, written by crates/tokenizer/tools/kimik2-oracle.sh from the box's llama.cpp-ml4
# tree, whose `kimi-k2` pre-tokenizer is a hand-written splitter), and the header's end tokens end generation. The vocabulary only: seconds.
gate-kimi-k3-tokenizer:
    ./tools/box.sh 'BLOOMERY_LLAMA_BPE_GGUF=$BLOOMERY_DATA/vocab-llama-bpe/ggml-vocab-llama-bpe.gguf bash tools/gate.sh --release -p bloomery-tokenizer --lib --test kimik2 -- --include-ignored --nocapture'

# --- end kimik3-tokenizer ---
# --- kimik3-moe ---

# Kimi K3's MoE block on the card (gate_kimi_k3_moe's doc): the common routed block with its optional stages (a biased sigmoid
# router at 896/16 and 8/2, the latent down and up around the experts, the routed sum's RMS norm, the gated shared stack, situ
# activations, IQ1_S and IQ2_XXS expert rows) at decode and at the P = 8 prefill shape, against a host f64 reference of the
# llama.cpp graph. Fixture tier: the fixture's f1 (IQ2_XXS gate/up, IQ1_S down), f2 (IQ1_S gate/up, IQ2_XXS down) and f3 (all
# IQ1_S) layers, each with its in-gate separations (routed norm out, shared gate at 1) and the named refusals, then one layer at
# the real widths on seeded random tensors (a synthetic GGUF in the temp dir, about 5.8 GB). The tier only changes which
# file the fixture layers come from. Wall [derived]: build 3-5 min cold, the real-width file's write and load about 2 min.
gate-gpu-kimik3-moe:
    BLOOMERY_MODEL=kimi-k3 ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_kimi_k3_moe && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_kimi_k3_moe'

# --- end kimik3-moe ---

# --- kimik3-ref (Kimi K3's oracle: the vendor llama.cpp tree and its node dumps) ---------------------------------------------------------

# Kimi K3 (kimi-k3), the oracle's tree: llama.cpp mainline at 78feec062 (the merge of PR 31376, the commit Mistral Large 4's oracle and the
# kimik2 tokenizer pins are taken from) in /home/user/llama.cpp-kimik3, the same script as the Qwen tree (tools/ref/qvis/build-lcpp-qvis.sh)
# with the pin, tree, sentinel directory and targets by environment, the CPU backend alone and the tools the tokenizer and the smoke run
# (llama-cli, llama-completion, llama-tokenize); detached, pid, log and rc under /root/lcpp-kimik3. The node dumper links this tree's
# libraries (`just build-ref-kimi-k3`).
build-k3-lcpp:
    BLOOMERY_BOX_ENV='LCPP_BUILD_PIN=78feec062d50ec9e8940244cac918ac4480b60cb LCPP_BUILD_TREE=/home/user/llama.cpp-kimik3 LCPP_BUILD_DIR=/root/lcpp-kimik3 LCPP_BUILD_CPU_ONLY=1 LCPP_BUILD_TARGETS=llama,llama-common,llama-cli,llama-completion,llama-tokenize' ./tools/box.sh '[ "$(id -u)" = 0 ] || { echo "build-k3-lcpp: this recipe requires root on the box (/root/lcpp-kimik3 and /home/user); run build-lcpp-qvis.sh directly with writable LCPP_BUILD_DIR and LCPP_BUILD_TREE on a local machine" >&2; exit 2; }; setsid -f bash tools/ref/qvis/build-lcpp-qvis.sh </dev/null >/dev/null 2>&1'

# Kimi K3 oracle: kimik3_dump (the shared tools/ref/cb_dump.cpp) linked against mainline llama.cpp at 78feec062 (CPU, no patch,
# /home/user/llama.cpp-kimik3, whose tracked files must be clean), which this does not rebuild: the tree is built once by
# `just build-k3-lcpp`. tools/ref/kimi-k3-dump-build.sh is the call; the binary and its build record land in $BLOOMERY_DATA/bin.
build-ref-kimi-k3:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=60 BLOOMERY_MODEL=kimi-k3 ./tools/box.sh 'bash tools/ref/kimi-k3-dump-build.sh'

# The Kimi K3 oracle sets (refset family lcpp-kimi-k3; tools/ref/kimi-k3-dump.sh has the layout and the taps): mainline llama.cpp on the
# CPU over the four prompts of tools/ref/data/kimi-k3 (35, 46, 48 and 5 ids, raw text) from one load of the UD-IQ1_S file (594 GB in
# fourteen shards), into $BLOOMERY_DATA/ref_kimik3_{a,b,c,d}: each layer's taps, the last logits row, the top-40 logprobs and 32 greedy
# tokens. The load reads the whole file once through the page cache, then every prompt and token faults in the experts the cache does
# not hold: predicted wall 12-36 min (central 20), bound 90, under the CPU lease and its card
# (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/kimi-k3-dump.card'); DUMP_DRY=1 in that variable prints the dump and stops before the
# lease. BLOOMERY_TIER=fixture dumps the fixture file's twin sets fx_ref_kimik3_{a,b,c,d} in seconds (card docs/cards/kimi-k3-fx-dump.card).
dump-ref-kimi-k3:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=1200 BLOOMERY_MODEL=kimi-k3 ./tools/box.sh 'bash tools/ref/kimi-k3-dump.sh'

# --- end kimik3-ref ---
# --- k31quant (Kimi K3.1 Pro's own low-bit GGUF: strip, imatrix at ctx 2048, quantize, splice) -----------------------------------------

# The quantization tree: a second checkout of mainline llama.cpp at 78feec062 (the K3 oracle's commit) in /home/user/llama.cpp-kimik3-quant,
# CPU only, with llama-imatrix, llama-quantize, llama-tokenize and llama-gguf-split (tools/ref/build-k3-quant-tree.sh, which builds through the same script
# as `just build-k3-lcpp`, refuses a path that would touch the oracle tree and proves the oracle's commit, status and library md5 unchanged);
# synchronous, log and rc under /root/lcpp-kimik3-quant. The timing lease must be free (rc 75).
build-k3-quant-tree:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=900 BLOOMERY_MODEL=kimi-k3 ./tools/box.sh 'bash tools/ref/build-k3-quant-tree.sh'

# The same tree and pin with CUDA (GGML_CUDA=ON, built for the box cards' architecture) in its own build-cuda/ directory and sentinel directory /root/lcpp-kimik3-quant-cuda; `build/`
# and the CPU pipeline's binaries are not touched. `k31-quant.sh imatrix --imatrix-gpu` runs this build's llama-imatrix. Niced; bound 7200 s.
build-k3-quant-tree-cuda:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=2400 BLOOMERY_MODEL=kimi-k3 ./tools/box.sh 'bash tools/ref/build-k3-quant-tree.sh --cuda'

# One step of the K3.1 pipeline (tools/ref/k31-quant.sh has the contract): prepare | imatrix | quantize | splice | upload | all, plan (the
# quantize step's per-class bytes alone), calib (the calibration text alone), or `smoke` (the whole chain on the K3 fixture, flags only).
# `--map tight|trunk-q5|ud` picks the type map, `--type IQ1_S|IQ2_XXS` the routed experts' type. `--dry-run` among the ARGS prints every
# command with its bound and predicted wall (reads headers only, takes no lease). The steps take NO timing lease and NO hold: the runner's
# own lock /root/k31quant/run.lock (rc 75 when held) keeps its steps apart, imatrix and quantize run under nice/ionice, pid files and logs
# (wall and bytes) sit under /root/k31quant and a step whose output is complete is skipped; only `smoke --lease` takes the CPU lease. The
# predicted wall for box.sh is the runner's own (`k31-quant.sh STEP --pred-s`). `--detach` in the ARGS returns at once (poll the pid file
# the runner prints); a bare run waits in the foreground.
k31-quant STEP *ARGS:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S="$(bash tools/ref/k31-quant.sh {{STEP}} --pred-s)" BLOOMERY_MODEL=kimi-k3 ./tools/box.sh 'bash tools/ref/k31-quant.sh {{STEP}} {{ARGS}}'

# --- end k31quant ---
# --- kimik3-body ---

# Kimi K3's decode step on one card (gate_kimi_k3_e2e's doc): the delta and gated latent layers, the dense and latent routed blocks,
# the AttnRes mixes over the banked block inputs and the head, one prompt id a step, opened through GpuModel<Body> over the fixture file,
# against mainline llama.cpp's node dumps of that file (refset family fx-lcpp-kimi-k3, `BLOOMERY_TIER=fixture just dump-ref-kimi-k3`):
# on each of the four prompt sets the free chain's layer outputs, each layer's mixer and feed-forward block alone over the vendor's own
# rows (the router's picks the vendor's), the teacher-forced argmax against the greedy ids and the last logits row; and with no vendor
# the steps deterministic, the graph the eager chain, the AttnRes mix kernel against a host f64 mix (rows = steps, refusals, fault word),
# and `generate_kimi_k3` (built beside the gate, its own process) printing the ids the gate's own steps give from set d's prompt.
# Fixture-only (tools/ref/fixture-only.sh): the real file (594 GB) does not fit one card, so the real tier has no whole-card run (gate-gpu-kimik3-place is the placed load's).
gate-gpu-kimik3-e2e:
    BLOOMERY_MODEL=kimi-k3 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-kimik3-e2e && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_kimi_k3_e2e --bin generate_kimi_k3 && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_kimi_k3_e2e'

# Kimi K3's end-to-end decode CLI (generate_kimi_k3's doc): --tokens a,b,c or --prompt TEXT (raw, no template), -n, --ctx, --place, --mode,
# --plan (the plan's records and nothing loaded). The fixture: BLOOMERY_BOX_ENV='BLOOMERY_TIER=fixture BLOOMERY_GATE_CARD=any'; `--place a`
# on the real file is refused by name past the card's free bytes; `--place bp` (BLOOMERY_CARD=both, one run at a time under a timeout) loads by
# the plan: a plan that leaves experts on the host tier runs them there in the SiTU expert form, and a stage card whose dense trunk alone
# is over the card's free bytes is planned again with the head read on the host. Never a timing run.
# `--score FILE` teacher-forces instead (generate_kimi_k3's header has the format): for every completion position it prints the top-K ids and
# log-probabilities, the completion token's and the extra ids' as JSON lines; `python3 -I tools/ref/k31-eval.py score` reads them against the
# OpenRouter teacher and `ids` writes FILE. FILE sits in the tree, which box.sh syncs:
# `just gen-kimi-k3 --score k31-student-in.tsv --ctx 2048 --place bp > student.jsonl` (BLOOMERY_CARD=both for `bp`). Never a timing run.
gen-kimi-k3 *ARGS:
    BLOOMERY_MODEL=kimi-k3 ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin generate_kimi_k3 && bash tools/gpu-gate.sh generate_kimi_k3 {{ARGS}}'

# --- end kimik3-body ---
# --- kimik3pp ---

# Kimi K3's pass of up to eight rows through the chain (gate_kimi_k3_pp's doc): the delta and gated latent layers' rows, the routed blocks'
# rows and the AttnRes mixes over every row's banked inputs, over the fixture file's prompt sets a, b and c (35, 46 and 48 ids): the
# prompt as passes of eight and of five gives every position's logits row and argmax bit for bit the decode steps', the steps after the
# passes the reference's, `GpuModel::prompt_rows` the last position bit for bit and within the e2e band of the vendor's row, and the shapes
# a pass does not take are refused by name. Fixture-only (tools/ref/fixture-only.sh), as gate-gpu-kimik3-e2e.
gate-gpu-kimik3-pp:
    BLOOMERY_MODEL=kimi-k3 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-kimik3-pp && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_kimi_k3_pp && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_kimi_k3_pp'

# --- end kimik3pp ---
# --- kimik3place ---

# Kimi K3's placed load (gate_kimi_k3_place's doc): the stage card the dense trunk and each routed layer's first experts, the second card the
# expert tier (in process, then served by a loopback tier_server on the 3090 alone), the embedding a host row. On the fixture, under the card
# budget the gate finds by bisection (experts on both cards, none on the host; plans counted at a 4 KiB granule): the placed greedy ids equal the whole-card body's, the eager
# run the graph run's bits, every tier layer is sent a routed slot, the node's tier reads the in-process tier's ids and logits bits; a tier
# reserve of 0, a host layer with no tier expert, a head left off the card whose tensors are not on the host and a node of another family are each refused by name; a plan with a host share loads and its logits rows stay within HOST_REL_BAND of the whole-card row, a head the host reads within HOST_HEAD_REL_BAND of the card's, and
# `generate_kimi_k3 --plan --place bp` prints the placed machine's plan record. Fixture-only (tools/ref/fixture-only.sh): the real file's plan
# leaves experts on the host tier. Both cards (the A6000 the stage, the 3090 the tier and the node). Predicted wall [derived: the e2e gate's
# fixture opens, a few seconds each]: five loads in the gate and four in its children, under 5 min after a warm build.
[group('solo')]
gate-gpu-kimik3-place:
    BLOOMERY_MODEL=kimi-k3 BLOOMERY_CARD=both ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-kimik3-place && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_kimi_k3_place --bin generate_kimi_k3 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu,deepseek41,flint,mistrallarge4 --release --bin tier_server && BLOOMERY_GATE_BOUND=1200 bash tools/gpu-gate.sh gate_kimi_k3_place'

# --- end kimik3place ---
# --- kimik3serve ---

# The Kimi K3 seat of bloomery-serve on the K3 fixture (gate_kimi_k3_serve's doc): the hybrid owner's seat over the placed body, the
# prompt stepped one id at a time. Two slots answer as each does alone (the shared slot clauses, two more loads); the residency lever is `off` unset (why `prefill_steps`) and
# `off` set, and `mid-p0-s1` is refused by name; one server at ctx 4096 loads (arch kimi-k3, one slot, the file's layers), listens and answers
# a chat turn, keeps the prefix a request shares with the slot up to the last prompt call's end (a checkpoint of the delta layers' state and conv
# rings; the first reply wraps the conv ring, and the extended request's ids equal the same request's on an empty slot, cache-off arm where the
# residency lever is `off`); a request that carries `tools` is answered with an error and no completion, and a plain turn after it is answered.
# Fixture-only (tools/ref/fixture-only.sh): the real file's plan needs `--place bp` and the host tier; the reasoning-split and turn-end clauses
# read the model's text and are the real file's (Tag::FileBound). One card (any idle one). Predicted wall [derived: three fixture loads of a few
# seconds each, four plan-only starts, and a first start of the new binary's GPU code ~25 s (the solar2 seat's first-start measure)]: under
# 3 min after a warm build.
gate-gpu-kimik3-serve:
    BLOOMERY_MODEL=kimi-k3 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-kimik3-serve && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_kimi_k3_serve && D=target/kimik3-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=600 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_kimi_k3_serve --dir $D'

# --- end kimik3serve ---
# --- kimik3imatrix ---

# Kimi K3's own importance matrix (generate_kimi_k3 --imatrix, bloomery_gpu::imatrix) on the K3 fixture (gate_kimi_k3_imatrix's doc): two chunks of 512 ids
# of one text; the file opens through the quantizer's reader, a dense weight's count is the rows walked, every routed stack's counts total the same whole
# number of picks per row, and the fused weights stay uncollected. The recipe's `arms` picks the walks: `a` (the whole-card load, the prompt stepped) and
# `bp` (the placed load, --walk pass; BLOOMERY_CARD=both). Fixture-only.
# 2026-11-27: the live comparison moved to `just lab-kimik3-imatrix-ref` below with the reference trees gone (no live reference trees, 2026-11-24): the
# names, counts and in_sum2 clauses against the K3.1 quantization tree's llama-imatrix (the bands PIN(2026-11-07), measured over this text on the
# fixture) and the `quantize` clause. No gate pins K3's collected sums, or its expert counts beyond their total, against llama's now; this gate's
# counts clause pins the rows, the picks per row and the file's reader. Follow-up: freeze llama-imatrix's file over this text and the fixture as a
# stored set and read it back here.
# PIN(2026-11-08): the default runs the `a` arm alone; `bp` is opt-in (`just gate-gpu-kimik3-imatrix a,bp`) until the pass tells
# the tier card's experts from the host's: its collection check reads `Side::hosted` (any expert off the stage card), so the
# window's split (experts on both cards, none on the host; the precondition clause is green) is refused by name.
# [predicted wall: our two chunks stepped ~1 min, the walk and the plan-only start of the `bp` arm ~1 min; under 3 min after a warm build]
[group('solo')]
gate-gpu-kimik3-imatrix arms='a':
    BLOOMERY_MODEL=kimi-k3 BLOOMERY_CARD=both ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-kimik3-imatrix && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_kimi_k3_imatrix --bin generate_kimi_k3 && D=target/kimik3-imatrix-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=1200 bash tools/gpu-gate.sh gate_kimi_k3_imatrix --dir $D --arms {{arms}}'

# gate-gpu-kimik3-imatrix with `--ref`: the live part. Kimi K3's own importance matrix against llama-imatrix's on the K3 fixture (names, counts, in_sum2 within
# the derived bands, and bloomery-quantize over our file writes a set that opens: gate_kimi_k3_imatrix's doc). A lab-* recipe: no landing selects it. Opens
# with one named refusal (tools/ref/need-tree.sh, rc 66) when the K3.1 quantization tree is not there: `just build-k3-quant-tree` builds it. Fixture-only.
# [predicted wall: llama-imatrix 2 chunks on the CPU ~1 min, our two chunks stepped ~1 min, the requantize and the quantize ~1 min; under 6 min after a warm build]
lab-kimik3-imatrix-ref arms='a':
    BLOOMERY_MODEL=kimi-k3 BLOOMERY_CARD=both ./tools/box.sh 'bash tools/ref/fixture-only.sh lab-kimik3-imatrix-ref && . tools/ref/ref-paths.sh && bash tools/ref/need-tree.sh --check lab-kimik3-imatrix-ref K3QUANT "$K3QUANT/build/bin/llama-imatrix" "just build-k3-quant-tree builds the tree" && bash tools/ref/need-tree.sh --check lab-kimik3-imatrix-ref K3QUANT "$K3QUANT/build/bin/llama-quantize" "just build-k3-quant-tree builds the tree" && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_kimi_k3_imatrix --bin generate_kimi_k3 && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-quantize && D=target/kimik3-imatrix-ref && rm -rf $D && mkdir -p $D && K3Q_TREE=$K3QUANT BLOOMERY_GATE_BOUND=1200 bash tools/gpu-gate.sh gate_kimi_k3_imatrix --dir $D --arms {{arms}} --ref'


# --- end kimik3imatrix ---
# --- hy4-tokenizer ---

# Hy4-flash's chat front: the vocabulary (our ids equal the PR tree's `llama-tokenize` on every case of crates/tokenizer/tests/cases.txt and cases-hy4.txt in both
# parse modes, tests/hy4-ids.tsv written by crates/tokenizer/tools/hy4-oracle.sh from llama.cpp PR #32517 at 0a054d0b; the four oracle prompts of
# tools/ref/data/hy4; the template's special tokens are single ids and the end of a turn ends generation) and the chat template and tool calls (crates/serve/tests/hy4.rs:
# the template renders as jinja2 does on 25 cases, with its 22 `str.format` tag calls; the model's `<tool_calls:H>` group of calls reads back to messages under every cut
# of the stream, in named errors when malformed, in `/v1/chat/completions` streamed and not; the calls read back render through the template to the markup they came from).
# The vocabulary clauses read the first shard of the Hy4-flash GGUF from BLOOMERY_REF_MODEL (the model profile exports it; a file of another model is refused by
# name); the serve clauses need no file. No card, no lease. Predicted wall [derived: a vocabulary load ~1 s, 77 + 44 short encodes, 11 serve tests on a mock engine]: under 2 min after a warm build.
gate-hy4-tokenizer:
    BLOOMERY_MODEL=hy_v4_flash ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-tokenizer --test hy4 -- --include-ignored --nocapture && bash tools/gate.sh -p bloomery-serve --test hy4 -- --include-ignored --nocapture'

# --- end hy4-tokenizer ---
# --- hy4-ref (Hy4-flash's oracle: the PR tree and its node dumps) ----------------------------------------------------------------------
# Hy4-flash (hy_v4_flash), the oracle's tree: llama.cpp at the head of PR #32517 (0a054d0b0) in /home/user/llama.cpp-hy4, CPU only, built once
# for the tokenizer's oracle (crates/tokenizer/tools/hy4-oracle.sh); the dumper links its libraries and the tree is not rebuilt for it.
# hy4_dump (the shared tools/ref/cb_dump.cpp) linked against that tree, whose tracked files must be clean; tools/ref/hy4-dump-build.sh is the
# call, the binary and its build record land in $BLOOMERY_DATA/bin. No lease: a g++ link of one file, seconds.
build-ref-hy4:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=60 BLOOMERY_MODEL=hy_v4_flash ./tools/box.sh 'bash tools/ref/hy4-dump-build.sh'

# The Hy4-flash oracle sets (refset family lcpp-hy4; tools/ref/hy4-dump.sh has the layout and the taps): the PR tree's forward pass over the four
# prompts of tools/ref/data/hy4 from ONE load, into ref_hy4_{a,b,c,d}, each with 32 greedy tokens. BLOOMERY_TIER=fixture dumps the fixture
# file's twin sets fx_ref_hy4_{a,b,c,d} in seconds, under the CPU lease and its card
# (BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/hy4-fx-dump.card'); DUMP_DRY=1 in that variable prints the dump and stops before the lease.
# The real file's dump (168 GB) has no card yet: it is written before the first run.
dump-ref-hy4:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=20 BLOOMERY_MODEL=hy_v4_flash ./tools/box.sh 'bash tools/ref/hy4-dump.sh'

# The DFly2.1 draft's host reference (tools/ref/hy4/dfly_ref.py, written from SGLang's definition): a seeded cut of the draft's file, a cut
# target and one block's stages on two cases, into $BLOOMERY_DATA/fx_ref_hy4_dfly_nvfp4. numpy on the CPU for a second: no card, no lease, no
# model file. A set already there is refused.
dump-ref-hy4-dfly:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=5 ./tools/box.sh 'python3 -I tools/ref/hy4/dfly_ref.py fixture "${BLOOMERY_DATA:-/root/bloomery-data}/fx_ref_hy4_dfly_nvfp4"'

# The same reference over the released draft's folder on a seeded target, into $BLOOMERY_DATA/ref_hy4_dfly_nvfp4 (about 8 MB). numpy in f64 over
# the 1.70 GB file, one block an anchor until no id turns on the card's rounding: about 6 min on the workstation, no card, no lease.
dump-ref-hy4-dfly-real FOLDER='/data/models/Hy4.1-flash-DFly2.1':
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=350 ./tools/box.sh 'python3 -I tools/ref/hy4/dfly_ref.py real "${BLOOMERY_DATA:-/root/bloomery-data}/ref_hy4_dfly_nvfp4" {{FOLDER}}'

# --- end hy4-ref ---


# --- hy4-attn (Hy4-flash's attention kernels) -----------------------------------------------------------------------------------------

# Hy4-flash's latent attention on the card at the released file's shapes (32 heads over a DSA layer's dense or selected rows, 64 over
# an SWA layer's 512-row ring, a sink a head, the 576-wide row) against llama.cpp's `build_attention` in f64 over the card's f16 query
# rows (gate_hy4_attn's doc), seeded inputs, no model file: dense below 2,048 keys, a 2,048-row list, the window ring at decode and as a
# staged batch with its commit (also at the fixture's 64-row ring and list), the sink fold with no epsilon, graph replay at any position,
# the 256-a-head output gate, the refusals.
gate-gpu-hy4-attn:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_hy4_attn && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_hy4_attn'

# Hy4-flash's decode step on one card (gate_hy4_e2e's doc): the host embedding into the four streams, the engram sites, the identity
# hyper-connections, the gated latent attention over a sparse layer's k-pool list or a window layer's ring with a sink a head, the dense and
# the latent routed blocks under the gate-first clamp, the head's fold and the head, one prompt id a step, opened through GpuModel<Body> of
# bloomery-gpu-hy4 over the fixture file, against llama.cpp's node dumps of that file (refset family fx-lcpp-hy4): on each of the five
# prompt sets every stage of every layer, the head's fold, the logits row and the routed picks at the last position, and the
# teacher-forced argmax against the greedy ids; with no vendor the graph the eager chain and the tier's gate-first activation.
# Fixture-only (tools/ref/fixture-only.sh): the released file does not fit one card, so the real tier has no whole-card run.
gate-gpu-hy4-e2e:
    BLOOMERY_MODEL=hy_v4_flash ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-hy4-e2e && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features hy4 --release --bin gate_hy4_e2e && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_hy4_e2e'

# Hy4.1-flash's DFly2.1 block draft on one card (gate_hy4_dfly's doc): the fused rows, five layers over the target's own cache rows at its
# listed positions, the head and the seven-slot correction with its confidences, against the f64 host reference's frozen seeded cut
# (refset family seeded-hy4-dfly, `just dump-ref-hy4-dfly`): every stage by its band, the ids, the graph's replay at another position, the store
# rows written, the draft folder's discovery and the refusals. No target model, so the fixture tier only. With `--draft FOLDER`, the
# released draft's folder instead, against its own set (`just dump-ref-hy4-dfly-real`).
gate-gpu-hy4-dfly *ARGS:
    ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-hy4-dfly && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features hy4,dspark-hf --release --bin gate_hy4_dfly && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_hy4_dfly {{ARGS}}'

# Hy4-flash's prompt batch on one card (gate_hy4_pp's doc): a prompt as one pass a layer over every row (the projections and the latent
# routed experts as grouped int8 GEMMs, the sparse layers' selector and the window layers' staged ring over the call's rows) against the
# decode chain over the same ids, on the fixture file. On the five prompt sets (set e at 93 ids) and a 300-id prompt (index ring and
# window ring wrap): each layer's attention (selection and pool scores) and feed-forward block (picks) run alone by the decode chain on
# the batch's own rows, the stores the batch left read by the decode chain, and the batch against the same rule one id a call (every
# stage of every row, the logits and a continuation: bit-identical). Then the geometry invariance up to a 4,200-id prompt at the
# released geometry (4,096 rows a walk, 2,560 a feed-forward unit) and the named refusals. Fixture-only (tools/ref/fixture-only.sh): the
# released file does not fit one card. [predicted wall: ~1,000 single-id walks and ~3,000 decode attention steps of ~1 ms and the
# batches milliseconds; ~25 s after a warm build]
gate-gpu-hy4-pp:
    BLOOMERY_MODEL=hy_v4_flash ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-hy4-pp && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features hy4 --release --bin gate_hy4_pp && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_hy4_pp'

# Hy4-flash's verify (gate_hy4_verify's doc): a pass of 2 to 8 rows against as many decode steps on the fixture file, bit for bit in
# every row's argmax and logits and in every store a later launch reads, and the commit of every accepted count from 1 to the pass's
# rows with 20 steps after it, from positions whose rows wrap the window ring, split a pool and wrap the index ring. On a placed load
# with experts on the card and on the host, the whole-card load, the whole-card load with the pass's second stream opened as on an
# integrated device and with its forks held back, and a load under a residency machine (a band). Negative controls: the
# window ring, the open pool's rows and the engram history each left out of the take-back must be seen. Also passes one after another,
# the lookup draft against plain steps, and the block draft's tap. Fixture-only (tools/ref/fixture-only.sh): the whole-card load.
# [predicted wall: ~170 prompt calls and ~6,000 steps and passes of 1 to 10 ms and six fixture loads; ~80 s after a warm build]
gate-gpu-hy4-verify:
    BLOOMERY_MODEL=hy_v4_flash ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-hy4-verify && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features hy4 --release --bin gate_hy4_verify && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_hy4_verify'

# --- end hy4-attn ---
# --- hy4dsa ---

# Hy4-flash's k-pool selector on the card (`latent::index_key_rms_append`, `latent::index_pool_norm_rope`,
# `kpool::kpool_score_tail`, `qsa::qsa_topk_tail`; gate_hy4_dsa's doc): synthetic clauses at the file's shapes against
# each kernel's host rule (bits) and the exact f64 rule (a derived band), a ring of index rows marched against the dense
# cache, GLM-5.3's score at 32 heads under the identity turn, the fault sites and the launchers' refusals. Reads no
# file: both tiers run it. One card (any idle one). [predicted wall: the f64 rules are ~0.2 G multiply-adds on the
# host and the launches milliseconds; under 1 min after a warm build]
gate-gpu-hy4-dsa:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_hy4_dsa && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_hy4_dsa'

# --- end hy4dsa ---
# --- ling33-meta ---

# A Ling 3.3 file our writer made, read from its header: the vocabulary (our ids equal Hugging Face `tokenizers`' on the 72 cases of
# crates/tokenizer/tests/ling33-ids.tsv, special tokens parsed and not) and the description (a role for every tensor, the delta and latent
# layers, the plan's inputs; crates/model/tests/ling33_meta.rs, which prints the tensors by type). The file is the six-layer cut in IQ3_XXS;
# BLOOMERY_REF_MODEL names another. No card, no lease, no tensor byte: seconds after a warm build.
gate-ling33-meta:
    BLOOMERY_REF_MODEL=${BLOOMERY_REF_MODEL:-/data/models/ling33-cut/ling33-cut-IQ3_XXS.gguf} ./tools/box.sh 'bash tools/gate.sh --release -p bloomery-tokenizer --test ling33 -- --include-ignored --nocapture && bash tools/gate.sh --release -p bloomery-model --test ling33_meta -- --include-ignored --nocapture'

# --- end ling33-meta ---
# --- ling33-kernels ---

# The kernels Ling 3.3 Flash adds, model-less at the file's widths (gate_ling33_kernels' doc): the router whose choice
# keeps 4 of 8 groups of experts, at 512 and at a cut's 64 (`route_body::sigmoid_grouped_*`), the indexer's raw append,
# LayerNorm pool and roped score with the lists over them (`latent::index_key_raw_append`, `latent::index_pool_ln_rope`,
# `kpool::kpool_score_roped`, `qsa::qsa_topk`), the pool and the score again at 262,144 positions, and a KDA layer whose
# forget and gate projections are one site each, from a GGUF with `ssm_a` of the other sign (`linear::kda_sites`). Each
# against its host twin (bits) and an f64 rule (a derived band), with its mutants, fault sites and refusals. Reads no
# file: both tiers run it. One card (any idle one).
gate-gpu-ling33-kernels:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_ling33_kernels && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ling33_kernels'

# --- end ling33-kernels ---
# --- ling33-dspark ---

# Ling 3.3's verify of a block draft's rows (crates/gpu-ling33/src/draft/pass.rs) through the session on two mixes of the
# cut, each with half its experts on the host and with all of them on the card: rows, commits, checkpoints and taps against
# the plain steps, bit for bit (gate_ling33_dspark's doc). The draft is not in it: `gate_ling33_dspark real` runs it
# on the whole file, tools/ref/ling33-dspark-ref.py holds its first block to the publisher's weights, and gate-gpu-ling33-serve-draft
# serves with it. One card (any).
gate-gpu-ling33-dspark:
    python3 tools/ref/ling33-dspark-ref.py --self-test
    BLOOMERY_MODEL=bailingmoe3 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-ling33-dspark && . tools/ref/ref-paths.sh && __g=$(gguf_model) && __r="${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}" && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features ling33 --release --bin gate_ling33_dspark && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ling33_dspark cut "$__g" "$__r/$GGUF_FIXTURE_IQ2"'

# --- end ling33-dspark ---
# --- ling33-slots ---

# Ling 3.3's resident sequences (crates/gpu-ling33/src/slots.rs) on two mixes of the cut, each loaded with half its experts
# on the host, with all of them on the card and under the resident bonus: passes over 2 to 4 slots, prompts between them, a
# slot cut back to a checkpoint and one parked, each against its sequence alone bit for bit, and the slots harness
# (gate_ling33_slots' doc). gate-gpu-ling33-serve holds the seat's --parallel. One card (any).
gate-gpu-ling33-slots:
    BLOOMERY_MODEL=bailingmoe3 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-ling33-slots && . tools/ref/ref-paths.sh && __g=$(gguf_model) && __r="${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}" && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features ling33 --release --bin gate_ling33_slots && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ling33_slots "$__g" "$__r/$GGUF_FIXTURE_IQ2"'

# --- end ling33-slots ---
# --- inkling2attn ---

# Inkling 2's attention path on one card (gate_inkling2_attn's doc): the projection epilogues of a visit — the q channel
# scale and the qk L2 clip, the gainless v RMS, the rel clip, the tau of the global visits, the f16 append — and the
# rel-bias attention over seg_h128's walk at the group of three: the bias tile gathered by key distance with the pad rule,
# the per-row sink as the merge's last partial. Seeded at the Mini's shapes (24/8 heads of 128, window 1024, extent 1024)
# against the exact host rule and an f64 re-dot, then the fixture's node dumps (refset family fx-lcpp-inkling2) — prompt a's
# Qcur/Kcur/Vcur/Rcur/kq_b/kqv_out of a windowed slot replayed as inputs, and prompt e's last occurrence's window-edge rows
# and deep global rows, where the distance map turns over and the pad rule carries.
# Fixture-only (tools/ref/fixture-only.sh): the replays read the fixture's sets, the Mini's attention shapes are the same numbers.
gate-inkling2-attn:
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-inkling2-attn && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_inkling2_attn && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2_attn'

# --- end inkling2attn ---
# --- inkling2-pp (Inkling 2's prompt-pass kernels) -----------------------------------------------------------------------------

# Inkling 2's prompt-pass kernels on the card (gate_inkling2_pp's doc): the rel-bias attention over a pass's rows at the groups
# of three and six (the tensor-core walk against the step kernel at the same rows within its derived band, the ring against the
# plane's bits, the group of six against the group of three, the key-count fault and the refusals) and the loop controller's
# rows form against the step pair's bits. Seeded at the Mini's shapes: it opens no model file, so both tiers run it.
gate-inkling2-pp:
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_inkling2_pp && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2_pp'

# --- end inkling2-pp ---
# --- inkling2-media ---

# Inkling 2's image input on the CUDA text body (gate_inkling2_media's doc): a media prompt call whose spans' rows (seeded bf16,
# no tower) enter the prompt pass after the embedding norm. The stream rows of every position (the media tap) against the spans'
# rows widened (bit for bit: never normed) and against the plain call's rows (the text beside an image), the key and value rows of
# the positions before the first image, the call with no span against the text load's plain call, a second call at a position past
# 0 (the staging rewritten and grown, the absolute positions), the by-name refusals (a text load, a draft, bad spans), and an image
# kept whole or not at all under a rollback and the keep rule. Fixture-only (tools/ref/fixture-only.sh): the fixture is the file
# that holds the whole model on the fixture tier's card room. Wall [measured, RTX 5090, 2026-12-04]: the gate 50 s at the first
# start of a new binary's GPU code and 4 s at the next; a cold build of the gate 4 min 26 s.
gate-inkling2-media:
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-inkling2-media && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_inkling2_media && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2_media'

# --- end inkling2-media ---
# --- inkling2serve ---

# The Inkling 2 seat of bloomery-serve on the Inkling 2 fixture (gate_inkling2_serve's doc): the whole model on one card, the
# prompt fed by the body's prompt rule. `--plan` names the default context; two slots answer as each does alone (the shared slot clauses, two
# more loads); one server loads (arch
# inkling2, one slot, a captured step graph) at the context its line named; the five oracle prompts tokenize to the reference's ids; the chat
# template renders a user turn byte for byte; a chat turn counts the template's ids; a forced call parses into `tool_calls` and none is
# read at `tool_choice: none`; the server's greedy ids equal the body's own for the oracle prompts (the 1,038-id one past the window) and
# the chat turn; a request that shares less than the held sequence re-feeds from an empty model, one that extends it keeps every held
# position; a rollback past the conv ring's reach (8 positions below the written end) and `BLOOMERY_DRAFT=dspark` are refused by
# name. Fixture-only (tools/ref/fixture-only.sh): the real
# Mini is the dev-loop smoke of the round. One card (any idle one). Predicted wall [derived: one server load and one in-process load of the
# fixture, seven plan-only starts, about 40 requests and two 1,038-id prompts at a few ms a step, and a first start of the new binary's GPU
# code ~25 s]: under 4 min after a warm build.
gate-inkling2-serve:
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-inkling2-serve && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_inkling2_serve && D=target/inkling2-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=600 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2_serve --dir $D'

# --- end inkling2serve ---
# --- inkling2vserve ---

# Inkling 2's image input served (gate_inkling2v_serve's doc): the Inkling 2 seat of bloomery-serve under --mmproj on the Mini's real
# file and its real encoder (the profile's /data/models/Inkling-2-Mini-GGUF/mmproj-BF16.gguf). A draft word beside --mmproj stops before any
# plan, the unset word plans the recall draft (a media load takes no DSpark draft); one server under --mmproj 8192 renders the oracle's
# 192 chat ids (ref_inkling2_vis_chatids_i1) for the picture's request, answers it at usage.prompt_tokens 192 three times at temperature 0
# with the shapes named, answers the same count on /v1/messages (count_tokens and the usage's sum), keeps a shared prefix whole (a second
# turn keeps the first prompt, the picture's span with it) and keeps none of another picture's span, drafts its text requests (one `mtp
# width` record a text request) and never an image request. Real-only (tools/ref/real-only.sh): the fixture tier holds no encoder file and
# gate-inkling2-serve stays the seat's text gate there. The pictures are the oracle set's own, read from the tree. One card (any idle
# one). Predicted wall [derived: a warm build of the two bins, one load of the 17.6 GB file and the 0.64 GB encoder, two plan runs, two
# refused starts, about twelve requests of 192 to 500 prompt ids and up to 400 generated ids]: under 8 min after a warm build.
gate-inkling2v-serve:
    BLOOMERY_MODEL=inkling2 ./tools/box.sh 'bash tools/ref/real-only.sh gate-inkling2v-serve && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_inkling2v_serve && D=target/inkling2v-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_BOUND=1200 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2v_serve --dir $D'

# --- end inkling2vserve ---
# --- hy4serve ---

# The Hy4-flash seat of bloomery-serve on the Hy4 fixture (gate_hy4_serve's doc): the hybrid owner's seat over the placed body. `--parallel 2`
# plans two resident slots a slot's context wide; one server at ctx 4096 loads (arch hy-v4-flash, one slot, the file's layers), listens, answers
# a chat turn with its reasoning split at the template's think tags and keeps the prefix a request shares with the slot up to the last prompt
# call's end (a checkpoint of the window rings, the sparse layers' index rings and the engram history; the first reply wraps the fixture's
# window ring, and the extended request's ids equal the same request's on an empty slot); a server of two slots loads
# both, keeps each slot's rows apart (a continuation back on its slot after the other slot ran answers the truth's ids, cached and uncached)
# and answers a request that carries `tools` (the real file's call clause is FileBound); a server at a card budget of the plan's floor plus half
# the experts' bytes loads experts on the card and the host and answers greedy ids over both legs; with the Hy4 projector on /models
# (`--mmproj`, skipped by name without it) a server of one slot answers a chat request holding an image (the fixture keeps the real
# file's width and vocabulary, so the real projector seats against it). Fixture-only (tools/ref/fixture-only.sh): the real file's serve
# is the milestone's hand check. [predicted wall: five fixture loads (the image server's beside the 1 GB projector, its prompt one
# placed pass) and the max-ctx arm's; under 10 min after a warm build]
gate-gpu-hy4-serve:
    BLOOMERY_MODEL=hy_v4_flash ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-hy4-serve && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_hy4_serve && D=target/hy4-serve-gate && rm -rf $D && mkdir -p $D && M=/models/mmproj/AngelSlim--Hy4-flash-GGUF/mmproj-Hy4-flash-bf16.gguf && if test -f $M; then P="--mmproj $M"; else P=""; fi && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_hy4_serve --dir $D $P'

# gate-gpu-hy4-serve's clauses (the image one aside) on the fixture in the form llama.cpp's converter gives a Hy4.1-flash file: an IQ4_NL
# n-gram table, F32 compressor projections loaded as Q8_0 planes, rope sections, no next-token block (the hy_v4_flash-conv profile's hy41
# fixture; `fixture fetch hy41 /models/fixtures/hy41` writes it from the header of Xylolabs' file, nothing else downloaded). The bytes are
# held against the engine itself (one slot against two, pass against steps): no llama.cpp set is dumped from this fixture.
gate-gpu-hy41-serve:
    BLOOMERY_MODEL=hy_v4_flash-conv ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-hy41-serve && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-serve --bin gate_hy4_serve && D=target/hy41-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_hy4_serve --dir $D'

# The narrower Hy4.1-flash set's types on the card: the hy_v4_flash-conv fixture written again by bloomery-quantize under
# tools/quant-rules/hy41-flash-fast.rules (`attn_gate` and the experts Q4_K, the other dense projections Q5_K, the head Q6_K), then
# gate_hy4_pp (each layer's prompt pass, the grouped int8 GEMMs, against the decode chain's gemvs over the same words: two kernel paths
# a type), gate_hy4_verify (a draft's rows bit for bit the step's: the K-quant sites' one launch over several rows,
# which the family's own fixture does not hold) and gate_hy4_serve (the seat, the slots, the tools) over that file. No llama.cpp set is dumped of it, so gate_hy4_e2e's node
# bands, which are of the fixture's own words, do not read it. The joiner that writes the set's shards (tools/gguf-shards.py) runs its
# self-test first. Fixture-only. One card. [predicted wall: the write ~20 s, the three gates
# as gate-gpu-hy4-pp, gate-gpu-hy4-verify and gate-gpu-hy41-serve]
gate-gpu-hy41-fast:
    BLOOMERY_MODEL=hy_v4_flash-conv ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-hy41-fast && python3 tools/gguf-shards.py --self-test && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint --release --bin bloomery-quantize --bin bloomery-serve --bin gate_hy4_pp --bin gate_hy4_verify --bin gate_hy4_serve && D=target/hy41-fast-gate && rm -rf $D && mkdir -p $D && env -u BLOOMERY_CARD_BUDGET target/release/bloomery-quantize --cpu --allow-requantize --tensor-type-file tools/quant-rules/hy41-flash-fast.rules "$BLOOMERY_REF_MODEL" $D/fast.gguf q8_0 && export BLOOMERY_REF_MODEL=$PWD/$D/fast.gguf BLOOMERY_FIXTURE_MODEL=$PWD/$D/fast.gguf && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_hy4_pp && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_hy4_verify && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_hy4_serve --dir $D'

# --- end hy4serve ---
# --- hy4vis (Hy4-flash's image tower) ---
# Hy4-flash image input, the oracle's binary: dump_mtmd (the tower arm) linked against PR #32517's head 0a054d0b0 in /home/user/llama.cpp-hy4
# (the model profile's LCPP, a CPU build with libmtmd and libllama-common; tools/ref/clefvis/build-clefvis.sh, the hy_v4_flash row of
# tools/ref/clefvis/profile.sh) into $BLOOMERY_DATA/bin/dump_mtmd_hy4; CLEFVIS_OUT=<dir> (in BLOOMERY_BOX_ENV) builds into another
# directory for a test. One compile, no card.
build-hy4vis-ref:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=90 BLOOMERY_MODEL=hy_v4_flash ./tools/box.sh 'bash tools/ref/clefvis/build-clefvis.sh'

# Hy4-flash image input (mtmd `hy_v4_flash`), the oracle sets (tools/ref/clefvis/clefvis.sh, the hy_v4_flash seat of profile.sh, images
# tools/ref/clefvis/images-hy4.tsv; refset families in crates/refset/src/arch/hy4/vis.rs): the preprocess (ref_hy4_vis_preproc) and the
# tower's output end, the last block's `layer_out` and `embd` (ref_hy4_vis_taps), into $BLOOMERY_DATA. The oracle tree has no CUDA backend,
# so a set is the CPU run (`--cpu`, the default of this recipe): no card lock, no twin, no lease; the 168 GB text file is read for its
# vocabulary only. [predicted wall, derived: the two images near the 4,096-token limit are ~46 TFLOP of ViT each (27 blocks over ~16,000
# patches, attention two thirds of it), a tapped and a clean pass; under 10 min on 16 threads]
dump-ref-hy4vis *ARGS:
    BLOOMERY_Q_CARD=none BLOOMERY_Q_PRED_S=600 BLOOMERY_MODEL=hy_v4_flash ./tools/box.sh "bash tools/ref/clefvis/clefvis.sh --cpu {{ARGS}}"

# The Hy4-flash image tower on the card (the `hy_v4_flash` mmproj: 27 SigLIP blocks of heads of 72, layer norm, a tanh-GELU MLP with
# biases, a learned 128x128 position table resampled to the grid by HunyuanVL's bilinear rule, an RMS norm, a 2x2 stride-2 convolution
# with an erf GELU, a 1x1 convolution to the text width and a newline row after every grid row) against the Hy4 vision seat's sets
# (ref_hy4_vis_preproc and ref_hy4_vis_taps: PR #32517's mtmd, the last block's `layer_out` and `embd` of ten images; the oracle is a CPU
# build, so there is no card run and no CPU twin). The host preprocess (the Lanczos resize) is held to set A bit for bit; the ViT's output
# and the rows are held to K times the larger of the reference's rounding floor and the network's sensitivity to 1-ulp input noise, the
# adapter teacher-forced on the reference's ViT output, and the newline rows bit for bit. The position rows, block 0 and the adapter are
# held to their host rules op by op on one image (the position rows, norms and epilogues bit for bit, GEMMs inside the accumulation-order
# bound against the file's own matrices, the strided convolution in im2col's order, attention inside its f32 bound, the tanh GELU against
# its rule and the erf GELU inside its bound). Also the card bytes (weights 940,039,680 B, scratch 608,174,080 B at 4,096 tokens), 223
# launches an image, and reuse after the largest image bit for bit. Real file only; the gate lock. [predicted wall: a 1 GB load and ten
# images six encodes each; under 3 min after a warm build]
gate-gpu-hy4v-tower:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-hy4v-tower && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features vision --release --bin gate_hy4v_tower && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_hy4v_tower'

# --- end hy4vis ---

# --- ivis2 ---
# Inkling 2 Mini's image tower on the card (the `inkling2v` mmproj: 23 ViT blocks of heads of 64, LayerNorm with bias, an exact-GELU MLP, a
# class row, a learned 32x32 position table resampled to the grid, 2D RoPE of adjacent pairs, a LayerScale on both residual branches of an f32
# stream, a 2x2 merger and two linear layers) against the inkling2 vision seat's sets (ref_inkling2_vis_taps and its CPU twin: mtmd's 27
# nodes of five images, a CUDA run of llama.cpp mainline). Every node is held to its pin (`band` in the gate: the front nodes 0.003, a block
# output on a line from 0.006 to 0.05, `projected` 0.05, the class row's own 0.0015 at every block output, the least row cosine of `projected`
# 0.98), the controls printed beside it. One image's embedding, norms, GEMMs, scaled residuals, GELUs and merger are held to their host
# rules (the f32 norms and the sums bit for bit, the GEMMs inside the accumulation-order bound). Also the card bytes (weights 639,324,160 B,
# scratch 565,733,632 B at 4,096 tokens, both printed by the first card run, 2026-12-04), 191 launches an image, two eager encodes bit-identical and reuse after the largest
# image bit for bit. Real file only; the gate lock. [predicted wall: a 0.64 GB load and five images, three encodes each; under 3 min after a
# warm build]
gate-gpu-inkling2v-tower:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-inkling2v-tower && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features vision --release --bin gate_inkling2v_tower && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_inkling2v_tower'

# --- end ivis2 ---

# --- ergo4 (round 4 of the Ergo body, appended block) ---
# Amazon Ergo's attention on one card (gate_ergo_attn's doc): the head-128 binding over the cut's GGUF twin
# (/models/fixtures/ergo-gguf/ergo-cut.gguf, the file refset family lcpp-ergo was dumped from) — the fused q|k|v stack cut into
# three stems, the q/k head norms, the NORM-pair turn on the window-512 layers over a 1,024-row ring and the NoPE layer over the
# plane — against mainline llama.cpp's frozen sets a-e: the input norm, the projections, the normed and turned heads, the attention
# rows (an f64 re-dot and the dumped kqv_out, set e past the 512-key edge over three ubatches) and the O projection's post norm.
# Fixture-only: the sets are the cut's twin's, and no real-tier set exists. One card (any idle one).
gate-gpu-ergo-attn:
    BLOOMERY_MODEL=ergo ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-ergo-attn && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features gpu --release --bin gate_ergo_attn && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_ergo_attn'
# --- end ergo4 ---

# --- mistral5-block (round chonk-moecard) ---
# Mistral 5's card blocks (gate_mistral5_block's doc): the wide residual's boundaries, the keyed sigmoid router at 512/10, the
# latent routed experts through the common relu² card leg with the clamped square, the shared expert and the dense sublayer, on a
# three-block stack of seeded weights with a stand-in mixer, against the host reference (model::arch::mistral5) at m = 1, 4 and
# 64 and both residual precisions; the early hand-off clause and the wide boundary at Nano's and Flash's widths; the MoE block
# without a shortcut (the Flash's next-token block), routed from the FFN's normed row. Seeded weights,
# no reference set: no tier. One card (any idle one).
gate-gpu-mistral5-block:
    ./tools/box.sh 'cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistral5 --release --bin gate_mistral5_block && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistral5_block'
# --- end mistral5-block ---

# --- mistral5-lib (round m5dec) ---
# The Mistral 5 crate's host tests (crates/gpu-mistral5, a device-linked crate, so cargo oxide test): the draft window's draws against
# the steps' own, the thresholds that end a window, the listed head's rows, the unset lever words, the bulk pass's sizes. They open no
# card (host group).
[group('canary')]
[group('host')]
gate-gpu-mistral5-lib:
    ./tools/box.sh 'bash tools/gate.sh --oxide -p bloomery-gpu-mistral5 --release --lib'
# --- end mistral5-lib ---

# --- mistral5-body (round chonk-body) ---
# The whole Mistral 5 model on one card (gate_mistral5_body's doc): the cut fixture (/models/fixtures/mistral5-cut, M-M-M*E,
# every expert) loaded whole by bloomery-gpu-mistral5's Body, its prompt pass (p8, p64, p300 as passes of 128 rows) and four
# decode steps against the reference's frozen taps (refset taps-mistral5), free and teacher-forced routes, the captured graph bit
# for bit the eager pass, steps against one pass, the activation path measured on the acts-off taps, and FAIL-first on the
# reference's four mutants and a dropped state carry; once with the dense matrices in eight-bit words, once in six-bit ones (sets
# ref_mistral5_fit6_*) and once in the folder's own. Fixture tier only. One card (any idle one).
gate-gpu-mistral5-body:
    ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-mistral5-body && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistral5,hf --release --bin gate_mistral5_body && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistral5_body'

# The same gate's arm at the Flash's shapes (shared/mistral5_flash.rs): the folder mistral5-flash under the fixture root against the
# host forward run live, its next-token block's drafts, and FAIL-first on the bias space, the query heads and the index heads. The
# folder is a cut of the real one (tools/ref/mistral5/cut.py, whose usage has the command); without it the recipe is deferred by
# name (exit 66) before a build or a lock. Fixture tier only. One card (any idle one).
gate-gpu-mistral5-flash:
    ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-mistral5-flash && { d=${BLOOMERY_FIXTURE_ROOT:-/models/fixtures}/mistral5-flash; [ -f "$d/params.json" ] || { echo "gate-gpu-mistral5-flash: no Flash fixture at $d: tools/ref/mistral5/cut.py writes it from the real folder (its usage has the command); not run (exit 66)" >&2; exit 66; }; } && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistral5,hf --release --bin gate_mistral5_body && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistral5_body flash'

# The Mistral 5 prompt stream's `admit` (gpu-mistral5's body stream) on the cut fixture written as one GGUF file and placed
# half on the host, against the stream off (gate_mistral5_stream's doc). Fixture tier only.
gate-gpu-mistral5-stream:
    ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-mistral5-stream && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistral5,hf --release --bin gate_mistral5_stream && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistral5_stream'

# The whole Mistral 5 Nano (/models/NemoChonk-Nano-95B-A7B-Preview) placed on one card and the host (gate_mistral5_real's doc)
# against the reference's served-path taps over the words the card's load takes (refset taps-mistral5-real-six, set
# ref_mistral5_fit6_real, where the card reads six-bit words, else ref_mistral5_fit_real): free and teacher-forced routes
# over all 72 sublayers, the reference's 15 greedy ids, the captured step against the eager one, split invariance over three
# card shares, and FAIL-first on the reference's mutants and a host tier returning zeros. The gate opens the folder itself:
# its header holds each routed stack in place (MXFP4_ROWS planes the host reads where the folder stores them), its part
# source makes the card's blocks. Then the next-token draft's arm: a load whose plan reserves the block, the block read from
# the draft file tools/ref/mistral5/draft-file.sh writes once ($BLOOMERY_DATA/derived), its depths against ref_mistral5_fit6_mtp
# or ref_mistral5_fit_mtp, its greedy windows against the steps, FAIL-first on its inputs, and p8 over the stored BF16 words
# (ref_mistral5_real) and, beside six-bit words, over the eight-bit ones. Real tier only; one 32 GB card (the 5090).
gate-gpu-mistral5-real:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-mistral5-real && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistral5,hf --release --bin gate_mistral5_real --bin generate_mistral5 && draft=$(bash tools/ref/mistral5/draft-file.sh /models/NemoChonk-Nano-95B-A7B-Preview) && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistral5_real /models/NemoChonk-Nano-95B-A7B-Preview "$draft"'

# A published quantized Mistral 5 Nano file (BLOOMERY_NEMOCHONK_GGUF, its mtp- file beside it) placed on one card and the
# host: gate_mistral5_real's `gguf` arm, the bulk prompt over the file's i-quants against the same load's small passes, the
# drafts off it, the steps after it and the slots its loan gives back. Refused by name (exit 67) with the variable unset.
# Real tier only; one 32 GB card (the 5090).
gate-gpu-mistral5-gguf:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-mistral5-gguf && bash tools/ref/needs-env.sh gate-gpu-mistral5-gguf BLOOMERY_NEMOCHONK_GGUF && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistral5,hf --release --bin gate_mistral5_real && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistral5_real "$BLOOMERY_NEMOCHONK_GGUF" gguf'
# --- end mistral5-body ---

# --- mistral5-vision (round chonk-vision) ---
# Mistral 5 Nano's image input (gate_mistral5_vision's doc) against the reference's frozen taps of four images (refset
# taps-mistral5-vision, set ref_mistral5_vision; the tower's five mutants are the FAIL-first sets): the grid and the placement
# of the image ids, the host preprocessing, the Pixtral tower from the consolidated folder tap by tap, the rows the text model
# reads, the placed model's logits and greedy ids on the four image prompts, and the rows one position late or missing. The
# tower (3.3 GB) loads first and is dropped before the placed model (the card holds one of them), and the folder is written as
# one GGUF in /dev/shm first (58.5 GB of RAM, ~90 s; removed on exit; waited for and retried while other rounds' copies fill the
# tmpfs: tools/ref/shm-split.sh) as gate-gpu-mistral5-real does. Real tier only; the 5090.
gate-gpu-mistral5-vision:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-mistral5-vision && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistral5-chat --release --bin generate_mistral5 --bin gate_mistral5_vision && f=/dev/shm/bloomery-m5vis-$$.gguf && trap "rm -f $f" EXIT && bash tools/ref/shm-split.sh /models/NemoChonk-Nano-95B-A7B-Preview $f && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistral5_vision $f'

# The tower half of the same gate: the host clauses, the tower tap by tap, the rows and the five mutants; no placed model, no
# /dev/shm file, the model phase's clauses unjudged (the run says so). Real tier only; one card.
gate-gpu-mistral5-vision-tower:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-mistral5-vision-tower && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistral5-chat --release --bin gate_mistral5_vision && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistral5_vision --tower-only'

# One picture and a question through Mistral 5 Nano (generate_mistral5_image's doc): the answer's text and the greedy ids. IMAGE
# is a path in the repository tree on the box (a tracked picture, or one copied into the tree); QUESTION takes no single quote.
generate-mistral5-image IMAGE='tools/ref/vision/scenes/photo-toaster.png' QUESTION='Describe this image.' N='160' ARGS='':
    ./tools/box.sh 'bash tools/ref/real-only.sh generate-mistral5-image && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistral5-chat --release --bin generate_mistral5 --bin generate_mistral5_image && f=/dev/shm/bloomery-m5img-$$.gguf && trap "rm -f $f" EXIT && bash tools/ref/shm-split.sh /models/NemoChonk-Nano-95B-A7B-Preview $f && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh generate_mistral5_image -m /models/NemoChonk-Nano-95B-A7B-Preview --split $f --image {{IMAGE}} --question "{{QUESTION}}" -n {{N}} {{ARGS}}'
# gate_mistral5_media: image rows in the whole-card body's prompt pass (the overlay in `Body::enqueue_pass`), on the cut fixture with
# no tower and no oracle: the p300 prompt with two spans across the pass boundaries written as [IMG] ids whose rows are the text
# embedding rows of the ids they replace must give the text prompt's logits bit for bit (prompt and one step); FAIL-first: the rows
# one position late and no rows. Fixture tier only. One card (any idle one).
gate-gpu-mistral5-media:
    ./tools/box.sh 'bash tools/ref/fixture-only.sh gate-gpu-mistral5-media && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features mistral5,hf --release --bin gate_mistral5_media && BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistral5_media'
# --- end mistral5-vision ---
# --- mistral5-serve (round chonk-serve) ---
# The Mistral 5 seat of bloomery-serve on the Nano's folder (gate_mistral5_serve's doc): the body's checkpoint restore bit for bit
# (FAIL-first on a skipped restore), then the seat: the shared serve clauses at the checkpoint cut, the body's greedy ids on
# /completion, a tool call round trip (plain and streamed) and a streamed turn; then the seat drafting by default against
# BLOOMERY_DRAFT=off (shared/mistral5_serve_drafts.rs). Real tier only; one 32 GB card (the 5090). The cap (28 x 196) sits under
# the card experts every plan the gate makes holds (6,720 at ctx 8,192 under a 28 x 240 cap; 6,171 at the shared clauses' largest
# context undrafted, 2026-12-18; PIN(2026-12-18): 5,524 there with the next-token block drafting by default, whose bytes the plan
# reserves on the card, so 28 x 200 was refused), so the gate's in-process body and its servers hold the same card experts.
# Images (round chonk-seatimg, `mistral5-chat` is the prompt of the image clauses): the folder's tower seated by --mmproj as a stage-card
# reserve, one photo chat against the same prompt run in the gate's own process (its own cap, 4,200, under the reserve's plan).
gate-gpu-mistral5-serve:
    ./tools/box.sh 'bash tools/ref/real-only.sh gate-gpu-mistral5-serve && cargo oxide build --arch {{arch}} -- -p bloomery-gpu-gates --features glm5next,clef,vision,mimo2,solar2,minimaxm3,flint,kimik3,hy4,ernie55,mistrallarge4,gemma-embedding2,hf,checkpoint,mistral5,mistral5-chat --release --bin bloomery-serve --bin gate_mistral5_serve && D=target/mistral5-serve-gate && rm -rf $D && mkdir -p $D && BLOOMERY_REF_MODEL=/models/NemoChonk-Nano-95B-A7B-Preview BLOOMERY_CARD_EXPERTS_CAP=5488 BLOOMERY_GATE_BOUND=1800 BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} bash tools/gpu-gate.sh gate_mistral5_serve --dir $D'
# --- end mistral5-serve ---
