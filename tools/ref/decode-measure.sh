#!/usr/bin/env bash
# 1-4 의 첫 tok/s. 박스 전역 임대 안에서, 행마다 증인을 남기고 잰다.
#
# 같은 자리에서 ik 를 한 번 더 재는 것이 이 스크립트의 절반이다. 우리 숫자만 적으면
# 비교할 것이 없고, 다른 날 다른 조건의 ik 숫자와 나란히 놓으면 그건 비교가 아니라
# 착시다. 둘 다 CPU 전용(-ngl 0, CUDA 숨김), 같은 파일, 같은 임대 안이다.
#
# CUDA 를 숨기는 이유는 오라클 덤프와 같다: 백엔드가 등록돼 있으면 ik 가 -ngl 0 에서도
# 그래프를 쪼갠다(실측 2026-09-19: splits 351 대 1).
set -euo pipefail
# 모델·데이터 디렉터리·ik 트리·llama-bench 기본값(BLOOMERY_REF_MODEL·BLOOMERY_DATA·IK·IKBIN 오버라이드는
# 그대로 받는다)은 빌드 스크립트와 같은 파일이 소유한다.
# shellcheck source=tools/ref/ref-paths.sh
source "${BASH_SOURCE[0]%/*}/ref-paths.sh"
export BLOOMERY_DATA
# The lease and the witness fields.
# shellcheck source=tools/ref/lease.sh
source "${BASH_SOURCE[0]%/*}/lease.sh"
# Another CLI in the bloomery arm (BLOOMERY_DECODE_BIN names its binary): BLOOMERY_DECODE_ARGS is its whole
# argument list, split on whitespace (no quoting), run in place of this runner's own `-m MODEL --tokens T -n N
# [--no-cache]`. A CLI that reads no model flag (a greedy one taking a file and a prompt) then runs under the
# same lease, bound and witness. Every line of its output is stamped with the epoch millisecond the runner read
# it at (`stamp`), so a rate is read off the CLI's own progress lines whatever resolution it prints them at.
# The arm runs on the timing card (tools/ref/timing-card.sh's local mode): the lease names that card, the witness
# opens with the card's lines and an NVRM Xid since the lease fails the arm. Such an arm names its own model, so
# the ik arms (llama-bench on the profile's MODEL) are off and IK_ARMS=1 is refused by name, as are the sweeps,
# which add the model flags; the cache-less arm does not run. One arm is the whole run.
ARGS=${BLOOMERY_DECODE_ARGS:-}
if [ -n "$ARGS" ]; then
  # The timing card: a card in view (tools/box.sh's local mode, BLOOMERY_BOX_CARD=local), else the refusal
  # timing_cards_mode names below.
  # shellcheck disable=SC2034 # the file sourced next reads it
  TIMING_CARDS_RUNNER=1 TIMING_LOCAL_RUNNER=1
  # shellcheck source=tools/ref/timing-card.sh
  source "${BASH_SOURCE[0]%/*}/timing-card.sh"
fi
# 오라클과 프롬프트 파일이 공유하는 id 0 = "The capital of France is". (An ARGS arm reads neither count: its
# argument list names them, and a profile may state no REF_TOKENS.)
if [ -z "$ARGS" ]; then
  TOKENS=${BLOOMERY_DECODE_TOKENS:-$REF_TOKENS}
  N=${BLOOMERY_DECODE_N:-8}
fi
BIN=${BLOOMERY_DECODE_BIN:-$DECODE_BIN}
[ -x "$BIN" ] || { echo "no decode binary at $BIN — run: just build-decode" >&2; exit 2; }
# The reference arms run ik's llama-bench (a live tree no gate reads): IK_ARMS=0 measures bloomery alone, and a missing tree is
# refused by name here, before the lease, never a failed arm after ours was timed. Under BLOOMERY_DECODE_ARGS they are off
# unless asked for.
if [ -n "$ARGS" ]; then IK_ARMS=${IK_ARMS:-0}; else IK_ARMS=${IK_ARMS:-1}; fi
if [ "$IK_ARMS" != 0 ]; then
  if [ -n "$ARGS" ]; then
    echo "decode-measure.sh: IK_ARMS=1 times llama-bench on the profile's MODEL with its own flags, and BLOOMERY_DECODE_ARGS names a binary with another's: leave IK_ARMS unset or 0 (exit 64)" >&2
    exit 64
  fi
  # shellcheck source=tools/ref/need-tree.sh
  source "${BASH_SOURCE[0]%/*}/need-tree.sh"
  need_tree --rc 2 decode-measure.sh IKBIN "$IKBIN" "ik's llama-bench; IK_ARMS=0 measures bloomery alone"
fi
if [ -n "$ARGS" ]; then
  if [ -n "${SWEEP:-}" ] || [ -n "${SPINS:-}" ]; then
    echo "decode-measure.sh: SWEEP and SPINS add -m, --tokens and -n to the binary's line, and a binary run through BLOOMERY_DECODE_ARGS reads no such flag: unset them (exit 64)" >&2
    exit 64
  fi
  timing_cards_mode || exit $?
fi

# The thread count changes the result, so the witness carries it: without it, a row from another
# day could not say what differed.
WITNESS=(head loadavg pressure-cpu pressure-io threads model gpus lock-holder busiest)
if [ -n "$ARGS" ]; then
  # An ARGS arm: the timing card's lines open each block (`card`), and the memory it pages through is read.
  # shellcheck disable=SC2034 # the witness function reads it (lease.sh)
  WITNESS=(head-open indent card busiest loadavg pressure-cpu pressure-io threads model mem pgmajfault lock-holder)
fi

# stamp: every line with the epoch milliseconds it was read at, tab-separated; a last line with no newline is
# kept. tools/ref/dma-dram-share.sh's helper: a second copy, that file defining it for its own run.
stamp() {
  local line
  while IFS= read -r line || [ -n "$line" ]; do
    printf '%s\t%s\n' "$((${EPOCHREALTIME/./} / 1000))" "$line"
  done
}

if [ -n "$ARGS" ]; then
  # stamp's clock: bash 5's. A shell without it would lose every stamped line, so it is refused before the lease.
  if [ -z "${EPOCHREALTIME:-}" ]; then
    echo "decode-measure.sh: this shell ($BASH_VERSION) has no EPOCHREALTIME, and an arm through BLOOMERY_DECODE_ARGS stamps its lines with it: bash 5 (exit 64)" >&2
    exit 64
  fi
  assert_fresh_binary "$BIN" || exit $?
  timing_cards_before_lease
fi
lease_take

if [ -n "$ARGS" ]; then
  timing_cards_start
  read -r -a arm <<< "$ARGS"
  echo "[arm] $BIN $ARGS"
  witness pre-bloomery
  # BLOOMERY_DECODE_ARGS is this runner's, not a lever registry row: a bloomery binary refuses every BLOOMERY_ name
  # of its environment that no row names (`generate_ergo: BLOOMERY_DECODE_ARGS=… is refused: no row of the lever
  # registry names it`), so the arm runs without it.
  # The CPU contention guard the depth runners read between arms: a build of another round beside the timed arm puts
  # ` [cpu-busy]` on the row's line (lease.sh, guard_cpu).
  guard_cpu pre-bloomery
  lease_filter "$LEASE_ARM_BOUND" stdout /dev/stdout stamp -- env -u BLOOMERY_DECODE_ARGS "$BIN" "${arm[@]}"
  guard_cpu post-bloomery
  echo "[row] $BIN$CPU_BUSY_TAG"
  witness post-bloomery
  timing_cards_arm || { echo "decode-measure.sh: the arm fails its timing-card check: $TWOCARD_WHY" >&2; exit 1; }
  exit 0
fi

witness pre-bloomery
lease_bounded "$LEASE_ARM_BOUND" "$BIN" -m "$MODEL" --tokens "$TOKENS" -n "$N"
witness post-bloomery

# 캐시 없는 옛 경로를 같은 임대 안에서 한 번 더 잰다. 다른 날 다른 조건의 숫자와
# 비교하면 그건 비교가 아니다 — 캐시가 얼마를 가져갔는지는 같은 분에 재야 말이 된다.
# tests/kv.rs 가 두 경로의 로짓이 모든 분할에서 비트 동일함을 못박고 있으므로,
# 여기서 갈리는 것은 시간뿐이다.
if [ "${NOCACHE:-1}" != 0 ]; then
  echo
  echo "=== 같은 프롬프트, 캐시 없는 경로 ==="
  witness pre-nocache
  lease_bounded "$LEASE_ARM_BOUND" "$BIN" -m "$MODEL" --tokens "$TOKENS" -n "$N" --no-cache
  witness post-nocache
fi

# 스레드 스윕. https://github.com/midagedev/rig-log/blob/main/docs/bloomery/plan.md가 "스레드 수는 재서 정한다"고 쓴 그 측정이고, 이 티어가
# 대역폭 바운드가 되는 지점이 어디인지가 답이다 — SMT 64가 32보다 나을 이유는
# 미리 없고 ik는 26.7코어를 썼다. 한 임대 안에서 연달아 돌려야 비교가 된다.
# tests/mt.rs가 스레드 수와 로짓이 무관함을 비트로 못박고 있으므로 갈리는 것은 시간뿐이다.
if [ -n "${SWEEP:-}" ]; then
  echo
  echo "=== 스레드 스윕 ==="
  # export, not a command prefix. 2026-09-19 첫 스윕이 접두 할당으로 넘겼는데
  # witness 는 별도 호출이라 바깥의 (비어 있는) 값을 읽어, 다섯 행 전부가
  # `BLOOMERY_THREADS=<default>` 증인을 달고 나왔다 — 숫자는 맞았고 증인만 거짓이었다.
  # 증인이 재현의 전부인 행에서는 그게 숫자가 틀린 것과 같다.
  for th in $SWEEP; do
    export BLOOMERY_THREADS=$th
    witness "pre-threads$th"
    rc=0
    lease_capture "$LEASE_ARM_BOUND" "$BIN" -m "$MODEL" --tokens "$TOKENS" -n "$N" || rc=$?
    grep -E "^derived|decode steps in|per step" "$LEASE_OUT_FILE" || rc=$?
    [ "$rc" -eq 0 ] || exit "$rc"
    witness "post-threads$th"
    unset BLOOMERY_THREADS
  done
fi

# 스핀 스윕(MUL-23). 스레드 수는 고정(기본 32)이고 BLOOMERY_SPIN만 바꾼다 —
# 워커가 matmul_q 호출 사이에 파킹하는지(디스패치마다 futex 웨이크) 아니면
# 스핀 예산 안에 머무는지가 오케스트레이션 비용의 첫 갈림길이다. 스레드 스윕과
# 같은 임대·같은 증인 규약, export로 넘기는 것도 같은 이유다(위 주석 참조).
if [ -n "${SPINS:-}" ]; then
  echo
  echo "=== 스핀 스윕 (스레드 고정: ${BLOOMERY_THREADS:-<default>}) ==="
  for sp in $SPINS; do
    export BLOOMERY_SPIN=$sp
    witness "pre-spin$sp"
    rc=0
    lease_capture "$LEASE_ARM_BOUND" "$BIN" -m "$MODEL" --tokens "$TOKENS" -n "$N" || rc=$?
    grep -E "^derived|decode steps in|per step" "$LEASE_OUT_FILE" || rc=$?
    [ "$rc" -eq 0 ] || exit "$rc"
    witness "post-spin$sp"
    unset BLOOMERY_SPIN
  done
fi

if [ "$IK_ARMS" != 0 ]; then
  echo
  echo "=== ik_llama.cpp, same file, same lease, CPU only ==="
  witness pre-ik
  lease_bounded "$LEASE_ARM_BOUND" env CUDA_VISIBLE_DEVICES= "$IKBIN" -m "$MODEL" -ngl 0 -t 32 -p 0 -n "$N" -r 2
  witness post-ik

  # 기본 플래그의 ik는 ik의 천장이 아니다. 2026-09-21에 같은 임대에서 다섯 조합을 쟀고
  # (기본 82.66 / -fmoe 82.22 / -rtr 83.77 / -fmoe -rtr 84.03 / 아래 조합 84.55 tok/s)
  # 가장 빠른 조합을 같은 임대 안에서 한 번 더 잰다 — "넘었다"는 말은 이 행을 상대로만 한다.
  echo
  echo "=== ik_llama.cpp, fastest measured flags ($IK_BEST_FLAGS) ==="
  witness pre-ik-best
  # shellcheck disable=SC2086
  lease_bounded "$LEASE_ARM_BOUND" env CUDA_VISIBLE_DEVICES= "$IKBIN" -m "$MODEL" -ngl 0 -t 32 -p 0 -n "$N" -r 2 $IK_BEST_FLAGS
  witness post-ik-best
else
  echo
  echo "=== ik_llama.cpp arms: off (IK_ARMS=0); no reference row in this lease ==="
fi
