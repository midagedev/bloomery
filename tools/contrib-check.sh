#!/usr/bin/env bash
# Fast off-box verification: fmt, <0.2s justfile sanity check, the self-tests of tools/verify.py and tools/weekly.py
# (<1s each), the support table against the code (tools/support.py, <0.3s), and pure-crate tests
# in ONE cargo invocation (or diff-scoped with --base REF).
#
#   tools/contrib-check.sh [--tier t0|t1] [--base REF] [--only REGEX] [--skip REGEX]
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 69

say() { printf '%s\n' "$*" >&2; }

OS=$(uname -s)
ARCH=$(uname -m)
HOST_LINUX_X86=0
if [ "$OS" = Linux ] && [ "$ARCH" = x86_64 ]; then HOST_LINUX_X86=1; fi

TIER=t0
BASE=
ONLY=
SKIP=
while [ $# -gt 0 ]; do
  case $1 in
    --tier)
      [ $# -ge 2 ] || { say "contrib-check: --tier takes t0 or t1"; exit 64; }
      TIER=$2; shift 2 ;;
    --tier=*)
      TIER=${1#--tier=}; shift ;;
    --base)
      [ $# -ge 2 ] || { say "contrib-check: --base needs a git ref"; exit 64; }
      BASE=$2; shift 2 ;;
    --only)
      [ $# -ge 2 ] || { say "contrib-check: --only needs a regex"; exit 64; }
      ONLY=$2; shift 2 ;;
    --skip)
      [ $# -ge 2 ] || { say "contrib-check: --skip needs a regex"; exit 64; }
      SKIP=$2; shift 2 ;;
    -h | --help)
      sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *)
      say "contrib-check: unknown argument '$1'"; exit 64 ;;
  esac
done

case $TIER in
  t0 | t1) ;;
  *) say "contrib-check: invalid tier '$TIER' (use t0 or t1)"; exit 64 ;;
esac

command -v python3 > /dev/null || { say "contrib-check: python3 not found"; exit 69; }
command -v rustup > /dev/null || { say "contrib-check: rustup not found"; exit 69; }
CHANNEL=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' rust-toolchain.toml | head -1)
[ -n "$CHANNEL" ] || { say "contrib-check: no channel in rust-toolchain.toml"; exit 69; }
export RUSTUP_TOOLCHAIN=$CHANNEL
TBIN=$(dirname "$(rustup which cargo --toolchain "$CHANNEL")")
export PATH="$TBIN:$PATH"

if [ "$TIER" = t1 ] && [ "$OS" != Linux ]; then
  say "contrib-check: tier t1's host crates run on Linux only; this is $OS, so t0 runs"
  TIER=t0
fi

if [ "$HOST_LINUX_X86" = 1 ] && [ -z "${RUSTFLAGS:-}" ]; then
  export RUSTFLAGS='-C target-cpu=native'
fi

# The pure crates to test, before any step runs: a BASE verify.py refuses ends the run here, and is never an empty list.
if [ -n "$BASE" ]; then
  CRATES=$(python3 tools/verify.py changed "$BASE" --pure) || exit $?
else
  CRATES=$(python3 tools/verify.py pure-crates --names) || exit $?
fi

START=$SECONDS
TOTAL=0
RED=0
REDNAMES=

run_step() {
  local name=$1 cmd=$2 t0=$SECONDS rc=0
  if [ -n "$ONLY" ] && ! [[ $name =~ $ONLY ]]; then
    return 0
  fi
  if [ -n "$SKIP" ] && [[ $name =~ $SKIP ]]; then
    return 0
  fi
  TOTAL=$((TOTAL + 1))
  echo "==> $name"
  bash -c "$cmd" || rc=$?
  echo "$name rc=$rc $((SECONDS - t0))s"
  if [ "$rc" != 0 ]; then
    RED=$((RED + 1))
    REDNAMES="$REDNAMES $name"
  fi
}

run_step fmt "cargo fmt --all -- --check"
run_step check-recipes "bash tools/check-recipes.sh"
run_step verify "python3 tools/verify.py --self-test > /dev/null"
run_step weekly "python3 tools/weekly.py --self-test > /dev/null"
run_step support "python3 tools/support.py check && python3 tools/support.py --self-test > /dev/null"
run_step quality "bash tools/quality.sh --self-test > /dev/null"

if [ -n "$CRATES" ]; then
  # Single cargo invocation compiles shared deps once and runs tests in parallel.
  FLAGS=""
  for c in $CRATES; do FLAGS="$FLAGS -p $c"; done
  # --no-fail-fast: one red binary must not hide the binaries after it.
  run_step pure-tests "cargo test --no-fail-fast$FLAGS"
else
  echo "pure-tests skipped (no pure crate changed vs $BASE)"
fi

if [ "$TIER" = t1 ] && [ "$OS" = Linux ]; then
  run_step host-tests "cargo test --release -p bloomery-model -p bloomery-model-hf -p bloomery-chain -p bloomery-threads"
fi

echo "DONE tier=$TIER total=$TOTAL red=$RED wall=$((SECONDS - START))s${REDNAMES:+ red:$REDNAMES}"
[ "$RED" = 0 ]
