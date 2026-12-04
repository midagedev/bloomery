#!/usr/bin/env bash
# Fast local static check on macOS (seconds, not minutes):
#   1. cargo fmt --check (pinned toolchain)
#   2. bash tools/check-recipes.sh (<0.2s)
#   3. cargo test for changed pure crates (single cargo invocation)
#
#   tools/mac-static.sh [BASE|--full]
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE"

BASE="origin/main"
FULL=0
while [ $# -gt 0 ]; do
  case $1 in
    --full) FULL=1; shift ;;
    --fresh) shift ;; # accepted for backward compatibility
    --checks)
      exec bash "$HERE/tools/check-recipes.sh" ;;
    *) BASE=$1; shift ;;
  esac
done

START=$SECONDS
echo "==> fmt-check"
bash "$HERE/tools/mac-check.sh" fmt-check

echo "==> check-recipes"
bash "$HERE/tools/check-recipes.sh"

if [ "$FULL" = 1 ]; then
  CRATES=$(python3 "$HERE/tools/verify.py" pure-crates --names)
else
  CRATES=$(python3 "$HERE/tools/verify.py" changed "$BASE" --pure)
fi

if [ -n "$CRATES" ]; then
  echo "==> pure-tests ($CRATES)"
  CHANNEL=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' rust-toolchain.toml | head -1)
  HOST="aarch64-apple-darwin"
  [ "$(uname -m)" = "x86_64" ] && HOST="x86_64-apple-darwin"
  TC="$HOME/.rustup/toolchains/$CHANNEL-$HOST/bin"
  FLAGS=()
  for c in $CRATES; do FLAGS+=(-p "$c"); done
  "$TC/cargo" test "${FLAGS[@]}"
else
  echo "==> pure-tests skipped (no pure crate changed vs $BASE)"
fi

echo "mac-static: ok in $((SECONDS - START))s"
