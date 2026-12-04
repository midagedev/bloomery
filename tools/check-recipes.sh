#!/usr/bin/env bash
# Fast justfile sanity check (<0.2s, grep + just syntax check only).
# Catches swallowed exit codes (`||` after cargo test / gate.sh), bare cargo test
# inside box.sh, and raw GPU gate lock usage.
set -euo pipefail

JF="$(cd "$(dirname "$0")/.." && pwd)/justfile"

bad=$(grep -nE '(cargo (oxide )?test|tools/gate\.sh).*\|\|' "$JF" || true)
if [ -n "$bad" ]; then
  echo "check-recipes: a test-running recipe line carries '||' — it swallows the exit code:" >&2
  echo "$bad" >&2
  exit 1
fi

raw=$(grep -nE "box\.sh '.*cargo (oxide )?test" "$JF" || true)
if [ -n "$raw" ]; then
  echo "check-recipes: bare 'cargo test' in a box recipe — route it through tools/gate.sh:" >&2
  echo "$raw" >&2
  exit 1
fi

lock=$(grep -nE '^[^#]*bloomery-gate\.lock' "$JF" || true)
if [ -n "$lock" ]; then
  echo "check-recipes: a recipe takes bloomery-gate.lock directly — use tools/gpu-gate.sh:" >&2
  echo "$lock" >&2
  exit 1
fi

if command -v just > /dev/null 2>&1; then
  just --justfile "$JF" --summary > /dev/null
fi

echo "check-recipes: ok"
