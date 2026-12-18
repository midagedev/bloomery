#!/usr/bin/env bash
# The next-token block of a Mistral 5 checkpoint folder as one GGUF file (`generate_mistral5 --write-draft`), the draft file
# gate_mistral5_real's draft arm loads (`Body::arm_draft` reads a GGUF; a folder's part source loads only by a plan). Prints
# the file's path, writing it first when it is not there:
#
#   bash tools/ref/mistral5/draft-file.sh <checkpoint folder>
#
# The file is $BLOOMERY_DATA/derived/<folder name>.draft.gguf (default /root/bloomery-data), written whole under a temporary
# name and moved in place, so a run that dies leaves no file a later run takes for whole. It needs
# target/release/generate_mistral5 (the recipe builds it). Exit codes: 64 usage, 66 no generate_mistral5 binary, the
# writer's own when it fails.
set -euo pipefail
if [ $# != 1 ]; then
  echo "draft-file.sh: usage: bash tools/ref/mistral5/draft-file.sh <checkpoint folder>" >&2
  exit 64
fi
model=$1
out="${BLOOMERY_DATA:-/root/bloomery-data}/derived/$(basename "$model").draft.gguf"
if [ ! -f "$out" ]; then
  bin=target/release/generate_mistral5
  if [ ! -x "$bin" ]; then
    echo "draft-file.sh: $bin is not built (cargo oxide build -- -p bloomery-gpu-gates --features mistral5,hf --release --bin generate_mistral5) (exit 66)" >&2
    exit 66
  fi
  mkdir -p "$(dirname "$out")"
  "$bin" -m "$model" --write-draft "$out.partial.$$" >&2
  mv "$out.partial.$$" "$out"
fi
echo "$out"
