#!/usr/bin/env bash
# Dump Ling 3.3 Flash's reference sets: tools/ref/ling33_ref.py (the publisher's modeling_bailing_moe_v3_3.py, CPU f32, eager attention,
# no card) over a checkpoint folder, one dump_ref-format set a prompt under OUT:
#   short    120 ids    every layer's mixer output and residual, the router's picks, each CSA layer's kept pools, the last four
#                       logits, 16 greedy ids
#   mid      600 ids    the same without greedy
#   mid_k64  600 ids    mid's prompt at index_topk 64, so that the selection cuts it
#   mid_c1   600 ids    mid's prompt with every SwiGLU limit of the config replaced by 1, so that the clamp bites
#   long     2,300 ids  past the config's index_topk 2048
#
#   bash tools/ref/ling33-dump.sh FOLDER OUT
#
# The sets are `fx_ref_ling33_<name>` for a `fixture cut` folder and `ref_ling33_<name>` for the publisher's; the refset family is
# crates/refset/src/arch/ling33. Each manifest states the writer (`# build`), the publisher's two files by sha256 (`# code_sha256`), a
# cut's `# fixture` line (refset's, from `refset-check --fixture-line` on the first shard) and the sha256 of config.json, the index and
# every shard (`# file_sha256`). The first line printed is the predicted wall (from the headers alone).
#
# The publisher's two files are read from FOLDER, or from LING33_CODE (a `fixture cut` copies no .py file). Nothing of them is vendored.
# The reference is installed, never vendored, into a venv of LING33_PYTHON (python3.12): torch 2.16.0 (the CPU wheel on Linux),
# numpy, safetensors, einops and transformers 5.12.1 (the publisher config's), under LING33_VENV (default
# ~/.cache/bloomery/ling33-venv-<transformers>). A venv of another transformers is refused by the writer. LING33_THREADS sets the
# torch thread count (default: the cores, at most 16), LING33_SETS `name=tokens[:index_topk[:greedy[:limit]]],...`
# other prompts.
#
# The run takes the machine lease (lease_take: BLOOMERY_LEASE_CARD names the prediction card) and runs under BLOOMERY_DUMP_BOUND
# (3600 s), with CUDA hidden. REF_DUMP_LEASE=0 takes no lease and no bound. Sets are staged under OUT and installed only after every
# one is complete; a set already there is replaced whole. Exit 64 usage, 66 a missing input, 65 a refusal of an input.
set -euo pipefail

TRANSFORMERS=5.12.1
HERE=$(cd "${BASH_SOURCE[0]%/*}/../.." && pwd)
REF=$HERE/tools/ref/ling33_ref.py

[ $# = 2 ] || { echo "usage: bash tools/ref/ling33-dump.sh FOLDER OUT" >&2; exit 64; }
FOLDER=${1%/}
OUT=${2%/}
CODE=${LING33_CODE:-$FOLDER}
[ -f "$FOLDER/model.safetensors.index.json" ] || { echo "ling33-dump.sh: no $FOLDER/model.safetensors.index.json (exit 66)" >&2; exit 66; }
[ -f "$FOLDER/config.json" ] || { echo "ling33-dump.sh: no $FOLDER/config.json (exit 66)" >&2; exit 66; }
[ -f "$CODE/modeling_bailing_moe_v3_3.py" ] ||
  { echo "ling33-dump.sh: no $CODE/modeling_bailing_moe_v3_3.py (LING33_CODE names the publisher's folder; exit 66)" >&2; exit 66; }
[ -f "$REF" ] || { echo "ling33-dump.sh: no $REF (exit 66)" >&2; exit 66; }

PYTHON=${LING33_PYTHON:-python3.12}
command -v "$PYTHON" >/dev/null || { echo "ling33-dump.sh: no $PYTHON (LING33_PYTHON names a Python 3.12; exit 66)" >&2; exit 66; }
VENV=${LING33_VENV:-$HOME/.cache/bloomery/ling33-venv-$TRANSFORMERS}
# The default venv is this script's own: without its ready mark it is rebuilt. A named one is used as it stands.
NEED_VENV=0
[ -x "$VENV/bin/python" ] || NEED_VENV=1
if [ -z "${LING33_VENV:-}" ] && [ ! -f "$VENV/.ling33-ready" ]; then NEED_VENV=1; fi

SETS=()
[ -z "${LING33_SETS:-}" ] || SETS=(--sets "$LING33_SETS")
THREADS=()
[ -z "${LING33_THREADS:-}" ] || THREADS=(--threads "$LING33_THREADS")
MISSING=()
[ "$NEED_VENV" = 0 ] || MISSING=(--venv-missing)

"$PYTHON" -I "$REF" predict --model "$FOLDER" ${SETS[@]+"${SETS[@]}"} ${MISSING[@]+"${MISSING[@]}"}

if [ "$NEED_VENV" = 1 ]; then
  if [ -z "${LING33_VENV:-}" ]; then rm -rf "$VENV"; fi
  echo "[ling33] building the venv $VENV"
  "$PYTHON" -m venv "$VENV"
  "$VENV/bin/python" -m pip install --quiet --upgrade pip
  TORCH_INDEX=()
  [ "$(uname -s)" != Linux ] || TORCH_INDEX=(--index-url https://download.pytorch.org/whl/cpu)
  "$VENV/bin/python" -m pip install --quiet ${TORCH_INDEX[@]+"${TORCH_INDEX[@]}"} torch==2.16.0
  "$VENV/bin/python" -m pip install --quiet numpy==2.3.5 safetensors==0.8.0 einops==0.8.1 "transformers==$TRANSFORMERS"
  touch "$VENV/.ling33-ready"
fi

# A cut's `# fixture` line is refset's: refset-check prints it from the first shard's header.
FIXTURE=()
SHARD=$("$PYTHON" -I "$REF" cut-shard --model "$FOLDER")
if [ -n "$SHARD" ]; then
  (cd "$HERE" && cargo build --release -p bloomery-refset --bin refset-check >&2) ||
    { echo "ling33-dump.sh: cargo build of refset-check failed (exit 65)" >&2; exit 65; }
  LINE=$("${CARGO_TARGET_DIR:-$HERE/target}/release/refset-check" --fixture-line "$SHARD") ||
    { echo "ling33-dump.sh: refset-check --fixture-line refused $SHARD (exit 65)" >&2; exit 65; }
  FIXTURE=(--fixture-line "$LINE")
fi

mkdir -p "$OUT"
STAGE=$OUT/.ling33-staging
if [ -e "$STAGE" ]; then
  echo "ling33-dump.sh: $STAGE exists: remove it by hand if it is yours to drop (exit 64)" >&2
  exit 64
fi
# The sets are moved out of the stage one by one after the whole run, so a stage left at exit is a run that died.
drop_stage() {
  [ -d "$STAGE" ] || return 0
  rm -rf "$STAGE"
  echo "[ling33] removed the incomplete $STAGE" >&2
}
trap drop_stage EXIT

export CUDA_VISIBLE_DEVICES=""
RUN=("$VENV/bin/python" -I "$REF" run --model "$FOLDER" --out "$STAGE" --code "$CODE"
  ${FIXTURE[@]+"${FIXTURE[@]}"} ${SETS[@]+"${SETS[@]}"} ${THREADS[@]+"${THREADS[@]}"})
if [ "${REF_DUMP_LEASE:-1}" = 1 ]; then
  # The witness's read-sectors field names the block device of MODEL.
  # shellcheck disable=SC2034
  MODEL=$FOLDER/config.json
  # WITNESS is read by lease.sh's witness function.
  # shellcheck disable=SC2034
  WITNESS=(head-epoch loadavg pressure-io mem pgmajfault read-sectors lock-holder)
  # shellcheck source=tools/ref/lease.sh
  source "${BASH_SOURCE[0]%/*}/lease.sh"
  lease_take
  witness pre-dump
  lease_bounded "${BLOOMERY_DUMP_BOUND:-3600}" "${RUN[@]}"
  witness post-dump
else
  "${RUN[@]}"
fi

for dir in "$STAGE"/*/; do
  grep -qs '^# complete' "$dir/MANIFEST.tsv" ||
    { echo "ling33-dump.sh: ${dir%/} has no completion trailer: nothing installed (exit 1)" >&2; exit 1; }
done
for dir in "$STAGE"/*/; do
  dir=${dir%/}
  dest=$OUT/${dir##*/}
  rm -rf "$dest.old"
  if [ -d "$dest" ]; then mv "$dest" "$dest.old"; fi
  mv "$dir" "$dest"
  rm -rf "$dest.old"
  echo "installed $dest ($(grep -c '^tensor' "$dest/MANIFEST.tsv") rows)"
done
rmdir "$STAGE"
