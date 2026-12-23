#!/usr/bin/env bash
# Dump GLM-5.4's reference sets: tools/ref/glm54_ref.py (the Hugging Face forward of transformers PR 52355, CPU f32, eager attention, no
# card) over a checkpoint folder, one dump_ref-format set a prompt under OUT:
#   short    120 ids    every slot's l_out, both gates and exits, each full layer's top-k list, the last four logits, the next-token
#                       layer's step, 16 greedy ids
#   mid      600 ids    the same without greedy
#   mid_k64  600 ids    mid's prompt at index_topk 64, so that the selection cuts it
#   long     2,300 ids  past the config's index_topk 2048
#
#   bash tools/ref/glm54-dump.sh FOLDER OUT
#
# The sets are `fx_ref_glm54_<name>` for a `fixture cut` folder and `ref_glm54_<name>` for the vendor's; the refset family is
# crates/refset/src/arch/glm_loop. Each manifest states the transformers commit (`# transformers`), the writer (`# build`), a cut's
# `# fixture` line (refset's, from `refset-check --fixture-line` on the first shard) and the sha256 of config.json, the index and every
# shard (`# file_sha256`). The first line printed is the predicted wall (from the headers alone).
#
# The reference is installed, never vendored, into a venv of GLM54_PYTHON (python3.12): torch 2.16.0 (the CPU wheel on Linux), numpy,
# safetensors and transformers at the pinned commit, under GLM54_VENV (default ~/.cache/bloomery/glm54-venv-<commit>). A venv whose
# transformers is another commit is refused by the writer. GLM54_THREADS sets the torch thread count (default: the cores, at most 64),
# GLM54_SETS `name=tokens[:index_topk[:greedy]],...` other prompts.
#
# The run takes the machine lease (lease_take: BLOOMERY_LEASE_CARD names the prediction card) and runs under BLOOMERY_DUMP_BOUND
# (7200 s), with CUDA hidden. REF_DUMP_LEASE=0 takes no lease and no bound. Sets are staged under OUT and installed only after every
# one is complete; a set already there is replaced whole. Exit 64 usage, 66 a missing input, 65 a refusal of an input.
set -euo pipefail

TRANSFORMERS_SHA=253bd4a79290501c0b8872347e2ce5a15a237566
HERE=$(cd "${BASH_SOURCE[0]%/*}/../.." && pwd)
REF=$HERE/tools/ref/glm54_ref.py

[ $# = 2 ] || { echo "usage: bash tools/ref/glm54-dump.sh FOLDER OUT" >&2; exit 64; }
FOLDER=${1%/}
OUT=${2%/}
[ -f "$FOLDER/model.safetensors.index.json" ] || { echo "glm54-dump.sh: no $FOLDER/model.safetensors.index.json (exit 66)" >&2; exit 66; }
[ -f "$FOLDER/config.json" ] || { echo "glm54-dump.sh: no $FOLDER/config.json (exit 66)" >&2; exit 66; }
[ -f "$REF" ] || { echo "glm54-dump.sh: no $REF (exit 66)" >&2; exit 66; }

PYTHON=${GLM54_PYTHON:-python3.12}
command -v "$PYTHON" >/dev/null || { echo "glm54-dump.sh: no $PYTHON (GLM54_PYTHON names a Python 3.12; exit 66)" >&2; exit 66; }
VENV=${GLM54_VENV:-$HOME/.cache/bloomery/glm54-venv-${TRANSFORMERS_SHA:0:12}}
# The default venv is this script's own: without its ready mark it is rebuilt. A named one is used as it stands.
NEED_VENV=0
[ -x "$VENV/bin/python" ] || NEED_VENV=1
if [ -z "${GLM54_VENV:-}" ] && [ ! -f "$VENV/.glm54-ready" ]; then NEED_VENV=1; fi

SETS=()
[ -z "${GLM54_SETS:-}" ] || SETS=(--sets "$GLM54_SETS")
THREADS=()
[ -z "${GLM54_THREADS:-}" ] || THREADS=(--threads "$GLM54_THREADS")
MISSING=()
[ "$NEED_VENV" = 0 ] || MISSING=(--venv-missing)

"$PYTHON" -I "$REF" predict --model "$FOLDER" ${SETS[@]+"${SETS[@]}"} ${MISSING[@]+"${MISSING[@]}"}

if [ "$NEED_VENV" = 1 ]; then
  if [ -z "${GLM54_VENV:-}" ]; then rm -rf "$VENV"; fi
  echo "[glm54] building the venv $VENV"
  "$PYTHON" -m venv "$VENV"
  "$VENV/bin/python" -m pip install --quiet --upgrade pip
  TORCH_INDEX=()
  [ "$(uname -s)" != Linux ] || TORCH_INDEX=(--index-url https://download.pytorch.org/whl/cpu)
  "$VENV/bin/python" -m pip install --quiet ${TORCH_INDEX[@]+"${TORCH_INDEX[@]}"} torch==2.16.0
  "$VENV/bin/python" -m pip install --quiet numpy==2.3.5 safetensors==0.8.0 \
    "transformers @ https://github.com/huggingface/transformers/archive/$TRANSFORMERS_SHA.tar.gz"
  touch "$VENV/.glm54-ready"
fi

# A cut's `# fixture` line is refset's: refset-check prints it from the first shard's header.
FIXTURE=()
SHARD=$("$PYTHON" -I "$REF" cut-shard --model "$FOLDER")
if [ -n "$SHARD" ]; then
  (cd "$HERE" && cargo build --release -p bloomery-refset --bin refset-check >&2) ||
    { echo "glm54-dump.sh: cargo build of refset-check failed (exit 65)" >&2; exit 65; }
  LINE=$("${CARGO_TARGET_DIR:-$HERE/target}/release/refset-check" --fixture-line "$SHARD") ||
    { echo "glm54-dump.sh: refset-check --fixture-line refused $SHARD (exit 65)" >&2; exit 65; }
  FIXTURE=(--fixture-line "$LINE")
fi

mkdir -p "$OUT"
STAGE=$OUT/.glm54-staging
if [ -e "$STAGE" ]; then
  echo "glm54-dump.sh: $STAGE exists: remove it by hand if it is yours to drop (exit 64)" >&2
  exit 64
fi
# The sets are moved out of the stage one by one after the whole run, so a stage left at exit is a run that died.
drop_stage() {
  [ -d "$STAGE" ] || return 0
  rm -rf "$STAGE"
  echo "[glm54] removed the incomplete $STAGE" >&2
}
trap drop_stage EXIT

export CUDA_VISIBLE_DEVICES=""
RUN=("$VENV/bin/python" -I "$REF" run --model "$FOLDER" --out "$STAGE"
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
  lease_bounded "${BLOOMERY_DUMP_BOUND:-7200}" "${RUN[@]}"
  witness post-dump
else
  "${RUN[@]}"
fi

for dir in "$STAGE"/*/; do
  grep -qs '^# complete' "$dir/MANIFEST.tsv" ||
    { echo "glm54-dump.sh: ${dir%/} has no completion trailer: nothing installed (exit 1)" >&2; exit 1; }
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
