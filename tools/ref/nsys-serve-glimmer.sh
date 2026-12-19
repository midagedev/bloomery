#!/usr/bin/env bash
# The two nsys traces of round g3c in one lease hold: Muse Glimmer 1.5's NVFP4 folder, then Meta's Q4_K file, each through
# tools/ref/nsys-serve.sh (its header has the table and the env). The hold's card is the folder's; the Q4_K card's text is printed
# into the log before its trace, as the lease prints the first.
#
#   BLOOMERY_BOX_ENV='BLOOMERY_MODEL=muse-glimmer' tools/box.sh 'tools/ref/lease-hold.sh --card docs/cards/glimmer-g3c-nsys.card -- \
#       bash tools/ref/nsys-serve-glimmer.sh ~/repo/<tree>/target/release/bloomery-serve'
set -uo pipefail
HERE=$(cd "${BASH_SOURCE[0]%/*}" && pwd)
[ $# -eq 1 ] || { echo "usage: nsys-serve-glimmer.sh <bloomery-serve binary>" >&2; exit 64; }
# shellcheck source=tools/ref/ref-paths.sh
source "$HERE/ref-paths.sh"
[ "${MODEL_NAME:-}" = muse-glimmer ] || { echo "nsys-serve-glimmer.sh: BLOOMERY_MODEL=muse-glimmer (the profile is '${MODEL_NAME:-}')" >&2; exit 64; }
gguf=$MODEL
folder=$FOLDER
rc=0
echo "=== trace 1: NVFP4 folder $folder"
BLOOMERY_REF_MODEL=$folder SERVE_ARGS='--model glimmer' PORT=18192 bash "$HERE/nsys-serve.sh" "$1" || rc=$?
echo "=== trace 1 rc=$rc"
echo "=== trace 2: Q4_K file $gguf"
python3 "$HERE/card.py" check "$HERE/../../docs/cards/glimmer-g3c-nsys-gguf.card" || true
cat "$HERE/../../docs/cards/glimmer-g3c-nsys-gguf.card"
BLOOMERY_REF_MODEL=$gguf SERVE_ARGS='--model glimmer' PORT=18193 bash "$HERE/nsys-serve.sh" "$1" || rc=$?
echo "=== trace 2 rc=$rc"
exit "$rc"
