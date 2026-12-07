#!/usr/bin/env bash
# The give-back phase probe (tools/ref/giveback-phases.py) as a gate-lock run: copied to target/release/giveback-phases it is
# run by `bash tools/gpu-gate.sh giveback-phases ARGS`, which holds the card's gate lock, bounds it, and links the sibling
# bloomery-serve beside it in the run-private directory. GIVEBACK_PHASES_ROOT is the tree's root (where tools/ref lives).
#   cp tools/ref/giveback-phases.sh target/release/giveback-phases &&
#   GIVEBACK_PHASES_ROOT=$PWD bash tools/gpu-gate.sh giveback-phases --model FILE --ids CORPUS.ids [--ctx N] [--long A,B]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=${GIVEBACK_PHASES_ROOT:?GIVEBACK_PHASES_ROOT is unset: the tree root that holds tools/ref/giveback-phases.py}
exec python3 -I "$root/tools/ref/giveback-phases.py" --bin "$here/bloomery-serve" "$@"
