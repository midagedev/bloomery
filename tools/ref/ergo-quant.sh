#!/usr/bin/env bash
# ergo-quant.sh — Amazon Ergo's GGUFs written from the bootstrap set through bloomery-quantize (docs/quantize.md) under the card's gate lock:
# plan | quantize | verify. The routed stacks take the types of the rules file ERGOQ_RULES names, and every other tensor stays as the
# bootstrap set holds it. The default rules are the 1.8 bpw set's (IQ1_S with IQ2_XXS on up 1-31 and down 1-30,
# tools/quant-rules/ergo-1p8bpw.rules); tools/quant-rules/ergo-mixed.rules is the Q3_K band (up 9-31 and down 9-30 Q3_K, IQ2_XXS on up and
# down 1-8, IQ1_S the rest).
#
#   BLOOMERY_MODEL=ergo tools/box.sh 'bash tools/ref/ergo-quant.sh plan'
#   BLOOMERY_MODEL=ergo tools/box.sh 'bash tools/ref/ergo-quant.sh quantize'     (writes OUT; resumes whole shards of the same plan)
#   BLOOMERY_MODEL=ergo tools/box.sh 'bash tools/ref/ergo-quant.sh verify'       (tool's --resume pass + an independent header and payload read)
#   BLOOMERY_MODEL=ergo tools/box.sh 'ERGOQ_RULES=$PWD/tools/quant-rules/ergo-mixed.rules ERGOQ_OUT=/data/stage/ergo-mixed ERGOQ_PREFIX=Amazon-Ergo-mixed bash tools/ref/ergo-quant.sh plan'
#           the mixed rules (the same three assignments before quantize and verify): ssh carries no environment to the box, so they go in
#           the box command or in BLOOMERY_BOX_ENV
#
# plan      the tool's `--plan` over the input's headers: every tensor's source and target type, bytes, the derived wall, the room. Writes nothing.
# quantize  waits for room (`df -B1` of OUT's drive at least ERGOQ_ROOM_GB, polled every 300 s up to ERGOQ_ROOM_WAIT_S), then writes the set into
#           OUT with the input's shard layout (`--keep-split`, `--resume`: a whole shard of this plan is kept), `--check 4` rows of every IQ tensor
#           also through the host rule. The tool's run is bounded by tools/gpu-gate.sh at ERGOQ_BOUND_S + 1800 s (default 7200 s); a step
#           detached from its caller runs under the caller's `timeout`, its output kept in OUT/../ergo-quant.<stamp>.log (this script keeps none).
# verify    the tool's own `--resume` pass (every shard kept: its header read equals the plan's), then python3 reads every output shard's header
#           by itself: tensor names, dims and offsets against the input's; types as the rules say and, where no rule is, as the tool's trunk rule
#           does (counted); the last tensor's end against the file's size; and a payload spot check of a sample of blocks of the spot stacks (the
#           f16 scale finite, the payload not constant, a zero scale only where ergo-quant-verify.py's rule explains it: the block's largest MXFP4
#           weight under its type's ZERO_W_MAX — a sample, not a census).
#
# Environment: ERGOQ_IN (first shard of the bootstrap set), ERGOQ_OUT (output directory), ERGOQ_IMATRIX (required: the engine's imatrix of the set,
# `generate_ergo --gguf FILE --imatrix OUT --text FILE` writes it; every step reads it, none defaults it), ERGOQ_RULES (a rules file path, default
# tools/quant-rules/ergo-1p8bpw.rules; every step reads it, and a step's first line names it),
# ERGOQ_PREFIX, ERGOQ_ROOM_GB (300), ERGOQ_ROOM_WAIT_S (21600), ERGOQ_BOUND_S (5400). Exit: the tool's own; 64 usage (ERGOQ_IMATRIX unset among it); 66 a missing file; 75 no room in time.
set -uo pipefail
HERE=$(cd "${BASH_SOURCE[0]%/*}" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
IN=${ERGOQ_IN:-/models/Ergo-MXFP4-GGUF/Amazon-Ergo-MXFP4-00001-of-00013.gguf}
OUT=${ERGOQ_OUT:-/models/Ergo-1.8bpw-GGUF}
IM=${ERGOQ_IMATRIX:-}
PREFIX=${ERGOQ_PREFIX:-Amazon-Ergo-1.8bpw}
RULES=${ERGOQ_RULES:-$ROOT/tools/quant-rules/ergo-1p8bpw.rules}
ROOM_GB=${ERGOQ_ROOM_GB:-300}
ROOM_WAIT=${ERGOQ_ROOM_WAIT_S:-21600}
BOUND=${ERGOQ_BOUND_S:-5400}
FTYPE=Q8_0
die() { echo "ergo-quant.sh: $1" >&2; exit "${2:-64}"; }
say() { echo "ergo-quant.sh: $*"; }
step=${1:-}
[ -f "$IN" ] || die "no input at $IN" 66
[ -n "$IM" ] || die "ERGOQ_IMATRIX is required: the engine's imatrix of the set (generate_ergo --gguf FILE --imatrix OUT --text FILE writes one)" 64
[ -f "$IM" ] || die "no imatrix at $IM" 66
[ -f "$RULES" ] || die "no rules file at $RULES (ERGOQ_RULES; the default is $ROOT/tools/quant-rules/ergo-1p8bpw.rules)" 66
BQ=$ROOT/target/release/bloomery-quantize
[ -x "$BQ" ] || die "no $BQ: just quantize builds it" 66
say "rules $RULES; file type $FTYPE"
args=(--imatrix "$IM" --tensor-type-file "$RULES" --allow-requantize --keep-split)
case $step in
  plan)
    bash "$ROOT/tools/gpu-gate.sh" bloomery-quantize --plan "${args[@]}" "$IN" "$OUT/$PREFIX" "$FTYPE" ;;
  quantize)
    waited=0
    while :; do
      free=$(df -B1 --output=avail "$(dirname "$OUT")" | tail -1 | tr -d ' ')
      # a resume needs room only for what is not yet whole in OUT (whole shards stay; a `.partial` is rewritten)
      have=$(find "$OUT" -maxdepth 1 -name '*.gguf' -type f -printf '%s\n' 2>/dev/null | awk '{s += $1} END {print s + 0}')
      want=$((ROOM_GB * 1000000000 - have))
      [ "$free" -ge "$want" ] && break
      [ "$waited" -lt "$ROOM_WAIT" ] || die "room: $free B free on $(dirname "$OUT"), $((want / 1000000000)) GB wanted, waited ${waited}s" 75
      say "room: $((free / 1000000000)) GB free, $((want / 1000000000)) GB wanted ($((have / 1000000000)) GB of whole shards already in OUT); polling every 300 s (waited ${waited}s)"
      sleep 300
      waited=$((waited + 300))
    done
    say "room ok: $((free / 1000000000)) GB free; writing $OUT (the tool's run bounded at $((BOUND + 1800)) s)"
    mkdir -p "$OUT" || die "cannot make $OUT" 66
    start=$(date +%s)
    BLOOMERY_GATE_BOUND=$((BOUND + 1800)) bash "$ROOT/tools/gpu-gate.sh" bloomery-quantize "${args[@]}" --resume --check 4 "$IN" "$OUT/$PREFIX" "$FTYPE"
    rc=$?
    say "quantize rc=$rc wall $(($(date +%s) - start)) s; $(du -sb "$OUT" | cut -f1) bytes in $OUT"
    exit $rc ;;
  verify)
    start=$(date +%s)
    BLOOMERY_GATE_BOUND=3600 bash "$ROOT/tools/gpu-gate.sh" bloomery-quantize "${args[@]}" --resume "$IN" "$OUT/$PREFIX" "$FTYPE" || die "the tool's own --resume pass failed" 65
    say "tool --resume pass ok, ${start}"
    python3 -I "$HERE/ergo-quant-verify.py" "$IN" "$OUT" "$RULES" "$FTYPE" ;;
  *) die "step '$step' is not plan, quantize or verify" 64 ;;
esac
