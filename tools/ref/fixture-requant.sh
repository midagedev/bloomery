#!/usr/bin/env bash
# fixture-requant.sh FAMILY TAG — write the fixture variant TAG of FAMILY's fixture (`just fixture-requant FAMILY TAG`).
#
# A variant is the family's fixture requantized by ik's (or, REQUANT_FLAVOR=mainline, llama.cpp's) llama-quantize to the type map of TAG's row in tools/fixture-variants.tsv,
# every other tensor kept bit for bit: a quant type's train gate then runs on a small file instead of the family's download. It is
# written to fixture-variants/TAG/<fixture dir>/ beside the fixture root (tools/ref/ref-paths.sh owns the path), in the same shards as the fixture,
# named <fixture stem>-TAG-0000N-of-0000M.gguf, with the header key bloomery.fixture.variant = TAG and every other
# bloomery.fixture.* key of the fixture but the card budget: a variant's own file plans it (step 3), so its experts' bytes decide it,
# not its trunk's.
#
#   1. `fixture variant-rules` (crates/model-hf/src/bin/fixture.rs) expands the row's map over the fixture's tensor names and prints
#      the quantizer's --custom-q argument, which names every tensor of the fixture at the type it takes (the map's at the new type,
#      each other at its own, which the quantizer copies) and the --override-kv that stamps the tag. A row that names no tensor, or
#      one already at the map's type, is refused there by name.
#      A map that retypes a tensor to a very-low-bit type (iq2_xxs, iq2_xs, iq2_s, iq1_s, iq1_m) gets a flat importance
#      matrix, written by tools/ref/flat-imatrix.py (every weight 1.0, one entry per such tensor): the quantizer bails out on
#      those types without one, and the variant needs the type, not the quality. The matrix is part of the variant's identity: the
#      row's why column names it (`imatrix=sha256:<16 hex>`, flat-imatrix.py --check-row), and a row of a map that needs none names none.
#   2. llama-quantize --allow-requantize --keep-split --leave-output-tensor writes into <dir>.tmp.<pid> (without --leave-output-tensor
#      when the map names `output`: the flag keeps that tensor out of the quantizer's rules; every tensor has a rule, so the rule of an
#      unnamed output is its own type).
#   3. `fixture variant-budget` plans the card budget on the written temporary file by the family's own planner and records it
#      in place (bloomery.fixture.card_budget, eight bytes: the quantizer copied the trunk's, whose experts are another size);
#      a family with a fixed budget keeps the trunk's value and writes nothing.
#   4. `fixture variant-check` holds the written file to the fixture: every tensor's name, shape and shard equal, the type equal
#      but where the map names it (and then the map's), every other tensor's bytes equal, every bloomery.fixture.* key kept and
#      the tag added, and the card budget the planner's value for the written file. Any other difference refuses by name and
#      removes the temporary directory.
#   5. A file beside the fixture that is not named after it (Qwen3.8's MTP draft) is hard-linked beside the variant under its own
#      name, where the gates and the oracle dumps look for a target's draft: the map retypes the target alone.
#   6. The directory is renamed into place; an existing <dir> is refused, as `fixture generate` refuses one, and nothing is
#      written over it.
#
# general.file_type and general.quantization_version are the quantizer's own words (its type argument and format version), not
# the file's content; the check does not hold them equal, and no reader of ours reads them.
#
# Needs BLOOMERY_TIER=fixture and no BLOOMERY_FIXTURE_VARIANT (the justfile recipe sets both); runs under the profile of FAMILY.
# REQUANT_THREADS (default 24) is the quantizer's thread count; REQUANT_BOUND (default 1500) its bound in seconds.
# REQUANT_QUANT names the llama-quantize to run (default: the profile's ik tree's), and REQUANT_FLAVOR=mainline says it is llama.cpp's:
# the rules go to --tensor-type-file, one `^name$=type` a line (the same rules, whose pattern and type words mainline reads as ik's
# --custom-q does), where ik's takes them as --custom-q; step 4 holds the written file to the fixture either way, so a quantizer that
# re-quantized a tensor whose rule names its own type is refused there by name.
# REQUANT_SRC names a GGUF to requantize in the family's fixture's place: one whole file of the family's architecture, for a family
# whose fixture is a checkpoint folder (muse-glimmer's glimgsq, of the cut tools/ref/glimmer-q4k-cut.py writes). The variant goes to
# fixture-variants/TAG/<the file's directory name>/<stem>-TAG.gguf, and a gate reads it there by that path
# (refset::fixture::variant_dir), not through BLOOMERY_FIXTURE_VARIANT. Such a file records no card budget; step 3 then says so.
set -euo pipefail
HERE=${BASH_SOURCE[0]%/*}
REPO=$(cd "$HERE/../.." && pwd)
die() { echo "fixture-requant.sh: $*" >&2; exit "${2:-64}"; }
[ $# = 2 ] || die "usage: fixture-requant.sh FAMILY TAG"
FAMILY=$1 TAG=$2
[ "${BLOOMERY_TIER:-real}" = fixture ] || die "BLOOMERY_TIER=fixture is required (the fixture is the source), got ${BLOOMERY_TIER:-real}"
[ -z "${BLOOMERY_FIXTURE_VARIANT:-}" ] || die "BLOOMERY_FIXTURE_VARIANT=$BLOOMERY_FIXTURE_VARIANT is set: the source is the family's own fixture, never a variant"
# tools/box.sh exports the profile it resolved as BLOOMERY_REF_MODEL_PROFILE (BLOOMERY_MODEL itself it does not export).
[ "${BLOOMERY_REF_MODEL_PROFILE:-$FAMILY}" = "$FAMILY" ] || die "the profile is '$BLOOMERY_REF_MODEL_PROFILE', not $FAMILY (BLOOMERY_MODEL=$FAMILY on the Mac side)"
BLOOMERY_MODEL=$FAMILY
case ${REQUANT_THREADS:-24} in '' | *[!0-9]* | 0*) die "REQUANT_THREADS is a positive integer" ;; esac
case ${REQUANT_BOUND:-1500} in '' | *[!0-9]* | 0*) die "REQUANT_BOUND is whole seconds >= 1" ;; esac

# shellcheck source=tools/ref/ref-paths.sh
source "$HERE/ref-paths.sh"
# shellcheck source=tools/ref/lease.sh
source "$HERE/lease.sh"
SRC=${REQUANT_SRC:-$FIXTURE_FILE}
[ -n "$SRC" ] || die "the $FAMILY profile has no fixture file to requantize" 66
case $SRC in *.gguf) ;; *) die "$SRC is no GGUF file: the $FAMILY fixture is a folder, REQUANT_SRC names the file to requantize" 66 ;; esac
[ -f "$SRC" ] || die "$SRC is not there" 66
# The variant's directory, from the one owner of the path: the same file read for the tag, which also refuses a tag the table does
# not name or one of another family.
OUT=$(BLOOMERY_MODEL=$FAMILY FIXTURE_NEW=1 BLOOMERY_FIXTURE_VARIANT=$TAG bash -c '. "$1" && printf %s "$FIXTURE_DIR"' _ "$HERE/ref-paths.sh") ||
  die "ref-paths.sh refused the variant $TAG of $FAMILY" 64
[ -n "$OUT" ] || die "ref-paths.sh named no directory for the variant $TAG of $FAMILY" 64
[ -z "${REQUANT_SRC:-}" ] || OUT=${OUT%/*}/$(basename "$(dirname "$SRC")")
[ ! -e "$OUT" ] || die "$OUT exists; a variant is never written over (remove it by hand to make it again)" 73
TMP=$OUT.tmp.$$
STEM=$(basename "$SRC" | sed -E 's/-[0-9]{5}-of-[0-9]{5}\.gguf$//')
if [ "$STEM" = "$(basename "$SRC")" ]; then
  [ -n "${REQUANT_SRC:-}" ] || die "$SRC is not a first shard named <stem>-0000N-of-0000M.gguf" 65
  STEM=${STEM%.gguf}
fi
QUANT=${REQUANT_QUANT:-$IK/build/bin/llama-quantize}
[ -x "$QUANT" ] || die "no llama-quantize at $QUANT (the $FAMILY profile's ik tree, or REQUANT_QUANT)" 2
case ${REQUANT_FLAVOR:-ik} in ik | mainline) ;; *) die "REQUANT_FLAVOR is ik or mainline, got ${REQUANT_FLAVOR}" ;; esac

# Disk: the variant of a family's fixture is smaller than its source; the source's bytes are the bound asked for. A REQUANT_SRC's
# map may widen a tensor: BF16 is 3.6 times a Q4_K tensor's bytes, so four times the file.
if [ -n "${REQUANT_SRC:-}" ]; then
  NEED=$((4 * $(stat -c %s "$SRC")))
else
  NEED=$(find "$(dirname "$SRC")" -maxdepth 1 -name '*.gguf' -printf '%s\n' | awk '{ s += $1 } END { print s + 0 }')
fi
mkdir -p "$(dirname "$OUT")"
FREE=$(df --output=avail -B1 "$(dirname "$OUT")" | tail -1 | tr -d ' ')
[ "$FREE" -gt "$NEED" ] || die "$FREE bytes free under $(dirname "$OUT"), the requant asks for $NEED" 74

LOG=$REPO/target/fixture-requant-$TAG.log
mkdir -p "$REPO/target"
cleanup() {
  rc=$?
  if [ -d "$TMP" ]; then
    rm -rf "$TMP"
    echo "fixture-requant.sh: removed the incomplete $TMP (rc $rc)" >&2
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "fixture-requant.sh: $FAMILY $TAG: $SRC -> $OUT (at most $NEED bytes, $FREE free)"
(cd "$REPO" && cargo build --release -p bloomery-model-hf --bin fixture >&2)
FIXTURE_BIN=$REPO/target/release/fixture
TABLE=$REPO/tools/fixture-variants.tsv
RULES=$("$FIXTURE_BIN" variant-rules "$SRC" --tag "$TAG" --table "$TABLE") || die "fixture variant-rules refused $TAG" 65
CUSTOM_Q=$(awk -F'\t' '$1 == "custom-q" { print $2 }' <<< "$RULES")
OVERRIDE_KV=$(awk -F'\t' '$1 == "override-kv" { print $2 }' <<< "$RULES")
[ -n "$CUSTOM_Q" ] && [ -n "$OVERRIDE_KV" ] || die "fixture variant-rules printed no custom-q and override-kv lines" 65

IMATRIX_ARGS=()
rm -f "$LOG.imatrix"
if python3 "$HERE/flat-imatrix.py" "$SRC" "$CUSTOM_Q" "$LOG.imatrix" 2> "$LOG.imatrix.log"; then
  IMATRIX_ARGS=(--imatrix "$LOG.imatrix")
  echo "fixture-requant.sh: a flat importance matrix for $(wc -l < "$LOG.imatrix.log") very-low-bit tensors ($LOG.imatrix)"
elif [ $? != 1 ]; then
  tail -5 "$LOG.imatrix.log" >&2
  die "flat-imatrix.py failed (log $LOG.imatrix.log)" 65
fi
# The matrix is part of the variant's identity: the row names it (its id), so a changed matrix is an edited row and a new fixture.
python3 "$HERE/flat-imatrix.py" --check-row "$LOG.imatrix" "$TABLE" "$TAG" || die "the row of $TAG does not name the importance matrix the quantizer is given" 65

MAP=$(awk -F'\t' -v t="$TAG" '$0 !~ /^#/ && $1 == t { print $4 }' "$TABLE")
LEAVE_OUTPUT=(--leave-output-tensor)
case " $MAP " in *" output="*) LEAVE_OUTPUT=() ;; esac

mkdir "$TMP"
START=$(date +%s)
echo "fixture-requant.sh: quantizing (log $LOG, ${REQUANT_THREADS:-24} threads, bound ${REQUANT_BOUND:-1500} s)"
# The type argument is the quantizer's own and moves no tensor: every tensor has a rule. The output is the shards' prefix (--keep-split).
RULE_ARGS=(--custom-q "$CUSTOM_Q")
if [ "${REQUANT_FLAVOR:-ik}" = mainline ]; then
  tr , '\n' <<< "$CUSTOM_Q" > "$LOG.rules"
  RULE_ARGS=(--tensor-type-file "$LOG.rules")
fi
LEASE_BOUNDED_OUT=$LOG lease_bounded "${REQUANT_BOUND:-1500}" "$QUANT" --allow-requantize --keep-split "${LEAVE_OUTPUT[@]}" \
  "${IMATRIX_ARGS[@]}" "${RULE_ARGS[@]}" --override-kv "$OVERRIDE_KV" "$SRC" "$TMP/$STEM-$TAG" Q4_K_M "${REQUANT_THREADS:-24}" ||
  { tail -20 "$LOG" >&2; die "llama-quantize failed (log $LOG)" 70; }
echo "fixture-requant.sh: llama-quantize done in $(($(date +%s) - START)) s; log $LOG"
grep -c 'converting to' "$LOG" | xargs echo "fixture-requant.sh: tensors the quantizer converted:"

FIRSTS=("$TMP"/*-00001-of-*.gguf)
[ -e "${FIRSTS[0]}" ] || FIRSTS=("$TMP/$STEM-$TAG.gguf")
[ "${#FIRSTS[@]}" = 1 ] && [ -e "${FIRSTS[0]}" ] || die "$TMP holds no single first shard (${FIRSTS[*]})" 65
FIRST=${FIRSTS[0]}
# The variant's budget is its own file's plan, planned and recorded before the check holds it there.
"$FIXTURE_BIN" variant-budget "$FIRST" ||
  die "fixture variant-budget refused $TAG: the card budget does not plan on the written file" 65
"$FIXTURE_BIN" variant-check "$FIRST" --source "$SRC" --tag "$TAG" --table "$TABLE" > "$LOG.check" ||
  { tail -5 "$LOG.check" >&2; die "fixture variant-check refused the variant (log $LOG.check)" 65; }
tail -1 "$LOG.check"
for f in "$(dirname "$SRC")"/*.gguf; do
  case $(basename "$f") in "$STEM"*) continue ;; esac
  ln "$f" "$TMP/" || die "cannot link $f beside the variant" 74
  echo "fixture-requant.sh: linked $(basename "$f") beside the variant"
done
sync "$TMP"/*.gguf
mv -T "$TMP" "$OUT"
echo "fixture-requant.sh: $OUT"
ls -l "$OUT"
du -sb "$OUT" | awk '{ print "fixture-requant.sh: variant bytes " $1 }'
