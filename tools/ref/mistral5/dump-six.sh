#!/usr/bin/env bash
# Dump the tap sets over the six-bit words (`--weights e2m3`) and freeze them, under one hold of the card, from the repo root:
#
#   bash tools/gpu-gate.sh --executable tools/ref/mistral5/dump-six.sh <python> <prompts.json> <model> <cut> <work dir>
#
# <python>: one with torch (README.md); <prompts.json>: `dump_taps.py prompts`; <model>, <cut>: the checkpoint folder and its cut
# (`cut.py`), named as refset::arch::mistral5's REAL_MODEL and MODEL are; <work dir>: the dumps, removed by hand once frozen.
# The teacher-forced ids are the stored words' (`ref_mistral5_real`), so every set of a prompt feeds the same ids. A set already
# frozen is left as it is and named; one that fails stops the script with its code.
set -euo pipefail
if [ $# != 5 ]; then
  echo "dump-six.sh: usage: dump-six.sh <python> <prompts.json> <model> <cut> <work dir>" >&2
  exit 64
fi
py=$1 prompts=$2 model=$3 cut=$4 work=$5
here=tools/ref/mistral5
data=${BLOOMERY_DATA:-/root/bloomery-data}

# one <set> <folder> <dumper> <its arguments...>
one() {
  local set=$1 folder=$2 dumper=$3
  shift 3
  if [ -e "$data/$set" ]; then
    echo "dump-six.sh: $set is frozen already"
    return
  fi
  rm -rf "${work:?}/$set"
  echo "dump-six.sh: $set"
  "$py" "$here/$dumper" dump --model "$folder" --out "$work/$set" --weights e2m3 "$@"
  bash "$here/freeze-taps.sh" "$work/$set" "$set" "$folder"
}

three=(--which "p8,p64,p300")
fed=(--steps 4 --all-pos-p8 --feed-from "$data/ref_mistral5_real")
one ref_mistral5_fit6_cut "$cut" dump_taps.py --prompts "$cut/prompts.cut.json" "${three[@]}" "${fed[@]}"
one ref_mistral5_fit6_mut_scale "$cut" dump_taps.py --prompts "$cut/prompts.cut.json" --which p8 --steps 0 --mutate fit_scale
one ref_mistral5_fit6_real "$model" dump_taps.py --prompts "$prompts" "${three[@]}" "${fed[@]}"
one ref_mistral5_fit6_acts_off "$model" dump_taps.py --prompts "$prompts" "${three[@]}" "${fed[@]}" --acts off
for m in gdp_steps1 nibble no_retention shortcut_post; do
  one "ref_mistral5_fit6_mut_$m" "$model" dump_taps.py --prompts "$prompts" --which p8 --steps 0 --mutate "$m"
done
one ref_mistral5_fit6_mtp "$model" dump_mtp.py --prompts "$prompts" "${three[@]}" --depth 3
