#!/usr/bin/env bash
# The next-token block read in place from the folder against the same block read from its draft file, in one plan: the
# same drafted walk (`generate_mistral5 --placed --draft-mtp 2 --mtp-check`) once per source and prompt, the sources
# interleaved. Per run it prints the arm line (the block's load wall, the host resident set before and after, the card
# bytes), the `mtp` line (windows, rows kept, kept by depth), the `mtp-check` line, and a digest of the walk's `step` lines;
# the two sources must print one digest and one `mtp` line a prompt. An untimed look, a host wall, not a measurement.
#
#   bash tools/ref/mistral5/draft-source-look.sh <checkpoint folder> <draft file> <out dir> [reps]
#
# <draft file> is `generate_mistral5 --write-draft`'s (tools/ref/mistral5/draft-file.sh). Each run takes the card's gate lock
# (tools/gpu-gate.sh). Each run's log is
# <out dir>/<prompt>-<source>-<rep>.log. Exit codes: 0 every run passed its mtp-check and the digests and `mtp` lines agree;
# 1 a run failed or the two sources differ; 64 usage; 66 no generate_mistral5 binary.
set -uo pipefail
if [ $# -lt 3 ] || [ $# -gt 4 ]; then
  echo "draft-source-look.sh: usage: bash tools/ref/mistral5/draft-source-look.sh <folder> <draft file> <out dir> [reps]" >&2
  exit 64
fi
model=$1
draft=$2
out=$3
reps=${4:-1}
bin=target/release/generate_mistral5
if [ ! -x "$bin" ]; then
  echo "draft-source-look.sh: $bin is not built (exit 66)" >&2
  exit 66
fi
mkdir -p "$out"
rc=0
# prompt ids, ids to walk, plan context
for shape in "32 129 512" "4096 257 4608"; do
  set -- $shape
  p=$1 n=$2 ctx=$3
  for rep in $(seq 1 "$reps"); do
    for src in folder file; do
      log="$out/p$p-$src-$rep.log"
      extra=()
      [ "$src" = file ] && extra=(--draft-file "$draft")
      BLOOMERY_DRAFT=mtp bash tools/gpu-gate.sh generate_mistral5 -m "$model" --placed --synthetic "$p" -n "$n" --ctx "$ctx" --draft-mtp 2 --mtp-check \
        ${extra[@]+"${extra[@]}"} >"$log" 2>&1
      r=$?
      [ "$r" = 0 ] || rc=1
      echo "p$p $src rep$rep rc=$r"
      grep -E '^draft: the next-token block' "$log"
      grep -E '^mtp k=' "$log"
      grep -E '^mtp-check' "$log"
      echo "steps digest: $(grep -E '^step ' "$log" | md5sum | cut -c1-16)"
    done
    a=$(grep -E '^step ' "$out/p$p-folder-$rep.log" | md5sum)
    b=$(grep -E '^step ' "$out/p$p-file-$rep.log" | md5sum)
    ma=$(grep -E '^mtp k=' "$out/p$p-folder-$rep.log")
    mb=$(grep -E '^mtp k=' "$out/p$p-file-$rep.log")
    if [ "$a" = "$b" ] && [ "$ma" = "$mb" ] && [ -n "$ma" ]; then
      echo "p$p rep$rep: folder and file walks equal (steps and mtp line)"
    else
      echo "p$p rep$rep: folder and file walks DIFFER"
      rc=1
    fi
  done
done
exit $rc
