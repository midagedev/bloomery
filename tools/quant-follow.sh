#!/usr/bin/env bash
# Quantize a checkpoint folder behind the download that is filling it: one `bloomery-quantize --keep-split --resume
# --shards k-k` an output shard, each as soon as the input files it reads are there, whatever order they come in.
#
#   tools/quant-follow.sh [--poll SECONDS] [--stall SECONDS] <bloomery-quantize> --hf DIR … OUT TYPE
#
# The arguments after the binary are its own, without --keep-split, --resume, --shards and --plan. DIR holds the config, the
# tokenizer's files and the index from the start (the plan is made from them: `FolderMap::stored`), and each
# *.safetensors under its final name only once it is whole. A download that writes in place, or whose index comes last, is
# read through a folder of links: the small files copied, a link a shard, dangling until the shard is there.
#
# Each round tries the shards not written yet; a shard whose input is missing is refused by the quantizer before it writes,
# naming the file, and is tried again once that file is there. Any other refusal ends the run with the quantizer's exit and lines. A
# whole shard is kept (--resume), so a run started again goes on after the last one. No shard written for --stall seconds (3600)
# is an error, 75, naming the file waited on; --poll (20) is how often the folder is looked at.
#
#   tools/quant-follow.sh --self-test    the driver over a stub quantizer: order, wait, resume, stall, refusal
#
# Exit: 0 every shard written; 64 usage; 75 stalled; else the quantizer's.
set -uo pipefail

MISSING='a tensor of the shards this run writes is read from it'

die() { echo "quant-follow: $2" >&2; exit "$1"; }

self_test() {
  local t rc out
  t=$(mktemp -d) || exit 1
  # shellcheck disable=SC2064  # the path as it is now: `t` is gone when the trap runs
  trap "rm -rf '$t'" EXIT
  # Shard k of 3 reads file k; shard 2 reads file 3 too.
  cat > "$t/q" <<'STUB'
#!/usr/bin/env bash
k= plan= dir=
while [ $# -gt 0 ]; do
  case $1 in --plan) plan=1 ;; --shards) k=${2%-*}; shift ;; --hf) dir=$2; shift ;; esac
  shift
done
if [ -n "$plan" ]; then for i in 1 2 3; do echo "shard $i/3: 1 tensors, 0.10 GB: x"; done; exit 0; fi
need=$k; [ "$k" = 2 ] && need="2 3"
for f in $need; do
  [ -e "$dir/$f.safetensors" ] || { echo "q: $dir/$f.safetensors: a tensor of the shards this run writes is read from it" >&2; exit 1; }
done
[ -e "$dir/bad" ] && { echo "q: a bad row" >&2; exit 7; }
[ -e "$dir/out.$k" ] && { echo "kept $k"; exit 0; }
echo "$k" >> "$dir/order"; : > "$dir/out.$k"
STUB
  chmod +x "$t/q"
  mkdir "$t/a" && : > "$t/a/1.safetensors" && ln -s "$t/late" "$t/a/3.safetensors"
  (sleep 2; : > "$t/a/2.safetensors"; sleep 2; : > "$t/late") &
  out=$("$0" --poll 1 --stall 30 "$t/q" --hf "$t/a" OUT q4 2>&1); rc=$?
  wait
  [ $rc = 0 ] && [ "$(tr '\n' ' ' < "$t/a/order")" = "1 2 3 " ] || die 1 "self-test arrival: rc $rc, $out"
  out=$("$0" --poll 1 --stall 2 "$t/q" --hf "$t/a" OUT q4 2>&1); rc=$?
  [ $rc = 0 ] && [ "$(wc -l < "$t/a/order")" -eq 3 ] || die 1 "self-test resume: rc $rc, $out"
  mkdir "$t/b" && : > "$t/b/1.safetensors"
  out=$("$0" --poll 1 --stall 2 "$t/q" --hf "$t/b" OUT q4 2>&1); rc=$?
  [ $rc = 75 ] && [[ $out == *2.safetensors* ]] || die 1 "self-test stall: rc $rc, $out"
  : > "$t/b/bad"
  out=$("$0" --poll 1 --stall 2 "$t/q" --hf "$t/b" OUT q4 2>&1); rc=$?
  [ $rc = 7 ] && [[ $out == *"a bad row"* ]] || die 1 "self-test refusal: rc $rc, $out"
  echo "quant-follow: self-test ok"
}

[ "${1:-}" = --self-test ] && { self_test; exit 0; }
poll=20 stall=3600
while [ $# -gt 0 ]; do
  case $1 in
    --poll) poll=${2:-}; shift 2 ;;
    --stall) stall=${2:-}; shift 2 ;;
    *) break ;;
  esac
done
[[ $poll =~ ^[1-9][0-9]*$ && $stall =~ ^[1-9][0-9]*$ ]] || die 64 "--poll and --stall take whole seconds"
[ $# -ge 4 ] || die 64 "usage: quant-follow.sh [--poll S] [--stall S] <bloomery-quantize> --hf DIR … OUT TYPE"
bin=$1; shift
dir=
for ((i = 1; i <= $#; i++)); do
  case ${!i} in
    --hf) j=$((i + 1)); dir=${!j:-} ;;
    --shards | --keep-split | --resume | --plan) die 64 "${!i} is this driver's own" ;;
  esac
done
[ -d "$dir" ] || die 64 "--hf names no folder: '$dir'"

arrived() { local n=0 f; for f in "$dir"/*.safetensors; do [ -e "$f" ] && n=$((n + 1)); done; echo "$n"; }

log=$(mktemp) || exit 1
trap 'rm -f "$log"' EXIT
plan=$("$bin" "$@" --keep-split --plan 2>&1) || { rc=$?; echo "$plan" >&2; exit $rc; }
total=$(sed -n 's|^shard [0-9]*/\([0-9]*\): .*|\1|p' <<< "$plan" | head -1)
[ -n "$total" ] || die 1 "the plan prints no shard line: $(tail -1 <<< "$plan")"
pending=()
for ((k = 1; k <= total; k++)); do pending+=("$k"); done
echo "quant-follow: $total output shards, $(arrived) input files there"
need=() since=$SECONDS
while :; do
  left=() tried=
  for k in "${pending[@]}"; do
    # The file shard k was refused for, while it is still not there.
    if [ -n "${need[k]:-}" ] && [ ! -e "${need[k]}" ]; then left+=("$k"); continue; fi
    tried=1
    "$bin" "$@" --keep-split --resume --shards "$k-$k" 2>&1 | tee "$log" | grep -v "$MISSING"
    rc=${PIPESTATUS[0]}
    if [ "$rc" = 0 ]; then
      since=$SECONDS
    elif grep -q "$MISSING" "$log"; then
      need[k]=$(grep -m1 "$MISSING" "$log" | grep -o '[^ ]*\.safetensors' | head -1)
      left+=("$k")
    else
      exit "$rc"
    fi
  done
  [ ${#left[@]} -gt 0 ] || { echo "quant-follow: $total/$total shards written"; exit 0; }
  pending=("${left[@]}") waits=${need[${left[0]}]}
  [ -z "$tried" ] || echo "quant-follow: $((total - ${#left[@]}))/$total shards written, $(date +%T), waiting for $waits"
  [ $((SECONDS - since)) -lt "$stall" ] || die 75 "nothing written in $stall s: waiting for $waits"
  sleep "$poll"
done
