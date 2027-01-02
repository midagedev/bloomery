#!/usr/bin/env bash
# quality.sh — KLD, top-1 and PPL of engine arms against a reference arm over one token set, on the box, from the
# remote dir box.sh entered. One binary, one walk a arm, scored by tools/logits-kld.py --boot.
#
#   tools/quality.sh --out DIR --docs FILE --arm "NAME[:K=V ... --flag ...]" --arm ... [--path decode|prompt|both|warm|rows] [--skip 32]
#       [--boot 2000] [--per-doc] [--placement-differs] [--identical-ok] -- BIN ARGS...
#
# A generate_* arm runs with BLOOMERY_RESIDENCY, BLOOMERY_XSTREAM and BLOOMERY_DRAFT off (an arm's own `K=V`
# overrides, and its `K=` leaves K unset, for a family that refuses the lever), so the placement holds for the whole run; the V4.1 binaries (a name with ds41) refuse BLOOMERY_DRAFT=off
# and BLOOMERY_XSTREAM, so theirs are unset, which drafts nothing and streams nothing of that lever's. Another binary (a score_* bin) gets none of the three: it refuses a lever it
# does not act on. An arm whose logs' card_experts records differ from the reference's is
# refused (rc 65) unless --placement-differs is given: the placement moves the numbers by itself (card against host
# kernels), so it is compared on its own (an A/A with two placements) before it is mixed with another change. A pair
# with no record in either log is scored and its lines say placement=unchecked.
#
# An arm whose binary bytes or words differ from the reference's and whose dump equals the reference's byte for byte
# (the header line aside) is refused (rc 65): its lever or patch did not act, and "KLD 0" would read as a pass. A
# change that must not move a logit is run with --identical-ok, and its line says identical=1.
#
# Reading rule, measured on Mistral 5 Nano (7,350 card experts, 8,740 positions): the noise floor of one placement
# is 0, a move of ~1,000 of the 7,350 experts is ~0.0015, one damaged matrix is ~0.008. The rule is for that
# model; another model measures its own floor and placement row before it reads a number.
# The first --arm is the reference. An arm's `K=V` words are its environment and its `-` words are appended to BIN ARGS
# (a damaged arm's probe flag); `--per-doc` adds a score line a document; `bin=NAME` runs target/release/NAME instead of BIN (an A/B of two builds, the builds
# copied under two names). `--path warm` is the prompt by the prompt pass and then steps (tools/quality-docs.py --long).
# `--path rows` feeds a qwen35 family file's documents in passes of four rows, as a verify runs them (generate_qwen3moe),
# with BLOOMERY_XSTREAM unset.
# Each arm runs `tools/gpu-gate.sh BIN ARGS... --score-docs FILE --score-out
# DIR/NAME.<path>.dump --score-path <path>` (the card's gate lock; no lease, nothing timed),
# its log in DIR/NAME.<path>.log. DIR/NAME.<path>.sig holds what the dump is of (the token set, the binary's sha256, the
# command line and the arm's words) and is written before the walk: an arm whose .done stands is not run again, one
# stopped part-way continues after the whole documents its dump holds (the binary's resume), and either is refused (rc 65)
# when the .sig differs or is missing. A runner that rewrites the binary (the pack phase of an old driver) changes its
# bytes, so its resume is refused the same way. The token set is tools/quality-docs.py's.
# BLOOMERY_CARD_EXPERTS_CAP is a total over all cards, not a per-block count.
#
# `quality.sh --self-test` runs the tool on a stand-in binary that writes crafted dumps (no card): a self arm reads 0,
# a noisy arm reads more, a rerun skips done arms, differing placements are refused, a dead switch is refused, the same
# name with other bytes is refused, no placement record is said; and logits-kld.py's own test.
# QUALITY_RUN replaces the gate runner (the card's lock), the self-test's only use.
#
# Exit: 0 scored; 2 no such binary; 64 usage; 65 placements differ, a dump or mark is of another run, or a changed arm's
# dump equals the reference's; an arm's binary's own code when an arm fails.
set -euo pipefail

usage() {
  echo "usage: quality.sh --out DIR --docs FILE --arm NAME[:K=V ...] --arm ... [--path decode|prompt|both|warm|rows] [--skip N] [--boot N] [--per-doc] [--placement-differs] [--identical-ok] -- BIN ARGS..." >&2
  echo "reading rule (Mistral 5 Nano; another model measures its own): floor 0, placement ~0.0015 per ~1,000 of 7,350 experts, one damaged matrix ~0.008" >&2
  exit 64
}

# sha256 of a file, on Linux (sha256sum) and macOS (shasum).
hash_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

# The file gpu-gate.sh runs for a name: a path as given, else the release binary of this tree.
file_of() {
  case $1 in /* | ./* | ../*) printf '%s' "$1" ;; *) printf 'target/release/%s' "$1" ;; esac
}

self_test() {
  local d rc=0
  python3 tools/logits-kld.py --self-test >/dev/null || return 1
  d=$(mktemp -d "${TMPDIR:-/tmp}/quality-self.XXXXXX")
  cat >"$d/fake.py" <<'PY'
import math, os, random, sys
a = dict(zip(sys.argv[1:][::2], sys.argv[1:][1::2]))
shift, rng = float(os.environ.get("FAKE_SHIFT", "0")), random.Random(1)
stop = int(os.environ.get("FAKE_STOP", "0"))  # die after this many documents (a part-way dump)
noise = random.Random(2)
docs = [l.rstrip("\n").split("\t") for l in open(a["--score-docs"], encoding="utf-8")]
print(f"draft={os.environ.get('BLOOMERY_DRAFT', 'unset')}")
print(f"residency={os.environ.get('BLOOMERY_RESIDENCY', 'unset')}")
print(f"xstream={os.environ.get('BLOOMERY_XSTREAM', 'unset')}")
if os.environ.get("FAKE_CARDS") != "-":
    print(f"plan card_experts={os.environ.get('FAKE_CARDS', '[4, 4]')}")
with open(a["--score-out"], "w", encoding="utf-8") as f, open(a["--score-out"] + ".labels", "w") as lab:
    f.write(f"# logits-dump 1 fake top=8 sequences={len(docs)}\n")
    for k, (domain, _, ids) in enumerate(docs):
        if stop and k >= stop:
            sys.exit(7)
        ids = [int(x) for x in ids.split(",")]
        lab.write(f"{k}\t{domain}\n")
        f.write(f"seq {k} n={len(ids)} given={len(ids)} ids={','.join(map(str, ids))}\n")
        for p in range(len(ids)):
            row = [rng.gauss(0, 3) + noise.gauss(0, shift) for _ in range(8)]
            order = sorted(range(8), key=lambda i: -row[i])
            top = max(row)
            lse = top + math.log(sum(math.exp(x - top) for x in row))
            nx = f" nx={row[ids[p + 1]]}" if p + 1 < len(ids) else ""
            f.write(f"pos {k} {p} id={order[0]} lse={lse}{nx} top={' '.join(f'{i}:{row[i]}' for i in order)}\n")
PY
  printf 'a\tone\t0,1,2,3,4,5\nb\ttwo\t5,4,3,2,1,0\n' >"$d/docs.tsv"
  run_self() { QUALITY_RUN="python3" bash "$me" --out "$d/out" --docs "$d/docs.tsv" --skip 0 --boot 20 "$@" -- "$d/fake.py"; }
  # A run under another out dir, for the cases that must not meet the first one's marks.
  run_in() { local o=$1; shift; QUALITY_RUN="python3" bash "$me" --out "$d/$o" --docs "$d/docs.tsv" --skip 0 --boot 20 "$@" -- "$d/fake.py"; }
  run_self --arm ref --arm same --arm "noisy:FAKE_SHIFT=0.5" >"$d/first.log" 2>&1 || { cat "$d/first.log"; rc=1; }
  grep -q 'variant=.*same.decode.dump label=all .*mean_kld=0.000000 .*top1=1.000000 ' "$d/out/score.decode.txt" ||
    { echo "quality: self-test: the self arm does not read 0" >&2; rc=1; }
  grep 'variant=.*noisy.decode.dump label=all ' "$d/out/score.decode.txt" | grep -vq 'mean_kld=0.000000 ' ||
    { echo "quality: self-test: the noisy arm reads 0" >&2; rc=1; }
  [ "$(grep -c 'label=doc' "$d/out/score.decode.txt")" -eq 0 ] || { echo "quality: self-test: a document's line unasked" >&2; rc=1; }
  run_self --per-doc --arm ref --arm same --arm "noisy:FAKE_SHIFT=0.5" >"$d/perdoc.log" 2>&1 || { cat "$d/perdoc.log"; rc=1; }
  [ "$(grep -c 'variant=.*noisy.decode.dump label=doc' "$d/out/score.decode.txt")" -eq "$(wc -l <"$d/docs.tsv")" ] ||
    { echo "quality: self-test: --per-doc does not score each document" >&2; rc=1; }
  run_self --arm ref --arm same >"$d/again.log" 2>&1 || rc=1
  [ "$(grep -c 'done already' "$d/again.log")" = 2 ] || { echo "quality: self-test: a done arm ran again" >&2; rc=1; }
  local got=0
  run_self --arm ref --arm "same:FAKE_SHIFT=0.5" >"$d/other.log" 2>&1 || got=$?
  [ "$got" = 65 ] || { echo "quality: self-test: an arm's new words reused its old mark, rc $got" >&2; rc=1; }
  got=0
  run_self --arm ref --arm "moved:FAKE_CARDS=[5,4] FAKE_SHIFT=0.5" >"$d/moved.log" 2>&1 || got=$?
  [ "$got" = 65 ] || { echo "quality: self-test: differing placements gave rc $got, expected 65" >&2; rc=1; }
  grep -q 'refused: the card experts' "$d/moved.log" || { echo "quality: self-test: rc 65 without the placement refusal" >&2; rc=1; }
  run_self --placement-differs --arm ref --arm "moved:FAKE_CARDS=[5,4] FAKE_SHIFT=0.5" >"$d/moved2.log" 2>&1 ||
    { cat "$d/moved2.log"; rc=1; }
  grep -q '^quality .*variant=.*moved.decode.dump .*placement=differs' "$d/out/score.decode.txt" ||
    { echo "quality: self-test: a moved placement's line does not say placement=differs" >&2; rc=1; }
  # No card_experts record: scored, and the lines say so.
  run_in norec --arm "ref:FAKE_CARDS=-" --arm "noisy:FAKE_CARDS=- FAKE_SHIFT=0.5" >"$d/norec.log" 2>&1 ||
    { cat "$d/norec.log"; rc=1; }
  grep -q '^quality .*variant=.*noisy.decode.dump .*placement=unchecked' "$d/norec/score.decode.txt" ||
    { echo "quality: self-test: an unrecorded placement's line does not say placement=unchecked" >&2; rc=1; }
  # The pins go by the binary's name: all three for a generate_* bin, the residency alone for a V4.1 one, none for another.
  cp "$d/fake.py" "$d/generate_fake.py" && cp "$d/fake.py" "$d/generate_ds41.py"
  env -u BLOOMERY_RESIDENCY BLOOMERY_DRAFT=mtp QUALITY_RUN=python3 bash "$me" --out "$d/draftword" --docs "$d/docs.tsv" \
    --skip 0 --boot 20 --identical-ok --arm "ref:bin=$d/generate_fake.py" --arm "v41:bin=$d/generate_ds41.py" \
    --arm other -- "$d/fake.py" >"$d/draft.log" 2>&1 || { cat "$d/draft.log"; rc=1; }
  grep -qx 'draft=off' "$d/draftword/ref.decode.log" && grep -qx 'residency=off' "$d/draftword/ref.decode.log" &&
    grep -qx 'draft=unset' "$d/draftword/v41.decode.log" && grep -qx 'residency=off' "$d/draftword/v41.decode.log" &&
    grep -qx 'xstream=off' "$d/draftword/ref.decode.log" && grep -qx 'xstream=unset' "$d/draftword/v41.decode.log" &&
    grep -qx 'draft=unset' "$d/draftword/other.decode.log" && grep -qx 'residency=unset' "$d/draftword/other.decode.log" ||
    { echo "quality: self-test: a binary's lever pins are not those of its name" >&2; rc=1; }
  QUALITY_RUN=python3 bash "$me" --out "$d/rows" --docs "$d/docs.tsv" --skip 0 --boot 20 --identical-ok --path rows \
    --arm "ref:bin=$d/generate_fake.py" --arm "b:bin=$d/generate_fake.py" -- "$d/fake.py" >"$d/rows.log" 2>&1 || { cat "$d/rows.log"; rc=1; }
  grep -qx 'draft=off' "$d/rows/ref.rows.log" && grep -qx 'xstream=unset' "$d/rows/ref.rows.log" ||
    { echo "quality: self-test: the rows path's pins are not the draft and the residency alone" >&2; rc=1; }
  QUALITY_RUN=python3 bash "$me" --out "$d/bare" --docs "$d/docs.tsv" --skip 0 --boot 20 --identical-ok \
    --arm "ref:bin=$d/generate_fake.py BLOOMERY_XSTREAM=" --arm "b:bin=$d/generate_fake.py" -- "$d/fake.py" >"$d/bare.log" 2>&1 || { cat "$d/bare.log"; rc=1; }
  grep -qx 'xstream=unset' "$d/bare/ref.decode.log" && grep -qx 'draft=off' "$d/bare/ref.decode.log" && grep -qx 'xstream=off' "$d/bare/b.decode.log" ||
    { echo "quality: self-test: an arm's K= did not leave that pin alone unset" >&2; rc=1; }
  # A dead switch: other words, the same dump.
  got=0
  run_in dead --arm ref --arm "dead:FAKE_UNREAD=1" >"$d/dead.log" 2>&1 || got=$?
  [ "$got" = 65 ] || { echo "quality: self-test: a dead switch gave rc $got, expected 65" >&2; rc=1; }
  grep -q 'did not act' "$d/dead.log" || { echo "quality: self-test: rc 65 without the dead-switch refusal" >&2; rc=1; }
  run_in dead --identical-ok --arm ref --arm "dead:FAKE_UNREAD=1" >"$d/deadok.log" 2>&1 || { cat "$d/deadok.log"; rc=1; }
  grep -q '^quality .*variant=.*dead.decode.dump .*identical=1' "$d/dead/score.decode.txt" ||
    { echo "quality: self-test: an identical arm's line does not say identical=1" >&2; rc=1; }
  # An arm's own binary: the noisy stand-in under another name.
  sed 's/"FAKE_SHIFT", "0"/"FAKE_SHIFT", "0.5"/' "$d/fake.py" >"$d/fake2.py"
  run_self --arm ref --arm "other:bin=$d/fake2.py" >"$d/bins.log" 2>&1 || { cat "$d/bins.log"; rc=1; }
  grep 'variant=.*other.decode.dump label=all ' "$d/out/score.decode.txt" | grep -vq 'mean_kld=0.000000 ' ||
    { echo "quality: self-test: an arm's own binary did not run" >&2; rc=1; }
  # The same name, other bytes: a done arm is refused.
  cp "$d/fake2.py" "$d/swap.py"
  run_in swap --arm ref --arm "swapped:bin=$d/swap.py" >"$d/swap.log" 2>&1 || { cat "$d/swap.log"; rc=1; }
  echo "# rebuilt" >>"$d/swap.py"
  got=0
  run_in swap --arm ref --arm "swapped:bin=$d/swap.py" >"$d/swap2.log" 2>&1 || got=$?
  [ "$got" = 65 ] || { echo "quality: self-test: other bytes under one name reused a done arm, rc $got" >&2; rc=1; }
  # The same, on a dump a walk left part-way: the .sig stands before the walk.
  cp "$d/fake2.py" "$d/part.py"
  got=0
  run_in part --arm ref --arm "part:bin=$d/part.py FAKE_STOP=1" >"$d/part.log" 2>&1 || got=$?
  [ "$got" = 7 ] && [ -f "$d/part/part.decode.sig" ] ||
    { echo "quality: self-test: a part-way arm left no .sig, rc $got" >&2; rc=1; }
  echo "# rebuilt" >>"$d/part.py"
  got=0
  run_in part --arm ref --arm "part:bin=$d/part.py FAKE_STOP=1" >"$d/part2.log" 2>&1 || got=$?
  [ "$got" = 65 ] || { echo "quality: self-test: other bytes continued a part-way dump, rc $got" >&2; rc=1; }
  # A dump with no .sig (of no known run) is refused.
  rm -f "$d/part/part.decode.sig"
  got=0
  run_in part --arm ref --arm "part:bin=$d/part.py" >"$d/part3.log" 2>&1 || got=$?
  [ "$got" = 65 ] || { echo "quality: self-test: a dump with no .sig was continued, rc $got" >&2; rc=1; }
  if [ "$rc" = 0 ]; then
    rm -rf "$d"
    echo "quality: self-test ok"
  else
    echo "quality: self-test: its files are in $d" >&2
  fi
  return "$rc"
}

if [ "${1:-}" = "--self-test" ]; then
  me=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
  cd "$(dirname "$me")/.."
  self_test
  exit
fi

out= docs= path=decode skip=32 boot=2000 placement_differs=0 identical_ok=0
arms=() per_doc=()
while [ $# -gt 0 ]; do
  case $1 in
    --out) out=${2:?}; shift 2 ;;
    --docs) docs=${2:?}; shift 2 ;;
    --arm) arms+=("${2:?}"); shift 2 ;;
    --path) path=${2:?}; shift 2 ;;
    --skip) skip=${2:?}; shift 2 ;;
    --boot) boot=${2:?}; shift 2 ;;
    --per-doc) per_doc=(--per-doc); shift ;;
    --placement-differs) placement_differs=1; shift ;;
    --identical-ok) identical_ok=1; shift ;;
    --) shift; break ;;
    *) usage ;;
  esac
done
[ -n "$out" ] && [ -f "$docs" ] && [ ${#arms[@]} -ge 2 ] && [ $# -ge 1 ] || usage
case $path in decode) paths=(decode) ;; prompt) paths=(prompt) ;; warm) paths=(warm) ;; rows) paths=(rows) ;; both) paths=(decode prompt) ;; *) usage ;; esac
bin=$1
shift
mkdir -p "$out"

# The card_experts records a run's log prints (the plan's, the load's), one a line.
placement_of() {
  grep -ahoE 'card_experts[a-z_]*=(\[[^]]*\]|[0-9]+)' "$1" | tr -d ' ' | sort -u || true
}

for p in "${paths[@]}"; do
  names=() ran=()
  for arm in "${arms[@]}"; do
    name=${arm%%:*}
    words=
    [ "$arm" = "$name" ] || words=${arm#*:}
    envs=() extra=() bare=() arm_bin=$bin
    for w in $words; do
      case $w in bin=*) arm_bin=${w#bin=} ;; -*) extra+=("$w") ;; *=) bare+=("${w%=}") ;; *=*) envs+=("$w") ;; *) extra+=("$w") ;; esac
    done
    names+=("$name")
    file=$(file_of "$arm_bin")
    [ -f "$file" ] || { echo "quality: arm $name: no binary $file" >&2; exit 2; }
    sum=$(hash_of "$file")
    # What the arm's dump is of: the token set, the binary's bytes, the command line, the arm's words.
    sig="$(cksum <"$docs") | $sum | $arm_bin $* | $words"
    # What makes the arm the same run as the reference: its bytes and its words.
    ran+=("$sum | $words")
    if [ -e "$out/$name.$p.dump" ] || [ -e "$out/$name.$p.done" ]; then
      if [ ! -e "$out/$name.$p.sig" ] || [ "$(cat "$out/$name.$p.sig")" != "$sig" ]; then
        echo "quality: refused: $out/$name.$p.* is of another token set, binary (sha256 now ${sum:0:12}), command line or arm words; remove it or rename the arm" >&2
        exit 65
      fi
    fi
    if [ -e "$out/$name.$p.done" ]; then
      echo "quality: arm $name ($p) done already (sha256 ${sum:0:12})"
      continue
    fi
    echo "$sig" >"$out/$name.$p.sig"
    echo "quality: arm $name ($p): ${words:-<no words>}, $arm_bin sha256 ${sum:0:12} -> $out/$name.$p.log"
    start=$(date +%s)
    rc=0
    # Only the generate_* bins register these levers; another binary refuses a lever it does not act on.
    case ${arm_bin##*/} in
      *ds41*) pins=(BLOOMERY_RESIDENCY=off) ;;
      generate_*)
        pins=(BLOOMERY_DRAFT=off BLOOMERY_RESIDENCY=off)
        # The family the rows path walks holds every expert on the card and refuses the stream's lever.
        [ "$p" = rows ] || pins+=(BLOOMERY_XSTREAM=off)
        ;;
      *) pins=() ;;
    esac
    # A pin the arm unsets is not set.
    off=()
    for k in ${bare[@]+"${bare[@]}"}; do
      off+=(-u "$k")
      kept=()
      for q in ${pins[@]+"${pins[@]}"}; do [ "${q%%=*}" = "$k" ] || kept+=("$q"); done
      pins=(${kept[@]+"${kept[@]}"})
    done
    env -u BLOOMERY_DRAFT -u BLOOMERY_XSTREAM ${off[@]+"${off[@]}"} ${pins[@]+"${pins[@]}"} ${envs[@]+"${envs[@]}"} \
      ${QUALITY_RUN:-bash tools/gpu-gate.sh} "$arm_bin" "$@" ${extra[@]+"${extra[@]}"} --score-docs "$docs" \
      --score-out "$out/$name.$p.dump" --score-path "$p" >"$out/$name.$p.log" 2>&1 || rc=$?
    if [ "$rc" -ne 0 ]; then
      echo "quality: arm $name ($p) failed rc=$rc; the end of its log:" >&2
      tail -30 "$out/$name.$p.log" >&2
      exit "$rc"
    fi
    : >"$out/$name.$p.done"
    echo "quality: arm $name ($p) done in $(($(date +%s) - start)) s"
    grep -a "^score:" "$out/$name.$p.log" | head -2 || true
  done
  ref=${names[0]}
  tags="$out/tags.$p.txt"
  : >"$tags"
  i=0
  for name in "${names[@]:1}"; do
    i=$((i + 1))
    a=$(placement_of "$out/$ref.$p.log")
    b=$(placement_of "$out/$name.$p.log")
    if [ -z "$a$b" ]; then
      tag=placement=unchecked
      echo "quality: no card_experts record in the logs of $ref and $name: placement unchecked" >&2
    elif [ "$a" = "$b" ]; then
      tag=placement=same
    elif [ "$placement_differs" -eq 0 ]; then
      echo "quality: refused: the card experts of arm $name differ from $ref's ($p); pass --placement-differs to compare them" >&2
      diff <(echo "$a") <(echo "$b") >&2 || true
      exit 65
    else
      tag=placement=differs
    fi
    # The dumps past their header line (it names each arm's own binary facts).
    if cmp -s <(tail -n +2 "$out/$ref.$p.dump") <(tail -n +2 "$out/$name.$p.dump"); then
      if [ "${ran[0]}" != "${ran[$i]}" ] && [ "$identical_ok" -eq 0 ]; then
        echo "quality: refused: arm $name differs from $ref in its binary or words and its dump equals $ref's: the change did not act (pass --identical-ok for a change that must not move a logit)" >&2
        exit 65
      fi
      tag="$tag identical=1"
    fi
    printf '%s\t%s\n' "$out/$name.$p.dump" "$tag" >>"$tags"
  done
  variants=()
  for name in "${names[@]:1}"; do variants+=("$out/$name.$p.dump"); done
  echo "quality: scoring $p against $ref"
  python3 tools/logits-kld.py --boot "$boot" --skip "$skip" --labels "$out/$ref.$p.dump.labels" \
    ${per_doc[@]+"${per_doc[@]}"} "$out/$ref.$p.dump" "${variants[@]}" |
    awk -v tags="$tags" 'BEGIN { while ((getline l < tags) > 0) { split(l, f, "\t"); t[f[1]] = f[2] } }
      /^quality / { for (v in t) if (index($0, "variant=" v " ")) { print $0 " " t[v]; next } } { print }' |
    tee "$out/score.$p.txt"
done
