#!/usr/bin/env bash
# Arms of generate_mistral5's plain or drafted decode, alternated round by round inside one lease (the caller's:
# tools/ref/lease-hold.sh --card …, TIMING_GPU exported so the take waits for an empty card). An arm is a binary with its own
# environment, so two builds or two levers of one build compare the same way. On the box:
#
#   tools/ref/lease-hold.sh --card docs/cards/<slug>.card -- bash tools/ref/m5step-ab.sh <model> <ids file> <arm>...
#   arm: label=[NAME=value ...]<binary> [flag ...], e.g. 'wide=target/m5arms/wide', 'spin=BLOOMERY_SPIN=2000000 target/m5arms/wide' or
#        'k3=target/m5arms/wide --draft-mtp 3'
#
# Env: ROUNDS (4), CTX (4608), N (256), DRAFT (off; a BLOOMERY_DRAFT word), BOUND (seconds a load may take, 180).
# A plain load (DRAFT off) runs with BLOOMERY_STEP_STATS=1 (it moved no rate: 7.918 ms a step with it, 7.888 without, 2026-12-22), and a round
# prints its median step wall and the host leg's median and mean a step beside the rate: a rate that moves while the median wall
# stands is a few long steps, one that moves with the leg is the host's.
# The rate is the binary's own wall over its steps after the first id. Round r starts at arm r, so no arm is always first.
# others is the cores the rest of the machine kept busy during the load, on average (/proc/stat less this shell's children): a
# build that started before the lease goes on beside the arms and takes cores from the host's experts.
# Every load's ids are hashed: arms whose ids differ are named, since they ran other experts. An arm that fails or prints no rate
# ends the run with its last lines and exit 1; the first arm is the base of the paired ratios.
set -uo pipefail
[ $# -ge 3 ] || { echo "usage: m5step-ab.sh <model> <ids file> <label=[NAME=value ...]binary>..." >&2; exit 64; }
model=$1 ids=$2
shift 2
arms=("$@")
rounds=${ROUNDS:-4} ctx=${CTX:-4608} n=${N:-256} bound=${BOUND:-180}
out=$(mktemp -d /dev/shm/m5step-ab-XXXXXX)
trap 'rm -rf "$out"' EXIT
run() { # <arm> <tag>: one load of the arm, its log in $out/<tag>
  local spec=$1 tag=$2
  local label=${spec%%=*} words sets=()
  read -r -a words <<< "${spec#*=}"
  while [[ ${words[0]} =~ ^[A-Z_][A-Z0-9_]*= ]]; do
    sets+=("${words[0]}")
    words=("${words[@]:1}")
  done
  local bin=${words[0]}
  words=("${words[@]:1}")
  local stats=()
  [ "${DRAFT:-off}" = off ] && stats=(BLOOMERY_STEP_STATS=1) # the statistics read plain steps
  env BLOOMERY_DRAFT="${DRAFT:-off}" "${stats[@]}" "${sets[@]}" timeout "$bound" "$bin" --placed --ctx "$ctx" -m "$model" \
    --tokens-file "$ids" -n "$n" "${words[@]}" > "$out/$tag" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || ! grep -q '^look: ' "$out/$tag"; then
    echo "m5step-ab: arm $label failed (rc $rc)"
    tail -15 "$out/$tag"
    exit 1
  fi
}
cpu() { # the machine's busy ticks (user, nice, system, irq, softirq) and those of this shell's reaped children
  local -a w
  read -r -a w < /proc/$$/stat
  awk -v own=$((w[15] + w[16])) '/^cpu / { print $2 + $3 + $4 + $7 + $8, own; exit }' /proc/stat
}
for a in "${arms[@]}"; do
  bin=$(sed -E 's/^[^=]*=([A-Z_][A-Z0-9_]*=[^ ]* +)*//; s/ .*//' <<< "$a")
  [ -x "$bin" ] || { echo "m5step-ab: no binary at $bin (arm ${a%%=*})" >&2; exit 2; }
  echo "arm ${a%%=*}: ${a#*=} sha256 $(sha256sum "$bin" | cut -c1-16)"
done
for r in $(seq 0 $((rounds - 1))); do
  for i in $(seq 0 $((${#arms[@]} - 1))); do
    a=${arms[$(((i + r) % ${#arms[@]}))]}
    label=${a%%=*}
    read -r busy0 own0 < <(cpu)
    t0=$EPOCHREALTIME
    run "$a" "$label.$r"
    read -r busy1 own1 < <(cpu)
    others=$(awk -v b0="$busy0" -v b1="$busy1" -v o0="$own0" -v o1="$own1" -v t0="$t0" -v t1="$EPOCHREALTIME" \
      'BEGIN { printf "%.1f", ((b1 - b0) - (o1 - o0)) / 100 / (t1 - t0) }')
    rate=$(sed -n 's/^look: .* steps in .* ms (\([0-9.]*\) tok\/s.*/\1/p' "$out/$label.$r")
    stat=$(sed -n 's/^stat summary .*leg_us_mean=\([0-9.]*\) leg_us_p50=\([0-9.]*\) .*wall_us_p50=\([0-9.]*\) .*/wall p50 \3 leg p50 \2 mean \1 us/p' \
      "$out/$label.$r")
    sum=$(grep '^step [0-9]' "$out/$label.$r" | sha256sum | cut -c1-8)
    echo "round $r $label $rate tok/s ids $sum others ${others} ${stat} $(grep -o '^mtp k=.*' "$out/$label.$r" | cut -c1-200)"
    grep -E '^mtp (host|wall)|^residency: ' "$out/$label.$r"
    echo "$label $r $rate $sum" >> "$out/rates"
  done
done
python3 -I - "$out/rates" "$n" << 'PY'
import statistics, sys
rows = [l.split() for l in open(sys.argv[1])]
labels = list(dict.fromkeys(r[0] for r in rows))
rate = {(l, int(r)): float(v) for l, r, v, _ in rows}
rounds = sorted({r for _, r in rate})
base = labels[0]
t95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}
for l in labels:
    v = [rate[l, r] for r in rounds]
    line = f"{l}: mean {statistics.mean(v):.1f} tok/s ({1e3 / statistics.mean(v):.3f} ms a token) of {[round(x, 1) for x in v]}"
    if l != base and len(rounds) > 1:
        d = [(rate[l, r] / rate[base, r] - 1) * 100 for r in rounds]
        half = t95.get(len(d) - 1, 2.0) * statistics.stdev(d) / len(d) ** 0.5
        line += f"; against {base} paired {statistics.mean(d):+.1f} % +- {half:.1f}"
    print(line)
ids = {l: {s for a, _, _, s in rows if a == l} for l in labels}
print("ids by arm: " + ", ".join(f"{l} {'/'.join(sorted(s))}" for l, s in ids.items()))
PY
