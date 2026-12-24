#!/usr/bin/env bash
# Arms of generate_mistral5's prompt at several lengths, alternated round by round inside one lease (the caller's:
# tools/ref/lease-hold.sh --card …, TIMING_GPU exported so the take waits for an empty card). An arm is a binary with its own
# environment. On the box:
#
#   tools/ref/lease-hold.sh --card docs/cards/<slug>.card -- bash tools/ref/m5prompt-ab.sh <model> <ids file> <arm>...
#   arm: label=[NAME=value ...]<binary>
#
# Env: ROUNDS (3), LENS ("3737 14856"; prompt ids, the file's first), CTX (16896), N (33; ids a prompt, so 32 steps after it,
# whose rate is printed beside the prompt's), DRAFT (off; a BLOOMERY_DRAFT word), BOUND (seconds a load may take, 180).
# A load runs the prompt twice with a reset between (`--again`): cold is a load's first prompt, warm its second, and the two are
# never averaged together. The prompt's rate is the binary's own wall from the call to its first id; "prompt and first step"
# ends with the second id, so it holds what the prompt left for the step to wait for (a bulk prompt's give-back). Every load's ids are
# hashed: arms whose ids differ are named, and each load says whether its second pass gave the first's. The steps after a prompt
# are the experts' moves as much as the kernels', so each pass's residency and host counts stand under its rates. An arm that fails or prints no rate ends the run with its last lines and exit 1; the
# first arm is the base of the paired ratios.
set -uo pipefail
[ $# -ge 3 ] || { echo "usage: m5prompt-ab.sh <model> <ids file> <label=[NAME=value ...]binary>..." >&2; exit 64; }
model=$1 ids=$2
shift 2
arms=("$@")
rounds=${ROUNDS:-3} ctx=${CTX:-16896} n=${N:-33} bound=${BOUND:-180}
read -r -a lens <<< "${LENS:-3737 14856}"
out=$(mktemp -d /dev/shm/m5prompt-ab-XXXXXX)
trap 'rm -rf "$out"' EXIT
for len in "${lens[@]}"; do
  tr -cs '0-9' '\n' < "$ids" | grep . | head -n "$len" | paste -sd, > "$out/ids.$len"
  got=$(tr ',' '\n' < "$out/ids.$len" | wc -l)
  [ "$got" -eq "$len" ] || { echo "m5prompt-ab: $ids holds $got ids, a length asks $len" >&2; exit 65; }
done
for a in "${arms[@]}"; do
  bin=${a##*[= ]}
  [ -x "$bin" ] || { echo "m5prompt-ab: no binary at $bin (arm ${a%%=*})" >&2; exit 2; }
  echo "arm ${a%%=*}: ${a#*=} sha256 $(sha256sum "$bin" | cut -c1-16)"
done
for r in $(seq 0 $((rounds - 1))); do
  for len in "${lens[@]}"; do
    for i in $(seq 0 $((${#arms[@]} - 1))); do
      a=${arms[$(((i + r) % ${#arms[@]}))]}
      label=${a%%=*}
      read -r -a words <<< "${a#*=}"
      bin=${words[-1]}
      unset 'words[-1]'
      log=$out/$label.$len.$r
      env BLOOMERY_DRAFT="${DRAFT:-off}" "${words[@]}" timeout "$bound" "$bin" --placed --ctx "$ctx" -m "$model" \
        --tokens-file "$out/ids.$len" -n "$n" --again > "$log" 2>&1
      rc=$?
      pp=$(sed -n 's/^look: prompt of .* ms (\([0-9.]*\) tok\/s), .*/\1/p' "$log")
      tg=$(sed -n 's/^look: .* steps in .* ms (\([0-9.]*\) tok\/s.*/\1/p' "$log")
      wpp=$(sed -n 's/^again: prompt of .* ms (\([0-9.]*\) tok\/s), .*/\1/p' "$log")
      wtg=$(sed -n 's/^again: .* steps in .* ms (\([0-9.]*\) tok\/s.*/\1/p' "$log")
      thru=$(sed -n 's/^through: .* \([0-9.]*\) ms$/\1/p' "$log")
      wthru=$(sed -n 's/^again: .* through the first step \([0-9.]*\) ms.*/\1/p' "$log")
      same=$(sed -n 's/^again: .*same ids: \([a-z]*\)).*/\1/p' "$log")
      if [ $rc -ne 0 ] || [ -z "$pp" ] || [ -z "$tg" ] || [ -z "$wpp" ] || [ -z "$wtg" ] || [ -z "$thru" ] || [ -z "$wthru" ]; then
        echo "m5prompt-ab: arm $label at $len failed (rc $rc)"
        tail -15 "$log"
        exit 1
      fi
      sum=$(grep '^step [0-9]' "$log" | head -"$n" | sha256sum | cut -c1-8)
      echo "round $r n=$len $label cold pp $pp tg $tg thru $thru ms | warm pp $wpp tg $wtg thru $wthru ms | ids $sum, warm the same: ${same:-?}"
      grep -E '^(again )?(bulk|residency|host a step): ' "$log"
      echo "$len $label $r $pp $tg $sum $wpp $wtg $thru $wthru" >> "$out/rates"
    done
  done
done
python3 -I - "$out/rates" $((n - 1)) << 'PY'
import statistics, sys
rows, steps = [l.split() for l in open(sys.argv[1])], int(sys.argv[2])
arms, lens = list(dict.fromkeys(r[1] for r in rows)), list(dict.fromkeys(r[0] for r in rows))
for n in lens:
    of = {a: [r for r in rows if r[0] == n and r[1] == a] for a in arms}
    for word, pp, tg, thru in (("cold", 3, 4, 8), ("warm", 6, 7, 9)):
        for a in arms:
            rate = [float(r[pp]) for r in of[a]]
            after = [float(r[tg]) for r in of[a]]
            line = f"n={n} {word} {a}: pp mean {statistics.mean(rate):.0f} min {min(rate):.0f} max {max(rate):.0f}"
            line += f" | steps after it {statistics.mean(after):.1f} tok/s"
            both = statistics.mean(float(r[thru]) for r in of[a])
            line += f" | prompt and first step {both:.1f} ms, {1e3 * int(n) / both:.0f} tok/s"
            # A step past the first: the load's steps less what the first took behind the prompt.
            late = lambda r: (steps * 1e3 / float(r[tg]) - float(r[thru]) + 1e3 * int(n) / float(r[pp])) / (steps - 1)
            line += f" | steps 2..{steps} {statistics.mean(late(r) for r in of[a]):.3f} ms"
            if a != arms[0]:
                pairs = list(zip(of[a], of[arms[0]]))
                more = [100 * (late(x) / late(y) - 1) for x, y in pairs]
                line += f" ({statistics.mean(more):+.1f} %, {min(more):+.1f}..{max(more):+.1f})"
                up = [100 * (float(x[pp]) / float(y[pp]) - 1) for x, y in pairs]
                dn = [100 * (float(x[tg]) / float(y[tg]) - 1) for x, y in pairs]
                line += f" | paired pp {statistics.mean(up):+.1f} % ({min(up):+.1f}..{max(up):+.1f})"
                line += f" steps {statistics.mean(dn):+.1f} % ({min(dn):+.1f}..{max(dn):+.1f})"
            print(line)
    sums = {r[5] for r in rows if r[0] == n}
    if len(sums) > 1:
        print(f"n={n}: the first ids differ between loads: {sorted(sums)}")
PY
