#!/usr/bin/env bash
# item-ladder.sh: round cache046 F3a. The item ladder: four server lives, one tools/ref/item-ladder.py run each.
#
# The timed sitting (the numbers are the server's own `timings`, read under the machine lease, which this runner takes itself, as every
# timing runner does: lease_take after timing_cards_before_lease, the card of the run named in BLOOMERY_LEASE_CARD):
#   BLOOMERY_REMOTE=~/repo/<dir> BLOOMERY_BOX_ENV='BLOOMERY_LEASE_CARD=docs/cards/<slug>.card' tools/box.sh 'bash tools/ref/item-ladder.sh --out DIR'
# (lease_take waits for the timing card's gate lock and for the card to hold no compute process, so no other round's gate starts on the card
# beside the sitting.) It is not lease-hold.sh's child: under BLOOMERY_LEASE_HELD it refuses (64), as lease_take does, for a second lease would
# wait on the one already held.
# The functional smoke (no lease, no number is kept as a result; small prefixes, two server lives), under the card's gate lock:
#   BLOOMERY_REMOTE=~/repo/<dir> tools/box.sh 'bash tools/gpu-gate.sh --executable tools/ref/item-ladder.sh --smoke --out DIR'
#
#   --out DIR     where the logs and data go (default $HOME/.cache/bloomery/f3a-<epoch>); printed first
#   --port P      the loopback port (default 18200)
#   --arms "S1 S2 S3 S4 S5"   the server lives to run, in this order (default all): S1 ctx 262144 --parallel 1 (the depth ladder, the
#                 m ladder, the 200-item pair at one and two clients, the drift cell), S2 ctx 32768 --parallel 1 (the m ladder again),
#                 S3 ctx 262144 --parallel 4, S4 ctx 262144 --parallel 8 (the 200 items at 4 and 8 clients), S5 ctx 262144 --parallel 1
#                 --cache-ram 0 (the depth ladder and the A/A items with no snapshot of a finished item; cut first when the wall runs over)
#   --only A,B    only these cells of each arm and --n N items in each (a shakedown: the banner says no number is a result)
#   --cells deep-m  the item rows at the deep prefix, arm S5 alone (round cache046 b0): m = 256, 13, 2,048 and 256 again at cache_n 131,072, the
#                 prompt cache off, 100 items a cell:  --arms S5 --cells deep-m
#   --smoke       small sizes (python's smoke scale), ctx 32768 for every arm, arms default to "S1 S3"
#   --model FILE  the model file (default the Qwen4-35B-A3B UD-Q4_K_XL first shard)
#
# The lease is its own (a shakedown, --smoke or --only/--n, takes none: nothing it prints is a result). Before each server the runner reads the
# timing card's compute processes: any process there stops the run (75) and names it: ComfyUI and every other round's server are not ours. The
# card's used memory must be back within MEM_SLACK_MIB of the sitting's baseline (read after the lease is taken) before a server starts. The server's pid is captured at spawn
# ($!) and stopped by it. Witness blocks (timing-card.sh's `card` field: card name, power limit, clocks, Xid count since the start,
# driver, binary) bracket every life. Exit: 0 every life ran and every cell kept its invariants; 70 a cell broke one (the tables say
# which); 75 a foreign compute process on the card; 69 a server never answered /health; 64/65 arguments; 64 also under lease-hold.sh and for a
# lease card lease_take refuses (tools/ref/card.py's codes).
set -uo pipefail
# Run from the remote directory (tools/box.sh's cwd): under tools/gpu-gate.sh this file is a link in a private directory, so the tree is
# the working directory, never the script's own.
ROOT=$PWD
HERE=tools/ref
# lease_take refuses inside lease-hold.sh, and a shakedown takes no lease, so the refusal is made here for both.
if [ -n "${BLOOMERY_LEASE_HELD:-}" ]; then
  echo "item-ladder.sh: refused: this run is inside tools/ref/lease-hold.sh (pid $BLOOMERY_LEASE_HELD), which holds the lease; the runner takes its own, and a second one would wait on it: run it without lease-hold.sh" >&2
  exit 64
fi
[ -f "$HERE/item-ladder.py" ] || { echo "item-ladder.sh: run it from the tree's root: no $HERE/item-ladder.py in $ROOT" >&2; exit 65; }

OUT='' PORT=18200 SMOKE=0 ARMS='' ONLY='' NITEMS='' CELLS=default MODEL=/data/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
while [ $# -gt 0 ]; do
  case $1 in
    --out) OUT=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --arms) ARMS=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    --only) ONLY=$2; shift 2 ;;
    --n) NITEMS=$2; shift 2 ;;
    --cells) CELLS=$2; shift 2 ;;
    *) echo "usage: [BLOOMERY_LEASE_CARD=docs/cards/<slug>.card: the lease's card, a timed sitting only] $0 [--smoke] [--out DIR] [--port P] [--arms \"S1 S2 S3 S4 S5\"] [--cells default|deep-m] [--only A,B] [--n N] [--model FILE]" >&2; exit 65 ;;
  esac
done
case $PORT in '' | *[!0-9]*) echo "item-ladder.sh: --port is a whole number" >&2; exit 65 ;; esac
case $CELLS in default | deep-m) ;; *) echo "item-ladder.sh: --cells is default or deep-m, not '$CELLS'" >&2; exit 65 ;; esac
if [ -z "$ARMS" ]; then if [ $SMOKE = 1 ]; then ARMS='S1 S3'; else ARMS='S1 S2 S3 S4 S5'; fi; fi
[ -n "$OUT" ] || OUT=$HOME/.cache/bloomery/f3a-$(date +%s)
mkdir -p "$OUT" || exit 65
BIN=$ROOT/target/release/bloomery-serve
[ -x "$BIN" ] || { echo "item-ladder.sh: no $BIN: build the tree first" >&2; exit 65; }
[ -f "$MODEL" ] || { echo "item-ladder.sh: no model file $MODEL" >&2; exit 65; }
SCALE=full
[ $SMOKE = 0 ] || SCALE=smoke
CELLARGS=()
[ -z "$ONLY" ] || CELLARGS+=(--only "$ONLY")
[ -z "$NITEMS" ] || CELLARGS+=(--n "$NITEMS")
[ "$CELLS" = default ] || CELLARGS+=(--cells "$CELLS")
if [ "$CELLS" = deep-m ] && [ "$ARMS" != S5 ]; then echo "item-ladder.sh: --cells deep-m runs on arm S5 alone: pass --arms S5 (got '$ARMS')" >&2; exit 65; fi
MEM_SLACK_MIB=${BLOOMERY_LADDER_MEM_SLACK_MIB:-128}
# An absolute ceiling beside the baseline relation: the baseline is read at the lease's start, where a peer's process still exiting inflates it (the
# b0 sitting of 2026-12-07 read 510 MiB, then a server loaded 1.3 GiB short and spilled K/V rows to the host); an idle card reads a few MiB.
MEM_MAX_MIB=${BLOOMERY_LADDER_MEM_MAX_MIB:-256}
BOUND=${BLOOMERY_LADDER_BOUND:-1500}

# The timing card, the Xid reader and the witness block are the depth runners' (local mode: the box's one 5090).
TIMING_LOCAL_RUNNER=1
# shellcheck source=tools/ref/timing-card.sh
source "$HERE/timing-card.sh"
WITNESS=(head-open indent card busiest mem pgmajfault)
timing_cards_mode || exit $?
timing_cards_before_lease
# A timed sitting takes the lease: lease_take waits for the timing card's gate lock and for the card to hold no compute process, then the lease is
# held on descriptor 9 until this process and every child it started (the servers) have exited. A shakedown is no measurement: no lease.
if [ $SMOKE = 0 ] && [ -z "$ONLY$NITEMS" ]; then lease_take; fi
BIN_PATH=$BIN BIN_SHA=$(sha256sum "$BIN" | cut -c1-12) BIN_MTIME=$(date -u -r "$BIN" +%FT%TZ)
timing_cards_start

echo "[ladder] out dir $OUT; scale $SCALE; arms: $ARMS; model $MODEL"
echo "[ladder] binary: $BIN_PATH sha256=$BIN_SHA mtime=$BIN_MTIME; version: $("$BIN" --version 2>&1 | head -n 1)"
if [ -n "$ONLY$NITEMS" ] || [ $SMOKE = 1 ]; then
  echo "[ladder] shakedown (smoke scale or --only/--n): no lease, nothing here is a result"
elif [ "$CELLS" = deep-m ]; then
  echo "[ladder] predicted wall [derived]: S5 deep-m ~3.5 min (server load 9 s, calibration probe 8k 2 s, the 131k system message built by recounts ~15 s and prefilled cold ~9 s, dm256 100 x 72 ms = 8 s, dm13 100 x 43 ms = 4 s, dm2048 100 x 250 ms = 25 s, dm256_again 8 s, each cell's prefix request and warm-ups ~2 s); with witnesses and the quiet check ~1 min: 3.5 min (2.5..5), bound ${BOUND} s"
else
  echo "[ladder] predicted wall [derived]: S1 ~5.5 min (load 10 s, d8k 10 s, m ladder 50 s, p1c1 + p1c2 + scores 60 s, d32k 25 s, d128k 45 s, drift 10 s, d128k again 45 s), S2 ~1.3 min, S3 ~1 min, S4 ~0.6 min, S5 ~2 min, witnesses and memory waits ~1.5 min: 12 min (9..17), bound ${BOUND} s a life"
fi

card_apps() { nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader -i "$TIMING_GPU" 2>&1; }
card_mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$TIMING_GPU" 2> /dev/null | head -n 1 | tr -d ' '; }

BASE_MEM=$(card_mem)
case $BASE_MEM in '' | *[!0-9]*) echo "item-ladder.sh: the card's used memory is unreadable ('$BASE_MEM')" >&2; exit 69 ;; esac
echo "[ladder] the sitting's baseline: $BASE_MEM MiB used on the timing card; a server starts when it is back within $MEM_SLACK_MIB MiB"
witness "pre sitting"
SPID='' SRV_ARM=''
stop_server() {
  [ -n "$SPID" ] || return 0
  if kill -0 "$SPID" 2> /dev/null; then
    kill -TERM "$SPID" 2> /dev/null
    for _ in $(seq 1 90); do kill -0 "$SPID" 2> /dev/null || break; sleep 1; done
    kill -0 "$SPID" 2> /dev/null && kill -KILL "$SPID" 2> /dev/null
  fi
  wait "$SPID" 2> /dev/null
  SPID=''
}
# lease_out_clean in the runner's own EXIT trap: a witness runs in a command substitution, whose lease_out_init would otherwise add the
# cleanup to the subshell's own trap and remove the shared capture directory when that subshell ends (seen in the smoke, 2026-12-07).
trap 'stop_server; lease_out_clean' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

rc_all=0
for arm in $ARMS; do
  case $arm in
    S1) ctx=262144 par=1 ;;
    S2) ctx=32768 par=1 ;;
    S3) ctx=262144 par=4 ;;
    S4) ctx=262144 par=8 ;;
    S5) ctx=262144 par=1 ;;
    *) echo "item-ladder.sh: arm '$arm': S1 S2 S3 S4 S5" >&2; exit 65 ;;
  esac
  extra=()
  [ "$arm" != S5 ] || extra=(--cache-ram 0)
  [ $SMOKE = 0 ] || ctx=32768
  apps=$(card_apps)
  if [ -n "$apps" ]; then
    echo "[ladder] STOP: the timing card has compute processes that are not this sitting's before $arm starts: $apps" >&2
    witness "abort before $arm" >&2
    exit 75
  fi
  t0=$SECONDS
  until m=$(card_mem); [ -n "$m" ] && [ "$m" -le $((BASE_MEM + MEM_SLACK_MIB)) ] && [ "$m" -le "$MEM_MAX_MIB" ]; do
    [ $((SECONDS - t0)) -lt 120 ] || { echo "[ladder] the card holds $m MiB, above the baseline $BASE_MEM + $MEM_SLACK_MIB MiB or the ceiling $MEM_MAX_MIB MiB, 120 s after the last server stopped" >&2; exit 69; }
    sleep 2
  done
  # the quiet-machine reading before the life's server starts (build processes, cpu and io pressure); a life that starts busy is tagged
  if ! timeout 400 python3 -I tools/ref/item-ladder.py quiet --wait "${BLOOMERY_LADDER_QUIET_WAIT:-180}" 2>&1 | tee "$OUT/quiet-$arm.log" | tail -n 2; then :; fi
  if grep -q 'NOT QUIET' "$OUT/quiet-$arm.log"; then : > "$OUT/notquiet-$arm"; fi
  slog=$OUT/server-$arm.log
  cmd=(env -u BLOOMERY_REF_MODEL "$BIN" --model qwen38 -m "$MODEL" --parallel "$par" --ctx-size "$ctx" --host 127.0.0.1 --port "$PORT" ${extra[@]+"${extra[@]}"})
  echo "[ladder] $arm: ${cmd[*]}" | tee "$OUT/server-$arm.cmdline"
  witness "pre $arm"
  "${cmd[@]}" > "$slog" 2>&1 &
  SPID=$! SRV_ARM=$arm
  echo "$SPID" > "$OUT/server-$arm.pid"
  t1=$SECONDS
  until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; do
    kill -0 "$SPID" 2> /dev/null || { echo "[ladder] $arm: the server exited before /health answered; its log:" >&2; tail -n 30 "$slog" >&2; exit 69; }
    [ $((SECONDS - t1)) -lt 900 ] || { echo "[ladder] $arm: no /health in 900 s" >&2; exit 69; }
    sleep 1
  done
  echo "[ladder] $arm: loaded in $((SECONDS - t1)) s"
  # the load's own card-bytes verdict: `past` means the card was short of memory (a foreign process held some), and the plan spilled rows to the host
  if ! grep -q 'card bytes phase=load .*verdict=within' "$slog"; then
    echo "[ladder] STOP: $arm loaded on a card that was short of memory (its load line is not verdict=within): a foreign process held it; no cell was run:" >&2
    grep 'card bytes phase=load' "$slog" | cut -c1-400 >&2
    witness "abort at $arm load" >&2
    exit 75
  fi
  grep -E '^(ctx|parallel|plan|residency|load|setup|capture) ' "$slog" | cut -c1-420 > "$OUT/server-$arm.plan.txt"
  cat "$OUT/server-$arm.plan.txt"
  t2=$SECONDS
  timeout --kill-after=10 "$BOUND" python3 -I tools/ref/item-ladder.py cells --port "$PORT" --out "$OUT" --arm "$arm" --scale "$SCALE" --log "$slog" ${CELLARGS[@]+"${CELLARGS[@]}"} 2>&1 | tee "$OUT/cells-$arm.log"
  prc=${PIPESTATUS[0]}
  echo "[ladder] $arm: python rc $prc after $((SECONDS - t2)) s"
  [ "$prc" = 0 ] || rc_all=$prc
  cp "$slog" "$OUT/server-$arm.log.final" 2> /dev/null || true
  grep -c . "$slog" | sed "s/^/[ladder] $arm: server log lines: /"
  stop_server
  witness "post $arm"
  if timing_cards_arm "" ""; then echo "[ladder] $arm: Xid reader and card answer: ok"; else echo "[ladder] $arm: CARD CHECK FAILED: $TWOCARD_WHY"; rc_all=70; fi
done

python3 -I tools/ref/item-ladder.py report --out "$OUT" 2>&1 | tee "$OUT/report.txt"
witness "post sitting"
echo "[ladder] done rc $rc_all"
exit "$rc_all"
