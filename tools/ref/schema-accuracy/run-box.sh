#!/usr/bin/env bash
# One server under the card's gate lock (tools/gpu-gate.sh), then the arms of a plan file against it, then the server
# stopped. For a box where the server is a binary of the synced tree; any other server is `drive.py --base URL` by hand.
#
#   usage: bash tools/ref/schema-accuracy/run-box.sh WORK SERVER MODEL PLAN [MAXSEC]
#
#   WORK    a directory for data/, build/ and res/ (prepared with prep_data.py and build_prompts.py when data/ is missing)
#   SERVER  a binary under target/release of the tree this runs in (bloomery-serve, bloomery-serve-qwen38, ...)
#   MODEL   the model file: `-m MODEL` for bloomery-serve, `BLOOMERY_REF_MODEL=MODEL` for a seat binary (which takes no
#           -m); the server runs at its serving defaults, one slot, 127.0.0.1
#   PLAN    a file, one arm a line: the arm's name, then the arguments of drive.py (`schema-off --reply schema
#           --thinking off --prompt P8`); blank lines and # lines are skipped
#   MAXSEC  the wall after which no arm starts (default 1500; the 30-minute box ceiling is the caller's)
#
# The runner stops the server by POST /shutdown on loopback and, failing that, by TERM to the pid it captured at start;
# it signals nothing else. Exit 66 a missing file, 75 not ready by the deadline, 70 the server died, 83 the port is taken.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$1 SERVER=$2 MODEL=$3 PLAN=$4 MAXSEC=${5:-1500}
PORT=${SCHEMA_ACCURACY_PORT:-18472}
BIN=target/release/$SERVER
LOG=$WORK/run.log
mkdir -p "$WORK/res"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
[ -x "$BIN" ] || { say "server binary missing: $BIN (build it first)"; exit 66; }
[ -f "$MODEL" ] || { say "model file missing: $MODEL"; exit 66; }
[ -f "$PLAN" ] || { say "plan file missing: $PLAN"; exit 66; }
if ss -ltn 2>/dev/null | grep -q ":$PORT "; then say "port $PORT already listens (not ours to stop)"; exit 83; fi
if [ ! -f "$WORK/data/items.json" ]; then
  python3 "$HERE/prep_data.py" "$WORK" < /dev/null || exit 66
  python3 "$HERE/build_prompts.py" "$WORK" < /dev/null || exit 66
fi
T0=$(date +%s)
DEADLINE=$((T0 + MAXSEC))
SPID=""
cleanup() {
  if [ -n "$SPID" ] && kill -0 "$SPID" 2>/dev/null; then
    curl -s -m 5 -X POST "http://127.0.0.1:$PORT/shutdown" > /dev/null 2>&1
    for _ in $(seq 1 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
    if kill -0 "$SPID" 2>/dev/null; then
      say "no exit 60 s after /shutdown: TERM to the captured pid $SPID"
      kill -TERM "$SPID" 2>/dev/null
      for _ in $(seq 1 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
    fi
    if kill -0 "$SPID" 2>/dev/null; then say "STILL ALIVE after TERM: pid $SPID"; else
      wait "$SPID" 2>/dev/null; say "server stopped (gate wrapper pid $SPID exit $?)"; fi
  fi
}
trap cleanup EXIT
trap 'say "signal, leaving"; exit 143' INT TERM
say "start: server=$SERVER model=$MODEL plan=$PLAN maxsec=$MAXSEC"
say "card before: $(nvidia-smi --query-gpu=name,memory.used,memory.total,power.limit --format=csv,noheader | tr '\n' ';')"
MODEL_ARGS=(); [ "$SERVER" = bloomery-serve ] && MODEL_ARGS=(-m "$MODEL")
env BLOOMERY_REF_MODEL="$MODEL" BLOOMERY_GATE_BOUND=$((MAXSEC + 600)) BLOOMERY_GATE_CARD=${BLOOMERY_GATE_CARD:-any} \
  bash tools/gpu-gate.sh "$SERVER" ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} --host 127.0.0.1 --port "$PORT" > "$WORK/server.log" 2>&1 &
SPID=$!
say "gate wrapper pid $SPID"
while true; do
  if ! kill -0 "$SPID" 2>/dev/null; then
    wait "$SPID"; rc=$?; SPID=""
    say "server died during start (exit $rc); log tail:"; tail -8 "$WORK/server.log" | tee -a "$LOG"; exit 70
  fi
  code=$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2>/dev/null)
  [ "$code" = 200 ] && break
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then say "not ready by the deadline (last health $code); log tail:"; tail -6 "$WORK/server.log" | tee -a "$LOG"; exit 75; fi
  sleep 3
done
say "server ready after $(( $(date +%s) - T0 )) s; card: $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader | tr '\n' ';')"
grep -E 'place|ctx|plan|load |draft|cache' "$WORK/server.log" | head -12 | cut -c1-260 | tee -a "$LOG"
curl -s -m 5 "http://127.0.0.1:$PORT/props" > "$WORK/props.json" 2>/dev/null
while read -r ARM ARGS; do
  case "$ARM" in ''|\#*) continue;; esac
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then say "deadline: arm $ARM not started"; continue; fi
  say "arm $ARM: $ARGS"
  # ARGS is split on spaces (a --extra JSON value carries none); a quoted value goes through eval of the plan line
  eval "python3 \"$HERE/drive.py\" \"$WORK\" --arm \"$ARM\" $ARGS --base http://127.0.0.1:$PORT --deadline $DEADLINE" < /dev/null 2>&1 | tee -a "$LOG"
  say "arm $ARM end"
  if ! kill -0 "$SPID" 2>/dev/null; then say "SERVER DIED during arm $ARM; stopping, no retry"; wait "$SPID"; say "exit $?"; SPID=""; exit 70; fi
done < "$PLAN"
say "arms done, wall $(( $(date +%s) - T0 )) s"
exit 0
