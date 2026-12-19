#!/usr/bin/env bash
# first-call-serve.sh — start the tree's target/release/bloomery-serve on a model, replay one chat body through
# tools/ref/first-call.py against it, and stop the server. Run it under a card's lock, the way a gate is run (the recipe
# builds the server first):
#
#   bash tools/gpu-gate.sh --executable tools/ref/first-call-serve.sh BODY.json N OUT.jsonl [--port P] [first-call.py options] -- \
#       -m /models/<file>.gguf
#
# Everything before `--` after the three words goes to first-call.py (`--max-tokens M`, `--band NAME=LO:HI` ...), except
# `--port P` (the loopback port, default 18192); everything after it is the server's arguments. Exit: first-call.py's
# (0 bands hold, 1 a band red, 2 a bad argument, 3 a sample failed by name), 65 for a bad argument here, 69 when the server
# never answers /health (1200 s) or exits first. The server is stopped by the pid captured at its start, at the end or by a
# trap on exit. Its log path and the replay's own lines are printed; the counts are first-call.py's RESULT line.
set -u
usage() { echo "usage: $0 BODY.json N OUT.jsonl [--port P] [first-call.py options] -- SERVER-ARGS..." >&2; exit 65; }
[ $# -ge 4 ] || usage
body=$1 n=$2 out=$3; shift 3
port=18192 client=()
while [ $# -gt 0 ]; do
  case $1 in
    --port) port=$2; shift 2 ;;
    --) shift; break ;;
    *) client+=("$1"); shift ;;
  esac
done
[ $# -gt 0 ] || usage
[ -f "$body" ] || { echo "no body file $body" >&2; exit 65; }
bin=target/release/bloomery-serve
[ -x "$bin" ] || { echo "no $bin: build the tree first" >&2; exit 65; }
log=$(mktemp -t first-call-serve.XXXXXX)
# BLOOMERY_REF_MODEL (tools/box.sh sets a default) would name a second model: the server takes -m alone.
env -u BLOOMERY_REF_MODEL "$bin" "$@" --host 127.0.0.1 --port "$port" > "$log" 2>&1 &
spid=$!
stop() {
  kill -0 "$spid" 2>/dev/null || return 0
  kill "$spid" 2>/dev/null
  for _ in $(seq 1 60); do kill -0 "$spid" 2>/dev/null || return 0; sleep 1; done
  kill -9 "$spid" 2>/dev/null
}
trap stop EXIT
echo "[first-call] server pid $spid: $bin $* --host 127.0.0.1 --port $port (log $log)"
t0=$SECONDS
until curl -sf "http://127.0.0.1:$port/health" > /dev/null 2>&1; do
  kill -0 "$spid" 2>/dev/null || { echo "[first-call] the server exited before /health answered; its log:"; tail -n 20 "$log"; exit 69; }
  [ $((SECONDS - t0)) -lt 1200 ] || { echo "[first-call] no /health in 1200 s; its log:"; tail -n 20 "$log"; exit 69; }
  sleep 2
done
echo "[first-call] loaded in $((SECONDS - t0)) s"
grep -m1 'listening' "$log" || true
python3 tools/ref/first-call.py "http://127.0.0.1:$port" "$body" "$n" "$out" "${client[@]}"
rc=$?
echo "[first-call] first-call.py exit $rc"
exit "$rc"
