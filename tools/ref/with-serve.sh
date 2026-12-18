#!/usr/bin/env bash
# with-serve.sh — start the tree's target/release/bloomery-serve on a loopback port, wait for /health, run one client command
# against it with BLOOMERY_URL set (http://127.0.0.1:PORT), then stop the server. Run it under a card's lock, the way a gate is
# run (the recipe or the caller builds the server first):
#
#   bash tools/gpu-gate.sh --executable tools/ref/with-serve.sh [--port P] [--log FILE] -- <server args…> ::: <client command…>
#
# --port P     the loopback port (default 18192).
# --log FILE   the server's stdout and stderr (default a mktemp file); printed at the start.
#
# The client runs in the current directory with the server's address in BLOOMERY_URL; its exit code is this script's. The server
# is stopped by the pid captured at its start, at the end or by a trap on exit; its last 20 log lines are printed when it exits
# before /health answers. Exit 65 for a bad argument, 69 when the server never answers /health (1200 s) or exits first.
# BLOOMERY_REF_MODEL (tools/box.sh sets a default) would name a second model: the server takes -m alone. No timing: a client
# that prints a rate prints the server's own counters, a reading, never a sitting number.
set -euo pipefail

usage() {
  echo "usage: $0 [--port P] [--log FILE] -- <server args…> ::: <client command…>" >&2
  exit 65
}
port=18192 log=''
while [ $# -gt 0 ]; do
  case $1 in
    --port) port=${2:?}; shift 2 ;;
    --log) log=${2:?}; shift 2 ;;
    --) shift; break ;;
    *) usage ;;
  esac
done
server=()
while [ $# -gt 0 ] && [ "$1" != ':::' ]; do
  server+=("$1")
  shift
done
[ "${1:-}" = ':::' ] || usage
shift
[ ${#server[@]} -gt 0 ] && [ $# -gt 0 ] || usage
# The run-private copy gpu-gate.sh made sits beside the script; the server is the tree's.
bin=target/release/bloomery-serve
[ -x "$bin" ] || { echo "no $bin: build the tree first" >&2; exit 65; }
[ -n "$log" ] || log=$(mktemp -t with-serve.XXXXXX)
env -u BLOOMERY_REF_MODEL "$bin" "${server[@]}" --host 127.0.0.1 --port "$port" > "$log" 2>&1 &
spid=$!
trap 'kill "$spid" 2>/dev/null; wait "$spid" 2>/dev/null || true' EXIT
echo "[with-serve] server pid $spid: $bin ${server[*]} --host 127.0.0.1 --port $port (log $log)"
t0=$SECONDS
until curl -sf "http://127.0.0.1:$port/health" > /dev/null 2>&1; do
  kill -0 "$spid" 2>/dev/null || { echo "[with-serve] the server exited before /health answered; its log:"; tail -n 20 "$log"; exit 69; }
  [ $((SECONDS - t0)) -lt 1200 ] || { echo "[with-serve] no /health in 1200 s; its log:"; tail -n 20 "$log"; exit 69; }
  sleep 2
done
echo "[with-serve] /health after $((SECONDS - t0)) s"
rc=0
BLOOMERY_URL="http://127.0.0.1:$port" "$@" || rc=$?
echo "[with-serve] client exit $rc"
exit "$rc"
