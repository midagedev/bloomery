#!/usr/bin/env bash
# turns-timed.sh — one timed row of the agent-turn session (tools/ref/turns-serve.py) against one fresh bloomery-serve, under the
# timing lease with a prediction card, on the box's one card (local mode, the card in view). A reading of what a tool turn's
# prefill costs with and without the seat's kept prefix: the client's cache-on arm and its cache-off arm are the same requests.
#
#   BLOOMERY_LEASE_CARD=docs/cards/<slug>.card tools/ref/turns-timed.sh -m FILE [-t TURNS] [-o OUT.json] [-- <server flags…>]
#
# The server is target/release/bloomery-serve --model nemotron at the serving defaults beside what follows `--`, under `timeout
# --kill-after=10 $LEASE_ARM_BOUND` (BLOOMERY_ARM_BOUND, default 900 s) so a hung server never keeps the lease (fd 9) past the bound;
# its binary must be newer than its sources (timing-card.sh's assert_fresh_binary). TURNS defaults to 5. The client's knobs are
# TURNS_SYSTEM_LINES and TURNS_BLOCK_LINES (turns-serve.py's header). Exit: the client's, 64 for a bad
# argument, 69 when the server never answers /health, the lease's and the guards' own codes before it starts.
set -uo pipefail
__d=${BASH_SOURCE[0]%/*}
[ "$__d" != "${BASH_SOURCE[0]}" ] || __d=.
ROOT=$(cd "$__d/../.." && pwd)
HERE=$ROOT/tools/ref
unset __d
cd "$ROOT" || exit 2

file='' turns=5 out='' server_args=()
while [ $# -gt 0 ]; do
  case $1 in
    -m) file=${2:?}; shift 2 ;;
    -t) turns=${2:?}; shift 2 ;;
    -o) out=${2:?}; shift 2 ;;
    --) shift; server_args=("$@"); break ;;
    *) echo "usage: tools/ref/turns-timed.sh -m FILE [-t TURNS] [-o OUT.json] [-- <server flags…>]" >&2; exit 64 ;;
  esac
done
[ -n "$file" ] && [ -f "$file" ] || { echo "turns-timed.sh: -m names no file: '$file'" >&2; exit 64; }
case $turns in '' | *[!0-9]*) echo "turns-timed.sh: -t is a number of turns" >&2; exit 64 ;; esac
[ -n "$out" ] || out=$(mktemp -t turns-timed.XXXXXX.json)

# shellcheck source=tools/ref/timing-card.sh
TIMING_LOCAL_RUNNER=1 source "$HERE/timing-card.sh"
[ -z "$TIMING_LOCAL" ] || [ -z "$TIMING_CARDS_WHY" ] || { echo "turns-timed.sh: $TIMING_CARDS_WHY" >&2; exit 64; }
assert_fresh_binary target/release/bloomery-serve || exit $?

PORT=${TURNS_TIMED_PORT:-18192}
LOG=$(mktemp -t turns-timed-serve.XXXXXX.log)
spid=''
stop_server() {
  [ -z "$spid" ] || { kill "$spid" 2> /dev/null; wait "$spid" 2> /dev/null; }
  spid=''
}
trap stop_server EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

timing_cards_before_lease
lease_take
timing_cards_start
echo "[config] model=$file turns=$turns port=$PORT system_lines=${TURNS_SYSTEM_LINES:-0} block_lines=${TURNS_BLOCK_LINES:-36} server_args=${server_args[*]:-} out=$out log=$LOG"
witness pre
guard_other

timeout --kill-after=10 "$LEASE_ARM_BOUND" env -u BLOOMERY_REF_MODEL target/release/bloomery-serve --model nemotron -m "$file" --host 127.0.0.1 --port "$PORT" ${server_args[@]+"${server_args[@]}"} > "$LOG" 2>&1 &
spid=$!
t0=$SECONDS
until curl -sf -o /dev/null --max-time 10 "http://127.0.0.1:$PORT/health"; do
  kill -0 "$spid" 2> /dev/null || { echo "[server] exited before /health; its log:"; tail -n 20 "$LOG"; spid=''; witness post; exit 69; }
  [ $((SECONDS - t0)) -lt 900 ] || { echo "[server] no /health in 900 s; its log:"; tail -n 20 "$LOG"; exit 69; }
  sleep 1
done
echo "[server] /health after $((SECONDS - t0)) s; $(grep -m1 'listening on' "$LOG")"
grep -E 'load|ctx|checkpoint' "$LOG" | head -8 | cut -c1-260

rc=0
BLOOMERY_URL="http://127.0.0.1:$PORT" timeout 1200 python3 "$HERE/turns-serve.py" "$out" "$turns" || rc=$?
echo "[client] exit $rc"
witness post
if ! timing_cards_arm; then
  echo "[timing-card] the row fails: $TWOCARD_WHY" >&2
  rc=${rc:-1}
  [ "$rc" != 0 ] || rc=1
fi
stop_server
echo "[server] log tail:"
tail -n 6 "$LOG" | cut -c1-240
exit "$rc"
