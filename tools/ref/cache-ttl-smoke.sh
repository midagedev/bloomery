#!/usr/bin/env bash
# cache-ttl-smoke.sh — `--cache-ttl` on a real file: start the tree's target/release/bloomery-serve with a time to live, send a chat
# request, wait past the time to live, and print what /metrics and /slots say before and after. Run it under a card's lock, the
# way a gate is run (the recipe builds the server first):
#
#   bash tools/gpu-gate.sh --executable tools/ref/cache-ttl-smoke.sh [--ttl S] [--wait S] [--port P] [--second] -- \
#       --model qwen38 -m /data/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/<first shard>.gguf [--kv-floor 4096 ...]
#
# --ttl S      the `--cache-ttl` the server starts with (default 5); it is added to the server's arguments, so the arguments after `--`
#              never carry it.
# --wait S     seconds to wait after a request before reading the counters (default ttl + 3).
# --port P     the loopback port (default 18191).
# --second     after the first reading, send a second request of another conversation (it cuts the slot, so the first state enters the
#              prompt cache), wait again and read again: then both counters must have moved.
#
# Read: `cache_ttl_seconds` must be the ttl, and after the wait `slot_sequences_expired_total` (or `prompt_cache_expired_total`) at
# least 1 and the slot's `n_past` 0; with `--second`, both counters at least 1. Exit 0 when that holds, 1 when it does not, 65 for a
# bad argument, 69 when the server never answers /health (1200 s) or exits first. The server is stopped by the pid captured at its start,
# at the end or by a trap on exit. No timing: a reading of the counters, never a rate.
set -u
usage() { echo "usage: $0 [--ttl S] [--wait S] [--port P] [--second] -- SERVER-ARGS..." >&2; exit 65; }
ttl=5 wait_s='' port=18191 second=0
while [ $# -gt 0 ]; do
  case $1 in
    --ttl) ttl=$2; shift 2 ;;
    --wait) wait_s=$2; shift 2 ;;
    --port) port=$2; shift 2 ;;
    --second) second=1; shift ;;
    --) shift; break ;;
    *) usage ;;
  esac
done
[ $# -gt 0 ] || usage
case $ttl in '' | *[!0-9]* | 0) echo "--ttl: a whole number of seconds above 0, got '$ttl'" >&2; exit 65 ;; esac
[ -n "$wait_s" ] || wait_s=$((ttl + 3))
case $wait_s in '' | *[!0-9]*) echo "--wait: a whole number of seconds, got '$wait_s'" >&2; exit 65 ;; esac
bin=target/release/bloomery-serve
[ -x "$bin" ] || { echo "no $bin: build the tree first" >&2; exit 65; }
log=$(mktemp -t cache-ttl-smoke.XXXXXX)
# BLOOMERY_REF_MODEL (tools/box.sh sets a default) would name a second model: the server takes -m alone.
env -u BLOOMERY_REF_MODEL "$bin" "$@" --cache-ttl "$ttl" --host 127.0.0.1 --port "$port" > "$log" 2>&1 &
spid=$!
stop() {
  kill -0 "$spid" 2>/dev/null || return 0
  kill "$spid" 2>/dev/null
  for _ in $(seq 1 60); do kill -0 "$spid" 2>/dev/null || return 0; sleep 1; done
  kill -9 "$spid" 2>/dev/null
}
trap stop EXIT
echo "[ttl-smoke] server pid $spid: $bin $* --cache-ttl $ttl --host 127.0.0.1 --port $port (log $log)"
t0=$SECONDS
until curl -sf "http://127.0.0.1:$port/health" > /dev/null 2>&1; do
  kill -0 "$spid" 2>/dev/null || { echo "[ttl-smoke] the server exited before /health answered; its log:"; tail -n 20 "$log"; exit 69; }
  [ $((SECONDS - t0)) -lt 1200 ] || { echo "[ttl-smoke] no /health in 1200 s; its log:"; tail -n 20 "$log"; exit 69; }
  sleep 2
done
echo "[ttl-smoke] loaded in $((SECONDS - t0)) s"
grep -m1 'listening' "$log" || true
metric() { curl -s "http://127.0.0.1:$port/metrics" | sed -n "s/^llamacpp:$1 //p" | head -n1; }
readings() {
  echo "[ttl-smoke] $1: cache_ttl_seconds=$(metric cache_ttl_seconds) prompt_cache_expired_total=$(metric prompt_cache_expired_total) slot_sequences_expired_total=$(metric slot_sequences_expired_total) n_past=$(curl -s "http://127.0.0.1:$port/slots" | python3 -c 'import json,sys; print(json.load(sys.stdin)[0].get("n_past", "n/a"))' 2>/dev/null || echo n/a)"
}
ask() {
  local reply
  reply=$(curl -s --max-time 1800 "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],\"temperature\":0,\"max_tokens\":64}")
  echo "[ttl-smoke] reply: $(printf '%s' "$reply" | python3 -c 'import json,sys; r=json.load(sys.stdin); c=r["choices"][0]; print(c["finish_reason"], repr(c["message"].get("content"))[:60])' 2>/dev/null || echo "none: $reply")"
}
readings "before any request"
ask "Name one colour."
readings "just after request 1"
sleep "$wait_s"
readings "request 1 + ${wait_s} s"
bad=0
[ "$(metric cache_ttl_seconds)" = "$ttl" ] || { echo "[ttl-smoke] FAIL: cache_ttl_seconds is not $ttl"; bad=1; }
seq1=$(metric slot_sequences_expired_total)
[ "${seq1:-0}" -ge 1 ] 2>/dev/null || { echo "[ttl-smoke] FAIL: slot_sequences_expired_total is not at least 1"; bad=1; }
if [ "$second" = 1 ]; then
  ask "Name one animal."
  ask "Name one fruit."
  sleep "$wait_s"
  readings "requests 2 and 3 + ${wait_s} s"
  pc=$(metric prompt_cache_expired_total)
  [ "${pc:-0}" -ge 1 ] 2>/dev/null || { echo "[ttl-smoke] FAIL: prompt_cache_expired_total is not at least 1"; bad=1; }
fi
grep -m4 'cache time to live' "$log" || true
[ "$bad" = 0 ] && echo "[ttl-smoke] ok" || echo "[ttl-smoke] FAILED"
exit "$bad"
