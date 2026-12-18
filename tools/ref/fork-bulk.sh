#!/usr/bin/env bash
# The bulk run of docs/serving.md section 6 on the Qwen3.8 seat, as a functional check (no lease, no timing): fork a base and
# a base with an image example, send 20 classification items by name two at a time, clear the base and send more; then the
# same 20 whole to a fresh server, and compare (tools/ref/fork-bulk.py).
#
#   BLOOMERY_MODEL=qwen4exp tools/box.sh 'cargo oxide build --arch sm_120a -- -p bloomery-gpu-gates --features deepseek41,gemma-embedding2,hf,vision --release --bin bloomery-serve-qwen38 &&
#     bash tools/ref/fork-bulk.sh $HOME/fork-bulk/<stamp> --mmproj /data/models/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf'
#   bash tools/ref/fork-bulk.sh <out dir> --mmproj FILE [--ctx-size N] [--parallel N] [--items N] [--base-tokens N] [--also DIR]
#   --also DIR: an earlier run's out dir; its whole.json is compared with this run's (the whole arm twice).
#
# The model file is BLOOMERY_REF_MODEL, which tools/box.sh exports from the profile. Both servers run under tools/gpu-gate.sh
# (the card's lock and a bound, BLOOMERY_GATE_BOUND, 1800 s here), started with their pids captured at spawn; each is stopped
# by TERM to the pid /props reports. `--slot-save-path` names an empty directory under the out dir: the slot erasures the
# restored pass makes need it, and nothing is saved there. The out dir is outside the synced tree: it holds each server's log, cached.json,
# whole.json and the compare lines. Exit 0 when every check printed PASS.
set -uo pipefail

die() {
  local rc=$1
  shift
  echo "fork-bulk.sh: $*" >&2
  exit "$rc"
}

out=${1:-}
[ -n "$out" ] || die 64 "usage: fork-bulk.sh <out dir> --mmproj FILE [--ctx-size N] [--parallel N] [--items N] [--base-tokens N] [--also DIR]"
shift
ctx=32768 par=2 items=20 base_tokens=2000 mmproj= also=
while [ $# -gt 0 ]; do
  case $1 in
    --mmproj | --ctx-size | --parallel | --items | --base-tokens | --also)
      [ $# -ge 2 ] || die 64 "$1 takes a value"
      case $1 in
        --mmproj) mmproj=$2 ;;
        --ctx-size) ctx=$2 ;;
        --parallel) par=$2 ;;
        --items) items=$2 ;;
        --also) also=$2 ;;
        *) base_tokens=$2 ;;
      esac
      shift 2
      ;;
    *) die 64 "unknown argument '$1'" ;;
  esac
done
case $out in /*) ;; *) die 64 "the out dir is an absolute path outside the synced tree, got '$out'" ;; esac
case $out/ in "$PWD"/*) die 64 "the out dir $out is inside the synced tree $PWD (rsync --delete would remove it)" ;; esac
[ ! -e "$out" ] || die 64 "the out dir $out exists: a run writes a new one"
[ -n "$mmproj" ] && [ -r "$mmproj" ] || die 66 "--mmproj FILE names no readable file ('$mmproj')"
[ -n "${BLOOMERY_REF_MODEL:-}" ] || die 64 "BLOOMERY_REF_MODEL is unset: run under BLOOMERY_MODEL=<profile> tools/box.sh"
[ -x target/release/bloomery-serve-qwen38 ] || die 66 "no target/release/bloomery-serve-qwen38: build it first"
mkdir -p "$out" "$out/slots" || die 73 "cannot create $out"

G='' ADDR='' SPID=''
serve_start() {
  local name=$1 waited=0 i=0
  : > "$out/$name.log"
  BLOOMERY_GATE_BOUND=${BLOOMERY_GATE_BOUND:-1800} bash tools/gpu-gate.sh bloomery-serve-qwen38 --host 127.0.0.1 --port 0 \
    --ctx-size "$ctx" --parallel "$par" --mmproj "$mmproj" --slot-save-path "$out/slots" > "$out/$name.log" 2>&1 &
  G=$!
  echo "$G" > "$out/$name.gate.pid"
  ADDR=
  while [ -z "$ADDR" ]; do
    ADDR=$(sed -n 's/.* listening on http:\/\/\([^ ]*\).*/\1/p' "$out/$name.log" | head -n 1)
    [ -z "$ADDR" ] || break
    kill -0 "$G" 2> /dev/null || { wait "$G"; die 1 "the $name server ended before it listened (rc $?): $(tail -n 3 "$out/$name.log" | tr '\n' ' ')"; }
    [ "$waited" -lt 1500 ] || die 75 "the $name server did not listen in 1500 s (a card lock wait or a slow load; its pid is $G)"
    sleep 2
    waited=$((waited + 2))
  done
  until SPID=$(curl -sf "http://$ADDR/props" | python3 -c 'import json,sys; print(json.load(sys.stdin)["engine"]["server_pid"])' 2> /dev/null) && [ -n "$SPID" ]; do
    [ "$i" -lt 60 ] || die 1 "no engine.server_pid from http://$ADDR/props"
    sleep 1
    i=$((i + 1))
  done
  echo "$SPID" > "$out/$name.server.pid"
  echo "$name server: http://$ADDR pid $SPID gate $G card: $(grep -m1 '^plan ' "$out/$name.log" | cut -c1-200)"
}
serve_stop() {
  local i=0
  kill -TERM "$SPID" 2> /dev/null || kill -TERM "$G" 2> /dev/null || true
  while kill -0 "$G" 2> /dev/null; do
    [ "$i" -lt 60 ] || { kill -KILL "$SPID" 2> /dev/null || true; kill -KILL "$G" 2> /dev/null || true; break; }
    sleep 1
    i=$((i + 1))
  done
  wait "$G" 2> /dev/null
  echo "server stopped (gate runner rc $?; 143 is this script's TERM)"
}
trap 'serve_stop' EXIT

py=tools/ref/fork-bulk.py
rc=0
serve_start cached
python3 "$py" cached "http://$ADDR" "$out" --items "$items" --width "$par" --slots "$par" --base-tokens "$base_tokens" | tee "$out/cached.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
serve_stop
trap - EXIT
# The tower runs once, in the fork that carries the image: one `encode` line in the server's log.
enc=$(grep -c 'encode images=' "$out/cached.log")
if [ "$enc" -eq 1 ]; then echo "check encoder_ran_once_in_the_server_log: PASS 1 line"; else echo "check encoder_ran_once_in_the_server_log: FAIL $enc lines"; rc=1; fi
serve_start whole
trap 'serve_stop' EXIT
python3 "$py" whole "http://$ADDR" "$out" --items "$items" --width "$par" --slots "$par" --base-tokens "$base_tokens" | tee "$out/whole.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
serve_stop
trap - EXIT
python3 "$py" compare "$out" ${also:+--also "$also"} | tee "$out/compare.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
echo "fork-bulk.sh: $([ "$rc" -eq 0 ] && echo PASS || echo FAIL) (out $out)"
exit "$rc"
