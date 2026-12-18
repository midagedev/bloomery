#!/usr/bin/env bash
# labelscore-probe.sh — round c1probe: arm G (generate the label) against arm S (read the label distribution) on one server start.
# Start the tree's target/release/bloomery-serve, fetch the sample (klue/klue ynat) while it loads, run tools/ref/labelscore-probe.py
# against it, stop the server by its captured pid. Run under a card's lock, the way cache-ttl-smoke.sh is:
#
#   BLOOMERY_GATE_BOUND=1500 bash tools/gpu-gate.sh --executable tools/ref/labelscore-probe.sh [--out DIR] [--port P] [--n N] -- \
#       --model qwen38 -m /data/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/<first shard>.gguf --parallel 1 --ctx-size 32768 --cache-ram 0
#
# --out DIR   where the data, logs and results go (default $HOME/.cache/bloomery/c1probe-<epoch>); printed first.
# --port P    the loopback port (default 18192).   --n N   items (default: all 200).   --data FILE   a prepared sample (default: fetched).
# Exit: the python run's code (0 = it ran and printed its result; the kill verdict is in the output, not the exit code), 65 bad argument,
# 69 the server never answered /health (1500 s) or exited first. No timing claim: the ms in the output are the server's own `timings`.
set -u
usage() { echo "usage: $0 [--out DIR] [--port P] [--n N] [--data FILE] -- SERVER-ARGS..." >&2; exit 65; }
out='' port=18192 n=0 data=''
while [ $# -gt 0 ]; do
  case $1 in
    --out) out=$2; shift 2 ;;
    --port) port=$2; shift 2 ;;
    --n) n=$2; shift 2 ;;
    --data) data=$2; shift 2 ;;
    --) shift; break ;;
    *) usage ;;
  esac
done
[ $# -gt 0 ] || usage
case $port$n in '' | *[!0-9]*) echo "--port and --n: whole numbers" >&2; exit 65 ;; esac
bin=target/release/bloomery-serve
[ -x "$bin" ] || { echo "no $bin: build the tree first" >&2; exit 65; }
[ -f tools/ref/labelscore-probe.py ] || { echo "no tools/ref/labelscore-probe.py in $(pwd)" >&2; exit 65; }
[ -n "$out" ] || out=$HOME/.cache/bloomery/c1probe-$(date +%s)
mkdir -p "$out" || exit 65
echo "[c1probe] out dir $out"
card() { nvidia-smi --query-gpu=name,power.limit --format=csv,noheader 2>&1; echo "compute processes:"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>&1; }
{ echo "# start $(date -u +%FT%TZ)"; card; } > "$out/nvidia-start.txt"
cat "$out/nvidia-start.txt"
# BLOOMERY_REF_MODEL (tools/box.sh sets a default) would name a second model: the server takes -m alone.
cmd=("$bin" "$@" --host 127.0.0.1 --port "$port")
env -u BLOOMERY_REF_MODEL "${cmd[@]}" > "$out/server.log" 2>&1 &
spid=$!
ppid=''
stop() {
  [ -z "$ppid" ] || kill "$ppid" 2>/dev/null
  if kill -0 "$spid" 2>/dev/null; then
    kill "$spid" 2>/dev/null
    for _ in $(seq 1 60); do kill -0 "$spid" 2>/dev/null || break; sleep 1; done
    kill -9 "$spid" 2>/dev/null
  fi
  { echo "# end $(date -u +%FT%TZ)"; card; } > "$out/nvidia-end.txt" 2>&1
}
trap stop EXIT
echo "[c1probe] server pid $spid: ${cmd[*]}"
echo "${cmd[*]}" > "$out/server-cmdline.txt"
if [ -z "$data" ]; then
  data=$out/data.json
  # the fetch overlaps the load (the API answers one request a second)
  python3 -I tools/ref/labelscore-probe.py prepare --out "$data" > "$out/prepare.log" 2>&1 &
  ppid=$!
fi
t0=$SECONDS
until curl -sf "http://127.0.0.1:$port/health" > /dev/null 2>&1; do
  kill -0 "$spid" 2>/dev/null || { echo "[c1probe] the server exited before /health answered; its log:"; tail -n 30 "$out/server.log"; exit 69; }
  [ $((SECONDS - t0)) -lt 1500 ] || { echo "[c1probe] no /health in 1500 s; its log:"; tail -n 30 "$out/server.log"; exit 69; }
  sleep 2
done
echo "[c1probe] loaded in $((SECONDS - t0)) s"
grep -m1 'listening' "$out/server.log" || true
grep -E 'plan|parallel|ctx|nvtier|cache-ram|prompt cache|draft' "$out/server.log" | head -n 20 > "$out/server-plan.txt"
if [ -n "$ppid" ]; then
  wait "$ppid" || { echo "[c1probe] the sample fetch failed:"; cat "$out/prepare.log"; ppid=''; exit 66; }
  ppid=''
  cat "$out/prepare.log"
fi
t1=$SECONDS
nargs=()
[ "$n" = 0 ] || nargs=(--n "$n")
python3 -I tools/ref/labelscore-probe.py run --port "$port" --data "$data" --out "$out" ${nargs[@]+"${nargs[@]}"}
rc=$?
echo "[c1probe] python rc $rc after $((SECONDS - t1)) s of probe; server log lines of interest:"
cat "$out/server-plan.txt"
exit "$rc"
