#!/usr/bin/env bash
# The replay census of one served prompt pass: starts target/release/bloomery-serve (built with BLOOMERY_MMA_CENSUS=1, which
# makes the MMA tile print one line a launch and one a replaying block, crates/gpu/src/gemm/f32tile.rs) on MODEL at its serving
# defaults, sends each PROMPT_FILE (a comma list) once as a completion of one token, stops the server it started, and prints the census
# (tools/ref/mma-census.py). It runs under the card's gate lock, which owns the bound:
#
#   BLOOMERY_GATE_BOUND=2400 bash tools/gpu-gate.sh --executable tools/ref/mma-census.sh MODEL PROMPT_FILE OUT [serve args...]
#
# OUT is a path prefix: OUT.server.log (the server's output, the census lines in it), OUT.resp.json (the completion). Keep OUT and the
# prompt files off `target/` (a read-only box command may not name it), e.g. under /dev/shm/<round>/. The census build is
# `BLOOMERY_MMA_CENSUS=1 cargo oxide build ...` (a build variable of crates/gpu/build.rs: never export it where the server runs, which
# would refuse it as an unregistered lever).
# A `BLOOMERY_*` variable in the environment is read by the server as a lever and refused when unregistered, so this script's own knobs
# are CENSUS_READY (seconds to wait for /health, default 1500) and CENSUS_SERVE_BIN.
# Not a timing run: the lines count blocks, which timing does not change. No lease.
# Exit: 0 the census printed; 2 the server did not come up (its log tail is printed) or the log holds no census line; 64 usage.
set -euo pipefail
[ "$#" -ge 3 ] || { echo "usage: mma-census.sh MODEL PROMPT_FILE OUT [serve args...]" >&2; exit 64; }
model=$1 prompt=$2 out=$3
shift 3
bin=${CENSUS_SERVE_BIN:-target/release/bloomery-serve}
[ -x "$bin" ] || { echo "mma-census: $bin is not built (cargo oxide build ... --bin bloomery-serve with BLOOMERY_MMA_CENSUS=1)" >&2; exit 64; }
ready=${CENSUS_READY:-1500}
port=$(python3 -I -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
stdbuf -oL -eL "$bin" -m "$model" --host 127.0.0.1 --port "$port" "$@" >"$out.server.log" 2>&1 &
sp=$!
stop() {
    kill -0 "$sp" 2>/dev/null || return 0
    kill -TERM "$sp" 2>/dev/null || true
    for _ in $(seq 1 60); do kill -0 "$sp" 2>/dev/null || return 0; sleep 1; done
    kill -KILL "$sp" 2>/dev/null || true
}
trap stop EXIT
up=0
for _ in $(seq 1 "$ready"); do
    kill -0 "$sp" 2>/dev/null || { echo "mma-census: the server exited before it was up" >&2; tail -n 20 "$out.server.log" >&2; exit 2; }
    if curl -sf -m 5 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then up=1; break; fi
    sleep 1
done
[ "$up" = 1 ] || { echo "mma-census: the server was not up after ${ready}s" >&2; tail -n 20 "$out.server.log" >&2; exit 2; }
IFS=, read -r -a prompts <<<"$prompt"
for pf in "${prompts[@]}"; do
    python3 -I - "$pf" >"$out.req.json" <<'PY'
import json, sys
print(json.dumps({"model": "census", "prompt": open(sys.argv[1]).read(), "max_tokens": 1, "temperature": 0, "cache_prompt": False}))
PY
    t0=$(date +%s)
    curl -s -m 900 -X POST "http://127.0.0.1:$port/v1/completions" -H 'content-type: application/json' --data-binary "@$out.req.json" >"$out.resp.json"
    echo "mma-census: $pf: completion in $(( $(date +%s) - t0 )) s: $(python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("usage") or d)' "$out.resp.json" 2>&1 | cut -c1-200)"
done
stop
trap - EXIT
python3 -I tools/ref/mma-census.py "$out.server.log" --label "$(basename "$model")"
