#!/usr/bin/env bash
# One nsys trace of a serve seat's decode: the graph replays of `bloomery-serve`, one /completion of D ids and N tokens, and the
# per-kernel table of a replay (a probe, not a timing runner: tools/ref/nsys-gpu.sh drives the generate_* bins only). Run it under
# the lease on the box, with a prediction card:
#
#   BLOOMERY_BOX_ENV='BLOOMERY_MODEL=muse-glimmer,BLOOMERY_REF_MODEL=/models/Muse-Glimmer-1.5-30B-NVFP4,BLOOMERY_LEASE_CARD=docs/cards/<slug>.card' \
#     tools/box.sh 'tools/ref/lease-hold.sh --card docs/cards/<slug>.card -- \
#       bash tools/ref/nsys-serve.sh ~/repo/<tree>/target/release/bloomery-serve'
#   bash tools/ref/nsys-serve.sh --analyze <out>.sqlite [<out>.txt]      the table again from a saved export
#
# Env: D (prompt ids, 128), N (n_predict, 96), PORT (18192), BOUND (seconds for the whole profile, 900), OUT (output dir),
# IDS (a file of ids, one a line; default tools/ref/data/glimmer/d.full.ids for muse-glimmer, else
# $BLOOMERY_DATA/$MODEL_NAME/corpus-prose.ids; two copies of it when D is longer than the file), SERVE_ARGS (more seat words,
# `--model glimmer` for a file the server cannot name by its header), SKIP (replays left out at the head, 3: the capture's and
# the warm-up's), REQUESTS (1: how many of the one /completion are sent in turn, each with its [timings] line; the last is the
# warm one the census reads), NSYS (the profiler, the toolkit's default), REPORT_WAIT (180: the seconds the runner waits for the report after the stop).
# The server runs at the serving defaults (-m <file> --host 127.0.0.1 --port P) under
# `nsys profile -t cuda --cuda-graph-trace=node`; one /completion, temperature 0, ignore_eos, cache_prompt off; then SIGINT to
# the captured nsys pid, which ends the trace.
#
# A replay is the graph kernels (graphNodeId set) one cuGraphLaunch call made (their correlationId): the eager prompt pass is
# outside every replay. Per replay the table holds the kernels' sum, first-start to last-end (wall), and the start-to-start
# period; per kernel (name, grid, block) the launches a replay, the mean us, the us a replay and the share of the kernel sum,
# and, for the Glimmer NVFP4 shapes the byte map names, the weight bytes a launch and the rate they read at.
set -uo pipefail
HERE=$(cd "${BASH_SOURCE[0]%/*}" && pwd)

analyze() {
  python3 -I - "$1" "${2:-3}" << 'PY'
import sqlite3, sys
from collections import Counter, defaultdict
db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
skip = int(sys.argv[2])
names = dict(db.execute("SELECT id, value FROM StringIds"))
cols = [r[1] for r in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
for need in ("graphNodeId", "correlationId", "gridX", "blockX"):
    if need not in cols:
        print(f"NO TABLE: the kernel table has no {need} column ({cols})")
        raise SystemExit(3)
rows = db.execute("SELECT start, end, shortName, gridX, blockX, correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL "
                  "WHERE graphNodeId IS NOT NULL ORDER BY start").fetchall()
total = db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
print(f"kernels {total}; graph kernels {len(rows)}")
if not rows:
    print("NO TABLE: no graph kernel in the trace (an eager step, or --cuda-graph-trace=node not honoured)")
    raise SystemExit(3)
by_call = defaultdict(list)
for s, e, n, gx, bx, c in rows:
    by_call[c].append((s, e, names.get(n, str(n)).split("(")[0], gx, bx))
# The cut is the cuGraphLaunch call that made each kernel (its correlationId); the other rule the repo's tables use, the kernels that
# start after one cuGraphLaunch call's start and before the next's, is run beside it and the two must agree.
launches = []
try:
    launches = sorted((s, c) for s, c, nid in db.execute("SELECT start, correlationId, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME")
                      if names.get(nid, "").startswith("cuGraphLaunch"))
except sqlite3.OperationalError:
    pass
if launches:
    import bisect
    ids = {c for _, c in launches}
    mapped = sum(1 for c in by_call if c in ids)
    print(f"cuGraphLaunch calls {len(launches)}; kernel groups {len(by_call)}, of which {mapped} name a cuGraphLaunch call")
    by_time = defaultdict(int)
    starts = [s for s, _ in launches]
    for s, e, n, gx, bx, c in rows:
        i = bisect.bisect_right(starts, s) - 1
        if i >= 0:
            by_time[launches[i][1]] += 1
    same = sum(1 for c in by_call if by_time.get(c, 0) == len(by_call[c]))
    print(f"call-time cut agrees with the correlation cut on {same} of {len(by_call)} groups")
    if same < 0.95 * len(by_call):
        print("NO TABLE: the two cuts of a replay disagree (a launch ran ahead of the host, or the ids do not name the call)")
        raise SystemExit(3)
else:
    print("no cuGraphLaunch call in the runtime table: the correlation cut stands alone")
calls = sorted(by_call, key=lambda c: by_call[c][0][0])
sizes = Counter(len(by_call[c]) for c in calls)
nodes, _ = sizes.most_common(1)[0]
print(f"graph launches {len(calls)}; kernels a launch {dict(sizes)} (modal {nodes})")
use = [c for c in calls[skip:] if len(by_call[c]) == nodes]
if len(use) < 4:
    print(f"NO TABLE: {len(use)} whole replays after skipping {skip}")
    raise SystemExit(3)
use = use[:-1]  # the last replay has no next start for its period
starts = {c: by_call[c][0][0] for c in calls}
period = [(starts[calls[calls.index(c) + 1]] - starts[c]) / 1e3 for c in use]
ksum = [sum(e - s for s, e, *_ in by_call[c]) / 1e3 for c in use]
wall = [(max(e for _, e, *_ in by_call[c]) - by_call[c][0][0]) / 1e3 for c in use]
m = lambda xs: sum(xs) / len(xs)
print(f"replays used {len(use)}: kernel sum {m(ksum):.1f} us (min {min(ksum):.1f}, max {max(ksum):.1f}); "
      f"first-start to last-end {m(wall):.1f} us; period {m(period):.1f} us; "
      f"in-chain gaps {m(wall) - m(ksum):.1f} us; between replays {m(period) - m(wall):.1f} us")
agg = defaultdict(lambda: [0.0, 0, 1e18, 0.0])
for c in use:
    for s, e, n, gx, bx in by_call[c]:
        a = agg[(n, gx, bx)]
        d = (e - s) / 1e3
        a[0] += d; a[1] += 1; a[2] = min(a[2], d); a[3] = max(a[3], d)
R = len(use)
tot = sum(v[0] for v in agg.values()) / R

NV = 36 / 64  # NVFP4 bytes a value: a 64-value block is 36 bytes
def weight_bytes(n, gx):
    # The Glimmer NVFP4 shapes (hidden 6656, ffn 19968, q and gate 4096 rows, k and v 256, vocab 202048); the gemv takes eight
    # rows a block, the FP4 mma 128.
    if n == "nvfp4_gate_up_silu":
        # Four gate rows and the four up rows of their indices a block: two tensors of gx * 4 rows.
        return 2 * gx * 4 * 6656 * NV if gx * 4 == 19968 else None
    if n == "nvfp4_gemv1_quad":
        # q, out gate, k and v of one layer: 4096 + 4096 + 256 + 256 rows of 6656 values, 512 + 512 + 32 + 32 blocks.
        return 8704 * 6656 * NV if gx == 1088 else None
    if n.startswith("nvfp4_gemv"):
        rows = gx * 8
        k = {19968: 6656, 6656: 19968, 202048: 6656}.get(rows)
        return rows * k * NV if k and rows in (19968, 6656, 202048) else None
    if n.startswith("gemm_nvfp4_mma"):
        shape = {32: (4096, 6656), 2: (256, 6656), 52: (6656, 4096)}.get(gx)
        return shape[0] * shape[1] * NV if shape else None
    return None

print(f"kernels a replay (sorted by us a replay; kernel sum {tot:.1f} us):")
print(f"  {'kernel':44s} {'grid':>6s} {'blk':>4s} {'n/replay':>8s} {'mean us':>8s} {'min':>7s} {'max':>7s} {'us/replay':>10s} {'share':>6s} {'MB':>8s} {'GB/s':>7s}")
for (n, gx, bx), (s, c, lo, hi) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
    mean = s / c
    b = weight_bytes(n, gx)
    mb = f"{b / 1e6:8.2f}" if b else " " * 8
    gbs = f"{b / (mean * 1e3):7.0f}" if b else " " * 7
    print(f"  {n[:44]:44s} {gx:6d} {bx:4d} {c / R:8.2f} {mean:8.2f} {lo:7.2f} {hi:7.2f} {s / R:10.1f} {100 * s / R / tot:5.1f}% {mb} {gbs}")
# The host side of the same window: the runtime API calls from the first used replay's first kernel to the last one's end.
try:
    t0, t1 = by_call[use[0]][0][0], max(e for _, e, *_ in by_call[use[-1]])
    api = defaultdict(lambda: [0, 0.0])
    for s, e, nid in db.execute("SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start >= ? AND start <= ?", (t0, t1)):
        a = api[names.get(nid, str(nid)).split("_ptsz")[0].split("_v")[0]]
        a[0] += 1; a[1] += (e - s) / 1e3
    print(f"runtime API calls over the {len(use)} replays (calls a replay, us a replay, mean us):")
    for n, (c, us) in sorted(api.items(), key=lambda kv: -kv[1][1])[:8]:
        print(f"  {n[:40]:40s} {c / len(use):9.1f} {us / len(use):12.1f} {us / c:9.2f}")
except sqlite3.OperationalError as err:
    print(f"no runtime API table ({err})")
by_name = defaultdict(lambda: [0.0, 0])
for (n, gx, bx), (s, c, lo, hi) in agg.items():
    by_name[n][0] += s / R; by_name[n][1] += c / R
print("by kernel name (us/replay, launches/replay):")
for n, (s, c) in sorted(by_name.items(), key=lambda kv: -kv[1][0]):
    print(f"  {n[:52]:52s} {s:10.1f} {c:8.2f}")
PY
}

if [ "${1:-}" = --analyze ]; then
  [ $# -ge 2 ] || { echo "usage: nsys-serve.sh --analyze <sqlite> [skip]" >&2; exit 64; }
  analyze "$2" "${3:-3}"
  exit $?
fi
[ $# -eq 1 ] || { echo "usage: nsys-serve.sh <bloomery-serve binary> | --analyze <sqlite>" >&2; exit 64; }
BIN=$1
[ -x "$BIN" ] || { echo "nsys-serve.sh: no binary at $BIN" >&2; exit 2; }
# shellcheck source=tools/ref/ref-paths.sh
source "$HERE/ref-paths.sh"
# The server and the request are bounded children of the owner in tools/gate-bound.sh (bounded_bg, bounded).
# shellcheck source=tools/gate-bound.sh
source "$HERE/../gate-bound.sh" || exit 70
D=${D:-128} N=${N:-96} PORT=${PORT:-18192} BOUND=${BOUND:-900} SKIP=${SKIP:-3} REQUESTS=${REQUESTS:-1}
OUT=${OUT:-$BLOOMERY_DATA/nsys}
NSYS=${NSYS:-${CUDA_TOOLKIT_PATH:-/usr/local/cuda}/bin/nsys}
[ -x "$NSYS" ] || { echo "nsys-serve.sh: no nsys at $NSYS" >&2; exit 2; }
if [ -z "${IDS:-}" ]; then
  if [ "${MODEL_NAME:-}" = muse-glimmer ]; then IDS=$HERE/data/glimmer/d.full.ids; else IDS=$BLOOMERY_DATA/$MODEL_NAME/corpus-prose.ids; fi
fi
[ -r "$IDS" ] || { echo "nsys-serve.sh: no ids at $IDS" >&2; exit 2; }
mkdir -p "$OUT"
stamp=$(date -u +%H%M%S)
rep="$OUT/nsys-serve-${MODEL_NAME:-model}-d$D-n$N-$stamp"
log="$rep.server.log"
body=$(mktemp "${TMPDIR:-/tmp}/nsys-serve-body.XXXXXX")
resp=$(mktemp "${TMPDIR:-/tmp}/nsys-serve-resp.XXXXXX")
# head reads a process substitution: a cat that head cuts off (an ids file past the pipe buffer) is no pipeline failure.
head -n "$D" <(cat "$IDS" "$IDS") | python3 -I -c '
import json, sys
ids = [int(t) for t in sys.stdin.read().split() if t.strip()]
if len(ids) != int(sys.argv[1]):
    sys.exit(f"nsys-serve.sh: {len(ids)} ids for a prompt of {sys.argv[1]}")
print(json.dumps({"prompt": ids, "n_predict": int(sys.argv[2]), "temperature": 0, "top_k": 1, "ignore_eos": True,
                  "cache_prompt": False, "return_tokens": False, "stream": False}))' "$D" "$N" > "$body" \
  || { echo "nsys-serve.sh: no request body of $D ids from $IDS" >&2; exit 2; }
echo "[config] bin=$BIN model=$MODEL D=$D N=$N port=$PORT nsys=$($NSYS --version) out=$rep"
echo "[card] $(nvidia-smi --query-gpu=name,power.limit,clocks.sm,memory.used --format=csv,noheader)"
echo "[apps-before] $(nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader | tr '\n' ';')"
# shellcheck disable=SC2086 # SERVE_ARGS is a word list
BG_OUT=$log bounded_bg "$BOUND" env -u BLOOMERY_REF_MODEL "$NSYS" profile -t cuda --cuda-graph-trace=node \
  --cuda-event-trace=false --sample=none --cpuctxsw=none -o "$rep" --force-overwrite true \
  "$BIN" -m "$MODEL" --host 127.0.0.1 --port "$PORT" ${SERVE_ARGS:-} || exit $?
pid=$BG_PID
echo "[pid] nsys-timeout $pid"
# server_end: SIGINT to the captured nsys pid, which ends the trace, 120 s for it to end by itself, then the owner's stop
# for one that stays (TERM, then KILL); the server's status is in BG_RC.
server_end() {
  kill -INT "$pid" 2> /dev/null
  for _ in $(seq 1 120); do kill -0 "$pid" 2> /dev/null || break; sleep 1; done
  if kill -0 "$pid" 2> /dev/null; then bounded_bg_stop; else bounded_bg_wait; fi
}
up=
for _ in $(seq 1 "$BOUND"); do
  kill -0 "$pid" 2> /dev/null || break
  if [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2> /dev/null)" = 200 ]; then up=1; break; fi
  sleep 1
done
if [ -z "$up" ]; then
  echo "nsys-serve.sh: the server did not answer /health; log tail:" >&2
  tail -n 20 "$log" >&2
  server_end
  exit 1
fi
echo "[health] up; apps: $(nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader | tr '\n' ';')"
status=$(mktemp "${TMPDIR:-/tmp}/nsys-serve-status.XXXXXX")
for _ in $(seq 1 "$REQUESTS"); do
  LEASE_BOUNDED_OUT=$status bounded 300 curl -sS -o "$resp" -w '%{http_code}' -H 'Content-Type: application/json' \
    --data-binary @"$body" "http://127.0.0.1:$PORT/completion"
  code=$(< "$status")
  echo "[request] http $code"
  python3 -I -c '
import json, sys
t = json.load(open(sys.argv[1]))["timings"]
print("[timings]", {k: t[k] for k in ("prompt_n", "prompt_ms", "prompt_per_second", "predicted_n", "predicted_ms", "predicted_per_second", "cache_n") if k in t})' "$resp"
done
server_end
echo "[rc] nsys $BG_RC"
# nsys writes its report after the SIGINT, in a process of its own that outlives the 9 s the lease allows `timeout` before its KILL
# (LEASE_STOP_GRACE is one digit, so it cannot be raised): the stop reads 137 and the file is not there yet. Wait for it to appear and for its size to
# hold still, or the export reads half a report (G3c, twice).
last=-1
for _ in $(seq 1 $((${REPORT_WAIT:-180} / 2))); do
  sz=$(stat -c %s "$rep.nsys-rep" 2> /dev/null || echo -1)
  [ "$sz" -gt 0 ] && [ "$sz" = "$last" ] && break
  last=$sz
  sleep 2
done
echo "[report] $rep.nsys-rep $sz bytes"
rm -f "$body" "$resp" "$status"
[ -f "$rep.nsys-rep" ] || { echo "nsys-serve.sh: no $rep.nsys-rep; log tail:" >&2; tail -n 20 "$log" >&2; exit 1; }
"$NSYS" export --type sqlite --force-overwrite true -o "$rep.sqlite" "$rep.nsys-rep" > "$rep.export.txt" 2>&1 || { tail -n 10 "$rep.export.txt"; exit 1; }
echo "[trace] $rep.nsys-rep $rep.sqlite"
analyze "$rep.sqlite" "$SKIP" | tee "$rep.table.txt"
