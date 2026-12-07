#!/usr/bin/env bash
# One nsys trace of Inkling 2 Mini's first prompt call on bloomery-serve, and the checkpoint's window copy as the card and the host
# saw it (round ink2async; a probe, not a timing runner). Run under the lease on the box, once a tree:
#
#   BLOOMERY_MODEL=inkling2 tools/box.sh 'tools/ref/lease-hold.sh --card docs/cards/ink2async-nsys.card -- \
#       bash tools/ref/ink2async-nsys.sh ~/repo/<tree>/target/release/bloomery-serve'   (BLOOMERY_MODEL on the Mac side: box.sh resolves the model file)
#   bash tools/ref/ink2async-nsys.sh --analyze <out>.sqlite          the table again from a saved export (no lease needed)
#
# Env: D (prompt ids, 512), N (n_predict, 8), PORT (18190), BOUND (seconds for the whole profile, 600), OUT (output dir).
# The server runs at the serving defaults (-m <file> --host 127.0.0.1 --port P) under `nsys profile -t cuda`; one /completion of
# the first D ids of corpus-prose.ids, temperature 0, ignore_eos, cache_prompt off (the first request of a fresh server, as
# tools/ref/depth-serve.sh's rows are); then SIGINT to the captured nsys pid, which ends the trace. The table: the device-to-host
# copies of 0.9..1.3 MB (the point's window rows) per stream, the host's cuMemcpy2D calls, every synchronize/wait/query call
# within -2..+40 ms of the first copy, and the kernels around the copies.
set -uo pipefail
HERE=$(cd "${BASH_SOURCE[0]%/*}" && pwd)

analyze() {
  python3 -I - "$1" << 'PY'
import sqlite3, sys
from collections import defaultdict
db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("SELECT id, value FROM StringIds"))
tabs = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
print("tables:", sorted(t for t in tabs if t.startswith("CUPTI_ACTIVITY_KIND")))
cp = db.execute("SELECT start, end, bytes, copyKind, streamId FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start").fetchall()
# the point's window rows: device-to-host copies of 0.9..1.3 MB (the load's weight copies are larger or smaller; the conv rings' 293 KB)
big = [c for c in cp if c[3] == 2 and 900_000 <= c[2] <= 1_300_000]
print(f"memcpys {len(cp)}; device-to-host of 0.9..1.3 MB: {len(big)}")
if not big:
    print("NO TABLE: no window copy in the trace"); raise SystemExit(3)
t0 = big[0][0]
us = lambda t: (t - t0) / 1e3
by = defaultdict(list)
for s, e, n, k, st in big:
    by[st].append((s, e, n))
for st, v in sorted(by.items(), key=lambda kv: kv[1][0][0]):
    busy = sum(e - s for s, e, _ in v) / 1e3
    print(f"[copy engine] stream {st}: {len(v)} copies, {sum(n for _, _, n in v) / 1e6:.1f} MB, first start {us(v[0][0]):.0f} us, last end {us(v[-1][1]):.0f} us, "
          f"busy {busy:.0f} us, mean {busy / len(v):.1f} us a copy, mean rate {sum(n for _, _, n in v) / max(1e-9, sum(e - s for s, e, _ in v)):.1f} GB/s")
api = db.execute("SELECT start, end, nameId, globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start").fetchall() if "CUPTI_ACTIVITY_KIND_RUNTIME" in tabs else []
print(f"api calls {len(api)}")
m2 = [(s, e) for s, e, n, _ in api if "emcpy2D" in names.get(n, "") and t0 - 5e6 <= s <= t0 + 60e6]
if m2:
    d = [e - s for s, e in m2]
    print(f"[host] 2-D copy calls: {len(m2)}; first call at {us(m2[0][0]):.0f} us, last call ends {us(m2[-1][1]):.0f} us (host wall {(m2[-1][1] - m2[0][0]) / 1e3:.0f} us); "
          f"sum of call durations {sum(d) / 1e3:.0f} us, mean {sum(d) / len(d) / 1e3:.1f} us, max {max(d) / 1e3:.0f} us")
else:
    print("[host] no 2-D copy API call in the window (names seen:", sorted({names.get(n, "") for _, _, n, _ in api if "emcpy" in names.get(n, "")})[:8], ")")
waits = [(s, e, names.get(n, "")) for s, e, n, _ in api
         if any(w in names.get(n, "") for w in ("Synchronize", "StreamWaitEvent", "EventQuery", "StreamQuery")) and t0 - 2e6 <= s <= t0 + 40e6]
long_ = [w for w in waits if w[1] - w[0] >= 200e3]
print(f"[sync] {len(waits)} synchronize/wait/query calls within -2 ms .. +40 ms of the first window copy, {len(waits) - len(long_)} of them under 200 us; the others (name, start, duration):")
for s, e, nm in long_:
    print(f"    {nm:40s} at {us(s):9.0f} us for {(e - s) / 1e3:9.1f} us")
print("[api] other calls of 200 us or more within -2 ms .. +40 ms of the first window copy (name, start, duration):")
for s, e, n, _ in api:
    nm = names.get(n, "")
    if t0 - 2e6 <= s <= t0 + 40e6 and e - s >= 200e3 and "emcpy2D" not in nm and "Synchronize" not in nm:
        print(f"    {nm:40s} at {us(s):9.0f} us for {(e - s) / 1e3:9.1f} us")
print("[copies] other copies within +0 .. +40 ms of the first window copy that are 64 KiB or more (kind 2 = device to host; offset, duration, bytes, stream):")
for s, e, n, k, st in cp:
    if t0 <= s <= t0 + 40e6 and n >= 65536 and not (k == 2 and 900_000 <= n <= 1_300_000):
        print(f"    kind {k} at {us(s):9.0f} us for {(e - s) / 1e3:7.1f} us  {n:9d} B  stream {st}")
ks = db.execute("SELECT start, end, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
# the prompt's logits row: a device-to-host copy of the vocabulary's f32s (LOGITS_BYTES, 804,096 for the Mini), the last one before
# the first window copy when the rows were deferred behind it, else the first one after it (the rows ahead of the read)
import os
LOG = int(os.environ.get("LOGITS_BYTES", "804096"))
lgs = [c for c in cp if c[3] == 2 and c[2] == LOG]
pre = [c for c in lgs if c[0] < t0]
lg = pre[-1] if pre else next((c for c in lgs if c[0] >= t0), None)
if lg is not None:
    kb = [k for k in ks if k[1] <= lg[0]]
    print(f"[prompt] the logits row ({LOG} B) is read at {us(lg[0]):.0f} us ({'before' if pre else 'after'} the first window copy); "
          f"the last kernel before it ends at {us(kb[-1][1]):.0f} us, so {(lg[0] - kb[-1][1]) / 1e3:.0f} us later; "
          f"the first window copy starts {(t0 - lg[0]) / 1e3:.0f} us after the read's start")
before = [k for k in ks if k[0] < t0]
after = [k for k in ks if k[0] >= t0]
if before and after:
    pb = before[-1]
    print(f"[kernels] last kernel before the first window copy ends at {us(pb[1]):.0f} us (stream {pb[2]}); next kernel starts at {us(after[0][0]):.0f} us (stream {after[0][2]}); "
          f"window copies end at {us(big[-1][1]):.0f} us")
    w = [k for k in after if k[0] <= big[-1][1]]
    print(f"[kernels] {len(w)} kernels start while the window copies run; engine-stream idle between the last kernel before and the next after: {(after[0][0] - pb[1]) / 1e3:.0f} us")
PY
}

if [ "${1:-}" = --analyze ]; then
  [ $# -ge 2 ] || { echo "usage: ink2async-nsys.sh --analyze <sqlite>" >&2; exit 64; }
  analyze "$2"
  exit $?
fi
[ $# -eq 1 ] || { echo "usage: ink2async-nsys.sh <bloomery-serve binary> | --analyze <sqlite>" >&2; exit 64; }
BIN=$1
[ -x "$BIN" ] || { echo "ink2async-nsys.sh: no binary at $BIN" >&2; exit 2; }
# shellcheck source=tools/ref/ref-paths.sh
source "$HERE/ref-paths.sh"
# The server and the request are bounded children of the owner in tools/gate-bound.sh (bounded_bg, bounded).
# shellcheck source=tools/gate-bound.sh
source "$HERE/../gate-bound.sh" || exit 70
[ "${MODEL_NAME:-}" = inkling2 ] || { echo "ink2async-nsys.sh: BLOOMERY_MODEL=inkling2 (the profile is '${MODEL_NAME:-}')" >&2; exit 64; }
D=${D:-512} N=${N:-8} PORT=${PORT:-18190} BOUND=${BOUND:-600}
OUT=${OUT:-$BLOOMERY_DATA/nsys}
NSYS=${NSYS:-${CUDA_TOOLKIT_PATH:-/usr/local/cuda}/bin/nsys}
[ -x "$NSYS" ] || { echo "ink2async-nsys.sh: no nsys at $NSYS" >&2; exit 2; }
IDS=${IDS:-$BLOOMERY_DATA/$MODEL_NAME/corpus-prose.ids}
[ "$(grep -c . "$IDS")" -ge "$D" ] || { echo "ink2async-nsys.sh: $IDS holds fewer than $D ids" >&2; exit 2; }
mkdir -p "$OUT"
stamp=$(date -u +%H%M%S)
rep="$OUT/nsys-ink2async-d$D-n$N-$stamp"
log="$rep.server.log"
body=$(mktemp "${TMPDIR:-/tmp}/ink2async-body.XXXXXX")
resp=$(mktemp "${TMPDIR:-/tmp}/ink2async-resp.XXXXXX")
head -n "$D" "$IDS" | python3 -c '
import json, sys
ids = [int(t) for t in sys.stdin.read().split() if t.strip()]
print(json.dumps({"prompt": ids, "n_predict": int(sys.argv[1]), "temperature": 0, "top_k": 1, "ignore_eos": True,
                  "cache_prompt": False, "return_tokens": False, "stream": False}))' "$N" > "$body"
echo "[config] bin=$BIN model=$MODEL D=$D N=$N port=$PORT nsys=$($NSYS --version) out=$rep"
echo "[card] $(nvidia-smi --query-gpu=name,power.limit,clocks.sm,memory.used --format=csv,noheader)"
echo "[apps-before] $(nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader | tr '\n' ';')"
BG_OUT=$log bounded_bg "$BOUND" env -u BLOOMERY_REF_MODEL "$NSYS" profile -t cuda --cuda-graph-trace=node \
  --cuda-event-trace=false --sample=none --cpuctxsw=none -o "$rep" --force-overwrite true \
  "$BIN" -m "$MODEL" --host 127.0.0.1 --port "$PORT" || exit $?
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
  echo "ink2async-nsys.sh: the server did not answer /health; log tail:" >&2
  tail -n 20 "$log" >&2
  server_end
  exit 1
fi
echo "[health] up; apps: $(nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader | tr '\n' ';')"
status=$(mktemp "${TMPDIR:-/tmp}/ink2async-status.XXXXXX")
LEASE_BOUNDED_OUT=$status bounded 300 curl -sS -o "$resp" -w '%{http_code}' -H 'Content-Type: application/json' \
  --data-binary @"$body" "http://127.0.0.1:$PORT/completion"
code=$(< "$status")
echo "[request] http $code"
python3 -I -c '
import json, sys
t = json.load(open(sys.argv[1]))["timings"]
print("[timings]", {k: t[k] for k in ("prompt_n", "prompt_ms", "prompt_per_second", "predicted_n", "predicted_ms", "predicted_per_second", "cache_n") if k in t})' "$resp"
server_end
echo "[rc] nsys $BG_RC"
rm -f "$body" "$resp" "$status"
[ -f "$rep.nsys-rep" ] || { echo "ink2async-nsys.sh: no $rep.nsys-rep; log tail:" >&2; tail -n 20 "$log" >&2; exit 1; }
"$NSYS" export --type sqlite --force-overwrite true -o "$rep.sqlite" "$rep.nsys-rep" > "$rep.export.txt" 2>&1 || { tail -n 10 "$rep.export.txt"; exit 1; }
echo "[trace] $rep.nsys-rep $rep.sqlite"
analyze "$rep.sqlite"
