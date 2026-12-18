#!/usr/bin/env bash
# One nsys trace of a Mistral 5 placed load's prompt pass (generate_mistral5 --placed) and its walk's timeline: how much of the
# walk the card's kernels cover, the kernels by time, the copy engine's host-to-device bytes, and the host's CUDA calls inside
# the walk by name and thread (a probe, not a timing runner: nsys moves the rate). Under the lease on the box:
#
#   tools/box.sh 'tools/ref/lease-hold.sh --card docs/cards/<slug>.card -- bash tools/ref/m5prompt-nsys.sh <model> <ids file>'
#   bash tools/ref/m5prompt-nsys.sh --analyze <out>.sqlite          the table again from a saved export (no lease needed)
#
# Env: CTX (4608), N (2), ROWS (the binary's pass rows when unset), BIN (target/release/generate_mistral5), OUT (a directory,
# default /dev/shm/m5prompt-nsys-<pid>), BOUND (seconds for the whole profile, 900). The levers are the caller's environment
# (unset: the shipped default). The walk's window runs from the first to the last launch of the card's routed-slot quantizer
# (`relu2_clamp_quant32_sel`, the route GEMM's form for 32 rows or more, between its up and down launches; 372 of them in a
# 4096-id prompt at 384 rows on 2026-12-18): the window holds the walk less its first block's front and last block's back.
# A trace with no such launch prints NO TABLE and exits 3.
set -uo pipefail
analyze() {
  python3 -I - "$1" << 'PY'
import sqlite3, sys
from collections import defaultdict
db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("SELECT id, value FROM StringIds"))
tabs = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
kern = db.execute("SELECT start, end, shortName, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
mark = [k for k in kern if names.get(k[2], "").startswith("relu2_clamp_quant32_sel")]
if not mark:
    print("NO TABLE: no relu2_clamp_quant32_sel launch in the trace (a unit under 32 rows, or the stream's form changed)")
    raise SystemExit(3)
w0, w1 = mark[0][0], mark[-1][1]
win = (w1 - w0) / 1e6
print(f"walk window {win:.1f} ms ({len(mark)} shadows: {win / len(mark):.3f} ms a layer-batch)")

def union(iv):
    tot, cur_s, cur_e = 0, None, None
    for s, e in sorted(iv):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot

inw = [(max(s, w0), min(e, w1), n, st) for s, e, n, st in kern if e > w0 and s < w1]
busy = union([(s, e) for s, e, _, _ in inw]) / 1e6
print(f"card kernels: {len(inw)} launches, busy {busy:.1f} ms = {100 * busy / win:.1f} % of the window "
      f"({busy / len(mark):.3f} ms a layer-batch)")
by = defaultdict(lambda: [0, 0])
for s, e, n, _ in inw:
    by[names.get(n, str(n))][0] += e - s
    by[names.get(n, str(n))][1] += 1
print("kernels by time in the window (ms, launches, ms a layer-batch):")
for name, (t, c) in sorted(by.items(), key=lambda kv: -kv[1][0])[:18]:
    print(f"  {t / 1e6:9.2f} {c:7d} {t / 1e6 / len(mark):8.3f}  {name[:90]}")
streams = defaultdict(int)
for s, e, _, st in inw:
    streams[st] += e - s
print("kernel time by stream (ms):", {k: round(v / 1e6, 1) for k, v in streams.items()})
if "CUPTI_ACTIVITY_KIND_MEMCPY" in tabs:
    cp = db.execute("SELECT start, end, bytes, copyKind, streamId FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE end > ? AND start < ?",
                    (w0, w1)).fetchall()
    kinds = {1: "HtoD", 2: "DtoH", 8: "DtoD"}
    for k in sorted({c[3] for c in cp}):
        v = [c for c in cp if c[3] == k]
        b = union([(max(s, w0), min(e, w1)) for s, e, *_ in v]) / 1e6
        print(f"copies {kinds.get(k, k)}: {len(v)}, {sum(c[2] for c in v) / 1e6:.1f} MB, engine busy {b:.1f} ms "
              f"({100 * b / win:.1f} %), streams {sorted({c[4] for c in v})}")
api = "CUPTI_ACTIVITY_KIND_RUNTIME"
if api in tabs:
    rows = db.execute(f"SELECT start, end, nameId, globalTid FROM {api} WHERE end > ? AND start < ?", (w0, w1)).fetchall()
    by = defaultdict(lambda: [0, 0, 0])
    tid_tot = defaultdict(int)
    for s, e, n, tid in rows:
        k = (names.get(n, str(n)), tid & 0xFFFFFF)
        by[k][0] += e - s
        by[k][1] += 1
        by[k][2] = max(by[k][2], e - s)
        tid_tot[tid & 0xFFFFFF] += e - s
    print("host CUDA calls in the window by thread (ms):", {t: round(v / 1e6, 1) for t, v in sorted(tid_tot.items(), key=lambda kv: -kv[1])[:6]})
    print("host CUDA calls by time (ms, calls, longest ms, thread):")
    for (name, tid), (t, c, mx) in sorted(by.items(), key=lambda kv: -kv[1][0])[:16]:
        print(f"  {t / 1e6:9.2f} {c:7d} {mx / 1e6:8.3f}  {tid:8d} {name}")
PY
}
if [ "${1:-}" = --analyze ]; then
  [ $# = 2 ] || { echo "m5prompt-nsys.sh --analyze <out>.sqlite" >&2; exit 64; }
  analyze "$2"
  exit $?
fi
[ $# = 2 ] || { echo "usage: m5prompt-nsys.sh <model folder or .gguf> <ids file>" >&2; exit 64; }
MODEL=$1 IDS=$2
BIN=${BIN:-target/release/generate_mistral5}
OUT=${OUT:-/dev/shm/m5prompt-nsys-$$}
NSYS=$(command -v nsys || true)
[ -n "$NSYS" ] || { echo "m5prompt-nsys.sh: no nsys on PATH" >&2; exit 69; }
[ -x "$BIN" ] || { echo "m5prompt-nsys.sh: $BIN is not built (cargo oxide build ... --bin generate_mistral5)" >&2; exit 66; }
mkdir -p "$OUT"
args=(--placed --ctx "${CTX:-4608}" -m "$MODEL" --tokens-file "$IDS" -n "${N:-2}")
[ -n "${ROWS:-}" ] && args+=(--rows "$ROWS")
echo "m5prompt-nsys: $BIN ${args[*]} -> $OUT/m5p (levers: $(env | grep -E '^BLOOMERY_(RESIDENCY|XSTREAM|DRAFT)=' | tr '\n' ' '))"
timeout "${BOUND:-900}" "$NSYS" profile -t cuda --sample=none --cpuctxsw=none --export=sqlite -f true -o "$OUT/m5p" \
  "$BIN" "${args[@]}" > "$OUT/run.log" 2>&1
rc=$?
grep -E '^(xstream=|stream:|draft:|placed:|step 0 )' "$OUT/run.log" | head -6
[ "$rc" = 0 ] || { echo "m5prompt-nsys.sh: the profiled run ended $rc (log $OUT/run.log)" >&2; tail -5 "$OUT/run.log" >&2; exit "$rc"; }
analyze "$OUT/m5p.sqlite"
