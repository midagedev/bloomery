#!/usr/bin/env bash
# One bulk prompt of generate_mistral5 under nsys, and where its wall goes: kernel time by entry, the copies each way, and the
# time neither runs. The window is the prompt call: from the first bulk product to the last (the bulk entries run nowhere else).
# Under the caller's lease:
#
#   tools/ref/lease-hold.sh --card docs/cards/<slug>.card -- bash tools/ref/m5bulk-nsys.sh <model> <ids file> <rows> <binary>
#   m5bulk-nsys.sh --analyze <sqlite> <rows>
#
# The trace slows launches down, so its wall is not the prompt's; the kernels' own times are.
set -uo pipefail
NSYS=${NSYS:-${CUDA_TOOLKIT_PATH:-/usr/local/cuda}/bin/nsys}
analyze() {
  python3 -I - "$1" "$2" << 'PY'
import collections, re, sqlite3, sys
db, rows = sqlite3.connect(sys.argv[1]), int(sys.argv[2])
name = dict(db.execute("select id, value from StringIds"))
ks = [(s, e, name[n], st) for s, e, n, st in db.execute(
    "select start, end, demangledName, streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
bulk = [k for k in ks if "bulk" in k[2]]
if not bulk:
    sys.exit("no bulk kernel in the trace")
t0, t1 = bulk[0][0] - 5_000_000, max(k[1] for k in bulk)
win = [k for k in ks if k[0] >= t0 and k[1] <= t1]
kinds = {1: "HtoD", 2: "DtoH", 8: "DtoD"}
cp = [(s, e, kinds.get(k, str(k)), b) for s, e, k, b in db.execute(
    "select start, end, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY") if e > t0 and s < t1]
def union(iv):
    total, end = 0, 0
    for s, e in sorted(iv):
        s = max(s, end)
        if e > s:
            total += e - s
            end = e
    return total / 1e6
wall = (t1 - t0) / 1e6
print(f"window {wall:.1f} ms, {rows} rows, {len(win)} launches; kernels busy {union([(k[0], k[1]) for k in win]):.1f} ms, "
      f"copies HtoD {union([(c[0], c[1]) for c in cp if c[2] == 'HtoD']):.1f} ms, "
      f"DtoH {union([(c[0], c[1]) for c in cp if c[2] == 'DtoH']):.1f} ms, "
      f"either {union([(k[0], k[1]) for k in win] + [(c[0], c[1]) for c in cp]):.1f} ms")
by = collections.defaultdict(lambda: [0.0, 0, 0.0])
for s, e, n, _ in win:
    n = re.sub(r"<.*|\(.*", "", n)
    by[n][0] += (e - s) / 1e6
    by[n][1] += 1
    by[n][2] = max(by[n][2], (e - s) / 1e6)
for n, (ms, c, m) in sorted(by.items(), key=lambda x: -x[1][0])[:40]:
    print(f"{ms:9.2f} ms {1000 * ms / rows:7.2f} us/row {c:6d} x  max {m:7.3f} ms  {n[-90:]}")
for k in ("HtoD", "DtoH", "DtoD"):
    b = sum(c[3] for c in cp if c[2] == k)
    print(f"{k}: {b / 1e9:.2f} GB in {sum(1 for c in cp if c[2] == k)} copies")
# Gaps between launches on the card, the longest and their sum by the entry that ends each.
end, gaps = win[0][0], collections.defaultdict(lambda: [0.0, 0])
for s, e, n, _ in sorted(win):
    if s > end + 20_000:
        g = gaps[re.sub(r"<.*|\(.*", "", n)]
        g[0] += (s - end) / 1e6
        g[1] += 1
    end = max(end, e)
print("card idle before (over 20 us):")
for n, (ms, c) in sorted(gaps.items(), key=lambda x: -x[1][0])[:14]:
    print(f"{ms:9.2f} ms {c:5d} x  {n[-90:]}")
PY
}
if [ "${1:-}" = --analyze ]; then
  shift
  analyze "$@"
  exit
fi
[ $# -eq 4 ] || { echo "usage: m5bulk-nsys.sh <model> <ids file> <rows> <binary>" >&2; exit 64; }
model=$1 ids=$2 rows=$3 bin=$4
out=${OUT:-target/m5bulk-nsys}
tr -cs '0-9' '\n' < "$ids" | grep . | head -n "$rows" | paste -sd, > "$out.ids"
env BLOOMERY_DRAFT=off timeout --kill-after=10 300 "$NSYS" profile -t cuda --cuda-graph-trace=node --cuda-event-trace=false \
  --force-overwrite true -o "$out" "$bin" --placed --ctx "${CTX:-16896}" -m "$model" --tokens-file "$out.ids" -n 4 > "$out.log" 2>&1
rc=$?
grep "^look:\|^bulk" "$out.log"
[ $rc -eq 0 ] || { tail -20 "$out.log"; exit $rc; }
timeout 300 "$NSYS" export --type sqlite --force-overwrite true -o "$out.sqlite" "$out.nsys-rep" > "$out.export" 2>&1 || { tail -5 "$out.export"; exit 1; }
analyze "$out.sqlite" "$rows"
