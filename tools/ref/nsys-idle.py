#!/usr/bin/env python3
"""The card's idle spans inside each request of an nsys trace of a server (`nsys profile -t cuda --cuda-graph-trace=node`, exported to
sqlite; `nsys-serve.sh` makes one).

    python3 -I tools/ref/nsys-idle.py <trace>.sqlite [--quiet-ms 40] [--min-launches 500] [--top 12] [--request K]

A request is a run of card work (kernels, copies, sets) with no gap of --quiet-ms or more: a warm-up or an idle server ends one. For each it
prints the wall from the first work's start to the last one's end, the union of the work (busy) and the rest (idle), then the idle spans
summed by the pair (work before, work after), with their number, mean and longest, and the runtime API calls that ran inside the idle
spans. An idle span is time the card had nothing queued or waited on the host: the pair names where in the walk it sits, the API calls what
the host did. The tracer makes every eager launch dearer for the host, so read the shares beside the untraced wall of the same request.
"""

import argparse
import bisect
import sqlite3
from collections import defaultdict


def spans_of(db, names):
    out = []
    for s, e, n in db.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL"):
        out.append((s, e, names.get(n, str(n)).split("(")[0]))
    for table, word in (("CUPTI_ACTIVITY_KIND_MEMCPY", "copy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "set")):
        try:
            rows = db.execute(f"SELECT start, end, bytes FROM {table}").fetchall()
        except sqlite3.OperationalError:
            continue
        out.extend((s, e, f"[{word} {'<4K' if b < 4096 else '<1M' if b < 1 << 20 else '>=1M'}]") for s, e, b in rows)
    return sorted(out)


def requests_of(spans, quiet_ns):
    runs, cur, end = [], [], None
    for sp in spans:
        if end is not None and sp[0] - end >= quiet_ns:
            runs.append(cur)
            cur = []
            end = None
        cur.append(sp)
        end = sp[1] if end is None else max(end, sp[1])
    if cur:
        runs.append(cur)
    return runs


def idle_of(run):
    """(busy ns, [(start, end, before, after)]) of a sorted run of spans."""
    busy, gaps = 0, []
    lo, hi, last = run[0][0], run[0][1], run[0][2]
    for s, e, n in run[1:]:
        if s > hi:
            busy += hi - lo
            gaps.append((hi, s, last, n))
            lo, hi, last = s, e, n
        elif e > hi:
            hi, last = e, n
    return busy + hi - lo, gaps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sqlite")
    p.add_argument("--quiet-ms", type=float, default=40)
    p.add_argument("--min-launches", type=int, default=500)
    p.add_argument("--top", type=int, default=12)
    p.add_argument("--request", type=int, help="print the spans of this request alone")
    a = p.parse_args()
    db = sqlite3.connect(f"file:{a.sqlite}?mode=ro", uri=True)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    runs = [r for r in requests_of(spans_of(db, names), a.quiet_ms * 1e6) if len(r) >= a.min_launches]
    if not runs:
        raise SystemExit("nsys-idle.py: no request in the trace")
    api = sorted((s, e, names.get(n, str(n)).split("_v")[0].split("_ptsz")[0])
                 for s, e, n in db.execute("SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME"))
    starts = [x[0] for x in api]
    for k, run in enumerate(runs):
        wall = max(e for _, e, _ in run) - run[0][0]
        busy, gaps = idle_of(run)
        idle = wall - busy
        print(f"request {k}: {len(run)} works, wall {wall / 1e6:.1f} ms, busy {busy / 1e6:.1f} ms, idle {idle / 1e6:.1f} ms "
              f"({100 * idle / wall:.1f} %) in {len(gaps)} spans")
        if a.request is not None and k != a.request:
            continue
        size = defaultdict(lambda: [0, 0])
        for s, e, *_ in gaps:
            w = "<5 us" if e - s < 5e3 else "<20 us" if e - s < 2e4 else "<100 us" if e - s < 1e5 else ">=100 us"
            size[w][0] += 1
            size[w][1] += e - s
        print("  by length: " + ", ".join(f"{w} {n} = {t / 1e6:.1f} ms" for w, (n, t) in size.items()))
        pair = defaultdict(list)
        for s, e, b, n in gaps:
            pair[(b, n)].append(e - s)
        for (b, n), ds in sorted(pair.items(), key=lambda kv: -sum(kv[1]))[: a.top]:
            print(f"  {sum(ds) / 1e6:8.2f} ms {len(ds):5d} x {sum(ds) / len(ds) / 1e3:7.1f} us, longest {max(ds) / 1e3:8.1f} us  {b} -> {n}")
        calls = defaultdict(lambda: [0, 0])
        for s, e, *_ in gaps:
            i = bisect.bisect_left(starts, s) - 1
            i = max(i, 0)
            while i < len(api) and api[i][0] < e:
                over = min(e, api[i][1]) - max(s, api[i][0])
                if over > 0:
                    calls[api[i][2]][0] += 1
                    calls[api[i][2]][1] += over
                i += 1
        inside = ", ".join(f"{n} {t / 1e6:.1f} ms ({c})" for n, (c, t) in sorted(calls.items(), key=lambda kv: -kv[1][1])[:6])
        print(f"  host calls inside the idle spans: {inside or 'none'}")


if __name__ == "__main__":
    main()
