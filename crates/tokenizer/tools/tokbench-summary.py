#!/usr/bin/env python3
"""Summarise the output of rig-log's `tools/tokspeed/tokbench-matrix.sh`: per family, corpus and tool, the cold and warm MB/s and Mtok/s
over the runs, as min / median / max.   tokbench-summary.py OUT.txt..."""
import re
import statistics
import sys
from collections import defaultdict

rows = defaultdict(lambda: defaultdict(list))
for path in sys.argv[1:]:
    key = None
    for line in open(path):
        m = re.match(r"### family=(\S+) corpus=(\S+) tool=(\S+) run=(\d+) threads=(\d+)", line)
        if m:
            key = (m[1], m[2], m[3], int(m[5]))
            continue
        m = re.match(r"pass=(cold|warm) threads=\d+ ms=([\d.]+) tokens=(\d+) mtok_s=([\d.]+) mb_s=([\d.]+)", line)
        if m and key:
            rows[key][m[1] + "_mb"].append(float(m[5]))
            rows[key][m[1] + "_mtok"].append(float(m[4]))
        m = re.match(r"depth=(\d+) bytes=(\d+) tokens=(\d+) cold_ms=([\d.]+) warm_min_ms=([\d.]+)", line)
        if m and key:
            rows[key]["depth_%s_tokens" % m[1]].append(float(m[3]))
            rows[key]["depth_%s_cold" % m[1]].append(float(m[4]))
            rows[key]["depth_%s_warm" % m[1]].append(float(m[5]))
        m = re.match(r"first_call_us=(\d+)", line)
        if m and key:
            rows[key]["first_us"].append(float(m[1]))


def spread(v):
    return f"{statistics.median(v):7.2f} ({min(v):.2f}-{max(v):.2f})" if v else "-"


print(f"{'family':8} {'corpus':8} {'tool':6} {'T':>2} {'n':>2}  {'cold MB/s med (min-max)':26} {'warm MB/s med (min-max)':26} {'warm Mtok/s':>11} {'first_call_us':>13}")
for (fam, corpus, tool, threads), v in sorted(rows.items()):
    print(f"{fam:8} {corpus:8} {tool:6} {threads:>2} {len(v['cold_mb']):>2}  {spread(v['cold_mb']):26} {spread(v['warm_mb']):26} {statistics.median(v['warm_mtok']) if v['warm_mtok'] else 0:11.3f} {statistics.median(v['first_us']) if v['first_us'] else 0:13.0f}")

depths = sorted({int(k.split("_")[1]) for v in rows.values() for k in v if k.startswith("depth_")})
if depths:
    print()
    print("depth rows: encode of the rows joined to N tokens as ONE text, ms warm min (median over runs), tokens actually encoded")
    print(f"{'family':8} {'corpus':12} {'tool':6} " + " ".join(f"{d:>22}" for d in depths))
    for (fam, corpus, tool, threads), v in sorted(rows.items()):
        cells = []
        for d in depths:
            w, t = v.get(f"depth_{d}_warm"), v.get(f"depth_{d}_tokens")
            cells.append(f"{statistics.median(w):9.1f} ms /{int(t[0]):>8} t" if w else "-")
        if any(c != "-" for c in cells):
            print(f"{fam:8} {corpus:12} {tool:6} " + " ".join(f"{c:>22}" for c in cells))
