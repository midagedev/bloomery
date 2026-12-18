#!/usr/bin/env python3
"""Summarise ttft-probe.py output (JSON lines): per depth, the cold fill, each warm request and the aux medians.   ttft-summary.py FILE..."""
import json
import statistics
import sys
from collections import defaultdict

recs = [json.loads(l) for p in sys.argv[1:] for l in open(p) if l.startswith("{")]
by = defaultdict(list)
for r in recs:
    by[r["depth"]].append(r)
for depth, rs in by.items():
    print(f"== depth target {depth}")
    for r in rs:
        if r["step"] == "fill" or r["step"].startswith("warm"):
            if r["status"] != 200:
                print(f"  {r['step']:7} status={r['status']} {str(r.get('error'))[:120]}")
                continue
            tag = "COLD(cache_n=0)" if not r["cache_n"] else ""
            print(f"  {r['step']:7} n_prompt={r['n_prompt']:>7} cache_n={r['cache_n']:>7} wall={r['wall_ms']:>10.2f} engine={r['engine_ms']:>10.2f} (cache {r['cache_ms']:.2f} + prompt {r['prompt_ms']:.2f}) host={r['host_ms']:>8.2f} host/wall={100 * r['host_ms'] / r['wall_ms']:5.1f}% {tag}")
    aux = defaultdict(list)
    for r in rs:
        if r["step"].startswith("aux") and r["status"] == 200:
            aux[r["step"]].append(r["wall_ms"])
    for k, v in aux.items():
        print(f"  {k:17} n={len(v)} median={statistics.median(v):8.2f} min={min(v):8.2f} max={max(v):8.2f} ms")
    bad = [r for r in rs if r["step"].startswith("aux") and r["status"] != 200]
    if bad:
        print(f"  aux errors: {len(bad)} first status {bad[0]['status']}")
