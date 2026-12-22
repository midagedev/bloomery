#!/usr/bin/env python3
"""Drafted rounds in an Nsight Systems sqlite export (`nsys profile -t cuda --cuda-graph-trace=node`): the card's time by the
graph that ran, the card's idle time between two graphs, and a kernel table of each graph.

  nsys-rounds.py <run>.sqlite [--skip N] [--top K] [--min-replays R] [--only G] [--prompt]

A group is the kernels one cuGraphLaunch made (its correlationId); its graph is the group's kernel names, grids and blocks, in no order
(two branches of a graph start in either order), so a verify of 4 rows and one of 8 are two graphs and a recapture of the same walk is
the same one. Two branches overlap, so the kernels' sum can pass the wall: `busy` is the union of their spans. Kernels launched outside
a graph are gathered between two groups and named `eager`. The first N groups (40) are left out: the captures' and the warm-up's.
--prompt reads the longest eager group alone, a long prompt's ubatches, whatever its place.
The µs are the tracer's: kernel durations are close to an untraced run's, the gaps are wider.
"""
import argparse
import sqlite3
from collections import Counter, defaultdict


def union(ks):
    """The ns the card runs any of the kernels ks (in start order)."""
    busy, end = 0, 0
    for s, e, *_ in ks:
        busy += max(0, e - max(s, end))
        end = max(end, e)
    return busy


def prompt(ks, top):
    """One eager group: wall, the union of its kernels' spans (streams may overlap), and its kernels by summed time."""
    wall = (max(k[1] for k in ks) - ks[0][0]) / 1e3
    busy = union(ks)
    agg = defaultdict(lambda: [0.0, 0])
    for s, e, n, gx, bx in ks:
        v = agg[(n, gx, bx)]
        v[0] += (e - s) / 1e3
        v[1] += 1
    tot = sum(v[0] for v in agg.values())
    print(f"prompt: {len(ks)} kernels, wall {wall:.0f} us, card busy {busy / 1e3:.0f} us, kernel sum {tot:.0f} us, idle {wall - busy / 1e3:.0f} us")
    by = defaultdict(lambda: [0.0, 0])
    for (n, _, _), (us, c) in agg.items():
        by[n][0] += us
        by[n][1] += c
    print("by name:")
    for n, (us, c) in sorted(by.items(), key=lambda kv: -kv[1][0])[:2 * top]:
        print(f"  {n[:60]:60s} {c:7d} x {us / c:9.2f} us = {us:10.0f} us {100 * us / tot:5.1f}%")
    print("by name, grid and block:")
    for (n, gx, bx), (us, c) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:2 * top]:
        print(f"  {n[:52]:52s} {gx:7d} {bx:4d} {c:7d} x {us / c:9.2f} us = {us:10.0f} us {100 * us / tot:5.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sqlite")
    ap.add_argument("--skip", type=int, default=40)
    ap.add_argument("--top", type=int, default=22, help="kernels a graph's table lists")
    ap.add_argument("--min-replays", type=int, default=8, help="graphs replayed less often get no table")
    ap.add_argument("--only", default="", help="the one graph (its letter) whose middle run is listed kernel by kernel instead of by sum")
    ap.add_argument("--prompt", action="store_true", help="the table of the longest eager group")
    a = ap.parse_args()
    db = sqlite3.connect(f"file:{a.sqlite}?mode=ro", uri=True)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    rows = db.execute("SELECT start, end, shortName, gridX, blockX, correlationId, graphNodeId FROM CUPTI_ACTIVITY_KIND_KERNEL "
                      "ORDER BY start").fetchall()
    groups, at = [], {}
    for s, e, n, gx, bx, c, node in rows:
        k = (s, e, names.get(n, str(n)).split("(")[0], gx, bx)
        if node is None:
            if not groups or groups[-1][0] != "eager":
                groups.append(("eager", []))
            groups[-1][1].append(k)
        elif c in at:
            groups[at[c]][1].append(k)
        else:
            at[c] = len(groups)
            groups.append(("graph", [k]))
    if a.prompt:
        eager = [ks for w, ks in groups if w == "eager"]
        if not eager:
            raise SystemExit("NO TABLE: no kernel outside a graph")
        prompt(max(eager, key=lambda ks: ks[-1][1] - ks[0][0]), a.top)
        return
    groups = groups[a.skip:]
    if len(groups) < 4:
        raise SystemExit(f"NO TABLE: {len(groups)} groups after skipping {a.skip}")
    sig = [("eager",) if w == "eager" else tuple(sorted((n, gx, bx) for _, _, n, gx, bx in ks)) for w, ks in groups]
    letters = {}
    for g, _ in Counter(sig).most_common():
        letters[g] = "eager" if g == ("eager",) else chr(65 + len([x for x in letters.values() if x != "eager"]) % 26) + (
            str(len(letters) // 26) if len(letters) >= 26 else "")
    span = {k: (min(x[0] for x in ks), max(x[1] for x in ks), sum(x[1] - x[0] for x in ks)) for k, (_, ks) in enumerate(groups)}
    total = (span[len(groups) - 1][1] - span[0][0]) / 1e3
    print(f"groups {len(groups)} over {total / 1e3:.2f} ms")
    print(f"  {'graph':6s} {'runs':>5s} {'nodes':>6s} {'wall us':>9s} {'kernels us':>10s} {'busy us':>8s} {'share':>6s}  first and last kernel")
    by = defaultdict(list)
    for k, g in enumerate(sig):
        by[g].append(k)
    for g, ks in sorted(by.items(), key=lambda kv: -sum(span[k][1] - span[k][0] for k in kv[1])):
        wall = sum(span[k][1] - span[k][0] for k in ks) / 1e3
        kern = sum(span[k][2] for k in ks) / 1e3
        nodes = sum(len(groups[k][1]) for k in ks) / len(ks)
        busy = sum(union(groups[k][1]) for k in ks) / 1e3
        print(f"  {letters[g]:6s} {len(ks):5d} {nodes:6.0f} {wall / len(ks):9.1f} {kern / len(ks):10.1f} {busy / len(ks):8.1f} "
              f"{100 * wall / total:5.1f}%  {groups[ks[0]][1][0][2][:34]} .. {groups[ks[0]][1][-1][2][:34]}")
    idle = defaultdict(list)
    for k in range(len(groups) - 1):
        idle[(letters[sig[k]], letters[sig[k + 1]])].append((span[k + 1][0] - span[k][1]) / 1e3)
    print("card idle between two groups (us): mean, median, count, share of the window")
    for (x, y), v in sorted(idle.items(), key=lambda kv: -sum(kv[1]))[:14]:
        v = sorted(v)
        print(f"  {x:6s} -> {y:6s} {sum(v) / len(v):9.1f} {v[len(v) // 2]:9.1f} {len(v):6d} {100 * sum(v) / total:5.1f}%")
    for g, ks in sorted(by.items(), key=lambda kv: -sum(span[k][2] for k in kv[1])):
        if len(ks) < a.min_replays or (a.only and letters[g] != a.only):
            continue
        agg = defaultdict(lambda: [0.0, 0])
        for k in ks:
            for s, e, n, gx, bx in groups[k][1]:
                v = agg[(n, gx, bx)]
                v[0] += (e - s) / 1e3
                v[1] += 1
        R = len(ks)
        tot = sum(v[0] for v in agg.values()) / R
        print(f"\ngraph {letters[g]}: {R} runs, {tot:.1f} us of kernels a run")
        if a.only and g != ("eager",):
            one = groups[ks[len(ks) // 2]][1]
            t0, end = one[0][0], one[0][0]
            for j, (s, e, n, gx, bx) in enumerate(one):
                print(f"  {j:5d} {(s - t0) / 1e3:9.2f} {n[:52]:52s} {gx:6d} {bx:4d} {(e - s) / 1e3:8.2f} us  after the last end {(s - end) / 1e3:7.2f}")
                end = max(end, e)
            continue
        for (n, gx, bx), (us, c) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:a.top]:
            print(f"  {n[:52]:52s} {gx:6d} {bx:4d} {c / R:8.2f} x {us / c:8.2f} us = {us / R:9.1f} us {100 * us / R / tot:5.1f}%")
        names_sum = defaultdict(lambda: [0.0, 0.0])
        for (n, _, _), (us, c) in agg.items():
            names_sum[n][0] += us / R
            names_sum[n][1] += c / R
        print("  by name: " + ", ".join(f"{n} {us:.0f} us/{c:.0f}" for n, (us, c) in
                                        sorted(names_sum.items(), key=lambda kv: -kv[1][0])[:a.top]))


if __name__ == "__main__":
    main()
