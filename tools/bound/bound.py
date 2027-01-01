#!/usr/bin/env python3
"""bound.py TRACE MODEL --rows N --topk K [--card-share S] [--schedule]
How far a traced verify pass of a looped MoE (qwen4exp) is from three lower bounds, and where the time over them lies.

  1 bytes     the weight bytes the pass must read, at the card's measured read rate
  2 path      the longest chain of launches that read each other's results, each reading its weights at that rate
  3 schedule  the same chain with each launch's measured time; with --schedule (OR-Tools) also the shared rate

TRACE is an nsys export (.sqlite) and MODEL the GGUF file it ran, of which only the header is read. --cut stores a part
of both as a .tsv and a .json, which are read as well. README.md has the premises; --self-test runs the stored samples.
"""
import argparse
import os
import statistics as st
import subprocess
import sys
from collections import Counter

from launches import Graph, cut, header, kernels, passes, tensors_of

HERE = os.path.dirname(os.path.abspath(__file__))
# Measured on one RTX 5090 and its host; README.md says how. Another machine gives its own.
CARD_RATE = 1671e3  # bytes/us: the output head's 437.04 MB in 261.56 us
HOST_RATE = 147.7e3  # bytes/us: the host memory's read rate with 32 threads
GAP = 0.185  # us between two launches of one graph where one reads the other's result: the mean
FLOOR = 0.5  # us: the shortest kernel of the traces
# A join behind the host starts this long after the host's sum is there, and an expert row takes the host this long: the
# fit that turns a layer's wait into host rows.
HOST_START, HOST_ROW = 5.7, 13.1  # us


# ---- The bounds


def longest(graph, order, takes, host=(), handoff=None):
    """The end of the longest chain and its nodes. host[k]: the host's time between k's handoff and k."""
    end, via = {}, {}
    for k in order:
        before = max(graph.reads[k], key=end.get, default=None)
        start = end[before] + GAP if before else 0.0
        if k in host and end[handoff[k]] + host[k] > start:
            start, before = end[handoff[k]] + host[k], handoff[k]
        end[k], via[k] = start + takes[k], before
    k = max(end, key=end.get)
    last, path = end[k], []
    while k:
        path.append(k)
        k = via[k]
    return last, path


def scheduled(graph, order, us, lag, early, size, host, handoff, cap, limit=120):
    """CP-SAT's shortest schedule in which the launches at any time read no faster than `cap` in all."""
    from ortools.sat.python import cp_model

    m, unit = cp_model.CpModel(), 20
    ticks = lambda x: max(1, round(x * unit))
    horizon = 12000 * unit
    starts, ends, spans, asks = {}, {}, [], []
    for k in order:
        starts[k], ends[k] = m.NewIntVar(0, horizon, ""), m.NewIntVar(0, horizon, "")
        spans.append(m.NewIntervalVar(starts[k], ticks(us[k]), ends[k], ""))
        asks.append(int(1000 * size[k] / us[k] / cap))
        for r in graph.reads[k]:
            m.Add(ends[k] >= ends[r] + round(GAP * unit) + ticks(lag[k]))
            if k not in early:
                m.Add(starts[k] >= ends[r] + round(GAP * unit))
        if k in host:
            m.Add(starts[k] >= ends[handoff[k]] + ticks(host[k]))
    m.AddCumulative(spans, asks, 1000)
    last = m.NewIntVar(0, horizon, "")
    m.AddMaxEquality(last, list(ends.values()))
    m.Minimize(last)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds, solver.parameters.num_workers = limit, 6
    status = solver.StatusName(solver.Solve(m))
    found, least = solver.ObjectiveValue() / unit, solver.BestObjectiveBound() / unit
    return f"{status} {found:.0f} us, no schedule under {least:.0f}"


def peak(order, run, size, us):
    """The most bytes/us that launches side by side read in a pass, if each reads at its own mean rate."""
    edges = [(run[k][0], size[k] / us[k]) for k in order] + [(run[k][1], -size[k] / us[k]) for k in order]
    now = top = 0.0
    for _, change in sorted(edges):
        now += change
        top = max(top, now)
    return max(top, CARD_RATE)


def idle(runs, name):
    """us a pass with no kernel on the card, by the node that ends it; gaps up to 1 us together."""
    out = Counter()
    for run in runs:
        end = 0.0
        for k, (start, stop, _) in sorted(run.items(), key=lambda it: it[1][0]):
            if start > end:
                out[name[k] if start - end > 1 else "(gaps up to 1 us)"] += (start - end) / len(runs)
            end = max(end, stop)
    return out


def bounds(trace, model, rows, topk, share, schedule):
    held, experts, layers = header(tensors_of(model))
    runs = passes(kernels(trace), layers)
    name = {k: it[2] for k, it in runs[0].items()}
    median = lambda of: {k: st.median(of(run, k) for run in runs) for k in name}
    begins = median(lambda run, k: run[k][0])
    g = Graph(sorted(name, key=begins.get), name)
    order, size = g.order(), g.bytes(held, experts, topk * rows * share)
    input_end = lambda run, k: max((run[r][1] for r in g.reads[k]), default=run[k][0])
    us = median(lambda run, k: run[k][1] - run[k][0])
    lag = median(lambda run, k: run[k][1] - max(run[k][0], input_end(run, k)))
    lead = median(lambda run, k: run[k][0] - input_end(run, k))
    early = {k for k in order if lead[k] < 0}

    # The host's part shows only where it ends after the card's experts. Layer 0's has the launch call in it: left out.
    joins = [k for k in order if g.role[k] == "join"]
    of_layer = {(g.layer[k], g.role[k]): k for k in order}
    handoff = {k: of_layer[g.layer[k], "handoff"] for k in joins}
    late = lambda run, k: run[k][0] - run[of_layer[g.layer[k], "expert_sum"]][1] > 4.5
    hosts = [{k: run[k][0] - run[handoff[k]][1] for k in joins if g.layer[k] > 0 and late(run, k)} for run in runs]
    path_with = lambda takes, some=hosts: st.mean(longest(g, order, takes, host, handoff)[0] for host in some)

    fast = {k: max(FLOOR, size[k] / CARD_RATE) for k in order}
    expert = sum(v for (at, kind), v in held.items() if "_exps" in kind and at < layers) / (layers * experts)
    row_us = lambda wait: max(0.0, (wait - HOST_START) / HOST_ROW) * expert / HOST_RATE
    read = [{k: row_us(wait) for k, wait in host.items()} for host in hosts]
    spans = [max(it[1] for it in run.values()) for run in runs]
    alone, path = longest(g, order, lag)
    third = path_with(lag)
    print(f"{len(runs)} passes of {len(order)} launches over {layers} layers; measured {st.mean(spans):.0f} us (mean)")
    print(f"bound 1, bytes     {sum(size.values()) / CARD_RATE:6.0f} us ({sum(size.values()) / 1e6:.0f} MB)")
    print(f"bound 2, path      {path_with(fast, read):6.0f} us")
    print(f"bound 3, schedule  {third:6.0f} us ({third - alone:.0f} of it waits for the host)")
    if schedule:
        cap = st.median(peak(order, run, size, us) for run in runs[:40])
        host = min(hosts, key=lambda host: abs(path_with(lag, [host]) - third))
        shared = scheduled(g, order, us, lag, early, size, host, handoff, cap)
        print(f"bound 3 with the read rate shared, at most {cap / 1e3:.0f} GB/s: {shared}")

    on_path, table = set(path), []
    some = hosts[:: max(1, len(hosts) // 40)]
    now = path_with(lag, some)
    for role in set(g.role.values()):
        nodes = [k for k in order if g.role[k] == role]
        gain = now - path_with({**lag, **{k: fast[k] for k in nodes}}, some)
        mb, busy = sum(size[k] for k in nodes) / 1e6, sum(us[k] for k in nodes)
        table.append((gain, role, len(nodes), busy, sum(lag[k] for k in nodes if k in on_path), mb, mb / busy * 1e3))
    print(f"\n{'role':16}{'launches':>9}{'us':>7}{'on path':>9}{'MB':>7}{'GB/s':>7}{'gain at the rate, us':>22}")
    for gain, role, count, busy, pathed, mb, rate in sorted(table, key=lambda it: (-round(it[0]), it[1])):
        print(f"{role:16}{count:9}{busy:7.0f}{pathed:9.0f}{mb:7.0f}{rate:7.0f}{abs(gain):22.0f}")
    waits = idle(runs, name)
    print(f"\nthe card runs nothing for {sum(waits.values()):.0f} us a pass, ended by:")
    for ended_by, wait in waits.most_common(8):
        print(f"  {wait:6.1f}  {ended_by}")


# ---- Samples

SAMPLES = ("attention-and-delta", "host-tier")


def self_test():
    """Each stored sample gives the stored output, letter for letter. One that is gone is red, and so are none at all."""
    red = 0
    for name in SAMPLES:
        at = os.path.join(HERE, "sample", name)
        if not all(os.path.exists(at + it) for it in (".args", ".tsv", ".json", ".out")):
            red += 1
            print(f"{name}: NOT THERE, or not all of it, in sample/")
            continue
        flags = open(at + ".args").read().split()
        words = [sys.executable, __file__, at + ".tsv", at + ".json", *flags]
        done = subprocess.run(words, capture_output=True, text=True)
        same = done.stdout == open(at + ".out").read() and done.returncode == 0
        red += not same
        print(f"{name}: {'as stored' if same else 'DIFFERS from sample/*.out'}")
        if not same:
            print(done.stdout + done.stderr)
    return red


def main():
    asked = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    asked.add_argument("trace", nargs="?")
    asked.add_argument("model", nargs="?")
    asked.add_argument("--rows", type=int, help="the rows of a pass: the draft's ids and one")
    asked.add_argument("--topk", type=int, help="the experts a row is routed to")
    asked.add_argument("--card-share", type=float, default=1.0, help="the routed rows' experts that the card holds")
    asked.add_argument("--schedule", action="store_true", help="bound 3 with CP-SAT as well: ortools==9.15.6755")
    asked.add_argument("--cut", metavar="NAME", help="write 4 layers, the head and 5 passes as NAME.tsv and NAME.json")
    asked.add_argument("--self-test", action="store_true")
    it = asked.parse_args()
    if it.self_test:
        sys.exit(self_test())
    if not it.trace or not it.model:
        asked.error("TRACE and MODEL")
    if it.cut:
        for suffix, text in zip((".tsv", ".json"), cut(kernels(it.trace), tensors_of(it.model), 4, 5)):
            with open(it.cut + suffix, "w") as file:
                file.write(text)
    elif it.rows and it.topk:
        bounds(it.trace, it.model, it.rows, it.topk, it.card_share, it.schedule)
    else:
        asked.error("--rows and --topk")


if __name__ == "__main__":
    main()
