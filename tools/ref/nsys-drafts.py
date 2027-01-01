#!/usr/bin/env python3
"""A drafted round's spans on the card, and what the engine thread does in the two between its launches, from an
Nsight Systems sqlite export of a graph-mode run with --cuda-graph-trace=node.

  nsys-drafts.py <run>.sqlite [--draft-first PREFIX[,PREFIX]] [--draft-last PREFIX] [--pass-kernels N]
                 [--from R] [--rounds]
  nsys-drafts.py --self-test

A pass is the kernels one `cuGraphLaunch` made (its correlationId), N of them or more. A round is a pass with a draft
since the pass before it: a draft holds a --draft-first kernel (`mtp_input`, `draft_pack`) and runs from the first
kernel of the graph that one is in (its own start outside a graph) to the end of the --draft-last one
(`argmax_p_rows`) after it. The spans sum to a round:

  draft->pass   the last draft's last kernel's end -> the pass's first kernel's start. In it, on the thread that
                launched the pass:
                  before the call   that end -> the start of the pass's `cuGraphLaunch`: the driver calls in it by
                                    name, and `no call`, the time in none
                  call->kernel      the launch call's start -> the first kernel's start
                and `call after`, how long the call goes on past that start (it hides under the pass).
  pass->draft   the pass before's last kernel's end -> the first draft's first kernel's start, its driver calls by
                name and `no call`.
  draft I       each draft, and `before it`, the span from the draft before.
  pass          the pass's first kernel's start -> its last kernel's end, and the part of it no kernel runs in: by the
                kernel that ends the wait where one is 2 us or longer (`shorter`, the others). A pass waits for its
                host here (rows the host reads after the launch, a host leg), and the tracer's longer launch call
                makes such a wait longer than the engine's own.

A span's `copies` and `kernels` are the parts of it a copy and a kernel cover on the card (a take-back's, a token's):
the card is not idle there. A trace without the copy table is refused. A driver call that spans an edge counts by its
part inside. A negative span (the launch came before the draft ended) is kept as it is. The tracer stretches every
driver call, so the shares are read, not the sum. Read-only.
"""
import argparse
import bisect
import os
import sqlite3
import statistics
import sys
import tempfile
from collections import defaultdict


def load(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    ks = [(s, e, names.get(n, str(n)).split("(")[0], c) for s, e, n, c in db.execute(
        "SELECT start, end, shortName, correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")]
    calls = [(s, e, names.get(n, str(n)), t, c) for s, e, n, t, c in db.execute(
        "SELECT start, end, nameId, globalTid, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start")]
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'CUPTI_ACTIVITY_KIND_MEMCPY'").fetchone():
        sys.exit("nsys-drafts.py: the trace has no copy table (CUPTI_ACTIVITY_KIND_MEMCPY)")
    copies = db.execute('SELECT start, "end" FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start').fetchall()
    db.close()
    return ks, calls, copies


def covered(copies, a, b):
    """The ns of `a..b` a copy runs in."""
    n, t = 0, a
    for s, e in copies[max(0, bisect.bisect_left(copies, (a,)) - 64):bisect.bisect_left(copies, (b,))]:
        s, e = max(s, t), min(e, b)
        if e > s:
            n, t = n + e - s, e
    return n


def spent(calls, a, b):
    """One thread's driver calls (in start order) inside `a..b`, ns by name, and the time in none. The scan starts a few
    calls before `a`: a thread's calls do not nest deeper."""
    by, t, none = defaultdict(int), a, 0
    for s, e, n in calls[max(0, bisect.bisect_left(calls, (a,)) - 4):bisect.bisect_left(calls, (b,))]:
        s, e = max(s, t), min(e, b)
        if e <= s:
            continue
        none += s - t
        by[n.split("_v")[0]] += e - s
        t = e
    return by, none + max(0, b - t)


def drafts_of(of, group, first, last):
    """The drafts among the kernels `of` between two passes: each (start, end) from the first kernel of the graph its
    `first` kernel is in to its `last` kernel's end."""
    out, start = [], None
    for s, e, n, c in of:
        if n.startswith(first):
            start = min(group[c])[0] if c in group else s
        elif n.startswith(last) and start is not None:
            out.append((start, e))
            start = None
    return out


def waits(g):
    """The spans of a pass's kernels `g` in which none runs, ns by the kernel that ends each."""
    by, t = defaultdict(int), None
    for s, e, n, _ in sorted(g):
        if t is not None and s > t:
            by[n if s - t >= 2000 else "shorter"] += s - t
        t = e if t is None else max(t, e)
    return by


def rounds(ks, calls, copies, first, last, least):
    launch = {c: (s, e, t) for s, e, n, t, c in calls if n.startswith("cuGraphLaunch")}
    by_thread = defaultdict(list)
    for s, e, n, t, _ in calls:
        by_thread[t].append((s, e, n))
    starts = [k[0] for k in ks]
    group = defaultdict(list)
    for k in ks:
        if k[3] in launch:
            group[k[3]].append(k)
    passes = sorted((g[0][0], max(k[1] for k in g), c) for c, g in group.items() if len(g) >= least)
    if not passes:
        sys.exit(f"nsys-drafts.py: no cuGraphLaunch of {least} kernels or more (--pass-kernels, or a trace without "
                 "--cuda-graph-trace=node)")
    first = tuple(first.split(","))
    if not any(k[2].startswith(first) for k in ks) or not any(k[2].startswith(last) for k in ks):
        sys.exit(f"nsys-drafts.py: no draft kernel {first} .. {last!r} in the trace")
    out = []
    for (_, end0, _), (start, _, c) in zip(passes, passes[1:]):
        of = ks[bisect.bisect_left(starts, end0):bisect.bisect_left(starts, start)]
        drafts = drafts_of(of, group, first, last)
        if not drafts:
            continue
        d0, d1, (l0, l1, tid) = drafts[0][0], drafts[-1][1], launch[c]
        by = waits(group[c])
        out.append({"drafts": len(drafts), "each": [e - s for s, e in drafts],
                    "between": [b[0] - a[1] for a, b in zip(drafts, drafts[1:])],
                    "pass": max(k[1] for k in group[c]) - start, "waits": dict(by), "wait": sum(by.values()),
                    "gap": start - d1, "before": l0 - d1,
                    "call": start - l0, "after": l1 - start,
                    "in": spent(by_thread[tid], d1, l0) if l0 > d1 else ({}, 0),
                    "gap_copies": covered(copies, d1, start),
                    "back": d0 - end0, "back_copies": covered(copies, end0, d0),
                    "back_kernels": covered([k[:2] for k in of], end0, d0),
                    "back_in": spent(by_thread[tid], end0, d0)})
    if not out:
        sys.exit("nsys-drafts.py: no pass follows a draft")
    return out


def table(title, rows, key, inside, copies):
    us = lambda v: v / 1e3
    n = len(rows)
    print(f"{title}: mean {us(sum(r[key] for r in rows)) / n:.1f} us, median "
          f"{us(statistics.median(r[key] for r in rows)):.1f}, worst {us(max(r[key] for r in rows)):.1f}; "
          f"copies {us(sum(r[copies] for r in rows)) / n:.1f}")
    by = defaultdict(int)
    for r in rows:
        for k, v in r[inside][0].items():
            by[k] += v
    by["no call"] = sum(r[inside][1] for r in rows)
    for k, v in sorted(by.items(), key=lambda x: -x[1]):
        print(f"    {us(v) / n:7.1f}  {k}")


def report(rows, each):
    n = len(rows)
    mean = lambda k: sum(r[k] for r in rows) / n / 1e3
    if each:
        for i, r in enumerate(rows):
            print(f"round {i}: drafts {r['drafts']} draft->pass {r['gap'] / 1e3:.1f} = before the call "
                  f"{r['before'] / 1e3:.1f} + call->kernel {r['call'] / 1e3:.1f}; pass->draft {r['back'] / 1e3:.1f}")
    table("pass->draft", rows, "back", "back_in", "back_copies")
    print(f"    kernels {mean('back_kernels'):.1f} (in it, whatever the thread does)")
    for i in range(max(r["drafts"] for r in rows)):
        of = [r for r in rows if r["drafts"] > i]
        each = [r["each"][i] / 1e3 for r in of]
        gap = f", before it {sum(r['between'][i - 1] for r in of) / len(of) / 1e3:.1f}" if i else ""
        print(f"draft {i + 1}: mean {sum(each) / len(of):.1f} us, median {statistics.median(each):.1f}, worst "
              f"{max(each):.1f}{gap} ({len(of)} rounds)")
    table("draft->pass, before the call", rows, "before", "in", "gap_copies")
    print(f"pass: mean {mean('pass'):.1f} us, no kernel in {mean('wait'):.1f} of it")
    by = defaultdict(int)
    for r in rows:
        for k, v in r["waits"].items():
            by[k] += v
    for k, v in sorted(by.items(), key=lambda x: -x[1])[:6]:
        print(f"    {v / n / 1e3:7.1f}  {k}")
    print(f"summary rounds={n} draft_pass_us={mean('gap'):.1f} before_call_us={mean('before'):.1f} "
          f"call_kernel_us={mean('call'):.1f} call_after_us={mean('after'):.1f} pass_draft_us={mean('back'):.1f} "
          f"pass_draft_copies_us={mean('back_copies'):.1f} pass_draft_kernels_us={mean('back_kernels'):.1f} "
          f"drafts_us={sum(sum(r['each']) for r in rows) / n / 1e3:.1f} "
          f"between_us={sum(sum(r['between']) for r in rows) / n / 1e3:.1f} pass_us={mean('pass'):.1f} "
          f"pass_wait_us={mean('wait'):.1f}")


def self_test():
    tid, other = 7, 9
    # us: a pass of four kernels, a take-back of one outside a graph, two drafts (the first's graph opens with a kernel
    # that is no --draft-first one), then a pass that waits once: the known spans below.
    kernels = [(0, 5, "a", 1), (5, 10, "a", 1), (10, 20, "a", 1), (20, 30, "a", 1), (40, 52, "back", 5),
               (100, 104, "embed", 2),
               (104, 120, "mtp_input", 2), (120, 140, "argmax_p_rows_fault", 2), (147, 150, "mtp_input", 4),
               (150, 200, "argmax_p_rows_fault", 4), (290, 295, "a", 3), (295, 300, "a", 3), (301, 310, "a", 3),
               (325, 350, "b", 3)]
    calls = [(-5, -1, "cuGraphLaunch", tid, 1), (25, 50, "cuEventQuery", tid, 10), (60, 80, "cuGraphLaunch", tid, 2),
             (82, 90, "cuGraphLaunch", tid, 4),
             (190, 210, "cuEventQuery", tid, 11), (205, 260, "cuMemcpyHtoDAsync_v2", other, 12),
             (220, 230, "cuMemcpyHtoDAsync_v2", tid, 13), (240, 305, "cuGraphLaunch", tid, 3)]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.sqlite")
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, "end" INTEGER, shortName INTEGER, '
                   "correlationId INTEGER)")
        db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, "end" INTEGER, nameId INTEGER, '
                   "globalTid INTEGER, correlationId INTEGER)")
        db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, "end" INTEGER)')
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?)",
                       [(s * 1000, e * 1000) for s, e in ((5, 45), (40, 55), (195, 204), (285, 295))])
        ids = {n: i for i, n in enumerate(sorted({k[2] for k in kernels} | {c[2] for c in calls}))}
        db.executemany("INSERT INTO StringIds VALUES (?, ?)", [(i, n) for n, i in ids.items()])
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)",
                       [(s * 1000, e * 1000, ids[n], c) for s, e, n, c in kernels])
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, ?)",
                       [(s * 1000, e * 1000, ids[n], t, c) for s, e, n, t, c in calls])
        db.commit()
        db.close()
        (r,) = rounds(*load(path), "mtp_input,draft_pack", "argmax_p_rows", 4)
    us = lambda v: ({k: x / 1e3 for k, x in v[0].items()}, v[1] / 1e3)
    one = lambda v: ({k: x / 1e3 for k, x in v.items()} if isinstance(v, dict) else [x / 1e3 for x in v]
                     if isinstance(v, list) else us(v) if isinstance(v, tuple) else v / 1e3)
    got = {k: v if k == "drafts" else one(v) for k, v in r.items()}
    want = {"drafts": 2, "each": [40, 53], "between": [7], "pass": 60, "wait": 16, "waits": {"shorter": 1, "b": 15},
            "back_kernels": 12, "gap": 90, "before": 40, "call": 50, "after": 15, "gap_copies": 9, "back_copies": 25,
            "in": ({"cuEventQuery": 10, "cuMemcpyHtoDAsync": 10}, 20), "back": 70,
            "back_in": ({"cuEventQuery": 20, "cuGraphLaunch": 28}, 22)}
    bad = {k: (got[k], w) for k, w in want.items() if got[k] != w}
    print(f"nsys-drafts self-test: {len(want) - len(bad)} of {len(want)} spans as built"
          + (f", not {bad}" if bad else ""))
    sys.exit(bool(bad))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(usage=__doc__.split("\n\n")[1])
    ap.add_argument("sqlite", nargs="?")
    ap.add_argument("--draft-first", default="mtp_input,draft_pack")
    ap.add_argument("--draft-last", default="argmax_p_rows")
    ap.add_argument("--pass-kernels", type=int, default=300)
    ap.add_argument("--from", dest="start", type=int, default=0, help="leave out the rounds before this one")
    ap.add_argument("--rounds", action="store_true", help="a line a round")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    if not a.sqlite:
        ap.error("a trace, or --self-test")
    rows = rounds(*load(a.sqlite), a.draft_first, a.draft_last, a.pass_kernels)[a.start:]
    if not rows:
        sys.exit(f"nsys-drafts.py: no round from {a.start} on")
    report(rows, a.rounds)
