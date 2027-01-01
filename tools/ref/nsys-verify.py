#!/usr/bin/env python3
"""Where the time of a pass goes, by its rows: one or two Nsight Systems sqlite exports of a graph-mode run with
--cuda-graph-trace=node.

  nsys-verify.py <run>.sqlite [<other>.sqlite] [--rows PREFIX:BLOCKS] [--pass-kernels N] [--site REGEX]
                 [--kind NAME=REGEX]... [--predict FILE] [--top N]
  nsys-verify.py --self-test

A pass is the kernels one `cuGraphLaunch` made (its correlationId), N of them or more, sorted by their starts. Its rows
are the blocks of its first --rows kernel over BLOCKS (`embed_rows:8`). Every table has a column a row count, in us a
pass, the mean over that count's passes, so a table's lines sum to its pass:

  pass     its first kernel's start -> its last one's end (the median beside it), and its three parts: `runs`, some
           kernel runs; `gaps`, none does for less than 2 us (with how many); `waits`, none does for longer, by the
           kernel that ends each: the pass waits for its host there
  kind     the pass cut at each --site kernel (what opens a layer's site): `site`, from there to the end of the last
           kernel of the leading run that match it; then the rest up to the next site, by the first --kind one of whose
           kernels match, `rest` where none does and `tail` for the last site's; waits are left out of both
  kernel   by name: how many, their durations' sum, and the time they move the pass's end on. A kernel that runs under
           another adds a duration and moves nothing: the end is what a shorter one shortens

With a second trace the kernel table is the second's moves less the first's. --predict reads lines `NAME ROWS US` and
puts them beside the pass, a part or a kind of that name. The tracer's launch calls take longer, so a wait is longer
than the engine's own. Read-only.

Without --site, a kernel named `hc_` that the default holds neither as a site's nor as none's is an error: its time would
go to another line of the table.
"""
import argparse
import os
import re
import sqlite3
import statistics
import sys
import tempfile
from collections import Counter, defaultdict

WAIT = 2000
KINDS = ["attn=qsa_|gqa_flash", "ffn=router", "gdn=gdn_"]
SITE = r"hc_(gated|narrow|ahead|held)_(norm|down|up|enter|lo|mix)"
# The hyper-connection launches that belong to no site: they go with what runs around them.
NO_SITE = r"hc_gated_combine"


def load(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    launches = {c for c, n in db.execute("SELECT correlationId, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME")
                if names.get(n, "").startswith("cuGraphLaunch")}
    by = defaultdict(list)
    for s, e, n, c, x in db.execute('SELECT start, "end", shortName, correlationId, gridX FROM '
                                    "CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"):
        if c in launches:
            by[c].append((s, e, names.get(n, str(n)).split("(")[0], x))
    db.close()
    return list(by.values())


def one(g, site, kinds):
    """A pass's kernels `g` as counters of ns: its parts, its kinds, and per kernel the count, duration and move."""
    part, kind = Counter(), Counter()
    count, dur, move = Counter(), Counter(), Counter()
    waits = Counter()
    end, at, seg = g[0][0], "head", Counter()
    leading, names = False, []

    def close(last):
        if at == "head":
            name = "head"
        else:
            name = "tail" if last else next((k for k, m in kinds if any(m.search(n) for n in names)), "rest")
            kind["site"] += seg["site"]
        kind[name] += seg["body"]

    for s, e, n, _ in g:
        opens = bool(site.search(n))
        if opens and not leading:
            close(False)
            at, seg, names = "site", Counter(), []
        leading = opens
        names.append(n)
        gap, on = max(0, s - end), max(0, e - max(s, end))
        if gap >= WAIT:
            waits[n] += gap
            part["waits"] += gap
            gap = 0
        elif gap:
            part["gaps"] += gap
            part["n gaps"] += 1
        # The gap ahead of a kernel goes with it.
        seg["site" if opens else "body"] += gap + on
        part["runs"] += on
        count[n] += 1
        dur[n] += e - s
        move[n] += on
        end = max(end, e)
    close(True)
    part["pass"] = end - g[0][0]
    return {"part": part, "kind": kind, "count": count, "dur": dur, "move": move, "waits": waits}


def passes(path, rows, least, site, kinds):
    prefix, blocks = rows
    out = defaultdict(list)
    for g in load(path):
        if len(g) < least:
            continue
        x = next((x for _, _, n, x in g if n.startswith(prefix)), None)
        if x is None or x % blocks:
            sys.exit(f"nsys-verify.py: {path}: a pass of {len(g)} kernels whose rows --rows {prefix}:{blocks} does not "
                     f"give ({'no such kernel' if x is None else f'{x} blocks'})")
        odd = {n for _, _, n, _ in g if n.startswith("hc_") and not site.search(n) and not re.match(NO_SITE, n)}
        if site.pattern == SITE and odd:
            sys.exit(f"nsys-verify.py: {path}: {', '.join(sorted(odd))}: no hyper-connection launch this tool knows "
                     "(SITE or NO_SITE names it, or --site says what opens a site)")
        out[x // blocks].append(one(g, site, kinds))
    if not out:
        sys.exit(f"nsys-verify.py: {path}: no cuGraphLaunch of {least} kernels or more (--pass-kernels, or a trace "
                 "without --cuda-graph-trace=node)")
    return dict(sorted(out.items()))


def mean(ps, what, name):
    return sum(p[what][name] for p in ps) / len(ps)


def line(name, cells, end=""):
    print(f"  {name:<34}" + "".join(cells) + end)


def show(path, by, predicted):
    print(f"{path}: " + ", ".join(f"{len(ps)} passes of {r} rows" for r, ps in by.items()))
    line("us a pass", [f"{f'{r} rows':>18}" for r in by])

    def row(what, name, extra=lambda ps: ""):
        cells = []
        for r, ps in by.items():
            v, p = mean(ps, what, name) / 1e3, predicted.get((name, r))
            cells.append(f"{v:9.1f}{'' if p is None else f' ({p:.0f})':>9}")
        line(name, cells, "  " + "; ".join(filter(None, map(extra, by.values()))))

    row("part", "pass", lambda ps: f"median {statistics.median(p['part']['pass'] for p in ps) / 1e3:.1f}")
    row("part", "runs")
    row("part", "gaps", lambda ps: f"{mean(ps, 'part', 'n gaps'):.0f} of them")
    row("part", "waits", lambda ps: ", ".join(
        f"{sum(p['waits'][k] for p in ps) / len(ps) / 1e3:.1f} {k}" for k, _ in
        sum((p["waits"] for p in ps), Counter()).most_common(1)))
    for k in sorted({k for ps in by.values() for p in ps for k in p["kind"]}):
        row("kind", k)


def kernels(by, top, base=None):
    """The kernel table of `by`, or with `base` its moves less that trace's at each row count both have."""
    names = {n for ps in [*by.values(), *(base or {}).values()] for p in ps for n in p["count"]}
    rows = [r for r in by if base is None or r in base]
    if not rows:
        sys.exit("nsys-verify.py: the two traces have no row count in common")
    cell = lambda n, r, what: mean(by[r], what, n) - (mean(base[r], what, n) if base else 0)
    order = sorted(names, key=lambda n: -sum(abs(cell(n, r, "move")) for r in rows))
    line("kernel" if base is None else "kernel, the second less the first",
         [f"{f'{r} rows: n':>12}{'dur':>8}{'moves':>8}" for r in rows])
    fmt = lambda n, r: (f"{cell(n, r, 'count'):12.1f}{cell(n, r, 'dur') / 1e3:8.1f}{cell(n, r, 'move') / 1e3:8.1f}")
    for n in order[:top]:
        line(n, [fmt(n, r) for r in rows])
    left = order[top:]
    line(f"{len(left)} more", [f"{sum(cell(n, r, 'count') for n in left):12.1f}"
                               f"{sum(cell(n, r, 'dur') for n in left) / 1e3:8.1f}"
                               f"{sum(cell(n, r, 'move') for n in left) / 1e3:8.1f}" for r in rows])
    line("all", [f"{sum(cell(n, r, 'count') for n in names):12.1f}{sum(cell(n, r, 'dur') for n in names) / 1e3:8.1f}"
                 f"{sum(cell(n, r, 'move') for n in names) / 1e3:8.1f}" for r in rows])


def write(path, graphs):
    """A trace of `graphs`, each (its launch's name, its kernels as (start us, end us, name, blocks))."""
    names = sorted({k[2] for _, g in graphs for k in g} | {n for n, _ in graphs})
    ids = {n: i for i, n in enumerate(names)}
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, "end" INTEGER, shortName INTEGER, '
               "correlationId INTEGER, gridX INTEGER)")
    db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (correlationId INTEGER, nameId INTEGER)")
    db.executemany("INSERT INTO StringIds VALUES (?, ?)", [(i, n) for n, i in ids.items()])
    for c, (n, g) in enumerate(graphs):
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?)", (c, ids[n]))
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)",
                       [(round(s * 1000), round(e * 1000), ids[k], c, x) for s, e, k, x in g])
    db.commit()
    db.close()


def self_test():
    # us: two sites, a kernel under another, one gap, one wait inside the first body, and a last site's tail.
    two = [(0, 2, "embed_rows_bf16", 16), (2, 4, "hc_narrow_norm_4", 8), (5, 9, "hc_narrow_down_4", 9),
           (9, 19, "gdn_conv", 1), (10, 15, "q8", 1), (29, 31, "q8", 1),
           (31, 33, "hc_narrow_norm_4", 8), (33, 40, "router_fused", 1), (38, 44, "q8", 1),
           (44, 46, "hc_narrow_norm_4", 8), (46, 60, "gemv", 1)]
    three = [(s, e, n, 24 if n.startswith("embed") else x) for s, e, n, x in two]
    want = {"part": {"pass": 60, "runs": 49, "gaps": 1, "n gaps": 1, "waits": 10},
            "kind": {"head": 2, "site": 11, "gdn": 12, "ffn": 11, "tail": 14},
            "waits": {"q8": 10}, "dur": {"q8": 13}, "move": {"q8": 6, "gdn_conv": 10}, "count": {"q8": 3}}
    kinds = [(k, re.compile(m)) for k, m in (x.split("=", 1) for x in KINDS)]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.sqlite")
        write(path, [("cuGraphLaunch", two), ("cuGraphLaunch", three), ("cuLaunchKernel", two),
                     ("cuGraphLaunch", two[:3])])
        by = passes(path, ("embed_rows", 8), 4, re.compile(SITE), kinds)

        def renamed(a, b):
            """The kinds of `two` with the kernel `a` named `b`, or the error's text."""
            p = os.path.join(d, b + ".sqlite")
            write(p, [("cuGraphLaunch", [(s, e, n.replace(a, b), x) for s, e, n, x in two])])
            try:
                return passes(p, ("embed_rows", 8), 4, re.compile(SITE), kinds)[2][0]["kind"]
            except SystemExit as e:
                return str(e)

        # A site's first launch in each form, a down of another form, and a name no form has.
        norms = {n: renamed("hc_narrow_norm_4", n) for n in
                 ("hc_ahead_norm_4", "hc_narrow_norm_ahead_4", "hc_gated_norm_4", "hc_gated_enter_4x256")}
        norms["hc_held_down_bf16_4"] = renamed("hc_narrow_down_4", "hc_held_down_bf16_4")
        odd, alone = renamed("hc_narrow_norm_4", "hc_novel_norm_4"), renamed("gdn_conv", "hc_gated_combine_4")
    got = by[2][0]
    unit = lambda k, v: v if k == "n gaps" else v / 1e3
    bad = [(w, k, got[w][k]) for w, d in want.items() for k, v in d.items()
           if (got[w][k] if w == "count" else unit(k, got[w][k])) != v]
    if [(r, len(ps)) for r, ps in by.items()] != [(2, 1), (3, 1)]:
        bad.append(("rows", {r: len(ps) for r, ps in by.items()}))
    bad += [(n, k) for n, k in norms.items() if k != got["kind"]]
    if "hc_novel_norm_4" not in odd:
        bad.append(("an unknown hc_ launch", odd))
    if not isinstance(alone, Counter) or alone["site"] != got["kind"]["site"]:
        bad.append(("a combine alone", alone))
    n = sum(map(len, want.values())) + 3 + len(norms) + 2
    if set(got["kind"]) != set(want["kind"]):
        bad.append(("kinds", set(got["kind"])))
    whole = got["part"]["runs"] + got["part"]["gaps"] == sum(got["kind"].values())
    if not whole:
        bad.append(("the kinds' sum", got["kind"]))
    print(f"nsys-verify self-test: {n - len(bad)} of {n} as built" + (f", not {bad}" if bad else ""))
    sys.exit(bool(bad))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(usage=__doc__.split("\n\n")[1])
    ap.add_argument("sqlite", nargs="*")
    ap.add_argument("--rows", default="embed_rows:8")
    ap.add_argument("--pass-kernels", type=int, default=300)
    ap.add_argument("--site", default=SITE)
    ap.add_argument("--kind", action="append", metavar="NAME=REGEX")
    ap.add_argument("--predict")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    if not 1 <= len(a.sqlite) <= 2:
        ap.error("one trace or two, or --self-test")
    prefix, _, blocks = a.rows.rpartition(":")
    if not prefix or not blocks.isdigit() or blocks == "0":
        ap.error("--rows PREFIX:BLOCKS")
    kinds = [(k, re.compile(m)) for k, _, m in (x.partition("=") for x in a.kind or KINDS)]
    predicted = {}
    if a.predict:
        with open(a.predict) as f:
            for name, rows, us in (x.split() for x in f if x.strip() and not x.startswith("#")):
                predicted[name, int(rows)] = float(us)
    traces = [passes(p, (prefix, int(blocks)), a.pass_kernels, re.compile(a.site), kinds) for p in a.sqlite]
    for path, by in zip(a.sqlite, traces):
        show(path, by, predicted)
        kernels(by, a.top)
        print()
    if len(traces) == 2:
        kernels(traces[1], a.top, traces[0])
