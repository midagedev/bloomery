#!/usr/bin/env python3
"""Reads the replay census of a bloomery-gpu build made with BLOOMERY_MMA_CENSUS=1 (crates/gpu/src/gemm/f32tile.rs).

  mma-census.py LOG [--label NAME] [--top N]
  mma-census.py --self-test

LOG is the stdout of a process that ran a prompt pass on such a build. Two line kinds, printed by the device:

  MMACENSUS call rows=R units=K n=N grid=G scaled=S     one a MMA launch, from block 0
  MMACENSUS replay rows=R units=K n=N grid=G row0=A col0=B   one a block the exact owner replays
  MMACENSUS fifo set=B applied=N                        one a context, from the host: the printf FIFO the driver holds

A launch's replay lines follow its call line before the next launch's (one stream, no overlap), so a replay line is
attributed to the last call line, and a line whose shape differs from it is counted as `strays` (a stream overlap or a
lost call line: when it is not 0, the per-call columns are lower bounds and the per-block ones still hold).
Prints the totals first (so a `head` keeps them), then per site (rows, units, n, grid, scaled): launches, launches with a
replay, replaying blocks, blocks of those launches, and the replaying share of all blocks. The FIFO is circular: a first
context whose resize the driver refused (or that holds less than the 256 MB asked for) is a warning, because lines can
then be lost without a stray showing. Exit 0 always; a log with no census line is a named error (2): the build carried
no census, or the pass ran no MMA launch.
"""
import re
import sys
from collections import defaultdict

LINE = re.compile(r"MMACENSUS (call|replay) (.*)")
FIFO = re.compile(r"MMACENSUS fifo set=(True|False|true|false) applied=(None|Some\((\d+)\))")
FIFO_ASKED = 256 << 20


def fields(text):
    return {k: int(v) for k, v in (kv.split("=") for kv in text.split())}


def fifo_note(first):
    """The warning for the first context's FIFO line (`None` when no line: a build before the line existed)."""
    if first is None:
        return "fifo: no MMACENSUS fifo line (the FIFO size is not known)"
    ok, applied = first
    if applied is None:
        return "fifo WARNING: the driver's FIFO size is unreadable; lines may have been lost"
    if applied < FIFO_ASKED:
        return f"fifo WARNING: the first context holds {applied} bytes (asked {FIFO_ASKED}, set ok={ok}); lines may have been lost"
    return f"fifo: {applied} bytes held by the first context"


SELF_TEST_LOG = """noise
MMACENSUS fifo set=True applied=Some(268435456)
MMACENSUS call rows=3072 units=2048 n=384 grid=72 scaled=0
MMACENSUS replay rows=3072 units=2048 n=384 grid=72 row0=0 col0=128
MMACENSUS replay rows=3072 units=2048 n=384 grid=72 row0=128 col0=128
MMACENSUS call rows=3072 units=2048 n=384 grid=72 scaled=0
MMACENSUS call rows=1024 units=512 n=384 grid=24 scaled=1
MMACENSUS replay rows=9 units=9 n=9 grid=9 row0=0 col0=0
MMACENSUS fifo set=False applied=Some(1048576)
"""


def self_test():
    """The summarizer on a synthetic log whose answers are known: 3 launches, 1 replayed, 2 replaying blocks of 168, 1 stray."""
    import contextlib
    import io
    import os
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
        f.write(SELF_TEST_LOG)
        path = f.name
    try:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(["mma-census.py", path])
    finally:
        os.unlink(path)
    text = out.getvalue()
    want = "total: launches=3 replayed_launches=1 (33.33%) replay_blocks=2 of 168 (1.190%) sites=2 strays=1"
    ok = rc == 0 and want in text and "fifo: 268435456 bytes held by the first context" in text
    ok = ok and fifo_note((False, 1 << 20)).startswith("fifo WARNING") and fifo_note(None).startswith("fifo: no")
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
        f.write("no census here\n")
        empty = f.name
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            ok = ok and main(["mma-census.py", empty]) == 2
    finally:
        os.unlink(empty)
    print("mma-census self-test:", "ok" if ok else "FAILED")
    if not ok:
        print(text)
    return 0 if ok else 1


def main(argv):
    args = argv[1:]
    if args == ["--self-test"]:
        return self_test()
    label, top, path = "", 12, None
    while args:
        a = args.pop(0)
        if a == "--label":
            label = args.pop(0)
        elif a == "--top":
            top = int(args.pop(0))
        elif path is None:
            path = a
        else:
            print(f"mma-census: unexpected argument {a!r}", file=sys.stderr)
            return 64
    if path is None:
        print("usage: mma-census.py LOG [--label NAME] [--top N] | --self-test", file=sys.stderr)
        return 64
    calls = defaultdict(lambda: {"launches": 0, "hit": 0, "blocks": 0, "replays": 0, "tiles": set()})
    last, last_hit, strays, n_calls, n_replays = None, False, 0, 0, 0
    first_fifo = None
    with open(path, errors="replace") as f:
        for raw in f:
            fm = FIFO.search(raw)
            if fm:
                if first_fifo is None:
                    first_fifo = (fm.group(1).lower() == "true", int(fm.group(3)) if fm.group(3) else None)
                continue
            m = LINE.search(raw)
            if not m:
                continue
            kind, rest = m.groups()
            try:
                v = fields(rest)
            except ValueError:
                continue
            if kind == "call":
                key = (v["rows"], v["units"], v["n"], v["grid"], v["scaled"])
                site = calls[key]
                site["launches"] += 1
                site["blocks"] += v["grid"]
                last, last_hit = key, False
                n_calls += 1
            else:
                key = (v["rows"], v["units"], v["n"], v["grid"], None)
                n_replays += 1
                if last is None or last[:4] != key[:4]:
                    strays += 1
                    continue
                site = calls[last]
                site["replays"] += 1
                site["tiles"].add((v["row0"], v["col0"]))
                if not last_hit:
                    site["hit"] += 1
                    last_hit = True
    if n_calls == 0:
        print(f"mma-census: {path}: no MMACENSUS call line (not a census build, or no MMA launch ran)", file=sys.stderr)
        return 2
    total_blocks = sum(s["blocks"] for s in calls.values())
    hit_calls = sum(s["hit"] for s in calls.values())
    print(f"census {label or path}")
    print(
        f"total: launches={n_calls} replayed_launches={hit_calls} ({100.0 * hit_calls / n_calls:.2f}%) "
        f"replay_blocks={n_replays - strays} of {total_blocks} ({100.0 * (n_replays - strays) / total_blocks:.3f}%) "
        f"sites={len(calls)} strays={strays}"
    )
    print(fifo_note(first_fifo))
    print(f"{'rows':>7} {'units':>7} {'n':>6} {'grid':>5} {'scl':>3} | {'launches':>8} {'replayed':>8} {'rep.blocks':>10} {'blocks':>9} {'share%':>7}")
    ranked = sorted(calls.items(), key=lambda kv: (-kv[1]["replays"], -kv[1]["launches"]))
    for (rows, units, n, grid, scaled), s in ranked[:top]:
        share = 100.0 * s["replays"] / s["blocks"] if s["blocks"] else 0.0
        print(f"{rows:>7} {units:>7} {n:>6} {grid:>5} {scaled:>3} | {s['launches']:>8} {s['hit']:>8} {s['replays']:>10} {s['blocks']:>9} {share:>7.2f}")
    if len(ranked) > top:
        print(f"... {len(ranked) - top} more sites, none ahead of the rows above in replays")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
