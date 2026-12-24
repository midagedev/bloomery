#!/usr/bin/env python3
"""Which kernels one request ran, prompt and decode apart, and which of them have a faster sibling we already have.

  kernel-census.py <run>.sqlite --timings <file>            the split from the server's own times (see below)
  kernel-census.py <run>.sqlite --prompt-ms P --decode-ms D
  kernel-census.py <run>.sqlite                             no split: the whole trace as one phase, and it says so
  kernel-census.py --self-test

The input is an `nsys export --type sqlite` of one run, as tools/ref/nsys-serve.sh leaves it (`--cuda-graph-trace=node`,
one /completion). `--timings` reads that runner's `[timings] {...}` line (or any text holding `prompt_ms` and
`predicted_ms`). The split: the decode window ends with the last graph replay (the last kernel when the trace holds no
graph kernel) and is `predicted_ms` long; the prompt window is the `prompt_ms` before it. Both windows are the
tracer's clock and the server's own times of the same run, so a load or a warm-up before the request is outside both.
The first graph kernel's place against the split is printed: a seat that replays graphs in its prompt shows it early.

Per phase: the card's busy time (the union of the kernels) against the phase's wall — under a low share the wall is not
the card's and a kernel change is worth little there — the copies, then a row a kernel: launches, total ms, share of
the phase's kernel time, median gridX x gridY and blockX. A GEMM's gridX is its tiles a launch.

Each phase then lists its idle spans of the card over --gap-ms (0.2), no kernel, copy or memset running, summed by the
pair (what ended before, what started after) and ordered by total time: what the host thread called in them (CUDA API
time, summed per call) and the time it called nothing ("silent": host work, or a wait that is no CUDA call). A first
request pays captures and first touches; trace a second one (nsys-serve.sh REQUESTS=2) before quoting a span.

Rows are flagged from SLOWER (a kernel with a faster sibling in this tree, with the reason and the sibling) and from
the launch-size rule: a tensor-core tile GEMM whose median launch holds under FEW_TILES tiles. A flag is a question to
read the site with, not a verdict: a site whose weight type admits no faster form is flagged too.

Kernel durations under the tracer are close to an untraced run's; gaps and host calls are not.
"""
import argparse
import ast
import bisect
import os
import re
import sqlite3
import statistics
import sys
import tempfile

# Entry name -> (what makes it the slower path, what should have run). Names are the CUDA entries' (nsys's shortName,
# a mangled suffix cut off).
SLOWER = {
    "mxfp8_mma_gemm": ("MXFP8 weight widened to BF16 against BF16 rows: half the FP8 rate",
                       "mxfp8_w8a8_gemm (needs the rows' MXFP8 form, `q32: Some`)"),
    "fp8_b128_mma_gemm": ("FP8_B128 weight widened to BF16: half the FP8 rate",
                          "mxfp8_w8a8_gemm, only where every row holds one scale and the rows' MXFP8 form is there"),
    "mxfp6_mma_gemm": ("MXFP6 weight widened to BF16 against BF16 rows: half the FP8 rate",
                       "mxfp6_w8a8_gemm, or mxfp6_unpack and mxfp8_w8a8_gemm (needs the rows' MXFP8 form)"),
    "mxfp6_tile_gemm": ("MXFP6 weight on the SIMT F32 tile: no tensor cores", "mxfp6_w8a8_gemm / mxfp6_mma_gemm"),
    "mxfp8_tile_gemm": ("MXFP8 weight on the SIMT F32 tile: no tensor cores", "mxfp8_w8a8_gemm / mxfp8_mma_gemm"),
    "fp8_b128_tile_gemm": ("FP8_B128 weight on the SIMT F32 tile: no tensor cores", "fp8_b128_mma_gemm"),
    "bf16_tile_gemm": ("BF16 weight on the SIMT F32 tile: no tensor cores", "bf16_mma_gemm (compute capability 12)"),
    "gemm_nvfp4p": ("NVFP4 route GEMM over q8 blocks, the column loop",
                    "gemm_nvfp4_mma (needs the rows' native FP4 columns in the act the plan allocates)"),
    "gemm_nvfp4p_bf16": ("NVFP4 route GEMM over q8 blocks, the column loop",
                         "gemm_nvfp4_mma_bf16 (needs the rows' native FP4 columns)"),
    "gemm_mxfp8p": ("MXFP8 route GEMM in exact integers, three dp4a a word (bit contract with the `_sel` entries)",
                    "the native FP8 tensor cores (changes bits)"),
}

GAP_MS = 0.2

# Tensor-core tile GEMMs, whose gridX is the launch's tile count.
TILE_GEMMS = ("bf16_mma_gemm", "bf16_mma_norm_gate", "mxfp8_w8a8_gemm", "mxfp8_w8a8_gemm_bf16",
              "mxfp8_w8a8_norm_gate", "mxfp8_mma_gemm", "fp8_b128_mma_gemm", "gemm_nvfp4_mma", "gemm_nvfp4_mma_bf16")
# RTX 5090, one 128 x 128 tile an SM, 170 SMs: ~3.3 TFLOPS a tile, flat from ~100-140 tiles (measured 2026-12-22).
FEW_TILES = 100
GEM = re.compile(r"gemm|gemv|mma|tile|swiglu")


def entry_name(short):
    """The entry name of an nsys shortName: the text before any parameter list."""
    return short.split("(")[0].strip()


def union_ns(intervals):
    """Nanoseconds covered by the union of `intervals`."""
    total, start, end = 0, None, None
    for s, e in sorted(intervals):
        if end is None or s > end:
            if end is not None:
                total += end - start
            start, end = s, e
        else:
            end = max(end, e)
    if end is not None:
        total += end - start
    return total


def read_timings(path):
    """(prompt_ms, predicted_ms) of the last request in a text holding them, as nsys-serve.sh prints its `[timings]` lines."""
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    for line in reversed(text.splitlines()):
        if "[timings]" in line:
            d = ast.literal_eval(line.split("[timings]", 1)[1].strip())
            return float(d["prompt_ms"]), float(d["predicted_ms"])
    p = re.search(r"prompt_ms[\"']?\s*[:=]\s*([0-9.]+)", text)
    q = re.search(r"predicted_ms[\"']?\s*[:=]\s*([0-9.]+)", text)
    if not (p and q):
        raise SystemExit(f"kernel-census.py: no prompt_ms and predicted_ms in {path}")
    return float(p.group(1)), float(q.group(1))


def load(path):
    """The kernels (start, end, name, gridX, gridY, blockX, graph) and the copies (start, end, bytes, kind)."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        raise SystemExit(f"kernel-census.py: {path} has no kernel table (a trace with no CUDA kernel)")
    cols = [r[1] for r in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
    graph = "graphNodeId" if "graphNodeId" in cols else "NULL"
    q = f"SELECT start, end, shortName, gridX, gridY, blockX, {graph} FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
    kernels = [(s, e, entry_name(names.get(n, str(n))), gx, gy, bx, g is not None)
               for s, e, n, gx, gy, bx, g in db.execute(q)]
    copies = []
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        copies = list(db.execute("SELECT start, end, bytes, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY"))
    if not kernels:
        raise SystemExit(f"kernel-census.py: {path} holds no kernel")
    return kernels, copies


def phases(kernels, times):
    """[(phase name, t0, t1)] in ns, and the lines that say how the cut was made."""
    if times is None:
        t0, t1 = kernels[0][0], max(k[1] for k in kernels)
        return [("whole trace", t0, t1)], ["no split: no prompt_ms and predicted_ms given"]
    prompt_ms, decode_ms = times
    graph = [k for k in kernels if k[6]]
    end = max(k[1] for k in (graph or kernels))
    d0 = end - int(decode_ms * 1e6)
    p0 = d0 - int(prompt_ms * 1e6)
    notes = [f"split: decode = the {decode_ms:.1f} ms before the last "
             f"{'graph replay' if graph else 'kernel (no graph kernel in the trace)'}, "
             f"prompt = the {prompt_ms:.1f} ms before that"]
    inside = [k for k in graph if p0 <= k[0]]
    if inside:
        notes.append(f"first graph kernel of the request {((inside[0][0] - d0) / 1e6):+.1f} ms from the decode's start")
    return [("prompt", p0, d0), ("decode", d0, end + 1)], notes


def census(kernels, copies, t0, t1):
    """The phase's totals and its rows, largest first. A kernel belongs to the phase its start lies in."""
    mine = [k for k in kernels if t0 <= k[0] < t1]
    rows = {}
    for s, e, name, gx, gy, bx, _ in mine:
        r = rows.setdefault(name, {"n": 0, "ns": 0, "gx": [], "gy": [], "bx": []})
        r["n"] += 1
        r["ns"] += e - s
        r["gx"].append(gx)
        r["gy"].append(gy)
        r["bx"].append(bx)
    total = sum(r["ns"] for r in rows.values())
    out = []
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]["ns"]):
        gx = statistics.median(r["gx"])
        flags = []
        if name in SLOWER:
            why, should = SLOWER[name]
            flags.append(f"SLOWER: {why}; should run {should}")
        if name in TILE_GEMMS and gx < FEW_TILES:
            flags.append(f"FEW TILES: median {gx:g} a launch, under {FEW_TILES}")
        out.append({"name": name, "n": r["n"], "ns": r["ns"], "share": r["ns"] / total if total else 0.0,
                    "gx": gx, "gy": statistics.median(r["gy"]), "bx": statistics.median(r["bx"]), "flags": flags})
    cp = [c for c in copies if t0 <= c[0] < t1]
    return {"kernels": len(mine), "sum_ns": total, "busy_ns": union_ns([(k[0], k[1]) for k in mine]),
            "wall_ns": t1 - t0, "copy_bytes": sum(c[2] for c in cp),
            "copy_busy_ns": union_ns([(c[0], c[1]) for c in cp]), "rows": out}


def load_host(path):
    """The memsets (start, end) and the CUDA API calls (start, end, name), each sorted by start; empty where the trace has no table."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    memsets, api = [], []
    if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
        memsets = list(db.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMSET ORDER BY start"))
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
        api = [(s, e, re.sub(r"(_v\d+)?(_ptsz)?$", "", names.get(n, str(n))))
               for s, e, n in db.execute("SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start")]
    return memsets, api


def idle_spans(activities, t0, t1):
    """[(start, end, before, after)] of [t0, t1) no activity (start, end, label) covers."""
    spans, cur, before = [], t0, "(phase start)"
    for s, e, label in sorted(activities):
        if e <= t0 or s >= t1:
            continue
        if s > cur:
            spans.append((cur, s, before, label))
        if e > cur:
            cur, before = e, label
    if t1 > cur:
        spans.append((cur, t1, before, "(phase end)"))
    return spans


def gaps(kernels, copies, host, t0, t1, gap_ns):
    """The phase's idle time and its spans over `gap_ns`, summed by (before, after), largest first."""
    memsets, api = host
    activities = [(k[0], k[1], k[2]) for k in kernels] + [(c[0], c[1], "copy") for c in copies]
    activities += [(s, e, "memset") for s, e in memsets]
    spans = idle_spans(activities, t0, t1)
    long = [g for g in spans if g[1] - g[0] > gap_ns]
    starts = [a[0] for a in api]
    reach = max((a[1] - a[0] for a in api), default=0)
    pairs = {}
    for a, b, before, after in long:
        lo, hi = bisect.bisect_left(starts, a - reach), bisect.bisect_left(starts, b)
        calls = [(max(s, a), min(e, b), n) for s, e, n in api[lo:hi] if e > a]
        r = pairs.setdefault((before, after), {"n": 0, "ns": 0, "silent": 0, "api": {}})
        r["n"] += 1
        r["ns"] += b - a
        r["silent"] += (b - a) - union_ns([(s, e) for s, e, _ in calls])
        for s, e, n in calls:
            r["api"][n] = r["api"].get(n, 0) + e - s
    rows = [{"pair": k, **v} for k, v in sorted(pairs.items(), key=lambda kv: -kv[1]["ns"])]
    return {"idle_ns": sum(b - a for a, b, _, _ in spans), "long_ns": sum(g[1] - g[0] for g in long), "long": len(long), "rows": rows}


def gap_lines(g, gap_ms, top=10):
    """The report lines of one phase's `gaps`."""
    out = [f"  idle {g['idle_ns'] / 1e6:.1f} ms; {g['long']} spans over {gap_ms:g} ms hold {g['long_ns'] / 1e6:.1f} ms"]
    if not g["rows"]:
        return out
    out.append(f"  {'spans':>5s} {'ms':>8s} {'silent':>8s}  before -> after | CUDA calls in them (ms)")
    for r in g["rows"][:top]:
        calls = ", ".join(f"{n} {t / 1e6:.2f}" for n, t in sorted(r["api"].items(), key=lambda kv: -kv[1])[:3])
        out.append(f"  {r['n']:5d} {r['ns'] / 1e6:8.2f} {r['silent'] / 1e6:8.2f}  {r['pair'][0][:30]} -> {r['pair'][1][:30]} | {calls}")
    rest = sum(r["ns"] for r in g["rows"][top:])
    if rest:
        out.append(f"  ... {len(g['rows']) - top} more pairs, {rest / 1e6:.2f} ms")
    return out


def grid(r):
    """The row's median grid as one word."""
    return f"{r['gx']:g}x{r['gy']:g}"


def report(path, times, top, gap_ms=GAP_MS):
    kernels, copies = load(path)
    host = load_host(path)
    cuts, notes = phases(kernels, times)
    lines = [f"# {path}: {len(kernels)} kernels"] + [f"# {n}" for n in notes]
    for phase, t0, t1 in cuts:
        c = census(kernels, copies, t0, t1)
        wall = c["wall_ns"] / 1e6
        busy = c["busy_ns"] / 1e6
        lines.append("")
        lines.append(f"== {phase}: wall {wall:.1f} ms, card busy {busy:.1f} ms ({100 * busy / wall if wall else 0:.0f}%), "
                     f"kernel sum {c['sum_ns'] / 1e6:.1f} ms, {c['kernels']} launches, copies "
                     f"{c['copy_bytes'] / 1e9:.2f} GB in {c['copy_busy_ns'] / 1e6:.1f} ms")
        lines.append(f"  {'kernel':44s} {'launches':>8s} {'ms':>9s} {'share':>6s} {'grid':>9s} {'blk':>4s}")
        flagged, shown = [], 0
        for r in c["rows"]:
            if shown < top or r["flags"]:
                lines.append(f"  {r['name'][:44]:44s} {r['n']:8d} {r['ns'] / 1e6:9.2f} {100 * r['share']:5.1f}% "
                             f"{grid(r):>9s} {r['bx']:4g}{'  *' if r['flags'] else ''}")
                shown += 1
            if r["flags"]:
                flagged.append(r)
        rest = len(c["rows"]) - shown
        if rest > 0:
            lines.append(f"  ... {rest} more kernels under {100 * c['rows'][shown - 1]['share']:.1f}%")
        for r in flagged:
            for f in r["flags"]:
                lines.append(f"  * {r['name']}: {r['ns'] / 1e6:.2f} ms ({100 * r['share']:.1f}%): {f}")
        if not flagged:
            lines.append("  no flagged kernel")
        lines += gap_lines(gaps(kernels, copies, host, t0, t1, int(gap_ms * 1e6)), gap_ms)
    return "\n".join(lines)


def self_test():
    """A made-up trace of one request: a prompt kernel on the slower list, a decode kernel on none."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.sqlite")
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, shortName INT, gridX INT, gridY INT, "
                   "blockX INT, graphNodeId INT)")
        db.executemany("INSERT INTO StringIds VALUES (?, ?)",
                       [(1, "mxfp8_mma_gemm"), (2, "bf16_gemv"), (3, "load_only")])
        ms = 1_000_000
        rows = [(0, 1 * ms, 3, 1, 1, 64, None),                       # the load's, before the request
                (100 * ms, 102 * ms, 1, 12, 1, 128, None),            # prompt: two slow GEMM launches, 12 tiles
                (103 * ms, 105 * ms, 1, 12, 1, 128, None),
                (110 * ms, 111 * ms, 2, 5, 1, 64, 7)]                 # decode: one graph replay
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INT, end INT, nameId INT)")
        db.execute("INSERT INTO StringIds VALUES (4, 'cuStreamSynchronize_v2')")
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, 4)", (102 * ms, 102 * ms + 600_000))
        db.commit()
        db.close()
        t = os.path.join(d, "timings.txt")
        with open(t, "w", encoding="utf-8") as f:
            f.write("[timings] {'prompt_n': 4, 'prompt_ms': 99.0, 'predicted_n': 1, 'predicted_ms': 9.0}\n")
            f.write("[timings] {'prompt_n': 4, 'prompt_ms': 10.0, 'predicted_n': 1, 'predicted_ms': 1.5}\n")
        times = read_timings(t)
        kernels, copies = load(path)
        cuts, _ = phases(kernels, times)
        got = {name: census(kernels, copies, t0, t1) for name, t0, t1 in cuts}
        idle = gaps(kernels, copies, load_host(path), *cuts[0][1:], int(0.2 * ms))
        pair = {r["pair"]: r for r in idle["rows"]}
        prompt, decode = got["prompt"]["rows"], got["decode"]["rows"]
        checks = [
            ("the prompt holds the GEMM alone", [r["name"] for r in prompt] == ["mxfp8_mma_gemm"]),
            ("its launches and time", prompt[0]["n"] == 2 and prompt[0]["ns"] == 4 * ms),
            ("it is flagged slower and few tiles", len(prompt[0]["flags"]) == 2),
            ("the decode holds the gemv alone", [r["name"] for r in decode] == ["bf16_gemv"]),
            ("the gemv is not flagged", decode[0]["flags"] == []),
            ("the load's kernel is in no phase", all(r["name"] != "load_only" for r in prompt + decode)),
            ("the card's busy time", got["prompt"]["busy_ns"] == 4 * ms),
            ("the report names the flag", "* mxfp8_mma_gemm" in report(path, times, 10)),
            ("the last request's timings are read", times == (10.0, 1.5)),
            ("the prompt's idle time", idle["idle_ns"] == int(6.0 * ms) and idle["long"] == 3),
            ("the span between the GEMMs", pair[("mxfp8_mma_gemm", "mxfp8_mma_gemm")]["ns"] == ms),
            ("its host call and its silence", pair[("mxfp8_mma_gemm", "mxfp8_mma_gemm")]["api"] == {"cuStreamSynchronize": 600_000}
             and pair[("mxfp8_mma_gemm", "mxfp8_mma_gemm")]["silent"] == 400_000),
            ("the last span runs to the phase's end", ("mxfp8_mma_gemm", "(phase end)") in pair),
            ("the report lists the gaps", "-> (phase end)" in report(path, times, 10)),
        ]
        bad = [name for name, ok in checks if not ok]
        for name, ok in checks:
            print(f"kernel-census self-test: {'ok ' if ok else 'BAD'} {name}")
        return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sqlite", nargs="?", help="an `nsys export --type sqlite` file")
    ap.add_argument("--timings", help="a text holding the request's prompt_ms and predicted_ms")
    ap.add_argument("--prompt-ms", type=float)
    ap.add_argument("--decode-ms", type=float)
    ap.add_argument("--top", type=int, default=14, help="rows a phase besides the flagged ones (default 14)")
    ap.add_argument("--gap-ms", type=float, default=GAP_MS, help="idle spans over this are listed (default 0.2)")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        sys.exit(self_test())
    if not a.sqlite:
        ap.error("an sqlite export, or --self-test")
    if (a.prompt_ms is None) != (a.decode_ms is None):
        ap.error("--prompt-ms and --decode-ms go together")
    if a.timings and a.prompt_ms is not None:
        ap.error("--timings or --prompt-ms and --decode-ms, not both")
    times = read_timings(a.timings) if a.timings else None
    if a.prompt_ms is not None:
        times = (a.prompt_ms, a.decode_ms)
    print(report(a.sqlite, times, a.top, a.gap_ms))


if __name__ == "__main__":
    main()
