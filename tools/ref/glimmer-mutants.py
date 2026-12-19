"""Show that a frozen Glimmer oracle set (tools/ref/glimmer-nvfp4-oracle.py) sees a wrong graph in its taps.

    glimmer-mutants.py MUTANT --model DIR --frozen SET --out DIR [--expect TAP,...] [--min-rel 1e-3]

MUTANT is one wrong graph, made by one substitution in the oracle's source (each asserted to match exactly once, so a changed
oracle is refused, not silently run unmutated):
  rope_full   rope on the full NoPE layers too, with the sliding layers' theta 500000 (the 13 full layers run none)
  post_eps    the two post norms read rms_norm_eps (1e-5) where the graph has post_norm_eps (1e-8)
  no_window   the sliding layers attend to every earlier position (no 2048 window)
  none        the oracle unchanged: the control, whose difference to the frozen set is the comparison's own floor, and which
              must move nothing: the exit is 1 when a tap of it differs by CONTROL_MAX_REL of its row or more (then the frozen
              set is no base for a mutant: a mutant is seen only above that floor)

The oracle runs on the frozen set's own sequence, arm, layer count, taps, tap rows and, for a cut's set, `# fixture` line (read
back from its MANIFEST.tsv), and every
tap both sets hold is compared row by row: ||mutant - frozen|| / ||frozen|| of a row, over the row's whole width. `--expect` names
the taps that must differ by at least --min-rel in some row: the exit is 1 when one does not (the mutant is invisible in the
set), 0 when every one does. The mutant's sets go under --out, never under BLOOMERY_DATA, and are marked twice against standing in
for a frozen one: the oracle writes `# mutant NAME` (the families' check refuses a set that has it) and its `# build` is the md5
of the mutated source, not the harness's (the family's pin refuses it), the two lines written by the mutated oracle itself, so a
run that dies leaves no set that passes as the frozen oracle's.
"""

import argparse
import hashlib
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ORACLE = os.path.join(HERE, "glimmer-nvfp4-oracle.py")

# name -> list of (old, new) substitutions in the oracle source, each old text found exactly once.
MUTANTS = {
    "rope_full": [("        if sliding:\n            cos, sin = rope_tables(s.t, cfg.head_dim, cfg.theta[i])",
                   "        if True:\n            cos, sin = rope_tables(s.t, cfg.head_dim, 500000.0)")],
    "post_eps": [("pa = rms(os_, cfg.post_eps, n_pa)", "pa = rms(os_, cfg.eps, n_pa)"),
                 ("pf = rms(ds, cfg.post_eps, n_po)", "pf = rms(ds, cfg.eps, n_po)")],
    "no_window": [("cfg.window if sliding else None", "None")],
    "none": [],
}


# The oracle's own text the tool also replaces, each found exactly once: the build line's source (the md5 of the file the oracle
# runs from, which here is the unmutated harness) and the manifest line that states it.
BUILD_READ = '    with open(os.path.abspath(__file__), "rb") as f:\n        build = hashlib.md5(f.read()).hexdigest()\n'
BUILD_LINE = r'            f.write("# build\t%s\n" % build)' + "\n"
MUTANT_LINE = r'            f.write("# mutant\t%s\n")' + "\n"

# The largest row difference the control may show. The control reruns the graph the frozen set was written by, one sequence where
# the dump ran a, b, c and e together, and not every row reproduces: on the real folder the rerun differs from its set by 4.6e-6 of a
# row at most on e_w4a16, 2.8e-6 on c_w4a16 and 2.3e-7 on a_w4a16 [measured, 32 threads, 125 taps each]. The line is 1e-4: 20 times
# the largest of them, a tenth of --min-rel (the least a mutant must move a tap by) and 1/49 of the post_eps mutant's 4.9e-3, the
# smallest effect a mutant here is held to. A w4a4 set can fail it, and then it is no base for a mutant: c_w4a4 [measured] is bit
# for bit the set's at its first 36 positions in all 52 layers and differs at the last two from layer 0 on (1.7e-4 of l_out-0 at
# position 37), by up to 3.0e-1 of a tap and 4.8e-2 of result_output; c_w4a16 stays at 2.8e-6, so the growth is the arm's
# activation quantization [derived]. a_w4a4 differs by 2.4e-7.
CONTROL_MAX_REL = 1e-4


def replace_once(src, old, new, what):
    if src.count(old) != 1:
        raise SystemExit("%s: %r matches %d times in the oracle, want 1: the oracle changed, rewrite the tool"
                         % (what, old, src.count(old)))
    return src.replace(old, new)


def load_oracle(mutant):
    """The oracle's module with the mutant's substitutions applied to its source, its sets stating `# mutant NAME` and, as their
    `# build`, the md5 of that source.

    The oracle hashes the file it runs from, which is the real one, so the tool gives the mutated text its own hash: the md5 of
    the source after the mutant's substitutions and the `# mutant` line, taken before the one assignment that holds it is
    written in. It differs from the harness's for every mutant, `none` too (the line alone moves it)."""
    src = open(ORACLE).read()
    for old, new in MUTANTS[mutant]:
        src = replace_once(src, old, new, "mutant %s" % mutant)
    src = replace_once(src, BUILD_LINE, BUILD_LINE + MUTANT_LINE % mutant, "mutant line")
    build = hashlib.md5(src.encode()).hexdigest()
    if build == hashlib.md5(open(ORACLE, "rb").read()).hexdigest():
        raise SystemExit("mutant %s: its source hashes as the harness's: a set of it would carry the frozen sets' build" % mutant)
    src = replace_once(src, BUILD_READ, '    build = "%s"\n' % build, "build line")
    spec = importlib.util.spec_from_file_location("glimmer_oracle", ORACLE)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(src, ORACLE, "exec"), mod.__dict__)
    return mod


def frozen_args(manifest, frozen):
    """The oracle arguments that rewrite the frozen set: its sequence, arm, layers and taps, from its header."""
    m = manifest.read(frozen)
    h = m.header
    for key in ("tokens", "prompt", "arm", "layers", "taps", "tap_layers", "tap_from"):
        if key not in h:
            raise SystemExit("%s: no `# %s` line: not a set of this oracle's current form" % (frozen, key))
    layers = h["layers"].split()
    return m, {
        "tokens": h["tokens"], "prompt": int(h["prompt"]), "arm": h["arm"], "layers": int(layers[0]),
        "taps": "" if h["taps"] == "-" else h["taps"], "tap_layers": h["tap_layers"], "tap_from": int(h["tap_from"]),
    }


def tap_names(m):
    return [r["name"] for r in m.rows("tensor")]


def read_tap(directory, name):
    return np.fromfile(os.path.join(directory, name + ".0.f32"), dtype="<f4")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mutant", choices=sorted(MUTANTS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--frozen", required=True, help="a set directory the oracle wrote (its sets' md5 must be this oracle's)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", default="", help="comma list of taps that must differ by --min-rel in some row")
    ap.add_argument("--min-rel", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()

    data = os.path.realpath(os.environ.get("BLOOMERY_DATA") or "/root/bloomery-data")
    out = os.path.realpath(a.out)
    if out == data or out.startswith(data + os.sep):
        raise SystemExit("--out %s is under BLOOMERY_DATA: a mutant's sets never stand beside the frozen ones" % out)

    oracle = load_oracle(a.mutant)
    m, g = frozen_args(oracle.manifest, a.frozen)
    writer = hashlib.md5(open(ORACLE, "rb").read()).hexdigest()
    if m.header.get("build") != writer:
        raise SystemExit("%s: written by oracle %s, this tree's is %s: the comparison is only against a set of this oracle"
                         % (a.frozen, m.header.get("build"), writer))
    os.makedirs(out, exist_ok=True)
    ids = os.path.join(out, "ids.txt")
    open(ids, "w").write(g["tokens"].replace(",", "\n") + "\n")
    name = os.path.basename(a.frozen.rstrip("/"))[len("hf_glimmer_nvfp4_"):].rsplit("_", 1)[0]
    argv = ["glimmer-nvfp4-oracle.py", "--model", a.model, "--out", out, "--seq", "%s=%s@%d" % (name, ids, g["prompt"]),
            "--arms", g["arm"], "--layers", str(g["layers"]), "--taps", g["taps"], "--tap-layers", g["tap_layers"],
            "--tap-rows", "from:%d" % g["tap_from"], "--threads", str(a.threads)]
    if "fixture" in m.header:
        argv += ["--fixture-line", "# fixture\t" + m.header["fixture"]]
    sys.argv = argv
    oracle.main()

    mutated = os.path.join(out, os.path.basename(a.frozen.rstrip("/")))
    mm = oracle.manifest.read(mutated)
    worst = {}
    for tap in tap_names(m):
        if tap not in tap_names(mm):
            raise SystemExit("%s: the mutant's set has no tap %s" % (mutated, tap))
        x, y = read_tap(mutated, tap), read_tap(a.frozen, tap)
        if x.shape != y.shape:
            raise SystemExit("tap %s: %d values against %d" % (tap, x.size, y.size))
        width = int(m.rows("tensor")[tap_names(m).index(tap)]["ne0"])
        x, y = x.reshape(-1, width).astype(np.float64), y.reshape(-1, width).astype(np.float64)
        rel = np.linalg.norm(x - y, axis=-1) / np.maximum(np.linalg.norm(y, axis=-1), 1e-300)
        worst[tap] = (float(rel.max()), int(rel.argmax()))
    first = g["tap_from"]
    print("mutant %s against %s (positions from %d; row = position - %d)" % (a.mutant, a.frozen, first, first))
    for tap, (rel, row) in sorted(worst.items(), key=lambda kv: -kv[1][0])[:12]:
        print("  %-18s max row rel %.3e at position %d" % (tap, rel, row + first))
    print("  taps compared %d, taps above %.0e: %d, taps identical: %d" % (
        len(worst), a.min_rel, sum(r >= a.min_rel for r, _ in worst.values()), sum(r == 0.0 for r, _ in worst.values())))
    bad = 0
    if a.mutant == "none":
        rel, row = max(worst.values())
        moved = rel >= CONTROL_MAX_REL
        bad += moved
        print("%s control: max row rel %.3e at position %d over %d taps (line %.0e)" % (
            "MOVED    " if moved else "STILL    ", rel, row + first, len(worst), CONTROL_MAX_REL))
    for tap in [t for t in a.expect.split(",") if t]:
        if tap not in worst:
            raise SystemExit("--expect %s: the set has no such tap" % tap)
        rel, row = worst[tap]
        ok = rel >= a.min_rel
        bad += not ok
        print("%s %s %s: max row rel %.3e at position %d (min %.0e)" % (
            "VISIBLE  " if ok else "INVISIBLE", a.mutant, tap, rel, row + first, a.min_rel))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
