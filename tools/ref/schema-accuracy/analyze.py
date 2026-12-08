#!/usr/bin/env python3
"""Analysis of driver arms: accuracy with a Wilson interval, the over-answered class, per-class recall, confusion pairs,
and a paired McNemar test between two arms on the items both answered.

usage: analyze.py WORK ARM [ARM ...] [--watch CLASS] [--pair FIRST SECOND ...] [--per-class]
  ARM is an arm name (WORK/res/<ARM>.jsonl) or a path to a .jsonl file of driver records.
  --pair FIRST SECOND   b = FIRST right and SECOND wrong, c = the reverse; exact two-sided McNemar p [derived]; the
                        count of items with the same answer. Repeatable. A pair with b + c < 20 is inside the noise at 200 items.
  --watch CLASS         add a column for one class: its answers / true items, and how many of those answers are wrong.
  --per-class           also print per-class correct / items.
The over-answered class is the class whose answer count exceeds its true count by the most: an arm pulled toward one
label shows it here (a free answer sits near its true counts, a few over on the class that absorbs the confusable ones).
Prints markdown. Every count is read from the records; Wilson and McNemar are [derived]. Python 3.8+, standard library only."""
import argparse
import collections
import json
import math
import os
import statistics
import sys


def load(work, arm):
    path = arm if arm.endswith(".jsonl") else "%s/res/%s.jsonl" % (work, arm)
    out = {}
    if not os.path.exists(path):
        sys.exit("analyze: no records for %r (looked for %s)" % (arm, path))
    for line in open(path):
        try:
            r = json.loads(line)
            out[r["id"]] = r
        except Exception:
            pass
    return os.path.basename(path)[: -len(".jsonl")], out


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def right(r):
    return r.get("http") == 200 and r.get("pred") == r.get("label")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--pair", nargs=2, action="append", default=[], metavar=("FIRST", "SECOND"))
    ap.add_argument("--per-class", action="store_true")
    ap.add_argument("--watch", default="")
    a = ap.parse_args()

    classes = list(json.load(open(a.work + "/data/classes.json")))
    if a.watch and a.watch not in classes:
        sys.exit("analyze: --watch %r is not a class (%s)" % (a.watch, ", ".join(classes)))
    arms = collections.OrderedDict(load(a.work, x) for x in a.arms)
    for p in a.pair:
        for x in p:
            if x not in arms:
                arms[x] = load(a.work, x)[1]

    wc = " `%s` answers / true items | of them wrong |" % a.watch if a.watch else ""
    print("| arm | items | not HTTP 200 | correct | accuracy | 95 %% Wilson | answers not a class | over-answered class (answers / true items) | of them wrong |%s finish | prompt_n median | wall mean s |" % wc)
    print("|---|---|---|---|---|---|---|---|---|" + ("---|---|" if a.watch else "") + "---|---|---|")
    for name, X in arms.items():
        n = len(X)
        ok = [r for r in X.values() if r.get("http") == 200]
        k = sum(1 for r in X.values() if right(r))
        lo, hi = wilson(k, n)
        notc = sum(1 for r in ok if r.get("pred") not in classes)
        true = collections.Counter(r["label"] for r in X.values())
        ans = collections.Counter(r.get("pred") for r in ok)
        over = max(classes, key=lambda c: ans[c] - true[c])
        wrong = sum(1 for r in ok if r.get("pred") == over and r["label"] != over)
        fin = dict(collections.Counter(r.get("finish") for r in ok))
        pn = [r["timings"]["prompt_n"] for r in ok if r.get("timings") and "prompt_n" in r["timings"]]
        wl = statistics.mean(r["wall"] for r in ok) if ok else float("nan")
        wcell = ""
        if a.watch:
            ww = sum(1 for r in ok if r.get("pred") == a.watch and r["label"] != a.watch)
            wcell = " %d / %d | %d |" % (ans[a.watch], true[a.watch], ww)
        print("| %s | %d | %d | %d | **%.1f %%** | %.1f-%.1f %% | %d | %s %d / %d | %d |%s %s | %s | %.3f |" % (
            name, n, n - len(ok), k, 100.0 * k / max(n, 1), 100 * lo, 100 * hi, notc, over, ans[over], true[over], wrong,
            wcell, fin, "%.0f" % statistics.median(pn) if pn else "-", wl))

    if a.per_class:
        print("\n| class | " + " | ".join(arms) + " |")
        print("|---|" + "---|" * len(arms))
        for c in classes:
            cells = []
            for X in arms.values():
                of = [r for r in X.values() if r["label"] == c]
                cells.append("%d/%d" % (sum(1 for r in of if right(r)), len(of)))
            print("| %s | %s |" % (c, " | ".join(cells)))

    print("\nConfusion pairs (true -> answered) above 3 items, then the count of the rest:")
    for name, X in arms.items():
        conf = collections.Counter((r["label"], r.get("pred")) for r in X.values() if r.get("http") == 200 and r.get("pred") != r["label"])
        top = [(kv, v) for kv, v in conf.most_common() if v > 3]
        rest = [v for kv, v in conf.items() if v <= 3]
        print("- %s (%d errors): %s%s" % (name, sum(conf.values()), "; ".join("%s -> %s %d" % (kv[0], kv[1], v) for kv, v in top) or "no pair above 3",
                                         "; pairs of <= 3 items: %d errors in %d pairs" % (sum(rest), len(rest)) if rest else ""))

    if a.pair:
        print("\n| first -> second | items | first correct | second correct | delta (points) | b | c | p (exact McNemar) | same answer on |")
        print("|---|---|---|---|---|---|---|---|---|")
        for f, s in a.pair:
            F, S = arms[f], arms[s]
            com = [i for i in F if i in S]
            b = sum(1 for i in com if right(F[i]) and not right(S[i]))
            c = sum(1 for i in com if not right(F[i]) and right(S[i]))
            same = sum(1 for i in com if F[i].get("pred") == S[i].get("pred"))
            kf, ks = sum(1 for i in com if right(F[i])), sum(1 for i in com if right(S[i]))
            print("| %s -> %s | %d | %d | %d | %+.1f | %d | %d | %.4f | %d |" % (
                f, s, len(com), kf, ks, 100.0 * (ks - kf) / max(len(com), 1), b, c, mcnemar_p(b, c), same))


if __name__ == "__main__":
    main()
