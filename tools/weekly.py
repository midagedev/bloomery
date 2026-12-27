#!/usr/bin/env python3
"""Run every `weekly-*` recipe of the justfile, one after another in the justfile's order (`just weekly`).

A red recipe stops nothing: each one's exit code and wall are printed as it ends and again in the closing
summary, and the exit is 1 when any recipe's exit was not 0. A recipe refused by name (a two-card command on a
machine with one card, a tier with no form of the gate, a machine somebody else holds) did not run its whole
gate, so it counts as red too, with its code beside it.

    tools/weekly.py              run them
    tools/weekly.py --self-test  the order, the report and the exit, on a stub `just`
"""

import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_weekly(just, justfile):
    def say(line):
        print(line, flush=True)  # the recipes write to the same stdout between these lines

    listed = subprocess.run([just, "--justfile", justfile, "--unsorted", "--summary"], capture_output=True, text=True)
    if listed.returncode != 0:
        sys.exit(f"weekly: just --summary failed (rc {listed.returncode}): {listed.stderr.strip()}")
    recipes = [r for r in listed.stdout.split() if r.startswith("weekly-")]
    if not recipes:
        sys.exit(f"weekly: {justfile} has no weekly-* recipe")

    start = time.monotonic()
    rows = []
    for i, recipe in enumerate(recipes, 1):
        say(f"==> {recipe} ({i} of {len(recipes)})")
        t0 = time.monotonic()
        rc = subprocess.run([just, "--justfile", justfile, recipe], stdin=subprocess.DEVNULL).returncode
        rows.append(f"{recipe} rc={rc} {time.monotonic() - t0:.0f}s")
        say(rows[-1])
    red = [row.split()[0] for row in rows if " rc=0 " not in row]
    say("weekly:")
    for row in rows:
        say(f"  {row}")
    say(f"DONE weekly total={len(rows)} red={len(red)} wall={time.monotonic() - start:.0f}s"
        + (f" red: {' '.join(red)}" if red else ""))
    return 1 if red else 0


STUB = """#!/usr/bin/env bash
# just --justfile F (--unsorted --summary | RECIPE), over a file of `name rc` lines
f=$2
if [ "$3" = --unsorted ] && [ "$4" = --summary ]; then
  cut -d' ' -f1 "$f" | tr '\\n' ' '
  exit 0
fi
echo "ran $3"
exit "$(awk -v r="$3" '$1 == r { print $2 }' "$f")"
"""


def self_test():
    fails = []
    with tempfile.TemporaryDirectory(prefix="weekly-self-test.") as d:
        just = os.path.join(d, "just")
        with open(just, "w", encoding="utf-8") as f:
            f.write(STUB)
        os.chmod(just, 0o755)

        def case(name, recipes, want_rc, want_ran, want_end):
            path = os.path.join(d, "recipes")
            with open(path, "w", encoding="utf-8") as f:
                f.write("".join(f"{r} {rc}\n" for r, rc in recipes))
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--stub", just, path],
                               capture_output=True, text=True)
            ran = [ln[4:] for ln in p.stdout.splitlines() if ln.startswith("ran ")]
            end = (p.stdout + p.stderr).strip().splitlines()[-1]
            if p.returncode != want_rc or ran != want_ran or not all(w in end for w in want_end):
                fails.append(f"{name}: rc {p.returncode}, ran {ran}, last line {end!r}")

        case("a red one stops nothing and fails the end", [("gate-a", 0), ("weekly-z", 0), ("weekly-b", 64), ("weekly-a", 0)],
             1, ["weekly-z", "weekly-b", "weekly-a"], ["total=3 red=1", "red: weekly-b"])
        case("all green", [("weekly-b", 0), ("weekly-a", 0), ("gate-a", 1)], 0, ["weekly-b", "weekly-a"], ["total=2 red=0"])
        case("no weekly recipe is refused by name", [("gate-a", 0)], 1, [], ["has no weekly-* recipe"])
    for f in fails:
        print(f"weekly: self-test: {f}", file=sys.stderr)
    print(f"weekly: self-test {'ok' if not fails else 'FAIL'} ({len(fails)} failed)")
    return 1 if fails else 0


def main():
    args = sys.argv[1:]
    if not args:
        return run_weekly("just", os.path.join(ROOT, "justfile"))
    if args == ["--self-test"]:
        return self_test()
    if args[0] == "--stub" and len(args) == 3:  # the self-test's: a stub `just` and its recipe list
        return run_weekly(args[1], args[2])
    sys.exit(f"weekly: unknown arguments {' '.join(args)} (none, or --self-test)")


if __name__ == "__main__":
    sys.exit(main())
