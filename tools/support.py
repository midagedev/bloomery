#!/usr/bin/env python3
"""The support table's checks (docs/support.tsv, written by bloomery_placement::support).

    tools/support.py check [--root DIR]
    tools/support.py render [--root DIR]
    tools/support.py release --version V [--last TAG | --last-table FILE] [--notes FILE] [--root DIR]
    tools/support.py --self-test

`check` (Mac, text only, no build; `just mac-static` and `contrib-check --tier t0` run it) holds the
table to the code:
  - an attached cell's file is one of its row's paths and not a test file, its needle matches the
    owner's witness, and the needle stands in a code line of the file (comments and string bodies
    blanked): deleting the attach is red, and so is an attached cell no code backs;
  - a cell that is not attached, of an owner whose witness only an attach writes (the owner's
    stale column), finds no code line matching the witness in the files only its row lists: an
    attach that lands without flipping its cell is red;
  - a row whose host tier is attached does not write its prompt stream not applicable;
  - docs/support.md is the page `render` writes from the table, byte for byte: a hand-edited or
    stale page is red, and so is a row or owner the page has no name or place for.
Each red line names the family, the backend and the owner; exit 1 on any.

`render` writes docs/support.md: the matrix (models down, owners across in four groups), the legend,
what each column means, what is missing by model, and the notes every `no` and `n/a` points at.

`release` (tools/release/publish.sh step 2c) reads the table at the last release tag (the highest
vX.Y.Z tag below V on any branch, or --last) against this tree's:
  (a) a cell attached at the last tag and not attached now, or a row the last tag had and this tree
      does not, is red (a regression);
  (b) a missing cell with no waiver in a row the last tag did not have is red (a family's first
      release on a backend ships a gap only with a waiver: who, date, reason);
  (c) every missing cell, waived or not, goes into the notes' "Off in this release" section
      (--notes FILE, else stdout), written whatever the verdict: a section FILE already holds is
      replaced, the rest of FILE kept.
A last tag that carries no docs/support.tsv (the table starts after it) leaves (a) and (b) to the
next tag and says so on one line; (c) is written. Exit 1 on a red, 2 on a table that does not parse.
"""

import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE = "docs/support.tsv"

# Comments, raw strings, strings and char literals: blanked (line breaks kept) before a needle is
# looked for, so a doc comment or a message naming an owner is no attach.
TOKENS = re.compile(
    r"//[^\n]*|/\*.*?\*/|r(#*)\".*?\"\1|b?\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])'", re.S
)


# A `use` statement (one line or a block): an import names an owner and attaches nothing.
USES = re.compile(r"(?m)^[ \t]*(?:pub(?:\([\w:]+\))?[ \t]+)?use[ \t][^;]*;")


def blank(m):
    return re.sub(r"[^\n]", " ", m.group(0))


def code_lines(text):
    """`text`'s lines with comments, string bodies and `use` statements blanked."""
    return USES.sub(blank, TOKENS.sub(blank, text)).split("\n")


def anchors(witness):
    """For each alternative of `witness`, its longest identifier: a file that holds none of them as
    a substring cannot match, so the regex runs only on files that hold one. None: the witness has
    a group, and every file is searched."""
    if re.search(r"(?<!\\)\(", witness):
        return None
    out = []
    for alt in witness.split("|"):
        plain = re.sub(r"\\[bBwWdDsS][*+?]?|\\.", " ", alt)
        words = re.findall(r"[A-Za-z_]\w*", plain)
        if not words:
            return None
        out.append(max(words, key=len))
    return out


def is_test_file(rel):
    base = os.path.basename(rel)
    return "/tests/" in rel or base == "tests.rs" or base.endswith("_tests.rs")


class Table:
    """A parsed docs/support.tsv: owners, rows (family, backend) -> paths, cells."""

    def __init__(self, text, name):
        self.owners = {}  # key -> (stale, witness)
        self.what = {}  # key -> the owner's one-line meaning
        self.order = []
        self.paths = {}  # (family, backend) -> [path]
        self.cells = {}  # (family, backend, owner) -> (state, a, b)
        for n, line in enumerate(text.split("\n"), 1):
            if not line or line.startswith("#"):
                continue
            f = line.split("\t")
            kind = f[0]
            if kind == "owner" and len(f) == 5:
                self.owners[f[1]] = (f[2] == "1", f[3])
                self.what[f[1]] = f[4]
                self.order.append(f[1])
            elif kind == "row" and len(f) == 4:
                self.paths[(f[1], f[2])] = f[3].split()
            elif kind == "cell" and len(f) == 7:
                if (f[1], f[2]) not in self.paths:
                    raise ValueError(f"{name}:{n}: a cell of {f[1]} {f[2]} before its row")
                if f[3] not in self.owners:
                    raise ValueError(f"{name}:{n}: owner {f[3]} is no owner line's")
                if f[4] not in ("attached", "na", "missing", "waived"):
                    raise ValueError(f"{name}:{n}: state {f[4]!r}")
                self.cells[(f[1], f[2], f[3])] = (f[4], f[5], f[6])
            else:
                raise ValueError(f"{name}:{n}: not an owner, row or cell line: {line[:80]!r}")
        for row in self.paths:
            for o in self.order:
                if (row[0], row[1], o) not in self.cells:
                    raise ValueError(f"{name}: {row[0]} {row[1]} has no {o} cell")

    def missing(self):
        return [(k, v) for k, v in self.cells.items() if v[0] in ("missing", "waived")]


def read_table(path):
    with open(path, encoding="utf-8") as fh:
        return Table(fh.read(), path)


def expand(root, p):
    """The .rs files path `p` names (a directory ends with /), relative to `root`; None: absent."""
    full = os.path.join(root, p)
    if p.endswith("/"):
        if not os.path.isdir(full):
            return None
        out = []
        for d, dirs, files in os.walk(full):
            dirs.sort()
            for f in sorted(files):
                if f.endswith(".rs"):
                    out.append(os.path.relpath(os.path.join(d, f), root))
        return out
    return [p] if os.path.isfile(full) else None


def check(root, names=None):
    t0 = time.monotonic()
    try:
        table = read_table(os.path.join(root, TABLE))
    except (OSError, ValueError) as e:
        print(f"support: {e}", file=sys.stderr)
        return 2
    reds = []
    owner_of = {}  # file -> rows listing it
    files_of = {}
    for row, paths in table.paths.items():
        files = []
        for p in paths:
            got = expand(root, p)
            if got is None:
                reds.append(f"{row[0]} {row[1]}: path {p} is not in the tree")
                continue
            files.extend(got)
        files_of[row] = files
        for f in files:
            owner_of.setdefault(f, set()).add(row)
    raws, stripped = {}, {}

    def raw(rel):
        if rel not in raws:
            with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as fh:
                raws[rel] = fh.read()
        return raws[rel]

    def lines(rel):
        if rel not in stripped:
            stripped[rel] = code_lines(raw(rel))
        return stripped[rel]

    counts = {"attached": 0, "na": 0, "missing": 0, "waived": 0}
    for (fam, be, o), (state, a, b) in table.cells.items():
        counts[state] += 1
        stale, witness = table.owners[o]
        rx = re.compile(witness)
        keys = anchors(witness)
        where = f"{fam} {be} {o}"
        if state == "attached":
            paths = table.paths[(fam, be)]
            if not any(a == p or (p.endswith("/") and a.startswith(p)) for p in paths):
                reds.append(f"{where}: {a} is none of the row's paths")
                continue
            if is_test_file(a) or not os.path.isfile(os.path.join(root, a)):
                reds.append(f"{where}: {a} is no source file of the tree (a test file does not attach)")
                continue
            if not rx.search(b):
                reds.append(f"{where}: the needle {b!r} does not match the owner's witness {witness}")
                continue
            if not any(b in line for line in lines(a)):
                reds.append(
                    f"{where}: no code line of {a} holds {b!r}: the attach is gone (write the cell "
                    f"missing, or name the line that attaches it)"
                )
        elif stale:
            for f in files_of.get((fam, be), []):
                if len(owner_of.get(f, ())) != 1 or is_test_file(f):
                    continue
                text = raw(f)
                if keys is not None and not any(k in text for k in keys):
                    continue
                if not rx.search(text):
                    continue
                hit = next(
                    ((n, line) for n, line in enumerate(lines(f), 1) if rx.search(line)), None
                )
                if hit:
                    reds.append(
                        f"{where}: the cell is {state}, but {f}:{hit[0]} attaches it "
                        f"({hit[1].strip()[:80]!r}): write the cell attached"
                    )
                    break
    for (fam, be) in table.paths:
        host = table.cells[(fam, be, "host")][0] if "host" in table.owners else None
        stream = table.cells.get((fam, be, "prompt_stream"), ("",))[0]
        if host == "attached" and stream == "na":
            reds.append(
                f"{fam} {be} prompt_stream: the host tier is attached, so the prompt stream "
                f"applies: attach it or write it missing"
            )
    reds += page_reds(root, table, names)
    for r in reds:
        print(f"support: RED {r}")
    took = time.monotonic() - t0
    print(
        f"support: {len(table.paths)} rows, {counts['attached']} attached, {counts['na']} not "
        f"applicable, {counts['missing']} missing, {counts['waived']} waived; "
        f"{'%d red' % len(reds) if reds else 'green'} ({took:.2f} s)"
    )
    return 1 if reds else 0


def notes_section(table):
    """The release notes' section of every missing cell, a line a row."""
    out = [
        "## Off in this release",
        "",
        "What each family does not attach yet, per backend (`bloomery-serve --support` prints the "
        "whole table):",
        "",
    ]
    by_row = {}
    for (fam, be, o), (state, a, b) in table.missing():
        text = f"{o} ({a})"
        if state == "waived":
            who, date, reason = (b.split("|") + ["", "", ""])[:3]
            text += f" [waived by {who} {date}: {reason}]"
        by_row.setdefault((fam, be), []).append(text)
    if not by_row:
        out.append("- nothing: every family attaches every owner that applies to it.")
    for (fam, be), items in by_row.items():
        out.append(f"- **{fam}** ({be}): " + "; ".join(items))
    return "\n".join(out) + "\n"


def write_notes(path, section):
    """`section` into the notes file at `path`: in place of the "Off in this release" section it
    holds (up to the next `## ` heading), else after its text."""
    try:
        with open(path, encoding="utf-8") as fh:
            old = fh.read()
    except FileNotFoundError:
        old = ""
    m = re.search(r"^## Off in this release\n.*?(?=^## |\Z)", old, re.S | re.M)
    if m:
        rest = old[m.end():]
        new = old[: m.start()] + section + ("\n" + rest if rest else "")
    elif old.strip():
        new = old.rstrip("\n") + "\n\n" + section
    else:
        new = section
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(new)


# ---- docs/support.md: the table as a page --------------------------------------------------------

PAGE = "docs/support.md"

# Each (family, backend) of the table, as a reader knows it: the model's name and the word that
# starts it. A row the table has and this map lacks is red (`render` and `check` name it), so a new
# family cannot join the table without a name on the page.
NAMES = {
    ("deepseek41", "cuda"): ("DeepSeek-V4.1-Flash", "--model ds41"),
    ("qwen3moe", "cuda"): ("Qwen3-30B-A3B", "--model qwen3"),
    ("qwen35moe", "cuda"): ("Qwen3.5 family: Qwen3.6-35B-A3B, Qwen3.8-27B, Sage-A1.5", "--model qwen3"),
    ("qwen38", "cuda"): ("Qwen3.8-Flash-Next", "--model qwen38"),
    ("glm5next", "cuda"): ("GLM-5.3-Flash", "--model glm"),
    ("mimo2", "cuda"): ("MiMo-V2.6-Flash", "--model mimo2"),
    ("solar2", "cuda"): ("Solar-Open2 250B", "--model solar2"),
    ("minimaxm3", "cuda"): ("MiniMax-M3 and M3.1-Flash", "--model minimaxm3"),
    ("nemotron_h", "cuda"): ("Nemotron 3 Nano 4B", "--model nemotron"),
    ("nemotron_h_moe", "cuda"): ("Nemotron 3.5 Bolt and Lightning", "--model nemotron"),
    ("gemma-embedding2", "cuda"): ("Gemma Embedding 2 (the side model)", "--embd-model"),
    ("raon1", "cuda"): ("Raon-1", "--model raon1"),
    ("kimi-k3", "cuda"): ("Kimi K3 and K3.1 Pro", "--model kimik3"),
    ("musespark", "cuda"): ("Muse Spark Open 816B", "--model musespark"),
    ("flint", "cuda"): ("Flint and K-EXAONE-2.0", "--model flint"),
    ("mistrallarge4", "cuda"): ("Mistral Large 4", "--model mistrallarge4"),
    ("hy4", "cuda"): ("Hy4-Flash", "--model hy4"),
    ("ernie55", "cuda"): ("ERNIE 5.5 Flash", "--model ernie55"),
    ("inkling2", "cuda"): ("Inkling 2 Mini", "--model inkling2"),
    ("ergo", "cuda"): ("Amazon Ergo", "--model ergo"),
    ("host", "cpu"): ("DeepSeek-V2 files on the CPU alone", "--model host"),
    ("qwen35moe", "metal"): ("Qwen3.6-35B-A3B and Qwen3-30B-A3B, on a Mac", "bloomery-serve-metal"),
    ("qwen38", "metal"): ("Qwen3.8-Flash-Next, on a Mac", "bloomery-serve-metal"),
    ("inkling2", "metal"): ("Inkling 2 Mini, on a Mac", "bloomery-serve-metal"),
}

# The page's four groups of columns and each owner's heading. An owner of the table that is in no
# group, or has no heading, is red: a new owner must say where the page shows it.
GROUPS = (
    ("Placement and speed", ("host", "nvme", "node", "xstream", "residency", "prompt_stream",
                             "ctx", "ctx_floor", "draft_mtp", "draft_block", "draft_lookup",
                             "draft_sampled")),
    ("Cache and state", ("prompt_cache", "checkpoint", "slot_file", "cut", "giveback")),
    ("Requests", ("tools", "images")),
    ("Multi-slot", ("parallel", "kv_share")),
)
HEADINGS = {
    "host": "Host tier", "nvme": "NVMe tier", "node": "Spark node", "xstream": "Expert stream",
    "residency": "Residency", "prompt_stream": "Prompt stream", "ctx": "Context fit",
    "ctx_floor": "K/V floor", "draft_mtp": "MTP draft", "draft_block": "Block draft",
    "draft_lookup": "Lookup draft", "draft_sampled": "Draft under sampling",
    "prompt_cache": "Prompt cache", "checkpoint": "Checkpoints", "slot_file": "Slot files",
    "cut": "Prefix cut", "kv_share": "K/V share between slots", "giveback": "K/V give-back",
    "tools": "Tool calls", "images": "Images", "parallel": "Parallel slots",
}
MARK = {"attached": "yes", "na": "n/a", "missing": "no", "waived": "no"}


def render_page(table, names=None):
    """`docs/support.md` for `table`: the matrix in four groups, the legend, the missing cells by
    model, and the notes the cells point at. Raises ValueError for a row with no name or an owner
    with no place on the page."""
    real = names is None
    names = NAMES if real else names
    rows = list(table.paths)
    for row in rows:
        if row not in names:
            raise ValueError(
                f"{row[0]} {row[1]} has no entry in NAMES (tools/support.py): add the model's name "
                f"and the word that starts it"
            )
    placed = [o for _, owners in GROUPS for o in owners]
    for o in table.order:
        if o not in placed or o not in HEADINGS:
            raise ValueError(f"owner {o} has no group or heading in tools/support.py (GROUPS, HEADINGS)")
    if real:
        for o in placed:
            if o not in table.owners:
                raise ValueError(f"GROUPS names {o}, which the table has no owner line for")

    notes = {}  # text -> number, by first use

    def note_of(state, a, b):
        text = a
        if state == "waived":
            who, date, reason = (b.split("|") + ["", "", ""])[:3]
            text += f" (waived by {who} {date}: {reason})"
        return notes.setdefault(text, len(notes) + 1)

    def cell(row, o):
        state, a, b = table.cells[(row[0], row[1], o)]
        if state == "attached":
            return MARK[state]
        return f"{MARK[state]} [{note_of(state, a, b)}]"

    def label(row):
        name, word = names[row]
        return f"{name} (`{word}`)"

    counts = {"attached": 0, "na": 0, "missing": 0, "waived": 0}
    for state, _, _ in table.cells.values():
        counts[state] += 1
    out = [
        "# Support table",
        "",
        "What each model can do on each backend, and what it cannot do yet. This page is generated",
        f"from [`docs/support.tsv`](support.tsv), which `crates/placement/src/support.rs` writes: do",
        "not edit it by hand. `python3 tools/support.py render` rewrites it, and `python3",
        "tools/support.py check` fails when it is stale. `bloomery-serve --support` prints the same",
        "table without reading a model.",
        "",
        f"{len(rows)} rows, {sum(counts.values())} cells: {counts['attached']} yes, "
        f"{counts['na']} n/a, {counts['missing'] + counts['waived']} no.",
        "",
        "## How to read it",
        "",
        "- **yes**: the code attaches it. A test finds the call site (`tools/support.py check`).",
        "- **no [n]**: the model could have it and does not yet. Note n says what is off.",
        "- **n/a [n]**: it does not apply to this model. Note n says the fact that makes it so.",
        "- A model on a Mac runs through `bloomery-serve-metal`; the others run through `bloomery-serve`.",
        "- `n` choices (`n` above 1 on a chat or completion request) work on every model that generates:",
        "  the choices queue behind the slots, so with one slot they run one after another.",
        "",
        "## The matrix",
    ]
    groups = [(t, [o for o in owners if o in table.owners]) for t, owners in GROUPS]
    for title, owners in groups:
        out += ["", f"### {title}", ""]
        out.append("| Model | " + " | ".join(HEADINGS[o] for o in owners) + " |")
        out.append("|---|" + "---|" * len(owners))
        for row in rows:
            out.append(f"| {label(row)} | " + " | ".join(cell(row, o) for o in owners) + " |")
        if "parallel" in owners:
            one = [row for row in rows if table.cells[(row[0], row[1], "parallel")][0] != "attached"]
            out += ["", "Why a model holds one slot, as its own refusal says it:", ""]
            for row in one:
                state, a, b = table.cells[(row[0], row[1], "parallel")]
                if state in ("missing", "waived"):
                    out.append(f"- **{label(row)}**: {a}")
            under = [row for row in rows
                     if table.cells.get((row[0], row[1], "draft_block"), ("",))[0] == "attached"
                     and table.cells[(row[0], row[1], "parallel")][0] == "attached"]
            if under:
                out += ["", "The block draft (`BLOOMERY_DRAFT=dspark`) holds one sequence's window on its own "
                        "card, so `--parallel` above 1 is refused by name while it runs "
                        "(`draft_slots` in `serve_seats/served.rs`). The MTP and lookup drafts keep the "
                        "slots. It holds for: " + ", ".join(label(row) for row in under) + "."]
    out += ["", "## What the columns mean", ""]
    for title, owners in groups:
        out.append(f"**{title}**")
        out.append("")
        for o in owners:
            out.append(f"- {HEADINGS[o]} (`{o}`): {table.what[o]}")
        out.append("")
    out += ["## What is missing, by model", ""]
    for row in rows:
        lost = [o for o in table.order
                if table.cells[(row[0], row[1], o)][0] in ("missing", "waived")]
        if lost:
            items = ", ".join(
                f"{HEADINGS[o]} [{note_of(*table.cells[(row[0], row[1], o)])}]" for o in lost
            )
            out.append(f"- **{label(row)}**, {len(lost)} missing: {items}")
        else:
            out.append(f"- **{label(row)}**: nothing missing.")
    out += ["", "## Notes", ""]
    for text, n in sorted(notes.items(), key=lambda kv: kv[1]):
        out.append(f"{n}. {text}")
    return "\n".join(out) + "\n"


def page_reds(root, table, names=None):
    """The reds of `docs/support.md` against the render of `table`: the page missing in a tree that
    is bloomery's own, a row or owner the page cannot place, and a page that is not the render
    byte for byte. A tree with no page and no placement crate (a fixture) has none."""
    path = os.path.join(root, PAGE)
    own = os.path.isfile(os.path.join(root, "crates", "placement", "src", "support.rs"))
    if not os.path.isfile(path) and not own:
        return []
    try:
        want = render_page(table, names)
    except ValueError as e:
        return [f"{PAGE}: {e}"]
    try:
        with open(path, encoding="utf-8") as fh:
            have = fh.read()
    except OSError:
        return [f"{PAGE} is missing: python3 tools/support.py render writes it"]
    if have != want:
        first = next((n for n, (x, y) in enumerate(zip(have.split("\n"), want.split("\n")), 1)
                      if x != y), min(len(have.split("\n")), len(want.split("\n"))) + 1)
        return [f"{PAGE} is stale (first difference at line {first}): python3 tools/support.py "
                f"render rewrites it from {TABLE}; edit the table's source, never the page"]
    return []


def render(root):
    """Writes `docs/support.md` from the table. 0 written, 2 on a table or a name that fails."""
    try:
        table = read_table(os.path.join(root, TABLE))
        text = render_page(table)
    except (OSError, ValueError) as e:
        print(f"support: {e}", file=sys.stderr)
        return 2
    with open(os.path.join(root, PAGE), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"support: wrote {PAGE} ({len(text.splitlines())} lines)")
    return 0


def last_tag(root, version):
    """The highest `vX.Y.Z` tag below `version`, whatever branch carries it (an overwrite release is
    tagged on a branch beside main); None: no such tag."""
    def key(v):
        m = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", v)
        return tuple(int(x) for x in m.groups()) if m else None

    want = key(version)
    r = subprocess.run(["git", "tag", "-l", "v[0-9]*"], cwd=root, capture_output=True, text=True)
    if want is None or r.returncode != 0:
        return None
    below = [(key(t), t) for t in r.stdout.split() if key(t) is not None and key(t) < want]
    return max(below)[1] if below else None


def release(root, version, last, last_table, notes):
    try:
        now = read_table(os.path.join(root, TABLE))
    except (OSError, ValueError) as e:
        print(f"support: {e}", file=sys.stderr)
        return 2
    old = None
    if last_table:
        try:
            old = read_table(last_table)
        except (OSError, ValueError) as e:
            print(f"support: {e}", file=sys.stderr)
            return 2
        label = last_table
    else:
        last = last or last_tag(root, version)
        label = last
        if last:
            r = subprocess.run(["git", "show", f"{last}:{TABLE}"], cwd=root, capture_output=True, text=True)
            if r.returncode == 0:
                try:
                    old = Table(r.stdout, f"{last}:{TABLE}")
                except ValueError as e:
                    print(f"support: {e}", file=sys.stderr)
                    return 2
    reds = []
    if old is None:
        print(
            f"support: {label or 'no earlier v* tag'} carries no {TABLE}: the regression and "
            f"first-release rules start at the next tag"
        )
    else:
        for (fam, be), _ in old.paths.items():
            if (fam, be) not in now.paths:
                reds.append(f"regression: {fam} {be} was a row at {label} and is none now")
        for (fam, be, o), (state, a, _) in old.cells.items():
            cur = now.cells.get((fam, be, o))
            if state == "attached" and cur is not None and cur[0] != "attached":
                reds.append(
                    f"regression: {fam} {be} {o} was attached at {label} ({a}) and is {cur[0]} "
                    f"now: {cur[1]}"
                )
        for (fam, be, o), (state, a, _) in now.cells.items():
            if (fam, be) not in old.paths and state == "missing":
                reds.append(
                    f"first release: {fam} {be} {o} is missing with no waiver ({a}): write "
                    f"waived(note, who, date, reason) or attach it"
                )
    text = notes_section(now)
    if notes:
        write_notes(notes, text)
        print(f"support: the notes' section is in {notes}")
    else:
        sys.stdout.write(text)
    for r in reds:
        print(f"support: RED {r}")
    print(f"support: release v{version} against {label or '(none)'}: {'%d red' % len(reds) if reds else 'green'}")
    return 1 if reds else 0


# ------------------------------------------------------------------------------------- self-test

HEAD = (
    "# test table\n"
    "owner\thost\t1\t\\bHostResidency\\b\trouted experts on the host tier\n"
    "owner\tprompt_stream\t1\t\\bPromptStream\\b\tthe prompt stream\n"
    "owner\ttools\t0\tChatSurface::read\\(\ttool calls\n"
)


def fixture_tree(d, table_text, files):
    for rel, body in files.items():
        os.makedirs(os.path.dirname(os.path.join(d, rel)), exist_ok=True)
        with open(os.path.join(d, rel), "w") as fh:
            fh.write(body)
    os.makedirs(os.path.join(d, "docs"), exist_ok=True)
    with open(os.path.join(d, TABLE), "w") as fh:
        fh.write(table_text)


def self_test():
    import contextlib
    import io

    good_files = {
        "crates/a/src/walk.rs": "use x::PromptStream;\nfn f() { let s = PromptStream::start_split(); }\n"
                                "struct B { set: HostResidency }\nfn g() { ChatSurface::read(1); }\n",
        "crates/b/src/body.rs": "// PromptStream is not ours yet\nstruct B { set: HostResidency }\n"
                                "fn m() { let _ = \"PromptStream\"; ChatSurface::read(2); }\n",
    }
    table = HEAD + (
        "row\ta\tcuda\tcrates/a/\n"
        "cell\ta\tcuda\thost\tattached\tcrates/a/src/walk.rs\tHostResidency\n"
        "cell\ta\tcuda\tprompt_stream\tattached\tcrates/a/src/walk.rs\tPromptStream::start_split(\n"
        "cell\ta\tcuda\ttools\tattached\tcrates/a/src/walk.rs\tChatSurface::read(\n"
        "row\tb\tcuda\tcrates/b/\n"
        "cell\tb\tcuda\thost\tattached\tcrates/b/src/body.rs\tHostResidency\n"
        "cell\tb\tcuda\tprompt_stream\tmissing\tb2 in flight\t\n"
        "cell\tb\tcuda\ttools\tattached\tcrates/b/src/body.rs\tChatSurface::read(\n"
    )
    cases = []

    def run_check(name, tbl, files, want_rc, want_text):
        with tempfile.TemporaryDirectory() as d:
            fixture_tree(d, tbl, files)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                rc = check(d)
            out = buf.getvalue()
            ok = rc == want_rc and want_text in out
            cases.append((name, ok, rc, out))

    run_check("check: a table the code backs is green", table, good_files, 0, "green")
    # The attach deleted: the call goes, the cell stays attached.
    gone = dict(good_files)
    gone["crates/a/src/walk.rs"] = gone["crates/a/src/walk.rs"].replace(
        "let s = PromptStream::start_split();", "let s = 0;")
    run_check("check: a deleted attach is red", table, gone, 1,
              "a cuda prompt_stream: no code line of crates/a/src/walk.rs holds 'PromptStream::start_split('")
    # Attached written on b's missing cell, naming a line that is a comment and a string.
    lie = table.replace("cell\tb\tcuda\tprompt_stream\tmissing\tb2 in flight\t",
                        "cell\tb\tcuda\tprompt_stream\tattached\tcrates/b/src/body.rs\tPromptStream")
    run_check("check: attached on a missing cell no code backs is red", lie, good_files, 1,
              "b cuda prompt_stream: no code line of crates/b/src/body.rs holds 'PromptStream'")
    # Attached naming another row's file.
    borrow = table.replace("cell\tb\tcuda\tprompt_stream\tmissing\tb2 in flight\t",
                           "cell\tb\tcuda\tprompt_stream\tattached\tcrates/a/src/walk.rs\tPromptStream::start_split(")
    run_check("check: an attach in another row's file is red", borrow, good_files, 1,
              "b cuda prompt_stream: crates/a/src/walk.rs is none of the row's paths")
    # A needle that is not the owner's.
    alien = table.replace("crates/a/src/walk.rs\tHostResidency", "crates/a/src/walk.rs\tChatSurface::read(")
    run_check("check: a needle off the owner's witness is red", alien, good_files, 1,
              "does not match the owner's witness")
    # The attach landed in b, the cell still missing.
    landed = dict(good_files)
    landed["crates/b/src/body.rs"] += "fn s() { PromptStream::start_split(); }\n"
    run_check("check: an attach whose cell stays missing is red", table, landed, 1,
              "b cuda prompt_stream: the cell is missing, but crates/b/src/body.rs:4 attaches it")
    # The call deleted, its import left: an import attaches nothing.
    imported = dict(good_files)
    imported["crates/a/src/walk.rs"] = "use x::{\n    PromptStream,\n};\n" + imported["crates/a/src/walk.rs"].replace(
        "let s = PromptStream::start_split();", "let s = 0;")
    lie_import = table.replace("crates/a/src/walk.rs\tPromptStream::start_split(", "crates/a/src/walk.rs\tPromptStream")
    run_check("check: an attach whose only line left is its import is red", lie_import, imported, 1,
              "a cuda prompt_stream: no code line of crates/a/src/walk.rs holds 'PromptStream'")
    # A shared file is not read for the stale rule; the non-stale owner never is.
    shared = table.replace("row\tb\tcuda\tcrates/b/\n", "row\tb\tcuda\tcrates/b/ crates/a/src/walk.rs\n")
    run_check("check: a file two rows list is no stale witness", shared, good_files, 0, "green")
    # The fact rule.
    fact = table.replace("cell\tb\tcuda\tprompt_stream\tmissing\tb2 in flight\t",
                         "cell\tb\tcuda\tprompt_stream\tna\twhole on the card\t")
    run_check("check: na prompt stream beside an attached host tier is red", fact, good_files, 1,
              "b cuda prompt_stream: the host tier is attached, so the prompt stream applies")
    run_check("check: a row path the tree lacks is red", table.replace("crates/b/\n", "crates/c/\n"),
              good_files, 1, "b cuda: path crates/c/ is not in the tree")

    # The page: the render of the table, byte for byte.
    fix_names = {("a", "cuda"): ("Model A", "--model a"), ("b", "cuda"): ("Model B", "--model b")}

    def run_page(name, page_text, want_rc, want_text, names=fix_names, own=False, tbl=table):
        with tempfile.TemporaryDirectory() as d:
            fixture_tree(d, tbl, good_files)
            if page_text is not None:
                with open(os.path.join(d, PAGE), "w") as fh:
                    fh.write(page_text)
            if own:
                os.makedirs(os.path.join(d, "crates", "placement", "src"), exist_ok=True)
                with open(os.path.join(d, "crates", "placement", "src", "support.rs"), "w") as fh:
                    fh.write("// the registry\n")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                rc = check(d, names)
            out = buf.getvalue()
            cases.append((name, rc == want_rc and want_text in out, rc, out))

    page = render_page(Table(table, "t"), fix_names)
    run_page("page: the render of the table is green", page, 0, "green")
    run_page("page: a hand-edited page is red", page.replace("| yes |", "| no |", 1), 1,
             "docs/support.md is stale (first difference at line")
    run_page("page: a page the table's cells moved on is red", page, 1, "docs/support.md is stale",
             tbl=table.replace("cell\tb\tcuda\tprompt_stream\tmissing\tb2 in flight\t",
                               "cell\tb\tcuda\tprompt_stream\tmissing\tb3 in flight\t"))
    run_page("page: no page in the tree's own tree is red", None, 1, "docs/support.md is missing", own=True)
    run_page("page: no page in a tree with no registry (a fixture) is no red", None, 0, "green")
    run_page("page: a row with no name is red", page, 1, "b cuda has no entry in NAMES",
             names={("a", "cuda"): ("Model A", "--model a")})
    run_page("page: an owner with no heading is red", page, 1, "owner extra has no group or heading",
             tbl=table.replace("owner\ttools", "owner\textra\t0\tXx\tan extra owner\nowner\ttools")
                      + "cell\ta\tcuda\textra\tna\twhole\t\ncell\tb\tcuda\textra\tna\twhole\t\n")
    texts = render_page(Table(table, "t"), fix_names)
    ok = ("no [1]" in texts and "1. b2 in flight" in texts and texts.count("\n1. ") == 1
          and "| Model A (`--model a`) | yes | yes |" in texts)
    cases.append(("page: a missing cell is a numbered note, an attached one is yes", ok, 0, texts))
    with tempfile.TemporaryDirectory() as d:
        fixture_tree(d, table, good_files)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = render(d)
        ok = rc == 2 and "has no entry in NAMES" in buf.getvalue() and not os.path.exists(os.path.join(d, PAGE))
        cases.append(("page: render of a row with no name writes nothing and says so", ok, rc, buf.getvalue()))

    def run_release(name, old_tbl, new_tbl, want_rc, want_texts, notes_want=None):
        with tempfile.TemporaryDirectory() as d:
            fixture_tree(d, new_tbl, good_files)
            last = None
            if old_tbl is not None:
                last = os.path.join(d, "old.tsv")
                with open(last, "w") as fh:
                    fh.write(old_tbl)
            notes = os.path.join(d, "notes.md")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                rc = release(d, "9.9.9", None, last, notes) if last else release_bootstrap(d, notes)
            out = buf.getvalue()
            with open(notes) as fh:
                n = fh.read()
            ok = rc == want_rc and all(w in out for w in want_texts) and (notes_want is None or notes_want in n)
            cases.append((name, ok, rc, out + n))

    def release_bootstrap(d, notes):
        # No earlier table: a last tag that does not resolve in this non-repository reads as none.
        return release(d, "9.9.9", "v-none", None, notes)

    old_only_a = HEAD + "\n".join(l for l in table.split("\n") if l.startswith(("row\ta", "cell\ta"))) + "\n"
    run_release("release: the same table is green", table, table, 0, ["green"],
                "- **b** (cuda): prompt_stream (b2 in flight)")
    regressed = table.replace("cell\ta\tcuda\tprompt_stream\tattached\tcrates/a/src/walk.rs\tPromptStream::start_split(",
                              "cell\ta\tcuda\tprompt_stream\tmissing\tbroken by a refactor\t")
    run_release("release: an attach lost since the last tag is red", table, regressed, 1,
                ["regression: a cuda prompt_stream was attached at", "is missing now: broken by a refactor"])
    run_release("release: a new family's missing cell without a waiver is red", old_only_a, table, 1,
                ["first release: b cuda prompt_stream is missing with no waiver (b2 in flight)"])
    waived = table.replace("cell\tb\tcuda\tprompt_stream\tmissing\tb2 in flight\t",
                           "cell\tb\tcuda\tprompt_stream\twaived\tb2 in flight\tlead|2026-12-07|stream lands next")
    run_release("release: a waiver lets a new family's gap ship, written in the notes", old_only_a, waived, 0,
                ["green"], "prompt_stream (b2 in flight) [waived by lead 2026-12-07: stream lands next]")
    dropped = HEAD + "\n".join(l for l in table.split("\n") if l.startswith(("row\tb", "cell\tb"))) + "\n"
    run_release("release: a row the last tag had and this tree lacks is red", table, dropped, 1,
                ["regression: a cuda was a row at"])
    run_release("release: no table at the last tag leaves (a) and (b) to the next tag", None, table, 0,
                ["carries no docs/support.tsv: the regression and first-release rules start at the next tag"],
                "## Off in this release")

    with tempfile.TemporaryDirectory() as d:
        n = os.path.join(d, "notes.md")
        with open(n, "w") as fh:
            fh.write("# v9\n\nintro\n\n## Off in this release\n\n- stale line\n\n## Thanks\n\nx\n")
        write_notes(n, notes_section(Table(table, "t")))
        write_notes(n, notes_section(Table(table, "t")))
        with open(n) as fh:
            got = fh.read()
        ok = (got.count("## Off in this release") == 1 and "stale line" not in got and got.startswith("# v9\n\nintro\n")
              and got.endswith("\n## Thanks\n\nx\n") and "- **b** (cuda): prompt_stream (b2 in flight)" in got)
        cases.append(("release: the notes' section replaces the one the file holds, the rest kept", ok, 0, got))

    bad = [c for c in cases if not c[1]]
    for name, ok, rc, out in cases:
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
        if not ok:
            print(f"     rc {rc}; output:\n" + "\n".join("     | " + l for l in out.splitlines()))
    print(f"support self-test: {len(cases) - len(bad)}/{len(cases)} ok")
    return 1 if bad else 0


def main(argv):
    if argv[:1] == ["--self-test"]:
        return self_test()
    root = ROOT
    if "--root" in argv:
        i = argv.index("--root")
        root = os.path.abspath(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if argv[:1] == ["check"] and len(argv) == 1:
        return check(root)
    if argv[:1] == ["render"] and len(argv) == 1:
        return render(root)
    if argv[:1] == ["release"]:
        opts = {"--version": None, "--last": None, "--last-table": None, "--notes": None}
        rest = argv[1:]
        while rest:
            if rest[0] not in opts or len(rest) < 2:
                break
            opts[rest[0]] = rest[1]
            rest = rest[2:]
        if not rest and opts["--version"]:
            return release(root, opts["--version"], opts["--last"], opts["--last-table"], opts["--notes"])
    print(__doc__.split("\n\n")[1], file=sys.stderr)
    return 64


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
