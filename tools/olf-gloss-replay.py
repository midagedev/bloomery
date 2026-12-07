#!/usr/bin/env python3
"""Replays the output-language filter's Hanja gloss rule over recorded answers (pure Python, no build).

    tools/olf-gloss-replay.py FILE.json [FILE.json ...] [--variant baseline] [--section KEY] [--script PATH]
    tools/olf-gloss-replay.py --text 'STRING'
    tools/olf-gloss-replay.py --self-test

A recorded file is a JSON object whose section holds `{prompt: {variant: {"content": text}}}` (the Hy4 and
Qwen4 runs of the olfgloss spec: `ko` and `sweep_ko`, variant `baseline` = the filter off). For each answer the
script prints what the Korean filter (`--output-lang ko`) would allow as a gloss and what it still bans:

    allowed  Han ideographs written while the stream stands inside a gloss (crates/serve/src/script.rs, Gloss)
    banned   every character the Korean set bans that is not such a Han: Han outside a gloss, Cyrillic,
             kana, fullwidth CJK punctuation, anything else; counted per script

The rule is the Rust one, read from the Rust source so there is one table: the character ranges come from
script.rs (ALWAYS_ALLOWED_RANGES, HANGUL_RANGES, CORNER_BRACKET_RANGES, IDEOGRAPH_RANGES) and the cap from
GLOSS_MAX; the state machine is ported by hand from `Gloss::push` and the self-test runs the same lines the
Rust test `the_gloss_reads_the_lines_the_filter_was_measured_on` runs.

A gloss opens at `(` or `（` behind a Hangul syllable and at most one space, holds Han ideographs, `·`, `、` and
spaces, and ends at `)` / `）`, at any other character, or at the GLOSS_MAX-th Han character. The rule is
causal, as the filter is: it reads only what is already written, so the Han of `실학사상(實學思想, 17~19세기)`
are allowed (the comma that ends that gloss comes after them).

The answers are the model's own text with the filter off, so "banned" is what a `hard` filter would have had
to draw around; a real run draws something else there, and this script does not say what.

Exit 0, or 1 on a self-test failure, or 2 on input it cannot read (a named error, never a guess).
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_SCRIPT = HERE.parent / "crates" / "serve" / "src" / "script.rs"

# Prompts whose topic is itself Chinese characters (Chinese thought, the Three Kingdoms, Zen terms): reported
# beside the general prompts, never mixed into them.
HAN_TOPIC = ("oriental_phil", "three_kingdoms", "buddhism_zen")


def rust_ranges(src, name):
    """The `(lo, hi)` pairs of `const NAME: &[(u32, u32)] = &[...]` in the Rust source."""
    m = re.search(r"const " + name + r": &\[\(u32, u32\)\] = &\[(.*?)\];", src, re.S)
    if not m:
        sys.exit(f"olf-gloss-replay: no range table {name} in the Rust source")
    body = re.sub(r"//[^\n]*", "", m.group(1))
    pairs = [(int(a, 16), int(b, 16)) for a, b in re.findall(r"\(0x([0-9A-Fa-f]+), 0x([0-9A-Fa-f]+)\)", body)]
    if not pairs:
        sys.exit(f"olf-gloss-replay: range table {name} holds no range")
    return pairs


def rust_const(src, name):
    m = re.search(r"const " + name + r": usize = (\d+);", src)
    if not m:
        sys.exit(f"olf-gloss-replay: no constant {name} in the Rust source")
    return int(m.group(1))


class Rules:
    def __init__(self, script_path):
        try:
            src = Path(script_path).read_text(encoding="utf-8")
        except OSError as e:
            sys.exit(f"olf-gloss-replay: cannot read {script_path}: {e}")
        self.always = rust_ranges(src, "ALWAYS_ALLOWED_RANGES")
        self.hangul = rust_ranges(src, "HANGUL_RANGES")
        self.corner = rust_ranges(src, "CORNER_BRACKET_RANGES")
        self.ideograph = rust_ranges(src, "IDEOGRAPH_RANGES")
        self.cap = rust_const(src, "GLOSS_MAX")

    @staticmethod
    def _in(cp, ranges):
        return any(lo <= cp <= hi for lo, hi in ranges)

    def korean_allows(self, ch):
        """ScriptSet::KOREAN: ASCII and the always-allowed symbols, Hangul, the shared corner brackets."""
        cp = ord(ch)
        return self._in(cp, self.always) or self._in(cp, self.hangul) or self._in(cp, self.corner)

    def is_ideograph(self, ch):
        return self._in(ord(ch), self.ideograph)

    @staticmethod
    def is_syllable(ch):
        return 0xAC00 <= ord(ch) <= 0xD7A3

    def push(self, state, ch):
        """Gloss::push. State: 'plain', 'syllable', 'spaced', or an int, the Han written inside a gloss."""
        if isinstance(state, int):
            if self.is_ideograph(ch):
                return "plain" if state + 1 >= self.cap else state + 1
            if ch in "·、 ":
                return state
            if ch in ")）":
                return "plain"
            return self.push("plain", ch)
        if ch in "(（" and state != "plain":
            return 0
        if ch == " " and state == "syllable":
            return "spaced"
        if self.is_syllable(ch):
            return "syllable"
        return "plain"

    def scan(self, text):
        """`(allowed, banned)`: the Han written inside a gloss, and the banned characters left."""
        state = "plain"
        allowed, banned = [], []
        for ch in text:
            inside = isinstance(state, int)
            if inside and self.is_ideograph(ch):
                allowed.append(ch)
            elif not self.korean_allows(ch):
                banned.append(ch)
            state = self.push(state, ch)
        return allowed, banned

    def kind(self, ch):
        cp = ord(ch)
        if self.is_ideograph(ch):
            return "han"
        if 0x0400 <= cp <= 0x052F:
            return "cyrillic"
        if 0x3040 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF or 0xFF65 <= cp <= 0xFF9F:
            return "kana"
        if 0x3000 <= cp <= 0x303F or 0xFF00 <= cp <= 0xFFEF:
            return "cjkp"
        return "other"


def answers(doc, variant, section, path):
    """`[(prompt, text)]` of the section's variant, in file order."""
    if section is None:
        for name in ("ko", "sweep_ko"):
            if name in doc:
                section = name
                break
        else:
            sys.exit(f"olf-gloss-replay: {path} holds no `ko` or `sweep_ko` section (name one with --section)")
    sec = doc.get(section)
    if not isinstance(sec, dict):
        sys.exit(f"olf-gloss-replay: {path}: section {section!r} is not an object")
    out = []
    for prompt, v in sec.items():
        try:
            out.append((prompt, v[variant]["content"]))
        except (KeyError, TypeError):
            sys.exit(f"olf-gloss-replay: {path}: {section}.{prompt} has no {variant}.content")
    return section, out


def report(rules, path, variant, section):
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        sys.exit(f"olf-gloss-replay: cannot read {path}: {e}")
    section, rows = answers(doc, variant, section, path)
    print(f"{path}  section {section}  variant {variant}  {len(rows)} answers")
    print(f"  {'prompt':<18} {'allowed':>7} {'banned':>6}  gloss chars / banned by script")
    tot = {"all": [0, 0], "general": [0, 0], "han-topic": [0, 0]}
    kinds = {"all": {}, "general": {}, "han-topic": {}}
    for prompt, text in rows:
        allowed, banned = rules.scan(text)
        by = {}
        for ch in banned:
            by.setdefault(rules.kind(ch), []).append(ch)
        shown = " ".join(f"{k}={''.join(v)[:24]}" for k, v in by.items())
        print(f"  {prompt:<18} {len(allowed):>7} {len(banned):>6}  {''.join(allowed)[:30]}{'  | ' + shown if shown else ''}")
        for group in ("all", "han-topic" if prompt in HAN_TOPIC else "general"):
            tot[group][0] += len(allowed)
            tot[group][1] += len(banned)
            for k, v in by.items():
                kinds[group][k] = kinds[group].get(k, 0) + len(v)
    for group in ("general", "han-topic", "all"):
        if group == "han-topic" and not any(p in HAN_TOPIC for p, _ in rows):
            continue
        a, b = tot[group]
        detail = ", ".join(f"{k} {n}" for k, n in sorted(kinds[group].items()))
        print(f"  {group:<18} {a:>7} {b:>6}  banned: {detail or 'none'}")
    print()


# The lines the Rust test `the_gloss_reads_the_lines_the_filter_was_measured_on` runs: (Han inside, Han outside).
LINES = [
    ("국 민법상 **채무불이행(債務不履行)**은 채무자", (5, 0)),
    ("조선 후기 실학사상(實學思想, 17~19세기)", (4, 0)),
    ("상업·수공업 발달, 장시(場市) 확대, 은·", (2, 0)),
    ("| 배경 요인 |具体内容 |", (0, 4)),
    ("### ✅ `Mutex`가适合的 경우", (0, 3)),
    ("**特点:** 태어날", (0, 2)),
    ("**의무(義務) 중심**", (2, 0)),
    ("### ① 이행지체 (履行滯滯) — 제390조", (4, 0)),
    ("**란인(亂人)의 등장**", (2, 0)),
    ("농민 유이(離離)", (2, 0)),
    ("## 📌 Raft概述", (0, 2)),
    ("**분산 시스템에서的一致性(Consensus)**을", (0, 4)),
    ("| 리더로부터心跳(Heartbeat)", (0, 2)),
    ("| 두次的 외침으로", (0, 2)),
    ("**당파斗争의 격화**", (0, 2)),
    ("채무불이행（債務不履行）的", (5, 1)),
    ("채무(一二三四五六七八九十百千萬)", (12, 1)),
]


def han_counts(rules, text):
    inside = outside = 0
    state = "plain"
    for ch in text:
        if rules.is_ideograph(ch):
            if isinstance(state, int):
                inside += 1
            else:
                outside += 1
        state = rules.push(state, ch)
    return inside, outside


def self_test(rules):
    bad = 0
    for text, want in LINES:
        got = han_counts(rules, text)
        if got != want:
            bad += 1
            print(f"FAIL {text!r}: got {got}, want {want}")
    # Kana and Cyrillic stay banned inside a bracket and end the gloss, so the Han behind them are leaks.
    allowed, banned = rules.scan("철학(форм) 개념(あ債)")
    if (len(allowed), "".join(banned)) != (0, "формあ債"):
        bad += 1
        print(f"FAIL kana/cyrillic in a bracket: allowed {allowed}, banned {banned}")
    print(f"self-test: {len(LINES)} lines, cap {rules.cap}, {'FAIL' if bad else 'ok'}")
    return 1 if bad else 0


def main(argv):
    script = DEFAULT_SCRIPT
    variant, section = "baseline", None
    files, text, test = [], None, False
    it = iter(argv)
    for a in it:
        if a == "--variant":
            variant = next(it, None) or sys.exit("olf-gloss-replay: --variant needs a value")
        elif a == "--section":
            section = next(it, None) or sys.exit("olf-gloss-replay: --section needs a value")
        elif a == "--script":
            script = next(it, None) or sys.exit("olf-gloss-replay: --script needs a value")
        elif a == "--text":
            text = next(it, None)
            if text is None:
                sys.exit("olf-gloss-replay: --text needs a value")
        elif a == "--self-test":
            test = True
        elif a in ("-h", "--help"):
            print(__doc__)
            return 0
        elif a.startswith("--"):
            sys.exit(f"olf-gloss-replay: unknown option {a}")
        else:
            files.append(a)
    rules = Rules(script)
    if test:
        return self_test(rules)
    if text is not None:
        allowed, banned = rules.scan(text)
        print(f"allowed {len(allowed)} {''.join(allowed)!r}  banned {len(banned)} {''.join(banned)!r}")
        return 0
    if not files:
        sys.exit("olf-gloss-replay: name a recorded answers JSON file (or --text, --self-test)")
    for f in files:
        report(rules, f, variant, section)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
