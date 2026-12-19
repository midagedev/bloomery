#!/usr/bin/env python3
"""Write Muse Glimmer 1.5's vocabulary pins from Hugging Face's `tokenizers`.

    glimmer_pins.py <folder> <cases-glimmer.txt> <ids.tsv>
    glimmer_pins.py --self-test

`ids.tsv` rows are `<text bytes in hex>\t<ids, special tokens parsed>\t<ids, no special token parsed>`, closed by a
`# complete` trailer. The first id column is the folder's `tokenizer.json` as it stands (its 2,048 added special tokens are
cut out of the text, `add_special_tokens=False` so the post-processor's BOS is not written); the second is the same file with
its `added_tokens` emptied, so that a special token's spelling is ordinary text, which is what `--no-parse-special` means.
A case is one line of the cases file; a line starting `# ` is a comment and an empty line is none.

Run it with the package pinned in the pins' header (`pip install tokenizers==<version>`, python3 -I).

`--self-test` runs the case decoder and the writer on stand-in tokenizers (no `tokenizers` package, no folder).
"""
import json
import os
import re
import sys
import tempfile


def decode(line):
    """A case line's text: `\\n \\t \\r \\\\ \\xHH \\uHHHH \\UHHHHHHHH` are the codepoints they spell."""

    def sub(m):
        s = m.group(0)
        c = s[1]
        if c == "n":
            return "\n"
        if c == "t":
            return "\t"
        if c == "r":
            return "\r"
        if c == "\\":
            return "\\"
        return chr(int(s[2:], 16))

    return re.sub(r"\\(?:[ntr\\]|x[0-9A-Fa-f]{2}|u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8})", sub, line)


def write(parsed, plain, version, cases, ids_out):
    """The pin file of `cases` (a path) through `parsed` and `plain`; the number of cases."""
    head = (
        f"# reference\tHugging Face tokenizers {version}, Tokenizer.from_file(<folder>/tokenizer.json), add_special_tokens=False; "
        "the third column from the same file with added_tokens emptied\n"
        "# vocabulary\tMuse-Glimmer-1.5-30B-NVFP4's tokenizer.json (202,048 tokens, 439,802 merges, 2,048 added special tokens)\n"
        "# columns\ttext bytes in hex, ids (special tokens parsed), ids (--no-parse-special)\n"
    )
    rows = []
    for line in open(cases, encoding="utf-8").read().split("\n"):
        if not line or line.startswith("# "):
            continue
        text = decode(line)
        a = parsed.encode(text, add_special_tokens=False).ids
        b = plain.encode(text, add_special_tokens=False).ids
        rows.append(f"{text.encode('utf-8').hex()}\t{' '.join(map(str, a))}\t{' '.join(map(str, b))}")
    with open(ids_out, "w") as f:
        f.write(head + "\n".join(rows) + f"\n# complete\t{len(rows)}\n")
    return len(rows)


def main(folder, cases, ids_out):
    import tokenizers
    from tokenizers import Tokenizer

    path = f"{folder}/tokenizer.json"
    doc = json.load(open(path, encoding="utf-8"))
    assert doc["model"]["ignore_merges"] is True and len(doc["added_tokens"]) == 2048, "not Muse Glimmer's tokenizer.json"
    parsed = Tokenizer.from_file(path)
    doc["added_tokens"] = []
    plain = Tokenizer.from_str(json.dumps(doc))
    print(write(parsed, plain, tokenizers.__version__, cases, ids_out), "cases")


class _Encoding:
    def __init__(self, ids):
        self.ids = ids


class _Stand:
    """A tokenizer that numbers each byte of the text; with `cut`, a cut spelling is one id of its own."""

    def __init__(self, cut=None):
        self.cut = cut

    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        if self.cut is None:
            return _Encoding(list(text.encode("utf-8")))
        ids = []
        for i, part in enumerate(text.split(self.cut)):
            if i:
                ids.append(1000)
            ids.extend(part.encode("utf-8"))
        return _Encoding(ids)


def self_test():
    assert decode(r"a\nb\tc\r\\d") == "a\nb\tc\r\\d"
    assert decode(r"\x20\x41é\U0001f600\u0301") == " Aé\U0001f600\u0301"
    assert decode(r"\\ud83d") == "\\ud83d"
    assert decode("plain") == "plain"
    with tempfile.TemporaryDirectory() as d:
        cases, ids = (os.path.join(d, n) for n in ("cases", "ids"))
        open(cases, "w", encoding="utf-8").write("# a comment\nab<|x|>cd\n\nx\\x20y\n")
        n = write(_Stand("<|x|>"), _Stand(), "stand-in", cases, ids)
        assert n == 2, n
        lines = open(ids).read().split("\n")
        assert lines[2].startswith("# columns") and lines[-2] == "# complete\t2", lines
        assert lines[3] == "61623c7c787c3e6364\t97 98 1000 99 100\t97 98 60 124 120 124 62 99 100", lines
        assert lines[4] == "782079\t120 32 121\t120 32 121", lines
    print("glimmer_pins: self-test ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    elif len(sys.argv) == 4:
        main(*sys.argv[1:4])
    else:
        raise SystemExit(__doc__)
