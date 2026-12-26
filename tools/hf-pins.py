#!/usr/bin/env python3
"""The pins of a vocabulary gate: Hugging Face's ids of every case of a case file, in the format
crates/tokenizer/tests/common/pins.rs reads.

    hf-pins.py <folder> <cases.txt|renders.json> <name of the vocabulary> > <pins.tsv>

<folder> holds the model's own tokenizer.json, which the `tokenizers` package runs. A case is a line of <cases.txt>
(`#` lines and empty ones are none), its escapes \\n \\t \\r \\\\ \\xHH \\uHHHH \\UHHHHHHHH decoded to codepoints. The third
column is the same file with its special added tokens emptied: an added token that is not special is matched in
either mode, as llama.cpp's user-defined tokens are. The package numbers the added tokens left in that file anew, so
its ids are read back through the tokens they name.

A <renders.json> is a chat template's reference renders (crates/jinja/tests/fixtures/render_*.py): its cases are the
prompts it holds, in order, so the ids of a chat prompt are pinned beside its text.
"""

import json
import re
import sys

import tokenizers

ESC = re.compile(r"\\(n|t|r|\\|x[0-9A-Fa-f]{2}|u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8})")
NAMED = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\"}


def decode(line):
    return ESC.sub(lambda m: NAMED.get(m[1]) or chr(int(m[1][1:], 16)), line)


def texts(path):
    """The cases of `path`, in order."""
    with open(path, encoding="utf-8", newline="\n") as f:
        if path.endswith(".json"):
            return [case["prompt"] for case in json.load(f)["cases"] if "prompt" in case]
        lines = (line.rstrip("\n") for line in f)
        return [decode(line) for line in lines if line and not line.startswith("#")]


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    folder, cases, name = sys.argv[1:]
    spec = json.load(open(f"{folder}/tokenizer.json", encoding="utf-8"))
    parsed = tokenizers.Tokenizer.from_str(json.dumps(spec))
    added = spec["added_tokens"]
    special = sum(t["special"] for t in added)
    spec["added_tokens"] = [t for t in added if not t["special"]]
    plain = tokenizers.Tokenizer.from_str(json.dumps(spec))
    model = spec["model"]
    print(
        f"# reference\tHugging Face tokenizers {tokenizers.__version__}, <folder>/tokenizer.json, "
        "add_special_tokens=False; the third column from the same file with its special added_tokens emptied"
    )
    print(
        f"# vocabulary\t{name}'s tokenizer.json ({len(model['vocab']):,} tokens, {len(model['merges']):,} merges, "
        f"{len(added):,} added tokens, {special:,} of them special)"
    )
    print("# columns\ttext bytes in hex, ids (special tokens parsed), ids (--no-parse-special)")
    rows = 0
    for text in texts(cases):
        ids = [
            " ".join(str(parsed.token_to_id(t)) for t in tok.encode(text, add_special_tokens=False).tokens)
            for tok in (parsed, plain)
        ]
        print("\t".join([text.encode("utf-8").hex(), *ids]))
        rows += 1
    print(f"# complete\t{rows}")


if __name__ == "__main__":
    main()
