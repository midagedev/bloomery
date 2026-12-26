#!/usr/bin/env python3
"""The pins of a vocabulary gate: Hugging Face's ids of every case of a case file, in the format
crates/tokenizer/tests/common/pins.rs reads.

    hf-pins.py <folder> <cases.txt> <name of the vocabulary> > <pins.tsv>

<folder> holds the model's own tokenizer.json, which the `tokenizers` package runs. A case is a line of <cases.txt>
(`#` lines and empty ones are none), its escapes \\n \\t \\r \\\\ \\xHH \\uHHHH \\UHHHHHHHH decoded to codepoints. The third
column is the same file with its special added tokens emptied: an added token that is not special is matched in
either mode, as llama.cpp's user-defined tokens are. The package numbers the added tokens left in that file anew, so
its ids are read back through the tokens they name.
"""

import json
import re
import sys

import tokenizers

ESC = re.compile(r"\\(n|t|r|\\|x[0-9A-Fa-f]{2}|u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8})")
NAMED = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\"}


def decode(line):
    return ESC.sub(lambda m: NAMED.get(m[1]) or chr(int(m[1][1:], 16)), line)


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
    for line in open(cases, encoding="utf-8", newline="\n"):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        text = decode(line)
        ids = [
            " ".join(str(parsed.token_to_id(t)) for t in tok.encode(text, add_special_tokens=False).tokens)
            for tok in (parsed, plain)
        ]
        print("\t".join([text.encode("utf-8").hex(), *ids]))
        rows += 1
    print(f"# complete\t{rows}")


if __name__ == "__main__":
    main()
