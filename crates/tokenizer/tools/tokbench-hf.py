#!/usr/bin/env python3
"""The rows of `bloomery-tokbench`, run through Hugging Face `tokenizers` (or `tiktoken`).

    tokbench-hf.py --tokenizer tokenizer.json -f DOCS [--rows N] [--reps R] [--threads T]
                   [--depths 4096,65536] [--check OURS.ids] [--tiktoken o200k_base]

`T` = 1 runs `Tokenizer.encode` document by document, the stock single-thread path; `T` > 1 runs
`encode_batch` with that many rayon threads (`RAYON_NUM_THREADS`, set before the import). The
output lines are `bloomery-tokbench`'s. `--check` compares every document's ids with a file
`bloomery-tokbench --ids-out` or `tokbench-llama --ids-out` wrote, and prints how many agree.
Special tokens in the text are parsed (the library's default), as the server's call does.
"""

import argparse
import os
import struct
import sys
import time


def read_docs(path, rows):
    with open(path, "rb") as f:
        docs = [d for d in f.read().split(b"\0") if d]
    return [d.decode("utf-8") for d in docs[:rows]]


def read_ids(path):
    out = []
    with open(path, "rb") as f:
        data = f.read()
    at = 0
    while at < len(data):
        (n,) = struct.unpack_from("<I", data, at)
        at += 4
        out.append(list(struct.unpack_from(f"<{n}I", data, at)))
        at += 4 * n
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokenizer")
    p.add_argument("--tiktoken")
    p.add_argument("-f", "--file", required=True)
    p.add_argument("--rows", type=int, default=10**9)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--depths", default="")
    p.add_argument("--check")
    a = p.parse_args()
    if bool(a.tokenizer) == bool(a.tiktoken):
        p.error("exactly one of --tokenizer and --tiktoken")
    os.environ["RAYON_NUM_THREADS"] = str(a.threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "true" if a.threads > 1 else "false"

    docs = read_docs(a.file, a.rows)
    total = sum(len(d.encode("utf-8")) for d in docs)

    t = time.perf_counter()
    if a.tokenizer:
        import tokenizers

        tok = tokenizers.Tokenizer.from_file(a.tokenizer)
        version = f"tokenizers {tokenizers.__version__}"
        one = lambda s: tok.encode(s, add_special_tokens=False).ids
        many = lambda xs: [e.ids for e in tok.encode_batch(xs, add_special_tokens=False)]
    else:
        import tiktoken

        enc = tiktoken.get_encoding(a.tiktoken)
        version = f"tiktoken {tiktoken.__version__} {a.tiktoken}"
        one = lambda s: enc.encode(s, disallowed_special=())
        many = lambda xs: enc.encode_batch(xs, num_threads=a.threads, disallowed_special=())
    print(f"load_ms={(time.perf_counter() - t) * 1e3:.1f} library={version}")
    print(f"corpus docs={len(docs)} bytes={total}")

    t = time.perf_counter()
    first = len(one(docs[0]))
    print(f"first_call_us={(time.perf_counter() - t) * 1e6:.0f} doc_bytes={len(docs[0].encode())} tokens={first}")

    def run():
        t = time.perf_counter()
        if a.threads == 1:
            n = sum(len(one(d)) for d in docs)
        else:
            n = sum(len(x) for x in many(docs))
        ms = (time.perf_counter() - t) * 1e3
        return n, ms

    for rep in range(a.reps + 1):
        n, ms = run()
        print(f"pass={'cold' if rep == 0 else 'warm'} threads={a.threads} ms={ms:.2f} tokens={n} "
              f"mtok_s={n / ms / 1e3:.3f} mb_s={total / ms / 1e3:.3f}")

    for target in [int(x) for x in a.depths.split(",") if x]:
        text, tokens = [], 0
        for d in docs:
            text.append(d)
            tokens += len(one(d))
            if tokens >= target:
                break
        else:
            print(f"depth={target} unreachable: the corpus holds fewer tokens")
            continue
        joined = "\n\n".join(text)
        times = []
        for _ in range(a.reps + 1):
            t = time.perf_counter()
            n = len(one(joined))
            times.append((time.perf_counter() - t) * 1e3)
        warm = min(times[1:])
        size = len(joined.encode("utf-8"))
        print(f"depth={target} bytes={size} tokens={n} cold_ms={times[0]:.2f} warm_min_ms={warm:.2f} "
              f"warm_mb_s={size / warm / 1e3:.3f}")

    if a.check:
        ours = read_ids(a.check)
        theirs = [one(d) for d in docs[: len(ours)]]
        same = sum(1 for x, y in zip(ours, theirs) if x == y)
        print(f"check docs={len(ours)} equal={same}")
        for i, (x, y) in enumerate(zip(ours, theirs)):
            if x != y:
                at = next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), min(len(x), len(y)))
                print(f"check first_mismatch doc={i} at={at} ours={x[at:at + 4]} theirs={y[at:at + 4]}")
                break


if __name__ == "__main__":
    sys.exit(main())
