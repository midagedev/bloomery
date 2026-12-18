#!/usr/bin/env python3
"""Compare two `--ids-out` files document by document: `tokbench-compare-ids.py A.ids B.ids`."""
import struct
import sys


def read_ids(path):
    out, data, at = [], open(path, "rb").read(), 0
    while at < len(data):
        (n,) = struct.unpack_from("<I", data, at)
        at += 4
        out.append(struct.unpack_from(f"<{n}I", data, at))
        at += 4 * n
    return out


a, b = read_ids(sys.argv[1]), read_ids(sys.argv[2])
same = sum(1 for x, y in zip(a, b) if x == y)
print(f"compare {sys.argv[1]} {sys.argv[2]}: docs={len(a)}/{len(b)} equal={same} tokens={sum(map(len, a))}/{sum(map(len, b))}")
for i, (x, y) in enumerate(zip(a, b)):
    if x != y:
        at = next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), min(len(x), len(y)))
        print(f"  first mismatch doc={i} at={at} a={list(x[at:at + 4])} b={list(y[at:at + 4])}")
        break
