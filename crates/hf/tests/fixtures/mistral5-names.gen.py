#!/usr/bin/env python3
"""Writes mistral5-names.tsv (and mistral5-flash-names.tsv) from a released folder's tensor table.

    python3 mistral5-names.gen.py tensors.json > mistral5-names.tsv

`tensors.json` maps each tensor name to [dtype, shape, bytes, shard], read off the four
`consolidated-0000N-of-00004.safetensors` headers of NemoChonk-Nano-95B-A7B-Preview (60,861
tensors, 63,283,851,710 bytes), or off the thirteen of NemoChonk-Flash-422B-A24B-Preview (77,432
tensors, 258,257,436,246 bytes). A line is `name<TAB>dtype<TAB>d0,d1`; a run of experts with one
dtype and shape is one line with the id written `0..512` (the first id and one past the last).
"""
import json
import re
import sys
from collections import defaultdict

table = json.load(open(sys.argv[1]))
expert = re.compile(r"^(.*\.experts\.)(\d+)(\..*)$")
runs = defaultdict(list)
plain = []
for name, (dtype, shape, _bytes, _shard) in table.items():
    m = expert.match(name)
    if m:
        runs[(m.group(1), m.group(3), dtype, tuple(shape))].append(int(m.group(2)))
    else:
        plain.append((name, dtype, shape))
lines = [(n, d, s) for n, d, s in plain]
for (head, tail, dtype, shape), ids in runs.items():
    ids.sort()
    assert ids == list(range(ids[0], ids[0] + len(ids))), (head, tail)
    lines.append((f"{head}{ids[0]}..{ids[-1] + 1}{tail}", dtype, list(shape)))
for name, dtype, shape in sorted(lines):
    print(f"{name}\t{dtype}\t{','.join(map(str, shape))}")
