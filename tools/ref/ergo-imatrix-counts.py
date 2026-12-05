#!/usr/bin/env python3
"""ergo-imatrix-counts.py IMATRIX.gguf — how many picks each routed expert got in an Ergo imatrix (the calibration's coverage).

Reads every `blk.L.ffn_up_exps.weight.counts` and prints, over all layers, the experts no pick reached and those under 64 picks, then the
layers with the most unreached experts. An unreached expert has a zero importance row: its stack rows are quantized without a signal.
"""
import importlib.util, os, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("v", os.path.join(here, "ergo-quant-verify.py"))
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
path = sys.argv[1]
tensors, data, _ = v.header(path)
zero_all = small_all = 0
rows = []
for n, d, ty, off in tensors:
    if n.endswith("ffn_up_exps.weight.counts"):
        c = np.fromfile(path, dtype="<f4", count=int(np.prod(d)), offset=data + off)
        z, s = int((c == 0).sum()), int((c < 64).sum())
        zero_all += z
        small_all += s
        rows.append((n.split(".")[1], z, s, int(c.min()), int(np.median(c)), int(c.max())))
print(f"{len(rows)} layers x {len(c)} experts: zero picks {zero_all}, under 64 picks {small_all}")
print("layer, zero, <64, min, median, max (most unreached first):")
for r in sorted(rows, key=lambda r: -r[1])[:8]:
    print("  ", r)
print("  layer 1:", rows[0], " layer 31:", rows[30], " layer 62:", rows[-1])
