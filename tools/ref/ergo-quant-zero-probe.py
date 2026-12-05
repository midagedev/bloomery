#!/usr/bin/env python3
"""Where the zero-scale blocks of one routed stack of the 1.8 bpw file sit, and what the MXFP4 source holds under them.

  python3 -I tools/ref/ergo-quant-zero-probe.py NAME [IN_FIRST_SHARD] [OUT_DIR]

Reads the whole stack (numpy), lists the 256-weight blocks whose f16 scale is 0 by expert and by block column, and for each
such block the eight MXFP4 blocks of the input that it quantized: a block the input holds as all +-0 may legitimately have a
zero scale; a block with nonzero input under a zero scale is the quantizer's. Read-only. Run on the box.
"""
import glob, importlib.util, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("v", os.path.join(HERE, "ergo-quant-verify.py"))
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)

name = sys.argv[1]
first_in = sys.argv[2] if len(sys.argv) > 2 else "/models/Ergo-MXFP4-GGUF/Amazon-Ergo-MXFP4-00001-of-00013.gguf"
out = sys.argv[3] if len(sys.argv) > 3 else "/models/Ergo-1.8bpw-GGUF"


def find(paths, name):
    for p in paths:
        tensors, data, _ = v.header(p)
        for n, d, ty, off in tensors:
            if n == name:
                return p, data + off, d, ty
    raise SystemExit(f"{name}: not in {paths[0]}...")


pi, ai, di, ti = find(v.shards(first_in), name)
po, ao, do, to = find(sorted(glob.glob(os.path.join(out, "*-of-*.gguf"))), name)
assert di == do, (di, do)
nm, bs, ts = v.TYPES[to]
assert bs == 256 and v.TYPES[ti][0] == "MXFP4", (v.TYPES[to], v.TYPES[ti])
ne0, ne1, ne2 = di
per_row = ne0 // 256
per_expert = per_row * ne1
nblk = per_row * ne1 * ne2
print(f"{name}: {nm}, dims {di}, {nblk} blocks of 256 ({per_row} a row, {per_expert} an expert)")

q = np.memmap(po, dtype=np.uint8, mode="r", offset=ao, shape=(nblk, ts))
d = q[:, :2].copy().view("<f2").reshape(-1)
zero = d == 0
nz = int(zero.sum())
print(f"zero-scale blocks: {nz} of {nblk} = {100.0 * nz / nblk:.3f} %; non-finite {int((~np.isfinite(d)).sum())}")
by_e = zero.reshape(ne2, per_expert).sum(axis=1)
hot = np.nonzero(by_e)[0]
print(f"experts holding any: {len(hot)} of {ne2}; full (every block zero): {int((by_e == per_expert).sum())}; "
      f"max in one expert {int(by_e.max())}")
print("per expert (id:count) top 12:", [(int(e), int(by_e[e])) for e in np.argsort(-by_e)[:12] if by_e[e]])
by_c = zero.reshape(-1, per_row).sum(axis=0)
print(f"by block column ({per_row}): zero in {int((by_c > 0).sum())} columns; top:", [(int(c), int(by_c[c])) for c in np.argsort(-by_c)[:8] if by_c[c]])
payload = q[:, 2:][zero]
print("payload of zero-scale blocks: all-zero bytes", int((payload.max(axis=1) == 0).sum()) if nz else 0, "of", nz,
      "; distinct heads", len({bytes(r[:8]) for r in payload[:4000]}) if nz else 0, "of", min(nz, 4000))

# the input under the zero-scale blocks: MXFP4 17-byte blocks, 8 a 256-block (a byte of E8M0 scale, 16 bytes of nibbles)
m = np.memmap(pi, dtype=np.uint8, mode="r", offset=ai, shape=(nblk * 8, 17))
idx = np.nonzero(zero)[0]
sample = idx[:: max(1, len(idx) // 3000)] if nz else idx
allzero = nonzero_in = 0
scales_seen = {}
for b in sample:
    blk = m[b * 8:(b + 1) * 8]
    nib = blk[:, 1:]
    # a nibble is +-0 when its low three bits are 0
    nzero = bool(((nib & 0x07) == 0).all() & ((nib >> 4 & 0x07) == 0).all())
    if nzero:
        allzero += 1
    else:
        nonzero_in += 1
        sc = int(blk[:, 0].max())
        scales_seen[sc] = scales_seen.get(sc, 0) + 1
print(f"sampled {len(sample)} zero-scale blocks: input all +-0 in {allzero}; input has a nonzero value in {nonzero_in}")
if scales_seen:
    print("max E8M0 byte of the nonzero-input cases (value 2^(e-127)):", sorted(scales_seen.items())[:12])
# the same on the other blocks: how often is a nonzero-scale block's input small
ok = np.nonzero(~zero)[0][:: max(1, (nblk - nz) // 3000)]
ee = np.array([int(m[b * 8:(b + 1) * 8, 0].max()) for b in ok])
print(f"nonzero-scale blocks, max E8M0 byte of the input: min {ee.min()} p1 {int(np.percentile(ee, 1))} median {int(np.median(ee))}")
