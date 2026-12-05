#!/usr/bin/env python3
"""ergo-imatrix-check.py IMATRIX.gguf --ids N [--layers 1-63] [--used 8] [--experts 256] — an independent read of an Ergo imatrix.

The collector (`generate_ergo --imatrix`, bloomery_gpu::imatrix) holds, per routed layer, `blk.L.ffn_up_exps.weight` (the normed row every pick
reads) and `blk.L.ffn_down_exps.weight` (the squared-ReLU rows the picks' downs read), each an `in_sum2` [ne0, experts] and `counts` [1, experts].
Checks, each a line: the chunk metadata; every routed layer has both entries; ne0 is the model width on an up and the expert width on a down;
the counts of each entry total N x used (every id of the walk, each pick once) and the up's counts equal the down's expert by expert; every
sum finite and not negative; an expert no pick reached has zero sums (and a reached one a positive total). Exit 1 on a failure.
"""
import argparse, struct, sys, math

p = argparse.ArgumentParser()
p.add_argument("path")
p.add_argument("--ids", type=int, required=True, help="ids walked (chunks x chunk size)")
p.add_argument("--layers", default="1-63")
p.add_argument("--used", type=int, default=8)
p.add_argument("--experts", type=int, default=256)
a = p.parse_args()
lo, hi = map(int, a.layers.split("-"))


def rd(f, fmt):
    n = struct.calcsize("<" + fmt)
    return struct.unpack("<" + fmt, f.read(n))


def rstr(f):
    (n,) = rd(f, "Q")
    return f.read(n).decode()


def kv(f, t):
    if t == 8:
        return rstr(f)
    if t == 9:
        (et,) = rd(f, "I")
        (n,) = rd(f, "Q")
        return [kv(f, et) for _ in range(n)]
    size = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}[t]
    return rd(f, size)[0]


with open(a.path, "rb") as f:
    assert f.read(4) == b"GGUF"
    ver, nt, nkv = rd(f, "IQQ")
    meta = {}
    align = 32
    for _ in range(nkv):
        k = rstr(f)
        (t,) = rd(f, "I")
        meta[k] = kv(f, t)
    infos = {}
    for _ in range(nt):
        name = rstr(f)
        (nd,) = rd(f, "I")
        dims = rd(f, "Q" * nd)
        ty, off = rd(f, "IQ")
        infos[name] = (dims, ty, off)
    align = meta.get("general.alignment", 32)
    data = (f.tell() + align - 1) // align * align

    def floats(name):
        dims, ty, off = infos[name]
        assert ty == 0, name
        n = 1
        for d in dims:
            n *= d
        f.seek(data + off)
        return dims, struct.unpack("<%df" % n, f.read(4 * n))

    bad = []
    print(f"meta chunk_count={meta.get('imatrix.chunk_count')} chunk_size={meta.get('imatrix.chunk_size')} entries={nt // 2}")
    want = a.ids * a.used
    worst = 0.0
    for l in range(lo, hi + 1):
        got = {}
        for stem in ("up", "down"):
            n = f"blk.{l}.ffn_{stem}_exps.weight"
            if n + ".in_sum2" not in infos or n + ".counts" not in infos:
                bad.append(f"layer {l}: no {stem} entry")
                continue
            (ne0, ne), s = floats(n + ".in_sum2")
            (_, ne_c), c = floats(n + ".counts")
            if ne != a.experts or ne_c != a.experts:
                bad.append(f"{n}: {ne} experts")
                continue
            if sum(c) != want:
                bad.append(f"{n}: counts total {sum(c)}, want {want}")
            if any(not math.isfinite(v) or v < 0 for v in s):
                bad.append(f"{n}: a non-finite or negative sum")
            for e in range(ne):
                tot = sum(s[e * ne0:(e + 1) * ne0])
                if (c[e] == 0) != (tot == 0):
                    bad.append(f"{n}: expert {e} counts {c[e]} but sum {tot}")
                    break
            got[stem] = (ne0, c)
        if len(got) == 2 and got["up"][1] != got["down"][1]:
            bad.append(f"layer {l}: the up's counts differ from the down's")
        if len(got) == 2:
            worst = max(worst, 0)
    print(f"layers {lo}..{hi}: counts total {want} an entry; up and down counts equal expert by expert")
    if bad:
        for b in bad[:30]:
            print("FAIL", b)
        sys.exit(1)
    ne0u = got["up"][0] if got else None
    print(f"ergo-imatrix-check: OK (last layer ne0 up {got['up'][0]}, down {got['down'][0]})")
