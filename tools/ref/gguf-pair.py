#!/usr/bin/env python3
"""Two GGUF files of one model against each other: their headers, their routed experts, and two dumps of one id list.
    gguf-pair.py keys   A B
    gguf-pair.py stack  A B --layer L --gguf-py DIR [--experts LIST] [--imatrix IM] [--sim N] [--seed S]
    gguf-pair.py moe    DUMP A --gguf-py DIR --steps LIST --layers LIST [--other B] [--imatrix IM]
    gguf-pair.py logits DUMP_A DUMP_B [--from S] [--top K]
    gguf-pair.py --self-test
A and B are sets named by a first shard (`-00001-of-000NN.gguf`; a file without `split.count` is one file); each shard's header is
read by this script (no bloomery code), and tensor bytes are decoded by gguf-py (`--gguf-py DIR`, a llama.cpp tree's `gguf-py`): an
implementation independent of the engine's dequant and dots.

keys    every key of the two sets (split.* aside): only in A, only in B, another value (a scalar printed, an array by its length and the
        sha1 of its bytes); the tensor names (the same set or not), their dims (equal or not), and each (A type -> B type) counted. The
        keys the engine reads to build the forward pass (the architecture's hyperparameters, the tokenizer, the template) differ in a
        file that answers otherwise only through one of these lines.
stack   layer L's routed up and down stacks (`blk.L.ffn_up_exps.weight`, `blk.L.ffn_down_exps.weight`, one matrix an expert), expert by
        expert (LIST: ids `0,5,9`, `a-b`, or `top:K`/`low:K` — the K experts the imatrix counts most/least — default `top:4`), B against
        A decoded in f32: rel = ||B - A|| / ||A|| over the matrix and the cosine. With `--imatrix` (the importance file of B's
        quantization, llama-imatrix's layout: `NAME.in_sum2` [ne0, experts] and `NAME.counts`), the weighted error
        werr = sum_j w_j sum_i (B - A)_ij^2 / sum_j w_j sum_i A_ij^2, w_j the mean square of input column j for that expert: the expected
        relative error of the product for inputs of that diagonal covariance. With `--sim N` (needs --imatrix), N inputs drawn from
        N(0, diag(w_up)) go through up, the squared ReLU, down and the per-expert output norm (Ergo's routed form; the gain row of
        `blk.L.ffn_post_exp_norm.weight`, the epsilon of `<arch>.attention.layer_norm_rms_epsilon`) on each file, and the outputs'
        relative distance and cosine are printed (median over the inputs). Ergo's form only: another architecture is refused by name.
moe     a dump of `generate_ergo --dump` (its `dump.json` names the file it ran) at the given steps and routed layers: the step's routed
        sum (host.f32 + card.f32) against a recompute from the step's own normed row, picks and weights with A's stacks and gains,
        sum_k w_k g_e (y_k / sqrt(mean(y_k^2) + eps)), y_k = down_e relu(up_e x)^2 — the engine's rows on A by an independent decode.
        With `--other B` also the recompute on B's stacks from the same inputs and picks: the local error B's experts make where A's
        engine stood; per pick its weight, B's normed row's distance from A's and, with `--imatrix` (B's), the expert's hits and the
        share of the down's input energy (relu(up x)^2 on A) on the columns whose importance is exactly zero.
logits  two dumps fed the same ids: per step KL(A||B) of the softmax of the logits (nats), whether the argmax agrees, and the overlap of
        the top K (default 10); the steps from S (default 0) summarised (mean, median, max KL; top-1 agreement), then per layer the taps'
        (each layer's output) and ffn_out's relative distance ||B - A|| / ||A|| over those steps (median, max) and at the last step.
Exit: 0 printed; 2 a malformed input, refused by name.
"""
import argparse, hashlib, json, math, mmap, os, re, struct, sys

# ---- GGUF headers ----

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
# type id: (name, values a block, bytes a block) for the types these files hold; another type is refused by name where it is read
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34), 16: ("IQ2_XXS", 256, 66), 19: ("IQ1_S", 256, 50), 30: ("BF16", 1, 2),
         39: ("MXFP4", 32, 17), 12: ("Q4_K", 256, 144), 14: ("Q6_K", 256, 210), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
         13: ("Q5_K", 256, 176), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 20: ("IQ4_NL", 32, 18), 22: ("IQ2_S", 256, 82),
         23: ("IQ4_XS", 256, 136), 29: ("IQ1_M", 256, 56), 21: ("IQ3_S", 256, 110)}


class Bad(Exception):
    pass


def rd(f, fmt):
    n = struct.calcsize("<" + fmt)
    b = f.read(n)
    if len(b) != n:
        raise Bad(f"{f.name}: the header ends early")
    return struct.unpack("<" + fmt, b)


def rstr(f):
    (n,) = rd(f, "Q")
    return f.read(n).decode("utf-8", "replace")


def value(f, t):
    """A key's value: a scalar, a str, or a list; arrays keep their raw element list (numbers, strs)."""
    if t in SCALAR:
        return rd(f, SCALAR[t])[0]
    if t == 8:
        return rstr(f)
    if t == 9:
        (et,) = rd(f, "I")
        (n,) = rd(f, "Q")
        if et in SCALAR:
            fmt = SCALAR[et]
            return list(struct.unpack("<" + fmt * n, f.read(struct.calcsize("<" + fmt) * n)))
        return [value(f, et) for _ in range(n)]
    raise Bad(f"{f.name}: key value type {t}")


class Shard:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                raise Bad(f"{path}: not a GGUF file")
            ver, nt, nkv = rd(f, "IQQ")
            self.kv = {}
            for _ in range(nkv):
                k = rstr(f)
                (t,) = rd(f, "I")
                self.kv[k] = value(f, t)
            align = self.kv.get("general.alignment", 32)
            self.tensors = []
            for _ in range(nt):
                name = rstr(f)
                (nd,) = rd(f, "I")
                dims = list(rd(f, "Q" * nd))
                ty, off = rd(f, "IQ")
                self.tensors.append((name, ty, dims, off))
            pos = f.tell()
            self.start = (pos + align - 1) // align * align


def shard_paths(first):
    m = re.match(r"^(.*)-00001-of-(\d{5})\.gguf$", first)
    s = Shard(first)
    count = s.kv.get("split.count", 1)
    if count <= 1:
        return [first], [s]
    if not m:
        raise Bad(f"{first}: split.count {count} but the name is not a first shard (-00001-of-NNNNN.gguf)")
    paths = [f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf" for i in range(1, count + 1)]
    return paths, [s] + [Shard(p) for p in paths[1:]]


class Set:
    def __init__(self, first):
        self.first = first
        self.paths, self.shards = shard_paths(first)
        self.kv = {}
        for s in self.shards:
            for k, v in s.kv.items():
                if not k.startswith("split."):
                    self.kv.setdefault(k, v)
        self.t = {}
        for s in self.shards:
            for name, ty, dims, off in s.tensors:
                self.t[name] = (s, ty, dims, off)
        self.maps = {}
        self.arch = self.kv.get("general.architecture", "?")

    def nbytes(self, name):
        s, ty, dims, off = self.t[name]
        if ty not in TYPES:
            raise Bad(f"{self.first}: {name} is of type {ty}, which this script does not size")
        _, blk, bb = TYPES[ty]
        n = 1
        for d in dims:
            n *= d
        return n // blk * bb

    def raw(self, name, lo, hi):
        """Bytes lo..hi of tensor `name`'s data, a memoryview of the shard's mapping."""
        if name not in self.t:
            raise Bad(f"{self.first}: no tensor {name}")
        s, ty, dims, off = self.t[name]
        mm = self.maps.get(s.path)
        if mm is None:
            fh = open(s.path, "rb")
            mm = self.maps[s.path] = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        base = s.start + off
        return memoryview(mm)[base + lo:base + hi]


# ---- keys ----

def show(v):
    if isinstance(v, list):
        h = hashlib.sha1(repr(v).encode()).hexdigest()[:12]
        return f"[{len(v)} values, sha1 {h}]"
    if isinstance(v, str) and len(v) > 80:
        return f"str of {len(v)} chars, sha1 {hashlib.sha1(v.encode()).hexdigest()[:12]}"
    return repr(v)


def cmd_keys(a):
    A, B = Set(a.a), Set(a.b)
    ka, kb = A.kv, B.kv
    print(f"keys: A {len(ka)}, B {len(kb)} (split.* aside); A {len(A.shards)} shard(s), B {len(B.shards)}")
    for k in sorted(set(ka) - set(kb)):
        print(f"  only in A: {k} = {show(ka[k])}")
    for k in sorted(set(kb) - set(ka)):
        print(f"  only in B: {k} = {show(kb[k])}")
    diff = [k for k in sorted(set(ka) & set(kb)) if ka[k] != kb[k]]
    for k in diff:
        print(f"  another value: {k}: A {show(ka[k])} | B {show(kb[k])}")
    same = len(set(ka) & set(kb)) - len(diff)
    print(f"keys equal: {same}; another value: {len(diff)}; only in A: {len(set(ka) - set(kb))}; only in B: {len(set(kb) - set(ka))}")
    na, nb = set(A.t), set(B.t)
    print(f"tensors: A {len(na)}, B {len(nb)}; only in A {len(na - nb)}, only in B {len(nb - na)}")
    for n in sorted(na ^ nb)[:20]:
        print(f"  only in {'A' if n in na else 'B'}: {n}")
    dims = [n for n in sorted(na & nb) if A.t[n][2] != B.t[n][2]]
    for n in dims[:20]:
        print(f"  dims differ: {n}: A {A.t[n][2]} B {B.t[n][2]}")
    trans = {}
    for n in na & nb:
        k = (TYPES.get(A.t[n][1], (str(A.t[n][1]),))[0], TYPES.get(B.t[n][1], (str(B.t[n][1]),))[0])
        trans[k] = trans.get(k, 0) + 1
    print(f"dims differ: {len(dims)}; types A -> B: " + ", ".join(f"{x}->{y} {c}" for (x, y), c in sorted(trans.items())))
    return 0


# ---- gguf-py decode ----

def gguf_py(d):
    sys.path.insert(0, d)
    try:
        from gguf import quants  # noqa
        from gguf.constants import GGMLQuantizationType  # noqa
    except Exception as e:  # a tree without gguf-py, or one missing its imports
        raise Bad(f"--gguf-py {d}: gguf-py does not import: {e}")
    return quants, GGMLQuantizationType


class Decoder:
    def __init__(self, d):
        import numpy as np
        self.np = np
        self.q, self.T = gguf_py(d)

    def rows(self, S, name, r0, r1):
        """Rows r0..r1 of tensor `name` (rows of ne0 = dims[0] values, the experts' rows back to back) as f32 [r1-r0, ne0]."""
        np = self.np
        s, ty, dims, off = S.t[name]
        if ty not in TYPES:
            raise Bad(f"{S.first}: {name} is of type {ty}")
        tname, blk, bb = TYPES[ty]
        ne0 = dims[0]
        rb = ne0 // blk * bb
        buf = np.frombuffer(S.raw(name, r0 * rb, r1 * rb), dtype=np.uint8).reshape(r1 - r0, rb)
        if tname == "F32":
            return buf.view(np.float32).reshape(r1 - r0, ne0).copy()
        return self.q.dequantize(buf, self.T(ty)).astype(np.float32).reshape(r1 - r0, ne0)

    def vec(self, S, name):
        s, ty, dims, off = S.t[name]
        n = 1
        for d in dims:
            n *= d
        return self.rows(S, name, 0, n // dims[0]).reshape(-1)


def expert(dec, S, name, e):
    s, ty, dims, off = S.t[name]
    if len(dims) != 3:
        raise Bad(f"{S.first}: {name} has dims {dims}, not a stack [ne0, ne1, experts]")
    ne1 = dims[1]
    return dec.rows(S, name, e * ne1, (e + 1) * ne1)


def ergo_only(*sets):
    for S in sets:
        if S.arch != "ergo":
            raise Bad(f"{S.first}: architecture {S.arch!r}; the routed form this subcommand computes is Ergo's (relu^2, per-expert norm)")


class Imatrix:
    def __init__(self, path):
        import numpy as np
        self.S = Set(path)
        self.np = np

    def of(self, name):
        np = self.np
        k2, kc = name + ".in_sum2", name + ".counts"
        if k2 not in self.S.t or kc not in self.S.t:
            raise Bad(f"{self.S.first}: no {k2} and {kc}")
        s, ty, dims, off = self.S.t[k2]
        if ty != 0:
            raise Bad(f"{self.S.first}: {k2} is not F32")
        n = dims[0] * (dims[1] if len(dims) > 1 else 1)
        sums = np.frombuffer(self.S.raw(k2, 0, 4 * n), dtype=np.float32).reshape(-1, dims[0])
        s, ty, cdims, off = self.S.t[kc]
        nc = cdims[0] * (cdims[1] if len(cdims) > 1 else 1)
        counts = np.frombuffer(self.S.raw(kc, 0, 4 * nc), dtype=np.float32)
        return sums, counts


def pick(spec, counts, n_exp):
    if spec.startswith("top:") or spec.startswith("low:"):
        if counts is None:
            raise Bad(f"--experts {spec} needs --imatrix")
        k = int(spec[4:])
        order = sorted(range(n_exp), key=lambda e: -counts[e] if spec.startswith("top:") else counts[e])
        return order[:k]
    out = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = map(int, part.split("-"))
            out += range(lo, hi + 1)
        else:
            out.append(int(part))
    return out


def rel(a, b):
    """||b - a|| / ||a||, summed in f64 (an f32 dot over 3e7 values drifts by whole percent)."""
    np = __import__("numpy")
    a64, b64 = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    na = math.sqrt(float(a64 @ a64))
    d = b64 - a64
    return math.sqrt(float(d @ d)) / na if na > 0 else float("nan")


def cos(a, b):
    np = __import__("numpy")
    a64, b64 = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    d = math.sqrt(float(a64 @ a64) * float(b64 @ b64))
    return float(a64 @ b64) / d if d > 0 else float("nan")


def eps_of(S):
    k = f"{S.arch}.attention.layer_norm_rms_epsilon"
    if k not in S.kv:
        raise Bad(f"{S.first}: no {k}")
    return float(S.kv[k])


def post_norm(np, y, g, eps):
    return y / np.sqrt(np.mean(y.astype(np.float64) ** 2, axis=-1, keepdims=True) + eps).astype(np.float32) * g


def cmd_stack(a):
    import numpy as np
    A, B = Set(a.a), Set(a.b)
    dec = Decoder(a.gguf_py)
    up, down = f"blk.{a.layer}.ffn_up_exps.weight", f"blk.{a.layer}.ffn_down_exps.weight"
    for n in (up, down):
        for S in (A, B):
            if n not in S.t:
                raise Bad(f"{S.first}: no {n}")
        if A.t[n][2] != B.t[n][2]:
            raise Bad(f"{n}: dims {A.t[n][2]} in A, {B.t[n][2]} in B")
    n_exp = A.t[up][2][2]
    im = Imatrix(a.imatrix) if a.imatrix else None
    wu = wd = cu = None
    if im:
        wu, cu = im.of(up)
        wd, cd = im.of(down)
    if a.sim:
        if not im:
            raise Bad("--sim needs --imatrix")
        ergo_only(A, B)
        eps = eps_of(A)
        gains = dec.vec(A, f"blk.{a.layer}.ffn_post_exp_norm.weight").reshape(n_exp, -1)
    ta = lambda n: TYPES[A.t[n][1]][0]
    tb = lambda n: TYPES[B.t[n][1]][0]
    print(f"stack layer {a.layer}: up A {ta(up)} B {tb(up)}, down A {ta(down)} B {tb(down)}; dims up {A.t[up][2]} down {A.t[down][2]}")
    rng = np.random.default_rng(a.seed)
    agg = {}
    for e in pick(a.experts, cu, n_exp):
        line = [f"expert {e:3d}"]
        mats = {}
        for tag, n, w, c in (("up", up, wu, cu), ("down", down, wd, cu)):
            xa, xb = expert(dec, A, n, e), expert(dec, B, n, e)
            mats[tag] = (xa, xb)
            r, cs = rel(xa, xb), cos(xa, xb)
            line.append(f"{tag} rel {r:.4f} cos {cs:.4f}")
            agg.setdefault(f"{tag}_rel", []).append(r)
            if w is not None:
                cnt = float(c[e]) if c is not None else 0.0
                if cnt > 0:
                    wj = w[e] / cnt
                    d2 = ((xb - xa).astype(np.float64) ** 2).sum(axis=0)
                    a2 = (xa.astype(np.float64) ** 2).sum(axis=0)
                    werr = math.sqrt(float((wj * d2).sum() / (wj * a2).sum()))
                    line.append(f"werr {werr:.4f}")
                    agg.setdefault(f"{tag}_werr", []).append(werr)
                    # the input columns the importance never saw (w_j = 0): the quantizer weighs their error by 0
                    z = wj == 0
                    zf = float(z.mean())
                    zrel = math.sqrt(float(d2[z].sum() / a2[z].sum())) if z.any() and a2[z].sum() > 0 else float("nan")
                    nz = ~z
                    nzrel = math.sqrt(float(d2[nz].sum() / a2[nz].sum())) if nz.any() else float("nan")
                    line.append(f"zero-w cols {zf:.3f} rel there {zrel:.3f} elsewhere {nzrel:.3f}")
                    agg.setdefault(f"{tag}_zero_cols", []).append(zf)
                else:
                    line.append("werr - (0 hits)")
        if im is not None:
            line.append(f"hits {int(cu[e])}")
        if a.sim and cu[e] > 0:
            sd = np.sqrt(wu[e] / cu[e]).astype(np.float32)
            x = rng.standard_normal((a.sim, sd.size), dtype=np.float32) * sd
            outs = []
            for side in (0, 1):
                U, D = mats["up"][side], mats["down"][side]
                h = x @ U.T
                r2 = np.maximum(h, 0) ** 2
                y = r2 @ D.T
                outs.append(post_norm(np, y, gains[e], eps))
            rs = sorted(rel(outs[0][i], outs[1][i]) for i in range(a.sim))
            cs = sorted(cos(outs[0][i], outs[1][i]) for i in range(a.sim))
            line.append(f"| out rel {rs[len(rs) // 2]:.4f} cos {cs[len(cs) // 2]:.4f} (median of {a.sim})")
            agg.setdefault("out_rel", []).append(rs[len(rs) // 2])
            agg.setdefault("out_cos", []).append(cs[len(cs) // 2])
        print("  " + " ".join(line), flush=True)
    print("summary " + " ".join(f"{k}={sum(v) / len(v):.4f}" for k, v in sorted(agg.items())))
    return 0


# ---- dumps ----

class Dump:
    FILES = {"logits": "f32", "taps": "f32", "ffn_in": "f32", "ffn_out": "f32", "normed": "f32", "host": "f32", "card": "f32",
             "shared": "f32", "ids": "u32", "weights": "f32", "probs": "f32", "rlogits": "f32"}

    def __init__(self, d):
        import numpy as np
        self.np = np
        self.dir = d
        p = os.path.join(d, "dump.json")
        if not os.path.exists(p):
            raise Bad(f"{d}: no dump.json (an unfinished or missing dump)")
        self.m = json.load(open(p))
        self.steps, self.vocab, self.hidden, self.layers = (self.m[k] for k in ("steps", "vocab", "hidden", "layers"))
        self.n_used, self.n_expert = self.m["n_used"], self.m["n_expert"]
        self.width = {"logits": self.vocab, "taps": self.layers * self.hidden, "ids": self.layers * self.n_used,
                      "weights": self.layers * self.n_used, "probs": self.layers * self.n_expert,
                      "rlogits": self.layers * self.n_expert}
        for k in ("ffn_in", "ffn_out", "normed", "host", "card", "shared"):
            self.width[k] = self.layers * self.hidden
        for k, w in self.width.items():
            p = os.path.join(d, f"{k}.{self.FILES[k]}")
            if os.path.getsize(p) != 4 * w * self.steps:
                raise Bad(f"{p}: {os.path.getsize(p)} bytes, {self.steps} steps of {w} values want {4 * w * self.steps}")

    def get(self, k):
        dt = self.np.uint32 if self.FILES[k] == "u32" else self.np.float32
        a = self.np.memmap(os.path.join(self.dir, f"{k}.{self.FILES[k]}"), dtype=dt, mode="r")
        if k == "logits":
            return a.reshape(self.steps, self.vocab)
        if k in ("ids", "weights"):
            return a.reshape(self.steps, self.layers, self.n_used)
        if k in ("probs", "rlogits"):
            return a.reshape(self.steps, self.layers, self.n_expert)
        return a.reshape(self.steps, self.layers, self.hidden)


def steps_of(spec, n):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if part == "last":
            out.append(n - 1)
        elif "-" in part:
            lo, hi = map(int, part.split("-"))
            out += range(lo, hi + 1)
        else:
            out.append(int(part))
    for s in out:
        if not 0 <= s < n:
            raise Bad(f"step {s} outside the dump's {n}")
    return out


def pick_rows(np, dec, cache, S, layer, e, x, g, eps):
    """One pick's rows on file S: (the down's input relu(up x)^2, the normed down row g * y / rms(y))."""
    key = (S.first, layer, e)
    if key not in cache:
        cache[key] = (expert(dec, S, f"blk.{layer}.ffn_up_exps.weight", e), expert(dec, S, f"blk.{layer}.ffn_down_exps.weight", e))
    U, D = cache[key]
    r = np.maximum(U @ x, 0) ** 2
    return r, post_norm(np, D @ r, g, eps)


def cmd_moe(a):
    import numpy as np
    D = Dump(a.dump)
    A = Set(a.gguf)
    B = Set(a.other) if a.other else None
    ergo_only(*(s for s in (A, B) if s))
    dec = Decoder(a.gguf_py)
    im = Imatrix(a.imatrix) if a.imatrix else None
    eps = eps_of(A)
    routed = D.m["routed"]
    normed, ids, wts, host, card = D.get("normed"), D.get("ids"), D.get("weights"), D.get("host"), D.get("card")
    print(f"moe: dump {a.dump} ({D.m['file']}, {D.steps} steps) recomputed on A {a.gguf}" + (f" and B {a.other}" if B else ""))
    if os.path.realpath(D.m["file"]) != os.path.realpath(a.gguf):
        print(f"  note: the dump ran {D.m['file']}, A is {a.gguf}")
    tot = {}
    for layer in steps_of(a.layers, D.layers):
        if not routed[layer]:
            print(f"  layer {layer}: dense, no routed sum")
            continue
        cache = {}
        n_exp = A.t[f"blk.{layer}.ffn_up_exps.weight"][2][2]
        ga = dec.vec(A, f"blk.{layer}.ffn_post_exp_norm.weight").reshape(n_exp, -1)
        gb = dec.vec(B, f"blk.{layer}.ffn_post_exp_norm.weight").reshape(n_exp, -1) if B else None
        if im:
            wd, cnt = im.of(f"blk.{layer}.ffn_down_exps.weight")
        for s in steps_of(a.steps, D.steps):
            x = np.array(normed[s, layer], dtype=np.float32)
            got = np.array(host[s, layer]) + np.array(card[s, layer])
            sa = np.zeros_like(x, dtype=np.float64)
            sb = np.zeros_like(x, dtype=np.float64)
            per = []
            for e, we in zip(map(int, ids[s, layer]), wts[s, layer]):
                ra, na = pick_rows(np, dec, cache, A, layer, e, x, ga[e], eps)
                sa += we * na
                item = f"e{e} w{we:.3f}"
                if B:
                    rb, nb = pick_rows(np, dec, cache, B, layer, e, x, gb[e], eps)
                    sb += we * nb
                    item += f" rel {rel(na, nb):.2f}"
                if im:
                    zero = wd[e] == 0
                    en = float((ra.astype(np.float64) ** 2).sum())
                    zfrac = float((ra[zero].astype(np.float64) ** 2).sum()) / en if en > 0 else float("nan")
                    item += f" hits {int(cnt[e])} zero-w energy {zfrac:.2f}"
                per.append(item)
            sa, sb = sa.astype(np.float32), sb.astype(np.float32)
            line = f"  layer {layer:2d} step {s:3d}: engine vs A-recompute rel {rel(sa, got):.3e} cos {cos(sa, got):.6f}"
            tot.setdefault("engine", []).append(rel(sa, got))
            if B:
                line += f" | B vs A on these inputs: rel {rel(sa, sb):.4f} cos {cos(sa, sb):.4f}"
                tot.setdefault("local", []).append(rel(sa, sb))
            print(line, flush=True)
            print("      picks: " + "; ".join(per), flush=True)
    print("summary " + " ".join(f"{k}: mean {sum(v) / len(v):.4f} max {max(v):.4f}" for k, v in tot.items()))
    return 0


def cmd_logits(a):
    import numpy as np
    A, B = Dump(a.a), Dump(a.b)
    n = min(len(A.m["ids"]), len(B.m["ids"]))
    first = next((i for i in range(n) if A.m["ids"][i] != B.m["ids"][i]), n)
    if first <= a.start:
        raise Bad(f"the dumps were fed other ids (first difference at step {first}; {len(A.m['ids'])} and {len(B.m['ids'])} ids)")
    # a step's rows read every id up to its own: the common prefix compares (a greedy tail the two runs chose apart does not)
    steps = first
    for k in ("vocab", "hidden", "layers"):
        if A.m[k] != B.m[k]:
            raise Bad(f"{k}: {A.m[k]} and {B.m[k]}")
    la, lb = A.get("logits"), B.get("logits")
    if any(not 0 <= i < A.vocab for i in A.m["ids"]):
        raise Bad(f"{a.a}: an id past the vocabulary of {A.vocab}")
    k = a.top
    kls, agree, overlap = [], [], []
    print(f"logits: A {A.m['file']} | B {B.m['file']} | {steps} common steps of {A.steps} and {B.steps}, vocab {A.vocab}")
    for s in range(steps):
        xa = la[s].astype(np.float64)
        xb = lb[s].astype(np.float64)
        pa = xa - xa.max()
        pa = pa - math.log(np.exp(pa).sum())
        pb = xb - xb.max()
        pb = pb - math.log(np.exp(pb).sum())
        kl = float((np.exp(pa) * (pa - pb)).sum())
        ta, tb = np.argsort(-xa)[:k], np.argsort(-xb)[:k]
        ov = len(set(ta.tolist()) & set(tb.tolist()))
        nxt = A.m["ids"][s + 1] if s + 1 < steps else None
        rank = lambda p, t: int((p > p[t]).sum()) if t is not None else -1
        print(f"  step {s:3d} id {A.m['ids'][s]:6d}: KL {kl:.4f} top1 A {int(ta[0])} B {int(tb[0])} {'=' if ta[0] == tb[0] else 'x'} "
              f"top{k} overlap {ov}" + (f" | next id {nxt}: rank A {rank(xa, nxt)} B {rank(xb, nxt)}, p A {math.exp(pa[nxt]):.3f} "
                                       f"B {math.exp(pb[nxt]):.3f}" if nxt is not None else ""))
        if s >= a.start:
            kls.append(kl)
            agree.append(ta[0] == tb[0])
            overlap.append(ov)
    srt = sorted(kls)
    print(f"summary steps {a.start}..{steps - 1}: KL mean {sum(kls) / len(kls):.4f} median {srt[len(srt) // 2]:.4f} max {srt[-1]:.4f}; "
          f"top1 agree {sum(agree)}/{len(agree)}; top{k} overlap mean {sum(overlap) / len(overlap):.2f}")
    ta_, tb_ = A.get("taps"), B.get("taps")
    fa, fb = A.get("ffn_out"), B.get("ffn_out")
    print("per layer (steps from the summary's first): taps rel median/max, at the last step; ffn_out rel median; taps cos at the last step")
    for layer in range(A.layers):
        rt = sorted(rel(np.array(ta_[s, layer]), np.array(tb_[s, layer])) for s in range(a.start, steps))
        rf = sorted(rel(np.array(fa[s, layer]), np.array(fb[s, layer])) for s in range(a.start, steps))
        last = steps - 1
        print(f"  layer {layer:2d}: taps rel {rt[len(rt) // 2]:.4f} / {rt[-1]:.4f}, last {rel(np.array(ta_[last, layer]), np.array(tb_[last, layer])):.4f}"
              f"; ffn_out rel {rf[len(rf) // 2]:.4f}; cos last {cos(np.array(ta_[last, layer]), np.array(tb_[last, layer])):.4f}")
    return 0


# ---- self-test ----

def self_test():
    import tempfile
    import numpy as np
    bad = 0

    def check(name, ok):
        nonlocal bad
        print(f"self-test {name}: {'ok' if ok else 'FAIL'}")
        bad += not ok

    def kvs(pairs):
        b = b""
        for k, t, v in pairs:
            b += struct.pack("<Q", len(k)) + k.encode() + struct.pack("<I", t)
            if t == 8:
                b += struct.pack("<Q", len(v)) + v.encode()
            elif t == 9:
                b += struct.pack("<IQ", 4, len(v)) + struct.pack("<" + "I" * len(v), *v)
            else:
                b += struct.pack("<" + SCALAR[t], v)
        return b

    def write(path, pairs, tensors):
        head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(pairs)) + kvs(pairs)
        off, data = 0, b""
        for name, ty, dims, blob in tensors:
            head += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims)
            head += struct.pack("<IQ", ty, off)
            data += blob + b"\0" * ((-len(blob)) % 32)
            off = len(data)
        pad = (-len(head)) % 32
        open(path, "wb").write(head + b"\0" * pad + data)

    with tempfile.TemporaryDirectory() as d:
        f32 = lambda v: np.asarray(v, dtype=np.float32).tobytes()
        a, b = os.path.join(d, "a.gguf"), os.path.join(d, "b.gguf")
        write(a, [("general.architecture", 8, "ergo"), ("ergo.block_count", 4, 2), ("tok", 9, [1, 2, 3])],
              [("x.weight", 0, [4], f32([1, 2, 3, 4])), ("y.weight", 0, [2], f32([5, 6]))])
        write(b, [("general.architecture", 8, "ergo"), ("ergo.block_count", 4, 3), ("tok", 9, [1, 2, 3]), ("general.file_type", 4, 7)],
              [("x.weight", 0, [4], f32([1, 2, 3, 5])), ("y.weight", 1, [2], b"\0" * 4)])
        A, B = Set(a), Set(b)
        check("keys are read", A.kv["ergo.block_count"] == 2 and B.kv["tok"] == [1, 2, 3])
        check("a tensor's bytes are read at its offset",
              np.frombuffer(B.raw("x.weight", 0, 16), dtype=np.float32).tolist() == [1, 2, 3, 5])
        import io, contextlib
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cmd_keys(argparse.Namespace(a=a, b=b))
        t = out.getvalue()
        check("keys: another value named", "another value: ergo.block_count: A 2 | B 3" in t)
        check("keys: a key only in B named", "only in B: general.file_type = 7" in t)
        check("keys: the type change counted", "F32->F16 1" in t and "F32->F32 1" in t)
        # a dump of 2 steps, 2 layers, hidden 3, vocab 4, n_used 1, n_expert 2
        def dump(dd, logits, taps, ids=(1, 2)):
            os.makedirs(dd)
            m = {"file": "f", "steps": 2, "vocab": 4, "hidden": 3, "layers": 2, "n_used": 1, "n_expert": 2, "routed": [False, True],
                 "ids": list(ids)}
            for k in Dump.FILES:
                w = {"logits": 4, "ids": 2, "weights": 2, "probs": 4, "rlogits": 4}.get(k, 6)
                arr = {"logits": logits, "taps": taps}.get(k, np.zeros(2 * w))
                open(os.path.join(dd, f"{k}.{Dump.FILES[k]}"), "wb").write(np.asarray(arr, dtype=np.float32).tobytes())
            json.dump(m, open(os.path.join(dd, "dump.json"), "w"))
        lg = [0, 1, 2, 3, 3, 2, 1, 0]
        tp = [1] * 12
        dump(os.path.join(d, "da"), lg, tp)
        dump(os.path.join(d, "db"), lg, tp)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cmd_logits(argparse.Namespace(a=os.path.join(d, "da"), b=os.path.join(d, "db"), start=0, top=2))
        t = out.getvalue()
        check("logits: equal dumps read KL 0 and full agreement", "KL mean 0.0000" in t and "top1 agree 2/2" in t)
        lg2 = [3, 2, 1, 0, 3, 2, 1, 0]
        dump(os.path.join(d, "dc"), lg2, tp)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cmd_logits(argparse.Namespace(a=os.path.join(d, "da"), b=os.path.join(d, "dc"), start=0, top=2))
        t = out.getvalue()
        p = np.exp(np.arange(4.0)); p /= p.sum()
        want = float((p * (np.log(p) - np.log(p[::-1]))).sum())
        check(f"logits: a reversed row reads KL {want:.4f} at step 0", f"step   0 id      1: KL {want:.4f}" in t and "top1 agree 1/2" in t)
        dump(os.path.join(d, "dd"), lg, tp, ids=(1, 3))
        try:
            cmd_logits(argparse.Namespace(a=os.path.join(d, "da"), b=os.path.join(d, "dd"), start=1, top=2))
            check("logits: dumps of other ids are refused", False)
        except Bad as e:
            check("logits: dumps of other ids are refused", "first difference at step 1" in str(e))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cmd_logits(argparse.Namespace(a=os.path.join(d, "da"), b=os.path.join(d, "dd"), start=0, top=2))
        check("logits: a tail fed apart is left out", "1 common steps of 2 and 2" in out.getvalue())
        os.remove(os.path.join(d, "da", "host.f32"))
        open(os.path.join(d, "da", "host.f32"), "wb").write(b"\0" * 8)
        try:
            Dump(os.path.join(d, "da"))
            check("a short dump file is refused", False)
        except Bad as e:
            check("a short dump file is refused", "host.f32" in str(e))
    print(f"self-test: {'ok' if bad == 0 else f'{bad} FAIL'}")
    return 1 if bad else 0


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keys")
    k.add_argument("a")
    k.add_argument("b")
    s = sub.add_parser("stack")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--layer", type=int, required=True)
    s.add_argument("--gguf-py", required=True)
    s.add_argument("--experts", default="top:4")
    s.add_argument("--imatrix")
    s.add_argument("--sim", type=int, default=0)
    s.add_argument("--seed", type=int, default=1)
    m = sub.add_parser("moe")
    m.add_argument("dump")
    m.add_argument("gguf")
    m.add_argument("--gguf-py", required=True)
    m.add_argument("--steps", default="last")
    m.add_argument("--layers", required=True)
    m.add_argument("--other")
    m.add_argument("--imatrix")
    lg = sub.add_parser("logits")
    lg.add_argument("a")
    lg.add_argument("b")
    lg.add_argument("--from", dest="start", type=int, default=0)
    lg.add_argument("--top", type=int, default=10)
    a = p.parse_args()
    try:
        return {"keys": cmd_keys, "stack": cmd_stack, "moe": cmd_moe, "logits": cmd_logits}[a.cmd](a)
    except Bad as e:
        print(f"gguf-pair: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
