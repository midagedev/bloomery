#!/usr/bin/env python3
"""llama-quantize's requantization of a fixture, for a header llama.cpp's own binary does not open.

llama.cpp's llama-quantize loads the model's hyperparameters before it quantizes, and it refuses a file whose
architecture keys are ik's (`array key not found in model: deepseek41.attention.kv_source_layers` on the V4.1
fixture). The quantization itself needs none of them: it widens a tensor's rows with ggml's own `dequantize_row_*`
and hands them to `ggml_quantize_chunk` with the tensor's importance rows, one expert at a time. This does that
through the libggml-base the binary links, and copies every other tensor's bytes and every key.

It takes the arguments tools/ref/fixture-requant.sh gives a mainline llama-quantize, so it is named in its place:

  REQUANT_FLAVOR=mainline REQUANT_QUANT=tools/ref/ggml-requant.py GGML_BASE=<dir>/libggml-base.so \\
      tools/ref/fixture-requant.sh FAMILY TAG

  ggml-requant.py --allow-requantize --keep-split [--leave-output-tensor] [--imatrix FILE] --tensor-type-file FILE
                  [--override-kv KEY=str:VALUE] SOURCE_FIRST_SHARD OUT_STEM FTYPE THREADS
  ggml-requant.py --self-test        the header copy and the refusals; it loads no library

A SOURCE not named as a shard is one whole file, and is written as OUT_STEM.gguf.

FTYPE is read by nothing here: every tensor of the source needs a rule, and a tensor without one is refused, as is an
argument this does not know. A tensor whose rule names its own type is copied bit for bit. Sources are the K-quants,
Q8_0 and F32; an NVFP4 tensor is copied alone. `fixture variant-check` holds the written set to its source either way.
"""

import ctypes
import os
import re
import struct
import sys
import tempfile
import types
from concurrent.futures import ThreadPoolExecutor

SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
# name: (ggml id, values a block, bytes a block)
TYPES = {"f32": (0, 1, 4), "f16": (1, 1, 2), "q5_1": (7, 32, 24), "q8_0": (8, 32, 34), "q2_k": (10, 256, 84), "q3_k": (11, 256, 110),
         "q4_k": (12, 256, 144), "q5_k": (13, 256, 176), "q6_k": (14, 256, 210), "iq2_xxs": (16, 256, 66),
         "iq2_xs": (17, 256, 74), "iq3_xxs": (18, 256, 98), "iq1_s": (19, 256, 50), "iq4_nl": (20, 32, 18),
         "iq3_s": (21, 256, 110), "iq2_s": (22, 256, 82), "iq4_xs": (23, 256, 136), "iq1_m": (29, 256, 56),
         "bf16": (30, 1, 2), "nvfp4": (40, 64, 36), "q1_0": (41, 128, 18), "q2_0": (42, 64, 18), "f8e4m3": (43, 1, 1)}
BY_ID = {v[0]: k for k, v in TYPES.items()}
# The values a thread takes at a time.
JOB_VALUES = 1 << 22
WIDEN = {"q2_k": "dequantize_row_q2_K", "q3_k": "dequantize_row_q3_K", "q4_k": "dequantize_row_q4_K",
         "q5_k": "dequantize_row_q5_K", "q6_k": "dequantize_row_q6_K", "q8_0": "dequantize_row_q8_0"}
# A type whose rows are one factor short of their values (a scale tensor beside them): copied, never made or widened.
COPIED = {"nvfp4"}


def die(text, rc=65):
    print(f"ggml-requant.py: {text}", file=sys.stderr)
    sys.exit(rc)


class Header:
    """One shard's header: its keys as raw records, its tensors, and where the data starts."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            self.f = f
            if f.read(4) != b"GGUF":
                raise ValueError(f"{path}: not a GGUF file")
            self.version = self.num("I")
            nt, nk = self.num("Q"), self.num("Q")
            self.keys, self.align = [], 32
            for _ in range(nk):
                at = f.tell()
                key = self.text()
                ty = self.num("I")
                if key == "general.alignment":
                    self.align = self.num("I")
                else:
                    self.skip(ty)
                end = f.tell()
                f.seek(at)
                self.keys.append((key, f.read(end - at)))
            self.tensors = []
            for _ in range(nt):
                name = self.text()
                dims = [self.num("Q") for _ in range(self.num("I"))]
                ty, off = self.num("I"), self.num("Q")
                if ty not in BY_ID:
                    raise ValueError(f"{path}: {name} has type id {ty}, which this does not know")
                self.tensors.append((name, dims, BY_ID[ty], off))
            self.data = up(f.tell(), self.align)
        del self.f

    def num(self, fmt):
        n = struct.calcsize("<" + fmt)
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError(f"{self.path}: the header ends inside a record")
        return struct.unpack("<" + fmt, b)[0]

    def text(self):
        return self.f.read(self.num("Q")).decode("utf-8")

    def skip(self, ty):
        if ty in SCALAR:
            self.f.seek(SCALAR[ty], 1)
        elif ty == 8:
            self.f.seek(self.num("Q"), 1)
        elif ty == 9:
            of, n = self.num("I"), self.num("Q")
            if of in SCALAR:
                self.f.seek(SCALAR[of] * n, 1)
            else:
                for _ in range(n):
                    self.skip(of)
        else:
            raise ValueError(f"{self.path}: value type {ty}")


def up(n, a):
    return -(-n // a) * a


def size(ty, dims):
    _, block, width = TYPES[ty]
    if dims[0] % block:
        raise ValueError(f"a row of {dims[0]} values is no whole number of {ty} blocks")
    n = dims[0] // block * width
    for d in dims[1:]:
        n *= d
    return n


def record(key, value):
    k, v = key.encode(), value.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<IQ", 8, len(v)) + v


def with_override(keys, override):
    if override is None:
        return keys
    key, _, rest = override.partition("=")
    kind, sep, value = rest.partition(":")
    if kind != "str" or not sep or "," in value:
        raise ValueError(f"--override-kv {override!r}: one KEY=str:VALUE is what this takes")
    new = record(key, value)
    if any(k == key for k, _ in keys):
        return [(k, new if k == key else r) for k, r in keys]
    return keys + [(key, new)]


def read_rules(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for ln in f.read().split():
            pat, _, ty = ln.rpartition("=")
            ty = ty.lower()
            if not (pat.startswith("^") and pat.endswith("$")) or ty not in TYPES:
                raise ValueError(f"{path}: rule {ln!r} is not ^name$=type of a known type")
            name = pat[1:-1].replace("\\", "")
            if name in out:
                raise ValueError(f"{path}: two rules for {name}")
            out[name] = ty
    return out


def read_imatrix(path):
    """{name: floats' bytes}, each value divided by the entry's call count."""
    out = {}
    if path is None:
        return out
    b = open(path, "rb").read()
    n, p = struct.unpack_from("<i", b)[0], 4
    for _ in range(n):
        ln = struct.unpack_from("<i", b, p)[0]
        name = b[p + 4:p + 4 + ln].decode()
        calls, vals = struct.unpack_from("<ii", b, p + 4 + ln)
        p += 12 + ln
        row = (ctypes.c_float * vals).from_buffer_copy(b, p)
        if calls > 1:
            for i in range(vals):
                row[i] /= calls
        out[name] = row
        p += 4 * vals
    return out


class Ggml:
    def __init__(self, path):
        self.lib = ctypes.CDLL(path)
        self.chunk = self.lib.ggml_quantize_chunk
        self.chunk.restype = ctypes.c_size_t
        i64, ptr = ctypes.c_int64, ctypes.c_void_p
        self.chunk.argtypes = [ctypes.c_int, ptr, ptr, i64, i64, i64, ptr]
        self.lib.ggml_quantize_init.argtypes = [ctypes.c_int]

    def retype(self, raw, frm, to, rows, width, weights):
        """`rows` rows of one matrix, `raw` in `frm`, in `to`."""
        n = rows * width
        wide = (ctypes.c_float * n)()
        if frm == "f32":
            ctypes.memmove(wide, raw, len(raw))
        else:
            fn = getattr(self.lib, WIDEN[frm])
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
            fn.restype = None
            fn(raw, wide, n)
        want = size(to, [width, rows])
        out = ctypes.create_string_buffer(want)
        got = self.chunk(TYPES[to][0], wide, out, 0, rows, width, weights)
        if got != want:
            raise ValueError(f"ggml_quantize_chunk wrote {got} bytes of {to}, not {want}")
        return out.raw


def row_jobs(parts, rows, width):
    """[(matrix, first row, rows)] in the file's order: a matrix in runs of about JOB_VALUES values. Every type here is quantized
    a row at a time, and llama-quantize's own threads cut a matrix so too: the bytes are the whole matrix's."""
    run = max(1, JOB_VALUES // width)
    return [(m, at, min(run, rows - at)) for m in range(parts) for at in range(0, rows, run)]


def shards(first):
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", first)
    if not m and first.endswith(".gguf"):
        return [(first, ".gguf")]
    if not m or int(m.group(2)) != 1:
        raise ValueError(f"{first} is neither a first shard named <stem>-00001-of-0000M.gguf nor one whole .gguf file")
    n = int(m.group(3))
    return [(f"{m.group(1)}-{i:05}-of-{n:05}.gguf", f"-{i:05}-of-{n:05}.gguf") for i in range(1, n + 1)]


def plan(headers, rules):
    """Each tensor's new type; refuses a tensor without a rule, a rule without a tensor, and a source it cannot widen."""
    seen = set()
    for h in headers:
        for name, dims, frm, _ in h.tensors:
            if name not in rules:
                raise ValueError(f"{name} has no rule")
            seen.add(name)
            to = rules[name]
            if to != frm and frm != "f32" and frm not in WIDEN:
                raise ValueError(f"{name}: a {frm} source is not one this widens")
            if to != frm and to in COPIED:
                raise ValueError(f"{name}: {to} is copied where the source has it, never made")
            size(to, dims)
    if seen != set(rules):
        raise ValueError(f"rules for tensors the source lacks: {sorted(set(rules) - seen)[:3]}")


def write(h, out_path, rules, weights, ggml, pool, override):
    keys = with_override(h.keys, override)
    head = b"GGUF" + struct.pack("<IQQ", h.version, len(h.tensors), len(keys)) + b"".join(r for _, r in keys)
    at = 0
    for name, dims, _, _ in h.tensors:
        nb = name.encode()
        head += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims))
        head += b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", TYPES[rules[name]][0], at)
        at = up(at + size(rules[name], dims), h.align)
    with open(h.path, "rb") as src, open(out_path, "xb") as out:
        out.write(head.ljust(up(len(head), h.align), b"\0"))
        for name, dims, frm, off in h.tensors:
            to, n = rules[name], size(frm, dims)
            if to == frm:
                src.seek(h.data + off)
                left = n
                while left:
                    b = src.read(min(left, 64 << 20))
                    if not b:
                        raise ValueError(f"{h.path}: {name} ends past the file")
                    out.write(b)
                    left -= len(b)
            else:
                width, rows = dims[0], dims[1] if len(dims) > 1 else 1
                parts = size(to, dims) // size(to, [width, rows])
                line = n // (parts * rows)
                w = weights.get(name)
                if w is not None and len(w) != width * parts:
                    raise ValueError(f"{name}: {len(w)} importance values, not {width} for each of {parts}")
                if w is None and (to.startswith(("iq1", "iq2"))):
                    raise ValueError(f"{name}: {to} needs importance values, and the matrix has none for it")

                def one(job, name=name, frm=frm, to=to, base=h.data + off):
                    m, first, run = job
                    raw = os.pread(src.fileno(), run * line, base + (m * rows + first) * line)
                    if len(raw) != run * line:
                        raise ValueError(f"{h.path}: {name} ends past the file")
                    at = None if w is None else ctypes.byref(w, 4 * width * m)
                    return ggml.retype(raw, frm, to, run, width, at)

                for b in pool.map(one, row_jobs(parts, rows, width)):
                    out.write(b)
                print(f"{name}: {frm} converting to {to}", flush=True)
            out.write(b"\0" * (-out.tell() % h.align))


def main(argv):
    opt, pos, it = {}, [], iter(argv)
    for a in it:
        if a in ("--allow-requantize", "--keep-split", "--leave-output-tensor"):
            continue
        if a in ("--imatrix", "--tensor-type-file", "--override-kv"):
            opt[a] = next(it, None)
        elif a.startswith("-"):
            die(f"unknown argument {a}", 64)
        else:
            pos.append(a)
    if len(pos) != 4 or not opt.get("--tensor-type-file"):
        die(__doc__, 64)
    lib = os.environ.get("GGML_BASE")
    if not lib:
        die("GGML_BASE names no libggml-base", 64)
    first, stem, _, threads = pos
    files = shards(first)
    headers = [Header(p) for p, _ in files]
    rules = read_rules(opt["--tensor-type-file"])
    plan(headers, rules)
    weights = read_imatrix(opt.get("--imatrix"))
    ggml = Ggml(lib)
    for to in {rules[n] for h in headers for n, _, frm, _ in h.tensors if rules[n] != frm}:
        ggml.lib.ggml_quantize_init(TYPES[to][0])
    with ThreadPoolExecutor(int(threads)) as pool:
        for i, (h, (_, tail)) in enumerate(zip(headers, files)):
            # the key names the variant, and only the first shard carries the model's keys
            write(h, stem + tail, rules, weights, ggml, pool, opt.get("--override-kv") if i == 0 else None)


def self_test():
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "a-00001-of-00001.gguf")
        keys = [("general.architecture", record("general.architecture", "x")), ("v", record("v", "old"))]
        data = struct.pack("<8f", *range(8))
        body = b"GGUF" + struct.pack("<IQQ", 3, 2, 2) + b"".join(r for _, r in keys)
        for name, at in (("a", 0), ("b", 32)):
            body += struct.pack("<Q", 1) + name.encode() + struct.pack("<IQIQ", 1, 4, 0, at)
        body = body.ljust(up(len(body), 32), b"\0") + data[:16].ljust(32, b"\0") + data[16:].ljust(32, b"\0")
        open(src, "wb").write(body)
        h = Header(src)
        assert [(t[0], t[2]) for t in h.tensors] == [("a", "f32"), ("b", "f32")], h.tensors
        rules = {"a": "f32", "b": "f32"}
        plan([h], rules)
        assert size("q1_0", [512, 3]) == 3 * 4 * 18 and BY_ID[41] == "q1_0", "Q1_0 is 18 bytes a block of 128 values"
        same, new = os.path.join(d, "same"), os.path.join(d, "new")
        write(h, same, rules, {}, None, None, None)
        assert open(same, "rb").read() == body, "a copy with no change is not the source"
        write(h, new, rules, {}, None, None, "v=str:tag")
        assert dict(Header(new).keys)["v"] == record("v", "tag") and len(Header(new).keys) == 2
        assert len(with_override(h.keys, "w=str:tag")) == 3
        assert shards("d/a.gguf") == [("d/a.gguf", ".gguf")]
        assert shards(src) == [(src, "-00001-of-00001.gguf")]
        assert row_jobs(2, 5, JOB_VALUES // 2) == [(0, 0, 2), (0, 2, 2), (0, 4, 1), (1, 0, 2), (1, 2, 2), (1, 4, 1)]
        assert row_jobs(1, 2, 2 * JOB_VALUES) == [(0, 0, 1), (0, 1, 1)]
        wide = types.SimpleNamespace(tensors=[("a", [64], "f32", 0)])
        plan([wide], {"a": "f32"})
        for bad in (lambda: shards("d/a-00002-of-00002.gguf"), lambda: shards("d/a"), lambda: plan([h], {"a": "f32"}), lambda: plan([h], {**rules, "c": "f32"}),
                    lambda: plan([h], {**rules, "b": "iq1_s"}), lambda: plan([wide], {"a": "nvfp4"}), lambda: with_override(h.keys, "v=int:3")):
            try:
                bad()
            except ValueError:
                continue
            raise AssertionError("a refusal was not made")
    print("ggml-requant.py self-test ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    else:
        try:
            main(sys.argv[1:])
        except ValueError as e:
            die(str(e))
