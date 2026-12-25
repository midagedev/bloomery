#!/usr/bin/env python3
"""One split GGUF set out of shards that were written apart.

    gguf-shards.py [--set KEY=TYPE:VALUE]... PREFIX SHARD...

writes PREFIX-00001-of-N.gguf to PREFIX-N-of-N.gguf, one for each SHARD in the order given: the tensors' bytes and their
places as the SHARD holds them, the three `split.*` keys of the new set in the place of its own. The first SHARD's other
keys describe the set; `--set` adds a key to them or replaces one (TYPE is `str`, `u32`, `i32` or `f32`). A later SHARD
keeps the split keys alone, so its own metadata does not contradict the first's. Refused by name: a file that is not a
GGUF of version 3, a file shorter than its tensors' ends, a tensor two shards hold, an output that exists.

    gguf-shards.py --check SHARD...

says whether each SHARD holds its tensors whole, and writes nothing. docs/quantize.md makes the Hy4.1-flash set with the
first form: the quantizer's shards, then the shard of a file that holds the n-gram table. `gguf-shards.py --self-test`
checks the tool on files it makes.
"""
import math
import os
import struct
import sys

STRING, ARRAY = 8, 9
WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
SPLIT = ("split.no", "split.count", "split.tensors.count")
SET_TYPES = {"u32": (4, "<I", int), "i32": (5, "<i", int), "f32": (6, "<f", float)}
CHUNK = 64 << 20
# (values, bytes) of a block, by ggml's type id: what a tensor's extent is counted from.
BLOCK = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84), 11: (256, 110),
    12: (256, 144), 13: (256, 176), 14: (256, 210), 16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18),
    21: (256, 110), 22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56),
    30: (1, 2), 43: (1, 1),
}


def text(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


class Shard:
    """The header of one GGUF file: its keys as raw bytes, its tensor table and where its data starts."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            self.f = f
            if f.read(4) != b"GGUF" or self.num("<I") != 3:
                sys.exit(f"{path}: not a GGUF file of version 3")
            n_tensors, n_kv = self.num("<Q"), self.num("<Q")
            self.kv = [(self.string(), self.value()) for _ in range(n_kv)]
            self.names, table, ends = [], b"", []
            for _ in range(n_tensors):
                name = self.string()
                n_dims = self.num("<I")
                row = self.read(8 * n_dims + 4 + 8)
                self.names.append(name)
                table += text(name) + struct.pack("<I", n_dims) + row
                ends.append((name, self.extent(name, struct.unpack(f"<{n_dims}QIQ", row))))
            self.table = table
            align = dict(self.kv).get("general.alignment")
            self.align = struct.unpack("<I", align[4:])[0] if align else 32
            self.data = -(-f.tell() // self.align) * self.align
        self.size = os.path.getsize(path)
        for name, end in ends:
            if self.data + end > self.size:
                sys.exit(f"{path}: cut off: {name} ends at byte {self.data + end}, the file at {self.size}")

    def extent(self, name, row):
        """Where the tensor of table row `row` (its dims, type id and offset) ends in the data."""
        *dims, ty, at = row
        if ty not in BLOCK:
            sys.exit(f"{self.path}: {name} is of type id {ty}, whose block this tool does not know")
        n, (values, width) = math.prod(dims), BLOCK[ty]
        if not dims or dims[0] % values:
            sys.exit(f"{self.path}: {name}: a row of dims {dims} holds no whole block of type id {ty}")
        return at + n // values * width

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            sys.exit(f"{self.path}: the header ends early")
        return b

    def num(self, fmt):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self):
        return self.read(self.num("<Q")).decode()

    def value(self):
        """A value with its type, as the file's bytes."""
        ty = self.num("<I")
        return struct.pack("<I", ty) + self.body(ty)

    def body(self, ty):
        if ty == STRING:
            return text(self.string())
        if ty == ARRAY:
            of, n = self.num("<I"), self.num("<Q")
            head = struct.pack("<IQ", of, n)
            if of in WIDTH:
                return head + self.read(n * WIDTH[of])
            return head + b"".join(self.body(of) for _ in range(n))
        if ty not in WIDTH:
            sys.exit(f"{self.path}: a value of type {ty}")
        return self.read(WIDTH[ty])


def write(prefix, paths, extra):
    shards = [Shard(p) for p in paths]
    names = [n for s in shards for n in s.names]
    twice = sorted({n for n in names if names.count(n) > 1}) if len(set(names)) != len(names) else []
    if twice:
        sys.exit(f"{len(twice)} tensors are in two shards, {twice[0]} the first")
    outs = [f"{prefix}-{i:05d}-of-{len(shards):05d}.gguf" for i in range(1, len(shards) + 1)]
    for o in outs:
        if os.path.exists(o):
            sys.exit(f"{o} exists")
    for i, (s, o) in enumerate(zip(shards, outs)):
        kv = [(k, v) for k, v in s.kv if k not in SPLIT and k not in extra] if i == 0 else []
        kv += extra.items() if i == 0 else [(k, v) for k, v in s.kv if k == "general.alignment"]
        kv += [
            ("split.no", struct.pack("<IH", 2, i)),
            ("split.count", struct.pack("<IH", 2, len(shards))),
            ("split.tensors.count", struct.pack("<Ii", 5, len(names))),
        ]
        head = b"GGUF" + struct.pack("<IQQ", 3, len(s.names), len(kv))
        head += b"".join(text(k) + v for k, v in kv) + s.table
        head += b"\0" * (-len(head) % s.align)
        with open(s.path, "rb") as r, open(o + ".part", "wb") as w:
            w.write(head)
            r.seek(s.data)
            while c := r.read(CHUNK):
                w.write(c)
        if os.path.getsize(o + ".part") - len(head) != s.size - s.data:
            sys.exit(f"{o}.part: {s.path} changed while it was copied")
        os.replace(o + ".part", o)
        print(f"{o} {len(s.names)} tensors {os.path.getsize(o)} bytes", flush=True)


def setting(arg):
    key, eq, rest = arg.partition("=")
    ty, colon, value = rest.partition(":")
    if not (eq and colon):
        sys.exit(f"--set {arg}: want KEY=TYPE:VALUE")
    if ty == "str":
        return key, struct.pack("<I", STRING) + text(value)
    if ty not in SET_TYPES:
        sys.exit(f"--set {arg}: the type is str, u32, i32 or f32")
    code, fmt, of = SET_TYPES[ty]
    return key, struct.pack("<I", code) + struct.pack(fmt, of(value))


def self_test():
    import subprocess
    import tempfile

    def gguf(path, kv, tensors):
        head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
        head += b"".join(text(k) + v for k, v in kv)
        data = b""
        for name, b in tensors:
            head += text(name) + struct.pack("<IQIQ", 1, len(b), 24, len(data))
            data += b + b"\0" * (-len(b) % 32)
        with open(path, "wb") as f:
            f.write(head + b"\0" * (-len(head) % 32) + data)

    def run(*args):
        return subprocess.run([sys.executable, __file__, *args], capture_output=True, text=True)

    with tempfile.TemporaryDirectory() as d:
        a, b = f"{d}/a.gguf", f"{d}/b.gguf"
        words = struct.pack("<I", ARRAY) + struct.pack("<IQ", STRING, 2) + text("x") + text("yy")
        first = [("general.architecture", struct.pack("<I", 8) + text("t")), ("words", words)]
        gguf(a, [*first, ("split.no", struct.pack("<IH", 2, 7))], [("p", b"abc"), ("q", b"d" * 40)])
        gguf(b, [("general.architecture", struct.pack("<I", 8) + text("other"))], [("r", b"z" * 33)])
        r = run("--set", "temp=f32:0.5", f"{d}/out", a, b)
        assert r.returncode == 0, r.stderr
        x, y = Shard(f"{d}/out-00001-of-00002.gguf"), Shard(f"{d}/out-00002-of-00002.gguf")
        kx, ky = dict(x.kv), dict(y.kv)
        assert kx["words"] == words and struct.unpack("<f", kx["temp"][4:]) == (0.5,)
        assert [k["split.no"][4:] for k in (kx, ky)] == [b"\0\0", b"\1\0"]
        assert set(ky) == set(SPLIT) and ky["split.tensors.count"] == struct.pack("<Ii", 5, 3)
        for new, old in ((x, Shard(a)), (y, Shard(b))):
            assert new.table == old.table and new.data % 32 == 0
            with open(new.path, "rb") as f, open(old.path, "rb") as g:
                f.seek(new.data), g.seek(old.data)
                assert f.read() == g.read()
        for args, says in (
            ((f"{d}/out", a, b), "exists"),
            ((f"{d}/two", a, a), "2 tensors are in two shards, p the first"),
            (("--set", "k=u99:1", f"{d}/z", a), "the type is"),
        ):
            r = run(*args)
            assert r.returncode == 1 and says in r.stderr, (args, r.stderr)
        with open(b, "rb") as f, open(f"{d}/cut.gguf", "wb") as g:
            g.write(f.read()[:-32])
        for args in ((f"{d}/cut", a, f"{d}/cut.gguf"), ("--check", f"{d}/cut.gguf")):
            r = run(*args)
            assert r.returncode == 1 and "cut off: r ends" in r.stderr, (args, r.stderr)
        assert run("--check", a, b).returncode == 0
        with open(f"{d}/no.gguf", "wb") as f:
            f.write(b"GGML" + b"\0" * 40)
        r = run(f"{d}/w", f"{d}/no.gguf")
        assert r.returncode == 1 and "not a GGUF file" in r.stderr, r.stderr
    print("gguf-shards.py: self-test ok")


def main():
    args = sys.argv[1:]
    if args == ["--self-test"]:
        return self_test()
    if args[:1] == ["--check"] and len(args) > 1:
        for p in args[1:]:
            s = Shard(p)
            print(f"{p}: {len(s.names)} tensors whole in {s.size} bytes")
        return None
    extra = {}
    while args[:1] == ["--set"] and len(args) > 1:
        key, value = setting(args[1])
        extra[key] = value
        args = args[2:]
    if len(args) < 2 or args[0].startswith("-"):
        sys.exit(__doc__.strip())
    write(args[0], args[1:], extra)


if __name__ == "__main__":
    main()
