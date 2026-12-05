#!/usr/bin/env python3
"""Amazon Ergo tokenizer probe: is the GGUF twin's vocabulary the real tokenizer's, and do the three tokenizers agree.

The real tokenizer is the source folder's (`tokenizer.model`, a SentencePiece ModelProto, and `tokenizer.json`, the Hugging Face
file); the cut's GGUF carries the vocabulary the engine and mainline llama.cpp read. Two checks, both read-only on the folder and
the GGUF (nothing is written under /models or /data; run with `python3 -B`):

  vocab   --model-dir DIR --gguf FILE
          Parses tokenizer.model's pieces (the protobuf wire format by hand: no sentencepiece module is needed) and the GGUF's
          `tokenizer.ggml.{tokens,scores,token_type}`, and compares them id for id (piece bytes, the score's four bytes, the type),
          then tokenizer.json's `model.vocab` and `added_tokens` against the same pieces. Prints one line a comparison with the
          first differences; exits 1 on any difference.

  run     --gguf FILE --lcpp TREE --ours BIN --model-dir DIR --pylib DIR [--cases FILE ...] [--prompts DIR] [--pins OUT]
          Encodes every case with the three tokenizers: mainline llama-tokenize (TREE/build/bin) on the GGUF, `bloomery-tokenize` on
          the GGUF, and the Hugging Face `tokenizers` package (PYLIB holds it) on DIR/tokenizer.json, and prints, per prompt of
          --prompts (`<name>.txt` and `<name>.ids`), whether the three and the committed ids are one list, then the totals over the
          cases (--cases files hold `printf %b` lines, `#` comments; crates/tokenizer/tests/cases.txt is the family's corpus, plus
          the control tokens below). llama-tokenize is the reference the others are held to (`tokenizer.json` is held to it on text
          that is valid UTF-8, special tokens parsed); both parse modes for the two GGUF readers. --pins writes the reference's
          ids in `crates/tokenizer/tests/common/pins.rs` form (hex text, ids with special tokens parsed, ids without) for the
          tokenizer round to adopt. Exits 1 when ours differs from the reference on any case.

Exit codes: 64 usage, 66 a missing input, 1 a difference.
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

# Strings that carry the model's own control tokens (tokenizer_config.json: bos <bos>, eos <ctrl100>, unk, pad; the chat template
# opens a role with `<ctrl0>`); each is also tokenized with the tokens' text parsed off.
EXTRA = [
    "<bos>hello",
    "hello<ctrl100>",
    "User<ctrl0>What is 2+2?<ctrl100>Assistant<ctrl0>4<ctrl100>",
    "Assistant<ctrl0><ctrl1>think<ctrl2>answer<ctrl100>",
    "<ctrl3>{\"name\": \"f\", \"arguments\": {}}<ctrl4>",
    "<unk> <pad> <eos> <ctrl99> <ctrl101> <ctrl",
    "<0x41> <0xFF> \u2581a\u2581b",
]
# The pieces tokenizer.model types USER_DEFINED and the cut's GGUF (like the ggml-org file) leaves NORMAL are runs of newlines, tabs
# and U+2581 (ids 108 to 246, 91 of them): a run past the longest piece (31) is where partitioning them off the raw text (what a
# USER_DEFINED type does, and `tokenizer.json`'s added tokens) could differ from the model's own merges.
for _n in (5, 17, 31, 32, 40, 64):
    EXTRA += ["\n" * _n, "\t" * _n, " " * _n, "x" + " " * _n + "y", "a" + "\n" * _n + "b", "\u2581" * _n]


def die(rc, msg):
    sys.stderr.write("ergo_tok_probe.py: %s (exit %d)\n" % (msg, rc))
    sys.exit(rc)


def percent_b(line):
    """What bash `printf %b` makes of one line: backslash escapes to bytes, everything else as UTF-8."""
    out = bytearray()
    b = line.encode("utf-8")
    i = 0
    simple = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("\\"): 92, ord("a"): 7, ord("b"): 8, ord("f"): 12, ord("v"): 11}
    while i < len(b):
        c = b[i]
        if c != 92 or i + 1 >= len(b):
            out.append(c)
            i += 1
            continue
        d = b[i + 1]
        if d in simple:
            out.append(simple[d])
            i += 2
        elif d == ord("x"):
            j = i + 2
            while j < len(b) and j < i + 4 and chr(b[j]) in "0123456789abcdefABCDEF":
                j += 1
            if j == i + 2:
                out += b"\\x"
                i += 2
            else:
                out.append(int(b[i + 2:j], 16))
                i = j
        else:
            out.append(c)
            i += 1
    return bytes(out)


# ---- the files ----------------------------------------------------------------------------------------------------------

def read_varint(buf, i):
    v = 0
    shift = 0
    while True:
        c = buf[i]
        i += 1
        v |= (c & 0x7F) << shift
        if not c & 0x80:
            return v, i
        shift += 7


def spm_pieces(path):
    """tokenizer.model's pieces: [(piece bytes, score's 4 bytes, type)], in id order (ModelProto field 1, repeated)."""
    buf = open(path, "rb").read()
    i = 0
    pieces = []
    while i < len(buf):
        key, i = read_varint(buf, i)
        field, wire = key >> 3, key & 7
        if wire == 2:
            n, i = read_varint(buf, i)
            body = buf[i:i + n]
            i += n
            if field == 1:
                piece, score, typ = b"", b"\x00\x00\x00\x00", 1
                j = 0
                while j < len(body):
                    k, j = read_varint(body, j)
                    f, w = k >> 3, k & 7
                    if w == 2:
                        m, j = read_varint(body, j)
                        if f == 1:
                            piece = body[j:j + m]
                        j += m
                    elif w == 5:
                        if f == 2:
                            score = body[j:j + 4]
                        j += 4
                    elif w == 0:
                        v, j = read_varint(body, j)
                        if f == 3:
                            typ = v
                    elif w == 1:
                        j += 8
                    else:
                        die(65, "tokenizer.model: wire type %d inside a piece" % w)
                pieces.append((piece, score, typ))
        elif wire == 0:
            _, i = read_varint(buf, i)
        elif wire == 5:
            i += 4
        elif wire == 1:
            i += 8
        else:
            die(65, "tokenizer.model: wire type %d at %d" % (wire, i))
    return pieces


class Gguf:
    """The metadata of a GGUF v3 file: key -> value, arrays as lists (strings as bytes, float32 as their four bytes)."""

    SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def __init__(self, path):
        self.f = open(path, "rb")
        if self.f.read(4) != b"GGUF":
            die(65, "%s is not a GGUF" % path)
        self.version, self.n_tensors, n_kv = struct.unpack("<IQQ", self.f.read(20))
        self.kv = {}
        for _ in range(n_kv):
            key = self.string()
            typ = struct.unpack("<I", self.f.read(4))[0]
            self.kv[key.decode()] = self.value(typ)

    def string(self):
        n = struct.unpack("<Q", self.f.read(8))[0]
        return self.f.read(n)

    def value(self, typ, raw_float=True):
        if typ == 8:
            return self.string()
        if typ == 9:
            et, n = struct.unpack("<IQ", self.f.read(12))
            if et == 8:
                return [self.string() for _ in range(n)]
            if et == 6 and raw_float:
                data = self.f.read(4 * n)
                return [data[4 * k:4 * k + 4] for k in range(n)]
            fmt = self.SCALAR[et]
            size = struct.calcsize(fmt)
            data = self.f.read(size * n)
            return [struct.unpack(fmt, data[size * k:size * (k + 1)])[0] for k in range(n)]
        fmt = self.SCALAR[typ]
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]


def first_diffs(label, a, b, show=4):
    bad = [k for k in range(min(len(a), len(b))) if a[k] != b[k]]
    sample = ["id %d: %r vs %r" % (k, a[k], b[k]) for k in bad[:show]]
    return bad, "%s: %d differ%s" % (label, len(bad), (" (" + "; ".join(sample) + ")") if bad else "")


def cmd_vocab(args):
    import json
    spm = spm_pieces(os.path.join(args.model_dir, "tokenizer.model"))
    g = Gguf(args.gguf)
    for key in ("tokenizer.ggml.model", "tokenizer.ggml.tokens", "tokenizer.ggml.scores", "tokenizer.ggml.token_type"):
        if key not in g.kv:
            die(66, "%s has no %s" % (args.gguf, key))
    bad_total = 0
    print("vocab: tokenizer.ggml.model = %s; tokenizer.model %d pieces; GGUF %d tokens, %d scores, %d types" % (
        g.kv["tokenizer.ggml.model"].decode(), len(spm), len(g.kv["tokenizer.ggml.tokens"]),
        len(g.kv["tokenizer.ggml.scores"]), len(g.kv["tokenizer.ggml.token_type"])))
    if len(spm) != len(g.kv["tokenizer.ggml.tokens"]):
        print("FAIL vocab size: tokenizer.model %d, GGUF %d" % (len(spm), len(g.kv["tokenizer.ggml.tokens"])))
        bad_total += 1
    n = min(len(spm), len(g.kv["tokenizer.ggml.tokens"]))
    bad, line = first_diffs("pieces (tokenizer.model vs GGUF tokens)", [p[0] for p in spm[:n]], g.kv["tokenizer.ggml.tokens"][:n])
    print(("FAIL " if bad else "ok   ") + line)
    bad_total += bool(bad)
    bad, line = first_diffs("scores (4 bytes each)", [p[1] for p in spm[:n]], g.kv["tokenizer.ggml.scores"][:n])
    print(("FAIL " if bad else "ok   ") + line)
    bad_total += bool(bad)
    bad, line = first_diffs("types", [p[2] for p in spm[:n]], g.kv["tokenizer.ggml.token_type"][:n])
    print(("FAIL " if bad else "ok   ") + line)
    bad_total += bool(bad)
    tj = json.load(open(os.path.join(args.model_dir, "tokenizer.json"), encoding="utf-8"))
    model = tj["model"]
    vocab = model["vocab"]
    print("vocab: tokenizer.json model type %s, %d vocab entries, %d added tokens, %d merges" % (
        model.get("type"), len(vocab), len(tj.get("added_tokens", [])), len(model.get("merges", []) or [])))
    if isinstance(vocab, list):
        by_id = {k: (e[0] if isinstance(e, list) else e) for k, e in enumerate(vocab)}
    else:
        by_id = {v: k for k, v in vocab.items()}
    for t in tj.get("added_tokens", []):
        by_id.setdefault(t["id"], t["content"])
    misses = [k for k in range(n) if k not in by_id]
    diff = [k for k in range(n) if k in by_id and by_id[k].encode("utf-8") != spm[k][0]]
    print(("FAIL " if misses or diff else "ok   ") +
          "pieces (tokenizer.json vs tokenizer.model): %d ids absent from the json, %d differ%s" % (
              len(misses), len(diff), (" (" + "; ".join("id %d: %r vs %r" % (k, by_id[k], spm[k][0]) for k in diff[:4]) + ")") if diff else ""))
    bad_total += bool(misses or diff)
    return 1 if bad_total else 0


# ---- the tokenizers -----------------------------------------------------------------------------------------------------

def parse_ids(text):
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        die(65, "not [id, id, ...]: %r" % text[:80])
    inner = text[1:-1].strip()
    return [int(x) for x in inner.split(",")] if inner else []


def run_tool(argv, env=None):
    p = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=120)
    if p.returncode != 0:
        return None, p.stderr.decode("utf-8", "replace").strip()[:200]
    return parse_ids(p.stdout.decode("utf-8", "replace")), ""


def cmd_run(args):
    sys.path.insert(0, args.pylib)
    try:
        from tokenizers import Tokenizer
    except ImportError as e:
        die(66, "no `tokenizers` under %s: %s" % (args.pylib, e))
    hf = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    lenv = dict(os.environ)
    lenv["LD_LIBRARY_PATH"] = os.path.join(args.lcpp, "build", "bin") + (":" + lenv["LD_LIBRARY_PATH"] if lenv.get("LD_LIBRARY_PATH") else "")
    ltok = os.path.join(args.lcpp, "build", "bin", "llama-tokenize")
    tmp = tempfile.mkdtemp(prefix="ergo-tok-probe.")

    def three(text, label):
        path = os.path.join(tmp, "case.txt")
        open(path, "wb").write(text)
        res = {}
        for mode, flags in (("parse", []), ("noparse", ["--no-parse-special"])):
            res["L", mode] = run_tool([ltok, "-m", args.gguf, "-f", path, "--ids", "--no-escape", "--log-disable"] + flags, lenv)
            res["O", mode] = run_tool([args.ours, "-m", args.gguf, "-f", path, "--ids", "--log-disable"] + flags)
        try:
            s = text.decode("utf-8")
        except UnicodeDecodeError:
            s = None
        res["H", "parse"] = (hf.encode(s, add_special_tokens=False).ids, "") if s is not None else (None, "not UTF-8")
        return res

    cases = []
    for fn in args.cases or []:
        for line in open(fn, encoding="utf-8").read().split("\n"):
            if line and not line.startswith("#"):
                cases.append(percent_b(line))
    cases += [s.encode("utf-8") for s in EXTRA]
    cases = [c for c in cases if c]
    bad = 0
    # the prompts first: the committed ids, the reference, ours and the Hugging Face file
    if args.prompts:
        names = sorted(f[:-4] for f in os.listdir(args.prompts) if f.endswith(".txt"))
        for n in names:
            text = open(os.path.join(args.prompts, n + ".txt"), "rb").read()
            want = [int(x) for x in open(os.path.join(args.prompts, n + ".ids")).read().split()]
            r = three(text, n)
            line = []
            for k in (("L", "parse"), ("L", "noparse"), ("O", "parse"), ("O", "noparse"), ("H", "parse")):
                ids, err = r[k]
                line.append("%s/%s %s" % (k[0], k[1], "equal" if ids == want else ("ERROR " + err if ids is None else "DIFFER")))
                if ids != want:
                    bad += k[0] == "O"
            print("prompt %s: %d ids; %s" % (n, len(want), "; ".join(line)))
    rows = []
    stat = {"O==L parse": 0, "O==L noparse": 0, "H==L parse": 0, "H cases": 0}
    differ = []
    for c in cases:
        r = three(c, "case")
        lp, ln = r["L", "parse"][0], r["L", "noparse"][0]
        if lp is None or ln is None:
            differ.append("reference failed on %r: %s" % (c[:60], r["L", "parse"][1] or r["L", "noparse"][1]))
            continue
        rows.append((c, lp, ln))
        stat["O==L parse"] += r["O", "parse"][0] == lp
        stat["O==L noparse"] += r["O", "noparse"][0] == ln
        if r["O", "parse"][0] != lp:
            differ.append("ours, parse: %r: %s vs reference %s" % (c[:60], r["O", "parse"][0], lp))
            bad += 1
        if r["O", "noparse"][0] != ln:
            differ.append("ours, no-parse: %r: %s vs reference %s" % (c[:60], r["O", "noparse"][0], ln))
            bad += 1
        if r["H", "parse"][0] is not None:
            stat["H cases"] += 1
            if r["H", "parse"][0] == lp:
                stat["H==L parse"] += 1
            else:
                differ.append("hf, parse: %r: %s vs reference %s" % (c[:60], r["H", "parse"][0], lp))
    n = len(rows)
    print("cases: %d with a reference answer (%d dropped); ours equals the reference on %d (parse) and %d (no-parse); the HF file equals it on %d of %d valid-UTF-8 cases" % (
        n, len(cases) - n, stat["O==L parse"], stat["O==L noparse"], stat["H==L parse"], stat["H cases"]))
    for d in differ:
        print("  differ: " + d)
    if args.pins:
        with open(args.pins, "w") as f:
            f.write("# reference\tmainline llama.cpp llama-tokenize (%s), --no-escape --ids\n" % args.lcpp)
            f.write("# vocabulary\t%s\n" % args.gguf)
            f.write("# columns\ttext bytes in hex, ids (special tokens parsed), ids (--no-parse-special)\n")
            for c, lp, ln in rows:
                f.write("%s\t%s\t%s\n" % (c.hex(), " ".join(map(str, lp)), " ".join(map(str, ln))))
            f.write("# complete\t%d\n" % n)
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vocab")
    v.add_argument("--model-dir", required=True)
    v.add_argument("--gguf", required=True)
    r = sub.add_parser("run")
    r.add_argument("--gguf", required=True)
    r.add_argument("--lcpp", required=True)
    r.add_argument("--ours", required=True)
    r.add_argument("--model-dir", required=True)
    r.add_argument("--pylib", required=True)
    r.add_argument("--cases", action="append")
    r.add_argument("--prompts")
    r.add_argument("--pins")
    args = ap.parse_args()
    for p in (getattr(args, "gguf", None), getattr(args, "ours", None)):
        if p and not os.path.exists(p):
            die(66, "no %s" % p)
    sys.exit(cmd_vocab(args) if args.cmd == "vocab" else cmd_run(args))


if __name__ == "__main__":
    main()
