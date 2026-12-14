#!/usr/bin/env python3
"""A DeepSeek-V4.1 GGUF set in llama.cpp mainline's schema, written from the same model's set in bloomery's native one.

    tools/ref/ds41-to-llama-schema.py convert <native first shard> <HF folder> <out dir> [--llama-tree DIR] [--ref FIRST]
                                      [--shards 1-3,5] [--verify sample|full] [--plan-only]
    tools/ref/ds41-to-llama-schema.py keys <native first shard> <HF folder> [--llama-tree DIR] [--ref FIRST] [--tensors-from FIRST]
    tools/ref/ds41-to-llama-schema.py verify <out dir> [--full]
    tools/ref/ds41-to-llama-schema.py --self-test

The native schema (`bloomery-quantize --hf`, ik's converter) keeps a table per Engram site (`blk.L.engram_embd`), the gains
`engram_k`/`engram_q`, the projection `engram_wkv`, `deepseek41.engram.*` keys, a string `expert_gating_func`, a scalar
`swiglu_clamp_*`, `attention.candidate_*` and bloomery's own tokenizer key. llama.cpp's converter (conversion/deepseek41.py)
writes one `per_layer_token_embd` (every site's rows back to back, in layer order), `blk.L.engram_gate` = q * k in F32,
`blk.L.engram_kv` (= wkv), `deepseek41.ple.*`, a numeric gating function, per-layer clamp arrays and its own tokenizer
and file keys. Nothing below re-derives what the converter computes:

  - header: the converter's own class (`DeepseekV41Model` of `--llama-tree`) is instantiated on the HF folder with no
    tensor index, the output's tensor infos are registered in its writer, and `prepare_metadata()` runs (the converter's
    set_gguf_parameters, set_vocab, Metadata.load with the file's size label, the Engram token map, primes, multipliers).
    Its key/value pairs are the header, then the native file's `quantize.*` keys (the imatrix record, which the HF folder
    cannot give) and `split.*`. Run it with the converter's python (torch, transformers, tokenizers, numpy 2).
  - cross-check: every native key with a meaning in the converter's output is compared with the converter's value (the
    Engram hash constants, the token map, the config numbers, the tokens and merges); a mismatch refuses by name. Keys
    that differ by design are listed, not refused: `tokenizer.ggml.pre`, `tokenizer.ggml.token_type`, the chat template.
  - tensors: every tensor but the Engram ones and the routers is copied byte for byte (same type, same bytes);
    `ffn_gate_inp` BF16 is widened to F32 (the converter forces F32 there; a BF16 value is exactly an F32 with 16 zero
    bits, so the widening loses nothing and the router logits are no longer rounded to BF16 on the activation side);
    `engram_gate` is q * k in F32 (engram-relayout.py's fold, refused by name if a product is not exact in f32), `engram_kv`
    is the wkv bytes renamed, `per_layer_token_embd` the sites' Q8_0 (or any one type) rows concatenated in layer order.
  - layout: one output shard per native shard, the table in the first site's shard, a shard left with no tensor dropped
    and the rest renumbered. Memory stays bounded (16 MiB chunks; the tables are ~104 GB each). The source's pages are
    dropped from the page cache as they are read.
  - integrity: every source byte is hashed as it is copied (sha256 per part, in `<shard>.json`). `verify` re-reads the
    output: the header against the plan, each tensor under 256 MiB in full against its hash, each larger one at its
    first/last 4 MiB and 8 seeded windows against the source (`--full`: every byte against the hash), the keys through
    gguf-py's own reader, and the key set against `--ref` when given.

`--shards` writes only those output shards (numbers of the compacted set), so a long copy runs in sittings; a shard whose
`<shard>.json` exists is skipped when the plan and header are the same, a `.partial` file is rewritten. `<out dir>` may
exist only as this tool's resumable directory (`PLAN.json` with the same plan); anything else refuses (73).

Exit status: 0; 2 a file missing or unreadable; 64 a usage error; 65 a malformed or inconsistent input or a copy that
differs from its plan; 73 an output directory that is not this tool's.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import time

_here = os.path.dirname(os.path.abspath(__file__))


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = _load("engram_relayout", "engram-relayout.py")  # the Engram fold, the site/table plan, the header parser and packer
W, R = E.W, E.R
Refusal = R.Refusal
Out = E.Out

DEFAULT_LLAMA_TREE = "/root/lcpp-qwen4"
F32, F16, BF16 = E.F32, E.F16, E.BF16
CHUNK = 16 << 20
SMALL = 256 << 20  # a tensor part under this is verified in full, a larger one by windows
WINDOW = 4 << 20
N_WINDOWS = 8
GATE_INP = re.compile(r"blk\.\d+\.ffn_gate_inp\.weight$")
PLAN_FILE = "PLAN.json"
OUT_TAG = "llama"

# native key (after `deepseek41.`) -> the converter's spelling, where the value is the same number under another name
RENAMED = {
    "engram.layer_ids": "ple.layers",
    "engram.max_ngram_size": "ple.ngram_size",
    "engram.head_count": "ple.heads_per_ngram",
    "engram.key_length": "embedding_length_per_layer_input",
    "engram.multipliers": "ple.layer_multipliers",
    "engram.primes": "ple.head_vocab_sizes",
    "engram.offsets": "ple.head_offsets",
    "engram.pad_id": "engram.pad_token_id",
    "attention.candidate_source_layer_id": "attention.indexer.candidate_source_layer",
    "attention.candidate_block_size": "attention.indexer.candidate_block_size",
    "attention.candidate_topk_blocks": "attention.indexer.candidate_top_k_blocks",
}
# native keys with no converter counterpart, and why: a refusal names any native key that is in neither table
DROPPED = {
    "deepseek41.vocab_size": "llama.cpp reads the vocabulary's size from the tokens",
    "tokenizer.bloomery.eog_token_ids": "bloomery's own end-of-generation list; llama.cpp derives it from the tokenizer",
}
# differ by design: the converter's value wins and the difference is reported
BY_DESIGN = ("tokenizer.ggml.pre", "tokenizer.ggml.token_type", "tokenizer.chat_template")
GATING = {"sqrtsoftplus": 4, "softmax": 1, "sigmoid": 2}  # gguf.ExpertGatingFuncType


# ---- values ----

def decode(t, raw):
    """A key's raw value as python: a scalar, bytes, a list (of scalars or bytes)."""
    if t in R.SCALAR:
        return struct.unpack(R.SCALAR[t], raw)[0]
    if t == 8:
        (n,) = struct.unpack_from("<Q", raw, 0)
        return bytes(raw[8:8 + n])
    if t == 9:
        et, cnt = struct.unpack_from("<IQ", raw, 0)
        pos, out = 12, []
        for _ in range(cnt):
            if et in R.SCALAR:
                fmt = R.SCALAR[et]
                out.append(struct.unpack_from(fmt, raw, pos)[0])
                pos += struct.calcsize(fmt)
            elif et == 8:
                (n,) = struct.unpack_from("<Q", raw, pos)
                out.append(bytes(raw[pos + 8:pos + 8 + n]))
                pos += 8 + n
            else:
                raise Refusal(65, f"an array of element type {et} does not decode")
        return out
    raise Refusal(65, f"a value of type {t} does not decode")


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _same(a, b):
    """Equal as numbers: ints and floats compare by value, f32-rounded where one side is a float."""
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return _f32(float(a)) == _f32(float(b))
    return a == b


# ---- the exact fold ----

def fold_exact(path, name, q, k):
    """engram-relayout.fold, plus the refusal the spec names: every product must be exact in f32 (two BF16 gains always
    are; two f32 gains with long mantissas are not)."""
    prod = []
    for i, (a, b) in enumerate(zip(q, k)):
        p = a * b  # a product of two f32 values is exact in a double
        if _f32(p) != p:
            raise Refusal(65, f"{path}: {name}[{i}] = q * k = {p!r} is not exactly representable in f32 "
                              f"(q {a!r}, k {b!r}); the gate would not be the product the tensors hold")
        prod.append(p)
    return struct.pack(f"<{len(prod)}f", *prod)


# ---- the header ----

def llama_commit(tree):
    if not tree:
        return "none"
    try:
        return subprocess.run(["git", "-C", tree, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def converter_header(hf_dir, tree, file_type, tensors):
    """The converter's key/value pairs for `hf_dir`, as [(key bytes, type id, raw bytes)] in its order.
    `tensors` is [(name, type id, dims in ne order, nbytes)] of the file to be written (the size label is theirs)."""
    tree = os.path.abspath(tree)
    for sub in ("conversion/deepseek41.py", "gguf-py/gguf/gguf_writer.py"):
        if not os.path.isfile(os.path.join(tree, sub)):
            raise Refusal(2, f"{tree}: no {sub}; --llama-tree is a llama.cpp checkout with the deepseek41 converter")
    sys.path[:0] = [tree, os.path.join(tree, "gguf-py")]
    try:
        import numpy as np
        import gguf
        from gguf.quants import quant_shape_to_byte_shape
        from conversion import ModelBase, ModelType, get_model_architecture, get_model_class
    except ImportError as e:
        raise Refusal(65, f"the converter does not import here ({e}): run this with the converter's python "
                          f"(torch, transformers, tokenizers, numpy 2; `pip install -r {tree}/requirements/requirements-convert_hf_to_gguf.txt`)") from e
    import logging
    logging.getLogger().setLevel(logging.WARNING)
    for name in list(logging.root.manager.loggerDict):
        logging.getLogger(name).setLevel(logging.WARNING)
    from pathlib import Path
    hf = Path(hf_dir)
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        hparams = ModelBase.load_hparams(hf, False)
        arch = get_model_architecture(hparams, ModelType.TEXT)
        if arch != "DeepseekV41ForCausalLM":
            raise Refusal(65, f"{hf_dir}: the HF config names {arch}, not DeepseekV41ForCausalLM")
        base = get_model_class(arch, mmproj=False)

        class Headless(base):
            model_arch = base.model_arch

            def index_tensors(self, remote_hf_model_id=None):
                return {}  # the tensors are the output plan's, registered below

        try:
            ftype = gguf.LlamaFileType(file_type)
        except ValueError as e:
            raise Refusal(65, f"general.file_type {file_type} is not a llama.cpp file type") from e
        scratch = tempfile.mkdtemp(prefix="llama-schema-hdr-")
        inst = Headless(hf, ftype, Path(scratch), eager=False)
        w = inst.gguf_writer
        for name, ty, dims, nbytes in tensors:
            shape = list(reversed(dims))  # numpy order: the last ne is the first axis
            qt = gguf.GGMLQuantizationType(ty)
            if qt == gguf.GGMLQuantizationType.F32:
                w.add_tensor_info(name, shape, np.dtype(np.float32), nbytes)
            else:
                w.add_tensor_info(name, quant_shape_to_byte_shape(shape, qt), np.dtype(np.uint8), nbytes, raw_dtype=qt)
        inst.prepare_metadata(vocab_only=False)
        kvs = []
        for key, val in w.kv_data[0].items():
            raw = w._pack_val(val.value, val.type, add_vtype=False, sub_type=val.sub_type)
            kvs.append((key.encode(), int(val.type), bytes(raw)))
    os.rmdir(scratch)
    return kvs


def native_kvs(shard):
    return {k.decode(): (t, raw) for k, t, raw in shard.kvs}


def local_offsets(primes, n_sites):
    """Each bucket's first row counted from its own site's row 0 (the native schema's `engram.offsets`)."""
    per = len(primes) // n_sites
    out = []
    for e in range(n_sites):
        run = 0
        for p in primes[e * per:(e + 1) * per]:
            out.append(run)
            run += p
    return out


def absolute_offsets(primes, n_sites):
    """Each bucket's first row in the one table, the sites' rows back to back (the converter's head offsets)."""
    per = len(primes) // n_sites
    out, base = [], 0
    for e in range(n_sites):
        run = 0
        for p in primes[e * per:(e + 1) * per]:
            out.append(base + run)
            run += p
        base += run
    return out


def cross_check(native, conv):
    """Compare the native header to the converter's. `native`/`conv` map key -> (type, raw). Returns (carried keys,
    report lines); a number that differs refuses by name, a key neither table places refuses by name."""
    report, carried = [], []
    a = {k: decode(t, raw) for k, (t, raw) in native.items()}
    c = {k: decode(t, raw) for k, (t, raw) in conv.items()}
    sites = len(a.get("deepseek41.engram.layer_ids", [])) or 1
    if "deepseek41.engram.primes" in a:
        if a.get("deepseek41.engram.offsets") != local_offsets(a["deepseek41.engram.primes"], sites):
            raise Refusal(65, "deepseek41.engram.offsets does not count each site's buckets from its own row 0, which is what the native "
                              "schema holds and the one table's absolute offsets are made from")
        a["deepseek41.engram.offsets"] = absolute_offsets(a["deepseek41.engram.primes"], sites)
    for key in native:
        if key.startswith("split."):
            continue
        if key.startswith("quantize."):
            carried.append(key)
            continue
        if "bloomery." in key:
            if key in DROPPED:
                report.append(f"dropped {key}: {DROPPED[key]}")
            else:
                report.append(f"dropped {key}: bloomery's own record")
            continue
        if key in DROPPED:
            if key == "deepseek41.vocab_size" and a[key] != len(c.get("tokenizer.ggml.tokens", [])):
                raise Refusal(65, f"{key} is {a[key]}, the converter's tokens are {len(c.get('tokenizer.ggml.tokens', []))}")
            report.append(f"dropped {key}: {DROPPED[key]}")
            continue
        short = key[len("deepseek41."):] if key.startswith("deepseek41.") else None
        target = ("deepseek41." + RENAMED[short]) if short in RENAMED else key
        if target not in c:
            raise Refusal(65, f"native key {key} has no counterpart in the converter's header: add it to DROPPED or RENAMED "
                              "after reading what the converter does with it")
        av, cv = a[key], c[target]
        if key == "deepseek41.expert_gating_func":
            av = GATING.get(av.decode() if isinstance(av, bytes) else av, av)
        if key in ("deepseek41.swiglu_clamp_exp", "deepseek41.swiglu_clamp_shexp") and not isinstance(av, list):
            av = [av] * len(cv) if isinstance(cv, list) else av
        if _same(av, cv):
            continue
        if key in BY_DESIGN:
            n = sum(1 for x, y in zip(av, cv) if x != y) if isinstance(av, list) and isinstance(cv, list) else None
            report.append(f"differs by design: {key}" + (f" ({n} of {len(cv)} entries; the converter's is written)" if n is not None else
                                                       f" (native {_short(av)} -> converter {_short(cv)})"))
            continue
        raise Refusal(65, f"{key}: native {_short(av)} but the converter writes {_short(cv)} as {target}: the two headers do not "
                          "describe one model")
    for key, (t, raw) in conv.items():
        if key not in native and not any(("deepseek41." + v) == key for v in RENAMED.values()) and key not in carried:
            if key.startswith(("general.", "tokenizer.ggml.clean_spaces")) or key.startswith("deepseek41."):
                report.append(f"converter-only: {key}")
    return carried, report


def _short(v):
    s = repr(v)
    return s if len(s) < 60 else s[:57] + "..."


def build_header(first, shards, sites, vals, hf_dir, tree, plan_tensors, header_fn=None):
    """The first shard's key list: the converter's, the native `quantize.*` pairs, then nothing (split.* is added per shard).
    Returns (kvs, report)."""
    nat = native_kvs(shards[0])
    ft = nat.get("general.file_type")
    if ft is None:
        raise Refusal(65, f"{first}: no general.file_type")
    fn = header_fn or converter_header
    kvs = fn(hf_dir, tree, decode(*ft), plan_tensors)
    conv = {k.decode(): (t, raw) for k, t, raw in kvs}
    carried, report = cross_check(nat, conv)
    have = {k for k, _, _ in kvs}
    for key in carried:
        if key.encode() not in have:
            kvs.append((key.encode(),) + nat[key])
    return kvs, report


# ---- the plan ----

def plan_set(first):
    """(shards, carrier index, sites, native vals, output shards [[Out]], tables): the native set's tensors as the
    llama.cpp schema holds them, Engram folded, routers widened, empty shards dropped."""
    shards, c, sites, vals = E.read_source(first)
    saved = E.fold
    E.fold = fold_exact
    try:
        plan, _, tables = E.plan_shards(shards, c, sites, vals, None, None, False)
    finally:
        E.fold = saved
    out = []
    for outs in plan:
        new = []
        for o in outs:
            if GATE_INP.match(o.name):
                if o.ty == BF16:
                    kind, src, off, n = o.parts[0][:4]
                    o = Out(o.name, F32, o.dims, 2 * o.nbytes, [("bf16f32", src, off, n)])
                elif o.ty != F32:
                    raise Refusal(65, f"{o.name} is type {o.ty}; the router is carried as F32 or widened from BF16")
            new.append(o)
        out.append(new)
    out = [o for o in out if o]
    return shards, c, sites, vals, out, tables


def out_names(first, count):
    base = os.path.basename(first)
    m = R.SPLIT.search(base)
    stem = base[: m.start()] if m else base[:-5]
    return [f"{stem}-{OUT_TAG}-{i + 1:05d}-of-{count:05d}.gguf" for i in range(count)]


def split_kvs(no, count, n_tensors):
    return [(b"split.no", 2, struct.pack("<H", no)), (b"split.count", 2, struct.pack("<H", count)),
            (b"split.tensors.count", 5, struct.pack("<i", n_tensors))]


def shard_header(i, plan, kvs, align, version):
    outs = plan[i]
    infos, offs = E._infos(outs, align)
    n_all = sum(len(p) for p in plan)
    head_kvs = (list(kvs) if i == 0 else []) + split_kvs(i, len(plan), n_all)
    return W._pack(version, len(outs), head_kvs, infos, align), offs


def plan_key(shards, plan, head0):
    h = hashlib.sha256()
    for s in shards:
        h.update(f"{s.path}\0{s.size}\0".encode())
    for i, outs in enumerate(plan):
        for o in outs:
            h.update(f"{i}\0{o.name}\0{o.ty}\0{o.dims}\0{o.nbytes}\0".encode())
            for p in o.parts:
                h.update(f"{p[0]}\0{p[1]}\0{p[2]}\0{p[3]}\0".encode())
                if p[0] == "bytes":
                    h.update(p[4])
    h.update(head0)
    return h.hexdigest()


# ---- writing ----

def _drop(fd, off, n):
    try:
        os.posix_fadvise(fd, off, n, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def bf16_to_f32(b):
    """BF16 words (little endian) as f32 words: a BF16 word is the top half of its f32, the low half is zero."""
    o = bytearray(2 * len(b))
    o[2::4] = b[0::2]
    o[3::4] = b[1::2]
    return bytes(o)


def _read_part(src, off, n, h, widen=False):
    """Yield the output bytes of one part, hashing them (a copy's are the source's)."""
    with open(src, "rb") as f:
        fd = f.fileno()
        f.seek(off)
        left = n
        while left:
            b = f.read(min(CHUNK, left))
            if not b:
                raise Refusal(2, f"{src}: ends before byte {off + n}")
            _drop(fd, off + n - left, len(b))
            left -= len(b)
            if widen:
                if len(b) % 2:
                    raise Refusal(65, f"{src}: a BF16 range of an odd byte count")
                b = bf16_to_f32(b)
            h.update(b)
            yield b


def write_shard(path, head, offs, outs, label, total_done):
    """Write one shard to `path`.partial and return its manifest."""
    tensors, t0 = [], time.time()
    tmp = path + ".partial"
    done = 0
    total = sum(o.nbytes for o in outs)
    last_print = t0
    with open(tmp, "wb") as f:
        f.write(head)
        pos = 0
        for o, at in zip(outs, offs):
            if at - pos:
                f.write(b"\0" * (at - pos))
            parts = []
            for part in o.parts:
                kind, src, off, n = part[:4]
                h = hashlib.sha256()
                if kind == "bytes":
                    f.write(part[4])
                    h.update(part[4])
                    written = len(part[4])
                else:
                    written = 0
                    for b in _read_part(src, off, n, h, widen=(kind == "bf16f32")):
                        f.write(b)
                        written += len(b)
                        done += len(b)
                        now = time.time()
                        if now - last_print >= 30:
                            rate = done / (now - t0) / 1e6
                            eta = (total - done) / max(done / (now - t0), 1) if done else 0
                            print(f"  {label}: {done / 1e9:.1f}/{total / 1e9:.1f} GB {rate:.0f} MB/s eta {eta / 60:.1f} min "
                                  f"({o.name})", flush=True)
                            last_print = now
                parts.append({"kind": kind, "src": src, "src_off": off, "n": n, "out_n": written, "sha256": h.hexdigest()})
            pos = at + o.nbytes
            tensors.append({"name": o.name, "type": o.ty, "dims": o.dims, "nbytes": o.nbytes, "offset": at, "parts": parts})
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return {"file": os.path.basename(path), "size": os.path.getsize(path), "header_sha256": hashlib.sha256(head).hexdigest(),
            "seconds": round(time.time() - t0, 1), "tensors": tensors}


# ---- verification ----

def _read_at(path, off, n):
    with open(path, "rb") as f:
        f.seek(off)
        b = f.read(n)
    if len(b) != n:
        raise Refusal(65, f"{path}: ends before byte {off + n}")
    return b


def _sha_at(path, off, n):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        fd = f.fileno()
        f.seek(off)
        left = n
        while left:
            b = f.read(min(CHUNK, left))
            if not b:
                raise Refusal(65, f"{path}: ends before byte {off + n}")
            h.update(b)
            _drop(fd, off + n - left, len(b))
            left -= len(b)
    return h.hexdigest()


def _windows(n, seed):
    if n <= 2 * WINDOW:
        return [(0, n)]
    rnd = random.Random(seed)
    starts = {0, n - WINDOW} | {rnd.randrange(0, n - WINDOW) for _ in range(N_WINDOWS)}
    return [(s, WINDOW) for s in sorted(starts)]


def verify_shard(dst, man, outs, full):
    meta, tensors, start, size, _ = R.header(dst)
    if size != man["size"]:
        raise Refusal(65, f"{dst}: {size} bytes, the manifest says {man['size']}")
    got = {n: (ty, dims, off) for n, ty, dims, off in tensors}
    if [t[0] for t in tensors] != [o.name for o in outs]:
        raise Refusal(65, f"{dst}: the tensors are not the planned ones")
    end = 0
    mt = {t["name"]: t for t in man["tensors"]}
    for o in outs:
        ty, dims, off = got[o.name]
        if ty != o.ty or list(dims) != o.dims or R.nbytes(dst, o.name, ty, dims) != o.nbytes or off != mt[o.name]["offset"]:
            raise Refusal(65, f"{dst}: {o.name} is written as type {ty} {dims} at {off}, planned {o.ty} {o.dims} at {mt[o.name]['offset']}")
        at = start + off
        end = max(end, at + o.nbytes)
        for pi, (part, rec) in enumerate(zip(o.parts, mt[o.name]["parts"])):
            kind, src, soff, n = part[:4]
            out_n = rec["out_n"]
            if kind == "bytes":
                if _read_at(dst, at, out_n) != part[4]:
                    raise Refusal(65, f"{dst}: {o.name}'s bytes are not the planned ones")
            elif out_n <= SMALL or full or kind == "bf16f32":
                if _sha_at(dst, at, out_n) != rec["sha256"]:
                    raise Refusal(65, f"{dst}: {o.name} at {at} does not hash to what was read from {src}")
            else:
                for w, wn in _windows(out_n, f"{o.name}/{pi}"):
                    if _read_at(dst, at + w, wn) != _read_at(src, soff + w, wn):
                        raise Refusal(65, f"{dst}: {o.name} differs from {src} in [{w}, {w + wn}) of its part")
            at += out_n
    if end != size:
        raise Refusal(65, f"{dst}: the data ends at {end}, the file at {size}")
    return meta


def verify_gguf_py(first, tree, plan_names, ref):
    """The output through gguf-py's own reader: every tensor there once, the key set against `ref`."""
    if not tree or not os.path.isdir(os.path.join(tree, "gguf-py")):
        return [f"gguf-py reader skipped: no llama.cpp tree at {tree!r}"], None
    sys.path[:0] = [tree, os.path.join(tree, "gguf-py")]
    try:
        from gguf import GGUFReader
    except ImportError as e:
        return [f"gguf-py reader unavailable ({e}); skipped"], None
    keys, names = None, []
    meta = R.header(first)[0]
    for p in R.shard_paths(first, meta):
        r = GGUFReader(p, "r")
        if keys is None:
            keys = set(r.fields)
        names += [t.name for t in r.tensors]
    if sorted(names) != sorted(plan_names) or len(set(names)) != len(names):
        raise Refusal(65, "gguf-py reads another tensor set than the plan holds")
    lines = [f"gguf-py reads {len(names)} tensors in {meta.get('split.count', 1)} shards and {len(keys)} keys of the first"]
    if ref:
        rk = set(GGUFReader(ref, "r").fields)
        miss, extra = sorted(rk - keys), sorted(keys - rk)
        lines.append(f"key set vs {os.path.basename(ref)}: {len(rk & keys)} shared, {len(miss)} only in the reference, {len(extra)} only here")
        lines += [f"  only in the reference: {k}" for k in miss] + [f"  only here: {k}" for k in extra]
    return lines, keys


# ---- commands ----

def tensors_of_plan(plan):
    return [(o.name, o.ty, o.dims, o.nbytes) for outs in plan for o in outs]


def parse_shards(spec, count):
    want = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        lo, hi = int(a), int(b or a)
        if lo < 1 or hi > count or lo > hi:
            raise Refusal(64, f"--shards {spec}: the output has {count} shards")
        want |= set(range(lo, hi + 1))
    return sorted(want)


def check_ref(plan, ref):
    """The output's tensor names and dims against a llama.cpp-schema set of the same architecture (names and dims refuse,
    types are counted)."""
    want = {}
    for p in R.shard_paths(ref, R.header(ref)[0]):
        want.update({n: (ty, d) for n, ty, d, _ in R.header(p)[1]})
    mine = {o.name: (o.ty, o.dims) for outs in plan for o in outs}
    only_ref, only_me = sorted(set(want) - set(mine)), sorted(set(mine) - set(want))
    if only_ref or only_me:
        raise Refusal(65, f"tensor names differ from {ref}: {len(only_ref)} only there {only_ref[:3]}, {len(only_me)} only here {only_me[:3]}")
    bad = sorted(n for n in mine if mine[n][1] != want[n][1])
    if bad:
        raise Refusal(65, f"tensor dims differ from {ref}: {len(bad)} tensors, first {bad[0]} {mine[bad[0]][1]} vs {want[bad[0]][1]}")
    types = {}
    for n in mine:
        if mine[n][0] != want[n][0]:
            types[(mine[n][0], want[n][0])] = types.get((mine[n][0], want[n][0]), 0) + 1
    return f"tensor names and dims equal {os.path.basename(ref)}'s ({len(mine)} tensors); type ids differ in {sum(types.values())}: " \
           + ", ".join(f"{n} x here {a} / there {b}" for (a, b), n in sorted(types.items()))


def convert(first, hf_dir, out, tree, ref=None, shards_spec=None, verify_mode="sample", header_fn=None, plan_only=False):
    first = os.path.realpath(first)
    out = os.path.abspath(out)
    shards, c, sites, vals, plan, tables = plan_set(first)
    if c != 0:
        raise Refusal(65, f"{first}: the shard that carries the keys is shard {c + 1}, not the first")
    if ref:
        report_ref = check_ref(plan, ref)
    kvs, report = build_header(first, shards, sites, vals, hf_dir, tree, tensors_of_plan(plan), header_fn)
    version, align = shards[0].version, shards[0].align
    heads = [shard_header(i, plan, kvs, align, version) for i in range(len(plan))]
    key = plan_key(shards, plan, heads[0][0])
    names = out_names(first, len(plan))
    want = parse_shards(shards_spec, len(plan)) if shards_spec else list(range(1, len(plan) + 1))
    if plan_only:
        for i, (outs, (head, _)) in enumerate(zip(plan, heads)):
            print(f"shard {i + 1}/{len(plan)} {names[i]}: {len(outs)} tensors, header {len(head)} bytes, {sum(o.nbytes for o in outs) / 1e9:.2f} GB of tensor data")
        for line in report:
            print(f"  header: {line}")
        if ref:
            print(f"  ref: {report_ref}")
            key_diff({k.decode(): (t, raw) for k, t, raw in kvs}, _kv_map(ref), os.path.basename(ref))
        print(f"plan-only: {sum(o.nbytes for p in plan for o in p) / 1e9:.1f} GB in {len(plan)} shards; nothing written")
        return 0
    if os.path.lexists(out):
        try:
            with open(os.path.join(out, PLAN_FILE)) as f:
                have = json.load(f)
        except (OSError, ValueError):
            raise Refusal(73, f"{out} exists and is not this tool's directory (no {PLAN_FILE})") from None
        if have.get("plan_key") != key:
            raise Refusal(73, f"{out} holds another plan (the source set, the header or the layout changed): remove it or use a new directory")
    else:
        if not os.path.isdir(os.path.dirname(out)):
            raise Refusal(2, f"{os.path.dirname(out)} is not a directory")
        os.mkdir(out)
        with open(os.path.join(out, PLAN_FILE), "w") as f:
            json.dump({"plan_key": key, "source": first, "hf": os.path.abspath(hf_dir), "llama_tree": tree,
                       "llama_commit": llama_commit(tree), "shards": names,
                       "sizes_planned": [len(h[0]) + sum(o.nbytes + (-o.nbytes) % align for o in p) for h, p in zip(heads, plan)]}, f, indent=1)
    print(f"plan: {len(plan)} output shards, {sum(len(p) for p in plan)} tensors, "
          f"{sum(o.nbytes for p in plan for o in p) / 1e9:.1f} GB of tensor data; writing shards {want}")
    for line in report:
        print(f"  header: {line}")
    if ref:
        print(f"  ref: {report_ref}")
        key_diff({k.decode(): (t, raw) for k, t, raw in kvs}, _kv_map(ref), os.path.basename(ref))
    for i in want:
        dst = os.path.join(out, names[i - 1])
        if os.path.exists(dst + ".json"):
            with open(dst + ".json") as f:
                if json.load(f)["header_sha256"] == hashlib.sha256(heads[i - 1][0]).hexdigest() and os.path.exists(dst):
                    print(f"shard {i}/{len(plan)} {names[i - 1]}: written already, skipped")
                    continue
        t = time.time()
        man = write_shard(dst, heads[i - 1][0], heads[i - 1][1], plan[i - 1], f"shard {i}/{len(plan)}", 0)
        with open(dst + ".json", "w") as f:
            json.dump(man, f)
        gb = sum(o.nbytes for o in plan[i - 1]) / 1e9
        print(f"shard {i}/{len(plan)} {names[i - 1]}: {man['size'] / 1e9:.1f} GB in {time.time() - t:.0f} s "
              f"({man['size'] / 1e6 / max(time.time() - t, 1e-9):.0f} MB/s; {gb:.1f} GB of tensor data)", flush=True)
    if all(os.path.exists(os.path.join(out, n + ".json")) for n in names):
        return verify(out, verify_mode == "full", tree, ref, plan=(shards, plan, names))
    print(f"convert: shards {want} written; the other shards are not yet: run again with --shards")
    return 0


def verify(out, full=False, tree=None, ref=None, plan=None):
    out = os.path.abspath(out)
    with open(os.path.join(out, PLAN_FILE)) as f:
        rec = json.load(f)
    tree = tree or rec["llama_tree"]
    if plan is None:
        first_native = rec["source"]
        shards, c, sites, vals, p, tables = plan_set(first_native)
        names = rec["shards"]
        plan = (shards, p, names)
    shards, p, names = plan
    t0 = time.time()
    for i, name in enumerate(names):
        dst = os.path.join(out, name)
        with open(dst + ".json") as f:
            man = json.load(f)
        meta = verify_shard(dst, man, p[i], full)
        if meta.get("split.count") != len(names) or meta.get("split.no") != i:
            raise Refusal(65, f"{dst}: split.no/count {meta.get('split.no')}/{meta.get('split.count')}, expected {i}/{len(names)}")
        if meta.get("split.tensors.count") != sum(len(x) for x in p):
            raise Refusal(65, f"{dst}: split.tensors.count {meta.get('split.tensors.count')}")
        print(f"verify shard {i + 1}/{len(names)}: {len(p[i])} tensors, {'every byte' if full else 'small tensors in full, large by windows'} ok")
    lines, _ = verify_gguf_py(os.path.join(out, names[0]), tree, [o.name for x in p for o in x], ref)
    for l in lines:
        print(f"verify: {l}")
    with open(os.path.join(out, "MANIFEST.json"), "w") as f:
        json.dump({"verified": "full" if full else "sample", "seconds": round(time.time() - t0, 1), "shards": names,
                   "gguf_py": lines}, f, indent=1)
    print(f"verify: PASS ({'full' if full else 'sample'}; {time.time() - t0:.0f} s)")
    return 0


class _Head:
    """The first shard's keys, all `cross_check` and `build_header` read of a native shard."""

    def __init__(self, path):
        self.path = path
        self.version, self.kvs, self.infos, self.start, self.size, self.align = W.raw_header(path)


def _kv_map(path):
    return {k.decode(): (t, raw) for k, t, raw in W.raw_header(path)[1] if not k.startswith(b"split.")}


def key_diff(mine, ref, label):
    """Print the key-set and value differences between two {key: (type, raw)} maps; returns the counts."""
    only_ref, only_me = sorted(set(ref) - set(mine)), sorted(set(mine) - set(ref))
    shared = sorted(set(ref) & set(mine))
    diff = [k for k in shared if mine[k] != ref[k]]
    print(f"key set vs {label}: {len(shared)} shared, {len(only_ref)} only in the reference, {len(only_me)} only here")
    for k in only_ref:
        print(f"  only in the reference: {k}")
    for k in only_me:
        print(f"  only here: {k}")
    print(f"shared keys: {len(shared) - len(diff)} byte-identical, {len(diff)} differ in type or value")
    for k in diff:
        print(f"  differs: {k}: here {_short(decode(*mine[k]))} / reference {_short(decode(*ref[k]))}  (types {mine[k][0]}/{ref[k][0]})")
    return len(only_ref), len(only_me), len(diff)


def keys(first, hf_dir, tree, ref, tensors_from):
    """The header alone, for a native set whose later shards are not written yet: the shapes come from `tensors_from`."""
    first = os.path.realpath(first)
    nat = _Head(first)
    if tensors_from:
        meta = R.header(tensors_from)[0]
        plan_t = []
        for p in R.shard_paths(tensors_from, meta):
            plan_t += [(n, ty, d, R.nbytes(p, n, ty, d)) for n, ty, d, _ in R.header(p)[1]]
    else:
        plan_t = tensors_of_plan(plan_set(first)[4])
    kvs, report = build_header(first, [nat], None, None, hf_dir, tree, plan_t)
    for line in report:
        print(f"header: {line}")
    print(f"header: {len(kvs)} keys from the converter and the native quantize.* record")
    if ref:
        key_diff({k.decode(): (t, raw) for k, t, raw in kvs}, _kv_map(ref), os.path.basename(ref))
    return 0


# ---- the self-test ----

def _stub_header(nat_first):
    """The converter's job for the self-test, done from the synthetic set's own keys (the real converter needs the HF
    folder, torch and transformers): the Engram keys under llama.cpp's spelling, bloomery's own keys and quantize.* left."""
    def fn(hf, tree, file_type, tensors):
        nat = native_kvs(_Head(nat_first))
        out = [(b"general.architecture", 8, struct.pack("<Q", 10) + b"deepseek41"), (b"general.file_type", 4, struct.pack("<I", file_type))]
        for k, (t, raw) in nat.items():
            short = k[len("deepseek41."):] if k.startswith("deepseek41.") else None
            if k.startswith(("split.", "quantize.")) or "bloomery" in k or k in ("general.architecture", "general.file_type"):
                continue
            if k == "deepseek41.mystery":
                continue  # a key the converter knows nothing of
            if short == "engram.offsets":
                primes = decode(*nat["deepseek41.engram.primes"])
                n = len(decode(*nat["deepseek41.engram.layer_ids"]))
                out.append((b"deepseek41.ple.head_offsets", 9, E._pack_array(10, absolute_offsets(primes, n))))
            elif short in RENAMED:
                out.append((("deepseek41." + RENAMED[short]).encode(), t, raw))
            else:
                out.append((k.encode(), t, raw))
        return out
    return fn


def _native_fixture(d, rnd, extra_kv=(), gains_f32=None):
    """A four-shard native set: shard 2 holds site 1's table alone, shard 3 site 3's alone (the output drops it), shards 1
    and 4 the rest; routers and gains are BF16. Returns (first shard, {name: (type, dims, bytes)} of every tensor)."""
    bf = lambda x: struct.pack("<f", x)[2:]
    os.makedirs(d)
    blocks = lambda n: b"".join(E._q3_block(rnd) for _ in range(n))
    grid = lambda n: b"".join(bf(rnd.choice((0.5, -1.5, 3.0, 0.0078125, 1.25, -2.5))) for _ in range(n))
    gain = (lambda: gains_f32 * 512) if gains_f32 else None
    kq = lambda: (F32, [256, 2], gain()) if gain else (BF16, [256, 2], grid(512))
    t = {"token_embd.weight": (F32, [8, 3], bytes(rnd.randrange(256) for _ in range(96))),
         "blk.1.engram_k.weight": kq(), "blk.1.engram_q.weight": kq(), "blk.1.engram_wkv.weight": (E.Q3_K, [512, 3], blocks(6)),
         "blk.1.ffn_gate_inp.weight": (BF16, [8, 4], grid(32)), "blk.2.attn_norm.weight": (F32, [16], bytes(range(64))),
         "blk.1.engram_embd.weight": (E.Q3_K, [256, 26], blocks(26)), "blk.3.engram_embd.weight": (E.Q3_K, [256, 17], blocks(17)),
         "blk.3.engram_k.weight": kq(), "blk.3.engram_q.weight": kq(), "blk.3.engram_wkv.weight": (E.Q3_K, [512, 3], blocks(6)),
         "output.weight": (F32, [8, 2], bytes(rnd.randrange(256) for _ in range(64)))}
    kvs = [E._kv("general.architecture", 8, struct.pack("<Q", 10) + b"deepseek41"), E._kv("general.file_type", 4, struct.pack("<I", 12)),
           E._kv("quantize.imatrix.file", 8, struct.pack("<Q", 3) + b"abc"),
           E._u32(E.full("engram.head_count"), 2), E._u32(E.full("engram.key_length"), 256), E._u32(E.full("engram.max_ngram_size"), 3),
           E._arr(E.full("engram.layer_ids"), 5, [1, 3]), E._arr(E.full("engram.multipliers"), 10, [11, 13, 17, 19, 23, 29]),
           E._arr(E.full("engram.primes"), 10, [3, 5, 7, 11, 2, 3, 5, 7]), E._arr(E.full("engram.offsets"), 10, [0, 3, 8, 15, 0, 2, 5, 10]),
           E._arr(E.full("engram.token_map"), 5, [0, 1, 2, 1]), E._u32(E.full("engram.pad_id"), 2),
           E._kv("tokenizer.bloomery.eog_token_ids", 9, E._pack_array(4, [1]))] + list(extra_kv)
    split = lambda no: [E._kv("split.no", 2, struct.pack("<H", no)), E._kv("split.count", 2, struct.pack("<H", 4)),
                        E._kv("split.tensors.count", 5, struct.pack("<i", len(t)))]
    names = [["token_embd.weight", "blk.1.engram_k.weight", "blk.1.engram_q.weight", "blk.1.engram_wkv.weight", "blk.1.ffn_gate_inp.weight",
              "blk.2.attn_norm.weight"], ["blk.1.engram_embd.weight"], ["blk.3.engram_embd.weight"],
             ["blk.3.engram_k.weight", "blk.3.engram_q.weight", "blk.3.engram_wkv.weight", "output.weight"]]
    for i, group in enumerate(names):
        R.write_gguf(os.path.join(d, f"m-{i + 1:05d}-of-00004.gguf"), (kvs if i == 0 else []) + split(i), [(n,) + t[n] for n in group])
    return os.path.join(d, "m-00001-of-00004.gguf"), t


def self_test():
    ok = True

    def check_(name, cond, detail=""):
        nonlocal ok
        print(f"  {'ok  ' if cond else 'FAIL'} {name}" + ("" if cond else f": {detail}"))
        ok &= bool(cond)

    def refused(what, fn, code, frag):
        try:
            fn()
            check_(f"refuses {what}", False, "no refusal")
        except Refusal as e:
            check_(f"refuses {what}", e.code == code and frag in str(e), f"{e.code} {e}")

    def quiet(fn, *a, **kw):
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*a, **kw)

    global SMALL, WINDOW
    small0, window0 = SMALL, WINDOW
    try:
        all16 = b"".join(struct.pack("<H", w) for w in range(65536))
        wide = bf16_to_f32(all16)
        check_("BF16 -> f32 widening is the exact bit shift for all 65536 words (NaNs, infinities, subnormals included)",
               all(wide[4 * w:4 * w + 4] == struct.pack("<I", w << 16) for w in range(65536)))
        with tempfile.TemporaryDirectory() as d:
            rnd = random.Random(5)
            first, t = _native_fixture(os.path.join(d, "src"), rnd)
            fn = _stub_header(first)
            out = os.path.join(d, "out")
            rc = quiet(convert, first, "unused-hf", out, None, header_fn=fn)
            names = sorted(n for n in os.listdir(out) if n.endswith(".gguf"))
            shs = [os.path.join(out, n) for n in names]
            got, order = {}, []
            for sh in shs:
                for n, ty, dims, off in R.header(sh)[1]:
                    got[n] = _tensor_of([sh], n)
                    order.append(n)
            check_("one output shard per native shard but the one left with no tensor: 3 shards, renumbered", rc == 0 and names == [
                "m-llama-00001-of-00003.gguf", "m-llama-00002-of-00003.gguf", "m-llama-00003-of-00003.gguf"], names)
            check_("tensors: the table at site 1's place, gates at the k's, kvs at the wkv's, the q's and site 3's table gone", order == [
                "token_embd.weight", "blk.1.engram_gate.weight", "blk.1.engram_kv.weight", "blk.1.ffn_gate_inp.weight",
                "blk.2.attn_norm.weight", E.CONCAT, "blk.3.engram_gate.weight", "blk.3.engram_kv.weight", "output.weight"], order)
            check_("per_layer_token_embd is site 1's rows then site 3's, the bytes copied",
                   got[E.CONCAT] == (E.Q3_K, [256, 43], t["blk.1.engram_embd.weight"][2] + t["blk.3.engram_embd.weight"][2]), got[E.CONCAT][:2])
            inp = t["blk.1.ffn_gate_inp.weight"][2]
            check_("ffn_gate_inp is F32, every BF16 value widened to its exact f32", got["blk.1.ffn_gate_inp.weight"] ==
                   (F32, [8, 4], b"".join(b"\0\0" + inp[i:i + 2] for i in range(0, len(inp), 2))), got["blk.1.ffn_gate_inp.weight"][:2])
            for L in (1, 3):
                qv = E.gain_values("q", "q", t[f"blk.{L}.engram_q.weight"][0], t[f"blk.{L}.engram_q.weight"][2])
                kv = E.gain_values("k", "k", t[f"blk.{L}.engram_k.weight"][0], t[f"blk.{L}.engram_k.weight"][2])
                check_(f"site {L}: engram_gate is q * k in F32", got[f"blk.{L}.engram_gate.weight"] ==
                       (F32, [256, 2], struct.pack("<512f", *(a * b for a, b in zip(qv, kv)))))
                check_(f"site {L}: engram_kv is the wkv, renamed", got[f"blk.{L}.engram_kv.weight"] == t[f"blk.{L}.engram_wkv.weight"])
            check_("every other tensor is copied unchanged", all(got[n] == t[n] for n in ("token_embd.weight", "blk.2.attn_norm.weight", "output.weight")))
            meta = R.header(shs[0])[0]
            check_("split keys name the compacted set", [R.header(x)[0]["split.no"] for x in shs] == [0, 1, 2]
                   and all(R.header(x)[0]["split.count"] == 3 and R.header(x)[0]["split.tensors.count"] == 9 for x in shs))
            check_("the native quantize.* record is carried; bloomery's own key and the engram.* spellings are not",
                   meta.get("quantize.imatrix.file") == b"abc" and "tokenizer.bloomery.eog_token_ids" not in meta
                   and not [k for k in meta if k.startswith("deepseek41.engram.") and k not in ("deepseek41.engram.pad_token_id", "deepseek41.engram.token_map")]
                   and meta["deepseek41.ple.head_offsets"] is None, sorted(meta))
            _, kvs, *_ = W.raw_header(shs[0])
            kvm = {k.decode(): (tt, raw) for k, tt, raw in kvs}
            check_("ple.head_offsets are absolute (site 3 continues after site 1's 26 rows)",
                   decode(*kvm["deepseek41.ple.head_offsets"]) == [0, 3, 8, 15, 26, 28, 31, 36], decode(*kvm["deepseek41.ple.head_offsets"]))
            check_("PLAN.json and a manifest per shard", os.path.exists(os.path.join(out, PLAN_FILE)) and all(os.path.exists(x + ".json") for x in shs)
                   and os.path.exists(os.path.join(out, "MANIFEST.json")))
            before = os.path.getmtime(shs[0])
            quiet(convert, first, "unused-hf", out, None, header_fn=fn)
            check_("a second run skips the shards written", os.path.getmtime(shs[0]) == before)
            refused("a directory that is not this tool's", lambda: quiet(convert, first, "x", d, None, header_fn=fn), 73, "not this tool's")
            # FAIL-first: a flipped byte in a small tensor, then in a window of a large one
            start, off = R.header(shs[0])[2], [x for x in R.header(shs[0])[1] if x[0] == "token_embd.weight"][0][3]
            with open(shs[0], "r+b") as f:
                f.seek(start + off)
                b0 = f.read(1)
                f.seek(start + off)
                f.write(bytes([b0[0] ^ 1]))
            refused("a flipped byte in a tensor verified in full", lambda: quiet(verify, out, False, None, None), 65, "does not hash")
            with open(shs[0], "r+b") as f:
                f.seek(start + off)
                f.write(b0)
            check_("with the byte restored the output verifies in full", quiet(verify, out, True, None, None) == 0)
            SMALL, WINDOW = 1000, 64  # the table part (2860 bytes) is now "large": checked by windows
            s2 = shs[1]
            start2, off2 = R.header(s2)[2], [x for x in R.header(s2)[1] if x[0] == E.CONCAT][0][3]
            with open(s2, "r+b") as f:
                f.seek(start2 + off2)
                b1 = f.read(1)
                f.seek(start2 + off2)
                f.write(bytes([b1[0] ^ 1]))
            refused("a flipped first byte of a large tensor (windowed check)", lambda: quiet(verify, out, False, None, None), 65, "differs from")
            with open(s2, "r+b") as f:
                f.seek(start2 + off2)
                f.write(b1)
            check_("with it restored the windowed check passes", quiet(verify, out, False, None, None) == 0)
            SMALL, WINDOW = small0, window0
            # the header cross-check
            def bad_mult(hf, tree, ft, tensors):
                return [(k, tt, E._pack_array(10, [11, 13, 17, 19, 23, 31]) if k == b"deepseek41.ple.layer_multipliers" else raw)
                        for k, tt, raw in fn(hf, tree, ft, tensors)]
            refused("a converter header whose multipliers differ from the native's",
                    lambda: quiet(convert, first, "x", os.path.join(d, "bad1"), None, header_fn=bad_mult), 65, "ple.layer_multipliers")
            f2, _ = _native_fixture(os.path.join(d, "src2"), random.Random(6), extra_kv=[E._u32("deepseek41.mystery", 7)])
            refused("a native key neither mapped nor dropped", lambda: quiet(convert, f2, "x", os.path.join(d, "bad2"), None, header_fn=_stub_header(f2)),
                    65, "deepseek41.mystery")
            f3, _ = _native_fixture(os.path.join(d, "src3"), random.Random(7), gains_f32=struct.pack("<f", 1.0000001))
            refused("gains whose f32 product is not exact", lambda: quiet(convert, f3, "x", os.path.join(d, "bad3"), None, header_fn=_stub_header(f3)),
                    65, "not exactly representable")
            check_("a refusal before the write leaves no output directory", not os.path.exists(os.path.join(d, "bad3")))
            part = os.path.join(d, "part")
            quiet(convert, first, "x", part, None, shards_spec="2", header_fn=fn)
            check_("--shards 2 writes only shard 2", sorted(n for n in os.listdir(part) if n.endswith(".gguf")) == [names[1]])
            quiet(convert, first, "x", part, None, shards_spec="1,3", header_fn=fn)
            check_("--shards 1,3 later completes the set and verifies it", os.path.exists(os.path.join(part, "MANIFEST.json")))
        # cross_check on the converter's spellings
        sc = lambda v: (4, struct.pack("<I", v))
        st = lambda v: (8, struct.pack("<Q", len(v)) + v)
        ar = lambda et, vs: (9, E._pack_array(et, vs))
        nat = {"deepseek41.expert_gating_func": st(b"sqrtsoftplus"), "deepseek41.swiglu_clamp_exp": (6, struct.pack("<f", 10.0)),
               "deepseek41.attention.compress_ratios": ar(4, [0, 2, 2]), "deepseek41.attention.candidate_block_size": sc(8),
               "tokenizer.ggml.pre": st(b"deepseek-v3"), "tokenizer.ggml.token_type": ar(5, [3, 1, 1]), "deepseek41.vocab_size": sc(3),
               "tokenizer.ggml.tokens": ar(8, []) if False else (9, struct.pack("<IQ", 8, 3) + b"".join(struct.pack("<Q", 1) + c for c in (b"a", b"b", b"c")))}
        conv = {"deepseek41.expert_gating_func": sc(4), "deepseek41.swiglu_clamp_exp": ar(6, [10.0, 10.0, 10.0]),
                "deepseek41.attention.compress_ratios": ar(5, [0, 2, 2]), "deepseek41.attention.indexer.candidate_block_size": sc(8),
                "tokenizer.ggml.pre": st(b"joyai-llm"), "tokenizer.ggml.token_type": ar(5, [3, 1, 3]),
                "tokenizer.ggml.tokens": nat["tokenizer.ggml.tokens"]}
        carried, report = cross_check(nat, conv)
        check_("cross-check: the gating string is 4, the clamp scalar is the array, u32 ratios are i32 ratios, the candidate key is renamed",
               carried == [] and any("tokenizer.ggml.pre" in l for l in report) and any("token_type" in l and "1 of 3" in l for l in report), report)
        conv["deepseek41.expert_gating_func"] = sc(1)
        refused("a gating function that is not the native's", lambda: cross_check(nat, conv), 65, "expert_gating_func")
        conv["deepseek41.expert_gating_func"] = sc(4)
        conv["deepseek41.swiglu_clamp_exp"] = ar(6, [10.0, 9.0, 10.0])
        refused("a clamp array that is not the native scalar", lambda: cross_check(nat, conv), 65, "swiglu_clamp_exp")
    finally:
        SMALL, WINDOW = small0, window0
    return ok


def _tensor_of(paths, want):
    for path in paths:
        _, tensors, start, _, _ = R.header(path)
        for name, ty, dims, off in tensors:
            if name == want:
                with open(path, "rb") as f:
                    f.seek(start + off)
                    return ty, dims, f.read(R.nbytes(path, name, ty, dims))
    return None


def main(argv):
    try:
        if argv[:1] == ["--self-test"]:
            ok = self_test()
            print(f"ds41-to-llama-schema self-test: {'PASS' if ok else 'FAIL'}")
            return 0 if ok else 1
        opts = {"--llama-tree": DEFAULT_LLAMA_TREE, "--ref": None, "--shards": None, "--verify": "sample", "--tensors-from": None}
        args, flags, rest = [], set(), list(argv[1:])
        while rest:
            a = rest.pop(0)
            if a in opts:
                if not rest:
                    raise Refusal(64, f"{a} takes a value")
                opts[a] = rest.pop(0)
            elif a in ("--full", "--plan-only"):
                flags.add(a)
            elif a.startswith("--"):
                raise Refusal(64, f"unknown option {a}")
            else:
                args.append(a)
        cmd = argv[:1]
        if cmd == ["convert"] and len(args) == 3:
            if opts["--verify"] not in ("sample", "full"):
                raise Refusal(64, "--verify takes sample or full")
            return convert(args[0], args[1], args[2], opts["--llama-tree"], opts["--ref"], opts["--shards"], opts["--verify"],
                           plan_only="--plan-only" in flags)
        if cmd == ["keys"] and len(args) == 2:
            return keys(args[0], args[1], opts["--llama-tree"], opts["--ref"], opts["--tensors-from"])
        if cmd == ["verify"] and len(args) == 1:
            return verify(args[0], "--full" in flags, opts["--llama-tree"] if opts["--llama-tree"] != DEFAULT_LLAMA_TREE else None, opts["--ref"])
        raise Refusal(64, "usage:\n" + "\n".join(__doc__.split("\n\n")[1].splitlines()))
    except Refusal as e:
        print(f"ds41-to-llama-schema.py: {e}", file=sys.stderr)
        return e.code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
