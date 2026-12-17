#!/usr/bin/env python3
"""Cut a small real-value fixture folder out of the Mistral 5 Nano consolidated checkpoint (numpy only).

The cut keeps the checkpoint's own format: `params.json`, `consolidated-0000I-of-0000J.safetensors` shards and
`consolidated.safetensors.index.json`, with the original tensor names and the original sublayer indices (a prefix
of the pattern, so no renumbering). What it changes, and records in `cut.json` beside the weights:

  * `--sublayers N`   the first N characters of `hybrid_layer_pattern` (params.json: `n_layers`, the pattern, the
                      `dsa.sharing` list, all cut to N). A mixer whose FFN character falls outside the cut loses the
                      FFN tensors the checkpoint stores under the mixer's index (experts, gate, ffn_norm, ...).
  * `--experts all`   keeps every routed expert (the cut is then an exact prefix of the real model: its residual
                      taps at the kept sublayers equal the real model's on the same token ids).
    `--experts K`     keeps K per MoE layer, chosen as the most-picked on a prompt of a real dump (`--pick-from
                      TAPS_DIR:PROMPT`) or the first K; experts are renumbered 0..K-1, `gate.weight` and
                      `router_biases` keep the matching rows, params.json `moe.num_experts` becomes K. `cut.json`
                      lists the original ids per layer.
  * `--vocab-from TAPS_DIR:p8,p64,p300 --prompts P.json`   keeps only the embedding and head rows of the ids those
                      prompts use plus the first 1000 (special) ids plus every id in the dumps' top-20 lists, renumbered
                      in ascending original order (`vocab_map` in cut.json); `prompts.cut.json` holds the prompts
                      in the new id space. Without it the full 262,144-row embedding and head are copied (3.2 GB).
  * `vision_encoder` and `mtp` are set to null in params.json and their tensors are not copied.

usage: cut.py --src DIR --dst DIR --sublayers N [--experts all|K] [--pick-from TAPS:PROMPT]
              [--vocab-from TAPS:p8,p64,p300 --prompts P.json] [--shard-bytes 1000000000]
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

DT = {"BF16": 2, "F32": 4, "U8": 1, "F16": 2, "I32": 4, "I64": 8}
GLOBALS = ("tok_embeddings.weight", "output.weight", "norm.weight", "wide_residual_readout.read_logit")
SPECIALS = 1000


class Src:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.params = json.loads((self.dir / "params.json").read_text())
        self.map = json.loads((self.dir / "consolidated.safetensors.index.json").read_text())["weight_map"]
        self.mm, self.hdr = {}, {}
        for s in sorted(set(self.map.values())):
            with open(self.dir / s, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                h = json.loads(f.read(n))
            h.pop("__metadata__", None)
            self.hdr[s] = (8 + n, h)
            self.mm[s] = np.memmap(self.dir / s, dtype=np.uint8, mode="r")

    def meta(self, name):
        e = self.hdr[self.map[name]][1][name]
        return e["dtype"], e["shape"]

    def raw(self, name):
        """uint8 view of the tensor's bytes."""
        s = self.map[name]
        base, h = self.hdr[s]
        a, b = h[name]["data_offsets"]
        return self.mm[s][base + a : base + b]

    def rows(self, name):
        dt, shape = self.meta(name)
        return self.raw(name).reshape(shape[0], -1), dt, shape


def walk_pattern(pat):
    blocks = []
    for i, c in enumerate(pat):
        if c in "M*":
            blocks.append(dict(mk=c, mi=i, fk=None, fi=None))
        else:
            assert c in "E-" and blocks and blocks[-1]["fk"] is None, f"bad pattern char {c!r} at {i}"
            blocks[-1].update(fk=c, fi=i)
    return blocks


ATTN = ("attention.", "attention_connection.", "attention_norm.")


def plan_tensors(src, n_sub):
    """-> (kept tensor names in the source index order, dict moe_layers {mixer idx: ffn idx})."""
    blocks = walk_pattern(src.params["hybrid_layer_pattern"])
    owner = {}  # layer index -> (block, role)
    for b in blocks:
        owner[b["mi"]] = (b, "mixer")
        if b["fk"] == "-":
            owner[b["fi"]] = (b, "dense")
    keep, moe = [], {}
    for b in blocks:
        if b["mi"] < n_sub and b["fk"] == "E" and b["fi"] < n_sub:
            moe[b["mi"]] = b["fi"]
    for name in src.map:
        if name in GLOBALS:
            keep.append(name)
            continue
        m = re.match(r"layers\.(\d+)\.(.*)$", name)
        if not m:
            continue  # mtp_*, vision, patch merger, adapters
        i, rest = int(m[1]), m[2]
        if i >= n_sub:
            continue
        if i not in owner:
            raise ValueError(f"tensor {name} sits under index {i}, which owns nothing in the pattern")
        b, role = owner[i]
        if role == "dense":
            keep.append(name)
        elif rest.startswith(ATTN):
            keep.append(name)
        elif b["fk"] == "E" and b["fi"] < n_sub:
            keep.append(name)
        # else: FFN tensors of a mixer whose FFN character is outside the cut
    return keep, moe


def pick_experts(a, moe, n_exp):
    """per MoE layer (keyed by the E sublayer index): the list of original expert ids to keep, in new-id order."""
    if a.experts == "all":
        return {fi: list(range(n_exp)) for fi in moe.values()}
    k = int(a.experts)
    counts = {}
    if a.pick_from:
        from safetensors.numpy import load_file

        folder, prompt = a.pick_from.split(":")
        d = load_file(str(Path(folder) / f"{prompt}.safetensors"))
        for fi in moe.values():
            counts[fi] = np.bincount(d[f"pass0.router_ids.{fi}"].reshape(-1).astype(np.int64), minlength=n_exp)
    out = {}
    for fi in moe.values():
        c = counts.get(fi, np.zeros(n_exp, dtype=np.int64))
        order = sorted(range(n_exp), key=lambda e: (-int(c[e]), e))  # most picked first, ties to the lower id
        out[fi] = sorted(order[:k])
    return out


def pick_vocab(a, src):
    if not a.vocab_from:
        return None
    from safetensors.numpy import load_file

    folder, names = a.vocab_from.split(":")
    prompts = json.loads(Path(a.prompts).read_text())
    ids = set(range(SPECIALS))
    for n in names.split(","):
        ids.update(prompts[n]["ids"])
        d = load_file(str(Path(folder) / f"{n}.safetensors"))
        for k, v in d.items():
            if k.endswith("top20_ids") or k == "gen_ids":
                ids.update(int(x) for x in v.reshape(-1))
    ids = sorted(ids)
    if ids[-1] >= src.params["vocab_size"]:
        raise SystemExit(f"cut.py: token id {ids[-1]} is outside the checkpoint's vocab_size {src.params['vocab_size']}")
    return ids


class Writer:
    """Streams tensors into safetensors shards of at most `shard_bytes`, then the index."""

    def __init__(self, dst, shard_bytes):
        self.dst, self.limit = Path(dst), shard_bytes
        self.entries = []  # (name, dtype, shape, nbytes, producer)

    def add(self, name, dtype, shape, producer):
        n = int(np.prod(shape, dtype=np.int64)) * DT[dtype]
        self.entries.append((name, dtype, list(shape), n, producer))

    def flush(self):
        shards, cur, size = [], [], 0
        for e in self.entries:
            if cur and size + e[3] > self.limit:
                shards.append(cur)
                cur, size = [], 0
            cur.append(e)
            size += e[3]
        if cur:
            shards.append(cur)
        wm, total = {}, 0
        for k, sh in enumerate(shards, 1):
            fn = f"consolidated-{k:05d}-of-{len(shards):05d}.safetensors"
            hdr, off = {}, 0
            for name, dt, shape, n, _ in sh:
                hdr[name] = dict(dtype=dt, shape=shape, data_offsets=[off, off + n])
                off += n
                wm[name] = fn
            hb = json.dumps(hdr, separators=(",", ":")).encode()
            hb += b" " * ((8 - len(hb) % 8) % 8)
            with open(self.dst / fn, "wb") as f:
                f.write(len(hb).to_bytes(8, "little"))
                f.write(hb)
                for name, dt, shape, n, prod in sh:
                    buf = np.ascontiguousarray(prod())
                    assert buf.nbytes == n, (name, buf.nbytes, n)
                    f.write(buf.reshape(-1).view(np.uint8).data)
            total += off
            print(f"[cut] {fn}: {len(sh)} tensors, {off/1e6:.1f} MB")
        (self.dst / "consolidated.safetensors.index.json").write_text(json.dumps(dict(metadata=dict(total_size=total), weight_map=wm), indent=1))
        return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--sublayers", type=int, required=True)
    ap.add_argument("--experts", default="all")
    ap.add_argument("--pick-from")
    ap.add_argument("--vocab-from")
    ap.add_argument("--prompts")
    ap.add_argument("--shard-bytes", type=int, default=1_000_000_000)
    a = ap.parse_args()
    src = Src(a.src)
    p = json.loads(json.dumps(src.params))
    n_sub = a.sublayers
    if not 0 < n_sub <= p["n_layers"]:
        raise SystemExit(f"cut.py: --sublayers {n_sub} outside 1..{p['n_layers']} (the checkpoint's n_layers)")
    keep, moe = plan_tensors(src, n_sub)
    n_exp = p["moe"]["num_experts"]
    if a.experts != "all":
        if not a.experts.isdigit() or not 0 < int(a.experts) <= n_exp:
            raise SystemExit(f"cut.py: --experts {a.experts!r} is neither 'all' nor a count in 1..{n_exp}")
        if not moe:
            raise SystemExit(f"cut.py: --experts {a.experts} given, but the first {n_sub} sublayers hold no MoE layer to cut")
    elif a.pick_from:
        raise SystemExit("cut.py: --pick-from only applies to --experts K")
    if bool(a.vocab_from) != bool(a.prompts):
        raise SystemExit("cut.py: --vocab-from and --prompts go together (the cut writes prompts.cut.json in the new id space)")
    sel = pick_experts(a, moe, n_exp)
    vocab = pick_vocab(a, src)
    dst = Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    w = Writer(dst, a.shard_bytes)
    exp_re = re.compile(r"layers\.(\d+)\.experts\.(\d+)\.(.*)$")
    # a MoE layer's tensors are stored under the mixer index; `sel` is keyed by the E index
    by_mixer = {mi: sel[fi] for mi, fi in moe.items()}
    for name in keep:
        dt, shape = src.meta(name)
        m = exp_re.match(name)
        if m:
            mi, e = int(m[1]), int(m[2])
            ids = by_mixer[mi]
            if e not in ids:
                continue
            new = f"layers.{mi}.experts.{ids.index(e)}.{m[3]}"
            w.add(new, dt, shape, lambda n=name: src.raw(n))
        elif re.match(r"layers\.\d+\.(gate\.weight|router_biases)$", name) and a.experts != "all":
            mi = int(name.split(".")[1])
            ids = by_mixer[mi]
            rows, _, shp = src.rows(name)
            w.add(name, dt, [len(ids)] + shape[1:], lambda r=rows, i=ids: r[i])
        elif name in ("tok_embeddings.weight", "output.weight") and vocab is not None:
            rows, _, shp = src.rows(name)
            w.add(name, dt, [len(vocab), shape[1]], lambda r=rows: r[vocab])
        else:
            w.add(name, dt, shape, lambda n=name: src.raw(n))
    # params.json for the cut
    p["n_layers"] = n_sub
    p["hybrid_layer_pattern"] = p["hybrid_layer_pattern"][:n_sub]
    p["dsa"]["sharing"] = ",".join(p["dsa"]["sharing"].split(",")[:n_sub])
    p["vision_encoder"] = None
    p["mtp"] = None
    if a.experts != "all":
        p["moe"]["num_experts"] = int(a.experts)
    if vocab is not None:
        p["vocab_size"] = len(vocab)
    (dst / "params.json").write_text(json.dumps(p, indent=2))
    total = w.flush()
    man = dict(
        source=str(a.src), sublayers=n_sub, pattern=p["hybrid_layer_pattern"], experts=a.experts, total_bytes=total,
        moe_layers={str(fi): ids for fi, ids in sel.items()},
        vocab_map=vocab, note="tensor names and sublayer indices are the checkpoint's; experts are renumbered 0..K-1 when K < 512 (moe_layers lists the original ids, keyed by the E sublayer index)",
    )
    (dst / "cut.json").write_text(json.dumps(man))
    if vocab is not None and a.prompts:
        inv = {o: i for i, o in enumerate(vocab)}
        pr = json.loads(Path(a.prompts).read_text())
        out = {k: dict(ids=[inv[i] for i in v["ids"]], orig_ids=v["ids"]) for k, v in pr.items() if k in a.vocab_from.split(":")[1].split(",")}
        (dst / "prompts.cut.json").write_text(json.dumps(out, indent=1))
    print(f"[cut] wrote {dst}: {total/1e9:.3f} GB, {len(w.entries)} tensors, sublayers {n_sub}, moe layers {sorted(moe)}, vocab {len(vocab) if vocab else p['vocab_size']}")


if __name__ == "__main__":
    main()
