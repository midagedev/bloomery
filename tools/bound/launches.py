"""What a trace and a model file say of a verify pass: its launches, which read which, and the weights they read."""
import importlib.util
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict

HEAD = -1

WEIGHTS = {  # role: the tensors of its layer that a launch of it reads
    "attn_norm": ["hc_attn_norm"], "attn_up": ["hc_attn_up"], "ffn_norm": ["hc_ffn_norm"], "ffn_up": ["hc_ffn_up"],
    "attn_down": ["hc_attn_down", "hc_attn_inject", "hc_attn_down_inject"],
    "ffn_down": ["hc_ffn_down", "hc_ffn_inject", "hc_ffn_down_inject"],
    "ba": ["ssm_alpha", "ssm_beta", "ssm_beta_alpha"], "conv": ["ssm_conv1d"], "out": ["ssm_out", "attn_output"],
    "router": ["ffn_gate_inp"], "shared_gate_up": ["ffn_gate_shexp", "ffn_up_shexp"], "shared_down": ["ffn_down_shexp"],
    "indexer": ["indexer.q_proj", "indexer.k_proj"], "q": ["attn_q"], "kv": ["attn_k", "attn_v"],
    "ple_key": ["ple_key"], "ple_value": ["ple_value"],
}
HEAD_WEIGHTS = {"attn_down": "output_hc_down", "attn_up": "output_hc_up", "output": "output"}


# ---- What is read


def tensors_of(path):
    """(name, shape, bytes) of each tensor: of a GGUF file or the first of its shards, or as a sample has them."""
    if path.endswith(".json"):
        return json.load(open(path))
    at = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref", "gguf-ranges.py")
    loader = importlib.util.spec_from_file_location("gguf_ranges", at)
    gguf = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(gguf)
    out = []
    for shard in gguf.shard_paths(path, gguf.header(path)[0]):
        out += [(name, shape, gguf.nbytes(shard, name, kind, shape)) for name, kind, shape, _ in gguf.header(shard)[1]]
    return out


def header(tensors):
    """{(layer, tensor): bytes}, with layer -1 for the tensors of none; the experts a layer; the layers a pass runs."""
    held, experts = defaultdict(float), 0
    for name, shape, size in tensors:
        layer, kind = re.match(r"(?:blk\.(\d+)\.)?(.*?)(?:\.weight|\.bias)?$", name).groups()
        held[int(layer) if layer else HEAD, kind] += size
        if kind == "ffn_gate_exps":
            experts = shape[-1]
    return held, experts, trunk(tensors)


def trunk(tensors):
    """The layers of experts but the draft head's, which have `nextn` tensors."""
    kinds = defaultdict(set)
    for tensor in tensors:
        if found := re.match(r"blk\.(\d+)\.(.*)", tensor[0]):
            kinds[int(found[1])].add(found[2].split(".")[0])
    return sum("ffn_gate_exps" in it and "nextn" not in it for it in kinds.values())


def kernels(path):
    """(start ns, end ns, name, stream, launch) of each kernel, by its start."""
    if path.endswith(".tsv"):
        rows = (line.rstrip("\n").split("\t") for line in open(path))
        return [(int(a), int(b), name, int(stream), int(launch)) for a, b, name, stream, launch in rows]
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    names = dict(db.execute("select id, value from StringIds"))
    asked = "select start, end, shortName, streamId, correlationId from CUPTI_ACTIVITY_KIND_KERNEL order by start"
    return [(a, b, names[name], stream, launch) for a, b, name, stream, launch in db.execute(asked)]


def passes(rows, layers):
    """Each launched graph that is a pass over all layers: {(stream, n-th on it): (start us, end us, name)}."""
    graphs = defaultdict(list)
    for row in rows:
        graphs[row[4]].append(row)
    whole = [g for g in graphs.values() if sum("router" in row[2] for row in g) == layers]
    if not whole:
        sys.exit(f"bound.py: the trace has no graph with {layers} routers")
    streams = Counter(frozenset(row[3] for row in g) for g in whole).most_common(1)[0][0]
    out = []
    for g in whole:
        if {row[3] for row in g} == streams:
            seen, nodes = Counter(), {}
            for start, end, name, stream, _ in g:
                nodes[stream, seen[stream]] = ((start - g[0][0]) / 1e3, (end - g[0][0]) / 1e3, name)
                seen[stream] += 1
            out.append(nodes)
    return [p for p in out if p.keys() == out[0].keys()]


# ---- What reads what


def sections(order, name):
    """The nodes of each layer, and of the head behind them: one begins at every other norm of the streams."""
    out, norms, opened = [], 0, False
    for k in order:
        if "combine" in name[k]:
            out.append([])
            opened = True
        elif name[k].startswith("hc_") and "norm" in name[k]:
            if norms % 2 == 0 and not opened:
                out.append([])
            norms, opened = norms + 1, False
        if out:
            out[-1].append(k)
    return out


class Graph:
    """reads[k]: the nodes whose results k reads. role[k] and layer[k]: what k is, by its name and its place."""

    def __init__(self, order, name):
        self.name, self.reads, self.role, self.layer = name, {}, {}, {}
        self.at = 0
        self.put(order[0], "embed")
        before = [order[0]]
        for self.at, nodes in enumerate(sections(order, name)):
            before = self.section(nodes, before)

    def put(self, k, role, *reads):
        self.role[k], self.reads[k], self.layer[k] = role, [r for r in reads if r], self.at
        return k

    def section(self, nodes, before):
        norms = [i for i, k in enumerate(nodes) if self.name[k].startswith("hc_") and "norm" in self.name[k]]
        if "combine" in self.name[nodes[0]]:
            combine = self.put(nodes[0], "combine", *before)
            key, value = self.put(nodes[1], "ple_key"), self.put(nodes[2], "ple_value")
            before = [self.put(nodes[4], "ple_conv", self.put(nodes[3], "ple_gate", key, value, combine))]
        if len(norms) == 1:
            self.at = HEAD
        up = self.site("attn", nodes[norms[0] :], before)
        if self.at == HEAD:
            for k in nodes[norms[0] + 3 :]:
                product = re.search(r"gemv|_cols\d|w8a16", self.name[k]) and "quantize" not in self.name[k]
                up = self.put(k, "output" if product else "tail", up)
            return [up]
        mixed = self.mixer(nodes[norms[0] + 3 : norms[1]], up)
        return [self.experts(nodes[norms[1] + 3 :], self.site("ffn", nodes[norms[1] :], [mixed]))]

    def site(self, which, nodes, before):
        norm = self.put(nodes[0], f"{which}_norm", *before)
        return self.put(nodes[2], f"{which}_up", self.put(nodes[1], f"{which}_down", norm))

    def mixer(self, nodes, up):
        """A delta or an attention layer: `products` are its first products in order, `at` the chain's last node."""
        delta = any("gdn" in self.name[k] for k in nodes)
        kinds = ("ba", "qkv", "z") if delta else ("indexer", "q", "kv", "kv")
        quants, products, at, pooled = {}, [], None, None
        for k in nodes:
            n = self.name[k]
            if "stream_mean" in n:
                self.put(k, "draft_tap", self.reads[up][0])
            elif "quantize" in n:
                late = at and self.role[at] in ("norm_gate", "merge")
                quants[k[0]] = quants["last"] = self.put(k, "quant", at if late else up)
            elif n.startswith("gdn_conv"):
                at = conv = self.put(k, "conv", products[1])
            elif n.startswith("gdn_delta"):
                at = self.put(k, "delta", conv, products[0])
            elif "norm_gate" in n:
                at = self.put(k, "norm_gate", at, products[2])
            elif "qsa" in n:
                pooled = self.put(k, "qsa", products[0] if "qsa_pool" in n else pooled)
            elif "head_norm" in n:
                at = self.put(k, "qk_norm", *products)
            elif "seg" in n:
                at = self.put(k, "attend", at, pooled)
            elif "merge" in n:
                at = self.put(k, "merge", at)
            elif k == nodes[-1]:
                through = self.role[at] == "merge" and self.reads[quants["last"]] == [at]
                at = self.put(k, "out", quants["last"] if through else at)
            else:
                kind = kinds[len(products)]
                first = kind in ("ba", "indexer")
                products.append(self.put(k, kind, up if first else quants.get(k[0], quants["last"])))
        return at

    def experts(self, nodes, up):
        """The routed experts, on the card and behind the host's handoff, and the shared one beside them."""
        quants, gates, swiglu, shared, last = {}, [], None, None, None
        routed = [("router", "router"), ("handoff", "handoff"), ("gate_up", "expert_gate_up"),
                  ("q5_quantize", "expert_quant"), ("down_join", "expert_down"), ("_sel", "expert_down"),
                  ("card_acc", "expert_sum"), ("shared_add", "join")]  # fmt: skip
        for k in nodes:
            role = next((role for part, role in routed if part in self.name[k]), None)
            if role:
                joins = "down_join" in self.name[k] or role == "join"
                last = self.put(k, role, last or up, shared if joins else None)
            elif "quantize" in self.name[k]:
                quants[k[0]] = quants["last"] = self.put(k, "quant", up)
            elif "swiglu" in self.name[k]:
                swiglu = self.put(k, "swiglu", *gates)
            elif swiglu:
                shared = self.put(k, "shared_down", swiglu)
            else:
                gates.append(self.put(k, "shared_gate_up", quants.get(k[0], quants["last"])))
        return last

    def order(self):
        """The nodes, each behind all it reads."""
        done = {}

        def visit(k):
            if k not in done:
                for r in self.reads[k]:
                    visit(r)
                done[k] = True

        sys.setrecursionlimit(10000)
        for k in self.reads:
            visit(k)
        return list(done)

    def bytes(self, held, experts, rows_on_card):
        """The weight bytes each node reads. Rows that share an expert are counted each, so this is the most it can be."""
        alike = Counter((self.layer[k], r) for k, r in self.role.items())
        gated = any(kind == "attn_qkv_gate" for _, kind in held)
        out = {}
        for k, r in self.role.items():
            at = self.layer[k]
            if at == HEAD:
                out[k] = held[HEAD, HEAD_WEIGHTS[r]] if r in HEAD_WEIGHTS else 0.0
            elif r in ("qkv", "z") and gated:
                out[k] = held[at, "attn_qkv_gate"] * (2 / 3 if r == "qkv" else 1 / 3)
            elif r in ("qkv", "z"):
                out[k] = held[at, "attn_qkv" if r == "qkv" else "attn_gate"]
            elif r == "expert_gate_up":
                out[k] = rows_on_card * (held[at, "ffn_gate_exps"] + held[at, "ffn_up_exps"]) / experts
            elif r == "expert_down":
                out[k] = rows_on_card * held[at, "ffn_down_exps"] / experts
            else:
                with_kv = ["attn_k", "attn_v"] if r == "indexer" and gated else []
                out[k] = sum(held[at, w] for w in WEIGHTS.get(r, [])) / alike[at, r]
                out[k] += sum(held[at, w] for w in with_kv)
        return out


# ---- Samples


def cut(rows, tensors, keep, count):
    """A trace and a header of the first `keep` layers and the head, and of `count` passes: for a sample to store."""
    runs, lines = passes(rows, trunk(tensors))[:count], []
    name = {k: it[2] for k, it in runs[0].items()}
    parts = sections(sorted(name, key=lambda k: runs[0][k][0]), name)
    first = min(name, key=lambda k: runs[0][k][0])
    kept = [first] + [k for part in parts[:keep] for k in part]
    for launch, run in enumerate(runs):
        end = max(run[k][1] for k in kept)
        moved = min(run[k][0] for k in parts[-1]) - end - 0.2
        nodes = [(run[k][0], run[k][1], k) for k in kept]
        nodes += [(run[k][0] - moved, run[k][1] - moved, k) for k in parts[-1]]
        for start, stop, k in sorted(nodes):
            lines.append(f"{round(start * 1e3)}\t{round(stop * 1e3)}\t{name[k]}\t{k[0]}\t{launch}\n")
    kept = [t for t in tensors if not (found := re.match(r"blk\.(\d+)\.", t[0])) or int(found[1]) < keep]
    return "".join(lines), "[\n" + ",\n".join(map(json.dumps, kept)) + "\n]\n"
