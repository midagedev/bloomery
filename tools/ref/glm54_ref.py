#!/usr/bin/env python3
"""glm54_ref.py: the reference dumps of the `glm_loop` family (GLM-5.4), from the Hugging Face forward on the CPU.

What it is.  The reference is transformers PR 52355 at TRANSFORMERS_SHA (installed by tools/ref/glm54-dump.sh into a venv,
nothing vendored): `GlmLoopForCausalLM` in f32, eager attention, fixed threads.  The checkpoint folder's FP8 e4m3 rows are
decoded to f32 here, value times the row block's e8m0 scale (`weight_scale_inv`, one byte a 32-column block: 2^(e-127),
multiplied, as transformers' `_dequantize_fp8_weight` does); BF16 and F32 tensors widen.  The reference never sees a
quantized weight.  transformers ignores the next-token layer (`layers.<N>`), so this builds one more
`GlmLoopDecoderLayer` with a full indexer and runs it over the target's final-normed rows.

Commands:
  glm54_ref.py predict --model DIR [--sets S]   the predicted wall, from the headers alone (stdlib only, first thing)
  glm54_ref.py cut-shard --model DIR            the first shard of a `fixture cut` folder, else nothing
  glm54_ref.py run --model DIR --out DIR [--fixture-line L] [--sets S] [--threads N]
  glm54_ref.py toy --out DIR [--topk K] [--window W] [--seed S]   a random folder of the fixture's layer structure

The sets (RECIPE) are three prompts, `short`, `mid` and `long`, and `mid_k64`, the middle prompt at `index_topk` 64 so that
the selection bites on a short prompt.  `--sets name=tokens[:index_topk[:greedy]],...` replaces them.

Set format (one directory a set, the ik `dump_ref` grammar `crates/refset/src/ik.rs` parses): `MANIFEST.tsv` with the header
lines below, the `# kind` column line, one f32 file a tensor row (an integer row's i32 twin and `int` row), `topk.tsv`
(the last position's 40 largest logits) and, where the set continues greedily, `greedy.tsv`; the `# complete` trailer last.
A row per position is stored position by position, so `ne0` is the values of one position.  `positions` names the dumped
positions: the first two, the window's and the selection's boundaries, and the last four.
  l_out-<slot>          [H, P]   the residual after the layer of slot <slot> (a visit; a looped layer has one a walk)
  loop_beta-<c>         [n]      walk c's damp gate, every position
  loop_exit-<c>         [H, P]   walk c's committed exit x + beta (h - x)
  embd                  [H, P]   the embedded rows
  indexer_top_k-<slot>  [k, P]   each full indexer layer's list, ascending, -1 past min(index_topk, p + 1)
  indexer_margin-<slot> [P]      the score gap between the list's last row and the first one left out, -1 where no row is
  ffn_moe_topk-<slot>   [8, P]   the routed experts, ascending, and `ffn_moe_weights-<slot>` their weights in that order
  result_norm           [H, 4]   the final norm, the last four positions
  result_output         [V, 4]   the logits there
  mtp_next              [n]      the id the next-token layer embeds at each position: the next prompt id, the greedy
                                 first token at the last
  mtp_norm              [H, P]   the next-token layer's output after its shared head norm
  mtp_output            [V, 4]   the target head over mtp_norm, the last four positions
  mtp_top_k, mtp_margin          that layer's own list, as indexer_top_k and indexer_margin
The directory names are `fx_ref_glm54_<set>` for a cut, `ref_glm54_<set>` for the real folder.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import struct
import sys
import time

TRANSFORMERS_SHA = "253bd4a79290501c0b8872347e2ce5a15a237566"
# name, the prompt's id family, its length, index_topk (None: the config's), greedy steps after it.
RECIPE = [
    ("short", "short", 120, None, 16),
    ("mid", "mid", 600, None, 0),
    ("mid_k64", "mid", 600, 64, 0),
    ("long", "long", 2300, None, 0),
]
LAST_ROWS = 4
TOPK_TABLE = 40
ARCH = "glm_loop"
# The CPU's effective f32 rate the prediction assumes, TFLOP/s; GLM54_TFLOPS overrides.
DEFAULT_TFLOPS = 0.8


def refuse(msg, code=65):
    """A named refusal of an input this does not read: the message on stderr, the exit code."""
    print(f"glm54_ref.py: {msg}", file=sys.stderr)
    sys.exit(code)


def writer_build():
    """`# build`: `glm54_ref-` and the first 12 hex digits of this file's md5; the refset family pins it
    (crates/refset/src/arch/glm_loop), so an edit of this writer moves the pin and the sets are dumped again."""
    with open(os.path.abspath(__file__), "rb") as f:
        return "glm54_ref-" + hashlib.md5(f.read()).hexdigest()[:12]


def manifest_reader():
    """tools/bloomery/manifest.py, imported by path: its `check_fixture_line` holds a cut's `# fixture` line to its shard."""
    sys.dont_write_bytecode = True
    mp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bloomery", "manifest.py")
    spec = importlib.util.spec_from_file_location("bloomery_manifest", mp)
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    return mf


# ---------------------------------------------------------------------------------------------------------------------
# The folder: names, headers, metadata (stdlib only)
# ---------------------------------------------------------------------------------------------------------------------
class Folder:
    def __init__(self, root):
        self.root = root.rstrip("/")
        cfg = os.path.join(self.root, "config.json")
        index = os.path.join(self.root, "model.safetensors.index.json")
        for p in (cfg, index):
            if not os.path.isfile(p):
                refuse(f"no {p}", 66)
        with open(cfg) as f:
            self.config = json.load(f)
        with open(index) as f:
            self.weight_map = json.load(f)["weight_map"]
        self.shards = sorted(set(self.weight_map.values()))
        firsts = [s for s in self.shards if "-00001-of-" in s]
        if len(firsts) != 1:
            refuse(f"{self.root}: {len(firsts)} first shards (*-00001-of-*), want one")
        self.first_shard = os.path.join(self.root, firsts[0])
        self.headers, self.meta = {}, {}
        for s in self.shards:
            path = os.path.join(self.root, s)
            if not os.path.isfile(path):
                refuse(f"no shard {path}", 66)
            with open(path, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                head = json.loads(f.read(n))
            meta = head.pop("__metadata__", None) or {}
            if s == firsts[0]:
                self.meta = meta
            self.headers[s] = head

    def info(self, name):
        """(dtype, shape) of a tensor, refused by name when the folder has none."""
        shard = self.weight_map.get(name)
        if shard is None or name not in self.headers[shard]:
            refuse(f"{self.root}: no tensor {name}")
        t = self.headers[shard][name]
        return t["dtype"], t["shape"]

    def is_cut(self):
        return any(k.startswith("bloomery.fixture.") for k in self.meta)

    def stored_bytes(self):
        return sum(os.path.getsize(os.path.join(self.root, s)) for s in self.shards)


class Shape:
    """The numbers of the folder's class, from config.json and the tensors' own shapes (a cut narrows widths)."""

    def __init__(self, folder):
        t = folder.config.get("text_config")
        if t is None or folder.config.get("model_type") != ARCH:
            refuse(f"{folder.root}: config.json is not a {ARCH} config with a text_config")
        self.text = t
        self.prelude, self.loop, self.coda = t["loop_prelude_layers"], t["loop_layers"], t["loop_coda_layers"]
        self.cycles, self.window = t["loop_cycles"], t["loop_swa_window"]
        self.layers = t["num_hidden_layers"]
        if self.prelude + self.loop + self.coda != self.layers or self.coda < 1:
            refuse(f"regions {self.prelude}+{self.loop}+{self.coda} do not make {self.layers} layers with a coda")
        if t.get("num_nextn_predict_layers") != 1:
            refuse(f"num_nextn_predict_layers is {t.get('num_nextn_predict_layers')}, this reads exactly one")
        self.mtp = self.layers
        self.H = t["hidden_size"]
        self.V = folder.info("lm_head.weight")[1][0]
        self.topk = t["index_topk"]
        self.k = t["num_experts_per_tok"]
        self.E = t["n_routed_experts"]
        p = f"model.language_model.layers.{self.mtp}."
        if p + "eh_proj.weight" not in folder.weight_map:
            refuse(f"layers.{self.mtp} has no eh_proj: it is not the next-token layer")

    @property
    def slots(self):
        return self.prelude + self.cycles * self.loop + self.coda

    def physical(self, slot):
        """(physical layer, walk) of a slot."""
        if slot < self.prelude:
            return slot, 0
        r = slot - self.prelude
        if r < self.cycles * self.loop:
            return self.prelude + r % self.loop, r // self.loop
        return self.prelude + self.loop + (r - self.cycles * self.loop), 0


# ---------------------------------------------------------------------------------------------------------------------
# The recipe, the prompts and the predicted wall
# ---------------------------------------------------------------------------------------------------------------------
def parse_sets(spec):
    if spec is None:
        return RECIPE
    out = []
    for part in spec.split(","):
        name, _, body = part.partition("=")
        f = body.split(":")
        if not name or not f[0].isdigit():
            refuse(f"--sets {part!r}: want name=tokens[:index_topk[:greedy]]", 64)
        topk = int(f[1]) if len(f) > 1 and f[1] not in ("", "-") else None
        out.append((name, name.split("_k")[0], int(f[0]), topk, int(f[2]) if len(f) > 2 else 0))
    return out


def token_ids(family, n, vocab):
    """The prompt of a family: ids from a hash of (family, position), so a set's ids name no library version.  The top
    4,096 ids of a large vocabulary (the template's special tokens) are left out."""
    hi = vocab - 4096 if vocab > 8192 else vocab
    return [int.from_bytes(hashlib.sha256(f"glm54/{family}/{i}".encode()).digest()[:8], "little") % hi for i in range(n)]


def dumped_positions(n, window, topk):
    """The first two positions, the window's and the selection's boundaries, and the last four."""
    want = {0, 1, window - 1, window, window + 1, topk - 1, topk, topk + 1} | {n - 1 - i for i in range(LAST_ROWS)}
    return sorted(p for p in want if 0 <= p < n)


def flops_of(sh, folder, n, greedy):
    """f32 FLOPs of one set: the attention projections and the eager score matrices, the indexer, the FFN, the
    next-token layer and the recomputed greedy steps."""
    info = lambda name: folder.info(f"model.language_model.layers.{name}")[1]  # noqa: E731
    H, t = sh.H, sh.text
    ql, kvl, rope, heads = t["q_lora_rank"], t["kv_lora_rank"], t["qk_rope_head_dim"], t["num_attention_heads"]
    qk, v = t["qk_nope_head_dim"] + rope, t["v_head_dim"]
    ih, idim = t["index_n_heads"], t["index_head_dim"]
    nope = t["qk_nope_head_dim"]
    full = lambda l: t["indexer_types"][l] == "full"  # noqa: E731

    def visit(T, l, walk, mtp=False):
        proj = T * (H * ql + ql * heads * qk + H * (kvl + rope) + heads * v * H) + T * kvl * heads * (nope + v) * (walk + 1)
        att = T * T * heads * (qk + v) * (walk + 1)
        idx = 0
        if (mtp or full(l)) and walk == 0:
            idx = T * (ql * ih * idim + H * idim) + T * T * ih * idim
        if not mtp and t["mlp_layer_types"][l] == "dense":
            ffn = T * 3 * H * info(f"{l}.mlp.gate_proj.weight")[0]
        else:
            w = info(f"{l}.mlp.experts.0.gate_proj.weight")[0]
            s = info(f"{l}.mlp.shared_experts.gate_proj.weight")[0]
            ffn = T * (H * sh.E + sh.k * 3 * H * w + 3 * H * s)
        return proj + att + idx + ffn

    def forward(T, mtp):
        m = sum(visit(T, *sh.physical(s)) for s in range(sh.slots))
        if mtp:
            m += T * 2 * H * H + visit(T, sh.mtp, 0, mtp=True)
        return m

    macs = forward(n, True) + 2 * LAST_ROWS * H * sh.V
    macs += sum(forward(n + s, False) + H * sh.V for s in range(greedy))
    return 2 * macs


def predict(folder, sh, recipe, venv_missing):
    stored = folder.stored_bytes()
    flops = sum(flops_of(sh, folder, n, g) for _, _, n, _, g in recipe)
    rate = float(os.environ.get("GLM54_TFLOPS", DEFAULT_TFLOPS)) * 1e12
    f32 = 0
    for s in folder.shards:
        for name, t in folder.headers[s].items():
            if name.startswith("model.visual.") or name.endswith("weight_scale_inv"):
                continue
            n = 1
            for d in t["shape"]:
                n *= d
            f32 += 4 * n
    # Read at 1 GB/s, hashed at 2 GB/s, decoded to f32 at 2 GB of f32 a second.
    load = stored / 1.0e9 + stored / 2.0e9 + f32 / 2.0e9
    # The router loop of every visit runs one Python iteration an expert it hits.
    loops = sum((sh.slots + 1) * sh.E * 3e-4 * (1 + g) for _, _, _, _, g in recipe)
    total = load + flops / rate + loops + (240 if venv_missing else 0)
    print(f"[glm54] predicted wall {total / 60:.1f} min: load {load:.0f} s ({stored / 1e9:.1f} GB stored -> {f32 / 1e9:.1f} GB f32), "
          f"compute {flops / rate:.0f} s ({flops / 1e12:.1f} TFLOP at {rate / 1e12:.2g} TFLOP/s), expert loops {loops:.0f} s"
          + (", venv 240 s" if venv_missing else ""), flush=True)
    return total


# ---------------------------------------------------------------------------------------------------------------------
# Loading the reference
# ---------------------------------------------------------------------------------------------------------------------
def check_transformers():
    """The installed transformers is the pinned commit: a different install is refused, never dumped from."""
    import importlib.metadata as md

    try:
        url = md.distribution("transformers").read_text("direct_url.json")
    except md.PackageNotFoundError:
        refuse("transformers is not installed", 69)
    if url is None or TRANSFORMERS_SHA not in url:
        refuse(f"the installed transformers is not commit {TRANSFORMERS_SHA} (direct_url.json: {url})", 69)


class Decoder:
    """The folder's tensors as f32 torch tensors, each read once; a tensor no caller asked for is named at the end."""

    def __init__(self, folder):
        from safetensors import safe_open

        self.folder = folder
        self.open = {s: safe_open(os.path.join(folder.root, s), framework="pt") for s in folder.shards}
        self.used = set()

    def _raw(self, name):
        shard = self.folder.weight_map.get(name)
        if shard is None:
            refuse(f"{self.folder.root}: no tensor {name}")
        self.used.add(name)
        return self.open[shard].get_tensor(name)

    def f32(self, name, shape=None):
        import torch

        w = self._raw(name)
        if w.dtype == torch.float8_e4m3fn:
            scale = name.removesuffix(".weight") + ".weight_scale_inv"
            e = self._raw(scale)
            rows, cols = w.shape
            want = (rows, (cols + 31) // 32)
            if e.dtype != torch.uint8 or tuple(e.shape) != want:
                refuse(f"{scale}: {e.dtype} {tuple(e.shape)}, want uint8 {want}")
            s = e.view(torch.float8_e8m0fnu).to(torch.float32)
            if not torch.isfinite(s).all():
                refuse(f"{scale}: a byte 255 is no e8m0 scale")
            out = w.to(torch.float32) * s.repeat_interleave(32, dim=1)[:, :cols]
        elif w.dtype in (torch.bfloat16, torch.float32):
            out = w.to(torch.float32)
        else:
            refuse(f"{name}: dtype {w.dtype} is not one this decodes (FP8 e4m3, BF16, F32)")
        if shape is not None and tuple(out.shape) != tuple(shape):
            refuse(f"{name}: shape {tuple(out.shape)}, want {tuple(shape)}")
        if not torch.isfinite(out).all():
            refuse(f"{name}: non-finite values")
        return out

    def leftover(self):
        return sorted(n for n in self.folder.weight_map if n not in self.used and not n.startswith("model.visual."))


def layer_state(dec, sh, src, dst, module):
    """The state of one decoder layer module `module`, read from the checkpoint prefix `src` into the keys `dst`."""
    import torch

    state = module.state_dict()
    out = {}
    for key, param in state.items():
        if key.startswith("mlp.experts."):
            continue
        ck = src + key
        out[dst + key] = dec.f32(ck, param.shape)
    if "mlp.experts.gate_up_proj" in state:
        E, two, H = state["mlp.experts.gate_up_proj"].shape
        I = two // 2
        gate_up = torch.empty((E, two, H), dtype=torch.float32)
        down = torch.empty((E, H, I), dtype=torch.float32)
        for e in range(E):
            p = f"{src}mlp.experts.{e}."
            gate_up[e, :I] = dec.f32(p + "gate_proj.weight", (I, H))
            gate_up[e, I:] = dec.f32(p + "up_proj.weight", (I, H))
            down[e] = dec.f32(p + "down_proj.weight", (H, I))
        out[dst + "mlp.experts.gate_up_proj"] = gate_up
        out[dst + "mlp.experts.down_proj"] = down
    return out


def build(folder, sh):
    """The reference model and its next-token layer, every parameter a decoded f32 tensor of the folder."""
    import torch
    from transformers.models.glm_loop.configuration_glm_loop import GlmLoopTextConfig
    from transformers.models.glm_loop.modeling_glm_loop import (
        GlmLoopDecoderLayer,
        GlmLoopForCausalLM,
        GlmLoopMLP,
        GlmLoopRMSNorm,
        GlmLoopRotaryEmbedding,
    )

    info = lambda n: folder.info("model.language_model.layers." + n)[1]  # noqa: E731
    t = dict(sh.text)
    for drop in ("dtype", "torch_dtype", "model_type"):
        t.pop(drop, None)
    routed = [l for l in range(sh.layers) if t["mlp_layer_types"][l] == "sparse"]
    dense = [l for l in range(sh.layers) if l not in routed]
    t["moe_intermediate_size"] = info(f"{routed[0]}.mlp.experts.0.gate_proj.weight")[0]
    if dense:
        t["intermediate_size"] = info(f"{dense[0]}.mlp.gate_proj.weight")[0]
    t["vocab_size"] = sh.V
    cfg = GlmLoopTextConfig(**t)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    shared = info(f"{routed[0]}.mlp.shared_experts.gate_proj.weight")[0]

    mtp_cfg = copy.deepcopy(cfg)
    mtp_cfg.indexer_types = list(cfg.indexer_types) + ["full"]
    mtp_cfg.mlp_layer_types = list(cfg.mlp_layer_types) + ["sparse"]
    with torch.device("meta"):
        model = GlmLoopForCausalLM(cfg)
        mtp = GlmLoopDecoderLayer(mtp_cfg, layer_idx=sh.mtp)
        for layer in [model.model.layers[i] for i in routed] + [mtp]:
            if layer.mlp.shared_experts.intermediate_size != shared:
                layer.mlp.shared_experts = GlmLoopMLP(cfg, intermediate_size=shared)
        enorm = GlmLoopRMSNorm(sh.H, cfg.rms_norm_eps)
        hnorm = GlmLoopRMSNorm(sh.H, cfg.rms_norm_eps)
        head_norm = GlmLoopRMSNorm(sh.H, cfg.rms_norm_eps)
        eh_proj = torch.nn.Linear(2 * sh.H, sh.H, bias=False)
    model.model.rotary_emb = GlmLoopRotaryEmbedding(cfg)

    dec = Decoder(folder)
    lm = "model.language_model."
    sd = {
        "model.embed_tokens.weight": dec.f32(lm + "embed_tokens.weight", (sh.V, sh.H)),
        "model.norm.weight": dec.f32(lm + "norm.weight", (sh.H,)),
        "lm_head.weight": dec.f32("lm_head.weight", (sh.V, sh.H)),
    }
    for c in range(sh.cycles):
        sd[f"model.loop_damp_gates.{c}.weight"] = dec.f32(f"loop_region_gate_1_{c}.weight", (1, sh.H))
        sd[f"model.loop_damp_gates.{c}.bias"] = dec.f32(f"loop_region_gate_1_{c}.bias", (1,))
    for l in range(sh.layers):
        sd.update(layer_state(dec, sh, f"{lm}layers.{l}.", f"model.layers.{l}.", model.model.layers[l]))
    model.load_state_dict(sd, assign=True, strict=True)
    p = f"{lm}layers.{sh.mtp}."
    mtp.load_state_dict(layer_state(dec, sh, p, "", mtp), assign=True, strict=True)
    enorm.load_state_dict({"weight": dec.f32(p + "enorm.weight", (sh.H,))}, assign=True)
    hnorm.load_state_dict({"weight": dec.f32(p + "hnorm.weight", (sh.H,))}, assign=True)
    head_norm.load_state_dict({"weight": dec.f32(p + "shared_head.norm.weight", (sh.H,))}, assign=True)
    eh_proj.load_state_dict({"weight": dec.f32(p + "eh_proj.weight", (sh.H, 2 * sh.H))}, assign=True)
    left = dec.leftover()
    if left:
        refuse(f"{len(left)} tensors the reference does not read, the first {left[:5]}")
    for m in (model, mtp, enorm, hnorm, head_norm, eh_proj):
        meta = [n for n, x in list(m.named_parameters()) + list(m.named_buffers()) if x.is_meta]
        if meta:
            refuse(f"parameters left unfilled: {meta[:5]}", 70)
        m.eval()
    return {"cfg": cfg, "model": model, "mtp": mtp, "enorm": enorm, "hnorm": hnorm, "head_norm": head_norm,
            "eh_proj": eh_proj}


# ---------------------------------------------------------------------------------------------------------------------
# Observing the forward
# ---------------------------------------------------------------------------------------------------------------------
def topk_scores(indexer, sink):
    """Wrap `indexer.forward` so the score matrix its `topk` cuts is handed to `sink`."""
    import torch
    from torch.overrides import TorchFunctionMode

    class Mode(TorchFunctionMode):
        def __init__(self):
            super().__init__()
            self.seen = []

        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.topk:
                self.seen.append(args[0])
            return func(*args, **(kwargs or {}))

    orig = indexer.forward

    def forward(*a, **k):
        with Mode() as mode:
            out = orig(*a, **k)
        if len(mode.seen) != 1:
            refuse(f"the indexer ran {len(mode.seen)} topk calls, expected one", 70)
        sink(mode.seen[0])
        return out

    indexer.forward = forward


class Tap:
    """The forward hooks: one slot a decoder layer call, in call order.  `on` is off for the greedy steps."""

    def __init__(self, ref, sh):
        self.sh, self.on, self.P = sh, False, None
        model = ref["model"].model
        for i, layer in enumerate(model.layers):
            layer.register_forward_pre_hook(self._pre)
            layer.register_forward_hook(self._post)
            layer.self_attn.register_forward_hook(self._attn)
            if hasattr(layer.mlp, "gate"):
                layer.mlp.gate.register_forward_hook(self._route)
            if layer.self_attn.indexer is not None:
                topk_scores(layer.self_attn.indexer, self._scores)
        topk_scores(ref["mtp"].self_attn.indexer, self._mtp_scores)
        for c, gate in enumerate(model.loop_damp_gates):
            gate.register_forward_hook(lambda m, a, out, c=c: self._beta(c, out))

    def start(self, positions, topk):
        self.on, self.P, self.topk, self.slot = True, positions, topk, 0
        self.inputs, self.outs, self.betas, self.lists, self.margins, self.routes = {}, {}, {}, {}, {}, {}

    def _mtp_scores(self, scores):
        self.mtp_scores = scores[0]

    def _pre(self, module, args):
        if self.on:
            self.inputs[self.slot] = args[0][0, self.P].clone()

    def _post(self, module, args, out):
        if self.on:
            self.outs[self.slot] = out[0][0, self.P].clone()
            self.slot += 1

    def _beta(self, c, out):
        import torch

        if self.on:
            self.betas[c] = torch.sigmoid(out)[0, :, 0].clone()

    def _scores(self, scores):
        if self.on:
            self.margins[self.slot] = margins(scores[0], self.P, self.topk)

    def _attn(self, module, args, out):
        if self.on and self.slot in self.margins:
            self.lists[self.slot] = lists(out[2][0], self.P, self.topk)

    def _route(self, module, args, out):
        if not self.on:
            return
        _, weights, ids = out
        ids, weights = ids[self.P], weights[self.P]
        order = ids.argsort(dim=1)
        self.routes[self.slot] = (ids.gather(1, order), weights.gather(1, order))


def margins(scores, positions, topk):
    """score[k-th] - score[k+1-th] among the visible rows of each dumped position, -1 where no row is left out."""
    out = []
    for p in positions:
        if p + 1 <= topk:
            out.append(-1.0)
            continue
        top = scores[p, : p + 1].topk(topk + 1).values
        out.append(float(top[topk - 1] - top[topk]))
    return out


def lists(indices, positions, topk):
    """The visible ids of each dumped position's list, ascending: the reference's topk also keeps masked rows where the
    visible ones run out, and attention masks them again."""
    out = []
    for p in positions:
        ids = sorted(int(i) for i in indices[p].tolist() if i <= p)
        if len(ids) != min(topk, p + 1):
            refuse(f"position {p}: {len(ids)} visible rows in the list, want min({topk}, {p + 1})", 70)
        out.append(ids)
    return out


def padded(lists_, k):
    return [ids + [-1] * (k - len(ids)) for ids in lists_]


# ---------------------------------------------------------------------------------------------------------------------
# The set writer
# ---------------------------------------------------------------------------------------------------------------------
class SetWriter:
    def __init__(self, d, header):
        self.dir, self.header = d, header
        os.makedirs(d)
        self.rows, self.ints = [], []

    def _row(self, name, ty, ne, data, total, op):
        ne = list(ne) + [1] * (4 - len(ne))
        stem = name.replace("/", "_").replace("\\", "_").replace(" ", "_") + ".0"
        with open(os.path.join(self.dir, stem + ".f32"), "wb") as f:
            f.write(data)
        self.rows.append(f"tensor\t{name}\t0\t{ty}\t{ne[0]}\t{ne[1]}\t{ne[2]}\t{ne[3]}\t{len(data)}\t{total:.6f}\t{op}\t1\t0\t-\t-")
        return stem

    def tensor(self, name, t, ne, op):
        import numpy as np

        a = np.ascontiguousarray(t.detach().cpu().numpy() if hasattr(t, "detach") else t, dtype="<f4")
        if int(np.prod(ne)) != a.size or not np.isfinite(a).all():
            refuse(f"{name}: {a.size} values for ne {ne}, or a non-finite one", 70)
        self._row(name, "f32", ne, a.tobytes(), float(a.astype(np.float64).sum()), op)

    def ints_(self, name, values, ne, op):
        import numpy as np

        a = np.ascontiguousarray(values, dtype="<i4")
        if int(np.prod(ne)) != a.size:
            refuse(f"{name}: {a.size} values for ne {ne}", 70)
        stem = self._row(name, "i32", ne, a.astype("<f4").tobytes(), float(a.astype(np.float64).sum()), op)
        a.tofile(os.path.join(self.dir, stem + ".i32"))
        absmax = int(np.abs(a.astype(np.int64)).max())
        self.ints.append(f"int\t{name}\t0\ttensor\ti32\ti32\tflat\t{a.size}\t{a.size * 4}\t{int(a.astype(np.int64).sum())}\t{absmax}\t{stem}.i32")

    def finish(self):
        lines = list(self.header)
        lines.append("# kind\tname\toccurrence\ttype\tne0\tne1\tne2\tne3\tbytes\tsum\top\tcontig\tlogical\tsrc0\tsrc1")
        lines += self.rows
        lines.append("# int\tname\toccurrence\tof\ttype\ttwin\tlayout\tcount\tbytes\tsum\tabsmax\tfile")
        lines += self.ints
        lines.append(f"# complete\t{len(self.rows)}\t0")
        with open(os.path.join(self.dir, "MANIFEST.tsv"), "w") as f:
            f.write("\n".join(lines) + "\n")


def top_table(row):
    """(rank, id, logit, f64 logprob) of the TOPK_TABLE largest logits, ties by id."""
    import torch

    logp = torch.log_softmax(row.double(), dim=-1)
    order = torch.argsort(row, descending=True, stable=True)[: min(TOPK_TABLE, row.numel())]
    return [(r, int(i), float(row[i]), float(logp[i])) for r, i in enumerate(order.tolist())]


# ---------------------------------------------------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------------------------------------------------
def forward(ref, ids):
    """The final-normed hidden rows [n, H] of `ids`, a whole prefill with no cache."""
    import torch

    model = ref["model"].model
    return model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]


def run_mtp(ref, sh, ids, h_norm, first, positions, topk, record):
    """The next-token layer over the target's final-normed rows: `eh_proj` of the two normed halves, the layer with its
    own indexer and K/V, the shared head's norm.  `first` is the id it embeds at the last position."""
    import torch

    model = ref["model"]
    nxt = ids[1:] + [first]
    e = model.model.embed_tokens(torch.tensor(nxt)).clone()
    e[0] = 0.0
    x = ref["eh_proj"](torch.cat((ref["enorm"](e), ref["hnorm"](h_norm)), dim=-1))[None]
    n = len(ids)
    pos = torch.arange(n)[None]
    mask = torch.zeros((n, n))
    mask.masked_fill_(pos.T < pos, torch.finfo(torch.float32).min)
    emb = model.model.rotary_emb(x, pos)
    record["mtp_next"] = nxt
    hidden, topk_idx, _ = ref["mtp"](x, attention_mask=mask[None, None], position_embeddings=emb)
    record["mtp_list"] = lists(topk_idx[0], positions, topk)
    return ref["head_norm"](hidden)[0]


def dump_set(ref, sh, tap, folder, args, name, family, n, topk_override, greedy, header0):
    import torch

    t0 = time.time()
    topk = topk_override or sh.topk
    cfg = ref["cfg"]
    for layer in list(ref["model"].model.layers) + [ref["mtp"]]:
        if layer.self_attn.indexer is not None:
            layer.self_attn.indexer.index_topk = topk
    ids = token_ids(family, n, sh.V)
    P = dumped_positions(n, sh.window, topk)
    tap.start(P, topk)
    h_norm = forward(ref, ids)
    tap.on = False
    if tap.slot != sh.slots:
        refuse(f"the forward ran {tap.slot} layer calls, want {sh.slots} slots", 70)
    full = [s for s in range(sh.slots) if cfg.indexer_types[sh.physical(s)[0]] == "full" and sh.physical(s)[1] == 0]
    if sorted(tap.lists) != full or sorted(tap.margins) != full:
        refuse(f"the indexer ran at slots {sorted(tap.margins)}, the config's full layers are {full}", 70)
    last = list(range(max(0, n - LAST_ROWS), n))
    logits = ref["model"].lm_head(h_norm[last])
    first = int(logits[-1].argmax())

    mtp = {}
    mtp_h = run_mtp(ref, sh, ids, h_norm, first, P, topk, mtp)
    mtp_margin = margins(tap.mtp_scores, P, topk)
    mtp_logits = ref["model"].lm_head(mtp_h[last])

    gen, gmargin, glogp = [], [], []
    seq = list(ids)
    for step in range(greedy):
        row = logits[-1] if step == 0 else ref["model"].lm_head(forward(ref, seq)[-1])
        order = torch.topk(row, 2).values
        nxt = int(row.argmax())
        gen.append(nxt)
        gmargin.append(float(order[0] - order[1]))
        glogp.append(float(torch.log_softmax(row.double(), dim=-1)[nxt]))
        seq.append(nxt)

    moe = [s for s in range(sh.slots) if cfg.mlp_layer_types[sh.physical(s)[0]] == "sparse"]
    if sorted(tap.routes) != moe:
        refuse(f"the router ran at slots {sorted(tap.routes)}, the config's sparse layers are {moe}", 70)
    header = list(header0) + [
        f"# tokens\t{','.join(map(str, ids))}",
        f"# tokens_count\t{n}",
        f"# index_topk\t{topk}",
        f"# swa_window\t{sh.window}",
        f"# regions\t{sh.prelude}\t{sh.loop}\t{sh.coda}\t{sh.cycles}",
        f"# hidden\t{sh.H}",
        f"# vocab\t{sh.V}",
        f"# full_slots\t{','.join(map(str, full))}",
        f"# moe_slots\t{','.join(map(str, moe))}",
        f"# experts\t{sh.E}",
        f"# experts_per_token\t{sh.k}",
        f"# topk\ttopk.tsv\t{min(TOPK_TABLE, sh.V)}",
    ]
    if greedy:
        header.append(f"# greedy\tgreedy.tsv\t{greedy}")
    d = os.path.join(args.out, name)
    w = SetWriter(d, header)
    np_ = len(P)
    w.ints_("positions", P, [np_], "IN")
    w.tensor("embd", ref["model"].model.embed_tokens(torch.tensor([ids[p] for p in P])), [sh.H, np_], "GET_ROWS")
    for s in range(sh.slots):
        w.tensor(f"l_out-{s}", tap.outs[s], [sh.H, np_], "ADD")
    for c in range(sh.cycles):
        a, b = sh.prelude + c * sh.loop, sh.prelude + (c + 1) * sh.loop
        x, h, exit_ = tap.inputs[a], tap.outs[b - 1], tap.inputs[b]
        beta = tap.betas[c]
        want = x + beta[P, None] * (h - x)
        if not torch.allclose(exit_, want, rtol=1e-4, atol=1e-4):
            refuse(f"walk {c}'s exit is not x + beta (h - x): the gap is {float((exit_ - want).abs().max())}", 70)
        w.tensor(f"loop_beta-{c}", beta, [n], "SIGMOID")
        w.tensor(f"loop_exit-{c}", exit_, [sh.H, np_], "ADD")
    k_list = min(topk, n)
    for s in full:
        w.ints_(f"indexer_top_k-{s}", padded(tap.lists[s], k_list), [k_list, np_], "TOP_K")
        w.tensor(f"indexer_margin-{s}", torch.tensor(tap.margins[s]), [np_], "SUB")
    for s in sorted(tap.routes):
        rid, rw = tap.routes[s]
        w.ints_(f"ffn_moe_topk-{s}", rid.numpy(), [sh.k, np_], "ARGSORT")
        w.tensor(f"ffn_moe_weights-{s}", rw, [sh.k, np_], "ROUTE")
    w.tensor("result_norm", h_norm[last], [sh.H, len(last)], "RMS_NORM")
    w.tensor("result_output", logits, [sh.V, len(last)], "MUL_MAT")
    w.ints_("mtp_next", mtp["mtp_next"], [n], "IN")
    w.tensor("mtp_norm", mtp_h[P], [sh.H, np_], "RMS_NORM")
    w.tensor("mtp_output", mtp_logits, [sh.V, len(last)], "MUL_MAT")
    w.ints_("mtp_top_k", padded(mtp["mtp_list"], k_list), [k_list, np_], "TOP_K")
    w.tensor("mtp_margin", torch.tensor(mtp_margin), [np_], "SUB")
    w.finish()
    with open(os.path.join(d, "topk.tsv"), "w") as f:
        for r, i, logit, lp in top_table(logits[-1]):
            f.write(f"{r}\t{i}\t{logit:.9g}\t{lp:.12f}\n")
    if greedy:
        with open(os.path.join(d, "greedy.tsv"), "w") as f:
            f.write("#step\tid\tmargin\tlogprob\n")
            for step, (i, m, lp) in enumerate(zip(gen, gmargin, glogp)):
                f.write(f"{step}\t{i}\t{m:.9g}\t{lp:.12f}\n")
    print(f"[glm54] set {name}: {n} ids, index_topk {topk}, {len(w.rows)} rows, {time.time() - t0:.1f} s"
          + (f", greedy {gen}" if greedy else ""), flush=True)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def cmd_run(args):
    t_start = time.time()
    folder = Folder(args.model)
    sh = Shape(folder)
    fixture = None
    if folder.is_cut():
        if args.fixture_line is None:
            refuse(f'{folder.first_shard} is a cut: pass --fixture-line "$(refset-check --fixture-line {folder.first_shard})"')
        fixture = manifest_reader().check_fixture_line(folder.meta, args.fixture_line, folder.first_shard, refuse)
    elif args.fixture_line is not None:
        refuse(f"--fixture-line names a cut, and {folder.first_shard} carries no bloomery.fixture.* key")
    recipe = parse_sets(args.sets)
    if os.path.exists(args.out):
        refuse(f"{args.out} exists: this writes into a new directory", 64)

    # MKL keeps one code path from run to run only when told to before it is loaded.
    for var, value in (("MKL_CBWR", "AUTO"), ("MKL_DYNAMIC", "FALSE"), ("OMP_DYNAMIC", "FALSE")):
        os.environ.setdefault(var, value)

    import torch
    import transformers

    check_transformers()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    print(f"[glm54] torch {torch.__version__} transformers {transformers.__version__} @ {TRANSFORMERS_SHA[:12]}, "
          f"{args.threads} threads, build {writer_build()}", flush=True)

    inputs = [os.path.join(folder.root, n) for n in ["config.json", "model.safetensors.index.json", *folder.shards]]
    hashes = [(os.path.basename(p), file_sha256(p)) for p in inputs]
    print(f"[glm54] hashed {len(inputs)} inputs, {time.time() - t_start:.1f} s", flush=True)
    header = [
        "# glm54_ref -- transformers GlmLoop (PR 52355) on the CPU, f32, eager attention (tools/ref/glm54_ref.py)",
        f"# model\t{folder.first_shard}",
        *([f"# fixture\t{fixture}"] if fixture is not None else []),
        f"# arch\t{ARCH}",
        f"# build\t{writer_build()}",
        f"# transformers\t{TRANSFORMERS_SHA}",
        f"# torch\t{torch.__version__}",
        f"# threads\t{args.threads}",
        *[f"# file_sha256\t{n}\t{h}" for n, h in hashes],
    ]
    t = time.time()
    ref = build(folder, sh)
    print(f"[glm54] built the reference, {time.time() - t:.1f} s", flush=True)
    tap = Tap(ref, sh)
    os.makedirs(args.out)
    prefix = "fx_ref_glm54_" if fixture is not None else "ref_glm54_"
    with torch.inference_mode():
        for name, family, n, topk, greedy in recipe:
            dump_set(ref, sh, tap, folder, args, prefix + name, family, n, topk, greedy, header)
    print(f"[glm54] wall {time.time() - t_start:.1f} s", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# toy: a random folder of the fixture's layer structure, stored as the official folder stores it
# ---------------------------------------------------------------------------------------------------------------------
def cmd_toy(args):
    """Layers 0..5 are the cut's [0, 3 | 26, 27 | 54, 55] (a dense full layer, then routed ones; a full and a shared
    indexer layer a region) and layer 6 the next-token layer.  The widths keep the folder's shape rules: the FP8 matrices'
    inputs are multiples of 32, `v_head_dim` differs from the q/k head width."""
    import torch
    from safetensors.torch import save_file

    H, ql, kvl, heads, nope, rope, v, ff, moe, E, K, V = 64, 64, 32, 4, 4, 8, 8, 96, 32, 8, 3, 512
    ih, idim = 8, 16
    g = torch.Generator().manual_seed(args.seed)
    types = ["full", "shared"] * 3
    mlp = ["dense"] + ["sparse"] * 5
    text = {
        "hidden_size": H, "intermediate_size": ff, "moe_intermediate_size": moe, "vocab_size": V,
        "num_hidden_layers": 6, "num_attention_heads": heads, "num_key_value_heads": heads, "q_lora_rank": ql,
        "kv_lora_rank": kvl, "qk_rope_head_dim": rope, "qk_nope_head_dim": nope, "qk_head_dim": nope + rope,
        "v_head_dim": v, "n_routed_experts": E, "n_shared_experts": 1, "num_experts_per_tok": K,
        "first_k_dense_replace": 1, "mlp_layer_types": mlp, "index_n_heads": ih, "index_head_dim": idim,
        "index_topk": args.topk, "indexer_types": types, "loop_prelude_layers": 2, "loop_layers": 2,
        "loop_cycles": 2, "loop_coda_layers": 2, "loop_swa_window": args.window, "num_nextn_predict_layers": 1,
        "rope_parameters": {"rope_type": "default", "rope_theta": 8000000.0, "mrope_section": [1, 2, 1]},
        "rms_norm_eps": 1e-5, "max_position_embeddings": 8192, "pad_token_id": 0, "routed_scaling_factor": 2.5,
        "norm_topk_prob": True, "scoring_func": "sigmoid", "topk_method": "noaux_tc", "hidden_act": "silu",
        "model_type": "glm_loop_text",
    }
    tensors = {}

    def rnd(*shape, std):
        return torch.randn(shape, generator=g) * std

    def fp8(name, rows, cols):
        w = rnd(rows, cols, std=1.0 / cols**0.5)
        blocks = (cols + 31) // 32
        peak = torch.stack([w[:, b * 32 : (b + 1) * 32].abs().amax(dim=1) for b in range(blocks)], dim=1)
        e = torch.ceil(torch.log2(peak / 448.0)).clamp(-126, 127)
        scale = torch.pow(2.0, e)
        tensors[name + ".weight"] = (w / scale.repeat_interleave(32, dim=1)[:, :cols]).to(torch.float8_e4m3fn)
        tensors[name + ".weight_scale_inv"] = (e + 127).to(torch.uint8)

    def bf16(name, *shape, std, shift=0.0):
        tensors[name] = (rnd(*shape, std=std) + shift).to(torch.bfloat16).contiguous()

    lm = "model.language_model."
    bf16(lm + "embed_tokens.weight", V, H, std=1.0)
    bf16(lm + "norm.weight", H, std=0.1, shift=1.0)
    bf16("lm_head.weight", V, H, std=1.0 / H**0.5)
    for c in range(2):
        bf16(f"loop_region_gate_1_{c}.weight", 1, H, std=1.0 / H**0.5)
        bf16(f"loop_region_gate_1_{c}.bias", 1, std=0.5)
    for l in range(7):
        p = f"{lm}layers.{l}."
        full = l == 6 or types[l] == "full"
        a = p + "self_attn."
        for name, rows, cols in (("q_a_proj", ql, H), ("q_b_proj", heads * (nope + rope), ql),
                                 ("kv_a_proj_with_mqa", kvl + rope, H), ("kv_b_proj", heads * (nope + v), kvl),
                                 ("o_proj", H, heads * v)):
            fp8(a + name, rows, cols)
        bf16(a + "q_a_layernorm.weight", ql, std=0.1, shift=1.0)
        bf16(a + "kv_a_layernorm.weight", kvl, std=0.1, shift=1.0)
        if full:
            fp8(a + "indexer.wq_b", ih * idim, ql)
            fp8(a + "indexer.wk", idim, H)
            bf16(a + "indexer.weights_proj.weight", ih, H, std=2.0 / H**0.5)
            bf16(a + "indexer.k_norm.weight", idim, std=0.1, shift=1.0)
            bf16(a + "indexer.k_norm.bias", idim, std=0.1)
        bf16(p + "input_layernorm.weight", H, std=0.1, shift=1.0)
        bf16(p + "post_attention_layernorm.weight", H, std=0.1, shift=1.0)
        if l == 0:
            for name, rows, cols in (("gate_proj", ff, H), ("up_proj", ff, H), ("down_proj", H, ff)):
                fp8(p + "mlp." + name, rows, cols)
        else:
            for e in range(E):
                q = f"{p}mlp.experts.{e}."
                fp8(q + "gate_proj", moe, H)
                fp8(q + "up_proj", moe, H)
                fp8(q + "down_proj", H, moe)
            for name, rows, cols in (("gate_proj", moe, H), ("up_proj", moe, H), ("down_proj", H, moe)):
                fp8(p + "mlp.shared_experts." + name, rows, cols)
            bf16(p + "mlp.gate.weight", E, H, std=1.0 / H**0.5)
            tensors[p + "mlp.gate.e_score_correction_bias"] = rnd(E, std=0.1).contiguous()
        if l == 6:
            bf16(p + "eh_proj.weight", H, 2 * H, std=1.0 / (2 * H) ** 0.5)
            for name in ("enorm", "hnorm"):
                bf16(f"{p}{name}.weight", H, std=0.1, shift=1.0)
            bf16(p + "shared_head.norm.weight", H, std=0.1, shift=1.0)
    os.makedirs(args.out)
    names = sorted(tensors)
    meta = {"format": "pt"}
    if args.cut:
        meta.update({"bloomery.fixture.version": "1", "bloomery.fixture.source": "toy", "bloomery.fixture.rev": str(args.seed)})
    split = len(names) // 2
    weight_map = {}
    for i, part in enumerate((names[:split], names[split:]), 1):
        shard = f"model-{i:05d}-of-00002.safetensors"
        save_file({n: tensors[n] for n in part}, os.path.join(args.out, shard), metadata=meta)
        weight_map.update({n: shard for n in part})
    with open(os.path.join(args.out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f, sort_keys=True, indent=1)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({"architectures": ["GlmLoopForConditionalGeneration"], "model_type": ARCH, "text_config": text}, f, sort_keys=True, indent=1)
    print(f"[glm54] toy folder {args.out}: {len(tensors)} tensors")


def main():
    ap = argparse.ArgumentParser(prog="glm54_ref.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--sets")
    p.add_argument("--venv-missing", action="store_true")
    p = sub.add_parser("cut-shard")
    p.add_argument("--model", required=True)
    p = sub.add_parser("run")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fixture-line")
    p.add_argument("--sets")
    p.add_argument("--threads", type=int, default=min(64, os.cpu_count() or 1))
    p = sub.add_parser("toy")
    p.add_argument("--out", required=True)
    p.add_argument("--topk", type=int, default=2048)
    p.add_argument("--window", type=int, default=128)
    p.add_argument("--seed", type=int, default=54)
    p.add_argument("--cut", action="store_true", help="mark the shards with bloomery.fixture.* keys, as a cut has")
    args = ap.parse_args()
    if args.cmd == "predict":
        folder = Folder(args.model)
        predict(folder, Shape(folder), parse_sets(args.sets), args.venv_missing)
    elif args.cmd == "cut-shard":
        folder = Folder(args.model)
        if folder.is_cut():
            print(folder.first_shard)
    elif args.cmd == "run":
        cmd_run(args)
    else:
        cmd_toy(args)


if __name__ == "__main__":
    main()
