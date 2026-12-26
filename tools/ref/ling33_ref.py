#!/usr/bin/env python3
"""ling33_ref.py: the reference dumps of Ling 3.3 Flash (`bailingmoe3`), from the publisher's modeling file on the CPU.

What it is.  The reference is the publisher's `modeling_bailing_moe_v3_3.py` (sha256 pinned in CODE) in f32 with eager
attention, imported from the model folder (or --code DIR); nothing of it is vendored.  One part is not the publisher's code:
the KDA layers import `ShortConvolution`, `FusedRMSNormGated`, `chunk_kda` and `fused_recurrent_kda` from
flash-linear-attention, whose kernels are written for a GPU.  This file replaces the four with plain torch loops
(ShortConv, NormGated, kda_recurrence), and `check-fla` holds them to flash-linear-attention 0.6.2's reference formulas
and to its own kernels run on the CPU.  The checkpoint folder's FP8 e4m3 rows are decoded to f32 first, value times the
128 x 128 block's F32 scale (`weight_scale_inv`); BF16 widens.  The reference never sees a quantized weight.  Text only:
the vision tower and its projector are not read.

Commands:
  ling33_ref.py predict --model DIR [--sets S]    the predicted wall, from the headers alone (stdlib only, first thing)
  ling33_ref.py cut-shard --model DIR             the first shard of a `fixture cut` folder, else nothing
  ling33_ref.py run --model DIR --out DIR [--code DIR] [--fixture-line L] [--sets S] [--threads N]
  ling33_ref.py toy --out DIR --config DIR [--seed S] [--cut]   a random folder of the cut's layer structure
  ling33_ref.py ids --out DIR [--sets S] [--vocab V]           the ids of each set, one a line (the fork's cb_dump reads them)
  ling33_ref.py compare --set DIR --fork DIR      one set against the fork's cb_dump set of the same ids, per layer
  ling33_ref.py check-fla [--mutate NAME]         the four replacements against flash-linear-attention (its venv)

The sets (RECIPE) are `short` (120 ids, 16 greedy steps), `mid` (600), `mid_k64` (600 at index_topk 64, so that the
selection cuts a short prompt), `mid_c1` (600 with every SwiGLU limit of the config replaced by 1, so that the clamp bites;
its header holds the limits and what each limit cut) and `long` (2,300, past the config's index_topk 2,048).  `--sets
name=tokens[:index_topk[:greedy[:limit]]],...` replaces them.

Set format (one directory a set, the ik `dump_ref` grammar `crates/refset/src/ik.rs` parses): `MANIFEST.tsv` with the header
lines, the `# kind` column line, one f32 file a tensor row (an integer row's i32 twin and `int` row), `topk.tsv` (the last
position's 40 largest logits) and, where the set continues greedily, `greedy.tsv`; the `# complete` trailer last.  A row
per position is stored position by position, so `ne0` is the values of one position.  `positions` names the dumped
positions: the first five, the selection's first bite and the eight around it, and the last eight.
  embd                 [H, P]   the embedded rows
  attn_out-<l>         [H, P]   the mixer's output (KDA or CSA), before the residual
  l_out-<l>            [H, P]   the residual after layer l
  ffn_moe_topk-<l>     [k, P]   the routed experts, ascending; ffn_moe_weights-<l> their weights in that order
  ffn_moe_margin-<l>   [2, P]   the group gap (the topk_group-th group score over the next) and the pick gap (the k-th score
                                of the kept groups over the next)
  indexer_pools-<l>    [K, P]   CSA layers: the complete pools a position's selection keeps, ascending, -1 padded,
                                K = min(index_topk // ratio, n // ratio); the block holding the position is always kept
  indexer_margin-<l>   [P]      the score gap between the last pool kept and the first left out, -1 where none is left out
  result_norm          [H, 4]   the final norm, the last four positions
  result_output        [V, 4]   the logits there
The directory names are `fx_ref_ling33_<set>` for a cut, `ref_ling33_<set>` for the real folder.
"""

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import shutil
import struct
import sys
import time
import types

# The publisher's code this reads, by content: a change is a re-read, not a silent run.
CODE = {
    "modeling_bailing_moe_v3_3.py": "48b95205f01ce0e95516b6abfc31b387f2d5b99b2d506c8fc0a3f1a4fa10ffa2",
    "configuration_bailing_moe_v3_3.py": "c43eee81b3fdb5c1591acbde90bcf75aa247d2adb94eec7cdf518f085dde639c",
}
TRANSFORMERS = "5.12.1"  # the publisher config's `transformers_version`
ARCH = "bailingmoe3"
# name, the prompt's id family, its length, index_topk (None: the config's), greedy steps after it, the SwiGLU limit
# that stands in for every layer's (None: the config's).  `mid_c1` is `mid` at a limit of 1, so that the clamp bites: at
# the published 10 a cut's activations on random ids all but never reach it.
RECIPE = [
    ("short", "short", 120, None, 16, None),
    ("mid", "mid", 600, None, 0, None),
    ("mid_k64", "mid", 600, 64, 0, None),
    ("mid_c1", "mid", 600, None, 0, 1),
    ("long", "long", 2300, None, 0, None),
]
# A limit set's logits lie at least this far (relative) from the same prompt run without any limit, or it is refused.
UNCLAMPED_FLOOR = 1e-2
VOCAB = 157184
LAST_ROWS = 4
TOPK_TABLE = 40
L2_EPS = 1e-6  # fla's `use_qk_l2norm_in_kernel`
# The CPU's effective f32 rate the prediction assumes, TFLOP/s; LING33_TFLOPS overrides.
DEFAULT_TFLOPS = 0.8
FP8 = "F8_E4M3"


def refuse(msg, code=65):
    """A named refusal of an input this does not read: the message on stderr, the exit code."""
    print(f"ling33_ref.py: {msg}", file=sys.stderr)
    sys.exit(code)


def writer_build():
    """`# build`: `ling33_ref-` and the first 12 hex digits of this file's md5; the refset family pins it
    (crates/refset/src/arch/ling33), so an edit of this writer moves the pin and the sets are dumped again."""
    with open(os.path.abspath(__file__), "rb") as f:
        return "ling33_ref-" + hashlib.md5(f.read()).hexdigest()[:12]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def manifest_reader():
    """tools/bloomery/manifest.py, imported by path: its `check_fixture_line` holds a cut's `# fixture` line to its shard."""
    sys.dont_write_bytecode = True
    mp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bloomery", "manifest.py")
    spec = importlib.util.spec_from_file_location("bloomery_manifest", mp)
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    return mf


# ---------------------------------------------------------------------------------------------------------------------
# The folder: names, headers, metadata (stdlib only; `tensor` needs torch and safetensors)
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
            self.wm = json.load(f)["weight_map"]
        self.text = self.config.get("text_config") or refuse(f"{cfg}: no text_config")
        self.shards = sorted(set(self.wm.values()))
        self.info = {}  # name -> (dtype, shape, bytes)
        self.meta = {}
        for shard in self.shards:
            path = os.path.join(self.root, shard)
            if not os.path.isfile(path):
                refuse(f"no {path}, which the index names", 66)
            with open(path, "rb") as f:
                head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
            meta = head.pop("__metadata__", {}) or {}
            if shard == self.shards[0]:
                self.meta = meta
            for name, v in head.items():
                a, b = v["data_offsets"]
                self.info[name] = (v["dtype"], tuple(v["shape"]), b - a)
        missing = sorted(n for n, s in self.wm.items() if n not in self.info)
        if missing:
            refuse(f"{len(missing)} indexed tensors are not in their shard, the first {missing[0]}")
        self.first_shard = os.path.join(self.root, self.shards[0])
        self._open = {}

    def is_cut(self):
        return any(k.startswith("bloomery.fixture.") for k in self.meta)

    def raw(self, name):
        from safetensors import safe_open

        shard = self.wm.get(name) or refuse(f"{self.root}: no tensor {name}")
        if shard not in self._open:
            self._open[shard] = safe_open(os.path.join(self.root, shard), framework="pt")
        return self._open[shard].get_tensor(name)

    def tensor(self, name):
        """`name` in f32: an e4m3 matrix times its 128 x 128 block scales, BF16 and F32 widened."""
        import torch

        t = self.raw(name)
        scale = name + "_scale_inv"
        if t.dtype == torch.float8_e4m3fn:
            if scale not in self.wm:
                refuse(f"{name} is e4m3 with no {scale}")
            s = self.raw(scale)
            if s.dtype != torch.float32 or t.dim() != 2 or tuple(s.shape) != tuple((d + 127) // 128 for d in t.shape):
                refuse(f"{scale}: {s.dtype} {list(s.shape)} for a {list(t.shape)} weight, want F32 blocks of 128 x 128")
            R, C = t.shape
            return t.float() * s.repeat_interleave(128, 0)[:R].repeat_interleave(128, 1)[:, :C]
        if t.dtype in (torch.float32, torch.bfloat16):
            if scale in self.wm:
                refuse(f"{name} is {t.dtype} and has a {scale}")
            return t.float()
        return refuse(f"{name}: dtype {t.dtype}, this reads e4m3, BF16 and F32")


# ---------------------------------------------------------------------------------------------------------------------
# The config this reads
# ---------------------------------------------------------------------------------------------------------------------
class Shape:
    def __init__(self, folder):
        t = folder.text
        # Switches the publisher's code branches on and this reference does not cover.
        for key, ok in (
            ("num_nextn_predict_layers", (0, None)),
            ("use_latent_moe", (False, None)),
            ("use_attention_residual", (False, None)),
            ("use_power_adaptive_activation", (False, None)),
            ("rope_scaling", (None,)),
            ("no_kda_lora", (True,)),
            ("kda_safe_gate", (True,)),
            ("gated_attention_proj_granularity_type", ("head_wise",)),
            ("index_k_norm_type", ("LayerNorm",)),
            ("index_weighted_pooling", (True,)),
            ("indexer_rope_interleave", (True,)),
            ("rope_interleave", (True,)),
            ("hidden_act", ("silu",)),
        ):
            if t.get(key) not in ok:
                refuse(f"config {key} = {t.get(key)!r}: this reference covers {key} in {ok}")
        self.H = t["hidden_size"]
        self.V = t["vocab_size"]
        self.layers = t["num_hidden_layers"]
        groups = t["layer_group_size"]
        if not isinstance(groups, list) or len(groups) != self.layers or set(groups) - {0, 1}:
            refuse(f"layer_group_size {groups!r}: want one 1 (KDA) or 0 (CSA) a layer")
        self.kda = [l for l, g in enumerate(groups) if g == 1]
        self.csa = [l for l, g in enumerate(groups) if g == 0]
        self.moe = list(range(t["first_k_dense_replace"], self.layers))

        def limits(key):
            v = t.get(key)
            if v is None:
                return [0.0] * self.layers
            if len(v) != self.layers:
                refuse(f"config {key} holds {len(v)} values for {self.layers} layers")
            return [float(x or 0) for x in v]

        # Each layer's SwiGLU limit on its routed experts and on its shared expert, 0 for none; the routed layers that
        # have one.
        self.clamp = limits("expert_swiglu_limit_list")
        self.clamp_shared = limits("share_expert_swiglu_limit_list")
        self.limited = [l for l in self.moe if self.clamp[l] or self.clamp_shared[l]]
        self.E = t["num_experts"]
        self.k = t["num_experts_per_tok"]
        self.n_group = t["n_group"]
        self.topk_group = t["topk_group"]
        self.ratio = t["index_compress_ratio"]
        self.topk = t["index_topk"]
        self.heads = t["num_attention_heads"]
        self.head_dim = t["head_dim"]
        self.qk = t["qk_nope_head_dim"] + t["qk_rope_head_dim"]
        self.kv_lora = t["kv_lora_rank"]


# ---------------------------------------------------------------------------------------------------------------------
# The sets
# ---------------------------------------------------------------------------------------------------------------------
def parse_sets(spec):
    if spec is None:
        return RECIPE
    out = []
    for part in spec.split(","):
        name, _, body = part.partition("=")
        f = body.split(":")
        if not name or not f[0].isdigit():
            refuse(f"--sets {part!r}: want name=tokens[:index_topk[:greedy[:limit]]]", 64)
        topk = int(f[1]) if len(f) > 1 and f[1] not in ("", "-") else None
        greedy = int(f[2]) if len(f) > 2 and f[2] not in ("", "-") else 0
        limit = float(f[3]) if len(f) > 3 and f[3] not in ("", "-") else None
        out.append((name, name.split("_")[0], int(f[0]), topk, greedy, limit))
    return out


def token_ids(family, n, vocab):
    """The prompt of a family: ids from a hash of (family, position), so a set's ids name no library version.  The top
    4,096 ids of a large vocabulary (the template's special tokens) are left out."""
    hi = vocab - 4096 if vocab > 8192 else vocab
    return [int.from_bytes(hashlib.sha256(f"ling33/{family}/{i}".encode()).digest()[:8], "little") % hi for i in range(n)]


def dumped_positions(n, topk, ratio):
    """The first five positions, the eight around the first one the selection can cut (`(topk // ratio + 1) * ratio - 1`)
    and the last eight."""
    edge = (topk // ratio + 1) * ratio - 1
    want = set(range(5)) | set(range(edge - 4, edge + 5)) | set(range(n - 8, n))
    return sorted(p for p in want if 0 <= p < n)


def flops_of(sh, folder, n, greedy):
    """(f32 FLOPs, KDA token-layer steps) of one set: the matrices a token passes through, the eager score and context
    products, and the recurrence."""
    per_token = 0
    per_expert = {}
    for name, (_, shape, _b) in folder.info.items():
        if not name.startswith("model.layers.") or len(shape) != 2 or name.endswith("_scale_inv"):
            continue
        if ".mlp.experts." in name:
            layer = name.split(".")[2]
            per_expert.setdefault(layer, 0)
            if ".mlp.experts.0." in name:
                per_expert[layer] += shape[0] * shape[1]
        else:
            per_token += shape[0] * shape[1]
    per_token = 2 * (per_token + sum(per_expert.values()) * sh.k)

    def forward(m):
        csa = len(sh.csa) * 2 * sh.heads * m * m * (sh.qk + sh.kv_lora)
        kda = len(sh.kda) * m * 8 * sh.heads * sh.head_dim * sh.head_dim
        return m * per_token + csa + kda, len(sh.kda) * m

    total, steps = forward(n)
    for s in range(greedy):
        f, k = forward(n + s)
        total, steps = total + f, steps + k
    return total, steps


def predict(folder, sh, recipe, venv_missing):
    flops = steps = 0
    for _, _, n, _, greedy, limit in recipe:
        # A limit set runs its prompt a second time, without the limits.
        f, s = flops_of(sh, folder, n, greedy)
        flops, steps = flops + f * (2 if limit else 1), steps + s * (2 if limit else 1)
    gb = sum(b for _, _, b in folder.info.values()) / 1e9
    rate = float(os.environ.get("LING33_TFLOPS", DEFAULT_TFLOPS)) * 1e12
    wall = flops / rate + 2 * gb / 1.0 + steps * 3e-4 + (600 if venv_missing else 0)
    print(f"[ling33] predicted wall ~{wall:.0f} s ({flops / 1e12:.1f} TFLOP at {rate / 1e12:g} TFLOP/s, "
          f"{steps} KDA token-layer steps at 0.3 ms, {gb:.1f} GB read twice at 1 GB/s"
          + (", 600 s to build the venv" if venv_missing else "") + f"), {len(recipe)} sets", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# The replacements of the four flash-linear-attention helpers the publisher's KDA imports
# ---------------------------------------------------------------------------------------------------------------------
def l2norm_fla(x, eps=L2_EPS):
    """`use_qk_l2norm_in_kernel`: x / sqrt(sum(x^2) + eps) over the head's channels."""
    import torch

    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def kda_decay(g, A_log, dt_bias, lower_bound):
    """The log-space decay of fla's gate with `lower_bound`: lb * sigmoid(exp(A_log[h]) * (g + dt_bias[h, k]))."""
    import torch

    H, K = g.shape[-2:]
    g = g.float() + dt_bias.float().view(H, K)
    return lower_bound * torch.sigmoid(A_log.float().exp().view(H, 1) * g)


def kda_recurrence(q, k, v, decay, beta):
    """[B, T, H, K] queries and keys (normed and scaled), [B, T, H, V] values, [B, T, H, K] log decays, [B, T, H] beta.
    A head's state is [K, V]: S = S * exp(decay)[:, None]; S += k (beta (v - k^T S)); o = q^T S."""
    import torch

    B, T, H, K = q.shape
    V = v.shape[-1]
    out = torch.empty((B, T, H, V), dtype=torch.float32)
    gain = decay.float().exp()
    for b in range(B):
        S = torch.zeros((H, K, V))
        for t in range(T):
            S.mul_(gain[b, t, :, :, None])
            k_t = k[b, t, :, None, :]  # [H, 1, K]
            err = v[b, t, :, None, :] - torch.bmm(k_t, S)  # [H, 1, V]
            S.baddbmm_((beta[b, t, :, None, None] * k_t.transpose(1, 2)), err)
            out[b, t] = torch.bmm(q[b, t, :, None, :], S)[:, 0]
    return out


def kda_forward(q, k, v, g, beta, A_log, dt_bias, lower_bound, mutate=None):
    """fla's `chunk_kda` / `fused_recurrent_kda` with `use_qk_l2norm_in_kernel` and `use_gate_in_kernel`: q and k
    l2-normed, q scaled by 1/sqrt(K), the decay from the gate."""
    q, k = q.float(), k.float()
    scale = 1.0 if mutate == "scale" else q.shape[-1] ** -0.5
    if mutate != "l2":
        q, k = l2norm_fla(q), l2norm_fla(k)
    decay = g.float() if mutate == "gate" else kda_decay(g, A_log, dt_bias, lower_bound)
    return kda_recurrence(q * scale, k, v.float(), decay, beta.float())


def fla_kda(q, k, v, g, beta, A_log=None, dt_bias=None, initial_state=None, output_final_state=False,
            use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False, safe_gate=None, lower_bound=None,
            cu_seqlens=None, **kw):
    """The signature the publisher calls `chunk_kda` and `fused_recurrent_kda` with.  `safe_gate` picks an overflow-safe
    evaluation of the same values, so it does not change the recurrence."""
    if (kw or initial_state is not None or cu_seqlens is not None or not use_qk_l2norm_in_kernel
            or not use_gate_in_kernel or A_log is None or dt_bias is None or lower_bound is None):
        refuse(f"a KDA call this replacement does not cover: {sorted(kw)}, initial_state "
               f"{initial_state is not None}, cu_seqlens {cu_seqlens is not None}, safe_gate {safe_gate}", 70)
    return kda_forward(q, k, v, g, beta, A_log, dt_bias, lower_bound), None


def short_conv_class():
    import torch
    import torch.nn.functional as F
    from torch import nn

    class ShortConv(nn.Module):
        """fla's `ShortConvolution`: a causal depthwise conv of `kernel_size` positions, no bias, then SiLU.
        y[t] = silu(sum_j w[d, j] x[t - (K - 1) + j, d])."""

        def __init__(self, hidden_size, kernel_size, activation=None, **kw):
            super().__init__()
            if kw or activation != "silu":
                refuse(f"ShortConvolution with activation {activation!r} and {sorted(kw)}", 70)
            self.weight = nn.Parameter(torch.empty(hidden_size, 1, kernel_size))

        def forward(self, x, cache=None, output_final_state=False, cu_seqlens=None):
            if cache is not None or output_final_state or cu_seqlens is not None:
                refuse("ShortConvolution with a cache or cu_seqlens: this reference runs whole prompts", 70)
            k = self.weight.shape[-1]
            y = F.conv1d(x.transpose(1, 2), self.weight, padding=k - 1, groups=x.shape[-1])
            return F.silu(y[..., : x.shape[1]].transpose(1, 2)), None

    return ShortConv


def norm_gated_class():
    import torch
    from torch import nn

    class NormGated(nn.Module):
        """fla's `FusedRMSNormGated`: x * rsqrt(mean(x^2) + eps) * weight * sigmoid(g)."""

        def __init__(self, hidden_size, eps=1e-5, activation=None, **kw):
            super().__init__()
            if kw or activation != "sigmoid":
                refuse(f"FusedRMSNormGated with activation {activation!r} and {sorted(kw)}", 70)
            self.weight = nn.Parameter(torch.ones(hidden_size))
            self.eps = eps

        def forward(self, x, g):
            y = x.float()
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
            return (y * self.weight.float() * torch.sigmoid(g.float())).to(x.dtype)

    return NormGated


# ---------------------------------------------------------------------------------------------------------------------
# The publisher's code
# ---------------------------------------------------------------------------------------------------------------------
def load_code(code_dir):
    """The publisher's two modules, by content, imported as a package of their directory so that the modeling file's
    relative import resolves; no bytecode is written beside them."""
    for name, want in CODE.items():
        path = os.path.join(code_dir, name)
        if not os.path.isfile(path):
            refuse(f"no {path} (--code names the directory that holds the publisher's two files)", 66)
        got = file_sha256(path)
        if got != want:
            refuse(f"{path} has sha256 {got}, this writer reads {want}: the publisher's code moved, read it again")
    sys.dont_write_bytecode = True
    pkg = types.ModuleType("ling33_code")
    pkg.__path__ = [code_dir]
    sys.modules["ling33_code"] = pkg
    cfg = importlib.import_module("ling33_code.configuration_bailing_moe_v3_3")
    mod = importlib.import_module("ling33_code.modeling_bailing_moe_v3_3")
    mod.ShortConvolution = short_conv_class()
    mod.FusedRMSNormGated = norm_gated_class()
    mod.chunk_kda = fla_kda
    mod.fused_recurrent_kda = fla_kda
    return cfg, mod


def build(folder, sh, code):
    """The publisher's text model in f32 over the folder's tensors, and the head's matrix."""
    import torch

    cfg_mod, mod = code
    cfg = cfg_mod.BailingMoeV3Config(**folder.text)
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = mod.BailingMoeV3Model(cfg)
    state = {k: folder.tensor("model." + k) for k in model.state_dict()}
    model.load_state_dict(state, assign=True, strict=True)
    used = {"model." + k for k in state} | {"lm_head.weight"}
    rest = sorted(n for n in folder.wm if n not in used and not n.endswith(".weight_scale_inv")
                  and not n.startswith(("model.visual.", "linear_proj.")))
    if rest:
        refuse(f"{len(rest)} text tensors the publisher's model did not take, the first {rest[0]}")
    meta = [n for n, p in model.named_parameters() if p.is_meta]
    if meta:
        refuse(f"{len(meta)} parameters left on the meta device, the first {meta[0]}", 70)
    model.eval()
    head = folder.tensor("lm_head.weight")
    if tuple(head.shape) != (sh.V, sh.H):
        refuse(f"lm_head.weight is {list(head.shape)}, want [{sh.V}, {sh.H}]")
    return types.SimpleNamespace(model=model, cfg=cfg, head=head, theta=theta_of(folder.text))


def check_rope(ref, theta):
    """The text axis's frequencies are 1 / theta^(2k / d_rope): the publisher takes its own `default` rope function only
    where transformers has none, so this reads what the run used."""
    import torch

    r = ref.model.rotary_emb
    d = ref.cfg.qk_rope_head_dim
    want = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    if r.inv_freq.shape != want.shape or not torch.allclose(r.inv_freq, want, rtol=1e-6, atol=0.0):
        refuse(f"the rotary embedding's inv_freq is not 1 / {theta}^(2k/{d}): {r.inv_freq[:4].tolist()}", 70)


def theta_of(text):
    p = text.get("rope_parameters") or text.get("rope_scaling") or {}
    theta = p.get("rope_theta", text.get("rope_theta"))
    return float(theta) if theta is not None else refuse("config: no rope_theta")


# ---------------------------------------------------------------------------------------------------------------------
# The taps
# ---------------------------------------------------------------------------------------------------------------------
class Tap:
    def __init__(self, ref, sh):
        self.on = False
        self.cur = None  # the CSA layer whose indexer is running
        for l, layer in enumerate(ref.model.layers):
            layer.register_forward_hook(self._hook(self._layer, l))
            layer.attention.register_forward_hook(self._hook(self._mixer, l))
            if l in sh.moe:
                layer.mlp.gate.register_forward_hook(self._hook(self._gate, l))
            if l in sh.csa:
                ix = layer.attention.indexer
                ix.register_forward_pre_hook(self._hook_pre(l))
                ix.register_forward_hook(self._hook(self._select, l))
            if l in sh.limited:
                for kind, mlps in (("routed", layer.mlp.experts), ("shared", [layer.mlp.shared_experts])):
                    for m in mlps:
                        m.gate_proj.register_forward_hook(self._hook(self._cut(kind, "gate", m), l))
                        m.up_proj.register_forward_hook(self._hook(self._cut(kind, "up", m), l))

    def _hook(self, fn, l):
        def run(module, args, out):
            if self.on:
                fn(l, module, out)

        return run

    def _hook_pre(self, l):
        def run(module, args):
            if self.on:
                self.cur = l

        return run

    def start(self, positions):
        self.on, self.P, self.cur = True, positions, None
        self.attn, self.outs, self.routes, self.logits, self.picks, self.scores = {}, {}, {}, {}, {}, {}
        self.cuts = {}  # (layer, routed or shared, gate or up) -> the values its limit cut

    def _cut(self, kind, what, mlp):
        # The publisher's MLP clamps SiLU(gate) from above and `up` from both sides.
        def count(l, module, out):
            value = mlp.act_fn(out) if what == "gate" else out.abs()
            if mlp.swiglu_limit is not None:
                key = (l, kind, what)
                self.cuts[key] = self.cuts.get(key, 0) + int((value > mlp.swiglu_limit).sum())

        return count

    def _mixer(self, l, module, out):
        self.attn[l] = out[0][0, self.P].float().clone()

    def _layer(self, l, module, out):
        self.outs[l] = out[0][0, self.P].float().clone()

    def _gate(self, l, module, out):
        ids, weights, logits = out
        ids, weights = ids[self.P], weights[self.P]
        order = ids.argsort(dim=1)
        self.routes[l] = (ids.gather(1, order), weights.gather(1, order))
        self.logits[l] = (logits[self.P].float().clone(), module.expert_bias.float().clone())

    def _select(self, l, module, out):
        self.cur = None
        self.picks[l] = out[0][self.P].clone()


def topk_mode(tap):
    """A torch function mode that keeps the score matrix of the indexer's `topk` (the publisher computes it inside the
    selection and returns only the mask)."""
    from torch.overrides import TorchFunctionMode

    class Scores(TorchFunctionMode):
        def __torch_function__(self, func, types_, args=(), kwargs=None):
            if tap.on and tap.cur is not None and getattr(func, "__name__", "") == "topk":
                tap.scores[tap.cur] = args[0].detach().clone()
            return func(*args, **(kwargs or {}))

    return Scores()


def route_margins(sh, logits, bias, ids):
    """[2, P]: the group gap and the pick gap of each dumped position, and the check that the k largest of the kept
    groups are the publisher's ids."""
    import torch

    s = torch.sigmoid(logits) + bias
    P, E = s.shape
    if sh.n_group and sh.topk_group and sh.topk_group < sh.n_group:
        groups = s.view(P, sh.n_group, -1).topk(2, dim=-1).values.sum(-1)
        order = groups.sort(-1, descending=True).values
        gap_g = order[:, sh.topk_group - 1] - order[:, sh.topk_group]
        keep = torch.zeros_like(groups, dtype=torch.bool).scatter_(1, groups.topk(sh.topk_group, dim=-1).indices, True)
        s = s.masked_fill(~keep.repeat_interleave(E // sh.n_group, dim=1), -math.inf)
    else:
        gap_g = torch.full((P,), -1.0)
    top = s.topk(min(sh.k + 1, E), dim=-1)
    gap_k = top.values[:, sh.k - 1] - top.values[:, sh.k] if E > sh.k else torch.full((P,), -1.0)
    mine = top.indices[:, : sh.k].sort(dim=1).values
    if not torch.equal(mine, ids):
        row = int((mine != ids).any(dim=1).nonzero()[0])
        refuse(f"the routed experts at dumped row {row} are not the k largest of the kept groups' scores", 70)
    return torch.stack((gap_g, gap_k), dim=1)


def pool_rows(mask, positions, budget, ratio):
    """Each dumped position's kept complete pools, from the selection mask [P, n] over tokens: a complete pool is kept
    whole or not at all, the block holding the position is kept, no later token is, and the pools kept number
    min(budget, complete pools)."""
    out = []
    for row, p in zip(mask, positions):
        full = (p + 1) // ratio
        blocks = row[: full * ratio].view(full, ratio)
        kept = blocks.all(dim=1)
        if (kept != blocks.any(dim=1)).any() or not row[full * ratio : p + 1].all() or row[p + 1 :].any():
            refuse(f"position {p}: the selection splits a pool, drops the block holding it or keeps a later token", 70)
        ids = kept.nonzero().flatten().tolist()
        if len(ids) != min(budget, full):
            refuse(f"position {p}: {len(ids)} complete pools kept, want min({budget}, {full})", 70)
        out.append(ids)
    return out


def pool_margins(scores, positions, budget, ratio):
    """score[budget-th] - score[next] among the complete pools of each position, -1 where none is left out."""
    out = []
    for p in positions:
        full = (p + 1) // ratio
        if scores is None or full <= budget:
            out.append(-1.0)
            continue
        top = scores[p, :full].topk(budget + 1).values
        out.append(float(top[budget - 1] - top[budget]))
    return out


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
        stem = name + ".0"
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
def set_limits(ref, sh, clamp, clamp_shared):
    """Run every routed layer's MLPs with these limits (one a layer, 0: none), as its constructor would hold them."""
    for l in sh.moe:
        mlp = ref.model.layers[l].mlp
        for expert in mlp.experts:
            expert.swiglu_limit = clamp[l] or None
        mlp.shared_experts.swiglu_limit = clamp_shared[l] or None


def forward(ref, ids):
    """The final-normed hidden rows [n, H] of `ids`, a whole prefill with no cache."""
    import torch

    return ref.model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]


def logits_of(ref, rows):
    return rows.float() @ ref.head.t()


def dump_set(ref, sh, tap, out, name, family, n, topk_override, greedy, limit, header0):
    import torch

    t0 = time.time()
    topk = topk_override or sh.topk
    if topk % sh.ratio:
        refuse(f"index_topk {topk} is not a multiple of index_compress_ratio {sh.ratio}", 64)
    budget = topk // sh.ratio
    for l in sh.csa:
        ref.model.layers[l].attention.indexer.budget = budget
    ids = token_ids(family, n, sh.V)
    P = dumped_positions(n, topk, sh.ratio)
    # The set's limits: the config's, or `limit` wherever the config has one.
    clamp = [limit if limit and v else v for v in sh.clamp]
    clamp_shared = [limit if limit and v else v for v in sh.clamp_shared]
    last = list(range(max(0, n - LAST_ROWS), n))
    unclamped = None
    if limit:
        if not sh.limited:
            refuse(f"set {name}: a limit of {limit:g}, and no routed layer of the config has one to replace")
        none = [0.0] * sh.layers
        set_limits(ref, sh, none, none)
        tap.start(P)
        h = forward(ref, ids)
        unclamped = ({l: tap.outs[l] for l in sh.limited}, logits_of(ref, h[last]))
    set_limits(ref, sh, clamp, clamp_shared)
    tap.start(P)
    with topk_mode(tap):
        h = forward(ref, ids)
    tap.on = False
    check_rope(ref, ref.theta)
    if sorted(tap.attn) != list(range(sh.layers)) or sorted(tap.outs) != list(range(sh.layers)):
        refuse(f"the forward ran {sorted(tap.outs)}, the config has {sh.layers} layers", 70)
    if sorted(tap.routes) != sh.moe or sorted(tap.picks) != sh.csa:
        refuse(f"the router ran at {sorted(tap.routes)} and the indexer at {sorted(tap.picks)}, want {sh.moe} and {sh.csa}", 70)
    logits = logits_of(ref, h[last])
    cuts = []  # per limited layer: the layer, then routed gate, routed up, shared gate, shared up
    for l in sh.limited:
        row = [tap.cuts.get((l, kind, what), 0) for kind in ("routed", "shared") for what in ("gate", "up")]
        cuts.append((l, row))
    apart = None
    if limit:
        if any(c == 0 for _, row in cuts for c in row):
            refuse(f"set {name}: a limit of {limit:g} cuts no value of one kind: {cuts}")
        outs, plain = unclamped
        per_layer = {l: rel(tap.outs[l].numpy(), outs[l].numpy()) for l in sh.limited}
        apart = rel(logits.numpy(), plain.numpy())
        if not apart >= UNCLAMPED_FLOOR:
            refuse(f"set {name}: the logits without the limits lie {apart:.3e} from the set's, under {UNCLAMPED_FLOOR:g}")
    for l, row in cuts:
        print(f"[ling33] {name}: layer {l} limit {clamp[l]:g}/{clamp_shared[l]:g} cuts routed gate {row[0]}, up {row[1]}; "
              f"shared gate {row[2]}, up {row[3]}", flush=True)
    if apart is not None:
        print(f"[ling33] {name}: without the limits the rows lie "
              + ", ".join(f"{v:.3e} (l_out-{l})" for l, v in per_layer.items()) + f", {apart:.3e} (logits) away",
              flush=True)

    gen, gmargin, glogp = [], [], []
    seq = list(ids)
    for step in range(greedy):
        row = logits[-1] if step == 0 else logits_of(ref, forward(ref, seq)[-1])
        order = torch.topk(row, 2).values
        nxt = int(row.argmax())
        gen.append(nxt)
        gmargin.append(float(order[0] - order[1]))
        glogp.append(float(torch.log_softmax(row.double(), dim=-1)[nxt]))
        seq.append(nxt)

    header = list(header0) + [
        f"# tokens\t{','.join(map(str, ids))}",
        f"# tokens_count\t{n}",
        f"# index_topk\t{topk}",
        f"# index_ratio\t{sh.ratio}",
        f"# hidden\t{sh.H}",
        f"# vocab\t{sh.V}",
        f"# layers\t{sh.layers}",
        f"# csa_layers\t{','.join(map(str, sh.csa))}",
        f"# moe_layers\t{','.join(map(str, sh.moe))}",
        f"# experts\t{sh.E}",
        f"# experts_per_token\t{sh.k}",
        f"# swiglu_clamp_exp\t{','.join(f'{v:g}' for v in clamp)}",
        f"# swiglu_clamp_shexp\t{','.join(f'{v:g}' for v in clamp_shared)}",
        f"# topk\ttopk.tsv\t{min(TOPK_TABLE, sh.V)}",
    ]
    if cuts:
        header.append("# swiglu_cut\t" + ",".join(str(x) for l, row in cuts for x in (l, *row)))
    if apart is not None:
        header.append(f"# unclamped_logits_rel\t{apart:.6e}")
    if greedy:
        header.append(f"# greedy\tgreedy.tsv\t{greedy}")
    d = os.path.join(out, name)
    w = SetWriter(d, header)
    np_ = len(P)
    w.ints_("positions", P, [np_], "IN")
    w.tensor("embd", ref.model.word_embeddings(torch.tensor([ids[p] for p in P])), [sh.H, np_], "GET_ROWS")
    for l in range(sh.layers):
        w.tensor(f"attn_out-{l}", tap.attn[l], [sh.H, np_], "MUL_MAT")
        w.tensor(f"l_out-{l}", tap.outs[l], [sh.H, np_], "ADD")
    for l in sh.moe:
        rid, rw = tap.routes[l]
        logit, bias = tap.logits[l]
        w.ints_(f"ffn_moe_topk-{l}", rid.numpy(), [sh.k, np_], "ARGSORT")
        w.tensor(f"ffn_moe_weights-{l}", rw, [sh.k, np_], "ROUTE")
        w.tensor(f"ffn_moe_margin-{l}", route_margins(sh, logit, bias, rid), [2, np_], "SUB")
    k_pool = min(budget, n // sh.ratio)
    for l in sh.csa:
        rows = pool_rows(tap.picks[l], P, budget, sh.ratio)
        w.ints_(f"indexer_pools-{l}", [r + [-1] * (k_pool - len(r)) for r in rows], [k_pool, np_], "TOP_K")
        margins = pool_margins(tap.scores.get(l), P, budget, sh.ratio)
        w.tensor(f"indexer_margin-{l}", torch.tensor(margins), [np_], "SUB")
    w.tensor("result_norm", h[last], [sh.H, len(last)], "RMS_NORM")
    w.tensor("result_output", logits, [sh.V, len(last)], "MUL_MAT")
    w.finish()
    with open(os.path.join(d, "topk.tsv"), "w") as f:
        for r, i, logit, lp in top_table(logits[-1]):
            f.write(f"{r}\t{i}\t{logit:.9g}\t{lp:.12f}\n")
    if greedy:
        with open(os.path.join(d, "greedy.tsv"), "w") as f:
            f.write("#step\tid\tmargin\tlogprob\n")
            for step, (i, m, lp) in enumerate(zip(gen, gmargin, glogp)):
                f.write(f"{step}\t{i}\t{m:.9g}\t{lp:.12f}\n")
    print(f"[ling33] set {name}: {n} ids, index_topk {topk}, {len(w.rows)} rows, {time.time() - t0:.1f} s"
          + (f", greedy {gen}" if greedy else ""), flush=True)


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

    # MKL keeps one code path from run to run only when told to before it is loaded.  Passive waits: an OpenMP worker that
    # spins beside another job's load stalls every small product of the recurrence.
    for var, value in (("MKL_CBWR", "AUTO"), ("MKL_DYNAMIC", "FALSE"), ("OMP_DYNAMIC", "FALSE"),
                       ("OMP_WAIT_POLICY", "PASSIVE")):
        os.environ.setdefault(var, value)

    import torch
    import transformers

    if transformers.__version__ != TRANSFORMERS:
        refuse(f"transformers {transformers.__version__}, the publisher's config names {TRANSFORMERS}")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    print(f"[ling33] torch {torch.__version__} transformers {transformers.__version__}, {args.threads} threads, "
          f"build {writer_build()}", flush=True)

    code_dir = os.path.abspath(args.code or folder.root)
    code = load_code(code_dir)
    inputs = [os.path.join(folder.root, n) for n in ["config.json", "model.safetensors.index.json", *folder.shards]]
    hashes = [(os.path.basename(p), file_sha256(p)) for p in inputs]
    print(f"[ling33] hashed {len(inputs)} inputs, {time.time() - t_start:.1f} s", flush=True)
    header = [
        "# ling33_ref -- the publisher's modeling_bailing_moe_v3_3.py on the CPU, f32, eager attention, the KDA's four fla "
        "helpers replaced (tools/ref/ling33_ref.py)",
        f"# model\t{folder.first_shard}",
        *([f"# fixture\t{fixture}"] if fixture is not None else []),
        f"# arch\t{ARCH}",
        f"# build\t{writer_build()}",
        f"# transformers\t{TRANSFORMERS}",
        f"# torch\t{torch.__version__}",
        f"# threads\t{args.threads}",
        *[f"# code_sha256\t{n}\t{h}" for n, h in CODE.items()],
        *[f"# file_sha256\t{n}\t{h}" for n, h in hashes],
    ]
    t = time.time()
    with torch.inference_mode():
        ref = build(folder, sh, code)
    print(f"[ling33] built the reference, {time.time() - t:.1f} s", flush=True)
    tap = Tap(ref, sh)
    os.makedirs(args.out)
    prefix = "fx_ref_ling33_" if fixture is not None else "ref_ling33_"
    with torch.inference_mode():
        for name, family, n, topk, greedy, limit in recipe:
            dump_set(ref, sh, tap, args.out, prefix + name, family, n, topk, greedy, limit, header)
    print(f"[ling33] wall {time.time() - t_start:.1f} s", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# toy: a random folder of the cut's layer structure, stored as the official folder stores it
# ---------------------------------------------------------------------------------------------------------------------
def cmd_toy(args):
    """Six layers of the cut's kinds (a dense KDA, two routed KDA, a routed CSA, a KDA and a CSA with the MoE clamp),
    FP8 matrices with F32 128 x 128 scales, BF16 and F32 tensors as the checkpoint stores them, over the config of
    --config with the widths shrunk.  The vocabulary stays the publisher's, so the fork's converter reads the tokenizer."""
    import torch
    from safetensors.torch import save_file

    with open(os.path.join(args.config, "config.json")) as f:
        cfg = json.load(f)
    H, heads, hd, ff, moe, E, K = 256, 4, 64, 128, 96, 64, 8
    ql, kvl, nope, rope, vd, ih, idim, ratio = 128, 128, 32, 16, 32, 8, 32, 4
    L = 6
    groups = [1, 1, 1, 0, 1, 0]
    clamp = [0, 0, 0, 0, 10, 10]
    V = VOCAB
    text = dict(cfg["text_config"])
    text.update({
        "hidden_size": H, "num_attention_heads": heads, "num_key_value_heads": heads, "head_dim": hd,
        "intermediate_size": ff, "moe_intermediate_size": moe, "moe_shared_expert_intermediate_size": moe,
        "num_hidden_layers": L, "layer_group_size": groups, "first_k_dense_replace": 1, "num_experts": E,
        "num_experts_per_tok": K, "n_group": 8, "topk_group": 4, "q_lora_rank": ql, "kv_lora_rank": kvl,
        "qk_nope_head_dim": nope, "qk_rope_head_dim": rope, "qk_head_dim": nope + rope, "v_head_dim": vd,
        "mrope_section": [2, 3, 3], "index_n_heads": ih, "index_head_dim": idim, "index_compress_ratio": ratio,
        "expert_swiglu_limit_list": clamp, "share_expert_swiglu_limit_list": clamp, "vocab_size": V,
    })
    if "rope_parameters" in text and text["rope_parameters"]:
        text["rope_parameters"] = dict(text["rope_parameters"], mrope_section=[2, 3, 3])
    cfg = dict(cfg, text_config=text)
    g = torch.Generator().manual_seed(args.seed)
    tensors = {}

    def rnd(*shape, std):
        return torch.randn(shape, generator=g) * std

    def fp8(name, rows, cols):
        w = rnd(rows, cols, std=1.0 / cols**0.5)
        br, bc = (rows + 127) // 128, (cols + 127) // 128
        peak = torch.stack([torch.stack([w[i * 128 : (i + 1) * 128, j * 128 : (j + 1) * 128].abs().amax()
                                         for j in range(bc)]) for i in range(br)])
        scale = torch.pow(2.0, torch.ceil(torch.log2(peak / 448.0)).clamp(-126, 127))
        full = scale.repeat_interleave(128, 0)[:rows].repeat_interleave(128, 1)[:, :cols]
        tensors[name + ".weight"] = (w / full).to(torch.float8_e4m3fn)
        tensors[name + ".weight_scale_inv"] = scale.contiguous()

    def bf16(name, *shape, std, shift=0.0):
        tensors[name] = (rnd(*shape, std=std) + shift).to(torch.bfloat16).contiguous()

    lm = "model."
    bf16(lm + "word_embeddings.weight", V, H, std=1.0 / H**0.5)
    bf16(lm + "norm.weight", H, std=0.1, shift=1.0)
    bf16("lm_head.weight", V, H, std=1.0 / H**0.5)
    for l in range(L):
        p = f"{lm}layers.{l}."
        a = p + "attention."
        bf16(p + "input_layernorm.weight", H, std=0.1, shift=1.0)
        bf16(p + "post_attention_layernorm.weight", H, std=0.1, shift=1.0)
        if groups[l] == 1:
            P = heads * hd
            for name in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
                fp8(a + name, P, H)
            fp8(a + "o_proj", H, P)
            for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
                bf16(a + name + ".weight", P, 1, 4, std=0.5)
            bf16(a + "b_proj.weight", heads, H, std=1.0 / H**0.5)
            bf16(a + "o_norm.weight", hd, std=0.1, shift=1.0)
            tensors[a + "A_log"] = torch.log(torch.rand(heads, generator=g) * 15 + 1)
            tensors[a + "dt_bias"] = rnd(P, std=1.0)
        else:
            fp8(a + "q_a_proj", ql, H)
            fp8(a + "q_b_proj", heads * (nope + rope), ql)
            fp8(a + "kv_a_proj_with_mqa", kvl + rope, H)
            fp8(a + "dense", H, heads * vd)
            bf16(a + "g_proj.weight", heads, H, std=1.0 / H**0.5)
            bf16(a + "q_a_layernorm.weight", ql, std=0.1, shift=1.0)
            bf16(a + "kv_a_layernorm.weight", kvl, std=0.1, shift=1.0)
            bf16(a + "w_kc", heads, nope, kvl, std=1.0 / kvl**0.5)
            bf16(a + "w_vc", heads, kvl, vd, std=1.0 / kvl**0.5)
            ix = a + "indexer."
            bf16(ix + "wq_b.weight", ih * idim, ql, std=1.0 / ql**0.5)
            bf16(ix + "wk.weight", idim, H, std=1.0 / H**0.5)
            bf16(ix + "wk_gate.weight", idim, H, std=1.0 / H**0.5)
            bf16(ix + "wk_gate_ape", ratio, idim, std=0.5)
            bf16(ix + "weights_proj.weight", ih, H, std=2.0 / H**0.5)
            bf16(ix + "k_norm.weight", idim, std=0.1, shift=1.0)
            bf16(ix + "k_norm.bias", idim, std=0.1)
        if l < 1:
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
            tensors[p + "mlp.gate.expert_bias"] = rnd(E, std=0.1).contiguous()

    os.makedirs(args.out)
    names = sorted(tensors)
    meta = {"format": "pt"}
    if args.cut:
        meta.update({"bloomery.fixture.version": "1", "bloomery.fixture.source": "toy",
                     "bloomery.fixture.rev": str(args.seed)})
    split = len(names) // 2
    weight_map = {}
    for i, part in enumerate((names[:split], names[split:]), 1):
        shard = f"model-{i:05d}-of-00002.safetensors"
        save_file({n: tensors[n] for n in part}, os.path.join(args.out, shard), metadata=meta)
        weight_map.update({n: shard for n in part})
    with open(os.path.join(args.out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f, sort_keys=True, indent=1)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, sort_keys=True, indent=1)
    copied = []
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json",
                 "chat_template.jinja"):
        src = os.path.join(args.config, name)
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(args.out, name))
            copied.append(name)
    print(f"[ling33] toy folder {args.out}: {len(tensors)} tensors, copied {copied}")


def cmd_ids(args):
    os.makedirs(args.out, exist_ok=True)
    for name, family, n, _, greedy, _ in parse_sets(args.sets):
        with open(os.path.join(args.out, name + ".ids"), "w") as f:
            f.writelines(f"{i}\n" for i in token_ids(family, n, args.vocab))
        print(f"[ling33] {args.out}/{name}.ids: {n} ids (+{greedy} greedy)")


# ---------------------------------------------------------------------------------------------------------------------
# compare: one set against the fork's cb_dump set of the same ids
#
# llama.cpp's default K/V cache is F16, and the CSA latents and roped keys sit in it: on the fixture cut that alone moves
# the CSA mixer rows up to 2.1e-4 relative and the logits up to 9.8e-5.  With an F32 cache (llama_context_params type_k,
# type_v) every row is within 8.0e-6 and the logits within 2.3e-6.  Either way the routed experts and the kept tokens are
# the same at every dumped position.
# ---------------------------------------------------------------------------------------------------------------------
def read_manifest(d):
    """name -> (type, ne, flat f32 or i64 values), from a set's `tensor` rows (the dump_ref grammar)."""
    import numpy as np

    out, header = {}, {}
    with open(os.path.join(d, "MANIFEST.tsv")) as f:
        lines = f.read().splitlines()
    for line in lines:
        c = line.split("\t")
        if c[0] == "tensor":
            name, occ, ty = c[1], c[2], c[3]
            ne = [int(x) for x in c[4:8]]
            stem = name.replace("/", "_").replace("\\", "_").replace(" ", "_") + "." + occ
            logical = c[12] == "1"
            path = os.path.join(d, stem + (".logical.f32" if logical else ".f32"))
            out[name] = (ty, ne, np.fromfile(path, dtype="<f4"))
        elif line.startswith("# tokens\t"):
            header["tokens"] = [int(x) for x in line.split("\t")[1].split(",")]
    return header, out


def rel(a, b):
    import numpy as np

    n = float(np.linalg.norm(a.astype(np.float64)))
    return float(np.linalg.norm(a.astype(np.float64) - b.astype(np.float64))) / n if n else float("nan")


def cmd_compare(args):
    import numpy as np

    h, mine = read_manifest(args.set)
    _, theirs = read_manifest(args.fork)
    P = mine["positions"][2].astype(np.int64).tolist()
    n = len(h["tokens"])
    with open(os.path.join(args.set, "MANIFEST.tsv")) as f:
        manifest = f.read()

    def field(key):
        return next(l.split("\t")[1] for l in manifest.splitlines() if l.startswith(f"# {key}\t"))

    layers = int(field("layers"))
    csa = [int(x) for x in field("csa_layers").split(",") if x]
    moe = [int(x) for x in field("moe_layers").split(",") if x]
    H = int(field("hidden"))
    ratio = int(field("index_ratio"))

    def rows(a, ne0):
        """The fork's values at the dumped positions and which those are: all n columns, or the last one alone where the fork
        cropped to its output rows."""
        cols = a[2].size // ne0
        if cols * ne0 != a[2].size or cols not in (1, n):
            refuse(f"a fork row holds {a[2].size} values, not {ne0} for each of {n} ids or of the last one", 65)
        v = a[2].reshape(cols, ne0)
        return (v[P], P) if cols == n else (v, [n - 1])

    def column(name, ne0):
        ty, ne, vals = mine[name]
        return vals.reshape(-1, ne0)

    def report(label, mine_name, fork_name, ne0):
        if fork_name not in theirs:
            print(f"  {label:<12} {fork_name}: not in the fork's set")
            return
        want = column(mine_name, ne0)
        got, at = rows(theirs[fork_name], ne0)
        idx = [P.index(p) for p in at]
        a = want[idx]
        print(f"  {label:<12} rel {rel(a, got):.3e}  maxabs {np.abs(a - got).max():.3e}  |ref|max {np.abs(a).max():.3e}"
              f"  ({len(at)} positions)")

    print(f"[ling33] {args.set} against {args.fork}: {n} ids, {len(P)} positions")
    report("embd", "embd", "model.input_embed", H)
    for l in range(layers):
        kind = "CSA" if l in csa else "KDA"
        print(f"layer {l} ({kind}{', moe' if l in moe else ''})")
        report("mixer", f"attn_out-{l}", f"{'mla' if l in csa else 'kda'}_out-{l}", H)
        report("l_out", f"l_out-{l}", f"l_out-{l}", H)
        if l in moe:
            k = mine[f"ffn_moe_topk-{l}"][1][0]
            ids = mine[f"ffn_moe_topk-{l}"][2].reshape(-1, k).astype(np.int64)
            weights = mine[f"ffn_moe_weights-{l}"][2].reshape(-1, k)
            name, wname = f"ffn_moe_topk-{l}", f"ffn_moe_weights_scaled-{l}"
            if name not in theirs or wname not in theirs:
                print(f"  routing      {name} or {wname}: not in the fork's set")
            else:
                t_ids, at = rows(theirs[name], k)
                t_w, _ = rows(theirs[wname], k)
                bad, worst = 0, 0.0
                for row, p in enumerate(at):
                    i = P.index(p)
                    order = np.argsort(t_ids[row].astype(np.int64), kind="stable")
                    if not np.array_equal(ids[i], t_ids[row].astype(np.int64)[order]):
                        bad += 1
                    else:
                        worst = float(np.maximum(worst, np.abs(weights[i] - t_w[row][order]).max()))
                margin = mine[f"ffn_moe_margin-{l}"][2].reshape(-1, 2)
                print(f"  routing      experts differ at {bad}/{len(at)} positions; weights maxabs {worst:.3e}"
                      f"; smallest group gap {margin[:, 0].min():.3e}, pick gap {margin[:, 1].min():.3e}")
        if l in csa:
            name = f"kq_mask_dsa-{l}"
            if name not in theirs:
                print(f"  selection    {name}: not in the fork's set")
                continue
            ty, ne, vals = theirs[name]
            n_kv = ne[0]
            mask = vals.reshape(-1, n_kv)  # one row a query position
            if mask.shape[0] != n:
                refuse(f"{name} has {mask.shape[0]} rows, the prompt {n}", 65)
            K = mine[f"indexer_pools-{l}"][1][0]
            pools = mine[f"indexer_pools-{l}"][2].reshape(-1, K).astype(np.int64)
            differ, total = [], 0
            for i, p in enumerate(P):
                full = (p + 1) // ratio
                want = set()
                for b in pools[i]:
                    if b >= 0:
                        want |= set(range(b * ratio, (b + 1) * ratio))
                want |= set(range(full * ratio, p + 1))
                got = set(np.nonzero(mask[p] == 0.0)[0].tolist())
                total += len(want ^ got)
                if want != got:
                    differ.append((p, len(want - got), len(got - want)))
            margin = mine[f"indexer_margin-{l}"][2]
            pos = margin[margin >= 0]
            print(f"  selection    tokens differ at {len(differ)}/{len(P)} positions ({total} tokens)"
                  + (f", first (pos, ref only, fork only) {differ[:3]}" if differ else "")
                  + (f"; smallest pool gap {pos.min():.3e}" if pos.size else "; nothing left out"))
    last = min(LAST_ROWS, n)
    for label, name in (("result_norm", "result_norm"), ("logits", "result_output")):
        if name in theirs:
            ty, ne, vals = theirs[name]
            a = mine[name][2].reshape(last, -1)
            b = vals.reshape(ne[1], -1)
            a, b = a[-b.shape[0]:], b[-a.shape[0]:]
            print(f"{label}: rel {rel(a, b):.3e}  maxabs {np.abs(a - b).max():.3e}  ({b.shape[0]} positions)")
            if label == "logits":
                print(f"  argmax ref {int(a[-1].argmax())} fork {int(b[-1].argmax())}")
        else:
            print(f"{label}: not in the fork's set")


# ---------------------------------------------------------------------------------------------------------------------
# check-fla: the replacements against flash-linear-attention, in the venv that holds it
# ---------------------------------------------------------------------------------------------------------------------
def cmd_check_fla(args):
    os.environ.setdefault("TRITON_INTERPRET", "1")
    import numpy as np
    import torch
    from triton.runtime import autotuner

    # The CPU interpreter has no card to tune on: each kernel keeps its first config (a block size and a warp count; the
    # arithmetic is the same under every one), so the autotuner never benchmarks.
    init = autotuner.Autotuner.__init__

    def one_config(self, fn, arg_names, configs, *a, **k):
        init(self, fn, arg_names, list(configs)[:1], *a, **k)

    autotuner.Autotuner.__init__ = one_config
    from triton.runtime import interpreter

    # triton 3.9.0's interpreter hands `bool & (scalar < n)` to its memory ops as 0/1 integers, which they refuse
    # ("mask has unsupported dtype"); such a mask is its own booleans.
    def boolean(mask):
        data = mask.data
        if data.dtype != np.bool_:
            if not np.isin(data, (0, 1)).all():
                refuse(f"check-fla: the interpreter's mask of dtype {data.dtype} holds values beside 0 and 1")
            mask = interpreter.TensorHandle(data.astype(np.bool_), mask.dtype)
        return mask

    builder = interpreter.InterpreterBuilder
    load, store = builder.create_masked_load, builder.create_masked_store
    builder.create_masked_load = lambda s, p, m, o, c, v: load(s, p, boolean(m), o, c, v)
    builder.create_masked_store = lambda s, p, val, m, c: store(s, p, val, boolean(m), c)
    import builtins

    import triton.language as tl
    from fla.ops.common import chunk_delta_h

    # And a kernel's `for i in range(n)` counts in Python ints there, where compiled Triton counts in int32 tensors.
    chunk_delta_h.range = lambda *a: (tl.core.tensor(interpreter.TensorHandle(np.array(i, dtype=np.int32), tl.int32),
                                                     tl.int32) for i in builtins.range(*a))
    from fla.modules import FusedRMSNormGated, ShortConvolution
    from fla.ops.kda import chunk_kda, fused_recurrent_kda
    from fla.ops.kda.naive import naive_recurrent_kda

    torch.manual_seed(args.seed)
    B, H, K = 1, 4, 64
    lower_bound = -5.0
    bound = 1e-4
    worst = {}

    def relerr(a, b):
        return float((a.double() - b.double()).norm() / b.double().norm())

    def note(name, e):
        # A NaN is over every bound, so the test is `e <= bound`: `e > bound` would let it through.
        assert name not in worst, name
        worst[name] = e
        print(f"[check-fla] {name:<20} rel {e:.3e} {'ok' if e <= bound else 'FAIL'} (bound {bound:g})", flush=True)

    with torch.inference_mode():
        x = torch.randn(1, 200, 64)
        fc = ShortConvolution(hidden_size=64, kernel_size=4, activation="silu")
        mc = short_conv_class()(64, 4, activation="silu")
        mc.weight.copy_(fc.weight)
        note("conv", relerr(mc(x)[0], fc(x)[0]))

        x, g = torch.randn(1, 5, H, 16), torch.randn(1, 5, H, 16)
        fn = FusedRMSNormGated(16, eps=1e-6, activation="sigmoid")
        fn.weight.copy_(torch.randn(16))
        mn = norm_gated_class()(16, eps=1e-6, activation="sigmoid")
        mn.weight.copy_(fn.weight)
        note("norm_gated", relerr(mn(x, g), fn(x, g)))

        # 40 ids takes fla's fused recurrent kernel, 200 its chunked one, as the publisher chooses by length.
        for T, kernel, extra in ((40, fused_recurrent_kda, {}), (200, chunk_kda, {"safe_gate": True})):
            q, k = torch.randn(B, T, H, K), torch.randn(B, T, H, K)
            v, gg = torch.randn(B, T, H, K), torch.randn(B, T, H, K)
            beta = torch.sigmoid(torch.randn(B, T, H))
            A_log = torch.log(torch.rand(H) * 15 + 1)
            dt_bias = torch.randn(H * K)
            mine = kda_forward(q, k, v, gg, beta, A_log, dt_bias, lower_bound, mutate=args.mutate)
            decay = kda_decay(gg, A_log, dt_bias, lower_bound)
            formula, _ = naive_recurrent_kda(l2norm_fla(q), l2norm_fla(k), v, decay, beta)
            note(f"naive formula T={T}", relerr(mine, formula))
            out, _ = kernel(q=q, k=k, v=v, g=gg, beta=beta, A_log=A_log, dt_bias=dt_bias, output_final_state=True,
                            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, lower_bound=lower_bound, **extra)
            note(f"kernel T={T}", relerr(mine, out))
    bad = {n: e for n, e in worst.items() if not e <= bound}
    if bad:
        print(f"[check-fla] FAIL: {sorted(bad)}" + (f" (mutant {args.mutate})" if args.mutate else ""))
        sys.exit(1)
    print("[check-fla] the four replacements agree with flash-linear-attention")


def main():
    ap = argparse.ArgumentParser(prog="ling33_ref.py")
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
    p.add_argument("--code")
    p.add_argument("--fixture-line")
    p.add_argument("--sets")
    p.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 1))
    p = sub.add_parser("toy")
    p.add_argument("--out", required=True)
    p.add_argument("--config", required=True, help="the publisher's folder: config.json and the tokenizer files")
    p.add_argument("--seed", type=int, default=33)
    p.add_argument("--cut", action="store_true", help="mark the shards with bloomery.fixture.* keys, as a cut has")
    p = sub.add_parser("ids")
    p.add_argument("--out", required=True)
    p.add_argument("--sets")
    p.add_argument("--vocab", type=int, default=VOCAB)
    p = sub.add_parser("compare")
    p.add_argument("--set", required=True)
    p.add_argument("--fork", required=True)
    p = sub.add_parser("check-fla")
    p.add_argument("--mutate", choices=["scale", "l2", "gate"])
    p.add_argument("--seed", type=int, default=33)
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
    elif args.cmd == "toy":
        cmd_toy(args)
    elif args.cmd == "ids":
        cmd_ids(args)
    elif args.cmd == "compare":
        cmd_compare(args)
    else:
        cmd_check_fla(args)


if __name__ == "__main__":
    main()
