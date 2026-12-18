#!/usr/bin/env python3
"""Oracle and fixture writer for the mistral5 wide residual and latent MoE block (host reference math).

Writes `mistral5_moe.bin` (float32 little-endian arrays, back to back) and `mistral5_moe.json` (the index: name -> offset in
floats and shape, the integer arrays, the spec and the non-vacuity facts) that `crates/model/src/arch/mistral5/{wide,moe,block}.rs`
test against. Seeded synthetic weights; no checkpoint is read.

    uv run --with torch --with numpy python -I tools/ref/mistral5/moe_ref.py --ref <ref tree> --out crates/model/data

What runs where (Mistral's vLLM fork, `models/mistral/mistral_large5/nvidia`, read-only, imported as it is):
  * `wide_residual.py`: `WideResidualReadout.read_normed`, `WideResidualConnection.write`, `write_and_read` and `wide_reads` run as
    the reference's own code, on its non-CUDA branch (`current_platform.is_cuda()` is False).
  * `moe.py`: `sigmoid_bias_routing` (CPU branch), `clamped_relu2` and `MistralLatentMoE.forward` run as the reference's own code.
    `MistralLatentMoE.__init__` builds FusedMoE and vLLM linears and cannot run here, so the instance is made with `__new__` and its
    members are stand-ins: plain `F.linear` for the gate and the three projections, `RMSNorm` = the reference's `ir/ops/layernorm.py`
    `rms_norm` function (its source, extracted), and `experts` = TRANSCRIBED (FusedMoE's Triton kernels are the only implementation):
    per token, per picked expert, `w2 @ clamped_relu2(w1 @ x)`, weighted by the router weights, summed in slot order.
  * `mlp.py`: `ClampedReLU2FeedForward.forward` runs as written (shared expert and the dense FFN); its activation is the Triton
    kernel `_clamped_relu2_kernel`, TRANSCRIBED as a torch op (`relu(s * tanh(x * (1 / s))).square()`), and the row-parallel call is
    a plain call.
  * `model.py` `MistralLarge5DecoderLayer.forward` (lines 447-685) is TRANSCRIBED for its single-GPU, no-overlap, no-SP branch: it is
    welded to attention, the side stream and vLLM config; the order of reads, writes and the shortcut input is copied line for line.
  * The bf16 stream rows come from a numpy TRANSCRIPTION of the Triton kernel `_fused_wide_read_rms_norm_kernel`
    (`wide_residual.py:115-237`), the only implementation of the bf16-stream path the served model runs.
Everything else of `vllm.*` is a stub module: importing the reference needs no vLLM, triton or transformers.
"""

import argparse
import ast
import importlib.abc
import importlib.machinery
import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NV = "vllm.models.mistral.mistral_large5.nvidia"
REAL_MODULES = {f"{NV}.wide_residual": "wide_residual.py", f"{NV}.mlp": "mlp.py", f"{NV}.moe": "moe.py"}

SPEC = dict(
    dim=32, streams=3, latent=8, n_experts=32, n_used=10, expert_ff=12, shared_ff=16, dense_ff=40,
    routed_scale=3.16, clamp_scale=16.0, norm_eps=1e-5, max_forget=0.1, tokens=4,
)


# --------------------------------------------------------------------------------------------------------------------
# Importing the reference without vLLM
# --------------------------------------------------------------------------------------------------------------------
class _StubMeta(type):
    """A stub is a class so that `class X(Stub)`, `Stub | None`, `Stub[...]` and `@Stub(...)` all evaluate."""

    def __getattr__(cls, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _make_stub(f"{cls.__name__}.{name}")

    def __call__(cls, *args, **kwargs):
        if len(args) == 1 and not kwargs and callable(args[0]) and not isinstance(args[0], _StubMeta):
            return args[0]  # decorator form: the decorated function stays itself
        return _make_stub(f"{cls.__name__}()")

    def __getitem__(cls, item):
        return cls


def _make_stub(name):
    return _StubMeta(name.split(".")[-1] or "Stub", (), {})


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _make_stub(name)


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    STUB_ROOTS = ("vllm", "triton", "transformers")

    def __init__(self, nv_dir):
        self.nv_dir = Path(nv_dir)

    def find_spec(self, fullname, path=None, target=None):
        if fullname in REAL_MODULES:
            return importlib.util.spec_from_file_location(fullname, self.nv_dir / REAL_MODULES[fullname])
        if fullname.split(".")[0] in self.STUB_ROOTS:
            spec = importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            return spec
        return None

    def create_module(self, spec):
        if spec.name == "vllm.platforms":
            module = types.ModuleType(spec.name)
            module.current_platform = types.SimpleNamespace(
                is_cuda=lambda: False, is_arch_support_pdl=lambda: False, is_device_capability=lambda *_: False,
                is_device_capability_family=lambda *_: False,
            )
            return module
        module = _StubModule(spec.name)
        module.__path__ = []
        return module

    def exec_module(self, module):
        return None


def extract_function(path, name):
    """The source of one top-level function, decorators stripped, executed on its own (`ir/ops/layernorm.py` is registered
    through vLLM's op registry, which is not importable here)."""
    tree = ast.parse(Path(path).read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            node.decorator_list = []
            module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
            namespace = {"torch": torch, "Tensor": torch.Tensor}
            exec(compile(module, str(path), "exec"), namespace)
            return namespace[name]
    raise SystemExit(f"{path}: no function {name}")


class Reference:
    def __init__(self, ref_root):
        root = Path(ref_root).expanduser()
        nv_dir = root / "vllm/models/mistral/mistral_large5/nvidia"
        sys.meta_path.insert(0, _Finder(nv_dir))
        self.wide = importlib.import_module(f"{NV}.wide_residual")
        self.mlp = importlib.import_module(f"{NV}.mlp")
        self.moe = importlib.import_module(f"{NV}.moe")
        self.rms_norm = extract_function(root / "vllm/ir/ops/layernorm.py", "rms_norm")
        for module, file in ((self.wide, "wide_residual.py"), (self.mlp, "mlp.py"), (self.moe, "moe.py")):
            assert Path(module.__file__).name == file, f"{file} was not imported from the reference tree"
        assert isinstance(self.wide.wide_reads, types.FunctionType) and isinstance(self.moe.sigmoid_bias_routing, types.FunctionType)
        self.clamp_mode = "clamped"  # "plain" turns the clamp off for the non-vacuity runs
        lib = torch.library.Library("vllm", "FRAGMENT")
        lib.define("mistral_large5_clamped_relu2(Tensor x, float s) -> Tensor")
        lib.impl("mistral_large5_clamped_relu2", self._mlp_kernel, "CPU")
        self._lib = lib
        self.mlp.call_row_parallel = lambda linear, x: linear(x)

    def _mlp_kernel(self, x, scale):
        # TRANSCRIPTION of mlp.py `_clamped_relu2_kernel`: clamped = s * tanh(x * (1 / s)); relu; square; to the out dtype.
        xf = x.float()
        if self.clamp_mode == "plain":
            return (torch.relu(xf) * torch.relu(xf)).to(x.dtype)
        clamped = scale * torch.tanh(xf * (1.0 / scale))
        relu = torch.relu(clamped)
        return (relu * relu).to(x.dtype)

    def clamped_relu2(self, x, scale):
        if self.clamp_mode == "plain":
            return torch.relu(x).square()
        return self.moe.clamped_relu2(x, scale)


class RefRMSNorm(nn.Module):
    """Stands in for vLLM's RMSNorm: forward is the reference's own `rms_norm` source."""

    def __init__(self, ref, weight, eps, taps=None, name=None):
        super().__init__()
        self.weight = nn.Parameter(torch.as_tensor(weight).clone(), requires_grad=False)
        self.variance_epsilon = eps
        self._rms_norm, self._taps, self._name = ref.rms_norm, taps, name

    def forward(self, x):
        y = self._rms_norm(x, self.weight.data, self.variance_epsilon)
        if self._taps is not None:
            self._taps[self._name] = y.detach().clone()
        return y


class Lin(nn.Module):
    """A linear in vLLM's calling convention: returns `(y, None)`; weight `[out, in]`, f32 compute."""

    def __init__(self, weight, taps=None, name=None):
        super().__init__()
        self.weight = torch.as_tensor(weight)
        self._taps, self._name = taps, name

    def forward(self, x):
        y = F.linear(x.float(), self.weight.float())
        if self._taps is not None:
            self._taps[self._name] = y.detach().clone()
        return y, None


class StandInExperts(nn.Module):
    """TRANSCRIPTION of FusedMoE for ML5 (Triton fused experts): router, then per token the picked experts."""

    def __init__(self, ref, w1, w2, biases, spec, taps):
        super().__init__()
        self.ref, self.w1, self.w2, self.biases, self.spec, self.taps = ref, w1, w2, biases, spec, taps

    def forward(self, x_latent, router_logits):
        spec, ref = self.spec, self.ref
        t = router_logits.shape[0]
        weights, ids = ref.moe.sigmoid_bias_routing(
            None, router_logits, spec["n_used"], True, router_biases=self.biases, routed_scale=spec["routed_scale"],
            bias_space="score", is_padding=torch.zeros(t, dtype=torch.bool),
        )
        self.taps["ids"], self.taps["weights"] = ids.clone(), weights.clone()
        out = torch.zeros(t, spec["latent"], dtype=torch.float32)
        pre = []
        for i in range(t):
            for j in range(spec["n_used"]):
                e = int(ids[i, j])
                h = self.w1[e] @ x_latent[i]
                pre.append(h)
                a = ref.clamped_relu2(h, spec["clamp_scale"])
                out[i] += weights[i, j] * (self.w2[e] @ a)
        self.taps["expert_pre"] = torch.stack(pre)
        self.taps["latent_sum"] = out.clone()
        return out


# --------------------------------------------------------------------------------------------------------------------
# Seeded weights
# --------------------------------------------------------------------------------------------------------------------
def bf16v(x):
    """Round to bf16 and back: the checkpoint stores logits and norm weights in bf16, the loader widens them."""
    return torch.as_tensor(np.asarray(x, dtype=np.float32)).to(torch.bfloat16).to(torch.float32)


class Gen:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def normal(self, *shape, scale=1.0):
        return torch.as_tensor((self.rng.standard_normal(shape) * scale).astype(np.float32))

    def uniform(self, shape, lo, hi):
        return torch.as_tensor(self.rng.uniform(lo, hi, shape).astype(np.float32))

    def connection(self, spec, reader_only=False):
        s = spec["streams"]
        c = {"read_logit": bf16v(self.uniform((s,), -1.5, 1.5))}
        if not reader_only:
            c["write_logit"] = bf16v(self.uniform((s,), -0.5, 1.0))
            c["retention_logit"] = bf16v(self.uniform((s,), 0.0, 4.0))
        return c

    def norm(self, n):
        return bf16v(1.0 + 0.3 * self.rng.standard_normal(n))


def make_block(g, spec, kind):
    d, lat, e, ff, sff, dff = (spec[k] for k in ("dim", "latent", "n_experts", "expert_ff", "shared_ff", "dense_ff"))
    blk = {"kind": kind, "mixer": g.normal(d, d, scale=2.0 / math.sqrt(d)), "attn_conn": g.connection(spec),
           "attn_norm": g.norm(d)}
    if kind == "nomix":
        return blk
    blk["ffn_conn"], blk["ffn_norm"] = g.connection(spec), g.norm(d)
    if kind == "dense":
        blk["w1"] = g.normal(dff, d, scale=10.0 / math.sqrt(d))
        blk["w2"] = g.normal(d, dff, scale=1.0 / (math.sqrt(dff) * 60.0))
        return blk
    blk["shortcut_conn"], blk["shortcut_norm"] = g.connection(spec, reader_only=True), g.norm(d)
    blk["gate"] = g.normal(e, d, scale=2.0 / math.sqrt(d))
    blk["biases"] = g.normal(e, scale=0.1)
    blk["down"] = g.normal(lat, d, scale=1.0 / math.sqrt(d))
    blk["w1"] = g.normal(e, ff, lat, scale=12.0 / math.sqrt(lat))
    blk["w2"] = g.normal(e, lat, ff, scale=1.0 / (math.sqrt(ff) * 80.0))
    blk["routed_norm"] = g.norm(lat)
    blk["up"] = g.normal(d, lat, scale=1.0 / math.sqrt(lat))
    blk["sw1"] = g.normal(sff, d, scale=10.0 / math.sqrt(d))
    blk["sw2"] = g.normal(d, sff, scale=1.0 / (math.sqrt(sff) * 60.0))
    return blk


# --------------------------------------------------------------------------------------------------------------------
# One block, as model.py MistralLarge5DecoderLayer.forward (single GPU, no overlap, no SP), on the reference's own modules
# --------------------------------------------------------------------------------------------------------------------
def build_modules(ref, blk, spec, taps):
    eps, mf, s = spec["norm_eps"], spec["max_forget"], spec["streams"]

    def conn(c, writer=True):
        m = ref.wide.WideResidualConnection(s, mf) if writer else ref.wide.WideResidualReadout(s)
        m.read_logit.data = c["read_logit"].clone()
        if writer:
            m.write_logit.data, m.retention_logit.data = c["write_logit"].clone(), c["retention_logit"].clone()
        return m

    mods = {"attn_conn": conn(blk["attn_conn"]), "attn_norm": RefRMSNorm(ref, blk["attn_norm"], eps)}
    if blk["kind"] == "nomix":
        return mods
    mods["ffn_conn"], mods["ffn_norm"] = conn(blk["ffn_conn"]), RefRMSNorm(ref, blk["ffn_norm"], eps)
    if blk["kind"] == "dense":
        ffn = ref.mlp.ClampedReLU2FeedForward.__new__(ref.mlp.ClampedReLU2FeedForward)
        nn.Module.__init__(ffn)
        ffn.clamp_scale, ffn.w1, ffn.w2 = spec["clamp_scale"], Lin(blk["w1"]), Lin(blk["w2"])
        mods["mlp"] = ffn
        return mods
    mods["shortcut_conn"] = conn(blk["shortcut_conn"], writer=False)
    mods["shortcut_norm"] = RefRMSNorm(ref, blk["shortcut_norm"], eps)
    moe = ref.moe.MistralLatentMoE.__new__(ref.moe.MistralLatentMoE)
    nn.Module.__init__(moe)
    moe.gate = Lin(blk["gate"], taps, "router_logits")
    moe.routed_expert_down_proj = Lin(blk["down"], taps, "latent")
    moe.experts = StandInExperts(ref, blk["w1"], blk["w2"], blk["biases"], spec, taps)
    moe.routed_expert_norm = RefRMSNorm(ref, blk["routed_norm"], eps, taps, "latent_normed")
    moe.routed_expert_up_proj = Lin(blk["up"], taps, "routed_up")
    shared = ref.mlp.ClampedReLU2FeedForward.__new__(ref.mlp.ClampedReLU2FeedForward)
    nn.Module.__init__(shared)
    shared.clamp_scale, shared.w1, shared.w2 = spec["clamp_scale"], Lin(blk["sw1"]), Lin(blk["sw2"])
    moe.shared_experts = shared
    mods["mlp"] = moe
    return mods


def run_block(ref, blk, mods, streams, spec, taps, shortcut_from_post_mixer=False):
    wide, WideRead = ref.wide, ref.wide.WideRead
    is_moe = blk["kind"] == "moe"
    reads = [WideRead(mods["attn_conn"], mods["attn_norm"])]
    if is_moe:
        reads.append(WideRead(mods["shortcut_conn"], mods["shortcut_norm"]))
    _, block_input = wide.wide_reads(streams, tuple(reads))  # model.py:477
    taps["mixer_in"] = block_input[0][0].clone()
    mixer_output = block_input[0][0] @ blk["mixer"].T  # the toy mixer: one f32 matrix
    taps["mixer_out"] = mixer_output.clone()
    connection, update = mods["attn_conn"], mixer_output
    if blk["kind"] != "nomix":
        ffn_read = WideRead(mods["ffn_conn"], mods["ffn_norm"])
        streams, (ffn_result,) = connection.write_and_read(streams, mixer_output, None, (ffn_read,))  # model.py:569
        taps["after_mixer"], taps["ffn_in"] = streams.clone(), ffn_result[1].clone()
        connection = mods["ffn_conn"]
        if is_moe:
            shortcut, down_in = block_input[1]  # the block-start row (model.py:650)
            taps["shortcut"] = shortcut.clone()
            if shortcut_from_post_mixer:
                _, ((shortcut, down_in),) = wide.wide_reads(streams, (WideRead(mods["shortcut_conn"], mods["shortcut_norm"]),))
            routed, shared = mods["mlp"](ffn_result[1], shortcut, down_in)  # model.py:653
            taps["shared"] = shared.clone()
            update = routed + shared  # model.py:673-678: `update, extra_update = routed, shared`, a write adds the two
        else:
            update = mods["mlp"](ffn_result[1])
            taps["dense"] = update.clone()
    return connection.write(streams, update)


def run_stack(ref, blocks, streams, spec, wrong_shortcut=False):
    all_taps = []
    for i, blk in enumerate(blocks):
        taps = {}
        mods = build_modules(ref, blk, spec, taps)
        streams = run_block(ref, blk, mods, streams, spec, taps, shortcut_from_post_mixer=wrong_shortcut)
        taps["out_streams"] = streams.clone()
        all_taps.append(taps)
    return streams, all_taps


# --------------------------------------------------------------------------------------------------------------------
# The Triton read/write kernel, bf16 streams (TRANSCRIPTION of wide_residual.py:115-237 and _rms_norm_store:58-81)
# --------------------------------------------------------------------------------------------------------------------
def rbf(x):
    return x.to(torch.bfloat16).to(torch.float32)


def fma32(a, b, c):
    return (a.double() * b.double() + c.double()).float()


def kernel_write_read(streams, update, write_logit, retention_logit, read_logit, weight, eps, max_forget, spec, extra=None):
    """One fused write (optional) and read+RMSNorm, bf16 streams and bf16 norm weight. `streams` is [T, S, D] holding bf16
    values; returns (new streams [T, S, D] bf16 values, normed out [T, D] bf16 values)."""
    s_n = spec["streams"]
    x = streams.clone()
    if update is not None and extra is not None:
        update = update + extra  # the kernel loads both as f32 and adds them there (EXTRA_UPDATE)
    if update is not None:
        for s in range(s_n):
            write = torch.sigmoid(write_logit[s]) * 2.0
            retention = fma32(torch.sigmoid(-retention_logit[s]), torch.tensor(-max_forget, dtype=torch.float32), torch.tensor(1.0))
            x[:, s] = rbf(fma32(update, write, x[:, s] * retention))
    mix = torch.zeros_like(x[:, 0])
    for s in range(s_n):
        factor = 1.0 / (1.0 + torch.exp(-read_logit[s]))
        mix = fma32(rbf(factor), x[:, s], mix)
    xm = rbf(mix)
    variance = (xm * xm).sum(-1, keepdim=True) / spec["dim"]
    out = rbf(xm * torch.rsqrt(variance + eps) * weight)
    return x, out


# --------------------------------------------------------------------------------------------------------------------
# Router cases
# --------------------------------------------------------------------------------------------------------------------
def kernel_topk(logits, bias, k, bias_on_logits, routed_scale):
    """TRANSCRIPTION of `_sigmoid_bias_topk_kernel` (moe.py:51-102), one row: the packed (key, reversed column) integer is
    maximised k times, so equal keys go to the lower column."""
    e = logits.shape[0]
    block_e = 1 << (e - 1).bit_length()
    lg = logits.numpy().astype(np.float32)
    bs = bias.numpy().astype(np.float32)
    sig = (np.float32(1) / (np.float32(1) + np.exp(-lg))).astype(np.float32)
    keys = (lg + bs) if bias_on_logits else (sig + bs)
    keys = np.where(keys != keys, np.float32("inf"), keys).astype(np.float32)
    bits = keys.view(np.int32)
    ordered = np.where(bits < 0, bits ^ np.int32(0x7FFFFFFF), bits)
    cols = np.arange(e, dtype=np.int64)
    packed = (ordered.astype(np.int64) << 32) | (block_e - 1 - cols)
    ids = []
    for _ in range(k):
        best = packed.max()
        packed = np.where(packed == best, np.int64(-(2**63)), packed)
        ids.append(block_e - 1 - int(best & 0x7FFFFFFF))
    w = sig[ids]
    w = (w / w.sum(dtype=np.float32) * np.float32(routed_scale)).astype(np.float32)
    return np.array(ids, dtype=np.int64), w


def key_margin(keys, k):
    """The smallest gap between neighbours in the k+1 largest keys: how far a float rounding is from changing a pick or its order."""
    top = np.sort(keys)[::-1][: k + 1]
    return float(np.min(top[:-1] - top[1:]))


def router_case(ref, g, spec, tokens, bias_space):
    e, k = spec["n_experts"], spec["n_used"]
    for _ in range(200):
        logits = g.normal(tokens, e, scale=2.0)
        bias = g.normal(e, scale=0.2)
        sig = torch.sigmoid(logits)
        keys = (sig + bias) if bias_space == "score" else (logits + bias)
        margin = min(key_margin(keys[t].numpy(), k) for t in range(tokens))
        if margin > 2e-3:
            break
    else:
        raise SystemExit("no router case with a margin")
    w, ids = ref.moe.sigmoid_bias_routing(
        None, logits, k, True, router_biases=bias, routed_scale=spec["routed_scale"], bias_space=bias_space,
        is_padding=torch.zeros(tokens, dtype=torch.bool),
    )
    for t in range(tokens):  # the kernel transcription and the torch branch agree on this case
        kid, kw = kernel_topk(logits[t], bias, k, bias_space == "logit", spec["routed_scale"])
        assert kid.tolist() == ids[t].tolist(), (t, kid, ids[t])
        assert np.allclose(kw, w[t].numpy(), rtol=1e-6, atol=1e-7)
    return logits, bias, ids, w, margin


def tie_case(spec):
    """Keys that tie exactly across the pick boundary: 8 clear leaders, 4 experts with identical logit and bias, the rest below.
    n_used 10 takes two of the four: the kernel's packed key takes the lower columns."""
    e = spec["n_experts"]
    logits = np.full(e, -3.0, dtype=np.float32)
    bias = np.zeros(e, dtype=np.float32)
    leaders = [1, 4, 6, 11, 17, 23, 27, 30]
    for i, c in enumerate(leaders):
        logits[c] = 2.0 + 0.25 * i
    tied = [5, 9, 14, 21]
    for c in tied:
        logits[c] = 0.5
    rest = [c for c in range(e) if c not in leaders and c not in tied]
    for i, c in enumerate(rest):
        logits[c] = -3.0 - 0.1 * i
    lg, bs = torch.as_tensor(logits), torch.as_tensor(bias)
    kid, kw = kernel_topk(lg, bs, spec["n_used"], False, spec["routed_scale"])
    assert sorted(kid[8:].tolist()) == [5, 9], kid
    return logits, bias, kid, kw


# --------------------------------------------------------------------------------------------------------------------
# Fixture assembly
# --------------------------------------------------------------------------------------------------------------------
class Fixture:
    def __init__(self):
        self.chunks, self.index, self.ints, self.facts, self.offset = [], {}, {}, {}, 0

    def add(self, name, value):
        arr = np.ascontiguousarray(torch.as_tensor(value).detach().cpu().numpy().astype("<f4"))
        assert name not in self.index, name
        self.index[name] = {"off": self.offset, "shape": list(arr.shape)}
        self.chunks.append(arr.tobytes())
        self.offset += arr.size

    def add_ints(self, name, value):
        self.ints[name] = np.asarray(value).astype(np.int64).reshape(-1).tolist()  # row-major, [tokens][slots] flattened

    def write(self, out_dir, header):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        blob = b"".join(self.chunks)
        (out / "mistral5_moe.bin").write_bytes(blob)
        doc = dict(header, arrays=self.index, ints=self.ints, facts=self.facts)
        text = json.dumps(doc, indent=1, sort_keys=False)
        (out / "mistral5_moe.json").write_text(text + "\n")
        return len(blob), len(text)


def add_block_weights(fx, prefix, blk):
    skip = {"kind"}
    for name, value in blk.items():
        if name in skip:
            continue
        if isinstance(value, dict):
            for sub, v in value.items():
                fx.add(f"{prefix}.{name}.{sub}", v)
        else:
            fx.add(f"{prefix}.{name}", value)


def build(args):
    ref = Reference(args.ref)
    spec = dict(SPEC)
    fx = Fixture()
    g = Gen(args.seed)
    t, s, d = spec["tokens"], spec["streams"], spec["dim"]

    # ---- wide residual primitives, f32 (the reference's torch branch) --------------------------------------------------
    conn = g.connection(spec)
    norm_w = g.norm(d)
    w_streams = g.normal(t, s * d, scale=2.0)
    w_update = g.normal(t, d)
    w_extra = g.normal(t, d)
    c = ref.wide.WideResidualConnection(s, spec["max_forget"])
    c.read_logit.data, c.write_logit.data, c.retention_logit.data = conn["read_logit"], conn["write_logit"], conn["retention_logit"]
    norm = RefRMSNorm(ref, norm_w, spec["norm_eps"])
    written = c.write(w_streams, w_update)
    normed = c.read_normed(written, norm)
    fused_streams, ((fused_normed, _),) = ref.wide.wide_reads(w_streams, (ref.wide.WideRead(c, norm),), (c, w_update, None))
    assert torch.equal(fused_streams, written) and torch.equal(fused_normed, normed)
    _, ((read_only, _),) = ref.wide.wide_reads(w_streams, (ref.wide.WideRead(c, norm),))
    two_update_streams, ((two_update_normed, _),) = ref.wide.wide_reads(w_streams, (ref.wide.WideRead(c, norm),), (c, w_update, w_extra))
    readout = ref.wide.WideResidualReadout(s)
    readout.read_logit.data = conn["read_logit"]
    for name, v in [("w.streams", w_streams), ("w.update", w_update), ("w.extra", w_extra), ("w.norm", norm_w),
                    ("w.read_logit", conn["read_logit"]), ("w.write_logit", conn["write_logit"]),
                    ("w.retention_logit", conn["retention_logit"]), ("w.written", written), ("w.normed", normed),
                    ("w.read_only", read_only), ("w.two_update_streams", two_update_streams),
                    ("w.two_update_normed", two_update_normed), ("w.readout", readout.read_normed(w_streams, norm))]:
        fx.add(name, v)

    # ---- the bf16-stream kernel rows ------------------------------------------------------------------------------------
    b_streams, b_update, b_extra = rbf(w_streams.reshape(t, s, d)), rbf(w_update), rbf(w_extra)
    b_norm = bf16v(norm_w.numpy())
    new_s, out = kernel_write_read(b_streams, b_update + 0.0, conn["write_logit"], conn["retention_logit"], conn["read_logit"], b_norm,
                                   spec["norm_eps"], spec["max_forget"], spec)
    ro_s, ro_out = kernel_write_read(b_streams, None, None, None, conn["read_logit"], b_norm, spec["norm_eps"], spec["max_forget"], spec)
    new_s2, out2 = kernel_write_read(b_streams, b_update, conn["write_logit"], conn["retention_logit"], conn["read_logit"], b_norm,
                                     spec["norm_eps"], spec["max_forget"], spec, extra=b_extra)
    for name, v in [("k.streams", b_streams), ("k.update", b_update), ("k.extra", b_extra), ("k.norm", b_norm),
                    ("k.written", new_s), ("k.normed", out), ("k.read_only", ro_out), ("k.written_extra", new_s2),
                    ("k.normed_extra", out2)]:
        fx.add(name, v)

    # ---- router cases -----------------------------------------------------------------------------------------------------
    for space in ("score", "logit"):
        logits, bias, ids, w, margin = router_case(ref, g, spec, 6, space)
        fx.add(f"r.{space}.logits", logits)
        fx.add(f"r.{space}.bias", bias)
        fx.add_ints(f"r.{space}.ids", ids)
        fx.add(f"r.{space}.weights", w)
        fx.facts[f"r.{space}.key_margin"] = margin
    t_logits, t_bias, t_ids, t_w = tie_case(spec)
    fx.add("r.tie.logits", t_logits)
    fx.add("r.tie.bias", t_bias)
    fx.add_ints("r.tie.ids", t_ids)
    fx.add("r.tie.weights", t_w)

    # ---- the clamp ---------------------------------------------------------------------------------------------------------
    grid = np.concatenate([np.linspace(-40, 40, 41), [-1e-3, 1e-3, 7.99, 8.01, 15.99, 16.01, 100.0, -100.0]]).astype(np.float32)
    x32 = torch.as_tensor(grid)
    clamp32 = ref.moe.clamped_relu2(x32, spec["clamp_scale"])
    mlp_form = torch.relu(spec["clamp_scale"] * torch.tanh(x32 * (1.0 / spec["clamp_scale"])))
    mlp_form = mlp_form * mlp_form
    assert torch.equal(clamp32, mlp_form), "moe.py and mlp.py forms differ in f32"
    xb = rbf(x32)
    clampb = ref.moe.clamped_relu2(xb.to(torch.bfloat16), spec["clamp_scale"]).to(torch.float32)
    fx.add("c.x", x32)
    fx.add("c.f32", clamp32)
    fx.add("c.x_bf16", xb)
    fx.add("c.routed_bf16", clampb)

    # ---- the stack: a no-FFN block, a MoE block, a dense block, the readout ------------------------------------------------
    kinds = ["nomix", "moe", "dense"]
    blocks = [make_block(g, spec, k) for k in kinds]
    streams_in = g.normal(t, s * d, scale=1.5)
    final_conn = g.connection(spec, reader_only=True)
    final_norm = g.norm(d)
    fx.add("s.streams_in", streams_in)
    fx.add("s.final.read_logit", final_conn["read_logit"])
    fx.add("s.final.norm", final_norm)
    for i, blk in enumerate(blocks):
        add_block_weights(fx, f"s.b{i}", blk)
    out_streams, all_taps = run_stack(ref, blocks, streams_in, spec)
    final_readout = ref.wide.WideResidualReadout(s)
    final_readout.read_logit.data = final_conn["read_logit"]
    final_norm_mod = RefRMSNorm(ref, final_norm, spec["norm_eps"])
    hidden = final_readout.read_normed(out_streams, final_norm_mod)
    fx.add("s.hidden", hidden)
    for i, taps in enumerate(all_taps):
        for name, v in taps.items():
            if name in ("ids",):
                fx.add_ints(f"s.b{i}.ids", v)
            elif v.dtype.is_floating_point:
                fx.add(f"s.b{i}.{name}", v)

    # ---- non-vacuity runs (not compared against the Rust; the Rust asserts the fixture separates them) -------------------
    moe_taps = all_taps[1]
    _, wrong_taps = run_stack(ref, blocks, streams_in, spec, wrong_shortcut=True)
    wrong = wrong_taps[1]
    fx.add_ints("s.b1.wrong_row.ids", wrong["ids"])
    fx.add("s.b1.wrong_row.routed_up", wrong["routed_up"])
    ref.clamp_mode = "plain"
    _, plain_taps = run_stack(ref, blocks, streams_in, spec)
    ref.clamp_mode = "clamped"
    fx.add("s.b1.noclamp.routed_up", plain_taps[1]["routed_up"])
    fx.add("s.b1.noclamp.shared", plain_taps[1]["shared"])
    fx.add("s.b2.noclamp.dense", plain_taps[2]["dense"])

    def maxdiff(a, b):
        return float((a - b).abs().max())

    pre = moe_taps["expert_pre"]
    fx.facts.update({
        "b1.routed_up.max_abs": float(moe_taps["routed_up"].abs().max()),
        "b1.wrong_row.routed_up.max_diff": maxdiff(wrong["routed_up"], moe_taps["routed_up"]),
        "b1.wrong_row.ids_differ_tokens": int(sum(wrong["ids"][i].tolist() != moe_taps["ids"][i].tolist() for i in range(t))),
        "b1.noclamp.routed_up.max_diff": maxdiff(plain_taps[1]["routed_up"], moe_taps["routed_up"]),
        "b1.noclamp.shared.max_diff": maxdiff(plain_taps[1]["shared"], moe_taps["shared"]),
        "b2.noclamp.dense.max_diff": maxdiff(plain_taps[2]["dense"], all_taps[2]["dense"]),
        "b1.expert_pre.frac_over_8": float((pre.abs() > 8).float().mean()),
        "b1.shared.max_abs": float(moe_taps["shared"].abs().max()),
        "b2.dense.max_abs": float(all_taps[2]["dense"].abs().max()),
        "hidden.max_abs": float(hidden.abs().max()),
        "out_streams.max_abs": float(out_streams.abs().max()),
    })
    # the key margin of the stack's router: the Rust must pick the same experts, so no pick may be a float rounding away
    keys = torch.sigmoid(moe_taps["router_logits"]) + blocks[1]["biases"]
    fx.facts["b1.key_margin"] = min(key_margin(keys[i].numpy(), spec["n_used"]) for i in range(t))
    assert fx.facts["b1.key_margin"] > 2e-3, fx.facts["b1.key_margin"]
    assert fx.facts["b1.wrong_row.ids_differ_tokens"] == t, "the post-mixer shortcut must change the picks on every token"
    for key in ("b1.wrong_row.routed_up.max_diff", "b1.noclamp.routed_up.max_diff", "b1.noclamp.shared.max_diff",
                "b2.noclamp.dense.max_diff"):
        assert fx.facts[key] > 0.05 * fx.facts["b1.routed_up.max_abs"], (key, fx.facts[key])
    assert fx.facts["b1.expert_pre.frac_over_8"] > 0.2

    header = {"version": 1, "generator": "tools/ref/mistral5/moe_ref.py", "seed": args.seed, "ref_commit": "16916ca",
              "torch": torch.__version__, "numpy": np.__version__, "spec": spec, "kinds": kinds}
    nbytes, ntext = fx.write(args.out, header)
    print(f"wrote {args.out}/mistral5_moe.bin ({nbytes} B) and .json ({ntext} B): {len(fx.index)} arrays, {len(fx.ints)} int arrays")
    for key, val in sorted(fx.facts.items()):
        print(f"  fact {key} = {val:.6g}")
    assert nbytes + ntext < 200_000, "the fixture is over 200 KB"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ref", default="~/.cache/bloomery/specs/chonk/ref", help="the Mistral vLLM fork checkout (read-only)")
    p.add_argument("--out", required=True, help="output directory for mistral5_moe.{bin,json}")
    p.add_argument("--seed", type=int, default=5)
    torch.set_grad_enabled(False)
    build(p.parse_args())


if __name__ == "__main__":
    main()
