#!/usr/bin/env python3
"""Oracle taps for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview), family `mistral5`.

A plain-torch transcription of Mistral's vLLM fork (commit 16916ca, `vllm/models/mistral/mistral_large5/nvidia`),
read line by line (the `REF:` tags below name the file and lines of the fork each step follows). It runs on one
CUDA card and the CPU's page cache, takes a consolidated folder (the real 63 GB checkpoint, or a cut written by
cut.py) and dumps, per prompt: the three residual streams after each of the 72 sublayer writes at the last
position, every MoE layer's router picks and weights at every position, the final logits, and the same for greedy
decode steps taken one token at a time.

Numerics contract ("path" in every manifest):
  * residual streams in the dtype the reference picks: `bool(getattr(config, "residual_in_fp32", False))`
    (REF model.py:700), false for this checkpoint (params.json has no such key and the config adapter never sets
    one), so the streams are **bf16** (REF model.py:222, wide_residual.py:49): every write rounds the new stream to
    bf16 (RNE, `.to(x.dtype)`, REF wide_residual.py:183) and every read rounds the factor to bf16 first (REF
    wide_residual.py:196). `--streams fp32` is the explicit variant; `--streams auto` (default) follows params.json.
    The fused kernel does the write arithmetic in fp32 (fma) and does not round the write or retention factors
    (the torch fallback `connection.write` does, REF wide_residual.py:476-486; the CUDA path is the kernel).
    The wide read mixes in fp32, rounds the mix to bf16, RMS-norms in fp32 with one final rounding (REF
    wide_residual.py:58-237); a standalone RMSNorm rounds twice (REF ir/ops/layernorm.py).
  * FP8 linears (DSA q/k/v/o, indexer wq_b, shared experts, dense FFN): weight = e4m3(w / pow2 scale) * scale
    (REF model.py:152-181), activation = dynamic MXFP8 (e4m3, ue8m0 scale per 32, ceil-pow2 of amax/448;
    REF wide_residual.py:88-101, mxfp8_utils.py:_mxfp8_e4m3_quantize_torch). Both operands are exactly
    representable in bf16, so the fp8 GEMM is emulated as an fp32-accumulating GEMM of the dequantized operands
    (CUDA cores, TF32 off) and rounded to bf16, which is what the fp8 GEMM's fp32 accumulator does up to
    summation order. `--acts off` skips the activation quantization (the Triton fallback's behaviour).
  * routed experts: MXFP4 weights x MXFP8 activations (REF mxfp4_routed_experts.py:1, flashinfer_cutedsl_mxfp4_moe.py
    `quant_mode="w4a8"`): latent input quantized to MXFP8, w1 GEMM in fp32, clamped relu^2 in fp32, the
    intermediate quantized to MXFP8, w2 GEMM in fp32, router weights applied and the 10 slots summed in fp32,
    one rounding to bf16. `--mid bf16` instead rounds the w1 output and the clamp to bf16 (the torch/Triton
    fallback's rounding point, REF moe.py:195-199) and does not quantize the intermediate.
  * GDP: exact fp32 recurrence of FLA's fused_recurrent_gated_delta_rule (REF third_party/.../fused_recurrent.py:
    125-150) over the expanded Householder steps (REF gdp.py:122-147); the chunked prompt kernel and the cuDNN/Cake
    kernels of the reference differ from it at bf16 noise only.
  * DSA attention: K and V rows through the fp8_ds_mla cache rule (pow2 scale per 128 values, REF
    sparse_mqa_fp8_cache.py:22-66), q in bf16, scores and softmax in fp32 (base 2), p rounded to bf16 for the PV
    product, divided by the fp32 sum (REF sparse_mqa_triton.py:61-122, 218-301). While a sequence is at most `dsa.topk`
    (2048) long the top-k list is every earlier row, so the output does not depend on the indexer and this transcription
    is used. Past 2048 positions (`--indexer auto`, the default) the layer runs through `idx_oracle.py`: the reference's
    own indexer kernels, top-k kernel and listed-row attention kernels execute on the card (what runs and what is a port
    is the docstring of that file and `idx.executes` in the manifest). `--indexer on` runs that path for every length
    (a kernel self-check on short prompts: the lists are every row); `--indexer off` keeps the old named error past 2048.
    The indexer's scores come from DeepGEMM's own sm120 kernel when it is built (`--idx-scorer auto|dg`, see README), else from an fp64
    port of its semantics (`port`); with DeepGEMM built the port runs beside it and every layer and pass records the difference.
  * logits: `torch.mm(bf16 hidden, bf16 head^T, out_dtype=float32)` exactly as REF logits_processor.py:155-178.

usage:
  dump_taps.py prompts OUT.json [--tekken PATH]        write the three prompt id lists
  dump_taps.py dump --model DIR --prompts P.json --out DIR [--which p8,p64,p300] [--steps 4]
                    [--streams auto|bf16|fp32] [--acts on|off] [--mid fp32|bf16] [--weights stored|mxfp8|e2m3] [--mutate NAME] [--all-pos-p8] [--feed-from DIR]
                    [--indexer auto|on|off] [--no-big] [--idx-ref DIR] [--idx-work DIR] [--idx-deepgemm DIR] [--idx-scorer auto|dg|port]
  dump_taps.py stats --taps DIR --out FILE.json         router statistics from a dump's p300 pass
  dump_taps.py selfcheck --fork DIR --model DIR --taps DIR --prompts P.json --out FILE   the fork's own Triton kernels vs this code
  dump_taps.py compare A_DIR B_DIR [--which p8,..] [--sublayers N] [--passes K]   bit equality and first divergence
Mutations (FAIL-first checks, never used for a published dump): nibble, shortcut_post, gdp_steps1, no_retention, fit_scale (one
block of a `--weights mxfp8|e2m3` matrix under a scale one power too high), and for the indexer
(they change the taps only past 2048 positions): idx_heads (head weights dropped), idx_kscale (key scale read one exponent high), topk2047.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.use_deterministic_algorithms(True, warn_only=True)

BF16 = torch.bfloat16
F32 = torch.float32
E4M3 = torch.float8_e4m3fn
LOG2E = 1.4426950408889634
DEV = "cuda"

# ---------------------------------------------------------------------------------------------------------
# consolidated safetensors, memory-mapped (no per-tensor copy until a tensor is used)
# ---------------------------------------------------------------------------------------------------------
_DT = {"BF16": BF16, "F32": F32, "U8": torch.uint8, "F16": torch.float16, "I32": torch.int32, "I64": torch.int64}


class Folder:
    def __init__(self, folder):
        self.dir = Path(folder)
        index = self.dir / "consolidated.safetensors.index.json"
        if index.exists():
            self.map = json.loads(index.read_text())["weight_map"]
            shards = sorted(set(self.map.values()))
        else:
            shards = ["consolidated.safetensors"]
            self.map = None
        self.mm, self.hdr = {}, {}
        for s in shards:
            path = self.dir / s
            with open(path, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                h = json.loads(f.read(n))
            h.pop("__metadata__", None)
            self.hdr[s] = (8 + n, h)
            self.mm[s] = np.memmap(path, dtype=np.uint8, mode="r")
        if self.map is None:
            self.map = {k: shards[0] for k in self.hdr[shards[0]][1]}
        self.params = json.loads((self.dir / "params.json").read_text())

    def has(self, name):
        return name in self.map

    def get(self, name):
        """CPU tensor viewing the mapped bytes (read-only; copy before writing)."""
        if name not in self.map:
            raise KeyError(f"tensor {name!r} is not in {self.dir}")
        shard = self.map[name]
        base, h = self.hdr[shard]
        e = h[name]
        a, b = e["data_offsets"]
        buf = torch.from_numpy(self.mm[shard][base + a : base + b])
        dt = _DT[e["dtype"]]
        t = buf.view(dt) if dt != torch.uint8 else buf
        return t.reshape(e["shape"])


# ---------------------------------------------------------------------------------------------------------
# numerics building blocks
# ---------------------------------------------------------------------------------------------------------
import contextlib
from collections import defaultdict

TIMES = defaultdict(float)


@contextlib.contextmanager
def timed(name):
    """Section timer for `--timing` (synchronizes the card at the boundaries, so it slows the run)."""
    if not Opts.timing:
        yield
        return
    torch.cuda.synchronize()
    t = time.time()
    yield
    torch.cuda.synchronize()
    TIMES[name] += time.time() - t


class Opts:
    streams = "auto"  # residual stream dtype: auto = params.json `residual_in_fp32` (absent -> False -> bf16), or force bf16 / fp32
    timing = False
    acts = "on"  # MXFP8 activation quantization of the FP8 linears and routed experts
    mid = "fp32"  # routed experts' intermediate: fp32 (fused epilogue) or bf16 (fallback rounding point)
    mutate = None
    # The dense matrices: `stored` = the GDP's as stored (bf16), the FP8-trained ones on their e4m3 grid; `mxfp8` = the GDP's after an
    # MXFP8 round trip at load; `e2m3` = both, and the head, as the six-bit words fitted to the stored values.
    weights = "stored"
    indexer = "auto"  # DSA indexer + listed-row attention through idx_oracle.py: auto = past dsa.topk positions, on = always, off = never
    big = True  # write the ws-only `<prompt>.idxbig.safetensors` (indexer inputs, ragged scores, attention rows of every row past topk)
    idx_ref = "/root/chonk/oracle/idx/ref"
    idx_work = "/root/chonk/oracle/idx/work"
    idx_deepgemm = "/root/chonk/oracle/idx/deepgemm"
    idx_scorer = "auto"


def fma(a, b, c):
    """IEEE fp32 fused multiply-add (tl.fma): exact in fp64, one rounding to fp32."""
    return (a.double() * b.double() + c.double()).float()


def mx8_quant(x):
    """Dynamic MXFP8 along the last dim, blocks of 32: (e4m3 payload [..., K/32, 32], ue8m0 exponent int32 [..., K/32]).
    REF wide_residual.py:85-101 (fused) and mxfp8_utils.py:_mxfp8_e4m3_quantize_torch (linear's own)."""
    k = x.shape[-1]
    assert k % 32 == 0, f"MXFP8 needs a multiple of 32 columns, got {k}"
    y = x.float().reshape(*x.shape[:-1], k // 32, 32)
    amax = y.abs().amax(-1)
    bits = (amax * (1.0 / 448.0)).view(torch.int32)
    exp = (bits >> 23) & 0xFF
    man = bits & 0x7FFFFF
    up = (man != 0) & ((exp != 0) | (man > 0x400000))
    e8 = torch.clamp(exp + up.to(torch.int32), max=254)
    inv = torch.where(e8 == 0, torch.zeros_like(amax), ((254 - e8) << 23).view(F32))
    return (y * inv[..., None]).clamp(-448.0, 448.0).to(E4M3), e8


def mx8_qdq(x):
    """The bf16 tensor an fp8 GEMM sees after MXFP8 round trip (exact in bf16); identity with `--acts off`."""
    if Opts.acts == "off":
        return x.to(BF16) if x.dtype != BF16 else x
    q, e8 = mx8_quant(x)
    return (q.float() * (e8 << 23).view(F32)[..., None]).reshape(x.shape).to(BF16)


FIT_SHA = {}  # per matrix `dense_qdq` rounded: the sha256 of its bf16 words, row-major, little-endian (manifest `fit_sha256`)


def e2m3_qdq(w):
    """The matrix [N, K] as E2M3 values under a power of two a 32 along K, exact in bf16. E2M3 (OCP MX v1.0): sign, 2 exponent bits of
    bias 1, 3 mantissa bits, no infinity or NaN: eighths below 2, quarters below 4, halves to 7.5. The scale is the one of three that
    loses the least squared error over the block: the least 2^e with amax <= 7.5 * 2^e, and the two halves below it, whose values past
    7.5 saturate; the largest where two lose the same, none below 2^-126."""
    out = torch.empty_like(w)
    for a in range(0, w.shape[0], 4096):
        y = w[a : a + 4096].double().reshape(-1, w.shape[1] // 32, 32)
        m, ex = torch.frexp(y.abs().amax(-1))
        top = torch.where(m <= 0.9375, ex - 3, ex - 2)
        best_err, best = None, None
        for i in range(3):
            s = torch.ldexp(torch.ones_like(m), torch.clamp(top - i, min=-126))[..., None]
            q = y.abs() / s
            step = torch.where(q < 2, 0.125, torch.where(q < 4, 0.25, 0.5))
            r = (torch.round(q / step) * step).clamp(max=7.5) * s  # torch.round: ties to even
            err = ((y.abs() - r) ** 2).sum(-1)
            if best is None:
                best_err, best = err, r
            else:
                better = err < best_err
                best_err, best = torch.where(better, err, best_err), torch.where(better[..., None], r, best)
        out[a : a + 4096] = torch.copysign(best, y).reshape(-1, w.shape[1]).to(w.dtype)
    return out


def fit_sha(name, r):
    FIT_SHA[name] = hashlib.sha256(r.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()


def dense_qdq(w, name):
    """The dense bf16 matrix `name` [N, K] after an MXFP8 round trip (blocks of 32 along K, `mx8_quant`'s rule, exact in bf16): the
    values an engine that holds the GDP's projections as MXFP8 computes with. `--weights stored` leaves it alone.
    `--mutate fit_scale` reads one block of block 0's wq under a scale one power too high, its payload unchanged."""
    if Opts.weights == "stored":
        return w
    if Opts.weights == "e2m3":
        r = e2m3_qdq(w)
        if Opts.mutate == "fit_scale" and name == "layers.0.attention.wq.weight":
            r[0, :32] *= 2
        fit_sha(name, r)
        return r
    q, e8 = mx8_quant(w)
    if Opts.mutate == "fit_scale" and name == "layers.0.attention.wq.weight":
        e8[0, 0] += 1
    r = (q.float() * (e8 << 23).view(F32)[..., None]).reshape(w.shape).to(BF16)
    fit_sha(name, r)
    return r


def kv_qdq(x):
    """fp8_ds_mla row rule for K or V ([T, 256]): pow2 scale per 128 values, e4m3 payload. REF sparse_mqa_fp8_cache.py:46-66."""
    t = x.shape[0]
    y = x.float().reshape(t, 2, 128)
    amax = y.abs().amax(-1)  # scale floor is 0.0 for this checkpoint (params dsa has no fp8_kv_cache_scale_floor)
    bits = (amax / 448.0).view(torch.int32)
    sc = ((bits + 0x7FFFFF) & 0x7F800000).view(F32)
    qs = torch.where(sc == 0, torch.zeros_like(sc), 1.0 / sc)
    q = (y * qs[..., None]).clamp(-448.0, 448.0).to(E4M3)
    return (q.float() * sc[..., None]).reshape(t, 256).to(BF16)


def lin(x, w):
    """x [T,K] (bf16 or fp32 holding bf16 values), w [N,K] bf16 -> bf16, fp32 accumulation, TF32 off."""
    return F.linear(x.float(), w.float()).to(BF16)


def fp8_lin(x, w):
    return lin(mx8_qdq(x), w)


def rms_two_round(x, w, eps):
    """Standalone vLLM RMSNorm (ir.ops.rms_norm native): fp32 norm, round to bf16, times the bf16 weight, round."""
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    xn = xf * torch.rsqrt(var + eps)
    return (xn.to(w.dtype) * w).to(x.dtype)


def clamped_relu2_bf16(x, scale):
    """REF mlp.py:_clamped_relu2_kernel: fp32 relu(scale*tanh(x/scale))^2, one rounding to the input dtype."""
    xf = x.float()
    c = scale * torch.tanh(xf * (1.0 / scale))
    r = torch.relu(c)
    return (r * r).to(x.dtype)


def clamped_relu2_fallback(x, scale):
    """REF moe.py:195-199, the torch/Triton experts fallback: clamp rounded to bf16, then relu and square in bf16."""
    c = (scale * torch.tanh(x.float() / scale)).to(x.dtype)
    return torch.relu(c).square()


def wide_read(streams, read_logit, norm_w, eps):
    """REF wide_residual.py:176-219 + _rms_norm_store: streams [T,S,D] (bf16 or fp32) -> normed bf16 [T,D].
    The read factor is rounded to the stream dtype first (line 196 `factor.to(x.dtype)`), the mix accumulates in fp32."""
    f = torch.sigmoid(read_logit.float()).to(streams.dtype).float()
    mix = torch.zeros(streams.shape[0], streams.shape[2], dtype=F32, device=streams.device)
    for s in range(streams.shape[1]):
        mix = fma(f[s], streams[:, s].float(), mix)
    x = mix.to(BF16).float()
    d = x.shape[-1]
    var = (x * x).sum(-1, keepdim=True) / d
    return (x * torch.rsqrt(var + eps) * norm_w.float()).to(BF16)


def wide_write(streams, update, write_logit, retention_logit, max_forget):
    """REF wide_residual.py:164-191: update [T,D] fp32 -> new streams [T,S,D] in the stream dtype. fp32 arithmetic,
    one rounding to the stream dtype at the store (line 183 `.to(x.dtype)`); the write and retention factors stay fp32."""
    write = torch.sigmoid(write_logit.float()) * 2.0
    keep = fma(torch.sigmoid(-retention_logit.float()), torch.tensor(-max_forget, device=streams.device, dtype=F32), torch.ones((), device=streams.device))
    if Opts.mutate == "no_retention":
        keep = torch.ones_like(keep)
    new = fma(update[:, None, :], write[None, :, None], streams.float() * keep[None, :, None])
    return new.to(streams.dtype)


def route_logits(logits, bias, k, routed_scale):
    """REF moe.py:51-102: keys = sigmoid(logit) + bias (score space), top-k with ties to the lower index, weights are the
    unbiased sigmoid scores of the picks renormalized to sum 1 and scaled. Returns (ids, weights, key margin k-th vs k+1-th)."""
    scores = torch.sigmoid(logits)
    keys = scores + bias
    order = torch.sort(keys, dim=-1, descending=True, stable=True).indices
    ids = order[:, :k]
    w = torch.gather(scores, 1, ids)
    w = w / w.sum(-1, keepdim=True) * float(np.float32(routed_scale))
    sk = torch.gather(keys, 1, order[:, : k + 1])
    return ids, w, (sk[:, k - 1] - sk[:, k])


_FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def mxfp4_deq(codes, scales):
    """OCP MXFP4: codes u8 [..., N, K/2] (even element in the low nibble), scales u8 [..., N, K/32] -> fp32 [..., N, K].
    REF mxfp4_utils.py:256-268 (cited in the design report), E8M0 scale 2^(e-127), block 32."""
    lut = torch.tensor(_FP4 + [-v for v in _FP4], dtype=F32, device=codes.device)
    lo = codes & 0xF
    hi = codes >> 4
    if Opts.mutate == "nibble":
        lo, hi = hi, lo
    n = torch.stack([lo, hi], -1).reshape(*codes.shape[:-1], codes.shape[-1] * 2).long()
    v = lut[n]
    e = scales.to(torch.int32)
    sc = torch.where(e == 0, torch.full_like(e, 0, dtype=F32) + 2.0**-127, (e << 23).view(F32))  # E8M0: 2^(e-127), e == 0 is 2^-127
    return (v.reshape(*v.shape[:-1], -1, 32) * sc[..., None]).reshape(v.shape)


def fp8_grid(w, s):
    """BF16 weight + pow2 f32 qscale [N,K/32] -> (bf16 weight on the e4m3 grid, #elements off the grid before rounding).
    REF model.py:152-181 quantize_weight_to_mxfp8, and the power-of-two assertion at model.py:140."""
    w, s = w.to(DEV), s.to(DEV)
    n_out, k = w.shape
    nb = s.shape[1]
    assert s.shape[0] == n_out and k % nb == 0 and k // nb == 32, (tuple(w.shape), tuple(s.shape))
    bits = s.view(torch.int32)
    assert bool(((bits & 0x807FFFFF) == 0).all()), "MXFP8 weight scales must be positive powers of 2"
    wf = w.float().reshape(n_out, nb, 32)
    q = (wf / s[:, :, None]).clamp(-448.0, 448.0).to(E4M3)
    deq = q.float() * s[:, :, None]
    off = int((deq != wf).sum())
    return deq.reshape(n_out, k).to(BF16), off


# ---------------------------------------------------------------------------------------------------------
# model: pattern walk, weights, one block
# ---------------------------------------------------------------------------------------------------------
class Blk:
    pass


def walk_pattern(pat):
    """REF layer_pattern.py:19-52 as described by the design report: a mixer starts a block, an FFN char belongs to the
    mixer before it. Returns blocks with the sublayer indices of the mixer and the ffn."""
    blocks = []
    for i, c in enumerate(pat):
        if c in "M*":
            blocks.append(dict(mk=c, mi=i, fk=None, fi=None))
        elif c in "E-":
            assert blocks and blocks[-1]["fk"] is None, f"FFN char at {i} has no mixer before it"
            blocks[-1].update(fk=c, fi=i)
        else:
            raise ValueError(f"unknown pattern char {c!r} at {i}")
    return blocks


class Oracle:
    def __init__(self, folder, log=print):
        self.f = Folder(folder)
        p = self.f.params
        self.p = p
        self.log = log
        self.pat = p["hybrid_layer_pattern"]
        assert len(self.pat) == p["n_layers"], "pattern length != n_layers"
        self.D = p["dim"]
        self.eps = p["norm_eps"]
        self.clamp = float(p["squared_relu_tanh_clamp_scale"])
        self.S = p["residual"]["wide_residual"]["num_residuals"]
        assert not p["residual"]["wide_residual"]["wide_embedding"]
        self.max_forget = float(p["residual"]["wide_residual"]["retention"]["max_forget"])
        # REF model.py:700 `bool(getattr(config, "residual_in_fp32", False))`; mistral.py's adapter never sets it, so only a
        # top-level params.json key can (the reference's own tests: flash True, nano False).
        rf = bool(p.get("residual_in_fp32", False))
        self.streams_source = "params.json residual_in_fp32" if "residual_in_fp32" in p else "params.json has no residual_in_fp32 -> reference default False"
        if Opts.streams != "auto":
            rf, self.streams_source = Opts.streams == "fp32", f"--streams {Opts.streams} (params.json says {p.get('residual_in_fp32', 'nothing')})"
        self.sdt = F32 if rf else BF16
        g = p["gdp"]
        self.g = g
        assert g["n_qk_heads"] == g["n_v_heads"], "grouped GDP heads are not part of this checkpoint"
        assert g["output_gate"] == "mamba2" and g["decay"]["lower_bound"] is None and g["decay"]["activation"] == "softplus"
        self.topk = p["dsa"]["topk"]
        assert p["nope"] == "nope" and p["dsa"]["rope_head_dim"] == 0, "this oracle is NoPE only"
        m = p["moe"]
        assert m["renorm_strategy"] == "NORMALIZED_SIGMOID" and m["router_bias_space"] == "score"
        self.moe = m
        self.blocks = []
        self.fp8_off = {}
        self.idx_fp8_off = {}  # kept apart from fp8_off so the manifests of dumps that never touch the indexer keep their numbers
        self.idxref = None
        self.idx_dg = []  # per layer and pass: DeepGEMM's scores against the port's (idx_oracle.IdxRef._dg_cross)
        t0 = time.time()
        for b in walk_pattern(self.pat):
            self.blocks.append(self._load_block(b))
        self.ro_logit = self.f.get("wide_residual_readout.read_logit").to(DEV)
        self.norm_w = self.f.get("norm.weight").to(DEV)
        self.emb = self.f.get("tok_embeddings.weight")
        assert self.emb.dtype == BF16, f"the stream dtype rule assumes a bf16 model dtype, embedding is {self.emb.dtype}"
        self.head = self._fit("output.weight") if Opts.weights == "e2m3" else self._w("output.weight")
        self.vocab = self.head.shape[0]
        torch.cuda.synchronize()
        tot = sum(v[1] for v in self.fp8_off.values())
        n = sum(v[0] for v in self.fp8_off.values())
        log(f"[load] dense trunk on card in {time.time()-t0:.1f} s; fp8 weights: {n} elements, {tot} off the e4m3 grid before rounding")

    # -- loading --------------------------------------------------------------------------------------
    def _w(self, name):
        return self.f.get(name).to(DEV)

    def _fit(self, name):
        return dense_qdq(self._w(name), name)

    def _fp8(self, name, off_grid=None):
        if Opts.weights == "e2m3":
            return self._fit(name + ".weight")
        w, off = fp8_grid(self.f.get(name + ".weight"), self.f.get(name + ".qscale_weight"))
        (self.fp8_off if off_grid is None else off_grid)[name] = (w.numel(), off)
        return w

    def _conn(self, b, pre, kind):
        c = f"layers.{pre}.{kind}_connection."
        return (self._w(c + "reader.read_logit"), self._w(c + "writer.write_logit"), self._w(c + "writer.discount.retention_logit"))

    def _load_block(self, d):
        b = Blk()
        b.__dict__.update(d)
        mi = d["mi"]
        a = f"layers.{mi}.attention."
        b.attn_norm = self._w(f"layers.{mi}.attention_norm.weight")
        b.a_read, b.a_write, b.a_ret = self._conn(b, mi, "attention")
        if d["mk"] == "M":
            g = self.g
            b.wqkv_gate = torch.cat([self._fit(a + n + ".weight") for n in ("wq", "wk", "wv", "wo_gate")])
            b.w_db = torch.cat([self._fit(a + n + ".weight") for n in ("w_decay", "w_beta")])
            b.conv_w = torch.cat([self._w(a + n + "_conv1d.weight") for n in ("q", "k", "v")])
            b.A_log = self._w(a + "decay.A_log").float()
            b.dt_bias = self._w(a + "decay.dt_bias").float()
            b.o_norm = self._w(a + "o_norm.weight")
            b.wo = self._fit(a + "wo.weight")
            assert b.wqkv_gate.shape == (g["n_qk_heads"] * g["qk_head_dim"] * (1 + g["num_householder"]) + g["n_v_heads"] * g["v_head_dim"] * (g["num_householder"] + 1), self.D)
        else:
            b.wqkv = torch.cat([self._fp8(a + n) for n in ("wq", "wk", "wv")])
            b.wo = self._fp8(a + "wo")
            ia = a + "indexer."  # REF indexer.py:570-640; wk and weights_proj are the one merged BF16 projection [128 + 4]
            b.iq_ln_w, b.iq_ln_b = self._w(ia + "q_input_norm.weight"), self._w(ia + "q_input_norm.bias")
            b.iq_wb = self._fp8(ia + "wq_b", self.idx_fp8_off)
            b.ikw = torch.cat([self._w(ia + "wk.weight"), self._w(ia + "weights_proj.weight")])
            b.ik_ln_w, b.ik_ln_b = self._w(ia + "k_norm.weight"), self._w(ia + "k_norm.bias")
        fk, fi = d["fk"], d["fi"]
        if fk is not None:
            own = fi if fk == "-" else mi  # REF model.py:276-303 and the checkpoint's own tensor names
            b.ffn_norm = self._w(f"layers.{own}.ffn_norm.weight")
            b.f_read, b.f_write, b.f_ret = self._conn(b, own, "ffn")
            if fk == "-":
                b.w1 = self._fp8(f"layers.{fi}.ffn.ffn.w1")
                b.w2 = self._fp8(f"layers.{fi}.ffn.ffn.w2")
            else:
                r = f"layers.{mi}."
                b.sc_norm = self._w(r + "shortcut_moe_pre_norm.weight")
                b.sc_read = self._w(r + "shortcut_moe_reader.read_logit")
                b.gate = self._w(r + "gate.weight")
                b.rbias = self._w(r + "router_biases").float()
                b.down = self._w(r + "routed_expert_down_proj.weight")
                b.rnorm = self._w(r + "routed_expert_norm.weight")
                b.up = self._w(r + "routed_expert_up_proj.weight")
                b.sh1 = self._fp8(r + "shared_experts.w1")
                b.sh2 = self._fp8(r + "shared_experts.w2")
                b.ex_prefix = r + "experts."
        return b

    def new_state(self):
        g = self.g
        ch = g["n_qk_heads"] * g["qk_head_dim"] * (1 + g["num_householder"]) + g["n_v_heads"] * g["v_head_dim"] * g["num_householder"]
        st = []
        for b in self.blocks:
            if b.mk == "M":
                st.append(dict(conv=torch.zeros(g["conv_kernel_size"] - 1, ch, dtype=BF16, device=DEV),
                               S=torch.zeros(g["n_v_heads"], g["v_head_dim"], g["qk_head_dim"], dtype=F32, device=DEV)))
            else:
                st.append(dict(K=torch.zeros(0, 256, dtype=BF16, device=DEV), V=torch.zeros(0, 256, dtype=BF16, device=DEV), I=None))
        return st

    # -- mixers ---------------------------------------------------------------------------------------
    def gdp(self, b, xn, st):
        g = self.g
        T = xn.shape[0]
        H, DK, DV, NH = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"]
        qd, kd, vd = H * DK, H * NH * DK, H * NH * DV
        qkvg = lin(xn, b.wqkv_gate)  # REF gdp.py:732 wqkv_gate [q, k, v, gate]
        mixed, gate = qkvg[:, : qd + kd + vd], qkvg[:, qd + kd + vd :]
        db = lin(xn, b.w_db)  # REF gdp.py:742 w_decay_beta [decay (H), beta (H*NH)]
        decay, beta_l = db[:, :H], db[:, H:].reshape(T, H, NH)
        # causal depthwise conv, kernel 4, SiLU, weight[:, j] meets x[t-3+j]; state = last 3 raw inputs
        K = g["conv_kernel_size"]
        xc = torch.cat([st["conv"], mixed])
        acc = torch.zeros(T, xc.shape[1], dtype=F32, device=DEV)
        for j in range(K):
            acc = acc + xc[j : j + T].float() * b.conv_w[:, j].float()
        conv = F.silu(acc).to(BF16)
        st["conv"] = xc[-(K - 1) :].clone()
        q = conv[:, :qd].reshape(T, H, DK).float()
        k = conv[:, qd : qd + kd].reshape(T, H, NH, DK).float()
        v = conv[:, qd + kd :].reshape(T, H, NH, DV).float()
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (DK**-0.5)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        gl = -b.A_log.exp() * F.softplus(decay.float() + b.dt_bias)  # REF gdp.py:672-681
        beta = beta_l.float().sigmoid()
        steps = 1 if Opts.mutate == "gdp_steps1" else NH
        S = st["S"]
        outs = []
        with timed("gdp_recurrence"):  # sequential fp32 recurrence: T x (1 + 3 steps) small launches, the launch-bound term of a pass
            for t in range(T):
                S = S * gl[t].exp()[:, None, None]
                for j in range(steps):
                    kj, vj = k[t, :, j], v[t, :, j]
                    u = (vj - (S * kj[:, None, :]).sum(-1)) * beta[t, :, j][:, None]
                    S = S + u[:, :, None] * kj[:, None, :]
                outs.append((S * q[t][:, None, :]).sum(-1))
            o = torch.stack(outs).to(BF16)  # [T,H,DV]
        if getattr(self, "hook", None):
            self.hook(dict(conv=conv, g=gl, beta=beta, o=o, S0=st["S"], S=S))
        st["S"] = S
        x = o.float() * F.silu(gate.float().reshape(T, H, DV))  # RMSNormGated: norm_before_gate False
        var = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps) * b.o_norm.float().reshape(H, DV)
        return lin(x.reshape(T, H * DV).to(BF16), b.wo)

    def _idx(self):
        """The reference-kernel side of the DSA layer (idx_oracle.py), built on first use."""
        if self.idxref is None:
            import idx_oracle

            mut = Opts.mutate if Opts.mutate in ("idx_heads", "idx_kscale", "topk2047") else None
            # REF transformers_utils/configs/mistral.py:604-615: `indexer_norm_eps` = dsa.norm_eps, both amax floors `or 0.0`.
            self.idxref = idx_oracle.IdxRef(Opts.idx_ref, Opts.idx_work, extract, mutate=mut, q_floor=0.0, k_floor=0.0, eps=float(self.p["dsa"]["norm_eps"]),
                                           deepgemm=Opts.idx_deepgemm, scorer=Opts.idx_scorer)
            assert self.p["dsa"]["n_heads"] == idx_oracle.HEADS and self.p["dsa"]["head_dim"] == idx_oracle.HDIM and self.p["dsa"]["fp8_indexer"], "idx_oracle models 4 indexer heads x 128 with the FP8 indexer"
        return self.idxref

    def dsa(self, b, xn, st, pos0, taps=None):
        T = xn.shape[0]
        qkv = fp8_lin(xn, b.wqkv)
        q = qkv[:, :4096].reshape(T, 16, 256)
        use_idx = Opts.indexer == "on" or (Opts.indexer == "auto" and pos0 + T > self.topk)
        if Opts.indexer == "off" and pos0 + T > self.topk:
            raise NotImplementedError(f"sequence length {pos0 + T} exceeds dsa.topk {self.topk} and --indexer off")
        if use_idx:
            with timed("dsa_indexer_and_listed_rows"):
                return self._dsa_idx(b, xn, qkv, st, pos0, taps)
        st["K"] = torch.cat([st["K"], kv_qdq(qkv[:, 4096:4352])])
        st["V"] = torch.cat([st["V"], kv_qdq(qkv[:, 4352:])])
        L = st["K"].shape[0]
        s = torch.einsum("thd,ld->thl", q.float(), st["K"].float()) * float(np.float32((256**-0.5) * LOG2E))
        pos = torch.arange(pos0, pos0 + T, device=DEV)[:, None, None]
        s = s.masked_fill(torch.arange(L, device=DEV)[None, None, :] > pos, float("-inf"))
        m = s.amax(-1, keepdim=True)
        p = torch.exp2(s - m)
        den = p.sum(-1, keepdim=True)
        acc = torch.einsum("thl,ld->thd", p.to(BF16).float(), st["V"].float())
        o = (acc / den).to(BF16).reshape(T, 4096)
        return fp8_lin(o, b.wo)

    def _dsa_idx(self, b, xn, qkv, st, pos0, taps):
        """One DSA layer through the reference's indexer and listed-row kernels (idx_oracle.IdxRef.step). The sequence has to be
        built through this path from position 0 (the index-key cache cannot be rebuilt from the transcription's K/V state)."""
        import idx_oracle

        ir = self._idx()
        T = xn.shape[0]
        if st["I"] is None:
            assert pos0 == 0 and st["K"].shape[0] == 0, f"layer {b.mi}: the indexer cache starts at position 0, this pass starts at {pos0} with {st['K'].shape[0]} rows already through the transcription (use --indexer on)"
            st["I"] = ir.new_cache()
        assert st["I"]["L"] == pos0, f"layer {b.mi}: indexer cache holds {st['I']['L']} rows, this pass starts at {pos0}"
        # REF indexer.py:657-668: LayerNorm of the (bf16, unquantized) mixer input feeds wq_b; wk and weights_proj read it as it is.
        q_in = F.layer_norm(xn.to(BF16), (self.D,), b.iq_ln_w, b.iq_ln_b, ir.eps)
        qi = fp8_lin(q_in, b.iq_wb).reshape(T, idx_oracle.HEADS, idx_oracle.HDIM).contiguous()
        kw = lin(xn, b.ikw)
        k_idx = kw[:, : idx_oracle.HDIM].contiguous()
        w_idx = kw[:, idx_oracle.HDIM :].contiguous()
        o, info = ir.step(st["I"], qi, k_idx, w_idx, b.ik_ln_w, b.ik_ln_b, qkv[:, :4096].reshape(T, 16, 256).contiguous(),
                          qkv[:, 4096:4352].contiguous(), qkv[:, 4352:].contiguous(), pos0, self.topk)
        st["I"]["L"] = pos0 + T
        if info["dg"] is not None:
            self.idx_dg.append(dict(layer=b.mi, **info["dg"]))
        if taps is not None:
            taps["idx"][b.mi] = idx_oracle.collect(info, xn.to(BF16), o, self.topk, pos0, T, big=Opts.big)
        return fp8_lin(o.reshape(T, 4096), b.wo)

    # -- ffn ------------------------------------------------------------------------------------------
    def dense(self, xn, w1, w2):
        h = fp8_lin(xn, w1)
        return fp8_lin(clamped_relu2_bf16(h, self.clamp), w2)

    def experts(self, b, xin, ids, wts):
        """Routed experts on the latent input [T,768] bf16. Returns fp32 [T,768] (summed over the slots)."""
        T, k = ids.shape
        fused = Opts.mid == "fp32"
        xq = mx8_qdq(xin) if fused else xin
        contrib = torch.zeros(T, k, xin.shape[1], dtype=F32, device=DEV)
        need = torch.unique(ids).tolist()
        for i in range(0, len(need), 32):
            chunk = need[i : i + 32]
            def stk(suffix):
                return torch.stack([self.f.get(f"{b.ex_prefix}{e}.{suffix}") for e in chunk]).to(DEV)
            with timed("experts_host_stack_and_h2d"):
                parts = [stk("w1.weight"), stk("w1.weight_scale"), stk("w2.weight"), stk("w2.weight_scale")]
            with timed("experts_dequant"):
                w1 = mxfp4_deq(parts[0], parts[1])  # [c,4096,768] fp32
                w2 = mxfp4_deq(parts[2], parts[3])  # [c,768,4096] fp32
            for ci, e in enumerate(chunk):
                tok, slot = (ids == e).nonzero(as_tuple=True)
                h = xq[tok].float() @ w1[ci].t()
                if fused:
                    c = self.clamp * torch.tanh(h * (1.0 / self.clamp))
                    r = torch.relu(c)
                    a = mx8_qdq(r * r).float()
                else:
                    a = clamped_relu2_fallback(h.to(BF16), self.clamp).float()
                y = a @ w2[ci].t()
                contrib[tok, slot] = wts[tok, slot, None] * y
        return contrib.sum(1)

    def route(self, b, shortcut):
        logits = F.linear(shortcut.float(), b.gate.float())  # GateLinear force_fp32_compute
        return route_logits(logits, b.rbias, self.moe["num_experts_per_tok"], self.moe["routed_scale"])

    def moe_ffn(self, b, ffn_in, shortcut, taps, tag):
        ids, w, margin = self.route(b, shortcut)
        taps["router_ids"][tag] = ids.to(torch.int32).cpu()
        taps["router_w"][tag] = w.cpu()
        taps["router_margin"][tag] = margin.cpu()
        routed_in = lin(shortcut, b.down)
        routed = self.experts(b, routed_in, ids, w).to(BF16)
        routed = lin(rms_two_round(routed, b.rnorm, self.eps), b.up)
        shared = self.dense(ffn_in, b.sh1, b.sh2)
        return routed.float() + shared.float()  # the write kernel adds the two in fp32 (REF wide_residual.py:165-173)

    # -- one pass -------------------------------------------------------------------------------------
    @torch.no_grad()
    def run(self, ids, pos0, st, all_pos=False):
        T = len(ids)
        x = self.emb[torch.as_tensor(ids)].to(DEV).to(self.sdt).unsqueeze(1).repeat(1, self.S, 1)  # REF model.py:796-798
        taps = dict(resid={}, update={}, router_ids={}, router_w={}, router_margin={}, resid_all={}, idx={})
        mf = self.max_forget

        def tap(si, x, upd):
            taps["resid"][si] = x[-1].float().cpu()
            taps["update"][si] = upd[-1].float().cpu()
            if all_pos:
                taps["resid_all"][si] = x.float().cpu()

        for bi, b in enumerate(self.blocks):
            mix_in = wide_read(x, b.a_read, b.attn_norm, self.eps)
            shortcut = wide_read(x, b.sc_read, b.sc_norm, self.eps) if b.fk == "E" else None
            mo = self.gdp(b, mix_in, st[bi]) if b.mk == "M" else self.dsa(b, mix_in, st[bi], pos0, taps)
            x = wide_write(x, mo.float(), b.a_write, b.a_ret, mf)
            tap(b.mi, x, mo)
            if b.fk is None:
                continue
            ffn_in = wide_read(x, b.f_read, b.ffn_norm, self.eps)
            if b.fk == "-":
                upd = self.dense(ffn_in, b.w1, b.w2).float()
            else:
                if Opts.mutate == "shortcut_post":
                    shortcut = ffn_in
                upd = self.moe_ffn(b, ffn_in, shortcut, taps, b.fi)
            x = wide_write(x, upd, b.f_write, b.f_ret, mf)
            tap(b.fi, x, upd)
        h = wide_read(x[-1:], self.ro_logit, self.norm_w, self.eps)  # readout + final norm, last row only
        logits = torch.mm(h, self.head.t(), out_dtype=F32)[0]
        taps["final_hidden"] = h[0].float().cpu()
        taps["logits"] = logits.cpu()
        return taps


# ---------------------------------------------------------------------------------------------------------
# dump
# ---------------------------------------------------------------------------------------------------------
def pack(taps, n_sub, prefix, out):
    out[f"{prefix}.resid"] = torch.stack([taps["resid"][i] for i in range(n_sub)])  # [n_sub, S, D] f32, last position
    out[f"{prefix}.update"] = torch.stack([taps["update"][i] for i in range(n_sub)])  # [n_sub, D] f32 (bf16 values)
    out[f"{prefix}.final_hidden"] = taps["final_hidden"]
    out[f"{prefix}.logits"] = taps["logits"]
    top = torch.topk(taps["logits"], 20)
    out[f"{prefix}.top20_ids"] = top.indices.to(torch.int32)
    out[f"{prefix}.top20_val"] = top.values
    for k in ("router_ids", "router_w", "router_margin"):
        for tag, v in taps[k].items():
            out[f"{prefix}.{k}.{tag}"] = v.contiguous()
    for si, v in taps["resid_all"].items():
        out[f"{prefix}.resid_all.{si}"] = v.contiguous()


def pack_idx(idx, prefix, out, big_out):
    """The indexer taps of one pass: small ones into the pass's file, the ws-only arrays into the side file."""
    for si, d in idx.items():
        for k, v in d.items():
            if k != "big":
                out[f"{prefix}.idx.{si}.{k}"] = v.contiguous()
        for k, v in (d.get("big") or {}).items():
            big_out[f"{prefix}.idx.{si}.{k}"] = v.contiguous()


def argmax_first(logits):
    return int((logits == logits.max()).nonzero()[0])


def dg_summary(log):
    """Per layer: the worst of DeepGEMM's scores against the fp64 port's over this prompt's passes, and the list overlap the reference
    top-k kernel gets from the two (rows with more than topk keys)."""
    out = {}
    for r in log:
        o = out.setdefault(str(r["layer"]), dict(passes=0, scores_rel_l2_max=0.0, scores_max_abs_over_max_max=0.0, list_overlap_min=1.0, rows_with_other_list=0, rows_over_kk=0))
        o["passes"] += 1
        o["scores_rel_l2_max"] = max(o["scores_rel_l2_max"], r["scores_rel_l2"])
        o["scores_max_abs_over_max_max"] = max(o["scores_max_abs_over_max_max"], r["scores_max_abs_over_max"])
        o["rows_over_kk"] += r["rows_over_kk"]
        if r["rows_over_kk"]:
            o["list_overlap_min"] = min(o["list_overlap_min"], r["list_overlap_min"])
            o["rows_with_other_list"] += r["rows_with_other_list"]
    return out


def cmd_dump(a):
    from safetensors.torch import save_file

    Opts.acts, Opts.mid, Opts.mutate, Opts.timing, Opts.streams = a.acts, a.mid, a.mutate, a.timing, a.streams
    Opts.weights = a.weights
    Opts.indexer, Opts.big, Opts.idx_ref, Opts.idx_work = a.indexer, not a.no_big, a.idx_ref, a.idx_work
    Opts.idx_deepgemm, Opts.idx_scorer = a.idx_deepgemm, a.idx_scorer
    prompts = json.loads(Path(a.prompts).read_text())
    o = Oracle(a.model)
    n_sub = o.p["n_layers"]
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    for name in a.which.split(","):
        pr = prompts[name]
        ids = pr["ids"]
        assert max(ids) < o.vocab, f"prompt {name} holds id {max(ids)} but the model's vocab is {o.vocab}"
        t0 = time.time()
        dg0 = len(o.idx_dg)
        st = o.new_state()
        out, big_out, gen, own = {}, {}, [], []
        forced = None
        if a.feed_from:  # teacher forcing: feed another dump's greedy tokens (mapped into this folder's vocab)
            from safetensors.torch import load_file

            fed = load_file(str(Path(a.feed_from) / f"{name}.safetensors"))["gen_ids"].tolist()
            cj = Path(a.model) / "cut.json"
            vm = json.loads(cj.read_text()).get("vocab_map") if cj.exists() else None
            inv = {orig: i for i, orig in enumerate(vm)} if vm else None
            forced = [inv[g] if inv else g for g in fed]
        taps = o.run(ids, 0, st, all_pos=a.all_pos_p8 and name == "p8")
        o.log(f"[{name}] prompt pass T={len(ids)} {time.time()-t0:.1f} s" + (f" sections {dict((k, round(v, 2)) for k, v in TIMES.items())}" if Opts.timing else ""))
        pack(taps, n_sub, "pass0", out)
        pack_idx(taps["idx"], "pass0", out, big_out)
        own.append(argmax_first(taps["logits"]))
        gen.append(forced[0] if forced else own[-1])
        for s in range(1, a.steps + 1):
            t1 = time.time()
            taps = o.run([gen[-1]], len(ids) + s - 1, st)
            pack(taps, n_sub, f"pass{s}", out)
            pack_idx(taps["idx"], f"pass{s}", out, big_out)
            own.append(argmax_first(taps["logits"]))
            gen.append(forced[s] if forced else own[-1])
            o.log(f"[{name}] decode step {s}: fed {gen[-2]} -> argmax {own[-1]} {time.time()-t1:.1f} s")
        out["gen_ids"] = torch.tensor(gen, dtype=torch.int32)  # tokens fed to passes 1..steps are gen_ids[0..steps-1]
        out["argmax_ids"] = torch.tensor(own, dtype=torch.int32)  # this model's own argmax after each pass
        out["prompt_ids"] = torch.tensor(ids, dtype=torch.int32)
        for k, v in FIT_SHA.items():
            out[f"fit.sha256.{k}"] = torch.frombuffer(bytearray.fromhex(v), dtype=torch.int32)  # the digest's 32 bytes, in order
        save_file({k: v.contiguous() for k, v in out.items()}, str(outdir / f"{name}.safetensors"))
        if big_out:
            save_file(big_out, str(outdir / f"{name}.idxbig.safetensors"))
        man = dict(
            prompt=name, n_prompt=len(ids), gen_ids=gen, argmax_ids=own, teacher_forced=bool(forced), steps=a.steps, n_sublayers=n_sub, pattern=o.pat,
            moe_tags=[b.fi for b in o.blocks if b.fk == "E"], vocab=o.vocab,
            path=dict(streams=str(o.sdt).split(".")[1], streams_source=o.streams_source, acts=Opts.acts, mid=Opts.mid, weights=Opts.weights, mutate=Opts.mutate, kv_cache="fp8_ds_mla row rule (pow2 scale / 128), dequantized to bf16",
                      gdp="exact fp32 recurrence",
                      dsa_indexer=f"--indexer {Opts.indexer}: {'reference kernels (idx_oracle.py) at every length' if Opts.indexer == 'on' else 'reference kernels past dsa.topk positions, the transcription below (lists are every row)' if Opts.indexer == 'auto' else 'not modelled (named error past dsa.topk)'}", matmul="fp32 accumulate, TF32 off",
                      head="torch.mm(bf16, bf16, out_dtype=float32)"),
            fit_sha256=dict(FIT_SHA),
            fp8_off_grid={k: v for k, v in o.fp8_off.items() if v[1]},
            fp8_elements=sum(v[0] for v in o.fp8_off.values()), fp8_off_total=sum(v[1] for v in o.fp8_off.values()),
            torch=torch.__version__, device=torch.cuda.get_device_name(0),
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            idx=(dict(used=True, indexer=Opts.indexer, mutate=Opts.mutate, big=bool(big_out), idx_oracle_sha256=hashlib.sha256((Path(__file__).parent / "idx_oracle.py").read_bytes()).hexdigest(),
                      ref_files_sha256=o.idxref.sha, executes=o.idxref.executes(), nondeterminism=o.idxref.NONDETERMINISM,
                      scorer=("deepgemm" if o.idxref.dg is not None else "port"), deepgemm=o.idxref.dg_info, deepgemm_note=o.idxref.dg_note, dg_vs_port=dg_summary(o.idx_dg[dg0:]), idx_fp8_off_grid=o.idx_fp8_off, topk=o.topk, amax_floors=0.0, norm_eps=o.idxref.eps,
                      dsa_sublayers=[b.mi for b in o.blocks if b.mk != "M"])
                 if o.idxref is not None else dict(used=False, indexer=Opts.indexer)),
        )
        (outdir / f"{name}.json").write_text(json.dumps(man, indent=1))
        o.log(f"[{name}] wrote {outdir}/{name}.safetensors gen={gen}")


def cmd_prompts(a):
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    tk = Tekkenizer.from_file(a.tekken)
    seg = {
        "prose": (
            "Four score and seven years ago our fathers brought forth on this continent, a new nation, conceived in Liberty, and dedicated to the proposition that all men are created equal. "
            "Now we are engaged in a great civil war, testing whether that nation, or any nation so conceived and so dedicated, can long endure. We are met on a great battle-field of that war. "
            "We have come to dedicate a portion of that field, as a final resting place for those who here gave their lives that that nation might live. It is altogether fitting and proper that we should do this."
        ),
        "code": (
            "def merge_sorted(left, right):\n    result = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            result.append(left[i])\n            i += 1\n"
            "        else:\n            result.append(right[j])\n            j += 1\n    result.extend(left[i:])\n    result.extend(right[j:])\n    return result\n\n"
            "def merge_sort(items):\n    if len(items) <= 1:\n        return items\n    mid = len(items) // 2\n    return merge_sorted(merge_sort(items[:mid]), merge_sort(items[mid:]))\n\n"
            "if __name__ == \"__main__\":\n    print(merge_sort([5, 2, 9, 1, 5, 6]))\n"
        ),
        "fr": (
            "Paris est la capitale de la France. Située au bord de la Seine, la ville est traversée par de nombreux ponts et compte plus de deux millions d'habitants. "
            "Chaque matin, les boulangeries ouvrent leurs portes et l'odeur du pain chaud se répand dans les rues étroites du quartier. Les cafés se remplissent peu à peu, "
            "et les passants pressés se mêlent aux touristes qui photographient les monuments. Le soir, les lumières de la tour Eiffel illuminent le ciel et la ville semble flotter au-dessus du fleuve."
        ),
    }
    enc = {k: tk.encode(v, bos=False, eos=False) for k, v in seg.items()}
    bos = tk.bos_id
    p8 = [bos] + enc["prose"][:7]
    p64 = [bos] + enc["prose"][:63]
    p300 = [bos] + enc["prose"][:99] + enc["code"][:100] + enc["fr"][:100]
    for n, ids in (("p8", p8), ("p64", p64), ("p300", p300)):
        assert len(ids) == dict(p8=8, p64=64, p300=300)[n], (n, len(ids))
    out = {
        n: dict(ids=ids, text=tk.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP), max_id=max(ids))
        for n, ids in (("p8", p8), ("p64", p64), ("p300", p300))
    }
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print({n: (len(v["ids"]), v["max_id"]) for n, v in out.items()}, "tekken", a.tekken)


def cmd_stats(a):
    from safetensors.torch import load_file

    d = load_file(str(Path(a.taps) / "p300.safetensors"))
    man = json.loads((Path(a.taps) / "p300.json").read_text())
    rows, n_exp = [], None
    for tag in man["moe_tags"]:
        ids = d[f"pass0.router_ids.{tag}"].long()
        n_exp = n_exp or int(ids.max()) + 1
    ne = 512
    for tag in man["moe_tags"]:
        ids = d[f"pass0.router_ids.{tag}"].long().reshape(-1)
        cnt = torch.bincount(ids, minlength=ne)
        top = math.ceil(0.4 * ne)
        share = float(cnt.sort(descending=True).values[:top].sum()) / float(cnt.sum())
        rows.append(dict(layer=tag, distinct=int((cnt > 0).sum()), top40_share=share, picks=int(cnt.sum()), max_count=int(cnt.max())))
    Path(a.out).write_text(json.dumps(dict(experts=ne, top40_count=math.ceil(0.4 * ne), rows=rows), indent=1))
    ds = [r["distinct"] for r in rows]
    sh = [r["top40_share"] for r in rows]
    print(f"layers={len(rows)} distinct min/median/max = {min(ds)}/{sorted(ds)[len(ds)//2]}/{max(ds)}  top40 share min/median/max = {min(sh):.3f}/{sorted(sh)[len(sh)//2]:.3f}/{max(sh):.3f}")


def cmd_compare(a):
    """Compare two dumps: per prompt and pass, bit equality of the taps, the first sublayer whose residual differs, logits."""
    from safetensors.torch import load_file

    for name in a.which.split(","):
        A = load_file(str(Path(a.a) / f"{name}.safetensors"))
        B = load_file(str(Path(a.b) / f"{name}.safetensors"))
        passes = sorted({int(k.split(".")[0][4:]) for k in A if k.startswith("pass")})[: a.passes + 1]
        for k in passes:
            ra, rb = A[f"pass{k}.resid"], B[f"pass{k}.resid"]
            n = min(ra.shape[0], rb.shape[0], a.sublayers or 10**9)
            ra, rb = ra[:n], rb[:n]
            diff = (ra - rb).abs().amax((1, 2))
            ref = ra.abs().amax((1, 2)).clamp_min(1e-30)
            first = next((i for i in range(n) if float(diff[i] / ref[i]) > a.tol), None)
            tags = sorted(int(t.rsplit(".", 1)[1]) for t in A if t.startswith(f"pass{k}.router_ids.") and int(t.rsplit(".", 1)[1]) < n)
            r_eq = sum(bool((A[f"pass{k}.router_ids.{t}"] == B[f"pass{k}.router_ids.{t}"]).all()) for t in tags)
            changed = total = 0
            for t in tags:  # rows whose set of 10 picks differs (order ignored)
                ia, ib = A[f"pass{k}.router_ids.{t}"].sort(-1).values, B[f"pass{k}.router_ids.{t}"].sort(-1).values
                changed += int((ia != ib).any(-1).sum())
                total += ia.shape[0]
            row = dict(prompt=name, pass_=k, resid_bit_equal=bool((ra == rb).all()), resid_max_rel=float((diff / ref).max()), first_div=first, router_layers_equal=f"{r_eq}/{len(tags)}", pick_rows_changed=f"{changed}/{total}")
            if not a.sublayers:
                la, lb = A[f"pass{k}.logits"], B[f"pass{k}.logits"]
                row.update(logits_bit_equal=bool((la == lb).all()), logits_max_abs=float((la - lb).abs().max()),
                           top1_same=bool(la.argmax() == lb.argmax()), cosine=float(F.cosine_similarity(la, lb, dim=0)),
                           top20_overlap=len(set(A[f"pass{k}.top20_ids"].tolist()) & set(B[f"pass{k}.top20_ids"].tolist())))
            print(json.dumps(row))


# ---------------------------------------------------------------------------------------------------------
# self-check: the fork's own Triton kernels, run on this card, against the transcription above
# ---------------------------------------------------------------------------------------------------------
_HEADER = "import torch\nimport triton\nimport triton.language as tl\nimport triton.language.extra.libdevice as tldevice\nexp = tl.exp\nlog = tl.log\n"


def extract(src_file, names, workdir, tag):
    """Copy the named top-level kernels/functions of a fork file (decorators included) into a module and import it,
    so Triton can read their source. Nothing else of the fork is imported."""
    import ast
    import importlib.util

    src = Path(src_file).read_text()
    lines = src.splitlines()
    parts, found = [], set()
    for node in ast.parse(src).body:
        nm = getattr(node, "name", None) or next((t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)), None)
        if nm in names:
            start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
            parts.append("\n".join(lines[start - 1 : node.end_lineno]))
            found.add(nm)
    assert found == set(names), f"missing in {src_file}: {set(names) - found}"
    path = Path(workdir) / f"fk_{tag}.py"
    path.write_text(_HEADER + "\n\n" + "\n\n\n".join(parts) + "\n")
    spec = importlib.util.spec_from_file_location(f"fk_{tag}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"fk_{tag}"] = mod
    spec.loader.exec_module(mod)
    return mod


def cmd_selfcheck(a):
    import triton
    from safetensors.torch import load_file

    fork = Path(a.fork)
    nv = fork / "models/mistral/mistral_large5/nvidia"
    wd = Path(a.work)
    wd.mkdir(parents=True, exist_ok=True)
    res = []

    def report(name, **kw):
        res.append(dict(check=name, **kw))
        print(json.dumps(res[-1]))

    o = Oracle(a.model, log=lambda *x: None)
    b0 = o.blocks[0]
    dev = DEV
    rl32, wl32, tl32 = b0.a_read.float().contiguous(), b0.a_write.float().contiguous(), b0.a_ret.float().contiguous()  # the fork keeps these as fp32 parameters
    # A. wide write + read + RMSNorm (+ MXFP8 quantization), the fork's fused Triton kernel
    fk = extract(nv / "wide_residual.py", ["_rms_norm_store", "_fused_wide_read_rms_norm_kernel"], wd, "wide")
    tp = load_file(str(Path(a.taps) / "p8.safetensors"))
    streams = tp["pass0.resid_all.0"].to(dev)  # [8,3,3072] fp32, real
    T, S_, D = streams.shape
    g = torch.Generator(device=dev).manual_seed(7)
    upd = (torch.randn(T, D, device=dev, generator=g) * 0.7).to(BF16)
    for sdt, quantize in ((BF16, False), (BF16, True), (F32, False), (F32, True)):
        st_in = streams.to(sdt)
        flat = st_in.reshape(T, S_ * D).contiguous()
        new = torch.empty_like(flat)
        out = torch.empty(T, D, dtype=BF16, device=dev)
        q = torch.empty(T, D, dtype=E4M3, device=dev) if quantize else flat
        nsc = ((T + 127) // 128) * 128 * (D // 32)
        sc = torch.empty(nsc if quantize else 0, dtype=torch.uint8, device=dev) if quantize else flat
        bs = triton.next_power_of_2(D)
        fk._fused_wide_read_rms_norm_kernel[((nsc // (D // 32)) if quantize else T,)](
            flat, rl32, b0.attn_norm, out, q, sc, rl32, b0.attn_norm, out, q, sc, upd, upd, wl32, tl32, new,
            T, flat.stride(0), out.stride(0), out.stride(0), upd.stride(0), 0, o.eps, o.eps, o.max_forget,
            NUM_STREAMS=S_, HIDDEN_SIZE=D, BLOCK_SIZE=bs, STORE_NORMED=True, QUANTIZE=quantize, READ2=False, STORE_NORMED2=False,
            QUANTIZE2=False, WRITE=True, EXTRA_UPDATE=False, launch_pdl=False, num_warps=min(max(bs // 256, 4), 16), enable_fp_fusion=False)
        mine = wide_write(st_in, upd.float(), b0.a_write, b0.a_ret, o.max_forget)
        mine_n = wide_read(mine, b0.a_read, b0.attn_norm, o.eps)
        row = dict(streams_bit_equal_fraction=float((mine.reshape(T, -1) == new).float().mean()),
                   streams_max_abs=float((mine.reshape(T, -1).float() - new.float()).abs().max()), streams_abs_rms=float(new.float().pow(2).mean().sqrt()),
                   normed_bit_equal_fraction=float((mine_n == out).float().mean()), normed_max_abs=float((mine_n.float() - out.float()).abs().max()))
        if quantize:
            qm, _ = mx8_quant(mine_n)
            row["fp8_payload_bit_equal"] = bool((qm.reshape(T, D).view(torch.uint8) == q.view(torch.uint8)).all())
        report(f"wide_read_write streams={str(sdt).split('.')[1]} quantize={quantize}", **row)
    # B. the fork's clamped relu^2 kernel
    fk = extract(nv / "mlp.py", ["_clamped_relu2_kernel"], wd, "mlp")
    x = (torch.randn(64, 4096, device=dev, generator=g) * 9).to(BF16)
    out = torch.empty_like(x)
    fk._clamped_relu2_kernel[(triton.cdiv(x.numel(), 1024),)](x, out, x.numel(), 16.0, 1.0 / 16.0, BLOCK_SIZE=1024, launch_pdl=False, num_warps=4)
    mine = clamped_relu2_bf16(x, 16.0)
    report("clamped_relu2", bit_equal=bool((mine == out).all()), max_abs=float((mine.float() - out.float()).abs().max()))
    # C. the fork's router kernel
    fk = extract(nv / "moe.py", ["_INT64_MIN", "_sigmoid_bias_topk_kernel"], wd, "moe")
    lg = torch.randn(300, 512, device=dev, generator=g) * 2.0
    bias = torch.randn(512, device=dev, generator=g) * 0.05
    tw = torch.empty(300, 10, device=dev)
    ti = torch.empty(300, 10, dtype=torch.int32, device=dev)
    for bitonic, nw in ((True, 4), (False, 1)):
        fk._sigmoid_bias_topk_kernel[(300,)](lg, bias, tw, ti, lg, lg.stride(0), 3.16, NUM_EXPERTS=512, TOPK=10, BIAS_ON_LOGITS=False,
                                             BLOCK_E=512, BLOCK_K=16, BITONIC=bitonic, HAS_PADDING=False, num_warps=nw)
        ids, w, _ = route_logits(lg, bias, 10, 3.16)
        report(f"router bitonic={bitonic}", ids_equal=bool((ids.to(torch.int32) == ti).all()), weights_bit_equal=bool((w == tw).all()), weights_max_abs=float((w - tw).abs().max()))
    # D. the fork's fp8_ds_mla K/V row writer
    fk = extract(nv / "sparse_mqa_fp8_cache.py", ["_write_fp8_rows_kernel"], wd, "kv")
    kk = (torch.randn(16, 256, device=dev, generator=g) * 3).to(BF16)
    vv = (torch.randn(16, 256, device=dev, generator=g) * 0.4).to(BF16)
    cache = torch.zeros(1, 16, 528, dtype=torch.uint8, device=dev)
    slots = torch.arange(16, device=dev, dtype=torch.int64)
    fk._write_fp8_rows_kernel[(16,)](kk, vv, kk.stride(0), vv.stride(0), cache, cache.stride(0), slots, 16, 0.0, HEAD_SIZE=256, GROUP=128, ROW_BYTES=528, num_warps=1)
    rows = cache[0]
    scl = rows[:, 512:].contiguous().view(F32)  # [16,4]: K0 K1 V0 V1
    deq = lambda off, k: (rows[:, off : off + 256].contiguous().view(E4M3).float().reshape(16, 2, 128) * scl[:, k : k + 2, None]).reshape(16, 256).to(BF16)
    report("kv_row_write", k_bit_equal=bool((deq(0, 0) == kv_qdq(kk)).all()), v_bit_equal=bool((deq(256, 2) == kv_qdq(vv)).all()))
    # E. the fork's vendored FLA fused recurrent gated delta rule on a real GDP layer (layer 0 of the folder, first prompt tokens)
    exp_fn = extract(nv / "gdp.py", ["_expand_householder_updates"], wd, "gdp")
    fk = extract(fork / "third_party/flash_linear_attention/ops/fused_recurrent.py", ["fused_recurrent_gated_delta_rule_fwd_kernel", "fused_recurrent_gated_delta_rule_fwd"], wd, "fla")
    pr = json.loads(Path(a.prompts).read_text())[a.prompt]
    cap = {}
    o.hook = lambda d: cap.setdefault("L0", d)
    o.run(pr["ids"], 0, o.new_state())
    d = cap["L0"]
    gcfg = o.g
    H, DK, DV, NH = gcfg["n_qk_heads"], gcfg["qk_head_dim"], gcfg["v_head_dim"], gcfg["num_householder"]
    T = len(pr["ids"])
    conv = d["conv"]
    qd, kd = H * DK, H * NH * DK
    q = conv[:, :qd].reshape(T, H, DK)
    k = conv[:, qd : qd + kd].reshape(T, H, NH, DK)
    v = conv[:, qd + kd :].reshape(T, H, NH, DV)
    eq, ek, ev, eg, eb = exp_fn._expand_householder_updates(q, k, v, d["g"], d["beta"])
    h0 = torch.zeros(1, H, DV, DK, dtype=F32, device=dev)
    cu = torch.tensor([0, T * NH], dtype=torch.int32, device=dev)
    ref_o, ref_ht = fk.fused_recurrent_gated_delta_rule_fwd(eq, ek, ev, eg, eb, DK**-0.5, h0, inplace_final_state=False, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)
    ref_last = ref_o[0].unflatten(0, (T, NH))[:, -1]  # [T,H,DV] bf16
    mine = d["o"]
    report("fla_fused_recurrent_vs_fp32_recurrence", tokens=T, bit_equal_fraction=float((mine == ref_last).float().mean()),
           max_abs=float((mine.float() - ref_last.float()).abs().max()), max_rel_to_rms=float((mine.float() - ref_last.float()).abs().max() / mine.float().pow(2).mean().sqrt()),
           final_state_max_abs=float((d["S"] - ref_ht[-1]).abs().max()), final_state_rms=float(d["S"].pow(2).mean().sqrt()))
    Path(a.out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("out")
    p.add_argument("--tekken", default="/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json")
    d = sub.add_parser("dump")
    d.add_argument("--model", required=True)
    d.add_argument("--prompts", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--which", default="p8,p64,p300")
    d.add_argument("--steps", type=int, default=4)
    d.add_argument("--streams", choices=["auto", "bf16", "fp32"], default="auto", help="residual stream dtype; auto follows params.json residual_in_fp32 (absent = False = bf16, as the reference)")
    d.add_argument("--acts", choices=["on", "off"], default="on")
    d.add_argument("--mid", choices=["fp32", "bf16"], default="fp32")
    d.add_argument("--weights", choices=["stored", "mxfp8", "e2m3"], default="stored", help="the values bloomery's card holds: mxfp8, the GDP's dense matrices after an MXFP8 round trip; e2m3, every dense matrix a step reads but the BF16 ones in six-bit words")
    d.add_argument("--mutate", choices=["nibble", "shortcut_post", "gdp_steps1", "no_retention", "idx_heads", "idx_kscale", "topk2047", "fit_scale"], default=None)
    d.add_argument("--indexer", choices=["auto", "on", "off"], default="auto", help="auto: reference indexer kernels past dsa.topk positions; on: at every length; off: named error past dsa.topk")
    d.add_argument("--no-big", action="store_true", help="skip the ws-only <prompt>.idxbig.safetensors (indexer inputs, ragged scores, attention of every row)")
    d.add_argument("--idx-ref", default=Opts.idx_ref, help="dir holding the files of the fork that idx_oracle.py names (vllm/..., csrc/...)")
    d.add_argument("--idx-work", default=Opts.idx_work, help="build dir of idx_oracle.py (extracted kernels, the nvcc output)")
    d.add_argument("--idx-deepgemm", default=Opts.idx_deepgemm, help="DeepGEMM checkout with the extension built in place (idx_oracle.py; the README builds it)")
    d.add_argument("--idx-scorer", choices=["auto", "dg", "port"], default=Opts.idx_scorer, help="auto: DeepGEMM's kernel when built, else the fp64 port; dg: DeepGEMM or a named error; port: the fp64 port only")
    d.add_argument("--all-pos-p8", action="store_true")
    d.add_argument("--timing", action="store_true", help="print per-section wall seconds of each prompt pass (adds card syncs)")
    d.add_argument("--feed-from", help="dump dir whose gen_ids are fed at the decode steps (cut folders map them through cut.json)")
    s = sub.add_parser("stats")
    s.add_argument("--taps", required=True)
    s.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--which", default="p8,p64,p300")
    c.add_argument("--sublayers", type=int, default=0)
    c.add_argument("--passes", type=int, default=4)
    c.add_argument("--tol", type=float, default=1e-6)
    k = sub.add_parser("selfcheck")
    k.add_argument("--fork", required=True, help="dir holding models/mistral/mistral_large5/nvidia and third_party/flash_linear_attention of the fork")
    k.add_argument("--model", required=True)
    k.add_argument("--taps", required=True, help="a dump dir with p8.safetensors written with --all-pos-p8")
    k.add_argument("--prompts", required=True)
    k.add_argument("--prompt", default="p64")
    k.add_argument("--work", default="/tmp/mistral5-selfcheck")
    k.add_argument("--out", required=True)
    a = ap.parse_args()
    {"prompts": cmd_prompts, "dump": cmd_dump, "stats": cmd_stats, "compare": cmd_compare, "selfcheck": cmd_selfcheck}[a.cmd](a)


if __name__ == "__main__":
    main()
