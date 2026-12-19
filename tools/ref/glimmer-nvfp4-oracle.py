"""The Muse Glimmer 1.5 NVFP4 oracle: the text forward of meta-models/Muse-Glimmer-1.5-30B-NVFP4, f32 on the CPU, with the
weights dequantized from the folder as published (ModelOpt MIXED_PRECISION). No transformers modelling file exists for the
architecture (config.json says transformers 5.15.0.dev0), so the graph is written here from the sources named in the
comments: [cfg] config.json text_config, [hfq] config.json quantization_config, [qat] qat_quantization_spec.json,
[lcpp] llama.cpp src/models/muse-glimmer.cpp and conversion/muse_glimmer.py at e922afc6e (PR 35153), [vllm] vLLM PR 75696
at 9a768a06 (vllm/model_executor/models/muse_glimmer.py, layers/quantization/utils/nvfp4_emulation_utils.py,
layers/quantization/modelopt.py). A fact only one source states is marked so.

Graph (per token, f32; hidden 6656, 52 layers, 32 q heads, 2 kv heads, head 128, ffn 19968):
  embedding         NVFP4 row of embed_tokens, then a WEIGHTLESS RMS norm, eps rms_norm_eps ([lcpp] build_inp_embd +
                    build_norm(inpL, nullptr); [vllm] MuseGlimmerModel.embed_norm has_weight=False; no sqrt(hidden) scale)
  layer             a = rms(h, 1 + input_layernorm, rms_norm_eps)                           [lcpp] attn_norm, [vllm] GemmaRMSNorm
                    q, k, v, g = a @ q_proj, k_proj, v_proj, gate_proj                       separate matrices ([hfq] names)
                    q = rms_head(q) * qk_scale_factor ; k = rms_head(k)   per head, WEIGHTLESS, eps rms_norm_eps, BEFORE rope
                                      ([lcpp] conversion: q_norm = full(3.87), k_norm = ones, the checkpoint holds neither;
                                       [vllm] qk_norm has_weight=False, then `* scale_query_by`)
                    rope on q and k only where layer_rope_theta[i] != 0 (the 39 sliding layers), theta = that value, rotary
                                      dim = head_dim, rotate_half pairing (i, i + 64) on the rows AS STORED in the folder
                                      ([cfg] layer_rope_theta, rope_parameters; [lcpp] conversion un-permutes rows only
                                       because ggml pairs neighbours; [vllm] is_neox_style=True). The 13 full-attention layers
                                      are NoPE ([qat] global_nope_layer_indices)
                    o = softmax(q k^T / sqrt(head_dim)) v, causal, over the last `sliding_window` positions (i - j <
                                      window) on sliding layers, over all on full layers; kv head = q head // 16
                                      ([lcpp] kq_scale = 1/sqrtf(n_embd_head), LLAMA_SWA_TYPE_STANDARD; [vllm] scaling =
                                       head_dim ** -0.5, per_layer_sliding_window)
                    o = o * sigmoid(g)     g from the NORMED layer input, per element, before o_proj, no per-head norm
                                      ([lcpp] wqkv_gate @ attn_inp; [vllm] "Gate reads the layer input hidden states")
                    h = h + rms(o @ o_proj, 1 + post_attention_layernorm, post_norm_eps)        plain add, no alpha/beta
                    f = rms(h, 1 + pre_feedforward_layernorm, rms_norm_eps)
                    h = h + rms((silu(f @ gate_proj) * (f @ up_proj)) @ down_proj, 1 + post_feedforward_layernorm, post_norm_eps)
                                      ([lcpp] ffn_post_norm, LLM_FFN_SILU + LLM_FFN_PAR; [cfg] hidden_activation silu)
                    the four layer norms are stored as deltas and read as (1 + w); the final norm is NOT shifted
                    ([lcpp] conversion norm_shift: 1.0 for names ending layernorm.weight, 0.0 otherwise)
  head              x = rms(h, model.language_model.norm, rms_norm_eps); logits = x @ lm_head; logits = logits *
                    output_multiplier; logits = cap * tanh(logits / cap), cap = final_logit_softcapping
                                      ([lcpp] ggml_scale(logit_scale), scale(1/cap), tanh, scale(cap); [vllm] compute_logits)
The tied-embedding flag is false ([cfg]); the rotary rows of the folder are rotate_half (NEOX), Meta's GGUF holds NORM rows.

Weights ([hfq] quantized_layers, [qat] weights): every text projection, embed_tokens and lm_head are NVFP4 group 16 with one
tensor scale (weight_scale_2): value = e2m1(nibble) x e4m3(weight_scale, one per 16 along K) x weight_scale_2; byte i of a row
holds values 2i (low nibble) and 2i + 1 (high). Norm weights are BF16.

Activation arms (one hidden stream per sequence and arm; the layer's weights are dequantized once for all of them):
  w4a16    f32 activations at every linear. Exact for the attention, embed and head (W4A16_NVFP4 in [hfq]) and the reference
           for the MLP, whose recipe is below
  w4a4     the MLP's quant_algo is NVFP4 (W4A4, [hfq]): the inputs of gate_proj, up_proj (one quantization of the same input,
           global scale from max(input_scale of the two), as vLLM does for the fused gate_up: modelopt.py KNvfp4Dynamic) and
           down_proj (its own input_scale) go through NVFP4 quantize-dequantize with the file's static input_scale as the
           global scale: G = 1 / input_scale, block scale = e4m3(clamp(G * amax16 / 6, +-448)), value = e2m1_rtne(x /
           (scale / G)) * (scale / G) ([vllm] ref_nvfp4_quant, cast_to_fp4, ref_nvfp4_quant_dequant; its CUDA kernel is the
           same rule). Attention inputs stay f32 (W4A16)
  w4a4dyn  as w4a4 with the global scale per token: G = 448 * 6 / row_amax, the recipe the model was trained with
           ([qat] activations.mlp: "dynamic per_token fp32 = 2688.0 / clamp(row_amax, min=1e-12)"; [vllm]
           nvfp4_per_token_quant_dequant). The file's input_scale is a calibration of it, not that rule.
The accumulation, softmax, norms and SiLU are f32 in every arm; the vendor engines run bf16 there. The oracle is the
reference of the weights' rule, not a replica of a serving engine's rounding.

Outputs, one set directory per (sequence, arm) under --out, named hf_glimmer_nvfp4_<NAME>_<arm>, in the ik dump layout of
tools/ref/qwen4exp-nvfp4-oracle.py (MANIFEST.tsv with the `# kind` column line, raw f32 files <stem>.0.f32 with ne0 the last
axis, `# complete` trailer; read back here by tools/bloomery/manifest.py). Taps, [lcpp]'s names:
  embd_norm        [T, 6656]  the embedding after its norm, every position
  l_out-N          [T, 6656]  the residual stream after layer N (--taps adds attn_norm, attn_o_proj, attn_post_norm, ffn_inp,
                              ffn_norm, ffn_out, ffn_post_norm, named as [lcpp] cb() names them, one file a layer)
  result_norm      [R, 6656]  the final norm at the R logit rows
  result_output    [R, 202048] the logits (after multiplier and softcap) at positions P-1 .. T-1, where --seq NAME=FILE@P
                              names the prompt length P (default P = T: the last position only). Row j predicts token
                              ids[P + j] of the sequence
`# tokens` is the whole sequence, `# prompt` its P, `# logit_rows` the first position of result_output, `# layers` how many
layers ran of how many the config has (--layers N < that is the fixture-size run: its logits are the stack's output after N
layers, no model's). `# arm` is the arm, `# taps` the optional taps written (l_out is always written, at every layer),
`# tap_layers` the layers they were written at, `# tap_from` the first position every tap covers (0: all of them). `# build` is
the md5 of this file. `# arch` is muse-glimmer, the GGUF general.architecture of Meta's file.

    glimmer-nvfp4-oracle.py --selftest
    glimmer-nvfp4-oracle.py --model DIR --out DIR --seq NAME=IDS[@P] [--seq ...] [--arms w4a16,w4a4,w4a4dyn]
                            [--layers N] [--taps ffn_inp,...] [--tap-layers 0-3,7] [--tap-rows all|last|from:N]
                            [--fixture-line LINE] [--threads 32]

DIR is /models/Muse-Glimmer-1.5-30B-NVFP4 (HF commit MODEL_REV below), or a cut of it (`fixture cut`, whose first shard's
`bloomery.fixture.*` keys name REPO at MODEL_REV): the cut's sets state its first shard as `# model` and --fixture-line (what
`refset-check --fixture-line` prints for that shard) as `# fixture`, the identity of refset's fixture families. IDS is a file of
whitespace separated token ids with the BOS (200000) the tokenizer.json post-processor prepends.
CPU only: CUDA is hidden and no card is touched, no lease is taken.
One layer is dequantized at a time (484 M weights, 1.94 GB of f32, [derived] from the shapes); the head is dequantized in slabs
of 8192 rows. Needs torch (float8_e4m3fn on the CPU), numpy and safetensors (torch 2.14.1+cpu, safetensors 0.8.0, numpy 2.5.4
when this was written). `--selftest` needs no checkpoint.
"""

import argparse
import glob
import hashlib
import importlib.util
import json
import math
import os
import re
import threading
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # a CPU oracle: no compute context on a card another round may hold

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

_spec = importlib.util.spec_from_file_location(
    "manifest", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bloomery", "manifest.py"))
manifest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(manifest)

REPO = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
# The commit in the folder's .cache/huggingface/download/*.metadata (first line), read 2026-12-19.
MODEL_REV = "10be8b0abc62ea899ac715f7d9ad29517b203604"
# The checkpoint folder as a node's model store mounts it.
MODEL_ID = "/models/Muse-Glimmer-1.5-30B-NVFP4"
ARCH = "muse-glimmer"
PFX = "model.language_model."
ARMS = ("w4a16", "w4a4", "w4a4dyn")
OPT_TAPS = ("attn_norm", "attn_o_proj", "attn_post_norm", "ffn_inp", "ffn_norm", "ffn_out", "ffn_post_norm")
MEM_FLOOR = 8 << 30  # MemAvailable floor (bytes)
HEAD_SLAB = 8192  # lm_head rows dequantized at once
DEQ_CHUNK = 2048  # matrix rows dequantized at once

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
# A byte's two values: [low nibble, high nibble].
LUT2 = torch.stack([E2M1[torch.arange(256) & 15], E2M1[torch.arange(256) >> 4]], dim=1).contiguous()
# Every E4M3 byte as f32 (exact); 0x7F and 0xFF are NaN.
E4M3 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()


# ------------------------------------------------------------------------------------------------ config

class Cfg:
    """The text graph's constants, every one read from config.json text_config and checked against what the graph assumes."""

    def __init__(self, text):
        t = text
        want = {"model_type": "muse_glimmer_text", "hidden_activation": "silu", "attention_bias": False,
                "tie_word_embeddings": False}
        for k, v in want.items():
            if t.get(k) != v:
                raise SystemExit("config text_config.%s = %r, the graph is written for %r" % (k, t.get(k), v))
        if t["rope_parameters"].get("rope_type") != "default":
            raise SystemExit("rope_parameters.rope_type %r: only `default` is written" % t["rope_parameters"].get("rope_type"))
        self.hidden = t["hidden_size"]
        self.layers = t["num_hidden_layers"]
        self.heads = t["num_attention_heads"]
        self.kv = t["num_key_value_heads"]
        self.head_dim = t["head_dim"]
        self.ff = t["intermediate_size"]
        self.vocab = t["vocab_size"]
        self.eps = t["rms_norm_eps"]
        self.post_eps = t["post_norm_eps"]
        self.qk_scale = t["qk_scale_factor"]
        self.out_mult = t["output_multiplier"]
        self.softcap = t["final_logit_softcapping"]
        self.window = t["sliding_window"]
        self.sliding = [k == "sliding_attention" for k in t["layer_types"]]
        self.theta = [float(x) for x in t["layer_rope_theta"]]
        if len(self.sliding) != self.layers or len(self.theta) != self.layers:
            raise SystemExit("layer_types / layer_rope_theta length != num_hidden_layers")
        for i in range(self.layers):
            if t["layer_types"][i] not in ("sliding_attention", "full_attention"):
                raise SystemExit("layer %d: layer_types %r" % (i, t["layer_types"][i]))
            # sliding layers carry rope, full layers none (iRoPE: [cfg] layer_rope_theta 0 on full, [qat] global_nope)
            if (self.theta[i] != 0.0) != self.sliding[i]:
                raise SystemExit("layer %d: layer_types %s but layer_rope_theta %s" % (i, t["layer_types"][i], self.theta[i]))
            if self.sliding[i] and self.theta[i] != t["rope_parameters"]["rope_theta"]:
                raise SystemExit("layer %d: layer_rope_theta %s != rope_parameters.rope_theta" % (i, self.theta[i]))
        if self.heads % self.kv or self.head_dim % 2:
            raise SystemExit("heads %d, kv %d, head_dim %d" % (self.heads, self.kv, self.head_dim))
        self.q_rows = self.heads * self.head_dim
        self.kv_rows = self.kv * self.head_dim


# ------------------------------------------------------------------------------------------------ NVFP4 weights

def dequant(w, sc, s2):
    """ModelOpt NVFP4 of one matrix in f32: `w` uint8 [rows, K/2], `sc` uint8 (e4m3 bytes) [rows, K/16], `s2` the tensor
    scale. (e2m1 x e4m3) is exact in f32 and the one rounding is the x s2, so the result is the correctly rounded exact value
    (check_bits holds it to a float64 path)."""
    rows, half = w.shape
    k = 2 * half
    out = torch.empty(rows, k)
    for r0 in range(0, rows, DEQ_CHUNK):
        r1 = min(rows, r0 + DEQ_CHUNK)
        dst = out[r0:r1]
        torch.index_select(LUT2, 0, w[r0:r1].reshape(-1).long(), out=dst.view(-1, 2))
        dst.view(r1 - r0, k // 16, 16).mul_(E4M3[sc[r0:r1].long()].unsqueeze(-1))
        dst.mul_(s2)
    return out


def dequant_f64(w, sc, s2):
    """The same rule by a second path: numpy float64 of each factor, then f32."""
    lo, hi = w.numpy() & 0xF, w.numpy() >> 4
    e2m1 = E2M1.double().numpy()
    q = np.stack([e2m1[lo], e2m1[hi]], axis=-1).reshape(w.shape[0], -1)
    s = np.repeat(E4M3.double().numpy()[sc.numpy()], 16, axis=1)
    return torch.from_numpy((q * s * float(s2)).astype(np.float32))


def cut_shard(folder, line):
    """The first shard of `folder`, as `folder` names it, when the folder is a cut of REPO at MODEL_REV and `line` its
    `# fixture` line; None for the checkpoint folder itself, whose download revision (the first line of its
    .cache/huggingface/download/config.json.metadata) must be MODEL_REV and which takes no line. The line is held to the shard
    by manifest.check_fixture_line: a line of another generation of the cut is refused."""
    first = glob.glob(os.path.join(folder, "*-00001-of-*.safetensors"))
    if len(first) != 1:
        raise SystemExit("%s: %d first shards, want one" % (folder, len(first)))
    meta = safe_open(first[0], framework="pt").metadata() or {}
    if "bloomery.fixture.version" not in meta:
        if line is not None:
            raise SystemExit("--fixture-line names a cut's line, and %s is the checkpoint folder" % folder)
        stamp = os.path.join(folder, ".cache", "huggingface", "download", "config.json.metadata")
        try:
            rev = open(stamp).readline().strip()
        except OSError as e:
            raise SystemExit("%s: the folder's download revision is unreadable: %s" % (folder, e))
        if rev != MODEL_REV:
            raise SystemExit("model folder %s is rev %s, not %s" % (folder, rev, MODEL_REV))
        return None
    source = (meta.get("bloomery.fixture.source"), meta.get("bloomery.fixture.rev"))
    if source != (REPO, MODEL_REV):
        raise SystemExit("%s is a cut of %s@%s, not of %s@%s" % (first[0], source[0], source[1], REPO, MODEL_REV))
    if line is None:
        raise SystemExit("%s is a cut: --fixture-line gives its one `# fixture` line" % folder)
    manifest.check_fixture_line(meta, line, first[0], SystemExit)
    return first[0]


class Checkpoint:
    """Tensor access by checkpoint name over the folder's safetensors files (index weight_map)."""

    def __init__(self, folder):
        self.folder = folder
        self.map = json.load(open(folder + "/model.safetensors.index.json"))["weight_map"]
        self.handles = {}
        self.used = set()
        self.stats = {"matrices": 0, "scale_bit7": 0, "scale_0x7F": 0, "scale_zero": 0, "bits_checked": 0}

    def handle(self, name):
        if name not in self.map:
            raise SystemExit("%s: not in model.safetensors.index.json" % name)
        f = self.map[name]
        if f not in self.handles:
            self.handles[f] = safe_open(os.path.join(self.folder, f), framework="pt")
        return self.handles[f]

    def get(self, name):
        self.used.add(name)
        return self.handle(name).get_tensor(name)

    def rows(self, name, ids):
        sl = self.handle(name).get_slice(name)
        self.used.add(name)
        return torch.cat([sl[r:r + 1] for r in ids], dim=0)

    def triple(self, base, row_ids=None):
        """(w, sc, s2) of the NVFP4 module `base` (`base`.weight, .weight_scale, .weight_scale_2), shapes and dtypes held to
        the format: w uint8 [rows, K/2], sc e4m3 [rows, K/16], one f32 s2 ([1] on the attention, [] on the MLP)."""
        if row_ids is None:
            w, sc = self.get(base + ".weight"), self.get(base + ".weight_scale")
        else:
            w, sc = self.rows(base + ".weight", row_ids), self.rows(base + ".weight_scale", row_ids)
        s2 = self.get(base + ".weight_scale_2")
        if (w.dtype != torch.uint8 or w.dim() != 2 or sc.dtype != torch.float8_e4m3fn
                or tuple(sc.shape) != (w.shape[0], w.shape[1] // 8) or w.shape[1] % 8
                or s2.dtype != torch.float32 or s2.numel() != 1):
            raise SystemExit("%s: not an NVFP4 triple (%s %s, %s %s, %s %s)" % (
                base, w.dtype, tuple(w.shape), sc.dtype, tuple(sc.shape), s2.dtype, tuple(s2.shape)))
        sc = sc.view(torch.uint8)
        st = self.stats
        st["matrices"] += 1
        st["scale_bit7"] += int((sc & 0x80).bool().sum())
        st["scale_0x7F"] += int((sc == 0x7F).sum())
        st["scale_zero"] += int((sc == 0).sum())
        if st["scale_bit7"] or st["scale_0x7F"]:
            raise SystemExit("%s: UE4M3 scale bytes a reader refuses (bit 7 set or 0x7F): %s" % (base, st))
        return w, sc, float(s2.reshape(()))

    def dense(self, base, row_ids=None):
        """The f32 matrix of module `base`, its first 64 rows checked bit-equal against the float64 rule."""
        w, sc, s2 = self.triple(base, row_ids)
        x = dequant(w, sc, s2)
        n = min(64, w.shape[0])
        if not torch.equal(dequant_f64(w[:n], sc[:n], s2).view(torch.int32), x[:n].view(torch.int32)):
            raise SystemExit("%s: torch dequant differs from the float64 rule" % base)
        self.stats["bits_checked"] += 1
        return x

    def names(self, prefix):
        return [k for k in self.map if k.startswith(prefix)]


def check_rule(layers, name, quant_algo):
    r = layers.get(name)
    if r != {"quant_algo": quant_algo, "group_size": 16}:
        raise SystemExit("config quantized_layers[%s] = %s, want %s group 16" % (name, r, quant_algo))
    return r


# ------------------------------------------------------------------------------------------------ activation quantization

def cast_to_fp4(x):
    """Nearest e2m1 value, ties to the even code (the PTX cvt.rn.satfinite): [vllm] cast_to_fp4's thresholds, which the CUDA
    kernel's conversion matches. |x| <= 0.25 -> 0, < 0.75 -> .5, <= 1.25 -> 1, < 1.75 -> 1.5, <= 2.5 -> 2, < 3.5 -> 3,
    <= 5 -> 4, else 6."""
    m = x.abs()
    q = torch.zeros_like(m)
    q += 0.5 * (m > 0.25)
    q += 0.5 * (m >= 0.75)
    q += 0.5 * (m > 1.25)
    q += 0.5 * (m >= 1.75)
    q += 1.0 * (m > 2.5)
    q += 1.0 * (m >= 3.5)
    q += 2.0 * (m > 5.0)
    return torch.copysign(q, x)


def reciprocal(x):
    """[vllm] get_reciprocal: 1 / x with 1e8 standing in for a zero."""
    return 1.0 / (x + (x == 0) * 1e8)


def nvfp4_qdq(x, g, stats=None):
    """NVFP4 quantize then dequantize the rows of f32 `x` [m, n] (n a multiple of 16) with the global encode multiplier `g`
    (a scalar tensor, or [m, 1, 1]): [vllm] ref_nvfp4_quant + ref_nvfp4_quant_dequant, in this order."""
    m, n = x.shape
    xb = x.view(m, n // 16, 16)
    vmax = xb.abs().amax(dim=-1, keepdim=True)
    raw = g * (vmax * (1.0 / 6.0))
    scale = raw.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
    out_scale = reciprocal(scale * reciprocal(g))
    q = cast_to_fp4((xb * out_scale).clamp(-6.0, 6.0))
    y = q * (scale / g)
    if stats is not None:
        nz = xb != 0
        stats["blocks"] += xb.shape[0] * xb.shape[1]
        stats["clamped"] += int((raw > 448.0).sum())
        stats["zero_scale"] += int(((scale == 0) & (vmax > 0)).sum())
        stats["values"] += int(nz.sum())
        stats["zeroed"] += int(((q == 0) & nz).sum())
        stats["err2"] += float(((y - xb).double() ** 2).sum())
        stats["ref2"] += float((xb.double() ** 2).sum())
    return y.view(m, n)


def new_act_stats():
    return {"blocks": 0, "clamped": 0, "zero_scale": 0, "values": 0, "zeroed": 0, "err2": 0.0, "ref2": 0.0}


def act_quant(x, arm, input_scale, stats):
    """The MLP-input quantization of `arm` (identity for w4a16); `input_scale` is the file's f32 scalar."""
    if arm == "w4a16":
        return x
    if arm == "w4a4":
        return nvfp4_qdq(x, torch.tensor(1.0 / input_scale, dtype=torch.float32), stats)
    # [vllm] nvfp4_per_token_quant_dequant
    amax = x.abs().amax(dim=-1).float()
    g = ((448.0 * 6.0) / amax).clamp_max(torch.finfo(torch.float32).max)
    return nvfp4_qdq(x, g.view(-1, 1, 1), stats)


# ------------------------------------------------------------------------------------------------ the graph

def rms(x, eps, w=None):
    """x * rsqrt(mean(x^2) + eps) [* w] over the last axis, f32 ([lcpp] ggml_rms_norm)."""
    y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return y if w is None else y * w


def rope_neox(x, cos, sin):
    """rotate_half rope over the whole head: x [T, h, d], cos / sin [T, d/2]; pairs (i, i + d/2)."""
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def rope_tables(t, d, theta):
    """cos / sin [t, d/2] for positions 0..t-1; the angles by float64, then f32."""
    inv = theta ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    ang = torch.arange(t, dtype=torch.float64).unsqueeze(1) * inv.unsqueeze(0)
    return torch.cos(ang).float(), torch.sin(ang).float()


def attention(q, k, v, window):
    """q [T, H, d], k and v [T, KV, d] -> [T, H * d]; causal, and i - j < window when `window` is given; q head h reads kv
    head h // (H / KV)."""
    t, h, d = q.shape
    kk = k.repeat_interleave(h // k.shape[1], dim=1)
    vv = v.repeat_interleave(h // v.shape[1], dim=1)
    s = torch.einsum("thd,shd->hts", q, kk) * (d ** -0.5)
    i = torch.arange(t).view(-1, 1)
    j = torch.arange(t).view(1, -1)
    ok = j <= i
    if window is not None:
        ok = ok & (i - j < window)
    p = torch.softmax(s.masked_fill(~ok, float("-inf")), dim=-1)
    return torch.einsum("hts,shd->thd", p, vv).reshape(t, h * d)


class Stream:
    """One sequence under one arm: its hidden state and the rows of its logits."""

    def __init__(self, name, ids, prompt, arm):
        self.name, self.ids, self.prompt, self.arm = name, ids, prompt, arm
        self.t = len(ids)
        self.row0 = prompt - 1  # first position whose logits are written
        self.h = None


class LayerW:
    """One layer's weights in f32 (the four norm deltas as stored) and the MLP's static input scales."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def load_layer(ck, cfg, i):
    p = "%slayers.%d." % (PFX, i)
    w = {}
    for key, base in (("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"),
                      ("g", "self_attn.gate_proj"), ("o", "self_attn.o_proj"), ("mg", "mlp.gate_proj"),
                      ("mu", "mlp.up_proj"), ("md", "mlp.down_proj")):
        w[key] = ck.dense(p + base)
    shapes = {"q": (cfg.q_rows, cfg.hidden), "k": (cfg.kv_rows, cfg.hidden), "v": (cfg.kv_rows, cfg.hidden),
              "g": (cfg.q_rows, cfg.hidden), "o": (cfg.hidden, cfg.q_rows), "mg": (cfg.ff, cfg.hidden),
              "mu": (cfg.ff, cfg.hidden), "md": (cfg.hidden, cfg.ff)}
    for key, shape in shapes.items():
        if tuple(w[key].shape) != shape:
            raise SystemExit("layer %d %s: %s, want %s" % (i, key, tuple(w[key].shape), shape))
    for key, name in (("n_in", "input_layernorm"), ("n_post_attn", "post_attention_layernorm"),
                      ("n_pre_ffn", "pre_feedforward_layernorm"), ("n_post_ffn", "post_feedforward_layernorm")):
        t = ck.get(p + name + ".weight")
        if t.dtype != torch.bfloat16 or tuple(t.shape) != (cfg.hidden,):
            raise SystemExit("layer %d %s: %s %s, want BF16 [%d]" % (i, name, t.dtype, tuple(t.shape), cfg.hidden))
        w[key] = t.float()
    for key, base in (("s_gate", "mlp.gate_proj"), ("s_up", "mlp.up_proj"), ("s_down", "mlp.down_proj")):
        t = ck.get(p + base + ".input_scale")
        if t.dtype != torch.float32 or t.numel() != 1:
            raise SystemExit("layer %d %s.input_scale: %s %s" % (i, base, t.dtype, tuple(t.shape)))
        w[key] = float(t.reshape(()))
    left = [n for n in ck.names(p) if n not in ck.used]
    if left:
        raise SystemExit("layer %d: checkpoint tensors not used: %s" % (i, left[:8]))
    return LayerW(**w)


def linear_all(w, xs):
    """One matmul over the rows of every stream (the weight is read once), split back per stream."""
    y = F.linear(torch.cat(xs, dim=0), w)
    return list(torch.split(y, [x.shape[0] for x in xs], dim=0))


def layer_forward(cfg, i, w, streams, emit, act_stats):
    """One decoder layer on every stream. `emit(stream, name, tensor)` takes the taps."""
    sliding = cfg.sliding[i]
    n_in, n_pa = 1.0 + w.n_in, 1.0 + w.n_post_attn
    n_pf, n_po = 1.0 + w.n_pre_ffn, 1.0 + w.n_post_ffn
    a = [rms(s.h, cfg.eps, n_in) for s in streams]
    for s, x in zip(streams, a):
        emit(s, "attn_norm", x)
    q, k, v, g = (linear_all(m, a) for m in (w.q, w.k, w.v, w.g))
    cores = []
    for s, qs, ks, vs in zip(streams, q, k, v):
        qh = rms(qs.view(s.t, cfg.heads, cfg.head_dim), cfg.eps) * cfg.qk_scale
        kh = rms(ks.view(s.t, cfg.kv, cfg.head_dim), cfg.eps)
        if sliding:
            cos, sin = rope_tables(s.t, cfg.head_dim, cfg.theta[i])
            qh, kh = rope_neox(qh, cos, sin), rope_neox(kh, cos, sin)
        cores.append(attention(qh, kh, vs.view(s.t, cfg.kv, cfg.head_dim), cfg.window if sliding else None))
    gated = [c * torch.sigmoid(gs) for c, gs in zip(cores, g)]
    o = linear_all(w.o, gated)
    h1 = []
    for s, os_ in zip(streams, o):
        emit(s, "attn_o_proj", os_)
        pa = rms(os_, cfg.post_eps, n_pa)
        emit(s, "attn_post_norm", pa)
        h1.append(s.h + pa)
        emit(s, "ffn_inp", h1[-1])
    f = [rms(x, cfg.eps, n_pf) for x in h1]
    for s, x in zip(streams, f):
        emit(s, "ffn_norm", x)
    # gate and up share one quantized input (scale: the larger of the two, as the fused gate_up does)
    fq = [act_quant(x, s.arm, max(w.s_gate, w.s_up), act_stats[(s.arm, "gate_up")]) for s, x in zip(streams, f)]
    gt, up = linear_all(w.mg, fq), linear_all(w.mu, fq)
    act = [F.silu(a_) * u_ for a_, u_ in zip(gt, up)]
    aq = [act_quant(x, s.arm, w.s_down, act_stats[(s.arm, "down")]) for s, x in zip(streams, act)]
    d = linear_all(w.md, aq)
    for s, hs, ds in zip(streams, h1, d):
        emit(s, "ffn_out", ds)
        pf = rms(ds, cfg.post_eps, n_po)
        emit(s, "ffn_post_norm", pf)
        s.h = hs + pf
        emit(s, "l_out", s.h)


# ------------------------------------------------------------------------------------------------ writer

class SetWriter:
    """ik dump layout: <stem>.0.f32 per tap, MANIFEST.tsv rows, `# complete` trailer."""

    def __init__(self, out, name):
        self.dir = os.path.join(out, name)
        os.makedirs(self.dir, exist_ok=True)
        mf = os.path.join(self.dir, "MANIFEST.tsv")
        if os.path.exists(mf):
            os.replace(mf, mf + ".incomplete")
        for f in os.listdir(self.dir):  # taps of an earlier run of another depth or tap list
            if f.endswith(".0.f32"):
                os.remove(os.path.join(self.dir, f))
        self.rows = []

    def tensor(self, name, t):
        """t laid out [.., ne1, ne0] (C order): ne0 is the last axis."""
        a = t.detach().float().contiguous().numpy()
        ne = list(reversed(a.shape)) + [1] * (4 - a.ndim)
        stem = name.replace("/", "_").replace("\\", "_").replace(" ", "_")
        a.astype("<f4").tofile(os.path.join(self.dir, stem + ".0.f32"))
        self.rows.append("tensor\t%s\t0\tf32\t%d\t%d\t%d\t%d\t%d\t%.17g\thf\t1\t0\t-\t-"
                         % (name, ne[0], ne[1], ne[2], ne[3], a.size * 4, float(np.sum(a, dtype=np.float64))))


def meminfo():
    out = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        out[k] = int(v.split()[0]) * 1024
    return out


def watch_memory(log_path, stop):
    low = None
    with open(log_path, "a") as log:
        while not stop.is_set():
            m = meminfo()
            low = m["MemAvailable"] if low is None else min(low, m["MemAvailable"])
            log.write("%d MemAvailable %d low %d\n" % (time.time(), m["MemAvailable"], low))
            log.flush()
            if m["MemAvailable"] < MEM_FLOOR:
                print("ABORT: MemAvailable %d below the %d floor" % (m["MemAvailable"], MEM_FLOOR), flush=True)
                os._exit(70)
            stop.wait(2)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ self test

def selftest():
    """Property checks of the pieces that need no checkpoint; exits 0 or names the first failure."""
    torch.manual_seed(0)
    ok = []

    def check(name, cond):
        ok.append(name)
        if not cond:
            raise SystemExit("selftest FAILED: %s" % name)

    # e4m3 and e2m1 decode: known bytes
    check("e4m3 0x38 = 1, 0x7E = 448, 0x01 = 2^-9, 0x08 = 2^-6, 0xB8 = -1",
          [E4M3[b].item() for b in (0x38, 0x7E, 0x01, 0x08, 0xB8)] == [1.0, 448.0, 2.0 ** -9, 2.0 ** -6, -1.0])
    check("e4m3 0x7F is NaN", bool(torch.isnan(E4M3[0x7F])))
    check("lut2: byte 0x21 = (low 1 -> 0.5, high 2 -> 1.0), 0xF9 = (-0.5, -6)",
          LUT2[0x21].tolist() == [0.5, 1.0] and LUT2[0xF9].tolist() == [-0.5, -6.0])
    # fp4 rounding against the reference's own in-place masks
    grid = torch.cat([torch.arange(0, 6.5, 0.125), -torch.arange(0, 6.5, 0.125), torch.randn(4096) * 3])

    def vllm_cast(x):
        sign = torch.sign(x)
        x = x.abs().clone()
        x[(x >= 0.0) & (x <= 0.25)] = 0.0
        x[(x > 0.25) & (x < 0.75)] = 0.5
        x[(x >= 0.75) & (x <= 1.25)] = 1.0
        x[(x > 1.25) & (x < 1.75)] = 1.5
        x[(x >= 1.75) & (x <= 2.5)] = 2.0
        x[(x > 2.5) & (x < 3.5)] = 3.0
        x[(x >= 3.5) & (x <= 5.0)] = 4.0
        x[x > 5.0] = 6.0
        return x * sign

    check("cast_to_fp4 == the reference masks on the 1/8 grid and 4096 normals",
          torch.equal(cast_to_fp4(grid), vllm_cast(grid)))
    check("cast_to_fp4 ties go to the even code (0.25 -> 0, 0.75 -> 1, 1.25 -> 1, 1.75 -> 2, 2.5 -> 2, 3.5 -> 4, 5 -> 4)",
          cast_to_fp4(torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])).tolist() == [0, 1, 1, 2, 2, 4, 4])
    # dequant against the float64 path, on random packed data
    w = torch.randint(0, 256, (70, 48), dtype=torch.uint8)
    sc = torch.randint(0, 0x70, (70, 6), dtype=torch.uint8)
    s2 = float(torch.tensor(7.52e-05))  # a weight_scale_2 is an f32 value
    check("dequant == float64 path, bitwise",
          torch.equal(dequant(w, sc, s2).view(torch.int32), dequant_f64(w, sc, s2).view(torch.int32)))
    # activation quantization: idempotent under the same global scale, saturation and zero blocks counted
    x = torch.randn(5, 96) * torch.rand(5, 96).pow(4) * 20
    for name, g in (("static", torch.tensor(1.0 / 0.04557)),
                    ("dynamic", ((448.0 * 6.0) / x.abs().amax(dim=-1)).view(-1, 1, 1))):
        y = nvfp4_qdq(x, g)
        check("nvfp4_qdq is idempotent under its own global scale (%s)" % name, torch.equal(nvfp4_qdq(y, g), y))
    st = new_act_stats()
    big = torch.zeros(2, 32)
    big[0, 0], big[0, 20] = 1e6, 1e-9
    nvfp4_qdq(big, torch.tensor(1.0 / 0.04557), st)
    check("a block whose scale exceeds 448 is counted clamped; a nonzero block that rounds to scale 0 is counted",
          st["clamped"] == 1 and st["zero_scale"] == 1)
    # rope against the explicit loop
    t, h, d = 7, 3, 16
    q = torch.randn(t, h, d)
    cos, sin = rope_tables(t, d, 500000.0)
    r = rope_neox(q, cos, sin)
    ref = torch.empty_like(q)
    for p in range(t):
        for i in range(d // 2):
            a = p * 500000.0 ** (-2.0 * i / d)
            ref[p, :, i] = q[p, :, i] * math.cos(a) - q[p, :, i + d // 2] * math.sin(a)
            ref[p, :, i + d // 2] = q[p, :, i + d // 2] * math.cos(a) + q[p, :, i] * math.sin(a)
    check("rope_neox pairs (i, i + d/2) with theta^(-2i/d)", torch.allclose(r, ref, atol=1e-5))
    # attention window against the loop
    t, h, d = 9, 4, 8
    q, k, v = torch.randn(t, h, d), torch.randn(t, 2, d), torch.randn(t, 2, d)
    for window in (None, 3):
        out = attention(q, k, v, window).view(t, h, d)
        for p in range(t):
            lo = 0 if window is None else p - window + 1
            for head in range(h):
                ks = k[max(lo, 0):p + 1, head // 2]
                s = (ks @ q[p, head]) * d ** -0.5
                o = torch.softmax(s, 0) @ v[max(lo, 0):p + 1, head // 2]
                check("attention window=%s position %d head %d" % (window, p, head), torch.allclose(out[p, head], o, atol=1e-5))
    # a two-layer synthetic stack: batching, causality, window, taps
    cfg = Cfg(synth_text())
    ck_w = [synth_layer(cfg, i) for i in range(cfg.layers)]
    ids_a, ids_b = torch.randint(0, cfg.vocab, (11,)), torch.randint(0, cfg.vocab, (6,))
    emb = torch.randn(cfg.vocab, cfg.hidden)

    def run(seqs, arm, until=cfg.layers):
        sts = [Stream("s", s.tolist(), len(s), arm) for s in seqs]
        for s in sts:
            s.h = rms(emb[torch.tensor(s.ids)], cfg.eps)
        stats = {(arm, "gate_up"): new_act_stats(), (arm, "down"): new_act_stats()}
        for i in range(until):
            layer_forward(cfg, i, ck_w[i], sts, lambda *a: None, stats)
        return [s.h for s in sts]

    for arm in ARMS:
        both = run([ids_a, ids_b], arm)
        one_a, one_b = run([ids_a], arm)[0], run([ids_b], arm)[0]
        check("a batch of two streams equals each alone (%s)" % arm,
              torch.allclose(both[0], one_a, atol=1e-4) and torch.allclose(both[1], one_b, atol=1e-4))
    pre = run([ids_a], "w4a16")[0]
    ids_c = ids_a.clone()
    ids_c[-1] = (ids_c[-1] + 1) % cfg.vocab
    post = run([ids_c], "w4a16")[0]
    check("causality: changing the last token leaves every earlier position alone",
          torch.equal(pre[:-1], post[:-1]) and not torch.equal(pre[-1], post[-1]))
    # window: layer 0 sliding (window 3), layer 1 full. Layer 0 alone: a token 4 back cannot reach position 5
    ids_d = ids_a.clone()
    ids_d[1] = (ids_d[1] + 1) % cfg.vocab
    l0a, l0d = run([ids_a], "w4a16", 1)[0], run([ids_d], "w4a16", 1)[0]
    check("window 3 on the sliding layer: token 1 reaches positions 1..3 and not 4",
          not torch.equal(l0a[3], l0d[3]) and torch.equal(l0a[4], l0d[4]))
    print("selftest ok: %d checks" % len(ok))


def synth_text():
    return {"model_type": "muse_glimmer_text", "hidden_activation": "silu", "attention_bias": False,
            "tie_word_embeddings": False, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
            "intermediate_size": 48, "vocab_size": 64, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
            "output_multiplier": 0.2, "final_logit_softcapping": 20.0, "sliding_window": 3,
            "layer_types": ["sliding_attention", "full_attention"], "layer_rope_theta": [10000.0, 0]}


def synth_layer(cfg, i):
    g = torch.Generator().manual_seed(100 + i)

    def m(r, c):
        return torch.randn(r, c, generator=g) * 0.15

    return LayerW(q=m(cfg.q_rows, cfg.hidden), k=m(cfg.kv_rows, cfg.hidden), v=m(cfg.kv_rows, cfg.hidden),
                  g=m(cfg.q_rows, cfg.hidden), o=m(cfg.hidden, cfg.q_rows), mg=m(cfg.ff, cfg.hidden),
                  mu=m(cfg.ff, cfg.hidden), md=m(cfg.hidden, cfg.ff),
                  n_in=torch.randn(cfg.hidden, generator=g) * 0.1, n_post_attn=torch.randn(cfg.hidden, generator=g) * 0.1,
                  n_pre_ffn=torch.randn(cfg.hidden, generator=g) * 0.1, n_post_ffn=torch.randn(cfg.hidden, generator=g) * 0.1,
                  s_gate=0.05, s_up=0.05, s_down=0.2)


# ------------------------------------------------------------------------------------------------ main

def parse_seq(spec):
    m = re.fullmatch(r"([a-z0-9_]+)=([^@]+)(?:@(\d+))?", spec)
    if not m:
        raise SystemExit("--seq %r: want NAME=IDSFILE[@PROMPT_LEN], NAME in [a-z0-9_]+" % spec)
    name, path, p = m.group(1), m.group(2), m.group(3)
    try:
        ids = [int(x) for x in open(path, "rb").read().split()]
    except ValueError:
        raise SystemExit("--seq %s: %s is not whitespace separated integer ids" % (name, path))
    if not ids:
        raise SystemExit("--seq %s: %s holds no ids" % (name, path))
    p = len(ids) if p is None else int(p)
    if not 1 <= p <= len(ids):
        raise SystemExit("--seq %s: prompt length %d not in 1..%d" % (name, p, len(ids)))
    return name, ids, p


def parse_layers(spec, n):
    """The set of layers a --tap-layers value names: `all`, or comma separated layers and a-b ranges inside 0..n-1."""
    if spec == "all":
        return set(range(n))
    out = set()
    for part in spec.split(","):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            raise SystemExit("--tap-layers %r: want all or layers and ranges such as 0-3,7" % spec)
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        if not 0 <= lo <= hi < n:
            raise SystemExit("--tap-layers %r: %s is not inside 0..%d" % (spec, part, n - 1))
        out.update(range(lo, hi + 1))
    return out


def parse_tap_from(spec, stream):
    """The first position the taps of `stream` cover under --tap-rows `spec`: 0 (all), the last, or from:N."""
    if spec == "all":
        return 0
    if spec == "last":
        return stream.t - 1
    m = re.fullmatch(r"from:(\d+)", spec)
    if not m:
        raise SystemExit("--tap-rows %r: want all, last or from:N" % spec)
    n = int(m.group(1))
    if not 0 <= n < stream.t:
        raise SystemExit("--tap-rows %s: position %d is not inside --seq %s (%d positions)" % (spec, n, stream.name, stream.t))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--out")
    ap.add_argument("--seq", action="append", default=[])
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--layers", type=int, default=None, help="run layers 0..N-1 only (the fixture-size run)")
    ap.add_argument("--taps", default="", help="comma list of the optional taps %s (l_out is always written)" % ",".join(OPT_TAPS))
    ap.add_argument("--tap-layers", default="all", help="the layers the optional taps are written at: all, or a list of "
                    "layers and ranges such as 0-3,7")
    ap.add_argument("--tap-rows", default="all", help="the positions every tap covers: all, last, or from:N (position N on)")
    ap.add_argument("--fixture-line", help="a cut's `# fixture` line (refset-check --fixture-line of its first shard)")
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(a.threads)
    if a.selftest:
        selftest()
        return
    if not (a.model and a.out and a.seq):
        raise SystemExit("--model, --out and at least one --seq (or --selftest)")
    arms = a.arms.split(",")
    if any(x not in ARMS for x in arms) or len(set(arms)) != len(arms):
        raise SystemExit("--arms: %s, want a subset of %s" % (a.arms, ",".join(ARMS)))
    taps = [x for x in a.taps.split(",") if x]
    if any(x not in OPT_TAPS for x in taps) or len(set(taps)) != len(taps):
        raise SystemExit("--taps: %s, want a subset of %s (l_out is always written)" % (a.taps, ",".join(OPT_TAPS)))
    os.makedirs(a.out, exist_ok=True)

    with open(os.path.abspath(__file__), "rb") as f:
        build = hashlib.md5(f.read()).hexdigest()
    print("build %s torch %s threads %d" % (build, torch.__version__, torch.get_num_threads()), flush=True)
    shard = cut_shard(a.model, a.fixture_line)
    model = os.path.realpath(a.model)
    cfg_json = json.load(open(model + "/config.json"))
    cfg = Cfg(cfg_json["text_config"])
    qc = cfg_json["quantization_config"]
    if qc.get("quant_method") != "modelopt" or qc.get("quant_algo") != "MIXED_PRECISION" or qc.get("kv_cache_quant_algo"):
        raise SystemExit("quantization_config: %s, want modelopt MIXED_PRECISION with no kv cache quantization"
                         % {k: v for k, v in qc.items() if k != "quantized_layers"})
    ql = qc["quantized_layers"]
    for i in range(cfg.layers):
        p = "%slayers.%d." % (PFX, i)
        for m in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
            check_rule(ql, p + "self_attn." + m, "W4A16_NVFP4")
        for m in ("gate_proj", "up_proj", "down_proj"):
            check_rule(ql, p + "mlp." + m, "NVFP4")
    check_rule(ql, PFX + "embed_tokens", "W4A16_NVFP4")
    check_rule(ql, "lm_head", "W4A16_NVFP4")
    # the MLP's rule is NVFP4 (W4A4) and every other module's W4A16_NVFP4: the arms w4a4 and w4a4dyn quantize the MLP inputs only
    n_layers = cfg.layers if a.layers is None else a.layers
    if not 1 <= n_layers <= cfg.layers:
        raise SystemExit("--layers %d: not in 1..%d" % (n_layers, cfg.layers))

    tap_layers = parse_layers(a.tap_layers, cfg.layers)
    seqs = [parse_seq(s) for s in a.seq]
    if len({s[0] for s in seqs}) != len(seqs):
        raise SystemExit("--seq names repeat")
    for name, ids, _ in seqs:
        if min(ids) < 0 or max(ids) >= cfg.vocab:
            raise SystemExit("--seq %s: a token id outside 0..%d" % (name, cfg.vocab - 1))

    stop = threading.Event()
    threading.Thread(target=watch_memory, args=(os.path.join(a.out, "mem.log"), stop), daemon=True).start()
    ck = Checkpoint(model)
    t_all = time.time()

    # embedding: the NVFP4 rows the ids name, then the weightless norm
    need = sorted({t for _, ids, _ in seqs for t in ids})
    erows = ck.dense(PFX + "embed_tokens", need)
    where = {t: n for n, t in enumerate(need)}
    streams = []
    writers = {}
    for name, ids, p in seqs:
        for arm in arms:
            s = Stream(name, ids, p, arm)
            s.h = rms(erows[torch.tensor([where[t] for t in ids])], cfg.eps)
            streams.append(s)
            writers[(name, arm)] = SetWriter(a.out, "hf_glimmer_nvfp4_%s_%s" % (name, arm))
    del erows
    tap_from = {s.name: parse_tap_from(a.tap_rows, s) for s in streams}

    cur = [0]

    def emit(s, name, t):
        if name == "l_out" or (name in taps and cur[0] in tap_layers):
            writers[(s.name, s.arm)].tensor("%s-%d" % (name, cur[0]), t[tap_from[s.name]:])

    for s in streams:
        writers[(s.name, s.arm)].tensor("embd_norm", s.h[tap_from[s.name]:])
    act_stats = {(arm, kind): new_act_stats() for arm in arms for kind in ("gate_up", "down")}
    layer_stats = {}
    for i in range(n_layers):
        t0 = time.time()
        cur[0] = i
        ck.used.clear()
        w = load_layer(ck, cfg, i)
        t_load = time.time() - t0
        if i == 0 or w.s_gate != w.s_up:
            print("layer %d input_scale gate %.6g up %.6g down %.6g%s" % (
                i, w.s_gate, w.s_up, w.s_down, "" if w.s_gate == w.s_up else "  (gate != up: max used for both)"), flush=True)
        before = {k: dict(v) for k, v in act_stats.items()}
        layer_forward(cfg, i, w, streams, emit, act_stats)
        if i == 0:
            layer_stats = {k: {x: act_stats[k][x] - before[k][x] for x in act_stats[k]} for k in act_stats}
        del w
        m = meminfo()
        print("layer %d %s load %.1fs total %.1fs MemAvailable %.1f GiB" % (
            i, "sliding" if cfg.sliding[i] else "full", t_load, time.time() - t0, m["MemAvailable"] / 2**30), flush=True)

    # head: the final norm at the logit rows, then lm_head in slabs of rows
    wf = ck.get(PFX + "norm.weight")
    if wf.dtype != torch.bfloat16 or tuple(wf.shape) != (cfg.hidden,):
        raise SystemExit("model.language_model.norm.weight: %s %s" % (wf.dtype, tuple(wf.shape)))
    wf = wf.float()
    xs = [rms(s.h[s.row0:], cfg.eps, wf) for s in streams]
    X = torch.cat(xs, dim=0)
    w_head, sc_head, s2_head = ck.triple("lm_head")
    if w_head.shape != (cfg.vocab, cfg.hidden // 2):
        raise SystemExit("lm_head: %s, want [%d, %d]" % (tuple(w_head.shape), cfg.vocab, cfg.hidden // 2))
    logits = torch.empty(X.shape[0], cfg.vocab)
    t0 = time.time()
    for r0 in range(0, cfg.vocab, HEAD_SLAB):
        r1 = min(cfg.vocab, r0 + HEAD_SLAB)
        logits[:, r0:r1] = X @ dequant(w_head[r0:r1], sc_head[r0:r1], s2_head).T
    chk = dequant(w_head[:64], sc_head[:64], s2_head)
    if not torch.equal(dequant_f64(w_head[:64], sc_head[:64], s2_head).view(torch.int32), chk.view(torch.int32)):
        raise SystemExit("lm_head: torch dequant differs from the float64 rule")
    ck.stats["bits_checked"] += 1
    logits = cfg.softcap * torch.tanh(logits * cfg.out_mult / cfg.softcap)
    print("head dequant+matmul %.1fs, %d logit rows" % (time.time() - t0, X.shape[0]), flush=True)

    unused = [n for n in ck.map if (n.startswith(PFX) or n.startswith("lm_head")) and not n.startswith(PFX + "layers.")
              and n not in ck.used and not n.startswith(PFX + "embed_tokens")]
    if unused:
        raise SystemExit("top-level checkpoint tensors not used: %s" % unused[:8])
    r = 0
    for s, x in zip(streams, xs):
        wr = writers[(s.name, s.arm)]
        wr.tensor("result_norm", x)
        wr.tensor("result_output", logits[r:r + x.shape[0]])
        r += x.shape[0]

    for s in streams:
        wr = writers[(s.name, s.arm)]
        stats_line = "-"
        if s.arm != "w4a16":
            parts = []
            for kind in ("gate_up", "down"):
                st = act_stats[(s.arm, kind)]
                one = layer_stats[(s.arm, kind)]
                parts.append("%s: blocks %d clamped %.3g zero_scale %.3g zeroed_values %.3g rel_err %.4g (layer 0 rel_err %.4g)" % (
                    kind, st["blocks"], st["clamped"] / st["blocks"], st["zero_scale"] / st["blocks"],
                    st["zeroed"] / max(st["values"], 1), math.sqrt(st["err2"] / max(st["ref2"], 1e-30)),
                    math.sqrt(one["err2"] / max(one["ref2"], 1e-30))))
            stats_line = "; ".join(parts) + " (over all streams of the arm)"
        mf = os.path.join(wr.dir, "MANIFEST.tsv")
        with open(mf, "w") as f:
            f.write("# hf_dump: f32 forward of the ModelOpt NVFP4 folder of Muse Glimmer 1.5 30B (text only), raw f32, "
                    "little-endian\n")
            f.write("# model\t%s\n" % (shard or MODEL_ID))
            if shard:
                f.write("%s\n" % a.fixture_line)
            f.write("# model_dir\t%s\n" % model)
            f.write("# build\t%s\n" % build)
            f.write("# torch\t%s\n" % torch.__version__)
            f.write("# arch\t%s\n" % ARCH)
            f.write("# model_file\t%s@%s\n" % (REPO, MODEL_REV))
            f.write("# tokens\t%s\n" % ",".join(map(str, s.ids)))
            f.write("# tokens_count\t%d\n" % s.t)
            f.write("# prompt\t%d\n" % s.prompt)
            f.write("# logit_rows\t%d\n" % s.row0)
            f.write("# dequant\tNVFP4: e2m1 x e4m3(weight_scale) x weight_scale_2, byte i = values 2i (low nibble), 2i+1 (high); "
                    "norms BF16, the four layer norms read as 1 + w\n")
            f.write("# activations\t%s\n" % {
                "w4a16": "f32 at every linear",
                "w4a4": "f32 except the MLP inputs: gate/up (one quantization, scale max of the two) and down inputs through NVFP4 "
                        "quantize-dequantize, global scale G = 1/input_scale of the file, block scale e4m3(clamp(G*amax16/6, 448)), "
                        "e2m1 round-to-nearest-even (vLLM ref_nvfp4_quant_dequant)",
                "w4a4dyn": "as w4a4 with the global scale per token, G = 448*6/row_amax (qat_quantization_spec.json "
                           "activations.mlp, vLLM nvfp4_per_token_quant_dequant)"}[s.arm])
            f.write("# act_stats\t%s\n" % stats_line)
            f.write("# arm\t%s\n" % s.arm)
            f.write("# tap_from\t%d\n" % tap_from[s.name])
            f.write("# taps\t%s\n" % (",".join(taps) or "-"))
            f.write("# tap_layers\t%s\n" % ",".join(map(str, sorted(tap_layers))))
            f.write("# positions\ttaps at positions %d..%d; result_output and result_norm at positions %d..%d\n" % (
                tap_from[s.name], s.t - 1, s.row0, s.t - 1))
            f.write("# layers\t%d of %d%s\n" % (n_layers, cfg.layers, "" if n_layers == cfg.layers else
                                                " (fixture-size run: the logits are the stack's output after these layers)"))
            f.write("# nvfp4\t%s\n" % json.dumps(ck.stats, sort_keys=True))
            f.write("# kind\tname\toccurrence\ttype\tne0\tne1\tne2\tne3\tbytes\tsum\top\tcontig\tlogical\tsrc0\tsrc1\n")
            for row in wr.rows:
                f.write(row + "\n")
            f.write("# complete\t%d\t0\n" % len(wr.rows))
        m = manifest.read(mf)
        if m.complete is None or len(m.rows("tensor")) != len(wr.rows):
            raise SystemExit("%s: read back %s rows, wrote %d" % (mf, len(m.rows("tensor")), len(wr.rows)))
        if os.path.exists(mf + ".incomplete"):  # the manifest of an earlier run, superseded by this complete one
            os.remove(mf + ".incomplete")
    stop.set()
    print("sets %d, nvfp4 %s" % (len(streams), json.dumps(ck.stats, sort_keys=True)), flush=True)
    for arm in arms:
        if arm != "w4a16":
            for kind in ("gate_up", "down"):
                st = act_stats[(arm, kind)]
                print("act %s %s: blocks %d clamped %.3g zero_scale %.3g zeroed %.3g rel_err %.4g" % (
                    arm, kind, st["blocks"], st["clamped"] / st["blocks"], st["zero_scale"] / st["blocks"],
                    st["zeroed"] / max(st["values"], 1), math.sqrt(st["err2"] / max(st["ref2"], 1e-30))), flush=True)
    print("DONE %d layers in %.1f s" % (n_layers, time.time() - t_all), flush=True)


if __name__ == "__main__":
    main()
