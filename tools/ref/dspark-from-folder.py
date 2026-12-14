#!/usr/bin/env python3
"""The DSpark draft GGUF of a DeepSeek-V4.1 checkpoint folder, written from the folder's own `mtp.*` tensors.

    tools/ref/dspark-from-folder.py write  FOLDER OUT.gguf --kv-from REF.gguf [--shards 44,45,46] [--name NAME]
    tools/ref/dspark-from-folder.py verify FOLDER OUT.gguf --kv-from REF.gguf [--shards ...] [--tokenizer FILE] [--dump FILE]
    tools/ref/dspark-from-folder.py --self-test

The folder is a Hugging Face checkpoint (`config.json`, `model.safetensors.index.json`, shards) whose `mtp.<i>.*` tensors are the
DSpark draft: `num_nextn_predict_layers` V4.1-shaped blocks (window-only attention, hyper-connections, a routed MoE of
`dspark_n_routed_experts` MXFP4 experts and one shared expert), `mtp.0.main_proj`/`main_norm` (the draft's `fc` and its norm) and, on
the last block, `norm`, `markov_head.{embed,head}` and `confidence_head.proj`. The output is the file the engine's DSpark reader
opens (`crates/model/src/arch/dspark.rs`: architecture `dflash`): the fp8 projections (32 by 32 blocks, E8M0 scale) dequantized and
written Q8_0, the routed experts' MXFP4 codes and scales moved into GGUF's block (`E8M0 byte, then 16 code bytes`: value j the low
nibble of byte j, value j + 16 the high; the folder's byte i holds values 2i and 2i + 1), the BF16 norms widened to F32, the other
BF16/F32 tensors as they are. The folder's token embedding and head are not read: the draft borrows the target's.

The header's keys come from `config.json`, the folder's `chat_template.jinja` and `--name` (`derived`); `--kv-from REF.gguf` (a
draft written before, the served one) gives the key order, the value types, and the keys nothing derives (the tokenizer's, the
`general.type`, `size_label`, `license` and `tags`), taken as raw bytes. A key the config derives that REF lacks, or a REF key the
folder does not derive (the tokenizer's, `general.architecture` and the `general.*` descriptors aside), is a refusal by name: the key set is REF's. `write`
prints every derived key whose value differs from REF's. The tensor order is the served file's (the experts of every block first).

`verify` reads OUT back through the repo's header parser (tools/ref/gguf-ranges.py) and checks, with decoders of its own: the
header against REF's (keys, then the tensor table), the tokenizer keys against the folder's tokenizer.json, every F32/BF16 tensor
byte for byte, Q8_0 rows (every value within d/2 plus the f16 rounding of d), and MXFP4 stacks (every value equal to the folder's
`code * 2^(E-127)`). A refusal exits 65.
"""
import argparse
import glob
import hashlib
import importlib.util
import json
import math
import os
import struct
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(file, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


Z = _load("gguf-respell.py", "gguf_respell")  # raw_header(): the keys as raw bytes in file order
R = Z.R  # gguf-ranges.py: header(), SCALAR, QUANT, nbytes()

F32, F16, Q8_0, BF16, MXFP4 = 0, 1, 8, 30, 39
TYPE_NAME = {F32: "F32", F16: "F16", Q8_0: "Q8_0", BF16: "BF16", MXFP4: "MXFP4"}
ALIGN = 32
SCALE_BLOCK = 32  # the fp8 projections' scale block, rows and columns
MXFP4_NIBBLE_MOVE = True  # the folder's value pairs (2i, 2i + 1) into GGUF's (j, j + 16)
FTYPE_MXFP4_MOE = 38
QUANT_VERSION = 2
DEFAULT_NAME = "DeepSeek V4.1 Flash 1214 DSpark"
SKIPPED = {"ffn.gate.bias_vl": "the VL router bias; the draft's drafts are text"}


class Refusal(Exception):
    pass


def say(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- the folder (safetensors, read in place)

DTYPE_BYTES = {"F32": 4, "BF16": 2, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1, "U8": 1}


class Folder:
    def __init__(self, path, shards=None):
        """`shards`: the shard numbers that hold the `mtp.*` tensors; without them, the index names the shards."""
        self.path = path
        with open(os.path.join(path, "config.json")) as f:
            config = json.load(f)
        self.cfg = config.get("text_config", config)
        self.maps = {}
        self.tensors = {}
        if shards:
            for n in shards:
                found = sorted(glob.glob(os.path.join(path, f"model-{int(n):05d}-of-*.safetensors")))
                if len(found) != 1:
                    raise Refusal(f"{path}: shard {n} matches {len(found)} files")
                self._open(os.path.basename(found[0]))
            self.names = sorted(self.tensors)
            return
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            weight_map = json.load(f)["weight_map"]
        self.names = sorted(n for n in weight_map if n.startswith("mtp."))
        for shard in sorted({weight_map[n] for n in self.names}):
            self._open(shard)
        missing = [n for n in self.names if n not in self.tensors]
        if missing:
            raise Refusal(f"{len(missing)} mtp tensors the index names are not in their shards' headers, first {missing[0]}")

    def _open(self, shard):
        p = os.path.join(self.path, shard)
        with open(p, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        size = os.path.getsize(p)
        base = 8 + n
        self.maps[shard] = np.memmap(p, mode="r", dtype=np.uint8)
        for name, v in header.items():
            if not name.startswith("mtp."):
                continue
            a, b = v["data_offsets"]
            shape = tuple(v["shape"])
            if v["dtype"] not in DTYPE_BYTES or b - a != DTYPE_BYTES[v["dtype"]] * math.prod(shape) or base + b > size:
                raise Refusal(f"{p}: {name}: dtype {v['dtype']} shape {shape} bytes {b - a} (file {size}) do not agree")
            self.tensors[name] = (shard, v["dtype"], shape, base + a, base + b)

    def shape(self, name):
        return self.tensors[name][2]

    def dtype(self, name):
        return self.tensors[name][1]

    def bytes(self, name):
        shard, _, _, a, b = self.tensors[name]
        return self.maps[shard][a:b]

    def u8(self, name):
        return self.bytes(name).reshape(self.shape(name))

    def u16(self, name):
        return self.bytes(name).view("<u2").reshape(self.shape(name))


# ---------------------------------------------------------------- number formats

def e4m3_lut():
    """F8_E4M3 (OCP E4M3FN: bias 7, subnormal m * 2^-9 at exponent 0, 0x7F and 0xFF NaN) as f32, by code."""
    t = np.zeros(256, np.float32)
    for b in range(256):
        e, m = (b >> 3) & 15, b & 7
        v = math.nan if (e == 15 and m == 7) else m * 2.0**-9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        t[b] = -v if b & 0x80 else v
    return t


def e8m0_lut():
    """F8_E8M0 as f32, by code: 2^(E-127), 255 is NaN."""
    t = np.full(256, np.nan, np.float32)
    t[:255] = np.ldexp(1.0, np.arange(255) - 127)
    return t


E4M3, E8M0 = e4m3_lut(), e8m0_lut()


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def dequant_fp8(w, s):
    """`w` F8_E4M3 codes [R, C], `s` E8M0 codes [R/32, C/32], one scale per 32 by 32 block: f32 [R, C]."""
    r, c = w.shape
    if s.shape != (r // SCALE_BLOCK, c // SCALE_BLOCK) or r % SCALE_BLOCK or c % SCALE_BLOCK:
        raise Refusal(f"scale {s.shape} is not one per {SCALE_BLOCK} by {SCALE_BLOCK} block of weight {w.shape}")
    if (s == 255).any() or ((w & 0x7F) == 0x7F).any():
        raise Refusal("an E8M0 scale of 255 or an F8_E4M3 NaN")
    blocks = E4M3[w].reshape(r // SCALE_BLOCK, SCALE_BLOCK, c // SCALE_BLOCK, SCALE_BLOCK)
    return (blocks * E8M0[s][:, None, :, None]).reshape(r, c)


def q8_0_blocks(x):
    """ggml's `quantize_row_q8_0_ref` over f32 blocks [n, 32]: d = amax/127 as f16, q = roundf(x / d), as [n, 34] bytes."""
    amax = np.abs(x).max(axis=1)
    d = amax / np.float32(127)
    inv = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d != 0)
    v = x * inv[:, None]
    a = np.abs(v)
    q = np.floor(a)
    q += (a - q) >= 0.5  # roundf: halves away from zero
    out = np.empty((x.shape[0], 34), np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = np.copysign(q, v).astype(np.int8).view(np.uint8)
    return out


def mxfp4_blocks(codes, scales):
    """The folder's expert matrix, `codes` [R, K/2] (byte i: values 2i low, 2i + 1 high) and `scales` [R, K/32] E8M0, as GGUF
    MXFP4 blocks [R, K/32, 17]: the scale byte, then byte j = value j (low) and value j + 16 (high)."""
    r, half = codes.shape
    nb = scales.shape[1]
    if half != nb * 16:
        raise Refusal(f"codes {codes.shape} and scales {scales.shape} are not 16 code bytes a scale")
    if (scales == 255).any():
        raise Refusal("an E8M0 scale of 255 (code 12 decodes to inf)")
    b = codes.reshape(r, nb, 16)
    out = np.empty((r, nb, 17), np.uint8)
    out[:, :, 0] = scales
    if not MXFP4_NIBBLE_MOVE:
        out[:, :, 1:] = b
        return out
    v = np.empty((r, nb, 32), np.uint8)
    v[:, :, 0::2] = b & 0x0F
    v[:, :, 1::2] = b >> 4
    out[:, :, 1:] = v[:, :, :16] | (v[:, :, 16:] << 4)
    return out


FP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def folder_mxfp4_values(codes, scales):
    """The folder's own reading (inference/convert.py `cast_e2m1fn_to_e4m3fn`): f64 [R, K]."""
    lo, hi = codes & 0x0F, codes >> 4
    v = np.stack([FP4[lo], FP4[hi]], axis=-1).reshape(codes.shape[0], -1)
    return v * np.repeat(E8M0[scales].astype(np.float64), 32, axis=1)


def gguf_mxfp4_values(blocks):
    """ggml's `dequantize_row_mxfp4` over blocks [R, K/32, 17]: f64 [R, K]."""
    kv = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.float64)
    d = np.ldexp(1.0, blocks[:, :, 0].astype(np.int64) - 128)  # E8M0_TO_FP32_HALF, E >= 2; the subnormals are not drawn
    q = blocks[:, :, 1:]
    out = np.concatenate([kv[q & 0x0F], kv[q >> 4]], axis=2) * d[:, :, None]
    return out.reshape(blocks.shape[0], -1)


def q8_0_values(blocks):
    """`blocks` [n, 34] as (f64 values [n, 32], d as f32 [n])."""
    d = blocks[:, :2].copy().view(np.float16).reshape(-1).astype(np.float32)
    q = blocks[:, 2:].view(np.int8).astype(np.float64)
    return q * d[:, None].astype(np.float64), d


# ---------------------------------------------------------------- the plan: gguf tensors from folder tensors

def nbytes(ty, ne):
    n = math.prod(ne)
    bs, ts = R.QUANT[ty]
    if ne[0] % bs:
        raise Refusal(f"rows of {ne[0]} are not whole blocks of {bs}")
    return n // bs * ts


class Tensor:
    def __init__(self, name, ne, ty, kind, src):
        self.name, self.ne, self.ty, self.kind, self.src = name, list(ne), ty, kind, src
        self.nbytes = nbytes(ty, ne)
        self.offset = None


def rev(shape):
    return [int(d) for d in reversed(shape)]


def plan(folder):
    """The draft's tensors in the served file's order, each with its folder source and how it is made; refuses a folder tensor
    that is neither read nor named in SKIPPED."""
    cfg = folder.cfg
    n = cfg["num_nextn_predict_layers"]
    ff, hidden = cfg["moe_intermediate_size"], cfg["hidden_size"]
    experts = cfg["dspark_n_routed_experts"]
    used = set()
    first, last = "mtp.0.", f"mtp.{n - 1}."

    def one(name, to, kind, ty):
        shape = folder.shape(name)
        used.add(name)
        return Tensor(to, rev(shape), ty, kind, name)

    def fp8(name, to):
        s = name[: -len("weight")] + "scale"
        used.add(s)
        t = one(name, to, "fp8", Q8_0)
        t.src = (name, s)
        if folder.dtype(name) != "F8_E4M3" or folder.dtype(s) != "F8_E8M0":
            raise Refusal(f"{name}: {folder.dtype(name)} beside {folder.dtype(s)}, not F8_E4M3 beside F8_E8M0")
        return t

    def plain(name, to, dtype, ty, kind):
        if folder.dtype(name) != dtype:
            raise Refusal(f"{name}: {folder.dtype(name)}, not {dtype}")
        return one(name, to, kind, ty)

    def stack(b, proj, to):
        srcs = []
        for e in range(experts):
            w, s = f"mtp.{b}.ffn.experts.{e}.{proj}.weight", f"mtp.{b}.ffn.experts.{e}.{proj}.scale"
            if (folder.dtype(w), folder.dtype(s)) != ("I8", "F8_E8M0"):
                raise Refusal(f"{w}: {folder.dtype(w)} beside {folder.dtype(s)}, not I8 beside F8_E8M0")
            if folder.shape(w) != folder.shape(f"mtp.{b}.ffn.experts.0.{proj}.weight"):
                raise Refusal(f"{w}: shape {folder.shape(w)} is not expert 0's")
            used.update((w, s))
            srcs.append((w, s))
        rows, half = folder.shape(srcs[0][0])
        return Tensor(f"blk.{b}.{to}.weight", [half * 2, rows, experts], MXFP4, "mxfp4", srcs)

    blocks = {}
    for b in range(n):
        p = f"mtp.{b}."
        blocks[b] = {
            "ffn_gate_exps": stack(b, "w1", "ffn_gate_exps"),
            "ffn_down_exps": stack(b, "w2", "ffn_down_exps"),
            "ffn_up_exps": stack(b, "w3", "ffn_up_exps"),
            "attn_sinks": plain(p + "attn.attn_sink", f"blk.{b}.attn_sinks.weight", "F32", F32, "copy"),
            "attn_kv_a_norm": plain(p + "attn.kv_norm.weight", f"blk.{b}.attn_kv_a_norm.weight", "BF16", F32, "widen"),
            "attn_q_a_norm": plain(p + "attn.q_norm.weight", f"blk.{b}.attn_q_a_norm.weight", "BF16", F32, "widen"),
            "attn_kv": fp8(p + "attn.wkv.weight", f"blk.{b}.attn_kv.weight"),
            "attn_output_a": fp8(p + "attn.wo_a.weight", f"blk.{b}.attn_output_a.weight"),
            "attn_output_b": fp8(p + "attn.wo_b.weight", f"blk.{b}.attn_output_b.weight"),
            "attn_q_a": fp8(p + "attn.wq_a.weight", f"blk.{b}.attn_q_a.weight"),
            "attn_q_b": fp8(p + "attn.wq_b.weight", f"blk.{b}.attn_q_b.weight"),
            "attn_norm": plain(p + "attn_norm.weight", f"blk.{b}.attn_norm.weight", "BF16", F32, "widen"),
            "exp_probs_b": plain(p + "ffn.gate.bias", f"blk.{b}.exp_probs_b.bias", "F32", F32, "copy"),
            "ffn_gate_inp": plain(p + "ffn.gate.weight", f"blk.{b}.ffn_gate_inp.weight", "BF16", BF16, "copy"),
            "ffn_gate_shexp": fp8(p + "ffn.shared_experts.w1.weight", f"blk.{b}.ffn_gate_shexp.weight"),
            "ffn_down_shexp": fp8(p + "ffn.shared_experts.w2.weight", f"blk.{b}.ffn_down_shexp.weight"),
            "ffn_up_shexp": fp8(p + "ffn.shared_experts.w3.weight", f"blk.{b}.ffn_up_shexp.weight"),
            "ffn_norm": plain(p + "ffn_norm.weight", f"blk.{b}.ffn_norm.weight", "BF16", F32, "widen"),
        }
        for h in ("hc_attn_base", "hc_attn_fn", "hc_attn_scale", "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale"):
            blocks[b][h] = plain(p + h, f"blk.{b}.{h}.weight", "F32", F32, "copy")
    model = {
        "fc": fp8(first + "main_proj.weight", "fc.weight"),
        "enc": plain(first + "main_norm.weight", "enc.output_norm.weight", "BF16", F32, "widen"),
        "conf": plain(last + "confidence_head.proj.weight", "conf_proj.weight", "BF16", BF16, "copy"),
        "w1": plain(last + "markov_head.embed.weight", "markov_w1.weight", "BF16", BF16, "copy"),
        "w2": plain(last + "markov_head.head.weight", "markov_w2.weight", "BF16", BF16, "copy"),
        "norm": plain(last + "norm.weight", "output_norm.weight", "BF16", F32, "widen"),
    }
    skipped = [x for x in folder.names if x not in used and any(x.endswith("." + s) for s in SKIPPED)]
    used.update(skipped)
    left = [x for x in folder.names if x not in used]
    if left:
        raise Refusal(f"{len(left)} folder tensors are neither read nor skipped by name, first {left[0]}")
    order = [blocks[b][k] for b in range(n) for k in ("ffn_gate_exps", "ffn_down_exps", "ffn_up_exps")]
    for b in range(n):
        for k, t in blocks[b].items():
            if not k.endswith("_exps"):
                order.append(t)
                if b == 0 and k == "hc_ffn_scale":
                    order += [model["enc"], model["fc"]]
                if b == n - 1 and k == "attn_norm":
                    order.append(model["conf"])
    order += [model["w1"], model["w2"], model["norm"]]
    return order, skipped


# ---------------------------------------------------------------- the header

def brief(v):
    """A value for a log line: a long string as its length and a digest."""
    return v if not isinstance(v, str) or len(v) < 80 else f"<{len(v)} chars, sha256 {hashlib.sha256(v.encode()).hexdigest()[:12]}>"


def decode_kv(t, raw):
    if t in R.SCALAR:
        return struct.unpack(R.SCALAR[t], raw)[0]
    if t == 8:
        (n,) = struct.unpack_from("<Q", raw)
        return raw[8 : 8 + n].decode("utf-8")
    et, n = struct.unpack_from("<IQ", raw)
    if et in R.SCALAR:
        return list(struct.unpack_from("<" + R.SCALAR[et][1:] * n, raw, 12))
    out, pos = [], 12
    for _ in range(n):
        (m,) = struct.unpack_from("<Q", raw, pos)
        out.append(raw[pos + 8 : pos + 8 + m].decode("utf-8"))
        pos += 8 + m
    return out


def encode_kv(t, ref_raw, value):
    """`value` as a GGUF value of type `t`, an array with the element type of `ref_raw`."""
    if t in R.SCALAR:
        return struct.pack(R.SCALAR[t], value)
    if t == 8:
        b = value.encode()
        return struct.pack("<Q", len(b)) + b
    et, _ = struct.unpack_from("<IQ", ref_raw)
    if et not in R.SCALAR:
        raise Refusal("an array of strings is copied, not derived")
    return struct.pack("<IQ", et, len(value)) + struct.pack("<" + R.SCALAR[et][1:] * len(value), *value)


def derived(folder, name):
    """Every key the folder states or fixes, by name: the config's, the chat template file's, the model's name."""
    cfg = folder.cfg
    with open(os.path.join(folder.path, "chat_template.jinja"), encoding="utf-8") as f:
        template = f.read()
    n, nl = cfg["num_nextn_predict_layers"], cfg["num_hidden_layers"]
    rs = cfg["rope_scaling"]
    gating = {"sqrtsoftplus": 4}
    if cfg["scoring_func"] not in gating:
        raise Refusal(f"scoring_func {cfg['scoring_func']!r}: the draft's router is sqrt-softplus")
    ratios = cfg["compress_ratios"][nl : nl + n]
    if len(ratios) != n:
        raise Refusal(f"compress_ratios has {len(cfg['compress_ratios'])} entries, not {nl} + {n}")
    return {
        "dflash.block_count": n,
        "dflash.context_length": cfg["max_position_embeddings"],
        "dflash.embedding_length": cfg["hidden_size"],
        "dflash.attention.head_count": cfg["num_attention_heads"],
        "dflash.attention.head_count_kv": cfg["num_key_value_heads"],
        "dflash.rope.scaling.type": rs["rope_type"],
        "dflash.rope.scaling.factor": float(rs["factor"]),
        "dflash.rope.scaling.original_context_length": rs["original_max_position_embeddings"],
        "dflash.rope.scaling.yarn_beta_fast": float(rs["beta_fast"]),
        "dflash.rope.scaling.yarn_beta_slow": float(rs["beta_slow"]),
        "dflash.rope.freq_base": float(cfg["rope_theta"]),
        "dflash.attention.layer_norm_rms_epsilon": cfg["rms_norm_eps"],
        "dflash.expert_count": cfg["dspark_n_routed_experts"],
        "dflash.expert_used_count": cfg["dspark_num_experts_per_tok"],
        "dflash.expert_gating_func": gating[cfg["scoring_func"]],
        "dflash.attention.key_length": cfg["head_dim"],
        "dflash.attention.value_length": cfg["head_dim"],
        "general.file_type": FTYPE_MXFP4_MOE,
        "dflash.rope.dimension_count": cfg["qk_rope_head_dim"],
        "dflash.attention.q_lora_rank": cfg["q_lora_rank"],
        "dflash.attention.sliding_window": cfg["sliding_window"],
        "dflash.expert_feed_forward_length": cfg["moe_intermediate_size"],
        "dflash.expert_shared_count": cfg["n_shared_experts"],
        "dflash.expert_weights_scale": float(cfg["routed_scaling_factor"]),
        "dflash.expert_weights_norm": bool(cfg["norm_topk_prob"]),
        "dflash.swiglu_clamp_exp": [float(cfg["swiglu_limit"])] * n,
        "dflash.swiglu_clamp_shexp": [float(cfg["swiglu_limit"])] * n,
        "dflash.attention.indexer.head_count": cfg["index_n_heads"],
        "dflash.attention.indexer.key_length": cfg["index_head_dim"],
        "dflash.attention.indexer.top_k": cfg["index_topk"],
        "dflash.attention.output_group_count": cfg["o_groups"],
        "dflash.attention.output_lora_rank": cfg["o_lora_rank"],
        "dflash.attention.compress_ratios": ratios,
        "dflash.attention.compress_rope_freq_base": float(cfg["compress_rope_theta"]),
        "dflash.hyper_connection.count": cfg["hc_mult"],
        "dflash.hyper_connection.sinkhorn_iterations": cfg["hc_sinkhorn_iters"],
        "dflash.hyper_connection.epsilon": cfg["hc_eps"],
        "dflash.hash_layer_count": 0,
        "dflash.block_size": cfg["dspark_block_size"],
        "dflash.target_layers": list(cfg["dspark_target_layer_ids"]),
        "general.quantization_version": QUANT_VERSION,
        "tokenizer.ggml.mask_token_id": cfg["dspark_noise_token_id"],
        "tokenizer.chat_template": template,
        "general.name": name,
    }


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def same(a, b):
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return f32(a) == f32(b)
    return a == b


def build_kvs(folder, ref_path, name):
    """The header's keys in REF's order with REF's types: derived values where the config states them, REF's raw bytes for the
    rest; (kvs, differences)."""
    _, ref_kvs, _, _, _, ref_align = Z.raw_header(ref_path)
    if ref_align != ALIGN:
        raise Refusal(f"{ref_path}: alignment {ref_align}, this tool writes {ALIGN}")
    want = derived(folder, name)
    ref_keys = [k.decode() for k, _, _ in ref_kvs]
    copied = lambda k: k not in want and (k.startswith(("tokenizer.ggml.", "general.")))
    stray = [k for k in ref_keys if k not in want and not copied(k)]
    absent = [k for k in want if k not in ref_keys]
    if stray or absent:
        raise Refusal(f"{ref_path}: keys the config does not derive: {stray}; keys the file lacks: {absent}")
    kvs, diffs = [], []
    for (k, t, raw), name in zip(ref_kvs, ref_keys):
        if name in want:
            new = encode_kv(t, raw, want[name])
            if new != raw:
                diffs.append((name, decode_kv(t, raw), want[name]))
            raw = new
        kvs.append((k, t, raw))
    return kvs, diffs


# ---------------------------------------------------------------- write

def header_bytes(kvs, tensors):
    infos = b""
    off = 0
    for t in tensors:
        off += -off % ALIGN
        t.offset = off
        nb = t.name.encode()
        infos += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t.ne))
        infos += b"".join(struct.pack("<Q", d) for d in t.ne) + struct.pack("<IQ", t.ty, t.offset)
        off += t.nbytes
    head = Z._pack(3, len(tensors), kvs, infos, ALIGN)
    return head, off


def put(fd, off, arr):
    mv = memoryview(np.ascontiguousarray(arr)).cast("B")
    while len(mv):
        n = os.pwrite(fd, mv, off)
        off += n
        mv = mv[n:]


def write_tensor(fd, base, folder, t):
    if t.kind == "copy":
        put(fd, base + t.offset, folder.bytes(t.src))
    elif t.kind == "widen":
        put(fd, base + t.offset, bf16_to_f32(folder.u16(t.src)))
    elif t.kind == "fp8":
        wname, sname = t.src
        w, s = folder.u8(wname), folder.u8(sname)
        step = SCALE_BLOCK * max(1, (1 << 22) // (w.shape[1] * SCALE_BLOCK))
        pos = base + t.offset
        for r in range(0, w.shape[0], step):
            r2 = min(r + step, w.shape[0])
            vals = dequant_fp8(np.asarray(w[r:r2]), np.asarray(s[r // SCALE_BLOCK : r2 // SCALE_BLOCK]))
            blocks = q8_0_blocks(vals.reshape(-1, 32))
            put(fd, pos, blocks)
            pos += blocks.size
    else:
        raise Refusal(f"{t.name}: kind {t.kind}")


def write_experts(fd, base, folder, stacks):
    """Each expert's three matrices read together (the shard holds them side by side), written into the three stacks."""
    n = len(stacks[0].src)
    per = {id(t): t.nbytes // n for t in stacks}
    for e in range(n):
        for t in stacks:
            w, s = t.src[e]
            blocks = mxfp4_blocks(np.asarray(folder.u8(w)), np.asarray(folder.u8(s)))
            put(fd, base + t.offset + e * per[id(t)], blocks)


def write(folder_path, out, ref_path, shards, name):
    t0 = time.time()
    folder = Folder(folder_path, shards)
    order, skipped = plan(folder)
    kvs, diffs = build_kvs(folder, ref_path, name)
    head, data_len = header_bytes(kvs, order)
    say(f"plan: {len(order)} tensors, {len(folder.names)} folder tensors ({len(folder.names) - len(skipped)} read, "
        f"{len(skipped)} skipped: {sorted({n.split('.', 2)[2] for n in skipped})}), header {len(head)} B, data {data_len} B")
    for key, old, new in diffs:
        say(f"kv differs from {os.path.basename(ref_path)}: {key}: {brief(old)} -> {brief(new)}")
    if not diffs:
        say(f"kv: every derived value equals {os.path.basename(ref_path)}'s")
    tmp = out + ".partial"
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, len(head) + data_len)
        put(fd, 0, np.frombuffer(head, np.uint8))
        base = len(head)
        stacks = {}
        for t in order:
            if t.kind == "mxfp4":
                stacks.setdefault(int(t.name.split(".")[1]), []).append(t)
        for b, group in sorted(stacks.items()):
            write_experts(fd, base, folder, group)
            say(f"[{time.time() - t0:6.1f}s] blk.{b} experts: 3 stacks of {group[0].nbytes} B")
        for t in order:
            if t.kind != "mxfp4":
                write_tensor(fd, base, folder, t)
                say(f"[{time.time() - t0:6.1f}s] {t.name} {TYPE_NAME[t.ty]} {t.ne} {t.nbytes} B")
        os.fsync(fd)
    finally:
        os.close(fd)
    os.rename(tmp, out)
    say(f"done {out}: {os.path.getsize(out)} B in {time.time() - t0:.1f} s")


# ---------------------------------------------------------------- verify

def check_tokenizer(path, meta):
    with open(path) as f:
        tj = json.load(f)
    vocab = tj["model"]["vocab"]
    added = tj.get("added_tokens", [])
    tokens = [None] * (max([*vocab.values(), *(a["id"] for a in added)]) + 1)
    for tok, i in vocab.items():
        tokens[i] = tok
    for a in added:
        if tokens[a["id"]] is not None and tokens[a["id"]] != a["content"]:
            return [f"id {a['id']} is {tokens[a['id']]!r} in the vocabulary and {a['content']!r} among the added tokens"], ""
        tokens[a["id"]] = a["content"]
    if None in tokens:
        return [f"id {tokens.index(None)} has no token"], ""
    merges = [m if isinstance(m, str) else " ".join(m) for m in tj["model"]["merges"]]
    problems = []
    if meta["tokenizer.ggml.tokens"] != tokens:
        bad = [i for i, (x, y) in enumerate(zip(meta["tokenizer.ggml.tokens"], tokens)) if x != y]
        problems.append(f"tokens: {len(meta['tokenizer.ggml.tokens'])} against {len(tokens)}, {len(bad)} differ, first ids {bad[:3]}")
    if meta["tokenizer.ggml.merges"] != merges:
        problems.append(f"merges: {len(meta['tokenizer.ggml.merges'])} against {len(merges)}")
    special = {a["id"] for a in added if a.get("special")}
    types = [3 if i in special else 1 for i in range(len(tokens))]
    types_note = "" if meta["tokenizer.ggml.token_type"] == types else (
        f"; token_type differs from special-added=3/else=1 at {sum(x != y for x, y in zip(meta['tokenizer.ggml.token_type'], types))} ids")
    return problems, f"{len(tokens)} tokens, {len(merges)} merges{types_note}"


def verify(folder_path, out, ref_path, shards, name, tokenizer, dump=None):
    folder = Folder(folder_path, shards)
    order, _ = plan(folder)
    meta, tensors, start, size, align = R.header(out)
    ref_meta, ref_tensors, *_ = R.header(ref_path)
    problems = []
    # the header against REF's
    want_kvs, _ = build_kvs(folder, ref_path, name)
    if [(k, t, r) for k, t, r in want_kvs] != Z.raw_header(out)[1]:
        problems.append("the header's keys are not the ones the folder and REF derive now")
    got_kvs = {k.decode(): (t, raw) for k, t, raw in Z.raw_header(out)[1]}
    differing = []
    for k, t, raw in Z.raw_header(ref_path)[1]:
        name = k.decode()
        if name not in got_kvs:
            problems.append(f"key {name} is missing")
        elif got_kvs[name] != (t, raw):
            differing.append(name)
    if len(got_kvs) != len(ref_meta):
        problems.append(f"{len(got_kvs)} keys, REF has {len(ref_meta)}")
    say(f"header: {len(got_kvs)} keys (REF {len(ref_meta)}), same order {[k for k in got_kvs] == [k.decode() for k, _, _ in Z.raw_header(ref_path)[1]]}; "
        f"keys with another value than REF's: {differing or 'none'}")
    for name in differing:
        _, raw = got_kvs[name]
        ref_raw = next(r for k, t, r in Z.raw_header(ref_path)[1] if k.decode() == name)
        t = got_kvs[name][0]
        say(f"  {name}: {brief(decode_kv(t, ref_raw))} -> {brief(decode_kv(t, raw))}")
    ref_t = {n: (ty, d, nbytes_of(ty, d)) for n, ty, d, _ in ref_tensors}
    got_t = {n: (ty, d, nbytes_of(ty, d)) for n, ty, d, _ in tensors}
    if [n for n, *_ in tensors] != [n for n, *_ in ref_tensors]:
        say("tensor order differs from REF's")
    for n in sorted(set(ref_t) | set(got_t)):
        if ref_t.get(n) != got_t.get(n):
            problems.append(f"tensor {n}: {ref_t.get(n)} in REF, {got_t.get(n)} here")
    say(f"tensors: {len(got_t)} (REF {len(ref_t)}), {sum(v[2] for v in got_t.values())} B (REF {sum(v[2] for v in ref_t.values())} B); "
        f"differences from REF's name, dims, type or size: {sum(ref_t.get(n) != got_t.get(n) for n in set(ref_t) | set(got_t))}")
    if dump:
        with open(dump, "w") as f:
            for k, (t, raw) in got_kvs.items():
                v = decode_kv(t, raw)
                f.write(f"{k} = {brief(repr(v)) if not isinstance(v, list) or len(v) <= 8 else f'[..] (len {len(v)})'}\n")
            f.write("=== tensors (name, ne, type, bytes) ===\n")
            for n, ty, d, _ in tensors:
                f.write(f"{n:<40} {d} {TYPE_NAME[ty]:<6} {nbytes_of(ty, d)}\n")
    # tokenizer
    full = {k: decode_kv(*got_kvs[k]) for k in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type")}
    p, note = check_tokenizer(tokenizer or os.path.join(folder_path, "tokenizer.json"), full)
    problems += p
    say(f"tokenizer.json: {note}; mismatches: {p or 'none'}")
    # tensor bytes
    buf = np.memmap(out, mode="r", dtype=np.uint8)
    by_name = {n: (ty, d, off) for n, ty, d, off in tensors}
    stats = {"copy": 0, "widen": 0, "fp8": 0, "mxfp4": 0}
    worst = 0.0
    for t in order:
        ty, d, off = by_name[t.name]
        a = start + off
        data = buf[a : a + nbytes_of(ty, d)]
        if t.kind == "copy":
            ok = bytes(data) == bytes(folder.bytes(t.src))
            if not ok:
                problems.append(f"{t.name}: bytes differ from {t.src}")
        elif t.kind == "widen":
            ok = np.array_equal(data.view("<u4"), folder.u16(t.src).astype(np.uint32).reshape(-1) << 16)
            if not ok:
                problems.append(f"{t.name}: not the widened {t.src}")
        elif t.kind == "fp8":
            w, s = folder.u8(t.src[0]), folder.u8(t.src[1])
            cols = w.shape[1]
            rows = sorted({0, 1, 31, 32, w.shape[0] // 2, w.shape[0] - 33, w.shape[0] - 1})
            blocks = np.asarray(data).reshape(w.shape[0], cols // 32, 34)
            for r in rows:
                have, dd = q8_0_values(blocks[r])
                sc = np.repeat(E8M0[np.asarray(s[r // 32])].astype(np.float64), 32)
                want_row = (E4M3[np.asarray(w[r])].astype(np.float64) * sc).reshape(-1, 32)
                amax = np.abs(want_row).max(axis=1)
                dwant = (amax / 127).astype(np.float32).astype(np.float64)
                bound = 0.5 * dwant + 127 * np.abs(dd.astype(np.float64) - dwant) + 1e-30
                err = np.abs(have - want_row)
                worst = max(worst, float((err / bound[:, None]).max()))
                if (err > bound[:, None] * (1 + 1e-6)).any():
                    problems.append(f"{t.name} row {r}: a value is farther than d/2 + the f16 rounding of d from the folder's")
        else:
            n_exp = len(t.src)
            per = t.nbytes // n_exp
            for e in sorted({0, 77, n_exp - 1}):
                w, s = np.asarray(folder.u8(t.src[e][0])), np.asarray(folder.u8(t.src[e][1]))
                blk = np.asarray(data[e * per : (e + 1) * per]).reshape(w.shape[0], -1, 17)
                have = gguf_mxfp4_values(blk)
                want_v = folder_mxfp4_values(w, s)
                if not np.array_equal(have, want_v) or not np.array_equal(blk[:, :, 0], s):
                    problems.append(f"{t.name} expert {e}: values or scale bytes differ from the folder's")
        stats[t.kind] += 1
    say(f"bytes: copy {stats['copy']}, widen {stats['widen']}, fp8 {stats['fp8']} (worst row value at {worst:.3f} of its bound), "
        f"mxfp4 {stats['mxfp4']} stacks (experts 0, 77, last, every row)")
    if problems:
        for p in problems[:20]:
            say(f"verify: {p}")
        raise Refusal(f"{len(problems)} problem(s)")
    say("verify: ok")


def nbytes_of(ty, d):
    return nbytes(ty, d)


# ---------------------------------------------------------------- the self-test

def self_test():
    fails = []

    def check(name, cond):
        say(f"  {'ok  ' if cond else 'FAIL'} {name}")
        if not cond:
            fails.append(name)

    rng = np.random.default_rng(7)
    # the fp8 value table against a per-code decode written the other way round
    def e4m3(b):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        if e == 15 and m == 7:
            return math.nan
        return (-1) ** s * (m / 8 * 2.0**-6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))

    check("F8_E4M3 table: 254 values and the two NaNs", all(
        (math.isnan(e4m3(b)) and math.isnan(float(E4M3[b]))) or e4m3(b) == float(E4M3[b]) for b in range(256)))
    check("E8M0 table: 2^(E-127), 255 NaN", all(float(E8M0[e]) == 2.0 ** (e - 127) for e in range(255)) and math.isnan(float(E8M0[255])))
    # dequant_fp8: one scale per 32 by 32 block
    w = rng.integers(0, 256, (64, 96), dtype=np.uint8)
    w = np.where((w & 0x7F) == 0x7F, 0x38, w).astype(np.uint8)
    s = rng.integers(120, 135, (2, 3), dtype=np.uint8)
    try:
        got = dequant_fp8(w, s)
    except Refusal:
        got = None
    want = np.array([[e4m3(int(w[r, c])) * 2.0 ** (int(s[r // 32, c // 32]) - 127) for c in range(96)] for r in range(64)])
    check("dequant_fp8: each value is its code times its 32x32 block's scale", got is not None and np.array_equal(got.astype(np.float64), want))
    try:
        dequant_fp8(w, s[:, :2])
        refused = False
    except Refusal:
        refused = True
    check("dequant_fp8 refuses a scale table that is not 32 by 32 blocks", refused)
    # q8_0 blocks against ggml's reference written per element
    x = (rng.standard_normal((50, 32)) * rng.choice([1e-3, 1.0, 40.0], (50, 1))).astype(np.float32)
    x[0] = 0
    x[1] = np.arange(-16, 16) * np.float32(0.5)
    x[2] = np.float32(127) * np.float32(0.25) * np.array([1, -1] * 16, np.float32)
    blocks = q8_0_blocks(x)
    ok = True
    for i in range(50):
        amax = max(abs(float(v)) for v in x[i])
        d = np.float32(amax) / np.float32(127)
        idv = np.float32(1) / d if d != 0 else np.float32(0)
        q = []
        for v in x[i]:
            y = float(np.float32(v) * idv)
            f = math.floor(abs(y))
            q.append(int(math.copysign(f + (1 if abs(y) - f >= 0.5 else 0), y)))
        ok &= bytes(blocks[i, :2]) == np.float16(d).tobytes() and list(blocks[i, 2:].view(np.int8)) == q
    check("q8_0_blocks equals ggml's quantize_row_q8_0_ref (f16 d, roundf) on 50 blocks, a zero block and the ties", ok)
    # mxfp4: ggml's decode of the moved blocks equals the folder's own decode of the pairs
    codes = rng.integers(0, 256, (7, 64), dtype=np.uint8)
    scales = rng.integers(110, 140, (7, 4), dtype=np.uint8)
    moved = mxfp4_blocks(codes, scales)
    check("mxfp4_blocks: block shape [R, K/32, 17] with the scale byte first", moved.shape == (7, 4, 17) and np.array_equal(moved[:, :, 0], scales))
    check("mxfp4_blocks: ggml's decode of every block equals the folder's decode of every pair",
          np.array_equal(gguf_mxfp4_values(moved), folder_mxfp4_values(codes, scales)))
    codes_one = np.zeros((1, 16), np.uint8)
    codes_one[0, 0] = 0x21  # values 0 and 1 are codes 1 (0.5) and 2 (1.0)
    one = mxfp4_blocks(codes_one, np.array([[127]], np.uint8))
    vals = gguf_mxfp4_values(one)[0]
    check("mxfp4_blocks: codes 1 and 2 of one byte land at values 0 and 1 (low nibble first)", vals[0] == 0.5 and vals[1] == 1.0 and not vals[2:].any())
    try:
        mxfp4_blocks(codes[:, :16], np.full((7, 1), 255, np.uint8))
        refused = False
    except Refusal:
        refused = True
    check("mxfp4_blocks refuses an E8M0 scale of 255", refused)
    # a header and a tensor table through the repo's own parser
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        ts = [Tensor("a.weight", [64, 3], Q8_0, "fp8", None), Tensor("b.weight", [96], F32, "copy", None),
              Tensor("c.weight", [64, 2, 2], MXFP4, "mxfp4", None)]
        kv = [(b"general.architecture", 8, encode_kv(8, b"", "dflash")), (b"x.f", 6, encode_kv(6, b"", 1e-20)),
              (b"x.b", 7, encode_kv(7, b"", True)), (b"x.l", 9, struct.pack("<IQ", 4, 0))]
        kv[3] = (b"x.l", 9, encode_kv(9, struct.pack("<IQ", 4, 0), [37, 38, 39]))
        head, total = header_bytes(kv, ts)
        p = os.path.join(d, "t.gguf")
        with open(p, "wb") as f:
            f.write(head + b"\0" * total)
        meta, tensors, start, size, align = R.header(p)
        check("header_bytes: the repo's parser reads the keys, dims, types and offsets back, 32-aligned",
              meta["x.l"] is None and meta["x.b"] is True and abs(meta["x.f"] - f32(1e-20)) < 1e-30 and start == len(head)
              and [(n, ty, dm, off) for n, ty, dm, off in tensors] == [(t.name, t.ty, t.ne, t.offset) for t in ts]
              and all(t.offset % 32 == 0 for t in ts) and size == len(head) + total)
        check("encode_kv: an array keeps REF's element type and decodes back", decode_kv(9, kv[3][2]) == [37, 38, 39])
    check("same(): f32 values compare as f32", same(1e-20, f32(1e-20)) and not same(1.0, 1.0000001))
    if fails:
        say(f"self-test: {len(fails)} FAILED")
        return 1
    say("self-test: ok")
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    for name in ("write", "verify"):
        s = sub.add_parser(name)
        s.add_argument("folder")
        s.add_argument("out")
        s.add_argument("--kv-from", required=True)
        s.add_argument("--shards", type=lambda v: [int(x) for x in v.split(",")], help="the shard numbers holding mtp.* (default: the index names them)")
        s.add_argument("--name", default=DEFAULT_NAME)
        if name == "verify":
            s.add_argument("--dump")
            s.add_argument("--tokenizer", help="a tokenizer.json other than the folder's")
    a = ap.parse_args(argv)
    try:
        if a.self_test:
            return self_test()
        if a.cmd == "write":
            write(a.folder, a.out, a.kv_from, a.shards, a.name)
        elif a.cmd == "verify":
            verify(a.folder, a.out, a.kv_from, a.shards, a.name, a.tokenizer, a.dump)
        else:
            ap.print_usage()
            return 64
    except (Refusal, R.Refusal) as e:
        print(f"dspark-from-folder: {e}", file=sys.stderr)
        return 65
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
