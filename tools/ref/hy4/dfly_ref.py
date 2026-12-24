#!/usr/bin/env python3
"""The host reference of Hy4.1-flash's DFly2.1 block draft: one block from given cache rows, lists and
hidden row to its logits, ids and confidences, in f64.

    python3 -I tools/ref/hy4/dfly_ref.py fixture OUT        the seeded cut (`just dump-ref-hy4-dfly`)
    python3 -I tools/ref/hy4/dfly_ref.py real OUT DRAFT     the released draft folder's stages on a seeded
                                                            target (`just dump-ref-hy4-dfly-real`)

Written from the definition in SGLang (Apache-2.0, https://github.com/sgl-project/sglang): its
`srt/models/hunyuan_v4_dfly.py`, `srt/models/hunyuan_v4_flash_dfly.py`, `srt/speculative/dfly_utils.py`
and `srt/speculative/dfly_worker_v2.py` with PR 61121, which adds Hy4.1's form (the fuse012 gates, the
logit correction, the confidence head with it, the causal block, the norm after the output projection).
No code of it is copied; the tensor names are the released file's.

A block of `m` rows (the config's block less the anchor's own slot) after the token `last` at row `pos`
of the target's store, rotated from `turn`:

    f      = eh_proj [enorm(E[last]) | hnorm(output_norm(hidden))]
    x      = [E[last], E[mask], ...];  x[0] += gate * f;  x[1] += gate1 * f;  x[2] += gate2 * f
    a layer over target layer L:
      n    = input_layernorm(x)
      q    = q_b q_a_layernorm(q_a n), a head [nope | rope], rope turned at the row's position
      kv   = kv_a n = [latent | k_rope]; the store's row is [turned k_rope | kv_a_layernorm(latent)], f16
      keys = L's list at its last kept row, then the block's rows up to the row's own
      w    = softmax([(q_nope K_b latent + q_rope k_rope) / sqrt(nope + rope) ..., sink])
      a    = post_proj_norm(o_proj (V_b (w latent) * sigmoid(linear_gate n)))
      x   += a;  x += down(silu(gate n') * up n'),  n' = post_attention_layernorm(x)
    h      = final_norm(x);  logits = output h
    id_c = argmax logits_c;  then PASSES times, every c from the ids of the pass before (id_-1 = last):
      z    = [hidden_norm(h_c) | embed_norm(E[id_(c-1)])]
      low  = slot_scale[c] * down_proj(silu(gate_proj z) * up_proj z)
      id_c = argmax (logits_c + out_proj low);  conf_c = sigmoid(w [h_c | low] + b)

The definition's loop takes c after c, each from the id just corrected; after n passes the ids of rows
0 .. n-1 are that loop's, and so is every later one whose id before it no longer moves. A set holds both:
the passes' stages and the loop's ids (`loop_ids`).

The fixture's matrices are the values of the format the card holds each in ([`FOUR`]: NVFP4, the rest
Q8_0): of NVFP4, E2M1 codes with a six in every block of 16 under E4M3 scales, the largest of them the
greatest, times one power of two; of Q8_0, integers of at most 127 times one power of two with a 127 in
every block of 32. So the card's quantizer gives them back whole and a gate's band is the kernels' own
arithmetic (the columns' rounding to BF16, the f16 rows'), not the weight format's. The released weights
are not of that form, so that set runs the block twice: on the weights rounded as the card holds them
([`rounded`], case `released_card`), which a gate's band is against, and on the file's own (case
`released`), whose distance from the first is the format's cost. Its target's embedding and output rows
are integers of a hash of their place ([`seeded_rows`]), which a gate makes again, so the set holds the
stages alone.
"""

import functools
import hashlib
import json
import math
import os
import struct
import sys

import numpy as np

PRE = "model.dfly_layers."
LATENT, ROPE = 512, 64
# The correction's passes (`bloomery_gpu::dspark::correction::PASSES`).
PASSES = 3


# --- files ---------------------------------------------------------------------------------------------

DTYPES = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "U32": "<u4", "I64": "<i8"}


def write_safetensors(path, tensors):
    """`tensors`: name -> (dtype name, array); a BF16 array holds the bits."""
    head, at, blobs = {}, 0, []
    for name, (dtype, a) in tensors.items():
        b = np.ascontiguousarray(a).astype(DTYPES[dtype]).tobytes()
        head[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [at, at + len(b)]}
        at += len(b)
        blobs.append(b)
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for b in blobs:
            f.write(b)


def bf16_bits(a):
    """The BF16 bits of values BF16 holds exactly; any other value is refused."""
    bits = np.asarray(a, dtype="<f4").view("<u4")
    if np.any(bits & 0xFFFF):
        raise SystemExit("dfly_ref.py: a value BF16 does not hold")
    return (bits >> 16).astype("<u2")


def bf16_values(bits):
    return (np.asarray(bits).astype("<u4") << 16).view("<f4").astype(np.float64)


class Safetensors:
    def __init__(self, path):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.head = json.loads(f.read(n))
        self.head.pop("__metadata__", None)
        self.map = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)

    def bf16(self, name):
        e = self.head[name]
        if e["dtype"] != "BF16":
            raise SystemExit(f"dfly_ref.py: {name} is {e['dtype']}, not BF16")
        a, b = e["data_offsets"]
        return bf16_values(self.map[a:b].view("<u2").reshape(e["shape"]))


# --- the block -----------------------------------------------------------------------------------------


def rms(x, gain, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * gain


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def turn_rows(x, at, base):
    """Rows of ROPE values, pairs (2i, 2i + 1) turned by at * base^(-2i / ROPE); `at` broadcasts."""
    th = np.asarray(at, dtype=np.float64)[..., None] * base ** (-np.arange(0, ROPE, 2) / ROPE)
    c, s = np.cos(th), np.sin(th)
    a, b = x[..., 0::2], x[..., 1::2]
    y = np.empty_like(x)
    y[..., 0::2] = a * c - b * s
    y[..., 1::2] = a * s + b * c
    return y


def block(cfg, w, target, case, near=lambda a: a):
    """The block's stages (module doc) as a dict of f64 arrays, `ids` as integers; `near` rounds the
    columns of the matrices of [`FOUR`] and of the output ([`noise`])."""
    t = cfg["text_config"]
    h, heads = t["hidden_size"], t["num_attention_heads"]
    nope, head_v = t["qk_nope_head_dim"], t["v_head_dim"]
    m = cfg["dfly_block_size"] - 1
    eps = cfg["dfly_rms_norm_eps"]
    base = t["rope_parameters"]["deepseek_sparse_attention"]["rope_theta"]
    scale = 1.0 / math.sqrt(nope + ROPE)
    embed = target["embed"]
    last, pos, turn = case["last"], case["pos"], case["turn"]
    p = lambda name: w(PRE + name)

    hid = rms(case["hidden"], target["norm"], target["eps"])
    z = np.concatenate([
        rms(embed(last), p("mtp_fusion.enorm.weight"), eps),
        rms(hid, p("mtp_fusion.hnorm.weight"), eps),
    ])
    f = p("mtp_fusion.eh_proj.weight") @ z
    x = np.stack([embed(last)] + [embed(cfg["dfly_mask_token_id"])] * (m - 1))
    for r, g in enumerate(["gate", "gate1", "gate2"]):
        x[r] += p("mtp_fusion." + g) * f
    out = {"fused": x.copy(), "attn": [], "layers": []}

    at = turn + np.arange(m)
    for i in range(cfg["dfly_num_hidden_layers"]):
        q_ = lambda name: p(f"{i}.self_attn.{name}")
        n = rms(x, p(f"{i}.input_layernorm.weight"), eps)
        n4 = near(n)
        q = rms(n4 @ q_("q_a_proj.weight").T, q_("q_a_layernorm.weight"), eps)
        q = near(q) @ q_("q_b_proj.weight").T
        q = q.reshape(m, heads, nope + ROPE)
        q_rope = turn_rows(q[..., nope:], at[:, None], base)
        kv = n4 @ q_("kv_a_proj_with_mqa.weight").T
        own = np.concatenate([
            turn_rows(kv[:, LATENT:], at, base),
            rms(kv[:, :LATENT], q_("kv_a_layernorm.weight"), eps),
        ], axis=1).astype(np.float16).astype(np.float64)
        b = q_("kv_b_proj.weight").reshape(heads, nope + head_v, LATENT)
        k_b, v_b = b[:, :nope], b[:, nope:]
        sinks = q_("learnable_sink_param")
        gate = sigmoid(n4 @ q_("linear_gate.weight").T)
        q_lat = np.einsum("mhk,hkl->mhl", q[..., :nope], k_b)
        vals = np.empty((m, heads, head_v))
        for j in range(m):
            rows = np.concatenate([case["store"][i][case["lists"][i]], own[: j + 1]])
            logit = scale * (q_rope[j] @ rows[:, :ROPE].T + q_lat[j] @ rows[:, ROPE:].T)
            logit = np.concatenate([logit, sinks[:, None]], axis=1)
            s = np.exp(logit - logit.max(axis=1, keepdims=True))
            s /= s.sum(axis=1, keepdims=True)
            vals[j] = np.einsum("hvl,hl->hv", v_b, s[:, :-1] @ rows[:, ROPE:])
        a = near(vals.reshape(m, -1) * gate) @ q_("o_proj.weight").T
        a = rms(a, q_("post_proj_norm.weight"), eps)
        out["attn"].append(a)
        x = x + a
        n = near(rms(x, p(f"{i}.post_attention_layernorm.weight"), eps))
        g, u = n @ p(f"{i}.mlp.gate_proj.weight").T, n @ p(f"{i}.mlp.up_proj.weight").T
        x = x + near(silu(g) * u) @ p(f"{i}.mlp.down_proj.weight").T
        out["layers"].append(x)

    hn = rms(x, p("final_norm.weight"), eps)
    logits = near(hn) @ target["output"].T
    out["normed"], out["base"] = hn, logits.copy()
    lc = {k: p(f"logit_correction.{k}") for k in (
        "hidden_norm.weight", "embed_norm.weight", "gate_proj.weight", "up_proj.weight",
        "down_proj.weight", "out_proj.weight", "slot_scale")}
    cw, cb = p("confidence_head.proj.weight")[0], p("confidence_head.proj.bias")[0]

    def row(c, prev):
        z = near(np.concatenate([
            rms(hn[c], lc["hidden_norm.weight"], eps),
            rms(embed(prev), lc["embed_norm.weight"], eps),
        ]))
        low = lc["down_proj.weight"] @ (silu(lc["gate_proj.weight"] @ z) * (lc["up_proj.weight"] @ z))
        low = low * lc["slot_scale"][c]
        return low, out["base"][c] + lc["out_proj.weight"] @ near(low)

    lead = lambda v: float(np.diff(np.partition(v, -2)[-2:])[0])
    loop, prev = [], last
    for c in range(m):
        prev = int(np.argmax(row(c, prev)[1]))
        loop.append(prev)
    margin = [lead(v) for v in out["base"]]
    ids = [int(i) for i in np.argmax(out["base"], axis=1)]
    for _ in range(min(PASSES, m)):
        before = ids
        lows, logits = map(np.stack, zip(*(row(c, p_) for c, p_ in enumerate([last] + ids[:-1]))))
        ids = [int(i) for i in np.argmax(logits, axis=1)]
        margin += [lead(v) for v in logits]
    conf = [sigmoid(cw @ np.concatenate([hn[c], lows[c]]) + cb) for c in range(m)]
    out.update(logits=logits, low=lows, conf=np.array(conf), ids=ids, before=before, loop_ids=loop, margin=margin)
    out["attn"], out["layers"] = np.stack(out["attn"]), np.stack(out["layers"])
    return out


def noise(cfg, w, target, case, out):
    """What the card's BF16 columns do to a logit of the block `out`: the rms of what rounding them moves.
    The rounding itself is not reproducible: a difference d before it, such as the f16 query rows', moves
    a value by a whole step in d / step of the cases, so two roundings of nearly one row differ by as
    much as either does from the row. A set therefore holds the block with whole columns."""
    return float(np.sqrt(np.mean((block(cfg, w, target, case, bf16_near)["base"] - out["base"]) ** 2)))


def settled(out, sigma):
    """Whether no id of the block turns on the card's rounding: every leading logit of the base and of the
    passes is ahead by three deviations of a difference of two logits that each move by `sigma`."""
    return min(out["margin"]) >= 3 * math.sqrt(2) * sigma


# --- cases ---------------------------------------------------------------------------------------------


def make_case(rng, layers, h, vocab, top_k, rows, src_rows, src, pos, turn, last):
    """A target's side of a block: `store` its cache rows (f16; rows no list names and rows at or past
    `pos` are NaN), `lists` each layer's live list at its last kept row, `all_lists`/`counts` the
    target's lists of its whole last pass, `hiddens` that pass's hidden rows."""
    store = np.full((layers, rows, ROPE + LATENT), np.nan)
    lists, all_lists = [], np.zeros((layers, src_rows, top_k), dtype=np.uint32)
    counts = np.zeros((layers, src_rows), dtype=np.uint32)
    for i in range(layers):
        n = min(pos, top_k)
        live = np.sort(rng.permutation(pos - 1)[: n - 1]).tolist() + [pos - 1]
        store[i, live] = rng.standard_normal((n, ROPE + LATENT)).astype(np.float16)
        for r in range(src_rows):
            # A row that is not the last kept one: a shorter list of the same live rows, reversed.
            row = live if r == src else live[::-1][: n // 2 + r]
            all_lists[i, r, : len(row)] = row
            counts[i, r] = len(row)
        lists.append(live)
    hiddens = rng.standard_normal((src_rows, h)).astype(np.float32).astype(np.float64) * 2.5
    hiddens = hiddens.astype(np.float32).astype(np.float64)
    return dict(store=store, lists=lists, all_lists=all_lists, counts=counts, hiddens=hiddens,
                hidden=hiddens[src], src=src, pos=pos, turn=turn, last=last)


def put_case(tensors, name, case, out):
    f32 = lambda a: ("F32", np.asarray(a, dtype=np.float32))
    u32 = lambda a: ("U32", np.asarray(a, dtype=np.uint32))
    tensors[name + ".seat"] = u32([case["pos"], case["turn"], case["src"], case["last"]])
    tensors[name + ".store"] = ("F16", case["store"].astype(np.float16))
    tensors[name + ".lists"] = u32(case["all_lists"])
    tensors[name + ".counts"] = u32(case["counts"])
    tensors[name + ".hidden"] = f32(case["hiddens"])
    tensors[name + ".ids"] = u32(out["ids"])
    tensors[name + ".loop_ids"] = u32(out["loop_ids"])
    for k in ("fused", "attn", "layers", "normed", "base", "low", "logits", "conf"):
        tensors[f"{name}.{k}"] = f32(out[k])


def report(name, out):
    print(f"{name}: ids {out['ids']} (row after row {out['loop_ids']}) least margin {min(out['margin']):.3f} "
          f"conf {[round(float(v), 3) for v in out['conf']]}")


# --- the fixture ---------------------------------------------------------------------------------------

SEED = 0x4879343144666C8C
VOCAB, MASK, TOP_K, ROWS = 2048, 2001, 64, 256


def fixture_config():
    layers = [25, 29, 33, 37, 41]
    return {
        "model_type": "hy_v4_flash",
        "dfly_attn_post_proj_norm": True,
        "dfly_target_index_layer": layers,
        "dfly_mask_token_id": MASK,
        "dfly_context_local_window": None,
        "dfly_sample_from_anchor": True,
        "dfly_confidence_head_with_lc": True,
        "dfly_logit_correction_rank": 128,
        "dfly_enable_logit_correction": True,
        "dfly_logit_correction_intermediate_size": 320,
        "dfly_num_hidden_layers": 5,
        "dfly_enable_confidence_head": True,
        "dfly_rms_norm_eps": 1e-05,
        "dfly_has_own_lm_head": False,
        "dfly_target_kv_layers": layers,
        "dfly_mlp_type": "dense",
        "dfly_attn_causal": True,
        "dfly_enable_hidden_correction": False,
        "dfly_logit_correction_num_slots": 7,
        "dfly_mtp_fusion": "fuse012",
        "dfly_target_index_topk": TOP_K,
        "dfly_enable_ihc": False,
        "dfly_intermediate_size": 512,
        "dfly_block_size": 8,
        "text_config": {
            "hidden_size": 256,
            "vocab_size": VOCAB,
            "q_lora_rank": 128,
            "kv_lora_rank": LATENT,
            "qk_rope_head_dim": ROPE,
            "qk_nope_head_dim": 192,
            "v_head_dim": 256,
            "num_attention_heads": 16,
            "rope_parameters": {"deepseek_sparse_attention": {"rope_theta": 10000000, "rope_type": "default"}},
        },
    }


def matrix(rng, rows, k, unit=1.0):
    """`rows` x `k` integers times a power of two (module doc) whose product with a row of unit RMS has
    an RMS near `unit`."""
    q = rng.integers(-127, 128, size=(rows, k)).astype(np.float64)
    peak = rng.integers(0, 32, size=(rows, k // 32)) + np.arange(0, k, 32)
    np.put_along_axis(q, peak, np.where(rng.random((rows, k // 32)) < 0.5, 127.0, -127.0), axis=1)
    return q * 2.0 ** -round(math.log2(73.0 * math.sqrt(k) / unit))


# The matrices the card holds in NVFP4; the others are Q8_0.
FOUR = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa",
        "linear_gate", "o_proj", "logit_correction.gate_proj", "logit_correction.up_proj",
        "logit_correction.out_proj")
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
# E4M3's positive values, byte 0 to 0x7E.
E4M3 = np.array([(b & 7) / 512 if b < 8 else (8 + (b & 7)) * 2.0 ** ((b >> 3) - 10) for b in range(0x7F)])


def matrix4(rng, rows, k, unit=1.0):
    """[`matrix`] of NVFP4's values (module doc): a six in every block of 16, its scale 64 to 448, the
    first block's 448."""
    q = E2M1[rng.integers(0, 8, size=(rows, k))]
    np.put_along_axis(q, rng.integers(0, 16, size=(rows, k // 16)) + np.arange(0, k, 16), 6.0, axis=1)
    q *= np.where(rng.random((rows, k)) < 0.5, 1.0, -1.0)
    scale = E4M3[rng.integers(0x68, 0x7F, size=(rows, k // 16))]
    scale[0, 0] = E4M3[-1]
    return q * np.repeat(scale, 16, axis=1) * 2.0 ** -round(math.log2(710.0 * math.sqrt(k) / unit))


def gain(rng, n, lo=0.5, hi=1.5):
    return bf16_round(rng.uniform(lo, hi, size=n))


def bf16_round(a):
    """The nearest BF16 values below in magnitude."""
    bits = np.asarray(a, dtype="<f4").view("<u4") & 0xFFFF0000
    return bits.view("<f4").astype(np.float64)


def bf16_near(a):
    """The nearest BF16 values, ties to even: a column of the card's four-bit product (`w4a16`)."""
    bits = np.asarray(a, dtype="<f4").view("<u4").astype("<u8")
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.astype("<u4").view("<f4").astype(np.float64)


def fixture_weights(rng, cfg):
    t = cfg["text_config"]
    h, heads, lora = t["hidden_size"], t["num_attention_heads"], t["q_lora_rank"]
    nope, head_v, vocab = t["qk_nope_head_dim"], t["v_head_dim"], t["vocab_size"]
    ff, m = cfg["dfly_intermediate_size"], cfg["dfly_block_size"] - 1
    rank, inter = cfg["dfly_logit_correction_rank"], cfg["dfly_logit_correction_intermediate_size"]
    w = {}
    for i in range(cfg["dfly_num_hidden_layers"]):
        a = f"{i}.self_attn."
        w[f"{i}.input_layernorm.weight"] = gain(rng, h)
        w[f"{i}.post_attention_layernorm.weight"] = gain(rng, h)
        w[f"{i}.mlp.gate_proj.weight"] = matrix4(rng, ff, h)
        w[f"{i}.mlp.up_proj.weight"] = matrix4(rng, ff, h)
        w[f"{i}.mlp.down_proj.weight"] = matrix4(rng, h, ff)
        w[a + "q_a_proj.weight"] = matrix4(rng, lora, h)
        w[a + "q_a_layernorm.weight"] = gain(rng, lora)
        w[a + "q_b_proj.weight"] = matrix4(rng, heads * (nope + ROPE), lora)
        w[a + "kv_a_proj_with_mqa.weight"] = matrix4(rng, LATENT + ROPE, h)
        w[a + "kv_a_layernorm.weight"] = gain(rng, LATENT)
        # The card reads the key part turned: its blocks run along a head's key values.
        k_b = matrix(rng, heads * LATENT, nope).reshape(heads, LATENT, nope).transpose(0, 2, 1)
        v_b = matrix(rng, heads * head_v, LATENT).reshape(heads, head_v, LATENT)
        w[a + "kv_b_proj.weight"] = np.concatenate([k_b, v_b], axis=1).reshape(-1, LATENT)
        w[a + "linear_gate.weight"] = matrix4(rng, heads * head_v, h)
        w[a + "o_proj.weight"] = matrix4(rng, h, heads * head_v)
        w[a + "post_proj_norm.weight"] = gain(rng, h)
        w[a + "learnable_sink_param"] = gain(rng, heads, -2.0, 4.0)
    w["final_norm.weight"] = gain(rng, h)
    w["mtp_fusion.enorm.weight"] = gain(rng, h)
    w["mtp_fusion.hnorm.weight"] = gain(rng, h)
    w["mtp_fusion.eh_proj.weight"] = np.concatenate([matrix(rng, h, h), matrix(rng, h, h)], axis=1)
    for g in ("gate", "gate1", "gate2"):
        w["mtp_fusion." + g] = gain(rng, h, -1.0, 1.0)
    lc = "logit_correction."
    w[lc + "hidden_norm.weight"] = gain(rng, h)
    w[lc + "embed_norm.weight"] = gain(rng, h)
    w[lc + "gate_proj.weight"] = np.concatenate([matrix4(rng, inter, h), matrix4(rng, inter, h)], axis=1)
    w[lc + "up_proj.weight"] = np.concatenate([matrix4(rng, inter, h), matrix4(rng, inter, h)], axis=1)
    w[lc + "down_proj.weight"] = matrix(rng, rank, inter)
    w[lc + "out_proj.weight"] = matrix4(rng, vocab, rank)
    w[lc + "slot_scale"] = bf16_round([1.0, 1.375, 0.625, 1.5, 0.875, 1.25, 0.75])[:m]
    w["confidence_head.proj.weight"] = gain(rng, h + rank, -0.125, 0.125)[None, :]
    w["confidence_head.proj.bias"] = np.array([0.375])
    return {PRE + k: v for k, v in w.items()}


def fixture(out_dir):
    cfg = fixture_config()
    t = cfg["text_config"]
    h = t["hidden_size"]
    rng = np.random.default_rng(SEED)
    w = fixture_weights(rng, cfg)
    e, output, norm = matrix(rng, VOCAB, h) * 32.0, matrix4(rng, VOCAB, h, 2.0), gain(rng, h)
    target = dict(embed=lambda i: e[i], output=output, norm=norm, eps=1e-05)
    tensors, moved = {}, 0
    # A short history in full, the list wider than it; a long one through a full list, read from the
    # middle row of three, with an image's rows folded before it.
    for name, at in (("short", (1, 0, 40, 40, 77)), ("long", (3, 1, 200, 163, 1290))):
        case = make_case(rng, 5, h, VOCAB, TOP_K, ROWS, *at)
        out = block(cfg, lambda n: w[n], target, case)
        report(name, out)
        if not settled(out, noise(cfg, lambda n: w[n], target, case, out)):
            raise SystemExit(f"dfly_ref.py: {name}: an id turns on the card's rounding: another seed")
        moved += out["ids"] != out["before"]
        put_case(tensors, name, case, out)
    if not moved:
        raise SystemExit("dfly_ref.py: the last pass moves no id, so none of the ids shows it: another seed")
    os.makedirs(out_dir)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    write_safetensors(os.path.join(out_dir, "model.safetensors"),
                      {k: ("BF16", bf16_bits(v)) for k, v in w.items()})
    write_safetensors(os.path.join(out_dir, "target.safetensors"), {
        "token_embd.weight": ("BF16", bf16_bits(e)),
        "output.weight": ("BF16", bf16_bits(output)),
        "output_norm.weight": ("F32", norm),
    })
    write_safetensors(os.path.join(out_dir, "cases.safetensors"), tensors)
    close(out_dir, "(seeded cut of Hy4.1-flash-DFly2.1)")


# --- the released draft --------------------------------------------------------------------------------

M64 = (1 << 64) - 1


def seeded_rows(salt, ids, h):
    """Rows `ids` of the seeded target matrix `salt`, `h` values a row: value `k` of row `i` is the top
    byte of splitmix64's output for the state `salt + i * h + k`, as a signed byte over 32."""
    at = np.asarray(ids, dtype=np.uint64)[:, None] * np.uint64(h) + np.arange(h, dtype=np.uint64)
    z = at + np.uint64((salt + 0x9E3779B97F4A7C15) & M64)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(56)).astype(np.uint8).view(np.int8).astype(np.float64) / 32.0


EMBED_SALT, OUTPUT_SALT = 0x456D626564, 0x4F7574707574


class SeededOutput:
    """The seeded output matrix, a slab of rows at a time: `hn @ self.T`; each slab through `form`, whose
    greatest value is every slab's (a slab of 25 M bytes holds a -128), and kept in f32, which holds it
    whole."""

    def __init__(self, vocab, h, form):
        step, self.T = 8192, self
        self.slabs = [
            form(seeded_rows(OUTPUT_SALT, range(a, min(a + step, vocab)), h) / 64.0).astype(np.float32)
            for a in range(0, vocab, step)
        ]

    def __rmatmul__(self, hn):
        return np.concatenate([hn @ slab.astype(np.float64).T for slab in self.slabs], axis=1)

    __array_ufunc__ = None


def q8_0(a):
    """Rows of BF16 values rounded to Q8_0 by the card's packer (`gguf::quant::quantize_q8_0`): blocks of
    32, codes `x * (127 / peak)` in f32 to the nearest even, the step `peak / 127` kept in f16."""
    x = a.astype(np.float32).reshape(-1, 32)
    peak = np.abs(x).max(axis=1, keepdims=True)
    inv = np.divide(np.float32(127), peak, out=np.zeros_like(peak), where=peak != 0)
    step = (peak / np.float32(127)).astype(np.float16)
    return (np.rint(x * inv).astype(np.float64) * step.astype(np.float64)).reshape(a.shape)


def nvfp4(a):
    """Rows of BF16 values rounded to NVFP4 by the card's packer (`Nv4Owned::from_bf16`), in its f32
    arithmetic: the tensor's scale puts the greatest value at six times the greatest block scale; a block
    of 16 takes, of the scale that holds its own greatest value and the seven codes below it, the one of
    the least squared error, the greater on a tie."""
    f = np.float32
    codes, scales = E2M1.astype(f), E4M3.astype(f)
    unit = np.abs(a).max().astype(f) / f(6 * 448)
    v = a.astype(f).reshape(-1, 16) * (f(1) / unit)
    x = np.abs(v)
    # The code whose value is nearest, a tie to the greater.
    near = lambda y: codes[np.searchsorted(((codes[1:] + codes[:-1]) / 2), y, side="right")]
    hold = np.clip(np.searchsorted(scales, x.max(axis=1) / f(6), side="left"), 1, 0x7E)
    best, err = np.zeros(len(x), dtype=int), np.full(len(x), np.inf, dtype=f)
    for back in range(7, -1, -1):
        b = hold - back
        s = scales[np.maximum(b, 1)]
        y = x * (f(1) / s)[:, None]
        d = y - near(y)
        e = np.zeros(len(x), dtype=f)
        for i in range(16):
            e += d[:, i] * d[:, i]
        e *= s * s
        take = (b >= 1) & (e <= err)
        best, err = np.where(take, b, best), np.where(take, e, err)
    s = scales[best]
    got = near(x * (f(1) / s)[:, None]).astype(np.float64) * s[:, None].astype(np.float64)
    return (np.copysign(got, v) * np.float64(unit)).reshape(a.shape)


def rounded(cfg, w):
    """`w` with every matrix the card holds rounded in the card's rows and to its format ([`FOUR`]): all
    but the confidence row; the key part of `kv_b_proj` along a head's key values, the rest along the
    file's rows. The correction's gate and up rows are one matrix on the card, a half of the columns
    each, so the two halves take their own tensor scale over both."""
    t = cfg["text_config"]
    heads, nope, head_v = t["num_attention_heads"], t["qk_nope_head_dim"], t["v_head_dim"]

    def get(name):
        a = w(name)
        if a.ndim != 2 or "confidence_head" in name:
            return a
        if "logit_correction.gate_proj" in name or "logit_correction.up_proj" in name:
            other = w(name.replace("gate_proj", "up_proj") if "gate_proj" in name
                      else name.replace("up_proj", "gate_proj"))
            half = a.shape[1] // 2
            return np.concatenate([nvfp4(np.concatenate([a[:, c], other[:, c]]))[:len(a)]
                                   for c in (slice(0, half), slice(half, None))], axis=1)
        if any(f".{f}.weight" in name for f in FOUR):
            return nvfp4(a)
        if not name.endswith("kv_b_proj.weight"):
            return q8_0(a)
        b = a.reshape(heads, nope + head_v, LATENT)
        k = q8_0(b[:, :nope].transpose(0, 2, 1).copy()).transpose(0, 2, 1)
        return np.concatenate([k, q8_0(b[:, nope:].copy())], axis=1).reshape(a.shape)

    return get


def real(out_dir, draft):
    with open(os.path.join(draft, "config.json")) as f:
        cfg = json.load(f)
    held = [n for n in sorted(os.listdir(draft)) if n.endswith(".safetensors")]
    if len(held) != 1:
        raise SystemExit(f"dfly_ref.py: {draft} holds {held}; the draft folder is one file")
    st = Safetensors(os.path.join(draft, held[0]))
    t = cfg["text_config"]
    h, vocab = t["hidden_size"], t["vocab_size"]
    target = lambda form: dict(embed=lambda i: seeded_rows(EMBED_SALT, [i], h)[0],
                               output=SeededOutput(vocab, h, form), norm=np.ones(h), eps=1e-05)
    rng = np.random.default_rng(SEED)
    # 300 rows of a list 2,048 wide.
    case = make_case(rng, cfg["dfly_num_hidden_layers"], h, vocab, cfg["dfly_target_index_topk"], 320,
                     1, 0, 300, 300, 905)
    # The first anchor, of those from 791 on, whose ids do not turn on the card's rounding.
    w, side, sigma = functools.cache(rounded(cfg, st.bf16)), target(nvfp4), None
    for case["last"] in range(905, 791 + 256):
        out = block(cfg, w, side, case)
        sigma = sigma or noise(cfg, w, side, case, out)
        print(f"last {case['last']}: least margin {min(out['margin']):.4f}, a logit's noise {sigma:.4f}",
              flush=True)
        if settled(out, sigma):
            break
    else:
        raise SystemExit("dfly_ref.py: every anchor's ids turn on the card's rounding")
    tensors = {}
    report("released_card", out)
    put_case(tensors, "released_card", case, out)
    out = block(cfg, st.bf16, target(lambda a: a), case)
    report("released", out)
    put_case(tensors, "released", case, out)
    os.makedirs(out_dir)
    write_safetensors(os.path.join(out_dir, "cases.safetensors"), tensors)
    close(out_dir, os.path.basename(os.path.normpath(draft)))


def close(out_dir, model):
    """The set's MANIFEST.tsv (`refset::arch::mistral5::TapSet`)."""
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    lines = [f"# model\t{model}", "# arch\thy_v4_flash", f"# build\tdfly_ref-{sha(__file__)[:12]}"]
    for name in sorted(os.listdir(out_dir)):
        lines.append(f"file\t{name}\t{sha(os.path.join(out_dir, name))}")
    with open(os.path.join(out_dir, "MANIFEST.tsv"), "w") as f:
        f.write("\n".join(lines + ["# complete", ""]))


def main(argv):
    if (len(argv), argv[:1]) not in ((2, ["fixture"]), (3, ["real"])):
        raise SystemExit(__doc__.split("\n\n")[1])
    if os.path.exists(argv[1]):
        raise SystemExit(f"dfly_ref.py: {argv[1]} is there: a set is frozen once, move it first")
    {"fixture": fixture, "real": real}[argv[0]](*argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
