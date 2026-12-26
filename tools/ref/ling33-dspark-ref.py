#!/usr/bin/env python3
"""The first block of Ling 3.3's DSpark draft from the publisher's own BF16 weights, against what the engine drafted.

  ling33-dspark-ref.py DUMP --draft DIR --target DIR [--margin 1.0] [--band 0.15]
  ling33-dspark-ref.py --self-test

DUMP is the directory `gate_ling33_dspark real --dump` writes: for each text NAME.taps.f32, the target's rows at the draft's
layers over its window, and NAME.json, the block's place, its anchor and the ids and probabilities the engine gave.  DIR are the
two checkpoint folders (Ling-3.3-flash-dspark, Ling-3.3-flash); of the target's only `word_embeddings` and `lm_head` are read.

The rule is written here from the publisher's modules (SGLang's BailingMoeV3DSparkModel, vLLM's dspark_mla, the checkpoint's
modeling file), in f32, and reads nothing of the engine's:

  context   target_norm(target_proj([tap 0 | tap 1 | tap 2])) of each position in the window; each layer's kv_a of it, the latent
            normed and the last 64 values roped at the position
  block     the anchor's embedding and 4 mask embeddings at the positions after the context
  layer     x += dense(head gate(x_n) * MLA(x_n; the context's rows and all 5 of the block's)), x_n = input_layernorm(x);
            x += moe(post_attention_layernorm(x)): sigmoid scores, the best 4 of 8 groups by their two best biased scores, the
            best 4 experts of those, their unbiased scores renormalized to 2.5, and the shared expert
  head      id t = argmax(lm_head(h_t) + w2 w1[id t-1]), h = final_layernorm(x); p t = sigmoid(w [h_t | w1[id t-1]] + b)

Compared up to the first id that differs, after which the two run on different ids.  A text is red where the engine's id is not the
reference's and the reference holds it more than --margin logits below its own, or where a probability is off by more than --band.
The engine reads the experts in Q4_K and the other matrices as the draft's file holds them, so neither is zero [derived: the margin
is a few times a logit's step under a 4-bit expert stack; the band is the sigmoid's steepest quarter over half a logit].

Exit 0 every text within, 1 a text red, 64 usage, 66 a missing file."""
import argparse
import json
import os
import struct
import sys
import tempfile

import numpy as np

WIDTHS = {"BF16": 2, "F32": 4}


def stop(msg, code=66):
    print(f"ling33-dspark-ref: {msg}", file=sys.stderr)
    sys.exit(code)


class Folder:
    """The tensors of a safetensors folder, by name, each widened to f32 when asked for."""

    def __init__(self, root):
        self.at = {}
        files = sorted(f for f in os.listdir(root) if f.endswith(".safetensors"))
        if not files:
            stop(f"{root}: no safetensors file")
        for name in files:
            path = os.path.join(root, name)
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                for k, v in json.loads(f.read(n)).items():
                    if k != "__metadata__":
                        self.at[k] = (path, 8 + n + v["data_offsets"][0], v["dtype"], v["shape"])

    def get(self, name, rows=None):
        if name not in self.at:
            stop(f"no tensor {name}")
        path, at, dtype, shape = self.at[name]
        if dtype not in WIDTHS:
            stop(f"{name} is {dtype}, not BF16 or F32")
        raw = np.memmap(path, mode="r", offset=at, shape=tuple(shape), dtype="<u2" if dtype == "BF16" else "<f4")
        raw = np.array(raw if rows is None else raw[rows])
        return (raw.astype("<u4") << 16).view("<f4") if dtype == "BF16" else raw


class Draft:
    def __init__(self, folder, target, cfg):
        c = {**cfg["text_config"], **cfg["dspark_config"]}
        self.c, self.f, self.t = c, folder, target
        self.eps, self.theta = c["rms_norm_eps"], float(c["rope_theta"])
        self.heads, self.lat = c["num_attention_heads"], c["kv_lora_rank"]
        self.nope, self.rope, self.v = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]

    def w(self, name):
        return self.f.get("dspark." + name)

    def norm(self, x, name):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps) * self.w(name)

    def turn(self, x, pos):
        """`x[..., n, rope]` turned by the positions `pos`, a pair two neighbours."""
        k = np.arange(0, self.rope, 2, dtype=np.float64)
        a = np.asarray(pos, np.float64)[:, None] * self.theta ** (-k / self.rope)
        cos, sin = np.cos(a).astype("f4"), np.sin(a).astype("f4")
        out = np.empty_like(x)
        out[..., 0::2] = x[..., 0::2] * cos - x[..., 1::2] * sin
        out[..., 1::2] = x[..., 1::2] * cos + x[..., 0::2] * sin
        return out

    def keys(self, l, x, pos):
        """The cached form of the rows `x`: the normed latent and the roped values."""
        kv = x @ self.w(f"layers.{l}.attention.kv_a_proj_with_mqa.weight").T
        return self.norm(kv[:, : self.lat], f"layers.{l}.attention.kv_a_layernorm.weight"), self.turn(kv[:, self.lat :], pos)

    def attend(self, l, x, pos, context):
        a = f"layers.{l}.attention."
        q = self.norm(x @ self.w(a + "q_a_proj.weight").T, a + "q_a_layernorm.weight") @ self.w(a + "q_b_proj.weight").T
        q = q.reshape(len(x), self.heads, self.nope + self.rope).transpose(1, 0, 2)
        latent, roped = (np.concatenate(p) for p in zip(context, self.keys(l, x, pos)))
        kv = (latent @ self.w(a + "kv_b_proj.weight").T).reshape(len(latent), self.heads, self.nope + self.v).transpose(1, 0, 2)
        s = q[..., : self.nope] @ kv[..., : self.nope].transpose(0, 2, 1) + self.turn(q[..., self.nope :], pos) @ roped.T
        s = s / np.sqrt(self.nope + self.rope)
        s = np.exp(s - s.max(-1, keepdims=True))
        out = (s / s.sum(-1, keepdims=True)) @ kv[..., self.nope :]
        gate = 1 / (1 + np.exp(-(x @ self.w(a + "g_proj.weight").T)))
        out = out * gate.T[..., None]
        return out.transpose(1, 0, 2).reshape(len(x), -1) @ self.w(a + "dense.weight").T

    def glu(self, x, name):
        up, gate = x @ self.w(name + ".up_proj.weight").T, x @ self.w(name + ".gate_proj.weight").T
        return (gate / (1 + np.exp(-gate)) * up) @ self.w(name + ".down_proj.weight").T

    def picks(self, scores, bias):
        """The experts of one row's `scores`."""
        n, groups = len(scores), self.c["n_group"]
        s = (scores + bias).reshape(groups, n // groups)
        best = np.argsort(-np.sort(s, 1)[:, -2:].sum(1), kind="stable")[: self.c["topk_group"]]
        kept = np.full_like(s, -np.inf)
        kept[best] = s[best]
        return np.argsort(-kept.ravel(), kind="stable")[: self.c["num_experts_per_tok"]]

    def moe(self, l, x):
        m = f"layers.{l}.mlp."
        scores = 1 / (1 + np.exp(-(x @ self.w(m + "gate.weight").T)))
        bias, out = self.w(m + "gate.expert_bias"), self.glu(x, m + "shared_experts")
        for r, s in enumerate(scores):
            e = self.picks(s, bias)
            for i, g in zip(e, s[e] / s[e].sum() * self.c["routed_scaling_factor"]):
                out[r] += g * self.glu(x[r : r + 1], f"{m}experts.{i}")[0]
        return out

    def hidden(self, taps, first, last):
        """The block's normed rows after the context `taps`, whose first row is position `first`."""
        c = self.norm(taps @ self.w("target_proj.weight").T, "target_norm.weight")
        n = self.c["block_size"]
        pos = np.arange(first, first + len(taps) + n)
        ids = np.array([last] + [self.c["mask_token_id"]] * (n - 1))
        x = self.t.get("model.word_embeddings.weight", ids)
        for l in range(self.c["num_hidden_layers"]):
            ctx = self.keys(l, c, pos[:-n])
            x = x + self.attend(l, self.norm(x, f"layers.{l}.input_layernorm.weight"), pos[-n:], ctx)
            x = x + self.moe(l, self.norm(x, f"layers.{l}.post_attention_layernorm.weight"))
        return self.norm(x, "final_layernorm.weight")

    def block(self, taps, first, last):
        """The block's ids, each row's logits and the ids' probabilities."""
        h = self.hidden(taps, first, last)
        head, w2 = self.t.get("lm_head.weight"), self.w("markov_head.markov_w2.weight")
        cw, cb = self.w("confidence_head.proj.weight")[0], self.w("confidence_head.proj.bias")[0]
        ids, rows, p, prev = [], [], [], last
        for row in h:
            w1 = self.f.get("dspark.markov_head.markov_w1.weight", [prev])[0]
            rows.append(head @ row + w2 @ w1)
            p.append(float(1 / (1 + np.exp(-(cw @ np.concatenate([row, w1]) + cb)))))
            prev = int(np.argmax(rows[-1]))
            ids.append(prev)
        return ids, rows, p


def compare(name, got, ref, margin, band):
    ids, rows, p = ref
    ok, words = True, []
    for t, (g, gp) in enumerate(zip(got["ids"], got["p"])):
        off, short = abs(gp - p[t]), float(rows[t][ids[t]] - rows[t][g])
        ok &= off <= band and short <= margin
        words.append(f"{t}: id {g} ref {ids[t]} short {short:.3f} p {gp:.3f} ref {p[t]:.3f}")
        if g != ids[t]:
            break
    print(f"{name}: {'ok' if ok else 'RED'} context={got['pos'] - got['first']} anchor={got['last']} | " + " | ".join(words))
    return ok


def toy(root):
    """A checkpoint of toy widths, its two folders under `root`."""
    r = np.random.default_rng(7)
    e, h, lat, ql, vocab = 16, 2, 8, 12, 64
    cfg = {
        "text_config": {"rms_norm_eps": 1e-6, "rope_theta": 1e4, "routed_scaling_factor": 2.5, "n_group": 4, "topk_group": 2},
        "dspark_config": {
            "num_attention_heads": h, "kv_lora_rank": lat, "qk_nope_head_dim": 6, "qk_rope_head_dim": 4, "v_head_dim": 6,
            "num_experts_per_tok": 3, "block_size": 5, "mask_token_id": 63, "num_hidden_layers": 2,
        },
    }
    t = {"target_proj.weight": (e, 3 * e), "target_norm.weight": (e,), "final_layernorm.weight": (e,)}
    t |= {"markov_head.markov_w1.weight": (vocab, 4), "markov_head.markov_w2.weight": (vocab, 4)}
    t |= {"confidence_head.proj.weight": (1, e + 4), "confidence_head.proj.bias": (1,)}
    for l in range(2):
        a, m = f"layers.{l}.attention.", f"layers.{l}.mlp."
        t |= {f"layers.{l}.{n}_layernorm.weight": (e,) for n in ("input", "post_attention")}
        t |= {a + "q_a_proj.weight": (ql, e), a + "q_a_layernorm.weight": (ql,), a + "q_b_proj.weight": (h * 10, ql)}
        t |= {a + "kv_a_proj_with_mqa.weight": (lat + 4, e), a + "kv_a_layernorm.weight": (lat,)}
        t |= {a + "kv_b_proj.weight": (h * 12, lat), a + "g_proj.weight": (h, e), a + "dense.weight": (e, h * 6)}
        t |= {m + "gate.weight": (16, e), m + "gate.expert_bias": (16,)}
        for n in ["shared_experts"] + [f"experts.{i}" for i in range(16)]:
            t |= {f"{m}{n}.{p}_proj.weight": (8, e) for p in ("gate", "up")} | {f"{m}{n}.down_proj.weight": (e, 8)}
    sets = {"draft": {"dspark." + k: v for k, v in t.items()}}
    sets["target"] = {"model.word_embeddings.weight": (vocab, e), "lm_head.weight": (vocab, e)}
    for name, shapes in sets.items():
        os.makedirs(os.path.join(root, name))
        head, body = {}, b""
        for k, s in shapes.items():
            raw = (r.standard_normal(s).astype("<f4") * (0.3 if len(s) > 1 and "markov" not in k else 1)).tobytes()
            bf = k != "dspark.layers.1.mlp.gate.expert_bias"
            raw = (np.frombuffer(raw, "<u4") >> 16).astype("<u2").tobytes() if bf else raw
            head[k] = {"dtype": "BF16" if bf else "F32", "shape": list(s), "data_offsets": [len(body), len(body) + len(raw)]}
            body += raw
        head = json.dumps(head).encode()
        with open(os.path.join(root, name, "m.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", len(head)) + head + body)
    return Draft(Folder(os.path.join(root, "draft")), Folder(os.path.join(root, "target")), cfg), 3 * e


def by_hand(d, taps, first, last):
    """[`Draft.hidden`] a value at a time: the same rule in loops."""
    w, c = lambda n: d.w(n).astype("f8"), d.c

    def mv(m, x):
        return [sum(a * b for a, b in zip(row, x)) for row in m]

    def norm(x, g):
        s = (sum(v * v for v in x) / len(x) + d.eps) ** 0.5
        return [v / s * k for v, k in zip(x, g)]

    def turn(x, p):
        out = []
        for i in range(0, len(x), 2):
            a = p / d.theta ** (i / len(x))
            out += [x[i] * np.cos(a) - x[i + 1] * np.sin(a), x[i + 1] * np.cos(a) + x[i] * np.sin(a)]
        return out

    def glu(x, n):
        g, u = mv(w(n + ".gate_proj.weight"), x), mv(w(n + ".up_proj.weight"), x)
        return mv(w(n + ".down_proj.weight"), [a / (1 + np.exp(-a)) * b for a, b in zip(g, u)])

    context = [norm(mv(w("target_proj.weight"), t), w("target_norm.weight")) for t in taps]
    at, B, hs = first + len(taps), c["block_size"], d.nope + d.rope
    xs = [list(d.t.get("model.word_embeddings.weight", [i])[0].astype("f8")) for i in [last] + [c["mask_token_id"]] * (B - 1)]
    for l in range(c["num_hidden_layers"]):
        a, m = f"layers.{l}.attention.", f"layers.{l}.mlp."
        inp = [norm(x, w(f"layers.{l}.input_layernorm.weight")) for x in xs]
        cache = []
        for p, row in enumerate(context + inp):
            kv = mv(w(a + "kv_a_proj_with_mqa.weight"), row)
            up = mv(w(a + "kv_b_proj.weight"), norm(kv[: d.lat], w(a + "kv_a_layernorm.weight")))
            cache.append((up, turn(kv[d.lat :], first + p)))
        after = []
        for t, x in enumerate(inp):
            q = mv(w(a + "q_b_proj.weight"), norm(mv(w(a + "q_a_proj.weight"), x), w(a + "q_a_layernorm.weight")))
            gate, heads = mv(w(a + "g_proj.weight"), x), []
            for h in range(d.heads):
                qh, z = q[h * hs : (h + 1) * hs], h * (d.nope + d.v)
                key = qh[: d.nope] + turn(qh[d.nope :], at + t)
                e = [np.exp(sum(i * j for i, j in zip(key, up[z : z + d.nope] + ro)) / hs**0.5) for up, ro in cache]
                g = 1 / (1 + np.exp(-gate[h]))
                heads += [g * sum(k * up[z + d.nope + j] for k, (up, _) in zip(e, cache)) / sum(e) for j in range(d.v)]
            after.append([i + j for i, j in zip(xs[t], mv(w(a + "dense.weight"), heads))])
        xs = []
        for x in after:
            n = norm(x, w(f"layers.{l}.post_attention_layernorm.weight"))
            s = [1 / (1 + np.exp(-v)) for v in mv(w(m + "gate.weight"), n)]
            b = [i + j for i, j in zip(s, w(m + "gate.expert_bias"))]
            size = len(b) // c["n_group"]
            rank = sorted(range(c["n_group"]), key=lambda g: -sum(sorted(b[g * size : (g + 1) * size])[-2:]))
            open_ = [i for g in rank[: c["topk_group"]] for i in range(g * size, (g + 1) * size)]
            pick = sorted(open_, key=lambda i: -b[i])[: c["num_experts_per_tok"]]
            y = glu(n, m + "shared_experts")
            for i in pick:
                k = s[i] / sum(s[j] for j in pick) * c["routed_scaling_factor"]
                y = [u + k * v for u, v in zip(y, glu(n, f"{m}experts.{i}"))]
            xs.append([u + v for u, v in zip(x, y)])
    return np.array([norm(x, w("final_layernorm.weight")) for x in xs])


def self_test():
    with tempfile.TemporaryDirectory() as root:
        d, width = toy(root)
        taps = np.random.default_rng(3).standard_normal((9, width)).astype("f4")
        h, want = d.hidden(taps, 40, 5), by_hand(d, taps.astype("f8"), 40, 5)
        off = np.abs(h - want).max()
        assert off < 2e-4, f"the arrays and the loops part by {off}"
        # A turn is relative: every position moved alike changes nothing; the context moved alone does.
        assert np.abs(d.hidden(taps, 1040, 5) - h).max() < 2e-3
        assert np.abs(d.hidden(taps[1:], 41, 5) - h).max() > 1e-2
        ids, rows, p = d.block(taps, 40, 5)
        assert len(ids) == 5 and all(0 < v < 1 for v in p)
        plain = [int(np.argmax(d.t.get("lm_head.weight") @ r)) for r in h]
        assert plain != ids, "the Markov term moved no id of the toy"
        got = {"ids": ids[:3], "p": p[:3], "pos": 49, "first": 40, "last": 5}
        assert compare("equal", got, (ids, rows, p), 1.0, 0.15)
        far = int(np.argmin(rows[1]))
        assert not compare("an id far below", {**got, "ids": [ids[0], far, ids[2]]}, (ids, rows, p), 1.0, 0.15)
        assert not compare("a probability off", {**got, "p": [p[0], p[1], p[2] + 0.2]}, (ids, rows, p), 1.0, 0.15)
        # Each rule the engine could have wrong moves the toy's rows.
        for what, change in {
            "an expert fewer": lambda c: c.update(num_experts_per_tok=2),
            "every group open": lambda c: c.update(topk_group=4),
            "the experts' scale": lambda c: c.update(routed_scaling_factor=1.0),
            "another mask id": lambda c: c.update(mask_token_id=62),
        }.items():
            keep = dict(d.c)
            change(d.c)
            moved = np.abs(d.hidden(taps, 40, 5) - h).max()
            d.c.clear()
            d.c.update(keep)
            assert moved > 1e-3, f"{what}: no row moved"
    print("ling33-dspark-ref: self-test ok")


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    p = argparse.ArgumentParser(usage=__doc__.split("\n\n")[1])
    p.add_argument("dump")
    p.add_argument("--draft", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--margin", type=float, default=1.0)
    p.add_argument("--band", type=float, default=0.15)
    a = p.parse_args()
    names = sorted(f[:-5] for f in os.listdir(a.dump) if f.endswith(".json"))
    if not names:
        stop(f"{a.dump}: no dump")
    with open(os.path.join(a.draft, "config.json")) as f:
        cfg = json.load(f)
    d = Draft(Folder(a.draft), Folder(a.target), cfg)
    width = len(cfg["dspark_config"]["target_layer_ids"]) * cfg["text_config"]["hidden_size"]
    red = 0
    for name in names:
        with open(os.path.join(a.dump, name + ".json")) as f:
            got = json.load(f)
        taps = np.fromfile(os.path.join(a.dump, name + ".taps.f32"), "<f4").reshape(-1, width)
        if len(taps) != got["pos"] - got["first"]:
            stop(f"{name}: {len(taps)} rows for positions {got['first']} to {got['pos']}")
        red += not compare(name, got, d.block(taps, got["first"], got["last"]), a.margin, a.band)
    print(f"ling33-dspark-ref: {len(names)} texts, {red} red")
    sys.exit(1 if red else 0)


if __name__ == "__main__":
    main()
