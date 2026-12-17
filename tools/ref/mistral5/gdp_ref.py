#!/usr/bin/env python3
"""Oracle and fixture writer for the Mistral 5 Nano GDP (`M`, Gated DeltaProduct) sublayer.

The layer is Mistral's `MistralGDPAttention.forward` (vLLM fork, commit 16916ca, `vllm/models/mistral/mistral_large5/nvidia/gdp.py`
lines 1526-1573) at tensor-parallel 1. This script runs the pure-torch functions of that fork itself, extracted from the source files
by `ast` (a file that imports `vllm` cannot be imported on this machine), and a line-for-line torch transcription of the one piece
that is a Triton kernel:

  executed from the fork (source text, unchanged)
    gdp.py                    _expand_householder_updates   (122-147)  the 3 Householder updates of a token as consecutive steps
    gdp.py                    compute_log_decay             (672-681)  g = -exp(A_log) * softplus(decay + dt_bias), optional floor
    layernorm.py              RMSNormGated.forward_static   (345-393)  group RMS norm of x * silu(z), then * weight  (o_norm)
    tests/kernels/mamba/test_causal_conv1d.py  causal_conv1d_ref     depthwise causal conv with initial state, SiLU
  transcribed (Triton, cannot run here)
    third_party/flash_linear_attention/ops/fused_recurrent.py  fused_recurrent_gated_delta_rule_fwd_kernel (123-150), run on the
    expanded layout `gated_delta_net_decode` builds (gdp.py 454-511): L2 norm of q and k with eps 1e-6, q * K^-0.5, decay,
    v - S k, * beta, rank-1 update, o = S q.

Three paths are computed and must agree: P (the fork's functions in float32, the fixture), N (the native per-token form of the Cake
decode kernel, transcribed from `tests/models/nemotron_shortcut/test_gdp_kernels.py` `_step` and the docstring of
`models/nemotron_shortcut/nvidia/gdp_recur.py`) and Q (float64 from the spec math). The script fails if P, N and Q differ by more
than float32 noise. Projections are float64 dot products rounded once to float32 (the fork's BF16 GEMMs accumulate in float32; the
Rust host oracle accumulates in float64 and rounds once as well). Nothing here models bfloat16: the card body is gated against this
float32 math within a band that includes its own bf16 rounding.

Run (CPU torch is enough):

  uv run --no-project --with torch --with numpy --with einops python -I tools/ref/mistral5/gdp_ref.py \\
      --ref <checkout of the fork> --out crates/model/tests/mistral5_gdp_fixture.bin
  ... --verify           regenerate and compare with --out (exit 1 when a value differs by more than 1e-6 relative)

Seeded values come from the PRNG below (splitmix64, sums of twelve uniforms): nothing depends on a torch or numpy version.

Fixture layout (`crates/model/tests/mistral5_gdp_fixture.bin`, little endian, no padding):

  magic        8 bytes  "M5GDPFX1"
  n_configs    u32
  per config:
    dim heads qk_dim v_dim steps conv_taps            6 x u32
    norm_eps f32, floor_on u32, floor f32            (floor_on 0: no decay floor, `floor` is 0.0)
    n_passes u32
    weights, f32, checkpoint layouts, in this order, each [out, in] row-major unless noted:
      wq [heads*qk, dim]   wk [heads*steps*qk, dim]   wv [heads*steps*v, dim]   wo_gate [heads*v, dim]   wo [dim, heads*v]
      w_decay [heads, dim]   w_beta [heads*steps, dim]
      q_conv [heads*qk, taps]   k_conv [heads*steps*qk, taps]   v_conv [heads*steps*v, taps]   (tap 0 multiplies the oldest input)
      a_log [heads]   dt_bias [heads]   o_norm [heads*v]
    per pass (a chain: pass i starts from the state pass i-1 left, the first from zeros):
      m u32, has_taps u32
      x [m, dim]   y [m, dim]
      if has_taps: q [m, heads*qk]  k [m, heads*steps*qk]  v [m, heads*steps*v]       after conv and SiLU
                   log_decay [m, heads]  beta [m, heads*steps]
                   o_delta [m, heads*v]  (delta rule output, before the gate)   o_normed [m, heads*v] (after gate and norm)
    final conv state [(heads*qk + heads*steps*qk + heads*steps*v), taps-1]   channel-major, oldest input first
    final delta state [heads, v, qk]
"""

import argparse
import ast
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MAGIC = b"M5GDPFX1"
MASK = (1 << 64) - 1
MAX_BYTES = 200_000
L2_EPS = 1e-6

# name: (dim, heads, qk, v, steps, taps, norm_eps, floor, passes, tap_pass)
CONFIGS = {
    # Narrow, three heads, qk != v, a decay floor that bites for the fast heads.
    "narrow": dict(dim=8, heads=3, qk=16, v=8, steps=3, taps=4, eps=1e-5, floor=-0.1, passes=[1, 4, 64, 300], seed=0x4D35_0001),
    # The real recurrence widths: qk 128, v 64, 3 steps, no floor (Nano: `lower_bound null`).
    "wide": dict(dim=8, heads=1, qk=128, v=64, steps=3, taps=4, eps=1e-5, floor=None, passes=[1, 4, 64, 300], seed=0x4D35_0002),
}
TAP_PASS = 1  # the m = 4 pass: its taps are dumped


class Prng:
    """splitmix64; `normal` is the sum of twelve uniforms minus six (mean 0, variance 1, support [-6, 6]): only adds and shifts."""

    def __init__(self, seed):
        self.s = seed & MASK

    def u64(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & MASK
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def uniform(self):
        return (self.u64() >> 11) * (1.0 / (1 << 53))

    def normal(self):
        return sum(self.uniform() for _ in range(12)) - 6.0

    def normals(self, *shape):
        n = int(np.prod(shape))
        return np.array([self.normal() for _ in range(n)], dtype=np.float64).reshape(shape)

    def uniforms(self, n, lo, hi):
        return np.array([lo + (hi - lo) * self.uniform() for _ in range(n)], dtype=np.float64)


def f32(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


def widths(c):
    H, K, V, S = c["heads"], c["qk"], c["v"], c["steps"]
    return dict(q=H * K, k=H * S * K, v=H * S * V, o=H * V, beta=H * S)


def make_weights(c, rng):
    dim, H = c["dim"], c["heads"]
    w = widths(c)
    std = 1.0 / math.sqrt(dim)
    out = {}
    out["wq"] = f32(rng.normals(w["q"], dim) * std)
    out["wk"] = f32(rng.normals(w["k"], dim) * std)
    out["wv"] = f32(rng.normals(w["v"], dim) * std)
    out["wo_gate"] = f32(rng.normals(w["o"], dim) * std)
    out["wo"] = f32(rng.normals(dim, w["o"]) / math.sqrt(w["o"]))
    out["w_decay"] = f32(rng.normals(H, dim) * std)
    out["w_beta"] = f32(rng.normals(w["beta"], dim) * std)
    out["q_conv"] = f32(rng.normals(w["q"], c["taps"]) * 0.5)
    out["k_conv"] = f32(rng.normals(w["k"], c["taps"]) * 0.5)
    out["v_conv"] = f32(rng.normals(w["v"], c["taps"]) * 0.5)
    # Decay rates exp(A_log) in [0.02, 0.6]; with softplus ~ 0.7 the per-token decay exp(g) spans ~0.6 .. 0.99.
    out["a_log"] = f32(np.log(rng.uniforms(H, 0.02, 0.6)))
    out["dt_bias"] = f32(rng.normals(H) * 0.5)
    out["o_norm"] = f32(1.0 + 0.1 * rng.normals(w["o"]))
    return out


WEIGHT_ORDER = ["wq", "wk", "wv", "wo_gate", "wo", "w_decay", "w_beta", "q_conv", "k_conv", "v_conv", "a_log", "dt_bias", "o_norm"]


# ------------------------------------------------------------------------------------------------ the fork's own functions


def pick(path, names, ns):
    """Compile the named functions (`Class.method` allowed) out of `path` without importing it, decorators dropped."""
    tree = ast.parse(Path(path).read_text())
    for name in names:
        scope, _, fn_name = name.rpartition(".")
        body = tree.body
        if scope:
            body = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == scope).body
        node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        node.decorator_list = []
        mod = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
        exec(compile(mod, str(path), "exec"), ns)


def load_reference(ref):
    ref = Path(ref)
    ns = {"torch": torch, "F": F}
    pick(ref / "vllm/models/mistral/mistral_large5/nvidia/gdp.py", ["_expand_householder_updates", "compute_log_decay"], ns)
    pick(ref / "vllm/model_executor/layers/layernorm.py", ["RMSNormGated.forward_static"], ns)
    pick(ref / "tests/kernels/mamba/test_causal_conv1d.py", ["causal_conv1d_ref"], ns)
    return ns


def fla_recurrent(q, k, v, g, beta, h0, scale):
    """`fused_recurrent_gated_delta_rule_fwd_kernel` (fused_recurrent.py 123-150) over the expanded layout, one head per row.

    q, k [1, T, H, K]; v [1, T, H, V]; g, beta [1, T, H]; h0 [H, V, K]. USE_QK_L2NORM_IN_KERNEL, scalar beta per head.
    """
    T = q.shape[1]
    h = h0.clone()
    o = torch.empty(v.shape, dtype=torch.float32)
    for t in range(T):
        bq, bk, bv = q[0, t].float(), k[0, t].float(), v[0, t].float()
        bq = bq / torch.sqrt((bq * bq).sum(-1, keepdim=True) + L2_EPS)
        bk = bk / torch.sqrt((bk * bk).sum(-1, keepdim=True) + L2_EPS)
        bq = bq * scale
        h = h * torch.exp(g[0, t].float())[:, None, None]
        bv = bv - (h * bk[:, None, :]).sum(-1)
        bv = bv * beta[0, t].float()[:, None]
        h = h + bv[:, :, None] * bk[:, None, :]
        o[0, t] = (h * bq[:, None, :]).sum(-1)
    return o, h


def proj(a, w, dt=torch.float32):
    """a @ w.T: float64 products and sum, rounded once to `dt`."""
    return (a.double() @ w.double().T).to(dt)


def layer_p(ref, c, W, x, state):
    """The fork's forward at tp 1 on the pure-torch path (`gdp.py` forward 1526-1573, `_forward_non_spec` 1397-1524)."""
    H, K, V, S = c["heads"], c["qk"], c["v"], c["steps"]
    w = widths(c)
    m = x.shape[0]
    q_raw, k_raw, v_raw = proj(x, W["wq"]), proj(x, W["wk"]), proj(x, W["wv"])
    z = proj(x, W["wo_gate"])
    decay, beta_logits = proj(x, W["w_decay"]), proj(x, W["w_beta"])
    mixed = torch.cat([q_raw, k_raw, v_raw], dim=-1)  # [m, C]
    conv_w = torch.cat([W["q_conv"], W["k_conv"], W["v_conv"]], dim=0)  # [C, taps]
    conv_out, conv_final = ref["causal_conv1d_ref"](
        mixed.T[None], conv_w, None, initial_states=state["conv"][None], return_final_states=True, activation="silu"
    )
    conv_out = conv_out[0].T  # [m, C]
    q, k, v = conv_out.split([w["q"], w["k"], w["v"]], dim=-1)
    g = ref["compute_log_decay"](W["a_log"], decay, W["dt_bias"], c["floor"])  # [m, H] float32
    beta = beta_logits.unflatten(-1, (H, S)).float().sigmoid()  # `_gates`: float32 sigmoid, [m, H, S]
    eq, ek, ev, eg, eb = ref["_expand_householder_updates"](
        q.reshape(m, H, K), k.reshape(m, H, S, K), v.reshape(m, H, S, V), g, beta
    )
    o_exp, h = fla_recurrent(eq, ek, ev, eg, eb, state["delta"], K**-0.5)
    o_delta = o_exp[0].unflatten(0, (-1, S))[:, -1].reshape(m, H * V)  # the last step of each token reads the state
    o_normed = ref["forward_static"](
        o_delta, z, W["o_norm"], c["eps"], torch.float32, group_size=V, norm_before_gate=False, activation="silu"
    )
    y = proj(o_normed, W["wo"])
    taps = dict(q=q, k=k, v=v, log_decay=g, beta=beta.reshape(m, H * S), o_delta=o_delta, o_normed=o_normed, y=y)
    return taps, dict(conv=conv_final[0].contiguous(), delta=h)


# ------------------------------------------------------------------------------------------------ cross-checks


def layer_n(c, W, x, state, dt=torch.float32):
    """The native per-token form (decay once, then the Householder loop, then the read), `_step` of the nemotron_shortcut test."""
    H, K, V, S = c["heads"], c["qk"], c["v"], c["steps"]
    w = widths(c)
    m = x.shape[0]
    conv_w = torch.cat([W["q_conv"], W["k_conv"], W["v_conv"]], dim=0).to(dt)
    mixed = torch.cat([proj(x, W["wq"], dt), proj(x, W["wk"], dt), proj(x, W["wv"], dt)], dim=-1)
    hist = torch.cat([state["conv"].to(dt), mixed.T], dim=1)  # [C, taps-1+m]
    taps = conv_w.shape[1]
    conv = sum(hist[:, i : i + m] * conv_w[:, i : i + 1] for i in range(taps))  # tap 0 oldest
    conv = F.silu(conv).T
    q, k, v = conv.split([w["q"], w["k"], w["v"]], dim=-1)
    z = proj(x, W["wo_gate"], dt)
    a, b = proj(x, W["w_decay"], dt), proj(x, W["w_beta"], dt)
    h = state["delta"].to(dt).clone()
    outs = []

    def nrm(t):
        return t * torch.rsqrt(t.square().sum(-1, keepdim=True) + L2_EPS)

    for t in range(m):
        g = -W["a_log"].to(dt).exp() * F.softplus(a[t] + W["dt_bias"].to(dt))
        if c["floor"] is not None:
            g = g.clamp_min(c["floor"])
        h = h * g.exp()[:, None, None]
        kt, vt = k[t].reshape(H, S, K), v[t].reshape(H, S, V)
        for j in range(S):
            key = nrm(kt[:, j])
            resid = vt[:, j] - (h * key[:, None, :]).sum(-1)
            bj = b[t].reshape(H, S)[:, j].sigmoid()[:, None]
            h = h + (bj * resid)[:, :, None] * key[:, None, :]
        outs.append((h * nrm(q[t].reshape(H, K))[:, None, :]).sum(-1) / K**0.5)
    o_delta = torch.stack(outs).reshape(m, H * V)
    gated = o_delta * F.silu(z)
    grp = gated.reshape(m, H, V)
    o_normed = (grp * torch.rsqrt(grp.square().mean(-1, keepdim=True) + c["eps"])).reshape(m, H * V) * W["o_norm"].to(dt)
    y = (o_normed.double() @ W["wo"].double().T).to(dt)
    return dict(o_delta=o_delta, o_normed=o_normed, y=y, delta=h, conv=hist[:, m:].contiguous())


def layer_q(c, W, x, state):
    """The spec math in float64 from the float32 weights: the float32 error of P and of the Rust oracle is measured against it."""
    return layer_n(c, {k: v.double() for k, v in W.items()}, x.double(), {k: v.double() for k, v in state.items()}, torch.float64)


def dev(a, b):
    """Largest |a - b| over the largest magnitude of b, at least 1."""
    a, b = a.double(), b.double()
    return float((a - b).abs().max() / max(1.0, float(b.abs().max())))


# ------------------------------------------------------------------------------------------------ fixture


def build(ref, name):
    c = CONFIGS[name]
    rng = Prng(c["seed"])
    W = make_weights(c, rng)
    w = widths(c)
    chan = w["q"] + w["k"] + w["v"]
    state = dict(conv=torch.zeros(chan, c["taps"] - 1), delta=torch.zeros(c["heads"], c["v"], c["qk"]))
    state_q = {k: v.double() for k, v in state.items()}  # Q's own chain: its error does not restart at each pass
    passes, worst = [], {}
    for i, m in enumerate(c["passes"]):
        x = f32(rng.normals(m, c["dim"]))
        taps, new = layer_p(ref, c, W, x, state)
        n = layer_n(c, W, x, state)
        q = layer_q(c, W, x, state_q)
        for key in ("o_delta", "o_normed", "y"):
            worst[f"P-N {key}"] = max(worst.get(f"P-N {key}", 0.0), dev(taps[key], n[key]))
            worst[f"P-Q {key}"] = max(worst.get(f"P-Q {key}", 0.0), dev(taps[key], q[key]))
        worst["P-N delta"] = max(worst.get("P-N delta", 0.0), dev(new["delta"], n["delta"]))
        worst["P-Q delta"] = max(worst.get("P-Q delta", 0.0), dev(new["delta"], q["delta"]))
        worst["P-Q conv"] = max(worst.get("P-Q conv", 0.0), dev(new["conv"], q["conv"]))
        state_q = dict(conv=q["conv"], delta=q["delta"])
        passes.append((m, x, taps, i == TAP_PASS))
        state = new
    return c, W, passes, state, worst


def pack(c, W, passes, state):
    out = bytearray()
    out += struct.pack("<6I", c["dim"], c["heads"], c["qk"], c["v"], c["steps"], c["taps"])
    out += struct.pack("<fIfI", c["eps"], 0 if c["floor"] is None else 1, 0.0 if c["floor"] is None else c["floor"], len(passes))
    for key in WEIGHT_ORDER:
        out += W[key].numpy().astype("<f4").tobytes()
    for m, x, taps, has in passes:
        out += struct.pack("<2I", m, int(has))
        out += x.numpy().astype("<f4").tobytes() + taps["y"].numpy().astype("<f4").tobytes()
        if has:
            for key in ("q", "k", "v", "log_decay", "beta", "o_delta", "o_normed"):
                out += taps[key].contiguous().numpy().astype("<f4").tobytes()
    out += state["conv"].numpy().astype("<f4").tobytes() + state["delta"].numpy().astype("<f4").tobytes()
    return bytes(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", required=True, help="checkout of Mistral's vLLM fork (the read-only reference)")
    ap.add_argument("--out", required=True, help="the fixture file")
    ap.add_argument("--verify", action="store_true", help="regenerate and compare with --out instead of writing it")
    a = ap.parse_args()
    torch.set_num_threads(1)
    ref = load_reference(a.ref)
    body = bytearray(MAGIC + struct.pack("<I", len(CONFIGS)))
    for name in CONFIGS:
        c, W, passes, state, worst = build(ref, name)
        print(f"[{name}] float32/float64 noise between the three paths (largest |diff| / max(1, max|ref|)):")
        for key, val in sorted(worst.items()):
            print(f"  {key:16s} {val:.3e}")
        bad = [k for k, val in worst.items() if val > 2e-5]
        if bad:
            sys.exit(f"[{name}] paths disagree beyond float32 noise: {bad}")
        body += pack(c, W, passes, state)
    if len(body) >= MAX_BYTES:
        sys.exit(f"fixture is {len(body)} bytes, the limit is {MAX_BYTES}")
    out = Path(a.out)
    if a.verify:
        old = out.read_bytes()
        if len(old) != len(body):
            sys.exit(f"verify: {out} is {len(old)} bytes, a fresh run makes {len(body)}")
        x, y = np.frombuffer(old, dtype="<u4"), np.frombuffer(bytes(body), dtype="<u4")
        diff = np.nonzero(x != y)[0]
        # A differing word must be a normal float (exponent field not 0): an integer header word that changed is a layout change.
        fx, fy = x[diff].view("<f4"), y[diff].view("<f4")
        normal = ((x[diff] >> 23) & 0xFF) != 0
        rel = float(np.max(np.abs(fx - fy) / np.maximum(1.0, np.abs(fy)))) if len(diff) else 0.0
        print(f"verify: {len(body)} bytes, {len(diff)} words differ, largest relative difference {rel:.3e}")
        sys.exit(0 if normal.all() and rel <= 1e-6 else 1)
    out.write_bytes(bytes(body))
    print(f"wrote {out} ({len(body)} bytes)")


if __name__ == "__main__":
    main()
