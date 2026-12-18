#!/usr/bin/env python3
"""Oracle of the mistral5 `*` sublayer (sparse MQA + DSA indexer), and the writer of its checked-in fixture.

    uv run --python 3.12 --with torch --with numpy python -I tools/ref/mistral5/attn_ref.py [--out FILE | --check]

What this is. A transcription, in torch float64 with explicit f32 stage boundaries, of the reference's math (Mistral's vLLM
fork, models/mistral/mistral_large5/nvidia/ and the files named below). The reference modules themselves do not import on this
Mac (they need CUDA, Triton and a vLLM config), and every top-k and logits kernel on their path is Triton or CUDA, so each
function below says which reference code it transcribes. The numerics it pins:

  * every tensor between two operations is an f32 value (what the reference holds in fp32 registers); a dot product is
    accumulated in float64 and rounded once, so the oracle does not depend on a summation order;
  * the reference's bf16 roundings (qkv projections, k_norm output, p before the PV dot, the output) are NOT applied; they are
    measured against this math by `bf16_reference_deviation` below and printed, so a card body can be banded either way;
  * the FP8 steps are explicit and each is its own switch: the indexer's q/k quantisation (`indexer_fp8`) and the K/V cache
    rows (`kv_fp8`), the two Nano has on (params.json dsa.fp8_indexer, dsa.fp8_kv_cache).

Transcribed (reference file : lines):
  indexer.py:657-704  MistralLarge5Indexer.forward  q_input_norm -> wq_b, wk_weights_proj on the normed input (K first, then the
                      4 head weights), k_norm, weights_scale = head_dim^-0.5 * n_heads^-0.5, head weights * q_scale * that
  indexer.py:92-105   _ue8m0_scale_from_amax  scale = amax/448, rounded UP to a power of two by (bits + 0x7FFFFF) & 0x7F800000
  indexer.py:108-166  q quantisation per head of 128 (clamp +-448, e4m3), amax floor = config dsa_fp8_indexer_q_amax_floor (0.0)
  indexer.py:299-361  k: LayerNorm -> one UE8M0 scale per token -> 132-byte row (128 e4m3 + f32 scale)
  v1/attention/ops/rocm_aiter_mla_sparse.py:994-1043  fp8_mqa_logits_torch, DeepGEMM's own test twin of the logits:
                      logits[m, n] = sum_h relu(q[m,h] . k[n] * kscale[n]) * w[m,h], causal [0, pos]
  sparse_mqa_fp8_cache.py:21-66  KV row: K e4m3 (256) | V e4m3 (256) | 4 f32 pow2 scales, one per 128 values (528 bytes)
  sparse_mqa_triton.py:39-120,222-300  online softmax in base 2 over the listed rows, scale head_dim^-0.5, -1 / out of range
                      rows masked, an empty row gives 0 (transcribed as `tile_form`, checked equal to plain softmax)
  sparse_mqa.py:718-813  MistralSparseMQAAttention.forward  wq|wk|wv, no norm, no rope, wo
Not in the reference's readable code, pinned here: the tie rule. top_k_per_row_prefill / fused_mqa_topk return an unordered
list and take ties at the k-th score "in atomic order" (fused_mqa_topk.py:62-64); the oracle's rule is the one bloomery's own
indexer states (crates/gpu/src/indexer.rs): descending score, ties to the LOWER row, list ascending; -0 and +0 are one value.

Fixture layout (attn_fixture.bin, little endian; the Rust reader is `Fixture::parse` in attn.rs):
  "M5ATTNFX" u32 version=1 | codec | scales | u32 ncases | case*
  codec  : u32 n, then n x (f32 value, u8 e4m3 code)          torch float8_e4m3fn RNE of finite in-range values
  scales : u32 n, then n x (f32 amax, f32 scale)               the ceil-to-power-of-two scale rule, floor 0
  case   : u32 name_len, name | u32 n | u32 kind (0 plain, 1 dup, 2 zero) | u32 period | u32 ncombo | combo*
  combo  : u8 indexer_fp8, u8 kv_fp8, u16 0 | u64 kv_digest | u64 index_digest | u32 nrows | row*
           digests: FNV-1a 64 over the 528-byte KV rows / 132-byte index rows of all n positions, 0 when that side is not fp8
  row    : u32 pos | f32 y[hidden] | u32 nlist | u16 list[nlist] | u32 nscores | f32 scores[nscores]
           nlist = 0 when n_vis <= top_k (the list is the identity); positions are < 65536
Weights and inputs are not stored: both sides regenerate them from SplitMix64 streams (`uniform`), the seeds below.
"""

import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# ---- the fixture's shape: the Nano `*` layer with the hidden size cut from 3072 to 64 (attn.rs `Shape::fixture`).
HIDDEN = 64
N_HEADS = 16
HEAD_DIM = 256
IDX_HEADS = 4
IDX_DIM = 128
TOP_K = 2048
GROUP = 128
EPS = float(np.float32(1e-6))  # the reference passes the python float 1e-6 to an fp32 kernel
E4M3_MAX = np.float32(448.0)

SEED_W = 0x4D35_A77E_0000_0000
SEED_X = 0x4D35_0A11_0000_0000
GAMMA = np.uint64(0x9E3779B97F4A7C15)
W_IDS = dict(wq=1, wk=2, wv=3, wo=4, q_nw=5, q_nb=6, wq_b=7, iwk=8, wp=9, k_nw=10, k_nb=11)

PLAIN, DUP, ZERO = 0, 1, 2
DUP_PERIOD = 1000

torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------- generator shared with attn.rs
def uniform(seed: int, n: int) -> np.ndarray:
    """SplitMix64 outputs seed+1..seed+n as f32 in [-1, 1): the top 24 bits, centred, divided by 2^23 (exact)."""
    i = np.arange(1, n + 1, dtype=np.uint64)
    z = np.uint64(seed) + i * GAMMA
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    r = (z >> np.uint64(40)).astype(np.int64) - (1 << 23)
    return r.astype(np.float32) / np.float32(1 << 23)


def f32c(x: float) -> np.float32:
    return np.float32(x)


def gen_weights(zero_ties: bool = False) -> dict:
    s_in = f32c(math.sqrt(3.0 / HIDDEN))
    s_o = f32c(math.sqrt(3.0 / (N_HEADS * HEAD_DIM)))

    def mat(name, rows, cols, scale):
        return (uniform(SEED_W + W_IDS[name], rows * cols) * scale).reshape(rows, cols)

    def ln_w(name, n):
        return np.float32(1.0) + uniform(SEED_W + W_IDS[name], n) * f32c(0.25)

    def ln_b(name, n):
        return uniform(SEED_W + W_IDS[name], n) * f32c(0.25)

    w = dict(
        wq=mat("wq", N_HEADS * HEAD_DIM, HIDDEN, s_in),
        wk=mat("wk", HEAD_DIM, HIDDEN, s_in),
        wv=mat("wv", HEAD_DIM, HIDDEN, s_in),
        wo=mat("wo", HIDDEN, N_HEADS * HEAD_DIM, s_o),
        q_nw=ln_w("q_nw", HIDDEN),
        q_nb=ln_b("q_nb", HIDDEN),
        wq_b=mat("wq_b", IDX_HEADS * IDX_DIM, HIDDEN, s_in),
        iwk=mat("iwk", IDX_DIM, HIDDEN, s_in),
        wp=mat("wp", IDX_HEADS, HIDDEN, s_in),
        k_nw=ln_w("k_nw", IDX_DIM),
        k_nb=ln_b("k_nb", IDX_DIM),
    )
    if zero_ties:
        # All four indexer heads read one query: a key with q.k <= 0 scores exactly 0 for every row.
        blk = w["wq_b"][:IDX_DIM].copy()
        w["wq_b"] = np.concatenate([blk] * IDX_HEADS, axis=0)
    return w


def gen_x(case) -> np.ndarray:
    s = f32c(math.sqrt(3.0))
    if case["kind"] == DUP:
        base = (uniform(SEED_X + 5000, case["period"] * HIDDEN) * s).reshape(case["period"], HIDDEN)
        return np.stack([base[p % case["period"]] for p in range(case["n"])]).astype(np.float32)
    seed = SEED_X + case["n"] + (7000 if case["kind"] == ZERO else 0)
    return (uniform(seed, case["n"] * HIDDEN) * s).reshape(case["n"], HIDDEN)


# ---------------------------------------------------------------- stage helpers
def r32(t: torch.Tensor) -> torch.Tensor:
    """One f32 stage boundary."""
    return t.to(torch.float32).to(torch.float64)


def d64(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).to(torch.float64)


def proj(w: np.ndarray, x: torch.Tensor) -> torch.Tensor:
    """x [T, in] @ w[out, in]^T, f64 accumulate, one f32 rounding."""
    return r32(x @ d64(w).T)


def layer_norm(x: torch.Tensor, w: np.ndarray, b: np.ndarray) -> torch.Tensor:
    """vllm LayerNorm (layernorm.py:218-260): mean-centred, biased variance, weight and bias, eps 1e-6."""
    return r32(F.layer_norm(x, (x.shape[-1],), d64(w), d64(b), EPS))


def pow2_scale(amax: np.ndarray, floor: float) -> np.ndarray:
    """_ue8m0_scale_from_amax: amax/448 in f32, rounded UP to a power of two through the exponent bits."""
    amax = np.maximum(amax.astype(np.float32), np.float32(floor))
    scale = (amax / E4M3_MAX).astype(np.float32)
    bits = scale.view(np.uint32)
    return ((bits + np.uint32(0x7FFFFF)) & np.uint32(0x7F800000)).view(np.float32)


def e4m3_codes(y: np.ndarray) -> np.ndarray:
    return torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)).to(torch.float8_e4m3fn).view(torch.uint8).numpy()


def e4m3_decode(codes: np.ndarray) -> np.ndarray:
    return torch.from_numpy(np.ascontiguousarray(codes)).view(torch.float8_e4m3fn).to(torch.float32).numpy()


def quant_groups(x: np.ndarray, group: int, floor: float):
    """Per group of `group` values: pow2 scale, then clamp(x / scale, +-448) to e4m3 (RNE). Returns (codes, scales)."""
    xr = x.astype(np.float32).reshape(*x.shape[:-1], -1, group)
    scale = pow2_scale(np.abs(xr).max(axis=-1), floor)
    safe = np.where(scale == 0, np.float32(1.0), scale).astype(np.float32)
    qs = np.where(scale == 0, np.float32(0.0), np.float32(1.0) / safe).astype(np.float32)
    y = np.clip((xr * qs[..., None]).astype(np.float32), -E4M3_MAX, E4M3_MAX)
    return e4m3_codes(y).reshape(x.shape), scale


def dequant_groups(codes: np.ndarray, scale: np.ndarray, group: int) -> np.ndarray:
    v = e4m3_decode(codes).reshape(*codes.shape[:-1], -1, group)
    return (v * scale[..., None]).astype(np.float32).reshape(codes.shape)


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def fnv1a64_rows(rows: np.ndarray) -> int:
    # numpy-vectorised across nothing: FNV is sequential, so run it on the bytes with a tight loop in chunks of Python ints.
    return fnv1a64(rows.tobytes())


# ---------------------------------------------------------------- the sublayer
class Oracle:
    def __init__(self, w: dict, indexer_fp8: bool, kv_fp8: bool, q_floor=0.0, k_floor=0.0, kv_floor=0.0):
        self.w, self.idx_fp8, self.kv_fp8 = w, indexer_fp8, kv_fp8
        self.q_floor, self.k_floor, self.kv_floor = q_floor, k_floor, kv_floor
        # indexer.py:625 and the f32 the Triton kernel takes it as
        self.weights_scale = float(np.float32(IDX_DIM ** -0.5 * IDX_HEADS ** -0.5))

    def append(self, x: np.ndarray):
        """K, V and the index key of every position of x [T, hidden]."""
        xd = d64(x)
        k, v = proj(self.w["wk"], xd), proj(self.w["wv"], xd)
        ik = layer_norm(proj(self.w["iwk"], xd), self.w["k_nw"], self.w["k_nb"])
        self.n = x.shape[0]
        self.kv_rows = self.idx_rows = None
        if self.kv_fp8:
            kv = torch.cat([k, v], dim=1).to(torch.float32).numpy()  # K groups 0,1 then V groups 2,3
            codes, scales = quant_groups(kv, GROUP, self.kv_floor_amax())
            self.k_hat = d64(dequant_groups(codes[:, :HEAD_DIM], scales[:, :2], GROUP))
            self.v_hat = d64(dequant_groups(codes[:, HEAD_DIM:], scales[:, 2:], GROUP))
            self.kv_rows = np.concatenate(
                [codes, scales.astype("<f4").view(np.uint8).reshape(self.n, 16)], axis=1
            )
            assert self.kv_rows.shape[1] == 528
        else:
            self.k_hat, self.v_hat = k, v
        if self.idx_fp8:
            codes, scale = quant_groups(ik.to(torch.float32).numpy(), IDX_DIM, self.k_floor)
            self.ik_codes, self.ik_scale = codes, scale[:, 0]
            self.ik_dec = d64(e4m3_decode(codes))
            self.idx_rows = np.concatenate(
                [codes, self.ik_scale.astype("<f4").view(np.uint8).reshape(self.n, 4)], axis=1
            )
            assert self.idx_rows.shape[1] == 132
        else:
            self.ik = ik

    def kv_floor_amax(self):
        return 448.0 * self.kv_floor

    def index_scores(self, p: int, x_row: np.ndarray) -> np.ndarray:
        """Scores of positions 0..p for the token at p (float32 array)."""
        xd = d64(x_row[None, :])
        q_in = layer_norm(xd, self.w["q_nw"], self.w["q_nb"])
        q = proj(self.w["wq_b"], q_in).reshape(IDX_HEADS, IDX_DIM)
        wt = proj(self.w["wp"], xd).reshape(IDX_HEADS)  # head weights from the NORMED INPUT, not q_in
        nv = p + 1
        if self.idx_fp8:
            qc, qs = quant_groups(q.to(torch.float32).numpy(), IDX_DIM, self.q_floor)
            qs = qs[:, 0]
            wp_ = r32(wt * d64(qs) * self.weights_scale)  # (w * q_scale) is exact: q_scale is a power of two
            qd = d64(e4m3_decode(qc))
            dots = r32(qd @ self.ik_dec[:nv].T)  # [4, nv], exact products
            dots = dots * d64(self.ik_scale[:nv])[None, :]  # k scale is a power of two: exact
        else:
            wp_ = r32(wt * self.weights_scale)
            dots = r32(q @ self.ik[:nv].T)
        relu = torch.clamp(dots, min=0.0)
        return r32((wp_[:, None] * relu).sum(0)).to(torch.float32).numpy()

    def attend(self, x_row: np.ndarray, lst: np.ndarray) -> np.ndarray:
        xd = d64(x_row[None, :])
        q = proj(self.w["wq"], xd).reshape(N_HEADS, HEAD_DIM)
        kk, vv = self.k_hat[lst], self.v_hat[lst]
        s = (q @ kk.T) * (HEAD_DIM ** -0.5)
        a = torch.softmax(s, dim=-1) @ vv  # [16, 256]
        a = r32(a).reshape(1, N_HEADS * HEAD_DIM)
        return proj(self.w["wo"], a)[0].to(torch.float32).numpy()

    def row(self, p: int, x_row: np.ndarray):
        sc = self.index_scores(p, x_row)
        lst = topk_lower_row(sc, TOP_K)
        return sc, lst, self.attend(x_row, lst)


def topk_lower_row(scores: np.ndarray, k: int) -> np.ndarray:
    """k best rows, ties to the lower row, list ascending. np.lexsort: last key is primary."""
    n = scores.shape[0]
    if n <= k:
        return np.arange(n, dtype=np.int64)
    order = np.lexsort((np.arange(n), -scores.astype(np.float64)))
    return np.sort(order[:k])


# ---------------------------------------------------------------- self checks of the transcription
def tile_form(q: torch.Tensor, kv: torch.Tensor, indices: np.ndarray, scale: float, block_n: int = 64) -> torch.Tensor:
    """sparse_mqa_triton.py `_compute_bf16_tile` + the final kernel, in float64: base-2 online softmax over `block_n` tiles.
    q [H, D], kv [N, 2D] = [K | V], indices [topk] (-1 pads). The kernel's `p.to(bf16)` is not applied here."""
    log2e = 1.4426950408889634
    h = q.shape[0]
    e_max = torch.full((h,), -math.inf)
    e_sum = torch.zeros(h)
    acc = torch.zeros(h, HEAD_DIM)
    for start in range(0, len(indices), block_n):
        idx = indices[start : start + block_n]
        ok = (idx >= 0) & (idx < kv.shape[0])
        rows = kv[np.where(ok, idx, 0)]
        k, v = rows[:, :HEAD_DIM], rows[:, HEAD_DIM:]
        qk = (q @ k.T) * (scale * log2e)
        qk = torch.where(torch.from_numpy(ok)[None, :], qk, torch.tensor(-math.inf))
        n_max = torch.maximum(qk.max(dim=1).values, e_max)
        safe = torch.where(torch.isinf(n_max) & (n_max < 0), torch.zeros(()), n_max)
        re_scale = torch.exp2(e_max - safe)
        p = torch.where(torch.from_numpy(ok)[None, :], torch.exp2(qk - safe[:, None]), torch.zeros(()))
        e_sum = e_sum * re_scale + p.sum(dim=1)
        acc = acc * re_scale[:, None] + p @ v
        e_max = n_max
    has = e_sum > 0
    return torch.where(has[:, None], acc / torch.where(has, e_sum, torch.ones(()))[:, None], torch.zeros(()))


def bf16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).to(torch.float64)


def bf16_reference_deviation(o: Oracle, x: np.ndarray, p: int) -> float:
    """Max |y_bf16 - y_f32| / max|y| for one row when q, k, v, p and the attention output take the reference's bf16 rounding
    (inputs to the PV dot as `p.to(q.dtype)`, sparse_mqa_triton.py:118). The list is the f32 oracle's."""
    sc, lst, y32 = o.row(p, x[p])
    xd = d64(x[p][None, :])
    q = bf16(proj(o.w["wq"], xd).reshape(N_HEADS, HEAD_DIM))
    k, v = bf16(o.k_hat[lst]), bf16(o.v_hat[lst])
    s = (q @ k.T) * (HEAD_DIM ** -0.5)
    e = torch.exp(s - s.max(dim=-1, keepdim=True).values)
    a = (bf16(e) @ v) / e.sum(dim=-1, keepdim=True)
    y = proj(o.w["wo"], bf16(r32(a).reshape(1, -1)))[0].to(torch.float32).numpy()
    return float(np.abs(y - y32).max() / np.abs(y32).max())


def selfcheck(o: Oracle, x: np.ndarray, rows):
    worst_tile = 0.0
    for p in rows:
        sc, lst, y = o.row(p, x[p])
        # (1) the Triton-kernel transcription equals the plain softmax form
        xd = d64(x[p][None, :])
        q = proj(o.w["wq"], xd).reshape(N_HEADS, HEAD_DIM)
        kv = torch.cat([o.k_hat, o.v_hat], dim=1)
        idx = np.concatenate([lst, -np.ones(64, dtype=np.int64)])  # the reference pads with -1
        t = tile_form(q, kv, idx, HEAD_DIM ** -0.5)
        s = (q @ o.k_hat[lst].T) * (HEAD_DIM ** -0.5)
        plain = torch.softmax(s, dim=-1) @ o.v_hat[lst]
        worst_tile = max(worst_tile, float((t - plain).abs().max()))
        # (2) the 32-head indexer DeepGEMM is launched with (indexer.py:82-89, 689: q and weights zero-padded from 4 heads)
        # scores exactly like the 4-head one: a padded head adds relu(0) * 0 = 0 to the head sum
        if not o.idx_fp8:
            xq = d64(x[p][None, :])
            q = proj(o.w["wq_b"], layer_norm(xq, o.w["q_nw"], o.w["q_nb"])).reshape(IDX_HEADS, IDX_DIM)
            wt = r32(proj(o.w["wp"], xq).reshape(IDX_HEADS) * o.weights_scale)
            q32, w32 = torch.zeros(32, IDX_DIM), torch.zeros(32)
            q32[:IDX_HEADS], w32[:IDX_HEADS] = q, wt
            relu = torch.clamp(r32(q32 @ o.ik[: p + 1].T), min=0.0)
            padded = r32((w32[:, None] * relu).sum(0)).to(torch.float32).numpy()
            assert np.array_equal(padded, sc), f"32-head padded indexer differs from the 4-head one at row {p}"
    assert worst_tile < 1e-12, f"tile form vs plain softmax {worst_tile}"
    return worst_tile


# ---------------------------------------------------------------- fixture
CASES = [
    dict(name="n1", n=1, kind=PLAIN, period=0, rows=[0], combos="AB", scores="all"),
    dict(name="n64", n=64, kind=PLAIN, period=0, rows=[0, 1, 31, 63], combos="ABCD", scores="all"),
    dict(name="n2048", n=2048, kind=PLAIN, period=0, rows=[0, 1, 1023, 2046, 2047], combos="AB", scores=[2047]),
    dict(name="n3000", n=3000, kind=PLAIN, period=0, rows=[0, 2046, 2047, 2048, 2049, 2500, 2999], combos="AB", scores=[2048]),
    dict(name="dup3000", n=3000, kind=DUP, period=DUP_PERIOD, rows=[2999, 2500], combos="BA", scores=[]),
    dict(name="zero3000", n=3000, kind=ZERO, period=0, rows="auto", combos="B", scores=[]),
]
COMBO = {"A": (True, True), "B": (False, False), "C": (True, False), "D": (False, True)}


def codec_vectors():
    mags = e4m3_decode(np.arange(127, dtype=np.uint8))  # 0..126: every finite magnitude below the NaN
    vals = list(mags)
    for a, b in zip(mags[:-1], mags[1:]):
        mid = np.float32((np.float64(a) + np.float64(b)) / 2)  # exact in f32
        vals += [mid, np.nextafter(mid, np.float32(0)), np.nextafter(mid, np.float32(1e9))]
    vals += [np.float32(2.0 ** -10), np.float32(2.0 ** -12), np.float32(448.0), np.float32(1e-30)]
    vals = np.array(vals + [-v for v in vals], dtype=np.float32)
    return vals, e4m3_codes(vals)


def scale_vectors():
    amax = np.array([0.0, 448.0, 448.0001, 1.0, 3.5, 1e-3, 1e-40, 2.0 ** -126, 448.0 * 2.0 ** 10, 447.99997, 0.5, 100.0],
                    dtype=np.float32)
    return amax, pow2_scale(amax, 0.0)


def build_fixture() -> tuple[bytes, list]:
    out = bytearray()
    out += b"M5ATTNFX" + struct.pack("<I", 1)
    cv, cc = codec_vectors()
    out += struct.pack("<I", len(cv))
    for v, c in zip(cv, cc):
        out += struct.pack("<fB", float(v), int(c))
    sa, ss = scale_vectors()
    out += struct.pack("<I", len(sa))
    for a, s in zip(sa, ss):
        out += struct.pack("<ff", float(a), float(s))
    out += struct.pack("<I", len(CASES))
    log = []
    for case in CASES:
        x = gen_x(case)
        w = gen_weights(case["kind"] == ZERO)
        rows = case["rows"]
        combos = []
        for tag in case["combos"]:
            ifp8, kfp8 = COMBO[tag]
            o = Oracle(w, ifp8, kfp8)
            o.append(x)
            if rows == "auto":
                rows = auto_zero_rows(o, x)
            recs = []
            for p in rows:
                sc, lst, y = o.row(p, x[p])
                want_scores = case["scores"] == "all" or p in case["scores"]
                recs.append((p, y, lst if p + 1 > TOP_K else None, sc if want_scores else None))
            combos.append((tag, ifp8, kfp8, o, recs))
            log.append((case["name"], tag, o, x, rows))
        out += struct.pack("<I", len(case["name"])) + case["name"].encode()
        out += struct.pack("<IIII", case["n"], case["kind"], case["period"], len(combos))
        for tag, ifp8, kfp8, o, recs in combos:
            kvd = fnv1a64(o.kv_rows.tobytes()) if kfp8 else 0
            ixd = fnv1a64(o.idx_rows.tobytes()) if ifp8 else 0
            out += struct.pack("<BBHQQI", int(ifp8), int(kfp8), 0, kvd, ixd, len(recs))
            for p, y, lst, sc in recs:
                out += struct.pack("<I", p) + y.astype("<f4").tobytes()
                if lst is None:
                    out += struct.pack("<I", 0)
                else:
                    assert len(lst) == TOP_K and lst.max() < 65536
                    out += struct.pack("<I", len(lst)) + lst.astype("<u2").tobytes()
                if sc is None:
                    out += struct.pack("<I", 0)
                else:
                    out += struct.pack("<I", len(sc)) + sc.astype("<f4").tobytes()
    return bytes(out), log


def auto_zero_rows(o: Oracle, x: np.ndarray):
    """Two rows whose head-weight sum is positive (zero-score rows rank at the bottom, so the k-th place lands among the
    ties) and one whose sum is negative; all three past top_k."""
    pos, neg = [], []
    for p in range(2999, 2599, -1):
        xd = d64(x[p][None, :])
        wt = proj(o.w["wp"], xd).reshape(IDX_HEADS)
        c = float(wt.sum())
        (pos if c > 0 else neg).append(p)
        if len(pos) >= 2 and len(neg) >= 1:
            break
    rows = sorted(pos[:2] + neg[:1])
    for p in rows:
        sc = o.index_scores(p, x[p])
        zeros = int((sc == 0).sum())
        print(f"  zero3000 row {p}: n_vis {p + 1}, exact-zero scores {zeros}", file=sys.stderr)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("attn_fixture.bin"))
    ap.add_argument("--check", action="store_true", help="regenerate and compare with the file at --out; write nothing")
    args = ap.parse_args()
    data, log = build_fixture()

    # self checks on the transcription (not part of the fixture)
    for name, tag, o, x, rows in log:
        if name in ("n64", "n2048") and tag in ("A", "B"):
            worst = selfcheck(o, x, [r for r in rows][:3])
            print(f"selfcheck {name}/{tag}: Triton tile form vs plain softmax, max |d| = {worst:.2e}")
        if name == "n3000" and tag == "A":
            dev = bf16_reference_deviation(o, x, 2999)
            print(f"bf16 reference (q,k,v,p,out rounded to bf16) vs this f32 math, n3000 row 2999: max rel dev = {dev:.3e}")
    print(f"fixture: {len(data)} bytes, {len(CASES)} cases")
    if args.check:
        have = args.out.read_bytes()
        if have != data:
            print(f"MISMATCH: {args.out} differs from a fresh run ({len(have)} vs {len(data)} bytes)")
            return 1
        print(f"ok: {args.out} equals a fresh run")
        return 0
    args.out.write_bytes(data)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
