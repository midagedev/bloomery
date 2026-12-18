#!/usr/bin/env python3
"""The DSA indexer and the listed-row attention of Mistral 5 Nano, run on the card from Mistral's vLLM fork (commit 16916ca).

`dump_taps.py` calls this module for a sequence longer than `dsa.topk` (2048), where the top-k list stops being every earlier row.
What runs here, and what does not (the manifest `idx.executes` repeats this):

  the reference's own code, executing
    * `indexer.py` `_fused_indexer_q_quant_scale_kernel`, `_fused_indexer_k_norm_cache_kernel` (+ their helpers): Triton, extracted
      the way `dump_taps.py selfcheck` extracts the fork's other kernels (the file is copied function by function, untouched);
    * `sparse_mqa_fp8_cache.py` `write_fp8_rows` (the 528-byte `fp8_ds_mla` K/V rows) and `sparse_mqa_triton.py`
      `triton_sparse_mqa_fp8_gather_bf16`, `triton_sparse_mqa_fwd` (prompt pass), `triton_sparse_mqa_fp8_fwd` (decode step): the
      whole files, loaded unchanged, with two shim modules for `vllm.triton_utils` and `vllm.utils.platform_utils`;
    * `csrc/attention/dsa/topk/top_k_per_row.cu`, lines 1-735 (the kernels; `topKPerRowPrefill`), compiled with nvcc as they are,
      with an `extern "C"` launcher that mirrors the host function at lines 925-956 (`top_k_per_row_prefill`);
    * `torch.nn.functional.layer_norm`, which is what `vllm.model_executor.layers.layernorm.LayerNorm.forward_native` calls.
    * `deep_gemm.fp8_fp4_mqa_logits` (DeepGEMM at the commit vLLM pins, sm120 kernel `sm120_fp8_mqa_logits.cuh`, built as a Torch extension in a
      private dir and JIT-compiled by nvcc on the first call): the scores the lists are drawn from, when it is built (`scorer auto|dg`);
  a port
    * the MQA logits `sum_h w_h relu(q_h . k_j) * kscale_j`, from the reference's own statement of its semantics,
      `tests/kernels/attention/test_deepgemm_attention.py:79-103`, with the e4m3 dot accumulated in fp64 so no summation order is baked in.
      It is the scorer only with `--idx-scorer port` or when DeepGEMM is not built; otherwise it runs beside DeepGEMM and every layer
      and pass records how far the two differ (`info["dg"]`, the manifest's `idx.dg_vs_port`).
  not modelled: the other top-k backends (`top_k_per_row_decode`, persistent, DeepSelect, `fused_mqa_topk`): they are sm100 paths
  or other kernels of the same selection; every one of them leaves ties at the k-th score undefined (`fused_mqa_topk.py:76`).
"""
import ctypes
import hashlib
import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import torch

BF16, F32, E4M3 = torch.bfloat16, torch.float32, torch.float8_e4m3fn
NV = "vllm/models/mistral/mistral_large5/nvidia"
PAGE = 64  # rows per block of the index-key cache (the reference's block size is a config value; any multiple of 4 rows works)
HEADS, HDIM = 4, 128
NVCC = "/usr/local/cuda-13.3/bin/nvcc"
TOPK_CU = "csrc/attention/dsa/topk/top_k_per_row.cu"

_LAUNCHER = r"""
// ---- not the reference: a C ABI around the host function at top_k_per_row.cu:925-956 (same launches, raw pointers) ----
#include <algorithm>
extern "C" int m5_topk_prefill(const float* logits, const int* starts, const int* ends, int* out, int num_rows,
                               int stride0, int stride1, int topk, void* stream_) {
  constexpr int kSortingAlgorithmThreshold = 12288;
  constexpr int kNumThreadsPerBlock = 512;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
  int numInsertionBlocks = std::min(num_rows, kSortingAlgorithmThreshold);
  vllm::topKPerRowPrefill<kNumThreadsPerBlock, false>
      <<<numInsertionBlocks, kNumThreadsPerBlock, topk * sizeof(int32_t), stream>>>(logits, starts, ends, out, stride0, stride1,
                                                                                    topk, 0);
  if (num_rows > kSortingAlgorithmThreshold) {
    int numRadixBlocks = num_rows - kSortingAlgorithmThreshold;
    vllm::topKPerRowPrefill<kNumThreadsPerBlock, true>
        <<<numRadixBlocks, kNumThreadsPerBlock, topk * sizeof(int32_t), stream>>>(logits, starts, ends, out, stride0, stride1,
                                                                                  topk, kSortingAlgorithmThreshold);
  }
  return static_cast<int>(cudaGetLastError());
}
"""


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    m.__path__ = []
    sys.modules[name] = m
    return m


DG_DIR = "/root/chonk/oracle/idx/deepgemm"  # a DeepGEMM checkout at DG_COMMIT with `_C_extension*.so` built in place (see the README)
DG_COMMIT = "462baad06ad20b42a4b59d2f79959e5b11a08aa3"  # the commit vLLM's cmake pins; `git clone https://github.com/vllm-project/DeepGEMM`


def _load_deepgemm(path):
    """Import `deep_gemm` from `path` and return (module, info). Raises when it is not built, the card is not sm120, or the commit is not
    the one vLLM pins; the caller decides whether that is fatal."""
    p = Path(path)
    if not (p / "deep_gemm").is_dir() or not list((p / "deep_gemm").glob("_C_extension*.so")):
        raise FileNotFoundError(f"no built DeepGEMM at {p} (deep_gemm/_C_extension*.so missing)")
    commit = subprocess.run(["git", "-C", str(p), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert commit == DG_COMMIT, f"DeepGEMM at {p} is {commit}, vLLM pins {DG_COMMIT}"
    import os

    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-13.3")
    sys.path.insert(0, str(p))
    import deep_gemm  # noqa: PLC0415

    assert torch.cuda.get_device_capability()[0] == 12, "the sm120 path of DeepGEMM is the one built and checked here"
    so = next((p / "deep_gemm").glob("_C_extension*.so"))
    return deep_gemm, dict(commit=commit, so_sha256=sha(so), path=str(p))


class IdxRef:
    """Loads the reference pieces once and runs one attention layer's indexer + listed-row attention."""

    # What the manifests say about this module (kept in step with the module docstring); `executes()` moves the MQA-logits line.
    _EXECUTES = dict(
        reference_code_executing=[
            "indexer.py: _ue8m0_scale_from_amax, _fused_indexer_q_quant_scale_kernel, _fp8_quant_and_cache_write, _fused_indexer_k_norm_cache_kernel (Triton, copied function by function)",
            "sparse_mqa_fp8_cache.py (whole file, loaded unchanged): write_fp8_rows -> the 528-byte fp8_ds_mla K/V rows",
            "sparse_mqa_triton.py (whole file, loaded unchanged): triton_sparse_mqa_fp8_gather_bf16 + triton_sparse_mqa_fwd for a prompt pass, triton_sparse_mqa_fp8_fwd for a decode step (SparseMQAImpl.forward routing)",
            "csrc/attention/dsa/topk/top_k_per_row.cu lines 1-735 compiled as they are: vllm::topKPerRowPrefill<512,false> (+ the radix variant above 12288 rows, unused here)",
            "torch.nn.functional.layer_norm (what LayerNorm.forward_native calls) for the indexer's q input norm",
        ],
        ports=[
            "the extern C launcher of the top-k kernel mirrors the host function at top_k_per_row.cu:925-956 (raw pointers instead of torch tensors)",
        ],
        not_modelled=[
            "top_k_per_row_decode / persistent / DeepSelect / fused_mqa_topk (other top-k kernels of the same selection; decode steps here use the prefill kernel on the one row)",
            "the sm100 sparse-MQA kernels",
        ],
    )
    _MQA_DG = "DeepGEMM fp8_fp4_mqa_logits, the vLLM fork of DeepGEMM at commit {commit}: csrc/apis/attention.hpp + the sm120 kernel deep_gemm/include/deep_gemm/impls/sm120_fp8_mqa_logits.cuh, built as `_C_extension` and JIT-compiled by nvcc on first call; its sm120 path takes 16/32/64 heads, so the 4 real heads are padded to 32 with zero weight, as the reference does"
    _MQA_PORT = "MQA logits sum_h w_h * relu(q_h . k_j) * kscale_j from tests/kernels/attention/test_deepgemm_attention.py:79-103, e4m3 dot in fp64 (torch)"

    NONDETERMINISM = (
        "the reference top-k kernel returns each list in a different order on every call, and, where the 2048th score is tied by several rows, a different "
        "subset of the tied rows; the listed-row attention sums in list order, so a rerun of a dump differs from it by bf16 rounding in the attention and, "
        "past the first `*` layer, by whatever the noise-sensitive router and the residual stream make of it (README: measured rerun differences)"
    )

    def executes(self):
        """The manifest statement: which parts are the reference's own code executing, which are ports, which are not modelled."""
        e = {k: list(v) for k, v in self._EXECUTES.items()}
        if self.dg is not None:
            e["reference_code_executing"].append("scorer: " + self._MQA_DG.format(commit=self.dg_info["commit"]))
            e["ports"].append("cross-check only, not the scorer: " + self._MQA_PORT)
        else:
            e["ports"].insert(0, "scorer: " + self._MQA_PORT + " (DeepGEMM was not used: " + str(self.dg_note) + ")")
        return e

    def __init__(self, ref_root, work, extract_fn, mutate=None, heads_padded=32, q_floor=0.0, k_floor=0.0, eps=1e-6, deepgemm=DG_DIR, scorer="auto"):
        import triton

        self.triton = triton
        self.root, self.work = Path(ref_root), Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.mutate, self.heads_padded = mutate, heads_padded
        assert scorer in ("auto", "dg", "port"), f"scorer {scorer!r}: auto, dg or port"
        self.dg, self.dg_info, self.dg_note, self.dg_log = None, None, None, []
        if scorer != "port":
            try:
                self.dg, self.dg_info = _load_deepgemm(deepgemm)
            except Exception as e:  # noqa: BLE001 - named in the manifest; `dg` makes it fatal
                if scorer == "dg":
                    raise
                self.dg_note = f"{type(e).__name__}: {e}"
        self.q_floor, self.k_floor, self.eps = q_floor, k_floor, eps  # params.json dsa has no *_amax_floor key: the adapter gives 0.0
        self.weights_scale = float(HDIM**-0.5 * HEADS**-0.5)  # REF indexer.py:625
        self.scale = float(256**-0.5)  # REF sparse_mqa.py:757 `head_dim ** -0.5`
        files = {n: self.root / NV / n for n in ("indexer.py", "sparse_mqa_fp8_cache.py", "sparse_mqa_triton.py")}
        files["top_k_per_row.cu"] = self.root / TOPK_CU
        self.sha = {n: sha(p) for n, p in files.items()}
        # 1. the indexer's two Triton kernels
        self.fk = extract_fn(files["indexer.py"], ["_ue8m0_scale_from_amax", "_fused_indexer_q_quant_scale_kernel", "_fp8_quant_and_cache_write", "_fused_indexer_k_norm_cache_kernel"], self.work, "indexer")
        # 2. the attention files, whole, behind two shim modules (`vllm.triton_utils` needs `tl`, `triton`, LOG2E, LOGE2; the sparse MQA
        #    wrapper reads the SM count). The constants are read from the reference's own `triton_utils/__init__.py`.
        import triton.language as tl

        consts = {}
        for line in (self.root / "vllm/triton_utils/__init__.py").read_text().splitlines():
            if line.startswith(("LOG2E = ", "LOGE2 = ")):
                k, v = line.split(" = ")
                consts[k] = float(v)
        assert set(consts) == {"LOG2E", "LOGE2"}, consts
        for pkg in ("vllm", "vllm.models", "vllm.models.mistral", "vllm.models.mistral.mistral_large5", "vllm.models.mistral.mistral_large5.nvidia", "vllm.utils"):
            _stub(pkg)
        _stub("vllm.triton_utils", tl=tl, triton=triton, **consts)
        _stub("vllm.utils.platform_utils", num_compute_units=lambda device_id=0: torch.cuda.get_device_properties(device_id).multi_processor_count)
        pkg = "vllm.models.mistral.mistral_large5.nvidia"
        self.fp8 = _load_file(f"{pkg}.sparse_mqa_fp8_cache", files["sparse_mqa_fp8_cache.py"])
        self.mqa = _load_file(f"{pkg}.sparse_mqa_triton", files["sparse_mqa_triton.py"])
        # 3. the top-k kernel
        self.lib = self._build_topk(files["top_k_per_row.cu"])

    # -- top-k kernel ---------------------------------------------------------------------------------------
    def _build_topk(self, cu):
        lines = cu.read_text().splitlines(keepends=True)
        end = next(i for i, ln in enumerate(lines) if ln.startswith("}  // namespace vllm"))
        assert end + 1 == 735, f"the kernel section of {cu} ends at line {end + 1}, not 735: re-read the file before porting the launcher"
        head = "".join(lines[: end + 1])
        src = self.work / "topk_prefill.cu"
        stub = self.work / "stub"
        stub.mkdir(exist_ok=True)
        for n in ("dispatch_utils.h", "torch_utils.h"):  # the two torch-side includes; nothing above line 735 uses them
            (stub / n).write_text("// intentionally empty: used only by the torch-facing host functions below line 735\n")
        text = head + _LAUNCHER
        key = hashlib.sha256((text + NVCC).encode()).hexdigest()[:16]
        so = self.work / f"libm5topk_{key}.so"
        src.write_text(text)
        if not so.exists():
            cmd = [NVCC, "-O3", "-std=c++17", "-arch=sm_120", "--expt-relaxed-constexpr", "-Xcompiler", "-fPIC", "-shared", f"-I{self.root / 'csrc'}", f"-I{stub}", "-o", str(so), str(src)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"nvcc failed building the reference top-k kernel ({' '.join(cmd)}):\n{r.stderr[-4000:]}")
        lib = ctypes.CDLL(str(so))
        lib.m5_topk_prefill.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        lib.m5_topk_prefill.restype = ctypes.c_int
        return lib

    def topk_rows(self, logits, ends, topk):
        """The reference's `top_k_per_row_prefill`: logits [M, N] fp32 (row i valid up to ends[i]) -> int32 [M, topk], -1 padded, unordered."""
        m, n = logits.shape
        assert logits.dtype == F32 and logits.is_contiguous() and ends.dtype == torch.int32
        out = torch.full((m, topk), -1, dtype=torch.int32, device=logits.device)
        starts = torch.zeros(m, dtype=torch.int32, device=logits.device)
        rc = self.lib.m5_topk_prefill(logits.data_ptr(), starts.data_ptr(), ends.data_ptr(), out.data_ptr(), m, n, 1, topk, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        assert rc == 0, f"top-k kernel launch failed: cuda error {rc}"
        return out

    # -- caches ---------------------------------------------------------------------------------------------
    def new_cache(self, dev="cuda"):
        return dict(L=0, kv=torch.zeros(1, 1024, 528, dtype=torch.uint8, device=dev), ik=torch.zeros(16, PAGE, HDIM + 4, dtype=torch.uint8, device=dev))

    def _grow(self, c, need):
        if need > c["kv"].shape[1]:
            cap = (need + 1023) // 1024 * 1024
            kv = torch.zeros(1, cap, 528, dtype=torch.uint8, device=c["kv"].device)
            kv[:, : c["kv"].shape[1]] = c["kv"]
            c["kv"] = kv
        nb = (need + PAGE - 1) // PAGE
        if nb > c["ik"].shape[0]:
            ik = torch.zeros(max(nb, 2 * c["ik"].shape[0]), PAGE, HDIM + 4, dtype=torch.uint8, device=c["ik"].device)
            ik[: c["ik"].shape[0]] = c["ik"]
            c["ik"] = ik

    # -- the indexer's kernels (REF indexer.py:169-238 and 364-420 are the wrappers; same launches) --------------
    def q_quant(self, q, weights):
        t, h, d = q.shape
        hp = self.heads_padded
        q8 = torch.empty((t, hp, d), dtype=E4M3, device=q.device)
        w = torch.empty((t, hp), dtype=F32, device=q.device)
        self.fk._fused_indexer_q_quant_scale_kernel[(t, hp)](
            q, q.stride(0), q.stride(1), weights, weights.stride(0), q8, q8.stride(0), q8.stride(1), w, w.stride(0), q, 0,
            self.weights_scale, float(self.q_floor), N_HEADS=h, HEAD_DIM=d, HEAD_BLOCK_SIZE=self.triton.next_power_of_2(d),
            FP8_MIN=-448.0, FP8_MAX=448.0, CLEAR_TOPK=False, TOPK_TOKENS=1, TOPK_CLEAR_BLOCK_SIZE=256, num_warps=1)
        return q8, w

    def k_write(self, k, ln_w, ln_b, ik, slots):
        t = k.shape[0]
        self.fk._fused_indexer_k_norm_cache_kernel[(t,)](
            k, k.stride(0), ln_w, ln_b, float(self.eps), slots, slots.shape[0], ik.view(E4M3), ik.view(torch.uint8).view(F32),
            ik.shape[1], ik.stride(0), float(self.k_floor), INDEX_K_DIM=HDIM, INDEX_K_BLOCK_SIZE=self.triton.next_power_of_2(HDIM),
            INDEXER_CACHE_MX_SCALE=False, FP8_MAX=448.0, USE_FNUZ=False, num_warps=1)

    def index_keys(self, c, n):
        """The first n cached index keys: e4m3 [n, 128] and their fp32 power-of-two scales [n]."""
        nb = c["ik"].shape[0]
        blk = c["ik"].reshape(nb, PAGE * (HDIM + 4))
        keys = blk[:, : PAGE * HDIM].reshape(nb * PAGE, HDIM)[:n].contiguous().view(E4M3)
        scl = blk[:, PAGE * HDIM :].reshape(nb * PAGE, 4)[:n].contiguous().view(F32)[:, 0]
        return keys, scl

    # -- the scores: DeepGEMM's own kernel when it is built, with the fp64 port of its semantics beside it --------
    def _port_logits(self, q8, w, keys, kscale, pos0):
        t, n = q8.shape[0], keys.shape[0]
        assert bool((w[:, HEADS:] == 0).all()), "padded heads must carry zero weight"
        npad = (n + 63) // 64 * 64
        out = torch.full((t, npad), float("-inf"), dtype=F32, device=q8.device)
        kd, sd = keys.double(), kscale.double()
        col = torch.arange(n, device=q8.device)[None, :]
        for r0 in range(0, t, 256):
            r1 = min(r0 + 256, t)
            s = torch.einsum("mhd,nd->hmn", q8[r0:r1, :HEADS].double(), kd).relu() * w[r0:r1, :HEADS].double().T[:, :, None]
            row = (s.sum(0) * sd[None, :]).float()
            out[r0:r1, :n] = row.masked_fill(col > (pos0 + torch.arange(r0, r1, device=q8.device))[:, None], float("-inf"))
        return out

    def _dg_logits(self, q8, w, keys, kscale, pos0):
        """DeepGEMM `fp8_fp4_mqa_logits` (sm120) over the same operands; entries beyond a row's span are not cleaned by the kernel, so
        they are masked to -inf here, which is what the port returns."""
        t, n = q8.shape[0], keys.shape[0]
        dev = q8.device
        assert bool((w[:, HEADS:] == 0).all()), "padded heads must carry zero weight"
        cu_s = torch.zeros(t, dtype=torch.int32, device=dev)
        cu_e = pos0 + 1 + torch.arange(t, device=dev, dtype=torch.int32)
        raw = self.dg.fp8_fp4_mqa_logits((q8.contiguous(), None), (keys.contiguous(), kscale.float().contiguous()), w.contiguous(), cu_s, cu_e, n, torch.float32)
        npad = (n + 63) // 64 * 64
        out = torch.full((t, npad), float("-inf"), dtype=F32, device=dev)
        col = torch.arange(n, device=dev)[None, :]
        out[:, :n] = raw[:, :n].masked_fill(col > (pos0 + torch.arange(t, device=dev))[:, None], float("-inf"))
        return out

    def mqa_logits(self, q8, w, keys, kscale, pos0):
        """(scores the lists are taken from, the port's scores or None). The port runs beside DeepGEMM so that every layer and pass
        carries its own cross-check (`info["dg"]`)."""
        port = self._port_logits(q8, w, keys, kscale, pos0)
        if self.dg is None:
            return port, None
        return self._dg_logits(q8, w, keys, kscale, pos0), port

    @torch.no_grad()
    def _dg_cross(self, got, port, ends, kk, pos0):
        """DeepGEMM's scores against the port's over the valid entries, and the lists the reference top-k kernel draws from each (same
        kernel, same tie rule): their overlap on the rows that have more than kk keys."""
        t, n = got.shape[0], int(ends[-1])
        valid = torch.isfinite(port[:, :n])
        d = (got[:, :n].double() - port[:, :n].double())[valid]
        ref = port[:, :n].double()[valid]
        r = dict(t=t, n=n, pos0=pos0, scores_rel_l2=float(d.norm() / ref.norm().clamp_min(1e-30)), scores_max_abs=float(d.abs().max()), scores_max_abs_over_max=float(d.abs().max() / ref.abs().max().clamp_min(1e-30)))
        rows = torch.arange(pos0, pos0 + t, device=got.device)
        sel = ((rows + 1) > kk).nonzero().squeeze(1)
        r["rows_over_kk"] = int(sel.numel())
        if sel.numel():
            la, lb = self.topk_rows(got, ends, kk), self.topk_rows(port, ends, kk)
            ma = torch.zeros((sel.numel(), n), dtype=torch.bool, device=got.device)
            mb = torch.zeros_like(ma)
            ma.scatter_(1, la[sel].long(), True)
            mb.scatter_(1, lb[sel].long(), True)
            ov = (ma & mb).sum(1).float() / kk
            r.update(list_overlap_mean=float(ov.mean()), list_overlap_min=float(ov.min()), rows_with_other_list=int((ov < 1).sum()))
        return r


    # -- one attention layer, T new tokens at positions pos0.. -------------------------------------------------
    @torch.no_grad()
    def step(self, c, q_idx, k_idx, w_idx, ln_w, ln_b, q, k, v, pos0, topk, sample=()):
        """q_idx [T,4,128] bf16, k_idx [T,128] (a view of the bf16 [wk; weights_proj] output), w_idx [T,4] (the same), q [T,16,256],
        k, v [T,256] bf16. Returns (attention [T,16,256] bf16, info dict with the list, scores and checks)."""
        t = q.shape[0]
        n = pos0 + t
        dev = q.device
        self._grow(c, n)
        slots = torch.arange(pos0, n, device=dev, dtype=torch.int64)
        self.fp8.write_fp8_rows(k, v, c["kv"], slots, scale_floor=0.0)
        if self.mutate == "idx_heads":  # head weights dropped: every head weighs 1 before the scales
            w_idx = torch.ones_like(w_idx)
        q8, w = self.q_quant(q_idx, w_idx)
        self.k_write(k_idx, ln_w, ln_b, c["ik"], slots)
        keys, kscale = self.index_keys(c, n)
        if self.mutate == "idx_kscale":  # the key scale's exponent one too high: every score doubles
            kscale = kscale * 2.0
        logits, port = self.mqa_logits(q8, w, keys, kscale, pos0)
        ends = torch.arange(pos0 + 1, n + 1, device=dev, dtype=torch.int32)
        k_use = 2047 if self.mutate == "topk2047" else topk
        dgx = self._dg_cross(logits, port, ends, k_use, pos0) if port is not None else None
        lst = self.topk_rows(logits, ends, k_use)
        if k_use != topk:
            lst = torch.cat([lst, torch.full((t, topk - k_use), -1, dtype=torch.int32, device=dev)], 1)
        valid = (lst >= 0).sum(1, dtype=torch.int32)
        kv_rows = c["kv"][0].unsqueeze(1)  # [cap, 1, 528]
        out = torch.empty((t, 16, 256), dtype=BF16, device=dev)
        idx3 = lst.unsqueeze(1)
        if t > 1:  # REF sparse_mqa.py:630-643: a prefill chunk dequantizes its rows into a workspace, then the bf16 kernel
            chunk_kv = self.mqa.triton_sparse_mqa_fp8_gather_bf16(kv_rows, torch.arange(n, device=dev, dtype=torch.int32))
            self.mqa.triton_sparse_mqa_fwd(q, chunk_kv, idx3, self.scale, None, valid, out)
            route = "prefill: triton_sparse_mqa_fp8_gather_bf16 + triton_sparse_mqa_fwd"
        else:  # REF sparse_mqa.py:614-618: a decode step reads the fp8 rows directly
            self.mqa.triton_sparse_mqa_fp8_fwd(q, kv_rows, idx3, self.scale, None, valid, out)
            route = "decode: triton_sparse_mqa_fp8_fwd"
        info = dict(lst=lst, valid=valid, logits=logits, n=n, pos0=pos0, route=route, checks={}, dg=dgx)
        self._validate(info, k_use)
        return out, info

    @torch.no_grad()
    def _validate(self, info, kk):
        """The kernel's list is a valid top-kk of the scores it was given (ties may be taken either way): every listed row scores at
        least the kk-th score, every row scoring above it is listed, and kk rows are listed. Raises a named error otherwise."""
        lst, logits, pos0 = info["lst"], info["logits"], info["pos0"]
        t, n = lst.shape[0], info["n"]
        info["kk"] = kk
        rows = torch.arange(pos0, pos0 + t, device=lst.device)
        nontrivial = (rows + 1) > kk
        info["nontrivial"] = nontrivial
        info["sel"] = nontrivial.nonzero().squeeze(1)
        if not bool(nontrivial.any()):
            info["kth"] = torch.zeros(0, 2, device=lst.device)
            for k in ("ties", "above", "zeros"):
                info[k] = torch.zeros(0, dtype=torch.int32, device=lst.device)
            return
        sel = info["sel"]
        valid_mask = torch.arange(n, device=lst.device)[None, :] <= rows[sel][:, None]
        sc = logits[sel, :n].masked_fill(~valid_mask, float("-inf"))
        srt = sc.sort(1, descending=True).values
        kth, nxt = srt[:, kk - 1], srt[:, kk]
        got = sc.gather(1, lst[sel].clamp(min=0).long())
        listed = lst[sel] >= 0
        lowest = got.masked_fill(~listed, float("inf")).min(1).values
        above = (sc > kth[:, None]).sum(1)
        above_listed = ((got > kth[:, None]) & listed).sum(1)
        bad = (lowest < kth) | (above_listed != above) | (listed.sum(1) != kk)
        if bool(bad.any()):
            i = int(bad.nonzero()[0])
            raise RuntimeError(f"the reference top-k kernel's list is not a valid top-{kk} of its scores at row {int(rows[sel][i])}: lowest listed {float(lowest[i])}, k-th {float(kth[i])}, above listed {int(above_listed[i])} of {int(above[i])}, listed {int(listed.sum(1)[i])}")
        info["kth"] = torch.stack([kth, nxt], 1)
        info["ties"] = (sc == kth[:, None]).sum(1).to(torch.int32)
        info["above"] = above.to(torch.int32)
        info["zeros"] = (sc == 0).sum(1).to(torch.int32)


def collect(info, x_in, attn, topk, pos0, t, big=True):
    """The taps of one DSA layer's pass, on the CPU. `info` and `attn` are `IdxRef.step`'s results, `x_in` the bf16 mixer input [t, 3072].
    Small (in the prompt's own tap file): `rows` (absolute positions whose list is not simply every earlier row), `list` (uint16, ascending; int32 when a mutant pads with -1),
    `kth` (the topk-th and next score), `ties` (rows scoring exactly the topk-th), `above` (rows scoring above it), `zeros` (rows scoring exactly 0),
    and for up to five sampled positions `sel_pos`, `sel_scores` [k, n] (-inf past the causal end), `sel_attn` [k, 4096], `sel_x` [k, 3072].
    Big (`big` key, ws only): `x_in` [t, 3072] bf16, `scores` (fp32, the causal scores of every listed row, rows concatenated; row r holds r+1
    values and the first row listed is position topk), `attn` [R, 4096] bf16 of the same rows."""
    n = info["n"]
    sel = info["sel"]
    out = {"rows": (sel + pos0).to(torch.int32).cpu()}
    lst = info["lst"][sel].sort(1).values
    assert bool(((lst >= 0).sum(1) == info["kk"]).all()), "a listed row does not hold exactly kk entries"
    # uint16 holds every row below 65536 (the safetensors reader of the engine has no signed 16-bit type); the top-k 2047 mutant's -1 padding needs int32.
    out["list"] = (lst.to(torch.uint16) if info["kk"] == topk else lst.to(torch.int32)).cpu()
    for k in ("kth", "ties", "above", "zeros"):
        out[k] = info[k].cpu()
    if t <= 8:
        rel = list(range(t))
    else:
        rel = sorted({r for r in (t - 1, t - 2, t // 2, max(0, topk - pos0), max(0, topk + 1 - pos0)) if 0 <= r < t})
    ri = torch.tensor(rel, device=attn.device)
    out["sel_pos"] = (ri + pos0).to(torch.int32).cpu()
    out["sel_scores"] = info["logits"][ri, :n].cpu()
    out["sel_attn"] = attn[ri].reshape(len(rel), 4096).float().cpu()
    out["sel_x"] = x_in[ri].float().cpu()
    if big and t > 8:
        rows = sel + pos0
        keep = torch.arange(n, device=attn.device)[None, :] <= rows[:, None]
        out["big"] = dict(x_in=x_in.cpu(), scores=info["logits"][sel, :n][keep].cpu(), attn=attn[sel].reshape(len(sel), 4096).cpu())
    return out


# ---------------------------------------------------------------------------------------------------------
# selftest: each piece above against an independent torch emulation, on random data (`idx_oracle.py selftest`)
# ---------------------------------------------------------------------------------------------------------
def _pow2_up(x):
    """The reference's `(bits + 0x7FFFFF) & 0x7F800000` (indexer.py:102) on an fp32 tensor."""
    return ((x.float().view(torch.int32) + 0x007FFFFF) & 0x7F800000).view(F32)


def selftest(a):
    import json

    from dump_taps import extract

    ref = IdxRef(a.ref, a.work, extract)
    dev, g = "cuda", torch.Generator(device="cuda").manual_seed(11)
    res = []

    def report(name, **kw):
        res.append(dict(check=name, **kw))
        print(json.dumps(res[-1]))

    # 1. q quantizer: payload, scale folded into the head weight
    q = (torch.randn(96, 4, 128, device=dev, generator=g) * 3).to(BF16)
    kw = (torch.randn(96, 132, device=dev, generator=g) * 0.5).to(BF16)
    w_in = kw[:, 128:]
    q8, w = ref.q_quant(q, w_in)
    qf = q.float()
    scale = _pow2_up(qf.abs().amax(-1) / 448.0)
    mine8 = (qf * torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)[..., None]).clamp(-448, 448).to(E4M3)
    mine_w = w_in.float() * scale * ref.weights_scale
    report("q_quant", payload_bit_equal=bool((mine8.view(torch.uint8) == q8[:, :4].view(torch.uint8)).all()), weight_bit_equal=bool((mine_w == w[:, :4]).all()), pad_heads_zero=bool((w[:, 4:] == 0).all() and (q8[:, 4:].view(torch.uint8) == 0).all()))
    # 2. k kernel: LayerNorm + quantize + paged write, read back through `index_keys`
    k = (torch.randn(200, 132, device=dev, generator=g) * 2 + 0.3).to(BF16)
    lw, lb = (torch.randn(128, device=dev, generator=g) * 0.3 + 1).to(BF16), (torch.randn(128, device=dev, generator=g) * 0.1).to(BF16)
    c = ref.new_cache()
    ref._grow(c, 200)
    ref.k_write(k[:, :128], lw, lb, c["ik"], torch.arange(200, device=dev, dtype=torch.int64))
    keys, ks = ref.index_keys(c, 200)
    ln = torch.nn.functional.layer_norm(k[:, :128].float(), (128,), lw.float(), lb.float(), 1e-6).to(BF16).float()
    sc = _pow2_up(ln.abs().amax(-1) / 448.0)
    mine = (ln / sc[:, None]).clamp(-448, 448).to(E4M3)
    report("k_write", scale_equal_fraction=float((sc == ks).float().mean()), payload_equal_fraction=float((mine.view(torch.uint8) == keys.view(torch.uint8)).float().mean()))
    # 3. top-k kernel on score rows with many exact ties (and short rows)
    for n in (100, 2048, 2049, 3000, 5000):
        m = 64
        x = torch.randn(m, (n + 63) // 64 * 64, device=dev, generator=g)
        x = (x * 4).round() / 4  # ties everywhere
        x[:, n:] = float("-inf")
        ends = torch.full((m,), n, dtype=torch.int32, device=dev)
        lst = ref.topk_rows(x.contiguous(), ends, 2048)
        info = dict(lst=lst, logits=x, pos0=n - 1, n=n)
        rows = lst.shape[0]
        # rows all end at n: reuse the validator row by row through a fake pos0 sequence
        ok = True
        for r in range(rows):
            one = dict(lst=lst[r : r + 1], logits=x[r : r + 1], pos0=n - 1, n=n)
            try:
                ref._validate(one, 2048)
            except RuntimeError as e:
                ok = False
                msg = str(e)
        distinct = bool(all(len(set(row[row >= 0].tolist())) == int((row >= 0).sum()) for row in lst.cpu()))
        report(f"topk_rows n={n}", valid_topk_all_rows=ok, indices_distinct=distinct, listed_min=int((lst >= 0).sum(1).min()), **({} if ok else dict(error=msg)))
    # 4. attention: the reference's bf16 and fp8 kernels against the listed-row torch math
    L, T = 3000, 8
    kk_ = (torch.randn(L, 256, device=dev, generator=g) * 2).to(BF16)
    vv_ = (torch.randn(L, 256, device=dev, generator=g) * 0.4).to(BF16)
    cc = ref.new_cache()
    ref._grow(cc, L)
    ref.fp8.write_fp8_rows(kk_, vv_, cc["kv"], torch.arange(L, device=dev, dtype=torch.int64), scale_floor=0.0)
    qq = (torch.randn(T, 16, 256, device=dev, generator=g) * 0.5).to(BF16)
    lists = torch.stack([torch.randperm(L - 1, device=dev, generator=g)[:2048] for _ in range(T)]).to(torch.int32)
    lists[3, 1500:] = -1  # a short list
    valid = (lists >= 0).sum(1, dtype=torch.int32)
    kv_rows = cc["kv"][0].unsqueeze(1)
    chunk = ref.mqa.triton_sparse_mqa_fp8_gather_bf16(kv_rows, torch.arange(L, device=dev, dtype=torch.int32))
    o_bf = torch.empty(T, 16, 256, dtype=BF16, device=dev)
    ref.mqa.triton_sparse_mqa_fwd(qq, chunk, lists.unsqueeze(1), ref.scale, None, valid, o_bf)
    o_fp = torch.empty(T, 16, 256, dtype=BF16, device=dev)
    ref.mqa.triton_sparse_mqa_fp8_fwd(qq, kv_rows, lists.unsqueeze(1), ref.scale, None, valid, o_fp)
    deq = chunk[:, 0].float()  # [L,512] K | V, bf16 values (exact products e4m3 x pow2)
    outs = []
    for r in range(T):
        li = lists[r][lists[r] >= 0].long()
        s = torch.einsum("hd,ld->hl", qq[r].float(), deq[li, :256]) * ref.scale
        p = torch.softmax(s, -1)
        outs.append(torch.einsum("hl,ld->hd", p, deq[li, 256:]))
    want = torch.stack(outs)
    rel = lambda x: float((x.float() - want).norm() / want.norm())
    report("sparse_mqa_vs_torch_listed_rows", bf16_kernel_rel_l2=rel(o_bf), fp8_kernel_rel_l2=rel(o_fp), kernels_rel_l2=float((o_bf.float() - o_fp.float()).norm() / want.norm()), kernels_bit_equal=bool((o_bf == o_fp).all()))
    # the reference top-k kernel on identical scores, four times: is the list reproducible, as a set and in its order? Rows end at 2,937..3,000
    # keys (a prompt pass at position 2,936 on), so the rows differ in length as they do in a dump.
    for name, zero_frac in (("no ties", 0.0), ("80 % of the scores exactly 0 and the rest negative: the 2048th score is 0, about 2,400 rows tie", 0.8)):
        t, n = 64, 3000
        sc = torch.randn(t, n, device=dev, generator=g)
        if zero_frac:
            sc = torch.where(torch.rand(t, n, device=dev, generator=g) < zero_frac, torch.zeros_like(sc), -sc.abs())
        ends = (n - t + 1 + torch.arange(t, device=dev, dtype=torch.int32)).contiguous()
        sc = sc.masked_fill(torch.arange(n, device=dev)[None, :] >= ends[:, None], float("-inf")).contiguous()
        runs = [ref.topk_rows(sc, ends, 2048).sort(1).values for _ in range(4)]
        raw = [ref.topk_rows(sc, ends, 2048) for _ in range(4)]
        report("topk_rows_reproducible", scores=name, rows=t, repeats_with_the_same_order=f"{sum(bool(torch.equal(a, raw[0])) for a in raw[1:])}/3",
               repeats_with_the_same_sets=f"{sum(bool(torch.equal(a, runs[0])) for a in runs[1:])}/3",
               rows_whose_set_changed=int((torch.stack(runs[1:]) != runs[0][None]).any(2).any(0).sum()))
    if ref.dg is None:
        report("mqa_logits_deepgemm_vs_port", skipped=str(ref.dg_note))
    else:  # DeepGEMM's own kernel against the fp64 port, on a prompt-sized causal span, a decode row and a short span
        for t, pos0 in ((300, 2300), (1, 2600), (64, 0)):
            n = pos0 + t
            q8 = (torch.randn(t, 32, HDIM, device=dev, generator=g) * 2).clamp(-400, 400).to(E4M3)
            q8[:, HEADS:] = 0
            keys = (torch.randn(n, HDIM, device=dev, generator=g) * 2).clamp(-400, 400).to(E4M3)
            ks = torch.exp2(torch.randint(-6, 2, (n,), device=dev, generator=g).float())
            w = torch.randn(t, 32, device=dev, generator=g)
            w[:, HEADS:] = 0
            got, want = ref._dg_logits(q8, w, keys, ks, pos0), ref._port_logits(q8, w, keys, ks, pos0)
            x = ref._dg_cross(got, want, torch.arange(pos0 + 1, n + 1, device=dev, dtype=torch.int32), 2048, pos0)
            report("mqa_logits_deepgemm_vs_port", t=t, pos0=pos0, deepgemm=ref.dg_info, **{k: v for k, v in x.items() if k not in ("t", "n", "pos0")})
    Path(a.out).write_text(json.dumps(dict(sha256=ref.sha, results=res), indent=1))


def report(a):
    """Per `*` layer and pass: shape and sanity of the stored lists, tie/zero statistics, and (pass 0, with the side file) how many scores
    sit within a relative band of the k-th score, which is what bounds the list overlap of any scorer with that much noise."""
    import json

    from safetensors import safe_open
    from safetensors.torch import load_file

    for name in a.which.split(","):
        small = load_file(str(Path(a.taps) / f"{name}.safetensors"))
        bigp = Path(a.taps) / f"{name}.idxbig.safetensors"
        big = safe_open(str(bigp), "pt") if bigp.exists() else None
        passes = sorted({int(k.split(".")[0][4:]) for k in small if ".idx." in k})
        for k in passes:
            layers = sorted({int(x.split(".")[2]) for x in small if x.startswith(f"pass{k}.idx.")})
            for si in layers:
                g = lambda f: small[f"pass{k}.idx.{si}.{f}"]
                rows, lst, ties, zeros, kth = g("rows").long(), g("list").to(torch.int32).long(), g("ties"), g("zeros"), g("kth")
                r = dict(prompt=name, pass_=k, layer=si, listed_rows=len(rows))
                if len(rows):
                    asc = bool((lst[:, 1:] > lst[:, :-1]).all())
                    causal = bool((lst.max(1).values <= rows).all() and (lst.min(1).values >= 0).all())
                    r.update(lists_strictly_ascending=asc, lists_causal=causal, entries=int(lst.shape[1]), ties_eq1_frac=float((ties == 1).float().mean()), ties_max=int(ties.max()),
                             zero_score_frac_mean=float((zeros.float() / (rows + 1).float()).mean()), kth_min=float(kth[:, 0].min()), kth_median=float(kth[:, 0].median()), kth_max=float(kth[:, 0].max()),
                             kth_gap_zero_rows=int((kth[:, 0] == kth[:, 1]).sum()))
                    if big is not None and k == 0:
                        sc = big.get_tensor(f"pass0.idx.{si}.scores")
                        off = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.long), rows + 1]), 0)
                        assert int(off[-1]) == sc.numel(), f"ragged scores hold {sc.numel()} values, the rows need {int(off[-1])}"
                        near = {d: 0.0 for d in (0.002, 0.005, 0.01, 0.02, 0.05)}
                        for i in range(0, len(rows), 8):  # every 8th row is enough for a mean
                            row = sc[off[i] : off[i + 1]]
                            t = abs(float(kth[i, 0]))
                            for d in near:
                                near[d] += float(((row - kth[i, 0]).abs() <= d * t).sum())
                        cnt = len(range(0, len(rows), 8))
                        r["rows_within_rel_band_of_kth_mean"] = {str(d): round(v / cnt, 1) for d, v in near.items()}
                print(json.dumps(r))


def compare(a):
    """Two tap sets of one prompt (a mutant against the unmutated dump): per pass the logits, and per `*` layer what the indexer taps say
    changed: the lists (rows with an identical list, mean overlap), the k-th score (ratio), the sampled score rows (ratio), the sampled
    attention rows (relative L2) and the mixer input (bit equality, which stays true: the indexer sits after the mixer's input)."""
    import json

    from safetensors.torch import load_file

    for name in a.which.split(","):
        A = load_file(str(Path(a.a) / f"{name}.safetensors"))
        B = load_file(str(Path(a.b) / f"{name}.safetensors"))
        passes = sorted({int(k.split(".")[0][4:]) for k in A if ".idx." in k})
        passes = [k for k in passes if f"pass{k}.idx" in " ".join(B)]
        for k in passes:
            la, lb = A[f"pass{k}.logits"].float(), B[f"pass{k}.logits"].float()
            print(json.dumps(dict(prompt=name, pass_=k, logits_bit_equal=bool((la == lb).all()), logits_max_abs=float((la - lb).abs().max()), top1_same=bool(la.argmax() == lb.argmax()))))
            for si in sorted({int(x.split(".")[2]) for x in A if x.startswith(f"pass{k}.idx.")}):
                ga = lambda f: A[f"pass{k}.idx.{si}.{f}"]
                gb = lambda f: B[f"pass{k}.idx.{si}.{f}"]
                r = dict(prompt=name, pass_=k, layer=si)
                ra, rb = ga("rows").long(), gb("rows").long()
                common = sorted(set(ra.tolist()) & set(rb.tolist()))  # the top-k 2047 mutant lists one more row (position 2047)
                r["rows_listed"] = [len(ra), len(rb)]
                if common:
                    ia = [i for i, x in enumerate(ra.tolist()) if x in set(common)]
                    ib = [i for i, x in enumerate(rb.tolist()) if x in set(common)]
                    xa, xb = ga("list").to(torch.int32).long()[ia], gb("list").to(torch.int32).long()[ib]
                    top = xa.shape[1]
                    inter = torch.tensor([len((set(p.tolist()) & set(q.tolist())) - {-1}) for p, q in zip(xa, xb)], dtype=torch.float32)
                    kt = (gb("kth")[ib, 0] / ga("kth")[ia, 0]).nan_to_num(1.0)
                    r.update(list_width=[int(xa.shape[1]), int(xb.shape[1])], lists_identical_rows=f"{int((inter == top).sum())}/{len(inter)}",
                             list_overlap_mean=float(inter.mean() / top), list_overlap_min=float(inter.min() / top), kth_ratio_min_max=[float(kt.min()), float(kt.max())])
                sa, sb = ga("sel_scores"), gb("sel_scores")
                fin = torch.isfinite(sa) & (sa != 0)
                if bool(fin.any()):
                    q = sb[fin] / sa[fin]
                    r["sel_scores_ratio_min_max"] = [float(q.min()), float(q.max())]
                r["sel_scores_bit_equal"] = bool((sa == sb).all())
                ta, tb = ga("sel_attn").float(), gb("sel_attn").float()
                r["sel_attn_rel_l2"] = float((ta - tb).norm() / ta.norm().clamp_min(1e-30))
                r["sel_x_bit_equal"] = bool((ga("sel_x") == gb("sel_x")).all())
                print(json.dumps(r))


def main():
    import argparse

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selftest")
    s.add_argument("--ref", required=True, help="dir holding vllm/ and csrc/ of the fork (the files this module names)")
    s.add_argument("--work", required=True)
    s.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--taps", required=True)
    r.add_argument("--which", default="p2500,p5000")
    c = sub.add_parser("compare")
    c.add_argument("a", help="the unmutated tap dir")
    c.add_argument("b", help="the mutant's tap dir")
    c.add_argument("--which", default="p2500")
    a = ap.parse_args()
    {"selftest": selftest, "report": report, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
