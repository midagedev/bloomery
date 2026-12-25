# tools/ref/mistral5 — oracle taps and fixture cut for Mistral 5 Nano (`mistral5`)

Reference numbers for NemoChonk-Nano-95B-A7B-Preview (consolidated checkpoint, `params.json` + `consolidated-*.safetensors`).
The scripts, one machine each (a CUDA card with 20 GB free, the checkpoint in the page cache or on NVMe):

| file | what it does |
|---|---|
| `dump_taps.py` | `prompts` (token ids), `dump` (taps), `stats` (router statistics), `compare` (two dumps), `selfcheck` (the fork's Triton kernels against this code) |
| `cut.py` | numpy only: writes a small real-value folder in the same consolidated format; its usage has the command of the Flash's fixture (`mistral5-flash`) |
| `synth_flash.py` | numpy only: the Flash's fixture with seeded weights, through `cut.py`'s own cut over the recorded names, types and shapes, for a machine without the checkpoint |
| `tap_spread.py` | how far two dumps of one prompt are from each other, in the statistics the host gate judges by (an oracle against its rerun or a variant) |
| `idx_oracle.py` | the DSA indexer and the listed-row attention past 2,048 positions, run from the fork's own kernels (see "The indexer past 2,048 positions"); `selftest`, `report`, `compare` |
| `idx_prompts.py` + `idx_text/` | the 2,500- and 5,000-id prompts (`prompts_idx.json`): English, code, Korean and (8 short paragraphs written for this) French, German, Spanish, Japanese |

The oracle is a plain-torch transcription of Mistral's vLLM fork (commit 16916ca, `vllm/models/mistral/mistral_large5/nvidia`).
The fork has no runnable pure-torch model (its model code needs the vLLM runtime and sm100 kernels), so the transcription
follows the fork line by line (`REF:` tags in `dump_taps.py`) and `selfcheck` runs the fork's own Triton kernels on the same
card next to it. The vLLM fork itself was not run (no sm_120 build of its custom ops; see the round report).

## Code path that produced the taps (`path` in every manifest)

| piece | what is computed |
|---|---|
| wide residual | 3 streams in **bf16**: the reference takes `bool(getattr(config, "residual_in_fp32", False))` (`model.py:700`), this checkpoint's `params.json` has no such key and the config adapter never sets one (the reference's tests: flash True, nano False), so the stream dtype is the model dtype. Read: `sum_s bf16(sigmoid(read_logit_s)) * x_s` (fp32 fma), the mix rounded to bf16, RMSNorm in fp32 with one final rounding. Write: `fma(update, 2 sigmoid(write_logit), x * (1 - 0.1 sigmoid(-retention_logit)))` in fp32, then one rounding of each stream to bf16 (RNE), as the fused kernel does. `--streams fp32` is the explicit variant (`taps/var_streams_fp32/`); `--streams auto` (default) follows `params.json` |
| FP8 linears (DSA q/k/v/o, indexer `wq_b`, shared experts, dense FFN) | weight = `e4m3(w / pow2 scale) * scale` (the fork's loader), activation = dynamic MXFP8 (**on**: e4m3, ue8m0 per 32, ceil-pow2 of amax/448), GEMM as an fp32-accumulating product of the exactly representable operands, bf16 out |
| GDP (`M`) | bf16 projections, conv4+SiLU, L2-normalized q/k, `g = -exp(A_log) softplus(decay + dt_bias)`, 3 Householder steps per token with the decay applied once, exact fp32 recurrence, `RMSNormGated(group 64, norm after the gate)`, bf16 `wo` |
| DSA (`*`) | K and V rows through the `fp8_ds_mla` row rule (e4m3 payload, pow2 scale per 128 values), dequantized to bf16; q bf16; fp32 base-2 softmax, p rounded to bf16 for the PV product. Up to `dsa.topk` = 2048 positions every earlier row is selected, so the output does not depend on the indexer and this transcription is used (`--indexer auto`). Past 2048 positions the indexer, its top-k and the listed-row attention run through `idx_oracle.py` (the fork's own kernels, below); `--indexer off` past 2048 stops with a named error |
| router | `gate` in fp32, keys = `sigmoid(logit) + router_bias`, top 10 with ties to the lower index, weights = unbiased `sigmoid` of the picks / their sum * 3.16 |
| routed experts | latent 768 (bf16 `routed_expert_down_proj`) -> MXFP8 -> `w1` (MXFP4, fp32 GEMM) -> `relu(16 tanh(x/16))^2` in fp32 -> MXFP8 -> `w2` -> router weights, 10 slots summed in fp32, one rounding to bf16 -> `routed_expert_norm` (two roundings) -> `routed_expert_up_proj`. `update = routed + shared` summed in fp32 |
| head | `torch.mm(bf16 hidden, bf16 head^T, out_dtype=float32)` after the readout + final norm, as the fork's logits processor does |

| DSA indexer (`*`, past 2048 positions) | `LayerNorm(3072, eps 1e-6)` of the bf16 mixer input -> MXFP8 `wq_b` -> 4 heads x 128; `wk` and `weights_proj` (one bf16 linear on the mixer input) -> key 128 + 4 head weights; the fork's fused kernels quantize the query (ue8m0 per head, head weights scaled by `128^-0.5 * 4^-0.5`) and write the layer-normed, e4m3 keys with pow2 scales; scores `sum_h w_h relu(q_h . k_j) kscale_j`; the fork's top-k kernel takes 2048 of them; attention reads only the listed rows. Both amax floors are 0 and the eps is `dsa.norm_eps` (the config adapter, `transformers_utils/configs/mistral.py:604-615`); the `1e-10` defaults in `indexer.py:55-56` do not apply |

Variants (sensitivity, not oracles): `--streams fp32` (fp32 residual streams, what Flash-size configs use), `--acts off` (no activation quantization, the Triton fallback's behaviour), `--mid bf16`
(the torch fallback's rounding point in the experts, no MXFP8 inside them). Mutations (`--mutate nibble|shortcut_post|gdp_steps1|no_retention|fit_scale`)
exist only for FAIL-first checks.

`--weights mxfp8` rounds the matrices a bloomery load holds as MXFP8 (the seven dense ones of every `M` mixer)
before the products read them: each 32 values of a row under the smallest power of two that keeps the largest at or below 448, the
payload E4M3 with ties to even, the rule the activations take (`mx8_quant`), written here from the format and not from bloomery's
packer. The result is exact in bf16, so every product stays the one above. `path.weights` in the manifest names it, and the taps hold
`fit.sha256.<tensor>`: the sha256 of each rounded matrix's bf16 words (row-major, little-endian) as eight i32. `fit_scale` puts one
block of `layers.0.attention.wq.weight` under a scale one power too high. The default, `stored`, multiplies by the checkpoint's words.
`--weights e2m3` holds every matrix of the six-bit load (the seven of an `M` mixer, the FP8-trained ones, the draft's, the head) as
E2M3 under a power of two a 32, fitted from the checkpoint's bf16 values (`e2m3_qdq`: the scale of least squared error of three), with
their digests beside; the frozen sets over it are `ref_mistral5_fit6_*`.
The frozen sets over `mxfp8` are `ref_mistral5_fit_*`; those over `stored` keep their names (`ref_mistral5_cut`, `_real`, ...).

## Tap layout (`<dump>/<prompt>.safetensors`, manifest `<prompt>.json`)

`pass0` is the prompt pass over all `T` tokens (taps at the last position, router taps at every position); `pass k`
(k = 1..4) is the decode step that feeds `gen_ids[k-1]` at position `T + k - 1`, one token at a time, with the GDP and KV state carried over.

| key | shape / dtype | meaning |
|---|---|---|
| `prompt_ids` | `[T]` i32 | token ids (tekken, BOS first) |
| `gen_ids`, `argmax_ids` | `[5]` i32 | tokens fed at the decode steps (the model's own argmax unless teacher-forced, see `teacher_forced` in the manifest), and the argmax after each pass |
| `passK.resid` | `[72, 3, 3072]` f32 | the 3 streams after sublayer write `i` (index = the pattern character's position), last position; bf16 values stored as f32 (manifest `path.streams`) |
| `passK.update` | `[72, 3072]` f32 | what sublayer `i` wrote (bf16 values; for `E` the fp32 sum routed + shared) |
| `passK.final_hidden` | `[3072]` f32 | readout + final norm, bf16 values |
| `passK.logits`, `top20_ids`, `top20_val` | `[V]` f32, `[20]` i32, `[20]` f32 | full fp32 logits; `V` = 262144 for the real model |
| `passK.router_ids.E`, `router_w.E`, `router_margin.E` | `[T_k,10]` i32, `[T_k,10]` f32, `[T_k]` f32 | picks (descending key order), weights, and key(10th) - key(11th); `E` = sublayer index of the `E` character (manifest `moe_tags`) |
| `pass0.resid_all.i` (p8 only, `--all-pos-p8`) | `[8, 3, 3072]` f32 | streams after sublayer `i` at every position |

Prompts (`prompts.json`, tekken ids): `p8` and `p64` are prefixes of the Gettysburg Address, `p300` = 100 tokens of it + 100 of a Python snippet +
100 of French prose (a mixed prompt, so the router statistics are not those of one domain). The model continues them correctly
(`' fathers brought forth on this'`, `' are met on a great'`), which is the whole-stack check that a transcription error would break.

## The indexer past 2,048 positions (`idx_oracle.py`)

At 8, 64 and 300 ids the top-2048 list is every earlier row, so an indexer error changes nothing in those taps. `dump --indexer auto` (default)
therefore runs the fork's own kernels for every `*` layer once a sequence passes 2048 positions (`--indexer on` at every length, for checks;
`--indexer off` is the old behaviour with a named error). The sequence has to be built from position 0 through this path (the index-key cache
cannot be rebuilt from the transcription's K/V state). Which part is the fork's code executing and which is a port is in every manifest
(`idx.executes`) and in the module docstring:

| part | status |
|---|---|
| `indexer.py` `_fused_indexer_q_quant_scale_kernel`, `_fused_indexer_k_norm_cache_kernel` (+ helpers) | the fork's Triton code, copied function by function (as `selfcheck` does) and run |
| `sparse_mqa_fp8_cache.py` `write_fp8_rows`; `sparse_mqa_triton.py` `triton_sparse_mqa_fp8_gather_bf16`, `triton_sparse_mqa_fwd` (prompt pass), `triton_sparse_mqa_fp8_fwd` (decode step) | the fork's files, loaded unchanged behind two shim modules (`vllm.triton_utils`, `vllm.utils.platform_utils`) |
| `top_k_per_row.cu` lines 1-735 (`topKPerRowPrefill`) | the fork's CUDA, compiled by nvcc as it is (stub headers; sm_120); a 20-line `extern "C"` launcher mirrors the host function at lines 925-956 |
| `deep_gemm.fp8_fp4_mqa_logits` (the scores) | DeepGEMM at the commit vLLM pins (`462baad0`), its sm120 kernel, built as a Torch extension and JIT-compiled by nvcc on the first call; used when built (`--idx-scorer auto`), see below |
| the same scores as an fp64 torch einsum | a port of the semantics the fork's own test states (`tests/kernels/attention/test_deepgemm_attention.py:79-103`); the scorer with `--idx-scorer port` or when DeepGEMM is not built, and otherwise the cross-check recorded per layer and pass (`idx.dg_vs_port`) |
| `F.layer_norm` for the indexer's query input | torch's, which is what the fork's `LayerNorm.forward_native` calls |
| `top_k_per_row_decode`, the persistent and DeepSelect top-k, `fused_mqa_topk` | not modelled: decode steps use the prefill kernel on the one row; every one of these leaves ties at the k-th score undefined |

Tap keys (per pass `K` and `*` sublayer `i`; a row is a query position whose list is not simply every earlier row):

| key | shape / dtype | meaning |
|---|---|---|
| `passK.idx.i.rows` | `[R]` i32 | those positions |
| `passK.idx.i.list` | `[R, 2048]` u16 | the kernel's list, key positions ascending (i32 with -1 padding for the top-k 2047 mutant) |
| `passK.idx.i.kth` | `[R, 2]` f32 | the 2048th and the 2049th score |
| `passK.idx.i.ties`, `above`, `zeros` | `[R]` i32 | rows scoring exactly the 2048th score, rows scoring above it, rows scoring exactly 0 |
| `passK.idx.i.sel_pos`, `sel_scores`, `sel_attn`, `sel_x` | `[S]`, `[S, n]`, `[S, 4096]`, `[S, 3072]` | for up to five positions (all of them when the pass has at most 8): the scores (-inf past the causal end), the listed-row attention before `wo`, and the mixer input |

`<prompt>.idxbig.safetensors` (machine-local, not copied: p2500 ~0.2 GB, p5000 ~0.8 GB) holds, under the same key names: `x_in` `[T, 3072]` bf16 (the mixer
input of every position, so the host's indexer can be driven layer by layer without the rest of the model), `scores` (fp32, the causal scores of every row
in `rows`, concatenated; row `r` holds `r + 1` values, and the first listed row is position 2048, so row `r` starts at `r(r+1)/2 - 2048*2049/2`) and `attn`
`[R, 4096]` bf16. Passes after the prompt pass have no side file arrays (one row each; `sel_*` hold them).

**Ties.** Seven of the eight `*` layers have one row at the 2048th score (`ties` 1; 2 in a few rows). Layer 39 does not: per row, 3 to 40 % (median 16 %) of the causal scores at 2,500 ids and
0.2 to 63 % (median 23 %) at 5,000 ids are exactly 0 (a key for which every head's relu is 0, derived from the formula), so the 2048th score is 0 in most rows and `ties` reaches 919 at 2,500 ids
(352 of 452 rows have ties) and 2,778 at 5,000 ids (638 of 2,952 rows; figures of the final `real_idx`). The kernel then
takes an arbitrary subset of the tied rows, so a list can only be judged as "a valid top-k of the scores" (listed rows score at least the 2048th, every row scoring more is listed),
not by overlap. `idx_oracle.py` raises a named error if the kernel's own list fails that test on its own scores, and `attn::is_valid_top_k` is the host's counterpart.

**A dump past 2,048 positions is not reproducible.** The kernel returns each list in a different order on every call (`selftest`: `topk_rows_reproducible`), and the tied subset
varies too. The attention sums in list order, so a rerun of the same dump differs from the first by bf16 rounding in the attention (relative L2 4.3e-4 at the first `*`
layer, between the final `real_idx` p2500 and the dump before it) and then, through the noise-sensitive router, by much more further down. Measured on `p2500` (`tap_spread.py`, `idx_oracle.py compare`; one dump against its rerun, 2026-12-18): first `*` layer: lists identical, attention rel L2 4.3e-4; pass 0 over the whole model: residual `l2` up to 0.33, router picks changed in 8,774 of 70,000 rows, logits max |delta| 2.40, cosine 0.9955, top-1 the same. The dumps of `p8`, `p64`, `p300` (no indexer path) stay bit-reproducible.
Whole-model comparisons against these taps therefore have the oracle's own rerun difference as a floor, and the per-layer comparison (`host_indexer_against_the_taps`, which drives
the host's indexer with the oracle's own mixer inputs) is the sharp one.

**Building DeepGEMM privately** (no root, nothing installed into the oracle venv; the distro's `libdw-dev` headers are unpacked into a private dir because
`deep_jit` only `dlopen`s `libdw.so.1` but includes `elfutils/libdwfl.h`; its `setup.py` needs `wheel` and `packaging`, so the one extension is built with the same flags without it):

```
git clone https://github.com/vllm-project/DeepGEMM && cd DeepGEMM && git checkout 462baad06ad20b42a4b59d2f79959e5b11a08aa3 && git submodule update --init --depth 1
ln -sfn $PWD/third-party/cutlass/include/cutlass deep_gemm/include/cutlass; ln -sfn $PWD/third-party/cutlass/include/cute deep_gemm/include/cute
apt-get download libdw-dev libelf-dev && for d in *.deb; do dpkg -x $d debs; done
DG_EXTRA_INC=$PWD/debs/usr/include CUDA_HOME=/usr/local/cuda-13.3 PATH=/usr/local/cuda-13.3/bin:$PATH python dg_build.py   # in this folder's tools/ref/mistral5/dg_build.py
```

Mutants for FAIL-first (`dump --mutate`): `idx_heads` (head weights replaced by ones), `idx_kscale` (key scale exponent one too high: every score doubles, the lists
and the attention do not change, only the score taps do, up to the list-order noise above), `topk2047` (one entry fewer per list). `idx_oracle.py compare A B` prints, per pass and layer, what changed.

## Tap sets of the indexer round (`/root/chonk/oracle/taps/` on ws)

| set | prompts | steps | what it is | ws size |
|---|---|---|---|---|
| `real_idx` | p2500, p5000 | 4 | the oracle: acts on, DeepGEMM-scored, `.idxbig` side files (185 MB, 772 MB) | 1.1 G |
| `cut_idx` | p2500, p5000 | 4 | the 7-sublayer cut (`cut.py --vocab-from taps/real_idx`), `--feed-from taps/real_idx` | 133 M |
| `real_idx_actsoff` | p2500, p5000 | 4 | `--acts off`: the oracle without MXFP8 activation quantization (less noise) | 1.1 G |
| `mut_idx_heads`, `mut_idx_kscale`, `mut_topk2047` | p2500 | 1 | oracle mutants for FAIL-first | 208 M, 208 M, 222 M |
| `real_idx_prev` | p2500 | 4 | the dump before the final `real_idx` (main file only), for `tap_spread.py` | 45 M |

The small ones (`real_idx` and `cut_idx` main files and manifests, `prompts_idx.json`, `cut_idx/prompts.cut.json`) are copied to the specs folder; the `.idxbig` files and the rest stay on ws.

## Fixture cut

`cut.py --sublayers 7 --experts all --vocab-from ... --prompts ...` gives `M-M-M*E` (3 GDP, 2 dense FFN, 1 DSA, 1 MoE with all 512
experts): 2.55 GB, 3 shards. Because the original names, indices and expert numbering are kept, its residual taps at sublayers 0..6
are **bit-equal** to the real model's on the same token ids (`compare --sublayers 7`; the decode passes need `--feed-from`, since the
cut's own argmax differs). The vocabulary is cut to the ids the prompts, the real top-20 lists and the first 1000 ids touch (1336 rows,
renumbered ascending; `cut.json` `vocab_map` gives the original ids, `prompts.cut.json` the prompts in the new space).
`--experts K` keeps the K most-picked experts per layer and cuts the router rows to match (a self-consistent smaller MoE, not a prefix).

## Reproduce

```
dump_taps.py prompts prompts.json
dump_taps.py dump --model /models/NemoChonk-Nano-95B-A7B-Preview --prompts prompts.json --out taps/real --which p8,p64,p300 --steps 4 --all-pos-p8
dump_taps.py stats --taps taps/real --out taps/real/router_stats_p300.json
cut.py --src /models/NemoChonk-Nano-95B-A7B-Preview --dst cut --sublayers 7 --experts all --vocab-from taps/real:p8,p64,p300 --prompts prompts.json
dump_taps.py dump --model cut --prompts cut/prompts.cut.json --out taps/cut --which p8,p64,p300 --steps 4 --all-pos-p8 --feed-from taps/real
dump_taps.py dump --model /models/NemoChonk-Nano-95B-A7B-Preview --prompts prompts.json --out taps/var_streams_fp32/real --which p8,p64,p300 --steps 4 --all-pos-p8 --streams fp32
dump_taps.py compare taps/real taps/cut --sublayers 7
idx_prompts.py --corpus <dir with en/ code/ ko/> --text idx_text --out prompts_idx.json   # p2500 and p5000
idx_oracle.py selftest --ref <fork files dir> --work work --out selftest.json
dump_taps.py dump --model /models/NemoChonk-Nano-95B-A7B-Preview --prompts prompts_idx.json --out taps/real_idx --which p2500,p5000 --steps 4 --timing
cut.py --src /models/NemoChonk-Nano-95B-A7B-Preview --dst cut_idx --sublayers 7 --experts all --vocab-from taps/real_idx:p2500,p5000 --prompts prompts_idx.json
dump_taps.py dump --model cut_idx --prompts cut_idx/prompts.cut.json --out taps/cut_idx --which p2500,p5000 --steps 4 --feed-from taps/real_idx
dump_taps.py dump --model /models/NemoChonk-Nano-95B-A7B-Preview --prompts prompts_idx.json --out taps/real_idx_actsoff --which p2500,p5000 --steps 4 --acts off
dump_taps.py dump ... --out taps/mut_idx_heads --which p2500 --steps 1 --mutate idx_heads      # also idx_kscale, topk2047
idx_oracle.py report --taps taps/real_idx --which p2500,p5000
idx_oracle.py compare taps/real_idx taps/mut_idx_kscale --which p2500
tap_spread.py taps/real_idx_prev taps/real_idx --which p2500        # an oracle against its own rerun (the dump above, run twice)
tap_spread.py taps/real_idx_actsoff taps/real_idx --which p2500     # rounding alone
# the host side (ws, no card): BLOOMERY_M5_FOLDER=<folder> BLOOMERY_M5_TAPS=taps/real_idx BLOOMERY_M5_PROMPTS=p2500,p5000 \
#   cargo test -p bloomery-model-hf --release --test mistral5_host host_indexer -- --ignored --nocapture
dump_taps.py selfcheck --fork <fork dir> --model cut --taps taps/real --prompts cut/prompts.cut.json --out selfcheck.json
```

A dump of `p8`, `p64`, `p300` is deterministic on one machine (two full runs of every dump in this folder, all passes, are bit-equal: residuals, router picks, logits); a dump past 2,048 positions is not (above).
Torch 2.16.0+cu132, RTX 5090 (sm_120), `--timing` shows where the wall goes. With the checkpoint in the page cache: dense trunk to the card 1 s;
prompt pass 2.7 s (T=8), 6.8 s (T=64), 15.9 s (T=300); 0.5 s per decode step. At T=300 the passes touch 8575 experts (3.34 MB each, 28.7 GB, derived)
that are gathered on the host and copied to the card: 5.5 s warm, 16.9 s when part of the checkpoint had left the page cache (that pass took 27.7 s);
the per-token GDP recurrence is 2.2 s, the MXFP4 dequantization 1.6 s. Keep the checkpoint resident, or expect the cold-cache figure.
