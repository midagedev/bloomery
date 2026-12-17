# tools/ref/mistral5 — oracle taps and fixture cut for Mistral 5 Nano (`mistral5`)

Reference numbers for NemoChonk-Nano-95B-A7B-Preview (consolidated checkpoint, `params.json` + `consolidated-*.safetensors`).
Two scripts, one machine each (a CUDA card with 20 GB free, the checkpoint in the page cache or on NVMe):

| file | what it does |
|---|---|
| `dump_taps.py` | `prompts` (token ids), `dump` (taps), `stats` (router statistics), `compare` (two dumps), `selfcheck` (the fork's Triton kernels against this code) |
| `cut.py` | numpy only: writes a small real-value folder in the same consolidated format |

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
| DSA (`*`) | K and V rows through the `fp8_ds_mla` row rule (e4m3 payload, pow2 scale per 128 values), dequantized to bf16; q bf16; fp32 base-2 softmax, p rounded to bf16 for the PV product. **The indexer is not modelled**: while a sequence has at most `dsa.topk` = 2048 positions every earlier row is selected, so the output does not depend on it; a longer sequence stops with a named error |
| router | `gate` in fp32, keys = `sigmoid(logit) + router_bias`, top 10 with ties to the lower index, weights = unbiased `sigmoid` of the picks / their sum * 3.16 |
| routed experts | latent 768 (bf16 `routed_expert_down_proj`) -> MXFP8 -> `w1` (MXFP4, fp32 GEMM) -> `relu(16 tanh(x/16))^2` in fp32 -> MXFP8 -> `w2` -> router weights, 10 slots summed in fp32, one rounding to bf16 -> `routed_expert_norm` (two roundings) -> `routed_expert_up_proj`. `update = routed + shared` summed in fp32 |
| head | `torch.mm(bf16 hidden, bf16 head^T, out_dtype=float32)` after the readout + final norm, as the fork's logits processor does |

Variants (sensitivity, not oracles): `--streams fp32` (fp32 residual streams, what Flash-size configs use), `--acts off` (no activation quantization, the Triton fallback's behaviour), `--mid bf16`
(the torch fallback's rounding point in the experts, no MXFP8 inside them). Mutations (`--mutate nibble|shortcut_post|gdp_steps1|no_retention`)
exist only for FAIL-first checks.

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
dump_taps.py selfcheck --fork <fork dir> --model cut --taps taps/real --prompts cut/prompts.cut.json --out selfcheck.json
```

A dump is deterministic on one machine (two full runs of every dump in this folder, all passes, are bit-equal: residuals, router picks, logits).
Torch 2.16.0+cu132, RTX 5090 (sm_120), `--timing` shows where the wall goes. With the checkpoint in the page cache: dense trunk to the card 1 s;
prompt pass 2.7 s (T=8), 6.8 s (T=64), 15.9 s (T=300); 0.5 s per decode step. At T=300 the passes touch 8575 experts (3.34 MB each, 28.7 GB, derived)
that are gathered on the host and copied to the card: 5.5 s warm, 16.9 s when part of the checkpoint had left the page cache (that pass took 27.7 s);
the per-token GDP recurrence is 2.2 s, the MXFP4 dequantization 1.6 s. Keep the checkpoint resident, or expect the cold-cache figure.
