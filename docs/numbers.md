# Numbers

The README's [Status](../README.md#status-0318) shows one table for each of four common machines. This page holds every
other record. Every number here is a release check or a sitting of the runners in `tools/ref/`, with its machine and conditions.
The reference engines' rows are on
[rig-log's bench page](https://github.com/midagedev/rig-log/blob/main/docs/bloomery-bench.md) with their flags,
measured in the same sitting as ours (the Mac's in [its own log](https://github.com/midagedev/rig-log/blob/main/log/2026-10-25.md#mac-m4pro-xeng)). Conditions: [`performance.md`](performance.md#conditions-of-the-numbers).

## One RTX 5090 with a DGX Spark as the expert tier, 0.3.18

DeepSeek-V4.1-Flash `bq3km` + r8 on one RTX 5090 32 GB (32-core AVX2 host, 256 GB RAM), with a DGX Spark (GB10, 128 GB)
holding part of the expert tier over a direct 100 GbE link. The 0.3.18 `sm120a` archive's `bloomery-serve` at the
serving defaults (context unset, which plans 1,048,576); the Spark runs `tier_server` built from the same commit. The
two-machine rows add `--place bp`, `BLOOMERY_TIER_NODES=<node>:19000` and `BLOOMERY_CARD_BUDGET=53866M`, which puts
3,186 experts (53.4 GB) on the node and leaves 10,610 on the host; one card alone keeps 13,796 on the host. One fresh
server a row, 128 generated tokens, tok/s; a difference carries its 95 % interval.

| Where it runs | Rounds | Prompt 512 | Prompt 4,096 | Decode @ 512 | Decode @ 4,096 |
|---|---|---|---|---|---|
| one card + CPU | 4 | 307.06 | 489.71 | 70.09 | 51.00 |
| one card + CPU + node, `BLOOMERY_TIER_LINK=rdma` | 4 | 325.33 | 529.33 | 71.31 | 53.91 |
| difference | | +5.95 % ±2.34 | +8.09 % ±2.43 | +1.76 % ±2.85 | +5.70 % ±2.41 |

The link, in a second sitting of the same binary and plan (6 rounds):

| Tier link | Prompt 512 | Prompt 4,096 | Decode @ 512 | Decode @ 4,096 |
|---|---|---|---|---|
| `rdma` | 327.77 | 531.71 | 71.83 | 55.00 |
| `tcp` | 327.63 | 537.80 | 51.02 | 43.94 |
| `tcp` against `rdma` | −0.04 % ±2.53 | +1.15 % ±1.77 | −28.98 % ±12.20 | −20.11 % ±7.40 |

How much the node holds, in a third sitting (6 rounds, depth 512):

| Where it runs | Experts on the node | Prompt 512 | Decode @ 512 |
|---|---|---|---|
| one card + CPU | none | 305.31 | 70.25 |
| + node, `BLOOMERY_CARD_BUDGET=53866M` | 3,186 (53.4 GB) | 327.75 (+7.35 % ±2.23) | 71.00 (+1.06 % ±4.69) |
| + node, `BLOOMERY_CARD_BUDGET=90G` | 5,580 (93.6 GB) | 339.76 (+11.28 % ±2.66) | 71.22 (+1.38 % ±1.64) |

Reading:

- Over RDMA the node is worth 6 to 8 % of prompt rate and about 6 % of decode at depth 4,096; at depth 512 the decode
  difference is inside its interval. The node also takes 53.4 GB of experts off the host.
- Over TCP on the same link, decode is 20 to 29 % slower than over RDMA, and slower than one card alone. The rows
  scatter (41 to 64 tok/s at depth 512). The prompt pass does not move with the link.
- The routing default does most of the work on this row: with `BLOOMERY_ROUTE_RESIDENT_BONUS=0` the two-machine decode
  at depth 512 is 55.66 tok/s (−22.23 % ±1.45, 4 rounds). `BLOOMERY_NODE_LEND=0` reads 72.62 (+1.45 % ±1.36) on these
  one-request servers: a fresh server's first request waits for the lent experts to land (40 ms of host wait). A
  server that stays up is not measured on this binary.
- A larger node speeds the prompt (11 % at 93.6 GB) and does not move decode at depth 512: one expert visit on the
  node, with its trip, takes about as long as one on the host.
- With `BLOOMERY_CARD_BUDGET` unset the plan asks the node for every expert its memory holds (7,357 experts, 123.4 GB
  on the 128 GB machine), and in this sitting the node refused that load (`cuDevicePrimaryCtxRetain`: out of memory).
  Set a budget.

## RTX A6000 48 GB + RTX 3090 24 GB, 0.3.10

Large mixture-of-experts models on one workstation: an RTX A6000 48 GB and an RTX 3090 24 GB (at its 250 W cap),
32-core AVX2 host, 256 GB of RAM. Serving defaults: `--place` unset (it picks `bp`: the A6000 holds the model's stage,
the 3090 holds experts, the host runs the rest), every lever unset, no `--parallel`, `--ctx-size 4300`. Means of two
rounds, tok/s.

| Model | Prompt, 512 tokens | Prompt, 4,096 tokens | Decode at depth 512 | Decode at depth 4,096 |
|---|---|---|---|---|
| MiniMax-M3.1-Flash `UD-Q2_K_XL` (GGUF) | 160.16 | 165.92 | 28.63 | 29.41 |
| MiniMax-M3.1-Flash, NVFP4 folder | 129.08 | 131.56 | 21.12 | 19.53 |

## One request at the serving defaults, RTX A6000 (+ RTX 3090 for `bp`)

Every lever unset, no `--parallel`, `--ctx-size 16384`, greedy, thinking
off, one load per row, the release candidate's `bloomery-serve`; the release each row
was checked at is in its first column. Prompt sizes are the server's prompt tokens.

| Model, place (release) | Long prompt: tokens, prefill tok/s, first token | Decode after it | Short prompt decode |
|---|---|---|---|
| Qwen3.8 `UD-Q4_K_XL`, `a` (0.3.0) | 5,673, 1,693, 3.38 s | 75.1 tok/s | 86.3 tok/s |
| Qwen3.8 `UD-Q4_K_XL`, `bp` (0.3.1) | 5,673, 1,707, 3.35 s | 84.3 tok/s | 94.0 tok/s |
| Qwen3.6-35B-A3B `UD-Q4_K_XL`, unset → `a` (0.3.1) | 5,673, 7,083, 0.81 s | 115.0 tok/s | 117.5 tok/s |
| GLM-5.3-Flash `UD-IQ4_XS`, unset → `bp` (0.3.1) | 5,548, 172, 32.3 s | 35.1 tok/s | 35.0 tok/s |
| DeepSeek-V4.1-Flash `Q3_K_M`, unset → `a` (0.3.1) | 5,642, 403, 14.0 s | 41.9 tok/s | 42.7 tok/s |
| MiMo-V2.6-Flash `MXFP4`, unset → `a` (0.3.1) | 5,620, 104, 53.9 s | 34.8 tok/s | 36.1 tok/s |
| Nemotron 3.5 Bolt 74B-A9B `24GB`, unset → `a` (0.3.4) | 5,680, 2,716, 2.10 s | 87.5 tok/s | 88.7 tok/s |

## One RTX 3090 24 GB, on our workstation (the README's table through 0.3.14)

The README's table for this machine through 0.3.14, as it stood. The card left the workstation on 2026-11-16, so these rows are
not measured again; the README's table for our workstation is now the RTX 5090's.

**One RTX 3090 24 GB**, on our workstation (32-core AVX2 host, 256 GB of RAM, the 3090 at its 250 W cap): the tagged
0.3.10 tree at the serving defaults (`--place` unset, every lever unset, speculative drafts on where a model has one, no
`--parallel`, `--ctx-size 4300`). Means of two rounds; four for DeepSeek-V4.1-Flash and Qwen3.8-Flash-Next.

| Model | Where it runs | Prompt, 512 tokens | Prompt, 4,096 tokens | Decode at depth 512 | Decode at depth 4,096 |
|---|---|---|---|---|---|
| MiniMax-M3.1-Flash `UD-Q2_K_XL` | card + CPU | 105.16 | 97.56 | 23.41 | 20.40 |
| Flint 40B-A2.5B `UD-Q4_K_XL` | card + CPU | 879.20 | 750.19 | 87.86 | 85.84 |
| Nanbeige4.3-33B `Q4_K_M` | the whole model on the card | 745.46 | 693.76 | 24.22 | 23.23 |
| DeepSeek-V4.1-Flash `Q3_K_M` | card + CPU | 167.41 | 300.46 | 34.73 ¹ | 34.94 |
| GLM-5.3-Flash `UD-Q4_K_XL` | card + CPU | 178.99 | 204.47 | 30.06 | 26.18 |
| Qwen3.8-Flash-Next `UD-Q4_K_XL` | card + CPU | 736.66 | 1,662.72 ² | 83.36 | 74.34 |
| Qwen3.6-35B-A3B `Q4_K_M` | the whole model on the card | 5,123.05 | 6,652.24 | 188.31 | 180.68 |

¹ rounds from 31.90 to 40.67.

² the first round after a load read 1,440.33, the next three 1,735 to 1,739.

## One RTX 3090, two cards, and two requests at once (0.3.0)

Two requests at once (`--parallel 2`, both busy) after a 512-token prompt, decode tok/s of both together, and one
request's decode at depth 4096. Measured on 0.3.0 (2026-10-12), on a 32-core AVX2 host with 8 DDR4 channels and 256 GB
of RAM; the 3090 at a 250 W cap; the MTP draft off.

**One RTX 3090 24 GB**

| Model | Where it runs | Two requests, tok/s in total | Decode at depth 4096 | Prompt tok/s (P = 512 / 4096) |
|---|---|---|---|---|
| Qwen3-30B-A3B `Q4_K_M` | the whole model on the card | 252.5 | 164.1 | 6,496 / 6,801 |
| Qwen3.6-35B-A3B `Q4_K_M` | the whole model on the card | 257.3 | 181.8 | 5,766 / 6,685 |
| Qwen3.8-Flash-Next `UD-Q4_K_XL` | card + CPU | 64.3 ¹ | 51.5 ¹ | 502 / 664 ¹ |
| GLM-5.3-Flash `UD-Q4_K_XL` | card + CPU | 25.3 ² | 19.5 | 176 / 205 |
| DeepSeek-V4.1-Flash `Q3_K_M` | card + CPU | 33.5 | 26.9 | 195 / 376 |
| Nemotron 3.5 Bolt 74B-A9B `24GB` (0.3.4) | the whole model on the card | — ⁴ | 86.9 | 1,773 / 2,047 |

**RTX A6000 48 GB + RTX 3090 24 GB (`--place bp`)**

| Model | Two requests, tok/s in total | Decode at depth 4096 | Prompt tok/s (P = 512 / 4096) |
|---|---|---|---|
| DeepSeek-V4.1-Flash `Q3_K_M` | 56.1 | 39.0 | 233 / 398 |
| GLM-5.3-Flash `UD-Q4_K_XL` | 34.0 | 22.7 | 218 / 262 |
| Qwen3.8-Flash-Next `UD-Q4_K_XL` | — ³ | 90.5 | — / 1,777 |

¹ with `BLOOMERY_RESIDENCY=mid-p32-s1` · ² 29.1 with `BLOOMERY_RESIDENCY=mid-p0-s1` · ³ under `--place bp` the Qwen3.8
seat runs two requests in turn, a slot at a time · ⁴ the nemotron seat serves one slot. Bolt's rows are 0.3.4's
sittings (n=4, prompt at e92fa8bde, decode at 44495f0ba); on one RTX A6000 the same sittings read 87.4 tok/s at depth
4096 and 2,143 / 2,772 prompt tok/s.


## One RTX 3060 12 GB (0.3.0, WSL2)

One request at the serving defaults (`--ctx-size 16384`, every lever unset), 0.3.0's release tarball, an i7-12700F
desktop with 32 GB of RAM under WSL2, greedy, thinking off.

| Model | Long prompt: tokens, prefill tok/s, first token | Decode after it | Short prompt decode |
|---|---|---|---|
| Qwen3-30B-A3B `Q4_K_M`, card + CPU | 5,619, 103 ¹, 54.4 s | 38.8 tok/s | 40.4 tok/s |
| Qwen3.8-Flash-Next `UD-Q4_K_XL`, experts paged from NVMe ² | 5,673, 84.9, 66.8 s | 4.5 tok/s | 5.4 tok/s |

¹ 0.3.0's measurement: the prompt ran one row at a time on this load. 0.3.1 runs it in wide units; not re-measured
here. ² 0.3.1's release candidate with no flags at all: the plan chose one slot of 28,881 positions and pages 75 GB of
experts from NVMe through a 19 GB RAM arena; a paged plan runs with the MTP draft off. 0.3.0 refused this load at the
defaults.


## DGX Spark, Qwen3.8-Flash-Next on the FP4-Local and NVFP4 folders (0.3.10)

Measured by [@juliankang4](https://github.com/juliankang4) on one DGX Spark at 0.3.10: `nvidia/Qwen3.8-Flash-Next-FP4-Local`
and NVIDIA's NVFP4 folder as downloaded, the MTP draft from Unsloth's `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, 128
tokens, greedy, `cache_prompt` off, median of three rounds. Decode is 1000 / TPOT; prefill is prompt tokens / TTFT.
Two and four requests at once on the FP4-Local folder, and the slots and context each folder's plan held, are in the
two sections after this one; the current numbers are in [`dgx-spark.md`](dgx-spark.md).

| Prompt | Text | Decode, draft off | Decode, MTP on | First token, off / on | Prefill, draft off |
|---|---|---|---|---|---|
| 4K, FP4-Local | code | 30.8 | 54.2 | 1,984 / 2,053 ms | 2,065 |
| 4K, FP4-Local | English prose | 29.8 | 39.9 | 2,078 / 2,078 ms | 1,971 |
| 4K, NVFP4 | code | 22.7 | 47.9 | 2,112 / 2,215 ms | 1,939 |
| 4K, NVFP4 | English prose | 22.7 | 33.4 | 2,068 / 2,192 ms | 1,981 |
| 4K, `UD-Q4_K_XL` | code | not run | 50.0 | not run / 2.80 s | not run |
| 4K, `UD-Q4_K_XL` | English prose | not run | 35.2 | not run / 2.75 s | not run |

## DGX Spark, Qwen3.8-Flash-Next FP4-Local folder, one to four requests at once (`cb8d92eb`)

Measured by [@juliankang4](https://github.com/juliankang4) at main `cb8d92eb` on DGX Sparks (GB10, driver 595.84, CUDA
13.3 build, `sm_121a`), SM clock 2,424 to 2,476 MHz just after each server's requests. The MTP draft was the shared Q8_0
draft `unsloth/Qwen3.8-Flash-Next-GGUF` publishes, `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (revision
`766911a6`), set by `BLOOMERY_MTP_DRAFT`. The servers, one per request count:

```sh
# drafting off
BLOOMERY_DRAFT=off BLOOMERY_HOST_ROOM=100G \
  target/release/bloomery-serve -m <FP4-Local folder> --parallel 1 --ctx-size 33024
# MTP on (BLOOMERY_MTP_WIDTH is unset, which is `cost`)
BLOOMERY_DRAFT=mtp BLOOMERY_MTP_DRAFT=<draft>/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  target/release/bloomery-serve -m <FP4-Local folder> --parallel 1 --ctx-size 33024
# two and four requests at once: --parallel 2 --ctx-size 16896, --parallel 4 --ctx-size 17408
```

The load held 78.4 to 79.2 GB on the card and took 44 to 52 s from the local NVMe drive. Each request went to
`/v1/completions` with 4,096 token ids from a code corpus (`code-fn`) or an English prose corpus (`prose-en`),
`max_tokens` 128, streaming with usage, `temperature` 0, `top_k` 1 and `cache_prompt` false; no two requests shared a
prompt. Decode is the median over requests of 1000 / TPOT (ms), prefill the median of prompt tokens / TTFT, TTFT p50
the nearest-rank median. Total is the tokens generated after each request's first token, over the time from the
phase's first first token to its last token. Each value is the median of three rounds. Drafting off ran with
`BLOOMERY_HOST_ROOM=100G` (at that commit the load was refused by 0.6 GB without it; since
[#870](https://github.com/midagedev/bloomery/pull/870) the load reads fewer parts at once instead). The same
drafting-off servers on two Sparks agreed within 1.5 % in every cell. tok/s unless named:

| One request, 4,096-id prompt | Decode, off | Decode, MTP | TTFT p50 ms, off | TTFT p50 ms, MTP | Prefill, off | Prefill, MTP |
|---|---:|---:|---:|---:|---:|---:|
| `code-fn` | 30.4 | 55.7 | 1,916 | 2,003 | 2,135 | 2,045 |
| `prose-en` | 30.1 | 39.1 | 1,881 | 1,967 | 2,176 | 2,082 |

| Requests at once, 4,096-id prompts | Total, off | Total, MTP | Decode a request, off | Decode a request, MTP | TTFT p50 ms, off | TTFT p50 ms, MTP |
|---|---:|---:|---:|---:|---:|---:|
| 2, `code-fn` | 30.2 | 34.5 | 21.0 | 23.8 | 1,940 | 2,025 |
| 2, `prose-en` | 30.7 | 31.7 | 21.1 | 21.1 | 1,863 | 1,928 |
| 4, `code-fn` | 35.8 | 37.8 | 12.3 | 11.8 | 3,831 | 2,002 |
| 4, `prose-en` | 36.6 | 36.4 | 12.6 | 11.5 | 3,763 | 1,948 |

With MTP on and one request, a verify pass proposed 2.18 draft tokens on average and kept 58 % of them. The greedy
answers with MTP on and off were the same, character for character, in all 205 requests compared.

## DGX Spark, the slots and memory of Qwen3.8's folders (`--plan` at `0305ba7a`)

`bloomery-serve --plan` at main `0305ba7a` on one Spark (GB10, driver 595.84, `sm_121a`) with 115.5 to 116.6 GiB
`MemAvailable` before each plan. Need is the `need` record's bytes. A folder's KV cache was q8_0 at that commit (it is
f16 by default now). The MTP draft stayed on in every row that did not set `BLOOMERY_DRAFT=off`. The current table is in [`dgx-spark.md`](dgx-spark.md#4-requests-at-once-context-and-memory).

| Settings beside `-m <folder>` | FP4-Local: slots × context | FP4-Local: need | NVFP4: slots × context | NVFP4: need |
|---|---|---:|---|---:|
| none | 1 × 262,144 | 90.5 GB | 1 × 262,144 | 94.0 GB |
| `--parallel 2` | 2 × 262,144 | 98.7 GB | 2 × 262,144 | 102.3 GB |
| `--parallel 4` | 4 × 225,280 | 113.2 GB | 4 × 167,936 | 113.3 GB |
| `--parallel auto --slot-ctx 131072` | 4 × 131,072 | 107.4 GB | 4 × 131,072 | 110.9 GB |
| `--parallel auto --slot-ctx 65536` | 8 × 65,536 | 111.6 GB | 7 × 65,536 | 111.4 GB |
| `--parallel auto --slot-ctx 32768` | 8 × 32,768 | 98.3 GB | 8 × 32,768 | 101.9 GB |
| `BLOOMERY_DRAFT=off` | 1 × 262,144 | 88.5 GB | 1 × 262,144 | 90.9 GB |
| `BLOOMERY_DRAFT=off --parallel 4` | 4 × 262,144 | 112.4 GB | 4 × 233,472 | 113.4 GB |

## RTX 5090, Qwen3.6-35B-A3B whole on the card (0.3.10, by @juliankang4)

Measured by [@juliankang4](https://github.com/juliankang4) at 0.3.10 on native Linux with 126 GB of RAM, one request
at a time at the serving defaults, greedy, 128 tokens, median of three rounds.

| Model | ~4K prompt: prefill tok/s, first token | Decode after it |
|---|---|---|
| Qwen3.6-35B-A3B `Q4_K_M`, whole on the card | 14,249, 287 ms code; 14,298, 286 ms prose | 344.1 code, 344.2 prose |

## Contributors' cards: RTX 5090, DGX Spark (0.3.0, by @juliankang4)

One request at the serving defaults, measured by [@juliankang4](https://github.com/juliankang4) on their own hardware
at 0.3.0, greedy, thinking off, 256 tokens. Each row is their measurement on that card; the conditions, logs and tapes
are in [#46](https://github.com/midagedev/bloomery/issues/46). Their 0.3.9 DGX Spark work (prompts up to about twice
as fast) is in the [release notes](https://github.com/midagedev/bloomery/releases/tag/v0.3.9#from-our-contributors).

| Card | Model | ~4K prompt: prefill tok/s, first token | Decode after it | Short prompt decode |
|---|---|---|---|---|
| RTX 5090 32 GB | Qwen3.6-35B-A3B `Q4_K_M`, whole on the card | 14,937, 276 ms | 345.2 tok/s | 356.1 tok/s |
| RTX 5090 32 GB | Qwen3.8-Flash-Next `UD-Q4_K_XL` ¹ | 447, 9.12 s | 54.5 tok/s | 47.7 tok/s |
| DGX Spark (GB10) | Qwen3.6-35B-A3B `Q4_K_M`, whole | 4,576, 899 ms | 89.8 tok/s | 93.5 tok/s |
| DGX Spark (GB10) | Qwen3.8-Flash-Next `UD-Q4_K_XL`, whole, MTP draft on | 1,038, 4.11 s | 41.6 tok/s | 41.5 tok/s |

¹ with `BLOOMERY_HOST_ROOM=56G` on 64 GB of RAM: 0.3.0 refuses this load at the defaults.

## RTX 5090, Qwen3.6-35B-A3B with its MTP draft (by @juliankang4)

One RTX 5090 32 GB at a power limit of 400 W (the card's default is 600 W), measured by
[@juliankang4](https://github.com/juliankang4) on their own machine at `3ebdff767`: unsloth's
`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, which carries the model's next-token layer, with the MTP draft on
(`BLOOMERY_DRAFT=mtp`), `--parallel 1`, `--ctx-size 16896`, 4,096-id prompts (8 code and 8 English prose windows), 128
greedy tokens, one request at a time. Each value is the median of three rounds, each round the median of the 16
requests, the rounds' range in brackets. End-to-end is (prompt ids + generated ids) over the request's whole time.

| Metric | `3ebdff767` |
|---|---|
| Prefill, tok/s | 8,747.2 [8,743.6 to 8,754.5] |
| Decode, tok/s | 268.2 [268.1 to 268.3] |
| Time to first token, ms | 470 [470 to 471] |
| End-to-end, tok/s | 4,456.9 [4,442.6 to 4,457.1] |

Decode by corpus: code 282.8 tok/s, English prose 254.3 tok/s.

## Apple Silicon: M4 Pro, M3 Ultra, M5 Ultra (Qwen3.6-35B-A3B)

On an M4 Pro 48 GB (development loop, three rounds, tok/s): decode 101.2 and a 4,096-id prompt at 1,076.5 on the MLX
4-bit weights; 85.6 and 1,044.5 on the Q4_K_M file. mlx-lm and llama.cpp ran on the same files in the same sitting:
[their rows](https://github.com/midagedev/rig-log/blob/main/log/2026-10-25.md#mac-m4pro-xeng). On
[@avlp12](https://github.com/avlp12)'s machines at 0.3.9's Metal code, a 4,096-id prompt runs at 3,300 tok/s on an M3
Ultra and 5,972 on an M5 Ultra, whose neural accelerators run the prompt's GEMMs, and decode after 512 ids at 141–142
and 211–212 tok/s ([#593](https://github.com/midagedev/bloomery/issues/593)). The conditions of each row:
[`docs/mac.md`](mac.md#numbers).


