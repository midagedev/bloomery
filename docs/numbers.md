# Numbers

The README's [Status](../README.md#status-0411) shows the headline numbers across RTX 5090, DGX Spark, and Apple Silicon. This page holds every
other record, detailed corpus breakdowns, and release-specific A/B sittings. Every number here is a release check or a sitting of the runners in `tools/ref/`, with its machine and conditions.
The reference engines' rows are on
[rig-log's bench page](https://github.com/midagedev/rig-log/blob/main/docs/bloomery-bench.md) with their flags,
measured in the same sitting as ours (the Mac's in [its own log](https://github.com/midagedev/rig-log/blob/main/log/2026-10-25.md#mac-m4pro-xeng)). Conditions: [`performance.md`](performance.md#conditions-of-the-numbers).

## Hadamard-rotated KV cache quantization (RTX 5090 32 GB)

Measured on workstation `ws` (NVIDIA GeForce RTX 5090 32 GB, `sm_120`, `ptxas 13.3.73`, 256 GiB host RAM), release
`bloomery-serve` binary with `--cache-type-k` (`-ctk`) and `--cache-type-v` (`-ctv`). All 26 hot prefill/decode/append
kernels across H128, MLA-512, and GQA-256 compile with **0 bytes PTX spill** on `sm_120` (all 3 GPU parity test suites
`hw_kv_quant_{h128,mla512,gqa}_matches_f16_reference` pass with 0 faults).

### GPU kernel cosine similarity vs `f16` reference (`bloomery-gpu --lib hw_kv_quant_`)

| Kernel family | Seats | `q8_0` | `k=q8_0 / v=hq4` | `hq4_1` | `hq4` | `hq3` |
|---|---|---:|---:|---:|---:|---:|
| **H128** (`no-turn` / `Neox`) | `glimmer`, `flint`, `ergo` | 0.999994 / 0.999981 | 0.999586 / 0.998535 | 0.999697 / 0.998900 | 0.999523 / 0.998430 | 0.997892 / 0.992822 |
| **MLA-512** (`dense` & `sparse`) | `ds41`, `glm` | 0.999984 | — *(single latent)* | 0.998914 | 0.998500 | 0.993230 |
| **GQA HEAD=128** (`dec` / `pre`) | `qwen3` | 0.999999 | 0.999018 | 0.999333 | 0.998906 | 0.994958 |
| **GQA HEAD=256** (`p4` / `QSA sel`, gated) | `qwen38`, `qwen3` | 0.999999 | 0.999669 / 0.999664 | 0.999746 / 0.999742 | 0.999608 / 0.999602 | 0.998133 / 0.998106 |

### Real-model KV footprint & live serving (RTX 5090 32 GB, `--cache-ram 4096`, greedy)

Each live run served a 2-turn long-document 4-fact recall test (`ORION-7492-DELTA`, `8831-KESTREL`, `BOREALIS-914`,
`14.2 ms`; Turn 2 reuses the cached prefix). Every row below achieved **4/4 exact recall** with 0 faults.

**Qwen4-35B-A3B `UD-Q4_K_XL` (34 GB, whole card + MTP38 draft):** live at `--ctx 32768`, Turn 1 = 6,182 prompt tokens,
Turn 2 = 4,096 cached + 2,084 prompt tokens; `1M` KV column from `--plan --parallel 4 --slot-ctx 262144` (`host_kv_grow`).

| KV format | 4×256K (1M) KV bytes | Savings *(derived)* | Turn 1 prefill (tok/s) | Turn 1 / Turn 2 decode (tok/s) | Recall |
|---|---:|---:|---:|---:|---|
| `f16` | 20.80 GB | — | 12,715.2 | 373.9 / 427.4 | 4/4 |
| `q8_0` | 10.74 GB | −48.4 % (1.94×) | 12,203.6 | 357.8 / 428.6 | 4/4 |
| `k=q8_0 / v=hq4` | 8.05 GB | −61.3 % (2.58×) | 7,095.8 | **374.6** / 397.6 | 4/4 |
| `hq4_1` | 6.04 GB | −71.0 % (3.44×) | 5,469.3 | 303.9 / 399.0 | 4/4 |
| `hq4` | 5.37 GB | −74.2 % (3.88×) | 5,463.1 | 326.3 / 379.6 | 4/4 |
| `hq3` | **4.03 GB** | **−80.6 % (5.17×)** | 5,502.3 | 314.4 / 374.9 | 4/4 |

**GLM-5.3-Flash `UD-Q4_K_XL` (186 GB, RTX 5090 + host MoE):** live at `--ctx 32768`, Turn 1 = 3,408 prompt tokens,
Turn 2 = 3,072 cached + 328 prompt tokens; `card_experts` column from `--plan --ctx 131072`.

| KV format | GPU experts @ 128K (`--plan`) | Freed VRAM for experts | Turn 1 prefill (tok/s) | Turn 1 / Turn 2 decode (tok/s) | Recall |
|---|---:|---:|---:|---:|---|
| `f16` | 1,224 (18.77 GB) | — | 213.9 | 25.6 / 26.5 | 4/4 |
| `q8_0` | 1,270 (19.48 GB) | +0.71 GB (+46 exp) | 209.8 | 25.1 / 27.1 | 4/4 |
| `hq4_1` | 1,292 (19.81 GB) | +1.04 GB (+68 exp) | **218.9** | **26.6** / 28.0 | 4/4 |
| `hq4` | 1,295 (19.86 GB) | +1.09 GB (+71 exp) | 209.7 | 25.9 / 26.8 | 4/4 |
| `hq3` | **1,302** (19.96 GB) | **+1.20 GB (+78 exp)** | 215.6 | 25.5 / **28.2** | 4/4 |

**DeepSeek-V4.1-Flash `Q3_K_M` + Engram `Q8_0` (440 GB, RTX 5090 + host MoE):** live at `--ctx 32768`, Turn 1 = 3,545
prompt tokens, Turn 2 = 3,536 prompt tokens (`--plan --ctx 131072` shrinks `host_kv_grow` from `5.35 GB` to `5.10 GB`
including unquantized RoPE/index planes).

| KV format | Turn 1 prefill (tok/s) | Turn 1 / Turn 2 decode (tok/s) | Recall |
|---|---:|---:|---|
| `f16` | 454.6 | 38.6 / 55.9 | 4/4 |
| `q8_0` | 482.5 | 37.6 / 53.5 | 4/4 |
| `hq4` | 450.3 | **40.8** / 53.9 | 4/4 |
| `hq3` | **508.7** | 40.1 / 48.6 | 4/4 |

## Hy4 on a DGX Spark: the step and the prompt pass (main after 0.4.14)

DGX Spark (GB10), driver `580.178.04`, 2026-12-24, `Hy4-flash` `Q4_K_M` whole on the card, `bloomery-serve`: main `3ba0f1df3` against an earlier build of #1450. Three rounds, the order turned, a fresh
server an arm, the n-gram table dropped from the page cache before each server ([`hy41s-final`](cards/hy41s-final.card)). Medians; "again" is the same ids sent a second time.

| | Before | After |
|---|---:|---:|
| 512 ids, first request | 10,044 ms | **1,217 ms** |
| 512 ids, again | 1,527 ms (335 tok/s) | **1,191 ms** (430) |
| 4,096 ids, first request | 61,856 ms | **7,907 ms** |
| 4,096 ids, again | 16,237 ms (252), the best round; the others had not settled (20,868 and 46,167) | **7,697 ms** (532) |
| one token after 512 ids | 56.52 ms (17.7 tok/s) | **50.44 ms** (19.8) |
| one token after 4,096 ids | 59.24 ms (16.9) | **50.49 ms** (19.8) |

Hy4.1-flash `Q4_K_M` (the community file), 4,096 ids again, units of 512 rows against units of 2,048: 10,825 → 7,715 ms, 378 → 531 tok/s.

## Hy4.1-flash with its draft (0.4.15)

The shipped archives, 2026-12-25, our file [`Hy4.1-flash-bloomery-FAST`](https://huggingface.co/midagedev/Hy4.1-flash-GGUF) with the DFly2.1 draft beside it. Tokens per second.

**One DGX Spark, beside Tencent's llama.cpp** with its `SPARK-4Bit` file and draft, at the settings of its README. The same texts, context 65,536, 256 tokens an answer, greedy, one request at a time. Two servers an engine in turned order, two rounds a server: medians of four, the range in brackets. The two files are different quantizations. Thinking was on, the server's default, and an answer stops at 256 tokens: these are the rates of the
model's thinking about each question, so "code" is thinking about code, not code.

| | bloomery, draft on | llama.cpp, draft on | bloomery, draft off | llama.cpp, draft off |
|---|---:|---:|---:|---:|
| conversation | **28.1** (24.8–28.4) | 22.2 (22.1–22.4) | 24.4 | 19.3 |
| a code question | **31.4** (29.6–32.4) | 23.6 (23.4–23.7) | 24.4 | 19.3 |
| structured text | **31.3** (29.2–32.3) | 23.9 (23.5–24.3) | 24.4 | 19.4 |
| a maths question | **41.1** (39.5–42.9) | 24.9 (24.6–25.1) | 24.4 | 19.4 |
| prose | **28.1** (26.1–28.6) | 22.7 (22.5–22.9) | 24.4 | 19.4 |
| Korean | 26.6 (23.9–27.9) | 25.5 (25.1–25.6) | 24.4 | 19.4 |
| prompt, 3,035 ids | **1,266** (1,253–1,275) | 811 (794–829) | 1,267 | 816 |
| prompt, 12,235 ids | **1,152** (990–1,313) | 806 (801–809) | 1,311 | 814 |

The low ends of the drafted column are one server: it read both of its 12K prompts at 990. On four later servers at the same settings, a prompt of that length read at 1,276 to 1,319 (ten runs, four of them with the page cache filled first). The cause is open.

**The same Spark, thinking off, the answer itself** ([`rel0415-hy41-code`](cards/rel0415-hy41-code.card)): the eight code prompts and the first two prose prompts of [gr8](https://huggingface.co/kindlingai/Hy4-flash-exlr8-k2-k3-k4)'s public bench, greedy, up to 400 tokens, drafts on, two servers an engine, one round each. Means, the range over the prompts and servers in brackets. Every answer was read as written: no thinking on either side. The two engines were timed in one morning, bloomery's servers first.

| | bloomery | llama.cpp | bloomery, draft off (one server) |
|---|---:|---:|---:|
| code, eight prompts | **44.1** (40.4–49.3) | 32.7 (30.4–35.4) | 24.5 |
| prose, two prompts | **27.9** (27.6–28.4) | 22.8 (22.2–23.4) | 24.4 |

The stricter file (`strict/`, 8.8 GB read a token for 7.5) on the same prompts and machine ([`hy41-strict-code`](cards/hy41-strict-code.card)): code 40.9 (36.7–45.6), prose 24.9 (24.2–25.6), draft off 21.4.

**One RTX 5090** (600 W) and system memory, ten texts of 256 tokens, greedy, context 8,192, draft on and off in alternating servers, two of each. The file's pages were held in memory, so no server read the drive. Thinking was on here too. Mean 58.8 → **69.0** (the mean of the ten ratios is 1.18).

| | draft off | draft on |
|---|---:|---:|
| maths | 49.5 / 58.7 | 61.1 / 73.4 |
| chat | 57.0 / 61.3 | 63.8 / 65.0 |
| code | 57.4 / 58.0 | 71.3 / 88.6 |
| prose | 58.4 / 64.2 | 65.6 / 70.9 |
| Korean | 60.0 / 63.1 | 64.8 / 65.9 |

## NemoChonk-Flash 422B on one RTX 5090 (main after 0.4.14)

One RTX 5090 (32 GB, 600 W) and 251 GB of host memory, the released `MXFP4` folder, `--ctx 32768`, one slot, greedy, 256
tokens a text, 2026-12-24. Medians, tok/s; plain is five rounds over two starts, drafted three (MTP, the default).

| | bloomery | llama.cpp, its best setting | |
|---|---:|---:|---:|
| conversation | 28.2 | 20.6 | +36 % |
| structured text | 31.4 | 20.7 | +52 % |
| prose | 31.9 | 20.8 | +53 % |
| conversation, drafted | 32.0 | 20.8 | +54 % |
| structured text, drafted | 37.4 | 23.1 | +62 % |
| prose, drafted | 36.1 | 22.7 | +59 % |
| prompt of 4,258 ids, no draft | 984 | 378 | 2.6x |
| the same, bloomery's default draft on | 909 | | |

llama.cpp is main of 2026-12-23 (8fc662071) on ggml-org's MXFP4 GGUF of the same experts, with its MTP sidecar. Each of its cells is the best over 16, 24 and 32 threads and `-ub` 512, 2048 and 4096; it was timed in two leases of the same day. Its default `-ub 512` reads the prompt at 95 tok/s. Our plain rate rises over the first requests as residency moves the experts in use onto the card: a conversation read 23.4 tok/s as the first request after a warm start. Cards: `docs/cards/flash422-ab.card`, `docs/cards/flash422-lcpp.card`.

## Mistral 5 Nano drafts by default (main after 0.4.13)

One RTX 5090 32 GB (600 W, driver 615.71.09), Threadripper PRO 5975WX, the `MXFP4` folder, `bloomery-serve` with nothing set but `--ctx-size 14900`, one lease
(`docs/cards/m5dec-t06.card`): 1,200 ids of a conversation and of prose at temperature 0.6 (top-p 0.95, top-k 20, seed 1), and a structured answer of 7,450 greedy ids.
Decode tok/s of the second request, two servers an arm.

| | Conversation | Structured | Prose |
|---|---:|---:|---:|
| Drafted, the default | **257.6** | **419.9** | **255.7** |
| `BLOOMERY_DRAFT=off` | 193.1 | 203.2 | 197.7 |
| A window: ids kept, ms | 1.87, 7.26 | 3.38, 8.04 | 1.74, 6.80 |

- Requests that sample draft too: a window's ids are the request's own draws from the target's verified rows, so the answer's distribution is the target's.
- What it costs: a first prompt of 4,848 ids reads at 6,590 tok/s drafted and 7,557 undrafted (three rounds, `m5dec-prompt`): the draft's block takes the room of 603 card experts,
  which the bulk prompt pass then streams. An answer past about 80 ids has paid that back [derived].
- What moved it, each arm against the one before it (greedy, 1,200 ids, `--ctx 4608`): the mixers on a stream of their own beside the experts +3.9 % on conversation, +8.4 % on
  prose, +9.3 % on plain steps (`m5dec-fork`); the host experts' `tanh` eight lanes at a time instead of a libm call a value +5.1 to +10.6 % on conversation, +6.9 and +12.5 %
  plain (`m5dec-tanh`); up to three drafts, stopped by the block's own chance, against two +13.7 % on 7,000 structured ids, +3.5 % on prose (`m5dec-depth`).

## Mistral 5 Nano holds its trunk in six-bit words (main after 0.4.14)

The matrices a decode step reads whole (the mixers, the attention, the shared and dense feed-forwards, the output projection) are fitted at the load to E2M3 words, 25 bytes a 32 weights
where MXFP8 takes 33; `BLOOMERY_MXFP6=off` holds them in MXFP8. One RTX 5090 32 GB (600 W), Threadripper PRO 5975WX, the `MXFP4` folder, `generate_mistral5 --placed --ctx 4608`, 1,200
greedy ids, one lease of 2026-12-24, four rounds, paired ([`m5six-ab`](cards/m5six-ab.card)), tok/s:

| | MXFP8 | E2M3 words | |
|---|---:|---:|---:|
| Conversation, drafted | 256.6 | **268.4** | +4.6 % ± 4.2 |
| Structured, drafted | 325.1 | **339.4** | +4.4 % ± 7.0 |
| Prose, drafted | 265.3 | **298.7** | +12.6 % ± 6.5 |
| Conversation, plain steps | 198.9 | **225.2** | +13.2 % |
| Structured, plain steps | 201.6 | **230.1** | +14.1 % |
| Prose, plain steps | 201.9 | **231.7** | +14.8 % |
| 4,096-id prompt, a load's first | 7,066 | **7,192** | +1.8 % |
| 4,096-id prompt, its second | 7,102 | **7,276** | +2.5 % |

- **What it costs in quality.** KL divergence from the folder's own 16-bit words, 48 texts (12 each of English, Korean, code and tool calls), 8,740 positions, the same experts on the card in
  every arm. The 16-bit arm's output projection is in MXFP8 as every load's is, so the rows leave that rounding out for MXFP8 and count it against the six-bit one.
  These readings, the host rooms and the seated experts below are in the card, under READINGS.

  | | MXFP8 | E2M3 words | paired by text |
  |---|---:|---:|---:|
  | Decoding, mean KLD | 0.0032 ± 0.0006 | 0.0037 ± 0.0004 | +0.0005 ± 0.0003, worse in 45 of 48 |
  | Decoding, same first id | 97.8 % | 97.5 % | −0.3 ± 0.2 points |
  | As prompts, mean KLD | 0.0031 ± 0.0004 | 0.0040 ± 0.0005 | +0.0009 ± 0.0002, worse in 43 of 48 |
  | As prompts, same first id | 98.1 % | 97.5 % | −0.6 ± 0.2 points |

- **Host memory.** The least `BLOOMERY_HOST_ROOM` at which `bloomery-serve --ctx-size 8192 --plan` seats the folder with its draft, the card idle, bisected to 16 MB: 10.36 GB for 13.75 GB
  in MXFP8 (10.23 for 13.64 with `BLOOMERY_DRAFT=off`). Below it the plan is refused by name; at it 21.6 GB of the experts page from NVMe (22.5 in MXFP8).
- **Where the time goes.** A plain step reads 25/33 of the bytes its dense products read, and the plan seats 8,158 experts on the card for 7,890, 0.9 GB of them. Drafted, prose also kept more ids a
  window in this run (1.876 for 1.808) and conversation fewer (1.819 for 1.897): the two words write different texts, so a drafted row is the words and the text together. The plain
  rows are the words and the experts seated in the room they free.
- On a long prompt the codes are written out to bytes before a chunk's products of 640 rows or more. The timed build borrowed 805 MB of the card for that where 57 MB does, and gave it back under the
  first step: a 4,096-id prompt and the step after it took 674.4 ms for MXFP8's 656.6. The engine borrows 57 MB now; that time and the two prompt rows are the timed build's and were not taken
  again.

## DeepSeek V4.1 Flash on a host whose RAM just holds it (main after 0.4.13)

`bq3km` + r8 at the serving defaults, `BLOOMERY_HOST_ROOM=238715871232`, one lease on the RTX 5090, 2026-12-23, two rounds, tok/s ([`poolroom`](cards/poolroom.card)). Before, every expert fitted
in RAM and the residency's 1.6 GB pool did not, so the residency turned off; now 12.6 GB of the coldest experts stay on the disk and it runs.

| | before | after |
|---|---:|---:|
| 16,384-id prompt | 365.2 / 361.9 | **465.2 / 482.0** |
| 4,096-id prompt | 306.1 / 294.6 | 323.4 / 316.5 |
| 2,100-id prompt | 247.1 / 208.0 | 251.5 / 201.1 |
| decode, mean of the 64 ids after each of the three | 31.4 / 31.0 | 33.8 / 31.8 |

## DeepSeek V4.1 Flash: a long prompt in one bulk pass (main after 0.4.13)

One lease on the RTX 5090 (600 W), driver `615.71.09`, 2026-12-22, V4.1-Flash-1214 `Q3_K_M` + r8 + engram `Q8_0`, `generate_ds41`, ctx 32768, `BLOOMERY_RESIDENCY=mid-p27-s1`
in both arms, 16,384 prose ids and then the same 256 given ids ([`ds41pp-loan`](cards/ds41pp-loan.card)). Two clean rounds of three: the first ran beside compilers from cold pages.

| | main | `BLOOMERY_PREFILL_BULK=16384` | |
|---|---:|---:|---:|
| prompt, tok/s | 630.5 / 629.2 | **2,277.0 / 2,274.1** | x3.61 |
| mean step after it, ms | 18.18 / 17.98 | 18.36 / 18.41 | +1.7 % |
| prompt + 256 ids, s | 30.64 / 30.64 | **11.90 / 11.92** | x2.57 |

- **Quality** on the real file, six documents of 16,384 ids, 1,536 positions: the pass against the default path at the same residency word reads mean KLD 0.0100 ± 0.0018, PPL ratio
  0.9935 ± 0.0069. The default path against itself with 1,356 experts on the card in place of 1,578 reads 0.0092.
- **On a server, with a file the RAM does not hold** (`bq3km` without the r8 sidecar, `BLOOMERY_KV_FLOOR=off --ctx-size 32768`, 18 GB of experts on the disk, two rounds,
  [`ds41bulk-serve`](cards/ds41bulk-serve.card)), prompt tok/s with the lever off, then on: 504 / 481 -> 868 / 1,330 at 16,384 ids, 320 / 329 -> 363 / 581 at 4,096, 262 / 260 -> 336 / 243 at
  2,100. The pass reads the disk's experts in every call, so its rate moves with the page cache.
- **As the default** (`bq3km` without the r8 sidecar, nothing set, context 262,144, the K/V growing), the lever `off`, then unset. Two sittings of two rounds on 2026-12-23, a fresh server an arm a round
  ([`ds41bulk-default`](cards/ds41bulk-default.card)). In the first the 4,096-id prompt still ran in groups in both arms, and no pass ran before the 16,384-id one:

  | | `off` | unset | |
  |---|---:|---:|---|
  | 16,384 ids, tok/s, first sitting | 508.0 / 514.7 | 1,019.3 / 1,197.3 | x2.01 / x2.33 |
  | 16,384 ids, tok/s, second | 517.1 / 522.0 | **1,457.9 / 1,427.0** | x2.82 / x2.73 |
  | first token at 16,384 ids, s, second | 31.71 / 31.41 | **11.26 / 11.50** | |
  | 4,096 ids, tok/s, second | 436.9 / 432.8 | 390.7 / 483.9 | a tie, two rounds |
  | 700 ids (no pass), tok/s, second | 261.0 / 279.8 | 241.2 / 278.2 | |
  | the 256 ids after 16,384, tok/s, first | 57.7 / 59.9 | 55.2 / 44.2 | |
  | the 256 ids after 16,384, tok/s, second | 51.3 / 62.4 | 58.3 / 67.2 | |
  | least host memory available, GiB, second | 236.1 / 237.6 | 234.7 / 235.4 | |

  In these sittings an unset lever took a prompt from 4,096 ids on; it now takes one from 8,192 on (below). The decode after the prompt went one way in the first
  sitting and the other in the second, and one arm alone swung between 44 and 67 tok/s: no loss shown, which is not the same as none.
- **The published 1214 file as a user runs it** (`DeepSeek-V4.1-Flash-1214-Q3_K_M-engram-Q8_0` with its `-r8` sidecar, `r8=on` in all four loads, nothing set, context 262,144), the lever `off`, then unset. One lease on 2026-12-23,
  two rounds, a fresh server an arm a round, 128 ids after each prompt ([`ds41bulk-1214`](cards/ds41bulk-1214.card)):

  | | `off` | unset | |
  |---|---:|---:|---|
  | 16,384 ids, tok/s | 586.5 / 593.6 | **1,400.8 / 1,421.8** | x2.39 / x2.40 |
  | first token at 16,384 ids, s | 27.96 / 27.63 | **11.72 / 11.55** | |
  | the 128 ids after 16,384, tok/s | 45.6 / 51.4 | 52.0 / 57.0 | |
  | 4,096 ids, tok/s | 456.6 / 528.2 | 484.6 / 525.6 | a tie, two rounds |
  | the 128 ids after 4,096, tok/s | 47.7 / 50.9 | **37.9 / 25.0** | a loss in both rounds |
  | 4,096 ids and the 128 after them, s | 11.65 / 10.28 | 11.83 / 12.91 | |
  | least host memory available after the load, GiB | 233.8 / 235.3 | 231.6 / 231.4 | |

  At 4,096 ids the pass costs more in the decode than it gives in the prompt on this file. The cause is not measured. In the `bq3km` sittings above the same call dropped 13.4 GB of host experts and the decode after it tied;
  here it drops 0.84 GB, so host memory stays full while 634 experts change places (302 and 312 with `off`).
- **At 8,192 ids, the least an unset lever takes** (the same file and settings, 128 ids after the prompt, one lease on 2026-12-23, two rounds, a fresh server an arm a round,
  [`ds41bulk-8k`](cards/ds41bulk-8k.card)):

  | | `off` | unset | |
  |---|---:|---:|---|
  | 8,192 ids, tok/s | 472.1 / 507.2 | **834.9 / 942.9** | x1.77 / x1.86 |
  | first token, s | 17.37 / 16.33 | **9.83 / 8.70** | |
  | the 128 ids after, tok/s | 47.2 / 55.5 | 42.0 / 48.7 | slower in both rounds |
  | the prompt and the 128 after it, s [derived] | 20.1 / 18.6 | **12.9 / 11.3** | x1.56 / x1.65 |

  The lengths between 4,096 and 8,192 were not measured.

## Qwen4-35B-A3B: a long file in one tool call, and a long prompt on a full card (0.4.21)

**The shipped 0.4.20 against the shipped 0.4.21**, both archives' own binaries (`sm120a`), 2026-12-31, one RTX 5090 (600 W, driver `615.71.09`), `UD-Q4_K_XL` with its MTP draft,
`--parallel 1`, 32,768 positions, temperature 0, thinking off, 1,500 new tokens. Median of nine requests, three on each of three fresh servers an arm ([`rel0421-tools`](cards/rel0421-tools.card)), tok/s.
One "simple tool" is a `Write` with two text arguments and no other schema keyword, `tool_choice` `auto`.

| Request | 0.4.20 | 0.4.21 | |
|---|---:|---:|---:|
| a file of about 150 lines through one simple tool | 299 | **560** | 1.87x |
| the same with 30 tools of a coding agent | 532 | 532 | 1.00x |
| the same as plain text, no tools | 549 | 549 | 1.00x |

0.4.20 held the first request to its schema at about half the speed, and left the second unchecked, since one of the 30 schemas had a keyword it did not read; 0.4.21 holds both. The
second and the third write the same text in both releases. In the first the two texts part. The first request on tape, one recording each: [0.4.20](https://tape.midagedev.com/r/3vrih4csghj5cxpug9es), [0.4.21](https://tape.midagedev.com/r/fnd5r3u8ae46awitj86t).

A 42,001-token prompt beside an idle conversation of the same length, `--parallel 2 --slot-ctx 262144`, the rest of the card held by [`hold-card.py`](../tools/ref/hold-card.py), one run
each, seconds at the client:

| Free on the card | 0.4.20 | 0.4.21 |
|---|---:|---:|
| 1,400 MiB | 78.3 | **3.4** |
| 3,000 MiB | 3.3 | 3.3 |

## Muse Glimmer 1.5: several chats as one pass (0.4.20)

`NVFP4` folder, no draft, `--parallel 8` with 4,096 positions a chat, every chat a prompt of its own sent at the same time, greedy, no prompt cache. The rate is all chats' new
tokens over the wall from the first request to the last answer, prompts included. 0.4.19 is the shipped archive, which steps its chats in turn; `exact` is main under
`BLOOMERY_SLOT_ROWS=exact`. On main's default a chat's text can part from the text it gets alone, greedy ones too; under `exact` it is the same text. Main is `0cddd512c`. Runner: [`chats-serve.py`](../tools/ref/chats-serve.py) under the timing lease.

**The shipped 0.4.19 against the shipped 0.4.20**, both archives' own binaries, 2026-12-28, tok/s. RTX 5090 (600 W, driver `615.71.09`): 256 new tokens a chat, mean of 3 rounds
([`rel0420-chats`](cards/rel0420-chats.card)). DGX Spark (GB10, driver `580.178.04`): 128 new tokens a chat, mean of 2 rounds ([`rel0420-chats-gb10`](cards/rel0420-chats-gb10.card)).

| Machine | Prompt ids | Chats at once | 0.4.19 | 0.4.20 | | 0.4.20, `exact` |
|---|---:|---:|---:|---:|---:|---:|
| RTX 5090 | 512 | 1 | 91.8 | 91.9 | 1.00x | 91.8 |
| RTX 5090 | 512 | 2 | 89.5 | **159.2** | 1.78x | 141.1 |
| RTX 5090 | 512 | 4 | 89.8 | **268.3** | 2.99x | 214.3 |
| RTX 5090 | 512 | 8 | 90.3 | **402.3** | 4.46x | 252.9 |
| RTX 5090 | 2,048 | 4 | 85.3 | **230.3** | 2.70x | 189.9 |
| DGX Spark | 512 | 1 | 12.7 | 13.5 | 1.06x | |
| DGX Spark | 512 | 4 | 12.7 | **41.9** | 3.30x | |
| DGX Spark | 512 | 8 | 12.7 | **65.9** | 5.19x | |

The same two binaries on tape, RTX 5090, 512-id prompts, one recording each (2026-12-29), by chats at once: 0.4.19 [1](https://tape.midagedev.com/r/hhyrawgk8k8futhb9bmc), [2](https://tape.midagedev.com/r/9q25jv3u4j7mbmatxm5p), [4](https://tape.midagedev.com/r/yttrzdpepk6599zu4hx2), [8](https://tape.midagedev.com/r/krdjnkeiuf8azc7r42hd);
0.4.20 [1](https://tape.midagedev.com/r/7nrhyzznqd9syub8u3br), [2](https://tape.midagedev.com/r/yfx5z5qse4uviz93pbdg), [4](https://tape.midagedev.com/r/nr5g96h4da22wpw5wktp), [8](https://tape.midagedev.com/r/9gnp27zvmkkxxnwt29qn). A tape is a witness beside the row, not the row.

The rounds of 0.4.20's default lie within 2 % of their mean. The sittings before the release, on main:

One RTX 5090 (600 W, driver `615.71.09`), 2026-12-28, 256 new tokens a chat, mean of 3 rounds, tok/s ([`glimchats`](cards/glimchats.card)):

| Prompt ids | Chats at once | 0.4.19 | Main | | Main, `exact` |
|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 91.7 | 91.6 | 1.00x | 91.7 |
| 512 | 2 | 89.6 | **158.1** | 1.76x | 141.8 |
| 512 | 4 | 90.1 | **263.8** | 2.93x | 214.9 |
| 512 | 8 | 90.2 | **395.3** | 4.38x | 252.1 |
| 2,048 | 4 | 84.8 | **225.9** | 2.66x | 188.8 |

The rounds of main's default lie within 0.5 % of their mean. A sitting before this one, whose servers were warmed by one chat instead of eight, read 273.8 at four chats and 412.8 at
eight; the card's band for four was 270 to 295.

One DGX Spark (GB10, `sm_121a`, driver `580.178.04`), 2026-12-28, 128 new tokens a chat, mean of 2 rounds, tok/s ([`glimchats-gb10`](cards/glimchats-gb10.card)):

| Prompt ids | Chats at once | 0.4.19 | Main | |
|---:|---:|---:|---:|---:|
| 512 | 1 | 12.7 | 12.6 | 0.99x |
| 512 | 4 | 12.5 | **34.2** | 2.74x |
| 512 | 8 | 12.7 | **49.1** | 3.87x |

"Main" in both tables is `0cddd512c`. On the Spark a chat that takes a used slot there first waits while that slot's state is saved to the prompt cache, and the other chats
wait with it: 0.6 to 0.7 s for about 100 MB, as the card is the first to write each page of the host memory it copies into. With the pages written by the host first a save takes
0.02 to 0.03 s. The same prompts and slots, 128 new tokens a chat, one sitting, mean of 2 rounds, tok/s ([`sparksave`](cards/sparksave.card)):

| Prompt ids | Chats at once | `03e998bfd` | It with the pages written first | |
|---:|---:|---:|---:|---:|
| 512 | 1 | 12.7 | 13.5 | 1.06x |
| 512 | 4 | 34.5 | **42.0** | 1.22x |
| 512 | 8 | 49.8 | **66.1** | 1.33x |

## Muse Glimmer 1.5: the prompt pass on the tensor cores (main after 0.4.13)

One RTX 5090 (600 W), driver `615.71.09`, 2026-12-23, serving defaults (`ctx=262144`), greedy, one binary, 3 rounds, mean, tok/s. "Before" is `BLOOMERY_PROJ_ACT=q8 BLOOMERY_PASS_ATTN=rows`,
what an unset load ran until now; "now" is both unset: on the NVFP4 folder `fp4` and `tiles`, on the GGUF `q8` and `tiles`
([`glimbulk-ab`](cards/glimbulk-ab.card), [`glimbulk-gguf`](cards/glimbulk-gguf.card)). The GGUF rows are a prompt over the file's own values, which is
`BLOOMERY_PASS_WEIGHTS=file` since a low-bit GGUF's unset prompt reads NVFP4 made on the card ([`serving.md`](serving.md)); that arm is not in this table.

| File | New prompt ids | Before | Now | | Decode after it |
|---|---:|---:|---:|---:|---:|
| `NVFP4` folder | 512 | 4,517 | **7,703** | +70.5 % | 95.4 / 95.5 |
| `NVFP4` folder | 2,048 | 3,844 | **7,548** | +96.4 % | 94.8 / 94.8 |
| `NVFP4` folder | 4,096 | 3,390 | **7,310** | +115.6 % | 94.2 / 94.3 |
| `NVFP4` folder | 16,384 | 2,621 | **6,800** | +159.5 % | 92.7 / 92.8 |
| `Q4_K` GGUF | 4,096 | 2,771 | **3,700** | +33.5 % | 87.3 / 87.4 |
| `Q4_K` GGUF | 16,384 | 2,224 | **3,577** | +60.8 % | 86.0 / 86.1 |

- **A short turn on a long chat** (`NVFP4` folder, `fp4` in both arms, ms of the new ids, `rows` / `tiles`, [`glimbulk-floor`](cards/glimbulk-floor.card)): 128 new ids on 4,096 cached 46.7 / 30.6, on
  65,536 130.5 / 54.1, on 180,224 310.6 / 97.9. A unit of fewer than 48 rows stays with `rows`, which is faster there.
- **Quality** against the same pass on the decode step's rows, over 54 documents (English, Korean and code at 512, 4,096 and 16,384 prompt ids, 128 scored positions each,
  [`glimbulk-kld`](cards/glimbulk-kld.card)): mean KLD 0.0035 ± 0.0003 before, 0.0061 ± 0.0005 now; the same top token at 98.2 % and 97.6 %; PPL ratio 1.0005 and 1.0044 (95 % interval
  1.0008 to 1.0081). The cost is `fp4`'s: with `tiles` alone the KLD stays at 0.0035. It shows most on code at 16,384 ids, PPL ratio 1.024 (1.002 to 1.046) against 1.007 before. At 49,152
  ids, six documents, the KLD is 0.0026 before and 0.0044 ± 0.0013 now. On the GGUF (18 of the documents) `tiles` moves the KLD by 0.0000 ± 0.0001.
- **With the DFlash 2 draft** (`NVFP4` assistant) one 4,096-id prose prompt goes from 3,090 to 6,015 tok/s. A verify costs the same, but the text after the prompt parts, and with it what the
  draft gets right: this one decoded 128 tokens at 258.9 before and 244.5 now. Over the 54 documents, 256 tokens each, the tokens a pass moved by +0.9 % ± 2.8 %: no loss seen, and one under
  about 5 % not excluded.

## Qwen4-35B-A3B with DFlash 2: a verify on the BF16 tensor cores (main after 0.4.13)

One lease on the RTX 5090 (600 W), driver `615.71.09`, 2026-12-23, `UD-Q4_K_XL`, `bloomery-serve`: the 0.4.13 archive against this change's build, one server an arm, mean of
the two warm repetitions, decode tok/s ([`q4bf16`](cards/q4bf16.card)).

| Draft | Text | 0.4.13 | BF16 verify | |
|---|---|---:|---:|---:|
| DFlash 2 | structured, 7,230 ids | 688.7 | **850.3** | +23.5 % |
| DFlash 2 | conversation | 375.9 | 409.2 | +8.9 % |
| DFlash 2 | prose | 314.6 | 321.8 | +2.3 % |
| MTP *(stays on f32)* | structured / conversation / prose | 566.2 / 399.6 / 346.5 | 568.2 / 400.0 / 348.3 | the same |

- The structured text is the same 7,230 ids on every arm. The other two part from 0.4.13's (sampled or rounded another way).
- **Quality** of BF16 against f32 (DGX Spark, nine documents, 4,608 positions): mean KLD 0.0165 ± 0.0031, the same top token at 95.7 %, PPL ratio 1.0002. The prompt pass against
  the step of one f32 load reads 0.0170 ± 0.0032 and 95.5 % on the same documents. The bar set before the run was 0.001; it was given up for the structured text's gain, on this draft only.
- `BLOOMERY_QWEN38_NARROW=f32` keeps the old arm.

## Qwen4-35B-A3B: the decode step in fewer launches (main after 0.4.13)

RTX 5090 (600 W), driver `615.71.09`, 2026-12-23, `UD-Q4_K_XL`, `bloomery-serve`: main (the BF16 verify above in it) against this change's build before its review fixes. One lease a draft, three rounds
of one fresh server an arm, mean of the six warm repetitions, decode tok/s ([`q4dec-final-plain`](cards/q4dec-final-plain.card), [`q4dec-final-mtp`](cards/q4dec-final-mtp.card),
[`q4dec-final-df2`](cards/q4dec-final-df2.card)).

| Draft | Text | main | This change | |
|---|---|---:|---:|---:|
| none | conversation | 245.0 | **283.8** | +15.8 % |
| none | structured | 262.6 | **308.0** | +17.3 % |
| none | prose | 246.5 | **285.9** | +16.0 % |
| MTP *(the default)* | conversation | 398.9 | **425.8** | +6.7 % |
| MTP | structured | 566.0 | **614.0** | +8.5 % |
| MTP | prose | 344.8 | **365.7** | +6.1 % |
| DFlash 2 | conversation | 406.5 | **461.9** | +13.6 % |
| DFlash 2 | structured | 845.8 | **977.3** | +15.5 % |
| DFlash 2 | prose | 321.4 | **367.8** | +14.4 % |

## Ling 3.3 Flash on one RTX 5090, beside a llama.cpp fork (0.4.17)

Our 183.2 GB file ([midagedev/Ling-3.3-flash-GGUF](https://huggingface.co/midagedev/Ling-3.3-flash-GGUF), `IQ2_XXS`/`Q3_K`) on one RTX 5090 (600 W, driver `615.71.09`), a 32-core Threadripper PRO 5975WX with 256 GB of DDR4, 2026-12-26,
one server at a time under one timing lease, the files in the page cache, first token and decode read off the stream; two prompts of each length, 128 generated tokens each. bloomery is the shipped 0.4.17 `sm_120a` archive's `bloomery-serve`, at its defaults (262,144 positions of context, one conversation, the DSpark draft). The llama.cpp fork is XylolabsInc/llama.cpp at `360f8500e` with a 32,768-token context and its own expert cache on the card, without a draft, in two settings: fitted (`-ngl all --moe-cache-fit`), and set by hand (`-ngl all -cmoe --moe-cache-mib 9000 --moe-cache-cpu-share 0.5 -t 32 -ub 8192`); a cell has the better one; llama.cpp's main does not open this model (it reads only the 24- and 42-layer `bailingmoe3` models).

| Prompt | bloomery reads | llama.cpp fork reads | bloomery writes | llama.cpp fork writes |
|---|---:|---:|---:|---:|
| 444 ids | 2.1 s | 4.7 s | 58.3 | 27.9 |
| 1,350 ids | 3.2 s | 6.3 s | 69.7 | 30.6 |
| 3,737 ids | 5.5 s | 7.9 s | 60.7 | 28.4 |
| 14,419 ids | 14.1 s | 18.5 s | 65.1 | 29.3 |

- **The draft.** Plain against drafted, geometric mean of a proof, code, an English chat and a Korean text, 256 tokens each: 43.0 against 58.9 tok/s ([`ling33-dspark`](cards/ling33-dspark.card), [`ling33-duel`](cards/ling33-duel.card)).
- **The fork ran without a draft.** It refuses this DSpark file: it wants the tokenizer inside, and with the tokenizer added it misses `mask_embd.weight`. Plain against plain on the four texts: 43.0 against 30.7 tok/s.
- **Four conversations at once** (`--parallel 4`, 8,192 positions a conversation in both, 256 tokens each, no draft): 59.4 tok/s in all against 19.2.
- **A follow-up** on a conversation of 3,817 ids starts after 0.53 s against 2.13.

## GLM-5.4 on one RTX 5090, beside llama.cpp (0.4.16)

Our 240 GB file ([midagedev/GLM-5.4-GGUF](https://huggingface.co/midagedev/GLM-5.4-GGUF), `IQ2_XXS`/`Q3_K`) on one RTX 5090 (600 W, driver `615.71.09`), 32 cores and 251 GiB of RAM, 2026-12-26, one
server at a time, temperature 0, the same texts, no compiler on the host. bloomery is the shipped `sm_120a` archive with nothing set: 262,144 positions, the cache in 4 bits, 1,509 of 19,200 routed
experts on the card. llama.cpp is main at `237d04487` with 32,768 positions. 256 generated tokens, 32 after the longest prompt; mean of two rows, on two servers for bloomery and on one for llama.cpp.

| Prompt | bloomery reads | llama.cpp reads | bloomery writes | llama.cpp writes |
|---|---:|---:|---:|---:|
| a chat of 55 ids | 1.86 s | 5.99 s | 13.50 | 12.45 |
| 510 ids | 10.53 s | 11.76 s | 13.17 | 12.56 |
| 4,094 ids | 15.21 s | 16.06 s | 12.98 | 12.10 |
| 15,998 ids | 59.96 s | 50.98 s | 14.01 | 12.24 |

- **llama.cpp's arguments.** Its `--moe-cache-fit` counted 6,660 MiB of compute buffers and then asked for 8,649, so it did not open at 32,768 positions. It ran with the arguments that option printed and
  the cache at 7,900 MiB for 9,898 (8,600 did not fit): `-cmoe --moe-cache-mib 7900 --moe-cache-cpu-share 0.80 -lm dio -t 32 -tb 32 -ub 8192 -b 8192`. With 0.65 of the misses on the CPU it wrote 10.0
  over its first two rows, where 0.80 wrote 11.9.
- **At 262,144 positions** llama.cpp opened by its own fit with its cache rows in `q8_0`, one row: 4,094 ids in 48.38 s, and 7.45 tok/s.
- **No lead is claimed.** The card ([`glm54-lcpp-pair`](cards/glm54-lcpp-pair.card)) predicted 35 to 105 % more decode; the rows give 5 to 14 %, and llama.cpp reads 16,000 ids faster.
- **The deepest run**, on a build of the same engine beside compilers: 120,452 ids in 491.5 s, two notes hidden near the start and the end both answered, the next turn's 74 ids in 2.5 s.

## 0.4.18 release sitting — RTX 5090 32 GB (ff8d46aea)

The shipped `sm_120a` archive's `bloomery-serve` at the serving defaults, one fresh server a row, 128 generated tokens, mean of 2 rounds unless noted, tok/s. RTX 5090 (600 W), driver
`615.71.09`, 2026-12-28. The models whose code or shared code this release changed were timed; every other README row keeps its older release's value.

| Model | Prompt 512 | Prompt 4,096 | Prompt 16,384 | Decode @ 512 | Decode @ 4,096 | Decode @ 16,384 |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** `NVFP4` folder *(plain)* | 7,844 | 14,917 | | 281.0 | 274.0 | |
| **Qwen4-35B-A3B** `UD-Q4_K_XL` *(MTP)* | 8,012 | 14,136 | | 368.2 | 371.8 | |
| **Hy4.1-flash** our `FAST` file *(DFly2.1)* | 701 | 1,104 | 2,799 | 65.6 | 52.0 | 62.3 |
| **Ling 3.3 Flash** our file *(plain)* | 271 | 765 | 1,070 | 43.5 | 35.6 | 39.9 |
| **DeepSeek-V4.1-Flash-1214** `Q3_K_M` + engram `Q8_0` *(plain)* | 317 *(disk reads)* | 508 | 1,228 *(disk reads)* | 90.0 | 64.8 | 79.3 |

- **One row each:** Hy4.1's and Ling's 512 cells. The first server after a file was read in still met disk reads (4.9 and 207 tok/s of prompt, 6,264 and 25,518 major page faults), and those rows are left out.
- **Ling** ran from a folder without the draft file, so its rows are plain steps.
- **V4.1** needs almost all of the 251 GB of RAM and met disk reads in five of its six rows. The table has the row with the fewest at each length: 717 major page faults at 512 ids, 291 at 4,096
  and 7,263 at 16,384, whose prompt rates are therefore lower than the machine's. The README keeps the older prompt value at 16k. Two earlier tries were refused before the load, since other jobs' memory moved
  the plan between two reads; those jobs were stopped for this one.
- The first-request checks passed on every cell. The other archives ran a short and a > 4K prompt: `sm_86` on this RTX 5090 (Qwen4 NVFP4, Hy4.1), `sm_121a` on a DGX Spark (Qwen4 NVFP4), the Mac
  one on an M1 Pro (LFM3 1.7B, Qwen3 4B, Qwen3.5 4B).
- **Prediction card**: [`rel0418-sitting`](cards/rel0418-sitting.card) (1,000..1,410 for Hy4.1's prompt at 4,096 ids). The cells ran as four calls, one a model, the files of every model but V4.1 read into memory first; a
  512-id Qwen4 cell went before V4.1's, so that other jobs were paused by then.

**Hy4.1's long prompt by whole layers, off against on**, one binary, one lease ([`hy4bulk-ab`](cards/hy4bulk-ab.card)):

| Prompt, tokens written | Prompt off | Prompt on | Decode off | Decode on | Rounds |
|---|---:|---:|---:|---:|---:|
| 4,096, 128 | 634 | 1,152 | 57.5 | 51.8 | 3 *(off: 2; its first row read the disk)* |
| 4,096, 512 | 633 | 1,148 | 68.6 | 66.7 | 2 |
| 16,384, 128 | 737 | 2,825 | 80.6 | 59.8 | 3 |
| 16,384, 1,024 | 737 | 2,842 | 90.8 | 92.9 | 2 |

The prompt gains 82 % at 4,096 ids, inside the card's 55 to 130, and 283 % at 16,384. The answer starts slower behind it: its first 128 tokens take 0.55 s more after 16,384 ids, where the prompt
took 16.4 s less. Over 1,024 tokens the two arms do not differ (±36 % at 2 rounds: the draft's luck moves these rows).

**Qwen4 `UD-Q4_K_XL` at 245,000 ids**, the tree without the card's copy of the host K/V against the one with it, one lease, 2 rounds ([`q4kvstage-ab`](cards/q4kvstage-ab.card)): prompt
1,702 → 8,345 tok/s (+390 %, ±3.7), decode after it 226.5 → 217.0 (−4.2 %, ±1.7). The gain is over the card's +210 to +288 because the base read 1,702 and not the 2,259 of its diagnostic run; the
new arm's 8,345 is 1.5 % over its predicted 8,120 to 8,220. The four records meet the card's condition: 1,222,639,616 host K/V bytes without the copy, 1,759,510,528 and `kv_stage=copied` with it. The card's
chat rows (1) to (3) were not run.

**The shipped 0.4.17 against the shipped 0.4.18**, both archives' own `sm_120a` binaries, same leases, a fresh server a row, model files in memory (`just depth-serve`, defaults; Hy4.1 is our `FAST` file, Qwen4 `UD-Q4_K_XL`):

| What | 0.4.17 | 0.4.18 | Rows |
|---|---:|---:|---|
| Hy4.1, seconds from start to ready | 45 *(44 to 49)* | 14 *(10 to 15)* | 5 and 6 |
| Qwen4, the same | 11 *(11 to 15)* | 11 *(7 to 12)* | 5 and 5 |
| Qwen4, prompt of 245,000 ids, tok/s | 1,704 | 8,327 *(+389 %, ±0.9)* | 2 and 2 |
| Qwen4, decode after it, tok/s | 226.4 | 217.1 *(−4.1 %, ±0.5)* | 2 and 2 |
| Hy4.1, prompt of 512 ids, tok/s | 698.9 / 692.8 / 718.6 | 668.0 / 691.3 / 688.3 | 3 and 3 |

Start times are medians. #1481's own runs had 58 → 10 s for Hy4.1. Its gain does not show on Qwen4.

**Single runs without the lease**, for the notes' other numbers: RTX 5090, driver `615.71.09`, 2026-12-27 and 28, builds on the same machine at times. Commands and output are in the pull requests.

| What | Before | Now | Evidence |
|---|---:|---:|---|
| GLM-5.4, a chat's next turn of 12,776 ids after another chat | 48.3 s | 2.7 s *(1.8 s from a loaded cache file)* | [#1484](https://github.com/midagedev/bloomery/pull/1484) |
| Hy4.1, a chat's next turn of 12,369 ids after another chat or a restart | 10.7 s | 0.6 s | [#1483](https://github.com/midagedev/bloomery/pull/1483) |
| DeepSeek-V4.1, the longest pause of an answer beside a 32,768-id prompt | 9.6 s | 5.6 s | [#1480](https://github.com/midagedev/bloomery/pull/1480) |
| Ling 3.3, the same | 25.1 s | 12.7 s | [#1480](https://github.com/midagedev/bloomery/pull/1480) |

## 0.4.17 release sitting — RTX 5090 32 GB (e40a51d9b)

The shipped `sm_120a` archive's `bloomery-serve` at the serving defaults, one fresh server a row, 128 generated tokens, mean of 2 rounds unless noted, tok/s. RTX 5090 (600 W), driver
`615.71.09`, 2026-12-26. Only Ling and three core models that run the shared code this release changed were timed; every other README row keeps its older release's value.

| Model | Prompt 512 | Prompt 4,096 | Prompt 16,384 | Decode @ 512 | Decode @ 4,096 | Decode @ 16,384 |
|---|---:|---:|---:|---:|---:|---:|
| **Ling 3.3 Flash** our file *(plain)* | 271 | 783 | 1,068 | 43.9 | 37.2 | 40.1 |
| **Qwen4-35B-A3B** `NVFP4` folder *(plain)* | 7,400 | 13,763 | | 280.2 | 272.2 | |
| **Hy4.1-flash** our `FAST` file *(DFly2.1)* | 710 | 634 | | 65.9 | 57.2 | |
| **DeepSeek-V4.1-Flash-1214** `Q3_K_M` + engram `Q8_0` *(plain)* | | 531 | 2,135 | | 65.0 | 70.3 |

- **Ling** ran from a folder without the draft file, so its rows are plain steps. The section above has the drafted ones.
- **Hy4.1's cells are one row each.** The first round read the file from the disk (448 and 4.96 tok/s of prompt) and is left out.
- **V4.1's 4,096 cell is one row**, from the recorded request behind the timed one. The runner stopped that cell twice: once when another job's memory moved the plan between two reads, and once
  when the server took more than 4 s to exit, as in 0.4.16's sittings.
- **V4.1 at 16,384 ids** is the second request on the first round's server. The two timed first requests (1,135 and 874 tok/s) are under the card's range and are left out: they took 50,924 and
  135,162 major page faults, so they read the file from the disk. 0.4.16's second requests in the same place read 1,894 and 1,942 tok/s.
- The first-request checks passed on every finished cell. The other archives ran a short and a > 4K prompt: `sm_86` on this RTX 5090 (Qwen4 NVFP4, Ling, Glimmer), `sm_121a` on a DGX Spark (Qwen4
  NVFP4), the Mac one on an M1 Pro (LFM3 1.7B, Qwen3 4B, Qwen3.5 4B).
- **Prediction card**: `docs/cards/rel0417-sitting.card` (1,270..1,620 for V4.1's prompt at 16,384 ids).

## 0.4.16 release sitting — RTX 5090 32 GB (aad0cb216)

The shipped `sm_120a` archive's `bloomery-serve` at the serving defaults, one fresh server a row, 128 generated tokens, mean of 2 rounds, tok/s. RTX 5090 (600 W), driver
`615.71.09`, 2026-12-26. Downloads ran on the host the whole time.

| Model | Prompt 512 | Prompt 4,096 | Decode @ 512 | Decode @ 4,096 |
|---|---:|---:|---:|---:|
| **Muse Glimmer 1.5** `NVFP4` *(plain)* | 9,370 | 9,571 | 95.5 | 94.4 |
| **Muse Glimmer 1.5** `INT4-Q4_K` *(plain)* | | 3,730 | | 87.4 |
| **Nemotron Cascade 3** `Q4_K_M` dense8 *(plain)* | 8,095 | 20,622 | 390.2 | 381.5 |
| **Qwen3.8-Flash-Next** `UD-Q4_K_XL` *(MTP)* | 949 | 1,808 | 116.5 | 120.1 |
| **Qwen4-35B-A3B** `UD-Q4_K_XL` *(MTP)* | 7,865 | 14,249 | 359.6 | 373.1 |
| **Qwen4-35B-A3B** `NVFP4` folder *(plain)* | 7,897 | 13,707 | 280.7 | 271.3 |
| **DeepSeek-V4.1-Flash-1214** `Q3_K_M` + engram `Q8_0` *(plain)* | 313 | 521 | 91.1 | 64.4 |
| **Hy4.1-flash** our `FAST` file *(DFly2.1)* | 704 | 618 | 64.5 | 57.7 |

- **V4.1 and Hy4.1 were read twice.** Another job's containers ran on the host's cores during a part of the first sitting; the table has the second one ([`rel0416-cells2`](cards/rel0416-cells2.tsv)). V4.1's 512 cell is the mean of two warm rows; its 4,096 cell and both of Hy4.1's are one row, because the other row of each took page faults from the disk or was Hy4.1's first request, which waited for its n-gram table (4.95 tok/s at 512 ids; 481 at 4,096).
- **DeepSeek-V4.1-Flash-1214, 16,384 ids**: 1,353 and 1,494 tok/s in the second sitting, 1,517 in the first (mean 1,455), and 83.2, 74.1 and 82.5 tok/s after it (mean 79.9). The runner marks every one of these rows cold; a fourth ran beside the other job and is left out.
- **Hy4.1-flash against 0.4.15** ([`rel0416-hy41-ab`](cards/rel0416-hy41-ab.card)): ten texts of 256 ids, greedy, new / old / new / old on one lease: arm means 66.8 / 66.4 / 67.5 / 68.0 tok/s, the mean of the ten ratios 1.001 (0.97 to 1.03 predicted). One text, a history essay, read 0.931; its two runs of 0.4.15 were 4.7 % apart. The 512-id cell above (64.5, 0.4.15's 78.2) is one text, whose draft was taken at another rate.
- **Mistral 5 Nano** (`MXFP4` folder, `--ctx-size 14900`, [`rel0416-m5`](cards/rel0416-m5.card)), second request, two servers an arm: conversation / structured / prose at
  290.4 / 451.1 / 289.5 with the default draft, 228.8 / 243.7 / 230.4 with `BLOOMERY_DRAFT=off`; a prompt of 4,879 ids at 7,500 and 6,983, and at 7,917 and 7,780 with the draft off.
- **NemoChonk-Flash 422B** (`MXFP4` folder, `--ctx-size 32768`, the same card and texts): 33.5 / 48.8 / 39.4 with the default draft, 31.0 / 35.5 / 36.6 without; a prompt of 4,879 ids at 766, and at 1,166 with the draft off.
- **Greedy ids** of the structured text part between the arms on both Mistral models at the same positions as in 0.4.15's sitting; the reason is there.
- The first-request checks passed on every cell. The other archives ran a short and a > 4K prompt: `sm_86` on this RTX 5090 (Glimmer, Qwen4, GLM-5.4), `sm_121a` on a DGX Spark (Qwen4, Hy4.1), the Mac one on an M1 Pro
  (LFM3 1.7B, Llama 3.1 8B, Qwen3 8B).
- **Prediction card**: `docs/cards/rel0416-sitting.card` (1,270..1,620 for V4.1's prompt at 16,384 ids).

## 0.4.15 release sitting — RTX 5090 32 GB (39c41f67a)

The shipped `sm_120a` archive's `bloomery-serve` at the serving defaults, one fresh server a row, 128 generated tokens, mean of 2 rounds, tok/s. RTX 5090 (600 W), driver
`615.71.09`, 2026-12-25. Downloads ran on the host the whole time. Where two values stand in a cell they are the two rounds.

| Model | Prompt 512 | Prompt 4,096 | Decode @ 512 | Decode @ 4,096 |
|---|---:|---:|---:|---:|
| **Muse Glimmer 1.5** `NVFP4` *(plain)* | 9,283 | 9,428 | 95.4 | 94.3 |
| **Muse Glimmer 1.5** `INT4-Q4_K` *(plain)* | | 3,678 | | 87.5 |
| **Nemotron Cascade 3** `Q4_K_M` dense8 *(plain)* | 8,059 | 20,524 | 389.1 | 383.3 |
| **Qwen3.8-Flash-Next** `UD-Q4_K_XL` *(MTP)* | 920 | 1,821 | 114.9 | 127.6 |
| **Qwen4-35B-A3B** `UD-Q4_K_XL` *(MTP)* | 7,857 | 14,075 | 357.5 | 374.1 |
| **Qwen4-35B-A3B** `NVFP4` folder *(plain)* | 7,409 | 13,587 | 282.2 | 272.3 |
| **DeepSeek-V4.1-Flash-1214** `Q3_K_M` + engram `Q8_0` *(plain)* | 316 | 519 | 90.9 | 64.8 |
| **Hy4.1-flash** our `FAST` file *(DFly2.1)* | 689 | 627 | 78.2 | 58.3 |
| **Hy4.1-flash** official `Q4_K_M` *(DFly2.1)*, on hard disks | 4.9 / 598 | 411 / 558 | 24.7 / 76.0 | 50.1 / 50.8 |

- **DeepSeek-V4.1-Flash-1214, 16,384 ids**: 1,562, 1,381, 1,614 and 1,270 tok/s (mean 1,457), and 75.1, 83.2, 81.4 and 69.3 tok/s after it (mean 77.2). It ran in two sittings, two
  rounds each; its other cells are the means of the three warm rows of four. A first request took page faults from the disk (59 tok/s at 512 ids), as did one 4,096-id row (308 and
  31.4) and every 16,384-id row, which the runner marks cold.
- **Hy4.1-flash's official file** lies on hard disks here. Its first request, 512 ids, waited 105 s for the n-gram table's rows; the later rows read them from memory. Our own file ran in a sitting of its own, read into memory before it.
- **Mistral 5 Nano** (`MXFP4` folder, `--ctx-size 14900`, [`rel0415-m5`](cards/rel0415-m5.card)), second request, two servers an arm: conversation / structured / prose at
  290.1 / 448.4 / 288.5 with the default draft, 225.1 / 244.4 / 230.1 with `BLOOMERY_DRAFT=off`; a prompt of 4,879 ids at 7,016 and 7,500, and at 7,832 and 7,836 with the draft off.
- **NemoChonk-Flash 422B** (`MXFP4` folder, `--ctx-size 32768`, the same card and texts, 1,200 tokens of conversation and prose, 6,589 of structured text): 33.5 / 48.8 / 39.7 with the
  default draft, 30.9 / 35.6 / 36.5 without; a prompt of 4,879 ids at 772, and at 1,170 with the draft off.
- **Greedy ids** of the structured text part between the arms and between two requests of one arm on both Mistral models. With 7,000 experts
  on the card in both arms and `BLOOMERY_RESIDENCY=off`, Mistral 5 Nano's two greedy texts are the same ids over both arms and two requests each ([`rel0415-nano-ids`](cards/rel0415-nano-ids.card)):
  the experts' places differ, and the two tiers round differently. NemoChonk-Flash was not read that way.
- **Qwen4-35B-A3B** `UD-Q4_K_XL`, second request, two servers an arm ([`rel0415-q4`](cards/rel0415-q4.card)): conversation / structured / prose / Korean at 492.5 / 1,109.3 / 396.0 / 339.6 with
  DFlash 2 and 289.6 / 312.2 / 289.3 / 284.2 without a draft. A prompt of 4,125 ids reads at 14,098 without a draft and
  at 11,760 with DFlash 2 loaded ([`rel0415-dpp`](cards/rel0415-dpp.card)).
- The first-request checks passed on every cell. The other archives ran a short and a > 4K prompt: `sm_86` on this RTX 5090 (Glimmer, Qwen4), `sm_121a` on a DGX Spark (Hy4.1, Qwen4,
  Inkling 2 Mini), the Mac one on an M1 Pro (Qwen3 8B).
- **Prediction card**: `docs/cards/rel0415-sitting.card` (58..82 for V4.1's decode after 16,384 ids; the mean, 77.2, is inside).

## 0.4.14 release sitting — RTX 5090 32 GB (71dcdeb42fbc)

The shipped `sm_120a` archive's `bloomery-serve` at the serving defaults, one fresh server a row, 128 generated tokens, mean of 2 rounds, tok/s. RTX 5090 (600 W), driver
`615.71.09`, 2026-12-23. Downloads ran on the host the whole time.

| Model | Prompt 512 | Prompt 4,096 | Decode @ 512 | Decode @ 4,096 |
|---|---:|---:|---:|---:|
| **Muse Glimmer 1.5** `NVFP4` *(plain)* | 7,695 | 7,231 | 95.5 | 94.4 |
| **Muse Glimmer 1.5** `INT4-Q4_K` *(plain)* | | 3,683 | | 87.3 |
| **Nemotron Cascade 3** `Q4_K_M` dense8 *(plain)* | 8,084 | 20,557 | 387.8 | 381.3 |
| **Qwen3.8-Flash-Next** `UD-Q4_K_XL` *(MTP)* | 610 / 948 | 1,744 | 113.8 | 119.8 |
| **Qwen4-35B-A3B** `UD-Q4_K_XL` *(MTP)* | 7,811 | 14,103 | 307.2 | 331.0 |
| **Qwen4-35B-A3B** `NVFP4` folder *(plain)* | 7,525 | 13,643 | 279.7 | 272.3 |
| **DeepSeek-V4.1-Flash-1214** `Q3_K_M` + r8 + engram `Q8_0` | 73 / 313 | 500 | 54.8 / 68.1 | 47.7 |

- **DeepSeek-V4.1-Flash-1214, 16,384 ids**: 1,273 and 1,525 tok/s, 56.1 and 35.5 tok/s after it. Both rows took page faults from the disk, as the first 512-id row did, so the
  runner marks them cold; where two values stand in a cell they are the two rounds.
- **Mistral 5 Nano** (`MXFP4` folder, `--ctx-size 14900`, [`rel0414-nano`](cards/rel0414-nano.card)), second request, two servers an arm: conversation / structured / prose at
  258.7 / 418.6 / 257.9 with the default draft, 194.8 / 205.4 / 192.3 with `BLOOMERY_DRAFT=off`; a first prompt of 4,848 ids at 7,357 and 7,723.
- **Its greedy ids** part between the arms, and between two requests of the undrafted one, because the experts' places differ and the two tiers round differently. With 7,000 experts
  on the card in both arms and `BLOOMERY_RESIDENCY=off`, two greedy texts are the same ids over both arms and two requests each ([`rel0414-nano-ids`](cards/rel0414-nano-ids.card)).
- The first-request checks passed on all seven cells. The other archives ran a short and a > 4K prompt: `sm_121a` on a DGX Spark (Glimmer, Qwen4, Mistral 5 Nano), the Mac one on an
  M4 Pro (Inkling 2 Mini).
- **Prediction card**: `docs/cards/rel0414-sitting.card` (1,150..1,480 for the 16,384-id prompt; the mean, 1,399, is inside).

## 0.4.13 release sitting — RTX 5090 32 GB (0ed62e78fc9c)

The shipped `sm_120a` archive's `bloomery-serve` at the serving defaults, one fresh server a row, 128 generated tokens, mean of 2 rounds, tok/s. RTX 5090 (600 W), driver
`615.71.09`, 2026-12-22. Downloads and a RAID write ran on the host the whole time.

| Model | Prompt 512 | Prompt 4,096 | Decode @ 512 | Decode @ 4,096 |
|---|---:|---:|---:|---:|
| **Muse Glimmer 1.5** `NVFP4` *(plain)* | 4,530 | 3,387 | 95.4 | 94.2 |
| **Nemotron Cascade 3** `Q4_K_M` dense8 *(plain)* | 8,082 | 20,692 | 386.6 | 384.3 |
| **Qwen3.8-Flash-Next** `UD-Q4_K_XL` *(MTP)* | 899 | 1,755 | 112.0 | 120.4 |
| **Qwen4-35B-A3B** `NVFP4` folder *(plain)* | 7,945 | 13,971 | 245.1 | 238.2 |
| **Qwen4-35B-A3B** `UD-Q4_K_XL` *(MTP)* | 7,818 | 14,129 | 297.4 | 323.1 |
| **DeepSeek-V4.1-Flash** `bq3km` + r8 | 295 | 416 | 69.3 | 51.1 |

- **DeepSeek-V4.1-Flash's prompt rate is the loaded host's, not the version's.** The 0.4.6 sitting read 494 at 4,096. Under the same load on the same evening, the 0.4.6 archive read 289
  and 407, and 0.4.13 read 268 and 343 beside it. Against the 0.4.12 archive, three pairs: 426 / 417 / 424 on 0.4.13, 323 / 406 / 393 on 0.4.12. The README keeps the 0.4.6 row.
- **Mistral 5 Nano** (`MXFP4` folder, 262,144 context, 6,876 experts on the card), one server: decode 158 on the first request, then 177 to 182 over 256 or 64 tokens; new prompts of
  3,023 ids at 2,487 and 2,921.
- The first-request checks passed on every cell. The `UD-Q4_K_XL` cell ran in a second sitting: the first one named a file whose second shard was a dead link.
- **Prediction cards**: `docs/cards/rel0413-sitting.card` (measured 3,387, inside 3,280..3,490) and `docs/cards/rel0413-q4ud.card` (measured 14,129, inside 13,500..17,000).

## 0.4.11 additions — RTX 5090 32 GB & DGX Spark GB10

### Muse Glimmer 1.5 30B DFlash-2 same-lease A/B on one RTX 5090 32 GB (`docs/cards/glimmer-perf-5090.card`)

Same workstation (`ws`, RTX 5090 32 GB 600 W, `sm_120a`, driver `615.71.09`, CUDA `13.3.73`), `n=512`, greedy, 2 runs/cell with alternating arm order (`NEW`/`BASE` vs `BASE`/`NEW`), `gpu-apps: []` pre & post, 0 PTX spills across all 11 new kernels (`tools/ref/ptx-shapes/sm_120a-cc12.0.tsv`). `muse-inference 0.1.0rc6` row is from the same workstation under the same conditions (`0.4.10` record). Served verify matches plain greedy with `served_near_twin` median cosine **0.999982–0.999990**, argmax **63–64/64** (`64/64` on every Q4_K prompt), and `dflash2_head` distance **1.46e-4–2.57e-4**.

| Target + drafter | Engine | DFlash-2 mean (tok/s) | Prose | Code | Agentic | Code `T_round` (draft + verify) | vs 0.4.10 |
|---|---|---:|---:|---:|---:|---:|---:|
| `NVFP4` + `NVFP4` assistant | **bloomery 0.4.11** | **260.8** | 191.4 | **288.1** | **302.9** | **13.52 ms** *(2.13 + 11.36)* | **+7.8 %** *(+9.4 % vs `muse-inference`)* |
| `NVFP4` + `NVFP4` assistant | bloomery 0.4.10 *(same lease)* | 242.0 | 173.4 | 274.7 | 277.9 | 14.62 ms *(2.81 + 11.78)* | — |
| `NVFP4` + `NVFP4` assistant | `muse-inference 0.1.0rc6` | 238.5 | **191.6** | 279.8 | 244.0 | 14.49 ms | — |
| `Q4_K` GGUF + `NVFP4` assistant | **bloomery 0.4.11** | **231.3** | **162.6** | **262.1** | **269.2** | **15.25 ms** *(2.14 + 13.07)* | **+42.7 %** |
| `Q4_K` GGUF + `NVFP4` assistant | bloomery 0.4.10 *(same lease)* | 162.0 | 116.1 | 186.4 | 183.6 | 22.46 ms *(2.75 + 19.55)* | — |
| `Q4_K` GGUF + `Q8_0` assistant | **bloomery 0.4.11** | **222.0** | **165.8** | **252.2** | **247.9** | **16.12 ms** *(3.08 + 13.06)* | **+53.0 %** |
| `Q4_K` GGUF + `Q8_0` assistant | bloomery 0.4.10 *(same lease)* | 145.1 | 101.5 | 172.6 | 161.2 | 25.29 ms *(5.86 + 19.33)* | — |

### Nemotron Cascade 3 30B-A3B same-lease A/B on one RTX 5090 32 GB (`docs/cards/cascade3-perf-5090.card`)

Same workstation (`ws`, RTX 5090 32 GB 600 W, `sm_120a`, driver `615.71.09`), `n=256`, depth `128`, `ctx=4096`, greedy, `ignore_eos=true`, `cache_prompt=false`, 3 paired rotated rounds, 100 % bit-exact output parity (`1470/1470` plain, `1429/1429` dense8), 0 PTX spills across all 11 new kernels.

| Quant | bloomery 0.4.11 (tok/s) | bloomery 0.4.10 (tok/s) | `llama.cpp` (tok/s) | vs 0.4.10 | vs `llama.cpp` |
|---|---:|---:|---:|---:|---:|
| **Plain `Q4_K_M`** | **431.12** | 376.00 | 378.34 | **+14.66 %** *(±1.27 %)* | **+13.95 %** *(±1.18 %)* |
| **`Q4_K_M` dense8** | **387.75** | 343.56 | 335.02 | **+12.86 %** *(±1.94 %)* | **+15.74 %** *(±1.38 %)* |

### DGX Spark (GB10 128 GB, `sm_121a`, driver `580.178.04`, lease)

Separate machine (`spark`, 273 GB/s unified LPDDR5X, `oxart-pack` cubins with `ulea-scan suspects=0`, `gpu-apps: []` pre & post).

- **Muse Glimmer 1.5 30B `NVFP4` + `NVFP4` assistant (`docs/cards/glimmer-perf-spark.card`, `n=256`, greedy, 2 runs/cell):**
  - **Mean:** **43.6 tok/s** drafted vs **14.3 tok/s** plain (**3.06×**) — Prose **33.2** (`T_round 87.46 ms`), Code **53.8** (`T_round 87.74 ms`, `draft 12.97 + verify 74.84 ms`, **3.78×** plain), Agentic **43.9** (`T_round 89.30 ms`). `served_near_twin` cosine **0.999984–0.999990**, argmax **63–64/64**.
- **Nemotron Cascade 3 30B-A3B `Q4_K_M` dense8 (`docs/cards/cascade3-perf-spark.card`, `n=256`, depth `128`, `ctx=4096`, 3 paired rounds):**
  - **bloomery 0.4.11:** **64.10 tok/s** (**+2.40 %** ±2.51 % vs `0.4.10` `62.60`, vs `llama.cpp` `65.13`; `1429/1429` bit-exact; 100 % LPDDR5X bandwidth-bound at `196.3 GB/s`).

## 0.4.10 additions — RTX 5090 32 GB & DGX Spark GB10 (2bd7f31c96fb)

### Muse Glimmer 1.5 30B vs `muse-inference` on one RTX 5090 32 GB (lease)

Same workstation (`ws`, RTX 5090 32 GB 600 W, driver `615.71.09`), `n=512`, greedy, 2 runs/cell (`docs/cards/g5f-combined-sitting.card` for `bloomery 0.4.10`; `muse-inference 0.1.0rc6` xhigh greedy under the same lease conditions). Served W4A16/W4A4 NVFP4 verify matches plain greedy with median cosine **0.999988** (worst **0.999883**); Q4_K drafted is **1.000000** identical.

| Engine / target | Plain decode (tok/s) | DFlash-2 mean (tok/s) | Prose | Code | Agentic |
|---|---:|---:|---:|---:|---:|
| **bloomery 0.4.10** `NVFP4` + `NVFP4` assistant | **95.6** | **242.3** | 173.6 | 274.9 | **278.3** |
| **muse-inference 0.1.0rc6** `NVFP4` + `NVFP4` assistant | 91.6 | 238.5 | **191.6** | **279.8** | 244.0 |
| **bloomery 0.4.10** `Q4_K` + `NVFP4` assistant | 89.1 *(portable sitting)* | **162.6** | 116.6 | 186.6 | 184.5 |

### Portable 0.4.10 sitting on one RTX 5090 (`sm_120a`, `2bd7f31c96fb`, serving defaults `ctx=262144`, 2 warm rounds)

| Model | Placement | Prefill 512 | Prefill 4,096 | Decode @ 512 | Decode @ 4,096 |
|---|---|---:|---:|---:|---:|
| **Muse Glimmer 1.5** `NVFP4` folder | Whole card | 4,531 | 3,384 | 95.33 | 94.19 |
| **Muse Glimmer 1.5** `Q4_K` GGUF | Whole card | 3,582 | 2,769 | 89.11 | 87.26 |
| **Nemotron-Labs-Cascade-3-30B-A3B** `Q4_K_M` dense8 | Whole card | 8,053 | **20,713** | **342.35** | **339.75** |
| **Qwen3.8-Flash-Next** `UD-Q4_K_XL` *(MTP)* | Card + CPU | 817 | 1,703 | 112.98 | 118.76 |

### DGX Spark (GB10 128 GB, `sm_121a`, driver `580.178.04`, serving defaults, 3 rounds, lease)

| Model / engine | Prefill 4,096 | Decode @ 0 | Decode @ 4,096 |
|---|---:|---:|---:|
| **Nemotron-Labs-Cascade-3-30B-A3B** `Q4_K_M` dense8 (`bloomery 0.4.10`) | **4,456** | 62.1 | 61.4 |
| **Nemotron-Labs-Cascade-3-30B-A3B** `Q4_K_M` dense8 (`llama.cpp e922afc`, same file & lease) | 2,281 *(default)* / 3,587 *(-b/-ub 4096)* | **66.5** | **64.9** |
| **Mistral 5 Nano** `MXFP4` folder (`bloomery 0.4.10`) | 851 | 25.9 | 25.7 |
| **Muse Glimmer 1.5 30B** `NVFP4` folder (`bloomery 0.4.10`) | 550 | 14.4 | 14.3 |

## One RTX 5090 32 GB at the serving defaults (0.4.6, 09501eccd)

The 0.4.6 release sitting: the `sm_120a` archive's `bloomery-serve 0.4.6 (commit 09501eccd080)` at the serving defaults
(`--place` unset, `--ctx-size` unset, every lever unset, greedy, 128 generated tokens, one fresh server a row, 2 rounds,
`[cold 0/n]`, `[cpu-busy 0/n]`, `[other-busy 0/n]` on every mean). Means and sample SDs in **tok/s**. These are the
README's [RTX 5090 table](../README.md#one-rtx-5090-32-gb-linux-workstation) rows for eight of its models, plus the
Inkling 2 Mini folder and `Qwen4-35B-A3B` `UD-Q4_K_XL` at `ctx=262144`. The `Qwen4-35B-A3B` `NVFP4` folder, `Qwen3.6` and
the DFlash2 columns were not part of it and keep their own records.

- **Machine**: NVIDIA GeForce RTX 5090 32 GB (600 W cap, 3210 MHz max), driver `615.71.09`, Ubuntu 24.04.5 LTS
  (`6.8.0-151-generic`), 64 CPUs (powersave governor), `MemTotal` 263,738,880 kB; 0 NVRM Xid lines in 186 witness blocks.
- **Binary**: `bloomery-serve 0.4.6 (commit 09501eccd080)`, `sm_120a`, stage `portable`,
  `sha256=08325ed4227d08802204695c71b054081569cea5a643736ecb80c29cf896401d`, the member of
  `bloomery-0.4.6-linux-x86_64-cuda-sm120a.tar.gz`
  (`sha256=2dc8ba91049deba77926610d10659d5ad4775ef94f1a9bebf16cb36dcc4e05ab`).
- **Runner**: `just release-sitting 0.4.6 <the ten-cell file> --binary portable --tarball <the archive> --keep-going`,
  then `--resume <verdict> --only <cell>` for the cells that read cold; toktape 0.7.4 tapes on (20 tapes, a witness beside
  the rows, not table numbers). Verdict `green`: 20 green blocks, 0 red.
- **Prediction card**: `docs/cards/rel046sit-sitting.card` (term: `Inkling 2 Mini` `UD-Q4_K_XL` decode @ 512, band
  248..258; measured 251.78, inside).
- **Hold**: one lease, 2,708 s (main sitting 1,556 s, six re-runs 1,151 s). Cells 1 to 3 were re-run twice each under
  the same hold (cell 1 for the P1 check failure below; cells 2 and 3 because their main-sitting rows read cold); each
  first re-run's first server read cold again, so their rows are the second re-run's, all warm. Cells 4 to 10 are the
  main sitting's.

| Model | Plan (`place`, `ctx`) | Prompt 512 (sd) | Prompt 4,096 (sd) | Decode @ 512 (sd) | Decode @ 4,096 (sd) |
|---|---|---:|---:|---:|---:|
| **DeepSeek-V4.1-Flash** `bq3km` + r8 | `a`, `262144` | 305.56 (0.56) | 494.33 (0.66) | 68.84 (0.47) | 51.05 (0.33) |
| **Qwen3.8-Flash-Next** `UD-Q4_K_XL` *(MTP)* | `a`, `262144` | 883.53 (6.70) | 1,739.36 (25.29) | 110.50 (1.63) | 118.75 (0.18) |
| **Qwen4-35B-A3B** `UD-Q4_K_XL` *(plain)* | `a`, `262144` | 8,021.44 (220.70) | 14,810.58 (15.61) | 262.65 (1.01) | 255.17 (1.13) |
| **Nemotron 3.5 Bolt 74B-A9B** `24GB` | `a`, `262144` | 5,113.41 (3.95) | 7,347.12 (17.88) | 201.11 (0.91) | 198.59 (0.16) |
| **Inkling 2 Mini** `UD-Q4_K_XL` *(recall)* | `a`, `262144` | 7,061.62 (12.40) | 6,804.27 (13.15) | 251.78 (1.05) | 165.68 (0.15) |
| **Inkling 2 Mini** HF folder *(recall)* | `a`, `337920` | 4,944.13 (9.14) | 4,832.85 (5.37) | 247.83 (2.50) | 164.12 (0.04) |
| **Inkling 2 Small** `UD-Q2_K_XL` | `a`, `262144` | 191.67 (4.62) | 191.38 (0.38) | 38.83 (0.21) | 37.18 (0.10) |
| **Hy4-flash** `Q4_K_M` | `a`, `262144` | 461.57 (1.47) | 478.85 (1.21) | 45.92 (0.14) | 44.98 (0.49) |
| **ERNIE 5.5 Flash Preview** `F8M4` | `a`, `262144` | 195.50 (1.22) | 172.60 (0.10) | 46.13 (0.06) | 38.55 (0.28) |
| **GLM-5.3-Flash** `UD-Q4_K_XL` *(MTP)* | `a`, `262144` | 199.88 (0.11) | 214.34 (0.43) | 30.78 (0.11) | 26.70 (0.10) |

Notes:
- Against the [735102192 table](#one-rtx-5090-32-gb-and-one-dgx-spark-gb10-128-gb-at-the-serving-defaults-main-735102192)
  every cell here is within 3 % except four: `GLM-5.3-Flash` prompt @ 4,096 +4.76 %, `Qwen3.8-Flash-Next` prompt @ 4,096
  -5.07 % and decode @ 4,096 -3.02 %, `Inkling 2 Small` prompt @ 4,096 -3.37 %.
- Plans: `Hy4-flash` `card_experts=4615 host_experts=16377`; `GLM-5.3-Flash` `card_experts=1059 host_experts=11037`;
  `Qwen3.8-Flash-Next` `card_experts=5886 host_experts=18690`; `Inkling 2 Small` `card_experts=2300 host_experts=16132`;
  `Qwen4-35B-A3B` `card_experts=10240 host_experts=0`; the `Inkling 2 Mini` folder's `ctx rule=folder-fit ctx=337920`.
- Drafts as the servers' records show them (`draft` accepted/proposed on the rows): `Inkling 2 Mini` `UD-Q4_K_XL`
  `143/95` at D=512 and `115/39` at D=4,096; the HF folder `141/95` and `115/39`; `GLM-5.3-Flash` MTP `64/55` and
  `66/54`; `Qwen3.8-Flash-Next` MTP `92/78` and `91/70`. `Qwen4-35B-A3B` runs plain: its server records `load draft=off`
  because the draft file found for the target is not one of its drafts.
- **P5, a loss to read**: `Inkling 2 Mini` decode @ 4,096 with its default recall draft (`115/39`) is below the plain
  rate: 165.68 here against 181.41 in the 0.4.3 sitting (`10b79c31edb0`), whose draft proposed nothing, -8.7 %; the folder
  164.12 against 178.94, -8.3 % [derived from two sittings, not a same-binary A/B].
- **P1, a check that failed once**: the first server of `DeepSeek-V4.1-Flash` in the main sitting failed
  `second_request_equals_first` (the replay split at token 4 of 13, `' sunny'` vs `' mild'`; the two top-2 gaps sum to
  2.1922, above the near-tie band 1.485; residency `mid-p20-s1`); both re-runs passed (same 14 ids), so it did not
  reproduce, and its cause is not isolated.

First-request checks (`pass_short` and `pass_long` passed in every cell; the third check, the replay of `pass_short`,
as the final verdict reads it):

| Cell | `second_request_equals_first` |
|---|---|
| 1 `DeepSeek-V4.1-Flash` | PASS, same 14 ids (the main sitting's first server failed it, P1 above) |
| 2 `GLM-5.3-Flash` | PASS, same 12 ids |
| 3 `Hy4-flash` | PASS, split at token 3 of 7 (`' nice'` vs `' sunny'`), gaps 0.5296 + 0.2700 = 0.7996 within the band 1.485 |
| 4 `ERNIE 5.5 Flash Preview` | PASS, same 14 ids |
| 5 `Qwen3.8-Flash-Next` | PASS, same 9 ids |
| 6 `Nemotron 3.5 Bolt` | PASS, same 34 chars |
| 7 `Inkling 2 Mini` GGUF | PASS, same 76 chars |
| 8 `Inkling 2 Mini` folder | PASS, same 76 chars |
| 9 `Qwen4-35B-A3B` | PASS, same 79 chars |
| 10 `Inkling 2 Small` | PASS, split at token 4 of 21 (`' mild'` vs `' clear'`), gaps 0.2241 + 0.0107 = 0.2348 within the band 1.485 |

## One RTX 5090 32 GB and one DGX Spark (GB10 128 GB) at the serving defaults (main 735102192)

Lease-guarded warm sittings of `bloomery-serve 0.4.6 (commit 735102192)` at the serving defaults (`--place` unset,
`--ctx-size` unset, every lever unset unless noted, greedy, 128 generated tokens, raw prose continuation, one fresh
server a row, `[cold 0/n]`, `[cpu-busy 0/n]`, `[other-busy 0/n]`). Means and sample SDs in **tok/s**.
The README's RTX 5090 table now reads the rows that the [0.4.6 release sitting](#one-rtx-5090-32-gb-at-the-serving-defaults-046-09501eccd)
measured from there; the 5090 table below is the earlier record at `735102192`, and the DGX Spark table is still the README's.

### One RTX 5090 32 GB (`ws`, `sm_120a`)

- **Machine**: NVIDIA GeForce RTX 5090 32 GB (600 W cap), driver `615.71.09`, Ubuntu 24.04.5 LTS (`6.8.0-151-generic`),
  32-core AVX2 host, 256 GB RAM.
- **Binary**: `bloomery-serve 0.4.6 (commit 735102192)`, `sm_120a`,
  `sha256=6dacd1dd1f8db78739c8398e945b72e60f6d621d8b5d80162d0e3570ce28e1d8`.
- **Prediction card**: [`docs/cards/refresh-5090-735102192.card`](cards/refresh-5090-735102192.card)
  (`sha256=b29a91ecd692aef9c553c057165ee39f717f654241de3f6f8f3212f4874e091f`).
- **Runner**: `tools/release/sitting.sh --tree bloomery-numbers --rounds 2 --no-tape --card docs/cards/refresh-5090-735102192.card`
  (every cell 2 warm rounds, `n=2`).

| Model | Plan (`place`, `ctx`) | Prompt 512 (sd) | Prompt 4,096 (sd) | Decode @ 512 (sd) | Decode @ 4,096 (sd) |
|---|---|---:|---:|---:|---:|
| **DeepSeek-V4.1-Flash** `bq3km` + r8 | `a`, `262144` | 302.97 (7.13) | 490.10 (11.63) | 69.35 (0.68) | 51.73 (0.28) |
| **Qwen3.8-Flash-Next** `UD-Q4_K_XL` *(MTP)* | `a`, `262144` | 879.07 (102.82) | 1,832.20 (111.26) | 113.72 (3.02) | 122.45 (4.50) |
| **Qwen4-35B-A3B** `UD-Q4_K_XL` *(plain)* | `a`, `262144` | 8,151.71 (218.79) | 14,729.67 (121.52) | 264.27 (0.82) | 255.41 (0.70) |
| **Qwen4-35B-A3B** `NVFP4` folder *(plain)* | `a`, `262144` | 7,047.90 (987.73) | 11,210.88 (3,102.06) | 248.85 (1.47) | 241.36 (1.60) |
| **Nemotron 3.5 Bolt 74B-A9B** `24GB` | `a`, `262144` | 5,130.83 (3.16) | 7,361.11 (1.17) | 201.46 (0.21) | 199.44 (0.03) |
| **Inkling 2 Mini** `UD-Q4_K_XL` *(recall)* | `a`, `262144` | 7,053.27 (10.35) | 6,802.67 (9.86) | 252.82 (0.21) | 166.12 (0.43) |
| **Inkling 2 Mini** HF folder *(recall)* | `a`, `337920` | 4,956.65 (2.08) | 4,830.99 (6.97) | 249.76 (0.27) | 164.33 (0.08) |
| **Inkling 2 Small** `UD-Q2_K_XL` | `a`, `262144` | 195.82 (2.94) | 198.05 (0.79) | 39.62 (0.10) | 37.62 (0.12) |
| **Hy4-flash** `Q4_K_M` | `a`, `262144` | 460.17 (4.72) | 487.97 (0.27) | 45.82 (0.24) | 45.42 (0.09) |
| **ERNIE 5.5 Flash Preview** `F8M4` | `a`, `262144` | 193.09 (3.01) | 172.63 (0.19) | 45.95 (0.26) | 38.81 (0.01) |
| **GLM-5.3-Flash** `UD-Q4_K_XL` *(MTP)* | `a`, `262144` | 197.94 (6.26) | 204.61 (5.63) | 31.20 (0.91) | 26.38 (0.49) |

Notes:
- `Inkling 2 Mini` runs its default recall speculative draft under `ignore_eos`: `UD-Q4_K_XL` accepted `draft 143/95` at
  D=512 and `115/39` at D=4,096; the HF folder accepted `141/95` at D=512 and `115/39` at D=4,096.
- `GLM-5.3-Flash` MTP accepted `draft 62/58` at D=512 and `66/54` at D=4,096.
- `Qwen4-35B-A3B` `NVFP4` prefill at D=4,096 spanned `[9,017.39..13,404.36]` across the two rounds; decode was tight
  (`sd 1.47` / `1.60`).

### DGX Spark (GB10, 128 GB unified memory, `sm_121a`)

- **Machine**: NVIDIA GB10 128 GB unified memory, driver `580.178.04`, Ubuntu 24.04.5 LTS (DGX OS 7.6.0,
  `7.0.0-1024-nvidia`).
- **Binary**: `bloomery-serve 0.4.6 (commit 735102192)`, `sm_121a` cubin-packed (`tools/oxart-pack.sh`,
  `ulea-scan: suspects=0`), `sha256=1199343c6a49269d55239d1af9c269b77c3a99015ab848d1ddeb198b845eb8c9`.
- **Prediction card**: [`docs/cards/refresh-gb10-735102192.card`](cards/refresh-gb10-735102192.card)
  (`sha256=c2d449edcb540d3010c7844eb62cb38a9b175191c2aed888f645fb4fed808dc4`).
- **Runners**: default rows via `tools/release/sitting.sh --tree bloomery-numbers --rounds 2 --no-tape --card docs/cards/refresh-gb10-735102192.card` (`n=2`);
  explicit draft rows (`+ shared MTP Q8_0` and `+ DFlash2 Q8_0`) via `tools/ref/depth-serve.sh` (`n=4`, `BLOOMERY_DRAFT=mtp` + `BLOOMERY_MTP_DRAFT=...` or `BLOOMERY_DRAFT=dspark` + `BLOOMERY_DSPARK_MODEL=...`).
  Every model loads wholly on the GB10 (`place=a`, `ctx=262144`).

| Model | Rounds | Prompt 512 (sd) | Prompt 4,096 (sd) | Decode @ 512 (sd) | Decode @ 4,096 (sd) |
|---|---:|---:|---:|---:|---:|
| **Qwen3.8-Flash-Next** `NVFP4` folder *(MTP default)* | 2 | 1,162.51 (9.41) | 2,038.53 (6.55) | 64.70 (0.49) | 49.61 (0.25) |
| **Qwen3.8-Flash-Next** `FP4-Local` folder *(MTP default)* | 2 | 1,133.78 (2.21) | 2,249.01 (22.54) | 54.58 (0.73) | 51.76 (0.28) |
| **Qwen3.8-Flash-Next** `UD-Q4_K_XL` *(plain default)* | 2 | 881.51 (1.04) | 1,774.80 (2.84) | 29.26 (0.13) | 28.94 (0.13) |
| **Qwen3.8-Flash-Next** `UD-Q4_K_XL` + shared MTP `Q8_0` | 4 | 860.63 (4.12) | 1,721.12 (4.80) | 54.79 (0.05) | 45.34 (0.31) |
| **Qwen4-35B-A3B** `NVFP4` folder *(plain default)* | 2 | 2,706.89 (6.29) | 3,700.11 (0.67) | 58.86 (0.99) | 56.86 (0.01) |
| **Qwen4-35B-A3B** `UD-Q4_K_XL` *(plain default)* | 2 | 2,117.53 (9.71) | 3,257.21 (7.31) | 59.45 (0.05) | 57.64 (1.00) |
| **Qwen4-35B-A3B** `NVFP4` folder + DFlash2 `Q8_0` *(prose)* | 4 | 1,744.21 (6.27) | 2,839.17 (6.34) | 54.77 (0.95) | 68.38 (1.40) |
| **Qwen4-35B-A3B** `UD-Q4_K_XL` + DFlash2 `Q8_0` *(prose)* | 4 | 1,457.48 (17.20) | 2,551.96 (33.57) | 57.05 (0.53) | 59.99 (0.38) |

Note: The DFlash2 rows above use `depth-serve.sh`'s raw English prose continuation (low repetition, `draft 189/47` at D=512 and `181/56` at D=4,096 on `UD-Q4_K_XL`). Structured code / reasoning prompts accept more draft tokens per step (see [the 0.4.2–0.4.3 domain breakdown](#qwen4-35b-a3b-cross-engine--causal-dflash2-042--043) below).

## One RTX 5090 with a DGX Spark as the expert tier, 0.4.6 (09501eccd)

DeepSeek-V4.1-Flash `bq3km` + r8 on one RTX 5090 32 GB (32-core AVX2 host, 251 GiB RAM, driver 615.71.09), with a DGX
Spark (GB10) holding part of the expert tier over a direct 100 GbE RoCE v2 link (`ib_write_bw` 98.03 Gb/s). The 0.4.6
`sm120a` archive's `bloomery-serve` (09501eccd) at the serving defaults: the context is unset, which now plans 262,144
(0.4.1 planned 1,048,576). The Spark runs `tier_server` built from the same commit. The two-machine rows add `--place bp`,
`BLOOMERY_TIER_NODES=<node>:19000` and `BLOOMERY_CARD_BUDGET=53866M` (3,197 experts, 53.6 GB on the node). One fresh
server a row, warm rows pooled over four calls (7 rows for one card and for `rdma`, 3 for `tcp`), tok/s; a difference
carries its 95 % interval.

| Where it runs | Prompt 512 | Prompt 4,096 | Decode @ 512 | Decode @ 4,096 |
|---|---|---|---|---|
| one card + CPU | 306.35 | 495.32 | 69.49 | 51.22 |
| one card + CPU + node, `BLOOMERY_TIER_LINK=rdma` | 326.58 | 537.68 | 72.74 | 54.97 |
| one card + CPU + node, `BLOOMERY_TIER_LINK=tcp` | 328.87 | 542.60 | 58.20 | 49.86 |
| `rdma` against one card | +6.60 % ±1.43 | +8.55 % ±2.09 | +4.67 % ±2.64 | +7.32 % ±0.87 |
| `tcp` against `rdma` | +0.70 % ±2.27 | +0.92 % ±3.08 | −19.99 % ±4.35 | −9.30 % ±4.29 |

Against the 0.4.1 sitting (same machines, same request shape), the `rdma` rows are within 1.3 % and their intervals hold
0. One card alone reads 1.2 to 2.6 % lower; with the context forced to 262,144 on both binaries the 0.4.1 binary reads
the same as 0.4.6 (−0.63 % ±1.09), so the binary is not the cause; the smaller default context is a hypothesis, not
isolated. The `tcp` rows read 18 % higher at depth 512 than on 0.4.1 (the same day's rerun was not separated from the
binary).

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

Inkling 2 Mini's MLX 4-bit folder on the same M4 Pro (development measurements, 0.3.16): decode 39.90 tok/s against mlx-lm's 29.03
on the same 64-token greedy request, three interleaved rounds; a 512-id prompt at 449.5 against 307.6 (commit 7f400c2f2).

LFM3-1.7B's MLX 4-bit folder on an M1 Pro 32 GB (development measurements, 0.3.11, six interleaved rounds): decode 141.4
tok/s against mlx-vlm 0.7.11's 119.6, a 512-id prompt at 1,225.3 against 916.1 and a 4,096-id prompt at 1,137.5 against
911.6 ([#972](https://github.com/midagedev/bloomery/pull/972)).

## Qwen4-35B-A3B cross-engine & causal DFlash2 (0.4.2 / 0.4.3)

Measured on the 0.4.2 build (`--ctx-size 32768 --autotune on`, all 40 layers and 10,240 experts on card, RTX 5090 32 GB,
driver 615.71.09). At the serving defaults (no flags: the unset rule's `ctx=262144`, autotune off, no draft) the 0.4.3
archive's `bloomery-serve` (`e1babd764`) reads pp 8,224.32 / 14,572.37 and plain decode 246.10 / 240.85 tok/s at depth
512 / 4,096 (mean of two rounds, one fresh server a row, same card and driver; the release sitting's first-request checks
pass, the replay check included).

- **Against `llama.cpp 59b7165`** on the same RTX 5090 and `UD-Q4_K_XL` GGUF: prefill +40.9 % at 4,096 tokens
  (15,428 vs 10,949 tok/s; +42.0 % at 2,048 tokens: 15,465 vs 10,889 tok/s; `NVFP4` reaches 17,271 tok/s at 2,048 tokens,
  +58.6 %), plain decode +19.7 % (267–268 vs 223.5 tok/s; +22.5 % at depth 4,096: 262.6 vs 214.3 tok/s), and +23.1 % on
  20 Korean chat prompts (`d2-prompts-ko.tsv`: 265.4 vs 215.6 tok/s).
- **With causal DFlash2** (`RadixArk/Qwen4-35B-A3B-Dflash2` Q8_0, `BLOOMERY_DRAFT=dspark`) on RTX 5090: `NVFP4` (default
  load-time Q8_0 dense weights) reaches 588.3 tok/s (`tg128 @ pp~2048`), 445.9 tok/s Korean math CoT, 425.7 tok/s Korean
  code, and 407.5 tok/s English math CoT; `UD-Q4_K_XL` reaches 528.1 tok/s (`tg128 @ pp~2048`), 443.7 tok/s Korean code,
  433.9 tok/s Korean math CoT, and 408.1 tok/s English math CoT.
- **DGX Spark (GB10, 128 GB, `sm_121a`)** at 0.4.2 (`ctx=32768 --autotune on`): `NVFP4` hits 4,006 tok/s prefill
  (`pp~2048`) / 61.0 tok/s plain decode, and up to 153.9 tok/s (`tg64 @ pp~2048`, 117.3 tok/s Korean math CoT, 107.5 tok/s
  English math CoT, 104.0 tok/s Korean code) with causal DFlash2; `UD-Q4_K_XL` hits 3,552 tok/s prefill / 61.6–62.1 tok/s
  plain / 130.4 tok/s with causal DFlash2.
- **Apple M4 Pro (48 GB, Metal)** at 0.4.2 (`bloomery-serve-metal`, `ctx=8192`, 24.49 GB allocated):
  `Qwen4-35B-A3B-UD-Q4_K_XL` hits 50.6 tok/s decode (50.0 tok/s Korean math CoT, 47.5 tok/s English math CoT, 45.5 tok/s
  Korean code) and 405.7 tok/s prefill (`pp~2048`) with multi-turn KV/PLE prefix reuse.

## DGX Spark & RTX 5090 three-corpus breakdown (`e7180ea9`, by @juliankang4)

Measured by [@juliankang4](https://github.com/juliankang4) at main `e7180ea9`, on the same four models with the MTP draft
on: NVIDIA's FP4-Local and NVFP4 folders as downloaded (their own MTP layer), Unsloth's Qwen3.8 `UD-Q4_K_XL` with its
shared Q8_0 draft file, and Unsloth's Qwen3.6 `UD-Q4_K_M` with its in-file MTP layer. Each server ran one slot of 16,896
positions (`--parallel 1 --ctx-size 16896`) with `BLOOMERY_HOST_ROOM=96G`. A row is one request of a 512 or 4,096-id
prompt from a code, an English prose or a Korean prose corpus, sent as token ids to `/completion` with streaming,
`cache_prompt` false, `temperature` 0, `top_k` 1 and 128 tokens. Prefill and decode are the server's timings, and first
token is the client's time from sending the request to the first streamed token. Each value is the median of three rounds;
each round started a new server and sent two warm-up requests first.

### DGX Spark (GB10, 128 GB), wholly on the GB10

| Model | Prompt | Prefill tok/s, 512 ids | Prefill tok/s, 4,096 ids | Decode tok/s, 512 ids | Decode tok/s, 4,096 ids | First token ms, 512 ids | First token ms, 4,096 ids |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next, FP4-Local folder | Code | 1,317 | 2,840 | 59.1 | 69.6 | 393 | 1,448 |
|  | English prose | 1,651 | 2,894 | 54.8 | 39.4 | 314 | 1,421 |
|  | Korean prose | 1,447 | 2,850 | 49.4 | 49.5 | 359 | 1,443 |
| Qwen3.8-Flash-Next, NVFP4 folder | Code | 1,225 | 2,544 | 45.3 | 54.8 | 423 | 1,615 |
|  | English prose | 1,526 | 2,596 | 38.4 | 29.5 | 340 | 1,583 |
|  | Korean prose | 1,334 | 2,558 | 36.0 | 33.8 | 388 | 1,607 |
| Qwen3.8-Flash-Next `UD-Q4_K_XL` | Code | 824 | 1,708 | 46.4 | 48.8 | 626 | 2,403 |
|  | English prose | 1,086 | 1,747 | 45.1 | 38.6 | 476 | 2,351 |
|  | Korean prose | 929 | 1,718 | 47.3 | 41.6 | 556 | 2,390 |
| Qwen3.6-35B-A3B `UD-Q4_K_M` | Code | 1,860 | 2,848 | 78.0 | 83.8 | 279 | 1,444 |
|  | English prose | 2,189 | 2,828 | 84.4 | 68.0 | 238 | 1,454 |
|  | Korean prose | 2,090 | 2,826 | 81.6 | 75.3 | 249 | 1,454 |

### RTX 5090 32 GB, native Linux

The Qwen3.8 models do not fit the card: it holds part of the routed experts and reads the rest from host RAM
("card + host RAM"). Qwen3.6 runs wholly on the card.

| Model | Prompt | Prefill tok/s, 512 ids | Prefill tok/s, 4,096 ids | Decode tok/s, 512 ids | Decode tok/s, 4,096 ids | First token ms, 512 ids | First token ms, 4,096 ids |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next, FP4-Local folder, card + host RAM | Code | 558 | 1,382 | 73.7 | 82.9 | 920 | 2,966 |
|  | English prose | 659 | 1,522 | 53.7 | 52.3 | 780 | 2,694 |
|  | Korean prose | 528 | 1,602 | 49.1 | 55.7 | 973 | 2,560 |
| Qwen3.8-Flash-Next, NVFP4 folder, card + host RAM | Code | 554 | 1,187 | 59.5 | 63.9 | 927 | 3,454 |
|  | English prose | 644 | 1,378 | 48.1 | 46.7 | 798 | 2,975 |
|  | Korean prose | 523 | 1,476 | 46.0 | 46.4 | 981 | 2,779 |
| Qwen3.8-Flash-Next `UD-Q4_K_XL`, card + host RAM | Code | 517 | 1,124 | 67.6 | 64.8 | 992 | 3,647 |
|  | English prose | 616 | 1,284 | 49.1 | 44.9 | 833 | 3,193 |
|  | Korean prose | 509 | 1,385 | 52.0 | 50.6 | 1,008 | 2,961 |
| Qwen3.6-35B-A3B `UD-Q4_K_M` | Code | 7,922 | 11,223 | 273.8 | 294.3 | 67 | 368 |
|  | English prose | 8,326 | 11,238 | 296.0 | 244.5 | 64 | 367 |
|  | Korean prose | 8,182 | 11,245 | 274.9 | 275.0 | 65 | 367 |

## Output language filter (`--output-lang ko`, 0.4.5)

Measured on one DGX Spark (GB10, driver 580.178.04), not under the timing lease: `ctx=8192`, f16 cache, temperature 0.6,
top-p 0.95, top-k 20, seed 42, 320 tokens, thinking off, `cache_prompt` false, the same 10 Korean prompts a model
(commit `6b50c9f56`; `4b66a687f` lets the Korean set write symbols such as ㎡ and ㈜). Full design and sweep:
[`docs/research/output-lang-filter.md`](research/output-lang-filter.md). A count is the prompts whose answer held a
character of another script (Chinese, Cyrillic or kana):

| Model | Draft | Filter off | Default bias (−5.0) | `hard` |
|---|---|---|---|---|
| Qwen4-35B-A3B `UD-Q4_K_XL` | off, lookup | 7 of 10 (45 characters: 39 Chinese, 6 Cyrillic) | 0 of 10 | 0 of 10 |
| Qwen3.8-Flash-Next `UD-Q4_K_XL` | mtp | 1 of 10 (9 Chinese characters) | 0 of 10 | 0 of 10 |
| Inkling 2 Mini `UD-Q4_K_XL` | recall | 0 of 10 | 0 of 10 (the same output as off) | 0 of 10 |

No answer held a U+FFFD replacement character. Two explicit requests for Chinese and Japanese text, at temperature 0 on
Qwen4-35B-A3B, passed under the default bias. Tapes on three prompts:
[filter off](https://tape.midagedev.com/r/2wupf6ib2i8ie693mt7n) (32 foreign characters),
[`--output-lang ko`](https://tape.midagedev.com/r/pt9kq726gz5w4e8rbrqx) (none) and
[the explicit requests](https://tape.midagedev.com/r/tujgi4d59zfuqggbbrgp). Speed, Qwen4-35B-A3B with no draft, three
interleaved rounds of 200 tokens at a prompt depth of about 16 to 40: 58.49 → 58.18 tok/s (−0.53 %) at temperature 0.7
and 60.97 → 58.71 (−3.71 %) at temperature 0. Reading the logits on the host switches off `next_ahead` pipelining, which
is the greedy loss; with the filter off there is no cost. With the lookup draft the same A/B read +0.13 % and +0.80 %,
and with Qwen3.8-Flash-Next's MTP draft +2.46 % and +0.02 %.

## Inkling 2 Small & Mini A/B sittings (0.4.4 / 0.4.5, RTX 5090)

**Inkling 2 Small** (`UD-Q2_K_XL`) on one RTX 5090 at 600 W (`bloomery-serve` at serving defaults, `--place` unset,
context 262,144, first D ids of a prose corpus, 128 tokens at temperature 0, one fresh server a row, four rounds under
the timing lease, no row flagged `[cold]`, `[cpu-busy]` or `[other-busy]`, 95 % interval of change).

Prompt stream (`BLOOMERY_XSTREAM=off` vs unset, commit `139ce4ba3`; card served 0.553 vs 0.079 of router picks in gate run):

| Row | Off | On | Change |
|---|---|---|---|
| Prompt, 512 ids | 80.13 | 170.29 | +112.53 % ± 1.14 % |
| Prompt, 4,096 ids | 82.84 | 154.17 | +86.11 % ± 0.74 % |
| Decode at depth 512 | 29.75 | 35.76 | +20.19 % ± 0.58 % |
| Decode at depth 4,096 | 26.68 | 32.31 | +21.08 % ± 0.50 % |

K/V floor (`BLOOMERY_KV_FLOOR=off` vs unset, 2,300 vs 1,531 card experts at 8,192 floor, commit `770553977`; prompt stream on in both arms):

| Depth | Prompt, off → floor | Change | Decode, off → floor | Change |
|---|---|---|---|---|
| 512 | 172.76 → 185.07 | +7.12 % ± 0.94 % | 36.09 → 38.72 | +7.27 % ± 1.13 % |
| 4,096 | 155.93 → 180.70 | +15.89 % ± 0.18 % | 32.65 → 36.44 | +11.62 % ± 1.97 % |
| 32,768 | 149.60 → 179.18 | +19.77 % ± 0.18 % | 32.45 → 35.99 | +10.93 % ± 1.33 % |

Earlier 0.4.4 sittings (six rounds, `--ctx-size 32768`, 512-id prompt, 128 tokens greedy): adaptive residency moved
decode from 21.20 (`BLOOMERY_RESIDENCY=off`) to 26.59 tok/s (+25.4 % ± 3.6 %; prompt 83.22 vs 82.83), and pinning the
engine thread to the worker pool's dispatcher slot moved decode from 26.88 to 30.48 tok/s (+13.38 % ± 3.58 %; prompt
81.96 to 84.79, +3.45 %).

**Inkling 2 Mini** (`UD-Q4_K_XL`, 0.4.5, commit `4f21d17b0`, four rounds vs main `c75347b8c`): moving prefix checkpoint
K/V copies to their own stream under the first decode step took prompt 512 ids from 6,464.65 → 7,013.56 tok/s
(+8.49 % ± 0.69 %), prompt 4,096 ids 6,620.75 → 6,665.04 (+0.67 % ± 0.77 %), decode @ 512 184.62 → 184.81, and
decode @ 4,096 178.55 → 179.16.

## Amazon Ergo (0.4.4, RTX 5090 + 256 GB RAM + NVMe)

Unofficial quantization [`midagedev/Amazon-Ergo-GGUF`](https://huggingface.co/midagedev/Amazon-Ergo-GGUF) (336.04 GB in
13 shards, `IQ1_S` / `IQ2_XXS` / `Q3_K`). On one RTX 5090 32 GB with the file on NVMe, `generate_ergo`'s plan at
`ctx=2048` holds 474 of 16,128 routed experts on card, 243.0 GB in host RAM, and 60.96 GB paged from NVMe. Greedy, 128
tokens, one load a row through a source build's `generate_ergo` (`ctx=2048` for 512-id rows, `8192` for others):

| Prompt | Prompt tok/s | Decode tok/s |
|---|---|---|
| 512 synthetic ids, two loads | 29.9 / 29.4 | 6.66 / 6.30 |
| 4,096 synthetic ids | 32.7 | 7.03 |
| the first 4,096 ids of the README | 26.0 | 7.15 |

A Korean chat prompt of 65 ids decoded at 6.53 tok/s. Through `bloomery-serve` at `--ctx 32768` (untimed), the plan kept
317 routed experts on card, loaded in 44.3 s, and answered one English and one Korean chat.

## Dual NVMe mirrored shards (`0.3.13`, RTX A6000 + RTX 3090)

A byte-identical copy of shards on a second NVMe drive, named by a `<prefix>.shard-dirs` sidecar
([`docs/serving.md` 5.4](serving.md#54-when-the-host-cannot-hold-the-experts-either)), lets the NVMe tier dispatch
misses across both drives. Measured on the 0.3.13 tarball's `bloomery-serve`, RTX A6000 + RTX 3090, one cold request of
512 ids then 128 generated, three rounds each, host room pinned via `BLOOMERY_HOST_ROOM` (`docs/cards/mirror-ab-*.card`):

| Model | Room | `--place` | Decode tok/s, one drive → two | Prompt tok/s, one drive → two |
|---|---|---|---|---|
| DeepSeek V4.1-Flash Q3_K_M | 80G | `bp` | 16.9 → 22.4 (+32 %) | 26.1 → 40.5 (+55 %) |
| Mistral Large 4 UD-IQ1_S | 80G | `a` | 3.02 → 4.23 (+40 %) | 13.5 → 21.5 (+59 %) |
| GLM-5.3-Flash UD-Q4_K_XL | 48G | `bp` | 5.51 → 8.22 (+49 %) | 30.3 → 54.0 (+78 %) |
| Kimi K3.1 Pro IQ1_S | 232G | `bp` | 2.94 with two drives (4.99 under `--prefill steps`) | 12.5 (3.80 under `--prefill steps`) |

One drive read ~4.2–4.7 GB/s and two ~5.9–7.2 GB/s. The sidecar has no effect when `arena=0`.

## Qwen4-35B-A3B on a 12 GB card and small RAM (0.4.2 / 0.4.3)

**Step prefetch hint (`BLOOMERY_HINT_STEP`, on by default on Linux):** Qwen4-35B-A3B `UD-IQ4_NL`, one RTX 5090 with
`BLOOMERY_CARD_BUDGET=11G BLOOMERY_HOST_ROOM=10G`, `-ub 512`, `BLOOMERY_DRAFT=off`, host held to a cgroup `MemoryMax`
(page cache dropped before each server), 4,032-id prompt, 128 greedy tokens, mean of 4 rounds at 12G and 3 at 16G (95 % CI):

| Cap | Prompt | Hint off | Hint on (default) | Change |
|---|---|---:|---:|---|
| 12G | code | 51.90 | 65.31 | +25.8 % ± 10.0 |
| 12G | Korean | 75.27 | 88.67 | +17.8 % ± 12.8 |
| 16G | code | 113.18 | 120.04 | +6.1 % ± 1.2 |
| 16G | Korean | 125.78 | 127.76 | +1.6 % ± 2.6 (inside the ruler) |

Note: these rows are from the round's build before review fixes (one 12G code row on the fixed build read 58.13 tok/s,
n=1). Prompt rate did not move (592/606 code, 595/573 Korean at 12G). With `BLOOMERY_CKPT_BUDGET=1G` under the 12G cap
(off by default), paged bytes dropped from 6.08 GB to 3.24 GB, decode rose to 80.36 (code) / 101.37 (Korean) tok/s, and
prompt to 1,134 / 1,102 tok/s (4 rounds each).

**RTX 3060 12 GB (WSL2, 27.4 GiB RAM):** 0.4.2 `bloomery-serve`, `--ctx-size 32768`, ~4K chat prompt (4,007 Korean,
3,915 code), 300 greedy tokens, median of three requests on one server (Korean / code):

| Start | Decode tok/s | Prompt tok/s |
|---|---|---|
| `BLOOMERY_HOST_ROOM=10G -ub 512` (pages 3.02 GB) | 55.22 / 57.41 | 786.8 / 859.2 |
| `-ub 512`, room unset (pages none) | 52.07 / 52.30 | 831.3 / 830.8 |
| no lever (`-ub 4096`) | 54.77 / 54.19 | 1,556.4 / 1,524.7 |

On the same machine, `UD-IQ4_XS` (10G room, `-ub 512`) decoded at 60.9 / 60.6 tok/s (+7.3 % / +4.7 % over `UD-IQ4_NL`).
With `--ctx-size 262144`, the 0.4.3 candidate decoded at 53.8 / 53.7 tok/s and read prompts at 1,236 / 1,188 tok/s
(compared to 41.3 / 41.6 tok/s when uncapped context left no room for the residency pool, which is why unset `--ctx-size`
caps at 262,144 from 0.4.3). On RTX 5090, `UD-IQ4_XS`'s 80 trunk `hc_*_up` Q6_K matrices requantize once to Q8_0 at load
(137,625,600 B → 178,257,920 B, max |err| 2.890e-2 vs f32 dequant, 0.70 s on host).


