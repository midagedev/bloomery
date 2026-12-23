# Performance ideas tried, dropped or held

Before you start a speed idea, search this page (and `docs/cards/`) for it. Each row was built and measured without a
gain, killed by a derivation, dropped in review, or held with a reason. The "revisit if" column says what would have to
change before the idea is worth another round; `—` means the source names nothing. Each row links its evidence: a
card in `docs/cards/`, a commit or pull request of this repository, or a line of the maintainers' working documents
in [rig-log](https://github.com/midagedev/rig-log/tree/main/docs/bloomery) (`rig-log:<file>:<line>`, mostly
Korean). The full conditions and numbers are there; this page only names them.

Read every row with its machine and date. Most rows before 2026-11-17 ran on the A6000 + 3090 box (sm_86, 6 MB L2
on the 3090); the box has had one RTX 5090 (sm_120, 96 MB L2, GDDR7) since then. A row killed by a fact of the old
card (its L2 size, no FP8 units, a second card) may open again on the new one: its "revisit if" says so.

When a round ends without merging its speed claim, add its row here in the same pull request as its card.

## Built and measured, not merged

### CUDA kernels and graphs

| Idea | Where | Result | Why not | Revisit if |
|---|---|---|---|---|
| Fold V4.1's attention tail into the hca kernels (q rope into the segment pass; inverse rope and the heads' q8_1 into the merge) and make the per-layer resident-bias launch one launch per row: −159 nodes a decode step | `crates/gpu` hca/flash/route_dial, DS41 and ERNIE 5.5; code on branch `perf/ds41-attn-tail-fold-parked` | 5090, 3 rounds: depth 512 +0.4 / −0.4 % in the warm rounds, depth 4096 0.999 ± 0.040; predicted +1.6..3.3 % ([`ds41fold-ab`](cards/ds41fold-ab.card)) | The step is bound by the host expert leg (8.09 of 14.42 ms at depth 512, [`ds41fold-stats`](cards/ds41fold-stats.card)) | V4.1 decode becomes card-bound. Read `BLOOMERY_STEP_STATS=1` first: card-side node cuts pay only when the card chain is the critical path |
| Bulk copies by the tensor memory accelerator (`cp.async.bulk`, 1D or tensor) into the FP8 W8A8 tile's shared memory | Nemotron 3.5 Decision NVFP4, 5090 | 13.3 ms against 14.3 ms at 143 tokens with `cp.async`, no difference from 1,031 tokens on | The first bulk copy a process runs makes the driver hold 3.4 GB of the card until the process ends (driver 615.71.09; 1.07 GB on a GB10): a 60-line CUDA program with one such copy shows it alone. The tile shipped with it from 2026-10-29 to 2026-12-17 | A driver that does not take the memory; a kernel whose gain is worth it |
| A host expert's listing priced once a chunk in the bulk pass's host/card split (`BLOOMERY_PREFILL_BULK`), as the unions pay it | V4.1 Flash Q3_K_M, 5090 + host, 16,384 ids | It moved next to no host expert to the other side, by the split's own counts of one prompt an arm (2026-12-22, both arms beside a compiler; [`ds41pp-loan`](cards/ds41pp-loan.card) holds that sitting's walls, not these counts): the hottest experts are already copied by the first chunk's rows, and where the rest are split the link is the longer side | The listing itself is what to cut: one union a layer reads each host expert once, whatever its rows | The split's sides change: a faster link or a colder prompt |
| A dense MXFP8 tile of 192 x 128 outputs for a prompt chunk's thousands of rows, beside the W8A8 tile it would replace | Mistral 5 Nano's bulk prompt, 5090 | Kernel alone, one process, the new tile always first, no paired rounds: 467 against 427 TFLOPS at 4,096 x 3,072 weights and 4,032 rows, 414 against 434 at 4,096 rows, 225 against 324 at 384 ([`m5prompt-bulk-tile`](cards/m5prompt-bulk-tile.card)). [derived] ~10 ms of a 1,200 ms prompt of 14,856 ids | The gain is the size of the ruler, and only at a multiple of 192 rows; the W8A8 tile reads the same form | A prompt whose dense products are most of the wall |
| A fourth block per SM on qkv and o_resid | Qwen3.8-27B full card, 5090 | −1.37 % ([`lb4`](cards/lb4.card)) | Register spills cost more than the block buys | — |
| Two-iteration Q6_K down walk | Qwen3.8-27B full card, 5090 | −0.81 % ([`q6win`](cards/q6win.card)) | The walk was not waiting on the guard it removed | — |
| One-step L2 lookahead in the Q4_K row walk | Qwen3.8-27B full card, 5090 | −0.76 %, 6 rounds ([`q4la`](cards/q4la.card)) | The prefetches cost issue slots and L2 traffic the warps in flight already cover | A card with a different memory system |
| gate.up gemv at 40 warps an SM | Qwen3.8-27B full card, 5090 | −1.51 %, 6 rounds ([`gateup-occ5`](cards/gateup-occ5.card)) | Occupancy was not the gap; the probe's spill was the cost | — |
| Row-prefetch entries for the gemvs | Qwen3.8-27B full card, 5090 | 83.92 against 86.70 tok/s, −3.21 %, 6 rounds ([`rowpf5090`](cards/rowpf5090.card)) | The row prefetch costs on GDDR7 as on the 3090; only the integrated GB10 keeps it | — |
| Read-only no-allocate loads (`ld.global.nc.L1::no_allocate`) on the Q4_K gemv weights | Qwen3.8-27B full card, 5090 | 86.25 against 86.69 tok/s, −0.51 % ([`q4hint-na`](cards/q4hint-na.card)) | The read-only path costs more than the L1 room it frees | — |
| Programmatic dependent launch (PDL) on 289 edges of the decode graph | Qwen3.8-27B full card, 5090 | 83.55 against 83.88 tok/s, −0.39 % ([`pdlprobe`](cards/pdlprobe.card)) | Early-launched secondary blocks hold SM slots through the primary's tail; the gap per boundary is already 0.18 µs ([`pdl-gap-5090`](cards/pdl-gap-5090.card)) | — |
| Grid barrier in place of layer boundaries; one megakernel with `grid::sync` | CUDA decode | 0.18 µs gap a boundary on the 5090; a barrier costs ~0.72–2.4 µs (rig-log:plan-triage.md:3578, rig-log:research/sm86-closures-2026-11-20.md:90) | Nothing to remove | — |
| Q4_K gemv: hardware f16 conversion instead of the software scale path | CUDA decode, Q4_K gemv (sm_86) | SASS 312 → 196 instructions, yet the step +0.38 % slower (3/3), the op +6.7 % (rig-log:plan-ledger.md:535) | At ~700 GB/s these kernels are not issue-bound | — |
| Q4_K/Q5_K decode gemvs on 128-bit (`U32x4`) loads | Qwen3.6-35B-A3B, A6000 | +0.34 % ± 0.15 at depth 6, +0.34 % ± 0.10 at 4096, 6 rounds, against a +1.5..8 % band (rig-log:plan-triage.md:728) | Under the band | — |
| QK dot on tensor-core mma in the flash kernel (`BLOOMERY_FLASH_MMA=1`) | V4.1 flash, A6000 | Slower at every depth: d6 4.339 → 6.150 ms, d4096 6.484 → 7.078 ([5acf956f5](https://github.com/midagedev/bloomery/commit/5acf956f5)) | Lever stays off | More warps per block, smaller segments with a split merge, a Q hi/lo split |
| Fused Qwen3 gate·up SwiGLU plus the down input's q8_1 in one kernel | Qwen3 MoE decode | Decode slower ([fca817171](https://github.com/midagedev/bloomery/commit/fca817171)) | The step quantizes `h` in its own launch again | — |
| GEMM m > 1 tile | A6000 | Both sittings under the band, the tile arm slower ([8ec672c2a](https://github.com/midagedev/bloomery/commit/8ec672c2a)) | — | — |
| `gemm_q4k` step as a two-barrier flow on partial tiles | `gemm_q4k_moe_t512`, A6000 | Partial step 3,533 cycles, 11 % over main ([`q3gemmd-ncu-t512`](cards/q3gemmd-ncu-t512.card)) | Reverted | — |
| Fold grid for pass-row attention at 8 rows or fewer | Qwen3.8 prompt attention | 0.308 against 0.113 ms at 8 rows (PR #753) | The grid does not fill the card | — |
| Split-K Q3_K gemv for V4.1's `wo_b` (`BLOOMERY_Q3K_SPLIT`) and its launch thread | V4.1 decode | Undecidable; re-derived −60..−150 µs a step, 0.26–0.64 % (rig-log:plan-ledger.md:1696, [e28c7e23b](https://github.com/midagedev/bloomery/commit/e28c7e23b)) | Below the ruler; kernels deleted | — |
| Shared-memory staging in V4.1's hc_pre batch | V4.1 hc_pre | Slower at T = 5; ptxas split the 40-load batch ([1ffa18dea](https://github.com/midagedev/bloomery/commit/1ffa18dea)) | — | — |
| Sinkhorn on one lane in hc_pre | V4.1 hc_pre | 9× slower (rig-log:plan-triage.md:1991) | — | — |
| Transpose-reduce in the Mamba-2 decode step | Mamba-2 decode | Reverted ([a9d0f64a5](https://github.com/midagedev/bloomery/commit/a9d0f64a5)) | The shared reduction tree pays in the prefill pass, not the decode step | — |
| Staged shared-memory activation walk for the MXFP8 gemv at two and three columns | GB10 (DGX Spark) | 5–10 % slower at two columns, level at three; +4–7 % at four, which shipped ([ea840911c](https://github.com/midagedev/bloomery/commit/ea840911c)) | — | — |
| Load-time engram rows arriving under the step launch (load3) | V4.1 decode | +0.07 % ± 0.63 % at depth 6, 5 rounds, against +0.75..1.06 % predicted (rig-log:plan-ledger.md:1666) | The warm wait was 112–136 µs, not 407–460, and the graph launch grew | — |
| Every load of a one-row launch in front of its first product (the hyper-connection norm, down and up; the F32 router in one-warp blocks) | `hc_gated.rs`, `arch/qwen3moe/router.rs`, Qwen4-35B-A3B `UD-Q4_K_XL`, 5090, step without a draft | 267.2 / 267.1 against 267.0 / 267.0 tok/s, 2 rounds ([`q4dec-ladder`](cards/q4dec-ladder.card)); predicted -160 us a step | The launch still takes the trip to memory it waits for; only taking a launch out of the dependent chain paid (the same card: conv and delta step in one launch, -78 us) | - |
| q.k.v, z and beta.alpha of a delta layer as one launch over one laid-out slab | the same step | 279.3 / 279.1 against 278.8 / 278.8 tok/s for the three as two launches beside each other ([`q4dec-ladder`](cards/q4dec-ladder.card)) | z already runs under the conv and the delta step, and beta.alpha fits beside q.k.v: order gives what the join would, with no kernel | A layer where nothing covers z |
| No handoff launch at one row where the router's ids are the card's places | the same step | 278.8 against 277.4 tok/s, +0.5 %, 2 rounds ([`q4dec-ladder`](cards/q4dec-ladder.card)) | Under the 0.8 % the card asked for a second path through the walk | The handoff on the critical path of a shorter step |
| The routed experts' q8_1 inside the joined down's warps, no quantizer launch | the same step, `kquant/down_join.rs` | 288.6 against 285.9 tok/s, +0.9 %, 3 rounds; reading the quantizer launch's columns 294.4, +3.0 % ([`q4dec-join`](cards/q4dec-join.card)) | Each of the 512 blocks quantizes the token's eight slots again: 11.8 us for the Q5_K form, 8.2 for the Q6_K one, against about 6.6 [derived] over the columns | - |
| The narrow hyper-connection mix's norm and down as one launch in a verify (`hc_narrow`, 2,048-value streams, rank 256) | Qwen4-35B-A3B `UD-Q4_K_XL`, 5090, DFlash 2 | conv 456.1 against 460.2, struct 957.0 against 976.7, prose 366.2 against 366.2 tok/s, 5 rounds, ids equal ([`q4dec-enter`](cards/q4dec-enter.card)); predicted +0.9..3.5 % | At one row the same fold pays because the launch waits on one trip to memory; at 2 to 8 rows the wide block holds the norm's walk and the down's products one after the other, and the wider the window the more it loses | A block whose norm runs beside the down's loads |
| The PLE rows' host read before the graph's launch call instead of after it | Qwen4-35B-A3B, DFlash 2, 5090, greedy, five rounds | conv 462.9 against 464.5 tok/s with main's order, struct 977.4 / 979.1, prose 367.1 / 368.0: nothing either way ([`q4dec-order`](cards/q4dec-order.card)) | The idle gap a trace shows there is nsys's own launch cost | — |

### Host CPU tier and thread pool

| Idea | Where | Result | Why not | Revisit if |
|---|---|---|---|---|
| Quantize an identical input once, found by comparing contents | CPU decode | 62.83 → 61.03 tok/s, 4 rounds all lost (rig-log:cpu-dispatch-plan.md:39) | — | Only where the input is known to be the same by structure |
| Dispatch width limit, dynamic row distribution, malloc threshold, CPU governor | CPU decode pool | Measured and rejected (rig-log:cpu-dispatch-plan.md:59) | — | — |
| Idle workers prefetch the next weights into the bus gaps (`idle-prefetch` branch) | CPU decode | wo span −19 %, MoE down +29 %, −9.5 % in all (rig-log:cpu-dispatch-plan.md:63) | The gap is the main thread's critical path; filling the bus slows it | — |
| Transparent huge pages for the weight arena | CPU decode | THP 7.9 GB confirmed, no difference (rig-log:cpu-dispatch-plan.md:63) | — | — |
| `BLOOMERY_SPIN=0` at 32 threads (one per core) | CPU pool | A loss: 4.2503 → 3.7913 tok/s, spin on → off (rig-log:facts.md:57) | Spinning pays while threads ≤ cores | Oversubscribed pools only |
| `BLOOMERY_SPIN=200000` (ten times the default spin before a worker parks) | Mistral 5 Nano, drafted and plain, 5090 + 32 cores | Conversation −0.4 / +5.6 / +11.1 / +5.8 % over four pairs, plain +12.8 / +1.2 %, prose −4.9 / +0.8 % ([`m5dec-spin`](cards/m5dec-spin.card)); undecided, the default stays | The gain is in the rounds where other work held 2 to 8 cores; a quiet round parks few workers inside a window and gains nothing | A host whose cores other work shares, or a model whose services lie more than 0.3 ms apart |
| Split the fused CPU attention per row into latent halves (`BLOOMERY_ATTN_HALVES=2`) | CPU attention | depth 4096 9.87 → 10.50 ms a step, depth 1024 3.06 → 3.57 ([fa8f54bdf](https://github.com/midagedev/bloomery/commit/fa8f54bdf)) | Lever off | A key split (changes the float order) |
| IQ1_S one-column host dot: stack loads instead of 32 `vpextrw` index extractions | Ergo 1.8 bpw host tier, znver3 | T = 32 −7 %, T = 1 −6 % ([`iqhost-ergo-kernels`](cards/iqhost-ergo-kernels.card)) | — | — |
| Lane tail-block floor in the pool (k31lane2) | fixture ab-decode | −0.12 % ± 1.6, 6 rounds ([`k31lane-ab`](cards/k31lane-ab.card)) | Under the dispatch scatter | — |

### Expert tier: paging, NVMe, memory

| Idea | Where | Result | Why not | Revisit if |
|---|---|---|---|---|
| mlock the K3.1 host set | K3.1 bp, box NVMe | Paged picks miss 46 % against ~5 % under the page cache's LRU ([`k31-host-lock-probe`](cards/k31-host-lock-probe.card)) | The hot set needs the page cache more than the host set needs the lock | — |
| Pinned host arena instead of anon | K3.1 bp | tg 3.30 against 3.59 tok/s, one cold request each ([`k31-arena-mem`](cards/k31-arena-mem.card)) | — | — |
| `read_ahead_kb` 2048 on the NVMe | K3.1 bp | tg 3.30 → 1.99, −40 %; 450 → 974 GB read ([`k31-readahead-ab`](cards/k31-readahead-ab.card)) | Read-around centred on the fault wastes half of each window | — |
| A 34 GB O_DIRECT arena instead of the mapping | K3.1 bp | tg 2.04 against 3.19–3.30 ([`k31-arena-probe`](cards/k31-arena-probe.card)) | Every miss goes to the drive; the page cache re-served most picks | — |
| A smaller host room so the plan flips to an arena | K3.1 | 252G 3.19, 232G 3.04, 212G 2.86 tok/s ([`k31-room-sweep`](cards/k31-room-sweep.card)) | The arena's LRU reads ~1.5× the bytes of the static set | — |
| `posix_fadvise(WILLNEED)` for the missing pieces | K3.1 mapping route | tg 3.23 against 3.19–3.30; major faults −60 %, bytes the same ([`k31-mirror-probe`](cards/k31-mirror-probe.card)) | Serial advice costs as much as it saves | — |
| `watermark_scale_factor` 500 | K3.1 host tier | Equal to the default; no reclaim calls ([`k31-watermark-probe`](cards/k31-watermark-probe.card)) | The missing ~300 µs is not reclaim | — |
| An unhosted churn pool for an unset residency (victims served from the file mapping) | A6000, plan a | −37.5 % ± 1.1 (40.74 against 65.14 tok/s) against +15..50 predicted ([`churn-unhosted`](cards/churn-unhosted.card)) | The pool stays hosted; unhosted is opt-in | — |
| A prompt-start bulk hint for paged host experts | Qwen4 paged tier, 5090 | −13 % pp with memory free ([88a6cfe9e](https://github.com/midagedev/bloomery/commit/88a6cfe9e)) | Removed | — |
| Pass prefill (default) instead of `--prefill steps` on K3.1 serve | K3.1 serve | tg 2.94 against 4.99 (passes put decode on the plan's NVMe arena floor) ([`k31-rel-serve`](cards/k31-rel-serve.card)) | README names steps for K3.1 | — |

### Multi-card, node tier, link

| Idea | Where | Result | Why not | Revisit if |
|---|---|---|---|---|
| V4.1 two-card split `bp` (A6000 + 3090) | V4.1 decode | p50 step gain 0.525 / 0.921 ms against 1.9..4.3 predicted; the card FAILed (rig-log:plan-triage.md:2124) | `break_even` stays unset | Two cards on one box again |
| Qwen3.8 two-card `bp` | Qwen3.8 serve | 44.95 against 61.22 tok/s for the A6000 alone (rig-log:plan-triage.md:2297) | — | — |
| Zero-copy host-mapped stores, or a whole 419 MB copy, for the tier's prompt rows | Qwen3.8-27B bp prefill, A6000 + 3090 | pp 1,229 / 1,345 against 1,483 packed ([`q38tier-ab`](cards/q38tier-ab.card)) | The 3090's mapped writes run at ~1.9 GB/s; the copy engine at ~23.5 GB/s | — |
| K-EXAONE-2.0 with the Spark as an expert-tier node | ws + Spark over TCP | 9.59 tok/s against a 12.5..15.5 band, at the serial end ([`exaone-spark-1114`](cards/exaone-spark-1114.card)) | The node leg ran after the host leg, not under it | The node leg hidden under the host leg |
| V4.1 with the Spark as an expert-tier node over TCP, warm | ws 5090 + GB10 | 41.2–42.5 tok/s (23.8–24.3 ms a step) against ws alone 16.5–17.5 ms ([`rdma0-node-rdma`](cards/rdma0-node-rdma.card)) | Each trip's round trip makes the node leg serial after the card front; RDMA was projected at 45–48 tok/s, still below | — |
| K-EXAONE-2.0 with the Spark node tier over RDMA | 5090 + GB10, RDMA | +2.0 % (95 % −21.3..+25.3), unresolved ([`ergoproxy-fold`](cards/ergoproxy-fold.card)); an earlier sitting read all rows cold ([`ergoproxy-iq2xxs`](cards/ergoproxy-iq2xxs.card)) | Under the +7 % band edge; node scatter 8.5 % | A sitting with warm rows and the THREADS=31 base arm |
| Pin the node-tier pump to a spare core | K-EXAONE node tier, RDMA | +1.5 % (−1.0..+4.0), 4 paired rounds, against a +5 % kill ([`pumppin-ab2`](cards/pumppin-ab2.card)); on top of THREADS=31 +5.7 % (−3.4..+14.8) ([`ergoproxy-w31`](cards/ergoproxy-w31.card)) | Below the kill; the pin stays opt-in | — |

### Speculative decoding

| Idea | Where | Result | Why not | Revisit if |
|---|---|---|---|---|
| Two drafts in every window, without the stop on their probability | Mistral 5 Nano MTP, 5090 + host, greedy, 1,200 ids | 217.4 against 227.7 tok/s on conversation, 233.8 against 244.4 on prose, 3 rounds ([`m5dec-fork`](cards/m5dec-fork.card)) | A row the trunk refuses still costs its 0.8 ms, most of it host experts | A verify whose rows cost under 0.4 ms |
| n-gram drafting on the prompt set | CPU decode | 1.19 accepted a step against a 1.39 break-even (rig-log:cpu-dispatch-plan.md:60) | — | — |
| The Markov head alone as a draft | DSpark | acc/positions 0.059–0.077 on five corpora against 0.34–0.36 break-even (rig-log:research/markov-accept-e6-report.md:3) | — | — |
| A margin guard that re-steps wide-verify rows | Inkling 2 recall draft | No help (widemargin, PR #1235) | — | — |
| Recall draft at depth 4,096 | Inkling 2 Mini | −8.7 % [derived from two sittings] (rig-log:plan-triage.md:3615) | — | A depth cut-off rule that turns the draft off past it |
| Draft rotation from a seeded start on the default draft | A6000, N = 512 | n1 −1.05 % ± 0.19, n2d −0.49 ± 0.13, n2l −0.51 ± 0.31 ([`defaulton-rot-n1`](cards/defaulton-rot-n1.card)) | Rotation loses on the first request | The seed fix's follow-up card |
| The DSpark and n-gram lookup drafts on the V4.1-Flash-1214 seat at agent depth | DeepSeek-V4.1-Flash-1214 Q3_K_M-engram-Q8_0, RTX 5090, 0.4.7 at the serving defaults (r8 on) | A 52,326-id code-edit request, 512 ids, two rounds: first request decode plain 35.7 / 49.0 tok/s, lookup 42.3 / 40.3, DSpark 33.9 / 31.5; repeats on the cached prefix plain 62.8–69.8, lookup 50.5–54.1, DSpark 36.0–43.3 ([`deepdraft1214`](cards/deepdraft1214.card)) | DSpark's bytes on the one card leave 972 card experts of plain's 1,485; lookup accepts 0.27–0.38 of what it drafts | A second card for the draft (`BLOOMERY_DSPARK_CARD`), or a placement where the draft costs no expert |
| Read-once MTP verify (q35ro) | Qwen3.8-27B dense, A6000 | Undecidable: the draft did not load on the dense file ([`q35ro`](cards/q35ro.card)) | The instrument did not run the term | A run where the draft loads |
| LoRA self-draft with a 32-row draft pass and a 32-row verify (SoloSpec two-pass) | Qwen3.8-27B Q4_K_M, RTX 5090 and GB10 | A 32-row unit is 3.62 plain steps on the 5090 and 1.94 on the GB10 ([`solo-cv32`](cards/solo-cv32.card)); a block of two is 7.2 and 3.9 steps before its heads, against the paper's 6.0–7.5 accepted ids [derived] | Slower than plain on the 5090; on the GB10 under the in-file MTP draft at width 3 ([`solo-mtp35-w3`](cards/solo-mtp35-w3.card)) | The grouped GEMM walks a weight byte at the gemv's rate at 16–64 rows (its intercept is 2.6 steps on the 5090), or an NVFP4 file whose few-row unit measures under 2 steps |
| Draft Qwen4-35B-A3B from the publisher's separate MTP sidecar (Q8_0) in place of the target file's own MTP layer, and find that sidecar when no draft is named | Qwen4-35B-A3B `UD-Q4_K_XL`, 5090 | 4 rounds: −3.10 % ± 2.81 % at depth 512, −2.02 % ± 0.95 % at depth 4,096 ([`mtp-infile-q4-5090`](cards/mtp-infile-q4-5090.card); the sidecar against plain, not quiet, in [`mtp1207-q4-5090`](cards/mtp1207-q4-5090.card)) | The in-file layer an unset draft already serves is as fast or faster; plain is 24.13 % and 29.81 % below it | A republished sidecar, or a target file that carries no MTP layer |

### Load, serve and prompt

| Idea | Where | Result | Why not | Revisit if |
|---|---|---|---|---|
| Mistral 5 admit floor 8 or 4 (more admits a unit), or the common 32 | 5090 + host, a 4096-id prompt, 384 rows, untimed looks | 1,676 tok/s (8), 1,532 (32) against 1,940 (16, taken); 1,045 at 4 (with the old three-part copy) (`M5_ADMIT_FLOOR`'s PIN, crates/gpu-mistral5/src/stream.rs) | Below 16 the lane's backlog (87 ms at 8) and the picks' host time (174 ms) take the gain back; above it fewer experts move | A pick whose host cost does not grow with its admits |
| Load the kernel bundle on a helper thread beside the weights upload (jitovl) | GPU load | 0 gain ([3fefea9fc](https://github.com/midagedev/bloomery/commit/3fefea9fc)) | The driver serializes a same-context upload against `cuModuleLoadData` | — |
| Cut the prompt into 256-row units (`BLOOMERY_PREFILL_CUT=256`) | Qwen3.8 prose, A6000 | decode p50 39–40 against 46 tok/s ([`prefillcut-decode`](cards/prefillcut-decode.card)) | A residency warm-up transient per cut | — |
| Half-split ubatch overlap (ds41overlap) | V4.1 prefill | +19 ms a layer (rig-log:research/cardnext-design-report.md:65) | — | — |
| `xstream=admit` on the prompt path while the residency word runs | MiniMax-M3.1-Flash NVFP4, A6000 + 3090 | pp512 101.82 → 88.38 (−13.2 %), pp4096 −3.7 %, against −0.5..−1 % predicted; decode +33 % ([`speed039-m31-xstream`](cards/speed039-m31-xstream.card)) | The admit lane is the suspected term; the off-arm follow-up has no recorded result | The `xstream=off` arm |
| Hy4 split (pipelined) serving arm instead of admit | Hy4, 5090 | Warm, split / admit in tok/s: split wins pp4096 (499 / 455) but loses pp512 (417 / 430) and decode (40–43 / 41–48) ([5e71effb4](https://github.com/midagedev/bloomery/commit/5e71effb4)) | Admit kept for decode and short prompts | — |
| KV give-back reset after a long request (`--kv-giveback`) | Inkling 2 serve, 5090 | A long-then-short pair: −0.27 % wall, and the reset adds ~1.7 s to the request after the long one ([`cache046-giveback-pair`](cards/cache046-giveback-pair.card), [`cache046-giveback-pair2`](cards/cache046-giveback-pair2.card)) | Default off | The partial relay's pair |
| Sampler: O(V) hot-bucket top-p, pure min-p prefilter | `crates/sampler` (PR #1316) | min-p peaked row main 200.5 / 216.6 / 211.1 / 171.8 µs, branch 115.6 / 254.1 / 115.5 / 243.2 µs ([`sampminp-ab`](cards/sampminp-ab.card)) | Undecidable: `sample_bench` scatters 10–42 % between processes | An instrument that holds sub-millisecond sampler timings to ~1 %. The top_k = 0 normalizer (~1 ms a call) is issue #1317 |
| V4.1's bulk prompt pass (`BLOOMERY_PREFILL_BULK`) for a server's prompts of 2,048 to 8,191 ids, which an unset lever leaves in groups | V4.1 Flash Q3_K_M, 5090 + host, served, two rounds a sitting | 2,100 ids: 336.4 / 243.3 against 261.8 / 259.6 tok/s in groups ([`ds41bulk-serve`](cards/ds41bulk-serve.card)). 4,096 ids: 390.7 / 483.9 against 436.9 / 432.8 ([`ds41bulk-default`](cards/ds41bulk-default.card)); on the 1214 file 484.6 / 525.6 against 456.6 / 528.2, and the 128 ids after it 37.9 / 25.0 against 47.7 / 50.9 ([`ds41bulk-1214`](cards/ds41bulk-1214.card)). At 8,192, the least it does take, x1.77 / x1.86 ([`ds41bulk-8k`](cards/ds41bulk-8k.card)) | A pass copies most of what a longer one does: 2,627 experts at 4,096 ids against 4,524 at 16,384, a quarter of the ids | A measurement between 4,096 and 8,192 ids, which nobody took; a faster link; experts that stay in RAM through the first long prompt |

### Metal

| Idea | Where | Result | Why not | Revisit if |
|---|---|---|---|---|
| Bit-exact M-row mat-vec layouts that walk the weights once for three or more rows (A4, A8) | Metal mat-vec | Slower ([4c7c6b778](https://github.com/midagedev/bloomery/commit/4c7c6b778)) | The registers a thread holds | — |
| Chunked simdgroup-MMA delta core | Metal prompt pass, M4 Pro | +1.39 % slower against −200 ms predicted (rig-log:plan-triage.md:756) | — | — |
| A 128-slot routed experts tile | Metal prompt pass, M4 Pro | +100 ms (rig-log:plan-triage.md:756) | Threadgroup memory cuts occupancy | — |
| One indirect command buffer replayed per token | Metal dispatch, M4 Pro | 8.31 ms both ways on a 580-dispatch chain, development evidence ([`mac-m20-dispatch`](cards/mac-m20-dispatch.card)) | — | — |
| bloomery's own Q4_K mat-vec variant instead of llama.cpp's loop | Metal, M4 Pro | 0.91 against 0.90–0.94 of the bus ([`mac-m22a-gemv`](cards/mac-m22a-gemv.card)) | Wins only on the M1 Pro | — |

## Killed by a derivation (not built)

| Idea | Where | Derivation | Revisit if |
|---|---|---|---|
| Mistral 5 Nano's take-back run beside the next draft instead of before it | 5090 | The take-back reads 0.03 to 0.05 ms of a 7.5 ms window without a profiler ([`m5dec-tanh`](cards/m5dec-tanh.card)); the 0.3 ms an nsys trace shows there is the trace's: under 0.5 % | — |
| L2 persistence window for hot tensors | GPU decode | No hot tensor fits the 6 MB L2 (rig-log:plan-ledger.md:1151) | **Open again on the 5090** (96 MB L2) |
| FP8 KV cache, storage only | KV cache | sm_86 has no FP8 math, and e4m3 KV has the bytes of our q8_0 KV (rig-log:plan-triage.md:3574) | Only if FP8 attention math is wanted (sm_120) |
| Q4_0 for decode speed | GPU decode | Not issue-bound (rig-log:plan-ledger.md:1151) | — |
| Remove the −8 bias operations in `q4k_nibble` | Q4_K gemv | Removing 116 instructions made it slower, so 24 cannot win; bits change (rig-log:plan-ledger.md:535) | — |
| Multi-stage `cp.async` (3–4 stages) for small-M GEMM | CUDA GEMM | 1 block an SM; decode ceiling Qwen3 ≤ 10.7 %, V4.1 ≤ 2.7 %, expected ~0 (rig-log:plan-triage.md:3396) | — |
| Instruction-side GEMV tricks (CUTLASS int4 magic numbers, lop3, e2m1 LUT, epilogue scale) | CUDA GEMV | `_sel` already 579–701 GB/s on the A6000; the dp4a path has no per-element int→float (rig-log:plan-triage.md:3363) | — |
| Flash attention with 3-stage `cp.async`, a 128-key tile and f16 VKQ | CUDA attention (sm_86) | 106,496 > 102,400 B shared; registers; bits (rig-log:research/q3flashlit-design-report.md:182) | — |
| Attention head-group order for L2 | CUDA attention | ≈ 0, under the shadow (rig-log:research/q3flashlit-design-report.md:181) | — |
| `token_embd` on the card | V4.1 placement | 1.32 GB VRAM = 79 experts = +0.16 ms a token, for a 10 KB H2D (rig-log:research/v41-audit-load-report.md:46) | — |
| Router-predicted next-layer expert prefetch | host expert tier | ~5 % of the transfer hidden (external measurement) (rig-log:research/post-fused-levers.md:35) | — |
| Cache hot experts in the 128 MB L3 | host expert tier | Working set 8× over (rig-log:research/post-fused-levers.md:36) | — |
| IQ2-class 2.6 bpw full requantization | quantizer | PPL +9 % (rig-log:research/post-fused-levers.md:37) | — |
| Attention on the host (MoE-Lightning) | host tier | Our KV is in VRAM; no transfer to move (rig-log:research/host-surplus.md:36) | — |
| PowerInfer hot/cold split | host tier | Its premise hides GPU→CPU transfers; our experts run in place (rig-log:research/host-surplus.md:37) | — |
| Verify on the CPU, draft on the GPU | speculative | CPU verify of the dense part alone is 51.8 ms (rig-log:research/host-surplus.md:27) | — |
| KT-style L2 M-tiling in the AVX2 host kernel | host CPU kernel | Pays from m_e ≳ 110; ours is ≤ 86 (rig-log:plan-triage.md:3257) | — |
| Split the host batch by rows | host expert tier | The whole batch is 2.1–4.0× better (rig-log:plan-triage.md:3299) | — |
| Threadripper 3995WX in place of the host CPU | hardware | Same 8-channel DDR4 ceiling (~113 tok/s); per core ~0.65× (rig-log:research/cpu-llm-ideas.md:45) | — |
| Qwen3-0.6B as a draft | speculative | Break-even α 0.56–0.62 (rig-log:plan-ledger.md:1151) | — |
| ik-style verify batch (k + 1 rows a layer) on V4.1 | speculative | k = 1 24.7, k = 2 22.4 against 25.3 tok/s (rig-log:plan-ledger.md:883) | — |
| k = 2 verify width | speculative | 25.8 tok/s at skew against 30.2 for k = 1 (rig-log:research/spec-decoding-report.md:37) | — |
| Verify width w = 1 chosen by survival probability | speculative | ≤ +2 % (rig-log:plan-triage.md:3254) | w > 1 is a design input |
| Resident-expert self-draft (shared + top-r) | speculative | Break-even a > 0.71 at skew; plain verify loses even at a = 1 (rig-log:research/spec-decoding-report.md:58) | A teacher-forced restricted-routing run (10k tokens) |
| Layer-skip self-draft (SWIFT, Kangaroo, LayerSkip) | speculative | Half the layers is D ≈ 20 ms (rig-log:research/spec-decoding-report.md:59) | — |
| Draft-head vocabulary cut and Markov W2 in bf16 | DSpark head | 0.72–0.89 ms predicted inside 0.3–1.6 ms already measured, under the ruler (rig-log:plan-triage.md:3236) | — |
| Lighter draft heads (MXFP8, picked-row, lm_head + argmax fusion) | DSpark head | Already a Q8_0 picked-row list; probabilities need whole rows (rig-log:plan-triage.md:3204) | — |
| V4.1 from a quant ws cannot hold, with the Spark as node tier | ws + Spark | UD-IQ3_XXS needs 233 GB of non-Engram bytes against Q3_K_M's 245: no need; UD-Q4_K_XL is parity (37.3 / 37.2 ms) ([`iq3xxs-spark`](cards/iq3xxs-spark.card)) | — |
| A second card as expert tier for Nemotron 3.5 Lightning | A6000 box | Worth 0: the whole file fits one card ([`lightning-card32-a6000`](cards/lightning-card32-a6000.card)) | — |
| Inkling 2 Small host-leg qdot instruction cuts | 5090 + host | ~0..+1 % [derived], under the ruler ([`iqhost-small-rows`](cards/iqhost-small-rows.card)) | — |
| Two prompt units in flight on Mistral 5 Nano's placed pass (one unit's card back and front under the other's host union) | 5090 + host | After the relu² flush the card's exposed work is 0.65 ms a block-unit (front 0.20, download 0.06, back 0.39) against the host union's 13.9 ms at 384 rows: under 5 % of the walk ([`m5prompt-pp`](cards/m5prompt-pp.card), `generate_mistral5 --prompt-stats`) | The host union falls below the card's work a block-unit (host experts streamed, or a hot card set) |
| Chunked (WY) GDP delta in Mistral 5 Nano's placed prompt pass | 5090 + host | `gdp_delta` is 0.23 s of the 4.5 s 4096-id walk, and the mixer runs in the pass's shadow under the host union (13.9 ms against the card's 3.9 ms a block-unit): 0 on the wall ([`m5prompt-pp`](cards/m5prompt-pp.card)) | The host leg leaves the critical path; then up to ~0.17 s a 4096-id prompt [derived: 0.23 s to ~0.06 s] |
| Per-landing-batch route GEMMs in Mistral 5 Nano's admit shadow (the resident slots' GEMM before the landing waits, each landing batch's after its own event) | 5090 + host | nsys of a 4096-id walk with no lever set (admit on, floor 16, 384 rows): in 117 of 371 layer-batches the card's chain (the pick's copies, then the GEMM) outlasts the host union, and there the GEMM it could move under the copies is at most 91 ms of the 2,286 ms walk (4 %); the other 172 wait 562 ms for the host union ([`m5s3-nsys`](cards/m5s3-nsys.card), `tools/ref/m5prompt-nsys.sh`) | The host union falls under the card's shadow (a faster host union, or more admits a unit) |
| Resume the encode of a re-sent chat at a byte checkpoint (prefix-reuse encode) | `crates/tokenizer`, serve host path | The fragment memo (`crates/tokenizer/src/memo.rs`) takes the same warm term (encode of the conversation: 36 of 52 ms of host time at 203k tokens, Nemotron 3 Nano 4B, 5090) down to 0.9 ms with no boundary proof: NFC, the SPM space prefix and special tokens each need one per family for a checkpoint, and none for a whole fragment keyed by its bytes (`crates/tokenizer/tools/ttft-probe.py` and, on the box, rig-log `tools/tokspeed/ttft-probe.sh`; `bloomery-tokbench --memo-mb`) | The templates write no special token between messages (a plain-text transcript is one fragment, so a changed tail re-encodes all of it) |
| Parallel encode of one long prompt over safe cut points | `crates/tokenizer` | Helps a cold first request only (the encode is 0.17 ms per 1k tokens on tekken, 0.33 on Qwen, 1.0 on Gemma SPM; a cold prefill of the same tokens is 127 s at 203k); every later request is a memo hit | A workload of one-shot long prompts |
| Subnormal operands ride the shared MMA GEMM tile (`mma_fits` staging predicate `bits & 0x7fff_ffff <= 0x5700_0000`), or the exact replay narrows to the marked sub-tiles | `crates/gpu/src/gemm/f32tile.rs` (`mma_fits`, `MmaTile::replay`), every BF16, E4M3, MXFP8 and scaled-FP4 dense site | A replaying block costs 27x the MMA block's L2 sectors (131.9 M against 4.8 M measured on Mistral 5's 3072-row site, 32x derived), so one replaying CTA of a one-wave grid makes its call ~27x slower. Census (a `BLOOMERY_MMA_CENSUS=1` build, `tools/ref/mma-census.sh`, one 4.5 k and one 5.7 k token pass on the 5090): Qwen3.8-27B NVFP4 4,368 MMA launches over 850,176 blocks, 0 replayed; ERNIE-5.5-Flash F8M4 15,336 over 357,120, 0 replayed; Qwen3.8-27B Q4_K_M, Nemotron Bolt and Lightning and the V4.1 Q3_K_M file launch no wide MMA tile (their dense sites are Q-types or gemm32, whose refusal is non-finite only). The one payer is Mistral 5 (MXFP8, ReLU²), fixed at its producer (`relu2_clamp_rows` flushes subnormals). Either change moves the PTX of every MMA kernel and re-pins gate assertions that name the subnormal refusal (`gate_gemm`'s `dense_mma` subnormal-column bits and its 1e-42 refused columns, `gate_bf16`'s `mma.neighbours`, `gate_mxfp8`'s doc) for a family that pays nothing | A family with BF16, E4M3 or MXFP8 dense weights and small or squared activations shows replayed launches in the census; flush at its producer first, the predicate second |
| V4.1's bulk pass: the attention's scratch in the bytes of the experts' GEMM scratch (one stream, no overlap) | V4.1 prefill, 5090 | ~360 MB less room, ~21 fewer experts lent and copied back, ~25 ms of a 7,200 ms pass of 16,384 rows (2,277 tok/s, [numbers](numbers.md)) | The room, not the wall, is what stops a pass: a K/V that leaves too few slots for 16,384 rows |

## Dropped in review (no timing taken)

| Idea | Where | Why not |
|---|---|---|
| Rewrite the AVX2 qdot helpers in one `unsafe {}` with unsafe `#[target_feature]` fns | `crates/qdot` (#1318 draft) | Breaks R1, and gains nothing: the build is `target-cpu=znver3`, so the helpers already inline |
| Parallel single-slot activation quantization (`Slot0Par`) | `crates/model` ops (#1318 draft) | ~250 lines of new unsafe concurrent code resting on a span property qdot does not state; the gain's sign cannot be derived |
| `LANE_MIN_COLS` threshold on the lane path | `crates/model` (#1318 draft) | Changes the measured lane path at an unmeasured threshold |
| `GROUP_INLINE` 16 → 64 | `crates/model` (#1318 draft) | Four times the inline stores on every group call, to spare a spill only n_used ≥ 7 groups take |
| `ClaimState` padded to 64 B | `crates/model` (#1318 draft) | 64 times the claims memory, and a reset that touches n lines |
| Inline hints and a split of the attention segment cores | `crates/model` attn (#1318 draft) | `objdump` on main shows `flash_segment_heads` already inlines them |
| Splitting a `#[target_feature]` kernel body into non-inlined helpers | host kernels | 10–13 % loss (AGENTS.md; rig-log:facts.md:111) |
| One-pass safetensors header parser | `crates/safetensors` (#1322 draft) | Under serde_json's `arbitrary_precision` (every Metal build) floats become a private map and the f64 readers refuse |
| Inner threads and unsafe in `requant` | `crates/gguf` (#1322 draft) | Metal's loader already runs 8 workers over sites |

## Held (not built)

Each row is as of its source's date. Check the code before acting on one: some may have landed since.

| Idea | Where | Estimate | Why held | Revisit if |
|---|---|---|---|---|
| Render memo: keep the Jinja output of messages already seen | `crates/serve` `render_chat`, `crates/jinja` | Guard + render is 13.5 of the 15.5 ms of host time at 203k tokens (947 KB, 14 ns a byte), 87 % of the host path left after the fragment memo and 22 % of the warm TTFT (Nemotron 3 Nano 4B, 5090) | A template's output for one message depends on its position and neighbours (namespace state, last-turn rules), so a memo is not exact by construction | A profile of `render_chat` that names the term (guard, per-message clone, the engine's output building); a template-independent proof of per-message purity |
| Whole-word memo before the BPE merges (a table of word bytes to ids), as in a published Gemma-4 tokenization write-up | `crates/tokenizer` | At most about 2x on a cold text [derived: `perf` puts the merge heap and push at 58 % of the Qwen encode] | The warm conversation, the case that costs TTFT, is covered by the fragment memo | A workload of many distinct long cold texts, where the cold encode is what is waited for |
| Special-token prefilter indexed by three bytes, or a byte trie per pair group | `crates/tokenizer` `SpecialPrefilter::present` | A text position that begins `<u` still tries every `<unusedN>` needle of Gemma's vocabulary (6,242 `starts_with` calls, about 25 us a position at 3-5 ns each [derived, not measured]); HTML `<ul>`, `<u>` and `#include <unistd.h>` pay it; the same cost as before the two-byte index, which only removed the other `<` positions | Pre-existing, and seen only on a Gemma-family vocabulary with `<u` in the prompt | A profile of a Gemma chat with HTML or C++ text that names `present`; the random pair-index test is the oracle for a change |
| Overlap the prefill prologue (`plan_group` sync H2D) | DS41 `body/prefill.rs` | 2.4 % at 512, 3.7 % at 4096 if `constants.tsv`'s 77.3 µs/token holds | That constant is stale; the ds41fold-stats run printed `prologue_ms=41.7` against `chain_ms=1566.6` for 512 ids on the 5090, about 2.6 % [derived] | A prefill round |
| Decode refresh: full-image pageable sync copy | DS41 `body.rs` | ~0.07 % | Below the ruler | `params_us` above 50 µs |
| Candidate no-op launches, 10 a step | DS41 | 0.14 % | Needs conditional graph nodes | cuda-oxide gains them |
| DSpark FeatureTap D2H through pageable memory | DS41 `body.rs` | — | DSpark is not the serve default | The next DSpark round |
| Decode-seed pick at the prompt's end (the last group's counts at the decode's floor, not the prompt's 64) | DS41 call stream, P = 4096 | At most the ~299 ms warm-up excess of a 512-token answer, ~4 % of its decode [derived] ([`ds41depth-n512`](cards/ds41depth-n512.card)) | Every flip copies 16.77 MB before the first token, so the net is under the warm-up excess; the gap falls to ~2 ms by step 192 by itself, and the residue after it is the larger part | Answers at depth ≥ 4096 that stay under ~150 tokens become the serve's common case |
| A bigger card pool for long context (V4.1 decode keeps +15.7 host slots, +1.48 ms p50 a step at d = 4096 after 384 steps) | DS41 residency, 5090 | ~879 ms of a 512-token answer at d = 4096 [derived] ([`ds41depth-n512`](cards/ds41depth-n512.card)) | The 1.4 GB the word `mid-p4-s1` leaves free is the context's room under the ctx placement default (floor + grow), not slack | A placement round that re-plans the pool against the context's room |
| index_key at 256 threads | DS41 | — | An unverified note of a cuda-oxide sm_120a codegen issue | Someone reproduces or rules it out |
| Prefetch host experts during card attention | DS41 | — | Likely killed by bytes (16.85 MB a pick against L3) | — |
| Qwen3.6 MTP draft's prompt store as one wide GEMM walk | Qwen3.6-35B-A3B, A6000 | ≤ 0.8 % [derived] ([`q36store-pp`](cards/q36store-pp.card)) | Hides at most that under the trunk | — |
| L2 prefetch in the decode join | CUDA decode | 0.7–1.3 % (rig-log:plan-triage.md:3286) | At the ruler's edge | — |
| `head_norm` in f32 instead of f64 | CUDA head | +1.7..2.3 % (rig-log:plan-triage.md:3278) | Needs a bit re-pin | — |
| `launch_bounds` 2 blocks an SM | CUDA (sm_120a) | — (rig-log:plan-triage.md:3209) | Compute the wave count from `gate-ptx-spill`'s regs first | — |
| Two-card tensor split of the serial card front | two cards | V4.1 +3..17 %, Qwen3.8 −3..+28 % [derived] (rig-log:plan-triage.md:3253) | Hangs on one inter-card reduction's latency | Two cards again; reject at ≥ 20 µs |
| Prefill route enqueue on an SMT sibling | host prefill | +3.0..7.6 % at P = 4096 [derived] (rig-log:plan-triage.md:3294) | Behind q8_K | Read `stat prefill enqueue_ms` |
| Registered shared-memory host arena (exllamav3 #341) | host tier swap | −0.27 ms a token V4.1 [derived] (rig-log:plan-triage.md:3251) | A design input | Registration under 0.02 s/GiB |
| GPUDirect Storage / NVMe P2PDMA | host tier | — (rig-log:plan-triage.md:3309) | Module options and a reboot; user's call | — |
| Draft-ahead | speculative | +0.7..3.9 % (rig-log:plan-triage.md:3287) | — | — |
| Confidence head to skip weak drafts (`conf_proj` is loaded, unused) | DSpark | A draft wins only at p > 0.61 [derived] (rig-log:plan-triage.md:3237) | Needs confidence against acceptance measured | — |
| Qwen3 public DFlash draft | Qwen3 | 1.04–1.31× [derived] (rig-log:plan-triage.md:3263) | Waits on s | s ≤ 0.35 |
| Inkling 2 Mini DSpark draft on the server | Inkling 2 Mini | 8-row verify 37.5 ms against a 6.5 ms step: chat 0.35× (rig-log:plan-triage.md:3584) | The verify pass's one kernel | Verify rows shaped at step level |
| Metal few-row `qmv_mma` (MLX) | Metal | — (rig-log:plan-triage.md:3203) | Measure `metal_matvec_time` mrow first | — |
| Skip-softmax sparse attention | Qwen3 / V4.1 attention | Qwen3 pp4096 +1.6..5.3 % [derived] (rig-log:plan-triage.md:3245) | Changes the output; the user's call | — |
| Tiered requant of Qwen3.8 (hot experts at more bits) | quantizer | 23 → 79–92 tok/s on 3×3090, KLD 0.045 → 0.091 (rig-log:plan-triage.md:2057) | Doubles KLD | Only as a separate, marked file |
| Expert pruning (REAP), shared bases (MoBE), PagedMoE precision, HOBBIT miss policy | expert storage | — (rig-log:plan-triage.md:3178–3190) | Storage only, or waits on the miss rate | The miss rate measured |
| Two streams in one pass on Qwen3.6 | Qwen3.6-35B-A3B, A6000 | +32..48 % [derived] ([`q36rows-pass`](cards/q36rows-pass.card)) | The runner refused `GEN_SLOTS` on that file | — |
| A static hot-expert card set for Mistral 5 (each layer's most-routed experts on the card, not the id prefix) | 5090 + host, prompt and decode | Host picks a row a layer 4.87 (id prefix of 262) -> 2.69 (the 262 most frequent on the other half of the chonk router-stats prompts) [derived]: the prompt's host union ~45 % shorter, the decode host leg under the card's shadow | mistral5 has no residency map: its places are an id prefix and its loaders read id ranges | A residency map (places by table) for mistral5, or the common seed/warm profile reaching it |
| `xstream` split for Mistral 5 Nano's placed pass (admit was built on 2026-12-18) | 5090 + host | Admit alone: pp 4096 903.6 -> 2023.1 tok/s, pp 16384 894.5 -> 2248.3 ([`m5stream-pp-admit`](cards/m5stream-pp-admit.card)); after it the walk's host union and the card's shadow are even at 4.5 ms a 384-row block-unit, beside 2.0 ms of host enqueue [prompt-stats look] | The ring pass has no form for ungated clamped relu² pairs (mistral5's `ring_refusal`), and the card it would load is already at the host's share | An MXFP4 relu² ring pass, after the card's route GEMM and the admit's host enqueue are cut |
| Two prompt units in flight on Mistral 5 Nano's placed pass, after admit (the row under "Killed by a derivation" predates it: the host union was 13.9 ms a block-unit then) | 5090 + host | The host thread's waits for the card's segment between two unions (sums up, back, next front, route ids down): cuEventQuery spin 221 ms + cuEventSynchronize 156 ms of a 2,286 ms 4096-id walk under nsys, so at most ~16 % [derived] ([`m5s3-nsys`](cards/m5s3-nsys.card)) | A second set of the pass's buffers and per-unit host ports: the common prompt-pass owner's work (passwalk), not one family's | That owner lands |
