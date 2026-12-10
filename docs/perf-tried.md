# Performance ideas tried, dropped or held

Before you start a speed idea, search this page and `docs/cards/` for it. Each row below was either built and
measured without a gain, dropped in review, or held on paper with the reason. The "revisit if" column says what
would have to change before the idea is worth another round. A card named in a row holds the full conditions and
numbers; this page only points to it.

When a round ends without merging its speed claim, add its row here in the same pull request as its card. A row
holds the idea, where it was tried, the measured result (`[derived]` when only computed), why it did not land, and
what would reopen it.

## Built and measured, not merged

| Idea | Where | Result | Why not | Revisit if |
|---|---|---|---|---|
| Fold V4.1's attention tail into the hca kernels (q rope into the segment pass; inverse rope and the heads' q8_1 into the merge) and make the per-layer resident-bias launch one launch per row: −159 nodes a decode step | `crates/gpu` hca/flash/route_dial, DS41 and ERNIE 5.5 callers; code on branch `perf/ds41-attn-tail-fold-parked` | 5090, one lease, 3 rounds: depth 512 +0.4 / −0.4 % in the warm rounds, depth 4096 0.999 ± 0.040; predicted +1.6..3.3 % from the node count ([`ds41fold-ab.card`](cards/ds41fold-ab.card)) | The step is bound by the host expert leg (8.09 of 14.42 ms at depth 512, [`ds41fold-stats.card`](cards/ds41fold-stats.card)); card nodes before the MoE go do not shorten it | V4.1 decode becomes card-bound (all experts on the card, or a faster host tier). Read `BLOOMERY_STEP_STATS=1` first: card-side node cuts pay only when the card chain is the step's critical path |
| Sampler: O(V) hot-bucket top-p, pure min-p prefilter that filters while it builds candidates | `crates/sampler` (PR #1316, reverted in 874df60c9) | ws, one lease, 4 rounds: min-p peaked row main 200.5 / 216.6 / 211.1 / 171.8 µs, branch 115.6 / 254.1 / 115.5 / 243.2 µs; untouched cells moved up to ±13 % ([`sampminp-ab.card`](cards/sampminp-ab.card)) | Undecidable: `sample_bench` scatters 10–42 % from process to process | An instrument that holds sub-millisecond sampler timings to about 1 %. The top_k = 0 normalizer cost (about 1 ms a call) is issue #1317 |
| A fourth block per SM on qkv and o_resid | Qwen3.8-27B full-card decode, 5090 | −1.37 % ([`lb4.card`](cards/lb4.card)) | The register spills cost more than the extra block buys | — |
| Two-iteration Q6_K down walk | Qwen3.8-27B full-card decode, 5090 | −0.81 % ([`q6win.card`](cards/q6win.card)) | The walk was not waiting on the guard the change removed | — |
| One-step L2 lookahead in the Q4_K row walk | Qwen3.8-27B full-card decode, 5090 | −0.76 %, 6 rounds ([`q4la.card`](cards/q4la.card)) | The prefetches cost issue slots and L2 traffic that the warps already in flight cover (GDDR7) | A card with a different memory system |
| gate.up gemv at 40 warps an SM | Qwen3.8-27B full-card decode, 5090 | −1.51 %, 6 rounds ([`gateup-occ5.card`](cards/gateup-occ5.card)) | The occupancy was not the gap (`q4k_gemv_sel` already runs 40 warps at 83.3 % of the bus); the probe's spill cost the rest | — |
| mlock of the K3.1 host set | K3.1 bp on the box NVMe | The paged picks miss 46 % against about 5 % under the page cache's LRU ([`k31-host-lock-probe.card`](cards/k31-host-lock-probe.card)) | The hot set needs the page cache more than the host set needs the lock | — |

## Dropped in review (no timing taken)

| Idea | Where | Why not |
|---|---|---|
| Rewrite the AVX2 qdot helpers in one `unsafe {}` with unsafe `#[target_feature]` fns | `crates/qdot` (#1318 draft) | Breaks R1, and gains nothing: the build is `target-cpu=znver3`, so the helpers already inline |
| Parallel single-slot activation quantization (`Slot0Par`, XClaims super-block chunks) | `crates/model` ops (#1318 draft) | About 250 lines of new unsafe concurrent code. Its correctness rests on a per-type span property that qdot does not state, and the sign of its gain cannot be derived |
| `LANE_MIN_COLS` threshold on the lane path | `crates/model` (#1318 draft) | Changes the measured lane path at an unmeasured threshold |
| `GROUP_INLINE` 16 → 64 | `crates/model` (#1318 draft) | Four times the inline stores on every group call, to spare a spill that only n_used ≥ 7 groups take |
| `ClaimState` padded to 64 B | `crates/model` (#1318 draft) | 64 times the claims memory, and a reset that touches n lines |
| Inline hints and a split of the attention segment cores (`kq_dot_fa4`, `flash_v_accum`) | `crates/model` attn (#1318 draft) | `objdump` on main shows `flash_segment_heads` already calls neither: they are inlined |
| One-pass safetensors header parser (`UniqueValue` visitor) | `crates/safetensors` (#1322 draft) | Under serde_json's `arbitrary_precision`, which every Metal build turns on through bloomery-serve, floats become a private number map and `parse_unique`'s f64 readers refuse; it also lost the tensor names in per-field refusals |
| Inner threads and unsafe in `requant` | `crates/gguf` (#1322 draft) | Metal's loader already runs 8 workers over sites |

## Held on paper (not built)

Most rows are from the V4.1 audit of 2026-12-10 (read-only, on `ed1b2c8f3`; every figure `[derived]`). Read the
ds41fold row above first: on the 5090 the decode step is host-bound, so the card-side items below are worth
less than their node counts say.

| Idea | Where | Estimate | Why held | Revisit if |
|---|---|---|---|---|
| Overlap the prefill prologue (`plan_group` sync H2D) | DS41 `body/prefill.rs` | 2.4 % at 512, 3.7 % at 4096, if `constants.tsv`'s 77.3 µs/token still holds | That constant is stale; read `stat prefill prologue_ms` first and drop under 1 %. The ds41fold-stats run printed `prologue_ms=41.7` against `chain_ms=1566.6` for a 512-id prefill on the 5090 (recorded in that card), about 2.6 % [derived] | A prefill-focused round |
| Decode refresh: full-image pageable sync copy | DS41 `body.rs` | About 0.07 % | Below the ruler | `params_us` above 50 µs |
| Candidate no-op launches, 10 a step | DS41 | 0.14 % | Needs conditional graph nodes | cuda-oxide gains conditional nodes |
| DSpark FeatureTap D2H through pageable memory | DS41 `body.rs` | — | DSpark is not the serve default | The next DSpark round: use a pinned read |
| Router | DS41 | — | Already at the DRAM floor | — |
| Store the Qwen3.6 MTP draft's prompt walk as one wide GEMM walk of up to 256 rows | Qwen3.6-35B-A3B prefill, A6000 | At most 0.8 % [derived] | The new 5 ms hides under the trunk at most that much ([`q36store-pp.card`](cards/q36store-pp.card)) | — |
| index_key at 256 threads | DS41 | — | Excluded on an unverified note of a cuda-oxide sm_120a codegen issue | Someone reproduces or rules out that issue |
| Prefetch host experts during card attention | DS41 | — | Likely killed by the byte comparison (16.85 MB a pick against L3) | — |
