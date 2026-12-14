# P0 Measurement Plan and Results — Baseline Cost of Full-Transcript Continuation

Before wiring KV-key continuation into the request path, measure where full-transcript
re-sending spends tokens, wall time, and host RAM today. Every numeric figure below is tagged
`[measured]` (live server measurement or observed source constant) or `[derived]` (predicted from
codebase rules or computed from `KvLayout` formulas).

**Live P0 measurement conditions (`[measured]`):** `bloomery-serve 0.4.7` (a development build, `fd5a006eb014`), model alias `qwen4`,
`4` slots, `RTX 5090`, `2026-12-14`.

---

## 1. Measured P0 Results and Remaining `[derived]` Estimates

### 1.1 Per-turn tokens recomputed in a growing conversation

- **Measured (`bloomery-serve 0.4.7` (a development build, `fd5a006eb014`), `qwen4`, `4` slots, `RTX 5090`, `2026-12-14`):**
  - Growing conversation (`5` turns at `~8k` tokens with reasoning): every turn after the first
    recomputed **`23` tokens** (`cache_n` `7,954` of `7,977` …), **`prompt_ms ~30`** `[measured]`.
  - On this family and configuration, prefix matching already reuses everything except the new turn.
- **Unmeasured families kept as `[derived]` reference:**
  - **Qwen3.8-Flash-Next (`qwen38` CUDA, `CHECKPOINT_EVERY = 4096` `[measured]` constant):** under
    `preserve_thinking = false`, divergence before `n - 1` (`~4` `[derived]` tokens) misses the
    prompt-end checkpoint and falls back to the prior `user_start` mark or `4096` grid (up to
    `4,096` `[derived]` extra tokens).
  - **DeepSeek-V4.1-Flash (`deepseek41` CUDA, `v41-official.jinja`, ring shadows):** with `tools`,
    `[derived]` `prompt_n` ≈ $L_{\text{tail\_diff}} + L_{\text{new}}$; without `tools`, drops
    `<think>` and recomputes `[derived]` $L_{\text{ans}} + L_{\text{new}}$.

### 1.2 Parse + render + tokenize host time (`[measured]`)

Measured on `POST /v1/chat/completions/input_tokens` (`20` tools, JSON parse + template render +
tokenize, best of `3`, client wall time on the same host link; `bloomery-serve 0.4.7` (a development build, `fd5a006eb014`), `qwen4`,
`4` slots, `RTX 5090`, `2026-12-14`):

| Prompt tokens `[measured]` | Request body bytes `[measured]` | Wall time (best of 3) `[measured]` |
|---:|---:|---:|
| `11,991` | `56,960 B` | **`3.6 ms`** |
| `42,771` | `210,590 B` | **`15.5 ms`** |
| `83,811` | `415,430 B` | **`41.8 ms`** |
| `166,011` | `825,350 B` | **`132.9 ms`** |

### 1.3 Branch switch, alternating conversations, compaction, and resume

| Scenario | Measured on `qwen4` (`4` slots, `RTX 5090`, `2026-12-14`) or `[derived]` baseline |
|---|---|
| **Branch switch** (two turns back, then back to the tip) | **`14` tokens recomputed each, `prompt_ms ~28`** `[measured]`. |
| **Two alternating conversations** (`~15.7k` tokens each on the `4`-slot server) | After each conversation's first turn, **`17–19` tokens recomputed per turn, `prompt_ms ~40`** `[measured]`. |
| **After compaction** (system + tools `~4k–12k` `[derived]` tokens kept, summary replaces turns `1..k`) | Not measured in this run; on `4096`-checkpointed GDN seats, rounds down to `4096` `[measured]` grid (losing up to `4,095` `[derived]` prefix tokens). |
| **Session resume (after `--cache-ttl` or restart)** | Not measured in this run; without `/cache/save` + `/cache/load` (`6` `[measured]` rows in `docs/support.tsv`), **`100%`** `[derived]` of context is recomputed. |

#### Not measured

- **One slot with a small `--cache-ram`** (where alternating conversations or branches actually evict each other from host RAM).
- **A family whose template drops past reasoning** (retroactively mutating earlier assistant turns when a new user query follows a tool loop).
- **A restart** (session resume across server restart without saved cache files).

### 1.4 KV State Bytes per Token per Family (`[derived]` from source `KvLayout` formulas)

All byte sizes and cursor counts below are **`[derived]`** from the cited source code (not measured from a live `GET /cache` call yet).

| Family (representative model) | `prompt_cache` (`docs/support.tsv` `[measured]`) | Linear KV bytes / token `[derived]` | Fixed / checkpoint overhead per saved state `[derived]` | Total host snapshot at `100k` tokens `[derived]` | Source |
|---|---|---|---|---|---|
| **Qwen3.8-Flash-Next** (`48L`: `36` GDN + `12` selecting GQA, f16 KV `[measured]`) | CUDA + Metal | `25,344 B/tok` `[derived]` (`12 * (2048 + 256/4)`) | `149.29 MB` `[derived]` per checkpoint (`36 * 4,126,736 + 696,320 + 12 * 2,816`); current + `saved_points(100k)` (up to `7` `[derived]` pts at `every=4096`) ≈ `1.19 GB` `[derived]` | **`~3.73 GB`** `[derived]` (q8_0 KV `13,824 B/tok` `[derived]` -> **`~2.58 GB`** `[derived]`; boundary-only 1-ckpt saves `~1.05 GB` `[derived]` -> **`~2.68 GB`** f16 / **`~1.53 GB`** q8_0 `[derived]`) | `crates/model/src/arch/qwen35moe/place.rs:5348-5398`, `crates/runtime/src/stores.rs:790` |
| **DeepSeek-V4.1-Flash** (`40L`, latent `512` f16, 3 ratio-2 + 1 ratio-1 sources, idx `128`, `W=128` `[measured]`) | CUDA | `3,200 B/tok` compressed KV+idx + `40,960 B/tok` host ring shadow + `4 B/tok` history = **`44,164 B/tok`** `[derived]` | `~5.24 MB` `[derived]` window rings (`40 * 128 * 512 * 2`) + compressor pooling states | **`~4.42 GB`** `[derived]` today (with full ring shadow); **`~0.33 GB`** `[derived]` (`~13.6×` `[derived]` smaller) with boundary-only snapshot (no shadow) | `crates/model/src/arch/deepseek41/kv.rs:167-189,335-350`, `docs/models.md:126`, `crates/gpu-deepseek41/src/body/snap.rs:1325` |
| **GLM-5.3-Flash** (`34` KDA + `11` latent trunk, latent `512`, idx `128`, kpool `4` `[measured]`) | CUDA | `17,600 B/tok` `[derived]` (`11 * (1536 + 256/4)`, `+1,600 B/tok` `[derived]` with NextN) | `179.37 MB` `[derived]` per 1-lane KDA state (`34 * 5,275,652`) × (`1` + up to `10` `[derived]` `saved_points(100k)` at `every=512` ≈ `1.97 GB` `[derived]`) | **`~3.73 GB`** `[derived]` (boundary-only 1-ckpt: **`~1.94 GB`** `[derived]`) | `crates/model/src/arch/glm5next/place.rs:1460-1484,1770-1812` |
| **Qwen3.6-35B-A3B / Qwen3.5** | Metal only | GQA layers × `2 * kv_heads * head_dim * 2` (f16) — measure exact slope via `GET /cache` in P0 | GDN recurrent states × (`1` + `saved_points` at `every=2048` `[measured]`) | Measure via `GET /cache` in P0 | `crates/model/src/arch/qwen35moe/place.rs:2769-2908`, `crates/metal/src/arch/qwen3moe/session.rs:154` |
| **Mistral Large 4**, **MiniMax-M3.1**, **MiMo-V2.6**, **Muse Spark**, **Inkling 2** (Metal) | Attached (see `docs/support.tsv`) | Pure MLA/GQA or sliding-window/conv — measure `Δbytes / Δtokens` directly via `GET /cache` in P0 | `0` `[derived]` checkpoints for pure attention (`mistrallarge4`, `minimaxm3`, `musespark`); window/conv states for `mimo2`, `inkling2` | Measure via `GET /cache` at `4k`, `16k`, `64k` tokens in P0 | `docs/support.tsv` |

**Implication for pinning capacity (`[derived]`):**
- Under `--cache-ram 32G` (`34.36 GB` `[derived]`): today's snapshots hold roughly **`~9` cursors** `[derived]` at `100k` tokens on Qwen3.8 (f16) or **`~7` cursors** `[derived]` on DeepSeek V4.1. With Round 3 boundary-only snapshots (`snapshot_exact`), capacity rises to **`~12` cursors** `[derived]` on Qwen3.8 (f16) / **`~22`** `[derived]` (q8_0) and **`~100` cursors** `[derived]` on DeepSeek V4.1.

---

## 2. Counter vs. Probe Split

| Metric to measure | Already exposed (0 code changes)? | Exact existing source or probe needed |
|---|---|---|
| Per-turn tokens reused (`cache_n`), recomputed (`prompt_n`), `prompt_ms`, `cache_ms` | **YES — existing counters** | `POST /v1/chat/completions` (non-stream & stream: `usage` + `timings`, `api.rs:6483,6543`) and `POST /v1/responses` with **`stream: true`** (final SSE `response.completed`/`response.incomplete` carries `response.usage` + top-level `timings`, `responses.rs:1248,1665`). *(Non-stream `POST /v1/responses` emits `usage` only, not `timings`, at `responses.rs:1282-1293`.)* |
| Why a prefix cut kept fewer tokens than `common` | **YES — existing stderr log** | `CacheNote::Reuse` logged at `crates/serve/src/genloop.rs:1619-1626` (`common`, `ask`, `kept`, `held`, `past`, `reason` from `seqstate::Kept`). |
| KV bytes per snapshot (`Δbytes / Δtokens` + fixed intercept) | **YES — existing endpoints** | `POST /cache/fork` (`fork.rs:752-767`: returns `tokens`, `bytes`, `timings`) and `GET /cache` (`cacheapi.rs:97-146`: returns `ram.*` and `entries[*].{tokens,bytes,pinned,own_bytes}`). |
| Combined host floor (JSON parse + `to_chat` + `render_chat` + `Guard` + BPE tokenize) | **YES — existing endpoint** | `POST /v1/responses/input_tokens` (`responses.rs:262-276`) or `POST /v1/chat/completions/input_tokens` (`api.rs:1946`) timed by client wall clock (zero GPU call). |
| Branch switch / compaction / resume / alternating recompute | **YES — existing endpoints** | Replay request sequences against unmodified `bloomery-serve`, clearing state between trials via `POST /cache/clear` (`{"all":true,"pinned":true}`, `cacheapi.rs:167-225`), reading `timings`, `usage`, `GET /cache`, and `GET /metrics`. |
| **Internal breakdown inside the host floor (JSON parse vs `render_chat` vs `Guard` vs `tok.encode`)** | **NO — needs a lightweight probe** | `timings` clocks engine work only (`cache_ms`, `prompt_ms`, `predicted_ms`), and `/input_tokens` gives the combined host total. A ~15-line opt-in micro-bench (`cargo test --release --ignored` in `crates/serve`, runnable offline with no GPU) times `serde_json::from_slice`, `render_chat`, and `tok.encode` separately. |

---

## 3. Decision Gate (Updated After Live P0 Measurements)

These `[measured]` readings **hold wiring Steps 2–6** (and rule out building an `append` policy
for now; Step 1 `previous_response_not_found` was opened alone as PR #1344): on `bloomery-serve
0.4.7` (`qwen4`, `4` slots, `RTX 5090`, `2026-12-14`), existing token-prefix matching already
reuses everything except the new turn across growing (`23` tokens recomputed, `prompt_ms ~30`
`[measured]`), alternating (`17–19` tokens, `prompt_ms ~40` `[measured]`), and branch-switch (`14`
tokens, `prompt_ms ~28` `[measured]`) turns, so the prefill-recompute trigger that would justify
immediate engine/route wiring is not met here. What continuation by KV key still buys on this
configuration is eliminating repeated request payload bytes (`56,960 B`–`825,350 B` `[measured]`)
and host parse+render+tokenize time (`3.6 ms` at `12k` tokens, `15.5 ms` at `43k`, `41.8 ms` at
`84k`, `132.9 ms` at `166k` `[measured]`), plus any recompute avoided in the three unmeasured
regimes above (one slot with a small `--cache-ram`, a family whose template drops past reasoning,
or a restart); reopening Wiring Steps 2–6 waits on measuring one of those regimes or targeting a
`100k+`-token workload where removing `42–133 ms` `[measured]` of host overhead and request
bandwidth is worth the route/engine complexity.
