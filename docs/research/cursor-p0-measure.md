# P0 Measurement Plan — Baseline Cost of Full-Transcript Continuation

Before wiring KV-key continuation into the request path, measure where full-transcript
re-sending spends tokens, wall time, and host RAM today. **Nothing in this plan was executed on
the GPU box in Round 1.** Every numeric figure below is tagged `[derived]` (predicted from
codebase rules or computed from `KvLayout` formulas) or `[measured]` (observed directly from
source constants / repo checks; zero live GPU timings exist yet).

---

## 1. Predictions (Written Before Measuring — All Pre-Measurement Estimates Tagged `[derived]`)

### 1.1 Per-turn tokens recomputed today in a single-conversation agent session

Let $L_{\text{prompt}}$ be the prior prompt length, $L_{\text{think}}$ the prior turn's generated
thinking tokens, $L_{\text{ans}}$ the prior turn's visible answer + tool-call tokens, and
$L_{\text{new}}$ the new user or tool-result tokens.

- **Qwen3.8-Flash-Next (`qwen38` CUDA, default `preserve_thinking = true`, `CHECKPOINT_EVERY = 4096` `[measured]` constant):**
  - **Key prediction (live slot, checkpoint-gated cut):** On turn $t-1$, `genloop.rs` prefills
    `ids[..n-1]` (taking a checkpoint at `n - 1` inside `<|im_start|>assistant\n<think>\n`) and
    steps `ids[n-1]` + generated tokens. On turn $t$:
    - Because Qwen3.8 preserves `<think>` by default, the canonical re-render of turn $t-1$'s
      assistant message matches the generated tokens up to the first formatting difference
      (whitespace `|trim`, XML tool-call re-serialization, or `<|im_end|>` vs EOS).
    - **If divergence occurs at or after `n - 1`:** `keepable(common)` restores the checkpoint at
      `n - 1`, giving `[derived]` **`prompt_n` ≈ $1 + L_{\text{think}} + L_{\text{ans}} + L_{\text{new}}$**
      (`cache_n` ≈ $L_{\text{prompt}} - 1$). Even when generated tokens match the re-render
      `100%` `[derived]` byte-for-byte up to `<|im_end|>`, decode steps take no checkpoints, so
      `keepable(common)` still falls back to `n - 1` — recomputing the entire prior assistant reply
      (typically `~150–1,500` `[derived]` tokens/turn depending on thinking length) every turn!
    - **If divergence occurs *before* `n - 1`** (e.g., `preserve_thinking=false` strips `<think>\n`,
      which started `~4` `[derived]` tokens before `n - 1`): `keepable` misses `n - 1` and falls
      back to the prior `user_start` mark or previous multiple of `4096`, giving `[derived]`
      **`prompt_n` ≈ $L_{\text{prev\_user}} + L_{\text{ans}} + L_{\text{new}}$** (up to `4,096`
      `[derived]` extra tokens if a long tool output had no `user_start` mark).
- **DeepSeek-V4.1-Flash (`deepseek41` CUDA, `v41-official.jinja`, ring shadows `shadow_from..n`):**
  - `deepseek41` uses per-layer host ring shadows instead of sparse `CHECKPOINT_EVERY` marks, so
    `keep_point(common)` cuts to any position `<= common` outside a call hole (usually exact `common`).
  - **With `tools` present** (`v41-official.jinja:107` keeps `<think>...</think>`): if the reply
    diverges at DSML/whitespace or `<｜end▁of▁sentence｜>`, `[derived]`
    **`prompt_n` ≈ $L_{\text{tail\_diff}} + L_{\text{new}}$** (typically `~5–80` `[derived]`
    re-evaluated reply tokens plus $L_{\text{new}}$).
  - **Without `tools`** (`v41-official.jinja:107` drops `<think>` and emits bare `</think>`):
    diverges at `<think>` (last token of prior prompt), giving `[derived]`
    **`prompt_n` ≈ $L_{\text{ans}} + L_{\text{new}}$**.

### 1.2 Render + tokenize + JSON parse time of a `100k`-token request (`[derived]`)

For a `100,000`-token JSON chat request (`~400–500 KB` `[derived]` JSON body, `~60–150` `[derived]` messages):
- **JSON parse + `to_chat` + `render_chat` + `Guard`:** **`15–60 ms`** `[derived]`.
- **BPE tokenization (`bloomery-tokenizer` over `~400 KB` `[derived]` UTF-8):** **`40–180 ms`** `[derived]` (single-threaded on the HTTP thread).
- **Loopback HTTP body transfer + `common_prefix` (`100k` `u32` scan):** **`< 2 ms`** `[derived]` (`common_prefix` `< 0.2 ms` `[derived]`).
- **Combined fixed per-turn host overhead at `100k` tokens:** **`~60–240 ms/turn`** `[derived]` before GPU prefill begins. Under cursor continuation (tail `~500` `[derived]` tokens), predicted host overhead drops to **`< 3 ms/turn`** `[derived]` (`~20–80×` `[derived]` lower TTFT host floor).

### 1.3 Tokens recomputed on branch switch, compaction, resume, and alternating conversations (`[derived]`)

| Scenario (at `64k–100k` context) | Today (predicted `prompt_n` `[derived]`) | With Responses KV cursor (predicted `[derived]`) |
|---|---|---|
| **Branch switch** (rewind `10` turns, `~15k` `[derived]` tokens back, single slot / unpinned `PromptCache`) | On Qwen3.8 with `PromptCache`: `save_points` keeps `4096 * 2^i` (`4k, 8k, 16k, 32k, 64k` `[derived]`) + last point. Rewinding `80k -> 65k` lands on `65,536` (`~0–15k` `[derived]` tokens recomputed); worst case `80k -> 63k` lands on `32,768` (`~31k` `[derived]` tokens, up to `50%` `[derived]` of branch depth). On `deepseek41`: exact cut if held, else full `65k` `[derived]` if evicted. | If branch point was kept (`prompt_kv`), **`0` `[derived]` prefix tokens recomputed** (only `L_new`), independent of anchor alignment. |
| **After compaction** (system + tools `~4k–12k` `[derived]` tokens kept, summary replaces turns `1..k`) | Prefix matches through system + tools (`~4k–12k` `[derived]`), then Qwen3.8 rounds down to the `4096` `[measured]` grid, losing up to `4,095` `[derived]` prefix tokens. | Pinning the post-system/tools root (`S/root`) reuses the exact prefix (`0` `[derived]` lost to `4096` alignment) and prefills only summary + new turn. |
| **Session resume (next day / after `--cache-ttl` or restart)** | Without `/cache/save` + `/cache/load`: **`100%` `[derived]` of context recomputed** (`64k–100k` `[derived]` tokens). | Unchanged unless backed by `/cache/save` + `/cache/load` (`6` `[measured]` rows in `docs/support.tsv`); cursor makes the miss explicit (`unknown_or_restart` / `kv_ttl`). |
| **Two `50k` conversations alternating on 1 slot** | If `--cache-ram` fits both: on Qwen3.8, `save_points` drops non-anchor checkpoints, so a resumed turn diverging before `n - 1` can lose up to `~18k` `[derived]` tokens. If `--cache-ram` fits only 1 state (or `0`): **`100%` (`50k` `[derived]` tokens) recomputed on every switch**. | Each switch restores exact `prompt_kv` from host RAM -> recomputes only the `rewrite` tail (`L_ans + L_new`) instead of `18k–50k` `[derived]` tokens. |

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
| Combined `100k`-token host floor (JSON parse + `to_chat` + `render_chat` + `Guard` + BPE tokenize) | **YES — existing endpoint** | `POST /v1/responses/input_tokens` (`responses.rs:262-276`) or `POST /v1/chat/completions/input_tokens` (`api.rs:1946`) timed by client wall clock (zero GPU call). |
| Branch switch / compaction / resume / alternating recompute | **YES — existing endpoints** | Replay request sequences against unmodified `bloomery-serve`, clearing state between trials via `POST /cache/clear` (`{"all":true,"pinned":true}`, `cacheapi.rs:167-225`), reading `timings`, `usage`, `GET /cache`, and `GET /metrics`. |
| **Internal breakdown inside the `100k` host floor (JSON parse vs `render_chat` vs `Guard` vs `tok.encode`)** | **NO — needs a lightweight probe** | `timings` clocks engine work only (`cache_ms`, `prompt_ms`, `predicted_ms`), and `/input_tokens` gives the combined host total. A ~15-line opt-in micro-bench (`cargo test --release --ignored` in `crates/serve`, runnable offline with no GPU) times `serde_json::from_slice`, `render_chat`, and `tok.encode` separately. |

---

## 3. Exact Execution Procedure (When Ready to Run on the Box)

*(Exact zero-edit `curl` commands are listed in `docs/research/cursor-continuation-plan.md` §6.)*

1. **Offline host probe (Mac or box, no GPU lease):**
   - Time `POST /v1/responses/input_tokens` on a synthetic `100k`-token, `80`-turn agent transcript with `20` tools for both `qwen38` and `v41-official` templates (and optionally run the internal parse/render/tokenize split probe). Record p50/p95 `[measured]`.
2. **Live server measurements (under timing lease on the box, one model at a time: Qwen3.8-Flash-Next, then DeepSeek-V4.1-Flash, with `--cache-ram 32768`):**
   - **Test A (10-turn agent session with tool calls + thinking):** Replay a fixed 10-turn tool-calling agent transcript (default kwargs, plus `preserve_thinking=false` on Qwen3.8) via streaming `POST /v1/responses` or `POST /v1/chat/completions`. Record per-turn `(n_prompt, cache_n, prompt_n, cache_ms, prompt_ms, client_ttft_ms)` and stderr `CacheNote::Reuse` reasons.
   - **Test B (KV bytes/token curve):** Fork or send single-turn prompts of `4k`, `16k`, `32k`, and `64k` tokens, read `tokens` and `bytes` from `POST /cache/fork` and `GET /cache`, fit `bytes = a * tokens + b`, and compare against §1.4 `[derived]` values.
   - **Test C (Branch switch):** From turn 10 (`~64k` tokens), branch from turn 4 (`~28k`) and turn 7 (`~46k`). Record `cache_n`, `prompt_n`, `cache_ms`, `prompt_ms`.
   - **Test D (Compaction):** Send a compacted conversation preserving the exact `8k` system+tools prompt + `2k` summary. Record `cache_n` vs `8k` (checking `4096`-alignment loss on Qwen3.8).
   - **Test E (Two alternating `40k` conversations on 1 slot):** Alternate 6 turns between Conversation A and Conversation B under `--cache-ram 16384` (fits both) and `--cache-ram 4096` (fits 1). Record `cache_n`, `prompt_n`, `cache_ms`, `prompt_ms`.
3. **Decision gate after P0:**
   - Replace every `[derived]` prediction in §1 with `[measured]` readings.
   - If Qwen3.8's per-turn recompute is dominated by `n - 1` checkpoint fallback (entire prior reply) and branch/alternation recompute is high -> proceed directly through Wiring Steps 1–6 (`rewrite` + exact `prompt_kv` boundary save) and Round 3 (`snapshot_exact`).
   - Only invest in `append` policy + quality A/B if P0 `[measured]` data shows `L_ans` recomputation under `rewrite` remains a significant share of per-turn TTFT.
