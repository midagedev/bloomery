# KV-Key Conversation Continuation over the Responses API — Function-Level Plan

> **Status (2026-12-14): held.** Step 1 (`previous_response_not_found`) is on main. The pure parts below
> (`cursor.rs`, `cursor_tests.rs`) are kept on the branch `cursor-kv-held`, not on main: the measurement in
> [`cursor-p0-measure.md`](cursor-p0-measure.md) found that prefix matching already reuses all but the new turn on
> the measured family and setup, so wiring steps 2–6 wait for a regime where they pay.

This plan covers continuing a conversation by KV-state key over `bloomery-serve`'s standard OpenAI
Responses API (`POST /v1/responses` with `previous_response_id`) without storing conversation
transcripts on the server.

> **Ruling on skeleton contents:** A prefix skeleton may hold **only** roles, flags, counts, tool
> names, and call ids — **never** message text, reasoning text, or argument values.
>
> **Numeric labeling rule:** Every numeric figure below is tagged `[measured]` (observed from
> source constants or executed tests) or `[derived]` (calculated from layout formulas or template
> rules, not measured on a live GPU box).

---

## 1. Source Verification and Corrections to the Design Draft

Every claim in the initial design draft was verified against the current repository:

| Claim in draft / briefing | Verified source fact | Correction |
|---|---|---|
| Wire protocol: custom `"cache"` object on `POST /v1/chat/completions`, `/props` `"cache_continue"`, `POST /cache/unpin`, `POST /cache/forget`, HTTP 409 `cache_gone` / 422 `cache_over_budget`. | `crates/serve/src/fork.rs` already owns `"cache"` on `/v1/chat/completions` and `/v1/messages` with a different schema (`"name"` or `{"name", "require", "keep"}`), `POST /cache/fork`, and `POST /cache/clear`. `/v1/responses` already serves `previous_response_id`, `GET`/`DELETE /v1/responses/{id}`, and `usage.input_tokens_details.cached_tokens` (`crates/serve/src/responses.rs`). | **Owner decision supersedes the draft:** use the standard OpenAI Responses API (`POST /v1/responses` with `previous_response_id` = cursor, `input` = new items only, response `id` = next cursor, HTTP 400 `previous_response_not_found`, `DELETE /v1/responses/{id}` to forget). Do not collide with `fork.rs`'s `"cache"` field. |
| Today, missing `previous_response_id` returns `previous_response_not_found`. | `crates/serve/src/responses.rs:392-395` returns HTTP 400 via `api::invalid` -> `error_body(400, "invalid_request_error", ...)` (`crates/serve/src/api.rs:1779`), where `error.code` is integer `400` and `error.type` is `"invalid_request_error"`. | Wiring Step 1 emits OpenAI's string `error.code = "previous_response_not_found"` (HTTP 400, `error.type = "invalid_request_error"`, `error.param = "previous_response_id"`). |
| `Slot::keep_named` and `Slot::keep_named_pending` have no caller (`dead_code`, waiting for F1). | `crates/serve/src/forkjob.rs:804` already calls `Slot::keep_named`. Only `Slot::keep_named_pending` (`crates/serve/src/genloop.rs:1287-1294`) still carries `expect(dead_code)`. | Remove the claim that `keep_named` is dead code; fork support already landed. |
| A slot's state is saved only when the next request cuts the slot, not at the end of a turn. | For engines with `snapshots_async() == true` (`qwen38`, `glm5next`, `minimaxm3`, `musespark`, `mistrallarge4` on CUDA), `worker::seal_ended` (`crates/serve/src/worker.rs:1326`) calls `Slot::seal` (`crates/serve/src/genloop.rs:1985`) at the end of every request unless `cachetail::skips` (`crates/serve/src/cachetail.rs:319`) skips it. Only sync-snapshot engines (`deepseek41`, `mimo2`, Metal) wait until `Slot::reuse` / `Slot::offer`. | Turn-end saving already runs off-path for async-snapshot engines, subject to `cachetail`; the missing save point is the **bare end-of-prompt** boundary (`add_generation_prompt = false`), not only the answer end. |
| Checkpoints sit at `512 * 2^i` from the end (`4096` apart on Qwen3.8). | On a live sequence (`crates/runtime/src/seqstate.rs:155`), `marks(from, to, every)` takes checkpoints at `from`, linear multiples of `every` inside `(from, to)`, and `to` (`n - 1`). On snapshot save (`seqstate::save_points`, line 193), saved state keeps the first point, **power-of-two anchors from zero** (`every * 2^i`), and the last point below `pos`. `CHECKPOINT_EVERY` (`[measured]` code constants): `4096` (`qwen38` CUDA/Metal, `inkling2` Metal), `2048` (`qwen35moe` Metal), `512` (`glm5next` CUDA), `0` (`kimi-k3`/`raon1`/`inkling2` CUDA); `deepseek41` uses per-layer host ring shadows (`crates/gpu-deepseek41/src/body/seq.rs`). | Fix the spacing description. Also note that `to = n - 1` lies **inside** `add_generation_prompt` (e.g., `<\|im_start\|>assistant\n<think>\n`), which is past the `rewrite` boundary when `<think>` is dropped or altered. |
| Qwen3-family templates drop `<think>` before the last user query; divergence is always from the last assistant turn. | **Two corrections:** (1) `qwen38-chat-template.jinja:119` defaults `preserve_thinking` to `true`, so Qwen3.8 preserves `<think>` by default. (2) Templates that *do* drop `<think>` before the last user query retroactively modify earlier assistant turns inside a closing multi-step tool loop (`[U0, A0(think,call), T0] + [A1, U1]`). Also `nemotron-bolt`/`nemotron-super` with `medium_effort=true` retroactively strip `{reasoning effort: efficient}` from `U0`, and `nemotron-bolt`/`nemotron-super` omit `\| trim` on truncated tool-call assistant content. | Document every template condition explicitly and enforce prefix-stability checks in `render_tail`. |
| Metal has no prompt cache; cache files are supported on only 3 families (`docs/support.tsv`). | `docs/support.tsv` (`[measured]` `support` check: 24 rows) shows **all 3 Metal rows** (`qwen35moe`, `qwen38`, `inkling2`) have `prompt_cache`, `slot_file`, and `cache_file` **attached** (`crates/metal/src/bin/bloomery_serve_metal.rs`). Totals: 10/24 rows attach `prompt_cache` (7 CUDA + 3 Metal), 13 missing (12 CUDA + `host` CPU), 1 `na` (`gemma-embedding2`); 6/24 attach `cache_file` (3 CUDA + 3 Metal). | Update per-backend counts; Metal already shares `bloomery-serve`'s `PromptCache`. |
| `python3 tools/recipes.py reach FILE` maps files to gates. | `tools/recipes.py` was removed and replaced by `tools/verify.py` (`just affected` runs `python3 tools/verify.py changed`). | Gate selection uses `just affected` (`tools/verify.py`) plus targeted `just gate-<name>` / `just smoke`. |

---

## 2. What Already Exists (`fork.rs`, `forkjob.rs`, `PromptCache`) and Ruling on `require=false`

### 2.1 Existing Named-Cache / Fork Mechanism

- **`POST /cache/fork`** (`crates/serve/src/api.rs:1938`, `fork.rs:60-68,271-385,417-588`):
  - Body fields: `{name, from (null | "<parent>" | {"slot": i}), append ({"messages": [...]} | {"prompt": "..."}), label (<= 256 B [measured]), overwrite (bool), tools, chat_template_kwargs}`.
  - Runs `n_predict = 0` on one reserved idle slot (`Reserve::One(i)`, `fork.rs:696`), snapshots synchronously (`forkjob.rs:756`), and calls `Slot::keep_named` (`forkjob.rs:804` -> `genloop.rs:1272` -> `PromptCache::insert_named` `promptcache.rs:766`).
  - With `append.messages` (`fork.rs:496-539`), it concatenates `parent.meta.messages` + new messages, renders the **whole** conversation with `add_generation_prompt: false` (`fork.rs:527`), probes `stable_under_a_follower` (`fork.rs:530,598-631`, rejecting unstable ends with `409 cache_prefix_unstable`), and checks `held.starts_with(&parent.meta.held)` (`fork.rs:544`).
  - With `from: {"slot": i}` (`forkjob.rs:528-540,623-671`), it cuts the slot to `engine.keepable(self.prompts[cur])` (where `self.prompts[cur]` includes `add_generation_prompt`, NOT bare prompt end), refeeds any unkept tail + optional raw prompt, and keeps `messages: None` (`fork.rs:462,473`).
- **`"cache"` request field on `POST /v1/chat/completions` (`api.rs:6283`) and `POST /v1/messages` (`anthropic.rs:86`):**
  - Explicitly refused (`400 cache_unsupported_route`) on `/v1/responses`, `/responses`, `/v1/completions`, `/completions`, and `/completion` (`fork.rs:784-819`).
  - Schema (`fork.rs:858-896`): `"cache": "name"` (`require = false, keep = false`) or `{"name": str, "require": bool, "keep": bool}`.
  - `require: false` (**item-only**, `fork.rs:907-933`): client sends only new `messages`, **but** the server reads stored `NamedMeta.messages`, prepends the whole saved conversation onto `chat["messages"]`, and re-renders + re-tokenizes the entire transcript via `chat_input`. Fails with `409 cache_no_messages` if the cache kept no messages.
  - `require: true` (**whole-transcript**, `fork.rs:907,954-972`): client sends the full transcript; `fork::check_prefix` requires `input.held.starts_with(&meta.held)` (else `409 cache_miss` with `first_diff_pos` and `entry_tokens`).
  - `keep: bool` (`worker.rs:1540-1541`, `forkjob.rs:296`, `cachetail.rs:320`): `false` sets `from_named = true` so `Slot::seal` skips end-of-turn snapshotting; `true` allows normal unpinned `Slot::seal` (does not create a new named entry).
- **What `Slot::keep_named` stores and when** (`genloop.rs:1272-1282`, `forkjob.rs:790-805`, `promptcache.rs:90-123,766-775,902-1025`):
  - Called only on `POST /cache/fork` and cache-file load (`genloop.rs:2984`), never on normal chat/Responses turns.
  - Stores a **pinned** (`pinned: true`, immune to LRU and TTL) `PromptCache::Entry`: `id: u64`, `held: Held`, `state: Arc<dyn Saved>`, `name`, `parent: Option<Parent { name, id }>`, and `NamedMeta { held, messages: Option<Arc<[Value]>>, messages_bytes, label, appended, render }`.
- **Reuse path (`O(E * N)` scan, not key lookup):**
  - Both `Slot::fork` (`forkjob.rs:578`) and named chat requests (`worker.rs:1537`) run `Gen::open` -> `Slot::reuse` (`genloop.rs:1556-1560`) -> **`PromptCache::best(req, floor)`** (`promptcache.rs:574-601`), linearly scanning all cache entries with `common_prefix` over the full token vector. Afterward, `Slot::check_named` (`forkjob.rs:311-366`, called at `worker.rs:1545` and `forkjob.rs:589`) verifies `kept.cache_n >= ask.tokens` and aborts before any prompt call on miss (never silent full prefill).
- **Limits and errors (`[measured]` code constants):**
  - Limits: `--cache-ram` pinned budget (`pinned + bytes <= budget`, `promptcache.rs:924-937` -> `413 cache_over_budget`), `MESSAGES_MAX_BYTES = 4 MiB` per entry (`forkjob.rs:51`, `fork.rs:513`), `MESSAGES_TOTAL_BYTES = 256 MiB` total (`forkjob.rs:55,415` -> `413 cache_messages_too_large`), `tokens < ctx_max` (`400 cache_too_long`), `LABEL_MAX = 256 B` (`400`), `FORK_WAIT = 30 s` (`503 cache_busy`).
  - Full error list: `400` (`cache_unsupported_route`, `cache_system_unsupported`, `cache_name_invalid`, `cache_too_long`), `404` (`cache_not_found`), `409` (`cache_exists`, `cache_no_messages`, `cache_prefix_unstable`, `cache_prefix_mismatch`, `cache_miss`, `cache_slot_empty`, `cache_slot_unavailable`), `410` (`cache_lost`), `413` (`cache_over_budget`, `cache_messages_too_large`), `499` (`cache_fork_cancelled`), `501` (`cache_unsupported`), `503` (`cache_busy`, `cache_unavailable`).
- **Gaps vs. the cursor goal:** (a) `require=true` sends the full transcript, while `require=false` avoids it only by storing full `messages` in `NamedMeta.messages` and re-rendering/re-tokenizing the entire transcript; (b) normal turns never save a bare prompt-end state (`prompts[cur]` sits past `add_generation_prompt`, and `Slot::seal` saves answer end); (c) lost entries return `404`/`410` with no tombstones, no loss reasons, and no nearest-live-ancestor walk.

### 2.2 Owner's Ruling Against `require=false` as the Cursor — and Fate of `require=false`

- **Owner's ruling:** Do **not** build conversation continuation on `fork`'s `require=false` mechanism, because `require=false` stores the conversation on the server (`NamedMeta.messages`) and re-renders + re-tokenizes the entire prompt on every call. The `/v1/responses` cursor path stores **no message text** (`NamedMeta.messages = None`), looks up KV state directly by `KvKey` (`PromptCache::take_by_id`), and renders + tokenizes **only the tail**.
- **Recommendation for `require=false` afterwards: keep as-is (do not retire in this round).**
  - **Callers depending on it today:**
    - Public bulk-prefix classification workflow documented in `docs/serving.md:621-840` (`POST /cache/fork` + `"cache": "base+ex"` on `/v1/chat/completions` and `/v1/messages`).
    - `tools/ref/fork-bulk.py` (bulk classification harness forking `base` -> `base+ex` and sending items with `"cache": "base+ex"`).
    - Saved cache-file manifests (`crates/serve/src/cachefile.rs` + `crates/serve/tests/slots/forkfiles.rs`) that serialize fork `messages` for reload across server restarts.
    - Integration and unit test suites: `crates/serve/tests/slots/{fork.rs,forkfiles.rs,forkfixes.rs}`, `crates/serve/src/{fork_tests.rs,forkjob_tests.rs}`, `crates/serve/src/anthropic.rs:86`, `crates/serve/src/api.rs:6283`.
  - It serves a distinct workload (a handful of static operator-authored shared prefixes, bounded to `4 MiB` each, fanned out across independent items). Once `/v1/responses` tail-only rendering is proven in production, a later optional cleanup can migrate `fork`'s `require=false` internally from `NamedMeta.messages` to `PrefixSkeleton` + `render_tail` without breaking its wire contract or callers.

---

## 3. Skeleton Tail Rendering — Proof, Flags, Exact 24-Fixture Counts, and Tokenizer Boundary

**Claim tested:** Given a bare prefix `P` (messages before the last assistant message `A`) and a
real tail `[A] ++ N`, a content-free `PrefixSkeleton` (roles, flags, counts, tool names, and call
ids only — zero message text, reasoning text, or argument values) satisfies:

```text
render_tail(skeleton(P), [A] ++ N) == render(P ++ [A] ++ N, gen=true).strip_prefix(render(P, gen=false))
```

Pure implementation: `crates/serve/src/cursor.rs` (`PrefixSkeleton`, `SkeletonTurn`, `ReasoningKind`, `render_tail`, `CursorRecord`, `MismatchGuard`).
Property & edge-case tests over all 24 `.jinja` fixtures: `crates/serve/src/cursor_tests.rs`
(`10 passed; 0 failed` `[measured]` — systematic grid, 48 randomized conversations/fixture, images + `add_vision_id`, parallel/out-of-order tools, plus all 17 empty/null/whitespace/no-args/reused-id edge cases across `tools=true` and `tools=false`).

### 3.1 Required Skeleton Flags (All Content-Free; `[derived]` ~40–80 B/turn without `call_stubs`)

1. `role: SkeletonRole` — required by all 24 templates (`system`, `developer`, `user`, `assistant`, `tool`, `other`). Non-empty dummy content `"x"` satisfies `mistral-large4` (which rejects empty content).
2. `reasoning: ReasoningKind` (`None | WhitespaceOnly | NonEmpty`) — **discovered by Fix 1 edge-case sweep:** distinguishes empty reasoning (`None`), whitespace-only reasoning (`WhitespaceOnly` -> emits `" "` which is truthy in Jinja `if reasoning` on `qwen3`/`qwen3-instruct-2507`/`hy4`/`solar`/`lfm3`, yet empty after `| trim` on `nemotron*`), and non-empty reasoning (`NonEmpty` -> emits `"r"`). Guarantees zero false holds AND zero false negatives across all 24 templates.
3. `has_edge_whitespace: bool` — **discovered by Fix 1 edge-case sweep:** `true` when `content != content.trim()` (including whitespace-only strings), emitting `" x "` instead of `"x"`. Required by **`nemotron-bolt` (`:162,170`) and `nemotron-super` (`:168,176`)**, which trim tool-call assistant content while `include_content` is true but omit `| trim` when history thinking is truncated (without this flag, whitespace-only or edge-whitespace assistant content with tool calls silently mutates `P` on tool-loop close).
4. `images: u32`, `videos: u32` — required by `qwen38`, `qwen36`, `hy4` when `add_vision_id=true` (`Picture N:` / `Video N:`) and by `media::flatten_with`'s `first_image` offset. Verified by negative test on `qwen38`.
5. `tool_response_user: bool` (on `user`) — required by `qwen3`, `qwen3-instruct-2507`, `qwen36`, `qwen38(preserve_thinking=false)`, and `raon` for the `<tool_response>...</tool_response>` user-message exemption in `last_query_index`. Verified by negative test on `qwen38(preserve_thinking=false)`.
6. `call_stubs: Vec<CallStub>` (`(Option<id>, name)` only, no arguments; malformed/missing `name` returns `Err(CursorError::InvalidMessage)`, never a dummy `"_"` fallback) — required by `minimaxm31` (preceding assistant call check) and by `inkling2-mini`, `inkling2-small`, `musespark` (delayed `tool` name lookup).
7. `tool_call_id: Option<String>` and `tool_name: Option<String>` (on `tool` turns; never fabricated `"_"`) — **discovered by Fix 1 edge-case sweep:** required by **`inkling2-mini` (`:55-63`), `inkling2-small` (`:513-522`), `musespark` (`:231-239`), `lfm3` (`:177-179`), and `solar` (`:124`)**. `inkling2-mini`/`inkling2-small`/`musespark` scan the entire `messages` array (including future tail turns) to resolve unnamed `tool` turns by `tool_call_id`; preserving real `tool_call_id` and `tool_name` catches reused-`tool_call_id` prefix mutation deterministically as `PrefixUnstable`, and preserves `lfm3`'s consecutive same-id tool merge.

### 3.2 Exact Counts Summary Across All 24 `.jinja` Fixtures (`[measured]` from `cursor_tests.rs`)

| Category | Count `[measured]` | Exact Fixtures | Notes |
|---|---:|---|---|
| **Holds on default (all standard turns, incl. tool-loop close)** | **15 / 24** | `qwen38`, `v41-official` (`+ v41::prepare_messages`), `glm5`, `mimo`, `ernie55`, `qwen3coder`, `minimaxm31`, `inkling2-mini`, `inkling2-small`, `raon`, `ergo`, `mistral-large4`, `musespark`, `v41`, `v41-dsml-spaced` | Structural preconditions (caught cleanly as `PrefixUnstable` if violated): `ergo` (no mid-conv `system`), `mistral-large4` & `musespark` (`P[-1] != assistant`), `inkling2*`/`musespark` (no tail reusing an earlier unnamed `tool`'s `tool_call_id`), `v41`/`v41-dsml-spaced` (`thinking=false` default; if `thinking=true` w/o tools and tail adds first `tool`, caught as `PrefixUnstable`). |
| **Conditional on default (depends on `tools` presence)** | **1 / 24** | `hy4` | **Holds** when `tools` is present (`preserved_thinking` defaults `true`, the agent case) or `preserved_thinking=true`; **fails** on default without `tools` (`preserved_thinking` defaults `false`) at multi-step tool-loop close. |
| **Fails on default at multi-step tool-loop close — holds in preserved mode** | **6 / 24** | `qwen36` (`preserve_thinking=true`), `lfm3` (`preserve_thinking=true`), `solar` (`think_render_option="preserved"`, no mid-conv `system`), `nemotron` (`truncate_history_thinking=false`), `nemotron-bolt` (`truncate_history_thinking=false, medium_effort=false`), `nemotron-super` (`truncate_history_thinking=false, medium_effort=false`) | All 6 hold on single-step turns and every step inside a tool loop under defaults; `nemotron-bolt`/`nemotron-super` additionally fail on every new `user` turn if `medium_effort=true`. |
| **Fails on default at multi-step tool-loop close — no preserved-mode knob** | **2 / 24** | `qwen3`, `qwen3-instruct-2507` | Both hold on single-step turns, every step inside a tool loop, and non-reasoning turns; fail only when a new real `user` closes a tool loop containing reasoning. |
| **Total** | **24 / 24** | *(15 hold default + 1 conditional default + 8 fail default at tool-loop close = 24; 0 silent divergences)* | **Every** failing transition is caught deterministically as `Err(CursorError::PrefixUnstable)` -> HTTP 400 `previous_response_not_found` (`template_prefix_invalidated`). |

*(Per-fixture counter-examples and flag table remain identical to the verified 24-fixture suite in `crates/serve/src/cursor_tests.rs`, with the 3 new Fix-1 flags noted in §3.1.)*

### 3.3 Divergence Analysis for the 9 Default-Think-Dropping Families (`[derived]`)

For the 9 fixtures that drop `<think>` before the last user query on default (`hy4` without tools + the 8 default-failing fixtures), consider `[System?, U_1, ..., A_{m-1,final}, U_m, A_{m,0}, T_{m,0}, ..., A_{m,K-1}, T_{m,K-1}, A_{m,K}]` followed by a new user message `U_{m+1}`:

- **Failure scope (`[derived]` from all 9 `.jinja` sources):**
  - Single-step turns (`K = 0`): **hold** on 7/9 (`P` ends at `U_m`; turns `1..m-1` already had `<think>` stripped).
  - Every step **inside** a tool loop (`T_{m,0}..T_{m,K-1}`): **holds on all 9/9** (`role: "tool"` / `<tool_response>` does not advance `last_query_index` / `last_user_idx`, which stays at `U_m`).
  - Failure occurs **only** when a new real `user` `U_{m+1}` closes a multi-step tool loop (`K >= 1`), plus 2 non-tool-loop exceptions: `nemotron-bolt:212`/`nemotron-super:218` with `medium_effort=true` (fails every new `user`, diverging at `U_m`), and `solar:100-105` with mid-conversation `system` (hoisted to byte 0, `100%` `[derived]` re-read).
- **Divergence turn and prompt fraction re-read (`[derived]`):**
  - Everything before the closing loop (`System + Tools + Turns 1..m-1 + U_m`) stays token-identical.
  - Divergence starts at **`A_{m,0}`** on `qwen36:100-104` (even with empty reasoning) and at **`A_{m,j*}`** (the first assistant turn after `U_m` with non-empty reasoning, or with untrimmed content on `nemotron-bolt`/`super`) on the other 8.
  - Re-read fraction on the one-time full resend (`[derived]`): `(L_loop_no_think(A_{m,j*}..A_{m,K}) + L_{U_{m+1}} + delta_ckpt) / L_total`, where `delta_ckpt = 0` on dense/ring-shadow engines **and also `0` when `resp_{m,0}` saved `prompt_kv` at `U_m`'s bare end (`pos(A_{m,0})`)**, or `<= L_{U_m}` on a live GDN slot (`U_m` is a `user_start` mark). Example `[derived]`: a `5k`-token closing loop at the end of an `80k`-token multi-turn session re-reads `~5k / 80k ≈ 6%` (`~94%` `[derived]` reused); a `54k`-token single-query tool loop in a `60k`-token prompt re-reads `~80–90%` `[derived]` (which also happens today without cursors).

### 3.4 Tokenizer Boundary Verification (Qwen3.8 and DeepSeek V4.1)

- **Repo fixture status (`[measured]`):** Full production GGUF vocabularies for Qwen3.8 (`151k`-token BPE) and DeepSeek V4.1 (`128k`-token BPE) are **not** committed to the repo (only stripped header/pipeline metadata lives under `crates/hf/tests/fixtures/`: `deepseek-v4.1-flash-1017-tokenizer-files.json.gz` has `6` vocab entries, `qwen3.8-27b-tokenizer-pipelines.json` has pipeline config only).
- **Verified natively in Round 1 (`cursor_tests.rs::tokenizer_boundary_qwen38_and_v41_including_bos_rule`, `[measured]` PASS):**
  - Uses `tokenizer::Tokenizer::from_keys` with Qwen3.8's exact production pre-tokenizer (`"qwen35"`, `add_bos_token = false`) and DeepSeek V4.1's exact production pre-tokenizer (`"deepseek-v3"`, both `add_bos_token = false` production `Vocab::encode` and `add_bos_token = true` explicit BOS rule), full 256-byte GPT-2 alphabet, multi-byte merges across newlines/words, and each family's real `CONTROL` special tokens.
  - Proves `encode(full) == encode(prefix) ++ encode_no_bos(tail)` at the `rewrite` boundary for both families, proves `tail` never carries BOS (and that duplicating BOS fails equality), and includes a negative control (`"foo" + "bar"` with a `"foobar"` merge) proving cross-boundary BPE merges are caught.
- **Box gates holding full-vocab boundary invariance:**
  - `just gate-tokenizer` (`crates/tokenizer/tests/tokenizer.rs` against real `QWEN38` and `V41` GGUF vocabularies — add a real-vocab `rewrite`-boundary case in Wiring Step 4).
  - `just gate-gpu-qwen38-serve` (`justfile:3872`) and `just gate-gpu-ds41-chat` (`justfile:3715`) / `just gate-gpu-serve-start-ds41` (`justfile:4692`).

---

## 4. Runtime Mismatch Guard and Standard Error Shapes

### 4.1 Runtime Mismatch Guard (Pure Code in `cursor.rs` + Wiring Step 4)

Because `render_tail` can only inspect the skeleton's own dummy render, an unknown template branch on real contents could theoretically pass `render_tail` yet differ from a full render. To guarantee a mismatch can **never** be silent:

- `CursorRecord` stores **`prefix_text_hash: Digest`** (`Digest::of_prefix_text(&real_bare_prefix_text)`) alongside `render_fingerprint: Digest` and `prompt_ids_hash: Digest`. `prefix_text_hash` is **never** compared against the skeleton's dummy prefix render — it is compared only against a real bare prefix render on full-transcript rebuilds/audits.
- `MismatchGuard` (`crates/serve/src/cursor.rs`) is held per server process (one served family per `bloomery-serve` instance):
  - On a sampled fraction (`sample_every`, `1` on rebuilds) of requests where the client sent the full transcript (both full-resend rebuilds and opt-in full-transcript clients), the server runs `render_tail` + tail tokenization alongside the full render and calls `guard.audit_tokens(&full_tokens, prefix_tokens, &cursor_tail_tokens)`.
  - On `AuditOutcome::Matched`: continue normally.
  - On `AuditOutcome::Mismatch { family, first_diff_pos, log_line, .. }`:
    1. **Answer from `full_tokens`** (never from `cursor_tail_tokens`).
    2. **`MismatchGuard` atomically flips `unstable = true` for the process lifetime** (`render_tail_guarded` / `check_enabled` returns `Err(CursorError::FamilyMarkedUnstable { family })` for all subsequent requests, converting them to `400 previous_response_not_found` so clients send full input).
    3. **Emit `log_line` by name** (`cursor_guard: family=<name> marked unstable for process lifetime (prefix_tokens=..., full_len=..., cursor_tail_len=..., first_diff_pos=...); answering from full render`).

### 4.2 Exact HTTP 400 Error Bodies (Standard Responses API Shape)

*(Note: `crates/serve/src/api.rs:1779` emits integer `"code": 400` for llama-server-style routes, whereas OpenAI Responses API clients inspect string `error.code == "previous_response_not_found"`. Wiring Step 1 emits the exact OpenAI Responses API error envelope from `responses.rs` without altering non-Responses routes; standard clients ignore the optional `reason` and `nearest_response_id` keys.)*

1. **Lost cursor (e.g., evicted by `PromptCache` byte budget, deleted, unknown/restart, TTL):**

```json
HTTP/1.1 400 Bad Request
Content-Type: application/json

{
  "error": {
    "message": "Previous response 'resp_0123456789abcdef0123456789abcdef' was not found (kv_budget); resend the full input to continue.",
    "type": "invalid_request_error",
    "param": "previous_response_id",
    "code": "previous_response_not_found",
    "reason": "kv_budget",
    "nearest_response_id": "resp_fedcba9876543210fedcba9876543210"
  }
}
```

(`nearest_response_id` is `null` or omitted when no live ancestor exists; `reason` is one of `unknown_or_restart`, `deleted`, `store_evicted`, `kv_budget`, `kv_ttl`, `kv_cleared`, `slot_taken`, `failed`, `cancelled`, `render_changed`, `digest_mismatch`, `family_marked_unstable`, `template_prefix_invalidated`.)

2. **Template prefix invalidated (e.g., closing a multi-step tool loop on a default-think-dropping family):**

```json
HTTP/1.1 400 Bad Request
Content-Type: application/json

{
  "error": {
    "message": "Previous response 'resp_0123456789abcdef0123456789abcdef' cannot be continued by key because the chat template mutates the prior prefix on this turn (template_prefix_invalidated); resend the full input once.",
    "type": "invalid_request_error",
    "param": "previous_response_id",
    "code": "previous_response_not_found",
    "reason": "template_prefix_invalidated",
    "nearest_response_id": "resp_fedcba9876543210fedcba9876543210"
  }
}
```

### 4.3 Lifecycle State Machine and Store Design (Deferred to Wiring Steps 5–6)

Removed from Round 1 code so it lands only when wired and exercised through `/v1/responses`:

- **Single owner (`response_store::Store`):** embeds `CursorState` per entry (no parallel store) and retires `Entry::conversation: Vec<Value>` in Wiring Step 6, keeping only single-turn `Entry::response: Value` (for `GET /v1/responses/{id}`, `background: true`, and standard client `rewrite`) plus content-free `CursorRecord` (`[derived]` ~1–4 KiB/record at 100 turns -> `1024` records occupy `[derived]` ~1–4 MiB vs the `256 MiB` `[measured]` conversation cap).
- **One state enum + one transition function:** `CursorState { Queued { parent, reserved_bytes }, InProgress { parent, reserved_bytes }, Ready(Box<CursorRecord>), Unusable { parent, reason } }` driven by `transition(CursorState, CursorEvent) -> Result<CursorState, CursorError>` (`Start`, `Complete`, `Fail`, `Cancel`, `Lose(LossReason)`).
- **Bounds & eviction:** `DEFAULT_MAX_RECORDS = 1024`, `DEFAULT_MAX_BYTES = 32 MiB`, `DEFAULT_MAX_TOMBSTONES = 4096`; running background entries (`Queued`/`InProgress`) are never evicted; `DELETE /v1/responses/{id}` records a `Deleted` tombstone and releases `prompt_kv`/`answer_kv` in `PromptCache` if no sibling cursor references them (`any_references_kv`); `store: false` reads an existing parent if given, executes normally, and creates no response-store/cursor entry or pinned KV state.
- **Boundary-only `snapshot_exact` (later Round 3 engine optimization):** today `Saved` copies `save_points` inner checkpoints (`[derived]`: 5–8 × `149.29 MB` ≈ `0.75–1.19 GB` on Qwen3.8; `40,960 B/tok` host ring shadow ≈ `4.10 GB` at 100k on V4.1). Because cursor checkpoints are resumed only at their exact end position, an opt-in `Engine::snapshot_exact(&self)` (0 inner checkpoints, no ring shadow) cuts Qwen3.8 100k overhead by `~1.05 GB` `[derived]` and V4.1 100k snapshot size from `~4.42 GB` `[derived]` to `~0.33 GB` `[derived]` (`~13.6×` `[derived]`).

---

## 5. Incremental Wiring Plan (6 Independently Green Steps)

Every step below lands green on its own in order. Because `mod responses;` (`crates/serve/src/api.rs:153`) is a child module of `api.rs`, `responses.rs` already accesses all private items of `api.rs` with **zero visibility edits**.

| Step | Goal | Files touched | Exact `crates/serve/src/api.rs` lines needed | Owning gates (`just affected` + targeted) | Needs GPU box? |
|---|---|---|---|---|---|
| **1** | Emit standard HTTP 400 `previous_response_not_found` (§4.2) for unknown/deleted/evicted `previous_response_id` (keeps existing conversation path working while fixing the wire error code). | `crates/serve/src/responses.rs` (`request`, `send_previous_response_not_found`, unit tests) | **None (0 lines)** | `just affected` -> `bloomery-serve` (pure): `just mac-static`, `cargo test -p bloomery-serve` | **No** (Mac/CI only) |
| **2** | Bare-prompt-end save (`bare_prompt_len`, split prefill before `add_generation_prompt`, bypass `cachetail` for boundary save) + unpinned `PromptCache::insert`/`insert_pending` returning `Option<u64>` (`KvKey`) + `Outcome` carrying `prompt_kv`/`answer_kv`/`prompt_ids_hash` (still unreferenced by `previous_response_id`). | `crates/serve/src/promptcache.rs`, `crates/serve/src/genloop.rs` (`Gen::prompt_whole`, `Gen::prompt_call`, `Slot::snapshot_boundary`, `Outcome`), `crates/serve/src/worker.rs` (`Submit`, `Worker::start`, `Worker::seal_ended`), `crates/serve/src/api.rs` | **~14 lines in 3 spans:** `api.rs:4853-4868` (`Submit.boundary`), `api.rs:4978-4979,5003-5004` (`Client.boundary` & `detached()`), `api.rs:10846-10865` (test `Submit` literal). *(Optional shared render hook if bare len comes from `render_chat`: `api.rs:3606-3610`, `3824-3902`, `6201-6262`.)* | `just affected` -> `bloomery-serve`: `just mac-static`, `just gate-serve` (mock engine); `just smoke` + `just gate-gpu-qwen38-serve` + `just lab-metal` to verify real checkpoint/snapshot split (`~1–5` `[derived]` gen-prompt tokens after split; `0` `[derived]` quality/token drift). | **Yes** (targeted smoke + `gate-gpu-qwen38-serve` + `lab-metal`) |
| **3** | Direct KV-key lookup & exact cut: `PromptCache::take_by_id(u64) -> Option<Taken>`, `Slot::reuse_cursor(ask)` (direct key lookup + token-count/hash check, or zero-copy live-slot `cut` if slot already holds exact prefix, else `GenError::CursorLost` — no `O(E*N)` `common_prefix` scan). | `crates/serve/src/promptcache.rs`, `crates/serve/src/genloop.rs` (`Slot::reuse_cursor`, `GenError::CursorLost`), `crates/serve/src/worker.rs` (`Submit.cursor`, `Worker::start`), `crates/serve/src/api.rs` | **~8 lines in 2 spans:** `api.rs:4828-4842` (`run_choices` `ctx_max` check: `prefix_tokens + ids.len() >= state.info.ctx_max`), `api.rs:4853-4868` (`Submit.cursor`). *(Note: `api.rs:4938` already passes non-`Named` `GenError` as `Ok(Err(e))` to `run_gen` -> 0 lines at `4934-4941`.)* | `just affected` -> `bloomery-serve`: `just mac-static`, `just gate-serve` (mock-engine tests for hit, live-slot cut, concurrent eviction -> `CursorLost`, never silent full prefill). | **No** (mock engine covers unit/HTTP invariants; box verified in Step 4) |
| **4** | Wire tail-only render + tail-only tokenize behind `previous_response_id` (`cursor::render_tail_guarded`, `MismatchGuard` sampled audit on rebuilds/full-transcript requests, `POST /v1/responses/input_tokens` tail count, `responses::whole` calling `run_gen` directly), plus real-vocab BPE boundary test in `crates/tokenizer/tests/tokenizer.rs`. | `crates/serve/src/responses.rs`, `crates/serve/src/cursor.rs`, `crates/serve/src/api.rs`, `crates/tokenizer/tests/tokenizer.rs` | **~25 lines in 3 spans** *(for shared `render_chat_with(tail, want_bare)` + `ChatPlan.bare_prompt_len` to avoid duplicating `render_chat`'s guard/media/thinking logic)*: `api.rs:3606-3610`, `api.rs:3646,3744-3755,3824-3902`, `api.rs:6201-6209,6226-6262`. *(0 lines in `run_whole*` `5060-5125` or routing `1938-1958`.)* | `just affected` -> `bloomery-serve`, `bloomery-tokenizer`: `just mac-static`, `just gate-tokenizer`, `just gate-serve`, `just smoke`, `just gate-gpu-qwen38-serve`, `just gate-gpu-ds41-chat`, `just lab-metal` (token-identical output vs full transcript, `cached_tokens`, `MismatchGuard`). | **Yes** (`gate-tokenizer`, `gate-gpu-qwen38-serve`, `gate-gpu-ds41-chat`, `lab-metal`) |
| **5** | Loss reasons, eviction notifications, tombstones, and nearest-live-ancestor walk: add `CursorState` + `transition` + `LossReason` + tombstone ring in `response_store.rs`, return dropped `(id, LossReason)` from `PromptCache` (`place`/`expire`/`drain`/`evict_oldest_landed`) via `worker::Shared.evicted_kv`, unpin/drain unreferenced KV keys on `DELETE /v1/responses/{id}`, support optional `prefix_digest` & `pin`. | `crates/serve/src/promptcache.rs`, `crates/serve/src/worker.rs` (`Shared.evicted_kv`), `crates/serve/src/response_store.rs`, `crates/serve/src/responses.rs` | **None (0 lines)** *(eviction queue lives on `worker::Shared`, initialized in `Shared::new`, drained by `responses.rs`)* | `just affected` -> `bloomery-serve`: `just mac-static`, `just gate-serve` (mock-engine tests for budget/TTL/clear/delete/restart loss reasons & `nearest_response_id`). | **No** (pure/mock-engine gate sufficient) |
| **6** | Retire stored `conversation: Vec<Value>` from `response_store.rs` (`Entry::conversation` & `Store::conversation` deleted — single owner, zero conversation text kept) and add `cursor_continue` column (`Owner::CursorContinue`, `OWNERS: 22 -> 23`) to `crates/placement/src/support.rs` + `docs/support.tsv` + `docs/support.md`. | `crates/serve/src/response_store.rs`, `crates/serve/src/responses.rs`, `crates/placement/src/support.rs`, `docs/support.tsv`, `docs/support.md` | **None (0 lines)** | `just affected` -> `bloomery-serve`, `bloomery-placement`: `just mac-static`, `cargo test -p bloomery-placement support`, `python3 tools/support.py check`, `just mac-lint`, `just gate-gpu-qwen38-serve`, `just lab-metal`. | **Yes** (final e2e confirmation on Qwen3.8 + Metal) |

*(Initial `cursor_continue` support matrix in Step 6: 10 attached rows [7 CUDA + 3 Metal seats with `prompt_cache`], 13 missing rows, 1 `na` [`gemma-embedding2`], regenerated via `SUPPORT_BLESS=1 cargo test -p bloomery-placement support` and `python3 tools/support.py render`.)*

---

## 6. Zero-Code-Change P0 Measurements and Exact Commands

All baseline measurements below work on an **unmodified** running `bloomery-serve` (nothing executed in Round 1; substitute `$BASE_URL` with the server URL):

1. **Readable today with zero code changes:**
   - **Per-turn `cache_n`, `prompt_n`, `prompt_ms`, `cache_ms`, `predicted_n`, `predicted_ms`:**
     - `POST /v1/chat/completions` (non-stream & stream): emits both `usage.prompt_tokens_details.cached_tokens` and `timings` (`api.rs:6483,6543`, `genloop.rs:310-323`).
     - `POST /v1/responses` with **`"stream": true`**: final SSE `response.completed`/`response.incomplete` event emits both `response.usage.input_tokens_details.cached_tokens` and top-level `timings` (`responses.rs:1248,1665`). *(Non-stream `POST /v1/responses` emits `usage` only, not `timings`, at `responses.rs:1282-1293`.)*
     - Server stderr `CacheNote::Reuse` (`genloop.rs:1619-1626`): logs `common`, `ask`, `kept`, `held`, `past`, `reason` whenever `kept < ask`.
   - **Combined 100k-token JSON parse + `render_chat` + `Guard` + BPE tokenize host floor (zero GPU call):**
     - `POST /v1/responses/input_tokens` (`responses.rs:262-276`) or `POST /v1/chat/completions/input_tokens` (`api.rs:1946`), timed by client wall clock. *(Only the internal split between JSON parse, Jinja render, and BPE tokenize needs a lightweight probe.)*
   - **KV bytes/token (`Δbytes / Δtokens`) and fixed checkpoint intercept per family:**
     - `POST /cache/fork` (`api.rs:1938`, `fork.rs:752-767`) at multiple prompt sizes (`tokens`, `bytes`, `timings`) + `GET /cache` (`api.rs:1928`, `cacheapi.rs:97-146`: `ram.*`, `entries[*].{tokens,bytes,pinned,own_bytes}`).
   - **Branch switch, compaction, resume, and alternating-conversation recompute:**
     - Drive the request sequences against `POST /v1/responses` (`stream: true`) or `POST /v1/chat/completions`, resetting between trials with `POST /cache/clear`.
2. **Exact commands (not run here):**

```sh
# Clear slots and prompt cache (including pinned forks) between trials
curl -sS -X POST "$BASE_URL/cache/clear" -H 'content-type: application/json' \
  -d '{"all":true,"pinned":true}'

# Measure 100k-token parse + render + Guard + tokenize host floor (no GPU call)
curl -sS -o /dev/null -w 'input_tokens_s=%{time_total}\n' \
  -X POST "$BASE_URL/v1/responses/input_tokens" -H 'content-type: application/json' \
  --data-binary @req_100k.json

# Measure per-turn / branch / compaction / alternating cache_n, prompt_n, prompt_ms, cache_ms
curl -sS -N -X POST "$BASE_URL/v1/responses" -H 'content-type: application/json' \
  --data-binary @turn_k_stream.json | rg '"timings"|"usage"'
# Or non-stream chat/completions (includes full timings object):
curl -sS -X POST "$BASE_URL/v1/chat/completions" -H 'content-type: application/json' \
  --data-binary @turn_k_chat.json | jq '{usage, timings}'

# Measure KV bytes/token curve (repeat for 4k, 16k, 32k, 64k payloads)
curl -sS -X POST "$BASE_URL/cache/fork" -H 'content-type: application/json' \
  --data-binary @fork_16k.json | jq '{name, tokens, bytes, timings}'
curl -sS "$BASE_URL/cache" | jq '{ram, entries: [.entries[] | {id, kind, name, tokens, bytes, pinned, own_bytes}]}'

# Cumulative server prompt/cache counters
curl -sS "$BASE_URL/metrics" | rg 'prompt|cache'
```

---

## 7. Open Questions

1. **Single-turn `response["output"]` retention:** Keep only the single turn's `response` JSON in `response_store` (preserving `GET /v1/responses/{id}`, `background: true`, and standard client `rewrite` without re-sending `A`), or drop `response["output"]` as well (forcing either `append` mode or non-standard clients re-sending `A`)?
2. **Auth scoping of `previous_response_id`:** When `--api-key` configures multiple keys (`Keys`), should response cursors be scoped by API-key hash so key B cannot continue or delete key A's cursor id?
3. **`append` policy A/B scope:** Because `qwen38` and `v41-official` (with tools) preserve `<think>` by default, should `append` wait for P0 measurements before deciding whether to build it at all?
4. **Live-slot continuation on seats without `prompt_cache`:** For the 13 rows without `prompt_cache`, should `previous_response_id` work while the single live slot holds the prefix (failing with `slot_taken` on collision) or return `previous_response_not_found` (`cache_unsupported`) unconditionally?
