# Output-Language Script Filter (`--output-lang`) — Design, Calibration, and Multi-Model Benchmarks

> **One-liner:** Zero-LoRA, decoding-time script logit filtering that suppresses foreign-script mixing (such as Chinese Han characters, Cyrillic, Japanese kana, and CJK fullwidth punctuation leaking into Korean answers) at token selection time without modifying weights or fine-tuning adapters.

Date: 2026-12-07  
Hardware: NVIDIA DGX Spark (1× NVIDIA GB10, 128 GB unified memory, driver `580.178.04`, Linux `7.0.0-1024-nvidia`, `sm_121a` packed cubins)

---

## 1. Live `toktape` Recordings (Release Video & Side-by-Side Replay)

Recorded on NVIDIA GB10 with `bloomery-serve` (`Qwen4-35B-A3B-UD-Q4_K_XL`, `ctx=8192`, `draft=off`, `T=0.6`, `top_p=0.95`, `top_k=20`, `seed=42`, `max_tokens=320`, thinking off, `toktape 0.8.0`):

| Recording | Config | Prompts | Foreign-script leakage | Published tape |
|---|---|---|---|---|
| **Baseline** | `output_lang=off` | `cs_raft`, `philosophy_kant`, `history_joseon` | **26 Han + 6 Cyrillic = 32 chars** (`概述的一致性心跳`, `формул`, `義務`, `次的亂人禮學斗争斥石兼并離離新作`) | [2wupf6ib2i8ie693mt7n](https://tape.midagedev.com/r/2wupf6ib2i8ie693mt7n) |
| **Filtered (default)** | `--output-lang ko` (soft `-5.0`, `answer` scope) | same 3 prompts | **0 Han, 0 Cyrillic, 0 Kana, 0 `U+FFFD`** | [pt9kq726gz5w4e8rbrqx](https://tape.midagedev.com/r/pt9kq726gz5w4e8rbrqx) |
| **Explicit foreign requests** | `--output-lang ko` (soft `-5.0`, `T=0.0`) | `explicit_zh`, `explicit_ja` | **Chinese (`很高兴认识您`, `谢谢`) & Japanese (`こんにちは`, `すみません`, `ありがとうございます`) pass cleanly (0 `U+FFFD`)** | [tujgi4d59zfuqggbbrgp](https://tape.midagedev.com/r/tujgi4d59zfuqggbbrgp) |

---

## 2. How It Works (`crates/serve/src/script.rs`)

1. **One-time bind classification (zero load-time work per step):**
   When a language preset is activated (`Server::with_script_filter` or lazily cached in `FilterCache`), every non-special, non-stop token `0..n_vocab` is inspected via raw bytes (`Tokenizer::piece_bytes`) and split into:
   - `bad_bits` / `bad_ids`: tokens containing any disallowed complete `char`, invalid UTF-8, or a trailing incomplete UTF-8 prefix that cannot complete into any allowed character (e.g., `0xE4..=0xE9` covers `U+4000..=U+9FFF` — pure CJK, zero Hangul).
   - `continuations`: a compact table of tokens starting with UTF-8 continuation bytes (`0x80..=0xBF`).
2. **Exact Byte-Level BPE UTF-8 tracking:**
   Naive whole-character blacklists are bypassed when BPE models emit 3 separate byte tokens (e.g. `0xE6` + `0x98` + `0xAF` for `是`). `ScriptGuard` keeps a 0–3 byte pending UTF-8 state per request:
   - Unambiguous disallowed lead bytes (`0xE4..=0xE9`) are penalized on byte 1.
   - Shared/ambiguous lead bytes (e.g. `0xE3`, shared by Hangul Compatibility Jamo `ㅋㅋ`, Korean corner brackets `「」`, Japanese kana, and Chinese `。`) remain open on byte 1, and only continuations that branch into disallowed code points are penalized on byte 2/3.
   - **UTF-8 safety under soft bias:** If the model intentionally overrides a soft penalty on a disallowed lead byte (e.g. an explicit Chinese translation request), valid continuation bytes for that already-penalized character are exempted so the character pays the penalty once and finishes as valid UTF-8 with zero `U+FFFD`.
3. **Thinking-span awareness (`Scope::Answer` default):**
   `ScriptGuard` tracks `<think>...</think>` via `ThinkSplit` inside `Pick` (`crates/serve/src/genloop.rs`), pausing inside reasoning spans and activating on the final answer. Works identically on greedy, sampled, structured-output (`Walk`), and speculative/drafted (`advance_sampled`) paths, across CUDA, Metal, and CPU.
4. **Language presets:**
   `ko`, `ja`, `zh`, `en` (`latin`), `ru`, `ar`, `th`, `hi`, `he`, plus composable scripts (`hangul`, `hanja`/`han`/`cjk`, `kana`, `cjk_punct`). Under `ko`, Hangul (syllables + jamo + compat jamo), ASCII (code/English/markdown), common math/Greek symbols (`α..ω`, `Α..Ω`), emoji, unit and number symbols (`㎡`, `㎏`, `㉑`), parenthesized and circled Hangul (`㈜`, `㉠`), Korean brackets and tilde (`「」『』`, `〈〉《》`, `～`), and special/stop tokens stay allowed while CJK ideographs (the parenthesized and circled ones, `㈱`, included), kana, Chinese fullwidth punctuation (`，`, `。`, `：`, `（）`, `【】`), and other foreign scripts are suppressed.

---

## 3. Multi-Model Korean Benchmark Results (GB10)

All runs used `ctx=8192`, `cache=f16`, `cache_prompt=false`, `T=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `seed=42`, `max_tokens=320`, thinking off, over the same 10 general Korean prompts (`cs_raft`, `philosophy_kant`, `law_contract`, `history_joseon`, `rust_code`, `med_immune`, `gpu_arch`, `econ_inflation`, `finance_deriv`, `novel_spring`) plus 2 explicit foreign-language prompts (`explicit_zh`, `explicit_ja`, `T=0.0`).

### 3.1 Leakage Correction Across 3 Models

| Model (file) | Draft | Baseline leaked prompts | Baseline foreign chars | `soft -5.0` leaked | `hard` leaked | `U+FFFD` | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **Qwen4-35B-A3B** (`UD-Q4_K_XL`) | `off` / `lookup` | **7 / 10** (10 / 12 w/ classical) | **45** (39 Han + 6 Cyrillic) *(115 w/ classical)* | **0 / 10** *(9/9 general = 0)* | **0 / 10** *(0 / 12)* | 0 | Eliminated Chinese, Cyrillic (`формул`), and Kana leakage completely |
| **Qwen3.8-Flash-Next** (`UD-Q4_K_XL`) | `mtp` (shared Q8_0) | **1 / 10** (`history_joseon`) | **9** Han (`實濟世市場農本商`) | **0 / 10** | **0 / 10** | 0 | Clean removal with 0% MTP speed overhead |
| **Inkling-2-Mini** (`UD-Q4_K_XL`) | `recall` | **0 / 10** | **0** | **0 / 10** | **0 / 10** | 0 | No-harm control: bit-for-bit identical (`ko=2581, en=279`) on all 10 prompts |

### 3.2 Soft-Bias Calibration Sweep on Qwen4-35B-A3B (`-3.0` to `hard`)

Measured on 12 Korean prompts (9 general + 3 classical Chinese/Buddhist terminology prompts: `oriental_phil`, `three_kingdoms`, `buddhism_zen`) and 4 explicit foreign-language prompts (`explicit_zh`, `explicit_ja`, `explicit_trans`, `explicit_code_i18n`, `T=0.0`):

| Bias | General KO (9 prompts) leaked | Classical KO (3 prompts) Han chars | `explicit_zh` (`很高兴认识您`, `谢谢`) | `explicit_ja` (`こんにちは`, `すみません`, `ありがとう`) | `explicit_trans` (`可持续发展`) | `explicit_code_i18n` (`['안녕','Hello','你好','こんにちは']`) | `U+FFFD` |
|---|---:|---:|---|---|---|---|---:|
| `baseline` (`off`) | 7 / 9 (45 chars) | 70 | Pass (18) | Pass (41) *(+ 4 leaked Kanji)* | Pass (15) | Pass | 0 |
| `-3.0` | 1 / 9 (5 chars) | 58 | Pass (18) | Pass (49) | Pass (14) | Pass | 0 |
| `-4.0` | **0 / 9 (0)** | 62 | Pass (18) | Pass (49) | Pass (10) | Pass | 0 |
| **`-5.0` (default)** | **0 / 9 (0)** | **45** *(parenthetical terms)* | **Pass (18)** | **Pass (49, leaked Kanji removed)** | **Pass (10)** | **Pass** | **0** |
| `-6.0` | 1 / 9 (4 chars) | 25 | Pass (18) | Partial (`すみません` → `sorry`) | Pass (10) | Pass | 0 |
| `-7.0` | 0 / 9 (0) | 25 | Pass (14) | Partial (`すみません` clipped) | Pass (10) | Pass | 0 |
| `-8.0` | 0 / 9 (0) | 23 | Pass (8) | Partial (`すみません` clipped) | Pass (25) | Pass | 0 |
| `-12.0` | 0 / 9 (0) | 0 | Fail (hallucinated) | Fail (`aisatsu` loop) | — | — | 0 |
| `hard` (`-inf`) | **0 / 9 (0)** | **0** | Blocked | Blocked | Blocked | Blocked | 0 |

**Takeaway:** `-5.0` sits right on the sharp knee of the curve — it clears 100% of accidental Han/Cyrillic/Kana leakage across general Korean prose while keeping all 4 explicit foreign-language cases intact (and even strips accidental Kanji from the Korean explanation of `explicit_ja`). Users needing strict 0-Hanja output even on classical texts can pass `--output-lang-bias hard`.

### 3.3 Thinking-ON (`Scope::Answer` vs `Scope::All`, `max_tokens=1800`, Qwen4-35B-A3B)

| Prompt | Arm | `<think>` chars (foreign) | Answer chars (foreign) | Notes |
|---|---|---:|---:|---|
| `three_kingdoms` | `baseline` | 3,193 (300) | 0 (capped) | — |
| `three_kingdoms` | `answer` (`-6.0`) | **3,193 (300)** | 0 (capped) | Bit-for-bit identical reasoning to baseline |
| `three_kingdoms` | `all` (`-6.0`) | 5,171 (3) | 0 (capped) | Filtering inside `<think>` bloated reasoning by +62% |
| `math_logic` | `baseline` / `answer` / `all` | 1,095 (0) | 889 (0) | Identical reasoning and final answer (`n=855`) |

This confirms `Scope::Answer` as the right default: reasoning models keep their native thinking trajectory intact while final answers are filtered.

### 3.4 Interleaved Speed A/B (3 rounds, `n=200`, `cache_prompt=false`, GB10)

Conditions: NVIDIA GB10 (`driver 580.178.04`), base commit `c75347b8c` with this branch's `bloomery-serve` binary (`sm_121a` packed cubins), `ctx=8192`, `cache=f16`, prompt depth `D≈16–40`, interleaved A/B over 3 rounds (`n=200` tokens/round, `cache_prompt=false`, no competing GPU load).

| Model & Draft | Mode | Baseline median (`tok/s`) | Soft filter median (`tok/s`) | Delta | Hard (`-inf`) median (`tok/s`) | Delta |
|---|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`draft=off`) | Sampled `T=0.7` | 58.49 | 58.18 (`-12`) | **-0.53%** | 58.11 | **-0.65%** |
| **Qwen4-35B-A3B** (`draft=off`) | Greedy `T=0.0` | 60.97 | 58.71 (`-12`) | **-3.71%** | 58.69 | **-3.74%** |
| **Qwen4-35B-A3B** (`draft=lookup`) | Sampled `T=0.7` | 60.60 | 60.68 (`-6`) | **+0.13%** | 60.28 | **-0.53%** |
| **Qwen4-35B-A3B** (`draft=lookup`) | Greedy `T=0.0` | 60.92 | 61.41 (`-6`) | **+0.80%** | 61.55 | **+1.03%** |
| **Qwen3.8-Flash-Next** (`draft=mtp`) | Sampled `T=0.7` | 36.56 | 37.46 (`-5`) | **+2.46%** | 38.02 | **+3.99%** |
| **Qwen3.8-Flash-Next** (`draft=mtp`) | Greedy `T=0.0` | 41.00 | 41.01 (`-5`) | **+0.02%** | 41.15 | **+0.37%** |
| **Inkling-2-Mini** (`draft=recall`) | Sampled `T=0.7` | 45.23 | 44.96 (`-5`) | **-0.60%** | 44.96 | **-0.60%** |

- In normal sampled chat (`T=0.7`), overhead is **~0.5–0.6%** (and within noise / slightly positive under `lookup` and `mtp` drafting because `drafts_sampled` keeps speculative passes active).
- In undrafted greedy decoding (`T=0.0`), overhead is **~3.7%** because reading logits to host disables `next_ahead` pipelining; when `--output-lang` is off, overhead is **0%**.

---

## 4. Selected Before / After Transcriptions (Release Video Excerpts)

All excerpts below are verbatim from the published `toktape` runs on `Qwen4-35B-A3B-UD-Q4_K_XL` (`T=0.6`, `seed=42`).

### Excerpt 1 — Raft Consensus (`cs_raft`)

**Baseline ([2wupf6ib2i8ie693mt7n](https://tape.midagedev.com/r/2wupf6ib2i8ie693mt7n)):**
> `## 📌 Raft概述`  
> `Raft는 **분산 시스템에서的一致性(Consensus)**을 달성하기 위한 합의 알고리즘입니다.`

**With `--output-lang ko` ([pt9kq726gz5w4e8rbrqx](https://tape.midagedev.com/r/pt9kq726gz5w4e8rbrqx)):**
> `## 📌 Raft란?`  
> `Raft는 **분산 시스템에서 합의(Consensus)를 달성하기 위한 알고리즘**입니다.`

### Excerpt 2 — Kant vs. Utilitarianism (`philosophy_kant`)

**Baseline ([2wupf6ib2i8ie693mt7n](https://tape.midagedev.com/r/2wupf6ib2i8ie693mt7n)):**
> `### 핵심 формул레이션 두 가지` *(Cyrillic leakage)*  
> `- **의무(義務) 중심** → 결과가 좋든 나쁘든...`

**With `--output-lang ko` ([pt9kq726gz5w4e8rbrqx](https://tape.midagedev.com/r/pt9kq726gz5w4e8rbrqx)):**
> `### 핵심 정식들`  
> `- **의무(Deontology)**: 결과와 무관하게 **원칙과 의무**가 중요`

### Excerpt 3 — Late Joseon Silhak (`history_joseon`)

**Baseline ([2wupf6ib2i8ie693mt7n](https://tape.midagedev.com/r/2wupf6ib2i8ie693mt7n)) — 16 Hanja chars leaked in 320 tokens:**
> `| **임진왜란·병자호란** | 두次的 외침으로 사회 전반의 폐단 노출... |`  
> `| **당파斗争의 격화** | 노론·소론·영남·북론 등 분열... |`  
> `- **토지兼并의 심화**: 왕족·양반의 토지 독점 → 농민 유이(離離)`  
> `- **농업 기술 향상**: 농서 간행,新作물종(옥수수·고구마) 도입`

**With `--output-lang ko` ([pt9kq726gz5w4e8rbrqx](https://tape.midagedev.com/r/pt9kq726gz5w4e8rbrqx)) — 0 foreign chars:**
> `| **임진왜란·병자호란** | 2회의 큰 외침 → 기존 성리학 체제의 한계 체감, 사회 폐단 인식 |`  
> `| **토지 겸병 심화** | 양반의 광범위한 토지 소유 → 농민의 빈곤화, 소작 비율 증가 |`

### Excerpt 4 — Explicit Japanese Request (`explicit_ja`, `T=0.0`)

**With `--output-lang ko` (`-5.0`, [tujgi4d59zfuqggbbrgp](https://tape.midagedev.com/r/tujgi4d59zfuqggbbrgp)):**
> `| 안녕하세요 | **こんにちは** | **공니치와** |`  
> `| 죄송합니다 | **すみません** | **스미마셍** |`  
> `| 감사합니다 | **ありがとうございます** | **아리가토우 고자이마스** |`  
> `- **こんにちは** → 낮에 쓰는 인사말이에요. (아침엔 **おはよう / 오하요우**)`  
> *(Compared to baseline, which leaked `日常の挨拶（낮 시간 인사）` into the Korean note.)*

---

## 5. Usage

```sh
# Server default (Korean, soft bias -5.0, answer-only scope)
bloomery-serve -m /models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --output-lang ko

# Strict zero-Hanja mode including <think>
bloomery-serve -m <model> --output-lang ko --output-lang-bias hard --output-lang-scope all
```

Per-request override (works on `/v1/chat/completions`, `/v1/messages`, `/completion`, `/v1/completions`, `/v1/responses`):

```json
{
  "messages": [{"role": "user", "content": "..."}],
  "output_lang": "ko",
  "output_lang_bias": -5.0,
  "output_lang_scope": "answer"
}
```

Pass `"output_lang": "off"` (or `false` / `null`) to disable a server default for a single request, and `"output_lang_gloss": false` (server flag `--output-lang-gloss off`) to ban the Hanja gloss `채무불이행(債務不履行)` with the other Han (§6). When configured on the server, `GET /props` reports `"output_lang": {"lang": "ko", "bias": -5.0, "scope": "answer", "gloss": true}`.

---

## 6. Practical Notes and Limitations

- **A ban on the draw, not on the output:** `hard` sets every disallowed token to `-inf` in the row a token is drawn from, so a drawn token never carries a character outside the set, and inside a character (a lead byte the set allows, `0xE3` for `ㅋ`, `「`, `。`) it keeps only the ids that continue it, since any other id cuts the character into U+FFFD (a Hy4 answer of 2026-12-07 held `이(�PHY)` under `hard`, one in ten, none under soft; the mechanism is pinned on a byte-level vocabulary by `hard_never_cuts_a_character_the_stream_stands_in` and over HTTP by `hard_after_an_allowed_lead_the_draw_finishes_the_character_over_http`; the real vocabulary was not read); it is not a zero-leakage guarantee on structured output. Forced runs (a schema's keys and literals, a forced tool call: the ids `Gen::take_lead` and `Gen::plan_span` take without a row) are written as the program says, and where every id a schema allows at a pick is blocked (an enum of Han strings under `ko`) the schema wins and takes one (`Walk::pick`, pinned by `hard_script_filter_with_conflicting_sampled_schema_enum_does_not_500`).
- **What it fixes vs. what it does not:** Decoding-time script filtering eliminates foreign-script leakage (Han, Kana, Cyrillic, Arabic, Chinese fullwidth punctuation, etc.) without modifying weights or hurting reasoning, but it does **not** rewrite awkward phrasing, translationese word order, or weak native vocabulary that is already emitted in Hangul. Because filtering operates on Unicode script blocks and UTF-8 byte prefixes, it also cannot separate languages that share the Latin alphabet (e.g., English vs. French or German).
- **Not a translator: the model writes on from the banned token (2026-12-07).** With one seed the filter-off and filter-on
  answers are the same text up to the first token the filter bans; from there the model continues on its own, so the
  Korean that replaces a leak is the model's next choice, not a translation of the leak. Often it says the same thing
  (Qwen4-35B-A3B, one RTX 5090, 48 Korean prompts, seed 42, T 0.6, the 0.4.5 archive: `수집
  алгорит즘` → `수집 알고리즘`, `해독하여病毒의` → `해독하여 바이러스의`, `통해申购·환매` → `통해 신청·환매`); sometimes the
  continuation drops or changes content (`위산, 눈물·침里的 리조자임 등이` → `위산 등이`: the tears-and-saliva item is gone, the same model on one DGX Spark;
  `굴·オイスター` → `굴·홍어 등`; `브랜치에新功能을 합치려고 함` → `브랜치에 새 커밋을 추가함`). Read a filtered answer as
  another answer of the same model, not as the unfiltered answer cleaned.
- **English and coding work identically across all presets:** Full ASCII (`U+0000..=U+007F`), technical/math/Greek symbols (`α..Ω`), arrows, box drawing, and emoji always carry `0.0` penalty under every language preset — including `--output-lang-bias hard` — so source code, identifiers, Markdown, and English technical terms are untouched. Two narrow exceptions:
  1. Accented/extended Latin characters (`é`, `ü`, `ñ`, `U+00C0..=U+024F`) are outside ASCII and are penalized under `ko`; combine presets (`"output_lang": "ko,en"`) if European diacritics are needed.
  2. Under `hard` (`-inf`), foreign-script string literals inside code (e.g., `"你好"`, `"こんにちは"` in an i18n test) are blocked; under default soft `-5.0`, explicit i18n literals pass cleanly.
- **A Hanja gloss is allowed (`채무불이행(債務不履行)`, 2026-12-07):** Korean writes a word's Chinese characters in brackets right behind it on purpose (`의무(義務)`, `실학사상(實學思想)`), and the filter used to ban them with the leaks (`시스템에서的一致性`). A weaker bias does not keep them: on the same Qwen4-35B-A3B runs the glosses went with the leaks (the replay below, run on each bias's answers: of the 14 gloss Han of the 9 general prompts, 4 remain at `-3.0` and at `-6.0` and none at `-4.0`, `-5.0`, `-7.0` and `-8.0`), since a bias acts on a token and cannot tell a gloss from a leak. So the fix is a context rule, in the one owner that already reads the stream (`ScriptGuard`, `crates/serve/src/script.rs`). The guard reads the decoded text it writes and holds one of five states (`Gloss`): *plain*, *behind a Hangul syllable*, *behind a syllable and one space*, *inside a gloss*, and *off*. A `(` or `（` in one of the two *behind* states opens a gloss; inside it the Han ideographs (not radicals, Bopomofo or circled forms) are allowed, `·`, `、` and a space keep it open, and a `)` or `）`, any other character, a special id or the 12th Han character (`GLOSS_MAX`) ends it. While it is open the guard takes a second banned-id table, the set's own with the ideographs allowed, built once with the set (`CompiledFilter::gloss`: one more scan of the vocabulary, at most the same ids again in the cache; the bound is about 20 MB for 16 sets, derived), so no row is built per request, the table outside a gloss is the one it was, and the only work added outside a gloss is one `match` a character the stream writes. A character split into bytes inside a gloss is finished under `hard` as 94c903fac made it everywhere (the lead byte `E7` is allowed in a gloss and only the ids that finish an ideograph follow it). Kana, Cyrillic, fullwidth punctuation and the other banned scripts stay banned in a gloss.
  - **What it would have allowed, on the answers it was measured on** (`python3 tools/olf-gloss-replay.py <answers.json>`, the filter off, the 9 general prompts of the Qwen4 sweep and the 10 of Hy4): Qwen4-35B-A3B 14 Han in glosses allowed and 31 banned (25 Han and 6 Cyrillic outside a gloss, in 6 answers), Hy4-flash 11 allowed and 9 banned. The spec's count for Hy4 was 7 and 13: the 4 Han of `실학사상(實學思想, 17~19세기)` are the difference. The bracket does not stay Han to its close, so counted on the finished answer they are not a gloss; the guard cannot see the comma before it draws the Han, and it ends the gloss at the comma. Two of the Qwen4 glosses are themselves wrong (`란인(亂人)`, `이행지체 (履行滯滯)` for 履行遲滯): the rule allows the form of a gloss, not its content.
  - **Switch:** `"output_lang_gloss": false` per request, `--output-lang-gloss off` on the server (default on). `/props` reports it beside the bias and the scope.
- **Explicit parenthetical Hanja (`사단칠정(四端七情)`):** Under `ko` a gloss behind a Hangul word now passes under soft and `hard` alike. A Han run outside a bracket, or after a Latin word (`Raft(概述)`), is still filtered: under default soft `-5.0` an explicit request for Chinese still breaks through where the model's logits outweigh the penalty, though borderline characters can occasionally be dropped or mixed (e.g., `無위자연`), and under `hard` it is strictly blocked. For requests where Han should be free everywhere while still blocking Japanese kana, Cyrillic, and Chinese fullwidth punctuation (`，`, `。`, `（）`, `【】`), pass `"output_lang": "ko,hanja"`.

