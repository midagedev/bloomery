# Support table

What each model can do on each backend, and what it cannot do yet. This page is generated
from [`docs/support.tsv`](support.tsv), which `crates/placement/src/support.rs` writes: do
not edit it by hand. `python3 tools/support.py render` rewrites it, and `python3
tools/support.py check` fails when it is stale. `bloomery-serve --support` prints the same
table without reading a model.

29 rows, 638 cells: 312 yes, 155 n/a, 171 no.

## How to read it

- **yes**: the code attaches it. A test finds the call site (`tools/support.py check`).
- **yes [n]**: the row attaches it, and note n names the models of the row it does not hold for.
- **no [n]**: the model could have it and does not yet. Note n says what is off.
- **n/a [n]**: it does not apply to this model. Note n says the fact that makes it so.
- A row is one engine program. Its name lists the models that program runs, newest first, and the word
  in brackets starts it. A model on a row gets the row's cells; a file that lacks what a cell needs (a
  next-token layer for the MTP draft, a vision tower for images) runs without that feature.
- A model on a Mac runs through `bloomery-serve-metal`; the others run through `bloomery-serve`.
- `n` choices (`n` above 1 on a chat or completion request) work on every model that generates:
  the choices queue behind the slots, so with one slot they run one after another.

## The matrix

### Placement and speed

| Model | Host tier | NVMe tier | Spark node | Expert stream | Residency | Prompt stream | Context fit | K/V floor | MTP draft | Block draft | Lookup draft | Draft under sampling |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash (`--model ds41`) | yes | yes | yes | yes | yes | yes | yes | yes | n/a [1] | yes | yes | yes |
| Qwen3-30B-A3B-Instruct-2507 (`--model qwen3`) | yes | yes | yes | no [2] | no [3] | yes | yes | no [4] | n/a [1] | yes | yes | no [5] |
| Qwen3.8-27B, Ornith-1.5-122B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B (`--model qwen3`) | yes | yes | yes | yes | yes | yes | yes | no [4] | yes | yes | yes | yes |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next (`--model qwen38`) | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| GLM-5.3-Flash (`--model glm`) | yes | yes | yes | no [2] | yes | no [6] | yes | no [4] | yes | no [7] | no [8] | yes |
| MiMo-V2.6-Flash (`--model mimo2`) | yes | no [9] | yes | no [2] | yes | no [6] | yes | no [4] | no [10] | no [7] | no [8] | n/a [11] |
| Solar-Open2-250B (`--model solar2`) | yes | yes | yes | no [2] | yes | no [6] | yes | no [4] | n/a [1] | no [7] | no [8] | n/a [11] |
| MiniMax-M3.1-Flash, MiniMax-M3 (`--model minimaxm3`) | yes | yes | yes | yes | yes | yes | yes | no [4] | n/a [1] | no [7] | no [8] | n/a [11] |
| Nemotron 3 Nano 4B (`--model nemotron`) | n/a [12] | n/a [12] | n/a [12] | n/a [12] | n/a [12] | n/a [12] | yes | n/a [12] | n/a [1] | no [7] | no [8] | n/a [11] |
| Nemotron 3.5 Super VL 120B-A12B, Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B, Nemotron-Labs-Cascade-3-30B-A3B (`--model nemotron`) | yes | yes | no [13] | no [2] | no [14] | no [6] | yes | no [4] | no [15] | no [7] | no [8] | n/a [11] |
| EmbeddingGemma 2, EmbeddingGemma v1 (`--embd-model`) | n/a [16] | n/a [12] | n/a [12] | n/a [12] | n/a [12] | n/a [12] | n/a [17] | n/a [18] | n/a [18] | n/a [18] | n/a [18] | n/a [18] |
| Nemotron 3.5 Decision 8B (`--model decide`) | n/a [12] | n/a [12] | n/a [12] | n/a [12] | n/a [12] | n/a [12] | yes | n/a [18] | n/a [18] | n/a [18] | n/a [18] | n/a [18] |
| Raon-1-mini-preview (`--model raon1`) | n/a [19] | n/a [19] | n/a [19] | n/a [19] | n/a [19] | n/a [19] | yes | n/a [19] | n/a [1] | yes | no [8] | yes |
| Kimi K3.1 Pro, Kimi K3 (`--model kimik3`) | yes | yes | yes | no [2] | yes | no [6] | yes | yes | n/a [1] | no [7] | no [8] | n/a [11] |
| Muse Spark Open 816B-A42B (`--model musespark`) | yes | yes | yes | yes | yes | yes | yes | no [4] | n/a [1] | no [7] | no [8] | n/a [11] |
| K-EXAONE-2.0-750B-A37B, Flint (`--model flint`) | yes | yes | yes | no [2] | yes | no [6] | yes | no [4] | yes | no [7] | no [8] | yes |
| Mistral Large 4 (`--model mistrallarge4`) | yes | yes | yes | yes | yes | yes | yes | no [4] | n/a [1] | yes | yes | yes |
| Hy4-Flash, Hy4.1-Flash (`--model hy4`) | yes | yes | no [13] | yes | yes | yes | yes | yes | n/a [1] | yes | yes | yes |
| ERNIE 5.5 Flash Preview (`--model ernie55`) | yes | yes | no [13] | yes | yes | yes | yes | no [4] | n/a [1] | no [7] | no [8] | n/a [11] |
| GLM-5.4 (`--model glmloop`) | yes | yes | no [20] | yes | yes | yes | yes | yes | no [21] | no [22] | no [23] | n/a [11] |
| Ling 3.3 Flash (`--model ling33`) | yes | yes | no [24] | yes | yes | yes | yes | yes | n/a [25] | yes | yes | yes |
| NemoChonk-Flash 422B, Mistral 5 Nano, Mistral 5 Flash (`--model mistral5`) | yes | yes | no [26] | yes | yes | yes | yes | no [27] | yes | n/a [28] | no [29] | yes |
| Inkling 2 Small, Inkling 2 Mini (`--model inkling2`) | yes | yes | no [13] | yes | yes | yes | yes | yes | n/a [1] | yes | yes | yes |
| Amazon Ergo (`--model ergo`) | yes | yes | no [13] | no [2] | no [30] | no [6] | yes | no [4] | n/a [1] | no [7] | no [8] | n/a [11] |
| Muse Glimmer 1.5 30B (`--model glimmer`) | no [31] | no [32] | no [33] | no [34] | n/a [35] | n/a [36] | yes | no [37] | n/a [1] | yes | yes | yes |
| DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`) | n/a [38] | n/a [38] | n/a [38] | n/a [38] | n/a [38] | n/a [38] | n/a [39] | n/a [38] | n/a [40] | no [7] | no [8] | n/a [11] |
| Qwen3.8-27B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507, LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, Qwen2.5-Coder-7B-Instruct, Kestrel-4B-Coder, on a Mac (`bloomery-serve-metal`) | n/a [41] | n/a [41] | n/a [41] | n/a [41] | n/a [41] | n/a [41] | no [42] | n/a [41] | yes | no [43] | yes [44] | no [45] |
| Qwen4-35B-A3B, on a Mac (`bloomery-serve-metal`) | n/a [41] | n/a [41] | n/a [41] | n/a [41] | n/a [41] | n/a [41] | no [42] | n/a [41] | yes | no [43] | yes | no [45] |
| Inkling 2 Mini, on a Mac (`bloomery-serve-metal`) | n/a [41] | n/a [41] | n/a [41] | n/a [41] | n/a [41] | n/a [41] | no [42] | n/a [41] | n/a [1] | no [43] | yes | no [45] |

### Cache and state

| Model | Prompt cache | Checkpoints | Slot files | Cache files | Prefix cut | K/V give-back |
|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash (`--model ds41`) | yes | no [46] | yes | yes | yes | yes |
| Qwen3-30B-A3B-Instruct-2507 (`--model qwen3`) | no [47] | n/a [48] | no [49] | no [50] | yes | n/a [51] |
| Qwen3.8-27B, Ornith-1.5-122B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B (`--model qwen3`) | no [47] | yes | no [49] | no [50] | yes | n/a [51] |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next (`--model qwen38`) | yes | yes | yes | yes | yes | yes |
| GLM-5.3-Flash (`--model glm`) | yes | yes | no [49] | no [50] | yes | n/a [51] |
| MiMo-V2.6-Flash (`--model mimo2`) | yes | no [52] | no [49] | no [50] | yes | n/a [51] |
| Solar-Open2-250B (`--model solar2`) | no [53] | yes | no [49] | no [50] | yes | n/a [51] |
| MiniMax-M3.1-Flash, MiniMax-M3 (`--model minimaxm3`) | yes | n/a [54] | no [49] | no [50] | yes | n/a [51] |
| Nemotron 3 Nano 4B (`--model nemotron`) | no [47] | yes | no [49] | no [50] | yes | n/a [51] |
| Nemotron 3.5 Super VL 120B-A12B, Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B, Nemotron-Labs-Cascade-3-30B-A3B (`--model nemotron`) | no [47] | yes | no [49] | no [50] | yes | n/a [51] |
| EmbeddingGemma 2, EmbeddingGemma v1 (`--embd-model`) | n/a [18] | n/a [18] | n/a [18] | n/a [18] | n/a [18] | n/a [18] |
| Nemotron 3.5 Decision 8B (`--model decide`) | n/a [18] | n/a [18] | n/a [18] | n/a [18] | n/a [18] | n/a [18] |
| Raon-1-mini-preview (`--model raon1`) | no [47] | yes | no [49] | no [50] | yes | n/a [51] |
| Kimi K3.1 Pro, Kimi K3 (`--model kimik3`) | no [53] | yes | no [49] | no [50] | yes | yes |
| Muse Spark Open 816B-A42B (`--model musespark`) | yes | n/a [55] | no [49] | no [50] | yes | n/a [51] |
| K-EXAONE-2.0-750B-A37B, Flint (`--model flint`) | no [53] | no [56] | no [49] | no [50] | yes | n/a [51] |
| Mistral Large 4 (`--model mistrallarge4`) | yes | n/a [57] | yes | yes | yes | n/a [51] |
| Hy4-Flash, Hy4.1-Flash (`--model hy4`) | yes | yes | yes | yes | yes | yes |
| ERNIE 5.5 Flash Preview (`--model ernie55`) | no [53] | yes | no [49] | no [50] | yes | n/a [51] |
| GLM-5.4 (`--model glmloop`) | no [58] | yes | no [59] | no [60] | yes | yes |
| Ling 3.3 Flash (`--model ling33`) | yes | yes | yes | yes | yes | yes |
| NemoChonk-Flash 422B, Mistral 5 Nano, Mistral 5 Flash (`--model mistral5`) | yes | yes | yes | yes | yes | n/a [51] |
| Inkling 2 Small, Inkling 2 Mini (`--model inkling2`) | no [47] | yes | no [49] | no [50] | yes | yes |
| Amazon Ergo (`--model ergo`) | no [47] | no [61] | no [49] | no [50] | yes | n/a [51] |
| Muse Glimmer 1.5 30B (`--model glimmer`) | yes | no [62] | no [63] | no [64] | yes | n/a [51] |
| DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`) | no [65] | n/a [66] | no [67] | no [67] | yes | n/a [68] |
| Qwen3.8-27B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507, LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, Qwen2.5-Coder-7B-Instruct, Kestrel-4B-Coder, on a Mac (`bloomery-serve-metal`) | yes | yes | yes | yes | yes | n/a [69] |
| Qwen4-35B-A3B, on a Mac (`bloomery-serve-metal`) | yes | yes | yes | yes | yes | n/a [69] |
| Inkling 2 Mini, on a Mac (`bloomery-serve-metal`) | yes | yes | yes | yes | yes | n/a [69] |

### Requests

| Model | Tool calls | Images |
|---|---|---|
| DeepSeek-V4.1-Flash (`--model ds41`) | yes | yes |
| Qwen3-30B-A3B-Instruct-2507 (`--model qwen3`) | yes | n/a [70] |
| Qwen3.8-27B, Ornith-1.5-122B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B (`--model qwen3`) | yes | yes |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next (`--model qwen38`) | yes | yes |
| GLM-5.3-Flash (`--model glm`) | yes | yes |
| MiMo-V2.6-Flash (`--model mimo2`) | yes | n/a [71] |
| Solar-Open2-250B (`--model solar2`) | yes | n/a [71] |
| MiniMax-M3.1-Flash, MiniMax-M3 (`--model minimaxm3`) | yes | n/a [71] |
| Nemotron 3 Nano 4B (`--model nemotron`) | yes | n/a [71] |
| Nemotron 3.5 Super VL 120B-A12B, Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B, Nemotron-Labs-Cascade-3-30B-A3B (`--model nemotron`) | yes | no [72] |
| EmbeddingGemma 2, EmbeddingGemma v1 (`--embd-model`) | n/a [18] | yes |
| Nemotron 3.5 Decision 8B (`--model decide`) | n/a [18] | n/a [73] |
| Raon-1-mini-preview (`--model raon1`) | yes | n/a [71] |
| Kimi K3.1 Pro, Kimi K3 (`--model kimik3`) | yes | n/a [71] |
| Muse Spark Open 816B-A42B (`--model musespark`) | yes | n/a [71] |
| K-EXAONE-2.0-750B-A37B, Flint (`--model flint`) | yes | n/a [71] |
| Mistral Large 4 (`--model mistrallarge4`) | yes | yes |
| Hy4-Flash, Hy4.1-Flash (`--model hy4`) | yes | yes |
| ERNIE 5.5 Flash Preview (`--model ernie55`) | yes | n/a [71] |
| GLM-5.4 (`--model glmloop`) | yes | no [74] |
| Ling 3.3 Flash (`--model ling33`) | yes | no [75] |
| NemoChonk-Flash 422B, Mistral 5 Nano, Mistral 5 Flash (`--model mistral5`) | yes | yes |
| Inkling 2 Small, Inkling 2 Mini (`--model inkling2`) | yes | yes |
| Amazon Ergo (`--model ergo`) | yes | n/a [71] |
| Muse Glimmer 1.5 30B (`--model glimmer`) | yes | no [76] |
| DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`) | yes | n/a [71] |
| Qwen3.8-27B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507, LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, Qwen2.5-Coder-7B-Instruct, Kestrel-4B-Coder, on a Mac (`bloomery-serve-metal`) | yes | no [77] |
| Qwen4-35B-A3B, on a Mac (`bloomery-serve-metal`) | yes | yes |
| Inkling 2 Mini, on a Mac (`bloomery-serve-metal`) | yes | yes |

### Multi-slot

| Model | Parallel slots | K/V share between slots |
|---|---|---|
| DeepSeek-V4.1-Flash (`--model ds41`) | yes | no [78] |
| Qwen3-30B-A3B-Instruct-2507 (`--model qwen3`) | yes | no [78] |
| Qwen3.8-27B, Ornith-1.5-122B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B (`--model qwen3`) | yes | no [78] |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next (`--model qwen38`) | yes | yes |
| GLM-5.3-Flash (`--model glm`) | yes | no [78] |
| MiMo-V2.6-Flash (`--model mimo2`) | yes | no [78] |
| Solar-Open2-250B (`--model solar2`) | yes | no [78] |
| MiniMax-M3.1-Flash, MiniMax-M3 (`--model minimaxm3`) | yes | no [78] |
| Nemotron 3 Nano 4B (`--model nemotron`) | yes | no [78] |
| Nemotron 3.5 Super VL 120B-A12B, Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B, Nemotron-Labs-Cascade-3-30B-A3B (`--model nemotron`) | yes | no [78] |
| EmbeddingGemma 2, EmbeddingGemma v1 (`--embd-model`) | n/a [18] | n/a [18] |
| Nemotron 3.5 Decision 8B (`--model decide`) | n/a [18] | n/a [18] |
| Raon-1-mini-preview (`--model raon1`) | yes | no [78] |
| Kimi K3.1 Pro, Kimi K3 (`--model kimik3`) | yes | no [78] |
| Muse Spark Open 816B-A42B (`--model musespark`) | yes | no [78] |
| K-EXAONE-2.0-750B-A37B, Flint (`--model flint`) | yes | no [78] |
| Mistral Large 4 (`--model mistrallarge4`) | yes | no [78] |
| Hy4-Flash, Hy4.1-Flash (`--model hy4`) | yes | no [79] |
| ERNIE 5.5 Flash Preview (`--model ernie55`) | yes | no [78] |
| GLM-5.4 (`--model glmloop`) | no [80] | n/a [81] |
| Ling 3.3 Flash (`--model ling33`) | yes | no [82] |
| NemoChonk-Flash 422B, Mistral 5 Nano, Mistral 5 Flash (`--model mistral5`) | yes | no [78] |
| Inkling 2 Small, Inkling 2 Mini (`--model inkling2`) | yes | no [78] |
| Amazon Ergo (`--model ergo`) | yes | no [78] |
| Muse Glimmer 1.5 30B (`--model glimmer`) | yes | no [78] |
| DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`) | no [83] | n/a [81] |
| Qwen3.8-27B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507, LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, Qwen2.5-Coder-7B-Instruct, Kestrel-4B-Coder, on a Mac (`bloomery-serve-metal`) | yes | no [84] |
| Qwen4-35B-A3B, on a Mac (`bloomery-serve-metal`) | yes | no [84] |
| Inkling 2 Mini, on a Mac (`bloomery-serve-metal`) | yes | no [84] |

Why a model holds one slot, as its own refusal says it:

- **GLM-5.4 (`--model glmloop`)**: one sequence: the looped layers' rings hold the end of one, so --parallel above 1 is refused by name
- **DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`)**: the host target holds one sequence (host_seat.rs); --parallel above 1 is refused by name

The block draft (`BLOOMERY_DRAFT=dspark`) holds one sequence's window on its own card, so `--parallel` above 1 is refused by name while it runs (`draft_slots` in `serve_seats/served.rs`). The MTP and lookup drafts keep the slots, except on a seat built on `serve_seats/hybrid.rs`, where any draft serves one slot (`open_session`). It holds for: DeepSeek-V4.1-Flash (`--model ds41`), Qwen3-30B-A3B-Instruct-2507 (`--model qwen3`), Qwen3.8-27B, Ornith-1.5-122B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B (`--model qwen3`), Qwen4-35B-A3B, Qwen3.8-Flash-Next (`--model qwen38`), Raon-1-mini-preview (`--model raon1`), Mistral Large 4 (`--model mistrallarge4`), Hy4-Flash, Hy4.1-Flash (`--model hy4`), Ling 3.3 Flash (`--model ling33`), Inkling 2 Small, Inkling 2 Mini (`--model inkling2`), Muse Glimmer 1.5 30B (`--model glimmer`).

## What the columns mean

**Placement and speed**

- Host tier (`host`): routed experts on the host tier (crates/gpu/src/hybrid.rs, host/residency.rs)
- NVMe tier (`nvme`): the NVMe tier: experts the plan pages are read from the drive into an arena (host/nvtier.rs, attached by model::host_run)
- Spark node (`node`): the tier card and the Spark node leg (host/leg_tier.rs LegFamily, host/node.rs)
- Expert stream (`xstream`): the expert stream ring of a prompt call (host/xstream.rs, BLOOMERY_XSTREAM)
- Residency (`residency`): adaptive expert residency (host/swap.rs, BLOOMERY_RESIDENCY)
- Prompt stream (`prompt_stream`): the prompt stream: host experts moved onto the card in a prompt call (host/prompt_stream.rs)
- Context fit (`ctx`): placement sizing and the context: the common fit up to 262,144 (generate::choose_ctx)
- K/V floor (`ctx_floor`): the K/V floor: the plan spreads the routed experts at a floor below the serving context (BLOOMERY_KV_FLOOR; unset, KvDefault::SERVER, 8,192 positions) and the stores grow past it on demand (rooms fitted a page at a time, room/kv.rs fit_rooms; dense attention demotes card experts through the residency machine, selecting attention spills K/V to the host)
- MTP draft (`draft_mtp`): the MTP draft over the file's next-token layers
- Block draft (`draft_block`): the block draft (DSpark, DFlash) a seat serves (serve_seats/served.rs)
- Lookup draft (`draft_lookup`): the n-gram lookup draft (runtime/src/lookup.rs)
- Draft under sampling (`draft_sampled`): drafting under sampling: a request with temperature above 0 runs the draft too (Seat::drafts_sampled), not the plain step

**Cache and state**

- Prompt cache (`prompt_cache`): the prompt cache: the seat saves a finished sequence's state in host RAM (Seat::snapshot, --cache-ram) and a later request with the same prefix resumes from it; a Metal target's resume reads its byte form back (Target::seq_bytes_mut)
- Checkpoints (`checkpoint`): prefix checkpoints of state a K/V keep cannot restore (checkpoint.rs)
- Slot files (`slot_file`): slot files: the seat writes a slot's sequence state to a file and reads it back (Seat::save_state and restore_state, --slot-save-path); a Metal target's file holds its byte form (Target::seq_bytes)
- Cache files (`cache_file`): cache files: the seat writes a cached state's bytes (Saved::write_state) and reads them back as a state a resume puts back (Seat::read_saved), so POST /cache/save and /cache/load keep a named cache across a restart (--slot-save-path); a Metal target's bytes are its byte form (Target::seq_bytes)
- Prefix cut (`cut`): prefix cut: a request that diverges inside the held sequence keeps the shared prefix (Keep::keepable and cut); how deep (any position, a checkpoint, the ring's reach) is in the call site
- K/V give-back (`giveback`): K/V give-back: --kv-giveback reset restores the card experts a long sequence demoted for its K/V pages when a reset ends the sequence (set_kv_giveback); applies where the plan fits K/V rooms (ctx_floor)

**Requests**

- Tool calls (`tools`): tool calls: the chat surface reads the template's markup (serve ToolFormat)
- Images (`images`): image input where the family has a vision tower (vision_seat, --mmproj)

**Multi-slot**

- Parallel slots (`parallel`): parallel slots: --parallel N sequences served
- K/V share between slots (`kv_share`): K/V sharing between slots: a second slot takes a common prefix from the first slot's rows instead of prefilling it (Seat::share_keep and share_prefix)

## What is missing, by model

- **DeepSeek-V4.1-Flash (`--model ds41`)**, 2 missing: Checkpoints [46], K/V share between slots [78]
- **Qwen3-30B-A3B-Instruct-2507 (`--model qwen3`)**, 8 missing: Expert stream [2], Residency [3], K/V floor [4], Prompt cache [47], Slot files [49], Cache files [50], K/V share between slots [78], Draft under sampling [5]
- **Qwen3.8-27B, Ornith-1.5-122B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B (`--model qwen3`)**, 5 missing: K/V floor [4], Prompt cache [47], Slot files [49], Cache files [50], K/V share between slots [78]
- **Qwen4-35B-A3B, Qwen3.8-Flash-Next (`--model qwen38`)**: nothing missing.
- **GLM-5.3-Flash (`--model glm`)**, 8 missing: Expert stream [2], Prompt stream [6], Block draft [7], Lookup draft [8], K/V floor [4], Slot files [49], Cache files [50], K/V share between slots [78]
- **MiMo-V2.6-Flash (`--model mimo2`)**, 11 missing: NVMe tier [9], Expert stream [2], Prompt stream [6], Checkpoints [52], MTP draft [10], Block draft [7], Lookup draft [8], K/V floor [4], Slot files [49], Cache files [50], K/V share between slots [78]
- **Solar-Open2-250B (`--model solar2`)**, 9 missing: Expert stream [2], Prompt stream [6], Block draft [7], Lookup draft [8], K/V floor [4], Prompt cache [53], Slot files [49], Cache files [50], K/V share between slots [78]
- **MiniMax-M3.1-Flash, MiniMax-M3 (`--model minimaxm3`)**, 6 missing: Block draft [7], Lookup draft [8], K/V floor [4], Slot files [49], Cache files [50], K/V share between slots [78]
- **Nemotron 3 Nano 4B (`--model nemotron`)**, 6 missing: Block draft [7], Lookup draft [8], Prompt cache [47], Slot files [49], Cache files [50], K/V share between slots [78]
- **Nemotron 3.5 Super VL 120B-A12B, Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B, Nemotron-Labs-Cascade-3-30B-A3B (`--model nemotron`)**, 13 missing: Spark node [13], Expert stream [2], Residency [14], Prompt stream [6], MTP draft [15], Block draft [7], Lookup draft [8], K/V floor [4], Images [72], Prompt cache [47], Slot files [49], Cache files [50], K/V share between slots [78]
- **EmbeddingGemma 2, EmbeddingGemma v1 (`--embd-model`)**: nothing missing.
- **Nemotron 3.5 Decision 8B (`--model decide`)**: nothing missing.
- **Raon-1-mini-preview (`--model raon1`)**, 5 missing: Lookup draft [8], Prompt cache [47], Slot files [49], Cache files [50], K/V share between slots [78]
- **Kimi K3.1 Pro, Kimi K3 (`--model kimik3`)**, 8 missing: Expert stream [2], Prompt stream [6], Block draft [7], Lookup draft [8], Prompt cache [53], Slot files [49], Cache files [50], K/V share between slots [78]
- **Muse Spark Open 816B-A42B (`--model musespark`)**, 6 missing: Block draft [7], Lookup draft [8], K/V floor [4], Slot files [49], Cache files [50], K/V share between slots [78]
- **K-EXAONE-2.0-750B-A37B, Flint (`--model flint`)**, 10 missing: Expert stream [2], Prompt stream [6], Checkpoints [56], Block draft [7], Lookup draft [8], K/V floor [4], Prompt cache [53], Slot files [49], Cache files [50], K/V share between slots [78]
- **Mistral Large 4 (`--model mistrallarge4`)**, 2 missing: K/V floor [4], K/V share between slots [78]
- **Hy4-Flash, Hy4.1-Flash (`--model hy4`)**, 2 missing: Spark node [13], K/V share between slots [79]
- **ERNIE 5.5 Flash Preview (`--model ernie55`)**, 8 missing: Spark node [13], Block draft [7], Lookup draft [8], K/V floor [4], Prompt cache [53], Slot files [49], Cache files [50], K/V share between slots [78]
- **GLM-5.4 (`--model glmloop`)**, 9 missing: Spark node [20], MTP draft [21], Block draft [22], Lookup draft [23], Parallel slots [80], Images [74], Prompt cache [58], Slot files [59], Cache files [60]
- **Ling 3.3 Flash (`--model ling33`)**, 3 missing: Spark node [24], Images [75], K/V share between slots [82]
- **NemoChonk-Flash 422B, Mistral 5 Nano, Mistral 5 Flash (`--model mistral5`)**, 4 missing: Spark node [26], Lookup draft [29], K/V floor [27], K/V share between slots [78]
- **Inkling 2 Small, Inkling 2 Mini (`--model inkling2`)**, 5 missing: Spark node [13], Prompt cache [47], Slot files [49], Cache files [50], K/V share between slots [78]
- **Amazon Ergo (`--model ergo`)**, 12 missing: Spark node [13], Expert stream [2], Residency [30], Prompt stream [6], Checkpoints [61], Block draft [7], Lookup draft [8], K/V floor [4], Prompt cache [47], Slot files [49], Cache files [50], K/V share between slots [78]
- **Muse Glimmer 1.5 30B (`--model glimmer`)**, 10 missing: Host tier [31], NVMe tier [32], Spark node [33], Expert stream [34], Checkpoints [62], K/V floor [37], Images [76], Slot files [63], Cache files [64], K/V share between slots [78]
- **DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`)**, 6 missing: Block draft [7], Lookup draft [8], Parallel slots [83], Prompt cache [65], Slot files [67], Cache files [67]
- **Qwen3.8-27B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507, LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, Qwen2.5-Coder-7B-Instruct, Kestrel-4B-Coder, on a Mac (`bloomery-serve-metal`)**, 5 missing: Block draft [43], Context fit [42], Images [77], K/V share between slots [84], Draft under sampling [45]
- **Qwen4-35B-A3B, on a Mac (`bloomery-serve-metal`)**, 4 missing: Block draft [43], Context fit [42], K/V share between slots [84], Draft under sampling [45]
- **Inkling 2 Mini, on a Mac (`bloomery-serve-metal`)**, 4 missing: Block draft [43], Context fit [42], K/V share between slots [84], Draft under sampling [45]

## Notes

1. the file carries no next-token layer (the reader's mtp is empty)
2. no XStreamBody: BLOOMERY_XSTREAM split does not reach this body
3. no residency word reaches the Qwen3-30B-A3B body (body.rs opens its glue off)
4. no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed)
5. the draft verifies greedy requests only: the seat has no drafts_sampled, so a request that samples takes the plain step
6. host experts are served per layer, never moved onto the card during a prompt call
7. no DSpark/DFlash draft is served for this family
8. the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup)
9. the host run is built by HostRun::build, not model::host_run: no NVMe tier arena, paged experts are read through the file mapping
10. the file carries next-token layers (model/src/arch/mimo2/spec.rs); the seat serves no MTP draft
11. no draft is attached (the three draft cells are off): nothing drafts a request that samples
12. a dense trunk: no routed experts, so no expert leaves the card
13. no LegFamily: the tier card and the Spark node do not serve its experts
14. the body opens with Residency::Off only: no residency machine
15. Super VL's folder carries one next-token block that no load reads (skipped by name); the other files carry none
16. an encoder: one pass a request, no token generated; a dense trunk: no routed experts, so no expert leaves the card
17. an encoder: one pass a request, no token generated: a request's text is one pass of at most the trained context
18. an encoder: one pass a request, no token generated
19. whole on the card: its plan keeps nothing on the host tier
20. no LegFamily: the tier card and the Spark node do not serve its experts (waived by lead 2026-12-25: 0.4.16 ships the family on one card with one slot; node is not built)
21. the file's next-token layer is not run (waived by lead 2026-12-25: 0.4.16 ships the family on one card with one slot; draft_mtp is not built)
22. no DSpark/DFlash draft is served for this family (waived by lead 2026-12-25: 0.4.16 ships the family on one card with one slot; draft_block is not built)
23. the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup) (waived by lead 2026-12-25: 0.4.16 ships the family on one card with one slot; draft_lookup is not built)
24. no LegFamily: the tier card and the Spark node do not serve its experts (waived by lead 2026-12-26: 0.4.17 ships the family on one card and system memory; the Spark leg is planned next)
25. the file carries no next-token layer
26. no LegFamily: the tier card and the Spark node do not serve its experts (waived by lead 2026-12-19: 0.4.9 ships the family on one card with host experts; the Spark leg (a LegFamily for the MXFP4 experts) is its next step)
27. no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed) (waived by lead 2026-12-19: the DSA stores take every K/V byte at the context's cap (676 B a position a block, small beside the experts); rooms are not built)
28. no DSpark/DFlash draft model is published for this family
29. the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup) (waived by lead 2026-12-19: the MTP draft (2 drafts a window) is the family's draft in 0.4.9; lookup beside it is not built)
30. the seat picks no residency (ergo.rs residency returns None)
31. a GGUF file too large for the card runs its first layers on the host (--host-layers), by this family's own walk and not the expert host tier; the NVFP4 checkpoint folder needs a dense AVX2 NVFP4 walk (waived by lead 2026-12-20: CPU tiering for dense NVFP4 is not built)
32. not planned: a CPU or NVMe tier for dense layers needs a dense AVX2 NVFP4 walk, and the 15.7 GB of text weights fit one 32 GB card (waived by lead 2026-12-20: 0.4.10 ships the 30B dense trunk whole on one 32 GB+ card; NVMe tiering for dense NVFP4 is not built)
33. not planned: a CPU or NVMe tier for dense layers needs a dense AVX2 NVFP4 walk, and the 15.7 GB of text weights fit one 32 GB card (waived by lead 2026-12-20: 0.4.10 ships the 30B dense trunk whole on one 32 GB+ card; multi-node tiering is not built)
34. a prompt's units run a GGUF file's host layers on the card through one layer's room, by this family's own walk and not the expert stream; a decode step streams no layer (waived by lead 2026-12-20: dense layer streaming for smaller cards comes after 0.4.10)
35. a dense trunk: every layer is resident and there are no experts to swap
36. a dense trunk: there are no host experts to move onto the card during a prompt call
37. planned G7: the K/V planes grow past a floor (f16 or Q8_0 planes) (waived by lead 2026-12-20: 0.4.10 sizes f16 K/V planes to the card budget up front; K/V floor and Q8_0 rooms come after)
38. no card: the host engine runs the whole model
39. the host cache grows as positions are fed: no context is fitted, the trained context bounds it
40. DeepSeek-V2 files carry no next-token layer
41. one pool of unified memory: every weight is resident, there is no host tier
42. unset, the cache holds at most 32768 rows; --ctx asks more, up to the trained context, fit to the device's free bytes
43. no block draft on Metal
44. not for Qwen2.5-Coder-7B-Instruct, LFM3-1.7B: `--draft lookup` is refused at open by name: the verify pass does not serve the file (Session::verify_serves in bloomery_serve_metal.rs open_lookup; Qwen2.5-Coder's biased projections have no M-row mat-vec, LFM3's sandwich residual no M-row join)
45. a request that samples reads the logits row, which leaves the draft off until the next reset (bloomery_serve_metal.rs)
46. keeps a prefix by its own rule (body/seq.rs keep_why) over its windowed and compressed rows, not the common Checkpoints
47. the seat's snapshot is a refusal stub (NO_CACHE) and its parser refuses --cache-ram by name: it runs no prompt cache
48. attention only (every layer GQA over its own K/V, no window): a prefix is its K/V rows
49. no save_state or restore_state: a slot save or restore answers 501 (the Seat default refuses with Unsupported)
50. no read_saved: a cache file save or load answers 501 cache_unsupported (the Seat default refuses with Unsupported, and the seat names no cache identity)
51. no K/V room past a floor (ctx_floor is not attached): the cache stays at its fitted size, so no room is given back
52. sliding-window layers: a prefix is kept only through the live sequence (keep_query), no checkpoint
53. the one-chain seat's snapshot is the shared refusal stub (serve_seats/hybrid.rs no_cache) and its cache budget is 0: it runs no prompt cache
54. attention only (GQA, no window): a prefix is its K/V rows
55. every layer's store is a plane of positions, the sliding layers too (the head-64 flash has no ring entry): a prefix is its K/V rows
56. windowed layers: a prefix is kept only through the live sequence (keep_query), no checkpoint
57. MLA with no window: a prefix is its K/V rows
58. the one-chain seat's snapshot is the shared refusal stub (serve_seats/hybrid.rs no_cache) and its cache budget is 0: it runs no prompt cache (waived by lead 2026-12-25: 0.4.16 ships the family on one card with one slot; prompt_cache is not built)
59. no save_state or restore_state: a slot save or restore answers 501 (the Seat default refuses with Unsupported) (waived by lead 2026-12-25: 0.4.16 ships the family on one card with one slot; slot_file is not built)
60. no read_saved: a cache file save or load answers 501 cache_unsupported (the Seat default refuses with Unsupported, and the seat names no cache identity) (waived by lead 2026-12-25: 0.4.16 ships the family on one card with one slot; cache_file is not built)
61. sliding-window layers: only the live sequence is cut back (cut_keeps), no checkpoint and no prompt cache
62. sliding-window layers: only the live sequence is cut back (cut_keeps), no checkpoint and no prompt cache (waived by lead 2026-12-20: 0.4.10 cuts back within the sliding-window rings' reach; checkpoints come after the release)
63. no save_state or restore_state: a slot save or restore answers 501 (the Seat default refuses with Unsupported) (waived by lead 2026-12-20: 0.4.10 ships without slot save/restore for Glimmer)
64. no read_saved: a cache file save or load answers 501 cache_unsupported (the Seat default refuses with Unsupported, and the seat names no cache identity) (waived by lead 2026-12-20: 0.4.10 ships without cache file persistence for Glimmer)
65. the host seat runs no prompt cache: its snapshot is a refusal stub (NO_CACHE) and --cache-ram is refused by name
66. MLA latent K/V only, no window or recurrent state: a prefix is its K/V rows
67. the host seat takes no --slot-save-path: the start refuses it by name (it runs no prompt cache)
68. no card: the host engine holds no K/V room to give back
69. one pool of unified memory: no K/V room past a floor, so no room is given back
70. Qwen3-30B-A3B has no image input: the qwen3 seat refuses --mmproj for its files by name
71. no vision tower in crates/vision/src/arch reads this family's checkpoint
72. crates/vision reads the RADIO tower (nemotron_omni projector); the nemotron seat takes no --mmproj, and Super VL's folder's own tower is skipped by name
73. the release reads text alone: its checkpoint holds no image encoder
74. the checkpoint's vision tower is not read (waived by lead 2026-12-25: 0.4.16 ships the family on one card with one slot; images is not built)
75. the checkpoint's vision tower is not read (waived by lead 2026-12-26: 0.4.17 serves text; an image is refused by name and the vision tower is planned next)
76. planned G9: the vision tower and projector (no encoder reads this checkpoint yet) (waived by lead 2026-12-20: 0.4.10 ships the text trunk and DFlash2 drafter; the vision encoder comes after)
77. --mmproj takes qwen4exp and inkling2 files only (metal/src/arch/mod.rs DEFAULT image: false)
78. no share_keep or share_prefix: a second slot with the same prefix prefills it again (the Seat default shares nothing between slots)
79. no share_keep or share_prefix: the body is cut at its checkpoints alone, and the common owner (checkpoint::pointed) puts a point back in the sequence that took it, never in another slot; the pooled keys are no room whose pages two slots could hold
80. one sequence: the looped layers' rings hold the end of one, so --parallel above 1 is refused by name (waived by lead 2026-12-25: 0.4.16 ships the family on one card with one slot; parallel is not built)
81. one sequence: there is no second slot to share with
82. no share_keep or share_prefix: a second slot with the same prefix prefills it again (the Seat default shares nothing between slots) (waived by lead 2026-12-26: 0.4.17 steps up to four slots together; each slot reads its own prompt)
83. the host target holds one sequence (host_seat.rs); --parallel above 1 is refused by name
84. the Mac server's slots take one session in turns (serve::SwapEngine): only one slot's sequence is in the session at a time, so there are no two resident sequences to share K/V rows between
