# Support table

What each model can do on each backend, and what it cannot do yet. This page is generated
from [`docs/support.tsv`](support.tsv), which `crates/placement/src/support.rs` writes: do
not edit it by hand. `python3 tools/support.py render` rewrites it, and `python3
tools/support.py check` fails when it is stale. `bloomery-serve --support` prints the same
table without reading a model.

26 rows, 572 cells: 250 yes, 160 n/a, 162 no.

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
| Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B, Nemotron-Labs-Cascade-3-30B-A3B (`--model nemotron`) | yes | yes | no [13] | no [2] | no [14] | no [6] | yes | no [4] | n/a [1] | no [7] | no [8] | n/a [11] |
| EmbeddingGemma 2, EmbeddingGemma v1 (`--embd-model`) | n/a [15] | n/a [12] | n/a [12] | n/a [12] | n/a [12] | n/a [12] | n/a [16] | n/a [17] | n/a [17] | n/a [17] | n/a [17] | n/a [17] |
| Nemotron 3.5 Decision 8B (`--model decide`) | n/a [12] | n/a [12] | n/a [12] | n/a [12] | n/a [12] | n/a [12] | yes | n/a [17] | n/a [17] | n/a [17] | n/a [17] | n/a [17] |
| Raon-1-mini-preview (`--model raon1`) | n/a [18] | n/a [18] | n/a [18] | n/a [18] | n/a [18] | n/a [18] | yes | n/a [18] | n/a [1] | yes | no [8] | yes |
| Kimi K3.1 Pro, Kimi K3 (`--model kimik3`) | yes | yes | yes | no [2] | yes | no [6] | yes | yes | n/a [1] | no [7] | no [8] | n/a [11] |
| Muse Spark Open 816B-A42B (`--model musespark`) | yes | yes | yes | yes | yes | yes | yes | no [4] | n/a [1] | no [7] | no [8] | n/a [11] |
| K-EXAONE-2.0-750B-A37B, Flint (`--model flint`) | yes | yes | yes | no [2] | yes | no [6] | yes | no [4] | yes | no [7] | no [8] | yes |
| Mistral Large 4 (`--model mistrallarge4`) | yes | yes | yes | yes | yes | yes | yes | no [4] | n/a [1] | yes | yes | yes |
| Hy4-Flash (`--model hy4`) | yes | yes | no [13] | yes | yes | yes | yes | yes | n/a [1] | no [7] | no [8] | n/a [11] |
| ERNIE 5.5 Flash Preview (`--model ernie55`) | yes | yes | no [13] | yes | yes | yes | yes | no [4] | n/a [1] | no [7] | no [8] | n/a [11] |
| Mistral 5 Nano (`--model mistral5`) | yes | yes | no [19] | yes | yes | yes | yes | no [20] | yes | n/a [21] | no [22] | no [23] |
| Inkling 2 Small, Inkling 2 Mini (`--model inkling2`) | yes | yes | no [13] | yes | yes | yes | yes | yes | n/a [1] | yes | yes | yes |
| Amazon Ergo (`--model ergo`) | yes | yes | no [13] | no [2] | no [24] | no [6] | yes | no [4] | n/a [1] | no [7] | no [8] | n/a [11] |
| DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`) | n/a [25] | n/a [25] | n/a [25] | n/a [25] | n/a [25] | n/a [25] | n/a [26] | n/a [25] | n/a [27] | no [7] | no [8] | n/a [11] |
| Qwen3.8-27B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507, LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, Qwen2.5-Coder-7B-Instruct, Kestrel-4B-Coder, on a Mac (`bloomery-serve-metal`) | n/a [28] | n/a [28] | n/a [28] | n/a [28] | n/a [28] | n/a [28] | no [29] | n/a [28] | yes | no [30] | yes [31] | no [32] |
| Qwen4-35B-A3B, on a Mac (`bloomery-serve-metal`) | n/a [28] | n/a [28] | n/a [28] | n/a [28] | n/a [28] | n/a [28] | no [29] | n/a [28] | yes | no [30] | yes | no [32] |
| Inkling 2 Mini, on a Mac (`bloomery-serve-metal`) | n/a [28] | n/a [28] | n/a [28] | n/a [28] | n/a [28] | n/a [28] | no [29] | n/a [28] | n/a [1] | no [30] | yes | no [32] |

### Cache and state

| Model | Prompt cache | Checkpoints | Slot files | Cache files | Prefix cut | K/V give-back |
|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash (`--model ds41`) | yes | no [33] | yes | yes | yes | no [34] |
| Qwen3-30B-A3B-Instruct-2507 (`--model qwen3`) | no [35] | n/a [36] | no [37] | no [38] | yes | n/a [39] |
| Qwen3.8-27B, Ornith-1.5-122B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B (`--model qwen3`) | no [35] | yes | no [37] | no [38] | yes | n/a [39] |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next (`--model qwen38`) | yes | yes | yes | yes | yes | no [34] |
| GLM-5.3-Flash (`--model glm`) | yes | yes | no [37] | no [38] | yes | n/a [39] |
| MiMo-V2.6-Flash (`--model mimo2`) | yes | no [40] | no [37] | no [38] | yes | n/a [39] |
| Solar-Open2-250B (`--model solar2`) | no [41] | yes | no [37] | no [38] | yes | n/a [39] |
| MiniMax-M3.1-Flash, MiniMax-M3 (`--model minimaxm3`) | yes | n/a [42] | no [37] | no [38] | yes | n/a [39] |
| Nemotron 3 Nano 4B (`--model nemotron`) | no [35] | no [43] | no [37] | no [38] | no [44] | n/a [39] |
| Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B, Nemotron-Labs-Cascade-3-30B-A3B (`--model nemotron`) | no [35] | no [43] | no [37] | no [38] | no [44] | n/a [39] |
| EmbeddingGemma 2, EmbeddingGemma v1 (`--embd-model`) | n/a [17] | n/a [17] | n/a [17] | n/a [17] | n/a [17] | n/a [17] |
| Nemotron 3.5 Decision 8B (`--model decide`) | n/a [17] | n/a [17] | n/a [17] | n/a [17] | n/a [17] | n/a [17] |
| Raon-1-mini-preview (`--model raon1`) | no [35] | yes | no [37] | no [38] | yes | n/a [39] |
| Kimi K3.1 Pro, Kimi K3 (`--model kimik3`) | no [41] | yes | no [37] | no [38] | yes | no [34] |
| Muse Spark Open 816B-A42B (`--model musespark`) | yes | n/a [45] | no [37] | no [38] | yes | n/a [39] |
| K-EXAONE-2.0-750B-A37B, Flint (`--model flint`) | no [41] | no [46] | no [37] | no [38] | yes | n/a [39] |
| Mistral Large 4 (`--model mistrallarge4`) | yes | n/a [47] | yes | yes | yes | n/a [39] |
| Hy4-Flash (`--model hy4`) | no [41] | yes | no [37] | no [38] | yes | no [34] |
| ERNIE 5.5 Flash Preview (`--model ernie55`) | no [41] | yes | no [37] | no [38] | yes | n/a [39] |
| Mistral 5 Nano (`--model mistral5`) | yes | yes | yes | yes | yes | n/a [39] |
| Inkling 2 Small, Inkling 2 Mini (`--model inkling2`) | no [35] | yes | no [37] | no [38] | yes | yes |
| Amazon Ergo (`--model ergo`) | no [35] | no [48] | no [37] | no [38] | yes | n/a [39] |
| DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`) | no [49] | n/a [50] | no [51] | no [51] | yes | n/a [52] |
| Qwen3.8-27B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507, LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, Qwen2.5-Coder-7B-Instruct, Kestrel-4B-Coder, on a Mac (`bloomery-serve-metal`) | yes | yes | yes | yes | yes | n/a [53] |
| Qwen4-35B-A3B, on a Mac (`bloomery-serve-metal`) | yes | yes | yes | yes | yes | n/a [53] |
| Inkling 2 Mini, on a Mac (`bloomery-serve-metal`) | yes | yes | yes | yes | yes | n/a [53] |

### Requests

| Model | Tool calls | Images |
|---|---|---|
| DeepSeek-V4.1-Flash (`--model ds41`) | yes | yes |
| Qwen3-30B-A3B-Instruct-2507 (`--model qwen3`) | yes | n/a [54] |
| Qwen3.8-27B, Ornith-1.5-122B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B (`--model qwen3`) | yes | yes |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next (`--model qwen38`) | yes | yes |
| GLM-5.3-Flash (`--model glm`) | yes | yes |
| MiMo-V2.6-Flash (`--model mimo2`) | yes | n/a [55] |
| Solar-Open2-250B (`--model solar2`) | yes | n/a [55] |
| MiniMax-M3.1-Flash, MiniMax-M3 (`--model minimaxm3`) | yes | n/a [55] |
| Nemotron 3 Nano 4B (`--model nemotron`) | yes | n/a [55] |
| Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B, Nemotron-Labs-Cascade-3-30B-A3B (`--model nemotron`) | yes | no [56] |
| EmbeddingGemma 2, EmbeddingGemma v1 (`--embd-model`) | n/a [17] | yes |
| Nemotron 3.5 Decision 8B (`--model decide`) | n/a [17] | n/a [57] |
| Raon-1-mini-preview (`--model raon1`) | yes | n/a [55] |
| Kimi K3.1 Pro, Kimi K3 (`--model kimik3`) | yes | n/a [55] |
| Muse Spark Open 816B-A42B (`--model musespark`) | yes | n/a [55] |
| K-EXAONE-2.0-750B-A37B, Flint (`--model flint`) | yes | n/a [55] |
| Mistral Large 4 (`--model mistrallarge4`) | yes | yes |
| Hy4-Flash (`--model hy4`) | yes | yes |
| ERNIE 5.5 Flash Preview (`--model ernie55`) | yes | n/a [55] |
| Mistral 5 Nano (`--model mistral5`) | yes | yes |
| Inkling 2 Small, Inkling 2 Mini (`--model inkling2`) | yes | yes |
| Amazon Ergo (`--model ergo`) | yes | n/a [55] |
| DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`) | yes | n/a [55] |
| Qwen3.8-27B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507, LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, Qwen2.5-Coder-7B-Instruct, Kestrel-4B-Coder, on a Mac (`bloomery-serve-metal`) | yes | no [58] |
| Qwen4-35B-A3B, on a Mac (`bloomery-serve-metal`) | yes | yes |
| Inkling 2 Mini, on a Mac (`bloomery-serve-metal`) | yes | yes |

### Multi-slot

| Model | Parallel slots | K/V share between slots |
|---|---|---|
| DeepSeek-V4.1-Flash (`--model ds41`) | yes | no [59] |
| Qwen3-30B-A3B-Instruct-2507 (`--model qwen3`) | yes | no [59] |
| Qwen3.8-27B, Ornith-1.5-122B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B (`--model qwen3`) | yes | no [59] |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next (`--model qwen38`) | yes | yes |
| GLM-5.3-Flash (`--model glm`) | yes | no [59] |
| MiMo-V2.6-Flash (`--model mimo2`) | yes | no [59] |
| Solar-Open2-250B (`--model solar2`) | no [60] | n/a [61] |
| MiniMax-M3.1-Flash, MiniMax-M3 (`--model minimaxm3`) | yes | no [59] |
| Nemotron 3 Nano 4B (`--model nemotron`) | no [62] | n/a [61] |
| Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B, Nemotron-Labs-Cascade-3-30B-A3B (`--model nemotron`) | no [62] | n/a [61] |
| EmbeddingGemma 2, EmbeddingGemma v1 (`--embd-model`) | n/a [17] | n/a [17] |
| Nemotron 3.5 Decision 8B (`--model decide`) | n/a [17] | n/a [17] |
| Raon-1-mini-preview (`--model raon1`) | no [63] | n/a [61] |
| Kimi K3.1 Pro, Kimi K3 (`--model kimik3`) | no [64] | n/a [61] |
| Muse Spark Open 816B-A42B (`--model musespark`) | no [65] | n/a [61] |
| K-EXAONE-2.0-750B-A37B, Flint (`--model flint`) | yes | no [59] |
| Mistral Large 4 (`--model mistrallarge4`) | yes | no [59] |
| Hy4-Flash (`--model hy4`) | yes | no [59] |
| ERNIE 5.5 Flash Preview (`--model ernie55`) | no [66] | n/a [61] |
| Mistral 5 Nano (`--model mistral5`) | no [67] | n/a [61] |
| Inkling 2 Small, Inkling 2 Mini (`--model inkling2`) | no [68] | n/a [61] |
| Amazon Ergo (`--model ergo`) | no [69] | n/a [61] |
| DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`) | no [70] | n/a [61] |
| Qwen3.8-27B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507, LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, Qwen2.5-Coder-7B-Instruct, Kestrel-4B-Coder, on a Mac (`bloomery-serve-metal`) | yes | no [71] |
| Qwen4-35B-A3B, on a Mac (`bloomery-serve-metal`) | yes | no [71] |
| Inkling 2 Mini, on a Mac (`bloomery-serve-metal`) | yes | no [71] |

Why a model holds one slot, as its own refusal says it:

- **Solar-Open2-250B (`--model solar2`)**: the body holds one sequence: gpu-solar2's open_placed_slots refuses slots above 1 (the program has no slots to add), and --parallel above 1 is refused by name
- **Nemotron 3 Nano 4B (`--model nemotron`)**: the body holds one sequence: its attention K/V planes of one context and its Mamba-2 scan state and conv ring have no slot rows, and --parallel above 1 is refused by name
- **Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B, Nemotron-Labs-Cascade-3-30B-A3B (`--model nemotron`)**: the body holds one sequence: its attention K/V planes of one context and its Mamba-2 scan state and conv ring have no slot rows, and --parallel above 1 is refused by name
- **Raon-1-mini-preview (`--model raon1`)**: the body holds one sequence: its latent layers' caches of one context and its RDA states and conv rings have no slot rows, and --parallel above 1 is refused by name
- **Kimi K3.1 Pro, Kimi K3 (`--model kimik3`)**: the body has no Slots impl (app::arch::kimi_k3 Sequences = SingleSequence), so the one-chain seat (hybrid.rs RESIDENT follows the body) refuses --parallel above 1 by name; the flint and hy4 bodies implement Slots and serve it
- **Muse Spark Open 816B-A42B (`--model musespark`)**: the body holds one sequence and the plan counts one slot's stores (a plane of positions a layer); --parallel above 1 is refused by name before any plan
- **ERNIE 5.5 Flash Preview (`--model ernie55`)**: the body has no Slots impl (app::arch::ernie55 Sequences = SingleSequence; its HCA and MLA state is one resident sequence's), so the one-chain seat (hybrid.rs RESIDENT follows the body) refuses --parallel above 1 by name; the flint and hy4 bodies implement Slots and serve it
- **Mistral 5 Nano (`--model mistral5`)**: the body has no Slots impl (app::arch::mistral5 Sequences = SingleSequence; its GDP and DSA state is one resident sequence's), so the one-chain seat refuses --parallel above 1 by name
- **Inkling 2 Small, Inkling 2 Mini (`--model inkling2`)**: the body holds one sequence (its visits' stores are one context's): Slots::new_seq refuses a second by name (gpu arch inkling2 seat.rs) and the seat refuses --parallel above 1 before any plan
- **Amazon Ergo (`--model ergo`)**: the body holds one sequence and the plan counts one slot's stores; --parallel above 1 is refused by name before any plan
- **DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`)**: the host target holds one sequence (host_seat.rs); --parallel above 1 is refused by name

The block draft (`BLOOMERY_DRAFT=dspark`) holds one sequence's window on its own card, so `--parallel` above 1 is refused by name while it runs (`draft_slots` in `serve_seats/served.rs`). The MTP and lookup drafts keep the slots. It holds for: DeepSeek-V4.1-Flash (`--model ds41`), Qwen3-30B-A3B-Instruct-2507 (`--model qwen3`), Qwen3.8-27B, Ornith-1.5-122B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B (`--model qwen3`), Qwen4-35B-A3B, Qwen3.8-Flash-Next (`--model qwen38`), Mistral Large 4 (`--model mistrallarge4`).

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

- **DeepSeek-V4.1-Flash (`--model ds41`)**, 3 missing: Checkpoints [33], K/V share between slots [59], K/V give-back [34]
- **Qwen3-30B-A3B-Instruct-2507 (`--model qwen3`)**, 8 missing: Expert stream [2], Residency [3], K/V floor [4], Prompt cache [35], Slot files [37], Cache files [38], K/V share between slots [59], Draft under sampling [5]
- **Qwen3.8-27B, Ornith-1.5-122B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B (`--model qwen3`)**, 5 missing: K/V floor [4], Prompt cache [35], Slot files [37], Cache files [38], K/V share between slots [59]
- **Qwen4-35B-A3B, Qwen3.8-Flash-Next (`--model qwen38`)**, 1 missing: K/V give-back [34]
- **GLM-5.3-Flash (`--model glm`)**, 8 missing: Expert stream [2], Prompt stream [6], Block draft [7], Lookup draft [8], K/V floor [4], Slot files [37], Cache files [38], K/V share between slots [59]
- **MiMo-V2.6-Flash (`--model mimo2`)**, 11 missing: NVMe tier [9], Expert stream [2], Prompt stream [6], Checkpoints [40], MTP draft [10], Block draft [7], Lookup draft [8], K/V floor [4], Slot files [37], Cache files [38], K/V share between slots [59]
- **Solar-Open2-250B (`--model solar2`)**, 9 missing: Expert stream [2], Prompt stream [6], Block draft [7], Lookup draft [8], Parallel slots [60], K/V floor [4], Prompt cache [41], Slot files [37], Cache files [38]
- **MiniMax-M3.1-Flash, MiniMax-M3 (`--model minimaxm3`)**, 6 missing: Block draft [7], Lookup draft [8], K/V floor [4], Slot files [37], Cache files [38], K/V share between slots [59]
- **Nemotron 3 Nano 4B (`--model nemotron`)**, 8 missing: Checkpoints [43], Block draft [7], Lookup draft [8], Parallel slots [62], Prompt cache [35], Slot files [37], Cache files [38], Prefix cut [44]
- **Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B, Nemotron-Labs-Cascade-3-30B-A3B (`--model nemotron`)**, 14 missing: Spark node [13], Expert stream [2], Residency [14], Prompt stream [6], Checkpoints [43], Block draft [7], Lookup draft [8], Parallel slots [62], K/V floor [4], Images [56], Prompt cache [35], Slot files [37], Cache files [38], Prefix cut [44]
- **EmbeddingGemma 2, EmbeddingGemma v1 (`--embd-model`)**: nothing missing.
- **Nemotron 3.5 Decision 8B (`--model decide`)**: nothing missing.
- **Raon-1-mini-preview (`--model raon1`)**, 5 missing: Lookup draft [8], Parallel slots [63], Prompt cache [35], Slot files [37], Cache files [38]
- **Kimi K3.1 Pro, Kimi K3 (`--model kimik3`)**, 9 missing: Expert stream [2], Prompt stream [6], Block draft [7], Lookup draft [8], Parallel slots [64], Prompt cache [41], Slot files [37], Cache files [38], K/V give-back [34]
- **Muse Spark Open 816B-A42B (`--model musespark`)**, 6 missing: Block draft [7], Lookup draft [8], Parallel slots [65], K/V floor [4], Slot files [37], Cache files [38]
- **K-EXAONE-2.0-750B-A37B, Flint (`--model flint`)**, 10 missing: Expert stream [2], Prompt stream [6], Checkpoints [46], Block draft [7], Lookup draft [8], K/V floor [4], Prompt cache [41], Slot files [37], Cache files [38], K/V share between slots [59]
- **Mistral Large 4 (`--model mistrallarge4`)**, 2 missing: K/V floor [4], K/V share between slots [59]
- **Hy4-Flash (`--model hy4`)**, 8 missing: Spark node [13], Block draft [7], Lookup draft [8], Prompt cache [41], Slot files [37], Cache files [38], K/V share between slots [59], K/V give-back [34]
- **ERNIE 5.5 Flash Preview (`--model ernie55`)**, 8 missing: Spark node [13], Block draft [7], Lookup draft [8], Parallel slots [66], K/V floor [4], Prompt cache [41], Slot files [37], Cache files [38]
- **Mistral 5 Nano (`--model mistral5`)**, 5 missing: Spark node [19], Lookup draft [22], Parallel slots [67], K/V floor [20], Draft under sampling [23]
- **Inkling 2 Small, Inkling 2 Mini (`--model inkling2`)**, 5 missing: Spark node [13], Parallel slots [68], Prompt cache [35], Slot files [37], Cache files [38]
- **Amazon Ergo (`--model ergo`)**, 12 missing: Spark node [13], Expert stream [2], Residency [24], Prompt stream [6], Checkpoints [48], Block draft [7], Lookup draft [8], Parallel slots [69], K/V floor [4], Prompt cache [35], Slot files [37], Cache files [38]
- **DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`)**, 6 missing: Block draft [7], Lookup draft [8], Parallel slots [70], Prompt cache [49], Slot files [51], Cache files [51]
- **Qwen3.8-27B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507, LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, Qwen2.5-Coder-7B-Instruct, Kestrel-4B-Coder, on a Mac (`bloomery-serve-metal`)**, 5 missing: Block draft [30], Context fit [29], Images [58], K/V share between slots [71], Draft under sampling [32]
- **Qwen4-35B-A3B, on a Mac (`bloomery-serve-metal`)**, 4 missing: Block draft [30], Context fit [29], K/V share between slots [71], Draft under sampling [32]
- **Inkling 2 Mini, on a Mac (`bloomery-serve-metal`)**, 4 missing: Block draft [30], Context fit [29], K/V share between slots [71], Draft under sampling [32]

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
15. an encoder: one pass a request, no token generated; a dense trunk: no routed experts, so no expert leaves the card
16. an encoder: one pass a request, no token generated: a request's text is one pass of at most the trained context
17. an encoder: one pass a request, no token generated
18. whole on the card: its plan keeps nothing on the host tier
19. no LegFamily: the tier card and the Spark node do not serve its experts (waived by lead 2026-12-19: 0.4.9 ships the family on one card with host experts; the Spark leg (a LegFamily for the MXFP4 experts) is its next step)
20. no K/V rooms (KvBytes::rooms is none): the plan holds every K/V byte at the context's cap and refuses BLOOMERY_KV_FLOOR by name (KvUnroomed) (waived by lead 2026-12-19: the DSA stores take every K/V byte at the context's cap (676 B a position a block, small beside the experts); rooms are not built)
21. no DSpark/DFlash draft model is published for this family
22. the seat does not take the lookup draft (BLOOMERY_DRAFT=lookup) (waived by lead 2026-12-19: the MTP draft (2 drafts a window) is the family's draft in 0.4.9; lookup beside it is not built)
23. the draft verifies greedy requests only: its drafts_sampled is false (serve_seats/mistral5.rs Drafts), so a request that samples takes the plain step (waived by lead 2026-12-19: 0.4.9 drafts greedy requests; a sampled verify (the rejection rule over the draft's probabilities) comes after)
24. the seat picks no residency (ergo.rs residency returns None)
25. no card: the host engine runs the whole model
26. the host cache grows as positions are fed: no context is fitted, the trained context bounds it
27. DeepSeek-V2 files carry no next-token layer
28. one pool of unified memory: every weight is resident, there is no host tier
29. unset, the cache holds at most 32768 rows; --ctx asks more, up to the trained context, fit to the device's free bytes
30. no block draft on Metal
31. not for Qwen2.5-Coder-7B-Instruct, LFM3-1.7B: `--draft lookup` is refused at open by name: the verify pass does not serve the file (Session::verify_serves in bloomery_serve_metal.rs open_lookup; Qwen2.5-Coder's biased projections have no M-row mat-vec, LFM3's sandwich residual no M-row join)
32. a request that samples reads the logits row, which leaves the draft off until the next reset (bloomery_serve_metal.rs)
33. keeps a prefix by its own rule (body/seq.rs keep_why) over its windowed and compressed rows, not the common Checkpoints
34. --kv-giveback reset is refused by name: the seat has no set_kv_giveback, so a reset leaves the pool as the sequence left it
35. the seat's snapshot is a refusal stub (NO_CACHE) and its parser refuses --cache-ram by name: it runs no prompt cache
36. attention only (every layer GQA over its own K/V, no window): a prefix is its K/V rows
37. no save_state or restore_state: a slot save or restore answers 501 (the Seat default refuses with Unsupported)
38. no read_saved: a cache file save or load answers 501 cache_unsupported (the Seat default refuses with Unsupported, and the seat names no cache identity)
39. no K/V room past a floor (ctx_floor is not attached): the cache stays at its fitted size, so no room is given back
40. sliding-window layers: a prefix is kept only through the live sequence (keep_query), no checkpoint
41. the one-chain seat's snapshot is the shared refusal stub (serve_seats/hybrid.rs no_cache) and its cache budget is 0: it runs no prompt cache
42. attention only (GQA, no window): a prefix is its K/V rows
43. Mamba-2 state: only the whole held sequence continues, no checkpoint of a prefix
44. Mamba-2 state cannot step back: the seat keeps a prefix only where the sequence stands (NO_STEP_BACK), so a request that diverges earlier resets
45. every layer's store is a plane of positions, the sliding layers too (the head-64 flash has no ring entry): a prefix is its K/V rows
46. windowed layers: a prefix is kept only through the live sequence (keep_query), no checkpoint
47. MLA with no window: a prefix is its K/V rows
48. sliding-window layers: only the live sequence is cut back (cut_keeps), no checkpoint and no prompt cache
49. the host seat runs no prompt cache: its snapshot is a refusal stub (NO_CACHE) and --cache-ram is refused by name
50. MLA latent K/V only, no window or recurrent state: a prefix is its K/V rows
51. the host seat takes no --slot-save-path: the start refuses it by name (it runs no prompt cache)
52. no card: the host engine holds no K/V room to give back
53. one pool of unified memory: no K/V room past a floor, so no room is given back
54. Qwen3-30B-A3B has no image input: the qwen3 seat refuses --mmproj for its files by name
55. no vision tower in crates/vision/src/arch reads this family's checkpoint
56. crates/vision reads the RADIO tower (nemotron_omni projector); the nemotron seat takes no --mmproj
57. the release reads text alone: its checkpoint holds no image encoder
58. --mmproj takes qwen4exp and inkling2 files only (metal/src/arch/mod.rs DEFAULT image: false)
59. no share_keep or share_prefix: a second slot with the same prefix prefills it again (the Seat default shares nothing between slots)
60. the body holds one sequence: gpu-solar2's open_placed_slots refuses slots above 1 (the program has no slots to add), and --parallel above 1 is refused by name
61. one sequence: there is no second slot to share with
62. the body holds one sequence: its attention K/V planes of one context and its Mamba-2 scan state and conv ring have no slot rows, and --parallel above 1 is refused by name
63. the body holds one sequence: its latent layers' caches of one context and its RDA states and conv rings have no slot rows, and --parallel above 1 is refused by name
64. the body has no Slots impl (app::arch::kimi_k3 Sequences = SingleSequence), so the one-chain seat (hybrid.rs RESIDENT follows the body) refuses --parallel above 1 by name; the flint and hy4 bodies implement Slots and serve it
65. the body holds one sequence and the plan counts one slot's stores (a plane of positions a layer); --parallel above 1 is refused by name before any plan
66. the body has no Slots impl (app::arch::ernie55 Sequences = SingleSequence; its HCA and MLA state is one resident sequence's), so the one-chain seat (hybrid.rs RESIDENT follows the body) refuses --parallel above 1 by name; the flint and hy4 bodies implement Slots and serve it
67. the body has no Slots impl (app::arch::mistral5 Sequences = SingleSequence; its GDP and DSA state is one resident sequence's), so the one-chain seat refuses --parallel above 1 by name (waived by lead 2026-12-19: one resident GDP + DSA sequence in 0.4.9; slots need a per-sequence store, after the release)
68. the body holds one sequence (its visits' stores are one context's): Slots::new_seq refuses a second by name (gpu arch inkling2 seat.rs) and the seat refuses --parallel above 1 before any plan
69. the body holds one sequence and the plan counts one slot's stores; --parallel above 1 is refused by name before any plan
70. the host target holds one sequence (host_seat.rs); --parallel above 1 is refused by name
71. the Mac server's slots take one session in turns (serve::SwapEngine): only one slot's sequence is in the session at a time, so there are no two resident sequences to share K/V rows between
