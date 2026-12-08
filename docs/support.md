# Support table

What each model can do on each backend, and what it cannot do yet. This page is generated
from [`docs/support.tsv`](support.tsv), which `crates/placement/src/support.rs` writes: do
not edit it by hand. `python3 tools/support.py render` rewrites it, and `python3
tools/support.py check` fails when it is stale. `bloomery-serve --support` prints the same
table without reading a model.

24 rows, 528 cells: 228 yes, 141 n/a, 159 no.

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
| Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B (`--model nemotron`) | yes | yes | no [13] | no [2] | no [14] | no [6] | yes | no [4] | n/a [1] | no [7] | no [8] | n/a [11] |
| EmbeddingGemma 2, EmbeddingGemma v1 (`--embd-model`) | n/a [15] | n/a [12] | n/a [12] | n/a [12] | n/a [12] | n/a [12] | n/a [16] | n/a [17] | n/a [17] | n/a [17] | n/a [17] | n/a [17] |
| Raon-1-mini-preview (`--model raon1`) | n/a [18] | n/a [18] | n/a [18] | n/a [18] | n/a [18] | n/a [18] | yes | n/a [18] | n/a [1] | yes | no [8] | yes |
| Kimi K3.1 Pro, Kimi K3 (`--model kimik3`) | yes | yes | yes | no [2] | yes | no [6] | yes | yes | n/a [1] | no [7] | no [8] | n/a [11] |
| Muse Spark Open 816B-A42B (`--model musespark`) | yes | yes | yes | yes | yes | yes | yes | no [4] | n/a [1] | no [7] | no [8] | n/a [11] |
| K-EXAONE-2.0-750B-A37B, Flint (`--model flint`) | yes | yes | yes | no [2] | yes | no [6] | yes | no [4] | yes | no [7] | no [8] | yes |
| Mistral Large 4 (`--model mistrallarge4`) | yes | yes | yes | yes | yes | yes | yes | no [4] | n/a [1] | yes | yes | yes |
| Hy4-Flash (`--model hy4`) | yes | yes | no [13] | yes | yes | yes | yes | yes | n/a [1] | no [7] | no [8] | n/a [11] |
| ERNIE 5.5 Flash Preview (`--model ernie55`) | yes | yes | no [13] | yes | yes | yes | yes | no [4] | n/a [1] | no [7] | no [8] | n/a [11] |
| Inkling 2 Small, Inkling 2 Mini (`--model inkling2`) | yes | yes | no [13] | yes | yes | yes | yes | yes | n/a [1] | yes | yes | yes |
| Amazon Ergo (`--model ergo`) | yes | yes | no [13] | no [2] | no [19] | no [6] | yes | no [4] | n/a [1] | no [7] | no [8] | n/a [11] |
| DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`) | n/a [20] | n/a [20] | n/a [20] | n/a [20] | n/a [20] | n/a [20] | n/a [21] | n/a [20] | n/a [22] | no [7] | no [8] | n/a [11] |
| Qwen3.8-27B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507, LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, Qwen2.5-Coder-7B-Instruct, Kestrel-4B-Coder, on a Mac (`bloomery-serve-metal`) | n/a [23] | n/a [23] | n/a [23] | n/a [23] | n/a [23] | n/a [23] | no [24] | n/a [23] | yes | no [25] | yes [26] | no [27] |
| Qwen4-35B-A3B, on a Mac (`bloomery-serve-metal`) | n/a [23] | n/a [23] | n/a [23] | n/a [23] | n/a [23] | n/a [23] | no [24] | n/a [23] | no [28] | no [25] | no [29] | n/a [11] |
| Inkling 2 Mini, on a Mac (`bloomery-serve-metal`) | n/a [23] | n/a [23] | n/a [23] | n/a [23] | n/a [23] | n/a [23] | no [24] | n/a [23] | n/a [1] | no [25] | no [30] | n/a [11] |

### Cache and state

| Model | Prompt cache | Checkpoints | Slot files | Cache files | Prefix cut | K/V give-back |
|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash (`--model ds41`) | yes | no [31] | yes | yes | yes | no [32] |
| Qwen3-30B-A3B-Instruct-2507 (`--model qwen3`) | no [33] | n/a [34] | no [35] | no [36] | yes | n/a [37] |
| Qwen3.8-27B, Ornith-1.5-122B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B (`--model qwen3`) | no [33] | yes | no [35] | no [36] | yes | n/a [37] |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next (`--model qwen38`) | yes | yes | yes | yes | yes | no [32] |
| GLM-5.3-Flash (`--model glm`) | yes | yes | no [35] | no [36] | yes | n/a [37] |
| MiMo-V2.6-Flash (`--model mimo2`) | yes | no [38] | no [35] | no [36] | yes | n/a [37] |
| Solar-Open2-250B (`--model solar2`) | no [39] | yes | no [35] | no [36] | yes | n/a [37] |
| MiniMax-M3.1-Flash, MiniMax-M3 (`--model minimaxm3`) | yes | n/a [40] | no [35] | no [36] | yes | n/a [37] |
| Nemotron 3 Nano 4B (`--model nemotron`) | no [33] | no [41] | no [35] | no [36] | no [42] | n/a [37] |
| Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B (`--model nemotron`) | no [33] | no [41] | no [35] | no [36] | no [42] | n/a [37] |
| EmbeddingGemma 2, EmbeddingGemma v1 (`--embd-model`) | n/a [17] | n/a [17] | n/a [17] | n/a [17] | n/a [17] | n/a [17] |
| Raon-1-mini-preview (`--model raon1`) | no [33] | yes | no [35] | no [36] | yes | n/a [37] |
| Kimi K3.1 Pro, Kimi K3 (`--model kimik3`) | no [39] | yes | no [35] | no [36] | yes | no [32] |
| Muse Spark Open 816B-A42B (`--model musespark`) | yes | n/a [43] | no [35] | no [36] | yes | n/a [37] |
| K-EXAONE-2.0-750B-A37B, Flint (`--model flint`) | no [39] | no [44] | no [35] | no [36] | yes | n/a [37] |
| Mistral Large 4 (`--model mistrallarge4`) | yes | n/a [45] | yes | yes | yes | n/a [37] |
| Hy4-Flash (`--model hy4`) | no [39] | yes | no [35] | no [36] | yes | no [32] |
| ERNIE 5.5 Flash Preview (`--model ernie55`) | no [39] | yes | no [35] | no [36] | yes | n/a [37] |
| Inkling 2 Small, Inkling 2 Mini (`--model inkling2`) | no [33] | yes | no [35] | no [36] | yes | yes |
| Amazon Ergo (`--model ergo`) | no [33] | no [46] | no [35] | no [36] | yes | n/a [37] |
| DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`) | no [47] | n/a [48] | no [49] | no [49] | yes | n/a [50] |
| Qwen3.8-27B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507, LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, Qwen2.5-Coder-7B-Instruct, Kestrel-4B-Coder, on a Mac (`bloomery-serve-metal`) | yes | yes | yes | yes | yes | n/a [51] |
| Qwen4-35B-A3B, on a Mac (`bloomery-serve-metal`) | yes | yes | yes | yes | yes | n/a [51] |
| Inkling 2 Mini, on a Mac (`bloomery-serve-metal`) | yes | yes | yes | yes | yes | n/a [51] |

### Requests

| Model | Tool calls | Images |
|---|---|---|
| DeepSeek-V4.1-Flash (`--model ds41`) | yes | yes |
| Qwen3-30B-A3B-Instruct-2507 (`--model qwen3`) | yes | n/a [52] |
| Qwen3.8-27B, Ornith-1.5-122B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B (`--model qwen3`) | yes | yes |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next (`--model qwen38`) | yes | yes |
| GLM-5.3-Flash (`--model glm`) | yes | yes |
| MiMo-V2.6-Flash (`--model mimo2`) | yes | n/a [53] |
| Solar-Open2-250B (`--model solar2`) | yes | n/a [53] |
| MiniMax-M3.1-Flash, MiniMax-M3 (`--model minimaxm3`) | yes | n/a [53] |
| Nemotron 3 Nano 4B (`--model nemotron`) | yes | n/a [53] |
| Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B (`--model nemotron`) | yes | no [54] |
| EmbeddingGemma 2, EmbeddingGemma v1 (`--embd-model`) | n/a [17] | yes |
| Raon-1-mini-preview (`--model raon1`) | yes | n/a [53] |
| Kimi K3.1 Pro, Kimi K3 (`--model kimik3`) | yes | n/a [53] |
| Muse Spark Open 816B-A42B (`--model musespark`) | yes | n/a [53] |
| K-EXAONE-2.0-750B-A37B, Flint (`--model flint`) | yes | n/a [53] |
| Mistral Large 4 (`--model mistrallarge4`) | yes | yes |
| Hy4-Flash (`--model hy4`) | yes | yes |
| ERNIE 5.5 Flash Preview (`--model ernie55`) | yes | n/a [53] |
| Inkling 2 Small, Inkling 2 Mini (`--model inkling2`) | yes | yes |
| Amazon Ergo (`--model ergo`) | yes | n/a [53] |
| DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`) | yes | n/a [53] |
| Qwen3.8-27B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507, LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, Qwen2.5-Coder-7B-Instruct, Kestrel-4B-Coder, on a Mac (`bloomery-serve-metal`) | yes | no [55] |
| Qwen4-35B-A3B, on a Mac (`bloomery-serve-metal`) | yes | yes |
| Inkling 2 Mini, on a Mac (`bloomery-serve-metal`) | yes | no [56] |

### Multi-slot

| Model | Parallel slots | K/V share between slots |
|---|---|---|
| DeepSeek-V4.1-Flash (`--model ds41`) | yes | no [57] |
| Qwen3-30B-A3B-Instruct-2507 (`--model qwen3`) | yes | no [57] |
| Qwen3.8-27B, Ornith-1.5-122B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B (`--model qwen3`) | yes | no [57] |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next (`--model qwen38`) | yes | yes |
| GLM-5.3-Flash (`--model glm`) | yes | no [57] |
| MiMo-V2.6-Flash (`--model mimo2`) | yes | no [57] |
| Solar-Open2-250B (`--model solar2`) | no [58] | n/a [59] |
| MiniMax-M3.1-Flash, MiniMax-M3 (`--model minimaxm3`) | yes | no [57] |
| Nemotron 3 Nano 4B (`--model nemotron`) | no [60] | n/a [59] |
| Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B (`--model nemotron`) | no [60] | n/a [59] |
| EmbeddingGemma 2, EmbeddingGemma v1 (`--embd-model`) | n/a [17] | n/a [17] |
| Raon-1-mini-preview (`--model raon1`) | no [61] | n/a [59] |
| Kimi K3.1 Pro, Kimi K3 (`--model kimik3`) | no [62] | n/a [59] |
| Muse Spark Open 816B-A42B (`--model musespark`) | no [63] | n/a [59] |
| K-EXAONE-2.0-750B-A37B, Flint (`--model flint`) | yes | no [57] |
| Mistral Large 4 (`--model mistrallarge4`) | yes | no [57] |
| Hy4-Flash (`--model hy4`) | yes | no [57] |
| ERNIE 5.5 Flash Preview (`--model ernie55`) | no [64] | n/a [59] |
| Inkling 2 Small, Inkling 2 Mini (`--model inkling2`) | no [65] | n/a [59] |
| Amazon Ergo (`--model ergo`) | no [66] | n/a [59] |
| DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`) | no [67] | n/a [59] |
| Qwen3.8-27B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507, LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, Qwen2.5-Coder-7B-Instruct, Kestrel-4B-Coder, on a Mac (`bloomery-serve-metal`) | no [68] | n/a [69] |
| Qwen4-35B-A3B, on a Mac (`bloomery-serve-metal`) | no [68] | n/a [69] |
| Inkling 2 Mini, on a Mac (`bloomery-serve-metal`) | no [68] | n/a [69] |

Why a model holds one slot, as its own refusal says it:

- **Solar-Open2-250B (`--model solar2`)**: the body holds one sequence: gpu-solar2's open_placed_slots refuses slots above 1 (the program has no slots to add), and --parallel above 1 is refused by name
- **Nemotron 3 Nano 4B (`--model nemotron`)**: the body holds one sequence: its attention K/V planes of one context and its Mamba-2 scan state and conv ring have no slot rows, and --parallel above 1 is refused by name
- **Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B (`--model nemotron`)**: the body holds one sequence: its attention K/V planes of one context and its Mamba-2 scan state and conv ring have no slot rows, and --parallel above 1 is refused by name
- **Raon-1-mini-preview (`--model raon1`)**: the body holds one sequence: its latent layers' caches of one context and its RDA states and conv rings have no slot rows, and --parallel above 1 is refused by name
- **Kimi K3.1 Pro, Kimi K3 (`--model kimik3`)**: the body has no Slots impl (app::arch::kimi_k3 Sequences = SingleSequence), so the one-chain seat (hybrid.rs RESIDENT follows the body) refuses --parallel above 1 by name; the flint and hy4 bodies implement Slots and serve it
- **Muse Spark Open 816B-A42B (`--model musespark`)**: the body holds one sequence and the plan counts one slot's stores (a plane of positions a layer); --parallel above 1 is refused by name before any plan
- **ERNIE 5.5 Flash Preview (`--model ernie55`)**: the body has no Slots impl (app::arch::ernie55 Sequences = SingleSequence; its HCA and MLA state is one resident sequence's), so the one-chain seat (hybrid.rs RESIDENT follows the body) refuses --parallel above 1 by name; the flint and hy4 bodies implement Slots and serve it
- **Inkling 2 Small, Inkling 2 Mini (`--model inkling2`)**: the body holds one sequence (its visits' stores are one context's): Slots::new_seq refuses a second by name (gpu arch inkling2 seat.rs) and the seat refuses --parallel above 1 before any plan
- **Amazon Ergo (`--model ergo`)**: the body holds one sequence and the plan counts one slot's stores; --parallel above 1 is refused by name before any plan
- **DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`)**: the host target holds one sequence (host_seat.rs); --parallel above 1 is refused by name
- **Qwen3.8-27B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507, LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, Qwen2.5-Coder-7B-Instruct, Kestrel-4B-Coder, on a Mac (`bloomery-serve-metal`)**: the Mac server runs one slot over one pool of memory (the session holds one sequence): --parallel, --place and -ngl are refused with exit 64 (agent/flags.rs)
- **Qwen4-35B-A3B, on a Mac (`bloomery-serve-metal`)**: the Mac server runs one slot over one pool of memory (the session holds one sequence): --parallel, --place and -ngl are refused with exit 64 (agent/flags.rs)
- **Inkling 2 Mini, on a Mac (`bloomery-serve-metal`)**: the Mac server runs one slot over one pool of memory (the session holds one sequence): --parallel, --place and -ngl are refused with exit 64 (agent/flags.rs)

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

- **DeepSeek-V4.1-Flash (`--model ds41`)**, 3 missing: Checkpoints [31], K/V share between slots [57], K/V give-back [32]
- **Qwen3-30B-A3B-Instruct-2507 (`--model qwen3`)**, 8 missing: Expert stream [2], Residency [3], K/V floor [4], Prompt cache [33], Slot files [35], Cache files [36], K/V share between slots [57], Draft under sampling [5]
- **Qwen3.8-27B, Ornith-1.5-122B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B (`--model qwen3`)**, 5 missing: K/V floor [4], Prompt cache [33], Slot files [35], Cache files [36], K/V share between slots [57]
- **Qwen4-35B-A3B, Qwen3.8-Flash-Next (`--model qwen38`)**, 1 missing: K/V give-back [32]
- **GLM-5.3-Flash (`--model glm`)**, 8 missing: Expert stream [2], Prompt stream [6], Block draft [7], Lookup draft [8], K/V floor [4], Slot files [35], Cache files [36], K/V share between slots [57]
- **MiMo-V2.6-Flash (`--model mimo2`)**, 11 missing: NVMe tier [9], Expert stream [2], Prompt stream [6], Checkpoints [38], MTP draft [10], Block draft [7], Lookup draft [8], K/V floor [4], Slot files [35], Cache files [36], K/V share between slots [57]
- **Solar-Open2-250B (`--model solar2`)**, 9 missing: Expert stream [2], Prompt stream [6], Block draft [7], Lookup draft [8], Parallel slots [58], K/V floor [4], Prompt cache [39], Slot files [35], Cache files [36]
- **MiniMax-M3.1-Flash, MiniMax-M3 (`--model minimaxm3`)**, 6 missing: Block draft [7], Lookup draft [8], K/V floor [4], Slot files [35], Cache files [36], K/V share between slots [57]
- **Nemotron 3 Nano 4B (`--model nemotron`)**, 8 missing: Checkpoints [41], Block draft [7], Lookup draft [8], Parallel slots [60], Prompt cache [33], Slot files [35], Cache files [36], Prefix cut [42]
- **Nemotron-3.5-Lightning 30B-A3B, Nemotron 3.5 Bolt 74B-A9B (`--model nemotron`)**, 14 missing: Spark node [13], Expert stream [2], Residency [14], Prompt stream [6], Checkpoints [41], Block draft [7], Lookup draft [8], Parallel slots [60], K/V floor [4], Images [54], Prompt cache [33], Slot files [35], Cache files [36], Prefix cut [42]
- **EmbeddingGemma 2, EmbeddingGemma v1 (`--embd-model`)**: nothing missing.
- **Raon-1-mini-preview (`--model raon1`)**, 5 missing: Lookup draft [8], Parallel slots [61], Prompt cache [33], Slot files [35], Cache files [36]
- **Kimi K3.1 Pro, Kimi K3 (`--model kimik3`)**, 9 missing: Expert stream [2], Prompt stream [6], Block draft [7], Lookup draft [8], Parallel slots [62], Prompt cache [39], Slot files [35], Cache files [36], K/V give-back [32]
- **Muse Spark Open 816B-A42B (`--model musespark`)**, 6 missing: Block draft [7], Lookup draft [8], Parallel slots [63], K/V floor [4], Slot files [35], Cache files [36]
- **K-EXAONE-2.0-750B-A37B, Flint (`--model flint`)**, 10 missing: Expert stream [2], Prompt stream [6], Checkpoints [44], Block draft [7], Lookup draft [8], K/V floor [4], Prompt cache [39], Slot files [35], Cache files [36], K/V share between slots [57]
- **Mistral Large 4 (`--model mistrallarge4`)**, 2 missing: K/V floor [4], K/V share between slots [57]
- **Hy4-Flash (`--model hy4`)**, 8 missing: Spark node [13], Block draft [7], Lookup draft [8], Prompt cache [39], Slot files [35], Cache files [36], K/V share between slots [57], K/V give-back [32]
- **ERNIE 5.5 Flash Preview (`--model ernie55`)**, 8 missing: Spark node [13], Block draft [7], Lookup draft [8], Parallel slots [64], K/V floor [4], Prompt cache [39], Slot files [35], Cache files [36]
- **Inkling 2 Small, Inkling 2 Mini (`--model inkling2`)**, 5 missing: Spark node [13], Parallel slots [65], Prompt cache [33], Slot files [35], Cache files [36]
- **Amazon Ergo (`--model ergo`)**, 12 missing: Spark node [13], Expert stream [2], Residency [19], Prompt stream [6], Checkpoints [46], Block draft [7], Lookup draft [8], Parallel slots [66], K/V floor [4], Prompt cache [33], Slot files [35], Cache files [36]
- **DeepSeek-V2-Lite-Chat (and other DeepSeek-V2 files, on the CPU alone) (`--model host`)**, 6 missing: Block draft [7], Lookup draft [8], Parallel slots [67], Prompt cache [47], Slot files [49], Cache files [49]
- **Qwen3.8-27B, Ornith-1.5-35B-A3B, MiniCPM-V 4.7 35B-A3B, Sage-A1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507, LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, Qwen2.5-Coder-7B-Instruct, Kestrel-4B-Coder, on a Mac (`bloomery-serve-metal`)**, 5 missing: Block draft [25], Parallel slots [68], Context fit [24], Images [55], Draft under sampling [27]
- **Qwen4-35B-A3B, on a Mac (`bloomery-serve-metal`)**, 5 missing: MTP draft [28], Block draft [25], Lookup draft [29], Parallel slots [68], Context fit [24]
- **Inkling 2 Mini, on a Mac (`bloomery-serve-metal`)**, 5 missing: Block draft [25], Lookup draft [30], Parallel slots [68], Context fit [24], Images [56]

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
19. the seat picks no residency (ergo.rs residency returns None)
20. no card: the host engine runs the whole model
21. the host cache grows as positions are fed: no context is fitted, the trained context bounds it
22. DeepSeek-V2 files carry no next-token layer
23. one pool of unified memory: every weight is resident, there is no host tier
24. unset, the cache holds at most 32768 rows; --ctx asks more, up to the trained context, fit to the device's free bytes
25. no block draft on Metal
26. not for Qwen2.5-Coder-7B-Instruct, LFM3-1.7B: `--draft lookup` is refused at open by name: the verify pass does not serve the file (Session::verify_serves in bloomery_serve_metal.rs open_lookup; Qwen2.5-Coder's biased projections have no M-row mat-vec, LFM3's sandwich residual no M-row join)
27. a request that samples reads the logits row, which leaves the draft off until the next reset (bloomery_serve_metal.rs)
28. the file carries next-token layers; the Metal qwen4exp session takes no draft (metal/src/arch/mod.rs draft: false)
29. the Metal qwen4exp session takes no draft (draft: false)
30. the Metal inkling2 session takes no draft (metal/src/arch/mod.rs draft: false)
31. keeps a prefix by its own rule (body/seq.rs keep_why) over its windowed and compressed rows, not the common Checkpoints
32. --kv-giveback reset is refused by name: the seat has no set_kv_giveback, so a reset leaves the pool as the sequence left it
33. the seat's snapshot is a refusal stub (NO_CACHE) and its parser refuses --cache-ram by name: it runs no prompt cache
34. attention only (every layer GQA over its own K/V, no window): a prefix is its K/V rows
35. no save_state or restore_state: a slot save or restore answers 501 (the Seat default refuses with Unsupported)
36. no read_saved: a cache file save or load answers 501 cache_unsupported (the Seat default refuses with Unsupported, and the seat names no cache identity)
37. no K/V room past a floor (ctx_floor is not attached): the cache stays at its fitted size, so no room is given back
38. sliding-window layers: a prefix is kept only through the live sequence (keep_query), no checkpoint
39. the one-chain seat's snapshot is the shared refusal stub (serve_seats/hybrid.rs no_cache) and its cache budget is 0: it runs no prompt cache
40. attention only (GQA, no window): a prefix is its K/V rows
41. Mamba-2 state: only the whole held sequence continues, no checkpoint of a prefix
42. Mamba-2 state cannot step back: the seat keeps a prefix only where the sequence stands (NO_STEP_BACK), so a request that diverges earlier resets
43. every layer's store is a plane of positions, the sliding layers too (the head-64 flash has no ring entry): a prefix is its K/V rows
44. windowed layers: a prefix is kept only through the live sequence (keep_query), no checkpoint
45. MLA with no window: a prefix is its K/V rows
46. sliding-window layers: only the live sequence is cut back (cut_keeps), no checkpoint and no prompt cache
47. the host seat runs no prompt cache: its snapshot is a refusal stub (NO_CACHE) and --cache-ram is refused by name
48. MLA latent K/V only, no window or recurrent state: a prefix is its K/V rows
49. the host seat takes no --slot-save-path: the start refuses it by name (it runs no prompt cache)
50. no card: the host engine holds no K/V room to give back
51. one pool of unified memory: no K/V room past a floor, so no room is given back
52. Qwen3-30B-A3B has no image input: the qwen3 seat refuses --mmproj for its files by name
53. no vision tower in crates/vision/src/arch reads this family's checkpoint
54. crates/vision reads the RADIO tower (nemotron_omni projector); the nemotron seat takes no --mmproj
55. --mmproj takes qwen4exp files only (metal/src/arch/mod.rs DEFAULT image: false)
56. the Metal inkling2 session takes no --mmproj (metal/src/arch/mod.rs image: false)
57. no share_keep or share_prefix: a second slot with the same prefix prefills it again (the Seat default shares nothing between slots)
58. the body holds one sequence: gpu-solar2's open_placed_slots refuses slots above 1 (the program has no slots to add), and --parallel above 1 is refused by name
59. one sequence: there is no second slot to share with
60. the body holds one sequence: its attention K/V planes of one context and its Mamba-2 scan state and conv ring have no slot rows, and --parallel above 1 is refused by name
61. the body holds one sequence: its latent layers' caches of one context and its RDA states and conv rings have no slot rows, and --parallel above 1 is refused by name
62. the body has no Slots impl (app::arch::kimi_k3 Sequences = SingleSequence), so the one-chain seat (hybrid.rs RESIDENT follows the body) refuses --parallel above 1 by name; the flint and hy4 bodies implement Slots and serve it
63. the body holds one sequence and the plan counts one slot's stores (a plane of positions a layer); --parallel above 1 is refused by name before any plan
64. the body has no Slots impl (app::arch::ernie55 Sequences = SingleSequence; its HCA and MLA state is one resident sequence's), so the one-chain seat (hybrid.rs RESIDENT follows the body) refuses --parallel above 1 by name; the flint and hy4 bodies implement Slots and serve it
65. the body holds one sequence (its visits' stores are one context's): Slots::new_seq refuses a second by name (gpu arch inkling2 seat.rs) and the seat refuses --parallel above 1 before any plan
66. the body holds one sequence and the plan counts one slot's stores; --parallel above 1 is refused by name before any plan
67. the host target holds one sequence (host_seat.rs); --parallel above 1 is refused by name
68. the Mac server runs one slot over one pool of memory (the session holds one sequence): --parallel, --place and -ngl are refused with exit 64 (agent/flags.rs)
69. the Mac server runs one slot over one pool of memory: there is no second slot to share with
