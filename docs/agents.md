# Starting bloomery from an agent

For a program or an agent that starts `bloomery-serve` and then calls its API. stdout is machine-readable: JSON,
one object a line. stderr is text for people; do not parse it. On a Mac the server is `bloomery-serve-metal`, which
speaks the same contract with a table of its own: read [On a Mac](#on-a-mac) for what differs. To run a coding agent on the model you started, read
[Which coding agent](#which-coding-agent).

## Which coding agent

The server this page starts can run one. The agents differ most in the size of their first request: 6,181 bytes for
pi 0.86.1, 68,225 for Claude Code 2.1.314. On a slow machine that first prompt pass is the wait a user notices. The
survey behind this table, each agent's request and how it was captured, is
[`research/coding-agents.md`](research/coding-agents.md).

| Machine or model | Agent | Why |
|---|---|---|
| A slow machine (a Mac) | [`pi`](pi.md) | the smallest first request of the survey: 2,261 ids in 5.3 s on an M1 Pro with Qwen3-Coder-30B-A3B, against Claude Code's 17,410 ids in 91.7 s (measured) |
| DeepSeek-V4.1-Flash | [`dsh`](dsh.md) | DeepSeek's own harness; the second smallest first request (~6,600 ids [derived]); its web UI shows the work as it happens |
| A fast card set, a demo | [Claude Code](claude-code.md) or OpenCode | many tools and long prompts (~19,300 and ~18,600 ids [derived]) that a fast prompt pass absorbs; Claude Code needs the release after 0.3.11 on a Qwen3.6 or Qwen3.8 model |
| The Codex CLI | Codex, on the release after 0.3.11 | 0.3.11 refuses its `namespace` tool on the first request; ~10,800 ids [derived] |

Pin the agent's version for a demo or a script: agents change their request between patch releases, and Claude Code's
change from 2.1.312 to 2.1.314 alone broke a rehearsed session. The setup pages: [`pi.md`](pi.md),
[`dsh.md`](dsh.md), [`claude-code.md`](claude-code.md).

## Rules

1. Start with no `--place`, `--ctx-size` or `--parallel` and no `BLOOMERY_*` variable. The server picks the cards,
   the split and the context itself. Set them only when the user asks.
2. A first start downloads the model. `download` (bytes) in the pick says how much; ask the user first when it is
   large. `--dry-run` downloads nothing.
3. A gated repo needs `HF_TOKEN` in the environment.
4. The exit status is the class of refusal, and the `error` event says what to run instead (`next`).

## On a Mac

Apple Silicon runs `bloomery-serve-metal` ([`mac.md`](mac.md)). It speaks the contract below (`--recommend --json`,
`--model NAME`, `--dry-run`, the `pick`, `bound`, `ready` and `error` events, the `/health` phases and the exit
codes), and differs in these:

- The models are the rows of [mac.md's table](mac.md#which-files-run): MLX folders and GGUF files of the Qwen, LFM,
  Inkling and Ornith families. A row that is "runs, unverified" starts only when named (`--model NAME:VARIANT`).
- There is no placement. The model sits in the Mac's unified memory, in one session (`--parallel N` shares it between N
  slots in turns, see [mac.md](mac.md#what-it-does-and-does-not-do-yet)): `place` is `unified`, `slots` 1 in a pick (the
  `ready` event's `slots` is the `--parallel` count) and `paged` 0, and `machine.class` is `apple` with one `cards` entry (`cc` is `null`). Its `free` is the GPU working set
  less what the process holds, capped by the host's available memory, and a row is judged against it.
- Available memory has one definition: the host's free and inactive pages, as its statistics count them. The cap in
  `cards[].free` and `machine.host.room` are the same reading. A reading that fails ends the command with exit 1
  (`refused`) and a message that says the host's available memory could not be read; `no-device` means no Metal
  device, never this.
- `fit` is `planned`: every row is judged by the plan that reads its file's header, so `ctx` is a number. A row
  the cache holds whole is planned from its own file. Any other row is planned from a header-only copy read by range
  from the hub (a few MB a file, in `$BLOOMERY_CACHE/headers`; nothing of the model is downloaded), so the plan is the
  one the start runs and its refusal comes before any download. The rows follow `main`, which is not a commit, so the
  headers are read again on every pick: six rows took 32 s and left 88 MiB in `headers` (an Apple M4 Pro with 48 GB
  on a home connection, 2026-12-01). A row is read only while no better-ranked row holds.
- One row has no header plan: Inkling 2 Mini's folder holds each expert's global scale as a tensor, which a header-only
  copy has as zeros. While the cache lacks the folder, the pick decides it from the folder's whole-set bytes against the
  free bytes, no header read: `fit` is `estimate` and `ctx` is `null`, and a Mac with less free than the folder is
  `no-fit` (80) by its bytes. The start's own fit check of the downloaded folder is its plan, and it judges `--ctx`,
  `--draft` and the levers then, after the download. Once the cache holds the folder whole, it is planned from the
  cache as any other row.
- A header the hub does not give (a failed read, a file whose header disagrees with its listed size) rejects its row as
  `plan:header`, and stderr names the file and the cause. When every row ends so, the pick ends 80 with the rows'
  `plan:header` in the message; read stderr for the cause.
- `--ctx N` is judged in the dry run and in the pick, as the start judges it, before any download (the estimate row
  excepted). A count past the
  file's training is `usage` (64) with `next` `["--ctx","LIMIT"]`; a count the Mac cannot hold is `no-fit` (80) with
  `next` `["--ctx","LARGEST"]`, the largest count that fits. The same holds for the other flags that can refuse a
  start: `--draft` on a family that has no draft is `usage`, `BLOOMERY_METAL_MX8` on a file of a family with no MXFP8
  coda is `lever` (78) and names the variable and its value, `BLOOMERY_MTP_WIDTH` with a bad value or beside no draft is
  `lever`, and a `--chat-template-file` or an `--mtp` sidecar that is not there is `no-model` (66). Each ends a dry run
  and a start alike, before the pick.
- A start by name follows `main` of each repo: there is no `--revision`, and the `start` of a dry run replays the row,
  not a commit.
- `--place` and `-ngl` are refused: exit 64 and an `error` event whose `next` is `["--help"]`.
- An offline start (`HF_HUB_OFFLINE=1`) with a folder row the cache holds in part is `offline-uncached`, and a pick
  with no other row ends 74 (`network`), not 65.

The steps:

1. Install with `brew install midagedev/tap/bloomery`, or with the installer line in the README. If Homebrew stops
   with "Your Command Line Tools are too outdated", use the installer: it needs no build tools.
2. `bloomery-serve-metal --recommend --json` prints what this Mac serves. On a 32 GB Mac the coding pick is
   `qwen3-coder-30b-a3b-instruct`, 17.2 GB to download: ask the user before a download that large. On a Mac with
   less room (a 16 GB one, or a 48 GB one with other things open) the coding rows that hold are
   `qwen2.5-coder-7b-instruct` (4.3 GB) and `kestrel-4b-coder` (3.1 GB, a 2026-11 coder, Apache-2.0); each model's
   `pick` is what holds now and its `machine_pick` what the machine holds with nothing else open.
   `bloomery-serve-metal --model NAME --dry-run --json` checks one model and prints the `start` arguments.
3. Start it in the background with stdout to a file for the events and stderr to a file for people:

       bloomery-serve-metal --model qwen3-coder --port 0 > events.ndjson 2> serve.log &

   Read `events.ndjson` as in [section 3](#3-start): `bound` as soon as the port is up, `pick`, then `ready`. Until
   `ready`, `GET /health` answers 503 with the `phase` and the download's bytes, as in [section 3](#3-start). Requests
   sent before `ready` fail. If the process exits first, the last line is the `error` event, and its status is the
   class in the [exit codes](#exit-codes).
4. `--ctx` unset is the smaller of 32,768 and the model's own context, cut to what the Mac holds. Raise it only when
   the user asks, or when the client is Claude Code ([`claude-code.md`](claude-code.md)).
5. A file you already have starts with `-m PATH` or `--hf REPO[:QUANT]`. A `--model` value that is an existing path
   is refused with 64 and `next` `["-m", PATH]`.

A long request is not a stuck one: the server prints one stderr line when each request ends and a `generating` line
while a long one runs, so `serve.log` tells an agent it is still working.

## 1. What this machine serves

    bloomery-serve --recommend --json

One JSON object on stdout, exit 0, schema `bloomery.recommend/2`:

    {"schema":"bloomery.recommend/2","machine":{...},"disk":{"free":N,"volume":"..."},"models":[{"name":"...","seat":"...","pick":{...}|null,"machine_pick":{...}|null,"rejected":[...]}]}

`/2` adds keys to `/1` and changes none of the ones `/1` had; engines up to 0.4.5 print `/1`, and a client reads
`/1` as a document with no `machine_pick`, no `disk` and no `need`, `room`, `short` or `disk_short` in a pick.

`machine` names the build, the cards (`ordinal`, `name`, `cc`, `integrated`, `total`, `free`), the host room and the
cache directory with its free bytes. `disk` names the volume that holds the models (the cache directory) and the
bytes free on it, beside the memory totals, so a client can show both. Each model has two answers, because "fits this
machine" and "fits right now" are not the same question, and memory and disk are two verdicts:

- `pick`: the variant this machine runs fastest **in the room it has now** (`free`, less what other programs hold),
  or `null` when none holds now.
- `machine_pick`: the best verified variant that holds on **this machine with nothing else holding the room**: on a
  Mac the Metal working set (the `total` the machine object prints); on a CUDA seat each card's total memory and the
  host's total memory (or the smallest cgroup `memory.max`). `null` when no verified variant fits even the empty
  machine. When `pick` is not `null`, `machine_pick` is the same variant or a better-ranked one, never a smaller model.

Memory and disk are two verdicts, and a start takes what can start. Among the variants that hold, `pick` is the best
one the models volume can take; a better-ranked variant that holds and lacks the volume is in `rejected` as
`disk-short` with its `disk_short` bytes, and `machine_pick` follows the same rule. Where no variant fits the volume,
`pick` and `machine_pick` are the best by memory, each says the bytes the volume lacks in `disk_short`, and `rejected`
holds no `disk-short`: a dry run prints that pick with no `start` and exits 82, and a start refuses with `disk-short`
(82), naming the bytes to free and the volume. No flag moves the models directory, so the refusal's `next` is empty;
`BLOOMERY_CACHE` moves the cache before the start.

`disk.volume` is the models directory a start fills. A directory that does not exist yet is named as it will be made,
and `disk.free` is its nearest existing ancestor's volume. A directory that is a link to nothing, or whose volume
cannot be read, is a refusal by name (`refused`, 1), never the parent volume's free bytes under the link's name.
`disk_short` counts only what a download will write again: the bytes of a file already on the volume (a verified file,
a shorter file the fetch resumes from its end, a `.part` its record says was received) are held, so `disk_short` can be
less than `download` less `disk.free`.

A `pick` is:

| Field | Meaning |
|---|---|
| `variant` | the catalog variant; `--model NAME:VARIANT` starts it |
| `source` | the `--hf REPO:QUANT` the start downloads |
| `download` | bytes of the files the cache holds no verified copy of; 0 when the file is cached. A file or `.part` already on the volume is resumed, so the download writes less than this |
| `cached` | a verified copy is in the cache |
| `place` | the placement the plan chose |
| `ctx`, `slots` | context per slot and slot count the plan reads at the pick; a start with no `--ctx` cuts the context again at its own reading of the free bytes, so the `ready` event's `ctx` is the one served |
| `paged` | weight bytes paged from NVMe; 0 when the cards and host memory hold the model |
| `tiers` | where the plan puts the weights, as the plan event below says it; absent when the seat's plan states none |
| `fit` | `planned`: the server's own plan ran on the file's header; `estimate`: decided from file size alone |
| `need` | the bytes the plan of this pick takes in all: weights, context and what the plan reserves (on a CUDA seat the host's bytes and every card's together). Kept whenever the plan stated it, whatever the room now said. A `fit: estimate` row's `need` is a lower bound: the weights only |
| `room` | the one reading the judge compared a figure with: on a Mac the free bytes, less the bytes an `--mmproj` image tower takes first; on a CUDA seat the room of the one memory that refused (a card, or the host), and `null` where the plan holds (its plan spans the cards and the host, so no one reading is the room) or the refusal states none. Never `need`, and never computed from the other two |
| `short` | how far this variant is from starting now: 0 when it starts now (every `pick`); the bytes the memory that refused is short of its room, as a start's refusal states them; `null` where the refusal states no bytes |
| `disk_short` | the bytes the models volume lacks for what a download of this variant still has to write; `null` when the volume takes it or the file is cached |

A `machine_pick` has the same keys. Its `short` says how far it is from starting now: 0 means it starts now (this is the
`pick`), more means the room now lacks that many bytes.

`need`, `room` and `short` are each a count or `null` on their own, in a `pick` and in a `machine_pick`: a figure the plan
or its refusal did not state is `null`, never 0, and none is computed to make the others agree. On a machine with
several memories (a CUDA seat's cards and host) `need` less `room` is not `short`: `need` is the plan's total, and
`room` and `short` are the one memory that refused. The `error` event of a start that refuses for lack of room states
the figures of that memory (`need`, `room`, `short`, `ctx_fits`), so its `short` equals the document's, and its `room`
equals the document's where the document gives one. A client that ranks models by `machine_pick.need` reads `null` as
"size unknown", ranks it last and says so.

Read the two together. `pick` non-null: start it, unless its `disk_short` says the volume cannot take the download.
`pick` null and `machine_pick` non-null: the model fits this machine and not now; `short` bytes would have to be freed
(close programs, or on a CUDA seat stop the process that holds the card), and `plan:no-fit-now` below says it for the
row. Both null: no verified variant of this model runs here at all, and no `disk_short` is claimed.

`rejected` lists every other variant with one `why` word: `explicit-only` (Q8_0, Q6_K and Q5_K_M start only when
named), `unverified` (no gate runs the file; the row has `"verified":false`), `not-in-repo`, `offline-uncached`,
`disk-short` (it holds, the volume cannot take it, and another variant is picked that fits both; the row says
`"disk_short":BYTES` beside the word, the only word that does),
`needs-download` (the server plans this checkpoint folder only from its whole files, which the cache does
not hold: it cannot be planned before the download, so `--model NAME:VARIANT --dry-run` cannot either),
`plan:no-fit` (the plan refuses it **on this machine even empty**), `plan:no-fit-now` (it fits the machine and not the
room now: see `machine_pick`), `plan:CODE` (the plan refused it for another reason), `host` or `paged` (it holds, but a
lower-ranked variant holds faster), `ranked-below` (a better-ranked variant was picked, and this one would not hold
faster). A `ranked-below` variant may not have been planned: the pick does not read the file list or the header of a
variant that cannot beat the one it holds. To see whether it fits, plan it by name:
`bloomery-serve --model NAME:VARIANT --dry-run --json`. A `--dry-run` prints the same `pick`, `machine_pick` and
`need` figures as `--recommend` does for that model.

A worked example, this section's own run on a MacBook Pro (M4 Pro, 48 GB; `machine.cards[0].total` 40,200,896,512,
`free` 14,045,233,152; the models volume had 24,748,658,688 bytes free; `bloomery-serve-metal --recommend --json`,
2026-12-08, the models already on the disk, nothing loaded or downloaded). The bytes are the plan's and the live free
bytes, as the document printed them:

| Model | `pick` | `machine_pick` | `need` | `room` | `short` | `disk_short` | `rejected` |
|---|---|---|---:|---:|---:|---:|---|
| `lfm3-1.7b` | `mlx-4bit` | `mlx-4bit` | 2,198,083,828 | 14,045,233,152 | 0 | `null` | |
| `qwen3-30b-a3b-instruct-2507` | `null` | `mlx-4bit` | 20,771,655,428 | 14,045,233,152 | 6,726,422,276 | `null` | `mlx-4bit: plan:no-fit-now`, `Q4_K_M: unverified` |
| `qwen3-coder-30b-a3b-instruct` | `null` | `mlx-4bit` | 20,771,655,428 | 14,045,233,152 | 6,726,422,276 | `null` | `mlx-4bit: plan:no-fit-now` |
| `qwen3.8-27b` | `null` | `mlx-4bit` | 21,817,574,836 | 14,045,233,152 | 7,772,341,684 | `null` | `mlx-4bit: plan:no-fit-now` |
| `inkling-2-mini` | `null` | `mlx-4bit` | 17,334,678,817 | 14,045,233,152 | 3,289,445,665 | `null` | `mlx-4bit: plan:no-fit-now` |
| `qwen3.6-35b-a3b` | `null` | `mlx-4bit` | 22,336,444,012 | 14,045,233,152 | 8,291,210,860 | `null` | `mlx-4bit: plan:no-fit-now`, GGUF rows `unverified` |

Five models fit this Mac and are 3.3 to 8.3 GB short of the room now; `plan:no-fit` would say they do not fit it even
empty. The same binary with the models on a volume of 18,974,498,816 free bytes (a disk image, 2026-12-08) changes one
row: `qwen3.6-35b-a3b` keeps `pick` `null` and `machine_pick` `mlx-4bit` and gains `disk_short` 1,454,668,153, its
20,429,166,969-byte `download` less the free bytes; no row says `disk-short`, since no other variant holds. A start of
a pick whose file the volume cannot take ends 82: `lfm3-1.7b --dry-run --json` on a volume of 608,067,584 free bytes
printed its pick with `disk_short` 382,991,981 (its `download` is 991,059,565), no `start`, and exited 82 with an `error`
event whose `next` is `[]`. With a `.part` of 900,000,000 bytes of its `model.safetensors` in that cache (a sparse file
standing in for an interrupted download) the same run printed `disk_short` `null`, a `start`, and exited 0: the fetch
writes the 91,059,565 bytes left [derived], which the volume takes.

The models are picked side by side, so the document comes when the slowest model is decided. To show rows as they are
decided, ask for the stream:

    bloomery-serve --recommend --events

Lines of `bloomery.event/1` on stdout, one JSON object each, flushed as it is printed. The first is the machine, printed
before the server asks the hub anything; then one `model` line a row as its pick is decided (the order they are
decided, not the catalog's); the last is `done`:

    {"schema":"bloomery.event/1","event":"machine","machine":{...},"disk":{"free":N,"volume":"..."},"models":N}
    {"schema":"bloomery.event/1","event":"model","model":{"name":"...","seat":"...","pick":{...}|null,"machine_pick":{...}|null,"rejected":[...]}}
    {"schema":"bloomery.event/1","event":"done"}

`machine` and `disk` are the objects of the document, `models` the number of `model` lines to come (every catalog row
gets one), and each `model` is the entry `models[]` of the document holds for it, unchanged. A refusal ends the stream
with the `error` event of every start and its status, and no `done`. `--events` takes `--recommend` and not `--json`
(64 otherwise); a server that does not know it refuses it as a usage error, which tells a client to fall back to
`--recommend --json`.

The first pick of a model reads each planned file's header from the hub (a few MB a file; a checkpoint folder also
reads its tokenizer and index files, up to tens of MB) and keeps it in `$BLOOMERY_CACHE/headers`, so the same pick
again reads none. A listing of a repo at a pinned commit never changes, so `--recommend` and `--dry-run` keep it in
`$BLOOMERY_CACHE/listings` and read it from there, also when the hub cannot be reached; a start that downloads lists
live, and a start whose files the cache holds whole by a listing it kept asks the hub nothing of them (section 3; the
prompt config of an `--embd-model --hf REPO` is listed live). Set `BLOOMERY_META_CACHE=DIR` to keep both folders (`headers/`, `listings/`) in DIR instead of the cache: a
folder that holds the models can then change without the next `--recommend` reading every header again.
Every hub call has a time limit (30 s and a second for each 256 KiB it reads), so a hub that stalls is a named refusal,
not a wait.

The rows are picked in parallel: each model's rows in rank order, up to `BLOOMERY_PICK_JOBS` plan children at once
(unset: a quarter of the physical cores, 1 to 8; 1 runs them one after another). Each child is handed the cards the server read once (with what each card has free once a process holds it, which is
what a plan that holds its card reads) and the host room, so the children do not count each other's contexts or
memory, and the picks do not depend on the number of children. A row the room now refuses for lack of room is asked
once more, in a child handed the same cards with their whole memory free and the host's whole memory
(`machine_pick`); a row that holds now at the cards' tier is not asked again. The server's own `--plan --json` children are the same program as a start's plan.

On one RTX 5090 (Windows 11, 2026-12-01) `--recommend --json` took 2.0 s with the cache warm and 6.5 s on a new cache
folder, and the `machine` line of `--events` came 0.14 s after the start. The first run of a new build also waits for
the driver to compile the GPU code for the card once (tens of seconds); give the first call a timeout of a minute.

## 2. Check one start

    bloomery-serve --model NAME[:VARIANT] --dry-run --json

Picks and plans, downloads nothing. The same `machine` and `disk` blocks, one `models` entry with every candidate, and
`"start":["--model","NAME:VARIANT",...]`, the arguments a real start would run: the same row at the same pinned
revision, so the start replays the pick. `NAME` is a catalog name (`qwen3.8-flash-next`), an alias or a seat word
(`qwen38`), in any case. The exit is the one a real start would end with:

| The document | `start` | Exit | Then |
|---|---|---|---|
| a `pick` the volume can take | present | 0 | start it |
| a `pick` whose `disk_short` is a count: no variant that holds fits the volume | absent | 82 `disk-short`, an `error` event after the document | free the bytes the message names, or set `BLOOMERY_CACHE` |
| `pick` `null` | absent | the refusal's code (`no-fit` 80 and the others), an `error` event after the document | `machine_pick` and `rejected` say why; the `error` event's `next`, where it has one, fixes it |

## 3. Start

    bloomery-serve --model NAME[:VARIANT] --port 0 > events.ndjson 2> serve.log &

Read stdout line by line. Every line has `"schema":"bloomery.event/1"`; refuse a schema you do not know.

| Event line | When |
|---|---|
| `{"event":"pick",...}` | a start by name chose a file: the pick block above |
| `{"event":"bound","url":"http://H:P","phase":"loading"}` | the port is bound and answers 503 `loading` |
| `{"event":"plan","place":"a","tiers":[...]}` | once, after the plan and before `ready`: where the load puts the weights (below); a seat whose plan states no tiers prints none |
| `{"event":"ready","url":"http://H:P","model":...,"ctx":...,"slots":...,"place":...,"host_resident_pct":...}` | requests are served: send them now; `model` is the name the server answers to, and `/v1/models` lists it; `host_resident_pct` is the share of the host tier's part of the model the page cache held once the cards were loaded, in whole percent (`null` with no host tier, or where the server cannot tell) |
| `{"event":"error","exit":N,"code":"...","message":"...","hint":"...","next":[[...]],"need":N,"room":N,"short":N,"ctx_fits":N}` | before every non-zero exit; the last four keys only for a `no-fit` that is a lack of room, one refusal's figures (below), and `ctx_fits` only where a smaller context holds |
| `{"event":"cache_restored","ok":true,"found":true,"entries":N,"tokens":T,"bytes":B,"age_s":S,"ms":M}` | with `--slot-save-path`, before `ready`: the cache the last stop kept is back, and how many seconds ago the file was written (`found:false` when there is no file yet; `ok:false` with `code` and `message` when the file was refused or could not be looked for, and the cache starts empty) |
| `{"event":"cache_kept","ok":true,"file":"restart-ID.bcache","entries":N,"tokens":T,"bytes":B,"file_bytes":F,"ms":M,"replaced":[...],"renamed":[...],"left_out":[...]}` | once at an orderly stop with `--slot-save-path`, before `stopped`: what was written, what a slot's later state replaced, what was kept under a new name, what did not fit `--cache-ram` (`ok:false` with `code` and `message` when nothing was kept and why: `engine_busy` for a stop that came inside a long engine call, `save_timeout` for a save past its 60 s bound; the file of the stop before stays) |
| `{"event":"stopped","cause":"...","exit":N}` | the server ended, or a stop request ended its start |

A start by name whose target asks one row (`--model NAME:VARIANT`, or a name with one automatic row) runs no plan child
when the cache holds that row's whole set, each file with its `.verified` marker, by the listing kept at the row's pinned
commit: it reads no card census and asks the hub nothing of the row's files (an `--embd-model --hf REPO` still lists
REPO live for its prompt config), and the seat's own plan is the plan. The `pick` event is then
said where the seat has made that plan, with that plan's `place`, `ctx`, `slots`, `paged`, `fit` and `tiers`, before the
`"event":"plan"` line; every other start (several rows to rank, a file still to download, no kept listing, a branch as
`--revision`, `--dry-run`, `--recommend`) picks as before and says `pick` after its plan children. A plan that refuses
the row ends the start with the refusal and `error` event the plan child's refusal would have given; an error that is
not the plan's (a file beside the row that fails to download, a path that cannot be read) ends it as it would without
a pick, with its own exit code and no `pick` event.

**Wait for the `ready` line, or for `GET /health` to answer 200.** Not before. `cause` is `signal` (SIGINT or SIGTERM,
exit 0: the orderly stop, or a start stopped before `ready`), `shutdown` (`POST /shutdown`, exit 0, before `ready` or
after), `engine` (exit 70) or `listener`.

Until `ready`, every route answers 503 but `POST /shutdown`, which ends the start under the rules it has after `ready`
(this machine alone, the API key where the server has one), and `GET /health` says where the start is:

    {"status":"loading","phase":"fetch"|"plan"|"load","bytes_done":N,"bytes_total":N,
     "error":{"code":503,"message":"Loading model","type":"unavailable_error"}}

`phase` is `fetch` (the download, with `bytes_done` of `bytes_total`), `plan` or `load`. A start reports them in the
order `plan` (the pick), `fetch` (0 of 0 when the files are cached), `plan` (the fit check of the resolved file) and
`load`, so `plan` comes twice. In `load`, `bytes_done` and
`bytes_total` are the loader's own count of the weights it uploads to the cards and of the pages the host tier reads
into memory (a count it keeps as each piece lands, not a clock's estimate), `bytes_done` never past `bytes_total`, and
`"step"` names what the load does now: `weights` (the upload and the host tier's read, which the bytes count), `kv` (the KV cache and the buffers beside it are allocated) or `graphs` (the
step's graphs are captured); an allocation has no progress, so `bytes_done` stays at `bytes_total` through `kv` and
`graphs`. The figures start from 0 when the phase becomes `load`. `bytes_total` is what the loads that began so far
place, so a model that loads in several rounds grows it once, and `step` returns to `weights`, as each round begins. A
load does not count the weights that stay on the NVMe tier, neither uploaded nor read in. After `ready`, `/health` is 200
`{"status":"ok","slots_idle":N,"slots_processing":M}` while a slot is free, and 200 `{"status":"no slot available",...}`
while a request holds every slot (503 under `/health?fail_on_no_slot`); both servers answer so.

The plan event names the tiers the load fills, each with the fields its plan states and no others (a field left out
is not stated, never 0):

    {"schema":"bloomery.event/1","event":"plan","place":"a","tiers":[
      {"tier":"card","device":"GPU0","bytes":N,"kv":N,"experts":N},
      {"tier":"host","bytes":N,"experts":N},{"tier":"nvme","bytes":N}]}

`card` is a stage card and `tier-card` an expert tier's, each with its `device` (the name `/props` gives it,
`engine.placement.devices[].device`), `bytes` (the weights the load places on it, the sum of that device's `classes`),
`kv` (its KV cache, which `/props` sums as `vram_kv_bytes`) and `experts` (routed experts it holds, summed over
layers). `host` is there when weights stay in host RAM (`bytes`: its routed experts and the token table a load that
places experts on the host reads in place; `experts` only when none of its experts lie on the NVMe tier, which the plan
counts together with the host's). A load that holds the whole model on the card uploads the token table with the rest
of the file, so the table is in the card tier's `bytes` (and in that device's `classes`, and in the loader's
`bytes_total`) and the event has no `host` tier. `nvme` is there when the host leg pages experts from
NVMe (`bytes` alone). A planned pick carries the same array as `tiers`.

A start by name serves under the catalog name it was asked by (`nemotron-3-nano-4b`, not the name the file states;
`--alias NAME` replaces it). A start with `-m PATH` or `--hf REPO` serves under the name its file states.

A catalog name is a start by name. A `--model` value that is an existing path is refused with 64 and a `next` that
names `-m`: a file you already have starts with `-m PATH` or `--hf REPO[:QUANT]`. The automatic pick never takes
Q8_0, Q6_K or Q5_K_M or a row with `"verified":false`; name one to start it (`--model NAME:Q8_0`).

Stop the server with SIGTERM to the pid you started, then wait for `stopped` and exit 0. `bloomery-serve` and
`bloomery-serve-metal` answer the stop from the moment the port is bound, just before `bound`: the handlers are armed
there, before the pick, the fetch, the plan and the load. A SIGTERM or SIGINT that reaches the start before its server
takes over, moments before `ready`, ends it at once: `stopped` (`cause` `signal`, exit 0) is the last line on stdout
and no `ready` comes before it. Nothing was served yet, so nothing is waited for, and a download it interrupts is left
as a killed process leaves it. From there on the request is the orderly stop, which waits for the answers in flight and, with `--slot-save-path`,
writes the cache for the next start first (`cache_kept`, at most 60 s; a second signal skips it; `--no-keep-cache` turns the keep off; a stop that cannot save says `cache not kept` in its stop line). A stop that comes while the start is reading the cache file back is
this orderly stop too, once the server has taken over: `ready` is not printed, and `cache_kept` and `stopped` follow. A
start that already printed its `error` event ends with that refusal and prints no `stopped`. Two signals sent back to
back can end the start with exit 1 and no event: the second ends the process at once, as it does after `ready`. Before
the port is bound (the arguments, the driver's check) a signal takes the default action.

`bloomery-serve-ds41` and `bloomery-serve-qwen38`, the binaries of one seat each, speak the same events and exit
codes. They bind their port once the model is loaded, so a signal before their `ready` takes the default action: no
`stopped`, and the signal's status. A start by name is `bloomery-serve`'s and `bloomery-serve-metal`'s.

## Exit codes

| Exit | Code | Meaning | Next |
|---|---|---|---|
| 0 | `ok` | Success, an orderly stop, a start stopped before `ready`, or a request that only prints. | - |
| 1 | `refused` | A refusal no other code names yet. | read the message |
| 64 | `usage` | A flag, a value, a name or a combination the server refuses; a model whose every row is unverified or explicit-only, started by its name alone. | run with --help; the message names the flag or value; for a model with no automatic row, `next` lists `--model NAME:VARIANT` for each row |
| 65 | `unsupported` | A model or file no seat of the server serves, among them an `--embd-model` file of an architecture no side seat serves; a start by name whose every row the seat's plan refuses as unsupported. | run with --recommend --json for what this machine serves |
| 66 | `no-model` | No model was named, or the one named is not there. | name a model with --model, -m or --hf; the message lists what exists |
| 69 | `no-device` | The machine lacks what the server needs: a driver, a card or a CPU feature. | the message names the driver, device or CPU feature that is missing |
| 70 | `engine` | The engine ended the run. | restart the server; the crash block names the failure |
| 74 | `network` | The hub could not be reached and no cached copy stands in. | check the connection, or set HF_HUB_OFFLINE=1 to start from a cached variant |
| 75 | `retry` | A refusal that clears by itself: the hub is busy, or the load was held back. | retry later |
| 77 | `denied` | The hub refused the credentials the request carried. | set HF_TOKEN and accept the repo's licence on its page |
| 78 | `lever` | A `BLOOMERY_*` value the server refuses. | the message names the lever and the kind of value it takes |
| 80 | `no-fit` | The model does not fit this machine as asked. | ask the --ctx-size `next` lists where it lists one (the largest that fits); else free the memory the message names, ask fewer slots, or the next smaller variant |
| 81 | `card-busy` | A fit refusal on a card another process holds. | retry when the process holding the card ends |
| 82 | `disk-short` | The cache's filesystem cannot take what the download of the variant picked still has to write, and no variant that holds fits it. A pick says it as `disk_short`; only a start, and a dry run after it prints the pick with no `start`, ends with it. `next` is empty: no flag moves the models directory, and the message names the bytes to free and the volume | free disk space, or set BLOOMERY_CACHE to a larger drive |
| 83 | `port-in-use` | The address the server was asked to listen on is taken. | use --port 0 or another port |

`no-fit` (80) is the plan's verdict on memory: it reads the free bytes and judges the load before the first allocation,
in the dry run, in the pick and, on a Mac, at the open itself. An allocation the driver then refuses on its own (a
card or the unified memory that filled after the plan read it) has no class of its own: the start ends `refused` (1)
with the driver's message. Both servers end so.

The `error` event's `next` is a list of argument lists, each runnable as it stands after `bloomery-serve`, for example
`["--model","qwen3.8-flash-next:UD-Q3_K_XL"]` for a `no-fit`.

A `no-fit` that is a lack of room (not an architecture the plan does not run) also says how much, in bytes, in the room
the start had now, all of one refusal: the row the room came nearest to holding, in the one memory that refused:
`need`, the bytes that plan takes of that memory; `room`, the room it was judged against (on a Mac with `--mmproj`, the
free bytes less the image tower's); `short`, `max(0, need - room)`; and, when a smaller context holds, `ctx_fits`: the
largest context at which this variant's plan holds in that room, in the unit of the flag its `next` offers
(`--ctx-size`, or `--slot-ctx` at a seat that counts a slot's share). `ctx_fits` is absent when no context at or above
the engine's floor holds. The keys come after `next`; `exit` and `code` are as before. The document's `short` is the
same figure, and its `room` is the same where it gives one; on a CUDA seat the document's `need` is the plan's total
and this event's `need` is the refusing memory's. A client that reads `short` knows whether to free memory
(`--recommend` says whether the model fits the machine at all) or to take the `ctx_fits` it was handed.

For the Mac of the example above, `bloomery-serve-metal --model qwen3-coder-30b-a3b-instruct --dry-run --json`
(2026-12-08, a later run, the free bytes move between runs) ends with the document and this event, the same `need`,
`room` and `short` its `machine_pick` printed, as one refusal's figures; no `ctx_fits`, since the weights alone are more
than the room:

    {"schema":"bloomery.event/1","event":"error","exit":80,"code":"no-fit","message":"...","hint":"...","next":[],"need":20771655428,"room":13878575104,"short":6893080324}

## Use the server

Take `url` from the `ready` event (`--port 0` gives a free port). OpenAI clients use `URL/v1` as the base URL. Claude
Code runs with `ANTHROPIC_BASE_URL=URL` ([`claude-code.md`](claude-code.md) has the full setup). The cache is `~/.cache/bloomery/hf` (under `%USERPROFILE%` on Windows); `BLOOMERY_CACHE` moves it, and
`HF_HUB_OFFLINE=1` starts from a cached variant. Every flag and the API: [`serving.md`](serving.md). What each model
needs: [`models.md`](models.md).
