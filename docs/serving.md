# Serving with bloomery-serve

This page is for someone who has installed bloomery and wants to run `bloomery-serve` as an HTTP server for a client
or an agent. Sections 1 to 8 are the path most readers follow: start a server, send it a request, size its slots and
context, and choose how it uses the cards and memory. Sections 9 to 12 are reference: what each seat (model family
engine) does differently, images and embeddings, the API field by field, and the limits. Install is in the
[README](../README.md#install), and an agent's way to start a model by name is [`agents.md`](agents.md).

`bloomery-serve` speaks llama-server's HTTP API and reads its flags, so an OpenAI, Anthropic or llama-server client
works unchanged. Where bloomery differs from llama-server, this page says so.

## 1. Start a server

Give the server a model and nothing else. Every flag has a default, and the start prints what it chose.

```sh
bloomery-serve --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M   # download from Hugging Face, then serve
bloomery-serve -m /path/to/model.gguf                                 # serve a file you have
bloomery-serve -m /path/to/Qwen3.8-Flash-Next-FP4-Local               # serve a checkpoint folder as downloaded
```

**The model.** `-m` (`--model-file`) names a GGUF file (its first shard for a split set) or a checkpoint folder.
`--hf <repo>[@<rev>][:<quant>]` downloads from Hugging Face into `~/.cache/bloomery/hf` (`BLOOMERY_CACHE` moves it):
`:<quant>` picks a quantization of a GGUF repo, and `@<rev>` a branch, tag or commit. The architecture in the file
picks the seat, the engine of that model family; the [README's Use table](../README.md#use) lists them. `--model
<seat>` names the seat yourself, and `bloomery-serve --model <seat> --help` prints the flags that seat takes.

**An Engram file of its own.** Some DeepSeek-V4.1 and Hy4.1-Flash sets keep the Engram tables (Hy4's n-gram table), which
the model looks rows up in as it runs, in a file beside the shards; ISTA-DASLab's GSQ-RCO builds of a model share one.
Download it with the shards and `-m` is enough:

```sh
bloomery-serve -m /models/v41/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf   # the tables lie beside it
bloomery-serve -m <first shard> --ple /data/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf    # the tables lie elsewhere
```

`--ple FILE`, llama.cpp's flag, names the file on both seats; `BLOOMERY_V41_ENGRAM` is the same setting as a variable for
V4.1, and naming two different files with them is refused, as is a path that is no file, before anything is downloaded.
With neither, the start takes the file the model's header names, or the one GGUF beside the first shard that holds the
model's tables. Two that fit, and none, are refused by name; the second says what to download. A file of another checkpoint, row count or row width is refused, and so is `--ple` for a model that holds its
own tables. The checkpoint is told by the names the two files state, a date such as 1214 among them, since the tables of
two checkpoints have one shape: where either file states no name, the file is taken. An `engram tables:` line names the file the start took. `--hf` downloads the shards and
not this file. The tables stay on the drive and their rows are read as they are needed, so put the file on an NVMe drive.

**What the start prints.** Before it listens, the start prints one line for each choice it made, on stderr: `plan`
(which cards hold which part of the model), `ctx` (the context and why), `parallel` (the slot count), `setup` (the
draft, slots and context of a Qwen3.8 load) and others named in later sections. Read these lines first when a start
does not do what you expected.

**When it is ready.** The server binds `127.0.0.1:8080` (`--host`, `--port`; `--port 0` takes a free port) before it
downloads or loads anything. Until the model is loaded, every request answers 503 `loading` with the phase (`fetch`,
`plan` or `load`), except this machine's `POST /shutdown`, which ends the start. `GET /health` answers 200 once the
server takes requests. The first start on a card also compiles the GPU code for it once, which takes tens of seconds;
the GB10 archive carries that code compiled already. The load's `bytes_done` of `bytes_total` counts both what goes
onto the cards and what the host tier reads into memory.
The `ready` event's `host_resident_pct` is how much of the host tier's share of the model the page cache held once the
cards were loaded, in whole percent: under 100, the machine does not hold it all and the first decode reads the rest
from disk. It is `null` with no host tier, and where the server cannot tell (a model file it neither owns nor may
write; the start says so on stderr).

**Check a start without loading.** `bloomery-serve --plan ...` prints the plan records for the same flags and exits
before any weight is read onto a card. It still needs the model file (`--hf` downloads it first), the driver and the
cards' free bytes, so run it on the machine that will serve.

**Stop it.** `Ctrl-C`, `SIGINT` or `SIGTERM` stops the server as llama-server's does (section 8.3).

## 2. Send a request

OpenAI clients take the base URL `http://localhost:8080/v1`. Claude Code and the Anthropic SDK take
`ANTHROPIC_BASE_URL=http://localhost:8080`.

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64}'
```

The server answers OpenAI's chat completions, completions and Responses APIs, Anthropic's Messages API and
llama-server's own routes (`/completion`, `/tokenize`, `/slots`, `/metrics`, `/props` and the rest). Section 11.1
lists every route.

**Sampling defaults.** Unset, a request samples at llama-server's defaults: `temperature` 0.8, `top_k` 40, `top_p`
0.95, `min_p` 0.05, `repeat_penalty` 1, `repeat_last_n` 64, no token limit but the context (`n_predict` -1) and
`cache_prompt` true, except where the model file names its own: a GGUF's `general.sampling.*` keys (`temp`, `top_k`,
`top_p`, `min_p`, `penalty_repeat`, `penalty_last_n`, `xtc_probability`, `xtc_threshold`, `mirostat`, `mirostat_tau`,
`mirostat_eta` and `sequence`, the chain's order as `;`-separated sampler names) are read once at the load and are the
defaults, as llama.cpp's `common_init_sampler_from_model` takes them. A Qwen file that carries `temp` 1.0, `top_k` 20
and `top_p` 0.95 samples at those with no field set. A field a request sets wins; a file's value
wins over llama-server's built-in one (request, then file, then built-in; the server takes no sampling flag). A greedy request stays
greedy: one whose `temperature` is 0 (set in the request, or the file's `temp` 0 with none set), and one whose program starts
at once (a forced tool call, a JSON `response_format`), which keeps `temperature` 0 over the file's, are sampled from
llama-server's built-in defaults, not the file's, so a file's `penalty_repeat`, `penalty_last_n`, XTC, `mirostat` and `sequence`
never turn it into a sampled request or take its jump arm from it (those apply to a request that samples); a request that sets
such a field itself still gets it. The load prints one line,
`sampling defaults: temperature=1 (file: general.sampling.temp), top_k=20 (file: ...), min_p=0.05 (built-in), ...`,
each default with where it came from (`file` or `built-in`), and `GET /props` states the same under
`sampling_defaults` (`value`, `from`, `key` for each) beside `default_generation_settings`. A key of a type it does not
take (a string for `temp`, a float for `top_k`), a value a request of that field would be refused (a `penalty_repeat`
that is not above 0, a `penalty_last_n` below -1, an XTC value outside 0..=1, a `mirostat` other than 0, 1 or 2) and a
`sequence` that names a sampler this server lacks end the start by name with the file's path, after the model has
loaded; llama.cpp keeps the built-in value there and skips an unknown sampler. A `penalty_last_n` of -1 is llama.cpp's
whole context: a penalty window over every id. The header is read from the model's path: a Qwen3.8 checkpoint folder
has none and starts at the built-in defaults. Send `"temperature": 0` for greedy output.

**Samplers.** Beyond temperature, top-k, top-p, min-p and the penalties, a request can turn on `typical_p`, `mirostat`
1 or 2 (with `mirostat_tau` and `mirostat_eta`), DRY (`dry_multiplier`, `dry_base`, `dry_allowed_length`,
`dry_penalty_last_n`, `dry_sequence_breakers`), XTC (`xtc_probability`, `xtc_threshold`), `top_n_sigma`, and dynamic
temperature (`dynatemp_range`, `dynatemp_exponent`). Each follows llama.cpp's formula and llama-server's clamps
(`mirostat` 0 to 2, `xtc_*` 0 to 1, a `dry_base` below 1 is 1.75). `penalize_nl` is not a field of current llama.cpp
(`server-task.cpp`, `common_params_sampling` and the server README at commit 610149b69 have no trace of it); it is
accepted for older clients. `false` exempts exactly one token id from the penalties, the vocabulary's newline: the id
the tokenizer gives the text `\n` when that is one token whose piece is the byte 0x0A, else the lowest id whose piece
is exactly that byte. A token that holds a newline among other characters (`\n\n`, `.\n`) is still penalised.
`samplers` is the order the chain runs in, as names, as aliases (`top-k`, `nucleus`, `temp`) or as the character string
(`"edskypmxt"`); unset it is llama-server's default order (`penalties`, `dry`, `top_n_sigma`, `top_k`, `typ_p`,
`top_p`, `min_p`, `xtc`, `temperature`), and a sampler the list leaves out does not run. llama-server runs every entry,
a repeated one again, so this server does too, up to 16 entries (the array's length, or the string's characters): more
is a 400, since the chain runs for every token on the engine thread and a list of 100 000 entries costs seconds per
token. `adaptive_p`, which SillyTavern's llama.cpp order ends with on every request, is accepted while
`adaptive_target` is negative or absent (llama.cpp's default is -1, SillyTavern sends -0.01): llama.cpp moves it to
the end of the chain, where it replaces the plain draw and samples the softmax unchanged, so it is dropped here and the
draw is the plain one; the `samplers` echoed in `generation_settings` then lacks it. An `adaptive_target` of 0 or more
with `adaptive_p` is a 400 (the sampler is not implemented). Mirostat replaces the chain and ignores the others, as in
llama.cpp. A request that sets none of these draws the ids it drew before they existed; with one on, the draw reads the
whole logits row (one row copy per token). A drafted request draws the same ids as an undrafted one of the same seed.
Four exceptions, where a text can part from the undrafted one, greedy ones too. DFlash 2 on Muse Glimmer 1.5 verifies its rows
together, and a sum over several rows rounds otherwise than a step's own (several busy slots of that model do the same without a
draft, section 3). A dense `qwen35` file (Qwen3.8-27B) that drafts two ids a round or more verifies its rows on BF16
tensor cores by default (`BLOOMERY_QWEN35_TILE`, section 9.3); `off` keeps the
plain text. The other two are on the Qwen3.8 seat. DFlash 2 on Qwen3.8 and
Qwen4-35B-A3B runs the prompt's last id as a step of its own, where the plain and the MTP loads read it with the rest of the prompt: that
row is rounded another way. And a Qwen4-35B-A3B GGUF that drafts by DFlash 2 runs its short passes' Q8_0 products over BF16 rows,
where the plain and the MTP loads run them over f32 rows (`BLOOMERY_QWEN38_NARROW`; the load prints `load dense=bf16` or `f32`): the rows a draft's
verify reads are bit for bit the steps' of the same load, not those of a load on the other arm. Naming one arm for both loads removes the
second difference.
`infill` in `samplers`, and `tfs_z` below 1 (llama.cpp removed tail-free sampling), are a 400.
DRY's `dry_sequence_breakers` are resolved against the vocabulary once per distinct list (the default list once per
server, the last four others kept), at most 131 072 (head, tail) pairs and 8 tails to one head; a list past either is
a 400 naming `dry_sequence_breakers`, since DRY tries every tail of a token's head at every position of its window on
every token.

**Unknown fields are ignored**, as in llama-server, but not in silence. A misspelled field is no error: `"temprature":
0` answers 200 and samples at the default temperature; the server's log gets one `warn` line the first time a process
sees each such top-level key (the key cut at 48 characters and escaped, at most 64 distinct keys, then one line saying
so), and the response carries nothing of it. The keys that are known (read, accepted, or refused below) are in
`crates/serve/src/fields.rs`. A field the server knows but cannot honor is a 400 that names it
(section 11.2). That includes the llama-server fields it has no code for, when they ask for something: `n_cmpl` other
than 1, `response_fields`, `lora`, `n_cache_reuse`, `t_max_predict_ms`, `grammar_lazy`, `grammar_triggers`, `n_indent`,
`thinking_forced_open`, `parse_tool_calls`, `image_data`, `n_keep`, `n_discard`, `min_keep` other than 0 or 1, `tfs_z`
below 1, `adaptive_target` of 0 or more, and an `id_slot` that picks a slot
(a server of one slot takes 0). A value that asks for nothing (`null`, `0`, `[]`, `false`, `tfs_z` 1 and the like) is
served, so a client that sends every default still works. The list is `crates/serve/src/fields.rs`.

**The model's name** in `/v1/models` and in every answer is `--alias`, else the GGUF's `general.name`, else the seat's
default (the mistral5 seat's is `mistral-5-nano` or `mistral-5-flash`, by the model's size). llama-server uses the file
name instead; this name stays the same when a file is renamed or split. A file whose `general.name` is a placeholder is
named with `--alias`. The qwen3 and decide seats refuse `--alias`.

## 3. Slots and context

A slot serves one request at a time. The server has one slot unless `--parallel N` asks for N, so a second request
waits for the first. Requests that wait queue up to `--queue-depth`, which defaults to 64 minus the slot count and
cannot be set higher.

| You want | Flags | What the server does |
|---|---|---|
| One request at a time, the longest context that fits | none | one slot at the model's limit, or the largest context under it whose plan holds |
| One request at a time, a set context | `--ctx-size C` | one slot of `C` positions |
| N requests at once, a set context each | `--parallel N --slot-ctx S` | N slots of `S` positions each |
| N requests at once sharing a set total | `--parallel N --ctx-size C` | N slots of `C / N` positions each, as llama-server's `-np N` without `-kvu` |
| As many requests as memory holds | `--parallel auto`, optionally `--slot-ctx S` | the most slots, up to 8, whose plan holds one request's context |

**The default context.** With no `--ctx-size`, each slot asks the model's trained limit. Where that plan does not fit
the card (or the host, or the unified pool of a DGX Spark), the slot takes the largest context under it whose plan
holds, a multiple of 1,024 down to 4,096. The `ctx` line names the rule: `set`, `target` or `fitted`. A context you
set is never cut: one that does not fit is refused by name, with the largest one that does.

**The K/V of the context (Qwen3.8).** The Qwen3.8 seat does not hold the whole context's K/V on the card up front: with the
levers unset it spreads its routed experts at a floor of 8,192 positions (`BLOOMERY_KV_FLOOR`; a context of 8,192 or fewer
has none) and backs a K/V page on the host once the card's free bytes would fall below the plan's margin
(`BLOOMERY_KV_HOST=spill`). The rest of the card holds experts, and a sequence that grows past the floor pays host
pages instead of an expert's room. `BLOOMERY_KV_HOST=experts` (opt-in) is `spill` with one step before the host: the
residency machine gives up card experts for the page, down to one in eight of a layer's, and only past that does a page
go to the host. The `elastic give-back site=fit` lines name what they gave. The experts have that room back at a reset
(a new conversation's, a `POST /cache/clear`'s) once the server has run 1,024 steps without needing it, which an
`elastic fill site=lent` line and a `kv_giveback reset` line with the phases of its wall say. None of it goes back
earlier, or while a request runs: the experts of a 2 MiB page gain a step some 0.24 us and bringing them back takes
0.26 ms [derived], so a return at every reset would cost more than it gains. A load whose experts
cannot make the room (another family, `BLOOMERY_RESIDENCY=off`, a card that shares the host's memory) refuses the word
by name. Measured with every prompt run as ubatches, as under `BLOOMERY_BULK_PROMPT=off`, on an RTX 5090
(Qwen3.8-Flash-Next at the GSQ-RCO IQ3_XXS file, `--ctx-size 131072`, two runs each), 38,987 ids read at 4,015-4,050
tok/s under `experts` and 730 under `spill`, 129,736 ids at 3,690-3,740 and 514, and the 384 tokens after them ran at
238-256 and 213 tok/s against 179-186 and 150. A prompt that reads whole layers (section 5) has the K/V that lies on the
host copied into room the card's experts lend for the call, under either word; the decode after it reads the host.
`BLOOMERY_KV_FLOOR=off` and `BLOOMERY_KV_HOST=off` give the plan of the whole context on the card's own memory;
`BLOOMERY_KV_HOST=all` (every plane page on the host) is opt-in. The `plan` line prints `kv_floor=` and `kv_host=`. Where the backing is `spill`, you set no cache format and the f16 cache would not stay
on the card for a whole slot, one `kv spill` line at the load says from about which position of a slot K/V pages go
to the host (`on_card_positions=`; past it a prompt long enough to pay for it reads them through a card copy,
`kv stage`, and the decode and shorter prompts read them on the host), the host bytes at the slot's context with that
copy's bytes counted (`host_bytes_at_ctx=`),
and whether `--cache-type-k q8_0` would keep the whole slot on the card (`q8_0=fits`) or up to which position
(`q8_0=spills at N`). The positions are read from the card's free bytes once the load has made its buffers
(`card_free=`), less what the draft's stores still take as the sequences grow (`draft_grow=`), the margin the K/V room
keeps and, with no residency machine, the pooled keys' growth to the context, at the bytes a position takes in each
format. The buffers the first prompt makes are not in that reading, so the real position is somewhat lower. The line
is not printed for a format you set, for `off` or `all`, or where f16 holds the whole slot.

**`--slot-ctx S`** names one request's context apart from the slot count: `--parallel 4 --slot-ctx 32768` is the same
load as `--parallel 4 --ctx-size 131072`. Alone it serves one slot of `S`. Beside `--ctx-size` it is refused, since
one names the total and the other a slot's share. Every seat that takes `--parallel` takes it.

**`--parallel auto`** counts the slots from memory on every seat that serves several slots: the most, up to 8, whose
plan holds one request's context. That context is `--slot-ctx` when set; unset, it is the context one slot takes with
no flags, when that is the model's limit. Where one slot already has to fit under the limit, auto serves one slot. The
placement and the draft are chosen at one slot first. `--parallel auto` beside `--ctx-size` is refused. The `parallel`
line names the count with `from=auto`. The default stays one slot; auto is never chosen for you.

Where the load chosen at one slot serves one sequence, auto serves one slot and says so: `from=route-trace` under
`BLOOMERY_ROUTE_TRACE` (qwen38, ds41), `from=dspark` under the DSpark draft (ds41, qwen3), and a `parallel auto
slots=1` line under the qwen3 seat's in-file MTP draft (`BLOOMERY_DRAFT=off` counts the slots) and beside an expert
tier card on the mimo2 seat.

**How slots share the card.** The slots are resident sequences inside one model, switched by pointer exchange, and
the plan counts every slot's cache, so their caches together never pass what it holds (`--park-ram` is refused). Each
round advances every busy slot by one token or one drafted pass. A seat runs a round in one of two shapes, and the
`parallel` line names it (`pass=one` or `pass=turns`); which seat does which is in section 9.1.

- **One pass.** The busy slots' rows run as one pass, which reads the weights once for the slots it holds. A pass holds
  eight rows on the qwen38 and qwen3 seats (a plain step is one row, a drafted window several), eight slots on the
  glimmer seat, four slots on the ling33 seat and two slots on the glm, ds41 and mimo2 seats. With more busy slots than
  a pass holds, a seat runs a round as several passes, and each pass reads the weights. On the glimmer seat a pass of
  several rows rounds otherwise than a step of one row, as its DFlash 2 draft's passes do. So a chat's text can part from
  the text it gets alone, greedy ones too. A chat that is the only busy one runs the step. `BLOOMERY_SLOT_ROWS=exact`
  computes each row as the step does, so every chat gets the text it gets alone, at a lower rate with several busy; the load line names the one that runs
  (`slot_rows=fast` or `exact`).
- **Turns.** All other generative CUDA seats that take several slots (`minimaxm3`, `mistrallarge4`, `hy4`, `flint`, `musespark`,
  `ergo`, `solar2`, `nemotron`, `raon1`, `kimik3`, `ernie55`, `mistral5`, `inkling2`) step their slots in turn, and so
  do the other seats in the cases section 9.1 names (the qwen38 seat under `--place bp`, for one): a round is one
  select and one step for each busy slot. The slots' combined rate is about one slot's. A second slot there lets a
  second request start without waiting for the first to end; it does not make the tokens come faster.

A placed load's plan counts every slot, so `--parallel 2` puts fewer experts on the card than `--parallel 1` (section 12
has one plan's counts). A load that holds every expert on the card plans the same experts at any slot count, and a slot
count it cannot hold is refused by the plan.

**A slot the card has no memory for (Qwen3.8 and Qwen4).** A slot's caches take card pages of 2 MiB as its sequence
grows. A load with every expert on the card has no expert to give up for one more page. Its K/V planes go on in host
memory (`BLOOMERY_KV_HOST=spill`), but the pooled keys of the selecting layers stay on the card. Where all the slots
grown to their context would ask for more pooled keys than the card has free after the load, the start prints a `setup
warning: the pooled keys of N slots ...` with the bytes asked, the bytes free and the shortfall.

When such a page cannot be had, only the request that needed it ends. Before a step, a drafted pass or a prompt call
runs, the server backs the pages of every slot in it. If one slot's cannot be backed, nothing of the call has run, and
the server looks for the memory before it ends a request, in this order:

1. Passes of several slots captured on their first use go back to the card. Until a slot is next emptied, a round whose
   pass the load did not capture runs without a capture: the same kernels and the same tokens, each launched by the host
   (about 5.5 ms more host work a round on Qwen4-35B, 1,381 launches at 4 µs [derived]). A round's first capture that
   finds no card memory is handled the same way. The log says so once.
2. Slots no request runs on give their pages back, as many as the call needs and the one used longest ago first, also
   with `--kv-giveback off`. A call that all of them together do not cover empties none, so a request that can never fit
   costs no other conversation its place; a prompt is counted to its end, also when it runs in parts. What the server
   cannot count, it counts as nothing given: a page that a running slot shares, and every page when the host has no
   memory left either. A slot that an action holds (a save, a restore, a fork) is left alone. The call is then made again.
   A prompt made again from an empty slot first takes the K/V pages its refused try had put in host memory back to the
   card, while no other slot has K/V in host memory; a slot that holds rows keeps them where they are. The call leaves the
   plan's margin and the room of every slot's pooled keys free, so where the idle slots gave less than that, the prompt's
   K/V planes go to host memory (below).
3. A drafted pass goes on one token at a time, if the card has a page for one row and not for the draft's window (the
   MTP and the lookup draft; a DFlash 2 draft has no such pass). The log names the slot and the reason. The lookup draft
   is back with the conversation's next request, the MTP draft where section 4 says it joins again.

**A prompt whose K/V planes would lie in host memory.** Nothing is refused then, but each of its rows reads the rows up
to its own, at most 2,048, of every selecting layer over PCIe: 42,001 ids of Qwen4-35B-A3B took 78.4 s beside an idle
conversation with 1,400 MiB of an RTX 5090 free, and 3.3 s with 3,000 MiB [measured]. So before a prompt runs (before
each part, where it runs in parts) the server counts the bytes it would read there, and what it would read with the idle
slots empty. Idle slots are emptied first where that saves the prompt more than 32 bytes read for each byte of their
conversations, the fewest that pay, one that holds nothing before the one used longest ago. The copy to the prompt cache
and back takes the time of about 18 [derived], so the prompt gains more than the move costs. A conversation of 42,000
positions leaves for a new prompt of about 1,750 ids or more whose planes would all be read in place, one of 120,000 for
about 3,000; for a later turn of a long conversation, whose rows all read 2,048, it is about 750 and 2,000 [derived]. A
shorter prompt, a step or a pass empties no slot, and a prompt in parts empties a slot once at most: a conversation that
comes back between two parts stays. What the prompt cache does not keep counts four times as much, since the next
request evaluates it again: a whole conversation where the cache is off or has no room for it beside the named caches,
and the rows past the named cache of one that started from it without `"keep": true`. A slot at work or held by an
action is never taken. The conversation that comes back takes the room the other one left, so its planes may then lie in
host memory: a step there takes about 1.9 ms more [derived]. Where a long prompt still reads its planes in place, the
slot's `kv room` line has `kv_stage=no-room`.

A slot emptied either way first moves its conversation to the prompt cache, as when another request takes the slot, and
the log has a `cache room slot=N positions=P bytes=B to=M` line, with `saves=S` for a prompt that reads S bytes fewer
from host memory for it. Every stream waits while the state is copied, and an action on that slot is refused as busy;
ahead of such a prompt the time is in its `cache_ms`, not its `prompt_ms`. With the prompt cache off (`--cache-ram 0`),
or for a state the cache has no room for, the conversation is lost: its next request evaluates its whole prompt again.

Only when none of these helps does that slot's request end. The slot is emptied and its pages past the K/V floor go back
to the card. The round then runs for the other slots, which lose no token.

- A request that has sent nothing yet gets a 503 `unavailable_error` with `Retry-After`. The message starts with `slot N
  is out of memory for its cache:` and names the bytes the card lacked.
- A stream that is open gets the tokens it has, then the route's error event with the same type and message
  (`response.failed` on `/v1/responses`), and closes.
- The server's log has one line: `request <id>: slot N has no memory to grow and is emptied, the other slots go on:
  <why>`.
- A kept state whose rows the card has no page for does not end the server either. A prompt-cache state or another slot's
  prefix is not taken: the slot is emptied and the request evaluates its whole prompt, which asks for its own pages as
  above. The state stays in the cache for a later request, named or not, and `timings.cache_refused` says so for a named
  one; only a refusal for another reason takes a state out of the cache. A parked slot in the middle of its answer and a
  slot restore get the 503, and a `POST /cache/fork` a 503 `cache_unavailable`. Idle slots give their pages for it first
  here too, by the same count. On DeepSeek V4.1 a prompt-cache state and a slot restore are refused the same way, without
  the idle slots' pages.

`Retry-After` is 1 s, the shortest wait and not an estimate. The retry has its memory once another request has ended:
that slot is then idle, and gives its pages as above. A request that asks for more than the card has with every other
slot empty is refused each time; it needs a smaller `--ctx-size`, a smaller `--parallel` or a shorter prompt. A page
refused once a call has begun, or any other failure of the card, still ends the server (section 8.3). On the other seats
so does every page refused to a step, a pass or a prompt call.

**A new request's prompt.** On most seats a new prompt runs in one call between rounds, while the other streams wait
for all of it. On the seats below, a long prompt that starts while another slot is generating or reading a long prompt
runs in parts instead: a part, one round of the other streams, the next part. A round runs one part, however many long
prompts are being read: they take turns, a part each. The other streams then wait for one part at a time, and a new
request's first token comes later by the rounds in between and by the other prompts' parts. With every other slot idle,
and for a call that holds an image, the prompt runs in one call.

| Seat | A part holds | The other streams wait for |
|---|---|---|
| Qwen3.8 (no `--mmproj`) | 4,096 ids | under 3 s |
| DeepSeek-V4.1 | one pass of its long prompts: 16,384 ids, or where the card lends less room 8,192, and 4,096 or 2,048 on a file whose passes start there | 6 s (10 s in one call) |
| Ling 3.3 | 16,384 ids | 13 s (25 s in one call) |
| GLM-5.3 (`--model glm`), MiMo-V2 (`--model mimo2`) | 1,024 ids (two groups of 512) | GLM about 5 s |
| Qwen3, Qwen3.6 and Qwen4 with every expert on the card | 4,096 ids | Qwen4-35B 0.3 s |

The times of DeepSeek-V4.1 and Ling 3.3 are the longest wait of a stream beside a prompt of 32,768 ids, one run each on one
RTX 5090 with other work on the machine. The others are derived from the prompt rates ([numbers.md](numbers.md)), not
measured beside a stream. A prompt no longer than one part past its cached prefix runs in one call as soon as it has a slot, ahead of that round's
part, so a round in which short prompts start is longer by them; the last part of a longer prompt holds the rest.

- **The answers.** On Qwen3.8 and on the Qwen rows with every expert on the card, the parts give the bits and the cached
  prefixes of the one call. On V4.1, Ling, GLM and MiMo the parts run the passes of the one call and give its bits as
  long as no expert moves between the card and the host. The other streams' rounds may move experts
  (`BLOOMERY_RESIDENCY`, on by default), and an expert computes slightly different numbers in the two places, so there a
  greedy answer can differ at a close call from the one the same prompt gives alone. That is already so for every answer
  given beside another stream on those seats. `BLOOMERY_RESIDENCY=off` keeps the experts in place.
- **A client that leaves** during a prompt run in parts is noticed before that prompt's next part, and the slot keeps
  what the model can go on from.
- **A stop in the middle of a prompt.** With `--slot-save-path`, an orderly stop saves what the model can go on from: the
  parts read so far, or on V4.1 the cached prefix the prompt began behind.
- **`BLOOMERY_PROMPT_YIELD=off`** runs every prompt in one call.
- **Not in parts:** a load that spreads its experts with `--place` on the Qwen3 seat (the call chooses its experts over
  all of its ids), a load that serves one slot, and `bloomery-serve-metal`, whose slots take turns.

`python3 tools/ref/yield-probe.py --url http://127.0.0.1:8080 --prompt-ids 16384` measures it on a running server of two
slots: the longest wait between two tokens of a stream, before and while a long prompt is read.

**Seats with one slot.** The generative CUDA seats support `--parallel N` and `--parallel auto`, except `glmloop`
(GLM-5.4, whose looped layers' rings hold the end of one sequence). It and the CPU host seat (`--model host`, the CPU
engine with no card) hold one sequence and no resident slots; `--parallel` above 1 or `auto` is refused there by name
before any plan:

    --parallel 2: the host body holds one sequence and no resident slots; the seat serves --parallel 1

`bloomery-serve-metal` is not one of them: it takes `--parallel N` as N slots that take its one session in turns, the other
slots' states parked on the host (concurrency, not more tokens a second; [mac.md](mac.md)). The decide seat answers one request at a time and takes no `--parallel`. The mimo2 seat serves
one slot beside an expert tier card: `--parallel` above 1 under a `--place` that names a tier card is refused by name,
and `--parallel auto` there serves one slot.

## 4. Speculative decoding

Where a model has a draft, the server drafts by default: a small draft proposes a few tokens and the model checks them
in one pass, so a reply decodes faster with the same tokens a plain run gives — except Inkling 2's wide recall window
(`BLOOMERY_RECALL_WIDE`, 32 rows by default where the recall draft serves the whole-card load and the plan at the
context served holds the window's conv rings beside it; the DSpark draft opens no window, and `off` keeps the 8-row
window, whose ids are the plain run's), whose verify runs through the prompt pass, whose arithmetic is not the step's:
its greedy ids part from a plain run's at close calls, with no measured loss of answer quality (toktape eval on
humaneval, kogen, mmlupro and kmmlu, recall with the 32-row window against recall alone, McNemar p = 1.000 on every
suite; Inkling 2 Mini UD-Q4_K_XL on an RTX 5090). `BLOOMERY_DRAFT` chooses the draft:

| `BLOOMERY_DRAFT` | What drafts |
|---|---|
| unset | on Qwen3.8, GLM-5.3 and the qwen3 seat, the model's own MTP draft by the yield rule below (the qwen3 seat's is a `qwen35moe` or `qwen35` file's in-file draft, under section 9.3's limits); on Raon-1, its DFlash2 draft on requests that think; on Mistral 5 Nano, its next-token block at one slot; on Inkling 2, the DSpark draft where its file is found, else the recall draft (under `--mmproj`, the recall draft on text requests and no draft on image requests); on Hy4.1-Flash, its DFly2.1 draft where the folder is beside the model; on Ling-3.3-flash, its DSpark draft where the file is beside the model; on a Muse Glimmer 1.5 GGUF file, its DFlash 2 draft where the file is beside the model; on V4.1, its DSpark draft where the file is beside the model and takes no expert's room on the cards |
| `mtp` | the MTP draft, kept on whatever the context |
| `off` | nothing |
| `dspark` | DeepSeek's DSpark head on V4.1 (`BLOOMERY_DSPARK_MODEL` names it, else the one `dspark-*.gguf` beside the model); on the qwen3 seat, an HF draft directory for a whole-card `qwen35moe` target; on Hy4.1-Flash, its DFly2.1 draft beside the model; on Ling-3.3-flash, its DSpark draft (`--draft-model`, or a `dspark-*.gguf` beside the model); on Muse Glimmer 1.5, its DFlash 2 draft (`BLOOMERY_DSPARK_MODEL`, a GGUF file or the NVFP4 assistant folder, or the one DFlash GGUF beside the model) |
| `lookup` | the n-gram lookup draft (Qwen3.8, Hy4-Flash, Hy4.1-Flash and Ling-3.3-flash, and on the qwen3 seat a whole-card verifying load) |
| `recall` | the recall draft: the ids that followed the longest earlier match of the context's tail (Inkling 2's whole-card load, and on the qwen3 seat a whole-card verifying load); no file |

**The draft beside a Muse Glimmer 1.5 file.** The published `dflash-*.gguf` in the model file's folder drafts with no
word said; its header, not its name, says it is this model's draft. It serves one slot beside a trunk the card holds
whole. Where the start asks for something else (`--parallel` above 1 or `auto`, `--host-layers` above 0,
`BLOOMERY_PREFILL=steps`), where the card holds the trunk only without it, and where two drafts or another model's lie
there, the seat runs plain steps and a `draft unset draft=off` record says why. `BLOOMERY_DRAFT=dspark` refuses those
starts by name instead, and `BLOOMERY_DRAFT=off` leaves the draft out.

**The draft beside a V4.1 file.** V4.1 Flash's DSpark draft is a file of its own, `dspark-*.gguf` (8.5 GB) in
[ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF).
In the model file's folder it is found with no word said; its header, not its name, says it is this model's draft:

```
hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --include "dspark-*" --local-dir <the model's folder>
```

It scores its proposals with the target's own `output.weight`, whatever type that is in. Unset, it drafts where it takes no
expert's room: on a card of its own (`BLOOMERY_DSPARK_CARD`). On the target's card its 8 GB leave a third of the experts there to the host,
and a round then costs what it saves, so plain steps are the default (`BLOOMERY_DRAFT=dspark` drafts all the same). It serves one slot. Beside `--parallel` above 1 or `auto`, a served image encoder (one found beside the model too: `--no-mmproj` leaves it
out) or a route trace,
where the draft leaves a slot half the context or less or the cards fewer experts, and where two drafts or another model's lie there, the seat runs
plain steps and a `draft unset draft=off` or `draft yield` record says why; a start with no draft file prints the first
with where to get one. `BLOOMERY_DRAFT=dspark` refuses those starts by name instead, and `BLOOMERY_DRAFT=off` leaves the
draft out.

**The yield rule (Qwen3.8, GLM-5.3 and the qwen3 seat).** Unset, the MTP draft yields to the context. It goes off when the plan with it leaves a slot half
the positions of the plan without it or fewer, or holds no context at all, a set `--ctx-size` included. A `draft
yield` record names the draft's card bytes and the positions a slot gets either way, and the `ctx` line that follows
is the plain plan's. Any other refusal of the drafted plan stops the load by name. The qwen3 seat counts the in-file
draft's card bytes (the layer's weights, one attention layer's K/V a position, the step's scratch) in the whole-fit
verdict of a dense file and of a routed one, so the contexts the rule compares are the ones each load opens with. The draft also goes off under
`--place gate` and with stores shorter than one window. On Qwen3.8 it also goes off on a plan that pages experts from
NVMe (section 5.4) and on a checkpoint folder without the MTP layer. Each prints a `load draft=off` record with the
reason, never a refusal. A next-token layer, an embedding or an `output` of a type the draft does not read turns it off the
same way: the record names the tensor and the model serves without the draft (`BLOOMERY_DRAFT=mtp` on such a file stops the
load instead).

**Which rows the draft scores (Qwen3.8 and Qwen4).** The MTP draft borrows the model's own `output` in every type the seat's
head runs. On a Q8_0, BF16, MXFP8, Q6_K, Q5_K, Q4_K or IQ4_XS one it can score a list of the rows instead of all of them
(`BLOOMERY_MTP_HEAD_ROWS`), which costs a draft less; unset, a model of Qwen3.8's tokenizer takes the list that ships with
the engine: 76,000 rows, or that list and every id below 100,000 (132,956 rows, the word `wide`) over a Q5_K, Q4_K or
IQ4_XS `output`. A draft ends at an id outside its list, and the 76,000 rows leave out about one id in ten of a technical
English answer, so try `wide` where a file's drafts stop early. On any other type the draft scores the whole vocabulary: a
list you name is refused by name, and unset the load's `mtp head` record says `from=whole-output`. An answer's tokens are
the same either way.

A draft in a layer of its own (Qwen3.8-Flash-Next, Qwen4) does not read all 76,000 rows for every text. It scores the 45,829
that English, code and Korean use, and goes to the 76,000 once 8 of a conversation's last 64 ids are outside them, as
Chinese and Japanese are after 10 to 20 ids, most often inside the prompt. It comes back the same way. Each of the two lists
also holds the last 1,024 ids the conversations used and the list lacked, so a rare word is missed once. Each slot has its own
list, and a round that drafts for several slots at once scores the longer one if any of them needs it. The load line says
`head=rows=46853/77024` and the `mtp head` record `lead=45829`. A card with no memory left for the longer list's captured
walks stays on the shorter one until a conversation starts over, and the log says so. To score one list and nothing else, give
its path, in a checkout of this repository `BLOOMERY_MTP_HEAD_ROWS=crates/model/data/mtp-head-rows-qwen38-cjk-76000.txt`.

**The draft's store grows with the sequence (Qwen3.8).** The MTP draft keeps its own K/V store, backed with card pages as a
sequence's positions grow, past what the load backed. A request whose draft store the card cannot give pages for does
not end the server: the draft proposes nothing for that sequence, the request goes on with plain steps and finishes as any
other, the other slots' drafts are untouched, and the server logs one `mtp prompt` record for the slot, `slot=` and
`skipped=` naming the reason (the draft's store could not be given memory for the positions the call writes) and `cause=`
what the card answered (the bytes the growth asked, the free bytes, the driver's own words). Only the card's memory running
out is that answer (the driver's out-of-memory, the room's own refusal for a page past the free bytes, or the test cap
below); any other failure of a page (a context that cannot bind, a driver error that is not out of memory, a free-byte
read that failed) is the call's own error and ends the server by name, as it did before the draft grew.

A growth is all or nothing: a refused growth gives back every page it took before the card ran out, so the draft's
refusal leaves the card's free bytes as they were and the memory the target's next growth needs free. The draft never takes
memory ahead of the target for the same unit: a prompt call backs the target's rows of each unit first and asks the draft's
rows of that unit after it (a refusal in the middle of a long prompt leaves the units before it walked and the rest of the
call the target's alone), a decode window asks the rows of its chain before the chain runs, as the draft proposes what the
target then verifies, and a call that continues a sequence asks the rows its join walks before it walks them.

The skip lasts for the sequence. The store keeps the rows it held and the pages the earlier units of the same prompt call
took until the sequence ends or the slot is reset (a refusal in the middle of a prompt keeps the draft rows of the units
before the refused one), and the draft's own asks take no page more. The draft drafts again at a request that starts at
position 0, and at a cut or restore to a position whose every row below the store still holds (the rule of a draft that never
skipped); a request that continues past what the store holds goes on with plain steps, and the seat's note names why (`the
draft rejoins a kept prefix only while it drafts, ...`). Missed rows are rebuilt from the target's hidden rows of those
positions, which the step arena no longer holds, and running the target's rows again to make them is the work a continuing
request is to save. A chat turn that continues the sequence after memory is back therefore goes on with plain steps; its next
position-0 request drafts again. A save of the state of a skipped slot is the one other ask of the draft's store beyond the
rows it holds: it backs the pages for the rows of its position through the same door and cap, and a refusal is the request's
(below). The target's own pages are another matter: a slot the card has them for one row and not for the draft's window goes
on without its draft, one it has none for may lose its request, and a state whose target rows have none is not taken back (section 3). A state save, restore, slot-file load or shared prefix that needs the
draft's pages the card cannot give is refused by name as the request's, not the engine's: the end-of-request snapshot is
not kept (the engine notes it), and a resume or a share that cannot take the draft's rows fails as any state the
engine refuses (the cache it names is dropped, the slot is reset), the server going on. The `setup` line adds a `setup warning`
when the draft's stores of all the slots, grown to the slot context, ask for more bytes than the card has free after the
load, naming the bytes asked and the shortfall; the load itself is never refused for it. `BLOOMERY_DRAFT_STORE_CAP=<positions>`
(Qwen3.8 with the MTP draft, a test seam) caps each draft store at that many positions so a drafted server meets the refusal
without filling a card: every growth of the store past it is refused as a card with no memory refuses it, the draft's own
asks by skipping and a state's save, restore or share by the refusal above (a sequence longer than the cap keeps no
end-of-request snapshot while the cap is set). The live skip is told by the `mtp prompt` record (and a request's `draft_n`
stops counting); `/slots` and `timings` carry `draft_why` only for a draft a restore left off.

**Which requests draft.** The MTP drafts run on greedy and sampled requests, on ones that ban an id (`ignore_eos`) or
bias ids (`logit_bias`), on ones that ask for probabilities and on structured output, alone or beside other running
requests. Each kept id is the request's own pick from its verified row, so a request of one seed takes the same ids
alone and beside others, and its probabilities are the values its steps would report. On Qwen3.8 the MTP draft runs
on any slot count. The qwen3 seat's in-file MTP draft serves one slot: with `--parallel` above 1 an unset draft goes off
(`load draft=off (an in-file MTP load supports one resident sequence)`) and a set `mtp` is refused, so a second slot
there costs the draft, and each request decodes with plain steps where one slot would draft. A request under DSpark
decodes one token a step.

**What an answer leaves for the next request (Qwen3.8 and Qwen4).** A drafted pass verifies several rows at once, and it
could keep rows past the answer's last id, which an undrafted run never feeds. For an answer that ends at its `n_predict`
(`max_tokens`) or on an end-of-generation id none is kept: a pass starts only while `n_predict` holds all its rows (the
last few ids of a capped answer take one step each), and a window keeps no row past an end id it takes. A request that
continues such an answer (`cache_prompt`) starts from the same rows whether the answer was drafted or not, and returns the
same ids and log-probabilities bit for bit at every continuation length, fresh or after a slot file or the prompt cache
put the state back. Not covered: an answer that a `stop` string, the loop guard, an error or a closed connection ends can
still leave a drafted window's rows past it (one id more than the plain run feeds, in the case the tests pin), and a
continuation of that answer can return other bits; closing it is a separate change. Hy4 keeps no
row past either end under its drafts, and answers such a continuation as its undrafted run does with the same card experts
and `BLOOMERY_RESIDENCY=off`. The other models served by the placed hybrid seat keep none past an end id; their drafted
passes, and the rest of the models', start wherever `n_predict` holds one id. Separately, a Qwen3.8 continuation of
fewer than 9 ids runs as passes and returns what the answer's own run would have returned next; one of 9 or more ids,
or one that ends on a multiple of 4096 positions, runs as ubatches and returns other bits than that run. A Qwen3.8
slot file saved by 0.4.3–0.4.5 (format 2) still loads: its rows are read as prompt rows, so its next request runs as
those releases ran it.

The model-specific details of each draft (where the DSpark draft sits, which files a qwen3-seat draft fits, the
checkpoint folder's own MTP layer) are in section 9.

## 5. Placement: cards, host RAM and NVMe

Leave placement alone first. With `--place` and the `BLOOMERY_*` variables unset, the load picks the largest visible
card, sends the routed experts the card cannot hold to the host, and on GLM-5.3 and Qwen3.8 takes a second card as an
expert tier when its plan puts enough experts there to pay for it. The `plan` line names what was picked.

### 5.1 Fitting the machine you have

The load reads each card's free bytes and the host's available RAM before anything uploads, and sizes the expert share
to them. A plan that cannot fit is refused by name, before minutes of loading, with every term (dense weights, KV,
context, scratch, margin, what the load holds beside the plan) and the processes holding the card. Inside a container
the host's RAM is the smaller of `MemAvailable` and the container's memory limit (`docker run --memory`, a systemd
scope's `MemoryMax`). On a DGX Spark the card and the host share one memory pool, and the plan counts both against it.

**Small cards.** Qwen3.6 and Qwen3-30B at `Q4_K_M` (19 to 21 GB) run whole on a 24 GB card. On a 12 to 16 GB card the
load sees that the file does not fit, sends the routed experts to the CPU and says so on its plan line; no flag is
needed.

### 5.2 Choosing cards with llama-server's flags

`bloomery-serve --list-devices` prints the devices as llama-server does and exits:

    Available devices:
      CUDA0: NVIDIA RTX A6000 (… MiB, … MiB free)
      CUDA1: NVIDIA GeForce RTX 3090 (… MiB, … MiB free)

The first figure is the bytes a plan may use, the second what was free at the start. `-dev`, `-mg`, `-ts` and `-devd`
count by the `CUDA<N>` ordinal. Each flag prints one line saying what it was read as, and a flag bloomery cannot honor
ends the start with a refusal that names it; none is ignored.

| Flag | What bloomery does |
|---|---|
| `-dev CUDA0,CUDA1` | The cards the plan may use; default every visible card. `none` is refused: no seat runs on the CPU alone. |
| `-sm layer` (default) | Every listed card takes part: the largest runs every layer and the head, the others hold experts under the host tier. bloomery does not split layers; one line says so. |
| `-sm none -mg N` | The one card at index N of the list (`-mg` default 0). |
| `-sm row`, `-sm tensor` | Refused: bloomery has no row split, and its tensor parallel is `--place tp` over `BLOOMERY_TP_NODES`, whose ranks are other nodes. |
| `-ts 3,1` | The cards that stay: a zero or missing share leaves the card out. With two or more cards left, the shares are each card's share of the routed experts (`BLOOMERY_CARD_BUDGET=CUDA0=750000x,CUDA1=250000x`, in millionths). Each card plans its own floor (dense tensors, cache, context, scratch, reserves, margin) plus its part of the experts, in the proportion of the shares, as many in all as the tightest card holds; the host tier takes the rest. A share that rounds to no millionth, a card whose floor passes its bytes and shares on a seat that puts no routed expert on a card are refused. One card left, or `-sm none`, sets nothing. |
| `-mg N` under `-sm layer` | Refused unless N is 0: the stage here is the largest listed card. |
| `-ngl` | `all`, `auto`, a negative count, or at least the file's layers + 1: as the load is. A smaller count is refused: every layer runs on the stage card. |
| `--cpu-moe`, `-ncmoe N`, `-ot <experts>=CPU` | The qwen38 seat plans every routed expert on the host tier (`BLOOMERY_QWEN38_EXPERTS=host`). `-ncmoe` counts only as every layer; `-ot` reads only the all-experts patterns (`exps`, `ffn_.*_exps`, `.ffn_.*_exps.`, `\.ffn_.*_exps\.`, `--cpu-moe`'s own regex) to `CPU`. Every other seat refuses them: its plan already puts on each card what the card holds and the rest on the host. |
| `-fit on` (default) | The plan always fits. `-fit off` is refused. Size the load with `-dev` or `-sm none -mg N`, `-fitt` and `--ctx-size`. |
| `-fitc N` | N must be 4096, the least context an unset context steps down to; pin a context with `--ctx-size`. |
| `-fitt MiB[,MiB…]` | The margin kept free on each card: one value for every device, or one per listed device. Sets `BLOOMERY_CARD_MARGIN`. The plan's own margin is 1024 MiB, also llama-server's default, so `-fitt 1024` changes nothing. A list of the wrong length and a margin that leaves a card no usable byte are refused. |
| `-devd CUDA1` | The card the V4.1 seat's DSpark draft opens on (`BLOOMERY_DSPARK_CARD=cuda1`). Another seat refuses it. |

The cards the flags name become the `--place` word the seat parses, so a seat that serves no expert tier card refuses
the tier as a `--place` refusal after the line that says what the flags were read as. Giving a flag twice is refused.
Each flag's `LLAMA_ARG_*` variable is read too (section 7.3).

Examples, with the A6000 as CUDA0 and the 3090 as CUDA1:

- `bloomery-serve -m model.gguf -sm none -mg 1` runs on CUDA1 alone (`--place cuda1`); `-dev CUDA1` is the same.
- `-sm none -mg 1 -fitt 4096` also keeps 4096 MiB free on CUDA1, and the host tier holds the experts that no longer fit.
- `-dev CUDA0,CUDA1` is the plan `bp`: the larger card runs every layer and the head, the other holds experts.
- `-dev CUDA1,CUDA0 -ts 1,0` indexes that list, so CUDA0 is left out; `-ts 3,1` keeps both and splits the routed
  experts 3:1.
- `--model qwen38 -m model.gguf --cpu-moe` plans every routed expert on the host tier.
- `BLOOMERY_DRAFT=dspark BLOOMERY_DSPARK_MODEL=draft.gguf bloomery-serve -m model.gguf -devd CUDA1` opens the V4.1
  draft on CUDA1.

**Margins and budgets without llama's flags.** `BLOOMERY_CARD_MARGIN=4G` keeps 4 GiB free on every card, and
`BLOOMERY_CARD_MARGIN=CUDA0=2G,CUDA1=4G` gives each named card its own. `BLOOMERY_CARD_BUDGET=38G` caps the bytes every
card plans with, and `BLOOMERY_CARD_BUDGET=CUDA0=38G,CUDA1=20G` caps each named card; it sizes the cards, while
`--place` or the load still chooses them. A device the census does not list, a card named twice, and a value that
leaves a card no usable byte are refused by name.

### 5.3 The `--place` words

`--place` is bloomery's older spelling, and it keeps its meaning: `a` (the largest visible card), `gate` (the 3090's
bytes alone, on the smallest card with room for them), `bp` (the next-largest card as the largest's expert tier) and a
list by card name or CUDA index (`0+1`, `cuda1+cuda0`, the stage first). `--place` together with a llama-server
placement flag is refused.

### 5.4 When the host cannot hold the experts either

A Qwen3.8, GLM-5.3, V4.1, MiniMax-M3, Muse Spark, Mistral Large 4, Solar-Open2, Flint or Nemotron-H MoE plan whose host
need passes the host's available RAM pages the overflow on the NVMe tier and serves it from a RAM arena filled from the file. MiMo's
plan refuses that room by name: its host run attaches no tier. A checkpoint folder's plan counts the host bytes its load
reads the card's parts in, so the tier pages what they take instead of the load refusing the room. The load prints an
`nvtier` record with the arena's budget, the paged bytes and its counters.

Who computes the arena's experts decides whether the tokens equal an all-RAM load's:

- On an anonymous arena (`BLOOMERY_NVTIER_MEM=anon`, the default on a card with its own memory) the host computes
  them, and the tokens equal the all-RAM load's.
- On a pinned arena (`pinned`, the default on an integrated GPU such as the DGX Spark's GB10) GLM-5.3's decode steps
  compute them on the card from the arena's slots. The card quantizes the activation as q8_1 and sums in its own
  order, so the tokens can part from the all-RAM load's after some steps. A prompt's batch, a load whose residency
  machine runs, and the other families stay with the host. The `nvtier` record's `card_leg` says `on` or why not.

A paged load serves differently:

- Qwen3.8 steps one column on a paged plan. With no `--parallel` it serves one slot and the MTP draft stays off; a set
  `--parallel` is served as asked, and one the room's floor cannot hold is refused by name. A set
  `BLOOMERY_DRAFT=mtp` runs. Under `--place bp` each slot steps alone.
- The prompt cache of Qwen3.8, GLM-5.4, Ling-3.3-flash, Hy4, MiniMax-M3, Muse Spark, Mistral 5 and Mistral Large 4
  defaults to 0 on a plan the tier splits; GLM-5.3's default counts the arena inside the host need. `--cache-ram` sets the budget
  past both.
- Adaptive residency (section 5.5) follows the model's placement and room rules on a paged plan too; paging alone
  does not turn it off. Set `BLOOMERY_RESIDENCY=off` for a fixed placement.
- GLM-5.3's NextN draft layer's routed experts are host experts too, so the trunk's room is the host room less them.
- V4.1 serves a paged plan with an r8 sidecar beside the file by reading the source (same bits; the server names it at
  the start); a set `BLOOMERY_R8=on` is refused by name there, and so is the pair in the other front ends
  (`BLOOMERY_R8=off` reads the source). The release uses no sidecar.

A paged set on two drives: a sidecar `<prefix>.shard-dirs` beside the shards (`<prefix>-00001-of-000NN.gguf`) lists,
one absolute path a line, the directories that hold a byte-identical copy of every shard by file name (`#` and blank
lines are passed over). The tier's reader opens one handle per copy and reads each expert's parts from the copy its
expert id and part pick, so one layer's misses land on every drive at once. The load refuses by name a listed directory
that lacks a shard, a copy whose length differs, and a copy whose bytes differ from the shard's in the first and last
64 KiB or in six more 64 KiB windows spread over the file (the whole-file digest is the copy script's job). Only the
tier's arena reads the copies: a plan that pages through the file mapping (`arena=0` on the plan line) leaves the
sidecar unread and the load prints `nvtier: <sidecar> names N copies, not read` naming the room and arena levers. The
`nvtier` record's `copies=` is the set's own plus the listed directories (1 without a sidecar) and `copy_bytes=` the
fill bytes read from the copies. Without the sidecar the reader reads the shards where they are. The Kimi K3.1 Pro rows
in the release notes were measured with the set on the box's two NVMe drives this way.

NVMe arena eviction options are in the [lever registry](../crates/levers/src/registry.rs).

### 5.5 Adaptive residency

V4.1, Qwen3.8 and GLM-5.3 count their own routing as they run and swap routed experts between the card and the host
between steps. A prompt call streams its hottest host experts onto the card, so decode starts warm. It is on by default
with `--place` unset, `a` or `bp`. On Qwen3.8 a call that arrives once decode has routed experts of its own puts the
pool back where it found it at its end, so a long prompt does not reset the placement its reply decodes from.

A Qwen3.8 or Qwen4 file (architecture word `qwen4exp`) with experts in host memory moves them by a faster rule than the
other families (`eager-p0-s1`, unset): Qwen3.8-Flash-Next, and Qwen4 on a card too small for all of its experts. The rule
plans after every pass, at most 48 experts and 200 MB of them, its experts are on the card one pass later, and it
remembers what earlier requests used. Replayed over Flash-Next's own routes at 12,665 card experts, the card holds 93 to
94 % of what a pass reads, against 87 to 88 % under `BLOOMERY_RESIDENCY=mid-p0-s1`, the rule of most other families, which
brings the earlier one back [derived]. A plan that reads experts from the drive keeps `mid-p0-s1`.

The same files leave more of the card to experts in three ways. Their dense weights share one allocation, where a small one
would take a 2 MiB page of its own. A layer's parts use one scratch room in turn. And the token embedding stays in host
memory where that seats more experts on the card (a file that uses the embedding as its head keeps it on the card). Of
these files, only Qwen3.8-Flash-Next was measured with the rule and the three changes.

**A long prompt of these files reads whole layers** (`BLOOMERY_BULK_PROMPT`; on by default where the load can). From
8,192 ids on, or more where the host's experts take over 1.1 s to cross the link, every expert the card does not hold
crosses a layer ahead of a walk of up to 40,960 ids into room the card's own experts lend for the call, and the host
sums none. Without it each 4,096 ids run every layer once, and share its experts with the host. Behind a layer's last
ubatch the walk sends all its rows through the experts at once, where a ubatch sends 2,048 and leaves half of the
products' tiles empty. That room is lent too, about 170 kB a row of a walk [derived]. So a call takes the width where
the experts' runs it saves and the lent room's way back cost the least: one walk for 9,500 ids, two of up to 20,480 for
39,000 and four of up to 32,768 for 130,000 on an RTX 5090 [derived], or the next narrower one the card's experts lend
room for. `BLOOMERY_BULK_WALK=N` (4,096 to 40,960) sets the most rows a walk takes, and `BLOOMERY_BULK_ROUTE=N` (2,048
to 40,960) the rows that go through the experts at once; `2048` borrows no room for them. A shorter turn of a deep
conversation does the same where part of its K/V lies on the host and the card has no room for a copy of it: every row
would read 2,048 positions of it over the link, and a walk brings it over once. About 850 ids are enough at 39,000
positions [derived]. With `BLOOMERY_BULK_WALK` under the fewest ids a walk pays from (8,192, more on a slow link), only
such turns walk. The lent experts are back before the first decode step, and a prompt that begins a conversation leaves
the card with the experts its last 2,048 rows routed to. The load line says `bulk_prompt=` with the sizes, the most rows
a walk and a run of its experts take (`walk_rows=`, `route_rows=`, `own` for a ubatch's) and why where the card lends
too little for the width the load would ask, the fewest ids (`least=`) and the link's rate they follow from
(`link_gbs=`), or why it is off: all experts on the card, a second card that holds a part of them, a card that shares
the host's memory, too few on this one to lend two layers' room and the rows' (about 2.9 GB for Flash-Next's GSQ-RCO
IQ3_XXS file [derived]), or `BLOOMERY_PREFILL=steps`. `least=none` is a load whose walks hold fewer ids than one pays
from, and the line names what keeps them there: the width set, a link so slow that 40,960 ids are too few, or a context
whose calls ask no wider walk. A prompt that holds an image, and one read in parts beside a busy slot, run as before.
When a long prompt finds too little room later, as a deep conversation takes it, the server says why once (`bulk
prompt:`) and runs it in narrower walks, in walks whose ubatches send their own rows through the experts, or as before.
Its bits are those of a card that holds every expert; the host's sums differ from them in the last bits.
`BLOOMERY_BULK_PROMPT=off` keeps every prompt shared with the host, and a load that cannot run it refuses `on` by name.

Residency makes tokens depend on history: section 12 says how, and `BLOOMERY_RESIDENCY=off` gives repeatable tokens at
its cost in speed. `POST /residency/reset` returns to the load's placement.

**The card's experts are picked again behind a new conversation's prompt** (`BLOOMERY_RESEAT`; on by default on
Ling-3.3-flash, off on GLM-5.4). Behind a prompt that begins a sequence, each layer's experts are ranked by how many of the
prompt's last 2,048 rows routed to them, half and half with what the decode before it used. One off the card takes a seat
where it pays its copy back within N tokens: at the default 32 it is ahead by 14 % of the rows or more, at 64 by 7 %
[derived]. `BLOOMERY_RESEAT=N` (1 to 4,096) sets N, and `off` leaves the card as the prompt found it. No page is read from
the disk for a move, and a prompt that goes on with a conversation moves nothing. V4.1 makes a pick of its own behind a
prompt read in one pass, by the most used; a number there puts this rule in its place. A number beside
`BLOOMERY_RESIDENCY=off` is refused by name.

The swaps need a pool of host RAM, 1.6 GB for V4.1. Where RAM holds every expert and not the pool beside them, the V4.1 plan leaves the
coldest experts to the disk and keeps the swaps (the load prints `host room ... -> ...`): faster than every expert in RAM with the residency off.

**V4.1 steers its routing toward the card's experts** (on by default on one card). With experts on the host, each decode
step of a file of one mix (`Q3_K_M`, `bq3km`) adds 0.3 to the router's score of every expert the card holds before it takes the top six, so it reads less on the host:
on one RTX 5090, 256 ids after 16,384 came at 77.1 tok/s in the depth runner (`generate_ds41`, not the server), against 56.8 at 0.1, the
default through 0.4.14. The trade is that
the picks are not the file's own. Set `BLOOMERY_ROUTE_RESIDENT_BONUS` for a stricter one (2,048 positions of 16 texts, the
1214 Q3_K_M file against itself at 0; the KL has a 95 % interval):

| value | tok/s at 16K | KL divergence | same first pick | |
|---|---|---|---|---|
| 0.3 | 77.1 | 0.035 (0.026 to 0.046) | 92.9 % | the default |
| 0.2 | 68.5 | 0.025 (0.018 to 0.033) | 95.2 % | |
| 0.1 | 56.8 | 0.014 (0.010 to 0.019) | 96.3 % | the default through 0.4.14 |
| 0 | not timed | 0 | 100 % | the file's own routing |

By kind of text 0.3 read 0.017 on code, 0.046 on English and 0.036 on Korean, where 90.2 % of the first picks are the same. The older
`bq3km` file loses more: its perplexity rose 7.1 % at 0.3 and 1.5 % at 0.2 (`docs/research/route-dials.md`). A pyramid file
(`PyramidB`) keeps its own bonus, 0.15 on the first routed layer to 0.70 on the last. Beside an expert tier card
(`--place bp`) the unset bonus is 0.1. A load with a draft takes the same bonus, and a card that holds every expert picks
what it would without it. V4.1's DSpark draft takes room from the experts, and the bonus favours the ones the card
still holds, so its text can part from a start without the draft; at `BLOOMERY_ROUTE_RESIDENT_BONUS=0` neither load's
picks depend on what the card holds. The table was measured without a draft.

Ling 3.3 Flash takes no bonus unless you set one, because its answers move much more. Against the file's own routing, over 1,020
positions of each text, 0.05 read a KL of 0.100 on Korean (the same first pick at 91.9 %) and 0.237 on code (81.6 %), where the
perplexity rose 16.6 %. On code 0.1 read 0.438.

**A long prompt in one pass** (V4.1, on by default). A text prompt of 2,048, 4,096 or 8,192 ids or more, by how many bytes of the file's
experts the card leaves to the host (one id for each 50 MB; the load prints the number), is read layer by layer over up to 16,384 rows at once: each host expert crosses the link once a pass instead of being read by the CPU every 512 rows. Behind a server with nothing set, on
one RTX 5090, a 16K prompt of the 1214 file with its r8 sidecar read at 1,401 and 1,422 tok/s against 587 and 594, and an
8K one at 835 and 943 against 472 and 507; the 128 ids after the 8K prompt came at 42 and 49 tok/s against 47 and 55 ([numbers](numbers.md)). A pass
reads much the same experts for a short prompt as for a long one, so a file of large experts pays for it later: on that one, 234 GB of experts off the
card, a pass at 4,096 ids was slower with the decode after it counted, so it starts at 8,192. The 1214 `IQ1_M` file leaves 90 GB and starts at 2,048,
which took 2.55 s against 6.37 in groups; 4,096 took 3.75 against 10.55. A pass reads more of the experts on the card, whose sums round otherwise than the CPU's, so an
answer may differ in its last bits and then in its words; `BLOOMERY_PREFILL_BULK=off` keeps every prompt in the groups. A shorter call and one with media run in groups of 512 rows as before.
The card room is lent by the experts' slots for the call and given back at its end, so a server that never sees a long prompt keeps its
card experts. A K/V that has grown past its floor holds some of those slots, so each call plans its room over what is left: a pass of
16,384 rows, or where the slots lend less of 8,192, and of 4,096 and 2,048 on a file whose passes start there, or the groups where they lend too
little for the least of those. While another slot
is generating or reading a long prompt, a prompt of more than one pass runs a pass at a time between the rounds
(section 3), and each pass borrows its room and gives it back. The load's report
prints the choice and the room (`bulk prompt pass: …`), and each prompt call prints how it ran and why. A pass whose
memory cannot be made goes off until the server ends and says so once: `bulk prompt pass: off from this call on (…)`. A pass
also keeps host memory (1,497,563,136 B at 16,384 rows), which the plan counts like the K/V's growth. Where the host's room holds it beside every
expert the plan leaves there, the load makes its pinned part, so the first long prompt does not wait for it. Where some of those experts fit only
until then, they stay in RAM until the first call that takes a pass, which gives up as many bytes as it makes while the K/V is inside its floor.
The last pass of a prompt also starts the card's choice of experts for the answer, a layer at a time behind its last read, so those copies cross
the link while the later layers run. Experts the plan leaves on the disk are read ahead of the pass, two layers from the
card's; the call's second line prints the bytes and how long the copies still waited for them.
`BLOOMERY_PREFILL_BULK=<rows>` sets the most rows (a multiple of 512, up to 65,536), takes prompts and passes from 2,048 on, makes that host
memory at the load, and refuses by name a load that cannot run the pass; `off` turns it off. Unset, a load that cannot lend its slots runs without the pass and says why:
`BLOOMERY_RESIDENCY=off` or an unset residency that resolves to `off`, an expert tier card (`--place bp`), and routed experts of a type the pass does not
read, named with the first such tensor. It reads the K-quants from Q2_K to Q6_K and the I-quants (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS) and Q1_0, each
layer's gate, up and down in a type of its own; Q8_0, IQ4_NL, Q2_0, NVFP4 and MXFP4 experts are read in the groups.

**How a Hy4 prompt's attention runs.** `BLOOMERY_PROMPT_ATTENTION` takes one of two words, for Hy4-Flash and Hy4.1-Flash prompts only.
`rows`, the default, is one launch over whole key rows on the tensor cores. `segments` runs the launches a decode step runs, and
is the slower word: on a DGX Spark with bloomery's own Hy4.1-Flash file, 4,096 ids read at 1,306 tok/s in `rows` and 637 in
`segments`, 16,384 ids at 1,282 and 604 (medians, three servers a word, a development build, `--ctx-size 65536`). The two add the same products in another
order, so the logits differ by rounding, and a greedy first token may. Two readings against exact sums, prompts of 4,096 ids on
the community `Q4_K_M`: 40 prompts gave a mean KL of 0.080 in `rows` and 0.093 in `segments` (difference -0.013, standard error
0.012) and the exact first token at 94.2 % and 93.7 % of 2,560 positions. An earlier one over the first 8 of them gave 0.164 and
0.121 (difference 0.043, standard error 0.051) at 465 and 471 of 512; its exact pass came from an earlier build that read the
queries unrounded, and is not the one the 40 are set beside. The same exact sums added in another order give 0.118 over those 8
prompts, so neither reading shows one word closer than the other. The load's
`prompt pass shape` line names the word, and the plan counts the buffers of the word that runs.

**Where a Hy4 prompt's last id runs.** `BLOOMERY_PROMPT_LAST` takes one of two words, for Hy4-Flash and Hy4.1-Flash prompts only.
`pass`, the default, makes the last id the last row of the prompt pass. `step` runs it as a decode step after the pass, as builds
before the lever did. `pass` saves that step on a text request (a call that ends in an image still steps): on a DGX Spark with bloomery's own Hy4.1-Flash file and its draft,
4,096 ids read at 1,364 tok/s in `pass` and 1,343 in `step`, 16,384 ids at 1,391 and 1,364 (medians of a server's first request,
three servers a word, a development build). The pass's kernels round otherwise than the step's, so a greedy answer may part: of
six prompts' 64-id greedy answers, four parted from the ones `step` gives. Against the step's own row, 15 such last rows gave a
mean KL of 0.0051 (standard error 0.0028) and the same first token in all 15; the 105 other rows of those passes gave 0.0155
(standard error 0.0103) and another first token in 2. A later request keeps the same ids of the prompt under both words.

**Why a Qwen layer stays on the host.** Under the card expert rule, each printed plan is followed by `host only
layer=… tensor=… why=…` records for routed tensors whose kernel contract keeps their layer off the card (the tensor's
gate, up or down role, and matching gate and up types). A byte limit alone, a dense model and an explicit all-host
choice print none. The records go to stderr in the server.

## 6. Memory beside the weights

**The prompt cache** (V4.1, Qwen3.8, GLM-5.3, GLM-5.4, MiMo, MiniMax-M3, Muse Spark, Muse Glimmer, Mistral Large 4,
Mistral 5, Ling-3.3-flash, Hy4). `--cache-ram` (MiB; `0` turns it off) keeps saved sequence states in host RAM, so a
request that shares a prefix with an earlier one restores it, even after another request used the slot. By default the
budget is the lesser of 8 GiB and half the host RAM the plan leaves, with every slot's checkpoints and the residency's churn pool counted in.
llama-server's `-1` (no limit) is refused: the cache is host memory beside the load, so it always has a budget.

- A request that continues an earlier conversation restores that state. A request that shares only part of an earlier
  prompt restores too: a saved state keeps checkpoints at 512 × 2^i positions below its end and the last one, and a
  shared prefix restores at the largest of them inside it. On Qwen3.8 the card's own checkpoints are 4,096 positions
  apart, so there a shared prefix shorter than 4,096 tokens does not restore.
- On MiniMax-M3, Muse Spark and Mistral Large 4 a saved state is the rows of the held positions (K and V, or Mistral
  Large 4's latent rows; the index keys of MiniMax-M3 and Mistral Large 4), with no checkpoints, so any shared prefix
  restores.
- The qwen3 seat keeps only the longest prefix the live slot holds and runs no saved prompt cache. For Qwen3.5 and
  Qwen3.6, when the vocabulary and chat template both carry `<|im_start|>`, it cuts prompt calls at message starts, so
  a shared system prompt stays in the live slot for another question. A cut adds a call, so a shorter system prompt is
  read again with each question instead: one under 400 tokens, there and on the Qwen4 and Qwen3.8-Flash-Next
  seat, which cuts the same way. Questions in a row that share one get the cut once they have read
  that many of its tokens again.
- Saving runs off the request path on the seats with a copy stream of their own (Qwen3.8, GLM-5.3, MiniMax-M3, Muse Spark,
  Muse Glimmer, Mistral Large 4, Mistral 5): a finished request's state is copied as the server goes on, into host memory the
  load pins for it, all of `--cache-ram` at once. Muse Glimmer pins more beside it, which the budget does not count: a copy
  of the window rings a slot, and one of a DFlash2 draft's context, as the last prompt left them, which the next turn goes
  back to. A request that starts another conversation waits for what is left of the state's
  copy on the card; the state's checkpoints, which are in host memory already, are copied beside it and not waited for. One
  that goes on with the same conversation on Muse Glimmer and Mistral 5 waits at most for the copy's front, the parts the
  conversation writes again (Muse Glimmer's window rings, 102 MB, and the rows of the last reply; Mistral 5's convolution
  rings and recurrent states), and runs beside the rest. On the other seats (V4.1, MiMo, GLM-5.4, Ling-3.3-flash, Hy4), and
  on Muse Glimmer with `--host-layers`, the request that takes the slot waits for the copy. `timings.cache_ms` and
  `/metrics`' `prompt_cache_seconds_total` count the cache's work on a request's path, waits included.
- A finished request's state is not saved when the wait the save would cost the next request is worth more than reading
  the state's last rows again. This is a bulk job's shape, one long prefix and many short items, where the cache already
  restores all of each item's state but its few last rows and the next item waits for a copy nobody will read (measured
  on one RTX 5090 with Qwen4-35B-A3B UD-Q4_K_XL, `docs/cards/cache046-itemladder.card`: a 256-row item over a cached
  prefix was a 49 ms prompt call at 9,221 positions, the next request then waited 60 ms for the copy, 193 ms at 132,101,
  and the bulk run made 8.98 and 3.77 items/s with the cache on where `--cache-ram 0` made 19.49 and 13.76). The state
  is skipped when all of these hold: the cache restores all of it but at most `BLOOMERY_CACHE_TAIL` rows (default 512;
  `0` saves every state, as before), the state is at least 8,192 positions long, no image lies among the rows the cache
  does not restore, and
  `avoided > 1.1 × reread`, where `reread` is those rows times the cost of a prompt row (the time over the rows of the
  slot's last eight prompts of 32 rows or more) and `avoided` is the wait the skipped copy would have cost the next
  request: where the copy runs on the card's copy stream, the time it keeps that request waiting (until the slot is read,
  at the rate of the last copy; the last copy's front where the slot's last request went on with its conversation and the
  seat's copies have one) less the gap to that request; the whole copy's time where the request would wait for it on its
  own path. The gap is the median of the slot's last three gaps from a request's end to the next arrival, 0 with a request
  already queued. The read is priced as certain, as if the state were asked for again, and the cost of a row carries a call's
  fixed cost, so the rule errs toward saving. A term not known yet (no gap, no copy timed, no prompt timed) saves
  the state as before, and so does a copy rate more than 128 skips old: one copy then reads it again.
  Which seats ask which question: the seats that copy on a stream of their own (the list above) ask at the end of each
  request, with the gap, and again on the request path where a request that cuts the slot would take the snapshot itself
  (with `--parallel` above 1 for any request that cuts the slot's state, with one slot for one that keeps under half of
  it, and for one served from a cached state), there without a gap; the seats that copy on the request path ask only
  there and judge by the rows and their price, with no arrival to predict. A state that is handed over to the cache as
  it is, with no copy (a slot's parked state given back for a request that cuts it, a slot given up by the turn-taking
  table), is kept whatever its tail: a skip would avoid nothing and only lose rows.
  A request that comes back to a state not saved reads those last rows again, at most `BLOOMERY_CACHE_TAIL` of them;
  what a request restores is otherwise the same. Each skip is one log line (`cache skip positions=N
  why=tail=ROWS limit=T at=seal|save_held avoided_ms=… reread_ms=… copy_est_ms=… [gap_ms=…] …`), counted once in
  `/metrics`' `prompt_cache_snapshots_skipped_total`, and makes the state that covers the rest the most recent one with
  its idle time begun again, so a prefix in use does not age out for want of a copy (a pinned state is left as it is).

**The Mac server's prompt cache** (`bloomery-serve-metal`: Inkling 2, Qwen4 and the default session's, which serves the
Qwen3.5/3.6/3.8, Qwen3, Llama and LFM3 files). Like the
CUDA seats above, **the Mac server keeps its cache on by default**: with no `--cache-ram` the budget is the least of three
bounds, **8 GiB** (the common default), **one eighth of this Mac's physical memory** and **half of what the open's room rule
leaves free after the load**, and the start line says the budget and which bound set it (`prompt cache of up to N bytes
(default: one eighth of this Mac's M bytes of memory was the least of the three bounds)`). The three figures are design
values, not measured ones: the eighth and the half keep the cache clear of the weights and K/V rows the session already
holds, on the one pool of unified memory. A bound that comes to 0 means the cache is off, and the line names it (`prompt
cache off (default of 0 bytes: half of the 0 bytes the room leaves after the load was the least of the three bounds)`); a
start with no cache still serves correctly, every state computed again. `--cache-ram 0` turns the prompt cache off (`prompt cache off
(--cache-ram 0)`) and `--cache-ram MIB` takes the figure as given; the slot files and cache files do not need the cache, and a
drafting server's still carry the draft's side. A start with `--draft` opens the cache at the same budget
as any other start (the same start line) and adds a line saying that every state it saves (a prompt cache entry, a slot file, a
cache file) carries the draft's side after the target's bytes, below; the line gives no size. A family whose session keeps no byte form of its sequence (none does today) starts with the
cache off and says so (`prompt cache off: a <family> session keeps no byte form of its sequence`), and an explicit
`--cache-ram` or `--slot-save-path` there keeps its refusal by name. The cache keeps the sequence the slot held
in host RAM when another request takes the slot, and a later request whose prompt starts with all of that sequence restores
it and prompts only the rest (`timings.cache_n` is the restored positions, `timings.prompt_n` the tail). `--cache-ttl`,
`GET /cache` and `POST /cache/clear` act on it as on the seats above. `--slot-save-path DIR` adds `POST /cache/save`, `POST
/cache/load`, `GET /cache/files`, `POST /cache/files/delete` and the slot actions, over the same bytes in a file; with the
cache off (`--cache-ram 0` or a default of 0) `POST /cache/load` answers 409 `cache_off` (a loaded entry has nowhere to
live); the slot actions do not need the cache. A cache file names the model's sampled digest, the vocabulary, the
context and the byte form (`inkling2-seq-v1`, `qwen3moe-seq-v1`, `qwen4exp-seq-v1`), so a cache file of another model or another `--ctx-size`
is refused by name. A slot file (`/slots?action=save|restore`) checks the vocabulary size, the state's geometry and the context size
only: a slot file saved under another checkpoint of the same shape is not detected, and restores as if it were this
one's.

The unified memory makes a save one host copy of the session's buffers after the stream's sync, with no device copy and
no staging. A saved sequence holds every visit's conv ring whole, every position's K/V rows of the windowless visits and,
of each windowed visit, the rows its next position reads: all of the sequence's positions while it is shorter than the
window, else the last window − 1 of them, in ring order; a 52-byte header and one flag byte a visit come first. On the
Mini checkpoint (48 visits, 8 windowless, window 1,024, 4,096 bytes a row of a visit) a state is 100 bytes of header
+ 3,833,856 bytes of conv rings (a fixed part) + 32,768 bytes a position (the windowless visits) + 163,840 bytes a position
of the windowed visits up to 1,023 positions, 167,608,320 bytes past that. That is **1 position 4,030,564 bytes, 100
positions 23,494,756, 8,192 positions 439,877,732, 32,768 positions 1,245,184,100** [derived from the layout, not measured;
`a_state_holds_only_what_the_sequence_holds` in `state.rs` pins the arithmetic], and 171,442,276 + 32,768 a position from 1,023 positions on. `--cache-ram`
must hold the sequence it is asked to keep. A saved sequence is restored whole: the entry has no earlier point to cut
back to, so a request that shares only the first part of it prompts every id again.

The default session's form, `qwen3moe-seq-v1`, holds layer by layer: an attention layer's K and V rows `0 .. at` of every
key head (a windowed layer's too: its window bounds what a step reads, not what the cache holds), a gated delta layer's
state lane the position reads (`at % 3`, one of its three lanes) and its conv ring whole, a short conv layer's ring
whole; a header of 28 bytes and 21 a layer comes first. On the Qwen3.6-35B-A3B checkpoint (40 layers, 30 gated delta and
10 attention with 2 key heads of 256) a state is 868 bytes of header + 73,728,000 bytes of lanes and rings (a fixed
part) + 20,480 bytes a position: **1 position 73,749,348 bytes, 100 positions 75,776,868, 8,192 positions 241,501,028,
32,768 positions 744,817,508**; on Qwen3-32B (64 attention layers, 8 key heads of 128) 1,372 bytes of header + 262,144
bytes a position: **263,516, 26,215,772, 2,147,485,020, 8,589,935,964** [derived from the layouts and the checkpoints'
`config.json`, not measured; `a_state_holds_only_what_the_sequence_holds` in `qwen3moe/session/state.rs` pins the
arithmetic]. A restore resets the session first and leaves no checkpoint, so a request that diverges inside a restored
sequence prompts every id again on a file with a recurrent store (gated delta, short conv) and, on a pure attention file
(Qwen3-30B-A3B, Qwen3-32B, Llama), cuts the restored sequence to the shared prefix. `--cache-ram` is taken beside `--draft`, and the slot files and cache files beside it: a state a drafting
engine saves (a host-cache entry, a slot file, a cache file) is the target's bytes above followed by the draft's
side (a 16-byte tail, the side's length and `BLDRAFT1`; a plain engine reads past it, and a state with no tail is a plain
state). The MTP draft's side is its own K/V store through the positions it walked (`2 x kv_heads x head x 2` bytes a
position, f16, on top of the target's bytes), the rows that wait for its next walk and the target's hidden rows they read
(`hidden x 4` bytes a row); the lookup draft's is the ids of its context. A restore puts them back with the target's
rows, so the draft stands where the saved sequence's did and proposes again at the first decode step after the
restoring request's prompt call, with the acceptance of the sequence that never left (the gate holds the counts to the
live continuation's); the ids are the target's either way. A state with no side (saved by a server with no draft or with
the other draft, or with the MTP draft off) restores with the MTP draft off, and the join line names
why and the step it resumes at: the first request that starts at position 0 (the draft's store below the restored
positions cannot be rebuilt without the target's hidden rows, which such a state does not hold, and the target's rows
would have to be run again to make them: the work the restore was to save). The off draft says so where a client reads it:
`GET /slots` gives the slot `draft: "off"` and `draft_why`, and the `timings` of the request that ends on the sequence carry the
same two fields, with the word `no-side` (the state carries no draft side), `other-kind` (its side is another kind of draft's,
a lookup's), `saved-off` (it was saved with its draft off: a save made while the draft is off carries the mark on to every
state restored from it) or `cut`, `logits-row`, `image`, `no-join` (a call after the restore left the draft behind) or
`no-room` (the state was saved after the draft's store could not be given memory for its pages); the fields
are absent while the draft drafts, and an erase or a request that starts at position 0 turns it on. The server runs on and the
ids are the target's either way. `GET /cache/files` lists each entry with `draft_side`: `none`, `mtp`, `lookup`, or `unreadable`
where the entry's last bytes cannot be read. After a restore with no lookup side the lookup draft's context starts empty
and refills from the ids fed after the restore (the tail of the prompt and the generation): n-grams of the restored
prefix are not found until then, so the lookup draft proposes from what the request feeds, not from what the file held. A
tail the file's bytes damage is a refusal by
name and never a fault of the engine: a side length past the file, or one that cuts the target's bytes short, or less
than the side (the target then reads bytes left over), a magic that is not `BLDRAFT1` (the same bytes left over), a side
that ends inside its parts, one of no kind byte or of a kind no draft writes. The slot restore answers 400, the cache
load 409 `cache_identity_mismatch`, and the server stays up. **A refused restore leaves the slot as it was** when the
bytes are refused from memory: the slot file's engine part is read to host memory first (transiently one copy of the state,
beside the cache's own bytes), and the target's header and length and the draft's side are checked before the engine is
touched, so a damaged tail, a short file or a side that does not fit is a 400 and the slot holds the positions it held,
and a request that continues them reuses them. A refusal by the target's own restore after those checks (it reads the
bytes and fails) leaves the slot empty, and so does any refusal of an engine that cannot read a state from memory
(`Engine::reads_saved` false: it is streamed from the file; no engine that serves today); the answer is the same 400.

A Qwen4 (`qwen4exp`) sequence is saved by the same rule, in the form `qwen4exp-seq-v1`: a 104-byte header on the real
model (the tag, the version, the layout's words, the cache's rows, the positions and a flag byte a layer), the PLE conv ring
whole (17 rows of 8,192 `f32`, 557,056 bytes) and the PLE hash's history (its `n_gram − 1` = 2 ids, the host side of the
PLE input, carried and checked against the position and the vocabulary at the restore), then each layer in order. A delta
layer (30 of the real model's 40) carries its recurrent state (32 × 128 × 128 `f32`) and its conv ring (11 rows of 8,192
`f32`) whole, 2,457,600 bytes, the same at every position since they are the sequence summed into a fixed size. A
selecting-attention layer (10 of 40) carries its raw indexer key ring whole (11 rows of 128 `f16`, 2,816 bytes: the keys of
a pool still being filled), the pooled keys of the complete pools only (rows `0 .. positions / 4`, 256 bytes a pool) and the
K and V rows of both key heads for positions `0 .. positions` (2,048 bytes a position): rows at or past the position are
no key any score reads, so they are not in the file and a restore leaves them as the reset left them. A state is then
74,313,328 bytes (the fixed part) + 21,120 bytes a position [derived from the layout, not measured]: **1 position
74,333,808 bytes, 100 positions 76,425,328, 8,192 positions 247,328,368, 32,768 positions 766,373,488** (the four-layer cut
the gate runs, 3 delta layers and 1 selecting one: 7,934,796, 8,143,948, 25,234,252 and 77,138,764), the arithmetic pinned
by `a_state_is_its_fixed_part_and_its_rows` in `arch/qwen4exp/state.rs`. A restore resets the session, writes exactly
those rows and stores, and leaves the session where a straight run of the same ids would be, with no checkpoint below it.
The form carries no draft state (the Metal Qwen4 session takes no draft) and no image: a sequence that holds an image is
not saved (the save is refused by name and the server notes the skipped copy and goes on), and a restore resets whatever
images the session held; a sequence of text alone is saved and restored the same whether the session takes images or not.
A family whose session keeps no byte form of its sequence (none does today) would refuse `--cache-ram` and
`--slot-save-path` by name at the start (exit 64, before any model is loaded and, for a catalog name or `-m`, before
anything is fetched; an `--hf` repo's family is known only after its download), and its server would answer the cache and
slot routes with a 501 that says so.

A server started with no `--ctx-size` fits its context to the memory free at that start, so the same command can open two
contexts on two days, and a cache file saved under one is refused under the other (`cache_identity_mismatch`, field
`ctx`; the answer names both contexts and the `--ctx-size` that opens the file). Give `--ctx-size` when a file is to
outlive a start.

**Looking at the cache, and emptying it.** What the server keeps of past requests is of two kinds, each with an id:
a slot's held sequence on the card (`s0`, `s1`, …) and a saved state in the prompt cache (`p0`, `p1`, …; an id is
not given again after its state leaves). `GET /cache` lists them with their tokens, host bytes (a state's; a slot's
is `null`, the card is not asked), the seconds they have idled and the seconds left of `--cache-ttl`, and the prompt
cache's use against `--cache-ram`:

```json
{"object": "cache",
 "ram": {"limit_bytes": 1048576, "used_bytes": 56, "pinned_bytes": 0},
 "ttl_s": 600.0,
 "gave_back": null,
 "entries": [
   {"id": "s0", "kind": "slot", "slot": 0, "tokens": 10, "bytes": null, "state": "idle",
    "age_s": 0.002, "ttl_left_s": 599.998},
   {"id": "p0", "kind": "prompt", "tokens": 10, "bytes": 56, "name": null, "parent": null,
    "parent_alive": null, "pinned": false, "shared_bytes": null, "own_bytes": null,
    "age_s": 0.003, "ttl_left_s": 599.997}]}
```

`state` is `idle` for a slot that holds a sequence or nothing, `running` while a request runs on it (its tokens are the
request's so far; no idle time) and `held` while a slot action holds it. `ttl_s` and `ttl_left_s` are `null` with no
`--cache-ttl`, and a slot that holds nothing idles from nothing (`age_s` `null`). The listing is the engine thread's
published view and never calls the engine, so it answers while a generation runs. It carries no prompt text or ids. A
key of `read` scope may call it. `/metrics` carries the same totals as `prompt_cache_bytes`, `prompt_cache_entries` and
`prompt_cache_limit_bytes`.

**One model of a named cache.** The routes below speak of one thing. A named cache is an entry of the prompt cache
with a `name` (one rule, below), pinned (it leaves only by its name or id), and perhaps a `parent` (the cache it was
forked from). `POST /cache/fork` makes one and a request's `cache` field starts from one. `POST /cache/clear` drops
one. `POST /cache/save` writes it to a file and `POST /cache/load` makes it again in a server that was never given the
fork: with the same name, its pin, its parent (while the parent is loaded), its `label`, its `appended_tokens` and
its conversation, so that the `cache` field serves it as it served the fork's own. A cache made from a raw prompt or a
slot's sequence has no conversation, before and after a save. The errors of the fork routes are the first table below,
those of the file routes the second.

**Named caches are pinned states.** A prompt-cache state may carry a `name`, a `parent` (the name of the cache it was
made from) and `pinned`; a named state is pinned, and there is no second store. A pinned state is exempt from the three
things that drop a state: the byte budget's LRU, `--cache-ttl` (its `ttl_left_s` is `null`; it never wakes the
expiry), and a newer state of the same conversation (which replaces an unpinned state that it extends). The room the
card's staging pool asks for is not made of a pinned state either. Its bytes count against `--cache-ram` all the same
(`ram.pinned_bytes` is their part of `used_bytes`). A name is 1 to 128 bytes, one rule everywhere a name is made or read,
and a plain file name: no space (any Unicode whitespace) at either end, no leading or trailing dot and no `..`, none of
`/ \ : * ? " < > |` or the look-alikes of the dot and the slashes (U+FF0E, U+2215, U+2216), no control character, not
U+FFFD. It has no formatting character, that is, none of Unicode's category Cf (zero-width characters, bidirectional
marks, the soft hyphen, U+FEFF, the tag characters): the zero-width joiner and non-joiner (U+200D, U+200C) are
refused too, so an emoji sequence joined by ZWJ is not a name. It has no other invisible character either (U+034F,
the Hangul fillers, the variation selectors including U+FE0F, the blank Braille pattern, and the like). A name is
composed: no combining mark (U+0300 to U+036F) and no conjoining Hangul jamo, so a decomposed `é` or `한` is refused
with a message that tells the client to send Unicode normalization form NFC (a letter that has no composed form, such as
a `q` with an acute accent, cannot be in a name). Inside a name the only white space is the space U+0020 (a no-break
space, an ideographic space or a line separator is refused). It is not a Windows device name (`NUL`, `CON`, `COM1`,
`CONIN$`, `CONOUT$`, and the like, with or without an extension: what comes before the first dot decides, so
`nul.tar.gz` is `NUL`) on any platform, since a name travels between machines. It is not spelled like an id (`p` or `s`
and digits, as in `p3`, `s0`), and it is unique, with letter case ignored: `Base` and `base` are one name (one file on
macOS and Windows), the second is `cache_exists`, while a lookup by name stays exact. Making a pinned state that does not fit beside the pinned
ones is refused by name, `cache_over_budget`, and no pinned state is evicted for it; the other refusals are
`cache_name_invalid`, `cache_exists` (the name is taken) and `cache_busy`. `parent_alive` says whether the parent is
still in the cache: it is `false` once the parent was cleared or overwritten, or was not loaded with a child loaded from
a file (a child holds its own state, so it stays) and `null` for a state with no parent. `shared_bytes` is what a state shares with its parent and `own_bytes` the
rest; a host state is a flat copy and no seat reports sharing yet, so both are `null`, never 0. A pinned state the
engine will not take back for a request is dropped only when the refusal is final for that state (its model, layout or
bytes are not ones this engine takes); a refusal that may pass (an engine that answers a state with no room now, or a
failed read, so) leaves it cached. No seat answers a resume that way today: a seat's refusal at a resume is final, or
it is an engine failure, which ends the server. A pinned state whose copy failed is gone for good. Either way the request runs from a full prefill, its `timings` carry
`cache_refused` saying which, and the log line names the cache. A named state is made by `POST /cache/fork` and used by the `cache` field of a chat request, both below.

`POST /cache/clear` drops what its body names, and a body that names nothing is a 400, so an empty body never clears
everything. One selector: `{"all": true}` (every unpinned state and every slot's sequence), `{"kind": "prompt"}`
(every unpinned state), `{"kind": "slot", "slot": 0}`, `{"ids": ["p1", "s0"]}` and `{"names": ["base"]}` (the last two
may be given together). A pinned state leaves only by its name or id, or with `{"all": true, "pinned": true}`;
`{"all": true}` and `{"kind": "prompt"}` leave it, and `left_pinned` says how many they left. `pinned` is a boolean
beside `all` and nowhere else. A list holds at most 4,096 ids or names (a 400 names the cap), an id is spelled as
`GET /cache` lists it (`p7`, never `p007`: a 400), and one named twice counts once. Clearing a parent leaves its children,
which hold their own state; `orphaned` names the ones left with their parent gone.

```json
{"cleared": [{"id": "p0", "kind": "prompt", "name": null, "pinned": false, "tokens": 10, "bytes": 56},
             {"id": "s0", "kind": "slot", "slot": 0, "tokens": 10, "bytes": null}],
 "freed": {"host_bytes": 56, "slot_positions": 10, "fragment_memo_bytes": 0},
 "left_pinned": 0,
 "orphaned": [],
 "gave_back": null,
 "timings": {"clear_ms": 0.1}}
```

The tokenizer keeps one more thing of past requests: a memo of the ids of each stretch of text of 64 bytes or more that
lies between two special tokens (two generations, 64 MiB at most, `crates/tokenizer/src/memo.rs`), so that a conversation
sent again is not encoded again. It holds the clients' text, so the cache controls reach it. `GET /cache` lists it as
`fragment_memo` (`limit_bytes`, `used_bytes`, `entries`, `hits`, `hit_bytes`, `misses`; `null` where a vocabulary keeps
none). `POST /cache/clear` with `{"all": true}` drops it and `freed.fragment_memo_bytes` says how much it held (0 for any
other selector, `null` where there is none). A server whose prompt cache is off (`--cache-ram 0`, or a seat whose default
is 0) starts with its limit at 0 and keeps no text. `--cache-ttl` does not age it: its bounds are its limit and a clear.

`freed.host_bytes` is the prompt-cache bytes that went. `gave_back` is the card bytes the clear's own resets gave back
to the pool by `--kv-giveback reset` (below): `null`, not 0, on a seat that has no give-back, and 0 where it has one and
the flag is off or the reset owed nothing. The number is read from the seat's own total before and after the clear,
so it counts what this clear gave back and never what earlier requests did. The seat's total is read where it stands
whatever moved it (a reset, a cut to position 0, a restore), not kept at the last reset command. `GET /cache` carries
the running total as its own top-level `gave_back` (the engine's whole life so far, as of the last publish; `null` on
a seat with no give-back). An id or a name
that names a state no longer in the cache is a 404 and the clear drops nothing, even of the others it named. A clear of
one slot (`{"kind": "slot", "slot": 0}`, or ids of one slot) whose slot runs a request is a 503 at once with
`Retry-After: 1`, as the slot actions answer, and the message says what holds the slot: `slot 0 is processing a
request`, an action still running on it, or requests waiting for it. A clear that needs every slot free (`{"all": true}`
and `{"kind": "prompt"}`, since a state's copy may still be landing, and `POST /residency/reset`) waits for them: from
then on the server admits no new request (those that arrive queue behind the clear and run after it, in the order they
came), the requests already running finish, and when every slot is idle the clear runs and admissions go on. It waits at
most 30 s. Past that it is a 503 with `Retry-After: 1` that says the slots did not fall idle in 30 s, nothing ran, and
what still ran (`slot 0 is processing a request`); the requests queued behind it are not failed and the admissions are
open again. So a long generation delays a clear by what it has left, and the requests that come meanwhile by the same,
and a clear that meets one longer than 30 s is a 503 to try again. On an engine whose slots take turns the requests
already admitted still take their turns and the clear runs after the last of them; one call clears one slot (or the
prompt cache): `all`, or ids of several slots, is a 501 that says so. It needs `admin` scope. With no API key it
answers a loopback peer only, as `/shutdown` does, and any other peer gets the same 403 (`permission_error`) that says
so; with keys the key's scope is the gate and the peer does not matter. `GET /cache` is open to any peer, as before.
The loopback rule reads the TCP peer, nothing else: behind a reverse proxy on the same host every peer is loopback, so
it lets through whatever the proxy forwards. Set a key there.

**Session cache release (`cache_release: 1`, `cache_key`, `POST /cache/release`).** A client running bounded sessions
(such as a coding agent's one-shot run or closed chat) can tag its requests with a random top-level `"cache_key"`
(1–128 bytes of `[A-Za-z0-9_-]`) on `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/completion` or
`/v1/completions` (invalid shapes answer 400 naming `"cache_key"`). `GET /props` advertises `"cache_release": 1`. The
key alters no prompt token or output; it marks the prompt-cache states and slot sequences the request leaves behind.
When the session ends, `POST /cache/release` with `{"cache_key": "<token>"}`:

- Removes the key's claim from every unpinned prompt-cache state ("claims + one trunk"): states whose claim set becomes
  empty drop, except the shortest candidate when no remaining entry covers its shared prefix, which stays as an
  unclaimed trunk so subsequent sessions still restore the common system + tools head. Pinned/named states and unclaimed
  states are never dropped.
- Erases idle slots whose last writer carried the key through `Slot::erase` (taking `--kv-giveback reset` when
  enabled), and marks any busy slot of that key for deferred release when it finishes — returning 200 immediately with
  `"pending": K`, never waiting 30 s and never returning 503 for its own busy slot.
- Is idempotent (an unknown or already-released key answers 200 with zeros):
  `{"released": {"states": N, "slots": M}, "freed": {"host_bytes": B, "slot_positions": P}, "gave_back": G|null, "pending": K}`.
- Requires `inference` scope when API keys are set, keeps `cross_origin_write` refusal for foreign `Origin` headers
  when no key is set, and has no loopback-only restriction. `/metrics` counts releases and freed work under the
  `llamacpp:` prefix (`llamacpp:cache_releases_total`, `llamacpp:prompt_cache_released_states_total`,
  `llamacpp:prompt_cache_released_bytes_total`, `llamacpp:slot_sequences_released_total`, and
  `llamacpp:slot_positions_released_total`).

**Fork: a named cache made from a prompt.** A bulk job sends one long prefix (instructions, examples, even example
images) and many short items after it. `POST /cache/fork` runs the prefix once and keeps its state as a named, pinned
cache; each item then names it (the `cache` field, next) and pays for its own rows. `base`, then `base+examples` forked
from it, then `base+examples+task` forked from that are three forks: appending is a fork with more text. Nothing edits a
cache: to change one, fork a new one, or make a cache of the same name with `overwrite`.

```json
{"name": "base+ex", "from": "base", "label": "router, one image example",
 "append": {"messages": [{"role": "assistant", "content": "Ready."},
                         {"role": "user", "content": "Example, class D: ..."}]},
 "chat_template_kwargs": {"enable_thinking": false}}
```

- `name` follows the name rule above (a 400, `cache_name_invalid`, otherwise). `from` is a cache's name, `{"slot": i}`
  (what slot `i` held at the end of its last prompt: the prompt's positions, not its answer's) or absent (a fork from
  nothing). What a fork from a slot does depends on what the seat keeps of the prompt's end. A seat with a dense K/V
  cache keeps every position: the slot is cut back to the end and nothing is fed again. A seat with a recurrent store
  keeps a position only at a checkpoint (the server's prompt call takes its last one a position before the prompt's
  end): the slot is cut back to the last checkpoint and the prompt's ids past it are fed again from the slot's own ids,
  one id after a request's prompt, which the fork's `timings.prefill_ms` shows. A seat that keeps none of the prompt (an
  engine that cannot cut its cache back at all, or has no checkpoint below the prompt's end) is refused, 409
  `cache_slot_unavailable`: feeding the whole prompt again is
  what a request of the client's own does, and a fork would run it in one call on the engine thread that no client can
  cancel. The same 409 answers a fork whose positions to feed again hold an image, which a slot does not keep a feed
  for, and one whose reuse of the slot's rows kept fewer positions than the cut (a cached state the engine could not
  take back) with an image past them; the second leaves the slot holding nothing. `append` is `{"messages": [...]}`,
  rendered by the chat template and tokenised exactly as a chat request's
  messages are, images included, with no generation prompt at the end; or `{"prompt": "text"}`, tokenised as a
  `/completion` prompt is, with no template. It may be left out only when `from` is a slot (the fork is the slot's
  prompt as it stands). A fork from a name needs something to append that renders at least one position.
- `tools` and `chat_template_kwargs` are read as a chat request's are and kept with the cache; a child inherits its
  parent's and may add to them. `label` is free text of at most 256 bytes (`LABEL_MAX` in `crates/serve/src/fork.rs`) that
  `GET /cache` shows. `overwrite: true` replaces a cache of that name; its children stay, with `parent_alive` false.
  Any other field is a 400.
- A cache made from `messages` keeps them (and its `tools` and `chat_template_kwargs`), so an item can be the new
  messages alone. A cache made from a prompt or a slot keeps none, and messages cannot follow it (409,
  `cache_no_messages`): append a prompt, or send items as whole conversations (`require`, below).
- The conversation the cache keeps is bounded: 4 MiB of JSON for one cache (`MESSAGES_MAX_BYTES` in
  `crates/serve/src/forkjob.rs`, the bound one entry of a cache file holds, so a cache a fork made can always be saved)
  and 256 MiB for all named caches together (`MESSAGES_TOTAL_BYTES`, same file), a 413 `cache_messages_too_large`
  otherwise, answered when the fork is asked and before a position is fed. Send smaller images or fewer messages. `GET /cache` shows each cache's `message_count` and `messages_bytes`
  and never the messages or the ids.
- End the conversation of a fork with a user message (examples inside one user message, or the last assistant turn left
  out). A chat template may write an assistant turn differently once a message follows it (Qwen's, for the reasoning
  block), so no item could start from such a fork; the fork says so at once, a 409 `cache_prefix_unstable` with the
  position where the two renders differ, and nothing runs.
- It takes one slot and waits for it as a request does: it polls for a free slot every 20 ms (`POLL` in
  `crates/serve/src/fork.rs`) up to 30 s (`RESERVE_WAIT` in `crates/serve/src/sched.rs`), then answers 503
  `cache_busy` with `Retry-After: 1` (`RETRY_AFTER_SECS` in `crates/serve/src/api.rs`), having run nothing. A fork from a
  slot waits for that slot alone. A fork behind a queue of requests waiting for slots may wait the whole 30 s.
- Its prompt runs as a request's prompt does, through the same loop. While another slot is generating or reading a long
  prompt, on a seat that runs a long prompt in parts (section 3), the fork's prompt runs the same parts, in turn with
  the other prompts' and with a decode round of the other slots between each two, so no other stream waits out the whole
  prompt; the client leaving between two parts ends the fork
  (`cache_fork_cancelled`, the slot reset, nothing kept). On any other seat, or with every other slot idle, the prompt
  is fed in one go, and the other slots wait for it as they do for a request's prompt.
- The context's bound is read on the engine thread, where the prompt end of a slot parent is known: a fork that would
  pass it (the slot's prompt and what is appended) is a 400 `cache_too_long`, whatever the tail alone holds. Every
  other failure of the engine during a fork is fatal, as in any request: the engine's errors carry no kind, so the
  server cannot tell a declined call from a faulted device, and it does not go on serving after a fault.
- A fork that fails leaves nothing. What can be known before the engine moves is refused first (the name, the parent,
  the bounds, the room); a failure after that erases the slot's sequence, so no half-fed state is left in it, and no
  entry is made. With `overwrite`, the cache being replaced stays until the new one is placed, and a refusal leaves it.
- It needs `admin` scope, and with no API key a loopback peer, and the `Origin` rule below applies, as for
  `POST /cache/clear`.

The answer:

```json
{"name": "base+ex", "id": "p1", "parent": "base", "label": "router base with one image example",
 "tokens": 2169, "appended_tokens": 81, "bytes": 304510368, "pinned": true,
 "timings": {"restore_ms": 0.027, "encode_ms": 45.168, "prefill_ms": 50.985, "snapshot_ms": 43.415}}
```

(A reading from `tools/ref/fork-bulk.sh`: Qwen4-35B-A3B UD-Q4_K_XL with its mmproj on one RTX 5090, a 224x224 image,
the parent `base` of 2,088 tokens. No lease: a side reading, not a result.)

`tokens` is the cache's whole length and `appended_tokens` what this fork added to its parent's. `restore_ms` is the
parent's state coming back, `encode_ms` the engine's time in the prompt calls that carry an image (the encoder and those
calls' rows; 0 for a text-only fork), `prefill_ms` the rest of the fork's prompt time and `snapshot_ms` the copy into the
cache. The state counts against `--cache-ram` as every pinned state does, and a fork
that does not fit beside the other pinned states is refused by name (413 `cache_over_budget`) without evicting any
of them: give `--cache-ram` room for every named cache's `bytes` and for the unpinned states beside them. `GET /cache`
lists the tree: a fork-made entry also carries `label`, `appended_tokens`, `message_count`, `messages_bytes` and
`children` (their names).

**A request that starts from a named cache.** The `cache` field of `POST /v1/chat/completions` and `POST /v1/messages`:

- `"cache": "base+ex"` (the item form): the request's messages are the item alone. The server renders the cache's
  messages followed by the request's through the normal path and checks that the ids start with the cache's. Send the
  item's own `tools`, `chat_template_kwargs` and sampling; a request whose render does not start with the cache's ids
  (a different `tools`, `chat_template_kwargs` or system prompt, which come first in the render) is a 409
  `cache_prefix_mismatch` with `first_diff_pos` and `entry_tokens`, and no position is fed. On the Messages route leave
  out `system`: the cache carries it, and a request with both is a 400 `cache_system_unsupported`.
- `"cache": {"name": "base+ex", "require": true}` (the whole-conversation form): the client sends the whole
  conversation, as it would to a server with no cache. After reuse the request must have kept at least the cache's
  `tokens` positions, else a 409 `cache_miss` names the number it kept. A conversation that does not start with the
  cache's ids is the same 409, before any position is fed. Use it for a cache made from a prompt or a slot, or to keep
  one client for servers with and without the field.
- `"keep": true` inside the object asks for the request's own end state to be saved as any request's is. The default
  for a request that starts from a named cache is not to copy its end state: an item's tail is read by nobody, and its
  copy would hold the slot. (The log prints `cache skip ... the request started from a named cache`, and `/metrics`
  counts it in `prompt_cache_snapshots_skipped_total`.) The cache's own state is never touched by an item.
- A request that names a cache never falls back to a full prefill without saying so. A cache that is not there is a 404
  `cache_not_found` (the message points at a name that differs in letter case only); one the engine will never take back
  is a 410 `cache_lost`, and the cache is dropped; one it could not take back now is a 503 `cache_unavailable` with
  `Retry-After` and the engine's reason, and the cache is kept. In all three no request ran and no position was fed.
  A request with no `cache` field keeps the fallback of the start of this section, tagged in `timings.cache_refused`.
- The field is refused on a route that has no named-cache path (`/completion`, `/v1/completions`, `/v1/responses`) with
  a 400 `cache_unsupported_route`, and a server with no prompt cache (a seat that has none, or `--cache-ram 0`) answers
  every fork and every request that names a cache with a 501 `cache_unsupported`.
- It composes with `n` above 1 (each choice starts from the cache and feeds the item's rows, never the cache's
  positions again), `stream`, `tools`, `response_format` and `scores`; the mock-engine gates (`just gate-serve`) run
  each of them over a named cache and compare the answer with the same conversation sent whole.

The errors of the two routes, with the work they cost the engine:

| code | status | when | positions fed |
|---|---|---|---|
| `cache_name_invalid` | 400 | a name the name rule refuses (`name`, `from` or `cache`) | 0 |
| `cache_exists` | 409 | `name` is taken and `overwrite` is not set | 0 |
| `cache_not_found` | 404 | the parent or the named cache is not held | 0 |
| `cache_over_budget` | 413 | the new pinned state does not fit beside the others; none is evicted | 0 when the pinned states already fill the budget; else the fork's own rows, then the slot is erased |
| `cache_busy` | 503 | no slot was free for a fork in 30 s | 0 |
| `cache_unsupported` | 501 | the seat runs no prompt cache, or `--cache-ram` is 0 | 0 |
| `cache_too_long` | 400 | the fork would not leave room in the context: the whole prompt, a slot parent's prompt end included (`tokens`, `ctx_max`, `parent_tokens`, `appended_tokens`) | 0 |
| `cache_no_messages` | 409 | messages follow, or an item-only request names, a cache that kept none | 0 |
| `cache_messages_too_large` | 413 | the conversation is past 4 MiB for one cache or 256 MiB for all; or, on `POST /cache/load`, a file's conversations pass the 256 MiB with those held | 0 |
| `cache_prefix_unstable` | 409 | the template writes the fork's end differently once a message follows | 0 |
| `cache_prefix_mismatch` | 409 | an item's render does not start with the cache's ids (`first_diff_pos`, `entry_tokens`) | 0 |
| `cache_miss` | 409 | a whole-conversation request kept fewer positions than the cache holds, or does not start with it; with `cache_prompt: false` the message says that is why | 0 |
| `cache_system_unsupported` | 400 | the Messages route's `system` beside `cache`: the cache holds its system prompt, so fork it with the system message among the messages and leave `system` out | 0 |
| `cache_fork_cancelled` | 499 | the client of a fork left while its prompt ran as calls; the slot is reset and nothing was kept (no one reads the answer) | the calls that ran |
| `cache_lost` | 410 | the engine will never take the cache back; it is dropped | 0 |
| `cache_unavailable` | 503 | the engine could not take the cache back now; it is kept (`Retry-After`). A fork's snapshot that holds other positions than the fork does is refused with it, without `Retry-After`, nothing kept. So is a fork whose slot the card has no memory for (section 3) | 0; for the snapshot, the fork's rows, then the slot is erased; for the slot, the rows that ran before it, then the slot is erased |
| `cache_slot_empty` / `cache_slot_unavailable` | 409 | a fork from a slot that holds no prompt; whose engine keeps none of its prompt; or whose positions past what the engine keeps of it hold an image (the message names both counts and the image's positions) | 0; when the reuse fell below the cut with an image past it, the slot is erased |
| `cache_unsupported_route` | 400 | the `cache` field sent to a route that has no named-cache path | 0 |

**Slots.** On `--parallel N`, N requests that name one cache run at once, each on its own slot. A pinned state is what a
request that shares its ids picks among equal states (`crates/serve/src/promptcache.rs`, `best`), and a slot whose own
sequence shares more than the cache (a slot that ran an item before) is used as it is. On the Qwen3.8 seat the slots
share the cache's prefix pages (the card holds the prefix once, and each slot adds its recurrent state and its own
rows); on every other seat each slot restores the cache from its host copy, so the card holds N copies of the prefix and
`--parallel N` costs N times the prefix's K/V bytes. Size `--ctx-size` and `--parallel` for that before a long prefix.

**A bulk recipe.** Make the cache, run the items by name, clear it.

1. Fork the base: `POST /cache/fork` with `{"name": "router", "append": {"messages": [{"role": "system", ...},
   {"role": "user", "content": "...the rules, the examples, then the tickets follow."}]}}`. If examples or a task come
   later, fork them from it (`"from": "router"`). End each fork's conversation with a user message.
2. Send each item as a chat request with `"cache": "router"`, `messages` the item alone (it may start with the
   assistant turn that answers the user message the fork ended with), `temperature` 0 for a reproducible answer, a
   `response_format` of type `json_schema` whose enum is single-token labels (letters or digits), and `"scores": true`
   (section 11.5): `p` of an `X` for "none of these" is the model's own abstain probability, and `mass` says how much
   weight the labels held. A client sends one request per item, the same way, and reads `choices[0].scores[0]`. Two at
   a time on `--parallel 2`, more with more slots.
3. An item's `timings` says what it cost: `cache_n` is the cache's `tokens` (more if its slot already held more of
   the same prefix) and `prompt_n` the item's own rows. An image in the cache is encoded by the fork alone; an item
   that names the cache decodes and prepares the image again from the cache's messages on the request thread (a hit in
   the prepared-image cache, `prepared_image_hits_total`), and the engine's encoder does not run for it.
   A reading from `tools/ref/fork-bulk.sh` (Qwen4-35B-A3B UD-Q4_K_XL, one RTX 5090, `--parallel 2`, a 2,169-token cache
   with one image, 20 tickets of 22 to 36 rows, no lease, so a side reading and not a result): the engine's time for an
   item (`prompt_ms + cache_ms + predicted_ms`) had a median of 32 ms when its slot already held the cache's end, 83 ms
   when every slot was erased first (the entry restored from the host, 29 ms for 305 MB, and the 36 rows cut into two
   prompt calls at the first message end, 53 ms), and 66 ms for the same item sent whole to a server whose own prompt
   cache held the prefix; the first whole request, with nothing held, took 235 ms to prefill. Two items at a time share
   the engine, so an item's wall time is about twice its own.
4. `POST /cache/clear` with `{"names": ["router"]}` when the job is done. Children outlive a cleared parent.

`--cache-ram` must hold every named cache's `bytes` (`GET /cache`) beside what the job's other requests save. Items
skip their own end states by default, so a bulk job does not fill the cache with them.

**Cache files.** A named cache (or a slot's sequence, under a name) can be written to a file in `--slot-save-path DIR`
and read back by another server process, so a long prompt (instructions, examples, a document) that was prefilled once
is an asset that survives a restart. A cache a fork made keeps in the file what the fork made (see "One model of a named
cache"). The folder is `--slot-save-path` (the one flag a file asks for), and a server without one
refuses the four routes with a 501 `cache_dir_not_set`. A file is `DIR/<name>.bcache`; the name follows the entry
names' rule (one plain file name: no path, no `..`, no `.bcache` of its own, NFC, no invisible, bidirectional or
combining character, no device name, not spelled like an id) and `Work` and `work` are one name, as they are one file
on macOS and Windows: a save under one while the other exists is `cache_exists`. `/slots` keeps its own format and
routes.

`POST /cache/save` takes `{"file": "work", "names": ["base"]}`, `{"file": "work", "all": true}` (every named cache) or
`{"file": "work", "slot": 0, "name": "base"}` (the sequence slot 0 holds, saved as a cache under that name), and
`"overwrite": true` to replace a file that exists (else a 409 `cache_exists`). A name listed twice in `names` is a 400
`cache_name_duplicate`. An unnamed prompt-cache state is not kept in a file: `all` leaves them out and
`unnamed_left_out` says how many.

```json
{"file": "work", "file_name": "work.bcache", "bytes": 1103, "dir_synced": true, "unnamed_left_out": 0,
 "entries": [{"name": "base", "tokens": 61, "bytes": 536, "kind": "slot"}],
 "timings": {"gather_ms": 0.056, "engine_ms": 0.006, "copy_wait_ms": 0.0003, "write_ms": 0.294, "fsync_ms": 14.486}}
```

(The values are one run on the mock engine.) `engine_ms` is the time the engine thread spent on the save, the one
term that delays other requests; `copy_wait_ms` is how long the connection waited for a slot's copy to land on its
copy stream, `write_ms` the writing of the bytes and `fsync_ms` the syncs and the rename.

`POST /cache/load` takes `{"file": "work", "names": ["base"], "overwrite": false}` (`names` and `overwrite` are
optional; a `verify` field is a 400, since the one read pass checks every chunk's crc32 before any byte reaches the
engine). The entries come back as named, pinned caches, so a request whose prompt begins with an entry is served from
it (`cache_n` is the entry's tokens), as after a fork. `skipped` names the entries `names` left out. `evicted` lists the
unpinned states the load threw out to make room (their tokens, bytes and the reason), empty when none left. A name
listed twice in `names` is a 400 `cache_name_duplicate`; a name the cache already has is a 409 `cache_exists` and
nothing was loaded, unless `overwrite` is true, which replaces that cache with the file's entry (the replaced one's id
is gone). `messages_dropped` counts the entries of the file that carry a conversation and no fork's record: the `cache` field
renders from the conversation of a cache a fork made, so a conversation that came from another writer is left behind
and counted, never kept without the record that says what it is. A file saved from named caches keeps the
conversations of the forks among them, and `messages_dropped` is 0. `parent` and `parent_alive` say, for an entry a fork made, which parent the file names and whether this load linked it
(`false` when the parent was not loaded with it or from the same file entry before, or is not the entry the child was
made from); both are `null` for an entry that names none. `prefix_reuse` says whether a request that shares only the front of an entry is served from it: `true` where
the seat's state keeps every prefix, `false` where a seat takes a state whole (see Seats below): then a request must
begin with all of the entry's ids, and one that shares less runs from a full prefill with `cache_n` 0 and no
`cache_refused`, since nothing was refused.

```json
{"file": "work", "loaded": [{"name": "base", "id": "p0", "tokens": 61, "bytes": 260, "prefix_reuse": true,
                             "parent": null, "parent_alive": null}],
 "skipped": [], "evicted": [], "messages_dropped": 0,
 "timings": {"read_ms": 0.009, "insert_ms": 0.064, "engine_ms": 0.032}}
```

`GET /cache/files?after=NAME&limit=N` (read scope) lists the folder's `*.bcache` files by page (`limit` 1 to 4,096,
default 100; `next` is the cursor for `after`): per file its entries' name, tokens, bytes and kind, `loadable`, and
for a file this server cannot load the reason (`mismatch` lists the differing identity fields). It never carries ids,
messages or a path of the server, and it reads only each file's trailer and manifest, so a damaged chunk shows at the
load, not in the list. **`loadable` is the container's identity check and nothing deeper:** the file's family,
architecture, quantization, vocabulary, model digest, context, image encoder and state format against this server's.
The engine's own header at the front of each state's bytes (the seat's architecture, the model file's first shard as a
path, the card and the context its stores were sized for) is read by the engine at the load, so a file from another
model path or card can be `loadable: true` and still be refused there, with `layer: "engine"`. `POST /cache/files/delete`
takes `{"file": "work"}` and removes that regular `*.bcache` file of the folder and nothing else.

The `quant` in a file's identity is a label, not a digest of the bytes. On a CUDA seat it is the GGUF type that holds
the most bytes of the tensors a step reads (`/props`' `engine.model.quant`); on a Mac it is `mlx` for a checkpoint
folder of safetensors, and for a GGUF the file's own `general.file_type` number as `ftype-N` (`unnamed` where the header
holds none), so two files of one label are told apart by the model digest alone.

`/props`' `engine.model.quant` is not that label on a Mac. It states the model as `engine.model` states it on a CUDA seat:
for a GGUF the type that holds the most bytes of the tensors a step reads, and for a checkpoint folder what its
`config.json` says, an MLX `quantization` block's bits and group (`mlx-4bit-g64`; a `mode` other than affine is named,
`mlx-mxfp4-4bit-g32`; a module with an entry of its own in the block is not weighed against the block's default). A folder
whose config has no such block states no `quant`, and the server prints one line naming each fact it leaves out.

*Gates.* `save`, `load` and `delete` take the gates `POST /cache/clear` takes, in its order, from one function: the key
check (401), the key's scope (`admin`, else 403), a request from a web page (a foreign `Origin`, with no API key) is a 403
`cross_origin_write`, and with no API key a peer that is not loopback is a 403 `permission_error`; their preflights are
refused as the clear's is. `GET /cache/files` needs `read` scope, and with no API key a web page's request for it is a 403
`cross_origin_read` (below).

*What a request sees.* A save of a slot reserves that one slot: the slot must be idle with no request waiting for it, else
a 503 `unavailable_error` at once, naming what holds it, with `Retry-After`, as the `/slots` actions answer. A save of
named caches and a load's insert reserve no slot: they read and change the prompt cache alone on the engine thread
between two rounds, so no request is refused or held for them but for the engine thread's own time (`engine_ms` in the
answer). The one-slot-per-request rule is why a save of a slot is the one that can be refused. A `POST /cache/clear` that
needs every slot waits for them as it always did, up to 30 seconds with no request admitted meanwhile, then a 503 naming
what still ran; it meets a load only on the engine thread, in the order the board reserved them, so it finds the loaded
entries whole or not there at all. A load that is reading its file off the engine thread reserves nothing, and requests
run beside it.

*Kept across a restart by itself.* With `--slot-save-path DIR` the server keeps its cache over a restart with no
request: **an orderly stop (SIGTERM or SIGINT, or `POST /shutdown`) writes every slot that holds a state, and every named
cache, to one file, `DIR/restart-ID.bcache`, and the next start over the same `DIR` reads it back before it says
`ready`**, through the code `POST /cache/load` runs (the identity check first, all of the file or none of it). `ID` is
the first 12 characters of the model's digest (the one the file's identity holds), so servers of different models that
share a `DIR` keep a file each. A file of the older name `DIR/restart.bcache` whose digest is this model's is read, and
removed once the next stop has written it under the new name; one of another model is left as it is and the start
says so. A slot's sequence is
saved as the named, pinned cache `restart-slot-N` (`N` the slot's number; `restart-slot-N` and `restart-before-slot-N`
are the server's names: a cache you save under one is the server's to drop or rename at the next stop), so after the start `GET /cache` lists it and a request that begins
with its ids (the prompt and the answer's tokens: a conversation continued as it was) reports them as
`timings.cache_n`. At the next stop an entry of those names that a start restored is **dropped when some slot's ids extend
it** (that slot is the same conversation, later, and its state holds all of it) and **kept when none does**: a restored
conversation that nobody continued stays in the file, beside the slot's state, under `restart-before-slot-N` (a count
after it where there are several) when a slot takes its name, and the stop line names what was kept under a new name. A
cache you named yourself is written as it is. Its particulars:
- **A request running at the signal is stopped first**, then the save runs on the engine thread before the engine
  closes. On slots that take the engine in turns (`--parallel N` on a seat that swaps) the state the engine holds is
  saved as it is and a slot's parked state is written as parked. An engine that cannot snapshot (`Park::Ids`) keeps no
  state for an idle slot, so only the slot the engine holds is in the file; a slot parked mid-request as ids alone is
  named as left out in the stop line.
- **The save is bounded at 60 seconds.** A save that is not done by then is cut short: the stop ends, the file of the
  stop before stays whole (a file is written to a partial name, synced and renamed, so a reader never sees half of one,
  and a partial left by a kill is swept at the next start, whether or not a file is there to read), and the stop line
  says `cache not kept` with a `{"event":"cache_kept","ok":false,"code":"save_timeout",...}` event. A second signal ends
  the server at once with no save. The time is the state's bytes over the drive's write rate, after the copy off the
  card; a state the drive cannot write in 60 seconds is the case the bound is for, and the stop line gives the measured
  milliseconds either way.
- **A stop that arrives inside a long engine call** (a prompt run as one call is the case) waits 5 seconds for the
  engine, as every orderly stop does, and then ends the process: no slot's state was read, the stop line says `cache
  not kept` and the `cache_kept` event says `ok: false`, `code` `engine_busy`. The file of the stop before stays, and it
  is a correct cache, only an older one: the next start restores it and its line says how long ago the file was written
  (`written 2 h 5 min ago`, and `age_s` in the `cache_restored` event). The file is not removed, because an older state
  that holds a long prefix is worth more to the next start than an empty cache, and the age is what keeps it from
  reading as the last stop's.
- **What the stop says.** One line on stderr, `cache keep: kept N entries (T tokens, X MiB) in restart-ID.bcache in M ms`,
  and the same fields in a `{"event":"cache_kept",...}` event on the event stream (`ok`, `file`, `entries`, `tokens`,
  `bytes`, `file_bytes`, `ms`, `left_out`; `ok: false` with `code` and `message` when nothing was kept, and the line
  says why: `--cache-ram 0` (the prompt cache is off), a seat with no cache file, a failed engine, nothing held, no
  state that fits). The start says one line and a `{"event":"cache_restored",...}` event (`found`, `entries`, `tokens`,
  `bytes`, `age_s`, `ms`).
- **What is written fits `--cache-ram`.** The restored caches are pinned and count against that budget, so the file
  holds only the states that fit it, each charged its own bytes as the next start's load charges it, in this order:
  the slots, the caches you named, the server's older entries. A state that does not fit is left out and named in the
  line (`left out: restart-slot-1 (90000 tokens, 3.1 GiB) does not fit --cache-ram 4.0 GiB beside the 0.9 GiB kept
  before it`) and in the event's `left_out`; a file is never written that the next start refuses whole for its size.
  A start with a smaller `--cache-ram` than the stop's is a changed setting and still refuses the file whole, naming
  the budget.
- **A stop with nothing to keep leaves the file as it is** and says so (a cache cleared by the user is not
  written over a file with an empty one; delete it with `POST /cache/files/delete {"file":"restart-ID"}`, the name
  `GET /cache/files` lists). Unnamed
  prompt-cache states (what a request left behind with no name) are not kept in a file; the line counts them.
- **A file that does not match starts empty, and says why.** A file of another model, another `--ctx-size`
  (a server started with no `--ctx-size` fits one to the memory free at that start, which can differ from the stop's),
  another card's state bytes or a seat with no cache file is one line (`cache keep: restart-ID.bcache not restored, the
  cache starts empty: <the refusal>`) and the server starts and serves; the file is left in place and is replaced at
  the next stop that has something to keep. The keep never stops a start.
- **A larger `--ctx-size` keeps the file on the DeepSeek V4.1 seat.** Its state bytes depend on the context only through
  the header's count (a layer's ring holds the sliding window's rows however large the context, and its rows are as many
  as the state's positions), so a server restarted with a larger `--ctx-size` takes a state saved at a smaller one,
  provided the smaller one was at or above the window (a state of a shorter ring is refused by name by the layout check
  inside the state). A smaller `--ctx-size` than the file's is refused by name, with the one to start the server with. Every
  other seat still takes only the context the file was saved in.
- **`--no-keep-cache` turns it off**: no file is written at the stop and none is read at the start (one line says it is
  off). It is on whenever `--slot-save-path` is set; given with no folder it is refused by name, since there would be
  nothing to turn off, and a server with no folder keeps nothing and says nothing of it. A gate or script that stops a
  server and starts another over one folder to compare the two turns it off, or gives each start a folder of its own.
  Every seat that takes `--slot-save-path` takes `--no-keep-cache` (its usage line lists the two together; the seats with
  no folder refuse it as an unknown argument) and so does `bloomery-serve-metal`.

*Restart by hand.* The routes do the same on request, for a state a user chose and a name the user gave:
`POST /cache/save {"file":"work","slot":0,"name":"base"}`, stop the server, start it with the same
model file and the same `--ctx-size` and `--slot-save-path`, `GET /cache/files` (`loadable: true`),
`POST /cache/load {"file":"work"}`, then send a request whose prompt begins with the cached ids: its `timings`
carry `cache_n` of the entry's tokens and `prompt_n` of the rest. **A slot's sequence is what the slot holds: the
prompt and the answer's tokens**, so the next request must begin with both (a conversation continued as it was). On a
seat that takes a state whole (`prefix_reuse: false` in the load's answer) a request that shares only the prompt runs
from the start; to serve a prompt alone, save a named cache made from the prompt (a fork, or a request's `cache` field), by `names`, not the slot.

*What a file holds.* The ids of each entry (so a file is the prompt in token form), its image spans, the engine's state
bytes (the K/V rows and recurrent state of the prompt), the entry's name, parent and kind, and, for a cache a fork
made, its record: the conversation (`messages`, at most 4 MiB for one entry: a conversation past that is saved by no
route and answers 413 `cache_messages_too_large`: a fork's bound is the same 4 MiB, refused when the fork is asked), the `label`, the
`appended` positions and the render fields. A child names its parent by the parent's name and its digest in the file
(a save writes the parent first), so the link is made on a load by what the child was made from, not by a name that
another entry may have taken: the parent is linked when it is loaded in the same call or was loaded from the same file
entry by an earlier one, and a child loaded without it lists `parent_alive: false` and stays so if the parent is
loaded afterwards (clear the child and load it again). A child saved without its parent keeps the parent's name and
no digest, and loads with the parent gone. A load whose conversations, with those the caches already hold, pass
256 MiB together is the same 413, the bound a fork keeps. The container is version 2 (version 1 had no room for the
fork's record): a file of version 1 is refused by name, 422 `cache_version`, naming both versions, and is not read.
The file also holds the identity of the
server that wrote it: family, architecture, quantization, vocabulary size, a digest of the model shards (every
shard's size, and samples of every shard: the first shard's first MiB and sixteen 64 KiB samples, each later shard's
first 64 KiB and four 64 KiB samples, so 1, 8 and 64 shards read at most 2 MiB, 4.19 MiB and 21.7 MiB [derived from
those sizes]; it is a sample, not a hash of the files, so it sees a shard that differs there and not an edit between
the samples; paths and times are no part of the container's identity), the slot
context (`--ctx-size`), the image encoder when an entry holds images, and the state's byte format. It does not hold the
weights, a sampler, a template or the API key. **The engine's state bytes do hold a path: the model file's first shard
as the writing server read it, with the card's name,** so a file is not portable by its container identity alone: a
load on another path or card is refused by the engine (`layer: "engine"`). (Comparing the digest and the file's name in
place of the path is a change to the engines' state header, which the slot files share: not made here.) A file is the
conversation in token form: **it is written as the owner's alone (mode 0600 on Linux and macOS, a link at the name
refused) because the ids are the prompt text.** On Windows the new file takes the access list its folder passes down
(the folder's own ACL is the privacy), and a link at the name is refused as well. A file made at another `--ctx-size`
is refused by name (`cache_identity_mismatch`, field `ctx`): a saved state opens only in a context of the size it was
saved in, and no file is fitted to another. A file's identity carries no engine build: what protects a change of a seat's
byte form is the `state_format` the seat writes (its tag and format number) and the same tag and number at the front of
the state bytes, which the engine checks when it reads them; a seat that changes its layout without raising the number
is not caught by either.

*Writes are all or nothing.* A save writes a temporary name in the same folder (exclusive create, no link followed),
syncs the file, renames it over the target and syncs the folder; a crash or a failed write leaves the old file or the new
one and never a part of a `*.bcache`. A temporary name a dead process left is no file of the list, and the first route
use after a start removes it (never one whose process is alive). A folder that refuses to sync is not a failed save:
`dir_synced` says `false`. The state bytes go through the engine in 4 MiB chunks, so a save of a named cache holds no
copy beyond the chunk, the writer's buffer and the manifest (a 4,096-entry file's manifest stays far under its 16 MiB
bound), and a save of a slot holds one snapshot of that slot for the length of the write. The engine thread is held only
to gather the states and begin a slot's copy, never for the write. A load reads and checks the whole file off the engine
thread in one pass (requests keep running), then takes the engine thread for one step that asks the engine to check and
take each entry's bytes and inserts them all, or none: an entry appears whole or not at all, and bytes read and not
inserted are a buffer that is dropped, so nothing half read ever reaches the engine or a card. One lock per file (its
lowercase name) serialises a save, a load and a delete of that file.

*Refusals.* Each is checked in this order, before any state reaches the engine except where the table says so. The
answers name a file by its own name and never the folder's path.

| `error.type` | status | when | engine bytes touched |
|---|---|---|---|
| `authentication_error`, `permission_error` | 401, 403 | no key, a key without `admin`, or no key and a peer that is not loopback | none |
| `cross_origin_write` | 403 | a request from a web page (a foreign `Origin`) with no API key | none |
| `cache_dir_not_set` | 501 | no `--slot-save-path` | none |
| `cache_unsupported` | 501 | the seat writes no state bytes (`docs/support.tsv`, column `cache_file`) | none |
| `invalid_request_error` | 400 | a missing or mistyped field, or a field the route does not take (`verify`) | none |
| `cache_invalid_name`, `cache_name_invalid`, `cache_name_duplicate`, `cache_path_escape` | 400 | a file name that is not one plain name; an entry name that breaks the name rule; a name listed twice; a link or non-file at the name | none |
| `cache_not_found` | 404 | no such file, or no entry or cache of that name | none |
| `cache_corrupt`, `cache_version` | 422 | a file that is cut, whose checksum fails, that holds two entry names differing in letter case only, or of another container version (this server writes and reads version 2; the answer names the file's and the server's) | none |
| `cache_parent_cycle` | 422 | an entry of the file is its own ancestor: its parent link (name and digest) comes back to it | none |
| `cache_not_a_container` | 422 | the file is an old slot file (what `/slots` saved) | none |
| `cache_entry_unnamed` | 422 | the file has an entry with no name, and a loaded cache is named | none |
| `cache_identity_mismatch` | 409 | the file's model, vocabulary, state format, context or image encoder differ: `differs` lists each field with both values, `file` and `server` carry both identities, `layer` is `container` | none |
| `cache_over_ctx` | 409 | an entry has more tokens than the server's context | none |
| `cache_exists` | 409 | a file name or letter-case twin is taken (and `overwrite` is not set), or a cache name is taken | none |
| `cache_off` | 409 | the prompt cache is off (`--cache-ram 0`), so a load has nowhere to put an entry | none |
| `cache_over_budget` | 413 | the pinned caches and the load pass `--cache-ram`: nothing is evicted, nothing is loaded | none when the entries' sizes show it; else the host copy of each entry was checked and dropped |
| `cache_identity_mismatch` with `layer: "engine"` | 409 | the engine's own head check refuses the bytes (another model file, build, card or layout); the answer carries no path, the server's log has the engine's words | the host copy of the entry was checked, the card untouched |
| `unavailable_error` | 503 | a save of a slot whose slot is held by a request or an action (`Retry-After`) | none |
| `cache_empty` | 409 | a save of a slot that holds nothing; `all` with no named cache | none |
| `cache_disk_full` | 507 | the folder's drive has less room than the save needs | none |
| `cache_failed` | 500 | the engine failed to give or take a state, or a write stopped | none that reached the cache |
| `cache_io` | 500 | the folder or a file could not be opened, read or written (the answer names the file, or "the cache folder"; the cause is the operating system's) | none |

`cache_slot_parked` (409) is a guard in the save of a slot against a slot whose state is parked off the engine; the
board selects the slot before the save, so no request reaches it today. A load that would pass the 256 MiB of
conversations the named caches may keep together answers 413 `cache_messages_too_large` (the fork table below has the
row; no mock can hold 256 MiB of conversations, so the unit tests hold the bound with a claimed number of bytes). A
fork's conversation is held to the container's 4 MiB when the fork is asked, so a save never meets one past it.
`cache_manifest_too_large` is answered by no route: a manifest stays far under its bound.

Two more codes answer a save and are not rows of the table, which is pinned against one mock folder that reaches neither.
`cache_unsavable` (409) is the save of a slot whose sequence has no byte form (an image in it): the target's words
follow, the server stays up and no file is left (`hw_a_save_of_a_sequence_with_no_byte_form_is_a_409_on_both_routes`).
`cache_messages_invalid` (400) is the save of a named cache whose kept conversation is no JSON array or nests deeper
than 64 levels (`MESSAGES_DEPTH_MAX`, `crates/serve/src/cachefile.rs`; the unit tests of `cachefile/tests/fix2.rs` hold it).

*Sizes.* A file is `17 + Σ entries (8 + 32 + 4·tokens + 48·image spans + state) + manifest + 20` bytes
(`crates/serve/src/cachefile.rs:5`: the container; `crates/serve/src/slotfile.rs:3`: the entry's 32 fixed bytes, 4 per
id, 48 per image span; the manifest is 522 bytes for the mock's one entry and 1,680 for the one entry of a two-shard Qwen3.8 file, 300 or so
more per entry; the mock's one entry of 61 tokens is 17 + 8 + 536 + 522 + 20 = 1,103 bytes, of which the state is 260;
Qwen4-35B-A3B UD-Q4_K_XL after an 8,192-id prompt is 17 + 8 + 32 + 32,768 + 431,716,362 + 1,680 + 20 = 431,750,887 bytes). `state` is what
the seat's cached state holds: for the plane bodies `seq_bytes(kv, layers, positions)`
(`crates/gpu/src/checkpoint/planes.rs:348`); for Qwen3.8 the shared state, its recurrent stores and checkpoints, and
the draft's side (`Seq38::bytes`, `crates/gpu/src/arch/qwen3moe/body38.rs`). A load holds each entry's state bytes in
host memory once, off the engine thread, until the engine has taken them (the prompt cache then charges them to
`--cache-ram`), so its peak is the largest single entry beyond the cache's own bytes (on that Qwen4-35B-A3B file the server's peak resident
size rose by 436,297,728 bytes over a load and by 415,936,512 over a save of the slot, read from `/proc/<pid>/status`
around each call).

*Seats.* The seats whose `cache_file` cell is attached in `docs/support.tsv` write and read state bytes (DeepSeek
V4.1, Qwen3.8, Mistral Large 4); the others refuse with `cache_unsupported` and say so in `--support`. A state that a
load put back is kept as the file's bytes, which the seat reads onto the card when a request takes it: Qwen3.8 and
V4.1 take it whole (`prefix_reuse: false` in the load's answer: a request that shares less than the whole state with it reads from the start, and under V4.1's
DSpark draft the request must go the draft's window past it), Mistral Large 4 takes any prefix of it. Not done: a file made at
another context, delta files between entries, images in a seat's file (the encoder identity is not attached on the
seats yet, so an entry with images is refused by name), and startup and exit flags that save and load on their own.

**Not in the routes above:** editing a cache (never: fork a new one); a card-side "no room at resume" that is transient instead of fatal
(`seat_failure` in `crates/gpu-gates/src/bind.rs`, another round's file); running N items in one prompt pass (each item is its own request on its own slot); the seats
that run no prompt cache, which answer 501 (`docs/support.tsv`, column `cache_file`).

**A browser page cannot change the cache or a slot.** With no API key, a request to a route that changes state
(`POST /cache/clear`, `POST /cache/release`, `POST /cache/fork`, `POST /cache/save`, `POST /cache/load`,
`POST /cache/files/delete`, the slot actions `POST /slots/N?action=…`, `POST /residency/reset`, `POST /shutdown`) that
carries an `Origin` header is refused with a 403 (`cross_origin_write`), unless the origin is local: its scheme is not `http` or `https`
(an app's webview, `tauri://localhost`), its host is a loopback address or name (`127.0.0.0/8`, `::1`, `localhost`,
`*.localhost`), or it equals the request's `Host`. A browser sets `Origin` from the page it runs, and a page cannot
change it, so this keeps a page the operator happens to have open from emptying the cache of a server on the same
machine. A request with no `Origin` (curl, an SDK, any client that is not a browser) is not read, so clients of `/slots`
on a network work as before, and the loopback-peer rule above stays on `/cache/clear` alone. The `OPTIONS` preflight of
these routes answers a non-local origin without `Access-Control-Allow-Origin`, so the browser sends nothing. With keys
the key's scope decides and `Origin` is not read. This is a guard against a page, not authentication: a page whose
own name resolves to the server (DNS rebinding) carries that name as both `Origin` and `Host`. With no key, a server
bound to a loopback address refuses that `Host` on these routes too (403, `foreign_host`, by the rule below); one bound
wider takes it, and a key stops that.

**A browser page cannot read what the server holds.** Every answer allows any web page to read it, so that a chat page
can use the server, except here: with no API key, a `GET` of `/slots` (each slot's rendered prompt), `/slots/N`,
`/props` (the engine's settings, the model's path), `/metrics`, `/cache` or `/cache/files` that carries a foreign
`Origin`, by the same rule, is refused with a 403 (`cross_origin_read`) that no page can read, and so is its `OPTIONS`
preflight. A page this server's own address serves, a local page and a client that sends no `Origin` are answered as
before, and with keys the key's scope decides. A server bound to a loopback address (the default) answers these reads
under a name no public DNS answers for: a `Host` that is not an IP address, `localhost` or a name under `.localhost` or
`.docker.internal` (any port) is a 403 (`foreign_host`), and a request with no `Host` is answered. A reverse proxy that forwards the name it was
asked by needs one of three for them: a key (`--api-key`), a `Host` of `127.0.0.1` set at the proxy, or another address
to bind (`--host`, which opens the port to that network). These answers are `Cache-Control: no-store`, so that a page
cannot read one from the browser's cache. Open to every page are `/health`, the model list (names and context, no path)
and a stored response (`GET /v1/responses/{id}`), which a page can only ask for by an id it was given: an id is 128 bits
from the operating system's random source, and no route lists the ids.

`POST /slots/N?action=erase` is llama-server's and stays so: it drops the slot's sequence and does not touch the prompt
cache. Its answer says so: `"prompt_cache": {"touched": false, "entries": 1, "bytes": 56}` is what the cache still
holds.

**`--cache-ttl SECONDS`** drops a prompt-cache state and the sequence a free slot holds once it has idled that long
(`0`, the default, never). A request is never served a sequence past it: when a slot's sequence falls due while a
request waits or a turn runs on an engine whose slots take turns, the slot stays free for that request, which drops
the sequence before its prompt, and when that request leaves before it runs, the next one to take the slot drops it. `/metrics` counts both drops (`prompt_cache_expired_total`,
`slot_sequences_expired_total`) and `cache_ttl_seconds` states the setting from the moment the server answers.

**`--kv-giveback off|reset`** (every K/V-floored CUDA seat: `inkling2`, `qwen38`, `ds41`, `kimik3`, `hy4`,
`glmloop`, `ling33`; `off` by default, `reset` on `glmloop` and `ling33`). On a mixed load the plan spreads the routed experts at a K/V floor (`--kv-floor`, 8,192 positions at the
serving defaults), and a sequence that grows past it takes card room from experts: the residency machine demotes card
experts to the host for its K/V pages (on `qwen38` and `ds41`, where selected K/V planes default to
`BLOOMERY_KV_HOST=spill`, K/V planes spill to host RAM past the card margin without demoting experts unless
`BLOOMERY_KV_HOST=off` or, on `qwen38`, `experts` keeps them on the card or card-only rooms exhaust VRAM; `inkling2`, `hy4`,
`kimik3`, `glmloop` and `ling33` back their K/V rooms on the card). With `off`, a reset leaves the pool as the sequence left it, so the next, shorter request
runs with fewer experts on the card until the server stops, or under `BLOOMERY_KV_HOST=experts` until the room has gone
unused long enough (section 3). With `reset`, the reset that ends a sequence (including
`POST /cache/release` on an idle slot) gives the K/V pages past the floor back, backs the demoted experts' slots again
and copies their experts in from the host, so the next sequence starts with the plan's pool (`POST /cache/release`
reports the restored bytes in `"gave_back"`). Seats without a K/V floor refuse `reset` by name in the support table's
words (`bloomery-serve --support`, `docs/support.md`, the K/V give-back column), and the seven K/V-floored seats refuse
it where the load has no K/V floor or no residency machine (a whole-card or host-only load, e.g. `Qwen4-35B-A3B`
`UD-Q4_K_XL` on an uncapped 32 GB card where all 10,240 experts fit on the card). The seat prints one
`kv_giveback reset wall_ms=` line a reset with the phases of its wall, and the reset's elastic records. On `glmloop` and `ling33` an unset flag is `reset`
wherever the load has both: its long prompts borrow the card's expert slots, and a pool one deep sequence left short
would read every later long prompt with the host. **On the other seats the default stays `off`.** Measured once on one RTX 5090 (600 W), Inkling-2-Small-UD-Q2_K_XL,
`--ctx-size 98304`, place `a`: after a 98,000-token request, the 512-token request ran at 38.534 tok/s with `reset` against
38.540 tok/s on the same server's first request (-0.02 %), and a second 98,000-token request took 573.65 s with `reset`
against 575.21 s with `off` (-0.27 %, inside the pair's 2.4 % noise); one pair, n = 1, `docs/cards/cache046-giveback-pair.card`.
In the same pair the `off` server's 512-token request after its long one ran at 40.189 tok/s, 4.22 % over its own first
request (the card predicted 1.4 to 2.4 % under), so on this pair `reset` was 4.12 % slower than `off` there. A second pair
(2026-12-08, the same card, file and settings, two short requests before the long one and two after it; one pair, n = 1,
`docs/cards/cache046-giveback-pair2.card`) explains it: a fresh server's second 512-token request is about 9.5 % faster than
its first (42.207 against 38.520 tok/s), `reset` puts the machine back in the fresh load's state, and so the first request
after a `reset` is the slow first one again (38.687 tok/s, 3.58 % under `off`'s 40.221 when each is taken over its own
second request) and the one after it is back at the warm rate (42.451 tok/s), while `off` stays under it (40.221, then
39.138 tok/s: 4.7 % and 7.3 % under its second request). What makes the first request on a fresh layout slow is not read yet.
That reset took 1,721.6 ms to restore 2,130,706,432 bytes, which is measured and about 16 times the 107 ms the link's
speed predicts [derived]: the short request after the long one took 7.8 s with `reset` and 5.9 s with `off`. A second
run on the same card and file (one run, no lease; a 98,000-token request, then `POST /cache/clear`) read the reset at
1,677.1 ms and the `kv_giveback reset` line says where it goes: 1,517.9 ms of it is the machine's return to its plan
layout, which sends 1,806 experts that the long request had swapped in back to the host and copies 1,998 seed experts
(21.5 GB) to the card, and only 71.0 ms is the restored slots' own pages. So the cost scales with how far the request
moved the pool from the plan, not with the bytes restored, and the return also drops what the request had learned of the
routing. A matching pair on `qwen38` (2026-12-21, RTX 5090 32607 MiB, driver `615.71.09`,
`Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf`, `--model qwen38 --ctx-size 131072`, `BLOOMERY_KV_HOST=off`,
`kv_floor=8192`, `card_experts=6021`, `host_experts=18555`, `draft=mtp`, `residency=mid-p0-s1`, one pair n = 1) shows
the same mechanism: in `SLSS` order (`S0`/`S1`/`S2`/`S3` D=512 N=128, `L1` D=98,000 N=8), `L1` backed 2,650,800,128 B
of card K/V and demoted 3 slots × 48 layers (144 experts, 362,807,296 B); `reset` unmapped 2,407,530,496 B in 113.9 ms,
re-backed all 362,807,296 B in 21.5 ms, and re-seeded 4,774 experts (14.96 GB) in 945.7 ms (`wall_ms=1081.9 ms`),
delivering `S3` = 99.898 tok/s against `off`'s 91.062 tok/s (+9.70 %) after `S2` paid the reset wall (94.557 tok/s,
2,985 ms wall vs `off` 97.306 tok/s, 1,829 ms; warm `S1` was 140.071 vs 139.732 tok/s). In the agent shape (same card,
driver and file; `cache_key` + `POST /cache/release` after each turn, D=640 short / D=98,000 long), releasing `long_L1`
under `reset` returned `"gave_back": 362807296` in 1,068.8 ms (`unmap_ms=103.3`, `fill_ms=20.3`, `seed_ms=942.5`, 4,753
seed copies) vs 2.7 ms (`"gave_back": 0`) under `off`, with `after_S2` at 113.201 tok/s and prefix-cached `after_S3`
(`cache_n=639`) at 159.056 tok/s (vs `off` 172.850 / 174.153 tok/s), confirming that `off` remains the right default
unless heavy expert demotion dominates subsequent traffic. Live smokes on `ds41`
(`DeepSeek-V4.1-Flash-1214-Q3_K_M-engram-Q8_0`, `BLOOMERY_KV_HOST=off`, `--ctx 65536 --kv-giveback reset`, D=49,152 ->
`POST /cache/release` unmapped 144,703,488 B in 95.1 ms -> S2=99.80 tok/s) and `hy4` (`Hy4-flash-Q4_K_M`, `--ctx 65536
--kv-giveback reset`, D=49,152 -> unmapped 373,293,056 B in 20.7 ms -> S3=56.83 tok/s) verified the remaining seats
live on the same RTX 5090.

**Slot files.** `--slot-save-path DIR` lets llama-server's slot actions save a slot to a file and restore it. The
qwen3 seat refuses it. The folder also holds the cache files and the restart file, whose names end in `.bcache`: a slot
save whose `filename` ends so, in any letter case, is a 400 naming the field, since it would replace one.

**The KV cache format.** `--cache-type-k` (`-ctk`) and `--cache-type-v` (`-ctv`) select the KV cache quantization tier
(`f16`, `q8_0`, `hq4_1`/`q4_1`, `hq4`/`q4_0`, `hq3`/`q3_0`; default `f16`, `hq4` on `glmloop` and `ling33`). For the 4-bit and 3-bit tiers, bloomery
applies a self-inverse randomized Walsh-Hadamard rotation (`R = D · H_d · D`, matching the head/latent dimension: `H_128`,
`H_256`, or `H_512`) in registers before per-block quantization so outlier channels spread uniformly with zero extra
kernel launches or dynamic shared memory.

- **Independent K / V seats (`glimmer`, `flint`, `ergo`, `qwen38`, `qwen3`):** Pass `-ctk` alone to set both planes, or
  `-ctk <fmt> -ctv <fmt>` to keep keys higher precision than values (e.g. `-ctk q8_0 -ctv hq4`). On hybrid architectures
  (`glimmer`, `flint`, `ergo`, `qwen38`, `qwen3`), sliding-window and recurrent state rings stay in lossless `f16`; only
  the full/selecting attention KV planes quantize (including Qwen3.8's QSA sparse attention and in-file MTP38 draft).
  On `qwen38` and `qwen3`, the `BLOOMERY_QWEN3_KV` lever accepts the same single-side or `k/v` pair syntax, and `setup` /
  `load` print `cache=` and `cache_from=flag|lever|default`.
- **Single-latent MLA-512 seats (`ds41`, `glm`, `glmloop`, `ling33`):** DeepSeek V4.1, GLM-5.3-Flash, GLM-5.4 and the attention layers of Ling-3.3-flash (the others keep a state, in `f32`) store one shared
  compressed 512-dim KV latent per token (RoPE keys stay unquantized `f16`), so `--cache-type-k` (`-ctk`) quantizes the
  latent via in-register FWHT-512 (and `--cache-type-v`, if passed, must match `--cache-type-k`). `glmloop` and `ling33` keep it in
  `hq4` where neither flag is given, so that 262,144 positions leave the card more of its experts. What that costs on `glmloop`, over
  the last 511 of 4,096 ids of three texts, against the `f16` cache on the same placement (KL, and how often the first
  token is the same), beside what the placement alone moves (the `f16` cache with every expert on the host):

  | text | `hq4`, the default | `q8_0` | placement alone |
  |---|---|---|---|
  | Korean | 0.0209, 92.4 % | 0.0170, 94.1 % | 0.0163, 93.9 % |
  | English | 0.0108, 96.1 % | 0.0061, 96.5 % | 0.0066, 96.9 % |
  | code | 0.0302, 95.5 % | 0.0195, 97.1 % | 0.0183, 97.1 % |
  | all three | 0.0206, 94.7 % | 0.0142, 95.9 % | 0.0137, 96.0 % |

  Over the three, `hq4` moves the perplexity by +0.27 ± 0.61 %. `-ctk q8_0` moves no more than the placement does, and
  takes 5.2 GB more of the card at 262,144 positions [derived]. `-ctk f16` keeps every bit, for a context up to the one
  its refusal names.
- **Prefix cache (`--cache-ram`):** Snapshots save and restore the quantized planes directly without re-quantizing.

Measured on one RTX 5090 32 GB (see [`numbers.md`](numbers.md#hadamard-rotated-kv-cache-quantization-rtx-5090-32-gb)):
on `Qwen4-35B-A3B` (`--parallel 4 --slot-ctx 262144`, 1M total tokens), KV cache shrinks from `20.80 GB` (`f16`) to
`10.74 GB` (`q8_0`), `8.05 GB` (`q8_0/hq4`, −61.3 %), `5.37 GB` (`hq4`, −74.2 %), and `4.03 GB` (`hq3`, −80.6 %);
on `GLM-5.3-Flash` at `--ctx 131072`, `-ctk hq4` / `hq3` free `1.09–1.20 GB` of VRAM for **+71–78 more GPU-resident MoE
experts** (`1,224 → 1,295–1,302`), lifting decode above `f16` (`25.6–26.5 → 26.6–28.2 tok/s`).

**The prompt batch size.** `-ub N` (`--ubatch-size`) is the most positions one prompt pass runs. On the qwen38 seat it
takes 1 to 4096 (default 4096, also `BLOOMERY_QWEN3_UBATCH`). A smaller size frees card bytes for a context or slot
count the default does not fit and runs long prompts slower; `--plan` prints the card bytes at each size. On the qwen3
and decide seats it applies to a file with no routed experts: unset, the load takes the largest of 4096, 2048, 1024
and 512 the card holds, and one `ubatch` line names the sizes it tried. A routed file there takes
`BLOOMERY_QWEN3_UBATCH` and refuses the flag.

## 7. Settings

### 7.1 The settings file

`bloomery-serve --config FILE` reads a start's flags from one JSON object, so a long start line can live in a file
that people and services share. Each key is a flag's long name without its dashes:

```json
{
  "model-file": "/models/Qwen3.8-Flash-Next-FP4-Local",
  "ctx-size": 65536,
  "parallel": 2,
  "host": "0.0.0.0",
  "api-key-file": "/etc/bloomery/keys",
  "no-mmproj": true
}
```

This starts as `bloomery-serve -m /models/Qwen3.8-Flash-Next-FP4-Local --ctx-size 65536 --parallel 2 --host 0.0.0.0
--api-key-file /etc/bloomery/keys --no-mmproj` does.

- **Values.** A string or a number is the flag's value. `true` gives a switch; leave out a switch that is off. A list
  gives the flag once for each value (`"api-key": ["k1", "k2"]`). A path is read from the directory the server starts
  in.
- **Keys.** Every flag that sets something has a key, its long name: `ctx-size` for `-c`, `device` for `-dev`, `model`
  for `--model`. A key the seat does not take is refused by name before anything is fetched.
- **The command line replaces the file's entry** for the same flag, in any spelling (`-c 4096` replaces
  `"ctx-size"`), and for a flag that sets the same thing another way: `-m` or `--hf` replaces `"model-file"`,
  `--embd-hf` replaces `"embd-model"`, `--no-mmproj` replaces `"mmproj"`, `--embd-no-mmproj` replaces
  `"embd-mmproj"` (and the reverse of each), `-ncmoe` or `-ot` replaces `"cpu-moe"`, and `--place` replaces
  `"device"`, `"split-mode"`, `"tensor-split"` and `"main-gpu"` while those flags replace `"place"`. A catalog variant
  (`"model": "glm:Q8_0"`) is a model source; a bare seat word (`"model": "glm"`) names the seat.
- **One stderr line for each entry** says what it was read as, or which flag replaced it. The line prints the value
  only for `ctx-size`, `ubatch-size`, `cache-ram`, `parallel`, `alias`, `host`, `port`, `api-key-file`,
  `slot-save-path`, `chat-template-file` and the image flags, never a key.
- **The file is read before `--help`**, because it can name the seat whose usage `--help` prints.
- **Refused by name**, before the model is read: a file that is not one JSON object, a key named twice, a key with its
  dashes, a key that asks the start to do something rather than set it (`plan`, `levers`, `help`, `version`,
  `list-devices`, `records-schema`, `support`, `recommend`, `dry-run`, `json`, `config`), `false`, `null`, an object or
  an empty list as a value, a value for a switch, `true` for a flag that takes a value, and `--config` given twice.

### 7.2 Which setting wins

One value a setting, chosen in this order:

1. **The command line.** A flag that stands for a `BLOOMERY_*` lever replaces it: `-ub` replaces
   `BLOOMERY_QWEN3_UBATCH`, `--cache-type-k` replaces `BLOOMERY_QWEN3_KV`, `--autotune` replaces `BLOOMERY_AUTOTUNE`,
   and the placement flags replace the levers they set.
2. **The settings file** (`--config`). Its entries count as the command line's against the variables and levers below.
3. **llama-server's variables.** A `LLAMA_ARG_*` variable is read as its flag (section 7.3), so it also replaces the
   lever: `LLAMA_ARG_UBATCH=48` beside `BLOOMERY_QWEN3_UBATCH=64` runs 48.
4. **The levers**, the `BLOOMERY_*` variables no flag or `LLAMA_ARG_*` variable names.
5. **The seat's default.**

Two cases are not ranked. API keys add: `LLAMA_API_KEY`, `--api-key` and `--api-key-file` make one set, though a
command-line `--api-key` or `--api-key-file` replaces the settings file's list for that flag. Two sources of one thing
are refused by name, never picked between: the model named twice (`-m` beside `--hf`, `LLAMA_ARG_MODEL` beside
`LLAMA_ARG_HF_REPO`, or `BLOOMERY_REF_MODEL` naming another file), V4.1's Engram file named twice (`--ple` beside
`BLOOMERY_V41_ENGRAM` naming another file), `--place` beside a placement flag, and the routed
experts' place named twice.

### 7.3 llama-server's environment variables

Every launcher reads llama-server's variable for each flag it takes, as that flag with that value. The names are the
`.set_env(...)` of each flag in llama.cpp's `common/arg.cpp` (commit f5027fb).

| Flag | Variable |
|---|---|
| `-dev`, `-sm`, `-ts`, `-mg` | `LLAMA_ARG_DEVICE`, `LLAMA_ARG_SPLIT_MODE`, `LLAMA_ARG_TENSOR_SPLIT`, `LLAMA_ARG_MAIN_GPU` |
| `-ngl` | `LLAMA_ARG_N_GPU_LAYERS` |
| `--cpu-moe`, `-ncmoe`, `-ot` | `LLAMA_ARG_CPU_MOE`, `LLAMA_ARG_N_CPU_MOE`, `LLAMA_ARG_OVERRIDE_TENSOR` |
| `-fit`, `-fitt`, `-fitc` | `LLAMA_ARG_FIT`, `LLAMA_ARG_FIT_TARGET`, `LLAMA_ARG_FIT_CTX` |
| `-c`, `--ctx-size` | `LLAMA_ARG_CTX_SIZE` |
| `-ub`, `--ubatch-size` | `LLAMA_ARG_UBATCH` |
| `-cram`, `--cache-ram` | `LLAMA_ARG_CACHE_RAM` |
| `-mm`, `--mmproj` | `LLAMA_ARG_MMPROJ` |
| `--image-min-tokens`, `--image-max-tokens` | `LLAMA_ARG_IMAGE_MIN_TOKENS`, `LLAMA_ARG_IMAGE_MAX_TOKENS` |
| `-np`, `--parallel` | `LLAMA_ARG_N_PARALLEL` |
| `-a`, `--alias` | `LLAMA_ARG_ALIAS` |
| `--host`, `--port` | `LLAMA_ARG_HOST`, `LLAMA_ARG_PORT` |
| `--api-key`, `--api-key-file` | `LLAMA_API_KEY`, `LLAMA_ARG_API_KEY_FILE` |
| `--slot-save-path` | `LLAMA_ARG_SLOT_SAVE_PATH` |
| `--chat-template-file` | `LLAMA_ARG_CHAT_TEMPLATE_FILE` |
| `-m`, `--hf` | `LLAMA_ARG_MODEL`, `LLAMA_ARG_HF_REPO` (`bloomery-serve` only; both set is refused) |

- **The command line wins**, and one line says so. `--place` replaces the variables that name cards
  (`LLAMA_ARG_DEVICE`, `LLAMA_ARG_SPLIT_MODE`, `LLAMA_ARG_TENSOR_SPLIT`, `LLAMA_ARG_MAIN_GPU`).
- **A variable whose flag would be refused** ends the start under the variable's name, for example
  `LLAMA_ARG_SPLIT_MODE=row`.
- **`LLAMA_ARG_CPU_MOE` is a switch**: on for `on`, `enabled`, `true`, `1`, off for `off`, `disabled`, `false`, `0`;
  any other value is refused, where llama-server ignores it.
- **Keys add.** llama-server adds every key it is given, so a variable's keys count beside the command line's. A
  variable that names no key (`LLAMA_API_KEY=`) ends the start, as `--api-key ""` does. No line prints a key.
- **Short spellings** `-c`, `-ub`, `-np`, `-a`, `-mm` and `-cram` are respelled as their long flags before a seat
  parses, so a seat that takes none of the flag refuses it by the long name.
- **A variable bloomery does not read** (`LLAMA_ARG_FLASH_ATTN`, `LLAMA_ARG_THREADS` and the rest) gets a line saying
  so, never silently dropped. The decide seat names each placement variable that is set as one it does not act on.

### 7.4 The levers

A lever is a `BLOOMERY_*` variable that changes one behavior, such as `BLOOMERY_DRAFT` or `BLOOMERY_RESIDENCY`.
`bloomery-serve --levers` prints each lever, whether this binary and seat apply it, and its value. The list is the rows
of [`crates/levers/src/registry.rs`](../crates/levers/src/registry.rs) ([`BUILD.md`](BUILD.md#levers)).

`bloomery-serve --support` (and `bloomery-serve-metal --support`) prints what each model family attaches on each backend,
read from the source without loading a model: the host, NVMe and node tiers, the expert stream, residency, the prompt
stream, checkpoints, the three drafts, parallel slots, the context fit, tool calls and images, each `yes`, `-` (does not
apply) or `MISSING` with its note. `--support --json` gives every cell's call site, fact or note. The table is
[`docs/support.tsv`](support.tsv) (rendered to [`docs/support.md`](support.md)), which each release links in its notes.

One CUDA driver variable is set for you: unset, `CUDA_SCALE_LAUNCH_QUEUES` becomes `2x` (a deeper launch queue per
stream, so a prompt batch's host thread does not wait on it); NVIDIA's other values (`0.25x`, `0.5x`, `4x`) are kept,
and any other value stops the binary at start with a message, where the driver would ignore it.

**Inkling 2's prompt pass: `BLOOMERY_INK2_PASS_ACT`.** On a file whose experts are NVFP4 (the Mini's `UD-Q4_K_XL`) and a
build for a card with FP4 tensor cores, the prompt pass quantizes the rows that enter each expert GEMM to FP4 and runs
the GEMMs on the card's FP4 product (`full`, the default). That is the faster path and it rounds the rows more coarsely
than 8 bits do, so a prompt's first token and the cache it leaves differ slightly from the 8-bit pass's. `gate-up`
keeps the rows of the down GEMM in 8 bits and gives back part of the speed; `exact` keeps every expert GEMM on 8-bit
rows, the pass as it ran before FP4 rows. Only the prompt pass reads it: decode steps, a draft's verify rows and layers
whose experts are not NVFP4 run the same under all three words. A word that is not one of them stops the start by name.

**NVFP4 attention projections in the prompt pass: `BLOOMERY_PROJ_ACT`.** On Muse Glimmer 1.5's NVFP4 folder and a build
for a card with FP4 tensor cores, `fp4` quantizes the rows that enter the query, key, value, output-gate and output
projections of a prompt unit to FP4 and runs those products on the card's FP4 cores, as the dense block's products of the
same unit already run. `q8` keeps those rows in 8 bits on the integer product. Unset, a load runs `fp4` where it can and
`q8` elsewhere: a file whose attention projections are not NVFP4 (a GGUF whose prompt reads the file's own values, see
`BLOOMERY_PASS_WEIGHTS` below) or a build for a card without FP4 tensor cores.
`fp4` is faster on a long prompt and rounds the rows more coarsely, so a prompt's first token and the cache it leaves
differ slightly. Only prompt units of more than 8 rows read it: decode steps and a draft's verify rows run the same under
both words. A named `fp4` stops the start by name where nothing could read it, `BLOOMERY_PREFILL=steps` included. A word
that is neither stops the start too.

**Attention in the prompt pass: `BLOOMERY_PASS_ATTN`.** On Muse Glimmer 1.5, `tiles` runs the attention of a prompt unit of
48 rows or more on the card's tensor cores and reads each key once for 8 rows of the
prompt and 8 heads. `rows` runs each row by
itself, as a decode step does. Unset, a load runs `tiles`, on the NVFP4 folder and on a GGUF. `tiles` is faster, the more
so on a long prompt, and rounds the query rows and the attention weights to 16 bits, so a prompt's first token and the
cache it leaves differ slightly. Decode steps, a draft's verify rows and layers with a quantized cache run the same under
both words. A named `tiles` beside `BLOOMERY_PREFILL=steps` and a word that is neither stop the start by name.

**The dense block in the prompt pass: `BLOOMERY_PASS_MLP`, `BLOOMERY_PASS_ROWS`, `BLOOMERY_PASS_JOIN`.** On Muse Glimmer
1.5's NVFP4 folder and a build for a card with FP4 tensor cores, the dense block of a prompt unit runs its gate, its up and
the SwiGLU between them as one launch (`BLOOMERY_PASS_MLP=fused`), a unit holds 2,048 rows (`BLOOMERY_PASS_ROWS=2048`), and
each residual join runs with the next norm and its FP4 rounding as one launch (`BLOOMERY_PASS_JOIN=fused`). `split` runs
three launches in each place, and 512 rows is the unit of a load on `split`. Unset, a load runs `fused` where it can and
`split` elsewhere (a GGUF whose prompt reads the file's own values, or a build for another card), and the rows follow the
dense block's word. On an integrated card
(GB10) the three stay `split`, 512 rows and `split` unless named: no fused arm has been run there. Decode steps and a
draft's verify rows run the same under every word. A named `fused` the load cannot run, and a named word or count beside
`BLOOMERY_PREFILL=steps`, stop the start by name.

The joined launch changes no value. A wider unit changes values only for a prompt whose last unit holds more than 512 rows
and ends 1 to 47 rows past a multiple of 512 (517 ids, 2,565 ids): those rows ran as a unit of their own, on the
row-at-a-time attention (at 2 to 8 rows on BF16 products too), and now run with the rest of their unit, on the tensor-core
attention and FP4 products. Every other prompt gives the values units of 512 give, bit for bit.
`BLOOMERY_PASS_MLP=fused` rounds the rows of the down product to FP4
under a power of two where `split` takes each row's largest scale, so a prompt's first token and the cache it leaves differ
slightly between the two words. Each word stands about as far from the exact rows as the other: over 54 documents of 512 to
16,384 prompt ids, the mean KL divergence from the exact rows is 0.0063 nat for `fused` and 0.0061 for `split`, a paired
difference of +0.00015 with a 95 % interval of -0.00047 to +0.00077. The two words stand 0.0077 from each other.

The fused launch keeps no gate and up rows in the card's memory, so its 2,048-row pass takes about 250 MB less than the
512-row pass on `split`; `BLOOMERY_PASS_ROWS=2048` beside `split` takes about 430 MB more. `BLOOMERY_PASS_MLP=split BLOOMERY_PASS_JOIN=split`
runs every one of these as separate launches over units of 512 rows.

**A low-bit GGUF's prompt over 4-bit products: `BLOOMERY_PASS_WEIGHTS`.** On Muse Glimmer 1.5 and on a dense Qwen3.5 to
Qwen3.8 file (the Qwen3.8-27B). `fp4` makes an NVFP4 copy
of each low-bit matrix on the card (IQ1 to IQ4, Q2_0, Q2_K to Q6_K), one matrix at a time, for every prompt unit of 128 rows
or more, and runs that unit on FP4 products, the dense block's gate, up and SwiGLU as one launch. `file` reads the prompt with
the file's own values. `fp4` needs a build for a card
with FP4 tensor cores and every layer on the card. The weights and the rows of such a unit are rounded to 4 bits, so the
first token and the cache a prompt leaves differ from `file`'s. Decode steps, a draft's verify rows, prompt units of fewer
than 128 rows and Q8_0 matrices read the file's values under both words. The copies take turns in a few matrices' room: about
0.2 GB for the whole load, whatever the layer count. On Qwen3.8-27B they take 0.10 GB, and the 4-bit rows beside them 0.23 GB
at prompt units of 4,096 rows or 0.11 GB at 2,048, as the start counts them. On Glimmer the word brings the FP4 projections, the 2,048-row units and
the joined norms with it.

Unset, Glimmer runs `fp4` where it can and `file` elsewhere: a build for another card, a file with a matrix finer than Q4_K,
an integrated card (GB10), a named `BLOOMERY_PASS_MLP=split`, layers on the host, or a card that holds the model, its draft
and the context asked for only without the copies. A finer matrix is one of Q5_K, Q6_K or more bits in the attention's
projections or the dense blocks, k and v at Q8_0 aside: no such file is scored, and it has more to lose to the rounding
(`pass_weights_why=fine-type`). A named `fp4` runs on it. The pass of 2,048 rows with the copies takes about 75 MB less of the
card than the pass of 512 rows on `file`, so only a load with a DFlash draft, which keeps a unit's rows for the draft, or a
named `BLOOMERY_PASS_ROWS=512` can lack that room. For the exact values set `BLOOMERY_PASS_WEIGHTS=file`. A named `fp4` the
load cannot run (a file that routes experts, a load with layers on the host), and one beside `BLOOMERY_PASS_MLP=split` or
`BLOOMERY_PREFILL=steps`, stop the start by name.

What `fp4` costs on Glimmer, on an RTX 5090, over documents in English, Korean and code (at 65,536 ids English, technical
notes and code), 128 scored positions each:

| file | prompt ids | documents | against | mean KL divergence, nat | worst group | perplexity ratio | same top token |
|---|---|---|---|---|---|---|---|
| `GSQ-RCO IQ3_XXS` | 512 to 16,384 | 30 | the exact rows | 0.0100 ± 0.0008 | 0.0136 | 1.0037 ± 0.0025 | 95.9 % |
| `GSQ-RCO IQ3_XXS` | 65,536 | 6 | `file` | 0.0114 ± 0.0022 | 0.0161 | 1.0097 ± 0.0050 | 96.4 % |
| `GSQ-RCO IQ2_S` | 512 to 16,384 | 30 | `file` | 0.0097 ± 0.0008 | 0.0156 | 1.0062 ± 0.0029 | 95.9 % |
| `INT4-Q4_K` | 512 to 16,384 | 30 | `file` | 0.0143 ± 0.0025 | 0.0313 | 1.0037 ± 0.0046 | 95.2 % |
| `INT4-Q4_K` | 65,536 | 6 | `file` | 0.0131 ± 0.0015 | 0.0154 | 1.0042 ± 0.0079 | 94.9 % |

`file` itself stands 0.0014 from the exact rows on the `IQ3_XXS`. The worst groups are code at 16,384 ids (both `GSQ-RCO`
files), the technical notes at 65,536 (both files read there; the perplexity ratio 1.024 on the `IQ3_XXS`, 1.011 on the
`Q4_K`) and English at 4,096. The `IQ2_S` is not read at 65,536 ids.

Unset, Qwen3.8-27B runs `fp4` where it can too, and keeps `file` for the reasons Glimmer does, in the same words, plus two of
its own: prompt units of fewer than 128 rows (`-ub 64`: `pass_weights_why=short-units`), and a dense Qwen3.5 to Qwen3.8 file
that is not one of Qwen3.8-27B's `GSQ-RCO` files `IQ3_S` and `IQ3_XXS` by its size, its `general.basename` and its
`general.file_type` (`unscored-model`). The other two, `IQ2_S` and `IQ2_XS`, were scored and did not hold (the table). Where the card lacks the
room, `fp4` gives way first (`no-room`), before a draft nobody asked for and before the context. In this family `fp4` goes by where the prompt ends. A
prompt that ends at or before position 16,384 reads every low-bit matrix as NVFP4. A longer one reads the delta layers' matrices
and the attention's k and v at the file's values, in all its units, because their rounding adds up over a long prompt: with
every matrix rounded `IQ3_XXS` stands at 0.0223 ± 0.0043 and a perplexity ratio of 1.037 ± 0.009 at 65,536 ids. What `fp4`
costs on an RTX 5090 against `file`, the `GSQ-RCO IQ3_XXS` file where the row names none:

| prompt | documents | mean KL divergence, nat | worst group | perplexity ratio | same top token |
|---|---|---|---|---|---|
| 512 to 16,384 ids | 30 | 0.0104 ± 0.0010 | 0.0234 | 1.0029 ± 0.0026 | 95.9 % |
| the same, `IQ3_S` | 30 | 0.0104 ± 0.0009 | 0.0174 | 1.0038 ± 0.0026 | 96.4 % |
| the same, `IQ2_S`, which keeps `file` | 30 | 0.0094 ± 0.0007 | 0.0154 | 1.0091 ± 0.0026 | 95.8 % |
| the same, `IQ2_XS`, which keeps `file` | 30 | 0.0154 ± 0.0018 | 0.0466 | 1.0157 ± 0.0041 | 96.0 % |
| 65,536 ids, sent at once | 15 | 0.0064 ± 0.0010 | 0.0093 | 1.0025 ± 0.0026 | 97.7 % |
| the same, `IQ3_S` | 15 | 0.0071 ± 0.0013 | 0.0105 | 0.9999 ± 0.0042 | 96.6 % |
| the same, `IQ2_S`, which keeps `file` | 15 | 0.0070 ± 0.0011 | 0.0094 | 1.0112 ± 0.0029 | 97.0 % |
| 65,536 ids, the first 16,384 read by an earlier turn | 15 | 0.0064 ± 0.0010 | 0.0098 | 1.0083 ± 0.0037 | 97.2 % |

An earlier read of six documents of 65,536 ids stood higher, at 0.0127 ± 0.0024 and 1.008 ± 0.005 sent at once and at 0.0147 ± 0.0037 and
1.021 ± 0.008 in the last row's case. The worst groups are code at 16,384 ids and the technical notes at 65,536. The model's
other low-bit files are not scored.

The server tells the model where each prompt ends, so a prompt cut into parts, at a checkpoint or for another slot's turn,
leaves the cache the uncut prompt leaves. A new turn of fewer than 128 ids is read at the file's values, so a conversation's
cache can differ a little from the one the same text sent at once leaves. A conversation that grows past position 16,384 is the last row of the table: the turns
before it were read with every matrix rounded, their cache stays as it is, and the next turns read the longer form. Its answer
can then differ from that of the same conversation sent at once to an empty slot. Set `BLOOMERY_PASS_WEIGHTS=file` where the two
must agree.

**Qwen3.8-Flash-Next reads 8-bit copies instead.** Its words are `file`, `fp8-shared`, `fp8` and `int8`; the `fp4` words
stop the start by name, because 4-bit copies move this model's answers too far. The other words make an 8-bit copy of a
low-bit matrix on the card and run prompt units of 128 rows or more on it with rows rounded the same way, at any prompt
length: `fp8-shared` an MXFP8 copy of the shared expert's gate and up alone, `fp8` of the mixers' projections too (the
delta layers' three, the attention layers' four), and `int8` an int8 copy of the matrices `fp8` takes, one f32 scale for
each 256 values of a row, and of the down projection and the injection rows of both hyper-connections of a layer, whose
down the file holds as BF16 values. `int8`'s product is off the exact one by a fifth of what `fp8`'s is (0.0068 against 0.0341 on a
Q6_K matrix, the file's own product 0.0038) and takes 444 us where `fp8`'s takes 471 and the file's 1,360 (10,240 by 2,560
values under 4,096 rows, RTX 5090, the products alone). It is weak where one value of the 256 stands far over the others:
with `BLOOMERY_STEP_STATS` set, a prompt's `stat int8` line counts the blocks that `fp8` would have rounded better. Decode
steps, shorter units, the routed experts and every other matrix read the file's values under every word.

A connection's down multiplies its normed streams, which the norm in front of it writes as int8 with a scale for each 256
values; the gate behind it makes a normed value again from the stream itself, so nothing else of the connection is rounded to
int8. One value 30 times the rest of its 256 leaves the others off by 7 % of their size and the block by 3 % of its own
(derived), and is counted in the same line. The output's connection reads the file's values, and so do all of them where
the card does not hold their downs and ups as BF16 (another type in the file, or `BLOOMERY_QWEN38_HC=q8_0`) or a stream is wider
than 2,560 values; the other matrices are copied all the same.

Unset, such a load runs `int8`. It runs `file` instead, with the reason in its load line (`pass_weights_why`), on a build
without the native FP8 and int8 products (`no-fp8-product`), with `-ub` under 128 (`short-units`), on a file with no such
matrix (`no-low-bit`), on an integrated card (GB10, `integrated-card`), on a model whose prompts were not scored under these
words (`unscored-model`: Qwen4-35B-A3B, which runs the same layers), and on a card with no room for the copies (`no-room`).
A named word runs on the last three, and stops the start by name on the others. `file` is the strict word.

What the words cost in quality, on an RTX 5090 with the GSQ-RCO `IQ3_XXS` file: the distance of ten prompts' answers from the same
prompts read in BF16. `file` is not at zero because the file's own products round their rows to 8 bits.

| Word | mean KLD | 99th percentile | Same first choice | mean KLD at 8,192 ids | at 39,000 ids | 9,500-id prompt | 39,000-id prompt | 130,000-id prompt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `file` | 0.00738 | 0.072 | 97.3 % | 0.0089 | 0.0064 | 1.44 s | 5.15 s | 17.10 s |
| `int8` | 0.00982 | 0.118 | 96.1 % | 0.0106 | 0.0093 | 1.33 s | 4.31 s | 14.29 s |
| `fp8` | 0.01588 | 0.197 | 95.5 % | 0.0180 | 0.0145 | — | — | — |

The three time columns are the time to the first token at the serving defaults (`--ctx-size 147456`, one slot, the DFlash draft), the mean of two
servers a word on one build; `fp8` was not timed on it. `fp8-shared` stood at 0.0084 in an earlier sitting where `file`
stood at 0.0075. The times of the `int8` row are from before the connections' downs joined the word, its distances from after:
without the downs it stood at 0.00871, with the same first choice at 97.0 %.

A prompt's pass writes each copy once, into room the layers take turns in. That room is the card's: about 14 MB for
`fp8-shared`, 107 MB for `fp8` and, derived, 112 MB for `int8` at prompt units of 4,096 rows. A load that holds every routed
expert on its cards gives the copies up before an expert (`no-room`), and before the context it was asked for. A load with experts on the
host already keeps the copies and a few more experts there, which its load line counts (`pass_weights_moved=N`). A named
word takes its room on either load, and the line says what that cost.

**A prompt's answer depends on the word, and on where its calls are cut.** A unit of fewer than 128 rows reads the file's
values, so the same prompt leaves a slightly different cache when it is cut so that such a unit appears or moves: at a message
start, at a checkpoint, for another slot's turn, or behind a prefix the slot or the prompt cache kept. A turn of fewer than 128 new ids is read at the file's
values, and the same conversation sent at once to an empty slot reads those ids from the copies. The prompt cache therefore
keeps what the calls that wrote it read: an entry continues exactly as the slot it was copied from would, and can differ a little
from its text sent at once. A server runs one word for its whole life, so its entries never mix two. Set
`BLOOMERY_PASS_WEIGHTS=file` where two ways of sending one conversation must agree to the bit.

A cache file belongs to the word whose prompts wrote it: a server on another word refuses it, and a restart onto another word
starts with an empty cache. A file from a release without these words is `file`'s, so a Flash-Next server that now runs `int8`
unset does not load it; `BLOOMERY_PASS_WEIGHTS=file` does.

On a dense Qwen3.5 to Qwen3.8 file `fp8` is `fp4`, except that the matrices a prompt past position 16,384 leaves at the
file's values are read as MXFP8 copies (not scored); no load runs it unset. It refuses `fp8-shared` and `int8`. Glimmer leaves
no such matrix and refuses the three words.

Two more words measure the two roundings apart and
are slower: `fp4-weights` reads the NVFP4 copies with 8-bit rows, `fp4-rows` the file's values with rows rounded to 4 bits. A
cache in host memory holds what the running server's word wrote; no server of the two families writes one to a file.

The load line names them (`proj_act=fp4 pass_attn=tiles pass_mlp=fused pass_join=fused`, and `pass_rows=2048`), with the
reason after a word the load fell back to (`proj_act=q8 proj_act_why=projections-not-nvfp4`,
`pass_mlp=split pass_mlp_why=integrated-card`, `pass_weights=file pass_weights_why=host-layers`).
What the first two change in speed and quality is measured, on an RTX 5090 only, in [`numbers.md`](numbers.md#muse-glimmer-15-the-prompt-pass-on-the-tensor-cores-main-after-0413).
For 8-bit projection rows and the attention a decode step runs, set `BLOOMERY_PROJ_ACT=q8 BLOOMERY_PASS_ATTN=rows`;
`BLOOMERY_PROJ_ACT=q8` alone keeps the faster attention, whose rounding the quality check could not see.

## 8. Running it as a service

### 8.1 API keys and binding

The server binds `127.0.0.1` by default. `--host 0.0.0.0` without a key serves anyone who can reach the port. With no
key, the routes that change state and the ones that show it (`/slots`, `/props`, `/metrics`, `/cache`) also refuse a
request that carries a foreign browser `Origin` (section 6).

`--api-key` takes a comma-separated list (a quoted item may hold commas), and `--api-key-file` a file of one key a
line (`#` lines are comments; blank lines are skipped; a key holds no whitespace). Both add to one set, read once at
start, so a pipe such as `/dev/stdin` works and a later edit takes a restart. A client sends `Authorization: Bearer
<key>` or `X-Api-Key: <key>`. `/health`, `/v1/health` and `OPTIONS` stay public; every other route answers
llama-server's 401 (`Invalid API Key`) without a valid key. The check runs on the headers before `100 Continue`, and a
denied request's connection closes without its body being read. The time a key's comparison takes does not say how much
of it is right. A flag that names no key refuses to start.

The server holds at most 64 connections, so what a peer can hold one with is bounded. A connection that sends nothing of
a next request for 5 s is closed. A request's head (at most 8 blank lines before it, then the request line and the
headers) has 30 s in all from its first byte, however slowly it comes, and so have the trailers of a chunked body (at
most 100), or the request is a 408 and its connection closes. A body has no limit in all: once the key has passed, each
read of it may wait 600 s.

A key file line can narrow its key with fields after it, separated by whitespace
(`sk-app scope=inference inflight=2 rate=30/m burst=5`). A key with none reaches every route unlimited.

- `scope=` takes `inference` (generation, token counts, the tokenizer, embeddings, stored responses, `/v1/systemone`,
  `POST /cache/release`), `read` (`GET /props`, `/slots`, `/metrics`, `/cache`) or `admin` (every route, the default), comma-separated.
  `inference` and `read` both reach the model list and lookups. A route outside the scope answers 403
  (`permission_error`) and closes the connection. Slot actions, `POST /cache/clear`, `POST /cache/fork`,
  `/residency/reset` and `/shutdown` need `admin`.
- `inflight=N` is the most requests the key may have answered at once. A request holds its place until its answer is
  written and the engine has left its generation, also after a cancel or a disconnect.
- `rate=N/s` or `rate=N/m` is a bucket of `burst=B` requests (`N` unless set) that refills `N` a second or a minute.
- A request past either limit answers 429 (`rate_limit_error`) with `Retry-After` in whole seconds; the connection
  stays open. Each key counts apart.
- A field the line does not take, or names twice, refuses the start, naming the file, the line and the field's place,
  never the key. A key given twice with different fields does too.

### 8.2 What it logs

**One stderr line a request.** When a generation request ends, the server prints:
`bloomery-serve: request <task id> <endpoint path>: prompt <N> ids (<C> reused) in <S> s, <R> ids/s; generated <G> ids
in <S> s, <R> ids/s; stop <reason>; ctx <n_past>/<n_ctx>`. `<reason>` is `eos`, `stop`, `length`, `cancel` or `error`.
A request that followed a program (a forced or watched tool call, a JSON `response_format`) ends the line with
`; constrained jump` or `; constrained step`, the arm it took (section 11.4; a watched call's is `step`); one that
followed none (no tools, or tools the watch does not serve) has no suffix. A watched call (`tool_choice: auto`) adds
`, <n> overruled` where the server let in another id than the model's likeliest one `<n>` times, at a tool's or an
argument's name, a listed value or the call's markup.
A request that generates for more than 30 s prints a shorter `generating` line every 30 s. A request of several choices
prints one line a choice.

A request whose client left while the answer was not yet whole (it closed its connection, in order or by a reset; a
client that only shuts its write side counts as closed) ends within 100 ms and at the engine's next event, and prints
one line before its finish line: `bloomery-serve: request <task id> <endpoint path>: <cause>; the request is
cancelled`, `<cause>` being `the client closed its connection` or `the client went away`. A request that had taken a
slot then prints its finish line with `stop cancel`, which counts the ids generated; one still queued prints none. A
request whose client already received a streamed event ends at the failed write instead.

**`/metrics`** carries llama-server's counters and these of bloomery's:

- The decode rounds by `width`, the slots one round stepped: `rounds_total`, `round_seconds_total`,
  `round_card_wait_seconds_total` (the part the engine waited for the card) and `round_ple_wait_seconds_total` (the
  part a Qwen3.8 call waited for PLE rows read from NVMe); the rest is host time. `card_wait_seconds_total` and
  `ple_wait_seconds_total` count the same waits over every call.
- `spec_decode_num_draft_tokens_by_depth_total` and `spec_decode_num_accepted_tokens_by_depth_total` count a drafted
  pass's ids by `depth` (the id's place in its draft) under `source`, the drafter's kind (`/props`'
  `engine.draft.kind`). They sum to `spec_decode_num_draft_tokens_total` and `spec_decode_num_accepted_tokens_total`.
- `prompt_cache_seconds_total`, and on a server with an image encoder `prepared_image_hits_total`,
  `prepared_image_misses_total` and the prepared-image cache's bytes and images.

**`timings`** in an answer carry llama-server's fields and `cache_ms`, the prompt cache's work before the prompt.

**Kernel picks at load.** The qwen38 seat times, after the load and before its first capture, each way to run a kernel
that gives the same output bits (today the MXFP8 projections at four to eight columns, the widths a drafted pass
verifies), each on weights read from the card's memory rather than its L2, as a decode step reads them. A way replaces
the built-in rule only when it is faster on every one of five repeats by more than the repeats' spread. The load prints
an `autotune pick` line for each kernel shape and an `autotune` line with the time it took, and `/props`'
`engine.autotune` lists the same. Each pick is kept in the cost store (`$BLOOMERY_COSTS`, else
`~/.cache/bloomery/costs`) under the card, the driver, the build and the shape, so the next load of the same card and
build reads it and times nothing; an entry that does not decode is timed again. A store that cannot be created, locked,
read or written stops the load, and the error names `--autotune off`. `--autotune off` (or `BLOOMERY_AUTOTUNE=off`)
runs the built-in rule with no timing and no store.

### 8.3 Stopping

`SIGINT` or `SIGTERM` admits no new request, ends the engine between its calls and exits 0 after one stderr line naming
the cause; a second signal ends it at once. While `bloomery-serve` is still fetching or loading its model, the signal
ends the start at once, with exit 0 as well. `POST /shutdown` does the same as the signal over HTTP once the server is
ready, accepted only from a loopback peer. Use it under WSL2, where signalling a GPU process has locked the host up.
An engine error ends the process with exit code 70 after the request gets a 500. A slot whose cache the card has no
memory for is not one on Qwen3.8 and Qwen4: its request ends with a 503 and the server goes on (section 3).

### 8.4 Starting under a broker

A placed load prints a `need` record beside its `plan` record (a seat with `--plan` prints both before it exits). It
states what the load asks of the machine:

    need bytes=… pinned=… anon=… cache=… locked=… unified=… os=… cache_ram=… lock=false cards=[A6000:…] threads=… cpus=[…] caller=… allowed=[…]

- `bytes` is the host need the load checks against `MemAvailable`, less the OS reserve `os`. `pinned`, `anon`,
  `cache`, `locked` and `unified` split it by what can take a page back and sum to it: driver-pinned memory (ring
  shadows, the tier's rows, a pinned arena, the expert stream's staging), anonymous pages (the NVMe tier's arena),
  reclaimable file pages, file pages `mlock`ed under `BLOOMERY_HOST_LOCK`, and an integrated device's share of its
  pool. `cache_ram` is the prompt cache, beside `bytes`.
- `cards` is the bytes the plan puts on each card. `threads` counts the worker pool, `cpus` the cpu each worker is
  pinned to, `caller` the cpu `BLOOMERY_PIN_MAIN` pins the dispatching thread to, and `allowed` every cpu the process
  may run on (`taskset`, a container's cpuset, a unit's `AllowedCPUs`).

`BLOOMERY_NEED_HOOK=<absolute path>` runs a program once per placed load, after the plan and before a card is opened,
with that line on its standard input. Exit 0 goes on. Exit 75 ends the process with 75, naming the hook's last output
line, so a broker can queue the start and ask again. Any other status ends the load with a named error. A logger is a
hook: `cat >> need.log` as a script. A load that opens a whole model on one card with no plan states no need and asks
no hook; a set hook is named on stderr as not asked.

## 9. Seats

A seat is the engine of one model family. Sections 1 to 8 hold for every seat; this section lists what differs.

### 9.1 Flags by seat

`bloomery-serve` reads its own flags first: `--model <seat>`, the model (`-m` or `--hf`), `--head` and `--head-config`
(the decide seat), the embedding side model (`--embd-*`), the placement flags (not on the decide seat), `--config`,
`--levers`, `--list-devices`, `--support` and `--version`. The seat parses every other flag. Every generative seat takes `--host`,
`--port`, `--ctx-size` (`-c`, `--ctx`), `--parallel` (`-np`), `--slot-ctx`, `--place`, `--plan`, `--queue-depth`,
`--chat-template-file`, `--api-key`, `--api-key-file`, `--alias` and `--slot-save-path`; the qwen3 seat refuses the
last two, and the host seat refuses `--place` and `--slot-save-path`. A flag the seat does not take is refused by name
with the seat's usage, before `--hf` downloads anything.

| Seat | `--parallel` | Several slots in one pass | `--cache-ram` | `-ub` | `--mmproj` ¹ | Its own flags |
|---|---|---|---|---|---|---|
| `ds41` | N or `auto` | yes, two slots a pass; the lookup draft's windows step in turn | yes | no | yes | `--ple FILE`, `--cache-type-k\|-ctk` (`f16\|q8_0\|hq4_1\|hq4\|hq3`) |
| `glm` | N or `auto` | yes, two slots a pass, drafted windows too | yes | no | yes | `--prefill batch\|steps`, `--cache-type-k\|-ctk` (`f16\|q8_0\|hq4_1\|hq4\|hq3`) |
| `qwen38` | N or `auto` | yes, eight rows a pass, drafted and lookup windows too, except under `--place bp` | yes | 1 to 4096 | yes | `--cache-type-k\|-ctk`, `--cache-type-v\|-ctv` (`f16\|q8_0\|hq4_1\|hq4\|hq3`), `--autotune on\|off` |
| `qwen3` | N or `auto` | on a whole-card load, eight rows a pass (the recall draft's windows step in turn); a placed load steps in turn | no | a file with no routed expert | yes | `--cache-type-k\|-ctk`, `--cache-type-v\|-ctv` (`f16\|q8_0\|hq4_1\|hq4\|hq3`) |
| `mimo2` | N or `auto` | yes, two slots a pass | yes | no | no | `--prefill batch\|steps` |
| `minimaxm3` | N or `auto` | no, slots step in turn | yes | no | no | |
| `mistrallarge4` | N or `auto` | no, slots step in turn | yes | no | yes (Pixtral) | |
| `flint` | N or `auto` | no, slots step in turn | no | no | no | `--cache-type-k\|-ctk`, `--cache-type-v\|-ctv` (`f16\|q8_0\|hq4_1\|hq4\|hq3`) |
| `glimmer` | N or `auto` | yes, eight slots a pass; the lookup draft's windows step in turn, and so do the slots with layers on the host (`--host-layers` above 0, or the layers a GGUF file that does not fit puts there) or under `BLOOMERY_PREFILL=steps` | yes | no | no | `--cache-type-k\|-ctk`, `--cache-type-v\|-ctv` (`f16\|q8_0\|hq4_1\|hq4\|hq3`), `--host-layers N\|auto` (a GGUF file) |
| `hy4` | N or `auto` | no, slots step in turn | yes | no | yes | `--prefill pass\|steps`, `--draft-model DIR`, `--ple FILE` |
| `musespark` | N or `auto` | no, slots step in turn | yes | no | no | |
| `ergo` | N or `auto` | no, slots step in turn | no | no | no | `--cache-type-k\|-ctk`, `--cache-type-v\|-ctv` (`f16\|q8_0\|hq4_1\|hq4\|hq3`) |
| `solar2`, `nemotron`, `raon1`, `kimik3`, `ernie55` | N or `auto` | no, slots step in turn | no | no | no | |
| `mistral5` | N or `auto` | no, slots step in turn | yes | no | yes | |
| `inkling2` | N or `auto` | no, slots step in turn | no | no | yes | |
| `glmloop` | 1 | | yes | no | no | `--cache-type-k\|-ctk` (`f16\|q8_0\|hq4_1\|hq4\|hq3`) |
| `ling33` | N or `auto` | yes, four slots a pass | yes | no | no | `--cache-type-k\|-ctk` (`f16\|q8_0\|hq4_1\|hq4\|hq3`) |
| `host` | 1 | | no | no | no | |
| `decide` | one request at a time | | no | yes | Clef only | `--head`, `--head-config` |

`N` is any count, 1 by default. `1` is the seat's one slot, and `--parallel` above 1 or `auto` is refused by name, in the
words of section 3. The pass column gives the pass's width (section 3); a seat marked `no` steps its slots in turn.
`--mmproj` stands for the image flags together. `--park-ram` is refused on every seat that reads it, since slots are resident
sequences. The decide seat takes only `--host`, `--port`, `--ctx-size`, `-ub`, the key flags and the image flags.
V4.1 under the lookup draft and Qwen3.6 under the recall draft step their slots in turn.

¹ A build with the `vision` feature; the release has it, and another build refuses the image flags by name.

### 9.2 Qwen3.8 checkpoint folders

The qwen38 seat serves NVIDIA's Qwen3.8 safetensors checkpoint folders (NVFP4 and FP4-Local) as downloaded, with no
conversion, in a build with the `checkpoint` feature (the release has it). `-m` names the folder that holds
`model.safetensors.index.json`, and `--hf <repo>` names a repo that holds such a checkpoint and no GGUF set (a
`:<quant>` there is refused). Every part keeps its stored format. Running these folders on a DGX Spark, with the
slots and memory each start takes, is [`dgx-spark.md`](dgx-spark.md).

- **Where the experts go.** The load reads the PLE table from the folder on the NVMe tier. Either folder's plan splits
  the routed experts between the card and the host as a GGUF's does, and `BLOOMERY_RESIDENCY` runs over them. A plan
  that pages them to the NVMe tier reads each matrix's codes and block scales into the arena from the shards that hold
  them.
- **FP4-Local's scale store.** The FP4-Local folder stores its experts' block scales compressed, so a load whose host
  or residency machine reads an expert first decodes them once into the scale store, one file per folder generation
  under `BLOOMERY_SCALES` (`~/.cache/bloomery/scales` when unset). Later loads of the unchanged folder read that file.
  A load that holds every expert on its card writes no scale, but its open still sizes the file, so the store must be
  writable.
- **The MTP draft.** Unless `BLOOMERY_MTP_DRAFT` names a file, the draft is the folder's own MTP layer in its stored
  formats, under the rule of section 4. It borrows the target's embedding and vocabulary head, so the folder is the
  one download a drafted server needs. A folder whose MTP layer the draft does not read still serves: `mtp` is refused
  with the layer's refusal, and unset turns the draft off.
- **The `setup` line.** Before its address the seat prints the draft (`mtp`, `lookup` or `off`) and where it reads it,
  or why a rule turned it off, the slots, the context each serves and whether it was set, and the settings that
  change them.

### 9.3 Drafts by seat

- **V4.1 (DSpark).** The draft (unset with its file beside the model where it takes no expert's room, or `BLOOMERY_DRAFT=dspark`) sits on the tier card under `--place bp`, else on the smallest visible
  card: the stage itself (which then holds fewer experts), or a smaller card that joins the plan to hold the draft and
  no expert. `-devd` or `BLOOMERY_DSPARK_CARD` names the card. `--parallel` above 1 with DSpark is refused.
- **The qwen3 seat.** Unset or `mtp`, `BLOOMERY_DRAFT` drafts a `qwen35moe` or `qwen35` file's own next-token layer on
  a whole-card load of one sequence; a set `mtp` is refused on a media load, a placed load and `--parallel` above 1, and
  unset goes off there with the reason on `load draft=off`. On a dense `qwen35` file the whole-fit verdict counts the
  layer's card bytes (its weights, one attention layer's K/V a position, the step's scratch) as a reserve, so the
  default context is the one the load opens with the layer; a routed `qwen35moe` whole-card verdict counts the same
  bytes when the draft will open, and a card that fits the file only without them is refused as a card floor, so the
  context search lowers the context. Unset, the draft yields to the context by the rule of section 4. A `qwen3moe` file has no such
  layer and refuses `mtp`. `BLOOMERY_DRAFT=dspark` with `BLOOMERY_DSPARK_MODEL` naming an HF draft directory serves a
  whole-card `qwen35moe` target from one slot: RedHat's Qwen3.6 speculator carries its own reduced head, and
  MiniCPM-V 4.7's full-vocabulary draft borrows the target's Q6_K `output.weight` and `token_embd.weight` rows in
  place. The draft fits a target by its shapes, not its name, so fine-tunes with Qwen3.6's shapes (Sage-A1.5,
  Ornith-1.5) take it. A draft whose ids, mask or taps do not fit is refused before a weight is read.
  `BLOOMERY_DRAFT=lookup` serves the n-gram lookup draft on the same whole-card load.
  The feed-forward products of a dense trunk read the rows of a pass of two to four side by side, each weight read once
  for all of them and each row its step's bit for bit, where the card has its own memory and the weights are Q2_K,
  Q2_0, Q4_K, Q5_K, Q6_K or a raw i-quant: the load prints `load side_by_side rows=2..4 sites=<n>`. IQ2_XS costs
  less at two rows read one after the other, so it reads only three and four side by side, and the line counts its
  products apart: `rows=3..4 sites=<n>` behind the others.
  `BLOOMERY_COLS8=none` keeps the launches that read a row after another.
  A drafted load of a dense trunk on one slot runs the rest of its verifies of three rows and more, and all of one of five
  and more, on the card's BF16 tensor cores,
  where a weight is read once for all of a pass's rows. The load prints `load tile_from=3 tile_sites=<n> (unset)`, or `load tile=off (…)`
  with the reason where the file has no weight of a type the tile reads or its trunk routes experts, whose picks another
  rounding can move (`BLOOMERY_QWEN35_TILE=3` puts such a file on the tile). It is faster and not exact: on Qwen3.8-27B
  IQ3_XXS the rows' mean KL divergence from the exact ones, with the feed-forward products on the tile too, is 0.0013,
  with the same first id on 98.6 % of 8,695 positions.
  `BLOOMERY_QWEN35_TILE=off` keeps the exact rows, so a greedy drafted text is the plain one. The lookup draft (one id a
  round) and a load of several slots keep them unasked.
- **The mistrallarge4 seat.** `BLOOMERY_DRAFT=lookup` serves the n-gram draft, one context a slot. `BLOOMERY_DRAFT=dspark`
  serves the DSpark draft of `BLOOMERY_DSPARK_MODEL` on the card `BLOOMERY_DSPARK_CARD` names (else the common placement
  rule picks), from one slot: `--parallel` above 1 and an image under it are refused by name. The draft's card bytes (its
  weights, the target's `output` it copies, its rings and a scratch allowance) are a reserve of the plan on its card
  before the context is fitted: the unset context is the largest that leaves the draft its room, and a `--ctx` that
  leaves none is refused by name with the largest that fits. Unset serves the plain path.
- **The glmloop seat (GLM-5.4).** `bloomery-serve --model glm-5.4` serves one sequence: text in, text and tool calls
  out. The name fetches `midagedev/GLM-5.4-GGUF`, our own file, 240 GB in 6 shards, the first choice for this seat
  ([models.md](models.md)); `-m <first shard>` names a copy on disk. The seat reads llama.cpp's form of the model
  (architecture word `glm-loop`), which the published file is in, and the form `bloomery-quantize` writes
  ([quantize.md](quantize.md#glm-54)); the gates hold a cut of the model in both to the same bits. A key the reader
  does not know, or a tensor type the engine does not run, is refused by name. The template opens the think span on
  every reply, so thinking is not switched off; `reasoning_effort` `low` or `high` sets its effort, and anything else
  is the template's `max`. A chat's next turn keeps the prefix it shares with the slot where the two part within the
  last 512 positions read; a request that parts from it earlier goes back to the nearest checkpoint, or to the start. A
  prompt leaves one at its start, 32 ids before its end, at its end, every 16,384 positions and where a user's message
  opens (512 ids or more into the call), so a request that edits the last message, or opens another conversation under
  the same system prompt, reads that message alone. A conversation another one interrupts waits in the prompt cache
  (`--cache-ram`) with its first and its last checkpoint, the last user message's and those at 16,384 positions and its
  doublings, and comes back from there; the slot's files and the cache files (`--slot-save-path`) hold the same. A
  cache file names the cache form its rows are in (`--cache-type-k`), so a server that runs another refuses it by name.
  One such state is 37,824 bytes a position in the default cache form and 1.5 MB for each checkpoint and for the end of
  the conversation [derived]: 0.47 GB at 12,288 positions, 4.57 GB at 120,452 and 9.93 GB at 262,144. The default budget
  is never more than 8 GiB, which is one conversation of at most 226,789 positions [derived]: to keep a longer one, start
  the server with `--cache-ram 9468` or more. The experts take the host's RAM first, so where they leave little the
  default budget is small, and where part of them is read from the drive it is 0 (the start's `cache ram=` line, whose
  `paged=` counts those). A budget you set is not taken from the experts either:
  on a host without the RAM for both, set `BLOOMERY_HOST_ROOM` to the free RAM less the budget, in bytes, and more of
  the experts are read from the drive. The host memory the checkpoints of the whole context take (33 MB at 262,144
  positions [derived]) is counted in the plan and held from the start. The card's routed experts follow the text (`BLOOMERY_RESIDENCY`, on by
  default), and a looped layer's picks count at both of its visits; an answer can then depend on the requests before
  it, and `off` keeps the plan's experts for repeatable text. With `--ctx-size` unset it serves 262,144 positions. The
  plan counts the cache at 8,192 of them and leaves the rest of an RTX 5090 to 1,509 experts (the server's `--plan` on
  the file). A conversation that grows past that takes their room a little at a time, the same count off every layer:
  at least 1,284 are left at 65,536 positions, 1,059 at 131,072 and 684 at 262,144 [derived], and the next conversation
  has them back (`--kv-giveback`, section 6). The cache's form sets how fast it takes them (`--cache-type-k`, section
  6): 37,824 B a position in `hq4`, the default, 57,792 in `q8_0` and 95,232 in `f16`. An unset context is never more
  than the card can find room for as a chat grows: on a free RTX 5090 163,840 positions in `q8_0` (1,489 experts) and
  106,496 in `f16` (1,457), and in any form fewer where another program holds a part of the card. The host's RAM counts
  too, since an expert that leaves the card must be in it: with 222 GB of room for the model the residency keeps more
  of its experts in place and the default is 53,248, and with 214 GB it turns itself off and the default is 81,920 with
  1,317 experts, laid out at the start (the same `--plan`, `BLOOMERY_HOST_ROOM` set). The start's `ctx note:` line then
  says why, and which form or `--ctx-size` serves the whole. A `--ctx-size` past what a chat could grow to is served
  all the same, its rows laid out at the start with the experts that leaves: 262,144 in `q8_0` with 319. The most is
  503,808 positions in `hq4`, 330,752 in `q8_0` and 199,680 in `f16`; more is refused at the start with that number.
  The rows stay on the card: `BLOOMERY_KV_HOST` is refused by name. A prompt of 668 ids and more past the prefix it
  keeps is read with every expert on the card: the ones it does not hold cross a whole layer at a time, a layer ahead
  of the ids, into room borrowed from its own experts, which are all back before the second token. The last 32 ids, and
  a shorter prompt, share the experts with the host. On an RTX 5090 a prompt read this way takes 14 to 16 s, whether it
  has 668 ids or 4,641 [derived; one of 4,126 ids took 14.4 s], and about 13 s more for each further 4,096 [derived;
  one of 16,414 took 55.5 s, one of 40,051 took 153 s, and one of 120,452 took 492 s beside compilers on the host].
  From 4,642 ids to 5,121, and in the same stretch each 4,096 ids further on, the ids shared are the last 33 to 512,
  which takes up to 10 s more [derived]; just past 16,384, from 16,418 ids to 17,051, they are the last 33 to 666. The
  borrowed room needs about 1,050 experts on the card [derived], which an RTX 5090 has until a conversation is about
  150,000 positions long, 100,000 in `q8_0` [derived]. Past it every prompt is shared until the next conversation, and
  the server says why once (`bulk prompt:`). The load line's `bulk_prompt=` says whether whole layers cross at all.
  `BLOOMERY_BULK_PROMPT=off` keeps every prompt shared, and a load that cannot run it refuses `on` by name.
  `BLOOMERY_XSTREAM=split` streams a part of a shorter prompt's experts as well: it reads 542 ids in 7.1 s instead of
  11.7 s, and the room of its ring takes 4.6 % off the settled decode. A client that leaves during its prompt is
  noticed when the prompt has run. Not served: an image, a draft (no next-token layer is run, and the published file
  holds none) and a second slot; the support table ([support.md](support.md)) has a line for each.
- **The ling33 seat (Ling-3.3-flash).** `bloomery-serve --model ling33 -m <first shard>` serves text in,
  text and tool calls out. It reads the GGUF `bloomery-quantize` writes from the publisher's checkpoint (architecture word
  `bailingmoe3`). Our own file is
  [`midagedev/Ling-3.3-flash-GGUF`](https://huggingface.co/midagedev/Ling-3.3-flash-GGUF), 183.2 GB in 12 shards, with the
  draft file (3.89 GB) beside them. `--model ling-3.3-flash` starts it by name and `--hf
  midagedev/Ling-3.3-flash-GGUF:IQ2_XXS-Q3_K` names it: both download the shards and the draft. For files you already
  have, give `-m` the first shard and keep the draft in its folder, or name it with `--draft-model PATH`.
  The checkpoint's vision tower is not read: an image or a video in a chat is
  refused by name, and so is a raw prompt (`/completion`, `/v1/completions`) that spells one of the model's media
  placeholders or holds its id. Replies think unless the request says otherwise, with `chat_template_kwargs`
  `{"enable_thinking": false}` or `reasoning_effort` `none`. The tool calls are the template's own markup, parsed into
  `tool_calls`. Most layers keep a running state in place of a cache, and that state cannot be cut back to an earlier
  position. A chat's next turn keeps everything the slot read when it goes on from there; one that parts from it earlier
  goes back to the nearest checkpoint, or to the start. A prompt leaves one where a user's message opens (512 ids or
  more into the call), 32 ids before its end, at its end and every 65,536 positions, so a request that edits the last
  message, or opens another conversation under the same system prompt, reads that message alone. A conversation another
  one interrupts waits in the prompt cache (`--cache-ram`) with its first and its last checkpoint, the last user
  message's and those at 65,536 positions and its doublings, and comes back from there; the slot's files and the cache
  files (`--slot-save-path`) hold the same. A cache file names the cache form its rows are in (`--cache-type-k`), so a
  server that runs another refuses it by name. One such state is 0.33 GB for each checkpoint and for the end of the
  conversation, and 4,320 bytes a position in the default cache form [derived]: 1.47 GB at 32,768 positions. With
  `--ctx-size` unset the seat serves
  262,144 positions. The plan counts the cache at 8,192 of them, and a conversation that grows past that takes room from
  the card's experts a little at a time, which the next conversation has back (`--kv-giveback`, section 6). The host
  memory the checkpoints of the whole context take is counted in the plan and held from the start. The card's experts
  follow the text (`BLOOMERY_RESIDENCY`, on by default), so an answer can depend on the requests before it, and `off`
  keeps the plan's experts for repeatable text. A long prompt is read a whole layer at a time where the card's experts
  can lend it the room, and the start says so where they cannot (`bulk prompt:`). From 256 ids to 6,144 the card is
  sent each layer's experts that many ids use, the host computes the ones few use, and an expert no id uses is not
  copied unless its place on the card was lent. A longer prompt has every expert copied.
  `BLOOMERY_BULK_SHARE=N` sets the longest prompt read that way and `off` copies every expert for all of them.
  `BLOOMERY_BULK_PROMPT=off` keeps every prompt shared, and a load that cannot run it refuses `on` by name.
  `BLOOMERY_XSTREAM=split` streams a part of a shorter prompt's experts as well, into a ring that takes room from the
  card's experts. A client that leaves during its prompt is noticed when the prompt has run, or its part where the
  prompt runs in parts beside another slot's work (section 3). A request starts from the
  publisher's sampling (temperature 1, top_k 20, top_p 0.95) where the file carries it, as a file
  `bloomery-quantize` writes now does ([quantize.md](quantize.md)). The draft is the
  DSpark checkpoint its publisher ships beside the model, written as a GGUF of its own ([quantize.md](quantize.md)):
  a `dspark-*.gguf` in the model file's folder drafts with no word said, `--draft-model PATH` names one elsewhere, and
  `BLOOMERY_DRAFT=off` runs plain steps. It takes 3.9 GB of the card [derived], so fewer experts stand there, and each
  window verifies as many of its ids as their confidence pays for. The prompt cache and the slot and cache files work
  beside it: behind a conversation put back it starts over on the ids read after it. `BLOOMERY_DRAFT=lookup` drafts
  one id a window from the prompt's and the answer's own ids instead, with no file; behind a conversation put back it
  waits for the next prompt that starts a slot over. With `--parallel N` the plan counts each slot's states, cache and
  checkpoints, and up to four busy slots decode in one pass. Either draft serves one slot: named beside
  `--parallel` above 1 it is refused, and a DSpark file found beside the model gives way. Not served: an image; the
  support table ([support.md](support.md)) has the line.
- **The hy4 seat (Hy4-Flash and Hy4.1-Flash).** One seat serves both: `--model hy4.1-flash` (or `hy4`) and
  `--model hy4-flash` start them by name, and `-m` or `--hf` names another file.
  It opens Tencent's `Q4_K_M` files (AngelSlim), the `Q4_K_M` files llama.cpp's own converter makes and bloomery's own
  file, whose dense weights and head are Q4_K, Q5_K and Q6_K
  ([quantize.md](quantize.md#bloomerys-own-hy41-flash-file)); the `IQ2_M` of that converter passes the header checks
  and has not been run. ISTA-DASLab's GSQ-RCO builds keep the n-gram table in a file of its own, which `--ple` names
  where it is not beside the build (section 1). The template of a converted file and of bloomery's own takes the efforts
  `no_think` and `high` alone: `medium` and `max` go to it as `high`, and `low`, `minimal` and `xhigh` are a 400. A token embedding
  in BF16, as in the GSQ-RCO builds, is read as it is. The n-gram table stays in the
  file: a token reads 64 of its rows (54 or 96 bytes each) from wherever the file is. On an SSD the seat asks the
  drive for those rows alone. On a hard disk, or an array with one in it, it lets the drive read ahead: the first long
  prompt waits while most of the table comes in, and later ones find it in memory for as long as the host keeps it
  there. The load prints which it does (`engram table: drive=rotational advice=read-around`). A converted file writes
  rope sections that place an image's rows by grid, which this seat does not do: such a file serves text, `--mmproj`
  with it is refused, and a projector found beside it is left out with one line that says so. Tencent's file and
  bloomery's own have no such key and take a projector: an image's rows run at the sequence's own positions, as in
  llama.cpp, and not by grid as the model was trained.
  A chat's next turn keeps everything the slot read when it goes on from there. A window layer holds the last 512
  positions alone, so a prompt that parts from the slot's earlier goes back to the nearest checkpoint, or to the start.
  A prompt leaves one at its start, at its end, every 65,536 positions, and where its first and its last user message
  open (512 ids or more into the call), so a request that edits the last message, or opens another conversation under
  the same system prompt, reads that message alone. A prompt call that reads an image leaves the two at its start and
  its end and none inside it, so another question about the same image reads that call again from its start. A
  conversation another one interrupts waits in the prompt cache (`--cache-ram`) with its first and its last checkpoint,
  the last user message's and those at 65,536 positions and its doublings, and comes back from there; the slot's files
  and the cache files (`--slot-save-path`) hold the same. A saved conversation holds nothing of a draft, so one saved
  with a draft goes back without it, and the other way round. It is 14,592 bytes a position, and 17.7 MB for each
  checkpoint and for the end of the conversation [derived]: 0.55 GB at 32,768 positions. The host memory the
  checkpoints of the whole context take (177 MB a slot at 262,144 positions [derived]) is counted in the plan and held
  from the start. Behind a conversation put back the DFly2.1 draft goes on with the next prompt, and the lookup draft
  waits for a prompt that starts a slot over. Two slots do not share a prefix: each reads its own.
  With `BLOOMERY_DRAFT` unset the seat drafts Hy4.1-Flash with its DFly2.1 checkpoint where that lies beside the
  model, and says so; `BLOOMERY_DRAFT=dspark` asks for that draft and stops the load where none fits. It looks for a
  `config.json` with
  `model-00132-of-00132.safetensors` in the model file's own folder, then for a folder whose name ends in `-DFly2.1` in
  or beside that folder, then for a folder beside it that holds the released checkpoint's last file.
  `--draft-model DIR` names the folder, or the safetensors file, instead. It drafts from one slot, so an unset
  `--parallel` is then 1; one above 1, or `auto`, runs a found draft's seat plain, and is refused by name beside a
  draft asked for. A round proposes
  up to seven ids from the caches, the picked rows and the last hidden row the model's own pass left on the card, with a
  confidence each, and one pass of the model verifies them behind the last id. The width of that pass follows the
  measured walls of this machine's windows and the confidences: where most experts run on the host a wide window costs
  several steps. A round whose first id the draft doubts runs the plain step, and a draft that does not pay on the last
  twenty rounds closes: plain steps, with one proposal in sixteen to see whether it would pay again
  (`BLOOMERY_MTP_WIDTH=fixed` always verifies all).
  Read untimed (no timing lease) with bloomery's own Hy4.1-Flash file, ten texts, greedy, 256 ids each, `--ctx-size 8192`:
  on a DGX Spark, one run each way, the draft gave 1.03 to 1.54 times the plain rate, mean 1.23, with the plain run's ids
  on all ten. On an RTX 5090 with seven experts in ten on the host, one hold of the card (plain, drafted, plain) while
  builds ran beside it: mean 1.10 over both plain runs, whose own means lie 6 % apart. Six texts were faster than both
  plain runs and none slower than both. Single texts are not settled there: the plain run repeated, with the same ids,
  read 0.85 to 1.35 of itself, and one of the two code texts read 1.00 of the first plain run and 0.74 of the second.
  `BLOOMERY_DRAFT=off` is the way back.
  The draft's weights and the verify's buffers are a reserve of the
  plan, so a drafted load holds fewer card experts; its embedding rows, 742 MB, are pinned host memory. The load prints what
  the draft takes (`draft cost`: its bytes, and the card experts and the context with it and without). A draft of other
  shapes, or a file a download has not filled, is refused by name, as are the word with no draft beside the model and a
  reserve the plan cannot hold. Hy4-Flash has the same shapes, so the file's names tell the two apart: beside a model
  that states another release, or none, a draft the flag names runs with a warning and a found one does not. A found
  draft never stops the server: refused, with a reserve the plan cannot hold, or with one that leaves the prompt pass no
  room, it leaves plain steps and a `draft unset` line that says why. An image request drafts too. `BLOOMERY_DRAFT=off` runs plain steps whatever is beside the
  model or named. `BLOOMERY_DRAFT=lookup` serves the n-gram draft, one id a
  window, also from one slot: `--parallel` above 1 under either is refused by name, as are the two together. A greedy request keeps the drafted ids that are its rows'
  best ids; a request that samples draws each id from its verified row with the generator the plain steps use. With no
  expert moving and one count of card experts the ids are the plain path's, seed for seed. The last ids of an answer
  `max_tokens` bounds are stepped. `off`, or unset with no draft found or named, serves plain steps, and `mtp` is refused: the
  draft inside Tencent's files is not served.
- **The mistral5 seat (Mistral 5 Nano and Flash).** `--model mistral-5-nano` starts the Nano by name.
  Unset or `mtp`, `BLOOMERY_DRAFT` drafts the model's own next-token block, up to
  three ids a window (another while the block's own chance that all are kept is 0.7), on one slot; `off` serves plain
  steps, and so does an unset lever above one slot, where a set `mtp` is refused. The plan reserves the block's card
  bytes before the context and the experts are fitted, so a drafted load holds fewer card experts than a plain one. A
  greedy request keeps the drafts that are its rows' best ids, and a request that samples takes each id as its own draw
  from its verified row, with the generator the plain steps use: with the experts where the plain path has them
  (`BLOOMERY_RESIDENCY=off`, one count of card experts) the ids are the plain path's, seed for seed. While experts move,
  an expert's tier changes the last bits of its sum, so a long answer may part from the plain one, as two plain requests
  of one server may. A request with an image runs plain steps; `logprobs`, `logit_bias`, `ignore_eos` and constraints
  draft, each kept id picked from its own verified row. The prompt cache, slot files and cache files carry the draft's
  rows; a file saved without the draft is refused by name on a server that drafts and the other way round, and so is one
  an older version saved. A window keeps no id past the turn's end; the last ids of an answer `n_predict`
  bounds are stepped; the rows a window fed past an answer a stop string ended are taken back when the next request cuts
  there. With `BLOOMERY_RESIDENCY` unset the seat runs `quick-p0-s2`: experts move to the card after one miss, planned at
  every id.
  A prompt of 768 ids or more runs in chunks of thousands of rows where the card has FP8 tensor cores (RTX 50, GB10) and
  shares the experts with the host; the load line's `bulk_prompt=` says whether, and why not. A pass borrows the room
  of experts the card holds: where they cannot lend a whole pass, it takes shorter ones (`pass_rows=`), and it is off
  where even the shortest does not fit. `BLOOMERY_BULK_PROMPT=off` keeps the plain passes, and a load that cannot run it refuses `on` by name. A long prompt's
  logits differ from the plain passes' by the card's activation format, and the second token waits until the card
  holds its own experts again (75 to 130 ms on an RTX 5090).
  On such a card the matrices every id reads (the mixers' and attention's projections, the dense and shared
  feed-forward, the draft's and the output) are held as E2M3 words, six bits a weight and an 8-bit power of two for
  every 32: 25 bytes where MXFP8 takes 33. The load fits them from the folder's 16-bit values. `BLOOMERY_MXFP6=off`
  holds MXFP8 instead; the two round differently, so their answers may part. What each costs in KLD is in
  [numbers.md](numbers.md). A line at the start says which words are held and why. A cache saved under one is another
  model's to a server that holds the other: a cache file is refused by name, and a restart starts with an empty cache.

### 9.4 Nemotron

The nemotron seat serves Nemotron 3 Nano 4B (`--model nemotron -m PATH`), Nemotron 3.5 Bolt 74B-A9B,
Nemotron-3.5-Lightning 30B-A3B and Nemotron-Labs-Cascade-3-30B-A3B with resident multi-slot (`--parallel N|auto`): a
placement of more than one card or with a tier card, and a draft lever are refused. A Mamba-2 state cannot step back, so the seat keeps it at checkpoints: host
copies of every Mamba-2 layer's scan state and conv ring (`--checkpoint-budget` sets the bytes), taken at the end of
each prompt call, every 16,384 positions inside it, and at the message starts a prompt call is cut at (its first
message start and its last three, a cut only where both runs keep at least 9 ids). A request keeps the prefix it
shares with the held sequence as far as the whole of it or the nearest checkpoint at or below the shared prefix, and
feeds the rest; with no checkpoint below the shared prefix the slot resets. A load keeps as many checkpoints as its
context has marks (every 16,384 positions, and its end) and one more: 17 at the default 262,144 positions, 2 at 1,024, so
a small `--ctx-size` evicts message cuts and restarts from the nearest checkpoint that stands. An agent turn that extends the last
prompt restarts from that prompt's end, and a retry of the last turn or of the call before it from the start of that
message. The seat runs no prompt cache. A Bolt or Lightning load the card cannot hold keeps the rest of its routed experts on the host, and pages past the
host's room on the NVMe tier (section 5.4).

### 9.5 Decision models

The decide seat answers SystemOne requests, one at a time, for three decision models: Clef-Flash (a joint schema head,
and images with an encoder), lev (`--hf ggml-org/lev-GGUF:Q4_K_M`, a label readout; its file's
`qwen35.decision.type` picks it, and its request is rendered by the file's own `systemone` template) and NVIDIA
Nemotron 3.5 Decision 8B.

```sh
curl -s http://127.0.0.1:8080/v1/systemone -d '{"state": "User: what is the weather in Seoul tomorrow? Tools available: web_search, calculator.",
  "questions": {"tool": {"type": "choice", "instructions": "Which tool should the agent call next?",
    "criteria": {"web_search": "Look something up online", "calculator": "Do arithmetic", "none": "Answer directly"}}}}'
```

**Two layouts of the Clef-Flash GGUF.** llama.cpp's `clef` layout carries the joint head inside the file (bartowski's
current upload), so `bloomery-serve --hf bartowski/Cloudflare_clef-flash-GGUF:Q5_K_M` needs no head flag. The earlier
`qwen35` layout takes the release's head file: `--head joint_head.safetensors`, its `joint_head_config.json` beside
it. A `--head` beside a `clef` file replaces the file's own head.

**Nemotron 3.5 Decision 8B.** `-m` takes NVIDIA's own NVFP4 checkpoint folder (no conversion) or a GGUF of it
(`mistral3.decision.type` picks the row; NVFP4 with FP8, Q3_K to Q6_K, Q8_0 or BF16 projections). It is an encoder:
each question is one read of the state and the question, every position attending every other, and no K/V cache is
kept between reads. Choice, score and yes/no (`noul`) questions are answered, up to 256 options and 512 questions a
request; it reads text alone, so an image is a 501. A read is at most the server's context, up to the model's 131,072
tokens: a longer one is a 400 that names the question, and nothing is truncated. `--ubatch-size` is refused, a read
being one pass.

The time of one question on an RTX 5090 (driver 615.71.09, 600 W; the server's defaults; the request's wall at the
client, the median of five requests, or of two at 130,034 tokens and at the GGUF's 64,021). The GGUF is
`NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf`:

| Read | NVIDIA's NVFP4 folder | `Q4_K_M` GGUF |
|---:|---:|---:|
| 143 tokens | 14 ms | 22 ms |
| 1,031 tokens | 49 ms | 95 ms |
| 4,017 tokens | 0.24 s | 0.42 s |
| 16,027 tokens | 1.95 s | 2.7 s |
| 32,036 tokens | 6.5 s | 7.9 s |
| 64,021 tokens | 23.4 s | 26.3 s |
| 130,034 tokens | 91.2 s | 96.8 s |

Every position reads every other, so the time grows faster than the read: on the NVFP4 folder twice the tokens cost 3.3 times
the time at 32,036 and 3.6 times at 64,021. A request of several questions reads the state once a question.

On a GPU with FP4 and FP8 units (RTX 50 series, DGX Spark) the NVFP4 file's products run on them, and the rows they read
are rounded to 4 and 8 bits, the widths NVIDIA's calibration names. That moves the probabilities: over 193 questions each
one's furthest probability is 0.028 from a run of the same weights with unrounded rows on average and 0.226 at most.
NVIDIA's own rounding in transformers gives 0.028 and 0.147 over the same questions. A close question can turn: on 160 of
them the top answer differed in 7 here and in 9 with NVIDIA's, none here with a margin over 0.08.

`/v1/systemone` follows llama.cpp's decision server wire (`model` optional, `/v1/models`, 501 for video and for an
image when the seat has no encoder, upstream's `confidence` formula). A generative seat answers the same route too,
section 11.1.

A failure of the engine while it answers is a 500 `server_error` carrying the engine's words, and it is the failure that
ends the server (`Shared::fail`, `crates/serve/src/decide.rs`).

### 9.6 The other launchers

The release ships `bloomery-serve` alone. A source build also has `generate_ds41` (token ids in, greedy ids out),
`generate_glm5next`, `generate_qwen3moe`, `bloomery-chat` (streams text) and the standalone servers
`bloomery-serve-ds41` and `bloomery-serve-qwen38` ([`BUILD.md`](BUILD.md)). They read the same placement flags and
variables, before any lever of theirs, and `--list-devices` prints the devices on each. Their model is
`$BLOOMERY_REF_MODEL`, which `-ngl N` compares with. Every seat and flag is its binary's `--help`.

| Launcher | `--cpu-moe`, `-ncmoe`, `-ot` | `-devd` |
|---|---|---|
| `bloomery-serve` (by seat) | the qwen38 seat | the V4.1 seat |
| `bloomery-serve-ds41`, `generate_ds41` | refused | accepted |
| `bloomery-serve-qwen38` | accepted | refused |
| `generate_qwen3moe` | on a qwen4exp file; refused on any other | refused |
| `generate_glm5next`, `bloomery-chat` | refused | refused |

`-ts`'s shares set a budget only on a load that names its card: `generate_qwen3moe` refuses them unless a flag that
names cards gives the load a `--place`. `-fitt` is read on every launcher. Each launcher refuses an argument it has no
flag for, by name, with its usage.

## 10. Images, video and embeddings

### 10.1 Image input

The V4.1, Qwen3.8, Qwen3.6, MiniCPM-V 4.7, Sage-A1.5, GLM-5.3 and Clef seats read images when they have a vision
encoder: `--mmproj <file>` names the model's encoder GGUF (on V4.1, `mmproj-DeepSeek-V4.1-Flash-BF16.gguf`, or the file llama.cpp mainline's `convert_hf_to_gguf.py --mmproj` writes: it leaves out `clip.vision.image_max_tokens` and `clip.vision.image_max_wh_ratio`, which the load takes from mtmd's values and names on stderr, and holds the patch embedding as f32, which the upload narrows to bf16 when every value is exact). Under
`--hf` with no `--mmproj`, every image seat takes the repo's own projector, unless `--no-mmproj` says none. Qwen3.8
skips that projector when its MTP draft is on or its prompt is fed a step an id, so it needs `--mmproj <file>` for
images with MTP. The V4.1, qwen38, qwen3 and GLM-5.3 seats (and every tiered/hybrid vision seat) keep an auto-discovered projector resident on GPU
when the text model keeps the same card experts and context with it; when a GPU stage reserve would shrink `--ctx`,
evict card experts, break whole-card fit, or fail OOM, every registered vision projector (`qwen3vl_merger`, `pixtral`,
`glm5v`, `deepseek41v`, `hy_v4_flash`, `inkling2v`, `minicpmv4_7`, `gemma4v`) automatically switches to adaptive
on-demand offload (`seat=on-demand`, 0 B static VRAM reserve: probes live free GPU VRAM on each image request, loads
the GPU tower transiently and frees it right after encoding when headroom allows, or falls back seamlessly to the
pure-Rust host CPU tower when VRAM is tight). Use `--mmproj-offload auto|on-demand|gpu|cpu` to control this explicitly:
`auto` (default), `on-demand` (always 0 B static VRAM reserve with transient GPU + CPU fallback), `gpu` (keep resident
on GPU), or `cpu` / `--no-mmproj-offload` (always host CPU, `seat=host-offload`, 0 B GPU VRAM). Pass `--no-mmproj` to
disable image input. An explicit `--mmproj <file>` under `auto` stays resident on GPU whenever it fits, and
automatically switches to `seat=on-demand` if the GPU reserve would cause the requested plan (e.g. a large `--ctx`) to
fail OOM. Qwen3-30B-A3B has no encoder and refuses `--mmproj`. A file of another encoder is refused.

- **Sending an image.** PNG or JPEG bytes inside the request: an OpenAI `image_url` part holding a `data:` URL, or an
  Anthropic `image` block with a base64 source. Any other URL is refused, not fetched.
- **Where the encoder sits.** It sits on a card the plan leaves off (`seat=off-plan`), as a named reserve the plan
  counts on the stage card (`seat=stage-reserve`), on-demand with 0 B static VRAM reserve (`seat=on-demand`, loading
  onto GPU transiently per image when live VRAM permits else falling back to host CPU), or permanently on host CPU
  (`seat=host-offload`, 0 B GPU VRAM, via `--no-mmproj-offload` / `--mmproj-offload cpu`). The `vision` line names the
  seat and its resident bytes (V4.1's is 1.31 GB; GLM-5.3's is 3.14 GB; `on-demand` reports 0 B resident).
- **Caching.** On V4.1 an image span rides the prompt cache like its ids. The prepared-image cache keeps at most 512
  MiB per server, least recently used first out (a 1280×720 screenshot prepares to about 5.6 MB on V4.1 and about 11.3
  MB on the Qwen3-VL and GLM encoders [derived]). A cached image skips decoding but is still hashed.
- **Memory bound.** A chat request's new images, and every image of a batched embedding input, share a fixed 64 MiB
  decoded-RGB budget. Headers are checked before decoder output is allocated, and a request whose new images pass the
  budget is a named 400. The bound covers retained RGB and prepared patches, not total process memory.
- **Without an encoder** `/props` answers `vision: false`. A generative seat answers a request with an image with a 400
  (`image input is not supported: this server reads text only`); the Clef decide seat with a 501 and llama.cpp's hint.
  Lev takes no image: `--mmproj` beside it is refused, and a request with an image is a 501.
- **Qwen3.8** drafts on an image load by the same rule as a text load, and refuses `BLOOMERY_PREFILL=steps` beside
  `--mmproj`. A sequence that holds an image enters the prompt cache and a slot file as a text sequence does: a saved state
  carries its images, a request may take the prefix of another slot's sequence that holds them, and every point a state
  or a share is cut to holds whole images. The cache keeps the image only while a checkpoint at its end is kept (the
  README's known limits).

### 10.2 Video input

A model with a video rule reads a clip when `ffmpeg` and `ffprobe` (5.1 or newer) are on `PATH`; the server looks once
at start, prints one `video:` line and answers `/props` with `modalities.video` true. A clip is an `input_video` part
(`{"data": <base64>, "format": "mp4"}`) or a `video_url` part holding a `data:video/*;base64,` URL; any other URL is
refused, and so is a body over 64 MiB. The server writes the clip to a private (0600) temp file and reads it only in
one of these containers: MP4/MOV, Matroska/WebM, AVI, FLV, MPEG-PS, MPEG-TS and Ogg. It plans the frames by the model's
rule (rate, frame bounds, group size, token cap) under the context the request's text leaves, and has ffmpeg decode
only those frames. Without ffmpeg, a clip is a 400 that names the fix.

### 10.3 Embeddings

`POST /v1/embeddings` (OpenAI's shape: `encoding_format` `float` or `base64`, `dimensions`) and `/embedding` or
`/embeddings` (llama-server's own array) answer from an embedding model held beside the chat model: `--embd-model FILE`
or `--embd-hf <repo>[:<quant>]`. With none they answer 501 `not_supported_error`, naming the flags the server's command line
takes (`--embd-model` or `--embd-hf` here) and no others: `bloomery-serve-metal` takes no embedding model, so its 501 says
it has no embeddings side model.

- **Models.** The `gemma-embedding2` feature serves EmbeddingGemma v1 (`gemma-embedding`, 300M, up to 2048 tokens) and
  EmbeddingGemma 2 (up to 8192 tokens), both Q8_0, on a separate thread and card stream. Both serve 128, 256 and 512
  MRL cuts and the full width, cut before normalization. A file whose output width is below 128 is refused.
- **Input.** `input`, or `content`, as llama-server reads it: a string, a list of ids, a list of strings and ids, or a
  list of these. `embd_normalize` is `-1` (none), `0` (int16 range), `1` (taxicab), `2` (euclidean, the default) or a
  higher p-norm. An input past the model's context is a 400 `exceed_context_size_error`; there is no batch limit.
- **`prompt_name`** selects a prefix by exact name from the model's `config_sentence_transformers.json` `prompts` map,
  such as `query` or `document`, read at startup beside `--embd-model` or from the `--embd-hf` repo. The configured
  bytes are prepended to each text input with no separator. Without `prompt_name`, input is unchanged, even if the
  config sets `default_prompt_name`. An unknown or non-string name, and token-id or media inputs with it, are a 400.
- **Where it sits.** On the smallest card outside the chat plan, else as a named `embedding model` reserve on the stage
  card, which lowers the chat expert budget. `--mmproj` and `--embd-model` on the same off-plan card do not count each
  other's bytes; the second open fails by name if the card is short.
- **Names.** The response `model` is the embedding file name, listed separately in `/v1/models` with `meta.n_embd`,
  `meta.n_ctx` and `meta.prompt_names`; `/props` adds `embedding_model`. On `/v1/embeddings`, a `model` that is not the
  embedding model's name is a 400; `/embedding` and `/embeddings` ignore `model`.
- **`--embd-cache-bytes N`** turns on an LRU cache of pooled vectors and image tower outputs with one byte budget (off,
  `0`, by default). Audio inputs do not use the vector cache.

### 10.4 EmbeddingGemma 2 images and audio

Add these flags to the chat model's command (the release build has the features):

```text
--embd-model embeddinggemma-2-Q8_0.gguf
--embd-mmproj mmproj-embeddinggemma-2-BF16.gguf
--embd-ctx 8192
```

`--embd-hf` selects the text file and the BF16 projector from one repository; `--embd-no-mmproj` turns that projector
off. A local `--embd-model` loads images only with an explicit `--embd-mmproj`. The projector's vision matrices must be
BF16. With `clip.audio.projector_type=gemma4a`, the side seat also loads the audio tower, and an embedding input may
carry decoded f32 PCM audio.

Send one object per input inside OpenAI's `input` array:

```json
{
  "input": [
    {
      "content": [
        {"type": "text", "text": "A description of this picture:"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
      ]
    }
  ],
  "dimensions": 256
}
```

Image parts stay in input order. Each image is resized with mtmd's aspect-preserving canvas, bicubic filter and
centered black padding, within 70 to 1120 pooled image tokens (`--embd-image-min-tokens`, `--embd-image-max-tokens`).
`<|image>` and `<image|>` wrap each image's rows in the single bidirectional pass, as in the pinned mainline server.
Video frames go in as a first text part `Video:` followed by `image_url` frames, or as the video parts of section 10.2.

To compare a running server with saved llama-server vectors:

```sh
python3 tools/ref/emb2/server_vectors.py compare --url http://127.0.0.1:8080 \
  --set "$BLOOMERY_DATA/ref_gemma_embedding2_server" \
  --image free-448x448=/path/to/free-448x448.png --mix-image free-448x448
```

Add `--ids-dir "$BLOOMERY_DATA/ref-tokenizer-gemma4"` and `--case NAME` for text cases. Each row prints cosine and
maximum absolute difference; the tool applies no acceptance band. The gates are `just gate-gpu-gemma4v-tower` and
`just gate-gpu-gemma-embedding2-e2e`.

## 11. API reference

### 11.1 Routes

- **llama-server's routes**: `/completion`, `/apply-template`, `/tokenize`, `/detokenize`, `/slots`, `/metrics`,
  `/props`, `/health`, streaming, `cache_prompt`. OpenAI SDKs, curl and llama-server tutorials apply as they are.
- **The cache**: `GET /cache`, `POST /cache/clear`, `POST /cache/release` and `POST /cache/fork`, bloomery's own
  (section 6): what the slots and the prompt cache hold, the clear that names what it drops, per-session release by
  `cache_key`, and the fork that makes a named cache from a prompt.
- **OpenAI chat completions**: `/v1/chat/completions`, with tool calls and `reasoning_content` (section 11.3).
- **OpenAI text completions**: `POST /v1/completions` runs `/completion` in OpenAI's shape (`object:
  "text_completion"`, `choices`, `usage`, a stream ending in `data: [DONE]`). One prompt a request: a `prompt` array
  of several prompts, `echo`, a non-empty `suffix`, `best_of > 1` and `logprobs` are refused by name.
- **Several choices**: `n` on `/v1/chat/completions` and `/v1/completions` answers that many choices of the prompt.
  Choice `i` samples with the request's `seed` plus `i`, so choice 0 is the answer `n` 1 gives. The choices queue
  together, so `n` is at most the free slots plus the queue depth, less the requests already waiting. Each choice is a
  request of its own: it takes a slot and runs its own prompt call, so `n` does not evaluate the prompt once for all of
  them. A choice keeps the prefix any request would keep (what its slot holds, the prompt cache, and on the qwen38 seat
  another slot's sequence at its nearest checkpoint). `usage` counts the prompt once; `timings` are the first
  choice's. Other routes refuse `n` above 1.
- **OpenAI Responses**: `POST /v1/responses` and `/v1/responses/input_tokens`. A response is kept unless the request
  sends `store: false`: `GET /v1/responses/{id}` reads it, `DELETE` drops it, and `previous_response_id` continues its
  conversation (its input and output, not its `instructions`). An unknown, unstored, or deleted `previous_response_id`
  answers HTTP 400 with OpenAI's Responses error object (`error.code = "previous_response_not_found"`,
  `error.type = "invalid_request_error"`, `error.param = "previous_response_id"`). With API keys a stored response
  belongs to the key that made it: to a request of another key its id is an unknown one, for `GET`, `DELETE`, the cancel
  and `previous_response_id`, so clients that share an id share a key. `background: true` answers `queued`
  at once; poll `GET`,
  or end it with `POST /v1/responses/{id}/cancel`. The server keeps at most 1,024 responses and 256 MiB of JSON text,
  oldest finished first out, and loses them all when it stops. A background request gets 503 with `Retry-After` while
  the running ones fill either bound. A `namespace` tool (Codex's `multi_agent_v1`) is flattened: each function inside
  it serves under its bare name, and its calls carry the namespace in the `function_call` item's `namespace` field.
  `conversation`, an `item_reference` item and `background: true` with `store: false` or `stream: true` are refused.
- **Anthropic Messages**: `POST /v1/messages` and `/v1/messages/count_tokens`, as llama-server serves them.
  `thinking: {"type": "disabled"}` is `enable_thinking: false` (each template answers it as it answers that switch,
  and one with `chat_template_kwargs.enable_thinking: true` beside it is a 400), and `thinking: {"type": "enabled",
  "budget_tokens": N}` is `reasoning_budget: N`, except where the model's own markup holds the reasoning (Inkling 2,
  Muse Spark): on this route a cap above 0 is not kept there, the request runs with the template's own thinking and no
  cap, and the server's stderr prints one line a request naming it (`thinking.budget_tokens N is not kept`). The answer
  carries no field for it.
- **Chat token counts**: `POST /chat/completions/input_tokens` (and `/v1/`) answers `{"input_tokens": N}` for the
  same chat request, an image as its span; `max_tokens` is not needed.
- **Prompt ids**: `POST /apply-template` takes a chat request's `messages`, tools and template options and answers
  `{"prompt": "..."}`. `"return_prompt_ids": true` adds `"prompt_ids"` with the same guarded tokenization as chat;
  tokenizing the returned `prompt` with `/tokenize` is not the same, because that route parses special-token
  spellings. Media placeholders are not expanded in either field.
- **Model lookup**: `GET /v1/models/{model}` (and `/models/{model}`) answers the one `/v1/models` entry of that name;
  a name the server does not serve is a 404 naming the models it does. For Ollama clients, `GET /api/tags` answers the
  model list in Ollama's shape, and `POST /api/show` with `{"model": NAME}` the chat model's template, format,
  architecture and quant, the served context as `<arch>.context_length` and its `capabilities` (`completion`,
  `tools`, `vision`; `embedding` for the embedding model). A decision model's server answers `/api/tags` and the
  lookup but not `/api/show`. Ollama's other routes are not served.
- **`chat_template_caps`** on `GET /props` states what the chat template takes, in llama-server's keys
  (`common/jinja/caps.h`), read once when the server binds and the same answer `/api/show` lists `tools` from.
  `supports_tools` is true when a request with `tools` is accepted and its calls parsed (the template teaches a markup
  this server reads; any other template answers that request with a 501), `supports_tool_calls` when the template
  renders an assistant message's `tool_calls` and the `tool` message that answers it, `supports_parallel_tool_calls`
  when the server takes tools and the template renders a message with two calls, and `supports_system_role` when a
  system message's text reaches the model. The server renders those probe conversations itself, so a key is false where
  the render does not show the part, never a guess. The keys llama-server reports about content shapes and reasoning
  are not reported.
- **`/v1/systemone` on a generative seat**: the decision models' request, answered by the general model. The schema
  text goes in the system message and the state in the user message, and the reply is held to a JSON object by the
  structured-output path. Each question's scores are the logits of the token its options start with, read where the
  model picks, and `choice`, `probabilities`, `confidence` and `score` follow the decision models' formulas. Options one
  token does not tell apart are asked by letter (`A = ab`, `B = ac`); more such options than 26 letters is a 400. A
  request may add `cache_prompt` (default `true`).
- **Compressed bodies**: a body sent with `Content-Encoding: gzip` (or `x-gzip`) or `deflate` is read decoded. The 64
  MiB body limit holds for the bytes sent and for the decoded body. A body that does not decode is a 400; any other
  coding, or a list of two or more, is a 415 whose `Accept-Encoding` names `gzip, deflate`.
- **Errors** answer llama-server's object, `{"error": {"code": 400, "message": "...", "type":
  "invalid_request_error"}}`, plus OpenAI's `param` when the error is about one request field (its top-level name). An
  unknown `previous_response_id` on `/v1/responses` (or `/v1/responses/input_tokens`) answers HTTP 400 with OpenAI's
  string `code: "previous_response_not_found"`. The Anthropic Messages API keeps its own error object. A route the server does not have is a 404 that starts with the
  method and path.

### 11.2 Request fields

A request field is read, refused or ignored.

- **Read.** Sampling fields such as `temperature` reject wrong types and non-finite values; `n_predict` and
  `repeat_last_n` keep llama-server's count limits. `null` is unset.
- **Refused by name** (a 400 naming the field): `samplers` naming a sampler this server lacks (`infill`, `adaptive_p`
  beside an `adaptive_target` of 0 or more), one llama-server has no name for, or more than 16 entries;
  `dry_allowed_length` or `dry_penalty_last_n` below 0 and a `dry_sequence_breakers` that is not a non-empty array of
  at most 64 distinct strings, or that resolves past the bounds of section 2; `n_predict` or `max_tokens`
  outside -1 to i32::MAX; a non-empty `grammar`;
  probabilities on a route that renders none (`/completion` takes `n_probs`, `/v1/chat/completions` takes `logprobs`
  and `top_logprobs`); `n` above 1 outside the routes of section 11.1. `/tokenize` refuses a missing or non-string
  `content`.
- **`stop`** (`stop_sequences` on `/v1/messages`): at most 64 strings and 4,096 bytes in all; a request past either is
  a 400 that says which.
- **Ignored.** A field the server does not know (section 2).
- **`logit_bias`**: OpenAI's object from token ids to a number in -100 to 100, added to that id's logit before every
  pick, on `/completion`, `/v1/completions`, `/v1/chat/completions` and `/v1/responses`. It applies to greedy, sampled
  and structured-output requests, with or without a draft. Under `ignore_eos` the stop ids stay at -inf. Under a schema
  the bias reorders the ids the schema allows and lets in no other. `logprobs` report the model's own row, before the
  bias. Other forms (an array of pairs, `false`, a token's text), a key that is no id, a value out of range and an id
  named twice are refused.
- **`output_lang`**, **`output_lang_bias`**, **`output_lang_scope`**, **`output_lang_gloss`** (server defaults via
  `--output-lang`, `--output-lang-bias`, `--output-lang-scope`, `--output-lang-gloss`): decoding-time script filter that suppresses foreign-script mixing
  (such as Chinese Han characters, Japanese kana, CJK fullwidth punctuation, or Cyrillic slipping into Korean answers)
  without LoRA or weight edits. Works across `/v1/chat/completions`, `/v1/messages`, `/completion`, `/v1/completions`,
  and `/v1/responses`, on greedy, sampled, structured-output, and drafted (`drafts_sampled`) paths alike.
  - `output_lang`: comma-separated language or script preset (`ko`, `ja`, `zh`, `en`/`latin`, `ru`, `ar`, `th`, `hi`,
    `he`, or composable scripts `hangul`, `hanja`/`han`/`cjk`, `kana`, `cjk_punct`), or `false` / `null` / `"off"` /
    `"none"` / `""` to disable a server default for one request. Under `ko`, Hangul, ASCII (English terms, code,
    markdown), common math/Greek symbols (`α..ω`, `Α..Ω`), emoji, unit and number symbols (`㎡`, `㎏`, `㉑`),
    parenthesized and circled Hangul (`㈜`, `㉠`), Korean brackets and tilde (`「」『』`, `〈〉《》`, `～`), and
    special/stop tokens stay allowed while CJK ideographs (the parenthesized and circled ones, `㈱`, included), kana,
    Chinese fullwidth punctuation (`，`, `。`, `：`, `（）`, `【】`), and other foreign scripts are penalized. Multi-byte
    UTF-8 byte-level BPE fragments are tracked with exact prefix reachability so split-byte tokens cannot bypass the
    filter or corrupt UTF-8. The filter bans tokens the model draws, not text a program fixes: under a JSON schema or a
    forced call, forced runs (keys, literals, a call's name) are written as the program says, and where every id the
    schema allows at a pick is blocked the schema wins and takes one, so `hard` is no zero-leakage guarantee on
    structured output. `/v1/systemone`'s `probabilities` and `confidence` are read from the model's own row, not the
    filtered one. The server keeps the compiled tables of the 16 most recently used `output_lang` sets.
  - `output_lang_bias`: `"hard"` (`-inf` ban) or a finite negative number (default `-5.0` soft bias, calibrated to stop
    accidental leakage while still allowing explicit translation/i18n requests to break through). Under `hard`, a
    stream that stands inside a character (after a lead byte the set allows, such as `0xE3`) draws only from the ids that
    finish it, so a banned continuation cannot leave a cut character (U+FFFD) behind it. A sequence the answer still
    carries broken (a token limit inside a character, a vocabulary with no piece that finishes it) is named: the
    response's `timings.script_cut` and the request's stderr finish line (`output_lang cut <n>`).
  - `output_lang_gloss`: `true` (default) or `false`; the server flag is `--output-lang-gloss on|off`. A set that holds
    Hangul and bans Han (`ko`, `hangul`, `ko,kana`) allows the Han characters of a **Hanja gloss**, a word's Chinese
    characters in brackets right behind it: `채무불이행(債務不履行)`, `의무(義務)`, `실학사상(實學思想)`. The stream
    stands inside a gloss from a `(` (or `（`) written behind a Hangul syllable and at most one space until a `)` (or
    `）`), any character that is not a Han character, `·`, `、` or a space, or the 12th Han character; inside it the Han
    ideographs are not penalized, under soft and hard alike. Kana, Cyrillic, fullwidth punctuation and every other
    banned script stay banned in a gloss, and outside one nothing changes: `시스템에서的一致性` and `Raft(概述)` are
    still filtered, and the same rows of the same bias are applied there as before. The rule reads only what is
    already written, so `실학사상(實學思想, 17~19세기)` gets its four Han before the comma that ends the gloss. A
    character split into bytes inside a gloss is finished as it is anywhere else under `hard`. `false` (or the flag
    `off`) puts back the ban on every Han character; a set that already allows Han (`ko,hanja`, `ja`, `zh`) has no
    gloss to allow. `output_lang_gloss` without an active `output_lang` is a 400 naming the field, as the bias and the
    scope are. The gloss's table is compiled once with its set (one more scan of the vocabulary, with the set's first
    request), not per request.
  - `output_lang_scope`: `"answer"` (default — pauses inside `<think>...</think>` or the model's configured `ThinkTags`
    so reasoning keeps its native quality and activates on the final answer; block-protocol models without tag spans are
    filtered throughout) or `"all"`. `logprobs` report the model's unbiased row before script filtering, matching
    `logit_bias`.
  - When a server default is configured, `GET /props` includes
    `"output_lang": {"lang": ..., "bias": ..., "scope": ..., "gloss": ...}`.
    Unknown languages, non-negative biases, a `output_lang_gloss` that is not a boolean, or
    `output_lang_bias`/`output_lang_scope`/`output_lang_gloss` without an active `output_lang` are 400s naming the field. See [`research/output-lang-filter.md`](research/output-lang-filter.md) for the design,
    bias sweep, and multi-model GB10 benchmarks.
- **Special-token spellings in client text are text.** llama-server parses special tokens in the rendered chat prompt,
  so a message that spells `<|im_start|>` writes a turn marker. This server keeps what a client sends as text: a
  special-token spelling in a user, system or tool message, a role or name, a tool call's name or arguments, a tool's
  description or schema, or a `chat_template_kwargs` value tokenizes as its characters, while the tokens the template
  writes stay tokens. An assistant message's content and reasoning keep the special ids the model printed, except the
  tags of the template's tool-call markup, which are text there: a call comes back in `tool_calls`. The marking
  is in `crates/serve/src/guard.rs`; a template that slices a marked text through its mark is a 400 naming it. Not
  covered: a template that builds a spelling from its own pieces around a client string. A `/completion` prompt is
  the client's own tokenization and still parses special tokens.

### 11.3 Tool calls and reasoning

**Tool calls on every generative model.** DeepSeek-V4.1-Flash (DSML), GLM-5.3-Flash (its XML), Qwen3-30B (Hermes
JSON), Qwen3.6-35B and Qwen3.8-Flash-Next (the `<function=…><parameter=…>` markup, a value on lines of its own) and
MiMo-V2.6 (the same tags, a value bare between them) and Amazon Ergo (`<ctrl3>{"name":…,"arguments":{…}}<ctrl4>`, calls
back to back after the reasoning span) parse into `tool_calls` and `tool_use` blocks. Which framing a template uses is
read from the call it renders, and a `tool_choice` that forces a call writes it in that framing.

- **A cut call.** A generation the token limit or a `stop` string cuts inside a call answers 200: the call's text as
  `content` while its name is not whole, and on the chat route the call with the arguments read so far once it is
  (Amazon Ergo's call counts as begun once its name and the `{` that opens its arguments are read). `finish_reason` is
  `length` for the limit; for a `stop` string it is `stop`, not `tool_calls`, when the answer's last call is the cut
  one. A generation that ends on its own inside a call is a 500 naming the call.
- **A block that is no call (Inkling 2).** A block header followed by prose where the function's name goes (no plain
  name before `<|content_invoke_tool_json|>`: a line break or a `<` first, or an empty name) answers 200, not 500: the
  block, header and end tag included, is `content` as the model wrote it, streamed and not, the reasoning and every
  call before or after it are read as ever, and `finish_reason` is the one a plain reply gets (`stop`, or `tool_calls`
  when a call parsed). The answer carries no field for it; the server's stderr prints one line a request naming the
  blocks (`request <id> <path>: N reply block(s) opened like a tool call but named no function`), on every route that
  parses calls, and none for a clean reply. A call with a name whose body is not the template's is still a 500 naming
  it, and a forced `tool_choice` cannot meet the case, since its program writes the header and the name.
- **DSML spellings.** DeepSeek-V4.1 writes its DSML tags with a space after the token (`<｜DSML｜ invoke>`), V4
  without. The V4.1 GGUFs carry V4's template, so a `deepseek41` file is served with that template respelled as V4.1's,
  and one line at start says so. A template given by `--chat-template-file` (the V4.1, Qwen3, Qwen3.8, GLM, MiMo and
  Nemotron seats take it) is respelled the same way. The file is read once at startup.
- **Streaming.** A streamed `/v1/chat/completions` sends a call as the model writes it, in OpenAI's shape: the first
  delta carries `index`, `id`, `type` and `function.name`, and `function.arguments` fragments follow. A text value is
  released as it arrives up to a tail that could still become a closing tag; a number or JSON value when it is
  complete. Markup that stops being a call after its name went out ends the stream with an error event naming the
  call. `/v1/messages` and `/v1/responses` streams send a call when it closes.
- **Markup tokens.** A think tag or a call's own tag held as one special token is markup only where the model
  generated that token: the tags around a call in Qwen3-Coder's, Hermes', GLM's, Ling's, Solar's, Hy4's, ERNIE 5.5's
  and Amazon Ergo's markup, Mistral's `[TOOL_CALLS]` and `[ARGS]`, the message and block tags of Muse Spark and
  Inkling 2, and the `｜DSML｜` inside each of DeepSeek's. The same characters in ordinary tokens stay reasoning or
  content. A call opened by a special token needs a special closing token too. A Hermes `<tool_call>` opener at the end of output is an
  unterminated call. `bash tools/ref/serve-control-markers.sh URL OUTPUT_DIR` saves reproductions of these cases
  against a running server.
- **Watched calls.** Under `tool_choice` `"auto"` (or none) with tools, the reply is free until the model writes its
  format's call opener; from there the call follows a program until it closes. The program holds the format's markup,
  the tools' names and each tool's schema. A tool schema that is invalid is a 400. A valid one may go outside the subset
  of section 11.4: the call is then held to a wider schema, as the next item says. Muse Spark's replies, Inkling 2's and
  Qwen3-Coder's bare first call are not watched.
- **What a watch costs.** While a watched reply is free text, reasoning included, the request takes the steps, the draft
  passes and the logits reads it would take without the watch, and writes the same ids. In a call no part of the text is
  fed apart: a call whose ids the program all allows takes the steps or the passes the same ids take without the watch.
  A draft that takes sampled requests goes on through the opener, the names and the markup: a pass ends where the draft
  missed or the program overruled it, as it ends at a miss with nothing held. A model served with no draft takes one step
  an id, held or not. Where the program fixes the text the model spells it in tokens of its own: the id is its likeliest
  one where that writes the text, and the program's own where the model wants other text, for a sampled request too, and
  neither `logit_bias` nor `output_lang` moves it. A token that goes on into one argument's name and not another's is a
  choice, not fixed text, and the request draws it. The rows are read only as far as a pick needs:
  - A greedy request takes a row's likeliest id with no logit read where the program allows it, and so does a sampled
    one where the program fixes the text.
  - Any other row of a pass is read as its 64 best logits, and the id is picked among those the program allows.
  - A row those do not decide is read whole, for that one id: a number's digits can all lie past the 64 best.
  - A sampled request's step reads its row whole, as it does without the watch, but none where the program fixes the
    text.

  The id is the one the whole row gives in every case. A request reads whole rows inside a call with `logprobs`,
  `logit_bias` or `output_lang`, with `top_k` 0 or below, with `top_k` over 64 (the penalties' window added where they
  are on), and with a sampler that reads whole rows outside a call too (DRY, XTC, typical-p, top-n-sigma, dynamic
  temperature, mirostat, a `samplers` list of its own order). A forced call and a `response_format` read their rows the
  same way.
  Two servers do more for a greedy request with nothing held. The Metal server's drafts serve the free text of a greedy
  request, end their pass with the opener and leave its calls to plain steps; behind a call, and in the next turn on the
  same slot, they propose again. A server that launches a greedy request's next step before it has read the last one's id
  (Qwen4 with no draft) launches none inside a call, since the program may refuse that id.
  What the picks inside a call read of the whole vocabulary is read as the server starts (0.24 s for Qwen4's and 0.23 s
  for V4.1's, on an Apple M4 Pro), so the first call waits for none of it.
- **The same tools again.** The server keeps the programs of the tools it was sent last, up to 64 MiB of them, and a
  request under `"auto"` whose `tools` are the same JSON, its keys in the same order, takes its program from there. Tools
  whose text is past what one program may hold (16 MiB) are refused a program before any of it is tokenised.
- **What a watched call may write.** The call's arguments, and every object inside them, follow these rules:
  - The properties come in any order, each at most once. The object closes only when every `required` one is written.
  - A property the schema does not name may be written too, as JSON Schema reads it. Where `additionalProperties` is
    absent or `true` it has any name and any value; where it is a schema, the value is of that schema, and in a markup
    that writes a string raw its text is read as a named property's is (`5` is the string `5` where the schema admits
    a string); where it is `false`, no other property is written. Its name is never one the schema names or one the object already has. A tool
    that wants its own names only says `"additionalProperties": false`.
  - The model may write a name in any tokens, ones that cut a character among them, and in JSON with any escapes
    (`"li\u006dit"` is the property `limit`). A name the schema has is always that property and takes its value: one
    whose schema has no `type` (`anyOf`, `enum`, `$ref`) is read by that schema too, not by `additionalProperties`.
  - A model that begins a name the object already has can only make it a longer one, which the schema does not name.
    Where the schema takes no other names, the model picks again among the ones left.
  - JSON takes the whitespace the model writes, up to 242 characters in one place. An integer may be `5`, `5.0` or `1e3`.
- **What a watched call is widened to.** What the server cannot hold is let through, and the tool checks it:
  - A keyword that only narrows a value is not enforced (`pattern`, `format`, `minimum`, `minLength`, `minItems` and
    the like). The type still is.
  - `oneOf` is read as `anyOf`, and a list of types as one of them.
  - An array without `items` holds any JSON values. An object without `properties` is any JSON object.
  - A node with no better reading is any JSON value: `allOf`, `not` or `if` with no `type`, a `$ref` that leads back to
    itself, an `enum` that holds an array or an object, or no `type` at all. Where the format writes text as it is, a
    parameter that may be a string is any text.
  - An object of more than 1,533 properties is any JSON object. Tools that hold more than 32,768 schemas together, once
    their `$ref`s are written out, are held to the first ones; the schemas after them are any value.
  - Tools too large for one program are held to their names and the markup. Their arguments are any JSON object, or any
    value of each argument's type where the markup writes the arguments apart.
  - A tool listed twice, or one whose name the markup cannot hold, leaves the request's calls to the model. So does a
    parameter whose name is empty or holds `<`, `>`, `"` or a control character, where the format writes each argument
    between tags. A format that writes the arguments as JSON holds such a call.

  Each such request prints one stderr line that names the first tool and path and the reason: `request <id> <route>: its
  tool calls are held to a wider schema than its tools', first at tools[0].Shell.parameters.properties.command: …`. The
  answer has no field for it. A forced call and a JSON `response_format` are never widened: they refuse such a schema by
  name.
- **What a watched call cannot write.** A few values a schema admits are left out, because the format's own reader does
  not read them. A value of no declared shape may stop at 64 levels of arrays and objects, and sooner where the schema's
  own around it bring the call near the 127 the reader takes. Text between a format's tags
  cannot hold the tag that ends it. The name of a parameter between tags is at least one character and cannot hold what
  ends it (a `<`, or a `"` where it is quoted).
- **A reply that ends in its thinking.** A forced call whose model ends its sequence inside the think span is an error
  by name (the generation ended inside the think span, before the forced tool call). Under `"auto"` it is not: the model
  may answer without a call, so the reply is an HTTP 200 with `finish_reason` `"stop"`, reasoning and no content and no call. The server
  states that fact beside the answer, in the `timings` block (llama-server's, with this server's additions) of a
  non-streamed reply and of a stream's final chunk (on `/v1/chat/completions`, and on a `/v1/responses` stream's final event;
  `/v1/messages` and a non-streamed `/v1/responses` reply have no `timings` block, so they carry the stderr line below only; a raw
  `/completion` carries the keys only where its generation reads a think split): `"think_open": true` and `"think_chars"`, the characters of reasoning
  the span held (the ids generated are `predicted_n`); neither key is there on any other reply. It is read where the
  model ends its sequence, from the same think split the reply's `reasoning_content` comes from, so it holds for every
  request whose reply the server splits that way, a watched call or one left to the model (a tool listed twice)
  alike, and on a template whose prompt opens the span as on one that leaves it to the model. Muse Spark's and Inkling 2's
  replies, whose reasoning is not a think span, carry neither key. Each such request also prints one stderr line after
  its finish line, `request <id> <route>: slot <n>: the sequence ended inside the think span, after <g> generated ids,
  <c> characters of reasoning: no answer and no tool call (finish_reason stop, timings think_open)`. A client that treats a
  reply with no content and no call as a failure reads `think_open` to tell this case from a model that answered with
  nothing.

**Reasoning fields.**

- **`reasoning_budget`** (on `/v1/chat/completions` and `/completion`): llama-server's think span budget in generated
  ids, `0` closing it at once, `-1` or absent unrestricted, ignored when the template already closed the span. A
  Qwen3-Coder `<tool_call>` ends the span too. A finite budget beside a forced `tool_choice` is a 400. Muse Spark's and
  Muse Glimmer's reasoning is a message to `self`: a budget above 0 caps the one that opens the reply, whose end
  (`<|eom|>`) the server writes when the budget is spent. The model then writes the next message itself, to the user, to a
  tool or to `self` again, and a later message to `self` is not capped. On Muse Glimmer 1.5
  (`NVFP4`, 0.4.19, greedy, budgets of 16, 64 and 256) the model went on to an answer or a tool call in all 10 requests
  whose reasoning was cut, but a small budget can cost the answer: one of three questions came out wrong at 16 and 64 and right at 256.
  Muse Spark is not measured. `0` is a 400 there, since the template has no prompt for no thinking (`reasoning_effort: "low"` is its least).
  Inkling 2's thinking is a block, not a `<think>` span: there `0` is the request for no thinking (below), `-1` or absent
  leaves the model unrestricted, and any other budget is a 400 naming the field. A budget no tracker can spend is refused,
  never accepted and ignored. A request with tools on Inkling 2 can therefore only ask thinking off, never cap it:
  `enable_thinking: false`, `reasoning_effort: "none"` and `reasoning_budget: 0` each ask for the template's effort-0
  prompt (the model may still think before it calls), and another budget is the same 400.
- **`reasoning_loop`** (on every generating route): `true` ends a generation whose open think span (Muse Spark's opening
  message to `self`) repeats a cycle of up to 1,024 ids over at least 256 ids and one whole cycle. It ends with the
  reasoning so far and `finish_reason` `reasoning_loop` (`stop_reason` on `/v1/messages`, `stop_type` on `/completion`;
  on `/v1/responses` `status` `incomplete`). Absent, `null` or `false` turns it off; another type is a 400.
- **`reasoning_effort`** takes OpenAI's words (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`) and `max` (V4.1's
  maximum-effort header), on `/v1/chat/completions`, `/apply-template` and the Responses API's `reasoning.effort`;
  another word is a 400. A template that refuses `max`, `medium` or `minimal` gets its nearest word, and one line at start
  says so: `xhigh` (else `high`) for `max`, `high` (else `low`) for `medium`, `low` for `minimal`. On Qwen4, whose words are
  `xhigh`, `high`, `low` and `off`, `medium` is `high`, its default. `"none"` turns thinking off before the template, as
  llama-server does: the template reads `enable_thinking: false`, and the whole output lands in `content`. A template with no thinking switch but an effort
  header (GLM-5.3's) gets `reasoning_effort: "low"` instead, and one line at start says so; one that refuses a word it
  does not know and takes its own word for no thinking (Hy4-flash's `no_think`) gets that word, which a request may
  also name itself, and one line at start says so. On those two templates `chat_template_kwargs.enable_thinking: false`
  is the same request as `"none"`, and a request whose `enable_thinking` and `reasoning_effort` ask for opposite
  thinking (`false` with an effort other than `none` or the template's own word, `true` with one) is a 400 naming
  both. Every other word asks for
  reasoning: a template whose thinking is off until `enable_thinking` is set (V4.1's) gets `enable_thinking: true`, and
  `max` also adds its maximum-effort header. A `chat_template_kwargs` `enable_thinking` in the same request wins.
  A top-level `enable_thinking` (a boolean, as Qwen's clients send it) is the same request as the one in
  `chat_template_kwargs`, and two that disagree are a 400. A template that has no switch, no effort knob and a
  generation prompt that leaves a think span open (the model always thinks) refuses `"none"` and
  `enable_thinking: false` with a 400 naming the field, and one line at start says so; a template whose generation
  prompt opens no span has nothing to turn off and renders as it does, whether it never names the tags (Qwen3-Coder's)
  or names them only to strip a history turn's reasoning (a Qwen3-2507 GGUF's).
  Inkling 2's template writes no generation prompt (the model opens its own block, thinking among them) and its effort
  `none` is level 0, which does not stop the reasoning. There `"none"`, `enable_thinking: false` (top level or in the
  kwargs), a kwargs `reasoning_effort` of `"none"` and `reasoning_budget: 0` each render the effort-0 prompt and end
  it with `<|message_model|><|content_text|>`, the template's own start of an assistant turn that is only text, so the
  model begins inside its answer block; the reply is `content` from its first byte. That block is the whole answer: a
  thinking block or another text block the model opens after it ends the generation (`finish_reason` `stop`, and
  `end_turn` with no `stop_sequence` on `/v1/messages`), so neither reaches `reasoning_content` nor joins `content`,
  while such a request reads no call, so a block of another kind the model opens after it (a call block under
  `tool_choice: "none"`) stays in `content` as the model wrote it. A forced `tool_choice` writes its own header and
  keeps the effort-0 prompt alone, and `add_generation_prompt: false` keeps the template's render. So does a request
  the server scans for tool calls (non-empty `tools` and a `tool_choice` other than `"none"`) whose reply is free
  text: the answer block is a text block and takes the slot where the model opens its call, so a model that starts
  inside it answers in a sentence and ends without calling. That request's prompt is the template's own effort-0
  render, the model may think before it calls, and the thinking comes back as `reasoning_content` (a `thinking` block
  on `/v1/messages`) although thinking was asked off; `reasoning_budget: 0` is the same switch there and any other
  budget is still a 400. One line at start says so. A request with `tool_choice: "none"` or no tools keeps the answer
  block, and so does a JSON `response_format` whatever the effort and the tools beside it (section 11.4), since its
  program is the whole reply and no call opens in the block. A template whose assistant turn is not that block
  refuses the request by name, a JSON `response_format` too (a 400 whose `param` is `response_format`).
  `/props`' `thinking_off` names the template's case: `"switch"`, `"low_effort"`, `"off_word"`, `"neither"` or
  `"fixed"`, and `thinking_off_with_tools` what a request whose output is scanned for tool calls gets: `"same"`, or
  `"may_think"` on Inkling 2, where the model opens a thinking block at effort 0 whatever the prompt. `/props` also says
  whether a request may cap the thinking: `"reasoning_budget": "request"` where `reasoning_budget` (above) caps the think span
  (a template that names the model's think tags, or Muse Spark's message to `self`; one without them has no span for a
  budget to spend, so a budget sent to it is accepted and spends nothing, and `/props` does not declare it), and no such
  key on Inkling 2, whose reasoning no budget closes and which refuses the field. No prompt turns Inkling 2's thinking
  off for a request that can call. On 8 prompts that need a web tool and 3 that do not (Inkling 2 Mini MLX
  4-bit, one run each): the effort-0 prompt called on 8 of 8 and thought on 11 of 11; a prompt that ends in the
  answer block called on 4 of 8; a banned thinking opener wrote broken blocks and called on 2 of 8; a prompt with a
  closed empty thinking block was followed by a thinking block the model opened itself on 11 of 11. Unlike
  llama-server, a request that names neither field keeps the template's own default (thinking is off
  for V4.1).
- **`developer` messages** reach the template as `system`, as llama-server maps them, except on GPT-OSS's template.

### 11.4 Structured output

Structured output is served for `response_format` of type `json_schema` or `json_object` and for `tool_choice`
`"required"` or a named function (Anthropic `any` and `tool`, Responses `text.format`), on every generative seat.

- **The schema subset.** An object (its `required` properties in order, then each optional one in order, each of which
  may be left out), an array of `items`, `anyOf`, a `$ref` into the schema itself (`#/$defs/...`), string, integer and
  boolean enums, `const`, booleans, `null`, integers, numbers and free strings with an optional `maxLength`.
  `json_object` is any JSON object with at least one member. The JSON is compact with one space after `:` and `,`, and
  a free string takes no escape.
- **Sampling.** `temperature` defaults to 0, so the request decodes greedily over the ids the schema allows. A positive
  `temperature` or a penalty draws with the request's sampler from the masked row, so `top_k`, `top_p`, `min_p` and
  `seed` apply. Arrays, numbers and `json_object` have no length bound, so the token or context limit can leave
  incomplete JSON with a `length` finish.
- **Drafts.** A forced `tool_choice` is a program the server reads a row at a time, so a draft that does not take such
  requests (Inkling 2's recall draft) is off for it: the request runs plain steps, its `timings` carry no draft counts,
  and `draft_off` is `"constraint"` unless `ignore_eos`, `logit_bias`, `output_lang`, sampling or `logprobs` holds first.
- **Thinking.** A JSON `response_format` is written where a no-thinking answer is written, whatever the request says
  about thinking: a request that asks for thinking with a JSON reply still does not think. The conversation's own
  render stays the request's (a system line that names the effort stays, so a prefix the request shares with an
  earlier one is still reused, `cache_n` as before); what the server sets is how the prompt ends. On a template whose
  model opens its own block (Inkling 2) the prompt ends in the answer block, `<|message_model|><|content_text|>`,
  appended after the template's own render; it does so beside `tools` too, since the document is the whole reply, and a
  template that writes no such block there is a 400. That reply is read as the document, every byte: a string of it
  that spells a block's end or the start of a thinking, text or call block stays in the value, and the stops a request
  for no thinking sets around its answer block are not set for it. On a template with a think span that can be asked for no thinking
  (`/props`' `thinking_off` `"switch"`, `"low_effort"` or `"off_word"`) the prompt ends with the tail the template
  writes for a request for no thinking, past the render with no generation prompt: its own spelling of the empty span
  (Qwen3 `<think>\n\n</think>\n\n`, MiMo `<think></think>`, Qwen3.8 and V4.1 their own), so a Qwen3 or MiMo
  template, which writes no span at its default choice, gets one, and a Qwen3.6 or Hy4 one is not closed a second time
  by the program with a newline more or less. A template whose no-thinking render does not continue its render with no
  generation prompt is a 500 naming it. On a template whose request for no thinking still leaves the span open (the
  `"low_effort"` switch of GLM's) the prompt ends with what that request renders, and on a template with no way to
  ask for no thinking it ends with the template's own generation prompt; in both the program closes the open span at
  once (its `</think>` and two newlines) and writes the document after it, and closes none the prompt closed. A forced
  call lets the model reason freely until it generates the span's close itself, and the call starts after that; a model
  that ends before closing the span is a 500 naming the missing call.
  Size, measured with `tools/ref/schema-accuracy` (200 documents of a 10-class set, one taught context, temperature 0,
  one request an item): on Inkling 2 Mini `UD-Q4_K_XL` (RTX 5090, the context is 8,140 tokens in its tokenizer) a
  document started with no block open was answered 77.0 % right with no thinking and 64.0 % at the template's default
  against 82.0 % for the free answer, and 82.5 % each with the block open. On Qwen4-35B-A3B `UD-Q4_K_XL` (RTX 5090,
  `bloomery-serve-qwen38`, default serving, one slot; its tokenizer shares 7,852 tokens of the context between the
  items' prompts, `cache_n`) the template's newline difference moved nothing measurable: free answer, no thinking
  82.5 %; schema, no thinking 86.0 %; schema, template default with the program's own close 84.5 % (4 of 200 answers
  differ from the no-thinking schema arm, 3 of them from right to wrong and none the other way, exact McNemar p
  0.25). With the prompt ending the template's no-thinking way the same two arms read 86.0 % and 84.5 % again (the
  default arm's answers equal the no-thinking arm's on 196 of 200, as before; 198 of 200 equal the arm before the
  change), and the default arm's gap to the free no-thinking answer is +2.0 points (p 0.125): the effort line this
  template writes at its default stays in the render, so the default arm is not the no-thinking arm byte for byte.
- **The jump arm.** By default each run of ids the schema fixes is fed as one call instead of one step each, so a fixed
  run costs one engine call. A watched call takes the step arm whatever the setting: its runs are a few ids each, and
  feeding one costs more than the steps or passes that write it (section 11.3, "What a watch costs"). Its `arm` is `step`
  and its `spans` 0.
  `BLOOMERY_SCHEMAJUMP=off` returns to stepping every id. The two arms give the same text and finish reason; their token
  lists can differ in the last id, and a decision inside a rounding tie can differ. A request that asks for `logprobs`
  or sets a penalty takes the step arm. `bloomery-serve-metal` reads no `BLOOMERY_SCHEMAJUMP`: a set one is refused at
  start (exit 78, `lever`), so the jump arm is its default and a request reaches the step arm there by asking for
  `logprobs`. `timings.constrained` counts the arm's work (`spans`, `span_ids`, `decisions`, `free_steps`, `next_calls`,
  `prefill_calls`, `next_after_calls`, `lead`, `tail`). A watched call's has `overruled` too: at how many of the picks
  that are not inside a string or a number the model's likeliest id was one the schema does not allow. An id where the
  schema fixes the text is not counted.
- **Refused by name**: any other schema keyword (`oneOf`, `allOf`, `pattern`, `minLength`, `minItems`, `minimum`,
  `minProperties`, a list of types, ...), a `$ref` outside the schema or a recursive one, a schema that writes out to
  more than 4,096 schemas or past 128 nested levels, a schema or tools that write out past 64 MiB, a program of more than
  16 MiB of fixed text, a forced tool's `parameters` with a root `anyOf` or `$ref`, an `anyOf` with a text option in a
  tool argument written raw, a top-level `json_schema`, `grammar`, a JSON `response_format` beside a forced call, a
  JSON `response_format` on a template whose model opens its own block when that template's assistant turn is not
  the answer block `<|message_model|><|content_text|>` (a 400 whose `param` is `response_format`), `ignore_eos`,
  `reasoning_budget`, an enum whose options tokenize so that one is a prefix of another, and a constant, option or
  property name whose text tokenizes to a stop id.
- **`<` in tool calls.** A free JSON string inside a tool call takes no token with a `<`, and neither does one in a
  `response_format` reply that comes with tools, since the reply is scanned for a call. A `<` in a constant, option or
  property name is written as `\u003c`. A raw string in a tool call's XML markup is one line (Qwen) or holds no `<`
  (GLM, DSML); a raw constant or option with a `<` is a 400.

### 11.5 Choice scores

`"scores": true` on `POST /v1/chat/completions` and `POST /v1/messages` returns what the model's row said at each enum
decision of a structured reply (section 11.4): a `response_format` of type `json_schema`, or a `tool_choice` that forces
a call. `false` or `null` asks for nothing, a value that is not a boolean is a 400, and a request without the field is
answered as before and pays nothing. A request with scores keeps the schema jump: the row is the one the jump arm
already reads, so the engine makes the calls the same request without `scores` makes. A request that also asks for
`logprobs` or sets a penalty takes the step arm, and its scores are the same numbers. On a template whose model opens
its own block (Inkling 2) a JSON reply's scores are read from the row after the answer block's opener, where the
document starts (section 11.4), not from the row at the template's own generation prompt, so `p` and `mass` of such a
request differ from the numbers earlier builds gave for the same question, and a threshold chosen on those is chosen
again. The same holds on a template with a think span that can be asked for no thinking: its document starts after that
template's no-thinking tail now, where earlier builds had the program close the span first.

- **Where it is.** Chat: `choices[i].scores`, and on a stream the chunk of that choice that carries `finish_reason`
  (`n` above 1 scores each choice by its own decisions). Messages: the message's own top-level `scores`, and on a stream
  the `message_delta` event. One entry per enum decision, in the reply's order. A boolean and an integer enum count; a
  forced call of several tools starts with the entry of the tool choice.
- **An entry.** `field` is the JSON pointer (RFC 6901) of the property the options are the value of, inside the reply's
  JSON or the forced tool's arguments (`/label`, `/ticket/kind`; `~` and `/` in a name are `~0` and `~1`), and `null`
  for the choice of a tool. `kind` is `enum` or `tool`. `basis` is `engine_row`: the numbers are the engine's row at the
  decision, read before `logit_bias`, the output-language filter and the penalties changed the copy the pick is drawn
  from, and before the temperature scaled it, so they are the same at any `temperature`, `seed` or `top_p`. `picked` is
  the option the reply took; it follows the request's sampler, so it need not be the option with the largest `p`.
  `options` lists each option in the schema's order with its `label`, its `logit` and its `p`. `exact` and `mass` are
  explained next.
- **What `p` and `mass` are.** They are quantities of one token: the first token of each option, after the run of
  tokens every option begins with (the reply forces that run, and the row is the one after it). `logit` is the engine's
  value for that token, `p` is the softmax of those logits over the options alone, and `mass` is the share of the
  softmax over the whole vocabulary that those tokens hold, so it says how much of the model's weight lay on the options
  and how much on anything else. `exact` is `true` when, after the shared run, every option is one token. Then `p` is
  the probability of the label and `mass` the share of the whole row the labels hold. It is `false` when any option has
  later tokens. Then `p` ranks first tokens: a different word that starts with the same token counts toward an option
  (a model that wants `technology` puts its weight on the `tech` that starts `technical`), and `mass` over-states what
  the labels hold. The later tokens of a label are forced and are not scored.
- **Calibrated abstain.** Use single-token labels, letters or digits, and map them to names in the client: `A` for
  billing, `B` for technical, `X` for none of these. Then `p` of `X` is the model's own abstain probability among the
  options, and a low `mass` says the model wanted a token outside all of them. Read the thresholds off your own labelled
  data. A bulk client sends one request a row, the same way, and reads `scores[0]` of each.
- **Refused before the engine runs** (400, `param: "scores"`, each by its `type`):
  - `scores_need_schema`: no JSON schema or forced call, `json_object`, a `tool_choice` that waits for the model's call
    (`auto`), or a schema with no enum of two options or more (a boolean counts as two).
  - `scores_not_one_pick`: two options that begin with the same token and part after it, which the message names (use
    short distinct labels); or a schema with an array, an `anyOf`, a nullable value or an optional property, which the
    reply decides among branches or item by item. The message names the construct found. Keep the enums in required
    properties of plain objects. A reason, a label and a confidence in required properties is one entry.
  - `scores_unsupported_route`: the field sent to `POST /completion`, `/v1/completions` or `/v1/responses`, which return
    no scores. A route that only counts or tokenizes is not refused for it.
- **Where the entries stop.** A reply that ends before it makes a decision (`max_tokens` spent in the text that comes
  first, `finish_reason` `length`) carries `scores: []`: nothing was decided. A decision made and the reply cut after it
  keeps its entry. A row the model could not evaluate (a NaN or an infinity at the options or in the row) is a 500
  that names the decision; no entry carries a `null`.

An example, with single-letter labels and scripted rows of the server's test engine (not a model's numbers), the request
`{"messages": [...], "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema":
{"type": "object", "properties": {"label": {"type": "string", "enum": ["A", "B", "C"]}}, "required": ["label"]}}},
"scores": true}` and the choice it answers with:

```json
{"finish_reason": "stop", "index": 0,
 "message": {"role": "assistant", "content": "{\"label\": \"A\"}"},
 "scores": [{"field": "/label", "kind": "enum", "basis": "engine_row", "exact": true,
             "options": [{"label": "A", "logit": 3.0, "p": 0.8437947},
                         {"label": "B", "logit": 1.0, "p": 0.1141952},
                         {"label": "C", "logit": 0.0, "p": 0.042010065}],
             "picked": "A", "mass": 0.76100564}]}
```

## 12. Limits

- **Hardware.** sm_86 or newer NVIDIA GPUs and driver R580 or newer (CUDA 13). The x86-64 archive carries sm_86 PTX,
  compiled for the card at the first start; its sm_120a twin is the installer's pick where every GPU is compute
  capability 12.0 (the RTX 50 series). The GB10 archive (Linux aarch64) carries sm_121a code compiled for a DGX Spark.
  Another aarch64 machine builds from source with `BLOOMERY_ARCH` setting the CUDA arch. The AVX2 kernels are x86-64
  only; a quant type without an aarch64 kernel runs through a scalar mirror there.
- **One model a server**, and one expert tier card at most (`--place bp`).
- **GLM-5.3** holds at most 262,144 positions a slot: a `--ctx-size` whose slot share passes it is refused at start,
  and a longer prompt answers `exceed_context_size_error`.
- **Kimi K3.1 Pro** loads at `--place bp` only, one slot. Past the lightning indexer's top-k (2,048 positions) the latent
  layers attend the rows the indexer picks, so `--ctx-size` is not held to the top-k. The seat runs a
  prompt as placed passes (`--prefill steps` steps it: a faster decode, a slower prompt; README's known limits give the
  numbers) and serves the model's think span as plain text (no `reasoning_content`). Kimi K3's
  `UD-IQ1_S` file does not load: its dense trunk is past one 48 GB card.
- **Small cards.** On a 12 to 16 GB card the split Qwen3 load's default context fits to the largest the plan holds.
  Agent clients with long system prompts want the whole context for one request there (`--parallel 1`).
- **Repeatable tokens.** With adaptive residency on, a request's tokens follow the placement its passes ran on, and
  that placement follows the history of passes. The same history gives the same tokens bit for bit; another history
  can reword an answer at a near tie, since an expert on the card and on the host round their activations differently.
  Repeating a request on a running server is another history (the placement has moved since). A load whose plan holds
  every routed expert on the card runs no residency when the lever is unset, on every family, so there a repeated
  greedy request repeats bit for bit.
  A placed load's slot count changes how many experts sit on the card: Qwen3.8-Flash-Next `UD-Q4_K_XL` on one RTX 5090
  at a slot context of 4,096 with residency on plans 6,131 experts on the card at `--parallel 1` and 5,867 at
  `--parallel 2` (the plan line). So on a placed load a `--parallel 2` server and a `--parallel 1` server can answer one
  request with different tokens at a near tie, with residency on or off, because their plans differ. On a load that
  holds the whole model on the card the plan does not change with the slot count, and the tokens are equal: two greedy
  requests of 64 tokens gave the same ids at `--parallel 2` and `--parallel 1` on Qwen4-35B-A3B and on Qwen3.8-27B.
- **Clef** reads text states and, with an encoder, images, from backbone weights of Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 and F32
  (not the IQ types, Q2_K, Q4_0 or Q4_1). A head inside a `clef` file is read as stored (bartowski's: Q8_0 matrices,
  which move a probability by under 3e-4 against the release's bf16 head on the eight reference requests).
- **V4.1** decode is bound by host memory bandwidth in each step's expert part and by the card's serial work before it;
  a long V4.1 prompt is bound by the card.
- **Toolchain.** A source build needs the pinned toolchain and cuda-oxide revision ([`BUILD.md`](BUILD.md)).

In progress: serving on N cards for every model; Clef from the IQ and Q2_K files; DeepSeek-V4-Flash-0731.
