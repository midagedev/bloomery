//! `bloomery-serve-qwen38` — the llama-server-compatible HTTP API on the
//! Qwen3.8-Flash-Next (qwen4exp) engine, for a client to attach to.
//!
//! This module is the seat: `bloomery-serve-qwen38` and `bloomery-serve --model
//! qwen38` are each one call of [`run`], which takes the process's arguments
//! (`--model` already taken out by the one-binary server).
//!
//!     bloomery-serve-qwen38 [--host 127.0.0.1] [--port 8080]
//!                           [--place a|gate|bp|<stage>[+<tier>…]] [--ctx-size C]
//!                           [--alias NAME] [--cache-ram MIB]
//!                           [--chat-template-file PATH] [--parallel N|auto]
//!                           [--slot-ctx S] [--queue-depth Q] [--park-ram MIB] [--slot-save-path DIR] [--no-keep-cache]
//!                           [--mmproj FILE | --no-mmproj] [--image-min-tokens N]
//!                           [--image-max-tokens N] [-ub N | --ubatch-size N]
//!                           [--cache-type-k f16|q8_0] [--autotune on|off]
//!
//! `--autotune` makes the load's kernel picks (`bloomery_gpu::autotune`) after the load and
//! before the first capture: a set word wins, then the `BLOOMERY_AUTOTUNE` lever's; unset, `on`.
//! `on` prints an `autotune pick` line a kernel signature (the way it runs, `measured` now or
//! `stored` by an earlier load, the rule's and the way's median per launch) and an `autotune`
//! line with the wall, and `/props`' `engine.autotune` lists the same; `off` runs today's rule
//! with no timing and no store read or write.
//!
//! `--cache-type-k` is the KV cache's format, llama-server's flag and words: a set word wins, then
//! the `BLOOMERY_QWEN3_KV` lever's; unset, f16, whatever the file's container
//! ([`KvChoice::choose_pair`]). `--cache-type-v` gives the values a format of their own; without it
//! they take the keys'.
//!
//! `-ub N` (`--ubatch-size`, llama-server's spelling and its `LLAMA_ARG_UBATCH`) is the most
//! prompt positions one ubatch walk runs, over `BLOOMERY_QWEN3_UBATCH`, else 4096; a size outside
//! `1..=4096` is refused by name before the model opens. The one size the seat reads plans every
//! context it asks and sizes the load's ubatch arena, each at most the slot's context.
//!
//! `--slot-save-path` names the directory the slot actions answer from, as
//! llama-server's; without it every slot action is refused. A saved slot is
//! the snapshot the prompt cache takes, in its byte form, and a restore puts
//! it back as the cache does, the draft rejoining where it left; a slot that
//! holds an image carries its images (format 2 of the byte form). `--ctx` is `--ctx-size` under its family's other spelling. The model is
//! `$BLOOMERY_REF_MODEL` (a `--model` flag is not taken: the family's
//! binaries read the one the profile pins); its first shard gives the
//! vocabulary, `tokenizer.chat_template` the chat template
//! (`--chat-template-file` replaces it) and `general.name` the default alias.
//! A model path that is a directory is a Qwen3.8 checkpoint folder, served as
//! stored (`qwen38_folder::open`): its header (`gguf::Split::located`)
//! takes the first shard's place in every rule and plan, its tokenizer is the
//! vocabulary, and the engine loads every card tensor from the folder's parts
//! ([`Folder38`]) and reads its PLE rows where the folder stores them. The
//! host and the residency machine read an NVFP4 folder's routed experts where
//! the folder stores them, so its plan splits them as a GGUF's; an FP4-Local
//! folder's compressed block scales are read back once into the scale store
//! (`BLOOMERY_SCALES`), and its experts split the same way.
//! Unless `BLOOMERY_MTP_DRAFT` names a file, its MTP draft is the folder's own
//! MTP layer, under the draft rule below; a folder without the layer turns the
//! unset draft off naming the folder and refuses `BLOOMERY_DRAFT=mtp` by name
//! ([`folder_draft_for`]).
//! The `plan` record, then the `load` and `capture` lines of the qwen4exp
//! open, go to stderr as `generate_qwen3moe` prints them, then `listening on
//! http://<addr>` once the model is loaded and the port is bound (`--port 0`
//! binds a free one). Sampling is the sampler crate's chain with no
//! repetition penalty; `temperature <= 0` is the engine's argmax, the ids
//! `generate_qwen3moe --tokens <the prompt's ids>` prints for a prompt of at
//! most eight ids (passes, bit for bit the server's prompt call less its last
//! id and that id's step). Past that the server's last call runs its last id
//! as the ubatch walk's last row, as the CLI's one call does
//! (`Q38::prefill_next`), a delta chunk that id completes kept out of the
//! state for the next step to fold, where the CLI's walk folds it; the walk
//! leaves a position's bits a function of its own inputs wherever the server
//! cuts the prompt.
//!
//! The MTP draft's own K/V store grows page by page with a sequence. A growth the card has no
//! memory for makes that slot's draft skip for the sequence, where it once ended the server: the
//! `mtp prompt` record carries the slot, `skipped=` its reason and `cause=` what the card answered,
//! the request runs on plain steps and no other slot is touched; a refused growth gives back the
//! pages it took, so the target's own growth keeps its memory. Only memory running out is that
//! answer: any other failure of a page ends the server by name. A state operation that needs
//! draft pages the card cannot give is the request's refusal, not the engine's.
//! `BLOOMERY_DRAFT_STORE_CAP` forces the condition at a position count, and a `setup warning`
//! line says when the draft stores of all the slots, grown to the slot's context, ask for more
//! than the card has free after the load.
//!
//! The target's own stores are backed ahead of every step, pass and prompt call of a slot
//! (`Q38::grow`), so a slot the card has no page for ran nothing of the call. The server then
//! has the slots no request runs on give their pages back (`Q38::yield_room`), and a pass whose
//! window has no room goes on one row at a time (`Q38::plain_passes`; not under the block draft);
//! with neither the request ends alone and the other slots go on
//! (`serve::Engine::refused_growth`).
//! A prompt whose planes would lie on the host is refused nothing: ahead of it the server asks what
//! it reads there, beside every slot and with idle ones reset (`Q38::host_reads`), and resets the
//! idle ones that save it more than their conversations cost to move.
//!
//! `--place` is `a`, `gate`, `bp` or a card list `<stage>[+<tier>…]`
//! (`generate::Place`, read by `bind::place_word` as every seat reads it); a
//! list of more tier cards than the Qwen3.8 body serves (`q38place::Q38_RULE`)
//! and `tp` are refused by name before any plan. The word runs as given (a
//! single named card plans on its own bytes); unset, the common rule every
//! serving seat takes decides (`generate::Place::choose`, by this family's
//! `q38place::Q38_RULE`: two cards keep the offer `bp` while its plan holds the
//! rule's break-even experts on the tier card or more and more than none —
//! else `a`; one card `a` on the one card), its `place unset` record among
//! the seat's first records after a set residency lever's.
//!
//! The one expert tier card of `bp` may be a node's: `BLOOMERY_TIER_NODES` names the node's
//! address and the plan takes the tier card from that node's census, so a machine of one card
//! plans the two-machine placement under `--place bp`. The seat holds the stage card and the
//! tier cards of this process before it reads the host's room (`generate::Place::tier_specs_here`);
//! a node's card is its node's to open, and `/props` leaves its placement out by name.
//!
//! The positions a slot serves are the stores the load sized
//! (`--ctx-size` names one request's context: while `--parallel` names no
//! count one slot serves the whole of it, and under `--parallel N` it is
//! the total the N slots split): `/props`' `n_ctx` is a
//! slot's number, a prompt that long is a 400 before it reaches the engine,
//! and generation stops there with `truncated`. The context is the seats'
//! common choice ([`ctx38`], `generate::choose_ctx_of`): it comes first, the
//! experts fill what is left. The limit is the file's `context_length`
//! within `place::KERNEL_POSITIONS` (YaRN scaling past it is not built). Set,
//! a total a slot's share of which passes the limit is refused by name, and
//! one whose N-slot plan the machine cannot hold is refused with the largest
//! share it holds, before the load. Unset, a slot asks the limit and, where
//! that plan is short of the card or of the unified pool the card shares with
//! the host, takes the largest context under it, a multiple of 1024 down to
//! the floor, whose plan holds. Where a residency runs the machine with
//! experts on the card (a set `mid` word, or the lever unset on the stage
//! plan (a) or (b′)) a plan holds only if it also leaves every layer of the
//! card the experts that word runs on ([`default_floor`]), so the context
//! never takes the room the residency needs; where not even the floor of the search leaves them, the
//! context is the plain fit, the unset word resolves `off` (a set word is
//! refused by name), and a
//! `ctx experts-floor=unmet` line says why. The KV floor
//! (`BLOOMERY_KV_FLOOR=<positions>`) moves where the spread runs, not the
//! context: the plan counts its cache at the floor's positions and every
//! other term at the context the choice above made, so the experts the
//! context's KV would have displaced come back until a sequence grows past
//! the floor (the room fit's named refusal then, until the residency
//! machine frees bytes for it); the `plan` line prints `kv_floor=` beside
//! `ctx_max=`. Unset the floor is 8,192 positions (none where the context is
//! no more) and `BLOOMERY_KV_HOST` is `spill`, so the K/V grows past the floor
//! on the host once the card's margin is reached; `BLOOMERY_KV_HOST=experts` has the
//! residency machine's experts make room for it on the card first, which a load that
//! cannot do that refuses; `BLOOMERY_KV_FLOOR=off` and
//! `BLOOMERY_KV_HOST=off` give the plan of the context alone (a device that cannot
//! back a host page takes `off` for an unset `BLOOMERY_KV_HOST`, with a stderr line
//! saying so). Where the backing is `spill` or `experts`, the user set no cache format (no
//! `--cache-type-k`, no `BLOOMERY_QWEN3_KV`) and the f16 cache does not stay on the card for a
//! whole slot, one `kv spill` line at the load names the positions of a slot the card keeps,
//! read from its free bytes with the load's buffers made (and what the experts give, under
//! `experts`), the host bytes at the context and
//! whether `--cache-type-k q8_0` would keep the slot whole ([`kv_spill38`]). An unset MTP draft
//! yields to the
//! context:
//! when the drafted plan fits a context at most half the one the plain plan
//! holds, or holds not even the floor, the draft goes off and a `draft
//! yield` record names both. The
//! prompt cache's budget never lowers the context: the `cache` line names
//! when it holds no session there. The
//! `load` line prints the stores' `ctx` (a slot's rows) with the slot count
//! and each slot's context, the cap as `ctx_max`, `ctx_train` and
//! `verified`, the deepest context the reference sets hold our numbers to
//! ik's at (`refset::arch::qwen4exp::VERIFIED_POSITIONS`, `/props`'
//! `engine.ctx_verified`), which bounds nothing; before its wall it prints
//! `pin_main` and `pinned`, `BLOOMERY_PIN_MAIN`'s ask and whether the engine
//! thread's pin took ([`pin::engine`]). One `ctx` line on stderr
//! names the rule (`set`, `target` or `fitted`, with the target it fitted
//! under and the memory the context one step above was short of), the slot
//! context, the slots, their total and the limit with its source. The
//! `setup` line before the address repeats the slot context and its rule.
//! A slot's stores by position (the selecting layers' K/V planes and keys,
//! the MTP draft's store) keep the slot context's addresses but hold on the
//! card only the pages the rows its sequence reached lie on; a reset gives
//! back those the ended sequence left. After a call that moved them, a
//! `kv room` line names the slot, its positions, the mapped bytes, those of
//! them another slot maps too (a shared prefix, below) and the bytes the plan
//! counts the stores at.
//! `--plan` prints the records the decisions before the load make (the `ctx`
//! line, the `plan` and `residency` records) and exits 0 before the route
//! trace's directory is made or any model is loaded.
//!
//! A request keeps the longest prefix it shares with what the slot holds that
//! the recurrent layers can stand at: every held position, or the nearest
//! checkpoint at or below the shared prefix. A prompt call copies the
//! recurrent stores (each delta layer's committed state lane and conv ring,
//! the PLE ring) and the PLE hash's history to the host at its start when it
//! continues a sequence, every `CHECKPOINT_EVERY` positions inside it and at
//! its end (`Body38::set_checkpoints`; a prompt's last call takes its end
//! mark before its last id, `runtime::prompt::CallEnd::Close`), so a request that resends the
//! conversation with the last turn's reasoning taken out keeps everything up
//! to the last prompt's end. The server cuts a prompt call at the first and
//! the last message start inside it (`<|im_start|>`, when the vocabulary and
//! the chat template have it), where both runs keep at least
//! `Prompt38::GEMM_FROM` ids, so a later session that shares the system
//! prompt keeps it; each run is the ubatch walk, whose bits do not depend on
//! where a call is cut. A start that keeps fewer than [`LEAST_RUN`] ids is
//! not cut at until requests in a row have fed that many again for want of
//! it (`serve::Engine::least_run`): a system prompt of a line or two is fed
//! again in the later session's own call, which costs less than the call the
//! cut adds. While another slot is busy generating, a prompt call
//! of more than `CHECKPOINT_EVERY` ids runs as calls cut at its multiples,
//! one a round between the busy slots' rounds (`Q38::prompt_quantum`; except
//! with `--mmproj`): each cut
//! is one of the call's own inner marks, so the cut prompt leaves the one
//! call's checkpoints and bits. Every prefix a request keeps less of than it
//! shares is a `cache reuse` record with the rule.
//!
//! Under `--parallel N` a request may take its prefix from another slot's
//! sequence on the card when that keeps more than its own slot and every
//! cached state (`GpuModel::seq_share_prefix`): the nearest checkpoint of the
//! other sequence at or below the shared prefix, where under the MTP draft
//! the draft rejoins. The slot's selecting stores, and the draft's store,
//! map the other slot's pages that hold the prefix's whole rows alone and
//! copy the page where it ends; the recurrent stores come from the other
//! slot's point. Neither slot writes a page the two map: a write below the
//! point first gives the pages it reaches memory of their own, and a reset
//! gives the shared pages back. A `cache share` line names the other slot,
//! the prefix kept and the bytes mapped and copied.
//!
//! The prompt cache (llama-server's `--cache-ram`, in MiB; 0 turns it off)
//! holds the slot's sequence state when a request of another session takes
//! the slot: the positional rows (K/V, raw and pooled keys, and under the
//! draft its store's rows) of the held positions, the recurrent stores at
//! the held position and at the last prompt call's end, each with its PLE
//! history, and under the draft the layer's side (`Seq38`): the positions
//! its store holds and the step's and the pass's arena rows with the
//! positions they hold, the draft's waiting rows beside them
//! ([`SlotDrafts::park`]). A returning session's state comes back
//! whole, and its checkpoints are those two points. Its default is the
//! lesser of `bind::CACHE_RAM_CAP` and half of what `MemAvailable` leaves at
//! load past the plan's host need, the residency's churn pool and the
//! checkpoints' host budget, and 0 on a plan the NVMe tier split (the split
//! fills the room) or one too small for a one-position state; a `cache` line
//! on stderr prints it with each term. A state of another model, card,
//! context or store layout (a load with the draft beside one without it) is
//! refused by name; every save,
//! load, eviction and skip prints as a line.
//!
//! `--parallel N` (`-np N`) serves N resident sequences inside the one
//! model (`Session::add_slots` over `Body38`'s [`Slots`]): on a
//! drafted load the server's round of the busy slots' drafted passes runs
//! as one pass of their windows (`app::mtp::pass_slots`, every slot's rows
//! verified together, the round cut into passes at the body's
//! `SlotRows::MAX_ROWS`, a sampling or id-banning request's window among
//! them), and its round of plain steps (of requests that take no pass: one
//! that reads its logits row, a forced id) as one pass of their rows, each row told to its
//! slot's draft as its step alone would be (`rounds::step_rows_drafted`:
//! every slot's waiting draft rows walked in one store walk before the
//! pass), slot 0 among the busy slots or not (a pass that leaves it out
//! leaves its waiting rows where its draft reads them,
//! `Body38::enqueue_slots`). On a load that drafts nothing every request steps, and the
//! round of the busy slots' steps runs as one pass of their rows (`GpuModel::step_slots`,
//! each row bit for bit its step alone). A lookup load runs its rounds as
//! one pass too: every busy slot's lookup window verified together
//! (`rounds::pass_rows_history`, two rows a slot) and its plain rounds as
//! one pass of their rows, each slot's context told of its row
//! (`rounds::step_rows_history`). The
//! sequences are switched by pointer exchange, and one draft is held a
//! resident slot — its host state never moved, its device side parking
//! with the sequence on every switch — so each request's tokens are its
//! solo run's. Under `--place bp` (an expert tier card, beside which the
//! body runs no pass of several slots) every round runs a slot at a time,
//! and the open prints a line that says so. `--parallel 1` is exactly the
//! one-sequence server, its rounds one pass a slot. `--parallel` naming no
//! count, the seat serves one slot beside a set `--ctx-size` (the flag is
//! one request's context, `bind::slots_of`; one line on stderr says so),
//! one under the route trace (below), and its default one over the automatic
//! context. Under more slots than one
//! the context is split
//! as llama-server splits it with
//! `-np N` and no `-kvu`: the total (the `--ctx-size` the flags named, or
//! the automatic choice when unset) is the slots' sum, each slot `total /
//! N` positions rounded
//! down, and the default's fit runs over a slot's context, the plan
//! counting every sequence ([`PlanInputs::plan_with_slots`]). An explicit
//! `--ctx` a slot of whose N-slot plan the machine cannot hold is refused by
//! name before the load, naming the split. `--slot-ctx S` names one request's context
//! apart from the count: beside `--parallel N` it asks a total of `S × N`, alone one slot
//! of `S`, and beside `--ctx-size` it is refused by name (`bind::SlotFlags`).
//! `--parallel auto` counts the slots from the plans ([`auto38`]): the most, up to
//! `ctx_ask::AUTO_MOST`, whose plan holds `--slot-ctx` a slot, or with no `--slot-ctx` the
//! context one slot's default takes when that is the model's limit (a default fitted
//! under it serves one slot); the placement and the draft are chosen at one slot first,
//! and a count one slot of `--slot-ctx` cannot hold is the one-slot ask, refused by name.
//! Auto beside `--ctx-size` is refused by name, and under the route trace it serves one
//! slot. Nothing parks: no slot ever waits for another
//! (a slot's round runs whether the others stream), so `--park-ram` is
//! refused by name — resident slots hold their state on the card, in the
//! plan. A `parallel` line on stderr names the rule (`slots`), the slots,
//! the split they serve, what set the count (`from`: the `--parallel`
//! flag, a set `--ctx-size`, the default, `auto`, or `route-trace`) and the shape of a
//! round of several slots (`pass=one`, or
//! `pass=turns` under `--place bp`, which runs the slots a slot at a time).
//! `--queue-depth Q` bounds the requests that wait for a slot.
//!
//! A plan that pages host experts through the NVMe tier's RAM arena (a room
//! under half the host leg's experts, or `BLOOMERY_NVTIER_BYTES` set:
//! `placement::nvme_arena_of`) serves its slots as one pass over the arena
//! (`bloomery_levers::paged_columns`): the placement's floor counts a column
//! a slot (`ArenaFloor::of`), so the paged experts of every slot's rows are
//! read from the arena, not through the file mapping. The count is served
//! as asked — the default is already one slot, so the rule has no count to
//! reduce — and an unset draft goes off (`load draft=off
//! (unset: the plan pages …)` — also for a draft whose yield to the context,
//! judged on the plan the load abandons, had turned it off;
//! whether a drafted verify pays on a paged plan is the machine's drive, not
//! the rule's, to answer, so a set `BLOOMERY_DRAFT=mtp` runs), one `paged`
//! line on stderr naming the arena and what was asked (`asked_draft` the
//! draft before that yield, `draft` what the plan serves). The rule reads
//! the plan the flags name — a set context's plain plan before any choice,
//! else the plan the default's choice and the draft's yield chose — and the
//! load's own plan is held to it: the engine thread plans from the room the
//! main thread read (`PlanInputs::room`, never a reading of its own), and
//! its plan must have the terms the records and rules read (`PlanKey`: the
//! card's and the tiers' experts, the host's experts, resident bytes and
//! tables, the NVMe tier's bytes and arena) or the load is refused by name.
//! The plan's host reserves every slot's checkpoints (the body's budget at
//! the slot's context, [`reserve_checkpoints`]), so the host need, the
//! split's floor and the arena count them. The
//! residency machine's victim fills read through the NVMe tier's reader
//! while the step's ids stay pinned in the arena, so a `BLOOMERY_RESIDENCY`
//! word set on such a plan is served as given (unset resolves `off`).
//!
//! The MTP draft keeps the same rule past a break-even, and the server cuts
//! its prompt calls at the same message starts (the draft's prompt call joins
//! each run where the one before left it). A state put back whole carries
//! the draft's waiting rows ([`SlotDrafts::park`]) and it drafts on as if no
//! other sequence had run. A cut to a checkpoint, or a state put back as its
//! first positions, rejoins the draft at the point ([`SlotDrafts::rejoin`])
//! where the draft was on and the body kept its side there
//! ([`Body38::draft_rejoins`]: the draft's store holds every position below
//! the point, and the point the target's hidden row before it). Otherwise
//! the draft proposes nothing until a request starts from position 0: the
//! seat turns it off there ([`SlotDrafts::turn_off`]), prints a
//! `bloomery-serve-qwen38: the MTP draft proposes nothing …` line at the
//! cut, and each later prompt call's `mtp prompt` record names why. A
//! request that keeps every held position, or a point the draft rejoins,
//! with the draft on keeps the draft. One whose kept prefix would leave the
//! draft off (a cut to a point the draft cannot rejoin, or a draft already
//! off) keeps it only at or past the
//! break-even (`Q38::draft_keep`): the prefix whose re-prefill costs what the
//! draft saves over the reply — the request's tokens through passes, at most
//! `NOMINAL_REPLY`, that when it bounds nothing — at the placement's prompt
//! rate (<https://github.com/midagedev/rig-log/blob/main/docs/bloomery/plan.md>, Qwen3.8 serve). Below it the server resets, the draft
//! on again, and prefills the whole prompt. A `draft keep` line after the
//! `cache` line prints the break-even, and each such request an `mtp keep`
//! record (`kept` or `reset`, the prefix, the break-even, the reply).
//!
//! `--mmproj FILE` (llama-server's spelling, with `--no-mmproj` and the two token limits:
//! [`vision_seat::Flags`]) gives the file its image input. The encoder file (Qwen3.8's is a
//! `qwen3vl_merger` projector) is held against the text model — its rows' width, the
//! vocabulary's three image ids, the file's IMROPE sections and its PLE image token — and refused
//! by name when they differ ([`vision_seat::open_seat`]), before any plan. Without `--mmproj` the
//! `--hf` repo's projector is the file where the draft rule's first word is off and the prompt is
//! not fed a step an id ([`vision_of`]); it stays only where it costs the plan no expert and no
//! context ([`vision_seat::kept`], which prices the plan without the draft), else a `vision_seat` record says it was dropped, and
//! `--mmproj`'s file is never dropped. The tower sits on the smallest card outside the plan, else
//! as a named reserve of the stage card ([`vision_seat::EncoderSeat`]), which every plan counts
//! and the `vision_seat` record names, printed with the plan (`--plan` too). The placement is the
//! one the same run without images takes: the tower is seated on it ([`reseated`]). The load is
//! a media load (`GpuModel::enable_media`, once after the open): every sequence holds the
//! rotation table an image's positions rewrite, which every plan counts a position as a card
//! reserve ([`vision_seat::TABLES_RESERVE`]). The `vision` record follows the `load` line. The
//! server renders an image part as the model's placeholder and expands it to its grid's span
//! (`serve::media` over [`Seat::media_model`]); a prompt call that holds images encodes each on
//! the tower and feeds the prompt with the rows in place of their positions' embeddings
//! ([`Seat::prefill_media`]: the ubatch walk, eager). An image with no `--mmproj` is the server's
//! own 400.
//!
//! An image load drafts as a text load does, by the same rule: the MTP draft's walks read each
//! sequence's own rotation table, and a prompt call that holds images walks the draft's store
//! over the media call's units, a span's positions reading the span's rows in place of the image
//! token's embedding ([`SlotDrafts::prefill_media`]). `BLOOMERY_PREFILL=steps` (one step an id) and the route trace
//! that needs it are refused by name beside `--mmproj` ([`refuse_media_feed`]). A sequence that
//! holds an image enters the prompt cache as a text sequence does: a saved state carries the
//! sequence's images (`Seq38`'s record its rotation table is rewritten from), a put-back, a slot
//! file and a share of another slot's prefix stand on them, and every point a state or a share is
//! cut to holds whole images (`Seq38::keep_point`, `Slot38::share_point`). The server marks each
//! image's start and end (`serve::genloop`), where the prompt call is cut when both runs keep a
//! ubatch walk ([`prompt_cuts`]): the checkpoint at the start keeps the text before the image for a
//! request that carries another image there, the one at the end keeps the image for a request that
//! shares it, and the prompt's last call is text and closes by the fold, as the call that reuses it
//! does.
//!
//! `BLOOMERY_DRAFT` unset follows the placement as `generate_qwen3moe`'s
//! does (`bloomery_levers::draft38_unset`): under `--place a` or `bp` the MTP draft
//! runs when a regular file is where it would be opened
//! (`BLOOMERY_MTP_DRAFT`, else the shared draft file beside the target); the
//! plain path runs under `--place gate`, with no file there, and with stores
//! too short for one window (a slot's share of `--ctx-size` under 5: the
//! total under 5 a slot), each printed as a `load draft=off (<why>)` record
//! after the `load` line (`no file at <path>[, <path>…]`, every place the pick looked), never a
//! refusal; `BLOOMERY_DRAFT=mtp` set with stores that short is refused by
//! name before the plan. Unset, the draft drafts on any `--parallel`, a
//! round of the busy slots' sampled and greedy requests one pass of their
//! windows. Unset, the draft
//! then yields to the context
//! (`bloomery_gpu_gates::generate::draft_yield`, at [`ctx38`]'s caller): it goes off
//! when the plan with it leaves a slot half the positions of the plan
//! without it or fewer, or holds no context at all, a set `--ctx-size` included (any
//! other refusal of the plan with it stops the load by name), one `draft yield` record naming
//! its card bytes and the positions a slot gets either way, and the plain
//! plan's `ctx` line following; `BLOOMERY_DRAFT=mtp` set never yields. `BLOOMERY_DRAFT=off` is the plain
//! path with the same record; `mtp` drafts wherever the draft loads. The
//! CLI's `--logits` condition has no seat equivalent: a request that reads
//! the logits row reads each kept row of its pass, the target's verified
//! row. The route trace's condition is the seat's
//! own (the paragraph on `BLOOMERY_ROUTE_TRACE` below).
//!
//! Drafting, the seat drives the session through the runtime's speculative
//! loop with the shared window `app::mtp::MtpDraft` (the shared draft file
//! beside the target or `BLOOMERY_MTP_DRAFT`'s, its head
//! `BLOOMERY_MTP_HEAD_ROWS`'s: unset the shipped list on a target of its
//! tokenizer, led by a shorter one until the text leaves it (`mtp38`), `full`
//! the full head) behind the shared width chooser
//! (`BLOOMERY_MTP_WIDTH`, `runtime::width`): windows of at most four rows
//! — `cost`, the default, verifies the width whose measured pass wall pays
//! most and none while no width beats the plain step, `fixed` the draft's
//! three ids whole — the greedy ids the plain server's, `pass_rows` 4;
//! under `cost` a request's `mtp width` record prints at the slot's next
//! prompt call, a slot's last request's at the server's stop. A sampling or id-banning request drafts
//! too, alone in the round or beside other busy slots (its window among the round's one pass,
//! `rounds::pass_rows_one_pass`), each kept id its draw from its verified row
//! (`Seat::pass_sampled`; an id-banning request's draw sets the banned
//! logits to -inf first), the ids its pass alone draws.
//! Each step's row is the target's, read before the step is told to the
//! draft; its ids are the plain server's. A `load draft=mtp` line
//! follows the `load` line, then the `mtp head` record (which head, what
//! picked it and why), and `/props`' `engine.draft` names the draft
//! with its resident bytes as the card's `draft` class. Every other word of
//! the lever is refused by name, and so are `BLOOMERY_MTP_HEAD_ROWS` and
//! `BLOOMERY_MTP_DRAFT` set on a server that drafts nothing, with why.
//!
//! `BLOOMERY_RESIDENCY` set prints as a `residency lever` record first
//! thing. Unset, the Qwen3.8 rule picks the word as in `generate_qwen3moe`
//! (`bloomery_levers::residency38_unset`, `residency38_at_plan`) and a
//! `residency unset` record after the `plan` line prints it with why: under
//! `--place a` or `bp` `eager-p<P>-s1`, or `mid-p<P>-s1` where the plan reads
//! experts from the drive (`residency38_set`), P 0 or the first P whose churn
//! pool the host of the plan the load runs takes (the plain or the MTP plan,
//! at `--ctx-size`); `off`
//! under `--place gate`, when the plan holds no card expert or its fewest
//! leave no room, and when the churn pool does not fit the plan's host
//! headroom or what the host's room leaves past the plan's host need — never
//! a refusal. Running a word other than `off` (plain or drafted, either `--place`),
//! the load runs the common residency machine over the card's routed stacks
//! (`Body38::open_placed_residency`, `open_placed_mtp_residency`): a
//! `residency host` record follows the `plan` line, and each call (a prompt,
//! a step, a pass) prints its boundaries' `residency pass` records after it.
//! A request's reset keeps the residency where use has taken it; `POST
//! /residency/reset` moves it back to its seed on a free slot and prints a
//! `residency reset` record (without the residency, the server's 501). The
//! seat's prompt path is `auto` — passes below nine ids, ubatches from nine
//! on and for a call after the ubatch walk's rows or ending on the inner
//! checkpoint grid (`Body38::resolve_call`), never one step an id — unless `BLOOMERY_PREFILL=steps` feeds one step
//! an id (below), which the machine does not run beside: the unset word
//! resolves `off`, and a set word other than `off` is refused by name before
//! the load, where the body would refuse the first prompt.
//!
//! `BLOOMERY_PREFILL` is `batch` (unset), the `auto` path above, or `steps`,
//! which feeds a prompt call one captured step an id (`Prompt38::Step`; the
//! `load` line prints `prefill=step`) and cuts no prompt call at a message
//! start ([`Seat::splits`]: each cut would be a call of its own). It is
//! refused by name beside the MTP draft, whose prompt call walks the draft
//! over the target's ubatches: `BLOOMERY_DRAFT=off` is the way out.
//!
//! `BLOOMERY_ROUTE_TRACE=<dir>` writes a route trace
//! (`bloomery_gpu::host::route_trace`) of every position the engine runs
//! into `<dir>`, which `main` creates as a new directory before the load: a
//! `call` row for each request's prompt call, the routed ids and slot kinds
//! of every position after it. `tools/ref/route-trace-chat.py` drives the
//! server and seals the set, since a TERM runs no drop. The trace records one
//! sequence's one-row steps under a fixed placement, so it needs
//! `BLOOMERY_PREFILL=steps` and is refused by name beside a set
//! `BLOOMERY_DRAFT`, a `BLOOMERY_RESIDENCY` word other than `off` and a
//! `--parallel` past one; unset, the draft and the residency resolve `off`
//! with their records (`load draft=off`, `residency unset`) and the slots
//! count one (`parallel … from=route-trace`).
//!
//! `BLOOMERY_XSTREAM` resolves by the rule `generate_qwen3moe` runs
//! (`shared/xstream_rule.rs`): set as given; unset `split` under `--place a`
//! with a residency machine (`admit` when the card has no room for the
//! stream's ring), `admit` under `--place bp` with one, `off` everywhere
//! else. The open resolves it last, after the slots and the drafts, and
//! prints its `xstream=` line (the word, then why) after the capture lines.
//!
//! `BLOOMERY_BULK_PROMPT` says whether a long prompt reads whole layers
//! (`Body38::arm_bulk`): every expert the card does not hold crosses a layer
//! ahead of a walk of several ubatches into room the card's own experts lend,
//! and the host sums none. Unset it is on wherever the load can, for a call of
//! the ids the `xstream=` line's `bulk_prompt=` words name (`least=`) and
//! more, in walks as wide as the call's price asks (`BLOOMERY_BULK_WALK` sets
//! the most rows); `BLOOMERY_BULK_ROUTE` is how many rows of one go through the
//! experts at once. Why a long prompt stopped running so is said once (`bulk prompt:`),
//! and each such call prints its `stat bulk` under `BLOOMERY_STEP_STATS`.
//!
//! An engine error ends the process: the request gets a 500, `/health` a 503
//! for a moment, then the crash block (card, position, error) goes to stderr
//! and the exit code is 70.
//!
//! The binary builds under the `deepseek41` feature, whose name is the
//! server surface's scoping (gpu-gates' `bind` and `serve_client`, the
//! `serve` and `sampler` crates), not a model: it runs no V4.1 code.
//!
//! The levers it acts on ([`ACTS_ON`]) are parsed once, at `main`
//! (`bloomery_levers::at_main`), which refuses by name a lever set outside
//! them and a `BLOOMERY_*` name no registry row names; `--levers` prints them
//! with this process's values and exits. The Qwen3.8 levers are
//! `BLOOMERY_QWEN38_EXPERTS` (the plan's expert rule) with
//! `BLOOMERY_CARD_BUDGET` bounding its card plan, the host
//! tier's load settings, `BLOOMERY_PIN_MAIN` with `BLOOMERY_HOST_LANES`,
//! the draft's levers,
//! `BLOOMERY_RESIDENCY`, `BLOOMERY_XSTREAM`, `BLOOMERY_BULK_PROMPT`,
//! `BLOOMERY_BULK_ROUTE`, `BLOOMERY_PREFILL`,
//! `BLOOMERY_ROUTE_TRACE` and `BLOOMERY_STEP_STATS` (the `slots round` record
//! a round of several slots prints, and the `stat round` record a drafted round
//! of one slot prints); the ubatch size
//! (`BLOOMERY_QWEN3_UBATCH`, under `-ub`) is read once, with the flags. The
//! stderr lines named above are records of the kinds
//! `bloomery_gpu_gates::record` declares; `--records-schema` prints those
//! kinds and exits.

use std::cell::RefCell;
use std::io::{Read, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use app::mtp::MtpBody;
use bloomery_gpu::arch::qwen3moe::ubatch::UBATCH;
use bloomery_gpu::arch::qwen3moe::{
    Body38, CHECKPOINT_EVERY, Folder38, KvStage38, Model38, Prompt38, Seq38, TargetRows,
    checkpoint_budget38, checkpoint_price38, point_row_budget38, seq38_bytes,
};
use bloomery_gpu::autotune::{MCOL_KERNEL, Mcol};
use bloomery_gpu::checkpoint::bytes;
use bloomery_gpu::checkpoint::restore::restore_streamed;
use bloomery_gpu::checkpoint::saved::SaveLane;
use bloomery_gpu::host::costs::{Source, Store};
use bloomery_gpu::host::route_trace::RouteTrace;
use bloomery_gpu::host::served::TierBody as _;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::kv_format::{KvChoice, KvFrom, KvQ8};
use bloomery_gpu::model::ChainBody;
use bloomery_gpu::model::StepMode;
use bloomery_gpu::route_dial::RouteDials;
use bloomery_gpu::{ElasticBody, Gpu, GpuError, GpuModel};
use bloomery_gpu_gates::beside::{self, Beside};
use bloomery_gpu_gates::bind::{
    AutoSlots, CacheRam, Cached, ChatSurface, HoldsCache, Landing, Listen, Pass, PutBack, Seat,
    SeatEngine, SlotFlags, SlotPassRow, SlotStep, SlotsFrom, TemplateFile, Upcoming, Vocab,
    arm_screen, begin_with, bind_server, byte_failure, cache_identity, eprint_noted, model_props,
    note_line, parallel_line, place_word, placement_of, prefill_closing, put_back, seat_failure,
    slots_of,
};
use bloomery_gpu_gates::generate::{
    BreakEven, DraftYield, FloorShort, Lane, Place, draft_yield, lane_of,
};
use bloomery_gpu_gates::need;
use bloomery_gpu_gates::nodes::step_census;
use bloomery_gpu_gates::record::{self, Record};
use bloomery_gpu_gates::residency38::{
    CARD38, Lever38, Seqs, check_reserve, checkpoints_reserved, churn_bytes, reserve_checkpoints,
    residency38,
};
use bloomery_gpu_gates::{GateError, gpu_census, ref_model_path, side_seat, vision_seat};
use bloomery_levers::{
    ChurnHosting, Draft38At, Draft38Off, DraftWord, Paged, PassWeights, Residency38At,
    ResidencyPick, ResidencyWhy, draft38_unset, residency_word_least_fewest,
    residency38_least_fewest, residency38_off, residency38_unset,
};
use gguf::Split;
use model::arch::models::headpick::HeadSet;
use model::arch::models::{Mixer, ModelSpec};
use model::arch::qwen35moe::head_list::{HeadPick, head_rows_of};
use model::arch::qwen35moe::place::{
    Experts, MtpInputs, PlaceError, PlanInputs, machine_for_route, prompt_twin_cost, serve_ctx,
    tier_batch, widen_card_route,
};
use model::placement::churn::ChurnPool;
use model::placement::ctx_ask::{DEFAULT_SLOTS, Rule, card_experts_floor};
use model::placement::graphs::CaptureRule;
use model::placement::slots::{KvOnCard, KvSpill, KvSpillTerms};
use model::placement::workstation::{
    self, CardSpec, HostNeed, HostRead, POINT_ROWS_RESERVE, host_available_read,
};
use model::placement::{ArenaFloor, Machine, Plan, PlanLevers};
use refset::arch::qwen4exp::VERIFIED_POSITIONS;
use refset::arch::qwen4exp::mtp::{DraftFrom, draft_file, draft_places};
use runtime::Target as _;
use runtime::prompt::CallEnd;
use runtime::seqstate::pinned;
use runtime::width::{Mode as WidthMode, Rule as WidthRule, Seed as WidthSeed};
#[cfg(feature = "vision")]
use serve::media::{MediaFeed, SharedMediaModel};
use serve::{
    AutotuneProps, CacheNote, DraftProps, Drafted, EngineProps, HostReads, Keeps, Pending,
    PickProps, ResidencyReset, RoomAsk, Saved, ServeError, SharedPrefix, StateBytes, StateError,
};
use tokenizer::Tokenizer;

use super::drafted::{LOOKUP_ROWS, ParkedDraft, SlotDrafts};
use super::served::ServedSpark;

#[path = "../dflash2_open.rs"]
#[allow(
    dead_code,
    reason = "the seat opens and reserves the draft; the host embedding decode is the glimmer gate's"
)]
mod dflash2_open;

#[path = "../qwen38_place.rs"]
mod q38place;
#[path = "../qwen38_captures.rs"]
mod qwen38_captures;
#[path = "../qwen38_levers.rs"]
mod qwen38_levers;
pub(crate) use qwen38_levers::ACTS_ON;
#[path = "../route_trace38.rs"]
mod route_trace38;
use super::xstream_rule::{Stage, plans_ring, xstream_rule};
#[allow(
    clippy::duplicate_mod,
    reason = "three seats of one bin include this file"
)]
#[path = "../ubatch_rule.rs"]
mod ubatch_rule;
use route_trace38::{TraceRun, experts_name};
use ubatch_rule::ubatch_rule;

// The engine thread's pin, the seats' one owner, by path: this seat is also the per-model
// `bloomery-serve-qwen38`'s root module, where `super` is the binary ([`pin::engine`]).
#[path = "pin.rs"]
#[allow(
    clippy::duplicate_mod,
    reason = "each seat that pins includes the seats' one owner by path; the one-binary server holds several"
)]
mod pin;

const USAGE: &str = "usage: bloomery-serve-qwen38 [--host H] [--port P] \
                     [--place a|gate|bp|<stage>[+<tier>…]] [--ctx-size C] [--alias NAME] \
                     [--cache-ram MIB] [--chat-template-file PATH] [--parallel N|auto] \
                     [--slot-ctx S] [--queue-depth Q] [--park-ram MIB] [--slot-save-path DIR] [--no-keep-cache] \
                     [--mmproj FILE | --no-mmproj] [--image-min-tokens N] \
                     [--image-max-tokens N] [-ub N | --ubatch-size N] \
                     [--cache-type-k|-ctk FMT] [--cache-type-v|-ctv FMT] [--autotune on|off] [--plan] [--api-key KEY] \
                     [--api-key-file FNAME] [--output-lang LANG] [--output-lang-bias BIAS] \
                     [--output-lang-scope SCOPE] [--output-lang-gloss on|off] [--cache-ttl SECONDS] [--kv-floor POSITIONS|off] [--kv-giveback off|reset] [--checkpoint-budget SIZE]";

/// The context a slot asks before the context is chosen (the placement's
/// offer, the draft's window): the plan every Qwen3.8 measurement ran at, and
/// `generate_qwen3moe`'s default.
const CTX: usize = 4096;
/// The fewest ids a cut at a message start keeps ([`Seat::least_run`]): what
/// one prompt call more costs, in ids of a longer call. A ubatch walk costs
/// its launches however few its rows: some 148 a layer, 28 ms over 40 layers
/// on an RTX 5090, and 0.05 to 0.08 ms an id past them, so one walk more is
/// the time of 350 to 560 ids [derived: 28 / 0.08 and 28 / 0.05]. A load with
/// experts on the host pays about 80 ms a walk and 0.23 ms an id: 350 [derived].
const LEAST_RUN: usize = 400;
// Each run of a cut that pays is a ubatch walk.
const _: () = assert!(LEAST_RUN >= Prompt38::GEMM_FROM);

/// `BLOOMERY_BULK_PROMPT=on` on a load whose prompts run a step an id.
const STEPS_NO_BULK: &str = "BLOOMERY_BULK_PROMPT=on: BLOOMERY_PREFILL=steps runs a prompt a step \
                             an id, which walks no layer whole";

/// Why a cut leaves the MTP draft proposing nothing
/// ([`SlotDrafts::turn_off`]): the body did not keep its side at the kept
/// position ([`Body38::draft_rejoins`]), or it was off already.
const DRAFT_OFF_WHY: &str = "the draft rejoins a kept prefix only while it drafts, with its \
                             store holding every position below the prefix's end and the \
                             checkpoint there holding the target's hidden row before it";

/// The reply the break-even weighs ([`Q38::draft_keep`]) when a request
/// bounds nothing, and the most it weighs: the mean greedy reply of the
/// Korean chat prompts the shipped head list was chosen on (<https://github.com/midagedev/rig-log/blob/main/docs/bloomery/plan.md>,
/// Qwen3.8 serve).
const NOMINAL_REPLY: usize = 277;

/// The plain step's and the drafted decode's positions per second, and the
/// drafted prompt's ids per second under plan (a), that the break-even
/// weighs (<https://github.com/midagedev/rig-log/blob/main/docs/bloomery/plan.md>, Qwen3.8 serve).
const PLAIN_TPS: f64 = 57.88;
const DRAFTED_TPS: f64 = 79.33;
const PROMPT_IDS_PER_S: f64 = 1224.1;

/// The prompt rate under `bp` over `a`'s, the same lease
/// (docs/cards/q38bpbug-ab.card: P 512, draft off, A6000 + 3090).
const BP_PROMPT_RATIO: f64 = 1.379;

/// The drafted seat's break-even at `place` ([`Q38::draft_keep`]): the
/// draft's gain a token times the rate a reset re-prefills at — the ubatch
/// walk's under `a` and `gate` (plan (a)'s stands for the 3090's: the product
/// is a ratio of one card's own rates), and that walk under `bp` at its
/// measured prompt ratio over `a`'s ([`BP_PROMPT_RATIO`],
/// docs/cards/q38bpbug-ab.card).
fn break_even_of(place: Place38) -> BreakEven {
    let rate = match place.kind {
        Kind38::A | Kind38::Gate => PROMPT_IDS_PER_S,
        Kind38::Bp => PROMPT_IDS_PER_S * BP_PROMPT_RATIO,
    };
    BreakEven::new(PLAIN_TPS, DRAFTED_TPS, rate)
}

/// The branch a drafted request took at its kept prefix ([`Q38::draft_keep`]),
/// its `mtp keep` record's fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Branch38 {
    /// The prefix was kept (at or past the break-even); else the request
    /// reset.
    kept: bool,
    /// The prefix the body's rule granted.
    prefix: usize,
    break_even: usize,
    /// The reply tokens the break-even was derived for.
    reply: usize,
}

/// Which placement `--place` names, as `generate_qwen3moe` takes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind38 {
    /// The stage on the largest visible card (the default), and any single
    /// card a list names: the plan is made on that card's own bytes.
    A,
    /// The word `gate`: the gate card, the 3090's bytes on the card that has
    /// their room (`Pick::Room`).
    Gate,
    /// Plan (b′): the stage as under `a`, the next-largest card its expert
    /// tier (`q38place::machine_bp38`), and any card list with a tier card.
    Bp,
}

/// Where `--place` puts the plan's stage card, and its expert tier card
/// when it has one: the kind, and its cards (`generate::Place`), resolved
/// against this process's devices once the arguments are read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Place38 {
    pub(crate) kind: Kind38,
    pub(crate) cards: Place,
    /// The stage card's allocation granularity, read at its first open.
    page: u64,
    /// The side model's reserve on the stage card, which every machine of the placement
    /// carries ([`Place38::machine`]).
    embedding: Option<u64>,
    /// The image encoder's reserve on the stage card, when its tower sits there
    /// ([`vision_seat::images_of`]), which every machine of the placement carries
    /// ([`Place38::machine`]).
    image: Option<u64>,
    /// The DFlash2 draft's reserve on the stage card under `BLOOMERY_DRAFT=dspark`.
    dspark: Option<u64>,
    /// The load is a media load (`--mmproj`): every sequence holds a rotation table of its own,
    /// which every machine of the placement counts ([`Place38::machine`]).
    media: bool,
    /// The least host bytes a checkpoint folder's load reads before its host set
    /// ([`Folder38::least_reads`]), which every machine of the placement reserves on the host
    /// (`workstation::reserve_part_reads`); 0 for a file.
    reads: u64,
    /// The expert stream's ring slot where the load's prompt calls stream (the common rule asked
    /// before the plans, [`plans_ring`]; [`PlanInputs::stream_slot`]), whose lane staging every
    /// machine of the placement reserves on the host (`workstation::reserve_stream_staging`); 0
    /// for a load that streams nothing.
    stream: u64,
    /// `BLOOMERY_PASS_WEIGHTS`' word, `None` unset: what the load's long prompts read of a low-bit
    /// dense matrix, whose 8-bit planes every machine of the placement reserves on the stage card
    /// where the load holds them (`PlanInputs::settle_prompt_twins`).
    pass: Option<PassWeights>,
}

impl Place38 {
    const A: Place38 = Place38 {
        kind: Kind38::A,
        cards: Place::A,
        page: model::placement::workstation::GRANULE.get(),
        embedding: None,
        image: None,
        dspark: None,
        media: false,
        reads: 0,
        stream: 0,
        pass: None,
    };

    /// The seat's reading of a `--place` word: the shared grammar
    /// ([`place_word`]) with the one expert tier card the body serves
    /// ([`q38place::Q38_RULE`]), and the kind it names ([`Place38::of`]). `tp`
    /// is refused by name: the body has no tensor-parallel path.
    pub(crate) fn parse(v: &str) -> Result<Place38, GateError> {
        let cards = place_word(v, Some(("qwen4exp", q38place::Q38_RULE.tiers)))?;
        if cards.tp() {
            return Err(
                "--place tp: a tensor-parallel run is planned by its family's own \
                        path, and the Qwen3.8 seat has none"
                    .into(),
            );
        }
        Ok(Place38::of(cards))
    }

    /// `cards` as a placement of the seat, its kind read by structure: a tier
    /// card is plan (b′), the word `gate` the gate card, any other stage —
    /// `a`, or a single card a list names — plan (a) on that card's own
    /// bytes.
    fn of(cards: Place) -> Place38 {
        let kind = if !cards.tier_cards().is_empty() {
            Kind38::Bp
        } else if cards == Place::Gate {
            Kind38::Gate
        } else {
            Kind38::A
        };
        Place38 {
            kind,
            cards,
            page: Self::A.page,
            embedding: None,
            image: None,
            dspark: None,
            media: false,
            reads: 0,
            stream: 0,
            pass: None,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        self.cards.name()
    }

    /// The stage card's spec.
    fn spec(self) -> Result<CardSpec, GateError> {
        Ok(self.cards.card_specs()?[0])
    }

    /// The stage card is plan (a)'s: the placement the Qwen3.8 defaults
    /// treat as plan (a).
    pub(crate) fn stage_a(self) -> bool {
        matches!(self.kind, Kind38::A | Kind38::Bp)
    }

    /// The stage as the unset `BLOOMERY_XSTREAM` rule reads it.
    fn stage38(self) -> Stage {
        match self.kind {
            Kind38::A => Stage::A,
            Kind38::Bp => Stage::Tiered,
            Kind38::Gate => Stage::Other,
        }
    }

    /// The placement holds an expert tier card (plan (b′)): the body runs
    /// no pass of several slots on such a load (`Body38::plan_slots`
    /// refuses a load with an expert tier card by name).
    pub(crate) fn tiered(self) -> bool {
        matches!(self.kind, Kind38::Bp)
    }

    /// The machine a plan of `inputs` at `ctx` positions and ubatches of
    /// `ub` runs on under `experts`, `mtp` the draft when it runs beside
    /// the target, for `slots` resident sequences: plan (b′) reserves the
    /// draft's card bytes at `ctx` for every slot on its stage card
    /// (`MtpInputs::card_bytes_of`, the reserve `plan_mtp_with_slots`
    /// checks; `q38place::machine_bp38`), the one-card plans count them in
    /// `plan_mtp_with_slots`. The host reserves every slot's checkpoints
    /// ([`seqs38`] through [`reserve_checkpoints`], priced at `ctx` positions
    /// a slot) and, under the draft, every slot's checkpoint hidden rows
    /// ([`POINT_ROWS_RESERVE`], one row a point, [`point_row_budget38`]), which the plan's host need, the NVMe tier's
    /// floor and its arena then count. The stage card carries the side model's reserve, the
    /// image encoder's when its tower sits there and, on a media load, a rotation table of `ctx`
    /// rows for every slot ([`vision_seat::TABLES_RESERVE`]), and the room of the matrices its
    /// long prompts read as 8-bit planes where the load holds them. Its card route is counted in the
    /// form this build holds the file's in (`PlanInputs::route_form`) and runs the whole
    /// ubatch at once when the plan under `levers` keeps every card expert by it
    /// ([`widen_card_route`]).
    fn machine(
        self,
        inputs: &PlanInputs,
        ctx_ub: (u64, u64),
        experts: Experts,
        levers: &PlanLevers,
        mtp: Option<&MtpInputs>,
        slots: usize,
    ) -> Result<Machine, GateError> {
        Ok(self
            .machine_read(inputs, ctx_ub, (experts, levers, mtp, slots), |_| ())?
            .0)
    }

    /// [`Self::machine`] and `read` of its plan ([`PlanInputs::plan_target`] at
    /// `ctx`), which the machine's own choice made, so the caller plans it no
    /// more. A placement whose load streams keeps the lane's staging only where
    /// that plan has host experts to stream (`workstation::plan_streams`); one
    /// that holds every expert on the card is the machine without it.
    fn machine_read<T>(
        self,
        inputs: &PlanInputs,
        (ctx, ub): (u64, u64),
        (experts, levers, mtp, slots): (Experts, &PlanLevers, Option<&MtpInputs>, usize),
        read: impl Fn(&Plan<'_>) -> T,
    ) -> Result<(Machine, T), GateError> {
        let layers = inputs.stack();
        let form = inputs.route_form(bloomery_gpu::NATIVE_FP4);
        let mut machine = match self.kind {
            Kind38::A | Kind38::Gate => machine_for_route(self.spec()?, layers, ub, experts, form),
            Kind38::Bp => {
                let draft = mtp.map(|m| m.card_bytes_of(ctx, slots)).transpose()?;
                q38place::machine_bp38(self.cards, layers, ub, draft, tier_batch(&inputs.spec, ub))?
            }
        };
        inputs.reserve_room(
            &mut machine,
            (ctx, u64::try_from(slots)?, mtp.is_some()),
            self.page,
            levers.kv_host,
        )?;
        beside::reserve_on(
            &mut machine,
            Beside {
                image: self.image,
                embedding: self.embedding,
            },
        );
        if let Some(bytes) = self.dspark {
            machine.cards[0]
                .reserves
                .push(("dflash2".to_owned(), bytes));
        }
        if self.media {
            let rows = u64::try_from(slots)?.saturating_mul(ctx);
            let head = inputs.spec.gqa().ok_or(
                "the description holds no attention layer to rotate an image's positions by",
            )?;
            let width = head.rope.dims as usize;
            machine.cards[0].reserves.push((
                vision_seat::TABLES_RESERVE.to_owned(),
                rows.saturating_mul(vision_seat::table_bytes_per_position(width)),
            ));
        }
        reserve_checkpoints(&mut machine, seqs38(inputs, slots), ctx)?;
        if self.reads > 0 {
            model::placement::workstation::reserve_part_reads(&mut machine, self.reads);
        }
        if mtp.is_some() {
            let (gdn, qsa) = layer_counts(inputs);
            let bytes = point_row_budget38(gdn, qsa, ctx)?;
            machine
                .host_mut()
                .reserves
                .push((POINT_ROWS_RESERVE.to_owned(), pinned(slots, bytes)));
        }
        let on = (self.pass, bloomery_gpu::NATIVE_FP4, self.spec()?.integrated);
        inputs.settle_prompt_twins(&mut machine, ub, on, |m| {
            let plan = inputs.plan_target(m, (ctx, ub), levers, experts, mtp, slots);
            plan.map(|p| p.host.experts)
        })?;
        if self.stream > 0 {
            let plan = inputs.plan_target(&machine, (ctx, ub), levers, experts, mtp, slots)?;
            if workstation::plan_streams(&plan) {
                workstation::reserve_stream_staging(&mut machine, self.stream);
            }
        }
        Ok(widen_card_route(
            machine,
            ub,
            form,
            |m, on| {
                inputs
                    .plan_target(m, (ctx, ub), levers, experts, mtp, slots)
                    .map(|p| on(&p))
            },
            read,
        )?)
    }
}

/// What the seat's load of `slots` resident sequences of the file `inputs`
/// describes declares ([`reserve_checkpoints`]): every slot takes checkpoints,
/// the seat turning them on (`set_checkpoints`), each priced by the body's own
/// derivation ([`checkpoint_price38`]) from the file's delta and selecting
/// layers.
fn seqs38(inputs: &PlanInputs, slots: usize) -> Seqs {
    let (gdn, qsa) = layer_counts(inputs);
    Seqs::priced(slots, checkpoint_price38(gdn, qsa))
}

/// The delta layers of the file `inputs` describes, and its other
/// (selecting) layers.
fn layer_counts(inputs: &PlanInputs) -> (usize, usize) {
    let layers = &inputs.spec.layers;
    let gdn = layers
        .iter()
        .filter(|l| matches!(l.mixer, Mixer::DeltaRule(_)))
        .count();
    (gdn, layers.len() - gdn)
}

/// The MTP draft file at `path`, which `from` picked; an error names both.
fn open_draft(path: &Path, from: DraftFrom) -> Result<Split, GateError> {
    if path.is_dir() {
        return super::qwen38_folder::draft(path);
    }
    Split::open(path).map_err(|e| {
        format!(
            "open the MTP draft {} ({}): {e}",
            path.display(),
            from.describe()
        )
        .into()
    })
}

/// `BLOOMERY_QWEN38_EXPERTS` as the plan's expert rule.
fn experts38(levers: &bloomery_levers::Levers) -> Result<Experts, GateError> {
    match levers.qwen38_experts() {
        "host" => Ok(Experts::Host),
        "card" => Ok(Experts::Card),
        other => Err(format!("BLOOMERY_QWEN38_EXPERTS={other}: host or card").into()),
    }
}

/// The positions in all that give each of `slots` resident sequences one MTP
/// window: the server's loop takes one only while its rows fit, the first at
/// a one-id prompt's first generated token — 1 + 1 + rows − 1 positions a
/// slot — and a total split among the slots gives each the floor of its
/// share, so a total of this many or more holds a window a slot.
fn window_positions(slots: usize) -> usize {
    (<Body38 as MtpBody>::VERIFY_ROWS + 1).saturating_mul(slots)
}

/// A slot must hold the whole MTP window at its chosen context.
fn check_mtp_ctx(ctx: usize, slots: usize) -> Result<(), GateError> {
    if slots.saturating_mul(ctx) < window_positions(slots) {
        return Err(format!(
            "a slot's context of {ctx} leaves no positions for the MTP draft's window; \
             --ctx-size names a total of at least {}",
            window_positions(slots)
        )
        .into());
    }
    Ok(())
}

/// How the run feeds a prompt and whether it records the routing
/// (`BLOOMERY_PREFILL`, `BLOOMERY_ROUTE_TRACE`): the inputs the unset
/// residency's rule reads beside the placement, and what [`refuse_feed`]
/// holds the rest of the run to.
#[derive(Clone, Copy)]
pub(crate) struct Feed38 {
    /// [`Prompt38::Step`] under `BLOOMERY_PREFILL=steps`, else
    /// [`Prompt38::Auto`]: the ubatch walk, passes for a call below nine
    /// ids after a step's or a pass's row (`Body38::resolve_call`).
    pub(crate) prompt: Prompt38,
    /// `BLOOMERY_ROUTE_TRACE` is set.
    pub(crate) traced: bool,
}

impl Feed38 {
    fn of(levers: &bloomery_levers::Levers) -> Result<Feed38, GateError> {
        let prompt = match levers.prefill() {
            "steps" => Prompt38::Step,
            "batch" => Prompt38::Auto,
            other => return Err(format!("BLOOMERY_PREFILL={other}: batch or steps").into()),
        };
        Ok(Feed38 {
            prompt,
            traced: levers.route_trace().is_some(),
        })
    }

    /// Each prompt id is a step.
    fn stepped(self) -> bool {
        self.prompt == Prompt38::Step
    }

    /// What decides `BLOOMERY_RESIDENCY` unset before the plan, at `place`.
    fn residency_at(self, place: Place38) -> Residency38At {
        Residency38At {
            qwen38_file: true,
            dump_taps: false,
            place_a: place.stage_a(),
            route_trace: self.traced,
            prefill_step: self.stepped(),
        }
    }
}

/// The feed the lookup draft refuses: the route trace and the step feed run
/// one-row steps, where the lookup verifies its proposal in a pass and takes
/// its context from the prompt call's ids.
pub(crate) fn refuse_lookup_feed(feed: Feed38) -> Result<(), GateError> {
    if feed.traced || feed.stepped() {
        return Err(
            "BLOOMERY_DRAFT=lookup verifies its proposal in a pass and takes its context from \
             the prompt call's ids; BLOOMERY_ROUTE_TRACE and BLOOMERY_PREFILL=steps run one-row \
             steps: set BLOOMERY_DRAFT=off"
                .into(),
        );
    }
    Ok(())
}

/// What the feed and the trace refuse of the run, each by name before the
/// load, with `slots` resident sequences, `mtp` the draft on and `residency`
/// the set residency word when it is not `off`. The trace records one
/// sequence's one-row steps under a fixed placement: it takes no prompt path
/// but the step feed, no MTP draft, no slot beyond the first and no
/// residency machine. The step feed itself runs no MTP draft (its prompt
/// call walks the draft over the target's ubatches) and no residency machine
/// (each prompt id would end a decode pass the rule counts, where a prompt
/// call keeps 0).
pub(crate) fn refuse_feed(
    feed: Feed38,
    (slots, mtp): (usize, bool),
    residency: Option<&str>,
) -> Result<(), GateError> {
    if feed.traced {
        if !feed.stepped() {
            return Err(
                "BLOOMERY_ROUTE_TRACE records one-row steps: set BLOOMERY_PREFILL=steps (a \
                 pass runs a multi-row service and a ubatch a prompt batch, which the trace \
                 does not record)"
                    .into(),
            );
        }
        if mtp {
            return Err(route_trace38::draft_refusal());
        }
        if slots > 1 {
            return Err(format!(
                "BLOOMERY_ROUTE_TRACE records one sequence's steps after its call row; \
                 --parallel {slots} puts another sequence's steps between them"
            )
            .into());
        }
        if let Some(word) = residency {
            return Err(route_trace38::residency_refusal(word));
        }
    }
    if feed.stepped() {
        if mtp {
            return Err(
                "BLOOMERY_PREFILL=steps feeds a prompt one step an id, and the MTP draft's \
                 prompt call walks the draft over the target's ubatches: set \
                 BLOOMERY_DRAFT=off"
                    .into(),
            );
        }
        if let Some(word) = residency {
            return Err(format!(
                "BLOOMERY_RESIDENCY={word} beside BLOOMERY_PREFILL=steps: each prompt id would \
                 end a decode pass the residency rule counts, where a prompt call keeps 0; \
                 unset BLOOMERY_RESIDENCY (or set it to off), or feed the prompt in batches \
                 (BLOOMERY_PREFILL=batch)"
            )
            .into());
        }
    }
    Ok(())
}

/// What the draft stores of `slots` resident sequences may still ask of the card as the
/// sequences grow to the context, and how far that is past the `free` bytes the card has: each
/// slot's store whole (`store.0`), less the bytes the live one maps now (`store.1`; the other
/// slots hold none at the load's end). `None` when the card holds it all. The draft's planes sit
/// on the card alone, so a page it cannot get is no page on the host: the slot's draft skips.
fn draft_store_short(slots: usize, store: (usize, usize), free: usize) -> Option<(usize, usize)> {
    let grow = draft_store_grow(slots, store);
    grow.checked_sub(free)
        .filter(|&short| short > 0)
        .map(|short| (grow, short))
}

/// What the draft stores of `slots` resident sequences may still ask of the card as they grow to
/// the context ([`draft_store_short`]'s `grow`): every slot's store whole less what the live one
/// maps now.
fn draft_store_grow(slots: usize, store: (usize, usize)) -> usize {
    slots.saturating_mul(store.0).saturating_sub(store.1)
}

/// The bytes `growth`, what the pooled keys of every slot may still ask on a load that holds for
/// them (`Body38::held_growth`), passes the card's `free` ones by; `None` when they hold it. Past them the
/// K/V planes take host pages from the first and a slot whose pooled keys have no page loses its request.
fn pooled_growth_short(growth: Option<usize>, free: usize) -> Option<(usize, usize)> {
    let growth = growth?;
    let short = growth.checked_sub(free).filter(|&s| s > 0)?;
    Some((growth, short))
}

/// The MTP draft's own lever set, which the lookup draft does not read:
/// its head, its file and the cap on its store. `BLOOMERY_MTP_WIDTH` is the width chooser's,
/// which both drafts run behind.
fn mtp_only_lever(levers: &bloomery_levers::Levers) -> Option<&'static str> {
    if levers.mtp_head_rows().is_some() {
        Some(bloomery_levers::MTP_HEAD_ROWS)
    } else if levers.mtp_draft().is_some() {
        Some(bloomery_levers::MTP_DRAFT)
    } else if levers.draft_store_cap().is_some() {
        Some(bloomery_levers::DRAFT_STORE_CAP)
    } else {
        None
    }
}

/// Refuses draft-only levers when the draft's final rule serves the plain path.
fn refuse_mtp_levers(
    levers: &bloomery_levers::Levers,
    draft_off: &Option<Draft38Off>,
) -> Result<(), GateError> {
    if let Some(why) = draft_off
        && let Some(lever) = mtp_only_lever(levers)
    {
        return Err(
            format!("{lever} is the MTP draft's; the server drafts nothing ({why})").into(),
        );
    }
    bloomery_gpu_gates::bind::refuse_plain_width(levers, draft_off.as_ref())
}

/// What an image load (`--mmproj`) refuses of the feed: `BLOOMERY_PREFILL=steps`, which feeds a
/// prompt one step an id. A prompt call that holds images enters their rows only through the
/// ubatch walk's media call (`Seat::prefill_media`), so the step feed would serve one path to the
/// text and another to the images; `BLOOMERY_PREFILL=batch` is the way out. The route trace needs
/// the step feed ([`refuse_feed`]), so it is refused here too.
pub(crate) fn refuse_media_feed(feed: Feed38) -> Result<(), GateError> {
    if feed.stepped() {
        return Err(
            "--mmproj with BLOOMERY_PREFILL=steps: an image's rows enter only through the ubatch \
             walk's media call, never one step an id; set BLOOMERY_PREFILL=batch, or drop \
             --mmproj"
                .into(),
        );
    }
    Ok(())
}

/// The draft kinds this seat serves, before any model is read.
const DRAFT_WORDS: [DraftWord; 4] = [
    DraftWord::Mtp,
    DraftWord::Lookup,
    DraftWord::Dspark,
    DraftWord::Off,
];

/// `BLOOMERY_DRAFT` as this seat reads it: a word outside [`DRAFT_WORDS`] is refused by name.
fn draft_asked(levers: &bloomery_levers::Levers) -> Result<Option<DraftWord>, GateError> {
    levers.draft_word(&DRAFT_WORDS).map_err(|e| {
        format!(
            "BLOOMERY_DRAFT={}: on a qwen4exp file mtp drafts the MTP window, dspark serves a \
             DFlash2 draft ($BLOOMERY_DSPARK_MODEL), lookup the n-gram lookup and off runs the \
             plain path",
            e.word
        )
        .into()
    })
}

/// `BLOOMERY_DRAFT` on the seat at `place` with stores of `ctx` positions
/// in all, split among `slots` resident sequences, `file` the MTP draft file
/// the load would open, `inputs` the target's: `mtp` the draft, `off` the
/// plain path; unset, `generate_qwen3moe`'s rule
/// (`bloomery_levers::draft38_unset`), then `off` when the target's matrices
/// the draft borrows are not its format (`PlanInputs::mtp_borrows`, which
/// refuses a set `mtp` at `MtpInputs::read`); and, drafting nothing, why (the
/// `load draft=off` record's); `lookup` the lookup draft in its place
/// (`drafted::HistoryDrafts`), the MTP draft off with no why. This is the rule
/// before the plan: the unset draft's yield to the context
/// (`generate::draft_yield`, the module doc) is decided after the
/// context choice, at the caller. `dspark` and any other word are refused by
/// name.
///
/// The rule's run conditions as the seat meets them: no `--logits` (a
/// request that reads the logits row reads its pass's kept rows, the
/// target's),
/// no route trace (`BLOOMERY_ROUTE_TRACE` records one-row steps; a set `mtp`
/// beside it is [`refuse_feed`]'s), and the positions of one window a slot
/// ([`window_positions`]). A set `mtp` meets that condition at the caller,
/// where the context the rule chose is known.
fn draft38(
    levers: &bloomery_levers::Levers,
    place: Place38,
    (ctx, slots): (usize, usize),
    (file, looked, unfit): (&Path, &[std::path::PathBuf], Option<&str>),
    inputs: &PlanInputs,
) -> Result<(bool, Option<Draft38Off>), GateError> {
    match draft_asked(levers)? {
        Some(DraftWord::Mtp) => Ok((true, None)),
        Some(DraftWord::Lookup | DraftWord::Dspark) => Ok((false, None)),
        Some(DraftWord::Off) => Ok((false, Some(Draft38Off::Set))),
        Some(DraftWord::Recall) => {
            unreachable!("the draft word was checked")
        }
        None => {
            let at = Draft38At {
                place_a: place.stage_a(),
                logits: false,
                route_trace: levers.route_trace().is_some(),
                file,
                file_is_there: file.is_file() || file.is_dir(),
                looked,
                unfit,
                need: window_positions(slots),
                ctx,
            };
            Ok(match draft38_unset(&at) {
                None => match inputs.mtp_borrows() {
                    Ok(()) => (true, None),
                    Err(PlaceError::DraftBorrow { name, ty }) => {
                        let ty = ty.map_or("absent".to_string(), |t| t.to_string());
                        (false, Some(Draft38Off::Borrowed { name, ty }))
                    }
                    Err(e) => return Err(e.into()),
                },
                Some(off) => (false, Some(off)),
            })
        }
    }
}

/// [`draft38`]'s answer `(mtp, off)` on a load whose draft is the checkpoint folder's own MTP
/// layer, `layer` as the folder prepared it (`Ok(None)`: the folder holds none; `Err`: the
/// preparation's refusal): a prepared layer drafts when `reads`, the draft's reader, takes it,
/// asked only while the draft is on; none, or one the preparation or the reader refuses
/// ([`Draft38Off::Folder`], [`Draft38Off::FolderMtp`]), refuses `BLOOMERY_DRAFT=mtp` by name,
/// keeps the plain path under the other words, `off` as set, and turns a draft the rule would
/// have run off with that reason, while a reason it was already off for stands. The lever words
/// that name the draft are then refused by the seat's own rule (`refuse_mtp_levers`).
pub(crate) fn folder_draft_for(
    layer: &Result<Option<Split>, String>,
    reads: impl FnOnce(&Split) -> Result<(), GateError>,
    word: Option<DraftWord>,
    (mtp, off): (bool, Option<Draft38Off>),
) -> Result<(bool, Option<Draft38Off>), GateError> {
    let why = match layer {
        Ok(None) => Draft38Off::Folder,
        Err(why) => Draft38Off::FolderMtp { why: why.clone() },
        Ok(Some(_)) if !mtp => return Ok((mtp, off)),
        Ok(Some(layer)) => match reads(layer) {
            Ok(()) => return Ok((mtp, off)),
            Err(e) => Draft38Off::FolderMtp { why: e.to_string() },
        },
    };
    if word == Some(DraftWord::Mtp) {
        let load = match &why {
            Draft38Off::FolderMtp { why } => {
                format!("with a checkpoint folder whose MTP layer the draft does not read ({why})")
            }
            _ => "with a checkpoint folder that holds no MTP layer".to_string(),
        };
        return Err(format!(
            "BLOOMERY_DRAFT=mtp {load}, or set BLOOMERY_DRAFT=off (unset, the draft goes off by \
             itself)"
        )
        .into());
    }
    Ok(if mtp {
        (false, Some(why))
    } else {
        (false, off)
    })
}

/// The residency the load of `plan` at `place` runs: `set` (the word and
/// its parse) as given; unset, the Qwen3.8 rule's
/// ([`residency38`]: before the plan `off` under `--place gate`, beside the
/// route trace and under the step feed, else on plan (a) from it), its
/// records on stderr.
fn residency38_at(
    plan: &Plan<'_>,
    (place, feed): (Place38, Feed38),
    set: Option<(Residency, &str)>,
) -> Result<(Residency, ChurnHosting), GateError> {
    let lever = match set {
        Some((r, word)) => Lever38::Set(r, word),
        None => Lever38::Unset(residency38_unset(feed.residency_at(place))),
    };
    residency38(
        <Body38 as bloomery_gpu::model::ChainBody>::UNHOSTED_POOL,
        plan,
        lever,
        Record::eprint,
    )
}

/// The backing the load of `plan` opens its K/V under, `machine` whether it runs a residency
/// machine: the plan's word, or `spill`, named on stderr, for an `experts` nobody set on a load whose
/// card experts cannot make room ([`bloomery_levers::KvHost::on`]). The plan is the same under either.
fn kv_host_on(
    levers: &bloomery_levers::Levers,
    plan: &Plan<'_>,
    machine: bool,
) -> bloomery_levers::KvHost {
    let can = machine && plan.host.grow.yields.is_empty();
    let word = plan.kv_host.on(levers.kv_host_set().is_some(), can);
    if word != plan.kv_host {
        eprintln!(
            "bloomery-serve-qwen38: BLOOMERY_KV_HOST is unset and no card expert of this load can \
             make room for the K/V; its pages go to the host past the card's room (kv_host={})",
            word.name()
        );
    }
    word
}

/// The plans the seat can load, by context: the file's inputs at `place`
/// under the expert rule, the placement levers and the draft, every
/// per-sequence term counted `slots` times
/// ([`PlanInputs::plan_target`]).
struct Plans<'a> {
    inputs: &'a PlanInputs,
    place: Place38,
    experts: Experts,
    levers: &'a PlanLevers,
    mtp: Option<&'a MtpInputs>,
    /// The resident sequences every plan counts; 1 is the one-sequence plan
    /// itself.
    slots: usize,
    /// The prompt feed and the trace, which the unset residency's pool reads.
    feed: Feed38,
    /// The ubatch size the seat read ([`Args::ubatch`]), before a context clips it.
    ubatch: usize,
    /// The checkpoint folder the load reads its card's parts from; `None` for a GGUF file.
    folder: Option<&'a Folder38>,
    /// The card experts a layer a default context leaves ([`default_floor`]);
    /// `None` where the load runs no residency machine to leave them for.
    floor: Option<u64>,
}

impl Plans<'_> {
    /// Whether a plan takes `ctx` positions a sequence serves, or why none
    /// does. A folder's plan also holds the least of its parts' reads
    /// ([`Folder38::least_reads`], [`folder_holds`]).
    fn holds(&self, ctx: usize) -> Result<(), GateError> {
        self.holds_leaving(ctx, None)
    }

    /// [`Plans::holds`], and with `least` the plan also leaves every layer
    /// of the card that many experts ([`card_experts_floor`]): a default
    /// context's fit, which would otherwise spend the card's room on context
    /// and leave the unset residency none.
    fn holds_leaving(&self, ctx: usize, least: Option<u64>) -> Result<(), GateError> {
        self.read(ctx, |plan| -> Result<(), GateError> {
            if let Some(folder) = self.folder {
                folder_holds(plan, folder.least_reads(plan, CARD38)?)?;
            }
            if let Some(least) = least {
                card_experts_floor(plan, CARD38, least)?;
            }
            Ok(())
        })?
        .1
    }

    /// The plan's host need (`HostNeed::bytes`, the NVMe expert tier's
    /// arena inside it) at `ctx`, the churn pool the residency it runs
    /// holds beside it (`set` the lever as `run` read it; the rule's
    /// records unprinted), and the arena itself
    /// (`HostTotals::nvme_arena_bytes`, 0 without one) for the `cache`
    /// line's `tier` term — [`CacheRam::of_tier`] counts it once, inside
    /// the need — the checkpoint bytes the machine reserves
    /// ([`checkpoints_reserved`]: every slot's, inside the need), and the
    /// routed-expert bytes the host leg reads from the NVMe tier
    /// (`HostTotals::nvme_expert_bytes`, 0 on a plan it did not split).
    fn host(
        &self,
        ctx: usize,
        set: Option<(Residency, &str)>,
    ) -> Result<(u64, u64, u64, u64, u64), GateError> {
        let (machine, read) = self.read(ctx, |plan| -> Result<_, GateError> {
            let lever = match set {
                Some((r, word)) => Lever38::Set(r, word),
                None => Lever38::Unset(residency38_unset(self.feed.residency_at(self.place))),
            };
            // An unhosted pool takes no host bytes: the load only knows it.
            let pool = match residency38(
                <Body38 as bloomery_gpu::model::ChainBody>::UNHOSTED_POOL,
                plan,
                lever,
                |_| {},
            )? {
                (Residency::Mid { pinned, .. }, ChurnHosting::Hosted) => {
                    ChurnPool::of(plan, CARD38, pinned)
                        .map_err(|e| format!("the churn pool: {e}"))?
                        .bytes
                }
                _ => 0,
            };
            Ok((
                HostNeed::of(plan, 0).bytes(),
                pool,
                plan.host.nvme_arena_bytes,
                plan.host.nvme_expert_bytes,
            ))
        })?;
        let (need, pool, arena, nvme) = read?;
        Ok((need, pool, arena, checkpoints_reserved(&machine), nvme))
    }

    /// The machine a load of `ctx` positions a sequence runs on
    /// ([`Place38::machine`]) and `read` of its plan.
    fn read<T>(
        &self,
        ctx: usize,
        read: impl Fn(&Plan<'_>) -> T,
    ) -> Result<(Machine, T), GateError> {
        let ub = self.ubatch.min(ctx);
        self.place.machine_read(
            self.inputs,
            (u64::try_from(ctx)?, u64::try_from(ub)?),
            (self.experts, self.levers, self.mtp, self.slots),
            read,
        )
    }
}

/// The most host bytes a sequence state of `positions` positions holds on the
/// file `inputs` describes ([`Seq38`]: its positional rows and bounded recurrent
/// copies, the draft's side under `drafts`, [`seq38_bytes`]) — at one
/// position the least one saved state of the prompt cache holds.
fn seq38_state(inputs: &PlanInputs, positions: usize, drafts: bool) -> u64 {
    let (gdn, qsa) = layer_counts(inputs);
    seq38_bytes(
        gdn,
        qsa,
        positions,
        drafts,
        KvQ8::from_pair(inputs.kv.kv_pair()),
    )
}

/// The context the seat loads ([`ctx38`]): a slot's own, the stores' rows
/// one sequence serves, the choice's one `ctx` line and what set it.
struct Ctx38 {
    ctx: usize,
    line: String,
    rule: Rule,
    /// The line that says the default could not leave the unset residency
    /// its experts at any context ([`ctx38`]), `None` when it did or the
    /// context was not the default's.
    unmet: Option<String>,
}

/// Whether a checkpoint folder's `plan` holds `reads`, the least of its
/// load's part reads (`HostNeed::read_ahead`), beside its host need at the
/// room the plan was made at (`HostNeed::check_planned`), its NVMe tier arena
/// at the floor the load's own check may shrink it to (`HostNeed::grant`,
/// `ArenaFloor::of`). On a unified pool a shorter context is what that
/// refusal asks for (`HostShort::pool_short`).
pub(crate) fn folder_holds(plan: &Plan<'_>, reads: u64) -> Result<(), GateError> {
    let need = HostNeed::of(plan, 0);
    HostNeed {
        read_ahead: reads,
        arena: if need.arena > 0 {
            ArenaFloor::of(plan)?.bytes
        } else {
            0
        },
        ..need
    }
    .check_planned(plan)?;
    Ok(())
}

/// The card experts a layer a default context leaves the residency, where
/// the plan's expert rule puts experts on the card: a set `mid` word's own
/// least ([`residency_word_least_fewest`]); unset,
/// [`residency38_least_fewest`], the fewest the unset word runs on, where the
/// rule runs the machine on this load's plan — the stage plan (a) or (b′), no
/// route trace or step feed. `None` where nothing runs to leave them for
/// (`off`, the host's experts, the unset rule off), and the context takes the
/// room.
fn default_floor(
    place: Place38,
    feed: Feed38,
    experts: Experts,
    set: Option<(Residency, &str)>,
) -> Option<u64> {
    if !matches!(experts, Experts::Card) {
        return None;
    }
    match set {
        Some((_, word)) => residency_word_least_fewest(word),
        None => residency38_unset(feed.residency_at(place))
            .is_none()
            .then(residency38_least_fewest),
    }
}

/// The seat's context (the module doc) by the family's common choice
/// (`q38place::ctx_choice`): a set `--ctx-size` (`set`, the total the slots
/// split) whose share passes the limit stops by name, and one the machine
/// cannot hold stops with the largest share it would hold; unset, a slot asks
/// the target and fits under it while the plan of every slot is short there
/// ([`Plans::holds`]) or leaves a layer of the card fewer experts than the
/// unset residency runs on ([`Plans::floor`]). Where not even the least
/// context leaves them the card cannot run the residency at any context the
/// default tries: the context is fitted as if it left none, the residency
/// resolves `off`, and `unmet` names the floor as the cause. A tier card the
/// plan leaves idle is refused as itself: no context gives it an expert.
fn ctx38(plans: &Plans<'_>, set: Option<usize>) -> Result<Ctx38, GateError> {
    let ask = (set, plans.slots);
    let mut unmet = None;
    let floored = match plans.floor.filter(|_| set.is_none()) {
        None => None,
        Some(least) => {
            let probe = |c: u64| plans.holds_leaving(usize::try_from(c)?, Some(least));
            match q38place::ctx_choice(plans.inputs, ask, probe) {
                Ok(chosen) => Some(chosen),
                Err(e) => {
                    let short = e.downcast_ref::<FloorShort>().map(|f| (f.floor, f.short));
                    let Some((floor, short)) = short else {
                        return Err(e);
                    };
                    unmet = Some(format!(
                        "ctx experts-floor=unmet least={least} floor_ctx={floor} slots={}: the \
                         residency needs {least} experts in every layer of the card, {} B, and \
                         the card holds {} B of them at {floor} positions a slot, the least \
                         context the default tries: the unset word resolves off and a set word \
                         is refused; fewer slots or a smaller model file leave room",
                        plans.slots, short.need, short.room
                    ));
                    None
                }
            }
        }
    };
    let chosen = match floored {
        Some(chosen) => chosen,
        None => q38place::ctx_choice(plans.inputs, ask, |c| plans.holds(usize::try_from(c)?))?,
    };
    Ok(Ctx38 {
        ctx: usize::try_from(chosen.slot_ctx)?,
        line: chosen.line(),
        rule: chosen.rule,
        unmet,
    })
}

/// `--parallel auto`'s count over `plans`, the one-slot plans the load chose its placement
/// and draft by, and the `--ctx-size` total it asks (the common count, [`AutoSlots::count`],
/// up to `ctx_ask::AUTO_MOST`): the one-slot ask is the seat's context choice ([`ctx38`]), and where
/// its default leaves the unset residency its experts ([`Plans::floor`]) every count's plan
/// leaves them too ([`Plans::holds_leaving`]). The draft yields to the context, so a drafted
/// default that holds no context serves one slot.
fn auto38(plans: &Plans<'_>, slot_ctx: Option<usize>) -> Result<(usize, Option<usize>), GateError> {
    AutoSlots { slot_ctx }.count::<PlaceError, _>(
        plans.mtp.is_some(),
        |set| {
            let c = ctx38(plans, set)?;
            let floored = c.rule == Rule::Target && c.unmet.is_none();
            Ok((c.ctx, c.rule, plans.floor.filter(|_| floored)))
        },
        |&least, n, ctx| {
            (Plans { slots: n, ..*plans })
                .holds_leaving(ctx, least)
                .map(|()| true)
        },
    )
}

pub(crate) struct Args {
    host: String,
    port: u16,
    /// `--place`; `None` takes the common rule's choice ([`Place::choose`]).
    flag: Option<Place38>,
    /// The placement the seat runs by: the flag's word, or the common rule's
    /// choice, resolved against this process's devices.
    place: Place38,
    /// `--ctx-size`; `None` takes the rule's default.
    ctx: Option<usize>,
    alias: Option<String>,
    /// `--cache-ram` in bytes; `None` takes the default.
    cache_ram: Option<u64>,
    /// `--chat-template-file`, replacing the file's own template.
    template_file: TemplateFile,
    /// `--slot-save-path`: the directory the slot actions answer from;
    /// `None` refuses every one, as llama-server does.
    slot_save_path: Option<PathBuf>,
    /// `--parallel`: the resident sequences the seat serves; `None` takes
    /// one slot beside a set `--ctx-size`, else `ctx_ask::DEFAULT_SLOTS`
    /// (one).
    parallel: Option<usize>,
    /// `--parallel auto`: the seat counts the slots from its plans
    /// ([`auto38`]); `parallel` is unset beside it and `ctx` is `--slot-ctx`.
    auto: Option<AutoSlots>,
    queue_depth: Option<usize>,
    /// `--park-ram` in bytes; set is refused by name (resident slots park
    /// nothing).
    park_ram: Option<u64>,
    /// The image-input flags: `--mmproj` is the encoder file whose images the seat serves, none
    /// serves no image.
    vision: vision_seat::Flags,
    /// `--api-key`/`--api-key-file`: the keys every request is checked
    /// against ([`serve::flag::ApiKeys`]).
    api_keys: serve::flag::ApiKeys,
    /// `-ub` / `--ubatch-size`: the most positions a ubatch walk runs, over
    /// `BLOOMERY_QWEN3_UBATCH` ([`ubatch_rule`]).
    ubatch: Option<usize>,
    /// `--cache-type-k` / `-ctk` and `--cache-type-v` / `-ctv`: independent K/V cache formats
    /// (`f16`, `q8_0`, `hq4_1`/`q4_1`, `hq4`/`q4_0`, `hq3`/`q3_0`), overriding `BLOOMERY_QWEN3_KV`.
    cache_type_k: Option<String>,
    cache_type_v: Option<String>,
    /// `--autotune`: the load-time kernel picks, over `BLOOMERY_AUTOTUNE` ([`autotune_picks`]).
    autotune: Option<bool>,
    /// `--plan`: the records before the load, then exit.
    plan_only: bool,
    /// `--output-lang`, `--output-lang-bias`, `--output-lang-scope`: default script filter.
    script_filter: Option<serve::script::ScriptFilter>,
    /// The cache flags ([`serve::cachepolicy::CachePolicy`]): `--cache-ram` is the prompt cache's
    /// budget (`Args::cache_ram`), `--cache-ttl` the slots' expiry (`bind::HoldsCache::cache_ttl`).
    cache: serve::cachepolicy::CachePolicy,
}

impl HoldsCache for Args {
    fn cache(&self) -> &serve::cachepolicy::CachePolicy {
        &self.cache
    }
}

fn parse_args(args: &[String]) -> Result<Args, GateError> {
    let mut a = Args {
        host: "127.0.0.1".to_owned(),
        port: 8080,
        flag: None,
        place: Place38::A,
        ctx: None,
        alias: None,
        cache_ram: None,
        cache: serve::cachepolicy::CachePolicy::default(),
        template_file: TemplateFile::default(),
        slot_save_path: None,
        parallel: None,
        auto: None,
        queue_depth: None,
        park_ram: None,
        vision: vision_seat::Flags::default(),
        api_keys: serve::flag::ApiKeys::default(),
        ubatch: None,
        cache_type_k: None,
        cache_type_v: None,
        autotune: None,
        plan_only: false,
        script_filter: None,
    };
    let mut slots = SlotFlags::default();
    let mut script = serve::flag::ScriptFlags::default();
    let mut it = args.iter().map(|s| s.as_str());
    while let Some(flag) = it.next() {
        if flag == "--help" || flag == "-h" {
            return Err(USAGE.into());
        }
        if flag == "--plan" {
            a.plan_only = true;
            continue;
        }
        // `--no-keep-cache` has no value.
        if a.cache.take_keep(flag) {
            continue;
        }
        // `--no-mmproj` has no value: the image flags read theirs from `it` themselves.
        if a.vision.take(flag, &mut it)? {
            continue;
        }
        let v = it
            .next()
            .ok_or_else(|| format!("{flag} needs a value, or is unknown: {USAGE}"))?;
        match flag {
            "--host" => a.host = v.to_owned(),
            "--port" => a.port = serve::flag::number(flag, v)?,
            "--place" => a.flag = Some(Place38::parse(v)?),
            f if serve::flag::CTX.contains(&f) => a.ctx = Some(serve::flag::number(flag, v)?),
            "--alias" => a.alias = Some(v.to_owned()),
            f if serve::flag::CACHE.contains(&f) => a.cache.add(f, v)?,
            TemplateFile::FLAG => a.template_file.set(v),
            "--slot-save-path" => a.slot_save_path = Some(PathBuf::from(v)),
            "--queue-depth" => a.queue_depth = Some(serve::flag::number(flag, v)?),
            "--park-ram" => a.park_ram = Some(CacheRam::parse_mib(flag, v)?),
            f if serve::flag::KEYS.contains(&f) => a.api_keys.add(f, v)?,
            f if serve::flag::SCRIPT.contains(&f) => script.add(f, v)?,
            f if serve::flag::UBATCH.contains(&f) => a.ubatch = Some(serve::flag::number(flag, v)?),
            "--cache-type-k" | "-ctk" => a.cache_type_k = Some(v.to_owned()),
            "--cache-type-v" | "-ctv" => a.cache_type_v = Some(v.to_owned()),
            "--autotune" => a.autotune = Some(autotune_word(v)?),
            f if slots.take(f, v)? => {}
            other => return Err(format!("unknown argument {other:?}: {USAGE}").into()),
        }
    }
    (a.ctx, a.parallel, a.auto) = slots.asked(a.ctx)?;
    a.script_filter = script.finish()?;
    a.cache.hold_keep(a.slot_save_path.is_some())?;
    // The seat keeps a prompt cache: `--cache-ram` is its budget; the other cache flags are held
    // against the Qwen3.8 support row (checkpoints and a K/V floor).
    bloomery_gpu_gates::bind::hold_cache("qwen38", &a.cache, true)?;
    a.cache_ram = a.cache.ram;
    if a.ctx == Some(0) {
        return Err("--ctx-size 0: the stores hold no position".into());
    }
    if a.park_ram.is_some() {
        return Err(
            "--park-ram holds the states of slots that take the model in turns; this seat's \
             slots are resident sequences, which park nothing — the plan counts their state"
                .into(),
        );
    }
    bloomery_gpu_gates::bind::check_slot_ctx(a.ctx, a.parallel)?;
    Ok(a)
}

/// `--autotune`'s word: `on` or `off`.
fn autotune_word(v: &str) -> Result<bool, GateError> {
    match v {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => Err(format!("--autotune takes on or off, not {v:?}").into()),
    }
}

/// The load-time kernel picks of `m` under `on` ([`GpuModel::autotune`], the cost store under
/// this build), before the first capture: an `autotune pick` line a signature and one
/// `autotune` line with the wall; an error names `--autotune off`. Under `off` one line says
/// today's rule runs, and nothing is timed, read or written. `/props`' `engine.autotune` is the
/// return.
fn autotune_picks<B: ChainBody>(m: &GpuModel<B>, on: bool) -> Result<AutotuneProps, GateError> {
    if !on {
        eprintln!("autotune off: today's rule, no timing and no store");
        return Ok(AutotuneProps {
            mode: "off".to_owned(),
            ..AutotuneProps::default()
        });
    }
    let t = m.autotune(serve::VERSION, &Store::shared()).map_err(|e| {
        format!("autotune: {e}; --autotune off loads with today's rule and no store")
    })?;
    let ns = |us: f64| (us * 1e3).round() as u64;
    let mut picks = Vec::with_capacity(t.picks.len());
    for p in &t.picks {
        eprintln!(
            "autotune pick kernel={MCOL_KERNEL} {} way={} from={} rule_us={:.2} way_us={:.2}",
            p.sig,
            p.way.word(),
            p.from.word(),
            p.rule_us,
            p.way_us
        );
        picks.push(PickProps {
            kernel: MCOL_KERNEL.to_owned(),
            signature: p.sig.to_string(),
            way: p.way.word().to_owned(),
            from: p.from.word().to_owned(),
            rule_ns: ns(p.rule_us),
            way_ns: ns(p.way_us),
        });
    }
    let measured = t
        .picks
        .iter()
        .filter(|p| p.from == Source::Measured)
        .count();
    eprintln!(
        "autotune on signatures={} measured={measured} stored={} picked={} in {:.3} s (runtime value)",
        t.picks.len(),
        t.picks.len() - measured,
        t.picks.iter().filter(|p| p.way != Mcol::Rule).count(),
        t.wall.as_secs_f64()
    );
    Ok(AutotuneProps {
        mode: "on".to_owned(),
        ms: u64::try_from(t.wall.as_millis())?,
        picks,
    })
}

/// The levers (unless `read_levers` is false), flags and ubatch size ([`ubatch_rule`]) [`run`]
/// reads first, checked before the model is fetched ([`bloomery_gpu_gates::bind::check_seat`]).
pub(crate) fn check(
    args: &[String],
    read_levers: bool,
    from_repo: bool,
) -> Result<bloomery_gpu_gates::bind::CheckedSeat<Args>, GateError> {
    bloomery_gpu_gates::bind::check_seat(read_levers.then_some(ACTS_ON), args, |args, levers| {
        let a = parse_args(args)?;
        bloomery_gpu_gates::start::check_template(&a.template_file)?;
        a.vision.check_before_model(from_repo)?;
        ubatch_rule(a.ubatch)?;
        let kv_set = if let Some(levers) = levers {
            levers.qwen3_kv_set()
        } else {
            None
        };
        KvChoice::asked_pair(a.cache_type_k.as_deref(), a.cache_type_v.as_deref(), kv_set)?;
        if let Some(levers) = levers {
            let draft = draft_asked(levers)?;
            let feed = Feed38::of(levers)?;
            if draft == Some(DraftWord::Lookup) {
                refuse_lookup_feed(feed)?;
                if let Some(lever) = mtp_only_lever(levers) {
                    return Err(format!(
                        "{lever} is the MTP draft's; BLOOMERY_DRAFT=lookup serves the lookup draft"
                    )
                    .into());
                }
            }
            if draft == Some(DraftWord::Dspark) {
                refuse_lookup_feed(feed)?;
                if let Some(lever) = mtp_only_lever(levers) {
                    return Err(format!(
                        "{lever} is the MTP draft's; BLOOMERY_DRAFT=dspark serves a DFlash2 draft"
                    )
                    .into());
                }
            }
            if draft == Some(DraftWord::Off) {
                refuse_mtp_levers(levers, &Some(Draft38Off::Set))?;
            }
            let residency = levers.residency().filter(|&r| r != "off");
            refuse_feed(
                feed,
                (a.parallel.unwrap_or(1), draft == Some(DraftWord::Mtp)),
                residency,
            )?;
            if a.vision.mmproj()?.is_some() {
                refuse_media_feed(feed)?;
            }
            if draft == Some(DraftWord::Mtp) {
                let (slots, _) = slots_of(a.parallel, a.ctx.is_some(), DEFAULT_SLOTS)?;
                if let Some(ctx) = a.ctx {
                    check_mtp_ctx(ctx / slots, slots)?;
                }
            }
            WidthMode::of(levers.mtp_width())?;
            experts38(levers)?;
        }
        Ok(a)
    })
}

/// What `--mmproj` opened for the plans: the encoder file held against the text model's embedding
/// width, its vocabulary's image ids, the description's IMROPE sections and its PLE image token
/// (`token` the vocabulary's id to text), and seated for
/// a plan on `place` ([`vision_seat::open_seat`]); the file is `--mmproj`'s, else, where the seat
/// `takes` the `--hf` repo's projector, that one ([`vision_seat::Flags::encoder`]), and `None`
/// without either. A build without the `vision` feature, whose tower is not built, refuses
/// `--mmproj` by name.
fn vision_of(
    flags: &vision_seat::Flags,
    model_path: &Path,
    (place, takes): (Place, bool),
    spec: &ModelSpec,
    token: &dyn Fn(u32) -> Option<String>,
) -> Result<Option<vision_seat::Opened>, GateError> {
    flags.check_before_model(bloomery_gpu_gates::model_file::hf_repo().is_some())?;
    let file = flags.encoder_for(
        takes,
        model_path,
        spec.hidden as usize,
        &[vision::arch::qwen3vl::PROJECTOR_TYPE],
    )?;
    vision_seat::open_seat(
        flags,
        file.as_deref(),
        place,
        &[vision::arch::qwen3vl::PROJECTOR_TYPE],
        &vision_seat::TextFacts {
            ple: vision_seat::PleImage::of_spec(spec),
            ..vision_seat::TextFacts::of_imrope(spec)?
        },
        token,
    )
}

/// `at` seated for the plan on `place`, the placement the rule chose: where the tower sits depends
/// on the cards the plan uses ([`vision_seat::encoder_seat`]), and the placement is known only
/// after the rule asked the offer's plan, so the file is opened and held against the text model
/// first, on the flag's own placement, and seated here.
fn reseated(at: vision_seat::Opened, place: Place) -> Result<vision_seat::Opened, GateError> {
    at.reseat(place)
}

/// The elastic settle's terms, read off the plan at the open: the card's margin, and its
/// budget when `BLOOMERY_CARD_BUDGET` gave it one, so the card's free bytes past the budget
/// stay another process's. `None` when the load is not elastic.
fn elastic_terms(plan: &model::placement::Plan<'_>, on: bool) -> Option<ElasticTerms> {
    let card = plan.machine.cards.get(CARD38)?;
    on.then(|| ElasticTerms {
        margin: card.margin_bytes,
        budget: model::placement::card_budget::of(&plan.card_budget, card),
    })
}

/// What [`settle_elastic`] settles against ([`elastic_terms`]).
#[derive(Clone, Copy, Debug)]
struct ElasticTerms {
    margin: u64,
    budget: Option<u64>,
}

/// The card's free bytes now, the engine stream drained first — under a budget, the budget
/// less what the load made since its open (`card_budget::free_under` from the open reading,
/// the figure the K/V rooms keep the margin against too) when that is less. A budget with no
/// open reading is refused by name.
fn card_free(gpu: &Gpu, terms: ElasticTerms) -> Result<u64, GateError> {
    gpu.stream().synchronize()?;
    let (free, _) = gpu.mem_info()?;
    let opened = match (terms.budget, gpu.opened_free()) {
        (None, o) => o.unwrap_or(0),
        (Some(_), Some(o)) => o,
        (Some(_), None) => {
            return Err(
                "the elastic settle's card budget needs the card's free bytes at the \
                        load's open, and this device has none"
                    .into(),
            );
        }
    };
    Ok(model::placement::card_budget::free_under(
        free as u64,
        opened,
        terms.budget,
    ))
}

/// One move of a settle as its record. A settle at a quiet boundary says nothing when the card
/// is simply full enough ([`bloomery_gpu::HELD_NO_QUANTUM`], [`bloomery_gpu::HELD_NO_PAGES`]); every other hold, refusal and move
/// is printed at any site.
fn print_move(e: &bloomery_gpu::Elastic) {
    if let bloomery_gpu::Elastic::Held { site, why } = e
        && *site != "warm"
        && (why == bloomery_gpu::HELD_NO_QUANTUM || why == bloomery_gpu::HELD_NO_PAGES)
    {
        return;
    }
    super::elastic::settle(e).eprint();
}

/// The elastic settle (`bloomery_gpu::settle_to_margin`) at `site` on the reading `free`: each
/// move its `elastic` record, then `stat elastic`.
fn settle_elastic(
    body: &mut Body38,
    terms: ElasticTerms,
    site: &'static str,
    free: u64,
) -> Result<(), GateError> {
    bloomery_gpu::settle_to_margin(body, site, free, terms.margin, |e| print_move(&e))?;
    super::elastic::stat(body.elastic_stats()).eprint();
    Ok(())
}

/// The ids of the warm-up's prompt: `n` ids spread over the vocabulary's first hundred
/// thousand, so the router sees many distinct tokens and the union touches many experts.
fn warm_ids(n: usize) -> Vec<u32> {
    (0..n as u64)
        .map(|i| ((i * 7919 + 13) % WARM_VOCAB) as u32)
        .collect()
}

/// The vocabulary range the warm-up's ids are drawn from (below every Qwen3.8 vocabulary).
const WARM_VOCAB: u64 = 100_000;

/// Positions the warm-up leaves free in a slot for its step, its verify window and the slots
/// pass after the prompt.
const WARM_TAIL: usize = 16;

/// Ids the warm-up's prompt gives each slot past the first, which the slots pass steps on.
const WARM_SLOT_IDS: usize = 8;

/// The rows a slot's window verifies in one pass: the MTP draft's verify
/// rows, the lookup's [`LOOKUP_ROWS`], or `None` for a load that drafts
/// nothing (a plain step's one row).
fn window_rows(mtp: bool, lookup: bool) -> Option<usize> {
    match (mtp, lookup) {
        (true, _) => Some(<Body38 as MtpBody>::VERIFY_ROWS),
        (false, true) => Some(LOOKUP_ROWS),
        (false, false) => None,
    }
}

/// Loads the model, and the embedding model `side` names beside it, and serves until the listener
/// or the engine fails; `Ok` carries why the server ended.
pub fn run(args: &[String], side: &side_seat::Flags) -> Result<ServeError, GateError> {
    bloomery_gpu_gates::start::stage("plan");
    record::at_main_with_flags(
        "bloomery-serve-qwen38",
        record::BLOOMERY_SERVE_QWEN38,
        |flag| bloomery_gpu_gates::llama_launch::serve_option(args, flag),
    );
    let (mut a, levers) = check(
        args,
        true,
        bloomery_gpu_gates::model_file::hf_repo().is_some(),
    )?
    .run();
    model::ops::set_host_lanes(levers.host_lanes());

    super::drafted::serves_widths();
    arm_screen(levers.screen());
    // Set, the word runs as given; unset, the Qwen3.8 rule picks it once the
    // placement and the plan are known (`residency unset`).
    if let Some(word) = levers.residency() {
        record::residency_lever(ResidencyPick {
            word,
            why: ResidencyWhy::Set,
        })
        .eprint();
    }
    let set = match levers.residency() {
        Some(word) => Some((Residency::parse_asking(word)?, word)),
        None => None,
    };
    let feed = Feed38::of(&levers)?;
    // The one ubatch size the plans and the load take, each clipped to its context.
    let ubatch = ubatch_rule(a.ubatch)?
        .asked()
        .map_or(UBATCH, |ask| ask.size);
    let side = side.read()?;
    // The placement the seat runs by: the flag's word, or unset the common
    // rule's (`Place::choose`) on the census, read once — chosen below, once
    // the plan's inputs are known, the rule asking the offer's plan for its
    // tier count. The kind is read by structure — the flag's when set, and
    // unset `Bp` only where the chosen placement holds a tier card — never
    // off the chosen word, which `Place::on` spells as card names when an
    // alias lands on other devices. The draft's rule reads the placement's
    // stage alone (`place_a`), and an unset flag's offer never names the
    // gate card, so the flag's own place — `a`'s stage — stands for the
    // offer until the rule chooses.
    let census = gpu_census::census()?;
    let draft_at = a.flag.unwrap_or(Place38::A);
    let path = ref_model_path()?;
    let (mut draft_path, mut draft_from) = draft_file(levers.mtp_draft(), &path);
    // A draft path that is a directory is a checkpoint folder's MTP layer, the target's or another's.
    let draft_in_folder = draft_path.is_dir();
    let draft_looked = draft_places(&path);
    // A checkpoint folder is opened once, here: its header plans as a split's first shard
    // does, its tokenizer is the vocabulary, its MTP layer is the draft's own, and the engine
    // thread loads its parts.
    let (split, folder, folder_tok, folder_draft) = if path.is_dir() {
        let q8_dense = std::env::var("BLOOMERY_QWEN38_DENSE")
            .map(|v| !v.eq_ignore_ascii_case("bf16"))
            .unwrap_or(true);
        let f = super::qwen38_folder::open_with(&path, q8_dense)?;
        (f.header, Some(f.parts), Some(f.tokenizer), Some(f.draft))
    } else {
        let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        (split, None, None, None)
    };
    bloomery_gpu_gates::start::stage("card");
    // The stage card's first open is made before the room is read
    // (`Gpu::open_card`: its context and the bundle), so the plans' room has
    // lost its host bytes as the load's check after its open has; plan
    // (b′)'s tier card is held once chosen, below.
    let stage = draft_at.cards.on(&census)?.card_specs()?[0];
    let page = u64::try_from(Gpu::open_card(stage.name, stage.device)?.allocation_granularity()?)?;
    // The lane's rate, taken before the plan reads the room (`lane_of`).
    // `--plan` probes no lane. The hold above stays first, for a load and
    // for `--plan`.
    bloomery_gpu_gates::start::stage("lane");
    let lane = if a.plan_only {
        None
    } else {
        Some(lane_of(stage)?)
    };
    bloomery_gpu_gates::start::stage("plan");
    let mut inputs = PlanInputs::describe(&split)?;
    // The cache format, before any plan: every plan the seat asks counts its bytes.
    let kv_cache = KvChoice::choose_pair(
        a.cache_type_k.as_deref(),
        a.cache_type_v.as_deref(),
        levers.qwen3_kv_set(),
    )?;
    let kv = kv_cache.kv;
    inputs.kv = inputs.kv.with_kv(kv.pair());
    // The mixes' matrices, before any plan too: they are card bytes.
    let hc_q8 = levers.qwen38_hc_q8();
    bloomery_gpu_gates::qwen_seat::hold_bottlenecks(&mut inputs, hc_q8)?;
    // The page a host-capable room takes on the stage card, read once under
    // `BLOOMERY_KV_HOST` ([`qwen38_levers::kv_default_at`]): every plan and
    // reserve below rounds the planes at it.
    let kv_default = qwen38_levers::kv_default_at(&mut inputs, stage, &levers)?;
    // The slot count first: it shapes the draft's window condition, the
    // context choice itself, and every plan the seat asks for, each counting
    // every sequence (`Plans::slots`). A set `--ctx-size` with no
    // `--parallel` is one request's context — one slot at the whole of it
    // (`bind::slots_of`).
    // The route trace records one sequence's steps, so its default is one, and so is its
    // `--parallel auto`. Until auto's count is chosen ([`auto38`], once the placement and the
    // draft are), the seat runs its one-slot ask: one slot at `--slot-ctx`, or the default.
    let (slots, from) = match slots_of(a.parallel, a.ctx.is_some(), DEFAULT_SLOTS)? {
        _ if a.auto.is_some() && feed.traced => (1, SlotsFrom::RouteTrace),
        _ if a.auto.is_some() => (1, SlotsFrom::Auto),
        (_, SlotsFrom::Default) if feed.traced => (1, SlotsFrom::RouteTrace),
        given => given,
    };
    // The draft's one context condition (a window's positions a slot) holds
    // at any context the default rule grants, which each slot gets [`CTX`]
    // of; a set `--ctx-size` is the total the slots split. It is asked again
    // at the final context below.
    //
    // An unset draft takes the file the pick found (beside the target, the family's path) only
    // where the draft's reader takes it for this target: the shared draft of one model sits in
    // directories of another's files (the 49-block sidecar of Qwen3.8-Flash-Next beside a
    // 40-layer Qwen4-35B-A3B), and an unset draft never refuses a start. A file a lever names
    // is the user's word and its refusal ends the start at the load.
    let mut unfit =
        (draft_from.is_found() && draft_asked(&levers)?.is_none() && draft_path.is_file())
            .then(|| {
                open_draft(&draft_path, draft_from)
                    .and_then(|d| Ok(MtpInputs::read(&d, &split, &inputs, HeadSet::Full)?))
                    .err()
                    .map(|e| e.to_string())
            })
            .flatten();
    // When no explicit lever or beside sidecar matched (e.g. a Qwen4-35B-A3B GGUF
    // carrying its own built-in `blk.40.*` MTP layer without a separate sidecar,
    // or whose family fallback is Qwen3.8's 49-block sidecar), fall back to the
    // target GGUF's own in-file MTP layer if present.
    let family_unfit = matches!(draft_from, DraftFrom::Family(_))
        && (!draft_path.is_file()
            || unfit.is_some()
            || open_draft(&draft_path, draft_from)
                .and_then(|d| Ok(MtpInputs::read(&d, &split, &inputs, HeadSet::Full)?))
                .is_err());
    if levers.mtp_draft().is_none()
        && !path.is_dir()
        && family_unfit
        && model::arch::qwen35moe::mtp::has_in_file(&split, &inputs.spec)
    {
        draft_path = path.clone();
        draft_from = DraftFrom::Beside;
        unfit = draft_asked(&levers)?
            .is_none()
            .then(|| {
                MtpInputs::read(&split, &split, &inputs, HeadSet::Full)
                    .err()
                    .map(|e| e.to_string())
            })
            .flatten();
    }
    let (mtp, draft_off) = draft38(
        &levers,
        draft_at,
        (a.ctx.unwrap_or(CTX.saturating_mul(slots)), slots),
        (&draft_path, &draft_looked, unfit.as_deref()),
        &inputs,
    )?;
    // The folder's own MTP layer drafts when the draft's reader takes it, whatever head the
    // load picks below; none, or one the preparation or the reader refuses, refuses a set `mtp`
    // and turns an unset draft off before the image seat reads the draft's word, the target
    // served as stored.
    let (mtp, draft_off) = match folder_draft.as_ref().filter(|_| draft_path == path) {
        Some(layer) => folder_draft_for(
            layer,
            |d| {
                MtpInputs::read(d, &split, &inputs, HeadSet::Full)?;
                Ok(())
            },
            draft_asked(&levers)?,
            (mtp, draft_off),
        )?,
        None => (mtp, draft_off),
    };
    // The folder's own MTP layer, opened with the folder above, is the draft both threads read:
    // the folder is not opened again for it.
    let own_draft = folder_draft
        .and_then(|layer| layer.ok().flatten())
        .filter(|_| draft_path == path);
    // A draft lever set on a server that drafts nothing is refused, with
    // why — asked once the yield below has said its last word, so a draft
    // the plan turns off refuses them the same as one the rule did.
    let lookup = draft_asked(&levers)? == Some(DraftWord::Lookup);
    let dspark_cfg: Option<(PathBuf, u64)> = if draft_asked(&levers)? == Some(DraftWord::Dspark) {
        let Some(p) = refset::arch::draft::dspark_lever().map(PathBuf::from) else {
            return Err(
                "BLOOMERY_DRAFT=dspark: set BLOOMERY_DSPARK_MODEL to a DFlash2 GGUF file".into(),
            );
        };
        if !p.is_file() {
            return Err(format!(
                "BLOOMERY_DRAFT=dspark: BLOOMERY_DSPARK_MODEL={} is not a regular file",
                p.display()
            )
            .into());
        }
        let dfile = Split::open(&p).map_err(|e| format!("open {}: {e}", p.display()))?;
        let dhp = model::arch::dflash2::Hparams::read(&dfile)
            .map_err(|e| format!("{}: {e}", p.display()))?;
        model::arch::dflash2::check(&dfile, &dhp).map_err(|e| format!("{}: {e}", p.display()))?;
        let mut reserve = dflash2_open::reserve(&dfile, &dhp, path.is_dir())?;
        if !path.is_dir() {
            reserve += dflash2_open::own_head_bytes(&split, &dhp)?;
        }
        Some((p, reserve))
    } else {
        None
    };
    let dspark_reserve = dspark_cfg.as_ref().map(|(_, r)| *r);
    let dspark_path = dspark_cfg.map(|(p, _)| p);
    let dspark = dspark_path.is_some();
    let width = WidthMode::of(levers.mtp_width())?;
    let experts = experts38(&levers)?;
    let plan_levers = PlanLevers::from_levers_with(&levers, kv_default)?;
    bloomery_gpu_gates::start::stage("tokenizer");
    let tok = match folder_tok {
        Some(tok) => tok,
        None => Tokenizer::from_gguf(&path)?,
    };
    bloomery_gpu_gates::start::stage("plan");
    // `--mmproj`'s encoder file, held against the text model and the vocabulary before anything
    // is planned. The `--hf` repo's projector is taken only where the load can serve images and
    // keep what it runs without them: the draft rule's first word is off and the prompt is not
    // fed a step an id: the projector's cost is read of the plan without the draft
    // ([`vision_seat::kept`]).
    let token = |id: u32| tok.text(id).map(str::to_owned);
    let vision = vision_of(
        &a.vision,
        &path,
        (draft_at.cards, !mtp && !feed.stepped()),
        &inputs.spec,
        &token,
    )?;
    if vision.is_some() {
        refuse_media_feed(feed)?;
    }
    let ChatSurface { template, name, .. } = ChatSurface::read(
        &path,
        split.value("tokenizer.chat_template"),
        split.value("general.name"),
        a.template_file.path(),
        "qwen3.8",
    )?;
    bloomery_gpu_gates::start::stage("tokenizer");
    let vocab = Arc::new(Vocab::new(tok)?.with_chat_template(&template)?);
    bloomery_gpu_gates::start::stage("plan");

    // The plan record, and `/props` from the same plan the load runs by:
    // under the draft `plan_mtp_with`'s, its draft's card bytes (granules,
    // store, row map) and its program's arena the card's `draft` class.
    let model = model_props(&split, &inputs.model);
    let shard_paths: Vec<PathBuf> = (0..split.shard_count())
        .filter_map(|i| split.shard_path(i).map(Path::to_path_buf))
        .collect();
    // The head is picked once, here; the load prints the pick.
    let head = match mtp {
        false => None,
        true => Some(head_rows_of(
            levers.mtp_head_rows(),
            &split,
            inputs.spec.vocab,
        )?),
    };
    let mut mtp_inputs = match &head {
        None => None,
        Some(h) => {
            let opened;
            let draft = match &own_draft {
                Some(d) => d,
                None => {
                    opened = open_draft(&draft_path, draft_from)?;
                    &opened
                }
            };
            Some(MtpInputs::read(draft, &split, &inputs, h.rows.clone())?)
        }
    };
    // The folder's header goes to the engine thread with its parts; a split's is reopened there.
    let folder = folder.map(|parts| parts(split));
    if from == SlotsFrom::Ctx {
        eprintln!(
            "{}",
            bloomery_gpu_gates::bind::one_request_line(
                a.ctx.unwrap_or_default(),
                bloomery_gpu_gates::start::slot_ctx_noted()
            )
        );
    }
    // The common rule's choice (the comment at the draft's rule above): the
    // plan of the offer at the seat's own terms — the draft the flag's stage
    // resolved, the slots, the asked-or-default context, which the context
    // choice below asks again at the chosen placement — names the tier count
    // the rule holds against its break-even; a refused plan of the offer
    // runs `a`, the refusal named on stderr, and an unset flag never refuses
    // a load that `--place a` serves.
    let chosen = q38place::choose(a.flag.map(|p| p.cards), &census, |offer| {
        let seat = side
            .as_ref()
            .map(|s| vision_seat::encoder_seat(offer, s.bytes))
            .transpose()?;
        q38place::tier_experts(
            &inputs,
            offer,
            (
                u64::try_from(a.ctx.unwrap_or(CTX))?,
                u64::try_from(ubatch.min(a.ctx.unwrap_or(CTX)))?,
            ),
            experts,
            &plan_levers,
            mtp_inputs.as_ref(),
            q38place::Residents {
                page,
                seqs: seqs38(&inputs, slots),
                held: Beside {
                    image: None,
                    embedding: seat.as_ref().and_then(|s| s.reserve),
                },
            },
        )
    })?;
    chosen.record().eprint();
    // The side model's seat before the plans, each of which holds its bytes when it sits on the
    // stage card.
    let side_seat = side.as_ref().map(|s| s.seat(chosen.place)).transpose()?;
    // The encoder on the placement the rule chose: images never move the placement, which is the
    // one the same run without them takes.
    let vision = vision.map(|v| reseated(v, chosen.place)).transpose()?;
    a.place = Place38 {
        page,
        kind: match a.flag {
            Some(f) => f.kind,
            None if chosen.place.tier_cards().is_empty() => Kind38::A,
            None => Kind38::Bp,
        },
        cards: chosen.place,
        embedding: side_seat.as_ref().and_then(|s| s.reserve),
        image: None,
        dspark: dspark_reserve,
        media: false,
        reads: 0,
        stream: 0,
        pass: levers.pass_weights(),
    };
    // What the load captures past its card reading, ruled once the placement's kind is: every
    // plan below derives its graphs term from its own slots and draft, and the open captures by
    // the same rule (`SeatArgs::captures`).
    inputs.captures = Some(qwen38_captures::capture_rule38(
        !a.place.tiered(),
        lookup.then_some(LOOKUP_ROWS),
    ));
    // A load whose prompt calls stream pins the lane's staging for its life: every machine below
    // reserves it, so the NVMe expert tier's split leaves it room and the need counts it pinned,
    // unless its plan holds every expert on the card ([`Place38::machine_read`]). A residency
    // `off` before the plan (set, or unset under the route trace or the step feed) starts no
    // stream.
    if plans_ring(
        levers.xstream(),
        a.place.stage38(),
        residency38_off(levers.residency(), feed.residency_at(a.place)),
    ) {
        a.place.stream = inputs.stream_slot(experts)?;
    }
    // A folder's load reads its card's parts before its host set: every machine below reserves
    // the least of those reads, read from the plans at the least context a seat asks with and
    // without the draft (the most card tensors either holds), so the NVMe expert tier's split
    // leaves them room and the load holds the plan's need. A plan the floor cannot make reads
    // nothing here; the choices below refuse it by name.
    if let Some(folder) = &folder {
        let mut reads = 0;
        for mtp in [None, mtp_inputs.as_ref()] {
            let least = workstation::least_part_reads(|ctx| {
                let on = (experts, &plan_levers, mtp, slots);
                let read = a.place.machine_read(&inputs, (ctx, ctx), on, |plan| {
                    folder.least_reads(plan, CARD38)
                });
                read.ok().map(|(_, least)| least)
            })?;
            reads = reads.max(least.unwrap_or(0));
        }
        a.place.reads = reads;
    }
    // What a default context leaves the unset residency, decided once for every plan below.
    let floor = default_floor(a.place, feed, experts, set);
    // Plan (b′)'s tier cards of this process held too, and the room read again:
    // every plan below and the engine thread's take it. A tier on a node of
    // its own is that node's to open, its host bytes the node's.
    let tiers = a.place.cards.tier_specs_here()?;
    if !tiers.is_empty() {
        for t in &tiers {
            Gpu::hold_card(t.name, t.device)?;
        }
        inputs.room = host_available_read()?;
    }
    // A projector the `--hf` repo picked stays only where the load gives the text model the same
    // experts and context with its reserve as without ([`vision_seat::kept`]); that load's draft
    // is off, which the projector's pick required. `--mmproj`'s file is never dropped.
    let vision = vision_seat::kept(vision, &a.vision, |v| {
        let (media, image) = vision_seat::images_of(v);
        let place = Place38 {
            image,
            media,
            ..a.place
        };
        let plans = Plans {
            inputs: &inputs,
            place,
            experts,
            levers: &plan_levers,
            mtp: None,
            slots,
            feed,
            ubatch,
            folder: folder.as_ref(),
            floor,
        };
        let ctx = ctx38(&plans, a.ctx)?.ctx;
        let at = u64::try_from(ctx)?;
        let ub = u64::try_from(ubatch.min(ctx))?;
        let machine = place.machine(&inputs, (at, ub), experts, &plan_levers, None, slots)?;
        let plan = inputs.plan_with_slots(&machine, (at, ub), &plan_levers, experts, slots)?;
        Ok(vision_seat::Cost::of(&plan, at))
    })?;
    let (media, image) = vision_seat::images_of(vision.as_ref());
    a.place = Place38 {
        image,
        media,
        ..a.place
    };
    // The paged tier's rule (`bloomery_levers::paged_columns`, the module
    // doc), asked once of the plan the flags name: a set context's slot is
    // known before any choice, so its plain plan's arena decides ahead of the
    // drafted plan; the default's is asked below, of the plan its choice and
    // the draft's yield chose. Under the rule the plan serves the asked
    // count, a set draft, and an unset one off.
    let paged_at = |arena: u64, mtp: bool| bloomery_levers::PagedAt {
        arena,
        draft: mtp,
        draft_set: levers.draft().is_some(),
    };
    let paged = |arena: u64, mtp: bool| bloomery_levers::paged_columns(&paged_at(arena, mtp));
    // The draft a reduced load runs ([`bloomery_levers::paged_draft`]): a set
    // one runs, and an unset one the plan would draft — or that only its
    // yield to the context turned off on the plan this load abandons — goes
    // off naming the paged rule, at either point. The asked count stays.
    let reduced = |arena: u64, slots: usize, mtp: bool, draft_off: Option<Draft38Off>| {
        let at = paged_at(arena, mtp);
        let asked_on = at.asked_draft(draft_off.as_ref());
        let (drafts, draft_off) = bloomery_levers::paged_draft(&at, draft_off);
        eprintln!(
            "paged rule=reduced arena={arena} asked_slots={slots} asked_draft={} \
             slots={slots} draft={} (the plan pages host experts through the NVMe tier's RAM \
             arena; the asked count is served, and an unset draft goes off)",
            if asked_on { "on" } else { "off" },
            if drafts { "on" } else { "off" },
        );
        (drafts, draft_off)
    };
    let early = match a.ctx.map(|c| c / slots) {
        Some(ctx) if ctx > 0 && (slots > 1 || mtp) => {
            let plain = Plans {
                inputs: &inputs,
                place: a.place,
                experts,
                levers: &plan_levers,
                mtp: None,
                slots,
                feed,
                ubatch,
                folder: folder.as_ref(),
                floor,
            };
            if plain.holds(ctx).is_ok() {
                plain.host(ctx, set)?.2
            } else {
                0
            }
        }
        _ => 0,
    };
    let (mtp, head, draft_off) = match paged(early, mtp) {
        Paged::AsAsked => (mtp, head, draft_off),
        Paged::Reduced => {
            let (drafts, draft_off) = reduced(early, slots, mtp, draft_off);
            if !drafts {
                mtp_inputs = None;
            }
            (drafts, if drafts { head } else { None }, draft_off)
        }
    };
    let slots = match a.auto.filter(|_| from == SlotsFrom::Auto) {
        None => slots,
        Some(auto) => {
            let one = Plans {
                inputs: &inputs,
                place: a.place,
                experts,
                levers: &plan_levers,
                mtp: mtp_inputs.as_ref(),
                slots,
                feed,
                ubatch,
                folder: folder.as_ref(),
                floor,
            };
            let (n, total) = auto38(&one, auto.slot_ctx)?;
            a.ctx = total;
            n
        }
    };
    let drafted = Plans {
        inputs: &inputs,
        place: a.place,
        experts,
        levers: &plan_levers,
        mtp: mtp_inputs.as_ref(),
        slots,
        feed,
        ubatch,
        folder: folder.as_ref(),
        floor,
    };
    // The unset draft's yield to the context (the module doc,
    // `generate::draft_yield`): one `draft yield` record names both contexts.
    // A set `--ctx-size` asks too; `BLOOMERY_DRAFT` never does.
    let asks_yield = mtp && draft_off.is_none() && levers.draft().is_none();
    let plain_plans = Plans {
        mtp: None,
        ..drafted
    };
    let chosen_draft = draft_yield::<PlaceError, _, _>(
        asks_yield,
        ctx38(&drafted, a.ctx),
        |r| matches!(r.rule, Rule::Fitted { .. }).then_some(r.ctx),
        || {
            let plain = ctx38(&plain_plans, a.ctx)?;
            let bytes = mtp_inputs
                .as_ref()
                .expect("a drafted choice held the draft")
                .card_bytes_of(u64::try_from(plain.ctx)?, slots)?;
            let ctx = plain.ctx;
            Ok((plain, ctx, bytes))
        },
    )?;
    let (plans, mut rule, mtp, head, draft_off) = match chosen_draft {
        DraftYield::Keep(r) => (drafted, r, mtp, head, draft_off),
        DraftYield::Yield(plain, y) => {
            record::draft_yield(&y).eprint();
            (plain_plans, plain, false, None, Some(Draft38Off::Yield(y)))
        }
    };
    let host = plans.host(rule.ctx, set)?;
    let (mtp, head, draft_off, host) = match paged(host.2, mtp) {
        Paged::AsAsked => {
            if host.2 > 0 && slots > 1 {
                eprintln!(
                    "paged rule=served arena={} asked_slots={slots} slots={slots} (the plan \
                     pages host experts through the NVMe tier's RAM arena; a set count is \
                     served as one pass over it)",
                    host.2
                );
            }
            (mtp, head, draft_off, host)
        }
        Paged::Reduced => {
            let (drafts, draft_off) = reduced(host.2, slots, mtp, draft_off);
            let one = Plans {
                mtp: if drafts { plans.mtp } else { None },
                ..plans
            };
            rule = ctx38(&one, a.ctx)?;
            let host = one.host(rule.ctx, set)?;
            (drafts, if drafts { head } else { None }, draft_off, host)
        }
    };
    refuse_mtp_levers(&levers, &draft_off)?;
    // The dense arm of the short walks, by the draft the load ends with, said here so `--plan`
    // says it too. A folder's dense sites are made Q8_0 at the load, which the arm was not
    // measured on.
    let trunk = (inputs.spec.layers.len(), inputs.spec.hidden as usize);
    let dense_bf16 = levers.qwen38_narrow_bf16(trunk, folder.is_none() && dspark_path.is_some());
    eprintln!(
        "dense arm={} draft={} trunk={}x{}",
        if dense_bf16 { "bf16" } else { "f32" },
        match (mtp, dspark_path.is_some(), lookup) {
            (true, _, _) => "mtp",
            (_, true, _) => "dflash2",
            (_, _, true) => "lookup",
            _ => "off",
        },
        trunk.0,
        trunk.1,
    );
    let residency_word = set.filter(|&(r, _)| r != Residency::Off).map(|(_, w)| w);
    if lookup {
        refuse_lookup_feed(feed)?;
    }
    if dspark_path.is_some() {
        refuse_lookup_feed(feed)?;
        if slots > 1 {
            return Err("BLOOMERY_DRAFT=dspark serves one slot (--parallel 1)".into());
        }
    }
    refuse_feed(feed, (slots, mtp), residency_word)?;
    // The prompt cache's budget, read from the host need at the chosen
    // context on one reading of the host's available bytes.
    let reading = host_available_read()?;
    let entry = seq38_state(&inputs, 1, mtp);
    let cache_of = |(need, pool, arena, checkpoints, paged): (u64, u64, u64, u64, u64)| {
        CacheRam::at(
            a.cache_ram,
            reading.clone(),
            need,
            pool,
            (arena, paged),
            checkpoints,
        )
        .map(|c| c.holding(entry))
    };
    let first = cache_of(host)?;
    // The context comes first: the cache holds the sessions its budget
    // takes at it, and says so when that is not even one.
    let state = seq38_state(&inputs, rule.ctx, mtp);
    let cache = if first.ram == 0 || state <= first.ram {
        first
    } else {
        first.short_of(rule.ctx, state)
    };
    // A draft the yield or the paged rule turned off plans nothing more.
    if !mtp {
        mtp_inputs = None;
    }
    eprintln!("{}", rule.line);
    if let Some(unmet) = &rule.unmet {
        eprintln!("{unmet}");
    }
    eprint_noted(&cache.line());
    // The rounds of several slots, decided once (the open takes it through
    // `SeatArgs`) by what the body runs: one pass of the busy rows, a slot
    // at a time beside an expert tier card ([`Place38::tiered`]), the
    // draft's windows of its verify rows.
    let pass = Pass::of_body::<Body38>(slots, !a.place.tiered(), window_rows(mtp, lookup));
    // The slots the seat serves ([`Session::add_slots`]): the flag's, or
    // one — one drafted pass a slot a round, nothing parked.
    parallel_line(slots, rule.ctx, from, pass);
    if mtp {
        let be = break_even_of(a.place);
        eprintln!(
            "draft keep place={} break_even={} reply={NOMINAL_REPLY} per_reply_token={} (the \
             kept prefix below which a request that would leave the MTP draft off resets; \
             https://github.com/midagedev/rig-log/blob/main/docs/bloomery/plan.md, Qwen3.8 serve)",
            a.place.name(),
            be.at(NOMINAL_REPLY),
            be.per_token
        );
    }
    let (ctx, ctx_rule) = (rule.ctx, rule.rule);
    // A drafted load's window checked at the context the rule chose — the
    // unset draft's own condition at the default's, the set draft's at any;
    // a draft the yield turned off needs no window (the plain rule's context
    // is the larger one it fell to).
    if mtp {
        check_mtp_ctx(ctx, slots)?;
    }

    let ub = ubatch.min(ctx);
    let machine = a.place.machine(
        &inputs,
        (u64::try_from(ctx)?, u64::try_from(ub)?),
        experts,
        &plan_levers,
        mtp_inputs.as_ref(),
        slots,
    )?;
    check_reserve(&machine, slots, {
        let (gdn, qsa) = layer_counts(&inputs);
        checkpoint_budget38(gdn, qsa, u64::try_from(ctx)?)?
    })?;
    let (plan, draft_bytes, store) = match &mtp_inputs {
        None => (
            inputs.plan_with_slots(
                &machine,
                (u64::try_from(ctx)?, u64::try_from(ubatch.min(ctx))?),
                &plan_levers,
                experts,
                slots,
            )?,
            0,
            None,
        ),
        Some(mi) => {
            let with = inputs.plan_mtp_with_slots(
                &machine,
                (u64::try_from(ctx)?, u64::try_from(ubatch.min(ctx))?),
                &plan_levers,
                mi,
                experts,
                slots,
            )?;
            let bytes = with.draft_card_bytes() + with.arena_bytes;
            (with.plan, bytes, Some((with.store, with.store_why)))
        }
    };
    // The plan's terms of where the default f16 cache leaves the card; the open reads the
    // loaded card's free bytes against them and prints the hint ([`kv_spill38`]).
    let kv_spill = inputs.kv_spill_terms(
        &plan,
        (u64::try_from(ctx)?, u64::try_from(slots)?),
        kv_format_set(kv_cache),
    )?;
    // PIN(2026-10-23): the planner's slot-aware arena floor replaces the one-column
    // refusal; a paged pass reads every slot's experts through the same arena.
    let line = Record::new(&record::PLAN38)
        .w("place", a.place.name())
        .w("card", machine.cards[0].name.as_str())
        .w("experts", experts_name(experts))
        .u("ctx_max", plan.ctx_max);
    // The spread's floor, only where the lever moved it below the context;
    // the planes' backing the load's stores take.
    let line = match plan.kv_floor {
        Some(floor) => line.u("kv_floor", floor),
        None => line,
    };
    let line = line.w("kv_host", plan.kv_host.name());
    let line = record::with_grow_parts(line, &plan.host.grow);
    let line = line
        .u("host_experts", plan.host.experts)
        .u("card_experts", plan.cards[0].experts);
    let line = match (machine.tiers.first(), plan.tier_n_l.first()) {
        (Some(t), Some(n)) => line
            .w("tier", t.name.as_str())
            .u("tier_experts", n.iter().sum::<u64>()),
        _ => line,
    };
    let line = match machine.cards.first().and_then(|c| c.free_bytes) {
        Some(free) => line.u("card_free", free),
        None => line,
    };
    let line = record::with_room(line, plan.host.room.as_ref());
    let line = match store {
        Some((rows, why)) => line
            .u("mtp_rows", rows.rows())
            .w("mtp_rows_why", why.word()),
        None => line,
    };
    let line = line
        .csv("devices", record::plan_devices(&machine))
        .w("cuda_order", record::cuda_order());
    record::with_requantized(line, plan.model).eprint();
    for line in record::host_only(
        plan.model,
        matches!(experts, Experts::Card).then(|| {
            model::placement::accepts::routed_rule(model::arch::qwen35moe::place::PROGRAM)
        }),
    )? {
        line.eprint();
    }
    // The host room's paged experts, once: a plan with no NVMe tier arena prints no
    // `nvtier` record at load, and its pages come and go with the free memory.
    if let Some(line) = record::paged_experts(&plan) {
        line.eprint();
    }
    // The encoder's seat and the reserve it takes on the stage card, with the plan.
    vision_seat::print_seat(vision.as_ref());
    let (residency, pool) = residency38_at(&plan, (a.place, feed), set)?;
    let plan_levers = PlanLevers {
        kv_host: kv_host_on(&levers, &plan, residency != Residency::Off),
        ..plan_levers
    };
    let giveback = match a.cache.giveback() {
        serve::cachepolicy::Giveback::Off => bloomery_gpu::KvGiveback::Off,
        serve::cachepolicy::Giveback::Reset => {
            if plan.kv_floor.is_none() || residency == Residency::Off {
                return Err(format!(
                    "--kv-giveback reset: the qwen38 seat gives card experts back only on a \
                     placed load whose residency machine runs and that plans its experts at a \
                     K/V floor (kv_floor={:?}, residency={residency:?})",
                    plan.kv_floor
                )
                .into());
            }
            bloomery_gpu::KvGiveback::Reset
        }
    };
    need::print(
        &plan,
        churn_bytes(&plan, CARD38, (residency, pool))?,
        cache.ram,
        true,
    )?;
    if a.plan_only {
        // The records before the load are out; nothing was loaded and the
        // route trace's directory is not made.
        bloomery_gpu_gates::start::plan_exit();
    }
    bloomery_gpu_gates::start::plan_made()?;
    // Made last among the refusals, so a load that stops before the engine
    // leaves no directory behind.
    let trace = levers
        .route_trace()
        .map(|dir| {
            let build = format!("bloomery-serve-qwen38 {}", serve::VERSION);
            let run = TraceRun {
                model: &path,
                build: &build,
                place: a.place.name(),
                experts,
                prefill: feed.prompt,
                chunk: None,
            };
            route_trace38::create(dir, &inputs, &run)
        })
        .transpose()?;
    // What this seat's cache files belong to (`state_format`: the byte form's tag and format number,
    // body38.rs STATE_TAG and STATE_FORMAT; the engine's head check is the authority on the bytes).
    let identity = cache_identity(
        "qwen38",
        &shard_paths,
        &model,
        (inputs.spec.vocab as u64, ctx as u64),
        bloomery_gpu::arch::qwen3moe::STATE_FORM,
    )?;
    // A state another word's prompts wrote is another model's: a load that asks for the file's values never continues a
    // rounded one. The file's values add no word, as the files of a load with no such matrix.
    let stage = machine.cards.first().ok_or("a plan with no stage card")?;
    let identity = match inputs.prompt_twin_held(stage, u64::try_from(ub)?)?.0 {
        PassWeights::File => identity,
        word => identity.with_config(&format!("pass_weights={}", word.as_str())),
    };
    let props = EngineProps {
        cache_identity: Some(identity),
        model: Some(model),
        placement: placement_of("bloomery-serve-qwen38", &machine, &plan),
        ctx_verified: Some(VERIFIED_POSITIONS),
        ..EngineProps::default()
    };

    let off_why = draft_off.clone();
    let open = SeatArgs {
        kv,
        kv_host_page: inputs.kv_host_page,
        captures: inputs.captures,
        hc_q8,
        place: a.place,
        lane: lane.expect("a serving run probed the lane before the plan"),
        ctx,
        ubatch,
        slots,
        pass,
        experts,
        plan_levers,
        room: inputs.room.clone(),
        plan: PlanKey::of(&plan)?,
        host: levers.host(),
        pin_main: levers.pin_main(),
        path: path.clone(),
        folder,
        mtp,
        lookup,
        dspark: dspark_path,
        dspark_reserve: dspark_reserve.unwrap_or(0),
        head,
        own_draft,
        draft_path,
        draft_from,
        draft_bytes,
        draft_off,
        residency,
        pool,
        feed: feed.prompt,
        trace,
        xstream: levers.xstream(),
        bulk: levers.bulk_prompt(),
        bulk_rows: [levers.bulk_walk(), levers.bulk_route()],
        stats: levers.step_stats(),
        width,
        cache_ram: cache.ram,
        vision,
        autotune: a.autotune.unwrap_or(levers.autotune()),
        elastic: levers.elastic(),
        draft_store_cap: levers.draft_store_cap(),
        dense_bf16,
        dials: RouteDials::from_levers(&levers),
        kv_spill,
        giveback,
    };
    bloomery_gpu_gates::start::stage("open");
    let engine = SeatEngine::spawn(
        move || Q38::open(open),
        ctx,
        vocab,
        machine.cards[0].name.clone(),
        props,
        cache.ram,
    )?;
    bloomery_gpu_gates::start::stage("bind");
    let side = side_seat::Side::start(side.zip(side_seat))?;

    // The seat's resident slots are the server's, one sequence each: the
    // server selects and steps them together (the engine declares its
    // per-slot draft), no turns and no park.
    let cache_ttl = a.cache_ttl();
    let cache_keep = a.cache_keep();
    let server = bind_server(
        engine,
        Listen {
            host: &a.host,
            port: a.port,
            alias: a.alias.unwrap_or(name),
            path: &path,
            template,
            preparation: None,
            slot_save_path: a.slot_save_path,
            api_keys: a.api_keys,
            parallel: slots,
            queue_depth: a.queue_depth,
            schema_jump: levers.schema_jump(),
            prompt_yield: levers.prompt_yield(),
            side,
            script_filter: a.script_filter,
            cache_ttl,
            cache_keep,
        },
    )?;
    setup38(
        (mtp, lookup, dspark, draft_in_folder),
        off_why.as_ref(),
        (slots, ctx, ctx_rule),
        kv_cache,
    )
    .eprint();
    Record::new(&record::LISTENING38)
        .w("place", a.place.name())
        .u("ctx", ctx)
        .u("slots", slots)
        .u("slot_ctx", ctx)
        .w("addr", server.local_addr()?)
        .eprint();
    Ok(server.run())
}

/// The `setup` record of a server that drafts by `mtp` (its layer a checkpoint folder's when
/// `in_folder`, else a draft file's), `lookup` or `dspark` (a DFlash2 file,
/// `BLOOMERY_DSPARK_MODEL`), or drafts nothing for the reason `off`, with
/// `slots` resident sequences of `ctx` positions set by `rule` and its KV cache as `cache`
/// chose it: the choices, why the draft is off where a rule turned it off, and the settings
/// that change them.
pub fn setup38(
    (mtp, lookup, dspark, in_folder): (bool, bool, bool, bool),
    off: Option<&Draft38Off>,
    (slots, ctx, rule): (usize, usize, Rule),
    cache: KvChoice,
) -> Record {
    let r = Record::new(&record::SETUP38);
    let (r, draft) = match (mtp, lookup) {
        (true, _) => (
            r.w("draft", "mtp")
                .w("draft_from", if in_folder { "folder" } else { "file" }),
            "BLOOMERY_DRAFT=off serves without the draft, BLOOMERY_MTP_DRAFT=FILE drafts from a \
             draft file",
        ),
        (false, true) => (
            r.w("draft", "lookup"),
            "BLOOMERY_DRAFT=mtp drafts with the MTP layer",
        ),
        (false, false) if dspark => (
            r.w("draft", "dspark").w("draft_from", "file"),
            "BLOOMERY_DRAFT=off serves without the draft, BLOOMERY_DRAFT=mtp drafts with the MTP \
             layer",
        ),
        (false, false) => (
            r.w("draft", "off"),
            "BLOOMERY_DRAFT=mtp drafts with the MTP layer",
        ),
    };
    let draft = match off.filter(|_| !mtp && !lookup && !dspark) {
        // These reasons name their own setting, or a set draft is refused beside them.
        Some(
            why @ (Draft38Off::Paged { .. }
            | Draft38Off::Folder
            | Draft38Off::FolderMtp { .. }
            | Draft38Off::Mismatch { .. }),
        ) => format!("the draft is off, {why}"),
        Some(why) => format!("the draft is off, {why}; {draft}"),
        None => draft.to_string(),
    };
    r.u("slots", slots)
        .u("ctx", ctx)
        .w("ctx_rule", rule.word())
        .w("cache", cache.kv.label())
        .w("cache_from", cache.from.word())
        .w(
            "change",
            format!(
                "{draft}; --parallel N sets the slots, --ctx-size N their context and \
                 --cache-type-k/-ctk and --cache-type-v/-ctv the KV cache"
            ),
        )
}

/// Whether the user set the cache format (`--cache-type-k` or `BLOOMERY_QWEN3_KV`): their word,
/// which no hint about it overrules. Only the f16 default is hinted about.
pub fn kv_format_set(cache: KvChoice) -> bool {
    cache.from != KvFrom::Default
}

/// The `kv spill` record of a slot whose default f16 cache spills to the host inside its context
/// (`spill`, from [`KvSpillTerms::hint`] on a card with `card_free` bytes free after the load, of
/// which the draft's stores may still take `draft_grow`, and with the `experts_give` the residency
/// machine gives up for the planes, `None` under a word that takes none): the positions of a slot
/// the card holds
/// before the first host page, the host bytes at the context, whether q8_0 keeps the slot whole
/// or where it stops, and in plain words what that means. `beside` is what the card holds of f16
/// once a prompt has the copy it reads host K/V from ([`kv_stage38`]), whose bytes the planes give
/// up: the host bytes are its, and the sentence names its positions; `None` on a load with no
/// copy. A prompt's buffers a run makes on its first request are not in the reading, so the card
/// holds a little less.
pub fn kv_spill38(
    spill: &KvSpill,
    beside: Option<&KvOnCard>,
    (card_free, draft_grow): (u64, u64),
    experts_give: Option<u64>,
) -> Record {
    let q8 = if spill.q8.holds(spill.ctx) {
        "fits".to_owned()
    } else {
        format!("spills at {}", spill.q8.positions)
    };
    let keeps = if spill.q8.holds(spill.ctx) {
        format!("all {} positions of a slot", spill.ctx)
    } else {
        format!("{} positions of a slot", spill.q8.positions)
    };
    let reads = match beside {
        Some(card) => format!(
            "the decode reads them there and a long prompt through a card copy, beside which the card \
             holds about {} positions",
            card.positions
        ),
        None => "the prompt and the decode read them there".to_owned(),
    };
    let r = Record::new(&record::KV_SPILL38)
        .w("cache", KvQ8::F16.name())
        .u("slot_ctx", spill.ctx)
        .u("card_free", card_free)
        .u("draft_grow", draft_grow);
    let r = match experts_give {
        Some(bytes) => r.u("experts_give", bytes),
        None => r,
    };
    r.u("on_card_positions", spill.f16.positions)
        .u("host_bytes_at_ctx", beside.unwrap_or(&spill.f16).host_bytes)
        .w("q8_0", q8)
        .w(
            "hint",
            format!(
                "past about {} positions of a slot K/V pages go to the host: {reads}; --cache-type-k \
                 q8_0 keeps {keeps} on the card, at a small cost in shallow prompt speed and with \
                 output that differs from f16's",
                spill.f16.positions
            ),
        )
}

/// The `kv stage` record of a load whose prompts read host K/V from a card copy: its bytes, and
/// when it takes them.
fn kv_stage38(stage: &KvStage38) -> Record {
    Record::new(&record::KV_STAGE38)
        .u("layer_bytes", stage.whole)
        .w(
            "policy",
            "a prompt with K/V on the host reads it a layer at a time from a card copy; the copy \
             takes layer_bytes of the K/V's own share of the card, whose last pages go to the host \
             for it, at the first such prompt long enough to pay for that, and gives them back at the \
             reset that leaves no slot K/V on the host; a prompt of whole layers (bulk_prompt=on) has \
             the copy in room the card's experts lend it for the call; a shorter prompt, and one with \
             no room for the copy on the card, reads the host in place",
        )
}

/// The terms of a plan that the seat's records and rules read: the stage
/// card's experts a layer and in all, the host leg's experts, the routed
/// bytes it holds resident and on the NVMe tier, that tier's RAM arena (the
/// paged rule's term), the tables the host holds and the experts the
/// tier cards hold. The main thread records them from the plan it ruled by;
/// the engine thread holds the plan it loads by to them ([`Q38::open`]).
#[derive(Clone, Debug)]
struct PlanKey {
    n_l: Vec<u64>,
    card_experts: u64,
    tier_experts: u64,
    host_experts: u64,
    host_expert_bytes: u64,
    host_table_bytes: u64,
    nvme_expert_bytes: u64,
    nvme_arena_bytes: u64,
}

impl PlanKey {
    /// `plan`'s terms.
    fn of(plan: &Plan<'_>) -> Result<PlanKey, GateError> {
        Ok(PlanKey {
            n_l: plan.n_l.clone(),
            card_experts: plan.cards.first().ok_or("a plan with no card")?.experts,
            tier_experts: plan.tier_n_l.iter().flatten().sum(),
            host_experts: plan.host.experts,
            host_expert_bytes: plan.host.expert_bytes,
            host_table_bytes: plan.host.table_bytes,
            nvme_expert_bytes: plan.host.nvme_expert_bytes,
            nvme_arena_bytes: plan.host.nvme_arena_bytes,
        })
    }

    /// Every term by name, in the order [`PlanKey::hold`] reads them.
    fn terms(&self) -> [(&'static str, String); 8] {
        [
            ("n_l", format!("{:?}", self.n_l)),
            ("cards[0].experts", self.card_experts.to_string()),
            ("tiers.experts", self.tier_experts.to_string()),
            ("host.experts", self.host_experts.to_string()),
            ("host.expert_bytes", self.host_expert_bytes.to_string()),
            ("host.table_bytes", self.host_table_bytes.to_string()),
            ("host.nvme_expert_bytes", self.nvme_expert_bytes.to_string()),
            ("host.nvme_arena_bytes", self.nvme_arena_bytes.to_string()),
        ]
    }

    /// `Ok` when `engine`, the plan the load runs by, has every term of
    /// this one; else the first term that differs, named with both values.
    fn hold(&self, engine: &PlanKey) -> Result<(), GateError> {
        for ((name, seat), (_, load)) in self.terms().into_iter().zip(engine.terms()) {
            if seat != load {
                return Err(format!(
                    "the engine's plan differs from the plan the seat recorded: {name} {seat} \
                     vs {load}"
                )
                .into());
            }
        }
        Ok(())
    }
}

/// What the engine thread opens the seat with.
struct SeatArgs {
    place: Place38,
    /// The lane's rate probed before the plans, and the card it ran on:
    /// the `lane` line beside the `load` line.
    lane: Lane,
    /// A slot's context: the stores' rows one sequence serves.
    ctx: usize,
    /// The ubatch size the seat read, which the load clips to `ctx` as the
    /// plans did.
    ubatch: usize,
    /// The resident sequences the plan counted and the load makes
    /// ([`Session::add_slots`] after the captures).
    slots: usize,
    /// The shape of a round of several slots, which the `parallel` line
    /// named and the open runs.
    pass: Pass,
    experts: Experts,
    plan_levers: PlanLevers,
    /// The host's room and its reading as the main thread's plans took them
    /// (`PlanInputs::room`): the engine thread plans from it, not from a
    /// reading of its own.
    room: (u64, HostRead),
    /// The KV cache's format the main thread's plans counted ([`KvChoice::choose`]).
    kv: KvQ8,
    /// The page a host-capable room takes, read under `BLOOMERY_KV_HOST`
    /// ([`PlanInputs::kv_host_page`]): the engine thread plans from it, as
    /// the main thread's plans did.
    kv_host_page: Option<u64>,
    /// The rule of what the load captures past its card reading
    /// ([`qwen38_captures::capture_rule38`]): the engine thread plans its
    /// graphs by it, as the main thread's plans did, and the open captures by
    /// it.
    captures: Option<CaptureRule>,
    /// `BLOOMERY_QWEN38_HC=q8_0`: the engine thread's plan and load hold the mixes' bf16 matrices in
    /// Q8_0 planes, as the main thread's plans did.
    hc_q8: bool,
    /// The plan the main thread's rules and records read, which the load's
    /// plan is held to.
    plan: PlanKey,
    host: bloomery_levers::HostCfg,
    pin_main: bool,
    path: PathBuf,
    /// The checkpoint folder at `path`, opened by the main thread; `None` for a split, which
    /// the open reads from `path`.
    folder: Option<Folder38>,
    /// `BLOOMERY_DRAFT=mtp`, the MTP draft; unset the plain path.
    mtp: bool,
    /// `BLOOMERY_DRAFT=lookup`, the lookup draft (`drafted::HistoryDrafts`).
    lookup: bool,
    /// `BLOOMERY_DRAFT=dspark`, a DFlash2 draft file (`BLOOMERY_DSPARK_MODEL`).
    dspark: Option<PathBuf>,
    /// Card reserve counted for the DFlash2 draft.
    dspark_reserve: u64,
    /// The draft's head under `mtp` (`head_list::head_rows_of`), which the
    /// load prints.
    head: Option<HeadPick>,
    /// The checkpoint folder's own MTP layer when it is the draft, as the main thread opened it
    /// with the folder; `None` for a draft file, which the open reads from `draft_path`.
    own_draft: Option<Split>,
    /// The MTP draft file under `mtp`, and what picked it.
    draft_path: PathBuf,
    draft_from: DraftFrom,
    /// The plan's `draft` class bytes, which `/props` files.
    draft_bytes: u64,
    /// Drafting nothing, why: the `load draft=off` record's.
    draft_off: Option<Draft38Off>,
    /// The residency the load runs ([`residency38`]).
    residency: Residency,
    /// Whether the load hosts the residency's churn pool, as the word's
    /// resolution decided ([`residency38`]).
    pool: ChurnHosting,
    /// How the session feeds a prompt call: [`Prompt38::Step`] (one captured
    /// step an id) or [`Prompt38::Auto`].
    feed: Prompt38,
    /// The route trace the host tier records into, its directory made by the
    /// main thread.
    trace: Option<RouteTrace>,
    /// `BLOOMERY_XSTREAM` as set, or unset for the shared rule
    /// ([`xstream_rule`]).
    xstream: Option<&'static str>,
    /// `BLOOMERY_BULK_PROMPT` as set (`Body38::arm_bulk`).
    bulk: Option<bool>,
    /// `BLOOMERY_BULK_WALK` and `BLOOMERY_BULK_ROUTE` as set.
    bulk_rows: [Option<usize>; 2],
    /// `BLOOMERY_STEP_STATS`, the round records the seat prints.
    stats: bool,
    /// `BLOOMERY_MTP_WIDTH`: the width a drafted window verifies, the
    /// chooser's (`cost`) or the draft's own (`fixed`).
    width: WidthMode,
    /// The prompt cache's byte budget: the pinned staging its saves are
    /// copied into on a lane of their own, pinned whole at the open
    /// (`SaveLane::new`); 0 (the cache off) makes no lane.
    cache_ram: u64,
    /// The image encoder `--mmproj` seated: the load is a media load
    /// (`GpuModel::enable_media`) and its tower is opened after the captures
    /// ([`vision_seat::open_resident`]).
    vision: Option<vision_seat::Opened>,
    /// Whether the load makes its kernel picks before the first capture ([`autotune_picks`]).
    autotune: bool,
    /// `BLOOMERY_ELASTIC`: the expert stacks reserved past the plan and settled to the margin
    /// after the open ([`settle_elastic`]).
    elastic: bool,
    /// `BLOOMERY_DRAFT_STORE_CAP`: the positions a slot's draft store may back
    /// at most, a test seam ([`Body38::cap_draft_store`]).
    draft_store_cap: Option<usize>,
    /// `BLOOMERY_QWEN38_NARROW`: whether the short walks' Q8_0 products run on the BF16 tensor
    /// cores: the dense sites, and the mix and the router of a file whose mix is of rank 256
    /// (`GpuModel::<Body38>::set_narrow`).
    dense_bf16: bool,
    /// `BLOOMERY_ROUTE_RESIDENT_BONUS`: the bonus on the decode rows' picks.
    dials: RouteDials,
    /// The plan's terms of the `kv spill` hint ([`PlanInputs::kv_spill_terms`]), `None` where it
    /// has none.
    kv_spill: Option<KvSpillTerms>,
    /// `--kv-giveback`: [`bloomery_gpu::KvGiveback::Reset`] has a reset restore experts demoted
    /// for K/V pages past the floor.
    giveback: bloomery_gpu::KvGiveback,
}

/// The Qwen3.8 session on the engine thread: the session over the model,
/// one draft a resident slot (its windows of four rows through the
/// runtime's speculative loop — every busy slot's draft reachable in one
/// round, none moved on a [`Q38::select`]), what the open decided about the
/// rounds of several slots, and the positions its stores were sized for.
struct Q38 {
    s: app::Session<Body38>,
    /// One draft a resident slot ([`SlotDrafts`]): a round of several
    /// slots' drafted passes verifies every busy slot's rows in one pass
    /// ([`Q38::pass_slots`]), which needs every busy slot's draft at once,
    /// with no select between. Empty without a draft.
    drafts: SlotDrafts<Body38, { <Body38 as MtpBody>::VERIFY_ROWS }>,
    /// Optional DFlash2 draft (`BLOOMERY_DRAFT=dspark`), 8-row block verify.
    dspark: Option<ServedSpark<Body38>>,
    ctx: usize,
    /// How a prompt call is fed ([`SeatArgs::feed`]).
    feed: Prompt38,
    /// The plan's draft card bytes and arena, for `/props`' `draft` class.
    draft_bytes: u64,
    /// The MTP draft file, which `/props`' `draft` names.
    draft_path: PathBuf,
    /// The load runs the residency machine: each call prints its
    /// boundaries' `residency pass` records.
    residency: bool,
    /// Under the draft, its break-even at the seat's placement.
    break_even: Option<BreakEven>,
    /// Whether a round of several slots' drafted passes runs as one pass of
    /// the busy rows ([`Q38::pass_slots`]): a drafted load (the MTP draft or
    /// the lookup) of more than one resident slot whose shape the open
    /// decided by what the body runs ([`Pass::of_body`]: no expert tier
    /// card beside it, [`Place38::tiered`], and a pass that verifies several
    /// slots' windows of the draft's rows). A `--parallel 1` load, a plain
    /// one and a tiered one keep the fallback loop.
    one_pass: bool,
    /// Whether a round of several slots' plain steps runs as one pass of the
    /// busy rows ([`Q38::step_slots`]): a load of more than one resident
    /// slot whose shape is [`Pass::One`], plain or drafted. A drafted load's
    /// plain rounds (the steps of requests that take no pass) tell each row
    /// to its slot's draft around the pass
    /// ([`super::rounds::step_rows_drafted`],
    /// [`super::rounds::step_rows_history`]).
    step_pass: bool,
    /// Whether a plain step reads the PLE rows of the id it answers ahead
    /// ([`Q38::read_ahead`]): the body's next call is then that slot's, on
    /// a load of one slot or one whose rounds run as one pass
    /// ([`Pass::One`]); a round of turns steps another slot next.
    reads_ahead: bool,
    /// [`Seat::step_stats`]: the `BLOOMERY_STEP_STATS` the binary parsed.
    stats: bool,
    /// The load's tier census as the last call left it: each call prints its
    /// span ([`Q38::print_census`]).
    census: record::host_tier::CensusSpan,
    /// The branch the last keep query took ([`Q38::draft_keep`]), one a
    /// slot, printed at that slot's next call; a `RefCell` because the keep
    /// query runs on `&self` (the engine thread owns the seat, so the borrow
    /// never contends).
    branch: std::cell::RefCell<Vec<Option<Branch38>>>,
    /// The draft-off line a prefix put back owes ([`Seat::resume_prefix`]), one a
    /// slot: the position and the sentence, printed at the slot's next call
    /// ([`Q38::before_call_at`]) if the draft is still off then, so a request the
    /// server resets after the load (its keep below the break-even) prints none.
    cut_line: Vec<Option<(u32, String)>>,
    /// The bytes each slot's stores by position held on the card, and of
    /// them those another slot maps too, at its last `kv room` line
    /// ([`Q38::print_room`]).
    room: Vec<(usize, usize)>,
    /// The host bytes each slot's K/V planes held at its last `kv room` line
    /// (`BLOOMERY_KV_HOST`; 0 under `off`).
    room_host: Vec<usize>,
    /// The K/V planes' card copy at the last call, and what each slot's last
    /// prompt call read host K/V from ([`KvStage38::since`]); none on a load
    /// with no copy.
    kv_stage: Option<KvStage38>,
    stage_read: Vec<&'static str>,
    /// The copy stream and the pinned staging the prompt cache's saves are
    /// made on ([`Seat::snapshots_async`]); none with the cache off.
    lane: Option<SaveLane>,
    /// The resident image encoder under `--mmproj` ([`vision_seat::open_resident`]).
    #[cfg(feature = "vision")]
    vision: Option<vision_seat::Resident>,
    /// The load's kernel picks, `/props`' `engine.autotune`.
    autotune: AutotuneProps,
    /// The elastic warm-up's pass is running: its calls print no census, room or residency
    /// record (they are drained), so the log and the counters carry only requests.
    warming: bool,
    /// An elastic load's settle terms, set once the warm-up settled: the quiet boundary
    /// ([`Q38::quiet_boundary`]) fills again with them.
    elastic: Option<ElasticTerms>,
    /// `--kv-giveback` setting: with `Reset`, resets log give-back moves and wall phases.
    giveback: bloomery_gpu::KvGiveback,
}

impl Q38 {
    /// A state read from a cache file ([`Seat::read_saved`]) put into the selected slot as a slot
    /// file is ([`Seat::restore_state`]: the session reset, the arrays read onto the card, the
    /// draft's side joined): the positions the seat stands at. A refusal after the reset leaves
    /// the slot reset, which the server expects of a resume.
    fn resume_bytes(&mut self, file: &StateBytes) -> Result<usize, GateError> {
        let mut input: &[u8] = file.bytes();
        let at = Seat::restore_state(self, &mut input).map_err(|e| match e {
            StateError::Engine(e) => GateError::from(e.to_string()),
            e @ StateError::Full(_) => e.into(),
            e => GpuError::shape("qwen38::resume_bytes", e.to_string()).into(),
        })?;
        if at != file.n_tokens() {
            return Err(GpuError::shape(
                "qwen38::resume_bytes",
                format!(
                    "the state stands at {at} positions; the entry holds {}",
                    file.n_tokens()
                ),
            )
            .into());
        }
        Ok(at)
    }

    /// The session by `a.place` (the `load` and `capture` lines, as
    /// `generate_qwen3moe` prints them; under `mtp` the draft loaded
    /// beside the target, its own `load draft=mtp` line and the verify
    /// passes' capture lines after them), on the calling thread, pinned
    /// to the dispatcher's cpu slot when asked, its `a.slots` resident
    /// sequences parked after the captures ([`Session::add_slots`]).
    fn open(a: SeatArgs) -> Result<Q38, GateError> {
        const WHAT: &str = "bloomery-serve-qwen38";
        // The engine thread runs every step, and the host tier's legs call
        // the pool from it: the dispatcher slot is its own under the lever
        // ([`pin::engine`]).
        let pinned = pin::engine(a.pin_main);
        let t = Instant::now();
        let media = a.vision.is_some();
        let model: Model38 = match a.folder {
            Some(folder) => folder.into(),
            None => Split::open(&a.path)
                .map_err(|e| format!("open {}: {e}", a.path.display()))?
                .into(),
        };
        // The room is the main thread's: a reading of the host's available
        // bytes of its own would plan the load from another room than the
        // plan the seat ruled by, and the paged tier's arena is that room's
        // difference.
        let mut inputs = PlanInputs::describe(model.header())?;
        inputs.room = a.room.clone();
        inputs.kv = inputs.kv.with_kv(a.kv.pair());
        bloomery_gpu_gates::qwen_seat::hold_bottlenecks(&mut inputs, a.hc_q8)?;
        inputs.kv_host_page = a.kv_host_page;
        inputs.captures = a.captures;
        let cap = serve_ctx(u64::try_from(a.ctx)?, &inputs.spec)?;
        let ub = a.ubatch.min(a.ctx);
        let ctx_ub = (u64::try_from(a.ctx)?, u64::try_from(ub)?);
        // The sequences the load makes pin the body's budget at this context;
        // the plan's machine must reserve at least that.
        let (gdn, qsa) = layer_counts(&inputs);
        let ckpt = checkpoint_budget38(gdn, qsa, ctx_ub.0)?;
        // The wall before the loader's call, which the `load phases` record names.
        let opened: Duration;
        let elastic: Option<ElasticTerms>;
        // The experts the long prompts' 8-bit planes keep off the cards, which the load line says.
        let twin_cost = |machine: &Machine, mtp: Option<&MtpInputs>| {
            prompt_twin_cost(machine, |m| {
                let plan = inputs.plan_target(m, ctx_ub, &a.plan_levers, a.experts, mtp, a.slots);
                plan.map(|p| p.host.experts)
            })
        };
        let moved: u64;
        let mut m = match a.mtp {
            false => {
                let machine =
                    a.place
                        .machine(&inputs, ctx_ub, a.experts, &a.plan_levers, None, a.slots)?;
                check_reserve(&machine, a.slots, ckpt)?;
                let plan =
                    inputs.plan_with_slots(&machine, ctx_ub, &a.plan_levers, a.experts, a.slots)?;
                a.plan.hold(&PlanKey::of(&plan)?)?;
                moved = twin_cost(&machine, None)?;
                opened = t.elapsed();
                elastic = elastic_terms(&plan, a.elastic);
                if a.dspark.is_some() {
                    Body38::open_placed_dspark(
                        model,
                        &plan,
                        &inputs,
                        CARD38,
                        a.host,
                        ub,
                        a.residency,
                        a.pool,
                        a.slots,
                        a.elastic,
                    )?
                } else {
                    Body38::open_placed_elastic(
                        model,
                        &plan,
                        &inputs,
                        CARD38,
                        a.host,
                        ub,
                        a.residency,
                        a.pool,
                        a.slots,
                        a.elastic,
                    )?
                }
            }
            true => {
                let head = a
                    .head
                    .as_ref()
                    .ok_or("a drafted load with no head picked")?;
                let draft = match a.own_draft {
                    Some(d) => d,
                    None => open_draft(&a.draft_path, a.draft_from)?,
                };
                let mtp = MtpInputs::read(&draft, model.header(), &inputs, head.rows.clone())?;
                let machine = a.place.machine(
                    &inputs,
                    ctx_ub,
                    a.experts,
                    &a.plan_levers,
                    Some(&mtp),
                    a.slots,
                )?;
                check_reserve(&machine, a.slots, ckpt)?;
                let plan = inputs.plan_mtp_with_slots(
                    &machine,
                    ctx_ub,
                    &a.plan_levers,
                    &mtp,
                    a.experts,
                    a.slots,
                )?;
                a.plan.hold(&PlanKey::of(&plan.plan)?)?;
                moved = twin_cost(&machine, Some(&mtp))?;
                opened = t.elapsed();
                elastic = elastic_terms(&plan.plan, a.elastic);
                Body38::open_placed_mtp_elastic(
                    model,
                    &plan,
                    &inputs,
                    CARD38,
                    a.host,
                    ub,
                    &draft,
                    &mtp,
                    a.residency,
                    a.pool,
                    a.slots,
                    a.elastic,
                )?
            }
        };
        // An image load gives every sequence its rotation table, once, before any call, slot or
        // capture; the plan counted them ([`Place38::machine`]).
        if media {
            m.enable_media()?;
        }
        if a.giveback == bloomery_gpu::KvGiveback::Reset {
            m.body_parts(WHAT)?
                .2
                .set_kv_giveback(bloomery_gpu::KvGiveback::Reset)
                .map_err(|e| format!("--kv-giveback reset: {e}"))?;
        }
        m.set_mode(StepMode::Graph);
        record::lane(a.lane.0, &a.lane.1).eprint();
        let total = t.elapsed();
        eprint_noted(&format!(
            "load arch=qwen4exp resident_bytes={} ctx={} slots={} slot_ctx={} ctx_max={cap} \
             ctx_train={} verified={VERIFIED_POSITIONS} layers={} mode=graph store_bytes={} \
             prefill={} ubatch={} place={} card_layers={} pin_main={} pinned={} in {:.1} s \
             (runtime value)",
            m.resident_bytes(),
            a.ctx,
            a.slots,
            a.ctx,
            inputs.spec.ctx_train,
            m.layers().len(),
            m.body(WHAT)?.store_bytes(),
            a.feed.name(),
            m.body(WHAT)?.ubatch_rows(),
            a.place.name(),
            m.body(WHAT)?.card_layers(),
            if a.pin_main { "on" } else { "off" },
            pinned,
            total.as_secs_f64()
        ));
        record::eprint_load_phases(&m, total, opened);
        // The load's NVMe expert tier, when its plan paged routed experts
        // and the arena was built: the same `nvtier` record
        // `generate_qwen3moe` prints, at load — the arena's budget, the
        // paged bytes and the counters (all zero this early). A load that
        // attached no tier prints nothing, as the CLI's honest absence.
        record::host_tier::eprint_nvtier(m.body(WHAT)?.nvme_tier());
        for h in threads::helper::helpers() {
            record::helper(
                &h.name,
                h.asked,
                h.pinned,
                h.cpus,
                (h.parts.threads, h.parts.from),
            )
            .eprint();
        }
        if let Some(why) = &a.draft_off {
            Record::new(&record::LOAD_DRAFT_OFF38)
                .w("why", why)
                .eprint();
        }
        if let Some(cap) = a.draft_store_cap {
            if !a.mtp {
                return Err(format!(
                    "{}={cap}: the draft's store is capped, and this load drafts by no MTP layer",
                    bloomery_levers::DRAFT_STORE_CAP
                )
                .into());
            }
            m.body_parts(WHAT)?.2.cap_draft_store(cap)?;
            eprintln!(
                "load draft=mtp store_cap={cap} ({} set: a test seam, a slot's draft proposes \
                 nothing past it)",
                bloomery_levers::DRAFT_STORE_CAP
            );
        }
        if a.mtp {
            let d = m.body(WHAT)?.mtp().ok_or("the load opened no MTP draft")?;
            let bytes = (d.resident_bytes() + d.arena_bytes()) as u64;
            let head = d.head_word();
            eprintln!(
                "load draft=mtp resident={} arena={} store_rows={} head={head} \
                 card_bytes={bytes} (the plan's {}) in {:.1} s (runtime value)",
                d.resident_bytes(),
                d.arena_bytes(),
                d.store_walk_rows(),
                a.draft_bytes,
                t.elapsed().as_secs_f64(),
            );
            if let Some(pick) = &a.head {
                Record::new(&record::MTP_HEAD38)
                    .w("head", pick.head_word())
                    .u("rows", pick.rows_of(inputs.spec.vocab))
                    .u("lead", pick.lead_of().unwrap_or(0))
                    .w("from", pick.why.from_word())
                    .w("why", &pick.why)
                    .eprint();
            }
        }
        bloomery_gpu_gates::start::stage("autotune");
        let autotune = autotune_picks(&m, a.autotune)?;
        m.set_narrow(a.dense_bf16)?;
        let (pick, layers) = m.set_route_dials(&a.dials)?;
        if let Some(line) = bloomery_gpu_gates::qwen_seat::bonus_line(pick, layers) {
            eprintln!("{line}");
        }
        eprintln!(
            "load dense={} prompt_tiles={}{}",
            if a.dense_bf16 { "bf16" } else { "f32" },
            m.body(WHAT)?.prompt_tiles(),
            bloomery_gpu_gates::qwen_seat::pass_words(
                m.body(WHAT)?.pass_weights(),
                a.place.pass,
                moved
            )
        );
        bloomery_gpu_gates::start::stage("capture");
        let counts = m.body(WHAT)?.step_launches();
        let nodes = m.capture_step()?;
        eprintln!("{}", step_census(nodes, counts, &m.step_graph_nodes()?)?);
        // Every prompt call copies the recurrent stores at its marks: the
        // checkpoints a later request's cut and a saved state come from.
        m.body_parts(WHAT)?.2.set_checkpoints(true);
        let mut s = app::Session::from_model(m, u32::try_from(a.ctx)?)
            .watched(bloomery_gpu_gates::card_bytes::watch()?)?;
        let residency = a.residency != Residency::Off;
        if residency {
            // A request's passes are not known at load: the log grows as it
            // must, and every call takes it.
            s.model_mut().body_parts(WHAT)?.2.log_residency(0);
        }
        // The resident sequences, parked after the captures: the live slot's
        // step and verify chains stay with it, each parked slot capturing on
        // its first use, or below with the rounds. Each phase past the card's
        // reading prints the card bytes it made (`bytes=`).
        bloomery_gpu_gates::start::stage("slots");
        let ((), bytes) = s.made_by(|s| s.add_slots(a.slots))?;
        eprintln!("slots add slots={} bytes={bytes}", a.slots);
        if let Some(t) = a.trace {
            s.model_mut()
                .body_parts(WHAT)?
                .2
                .hybrid_mut()
                .attach_route_trace(t)?;
        }
        bloomery_gpu_gates::start::stage("drafts");
        // One draft a resident slot ([`SlotDrafts`]): every busy slot's
        // draft reachable in one round with no select between.
        struct Captures;
        impl app::RowsLog for Captures {
            fn capture_rows(
                &mut self,
                rows: usize,
                nodes: usize,
                bytes: app::PhaseBytes,
            ) -> Result<(), app::SessionError> {
                eprintln!("capture verify rows={rows} nodes={nodes} bytes={bytes}");
                Ok(())
            }
        }
        let (drafts, bytes) = s.made_by(|s| -> Result<_, GateError> {
            Ok(match (a.mtp, a.lookup) {
                (true, _) => {
                    // Host experts of a row's own make a width's share of the step the text's.
                    let rule = if s.model().body(WHAT)?.has_host_leg() {
                        WidthRule::DEFAULT
                    } else {
                        WidthRule::ON_CARD
                    };
                    SlotDrafts::open(s, a.slots, (a.width, rule), &mut Captures, |m| {
                        app::mtp::open_draft(m, Prompt38::Auto, StepMode::Graph)
                    })?
                }
                (false, true) => SlotDrafts::lookup(s, a.slots, a.width, &mut Captures)?,
                (false, false) => SlotDrafts::none(),
            })
        })?;
        match (a.mtp, a.lookup) {
            (true, _) => eprintln!("capture drafts draft=mtp slots={} bytes={bytes}", a.slots),
            (false, true) => {
                eprintln!(
                    "load draft=lookup slots={} (no weights) bytes={bytes}",
                    a.slots
                );
            }
            (false, false) => {}
        }
        let dspark = match a.dspark {
            None => None,
            Some(dpath) => {
                let dt = Instant::now();
                let spec = a.place.spec()?;
                let card: &'static str = spec.name;
                let dgpu = Gpu::open_card(card, spec.device)?;
                let (dhp, mut spark) =
                    dflash2_open::open_bf16(dgpu, &dpath, &a.path, s.model(), a.ctx, card)?;
                let (free, total) = spark.mem_info()?;
                let (append, append_rows) = spark.append_path();
                eprintln!(
                    "load draft=dflash2 card={} width={} target_layers={:?} feature_width={} \
                     append={append} append_rows={append_rows} resident={} working={} reserve={} taken={} free={free}/{total} in {:.2} s",
                    spark.card(),
                    dhp.block_size - 1,
                    dhp.target_layers,
                    dhp.fc_in(),
                    spark.resident_bytes(),
                    spark.held().working,
                    a.dspark_reserve,
                    spark.taken_bytes(),
                    dt.elapsed().as_secs_f64(),
                );
                s.model().gpu().context().bind_to_thread()?;
                // Arm taps before capturing step & verify graphs so every graph records the 5 tap launches.
                let tap = s.model_mut().set_draft_tap_point(dhp.feature_tap)?;
                s.model_mut().set_draft_taps(&dhp.target_layers)?;
                eprintln!("load draft tap={tap:?}");
                let step_nodes = s.model_mut().capture_step()?;
                eprintln!("capture step (with dflash2 taps) nodes={step_nodes}");
                let rule = if s.model().body(WHAT)?.has_host_leg() {
                    WidthRule::hosted(WidthSeed::LINE)
                } else {
                    WidthRule::DEFAULT
                };
                let served = ServedSpark::open_by::<dflash2_open::Dflash2Draft, 8>(
                    &mut s,
                    spark,
                    (a.width, rule),
                    &mut Captures,
                    Some(dpath),
                )?;
                Some(served)
            }
        };
        bloomery_gpu_gates::start::stage("rounds");
        // The rounds of several slots, decided once (`SeatArgs::pass`): one
        // pass of the busy rows where the body runs one, the drafted rounds
        // on a drafted load and the plain rounds on a plain one.
        let pass_of_slots = a.pass.together(a.slots);
        // Two slots' rounds captured now, so no decode pays a capture: the
        // drafted rounds of up to a window's rows a slot, the plain ones of a
        // row, and each slot's step and draft walks a round of one busy slot
        // replays, a window cut to a slot's context (a lookup window that
        // does not fit steps instead): the rounds the plan counted
        // ([`qwen38_captures::capture_rule38`]).
        let rounds = a.captures.and_then(|r| r.of(a.slots, a.mtp, a.ctx).rounds);
        // The rounds' heads, which the plan counts at every row count a pass takes, and the
        // buffers a sampled row is read through: made before a slot's cache can take their bytes,
        // since a round without a capture runs eager and one without its head does not run.
        if pass_of_slots && a.slots > 1 {
            let rows = Prompt38::PASS_ROWS;
            let ((), bytes) = s.made_by(|s| s.ready_passes(rows))?;
            eprintln!("load rounds heads=1..={rows} bytes={bytes}");
        }
        if let Some(rounds) = rounds {
            let (r, bytes) = s.made_by(|s| s.capture_rounds(a.slots, rounds.rows))?;
            eprintln!(
                "capture rounds slots={} rows={} passes={} nodes={} slot_graphs={} bytes={bytes}",
                a.slots, rounds.rows, r.passes, r.nodes, r.slot_graphs
            );
        }
        if a.pass == Pass::Turns {
            eprintln!(
                "bloomery-serve-qwen38: --place {}: the rounds of several slots run a slot at a \
                 time: the body runs no pass of several slots beside an expert tier card",
                a.place.name()
            );
        }
        bloomery_gpu_gates::start::stage("vision");
        // The tower after the model's captures and slots, as the qwen3 seat opens its encoder: its
        // bytes are the plan's reserve, so it comes before the expert stream below.
        #[cfg(feature = "vision")]
        let vision = vision_seat::open_resident(s.model().gpu().context(), a.vision)?;
        #[cfg(not(feature = "vision"))]
        let _ = a.vision;
        // Where the default f16 cache leaves the card: the plan's terms read against what the
        // card has free with the load's buffers made and before the ring takes its bytes, the
        // reading the room's first pages are given from, less what the draft's stores still
        // take as the sequences grow (they give way to the pooled keys, not to the K/V pages), and
        // with what the experts give the planes under the word that has them make room. The copy a
        // prompt reads host K/V from takes its bytes of the same room.
        let kv_stage = s.model().body(WHAT)?.kv_stage();
        if let Some(terms) = &a.kv_spill {
            let (gpu, _, body) = s.model_mut().body_parts(WHAT)?;
            let (free, _) = gpu.mem_info()?;
            let draft = body
                .draft_store_card()
                .map_or(0, |store| draft_store_grow(a.slots, store));
            let gives = body.planes_yield()?;
            let room = u64::try_from(free.saturating_sub(draft))?.saturating_add(gives);
            let holds = body.held_growth().is_some();
            if let Some(spill) = terms.hint(room, holds) {
                let beside = kv_stage
                    .map(|stage| room.saturating_sub(stage.whole as u64))
                    .and_then(|left| terms.hint(left, holds))
                    .map(|left| left.f16);
                kv_spill38(
                    &spill,
                    beside.as_ref(),
                    (u64::try_from(free)?, u64::try_from(draft)?),
                    (a.plan_levers.kv_host == bloomery_levers::KvHost::Experts).then_some(gives),
                )
                .eprint();
            }
        }
        if let Some(stage) = &kv_stage {
            kv_stage38(stage).eprint();
        }
        bloomery_gpu_gates::start::stage("stream");
        // The expert stream last: a started ring takes the card's free bytes
        // past its keep, so every card buffer the open makes comes before it.
        let (gpu, w, body) = s.model_mut().body_parts(WHAT)?;
        let line = xstream_rule(gpu, body, a.xstream, a.place.stage38(), a.residency)?;
        let bulk = match (a.feed, a.bulk) {
            (Prompt38::Step, Some(true)) => {
                return Err(STEPS_NO_BULK.into());
            }
            (Prompt38::Step, None) => "bulk_prompt=off (a prompt runs a step an id)".to_owned(),
            (_, set) => body.arm_bulk(gpu, w, (set, a.bulk_rows))?,
        };
        eprintln!("{line} {bulk}");
        if a.stats {
            gpu.clock_rounds()?;
        }
        bloomery_gpu_gates::start::stage("cache");
        let lane = match a.cache_ram {
            0 => None,
            ram => Some(s.model_mut().seq_lane(ram)?),
        };
        bloomery_gpu_gates::start::stage("warm");
        let mut q = Q38 {
            s,
            drafts,
            dspark,
            ctx: a.ctx,
            feed: a.feed,
            draft_bytes: a.draft_bytes,
            draft_path: a.draft_path,
            residency,
            break_even: a.mtp.then(|| break_even_of(a.place)),
            one_pass: pass_of_slots && (a.mtp || a.lookup),
            step_pass: pass_of_slots,
            reads_ahead: a.pass == Pass::One,
            stats: a.stats,
            census: record::host_tier::CensusSpan::default(),
            branch: std::cell::RefCell::new(vec![None; a.slots]),
            cut_line: vec![None; a.slots],
            room: vec![(0, 0); a.slots],
            room_host: vec![0; a.slots],
            kv_stage,
            stage_read: vec!["unused"; a.slots],
            lane,
            #[cfg(feature = "vision")]
            vision,
            autotune,
            warming: false,
            elastic: None,
            giveback: a.giveback,
        };
        // The warm-up and the settle after every card buffer the open makes, the ring
        // included, and after the worst-case pass the ring and the buffers serve: what the card
        // has free then is what serving leaves it. The pass runs after the ring so it takes
        // the path serving takes; its allocations draw on what the ring left.
        if let Some(terms) = elastic {
            q.warm_settle(terms, a.ubatch.min(a.ctx))?;
            q.elastic = Some(terms);
        }
        // The census span starts after the warm-up, which carries none of its picks.
        let mut census = record::host_tier::CensusSpan::default();
        {
            let b = q.s.model().body(WHAT)?;
            census.mark("call", record::census_of(b.hybrid()));
        }
        q.census = census;
        if a.mtp {
            let (gpu, _, body) = q.s.model_mut().body_parts(WHAT)?;
            if let Some(store) = body.draft_store_card() {
                // On a load that holds for the pooled keys the draft's stores give way to them.
                let pooled = body.held_growth().unwrap_or(0);
                let (free, _) = gpu.mem_info()?;
                let free = free.saturating_sub(pooled);
                if let Some((grow, short)) = draft_store_short(a.slots, store, free) {
                    eprint_noted(&format!(
                        "setup warning: the draft's stores of {} slots at ctx={} may ask {grow} B of \
                         the card as the sequences grow, and the card has {free} B free for them \
                         after the load, {short} B short: a slot whose draft store cannot grow proposes \
                         nothing from there and its request goes on as plain steps; a smaller \
                         --ctx-size or --parallel, or BLOOMERY_DRAFT=off, leaves it room \
                         (runtime value)",
                        a.slots, a.ctx
                    ));
                }
            }
        }
        {
            let (gpu, _, body) = q.s.model_mut().body_parts(WHAT)?;
            let growth = body.held_growth();
            let (free, _) = gpu.mem_info()?;
            if let Some((growth, short)) = pooled_growth_short(growth, free) {
                eprint_noted(&format!(
                    "setup warning: the pooled keys of {} slots at ctx={} may ask {growth} B of the card \
                     as the sequences grow, and the card has {free} B free after the load, {short} B short, with no residency machine to free \
                     expert bytes: the K/V goes to the host from its next page, and a request whose \
                     slot needs a pooled key the card cannot hold ends with a 503 while the other \
                     slots go on; a smaller --ctx-size or --parallel leaves them room (runtime value)",
                    a.slots, a.ctx
                ));
            }
        }
        Ok(q)
    }

    /// The elastic warm-up (design §3.1 steps 6–8): the worst-case pass of the serving
    /// path — one prompt of `ub` ids (clipped to the context), one step or verify, and with
    /// several slots one pass of them all — then every slot reset and the residency back to
    /// its seed, so the lazily made buffers and module images are in the card reading and the
    /// pass's K/V pages and heat are not; then the reading, its record, and the settle at
    /// site `warm`. A give-back the pass itself made (a K/V fit short of bytes) is printed
    /// before the settle's record.
    fn warm_settle(&mut self, terms: ElasticTerms, ub: usize) -> Result<(), GateError> {
        const WHAT: &str = "bloomery-serve-qwen38";
        let before = {
            let (gpu, _, _) = self.s.model_mut().body_parts(WHAT)?;
            card_free(gpu, terms)?
        };
        self.warming = true;
        let ids = self.warm_pass(ub);
        self.warming = false;
        let ids = ids?;
        let (gpu, _, body) = self.s.model_mut().body_parts(WHAT)?;
        let free = card_free(gpu, terms)?;
        super::elastic::warm(
            (ids, ub, self.ctx),
            before.saturating_sub(free),
            (before, free),
            terms.margin,
        )
        .eprint();
        for e in body.take_moves() {
            print_move(&e);
        }
        let fills = body.elastic_stats().fills;
        settle_elastic(body, terms, "warm", free)?;
        // The slots a fill backed hold nothing until an expert lands in them: the residency
        // back to its seed, which the fill grew, puts the seed's next experts there, so the
        // first request finds the card filled.
        let filled = self.s.model_mut().body_parts(WHAT)?.2.elastic_stats().fills > fills;
        if filled {
            Seat::residency_reset(self)?;
        }
        Ok(())
    }

    /// The warm-up's pass ([`Q38::warm_settle`]); the ids of its prompt.
    fn warm_pass(&mut self, ub: usize) -> Result<usize, GateError> {
        let n = ub.min(self.ctx.saturating_sub(WARM_TAIL)).max(1);
        let ids = warm_ids(n);
        let slots = self.slots();
        let mut nexts = Vec::with_capacity(slots);
        self.select(0)?;
        let next = self.prefill(&ids)?;
        nexts.push(next);
        // One step, or one verify under the draft: the pass the slot's next request runs.
        let mut out = Vec::new();
        self.pass(next, &mut out)?;
        for slot in 1..slots {
            self.select(slot)?;
            nexts.push(self.prefill(&ids[..ids.len().min(WARM_SLOT_IDS)])?);
        }
        if slots > 1 {
            let mut rows: Vec<SlotStep> = nexts
                .iter()
                .enumerate()
                .map(|(slot, &last)| SlotStep {
                    slot,
                    last,
                    logits: None,
                    next: 0,
                })
                .collect();
            self.step_slots(&mut rows)?;
        }
        for slot in (0..slots).rev() {
            self.select(slot)?;
            self.reset_slot()?;
        }
        Seat::residency_reset(self)?;
        Ok(n)
    }

    /// What the reset's K/V give-back did, as `elastic` records and the `kv_giveback reset` line:
    /// under `--kv-giveback reset` at every reset, and where the experts got the room back they had
    /// lent the planes (`BLOOMERY_KV_HOST=experts`). The moves of the fits before it are printed
    /// alone then.
    fn note_giveback(&mut self, wall: std::time::Duration) -> Result<(), GateError> {
        let (_, _, body) = self.s.model_mut().body_parts("bloomery-serve-qwen38")?;
        let moves = body.take_giveback_moves();
        if self.giveback != bloomery_gpu::KvGiveback::Reset
            && !(moves.iter()).any(|e| e.site() == bloomery_gpu::LENT_SITE)
        {
            for e in &moves {
                super::elastic::settle(e).eprint();
            }
            return Ok(());
        }
        super::elastic::note_giveback(
            wall,
            &moves,
            &body.kv_giveback_stats(),
            &body.kv_giveback_phases(),
        );
        Ok(())
    }

    /// A quiet boundary of an elastic load, a sequence's end (the session's reset, after the
    /// K/V rooms gave their pages past the floor back): the boundary clock ticks, the
    /// give-backs K/V fits made since are printed, and when a fill could run
    /// ([`model::placement::elastic::ElasticStats::fill_due`]: something withdrawn, the hold after
    /// the last give-back over, the card not read within the look) the card is read and settled
    /// at site `quiet`. A refused settle is printed as a hold and the server serves on.
    fn quiet_boundary(&mut self) -> Result<(), GateError> {
        const WHAT: &str = "bloomery-serve-qwen38";
        let Some(terms) = self.elastic else {
            return Ok(());
        };
        let (gpu, _, body) = self.s.model_mut().body_parts(WHAT)?;
        body.elastic_stats().tick();
        let moved = body.take_moves();
        for e in &moved {
            print_move(e);
        }
        let withdrawn = body.withdrawn_slots();
        if body.elastic_stats().fill_due(withdrawn) {
            let free = card_free(gpu, terms)?;
            match settle_elastic(body, terms, "quiet", free) {
                Ok(()) => {}
                Err(e) => print_move(&bloomery_gpu::Elastic::Held {
                    site: "quiet",
                    why: format!("the settle was refused: {e}"),
                }),
            }
        } else if !moved.is_empty() {
            super::elastic::stat(body.elastic_stats()).eprint();
        }
        Ok(())
    }

    /// The selected slot reset, its draft on again ([`Seat::reset`] without the elastic
    /// tenant's quiet boundary).
    fn reset_slot(&mut self) -> Result<(), GateError> {
        let sel = self.s.selected();
        if let Some(d) = &mut self.dspark {
            d.reset()?;
        }
        self.drafts.reset(&mut self.s, sel)
    }

    /// The prompt call of `ids` one captured step an id
    /// ([`Prompt38::Step`]) with one readback after the last, the host tier's
    /// route trace told the call's positions first (`Hybrid::route_prompt`).
    /// The session has no call of this path, so the call is the model's own,
    /// under the engine watchdog's prompt mark as the session's is; the open
    /// refuses the draft beside this feed ([`refuse_feed`]), so none is
    /// told.
    fn prefill_steps(&mut self, ids: &[u32]) -> Result<u32, GateError> {
        const WHAT: &str = "bloomery-serve-qwen38";
        let _busy = self.s.model().prompt_busy();
        let pos = self.s.pos();
        let m = self.s.model_mut();
        m.body_parts(WHAT)?
            .2
            .hybrid_mut()
            .route_prompt(pos, ids.len())?;
        let next = m.prompt38(ids, Prompt38::Step)?;
        self.s
            .card_check(model::placement::card_made::CardPhase::FirstPrompt)?;
        Ok(next)
    }

    /// The drafted seat's keep rule, its one owner: a prefix of `at`
    /// positions the body's rule keeps, where keeping it leaves the draft
    /// off for the reply (a cut below the held positions to a point the
    /// draft cannot rejoin at, [`Body38::draft_rejoins`], or a draft already
    /// off) is kept only at or past the break-even for the reply's `reply`
    /// tokens through passes (the request's, at most [`NOMINAL_REPLY`], and
    /// that when it bounds nothing); below it the request resets, which turns
    /// the draft back on, and prefills its whole prompt. `None` where the rule
    /// weighs nothing: no draft, nothing kept, or, with the draft on, every
    /// held position kept or a cut it rejoins.
    fn draft_keep(&self, at: usize, reply: Option<usize>) -> Option<Branch38> {
        let be = self.break_even?;
        let held = self.s.pos() as usize;
        let on = !self.drafts.is_off(self.s.selected());
        if at == 0 || on && (at >= held || self.draft_rejoins(at)) {
            return None;
        }
        let reply = reply.map_or(NOMINAL_REPLY, |r| r.min(NOMINAL_REPLY));
        let break_even = be.at(reply);
        Some(Branch38 {
            kept: at >= break_even,
            prefix: at,
            break_even,
            reply,
        })
    }

    /// Whether the body kept the MTP draft's side at `at`
    /// ([`Body38::draft_rejoins`]), where a cut to `at` rejoins the draft.
    fn draft_rejoins(&self, at: usize) -> bool {
        u32::try_from(at).is_ok_and(|at| {
            self.s
                .model()
                .body("bloomery-serve-qwen38")
                .is_ok_and(|b| b.draft_rejoins(at))
        })
    }

    /// Whether a cut or a put-back to `at` on slot `sel` rejoins its draft:
    /// the body kept the draft's side there ([`Q38::draft_rejoins`]). Refused
    /// by name when the draft is off yet the body kept its side: an off draft
    /// holds an empty store, because the seat turns it off only after the body
    /// forgot the store and an off draft walks nothing, so a rejoin possible
    /// there means one of the two stopped holding.
    fn rejoins(&self, sel: usize, at: usize) -> Result<bool, GateError> {
        let kept = self.draft_rejoins(at);
        if kept && self.drafts.is_off(sel) {
            return Err(format!(
                "slot {sel}: the MTP draft is off, yet the body kept its side at position {at}; \
                 an off draft holds an empty store"
            )
            .into());
        }
        Ok(kept)
    }

    /// What the request's reuse left to say, at its first call on the slot
    /// it runs: the draft-off line of a prefix put back that the request kept,
    /// then the `mtp keep` record of the branch its keep took.
    fn before_call(&mut self) {
        self.before_call_at(self.s.selected());
    }

    /// [`Q38::before_call`] at `slot`, a round's row printing at its own
    /// slot as the fallback loop's per-row pass would.
    fn before_call_at(&mut self, slot: usize) {
        if let Some((pos, what)) = self.cut_line[slot].take()
            && self.drafts.is_off(slot)
        {
            draft_off(pos, &what);
        }
        if let Some(b) = self.branch.borrow_mut()[slot].take() {
            Record::new(&record::MTP_KEEP38)
                .w("branch", if b.kept { "kept" } else { "reset" })
                .u("prefix", b.prefix)
                .u("break_even", b.break_even)
                .u("reply", b.reply)
                .eprint();
        }
    }

    /// The PLE rows of `out`'s one id read ahead ([`Body38::prefetch_input`])
    /// while the server takes the answer, where that id is the input of the
    /// body's next call ([`Q38::reads_ahead`]), one plain step of the slot
    /// ([`Seat::pass_rows`] 1: no draft, or the slot's draft off).
    fn read_ahead(&mut self, out: &[u32]) -> Result<(), GateError> {
        if let &[next] = out
            && self.reads_ahead
            && self.pass_rows() == 1
        {
            let pos = self.s.pos();
            self.s
                .model_mut()
                .body_parts("bloomery-serve-qwen38")?
                .2
                .prefetch_input(next, pos)?;
        }
        Ok(())
    }

    /// The `host yield` records of the host K/V's growth the call asked for, whichever the
    /// residency and the warm-up (a yield moves host experts to the NVMe tier for good), on
    /// stderr.
    fn print_host_yields(&mut self) -> Result<(), GateError> {
        let body = self.s.model_mut().body_parts("bloomery-serve-qwen38")?.2;
        for m in body.take_host_yields() {
            record::host_yield(&m).eprint();
        }
        Ok(())
    }

    /// The call's `host yield` records ([`Q38::print_host_yields`]), its `tier census` record
    /// ([`Q38::print_census`]); then the
    /// `call stream` records of the last prompt call — each of its picks,
    /// then its end — its `xstream end` record when the expert stream ran it
    /// (the layers and experts it streamed), and the `residency pass` records
    /// of the boundaries since, on stderr, nothing of them without the
    /// residency; last, why a long prompt stopped reading whole layers, said
    /// once, and under [`Q38::stats`] what the call's walks of them took and
    /// the pick of the card's experts behind it; before the picks, the int8 blocks its units made.
    fn print_passes(&mut self) -> Result<(), GateError> {
        self.print_host_yields()?;
        if self.warming {
            return self.drain_passes();
        }
        self.print_census()?;
        self.print_room()?;
        if self.stats {
            let m = self.s.model();
            let body = m.body("bloomery-serve-qwen38")?;
            if let Some(o) = body.take_prompt_outliers(m.gpu())? {
                record::stat_int8(&o).eprint();
            }
        }
        if !self.residency {
            return Ok(());
        }
        let (picks, end) = self
            .s
            .model_mut()
            .body_parts("bloomery-serve-qwen38")?
            .2
            .take_stream_records();
        for (ubatch, p) in &picks {
            record::call_stream(*ubatch, p).eprint();
        }
        if let Some(r) = end {
            record::call_report(&r).eprint();
        }
        let (_, xend) = self
            .s
            .model_mut()
            .body_parts("bloomery-serve-qwen38")?
            .2
            .take_xstream_records();
        if let Some(r) = xend {
            record::xstream_end(&r).eprint();
        }
        let body = self.s.model_mut().body_parts("bloomery-serve-qwen38")?.2;
        for (kind, r) in body.take_residency_passes() {
            record::residency_pass_of(kind, &r).eprint();
        }
        if let Some(why) = body.bulk_went() {
            eprintln!("bloomery-serve-qwen38: bulk prompt: {why}");
        }
        let (took, picked) = (body.take_bulk(), body.take_bulk_reseat());
        if self.stats {
            if let Some(took) = &took {
                record::stat_bulk(took).eprint();
            }
            if let Some(did) = &picked {
                record::reseat(did).eprint();
            }
        }
        Ok(())
    }

    /// A pass's `stat round` record under `BLOOMERY_STEP_STATS`: the round begun with the pass
    /// ([`bloomery_gpu::Gpu::begin_round`]) ends here, `d` its proposal and what the target kept of it. A warm-up's
    /// rounds print none.
    fn print_round(&self, d: Drafted) -> Result<(), GateError> {
        let round = self.s.model().gpu().end_round()?;
        if let Some(r) = round.filter(|_| !self.warming) {
            record::stat_round(d.proposed, d.accepted, &r).eprint();
        }
        Ok(())
    }

    /// What [`Q38::print_passes`] would print, taken and dropped: the elastic warm-up's calls
    /// leave no record behind.
    fn drain_passes(&mut self) -> Result<(), GateError> {
        if self.stats {
            let m = self.s.model();
            m.body("bloomery-serve-qwen38")?
                .take_prompt_outliers(m.gpu())?;
        }
        if !self.residency {
            return Ok(());
        }
        let body = self.s.model_mut().body_parts("bloomery-serve-qwen38")?.2;
        // The pick behind a long call is made now, so that its record is not the next call's.
        body.residency_ready()?;
        drop(body.take_stream_records());
        drop(body.take_xstream_records());
        drop(body.take_residency_passes());
        let _ = (body.take_bulk(), body.take_bulk_reseat());
        Ok(())
    }

    /// The `kv room` line of the selected slot when the bytes its stores by
    /// position hold moved since its last one: the selecting stores' and the
    /// draft store's pages get memory as a call reaches them, and a reset
    /// gives back those the ended sequence left ([`Body38::store_room`]), a
    /// slot that took another's prefix maps that slot's pages until either
    /// writes below it or resets ([`Body38::store_shared`]), and under
    /// `BLOOMERY_KV_HOST` the planes' pages back on the host
    /// ([`Body38::kv_planes_room`]). The line names the slot, its positions,
    /// the bytes its pages hold on the card, those of them another slot maps
    /// too, the host bytes the planes hold, what the slot's last prompt call
    /// read them from ([`KvStage38::since`]), and their unrounded layout
    /// bytes. The machine reserves page rounding separately before
    /// admission. Before it, what the K/V fits since the last one took off the experts
    /// (`elastic give-back` at site `fit`, or why they took nothing), on a load whose
    /// resets and quiet boundaries print none.
    fn print_room(&mut self) -> Result<(), GateError> {
        let slot = self.s.selected();
        if self.elastic.is_none() && self.giveback == bloomery_gpu::KvGiveback::Off {
            let body = self.s.model_mut().body_parts("bloomery-serve-qwen38")?.2;
            for e in &body.take_giveback_moves() {
                super::elastic::settle(e).eprint();
            }
        }
        let body = self.s.model().body("bloomery-serve-qwen38")?;
        let ((mapped, layout), shared) = (body.store_room(), body.store_shared());
        let hosted = body.kv_planes_room().1;
        let stage = body.kv_stage();
        let read = match (stage, self.kv_stage) {
            (Some(now), Some(before)) if now.calls != before.calls => now.since(before),
            _ => self.stage_read[slot],
        };
        if self.room[slot] != (mapped, shared)
            || self.room_host[slot] != hosted
            || self.stage_read[slot] != read
        {
            let r = Record::new(&record::KV_ROOM)
                .u("slot", slot)
                .u("positions", self.s.pos())
                .u("mapped_bytes", mapped)
                .u("shared_bytes", shared)
                .u("kv_host_bytes", hosted);
            let r = match stage {
                Some(_) => r.w("kv_stage", read),
                None => r,
            };
            r.u("layout_bytes", layout).eprint();
            self.room[slot] = (mapped, shared);
            self.room_host[slot] = hosted;
        }
        self.kv_stage = stage;
        self.stage_read[slot] = read;
        Ok(())
    }

    /// The `tier census` record of the span since the last call's, phase
    /// `call`, on stderr: its picks by where they were served and the bytes
    /// it moved between the tiers, the dropper's calls and wall and the
    /// pool's dispatch waits ([`record::host_tier::CensusSpan`]); then the load's
    /// cumulative `nvtier` record, so the last one of a run holds the arena's
    /// counters at its end, none on a load with no tier.
    fn print_census(&mut self) -> Result<(), GateError> {
        let b = self.s.model().body("bloomery-serve-qwen38")?;
        self.census.mark("call", record::census_of(b.hybrid()));
        record::host_tier::eprint_nvtier(b.nvme_tier());
        Ok(())
    }
}

/// The cuts of a prompt call of the positions `first..end` fed by `feed`: the
/// marks the server asks for (`marks`: an image's ends, and the message starts
/// worth a walk, [`LEAST_RUN`]) inside the call where both runs keep at least
/// `Prompt38::GEMM_FROM` ids, so each run is a ubatch walk. On a load whose prompts
/// read the file's values the bits are the uncut call's; under 8-bit planes
/// (`BLOOMERY_PASS_WEIGHTS`) a unit of fewer than 128 rows reads the file's values,
/// so a cut that makes or moves such a unit changes its rows' rounding. Under the MTP draft the draft's prompt call joins each
/// run where the one before left it. None under the step feed, which leaves
/// no hole and needs none: a cut would be a prompt call of its own, which
/// the route trace marks as a call row.
pub(crate) fn prompt_cuts(feed: Prompt38, first: usize, end: usize, marks: &[usize]) -> Vec<usize> {
    if feed == Prompt38::Step {
        return Vec::new();
    }
    let mut at = Vec::new();
    let mut last = first;
    for &u in marks {
        if u >= last + Prompt38::GEMM_FROM && u + Prompt38::GEMM_FROM <= end {
            at.push(u);
            last = u;
        }
    }
    at
}

/// Whether a pass of `window` rows a slot had no page for goes on as one row:
/// `one` backs that row, and is not asked where the window is one already. A
/// slot with no page for it either goes on with nothing; any other failure is
/// the engine's.
fn narrows(
    window: usize,
    one: impl FnOnce() -> Result<(), app::SessionError>,
) -> Result<bool, app::SessionError> {
    if window == 1 {
        return Ok(false);
    }
    match one() {
        Ok(()) => Ok(true),
        Err(e) if matches!(e.card(), Some(GpuError::SlotRoom { .. })) => Ok(false),
        Err(e) => Err(e),
    }
}

/// The line that says the MTP draft proposes nothing from `pos` on, for
/// `what` (a cut or a state put back).
fn draft_off(pos: u32, what: &str) {
    eprintln!(
        "bloomery-serve-qwen38: the MTP draft proposes nothing from position {pos} until a \
         request starts from position 0: {what}; {DRAFT_OFF_WHY}"
    );
}

/// A Qwen3.8 sequence state as the server's prompt cache holds it ([`Seq38`],
/// the draft's rows within it, the body's rule ranking it), with the draft's
/// side of it ([`SlotDrafts::park`]) beside the body's: the one common
/// [`Cached`], whose draft side is this seat's.
type Saved38 = Cached<Seq38, Option<ParkedDraft<TargetRows>>>;

/// A cached state in its byte form, the one [`Seat::save_state`] writes ([`Seq38::put`], then the
/// draft's parked side) and a cache file keeps ([`Saved::write_state`]).
fn put38(
    body: &Seq38,
    side: &Option<ParkedDraft<TargetRows>>,
    out: &mut dyn Write,
) -> Result<u64, StateError> {
    let mut w = bytes::Put::new(out);
    body.put(&mut w).map_err(byte_failure)?;
    ParkedDraft::put(side.as_ref(), &mut w, arena_code, &OFF_WHYS).map_err(byte_failure)?;
    w.flush().map_err(byte_failure)?;
    Ok(w.bytes())
}

/// What a refusal of another seat's state names ([`put_back`]).
const WHOSE: &str = "a qwen4exp body's";

/// The reasons this seat turns a slot's draft off for, each coded in a saved
/// state's byte form by its place here ([`ParkedDraft::put`]). Append only:
/// a saved file names each by its place.
const OFF_WHYS: [&str; 1] = [DRAFT_OFF_WHY];

/// An arena's code in a saved state's byte form ([`ParkedDraft::put`]). A
/// code, once saved files hold it, keeps its arena.
fn arena_code(walk: TargetRows) -> u8 {
    match walk {
        TargetRows::Step => 0,
        TargetRows::Pass => 1,
        TargetRows::Ubatch => 2,
    }
}

/// The carried arena and its row capacity for a code [`arena_code`] gave:
/// a parked state keeps the step and pass rows alone.
fn arena_of(code: u8) -> Option<(TargetRows, usize)> {
    [
        (TargetRows::Step, 1),
        (TargetRows::Pass, Prompt38::PASS_ROWS),
    ]
    .into_iter()
    .find(|&(a, _)| arena_code(a) == code)
}

/// The draft's three steps around a Qwen3.8 state's put-back ([`put_back`]).
impl PutBack for Q38 {
    type Body = Seq38;
    type Side = Option<ParkedDraft<TargetRows>>;

    fn takes(&self, side: &Self::Side) -> Result<(), GateError> {
        self.drafts.takes(side.as_ref())
    }

    fn reset_selected(&mut self) -> Result<(), GateError> {
        let sel = self.s.selected();
        self.drafts.reset(&mut self.s, sel)
    }

    fn unpark(&mut self, side: &Self::Side) -> Result<(), GateError> {
        self.drafts.unpark(self.s.selected(), side.as_ref())
    }
}

impl Seat for Q38 {
    fn pos(&self) -> usize {
        self.s.pos() as usize
    }

    fn ctx_max(&self) -> usize {
        self.ctx
    }

    /// The resident sequences the load made ([`Session::slots`]): one a
    /// `--parallel 1` load, the `--parallel` the seat served past it.
    fn slots(&self) -> usize {
        self.s.slots()
    }

    /// The session's slot ([`Session::select_slot`]): the model exchanges
    /// its live sequence — the draft's device side with it (its store and
    /// the step's and the pass's arena rows, [`Seq38`]) — and the slot's own
    /// draft ([`Q38::drafts`]) needs nothing moved, its host side never
    /// having left the slot, so the slot's next call drafts as if no other
    /// had run. The exchange is refused by name while a verify waits for its
    /// commit (the session's and the body's own checks; nothing has moved
    /// then).
    fn select(&mut self, slot: usize) -> Result<(), GateError> {
        if self.s.selected() == slot {
            return Ok(());
        }
        Ok(self.s.select_slot(slot)?)
    }

    /// The draft's state is per slot ([`Q38::drafts`]): a slot's drafted
    /// passes are the passes it would run alone.
    fn slot_drafts(&self) -> bool {
        self.drafts.drafts()
    }

    /// The prompt through the ubatch walk `--prefill auto` takes: `gemm`
    /// from nine ids on, after the ubatch walk's rows and to the inner
    /// checkpoint grid, `pass` below (`Body38::resolve_call`) — never one
    /// step per id;
    /// under the draft the draft's own prompt call, its store walked over
    /// the prompt's units. Under `BLOOMERY_PREFILL=steps` one step per id
    /// ([`Q38::prefill_steps`]).
    fn prefill(&mut self, ids: &[u32]) -> Result<u32, GateError> {
        self.prompt_call(ids, CallEnd::Argmax)
    }

    /// The slot's prompt call ending as `end` asks
    /// ([`SlotDrafts::prompt_call`]): a call by passes or
    /// ubatches runs its head only when the end reads it, and a closing call
    /// folds its last id into the last ubatch ([`Q38::prefill_next`]), the PLE rows
    /// of the step after it read ahead. Under `BLOOMERY_PREFILL=steps` one
    /// step per id ([`Q38::prefill_steps`]).
    fn prompt_call(&mut self, ids: &[u32], end: CallEnd) -> Result<u32, GateError> {
        self.before_call();
        let sel = self.s.selected();
        let next = if let Some(d) = &mut self.dspark {
            d.prefill(&mut self.s, ids)?
        } else if self.feed == Prompt38::Step {
            self.prefill_steps(ids)?
        } else {
            self.drafts.prompt_call(&mut self.s, sel, ids, end)?
        };
        if end == CallEnd::Close {
            self.read_ahead(&[next])?;
        }
        self.print_passes()?;
        Ok(next)
    }

    /// A prompt's last call with its last id the call's last row: one
    /// closing call ([`CallEnd::Close`]) where the last id rides the ubatch
    /// walk (`GpuModel::closes_by_ubatch`), the target's row read after it.
    /// A call of passes, a last ubatch that would hold that id alone and
    /// `BLOOMERY_PREFILL=steps` take the call less that id, then its step.
    fn prefill_next(&mut self, ids: &[u32], row: Option<&mut [f32]>) -> Result<u32, GateError> {
        if self.dspark.is_some() {
            return prefill_closing(self, ids, row, false);
        }
        let closes =
            self.feed != Prompt38::Step && self.s.model().closes_by_ubatch(ids.len(), self.feed)?;
        prefill_closing(self, ids, row, closes)
    }

    /// The resident encoder's media description ([`vision_seat::Resident::media`]); `None`
    /// without `--mmproj`, a seat that takes no image.
    #[cfg(feature = "vision")]
    fn media_model(&self) -> Option<SharedMediaModel> {
        self.vision.as_ref().map(vision_seat::Resident::media)
    }

    /// Each feed's image encoded on the resident encoder and read back as bf16, then one prompt
    /// call with the images spliced in: a patch grid is one row a cell and nothing around it
    /// ([`vision_seat::merged_cells`]: the tokens carry the delimiters), a tile group is refused
    /// by name by the encode ([`vision_seat::Resident::encode`]), and the call is the session's
    /// media call ([`vision_seat::Encoded::prompt_by`]) — the ubatch walk, eager, the rows in
    /// place of their positions' embeddings and the sequence's rotation table shifted by each
    /// image's grid: under the draft the draft's own media prompt call
    /// ([`SlotDrafts::prefill_media`]), its store walked over the call's units like a text
    /// prompt's; without it, or while it is off, the session's ([`app::Session::prompt_media`]).
    /// The encode binds the model's card back before the prompt call. Each call that encodes
    /// prints one `encode` line (the images and their spans' positions), the count a gate reads.
    #[cfg(feature = "vision")]
    fn prefill_media(&mut self, ids: &[u32], feeds: &[MediaFeed]) -> Result<u32, GateError> {
        self.before_call();
        let Some(v) = self.vision.as_mut() else {
            return Err("no --mmproj: this seat serves no image".into());
        };
        // One line a call that runs the tower: a request whose images the cache kept prints none.
        let pos = self.s.pos() as usize;
        eprintln!(
            "bloomery-serve-qwen38: encode images={} spans={:?}",
            feeds.len(),
            feeds
                .iter()
                .map(|f| {
                    let s = f.span();
                    pos + s.at..pos + s.end()
                })
                .collect::<Vec<_>>()
        );
        let encoded = v.encode(
            self.s.model().gpu().context(),
            feeds
                .iter()
                .map(|f| vision_seat::Image::of(f.at, &f.prepared)),
        )?;
        let sel = self.s.selected();
        let next = encoded.prompt_by::<Body38, _, _>(
            |rows| rows.image_spans(),
            |spans| self.drafts.prefill_media(&mut self.s, sel, ids, spans),
        )?;
        self.print_passes()?;
        Ok(next)
    }

    /// The body's inner checkpoint grid ([`CHECKPOINT_EVERY`]): a cut on it
    /// is one of the marks the one call takes (`runtime::seqstate::marks`)
    /// and cuts its ubatches at, so the cut calls take the one call's
    /// checkpoints, and a part that starts or ends on the grid runs as the
    /// ubatch walk whatever its length (`Body38::resolve_call`), as the one
    /// call's units there do; the walk leaves each position's bits a function
    /// of its own inputs. A call long enough to read whole layers
    /// (`Body38::arm_bulk`) runs them in one go and ubatches in parts, whose
    /// sums of the host's experts differ from the card's in their last bits:
    /// such a prompt's bits are its load's with no other slot at work, and
    /// beside one the parts'. None with an image encoder ([`Seat::media_model`]):
    /// a prompt whose image lies before its last
    /// call would close that call by the fold, where the one call runs its
    /// image and steps its last id (`SeatEngine::prefill_next`).
    fn prompt_quantum(&self) -> Option<NonZeroUsize> {
        if self.media_model().is_some() {
            return None;
        }
        NonZeroUsize::new(CHECKPOINT_EVERY as usize)
    }

    /// One step; under the draft the rows it left waiting walked first
    /// (`MtpDraft::before_step`: a request that continues the held
    /// sequence joins it here when its prompt call is empty).
    fn step(&mut self, last: u32) -> Result<u32, GateError> {
        self.before_call();
        let sel = self.s.selected();
        let next = if let Some(d) = &mut self.dspark {
            let next = self.s.model_mut().step(&[last])?;
            d.stepped(&mut self.s, last, next)?;
            next
        } else {
            self.drafts.step(&mut self.s, sel, last)?
        };
        self.read_ahead(&[next])?;
        self.print_passes()?;
        Ok(next)
    }

    /// [`Q38::step`] that may launch the answer's step before the answer is
    /// read back ([`app::Session::step_ahead`]), on a load that drafts
    /// nothing; a drafting load steps as `step` does. When it launched, the
    /// answer's PLE rows were read with its step, so none is read ahead.
    fn step_ahead(&mut self, last: u32, ahead: bool) -> Result<(u32, serve::Ahead), GateError> {
        if self.drafts.drafts() || self.dspark.is_some() {
            return Ok((self.step(last)?, serve::Ahead::default()));
        }
        self.before_call();
        let (next, did) = self.s.step_ahead(last, ahead)?;
        if !did.launched {
            self.read_ahead(&[next])?;
        }
        self.print_passes()?;
        let (took, launched) = (did.took, did.launched);
        Ok((next, serve::Ahead { took, launched }))
    }

    fn logits_into(&self, row: &mut [f32]) -> Result<(), GateError> {
        Ok(self.s.model().logits_into(row)?)
    }

    /// One step and the target's row of it, read before the step is told
    /// to the draft ([`SlotDrafts::step_with_row`]).
    fn step_row(&mut self, last: u32, row: &mut [f32]) -> Result<u32, GateError> {
        self.before_call();
        let sel = self.s.selected();
        let next = if let Some(d) = &mut self.dspark {
            let next = self.s.model_mut().step(&[last])?;
            self.s.model().logits_into(row)?;
            d.stepped(&mut self.s, last, next)?;
            next
        } else {
            self.drafts.step_with_row(&mut self.s, sel, last, row)?
        };
        self.print_passes()?;
        Ok(next)
    }

    /// What the K/V give-back's resets have restored over the load's life.
    fn gave_back_bytes(&self) -> Option<u64> {
        let body = self.s.model().body("bloomery-serve-qwen38").ok()?;
        Some(body.kv_giveback_stats().fill_bytes)
    }

    /// The session's reset, the selected slot's draft on again: the
    /// residency stays where use has taken it (only [`Seat::residency_reset`]
    /// moves it back, or `--kv-giveback reset` restores demoted slots), and the
    /// other slots' drafts stand as they are.
    fn reset(&mut self) -> Result<(), GateError> {
        let t = Instant::now();
        self.reset_slot()?;
        self.note_giveback(t.elapsed())?;
        self.quiet_boundary()
    }

    /// [`app::Session::residency_reset`], its `residency reset` record on
    /// stderr; `None` without the residency (the server's 501).
    fn residency_reset(&mut self) -> Result<Option<ResidencyReset>, GateError> {
        let Some(r) = self.s.residency_reset()? else {
            return Ok(None);
        };
        record::residency_reset(&r).eprint();
        let n = |v: usize| v as u64;
        Ok(Some(ResidencyReset {
            cancelled: n(r.cancelled),
            copies: n(r.copies),
            diff: n(r.diff),
            dropped_bytes: r.dropped_bytes,
        }))
    }

    /// Every slot's draft record printed ([`SlotDrafts::close`]), then the
    /// tier nodes closed.
    fn close(&mut self) -> Result<(), GateError> {
        if let Some(d) = &mut self.dspark {
            d.close();
        }
        self.drafts.close();
        Ok(self.s.model_mut().close_nodes()?)
    }

    /// The slots' caches backed for the rows of their `next` call
    /// ([`Session::grow_slots`]): one a plain step, the draft's window a pass
    /// ([`SlotDrafts::window_rows`]), whichever rows the pass then runs, and a
    /// prompt call's as the call takes them ([`GpuModel::grow_prompt38`]).
    fn grow(&mut self, slots: &[usize], next: Upcoming) -> Result<(), GateError> {
        let pass = match next {
            Upcoming::Rows(n) => return Ok(self.s.model_mut().grow_prompt38(self.feed, n)?),
            Upcoming::Pass => true,
            Upcoming::Step => false,
        };
        let rows = |slot: usize| match &self.dspark {
            _ if !pass => 1,
            Some(sp) => sp.rows(),
            None => self.drafts.window_rows(slot),
        };
        let asks: Vec<(usize, usize)> = slots.iter().map(|&s| (s, rows(s))).collect();
        Ok(self.s.grow_slots(&asks)?)
    }

    /// The body's pages of the slot ([`Session::yield_room`]).
    fn yield_room(&mut self) -> Result<u64, GateError> {
        Ok(self.s.yield_room()?)
    }

    /// The body's pages of the slots against those of the call
    /// ([`Session::idle_covers`]).
    fn idle_covers(&mut self, ask: RoomAsk, idle: &[usize]) -> Result<bool, GateError> {
        let RoomAsk { slot, rows, shares } = ask;
        Ok(self.s.idle_covers(slot, rows, shares, idle)?)
    }

    /// The prompt call's reads of the planes' host pages
    /// ([`GpuModel::host_reads38`]).
    fn host_reads(&mut self, ask: RoomAsk, idle: &[usize]) -> Result<HostReads, GateError> {
        let call = (ask.slot, ask.rows);
        let of = (self.s.model_mut()).host_reads38(self.feed, call, idle)?;
        Ok(HostReads {
            reads: of.reads,
            held: of.held,
        })
    }

    /// The MTP draft of `slot` sits out to the slot's next request from
    /// position 0, the lookup to its next prompt call
    /// ([`SlotDrafts::sit_out`]), where one row has room
    /// and the window's had none. A window that is one row already, and the
    /// block draft's, whose rows are its block, have no narrower pass.
    fn plain_passes(&mut self, slot: usize) -> Result<bool, GateError> {
        let window = self.drafts.window_rows(slot);
        if self.dspark.is_some() || !narrows(window, || self.s.grow_slots(&[(slot, 1)]))? {
            return Ok(false);
        }
        let sel = self.s.selected();
        self.s.select_slot(slot)?;
        let pos = self.s.pos();
        self.s.select_slot(sel)?;
        self.drafts.sit_out(slot, pos)?;
        if self.drafts.serves_history() {
            // The MTP draft's own record says so (`mtp prompt … skipped=`).
            eprintln!(
                "bloomery-serve-qwen38: slot {slot}: the lookup draft proposes nothing from \
                 position {pos} until the slot's next request: {}",
                runtime::mtp::WINDOW_NO_ROOM
            );
        }
        Ok(true)
    }

    /// Every put runs on the slot after its reset, and each writes the slot's
    /// own stores alone (a share maps another slot's pages, which the reset
    /// gives back whatever the slot reached, `Room::settle_within`):
    /// [`Q38::reset_slot`] clears the stores, the points, the draft's store and
    /// the draft's window, all a put writes.
    fn refused_put_resets(&self) -> bool {
        true
    }

    /// One pass from `last`: under the draft the window of at most its four
    /// rows (the width chooser's cut under `BLOOMERY_MTP_WIDTH=cost`), its
    /// kept tokens and counts; without it one step.
    fn pass(&mut self, last: u32, out: &mut Vec<u32>) -> Result<Drafted, GateError> {
        self.s.model().gpu().begin_round();
        self.before_call();
        let sel = self.s.selected();
        let d = if let Some(sp) = &mut self.dspark {
            sp.pass(&mut self.s, last, out)?
        } else {
            self.drafts.pass(&mut self.s, sel, last, out)?
        };
        self.read_ahead(out)?;
        self.print_passes()?;
        self.print_round(d)?;
        Ok(d)
    }

    /// The most positions one pass runs: the draft's four rows (a window
    /// may run narrower under the width chooser), or one step without it.
    fn pass_rows(&self) -> usize {
        if let Some(sp) = &self.dspark {
            return sp.rows();
        }
        self.drafts.pass_rows(self.s.selected())
    }

    /// One sampled pass from `last` ([`ServedSpark::pass_sampled`] or
    /// [`SlotDrafts::pass_sampled`]): under the draft the draft's window,
    /// each row's id the sampler's draw.
    fn pass_sampled(
        &mut self,
        last: u32,
        history: &mut Vec<u32>,
        sampler: &mut serve::Sampler,
        best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError> {
        self.s.model().gpu().begin_round();
        self.before_call();
        let sel = self.s.selected();
        let d = if let Some(sp) = &mut self.dspark {
            sp.pass_sampled(&mut self.s, last, history, sampler, best, out)?
        } else {
            self.drafts
                .pass_sampled(&mut self.s, sel, last, history, sampler, best, out)?
        };
        self.read_ahead(out)?;
        self.print_passes()?;
        self.print_round(d)?;
        Ok(d)
    }

    /// The sampled pass drafts while the MTP, lookup, or DFlash2 draft runs.
    fn drafts_sampled(&self) -> bool {
        self.drafts.drafts() || self.dspark.is_some()
    }

    /// The lever the binary parsed ([`Q38::stats`]).
    fn step_stats(&self) -> bool {
        self.stats
    }

    /// One round of several slots' plain steps
    /// ([`super::rounds::step_round`]): while the open decided so
    /// ([`Q38::step_pass`]) one pass of the busy rows through
    /// [`super::rounds::step_rows_one_pass`] — laid in slot order, each
    /// row's answer and lent logits row its own, slot 0 left selected; on
    /// an MTP-drafted load each row told to its slot's draft as its step
    /// would be ([`super::rounds::step_rows_drafted`]) — and the call's
    /// `residency pass` records after it. A round that leaves slot 0 out
    /// leaves its waiting hidden rows where its draft reads them
    /// (`Body38::enqueue_slots`).
    fn step_slots(&mut self, rows: &mut [SlotStep]) -> Result<(), String> {
        let one_pass = self.step_pass;
        super::rounds::step_round(
            self,
            one_pass,
            rows,
            |q, rows| {
                // What the fallback loop's per-row step would print at its
                // slot.
                for r in rows.iter() {
                    q.before_call_at(r.slot);
                }
                if q.drafts.mtp() {
                    super::rounds::step_rows_drafted(&mut q.s, rows, &mut q.drafts)
                } else if let Some(l) = q.drafts.history_drafts_mut() {
                    super::rounds::step_rows_history(&mut q.s, rows, l)
                } else {
                    super::rounds::step_rows_one_pass(&mut q.s, rows)
                }
            },
            Q38::print_passes,
        )
    }

    /// One round of several slots' drafted passes
    /// ([`super::rounds::pass_round`]): while the open decided so
    /// ([`Q38::one_pass`]) one pass of the busy rows — every slot's window
    /// verified together through [`super::rounds::pass_rows_one_pass`], the
    /// round cut into passes at the body's `SlotRows::MAX_ROWS`, a slot
    /// whose draft a cut turned off stepped alone before them, and what the
    /// fallback loop's per-row `pass` would print at its slot printed first
    /// else the fallback (a select and a pass a row). A round that leaves
    /// slot 0 out leaves its refresh where its draft reads it
    /// (`Body38::enqueue_slots`). The open decides which loads can run one pass,
    /// so a load without that support never tries it at run time:
    /// a refusal on either path is the server's to die on, never a
    /// fallback. The rows are distinct slots below [`Seat::slots`] (the
    /// engine's own named refusal), a slot whose draft skips rides the pass
    /// as one plain row and an off slot runs its own plain step, so no
    /// row-level fallback exists.
    fn pass_slots(&mut self, rows: &mut [SlotPassRow]) -> Result<(), String> {
        let one_pass = self.one_pass;
        super::rounds::pass_round(
            self,
            one_pass,
            rows,
            |q, rows| {
                // What the fallback loop's per-row `pass` would print at its
                // slot.
                for r in rows.iter() {
                    q.before_call_at(r.slot);
                }
                match q.drafts.history_drafts_mut() {
                    Some(l) => super::rounds::pass_rows_history(&mut q.s, rows, l),
                    None => super::rounds::pass_rows_one_pass(
                        &mut q.s,
                        rows,
                        &mut q.drafts,
                        <Body38 as MtpBody>::WIDTH,
                        0..=<Body38 as MtpBody>::WIDTH,
                    ),
                }
            },
            Q38::print_passes,
        )
    }

    /// The body's rule (`Body38::kept`): every held position, or the
    /// nearest checkpoint at or below `n`, with the rule's sentence when it
    /// keeps less.
    fn keep(&self, n: usize) -> (usize, Option<String>) {
        if let Some(d) = &self.dspark {
            return d.keep(n, self.s.pos(), |m| self.s.keep_query(m));
        }
        self.s.keep_query(n)
    }

    /// The vocabulary's end ids into the session: every drafted window (the
    /// MTP, lookup and DFlash2 drafts', one slot's or a round's) keeps no row
    /// past one it takes (`app::Session::set_answer_ends`), so a drafted
    /// answer that ends on one leaves its steps' sequence and a request that
    /// continues it answers the same bits drafted or not.
    fn answer_ends(&mut self, ids: &[u32]) {
        self.s.set_answer_ends(ids);
    }

    /// Declared (`serve::Engine::steps_answer_tail`, which names the fact):
    /// a pass's rows are the step arm's and a continued request's call is the
    /// ubatch arm's (`Body38::resolve_call`), so no pass keeps a row past a
    /// bounded answer's last id. The gate `gate-gpu-qwen38-serve`'s
    /// `continued_after_an_answer_drafted_or_stepped_answers_the_same_bits`
    /// goes red without it.
    fn steps_answer_tail(&self) -> bool {
        true
    }

    /// [`Seat::keep`] under the MTP draft's break-even ([`Q38::draft_keep`]):
    /// a prefix whose keeping leaves the draft off is granted only at or past
    /// it, which a cut then leaves proposing nothing ([`Seat::rollback`]);
    /// below it nothing is granted, with the rule's sentence, and the server
    /// resets. Without the draft, the body's rule.
    fn keep_for(&self, n: usize, reply: Option<usize>) -> (usize, Option<String>) {
        let (at, why) = self.keep(n);
        let branch = self.draft_keep(at, reply);
        self.branch.borrow_mut()[self.s.selected()] = branch;
        match branch {
            Some(b) if !b.kept => (
                0,
                Some(format!(
                    "under the MTP draft a kept prefix of {at} positions is below the \
                     break-even of {} for a reply of {} tokens: the prompt is prefilled whole \
                     with the draft on",
                    b.break_even, b.reply
                )),
            ),
            _ => (at, why),
        }
    }

    /// The body's commit or its cut to a checkpoint ([`Seat::keep`]
    /// granted it); any other position is refused by name, the body's own
    /// message. A cut under the MTP draft rejoins the slot's draft where the
    /// body kept its side ([`SlotDrafts::rejoin`]; an off draft has none,
    /// [`Q38::rejoins`]); otherwise it prints that the draft proposes nothing
    /// from there ([`DRAFT_OFF_WHY`]).
    fn rollback(&mut self, pos: u32) -> Result<(), GateError> {
        let held = self.s.pos();
        self.s.model_mut().rollback(pos)?;
        if let Some(d) = &mut self.dspark
            && pos < held
        {
            d.moved();
        }
        if self.drafts.mtp() && pos < held {
            let sel = self.s.selected();
            self.cut_line[sel] = None;
            if self.rejoins(sel, pos as usize)? {
                self.drafts.rejoin(sel, pos)?;
            } else {
                self.drafts.turn_off(sel, DRAFT_OFF_WHY)?;
                draft_off(pos, &format!("a cut back from {held}"));
            }
        }
        Ok(())
    }

    /// [`prompt_cuts`] under the seat's feed.
    fn splits(&self, first: usize, end: usize, marks: &[usize]) -> Vec<usize> {
        prompt_cuts(self.feed, first, end, marks)
    }

    /// [`LEAST_RUN`].
    fn least_run(&self) -> usize {
        LEAST_RUN
    }

    /// `/props`' `engine.draft` under the MTP draft: its kind, the draft
    /// file, its width and its resident bytes as the card's `draft`
    /// class.
    fn props(&self, mut p: EngineProps) -> EngineProps {
        p.autotune = Some(self.autotune.clone());
        if let Some(d) = &self.dspark {
            return d.props(p);
        }
        if self.drafts.serves_history() {
            return self.drafts.history_props(p);
        }
        if !self.drafts.drafts() {
            return p;
        }
        if let Some(place) = p.placement.as_mut() {
            for d in place.devices.iter_mut() {
                if d.device.starts_with("GPU") {
                    d.class_bytes.insert("draft".to_owned(), self.draft_bytes);
                }
            }
        }
        p.draft = Some(DraftProps {
            model: self.draft_path.file_name().map_or_else(
                || self.draft_path.display().to_string(),
                |n| n.to_string_lossy().into_owned(),
            ),
            n_max: Some(<Body38 as MtpBody>::WIDTH as u64),
            kind: Some("mtp".to_owned()),
            path: Some(self.draft_path.display().to_string()),
            device: None,
        });
        p
    }

    fn snapshot_size(&mut self) -> Result<Option<u64>, GateError> {
        Ok(Some(self.s.model_mut().seq_save_bytes()?))
    }

    /// The sequence state (`GpuModel::seq_save`, the draft's rows within it)
    /// as the prompt cache holds it, with the draft's side of it
    /// ([`SlotDrafts::park`]) beside the body's.
    fn snapshot(&mut self) -> Result<Arc<dyn Saved>, GateError> {
        let sel = self.s.selected();
        let state = self.s.model_mut().seq_save()?;
        let draft = self.drafts.park(sel)?;
        Ok(Arc::new(Saved38::landed(state, draft).with_put(put38)))
    }

    /// Whether the saves copy on the lane: the seat holds one.
    fn snapshots_async(&self) -> bool {
        self.lane.is_some()
    }

    /// The state's copy begun on the lane (`GpuModel::seq_save_async`), the
    /// draft's side taken beside it; a pool with no room is the server's
    /// `NoRoom` ([`begin`]). Without a lane, the snapshot on the call.
    fn snapshot_begin(&mut self) -> Result<Pending, GateError> {
        let Some(lane) = &self.lane else {
            return Ok(Pending::landed(self.snapshot()?));
        };
        let copy = self
            .s
            .model_mut()
            .seq_save_async(lane)?
            .map(|(state, pending)| (state, Arc::new(pending) as Arc<dyn Landing>));
        let sel = self.s.selected();
        begin_with(copy, || self.drafts.park(sel), Some(put38))
    }

    /// The state put back (`GpuModel::seq_resume`) after the session's reset,
    /// then the draft's side of it ([`put_back`]): the sequence's next call
    /// runs as it would have with no switch between, its draft joining where
    /// it left. Refused by name, before the reset, for a state this seat did
    /// not take or one saved with the draft on put back with it off (or the
    /// other way); the body refuses another model's state or layout.
    fn resume(&mut self, state: &dyn Saved) -> Result<(), GateError> {
        if let Some(file) = state.as_any().downcast_ref::<StateBytes>() {
            return self.resume_bytes(file).map(drop);
        }
        put_back(self, state, WHOSE, |q, body| {
            q.s.model_mut().seq_resume(body).map(|()| body.positions())
        })
        .map(drop)
    }

    /// The first `n` positions the state can be cut to put back after the
    /// session's reset (`GpuModel::seq_resume_prefix`), then the draft's side
    /// of it ([`put_back`]): the sequence's next call runs as it would have
    /// after the whole state's resume and a rollback to the returned position
    /// ([`Seat::rollback`]): a cut short of the state's positions under the
    /// draft rejoins the slot's draft where the body kept its side
    /// ([`SlotDrafts::rejoin`]; a state saved with the draft off has none,
    /// [`Q38::rejoins`]), else leaves it proposing nothing from there
    /// ([`DRAFT_OFF_WHY`]); the line
    /// says so at the slot's next call, unless the server resets the slot
    /// first (its keep is below the break-even, [`Q38::keep_for`]).
    fn resume_prefix(&mut self, state: &dyn Saved, n: usize) -> Result<usize, GateError> {
        if let Some(file) = state.as_any().downcast_ref::<StateBytes>() {
            // A state read from a cache file keeps whole or not at all ([`Keeps::Whole`]).
            if n < file.n_tokens() {
                return Err(GpuError::shape(
                    "qwen38::resume_prefix",
                    format!(
                        "a state read from a cache file of {} positions is put back whole, not \
                         as its first {n}",
                        file.n_tokens()
                    ),
                )
                .into());
            }
            return self.resume_bytes(file);
        }
        let n = u32::try_from(n).unwrap_or(u32::MAX);
        let at = put_back(self, state, WHOSE, |q, body| {
            q.s.model_mut().seq_resume_prefix(body, n)
        })?;
        if self.drafts.mtp() && at < state.n_tokens() {
            let sel = self.s.selected();
            let pos = u32::try_from(at).unwrap_or(u32::MAX);
            if self.rejoins(sel, at)? {
                self.drafts.rejoin(sel, pos)?;
            } else {
                self.drafts.turn_off(sel, DRAFT_OFF_WHY)?;
                let from = state.n_tokens();
                self.cut_line[sel] = Some((
                    pos,
                    format!("a state of {from} positions put back as its first {at}"),
                ));
            }
        }
        Ok(at)
    }

    /// A cache file entry's bytes ([`put38`]'s form, which [`Seat::restore_state`] reads) held as
    /// the state a resume puts back: the header, the PLE histories and the layout against this
    /// load's stores are read and checked now ([`GpuModel::seq_restore_head`]), the model, the
    /// card and the slot's draft untouched; the arrays are read when the state is resumed. Refused
    /// by name for bytes of another model or layout, or of other positions than the entry's.
    fn read_saved(
        &mut self,
        state: Vec<u8>,
        n_tokens: usize,
    ) -> Result<Arc<dyn Saved>, StateError> {
        {
            let mut input: &[u8] = &state;
            let mut r = bytes::Take::new(&mut input);
            let head = self
                .s
                .model_mut()
                .seq_restore_head(&mut r)
                .map_err(byte_failure)?;
            if head.positions() as usize != n_tokens {
                return Err(StateError::Format(format!(
                    "the state holds {} positions; the entry says {n_tokens}",
                    head.positions()
                )));
            }
        }
        Ok(Arc::new(StateBytes::new(n_tokens, state, Keeps::Whole)))
    }

    /// The selected slot's state as [`Seat::snapshot`] takes it, in its
    /// byte form: the body's (`GpuModel::seq_put`, the bytes [`Seq38::put`]
    /// writes, copied from the card a bounded chunk at a time), then the
    /// draft's side ([`ParkedDraft::put`]); the bytes written. The body's
    /// part carries the sequence's images.
    fn save_state(&mut self, out: &mut dyn Write) -> Result<u64, StateError> {
        let failed = |e: GateError| seat_failure(&*e, "a slot save".to_owned());
        let sel = self.s.selected();
        let draft = self.drafts.park(sel).map_err(failed)?;
        let mut w = bytes::Put::new(out);
        self.s.model_mut().seq_put(&mut w).map_err(byte_failure)?;
        ParkedDraft::put(draft.as_ref(), &mut w, arena_code, &OFF_WHYS).map_err(byte_failure)?;
        w.flush().map_err(byte_failure)?;
        Ok(w.bytes())
    }

    /// The state [`Seat::save_state`] wrote, put back into the selected slot
    /// as it is read, never held whole on the host
    /// ([`restore_streamed`]): the header, the PLE histories and the layout
    /// against the stores are read and checked first ([`GpuModel::seq_restore_head`]),
    /// a refusal there leaving the session and the slot's draft untouched;
    /// then the session is reset and the slot's draft started over, the
    /// arrays go to the card a bounded chunk at a time
    /// ([`GpuModel::seq_restore_arrays`]), and the draft's side follows them
    /// in the stream: it is read, and refused by name for one saved under
    /// another draft ([`SlotDrafts::takes`]), an id past the vocabulary or
    /// rows waiting that the state's arenas do not hold
    /// ([`ParkedDraft::check`]). A refusal there, a stream that ends or
    /// fails or goes on past the state, and a draft side the body cannot take
    /// leave the session reset (the server resets the slot then); the
    /// session stands at the state's positions and the draft's side joins the
    /// slot's next call where it left only once the stream ended where it
    /// must ([`GpuModel::seq_restore_stand`], [`SlotDrafts::unpark`]). The
    /// file does not name the MTP draft's weights: a draft file other than the
    /// save's drafts from the saved store, which the target's verify keeps
    /// correct at a lower acceptance.
    fn restore_state(&mut self, input: &mut dyn Read) -> Result<usize, StateError> {
        let mut r = bytes::Take::new(input);
        let sel = self.s.selected();
        let Q38 { s, drafts, .. } = self;
        let drafts = RefCell::new(drafts);
        let named = |e: GateError| bytes::refused(format!("a slot restore: {e}"));
        let n = restore_streamed(
            s,
            &mut r,
            |s, r| s.model_mut().seq_restore_head(r),
            |s, r, head| {
                let mut drafts = drafts.borrow_mut();
                drafts.restart(sel).map_err(named)?;
                let model = s.model_mut();
                let rows = model.seq_restore_arrays(r, head)?;
                let side = ParkedDraft::take(r, arena_of, &OFF_WHYS)?;
                drafts.takes(side.as_ref()).map_err(named)?;
                if let Some(side) = &side {
                    let vocab = model.n_vocab().map_err(bytes::Fail::card)?;
                    side.check(vocab, head.positions(), |walk, at, pos0| {
                        rows.check_draft_rows(walk, at, pos0)
                    })?;
                }
                Ok((rows, side))
            },
            |s, head, (rows, side)| {
                let n = s.model_mut().seq_restore_stand(head, rows)?;
                drafts
                    .borrow_mut()
                    .unpark(sel, side.as_ref())
                    .map_err(named)?;
                Ok(n)
            },
        )
        .map_err(byte_failure)?;
        Ok(n as usize)
    }

    /// The body's share rule (`GpuModel::seq_share_point`): the nearest
    /// point of slot `from`'s sequence at or below `n` the selected slot can
    /// stand at, where under the MTP draft the draft rejoins.
    fn share_keep(&self, from: usize, n: usize) -> usize {
        let n = u32::try_from(n).unwrap_or(u32::MAX);
        self.s.model().seq_share_point(from, n) as usize
    }

    /// Slot `from`'s prefix onto the selected slot after the session's reset
    /// of it and its draft (`GpuModel::seq_share_prefix`): the selecting
    /// stores' rows and the draft's store rows held on slot `from`'s pages,
    /// the recurrent stores from its point. Under the MTP draft the slot's
    /// draft rejoins at the point ([`SlotDrafts::rejoin`]), which the share
    /// rule grants only where the body keeps the draft's side there; a share
    /// that kept none is refused by name.
    fn share_prefix(&mut self, from: usize, n: usize) -> Result<SharedPrefix, GateError> {
        let n = u32::try_from(n).unwrap_or(u32::MAX);
        self.reset_selected()?;
        let (at, moved) = self.s.model_mut().seq_share_prefix(from, n)?;
        let sel = self.s.selected();
        if self.drafts.mtp() {
            if !self.rejoins(sel, at as usize)? {
                return Err(GpuError::shape(
                    "qwen38::share_prefix",
                    format!(
                        "slot {sel}: the share of slot {from}'s first {at} positions kept no side \
                         of the MTP draft"
                    ),
                )
                .into());
            }
            self.drafts.rejoin(sel, at)?;
        }
        Ok(SharedPrefix {
            positions: at as usize,
            mapped_bytes: moved.mapped as u64,
            copied_bytes: moved.copied as u64,
        })
    }

    /// A prefix kept less of than shared is a `cache reuse` record; every
    /// other note of the prompt cache prints as its line.
    fn note(note: &CacheNote) {
        note_line("bloomery-serve-qwen38", note);
    }
}

#[cfg(test)]
mod tests {
    use super::draft_store_short;
    use super::narrows;
    use super::parse_args;
    use super::pooled_growth_short;
    use super::ubatch_rule;
    use bloomery_gpu::GpuError;
    use bloomery_gpu::arch::qwen3moe::ubatch::UBATCH;

    /// A refused window goes on as one row where the card has a page for that row, and not where
    /// the window was one row already, which asks nothing, or the row has no page either; a
    /// failure of another kind stays one. Mutants: the row not asked for (the third answer), its
    /// refusal taken for the engine's failure (an error there), every failure taken for a refusal
    /// (the last).
    #[test]
    fn a_window_with_no_page_goes_on_as_one_row_where_that_has_one() {
        let state = || GpuError::state("a step", "a sound model");
        let refused = || {
            Err(app::SessionError::from(GpuError::SlotRoom {
                slot: 1,
                source: Box::new(state()),
            }))
        };
        assert!(!narrows(1, || unreachable!("one row already")).unwrap());
        assert!(narrows(4, || Ok(())).unwrap());
        assert!(!narrows(4, refused).unwrap());
        assert!(narrows(4, || Err(state().into())).is_err());
    }

    /// The draft's stores ask the card only as far as it holds them: the whole of every slot's
    /// store less what is mapped, short by the bytes past the free ones, and nothing when the
    /// free bytes cover the growth.
    #[test]
    fn the_drafts_store_growth_is_short_only_past_the_cards_free_bytes() {
        let whole = 256 << 20;
        // six slots whose stores are 256 MiB whole
        assert_eq!(
            draft_store_short(6, (whole, 0), 1 << 20),
            Some((6 * whole, 6 * whole - (1 << 20)))
        );
        assert_eq!(draft_store_short(6, (whole, 16 << 20), 2 << 30), None);
        assert_eq!(draft_store_short(6, (whole, 0), 6 * whole), None);
        assert_eq!(
            draft_store_short(6, (whole, 0), 6 * whole - 1),
            Some((6 * whole, 1))
        );
        assert_eq!(
            draft_store_short(1, (whole, whole), 0),
            None,
            "a store already whole asks nothing"
        );
    }

    /// The pooled keys' growth is short only past the free bytes, and never where a machine frees
    /// expert bytes for it.
    #[test]
    fn the_pooled_keys_growth_is_short_only_without_a_machine_past_the_free_bytes() {
        assert_eq!(pooled_growth_short(None, 0), None, "a machine's load");
        assert_eq!(pooled_growth_short(Some(5), 5), None, "held to the byte");
        assert_eq!(pooled_growth_short(Some(6), 5), Some((6, 1)), "one past");
    }

    /// The open's round shape is the body's fact: Qwen3.8's body settles a
    /// partial keep, so the MTP windows and the lookup's verify several slots
    /// together, and a window its pass of several slots holds once does not.
    /// Mutants: drop `SETTLES_PARTIAL_KEEP` from `bind::verifies_slots`, or
    /// `> 1` as `>= 1`.
    #[test]
    fn drafted_rounds_are_one_pass_by_what_body38_verifies() {
        use super::{Body38, LOOKUP_ROWS, MtpBody};
        use bloomery_gpu::model::{SlotRows, slots_a_pass};
        use bloomery_gpu_gates::bind::{Pass, verifies_slots};
        for rows in [<Body38 as MtpBody>::VERIFY_ROWS, LOOKUP_ROWS] {
            assert!(verifies_slots::<Body38>(rows), "{rows} rows");
            assert_eq!(Pass::of_body::<Body38>(2, true, Some(rows)), Pass::One);
            assert_eq!(Pass::of_body::<Body38>(2, false, Some(rows)), Pass::Turns);
        }
        let held_once = (1..=<Body38 as SlotRows>::MAX_ROWS)
            .find(|&r| slots_a_pass::<Body38>(r) == 1)
            .expect("a window of the pass's rows fills it");
        assert!(!verifies_slots::<Body38>(held_once));
    }

    /// Saved arena codes stay fixed; both parked arena fields refuse rows
    /// the state does not carry. Mutant: accept Ubatch in `arena_of`.
    #[test]
    fn parked_arenas_keep_their_codes_and_refuse_uncarried_rows() {
        use super::{OFF_WHYS, ParkedDraft, TargetRows, arena_code, arena_of, bytes};

        assert_eq!(
            [TargetRows::Step, TargetRows::Pass, TargetRows::Ubatch].map(arena_code),
            [0, 1, 2],
            "saved files keep these arena codes"
        );
        assert_eq!(
            [arena_of(0), arena_of(1)],
            [
                Some((TargetRows::Step, 1)),
                Some((TargetRows::Pass, super::Prompt38::PASS_ROWS))
            ],
            "the reader uses the carried arenas' physical capacities"
        );
        for refresh in [true, false] {
            for code in 0..=u8::MAX {
                let mut b = Vec::new();
                let mut w = bytes::Put::new(&mut b);
                w.one(1u8).unwrap(); // MTP draft side.
                w.one(u8::from(refresh)).unwrap();
                if refresh {
                    w.array(&[7u32]).unwrap();
                    w.one(3u32).unwrap();
                    w.one(code).unwrap();
                    w.count(0).unwrap();
                    w.one(0u8).unwrap(); // No last unit.
                } else {
                    w.one(1u8).unwrap(); // Last unit.
                    w.one(code).unwrap();
                    w.count(1).unwrap();
                }
                w.one(0u8).unwrap(); // No skip.
                w.one(0u8).unwrap(); // Draft on.
                w.flush().unwrap();
                let mut input = b.as_slice();
                let mut r = bytes::Take::new(&mut input);
                let back = ParkedDraft::take(&mut r, arena_of, &OFF_WHYS);
                if code < 2 {
                    let back = back.expect("a carried arena");
                    r.end().unwrap();
                    let mut out = Vec::new();
                    let mut w = bytes::Put::new(&mut out);
                    ParkedDraft::put(back.as_ref(), &mut w, arena_code, &OFF_WHYS).unwrap();
                    w.flush().unwrap();
                    assert_eq!(out, b, "a carried arena keeps the parked state's bytes");
                } else {
                    let e = back.expect_err("an uncarried arena").to_string();
                    assert!(
                        e.contains(&format!("a parked draft's arena of code {code}")),
                        "{e}"
                    );
                }
            }
        }
    }

    /// The seat reads the ubatch flag under both of llama-server's spellings
    /// (`LLAMA_ARG_UBATCH` reaches it as `--ubatch-size`), and the size it
    /// takes is the flag's over `BLOOMERY_QWEN3_UBATCH`; a value that is not a
    /// number, and a size outside the engine's, is refused naming the flag.
    #[test]
    fn the_ubatch_flag_is_read_and_its_size_refused_outside_the_engines() {
        let args = |f: &str, v: &str| [f.to_owned(), v.to_owned()];
        for f in ["-ub", "--ubatch-size"] {
            let a = parse_args(&args(f, "48")).unwrap_or_else(|e| panic!("{f}: {e}"));
            assert_eq!(a.ubatch, Some(48), "{f}");
        }
        let Err(e) = parse_args(&args("-ub", "4k")) else {
            panic!("4k is no size");
        };
        assert!(e.to_string().starts_with("-ub \"4k\": "), "{e}");
        let size = |flag| ubatch_rule(flag).map(|r| r.asked().map(|a| a.size));
        assert_eq!(size(Some(48)).expect("in range"), Some(48));
        assert_eq!(size(Some(UBATCH)).expect("the cap"), Some(UBATCH));
        for bad in [0, UBATCH + 1] {
            let e = size(Some(bad)).expect_err("outside 1..=UBATCH").to_string();
            assert!(
                e.contains(&format!(
                    "--ubatch-size {bad} is not a ubatch size in 1..={UBATCH}"
                )),
                "{e}"
            );
        }
    }

    /// `check` refuses a `--cache-type-k` word the cache does not take, before
    /// `--hf` fetches the model, and passes both words it takes.
    /// FAIL-first: drop the `KvChoice::asked` call from `check` and `q4` passes.
    #[test]
    fn check_refuses_a_cache_word_before_the_model() {
        let check =
            |w: &str| super::check(&["--cache-type-k".to_owned(), w.to_owned()], false, true);
        for w in ["f16", "q8_0", "hq4_1", "q4_1", "hq4", "q4_0", "hq3", "q3_0"] {
            check(w).unwrap_or_else(|e| panic!("{w}: {e}"));
        }
        super::check(
            &[
                "-ctk".to_owned(),
                "q8_0".to_owned(),
                "-ctv".to_owned(),
                "hq4".to_owned(),
            ],
            false,
            true,
        )
        .expect("mixed -ctk/-ctv");
        let Err(e) = check("q4") else {
            panic!("q4 is no cache word");
        };
        assert!(
            e.to_string().contains("--cache-type-k takes") && e.to_string().contains("\"q4\""),
            "{e}"
        );
    }
    fn seat_plan_inputs() -> (super::PlanInputs, super::Folder38, super::Place38) {
        use super::Place38;
        use bloomery_gpu_gates::generate::Place;
        use gguf::write::{Layout, TensorDecl};
        use model::arch::models::{
            Act, Arch, ChatSpec, Ffn, Gqa, LayerSpec, Mixer, ModelSpec, OutGate, Residual, Rope,
            RopeMode,
        };
        use model::arch::qwen35moe::place::{KvLayout, PlanInputs};
        use model::placement::{
            ModelTensor, ModelTensors, Role, RowTableSource,
            workstation::{DeviceInfo, HostRead},
        };

        let tensor = ModelTensor {
            name: "blk.0.attn_norm.weight".to_string(),
            shard: 0,
            layer: Some(0),
            role: Role::Attention,
            ty: gguf::GgmlType::F32,
            dims: vec![2560],
            file_bytes: 2560 * 4,
            gathered_rows: None,
        };
        // A head the card reads, of the model's width and vocabulary, so the passes' heads
        // (`placement::heads`) that a plan of several slots or a draft counts have a form to
        // size. The folder's header keeps its one tensor: its part source reads what it holds.
        let head = ModelTensor {
            name: "output.weight".to_string(),
            shard: 0,
            layer: None,
            role: Role::Head,
            ty: gguf::GgmlType::Q8_0,
            dims: vec![2560, 8],
            file_bytes: 2560 / 32 * 34 * 8,
            gathered_rows: None,
        };
        let layout = Layout::new(
            &[],
            vec![TensorDecl {
                name: tensor.name.clone(),
                dims: tensor.dims.clone(),
                type_id: tensor.ty.as_u32(),
                nbytes: tensor.file_bytes,
            }],
        )
        .expect("the header");
        let header = || gguf::Split::header_only("seat-test".into(), &layout).expect("the header");
        let folder = super::Folder38::with(header(), header(), None);
        let spec = ModelSpec {
            arch: Arch::Qwen4Exp,
            hidden: 2560,
            vocab: 8,
            ctx_train: 262_144,
            rms_eps: 1e-6,
            layers: vec![LayerSpec {
                mixer: Mixer::Gqa(Gqa {
                    heads: 1,
                    kv_heads: 1,
                    head_dim: 8,
                    value_dim: 8,
                    rope: Rope {
                        mode: RopeMode::NormTail,
                        dims: 8,
                        base: 1e4,
                        yarn: None,
                        factors: false,
                    },
                    qk_norm: false,
                    o_norm: false,
                    out_gate: OutGate::None,
                    select: None,
                    window: None,
                    sinks: false,
                    value_scale: None,
                }),
                ffn: Ffn::Dense {
                    ff: 640,
                    act: Act::SwiGlu { limit: None },
                },
                residual: Residual::Plain,
                extras: Vec::new(),
            }],
            mtp: Vec::new(),
            hc: None,
            engram: None,
            encoder: None,
            logit_epilogue: None,
            chat: ChatSpec {
                pre: String::new(),
                template: None,
                tools: None,
                reasoning: None,
            },
            loop_: None,
        };
        let inputs = PlanInputs {
            kv: KvLayout::of_spec(&spec).expect("the stores"),
            spec,
            model: ModelTensors {
                tensors: vec![tensor, head],
                layers: 1,
                experts: 8,
                experts_used: 2,
                bf16_words: |_| false,
                dense_slab: None,
            },
            room: (u64::MAX, HostRead::Given),
            row_source: RowTableSource::Parts,
            arena: None,
            kv_host_page: None,
            captures: None,
        };
        let card = DeviceInfo {
            ordinal: 0,
            name: "GB10".to_string(),
            total_bytes: 32 << 30,
            free_bytes: 32 << 30,
            integrated: true,
            uuid: [1; 16],
            pci_bus: "0000:01:00.0".to_string(),
            held_by: None,
            compute_capability: Some((12, 1)),
            granule_bytes: None,
        };
        let place = Place38::of(
            Place::parse("0")
                .expect("a card")
                .on(&[card])
                .expect("census"),
        );
        (inputs, folder, place)
    }

    fn seat_plans<'a>(
        inputs: &'a super::PlanInputs,
        place: super::Place38,
        levers: &'a model::placement::PlanLevers,
        mtp: Option<&'a super::MtpInputs>,
        folder: Option<&'a super::Folder38>,
    ) -> super::Plans<'a> {
        super::Plans {
            inputs,
            place,
            levers,
            mtp,
            folder,
            experts: super::Experts::Host,
            slots: 1,
            feed: super::Feed38 {
                prompt: super::Prompt38::Auto,
                traced: false,
            },
            ubatch: 1,
            floor: None,
        }
    }

    /// The slot search runs the real planner: one drafted slot holds a four-column arena,
    /// while its larger candidates need eight columns. Host limits bound candidates too;
    /// metadata errors still escape. Passing the per-slot context as the total loses the split.
    #[test]
    fn auto_slots_keep_the_fitting_drafted_plan() {
        use super::{Plans, auto38};
        use model::arch::models::{
            Act, Ffn, HcKind, HcSpec, Mixer, Moe, MtpDraft, MtpHeadNorm, MtpInput, MtpSource,
            Residual, Router, Score, Shared,
        };
        use model::arch::qwen35moe::place::{FileTensor, MtpInputs, mtp_tensors};
        use model::placement::workstation::{HostNeed, HostRead};
        use model::placement::{ArenaFloor, ModelTensor, PlacementError, Role};

        let (mut inputs, _, _) = seat_plan_inputs();
        let place = super::Place38::of(bloomery_gpu_gates::generate::Place::Gate);
        inputs.spec.layers[0].ffn = Ffn::Moe(Moe {
            experts: 512,
            top_k: 10,
            expert_ff: 640,
            latent: None,
            pre_exp_norm: false,
            post_exp_norm: None,
            sum_norm: false,
            act: Act::SwiGlu { limit: None },
            router: Router {
                score: Score::Softmax,
                bias: false,
                norm: model::arch::models::RouterNorm::SelectedSum,
                scale: 1.0,
                hash: false,
                groups: None,
            },
            shared: Some(Shared {
                ff: 640,
                act: Act::SwiGlu { limit: None },
                sigmoid_gate: true,
                out_norm: None,
            }),
        });
        inputs.spec.hc = Some(HcSpec {
            streams: 4,
            kind: HcKind::Gated { rank: 320 },
        });
        inputs.spec.layers[0].residual = Residual::Hc;
        if let Mixer::Gqa(g) = &mut inputs.spec.layers[0].mixer {
            g.head_dim = 32;
            g.value_dim = 32;
            g.rope.dims = 32;
        }
        inputs.model.experts = 512;
        inputs.model.experts_used = 10;
        inputs.model.tensors.push(ModelTensor {
            name: "blk.0.ffn_gate_exps.weight".to_owned(),
            shard: 0,
            layer: Some(0),
            role: Role::RoutedExperts,
            ty: gguf::GgmlType::Q4_K,
            dims: vec![2560, 24_576, 512],
            file_bytes: 512 * 24_576 * 10 * 144,
            gathered_rows: None,
        });
        let draft = MtpDraft {
            source: MtpSource::InFile { layer: 1 },
            layer: inputs.spec.layers[0].clone(),
            index: 1,
            hidden: inputs.spec.hidden,
            vocab: inputs.spec.vocab,
            rms_eps: inputs.spec.rms_eps,
            hc: inputs.spec.hc,
            input: MtpInput::Streams,
            head_norm: MtpHeadNorm::HcHead,
            head_rows: model::arch::models::headpick::HeadSet::Full,
        };
        inputs.spec.layers = vec![inputs.spec.layers[0].clone(); 4];
        inputs.kv =
            model::arch::qwen35moe::place::KvLayout::of_spec(&inputs.spec).expect("the stores");
        inputs.model.layers = 4;
        let routed = inputs
            .model
            .tensors
            .last()
            .expect("the routed stack")
            .clone();
        for layer in 1..4 {
            inputs.model.tensors.push(ModelTensor {
                name: format!("blk.{layer}.ffn_gate_exps.weight"),
                layer: Some(layer),
                ..routed.clone()
            });
        }
        let file = mtp_tensors(&draft)
            .expect("the draft's program")
            .into_iter()
            .filter_map(|t| {
                t.form.clone().map(|(ty, dims)| {
                    let nbytes = dims.iter().product::<u64>() / ty.blck_size().expect("block")
                        * ty.type_size().expect("type");
                    FileTensor {
                        name: t.name(1),
                        shard: 0,
                        ty,
                        dims,
                        nbytes,
                    }
                })
            })
            .collect::<Vec<_>>();
        let mtp = MtpInputs::from_parts(draft, &file).expect("the draft's inputs");
        let levers = model::placement::PlanLevers::default();
        // Both discrete placements fit before reads; the plain folder load fits exactly,
        // while the draft's checkpoint rows push its load past the same host boundary.
        {
            let (mut inputs, folder, _) = seat_plan_inputs();
            inputs.spec.ctx_train = 4096;
            let (plain_need, reads) = seat_plans(&inputs, place, &levers, None, Some(&folder))
                .read(4096, |p| {
                    assert_eq!(p.host.nvme_arena_bytes, 0);
                    (
                        HostNeed::of(p, 0).bytes(),
                        folder.least_reads(p, super::CARD38).expect("part reads"),
                    )
                })
                .expect("the plain placement")
                .1;
            let drafted_need = seat_plans(&inputs, place, &levers, Some(&mtp), None)
                .read(4096, |p| {
                    assert_eq!(p.host.nvme_arena_bytes, 0);
                    HostNeed::of(p, 0).bytes()
                })
                .expect("the drafted placement")
                .1;
            assert!(drafted_need > plain_need);
            assert!(reads > drafted_need - plain_need);
            inputs.room = (plain_need + reads, HostRead::Given);
            let plain = seat_plans(&inputs, place, &levers, None, Some(&folder));
            super::ctx38(&plain, None).expect("the plain folder load fits exactly");
            let drafted = seat_plans(&inputs, place, &levers, Some(&mtp), Some(&folder));
            seat_plans(&inputs, place, &levers, Some(&mtp), None)
                .holds(4096)
                .expect("the drafted placement fits before reads");
            let e = super::ctx38(&drafted, None)
                .err()
                .expect("the drafted folder load is short");
            let short = e
                .downcast_ref::<model::placement::workstation::HostShort>()
                .expect("a discrete host shortage");
            assert!(short.pool_short().is_none());
            assert_eq!(
                auto38(&drafted, None).expect("one slot lets the draft yield"),
                (1, None)
            );
            let chosen = super::draft_yield::<super::PlaceError, _, _>(
                true,
                Err::<super::Ctx38, _>(e),
                |_| panic!("the drafted load is short"),
                || {
                    let chosen = super::ctx38(&plain, None)?;
                    let bytes = mtp.card_bytes_of(u64::try_from(chosen.ctx)?, plain.slots)?;
                    let ctx = chosen.ctx;
                    Ok((chosen, ctx, bytes))
                },
            )
            .expect("the draft yields to the fitting plain folder load");
            assert!(matches!(
                chosen,
                super::DraftYield::Yield(super::Ctx38 { ctx: 4096, .. }, _)
            ));
        }
        let (room, arena) = seat_plans(&inputs, place, &levers, Some(&mtp), None)
            .read(4096, |p| {
                let floor = ArenaFloor::of(p).expect("the resident arena floor");
                assert_eq!(floor.columns, 4);
                (
                    HostNeed::of(p, 0).bytes() - p.host.expert_bytes / 32,
                    floor.bytes,
                )
            })
            .expect("the resident plan")
            .1;
        inputs.room = (room, HostRead::Given);
        inputs.arena = Some(arena);
        seat_plans(&inputs, place, &levers, Some(&mtp), None)
            .holds(4096)
            .expect("one drafted slot fits");
        let e = Plans {
            slots: 5,
            ..seat_plans(&inputs, place, &levers, Some(&mtp), None)
        }
        .holds(4096)
        .expect_err("five slots need eight columns");
        assert!(
            matches!(
                e.downcast_ref::<super::PlaceError>(),
                Some(super::PlaceError::Placement(
                    PlacementError::NvTierArenaUnder { .. }
                ))
            ),
            "{e}"
        );
        assert_eq!(
            auto38(
                &seat_plans(&inputs, place, &levers, Some(&mtp), None),
                Some(4096)
            )
            .expect("keep one"),
            (1, Some(4096))
        );
        inputs.arena = Some(2 * arena);
        assert_eq!(
            auto38(
                &seat_plans(&inputs, place, &levers, Some(&mtp), None),
                Some(4096)
            )
            .expect("all fit"),
            (8, Some(32_768))
        );

        // At the one-slot host floor the next candidate can exhaust either the room
        // left for a set arena, or the host floor itself with the arena unset.
        for given in [Some(2 * arena), None] {
            inputs.arena = given;
            inputs.room = (0, HostRead::Given);
            let e = seat_plans(&inputs, place, &levers, Some(&mtp), None)
                .holds(4096)
                .expect_err("no host room");
            let Some(super::PlaceError::Placement(PlacementError::HostRoomFloor { floor, .. })) =
                e.downcast_ref::<super::PlaceError>()
            else {
                panic!("not the host floor: {e}");
            };
            inputs.room = (*floor + given.unwrap_or(0), HostRead::Given);
            seat_plans(&inputs, place, &levers, Some(&mtp), None)
                .holds(4096)
                .expect("one slot fits at its host boundary");
            let e = Plans {
                slots: 5,
                ..seat_plans(&inputs, place, &levers, Some(&mtp), None)
            }
            .holds(4096)
            .expect_err("more slots pass the boundary");
            match (given, e.downcast_ref::<super::PlaceError>()) {
                (
                    Some(_),
                    Some(super::PlaceError::Placement(PlacementError::NvTierArena { .. })),
                )
                | (
                    None,
                    Some(super::PlaceError::Placement(PlacementError::HostRoomFloor { .. })),
                ) => {}
                _ => panic!("not the expected host refusal: {e}"),
            }
            assert_eq!(
                auto38(
                    &seat_plans(&inputs, place, &levers, Some(&mtp), None),
                    Some(4096)
                )
                .expect("keep the fitting slot"),
                (1, Some(4096))
            );
        }

        // Unset, a drafted default the host floor refuses while the plain one holds is the
        // one-slot default's: its draft yield serves the plain plan.
        inputs.arena = None;
        inputs.spec.ctx_train = 4096;
        inputs.room = (0, HostRead::Given);
        let e = seat_plans(&inputs, place, &levers, None, None)
            .holds(4096)
            .expect_err("no host room");
        let Some(super::PlaceError::Placement(PlacementError::HostRoomFloor { floor, .. })) =
            e.downcast_ref::<super::PlaceError>()
        else {
            panic!("not the host floor: {e}");
        };
        inputs.room = (*floor, HostRead::Given);
        super::ctx38(&seat_plans(&inputs, place, &levers, None, None), None)
            .expect("the plain default holds");
        let drafted = seat_plans(&inputs, place, &levers, Some(&mtp), None);
        // PIN(2026-12-05): the NVMe tier's floor over the room is a short host for the default's
        // search (`PlanRefusal::short` folds `host_room_short`), so a drafted default whose least
        // context (here its only one: `ctx_train` 4096) passes the floor ends as the common
        // `FloorShort` naming the host, which `holds_no_ctx` reads for the draft's yield below;
        // was the plan's own `HostRoomFloor` refusal, which ended the start before any context
        // below the target was asked. FAIL-first: a `short` that leaves out `host_room_short`
        // returns that refusal (`PlaceError`), red on the `FloorShort` downcast.
        let e = super::ctx38(&drafted, None)
            .err()
            .expect("the drafted default passes the host floor");
        assert!(
            e.downcast_ref::<bloomery_gpu_gates::generate::FloorShort>()
                .is_some_and(|f| {
                    f.short.on == model::placement::ctx_ask::Side::Host
                        && f.short.need > f.short.room
                }),
            "{e}"
        );
        assert_eq!(
            auto38(&drafted, None).expect("the draft yield answers it"),
            (1, None)
        );

        inputs.room = (u64::MAX, HostRead::Given);
        let target = Plans {
            experts: super::Experts::Card,
            floor: Some(inputs.model.experts),
            ..seat_plans(&inputs, place, &levers, Some(&mtp), None)
        };
        let chosen = super::ctx38(&target, None).expect("the plain target fits");
        assert!(matches!(chosen.rule, super::Rule::Target));
        assert!(
            chosen.unmet.is_some(),
            "the card cannot hold every expert in every layer"
        );
        let (slots, total) = auto38(&target, None).expect("the unmet floor does not bound slots");
        assert!(slots > 1);
        assert_eq!(total, None);

        for slot_ctx in [Some(4096), None] {
            let e = auto38(
                &Plans {
                    ubatch: 0,
                    ..seat_plans(&inputs, place, &levers, Some(&mtp), None)
                },
                slot_ctx,
            )
            .expect_err("a configuration error is no capacity limit");
            assert!(
                matches!(
                    e.downcast_ref::<super::PlaceError>(),
                    Some(super::PlaceError::Ubatch { .. })
                ),
                "{e}"
            );
        }
        inputs.model.tensors[0].ty = gguf::GgmlType::Unknown(999);
        let e = auto38(
            &seat_plans(&inputs, place, &levers, Some(&mtp), None),
            Some(4096),
        )
        .expect_err("an unsupported model is no capacity limit");
        assert!(
            matches!(
                e.downcast_ref::<super::PlaceError>(),
                Some(super::PlaceError::Placement(
                    PlacementError::NoCardFormat { .. }
                ))
            ),
            "{e}"
        );
    }

    /// A folder's part reads beside additional slots can exhaust a discrete host's room;
    /// those candidates are short too, even though a shorter context is not their remedy.
    #[test]
    fn auto_slots_keep_the_fitting_host_plan() {
        use super::{Plans, auto38};
        use model::placement::workstation::{HostNeed, HostRead, HostShort};
        let (mut inputs, folder, _) = seat_plan_inputs();
        let place = super::Place38::of(bloomery_gpu_gates::generate::Place::Gate);
        let levers = model::placement::PlanLevers::default();
        let target = seat_plans(&inputs, place, &levers, None, None);
        assert!(matches!(
            super::ctx38(&target, None).expect("the target fits").rule,
            super::Rule::Target
        ));
        assert_eq!(
            auto38(&target, None).expect("count slots at the default target"),
            (8, None)
        );
        let room = seat_plans(&inputs, place, &levers, None, Some(&folder))
            .read(4096, |p| {
                HostNeed::of(p, 0).bytes()
                    + folder.least_reads(p, super::CARD38).expect("part reads")
            })
            .expect("the resident plan")
            .1;
        inputs.room = (room, HostRead::Given);
        seat_plans(&inputs, place, &levers, None, Some(&folder))
            .holds(4096)
            .expect("one slot fits exactly");
        let e = Plans {
            slots: 5,
            ..seat_plans(&inputs, place, &levers, None, Some(&folder))
        }
        .holds(4096)
        .expect_err("more slots exhaust the host");
        let short = e
            .downcast_ref::<HostShort>()
            .expect("a host capacity refusal");
        assert!(short.pool_short().is_none(), "the host is discrete");
        assert_eq!(
            auto38(
                &seat_plans(&inputs, place, &levers, None, Some(&folder)),
                Some(4096)
            )
            .expect("keep one"),
            (1, Some(4096))
        );
    }

    /// A default context leaves the residency its experts only where a word
    /// runs the machine with experts on the card: a set `mid` word asks its
    /// own least, and unset, the rule's least where it runs on the plan (the
    /// stage plan (a) or (b′), no route trace and no step feed).
    /// FAIL-first: a floor that reads a set lever as unset (`set` ignored),
    /// or asks one of `off`, the gate placement, a traced or step-fed run or
    /// the host's experts turns a row red.
    #[test]
    fn a_default_context_leaves_the_residency_its_experts_only_where_it_runs() {
        use bloomery_gpu_gates::generate::Place;
        use model::arch::qwen35moe::place::Experts;

        use super::{Feed38, Place38, Prompt38, Residency, default_floor};

        let batch = Feed38 {
            prompt: Prompt38::Auto,
            traced: false,
        };
        let a = Place38::A;
        let least = bloomery_levers::residency38_least_fewest();
        assert_eq!(
            default_floor(a, batch, Experts::Card, None),
            Some(least),
            "the unset word on plan (a) with experts on the card runs the machine"
        );
        let word = "mid-p3-s1-unhosted";
        let mid = Some((Residency::parse_asking(word).expect("a mid word"), word));
        assert_eq!(
            default_floor(a, batch, Experts::Card, mid),
            Some(5),
            "a set mid word asks its own P, its spare and one that moves"
        );
        let off = Some((Residency::Off, "off"));
        for (place, feed, experts, set) in [
            (a, batch, Experts::Host, mid),
            (a, batch, Experts::Card, off),
            (a, batch, Experts::Host, None),
            (Place38::of(Place::Gate), batch, Experts::Card, None),
            (
                a,
                Feed38 {
                    traced: true,
                    ..batch
                },
                Experts::Card,
                None,
            ),
            (
                a,
                Feed38 {
                    prompt: Prompt38::Step,
                    ..batch
                },
                Experts::Card,
                None,
            ),
        ] {
            assert_eq!(
                default_floor(place, feed, experts, set),
                None,
                "{place:?}, lever set {}: no machine runs, so the context takes the room",
                set.is_some()
            );
        }
    }

    /// A placement whose load streams carries the lane's staging on every machine it plans on:
    /// the host reserve of 64 ring slots (`workstation::reserve_stream_staging`) where the plan
    /// leaves routed experts on the host, none where it streams nothing — a load that does not
    /// stream, and a plan that holds every expert on the card or has none to route
    /// (`workstation::plan_streams`), even where the host room holds the plain plan but not
    /// staging. FAIL-first: the seat's machines reserved no staging; then a plan with nothing
    /// on the host still set it aside or was refused before dropping it.
    #[test]
    fn a_streaming_placement_reserves_its_staging() {
        use model::arch::qwen35moe::place::Experts;
        use model::placement::workstation::{self, HostNeed, HostRead, XSTREAM_STAGING_RESERVE};
        use model::placement::{ModelTensor, PlanLevers, Role};

        let (mut inputs, _, place) = seat_plan_inputs();
        let staging = |inputs: &super::PlanInputs, place: super::Place38, experts| {
            place
                .machine(inputs, (4096, 1), experts, &PlanLevers::default(), None, 1)
                .expect("the machine")
                .host()
                .reserves
                .iter()
                .filter(|(name, _)| name == XSTREAM_STAGING_RESERVE)
                .map(|(_, bytes)| *bytes)
                .collect::<Vec<_>>()
        };
        let slot = 3 << 20;
        let streaming = super::Place38 {
            stream: slot,
            ..place
        };
        let none = Vec::<u64>::new();
        assert_eq!(staging(&inputs, place, Experts::Host), none);
        assert_eq!(
            staging(&inputs, streaming, Experts::Host),
            none,
            "no routed expert"
        );
        // A Q4_K gate and up and a Q8_0 down: stacks the card leg runs, so `Experts::Card`
        // places every expert of the layer on the card.
        let (hidden, ff, experts) = (2560u64, 640, 8);
        let (q4k, q8) = (gguf::GgmlType::Q4_K, gguf::GgmlType::Q8_0);
        for (part, ty, dims, bytes) in [
            ("gate", q4k, [hidden, ff, experts], 144 * hidden / 256),
            ("up", q4k, [hidden, ff, experts], 144 * hidden / 256),
            ("down", q8, [ff, hidden, experts], 34 * ff / 32),
        ] {
            inputs.model.tensors.push(ModelTensor {
                name: format!("blk.0.ffn_{part}_exps.weight"),
                shard: 0,
                layer: Some(0),
                role: Role::RoutedExperts,
                ty,
                dims: dims.to_vec(),
                file_bytes: bytes * dims[1] * experts,
                gathered_rows: None,
            });
        }
        assert_eq!(staging(&inputs, place, Experts::Host), none);
        assert_eq!(staging(&inputs, streaming, Experts::Host), [64 * slot]);
        assert_eq!(
            staging(&inputs, streaming, Experts::Card),
            none,
            "every expert on the card"
        );
        let levers = PlanLevers::default();
        let machine = place
            .machine(&inputs, (4096, 1), Experts::Card, &levers, None, 1)
            .expect("the card-only machine without staging");
        let plan = inputs
            .plan_target(&machine, (4096, 1), &levers, Experts::Card, None, 1)
            .expect("the card-only plan");
        let room = HostNeed::of(&plan, 0).bytes() + 32 * slot;
        inputs.room = (room, HostRead::Given);
        let mut staged = machine.clone();
        workstation::reserve_stream_staging(&mut staged, slot);
        assert!(
            inputs
                .plan_target(&staged, (4096, 1), &levers, Experts::Card, None, 1)
                .is_err(),
            "the host room covers the plain plan but not the unused staging"
        );
        assert_eq!(
            staging(&inputs, streaming, Experts::Card),
            none,
            "a card-only load fits before staging is reserved"
        );
    }

    /// A checkpoint folder's plan holds its least part reads where its NVMe
    /// tier arena shrinks to its floor for them, as the load's own check
    /// grants (`HostNeed::grant`), and one byte past that room is refused.
    /// Where each card has memory of its own the refusal stands; on a unified
    /// pool it is short, so through the seat's context choice an unset
    /// context takes the largest step that holds and a set one is refused.
    #[test]
    fn a_folder_plan_holds_its_reads_on_the_arena_floor() {
        const TRAINED: u64 = 262_144;
        use bloomery_gpu_gates::generate::short_in;
        use model::arch::qwen35moe::place::PlaceError;
        use model::placement::ctx_ask::Rule;
        use model::placement::workstation::{self, HostNeed, HostRead};
        use model::placement::{
            ArenaFloor, KvBytes, ModelTensor, ModelTensors, PlanLevers, Role, plan_host_routed,
        };

        use super::{Feed38, Plans, ctx38, folder_holds};

        struct NoKv;
        impl KvBytes for NoKv {
            fn layer_bytes(&self, _: usize, _: u64) -> u64 {
                0
            }
        }
        let (rows, k, experts) = (2560, 640, 8);
        let model = ModelTensors {
            tensors: vec![ModelTensor {
                name: "blk.0.ffn_down_exps.weight".to_string(),
                shard: 0,
                layer: Some(0),
                role: Role::RoutedExperts,
                ty: gguf::GgmlType::Q8_0,
                dims: vec![k, rows, experts],
                file_bytes: k * rows * experts / 32 * 34,
                gathered_rows: None,
            }],
            layers: 1,
            experts,
            experts_used: 2,
            bf16_words: |_| false,
            dense_slab: None,
        };
        let machine = workstation::plan_on(workstation::A6000, 1);
        let mut plan =
            plan_host_routed(&model, &machine, 4096, &NoKv, &PlanLevers::default()).expect("plans");
        let floor = ArenaFloor::of(&plan).expect("the arena's floor").bytes;
        assert!(floor > 0);
        plan.host.nvme_arena_bytes = 24 * floor;
        let reads = 2 * floor;
        let room = HostNeed::of(&plan, 0).plan_bytes() + floor + reads;
        assert_eq!(plan.plan_at(&(room, HostRead::Given)), room);
        // The planned arena beside the reads passes the room; at its floor they fit.
        let whole = HostNeed {
            read_ahead: reads,
            ..HostNeed::of(&plan, 0)
        };
        assert!(whole.check_planned(&plan).is_err());
        folder_holds(&plan, reads).expect("the reads fit on the arena's floor");
        let e = folder_holds(&plan, reads + 1).expect_err("one byte past the floor's room");
        assert!(
            e.to_string()
                .contains(&format!("the host room is {room} B")),
            "{e}"
        );
        assert_eq!(short_in::<PlaceError>(&e), None);

        // The actual seat checks a folder's reads before choosing its context.
        let (mut inputs, folder, place) = seat_plan_inputs();
        use model::arch::qwen35moe::place::Experts;
        let levers = PlanLevers::default();
        let half = usize::try_from(TRAINED / 2).expect("context");
        let machine = place
            .machine(&inputs, (TRAINED / 2, 1), Experts::Host, &levers, None, 1)
            .expect("the machine");
        let plan = inputs
            .plan_target(&machine, (TRAINED / 2, 1), &levers, Experts::Host, None, 1)
            .expect("the half-context plan");
        let reads = folder
            .least_reads(&plan, super::CARD38)
            .expect("part reads");
        assert!(reads > 0);
        let room = HostNeed::of(&plan, 0).bytes() + reads;
        drop(plan);
        inputs.room = (room, HostRead::Given);
        let plans = Plans {
            inputs: &inputs,
            place,
            experts: Experts::Host,
            levers: &levers,
            mtp: None,
            slots: 1,
            feed: Feed38 {
                prompt: super::Prompt38::Auto,
                traced: false,
            },
            ubatch: 1,
            folder: Some(&folder),
            floor: None,
        };
        plans
            .holds(half)
            .expect("exactly enough room for the folder");
        let target = usize::try_from(TRAINED).expect("context");
        let e = plans
            .holds(target)
            .expect_err("the folder's reads do not fit");
        assert!(short_in::<PlaceError>(&e).is_some(), "{e}");
        Plans {
            folder: None,
            ..plans
        }
        .holds(target)
        .expect("the plan fits without part reads");
        let unset = ctx38(&plans, None).expect("fits");
        assert_eq!(unset.ctx, half);
        // PIN(2026-10-28): fitted, not halved: an unset context takes the largest step that holds.
        assert!(
            matches!(unset.rule, Rule::Fitted { .. }),
            "{:?}",
            unset.rule
        );
        assert!(ctx38(&plans, Some(target)).is_err());
        assert_eq!(
            super::auto38(&plans, None).expect("the fitted default stays at one slot"),
            (1, None)
        );
    }
}
