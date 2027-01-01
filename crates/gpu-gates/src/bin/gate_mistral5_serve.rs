//! `gate_mistral5_serve` — the Mistral 5 seat of `bloomery-serve` against the model it serves, on
//! the Nano's checkpoint folder: the body's checkpoint restore, then the seat on the same folder.
//!
//!     gate_mistral5_serve --dir <dir> [--only <part>]
//!
//! `--only` runs the body's clauses and then one of [`PARTS`]: the whole gate loads the folder over
//! twenty times, and a card that others share is held for one part at a time. A part's end says so
//! and is not the gate's `PASSED` line; the four parts together are the gate's clauses.
//!
//! On the folder `BLOOMERY_REF_MODEL` names (the Nano's). Real tier only (no fixture cut of the
//! family serves a chat turn). The seat serves its sequences in turns on one card. Every server is
//! `bloomery-serve --model mistral5 -m <folder> …` beside this binary, `BLOOMERY_REF_MODEL`
//! removed from its environment. Logs per server in `<dir>/<name>/` (`server.err`, the answers).
//! The recipe sets `BLOOMERY_CARD_EXPERTS_CAP` below what either plan's card holds, so the body
//! here and every server hold the same experts on the card (a share's arithmetic differs from
//! another's within `gate_mistral5_real`'s split band, not bit for bit).
//!
//! The body, in this process, planned as the seat plans an unset `--place` (`Place::A`'s machine,
//! the levers' plan with the shipped rank and slots, at [`CTX`]) and loaded as the seat loads it (passes of
//! `PASS_ROWS` rows), then dropped before any server starts:
//! - `checkpoint_stands_at_the_call_end`: after the prompt call, a cut to its end keeps every
//!   position of it (`Body::kept`): the call's end checkpoint stands.
//! - `restore_is_exact`: the prompt [`PROMPT`] as the server feeds it (the prompt call to one id
//!   short, a checkpoint at its end, the last id stepped), [`STEPS`] greedy steps; the model cut
//!   back to the checkpoint and the same steps again: every step's logits equal bit for bit.
//!   [`STEPS`] passes the conv ring's [`RING_ROWS`] slots, so a restore that leaves either the
//!   ring or the state where the steps took it reads positions the cut took back.
//! - `skipped_restore_is_red`: FAIL-first in the same run: the cut with the restore skipped
//!   (`Body::skip_restore`, the stores left past the cut) answers other logits at the first step.
//!
//! The sequence state (`gpu-mistral5`'s `seq`: [`Seq5`], what the prompt cache, a slot file and a
//! cache file hold), in the same process on the same model, which stands `mark + STEPS` positions
//! past the walk above; its truth is [`STEPS`] more greedy steps from the walk's last id:
//! - `state_bytes_are_the_derived`: the state taken there holds that position, a carried point at
//!   `mark` (the prompt call's end), at most `SAVED_POINTS` points, and as many host bytes as
//!   `seq_bytes` derives from the hparams alone (the DSA blocks' rows of the positions, the GDP
//!   stores once for the position and once a point): the figure the seat's cache budget is sized by.
//! - `state_on_a_lane_is_the_state`: the same state copied on a save lane (`seq_save_async`) while
//!   the walk goes on from its last point as soon as the front of the copy has landed: its bytes are
//!   the first state's (`Seq5::put`), its last point is what a call keeps to wait for the front alone,
//!   and the front fills the derived bytes of every store such a call writes: the GDP stores, the
//!   points' and the rows from one below the last point on. Mutant: a front whose rows begin at the
//!   saved position (`Front::rows`), so the rows the walk writes again are read after it.
//! - `state_resume_is_exact`: the model reset and the whole state put back stands at its
//!   position, and the same steps answer the truth's ids with every step's logits equal bit for
//!   bit.
//! - `state_prefix_resume_is_exact`: the state cut to `mark` (`seq_resume_prefix`, the first
//!   `mark` positions' rows and the point's GDP stores) stands at `mark`, and the prompt's last id
//!   and the steps after it answer the first walk's ids and logits, bit for bit.
//! - `state_file_restores_exact`: the state written as bytes straight from the card (`seq_put`),
//!   read back as a host state (`seq_take`: the same positions and points) and restored into the
//!   reset model as it is read (`seq_restore`), the steps again equal bit for bit.
//! - `skipped_gdp_state_is_red`: FAIL-first in the same run: the whole state put back with each
//!   GDP block's conv ring and recurrent state left zeroed (`seq::skip_gdp`, a restore that
//!   skipped them) answers other logits at the first step. The server clauses' FAIL-first is the
//!   round's mutant: that flag forced on in `Body::load`, every clause that puts a state back red.
//!
//! The server:
//! - `plan_names_the_slots`, `slots_together_as_alone`, `two_slots_load`: the shared slot clauses
//!   (`serve_gate::second_slot_is_served`): two sequences switched in turns answer as each does
//!   alone, so a switch carries each GDP block's conv ring and recurrent state with the K/V planes
//!   and the indexer's keys (`Mixers::swap_seq`). FAIL-first: a swap that leaves the GDP state
//!   where it stands is red.
//! - `load_and_listen`, `chat_answers_a_turn`,
//!   `chat_splits_the_reasoning_at_the_models_tags`, `chat_ends_at_the_turn_end`,
//!   `live_slot_keeps_the_prefix`: the shared clauses (`shared/serve_gate.rs`), the prefix clause
//!   at the checkpoint cut's fact with the pass's band ([`serve_gate::Cut::CheckpointBand`]):
//!   the extended request keeps the first prompt's end, and the same request on an empty slot
//!   keeps nothing (its answer is `reuse_answers_as_cold`'s to judge). The server runs under
//!   `BLOOMERY_RESIDENCY=off` set (the off arm: the experts stay where the plan put them, so the
//!   shared clauses' exact holds run, `saved_state_returns`' ids half among them), as does every
//!   server below that compares ids with the body's or with a truth run, until the residency
//!   clauses at the end.
//! - `answers_as_the_body`: the server's plan record names the experts and the context the
//!   body's did, and the prompt of the body's clauses as ids on `/completion` (cache off, greedy,
//!   the turn's end not read) answers the ids the body answered in this process.
//! - `tool_call_round_trip`: a chat turn with one tool answers a `get_weather` call of the
//!   `[TOOL_CALLS]` form, parsed into `tool_calls` (an id, the name, JSON arguments naming Paris,
//!   `finish_reason` `tool_calls`); the same turn streamed carries the same call in its deltas and
//!   ends with `[DONE]`; the call and its result sent back answer text that reads the result.
//! - `stream_carries_the_content`: a streamed plain turn's deltas carry text and end with `[DONE]`.
//! - `reuse_answers_as_cold`: a two-turn chat (greedy, [`TURN_TOKENS`] a turn, the two best
//!   logprobs a step) whose second turn keeps at least the first turn's prompt but its last id on
//!   the live slot (the end checkpoint restored where the re-rendered reply parts from the
//!   tokens), and answers as the same request on an empty slot up to their first different id,
//!   where the live slot's id is the empty slot's runner-up (its gap to the best is printed): the empty
//!   slot feeds as one pass the positions the live slot fed as steps or as another unit split
//!   ([`serve_gate::Cut::CheckpointBand`]). The restore itself is bit for bit
//!   (`restore_is_exact`). FAIL-first by reading, on forged answers in the same run
//!   ([`part_verdict_reads_each_leg`]): a part at the runner-up holds; a part at an id that is
//!   not the runner-up and an answer that ends early are red.
//!
//! The servers above draft with the file's next-token block where it is found (the seat's
//! default). Then the drafted clauses (`shared/mistral5_serve_drafts.rs`): a server with the draft
//! against one with `BLOOMERY_DRAFT=off` on the same plan, request for request (greedy ids, an
//! answer `n_predict`, a stop string or the turn's end ends inside a window, a sampled request, a
//! reuse after a cut).
//!
//! After that server stops, the NVMe tier (the plan inputs' `with_nvme_tier`), on a host room of
//! half the body's host expert bytes (`BLOOMERY_HOST_ROOM`):
//! - `nvme_room_plans_the_tier`: `--plan` under the room exits 0 and its plan record pages bytes
//!   (`paged` > 0); at the host's own reading the same plan pages none, which is the clause's
//!   FAIL-first by reading, and the plan inputs without `with_nvme_tier` refuse the room by name
//!   (`PlaceError::NoNvmeTier`) and are red here (the round's mutant).
//! - `nvme_tier_answers_as_the_body`: a server under the room loads (the experts the room cannot
//!   hold read through the file mapping), its plan pages the same bytes, and the prompt of the
//!   body's clauses as ids on `/completion` answers the ids the body answered in this process
//!   (the same bytes through the same host kernels, so equal).
//!
//! Then the residency and expert-stream levers. The seat's unset is the CLI's (`generate_mistral5
//! --placed`, `shared/mistral5_levers.rs`): the serving word `quick-p0-s2` by the common pair rule and
//! `admit` beside it (`xstream=admit`), `off` where the plan turns the word `off`. The servers above
//! are the `off` arm (`BLOOMERY_RESIDENCY=off` set, whose exact-ids clauses a placement that moves
//! with the prompts cannot hold); the clauses below run the unset seat:
//! - `off_arm_runs_no_machine`: the off arm's server (the shared clauses') records the `residency
//!   lever` at `off` with why `set`, and its stderr names `xstream=off` and its prompt `tier census`
//!   records moved no expert (`streamed` and `promote_bytes` 0).
//! - `residency_lever_is_honoured`: `--plan` under `BLOOMERY_RESIDENCY=quick-p0-s2` exits 0 and
//!   prints the `residency lever` record at that word with why `set`, then the `plan` record, then
//!   the churn pool's `residency host` record; under `off` the record says `off` and no pool
//!   (FAIL-first: the lever out of the seat's `ACTS_ON` refuses the word by name).
//! - `residency_unset_runs_the_serving_word`: `--plan` with `BLOOMERY_RESIDENCY` removed from the
//!   environment exits 0 and prints the same three records at the serving word with why `place`,
//!   the lever before the plan and the pool after it (FAIL-first: `RESIDENCY_UNSET_RUNS` false on
//!   the seat prints no lever record and no pool).
//! - `default_runs_the_draft`: that default server, with no `BLOOMERY_DRAFT`, prints the `load draft=mtp`
//!   record and its long answer drafted (`draft_n` > 0) (FAIL-first: the seat's `unset_draft` left at
//!   the trait's plain path).
//! - `default_runs_the_bulk_prompt`: that default server, with no `BLOOMERY_BULK_PROMPT` either, loads
//!   with `bulk_prompt=on (default)` in its load line, and a prompt of [`LONG_REPEATS`] times the body's
//!   (past the bulk pass's least length) is answered twice, the second time from the checkpoint its
//!   first prompt call ended at (`cache_n` every id but the last): the cut and the restore meet a state
//!   a bulk pass wrote (FAIL-first: the lever's unset left off prints `off`). The off arm's servers,
//!   which run no residency machine to borrow slots from, print `off` with that reason.
//! - `default_streams_the_prompt` and `default_answers_as_the_body`: a server on the folder with
//!   no `BLOOMERY_RESIDENCY` and no `BLOOMERY_XSTREAM` records the `residency lever` at the serving
//!   word with why `place`, prints `xstream=admit` (the common rule answers `admit`, the form
//!   refusal of `split` falling back), and the prompt call's `tier census` record moves bytes onto
//!   the card (`promote_bytes` > 0, the premise that keeps the second from proving nothing); the
//!   body's prompt as ids on `/completion` (the same plan, cache off, greedy) answers the ids the
//!   body answered with no machine (FAIL-first: the default turned off on the seat turns the
//!   premise red; the machine's down copy skipped turns the ids red).
//! - `default_reuse_answers_as_cold`: on that same server the two-turn chat of
//!   `reuse_answers_as_cold` (the end checkpoint restored where the second turn extends the first,
//!   the empty slot's answer beside it) holds with the machine on: the cut, the restore and the
//!   machine's kept placement meet in a client's conversation.
//! - `xstream_beside_residency_off_is_refused_by_name`: `BLOOMERY_XSTREAM=admit` under
//!   `BLOOMERY_RESIDENCY=off` stops the server before it listens, the stream's refusal naming the
//!   lever and the machine it needs (FAIL-first: the expert stream out of the seat lets it listen).
//!   An unset residency is the machine now, so the word is set to `off` here.
//! - `xstream_split_is_refused_by_name`: `BLOOMERY_XSTREAM=split` under the residency word stops
//!   the server before it listens with the form refusal, whose text says the ring pass has no
//!   form for the family's experts (FAIL-first by reading: the text is the body's own).
//!
//! After the NVMe servers, the images (`--mmproj <folder>`: the folder's own Pixtral tower, seated as a
//! stage-card reserve the plan counts):
//! - `tower_reserve_is_planned`: `--plan` with `--mmproj <folder>` exits 0 and plans fewer card experts
//!   than `--plan` without it (the card holds the tower's weights and activations,
//!   `card::of` bytes: `vision_seat ... seat=stage-reserve`), and `--plan` on the folder alone
//!   seats its own tower on demand (`seat=on-demand reserve=0`, `vision_seat::kept`: an
//!   auto-discovered tower whose reserve would cost the plan experts is loaded for an image and
//!   freed after it) at the experts of `--plan --no-mmproj`; all under no expert cap. FAIL-first by
//!   reading: a tower kept resident on the folder alone plans fewer experts than `--no-mmproj`.
//! - `image_chat_answers_as_the_cli`: one chat with `tools/ref/vision/scenes/photo-toaster.png`
//!   (an OpenAI `image_url` part) answers, greedy, the ids `generate_mistral5_image`'s path answers in
//!   this process on the same plan: the tower (`Encoder::load_from` over the folder's consolidated
//!   weights) first, dropped, then the placed model, the prompt as the template and tekken write it
//!   (`mistral5_image_prompt`), the call to one id short with the rows at the span's positions
//!   (`Body::prefill_media`) and the last id stepped, as the server feeds a prompt. Both hold
//!   [`image::EXPERTS_CAP`] card experts (the server's plan carries the tower's reserve, so under the
//!   recipe's cap its card holds fewer than the plain plan's), the same plan record, the server's
//!   prompt the same number of tokens as the reference's ids.
//! - `image_rows_decide_the_answer`: FAIL-first by reading, in the same run: the reference's prompt ids
//!   with no rows (the `[IMG]` ids as text) answer other ids than with the rows.
//!
//! The prompt cache and the files, on servers with the seat's cache on (`cache ram=` above 0, which
//! turns the shared `saved_state_returns` on too) and a `--slot-save-path` folder:
//! - `saved_state_returns` (shared): conversation A (1,024 ids), B that takes the slot, A returned
//!   from the saved state keeping every position but two (the head's prompt call ends one id short
//!   at its checkpoint and the truth steps the last id, so the state's one point is A less two,
//!   PIN(2026-12-18) in `shared/serve_gate.rs`) and answering the extended request's positions
//!   from the state.
//! - `prompt_cache_hit_answers_as_cold`: a prompt P of its own text ([`STATE_TEXT`]) cold, again on
//!   the live slot, then another prompt Q (which opens on another id) that takes the slot, then P
//!   again: its `cache_n` is the prompt call's end checkpoint (every id but the last, which only
//!   the cache can give after Q) and its [`STATE_TOKENS`] ids (`ignore_eos`) are the cold run's.
//!   The three runs end the prompt at the same checkpoint and step its last id: the same
//!   arithmetic on the same rows, equal by construction (`restore_is_exact`).
//! - `slot_file_saves_the_slot`, `slot_file_restores_into_a_fresh_server`: on a server, P and its
//!   answer make the continuation C (P and its ids); `POST /slots/0?action=save` writes the slot
//!   (`n_saved` the positions of C but its last id), and the truth is C answered on the live slot.
//!   A fresh process restores the file (`n_restored` the positions, `n_read` the bytes written)
//!   and answers C with those positions kept and the truth's ids.
//! - `cache_file_round_trip`, `cache_file_load_is_the_straight_run`,
//!   `cache_file_cut_short_is_refused_before_the_engine`: the same server's slot saved by `POST
//!   /cache/save` into the folder as the cache `base` (mode 0600, the listing names no ids); a
//!   fresh process lists the file loadable, loads it and answers C with the saved positions kept
//!   and the truth's ids; a copy cut by its last byte is refused `cache_corrupt` (422) with the
//!   server healthy and a fresh run of P giving P's first answer. C's last id is stepped on the
//!   saved state in all three, so their ids are equal bit for bit.
//!
//! FAIL-first of the server clauses, one mutant build of the round: `skip_gdp` forced on in
//! `Body::load` (every put-back leaves the GDP stores zeroed), run on the box: the cache hit's ids,
//! the slot file's and the cache file's continuations answer other ids and those clauses are red.

#[cfg(all(
    feature = "deepseek41",
    feature = "mistral5",
    feature = "checkpoint",
    feature = "mistral5-chat"
))]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_mistral5_serve", gate::run())
}

#[cfg(all(
    feature = "deepseek41",
    feature = "mistral5",
    feature = "checkpoint",
    feature = "mistral5-chat"
))]
#[allow(
    dead_code,
    reason = "the shared clauses serve several gates; each takes the helpers it reads"
)]
#[path = "shared/serve_gate.rs"]
mod serve_gate;

#[cfg(all(feature = "deepseek41", feature = "mistral5", feature = "checkpoint"))]
#[path = "shared/mistral5_serve_drafts.rs"]
mod mistral5_serve_drafts;

#[cfg(all(
    feature = "deepseek41",
    feature = "mistral5",
    feature = "checkpoint",
    feature = "mistral5-chat"
))]
#[path = "shared/mistral5_image_prompt.rs"]
mod image_prompt;

#[cfg(all(
    feature = "deepseek41",
    feature = "mistral5",
    feature = "checkpoint",
    feature = "mistral5-chat"
))]
mod gate {
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use bloomery_gpu::checkpoint::bytes::{Put, Take};
    use bloomery_gpu::folder::Folder;
    use bloomery_gpu_gates::bind::Pass;
    use bloomery_gpu_gates::generate::Place;
    use bloomery_gpu_gates::record::Log;
    use bloomery_gpu_gates::serve_client::{
        ChatReply, SeatGate, Served, answered, check, curl, greedy_chat, ids_of, json_of,
        no_residency_host, residency_lever_is, server_log, slot_action, tokenized,
    };
    use bloomery_gpu_gates::{GateError, model_file, record, ref_model_path};
    use bloomery_gpu_mistral5::body::seq::{
        SAVED_POINTS, Seq5, seq_bytes, seq_lane, seq_put, seq_restore, seq_resume,
        seq_resume_prefix, seq_save, seq_save_async, seq_take, skip_gdp,
    };
    use bloomery_gpu_mistral5::body::{Body, PASS_ROWS};
    use model::arch::mistral5::hparams::Hparams;
    use model::arch::mistral5::place::{plan_inputs, ship};
    use serde_json::{Value, json};

    use crate::serve_gate;

    /// The slot's positions the server is asked for, and the body's.
    const CTX: u64 = 8192;

    /// The token that closes the model's turn, as its vocabulary spells it.
    const TURN_END: &str = "</s>";

    /// The conv ring's slots (`gpu-mistral5` `gdp.rs`, `RING_ROWS`).
    const RING_ROWS: usize = 11;

    /// The assistant reply `reuse_answers_as_cold`'s second turn carries.
    const REPLY: &str = "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a";

    /// The tokens each turn of `reuse_answers_as_cold` asks for: past the conv ring's
    /// [`RING_ROWS`] slots, so the positions the restore takes back rewrite every slot.
    const TURN_TOKENS: usize = 96;

    /// The host room of `nvme_tier_answers_as_the_body` as a part of the plan's host expert bytes:
    /// a half, so the plan pages the other half through the NVMe tier.
    const NVME_ROOM_DIVISOR: u64 = 2;

    /// Polls of a second that bound the wait for the paged server to listen: a load of the whole
    /// host set from the page cache.
    const LISTEN_POLLS: usize = 1000;

    /// The residency word the lever clauses run: the family's serving word, the one the seat
    /// resolves unset.
    const SERVING: &str = "quick-p0-s2";

    /// The off arm's word: every server whose clause compares ids with the body's or with a truth
    /// run starts under it set, since the seat's unset is the machine and the placement of a
    /// machine moves with the prompts it has served.
    const OFF: &str = "off";

    /// Steps past the checkpoint: past the ring's slots, so every slot is rewritten.
    const STEPS: usize = 16;
    const _: () = assert!(STEPS > RING_ROWS);

    /// The body clauses' prompt: plain text, long enough to span two of the pass's units.
    const PROMPT: &str = "The archive kept its ledgers in a cold room under the library. Each \
                          ledger listed the ships that came into the harbour, their cargo, the \
                          weather of the day and the name of the clerk who wrote the line. ";

    /// How many times [`PROMPT`] is repeated.
    const PROMPT_REPEATS: usize = 12;

    /// How many times the body's prompt makes the bulk clause's: past the least length of a bulk pass (768 ids) and inside
    /// [`CTX`].
    const LONG_REPEATS: usize = 3;

    const WHAT: &str = "gate_mistral5_serve";

    /// The tokens each request of the state clauses asks for (the server's `ignore_eos` on, so
    /// all of them): past the conv ring's [`RING_ROWS`] slots, so a state put back that leaves
    /// the ring where a fresh sequence has it reads slots the answer rewrote.
    const STATE_TOKENS: usize = 24;
    const _: () = assert!(STATE_TOKENS > RING_ROWS);

    /// The prompt of the state clauses: text of its own, so the first request on a server finds
    /// nothing of an earlier one kept, and long enough to span two of the pass's units.
    const STATE_TEXT: &str = "The lighthouse keeper wrote down the tide, the wind and the name \
                              of every ship that passed before dawn. ";
    const STATE_REPEATS: usize = 20;

    /// The prompt that takes the slot from [`STATE_TEXT`]'s: it opens on another id.
    const OTHER_TEXT: &str = "Zebras run across the open plain while the lions watch from the \
                              long grass beyond the river. ";
    const OTHER_REPEATS: usize = 6;

    /// The slot file and the cache file the file clauses write under `--slot-save-path`, and the
    /// copy of the cache file with its last byte cut.
    const SLOT_FILE: &str = "m5-slot.bin";
    const CACHE_FILE: &str = "m5-cache";
    const CACHE_CUT: &str = "m5-cache-cut";

    /// The body clauses' prompt, the ids the body answered and its plan's shape.
    type Body3 = (Vec<u32>, Vec<u32>, Shape);

    /// What `--only` names, in the order the whole gate runs them: the shared clauses and the body's
    /// ids on a server; drafts against plain steps; the experts' machine, tiers and levers; images
    /// and cache files.
    const PARTS: [&str; 4] = ["seat", "drafts", "machine", "files"];

    /// The gate's arguments: its folder of logs, and the part `--only` names.
    fn args_of() -> Result<(PathBuf, Option<&'static str>), GateError> {
        let usage = format!("usage: {WHAT} --dir <dir> [--only {}]", PARTS.join("|"));
        let (mut dir, mut only) = (None, None);
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            let v = it
                .next()
                .ok_or_else(|| format!("{flag} needs a value: {usage}"))?;
            match flag.as_str() {
                "--dir" => dir = Some(PathBuf::from(v)),
                "--only" => {
                    let part = PARTS.into_iter().find(|p| *p == v);
                    only = Some(part.ok_or_else(|| format!("no part {v:?}: {usage}"))?);
                }
                other => return Err(format!("unknown argument {other:?}: {usage}").into()),
            }
        }
        Ok((dir.ok_or(usage)?, only))
    }

    pub fn run() -> Result<(), GateError> {
        let folder = ref_model_path()?;
        let layers = model_file::with_header(&folder, |split| {
            plan_inputs(split, PASS_ROWS).map(|inputs| inputs.model.layers)
        })??;
        let c = serve_gate::Clauses {
            gate: WHAT,
            model: "mistral5",
            kinds: record::BLOOMERY_SERVE_HYBRID,
            load: &record::LOAD_HYBRID,
            listening: &record::LISTENING_HYBRID,
            arch: model::arch::mistral5::ARCH,
            layers: u64::try_from(layers)?,
            think: Some(["[THINK]", "[/THINK]"]),
            turn_end: Some(TURN_END),
            ctx: CTX,
            // A cut keeps the newest checkpoint at or below the shared prefix: the body takes one
            // at each prompt call's start and end (`app::arch::mistral5`'s `Batch::cut`).
            cut: serve_gate::Cut::CheckpointBand,
        };
        let (dir, only) = args_of()?;
        let runs = |part: &str| only.is_none_or(|o| o == part);
        std::fs::create_dir_all(&dir)?;
        let mut ok = true;
        let (prompt, body_ids, shape) = body_clauses(&folder, &mut ok)?;
        if runs("seat") {
            ok &= serve_gate::second_slot_is_served(
                &serve_gate::SecondSlot::of(&c, &folder, Pass::Turns),
                &dir,
            )?;
            // The off arm: the shared clauses' exact holds and the body's ids need the experts where
            // the plan put them, which the seat's unset machine does not keep.
            ok &= serve_gate::served_with_more(
                &c,
                &dir,
                serve_gate::Ask::THINK_SPAN,
                (true, &[(bloomery_levers::RESIDENCY, Some(OFF))]),
                &mut |url: &dyn Fn(&str) -> String, d: &Path| {
                    seat_clauses(url, d, (&prompt, &body_ids, &shape))
                },
            )?;
            // Reads the log of the server just above.
            ok &= off_arm_runs_no_machine(&c, &dir)?;
        }
        if runs("drafts") {
            let seat = SeatGate {
                model: c.model,
                kinds: c.kinds,
            };
            ok &= crate::mistral5_serve_drafts::clauses(&seat, (&folder, CTX), &dir, &prompt)?;
        }
        if runs("machine") {
            ok &= nvme_tier_answers_as_the_body(&c, &dir, (&prompt, &body_ids, &shape))?;
            ok &= residency_lever_is_honoured(&c, &dir)?;
            ok &= residency_unset_runs_the_serving_word(&c, &dir)?;
            ok &= default_levers(&c, &dir, (&prompt, &body_ids, &shape))?;
            ok &= xstream_refusals(&c, &dir)?;
        }
        if runs("files") {
            ok &= image::clauses(&c, &dir, &folder)?;
            ok &= file_clauses(&c, &dir)?;
        }
        if let (Some(part), true) = (only, ok) {
            println!("{WHAT}: part {part} passes; the gate is all of {PARTS:?}");
            return Ok(());
        }
        serve_gate::finish(&c, ok)
    }

    /// What of a plan decides the arithmetic of a step: the experts each tier holds, as the plan
    /// record ([`record::PLAN`]) names them, and the context.
    #[derive(Debug, PartialEq, Eq)]
    struct Shape {
        ctx_max: u64,
        card_experts: u64,
        host_experts: u64,
        host_bytes: u64,
        n_l: String,
    }

    impl Shape {
        /// The first plan record of `text`; `None` where it holds none.
        fn of_log(text: &str) -> Result<Option<Shape>, GateError> {
            let Some(r) = Log::of(text, &[&record::PLAN]).first(&record::PLAN)? else {
                return Ok(None);
            };
            Ok(Some(Shape {
                ctx_max: r.u64("ctx_max")?,
                card_experts: r.u64("card_experts")?,
                host_experts: r.u64("host_experts")?,
                host_bytes: r.u64("host_expert_bytes")?,
                n_l: r.word("n_l")?.to_owned(),
            }))
        }
    }

    /// The body's clauses (module doc) on the folder loaded in this process: the prompt's ids, the
    /// ids the body answered and its plan's shape, which the seat's `answers_as_the_body` compares.
    fn body_clauses(folder: &Path, ok: &mut bool) -> Result<Body3, GateError> {
        let levers = bloomery_levers::at_main(&[
            bloomery_levers::CARD_BUDGET,
            bloomery_levers::CARD_EXPERTS_CAP,
            bloomery_levers::EXPERT_RANK,
        ])?;
        let opened = model_file::open_folder(folder)?;
        let text = PROMPT.repeat(PROMPT_REPEATS);
        let prompt = opened.tokenizer.encode(&text, false, false);
        if prompt.len() <= PASS_ROWS {
            return Err(format!(
                "the body prompt holds {} ids; it must span two units of {PASS_ROWS}",
                prompt.len()
            )
            .into());
        }
        let inputs = plan_inputs(&opened.header, PASS_ROWS)?;
        // The machine and the levers as the seat makes them for an unset `--place` (`Place::A`
        // on this process's census, no draft, no tier card; the levers' plan with the shipped
        // rank where none is named).
        let a = Place::A.on_host()?;
        let machine = a.machine(None, None)?(inputs.model.layers);
        let mut place = inputs.plan_levers(&levers)?;
        ship(&inputs.model, &mut place)?;
        let plan = inputs.plan(&machine, CTX, &place)?;
        let shape = Shape::of_log(&record::plan(a.name(), &machine, &plan).emit(true))?
            .ok_or("the gate's own plan record reads back as no plan record")?;
        println!(
            "body: plan card_experts_per_block={:?}, ctx {CTX}, passes of {PASS_ROWS} rows; \
             prompt {} ids; {shape:?}",
            plan.n_l,
            prompt.len()
        );
        let model = Folder::new(opened.header, opened.source);
        let ctx = usize::try_from(CTX)?;
        let mut m = Body::open_placed(model, (&plan, &inputs), 0, levers.host(), (ctx, PASS_ROWS))?;
        m.capture_step()?;
        let n = prompt.len();
        // As the server feeds a prompt: the call to one id short (its checkpoint at the end), the
        // last id stepped.
        Body::prompt_kept(&mut m, &prompt[..n - 1])?;
        let mark = u32::try_from(n - 1)?;
        let kept = m.body(WHAT)?.kept(mark, m.pos()).at;
        println!("body: after the prompt call, a cut to {mark} keeps {kept} positions");
        check(ok, "checkpoint_stands_at_the_call_end", kept == mark);
        let walk =
            |m: &mut bloomery_gpu::GpuModel<Body>| -> Result<(Vec<u32>, Vec<Vec<f32>>), GateError> {
                let mut ids = vec![m.step(&prompt[n - 1..])?];
                let mut rows = vec![m.logits()?];
                while ids.len() < STEPS {
                    let next = m.step(&ids[ids.len() - 1..])?;
                    rows.push(m.logits()?);
                    ids.push(next);
                }
                Ok((ids, rows))
            };
        let (ids, rows) = walk(&mut m)?;
        m.rollback(mark)?;
        let (again, again_rows) = walk(&mut m)?;
        let first_apart = rows.iter().zip(&again_rows).position(|(a, b)| {
            a.iter()
                .map(|x| x.to_bits())
                .ne(b.iter().map(|x| x.to_bits()))
        });
        println!(
            "body: {STEPS} steps from the checkpoint at {mark}: ids {ids:?}; after the cut back \
             {again:?}; the first step whose logits differ in a bit: {first_apart:?}"
        );
        check(
            ok,
            "restore_is_exact",
            ids == again && first_apart.is_none(),
        );
        m.body_parts(WHAT)?.2.skip_restore(true);
        m.rollback(mark)?;
        let (skipped, skipped_rows) = walk(&mut m)?;
        m.body_parts(WHAT)?.2.skip_restore(false);
        let apart = rows[0]
            .iter()
            .zip(&skipped_rows[0])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "body: the cut with the restore skipped answers {skipped:?}; its first step's logits \
             differ from the restored one's at {apart} of {} entries",
            rows[0].len()
        );
        check(ok, "skipped_restore_is_red", apart > 0);
        state_clauses(&mut m, &prompt, mark, (&ids, &rows), &inputs.hp, ok)?;
        drop(m);
        Ok((prompt, ids, shape))
    }

    /// `steps` greedy steps of `m` from the ids `first` (the first is fed, the rest follow what
    /// each step answered): the ids answered and the logits of each step.
    fn steps_from(
        m: &mut bloomery_gpu::GpuModel<Body>,
        first: &[u32],
        steps: usize,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), GateError> {
        let mut ids = vec![m.step(first)?];
        let mut rows = vec![m.logits()?];
        while ids.len() < steps {
            let next = m.step(&ids[ids.len() - 1..])?;
            rows.push(m.logits()?);
            ids.push(next);
        }
        Ok((ids, rows))
    }

    /// The first step at which the logits of `a` and `b` differ in a bit; `None` where every step's
    /// are equal (and the runs are as long as each other).
    fn first_apart(a: &[Vec<f32>], b: &[Vec<f32>]) -> Option<usize> {
        if a.len() != b.len() {
            return Some(a.len().min(b.len()));
        }
        a.iter().zip(b).position(|(x, y)| {
            x.len() != y.len()
                || x.iter()
                    .map(|v| v.to_bits())
                    .ne(y.iter().map(|v| v.to_bits()))
        })
    }

    /// The sequence-state clauses (module doc) on the body `m`, which stands past its
    /// `skipped_restore_is_red` walk: cut back to the checkpoint at `mark` (the prompt call's end)
    /// and walked again, it holds `mark + STEPS` positions, and `ids` / `rows` are the first
    /// walk's answers from the prompt's last id.
    fn state_clauses(
        m: &mut bloomery_gpu::GpuModel<Body>,
        prompt: &[u32],
        mark: u32,
        (ids, rows): (&[u32], &[Vec<f32>]),
        hp: &Hparams,
        ok: &mut bool,
    ) -> Result<(), GateError> {
        let n = prompt.len();
        m.rollback(mark)?;
        let (again, again_rows) = steps_from(m, &prompt[n - 1..], STEPS)?;
        if again != ids || first_apart(rows, &again_rows).is_some() {
            return Err(
                "the state clauses' setup walk answers other bits than the first walk's \
                        (restore_is_exact judges that)"
                    .into(),
            );
        }
        let pos = m.pos();
        let last = ids[STEPS - 1];
        // The state at `pos` first, then the truth: STEPS more steps on the live model.
        let s = seq_save(m)?;
        let derived = seq_bytes(hp, pos as usize, (s.points().len(), false))?;
        let (truth, truth_rows) = steps_from(m, &[last], STEPS)?;
        println!(
            "state: saved {} positions with points {:?}, {} host bytes; the bytes derived from \
             the hparams (the DSA blocks' rows of the positions, the GDP stores once for the \
             position and once a point) {derived}; the truth's {STEPS} steps from the last id: \
             {truth:?}",
            s.positions(),
            s.points(),
            s.bytes()
        );
        check(
            ok,
            "state_bytes_are_the_derived",
            s.positions() == pos
                && s.bytes() as u64 == derived
                && s.points().contains(&mark)
                && s.points().len() <= SAVED_POINTS,
        );

        // The state again, copied on a lane under the walk that goes on from its last point.
        m.reset()?;
        seq_resume(m, &s)?;
        let lane = seq_lane(m, 2 * derived)?;
        let (beside, copy) = seq_save_async(m, &lane)?.map_err(GateError::from)?;
        let front = copy.front().ok_or("a copy with no front")?.clone();
        front.wait()?;
        m.rollback(front.keeps())?;
        steps_from(m, &prompt[n - 1..], STEPS)?;
        let cost = copy.land()?;
        let bytes_of = |s: &Seq5| -> Result<Vec<u8>, GateError> {
            let mut out = Vec::new();
            let mut w = Put::new(&mut out);
            s.put(&mut w)?;
            w.flush()?;
            Ok(out)
        };
        let same = bytes_of(&beside)? == bytes_of(&s)?;
        let last_point = s.points().last().copied();
        let again = (pos - front.keeps()) as usize + 1;
        // The front holds the GDP stores at the position alone: the points are read from host slots,
        // which a call that writes one waits for by itself.
        let written = seq_bytes(hp, again, (0, false))?;
        println!(
            "state: on a lane {} bytes in {} calls, {:.3} ms, under {STEPS} steps from {}; the same bytes \
             {same}; the front {} bytes (derived {written})",
            cost.bytes,
            cost.calls,
            cost.copy_ms,
            front.keeps(),
            front.bytes()
        );
        check(
            ok,
            "state_on_a_lane_is_the_state",
            same && last_point == Some(front.keeps()) && front.bytes() == written,
        );

        // The whole state put back on the reset model: the truth's steps again, bit for bit.
        m.reset()?;
        seq_resume(m, &s)?;
        let put_at = m.pos();
        let (back, back_rows) = steps_from(m, &[last], STEPS)?;
        let apart = first_apart(&truth_rows, &back_rows);
        println!(
            "state: the whole state put back stands at {put_at}; its {STEPS} steps {back:?}; the \
             first step whose logits differ in a bit: {apart:?}"
        );
        check(
            ok,
            "state_resume_is_exact",
            put_at == pos && back == truth && apart.is_none(),
        );

        // The prefix at the checkpoint: the model stands at `mark`, and the prompt's last id and
        // the steps after it are the first walk's, bit for bit (a cut back to the checkpoint).
        m.reset()?;
        let at = seq_resume_prefix(m, &s, mark)?;
        let (cut, cut_rows) = steps_from(m, &prompt[n - 1..], STEPS)?;
        let apart = first_apart(rows, &cut_rows);
        println!(
            "state: the state cut to {mark} stands at {at}; the {STEPS} steps from the prompt's \
             last id {cut:?}; the first step whose logits differ in a bit: {apart:?}"
        );
        check(
            ok,
            "state_prefix_resume_is_exact",
            at == mark && cut == ids && apart.is_none(),
        );

        // The state as bytes, written from the card and read back into the reset model as it is
        // read, and the same bytes read as a host state ([`seq_take`]).
        let mut bytes = Vec::new();
        {
            let mut w = Put::new(&mut bytes);
            seq_put(m, &mut w)?;
            w.flush()?;
        }
        let taken = {
            let mut input: &[u8] = &bytes;
            let mut r = Take::new(&mut input);
            let t = seq_take(m, &mut r)?;
            r.end()?;
            t
        };
        m.reset()?;
        let restored = {
            let mut input: &[u8] = &bytes;
            let mut r = Take::new(&mut input);
            let at = seq_restore(m, &mut r)?;
            r.end()?;
            at
        };
        let (file, file_rows) = steps_from(m, &[last], STEPS)?;
        let apart = first_apart(&truth_rows, &file_rows);
        println!(
            "state: {} bytes written (the host state's {}); read back as a host state {} positions \
             with points {:?}; restored as read, the model stands at {restored}; its {STEPS} \
             steps {file:?}; the first step whose logits differ in a bit: {apart:?}",
            bytes.len(),
            s.bytes(),
            taken.positions(),
            taken.points()
        );
        check(
            ok,
            "state_file_restores_exact",
            taken.positions() == pos
                && taken.points() == s.points()
                && restored == pos
                && file == truth
                && apart.is_none(),
        );

        // FAIL-first: the whole state put back with each GDP block's ring and state left zeroed (a
        // restore that skipped them) answers other logits at the first step.
        m.reset()?;
        skip_gdp(m, true)?;
        let put = seq_resume(m, &s);
        skip_gdp(m, false)?;
        put?;
        let (skipped, skipped_rows) = steps_from(m, &[last], STEPS)?;
        let differ = truth_rows[0]
            .iter()
            .zip(&skipped_rows[0])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "state: the state put back with the GDP stores skipped answers {skipped:?}; its first \
             step's logits differ from the truth's at {differ} of {} entries",
            truth_rows[0].len()
        );
        check(ok, "skipped_gdp_state_is_red", differ > 0);
        Ok(())
    }

    /// The seat's own clauses (module doc) on the live server.
    fn seat_clauses(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
        (prompt, body_ids, shape): (&[u32], &[u32], &Shape),
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let err_log = dir.join("server.err");
        let log =
            std::fs::read_to_string(&err_log).map_err(|e| format!("{}: {e}", err_log.display()))?;
        let served_shape = Shape::of_log(&log)?;
        let same_plan = served_shape.as_ref() == Some(shape);
        println!(
            "seat: the server's plan {served_shape:?}; the body's {shape:?}; the same {same_plan}"
        );
        // Greedy, the turn's end not read: the body's walk takes every step.
        let body = json!({
            "prompt": prompt, "n_predict": STEPS, "temperature": 0, "return_tokens": true,
            "cache_prompt": false, "ignore_eos": true,
        });
        let (st, text) = curl(&url("/completion"), Some(&body), false)?;
        std::fs::write(dir.join("as_the_body.json"), &text)?;
        let v = json_of("/completion", st, &text)?;
        let served = ids_of(&v["tokens"])?;
        println!(
            "seat: the body's prompt as ids answers {served:?}; the body answered {body_ids:?}"
        );
        check(
            &mut ok,
            "answers_as_the_body",
            same_plan && served == body_ids,
        );
        let trip = match tool_call_round_trip(url, dir) {
            Ok(held) => held,
            Err(e) => {
                println!("tool_call_round_trip: {e}");
                false
            }
        };
        check(&mut ok, "tool_call_round_trip", trip);
        let streamed = match stream_carries_the_content(url, dir) {
            Ok(held) => held,
            Err(e) => {
                println!("stream_carries_the_content: {e}");
                false
            }
        };
        check(&mut ok, "stream_carries_the_content", streamed);
        let reused = match reuse_answers_as_cold(url, dir) {
            Ok(held) => held,
            Err(e) => {
                println!("reuse_answers_as_cold: {e}");
                false
            }
        };
        check(&mut ok, "reuse_answers_as_cold", reused);
        let hit = match prompt_cache_hit_answers_as_cold(url, dir) {
            Ok(held) => held,
            Err(e) => {
                println!("prompt_cache_hit_answers_as_cold: {e}");
                false
            }
        };
        check(&mut ok, "prompt_cache_hit_answers_as_cold", hit);
        ok &= serve_gate::saves_leave_the_request_path(&err_log)?;
        Ok(ok)
    }

    /// One greedy `/completion` of `ids` for [`STATE_TOKENS`] tokens with the prompt cache on and
    /// the model's end of turn ignored, its answer in `<dir>/<name>.json`: the ids, the positions
    /// kept of what the slot or the cache held (`timings.cache_n`) and the answer.
    fn generate(
        url: &dyn Fn(&str) -> String,
        ids: &[u32],
        dir: &Path,
        name: &str,
    ) -> Result<(Vec<u32>, u64, Value), GateError> {
        let body = json!({
            "prompt": ids, "n_predict": STATE_TOKENS, "temperature": 0, "return_tokens": true,
            "cache_prompt": true, "ignore_eos": true,
        });
        let (st, text) = curl(&url("/completion"), Some(&body), false)?;
        std::fs::write(dir.join(format!("{name}.json")), &text)?;
        let v = json_of("/completion", st, &text)?;
        let tokens = ids_of(&v["tokens"])?;
        let cache_n = v["timings"]["cache_n"]
            .as_u64()
            .ok_or("/completion: missing or invalid timings.cache_n")?;
        println!(
            "{name}: {} prompt ids, tokens {tokens:?}, cache_n {cache_n}",
            ids.len()
        );
        Ok((tokens, cache_n, v))
    }

    /// The prompt of the state clauses and the one that takes its slot, as ids on `url`'s server.
    fn state_prompts(url: &dyn Fn(&str) -> String) -> Result<(Vec<u32>, Vec<u32>), GateError> {
        let p = tokenized(url, &STATE_TEXT.repeat(STATE_REPEATS))?;
        let q = tokenized(url, &OTHER_TEXT.repeat(OTHER_REPEATS))?;
        if p.len() <= PASS_ROWS || q.is_empty() || p[0] == q[0] {
            return Err(format!(
                "the state prompts: P holds {} ids (past {PASS_ROWS} wanted) and starts {:?}, Q \
                 holds {} and starts {:?}; Q must start where P does not",
                p.len(),
                p.first(),
                q.len(),
                q.first()
            )
            .into());
        }
        Ok((p, q))
    }

    /// `prompt_cache_hit_answers_as_cold` (module doc), on the one-slot server at `url` with its
    /// prompt cache on: P cold, then P again on the live slot (kept up to the checkpoint at the
    /// prompt call's end, [`Body::kept`]), then Q, which takes the slot (P's state goes to the
    /// cache), then P: its `cache_n` is the same checkpoint's, which only the cache can give, and
    /// its ids are the cold run's. The three runs end the prompt at the same checkpoint and step
    /// its last id, so their ids are equal bit for bit by construction (`restore_is_exact`).
    fn prompt_cache_hit_answers_as_cold(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
    ) -> Result<bool, GateError> {
        let d = dir.join("prompt-cache");
        std::fs::create_dir_all(&d)?;
        let (p, q) = state_prompts(url)?;
        let kept = p.len() as u64 - 1;
        let (cold, cold_n, _) = generate(url, &p, &d, "cache_cold")?;
        let (live, live_n, _) = generate(url, &p, &d, "cache_live")?;
        let (_, other_n, _) = generate(url, &q, &d, "cache_other")?;
        let (back, back_n, _) = generate(url, &p, &d, "cache_back")?;
        println!(
            "prompt cache: P {} ids; cold kept {cold_n}; again on the live slot kept {live_n} (wants \
             {kept}) answering {live:?}; Q kept {other_n}; P back from the cache kept {back_n} (wants \
             {kept}) answering {back:?}; the cold run answered {cold:?}",
            p.len()
        );
        Ok(live_n == kept
            && other_n == 0
            && back_n == kept
            && live == cold
            && back == cold
            && cold.len() == STATE_TOKENS)
    }

    /// The file clauses (module doc), on three servers of their own in `<dir>/files`, one after
    /// the other, over one `--slot-save-path` folder:
    /// - one: P, whose answer makes the continuation C (P and its ids); the slot saved as the slot
    ///   file ([`SLOT_FILE`]) and as the cache file ([`CACHE_FILE`], the cache `base`), then the
    ///   truth, C's own answer on the live slot, which keeps every position of C but its last id.
    ///   The process is killed.
    /// - two (a fresh process): `GET /cache/files` lists the cache file loadable, `/cache/load`
    ///   loads it, and C answers the truth's ids with the saved positions kept
    ///   (`cache_file_load_is_the_straight_run`); a copy cut by its last byte is refused
    ///   `cache_corrupt` (422) with the server healthy and a fresh run of P giving P's first
    ///   answer.
    /// - three (a fresh process): the slot file restored into slot 0 (`n_restored` the positions
    ///   saved), then C answers the truth's ids with the saved positions kept.
    ///
    /// C's last id is stepped on the saved state in each, so the three answers are the same
    /// arithmetic on the same rows and equal bit for bit.
    fn file_clauses(c: &serve_gate::Clauses, dir: &Path) -> Result<bool, GateError> {
        let own = dir.join("files");
        let save = own.join("save");
        std::fs::create_dir_all(&save)?;
        let save_dir = save
            .to_str()
            .ok_or("the gate's directory is not UTF-8")?
            .to_owned();
        let file = ref_model_path()?;
        let ctx = CTX.to_string();
        let seat = SeatGate {
            model: c.model,
            kinds: c.kinds,
        };
        let start = |name: &str| -> Result<(Served, String, std::path::PathBuf), GateError> {
            let d = own.join(name);
            std::fs::create_dir_all(&d)?;
            let (mut cmd, mut all) = seat.command(&file)?;
            // The off arm: the saved states' answers are ids equal bit for bit.
            cmd.env(bloomery_levers::RESIDENCY, OFF);
            all.extend(
                [
                    "--port",
                    "0",
                    "--ctx",
                    ctx.as_str(),
                    "--slot-save-path",
                    save_dir.as_str(),
                ]
                .map(str::to_owned),
            );
            let all: Vec<&str> = all.iter().map(String::as_str).collect();
            let mut s = Served::spawn_cmd(cmd, &all, &d)?;
            let err_log = d.join("server.err");
            let addr = s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1))?;
            Ok((s, addr, d))
        };
        let mut ok = true;

        // One: P, the two saves, the truth, the kill.
        let (mut one, addr, d1) = start("one")?;
        let url = |p: &str| format!("http://{addr}{p}");
        let (p, _) = state_prompts(&url)?;
        let (a1, _, v1) = generate(&url, &p, &d1, "files_p")?;
        let slot = serve_gate::slot_of(&v1)?;
        let cont: Vec<u32> = p.iter().chain(&a1).copied().collect();
        let positions = (cont.len() - 1) as u64;
        let (st_slot, saved_slot) =
            slot_action(&url, slot, "save", &json!({ "filename": SLOT_FILE }))?;
        let (st_cache, saved_cache) = curl(
            &url("/cache/save"),
            Some(&json!({ "file": CACHE_FILE, "slot": slot, "name": "base" })),
            false,
        )?;
        println!("cache save: HTTP {st_cache}: {saved_cache}");
        let saved_cache: Value = serde_json::from_str(&saved_cache).unwrap_or(Value::Null);
        let (truth, truth_n, _) = generate(&url, &cont, &d1, "files_truth")?;
        println!("files one server stopped: {}", one.stop()?);
        let cache_path = save.join(format!("{CACHE_FILE}.bcache"));
        let mode = {
            use std::os::unix::fs::PermissionsExt;
            std::fs::metadata(&cache_path)
                .map(|m| m.permissions().mode() & 0o777)
                .ok()
        };
        check(
            &mut ok,
            "slot_file_saves_the_slot",
            st_slot == 200
                && saved_slot["n_saved"] == json!(positions)
                && save.join(SLOT_FILE).is_file()
                && truth_n == positions,
        );

        // Two: the cache file, in a fresh process.
        let (mut two, addr, d2) = start("two")?;
        let url = |p: &str| format!("http://{addr}{p}");
        let (st_list, listed) = curl(&url("/cache/files"), None, false)?;
        println!("cache files: HTTP {st_list}: {listed}");
        let listed: Value = serde_json::from_str(&listed).unwrap_or(Value::Null);
        let listed_file = listed["files"]
            .as_array()
            .and_then(|f| f.iter().find(|f| f["file"] == CACHE_FILE));
        let (st_load, loaded) = curl(
            &url("/cache/load"),
            Some(&json!({ "file": CACHE_FILE })),
            false,
        )?;
        println!("cache load: HTTP {st_load}: {loaded}");
        let loaded: Value = serde_json::from_str(&loaded).unwrap_or(Value::Null);
        let (back, back_n, _) = generate(&url, &cont, &d2, "files_cache_back")?;
        check(
            &mut ok,
            "cache_file_round_trip",
            st_cache == 200
                && saved_cache["entries"][0]["tokens"].as_u64() == Some(positions)
                && mode == Some(0o600)
                && st_list == 200
                && listed_file.is_some_and(|f| f["loadable"] == true)
                && !listed.to_string().contains("\"ids\"")
                && st_load == 200
                && loaded["loaded"][0]["name"] == "base"
                && loaded["loaded"][0]["tokens"].as_u64() == Some(positions),
        );
        println!(
            "cache file: {positions} positions saved from slot {slot}; the continuation after the \
             load, in a fresh process, kept {back_n} ids with {back:?} against the truth's \
             {truth:?} (kept {truth_n})"
        );
        check(
            &mut ok,
            "cache_file_load_is_the_straight_run",
            back == truth && back_n == positions && truth_n == positions,
        );
        let bytes = std::fs::read(&cache_path)?;
        std::fs::write(
            save.join(format!("{CACHE_CUT}.bcache")),
            &bytes[..bytes.len().saturating_sub(1)],
        )?;
        let (st_cut, cut) = curl(
            &url("/cache/load"),
            Some(&json!({ "file": CACHE_CUT, "overwrite": true })),
            false,
        )?;
        println!("cache load of the cut copy: HTTP {st_cut}: {cut}");
        let cut: Value = serde_json::from_str(&cut).unwrap_or(Value::Null);
        let (hst, health) = curl(&url("/health"), None, false)?;
        let (after, _, _) = generate(&url, &p, &d2, "files_p_after")?;
        check(
            &mut ok,
            "cache_file_cut_short_is_refused_before_the_engine",
            st_cut == 422
                && cut["error"]["type"] == "cache_corrupt"
                && hst == 200
                && health.contains("\"ok\"")
                && after == a1,
        );
        println!("files two server stopped: {}", two.stop()?);

        // Three: the slot file, in a fresh process.
        let (mut three, addr, d3) = start("three")?;
        let url = |p: &str| format!("http://{addr}{p}");
        let (st_restore, restored) =
            slot_action(&url, 0, "restore", &json!({ "filename": SLOT_FILE }))?;
        let (back, back_n, _) = generate(&url, &cont, &d3, "files_slot_back")?;
        println!(
            "slot file: {positions} positions saved from slot {slot} (written {}); restored into \
             slot 0 of a fresh process (read {}, restored {}); the continuation kept {back_n} ids \
             with {back:?} against the truth's {truth:?} (kept {truth_n})",
            saved_slot["n_written"], restored["n_read"], restored["n_restored"]
        );
        check(
            &mut ok,
            "slot_file_restores_into_a_fresh_server",
            st_restore == 200
                && restored["n_restored"] == json!(positions)
                && restored["n_read"] == saved_slot["n_written"]
                && back == truth
                && back_n == positions,
        );
        println!("files three server stopped: {}", three.stop()?);
        Ok(ok)
    }

    /// `nvme_tier_answers_as_the_body` (module doc): the seat under a host room of half its host
    /// expert bytes plans the other half on the NVMe tier and answers the body's ids.
    fn nvme_tier_answers_as_the_body(
        c: &serve_gate::Clauses,
        dir: &Path,
        (prompt, body_ids, shape): (&[u32], &[u32], &Shape),
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let file = ref_model_path()?;
        let room = (shape.host_bytes / NVME_ROOM_DIVISOR).to_string();
        let ctx = CTX.to_string();
        let seat = SeatGate {
            model: c.model,
            kinds: c.kinds,
        };
        // The plan alone, under the room and under the host's own reading (which holds every
        // hosted expert and pages none: the clause's `paged > 0` read there is its FAIL-first by
        // reading, as a seat whose plan carries no NVMe tier is red under the room).
        let paged_under = |name: &str, room: Option<&str>| -> Result<(bool, u64), GateError> {
            let levers = [
                (bloomery_levers::HOST_ROOM, room),
                (bloomery_levers::RESIDENCY, Some(OFF)),
            ];
            let (status, log, _) =
                seat.plan_under((dir, name), &file, &["--ctx", ctx.as_str()], &levers)?;
            let paged = match log.first(&record::PLAN)? {
                Some(r) => r.u64("paged")?,
                None => 0,
            };
            Ok((status.success(), paged))
        };
        let (planned, paged) = paged_under("nvme-plan", Some(&room))?;
        let (_, unset_paged) = paged_under("nvme-plan-unset", None)?;
        println!(
            "nvme: host room {room} B (1/{NVME_ROOM_DIVISOR} of the body's {} host expert bytes): \
             the plan exits ok {planned} and pages {paged} B; at the host's own reading it pages \
             {unset_paged} B",
            shape.host_bytes
        );
        check(&mut ok, "nvme_room_plans_the_tier", planned && paged > 0);
        if !planned {
            // A room the plan refuses starts no server: the refusal's text is above.
            check(&mut ok, "nvme_tier_answers_as_the_body", false);
            return Ok(ok);
        }
        let d = dir.join("nvme-room");
        std::fs::create_dir_all(&d)?;
        let (mut cmd, mut all) = seat.command(&file)?;
        cmd.env(bloomery_levers::HOST_ROOM, &room)
            .env(bloomery_levers::RESIDENCY, OFF);
        all.extend(["--port", "0", "--ctx", ctx.as_str()].map(str::to_owned));
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        let mut s = Served::spawn_cmd(cmd, &all, &d)?;
        let err_log = d.join("server.err");
        let addr = match s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1)) {
            Ok(addr) => addr,
            Err(e) => {
                println!("the paged server never listened: {e}");
                check(&mut ok, "nvme_tier_answers_as_the_body", false);
                return Ok(ok);
            }
        };
        let body = json!({
            "prompt": prompt, "n_predict": STEPS, "temperature": 0, "return_tokens": true,
            "cache_prompt": false, "ignore_eos": true,
        });
        let asked = curl(&format!("http://{addr}/completion"), Some(&body), false);
        println!("server stopped: {}", s.stop()?);
        let (st, text) = asked?;
        std::fs::write(d.join("as_the_body.json"), &text)?;
        let v = json_of("/completion", st, &text)?;
        let served = ids_of(&v["tokens"])?;
        let served_paged = match server_log(&err_log, c.kinds)?.first(&record::PLAN)? {
            Some(r) => r.u64("paged")?,
            None => 0,
        };
        println!(
            "nvme: the paged server's plan pages {served_paged} B; its ids {served:?}; the body's \
             {body_ids:?}"
        );
        check(
            &mut ok,
            "nvme_tier_answers_as_the_body",
            served_paged == paged && served == body_ids,
        );
        Ok(ok)
    }

    /// The seat's server and plan runner.
    fn seat_gate(c: &serve_gate::Clauses) -> SeatGate {
        SeatGate {
            model: c.model,
            kinds: c.kinds,
        }
    }

    /// The word of the first `xstream=` line of a server's stderr `text` (`xstream=<word> (<why>)`),
    /// `None` where it prints none.
    fn xstream_word(text: &str) -> Option<&str> {
        text.lines()
            .find_map(|l| l.strip_prefix("xstream="))
            .map(|rest| rest.split(' ').next().unwrap_or(""))
    }

    /// What the prompt calls' `tier census` records of `log` moved: the host slots the expert
    /// stream copied onto the card (`streamed`) and the bytes the residency machine put on it
    /// (`promote_bytes`), summed, and the records' count.
    fn prompt_moves(log: &record::Log) -> Result<(usize, u64, u64), GateError> {
        let (mut n, mut streamed, mut promoted) = (0, 0, 0);
        for r in log.all(&record::TIER_CENSUS)? {
            if r.word("phase")? == "prompt" {
                n += 1;
                streamed += r.u64("streamed")?;
                promoted += r.u64("promote_bytes")?;
            }
        }
        Ok((n, streamed, promoted))
    }

    /// `off_arm_runs_no_machine` (module doc), on the stderr of the server [`serve_gate::served_with_more`]
    /// ran in `<dir>/serve` under `BLOOMERY_RESIDENCY=off`.
    fn off_arm_runs_no_machine(c: &serve_gate::Clauses, dir: &Path) -> Result<bool, GateError> {
        let mut ok = true;
        let err = dir.join("serve").join("server.err");
        let text =
            std::fs::read_to_string(&err).map_err(|e| format!("read {}: {e}", err.display()))?;
        let log = server_log(&err, c.kinds)?;
        let (n, streamed, promoted) = prompt_moves(&log)?;
        let word = xstream_word(&text);
        let lever = residency_lever_is(&log, OFF, "set")?;
        println!(
            "off arm: the residency lever {OFF} set {lever}; the load's xstream word {word:?}; {n} \
             prompt census records moved {streamed} host slots to the card and {promoted} B onto it"
        );
        check(
            &mut ok,
            "off_arm_runs_no_machine",
            lever && word == Some("off") && n > 0 && streamed == 0 && promoted == 0,
        );
        Ok(ok)
    }

    /// The `residency lever` record, then the `plan` record, then the churn pool's `residency
    /// host` record.
    fn hosted_in_order(log: &record::Log) -> Result<bool, GateError> {
        let (lever, plan, host) = (
            log.first(&record::RESIDENCY_LEVER)?,
            log.first(&record::PLAN)?,
            log.first(&record::RESIDENCY_HOST)?,
        );
        Ok(matches!(
            (&lever, &plan, &host),
            (Some(l), Some(p), Some(h)) if l.at() < p.at() && p.at() < h.at()
        ))
    }

    /// `residency_lever_is_honoured` (module doc).
    fn residency_lever_is_honoured(c: &serve_gate::Clauses, dir: &Path) -> Result<bool, GateError> {
        let mut ok = true;
        let file = ref_model_path()?;
        let seat = seat_gate(c);
        let ctx = CTX.to_string();
        let plan_under = |name: &str, word: Option<&str>| {
            seat.plan_under(
                (dir, name),
                &file,
                &["--ctx", ctx.as_str()],
                &[(bloomery_levers::RESIDENCY, word)],
            )
        };
        let (mid_status, mid, _) = plan_under("plan-residency-mid", Some(SERVING))?;
        let (off_status, off, _) = plan_under("plan-residency-off", Some(OFF))?;
        let mid_ok = mid_status.success()
            && residency_lever_is(&mid, SERVING, "set")?
            && hosted_in_order(&mid)?;
        let off_ok = off_status.success()
            && residency_lever_is(&off, OFF, "set")?
            && no_residency_host(&off)?;
        println!(
            "residency: {SERVING} set with the pool after the plan {mid_ok}; off set with no pool \
             {off_ok}"
        );
        check(&mut ok, "residency_lever_is_honoured", mid_ok && off_ok);
        Ok(ok)
    }

    /// `residency_unset_runs_the_serving_word` (module doc): `--plan` with the lever removed from
    /// the environment, so the gate's own cannot stand in for unset.
    fn residency_unset_runs_the_serving_word(
        c: &serve_gate::Clauses,
        dir: &Path,
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let ctx = CTX.to_string();
        let (status, unset, _) = seat_gate(c).plan_under(
            (dir, "plan-residency-unset"),
            &ref_model_path()?,
            &["--ctx", ctx.as_str()],
            &[(bloomery_levers::RESIDENCY, None)],
        )?;
        let held = status.success()
            && residency_lever_is(&unset, SERVING, "place")?
            && hosted_in_order(&unset)?;
        println!(
            "residency: unset prints the lever at {SERVING} with why place, then the plan, then the \
             churn pool {held}"
        );
        check(&mut ok, "residency_unset_runs_the_serving_word", held);
        Ok(ok)
    }

    /// A server of the folder under `levers` (each set to its value, or removed from the
    /// environment where `None`) in `<dir>/<name>`, on [`CTX`].
    fn spawn_under(
        c: &serve_gate::Clauses,
        (dir, name): (&Path, &str),
        levers: &[(&str, Option<&str>)],
    ) -> Result<(Served, PathBuf), GateError> {
        let d = dir.join(name);
        std::fs::create_dir_all(&d)?;
        let (mut cmd, mut all) = seat_gate(c).command(&ref_model_path()?)?;
        for &(lever, value) in levers {
            match value {
                Some(v) => cmd.env(lever, v),
                None => cmd.env_remove(lever),
            };
        }
        all.extend(["--port", "0", "--ctx", CTX.to_string().as_str()].map(str::to_owned));
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        let s = Served::spawn_cmd(cmd, &all, &d)?;
        Ok((s, d))
    }

    /// `default_streams_the_prompt`, `default_answers_as_the_body` and `default_reuse_answers_as_cold`
    /// (module doc): the server with both levers removed from its environment.
    fn default_levers(
        c: &serve_gate::Clauses,
        dir: &Path,
        (prompt, body_ids, shape): (&[u32], &[u32], &Shape),
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let (mut s, d) = spawn_under(
            c,
            (dir, "default-levers"),
            &[
                (bloomery_levers::RESIDENCY, None),
                (bloomery_levers::XSTREAM, None),
                (bloomery_levers::DRAFT, None),
                (bloomery_levers::BULK_PROMPT, None),
            ],
        )?;
        let err_log = d.join("server.err");
        let addr = match s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1)) {
            Ok(addr) => addr,
            Err(e) => {
                println!("the server with both levers unset never listened: {e}");
                check(&mut ok, "default_streams_the_prompt", false);
                check(&mut ok, "default_answers_as_the_body", false);
                check(&mut ok, "default_reuse_answers_as_cold", false);
                return Ok(ok);
            }
        };
        let body = json!({
            "prompt": prompt, "n_predict": STEPS, "temperature": 0, "return_tokens": true,
            "cache_prompt": false, "ignore_eos": true,
        });
        let asked = curl(&format!("http://{addr}/completion"), Some(&body), false);
        // The log as the one request left it: the premise reads its prompt call alone.
        let log_text = std::fs::read_to_string(&err_log)
            .map_err(|e| format!("read {}: {e}", err_log.display()))?;
        let log = server_log(&err_log, c.kinds)?;
        let long_ids = prompt.repeat(LONG_REPEATS);
        let body = json!({
            "prompt": long_ids, "n_predict": STEPS, "temperature": 0, "return_tokens": true,
            "cache_prompt": true, "ignore_eos": true,
        });
        let long = curl(&format!("http://{addr}/completion"), Some(&body), false);
        let again = curl(&format!("http://{addr}/completion"), Some(&body), false);
        let chat_url = |path: &str| format!("http://{addr}{path}");
        let reused = match reuse_answers_as_cold(&chat_url, &d) {
            Ok(held) => held,
            Err(e) => {
                println!("default_reuse_answers_as_cold: {e}");
                false
            }
        };
        println!("server stopped: {}", s.stop()?);
        let (st, text) = asked?;
        std::fs::write(d.join("as_the_body.json"), &text)?;
        let served = ids_of(&json_of("/completion", st, &text)?["tokens"])?;
        let lever = residency_lever_is(&log, SERVING, "place")?;
        let word = xstream_word(&log_text);
        let (n, streamed, promoted) = prompt_moves(&log)?;
        println!(
            "default: residency lever {SERVING} place {lever}; the load's xstream word {word:?}; {n} \
             prompt census records moved {streamed} host slots to the card and {promoted} B onto it"
        );
        let drafted = log.first(&record::LOAD_DRAFT_HYBRID)?.is_some();
        let bulk = log_text
            .split_once("bulk_prompt=")
            .and_then(|(_, rest)| rest.lines().next());
        println!("default: the load's bulk prompt {bulk:?}");
        let (st, text) = long?;
        let first = json_of("/completion", st, &text)?;
        let (st, text) = again?;
        let second = json_of("/completion", st, &text)?;
        let (one, two) = (ids_of(&first["tokens"])?, ids_of(&second["tokens"])?);
        let kept = second["timings"]["cache_n"].as_u64();
        let draft_n = first["timings"]["draft_n"].as_u64();
        println!("default: a draft loaded {drafted}; the long answer's draft_n {draft_n:?}");
        check(
            &mut ok,
            "default_runs_the_draft",
            drafted && draft_n.is_some_and(|n| n > 0),
        );
        println!(
            "default: {} ids: {one:?}, prompt_n {}; again {two:?}, cache_n {kept:?}",
            long_ids.len(),
            first["timings"]["prompt_n"]
        );
        check(
            &mut ok,
            "default_runs_the_bulk_prompt",
            bulk.is_some_and(|b| b.starts_with("on (default) least="))
                && (one.len(), two.len()) == (STEPS, STEPS)
                && kept == Some(long_ids.len() as u64 - 1),
        );
        check(
            &mut ok,
            "default_streams_the_prompt",
            lever && word == Some("admit") && n > 0 && promoted > 0,
        );
        let same_plan = Shape::of_log(&log_text)?.as_ref() == Some(shape);
        let first_apart = served.iter().zip(body_ids).position(|(a, b)| a != b);
        println!(
            "default: the plan is the body's {same_plan}; the server's ids {served:?}; the body's \
             (no machine) {body_ids:?}; the first id apart {first_apart:?}"
        );
        check(
            &mut ok,
            "default_answers_as_the_body",
            same_plan && served == body_ids,
        );
        check(&mut ok, "default_reuse_answers_as_cold", reused);
        Ok(ok)
    }

    /// A server of the folder under `levers` that stops before it listens, failing, with `needle`
    /// among its stderr's words (the refusal's own): whether it did, printed. A server that listens
    /// is stopped and did not refuse.
    fn refused_at_load(
        c: &serve_gate::Clauses,
        (dir, name): (&Path, &str),
        levers: &[(&str, Option<&str>)],
        needle: &str,
    ) -> Result<bool, GateError> {
        let (mut s, d) = spawn_under(c, (dir, name), levers)?;
        let err_log = d.join("server.err");
        let listened = s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1));
        let refused = match &listened {
            Ok(addr) => {
                println!("{name}: the server listened at {addr}: nothing refused the levers");
                false
            }
            Err(e) => {
                let exited = s.child.try_wait()?.is_some_and(|st| !st.success());
                let text = std::fs::read_to_string(&err_log).unwrap_or_default();
                let named = text.contains(needle);
                println!(
                    "{name}: the server stopped before it listened ({e}): exited with a failure \
                     {exited}; its stderr holds {needle:?} {named}"
                );
                exited && named
            }
        };
        if listened.is_ok() {
            println!("server stopped: {}", s.stop()?);
        }
        Ok(refused)
    }

    /// `xstream_beside_residency_off_is_refused_by_name` and `xstream_split_is_refused_by_name`
    /// (module doc).
    fn xstream_refusals(c: &serve_gate::Clauses, dir: &Path) -> Result<bool, GateError> {
        let mut ok = true;
        let bare = refused_at_load(
            c,
            (dir, "xstream-residency-off"),
            &[
                (bloomery_levers::RESIDENCY, Some(OFF)),
                (bloomery_levers::XSTREAM, Some("admit")),
            ],
            "BLOOMERY_XSTREAM: a residency machine",
        )?;
        check(
            &mut ok,
            "xstream_beside_residency_off_is_refused_by_name",
            bare,
        );
        let split = refused_at_load(
            c,
            (dir, "xstream-split"),
            &[
                (bloomery_levers::RESIDENCY, Some(SERVING)),
                (bloomery_levers::XSTREAM, Some("split")),
            ],
            "the ring pass has no form for",
        )?;
        check(&mut ok, "xstream_split_is_refused_by_name", split);
        Ok(ok)
    }

    /// The one tool the round trip offers.
    fn tools() -> Value {
        json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "The current weather in a city.",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string", "description": "The city's name." } },
                    "required": ["city"]
                }
            }
        }])
    }

    /// The round trip's first turn.
    fn ask() -> Value {
        json!([{ "role": "user", "content": "What is the weather in Paris right now? Use the get_weather tool." }])
    }

    /// The `data:` payloads of an SSE body, and whether it ended with `[DONE]`.
    fn events(text: &str) -> Result<(Vec<Value>, bool), GateError> {
        let mut out = Vec::new();
        let mut done = false;
        for line in text.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data.trim() == "[DONE]" {
                done = true;
                continue;
            }
            out.push(serde_json::from_str(data).map_err(|e| format!("an event {data:?}: {e}"))?);
        }
        Ok((out, done))
    }

    /// `tool_call_round_trip` (module doc).
    fn tool_call_round_trip(url: &dyn Fn(&str) -> String, dir: &Path) -> Result<bool, GateError> {
        let body = json!({
            "messages": ask(),
            "tools": tools(),
            "temperature": 0,
            "max_tokens": 1024,
            "stream": false,
        });
        let (st, text) = curl(&url("/v1/chat/completions"), Some(&body), false)?;
        std::fs::write(dir.join("tool_call.json"), &text)?;
        let v = json_of("/v1/chat/completions", st, &text)?;
        let choice = &v["choices"][0];
        let call = &choice["message"]["tool_calls"][0];
        let name = call["function"]["name"].as_str().unwrap_or("");
        let args_text = call["function"]["arguments"].as_str().unwrap_or("");
        let args: Value = serde_json::from_str(args_text).unwrap_or(Value::Null);
        let city = args["city"].as_str().unwrap_or("");
        let id = call["id"].as_str().unwrap_or("");
        let finish = choice["finish_reason"].as_str().unwrap_or("");
        let called = name == "get_weather"
            && city.contains("Paris")
            && !id.is_empty()
            && finish == "tool_calls";
        println!(
            "tool call: finish_reason {finish:?}, id {id:?}, name {name:?}, arguments {args_text:?}; \
             content {:?}; held {called}",
            choice["message"]["content"]
        );
        // The same turn streamed: the call's name and arguments in the deltas, then `[DONE]`.
        let mut streamed_body = body;
        streamed_body["stream"] = json!(true);
        let (st, text) = curl(&url("/v1/chat/completions"), Some(&streamed_body), true)?;
        std::fs::write(dir.join("tool_call_stream.txt"), &text)?;
        if st != 200 {
            return Err(format!("the streamed tool turn answered {st}").into());
        }
        let (evs, done) = events(&text)?;
        let mut s_name = String::new();
        let mut s_args = String::new();
        let mut s_finish = String::new();
        for e in &evs {
            let ch = &e["choices"][0];
            if let Some(calls) = ch["delta"]["tool_calls"].as_array() {
                for c in calls {
                    s_name.push_str(c["function"]["name"].as_str().unwrap_or(""));
                    s_args.push_str(c["function"]["arguments"].as_str().unwrap_or(""));
                }
            }
            if let Some(f) = ch["finish_reason"].as_str() {
                s_finish = f.to_owned();
            }
        }
        let streamed = s_name == name && s_args == args_text && s_finish == "tool_calls" && done;
        println!(
            "tool call streamed: {} events, name {s_name:?}, arguments {s_args:?}, finish_reason \
             {s_finish:?}, [DONE] {done}; equal to the plain turn's {streamed}",
            evs.len()
        );
        // The call and its result sent back.
        let mut messages = ask();
        let list = messages.as_array_mut().ok_or("the turn's messages")?;
        list.push(json!({ "role": "assistant", "content": null, "tool_calls": [call] }));
        list.push(json!({
            "role": "tool",
            "tool_call_id": id,
            "content": "{\"city\": \"Paris\", \"temperature_c\": 18, \"sky\": \"clear\"}"
        }));
        let back = json!({
            "messages": messages,
            "tools": tools(),
            "temperature": 0,
            "max_tokens": 1024,
            "stream": false,
        });
        let (st, text) = curl(&url("/v1/chat/completions"), Some(&back), false)?;
        std::fs::write(dir.join("tool_result.json"), &text)?;
        let v = json_of("/v1/chat/completions", st, &text)?;
        let answer = v["choices"][0]["message"]["content"].as_str().unwrap_or("");
        let finish = v["choices"][0]["finish_reason"].as_str().unwrap_or("");
        let read = finish == "stop" && answer.contains("18");
        println!(
            "tool result: finish_reason {finish:?}, content {answer:?}; reads the result {read}"
        );
        Ok(called && streamed && read)
    }

    /// A greedy chat of [`TURN_TOKENS`] with each step's two best logprobs, the prompt cache as
    /// `cache` says: the reply and the prompt tokens the slot kept.
    fn turn(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
        name: &str,
        (messages, cache): (&Value, bool),
    ) -> Result<(ChatReply, u64, Value), GateError> {
        let mut body = greedy_chat(&json!({ "messages": messages }), TURN_TOKENS);
        body["cache_prompt"] = json!(cache);
        let (st, text) = curl(&url("/v1/chat/completions"), Some(&body), false)?;
        std::fs::write(dir.join(format!("{name}.json")), &text)?;
        let reply = answered(st, &text)?;
        let v = json_of("/v1/chat/completions", st, &text)?;
        let kept = v["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .ok_or_else(|| format!("{name}: the usage names no cached_tokens"))?;
        Ok((reply, kept, v["choices"][0]["message"].clone()))
    }

    /// Where `live`'s ids part from the empty slot's (`cold`, with the two best logprobs a step:
    /// the runner-up id and its gap to the best) and whether that holds: the same ids to the end,
    /// or the first different id being the empty slot's runner-up. The gap is printed, not judged:
    /// how far a pass's logits lie from its steps' depends on the prompt (0.94 to 4.4 at the
    /// largest logit), so no gap parts a flip of near ties from a fault.
    fn part_verdict(live: &[u32], cold: &[u32], second: &[Option<(u32, f64)>]) -> (String, bool) {
        let same = live.iter().zip(cold).take_while(|(a, b)| a == b).count();
        if same == live.len() && same == cold.len() {
            (format!("the answers agree on all {same} ids"), true)
        } else if same < live.len() && same < cold.len() {
            match second.get(same).copied().flatten() {
                Some((runner, gap)) => (
                    format!(
                        "the answers agree on {same} ids and part at id {same}: the live slot's {} \
                         against the empty slot's runner-up {runner} at a gap of {gap:.3}",
                        live[same]
                    ),
                    runner == live[same],
                ),
                None => (
                    format!("the answers part at id {same}: no runner-up in the answer"),
                    false,
                ),
            }
        } else {
            (
                format!(
                    "the answers agree on {same} ids and one ended there ({} and {} ids)",
                    live.len(),
                    cold.len()
                ),
                false,
            )
        }
    }

    /// [`part_verdict`]'s FAIL-first by reading, on forged answers that need no model: a part at a
    /// runner-up holds; a part at an id that is not the runner-up is red; an answer that ends
    /// early is red. True where all three read so.
    fn part_verdict_reads_each_leg() -> bool {
        const RUNNER: u32 = u32::MAX;
        let second = [Some((RUNNER, 0.0))];
        let runner = part_verdict(&[RUNNER], &[0], &second).1;
        let stray = part_verdict(&[RUNNER - 1], &[0], &second).1;
        let ended = part_verdict(&[0, 1], &[0], &second).1;
        println!(
            "part_verdict on forged answers: the runner-up holds {runner}; a stray id holds \
             {stray}; an early end holds {ended}"
        );
        runner && !stray && !ended
    }

    /// `reuse_answers_as_cold` (module doc).
    fn reuse_answers_as_cold(url: &dyn Fn(&str) -> String, dir: &Path) -> Result<bool, GateError> {
        let ask1 = json!([{ "role": "user", "content": "Write a short Python function that returns the n-th Fibonacci number." }]);
        let (first, _, _) = turn(url, dir, "reuse_turn1", (&ask1, true))?;
        let mut ask2 = ask1;
        let list = ask2.as_array_mut().ok_or("the turn's messages")?;
        // A reply of the client's own, as an agent's history holds one: its ids part from the
        // tokens the slot decoded at the first one, so the slot goes back to the first turn's
        // end checkpoint and feeds the rest.
        list.push(json!({ "role": "assistant", "content": REPLY }));
        list.push(
            json!({ "role": "user", "content": "Now make it iterative and add a docstring." }),
        );
        let (live, kept, _) = turn(url, dir, "reuse_turn2", (&ask2, true))?;
        let (cold, cold_kept, _) = turn(url, dir, "reuse_turn2_cold", (&ask2, false))?;
        // The server runs a prompt's last id as a step, so the first turn's checkpoint stands
        // one id short of its prompt.
        let least = first.prompt.saturating_sub(1);
        let restored = kept >= least && cold_kept == 0;
        let (parted, held) = part_verdict(&live.ids, &cold.ids, &cold.second);
        println!(
            "reuse: the first turn's prompt {} tokens; the second {} tokens kept {kept} (at least \
             {least}) and {} on the empty slot; {parted}",
            first.prompt, live.prompt, cold_kept
        );
        Ok(restored && held && part_verdict_reads_each_leg())
    }

    /// `stream_carries_the_content` (module doc).
    fn stream_carries_the_content(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
    ) -> Result<bool, GateError> {
        let body = json!({
            "messages": [{ "role": "user", "content": "Name the capital of France in one word." }],
            "temperature": 0,
            "max_tokens": 512,
            "stream": true,
        });
        let (st, text) = curl(&url("/v1/chat/completions"), Some(&body), true)?;
        std::fs::write(dir.join("stream.txt"), &text)?;
        if st != 200 {
            return Err(format!("the streamed turn answered {st}").into());
        }
        let (evs, done) = events(&text)?;
        let mut content = String::new();
        let mut reasoning = String::new();
        for e in &evs {
            let d = &e["choices"][0]["delta"];
            content.push_str(d["content"].as_str().unwrap_or(""));
            reasoning.push_str(d["reasoning_content"].as_str().unwrap_or(""));
        }
        let held = !content.trim().is_empty() && done && !content.contains("[THINK]");
        println!(
            "stream: {} events, reasoning {} chars, content {content:?}, [DONE] {done}; held {held}",
            evs.len(),
            reasoning.len()
        );
        Ok(held)
    }
    /// The image clauses (module doc).
    mod image {
        use std::path::Path;
        use std::time::Duration;

        use bloomery_gpu::folder::Folder;
        use bloomery_gpu::media::{MediaBody, MediaSpan};
        use bloomery_gpu_gates::generate::Place;
        use bloomery_gpu_gates::record;
        use bloomery_gpu_gates::serve_client::{
            SeatGate, Served, answered, base64, check, curl, greedy_chat, server_log,
        };
        use bloomery_gpu_gates::{GateError, model_file};
        use bloomery_gpu_mistral5::body::{Body, PASS_ROWS};
        use bloomery_gpu_vision::pixtral::Encoder;
        use model::arch::mistral5::place::{plan_inputs, ship};
        use serde_json::json;
        use vision::Rgb8;
        use vision::arch::pixtral::TokenLimits;
        use vision::arch::pixtral::consolidated::{self, Consolidated};
        use vision::arch::pixtral::mistral_common as mc;

        use super::{CTX, LISTEN_POLLS, OFF, Shape};
        use crate::image_prompt;

        /// The photo of the image clauses, from the repository.
        const IMAGE: &str = "../../tools/ref/vision/scenes/photo-toaster.png";

        /// The question the chat asks beside the image.
        const ASK: &str = "What is in this picture? Answer in one sentence.";

        /// The ids the two answers are compared on: the model's think span opens the answer, so this is
        /// the start of its reasoning about the picture.
        const IDS: usize = 24;

        /// The most card experts the image clauses' plans hold, all cards together
        /// (`BLOOMERY_CARD_EXPERTS_CAP`): under what the plan with the tower's reserve holds
        /// [derived: 6,720 at [`CTX`] without it, less the tower's 4.1 GB at about 3.3 MB an
        /// expert, about 5,470], so the in-process body (no reserve) and the server (the reserve)
        /// hold the same experts.
        pub const EXPERTS_CAP: u64 = 4200;

        pub fn clauses(
            c: &super::serve_gate::Clauses,
            dir: &Path,
            folder: &Path,
        ) -> Result<bool, GateError> {
            let mut ok = tower_reserve_is_planned(c, dir, folder)?;
            let d = dir.join("image");
            std::fs::create_dir_all(&d)?;
            let reference = match reference(folder, &d) {
                Ok(r) => r,
                Err(e) => {
                    println!("the reference run: {e}");
                    check(&mut ok, "image_rows_decide_the_answer", false);
                    check(&mut ok, "image_chat_answers_as_the_cli", false);
                    return Ok(ok);
                }
            };
            check(
                &mut ok,
                "image_rows_decide_the_answer",
                reference.with_rows != reference.without_rows,
            );
            ok &= image_chat_answers_as_the_cli(c, &d, folder, &reference)?;
            Ok(ok)
        }

        /// `tower_reserve_is_planned` (module doc).
        fn tower_reserve_is_planned(
            c: &super::serve_gate::Clauses,
            dir: &Path,
            folder: &Path,
        ) -> Result<bool, GateError> {
            let mut ok = true;
            let seat = SeatGate {
                model: c.model,
                kinds: c.kinds,
            };
            let ctx = CTX.to_string();
            let mmproj = folder.to_str().ok_or("the folder's path is not UTF-8")?;
            // No cap: the plan's own card experts, with and without the tower's reserve.
            let uncapped = [
                (bloomery_levers::CARD_EXPERTS_CAP, None),
                (bloomery_levers::RESIDENCY, Some(OFF)),
            ];
            // A run's exit, its card experts and its tower's seat word and reserve.
            type Planned = (bool, u64, Option<(String, u64)>);
            let experts = |name: &str, args: &[&str]| -> Result<Planned, GateError> {
                let mut all = vec!["--ctx", ctx.as_str()];
                all.extend(args);
                let (status, log, _) = seat.plan_under((dir, name), folder, &all, &uncapped)?;
                let held = match log.first(&record::PLAN)? {
                    Some(r) => r.u64("card_experts")?,
                    None => 0,
                };
                let tower = match log.first(&record::VISION_SEAT)? {
                    Some(r) => Some((r.word("seat")?.to_owned(), r.u64("reserve")?)),
                    None => None,
                };
                Ok((status.success(), held, tower))
            };
            let (none_ok, none, no_tower) = experts("image-plan-no-mmproj", &["--no-mmproj"])?;
            let (plain_ok, plain, own) = experts("image-plan-folder", &[])?;
            let (with_ok, with, asked) = experts("image-plan-mmproj", &["--mmproj", mmproj])?;
            println!(
                "image plan at ctx {CTX}: --no-mmproj plans {none} card experts (exit ok \
                 {none_ok}, tower {no_tower:?}); the folder alone {plain} (exit ok {plain_ok}, \
                 tower {own:?}); with --mmproj {with} (exit ok {with_ok}, tower {asked:?}), the \
                 tower costs {} experts",
                none.saturating_sub(with)
            );
            let on_demand = own == Some(("on-demand".to_owned(), 0)) && plain == none;
            let reserved = asked
                .as_ref()
                .is_some_and(|(seat, reserve)| seat == "stage-reserve" && *reserve > 0);
            println!(
                "image plan: the folder's own tower is on demand and costs no expert {on_demand}; \
                 --mmproj keeps it on the card {reserved}"
            );
            check(
                &mut ok,
                "tower_reserve_is_planned",
                none_ok
                    && plain_ok
                    && with_ok
                    && no_tower.is_none()
                    && on_demand
                    && reserved
                    && with > 0
                    && with < plain,
            );
            Ok(ok)
        }

        /// What the in-process run answers: its plan's shape, the ids of the prompt, the ids with the
        /// image's rows and without them.
        struct Reference {
            shape: Shape,
            prompt_ids: usize,
            with_rows: Vec<u32>,
            without_rows: Vec<u32>,
        }

        /// The image of [`IMAGE`] through the tower and the placed body in this process, as
        /// `generate_mistral5_image` runs it: the tower first, then dropped, then the model; the
        /// body's plan at [`EXPERTS_CAP`] card experts.
        fn reference(folder: &Path, dir: &Path) -> Result<Reference, GateError> {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(IMAGE);
            let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let rgb = Rgb8::from_bytes(&bytes)?;
            let (cols, rows) = mc::grid(rgb.width, rgb.height);
            let tekken = image_prompt::tekken_of(folder)?;
            let tok = tekken.tokenizer()?;
            let ids = image_prompt::image_prompt(&tok, ASK, (cols, rows))?;
            let span = mc::spans(&ids)?
                .into_iter()
                .next()
                .ok_or("the prompt holds no image run")?;
            println!(
                "image: {}x{} -> grid {cols}x{rows}, {} tower rows, prompt {} ids",
                rgb.width,
                rgb.height,
                span.at.len(),
                ids.len()
            );
            std::fs::write(
                dir.join("prompt_ids.json"),
                serde_json::to_string(&ids).map_err(|e| format!("prompt ids: {e}"))?,
            )?;
            // Phase 1: the tower on the card, then off it.
            let rows_bf16 = {
                let hp = consolidated::hparams_of(folder)?;
                let src = Consolidated::open(folder, &hp)?;
                let (ctx, stream) = bloomery_gpu::capsync::fresh_stream(0)?;
                let limits = TokenLimits::new(1, cols * rows)?;
                let mut enc = Encoder::load_from(&ctx, &stream, hp, &src, limits)?;
                let patches = mc::preprocess(&rgb)?;
                let encoded = enc.encode(&patches)?;
                stream.synchronize()?;
                encoded.rows.buf().to_host_vec(&stream)?
            };
            // Phase 2: the placed model at the seat's plan, capped.
            let levers = bloomery_levers::at_main(&[
                bloomery_levers::CARD_BUDGET,
                bloomery_levers::CARD_EXPERTS_CAP,
                bloomery_levers::EXPERT_RANK,
            ])?;
            let opened = model_file::open_folder(folder)?;
            let inputs = plan_inputs(&opened.header, PASS_ROWS)?;
            let a = Place::A.on_host()?;
            let machine = a.machine(None, None)?(inputs.model.layers);
            let mut place = inputs.plan_levers(&levers)?;
            ship(&inputs.model, &mut place)?;
            place.card_experts_cap = Some(EXPERTS_CAP);
            let plan = inputs.plan(&machine, CTX, &place)?;
            let shape = Shape::of_log(&record::plan(a.name(), &machine, &plan).emit(true))?
                .ok_or("the gate's own plan record reads back as no plan record")?;
            println!("image body: plan {shape:?}");
            let model = Folder::new(opened.header, opened.source);
            let ctx = usize::try_from(CTX)?;
            let mut m =
                Body::open_placed(model, (&plan, &inputs), 0, levers.host(), (ctx, PASS_ROWS))?;
            m.capture_step()?;
            let n = ids.len();
            let walk = |m: &mut bloomery_gpu::GpuModel<Body>| -> Result<Vec<u32>, GateError> {
                let mut out = vec![m.step(&ids[n - 1..])?];
                while out.len() < IDS {
                    out.push(m.step(&out[out.len() - 1..])?);
                }
                Ok(out)
            };
            // As the server feeds a prompt: the call to one id short, the last id stepped.
            Body::prefill_media(
                &mut m,
                &ids[..n - 1],
                &[MediaSpan {
                    at: span.at,
                    rows: &rows_bf16,
                }],
            )?;
            let with_rows = walk(&mut m)?;
            m.reset()?;
            Body::prompt_kept(&mut m, &ids[..n - 1])?;
            let without_rows = walk(&mut m)?;
            println!("image body: ids with the rows {with_rows:?}; without {without_rows:?}");
            drop(m);
            Ok(Reference {
                shape,
                prompt_ids: n,
                with_rows,
                without_rows,
            })
        }

        /// `image_chat_answers_as_the_cli` (module doc): a server with `--mmproj <folder>` under the
        /// same card experts answers the photo chat with the reference's ids.
        fn image_chat_answers_as_the_cli(
            c: &super::serve_gate::Clauses,
            dir: &Path,
            folder: &Path,
            r: &Reference,
        ) -> Result<bool, GateError> {
            let mut ok = true;
            let seat = SeatGate {
                model: c.model,
                kinds: c.kinds,
            };
            let ctx = CTX.to_string();
            let mmproj = folder.to_str().ok_or("the folder's path is not UTF-8")?;
            let (mut cmd, mut all) = seat.command(folder)?;
            cmd.env(bloomery_levers::CARD_EXPERTS_CAP, EXPERTS_CAP.to_string())
                .env(bloomery_levers::RESIDENCY, OFF);
            all.extend(
                ["--port", "0", "--ctx", ctx.as_str(), "--mmproj", mmproj].map(str::to_owned),
            );
            let all: Vec<&str> = all.iter().map(String::as_str).collect();
            let mut s = Served::spawn_cmd(cmd, &all, dir)?;
            let err_log = dir.join("server.err");
            let addr = match s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1)) {
                Ok(addr) => addr,
                Err(e) => {
                    println!("the image server never listened: {e}");
                    check(&mut ok, "image_chat_answers_as_the_cli", false);
                    return Ok(ok);
                }
            };
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(IMAGE);
            let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let body = greedy_chat(
                &json!({ "messages": [{ "role": "user", "content": [
                    { "type": "text", "text": ASK },
                    { "type": "image_url", "image_url": {
                        "url": format!("data:image/png;base64,{}", base64(&bytes)) } },
                ] }] }),
                IDS,
            );
            let asked = curl(
                &format!("http://{addr}/v1/chat/completions"),
                Some(&body),
                false,
            );
            println!("image server stopped: {}", s.stop()?);
            let (st, text) = asked?;
            std::fs::write(dir.join("image_chat.json"), &text)?;
            let log = server_log(&err_log, c.kinds)?;
            let seated = log.first(&record::VISION)?.is_some();
            let served_shape = Shape::of_log(&std::fs::read_to_string(&err_log)?)?;
            let same_plan = served_shape.as_ref() == Some(&r.shape);
            let reply = match answered(st, &text) {
                Ok(reply) => reply,
                Err(e) => {
                    println!("image chat: {e}");
                    check(&mut ok, "image_chat_answers_as_the_cli", false);
                    return Ok(ok);
                }
            };
            println!(
                "image chat: the tower's vision record {seated}; the server's plan {served_shape:?}, the \
                 reference's {:?}, the same {same_plan}; prompt {} tokens (the reference's {} ids); ids \
                 {:?}; the reference {:?}",
                r.shape, reply.prompt, r.prompt_ids, reply.ids, r.with_rows
            );
            check(
                &mut ok,
                "image_chat_answers_as_the_cli",
                seated
                    && same_plan
                    && reply.prompt == u64::try_from(r.prompt_ids)?
                    && reply.ids == r.with_rows,
            );
            Ok(ok)
        }
    }
}
