//! `gate_mistral5_serve` — the Mistral 5 seat of `bloomery-serve` against the model it serves, on
//! the Nano's checkpoint folder: the body's checkpoint restore, then the seat on the same folder.
//!
//!     gate_mistral5_serve --dir <dir>
//!
//! On the folder `BLOOMERY_REF_MODEL` names (the Nano's). Real tier only (no fixture cut of the
//! family serves a chat turn). The seat serves one sequence on one card. Every server is
//! `bloomery-serve --model mistral5 -m <folder> …` beside this binary, `BLOOMERY_REF_MODEL`
//! removed from its environment. Logs per server in `<dir>/<name>/` (`server.err`, the answers).
//! The recipe sets `BLOOMERY_CARD_EXPERTS_CAP` below what either plan's card holds, so the body
//! here and every server hold the same experts on the card (a share's arithmetic differs from
//! another's within `gate_mistral5_real`'s split band, not bit for bit).
//!
//! The body, in this process, planned as the seat plans an unset `--place` (`Place::A`'s machine,
//! the levers' plan with the shipped rank, at [`CTX`]) and loaded as the seat loads it (passes of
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
//! The server:
//! - `parallel_above_one_is_refused`, `load_and_listen`, `chat_answers_a_turn`,
//!   `chat_splits_the_reasoning_at_the_models_tags`, `chat_ends_at_the_turn_end`,
//!   `live_slot_keeps_the_prefix`: the shared clauses (`shared/serve_gate.rs`), the prefix clause
//!   at the checkpoint cut's fact with the pass's band ([`serve_gate::Cut::CheckpointBand`]):
//!   the extended request keeps the first prompt's end, and the same request on an empty slot
//!   keeps nothing (its answer is `reuse_answers_as_cold`'s to judge; the seat records no
//!   residency lever: the experts stay where the plan put them).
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
//!   where the live slot's id is the empty slot's runner-up within [`PART_GAP_MAX`]: the empty
//!   slot feeds as one pass the positions the live slot fed as steps or as another unit split
//!   ([`serve_gate::Cut::CheckpointBand`]). The restore itself is bit for bit
//!   (`restore_is_exact`). FAIL-first by reading, on forged answers in the same run
//!   ([`part_verdict_reads_each_leg`]): a part inside the band holds; a part at an id that is
//!   not the runner-up, a runner-up past the band and an answer that ends early are red.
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
//! Then the residency and expert-stream levers the seat reads like its siblings (the machine is
//! asked for and never a default, so the default server above is the `off` arm):
//! - `default_runs_no_machine`: the default server's stderr names `xstream=off` and its prompt
//!   `tier census` records moved no expert (`streamed` and `promote_bytes` 0).
//! - `residency_lever_is_honoured`: `--plan` under `BLOOMERY_RESIDENCY=mid-p0-s1` exits 0 and
//!   prints the `residency lever` record at that word with why `set`, then the `plan` record, then
//!   the churn pool's `residency host` record; under `off` the record says `off` and no pool; unset
//!   prints neither (FAIL-first: the lever out of the seat's `ACTS_ON` refuses the word by name).
//! - `residency_lever_streams_the_prompt` and `residency_levers_answer_as_the_body`: a server on
//!   the folder under `BLOOMERY_RESIDENCY=mid-p0-s1` and no `BLOOMERY_XSTREAM` (the common rule
//!   answers `admit`, the form refusal of `split` falling back) prints `xstream=admit`, and the
//!   prompt call's `tier census` record moves bytes onto the card (`promote_bytes` > 0, the
//!   premise that keeps the second from proving nothing); the body's prompt as ids on
//!   `/completion` (the same plan, cache off, greedy) answers the ids the body answered with no
//!   machine (FAIL-first: the expert stream out of the seat turns the premise red; the machine's
//!   down copy skipped turns the ids red).
//! - `residency_reuse_answers_as_cold`: on that same server the two-turn chat of
//!   `reuse_answers_as_cold` (the end checkpoint restored where the second turn extends the first,
//!   the empty slot's answer beside it) holds with the machine on: the cut, the restore and the
//!   machine's kept placement meet in a client's conversation.
//! - `xstream_without_residency_is_refused_by_name`: `BLOOMERY_XSTREAM=admit` with no residency
//!   word stops the server before it listens, the stream's refusal naming the lever and the
//!   machine it needs (FAIL-first: the expert stream out of the seat lets it listen).
//! - `xstream_split_is_refused_by_name`: `BLOOMERY_XSTREAM=split` under the residency word stops
//!   the server before it listens with the form refusal, whose text says the ring pass has no
//!   form for the family's experts (FAIL-first by reading: the text is the body's own).
//! After the NVMe servers, the images (`--mmproj <folder>`: the folder's own Pixtral tower, seated as a
//! stage-card reserve the plan counts):
//! - `tower_reserve_is_planned`: `--plan` with `--mmproj <folder>` exits 0 and plans fewer card experts
//!   than `--plan` without it (the card holds the tower's weights and activations,
//!   `card::of` bytes), and `--plan` on the folder alone drops the tower by name
//!   (`vision_seat ... seat=not-loaded`, `vision::kept`: an auto-discovered tower that costs the
//!   plan experts stays off); both under no expert cap.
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
    use std::sync::Arc;
    use std::time::Duration;

    use bloomery_gpu::folder::Folder;
    use bloomery_gpu_gates::generate::Place;
    use bloomery_gpu_gates::record::Log;
    use bloomery_gpu_gates::serve_client::{
        ChatReply, SeatGate, Served, answered, check, curl, greedy_chat, ids_of, json_of,
        no_residency_host, residency_lever_is, server_log,
    };
    use bloomery_gpu_gates::{GateError, model_file, record, ref_model_path};
    use bloomery_gpu_mistral5::body::{Body, PASS_ROWS};
    use model::arch::mistral5::place::{plan_inputs, shipped_rank};
    use serde_json::{Value, json};

    use crate::serve_gate;

    /// The slot's positions the server is asked for, and the body's.
    const CTX: u64 = 8192;

    /// The token that closes the model's turn, as its vocabulary spells it.
    const TURN_END: &str = "</s>";

    /// The conv ring's slots (`gpu-mistral5` `gdp.rs`, `RING_ROWS`).
    const RING_ROWS: usize = 11;

    /// The logits of the prompt as the body's pass against the prompt as steps, max |delta|:
    /// `gate_mistral5_real`'s `PASS_LOGIT_MAX_ABS` (PIN 2026-12-18: 1.5 times the measured 0.940,
    /// RTX 5090).
    const PASS_LOGIT_MAX_ABS: f64 = 1.41;

    /// The largest gap between the two best logprobs at which a request on an empty slot may pick
    /// another id than the live slot's [derived]: each run's logits lie within
    /// [`PASS_LOGIT_MAX_ABS`] of the steps' arithmetic, so the two runs' within twice it, and a pick
    /// flips only where the gap is at most twice that: 4 x 1.41.
    const PART_GAP_MAX: f64 = 4.0 * PASS_LOGIT_MAX_ABS;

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

    /// The residency word the lever clauses run: the common serving word (no seed expert pinned,
    /// one slot a layer freed for flips), the one the sibling seats resolve unset.
    const MID: &str = "mid-p0-s1";

    /// Steps past the checkpoint: past the ring's slots, so every slot is rewritten.
    const STEPS: usize = 16;
    const _: () = assert!(STEPS > RING_ROWS);

    /// The body clauses' prompt: plain text, long enough to span two of the pass's units.
    const PROMPT: &str = "The archive kept its ledgers in a cold room under the library. Each \
                          ledger listed the ships that came into the harbour, their cargo, the \
                          weather of the day and the name of the clerk who wrote the line. ";

    /// How many times [`PROMPT`] is repeated.
    const PROMPT_REPEATS: usize = 12;

    const WHAT: &str = "gate_mistral5_serve";

    /// The body clauses' prompt, the ids the body answered and its plan's shape.
    type Body3 = (Vec<u32>, Vec<u32>, Shape);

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
        let dir = serve_gate::dir_of(&c)?;
        std::fs::create_dir_all(&dir)?;
        let mut ok = true;
        let (prompt, body_ids, shape) = body_clauses(&folder, &mut ok)?;
        ok &= serve_gate::parallel_above_one_is_refused(&c, &dir)?;
        // The seat resolves no residency word: the body keeps every expert where the plan put it.
        ok &= serve_gate::served_with_more(
            &c,
            &dir,
            serve_gate::Ask::THINK_SPAN,
            false,
            &mut |url: &dyn Fn(&str) -> String, d: &Path| {
                seat_clauses(url, d, (&prompt, &body_ids, &shape))
            },
        )?;
        ok &= nvme_tier_answers_as_the_body(&c, &dir, (&prompt, &body_ids, &shape))?;
        ok &= default_runs_no_machine(&c, &dir)?;
        ok &= residency_lever_is_honoured(&c, &dir)?;
        ok &= residency_levers(&c, &dir, (&prompt, &body_ids, &shape))?;
        ok &= xstream_refusals(&c, &dir)?;
        ok &= image::clauses(&c, &dir, &folder)?;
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
        if place.expert_rank.is_none() {
            place.expert_rank = shipped_rank(&inputs.model)?.map(Arc::new);
        }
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
        drop(m);
        Ok((prompt, ids, shape))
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
            let levers = [(bloomery_levers::HOST_ROOM, room)];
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
        cmd.env(bloomery_levers::HOST_ROOM, &room);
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

    /// `default_runs_no_machine` (module doc), on the stderr of the server [`serve_gate::served_with_more`]
    /// ran in `<dir>/serve`.
    fn default_runs_no_machine(c: &serve_gate::Clauses, dir: &Path) -> Result<bool, GateError> {
        let mut ok = true;
        let err = dir.join("serve").join("server.err");
        let text =
            std::fs::read_to_string(&err).map_err(|e| format!("read {}: {e}", err.display()))?;
        let (n, streamed, promoted) = prompt_moves(&server_log(&err, c.kinds)?)?;
        let word = xstream_word(&text);
        println!(
            "default: the load's xstream word {word:?}; {n} prompt census records moved {streamed} \
             host slots to the card and {promoted} B onto it"
        );
        check(
            &mut ok,
            "default_runs_no_machine",
            word == Some("off") && n > 0 && streamed == 0 && promoted == 0,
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
        let (mid_status, mid, _) = plan_under("plan-residency-mid", Some(MID))?;
        let (off_status, off, _) = plan_under("plan-residency-off", Some("off"))?;
        let (unset_status, unset, _) = plan_under("plan-residency-unset", None)?;
        let mid_ok =
            mid_status.success() && residency_lever_is(&mid, MID, "set")? && hosted_in_order(&mid)?;
        let off_ok = off_status.success()
            && residency_lever_is(&off, "off", "set")?
            && no_residency_host(&off)?;
        let unset_ok = unset_status.success()
            && unset.first(&record::RESIDENCY_LEVER)?.is_none()
            && no_residency_host(&unset)?;
        println!(
            "residency: {MID} set with the pool after the plan {mid_ok}; off set with no pool \
             {off_ok}; unset records no lever and no pool {unset_ok}"
        );
        check(
            &mut ok,
            "residency_lever_is_honoured",
            mid_ok && off_ok && unset_ok,
        );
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

    /// `residency_lever_streams_the_prompt` and `residency_levers_answer_as_the_body` (module
    /// doc).
    fn residency_levers(
        c: &serve_gate::Clauses,
        dir: &Path,
        (prompt, body_ids, shape): (&[u32], &[u32], &Shape),
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let (mut s, d) = spawn_under(
            c,
            (dir, "residency-levers"),
            &[
                (bloomery_levers::RESIDENCY, Some(MID)),
                (bloomery_levers::XSTREAM, None),
            ],
        )?;
        let err_log = d.join("server.err");
        let addr = match s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1)) {
            Ok(addr) => addr,
            Err(e) => {
                println!("the server under {MID} never listened: {e}");
                check(&mut ok, "residency_lever_streams_the_prompt", false);
                check(&mut ok, "residency_levers_answer_as_the_body", false);
                check(&mut ok, "residency_reuse_answers_as_cold", false);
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
        let chat_url = |path: &str| format!("http://{addr}{path}");
        let reused = match reuse_answers_as_cold(&chat_url, &d) {
            Ok(held) => held,
            Err(e) => {
                println!("residency_reuse_answers_as_cold: {e}");
                false
            }
        };
        println!("server stopped: {}", s.stop()?);
        let (st, text) = asked?;
        std::fs::write(d.join("as_the_body.json"), &text)?;
        let served = ids_of(&json_of("/completion", st, &text)?["tokens"])?;
        let lever = residency_lever_is(&log, MID, "set")?;
        let word = xstream_word(&log_text);
        let (n, streamed, promoted) = prompt_moves(&log)?;
        println!(
            "levers: residency lever {MID} set {lever}; the load's xstream word {word:?}; {n} \
             prompt census records moved {streamed} host slots to the card and {promoted} B onto it"
        );
        check(
            &mut ok,
            "residency_lever_streams_the_prompt",
            lever && word == Some("admit") && n > 0 && promoted > 0,
        );
        let same_plan = Shape::of_log(&log_text)?.as_ref() == Some(shape);
        let first_apart = served.iter().zip(body_ids).position(|(a, b)| a != b);
        println!(
            "levers: the plan is the body's {same_plan}; the server's ids {served:?}; the body's \
             (no machine) {body_ids:?}; the first id apart {first_apart:?}"
        );
        check(
            &mut ok,
            "residency_levers_answer_as_the_body",
            same_plan && served == body_ids,
        );
        check(&mut ok, "residency_reuse_answers_as_cold", reused);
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

    /// `xstream_without_residency_is_refused_by_name` and `xstream_split_is_refused_by_name`
    /// (module doc).
    fn xstream_refusals(c: &serve_gate::Clauses, dir: &Path) -> Result<bool, GateError> {
        let mut ok = true;
        let bare = refused_at_load(
            c,
            (dir, "xstream-no-residency"),
            &[
                (bloomery_levers::RESIDENCY, None),
                (bloomery_levers::XSTREAM, Some("admit")),
            ],
            "BLOOMERY_XSTREAM: a residency machine",
        )?;
        check(
            &mut ok,
            "xstream_without_residency_is_refused_by_name",
            bare,
        );
        let split = refused_at_load(
            c,
            (dir, "xstream-split"),
            &[
                (bloomery_levers::RESIDENCY, Some(MID)),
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
        let mut streamed_body = body.clone();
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
    /// the runner-up id and its gap to the best) and whether that is within the band: the same
    /// ids to the end, or the first different id being the empty slot's runner-up within
    /// [`PART_GAP_MAX`].
    fn part_verdict(live: &[u32], cold: &[u32], second: &[Option<(u32, f64)>]) -> (String, bool) {
        let same = live.iter().zip(cold).take_while(|(a, b)| a == b).count();
        if same == live.len() && same == cold.len() {
            (format!("the answers agree on all {same} ids"), true)
        } else if same < live.len() && same < cold.len() {
            match second.get(same).copied().flatten() {
                Some((runner, gap)) => (
                    format!(
                        "the answers agree on {same} ids and part at id {same}: the live slot's {} \
                         is the empty slot's runner-up {runner} at a gap of {gap:.3} (band \
                         {PART_GAP_MAX:.2})",
                        live[same]
                    ),
                    runner == live[same] && gap <= PART_GAP_MAX,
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
    /// runner-up inside the band holds; a part at an id that is not the runner-up is red; a part
    /// at the runner-up past the band is red; an answer that ends early is red. True where all
    /// four read so.
    fn part_verdict_reads_each_leg() -> bool {
        const RUNNER: u32 = u32::MAX;
        let at = |gap: f64| [Some((RUNNER, gap))];
        let inside = part_verdict(&[RUNNER], &[0], &at(PART_GAP_MAX)).1;
        let stray = part_verdict(&[RUNNER - 1], &[0], &at(0.0)).1;
        let past = part_verdict(&[RUNNER], &[0], &at(PART_GAP_MAX + 1.0)).1;
        let ended = part_verdict(&[0, 1], &[0], &at(0.0)).1;
        println!(
            "part_verdict on forged answers: runner-up inside the band holds {inside}; a stray \
             id holds {stray}; a runner-up past the band holds {past}; an early end holds {ended}"
        );
        inside && !stray && !past && !ended
    }

    /// `reuse_answers_as_cold` (module doc).
    fn reuse_answers_as_cold(url: &dyn Fn(&str) -> String, dir: &Path) -> Result<bool, GateError> {
        let ask1 = json!([{ "role": "user", "content": "Write a short Python function that returns the n-th Fibonacci number." }]);
        let (first, _, _) = turn(url, dir, "reuse_turn1", (&ask1, true))?;
        let mut ask2 = ask1.clone();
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
        use std::sync::Arc;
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
        use model::arch::mistral5::place::{plan_inputs, shipped_rank};
        use serde_json::json;
        use vision::Rgb8;
        use vision::arch::pixtral::TokenLimits;
        use vision::arch::pixtral::consolidated::{self, Consolidated};
        use vision::arch::pixtral::mistral_common as mc;

        use super::{CTX, LISTEN_POLLS, Shape};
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
            let uncapped = [(bloomery_levers::CARD_EXPERTS_CAP, None)];
            let experts = |name: &str, args: &[&str]| -> Result<(bool, u64, String), GateError> {
                let (status, log, text) = seat.plan_under((dir, name), folder, args, &uncapped)?;
                let held = match log.first(&record::PLAN)? {
                    Some(r) => r.u64("card_experts")?,
                    None => 0,
                };
                Ok((status.success(), held, text))
            };
            let (plain_ok, plain, dropped) =
                experts("image-plan-folder", &["--ctx", ctx.as_str()])?;
            let (with_ok, with, _) = experts(
                "image-plan-mmproj",
                &["--ctx", ctx.as_str(), "--mmproj", mmproj],
            )?;
            println!(
                "image plan at ctx {CTX}: the folder alone plans {plain} card experts (exit ok \
                 {plain_ok}); with --mmproj {with} (exit ok {with_ok}), the tower costs {} experts",
                plain.saturating_sub(with)
            );
            let named = dropped.contains("seat=not-loaded");
            println!(
                "image plan: the folder's own tower dropped by name on the plan alone: {named}"
            );
            check(
                &mut ok,
                "tower_reserve_is_planned",
                plain_ok && with_ok && with > 0 && with < plain && named,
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
            if place.expert_rank.is_none() {
                place.expert_rank = shipped_rank(&inputs.model)?.map(Arc::new);
            }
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
                    at: span.at.clone(),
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
            cmd.env(bloomery_levers::CARD_EXPERTS_CAP, EXPERTS_CAP.to_string());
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
