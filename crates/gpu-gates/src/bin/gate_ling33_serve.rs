//! `gate_ling33_serve` — the Ling 3.3 seat of `bloomery-serve` against the model it serves, on the
//! `bailingmoe3` file of the profile (`BLOOMERY_REF_MODEL`; one of the cut's GGUFs under the fixture tier).
//!
//!     gate_ling33_serve --dir <dir>
//!     gate_ling33_serve --dir <dir> --draft <file>    # the seat with its draft: that clause alone
//!
//! Every server is `bloomery-serve --model ling33 -m <file> …` beside this binary, `BLOOMERY_REF_MODEL`
//! removed from its environment. Logs per server in `<dir>/<name>/`.
//!
//! The clauses are the shared ones
//! (`shared/serve_gate.rs`) at the seat's facts: the seat loads the file at the context it was asked for,
//! prints its residency word (the servers run `BLOOMERY_RESIDENCY=off`: the machine moves experts with the
//! history of requests, and a value then differs by which leg summed it), answers a chat turn, returns to a
//! conversation from its saved state, and keeps the prefix a request shares with the slot: all of it where the
//! request goes on from the slot's end, and otherwise up to a prompt call's checkpoint, its answers judged
//! here ([`serve_gate::Cut::CheckpointBand`]). The reasoning split and the turn end read what the model
//! writes, which the cut does not: they are the real file's (`Tag::FileBound`).
//!
//! The clauses past them are those of every body that reads its prompts in walks (`shared/prompt_clauses.rs`)
//! at [`WALKS`], and two of this family's:
//!
//! `tool_call_is_parsed`: a server over a scripted engine whose every reply is a call in the template's own
//! markup ([`SCRIPTED_CALL`], GLM's tags a line each), with the file's chat template, asked one tool turn,
//! answers one call `get_weather` of Seoul (`serve_client::scripted_call`); no model's reply is read.
//! FAIL-first: a reply in the Qwen XML markup is no call of this template.
//!
//! `a_media_placeholder_is_refused`: a raw prompt that holds an image's or a video's placeholder, as text or
//! as its id, is a 400 at `prompt` that names the token, and the request after them is answered: the program
//! has no rows for those positions. FAIL-first: a seat with no rule of its prompts answers it.
//!
//! `stepped_rows_answer_as_a_unit`: a prompt no clause before it fed, its reply's ids and a question after
//! them, on the live slot, which keeps the rows and the states that reply wrote a step at a time, and on an
//! empty slot, which feeds them as one unit. The slot keeps every id of that reply but its last, which the
//! request after it feeds: the states stand there. FAIL-first: a unit that leaves a delta layer's state
//! where it was.
//!
//! `deep_cut_returns_to_a_checkpoint`: a prompt of three units that shares its first ids with the slot keeps
//! none of them, as no checkpoint stands below; its call takes one at its tail's start, and a request that
//! shares the prompt a few ids further keeps exactly that and writes the probabilities the same request
//! writes with the cache off, value for value: a run's rows pass a delta layer one after another whatever the
//! unit, and from nine rows up the other kernels' bits do not depend on where a unit is cut. FAIL-first: a
//! checkpoint put back without the states keeps the same count and writes other probabilities.
//!
//! `an_edited_message_keeps_what_stands_before_it`: two chats of one system prompt of more than two units and
//! a user's message each, on the live slot: the second keeps every id before the message, no less, and writes
//! the probabilities it writes with the cache off, value for value. Then a chat of two turns that another
//! prompt interrupts, its second message edited: the prompt cache's session goes back to that message.
//! FAIL-first: a seat that does not tell its prompt calls where a message opens keeps none; a save that carries
//! no turn's start goes back to the first message.
//!
//! `a_new_conversation_keeps_the_system_prompt`: another prompt takes the slot, and a third chat of that
//! system prompt goes back to the same position of a session in the prompt cache, with the same comparison.
//! FAIL-first: a point put back without the delta layers' states keeps the same count and writes other
//! probabilities.
//!
//! `a_cache_file_answers_as_the_slot_it_saved`, `a_slot_file_answers_as_the_slot_it_saved`: that chat and its
//! reply saved by `POST /cache/save` and by the slot's `save`, and asked on. A fresh server refuses a copy of
//! the cache file cut short by a byte, loads the file, then restores the slot's, and each keeps every position
//! saved and writes the live slot's probabilities, value for value. A server whose cache has another form
//! (`--cache-type-k`) refuses the file by its identity. FAIL-first: a state read back without the latent
//! layers' last raw index rows writes other probabilities; a seat that names no form in its identity.
//!
//! `the_cache_line_names_the_checkpoints_of_the_plan`: the `cache` line of the first of those servers names the
//! host bytes the plan counts for the sequence's checkpoints. FAIL-first: a seat that takes its budget from
//! `tiered::cache_budget`, which knows the machine's reserves alone and names 0.
//!
//! `requests_move_experts`: a server with `BLOOMERY_RESIDENCY` unset on a card budget that leaves half the
//! experts to the host resolves the serving word; a second turn keeps every id of the first and its reply but
//! the last; a deep cut goes back to its checkpoint; a stream whose client hangs up ends short of its tokens
//! and the next request is answered; and over the requests flips landed. FAIL-first: a server under
//! `BLOOMERY_RESIDENCY=off` resolves no serving word and lands none.
//!
//! `a_plan_without_bulk_keeps_no_room_for_it`: on that budget, too few experts to lend a long prompt its
//! segments, a plan with every lever unset holds as many experts as one with the bulk prompt, its walk's
//! units and the expert stream off, and says why on one line. FAIL-first: a seat that keeps the units there.
//!
//! `long_prompts_stream_whole_layers`: a server at the serving defaults but for its cache's form and
//! `BLOOMERY_BULK_SHARE=off`, on a card budget that leaves an eighth of the experts to the host. A prompt whose
//! walk is an id under the least length ([`bloomery_gpu_ling33::bulk_least`]) copies nothing, and one an id
//! longer streams whole layers (`stat bulk`), all of its ids, at [`WALK_UNITS`] units a walk; so does a second
//! turn, from the prefix the slot kept; a request whose client leaves while its prompt runs makes no answer,
//! and the one after it has the same prompt. Each answer is held against a server's that keeps every expert on
//! the card and runs no such walk, and flips land after the first loan. FAIL-first: a least length an id off
//! either way.
//!
//! `short_walks_share_with_the_host`: on the same budget, a prompt whose walk is the fewest ids of a shared one
//! ([`bloomery_gpu_ling33::SHARE_LEAST`]) and one of three units, the last its tail's 32 ids, against a server
//! with `BLOOMERY_BULK_SHARE=off`: the default shares both, the host summing some of the first's experts, and
//! the other shares neither; the first id's logprobs stay within the long prompts' band, whose two sums of an
//! expert, the card's and the host's, are the ones that differ here. FAIL-first: the host's sums not added.
//!
//! `a_long_prompt_outgrows_the_floor`: a server whose plan spreads the experts at a cache of 1,024 positions,
//! and once its first prompt has backed the floor's pages this process holds what the card has free. A long
//! prompt takes the pages of its rows from the experts, none on the host, and still streams whole layers. A
//! short prompt after it finds the rooms back at the floor and the experts filled again, and the long one runs
//! a second time from there. FAIL-first: a reset that gives nothing back.
//!
//! `lookup_serves_the_plain_ids`: a server under `BLOOMERY_DRAFT=lookup` answers a text that repeats, the turn
//! after it and the turn after that, whose state comes back from the prompt cache behind another prompt, with
//! the ids of a server that runs plain steps, and proposes in the first two. FAIL-first: a draft whose context
//! is not told of a prompt call proposes nothing.
//!
//! `plan_names_the_slots`, `slots_together_as_alone`, `two_slots_load`: the seat at `--parallel 2`, its busy
//! slots one pass (`shared/serve_gate.rs`).
//!
//! `a_draft_reads_the_conversation_it_drafts_for` (`--draft`): a server with the DSpark draft and one without
//! answer the same requests with the same ids, and what the draft reads behind each prompt is read off its
//! `draft context` record, as no answer shows it. Behind an edited message the draft holds the whole prompt: it
//! went back with the target by its own rows, and after a reply longer than they reach by the mark of the last
//! prompt. Behind a conversation put back from the prompt cache it holds the ids read since and no row of the
//! text that ran before, though it stands at the same position. FAIL-first: a cut the draft is not told of; a
//! draft with no mark; a state put back that the draft is not told of.
//!
//! What GLM-5.4's gate adds and this one leaves out is a cache too deep for whole layers: nine layers of 72
//! cache rows here, and a cache of 262,144 positions takes fewer experts than a long prompt's segments leave
//! [derived], so no context the plan serves on a card of 32 GB reaches it.

#[cfg(all(feature = "deepseek41", feature = "ling33"))]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_ling33_serve", gate::run())
}

#[cfg(not(all(feature = "deepseek41", feature = "ling33")))]
fn main() -> std::process::ExitCode {
    eprintln!("gate_ling33_serve: build with --features deepseek41,ling33");
    std::process::ExitCode::from(64)
}

#[cfg(all(feature = "deepseek41", feature = "ling33"))]
#[allow(
    dead_code,
    reason = "the shared clauses serve several gates; each takes the helpers it reads"
)]
#[path = "shared/serve_gate.rs"]
mod serve_gate;

#[cfg(all(feature = "deepseek41", feature = "ling33"))]
#[path = "shared/kv_squeeze.rs"]
mod kv_squeeze;

#[cfg(all(feature = "deepseek41", feature = "ling33"))]
#[path = "shared/prompt_clauses.rs"]
mod prompt_clauses;

#[cfg(all(feature = "deepseek41", feature = "ling33"))]
mod gate {
    use std::num::NonZeroUsize;
    use std::path::{Path, PathBuf};

    use bloomery_gpu::host::xstream::XMode;
    use bloomery_gpu_gates::bind::Pass;
    use bloomery_gpu_gates::serve_client::{
        check, completion, curl, file_template, scripted_call, tokenized,
    };
    use bloomery_gpu_gates::{GateError, checks_failed, record, ref_model_path};
    use bloomery_gpu_ling33::seq::CHECKPOINT_TAIL;
    use bloomery_gpu_ling33::{SHARE_LEAST, WALK_UNITS, bulk_least};
    use gguf::Split;
    use gguf::arch::bailingmoe3::MEDIA_TOKENS;
    use model::arch::ling33::dspark;
    use model::arch::ling33::place::PlanInputs;
    use serde_json::{Value, json};

    use crate::prompt_clauses::{
        DRAFT_FOLLOWS, Deep, Floor, Talk, Walks, conversations, deep_cut, drafted, long_prompts,
        looked_up, moves_experts, outgrows_floor, plans_without_bulk, split_prompts, stepped_rows,
    };
    use crate::serve_gate;

    /// The slot's positions the server is asked for.
    const CTX: u64 = 4096;
    /// The token that closes the model's turn, as its vocabulary spells it.
    const TURN_END: &str = "<|role_end|>";

    /// What the template opens a user's message with.
    const USER_OPENING: &str = serve::vocab::USER_OPENINGS[0];

    /// The call `tool_call_is_parsed` scripts, after the close of the span the generation prompt opens.
    const SCRIPTED_CALL: &str = "</think><tool_call>get_weather\n<arg_key>city</arg_key>\n\
        <arg_value>Seoul</arg_value>\n</tool_call>";

    /// This family's walks. No pin yet: the first run's readings set the four, each at twice what it read.
    const WALKS: Walks = Walks {
        units: WALK_UNITS,
        lever: None,
        least: bulk_least(XMode::Off),
        split: Some(SHARE_LEAST),
        // PIN(2026-12-26): the walk takes the point at its tail's start inside
        // (`runtime::seqstate::tail_inside`), where its last 32 ids were a call of their own.
        apart: 0,
        tail: CHECKPOINT_TAIL as usize,
        // The states stand at one position alone: any shorter prefix goes back to a checkpoint, after a reply of
        // any length.
        deep: Deep {
            led_kept: 0,
            reply: 32,
            least: 8,
        },
        // The cut's card holds 320 experts in five layers, and 260 of them lend the segments' 128: the upper
        // half of a stack, in whole pages [derived].
        share: (1, 8),
        // PIN(2026-12-26): twice the first readings on the cut, one RTX 5090: 0.5188 stepped; 0.7903 short
        // and 0.4938 long past the floor. The long prompts' first ids read 0.006 to 0.529 with 278 experts on
        // the card and 0.021 to 0.403 with 277: the clause compares the card's kernels with the host's, which part
        // by 0.519 on this cut with no layer streamed (the stepped rows), while `gate_ling33_e2e` holds a streamed
        // walk to the bits of its units. With the lent experts swapped (`ling33seat-lent-experts-swapped`) 277 read
        // 0.121 to 0.782, two of the four over 0.55, so that band is 0.55 and not twice the clean reading. The cut's six
        // layers answer near evenly between many ids (the best at a logprob of -4 to -6), so a row's other
        // kernel moves a probability this far, and by an answer's ninth id 1.7.
        stepped: Some(1.04),
        bulk: Some(0.55),
        bulk_ids: 1,
        floor: Floor {
            short: Some(1.59),
            long: Some(0.99),
        },
    };

    /// `a_media_placeholder_is_refused` (the module's doc) on the running server.
    fn refuses_media(url: &dyn Fn(&str) -> String, dir: &Path) -> Result<bool, GateError> {
        let mut held = true;
        let mut ask = |path: &str, token: &str, prompt: Value| -> Result<(), GateError> {
            let body = json!({ "prompt": prompt, "n_predict": 1, "max_tokens": 1 });
            let (status, text) = curl(&url(path), Some(&body), false)?;
            let named = status == 400 && text.contains(token);
            if !named {
                println!("a prompt with {token} at {path}: {status} {text}");
            }
            held &= named;
            Ok(())
        };
        let mut ids = Vec::new();
        for token in MEDIA_TOKENS {
            let one = tokenized(url, token)?;
            let [id] = one[..] else {
                return Err(format!("{token} is the ids {one:?} of this vocabulary").into());
            };
            for path in ["/completion", "/v1/completions"] {
                ask(path, token, json!(format!("What is this? {token}")))?;
                ask(path, token, json!([1, id]))?;
            }
            ids.push(id);
        }
        let after = completion(url, &tokenized(url, "What is this?")?, 4, true)?;
        std::fs::write(dir.join("media_after.json"), after.to_string())?;
        let wrote = after["tokens"].as_array().map_or(0, Vec::len);
        println!("media placeholders {ids:?}: each refused by name {held}; then {wrote} tokens");
        Ok(held && wrote > 0)
    }

    const USAGE: &str = "usage: gate_ling33_serve --dir <dir> [--draft <file>]";

    /// The gate's `--dir <dir>` and `--draft <file>`.
    fn args() -> Result<(PathBuf, Option<PathBuf>), GateError> {
        let (mut dir, mut draft) = (None, None);
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            let to = match flag.as_str() {
                "--dir" => &mut dir,
                "--draft" => &mut draft,
                other => return Err(format!("unknown argument {other:?}: {USAGE}").into()),
            };
            let v = it.next();
            *to = Some(PathBuf::from(
                v.ok_or_else(|| format!("{flag} needs a value: {USAGE}"))?,
            ));
        }
        Ok((dir.ok_or(USAGE)?, draft))
    }

    /// `a_draft_reads_the_conversation_it_drafts_for` (the module's doc), alone.
    fn with_draft(
        c: &serve_gate::Clauses,
        dir: &Path,
        (file, draft): (&Path, &Path),
    ) -> Result<(), GateError> {
        let split = Split::open(draft).map_err(|e| {
            format!(
                "open {}: {e} (tools/ref/models/bailingmoe3.sh holds the command that makes the cut's draft)",
                draft.display()
            )
        })?;
        let window = dspark::Hparams::read(&split)?.window;
        drop(split);
        let mut ok = true;
        let held = drafted(c, dir, (file, draft), (USER_OPENING, window))?;
        check(&mut ok, DRAFT_FOLLOWS, held);
        if !ok {
            return Err(checks_failed());
        }
        println!("PASSED: {} the seat's draft: {DRAFT_FOLLOWS}", c.gate);
        Ok(())
    }

    pub fn run() -> Result<(), GateError> {
        let (dir, draft) = args()?;
        let file = ref_model_path()?;
        let split = Split::open(&file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let mut inputs = PlanInputs::describe(&split)?;
        let layers = u64::try_from(inputs.model.layers)?;
        app::arch::ling33::configure(&mut inputs, WALK_UNITS)?;
        let priced = inputs
            .checkpoints
            .ok_or("the inputs price no checkpoints")?;
        let points = priced.bytes(CTX, NonZeroUsize::MIN)?;
        let template = file_template(&split)?;
        drop(split);
        let c = serve_gate::Clauses {
            gate: "gate_ling33_serve",
            model: "ling33",
            kinds: record::BLOOMERY_SERVE_HYBRID,
            load: &record::LOAD_HYBRID,
            listening: &record::LISTENING_HYBRID,
            arch: model::arch::Arch::Ling33.name(),
            layers,
            think: Some(["<think>", "</think>"]),
            turn_end: Some(TURN_END),
            ctx: CTX,
            cut: serve_gate::Cut::CheckpointBand,
        };
        std::fs::create_dir_all(&dir)?;
        if let Some(draft) = draft {
            return with_draft(&c, &dir, (&file, &draft));
        }
        let mut ok = true;
        check(
            &mut ok,
            "tool_call_is_parsed",
            scripted_call(&template, SCRIPTED_CALL, &dir)?,
        );
        // The clauses compare values, which hold where every expert stays where the plan put it.
        ok &= serve_gate::served_with_more(
            &c,
            &dir,
            serve_gate::Ask::THINK_SPAN,
            (true, &[(bloomery_levers::RESIDENCY, Some("off"))]),
            &mut |url: &dyn Fn(&str) -> String, d: &Path| {
                let mut held = true;
                let media = refuses_media(url, d)?;
                check(&mut held, "a_media_placeholder_is_refused", media);
                let stepped = stepped_rows(&WALKS, url, d)?;
                check(&mut held, "stepped_rows_answer_as_a_unit", stepped);
                let deep = deep_cut(&WALKS, url, d)?;
                check(&mut held, "deep_cut_returns_to_a_checkpoint", deep);
                Ok(held)
            },
        )?;
        // The delta layers' states stand at one position, so a cut goes back to a checkpoint.
        let talk = Talk {
            opening: USER_OPENING,
            reach: 0,
            points: Some(points),
        };
        for (name, held) in conversations(&c, &dir, &file, &talk)? {
            check(&mut ok, name, held);
        }
        let at = (&c, &WALKS);
        let moved = moves_experts(at, &dir, &file)?;
        check(&mut ok, "requests_move_experts", moved);
        let planned = plans_without_bulk(at, &dir, &file)?;
        check(&mut ok, "a_plan_without_bulk_keeps_no_room_for_it", planned);
        let streamed = long_prompts(at, &dir, &file)?;
        check(&mut ok, "long_prompts_stream_whole_layers", streamed);
        let shared = split_prompts(at, &dir, &file)?;
        check(&mut ok, "short_walks_share_with_the_host", shared);
        let grown = outgrows_floor(at, &dir, &file)?;
        check(&mut ok, "a_long_prompt_outgrows_the_floor", grown);
        let looked = looked_up(&c, &dir, &file)?;
        check(&mut ok, "lookup_serves_the_plain_ids", looked);
        let second = serve_gate::SecondSlot::of(&c, &file, Pass::One);
        ok &= serve_gate::second_slot_is_served(&second, &dir)?;
        serve_gate::finish(&c, ok)
    }
}
