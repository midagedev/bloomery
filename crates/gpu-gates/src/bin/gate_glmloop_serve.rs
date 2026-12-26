//! `gate_glmloop_serve` — the GLM-5.4 seat of `bloomery-serve` against the model it serves, on the
//! `glm_loop` file of the profile (`BLOOMERY_REF_MODEL`; the cut's GGUF under the fixture tier).
//!
//!     gate_glmloop_serve --dir <dir>
//!
//! Every server is `bloomery-serve --model glmloop -m <file> …` beside this binary,
//! `BLOOMERY_REF_MODEL` removed from its environment. Logs per server in `<dir>/<name>/`.
//!
//! A second slot is refused by name (the body's rings hold one sequence), which `bloomery-serve`'s own
//! test holds. The clauses are the shared ones (`shared/serve_gate.rs`) at the seat's facts: the seat
//! loads the file at the context it was asked for, prints its residency word (the servers run
//! `BLOOMERY_RESIDENCY=off`: the machine moves experts with the history of requests, and a value then
//! differs by which leg summed it), answers a chat turn, and keeps the prefix a request shares with the slot by the
//! body's cut: by position within the ring's reach and at a prompt call's checkpoints past it, its
//! answers judged here ([`serve_gate::Cut::CheckpointBand`]). The reasoning split and the turn end read
//! what the model writes, which the cut does not: they are the real file's (`Tag::FileBound`).
//!
//! `tool_call_is_parsed`: a server over a scripted engine whose every reply is a call in the template's
//! own markup ([`SCRIPTED_CALL`]), with the file's chat template, asked one tool turn, answers one call
//! `get_weather` of Seoul (`serve_client::scripted_call`); no model's reply is read. FAIL-first: a reply
//! in the Qwen XML markup is no call of this template, and the clause is red.
//!
//! `stepped_rows_answer_as_a_unit`: a prompt no clause before it fed ([`STEPPED_TEXT`]: over one they
//! fed, the slot's older rows are the same text's and hide a row that was not written), its reply's ids
//! and a question after them, on the live slot, which keeps the rows that reply wrote a step at a time,
//! and on an empty slot, which feeds them as one unit. The slot keeps every id of that reply but its
//! last, which the request after it feeds. A unit's row is the step's within a band
//! (`gate_glmloop_e2e`), so on the cut, up to the first id that differs, every logprob the two runs
//! both name is within [`APART_CUT`], and that id is the empty slot's runner-up within twice it, as
//! each of the two best moves by at most that (`serve_client::ChatReply::follows`). The whole file's
//! readings are printed and not judged ([`APART_CUT`]). FAIL-first: steps whose second walk writes
//! every row to one ring slot.
//!
//! `deep_cut_returns_to_a_checkpoint`: the shared clauses' cuts lie within the ring's reach and go back
//! by position; this one lies past it. A prompt of [`DEEP`] ids that shares its first [`DEEP_LED`] with
//! the slot, as a chat's later turn does, runs one call from there, and it and its reply leave the ring
//! without the rows a request that shares [`DEEP_SHARED`] of them reads next. So that request keeps the
//! call's checkpoint at its tail's start, [`DEEP_KEPT`], and feeds again no more than the call's last
//! [`CHECKPOINT_TAIL`] ids and the one stepped after them, and its tokens' probabilities are the
//! ones the same request writes with the cache off, value for value: from nine rows up a unit's bits do
//! not depend on where it is cut. FAIL-first: a checkpoint put back without its rows keeps the same
//! count and writes other probabilities; a sequence of the common budget alone has no slot for that
//! start and keeps [`DEEP_LED`]; a checkpoint at the last unit's start keeps 479 ids fewer.
//!
//! `requests_move_experts`: a server of its own with `BLOOMERY_RESIDENCY` unset, on a card budget that
//! leaves about half of a small file's experts to the host. It resolves the serving word; a second turn
//! keeps every id of the first and its reply but the last; a deep cut goes back to its checkpoint as
//! above; a stream whose client hangs up ends short of its tokens and the next request is answered; and
//! over the requests flips landed (`BLOOMERY_STEP_STATS`'s `residency pass` records). It compares no ids:
//! a value depends on which leg summed it. FAIL-first: a server under `BLOOMERY_RESIDENCY=off` resolves
//! no serving word and lands none.
//!
//! `a_plan_without_bulk_keeps_no_room_for_it`: on a card budget that leaves half the experts to the host, too
//! few to lend a long prompt its segments, a plan with every lever unset holds as many experts as one with
//! the bulk prompt, its walk's units and the expert stream off, and says why on one line. FAIL-first: a seat
//! that keeps the walk's units there.
//!
//! `long_prompts_stream_whole_layers`: a server at the serving defaults but for its cache's form
//! ([`BULK_FORM`]), on a card budget that leaves about a sixth of the experts to the host, so that a long walk
//! borrows most of the card's slots. A prompt whose
//! walk is an id under the least length ([`bloomery_gpu_glmloop::bulk_least`]) copies nothing and one an id
//! longer streams whole layers (`stat bulk`), all of its ids but the [`CHECKPOINT_TAIL`] past its last
//! checkpoint, at the units a walk of such a load; so does a second turn, from the prefix the slot kept; a request whose client leaves while its prompt runs makes no answer, and the
//! request after it has the same prompt. Each answer's logprobs, all of them decoded after the slots came
//! back, are within the pin of a server's that holds every expert on the card and runs no such walk,
//! and flips land after the first loan. FAIL-first: steps that do not wait for the lent slots' experts, a
//! long walk that takes its positions from 0, a least length an id off either way, a loan never given back,
//! a server that does not see its client leave, and residency boundaries that end at the first loan.
//!
//! `a_long_prompt_outgrows_the_floor`: a server whose plan spreads the experts at a cache of 1,024
//! positions, on a card budget that leaves some to the host, and once its first prompt has backed the floor's
//! pages this process holds what the card has free (`shared/kv_squeeze.rs`); the cache's form, its place and the room given
//! back at a reset are what a server takes with neither flag nor lever set. A prompt of 9,400 ids takes the
//! pages of its rows from the experts (`elastic give-back`), none on the host (`kv room`), and still streams
//! whole layers: the rooms are fitted before the walk borrows the slots. A short prompt after it finds the
//! rooms back at the floor and the experts filled again (`elastic fill`), and the long one runs a second time
//! from there.
//!
//! `a_cache_too_deep_for_whole_layers_says_so`: the same with an `f16` cache, on a budget whose experts lend
//! a long prompt its segments at a call's first checkpoint ([`CHECKPOINT_EVERY`]) and no longer once
//! [`DEEP_IDS`] positions are held. A prompt at the floor streams whole layers. The deep one streams them up to that checkpoint and not
//! past it, the turn after it does not, and the server says why once. A request that shares the deep one's
//! rows up to the checkpoint and little more streams them again: the cut gives the pages past it back. So
//! does the first prompt, after a reset.
//!
//! Each answer of both is within its pin of a server's that holds its experts and its whole cache on
//! the card. FAIL-first: a fit that takes slots whose lent experts are still on their way back, a reset that
//! gives nothing back, a cut that gives nothing back, one that gives back rows the sequence still reads, a call that fits its rooms through its end before its
//! first segment, a long call that asks for its segments whatever the slots hold, and a seat that drops the
//! cache's form.

#[cfg(all(feature = "deepseek41", feature = "glmloop"))]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_glmloop_serve", gate::run())
}

#[cfg(not(all(feature = "deepseek41", feature = "glmloop")))]
fn main() -> std::process::ExitCode {
    eprintln!("gate_glmloop_serve: build with --features deepseek41,glmloop");
    std::process::ExitCode::from(64)
}

#[cfg(all(feature = "deepseek41", feature = "glmloop"))]
#[allow(
    dead_code,
    reason = "the shared clauses serve several gates; each takes the helpers it reads"
)]
#[path = "shared/serve_gate.rs"]
mod serve_gate;

#[cfg(all(feature = "deepseek41", feature = "glmloop"))]
#[path = "shared/kv_squeeze.rs"]
mod kv_squeeze;

#[cfg(all(feature = "deepseek41", feature = "glmloop"))]
#[allow(
    dead_code,
    reason = "the clauses of a prompt cache and its files are those of a seat that has them; this one has none"
)]
#[path = "shared/prompt_clauses.rs"]
mod prompt_clauses;

#[cfg(all(feature = "deepseek41", feature = "glmloop"))]
mod gate {
    use std::path::Path;

    use bloomery_gpu::host::xstream::XMode;
    use bloomery_gpu_gates::serve_client::{check, file_template, repeated_ids, scripted_call};
    use bloomery_gpu_gates::{GateError, record, ref_model_path};
    use bloomery_gpu_glmloop::rings::{CHECKPOINT_EVERY, CHECKPOINT_TAIL};
    use bloomery_gpu_glmloop::{WALK_UNITS, bulk_least};
    use gguf::Split;
    use model::arch::glm_loop::place::PlanInputs;

    use crate::prompt_clauses::{
        BULK_FORM, BULK_TOKENS, DEEP_OTHER, DEEP_TEXT, Deep, Floor, FloorAsk, Walks, deep_cut,
        long_prompts, moves_experts, outgrows_floor, past_floor, plans_without_bulk, stepped_rows,
        walked,
    };
    use crate::serve_gate;

    /// The slot's positions the server is asked for.
    const CTX: u64 = 4096;

    /// The token that closes the model's turn, as its vocabulary spells it: the next turn's own.
    const TURN_END: &str = "<|user|>";

    /// The call `tool_call_is_parsed` scripts, after the close of the span the generation prompt opens.
    const SCRIPTED_CALL: &str = "</think><tool_call>get_weather<arg_key>city</arg_key>\
        <arg_value>Seoul</arg_value></tool_call>";

    /// This family's walks.
    const WALKS: Walks = Walks {
        units: WALK_UNITS,
        lever: Some("8"),
        least: BULK_LEAST,
        split: None,
        apart: CHECKPOINT_TAIL as usize,
        tail: CHECKPOINT_TAIL as usize,
        // The looped layers' rings keep the first ids by position, and hold the cut back at a checkpoint once
        // they have turned: 512 positions below the highest written.
        deep: Deep {
            led_kept: 16,
            reply: 560,
            least: 512,
        },
        share: (1, 6),
        // PIN(2026-12-24, RTX 5090): twice the 0.0253 read; the mutant above reads 0.206.
        //
        // The whole file has no band, its readings are printed: its depth and expert flips carry a rounding
        // further (1.227 read on the released model's Q3_K file over 292 logprobs of 64 tokens, the median
        // 0.165, the largest at an id of logprob -9; 0.749 on its IQ2_XXS mix), and no wrong row was read
        // there to show a band over that spread red. The spread is a rounding's: on the Q3_K file a
        // 257-id prompt as a unit against all steps moves ln PPL by -0.0088 +- 0.0086 and +0.0050 +- 0.0135
        // on two texts of 255 positions.
        stepped: Some(0.05),
        // PIN(2026-12-25): the most of 31 answers read 0.0025, and one whose walk took its positions from 0
        // read 0.1007. The caches are in f16: a row in hq4 reads 0.0187 between the two servers with no walk.
        bulk: Some(5e-3),
        bulk_ids: usize::MAX,
        // PIN(2026-12-26, RTX 5090): in hq4, twice the 0.0408 of the short prompt and the 0.0050 of the long
        // one.
        floor: Floor {
            short: Some(8.2e-2),
            long: Some(1.0e-2),
        },
    };
    const _: () = assert!(WALK_UNITS == 8);

    /// The rows of the shortest walk that streams whole layers where the host is the other path.
    const BULK_LEAST: usize = bulk_least(XMode::Off);
    /// The second floor clause's context, its deep prompt, which ends under two of a call's checkpoints, and
    /// what that one's next turn adds, a long call.
    const TOO_DEEP_CTX: usize = 33_792;
    const DEEP_IDS: usize = 32_000;
    const DEEP_TURN: usize = BULK_LEAST + 50;
    /// The ids the request after the cut shares with the deep prompt past the checkpoint it keeps.
    const CUT_PAST: usize = 64;
    /// Its cache's form, whose rows are the widest: the more experts lie between what lends and what does not.
    const DEEP_FORM: [&str; 2] = BULK_FORM;
    /// The share of the card's experts that clause's budget leaves to the host: the card keeps 1,072 of
    /// 1,280. About 1,020 lend the segments; the rows up to the checkpoint and the cut's end take 35, and
    /// the deep prompt's 70 [derived: 7,680 B a position, slots of 3.5 MB].
    const DEEP_HOST_SHARE: (u64, u64) = (13, 80);
    /// What the seat says of a long call it runs without whole layers.
    const WITHOUT_BULK: &str =
        "bulk prompt: long prompts share the experts with the host from here:";

    /// `a_cache_too_deep_for_whole_layers_says_so` (the module's doc).
    fn outgrows_bulk(c: &serve_gate::Clauses, dir: &Path, file: &Path) -> Result<bool, GateError> {
        let dir = dir.join("deep");
        let (alike, log, text) = past_floor(
            (c, &WALKS),
            (&dir, file),
            (TOO_DEEP_CTX, DEEP_HOST_SHARE),
            &DEEP_FORM,
            |url| {
                let floor = repeated_ids(url, DEEP_OTHER, WALKS.long())?;
                let deep = repeated_ids(url, DEEP_TEXT, DEEP_IDS)?;
                let mut turn = deep.clone();
                turn.extend(repeated_ids(url, DEEP_OTHER, DEEP_TURN)?);
                let mut cut = deep[..CHECKPOINT_EVERY as usize + CUT_PAST].to_vec();
                cut.extend(repeated_ids(url, DEEP_OTHER, WALKS.long() - CUT_PAST)?);
                // One token, which the prompt makes: no step comes between the walk that lends the slots and
                // the rooms that take them.
                let ask = |name, ids, (n, keep), apart| FloorAsk {
                    name,
                    ids,
                    n,
                    keep,
                    apart: Some(apart),
                };
                // In f16: 0.0016, 0.0051, 0.0132, 0.0131 and 0.0051.
                Ok(vec![
                    ask("floor", floor.clone(), (1, false), 3.2e-3),
                    ask("deep", deep, (BULK_TOKENS, false), 1.0e-2),
                    ask("turn", turn, (BULK_TOKENS, true), 2.6e-2),
                    ask("cut", cut, (BULK_TOKENS, true), 2.6e-2),
                    ask("after", floor, (BULK_TOKENS, false), 1.0e-2),
                ])
            },
        )?;
        let walked = walked(&log)?;
        let told = text.matches(WITHOUT_BULK).count();
        let over = BULK_LEAST as u64;
        let want = [over, u64::from(CHECKPOINT_EVERY), 0, over, over];
        println!(
            "a cache too deep: ids a call streamed whole layers for {walked:?} (want {want:?}); \
             told {told} times (want 1): {:?}",
            text.lines().find(|l| l.contains(WITHOUT_BULK)),
        );
        Ok(alike && walked == want && told == 1)
    }

    pub fn run() -> Result<(), GateError> {
        let file = ref_model_path()?;
        let split = Split::open(&file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let layers = u64::try_from(PlanInputs::describe(&split)?.model.layers)?;
        let template = file_template(&split)?;
        drop(split);
        let c = serve_gate::Clauses {
            gate: "gate_glmloop_serve",
            model: "glmloop",
            kinds: record::BLOOMERY_SERVE_HYBRID,
            load: &record::LOAD_HYBRID,
            listening: &record::LISTENING_HYBRID,
            arch: model::arch::Arch::GlmLoop.name(),
            layers,
            think: Some(["<think>", "</think>"]),
            turn_end: Some(TURN_END),
            ctx: CTX,
            cut: serve_gate::Cut::CheckpointBand,
        };
        let dir = serve_gate::dir_of(&c)?;
        std::fs::create_dir_all(&dir)?;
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
                check(
                    &mut held,
                    "stepped_rows_answer_as_a_unit",
                    stepped_rows(&WALKS, url, d)?,
                );
                check(
                    &mut held,
                    "deep_cut_returns_to_a_checkpoint",
                    deep_cut(&WALKS, url, d)?,
                );
                Ok(held)
            },
        )?;
        check(
            &mut ok,
            "requests_move_experts",
            moves_experts((&c, &WALKS), &dir, &file)?,
        );
        check(
            &mut ok,
            "a_plan_without_bulk_keeps_no_room_for_it",
            plans_without_bulk((&c, &WALKS), &dir, &file)?,
        );
        check(
            &mut ok,
            "long_prompts_stream_whole_layers",
            long_prompts((&c, &WALKS), &dir, &file)?,
        );
        check(
            &mut ok,
            "a_long_prompt_outgrows_the_floor",
            outgrows_floor((&c, &WALKS), &dir, &file)?,
        );
        check(
            &mut ok,
            "a_cache_too_deep_for_whole_layers_says_so",
            outgrows_bulk(&c, &dir, &file)?,
        );
        serve_gate::finish_one_slot(&c, ok)
    }
}
