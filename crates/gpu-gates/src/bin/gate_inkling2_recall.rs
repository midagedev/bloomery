//! `gate_inkling2_recall` — the recall draft on the Inkling 2 seat of `bloomery-serve`, on the
//! Mini's real file (real tier only). The fixture's random weights repeat no id, so a recall
//! server on it proposes nothing and `gate_inkling2_serve`'s recall clause holds only that a draft
//! that never proposes changes no token. Here the file's own weights continue a repeating prompt,
//! so the seat's recall window (the body's whole pass of [`PASS_ROWS`] rows) verifies proposals,
//! takes the rejected ones back and rolls the conv ring to the last kept row.
//!
//!     gate_inkling2_recall --dir <dir>
//!
//! Two servers, `bloomery-serve --model inkling2 -m <file>` beside this binary, on the profile's
//! file (`BLOOMERY_MODEL=inkling2`): one under `BLOOMERY_DRAFT=off`, one under `recall`. Each
//! answers the same three prompts at temperature 0, [`N`] tokens, each from an empty cache: the
//! repeating one, the short question and the repeated code ([`prompts`]). Logs per server in
//! `<dir>/<name>/`. The width chooser stays at its default, so the recall server prints its
//! `mtp width` records; a record is printed at the slot's next prompt call, so the last prompt's
//! windows (the server is killed at its stop) are not read.
//!
//! - `recall_proposes` (file-bound): the recall server's answer to the repeating prompt carries
//!   `draft_n` above 0 and the `mtp width` records count a window that kept all [`PASS_ROWS`]
//!   rows: the draft's window is the body's whole pass and one verified in full.
//! - `recall_rejection_is_taken_back` (file-bound): the answer to the short question carries a
//!   proposal the verify rejected (`draft_n_accepted` below `draft_n`) and the records count a
//!   window that kept fewer than all rows: the rows past the last kept one were taken back, the
//!   conv ring rolled to it.
//! - `recall_is_the_plain_ids` (file-bound): every prompt's ids under recall are the off server's,
//!   stopped as it stopped. A draft changes which rows a pass runs, never a token. [`N`] less the
//!   first token is not a whole number of the pass's rows, so the repeating prompt's request ends
//!   on what the budget leaves after its last whole pass: that end is part of the clause.
//!
//! The two servers above run the 8-row window by name (`BLOOMERY_RECALL_WIDE=off`). Two more run
//! the wide window (the recall draft's 32-row verify walked as one prompt pass beside the
//! captured verifies of 2 to 8 rows): one at the chooser's default with `BLOOMERY_RECALL_WIDE`
//! unset, which is the window (the lever's default), one under `BLOOMERY_MTP_WIDTH=fixed` with
//! the word `32`, which verifies every proposal as one 32-row window and reads no clock, so what
//! it keeps is a function of the text alone. The wide
//! window is a different greedy path from the step's (a row's argmax departs on about 1 row in
//! 943), so the clauses below read the window's own effects and no clause pins a wide server's ids
//! to the off server's but the repeating prompt's, whose rows are far from any tie.
//!
//! - `recall_wide_proposes` (file-bound): the unset server's (the default's) answer to the
//!   repeating prompt carries `draft_n` above 0 and the `mtp width` records count a window that
//!   kept all [`WIDE_ROWS`] rows: the window is the wide pass and one verified in full, and the
//!   lever's default is the window. A sampled request on the same server answers (the seat runs
//!   it as plain steps, which no window reads).
//! - `recall_wide_rollback_is_taken_back` (file-bound): the fixed server's answer to the short
//!   question proposes whole windows (`draft_n` a multiple of the window's [`WIDE_ROWS`] - 1 ids)
//!   and accepts on average fewer than 23 of the 31 ids, so some window was rolled back by more
//!   than the captured verify's 7 ids [derived: a window of at most 22 accepted ids leaves 9 or
//!   more positions to take back, the conv ring's wide reach]; the answer completes.
//! - `recall_wide_repeats_are_the_plain_ids` (file-bound): the fixed server's answer to the
//!   repeating prompt is the off server's ids.
//!
//! Every server runs with `BLOOMERY_DSPARK_MODEL` removed from its environment, and all but the
//! fixed one with `BLOOMERY_MTP_WIDTH` too: the first would give the off server a draft by the
//! folder, the second changes the chooser whose records the clauses read.

#[cfg(feature = "deepseek41")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_inkling2_recall", gate::run())
}

#[cfg(feature = "deepseek41")]
mod gate {
    use std::path::Path;
    use std::time::Duration;

    use bloomery_gpu_gates::record;
    use bloomery_gpu_gates::serve_client::{
        Answer, SeatGate, Served, agree, check, curl, draft_counts, greedy, json_of, server_log,
        stop_of, tokenized,
    };
    use bloomery_gpu_gates::tier::{self, Tag};
    use bloomery_gpu_gates::{GateError, checks_failed, ref_model_path};
    use bloomery_record::Log;
    use runtime::stores::PASS_ROWS;
    use serde_json::{Value, json};

    const USAGE: &str = "usage: gate_inkling2_recall --dir <dir>";

    /// The tokens a completion asks for.
    const N: usize = 256;

    /// The rows of the recall draft's wide window, `BLOOMERY_RECALL_WIDE=32`.
    const WIDE_ROWS: usize = bloomery_levers::RECALL_WIDE_MAX;

    /// The tokens a sampled completion asks for.
    const SAMPLED_N: usize = 32;

    /// Polls of a second that bound the wait for a server to listen.
    const LISTEN_POLLS: usize = 900;

    /// The lever naming the DSpark draft's folder.
    const DSPARK_MODEL: &str = "BLOOMERY_DSPARK_MODEL";

    /// This gate's seat: the one server's model word and the kinds it prints.
    const SEAT: SeatGate = SeatGate {
        model: "inkling2",
        kinds: record::BLOOMERY_SERVE_INKLING2,
    };

    /// The function the code prompt repeats.
    const CODE: &str = "def total(items):\n    result = 0\n    for item in items:\n        result \
                        += item.price * item.count\n    return result\n\n";

    /// The prompts' labels and text, in the order they are sent: the clauses read the records
    /// of the first two.
    fn prompts() -> [(&'static str, String); 3] {
        [
            (
                "repeats",
                "one two three four five one two three four five one two three four five one two"
                    .to_owned(),
            ),
            ("capital", "The capital of France is".to_owned()),
            (
                "code",
                format!("{CODE}{CODE}def total(items):\n    result = 0\n    for item"),
            ),
        ]
    }

    /// What one server answered: each prompt's answer and response body, and the windows its
    /// `mtp width` records count by the rows they kept.
    struct Run {
        answers: Vec<(Answer, Value)>,
        /// The `kept` counts of each record: windows that kept 1 row, 2 rows, and so on.
        kept: Vec<Vec<u64>>,
        /// The sampled request's body, where the server was asked one.
        sampled: Option<Value>,
    }

    impl Run {
        /// Windows that kept every row of a pass of `rows`.
        fn full(&self, rows: usize) -> u64 {
            self.kept
                .iter()
                .filter_map(|k| k.get(rows - 1))
                .sum::<u64>()
        }

        /// Windows that kept fewer rows than a pass of `rows` held: the rest were taken back.
        fn cut(&self, rows: usize) -> u64 {
            self.kept
                .iter()
                .flat_map(|k| k.iter().take(rows - 1))
                .sum::<u64>()
        }

        /// Every record counts one kept length for each row of a pass of `rows`.
        fn window_is(&self, rows: usize) -> bool {
            !self.kept.is_empty() && self.kept.iter().all(|k| k.len() == rows)
        }
    }

    /// The `kept` counts of every `mtp width` record in `log`.
    fn kept_of(log: &Log) -> Result<Vec<Vec<u64>>, GateError> {
        log.all(&record::MTP_WIDTH)?
            .iter()
            .map(|r| {
                r.csv("kept")?
                    .iter()
                    .map(|k| {
                        k.parse::<u64>()
                            .map_err(|e| format!("mtp width kept {k:?}: {e}").into())
                    })
                    .collect()
            })
            .collect()
    }

    /// A prompt a server is asked: its text, which the server tokenizes, or ids.
    enum Ask<'a> {
        Text(&'a str),
        Ids(Vec<u32>),
    }

    /// A server on `file` under `env`, answering `prompts` each from an empty cache and, for
    /// `sampled`, one sampled request after them; it is stopped before its log is read.
    fn serve(
        dir: &Path,
        file: &Path,
        env: &[(&str, Option<&str>)],
        name: &str,
        prompts: &[(&str, Ask)],
        sampled: bool,
    ) -> Result<Run, GateError> {
        let d = dir.join(name);
        std::fs::create_dir_all(&d)?;
        let (mut cmd, mut all) = SEAT.command(file)?;
        for &(lever, value) in env {
            match value {
                Some(v) => cmd.env(lever, v),
                None => cmd.env_remove(lever),
            };
        }
        all.extend(["--port".to_owned(), "0".to_owned()]);
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        let mut s = Served::spawn_cmd(cmd, &all, &d)?;
        let err_log = d.join("server.err");
        let addr = s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1))?;
        let url = |p: &str| format!("http://{addr}{p}");
        let mut answers = Vec::with_capacity(prompts.len());
        for (label, ids) in prompts {
            let ids = match ids {
                Ask::Ids(ids) => ids.clone(),
                Ask::Text(text) => tokenized(&url, text)?,
            };
            answers.push(greedy(&url, ids, N, &d, label, false)?);
        }
        let sampled = if sampled {
            let ids = match &prompts[0].1 {
                Ask::Ids(ids) => ids.clone(),
                Ask::Text(text) => tokenized(&url, text)?,
            };
            let body = json!({
                "prompt": ids, "n_predict": SAMPLED_N, "temperature": 0.8, "seed": 7,
                "return_tokens": true, "cache_prompt": false,
            });
            let (st, text) = curl(&url("/completion"), Some(&body), false)?;
            std::fs::write(d.join("sampled.json"), &text)?;
            Some(json_of("/completion", st, &text)?)
        } else {
            None
        };
        println!("{name}: server stopped: {}", s.stop()?);
        let kept = kept_of(&server_log(&err_log, SEAT.kinds)?)?;
        Ok(Run {
            answers,
            kept,
            sampled,
        })
    }

    /// The draft word `word` with the 8-row window (`BLOOMERY_RECALL_WIDE=off`: unset is the
    /// wide window) and the two levers a caller's environment must not hand the servers: the
    /// DSpark folder would give the off server a draft, the width mode would change the chooser
    /// whose records the clauses read.
    fn env_of(word: &str) -> [(&str, Option<&str>); 4] {
        [
            (bloomery_levers::DRAFT, Some(word)),
            (DSPARK_MODEL, None),
            (bloomery_levers::MTP_WIDTH, None),
            (bloomery_levers::RECALL_WIDE, Some("off")),
        ]
    }

    /// The wide window's servers: the recall draft, the chooser at its default with
    /// `BLOOMERY_RECALL_WIDE` unset (the window is the lever's default) or, for `fixed`,
    /// verifying every proposal whole with the word `32` set.
    fn env_wide(fixed: bool) -> [(&'static str, Option<&'static str>); 4] {
        [
            (bloomery_levers::DRAFT, Some("recall")),
            (DSPARK_MODEL, None),
            (bloomery_levers::MTP_WIDTH, fixed.then_some("fixed")),
            (bloomery_levers::RECALL_WIDE, fixed.then_some("32")),
        ]
    }

    pub fn run() -> Result<(), GateError> {
        let dir = SEAT.dir(USAGE)?;
        let proposes = tier::run_clause("recall_proposes", Tag::FileBound)?;
        let rejected = tier::run_clause("recall_rejection_is_taken_back", Tag::FileBound)?;
        let same = tier::run_clause("recall_is_the_plain_ids", Tag::FileBound)?;
        let wide_proposes = tier::run_clause("recall_wide_proposes", Tag::FileBound)?;
        let wide_rejected = tier::run_clause("recall_wide_rollback_is_taken_back", Tag::FileBound)?;
        let wide_same = tier::run_clause("recall_wide_repeats_are_the_plain_ids", Tag::FileBound)?;
        let wide = wide_proposes || wide_rejected || wide_same;
        if !(proposes || rejected || same || wide) {
            println!("PASSED: gate_inkling2_recall left every clause to the real tier");
            return Ok(());
        }
        std::fs::create_dir_all(&dir)?;
        let file = ref_model_path()?;
        let texts = prompts();
        let by_text: Vec<(&str, Ask)> = texts
            .iter()
            .map(|(label, text)| (*label, Ask::Text(text.as_str())))
            .collect();
        let plain = serve(&dir, &file, &env_of("off"), "serve-off", &by_text, false)?;
        let by_ids: Vec<(&str, Ask)> = texts
            .iter()
            .zip(&plain.answers)
            .map(|((label, _), (a, _))| (*label, Ask::Ids(a.prompt.clone())))
            .collect();
        let recall = serve(
            &dir,
            &file,
            &env_of("recall"),
            "serve-recall",
            &by_ids,
            false,
        )?;
        let mut ok = true;
        let at = |label: &str| texts.iter().position(|(l, _)| *l == label);
        let counts = |label: &str| -> Result<(u64, u64), GateError> {
            let i = at(label).ok_or_else(|| format!("no prompt {label:?}"))?;
            draft_counts(&recall.answers[i].1)
        };
        if proposes {
            let (proposed, accepted) = counts("repeats")?;
            println!(
                "recall repeats: {proposed} ids proposed, {accepted} accepted; {} windows kept \
                 all {PASS_ROWS} rows; each record counts one length a row of the pass {}",
                recall.full(PASS_ROWS),
                recall.window_is(PASS_ROWS)
            );
            check(
                &mut ok,
                "recall_proposes",
                proposed > 0 && recall.full(PASS_ROWS) > 0 && recall.window_is(PASS_ROWS),
            );
        }
        if rejected {
            let (proposed, accepted) = counts("capital")?;
            println!(
                "recall capital: {proposed} ids proposed, {accepted} accepted; {} windows kept \
                 fewer than {PASS_ROWS} rows",
                recall.cut(PASS_ROWS)
            );
            check(
                &mut ok,
                "recall_rejection_is_taken_back",
                accepted < proposed && recall.cut(PASS_ROWS) > 0,
            );
        }
        if same {
            let mut all = true;
            for ((label, _), ((off, _), (on, _))) in
                texts.iter().zip(plain.answers.iter().zip(&recall.answers))
            {
                let agreed = agree(&off.tokens, &off.stop, &on.tokens);
                println!(
                    "recall {label}: {} tokens are the off server's {agreed}",
                    on.tokens.len()
                );
                all &= agreed;
            }
            check(&mut ok, "recall_is_the_plain_ids", all);
        }
        if wide_proposes {
            let run = serve(&dir, &file, &env_wide(false), "serve-wide", &by_ids, true)?;
            let (proposed, accepted) = draft_counts(&run.answers[0].1)?;
            let sampled = run
                .sampled
                .as_ref()
                .ok_or("the wide server was asked no sampled request")?;
            let sampled_ids = bloomery_gpu_gates::serve_client::ids_of(&sampled["tokens"])?;
            let sampled_stop = stop_of(sampled)?;
            println!(
                "recall wide repeats: {proposed} ids proposed, {accepted} accepted; {} windows \
                 kept all {WIDE_ROWS} rows; each record counts one length a row of the window {}; \
                 a sampled request answered {} tokens, stop {sampled_stop}",
                run.full(WIDE_ROWS),
                run.window_is(WIDE_ROWS),
                sampled_ids.len()
            );
            check(
                &mut ok,
                "recall_wide_proposes",
                proposed > 0
                    && run.full(WIDE_ROWS) > 0
                    && run.window_is(WIDE_ROWS)
                    && !sampled_ids.is_empty(),
            );
        }
        if wide_rejected || wide_same {
            let run = serve(
                &dir,
                &file,
                &env_wide(true),
                "serve-wide-fixed",
                &by_ids,
                false,
            )?;
            if wide_rejected {
                let i = at("capital").ok_or("no prompt \"capital\"")?;
                let (proposed, accepted) = draft_counts(&run.answers[i].1)?;
                let ids = (WIDE_ROWS - 1) as u64;
                let windows = proposed / ids;
                println!(
                    "recall wide capital (fixed): {proposed} ids proposed over {windows} windows \
                     of {ids}, {accepted} accepted; the answer holds {} tokens, stop {}",
                    run.answers[i].0.tokens.len(),
                    run.answers[i].0.stop
                );
                check(
                    &mut ok,
                    "recall_wide_rollback_is_taken_back",
                    proposed > 0
                        && proposed % ids == 0
                        && accepted < 23 * windows
                        && !run.answers[i].0.tokens.is_empty(),
                );
            }
            if wide_same {
                let i = at("repeats").ok_or("no prompt \"repeats\"")?;
                let (off, _) = &plain.answers[i];
                let (on, _) = &run.answers[i];
                let agreed = agree(&off.tokens, &off.stop, &on.tokens);
                println!(
                    "recall wide repeats (fixed): {} tokens are the off server's {agreed}",
                    on.tokens.len()
                );
                check(&mut ok, "recall_wide_repeats_are_the_plain_ids", agreed);
            }
        }
        if !ok {
            return Err(checks_failed());
        }
        println!(
            "PASSED: gate_inkling2_recall the recall draft on the Mini's file proposes on a \
             repeating prompt, verifies a window of the body's whole pass, takes a rejected \
             proposal back and answers the off server's ids; its wide window verifies 32 rows as \
             one pass, takes a window back by more than 7 ids and answers the repeating prompt's \
             ids"
        );
        Ok(())
    }
}
