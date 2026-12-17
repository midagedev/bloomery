//! `gate_nemotron_decision_serve` — the decide seat of `bloomery-serve` on NVIDIA Nemotron 3.5
//! Decision, its answers held to the release's own weights and template run by transformers
//! (`tools/ref/nemotron_decision_answers.py`'s file).
//!
//!     gate_nemotron_decision_serve --model <folder or gguf> [--model ..] --answers <answers.jsonl>
//!                                  --dir <dir>
//!
//! Every server is `bloomery-serve` beside this binary, one at a time. For each model:
//!
//! - `serves`: `-m <model> --port 0`, no other flag, listens; `/props` lists `/v1/systemone` alone;
//! - `tops_match` and `probabilities_within_band`: every request of the file answered, each
//!   question's most likely option the release's (a question whose options the release holds within
//!   [`TIE`] is printed, not held), and each question's largest |dp| at most [`DP_BAND`], their mean
//!   at most [`MEAN_BAND`];
//! - `a_long_read_is_among_them`: one of those reads passed 32,768 tokens, where the model's scale of
//!   its queries has stepped twice;
//! - `a_repeat_is_the_same_body`: the first request again, after the long one, byte for byte but the
//!   `timings`;
//! - `an_image_is_refused`: a 501 `not_supported_error`.
//!
//! And once, on the first model: `a_read_past_the_context_is_refused` (`--ctx-size 512`: a 400 that
//! names the question, and the server still answers the next one), and the flags it takes none of,
//! each a process that exits non-zero before it listens: `head_refused`, `ubatch_refused`.
//!
//! Logs per server in `<dir>/<clause>/` (`server.out`, `server.err`).

#[cfg(all(feature = "deepseek41", feature = "clef"))]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_nemotron_decision_serve", gate::run())
}

#[cfg(not(all(feature = "deepseek41", feature = "clef")))]
fn main() -> std::process::ExitCode {
    eprintln!("gate_nemotron_decision_serve: built without the deepseek41 and clef features");
    std::process::ExitCode::from(2)
}

#[cfg(all(feature = "deepseek41", feature = "clef"))]
#[path = "shared/decide_gate.rs"]
#[allow(
    dead_code,
    reason = "the decide seat's gates share it; this one reads no --help table"
)]
mod decide_gate;

#[cfg(all(feature = "deepseek41", feature = "clef"))]
mod gate {
    use std::path::{Path, PathBuf};

    use bloomery_gpu_gates::serve_client::curl;
    use bloomery_gpu_gates::{GateError, checks_failed};
    use serde_json::{Value, json};

    use crate::decide_gate::{
        check, compare, listening, post_raw, probabilities, refused, spawn, untimed, utf8,
    };

    const USAGE: &str = "usage: gate_nemotron_decision_serve --model <folder or gguf> [--model ..] \
                         --answers <answers.jsonl> --dir <dir>";

    /// The band on the mean over the questions of each one's largest |dp|, for a model of the weights
    /// the answers are of (`--answers` is one release's: the recipe's is the NVFP4's). The engine's
    /// products take 4 and 8-bit activations, the widths the release's calibration names, and the
    /// answers hold f32 ones: 1.4 times the engine's 0.0280 over 193 questions (RTX 5090). The release's
    /// own code with its activation quantization (`nemotron_decision_answers.py --activations`) is
    /// 0.0275 from the same answers.
    const MEAN_BAND: f64 = 0.04;

    /// The band on the largest |dp|: 1.3 times the engine's 0.2261; the release's own is 0.1471.
    /// PIN(2026-12-17): 0.03 held the engine while its activations were f32 and Q8 (0.0094).
    const DP_BAND: f64 = 0.3;

    /// The release's margin between a question's two most likely options under which either is a
    /// top: the activations' rounding decides it. The release's own turns tops up to a margin of 0.255.
    const TIE: f64 = 0.1;

    /// The tokens a read must pass for the model's scale of its queries to have stepped twice.
    const STEPPED_TWICE: u64 = 32_768;

    struct Args {
        models: Vec<PathBuf>,
        answers: PathBuf,
        dir: PathBuf,
    }

    fn parse_args() -> Result<Args, GateError> {
        let (mut models, mut answers, mut dir) = (Vec::new(), None, None);
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            let v = it
                .next()
                .ok_or_else(|| format!("{flag} needs a value: {USAGE}"))?;
            match flag.as_str() {
                "--model" => models.push(PathBuf::from(v)),
                "--answers" => answers = Some(PathBuf::from(v)),
                "--dir" => dir = Some(PathBuf::from(v)),
                other => return Err(format!("unknown argument {other:?}: {USAGE}").into()),
            }
        }
        match (answers, dir) {
            (Some(answers), Some(dir)) if !models.is_empty() => Ok(Args {
                models,
                answers,
                dir,
            }),
            _ => Err(USAGE.into()),
        }
    }

    /// The file's rows: `{request, answers, ..}` each.
    fn rows(path: &Path) -> Result<Vec<Value>, GateError> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let rows = text
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<Vec<Value>, _>>()?;
        if rows.is_empty() {
            return Err(format!("{} holds no request", path.display()).into());
        }
        Ok(rows)
    }

    /// The release's margin between the two most likely options of an answer.
    fn margin(answer: &Value) -> f64 {
        let mut p: Vec<f64> = probabilities(answer).into_iter().map(|(_, p)| p).collect();
        if let [noul] = p[..] {
            p.push(1.0 - noul);
        }
        p.sort_by(|x, y| y.total_cmp(x));
        p.first().copied().unwrap_or(0.0) - p.get(1).copied().unwrap_or(0.0)
    }

    /// Whether every answer of `ours` is the release's, and each question's largest |dp|.
    fn held(at: usize, ours: &Value, row: &Value) -> Result<(bool, Vec<f64>), GateError> {
        let answers = row["answers"].as_object().ok_or("a row has no answers")?;
        let (mut tops, mut dps) = (true, Vec::new());
        for (q, want) in answers {
            let (same, dp) = compare(&format!("{at}"), ours, row, std::slice::from_ref(q));
            let tie = margin(want) < TIE;
            if tie {
                println!("{at}: {q}: a tie in the release ({:.4})", margin(want));
            }
            tops &= same || tie;
            dps.push(dp);
        }
        Ok((tops, dps))
    }

    /// `question`'s request over `state`.
    fn ask(state: &str) -> Value {
        json!({"state": state, "questions": {"outage": {
            "type": "noul", "instructions": "Does the text report an outage?"}}})
    }

    fn serve_one(a: &Args, model: &Path, rows: &[Value], ok: &mut bool) -> Result<(), GateError> {
        let name = model.file_name().and_then(|n| n.to_str()).unwrap_or("?");
        println!("== {name}");
        let (mut s, d) = spawn(&a.dir, name, &["-m", utf8(model)?, "--port", "0"])?;
        let base = address(&listening(&mut s, &d.join("server.err"))?)?;
        let url = format!("{base}/v1/systemone");
        let (st, props) = curl(&format!("{base}/props"), None, false)?;
        println!("/props {st} {props}");
        let props: Value = serde_json::from_str(&props)?;
        check(
            ok,
            "serves",
            st == 200 && props["routes"] == json!(["/v1/systemone"]),
        );

        let (mut tops, mut dps, mut first, mut longest) = (true, Vec::new(), String::new(), 0);
        for (at, row) in rows.iter().enumerate() {
            let (st, body) = post_raw(&url, &row["request"].to_string())?;
            if st != 200 {
                println!("{at}: HTTP {st}: {body}");
                tops = false;
                continue;
            }
            let ours: Value = serde_json::from_str(&body)?;
            println!("{at}: timings {}", ours["timings"]);
            let (same, dp) = held(at, &ours, row)?;
            let reads = row["scores"].as_array().map_or(1, Vec::len) as u64;
            longest = longest.max(ours["timings"]["prompt_n"].as_u64().unwrap_or(0) / reads);
            tops &= same;
            dps.extend(dp);
            if at == 0 {
                first = body;
            }
        }
        let worst = dps.iter().copied().fold(0.0, f64::max);
        let mean = dps.iter().sum::<f64>() / dps.len() as f64;
        println!(
            "{name}: |dp| over {} questions: mean {mean:.4} (band {MEAN_BAND}), max {worst:.4} (band {DP_BAND})",
            dps.len()
        );
        check(ok, "tops_match", tops);
        check(
            ok,
            "probabilities_within_band",
            !dps.is_empty() && mean <= MEAN_BAND && worst <= DP_BAND,
        );

        println!("{name}: the longest read {longest} tokens");
        check(ok, "a_long_read_is_among_them", longest > STEPPED_TWICE);

        let (_, again) = post_raw(&url, &rows[0]["request"].to_string())?;
        let same = untimed(&first).is_some() && untimed(&first) == untimed(&again);
        check(ok, "a_repeat_is_the_same_body", same);

        let mut image = ask("s");
        image["images"] = json!(["data:image/png;base64,iVBORw0KGgo="]);
        let (st, body) = post_raw(&url, &image.to_string())?;
        println!("an image {st} {body}");
        let v: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
        check(
            ok,
            "an_image_is_refused",
            st == 501 && v["error"]["type"] == "not_supported_error",
        );
        println!("server stopped: {}", s.stop()?);
        Ok(())
    }

    /// The base URL in a listening record.
    fn address(line: &str) -> Result<String, GateError> {
        println!("{line}");
        let at = line
            .split_once("listening on http://")
            .and_then(|(_, r)| r.split_whitespace().next())
            .ok_or("no address in the listening record")?;
        Ok(format!("http://{at}"))
    }

    pub fn run() -> Result<(), GateError> {
        let a = parse_args()?;
        std::fs::create_dir_all(&a.dir)?;
        let rows = rows(&a.answers)?;
        let mut ok = true;

        let model = utf8(&a.models[0])?;
        let head = ["-m", model, "--head", "/nonexistent/head.safetensors"];
        let pass = refused(
            &a.dir,
            "head_refused",
            &head,
            &["its head is the model file's own"],
        )?;
        check(&mut ok, "head_refused", pass);
        let ubatch = ["-m", model, "--ubatch-size", "512"];
        let want = ["--ubatch-size 512", "takes no ubatch"];
        let pass = refused(&a.dir, "ubatch_refused", &ubatch, &want)?;
        check(&mut ok, "ubatch_refused", pass);

        for model in &a.models {
            serve_one(&a, model, &rows, &mut ok)?;
        }

        let small = ["-m", model, "--port", "0", "--ctx-size", "512"];
        let (mut s, d) = spawn(&a.dir, "small-context", &small)?;
        let base = address(&listening(&mut s, &d.join("server.err"))?)?;
        let url = format!("{base}/v1/systemone");
        let (st, body) = post_raw(&url, &ask(&"one more word ".repeat(400)).to_string())?;
        println!("past the context {st} {body}");
        let named = body.contains("outage") && body.contains("past this server's context of 512");
        let (next, _) = post_raw(&url, &ask("All is well.").to_string())?;
        check(
            &mut ok,
            "a_read_past_the_context_is_refused",
            st == 400 && named && next == 200,
        );
        println!("server stopped: {}", s.stop()?);

        if ok {
            println!("gate_nemotron_decision_serve: all checks passed");
            Ok(())
        } else {
            Err(checks_failed())
        }
    }
}
