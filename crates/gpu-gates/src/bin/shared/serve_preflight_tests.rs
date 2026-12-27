use std::process::Command;
use std::time::{Duration, Instant};

use bloomery_gpu_gates::serve_client::Served;
use serde_json::Value;
use serve::event::SCHEMA;
use serve::exit::Code;

/// The seat binary `name` beside this test's executable: `cargo test --bin` leaves the executable in `deps/` of the
/// profile directory (or in `.run.<pid>/deps/` of a gate's private copy), and the recipe built the seats one directory
/// up. One that is not there fails by name; no clause is skipped for it.
fn seat(name: &str) -> String {
    let exe = std::env::current_exe().expect("the test executable's own path");
    let dir = exe
        .parent()
        .and_then(std::path::Path::parent)
        .unwrap_or_else(|| panic!("{}: no directory above the test executable", exe.display()));
    let bin = dir.join(name);
    assert!(
        bin.is_file(),
        "{}: not built; the recipe builds {name} before this gate runs",
        bin.display()
    );
    bin.to_str().expect("a UTF-8 path").to_owned()
}

#[test]
fn invalid_arguments_end_before_the_driver_or_fetch() {
    for (name, tail, alias) in [
        ("plain", vec!["--ctx-size", "abc"], None),
        ("env-alias", vec!["--ctx-size", "abc"], Some("--levers")),
        (
            "list-alias",
            vec!["--alias", "--list-devices", "--ctx-size", "abc"],
            None,
        ),
        (
            "schema-alias",
            vec!["--alias", "--records-schema", "--ctx-size", "abc"],
            None,
        ),
        (
            "version-alias",
            vec!["--alias", "--version", "--ctx-size", "abc"],
            None,
        ),
    ] {
        refused(name, "qwen38", &tail, alias, "--ctx-size \"abc\"");
    }
}

#[test]
fn a_command_line_lever_alias_is_a_value() {
    refused(
        "lever-alias",
        "qwen38",
        &["--alias", "--levers", "--ctx-size", "abc"],
        None,
        "--ctx-size \"abc\"",
    );
}

#[test]
fn a_command_line_lever_alias_with_placement_is_a_value() {
    refused(
        "placed-lever-alias",
        "qwen38",
        &["--alias", "--levers", "-ngl", "all", "--ctx-size", "abc"],
        None,
        "--ctx-size \"abc\"",
    );
}

#[test]
fn the_host_seat_refuses_multiple_sequences_before_the_fetch() {
    refused(
        "host-parallel",
        "host",
        &["--parallel", "2"],
        None,
        "--parallel 2: the host body holds one sequence",
    );
}

#[test]
fn a_slot_context_is_checked_before_the_fetch() {
    refused(
        "qwen3-floor",
        "qwen3",
        &["--ctx-size", "1"],
        None,
        "--parallel 1 of a --ctx of 1",
    );
}

#[test]
fn the_decision_seat_refuses_an_embedding_model_before_the_fetch() {
    refused(
        "decide-side",
        "decide",
        &["--embd-hf", "o/embedding"],
        None,
        "--embd-model: the decide seat answers its row's POST routes and no embeddings route",
    );
}

// The seats here are built with `vision`; a build without it refuses an image flag in `vision_seat::Flags::check_before_model`
// (and the side seat's wrap of it), held in-process by `vision_seat::tests::check_before_model_*` and
// `side_seat::flags::tests::the_side_models_image_flags_*`.
#[test]
fn disabled_images_refuse_limits_before_the_fetch() {
    for model in ["ds41", "qwen38", "qwen3", "glm", "decide"] {
        refused(
            &format!("{model}-disabled"),
            model,
            &["--no-mmproj", "--image-max-tokens", "1024"],
            None,
            "--image-min-tokens/--image-max-tokens without --mmproj: no image input to bound",
        );
    }
}

#[test]
fn image_limits_refuse_invalid_counts_before_the_fetch() {
    for model in ["ds41", "qwen38", "qwen3", "glm", "decide"] {
        for (name, tail) in [
            ("zero-min", vec!["--image-min-tokens", "0"]),
            ("zero-max", vec!["--image-max-tokens", "0"]),
            (
                "inverted",
                vec!["--image-min-tokens", "9", "--image-max-tokens", "8"],
            ),
        ] {
            refused(
                &format!("{model}-{name}"),
                model,
                &tail,
                None,
                "--image-min-tokens/--image-max-tokens: image size limits:",
            );
        }
    }
    refused(
        "side-inverted",
        "qwen38",
        &[
            "--embd-hf",
            "o/embedding",
            "--embd-image-min-tokens",
            "9",
            "--embd-image-max-tokens",
            "8",
        ],
        None,
        "embedding image flags: --image-min-tokens/--image-max-tokens: image size limits:",
    );
}

#[test]
#[ignore = "requires an NVIDIA CUDA 13 driver"]
fn hw_a_device_list_alias_reaches_the_selected_seat() {
    let path = std::env::temp_dir().join(format!("serve-alias-{}.gguf", std::process::id()));
    let layout = gguf::write::Layout::new(
        &[(
            gguf::GENERAL_ARCHITECTURE.into(),
            gguf::Value::String("qwen4exp".into()),
        )],
        Vec::new(),
    )
    .unwrap();
    std::fs::write(&path, layout.header_bytes()).unwrap();
    let model = path.to_str().unwrap();
    refusal(
        "selected-seat-device-alias",
        &seat("bloomery-serve"),
        &[
            "--model",
            "qwen38",
            "-m",
            model,
            "--alias",
            "--list-devices",
            "--embd-model",
            model,
        ],
        None,
        &format!("bloomery-serve: --embd-model {model}: a qwen4exp file"),
        false,
    );
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_head_asks_the_decide_seat_for_its_usage() {
    for help in ["--help", "-h"] {
        usage_answered(
            &format!("head{help}"),
            &["--head", "h", help],
            "usage: bloomery-serve [--model decide]",
        );
    }
}

#[test]
fn stand_alone_device_list_aliases_reach_the_parser() {
    for (name, bin) in [
        ("qwen38", seat("bloomery-serve-qwen38")),
        ("ds41", seat("bloomery-serve-ds41")),
    ] {
        refusal(
            &format!("{name}-device-alias"),
            &bin,
            &["--alias", "--list-devices", "--ctx-size", "abc"],
            None,
            &format!("bloomery-serve-{name}: --ctx-size \"abc\""),
            true,
        );
    }
}

fn refused(name: &str, model: &str, tail: &[&str], alias: Option<&str>, expected: &str) {
    let mut args = vec!["--model", model, "--hf", "o/r"];
    args.extend_from_slice(tail);
    refusal(
        name,
        &seat("bloomery-serve"),
        &args,
        alias,
        &format!("bloomery-serve: {expected}"),
        true,
    );
}

fn refusal(
    name: &str,
    bin: &str,
    args: &[&str],
    alias: Option<&str>,
    expected: &str,
    before_model: bool,
) {
    let env: Vec<_> = alias
        .map(|value| ("LLAMA_ARG_ALIAS", value))
        .into_iter()
        .collect();
    let (dir, err, code) = startup_coded(name, bin, args, &env);
    if before_model {
        assert_eq!(code, Code::Usage, "{args:?} {alias:?}: {err}");
    }
    let message = if before_model {
        err.as_str()
    } else {
        err.lines().last().expect("the seat refused its side model")
    };
    assert!(message.starts_with(expected), "{args:?} {alias:?}: {err}");
    clean_refusal(&dir, &err, before_model);
    std::fs::remove_dir_all(dir).unwrap();
}

fn startup(
    name: &str,
    bin: &str,
    args: &[&str],
    env: &[(&str, &str)],
) -> (std::path::PathBuf, String) {
    let (dir, err, _) = startup_coded(name, bin, args, env);
    (dir, err)
}

/// The events a refused start printed on stdout, the `error` event last: every line is an event of the server's
/// schema, and the only event before the `error` is `bound`, which a start that got as far as its listener prints.
/// Anything else, or no `error`, is a failure. Returns the `error` event and how many events came before it.
fn error_event(out: &str, context: &str) -> (Value, usize) {
    let events: Vec<Value> = out
        .lines()
        .map(|line| {
            serde_json::from_str(line)
                .unwrap_or_else(|e| panic!("stdout is not an event ({e}): {context}: {line}"))
        })
        .collect();
    let Some((error, before)) = events.split_last() else {
        panic!("a refusal prints an error event on stdout: {context}: {out:?}");
    };
    assert_eq!(error["schema"], SCHEMA, "{context}: {out}");
    assert_eq!(error["event"], "error", "{context}: {out}");
    for event in before {
        assert_eq!(event["schema"], SCHEMA, "{context}: {out}");
        assert_eq!(event["event"], "bound", "{context}: {out}");
    }
    (error.clone(), before.len())
}

/// `bin` with `args` and `env`, run in a fresh directory under an offline empty cache until it ends: the directory,
/// the status and what it printed on stdout and stderr.
fn run_start(
    name: &str,
    bin: &str,
    args: &[&str],
    env: &[(&str, &str)],
) -> (std::path::PathBuf, std::process::ExitStatus, String, String) {
    let dir = std::env::temp_dir().join(format!(
        "bloomery-serve-preflight-{}-{name}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).unwrap();
    let cache = dir.join("cache");
    std::fs::create_dir(&cache).unwrap();
    let mut cmd = Command::new(bin);
    cmd.env_clear()
        .env("HOME", &dir)
        .env("BLOOMERY_CACHE", &cache)
        .env("HF_HUB_OFFLINE", "1");
    cmd.envs(env.iter().copied());
    let mut server = Served::spawn_cmd(cmd, args, &dir).unwrap();
    let started = Instant::now();
    let status = loop {
        if let Some(status) = server.child.try_wait().unwrap() {
            break status;
        }
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "startup did not end"
        );
        std::thread::sleep(Duration::from_millis(10));
    };
    let err = std::fs::read_to_string(dir.join("server.err")).unwrap();
    let out = std::fs::read_to_string(dir.join("server.out")).unwrap();
    drop(server);
    (dir, status, out, err)
}

/// [`startup`], and the class the refusal ended in: the status the process left with, which its `error` event
/// names with the code's own name.
///
/// PIN(2026-10-29): a start of `bloomery-serve`, `bloomery-serve-ds41` or `bloomery-serve-qwen38` that is refused ends
/// with the status of its class (`serve::exit`) and an `error` event on stdout. It ended with status 1 and an empty
/// stdout before the exit table and the events, and the two stand-alone seat binaries kept that until they took the
/// contract (`bloomery_gpu_gates::seat_bin`); the branch on the binary is gone.
fn startup_coded(
    name: &str,
    bin: &str,
    args: &[&str],
    env: &[(&str, &str)],
) -> (std::path::PathBuf, String, Code) {
    let (dir, status, out, err) = run_start(name, bin, args, env);
    let context = format!("{args:?} {env:?}: {err}");
    let (event, _) = error_event(&out, &context);
    let code = status
        .code()
        .and_then(|s| u8::try_from(s).ok())
        .and_then(Code::from_status)
        .unwrap_or_else(|| panic!("the status {status} is no code of the table: {context}"));
    assert_ne!(code, Code::Ok, "{context}");
    assert_eq!(event["exit"], code.status(), "{context}");
    assert_eq!(event["code"], code.name(), "{context}");
    (dir, err, code)
}

/// A start that answers with the seat's usage: status 0, the usage on stdout and nothing on stderr.
///
/// PIN(2026-10-29): `--help` is an answer, not a refusal: the usage goes to stdout and the status is 0. It was a
/// refusal with the usage on stderr and status 1.
fn usage_answered(name: &str, args: &[&str], expected: &str) {
    let (dir, status, out, err) = run_start(name, &seat("bloomery-serve"), args, &[]);
    assert!(status.success(), "{args:?}: {status}: {err}");
    assert!(out.starts_with(expected), "{args:?}: {out}");
    assert!(err.is_empty(), "{args:?}: {err}");
    assert_eq!(std::fs::read_dir(dir.join("cache")).unwrap().count(), 0);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn preflight_source_main() {
    checked_refusal(
        "source_main",
        &["--model", "qwen38", "--hf", "invalid"],
        &[],
        "a repo is <owner>/<name>",
    );
}

#[test]
fn preflight_source_side() {
    checked_refusal(
        "source_side",
        &["--model", "qwen38", "--hf", "o/r", "--embd-hf", "invalid"],
        &[],
        "embedding flags",
    );
}

#[test]
fn preflight_source_env() {
    checked_refusal(
        "source_env",
        &["--model", "qwen38"],
        &[("LLAMA_ARG_HF_REPO", "invalid")],
        "a repo is <owner>/<name>",
    );
}

/// `BLOOMERY_REF_MODEL`, the gates' variable that `tools/box.sh` exports into every box command, is no source of
/// the server's model: beside a flag it is no second naming, and with no flag it is no model.
///
/// PIN(2026-11-17): the clause held a flag beside the variable to be "the model is named twice", and a start with
/// no flag to take the variable's file; a server start on the box was refused for a file the gates open.
#[test]
fn preflight_the_gates_variable_names_no_model() {
    let gates = [("BLOOMERY_REF_MODEL", "other.gguf")];
    // Beside a flag it is no second naming: the flag is read alone, so an invalid repo is that flag's refusal.
    checked_refusal(
        "reference_beside_flag",
        &["--model", "qwen38", "--hf", "invalid"],
        &gates,
        "a repo is <owner>/<name>",
    );
    // With no flag it is no model: a seat word that names no catalog model is refused as a start that names none,
    // and the refusal does not send the user to the gates' variable (a catalog word goes on to the pick instead).
    let (dir, err, code) = startup_coded(
        "reference_alone",
        &seat("bloomery-serve"),
        &["--model", "raon1"],
        &gates,
    );
    assert_eq!(code, Code::NoModel, "{err}");
    assert!(
        err.contains("no model file") && !err.contains("BLOOMERY_REF_MODEL"),
        "{err}"
    );
    clean_refusal(&dir, &err, true);
    std::fs::remove_dir_all(dir).unwrap();
}

/// A misspelled key is refused by the seat, and its value, which may be a key, is never printed.
#[test]
fn a_config_file_key_no_seat_takes_is_refused_before_the_fetch() {
    let path = std::env::temp_dir().join(format!("serve-config-{}.json", std::process::id()));
    std::fs::write(
        &path,
        r#"{"model": "qwen38", "hf": "o/r", "ctx-size": 65536, "api_key": "s3cret"}"#,
    )
    .unwrap();
    let (dir, err, _) = startup_coded(
        "config-unknown-key",
        &seat("bloomery-serve"),
        &["--config", path.to_str().unwrap()],
        &[],
    );
    assert!(err.contains("unknown argument \"--api_key\""), "{err}");
    assert!(!err.contains("s3cret"), "{err}");
    clean_refusal(&dir, &err, true);
    std::fs::remove_dir_all(dir).unwrap();
    std::fs::remove_file(path).unwrap();
}

/// A source override reaches the argument check after source resolution.
#[test]
fn a_config_files_model_source_yields_to_the_command_line() {
    let path =
        std::env::temp_dir().join(format!("serve-config-source-{}.json", std::process::id()));
    for (entry, flags) in [
        (r#""model-file": "/x.gguf""#, vec!["--hf", "o/r"]),
        (r#""model": "glm:Q8_0""#, vec!["-m", "/x.gguf"]),
        (r#""model-file": "/x.gguf""#, vec!["--model", "glm:Q8_0"]),
    ] {
        std::fs::write(&path, format!("{{{entry}, \"ctx-size\": \"abc\"}}")).unwrap();
        let mut args = vec!["--config", path.to_str().unwrap()];
        args.extend(flags);
        checked_refusal("config-source", &args, &[], "--ctx-size \"abc\"");
    }
    std::fs::remove_file(path).unwrap();
}

/// The command line's `--embd-hf` and `--embd-no-mmproj` replace the file's `embd-model` and
/// `embd-mmproj`: the start reaches the check of the repo name, not a model or projector named twice.
#[test]
fn a_config_files_embedding_model_and_projector_yield_to_the_command_line() {
    let path = std::env::temp_dir().join(format!("serve-config-embd-{}.json", std::process::id()));
    std::fs::write(
        &path,
        r#"{"model": "qwen38", "hf": "o/r", "embd-model": "/e.gguf", "embd-mmproj": "/p.gguf"}"#,
    )
    .unwrap();
    checked_refusal(
        "config-embd",
        &[
            "--config",
            path.to_str().unwrap(),
            "--embd-hf",
            "invalid",
            "--embd-no-mmproj",
        ],
        &[],
        "embedding flags (--embd-model/--embd-hf): --hf \"invalid\": a repo is <owner>/<name>",
    );
    std::fs::remove_file(path).unwrap();
}

#[test]
fn preflight_ds41_draft() {
    checked_refusal(
        "ds41_draft",
        &["--model", "ds41", "--hf", "o/r"],
        &[("BLOOMERY_DRAFT", "mtp")],
        "BLOOMERY_DRAFT is lookup",
    );
}

/// The seats whose pass verifies two rows or none refuse the recall draft's word by name before
/// the fetch, the V4.1 and tiered seats in one wording that names no model; the seats that serve
/// it (qwen3, inkling2) are held to take it where the boundary table below lists them.
#[test]
fn preflight_ds41_recall() {
    checked_refusal(
        "ds41_recall",
        &["--model", "ds41", "--hf", "o/r"],
        &[("BLOOMERY_DRAFT", "recall")],
        "BLOOMERY_DRAFT=recall: this seat's pass verifies two rows",
    );
}

#[test]
fn preflight_mistrallarge4_recall() {
    checked_refusal(
        "mistrallarge4_recall",
        &["--model", "mistrallarge4", "-m", "/x.gguf"],
        &[("BLOOMERY_DRAFT", "recall")],
        "BLOOMERY_DRAFT=recall: this seat's pass verifies two rows",
    );
}

#[test]
fn preflight_qwen38_recall() {
    checked_refusal(
        "qwen38_recall",
        &["--model", "qwen38", "--hf", "o/r"],
        &[("BLOOMERY_DRAFT", "recall")],
        "BLOOMERY_DRAFT=recall",
    );
}

#[test]
fn preflight_glm_recall() {
    checked_refusal(
        "glm_recall",
        &["--model", "glm", "--hf", "o/r"],
        &[("BLOOMERY_DRAFT", "recall")],
        "BLOOMERY_DRAFT=recall",
    );
}

#[test]
fn preflight_raon1_recall() {
    checked_refusal(
        "raon1_recall",
        &["--model", "raon1", "--hf", "o/r"],
        &[("BLOOMERY_DRAFT", "recall")],
        "BLOOMERY_DRAFT=recall",
    );
}

#[test]
fn preflight_ds41_width() {
    checked_refusal(
        "ds41_width",
        &["--model", "ds41", "--hf", "o/r"],
        &[("BLOOMERY_MTP_WIDTH", "cost")],
        "BLOOMERY_DRAFT is unset",
    );
}

#[test]
fn preflight_ds41_slots() {
    checked_refusal(
        "ds41_slots",
        &["--model", "ds41", "--hf", "o/r", "--parallel", "2"],
        &[("BLOOMERY_DRAFT", "dspark")],
        "--parallel 2",
    );
}

#[test]
fn preflight_ds41_trace_feed() {
    checked_refusal(
        "ds41_trace_feed",
        &["--model", "ds41", "--hf", "o/r"],
        &[("BLOOMERY_ROUTE_TRACE", "trace")],
        "BLOOMERY_ROUTE_TRACE records the step feed",
    );
}

#[test]
fn preflight_ds41_trace_slots() {
    checked_refusal(
        "ds41_trace_slots",
        &["--model", "ds41", "--hf", "o/r", "--parallel", "2"],
        &[
            ("BLOOMERY_ROUTE_TRACE", "trace"),
            ("BLOOMERY_PREFILL", "steps"),
        ],
        "BLOOMERY_ROUTE_TRACE records one sequence",
    );
}

/// A draft word the qwen38 seat does not serve stops at preflight, before the fetch, naming the
/// word. PIN(2026-12-05): the word is `recall`, no longer `dspark`: 942b71302 made `dspark` one of
/// the seat's draft words (`serve_seats/qwen38.rs` `DRAFT_WORDS`: mtp, lookup, dspark, off), whose
/// own refusals come after the fetch. Derivation: `recall` is a word of the row
/// (`DraftWord::ALL`) outside that list, so `Levers::draft_word` refuses it at the seat's check.
#[test]
fn preflight_qwen38_draft() {
    checked_refusal(
        "qwen38_draft",
        &["--model", "qwen38", "--hf", "o/r"],
        &[("BLOOMERY_DRAFT", "recall")],
        "BLOOMERY_DRAFT=recall",
    );
}

#[test]
fn preflight_qwen38_lookup_head() {
    checked_refusal(
        "qwen38_lookup_head",
        &["--model", "qwen38", "--hf", "o/r"],
        &[
            ("BLOOMERY_DRAFT", "lookup"),
            ("BLOOMERY_MTP_HEAD_ROWS", "full"),
        ],
        "BLOOMERY_MTP_HEAD_ROWS",
    );
}

#[test]
fn preflight_qwen38_off_width() {
    checked_refusal(
        "qwen38_off_width",
        &["--model", "qwen38", "--hf", "o/r"],
        &[("BLOOMERY_DRAFT", "off"), ("BLOOMERY_MTP_WIDTH", "cost")],
        "BLOOMERY_MTP_WIDTH",
    );
}

#[test]
fn preflight_qwen38_trace_feed() {
    checked_refusal(
        "qwen38_trace_feed",
        &["--model", "qwen38", "--hf", "o/r"],
        &[("BLOOMERY_ROUTE_TRACE", "trace")],
        "BLOOMERY_ROUTE_TRACE records one-row steps",
    );
}

#[test]
fn preflight_qwen38_mtp_steps() {
    checked_refusal(
        "qwen38_mtp_steps",
        &["--model", "qwen38", "--hf", "o/r"],
        &[("BLOOMERY_DRAFT", "mtp"), ("BLOOMERY_PREFILL", "steps")],
        "BLOOMERY_PREFILL=steps",
    );
}

#[test]
fn preflight_qwen38_mtp_ctx() {
    checked_refusal(
        "qwen38_mtp_ctx",
        &["--model", "qwen38", "--hf", "o/r", "--ctx-size", "1"],
        &[("BLOOMERY_DRAFT", "mtp")],
        "a slot's context",
    );
}

#[test]
fn preflight_glm_draft() {
    checked_refusal(
        "glm_draft",
        &["--model", "glm", "--hf", "o/r"],
        &[("BLOOMERY_DRAFT", "lookup")],
        "BLOOMERY_DRAFT=lookup",
    );
}

#[test]
fn preflight_glm_mtp_ctx() {
    checked_refusal(
        "glm_mtp_ctx",
        &[
            "--model",
            "glm",
            "--hf",
            "o/r",
            "--ctx-size",
            "2",
            "--parallel",
            "1",
        ],
        &[("BLOOMERY_DRAFT", "mtp")],
        "--ctx 2",
    );
}

#[test]
fn preflight_qwen3_off_width() {
    checked_refusal(
        "qwen3_off_width",
        &["--model", "qwen3", "--hf", "o/r"],
        &[("BLOOMERY_DRAFT", "off"), ("BLOOMERY_MTP_WIDTH", "cost")],
        "BLOOMERY_MTP_WIDTH",
    );
}

#[test]
fn preflight_qwen3_dspark_slots() {
    checked_refusal(
        "qwen3_dspark_slots",
        &["--model", "qwen3", "--hf", "o/r", "--parallel", "2"],
        &[("BLOOMERY_DRAFT", "dspark")],
        "--parallel 2",
    );
}

#[test]
fn preflight_qwen3_mtp_slots() {
    checked_refusal(
        "qwen3_mtp_slots",
        &["--model", "qwen3", "--hf", "o/r", "--parallel", "2"],
        &[("BLOOMERY_DRAFT", "mtp")],
        "BLOOMERY_DRAFT=mtp",
    );
}

#[test]
fn preflight_raon1_draft() {
    checked_refusal(
        "raon1_draft",
        &["--model", "raon1", "--hf", "o/r"],
        &[("BLOOMERY_DRAFT", "lookup")],
        "BLOOMERY_DRAFT=lookup",
    );
}

#[test]
fn preflight_raon1_width() {
    checked_refusal(
        "raon1_width",
        &["--model", "raon1", "--hf", "o/r"],
        &[("BLOOMERY_DRAFT", "off"), ("BLOOMERY_MTP_WIDTH", "cost")],
        "BLOOMERY_MTP_WIDTH",
    );
}

#[test]
fn preflight_mimo2_tier_slots() {
    checked_refusal(
        "mimo2_tier_slots",
        &[
            "--model",
            "mimo2",
            "--hf",
            "o/r",
            "--place",
            "bp",
            "--parallel",
            "2",
        ],
        &[],
        "--place bp with --parallel 2",
    );
}

fn checked_refusal(name: &str, args: &[&str], env: &[(&str, &str)], expected: &str) {
    let (dir, err, _) = startup_coded(name, &seat("bloomery-serve"), args, env);
    assert!(err.contains(expected), "{err}");
    clean_refusal(&dir, &err, true);
    std::fs::remove_dir_all(dir).unwrap();
}

/// [`checked_refusal`] for a refusal of a known class.
fn checked_refusal_as(
    name: &str,
    args: &[&str],
    env: &[(&str, &str)],
    expected: &str,
    class: Code,
) {
    let (dir, err, code) = startup_coded(name, &seat("bloomery-serve"), args, env);
    assert_eq!(code, class, "{args:?} {env:?}: {err}");
    assert!(err.contains(expected), "{err}");
    clean_refusal(&dir, &err, true);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires an NVIDIA CUDA 13 driver"]
fn hw_preflight_normal_inputs_reach_the_fetch() {
    for model in [
        "ds41",
        "qwen38",
        "glm",
        "qwen3",
        "mimo2",
        "solar2",
        "minimaxm3",
        "nemotron",
        "raon1",
        "musespark",
        "flint",
        "kimik3",
        "decide",
    ] {
        let alias = !["qwen3", "decide"].contains(&model);
        for value in [
            "ordinary",
            "--cpu_moe",
            "--cache-ram",
            "-cram",
            "--place",
            "--model",
            "--hf",
            "--head",
            "--embd-hf",
        ] {
            if !alias && value != "ordinary" {
                continue;
            }
            let mut args = vec!["--model", model, "--hf", "o/r", "--ctx-size", "8192"];
            if alias {
                args.extend(["--alias", value]);
            }
            let (dir, err, code) = startup_coded(
                &format!("normal-{model}-{value}"),
                &seat("bloomery-serve"),
                &args,
                &[],
            );
            assert_eq!(code, Code::Network, "{model} {value}: {err}");
            assert!(err.contains("first start"), "{model} {value}: {err}");
            assert!(err.contains("HF_HUB_OFFLINE"), "{model} {value}: {err}");
            std::fs::remove_dir_all(dir).unwrap();
        }
    }
    let qwen38_window =
        (<bloomery_gpu::arch::qwen3moe::Body38 as app::mtp::MtpBody>::VERIFY_ROWS + 1).to_string();
    for (i, (model, tail, env)) in [
        ("ds41", &["--ctx-size", "2", "--parallel", "1"][..], &[][..]),
        ("ds41", &["--ctx-size", "4", "--parallel", "2"][..], &[][..]),
        (
            "qwen38",
            &["--ctx-size", qwen38_window.as_str(), "--parallel", "1"][..],
            &[("BLOOMERY_DRAFT", "mtp")][..],
        ),
        (
            "qwen38",
            &["--ctx-size", "8192"][..],
            &[("BLOOMERY_DRAFT", "lookup")][..],
        ),
        (
            "glm",
            &["--ctx-size", "3", "--parallel", "1"][..],
            &[("BLOOMERY_DRAFT", "mtp")][..],
        ),
        (
            "glm",
            &["--ctx-size", "1", "--parallel", "1"][..],
            &[("BLOOMERY_DRAFT", "off")][..],
        ),
        (
            "qwen3",
            &["--ctx-size", "8192", "--parallel", "1"][..],
            &[("BLOOMERY_DRAFT", "dspark")][..],
        ),
        (
            "qwen3",
            &["--ctx-size", "8192", "--parallel", "1"][..],
            &[("BLOOMERY_DRAFT", "mtp")][..],
        ),
        (
            "qwen3",
            &["--ctx-size", "8192", "--parallel", "1"][..],
            &[("BLOOMERY_DRAFT", "recall")][..],
        ),
        // The recall draft keeps a context a slot and its rounds take turns: several slots are
        // no preflight refusal, as under `dspark`.
        (
            "qwen3",
            &["--ctx-size", "8192", "--parallel", "2"][..],
            &[("BLOOMERY_DRAFT", "recall")][..],
        ),
        (
            "raon1",
            &["--ctx-size", "1", "--parallel", "1"][..],
            &[("BLOOMERY_DRAFT", "off")][..],
        ),
        (
            "mimo2",
            &["--ctx-size", "1", "--parallel", "1", "--place", "bp"][..],
            &[][..],
        ),
        (
            "mimo2",
            &["--ctx-size", "2", "--parallel", "2", "--place", "a"][..],
            &[][..],
        ),
        (
            "glm",
            &["--ctx-size", "8192", "--prefill", "steps"][..],
            &[("BLOOMERY_RESIDENCY", "off")][..],
        ),
        (
            "mimo2",
            &["--ctx-size", "8192", "--prefill", "steps"][..],
            &[("BLOOMERY_RESIDENCY", "off")][..],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut args = vec!["--model", model, "--hf", "o/r"];
        args.extend_from_slice(tail);
        let (dir, err, code) = startup_coded(
            &format!("boundary-{model}-{i}"),
            &seat("bloomery-serve"),
            &args,
            env,
        );
        assert_eq!(code, Code::Network, "{model} {tail:?} {env:?}: {err}");
        assert!(
            err.contains("first start") && err.contains("HF_HUB_OFFLINE"),
            "{model} {tail:?} {env:?}: {err}"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
    for model in ["ds41", "qwen38", "glm", "qwen3", "decide"] {
        for side in [false, true] {
            let mut args = vec!["--model", model, "--hf", "o/r:Q8_0"];
            if side {
                if model == "decide" {
                    continue;
                }
                args.extend(["--embd-hf", "o/side", "--embd-image-max-tokens", "1024"]);
            } else {
                args.extend(["--image-max-tokens", "1024"]);
            }
            let (dir, err, code) = startup_coded(
                &format!("{model}-repo-limits-{side}"),
                &seat("bloomery-serve"),
                &args,
                &[],
            );
            assert_eq!(code, Code::Network, "{model} {side}: {err}");
            assert!(
                err.contains("first start") && err.contains("HF_HUB_OFFLINE"),
                "{err}"
            );
            std::fs::remove_dir_all(dir).unwrap();
        }
    }
}

#[test]
fn preflight_local_side_limits() {
    checked_refusal(
        "local-side-limits",
        &[
            "--model",
            "qwen38",
            "--hf",
            "o/r",
            "--embd-model",
            "side.gguf",
            "--embd-image-max-tokens",
            "1024",
        ],
        &[],
        "no image input to bound",
    );
}

#[test]
fn preflight_explicit_projector_feed() {
    for model in ["ds41", "qwen38"] {
        checked_refusal(
            &format!("{model}-projector-feed"),
            &["--model", model, "--hf", "o/r", "--mmproj", "p.gguf"],
            &[("BLOOMERY_PREFILL", "steps")],
            "--mmproj",
        );
    }
}

/// The Inkling 2 seat refuses `--mmproj` beside a draft word by name before any model path runs: an image with a
/// draft is refused, and the seat says so at its check, before the plan and before a card. `lookup` and `recall`
/// are its own refusal, naming the lever and the flag; `dspark` is refused by name too (the same refusal where the
/// build reads the draft, the missing reader where it does not). The unset word and `off` pass the check: the
/// gate of the served seat holds that (`gate_inkling2v_serve`).
#[test]
fn preflight_inkling2_mmproj_draft() {
    let args = ["--model", "inkling2", "--hf", "o/r", "--mmproj", "p.gguf"];
    for word in ["lookup", "recall"] {
        checked_refusal(
            &format!("inkling2-mmproj-{word}"),
            &args,
            &[("BLOOMERY_DRAFT", word)],
            &format!("BLOOMERY_DRAFT={word} with --mmproj: an image with a draft is refused"),
        );
    }
    checked_refusal(
        "inkling2-mmproj-dspark",
        &args,
        &[("BLOOMERY_DRAFT", "dspark")],
        "BLOOMERY_DRAFT=dspark",
    );
}

#[test]
fn preflight_glm_off_width() {
    checked_refusal(
        "glm-off-width",
        &["--model", "glm", "--hf", "o/r"],
        &[("BLOOMERY_DRAFT", "off"), ("BLOOMERY_MTP_WIDTH", "cost")],
        "BLOOMERY_MTP_WIDTH",
    );
}

#[test]
fn preflight_residency_steps() {
    for model in ["glm", "mimo2"] {
        checked_refusal(
            &format!("{model}-residency-steps"),
            &["--model", model, "--hf", "o/r", "--prefill", "steps"],
            &[("BLOOMERY_RESIDENCY", "mid-p8-s2")],
            "is refused beside --prefill steps",
        );
    }
}

#[test]
fn preflight_stand_alone_lever_aliases() {
    for (model, bin) in [
        ("ds41", seat("bloomery-serve-ds41")),
        ("qwen38", seat("bloomery-serve-qwen38")),
    ] {
        refusal(
            &format!("{model}-lever-alias"),
            &bin,
            &["--alias", "--levers", "--ctx-size", "abc"],
            None,
            &format!("bloomery-serve-{model}: --ctx-size \"abc\""),
            true,
        );
    }
}

fn clean_refusal(dir: &std::path::Path, err: &str, before_model: bool) {
    for diagnostic in ["CUDA", "libcuda", "hf offline", "hf file", "hf set"] {
        assert!(!err.contains(diagnostic), "{diagnostic}: {err}");
    }
    if before_model {
        assert!(!err.contains("first start"), "{err}");
    }
    assert_eq!(std::fs::read_dir(dir.join("cache")).unwrap().count(), 0);
    // Stdout holds the refusal's `error` event and nothing else: before the model nothing came earlier (the
    // listener was not bound), and after it only the `bound` event did.
    let out = std::fs::read_to_string(dir.join("server.out")).unwrap();
    if !out.is_empty() {
        let (_, before) = error_event(&out, err);
        if before_model {
            assert_eq!(before, 0, "{out}");
        }
    }
}

/// PIN(2026-10-29): a seat word that is also a catalog model's alias (`--model glm`) is a start by name, which picks
/// a file and refuses by the pick's class ([`hw_a_seat_word_alone_starts_by_name_and_refuses_offline`]); it was
/// the refusal "no model file". The words that name no catalog model keep that refusal, now the class `no-model`.
#[test]
fn preflight_missing_model_source() {
    for model in ["raon1", "flint", "kimik3", "decide"] {
        checked_refusal_as(
            &format!("{model}-missing-source"),
            &["--model", model],
            &[],
            "no model file",
            Code::NoModel,
        );
    }
}

/// A seat word that names a catalog model, started with no file offline and a cache that holds nothing: the pick
/// finds no listing and no cached set, so the start ends as the class `network`, naming what it could not read.
#[test]
#[ignore = "requires an NVIDIA CUDA 13 driver"]
fn hw_a_seat_word_alone_starts_by_name_and_refuses_offline() {
    for model in [
        "ds41",
        "qwen38",
        "glm",
        "qwen3",
        "mimo2",
        "solar2",
        "minimaxm3",
        "nemotron",
    ] {
        let (dir, err, code) = startup_coded(
            &format!("{model}-by-name"),
            &seat("bloomery-serve"),
            &["--model", model, "--host", "127.0.0.1", "--port", "0"],
            &[],
        );
        assert_eq!(code, Code::Network, "{model}: {err}");
        assert!(
            err.contains("no row of the model is cached"),
            "{model}: {err}"
        );
        clean_refusal(&dir, &err, false);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn preflight_every_seat_refuses_a_zero_context() {
    let common = "--ctx 0: the stores hold no position";
    let whole = "--ctx-size takes a whole number of at least 1, not \"0\"";
    for (model, expected) in [
        ("ds41", "each of the 1 slots serves 0 positions"),
        ("qwen38", "--ctx-size 0: the stores hold no position"),
        ("glm", common),
        ("qwen3", whole),
        ("mimo2", common),
        ("solar2", common),
        ("minimaxm3", common),
        ("nemotron", common),
        ("raon1", common),
        ("musespark", common),
        ("flint", common),
        ("kimik3", common),
        ("decide", whole),
    ] {
        checked_refusal(
            &format!("{model}-zero-context"),
            &["--model", model, "--hf", "o/r", "--ctx-size", "0"],
            &[],
            expected,
        );
    }
}

#[test]
fn preflight_template_file() {
    for model in [
        "ds41",
        "qwen38",
        "glm",
        "qwen3",
        "mimo2",
        "solar2",
        "minimaxm3",
        "nemotron",
        "raon1",
        "musespark",
        "flint",
        "kimik3",
    ] {
        checked_refusal_as(
            &format!("{model}-template"),
            &[
                "--model",
                model,
                "--hf",
                "o/r",
                "--chat-template-file",
                "absent-template.jinja",
            ],
            &[],
            "--chat-template-file absent-template.jinja",
            Code::NoModel,
        );
    }
}

#[test]
fn preflight_explicit_tier_capacity() {
    for model in ["nemotron", "raon1"] {
        checked_refusal(
            &format!("{model}-tiers"),
            &["--model", model, "--hf", "o/r", "--place", "bp"],
            &[],
            "expert tier cards",
        );
    }
}

#[test]
fn preflight_local_primary_limits() {
    for model in ["ds41", "qwen38", "glm", "qwen3", "decide"] {
        checked_refusal(
            &format!("{model}-local-limits"),
            &[
                "--model",
                model,
                "-m",
                "absent.gguf",
                "--image-max-tokens",
                "1024",
            ],
            &[],
            "no image input to bound",
        );
    }
}

#[test]
fn preflight_each_common_context_caller_uses_the_split_owner() {
    for model in [
        "qwen38",
        "glm",
        "mimo2",
        "solar2",
        "minimaxm3",
        "nemotron",
        "raon1",
        "musespark",
        "flint",
    ] {
        checked_refusal(
            &format!("{model}-split-context"),
            &[
                "--model",
                model,
                "--hf",
                "o/r",
                "--ctx-size",
                "1",
                "--parallel",
                "2",
            ],
            &[],
            "--ctx-size 1 --parallel 2",
        );
    }
}

#[test]
fn preflight_hosted_pools_refuse_unhosted_words() {
    for model in ["glm", "solar2", "flint", "minimaxm3", "musespark"] {
        checked_refusal(
            &format!("{model}-unhosted"),
            &["--model", model, "--hf", "o/r"],
            &[("BLOOMERY_RESIDENCY", "mid-p0-s1-unhosted")],
            "this load hosts every churn pool",
        );
    }
}

#[test]
fn preflight_leaves_unapplied_levers_to_the_run() {
    let lever = ("BLOOMERY_QWEN3_UBATCH", "512");
    let (dir, err) = startup(
        "unapplied-every-seat",
        &seat("bloomery-serve"),
        &["--hf", "o/r", "--ctx-size", "abc"],
        &[lever],
    );
    assert_eq!(err.matches("is not applied").count(), 0, "{err}");
    clean_refusal(&dir, &err, true);
    std::fs::remove_dir_all(dir).unwrap();
    let output = Command::new(seat("bloomery-serve"))
        .args(["--model", "ds41", "--levers"])
        .env_clear()
        .env(lever.0, lever.1)
        .output()
        .unwrap();
    let err = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{err}");
    assert_eq!(err.matches("is not applied").count(), 1, "{err}");
}
