//! `bloomery-serve`: the HTTP server on the mock engine.
//!
//!   bloomery-serve [--host 127.0.0.1] [--port 8080] [--model <first.gguf>]
//!                  [--chat-template-file <path>] [--alias <name>] [--ctx-size <n>]
//!                  [--print-template] [--mock-fail-at <k>] [--mock-load-ms <ms>]
//!                  [--slot-save-path <dir>] [--no-keep-cache] [--parallel <n>] [--queue-depth <q>]
//!
//! `--model` reads `tokenizer.chat_template` and `general.name` from the GGUF
//! header only; the engine is always the mock here. The binding to the GPU
//! model is a separate, feature-gated binary (`bloomery-serve-ds41`).
//!
//! `--mock-fail-at k` makes the mock's `k`-th `next` an engine error: the crash
//! path's gate. The process then prints the crash block and exits 70.
//!
//! `--mock-load-ms ms` makes the mock's load take `ms` milliseconds: the listener is bound
//! first ([`serve::Listener::early`]) and answers 503 `loading` until the load ends, as the
//! real seats' does while they fetch and load.
//!
//! The start's events are JSON lines on stdout ([`serve::event`]): `bound` when the listener
//! is up, `ready` when requests are served, `error` before a non-zero exit, `stopped` when
//! the server ends. The exit statuses are [`serve::exit::Code`]'s; `--help` prints the usage
//! on stdout and exits 0.
//!
//! `--slot-save-path dir` enables `POST /slots/{id}?action=save|restore` on
//! files in `dir`, which must exist (the process exits 64 otherwise). With it the server also keeps its
//! cache across a restart: the orderly stop writes every slot's state and every named cache to
//! the model's restart file in `dir`, and the start reads it back before `ready`; `--no-keep-cache` turns that off.
//!
//! `--parallel n` (`-np n`) serves `n` slots, each with the whole `--ctx-size`,
//! on a mock of `n` slots; `--queue-depth q` lets at most `q` requests wait past
//! the free slots (`serve::SlotConfig`). A value the server refuses exits 64.
//!
//! The cache options are `serve::cachepolicy`'s, as on every seat: the mock keeps a prompt cache
//! over its saved states (`--cache-ram MIB`, off unset), its slots drop a cached state and an idle
//! sequence after `--cache-ttl SECONDS` ([`slots_of`]), and nothing else the other flags stand on,
//! so it refuses them by name (exit 64).

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use serve::cachepolicy::{self, CachePolicy, Has, Owns};
use serve::event::{self, Event};
use serve::exit::{self, Code};
use serve::flag::{ApiKeys, ScriptFlags};
use serve::listener::Phase;
use serve::script::ScriptFilter;
use serve::{
    FATAL_LINGER, Listener, MAX_CONNECTIONS, MockEngine, ServeError, Server, ServerConfig,
    SlotConfig,
};

const USAGE: &str = "usage: bloomery-serve [--host H] [--port P] [--model GGUF] \
                     [--chat-template-file PATH] [--alias NAME] [--ctx-size N] [--print-template] \
                     [--mock-fail-at K] [--mock-load-ms MS] [--slot-save-path DIR] [--no-keep-cache] [--parallel N] \
                     [--queue-depth Q] [--api-key KEY] [--api-key-file FNAME] \
                     [--output-lang LANG] [--output-lang-bias BIAS] [--output-lang-scope SCOPE] \
                     [--output-lang-gloss on|off] [--cache-ram MIB] [--cache-ttl SECONDS] \
                     [--kv-floor POSITIONS|off] [--kv-giveback off|reset] \
                     [--checkpoint-budget SIZE]";

/// What the mock seat attaches of the owners the cache flags stand on: a prompt cache over its
/// saved states ([`MockEngine::with_cache_ram`]), no K/V, no experts to demote (so nothing to give
/// back) and no checkpoints.
const OWNS: Owns = Owns {
    prompt_cache: Has::Yes,
    ctx_floor: Has::Missing,
    kv_giveback: Has::Na,
    checkpoint: Has::Missing,
};

/// Used when neither `--model` nor `--chat-template-file` gives one.
const FALLBACK_TEMPLATE: &str = "{{- bos_token -}}{%- for m in messages -%}<|{{ m['role'] }}|>{{ m['content'] or '' }}\n{%- endfor -%}{%- if add_generation_prompt -%}<|assistant|>{%- endif -%}";

/// What this binary starts the optional parts with: a slot save directory, and no embedding model.
const STARTS: serve::flag::Starts = serve::flag::Starts {
    side_model: &[],
    slot_save: Some("--slot-save-path"),
};

struct Args {
    host: String,
    port: u16,
    model: Option<String>,
    template_file: Option<String>,
    alias: Option<String>,
    ctx: usize,
    print_template: bool,
    fail_at: Option<usize>,
    load_ms: u64,
    slot_save_path: Option<PathBuf>,
    parallel: usize,
    queue_depth: Option<usize>,
    api_keys: ApiKeys,
    script_filter: Option<ScriptFilter>,
    cache: CachePolicy,
}

/// The arguments of the process, or `None` when the usage was asked for.
fn parse_args() -> Result<Option<Args>, String> {
    parse_from(std::env::args().skip(1))
}

/// The arguments `argv` holds, or `None` when the usage was asked for.
fn parse_from(argv: impl IntoIterator<Item = String>) -> Result<Option<Args>, String> {
    let mut a = Args {
        host: "127.0.0.1".to_owned(),
        port: 8080,
        model: None,
        template_file: None,
        alias: None,
        ctx: 4096,
        print_template: false,
        fail_at: None,
        load_ms: 0,
        slot_save_path: None,
        parallel: 1,
        queue_depth: None,
        api_keys: ApiKeys::default(),
        script_filter: None,
        cache: CachePolicy::default(),
    };
    let mut script = ScriptFlags::default();
    let mut it = argv.into_iter();
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--host" => a.host = val()?,
            "--port" => a.port = val()?.parse().map_err(|e| format!("--port: {e}"))?,
            "--model" | "-m" => a.model = Some(val()?),
            "--chat-template-file" => a.template_file = Some(val()?),
            "--alias" => a.alias = Some(val()?),
            "--ctx-size" | "-c" => {
                a.ctx = val()?.parse().map_err(|e| format!("--ctx-size: {e}"))?
            }
            "--print-template" => a.print_template = true,
            "--mock-fail-at" => {
                a.fail_at = Some(val()?.parse().map_err(|e| format!("--mock-fail-at: {e}"))?)
            }
            "--mock-load-ms" => {
                a.load_ms = val()?.parse().map_err(|e| format!("--mock-load-ms: {e}"))?
            }
            "--slot-save-path" => a.slot_save_path = Some(PathBuf::from(val()?)),
            serve::flag::NO_KEEP_CACHE => {
                a.cache.take_keep(&flag);
            }
            "--parallel" | "-np" => {
                a.parallel = val()?.parse().map_err(|e| format!("--parallel: {e}"))?
            }
            "--queue-depth" => {
                a.queue_depth = Some(val()?.parse().map_err(|e| format!("--queue-depth: {e}"))?)
            }
            f if serve::flag::KEYS.contains(&f) => a.api_keys.add(f, &val()?)?,
            f if serve::flag::SCRIPT.contains(&f) => script.add(f, &val()?)?,
            f if serve::flag::CACHE.contains(&f) => a.cache.add(f, &val()?)?,
            "--help" | "-h" => return Ok(None),
            other => return Err(format!("unknown flag {other}")),
        }
    }
    a.script_filter = script.finish()?;
    a.cache.refuse("mock", OWNS)?;
    a.cache.hold_keep(a.slot_save_path.is_some())?;
    Ok(Some(a))
}

/// The slots of a start: `--parallel`, `--queue-depth` and the cache options' expiry
/// (`--cache-ttl`, [`CachePolicy::ttl`]).
fn slots_of(args: &Args) -> SlotConfig {
    SlotConfig {
        parallel: args.parallel,
        queue_depth: args.queue_depth,
        cache_ttl: args.cache.ttl(),
        ..SlotConfig::default()
    }
}

/// The mock engine of a start: failing at `fail_at` when asked, and with the prompt cache
/// `cache` budgets (off unset, as the engine's own default).
fn engine_of(ctx: usize, fail_at: Option<usize>, cache: &CachePolicy) -> MockEngine {
    let engine = match fail_at {
        Some(k) => MockEngine::failing_at(ctx, k),
        None => MockEngine::new(ctx),
    };
    match cache.ram {
        Some(bytes) => engine.with_cache_ram(bytes),
        None => engine,
    }
}

/// Ends the start that `e` refused: its stderr line, its `error` event, its status.
fn refused(e: &ServeError) -> ExitCode {
    eprintln!("{e}");
    let code = Code::of(e);
    let next: &[&[&str]] = if code == Code::PortInUse {
        &[&["--port", "0"]]
    } else if code == Code::Usage {
        &[&["--help"]]
    } else {
        &[]
    };
    exit::refused(code, &e.to_string(), next)
}

fn main() -> ExitCode {
    event::enable();
    let args = match parse_args() {
        Ok(Some(a)) => a,
        Ok(None) => {
            print!(
                "{USAGE}\n{}{}\n  this mock keeps a prompt cache and its slots' sequences only: it refuses \
                 --kv-floor and --checkpoint-budget by name\n",
                cachepolicy::help(),
                serve::flag::NO_KEEP_CACHE_HELP
            );
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("{e}");
            return exit::refused(Code::Usage, &e, &[&["--help"]]);
        }
    };
    let mut template = FALLBACK_TEMPLATE.to_owned();
    let mut alias = "mock".to_owned();
    if let Some(path) = &args.model {
        let inv = match gguf::inventory_of(path) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("{path}: {e}");
                return exit::refused(Code::NoModel, &format!("{path}: {e}"), &[]);
            }
        };
        match inv
            .value("tokenizer.chat_template")
            .and_then(|v| v.as_str())
        {
            Some(t) => template = t.to_owned(),
            None => eprintln!("{path}: no tokenizer.chat_template; using the fallback template"),
        }
        if let Some(n) = inv.value("general.name").and_then(|v| v.as_str()) {
            alias = n.to_owned();
        }
    }
    if let Some(path) = &args.template_file {
        match std::fs::read_to_string(path) {
            Ok(t) => template = t,
            Err(e) => {
                eprintln!("{path}: {e}");
                return exit::refused(Code::NoModel, &format!("{path}: {e}"), &[]);
            }
        }
    }
    if args.print_template {
        print!("{template}");
        return ExitCode::SUCCESS;
    }
    let slots = slots_of(&args);
    let config = ServerConfig {
        model_alias: args.alias.unwrap_or(alias),
        model_path: args.model.clone().unwrap_or_else(|| "mock".to_owned()),
        chat_template: template,
        chat_preparation: None,
        sampler: None,
        fatal_linger: FATAL_LINGER,
        slot_save_path: args.slot_save_path,
        api_keys: args.api_keys,
    };
    // The listener comes first, so a port that is taken is found before the load and a client sees
    // the start at once.
    let listener = match Listener::early((args.host.as_str(), args.port)) {
        Ok(l) => l,
        Err(e) => return refused(&ServeError::Io(e)),
    };
    listener.progress().take_shutdown(config.api_keys.clone());
    listener.progress().phase(Phase::Load);
    event::emit(&Event::Bound {
        url: &event::url(listener.local_addr()),
    });
    std::thread::sleep(Duration::from_millis(args.load_ms));
    let engine = engine_of(args.ctx, args.fail_at, &args.cache);
    // --parallel 0, or past the connection limit, is the server's refusal,
    // which it makes before it asks the engine's slots.
    let mock_slots = if (1..=MAX_CONNECTIONS).contains(&args.parallel) {
        args.parallel
    } else {
        1
    };
    let engine = engine.with_slots(mock_slots);
    let server = match Server::bind_listener(listener, Box::new(engine), config, slots) {
        Ok(s) => {
            let s = s.with_starts(STARTS).with_cache_keep(args.cache.keeps());
            match args.script_filter {
                Some(f) => s.with_script_filter(f),
                None => s,
            }
        }
        Err(e) => return refused(&e),
    };
    match server.local_addr() {
        Ok(addr) => eprintln!("bloomery-serve: mock engine, listening on http://{addr}"),
        Err(e) => eprintln!("bloomery-serve: {e}"),
    }
    let e = server.run();
    eprintln!("bloomery-serve: {e}");
    let code = Code::of(&e);
    exit::refused(code, &e.to_string(), &[])
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use serve::Engine;

    use super::{Args, engine_of, parse_from};

    fn parsed(args: &[&str]) -> Result<Args, String> {
        parse_from(args.iter().map(|a| (*a).to_owned())).map(|a| a.expect("no usage asked"))
    }

    /// The usage names the five cache flags, and `--help` prints their one-line usage under it.
    /// Mutant: a flag left out of the usage line.
    #[test]
    fn the_usage_lists_the_five_cache_flags() {
        for flag in serve::flag::CACHE {
            assert!(super::USAGE.contains(flag), "{flag} is in the usage line");
            assert!(
                serve::cachepolicy::help().contains(flag),
                "{flag} has its line"
            );
        }
    }

    /// `--no-keep-cache` takes no value, turns the keep off, is in the usage line and the `--help` text, and
    /// is refused by name with no folder, where it would turn off nothing. Mutants: the flag taking the next
    /// argument as its value, a start without it keeping off, a refusal skipped.
    #[test]
    fn no_keep_cache_turns_the_keep_off() {
        assert!(
            parsed(&["--slot-save-path", "d"]).unwrap().cache.keeps(),
            "on by default"
        );
        let a = parsed(&["--slot-save-path", "d", "--no-keep-cache", "--port", "0"]).unwrap();
        assert!(
            !a.cache.keeps(),
            "the flag turns it off and leaves the next flag alone"
        );
        let Err(e) = parsed(&["--no-keep-cache"]) else {
            panic!("a flag that turns off nothing is refused");
        };
        assert!(
            e.contains("--no-keep-cache") && e.contains("--slot-save-path"),
            "{e}"
        );
        assert!(
            super::USAGE.contains(serve::flag::NO_KEEP_CACHE),
            "in the usage line"
        );
        assert!(serve::flag::NO_KEEP_CACHE_HELP.contains(serve::flag::NO_KEEP_CACHE));
    }

    /// The mock takes the cache flags from the one owner: `--cache-ram` is its prompt cache's
    /// budget in bytes, a start with none of the five is the default policy, and a flag the mock
    /// stands on nothing for is refused by name with the seat's words. Mutants: `--cache-ram`
    /// dropped on the way to the engine, a refusal skipped, the default changed.
    #[test]
    fn the_mock_takes_the_cache_flags_from_the_one_owner() {
        assert!(parsed(&["--port", "0"]).unwrap().cache.is_default());
        let a = parsed(&["--cache-ram", "64", "--cache-ram", "128"]).unwrap();
        assert_eq!(
            a.cache.ram,
            Some(128 << 20),
            "the later flag, as llama-server's"
        );
        assert_eq!(engine_of(a.ctx, a.fail_at, &a.cache).cache_ram(), 128 << 20);
        let none = parsed(&[]).unwrap();
        let engine = engine_of(none.ctx, none.fail_at, &none.cache);
        assert_eq!(engine.cache_ram(), 0, "off unset");
        let off = parsed(&["--cache-ram", "0"]).unwrap();
        assert_eq!(engine_of(off.ctx, off.fail_at, &off.cache).cache_ram(), 0);
        assert_eq!(
            parsed(&["--kv-floor", "8192"]).err(),
            Some(
                "--kv-floor: the mock seat runs no ctx_floor (docs/support.tsv: ctx_floor missing)"
                    .to_owned()
            )
        );
        assert_eq!(
            parsed(&["--checkpoint-budget", "1G"]).err(),
            Some("--checkpoint-budget: the mock seat runs no checkpoint (docs/support.tsv: checkpoint missing)".to_owned())
        );
        // `--cache-ttl` reaches the slots as given, 0 and none are never. Mutants: `slots_of`
        // dropping it, the TTL's refusal restored.
        assert_eq!(
            super::slots_of(&parsed(&["--cache-ttl", "60"]).unwrap()).cache_ttl,
            Some(Duration::from_secs(60))
        );
        assert_eq!(
            super::slots_of(&parsed(&["--cache-ttl", "60", "--cache-ttl", "5"]).unwrap()).cache_ttl,
            Some(Duration::from_secs(5)),
            "the later flag"
        );
        assert_eq!(super::slots_of(&parsed(&[]).unwrap()).cache_ttl, None);
        assert_eq!(
            super::slots_of(&parsed(&["--cache-ttl", "0"]).unwrap()).cache_ttl,
            None
        );
        assert_eq!(
            parsed(&["--kv-giveback", "reset"]).err(),
            Some(
                "--kv-giveback: the mock seat runs no giveback (docs/support.tsv: giveback na)"
                    .to_owned()
            )
        );
        assert_eq!(
            parsed(&["--cache-ram"]).err(),
            Some("--cache-ram needs a value".to_owned())
        );
        assert!(
            parsed(&["--cache-ram", "x"])
                .err()
                .is_some_and(|e| e.starts_with("--cache-ram \"x\":"))
        );
        // What the mock does without the flag is no refusal.
        assert!(parsed(&["--cache-ttl", "0", "--kv-giveback", "off"]).is_ok());
    }
}
