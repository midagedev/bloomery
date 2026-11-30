//! The command line of `bloomery-serve-metal`: the agent contract's flags (`--recommend`,
//! `--dry-run`, `--json`, `--help`, `--version`, `--model NAME[:VARIANT]`), taken out first
//! ([`take_agent`]), and the server's own ([`parse`]), which a model file or repo, an address, a
//! context, a template, an alias, keys and a draft make up. A flag the server cannot honour, among
//! them the CUDA server's placement flags, is refused by name with the status 64.

use std::path::PathBuf;

use hf::source::Source;
use runtime::width::Mode as WidthMode;
use serve::exit::Code;
use serve::flag::{self, ApiKeys};
use serve::vocab::TemplateFile;

use super::NAME;
use super::refuse::Refusal;
use crate::model_arg;

/// What the usage line says; `--help` prints it on stdout.
pub const USAGE: &str = "\
usage: bloomery-serve-metal [--model NAME[:VARIANT] | -m PATH | --model-file PATH | --hf REPO[@REV][:QUANT]]
                            [--recommend] [--dry-run] [--json] [--host H] [--port P] [--ctx C]
                            [--chat-template-file PATH] [--alias NAME] [--queue-depth Q]
                            [--api-key KEY] [--api-key-file F]
                            [--draft lookup | --draft mtp --mtp SIDECAR] | --version
  --model NAME[:VARIANT]    a model this server starts by name (the rows of docs/mac.md); the best row that
                            fits this Mac's memory, or the named one
  --recommend [--json]      what this Mac serves, with the reason a row is rejected, then stop
  --dry-run [--json]        the pick of --model NAME and what a start would run, downloads nothing, then stop
  -m PATH                   a GGUF file (its first shard) or a checkpoint folder; --hf REPO is fetched into the cache
  --draft lookup            serves the n-gram lookup draft (no sidecar), two rows a pass
  --draft mtp --mtp SIDECAR serves the MTP draft layer of the sidecar's folder, two rows a pass
  --ctx (--ctx-size, -c) defaults to the smaller of 32768 and the file's context_length,
  cut to the largest that fits the device's free bytes
  --place, --parallel and -ngl are refused: the model sits in this Mac's unified memory, in one slot";

/// The first line of a bare start and of `--help`: what an agent runs to learn what this Mac
/// serves, and how it starts one.
pub const LEAD: &str = "bloomery-serve-metal: run `bloomery-serve-metal --recommend --json` to see what this \
Mac can serve, then `bloomery-serve-metal --model NAME` to start it (docs/agents.md)";

/// The model's path flags; `--hf` is the repo's and `--model` a catalog name.
const PATH_FLAGS: &[&str] = &["-m", "--model-file"];

/// The CUDA server's flags this server cannot honour, each with the reason it is refused.
const REFUSED: &[(&[&str], &str)] = &[
    (
        &["--place"],
        "this server has no placement: the model sits in this Mac's unified memory",
    ),
    (
        &["--parallel", "-np"],
        "this server serves one slot: the session is one sequence",
    ),
    (
        &["-ngl", "--n-gpu-layers", "--gpu-layers"],
        "this server runs every layer on this Mac's GPU",
    ),
];

/// The flags that take a value, so that a value is never read as a flag.
const VALUE_FLAGS: &[&str] = &[
    "--model",
    "-m",
    "--model-file",
    "--hf",
    "--host",
    "--port",
    "--ctx",
    "--ctx-size",
    "-c",
    TemplateFile::FLAG,
    "--alias",
    "--queue-depth",
    "--api-key",
    "--api-key-file",
    "--draft",
    "--mtp",
];

/// The flags of the agent contract, taken out before the server's own are parsed.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Agent {
    /// `--json`: the result as one JSON document on stdout.
    pub json: bool,
    /// `--dry-run`: the pick of a start by name, then stop before any download.
    pub dry_run: bool,
    /// `--recommend`: the pick for every model, then stop.
    pub recommend: bool,
    /// `--help` or `-h`.
    pub help: bool,
    /// `--version`.
    pub version: bool,
    /// `--model V`: a catalog model's name, as given.
    pub model: Option<String>,
}

/// `args` with the agent contract's flags taken out, and what they said. `--model` with no value,
/// or given twice, is refused by name.
pub fn take_agent(args: &[String]) -> Result<(Agent, Vec<String>), Refusal> {
    let mut agent = Agent::default();
    let mut rest = Vec::with_capacity(args.len());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--json" => agent.json = true,
            "--dry-run" => agent.dry_run = true,
            "--recommend" => agent.recommend = true,
            "--help" | "-h" => agent.help = true,
            "--version" => agent.version = true,
            "--model" => {
                let value = it.next().ok_or_else(|| {
                    Refusal::new(
                        Code::Usage,
                        "--model needs a value: a model's name, as --recommend --json lists them",
                    )
                    .offering(&["--recommend", "--json"])
                })?;
                if let Some(first) = &agent.model {
                    return Err(Refusal::new(
                        Code::Usage,
                        format!("the model is named twice: --model {first} and --model {value}"),
                    ));
                }
                agent.model = Some(value.clone());
            }
            flag if VALUE_FLAGS.contains(&flag) || refused(flag).is_some() => {
                rest.push(a.clone());
                rest.extend(it.next().cloned());
            }
            _ => rest.push(a.clone()),
        }
    }
    Ok((agent, rest))
}

/// Why this server refuses `flag`, when it is one it knows it cannot honour.
fn refused(flag: &str) -> Option<&'static str> {
    REFUSED
        .iter()
        .find(|(flags, _)| flags.contains(&flag))
        .map(|(_, why)| *why)
}

/// The draft the server runs beside the session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Draft {
    /// `--draft mtp --mtp SIDECAR`: the sidecar's draft layer.
    Mtp,
    /// `--draft lookup`: the context's n-grams.
    Lookup,
}

/// The server's own flags.
#[derive(Debug)]
pub struct Args {
    /// `-m`, `--model-file` or `--hf`; `None` when the command line names none, which a start by
    /// name fills with its pick.
    pub model: Option<Source>,
    pub host: String,
    pub port: u16,
    pub ctx: Option<usize>,
    pub template_file: TemplateFile,
    pub alias: Option<String>,
    pub queue_depth: Option<usize>,
    pub api_keys: ApiKeys,
    /// `--draft`: which draft the server runs beside the session.
    pub draft: Option<Draft>,
    /// `--mtp`: the sidecar of `--draft mtp`.
    pub mtp: Option<PathBuf>,
    /// `BLOOMERY_MTP_WIDTH`: how many of a proposal's ids a pass verifies.
    pub width: WidthMode,
    /// `BLOOMERY_METAL_MX8`: the layout an Inkling 2 file's MXFP8 coda stacks load in; `None`
    /// unset (the quads).
    pub mx8: Option<&'static str>,
}

fn usage(message: impl Into<String>) -> Refusal {
    Refusal::new(Code::Usage, message)
}

/// A `BLOOMERY_*` value the server refuses: the class of a lever, not of a flag.
fn lever(message: impl Into<String>) -> Refusal {
    Refusal::new(Code::Lever, message)
}

/// The server's flags in `args` (the agent contract's are out), with `width` the value of
/// `BLOOMERY_MTP_WIDTH`. A flag or a value the server refuses is a usage refusal naming it.
pub fn parse(width: Option<&str>, args: &[String]) -> Result<Args, Refusal> {
    let mut model = Vec::new();
    let mut a = Args {
        model: None,
        host: "127.0.0.1".to_owned(),
        port: 8080,
        ctx: None,
        template_file: TemplateFile::default(),
        alias: None,
        queue_depth: None,
        api_keys: ApiKeys::default(),
        draft: None,
        mtp: None,
        width: WidthMode::Cost,
        mx8: None,
    };
    let mut it = args.iter();
    while let Some(f) = it.next() {
        let mut val = || {
            it.next()
                .cloned()
                .ok_or_else(|| usage(format!("{f} needs a value")))
        };
        match f.as_str() {
            "-m" | "--model-file" | "--hf" => model.push((f.clone(), val()?)),
            "--host" => a.host = val()?,
            "--port" => a.port = flag::number(f, &val()?).map_err(usage)?,
            c if flag::CTX.contains(&c) => a.ctx = Some(flag::number(f, &val()?).map_err(usage)?),
            TemplateFile::FLAG => a.template_file.set(&val()?),
            "--alias" => a.alias = Some(val()?),
            "--queue-depth" => a.queue_depth = Some(flag::number(f, &val()?).map_err(usage)?),
            k if flag::KEYS.contains(&k) => a.api_keys.add(f, &val()?).map_err(usage)?,
            "--draft" => match val()?.as_str() {
                "mtp" => a.draft = Some(Draft::Mtp),
                "lookup" => a.draft = Some(Draft::Lookup),
                other => return Err(usage(format!("--draft {other}: lookup or mtp"))),
            },
            "--mtp" => a.mtp = Some(val()?.into()),
            other => {
                return Err(match refused(other) {
                    Some(why) => usage(format!("{other}: {why}")),
                    None => usage(format!("unknown flag {other}")),
                });
            }
        }
    }
    if !model.is_empty() {
        a.model = Some(
            model_arg::named(&model, PATH_FLAGS, None, "-m PATH or --hf REPO").map_err(usage)?,
        );
    }
    match (a.draft, &a.mtp) {
        (Some(Draft::Mtp), None) => {
            return Err(usage(
                "--draft mtp: the draft layer is the sidecar's; give --mtp SIDECAR",
            ));
        }
        (None, Some(_)) => {
            return Err(usage(
                "--mtp: the server drafts with the sidecar only under --draft mtp",
            ));
        }
        (Some(Draft::Lookup), Some(_)) => {
            return Err(usage(
                "--draft lookup: the lookup has no sidecar; --mtp goes with --draft mtp",
            ));
        }
        _ => {}
    }
    if let Some(w) = width
        && a.draft.is_none()
    {
        return Err(lever(format!(
            "{}={w}: it picks the width a drafted window verifies; give --draft lookup or mtp",
            bloomery_levers::MTP_WIDTH
        )));
    }
    a.width = WidthMode::of(width)
        .map_err(|_| lever(format!("{}: cost or fixed", bloomery_levers::MTP_WIDTH)))?;
    Ok(a)
}

/// The files the flags name, which a start reads whatever model it runs: the template and the MTP
/// sidecar. A file that is not there is `no-model`, said before anything is picked or fetched, so
/// that a dry run and a start end alike.
///
/// # Errors
/// The first flag whose file cannot be read, as `no-model`.
pub fn check_files(a: &Args) -> Result<(), Refusal> {
    a.template_file
        .check()
        .map_err(|e| Refusal::new(Code::NoModel, e))?;
    if let Some(path) = &a.mtp
        && !path.exists()
    {
        return Err(Refusal::new(
            Code::NoModel,
            format!("--mtp {}: no such file or folder", path.display()),
        ));
    }
    Ok(())
}

/// The refusal of a start that names no model.
#[must_use]
pub fn no_model() -> Refusal {
    Refusal::new(
        Code::NoModel,
        format!(
            "no model named: give --model NAME, -m PATH or --hf REPO; the models {NAME} starts by \
             name: {}",
            super::pick::models()
                .iter()
                .map(|m| m.name)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    )
    .offering(&["--recommend", "--json"])
}

/// What a bare start and `--help` print after the lead and the usage: one line a model, with its
/// variants.
#[must_use]
pub fn models_text() -> String {
    let mut out = String::from(
        "models (--model NAME[:VARIANT]; the first verified variant that fits is the pick)",
    );
    for model in super::pick::models() {
        let variants: Vec<&str> = model.rows.iter().map(|r| r.variant).collect();
        out.push_str(&format!("\n  {}  [{}]", model.name, variants.join(", ")));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    fn parsed(s: &str) -> Result<Args, Refusal> {
        parse(None, &line(s))
    }

    /// The agent flags come out of the command line wherever they stand and the rest keeps its
    /// order; a value that looks like a flag stays a value. Mutant: a scan that reads `--alias
    /// --json` as the flag.
    #[test]
    fn the_agent_flags_come_out_of_the_arguments() {
        let (agent, rest) = take_agent(&line(
            "--port 0 --model qwen3:Q4_K_M --json --dry-run --alias --recommend --ctx 4096",
        ))
        .expect("taken");
        assert_eq!(
            agent,
            Agent {
                json: true,
                dry_run: true,
                recommend: false,
                help: false,
                version: false,
                model: Some("qwen3:Q4_K_M".to_owned()),
            }
        );
        assert_eq!(rest, line("--port 0 --alias --recommend --ctx 4096"));
        let (agent, rest) = take_agent(&line("-h --version")).expect("taken");
        assert!(agent.help && agent.version && rest.is_empty());
    }

    /// `--model` with no value, or twice, is a usage refusal naming it.
    #[test]
    fn a_model_flag_without_a_value_or_twice_is_refused() {
        let e = take_agent(&line("--model")).unwrap_err();
        assert_eq!(e.code, Code::Usage);
        assert!(
            e.message.starts_with("--model needs a value"),
            "{}",
            e.message
        );
        let e = take_agent(&line("--model a --model b")).unwrap_err();
        assert!(e.message.contains("named twice"), "{}", e.message);
    }

    /// The CUDA server's placement flags are refused by name with their reason, whatever follows
    /// them, and so is any flag the server does not know; each is a usage refusal. Mutant: a
    /// parser that skips `-np` and its value.
    #[test]
    fn the_flags_this_server_cannot_honour_are_refused_by_name() {
        for (flags, why) in [
            ("--place a", "unified memory"),
            ("--parallel 2", "one slot"),
            ("-np 2", "one slot"),
            ("-ngl 99", "every layer"),
            ("--n-gpu-layers 99", "every layer"),
        ] {
            let e = parsed(&format!("--hf o/r {flags}")).unwrap_err();
            assert_eq!(e.code, Code::Usage, "{flags}");
            let flag = flags.split_whitespace().next().expect("a flag");
            assert!(e.message.starts_with(&format!("{flag}: ")), "{}", e.message);
            assert!(e.message.contains(why), "{}", e.message);
        }
        let e = parsed("--hf o/r --embd-model x").unwrap_err();
        assert_eq!(e.message, "unknown flag --embd-model");
    }

    /// The model flags: `-m`, `--model-file` and `--hf` name the model once, none leaves it to a
    /// start by name, and `--model` is not a path flag any more.
    #[test]
    fn the_model_is_named_once_or_left_to_a_pick() {
        assert!(parsed("--port 0").expect("no model flag").model.is_none());
        let a = parsed("--model-file /x/folder").expect("a path");
        assert_eq!(a.model, Some(Source::File("/x/folder".to_owned())));
        let e = parsed("-m /x --hf o/r").unwrap_err();
        assert!(e.message.contains("named twice"), "{}", e.message);
        let e = parsed("--model /x/folder").unwrap_err();
        assert_eq!(e.message, "unknown flag --model");
    }

    /// The draft flags go together or are refused by name; `BLOOMERY_MTP_WIDTH` beside no draft
    /// is refused too.
    #[test]
    fn the_draft_flags_are_checked_together() {
        assert!(
            parsed("-m /x --draft mtp")
                .unwrap_err()
                .message
                .contains("--mtp SIDECAR")
        );
        assert!(
            parsed("-m /x --mtp /s")
                .unwrap_err()
                .message
                .contains("--draft mtp")
        );
        assert!(parsed("-m /x --draft lookup --mtp /s").is_err());
        assert!(
            parsed("-m /x --draft spark")
                .unwrap_err()
                .message
                .contains("lookup or mtp")
        );
        let e = parse(Some("fixed"), &line("-m /x")).unwrap_err();
        assert!(
            e.message.contains("BLOOMERY_MTP_WIDTH=fixed"),
            "{}",
            e.message
        );
        assert_eq!(e.code, Code::Lever, "a BLOOMERY_* value is a lever's class");
        let bad = parse(Some("sideways"), &line("-m /x --draft lookup")).unwrap_err();
        assert_eq!(bad.code, Code::Lever, "{}", bad.message);
        assert!(parse(Some("fixed"), &line("-m /x --draft lookup")).is_ok());
    }

    /// A file a flag names that is not there is `no-model` before anything is picked: the
    /// template, and the sidecar of `--draft mtp`. Mutant: a `check_files` that returns `Ok`.
    #[test]
    fn a_flag_that_names_a_missing_file_is_no_model() {
        let dir = std::env::temp_dir().join(format!("bloomery-flags-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch dir");
        let there = dir.join("t.jinja");
        std::fs::write(&there, "{{ x }}").expect("a template");
        let gone = dir.join("gone");
        let ok = format!("-m /x --chat-template-file {}", there.display());
        assert!(check_files(&parsed(&ok).expect("parses")).is_ok());
        let no_template = format!("-m /x --chat-template-file {}", gone.display());
        let e = check_files(&parsed(&no_template).expect("parses")).unwrap_err();
        assert_eq!(e.code, Code::NoModel);
        assert!(e.message.contains("--chat-template-file"), "{}", e.message);
        let no_sidecar = format!("-m /x --draft mtp --mtp {}", gone.display());
        let e = check_files(&parsed(&no_sidecar).expect("parses")).unwrap_err();
        assert_eq!(e.code, Code::NoModel);
        assert!(e.message.contains("--mtp"), "{}", e.message);
        let sidecar = format!("-m /x --draft mtp --mtp {}", dir.display());
        assert!(check_files(&parsed(&sidecar).expect("parses")).is_ok());
        std::fs::remove_dir_all(dir).expect("cleaned");
    }

    /// The text a bare start prints names every model the rows hold.
    #[test]
    fn the_models_text_lists_every_model_with_its_variants() {
        let text = models_text();
        for model in super::super::pick::models() {
            assert!(text.contains(model.name), "{text}");
        }
        assert!(
            text.contains("qwen3.6-35b-a3b  [mlx-4bit, Q4_K_M, UD-Q4_K_XL]"),
            "{text}"
        );
    }
}
