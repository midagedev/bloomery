//! `generate_hy4` — the collector of a Hy4-flash file's importance matrix, with the plan's print and a
//! greedy look at a file's text, over the load of `ppl_hy4`.
//!
//!     generate_hy4 --imatrix OUT (--text FILE | --ids FILE) [--ctx C] [--chunks N] [--save-every K] [--resume] [--steps]
//!     generate_hy4 --tokens a,b,c[;d,e,f...] [-n N] [--ctx C] [--host-only]
//!     generate_hy4 --plan [--ctx C] [--host-only]
//!
//! Defaults: N 64, C 2048. The model is `$BLOOMERY_REF_MODEL` (its first shard), planned on the one card in
//! view beside the host.
//!
//! `--imatrix` (`bloomery_gpu_gates::imatrix_walk`): FILE cut into chunks of C ids, each run from an empty
//! model by the placed prompt pass with the collector attached (`bloomery_gpu_hy4::collect`), on a plan
//! with no routed expert on the card. `--save-every K` writes the collection so far every K chunks and
//! `--resume` goes on from OUT at the chunk it names. `--steps` walks a chunk one id at a time, the other
//! path the collector is fed on: its sums and the pass's agree but for the pass's int8 activations.
//! `--ids` reads the ids themselves, whitespace apart, chat turns with their special tokens among them,
//! which a text's walk never parses. `--tokens` steps the ids as they are and then N greedy ids, or as many
//! as come before an end-of-generation id; lists apart by `;` each start from an empty model, and one line
//! each says the ids given and made. A flag the mode does not read is refused by name.

#[cfg(feature = "hy4")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("generate_hy4", cli::run())
}

#[cfg(feature = "hy4")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "hy4")]
#[path = "shared/hy4_open.rs"]
mod hy4_open;

#[cfg(feature = "hy4")]
mod cli {
    use bloomery_gpu::GpuModel;
    use bloomery_gpu_gates::{GateError, imatrix_walk, ref_model_path};
    use bloomery_gpu_hy4::{Body, collect, prompt_placed};
    use bloomery_levers::{CARD_BUDGET, CARD_EXPERTS_CAP, HOST_LOCK, HOST_POPULATE};
    use tokenizer::Tokenizer;

    use crate::hy4_open::{Ask, open};

    const NAME: &str = "generate_hy4";

    /// Each mode's flag and the flags it reads beside its own: with a value, then without one.
    const MODES: [(&str, &[&str], &[&str]); 3] = [
        (
            "--imatrix",
            &["--text", "--ids", "--ctx", "--chunks", "--save-every"],
            &["--resume", "--steps"],
        ),
        ("--tokens", &["-n", "--ctx"], &["--host-only"]),
        ("--plan", &["--ctx"], &["--host-only"]),
    ];

    fn refuse(what: impl std::fmt::Display) -> GateError {
        format!("{NAME}: {what}").into()
    }

    /// The command line: the mode's flag, its value (empty for `--plan`), and the flags it reads.
    struct Args {
        mode: &'static str,
        own: String,
        flags: Vec<(String, String)>,
    }

    impl Args {
        fn read(raw: &[String]) -> Result<Args, GateError> {
            let given: Vec<_> = MODES
                .iter()
                .filter(|(m, ..)| raw.iter().any(|a| a == m))
                .collect();
            let [&(mode, valued, switches)] = given[..] else {
                return Err(refuse("one of --imatrix OUT, --tokens IDS and --plan"));
            };
            let mut out = Args {
                mode,
                own: String::new(),
                flags: Vec::new(),
            };
            let mut words = raw.iter();
            while let Some(flag) = words.next() {
                let takes = valued.contains(&flag.as_str()) || (flag == mode && mode != "--plan");
                if !takes && flag != mode && !switches.contains(&flag.as_str()) {
                    return Err(refuse(format!("{mode} does not read {flag}")));
                }
                let value = if takes {
                    let v = words.next();
                    v.ok_or_else(|| refuse(format!("{flag} needs a value")))?
                } else {
                    ""
                };
                if out.has(flag) || (flag == mode && !out.own.is_empty()) {
                    return Err(refuse(format!("{flag} is given once")));
                }
                if flag == mode {
                    out.own = value.to_string();
                } else {
                    out.flags.push((flag.clone(), value.to_string()));
                }
            }
            Ok(out)
        }

        fn has(&self, flag: &str) -> bool {
            self.flags.iter().any(|(f, _)| f == flag)
        }

        fn text(&self, flag: &str) -> Option<&str> {
            let found = self.flags.iter().find(|(f, _)| f == flag);
            found.map(|(_, v)| v.as_str())
        }

        fn count(&self, flag: &str) -> Result<Option<usize>, GateError> {
            let Some(v) = self.text(flag) else {
                return Ok(None);
            };
            match v.parse() {
                Ok(n) if n > 0 => Ok(Some(n)),
                _ => Err(refuse(format!("{flag} {v:?} is no count of at least 1"))),
            }
        }
    }

    /// `ids`, each one of the vocabulary's `n`.
    fn in_vocab(ids: Vec<u32>, n: usize) -> Result<Vec<u32>, GateError> {
        match ids.iter().find(|&&id| id as usize >= n) {
            Some(id) => Err(refuse(format!("id {id} is past the vocabulary of {n}"))),
            None => Ok(ids),
        }
    }

    pub fn run() -> Result<(), GateError> {
        let levers =
            bloomery_levers::at_main(&[CARD_BUDGET, CARD_EXPERTS_CAP, HOST_POPULATE, HOST_LOCK])?;
        let args = Args::read(&std::env::args().skip(1).collect::<Vec<_>>())?;
        if args.mode == "--imatrix"
            && (args.text("--text").is_some() == args.text("--ids").is_some())
        {
            return Err(refuse("--imatrix reads one of --text FILE and --ids FILE"));
        }
        let path = ref_model_path()?;
        let ask = Ask {
            ctx: args.count("--ctx")?.unwrap_or(2048),
            host_only: args.mode == "--imatrix" || args.has("--host-only"),
            pass: args.mode == "--imatrix",
            plan_only: args.mode == "--plan",
        };
        let opened = open(&path, &levers, &ask)?;
        if args.mode == "--plan" {
            return Ok(());
        }
        let mut m = opened.ok_or_else(|| refuse("the open stopped at its plan"))?;
        let tok = Tokenizer::from_gguf(&path)?;
        if args.mode == "--tokens" {
            let n = args.count("-n")?.unwrap_or(64);
            for list in args.own.split(';') {
                let ids = list.split(',').map(|id| id.trim().parse());
                let ids = in_vocab(ids.collect::<Result<_, _>>()?, m.n_vocab()?)?;
                greedy(&mut m, &tok, &ids, n)?;
            }
            return Ok(());
        }
        collect::attach(&mut m)?;
        let done = if args.has("--resume") {
            imatrix_walk::resume(m.gpu(), &args.own)?
        } else {
            0
        };
        let every = args.count("--save-every")?;
        let chunks = args.count("--chunks")?;
        let steps = args.has("--steps");
        let run = |m: &mut GpuModel<Body>, chunk: &[u32]| {
            m.reset()?;
            if steps {
                for &id in chunk {
                    m.step(&[id])?;
                }
            } else {
                prompt_placed(m, chunk)?;
            }
            Ok(())
        };
        match (args.text("--text"), args.text("--ids")) {
            (Some(text), None) => {
                let (io, cut) = ((text, args.own.as_str()), (ask.ctx, chunks));
                imatrix_walk::collect(&mut m, &tok, io, cut, every, done, run)
            }
            (None, Some(file)) => {
                let ids =
                    std::fs::read_to_string(file).map_err(|e| refuse(format!("{file}: {e}")))?;
                let ids = ids.split_whitespace().map(str::parse);
                let ids = in_vocab(ids.collect::<Result<_, _>>()?, m.n_vocab()?)?;
                let cut: Vec<_> = ids.chunks_exact(ask.ctx).map(<[u32]>::to_vec).collect();
                let n = chunks.unwrap_or(cut.len());
                if n > cut.len() {
                    return Err(refuse(format!(
                        "{file} holds {} chunks, not {n}",
                        cut.len()
                    )));
                }
                let io = (&cut[..n], file, args.own.as_str());
                imatrix_walk::collect_chunks(&mut m, io, every, done, run)
            }
            _ => Err(refuse("--imatrix reads one of --text FILE and --ids FILE")),
        }
    }

    fn greedy(
        m: &mut GpuModel<Body>,
        tok: &Tokenizer,
        ids: &[u32],
        n: usize,
    ) -> Result<(), GateError> {
        m.reset()?;
        let mut out = vec![m.step(ids)?];
        while out.len() < n && !tok.eog().contains(&out[out.len() - 1]) {
            out.push(m.step(&[out[out.len() - 1]])?);
        }
        println!("given {ids:?} made {out:?}\ntext {:?}", tok.decode(&out));
        Ok(())
    }
}

#[cfg(not(feature = "hy4"))]
fn main() {
    eprintln!("generate_hy4: built without the `hy4` feature");
    std::process::exit(2);
}
