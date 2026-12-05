//! `generate_ergo` — Amazon Ergo's greedy CLI over the Ergo body (`crates/gpu-ergo`): a prompt of
//! ids through the batched prompt pass (`bloomery_gpu_ergo::pass`: units of up to 512 ids, each
//! unit through every layer at once) or fed one step each, then `-n` greedy tokens, on the
//! placement plan of the card in view.
//!
//!     generate_ergo --gguf PATH [--ids FILE | --set SET] [-n N] [--ctx C] [--room given|read] [--plan]
//!                   [--host-only] [--dump DIR] [--overlay PATCH[@STEM:LO-HI,...]]...
//!     generate_ergo --gguf PATH --imatrix OUT --text FILE [--ctx C] [--chunks N] [--save-every K]
//!                   [--resume] [--room given|read] [--plan]
//!
//! Defaults: `-n 32`, `--ctx 2048`, `--room given`. `--ids FILE` reads whitespace-separated token ids;
//! `--set SET` reads the prompt of a frozen set (`ref_ergo_a`..`e`, `refset::arch::ergo`). The file is
//! planned on the one card in view (`tools/gpu-gate.sh` puts it there) beside the host: `--room given`
//! at the workstation's plan room (no reading of the box), `--room read` at the host bytes this box
//! has available (`workstation::host_available_read`), the room a file larger than the host needs:
//! the routed experts the room cannot hold go to the NVMe tier. `--plan` prints the plan's records
//! and the host and NVMe lines and ends before the load: it reads the shards' headers only.
//!
//! The prompt's feed is `BLOOMERY_PREFILL`'s (`bloomery_gpu_ergo::PrefillMode`): unset or `batch`,
//! the prompt pass, whose bytes the plan keeps as its prompt reserve and the load makes
//! (`attach_pass`); `steps`, one step an id. The `plan` line's `prompt_reserve=` and `prefill=`
//! and the `load` line's `prefill=` say which. `--dump` and `--imatrix` step by what they are — a
//! dump writes each prompt id's step rows, a collecting walk feeds steps — so they plan and load
//! no pass, whatever the lever says (`prefill=steps`).
//!
//! The lines on stdout: `load` (the resident bytes, the context, the card experts a layer, the
//! prompt's feed, seconds, the process's major and minor page faults over the load), `walls` (the
//! prompt's steps and ids and seconds, the generated steps' first, mean and largest seconds, the
//! faults over the steps), `tier` (the NVMe tier's slots a layer, misses, fills and their bytes,
//! evictions, on a load that built one), `tokens` (the greedy ids) and `text` (those ids as the
//! file's tokenizer decodes them, special tokens rendered). Each generated token's id and step
//! seconds go to stderr as it lands, after the plan's records. The walls are a development print,
//! not a measurement.
//!
//! `--host-only` plans no routed expert on the card (the load's floor card budget, as `--imatrix`
//! plans): every pick runs on the host tier (and its NVMe tier), so two files of one model compare on
//! one path. `--dump DIR` arms the taps and writes, after every step the CLI runs (each prompt id,
//! then each generated one), the step's rows into DIR as raw little-endian arrays a step after
//! another: `logits.f32` (the vocabulary), `taps.f32` (each layer's output), `ffn_in.f32` and
//! `ffn_out.f32` (each layer's feed-forward input and output), `normed.f32`, `host.f32`, `card.f32`
//! and `shared.f32` (a routed layer's normed row, host sum, card sum and shared row; zeros on a
//! dense layer), `ids.u32` and `weights.f32` (the picks and their weights, `n_used` a layer),
//! `probs.f32` and `rlogits.f32` (the router's scores and logits, `n_expert` a layer), and last
//! `dump.json` (the file, the ids fed, the steps written and the widths). The steps run eager (the
//! taps' mode), the prompt's too whatever `BLOOMERY_PREFILL` says (a dump loads no pass); the
//! walls of a dumping run are no measurement. `tools/ref/gguf-pair.py` reads it.
//!
//! `--overlay PATCH` lays the tensors of another set of the same model (its first shard) over the
//! file's (`gguf::Split::overlay_tensors`: same names and dims, any type), every tensor of PATCH or,
//! after `@`, the block tensors of the stems named over their layer ranges (`ffn_up_exps.weight:32-63`,
//! comma-separated); repeatable, applied in order. A lab's mix of two quantizations read without
//! writing a whole set: the plan and the load see the mix. A line `overlay` names what each took.
//!
//! `--imatrix OUT` collects instead of generating: the importance matrix of `--text FILE` off this
//! engine's own steps, as `llama-imatrix` records it (`bloomery_gpu_gates::imatrix_walk`: the text
//! cut into chunks of `--ctx` ids, each run from an empty model, the collector attached
//! (`bloomery_gpu_ergo::collect`)). The routed up and down stacks are what it collects — every
//! other matrix of the file keeps the type it has — so the load holds no routed expert on the
//! card (the plan's floor budget) and no prompt pass, and every pick runs on the host tier.
//! `--save-every K` writes the collection so far every K chunks and `--resume` continues that
//! file at the chunk it names.
//! A step line goes to stderr every [`PROGRESS_EVERY`] steps (the wall so far, the rate and the
//! chunk's projected wall); stdout keeps the walk's `imatrix` lines.
//!
//! A flag a run would not read is refused by name before anything is opened, never ignored
//! (`cli::combinations`): under `--imatrix` (a walk of `--text` that generates nothing) the prompt flags
//! `--ids`, `--set` and `-n`, `--dump` (nothing is generated to dump) and `--host-only` (a collecting
//! load holds no routed expert on the card already); `--dump` under `--plan`, which ends before the
//! load; and the walk's own `--text`, `--chunks`, `--save-every` and `--resume` without `--imatrix`.
//! `--overlay` and `--room` are read by every mode; an overlay that takes no tensor is refused by
//! `gguf::Split::overlay_tensors`.

#[cfg(feature = "ergo")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("generate_ergo", cli::run())
}

#[cfg(feature = "ergo")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "ergo")]
mod cli {
    use crate::gate_card;
    use bloomery_gpu::model::ChainBody;
    use bloomery_gpu_ergo::{
        ErgoBody, PASS_ROWS, PrefillMode, attach_pass, prefill_inputs, prefill_mode,
    };
    use bloomery_gpu_gates::host_stats::faults;
    use bloomery_gpu_gates::imatrix_walk;
    use bloomery_gpu_gates::{GateError, RefManifest, data_dir, need, record};
    use gguf::Split;
    use model::arch::ergo::place::{PlaceError, plan_inputs};
    use model::placement::workstation::{self, HostRead, PLAN_ROOM};
    use model::placement::{PlacementError, PlanLevers};
    use refset::arch::ergo::LCPP;
    use refset::arch::prompt_tables;

    /// Every flag this CLI reads; any other argument is refused by name, never ignored.
    const KNOWN: [&str; 15] = [
        "--overlay",
        "--host-only",
        "--dump",
        "--gguf",
        "--ids",
        "--set",
        "-n",
        "--ctx",
        "--room",
        "--plan",
        "--imatrix",
        "--text",
        "--chunks",
        "--save-every",
        "--resume",
    ];

    /// The flags that take no value.
    const SWITCHES: [&str; 3] = ["--plan", "--resume", "--host-only"];

    /// A collecting walk's step line comes every this many steps of a chunk.
    const PROGRESS_EVERY: usize = 128;

    /// The argument after flag `name`: `None` when the flag is absent, an error when it is last.
    fn flag(args: &[String], name: &str) -> Result<Option<String>, GateError> {
        args.iter()
            .position(|a| a == name)
            .map(|i| {
                args.get(i + 1)
                    .cloned()
                    .ok_or_else(|| GateError::from(format!("generate_ergo: {name} needs a value")))
            })
            .transpose()
    }

    /// The collecting walk of `--imatrix` (module doc): the model opened on the plan (no prompt
    /// pass: `prefill` is `steps`), the collector attached, `--resume`'s seed, and the shared walk
    /// over `--text` with the steps of each chunk, a progress line to stderr every
    /// [`PROGRESS_EVERY`] steps.
    fn collect(
        args: &[String],
        (split, plan, inputs, host): (
            Split,
            &model::placement::Plan<'_>,
            &model::arch::ergo::place::PlanInputs,
            bloomery_levers::HostCfg,
        ),
        ((out, ctx), prefill): ((&str, usize), PrefillMode),
    ) -> Result<(), GateError> {
        let text = flag(args, "--text")?.ok_or("generate_ergo: --imatrix needs --text FILE")?;
        let chunks: Option<usize> = flag(args, "--chunks")?.map(|s| s.parse()).transpose()?;
        let save_every: Option<usize> =
            flag(args, "--save-every")?.map(|s| s.parse()).transpose()?;
        if save_every.is_some_and(|k| k == 0) {
            return Err("generate_ergo: --save-every is at least 1".into());
        }
        let resume = args.iter().any(|a| a == "--resume");
        let shard = split
            .shard_path(0)
            .ok_or("generate_ergo: the split names no first shard")?
            .to_path_buf();
        let tok = tokenizer::Tokenizer::from_gguf(&shard)
            .map_err(|e| format!("generate_ergo: the tokenizer of {}: {e}", shard.display()))?;
        let t = std::time::Instant::now();
        let mut m = ErgoBody::open_placed(split, plan, inputs, 0, host)?;
        println!(
            "load arch={} resident_bytes={} ctx={ctx} layers={} prefill={} load_s={:.1}",
            <ErgoBody as ChainBody>::arch().name(),
            m.resident_bytes(),
            m.layers().len(),
            prefill.name(),
            t.elapsed().as_secs_f64()
        );
        bloomery_gpu_ergo::collect::attach(&mut m)?;
        let done = if resume {
            imatrix_walk::resume(m.gpu(), out)?
        } else {
            0
        };
        imatrix_walk::collect(
            &mut m,
            &tok,
            (&text, out),
            (ctx, chunks),
            save_every,
            done,
            |m, chunk| {
                m.reset()?;
                let t = std::time::Instant::now();
                for (i, &id) in chunk.iter().enumerate() {
                    m.step(&[id])?;
                    if (i + 1) % PROGRESS_EVERY == 0 {
                        let s = t.elapsed().as_secs_f64();
                        let rate = s / (i + 1) as f64;
                        eprintln!(
                            "imatrix step {}/{} wall_s={s:.1} s_per_step={rate:.3} chunk_projected_s={:.0}",
                            i + 1,
                            chunk.len(),
                            rate * chunk.len() as f64
                        );
                    }
                }
                Ok(())
            },
        )
    }

    /// The `--imatrix OUT` the command line names, after its flag combinations are checked (module
    /// doc): `None` for a generation or the plan print. Refused by name before anything is opened:
    /// under `--imatrix` the prompt flags (`--ids`, `--set`, an explicit `-n`), `--dump` and
    /// `--host-only`; `--dump` under `--plan`; and the walk's own flags (`--text`, `--chunks`,
    /// `--save-every`, `--resume`) without `--imatrix`. Each refusal names the flags given.
    fn combinations(args: &[String]) -> Result<Option<String>, GateError> {
        /// The flags of `flags` the command line holds, in `flags`' order.
        fn given(args: &[String], flags: &[&'static str]) -> Vec<&'static str> {
            flags
                .iter()
                .copied()
                .filter(|f| args.iter().any(|a| a == f))
                .collect()
        }
        let has = |f: &str| args.iter().any(|a| a == f);
        let refuse = |what: String| GateError::from(format!("generate_ergo: {what}"));
        let collecting = flag(args, "--imatrix")?;
        let walk = given(args, &["--text", "--chunks", "--save-every", "--resume"]);
        match &collecting {
            Some(out) => {
                let prompt = given(args, &["--ids", "--set", "-n"]);
                if !prompt.is_empty() {
                    return Err(refuse(format!(
                        "--imatrix {out} walks --text and generates nothing, so {} would not be read",
                        prompt.join(", ")
                    )));
                }
                if has("--dump") {
                    return Err(refuse(
                        "--dump DIR writes a generation's rows, and a collecting walk generates none: \
                         refused with --imatrix"
                            .into(),
                    ));
                }
                if has("--host-only") {
                    return Err(refuse(
                        "a collecting load holds no routed expert on the card already: --host-only is \
                         refused with --imatrix"
                            .into(),
                    ));
                }
            }
            None if !walk.is_empty() => {
                return Err(refuse(format!(
                    "{} {} the collecting walk's, read with --imatrix OUT alone",
                    walk.join(", "),
                    if walk.len() == 1 { "is" } else { "are" }
                )));
            }
            None => {}
        }
        if has("--dump") && has("--plan") {
            return Err(refuse(
                "--plan prints the plan and ends before the load, so nothing is dumped: --dump DIR is \
                 refused with it"
                    .into(),
            ));
        }
        Ok(collecting)
    }

    /// Every `--overlay` value, in the order given.
    fn overlays(args: &[String]) -> Result<Vec<String>, GateError> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--overlay" {
                out.push(
                    args.get(i + 1)
                        .cloned()
                        .ok_or("generate_ergo: --overlay needs a value")?,
                );
            }
            i += 1;
        }
        Ok(out)
    }

    /// `PATCH[@STEM:LO-HI,...]`: the patch's first shard and the filter of the names it lays over —
    /// every tensor, or `blk.N.STEM` for N in LO..=HI of each item. A malformed item is refused by
    /// name.
    #[allow(
        clippy::type_complexity,
        reason = "one boxed name filter beside its stem, used once"
    )]
    fn overlay_filter(spec: &str) -> Result<(String, Box<dyn Fn(&str) -> bool>), GateError> {
        let Some((patch, items)) = spec.split_once('@') else {
            return Ok((spec.to_string(), Box::new(|_| true)));
        };
        let mut parts = Vec::new();
        for item in items.split(',') {
            let bad = || {
                GateError::from(format!(
                    "generate_ergo --overlay: {item:?} is not STEM:LO-HI"
                ))
            };
            let (stem, range) = item.rsplit_once(':').ok_or_else(bad)?;
            let (lo, hi) = range.split_once('-').ok_or_else(bad)?;
            let (lo, hi): (usize, usize) = (
                lo.parse().map_err(|_| bad())?,
                hi.parse().map_err(|_| bad())?,
            );
            if stem.is_empty() || lo > hi {
                return Err(bad());
            }
            parts.push((stem.to_string(), lo, hi));
        }
        Ok((
            patch.to_string(),
            Box::new(move |name: &str| {
                let Some(rest) = name.strip_prefix("blk.") else {
                    return false;
                };
                let Some((n, stem)) = rest.split_once('.') else {
                    return false;
                };
                let Ok(n) = n.parse::<usize>() else {
                    return false;
                };
                parts
                    .iter()
                    .any(|(s, lo, hi)| s == stem && (*lo..=*hi).contains(&n))
            }),
        ))
    }

    pub fn run() -> Result<(), GateError> {
        let levers =
            bloomery_levers::at_main(&[bloomery_levers::CARD_BUDGET, bloomery_levers::PREFILL])?;
        let prefill = prefill_mode(&levers)?;
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mut i = 0;
        while i < args.len() {
            if !KNOWN.contains(&args[i].as_str()) {
                return Err(format!(
                    "generate_ergo: {} is no flag of this CLI (one of {KNOWN:?})",
                    args[i]
                )
                .into());
            }
            i += if SWITCHES.contains(&args[i].as_str()) {
                1
            } else {
                2
            };
        }
        let plan_only = args.iter().any(|a| a == "--plan");
        let path = flag(&args, "--gguf")?.ok_or("generate_ergo: --gguf PATH is required")?;
        let collecting = combinations(&args)?;
        let n: usize = flag(&args, "-n")?.map_or(Ok(32), |s| s.parse())?;
        let ctx: usize = flag(&args, "--ctx")?.map_or(Ok(2048), |s| s.parse())?;
        if ctx == 0 {
            return Err("generate_ergo: --ctx is at least 1".into());
        }
        let mut split = Split::open(&path).map_err(|e| format!("open {path}: {e}"))?;
        for spec in overlays(&args)? {
            let (patch, take) = overlay_filter(&spec)?;
            let p = Split::open(&patch).map_err(|e| format!("open {patch}: {e}"))?;
            let names = split
                .overlay_tensors(p, &|n| take(n))
                .map_err(|e| format!("generate_ergo --overlay: {e}"))?;
            println!(
                "overlay {patch} took {} tensors: {}{}",
                names.len(),
                names.iter().take(4).cloned().collect::<Vec<_>>().join(" "),
                if names.len() > 4 { " ..." } else { "" }
            );
        }
        // The file as it is: this CLI feeds ids, so the tool-call parser the template asks for
        // (`read_plan` lists it as unimplemented) is not its.
        let mut inputs = plan_inputs(&split)?;
        inputs.room = match flag(&args, "--room")?.as_deref().unwrap_or("given") {
            "given" => (PLAN_ROOM, HostRead::Given),
            "read" => workstation::host_available_read()?,
            other => {
                return Err(
                    format!("generate_ergo: --room is given or read, got {other:?}").into(),
                );
            }
        };
        let dump_dir = flag(&args, "--dump")?;
        // The pass feeds a generation. A dump steps each prompt id to write its rows and a
        // collecting walk steps by its own, so those plan no pass whatever the lever says.
        let feed = if dump_dir.is_none() && collecting.is_none() {
            prefill
        } else {
            PrefillMode::Steps
        };
        let inputs = prefill_inputs(inputs, feed, PASS_ROWS)?;
        let card = gate_card::room()?;
        let machine = workstation::plan_on(card, inputs.model.layers);
        let mut place = PlanLevers::from_levers(&levers)?;
        let host_only = args.iter().any(|a| a == "--host-only");
        if collecting.is_some() || host_only {
            // No routed expert on the card: the budget of the load's own floor, read off the refusal
            // of a budget below it (the e2e gate's `zero` arm).
            let probe = PlanLevers {
                card_budget_bytes: Some(1u64 << 20).into(),
                ..place.clone()
            };
            let floor = match inputs.plan(&machine, u64::try_from(ctx)?, &probe) {
                Err(PlaceError::Placement(PlacementError::CardBudgetFloor { floor, .. })) => floor,
                Ok(_) => {
                    return Err("a card budget of 1 MiB planned the load: no floor is read".into());
                }
                Err(e) => return Err(format!("the floor probe: {e}").into()),
            };
            place.card_budget_bytes = Some(floor).into();
        }
        let plan = inputs.plan(&machine, u64::try_from(ctx)?, &place)?;
        record::plan("ergo", &machine, &plan).eprint();
        need::print(&plan, 0, 0, true)?;
        eprintln!(
            "plan card_experts_per_layer={:?} host_experts={} nvme_bytes={} host_room={} \
             prompt_reserve={} prefill={}",
            plan.n_l,
            plan.host.experts,
            plan.nvme_bytes,
            inputs.room.0,
            inputs.prompt_reserve,
            feed.name()
        );
        if plan_only {
            return Ok(());
        }
        if let Some(out) = collecting {
            return collect(
                &args,
                (split, &plan, &inputs, levers.host()),
                ((&out, ctx), feed),
            );
        }
        let ids: Vec<u32> = match (flag(&args, "--ids")?, flag(&args, "--set")?) {
            (Some(file), None) => std::fs::read_to_string(&file)
                .map_err(|e| format!("{file}: {e}"))?
                .split_whitespace()
                .map(str::parse)
                .collect::<Result<_, _>>()
                .map_err(|e| format!("{file}: {e}"))?,
            (None, Some(set)) => {
                let man = RefManifest::open(&data_dir().join(&set), &LCPP)?;
                prompt_tables::tokens(&man)?.to_vec()
            }
            _ => return Err("generate_ergo: one of --ids FILE or --set SET".into()),
        };
        let shard = split
            .shard_path(0)
            .ok_or("generate_ergo: the split names no first shard")?
            .to_path_buf();
        let tok = tokenizer::Tokenizer::from_gguf(&shard)
            .map_err(|e| format!("generate_ergo: the tokenizer of {}: {e}", shard.display()))?;
        let (minor, major) = faults()?;
        let t = std::time::Instant::now();
        let mut m = ErgoBody::open_placed(split, &plan, &inputs, 0, levers.host())?;
        if feed == PrefillMode::Batch {
            attach_pass(&mut m, &inputs)?;
        }
        let load_s = t.elapsed().as_secs_f64();
        let (minor_l, major_l) = faults()?;
        let experts = m.body_parts("generate_ergo")?.2.card_experts();
        println!(
            "load arch={} resident_bytes={} ctx={ctx} layers={} card_experts={experts:?} \
             prefill={} load_s={load_s:.1} majflt={} minflt={}",
            <ErgoBody as ChainBody>::arch().name(),
            m.resident_bytes(),
            m.layers().len(),
            feed.name(),
            major_l - major,
            minor_l - minor
        );
        // What the prompt ran: the pass's units under `batch`, a step an id otherwise (a dump's
        // and a steps feed's).
        let prompt_steps = if feed == PrefillMode::Batch {
            0
        } else {
            ids.len()
        };
        let mut dump = dump_dir
            .map(|dir| crate::dump::Dump::create(&dir, &path, &mut m))
            .transpose()?;
        let t = std::time::Instant::now();
        let mut next = match dump.as_mut() {
            None => bloomery_gpu_ergo::prompt(&mut m, &ids)?,
            Some(d) => {
                let mut last = None;
                for &id in &ids {
                    last = Some(m.step(&[id])?);
                    d.step(&mut m, id)?;
                }
                last.ok_or("generate_ergo: an empty prompt: no step to run")?
            }
        };
        let prompt_s = t.elapsed().as_secs_f64();
        let mut out = Vec::with_capacity(n);
        let mut walls = Vec::with_capacity(n);
        for i in 0..n {
            out.push(next);
            let t = std::time::Instant::now();
            next = m.step(&[next])?;
            walls.push(t.elapsed().as_secs_f64());
            if let Some(d) = dump.as_mut() {
                d.step(&mut m, out[i])?;
            }
            eprintln!("token {i} id={} step_s={:.2}", out[i], walls[i]);
        }
        if let Some(d) = dump {
            d.finish()?;
        }
        let (minor_s, major_s) = faults()?;
        let rest = walls.get(1..).unwrap_or_default();
        println!(
            "walls prompt_steps={prompt_steps} prompt_ids={} prompt_s={prompt_s:.1} steps={n} \
             first_s={:.2} mean_s={:.2} max_s={:.2} majflt={} minflt={}",
            ids.len(),
            walls.first().copied().unwrap_or(0.0),
            rest.iter().sum::<f64>() / rest.len().max(1) as f64,
            walls.iter().copied().fold(0.0, f64::max),
            major_s - major_l,
            minor_s - minor_l
        );
        if let Some(t) = m.body_parts("generate_ergo")?.2.hybrid().nvme_tier() {
            let s = t.stats();
            println!(
                "tier slots_per_layer={} misses={} fills={} fill_bytes={} evictions={}",
                s.slots_per_layer, s.misses, s.fills, s.fill_bytes, s.evictions
            );
        }
        println!("tokens {out:?}");
        println!("text {:?}", tok.decode(&out));
        Ok(())
    }
}

/// `--dump DIR` (module doc): each step's rows appended to one raw file a quantity, the manifest
/// last.
#[cfg(feature = "ergo")]
mod dump {
    use bloomery_gpu::routed_block::RouterEntry;
    use bloomery_gpu_ergo::{ErgoModel, ErgoRouter, set_taps};
    use bloomery_gpu_gates::GateError;
    use std::fs::File;
    use std::io::{BufWriter, Write};
    use std::path::{Path, PathBuf};

    /// The files a step appends to, in [`Dump::FILES`]' order.
    pub struct Dump {
        dir: PathBuf,
        file: String,
        files: Vec<BufWriter<File>>,
        ids: Vec<u32>,
        vocab: usize,
        hidden: usize,
        layers: usize,
        routed: Vec<bool>,
    }

    impl Dump {
        const FILES: [&str; 12] = [
            "logits.f32",
            "taps.f32",
            "ffn_in.f32",
            "ffn_out.f32",
            "normed.f32",
            "host.f32",
            "card.f32",
            "shared.f32",
            "ids.u32",
            "weights.f32",
            "probs.f32",
            "rlogits.f32",
        ];

        /// Make DIR (a directory that is there and holds a `dump.json` is refused by name, not
        /// overwritten), arm the taps of `m`.
        pub fn create(dir: &str, file: &str, m: &mut ErgoModel) -> Result<Dump, GateError> {
            let dir = PathBuf::from(dir);
            if dir.join("dump.json").exists() {
                return Err(format!(
                    "generate_ergo --dump: {} already holds a dump",
                    dir.display()
                )
                .into());
            }
            std::fs::create_dir_all(&dir).map_err(|e| format!("--dump {}: {e}", dir.display()))?;
            set_taps(m, true)?;
            let files = Self::FILES
                .iter()
                .map(|f| {
                    let p = dir.join(f);
                    File::create(&p)
                        .map(|h| BufWriter::with_capacity(1 << 22, h))
                        .map_err(|e| GateError::from(format!("--dump {}: {e}", p.display())))
                })
                .collect::<Result<_, _>>()?;
            Ok(Dump {
                dir,
                file: file.to_string(),
                files,
                ids: Vec::new(),
                vocab: m.n_vocab()?,
                hidden: 0,
                layers: 0,
                routed: Vec::new(),
            })
        }

        fn put_f32(&mut self, k: usize, v: &[f32]) -> Result<(), GateError> {
            let mut b = Vec::with_capacity(v.len() * 4);
            for x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            self.write(k, &b)
        }

        fn write(&mut self, k: usize, b: &[u8]) -> Result<(), GateError> {
            self.files[k].write_all(b).map_err(|e| {
                format!("--dump {}: {e}", self.dir.join(Self::FILES[k]).display()).into()
            })
        }

        /// The rows of the step that just fed `id`.
        pub fn step(&mut self, m: &mut ErgoModel, id: u32) -> Result<(), GateError> {
            let mut logits = vec![0.0f32; self.vocab];
            m.logits_into(&mut logits)?;
            let (gpu, _, body) = m.body_parts("generate_ergo --dump")?;
            let taps = body.taps(gpu)?;
            let probes = body.probes(gpu)?;
            let layers = probes.len();
            let hidden = probes.first().map_or(0, |p| p.ffn_in.len());
            if self.ids.is_empty() {
                (self.layers, self.hidden) = (layers, hidden);
                self.routed = probes.iter().map(|p| p.route.is_some()).collect();
            }
            if layers != self.layers || hidden != self.hidden || taps.len() != layers * hidden {
                return Err(format!(
                    "--dump: a step of {layers} layers of {hidden} and {} tap values after one of {} of {}",
                    taps.len(),
                    self.layers,
                    self.hidden
                )
                .into());
            }
            self.put_f32(0, &logits)?;
            self.put_f32(1, &taps)?;
            let zeros = vec![0.0f32; hidden];
            let (zu, ze) = (
                vec![0.0f32; ErgoRouter::N_USED],
                vec![0.0f32; ErgoRouter::N_EXPERT],
            );
            for p in &probes {
                self.put_f32(2, &p.ffn_in)?;
                self.put_f32(3, &p.ffn_out)?;
                let parts = p
                    .moe
                    .as_ref()
                    .map_or([&zeros; 4], |r| [&r.normed, &r.host, &r.card, &r.shared]);
                for (k, row) in parts.into_iter().enumerate() {
                    self.put_f32(4 + k, row)?;
                }
                let picks: Vec<u8> = match &p.route {
                    Some(r) => r.ids.iter().flat_map(|i| i.to_le_bytes()).collect(),
                    None => vec![0u8; 4 * ErgoRouter::N_USED],
                };
                self.write(8, &picks)?;
                let (w, pr, lg) = p
                    .route
                    .as_ref()
                    .map_or((&zu, &ze, &ze), |r| (&r.weights, &r.probs, &r.logits));
                self.put_f32(9, w)?;
                self.put_f32(10, pr)?;
                self.put_f32(11, lg)?;
            }
            self.ids.push(id);
            Ok(())
        }

        /// Flush every file and write `dump.json`.
        pub fn finish(mut self) -> Result<(), GateError> {
            for (k, f) in self.files.iter_mut().enumerate() {
                f.flush().map_err(|e| {
                    format!("--dump {}: {e}", self.dir.join(Self::FILES[k]).display())
                })?;
            }
            let routed: Vec<String> = self.routed.iter().map(|r| r.to_string()).collect();
            let ids: Vec<String> = self.ids.iter().map(u32::to_string).collect();
            let json = format!(
                "{{\"file\": {:?}, \"steps\": {}, \"vocab\": {}, \"hidden\": {}, \"layers\": {}, \"n_used\": {}, \"n_expert\": {}, \"routed\": [{}], \"ids\": [{}]}}\n",
                self.file,
                self.ids.len(),
                self.vocab,
                self.hidden,
                self.layers,
                ErgoRouter::N_USED,
                ErgoRouter::N_EXPERT,
                routed.join(", "),
                ids.join(", ")
            );
            let p: &Path = &self.dir.join("dump.json");
            std::fs::write(p, json).map_err(|e| format!("--dump {}: {e}", p.display()))?;
            eprintln!(
                "dump {} steps={} into {}",
                self.file,
                self.ids.len(),
                self.dir.display()
            );
            Ok(())
        }
    }
}

#[cfg(not(feature = "ergo"))]
fn main() {
    eprintln!("generate_ergo: built without the `ergo` feature");
    std::process::exit(2);
}
