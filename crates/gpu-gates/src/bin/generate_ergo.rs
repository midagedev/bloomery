//! `generate_ergo` — Amazon Ergo's greedy CLI over the Ergo body (`crates/gpu-ergo`): a prompt of
//! ids fed one step each, then `-n` greedy tokens, on the placement plan of the card in view.
//!
//!     generate_ergo --gguf PATH [--ids FILE | --set SET] [-n N] [--ctx C] [--room given|read] [--plan]
//!
//! Defaults: `-n 32`, `--ctx 2048`, `--room given`. `--ids FILE` reads whitespace-separated token ids;
//! `--set SET` reads the prompt of a frozen set (`ref_ergo_a`..`e`, `refset::arch::ergo`). The file is
//! planned on the one card in view (`tools/gpu-gate.sh` puts it there) beside the host: `--room given`
//! at the workstation's plan room (no reading of the box), `--room read` at the host bytes this box
//! has available (`workstation::host_available_read`), the room a file larger than the host needs:
//! the routed experts the room cannot hold go to the NVMe tier. `--plan` prints the plan's records
//! and the host and NVMe lines and ends before the load: it reads the shards' headers only.
//!
//! The lines on stdout: `load` (the resident bytes, the context, the card experts a layer, seconds)
//! and `tokens` (the greedy ids). The plan's records go to stderr.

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
    use bloomery_gpu_ergo::ErgoBody;
    use bloomery_gpu_gates::{GateError, RefManifest, data_dir, need, record};
    use gguf::Split;
    use model::arch::ergo::place::plan_inputs;
    use model::placement::PlanLevers;
    use model::placement::workstation::{self, HostRead, PLAN_ROOM};
    use refset::arch::ergo::LCPP;
    use refset::arch::prompt_tables;

    /// Every flag this CLI reads; any other argument is refused by name, never ignored.
    const KNOWN: [&str; 7] = [
        "--gguf", "--ids", "--set", "-n", "--ctx", "--room", "--plan",
    ];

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

    pub fn run() -> Result<(), GateError> {
        let levers = bloomery_levers::at_main(&[bloomery_levers::CARD_BUDGET])?;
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
            i += if args[i] == "--plan" { 1 } else { 2 };
        }
        let plan_only = args.iter().any(|a| a == "--plan");
        let path = flag(&args, "--gguf")?.ok_or("generate_ergo: --gguf PATH is required")?;
        let n: usize = flag(&args, "-n")?.map_or(Ok(32), |s| s.parse())?;
        let ctx: usize = flag(&args, "--ctx")?.map_or(Ok(2048), |s| s.parse())?;
        if ctx == 0 {
            return Err("generate_ergo: --ctx is at least 1".into());
        }
        let split = Split::open(&path).map_err(|e| format!("open {path}: {e}"))?;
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
        let card = gate_card::room()?;
        let machine = workstation::plan_on(card, inputs.model.layers);
        let place = PlanLevers::from_levers(&levers)?;
        let plan = inputs.plan(&machine, u64::try_from(ctx)?, &place)?;
        record::plan("ergo", &machine, &plan).eprint();
        need::print(&plan, 0, 0, true)?;
        eprintln!(
            "plan card_experts_per_layer={:?} host_experts={} nvme_bytes={} host_room={}",
            plan.n_l, plan.host.experts, plan.nvme_bytes, inputs.room.0
        );
        if plan_only {
            return Ok(());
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
        let t = std::time::Instant::now();
        let mut m = ErgoBody::open_placed(split, &plan, &inputs, 0, levers.host())?;
        let experts = m.body_parts("generate_ergo")?.2.card_experts();
        println!(
            "load arch={} resident_bytes={} ctx={ctx} layers={} card_experts={experts:?} load_s={:.1}",
            <ErgoBody as ChainBody>::arch().name(),
            m.resident_bytes(),
            m.layers().len(),
            t.elapsed().as_secs_f64()
        );
        let mut next = bloomery_gpu_ergo::prompt(&mut m, &ids)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(next);
            next = m.step(&[next])?;
        }
        println!("tokens {out:?}");
        Ok(())
    }
}

#[cfg(not(feature = "ergo"))]
fn main() {
    eprintln!("generate_ergo: built without the `ergo` feature");
    std::process::exit(2);
}
