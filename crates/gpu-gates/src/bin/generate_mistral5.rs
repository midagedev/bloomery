//! `generate_mistral5` — the decode CLI of a Mistral 5 checkpoint folder, whole on one card
//! (`bloomery_gpu_mistral5::body::Body`): the prompt as the body's passes, then greedy steps of one
//! token each by the captured graph.
//!
//!     generate_mistral5 -m <folder> (--tokens a,b,c | --synthetic P) [-n N] [--ctx C] [--rows R]
//!     generate_mistral5 -m <folder> --plan --ctx C [--room given|read] [--rows R]
//!     generate_mistral5 -m <folder> --placed (--tokens a,b,c | --tokens-file F | --synthetic P)
//!         [-n N] [--ctx C] [--rows R] [--room given|read] [--id-order]
//!         [--probe-host-off | --probe-host-cut K]
//!     generate_mistral5 -m <folder> --write-split <out.gguf>
//!     generate_mistral5 -m <folder> --write-draft <out.gguf>
//!     generate_mistral5 -m <folder> --stored-words ...
//!     generate_mistral5 ... --draft-check K
//!     generate_mistral5 ... --placed --draft-mtp K [--draft-file <draft.gguf>] [--mtp-check]
//!
//! `--plan` prints the placement plan of the folder on the card in view at C positions (the common
//! hybrid planner's, `model::arch::mistral5::place`; `BLOOMERY_CARD_BUDGET` caps the card,
//! `BLOOMERY_CARD_EXPERTS_CAP` its experts a block, `BLOOMERY_EXPERT_RANK` orders them) and
//! loads nothing. With no rank named, a plan that puts routed experts on the card orders them by
//! the family's shipped rank where it fits the model (`model::arch::mistral5::place::shipped_rank`,
//! the Nano's; the plan record's `expert_rank` names it) and deals its blocks the family's shipped card
//! slots (`BLOOMERY_NL_WEIGHTS=1,1` deals them evenly); `--id-order` keeps the id prefix and the even deal.
//! `--placed` loads by that plan (`Body::open_placed`): the trunk, the head and the state on the
//! card, each `E` block's experts split between the card and the host tier, the
//! embedding on the host; its prompt runs as passes of up to R rows through the host tier's batch
//! port (R 1 walks it as steps), and the plan reserves the pass's rows. `--room read` plans by the
//! host's available bytes as read now (the default), `given` by the planner's fixed room.
//!
//! `--stored-words` reads the folder with every BF16 matrix in its own words
//! (`model_hf::arch::mistral5::Stored`), where a load fits the matrices a decode step reads to six-bit
//! words, or under `BLOOMERY_MXFP6=off` the delta-product ones to MXFP8: the
//! reference arm a rounding is priced against.
//!
//! `--tokens-file F` reads the prompt's ids from F, decimal numbers apart by anything else.
//! `--again` resets the sequence after the steps and runs the prompt and as many plain steps once more, its line under `again:`:
//! the prompt of a load that has served one, beside the first.
//! `--logits-at <n,n,...> --logits-out <file>` runs the prompt's first `n` ids for each `n`, ascending, and writes the last row's
//! logits of each (f32, little-endian, row after row) instead of generating; with `--logits-steps` the ids go through the decode
//! step one by one, a walk that has no pass at all.
//! `--prompt-stats` times a placed load's prompt pass (`Body::set_prompt_stats`: each hosted
//! block's card parts by events, the host's serve times) and prints the `stat prompt lb` rows and
//! the `stat prompt split` summary after the prompt; the events add to its wall.
//! `--probe-host-off` is a timing probe of a placed load: the host tier runs none of its slots
//! (`Body::cut_host_slots`), so the step's wall is the card's and the hand-offs'; its ids are not
//! the model's. `--probe-host-cut K` runs only the host slots among each token's first `K` routed
//! slots (`K` = 0 is `--probe-host-off`), a probe of the step's wall against the host's share of
//! the slots; its ids are not the model's either. Under `BLOOMERY_STEP_STATS=1` a placed load reads the host tier around each decode
//! step and prints the `stat step` and `stat summary` records (`host_stats::print_stats`, the
//! first four steps warm).
//!
//! `--draft-check K` checks the draft's verify and take-back (`Body::verify`, `GpuModel::rollback`)
//! against the plain steps after the run (`mistral5_drafts`, the walk the Mistral 5 gates judge):
//! from the prompt again (as the load's pass), the greedy walk of `N` ids as steps, then the same
//! walk as verifies of `K + 1` rows whose `K` drafts are its own next ids with some made wrong on
//! a fixed pattern (`mistral5_drafts::wrong`), each taken back to the rows it earned. It prints
//! one `draft-check` line (the windows, how many kept each count of rows, the first index where
//! the drafted ids leave the plain ones, whether the step after them is bit for bit the plain
//! walk's) and fails when the ids or those bits differ.
//!
//! `--draft-sure P[,V]` stops a window's drafts once the product of their probabilities is under `P` and verifies only
//! those at or over `V` (`P` where it is not given; `MtpWalk::sure`), 0 never stops one; `--draft-trace` prints each window's probabilities and the rows it kept.
//!
//! `--routes FILE` writes the experts every step after the prompt routed to, u16 little-endian, `[steps][blocks][10]`
//! (a block with no experts reads 0), off the placed load's armed taps: no draft and no measured time beside it.
//!
//! A `--placed` load reads `BLOOMERY_RESIDENCY` and `BLOOMERY_XSTREAM` (`shared/mistral5_levers.rs`):
//! `mid-p<P>-s<S>` runs the common residency machine over the card's routed stacks
//! (`Body::open_placed_with`, the host set read in), which `admit` moves the host experts a
//! prompt unit routes most into, for the call (`gpu_mistral5::body::stream`); `split` is refused
//! by name. Unset, the pair is on: `quick-p0-s2`, which the plan keeps, moves or turns `off` (the
//! pair rule: no host expert, no room, no churn pool the host holds), and `admit` under it; `off`
//! at `--rows 1` and, for the machine, beside `--draft-check` and `--mtp-check` (they compare two
//! walks bit for bit). The load line says which and why (`xstream=… residency=… (why)`). The
//! machine runs on the folder in place (its MXFP4 rows staged as the card's blocks) and on a
//! `.gguf` written by `--write-split`. A streaming prompt prints its `stream:` line (picks,
//! admitted experts, their bytes and the host's pick time) after `step 0`. Where the
//! load can, a prompt of 768 ids or more runs as bulk passes instead (`gpu_mistral5::body::bulk`),
//! its `bulk:` line the copy lane's counts and the host share's; `BLOOMERY_BULK_PROMPT=off` keeps
//! the units, as `--score-path prompt` does unless the lever is set, since a bulk pass keeps its
//! last row's readout alone. The `bulk_prompt=` load line says which and why.
//!
//! `--write-split` writes the folder as one GGUF file of the header's tensors and keys (the
//! `split.*` keys left out): each tensor a folder file holds whole copied as stored, each other
//! the part source's bytes (`model_hf::part::Checkpoint`), the same bytes a folder load uploads; a
//! tensor the source scales is refused by name. A routed stack the folder holds in place
//! (`MXFP4_ROWS` planes) is written as the part source makes it, ggml's MXFP4 blocks: the
//! prepared copy a file load reads those from, the arm a load of the folder itself is timed
//! against. `-m <file>.gguf` opens that file; `-m <folder>` splits each routed stack between the
//! card and the host tier where the folder stores it, with no copy.
//!
//! `--write-draft` writes the folder's next-token block (`blk.{n_trunk}.*`, the keys whole) as one
//! GGUF file the same way: a draft file a `--draft-file` load reads the block from (a tool: a
//! folder's block is read in place, no file needed).
//! `--draft-mtp K` (1 ..= 7) decodes with the next-token block's `K` drafts a window
//! (`Body::arm_draft`, `Body::draft`, verified by `Body::verify`; `mistral5_mtp::MtpWalk`): the plan
//! reserves the block and its state (`model::arch::mistral5::place::plan_inputs_drafted`), the block
//! is read from `--draft-file` when it is named, else by `bloomery_gpu_mistral5::body::draft::draft_source`:
//! the folder's own files in place (the part source of the trunk's load), or for a `.gguf` its own
//! `blk.{n_trunk}`, else the file under `$BLOOMERY_DATA/derived`
//! (`tools/ref/mistral5/draft-file.sh`). The ids are the plain greedy
//! walk's; each prints its `step` line as its window ends, then one `mtp` line (windows, rows kept,
//! the drafts kept by depth). `--mtp-check` then walks the prompt again as plain steps and as the
//! drafted windows and fails when the ids or the step after them differ by a bit.
//!
//! `BLOOMERY_DRAFT` (`model::arch::mistral5::place::draft_depth`): unset, a `--placed` run drafts
//! `DEFAULT_DRAFT_DEPTH` a window where the model holds a next-token block, and runs plain steps
//! where it holds none or beside what reads plain steps (`--probe-host-*`, `--prompt-stats`,
//! `--draft-check`, `BLOOMERY_STEP_STATS`), a `draft:` line saying which; `mtp` drafts (`--draft-mtp`
//! names the depth) and is refused with no block; `off` runs plain steps. The drafted plan holds
//! fewer card experts than the plain one (the block's bytes come out of the budget), so ids can
//! part from a plain run's at a near tie; within one plan they are bit equal.
//!
//! Defaults: N 32, C the prompt and N rounded up to 256, R 256 (the pass's rows). The folder opens
//! through the front door (`model_hf::folder::open_untokenized`): a folder carries its tokenizer
//! apart (`tekken.json`), and the cut fixture none, so the prompt is ids. `--synthetic P` is P ids
//! of the file's vocabulary in a fixed order (`(7·i + 3) mod vocab`), the shape a timing run
//! needs. Every step prints one `step <i> <id>` line, so a runner that stamps lines
//! (`tools/ref/decode-measure.sh` under `BLOOMERY_DECODE_BIN`) reads the rate off them; the footer's
//! rates are the host wall: a look, not a measurement.

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_drafts.rs"]
mod mistral5_drafts;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_split.rs"]
mod mistral5_split;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_mtp.rs"]
mod mistral5_mtp;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_levers.rs"]
mod mistral5_levers;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/score_walk.rs"]
mod score_walk;

#[cfg(all(feature = "mistral5", feature = "hf"))]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("generate_mistral5", run())
}

#[cfg(not(all(feature = "mistral5", feature = "hf")))]
fn main() {
    eprintln!("generate_mistral5 needs the mistral5 and hf features");
    std::process::exit(2);
}

/// The argument after flag `name`: `None` when the flag is absent, an error when it is the last
/// argument.
#[cfg(all(feature = "mistral5", feature = "hf"))]
fn flag_value(
    args: &[String],
    name: &str,
) -> Result<Option<String>, bloomery_gpu_gates::GateError> {
    args.iter()
        .position(|a| a == name)
        .map(|i| {
            args.get(i + 1)
                .cloned()
                .ok_or_else(|| format!("{name} needs a value").into())
        })
        .transpose()
}

#[cfg(all(feature = "mistral5", feature = "hf"))]
fn run() -> Result<(), bloomery_gpu_gates::GateError> {
    use bloomery_gpu::Gpu;
    use bloomery_gpu::folder::Folder;
    use bloomery_gpu_gates::host_stats::{Probe, print_stats};
    use bloomery_gpu_gates::model_file;
    use bloomery_gpu_mistral5::body::draft::{draft_source, draft_source_file};
    use bloomery_gpu_mistral5::body::{Body, PASS_ROWS};
    use bloomery_levers::DraftWord;
    use model::arch::mistral5::place::draft_depth;
    use model_hf::arch::mistral5::{Checkpoint, Stored};
    use model_hf::folder::{self, Ask};
    use std::path::Path;
    use std::time::Instant;

    const WHAT: &str = "generate_mistral5";
    let args: Vec<String> = std::env::args().skip(1).collect();
    let known = [
        "-m",
        "--tokens",
        "--synthetic",
        "-n",
        "--ctx",
        "--rows",
        "--room",
        "--write-split",
        "--tokens-file",
        "--probe-host-cut",
        "--draft-check",
        "--write-draft",
        "--draft-mtp",
        "--draft-file",
        "--draft-sure",
        "--draft-head",
        "--routes",
        "--score-docs",
        "--score-out",
        "--score-path",
        "--score-top",
        "--logits-at",
        "--logits-out",
    ];
    let bare = [
        "--plan",
        "--placed",
        "--probe-host-off",
        "--prompt-stats",
        "--id-order",
        "--mtp-check",
        "--again",
        "--logits-steps",
        "--stored-words",
        "--draft-trace",
    ];
    let mut words = args.iter();
    while let Some(w) = words.next() {
        if bare.contains(&w.as_str()) {
            continue;
        }
        if !known.contains(&w.as_str()) {
            return Err(format!(
                "{w}: the flags are {} and {}",
                known.join(", "),
                bare.join(", ")
            )
            .into());
        }
        words.next();
    }
    let plan_only = args.iter().any(|a| a == "--plan");
    let host_cut: Option<usize> = match flag_value(&args, "--probe-host-cut")? {
        Some(_) if args.iter().any(|a| a == "--probe-host-off") => {
            return Err("--probe-host-off is --probe-host-cut 0: one of them".into());
        }
        Some(k) => Some(k.parse()?),
        None => args.iter().any(|a| a == "--probe-host-off").then_some(0),
    };
    let levers = bloomery_levers::at_main(&[
        bloomery_levers::CARD_BUDGET,
        bloomery_levers::CARD_EXPERTS_CAP,
        bloomery_levers::DRAFT,
        bloomery_levers::EXPERT_RANK,
        bloomery_levers::STEP_STATS,
        bloomery_levers::RESIDENCY,
        bloomery_levers::XSTREAM,
        bloomery_levers::BULK_PROMPT,
        bloomery_levers::MXFP6,
    ])?;
    let placed = args.iter().any(|a| a == "--placed");
    let id_order = args.iter().any(|a| a == "--id-order");
    if plan_only && placed {
        return Err("--plan loads nothing; --placed loads by the plan: one of them".into());
    }
    let path = flag_value(&args, "-m")?.ok_or("-m <folder> names the checkpoint")?;
    let n: usize = flag_value(&args, "-n")?.map_or(Ok(32), |s| s.parse())?;
    let rows: usize = flag_value(&args, "--rows")?.map_or(Ok(PASS_ROWS), |s| s.parse())?;
    let draft_check: Option<usize> = flag_value(&args, "--draft-check")?
        .map(|s| s.parse())
        .transpose()?;
    let asked_depth: Option<usize> = flag_value(&args, "--draft-mtp")?
        .map(|s| s.parse())
        .transpose()?;
    let word = levers.draft_word(&[DraftWord::Mtp, DraftWord::Off])?;
    let asks = asked_depth.is_some() || word == Some(DraftWord::Mtp);
    if asks && (!placed || draft_check.is_some()) {
        return Err(
            "--draft-mtp and BLOOMERY_DRAFT=mtp draft a --placed load, not with --draft-check"
                .into(),
        );
    }
    let named_file = flag_value(&args, "--draft-file")?;
    let routes_to = flag_value(&args, "--routes")?;
    let mut routes: Vec<u32> = Vec::new();
    // Unset `BLOOMERY_DRAFT` drafts where the model holds a next-token block, and yields to what reads plain steps.
    let score_docs = flag_value(&args, "--score-docs")?
        .map(|f| score_walk::read_docs(Path::new(&f)))
        .transpose()?;
    if score_docs.is_some() && asks {
        return Err("--score-docs walks plain steps: no --draft-mtp or BLOOMERY_DRAFT=mtp".into());
    }
    let probing = host_cut.is_some()
        || score_docs.is_some()
        || draft_check.is_some()
        || plan_only
        || !placed
        || args.iter().any(|a| a == "--prompt-stats")
        || levers.step_stats()
        || routes_to.is_some()
        || word == Some(DraftWord::Off);
    let looked = Instant::now();
    let draft_src = if (asks || !probing) && named_file.is_some() {
        named_file
            .as_deref()
            .map(|f| draft_source_file(Path::new(f)))
            .transpose()?
    } else if asks || !probing {
        draft_source(Path::new(&path), model_file::ask(levers.mxfp6()))?
    } else {
        None
    };
    let draft_mtp = draft_depth(word, asked_depth, draft_src.is_some())?;
    if !asks {
        match (draft_mtp, &draft_src) {
            (Some(k), Some(src)) => println!(
                "draft: BLOOMERY_DRAFT unset and the next-token block is in {} (found in {:.2} s): {k} drafts a window (BLOOMERY_DRAFT=off runs plain steps)",
                src.describe(),
                looked.elapsed().as_secs_f64()
            ),
            _ if word == Some(DraftWord::Off) => println!("draft: BLOOMERY_DRAFT=off: plain steps"),
            _ if probing => {
                println!(
                    "draft: plain steps (a run without --placed, or with --plan, --probe-host-*, \
                     --prompt-stats, --draft-check or BLOOMERY_STEP_STATS, reads plain steps)"
                )
            }
            _ => println!(
                "draft: plain steps ({path} holds no next-token block, and no derived draft file is there)"
            ),
        }
    }
    if named_file.is_some() && draft_mtp.is_none() {
        return Err(
            "--draft-file names a drafted run's block file, and this run drafts none".into(),
        );
    }
    let mtp_check = args.iter().any(|a| a == "--mtp-check");
    if mtp_check && draft_mtp.is_none() {
        return Err(
            "--mtp-check checks a drafted walk (--draft-mtp, or BLOOMERY_DRAFT=mtp)".into(),
        );
    }
    let t = Instant::now();
    // A `.gguf` path is a split of the family's header names (no tool writes one of a folder yet:
    // `prepare` has no tekken reader); anything else a checkpoint folder.
    let stored_words = args.iter().any(|a| a == "--stored-words");
    let writes = ["--write-split", "--write-draft"]
        .iter()
        .any(|w| args.iter().any(|a| a == w));
    let (header, source): (gguf::Split, Option<_>) = if path.ends_with(".gguf") {
        if stored_words {
            return Err(format!("--stored-words reads a folder's words; {path} is a file").into());
        }
        let split = gguf::Split::open(&path).map_err(|e| format!("open {path}: {e}"))?;
        (split, None)
    } else {
        let dir = Path::new(&path);
        let opened = if stored_words {
            println!("weights: the folder's own BF16 words (--stored-words)");
            folder::open_untokenized::<Stored>(dir, Ask::default())?
        } else {
            // A written file holds the words every card reads.
            let ask = if writes {
                Ask::default()
            } else {
                model_file::ask(levers.mxfp6())
            };
            folder::open_untokenized::<Checkpoint>(dir, ask)?
        };
        (opened.header, Some(opened.source))
    };
    let words = match levers.mxfp6() {
        Some(set) if stored_words => Some(model_file::not_applied(
            set,
            "--stored-words keeps the folder's BF16",
        )),
        Some(true) if writes => Some(model_file::not_applied(
            true,
            "a written file holds the eight-bit words every card reads",
        )),
        _ if stored_words || writes => None,
        set => Some(model_file::step_words_line(
            model_file::six_held(header.iter_tensors().map(|(_, t)| t.ty)),
            source.is_some(),
            set,
        )),
    };
    if let Some(words) = words {
        println!("weights: {words}");
    }
    let hp = model::arch::mistral5::hparams::Hparams::read(&header)
        .map_err(|e| format!("{path}: header: {e}"))?;
    if let Some(out) = flag_value(&args, "--write-split")? {
        let Some(source) = &source else {
            return Err(format!("--write-split writes a folder; {path} is a file").into());
        };
        return mistral5_split::write_split(&header, source, Path::new(&out), &|_| true);
    }
    if let Some(out) = flag_value(&args, "--write-draft")? {
        let Some(source) = &source else {
            return Err(format!("--write-draft writes a folder's block; {path} is a file").into());
        };
        if hp.n_nextn != 1 {
            return Err(format!(
                "{path} carries {} next-token blocks; the draft is one",
                hp.n_nextn
            )
            .into());
        }
        let prefix = format!("blk.{}.", hp.n_trunk);
        return mistral5_split::write_split(&header, source, Path::new(&out), &|name| {
            name.starts_with(&prefix)
        });
    }
    let vocab = hp.n_vocab as u64;
    let planned = if plan_only || placed {
        let ctx: usize = match (flag_value(&args, "--ctx")?, plan_only) {
            (Some(c), _) => c.parse()?,
            (None, true) => return Err("--plan needs --ctx".into()),
            (None, false) => 0,
        };
        Some((
            plan_inputs_of(&header, &args, rows, draft_mtp.map(|k| k + 1))?,
            ctx,
        ))
    } else {
        None
    };
    if let Some((inputs, ctx)) = &planned
        && plan_only
    {
        let card = gate_card::room()?;
        let machine = model::placement::workstation::plan_on(card, inputs.model.layers);
        print_plan(inputs, &machine, (*ctx, id_order), &levers)?;
        // How the header holds the first E block's routed stacks: a part source splits a stack
        // between the card and the host only where the header holds it in place (a stack).
        if let Some(b) = hp
            .layout
            .blocks()
            .iter()
            .position(|b| b.ffn == model::arch::mistral5::spec::Ffn::Moe)
        {
            let name = model::arch::mistral5::names::block_tensor(
                b,
                model::arch::mistral5::names::FFN_DOWN_EXPS,
            );
            let held = match header.place(&name) {
                Some(gguf::Place::File { .. }) => "file run",
                Some(gguf::Place::Runs { .. }) => "runs of a file",
                Some(gguf::Place::Stack { .. }) => "stack in place",
                Some(gguf::Place::Made) => "made by the part source",
                None => "not located",
            };
            eprintln!("place {name}: {held}");
        }
        return Ok(());
    }
    let prompt: Vec<u32> = match (
        flag_value(&args, "--tokens")?,
        flag_value(&args, "--tokens-file")?,
        flag_value(&args, "--synthetic")?,
    ) {
        // A score run's prompt is its longest document: the context's size, run nowhere.
        (None, None, None) if score_docs.is_some() => score_docs
            .iter()
            .flatten()
            .map(|d| d.ids.clone())
            .max_by_key(Vec::len)
            .unwrap_or_default(),
        (Some(ids), None, None) => ids.split(',').map(str::parse).collect::<Result<_, _>>()?,
        (None, Some(f), None) => std::fs::read_to_string(&f)
            .map_err(|e| format!("--tokens-file {f}: {e}"))?
            .split(|c: char| !c.is_ascii_digit())
            .filter(|w| !w.is_empty())
            .map(str::parse)
            .collect::<Result<_, _>>()?,
        (None, None, Some(p)) => {
            let p: u64 = p.parse()?;
            (0..p).map(|i| ((7 * i + 3) % vocab) as u32).collect()
        }
        _ => return Err("one of --tokens, --tokens-file and --synthetic".into()),
    };
    if prompt.is_empty() {
        return Err("the prompt is empty".into());
    }
    if let Some(bad) = prompt.iter().find(|&&id| u64::from(id) >= vocab) {
        return Err(format!("id {bad} is past the vocabulary of {vocab}").into());
    }
    let ctx: usize = flag_value(&args, "--ctx")?
        .map_or(Ok((prompt.len() + n).next_multiple_of(256)), |s| s.parse())?;
    if prompt.len() + n > ctx {
        return Err(format!(
            "{} prompt ids and {n} more exceed --ctx {ctx}",
            prompt.len()
        )
        .into());
    }
    if let Some(bad) = score_docs
        .iter()
        .flatten()
        .flat_map(|d| &d.ids)
        .find(|&&id| u64::from(id) >= vocab)
    {
        return Err(format!("--score-docs: id {bad} is past the vocabulary of {vocab}").into());
    }
    // The head's and the first GDP block's stored types, the words a score run's header carries.
    let first = |found: &dyn Fn(&str) -> bool| {
        header
            .iter_tensors()
            .map(|(_, t)| t)
            .find(|t| found(&t.name))
            .map_or_else(|| "none".to_owned(), |t| format!("{}:{:?}", t.name, t.ty))
    };
    let weight_words = format!(
        "{},{}",
        first(&|n| n == model::arch::mistral5::names::output()),
        first(&|n| n.ends_with(model::arch::mistral5::names::GDP_Q))
    );
    let folder: bloomery_gpu::folder::Model = match source {
        Some(source) => Folder::new(header, source).into(),
        None => header.into(),
    };
    let mut draft_reserve = None;
    let mut m = match planned {
        Some((inputs, _)) => {
            use bloomery_gpu::host::xstream::XStreamBody;
            let card = gate_card::room()?;
            let machine = model::placement::workstation::plan_on(card, inputs.model.layers);
            let (plan, host) = print_plan(&inputs, &machine, (ctx, id_order), &levers)?;
            // The draft and MTP checks compare two walks bit for bit: unset, the machine stays off beside them.
            let fixed = draft_check.is_some() || mtp_check;
            let picked =
                mistral5_levers::pick((levers.residency(), levers.xstream()), &plan, rows, fixed)?;
            // The score of a prompt's rows reads every one, a bulk pass keeps its last.
            let every_row = flag_value(&args, "--score-path")?.as_deref() == Some("prompt");
            let bulk = levers.bulk_prompt().or(every_row.then_some(false));
            let mut m =
                mistral5_levers::open(folder, (&plan, &inputs), host, (ctx, rows), &picked, bulk)?;
            println!(
                "{} body_xstream={}",
                picked.line(),
                m.body(WHAT)?.xstream_word()
            );
            if let Some(k) = host_cut {
                m.body_parts(WHAT)?.2.cut_host_slots(Some(k))?;
                println!(
                    "probe: host slots past each token's first {k} routed slots unrun; the ids are \
                     not the model's"
                );
            }
            if args.iter().any(|a| a == "--prompt-stats") {
                let (gpu, _, body) = m.body_parts(WHAT)?;
                body.set_prompt_stats(gpu, true)?;
            }
            draft_reserve = Some(inputs.prompt_reserve);
            let body = m.body(WHAT)?;
            println!(
                "placed: card_experts={:?} hosted_blocks={:?} host_embedding={} pass_rows={rows} \
                 beside_bytes={} reserve={}",
                body.card_experts(),
                body.hosted_blocks(),
                body.host_embedding(),
                body.beside_bytes(),
                inputs.prompt_reserve
            );
            m
        }
        None if host_cut.is_some() => {
            return Err("--probe-host-off and --probe-host-cut probe a --placed load".into());
        }
        None => Body::open(Gpu::new()?, folder, ctx, rows)?,
    };
    println!(
        "opened {path} on {} in {:.1} s, resident_bytes={}, ctx {ctx}, passes of {rows} rows",
        m.body_parts(WHAT)?.0.device_name()?,
        t.elapsed().as_secs_f64(),
        m.resident_bytes()
    );
    if let Some(k) = draft_check {
        let (gpu, _, body) = m.body_parts(WHAT)?;
        body.arm_verify(gpu, k + 1)?;
    }
    if let (Some(k), Some(src), Some(reserve)) = (draft_mtp, &draft_src, draft_reserve) {
        let t = Instant::now();
        {
            let (gpu, w, body) = m.body_parts(WHAT)?;
            body.arm_verify(gpu, k + 1)?;
            body.arm_verify_heads(gpu, w, k + 1)?;
        }
        let (before, resident) = (t.elapsed(), m.resident_bytes());
        let (rss0, hwm0) = rss_kib();
        let t = Instant::now();
        let bulk = Body::arm_draft(&mut m, (&hp, src), (ctx, reserve))?;
        let arm = t.elapsed();
        if let Some(line) = bulk {
            println!("{line}");
        }
        let (rss1, hwm1) = rss_kib();
        println!(
            "draft: the next-token block of {} armed in {:.3} s (the verify arms {:.3} s before), {} drafts a window, resident_bytes={} (+{} for the block), host rss_kib {rss0} -> {rss1}, peak {hwm0} -> {hwm1}",
            src.describe(),
            arm.as_secs_f64(),
            before.as_secs_f64(),
            k,
            m.resident_bytes(),
            m.resident_bytes() - resident,
        );
    }
    if routes_to.is_some() {
        if draft_mtp.is_some() {
            return Err("--routes reads plain steps: run it with BLOOMERY_DRAFT=off".into());
        }
        let (gpu, _, body) = m.body_parts(WHAT)?;
        body.arm_taps(gpu, (hp.layout.sublayers(), hp.wide.streams), false)?;
    }
    let nodes = m.capture_step()?;
    println!("step graph: {nodes} nodes (every launch and copy of one decode token)");
    if let Some(docs) = &score_docs {
        let out = flag_value(&args, "--score-out")?.ok_or("--score-docs needs --score-out")?;
        let top = flag_value(&args, "--score-top")?.map_or(Ok(1024), |s| s.parse::<usize>())?;
        let walk = flag_value(&args, "--score-path")?.unwrap_or_else(|| "decode".into());
        let cards = format!("{:?}", m.body(WHAT)?.card_experts()).replace(' ', "");
        let head = format!(
            "arch=mistral5 model={path} vocab={vocab} path={walk} weights={weight_words} \
             card_experts={cards}"
        );
        println!("score: {head}");
        let mut dump = score_walk::Dump::open(Path::new(&out), &head, top, docs)?;
        match walk.as_str() {
            "decode" => score_walk::walk_decode(&mut m, docs, &mut dump)?,
            "prompt" => score_prompt(&mut m, hp.rms_eps, docs, &mut dump)?,
            "warm" => {
                score_walk::walk_warm(&mut m, docs, &mut dump, |m, ids| Ok(Body::prompt(m, ids)?))?
            }
            other => {
                return Err(
                    format!("--score-path is decode, prompt or warm, got {other:?}").into(),
                );
            }
        }
        let end = format!("{:?}", m.body(WHAT)?.card_experts()).replace(' ', "");
        if end != cards {
            return Err(format!(
                "--score-docs: the card experts changed during the run, {cards} at the start and {end} at the end"
            )
            .into());
        }
        println!(
            "score: {} documents in {out}, card_experts={end} at both ends",
            docs.len()
        );
        return Ok(());
    }
    if let Some(at) = flag_value(&args, "--logits-at")? {
        let out = flag_value(&args, "--logits-out")?
            .ok_or("--logits-at writes to --logits-out <file>")?;
        let at: Vec<usize> = at.split(',').map(str::parse).collect::<Result<_, _>>()?;
        let steps = args.iter().any(|a| a == "--logits-steps");
        return logits_at(&mut m, &prompt, &at, steps, &out);
    }
    println!("prompt {} ids", prompt.len());
    let t = Instant::now();
    let mut ids = vec![Body::prompt(&mut m, &prompt)?];
    let first = t.elapsed();
    println!("step 0 {}", ids[0]);
    if let Some((lane, share)) = m.body_parts(WHAT)?.2.take_bulk_stats() {
        println!("bulk: {lane:?} {share:?}");
    }
    if let (_, Some(r)) = m.body_parts(WHAT)?.2.take_stream_records() {
        println!(
            "stream: picks={} admitted={} bytes={} pick_us={} backlog_us={} kept={} restored={} \
             return_us={} end_us={}",
            r.picks,
            r.admitted,
            r.bytes,
            r.pick_us,
            r.backlog_us,
            r.kept,
            r.restored,
            r.return_us,
            r.end_us
        );
    }
    if let Some(stats) = m.body_parts(WHAT)?.2.take_prompt_stats() {
        for r in bloomery_gpu_gates::record::prompt_stats(&stats) {
            r.print();
        }
    }
    let stats = levers.step_stats() && m.body(WHAT)?.host_tier().is_some();
    let probe =
        |m: &bloomery_gpu::GpuModel<Body>, prev: Option<&Probe>| match m.body(WHAT)?.host_tier() {
            Some(tier) => Probe::read(tier, m.gpu(), prev),
            None => Err("a probe of a load with no host tier".into()),
        };
    let mut probes = Vec::new();
    if stats {
        probes.push(probe(&m, None)?);
    }
    let sure = flag_value(&args, "--draft-sure")?
        .map(|s| {
            let (draft, verify) = s.split_once(',').unwrap_or((&s, &s));
            Ok::<_, std::num::ParseFloatError>((draft.parse::<f32>()?, verify.parse::<f32>()?))
        })
        .transpose()?;
    let host_at = |m: &bloomery_gpu::GpuModel<Body>| -> Result<_, bloomery_gpu_gates::GateError> {
        Ok(m.body(WHAT)?.host_tier().map(|tier| tier.stats()))
    };
    let host0 = host_at(&m)?;
    let frees0 = bloomery_gpu::waits::frees_waited();
    let late0 = threads::pool().stats().unstarted;
    m.body_parts(WHAT)?.2.log_residency(n + 1);
    let t = Instant::now();
    let mut walk = draft_mtp.map(|k| mistral5_mtp::MtpWalk::after_prompt(&m, ids[0], k));
    if let Some(w) = walk.as_mut() {
        if let Some((draft, verify)) = sure {
            w.sure =
                (draft > 0.0).then_some(bloomery_gpu_mistral5::body::walk::Sure { draft, verify });
        }
        w.trace = args.iter().any(|a| a == "--draft-trace").then(Vec::new);
        if let Some(h) = flag_value(&args, "--draft-head")? {
            m.body_parts(WHAT)?
                .2
                .draft_mut()?
                .set_head(match h.as_str() {
                    "rows" => bloomery_gpu::draft::DraftHead::Rows,
                    "full" => bloomery_gpu::draft::DraftHead::Full,
                    _ => return Err(format!("--draft-head is rows or full, got {h:?}").into()),
                })?;
        }
    }
    while let (Some(w), Some(k)) = (walk.as_mut(), draft_mtp)
        && ids.len() < n
    {
        let got = w.window(&mut m, ids[ids.len() - 1], (k, n - ids.len()))?;
        for id in got {
            println!("step {} {id}", ids.len());
            ids.push(id);
        }
    }
    let mut through = None;
    while ids.len() < n {
        let at = Instant::now();
        let next = m.step(&ids[ids.len() - 1..])?;
        if routes_to.is_some() {
            let (gpu, _, body) = m.body_parts(WHAT)?;
            routes.extend(body.read_taps(gpu.stream())?.ids);
        }
        if stats {
            let p = probe(&m, probes.last())?.timed(at.elapsed());
            probes.push(p);
        }
        // The first step waits for whatever the prompt left behind: what a user waits for the second id.
        through.get_or_insert_with(|| first + t.elapsed());
        println!("step {} {next}", ids.len());
        ids.push(next);
    }
    let steps = t.elapsed();
    let host1 = host_at(&m)?;
    let frees1 = bloomery_gpu::waits::frees_waited();
    let late1 = threads::pool().stats().unstarted;
    if stats {
        print_stats(&probes, 4);
    }
    let passes = m.body_parts(WHAT)?.2.take_residency_passes();
    if !passes.is_empty() {
        println!("{}", residency_line(&passes));
    }
    if let Some(path) = &routes_to {
        let bytes: Vec<u8> = routes
            .iter()
            .flat_map(|id| (*id as u16).to_le_bytes())
            .collect();
        std::fs::write(path, bytes)?;
        println!(
            "routes: {} ids of {} steps in {path}",
            routes.len(),
            ids.len() - 1
        );
    }
    for (p, kept) in walk.iter().flat_map(|w| w.trace.iter().flatten()) {
        let p: Vec<String> = p
            .iter()
            .map(|p| format!("{:.4}", p.unwrap_or(f32::NAN)))
            .collect();
        println!("mtp window p {} kept {kept}", p.join(" "));
    }
    if let Some(w) = &walk {
        println!(
            "mtp k={} windows={} kept={:?} tokens_per_window={:.3} accept {} (proposed {:?} kept {:?})",
            draft_mtp.unwrap_or(0),
            w.windows,
            &w.kept[1..],
            (ids.len() - 1) as f64 / w.windows.max(1) as f64,
            w.acc.line(),
            w.acc.proposed,
            w.acc.kept
        );
        let ms = w
            .spent
            .map(|d| d.as_secs_f64() * 1e3 / w.windows.max(1) as f64);
        println!(
            "mtp wall a window: drafts {:.3} ms, verify {:.3} ms, take-back {:.3} ms",
            ms[0], ms[1], ms[2]
        );
        if let (Some(a), Some(b)) = (host0, host1) {
            println!("mtp host a window: {}", host_line(&a, &b, w.windows));
        }
    } else if let (Some(a), Some(b)) = (host0, host1) {
        println!("host a step: {}", host_line(&a, &b, ids.len() - 1));
    }
    let gates = frees1.1 - frees0.1;
    println!(
        "frees gate: {gates} waits, mean {:.1} us; pool: {} workers a wait that a row pass ended without",
        (frees1.0 - frees0.0).as_secs_f64() * 1e6 / gates.max(1) as f64,
        (late1 - late0) / gates.max(1)
    );
    println!(
        "look: prompt of {} ids in {:.1} ms ({:.0} tok/s), {} steps in {:.1} ms ({:.1} tok/s, host \
         wall, not a measurement)",
        prompt.len(),
        first.as_secs_f64() * 1e3,
        prompt.len() as f64 / first.as_secs_f64(),
        ids.len() - 1,
        steps.as_secs_f64() * 1e3,
        (ids.len() - 1) as f64 / steps.as_secs_f64()
    );
    if let Some(t) = through {
        println!(
            "through: prompt and first step {:.1} ms",
            t.as_secs_f64() * 1e3
        );
    }
    if args.iter().any(|a| a == "--again") {
        m.reset()?;
        let t = Instant::now();
        let mut last = Body::prompt(&mut m, &prompt)?;
        let first = t.elapsed();
        let mut at = vec![last];
        let before = host_at(&m)?;
        m.body_parts(WHAT)?.2.log_residency(n + 1);
        let t = Instant::now();
        let mut step = None;
        while at.len() < n {
            last = m.step(&[last])?;
            step.get_or_insert_with(|| t.elapsed());
            at.push(last);
        }
        let steps = t.elapsed();
        let passes = m.body_parts(WHAT)?.2.take_residency_passes();
        if !passes.is_empty() {
            println!("again {}", residency_line(&passes));
        }
        if let (Some(a), Some(b)) = (before, host_at(&m)?) {
            println!("again host a step: {}", host_line(&a, &b, at.len() - 1));
        }
        if let Some((lane, share)) = m.body_parts(WHAT)?.2.take_bulk_stats() {
            println!("again bulk: {lane:?} {share:?}");
        }
        println!(
            "again: prompt of {} ids in {:.1} ms ({:.0} tok/s), {} steps in {:.1} ms ({:.1} tok/s; same ids: {}), through the first \
             step {:.1} ms, host wall, not a measurement",
            prompt.len(),
            first.as_secs_f64() * 1e3,
            prompt.len() as f64 / first.as_secs_f64(),
            at.len() - 1,
            steps.as_secs_f64() * 1e3,
            (at.len() - 1) as f64 / steps.as_secs_f64(),
            at == ids,
            (first + step.unwrap_or_default()).as_secs_f64() * 1e3
        );
    }
    if let Some(k) = draft_check {
        draft_check_run(&mut m, &prompt, ids.len(), k)?;
    }
    if let (Some(k), true) = (draft_mtp, mtp_check) {
        mtp_check_run(&mut m, &prompt, ids.len(), k)?;
    }
    Ok(())
}

/// The prompt walk of a score run: each document as prompt passes from a reset (more than eight rows, so the wide
/// products; one pass for a document within the pass's rows), each pass's readout rows through a head of eight rows at a
/// time, the last window overlapping so that each position is written once.
#[cfg(all(feature = "mistral5", feature = "hf"))]
fn score_prompt(
    m: &mut bloomery_gpu::GpuModel<bloomery_gpu_mistral5::body::Body>,
    eps: f32,
    docs: &[score_walk::Doc],
    dump: &mut score_walk::Dump,
) -> Result<(), bloomery_gpu_gates::GateError> {
    use bloomery_gpu::head::{Head, HeadNorm};
    use bloomery_gpu::{Pitched, dtod_2d};
    use bloomery_gpu_mistral5::body::Body;
    const WHAT: &str = "generate_mistral5 --score-path prompt";
    const M: usize = 8;
    if m.body(WHAT)?.bulk_bytes() != (0, 0) {
        return Err(format!(
            "{WHAT}: the bulk prompt is armed (BLOOMERY_BULK_PROMPT), and a bulk pass keeps its last readout row alone"
        )
        .into());
    }
    let n_vocab = m.n_vocab()?;
    let mut row = vec![0f32; n_vocab];
    let mut head: Option<Head> = None;
    let mut progress = score_walk::Progress::new(docs, dump.done);
    for (k, d) in docs.iter().enumerate().skip(dump.done) {
        let n = d.ids.len();
        let cap = m.body(WHAT)?.cap();
        // A pass shortened by one readout of M rows still holds one: `take - M` below.
        if cap <= 2 * M {
            return Err(format!(
                "{WHAT}: passes of {cap} rows: a pass holds at least {} (two readouts of {M})",
                2 * M + 1
            )
            .into());
        }
        if n <= M {
            return Err(format!(
                "{WHAT}: a document of {n} ids: a document holds at least {}",
                M + 1
            )
            .into());
        }
        m.reset()?;
        dump.seq(k, &d.ids)?;
        // A document past the pass's rows goes in as passes over the held state, none under M + 1 ids.
        let mut base = 0;
        while base < n {
            let mut take = (n - base).min(cap);
            if (1..=M).contains(&(n - base - take)) {
                take -= M;
            }
            Body::prompt(m, &d.ids[base..base + take])?;
            let (gpu, w, body) = m.body_parts(WHAT)?;
            let head = match &mut head {
                Some(h) => h,
                slot => slot.insert(Head::with_norm(gpu, w, eps, M, HeadNorm::Mixed)?),
            };
            let dim = body.n_embd();
            let mut written = 0;
            while written < take {
                let at = written.min(take - M);
                dtod_2d(
                    gpu.stream(),
                    (body.program().taps().readout, at * dim * 4),
                    (head.input_mut(), 0),
                    Pitched {
                        width: dim * 4,
                        rows: M,
                        dev_pitch: dim * 4,
                        host_pitch: dim * 4,
                    },
                )?;
                head.enqueue(gpu, w)?;
                head.tokens(gpu)?;
                let logits = head.logits_to_host(gpu)?;
                for r in written - at..M {
                    for (v, out) in row.iter_mut().enumerate() {
                        *out = logits[v * M + r];
                    }
                    let pos = base + at + r;
                    dump.row(k, pos, &row, d.ids.get(pos + 1).copied())?;
                }
                written = at + M;
            }
            base += take;
        }
        dump.close_seq()?;
        progress.doc("prompt", k, docs);
    }
    Ok(())
}

/// `--logits-at` ([the module's usage](self)).
#[cfg(all(feature = "mistral5", feature = "hf"))]
fn logits_at(
    m: &mut bloomery_gpu::GpuModel<bloomery_gpu_mistral5::body::Body>,
    prompt: &[u32],
    at: &[usize],
    steps: bool,
    out: &str,
) -> Result<(), bloomery_gpu_gates::GateError> {
    use bloomery_gpu_mistral5::body::Body;
    use std::io::Write as _;
    if at.is_empty()
        || !at.is_sorted_by(|a, b| a < b)
        || at[0] == 0
        || at[at.len() - 1] > prompt.len()
    {
        return Err(format!(
            "--logits-at {at:?}: ascending lengths of a prompt of {} ids",
            prompt.len()
        )
        .into());
    }
    let mut file = std::io::BufWriter::new(std::fs::File::create(out)?);
    let mut fed = 0;
    for &n in at {
        let id = if steps {
            let mut id = 0;
            for t in &prompt[fed..n] {
                id = m.step(&[*t])?;
            }
            fed = n;
            id
        } else {
            m.reset()?;
            Body::prompt(m, &prompt[..n])?
        };
        for v in m.logits()? {
            file.write_all(&v.to_le_bytes())?;
        }
        println!("logits at {n}: next {id}");
    }
    Ok(file.flush()?)
}

/// The process's resident set and its peak, in KiB, from `/proc/self/status` (`VmRSS`, `VmHWM`): the host cost of a load step.
#[cfg(all(feature = "mistral5", feature = "hf"))]
fn rss_kib() -> (u64, u64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |key: &str| {
        status
            .lines()
            .find_map(|l| {
                l.strip_prefix(key)?
                    .trim()
                    .strip_suffix("kB")?
                    .trim()
                    .parse()
                    .ok()
            })
            .unwrap_or(0)
    };
    (field("VmRSS:"), field("VmHWM:"))
}

/// The host tier's work between two readings of its counters, a call of `calls` (a step or a window).
#[cfg(all(feature = "mistral5", feature = "hf"))]
fn host_line(
    a: &bloomery_gpu::host::HybridStats,
    b: &bloomery_gpu::host::HybridStats,
    calls: usize,
) -> String {
    let per = |n: u64| n as f64 / calls.max(1) as f64;
    format!(
        "leg {:.3} ms over {:.1} services, {:.1} slots, stragglers {:.3} ms (worst {:.3}), parks {:.1}, go early {:.1}",
        per(b.leg_ns - a.leg_ns) / 1e6,
        per(b.served - a.served),
        per(b.host_slots - a.host_slots),
        per(b.straggle_ns - a.straggle_ns) / 1e6,
        b.straggle_max_ns as f64 / 1e6,
        per(b.parks_in_service - a.parks_in_service),
        per(b.go_early - a.go_early),
    )
}

/// The residency boundaries of a decode in one line: the flips made a boundary, those that landed and those whose copy was late,
/// the host's wait for a landing job's staging, and a boundary's host time with the part of it that issues the new copies.
#[cfg(all(feature = "mistral5", feature = "hf"))]
fn residency_line(
    passes: &[(
        bloomery_gpu::host::PassKind,
        bloomery_gpu::host::swap::PassReport,
    )],
) -> String {
    let at = |v: &mut Vec<u64>, q: usize| {
        v.sort_unstable();
        v[(v.len() - 1) * q / 100]
    };
    let mut made: Vec<u64> = passes.iter().map(|(_, r)| r.made as u64).collect();
    let mut wait: Vec<u64> = passes.iter().map(|(_, r)| r.wait_us).collect();
    let mut call: Vec<u64> = passes.iter().map(|(_, r)| r.boundary_us).collect();
    let mut issue: Vec<u64> = passes.iter().map(|(_, r)| r.issue_us).collect();
    let sum = |f: fn(&bloomery_gpu::host::swap::PassReport) -> u64| -> u64 {
        passes.iter().map(|(_, r)| f(r)).sum()
    };
    format!(
        "residency: {} boundaries, flips made {} (p50 {} p95 {} max {}), landed {} late {}, wait_us sum {} p95 {} max {}, \
         boundary_us p50 {} p95 {}, issue_us p50 {} p95 {}, bytes {}",
        passes.len(),
        sum(|r| r.made as u64),
        at(&mut made, 50),
        at(&mut made, 95),
        at(&mut made, 100),
        sum(|r| r.landed as u64),
        sum(|r| r.late as u64),
        sum(|r| r.wait_us),
        at(&mut wait, 95),
        at(&mut wait, 100),
        at(&mut call, 50),
        at(&mut call, 95),
        at(&mut issue, 50),
        at(&mut issue, 95),
        sum(|r| r.bytes),
    )
}

/// `--mtp-check` (module doc): from `prompt` as the load's pass, the greedy walk of `n` ids as
/// steps and as the next-token draft's windows of `k` drafts, the drafted one judged against the
/// plain one.
#[cfg(all(feature = "mistral5", feature = "hf"))]
fn mtp_check_run(
    m: &mut bloomery_gpu::GpuModel<bloomery_gpu_mistral5::body::Body>,
    prompt: &[u32],
    n: usize,
    k: usize,
) -> Result<(), bloomery_gpu_gates::GateError> {
    use bloomery_gpu_mistral5::body::Body;
    use mistral5_drafts::greedy_steps;
    const WHAT: &str = "generate_mistral5 --mtp-check";
    let mut start = |m: &mut bloomery_gpu::GpuModel<Body>| {
        m.reset()?;
        Body::prompt(m, prompt)
    };
    let plain = greedy_steps(m, &mut start, n)?;
    let (got, acc) = mistral5_mtp::greedy_mtp(m, &mut start, n, (k, None))?;
    let diff = got.ids.iter().zip(&plain.ids).position(|(a, b)| a != b);
    let same = got.logits.len() == plain.logits.len()
        && got
            .logits
            .iter()
            .zip(&plain.logits)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    println!(
        "mtp-check k={k} windows={} kept={:?} ids={n} first_diff={} next_step_bits={same} accept {}",
        got.windows,
        &got.kept[1..],
        diff.map_or("none".to_owned(), |d| d.to_string()),
        acc.line()
    );
    if let Some(d) = diff {
        return Err(format!(
            "{WHAT}: the drafted walk left the plain ids at index {d}: {} against {}",
            got.ids[d], plain.ids[d]
        )
        .into());
    }
    if !same {
        return Err(format!(
            "{WHAT}: the step after the drafted walk is not the plain walk's bit for bit"
        )
        .into());
    }
    Ok(())
}

/// `--draft-check K` (module doc): from `prompt` as the load's pass, the greedy walk of `n` ids as
/// steps and as verifies of `K + 1` rows, the drafted one judged against the plain one.
#[cfg(all(feature = "mistral5", feature = "hf"))]
fn draft_check_run(
    m: &mut bloomery_gpu::GpuModel<bloomery_gpu_mistral5::body::Body>,
    prompt: &[u32],
    n: usize,
    k: usize,
) -> Result<(), bloomery_gpu_gates::GateError> {
    use bloomery_gpu_mistral5::body::Body;
    use mistral5_drafts::{greedy_drafted, greedy_steps};
    use std::time::Instant;
    const WHAT: &str = "generate_mistral5 --draft-check";
    let mut start = |m: &mut bloomery_gpu::GpuModel<Body>| {
        m.reset()?;
        Body::prompt(m, prompt)
    };
    let plain = greedy_steps(m, &mut start, n)?;
    let t = Instant::now();
    let got = greedy_drafted(m, &mut start, &plain.ids, k)?;
    let wall = t.elapsed();
    let diff = got.ids.iter().zip(&plain.ids).position(|(a, b)| a != b);
    let same = got.logits.len() == plain.logits.len()
        && got
            .logits
            .iter()
            .zip(&plain.logits)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    println!(
        "draft-check k={k} windows={} kept={:?} ids={n} tokens_per_window={:.3} first_diff={} \
         next_step_bits={same} wall_ms={:.1} (the prompt pass and the walk, host wall, not a \
         measurement)",
        got.windows,
        &got.kept[1..],
        (n - 1) as f64 / got.windows.max(1) as f64,
        diff.map_or("none".to_owned(), |d| d.to_string()),
        wall.as_secs_f64() * 1e3
    );
    if let Some(d) = diff {
        return Err(format!(
            "{WHAT}: the drafted walk left the plain ids at index {d}: {} against {}",
            got.ids[d], plain.ids[d]
        )
        .into());
    }
    if !same {
        return Err(format!(
            "{WHAT}: the step after the drafted walk is not the plain walk's bit for bit"
        )
        .into());
    }
    Ok(())
}

/// The plan inputs of `header` for passes of `rows` rows (and a next-token draft verifying up to
/// `verify_rows` rows) with the host room `--room` names (`read`, the default, or `given`).
#[cfg(all(feature = "mistral5", feature = "hf"))]
fn plan_inputs_of(
    header: &gguf::Split,
    args: &[String],
    rows: usize,
    verify_rows: Option<usize>,
) -> Result<model::arch::mistral5::place::PlanInputs, bloomery_gpu_gates::GateError> {
    use model::arch::mistral5::place::{plan_inputs, plan_inputs_drafted};
    use model::placement::workstation::{self, HostRead, PLAN_ROOM};
    let mut inputs = match verify_rows {
        Some(v) => plan_inputs_drafted(header, rows, v)?,
        None => plan_inputs(header, rows)?,
    };
    inputs.room = match flag_value(args, "--room")?.as_deref().unwrap_or("read") {
        "read" => workstation::host_available_read()?,
        "given" => (PLAN_ROOM, HostRead::Given),
        other => return Err(format!("--room is read or given, got {other:?}").into()),
    };
    Ok(inputs)
}

/// The plan of `inputs` on `machine` at `ctx` positions under the card budget lever, printed (the
/// plan record, the needs and the card's experts a block), with the host levers a load takes. With
/// no rank named and not `id_order`, a plan that puts routed experts on the card takes the shipped
/// rank where it fits the model (module doc); the card's counts are the rank's either way (a rank
/// orders the ids, the budget sets how many).
#[cfg(all(feature = "mistral5", feature = "hf"))]
fn print_plan<'a>(
    inputs: &'a model::arch::mistral5::place::PlanInputs,
    machine: &'a model::placement::Machine,
    (ctx, id_order): (usize, bool),
    levers: &bloomery_levers::Levers,
) -> Result<(model::placement::Plan<'a>, bloomery_levers::HostCfg), bloomery_gpu_gates::GateError> {
    use bloomery_gpu_gates::{need, record};
    let mut place = model::placement::PlanLevers::from_levers(levers)?;
    if place.expert_rank.is_none() && !id_order {
        let by_id = inputs.plan(machine, u64::try_from(ctx)?, &place)?;
        if by_id.n_l.iter().any(|&n| n > 0) {
            model::arch::mistral5::place::ship(&inputs.model, &mut place)?;
        }
    }
    let plan = inputs.plan(machine, u64::try_from(ctx)?, &place)?;
    record::plan("mistral5", machine, &plan).eprint();
    need::print(&plan, 0, 0, true)?;
    let card: u64 = plan.n_l.iter().sum();
    eprintln!(
        "plan card_experts_per_block={:?} card_experts={card} host_experts={} nvme_bytes={} \
         host_room={} prompt_reserve={} ctx={ctx}",
        plan.n_l, plan.host.experts, plan.nvme_bytes, inputs.room.0, inputs.prompt_reserve
    );
    Ok((plan, levers.host()))
}
