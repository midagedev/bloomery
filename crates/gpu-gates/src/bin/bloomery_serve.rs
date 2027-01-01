//! `bloomery-serve` — one server binary, one seat a model: `--model WORD` picks the seat, WORD one of
//! the table's (`serve_seats::SEATS`) or `decide` (`serve_seats`, the shared seat modules), every other flag the seat's own,
//! parsed by the seat's own parser, so each seat's flag set is exactly its
//! per-model binary's. The
//! word is optional with a model file: with none, the file's architecture
//! picks the seat, and a bare start or `--help` prints [`drive::models`],
//! one line a seat with a working `--hf` example.
//!
//!     bloomery-serve [--model WORD]
//!                    [-m PATH | --model-file PATH | --hf <repo>[@<rev>][:<quant>]]
//!                    [--head <weights> [--head-config <file>]]
//!                    [--config FILE] <the seat's own flags>
//!     bloomery-serve --version
//!
//! `--config FILE` reads the start's settings from one JSON object, each key a flag's name
//! (`bloomery_gpu_gates::serve_config`): its flags join the command line's before anything else
//! reads them, and a flag the command line gives replaces the file's.
//!
//! Every start prints one line on stderr before the load begins
//! ([`drive::FIRST_START`]): a first start on a new card can compile the GPU
//! code for it, which takes tens of seconds (an archive that carries the
//! compiled code skips it).
//!
//! The model file is `-m` (`--model-file`), the first shard of a split
//! set; `--hf` fetches a Hugging Face repo's GGUF set by its quant tag into
//! the cache (`$BLOOMERY_CACHE`, else `~/.cache/bloomery/hf`), its `hf`
//! records on stderr, and opens its first shard (a listing the network
//! refuses or the hub answers busy or down, and every start under
//! `HF_HUB_OFFLINE`, leaves the cache's one verified set of that quant to
//! stand in, after an `hf offline` record); with neither, `--model NAME` picks a catalog
//! model's file, and llama-server's `LLAMA_ARG_MODEL` and `LLAMA_ARG_HF_REPO` name it as the
//! flags do. The gates' `$BLOOMERY_REF_MODEL`, which `tools/box.sh` exports into every box
//! command, names no model here (`bloomery_gpu_gates::model_file::ignore_reference`); a start
//! that names none is refused by name. A model named twice — a flag given twice, `-m` beside
//! `--hf` — is refused by name (`bloomery_gpu_gates::model_file`).
//! A decision model is named by its head, not by its architecture
//! (`serve::decide::pick`): `--head`, or a `--hf` repo whose model card
//! names a decision row's head repo as the model it quantizes, picks the
//! decide seat (`serve_seats::decide`); so does a model file that carries
//! its head, by its `<arch>.decision.type` (lev: the file's own head, no
//! flag) or its `clef` architecture; `--head` beside a generative seat's
//! `--model` is refused by name, and so is `--model decide` with no head,
//! and a file whose decision type no row serves (`kev`).
//! Otherwise, with no `--model`, the architecture of the file's first shard
//! picks the seat: each row of `serve_seats::SEATS` says which architectures
//! its seat serves (`serve_seats::Serves`), the host seat taking `deepseek2`;
//! a dense qwen35 file a generative seat serves generates with or without
//! `--model qwen3`. The host seat also takes a file a card seat serves when no
//! card is visible or llama-server's `-dev none`/`-ngl 0` asks for the host,
//! and refuses by name (65, the coverage list) a file the host engine cannot
//! run. With no model word a file keeps the decision selection rules: a file with no head
//! that no generative seat serves is refused by name, saying what would seat it (`--head`, a row's `--hf`
//! repo, or a file that carries its head); a
//! file whose architecture no seat serves is refused by name listing the
//! seat words, or, when the model reader describes it, listing what no
//! program runs of it (`model::arch::coverage::check`, as the plans refuse
//! it); a file whose architecture does not match an explicit
//! `--model` is refused by name before any load.
//! `--version` prints this crate's version and the build's commit and exits.
//! `--embd-model FILE` or `--embd-hf <repo>[:<quant>]` names an embedding
//! model the server holds beside a generative seat's model for its embeddings routes
//! (`bloomery_gpu_gates::side_seat`): read and seated before the chat model's plan, which holds
//! its bytes when it sits on the stage card, and loaded after the chat model. A file of an
//! embedding architecture given as `-m` is refused by name. The decide seat answers its row's
//! POST routes and no embeddings route, so an embedding model beside it is refused by name.
//! EmbeddingGemma 2's row opens the encoder on the seat card;
//! its pass owns the output projection and mean pooling, and the HTTP layer cuts and normalizes.
//!
//! llama-server's placement flags (`-dev`, `-sm`, `-mg`, `-ts`, `-ngl`, `--cpu-moe`, `-fit`, `-fitt`,
//! `-devd` and kin) and the `LLAMA_ARG_*` variables of all but `-devd` are read once the seat is known
//! (`bloomery_gpu_gates::llama_launch`, the start every launcher takes): the cards they
//! name become the `--place` word the seat parses, the levers they are are handed over in place of the
//! environment's before the seat reads its own, a line on stderr says each reading, and a flag bloomery has no
//! thing for is refused by name; `--place` beside any of them is refused. `--list-devices` prints
//! the devices as llama-server does and exits before a model is read.
//!
//! Two checks run before anything is fetched or loaded, each a named refusal
//! (`serve::preflight`): first of all, on a CPU that does not run the
//! release's x86-64-v3 host code, `cpu_gate` prints what it lacks and ends as
//! the class `no-device` (status 69, with its `error` event); after
//! `--version`, `--help` and the arguments' check below, a driver below R580
//! (CUDA 13), or one whose `libcuda.so.1` does not load, ends the start with
//! what it reported; a start whose file picks its seat, or that names the host
//! seat, goes on without a driver (the host seat takes it, and a card seat's
//! file is refused for the driver once the seat is known).
//!
//! The arguments are checked as far as that needs no model, card or network before the driver is
//! asked and before `--hf` fetches anything (`drive::early_named`): with `--model WORD`, `--help` or `-h`
//! prints the seat's usage, `--levers` its lever table, and a flag, value or lever the seat refuses
//! ends the start with the seat's own refusal; beside llama-server's placement flags, whose levers
//! are known once the cards are read, the levers wait for the seat's run. A `--head` selects the
//! decide seat; without it or `--model`, the model file picks the seat: arguments every seat
//! refuses end the start there, and arguments only some seats refuse read the `--hf` repo's
//! listing and the architecture of the file it would fetch (a set's first shard's header by HTTP
//! Range, a checkpoint's `config.json`) and end the start when the seats that may serve it refuse
//! them (`drive::any_seat`), each refusal once with the seats that give it; a repo that cannot be
//! read that way (`HF_HUB_OFFLINE`, no network) leaves the arguments to the picked seat, which
//! reads them again once the file is known. What needs the rest of the model (its context, its
//! draft) is checked after the fetch.
//!
//! An agent starts the server by a model's name, the way `docs/agents.md` says: `--model
//! NAME[:VARIANT]` (a catalog model by its name, an alias or its seat word, `hf::catalog`) picks
//! the row of the model that holds on this machine, fetches it at its pinned commit (`--revision
//! REV` reads another) and starts it; `--recommend` does that pick for every model and prints it,
//! `--dry-run` for one, each with `--json` as one document on stdout (`--recommend --events` as
//! one line a model, each printed as its pick is decided; the rows are picked side by side,
//! `BLOOMERY_PICK_JOBS` plan children at once; a document and a dry run also say what fits the
//! machine with nothing else holding its room, `machine_pick`, `bloomery.recommend/2`);
//! `--plan --json` ends with
//! the plan as one JSON line (`bloomery_gpu_gates::start`). The start's events are JSON lines on
//! stdout (`serve::event`: `pick`, `bound`, `ready`, `error`, `stopped`), its listener answers
//! `/health` 503 `loading` from before the fetch, and every refusal ends with the status of
//! `serve::exit::Code`. `--help` and a bare start print the usage on stdout and exit 0.
//!
//! Each seat's flags, records, `/props` fields and exit codes are its
//! module's doc; `bloomery-serve-ds41` and `bloomery-serve-qwen38` are this
//! binary's ds41 and qwen38 seats alone.

#[cfg(feature = "glm5next")]
fn main() -> std::process::ExitCode {
    // Before any x86-64-v3 code: `drive::run` is not inlined, so `main` holds
    // nothing but the two calls.
    #[cfg(target_arch = "x86_64")]
    serve::preflight::cpu_gate("bloomery-serve");
    drive::run()
}

// The seats this binary serves, and the shared files the ds41 seat names at
// the crate root (`crate::dspark` and kin).
#[cfg(feature = "glm5next")]
#[path = "shared/serve_seats/mod.rs"]
mod serve_seats;

// The GLM seat's placement word and tier batch bytes (`crate::glm_place`).
#[cfg(feature = "glm5next")]
#[path = "shared/glm5next_place.rs"]
mod glm_place;

// The decide seat's qwen35 backbone open (`crate::qwen35_open`) and Clef's
// row's own part (`crate::clef_seat`).
#[cfg(feature = "clef")]
#[path = "shared/qwen35_open.rs"]
#[allow(
    dead_code,
    reason = "the seat opens the backbone only; the ids reader serves clef_hidden"
)]
mod qwen35_open;

#[cfg(feature = "clef")]
#[path = "shared/clef_seat.rs"]
mod clef_seat;

// lev's row's own part (`crate::lev_seat`).
#[cfg(feature = "clef")]
#[path = "shared/lev_seat.rs"]
mod lev_seat;

// Nemotron 3.5 Decision's row's own part and body (`crate::nemotron_decision_seat`).
#[cfg(feature = "clef")]
#[path = "shared/nemotron_decision_seat.rs"]
mod nemotron_decision_seat;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_serve_levers.rs"]
mod serve_levers;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_dspark.rs"]
mod dspark;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_draft.rs"]
mod draft;

// The qwen3 seat's draft opens through the same HF reader the dspark gates use
// (`crate::dspark_hf`) and its verify capture records nothing (`crate::quiet`).
#[cfg(feature = "deepseek41")]
#[path = "shared/dspark_hf.rs"]
#[allow(
    dead_code,
    reason = "the serve seat opens a draft; the gate-only readers stay unused here"
)]
mod dspark_hf;

#[cfg(feature = "deepseek41")]
#[path = "shared/quiet.rs"]
#[allow(
    clippy::duplicate_mod,
    reason = "each binary includes the shared log by path; a seat binary may reach it twice"
)]
mod quiet;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_place.rs"]
mod place;

#[cfg(feature = "glm5next")]
mod drive {
    use std::cell::RefCell;
    use std::ffi::OsString;
    use std::path::Path;
    use std::process::ExitCode;
    use std::sync::OnceLock;

    use bloomery_gpu_gates::serve_config::SOURCE_FLAGS;
    use bloomery_gpu_gates::side_seat;
    use bloomery_gpu_gates::start::{self, Refusal};
    use bloomery_gpu_gates::{
        GateError, gpu_census, llama_launch, llama_place, model_file, ref_model_path, serve_config,
    };
    use gguf::Split;
    use hf::catalog::{self, CatalogError, CatalogRef, Outcome};
    use serde_json::{Value, json};
    use serve::ServeError;
    use serve::decide::Ask;
    use serve::event::{self, Event};
    use serve::exit::Code;
    use serve::listener::{Phase, Progress};

    use crate::serve_seats::{Check, Run, SEATS, Seat, Serves, decide};

    const NAME: &str = "bloomery-serve";

    /// The first line of `--help` and of a bare start: what an agent runs to learn what this
    /// machine serves, and how it starts one.
    const LEAD: &str = "bloomery-serve: run `bloomery-serve --recommend --json` to see what this \
                        machine can serve, then `bloomery-serve --model NAME` to start it \
                        (docs/agents.md)";

    /// The usage line: the seat words come from the seat table.
    fn usage() -> String {
        let words: Vec<&str> = Model::all().map(Model::word).collect();
        format!(
            "usage: bloomery-serve [--model NAME[:VARIANT]|{}|{}] \
             [--config FILE] [--revision REV] [--recommend] [--dry-run] [--json] [--events] \
             [-m PATH | --model-file PATH | --hf <repo>[@<rev>][:<quant>]] [--head <weights> \
             [--head-config <file>]] [--embd-model FILE | --embd-hf \
             <repo>[@<rev>][:<quant>]] [--embd-ctx N] [--embd-cache-bytes N] [--embd-mmproj FILE | \
             --embd-no-mmproj] [--embd-image-min-tokens N] [--embd-image-max-tokens N] \
             <the chosen seat's own flags, as that seat takes them> \
             [llama-server's placement flags: -dev, -sm, -mg, -ts, -ngl, \
             --cpu-moe, -fit, -fitt, -devd] | --list-devices | --support [--json] | --version\n  \
             --dry-run [--json]  the pick of --model NAME and what a start would run, downloads \
             nothing; it exits as the start would: 82 (disk-short) for a pick the models volume \
             cannot take, printed with no `start`, and the refusal's code when nothing fits",
            words.join("|"),
            serve::decide::WORD
        )
    }

    /// The first line of the models table, above one line a model of each seat.
    const MODELS_HEAD: &str = "\
models (the --model word is optional with a model file: the file's architecture picks the seat)";

    /// The decide seat's lines of the models table: a decision model is named by its head, not by an
    /// architecture, so the seat table holds none.
    const DECIDE_MODELS: [&str; 2] = [
        "  decide  a decision model by its head --hf bartowski/Cloudflare_clef-flash-GGUF:Q5_K_M",
        "  decide  a decision model in its file --hf ggml-org/lev-GGUF:Q4_K_M",
    ];

    /// One line a model, printed beside [`usage`] on `--help` and a bare start: the seat word, what
    /// it serves, and a working example of it. Plain lines, one model each, so a gate can pin them:
    /// the header, each seat's lines in the table's order, then the decide seat's.
    fn models() -> String {
        let seats = Model::all().flat_map(|m| m.0.models.iter().copied());
        std::iter::once(MODELS_HEAD)
            .chain(seats)
            .chain(DECIDE_MODELS)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// What every start prints on stderr before the load begins: the claim
    /// holds for every start (a start cannot know whether it is the card's
    /// first).
    const FIRST_START: &str = "bloomery-serve: a first start on a new card can compile the \
                               GPU code for it (tens of seconds); later starts take seconds";

    /// The spellings of the model path flag.
    const PATH_FLAGS: &[&str] = &["-m", "--model-file"];

    /// A generative seat, one a `--model` word: a row of the seat table ([`SEATS`]).
    #[derive(Clone, Copy)]
    struct Model(&'static Seat);

    impl PartialEq for Model {
        fn eq(&self, other: &Model) -> bool {
            self.0.word == other.0.word
        }
    }

    impl Eq for Model {}

    impl std::fmt::Debug for Model {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(self.0.word)
        }
    }

    /// A `--model` word: a generative seat's, or the decide seat's.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Word {
        Seat(Model),
        Decide,
    }

    impl Word {
        fn parse(v: &str) -> Result<Word, GateError> {
            if v == serve::decide::WORD {
                return Ok(Word::Decide);
            }
            match Model::all().find(|m| m.word() == v) {
                Some(seat) => Ok(Word::Seat(seat)),
                None => Err(format!("--model is {}, not {v}", words_or()).into()),
            }
        }

        fn word(self) -> &'static str {
            match self {
                Word::Seat(m) => m.word(),
                Word::Decide => serve::decide::WORD,
            }
        }
    }

    impl Model {
        /// Every generative seat, in the table's order.
        fn all() -> impl Iterator<Item = Model> + Clone {
            SEATS.iter().map(Model)
        }

        /// The host seat: the file served on the CPU alone, no card in the plan
        /// (`serve_seats::host_seat`).
        fn host() -> Model {
            Model::all()
                .find(|m| m.is_host())
                .expect("the seat table holds the host seat")
        }

        /// Whether this is the host seat, the one seat the launcher's host ask is placed for
        /// ([`llama_place::HOST_SEAT`]).
        fn is_host(self) -> bool {
            self.word() == llama_place::HOST_SEAT
        }

        /// Whether the seat serves a file by what its description runs, not by an architecture
        /// string: the seat that takes a decision row's backbone file as a generative model.
        fn by_description(self) -> bool {
            matches!(self.0.serves, Serves::File(_))
        }

        /// The seat's word, as errors and the usage name it.
        fn word(self) -> &'static str {
            self.0.word
        }

        /// Whether the file whose first shard is `file` is this seat's ([`Model::serves_arch`]).
        fn serves(self, file: &Split) -> bool {
            let arch = file.architecture().unwrap_or("<missing>");
            self.serves_arch(arch, Some(file)) == Some(true)
        }

        /// Whether a file of the `general.architecture` `arch` is this seat's, by the seat's row
        /// ([`Serves`]). A seat that serves a file by what its description runs answers `None`
        /// without the first shard `file`.
        fn serves_arch(self, arch: &str, file: Option<&Split>) -> Option<bool> {
            self.0.serves.of(arch, file)
        }
    }

    /// The flags of the agent contract, taken out before any seat parses the rest.
    #[derive(Debug, Default, PartialEq, Eq)]
    struct Agent {
        /// `--json`: the result as one JSON document (`--recommend`, `--dry-run`) or line
        /// (`--plan`) on stdout.
        json: bool,
        /// `--dry-run`: the pick of a start by name, then stop before any download.
        dry_run: bool,
        /// `--recommend`: the pick for every model of the catalog, then stop.
        recommend: bool,
        /// `--events`: `--recommend` as `bloomery.event/1` lines (`machine`, a `model` a row as it
        /// is decided, `done`) instead of one document.
        events: bool,
        /// `--revision`: read the picked repos at this revision instead of the rows' commits.
        revision: Option<String>,
    }

    /// `args` with the agent contract's flags taken out, and what they said.
    fn take_agent(args: &[String]) -> Result<(Agent, Vec<String>), GateError> {
        let (valued, rest) = llama_launch::take_serve_args(args, &["--revision"]);
        let mut agent = Agent::default();
        let mut kept = Vec::new();
        for (flag, value) in llama_launch::serve_args(&rest) {
            match flag.as_str() {
                "--json" => agent.json = true,
                "--dry-run" => agent.dry_run = true,
                "--recommend" => agent.recommend = true,
                "--events" => agent.events = true,
                _ => {
                    kept.push(flag.clone());
                    kept.extend(value.cloned());
                }
            }
        }
        let mut it = valued.iter();
        while it.next().is_some() {
            let v = it
                .next()
                .ok_or_else(|| Refusal::new(Code::Usage, "--revision needs a value"))?;
            agent.revision = Some(v.clone());
        }
        Ok((agent, kept))
    }

    /// What a `--model` value names: a seat's word, a catalog model, or both (a model by its seat
    /// word).
    type Named = (Option<Word>, Option<CatalogRef>);

    /// The `--model` value `v`: a catalog model by its name, alias or seat word with an optional
    /// `:VARIANT` ([`CatalogRef::parse`]), else a seat word. A value that is an existing path is
    /// refused naming `-m`; any other value is refused listing the catalog's names and the seat
    /// words.
    fn name_of(v: &str) -> Result<Named, GateError> {
        if std::path::Path::new(v).exists() {
            return Err(Refusal::new(
                Code::Usage,
                format!(
                    "--model {v} is an existing path: --model takes a catalog model's name or a \
                     seat word, and a model file is -m {v}"
                ),
            )
            .offering(&["-m", v])
            .into());
        }
        match CatalogRef::parse(v) {
            Ok(target) => Ok((Some(Word::parse(target.model.seat)?), Some(target))),
            Err(CatalogError::UnknownModel { names, .. }) => match Word::parse(v) {
                Ok(word) => Ok((Some(word), None)),
                Err(_) => Err(Refusal::new(
                    Code::Usage,
                    format!(
                        "--model {v} is no model of the catalog and no seat word; the catalog's \
                         models: {}; the seat words: {}",
                        names.join(", "),
                        seat_words()
                    ),
                )
                .offering(&["--recommend", "--json"])
                .into()),
            },
            Err(e) => Err(Refusal::new(Code::Usage, e.to_string()).into()),
        }
    }

    /// `args` with every `--model V` pair taken out: the last pair's word and catalog model and
    /// the rest. `--model` with no value is refused by name.
    fn take_model(args: &[String]) -> Result<(Named, Vec<String>), GateError> {
        let mut named: Named = (None, None);
        let (selected, rest) = llama_launch::take_serve_args(args, &["--model"]);
        let mut it = selected.iter();
        while it.next().is_some() {
            let v = it.next().ok_or_else(|| {
                Refusal::new(
                    Code::Usage,
                    format!(
                        "--model needs a value (a catalog model's name, or {}): {}",
                        words_or(),
                        usage()
                    ),
                )
            })?;
            named = name_of(v)?;
        }
        Ok((named, rest))
    }

    /// The model source parser receives model options without mistaking other values for flags.
    fn take_source(args: &[String]) -> Result<(hf::source::Flags, Vec<String>), GateError> {
        let (selected, rest) = llama_launch::take_serve_args(args, SOURCE_FLAGS);
        let (model, _) = model_file::take(&selected, PATH_FLAGS)?;
        Ok((model, rest))
    }

    /// The head parser receives only head flags, preserving values of the seat's other options.
    fn take_head(args: &[String]) -> Result<(serve::decide::HeadFlags, Vec<String>), GateError> {
        let (selected, rest) = llama_launch::take_serve_args(args, &["--head", "--head-config"]);
        let (head, _) = serve::decide::take_head(&selected)?;
        Ok((head, rest))
    }

    /// Every seat's word, in [`usage`]'s order, as the refusal of a file no
    /// seat serves lists them.
    fn seat_words() -> String {
        Model::all()
            .map(Model::word)
            .chain([serve::decide::WORD])
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The same words as a sentence's list: `a, b or decide`.
    fn words_or() -> String {
        let words: Vec<&str> = Model::all().map(Model::word).collect();
        format!("{} or {}", words.join(", "), serve::decide::WORD)
    }

    /// The refusal of a start that finds no card in view and whose file only a card seat serves
    /// (`seat`): the card reading's cause first ([`serve::preflight::no_card`]: what
    /// `CUDA_VISIBLE_DEVICES` asked for, what `nvidia-smi` lists past it), then the host seat's own
    /// refusal of the file as the detail ([`crate::serve_seats::host_seat::refusal`]); the class is
    /// `no-device` (69): the card is what is missing, not a feature of the file.
    fn no_card_refusal(
        path: &Path,
        split: &Split,
        seat: Model,
        census_error: Option<&GateError>,
    ) -> Refusal {
        let mask = std::env::var_os("CUDA_VISIBLE_DEVICES");
        let mask = mask.as_ref().map(|m| m.to_string_lossy());
        let listed = gpu_census::listed().and_then(|text| serve::preflight::listed_cards(&text));
        let error = census_error.map(ToString::to_string);
        let cause = serve::preflight::no_card(&serve::preflight::NoCard {
            census_error: error.as_deref(),
            mask: mask.as_deref(),
            listed: listed.as_deref(),
        });
        caused_by(
            &cause,
            seat,
            crate::serve_seats::host_seat::refusal(path, split),
        )
    }

    /// `host`, the host seat's refusal of a file a card seat serves, under `cause` (why no card is in
    /// view): the cause opens the message and the host's own words (its list of what the host engine
    /// runs none of) follow as the detail. The class is `no-device`, not the host's `unsupported`:
    /// the file is served, by a card seat, and the missing card is what a user fixes.
    fn caused_by(cause: &str, seat: Model, host: Refusal) -> Refusal {
        Refusal {
            code: Code::NoDevice,
            message: format!(
                "{cause}; --model {} serves this file on a card, and the host seat cannot stand in: {}",
                seat.word(),
                host.message
            ),
            ..host
        }
    }

    /// The seat the model file's ([`ref_model_path`]) first shard holds: the one
    /// generative seat that serves the file ([`Model::serves`]). A file of a decision
    /// row's backbone (`qwen35`, Clef's) here has no head: a generative seat
    /// that serves it takes it, saying on stderr what a decision model needs,
    /// and one no seat serves is refused by [`serve::decide::no_head`], which
    /// says what would seat it. Any other file, and a shard that names no architecture, is refused by name
    /// listing the seat words; an explicit seat word that is not the file's seat is
    /// refused naming the file's. A file the Qwen3.5 body runs (Qwen3.6, a dense
    /// `llama` trunk) is the qwen3 seat's. The host seat takes the file when the
    /// placement flags ask for it (`ask`, `-dev none` or `-ngl 0`), when no card is
    /// visible and the start named no card seat, and when it is asked for by name;
    /// its own coverage check then refuses a file the host engine cannot run. A
    /// card seat asked for by name beside the ask is refused by name.
    fn seat_of_file(word: Option<Word>, ask: Option<&str>) -> Result<Model, GateError> {
        let generative = matches!(word, Some(Word::Seat(m)) if m.by_description());
        let path = ref_model_path()?;
        model_file::with_header(&path, |split| {
            let seat = match split.architecture() {
                Some(a) if side_seat::row(a).is_some() => {
                    return Err(Refusal::new(
                        Code::Unsupported,
                        format!(
                            "{} is a {a} file, an embedding model: serve it beside a chat model \
                             with --embd-model",
                            path.display()
                        ),
                    )
                    .into());
                }
                Some(a)
                    if !generative
                        && decide::ROWS.iter().any(|r| r.backbones.contains(&a))
                        && !Model::all().any(|m| m.serves(split)) =>
                {
                    return Err(Refusal::new(
                        Code::Unsupported,
                        format!(
                            "{}: {}",
                            path.display(),
                            serve::decide::no_head(a, decide::ROWS)
                        ),
                    )
                    .into());
                }
                Some(a) => {
                    if !generative && decide::ROWS.iter().any(|r| r.backbones.contains(&a)) {
                        eprintln!(
                            "{NAME}: {} is a {a} file with no head: it serves as a generative \
                             model; a decision model takes --head <weights> or the --hf repo \
                             that names its head",
                            path.display()
                        );
                    }
                    let seat = match word {
                        Some(Word::Seat(host)) if host.is_host() => host,
                        Some(Word::Seat(card)) => {
                            if let Some(ask) = ask {
                                return Err(Refusal::new(
                                    Code::Usage,
                                    format!(
                                        "--model {} beside {ask}: the flags ask for the host, and \
                                         the host seat is --model host",
                                        card.word()
                                    ),
                                )
                                .offering(&["--model", "host"])
                                .into());
                            }
                            Model::all().find(|m| m.serves(split)).ok_or_else(|| {
                                Refusal::new(Code::Unsupported, no_seat(&path, split, a))
                                    .offering(&["--recommend", "--json"])
                            })?
                        }
                        _ if ask.is_some() => Model::host(),
                        _ => {
                            let card = Model::all().find(|m| m.serves(split));
                            // A census that cannot be read (a driver the start chose to go on
                            // without, at its driver door) is no card in view, not a refusal here.
                            match gpu_census::census() {
                                Ok(census) if !census.is_empty() => card.ok_or_else(|| {
                                    Refusal::new(Code::Unsupported, no_seat(&path, split, a))
                                        .offering(&["--recommend", "--json"])
                                })?,
                                census => match card {
                                    Some(seat) if !seat.is_host() => {
                                        return Err(no_card_refusal(
                                            &path,
                                            split,
                                            seat,
                                            census.as_ref().err(),
                                        )
                                        .into());
                                    }
                                    _ => Model::host(),
                                },
                            }
                        }
                    };
                    if let Some(Word::Seat(word)) = word
                        && !word.is_host()
                        && !word.serves(split)
                    {
                        return Err(Refusal::new(
                            Code::Usage,
                            format!(
                                "--model {} on {}, a {a} file, which serves --model {}",
                                word.word(),
                                path.display(),
                                seat.word()
                            ),
                        )
                        .offering(&["--model", seat.word()])
                        .into());
                    }
                    seat
                }
                None => {
                    return Err(Refusal::new(
                        Code::Unsupported,
                        format!(
                            "{}: the first shard names no architecture; the seats are --model {}",
                            path.display(),
                            seat_words()
                        ),
                    )
                    .into());
                }
            };
            Ok(seat)
        })?
    }

    /// The seats a start with no `--model` and no `--head` may come to on a file whose
    /// `general.architecture` is `arch` and decision type `decision`, both read before the fetch:
    /// the decide seat alone for a file that carries a decision row's head
    /// ([`serve::decide::pick`]); else the generative seat the architecture names
    /// ([`Model::serves_arch`]), or the seats that take a file by its description, and
    /// beside it the decide seat when the architecture is a row's backbone, which the repo's card
    /// may seat there.
    fn seats_of(arch: &str, decision: Option<&str>) -> Vec<Word> {
        if decision.is_some() || decide::ROWS.iter().any(|r| r.in_file_arch(arch)) {
            return vec![Word::Decide];
        }
        let named = |want| Model::all().filter(move |m| m.serves_arch(arch, None) == want);
        let mut seats: Vec<Word> = match named(Some(true)).next() {
            Some(seat) => vec![Word::Seat(seat)],
            None => named(None).map(Word::Seat).collect(),
        };
        if decide::ROWS.iter().any(|r| r.backbones.contains(&arch)) {
            seats.push(Word::Decide);
        }
        seats
    }

    /// The refusal of a file of architecture `a` that no seat serves: what no
    /// program runs of it (the coverage list the plans refuse a file with)
    /// when the model reader describes it, else the seat words, with the
    /// reader's refusal when it has one of its own.
    fn no_seat(path: &std::path::Path, split: &Split, a: &str) -> String {
        let head = format!("{} is a {a} file, which no seat serves", path.display());
        match model::arch::spec(split) {
            Ok(read) => {
                let missing = model::arch::coverage::check(&read.spec, &read.tensors);
                if missing.is_empty() {
                    format!("{head}; the seats are --model {}", seat_words())
                } else {
                    format!(
                        "{head}: {}",
                        model::placement::PlacementError::Unimplemented(missing)
                    )
                }
            }
            Err(model::ModelError::UnknownArchitecture(_)) => {
                format!("{head}; the seats are --model {}", seat_words())
            }
            Err(e) => format!("{head} ({e}); the seats are --model {}", seat_words()),
        }
    }

    /// The `general.architecture` of the model file's first shard
    /// ([`ref_model_path`]), its `<arch>.decision.type` when it has one, and whether a
    /// generative seat serves the file ([`Model::serves`]).
    fn file_facts() -> Result<(String, Option<String>, bool), GateError> {
        let path = ref_model_path()?;
        model_file::with_header(&path, |split| {
            let key = split.arch_key("decision.type");
            let decision = model_file::decision_type(&key, split.value(&key))?.map(str::to_owned);
            Ok((
                split.architecture().unwrap_or("<missing>").to_owned(),
                decision,
                Model::all().any(|m| m.serves(split)),
            ))
        })?
    }

    /// The head the arguments name ([`serve::decide::pick`]) and the rest:
    /// `--head` and `--head-config` taken out, the card of `repo` (the
    /// `--hf` repo) read when the pick needs it.
    fn head_of(
        word: Option<Word>,
        repo: Option<&str>,
        rest: &[String],
    ) -> Result<(Option<decide::Pick>, Vec<String>), GateError> {
        let (given, rest) = take_head(rest)?;
        let (arch, decision, served) = file_facts()?;
        let ask = Ask {
            head: given.head.as_deref(),
            head_config: given.config.as_deref(),
            word: word.map(Word::word),
            hf: repo,
            arch: &arch,
            decision: decision.as_deref(),
            // A qwen35 repo can name a decision head in its card. Keep that
            // inference with no --model; an explicit qwen3 word opts into generation.
            generative: arch != "qwen35" && served,
        };
        let from = serve::decide::pick(&ask, decide::ROWS, &mut |r| {
            model_file::quantized_from(r).map_err(|e| e.to_string())
        })?;
        Ok((from, rest))
    }

    #[inline(never)]
    pub fn run() -> ExitCode {
        event::enable();
        // The model is the command line's: the gates' `$BLOOMERY_REF_MODEL`, which `tools/box.sh`
        // exports into every box command, names none here, whether a flag names one or not.
        model_file::ignore_reference();
        let args: Vec<String> = std::env::args().skip(1).collect();
        if llama_launch::serve_option(&args, "--version") {
            println!(
                "{NAME} {} (commit {})",
                env!("CARGO_PKG_VERSION"),
                serve::COMMIT
            );
            return ExitCode::SUCCESS;
        }
        // The support table (`bloomery_placement::support`, docs/support.tsv): what each served
        // family attaches of the common owners, from the source, with no model read; `--json`
        // carries every cell's call site, fact or note.
        if llama_launch::serve_option(&args, "--support") {
            if llama_launch::serve_option(&args, "--json") {
                println!("{}", model::placement::support::json());
            } else {
                print!("{}", model::placement::support::table());
            }
            return ExitCode::SUCCESS;
        }
        // The `--config` file's settings join the command line, which replaces them.
        let args = match serve_config::from_file(NAME, &args) {
            Ok(v) => v,
            Err(e) => return refuse(Code::Usage, e),
        };
        // llama-server's `LLAMA_ARG_MODEL` and `LLAMA_ARG_HF_REPO` name the model unless the
        // command line does.
        let args = match llama_launch::model_from_env(NAME, args, PATH_FLAGS) {
            Ok(v) => v,
            Err(e) => return refuse(Code::Usage, e),
        };
        let (agent, args) = match take_agent(&args) {
            Ok(v) => v,
            Err(e) => return refuse(Code::Usage, e),
        };
        let asked = |flag: &str| llama_launch::serve_option(&args, flag);
        if let Err(e) = check_events(&agent) {
            return refuse(Code::Usage, e);
        }
        start::set_plan_json(agent.json && asked("--plan"));
        let ((word, name), rest) = match take_model(&args) {
            Ok(v) => v,
            Err(e) => return refuse(Code::Usage, e),
        };
        if word.is_none()
            && name.is_none()
            && !agent.recommend
            && !asked("--head")
            && (args.is_empty() || asked("--help") || asked("-h"))
        {
            // No seat chosen yet; the seat's own usage follows once one is.
            println!("{LEAD}\n{}\n{}", usage(), models());
            return ExitCode::SUCCESS;
        }
        if agent.recommend {
            return recommend(&agent, name, &rest);
        }
        if agent.dry_run && name.is_none() {
            return refuse(
                Code::Usage,
                Refusal::new(
                    Code::Usage,
                    "--dry-run picks a catalog model: name one with --model NAME",
                )
                .offering(&["--recommend", "--json"])
                .into(),
            );
        }
        if agent.revision.is_some() && name.is_none() {
            return refuse(
                Code::Usage,
                Refusal::new(
                    Code::Usage,
                    "--revision reads a catalog model's repo at a revision: name the model with \
                     --model NAME, or give a --hf repo its revision as --hf <repo>@<rev>",
                )
                .into(),
            );
        }
        if let Err(e) = early_named(
            word,
            name,
            &rest,
            std::env::vars_os(),
            &model_file::repo_architecture,
        ) {
            // A seat asked for its usage answers with it as its refusal: that is the answer.
            let text = e.to_string();
            if (asked("--help") || asked("-h")) && text.starts_with("usage: ") {
                println!("{text}");
                return ExitCode::SUCCESS;
            }
            return refuse(Code::Usage, e);
        }
        if let Err(e) = model_file::name_engram(&rest) {
            return refuse(Code::Usage, e);
        }
        // A driver that cannot run the CUDA 13 code ends a start that names a card seat, a head or
        // a catalog model before any download. A start with a file for the file to pick its seat
        // (no model word, or the host seat's) goes on with no card: the host seat takes it, or
        // refuses a file it cannot run by name, and a file a card seat serves is refused for the
        // driver once the seat is known.
        let driver = serve::preflight::driver(&start::driver_found());
        let host_start = name.is_none()
            && !asked("--head")
            && (word.is_none() || matches!(word, Some(Word::Seat(m)) if m.is_host()));
        if let Err(e) = &driver
            && !host_start
        {
            return refuse(Code::NoDevice, e.clone().into());
        }
        if llama_launch::serve_option(&args, llama_place::LIST_DEVICES) {
            match llama_launch::answer_list_devices(&args) {
                Ok(true) => return ExitCode::SUCCESS,
                Ok(false) => {}
                Err(e) => return refuse(Code::Refused, e),
            }
        }
        eprintln!("{FIRST_START}");
        // The model file is named before any seat parses: `-m`, or a `--hf` set fetched into the
        // cache, or a catalog model's pick turned into one.
        let (mut flags, rest) = match take_source(&rest) {
            Ok(v) => v,
            Err(e) => return refuse(Code::Usage, e),
        };
        flags.name = name;
        let by_name = match hf::source::resolve(&flags, None) {
            Ok(Some(hf::source::Source::Named(target))) => Some(target),
            Ok(_) => None,
            Err(e) => return refuse(Code::Usage, e.into()),
        };
        let asked_as = by_name.as_ref().map(|target| target.model.name);
        // The listener comes up before the pick and the fetch, so a port that is taken is found
        // first and a client sees the start at once; a run that ends before it serves binds none.
        let serves =
            !(agent.dry_run || asked("--plan") || asked("--levers") || asked("--records-schema"));
        let progress = if serves {
            match bind_start(&rest) {
                Ok(p) => Some(p),
                Err(e) => return refuse(Code::Refused, e),
            }
        } else {
            None
        };
        if let Some(target) = by_name {
            let row = match pick_by_name(&target, &agent, &rest, serves) {
                Ok(Some(row)) => row,
                Ok(None) => return ExitCode::SUCCESS,
                Err(end) => return end,
            };
            flags.name = None;
            flags.hf = Some(row.hf());
            let revision = agent.revision.as_deref().unwrap_or(row.revision);
            if let Err(e) = model_file::pin_revision(row.repo, revision) {
                return refuse(Code::Refused, e);
            }
        }
        if let Some(p) = &progress {
            p.phase(Phase::Fetch);
        }
        if let Err(e) = model_file::name(&flags) {
            return refuse(Code::Refused, e);
        }
        if let Some(p) = &progress {
            p.phase(Phase::Plan);
        }
        if let Ok(path) = ref_model_path()
            && !path.exists()
        {
            let missing = Refusal::new(
                Code::NoModel,
                format!("{}: no such file or folder", path.display()),
            );
            return refuse(Code::NoModel, missing.into());
        }
        // Where a plan child goes: from here, a refusal on the way to the seat's plan is the
        // pick's (what came before is the start's own, and ended as it would without a pick).
        start::plan_begins();
        // A head names the decide seat; with none the file goes to the
        // generative seats.
        let repo = match flags.hf.as_deref().map(hf::RepoRef::parse).transpose() {
            Ok(r) => r.map(|r| r.id()),
            Err(e) => return refuse(Code::Usage, e.into()),
        };
        let (from, rest) = match head_of(word, repo.as_deref(), &rest) {
            Ok(v) => v,
            Err(e) => return refuse(Code::Refused, e),
        };
        // The side model's flags come out before the seat reads its own; its file is read in the
        // seat, after the levers.
        let (side, rest) = match side_seat::Flags::take(&rest) {
            Ok(v) => v,
            Err(e) => return refuse(Code::Usage, e),
        };
        if let Some(from) = from {
            if let Some(end) = head_has_no_plan_to_wait_for() {
                return end;
            }
            // The decision seat's backbone runs on a card: the driver the door let a file start
            // go on without is asked for here.
            if let Err(e) = &driver {
                return refuse(Code::NoDevice, e.clone().into());
            }
            if let Err(e) = decide::check_side(&side) {
                return refuse(Code::Usage, e);
            }
            // The decision seat places no card, so the placement flags' start does not run for
            // it; the variables and short spellings of the flags it does take are read as the
            // generative seats' are, `LLAMA_API_KEY` among them.
            let rest = match llama_launch::seat_from_env(NAME, rest, llama_launch::SERVE) {
                Ok(v) => v,
                Err(e) => return refuse(Code::Usage, e),
            };
            start::note_seat(serve::decide::WORD);
            return start::ended(NAME, decide::run(&rest, from, repo.as_deref()));
        }
        // The placement flags' host ask (`-dev none`, `-ngl 0`), read the way the launcher
        // reads them, decides the seat before the launcher resolves the cards it names.
        let host_ask = match llama_launch::host_ask(&rest) {
            Ok(v) => v,
            Err(e) => return refuse(Code::Usage, e),
        };
        let seat = match seat_of_file(word, host_ask.as_deref()) {
            Ok(v) => v,
            Err(e) => return refuse(Code::Refused, e),
        };
        if !seat.is_host()
            && let Err(e) = driver
        {
            return refuse(Code::NoDevice, e.into());
        }
        start::note_seat(seat.word());
        // llama-server's placement flags and variables, read once the seat is known: the levers some
        // are, and the `--place` word the others come to.
        let seat_word = || -> Result<&'static str, GateError> { Ok(seat.word()) };
        let layers = || -> Result<Option<u64>, GateError> {
            let split = model_file::header(&ref_model_path()?)?;
            Ok(split.arch_get_u64("block_count"))
        };
        let launcher = llama_launch::Launcher {
            bin: NAME,
            seat: &seat_word,
            layers: &layers,
            reads: llama_launch::SERVE,
        };
        let rest = match launcher.placed(&rest) {
            Ok(v) => v,
            Err(e) => return refuse(Code::Usage, e),
        };
        let (run, _) = entries(seat);
        start::ended(NAME, run(&served_as(rest, asked_as), &side))
    }

    /// The end of a start by name whose file names a decision head: a pick waits for a generative
    /// seat's plan, and the head makes none. The pick is dropped first, so the sentence the user
    /// reads is this one and not a refusal of the pick's.
    fn head_has_no_plan_to_wait_for() -> Option<ExitCode> {
        if !start::pick_deferred() {
            return None;
        }
        start::drop_pick();
        let why = "the model file names a decision head, which makes no plan for a pick to wait \
                   for; start it with -m PATH";
        Some(refuse(
            Code::Unsupported,
            Refusal::new(Code::Unsupported, why).into(),
        ))
    }

    /// The arguments of a start by name, serving the catalog name it asked by: `--alias NAME`
    /// joins them, since the served name is the file's `general.name`, which a repo's maker may
    /// have left as anything (NVIDIA's Nemotron file says `Hf`). An alias the start gave stays:
    /// the flag, `-a` and `LLAMA_ARG_ALIAS` are all `--alias` once the launcher has read them.
    fn served_as(mut rest: Vec<String>, name: Option<&str>) -> Vec<String> {
        if let Some(name) = name
            && !llama_launch::serve_option(&rest, "--alias")
        {
            rest.extend(["--alias".to_owned(), name.to_owned()]);
        }
        rest
    }

    /// Ends the start with `e`: its stderr lines, its `error` event and the status of its class
    /// (`start::exit_serve`). An error no type names takes the class `unnamed`, which is the
    /// start's phase: its arguments' check is a usage refusal, its driver's a missing device.
    fn refuse(unnamed: Code, e: GateError) -> ExitCode {
        start::exit_serve(NAME, Err(e), unnamed, |_| Vec::new())
    }

    /// What a start binds with before its seat is known ([`bind_start`]): the address, and the keys
    /// its `POST /shutdown` is held to.
    struct Early {
        host: String,
        port: u16,
        keys: serve::flag::ApiKeys,
    }

    /// `rest`'s `--host`, `--port` and key flags under the variables of `env`, read as the seats read
    /// them ([`llama_launch::seat_args`], [`llama_launch::serve_args`]).
    fn early_listen(rest: &[String], env: &[(String, String)]) -> Result<Early, GateError> {
        let (args, _) = llama_launch::seat_args(rest.to_vec(), env, llama_launch::SERVE)?;
        let mut host = bloomery_gpu_gates::bind::DEFAULT_HOST.to_owned();
        let mut port = bloomery_gpu_gates::bind::DEFAULT_PORT;
        let mut keys = serve::flag::ApiKeys::default();
        for (flag, value) in llama_launch::serve_args(&args) {
            match (flag.as_str(), value) {
                ("--host", Some(v)) => host.clone_from(v),
                ("--port", Some(v)) => port = serve::flag::number("--port", v)?,
                (f, Some(v)) if serve::flag::KEYS.contains(&f) => {
                    keys.add(f, v).map_err(|e| Refusal::new(Code::Usage, e))?;
                }
                _ => {}
            }
        }
        Ok(Early { host, port, keys })
    }

    /// The listener of a start, bound before the fetch ([`start::bind_early`]) as [`early_listen`]
    /// reads the arguments: it answers 503 `loading`, and the handle moves its phase and its
    /// download's bytes as the start goes on.
    fn bind_start(rest: &[String]) -> Result<Progress, GateError> {
        let env = llama_launch::llama_env(std::env::vars_os())?;
        let Early { host, port, keys } = early_listen(rest, &env)?;
        let progress = start::bind_early(&host, port, keys).map_err(ServeError::Io)?;
        progress.phase(Phase::Plan);
        let written = progress.clone();
        model_file::on_transfer(move |done, total| written.bytes(done, total));
        let loading = progress.clone();
        start::on_loading(move || loading.phase(Phase::Load));
        // The load's own count answers `/health` from the first byte it places.
        start::follow_load(progress.clone(), &model::placement::load_progress::LOAD);
        Ok(progress)
    }

    /// What this machine is to a pick: its cards, the class of the stage card, the host's room
    /// and the cache's.
    struct Machine {
        census: Vec<model::placement::workstation::DeviceInfo>,
        class: model::placement::devices::CardClass,
        host_room: u64,
        /// The host's memory with nothing else holding it ([`model::placement::workstation::host_capacity_read`]).
        host_capacity: u64,
        cache_root: std::path::PathBuf,
        cache_free: u64,
    }

    impl Machine {
        /// The census, the stage card's class (the largest visible card's, which `--place a`
        /// stages on) in this build, the host's room and the cache's free bytes. An empty census
        /// is a zero-card machine, not an error: no row of the catalog plans on it (every pick
        /// says why), and a `-m` start seats its file on the host seat.
        ///
        /// A failure to read the models volume keeps its own class when it ends a start
        /// ([`start::exit_serve`] reads the hub's error: `refused` for a volume or a link that
        /// cannot be read, `usage` for no cache directory); the unnamed class the callers give is
        /// for a read of the census or the host's memory that fails.
        fn read() -> Result<Machine, GateError> {
            let census = gpu_census::census()?;
            let class = match census.iter().max_by_key(|d| d.total_bytes) {
                Some(stage) => stage.card_class(bloomery_gpu::NATIVE_FP4).ok_or_else(|| {
                    Refusal::new(
                        Code::NoDevice,
                        format!("{}: the census read no compute capability", stage.name),
                    )
                })?,
                // No card: the class of a build without the native FP4 products, which orders
                // no row the `card_bytes` of zero does not refuse already.
                None => model::placement::devices::CardClass::Ampere,
            };
            let (host_room, _) = model::placement::workstation::host_available_read()?;
            let host_capacity = model::placement::workstation::host_capacity_read()?;
            let cache_root = model_file::cache_root()?;
            let cache_free = catalog::cache_free_bytes(&cache_root)?;
            Ok(Machine {
                census,
                class,
                host_room,
                host_capacity,
                cache_root,
                cache_free,
            })
        }

        /// What the catalog's pick reads of it: the class, the cards' memory together and the
        /// cache's room.
        fn for_pick(&self) -> catalog::Machine {
            catalog::Machine {
                class: self.class,
                card_bytes: self.census.iter().map(|d| d.total_bytes).sum(),
                cache_free_bytes: self.cache_free,
            }
        }

        /// The `disk` object of the JSON contract: the models volume and its free bytes.
        fn disk(&self) -> Value {
            catalog::recommend::disk(&self.cache_root, self.cache_free)
        }

        /// The `machine` object of the JSON contract.
        fn json(&self) -> Value {
            let cards: Vec<Value> = self
                .census
                .iter()
                .map(|d| {
                    json!({
                        "ordinal": d.ordinal,
                        "name": d.name,
                        "cc": d.compute_capability.map(|(major, minor)| format!("{major}.{minor}")),
                        "integrated": d.integrated,
                        "total": d.total_bytes,
                        "free": d.free_bytes,
                    })
                })
                .collect();
            json!({
                "build": {
                    "cuda_target": bloomery_gpu::BUILD_TARGET,
                    "fp4": bloomery_gpu::NATIVE_FP4,
                },
                "class": catalog::class_name(self.class),
                "cards": cards,
                "host": {"room": self.host_room},
                "cache": {"dir": self.cache_root.display().to_string(), "free": self.cache_free},
            })
        }
    }

    /// The models of `entries` on stdout: the JSON contract's one document, or lines for a person.
    fn print_models(json: bool, machine: &Machine, entries: &[Value], start: Option<Vec<String>>) {
        if !json {
            for entry in entries {
                println!("{}", catalog::recommend::model_text(entry));
            }
            return;
        }
        println!(
            "{}",
            catalog::recommend::document(machine.json(), machine.disk(), entries, start)
        );
    }

    /// The rows of a `--recommend` as they are decided: with `--events` each is a `model` line at
    /// once, after the `machine` line; without, they are kept for the document, in the order of the
    /// catalog whatever the order they were decided in.
    struct Rows<'a> {
        events: bool,
        models: usize,
        entries: Vec<Option<Value>>,
        emit: &'a mut dyn FnMut(&Event<'_>),
    }

    impl<'a> Rows<'a> {
        fn new(events: bool, models: usize, emit: &'a mut dyn FnMut(&Event<'_>)) -> Rows<'a> {
            Rows {
                events,
                models,
                entries: vec![None; models],
                emit,
            }
        }

        /// The first line of the stream: the machine and the models volume, as the document's.
        fn machine(&mut self, machine: &Value, disk: &Value) {
            if self.events {
                (self.emit)(&Event::Machine {
                    machine,
                    disk,
                    models: self.models,
                });
            }
        }

        /// Row `i`'s entry, decided.
        fn decided(&mut self, i: usize, entry: Value) {
            if self.events {
                (self.emit)(&Event::Model(&entry));
            }
            self.entries[i] = Some(entry);
        }

        /// The last line of a stream that decided every row.
        fn done(&mut self) {
            if self.events {
                (self.emit)(&Event::Done);
            }
        }

        /// The entries, in the catalog's order.
        fn entries(self) -> Vec<Value> {
            self.entries.into_iter().flatten().collect()
        }
    }

    /// `--events` is the stream of a `--recommend` and not of a document: anything else is a
    /// usage refusal naming what to give.
    fn check_events(agent: &Agent) -> Result<(), GateError> {
        if agent.events && (!agent.recommend || agent.json) {
            return Err(Refusal::new(
                Code::Usage,
                "--events is the event stream of --recommend: give it with --recommend and \
                 without --json, which prints the same rows as one document",
            )
            .offering(&["--recommend", "--events"])
            .into());
        }
        Ok(())
    }

    /// The census texts the plan children of a pick are handed ([`gpu_census::GIVEN`]): the cards
    /// as `machine` read them, and each card's free bytes once this process holds it, which is what
    /// the plan of a seat that holds its card before it plans reads; and the same cards of the
    /// machine with nothing else holding them ([`gpu_census::empty_given_text`]), for the plan of
    /// the machine's pick. The cards are held here once, the process's anchor and bundle staying
    /// until it ends.
    struct Censuses {
        now: String,
        machine: String,
    }

    fn given_censuses(machine: &Machine) -> Result<Censuses, GateError> {
        for card in &machine.census {
            bloomery_gpu::Gpu::hold_card(
                &card.name,
                Some(model::placement::workstation::DeviceId {
                    ordinal: card.ordinal,
                    uuid: card.uuid,
                }),
            )?;
        }
        let held = bloomery_gpu::census()?;
        let held_free = machine
            .census
            .iter()
            .map(|card| {
                held.iter()
                    .find(|h| h.ordinal == card.ordinal && h.uuid == card.uuid)
                    .map(|h| h.free_bytes)
                    .ok_or_else(|| {
                        GateError::from(format!(
                            "{}: the card the census named is gone from the census read after it was held",
                            card.name
                        ))
                    })
            })
            .collect::<Result<Vec<u64>, GateError>>()?;
        Ok(Censuses {
            now: gpu_census::given_text(&machine.census, &held_free),
            machine: gpu_census::empty_given_text(&machine.census, &held_free),
        })
    }

    /// The censuses a pick hands its children, read once, when the first child asks (or before, as
    /// `--recommend` does while the hub is asked): the one failure of reading them ends the pick as
    /// the machine read does, not as a row's refusal.
    struct Handed<'a> {
        machine: &'a Machine,
        texts: OnceLock<Result<Censuses, String>>,
    }

    impl<'a> Handed<'a> {
        fn new(machine: &'a Machine) -> Handed<'a> {
            Handed {
                machine,
                texts: OnceLock::new(),
            }
        }

        fn read(&self) -> &Result<Censuses, String> {
            self.texts
                .get_or_init(|| given_censuses(self.machine).map_err(|e| e.to_string()))
        }

        /// The census of the room now.
        fn now(&self) -> Result<String, String> {
            self.read()
                .as_ref()
                .map(|c| c.now.clone())
                .map_err(Clone::clone)
        }

        /// The census of the machine with nothing else holding its cards.
        fn empty(&self) -> Result<String, String> {
            self.read()
                .as_ref()
                .map(|c| c.machine.clone())
                .map_err(Clone::clone)
        }

        /// Why the censuses could not be read, once a child asked.
        fn failure(&self) -> Option<&String> {
            self.texts.get().and_then(|r| r.as_ref().err())
        }
    }

    /// The pool of a pick of `children` plan children that asks both rooms: the room now, and the
    /// machine's, which the document says beside it (`machine_pick`).
    fn both_rooms<'a>(
        children: usize,
        machine: &Machine,
        now: &'a (dyn Fn() -> Result<String, String> + Sync),
        empty: &'a (dyn Fn() -> Result<String, String> + Sync),
    ) -> model_file::pick::Pool<'a> {
        model_file::pick::Pool {
            children,
            census: Some(now),
            host_room: Some(machine.host_room),
            machine: Some(model_file::pick::MachineRoom {
                census: empty,
                host_room: machine.host_capacity,
            }),
        }
    }

    /// The plan children `--recommend` runs at once: `BLOOMERY_PICK_JOBS`, else
    /// [`model_file::pick::default_children`] of this machine's physical cores.
    fn pick_children() -> Result<usize, GateError> {
        if let Some(set) = bloomery_levers::pick_jobs()? {
            return Ok(set);
        }
        let cores = threads::physical_cores()
            .map_err(|e| format!("the physical cores a pick sizes its children by: {e}"))?;
        Ok(model_file::pick::default_children(cores))
    }

    /// `--recommend`: the pick of every catalog model (or of the one `--model` names), under the
    /// user's flags, printed; the exit is 0 whether or not a model fits (each entry says). The
    /// rows are picked side by side; `--events` prints each model as its pick is decided, else
    /// the one document or the lines hold the catalog's order.
    fn recommend(agent: &Agent, name: Option<CatalogRef>, flags: &[String]) -> ExitCode {
        if let Err(e) = serve::preflight::driver(&start::driver_found()) {
            return refuse(Code::NoDevice, e.into());
        }
        let machine = match Machine::read() {
            Ok(m) => m,
            Err(e) => return refuse(Code::NoDevice, e),
        };
        let children = match pick_children() {
            Ok(k) => k,
            Err(e) => return refuse(Code::Lever, e),
        };
        let targets: Vec<CatalogRef> = match name {
            Some(target) => vec![target],
            None => catalog::models()
                .iter()
                .map(|model| CatalogRef {
                    model,
                    variant: None,
                })
                .collect(),
        };
        let for_pick = machine.for_pick();
        let asks: Vec<model_file::pick::Ask<'_>> = targets
            .iter()
            .map(|target| model_file::pick::Ask {
                target,
                machine: &for_pick,
                flags,
                revision: agent.revision.as_deref(),
                kept_listings: true,
            })
            .collect();
        // The censuses the children are handed: read once here, with the cards held as a plan that
        // holds its card reads them. They are made while the hub is asked, and a child waits for them.
        let handed = Handed::new(&machine);
        let (now, empty) = (|| handed.now(), || handed.empty());
        let pool = both_rooms(children, &machine, &now, &empty);
        let mut emit = |e: &Event<'_>| event::emit(e);
        let rows = RefCell::new(Rows::new(agent.events, targets.len(), &mut emit));
        let mut failed: Option<String> = None;
        std::thread::scope(|scope| {
            scope.spawn(|| drop(handed.now()));
            model_file::pick::choose_each(
                &asks,
                &pool,
                || rows.borrow_mut().machine(&machine.json(), &machine.disk()),
                &mut |i, answer| {
                    if failed.is_some() {
                        return;
                    }
                    match answer {
                        Ok(outcome) => rows
                            .borrow_mut()
                            .decided(i, catalog::model_json(targets[i].model, &outcome)),
                        Err(e) => failed = Some(e),
                    }
                },
            );
        });
        // The machine's own census failing is no row's verdict: every row would read it as its
        // probe refusal, so it ends the recommendation as the machine read does.
        if let Some(why) = handed.failure() {
            return refuse(Code::NoDevice, why.clone().into());
        }
        if let Some(e) = failed {
            return refuse(Code::Refused, e.into());
        }
        let mut rows = rows.into_inner();
        if agent.events {
            rows.done();
            return ExitCode::SUCCESS;
        }
        print_models(agent.json, &machine, &rows.entries(), None);
        ExitCode::SUCCESS
    }

    /// The pick of `target` on `machine` under the user's `flags`. A listing of a commit never
    /// changes, so every pick takes the one it kept (a start's fetch lists live unless the set is
    /// whole in the cache, [`model_file::keep_listing`]). A dry run asks both rooms, as
    /// `--recommend` does of one model, and prints the same figures; a start that serves asks the
    /// room now alone, and the children read the cards themselves.
    fn choose(
        target: &CatalogRef,
        machine: &Machine,
        agent: &Agent,
        flags: &[String],
    ) -> Result<Outcome, GateError> {
        let handed = Handed::new(machine);
        let (now, empty) = (|| handed.now(), || handed.empty());
        let pool = if agent.dry_run {
            both_rooms(1, machine, &now, &empty)
        } else {
            model_file::pick::Pool {
                children: 1,
                census: None,
                host_room: None,
                machine: None,
            }
        };
        let outcome = model_file::pick::choose(
            &model_file::pick::Ask {
                target,
                machine: &machine.for_pick(),
                flags,
                revision: agent.revision.as_deref(),
                kept_listings: true,
            },
            &pool,
        )?;
        match handed.failure() {
            Some(why) => Err(why.clone().into()),
            None => Ok(outcome),
        }
    }

    /// A start by name: the row of `target` that holds on this machine. A real start prints the
    /// `pick` event and goes on with the row; a dry run prints the pick (and what the start would
    /// run) and stops, `Ok(None)`. A pick that finds no row ends the start as the class of its
    /// rejections says ([`no_pick`]).
    ///
    /// A start that serves, whose target asks one row that the cache holds whole by the listing it
    /// kept at the row's commit ([`defer_to_plan`]), takes that row with no census, no plan child
    /// and no hub call: the seat's own plan, made later in this process, is the plan, and the `pick`
    /// event comes with it.
    fn pick_by_name(
        target: &CatalogRef,
        agent: &Agent,
        flags: &[String],
        serves: bool,
    ) -> Result<Option<&'static catalog::Row>, ExitCode> {
        if serves && let Some(row) = defer_to_plan(target, agent) {
            return Ok(Some(row));
        }
        let machine = Machine::read().map_err(|e| refuse(Code::NoDevice, e))?;
        let outcome =
            choose(target, &machine, agent, flags).map_err(|e| refuse(Code::Refused, e))?;
        if agent.dry_run {
            // A pick the volume cannot take is shown and has no start: a start would refuse it.
            let start = outcome.picked.as_ref().and_then(|picked| {
                catalog::recommend::dry_run_start(picked.disk_short, || {
                    let mut argv = vec![
                        "--model".to_owned(),
                        format!("{}:{}", target.model.name, picked.row.variant),
                    ];
                    if let Some(revision) = &agent.revision {
                        argv.extend(["--revision".to_owned(), revision.clone()]);
                    }
                    argv.extend(flags.iter().cloned());
                    argv
                })
            });
            let entry = catalog::model_json(target.model, &outcome);
            print_models(agent.json, &machine, std::slice::from_ref(&entry), start);
        }
        let Some(picked) = &outcome.picked else {
            return Err(no_pick(target, &outcome, &machine));
        };
        if let Some(refusal) = disk_refusal(target, picked, &machine) {
            return Err(refuse(Code::DiskShort, refusal.into()));
        }
        if agent.dry_run {
            return Ok(None);
        }
        // The fetch of a set the cache holds whole asks the hub nothing of the listing the pick read.
        if picked.download_bytes == 0 {
            model_file::keep_listing(picked.row.repo);
        }
        say_pick(target, agent.revision.as_deref(), &outcome);
        Ok(Some(picked.row))
    }

    /// The `pick` event of a start by name and its line on stderr.
    fn say_pick(target: &CatalogRef, revision: Option<&str>, outcome: &Outcome) {
        let Some(picked) = &outcome.picked else {
            return;
        };
        let entry = catalog::model_json(target.model, outcome);
        let mut fields = catalog::pick_fields(picked);
        fields.insert("model".to_owned(), json!(target.model.name));
        fields.insert("rejected".to_owned(), entry["rejected"].clone());
        event::emit(&Event::Pick(&fields));
        eprintln!(
            "{NAME}: pick: {} is --hf {} at {} ({} bytes to download)",
            target.model.name,
            picked.row.hf(),
            revision.unwrap_or(picked.row.revision),
            picked.download_bytes
        );
        if let Some(note) = catalog::paged_note(&picked.plan) {
            eprintln!("{NAME}: pick: {}: {note}", target.model.name);
        }
    }

    /// The row of `target` a start takes with no plan child ([`catalog::sole`] held whole by the
    /// cache, [`model_file::pick::cached_sole`]), its pick left to the seat's own plan: the `pick`
    /// event is said where the seat's plan is made ([`start::plan_made`]) with that plan's figures,
    /// and a plan that refuses the row ends the start as the pick of a plan child would
    /// ([`no_pick`]). `None`, with nothing read of the hub or a card, where any doubt leaves the
    /// pick to the full path: no sole row, no listing kept at the commit, a set the cache holds
    /// only in part, a read that fails.
    fn defer_to_plan(target: &CatalogRef, agent: &Agent) -> Option<&'static catalog::Row> {
        let sole = model_file::pick::cached_sole(target, agent.revision.as_deref())
            .ok()
            .flatten()?;
        let row = sole.row;
        model_file::keep_listing(row.repo);
        let (said, refused) = (sole.clone(), sole);
        let (target, revision) = (*target, agent.revision.clone());
        start::defer_pick(start::PendingPick {
            made: Box::new(move |line| match catalog::read_plan(&line.to_string())? {
                Ok(plan) => {
                    say_pick(&target, revision.as_deref(), &said.planned(plan));
                    Ok(())
                }
                Err(refusal) => Err(format!("the plan line is a refusal: {}", refusal.code)),
            }),
            refused: Box::new(move |code, short| {
                let refusal = catalog::Refusal {
                    code: code.to_owned(),
                    need_bytes: short.map(|s| s.need),
                    room_bytes: short.map(|s| s.room),
                    ctx_fits: short.and_then(|s| s.ctx_fits),
                };
                match Machine::read() {
                    Ok(machine) => no_pick(&target, &refused.refused(refusal), &machine),
                    Err(e) => refuse(Code::NoDevice, e),
                }
            }),
        });
        Some(row)
    }

    /// The refusal of a start whose pick the cache's volume cannot take: the pick is made by
    /// memory, and the disk is the start's to refuse ([`catalog::recommend::disk_refusal`]), in the
    /// class `disk-short`, a dry run's end as well. No flag moves the models directory, so it
    /// offers no argument list.
    fn disk_refusal(
        target: &CatalogRef,
        picked: &catalog::Picked,
        machine: &Machine,
    ) -> Option<Refusal> {
        catalog::recommend::disk_refusal(
            &target.to_string(),
            picked.row.variant,
            picked.disk_short,
            machine.cache_free,
            &machine.cache_root,
        )
        .map(|said| Refusal::new(Code::DiskShort, said))
    }

    /// The end of a start whose pick found no row: the class its rejections share
    /// ([`model_file::pick::why_none`]), every rejection with its reason, and, for a variant the
    /// start named that does not fit, the next smaller one.
    fn no_pick(target: &CatalogRef, outcome: &Outcome, machine: &Machine) -> ExitCode {
        use model_file::pick::{Why, why_none};
        let why = why_none(outcome);
        let (code, what) = match why {
            Why::NotInRepo => (Code::NoModel, "no row of the model is in its repo"),
            Why::Offline => (
                Code::Network,
                "no listing could be read and no row of the model is cached",
            ),
            Why::NoFit => (
                Code::NoFit,
                "no row of the model fits this machine as asked",
            ),
            Why::PlanRefused(ref word) => (
                Code::from_name(word).unwrap_or(Code::NoFit),
                "the seat's plan refuses every row of the model, and the refusal is not a lack \
                 of room",
            ),
            Why::NamedOnly => (
                Code::Usage,
                "no row of the model starts on its name alone: each is explicit-only or \
                 unverified, so none was planned on this machine; start one by naming its \
                 variant (--model NAME:VARIANT)",
            ),
        };
        let reasons: Vec<String> = outcome
            .rejected
            .iter()
            .map(|r| format!("{}: {}", r.row.variant, r.why))
            .collect();
        let need = outcome
            .least_need_bytes()
            .map_or_else(String::new, |bytes| {
                format!(" (the least plan needs {bytes} bytes)")
            });
        let mut refusal = Refusal::new(
            code,
            format!("{target}: {what}{need}; {}", reasons.join("; ")),
        );
        if code == Code::NoFit
            && let Some(lack) = outcome.nearest_refusal()
        {
            // The row the room came nearest to holding: what its plan took, what it had, and the
            // largest context that holds (the planner's, not a guess).
            refusal = refusal.lacking(event::Short {
                need: lack.need,
                room: lack.room,
                ctx_fits: lack.ctx_fits,
            });
        }
        if why == Why::NamedOnly {
            for rejected in &outcome.rejected {
                let named = format!("{}:{}", target.model.name, rejected.row.variant);
                refusal = refusal.offering(&["--model", &named]);
            }
        }
        if code == Code::NoFit
            && let Some(variant) = target.variant
            && let Some(row) = target.model.row(variant)
            && let Some(smaller) = catalog::next_smaller(target.model, machine.class, row)
        {
            let smaller = format!("{}:{}", target.model.name, smaller.variant);
            refusal = refusal.offering(&["--model", &smaller]);
        }
        refuse(code, refusal.into())
    }

    /// A `--hf` repo's model as [`early_named`] reads it: the architecture and the decision type.
    type Held = Result<(String, Option<String>), GateError>;

    /// The entries of `seat`'s module: the start runs the one and [`early_named`] asks the other.
    fn entries(seat: Model) -> (Run, Check) {
        (seat.0.run, seat.0.check)
    }

    /// The checks of `args` (the arguments less `--model`) that read no model, open no card and
    /// fetch nothing, made before the driver is asked and the model fetched: the model, head and
    /// side flags are taken out as the start takes them, then each seat the start may come to
    /// checks what it would parse: the seat `word` names or `--head` selects, else every seat
    /// ([`any_seat`]), since the model file picks it. A generative seat reads the arguments less
    /// llama-server's placement flags and variables, which a refusal of theirs ends there
    /// ([`llama_launch::seat_view`]); the decide seat, which places no card, reads them as its
    /// start does ([`llama_launch::seat_args`]). What needs the model stays after the fetch.
    /// `--list-devices` and `--records-schema` are left to the start, and so is `--levers` where no
    /// seat is named or, at a generative seat, the placement flags hand levers over once the census
    /// is read. `vars` supplies the llama-server variables the seats read as
    /// flags, and `held` the architecture and decision type of a `--hf` repo's model, which narrow
    /// the seats a start with no seat word may come to ([`any_seat`]).
    fn early_named(
        word: Option<Word>,
        name: Option<CatalogRef>,
        args: &[String],
        vars: impl IntoIterator<Item = (OsString, OsString)>,
        held: &dyn Fn(&hf::RepoRef) -> Held,
    ) -> Result<(), GateError> {
        let asked = |flag: &str| llama_launch::serve_option(args, flag);
        if asked(llama_place::LIST_DEVICES) || asked("--records-schema") {
            return Ok(());
        }
        let (model, rest) = take_source(args)?;
        let model = hf::source::Flags { name, ..model };
        let source = hf::source::resolve(&model, None)?;
        // A catalog name's pick is a repo.
        let from_repo = matches!(
            source,
            Some(hf::source::Source::Hf(_) | hf::source::Source::Named(_))
        );
        let (head, rest) = take_head(&rest)?;
        serve::decide::check_head(
            word.map(Word::word),
            head.head.as_deref(),
            head.config.as_deref(),
        )?;
        let word = word.or(head.head.map(|_| Word::Decide));
        let (side, rest) = side_seat::Flags::take(&rest)?;
        let env = llama_launch::llama_env(vars)?;
        let check_decide = || -> Result<(), GateError> {
            decide::check_side(&side)?;
            let (unplaced, _) = llama_launch::seat_args(rest.clone(), &env, llama_launch::SERVE)?;
            decide::check(&unplaced, from_repo).map(drop)
        };
        if word == Some(Word::Decide) {
            check_decide()?;
            if source.is_none() {
                return Err(no_model().into());
            }
            return Ok(());
        }
        side.check_before_model()?;
        if word.is_none() && asked("--levers") {
            return Ok(());
        }
        // The arguments as a generative seat reads them, and whether it reads its levers.
        let view = llama_launch::seat_view(&rest, &env, llama_launch::SERVE)
            .map(|(placement, placed, _)| (placed, placement.is_empty()));
        if asked("--levers") && matches!(view, Ok((_, false))) {
            return Ok(());
        }
        let check = |word| match (word, &view) {
            (Word::Decide, _) => check_decide(),
            (Word::Seat(seat), Ok((placed, read_levers))) => {
                (entries(seat).1)(placed, *read_levers, from_repo).map(drop)
            }
            (Word::Seat(_), Err(e)) => Err(e.to_string().into()),
        };
        let seats = || match &source {
            Some(hf::source::Source::Hf(r)) => held(r).ok().map(|(arch, decision)| {
                let seats = seats_of(&arch, decision.as_deref());
                (format!("--hf {r} holds a {arch} model"), seats)
            }),
            _ => None,
        };
        match word {
            Some(word) => check(word),
            None => any_seat(check, seats),
        }?;
        if source.is_none() {
            return Err(no_model().into());
        }
        Ok(())
    }

    /// The refusal when nothing names the model: the class `no-model`, with what lists the models.
    fn no_model() -> Refusal {
        Refusal::new(Code::NoModel, model_file::NONE_FLAGS).offering(&["--recommend", "--json"])
    }

    /// [`early_named`] for a start that names no catalog model.
    #[cfg(test)]
    fn early(
        word: Option<Word>,
        args: &[String],
        vars: impl IntoIterator<Item = (OsString, OsString)>,
        held: &dyn Fn(&hf::RepoRef) -> Held,
    ) -> Result<(), GateError> {
        early_named(word, None, args, vars, held)
    }

    /// `check` at every seat, for a start whose model file picks the seat ([`early_named`]): `Ok` when
    /// every seat takes the arguments. When only some do, `held` names the model and the seats it
    /// may come to ([`seats_of`]), and the start ends unless one of those takes them; a model
    /// `held` cannot name before the fetch (no `--hf`, no listing, a set it cannot read) leaves
    /// the fetch to go on, and the seat the file picks reads the arguments after it. Each refusal
    /// is said once, with the seats that give it.
    fn any_seat(
        check: impl Fn(Word) -> Result<(), GateError>,
        held: impl FnOnce() -> Option<(String, Vec<Word>)>,
    ) -> Result<(), GateError> {
        let words = Model::all().map(Word::Seat);
        let refused: Vec<Refused> = words
            .chain([Word::Decide])
            .filter_map(|word| {
                check(word)
                    .err()
                    .map(|e| (word, start::class_of(&e), e.to_string()))
            })
            .collect();
        if refused.is_empty() {
            return Ok(());
        }
        if refused.len() == Model::all().count() + 1 {
            return Err(each_refusal("no seat takes these arguments", &refused));
        }
        let Some((model, seats)) = held() else {
            return Ok(());
        };
        let refused: Vec<Refused> = refused
            .into_iter()
            .filter(|(word, ..)| seats.contains(word))
            .collect();
        if refused.len() < seats.len() {
            return Ok(());
        }
        Err(each_refusal(
            &format!("{model}, and no seat that may serve it takes these arguments"),
            &refused,
        ))
    }

    /// A seat's refusal of the arguments: the seat, the class the refusal names, its text.
    type Refused = (Word, Option<Code>, String);

    /// `head`, then each refusal of `refused` once, with the seats that give it. The refusal is of
    /// the class the seats' refusals name when they name one (a lever's value is refused as a
    /// lever at every seat), else of no class: the start's phase gives it one.
    fn each_refusal(head: &str, refused: &[Refused]) -> GateError {
        let mut grouped: Vec<(&str, Vec<&str>)> = Vec::new();
        let mut named: Vec<Code> = Vec::new();
        for (word, class, e) in refused {
            named.extend(*class);
            match grouped.iter_mut().find(|(text, _)| text == e) {
                Some((_, seats)) => seats.push(word.word()),
                None => grouped.push((e, vec![word.word()])),
            }
        }
        let lines: Vec<String> = grouped
            .iter()
            .map(|(e, seats)| format!("  --model {}: {e}", seats.join(", ")))
            .collect();
        let text = format!(
            "{head}, each refusing them as follows (--model names the seat):\n{}",
            lines.join("\n")
        );
        match named.first() {
            Some(&code) if named.iter().all(|c| *c == code) => Refusal::new(code, text).into(),
            _ => text.into(),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The seat of `word` in the table.
        fn seat(word: &str) -> Model {
            Model::all()
                .find(|m| m.word() == word)
                .unwrap_or_else(|| panic!("the seat table has no {word} seat"))
        }

        fn line(s: &str) -> Vec<String> {
            s.split_whitespace().map(str::to_owned).collect()
        }

        /// The `--hf` repo's model of a start where none can be read before the fetch: the tests
        /// reach no hub.
        fn no_hub(r: &hf::RepoRef) -> Held {
            Err(format!("{r}: no hub").into())
        }

        /// [`super::early`] with [`no_hub`].
        fn early(
            word: Option<Word>,
            args: &[String],
            vars: impl IntoIterator<Item = (OsString, OsString)>,
        ) -> Result<(), GateError> {
            super::early(word, args, vars, &no_hub)
        }

        /// A start with no seat word on a `--hf` repo whose model is read before the fetch
        /// ([`seats_of`]): arguments some seats refuse end the start when the seats the model
        /// may come to all refuse them, the model is not read for arguments every seat takes, and
        /// a model that cannot be read leaves them to the seat after the fetch.
        #[test]
        fn a_repo_s_model_picks_the_seats_that_check_before_the_fetch() {
            let held = |arch: &'static str, decision: Option<&'static str>| {
                move |_: &hf::RepoRef| -> Held {
                    Ok((arch.to_owned(), decision.map(str::to_owned)))
                }
            };
            let start =
                |arch, decision, s: &str| super::early(None, &line(s), [], &held(arch, decision));
            for (arch, s, why) in [
                ("qwen4exp", "--hf o/r --prefill steps", "--model qwen38: "),
                (
                    "deepseek2",
                    "--hf o/r --parallel 2",
                    "--model host: --parallel 2: the host body holds one sequence",
                ),
            ] {
                let e = start(arch, None, s).expect_err(s).to_string();
                assert!(
                    e.starts_with(&format!("--hf o/r holds a {arch} model")),
                    "{s}: {e}"
                );
                assert!(e.contains(why), "{s}: {e}");
                assert_eq!(e.lines().count(), 2, "{s}: one seat refuses: {e}");
                early(None, &line(s), []).expect("an unread model leaves the fetch to go on");
            }
            start("glm5next", None, "--hf o/r --prefill steps").expect("the glm seat takes it");
            start("nemotron_h", None, "--hf o/r --parallel 2").expect("resident slots");
            start("deepseek2", None, "--hf o/r --parallel 1").expect("one sequence");
            let backbone = start("qwen35", None, "--hf o/r --prefill steps")
                .expect_err("both the generative and card-selected decision seats refuse steps")
                .to_string();
            assert!(backbone.contains("--model qwen3: "), "{backbone}");
            assert!(backbone.contains("--model decide: "), "{backbone}");
            let decision = start("qwen35", Some("lev"), "--hf o/r --prefill steps")
                .expect_err("a file with a decision type is the decide seat's")
                .to_string();
            assert!(
                decision.lines().nth(1).is_some_and(|l| l
                    .trim_start()
                    .starts_with(&format!("--model {}: ", serve::decide::WORD))),
                "{decision}"
            );
            super::early(None, &line("--hf o/r --ctx-size 8192"), [], &|_| {
                panic!("arguments every seat takes need no model")
            })
            .expect("every seat takes it");
        }

        /// A start by name serves the catalog name it was asked by; an alias the start gave, as the
        /// flag or through the variable the launcher has already read, and a start that named no
        /// catalog model, are left as they are.
        #[test]
        fn a_start_by_name_serves_the_name_it_was_asked_by() {
            let rest = line("--host 127.0.0.1 --port 0");
            assert_eq!(
                served_as(rest.clone(), Some("nemotron-3-nano-4b")),
                line("--host 127.0.0.1 --port 0 --alias nemotron-3-nano-4b")
            );
            for given in ["--alias mine --port 0", "--port 0 --alias mine"] {
                let given = line(given);
                assert_eq!(served_as(given.clone(), Some("glm-5.3-flash")), given);
            }
            assert_eq!(served_as(rest.clone(), None), rest);
            // A value that spells `--alias` is the value of another flag, not an alias.
            let value = line("--api-key --alias");
            assert_eq!(
                served_as(value, Some("glm-5.3-flash")),
                line("--api-key --alias --alias glm-5.3-flash")
            );
        }

        /// The gates' `BLOOMERY_REF_MODEL` (`tools/box.sh` exports it into every box command) is no
        /// source of the server's model: it is no second naming beside a flag, whatever it holds,
        /// and no model for a start that names none. The start that names none is refused by
        /// name, and the refusal does not tell the user to set the gates' variable.
        #[test]
        fn the_gates_variable_names_no_model_for_a_start() {
            let word = Some(Word::Seat(seat("qwen38")));
            let reference = |value: OsString| [(OsString::from("BLOOMERY_REF_MODEL"), value)];
            early(
                word,
                &line("--hf o/r"),
                reference(OsString::from("other.gguf")),
            )
            .expect("the flag names the model and the variable names none");
            early(word, &line("--hf o/r"), []).expect("no variable was supplied");
            for vars in [reference(OsString::from("other.gguf")).to_vec(), Vec::new()] {
                let e = early(word, &[], vars).expect_err("no flag names a model");
                assert!(
                    e.to_string().contains("no model file")
                        && !e.to_string().contains("BLOOMERY_REF_MODEL"),
                    "{e}"
                );
                assert_eq!(code_of(&e), Code::NoModel, "{e}");
            }
            #[cfg(unix)]
            {
                use std::os::unix::ffi::OsStringExt;
                early(
                    word,
                    &line("--hf o/r"),
                    reference(OsString::from_vec(vec![0xff])),
                )
                .expect("a variable the start does not read is not checked for UTF-8");
            }
        }

        /// The code a refusal of the start path ends with: a [`Refusal`] in the error.
        fn code_of(e: &GateError) -> Code {
            e.downcast_ref::<Refusal>()
                .map(|r| r.code)
                .expect("a typed refusal")
        }

        /// The agent contract's flags come out wherever they stand and take no value of their
        /// own: a value that spells one (an alias named `--json`) is left to its flag.
        #[test]
        fn the_agent_flags_come_out_of_the_arguments() {
            let (agent, rest) = take_agent(&line(
                "--json --model glm --alias --json --dry-run --revision abc --ctx-size 8",
            ))
            .expect("flags");
            assert_eq!(
                agent,
                Agent {
                    json: true,
                    dry_run: true,
                    recommend: false,
                    events: false,
                    revision: Some("abc".to_owned()),
                }
            );
            assert_eq!(rest, line("--model glm --alias --json --ctx-size 8"));
            let (agent, rest) = take_agent(&line("--recommend")).expect("flags");
            assert!(agent.recommend && !agent.events && rest.is_empty());
            let (agent, rest) = take_agent(&line("--recommend --events")).expect("flags");
            assert!(agent.recommend && agent.events && rest.is_empty());
            let e = take_agent(&line("--revision")).expect_err("no value");
            assert_eq!(code_of(&e), Code::Usage);
        }

        /// `--events` is `--recommend`'s stream: with no `--recommend` or with `--json` it is a usage
        /// refusal that names the flags to give.
        #[test]
        fn the_event_stream_is_recommends_and_takes_no_document_flag() {
            let agent = |text: &str| take_agent(&line(text)).expect("flags").0;
            check_events(&agent("--recommend --events")).expect("the stream");
            check_events(&agent("--recommend --json")).expect("the document");
            for text in [
                "--events",
                "--events --dry-run",
                "--recommend --events --json",
            ] {
                let e = check_events(&agent(text)).expect_err("refused");
                assert_eq!(code_of(&e), Code::Usage, "{text}");
                assert!(e.to_string().contains("--events"), "{e}");
            }
        }

        /// The lines of a `--recommend --events` carry the entries the one document holds, each as
        /// the row was decided: the machine first with the count, a `model` line a row in the
        /// order they were decided, `done` last; and without `--events` the same entries come out
        /// in the catalog's order, whatever the order they were decided in.
        #[test]
        fn the_event_lines_hold_the_documents_entries() {
            let models: Vec<&'static catalog::Model> = catalog::models().iter().take(3).collect();
            let machine = catalog::Machine {
                class: model::placement::devices::CardClass::Ampere,
                card_bytes: 1 << 40,
                cache_free_bytes: 1 << 50,
            };
            let outcome = |at: usize, model: &'static catalog::Model| {
                let target = CatalogRef {
                    model,
                    variant: None,
                };
                catalog::pick(
                    &target,
                    &machine,
                    &mut |_| {
                        if at.is_multiple_of(2) {
                            catalog::Avail::Present {
                                download_bytes: 7,
                                held: 0,
                            }
                        } else {
                            catalog::Avail::NotInRepo
                        }
                    },
                    &mut |_| {
                        Ok(catalog::Plan {
                            place: "a".to_owned(),
                            ctx: 4096,
                            slots: 1,
                            host_bytes: 0,
                            paged_bytes: 0,
                            tiers: None,
                            fit: catalog::Fit::Planned,
                            need_bytes: Some(1 << 30),
                        })
                    },
                )
            };
            let entries: Vec<Value> = models
                .iter()
                .enumerate()
                .map(|(at, m)| catalog::model_json(m, &outcome(at, m)))
                .collect();
            assert!(entries[0]["pick"].is_object() && entries[1]["pick"].is_null());
            // The entry is the contract's `/2` one: the pick's need, and a machine pick key that is
            // null where no machine was asked.
            assert_eq!(entries[0]["pick"]["need"], 1 << 30);
            assert_eq!(entries[0]["pick"]["short"], 0);
            // PIN(2026-12-08): was `1 << 30` (the pick's `room` made equal to its `need`). A CUDA
            // pick's plan spans the cards and the host, so no one reading is its room: `room` is
            // `null`, never `need` (the lead's decision, docs/agents.md section 1).
            assert!(entries[0]["pick"]["room"].is_null());
            assert!(entries[0]["pick"]["disk_short"].is_null());
            assert!(entries[0].get("machine_pick").is_some_and(Value::is_null));
            let machine_json = json!({"class": "ampere", "cards": []});
            let disk_json = catalog::recommend::disk(std::path::Path::new("/models"), 1 << 50);
            let decided_order = [2usize, 0, 1];
            let run = |events: bool| {
                let mut lines: Vec<String> = Vec::new();
                let mut emit = |e: &Event<'_>| lines.push(event::render(e));
                let kept = {
                    let mut rows = Rows::new(events, 3, &mut emit);
                    rows.machine(&machine_json, &disk_json);
                    for i in decided_order {
                        rows.decided(i, entries[i].clone());
                    }
                    rows.done();
                    rows.entries()
                };
                (lines, kept)
            };
            let (lines, _) = run(true);
            let doc = catalog::recommend::document(
                machine_json.clone(),
                disk_json.clone(),
                &entries,
                None,
            );
            assert_eq!(doc["schema"], "bloomery.recommend/2");
            let parsed: Vec<Value> = lines
                .iter()
                .map(|l| serde_json::from_str(l).expect("a line is JSON"))
                .collect();
            assert_eq!(parsed.len(), 5, "{lines:?}");
            assert_eq!(parsed[0]["event"], "machine");
            assert_eq!(parsed[0]["machine"], doc["machine"]);
            assert_eq!(
                parsed[0]["disk"], doc["disk"],
                "the stream says the volume too"
            );
            assert_eq!(parsed[0]["models"], 3);
            for (line, i) in parsed[1..4].iter().zip(decided_order) {
                assert_eq!(line["event"], "model");
                assert_eq!(line["model"], doc["models"][i], "row {i}");
            }
            assert_eq!(
                parsed[4],
                json!({"schema": "bloomery.event/1", "event": "done"})
            );
            let (lines, kept) = run(false);
            assert!(lines.is_empty(), "no events asked, none printed: {lines:?}");
            assert_eq!(
                json!(kept),
                doc["models"],
                "the document's rows are the catalog's order"
            );
        }

        /// A pick the models volume cannot take ends a start and a dry run as `disk-short` (82),
        /// in the words both seats share ([`catalog::recommend::disk_refusal`]), with no `start`
        /// in the dry run's document, and a pick it can take ends in neither. Mutant: the refusal
        /// built for a pick that lacks no disk, or in another class.
        #[test]
        fn a_pick_the_volume_cannot_take_ends_as_disk_short() {
            let target = CatalogRef::parse("qwen3").expect("a model");
            let row = target.model.rows.first().expect("a row");
            let machine = Machine {
                census: Vec::new(),
                class: model::placement::devices::CardClass::Ampere,
                host_room: 1 << 40,
                host_capacity: 1 << 40,
                cache_root: std::path::PathBuf::from("/models"),
                cache_free: 100,
            };
            let picked = |disk_short| catalog::Picked {
                row,
                plan: catalog::Plan {
                    place: "a".to_owned(),
                    ctx: 4096,
                    slots: 1,
                    host_bytes: 0,
                    paged_bytes: 0,
                    tiers: None,
                    fit: catalog::Fit::Planned,
                    need_bytes: Some(1 << 30),
                },
                download_bytes: 130,
                disk_short,
            };
            assert!(disk_refusal(&target, &picked(None), &machine).is_none());
            let refusal = disk_refusal(&target, &picked(Some(30)), &machine).expect("a refusal");
            assert_eq!(refusal.code, Code::DiskShort);
            assert!(
                refusal.next.is_empty(),
                "no flag moves the models directory"
            );
            let said = refusal.to_string();
            assert!(
                said.contains("/models")
                    && said.contains("130 bytes left to write")
                    && said.contains("30 bytes short"),
                "{said}"
            );
            let argv = || vec!["--model".to_owned()];
            assert_eq!(catalog::recommend::dry_run_start(Some(30), argv), None);
            assert_eq!(catalog::recommend::dry_run_start(None, argv), Some(argv()));
        }

        /// A `--model` value is a catalog model by name, alias or seat word (with its variant),
        /// or a seat word the catalog has no model for; an unknown name lists both sets, and an
        /// existing path is `-m`'s.
        /// A start whose file picks the seat refuses as the class the seats' refusals name: a lever's
        /// bad value is the class `lever` whichever seats read it, a seat whose refusal names no class
        /// does not hide it, and refusals no seat classes stay unclassed.
        #[test]
        fn every_seat_refusing_in_one_class_ends_the_start_as_that_class() {
            let lever =
                || -> GateError { Refusal::new(Code::Lever, "BLOOMERY_X=\"b\" is refused").into() };
            let err = any_seat(|_| Err(lever()), || None).expect_err("every seat refuses");
            assert_eq!(start::class_of(&err), Some(Code::Lever));
            assert!(err.to_string().contains("BLOOMERY_X"), "{err}");
            let mixed = |w: Word| match w {
                Word::Decide => Err("a string refusal".into()),
                Word::Seat(_) => Err(lever()),
            };
            let err = any_seat(mixed, || None).expect_err("every seat refuses");
            assert_eq!(start::class_of(&err), Some(Code::Lever));
            let two = |w: Word| match w {
                Word::Decide => Err(Refusal::new(Code::NoFit, "no fit").into()),
                Word::Seat(_) => Err(lever()),
            };
            let err = any_seat(two, || None).expect_err("every seat refuses");
            assert_eq!(start::class_of(&err), None, "two classes name no one");
            let plain =
                any_seat(|_| Err("--ctx-size \"abc\"".into()), || None).expect_err("refused");
            assert_eq!(start::class_of(&plain), None);
            let one = |w: Word| match w {
                Word::Seat(m) if m == seat("glm") => Ok(()),
                _ => Err("not this seat".into()),
            };
            assert!(any_seat(one, || None).is_ok());
        }

        /// A start whose `--hf` repo's model narrows the seats ends as the class those seats'
        /// refusals name, as one whose every seat refuses does.
        #[test]
        fn a_models_seats_refusing_in_one_class_end_the_start_as_that_class() {
            let glm = |w: Word| match w {
                Word::Seat(m) if m == seat("glm") => {
                    Err(Refusal::new(Code::Lever, "BLOOMERY_X=\"b\" is refused").into())
                }
                _ => Ok(()),
            };
            let held = || {
                Some((
                    "--hf o/r holds a glm5next model".to_owned(),
                    vec![Word::Seat(seat("glm"))],
                ))
            };
            let err = any_seat(glm, held).expect_err("the seat the model comes to refuses");
            assert_eq!(start::class_of(&err), Some(Code::Lever));
            assert!(
                err.to_string()
                    .starts_with("--hf o/r holds a glm5next model"),
                "{err}"
            );
        }

        #[test]
        fn a_model_value_is_a_catalog_name_or_a_seat_word() {
            let seat = |word: &str| Some(Word::parse(word).expect("a seat word"));
            let (word, target) = name_of("glm").expect("a seat word that is a model's alias");
            assert_eq!(
                (word, target.map(|t| t.model.name)),
                (seat("glm"), Some("glm-5.3-flash"))
            );
            let (word, target) = name_of("qwen3.8-27b:nvfp4").expect("a model and its variant");
            assert_eq!(word, seat("qwen3"));
            assert_eq!(target.and_then(|t| t.variant), Some("nvfp4"));
            let (word, target) = name_of("decide").expect("a seat word with no model");
            assert_eq!((word, target), (Some(Word::Decide), None));
            let e = name_of("no-such-model").expect_err("unknown");
            assert_eq!(code_of(&e), Code::Usage);
            let text = e.to_string();
            assert!(
                text.contains("glm-5.3-flash") && text.contains("musespark"),
                "{text}"
            );
            let e = name_of("glm:no-such-variant").expect_err("unknown variant");
            assert_eq!(code_of(&e), Code::Usage);
            let dir =
                std::env::temp_dir().join(format!("bloomery-serve-model-{}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("dir");
            let path = dir.to_str().expect("utf8");
            let e = name_of(path).expect_err("a path");
            assert_eq!(code_of(&e), Code::Usage);
            let refusal = e.downcast_ref::<Refusal>().expect("typed");
            assert_eq!(refusal.next, vec![vec!["-m".to_owned(), path.to_owned()]]);
            std::fs::remove_dir_all(dir).expect("clean");
        }

        /// A catalog name alone names the model (the pick turns it into a repo), so the start's
        /// check passes where a seat word alone is "no model file"; a variant beside `-m` is the
        /// model named twice, and nothing named is `no-model`.
        #[test]
        fn a_catalog_name_names_the_model_before_the_fetch() {
            let (word, name) = name_of("glm").expect("name");
            early_named(word, name, &[], [], &no_hub).expect("a name is a model");
            let (word, _) = name_of("glm").expect("name");
            let e = early_named(word, None, &[], [], &no_hub).expect_err("a word alone");
            assert_eq!(code_of(&e), Code::NoModel);
            let (word, name) = name_of("glm:Q8_0").expect("name");
            let e = early_named(word, name, &line("-m /x.gguf"), [], &no_hub).expect_err("twice");
            assert!(e.to_string().contains("named twice"), "{e}");
            let (word, name) = name_of("glm").expect("name");
            early_named(word, name, &line("-m /x.gguf"), [], &no_hub)
                .expect("a name beside -m picks the seat");
        }

        /// What a start checks before the fetch ([`early`]): with a seat word, the seat's usage
        /// and its refusal of a value, llama-server's placement flags out of its view; with none,
        /// arguments accepted by any seat pass, and an argument every seat
        /// refuses names each seat once. `--list-devices` is left to the start.
        #[test]
        fn a_start_checks_its_arguments_before_the_fetch() {
            let qwen38 = Some(Word::Seat(seat("qwen38")));
            let refusal = |word, s: &str| early(word, &line(s), []).expect_err(s).to_string();
            let usage = refusal(qwen38, "--hf o/r --help");
            assert!(usage.starts_with("usage: bloomery-serve-qwen38"), "{usage}");
            let value = refusal(qwen38, "--hf o/r -ngl 99 --ctx-size abc");
            assert!(value.starts_with("--ctx-size \"abc\""), "{value}");
            // Values a seat's run refuses from the arguments alone, before the model.
            let ds41 = Some(Word::Seat(seat("ds41")));
            let qwen3 = Some(Word::Seat(seat("qwen3")));
            let glm = Some(Word::Seat(seat("glm")));
            for word in [qwen38, ds41, qwen3, glm, Some(Word::Decide), None] {
                for s in [
                    "--hf o/r --mmproj p.gguf --no-mmproj",
                    "--hf o/r --no-mmproj --mmproj p.gguf",
                ] {
                    let e = refusal(word, s);
                    assert!(e.contains("the two flags contradict"), "{word:?} {s}: {e}");
                }
            }
            for (word, s, why) in [
                (
                    ds41,
                    "--hf o/r --ctx-size 0",
                    "each of the 1 slots serves 0 positions",
                ),
                (
                    ds41,
                    "--hf o/r --parallel 4 -c 7",
                    "each of the 4 slots serves 1 positions",
                ),
                (qwen3, "--hf o/r --cache-type-k fp8", "--cache-type-k takes"),
                (
                    ds41,
                    "--hf o/r -ctk q8_0 -ctv hq4",
                    "MLA shares one K=V latent cache",
                ),
                (
                    glm,
                    "--hf o/r -ctk q8_0 -ctv hq4",
                    "MLA shares one K=V latent cache",
                ),
            ] {
                let e = refusal(word, s);
                assert!(e.contains(why), "{s}: {e}");
            }
            for word in Model::all().map(|m| Some(Word::Seat(m))) {
                let e = refusal(word, "--hf o/r --ctx-size 1 --parallel 2");
                assert!(
                    e.contains("--parallel") || e.contains("slots"),
                    "{word:?}: {e}"
                );
                // `--slot-ctx` beside `--ctx-size`, and `--parallel auto` beside it, name both
                // flags on every seat.
                for (s, why) in [
                    (
                        "--hf o/r --slot-ctx 8192 -c 8192",
                        "--slot-ctx 8192 beside --ctx-size",
                    ),
                    (
                        "--hf o/r --parallel auto -c 8192",
                        "--parallel auto beside --ctx-size",
                    ),
                ] {
                    let e = refusal(word, s);
                    assert!(e.contains(why), "{word:?} {s}: {e}");
                }
            }
            // `--slot-ctx` is a slot's share: four slots of one position each, which ds41's
            // check names, where the same number read as the total would leave each none.
            let e = refusal(ds41, "--hf o/r --parallel 4 --slot-ctx 1");
            assert!(e.contains("each of the 4 slots serves 1 positions"), "{e}");
            // `--parallel auto` is taken by each generative CUDA seat whose body keeps resident
            // slots; the CPU `host` seat, and a seat whose body holds one sequence, refuse it by
            // name (below).
            let seats = [
                seat("mimo2"),
                seat("minimaxm3"),
                seat("flint"),
                seat("nemotron"),
                seat("raon1"),
                seat("musespark"),
                seat("inkling2"),
                #[cfg(feature = "solar2")]
                seat("solar2"),
                #[cfg(feature = "ernie55")]
                seat("ernie55"),
                #[cfg(feature = "kimik3")]
                seat("kimik3"),
                #[cfg(feature = "mistral5-chat")]
                seat("mistral5"),
                #[cfg(feature = "ergo")]
                seat("ergo"),
                #[cfg(feature = "glimmer")]
                seat("glimmer"),
                #[cfg(feature = "ling33")]
                seat("ling33"),
            ]
            .map(|m| Some(Word::Seat(m)));
            for word in [qwen38, ds41, qwen3, glm].into_iter().chain(seats) {
                for s in [
                    "--hf o/r --parallel auto",
                    "--hf o/r --parallel auto --slot-ctx 32768",
                    "--hf o/r -np auto",
                ] {
                    early(word, &line(s), []).unwrap_or_else(|e| panic!("{word:?} {s}: {e}"));
                }
            }
            let one_sequence = [
                "host",
                #[cfg(feature = "glmloop")]
                "glmloop",
            ];
            for name in one_sequence {
                for n in ["2", "auto"] {
                    let word = Some(Word::Seat(seat(name)));
                    let e = refusal(word, &format!("--hf o/r --parallel {n}"));
                    assert!(
                        e.contains(&format!(
                            "--parallel {n}: the {name} body holds one sequence"
                        )),
                        "{name}: {e}"
                    );
                }
            }
            let nemotron = Some(Word::Seat(seat("nemotron")));
            for s in [
                "--hf o/r --parallel 1",
                "--hf o/r --parallel 2",
                "--hf o/r --alias --levers --parallel 1",
            ] {
                early(nemotron, &line(s), []).expect(s);
            }
            for (word, s) in [
                (qwen38, "--hf o/r --alias --cpu_moe --plan"),
                (qwen38, "--hf o/r --alias --cache-ram --ctx-size 8192"),
                (qwen38, "--hf o/r --alias -cram --ctx-size 8192"),
                (qwen38, "--hf o/r --alias --place --ctx-size 8192"),
                (qwen38, "--hf o/r --alias --hf --ctx-size 8192"),
                (qwen38, "--hf o/r --alias --model --ctx-size 8192"),
                (qwen38, "--hf o/r --alias --head --ctx-size 8192"),
                (qwen38, "--hf o/r --alias --embd-hf --ctx-size 8192"),
                (
                    qwen38,
                    "--hf nvidia/Qwen3.8-Flash-Next-FP4-Local --alias --cache-ram -ngl all",
                ),
                (ds41, "--hf o/r --parallel 4 -c 8"),
                (ds41, "--hf o/r -ctk hq4"),
                (ds41, "--hf o/r --cache-type-k hq4_1 --cache-type-v hq4_1"),
                (glm, "--hf o/r -ctk hq4"),
                (glm, "--hf o/r --cache-type-k q8_0 --cache-type-v q8_0"),
                (qwen3, "--hf o/r --cache-type-k q8_0"),
                (qwen3, "--hf o/r -ctk q8_0 -ctv hq4"),
                (qwen38, "--hf o/r -ctk q8_0 -ctv hq4"),
                (qwen38, "--hf o/r --cache-type-k hq4_1 --cache-type-v hq3"),
                (
                    Some(Word::Seat(seat("flint"))),
                    "--hf o/r -ctk q8_0 -ctv hq4",
                ),
                #[cfg(feature = "ergo")]
                (Some(Word::Seat(seat("ergo"))), "--hf o/r -ctk hq4 -ctv hq3"),
                #[cfg(feature = "glimmer")]
                (
                    Some(Word::Seat(seat("glimmer"))),
                    "--hf o/r --cache-type-k q8_0 --cache-type-v hq4",
                ),
                #[cfg(feature = "glimmer")]
                (
                    Some(Word::Seat(seat("glimmer"))),
                    "--hf o/r -ctk hq4_1 -ctv hq3",
                ),
            ] {
                early(word, &line(s), []).expect(s);
            }
            if cfg!(feature = "vision") {
                // The repository may hold the projector that supplies this limit.
                early(glm, &line("--hf o/r --image-max-tokens 1024"), [])
                    .expect("a vision build may pick the repository's projector");
            }
            for taken in [
                "--hf o/r -ngl 99 --ctx-size 8192",
                "--hf o/r --prefill steps",
                "--list-devices --frobnicate",
            ] {
                early(None, &line(taken), []).expect(taken);
            }
            let config = refusal(None, "--hf o/r --head-config c");
            assert!(
                config.contains("--head-config c without --head"),
                "{config}"
            );
            let conflict = refusal(qwen38, "--hf o/r --head h");
            assert!(
                conflict.contains("--model qwen38 with --head h"),
                "{conflict}"
            );
            let head = refusal(None, "--hf o/r --head h --alias x");
            assert!(head.contains("--alias"), "{head}");
            assert!(
                head.contains("usage: bloomery-serve [--model decide]"),
                "{head}"
            );
            early(None, &line("--hf o/r --head h"), []).expect("a head picks decide");
            let every = refusal(None, "--hf o/r --frobnicate 1");
            let mut named: Vec<&str> = every
                .lines()
                .skip(1)
                .flat_map(|l| {
                    let (seats, why) = l
                        .trim_start()
                        .strip_prefix("--model ")
                        .and_then(|l| l.split_once(": "))
                        .expect(l);
                    assert!(why.contains("--frobnicate"), "{l}");
                    seats.split(", ")
                })
                .collect();
            named.sort_unstable();
            let mut words: Vec<&str> = Model::all()
                .map(Model::word)
                .chain([serve::decide::WORD])
                .collect();
            words.sort_unstable();
            assert_eq!(named, words, "{every}");
        }

        /// llama-server's placement variables are the generative seats': the decide seat, named or
        /// picked by the file, reads its arguments without them, as its start does, so a refused
        /// split mode leaves it, and an argument it refuses names both readings.
        #[test]
        fn the_decide_seat_reads_no_placement_variable_before_the_fetch() {
            let row = || {
                [(
                    OsString::from("LLAMA_ARG_SPLIT_MODE"),
                    OsString::from("row"),
                )]
            };
            for word in [Some(Word::Decide), None] {
                early(word, &line("--hf o/r"), row()).expect("decide takes it");
            }
            let side = early(None, &line("--hf o/r --embd-hf o/embedding"), row())
                .expect_err("no seat serves embeddings with this placement")
                .to_string();
            assert!(side.contains("no row split"), "{side}");
            assert!(
                side.contains("--model decide: --embd-model: the decide seat"),
                "{side}"
            );
            let named = early(Some(Word::Seat(seat("qwen38"))), &line("--hf o/r"), row());
            assert!(named.expect_err("row").to_string().contains("no row split"));
            let both = early(None, &line("--hf o/r --frobnicate 1"), row())
                .expect_err("no seat")
                .to_string();
            let decide = format!("--model {}: ", serve::decide::WORD);
            let lines: Vec<&str> = both.lines().skip(1).map(str::trim_start).collect();
            assert_eq!(lines.len(), 2, "{both}");
            assert!(lines.iter().any(|l| l.contains("no row split")), "{both}");
            assert!(
                lines
                    .iter()
                    .any(|l| l.starts_with(&decide) && l.contains("--frobnicate")),
                "{both}"
            );
        }

        /// The host seat's word is the seat the launcher's host ask is placed for: the flags a
        /// card seat refuses are the ones this seat takes.
        #[test]
        fn the_host_seat_is_the_seat_the_host_ask_is_for() {
            assert_eq!(Model::host().word(), llama_place::HOST_SEAT);
        }

        /// A start that finds no card in view, on a file only a card seat serves, is refused with
        /// the card reading's cause first and the host seat's list of what its engine runs none of
        /// kept as the detail, in the class `no-device` (69), not the host's `unsupported` (65).
        #[test]
        fn no_card_in_view_names_its_cause_before_the_hosts_list() {
            let host = Refusal::new(
                Code::Unsupported,
                "/m/x.gguf: the host engine (no card, every layer on the host stage) runs none of: \
                 a, b",
            );
            let cause = "no card is visible: CUDA_VISIBLE_DEVICES=GPU-gone names none of the cards \
                         the driver lists (nvidia-smi lists: 0 NVIDIA RTX A6000 (GPU-1))";
            let said = caused_by(cause, seat("ds41"), host);
            assert!(said.message.starts_with(cause), "{}", said.message);
            assert!(
                said.message
                    .contains("--model ds41 serves this file on a card")
                    && said.message.contains("runs none of: a, b"),
                "{}",
                said.message
            );
            assert_eq!(said.code, Code::NoDevice);
        }

        /// The keys a start holds a `POST /shutdown` to before its server is up are the ones the
        /// server will have, wherever a switch stands on the line: before the key, and last on it
        /// with the key read from its variable, which the launcher puts behind the line. The address
        /// is read from the same pairs. Mutant: `--no-keep-cache` taken out of the launcher's
        /// `SWITCHES` (a line that has it reads no key, or no host).
        #[test]
        fn the_early_listener_has_the_seat_s_keys_beside_a_switch() {
            // The set as its flags make it, printed: the type compares no other way.
            let set = |keys: &[&str]| {
                let mut set = serve::flag::ApiKeys::default();
                for key in keys {
                    set.add("--api-key", key).expect("a key");
                }
                format!("{set:?}")
            };
            let env = |vars: &[(&str, &str)]| -> Vec<(String, String)> {
                vars.iter()
                    .map(|&(name, value)| (name.to_owned(), value.to_owned()))
                    .collect()
            };
            const NONE: &[(&str, &str)] = &[];
            const KEY: &[(&str, &str)] = &[("LLAMA_API_KEY", "sk-var")];
            /// A command line, the variables set, and the keys the start takes.
            type Case<'a> = (&'a str, &'a [(&'a str, &'a str)], &'a [&'a str]);
            let cases: [Case; 8] = [
                ("--slot-save-path /d --api-key sk-one", NONE, &["sk-one"]),
                (
                    "--slot-save-path /d --no-keep-cache --api-key sk-one",
                    NONE,
                    &["sk-one"],
                ),
                (
                    "--no-mmproj --api-key sk-one --no-keep-cache",
                    NONE,
                    &["sk-one"],
                ),
                ("--no-mmproj-offload --api-key sk-one", NONE, &["sk-one"]),
                ("--slot-save-path /d --no-keep-cache", KEY, &["sk-var"]),
                (
                    "--no-keep-cache --api-key sk-one --no-keep-cache",
                    KEY,
                    &["sk-one", "sk-var"],
                ),
                ("--slot-save-path /d --no-keep-cache", NONE, &[]),
                // The spelling as another flag's value is that value.
                (
                    "--alias --no-keep-cache --api-key sk-one",
                    NONE,
                    &["sk-one"],
                ),
            ];
            for (args, vars, keys) in cases {
                let got = early_listen(&line(args), &env(vars)).expect(args);
                assert_eq!(
                    format!("{:?}", got.keys),
                    set(keys),
                    "{args} under {vars:?}"
                );
            }
            let got = early_listen(
                &line("--no-keep-cache --host 0.0.0.0 --no-keep-cache"),
                &env(&[("LLAMA_ARG_PORT", "9")]),
            )
            .expect("an address");
            assert_eq!((got.host.as_str(), got.port), ("0.0.0.0", 9));
        }

        /// The launcher pairs flags with values before any seat parses ([`llama_launch::serve_args`]),
        /// so a flag a parser reads with no value and the launcher does not know as one would take the
        /// next flag off the line there: a key, an address, a model. Every flag-shaped word of the
        /// parsers' sources is put to every seat, the decide seat and the side model's reader, each
        /// followed by a flag none of them knows. A reader that then asks for that second flag's value
        /// took none for the first, and the launcher must say the same. Mutants: any of the launcher's
        /// `SWITCHES` taken out; a parser given a new switch the launcher does not list.
        #[test]
        fn the_launcher_and_the_seats_agree_on_the_flags_with_no_value() {
            use std::collections::BTreeSet;
            const NEXT: &str = "--bloomery-probe";

            let own = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
            let mut words: BTreeSet<String> = BTreeSet::new();
            for dir in [
                "src",
                "src/side_seat",
                "src/bin/shared/serve_seats",
                "../serve/src",
            ] {
                for entry in std::fs::read_dir(own.join(dir)).expect(dir) {
                    let path = entry.expect("an entry").path();
                    if path.extension().is_none_or(|e| e != "rs") {
                        continue;
                    }
                    let text = std::fs::read_to_string(&path).expect("a source file");
                    let flags = text
                        .split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '-' | '_')))
                        .filter(|w| {
                            w.starts_with('-')
                                && w.trim_start_matches('-')
                                    .starts_with(|c: char| c.is_ascii_lowercase())
                        });
                    words.extend(flags.map(str::to_owned));
                }
            }
            words.remove(NEXT);

            let asks_next =
                |e: GateError| e.to_string().starts_with(&format!("{NEXT} needs a value"));
            let mut switches: BTreeSet<&str> = BTreeSet::new();
            let mut bad = Vec::new();
            for word in &words {
                let args = [word.clone(), NEXT.to_owned()];
                let mut readers: Vec<&str> = SEATS
                    .iter()
                    .filter(|seat| (seat.check)(&args, false, false).is_err_and(asks_next))
                    .map(|seat| seat.word)
                    .collect();
                if decide::check(&args, false).is_err_and(asks_next) {
                    readers.push(serve::decide::WORD);
                }
                // The side model's reader hands on what is not its own, so a flag it read with no
                // value leaves the second one alone.
                let beside = [line("--embd-model m.gguf"), args.to_vec()].concat();
                if side_seat::Flags::take(&beside).is_ok_and(|(_, rest)| rest == [NEXT]) {
                    readers.push("the side model");
                }
                if readers.is_empty() {
                    continue;
                }
                switches.insert(word);
                if llama_launch::serve_args(&args).count() != 2 {
                    bad.push(format!(
                        "{word}: {} read it with no value, and the launcher gives it the next \
                         argument",
                        readers.join(", ")
                    ));
                }
            }
            for known in [
                "--plan",
                "--no-mmproj",
                "--no-mmproj-offload",
                serve::flag::NO_KEEP_CACHE,
                "--embd-no-mmproj",
            ] {
                if !switches.contains(known) {
                    bad.push(format!(
                        "{known}: no reader was seen to read it with no value"
                    ));
                }
            }
            assert!(bad.is_empty(), "{}", bad.join("\n"));
        }

        /// The seats whose models may keep their row tables in a file of their own, V4.1 and Hy4, take
        /// `--ple`, and every other seat refuses it by name.
        #[test]
        fn the_engram_file_flag_is_the_seats_with_row_tables() {
            const TAKE: [&str; 2] = ["ds41", "hy4"];
            let args = line("--ple tables.gguf");
            for seat in SEATS {
                let got = (seat.check)(&args, false, false).map_err(|e| e.to_string());
                match got {
                    Ok(_) => assert!(TAKE.contains(&seat.word), "{} took --ple", seat.word),
                    Err(e) => {
                        assert!(!TAKE.contains(&seat.word), "{e}");
                        assert!(e.contains("--ple"), "{}: {e}", seat.word);
                    }
                }
            }
        }

        #[test]
        fn record_options_skip_alias_values_at_every_seat() {
            const CASE: &str = "SERVE_RECORD_ALIAS_SEAT";
            if let Ok(case) = std::env::var(CASE) {
                let (word, mode) = case.split_once(':').unwrap();
                let args = line(if mode == "schema" {
                    "--records-schema"
                } else {
                    "--alias --records-schema --ctx-size abc"
                });
                let result = match Word::parse(word).unwrap() {
                    Word::Seat(seat) => (entries(seat).0)(&args, &side_seat::Flags::default()),
                    Word::Decide => decide::run(
                        &args,
                        serve::decide::HeadFrom::Given {
                            head: "h".into(),
                            config: None,
                        },
                        None,
                    ),
                };
                let e = result
                    .expect_err("the seat must parse the invalid arguments")
                    .to_string();
                assert!(e.contains("--ctx-size") || e.contains("--alias"), "{e}");
                println!("seat parsed its arguments");
                return;
            }
            let mut refused = Vec::new();
            for word in Model::all().map(Model::word).chain([serve::decide::WORD]) {
                for mode in ["alias", "schema"] {
                    let output = std::process::Command::new(std::env::current_exe().unwrap())
                        .args([
                            "--exact",
                            "drive::tests::record_options_skip_alias_values_at_every_seat",
                            "--nocapture",
                            "--skip",
                            "--records-schema",
                        ])
                        .env_clear()
                        .env(CASE, format!("{word}:{mode}"))
                        .output()
                        .unwrap();
                    let out = String::from_utf8_lossy(&output.stdout);
                    let err = String::from_utf8_lossy(&output.stderr);
                    let answered = if mode == "schema" {
                        out.lines().any(|l| l.starts_with('{'))
                            && !out.contains("seat parsed its arguments")
                    } else {
                        out.contains("seat parsed its arguments")
                    };
                    if !output.status.success() || !answered {
                        refused.push(format!("{word} {mode}: {out} {err}"));
                    }
                }
            }
            assert!(refused.is_empty(), "{}", refused.join("\n"));
        }

        /// A key file the start reads before the fetch and the seat reads again is one snapshot
        /// (`serve::flag::ApiKeys::add`): a pipe gives its keys to both, and is opened once.
        #[test]
        fn a_piped_key_file_is_read_once_for_the_check_and_the_seat() {
            let dir =
                std::env::temp_dir().join(format!("bloomery-piped-key-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let fifo = dir.join("keys");
            let made = std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap();
            assert!(made.success(), "mkfifo: {made}");
            // The writer offers one key, then an empty second stream after the release pipe opens.
            let release = dir.join("release");
            assert!(
                std::process::Command::new("mkfifo")
                    .arg(&release)
                    .status()
                    .unwrap()
                    .success()
            );
            let mut writer = bloomery_gpu_gates::serve_client::Served::spawn_cmd(
                std::process::Command::new("sh"),
                &[
                    "-c",
                    "printf 'piped\\n' > \"$1\"; read -r _ < \"$2\"; : > \"$1\"",
                    "sh",
                    fifo.to_str().unwrap(),
                    release.to_str().unwrap(),
                ],
                &dir,
            )
            .unwrap();
            let args = line(&format!("--api-key-file {}", fifo.display()));
            let early_args = [line("--hf o/r"), args.clone()].concat();
            early(Some(Word::Seat(seat("qwen38"))), &early_args, [])
                .expect("the check reads the key");
            std::fs::write(&release, b"\n").unwrap();
            (entries(seat("qwen38")).1)(&args, false, false).expect("the seat takes the same key");
            // The parse opened nothing: open the pipe for the spent writer.
            std::fs::read(&fifo).unwrap();
            assert!(writer.child.wait().unwrap().success());
            std::fs::remove_dir_all(&dir).unwrap();
        }

        /// The ubatch size the qwen38 and decide seats take is held to the engine's before the
        /// fetch (`ubatch_rule` in their checks), under both spellings and `LLAMA_ARG_UBATCH`.
        #[test]
        fn a_ubatch_size_is_checked_before_the_fetch() {
            let ub = |word, s: &str, env: &[(&str, &str)]| {
                let vars = env.iter().map(|&(k, v)| (k.into(), v.into()));
                early(Some(word), &line(s), vars)
            };
            let none: &[(&str, &str)] = &[];
            for word in [Word::Seat(seat("qwen38")), Word::Decide] {
                for (s, env) in [
                    ("--hf o/r -ub 4097", none),
                    ("--hf o/r --ubatch-size 4097", none),
                    ("--hf o/r", &[("LLAMA_ARG_UBATCH", "4097")]),
                ] {
                    let e = ub(word, s, env).expect_err(s).to_string();
                    assert!(
                        e.contains("--ubatch-size 4097 is not a ubatch size"),
                        "{s}: {e}"
                    );
                }
                ub(word, "--hf o/r -ub 48", none).expect("48 is a size");
            }
            let e = ub(Word::Seat(seat("qwen38")), "--hf o/r -ub 0", none).expect_err("0");
            assert!(
                e.to_string()
                    .contains("--ubatch-size 0 is not a ubatch size"),
                "{e}"
            );
        }

        /// A start by name whose file names a decision head says the head's own sentence and ends
        /// `unsupported`: the pick waiting for a generative seat's plan is dropped first, and its
        /// refusal (the `no-fit` of a plan that was never made) does not take the head's place.
        #[test]
        fn a_head_start_by_name_ends_in_its_own_refusal_not_the_picks() {
            let picks_refusal_ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let ran = picks_refusal_ran.clone();
            start::defer_pick(start::PendingPick {
                made: Box::new(|_| Ok(())),
                refused: Box::new(move |_, _| {
                    ran.store(true, std::sync::atomic::Ordering::SeqCst);
                    ExitCode::from(Code::NoFit.status())
                }),
            });
            start::plan_begins();
            let end = head_has_no_plan_to_wait_for().expect("a pick waits");
            assert_eq!(
                format!("{end:?}"),
                format!("{:?}", ExitCode::from(Code::Unsupported.status()))
            );
            assert!(!picks_refusal_ran.load(std::sync::atomic::Ordering::SeqCst));
            assert!(!start::pick_deferred(), "the pick is dropped");
            assert!(head_has_no_plan_to_wait_for().is_none(), "no pick, no end");
        }
    }
}
