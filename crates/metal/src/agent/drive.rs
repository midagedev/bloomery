//! The start of `bloomery-serve-metal`, in the order the agent contract gives: the command line
//! read, `--recommend` and `--dry-run` answered with a document on stdout, and a start that
//! serves binding its listener first (the `bound` event, `/health` answering `loading` with its
//! phase), then picking, fetching, planning and loading, then handing the listener to the server,
//! which prints `ready` itself. Every refusal on the way ends as its class with one `error`
//! event ([`super::refuse`]).
//!
//! What touches this Mac (the census, the hub and the cache, the session) is behind [`World`], so
//! the whole order is run by a host test with a scripted machine and no card.

use std::cell::RefCell;
use std::path::Path;

use hf::RepoRef;
use hf::catalog::Avail;
use hf::catalog::recommend;
use hf::fetch::Event as FetchEvent;
use hf::source::Source;
use serde_json::{Map, Value, json};
use serve::event::{self, Event};
use serve::exit::Code;
use serve::listener::{Listener, Phase};
use serve::{COMMIT, ServeError, Server};

use super::NAME;
use super::fit::{Fits, Unfit, Wants};
use super::flags::{self, Agent, Args, USAGE};
use super::pick::{
    self, Asked, Machine, Offers, Outcome, PLACE, Picked, Plan, PlanRefusal, Room, Rooms, Row,
    Target, Why,
};
use super::progress::Tally;
use super::refuse::{self, Out, Refusal};
use crate::model_arg::{self, Model as Resolved};

/// What a start reads of the process's levers, taken in `main` before the start.
#[derive(Clone, Copy, Debug, Default)]
pub struct Env<'a> {
    /// `BLOOMERY_MTP_WIDTH`.
    pub width: Option<&'a str>,
    /// `BLOOMERY_METAL_MX8`.
    pub mx8: Option<&'static str>,
}

/// What a start asks of the machine it runs on.
pub trait World {
    /// This Mac: its devices, the host's room and the cache's.
    fn machine(&mut self) -> Result<Machine, Refusal>;

    /// What the hub's listing and the cache hold of `row`'s files. A refusal that is not the
    /// network's ends the pick by name.
    fn listed(&mut self, row: &'static Row) -> Result<Avail, Refusal>;

    /// The plan of `row`, read from its header, at `free` bytes of the device's room and under the
    /// start's flags (`wants`): the verdict a start of the row would reach after its download.
    fn plan(&mut self, row: &'static Row, wants: &Wants, free: u64) -> Result<Plan, PlanRefusal>;

    /// The model `source` names, fetched into the cache as `events` say.
    fn resolve(
        &mut self,
        source: &Source,
        events: &mut dyn FnMut(&FetchEvent<'_>),
    ) -> Result<Resolved, Refusal>;

    /// What the file at `path` asks of the device under `wants`, against `free` bytes of its room.
    fn fits(&mut self, path: &Path, wants: &Wants, free: u64) -> Result<Fits, Unfit>;

    /// Opens the session of `model` and makes the server over `listener`.
    fn open(&mut self, args: Args, model: &Resolved, listener: Listener)
    -> Result<Server, Refusal>;
}

/// How a start ended before it served, or the server it ends in.
pub enum Prepared {
    /// The start answered or refused: the process exits with this status.
    Done(u8),
    /// The server to run.
    Serve(Box<Server>),
}

/// The start of a process: everything up to the server, then the server. The status the process
/// exits with.
pub fn run(world: &mut dyn World, out: &mut dyn Out, argv: &[String], env: &Env<'_>) -> u8 {
    match prepare(world, out, argv, env) {
        Prepared::Done(status) => status,
        Prepared::Serve(server) => {
            let ended = server.run();
            refuse::ended(out, &ended)
        }
    }
}

/// Everything a start does before the server runs.
pub fn prepare(
    world: &mut dyn World,
    out: &mut dyn Out,
    argv: &[String],
    env: &Env<'_>,
) -> Prepared {
    match begin(world, out, argv, env) {
        Ok(prepared) => prepared,
        Err(refusal) => Prepared::Done(refuse::refuse(out, &refusal)),
    }
}

/// The release this build is: `bloomery-serve`'s version, the first word of the `/props`
/// `engine.version` the server answers ([`serve::VERSION`]). This crate's own package version is
/// not a release number, so `--version` never reads it.
fn release() -> &'static str {
    serve::VERSION
        .split_once(' ')
        .map_or(serve::VERSION, |(release, _)| release)
}

fn begin(
    world: &mut dyn World,
    out: &mut dyn Out,
    argv: &[String],
    env: &Env<'_>,
) -> Result<Prepared, Refusal> {
    let (agent, rest) = flags::take_agent(argv)?;
    if agent.version {
        out.stdout(&format!("{NAME} {} (commit {COMMIT})", release()));
        return Ok(Prepared::Done(0));
    }
    // The support table from the source, every backend's rows, with no model read; `--json`
    // carries every cell's call site, fact or note.
    if agent.support {
        let text = if agent.json {
            bloomery_placement::support::json()
        } else {
            bloomery_placement::support::table()
        };
        out.stdout(text.trim_end());
        return Ok(Prepared::Done(0));
    }
    if agent.help || argv.is_empty() {
        out.stdout(flags::LEAD);
        out.stdout(USAGE);
        out.stdout(&flags::models_text());
        return Ok(Prepared::Done(0));
    }
    let mut args = flags::parse(env.width, &rest)?;
    args.mx8 = env.mx8;
    let wants = Wants {
        ctx: args.ctx,
        draft: args.draft,
        image: image_bytes(&args)?,
        mx8: args.mx8,
        cache: flags::cache_asked(&args),
        bounds: args.image_bounds.named(),
        parallel: args.parallel,
    };
    let target = agent.model.as_deref().map(target_of).transpose()?;
    if let (Some(target), Some(_)) = (&target, &args.model) {
        return Err(Refusal::new(
            Code::Usage,
            format!("the model is named twice: --model {target} and the model flag beside it"),
        ));
    }
    if agent.recommend {
        return recommend(world, out, &agent, target.as_ref(), &wants, &args).map(Prepared::Done);
    }
    // A start by name judges the room for what it opens beside the session, the model's own
    // image tower among it.
    let wants = match &target {
        Some(target) => wants_of(&wants, &args, target)?,
        None => wants,
    };
    flags::check_files(&args)?;
    if agent.dry_run {
        let Some(target) = &target else {
            return Err(Refusal::new(
                Code::Usage,
                "--dry-run picks a catalog model: name one with --model NAME",
            )
            .offering(&["--recommend", "--json"]));
        };
        return dry_run(world, out, &agent, target, &rest, &wants).map(Prepared::Done);
    }
    if target.is_none() && args.model.is_none() {
        return Err(flags::no_model());
    }
    serve(world, out, args, target.as_ref(), &wants)
}

/// The target `--model` names: a catalog model, never a path.
fn target_of(value: &str) -> Result<Target, Refusal> {
    if Path::new(value).exists() {
        return Err(Refusal::new(
            Code::Usage,
            format!(
                "--model {value} is an existing path: --model takes a catalog model's name, and a \
                 model file is -m {value}"
            ),
        )
        .offering(&["-m", value]));
    }
    Target::parse(value)
        .map_err(|e| Refusal::new(Code::Usage, e.to_string()).offering(&["--recommend", "--json"]))
}

/// The pick of `target` on `machine` under `wants`, asked of `world` row by row, and the cache rows
/// its refusals offer instead.
fn choose(
    world: &mut dyn World,
    target: &Target,
    machine: &Machine,
    wants: &Wants,
) -> Result<(Outcome, Offers), Refusal> {
    struct Ask<'w> {
        world: &'w mut dyn World,
        wants: &'w Wants,
        rooms: Rooms,
        offers: Offers,
        failure: Option<Refusal>,
    }
    impl Asked for Ask<'_> {
        fn listed(&mut self, row: &'static Row) -> Avail {
            match self.world.listed(row) {
                Ok(listed) => listed,
                Err(refusal) => {
                    self.failure.get_or_insert(refusal);
                    Avail::NotInRepo
                }
            }
        }

        fn probe(&mut self, row: &'static Row, room: Room) -> Result<Plan, PlanRefusal> {
            let planned = self.world.plan(row, self.wants, self.rooms.bytes(room));
            // What the refusals offer is what holds in the room now: the machine's room is asked
            // only for the word and the plan.
            if let (Room::Now, Err(refusal)) = (room, &planned) {
                self.offers.note(row, refusal);
            }
            planned
        }
    }
    let rooms = machine.rooms(wants)?;
    let mut ask = Ask {
        world,
        wants,
        rooms,
        offers: Offers::default(),
        failure: None,
    };
    let outcome = pick::pick(target, machine.cache_free, rooms, &mut ask);
    match ask.failure {
        Some(refusal) => Err(refusal),
        None => Ok((outcome, ask.offers)),
    }
}

/// The models of `entries` on stdout: the JSON contract's one document (`start` the argument list
/// a dry run's start would run), or lines for a person.
fn print_models(
    out: &mut dyn Out,
    json: bool,
    machine: &Machine,
    entries: &[Value],
    start: Option<Vec<String>>,
) {
    if !json {
        for entry in entries {
            out.stdout(&recommend::model_text(entry));
        }
        return;
    }
    out.stdout(&recommend::document(machine.json(), machine.disk(), entries, start).to_string());
}

/// `--recommend`: the pick of every model (or of the one `--model` names), printed; the exit is 0
/// whether or not a model fits (each entry says).
fn recommend(
    world: &mut dyn World,
    out: &mut dyn Out,
    agent: &Agent,
    named: Option<&Target>,
    wants: &Wants,
    args: &Args,
) -> Result<u8, Refusal> {
    let machine = world.machine()?;
    let targets: Vec<Target> = match named {
        Some(target) => vec![*target],
        None => pick::models()
            .iter()
            .map(|model| Target {
                model,
                variant: None,
            })
            .collect(),
    };
    let mut entries = Vec::new();
    for target in &targets {
        let wants = wants_of(wants, args, target)?;
        let (outcome, _) = choose(world, target, &machine, &wants)?;
        entries.push(pick::model_json(target.model, &outcome));
    }
    print_models(out, agent.json, &machine, &entries, None);
    Ok(0)
}

/// `--dry-run`: the pick of `target` and what the start would run, then stop with nothing
/// fetched, no listener bound and no card opened. A model with no row that holds is its class's
/// refusal after the document is printed.
fn dry_run(
    world: &mut dyn World,
    out: &mut dyn Out,
    agent: &Agent,
    target: &Target,
    flags: &[String],
    wants: &Wants,
) -> Result<u8, Refusal> {
    let machine = world.machine()?;
    let (outcome, offers) = choose(world, target, &machine, wants)?;
    let entry = pick::model_json(target.model, &outcome);
    // A pick the volume cannot take is shown and has no start: a start would refuse it.
    let start = outcome.picked.as_ref().and_then(|picked| {
        recommend::dry_run_start(picked.disk_short, || {
            let mut argv = vec![
                "--model".to_owned(),
                format!("{}:{}", target.model.name, picked.row.variant),
            ];
            argv.extend(flags.iter().cloned());
            argv
        })
    });
    print_models(
        out,
        agent.json,
        &machine,
        std::slice::from_ref(&entry),
        start,
    );
    match &outcome.picked {
        Some(picked) => match disk_refusal(target, picked, &machine) {
            Some(refusal) => Err(refusal),
            None => Ok(0),
        },
        None => Err(no_pick(target, &outcome, &offers)),
    }
}

/// The refusal of a start whose pick the cache's volume cannot take: the pick is made by memory,
/// and the disk is the start's to refuse ([`recommend::disk_refusal`]), in the class `disk-short`.
/// No flag moves the models directory, so it offers no argument list.
fn disk_refusal(target: &Target, picked: &Picked, machine: &Machine) -> Option<Refusal> {
    recommend::disk_refusal(
        &target.to_string(),
        picked.row.variant,
        picked.disk_short,
        machine.cache_free,
        &machine.cache_root,
    )
    .map(|said| Refusal::new(Code::DiskShort, said))
}

/// The refusal of a start whose pick found no row: the class its rejections share, every
/// rejection with its reason, and what would fix it: the cache rows that would hold (`--ctx N`)
/// when the plan said a count, else, for a variant the start named that does not fit, the next
/// smaller one.
fn no_pick(target: &Target, outcome: &Outcome, offers: &Offers) -> Refusal {
    let why = pick::why_none(outcome);
    let (code, what) = match &why {
        Why::NotInRepo => (Code::NoModel, "no row of the model is in its repo"),
        Why::Offline => (
            Code::Network,
            "no listing could be read and no row of the model is cached",
        ),
        Why::NoFit => (
            Code::NoFit,
            "no row of the model fits this Mac's memory as asked",
        ),
        Why::PlanRefused(word) => (
            Code::from_name(word).unwrap_or(Code::NoFit),
            "the plan refuses every row of the model, and the refusal is not a lack of room",
        ),
        Why::NamedOnly => (
            Code::Usage,
            "no row of the model starts on its name alone: each is unverified, so none was planned \
             on this Mac; start one by naming its variant (--model NAME:VARIANT)",
        ),
    };
    // A refusal that is a class of its own (not a lack of room) names each row's cause: the
    // code word alone does not say which count or flag it refused.
    let reasons: Vec<String> = outcome
        .rejected
        .iter()
        .map(|r| {
            let cause = matches!(why, Why::PlanRefused(_))
                .then(|| offers.cause_of(r.row.variant))
                .flatten();
            match cause {
                Some(cause) => format!("{}: {} ({cause})", r.row.variant, r.why),
                None => format!("{}: {}", r.row.variant, r.why),
            }
        })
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
    if why == Why::NamedOnly {
        for rejected in &outcome.rejected {
            let named = format!("{}:{}", target.model.name, rejected.row.variant);
            refusal = refusal.offering(&["--model", &named]);
        }
    }
    // The figures of a lack of room are one refusal's: the row the room came nearest to holding,
    // its need, the room it had and the rows that hold in it.
    let nearest = (code == Code::NoFit)
        .then(|| outcome.nearest_refusal())
        .flatten();
    if let Some(nearest) = nearest {
        refusal = refusal.lacking_nearest(nearest);
    }
    let rows = match code {
        Code::Usage => offers.limit.and_then(|rows| u64::try_from(rows).ok()),
        Code::NoFit => nearest.and_then(|nearest| nearest.ctx_fits),
        _ => None,
    };
    if let Some(rows) = rows {
        refusal = refusal.offering(&["--ctx", &rows.to_string()]);
    } else if code == Code::NoFit
        && let Some(variant) = target.variant
        && let Some(row) = target.model.row(variant)
        && let Some(smaller) = pick::next_smaller(target.model, row)
    {
        let smaller = format!("{}:{}", target.model.name, smaller.variant);
        refusal = refusal.offering(&["--model", &smaller]);
    }
    refusal
}

/// A start that serves: the listener bound before anything is read or fetched, the pick (by
/// name), the fetch, the plan and the load, each with its phase on `/health`.
fn serve(
    world: &mut dyn World,
    out: &mut dyn Out,
    mut args: Args,
    target: Option<&Target>,
    wants: &Wants,
) -> Result<Prepared, Refusal> {
    let listener = match Listener::early((args.host.as_str(), args.port)) {
        Ok(listener) => listener,
        Err(e) => return Err(refuse::of_serve(&ServeError::Io(e))),
    };
    let progress = listener.progress();
    progress.take_shutdown(args.api_keys.clone());
    let url = event::url(listener.local_addr());
    out.event(&Event::Bound { url: &url });
    progress.phase(Phase::Plan);

    let mut machine: Option<Machine> = None;
    let mut next_smaller: Option<String> = None;
    if let Some(target) = target {
        let read = world.machine()?;
        let (outcome, offers) = choose(world, target, &read, wants)?;
        let Some(picked) = &outcome.picked else {
            return Err(no_pick(target, &outcome, &offers));
        };
        if let Some(refusal) = disk_refusal(target, picked, &read) {
            return Err(refusal);
        }
        let entry = pick::model_json(target.model, &outcome);
        let mut fields: Map<String, Value> = pick::pick_fields(picked);
        fields.insert("model".to_owned(), json!(target.model.name));
        fields.insert("rejected".to_owned(), entry["rejected"].clone());
        out.event(&Event::Pick(&fields));
        out.stderr(&format!(
            "{NAME}: pick: {} is --hf {} ({} bytes to download)",
            target.model.name,
            picked.row.hf(),
            picked.download_bytes
        ));
        let repo = RepoRef::parse(&picked.row.hf())
            .map_err(|e| Refusal::new(refuse::hf_code(&e), e.to_string()))?;
        args.model = Some(Source::Hf(repo));
        if args.alias.is_none() {
            args.alias = Some(target.model.name.to_owned());
        }
        next_smaller = pick::next_smaller(target.model, picked.row)
            .map(|row| format!("{}:{}", target.model.name, row.variant));
        machine = Some(read);
    }
    let source = args.model.clone().ok_or_else(flags::no_model)?;

    progress.phase(Phase::Fetch);
    let tally = RefCell::new(Tally::default());
    let model = {
        let mut events = |e: &FetchEvent<'_>| {
            out.stderr(&model_arg::event_line(e));
            if let Some((done, total)) = tally.borrow_mut().on(e) {
                progress.bytes(done, total);
            }
        };
        world.resolve(&source, &mut events)?
    };
    if !model.path.exists() {
        return Err(Refusal::new(
            Code::NoModel,
            format!("{}: no such file or folder", model.path.display()),
        ));
    }

    progress.phase(Phase::Plan);
    let machine = match machine {
        Some(machine) => machine,
        None => world.machine()?,
    };
    // The room the file is judged against and the refusal names is the pick's: the device's less
    // the image tower's bytes.
    let room = machine.rooms(wants)?.now;
    if let Err(unfit) = world.fits(&model.path, wants, room) {
        return Err(with_smaller(
            unfit.refusal_at(room),
            next_smaller.as_deref(),
        ));
    }

    progress.phase(Phase::Load);
    let server = world
        .open(args, &model, listener)
        .map_err(|refusal| with_smaller(refusal, next_smaller.as_deref()))?;
    Ok(Prepared::Serve(Box::new(server.with_place(PLACE))))
}

/// A `no-fit` refusal that offers no argument list offers the next smaller variant of the model
/// the start named, where there is one: the refusal of the fit check and the open's own, which
/// reads the free bytes again, end alike.
fn with_smaller(refusal: Refusal, next_smaller: Option<&str>) -> Refusal {
    match next_smaller {
        Some(smaller) if refusal.code == Code::NoFit && refusal.next.is_empty() => {
            refusal.offering(&["--model", smaller])
        }
        _ => refusal,
    }
}

/// `wants` as a start of `target` asks it: for a catalog model whose folder holds its own image
/// tower ([`pick::Model::opens_folder_tower`]) and a start with no `--mmproj` and no
/// `--no-mmproj`, the bytes that tower takes beside the session at the limits the flags give over
/// its default, so the pick, the plan of each row, the fit check and every refusal judge the room
/// the open will ([`Wants::room_in`]), and a room under the folder's bytes and the tower's is
/// refused before the fetch, not after it. The folder is not on disk at the pick, so the bytes
/// are the Mini's tower's from its fixed shape ([`mini_device_bytes`]).
fn wants_of(wants: &Wants, args: &Args, target: &Target) -> Result<Wants, Refusal> {
    if wants.image.is_some() || args.no_mmproj || !target.model.opens_folder_tower() {
        return Ok(*wants);
    }
    let unsupported = |e: String| Refusal::new(Code::Unsupported, e);
    let limits = args
        .image_bounds
        .over(crate::vision::inkling2v::default_limits())
        .map_err(|e| Refusal::new(Code::Usage, e))?;
    let bytes = crate::vision::inkling2v::seat::mini_device_bytes(limits).map_err(unsupported)?;
    Ok(Wants {
        image: Some(bytes),
        ..*wants
    })
}

/// The bytes the image tower of `--mmproj` takes on the device beside the session, read from the
/// encoder file's header by its projector type (`vision::inkling2v::seat::device_bytes` for an
/// `inkling2v` file, `vision::seat::device_bytes` for every other); `None` without `--mmproj`. A
/// file that is not there is `no-model`, one the seat cannot read `unsupported`, both by name.
fn image_bytes(args: &flags::Args) -> Result<Option<u64>, Refusal> {
    let Some(image) = &args.image else {
        return Ok(None);
    };
    if !image.mmproj.is_file() {
        return Err(Refusal::new(
            Code::NoModel,
            format!("--mmproj {}: no such file", image.mmproj.display()),
        ));
    }
    let unsupported = |e: String| Refusal::new(Code::Unsupported, e);
    let file = gguf::Gguf::open(&image.mmproj)
        .map_err(|e| unsupported(format!("--mmproj {}: {e}", image.mmproj.display())))?;
    let inkling = vision::arch::projector_type(&file)
        .map_err(|e| unsupported(format!("--mmproj {}: {e}", image.mmproj.display())))?
        == vision::arch::inkling2v::PROJECTOR_TYPE;
    drop(file);
    let bytes = if inkling {
        crate::vision::inkling2v::seat::device_bytes(&image.mmproj, image.limits)
    } else {
        crate::vision::seat::device_bytes(&image.mmproj, image.limits)
    };
    bytes.map(Some).map_err(unsupported)
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU16, Ordering};

    use bloomery_placement::placement::devices::DeviceInfo;
    use hf::catalog::Fit;
    use serve::flag::ApiKeys;
    use serve::{FATAL_LINGER, MockEngine, ServerConfig, SlotConfig};

    use super::*;
    use crate::agent::pick::Row;
    use crate::agent::refuse::tests::{Collected, parsed};

    const GB: u64 = 1_000_000_000;

    /// A path that exists on every host the tests run on: the crate's own directory.
    fn here() -> String {
        env!("CARGO_MANIFEST_DIR").to_owned()
    }

    fn card(free: u64) -> DeviceInfo {
        DeviceInfo {
            ordinal: 0,
            name: "Apple M-test".to_owned(),
            total_bytes: free,
            free_bytes: free,
            integrated: true,
            granule_bytes: None,
            compute_capability: None,
            uuid: [0; 16],
            pci_bus: String::new(),
            held_by: None,
        }
    }

    fn machine(free: u64, cache_free: u64) -> Machine {
        Machine {
            cards: vec![card(free)],
            host_room: free,
            cache_root: PathBuf::from("/cache"),
            cache_free,
        }
    }

    /// `GET /health` on `port`: its status and JSON body.
    fn health(port: u16) -> (u16, Value) {
        let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect");
        s.write_all(b"GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n")
            .expect("write");
        let mut raw = String::new();
        s.read_to_string(&mut raw).expect("read");
        let (head, body) = raw.split_once("\r\n\r\n").expect("a head");
        let status = head.split_whitespace().nth(1).and_then(|c| c.parse().ok());
        (
            status.expect("a status line"),
            serde_json::from_str(body).expect("a JSON body"),
        )
    }

    /// A scripted Mac: what the census, the hub and the cache answer, and a record of what the
    /// start asked of it and what `/health` said while it did.
    struct Fake {
        machine: Machine,
        /// What the listing says of a repo; a repo not named is listed at the row's table bytes,
        /// none cached.
        listing: Vec<(&'static str, Avail)>,
        resolve: Result<PathBuf, Refusal>,
        /// How the file the start fetched fails the fit check after the download, if it does.
        fits: Result<(), Unfit>,
        /// The cache rows the file was trained to, and the most that fit the room: what the
        /// header says, which the plan of a row and the fit check of its file both read.
        limit: Option<usize>,
        room_ctx: Option<usize>,
        open: Result<(), Refusal>,
        /// Read `/health` at each stage, on the port the start bound.
        probe: bool,
        /// The port of the start's `bound` event, shared with the sink that hears it.
        bound: Arc<AtomicU16>,
        /// Each call the start made, in order.
        calls: Vec<&'static str>,
        /// `/health`'s body at the calls that ran with the listener up.
        health: Vec<(&'static str, Value)>,
        /// What `open` was handed.
        opened: Option<(Option<String>, Option<Source>)>,
        /// What `fits` was asked: the flags and the free bytes.
        fitted: Option<(Wants, u64)>,
        /// What each plan of a row was asked: its variant and the flags.
        planned: Vec<(&'static str, Wants)>,
        /// The file's family keeps no byte form of its sequence, so the header refuses the cache
        /// flags (the check `fit::of_path` makes of a family's `Takes::cache`).
        no_byte_form: bool,
    }

    impl Fake {
        fn new(free: u64) -> Fake {
            Fake {
                machine: machine(free, 1_000 * GB),
                listing: Vec::new(),
                resolve: Ok(PathBuf::from(here())),
                fits: Ok(()),
                limit: None,
                room_ctx: None,
                open: Ok(()),
                probe: false,
                bound: Arc::default(),
                calls: Vec::new(),
                health: Vec::new(),
                opened: None,
                fitted: None,
                planned: Vec::new(),
                no_byte_form: false,
            }
        }

        /// The cache rows a start under `wants` serves, or why the header refuses them.
        fn judge(&self, wants: &Wants) -> Result<usize, Unfit> {
            if let Some(flags) = wants.cache
                && self.no_byte_form
            {
                return Err(Unfit::Usage(format!(
                    "fake: a file keeps no saved sequence state, which {flags} would hold"
                )));
            }
            let ctx = wants.ctx.unwrap_or(crate::agent::fit::CTX_DEFAULT);
            if let Some(limit) = self.limit
                && ctx > limit
            {
                return Err(crate::plan::past_limit(Path::new("fake"), ctx, limit));
            }
            if let Some(room) = self.room_ctx
                && ctx > room
            {
                return Err(Unfit::NoFit {
                    message: format!("a cache of {ctx} rows does not fit; {room} do"),
                    need: Some(1),
                    largest_ctx: Some(room),
                });
            }
            Ok(ctx)
        }

        fn at(&mut self, stage: &'static str) {
            self.calls.push(stage);
            if self.probe {
                let (_, body) = health(self.bound.load(Ordering::SeqCst));
                self.health.push((stage, body));
            }
        }

        fn phases(&self) -> Vec<(&'static str, String)> {
            self.health
                .iter()
                .map(|(stage, body)| (*stage, body["phase"].as_str().unwrap_or("-").to_owned()))
                .collect()
        }
    }

    impl World for Fake {
        fn machine(&mut self) -> Result<Machine, Refusal> {
            self.calls.push("machine");
            Ok(self.machine.clone())
        }

        fn listed(&mut self, row: &'static Row) -> Result<Avail, Refusal> {
            self.at("listed");
            Ok(self
                .listing
                .iter()
                .find(|(repo, _)| *repo == row.repo)
                .map_or(
                    Avail::Present {
                        download_bytes: row.bytes,
                        held: 0,
                    },
                    |(_, listed)| *listed,
                ))
        }

        fn plan(
            &mut self,
            row: &'static Row,
            wants: &Wants,
            free: u64,
        ) -> Result<Plan, PlanRefusal> {
            self.at("plan");
            self.planned.push((row.variant, *wants));
            if !row.plans_from_header() {
                return crate::agent::pick::estimate(row.bytes, free);
            }
            if row.bytes > free {
                return Err(PlanRefusal {
                    code: "no-fit".to_owned(),
                    need_bytes: Some(row.bytes),
                    ctx_offer: None,
                    cause: String::new(),
                });
            }
            self.judge(wants)
                .map(|ctx| Plan {
                    ctx: Some(ctx as u64),
                    fit: Fit::Planned,
                    need: row.bytes,
                })
                .map_err(|unfit| PlanRefusal::of(&unfit))
        }

        fn resolve(
            &mut self,
            source: &Source,
            events: &mut dyn FnMut(&FetchEvent<'_>),
        ) -> Result<Resolved, Refusal> {
            self.calls.push("resolve");
            events(&FetchEvent::Checkpoint {
                repo: "o/n",
                files: 1,
                bytes: 1000,
            });
            events(&FetchEvent::File {
                file: "m.safetensors",
                bytes: 1000,
                state: hf::fetch::State::Fetch,
                from: 0,
            });
            events(&FetchEvent::Progress {
                file: "m.safetensors",
                have: 400,
                of: 1000,
            });
            if self.probe {
                let (_, body) = health(self.bound.load(Ordering::SeqCst));
                self.health.push(("resolve", body));
            }
            let path = match (&self.resolve, source) {
                (Ok(path), _) => path.clone(),
                (Err(refusal), _) => {
                    return Err(Refusal {
                        code: refusal.code,
                        message: refusal.message.clone(),
                        next: refusal.next.clone(),
                        short: refusal.short,
                    });
                }
            };
            Ok(Resolved { path, repo: None })
        }

        fn fits(&mut self, _path: &Path, wants: &Wants, free: u64) -> Result<Fits, Unfit> {
            self.fitted = Some((*wants, free));
            self.at("fits");
            self.fits.clone()?;
            self.judge(wants).map(|ctx| Fits {
                ctx,
                held_bytes: 1,
                seq_bytes: 1,
                unasked: None,
            })
        }

        fn open(
            &mut self,
            args: Args,
            _model: &Resolved,
            listener: Listener,
        ) -> Result<Server, Refusal> {
            self.at("open");
            self.opened = Some((args.alias.clone(), args.model.clone()));
            if let Err(refusal) = &self.open {
                return Err(Refusal {
                    code: refusal.code,
                    message: refusal.message.clone(),
                    next: refusal.next.clone(),
                    short: refusal.short,
                });
            }
            let config = ServerConfig {
                model_alias: args.alias.unwrap_or_default(),
                model_path: "mock".to_owned(),
                chat_template: "{%- for m in messages %}{{- m.content }}{%- endfor %}".to_owned(),
                chat_preparation: None,
                sampler: None,
                fatal_linger: FATAL_LINGER,
                slot_save_path: None,
                api_keys: ApiKeys::default(),
            };
            Server::bind_listener(
                listener,
                Box::new(MockEngine::new(64)),
                config,
                SlotConfig::default(),
            )
            .map_err(|e| Refusal::new(Code::Refused, e.to_string()))
        }
    }

    fn line(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    /// Runs a start of `argv` on `fake`; the status when it ended before a server, and what it
    /// printed.
    fn start(fake: &mut Fake, argv: &str) -> (Option<u8>, Collected) {
        let mut out = Collected::default();
        fake.bound = Arc::clone(&out.port);
        let prepared = prepare(fake, &mut out, &line(argv), &Env::default());
        match prepared {
            Prepared::Done(status) => (Some(status), out),
            Prepared::Serve(_) => (None, out),
        }
    }

    /// The `event` names of a start's lines, in order.
    fn kinds(out: &Collected) -> Vec<String> {
        parsed(out)
            .iter()
            .map(|e| e["event"].as_str().unwrap_or("-").to_owned())
            .collect()
    }

    /// The JSON document a `--json` run printed on stdout.
    fn document(out: &Collected) -> Value {
        assert_eq!(out.stdout.len(), 1, "{:?}", out.stdout);
        serde_json::from_str(&out.stdout[0]).expect("a JSON document")
    }

    /// A start by name runs in the contract's order, with `/health` telling each phase: the
    /// listener is up before the listing is read (`bound`, then `pick`), the listing and the
    /// plan are the `plan` phase, the download the `fetch` phase with its bytes, the fit check
    /// `plan` again and the open `load`; the server it hands over listens on that same socket.
    /// Mutant: a start that binds after the fetch, or never moves the phase.
    #[test]
    fn a_start_by_name_runs_bound_pick_fetch_plan_load() {
        let mut fake = Fake::new(64 * GB);
        fake.probe = true;
        let (done, out) = start(&mut fake, "--model qwen3-coder --port 0");
        assert_eq!(done, None, "{:?}", out.stderr);
        assert_eq!(kinds(&out), ["bound", "pick"]);
        let events = parsed(&out);
        let port = out.port.load(Ordering::SeqCst);
        assert_ne!(port, 0);
        assert_eq!(events[0]["url"], format!("http://127.0.0.1:{port}"));
        assert_eq!(events[0]["phase"], "loading");
        let pick = &events[1];
        assert_eq!(pick["model"], "qwen3-coder-30b-a3b-instruct");
        assert_eq!(pick["variant"], "mlx-4bit");
        assert_eq!(
            pick["source"],
            "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit"
        );
        assert_eq!(pick["download"], 17_197_118_924_u64);
        assert_eq!(pick["cached"], false);
        assert_eq!(pick["place"], "unified");
        assert_eq!(pick["fit"], "planned");
        assert_eq!(pick["ctx"], 32768);
        assert_eq!(pick["rejected"], json!([]));
        let phases = fake.phases();
        assert_eq!(
            phases,
            [
                ("listed", "plan".to_owned()),
                ("plan", "plan".to_owned()),
                ("resolve", "fetch".to_owned()),
                ("fits", "plan".to_owned()),
                ("open", "load".to_owned()),
            ]
        );
        let fetching = &fake.health[2].1;
        assert_eq!(fetching["status"], "loading");
        assert_eq!(
            (
                fetching["bytes_done"].clone(),
                fetching["bytes_total"].clone()
            ),
            (400.into(), 1000.into())
        );
        let opened = fake.opened.take().expect("the open ran");
        assert_eq!(opened.0.as_deref(), Some("qwen3-coder-30b-a3b-instruct"));
        let Some(Source::Hf(repo)) = opened.1 else {
            panic!("the open gets the picked repo");
        };
        assert_eq!(repo.repo, "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit");
    }

    /// The server a start hands over answers on the socket the start bound first, and an alias
    /// the start was given stays: the catalog's name is only the default.
    #[test]
    fn the_server_listens_where_the_start_bound_and_an_alias_stays() {
        let mut fake = Fake::new(64 * GB);
        let mut out = Collected::default();
        let argv = line("--model lfm3-1.7b --alias mine --port 0");
        let Prepared::Serve(server) = prepare(&mut fake, &mut out, &argv, &Env::default()) else {
            panic!("the start refused: {:?}", out.stderr);
        };
        assert_eq!(
            fake.opened.as_ref().and_then(|(a, _)| a.as_deref()),
            Some("mine")
        );
        let addr = server.spawn().expect("serving");
        let port = out.port.load(Ordering::SeqCst);
        assert_ne!(port, 0);
        assert_eq!(addr.port(), port);
        assert_eq!(health(port).0, 200);
    }

    /// A start by `-m PATH` binds first and fits the file, but picks nothing: no `pick` event,
    /// the alias is the file's own, and the context asked reaches the fit check with the room
    /// the census gave.
    #[test]
    fn a_start_by_path_binds_fits_and_picks_nothing() {
        let mut fake = Fake::new(64 * GB);
        fake.probe = true;
        let (done, out) = start(&mut fake, &format!("-m {} --ctx 4096 --port 0", here()));
        assert_eq!(done, None, "{:?}", out.stderr);
        assert_eq!(kinds(&out), ["bound"]);
        let asked = Wants {
            ctx: Some(4096),
            ..Wants::default()
        };
        assert_eq!(fake.fitted, Some((asked, 64 * GB)));
        assert!(!fake.calls.contains(&"listed"));
        assert_eq!(fake.opened.take().expect("opened").0, None);
    }

    /// A dry run by name prints the pick with its download bytes and the argument list a start
    /// would run, then stops: nothing fetched, no listener bound (a port that is taken does not
    /// stop it), no event line, no card opened. Mutant: a dry run that binds the port or resolves
    /// the model.
    #[test]
    fn a_dry_run_prints_the_pick_and_runs_nothing() {
        let held = TcpListener::bind(("127.0.0.1", 0)).expect("a port");
        let port = held.local_addr().expect("an address").port();
        let mut fake = Fake::new(64 * GB);
        let (done, out) = start(
            &mut fake,
            &format!("--model qwen3-coder --dry-run --json --port {port}"),
        );
        assert_eq!(done, Some(0));
        assert!(out.events.is_empty(), "{:?}", out.events);
        assert_eq!(out.port.load(Ordering::SeqCst), 0);
        assert!(!fake.calls.contains(&"resolve") && !fake.calls.contains(&"open"));
        let doc = document(&out);
        assert_eq!(doc["schema"], "bloomery.recommend/2");
        assert_eq!(doc["models"].as_array().map(Vec::len), Some(1));
        let pick = &doc["models"][0]["pick"];
        assert_eq!(pick["variant"], "mlx-4bit");
        assert_eq!(pick["download"], 17_197_118_924_u64);
        assert_eq!(
            doc["start"],
            json!([
                "--model",
                "qwen3-coder-30b-a3b-instruct:mlx-4bit",
                "--port",
                port.to_string()
            ])
        );
    }

    /// Inkling 2 Mini is a model of the table: its name and its seat word each ask the one folder
    /// row, and `--dry-run` and `--recommend` answer from the table alone, with nothing resolved,
    /// opened or downloaded. Its plan reads tensor data, so a cache that lacks the folder decides
    /// it from its bytes (`fit` `estimate`, no `ctx`). Mutant: a row of another repo or size, or a
    /// name the table does not answer to.
    #[test]
    fn the_inkling_name_answers_a_dry_run_and_a_recommend_without_loading() {
        for name in ["inkling-2-mini", "inkling2", "Inkling-2-Mini"] {
            let mut fake = Fake::new(64 * GB);
            let (done, out) = start(&mut fake, &format!("--model {name} --dry-run --json"));
            assert_eq!(done, Some(0), "{name}: {:?}", out.stderr);
            assert!(out.events.is_empty(), "{name}: {:?}", out.events);
            assert!(
                !fake.calls.contains(&"resolve") && !fake.calls.contains(&"open"),
                "{name}: {:?}",
                fake.calls
            );
            let doc = document(&out);
            let model = &doc["models"][0];
            assert_eq!(model["name"], "inkling-2-mini", "{name}");
            let pick = &model["pick"];
            assert_eq!(pick["variant"], "mlx-4bit", "{name}");
            assert_eq!(
                pick["source"], "mlx-community/Inkling-2-Mini-4bit",
                "{name}"
            );
            assert_eq!(pick["download"], 17_334_682_159_u64, "{name}");
            assert_eq!(pick["fit"], "estimate", "{name}");
            assert_eq!(pick["ctx"], Value::Null, "{name}");
            assert_eq!(
                doc["start"],
                json!(["--model", "inkling-2-mini:mlx-4bit"]),
                "{name}"
            );
        }
        let mut fake = Fake::new(64 * GB);
        let (done, out) = start(&mut fake, "--recommend --json --model inkling-2-mini");
        assert_eq!(done, Some(0), "{:?}", out.stderr);
        assert!(
            !fake.calls.contains(&"resolve") && !fake.calls.contains(&"open"),
            "{:?}",
            fake.calls
        );
        let models = document(&out)["models"].clone();
        assert_eq!(models.as_array().map(Vec::len), Some(1));
        assert_eq!(models[0]["pick"]["fit"], "estimate");
    }

    /// A start by the Inkling name takes the folder on its bytes, downloads it, and the start's
    /// own fit check of the downloaded folder is the plan: the order is the other models' (`bound`,
    /// `pick`, fetch, fit check, open), and the pick says `estimate` where the others say
    /// `planned`. A Mac whose free bytes are under the folder's refuses it by its bytes before any
    /// download. Mutant: a pick that plans the folder from a header-only copy.
    #[test]
    fn an_inkling_start_is_judged_on_its_bytes_and_planned_after_the_download() {
        let mut fake = Fake::new(64 * GB);
        let (done, out) = start(&mut fake, "--model inkling-2-mini --port 0");
        assert_eq!(done, None, "{:?}", out.stderr);
        assert_eq!(kinds(&out), ["bound", "pick"]);
        let pick = &parsed(&out)[1];
        assert_eq!(pick["model"], "inkling-2-mini");
        assert_eq!(pick["fit"], "estimate");
        assert_eq!(pick["ctx"], Value::Null);
        assert_eq!(
            fake.calls
                .iter()
                .copied()
                .filter(|call| ["listed", "plan", "resolve", "fits", "open"].contains(call))
                .collect::<Vec<_>>(),
            ["listed", "plan", "resolve", "fits", "open"]
        );
        let mut tight = Fake::new(17 * GB);
        let (done, out) = start(&mut tight, "--model inkling-2-mini --dry-run --json");
        assert_eq!(done, Some(80), "{:?}", out.stderr);
        assert!(!tight.calls.contains(&"resolve"), "{:?}", tight.calls);
    }

    /// A start by the Inkling name opens the model folder's own image tower beside the session, so
    /// the pick asks the tower's bytes of the room as a `--mmproj` start does: a Mac whose free
    /// bytes are one under the folder's and the tower's is refused (`no-fit`, 80) at the dry run
    /// and at a start, before anything is fetched; at exactly their sum it picks. `--no-mmproj`
    /// asks no tower, a smaller `--image-max-tokens` a smaller one (the tower's bytes follow its
    /// limits), and a recommend over every model gives the Inkling row the tower and no other row
    /// any. Mutant: the tower left out of the wants (a room between the folder and the folder with
    /// the tower passes the dry run and is refused after the 17 GB fetch).
    #[test]
    fn an_inkling_start_asks_its_folder_tower_of_the_room_before_the_fetch() {
        let target = Target::parse("inkling-2-mini").expect("a model");
        let need = target.model.rows[0].bytes;
        let tower = crate::vision::inkling2v::seat::mini_device_bytes(
            crate::vision::inkling2v::default_limits(),
        )
        .expect("the Mini's tower");
        assert_eq!(tower, 929_847_552, "the figure the review derived");
        let tight = need + tower - 1;
        for mode in ["--dry-run --json", "--port 0"] {
            let mut fake = Fake::new(tight);
            let (done, out) = start(&mut fake, &format!("--model inkling-2-mini {mode}"));
            assert_eq!(done, Some(80), "{mode}: {:?}", out.stderr);
            assert!(!fake.calls.contains(&"resolve"), "{mode}: {:?}", fake.calls);
            assert!(
                fake.planned.iter().all(|(_, w)| w.image == Some(tower)),
                "{mode}: {:?}",
                fake.planned
            );
        }
        let mut exact = Fake::new(need + tower);
        let (done, out) = start(&mut exact, "--model inkling-2-mini --dry-run --json");
        assert_eq!(done, Some(0), "{:?}", out.stderr);
        assert_eq!(document(&out)["models"][0]["pick"]["variant"], "mlx-4bit");
        // No tower: the folder's own bytes are the whole ask.
        let mut text = Fake::new(tight);
        let (done, out) = start(
            &mut text,
            "--model inkling-2-mini --no-mmproj --dry-run --json",
        );
        assert_eq!(done, Some(0), "{:?}", out.stderr);
        assert!(text.planned.iter().all(|(_, w)| w.image.is_none()));
        // The limits move the tower's bytes: at 256 tokens it is smaller than at 1,024.
        let mut small = Fake::new(tight);
        let (done, out) = start(
            &mut small,
            "--model inkling-2-mini --image-max-tokens 256 --dry-run --json",
        );
        assert_eq!(done, Some(0), "{:?}", out.stderr);
        let at_256 = small.planned[0].1.image.expect("a tower");
        assert!(at_256 < tower, "{at_256} against {tower}");
        assert_eq!(small.planned[0].1.bounds, Some("--image-max-tokens"));
        // Every model of a recommend: the Inkling row is planned with the tower, no other row is.
        let mut all = Fake::new(64 * GB);
        let (done, out) = start(&mut all, "--recommend --json");
        assert_eq!(done, Some(0), "{:?}", out.stderr);
        assert!(all.planned.iter().any(|(_, w)| w.image == Some(tower)));
        assert!(
            all.planned
                .iter()
                .all(|(_, w)| w.image.is_none() || w.image == Some(tower))
        );
        let mut other = Fake::new(64 * GB);
        let (done, out) = start(&mut other, "--recommend --json --model qwen3-coder");
        assert_eq!(done, Some(0), "{:?}", out.stderr);
        assert!(other.planned.iter().all(|(_, w)| w.image.is_none()));
    }

    /// A dry run is of a catalog model: with no name it is a usage refusal that points at
    /// `--recommend --json`.
    #[test]
    fn a_dry_run_without_a_name_is_a_usage_refusal() {
        let mut fake = Fake::new(64 * GB);
        let (done, out) = start(&mut fake, "--dry-run --json");
        assert_eq!(done, Some(64));
        let error = &parsed(&out)[0];
        assert_eq!(error["event"], "error");
        assert_eq!(error["code"], "usage");
        assert_eq!(error["next"], json!([["--recommend", "--json"]]));
        assert!(fake.calls.is_empty(), "{:?}", fake.calls);
    }

    /// `--recommend --json` is one document of the contract's shape: the machine with its cards
    /// and the cache, and every model of the table with its pick or `null` and every other row
    /// with its one word. A model whose only rows are unverified has no pick by name.
    #[test]
    fn recommend_is_the_contracts_document_over_every_model() {
        let mut fake = Fake::new(64 * GB);
        let (done, out) = start(&mut fake, "--recommend --json");
        assert_eq!(done, Some(0));
        assert!(out.events.is_empty());
        let doc = document(&out);
        assert_eq!(doc["schema"], "bloomery.recommend/2");
        // The models volume stands beside the machine, as the cache the machine object names.
        assert_eq!(doc["disk"], json!({"free": 1_000 * GB, "volume": "/cache"}));
        let machine = &doc["machine"];
        assert_eq!(machine["class"], "apple");
        assert_eq!(machine["build"]["backend"], "metal");
        assert_eq!(machine["cards"][0]["integrated"], true);
        assert_eq!(machine["cards"][0]["free"], 64 * GB);
        assert_eq!(machine["cache"]["dir"], "/cache");
        assert_eq!(machine["cache"]["free"], 1_000 * GB);
        assert_eq!(machine["host"]["room"], 64 * GB);
        let models = doc["models"].as_array().expect("models");
        assert_eq!(models.len(), pick::models().len());
        let by_name = |name: &str| {
            models
                .iter()
                .find(|m| m["name"] == name)
                .unwrap_or_else(|| panic!("{name} is listed"))
        };
        let qwen = by_name("qwen3.6-35b-a3b");
        assert_eq!(qwen["seat"], "metal");
        assert_eq!(qwen["pick"]["variant"], "mlx-4bit");
        assert_eq!(
            qwen["rejected"],
            json!([
                {"variant": "Q4_K_M", "why": "unverified"},
                {"variant": "UD-Q4_K_XL", "why": "unverified"},
            ])
        );
        let ornith = by_name("ornith-1.5-35b-a3b");
        assert!(ornith["pick"].is_null(), "{ornith}");
        assert_eq!(
            ornith["rejected"],
            json!([{"variant": "Q4_K_M", "why": "unverified"}])
        );
        for model in models {
            let keys: Vec<&String> = model.as_object().expect("an object").keys().collect();
            assert_eq!(
                keys,
                ["name", "seat", "pick", "machine_pick", "rejected"],
                "{model}"
            );
            let order: Vec<&str> = pick::models()
                .iter()
                .find(|m| m.name == model["name"])
                .expect("a model of the table")
                .rows
                .iter()
                .map(|r| r.variant)
                .collect();
            hf::catalog::recommend::check_entry(model, &order)
                .expect("the entry keeps its figures");
        }
        // Where the room now is the machine's, the machine's pick is the pick, with nothing short.
        assert_eq!(qwen["machine_pick"]["variant"], "mlx-4bit");
        assert_eq!(qwen["machine_pick"]["short"], 0);
        assert_eq!(qwen["machine_pick"]["room"], 64 * GB);
        assert_eq!(qwen["pick"]["need"], qwen["machine_pick"]["need"]);
    }

    /// The fit is judged by this Mac's memory: a set equal to the free bytes holds and one byte
    /// less room rejects it as `plan:no-fit`, in the same document; without `--json` a person
    /// gets lines. The plan is asked the devices' free bytes, not the host room beside them nor
    /// the working set. Mutant: a pick that plans at `host_room` or at the card's total.
    #[test]
    fn recommend_judges_fit_by_this_macs_memory() {
        let bytes = 17_197_087_380_u64;
        let mut fake = Fake::new(bytes);
        fake.machine.host_room = 1;
        fake.machine.cards[0].total_bytes = 100 * bytes;
        let (_, out) = start(&mut fake, "--recommend --json --model qwen3");
        assert_eq!(document(&out)["models"][0]["pick"]["variant"], "mlx-4bit");
        let mut fake = Fake::new(bytes - 1);
        fake.machine.host_room = 100 * bytes;
        fake.machine.cards[0].total_bytes = 100 * bytes;
        let (done, out) = start(&mut fake, "--recommend --json --model qwen3");
        assert_eq!(done, Some(0), "no fit is an answer, not a refusal");
        let entry = &document(&out)["models"][0];
        assert!(entry["pick"].is_null(), "{entry}");
        // It fits the machine (100 times the bytes), and not the room now by one byte.
        assert_eq!(
            entry["rejected"][0],
            json!({"variant": "mlx-4bit", "why": "plan:no-fit-now"})
        );
        assert_eq!(entry["machine_pick"]["variant"], "mlx-4bit");
        assert_eq!(
            (
                &entry["machine_pick"]["need"],
                &entry["machine_pick"]["room"],
                &entry["machine_pick"]["short"]
            ),
            (&json!(bytes), &json!(bytes - 1), &json!(1))
        );
        // The lines a person reads say it too, with the bytes short.
        let mut fake = Fake::new(bytes - 1);
        fake.machine.cards[0].total_bytes = 100 * bytes;
        let (_, text) = start(&mut fake, "--recommend --model qwen3");
        assert_eq!(
            text.stdout[0].lines().next(),
            Some("qwen3-30b-a3b-instruct-2507: nothing fits now")
        );
        assert!(
            text.stdout[0].contains("fits this machine, not now: mlx-4bit")
                && text.stdout[0].contains("1 bytes short of the room now"),
            "{:?}",
            text.stdout
        );
        // A machine that is no larger than the room now holds nothing more: `plan:no-fit`.
        let mut fake = Fake::new(bytes - 1);
        fake.machine.host_room = 100 * bytes;
        let (_, out) = start(&mut fake, "--recommend --json --model qwen3");
        let entry = &document(&out)["models"][0];
        assert_eq!(
            entry["rejected"][0],
            json!({"variant": "mlx-4bit", "why": "plan:no-fit"})
        );
        assert!(entry["machine_pick"].is_null(), "{entry}");
        let (_, text) = start(&mut Fake::new(bytes), "--recommend --model qwen3");
        assert!(
            text.stdout[0].starts_with("qwen3-30b-a3b-instruct-2507: mlx-4bit "),
            "{:?}",
            text.stdout
        );
    }

    /// The flags the CUDA server takes and this one cannot honour are a usage refusal by name,
    /// before the port is bound and whatever mode they come with: status 64 and one `error` event
    /// with `next` offering `--help`. Mutant: a parser that skips the flag and its value.
    #[test]
    fn the_refused_flags_end_as_a_usage_error_event() {
        for flag in ["--place a", "-ngl 99"] {
            for mode in [
                "--model lfm3-1.7b",
                "--recommend --json",
                "--dry-run --model lfm3-1.7b",
            ] {
                let mut fake = Fake::new(64 * GB);
                let (done, out) = start(&mut fake, &format!("{mode} {flag}"));
                assert_eq!(done, Some(64), "{mode} {flag}");
                assert_eq!(kinds(&out), ["error"], "{mode} {flag}");
                let error = &parsed(&out)[0];
                assert_eq!(error["exit"], 64);
                assert_eq!(error["code"], "usage");
                let name = flag.split_whitespace().next().expect("a flag");
                assert!(
                    error["message"]
                        .as_str()
                        .is_some_and(|m| m.starts_with(&format!("{name}: "))),
                    "{error}"
                );
                assert_eq!(error["next"], json!([["--help"]]));
                assert!(fake.calls.is_empty(), "{mode} {flag}: {:?}", fake.calls);
            }
        }
    }

    /// `--model` takes a catalog name: an existing path is refused offering `-m PATH`, an unknown
    /// name lists the known ones, and a name beside a model flag is the model named twice.
    #[test]
    fn the_model_flag_takes_a_name_and_refuses_a_path() {
        let mut fake = Fake::new(64 * GB);
        let (done, out) = start(&mut fake, &format!("--model {}", here()));
        assert_eq!(done, Some(64));
        let error = &parsed(&out)[0];
        assert_eq!(error["next"], json!([["-m", here()]]));
        assert!(
            error["message"].as_str().unwrap_or_default().contains("-m"),
            "{error}"
        );
        let (done, out) = start(&mut fake, "--model nope");
        assert_eq!(done, Some(64));
        let error = &parsed(&out)[0];
        assert!(
            error["message"]
                .as_str()
                .unwrap_or_default()
                .contains("qwen3.6-35b-a3b")
        );
        assert_eq!(error["next"], json!([["--recommend", "--json"]]));
        let (done, out) = start(&mut fake, &format!("--model lfm3-1.7b -m {}", here()));
        assert_eq!(done, Some(64));
        assert!(
            parsed(&out)[0]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("named twice"),
            "{:?}",
            out.events
        );
        assert!(fake.calls.is_empty(), "{:?}", fake.calls);
    }

    /// A bare start and `--help` print the lead, the usage and the models on stdout and exit 0;
    /// `--version` prints the build. No event line, nothing read or bound.
    #[test]
    fn a_bare_start_prints_the_usage_and_exits_zero() {
        for argv in ["", "--help", "-h", "--port 0 --help"] {
            let mut fake = Fake::new(64 * GB);
            let (done, out) = start(&mut fake, argv);
            assert_eq!(done, Some(0), "{argv:?}");
            assert!(out.events.is_empty());
            assert!(
                out.stdout[0].contains("--recommend --json"),
                "{:?}",
                out.stdout
            );
            assert!(out.stdout[1].starts_with("usage: bloomery-serve-metal"));
            assert!(out.stdout[2].contains("qwen3.6-35b-a3b"));
            assert!(fake.calls.is_empty());
        }
        let (done, out) = start(&mut Fake::new(GB), "--version");
        assert_eq!(done, Some(0));
        // The release `/props` states, never this crate's package version (0.4.5 printed 0.1.0).
        assert_eq!(
            out.stdout[0],
            format!("bloomery-serve-metal {} (commit {COMMIT})", release()),
        );
        assert!(serve::VERSION.starts_with(&format!("{} (", release())));
        assert_ne!(release(), env!("CARGO_PKG_VERSION"));
    }

    /// `--support` prints the support table and `--support --json` its JSON, before any flag of the
    /// server's is read and with no call on the world: no census, no model, no download.
    #[test]
    fn support_prints_the_table_and_reads_no_model() {
        let mut fake = Fake::new(GB);
        let (done, out) = start(&mut fake, "--support -m /nowhere.gguf --ctx abc");
        assert_eq!(done, Some(0));
        assert!(
            out.stdout[0].starts_with("bloomery support table"),
            "{:?}",
            out.stdout
        );
        assert!(
            out.stdout[0].contains("\ninkling2           metal "),
            "{:?}",
            out.stdout
        );
        let (done, out) = start(&mut fake, "--support --json");
        assert_eq!(done, Some(0));
        assert!(
            out.stdout[0].starts_with("{\"owners\":[") && out.stdout[0].ends_with("]}"),
            "{:?}",
            out.stdout
        );
        assert!(fake.calls.is_empty(), "{:?}", fake.calls);
    }

    /// A taken port is found before anything is read or picked: status 83, one `error` event
    /// offering `--port 0`, no `bound` and no `pick`.
    #[test]
    fn a_taken_port_ends_before_the_pick() {
        let held = TcpListener::bind(("127.0.0.1", 0)).expect("a port");
        let port = held.local_addr().expect("an address").port();
        let mut fake = Fake::new(64 * GB);
        let (done, out) = start(&mut fake, &format!("--model lfm3-1.7b --port {port}"));
        assert_eq!(done, Some(83));
        assert_eq!(kinds(&out), ["error"]);
        let error = &parsed(&out)[0];
        assert_eq!(error["code"], "port-in-use");
        assert_eq!(error["next"], json!([["--port", "0"]]));
        assert!(fake.calls.is_empty(), "{:?}", fake.calls);
    }

    /// A pick with no row ends in the class its rejections share, after `bound` for a start and
    /// after the document for a dry run; a named variant that does not fit offers the next smaller
    /// one, and a model with only unverified rows offers each by name. Mutant: every class the
    /// unnamed 1.
    #[test]
    fn a_pick_with_no_row_ends_in_its_class() {
        struct Case {
            argv: &'static str,
            fake: Fake,
            status: u8,
            code: &'static str,
            next: Value,
        }
        let mut cases: Vec<Case> = Vec::new();
        let mut fake = Fake::new(64 * GB);
        fake.listing = vec![("LiquidAI/LFM3-1.7B-MLX-4bit", Avail::NotInRepo)];
        cases.push(Case {
            argv: "--model lfm3-1.7b",
            fake,
            status: 66,
            code: "no-model",
            next: json!([]),
        });
        let mut fake = Fake::new(64 * GB);
        fake.listing = vec![("LiquidAI/LFM3-1.7B-MLX-4bit", Avail::OfflineUncached)];
        cases.push(Case {
            argv: "--model lfm3-1.7b",
            fake,
            status: 74,
            code: "network",
            next: json!([]),
        });
        let mut fake = Fake::new(64 * GB);
        fake.machine.cache_free = 1;
        cases.push(Case {
            argv: "--model lfm3-1.7b",
            fake,
            status: 82,
            code: "disk-short",
            next: json!([]),
        });
        cases.push(Case {
            argv: "--model qwen3.6-35b-a3b",
            fake: Fake::new(8 * GB),
            status: 80,
            code: "no-fit",
            next: json!([]),
        });
        cases.push(Case {
            argv: "--model qwen3.6-35b-a3b:UD-Q4_K_XL",
            fake: Fake::new(21 * GB),
            status: 80,
            code: "no-fit",
            next: json!([["--model", "qwen3.6-35b-a3b:mlx-4bit"]]),
        });
        cases.push(Case {
            argv: "--model ornith-1.5-35b-a3b",
            fake: Fake::new(64 * GB),
            status: 64,
            code: "usage",
            next: json!([["--model", "ornith-1.5-35b-a3b:Q4_K_M"]]),
        });
        for mut case in cases {
            let argv = format!("{} --port 0", case.argv);
            let (done, out) = start(&mut case.fake, &argv);
            assert_eq!(done, Some(case.status), "{argv}: {:?}", out.stderr);
            assert_eq!(kinds(&out), ["bound", "error"], "{argv}");
            let error = &parsed(&out)[1];
            assert_eq!(error["code"], case.code, "{argv}");
            assert_eq!(error["exit"], case.status, "{argv}");
            assert_eq!(error["next"], case.next, "{argv}");
            assert!(!case.fake.calls.contains(&"resolve"), "{argv}");
        }
        let mut fake = Fake::new(8 * GB);
        let (done, out) = start(&mut fake, "--model qwen3.6-35b-a3b --dry-run --json");
        assert_eq!(done, Some(80));
        assert_eq!(kinds(&out), ["error"]);
        assert!(document(&out)["models"][0]["pick"].is_null());
        // The machine is no larger than the room now: no machine pick, the word is `plan:no-fit`,
        // and the refusal says the plan's bytes, the room and the shortage.
        assert!(document(&out)["models"][0]["machine_pick"].is_null());
        assert_eq!(
            document(&out)["models"][0]["rejected"][0]["why"],
            "plan:no-fit"
        );
        let error = &parsed(&out)[0];
        let need = 20_429_169_263_u64;
        assert_eq!(
            (&error["need"], &error["room"], &error["short"]),
            (&json!(need), &json!(8 * GB), &json!(need - 8 * GB))
        );
        assert!(error.get("ctx_fits").is_none(), "{error}");
        // The same model on a machine that holds it while other things hold the room now:
        // `plan:no-fit-now` in the document the dry run prints, and the same bytes in the refusal.
        let mut fake = Fake::new(8 * GB);
        fake.machine.cards[0].total_bytes = 64 * GB;
        let (done, out) = start(&mut fake, "--model qwen3.6-35b-a3b --dry-run --json");
        assert_eq!(done, Some(80));
        let entry = &document(&out)["models"][0];
        assert_eq!(entry["rejected"][0]["why"], "plan:no-fit-now");
        assert_eq!(entry["machine_pick"]["variant"], "mlx-4bit");
        assert_eq!(entry["machine_pick"]["short"], need - 8 * GB);
        assert_eq!(parsed(&out)[0]["short"], need - 8 * GB);
    }

    /// Memory and disk are two verdicts. A file the volume cannot take is picked by memory, and
    /// the pick and the machine's pick say the bytes the volume lacks; a dry run shows the pick
    /// with no `start` and ends 82 `disk-short`, and a start ends the same before a listener
    /// serves or a file is fetched. A volume with the bytes, and a file already cached in a volume
    /// with none, lack nothing. Mutant: the row refused before its plan (`disk-short` in `rejected`
    /// and no machine pick).
    #[test]
    fn a_pick_the_volume_cannot_take_is_shown_and_a_start_refuses_it() {
        let bytes = 17_197_118_924_u64;
        let lacking = bytes - 5 * GB;
        let mut fake = Fake::new(64 * GB);
        fake.machine.cache_free = 5 * GB;
        let (done, out) = start(&mut fake, "--model qwen3-coder --dry-run --json");
        assert_eq!(done, Some(82));
        assert_eq!(kinds(&out), ["error"]);
        let doc = document(&out);
        let entry = &doc["models"][0];
        assert_eq!(entry["pick"]["variant"], "mlx-4bit");
        assert_eq!(entry["pick"]["disk_short"], lacking);
        assert_eq!(entry["machine_pick"]["disk_short"], lacking);
        assert_eq!(entry["pick"]["short"], 0);
        assert!(
            entry["rejected"].as_array().is_some_and(Vec::is_empty),
            "{entry}"
        );
        assert!(doc.get("start").is_none(), "{doc}");
        assert_eq!(doc["disk"], json!({"free": 5 * GB, "volume": "/cache"}));
        let error = &parsed(&out)[0];
        assert_eq!(
            (&error["code"], &error["exit"]),
            (&json!("disk-short"), &json!(82))
        );
        let message = error["message"].as_str().expect("a message");
        assert!(
            message.contains("/cache") && message.contains(&format!("{lacking} bytes short")),
            "{message}"
        );
        // A start ends the same before the fetch, the plan or a card.
        let mut fake = Fake::new(64 * GB);
        fake.machine.cache_free = 5 * GB;
        let (done, out) = start(&mut fake, "--model qwen3-coder");
        assert_eq!(done, Some(82));
        assert_eq!(
            parsed(&out).last().map(|e| e["code"].clone()),
            Some(json!("disk-short"))
        );
        assert!(
            !kinds(&out).contains(&"pick".to_owned()),
            "{:?}",
            kinds(&out)
        );
        assert!(!fake.calls.contains(&"resolve") && !fake.calls.contains(&"open"));
        // The room now is short too: no pick, a machine pick that says both lacks.
        let mut fake = Fake::new(8 * GB);
        fake.machine.cards[0].total_bytes = 64 * GB;
        fake.machine.cache_free = 5 * GB;
        let (_, out) = start(&mut fake, "--recommend --json --model qwen3-coder");
        let entry = &document(&out)["models"][0];
        assert!(entry["pick"].is_null(), "{entry}");
        assert_eq!(entry["machine_pick"]["disk_short"], lacking);
        assert_eq!(entry["rejected"][0]["why"], "plan:no-fit-now");
        let text = start(&mut Fake::new(64 * GB), "--recommend --model qwen3-coder").1;
        assert!(
            !text.stdout[0].contains("models volume"),
            "{:?}",
            text.stdout
        );
        let mut fake = Fake::new(64 * GB);
        fake.machine.cache_free = 5 * GB;
        let (_, text) = start(&mut fake, "--recommend --model qwen3-coder");
        assert!(
            text.stdout[0].contains(&format!("the models volume is {lacking} bytes short")),
            "{:?}",
            text.stdout
        );
        // The volume holds the download, or the file is cached: nothing lacks, and a start serves.
        for (cache_free, listing) in [
            (bytes, None),
            (
                0,
                Some(Avail::Present {
                    download_bytes: 0,
                    held: 0,
                }),
            ),
        ] {
            let mut fake = Fake::new(64 * GB);
            fake.machine.cache_free = cache_free;
            if let Some(listed) = listing {
                fake.listing = vec![("mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit", listed)];
            }
            let (_, out) = start(&mut fake, "--recommend --json --model qwen3-coder");
            let entry = &document(&out)["models"][0];
            assert!(
                entry["pick"]["disk_short"].is_null(),
                "{cache_free}: {entry}"
            );
            assert!(
                entry["machine_pick"]["disk_short"].is_null(),
                "{cache_free}: {entry}"
            );
        }
    }

    /// The room a plan is judged against with an image tower is one figure: the device's less the
    /// tower's bytes ([`Wants::room_in`]). The pick's `room`, the machine pick's `short` and
    /// `room`, the refusal of a start that finds no row and the refusal of its fit check all read
    /// it. Free 1 GB past the plan and a 2 GB tower: the plan does not start now, so there is no
    /// pick, the machine's pick is short 1 GB of a room of need less 1 GB, and every refusal says
    /// need / room / short the same. Mutant: the room the plan is asked in, or any figure beside
    /// it, the device's free bytes with the tower not taken off.
    #[test]
    fn the_room_beside_an_image_tower_is_one_figure_in_every_verdict() {
        let target = Target::parse("qwen3-coder").expect("a model");
        let need = target.model.rows[0].bytes;
        let tower = 2 * GB;
        let wants = Wants {
            image: Some(tower),
            ..Wants::default()
        };
        let mut fake = Fake::new(need + GB);
        fake.machine.cards[0].total_bytes = need + 10 * GB;
        let machine = fake.machine.clone();
        assert_eq!(
            machine.rooms(&wants).expect("rooms").now,
            need - GB,
            "the room now is the device's less the tower"
        );
        assert_eq!(
            machine.rooms(&wants).expect("rooms").machine,
            need + 10 * GB - tower,
            "the machine's room is the device's total less the tower"
        );
        let (outcome, offers) = choose(&mut fake, &target, &machine, &wants).expect("asked");
        let entry = pick::model_json(target.model, &outcome);
        assert!(entry["pick"].is_null(), "{entry}");
        let wide = &entry["machine_pick"];
        assert_eq!(
            (&wide["need"], &wide["room"], &wide["short"]),
            (&json!(need), &json!(need - GB), &json!(GB)),
            "{entry}"
        );
        assert_eq!(entry["rejected"][0]["why"], "plan:no-fit-now");
        assert_eq!(fake.planned.len(), 2, "the room now and the machine's");
        // The start that finds no row states the figures of the one refusal.
        let refusal = no_pick(&target, &outcome, &offers);
        let short = refusal.short.expect("the figures of the refusal");
        assert_eq!(
            (short.need, short.room, short.short()),
            (need, need - GB, GB)
        );
        // The fit check of a start that picked is judged at the same room, and refuses with it.
        let mut fake = Fake::new(need + tower + GB);
        fake.fits = Err(Unfit::NoFit {
            message: "a shape".to_owned(),
            need: Some(need),
            largest_ctx: None,
        });
        let args = flags::parse(None, &line("--port 0")).expect("flags");
        let mut out = Collected::default();
        let Err(refusal) = serve(&mut fake, &mut out, args, Some(&target), &wants) else {
            panic!("the fit check refuses");
        };
        let judged = need + GB;
        assert_eq!(fake.fitted.map(|(_, room)| room), Some(judged));
        let short = refusal.short.expect("the figures of the refusal");
        assert_eq!((short.need, short.room), (need, judged));
    }

    /// A start that finds no row states one refusal's figures, the one the room came nearest to
    /// holding: its need, the room it had and the rows that hold there, and offers that row's
    /// `--ctx`. With two rows refused, the nearer one's figures are not mixed with the other's
    /// largest offer. Mutant: the least need of one row, the room of the machine and the offer of
    /// another.
    #[test]
    fn a_refusal_of_no_row_says_one_rows_figures() {
        let rejection = |code: &str, need: u64, room: u64, fits: u64| pick::Rejected {
            row: &pick::models()[0].rows[0],
            why: hf::catalog::Reason::Plan {
                code: code.to_owned(),
                need_bytes: Some(need),
                room_bytes: Some(room),
                ctx_fits: Some(fits),
            },
        };
        let target = Target::parse("qwen3-coder").expect("a model");
        let outcome = Outcome {
            picked: None,
            machine_picked: None,
            rejected: vec![
                rejection("no-fit", 30, 10, 4096),
                rejection("no-fit", 40, 38, 512),
            ],
        };
        let refusal = no_pick(&target, &outcome, &Offers::default());
        let short = refusal.short.expect("the figures");
        assert_eq!(
            (short.need, short.room, short.ctx_fits, short.short()),
            (40, 38, Some(512), 2)
        );
        assert_eq!(refusal.next, [["--ctx", "512"]]);
    }

    /// What goes wrong after the pick ends as its class too, each with one `error` event: the hub's
    /// refusal keeps its class, a file that is not there is `no-model`, a file the plan cannot
    /// run is `unsupported`, one the room cannot hold is `no-fit` (offering the next smaller
    /// variant for a start by name), and a refused open the unnamed class. Nothing after the
    /// failing step runs.
    #[test]
    fn a_failure_after_the_pick_ends_as_its_class() {
        // The hub refuses the fetch.
        let mut fake = Fake::new(64 * GB);
        fake.resolve = Err(Refusal::new(Code::Network, "no route"));
        let (done, out) = start(&mut fake, "--model lfm3-1.7b --port 0");
        assert_eq!(done, Some(74));
        assert_eq!(kinds(&out), ["bound", "pick", "error"]);
        assert!(!fake.calls.contains(&"fits") && !fake.calls.contains(&"open"));
        // A path that is not there.
        let mut fake = Fake::new(64 * GB);
        fake.resolve = Ok(PathBuf::from("/no/such/model"));
        let (done, out) = start(&mut fake, "-m /no/such/model --port 0");
        assert_eq!(done, Some(66));
        assert_eq!(parsed(&out)[1]["code"], "no-model");
        assert!(!fake.calls.contains(&"fits"));
        // The plan cannot run the file.
        let mut fake = Fake::new(64 * GB);
        fake.fits = Err(Unfit::Unsupported("a shape".to_owned()));
        let (done, out) = start(&mut fake, &format!("-m {} --port 0", here()));
        assert_eq!(done, Some(65));
        assert_eq!(parsed(&out)[1]["code"], "unsupported");
        assert!(!fake.calls.contains(&"open"));
        // The room cannot hold it: by path no variant is offered, by name the next smaller is.
        let no_fit = Unfit::NoFit {
            message: "it asks more".to_owned(),
            need: Some(1),
            largest_ctx: None,
        };
        let mut fake = Fake::new(64 * GB);
        fake.fits = Err(no_fit.clone());
        let (done, out) = start(&mut fake, &format!("-m {} --port 0", here()));
        assert_eq!(done, Some(80));
        assert_eq!(parsed(&out)[1]["next"], json!([]));
        let mut fake = Fake::new(64 * GB);
        fake.fits = Err(no_fit);
        let (done, out) = start(&mut fake, "--model qwen3.6-35b-a3b:UD-Q4_K_XL --port 0");
        assert_eq!(done, Some(80));
        assert_eq!(
            parsed(&out)[2]["next"],
            json!([["--model", "qwen3.6-35b-a3b:mlx-4bit"]])
        );
        // The open refuses.
        let mut fake = Fake::new(64 * GB);
        fake.open = Err(Refusal::new(Code::Refused, "the session refused"));
        let (done, out) = start(&mut fake, &format!("-m {} --port 0", here()));
        assert_eq!(done, Some(1));
        assert_eq!(parsed(&out)[1]["message"], "the session refused");
        assert_eq!(fake.calls.last(), Some(&"open"));
    }

    /// What `--ctx` can refuse is refused before anything is downloaded, and a dry run and a start
    /// reach one verdict: a count past the file's training is a usage refusal offering the count
    /// it was trained to, a count the room cannot hold is `no-fit` offering the most that holds,
    /// and the start never reaches the fetch. Each is the class of the refusal the start gave
    /// after the download. Mutant: `choose` asks the plan with no flags.
    #[test]
    fn a_dry_run_and_a_start_reach_one_verdict_under_ctx() {
        let cases = [
            (
                Some(262_144),
                None,
                "--ctx 262145",
                64,
                "usage",
                json!([["--ctx", "262144"]]),
            ),
            (
                None,
                Some(65_536),
                "--ctx 200000",
                80,
                "no-fit",
                json!([["--ctx", "65536"]]),
            ),
        ];
        for (limit, room_ctx, flag, status, code, next) in cases {
            let by = |mode: &str| {
                let mut fake = Fake::new(64 * GB);
                fake.limit = limit;
                fake.room_ctx = room_ctx;
                let (done, out) = start(&mut fake, &format!("--model qwen3-coder {mode} {flag}"));
                (done, out, fake)
            };
            let (done, out, _) = by("--dry-run --json");
            assert_eq!(done, Some(status), "{flag}: dry run: {:?}", out.stderr);
            let error = parsed(&out).pop().expect("an error event");
            assert_eq!(
                (error["code"].clone(), error["next"].clone()),
                (code.into(), next.clone())
            );
            assert!(document(&out)["models"][0]["pick"].is_null());

            let (done, out, fake) = by("--port 0");
            assert_eq!(done, Some(status), "{flag}: start: {:?}", out.stderr);
            assert!(!fake.calls.contains(&"resolve"), "{flag}: {:?}", fake.calls);
            let error = parsed(&out).pop().expect("an error event");
            assert_eq!(
                (error["code"].clone(), error["next"].clone()),
                (code.into(), next)
            );
        }
        // Without the flag the same file starts.
        let mut fake = Fake::new(64 * GB);
        fake.limit = Some(262_144);
        fake.room_ctx = Some(65_536);
        let (done, out) = start(&mut fake, "--model qwen3-coder --dry-run --json");
        assert_eq!(done, Some(0), "{:?}", out.stderr);
    }

    /// When the plan refuses every row for a reason that is a class of its own, the message names
    /// each row's cause, not its code word alone: a count past the file's training says the count
    /// it asked and the one the file was trained to, beside `next`'s `--ctx`. A lack of room keeps
    /// its own wording. Mutant: a pick that drops the cause the plan gave.
    #[test]
    fn a_refusal_of_every_row_names_each_rows_cause() {
        let mut fake = Fake::new(64 * GB);
        fake.limit = Some(262_144);
        let (done, out) = start(
            &mut fake,
            "--model qwen3-coder --ctx 100000000 --dry-run --json",
        );
        assert_eq!(done, Some(64), "{:?}", out.stderr);
        let error = parsed(&out).pop().expect("an error event");
        let message = error["message"].as_str().expect("a message");
        assert!(
            message.contains("mlx-4bit: plan:usage (fake: a cache of 100000000 rows; the file was trained to 262144)"),
            "{message}"
        );
        assert_eq!(error["next"], json!([["--ctx", "262144"]]));

        let mut fake = Fake::new(64 * GB);
        fake.room_ctx = Some(65_536);
        let (done, out) = start(
            &mut fake,
            "--model qwen3-coder --ctx 200000 --dry-run --json",
        );
        assert_eq!(done, Some(80), "{:?}", out.stderr);
        let message = parsed(&out).pop().expect("an error event")["message"].to_string();
        assert!(!message.contains("does not fit; 65536 do"), "{message}");
    }

    /// An open that refuses for memory (the free bytes it reads when it opens are under what the
    /// plan judged) ends in the class the fit check gives the same refusal: `no-fit`, offering the
    /// rows that hold, else the next smaller variant of the model the start named, as the
    /// check's own refusal does. Mutant: an open refusal passed on with no `next`.
    #[test]
    fn an_open_that_refuses_for_memory_ends_no_fit_and_offers_the_next_step() {
        let no_fit = || Refusal::new(Code::NoFit, "the load asks 9 bytes; the free bytes are 8");
        let mut fake = Fake::new(64 * GB);
        fake.open = Err(no_fit());
        let (done, out) = start(&mut fake, "--model qwen3.6-35b-a3b:UD-Q4_K_XL --port 0");
        assert_eq!(done, Some(80), "{:?}", out.stderr);
        let error = parsed(&out).pop().expect("an error event");
        assert_eq!(error["code"], "no-fit");
        assert_eq!(
            error["next"],
            json!([["--model", "qwen3.6-35b-a3b:mlx-4bit"]])
        );
        assert_eq!(fake.calls.last(), Some(&"open"));

        let mut fake = Fake::new(64 * GB);
        fake.open = Err(no_fit().offering(&["--ctx", "4096"]));
        let (done, out) = start(&mut fake, "--model qwen3.6-35b-a3b:UD-Q4_K_XL --port 0");
        assert_eq!(done, Some(80), "{:?}", out.stderr);
        assert_eq!(
            parsed(&out).pop().expect("an error")["next"],
            json!([["--ctx", "4096"]])
        );

        let mut fake = Fake::new(64 * GB);
        fake.open = Err(no_fit());
        let (done, out) = start(&mut fake, &format!("-m {} --port 0", here()));
        assert_eq!(done, Some(80), "{:?}", out.stderr);
        assert_eq!(parsed(&out).pop().expect("an error")["next"], json!([]));
    }

    /// The flags that can refuse a start reach the plan of every row and the fit check of the file
    /// alike: the context, `--draft` and the process's `BLOOMERY_METAL_MX8` value. Mutant: a
    /// `fits` called with the default flags.
    #[test]
    fn the_flags_reach_the_plan_and_the_fit_check() {
        let mut fake = Fake::new(64 * GB);
        let mut out = Collected::default();
        let env = Env {
            width: None,
            mx8: Some("rows"),
        };
        let argv = line("--model qwen3-coder --ctx 4096 --draft lookup --parallel 3 --port 0");
        let prepared = prepare(&mut fake, &mut out, &argv, &env);
        assert!(matches!(prepared, Prepared::Serve(_)), "{:?}", out.stderr);
        let wants = Wants {
            ctx: Some(4096),
            draft: Some(crate::agent::flags::Draft::Lookup),
            image: None,
            mx8: Some("rows"),
            cache: None,
            bounds: None,
            parallel: Some(3),
        };
        assert_eq!(fake.planned, [("mlx-4bit", wants)]);
        assert_eq!(fake.fitted, Some((wants, 64 * GB)));
    }

    /// A family that keeps no byte form of its sequence refuses `--cache-ram` and
    /// `--slot-save-path` in the usage class (64) before anything is fetched or loaded: a pick by
    /// name at the plan of its rows (no `resolve`, no `open`), a file by path at the fit check
    /// (no `open`), the flags named in the refusal. A family that keeps one is asked nothing more.
    /// Mutants: the flags not carried into [`Wants`] (the start serves), the refusal left to the
    /// open (a fetch and a load first: `resolve` and `open` appear in the calls).
    #[test]
    fn a_family_with_no_byte_form_refuses_the_cache_flags_before_the_fetch() {
        for (flags, named) in [
            ("--cache-ram 256", "--cache-ram"),
            ("--slot-save-path DIR", "--slot-save-path"),
            (
                "--cache-ram 256 --slot-save-path DIR",
                "--cache-ram and --slot-save-path",
            ),
        ] {
            let flags = flags.replace("DIR", &here());
            let mut fake = Fake::new(64 * GB);
            fake.no_byte_form = true;
            let (done, out) = start(&mut fake, &format!("--model qwen3-coder {flags} --port 0"));
            assert_eq!(done, Some(64), "{flags}: {:?}", out.stderr);
            assert!(
                !fake.calls.contains(&"resolve") && !fake.calls.contains(&"open"),
                "{flags}: the refusal came after the fetch: {:?}",
                fake.calls
            );
            assert!(
                fake.planned.iter().all(|(_, w)| w.cache == Some(named)),
                "{flags}: {:?}",
                fake.planned
            );
            let said = parsed(&out).pop().expect("an error")["message"]
                .as_str()
                .unwrap_or_default()
                .to_owned();
            assert!(
                said.contains(named) && said.contains("no saved sequence state"),
                "{said}"
            );

            let mut fake = Fake::new(64 * GB);
            fake.no_byte_form = true;
            let (done, out) = start(&mut fake, &format!("-m {} {flags} --port 0", here()));
            assert_eq!(done, Some(64), "{flags}: {:?}", out.stderr);
            assert!(
                !fake.calls.contains(&"open"),
                "{flags}: the refusal came at the open: {:?}",
                fake.calls
            );
            assert_eq!(fake.fitted.expect("fitted").0.cache, Some(named));

            // A family that keeps a byte form is refused nothing, and no flag asks nothing.
            let mut fake = Fake::new(64 * GB);
            let (done, out) = start(&mut fake, &format!("-m {} {flags} --port 0", here()));
            assert_eq!(done, None, "{flags}: {:?}", out.stderr);
        }
        let mut fake = Fake::new(64 * GB);
        fake.no_byte_form = true;
        let (done, out) = start(&mut fake, &format!("-m {} --port 0", here()));
        assert_eq!(done, None, "no flag, no refusal: {:?}", out.stderr);
        assert_eq!(fake.fitted.expect("fitted").0.cache, None);
    }

    /// A `--slot-save-path` that is no directory ends a dry run and a start alike at 64 before
    /// anything is read, fetched or loaded. Mutant: the check left to the open.
    #[test]
    fn a_slot_save_directory_that_is_not_one_ends_the_start_before_anything_runs() {
        for mode in ["--dry-run --json", "--port 0"] {
            let mut fake = Fake::new(64 * GB);
            let (done, out) = start(
                &mut fake,
                &format!("--model lfm3-1.7b {mode} --slot-save-path /no/such/directory"),
            );
            assert_eq!(done, Some(64), "{mode}: {:?}", out.stderr);
            assert_eq!(parsed(&out)[0]["code"], "usage", "{mode}");
            assert!(fake.calls.is_empty(), "{mode}: {:?}", fake.calls);
        }
    }

    /// A file a flag names that is not there ends a dry run and a start alike, `no-model`, before
    /// the port is bound or anything is read. Mutant: the check left to the start alone.
    #[test]
    fn a_missing_flag_file_ends_a_dry_run_and_a_start_alike() {
        for flags in [
            "--chat-template-file /no/such/template",
            "--draft mtp --mtp /no/such/sidecar",
        ] {
            for mode in ["--dry-run --json", "--port 0"] {
                let mut fake = Fake::new(64 * GB);
                let (done, out) = start(&mut fake, &format!("--model lfm3-1.7b {mode} {flags}"));
                assert_eq!(done, Some(66), "{mode} {flags}: {:?}", out.stderr);
                assert_eq!(kinds(&out), ["error"], "{mode} {flags}");
                assert_eq!(parsed(&out)[0]["code"], "no-model");
                assert!(fake.calls.is_empty(), "{mode} {flags}: {:?}", fake.calls);
            }
        }
    }
}
