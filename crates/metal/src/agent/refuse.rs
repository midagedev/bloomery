//! How a start ends in a refusal: the class ([`Code`]), the `error` event with its `next`, the
//! stderr lines for people, and the status. The table, the event and its rendering are `serve`'s
//! ([`serve::exit`], [`serve::event`]); this module holds only what the Mac's start adds: the
//! refusal a start carries, the mapping of a hub error to its class, and the sink the lines go to.

use std::fmt;
use std::process::ExitCode;

use hf::HfError;
use hf::catalog::Lacking;
use serve::ServeError;
use serve::event::{self, Event, Short};
use serve::exit::Code;

use super::fit::Unfit;

/// The name stderr lines and refusals are prefixed with.
pub const NAME: &str = "bloomery-serve-metal";

/// A refusal a start names: the code that ends the process, what was refused and why, and the
/// argument lists that fix it, each one runnable as it stands.
#[derive(Debug, PartialEq, Eq)]
pub struct Refusal {
    pub code: Code,
    pub message: String,
    pub next: Vec<Vec<String>>,
    /// The bytes of a refusal for lack of room: what the plan took, the room it had and the
    /// largest context that holds now, when the plan says them.
    pub short: Option<Short>,
}

impl Refusal {
    /// A refusal of class `code` saying `message`.
    pub fn new(code: Code, message: impl Into<String>) -> Refusal {
        Refusal {
            code,
            message: message.into(),
            next: Vec::new(),
            short: None,
        }
    }

    /// The refusal with the bytes of a lack of room: `need` of the plan against `room`, and the
    /// largest context that holds in `room`, when there is one.
    #[must_use]
    pub fn lacking(mut self, need: u64, room: u64, ctx_fits: Option<usize>) -> Refusal {
        self.short = Some(Short {
            need,
            room,
            ctx_fits: ctx_fits.and_then(|rows| u64::try_from(rows).ok()),
        });
        self
    }

    /// The refusal with the bytes of the refusal the room came nearest to holding: its need, the
    /// room it had and the largest context that holds there, as the one refusal says them.
    #[must_use]
    pub fn lacking_nearest(mut self, nearest: Lacking) -> Refusal {
        self.short = Some(Short {
            need: nearest.need,
            room: nearest.room,
            ctx_fits: nearest.ctx_fits,
        });
        self
    }

    /// The refusal with one more argument list that fixes it.
    #[must_use]
    pub fn offering(mut self, argv: &[&str]) -> Refusal {
        self.next
            .push(argv.iter().map(|a| (*a).to_owned()).collect());
        self
    }
}

/// The refusal of a start whose file the plan refused, at `room` bytes of the device's room: the
/// class and words of the plan, `--ctx N` where a count of rows holds, and for a lack of room the
/// plan's bytes, the room, and the largest count that holds ([`Unfit::ctx_offer`]).
impl Unfit {
    #[must_use]
    pub fn refusal_at(&self, room: u64) -> Refusal {
        let refusal = self.refusal();
        match (self, self.need()) {
            (Unfit::NoFit { .. }, Some(need)) => refusal.lacking(need, room, self.ctx_offer()),
            _ => refusal,
        }
    }
}

/// A refusal no class names: a session or a file that failed in words of its own. A start that
/// can name the class says so with [`Refusal::new`].
impl From<String> for Refusal {
    fn from(message: String) -> Refusal {
        Refusal::new(Code::Refused, message)
    }
}

impl From<&str> for Refusal {
    fn from(message: &str) -> Refusal {
        Refusal::new(Code::Refused, message)
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Refusal {}

/// Where a start's lines go: its stdout (the JSON documents and the usage), its stderr (text for
/// people) and its events. [`Terminal`] is the process's; a test collects them.
pub trait Out {
    fn stdout(&mut self, line: &str);
    fn stderr(&mut self, line: &str);
    fn event(&mut self, event: &Event<'_>);
}

/// The process's own stdout, stderr and events ([`event::emit`], which prints once the binary has
/// called [`event::enable`]).
pub struct Terminal;

impl Out for Terminal {
    fn stdout(&mut self, line: &str) {
        println!("{line}");
    }

    fn stderr(&mut self, line: &str) {
        eprintln!("{line}");
    }

    fn event(&mut self, event: &Event<'_>) {
        event::emit(event);
    }
}

/// Ends a start that `refusal` stopped: the stderr lines, the `error` event, and the status the
/// process exits with. A usage refusal with no argument list offers `--help`.
pub fn refuse(out: &mut dyn Out, refusal: &Refusal) -> u8 {
    out.stderr(&format!("{NAME}: {}", refusal.message));
    let mut next = refusal.next.clone();
    if refusal.code == Code::Usage && next.is_empty() {
        next.push(vec!["--help".to_owned()]);
    }
    for argv in &next {
        out.stderr(&format!("{NAME}: next: {NAME} {}", argv.join(" ")));
    }
    let lists: Vec<Vec<&str>> = next
        .iter()
        .map(|list| list.iter().map(String::as_str).collect())
        .collect();
    let lists: Vec<&[&str]> = lists.iter().map(Vec::as_slice).collect();
    out.event(&Event::Error {
        code: refusal.code,
        message: &refusal.message,
        next: &lists,
        short: refusal.short,
    });
    refusal.code.status()
}

/// The refusal a server that ended is: the engine ending the run is the class `engine`, a taken
/// port its own with `--port 0` offered, any other end the unnamed class.
#[must_use]
pub fn of_serve(e: &ServeError) -> Refusal {
    let code = Code::of(e);
    let refusal = Refusal::new(code, e.to_string());
    if code == Code::PortInUse {
        return refusal.offering(&["--port", "0"]);
    }
    refusal
}

/// The status a server that ended after it served leaves with, and its `error` event.
pub fn ended(out: &mut dyn Out, e: &ServeError) -> u8 {
    refuse(out, &of_serve(e))
}

/// The process's exit for `status`.
#[must_use]
pub fn exit_code(status: u8) -> ExitCode {
    ExitCode::from(status)
}

/// The class of a hub refusal. A denied or missing repo is told by the text `hf::fetch` gives the
/// status it read.
#[must_use]
pub fn hf_code(e: &HfError) -> Code {
    match e {
        HfError::Repo(_)
        | HfError::Source(_)
        | HfError::CheckpointQuant { .. }
        | HfError::HubOffline(_)
        | HfError::NoCache => Code::Usage,
        HfError::CheckpointUnsupported { .. } => Code::Unsupported,
        HfError::NoGguf { .. }
        | HfError::NoQuant { .. }
        | HfError::NoMatch { .. }
        | HfError::TwoMatches { .. }
        | HfError::NoFile { .. }
        | HfError::IncompleteSet { .. } => Code::NoModel,
        HfError::Network { .. } | HfError::Offline { .. } => Code::Network,
        HfError::Unavailable { .. } => Code::Retry,
        HfError::Curl { why, .. } if why.contains(hf::fetch::DENIED_HINT) => Code::Denied,
        HfError::Curl { why, .. } if why.contains(hf::fetch::NOT_THERE_HINT) => Code::NoModel,
        HfError::Curl { .. }
        | HfError::Listing { .. }
        | HfError::Path { .. }
        | HfError::TwoDrafts { .. }
        | HfError::Size { .. }
        | HfError::Hash { .. }
        | HfError::Range { .. }
        | HfError::Io { .. } => Code::Refused,
    }
}

/// A hub refusal as a start's: its class and its own words.
#[must_use]
pub fn hf_refusal(e: &HfError) -> Refusal {
    Refusal::new(hf_code(e), e.to_string())
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU16, Ordering};

    use super::*;

    /// A sink that keeps what a start printed.
    #[derive(Default)]
    pub struct Collected {
        pub stdout: Vec<String>,
        pub stderr: Vec<String>,
        /// Each event as its line on stdout, as [`event::render`] writes it.
        pub events: Vec<String>,
        /// The port of the `bound` event, 0 until one is printed; shared, so a scripted world
        /// reads it while the start runs.
        pub port: Arc<AtomicU16>,
    }

    impl Out for Collected {
        fn stdout(&mut self, line: &str) {
            self.stdout.push(line.to_owned());
        }

        fn stderr(&mut self, line: &str) {
            self.stderr.push(line.to_owned());
        }

        fn event(&mut self, event: &Event<'_>) {
            if let Event::Bound { url } = event
                && let Some(port) = url.rsplit(':').next().and_then(|p| p.parse().ok())
            {
                self.port.store(port, Ordering::SeqCst);
            }
            self.events.push(event::render(event));
        }
    }

    /// The event lines parsed.
    pub fn parsed(out: &Collected) -> Vec<serde_json::Value> {
        out.events
            .iter()
            .map(|line| serde_json::from_str(line).expect("an event line is JSON"))
            .collect()
    }

    /// A refusal ends as its class: the status, one `error` event with the code, the hint, the
    /// message and the argument lists, and a usage refusal with none offers `--help`. Mutant: a
    /// `refuse` that returns the unnamed class or drops the lists.
    #[test]
    fn a_refusal_is_its_status_and_one_error_event() {
        let mut out = Collected::default();
        let status = refuse(
            &mut out,
            &Refusal::new(Code::NoFit, "too big").offering(&["--model", "m:v"]),
        );
        assert_eq!(status, 80);
        let events = parsed(&out);
        assert_eq!(events.len(), 1, "{events:?}");
        let e = &events[0];
        assert_eq!(e["schema"], event::SCHEMA);
        assert_eq!(e["event"], "error");
        assert_eq!(
            (e["exit"].clone(), e["code"].clone()),
            (80.into(), "no-fit".into())
        );
        assert_eq!(e["message"], "too big");
        assert_eq!(e["hint"], Code::NoFit.hint());
        assert_eq!(e["next"], serde_json::json!([["--model", "m:v"]]));
        assert_eq!(out.stderr[0], "bloomery-serve-metal: too big");

        let mut usage = Collected::default();
        assert_eq!(refuse(&mut usage, &Refusal::new(Code::Usage, "bad")), 64);
        assert_eq!(parsed(&usage)[0]["next"], serde_json::json!([["--help"]]));
    }

    /// A start the room cannot hold now says what the plan took, the room it had, the shortage
    /// and, where a smaller count of rows holds, the largest: in the `error` event's `need`,
    /// `room`, `short` and `ctx_fits`, as the planner's own byte formula finds them. Over three
    /// rooms, the count named holds and the next one does not, and `next` offers the same count.
    /// Mutant: a `ctx_fits` one row short of the largest, or a `short` of the room.
    #[test]
    fn a_refusal_for_lack_of_room_names_the_largest_count_that_holds() {
        use crate::agent::fit::{Wants, of_path};
        let dir = std::env::temp_dir().join(format!("bloomery-refuse-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch dir");
        let path = dir.join("synthetic.gguf");
        std::fs::write(&path, crate::arch::synthetic_header().0).expect("a file");
        let at = |rows: usize, room: u64| {
            of_path(
                &path,
                &Wants {
                    ctx: Some(rows),
                    ..Wants::default()
                },
                4096,
                room,
            )
        };
        let whole = at(4096, u64::MAX).expect("holds in any room").held_bytes;
        for rooms in [1_000, 2_000, 3_000] {
            let room = at(rooms, u64::MAX).expect("holds").held_bytes;
            assert!(room < whole, "{rooms} rows are fewer bytes than 4096");
            let unfit = at(4096, room).unwrap_err();
            let refusal = unfit.refusal_at(room);
            let short = refusal.short.expect("the plan's bytes");
            assert_eq!((short.need, short.room), (whole, room));
            assert_eq!(short.short(), whole - room);
            let largest = short.ctx_fits.expect("a smaller count holds");
            let rows = usize::try_from(largest).expect("a count");
            assert!(
                rows >= rooms,
                "{rooms} rows hold in this room, so does {rows}"
            );
            assert!(at(rows, room).is_ok(), "{rows} rows hold in {room} bytes");
            assert!(at(rows + 1, room).is_err(), "{} rows do not", rows + 1);
            assert_eq!(refusal.next, [["--ctx".to_owned(), largest.to_string()]]);
            let mut out = Collected::default();
            assert_eq!(refuse(&mut out, &refusal), Code::NoFit.status());
            let event = &parsed(&out)[0];
            assert_eq!(
                (
                    &event["need"],
                    &event["room"],
                    &event["short"],
                    &event["ctx_fits"]
                ),
                (
                    &serde_json::json!(whole),
                    &serde_json::json!(room),
                    &serde_json::json!(whole - room),
                    &serde_json::json!(largest)
                )
            );
        }
        // No count holds where one row does not: the planner offers none and the key is absent.
        let unfit = at(4096, 1).unwrap_err();
        let refusal = unfit.refusal_at(1);
        assert_eq!(refusal.short.expect("bytes").ctx_fits, None);
        assert!(refusal.next.is_empty());
        std::fs::remove_dir_all(dir).expect("cleaned");
    }

    /// A server that ended after it served leaves with its class: the engine is 70 and a taken
    /// port is 83 with `--port 0` offered.
    #[test]
    fn a_server_that_ended_leaves_with_its_class() {
        let mut out = Collected::default();
        let failure = serve::EngineFailure {
            engine: "mock".to_owned(),
            error: "failed".to_owned(),
        };
        assert_eq!(ended(&mut out, &ServeError::Engine(failure)), 70);
        assert_eq!(parsed(&out)[0]["code"], "engine");
        let mut taken = Collected::default();
        let io = std::io::Error::from(std::io::ErrorKind::AddrInUse);
        assert_eq!(ended(&mut taken, &ServeError::Io(io)), 83);
        assert_eq!(
            parsed(&taken)[0]["next"],
            serde_json::json!([["--port", "0"]])
        );
    }

    /// A hub refusal keeps the class the CUDA server gives it: the network, a busy hub, a
    /// denied or missing repo.
    #[test]
    fn a_hub_refusal_keeps_its_class() {
        let net = HfError::Network {
            what: "w".to_owned(),
            why: "y".to_owned(),
        };
        assert_eq!(hf_code(&net), Code::Network);
        let busy = HfError::Unavailable {
            what: "w".to_owned(),
            why: "y".to_owned(),
        };
        assert_eq!(hf_code(&busy), Code::Retry);
        let denied = HfError::Curl {
            what: "w".to_owned(),
            why: format!("HTTP 401: {}", hf::fetch::DENIED_HINT),
        };
        assert_eq!(hf_code(&denied), Code::Denied);
        let missing = HfError::Curl {
            what: "w".to_owned(),
            why: format!("HTTP 404: {}", hf::fetch::NOT_THERE_HINT),
        };
        assert_eq!(hf_code(&missing), Code::NoModel);
        assert_eq!(hf_code(&HfError::NoCache), Code::Usage);
    }
}
