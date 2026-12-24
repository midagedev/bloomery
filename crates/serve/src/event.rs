//! The events of a start, one JSON object a line on stdout, for the agent or supervisor that
//! started the server: `bound` (the listener is up and answers `loading`), `ready` (the first
//! moment requests are served, the line to wait on), `error` (before every non-zero exit),
//! `plan` (where the load puts its weights, tier by tier, once, between `bound` and `ready`), `stopped` (the
//! server ended), `pick` (a start by name's choice, built by the caller), `cache_restored` (a start's load of
//! the cache the last stop kept, before `ready`) and `cache_kept` (a stop's save of it, before `stopped`), and the three of
//! `--recommend --events`: `machine` (first, before any hub request), one `model` a row as it is
//! decided and `done` (last). Every
//! line names [`SCHEMA`], so a reader can refuse a version it does not know. The human-readable
//! lines stay on stderr.
//!
//! The library prints `ready` and `stopped` for the server that runs, so no seat adds code for
//! them, and `stopped` for a start that bound its listener early and that a stop request ends
//! before it serves ([`crate::listener::Listener::early`]); a process that wants them calls
//! [`enable`] first, and a process that does not (a test, another server) prints nothing here.

use std::io::{self, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use serde_json::{Map, Value, json};

use crate::exit::Code;

/// The schema every line names.
pub const SCHEMA: &str = "bloomery.event/1";

static ENABLED: AtomicBool = AtomicBool::new(false);

/// The exit status of the `error` event the process printed, 0 while it printed none: with one it
/// is ending with that refusal. Written with stdout held, and read so by [`emit_last`], so the two
/// agree on which came first.
static REFUSED: AtomicU8 = AtomicU8::new(0);

/// Turns the events on for this process: [`emit`] prints from here on. A binary calls it first
/// thing in `main`.
pub fn enable() {
    ENABLED.store(true, Ordering::SeqCst);
}

/// Whether the process [`enable`]d the events.
pub(crate) fn enabled() -> bool {
    ENABLED.load(Ordering::SeqCst)
}

/// The exit status of the `error` event the process printed, `None` while it printed none.
pub(crate) fn refused() -> Option<u8> {
    Some(REFUSED.load(Ordering::SeqCst)).filter(|&status| status != 0)
}

/// Why a running server stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// The first `SIGINT` or `SIGTERM`: the orderly stop, or the end of a start that did not
    /// serve yet.
    Signal,
    /// A `POST /shutdown`: the orderly stop.
    Shutdown,
    /// The engine failed.
    Engine,
    /// The listener failed.
    Listener,
}

impl Cause {
    /// The word the `stopped` event carries.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Cause::Signal => "signal",
            Cause::Shutdown => "shutdown",
            Cause::Engine => "engine",
            Cause::Listener => "listener",
        }
    }
}

/// One tier of a plan: a place the load puts weights. Every field but `tier` may be absent; an
/// absent field is "not stated", never 0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tier {
    /// `card` (a stage card), `tier-card` (an expert tier's card), `host` or `nvme`.
    pub tier: &'static str,
    /// The card's name as `/props` names it (`GPU0`); on a card tier only.
    pub device: Option<String>,
    /// The weights' bytes the load places on the tier.
    pub bytes: Option<u64>,
    /// The KV cache's bytes on the tier, beside the weights' `bytes`.
    pub kv: Option<u64>,
    /// The routed experts the tier holds.
    pub experts: Option<u64>,
}

/// `tiers` as the JSON array the `plan` event, a planned pick and the plan line carry: each tier's
/// stated fields in the contract's order.
#[must_use]
pub fn tiers_json(tiers: &[Tier]) -> Value {
    Value::Array(
        tiers
            .iter()
            .map(|t| {
                let mut one = Map::new();
                one.insert("tier".to_owned(), json!(t.tier));
                for (key, value) in [
                    ("device", t.device.as_ref().map(|d| json!(d))),
                    ("bytes", t.bytes.map(|b| json!(b))),
                    ("kv", t.kv.map(|b| json!(b))),
                    ("experts", t.experts.map(|n| json!(n))),
                ] {
                    if let Some(value) = value {
                        one.insert(key.to_owned(), value);
                    }
                }
                Value::Object(one)
            })
            .collect(),
    )
}

/// What a refusal for lack of room says in bytes (`bloomery.recommend/2`'s start refusal): the bytes
/// the plan takes of the memory it was short of, that memory's room now, and the largest context
/// at which the same plan holds in that room, when the planner found one. The shortage is
/// [`Short::short`], never a stored figure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Short {
    /// The bytes the plan takes of the memory (weights, context, what the plan reserves).
    pub need: u64,
    /// The memory's room now.
    pub room: u64,
    /// The largest context (in the unit of the flag the refusal's `next` offers) at which the plan
    /// holds in `room`; `None` when no context the engine takes does.
    pub ctx_fits: Option<u64>,
}

impl Short {
    /// `need` less `room`, 0 when the room holds it.
    #[must_use]
    pub fn short(&self) -> u64 {
        self.need.saturating_sub(self.room)
    }
}

/// One event.
pub enum Event<'a> {
    /// A start by name's choice: `fields` are the line's keys after `schema` and `event`.
    Pick(&'a Map<String, Value>),
    /// The listener is up at `url` and answers `loading`.
    Bound {
        /// Where the server listens.
        url: &'a str,
    },
    /// Where the load puts its weights, once, after `bound` and before `ready`.
    Plan {
        /// The placement's word.
        place: &'a str,
        /// The tiers the plan has, each with the fields it states.
        tiers: &'a [Tier],
    },
    /// The server serves requests.
    Ready {
        /// Where the server listens.
        url: &'a str,
        /// The model's name, as `/v1/models` lists it.
        model: &'a str,
        /// The context each slot serves.
        ctx: u64,
        /// The slots served at once.
        slots: u64,
        /// The placement's word, when the seat names one.
        place: Option<&'a str>,
        /// The share of the host set the page cache held when the load's card part was over, in whole
        /// percent; `None` where there is no host set, or the server cannot say.
        host_resident_pct: Option<u64>,
    },
    /// The machine a `--recommend` picks for, the first line of its stream, before any hub
    /// request.
    Machine {
        /// The `machine` object of `--recommend --json`.
        machine: &'a Value,
        /// The `disk` object of `--recommend --json`: the models volume and its free bytes.
        disk: &'a Value,
        /// The `model` lines that follow: one for every catalog row asked.
        models: usize,
    },
    /// One model of a `--recommend` as it is decided: the entry `models[]` of `--recommend
    /// --json` holds for it, unchanged.
    Model(&'a Value),
    /// The last line of a `--recommend` that decided every row.
    Done,
    /// The process exits with `code`'s status after this line; `next` are argument lists to run
    /// instead.
    Error {
        /// The refusal's class.
        code: Code,
        /// What was refused and why.
        message: &'a str,
        /// Argument lists that fix the refusal, each one runnable as it stands.
        next: &'a [&'a [&'a str]],
        /// The bytes of a refusal for lack of room: `need`, `room`, `short` and, when a smaller
        /// context holds now, `ctx_fits`.
        short: Option<Short>,
    },
    /// What a start did with the cache file the last stop kept ([`crate::api::restartcache`]), between `bound`
    /// and `ready`: `fields` are the line's keys after `schema` and `event` (`ok`, then the file's
    /// entries, tokens, bytes and ms, or `why`).
    CacheRestored(&'a Map<String, Value>),
    /// What a stop did with the cache ([`crate::api::restartcache`]), before `stopped`: the same keys.
    CacheKept(&'a Map<String, Value>),
    /// The server ended; `exit` is the status the process leaves with.
    Stopped {
        /// Why it stopped.
        cause: Cause,
        /// The status the process leaves with.
        exit: Code,
    },
}

/// The line of `event`, without its newline.
#[must_use]
pub fn render(event: &Event<'_>) -> String {
    let mut line = Map::new();
    line.insert("schema".to_owned(), json!(SCHEMA));
    let mut put = |key: &str, value: Value| {
        line.insert(key.to_owned(), value);
    };
    match event {
        Event::Pick(fields) => {
            put("event", json!("pick"));
            for (key, value) in fields.iter() {
                put(key, value.clone());
            }
        }
        Event::CacheRestored(fields) => {
            put("event", json!("cache_restored"));
            for (key, value) in fields.iter() {
                put(key, value.clone());
            }
        }
        Event::CacheKept(fields) => {
            put("event", json!("cache_kept"));
            for (key, value) in fields.iter() {
                put(key, value.clone());
            }
        }
        Event::Bound { url } => {
            put("event", json!("bound"));
            put("url", json!(url));
            put("phase", json!("loading"));
        }
        Event::Plan { place, tiers } => {
            put("event", json!("plan"));
            put("place", json!(place));
            put("tiers", tiers_json(tiers));
        }
        Event::Ready {
            url,
            model,
            ctx,
            slots,
            place,
            host_resident_pct,
        } => {
            put("event", json!("ready"));
            put("url", json!(url));
            put("model", json!(model));
            put("ctx", json!(ctx));
            put("slots", json!(slots));
            put("place", json!(place));
            put("host_resident_pct", json!(host_resident_pct));
        }
        Event::Machine {
            machine,
            disk,
            models,
        } => {
            put("event", json!("machine"));
            put("machine", (*machine).clone());
            put("disk", (*disk).clone());
            put("models", json!(models));
        }
        Event::Model(entry) => {
            put("event", json!("model"));
            put("model", (*entry).clone());
        }
        Event::Done => put("event", json!("done")),
        Event::Error {
            code,
            message,
            next,
            short,
        } => {
            put("event", json!("error"));
            put("exit", json!(code.status()));
            put("code", json!(code.name()));
            put("message", json!(message));
            put("hint", json!(code.hint()));
            put("next", json!(next));
            if let Some(s) = short {
                put("need", json!(s.need));
                put("room", json!(s.room));
                put("short", json!(s.short()));
                if let Some(ctx) = s.ctx_fits {
                    put("ctx_fits", json!(ctx));
                }
            }
        }
        Event::Stopped { cause, exit } => {
            put("event", json!("stopped"));
            put("cause", json!(cause.name()));
            put("exit", json!(exit.status()));
        }
    }
    Value::Object(line).to_string()
}

/// Prints `event` as one line on stdout, if the process [`enable`]d the events. A stdout that
/// cannot be written (a reader that went away) is named on stderr and the server goes on.
pub fn emit(event: &Event<'_>) {
    if !enabled() {
        return;
    }
    let line = render(event);
    let mut out = io::stdout().lock();
    if let Event::Error { code, .. } = event {
        REFUSED.store(code.status(), Ordering::SeqCst);
    }
    if let Err(e) = writeln!(out, "{line}").and_then(|()| out.flush()) {
        eprintln!("bloomery-serve: stdout: {e}");
    }
}

/// Writes `line` plus a newline to `out` and flushes it, retrying transient
/// `Interrupted` and `WouldBlock` errors (for a non-blocking stdout pipe whose
/// reader drains shortly after) while giving up at once on a broken pipe or
/// any other error.
fn write_event_line(out: &mut io::StdoutLock<'static>, line: &str) {
    let mut buf = Vec::with_capacity(line.len() + 1);
    buf.extend_from_slice(line.as_bytes());
    buf.push(b'\n');
    let mut written = 0;
    while written < buf.len() {
        match out.write(&buf[written..]) {
            Ok(0) => return,
            Ok(n) => written += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(_) => return,
        }
    }
    loop {
        match out.flush() {
            Ok(()) => return,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(_) => return,
        }
    }
}

/// [`emit`] for the event a process ends on from another thread than the one that prints its
/// events: `event` is printed and stdout comes back held, so an [`emit`] elsewhere waits behind it
/// and the caller ends the process with no line after this one. `None`, with nothing printed, when
/// the process already printed its `error` event: it is ending with that refusal. A non-blocking
/// stdout that is momentarily full is retried until written (bounded by the caller's watchdog); a
/// broken pipe is ignored because the process is ending and its reader went away.
pub(crate) fn emit_last(event: &Event<'_>) -> Option<io::StdoutLock<'static>> {
    let mut out = io::stdout().lock();
    if refused().is_some() {
        return None;
    }
    if enabled() {
        write_event_line(&mut out, &render(event));
    }
    Some(out)
}

/// The URL a client reaches a server bound to `addr` at: an unspecified address (`0.0.0.0`, `::`)
/// is reached through its loopback.
#[must_use]
pub fn url(addr: SocketAddr) -> String {
    let ip = match addr.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(ip) if ip.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        IpAddr::V4(ip) => IpAddr::V4(ip),
        IpAddr::V6(ip) => IpAddr::V6(ip),
    };
    format!("http://{}", SocketAddr::new(ip, addr.port()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(event: &Event<'_>) -> Value {
        serde_json::from_str(&render(event)).expect("a line is JSON")
    }

    /// A `plan` line is the wire the app reads: the place, then each tier with the fields it
    /// states in the contract's order, an unstated field left out and never written as 0.
    #[test]
    fn a_plan_line_states_only_what_a_tier_has() {
        let tiers = [
            Tier {
                tier: "card",
                device: Some("GPU0".to_owned()),
                bytes: Some(17_129_507_840),
                kv: Some(13_416_169_472),
                experts: Some(1536),
            },
            Tier {
                tier: "host",
                device: None,
                bytes: Some(0),
                kv: None,
                experts: None,
            },
        ];
        let line = render(&Event::Plan {
            place: "a",
            tiers: &tiers,
        });
        assert_eq!(
            line,
            r#"{"schema":"bloomery.event/1","event":"plan","place":"a","tiers":[{"tier":"card","device":"GPU0","bytes":17129507840,"kv":13416169472,"experts":1536},{"tier":"host","bytes":0}]}"#
        );
    }

    /// Every line opens with its schema and its event, then its own keys in the order the contract
    /// lists them.
    #[test]
    fn a_line_names_its_schema_and_event_first() {
        let line = render(&Event::Bound {
            url: "http://127.0.0.1:8080",
        });
        assert_eq!(
            line,
            r#"{"schema":"bloomery.event/1","event":"bound","url":"http://127.0.0.1:8080","phase":"loading"}"#
        );
        let line = render(&Event::Ready {
            url: "http://127.0.0.1:8080",
            model: "m",
            ctx: 4096,
            slots: 2,
            place: None,
            host_resident_pct: Some(99),
        });
        assert_eq!(
            line,
            r#"{"schema":"bloomery.event/1","event":"ready","url":"http://127.0.0.1:8080","model":"m","ctx":4096,"slots":2,"place":null,"host_resident_pct":99}"#
        );
        let line = render(&Event::Stopped {
            cause: Cause::Engine,
            exit: Code::Engine,
        });
        assert_eq!(
            line,
            r#"{"schema":"bloomery.event/1","event":"stopped","cause":"engine","exit":70}"#
        );
    }

    /// An `error` carries the code's status, name and hint and the argument lists as given; a
    /// `pick` carries the caller's keys after the two every line has.
    #[test]
    fn error_and_pick_lines_carry_their_fields() {
        let v = parsed(&Event::Error {
            code: Code::PortInUse,
            message: "port 8080 is taken",
            next: &[&["--port", "0"], &["--port", "8081"]],
            short: None,
        });
        assert_eq!(v["exit"], 83, "{v}");
        assert_eq!(v["code"], "port-in-use", "{v}");
        assert_eq!(v["message"], "port 8080 is taken", "{v}");
        assert_eq!(v["hint"], Code::PortInUse.hint(), "{v}");
        assert_eq!(
            v["next"],
            json!([["--port", "0"], ["--port", "8081"]]),
            "{v}"
        );

        let mut fields = Map::new();
        fields.insert("variant".to_owned(), json!("q4_k_m"));
        let v = parsed(&Event::Pick(&fields));
        assert_eq!(v["event"], "pick", "{v}");
        assert_eq!(v["variant"], "q4_k_m", "{v}");
        assert_eq!(v["schema"], SCHEMA, "{v}");
    }

    /// The two cache-keep lines carry the schema, then their name, then the fields the keep stated in
    /// the order it stated them. Mutant: the name written under `pick`'s key, or a field dropped.
    #[test]
    fn the_cache_keep_lines_carry_their_fields() {
        let mut m = Map::new();
        m.insert("ok".to_owned(), json!(true));
        m.insert("entries".to_owned(), json!(2));
        let v = parsed(&Event::CacheKept(&m));
        assert_eq!(
            (&v["schema"], &v["event"], &v["ok"], &v["entries"]),
            (
                &json!(SCHEMA),
                &json!("cache_kept"),
                &json!(true),
                &json!(2)
            ),
            "{v}"
        );
        let line = render(&Event::CacheRestored(&m));
        assert!(
            line.starts_with(
                r#"{"schema":"bloomery.event/1","event":"cache_restored","ok":true,"entries":2"#
            ),
            "{line}"
        );
    }

    /// A refusal for lack of room carries the plan's bytes: `need`, `room`, the shortage as their
    /// difference and, when the planner found one, `ctx_fits`; a refusal with no such figures
    /// carries none of the four, and a room that holds the need is a shortage of 0, never a
    /// negative. Mutant: `short` printed as `need`, or an absent `ctx_fits` printed as 0.
    #[test]
    fn a_refusal_for_lack_of_room_carries_its_bytes() {
        let said = |short| {
            parsed(&Event::Error {
                code: Code::NoFit,
                message: "too big",
                next: &[],
                short,
            })
        };
        let v = said(Some(Short {
            need: 30,
            room: 12,
            ctx_fits: Some(4096),
        }));
        assert_eq!(
            (&v["need"], &v["room"], &v["short"], &v["ctx_fits"]),
            (&json!(30), &json!(12), &json!(18), &json!(4096)),
            "{v}"
        );
        let v = said(Some(Short {
            need: 30,
            room: 12,
            ctx_fits: None,
        }));
        assert_eq!(v["short"], 18, "{v}");
        assert!(v.get("ctx_fits").is_none(), "{v}");
        let v = said(Some(Short {
            need: 5,
            room: 12,
            ctx_fits: None,
        }));
        assert_eq!(v["short"], 0, "{v}");
        let v = said(None);
        for key in ["need", "room", "short", "ctx_fits"] {
            assert!(v.get(key).is_none(), "{key}: {v}");
        }
    }

    /// The lines of a `--recommend --events`: the machine, the models volume and the count of rows
    /// to come, each entry as it stands in `models[]`, and the end. Mutant: the `disk` key left out.
    #[test]
    fn the_recommend_lines_carry_the_json_documents_objects() {
        let machine = json!({"class": "ada", "cards": []});
        let disk = json!({"free": 7, "volume": "/models"});
        let line = render(&Event::Machine {
            machine: &machine,
            disk: &disk,
            models: 17,
        });
        assert_eq!(
            line,
            r#"{"schema":"bloomery.event/1","event":"machine","machine":{"class":"ada","cards":[]},"disk":{"free":7,"volume":"/models"},"models":17}"#
        );
        let entry = json!({"name": "qwen3", "pick": null, "rejected": []});
        let line = render(&Event::Model(&entry));
        assert_eq!(
            line,
            r#"{"schema":"bloomery.event/1","event":"model","model":{"name":"qwen3","pick":null,"rejected":[]}}"#
        );
        assert_eq!(
            render(&Event::Done),
            r#"{"schema":"bloomery.event/1","event":"done"}"#
        );
    }

    /// A server bound to every address is reached through its loopback.
    #[test]
    fn an_unspecified_address_is_reached_through_loopback() {
        let at = |s: &str| url(s.parse().expect("an address"));
        assert_eq!(at("127.0.0.1:8080"), "http://127.0.0.1:8080");
        assert_eq!(at("0.0.0.0:9000"), "http://127.0.0.1:9000");
        assert_eq!(at("[::]:9000"), "http://[::1]:9000");
        assert_eq!(at("192.168.1.5:80"), "http://192.168.1.5:80");
    }
}
