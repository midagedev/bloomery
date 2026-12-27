//! The listening socket of a start, bound before the model is fetched or loaded. Until a server
//! takes it over ([`crate::Server::bind_listener`], [`crate::decide::DecideServer::bind_listener`])
//! it answers every request with a 503 `loading` that says which [`Phase`] the start is in and how
//! far its download is ([`Progress`]), in the error shape llama-server answers while it loads, so a
//! client that reads only the status keeps working. A port that is taken is found here, before the
//! download, and the start is visible from its first second. In a process that prints its events
//! the stop handlers are armed here too, so a stop request during the fetch, the plan or the load
//! ends the start with its `stopped` event ([`Listener::early`]); a `POST /shutdown` does as well,
//! once the start says which keys its server will have ([`Progress::take_shutdown`]).
//!
//! One accept loop serves the socket throughout: the server's handler is installed into it, so no
//! connection is refused or dropped at the cut-over and the port never unbinds.

use std::io;
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, OnceLock, mpsc};

use serde_json::{Value, json};

use super::{End, accept, answer_start, error_body, refuse_with, relock};
use crate::flag::ApiKeys;

/// What the 503 says the start is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// The model's files are being downloaded.
    Fetch,
    /// The placement is being planned.
    Plan,
    /// The weights are being loaded.
    Load,
}

impl Phase {
    /// The word the 503's `phase` carries.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Phase::Fetch => "fetch",
            Phase::Plan => "plan",
            Phase::Load => "load",
        }
    }
}

/// The message every early answer carries, llama-server's own wording.
const LOADING: &str = "Loading model";

/// What the early answers say.
#[derive(Clone, Copy)]
struct Loading {
    phase: Phase,
    bytes_done: u64,
    bytes_total: u64,
    /// What the load is doing now, while the phase is [`Phase::Load`].
    step: Option<&'static str>,
}

/// A connection the listener took, and the address the listener is bound to: what a server's
/// connection loop reads of where it serves.
pub(crate) struct Accepted {
    pub(crate) stream: TcpStream,
    pub(crate) bound: SocketAddr,
}

/// A test's socket pair, as a connection of a listener bound to its own end's address.
#[cfg(test)]
impl From<TcpStream> for Accepted {
    fn from(stream: TcpStream) -> Accepted {
        let bound = stream.local_addr().expect("a connected socket's address");
        Accepted { stream, bound }
    }
}

/// A connection handler a server installs once.
type Handler = Box<dyn Fn(Accepted) + Send + Sync>;

/// What the accept loop consults for each connection: the server's handler when one was installed,
/// else the `loading` answer.
struct Gate {
    loading: Mutex<Loading>,
    serve: OnceLock<Handler>,
    /// The keys of the server to come, once the start names them: what a `POST /shutdown` is held to.
    keys: OnceLock<ApiKeys>,
}

impl Gate {
    fn new() -> Gate {
        Gate {
            loading: Mutex::new(Loading {
                phase: Phase::Fetch,
                bytes_done: 0,
                bytes_total: 0,
                step: None,
            }),
            serve: OnceLock::new(),
            keys: OnceLock::new(),
        }
    }

    /// One connection of the listener bound to `bound`: the server's, once it took the listener over,
    /// else answered `loading`, or the start's end where it is a `POST /shutdown` the start takes.
    fn connection(&self, stream: TcpStream, bound: SocketAddr) {
        match (self.serve.get(), self.keys.get()) {
            (Some(serve), _) => serve(Accepted { stream, bound }),
            (None, Some(keys)) => answer_start(stream, keys, bound, &self.body()),
            (None, None) => refuse_with(stream, &self.body()),
        }
    }

    /// The `loading` answer's body: the status, the phase and the download's bytes beside the error
    /// object.
    fn body(&self) -> Value {
        let loading = *relock(&self.loading);
        let refusal = error_body(503, "unavailable_error", LOADING);
        let mut body = json!({
            "status": "loading",
            "phase": loading.phase.name(),
            "bytes_done": loading.bytes_done,
            "bytes_total": loading.bytes_total,
        });
        if let (Phase::Load, Some(step)) = (loading.phase, loading.step) {
            body["step"] = json!(step);
        }
        body["error"] = refusal["error"].clone();
        body
    }
}

/// A handle on what the early answers say, for the code that fetches and loads: it moves the phase
/// and the download's bytes while the [`Listener`] is held elsewhere.
#[derive(Clone)]
pub struct Progress(Arc<Gate>);

impl Progress {
    /// Says which phase the start is in. Moving to [`Phase::Load`] clears the bytes and the step:
    /// the figures of the load are the loader's own ([`Progress::load`]), not the download's.
    pub fn phase(&self, phase: Phase) {
        let mut loading = relock(&self.0.loading);
        if phase == Phase::Load && loading.phase != Phase::Load {
            loading.bytes_done = 0;
            loading.bytes_total = 0;
            loading.step = None;
        }
        loading.phase = phase;
    }

    /// Says how many of `total` bytes the load has placed and which `step` it is in, as the
    /// loader counted them: what `/health` carries as `bytes_done`, `bytes_total` and `step`
    /// while the phase is [`Phase::Load`].
    pub fn load(&self, done: u64, total: u64, step: Option<&'static str>) {
        let mut loading = relock(&self.0.loading);
        loading.bytes_done = done;
        loading.bytes_total = total;
        loading.step = step;
    }

    /// Lets a `POST /shutdown` end the start until a server takes the listener over, held to what the
    /// server holds one to: `keys`, the server's, then a loopback peer and no foreign page. Before
    /// this call it is answered `loading`, since nothing says yet whether it needs a key. A second
    /// call changes nothing.
    pub fn take_shutdown(&self, keys: ApiKeys) {
        let _ = self.0.keys.set(keys);
    }

    /// Says how many of `total` bytes of the download are written.
    pub fn bytes(&self, done: u64, total: u64) {
        let mut loading = relock(&self.0.loading);
        loading.bytes_done = done;
        loading.bytes_total = total;
    }
}

/// A bound listening socket whose server is not up yet. A listener dropped without a server keeps
/// answering `loading` until the process ends.
pub struct Listener {
    local: SocketAddr,
    /// The socket, until its accept loop starts.
    socket: Option<TcpListener>,
    gate: Arc<Gate>,
    /// Where the accept loop reports its end, which the server's own failures share.
    end: mpsc::Sender<End>,
    ended: mpsc::Receiver<End>,
    /// Set to end the accept loop ([`Listener::stopper`]): the loop returns at the next connection it
    /// takes and drops the socket. Nothing in a running server sets it.
    stop: Arc<AtomicBool>,
}

/// What ends a listener's accept loop when it is dropped: the loop's `stop` flag is set and one
/// connection to its own address wakes the loop out of its `accept`, so the loop returns and the
/// socket closes. The in-crate tests' servers hold one on the thread that started them
/// ([`crate::api`] `testserve`), so a test's server does not keep its descriptor to the end of the
/// suite; a server a process runs has none.
#[cfg(test)]
pub(crate) struct AcceptStop {
    stop: Arc<AtomicBool>,
    addr: SocketAddr,
}

#[cfg(test)]
impl Drop for AcceptStop {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        let mut addr = self.addr;
        if addr.ip().is_unspecified() {
            addr.set_ip(if addr.is_ipv4() {
                std::net::Ipv4Addr::LOCALHOST.into()
            } else {
                std::net::Ipv6Addr::LOCALHOST.into()
            });
        }
        // A failed connect means the loop is already gone.
        let _ = TcpStream::connect_timeout(&addr, std::time::Duration::from_secs(1));
    }
}

impl Listener {
    /// Binds `addr` without accepting: a connection waits in the kernel's queue until a server
    /// takes the listener over.
    pub fn bind(addr: impl ToSocketAddrs) -> io::Result<Listener> {
        let socket = TcpListener::bind(addr)?;
        let local = socket.local_addr()?;
        let (end, ended) = mpsc::channel();
        Ok(Listener {
            local,
            socket: Some(socket),
            gate: Arc::new(Gate::new()),
            end,
            ended,
            stop: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Binds `addr` and answers every request 503 `loading` until a server takes the listener over.
    /// A process that prints its events ([`crate::event::enable`]) takes its stop requests from
    /// here on: one that arrives before a server runs ends the start with the `stopped` event and
    /// success ([`super::arm_signals`]).
    ///
    /// # Panics
    ///
    /// When the stop handlers cannot be installed in such a process.
    pub fn early(addr: impl ToSocketAddrs) -> io::Result<Listener> {
        let mut listener = Listener::bind(addr)?;
        listener.accepting();
        if crate::event::enabled() {
            super::arm_signals();
        }
        Ok(listener)
    }

    /// The bound address (the real port when bound to port 0).
    #[must_use]
    pub fn local_addr(&self) -> SocketAddr {
        self.local
    }

    /// The handle that moves the `loading` answer's phase and bytes.
    #[must_use]
    pub fn progress(&self) -> Progress {
        Progress(Arc::clone(&self.gate))
    }

    /// The handle that ends this listener's accept loop when it is dropped ([`AcceptStop`]).
    #[cfg(test)]
    pub(crate) fn stopper(&self) -> AcceptStop {
        AcceptStop {
            stop: Arc::clone(&self.stop),
            addr: self.local,
        }
    }

    /// The channel the server's end is reported on: the accept loop's failure and the server's own.
    pub(crate) fn end(&self) -> mpsc::Sender<End> {
        self.end.clone()
    }

    /// Starts the accept loop, if it is not running: each connection goes to the gate.
    fn accepting(&mut self) {
        if let Some(socket) = self.socket.take() {
            let (gate, bound) = (Arc::clone(&self.gate), self.local);
            accept(
                socket,
                self.end.clone(),
                Arc::clone(&self.stop),
                move |stream| {
                    gate.connection(stream, bound);
                },
            );
        }
    }

    /// Hands the listener to a server: `serve` answers every connection from here on, through the
    /// loop that already answers `loading` or one started now. Returns the channel the server's end
    /// is read on.
    pub(crate) fn serve(
        mut self,
        serve: impl Fn(Accepted) + Send + Sync + 'static,
    ) -> mpsc::Receiver<End> {
        let installed = self.gate.serve.set(Box::new(serve));
        assert!(
            installed.is_ok(),
            "a listener is handed over once: `serve` takes it by value"
        );
        self.accepting();
        self.ended
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::time::Duration;

    use super::*;
    use crate::api::testserve::mock_config;
    use crate::{MockEngine, Server, SlotConfig};

    /// One HTTP/1.0 request that waits for its answer at most a few seconds: the status, the head
    /// and the JSON body. A listener that never answers fails the gate by name instead of hanging
    /// it.
    fn ask(addr: SocketAddr, path: &str) -> (u16, String, Value) {
        let mut s = TcpStream::connect(addr).expect("connect");
        s.set_read_timeout(Some(Duration::from_secs(5)))
            .expect("a read timeout");
        write!(s, "GET {path} HTTP/1.0\r\nHost: {addr}\r\n\r\n").expect("write");
        let mut raw = String::new();
        s.read_to_string(&mut raw)
            .unwrap_or_else(|e| panic!("{path}: no answer ({e})"));
        let (head, body) = raw.split_once("\r\n\r\n").expect("a head");
        let status = head
            .split_whitespace()
            .nth(1)
            .and_then(|c| c.parse().ok())
            .expect("a status line");
        let body = serde_json::from_str(body).unwrap_or_else(|e| panic!("{body:?}: {e}"));
        (status, head.to_owned(), body)
    }

    /// Until a server takes it over, an early listener answers every route 503 with `Retry-After`,
    /// the `loading` status and llama-server's error object, and the phase and bytes follow the
    /// handle.
    #[test]
    fn an_early_listener_answers_every_route_loading() {
        let listener = Listener::early("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr();
        for path in ["/health", "/v1/health", "/v1/models", "/props", "/slots"] {
            let (status, head, v) = ask(addr, path);
            assert_eq!(status, 503, "{path}: {v}");
            assert!(
                head.to_ascii_lowercase().contains("retry-after: 1"),
                "{path}: {head}"
            );
            assert_eq!(v["status"], "loading", "{path}: {v}");
            assert_eq!(v["phase"], "fetch", "{path}: {v}");
            assert_eq!(v["error"]["code"], 503, "{path}: {v}");
            assert_eq!(v["error"]["message"], "Loading model", "{path}: {v}");
            assert_eq!(v["error"]["type"], "unavailable_error", "{path}: {v}");
        }
        let progress = listener.progress();
        progress.phase(Phase::Plan);
        progress.bytes(5, 10);
        let (_, _, v) = ask(addr, "/health");
        assert_eq!(
            (&v["phase"], &v["bytes_done"], &v["bytes_total"]),
            (&json!("plan"), &json!(5), &json!(10)),
            "{v}"
        );
        progress.phase(Phase::Load);
        let (_, _, v) = ask(addr, "/v1/health");
        assert_eq!(v["phase"], "load", "{v}");
        // The download's bytes are not the load's: the phase's move clears them.
        assert_eq!(
            (&v["bytes_done"], &v["bytes_total"], v.get("step")),
            (&json!(0), &json!(0), None),
            "{v}"
        );
    }

    /// While the phase is `load`, `/health` carries the loader's bytes placed and its step; a
    /// step is said in that phase alone, and the bytes follow every change.
    #[test]
    fn a_loading_answer_carries_the_loaders_count_and_step() {
        let listener = Listener::early("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr();
        let progress = listener.progress();
        progress.load(7, 9, Some("weights"));
        let (_, _, v) = ask(addr, "/health");
        assert_eq!(v.get("step"), None, "a step outside the load phase: {v}");
        progress.phase(Phase::Load);
        progress.load(40, 100, Some("weights"));
        let (_, _, v) = ask(addr, "/health");
        assert_eq!(
            (&v["bytes_done"], &v["bytes_total"], &v["step"]),
            (&json!(40), &json!(100), &json!("weights")),
            "{v}"
        );
        progress.load(100, 100, Some("graphs"));
        let (_, _, v) = ask(addr, "/health");
        assert_eq!(
            (&v["bytes_done"], &v["bytes_total"], &v["step"]),
            (&json!(100), &json!(100), &json!("graphs")),
            "{v}"
        );
    }

    /// A server that takes the listener over answers `/health` 200 from its start on, and not
    /// before: its engine is taken at the bind, yet the listener says `loading` until the server
    /// runs, on the port it already answered at.
    #[test]
    fn a_server_taking_the_listener_over_ends_loading() {
        let listener = Listener::early("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr();
        let server = Server::bind_listener(
            listener,
            Box::new(MockEngine::new(64)),
            mock_config(),
            SlotConfig::default(),
        )
        .unwrap_or_else(|e| panic!("take over: {e}"));
        assert_eq!(server.local_addr().expect("addr"), addr);
        let (status, _, v) = ask(addr, "/health");
        assert_eq!((status, &v["status"]), (503, &json!("loading")), "{v}");
        let (_state, _ended) = server.start().expect("start");
        let (status, _, v) = ask(addr, "/health");
        assert_eq!((status, &v["status"]), (200, &json!("ok")), "{v}");
        let (status, _, v) = ask(addr, "/v1/models");
        assert_eq!(status, 200, "{v}");
    }

    /// A listener bound without accepting serves a server that takes it over, as
    /// `Server::bind_with` binds its own.
    #[test]
    fn a_quiet_listener_serves_the_server_that_takes_it() {
        let listener = Listener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr();
        let server = Server::bind_listener(
            listener,
            Box::new(MockEngine::new(64)),
            mock_config(),
            SlotConfig::default(),
        )
        .unwrap_or_else(|e| panic!("take over: {e}"));
        let (_state, _ended) = server.start().expect("start");
        let (status, _, v) = ask(addr, "/health");
        assert_eq!((status, &v["status"]), (200, &json!("ok")), "{v}");
    }

    /// A port that is taken is refused at the bind, as a taken port: the code an agent reads.
    #[test]
    fn a_taken_port_is_refused_at_the_bind() {
        let held = Listener::early("127.0.0.1:0").expect("bind");
        let Err(e) = Listener::early(held.local_addr()) else {
            panic!("a second listener bound a taken port");
        };
        assert_eq!(e.kind(), io::ErrorKind::AddrInUse, "{e}");
    }
}
