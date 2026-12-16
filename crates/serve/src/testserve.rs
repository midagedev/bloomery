//! The in-crate tests' server: a mock engine behind a real socket, and one
//! HTTP round trip to it. Tests of `api` and of the modules converted onto it
//! start their servers here, so a field `ServerConfig` gains is set in one
//! place ([`mock_config`]).

use std::cell::RefCell;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::{Arc, mpsc};

use super::{End, Engine, FATAL_LINGER, Server, ServerConfig, State};
use crate::flag::ApiKeys;
use crate::script::ScriptFilter;

thread_local! {
    pub(super) static CLIENT_PROBE: RefCell<Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>> = const {
        RefCell::new(None)
    };
}

thread_local! {
    /// The accept loops of the servers this thread started, which end with the thread.
    static ENDS: RefCell<Vec<crate::listener::AcceptStop>> = const { RefCell::new(Vec::new()) };
}

/// Ends the accept loop of a server started on this thread when the thread ends, which is the end of the
/// test that started it: the loop returns and its socket closes. A detached loop held its socket to the end
/// of the process, one descriptor per server, and the suite's few hundred servers ran into the default limit
/// of 1024 open files.
pub(super) fn end_with_thread(stop: crate::listener::AcceptStop) {
    ENDS.with(|ends| ends.borrow_mut().push(stop));
}

/// The mock's chat template: each message as `<role>\n` and its content,
/// then `<assistant>\n` when a generation prompt is asked for.
pub(super) const TEMPLATE: &str = concat!(
    "{%- for message in messages %}",
    "{{- '<' + message.role + '>\\n' + message.content }}",
    "{%- endfor %}",
    "{%- if add_generation_prompt %}{{- '<assistant>\\n' }}{%- endif %}",
);

/// The configuration every in-crate test server starts from.
pub(super) fn mock_config() -> ServerConfig {
    ServerConfig {
        model_alias: "mock".to_owned(),
        model_path: "mock.gguf".to_owned(),
        chat_template: TEMPLATE.to_owned(),
        chat_preparation: None,
        sampler: None,
        fatal_linger: FATAL_LINGER,
        slot_save_path: None,
        api_keys: ApiKeys::default(),
    }
}

/// A mock server whose key check is on, `keys` set: the server every key
/// test asks a key of.
pub(super) fn spawn_keyed(keys: ApiKeys) -> (SocketAddr, Arc<State>, mpsc::Receiver<End>) {
    let mut config = mock_config();
    config.api_keys = keys;
    spawn(Box::new(crate::MockEngine::new(64)), config)
}

/// `engine` served on a free loopback port under `config`: the address, the
/// server's state and its end channel.
pub(super) fn spawn(
    engine: Box<dyn Engine>,
    config: ServerConfig,
) -> (SocketAddr, Arc<State>, mpsc::Receiver<End>) {
    spawn_with(engine, config, None)
}

/// [`spawn`] over a server whose default output-language script filter is
/// `filter` (`--output-lang`), `None` for none.
pub(super) fn spawn_with(
    engine: Box<dyn Engine>,
    config: ServerConfig,
    filter: Option<ScriptFilter>,
) -> (SocketAddr, Arc<State>, mpsc::Receiver<End>) {
    let server = Server::bind("127.0.0.1:0", engine, config).expect("bind");
    let server = match filter {
        Some(f) => server.with_script_filter(f),
        None => server,
    };
    let addr = server.local_addr().expect("addr");
    let (state, ended) = server.start().expect("start");
    (addr, state, ended)
}

/// [`spawn`] over a server whose sampling defaults are `defaults` (the ones a model file's
/// `general.sampling.*` keys give).
pub(super) fn spawn_defaults(
    engine: Box<dyn Engine>,
    config: ServerConfig,
    defaults: crate::defaults::SamplingDefaults,
) -> (SocketAddr, Arc<State>, mpsc::Receiver<End>) {
    let server = Server::bind("127.0.0.1:0", engine, config)
        .expect("bind")
        .with_sampling_defaults(defaults);
    let addr = server.local_addr().expect("addr");
    let (state, ended) = server.start().expect("start");
    (addr, state, ended)
}

/// One HTTP/1.0 request with `headers` past the JSON content type, read to
/// the connection's end: the status and the body (a stream's whole body).
pub(super) fn roundtrip(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> (u16, String) {
    let (status, _head, body) = roundtrip_head(addr, method, path, headers, body);
    (status, body)
}

/// One HTTP/1.0 request with `headers` past the JSON content type, written
/// over a fresh connection that is returned with its answer unread: the form
/// a test that closes the connection, or reads it a piece at a time, needs.
pub(super) fn send_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> TcpStream {
    let mut s = TcpStream::connect(addr).expect("connect");
    let extra: String = headers
        .iter()
        .map(|(k, v)| format!("{k}: {v}\r\n"))
        .collect();
    let req = format!(
        "{method} {path} HTTP/1.0\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         {extra}Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).expect("write");
    s
}

/// [`roundtrip`] with the whole reply head beside the body: the status,
/// every header line as sent, and the body — the form a test that pins a
/// response's headers needs.
pub(super) fn roundtrip_head(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> (u16, String, String) {
    let mut s = send_request(addr, method, path, headers, body);
    let mut raw = String::new();
    s.read_to_string(&mut raw).expect("read");
    let (head, body) = raw.split_once("\r\n\r\n").expect("a head");
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .expect("a status line");
    (status, head.to_owned(), body.to_owned())
}

/// The accept loop's end: a test's server holds its listener's descriptor while its test runs and closes it when the
/// thread that started it ends, so the suite's few hundred servers are not a few hundred descriptors at once.
/// Mutants: the loop not reading its stop flag (the socket stays open and the connect succeeds), `start` not
/// handing its listener's stopper to this thread (the same).
#[cfg(test)]
mod tests {
    use std::net::{SocketAddr, TcpStream};
    use std::time::Duration;

    use super::{mock_config, roundtrip, spawn};
    use crate::MockEngine;

    /// Whether `addr` refuses a connection within five seconds: nothing listens there any more.
    fn refuses(addr: SocketAddr) -> bool {
        for _ in 0..100 {
            if TcpStream::connect_timeout(&addr, Duration::from_millis(200)).is_err() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        false
    }

    #[test]
    fn a_servers_listener_closes_when_the_thread_that_started_it_ends() {
        let addr = std::thread::spawn(|| {
            let (addr, _state, _ended) = spawn(Box::new(MockEngine::new(64)), mock_config());
            let (status, _) = roundtrip(addr, "GET", "/health", &[], "");
            assert_eq!(status, 200, "the server serves while its thread runs");
            addr
        })
        .join()
        .expect("the starting thread");
        assert!(
            refuses(addr),
            "{addr} still accepts after the thread that started its server ended: the accept loop kept its listener"
        );
    }

    #[test]
    fn a_server_serves_for_as_long_as_the_thread_that_started_it_runs() {
        let (addr, _state, _ended) = spawn(Box::new(MockEngine::new(64)), mock_config());
        for _ in 0..3 {
            let (status, _) = roundtrip(addr, "GET", "/health", &[], "");
            assert_eq!(status, 200);
        }
    }
}
