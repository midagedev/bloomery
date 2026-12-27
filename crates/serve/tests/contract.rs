//! Gate: the start contract of `bloomery-serve` over the mock engine — what an agent that starts
//! the server reads. The events are JSON lines on stdout (`bound`, `ready`, `error`); before
//! `ready` every route answers 503 `loading` and after it `/health` answers 200; a port that is
//! taken exits 83 before the load; `--help` exits 0 with the usage on stdout; a refusal exits with
//! its code and prints one `error` event. Each clause runs the mock binary as a process, as the
//! agent does.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

#[path = "common/process.rs"]
mod process;

use process::Reaped;

const MOCK: &str = env!("CARGO_BIN_EXE_bloomery-serve");

/// The mock's load, long enough that a client reaches it while it loads and short enough for a
/// gate.
const LOAD_MS: u64 = 4000;

/// Starts the mock with `args`; returns it and a channel of its stdout lines. Its stderr is not
/// read: the events carry what the clauses assert.
fn spawn(args: &[&str]) -> (Reaped, mpsc::Receiver<String>) {
    started(Command::new(MOCK).args(args))
}

/// Starts `command` (the mock) with its stdout read as [`spawn`] reads it.
fn started(command: &mut Command) -> (Reaped, mpsc::Receiver<String>) {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn bloomery-serve");
    let out = child.stdout.take().expect("a piped stdout");
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                return;
            }
        }
    });
    (Reaped(child), rx)
}

/// The next stdout line, which must be an event of kind `kind` and arrive within `within`.
fn next_event(lines: &mpsc::Receiver<String>, kind: &str, within: Duration) -> Value {
    let line = lines
        .recv_timeout(within)
        .unwrap_or_else(|e| panic!("no `{kind}` event within {within:?}: {e}"));
    let v: Value =
        serde_json::from_str(&line).unwrap_or_else(|e| panic!("not JSON ({e}): {line:?}"));
    assert_eq!(v["schema"], "bloomery.event/1", "{line}");
    assert_eq!(v["event"], kind, "expected a `{kind}` event: {line}");
    v
}

/// Where the event's `url` points.
fn addr_of(event: &Value) -> SocketAddr {
    event["url"]
        .as_str()
        .and_then(|u| u.strip_prefix("http://"))
        .and_then(|a| a.parse().ok())
        .unwrap_or_else(|| panic!("no address in {event}"))
}

/// One HTTP/1.0 GET that waits for its answer at most a few seconds: the status and the JSON body.
/// A server that accepts and never answers is an error here, not a hang.
fn get(addr: SocketAddr, path: &str) -> Result<(u16, Value), String> {
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(2))
        .map_err(|e| format!("connect: {e}"))?;
    s.set_read_timeout(Some(Duration::from_secs(2)))
        .map_err(|e| format!("timeout: {e}"))?;
    write!(s, "GET {path} HTTP/1.0\r\nHost: {addr}\r\n\r\n").map_err(|e| format!("write: {e}"))?;
    let mut raw = String::new();
    s.read_to_string(&mut raw)
        .map_err(|e| format!("no answer: {e}"))?;
    let (head, body) = raw
        .split_once("\r\n\r\n")
        .ok_or_else(|| format!("no head in {raw:?}"))?;
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .ok_or_else(|| format!("no status in {head:?}"))?;
    let body = serde_json::from_str(body).map_err(|e| format!("body {body:?}: {e}"))?;
    Ok((status, body))
}

/// One HTTP/1.0 POST of `body` to `path`, the status and the JSON answer.
fn post(addr: SocketAddr, path: &str, body: &Value) -> (u16, Value) {
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).expect("connect");
    s.set_read_timeout(Some(Duration::from_secs(10)))
        .expect("a read timeout");
    let body = body.to_string();
    write!(
        s,
        "POST {path} HTTP/1.0\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("write");
    let mut raw = String::new();
    s.read_to_string(&mut raw).expect("an answer");
    let (head, body) = raw.split_once("\r\n\r\n").expect("a head");
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .expect("a status line");
    (status, serde_json::from_str(body).expect("a JSON body"))
}

/// During the load every route answers 503 `loading`, in llama-server's error shape, naming the
/// phase.
fn assert_loading(addr: SocketAddr) {
    for path in ["/health", "/v1/health", "/v1/models"] {
        let (status, v) = get(addr, path).unwrap_or_else(|e| panic!("{path} during the load: {e}"));
        assert_eq!(status, 503, "{path}: {v}");
        assert_eq!(v["status"], "loading", "{path}: {v}");
        assert_eq!(v["phase"], "load", "{path}: {v}");
        assert_eq!(v["error"]["code"], 503, "{path}: {v}");
        assert_eq!(v["error"]["message"], "Loading model", "{path}: {v}");
        assert_eq!(v["error"]["type"], "unavailable_error", "{path}: {v}");
    }
}

/// `bound` opens the start and the listener answers `loading` from it on; `ready` comes once, after
/// the load, and from it on `/health` answers 200.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_ready_comes_once_after_the_load_and_health_follows_it() {
    let (mut mock, lines) = spawn(&["--port", "0", "--mock-load-ms", &LOAD_MS.to_string()]);
    let bound = next_event(&lines, "bound", Duration::from_secs(20));
    let bound_at = Instant::now();
    assert_eq!(bound["phase"], "loading", "{bound}");
    let addr = addr_of(&bound);
    assert_loading(addr);

    let ready = next_event(&lines, "ready", Duration::from_secs(30));
    assert!(
        bound_at.elapsed() >= Duration::from_millis(LOAD_MS / 2),
        "`ready` came {:?} after `bound`, before the {LOAD_MS} ms load ended: {ready}",
        bound_at.elapsed()
    );
    assert_eq!(ready["url"], bound["url"], "{ready}");
    assert_eq!(
        (
            &ready["model"],
            &ready["ctx"],
            &ready["slots"],
            &ready["place"]
        ),
        (&json!("mock"), &json!(4096), &json!(1), &Value::Null),
        "{ready}"
    );
    for _ in 0..20 {
        let (status, v) =
            get(addr, "/health").unwrap_or_else(|e| panic!("/health after ready: {e}"));
        assert_eq!((status, &v["status"]), (200, &json!("ok")), "{v}");
    }

    mock.0.kill().expect("kill the mock");
    mock.0.wait().expect("reap the mock");
    let rest: Vec<String> = lines.iter().collect();
    assert!(
        rest.iter().all(|l| !l.contains(r#""event":"ready""#)),
        "`ready` was printed again: {rest:?}"
    );
}

/// A port that is taken is refused at the listener's bind, before the load: the process exits 83
/// with an `error` event while the load it would have run is still far off.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_port_in_use_exits_83_before_the_load_ends() {
    let held = TcpListener::bind("127.0.0.1:0").expect("hold a port");
    let port = held.local_addr().expect("the held address").port();
    let (mut mock, lines) = spawn(&["--port", &port.to_string(), "--mock-load-ms", "20000"]);
    let until = Instant::now() + Duration::from_secs(8);
    let status = loop {
        if let Some(status) = mock.0.try_wait().expect("wait on the mock") {
            break status;
        }
        assert!(
            Instant::now() < until,
            "the mock still ran 8 s after its port was taken: it binds after the load"
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(status.code(), Some(83), "{status:?}");
    let error = next_event(&lines, "error", Duration::from_secs(5));
    assert_eq!(
        (&error["exit"], &error["code"], &error["next"]),
        (&json!(83), &json!("port-in-use"), &json!([["--port", "0"]])),
        "{error}"
    );
    assert!(
        error["hint"].as_str().is_some_and(|h| !h.is_empty()),
        "{error}"
    );
}

/// `--help` is a success: status 0, the usage on stdout, nothing on stderr.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_help_exits_zero_with_the_usage_on_stdout() {
    for flag in ["--help", "-h"] {
        let out = Command::new(MOCK)
            .arg(flag)
            .output()
            .expect("run bloomery-serve");
        assert_eq!(out.status.code(), Some(0), "{flag}: {out:?}");
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(
            text.starts_with("usage: bloomery-serve"),
            "{flag}: stdout {text:?}"
        );
        assert!(
            out.stderr.is_empty(),
            "{flag}: the usage is no error: {:?}",
            out.stderr
        );
    }
}

/// A refusal before the listener binds exits with its code and prints one `error` event, and
/// nothing else on stdout.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_refusal_exits_with_its_code_and_prints_one_error_event() {
    let absent = std::env::temp_dir().join(format!(
        "bloomery-serve-contract-{}-absent.gguf",
        std::process::id()
    ));
    let absent = absent.to_str().expect("a UTF-8 temp path");
    let cases: [(&[&str], u8, &str); 2] = [
        (&["--no-such-flag"], 64, "usage"),
        (&["--port", "0", "--model", absent], 66, "no-model"),
    ];
    for (args, status, code) in cases {
        let out = Command::new(MOCK)
            .args(args)
            .output()
            .expect("run bloomery-serve");
        assert_eq!(
            out.status.code(),
            Some(i32::from(status)),
            "{args:?}: {out:?}"
        );
        let text = String::from_utf8_lossy(&out.stdout);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 1, "{args:?}: stdout {text:?}");
        let v: Value = serde_json::from_str(lines[0]).expect("an event line");
        assert_eq!(
            (&v["event"], &v["exit"], &v["code"]),
            (&json!("error"), &json!(status), &json!(code)),
            "{args:?}: {v}"
        );
        for key in ["message", "hint"] {
            assert!(
                v[key].as_str().is_some_and(|s| !s.is_empty()),
                "{args:?}: no {key}: {v}"
            );
        }
    }
}

/// The stop requests a gate can make of the mock: Unix asks with `SIGINT` and with `SIGTERM`;
/// Windows has the one console event, Ctrl-Break, sent to the group the server leads.
fn stop_causes() -> &'static [os::StopCause] {
    if cfg!(windows) {
        &[os::StopCause::Interrupt]
    } else {
        &[os::StopCause::Interrupt, os::StopCause::Terminate]
    }
}

/// The mock asked to stop with `cause` ends in order: its next stdout line is the `stopped` event
/// naming the cause `signal`, its last, and the process exits 0 within ten seconds.
fn assert_stops_in_order(mock: &mut Reaped, lines: &mpsc::Receiver<String>, cause: os::StopCause) {
    os::request_stop(mock.0.id(), cause).expect("the stop request");
    let stopped = next_event(lines, "stopped", Duration::from_secs(10));
    assert_eq!(
        (&stopped["cause"], &stopped["exit"]),
        (&json!("signal"), &json!(0)),
        "{cause:?}: {stopped}"
    );
    let until = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(status) = mock.0.try_wait().expect("wait on the mock") {
            break status;
        }
        assert!(
            Instant::now() < until,
            "{cause:?}: the server still ran 10 s after its stop"
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(status.code(), Some(0), "{cause:?}: {status:?}");
    let after = lines.recv_timeout(Duration::from_secs(10));
    assert_eq!(
        after,
        Err(mpsc::RecvTimeoutError::Disconnected),
        "{cause:?}: a line after `stopped`"
    );
}

/// A stop request ends the server in order, as a terminal's Ctrl-C or a supervisor's stop does:
/// a `stopped` event naming the cause `signal`, then exit 0.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_stop_request_ends_the_server_with_the_stopped_event_and_exit_0() {
    for &cause in stop_causes() {
        let mut command = Command::new(MOCK);
        command.args(["--port", "0", "--mock-load-ms", "100"]);
        os::own_group(&mut command);
        let (mut mock, lines) = started(&mut command);
        let bound = next_event(&lines, "bound", Duration::from_secs(10));
        next_event(&lines, "ready", Duration::from_secs(10));
        let (status, health) = get(addr_of(&bound), "/health").expect("/health before the stop");
        assert_eq!((status, &health["status"]), (200, &json!("ok")), "{health}");

        assert_stops_in_order(&mut mock, &lines, cause);
    }
}

/// A stop request during the load ends the start in order too: from `bound` on the server owes its
/// `stopped` event, so one that never became ready prints it, with the cause `signal` and no
/// `ready` before it, and exits 0.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_stop_request_during_the_load_ends_the_start_with_the_stopped_event_and_exit_0() {
    for &cause in stop_causes() {
        let mut command = Command::new(MOCK);
        command.args(["--port", "0", "--mock-load-ms", "60000"]);
        os::own_group(&mut command);
        let (mut mock, lines) = started(&mut command);
        let bound = next_event(&lines, "bound", Duration::from_secs(10));
        assert_loading(addr_of(&bound));
        assert_stops_in_order(&mut mock, &lines, cause);
    }
}

/// A `POST /shutdown` during the load ends the start as a signal does, its `stopped` naming the cause
/// `shutdown`: with the server's key alone, from no foreign page and under no foreign `Host`, its 200
/// written first. Every other request is still answered `loading`. Mutants: `take_shutdown` not called by
/// the start (503 for the key's own request); the key check, or the `Host`'s, left out of `answer_start`.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_posted_shutdown_during_the_load_ends_the_start_with_the_stopped_event_and_exit_0() {
    let ask = |addr: SocketAddr, header: &str| -> (u16, String) {
        let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).expect("connect");
        s.set_read_timeout(Some(Duration::from_secs(10)))
            .expect("a read timeout");
        write!(
            s,
            "POST /shutdown HTTP/1.1\r\nHost: {addr}\r\n{header}Content-Length: 0\r\n\r\n"
        )
        .expect("write");
        let mut raw = String::new();
        s.read_to_string(&mut raw).expect("an answer");
        let status = raw
            .split_whitespace()
            .nth(1)
            .and_then(|c| c.parse().ok())
            .expect("a status line");
        (status, raw)
    };
    let key = "Authorization: Bearer sk-one\r\n";
    let page = "Origin: https://evil.example\r\n";
    // A second `Host`: no `Origin` beside it, so the `Host`'s own rule is what refuses.
    let host = "Host: evil.example\r\n";
    for (args, refused, taken) in [
        (&["--api-key", "sk-one"][..], ("", 401), key),
        (&[][..], (page, 403), ""),
        (&[][..], (host, 403), ""),
    ] {
        let mut argv = vec!["--port", "0", "--mock-load-ms", "60000"];
        argv.extend(args);
        let (mut mock, lines) = spawn(&argv);
        let addr = addr_of(&next_event(&lines, "bound", Duration::from_secs(10)));
        let (status, answer) = ask(addr, refused.0);
        assert_eq!(status, refused.1, "{args:?}: {answer}");
        assert_loading(addr);
        let (status, answer) = ask(addr, taken);
        assert_eq!(status, 200, "{args:?}: {answer}");
        let stopped = next_event(&lines, "stopped", Duration::from_secs(10));
        assert_eq!(
            (&stopped["cause"], &stopped["exit"]),
            (&json!("shutdown"), &json!(0)),
            "{args:?}: {stopped}"
        );
        assert_eq!(mock.0.wait().expect("the mock's end").code(), Some(0));
        assert_eq!(
            lines.recv_timeout(Duration::from_secs(10)),
            Err(mpsc::RecvTimeoutError::Disconnected),
            "{args:?}: a line after `stopped`"
        );
    }
}

/// The names of the named caches in a `GET /cache` listing.
fn named(listing: &Value) -> Vec<String> {
    listing["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .filter_map(|e| e["name"].as_str().map(str::to_owned))
        .collect()
}

/// With a cache folder a stop keeps the cache and the next start reads it back, as processes: the stop prints a
/// `cache_kept` event before its `stopped` event (the file written, the slot's tokens), and the start prints
/// `cache_restored` before `ready`, with the same entry and tokens; `--no-keep-cache` reads and writes nothing and
/// prints neither. A cache folder not given prints neither either.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_stop_keeps_the_cache_and_the_next_start_reads_it_back() {
    let dir = std::env::temp_dir().join(format!("bloomery-contract-keep-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a folder");
    let run = |extra: &[&str]| {
        let mut command = Command::new(MOCK);
        command.args(["--port", "0", "--mock-load-ms", "100", "--cache-ram", "64"]);
        command.arg("--slot-save-path").arg(&dir).args(extra);
        os::own_group(&mut command);
        started(&mut command)
    };
    let cause = stop_causes()[stop_causes().len() - 1];

    let (mut first, lines) = run(&[]);
    let bound = next_event(&lines, "bound", Duration::from_secs(10));
    let none = next_event(&lines, "cache_restored", Duration::from_secs(10));
    assert_eq!(
        (&none["ok"], &none["found"]),
        (&json!(true), &json!(false)),
        "no file yet: {none}"
    );
    next_event(&lines, "ready", Duration::from_secs(10));
    let prompt = "the cat sat on the mat and the dog sat on the log and the ";
    let (status, answer) = post(
        addr_of(&bound),
        "/completion",
        &json!({"prompt": prompt, "n_predict": 4, "temperature": 0}),
    );
    assert_eq!(status, 200, "{answer}");
    os::request_stop(first.0.id(), cause).expect("the stop request");
    let kept = next_event(&lines, "cache_kept", Duration::from_secs(70));
    assert_eq!(
        (&kept["ok"], &kept["file"], &kept["entries"]),
        (
            &json!(true),
            &json!("restart-000000000000.bcache"),
            &json!(1)
        ),
        "{kept}"
    );
    let tokens = kept["tokens"].as_u64().expect("tokens");
    assert!(
        tokens > 0 && kept["bytes"].as_u64().unwrap_or(0) > 0,
        "{kept}"
    );
    let stopped = next_event(&lines, "stopped", Duration::from_secs(10));
    assert_eq!(stopped["exit"], 0, "{stopped}");
    assert!(
        dir.join("restart-000000000000.bcache").is_file(),
        "the file is there"
    );
    assert_eq!(first.0.wait().expect("wait").code(), Some(0));

    let (mut second, lines) = run(&[]);
    let bound = next_event(&lines, "bound", Duration::from_secs(10));
    let back = next_event(&lines, "cache_restored", Duration::from_secs(10));
    assert_eq!(
        (
            &back["ok"],
            &back["found"],
            &back["entries"],
            &back["tokens"]
        ),
        (&json!(true), &json!(true), &json!(1), &json!(tokens)),
        "{back}"
    );
    next_event(&lines, "ready", Duration::from_secs(10));
    let (status, listing) = get(addr_of(&bound), "/cache").expect("/cache");
    assert_eq!(status, 200, "{listing}");
    assert_eq!(named(&listing), ["restart-slot-0"], "{listing}");
    os::request_stop(second.0.id(), cause).expect("the stop request");
    next_event(&lines, "cache_kept", Duration::from_secs(70));
    next_event(&lines, "stopped", Duration::from_secs(10));
    assert_eq!(second.0.wait().expect("wait").code(), Some(0));

    let (mut off, lines) = run(&["--no-keep-cache"]);
    let bound = next_event(&lines, "bound", Duration::from_secs(10));
    next_event(&lines, "ready", Duration::from_secs(10));
    let (_, listing) = get(addr_of(&bound), "/cache").expect("/cache");
    assert_eq!(
        named(&listing),
        Vec::<String>::new(),
        "the file is not read: {listing}"
    );
    assert_stops_in_order(&mut off, &lines, cause);
    let _ = std::fs::remove_dir_all(&dir);
}
