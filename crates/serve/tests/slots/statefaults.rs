//! Gate: a state fault that is the request's doing never ends the server. Over a target whose byte
//! form ([`SeqBytes`]) answers as the Mac sessions' do, served through [`TargetEngine`] and the real
//! HTTP server with a slot folder and a prompt cache:
//!
//! - `POST /slots/N?action=save` on a slot that holds nothing is refused by name (409, the slot's
//!   words), the target's byte form never asked: the target here answers a save at position 0 as its
//!   own fault ([`StateFault::Engine`], the Mac sessions' old arm), and the server stays up. A request,
//!   a save and a restore still work after it.
//! - A save of a sequence that has no byte form (a conversation that holds an image) is a 409 by name
//!   on `/slots` and on `/cache/save` alike, never a 500.
//! - A restore of a file the target refuses, or of one that ends short, is a 400, the slot left empty.
//! - A fault that leaves the session in no defined state (a poisoned session) is still fatal: the save
//!   answers 500 and `/health` 503. Without this arm the rule above is "no fault ends the server".
//!
//! Every arm asks `/health` after it: 200 for a request's refusal.

use std::io::{self, Read, Write};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;

use runtime::seqbytes::{SeqBytes, StateFault};
use runtime::{Out, Target, Want};
use serde_json::{Value, json};
use serve::cachefile::Identity;
use serve::{EngineProps, MockTokenizer, TargetEngine, Tokenizer};

use crate::common::{Reply, drop_dir, fresh_dir, get, post, start_slots};

/// How the target's byte form answers.
#[derive(Clone, Copy)]
enum Form {
    /// Writes and reads its ids.
    Whole,
    /// A save at position 0 is the session's own fault ([`StateFault::Engine`]): what the three Mac
    /// forms answered before the server refused an empty slot first.
    EngineAtZero,
    /// The sequence holds an image: a save is refused by name ([`StateFault::Format`]).
    Imaged,
    /// The session is poisoned: every save is its own fault.
    Poisoned,
    /// A restore refuses the bytes ([`StateFault::Format`]).
    RefusesRestore,
}

/// A target whose whole state is the ids it ran.
struct Seq {
    ids: Vec<u32>,
    form: Form,
}

impl Target for Seq {
    type Error = io::Error;

    fn pos(&self) -> u32 {
        self.ids.len() as u32
    }

    fn ctx(&self) -> u32 {
        64
    }

    fn prompt(&mut self, ids: &[u32], _w: Want) -> Result<Out<'_>, io::Error> {
        self.ids.extend_from_slice(ids);
        Ok(Out::Argmax(MockTokenizer.encode("a")[0]))
    }

    fn step(&mut self, id: u32, _w: Want) -> Result<Out<'_>, io::Error> {
        self.ids.push(id);
        Ok(Out::Argmax(MockTokenizer.encode("a")[0]))
    }

    fn keepable(&self, n: u32) -> u32 {
        n.min(self.pos())
    }

    fn cut(&mut self, n: u32) -> Result<(), io::Error> {
        self.ids.truncate(n as usize);
        Ok(())
    }

    fn reset(&mut self) -> Result<(), io::Error> {
        self.ids.clear();
        Ok(())
    }

    fn seq_bytes(&self) -> Option<&dyn SeqBytes> {
        Some(self)
    }

    fn seq_bytes_mut(&mut self) -> Option<&mut dyn SeqBytes> {
        Some(self)
    }
}

impl SeqBytes for Seq {
    fn format(&self) -> &'static str {
        "statefaults-v1"
    }

    fn bytes_now(&self) -> u64 {
        4 + 4 * self.ids.len() as u64
    }

    fn save(&self, out: &mut dyn Write) -> Result<u64, StateFault> {
        match self.form {
            Form::EngineAtZero if self.ids.is_empty() => {
                return Err(StateFault::Engine(
                    "statefaults session: a save at position 0: there is no state to keep"
                        .to_owned(),
                ));
            }
            Form::Imaged => {
                return Err(StateFault::Format(
                    "a sequence that holds 1 image(s) has no byte form".to_owned(),
                ));
            }
            Form::Poisoned => {
                return Err(StateFault::Engine(
                    "statefaults session: a save while the session is poisoned by a fault"
                        .to_owned(),
                ));
            }
            _ => {}
        }
        out.write_all(&(self.ids.len() as u32).to_le_bytes())?;
        for id in &self.ids {
            out.write_all(&id.to_le_bytes())?;
        }
        Ok(self.bytes_now())
    }

    fn restore(&mut self, input: &mut dyn Read) -> Result<u32, StateFault> {
        if let Form::RefusesRestore = self.form {
            return Err(StateFault::Format(
                "not a state of this target (its geometry differs)".to_owned(),
            ));
        }
        let mut word = [0u8; 4];
        input.read_exact(&mut word)?;
        let n = u32::from_le_bytes(word) as usize;
        let mut ids = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            input.read_exact(&mut word)?;
            ids.push(u32::from_le_bytes(word));
        }
        self.ids = ids;
        Ok(n as u32)
    }

    fn peek(&self, state: &[u8]) -> Result<u32, StateFault> {
        let word: [u8; 4] = state
            .get(..4)
            .and_then(|w| w.try_into().ok())
            .ok_or_else(|| StateFault::Format("the state ends inside its header".to_owned()))?;
        let n = u32::from_le_bytes(word);
        if state.len() as u64 != 4 + 4 * u64::from(n) {
            return Err(StateFault::Format(format!(
                "the state is {} bytes; one of {n} positions is {}",
                state.len(),
                4 + 4 * u64::from(n)
            )));
        }
        Ok(n)
    }
}

fn identity() -> Identity {
    Identity {
        family: "statefaults".to_owned(),
        arch: "statefaults".to_owned(),
        quant: "none".to_owned(),
        n_vocab: MockTokenizer.n_vocab() as u64,
        digest: format!("sha256:{}", "0".repeat(64)),
        shards: Vec::new(),
        ctx: 64,
        encoder: None,
        state_format: "statefaults-v1".to_owned(),
    }
}

/// A server of one slot over a fresh [`Seq`] of `form`, its folder `dir`; `cache` gives the prompt cache
/// room, which a request's end fills from the byte form, so the arms that need a poisoned save to reach
/// the request's own path run without it.
fn start(form: Form, dir: &Path, cache: bool) -> SocketAddr {
    let props = EngineProps {
        cache_identity: Some(identity()),
        ..EngineProps::default()
    };
    let engine = TargetEngine::new(
        Seq {
            ids: Vec::new(),
            form,
        },
        MockTokenizer.n_vocab(),
        Arc::new(MockTokenizer),
        "statefaults".to_owned(),
        props,
    )
    .expect("an engine");
    let engine = if cache {
        engine.with_cache_ram(1 << 20).expect("a cache")
    } else {
        engine
    };
    start_slots(Box::new(engine), dir)
}

/// One greedy request that leaves the slot holding its prompt and 2 ids.
fn ask(addr: SocketAddr, prompt: &str) {
    let r = post(
        addr,
        "/completion",
        &json!({"prompt": prompt, "n_predict": 2, "temperature": 0}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
}

fn slot(addr: SocketAddr, action: &str, file: &str) -> Reply {
    post(
        addr,
        &format!("/slots/0?action={action}"),
        &json!({"filename": file}),
    )
}

/// The error object of a refusal, whichever shape the route answers.
fn error(r: &Reply) -> Value {
    r.json()["error"].clone()
}

/// `/health` is 200: the refusal did not end the server.
fn assert_up(addr: SocketAddr, after: &str) {
    let h = get(addr, "/health");
    assert_eq!(h.status, 200, "/health after {after}: {}", h.body);
}

/// `POST /slots/0?action=save` on a fresh server: the slot holds nothing, so the save is refused by
/// name, a 409 in the slot's words, and the server stays up. The target's own position-0 arm is the
/// session's fault, so a server that asked it would end. A request, a save and a restore work after.
/// Mutants: the guard in `Slot::save` passes (the target's fault ends the server: 500 and `/health`
/// 503); the refusal answers 500.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_slot_save_on_an_empty_slot_is_refused_and_the_server_stays_up() {
    let dir = fresh_dir("statefaults-empty");
    let addr = start(Form::EngineAtZero, &dir, false);
    let save = slot(addr, "save", "empty.bin");
    eprintln!(
        "slot save on an empty slot: HTTP {} {}",
        save.status, save.body
    );
    assert_eq!(save.status, 409, "an empty slot's save: {}", save.body);
    let message = error(&save)["message"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    assert!(
        message.contains("slot 0 holds nothing"),
        "the refusal names the slot's emptiness: {message}"
    );
    assert!(
        !dir.join("empty.bin").exists(),
        "no file under a refused save's name"
    );
    assert_up(addr, "an empty slot's save");
    // The slot still takes a request, a save and a restore.
    ask(addr, "abcd");
    let saved = slot(addr, "save", "kept.bin");
    assert_eq!(saved.status, 200, "{}", saved.body);
    let n = saved.json()["n_saved"].as_u64().expect("n_saved");
    assert!(n > 0, "{}", saved.body);
    let erased = slot(addr, "erase", "kept.bin");
    assert_eq!(erased.status, 200, "{}", erased.body);
    let restored = slot(addr, "restore", "kept.bin");
    assert_eq!(restored.status, 200, "{}", restored.body);
    assert_eq!(
        restored.json()["n_restored"].as_u64(),
        Some(n),
        "{}",
        restored.body
    );
    assert_up(addr, "a restore after the refusal");
    drop_dir(&dir);
}

/// A save of a sequence that holds an image is refused for the request's reason: a 409 with the target's
/// words on `/slots`, and the same on `/cache/save` of the slot, never a 500; the server stays up after
/// each, and a refused save leaves no file. Mutants: either route answers 500 for the target's refusal.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_save_of_a_sequence_with_no_byte_form_is_a_409_on_both_routes() {
    let dir = fresh_dir("statefaults-imaged");
    let addr = start(Form::Imaged, &dir, true);
    ask(addr, "abcd");
    let s = slot(addr, "save", "imaged.bin");
    eprintln!(
        "slot save of an imaged sequence: HTTP {} {}",
        s.status, s.body
    );
    assert_eq!(s.status, 409, "{}", s.body);
    assert!(
        s.body.contains("no byte form"),
        "the target's words: {}",
        s.body
    );
    assert!(
        !dir.join("imaged.bin").exists(),
        "no file under a refused save"
    );
    assert_up(addr, "a slot save of an imaged sequence");
    let c = post(
        addr,
        "/cache/save",
        &json!({"slot": 0, "name": "imaged", "file": "imaged"}),
    );
    eprintln!(
        "cache save of an imaged sequence: HTTP {} {}",
        c.status, c.body
    );
    assert_eq!(c.status, 409, "{}", c.body);
    assert!(
        c.body.contains("no byte form"),
        "the target's words: {}",
        c.body
    );
    assert_ne!(error(&c)["type"], "cache_failed", "{}", c.body);
    assert_up(addr, "a cache save of an imaged sequence");
    drop_dir(&dir);
}

/// A restore of a file the target refuses is a 400 and leaves the slot empty; so is one that ends inside
/// the target's state (the stream's own fault, the request's file). The server stays up after each.
/// Mutants: a refused restore answers 500; a refusal is passed to the engine as its own fault.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_restore_of_a_file_the_target_refuses_is_a_400_and_the_server_stays_up() {
    let dir = fresh_dir("statefaults-restore");
    let addr = start(Form::Whole, &dir, false);
    ask(addr, "abcd");
    let saved = slot(addr, "save", "whole.bin");
    assert_eq!(saved.status, 200, "{}", saved.body);
    let len = std::fs::metadata(dir.join("whole.bin"))
        .expect("the file")
        .len();
    // The same file with the end of the target's state cut off.
    let bytes = std::fs::read(dir.join("whole.bin")).expect("read");
    std::fs::write(dir.join("short.bin"), &bytes[..bytes.len() - 6]).expect("write");
    let short = slot(addr, "restore", "short.bin");
    eprintln!(
        "restore of a short file ({len} bytes cut by 6): HTTP {} {}",
        short.status, short.body
    );
    assert_eq!(short.status, 400, "{}", short.body);
    assert_up(addr, "a restore of a short file");
    drop_dir(&dir);

    let dir = fresh_dir("statefaults-refused");
    let addr = start(Form::RefusesRestore, &dir, false);
    ask(addr, "abcd");
    let saved = slot(addr, "save", "whole.bin");
    assert_eq!(saved.status, 200, "{}", saved.body);
    let refused = slot(addr, "restore", "whole.bin");
    eprintln!(
        "restore of a file the target refuses: HTTP {} {}",
        refused.status, refused.body
    );
    assert_eq!(refused.status, 400, "{}", refused.body);
    assert!(
        refused.body.contains("not a state of this target"),
        "{}",
        refused.body
    );
    assert_up(addr, "a restore the target refuses");
    ask(addr, "efgh");
    drop_dir(&dir);
}

/// The other side of the rule: a fault that leaves the session in no defined state (a poisoned session)
/// is the session's own and ends the server: the save answers 500 and `/health` 503. Mutants: every
/// state fault answered as the request's (`/health` stays 200 over a poisoned session).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_poisoned_session_ends_the_server() {
    let dir = fresh_dir("statefaults-poisoned");
    let addr = start(Form::Poisoned, &dir, false);
    ask(addr, "abcd");
    let s = slot(addr, "save", "poisoned.bin");
    eprintln!(
        "slot save over a poisoned session: HTTP {} {}",
        s.status, s.body
    );
    assert_eq!(s.status, 500, "{}", s.body);
    let h = get(addr, "/health");
    eprintln!("/health afterwards: HTTP {} {}", h.status, h.body);
    assert_eq!(h.status, 503, "a fatal fault ends the server: {}", h.body);
    drop_dir(&dir);
}
