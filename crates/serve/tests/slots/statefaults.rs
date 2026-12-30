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
//! - A restore of a file that ends short is a 400 and the slot holds what it held (the engine's part of the
//!   file is read to memory and checked first); one the target's own restore refuses is a 400, the slot
//!   left empty.
//! - A fault that leaves the session in no defined state (a poisoned session) is still fatal: the save
//!   answers 500 and `/health` 503. Without this arm the rule above is "no fault ends the server".
//!
//! The same over a drafting engine (the real lookup window over the target, whose state carries the
//! draft's side after the target's bytes): an empty slot's save is a 409; a file whose trailer is
//! damaged (its magic, its length longer or shorter than the side, cut inside the side or inside the
//! trailer), whose side has no kind byte or one no draft writes, or whose body ends inside its parts
//! is a 400 by name and a cache file's entry with such a side a 409; a side of the other kind a draft
//! writes is a good state restored with the draft's side left off. After each refusal the slot holds
//! the positions it held and a request that continues them reuses them, the session takes a request
//! and the good file restores.
//!
//! A draft that is off (a state with no side, a side of another kind, one saved off) says so in
//! `GET /slots`, in the next request's `timings` and, for an entry of a cache file, in the file's listing.
//!
//! Every arm asks `/health` after it: 200 for a request's refusal.

use std::io::{Read, Write};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;

use runtime::seqbytes::{SeqBytes, StateFault};
use runtime::width::{Chosen, Mode};
use runtime::{Choosing, Committed, Lookup, Out, Speculative, Target, Verify, Want, WidthError};
use serde_json::{Value, json};
use serve::cachefile::Identity;
use serve::{DraftWindow, EngineProps, MockTokenizer, TargetEngine, Tokenizer};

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

/// The target's own failure (it has none): the lookup window's chooser can fail with a
/// [`WidthError`], which the target's error type must take.
#[derive(Debug)]
struct SeqError(String);

impl std::fmt::Display for SeqError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SeqError {}

impl From<WidthError> for SeqError {
    fn from(e: WidthError) -> SeqError {
        SeqError(e.to_string())
    }
}

/// A target whose whole state is the ids it ran.
struct Seq {
    ids: Vec<u32>,
    form: Form,
    /// The rows of the last verify pass, which the next commit keeps the first of.
    rows: usize,
}

impl Seq {
    fn new(form: Form) -> Seq {
        Seq {
            ids: Vec::new(),
            form,
            rows: 0,
        }
    }
}

impl Verify for Seq {
    const MAX_ROWS: usize = 4;

    fn verify<const M: usize>(&mut self, rows: [u32; M]) -> Result<[u32; M], SeqError> {
        self.ids.extend_from_slice(&rows);
        self.rows = M;
        Ok(rows.map(|_| MockTokenizer.encode("a")[0]))
    }

    fn commit(&mut self, accepted: usize) -> Result<(), SeqError> {
        let keep = self.ids.len() - (self.rows - accepted);
        self.ids.truncate(keep);
        Ok(())
    }
}

impl Target for Seq {
    type Error = SeqError;

    fn pos(&self) -> u32 {
        self.ids.len() as u32
    }

    fn ctx(&self) -> u32 {
        64
    }

    fn prompt(&mut self, ids: &[u32], _w: Want) -> Result<Out<'_>, SeqError> {
        self.ids.extend_from_slice(ids);
        Ok(Out::Argmax(MockTokenizer.encode("a")[0]))
    }

    fn step(&mut self, id: u32, _w: Want) -> Result<Out<'_>, SeqError> {
        self.ids.push(id);
        Ok(Out::Argmax(MockTokenizer.encode("a")[0]))
    }

    fn keepable(&self, n: u32) -> u32 {
        n.min(self.pos())
    }

    fn cut(&mut self, n: u32) -> Result<(), SeqError> {
        self.ids.truncate(n as usize);
        Ok(())
    }

    fn reset(&mut self) -> Result<(), SeqError> {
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
        ctx_grows: false,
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
        Seq::new(form),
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

/// A greedy request's `timings`.
fn ask_timings(addr: SocketAddr, prompt: &str) -> Value {
    let r = post(
        addr,
        "/completion",
        &json!({"prompt": prompt, "n_predict": 2, "temperature": 0}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    r.json()["timings"].clone()
}

/// The positions slot 0 holds, as `GET /slots` reports them.
fn held(addr: SocketAddr) -> u64 {
    let r = get(addr, "/slots");
    assert_eq!(r.status, 200, "{}", r.body);
    r.json()[0]["n_past"].as_u64().expect("n_past")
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
    assert_eq!(error(&c)["type"], "cache_unsavable", "{}", c.body);
    assert_up(addr, "a cache save of an imaged sequence");
    drop_dir(&dir);
}

/// A restore of a file that ends inside the target's state (the request's file) is a 400, and the engine
/// refuses it from the bytes it read to memory, so the slot holds what it held; a file the target's own
/// restore refuses after the state was taken for its length is a 400 that leaves the slot empty. The
/// server stays up after each. Mutants: a refused restore answers 500; a refusal is passed to the engine
/// as its own fault; a short file is streamed into the target (the slot is emptied).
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
    let held_before = held(addr);
    let short = slot(addr, "restore", "short.bin");
    eprintln!(
        "restore of a short file ({len} bytes cut by 6): HTTP {} {}",
        short.status, short.body
    );
    assert_eq!(short.status, 400, "{}", short.body);
    assert_up(addr, "a restore of a short file");
    assert_eq!(
        held(addr),
        held_before,
        "a short file is refused from memory: the slot holds what it held"
    );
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
    assert_eq!(
        held(addr),
        0,
        "the target's own refusal came after the state was taken: the slot is empty"
    );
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

// ---- the same over a drafting engine ------------------------------------------------------------

/// The lookup window of the real engine ([`DraftWindow`] of `Speculative<Choosing<Lookup>, 2>`).
type Lookup2 = Speculative<Choosing<Lookup>, 2>;

/// The lookup window, with the side it writes into a state replaced by `side` when that is set: the
/// engine's own state writer frames it (its length and magic), so the file is whole and holds a
/// defective draft side, as a cache file's entry does when its digest holds.
struct Mangled {
    inner: Lookup2,
    side: Option<Vec<u8>>,
}

impl DraftWindow<Seq> for Mangled {
    const ROWS: usize = <Lookup2 as DraftWindow<Seq>>::ROWS;

    fn prompt(&mut self, t: &mut Seq, ids: &[u32], marks: &[u32]) -> Result<(), SeqError> {
        DraftWindow::prompt(&mut self.inner, t, ids, marks)
    }

    fn before_step(&mut self, t: &mut Seq, last: u32) -> Result<(), SeqError> {
        DraftWindow::before_step(&mut self.inner, t, last)
    }

    fn stepped(&mut self, t: &mut Seq, last: u32, next: u32) -> Result<(), SeqError> {
        DraftWindow::stepped(&mut self.inner, t, last, next)
    }

    fn pass(
        &mut self,
        t: &mut Seq,
        last: u32,
        hear: &mut dyn FnMut(u32) -> bool,
        out: &mut Vec<u32>,
    ) -> Result<Committed, SeqError> {
        DraftWindow::pass(&mut self.inner, t, last, hear, out)
    }

    fn reset(&mut self) {
        DraftWindow::<Seq>::reset(&mut self.inner);
    }

    fn rejoins(&self, t: &Seq, n: u32) -> bool {
        DraftWindow::rejoins(&self.inner, t, n)
    }

    fn cut(&mut self, at: u32, rejoins: bool) {
        DraftWindow::<Seq>::cut(&mut self.inner, at, rejoins);
    }

    fn skip(&mut self, why: &'static str) {
        DraftWindow::<Seq>::skip(&mut self.inner, why);
    }

    fn joined(&mut self) -> Option<String> {
        DraftWindow::<Seq>::joined(&mut self.inner)
    }

    fn side_len(&self, t: &Seq) -> Option<u64> {
        match &self.side {
            Some(b) => Some(b.len() as u64),
            None => DraftWindow::side_len(&self.inner, t),
        }
    }

    fn save_side(&self, t: &Seq, out: &mut dyn Write) -> Result<(), StateFault> {
        match &self.side {
            Some(b) => Ok(out.write_all(b)?),
            None => DraftWindow::save_side(&self.inner, t, out),
        }
    }

    fn check_side(&self, t: &Seq, at: u32, side: &[u8]) -> Result<(), StateFault> {
        DraftWindow::check_side(&self.inner, t, at, side)
    }

    fn restore_side(
        &mut self,
        t: &mut Seq,
        at: u32,
        side: Option<&[u8]>,
    ) -> Result<(), StateFault> {
        DraftWindow::restore_side(&mut self.inner, t, at, side)
    }
}

/// A window that is the MTP draft's in what a state does to it, over the lookup window's passes: it
/// writes the side `[1, off]` (kind byte 1, then 1 when its draft is off), takes the side of its kind
/// as on (off again when the side says it was saved off), and is off for a reason when the state it
/// was given carries no side or one of another kind, until the next reset, which starts it over.
struct Offable {
    inner: Lookup2,
    /// The word its reason has in `/slots` and `timings`.
    off: Option<&'static str>,
}

impl DraftWindow<Seq> for Offable {
    const ROWS: usize = <Lookup2 as DraftWindow<Seq>>::ROWS;

    fn prompt(&mut self, t: &mut Seq, ids: &[u32], marks: &[u32]) -> Result<(), SeqError> {
        DraftWindow::prompt(&mut self.inner, t, ids, marks)
    }

    fn before_step(&mut self, t: &mut Seq, last: u32) -> Result<(), SeqError> {
        DraftWindow::before_step(&mut self.inner, t, last)
    }

    fn stepped(&mut self, t: &mut Seq, last: u32, next: u32) -> Result<(), SeqError> {
        DraftWindow::stepped(&mut self.inner, t, last, next)
    }

    fn pass(
        &mut self,
        t: &mut Seq,
        last: u32,
        hear: &mut dyn FnMut(u32) -> bool,
        out: &mut Vec<u32>,
    ) -> Result<Committed, SeqError> {
        DraftWindow::pass(&mut self.inner, t, last, hear, out)
    }

    fn reset(&mut self) {
        self.off = None;
        DraftWindow::<Seq>::reset(&mut self.inner);
    }

    fn rejoins(&self, t: &Seq, n: u32) -> bool {
        DraftWindow::rejoins(&self.inner, t, n)
    }

    fn cut(&mut self, at: u32, rejoins: bool) {
        DraftWindow::<Seq>::cut(&mut self.inner, at, rejoins);
    }

    fn skip(&mut self, why: &'static str) {
        self.off = Some(why);
    }

    fn joined(&mut self) -> Option<String> {
        DraftWindow::<Seq>::joined(&mut self.inner)
    }

    fn off(&self, _t: &Seq) -> Option<&'static str> {
        self.off
    }

    fn side_len(&self, _t: &Seq) -> Option<u64> {
        Some(2)
    }

    fn save_side(&self, _t: &Seq, out: &mut dyn Write) -> Result<(), StateFault> {
        Ok(out.write_all(&[1, u8::from(self.off.is_some())])?)
    }

    fn check_side(&self, _t: &Seq, _at: u32, side: &[u8]) -> Result<(), StateFault> {
        match side {
            [1, 0 | 1] | [2, ..] => Ok(()),
            _ => Err(StateFault::Format(
                "a side that is not this window's".to_owned(),
            )),
        }
    }

    fn restore_side(
        &mut self,
        _t: &mut Seq,
        _at: u32,
        side: Option<&[u8]>,
    ) -> Result<(), StateFault> {
        self.off = match side {
            None => Some("no-side"),
            Some([1, 0]) => None,
            Some([1, _]) => Some("saved-off"),
            Some(_) => Some("other-kind"),
        };
        Ok(())
    }
}

/// A server of one slot over a drafting [`Seq`] whose window is [`Offable`], with a prompt cache.
fn start_offable(dir: &Path) -> SocketAddr {
    let props = EngineProps {
        cache_identity: Some(identity()),
        ..EngineProps::default()
    };
    let window = Offable {
        inner: Speculative::new(
            Chosen::<Seq>::choosing(Lookup::new(), Mode::Fixed).expect("the lookup's rule"),
        ),
        off: None,
    };
    let engine = TargetEngine::drafted(
        Seq::new(Form::Whole),
        window,
        MockTokenizer.n_vocab(),
        Arc::new(MockTokenizer),
        "statefaults offable".to_owned(),
        props,
    )
    .expect("an engine")
    .with_cache_ram(1 << 20)
    .expect("a cache");
    start_slots(Box::new(engine), dir)
}

/// What `GET /slots` says of slot 0's draft: the `draft` and `draft_why` fields, `None` where they are
/// absent (the draft is on).
fn draft_of_slot(addr: SocketAddr) -> Option<(String, String)> {
    let r = get(addr, "/slots");
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    let s = &v[0];
    match (s.get("draft"), s.get("draft_why")) {
        (None, None) => None,
        (Some(d), Some(w)) => Some((
            d.as_str().expect("draft").to_owned(),
            w.as_str().expect("why").to_owned(),
        )),
        other => panic!("`draft` and `draft_why` come together: {other:?} in {s}"),
    }
}

/// The `draft` and `draft_why` of a request's `timings`.
fn draft_of_timings(t: &Value) -> Option<(String, String)> {
    match (t.get("draft"), t.get("draft_why")) {
        (None, None) => None,
        (Some(d), Some(w)) => Some((
            d.as_str().expect("draft").to_owned(),
            w.as_str().expect("why").to_owned(),
        )),
        other => panic!("`draft` and `draft_why` come together: {other:?} in {t}"),
    }
}

/// The `draft_side` of each entry of the cache file `file` as `GET /cache/files` lists it.
fn side_of_file(addr: SocketAddr, file: &str) -> Vec<String> {
    let r = get(addr, "/cache/files");
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    let f = v["files"]
        .as_array()
        .expect("files")
        .iter()
        .find(|f| f["file"] == file)
        .unwrap_or_else(|| panic!("{file} in {}", r.body));
    f["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .map(|e| e["draft_side"].as_str().expect("draft_side").to_owned())
        .collect()
}

/// A draft that is off says so. A state with no draft side (a plain server's), one with a side of
/// another kind (a lookup's) and one saved with the draft off, restored on a server whose draft is
/// the MTP draft's kind, leave the draft off for a reason, and `GET /slots` (`draft`, `draft_why`) and
/// the next request's `timings` name it: `no-side`, `other-kind`, `saved-off`. An off draft's save
/// carries the mark on, and an erase and a request that starts at position 0 turn it on again.
/// The cache files' listing says of each entry whether it carries a draft side and of which kind:
/// `none`, `lookup`, `mtp`. Mutants: the reason left out of `/slots` or of `timings`; an erase that
/// keeps the mark; `other-kind` told as `no-side`; the listing's `draft_side` read from the wrong
/// end of the entry.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_a_draft_that_is_off_says_so_in_slots_in_timings_and_in_the_cache_listing() {
    let dir = fresh_dir("statefaults-draft-off");
    // The states: a plain server's, a lookup server's, as slot files and as cache files.
    let plain = start(Form::Whole, &dir, true);
    ask(plain, "abcd");
    assert_eq!(slot(plain, "save", "plain.bin").status, 200);
    let c = post(
        plain,
        "/cache/save",
        &json!({"slot": 0, "name": "plain", "file": "plainf"}),
    );
    assert_eq!(c.status, 200, "{}", c.body);
    let lookup = start_drafted(&dir, None);
    ask(lookup, "abcd");
    assert_eq!(slot(lookup, "save", "lookup.bin").status, 200);
    let c = post(
        lookup,
        "/cache/save",
        &json!({"slot": 0, "name": "lookup", "file": "lookupf"}),
    );
    assert_eq!(c.status, 200, "{}", c.body);

    let addr = start_offable(&dir);
    ask(addr, "abcd");
    assert_eq!(
        draft_of_slot(addr),
        None,
        "a request from position 0 drafts"
    );
    let t = ask_timings(addr, "abcd");
    assert_eq!(draft_of_timings(&t), None, "{t}");
    let c = post(
        addr,
        "/cache/save",
        &json!({"slot": 0, "name": "offable", "file": "offablef"}),
    );
    assert_eq!(c.status, 200, "{}", c.body);

    for (file, want) in [("plain.bin", "no-side"), ("lookup.bin", "other-kind")] {
        let r = slot(addr, "restore", file);
        assert_eq!(r.status, 200, "{file}: {}", r.body);
        assert_eq!(
            draft_of_slot(addr),
            Some(("off".to_owned(), want.to_owned())),
            "{file}: `/slots` after the restore"
        );
        let t = ask_timings(addr, "abcd");
        eprintln!(
            "restore of {file}: the next request's timings carry {:?}",
            draft_of_timings(&t)
        );
        assert_eq!(
            draft_of_timings(&t),
            Some(("off".to_owned(), want.to_owned())),
            "{file}: the request after the restore: {t}"
        );
    }
    // The mark goes on in what an off draft saves: its side is the kind byte and the off byte, and a
    // restore of it, on a server whose draft is fresh, is off for `saved-off`.
    assert_eq!(slot(addr, "save", "off.bin").status, 200);
    let bytes = std::fs::read(dir.join("off.bin")).expect("off.bin");
    assert_eq!(
        parts(&bytes).1,
        [1, 1],
        "the saved side: the MTP kind and the off byte"
    );
    assert_eq!(slot(addr, "erase", "off.bin").status, 200);
    assert_eq!(draft_of_slot(addr), None, "an erase starts the draft over");
    let r = slot(addr, "restore", "off.bin");
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(
        draft_of_slot(addr),
        Some(("off".to_owned(), "saved-off".to_owned())),
        "a state saved with its draft off"
    );
    // A request from position 0 turns the draft on.
    assert_eq!(slot(addr, "erase", "x").status, 200);
    let t = ask_timings(addr, "wxyz");
    assert_eq!(draft_of_timings(&t), None, "{t}");
    assert_eq!(draft_of_slot(addr), None);

    // The listing of the cache files: an entry's side by its kind.
    assert_eq!(side_of_file(addr, "plainf"), ["none"]);
    assert_eq!(side_of_file(addr, "lookupf"), ["lookup"]);
    assert_eq!(side_of_file(addr, "offablef"), ["mtp"]);
    drop_dir(&dir);
}

/// A server of one slot over a drafting [`Seq`] (the lookup window) with a prompt cache; `side`
/// replaces the draft's side in every state it writes ([`Mangled`]).
fn start_drafted(dir: &Path, side: Option<Vec<u8>>) -> SocketAddr {
    let props = EngineProps {
        cache_identity: Some(identity()),
        ..EngineProps::default()
    };
    let window = Mangled {
        inner: Speculative::new(
            Chosen::<Seq>::choosing(Lookup::new(), Mode::Fixed).expect("the lookup's rule"),
        ),
        side,
    };
    let engine = TargetEngine::drafted(
        Seq::new(Form::Whole),
        window,
        MockTokenizer.n_vocab(),
        Arc::new(MockTokenizer),
        "statefaults drafted".to_owned(),
        props,
    )
    .expect("an engine")
    .with_cache_ram(1 << 20)
    .expect("a cache");
    start_slots(Box::new(engine), dir)
}

/// The closing words of a state that carries a draft's side, as the engine frames it.
const MAGIC: &[u8; 8] = b"BLDRAFT1";

/// A state's bytes cut where its side starts: what comes before the side, the side, and its length.
fn parts(file: &[u8]) -> (&[u8], &[u8], usize) {
    let n = file.len();
    assert_eq!(
        &file[n - 8..],
        MAGIC,
        "the file closes with a draft's trailer"
    );
    let len = usize::try_from(u64::from_le_bytes(
        file[n - 16..n - 8].try_into().expect("8"),
    ))
    .expect("a length");
    (&file[..n - 16 - len], &file[n - 16 - len..n - 16], len)
}

/// `file` with its side replaced by `side`, the trailer written to match it.
fn with_side(file: &[u8], side: &[u8]) -> Vec<u8> {
    let (head, _, _) = parts(file);
    let mut out = head.to_vec();
    out.extend_from_slice(side);
    out.extend_from_slice(&(side.len() as u64).to_le_bytes());
    out.extend_from_slice(MAGIC);
    out
}

/// A drafting server that holds one request's sequence, its slot saved as `good.bin` in `dir`: the
/// good file's bytes, the server cleared. The lookup side of it is its kind byte 2, a count and the ids.
fn good_file(dir: &Path) -> (SocketAddr, Vec<u8>) {
    let addr = start_drafted(dir, None);
    ask(addr, "abcd");
    let saved = slot(addr, "save", "good.bin");
    assert_eq!(saved.status, 200, "{}", saved.body);
    let bytes = std::fs::read(dir.join("good.bin")).expect("the good file");
    let (_, side, len) = parts(&bytes);
    assert_eq!(side[0], 2, "the lookup's kind byte");
    assert_eq!(len, side.len());
    (addr, bytes)
}

/// `damaged` restored over the server `addr`: refused with `status` and words holding `says`, the server up,
/// the session taking a request, and the good file restoring after it.
///
/// A refusal leaves the slot as it was: the slot holds the positions it held before the restore
/// (`GET /slots` `n_past`), and a request that continues its sequence reuses them as it did.
fn refused_and_usable(addr: SocketAddr, dir: &Path, damaged: &[u8], what: &str, says: &str) {
    let before = held(addr);
    assert!(before > 0, "{what}: the slot holds a sequence to keep");
    let reused = ask_timings(addr, "abcd")["cache_n"].as_u64();
    std::fs::write(dir.join("damaged.bin"), damaged).expect("write");
    let r = slot(addr, "restore", "damaged.bin");
    eprintln!("restore of {what}: HTTP {} {}", r.status, r.body);
    assert_eq!(r.status, 400, "{what}: {}", r.body);
    assert!(
        r.body.contains(says),
        "{what}: the refusal says {says:?}: {}",
        r.body
    );
    assert_up(addr, what);
    let after = held(addr);
    eprintln!("restore of {what}: the slot held {before} positions and holds {after}");
    assert_eq!(
        after, before,
        "{what}: the refused restore left the slot's positions"
    );
    let again = ask_timings(addr, "abcd")["cache_n"].as_u64();
    assert!(
        reused > Some(0),
        "{what}: the request reuses the slot's sequence: {reused:?}"
    );
    assert_eq!(
        again, reused,
        "{what}: the continued request reuses what it reused before"
    );
    ask(addr, "efgh");
    let good = slot(addr, "restore", "good.bin");
    assert_eq!(
        good.status, 200,
        "{what}: the good file after it: {}",
        good.body
    );
    assert_up(addr, &format!("{what}, then the good file"));
}

/// An empty slot's save on a drafting server is a 409 in the slot's words, whatever the window would
/// write, and the server stays up and takes a request, a save and a restore after it. Mutants: the
/// guard passes (the window's side is asked of an empty sequence); the refusal answers 500.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_an_empty_slots_save_on_a_drafting_server_is_a_409_and_the_server_stays_up() {
    let dir = fresh_dir("statefaults-drafted-empty");
    let addr = start_drafted(&dir, None);
    let save = slot(addr, "save", "empty.bin");
    eprintln!(
        "slot save on an empty slot of a drafting server: HTTP {} {}",
        save.status, save.body
    );
    assert_eq!(save.status, 409, "{}", save.body);
    assert!(save.body.contains("slot 0 holds nothing"), "{}", save.body);
    assert!(
        !dir.join("empty.bin").exists(),
        "no file under a refused save"
    );
    let c = post(
        addr,
        "/cache/save",
        &json!({"slot": 0, "name": "empty", "file": "empty"}),
    );
    eprintln!("cache save of an empty slot: HTTP {} {}", c.status, c.body);
    assert!(
        (400..500).contains(&c.status),
        "a cache save of an empty slot is the request's: {}",
        c.body
    );
    assert_up(addr, "an empty slot's save on a drafting server");
    ask(addr, "abcd");
    let saved = slot(addr, "save", "kept.bin");
    assert_eq!(saved.status, 200, "{}", saved.body);
    let restored = slot(addr, "restore", "kept.bin");
    assert_eq!(restored.status, 200, "{}", restored.body);
    drop_dir(&dir);
}

/// A state whose trailer is damaged is refused by name, a 400: its magic changed, its length longer
/// than the file, its length shorter than the side (bytes left between the target's and the side), a
/// length of 0 over a side, the file cut inside the side's body and inside the trailer. Each leaves
/// the server up and the session taking a request, and the good file restores after it. Mutants:
/// `split_side` reads a trailer whose magic differs; the length past the file not refused; the bytes
/// before the side not held empty.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_a_drafting_state_with_a_damaged_trailer_is_a_400_and_the_server_stays_up() {
    let dir = fresh_dir("statefaults-drafted-trailer");
    let (addr, good) = good_file(&dir);
    let n = good.len();
    let (_, side, len) = parts(&good);
    let no_side = "no draft side";
    // A state is read to memory and cut at its trailer before the engine is touched, so a length
    // that frames more or less than the side is told by the target's own length.
    let framed = "were taken as the target's";
    let with_len = |len: u64| {
        let mut b = good.clone();
        b[n - 16..n - 8].copy_from_slice(&len.to_le_bytes());
        b
    };
    let mut magic = good.clone();
    magic[n - 1] ^= 1;
    let cases: Vec<(&str, Vec<u8>, &str)> = vec![
        ("a magic changed", magic, no_side),
        (
            "a length longer than the file",
            with_len(n as u64 + 1),
            "a draft side of",
        ),
        ("a length of 2^63", with_len(1 << 63), "a draft side of"),
        (
            "a length shorter than the side",
            with_len(len as u64 - 1),
            framed,
        ),
        ("a length of 0", with_len(0), framed),
        (
            "a file cut inside the side's body",
            good[..n - 16 - 3].to_vec(),
            no_side,
        ),
        (
            "a file cut inside the trailer",
            good[..n - 5].to_vec(),
            no_side,
        ),
        (
            "a file cut where the side starts",
            good[..n - 16 - side.len()].to_vec(),
            "",
        ),
    ];
    for (what, bytes, says) in &cases {
        if *what == "a file cut where the side starts" {
            // A state of the target's alone is a plain state: the draft is left off and the request
            // after it is served, no refusal.
            std::fs::write(dir.join("plain.bin"), bytes).expect("write");
            let r = slot(addr, "restore", "plain.bin");
            assert_eq!(r.status, 200, "{what}: {}", r.body);
            assert_up(addr, what);
            continue;
        }
        refused_and_usable(addr, &dir, bytes, what, says);
    }
    drop_dir(&dir);
}

/// A side whose kind byte is missing or is none a draft writes is refused by name, a 400, and so is
/// a lookup side that ends inside its count, names more ids than it holds bytes for or than the
/// sequence has positions. A side of the other kind a draft writes (the MTP draft's, 1) is a good
/// state saved beside another draft: it restores with the lookup left empty, a 200. Mutants: an
/// unknown kind taken as no side; an empty side taken as none; the count not held against the bytes
/// or the positions; the other kind refused.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_a_drafting_state_whose_side_is_no_draft_side_is_a_400_and_the_server_stays_up() {
    let dir = fresh_dir("statefaults-drafted-kind");
    let (addr, good) = good_file(&dir);
    let count = |n: u32, ids: usize| {
        let mut b = vec![2u8];
        b.extend_from_slice(&n.to_le_bytes());
        b.extend(std::iter::repeat_n(7u8, 4 * ids));
        b
    };
    let cases: Vec<(&str, Vec<u8>, &str)> = vec![
        ("a side of no bytes", vec![], "a draft side of no bytes"),
        (
            "a side of kind 9",
            vec![9, 0, 0, 0, 0],
            "a draft side of kind 9",
        ),
        ("a side of kind 0", vec![0], "a draft side of kind 0"),
        (
            "a lookup side ending inside its count",
            vec![2, 0, 0],
            "ends inside its count",
        ),
        (
            "a lookup side of 5 ids and bytes for 1",
            count(5, 1),
            "a count of 5 ids",
        ),
        (
            "a lookup side of 1 id and bytes for 2",
            count(1, 2),
            "a count of 1 ids",
        ),
        (
            "a lookup side of 1000 ids on a sequence of 6",
            count(1000, 1000),
            "a count of 1000 ids",
        ),
    ];
    for (what, side, says) in &cases {
        refused_and_usable(addr, &dir, &with_side(&good, side), what, says);
    }
    // The MTP draft's kind byte: a good state, restored with no side.
    std::fs::write(dir.join("other.bin"), with_side(&good, &[1, 0, 0, 0])).expect("write");
    let r = slot(addr, "restore", "other.bin");
    eprintln!(
        "restore of a side of the other kind: HTTP {} {}",
        r.status, r.body
    );
    assert_eq!(r.status, 200, "{}", r.body);
    assert_up(addr, "a side of the other kind");
    ask(addr, "efgh");
    drop_dir(&dir);
}

/// A cache file's entry whose draft side is no side of this window (an engine wrote it: the file's
/// own digests hold) is refused at the load by name, a 409, and the server stays up and takes a
/// request; a file of good entries loads after it. Mutants: the side not checked at the load (the
/// entry is held and the restore of it later fails); the refusal answers 500.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_a_cache_file_entry_with_a_damaged_draft_side_is_refused_at_the_load() {
    let dir = fresh_dir("statefaults-drafted-cachefile");
    let save = |side: Option<Vec<u8>>, file: &str| {
        let addr = start_drafted(&dir, side);
        ask(addr, "abcd");
        let r = post(
            addr,
            "/cache/save",
            &json!({"slot": 0, "name": file, "file": file}),
        );
        assert_eq!(r.status, 200, "{}", r.body);
    };
    save(None, "good");
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("a side of no bytes", vec![]),
        ("a side of kind 9", vec![9, 0, 0, 0, 0]),
        ("a lookup side ending inside its count", vec![2, 0, 0]),
        ("a lookup side of 5 ids and bytes for 1", {
            let mut b = vec![2u8, 5, 0, 0, 0];
            b.extend_from_slice(&[7, 0, 0, 0]);
            b
        }),
    ];
    let reader = start_drafted(&dir, None);
    for (i, (what, side)) in cases.iter().enumerate() {
        let file = format!("bad{i}");
        save(Some(side.clone()), &file);
        let r = post(reader, "/cache/load", &json!({"file": file}));
        eprintln!(
            "cache load of an entry with {what}: HTTP {} {}",
            r.status, r.body
        );
        assert_eq!(r.status, 409, "{what}: {}", r.body);
        assert_up(reader, what);
        ask(reader, "efgh");
    }
    let r = post(reader, "/cache/load", &json!({"file": "good"}));
    assert_eq!(
        r.status, 200,
        "the good file after the refusals: {}",
        r.body
    );
    assert_up(reader, "a good file after the refusals");
    drop_dir(&dir);
}
