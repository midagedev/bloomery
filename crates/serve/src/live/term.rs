//! The terminal under the live view: the keys it reads (cbreak, the only
//! mode change), the alternate screen it draws on, and stderr held while the
//! view is open.
//!
//! [`arm`] keeps a copy of the terminal's settings and of stderr, then turns
//! off line editing and echo only: `Ctrl+C` still reaches the server's stop
//! handlers as before and a line written to stderr ends as before. While the
//! view is open ([`enter`]), stderr is a pipe whose lines a drain thread keeps
//! ([`Spill`]); the view draws on the copy, and [`leave`] puts stderr back and
//! writes the kept lines below a rule. Every way out puts the terminal back as
//! it was: [`leave`] and [`restore`] on the server's own paths, [`restore_raw`]
//! on a second interrupt and a panic, and on Unix a stop (`SIGTSTP`, undone
//! once the process continues or the stop is discarded).
//!
//! What differs by platform is in `sys`: termios and the job-control signals
//! on Unix, the console's modes and key events on Windows.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, Read};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, mpsc};
use std::time::Duration;

#[cfg(unix)]
#[path = "term/unix.rs"]
pub(super) mod sys;
#[cfg(windows)]
#[path = "term/windows.rs"]
pub(super) mod sys;

/// Switches to the alternate screen and hides the cursor.
pub(super) const ENTER: &[u8] = b"\x1b[?1049h\x1b[?25l";
/// Shows the cursor and switches back to the main screen.
const LEAVE: &[u8] = b"\x1b[?25h\x1b[?1049l";
/// DEC Synchronized Output: wraps a frame so terminals paint it atomically
/// without tearing or flicker; terminals that do not know mode 2026 ignore it.
const SYNC_START: &[u8] = b"\x1b[?2026h";
const SYNC_END: &[u8] = b"\x1b[?2026l";
/// How long closing the view waits for the drain to read what the pipe still
/// holds; longer only when a child kept the pipe open.
const DRAIN_WAIT: Duration = Duration::from_millis(500);

/// The terminal as stderr reached it when the keys were armed, not inherited
/// by a child: what the view draws on and what stderr is put back to.
static TTY: OnceLock<File> = OnceLock::new();
/// Whether the view is open: the alternate screen shown, stderr the pipe.
pub(super) static OPEN: AtomicBool = AtomicBool::new(false);
/// How many stops, continued or discarded, put the terminal back while the
/// view was open: the view enters again when it changes.
pub(super) static STOPS: AtomicU64 = AtomicU64::new(0);
/// The terminal was put back for good (the server ends, or a panic): no
/// setting is applied again.
pub(super) static GONE: AtomicBool = AtomicBool::new(false);

/// What decides whether a process takes keys ([`Seen::takes_keys`]).
#[derive(Clone, Copy, Debug)]
pub(super) struct Seen<'a> {
    /// `BLOOMERY_SCREEN`.
    pub(super) on: bool,
    pub(super) stdin_tty: bool,
    pub(super) stderr_tty: bool,
    /// The process is in the terminal's foreground group ([`foreground`]).
    pub(super) foreground: bool,
    /// `TERM`, `None` unset.
    pub(super) term: Option<&'a str>,
}

impl Seen<'_> {
    /// Whether the process may take keys: the screen on, stdin and stderr
    /// terminals, the process in the foreground (a background one that
    /// changes the settings is stopped by `SIGTTOU`), and a terminal that is
    /// not `dumb`.
    pub(super) fn takes_keys(self) -> bool {
        self.on && self.stdin_tty && self.stderr_tty && self.foreground && self.term != Some("dumb")
    }
}

/// Whether the process may read the terminal: on Unix, its group is the
/// terminal's foreground group (`false` when stdin is not the controlling
/// terminal); on Windows, which has no job control, whenever it has one.
pub(super) fn foreground() -> bool {
    sys::foreground()
}

/// Keeps the terminal's settings and a copy of stderr, takes the platform's
/// signals for the view, and applies cbreak.
pub(super) fn arm() -> io::Result<()> {
    let tty = sys::duplicate_stderr()?;
    let settings = sys::Settings::read()?;
    if TTY.set(tty).is_err() || sys::SETTINGS.set(settings).is_err() {
        return Err(io::Error::other(
            "the live view's keys are armed once a process",
        ));
    }
    apply();
    if !sys::applied() {
        return Err(io::Error::other("cbreak was not applied"));
    }
    sys::take_signals()?;
    Ok(())
}

/// Applies cbreak when the process is in the foreground and the terminal
/// was not put back for good. Async-signal-safe.
pub(super) fn apply() {
    sys::apply();
}

/// The terminal's columns and rows, read from the copy of stderr.
pub(super) fn size() -> Option<(usize, usize)> {
    TTY.get()
        .and_then(|t| os::terminal_size(t).ok())
        .map(|(columns, rows)| (usize::from(columns), usize::from(rows)))
}

/// Writes `bytes` to the terminal the view draws on.
pub(super) fn draw(bytes: &[u8]) -> io::Result<()> {
    let tty = TTY
        .get()
        .ok_or_else(|| io::Error::other("no terminal armed"))?;
    sys::write_tty(tty, bytes)
}

/// Writes one full frame atomically inside DEC Synchronized Output markers.
pub(super) fn draw_frame(bytes: &[u8]) -> io::Result<()> {
    let mut buf = Vec::with_capacity(SYNC_START.len() + bytes.len() + SYNC_END.len());
    buf.extend_from_slice(SYNC_START);
    buf.extend_from_slice(bytes);
    buf.extend_from_slice(SYNC_END);
    draw(&buf)
}

/// Sends `text` to the terminal's clipboard via OSC 52 (`\x1b]52;c;<b64>\x07`);
/// terminals that do not support OSC 52 ignore the sequence safely.
pub(super) fn copy_osc52(text: &str) -> io::Result<()> {
    let seq = format!("\x1b]52;c;{}\x07", base64_encode(text.as_bytes()));
    draw(seq.as_bytes())
}

/// Standard RFC 4648 base64 encoding for OSC 52 clipboard payloads.
fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(char::from(TABLE[((n >> 18) & 0x3f) as usize]));
        out.push(char::from(TABLE[((n >> 12) & 0x3f) as usize]));
        if chunk.len() > 1 {
            out.push(char::from(TABLE[((n >> 6) & 0x3f) as usize]));
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(char::from(TABLE[(n & 0x3f) as usize]));
        } else {
            out.push('=');
        }
    }
    out
}

/// Waits up to `ms` (forever when negative) for a byte on stdin; `Ok(None)`
/// when none came. A read that fails (`EIO` in the background) is an error.
pub(super) fn key(ms: i32) -> io::Result<Option<u8>> {
    sys::key(ms)
}

/// The pipe stderr is while the view is open: its write end, which [`enter`]
/// puts in place of stderr. Its read end belongs to the drain thread.
pub(super) struct Capture {
    w: io::PipeWriter,
    /// Disconnected once the drain thread has ended.
    drained: mpsc::Receiver<()>,
}

/// How many bytes of `bytes` end on a character boundary: all of them unless
/// they end inside a UTF-8 sequence that a later read completes.
fn complete_len(bytes: &[u8]) -> usize {
    let tail = bytes.len().saturating_sub(3);
    for at in (tail..bytes.len()).rev() {
        let b = bytes[at];
        let need = match b {
            0xc0..=0xdf => 2,
            0xe0..=0xef => 3,
            0xf0..=0xf7 => 4,
            0x80..=0xbf => continue,
            _ => return bytes.len(),
        };
        return if bytes.len() - at < need {
            at
        } else {
            bytes.len()
        };
    }
    bytes.len()
}

/// Makes the pipe and starts its drain thread: while the view is open it
/// keeps what arrives in [`SPILL`], after that it writes it to the terminal
/// (not through stderr, whose lock a write blocked on the pipe holds), until
/// every write end (a child's inherited stderr among them) is closed.
pub(super) fn capture() -> io::Result<Capture> {
    let (mut r, w) = io::pipe()?;
    let (ends, drained) = mpsc::channel::<()>();
    threads::helper::spawn_helper(
        "serve-live-err",
        threads::helper::Placement::Float,
        move || {
            let _ends = ends;
            let mut buf = [0u8; 4096];
            // The end of a read that a character straddles, for the next one,
            // where the terminal takes text rather than bytes.
            let mut carry: Vec<u8> = Vec::new();
            loop {
                let n = match r.read(&mut buf) {
                    Ok(0) => {
                        if !carry.is_empty() {
                            let _ = draw(&carry);
                        }
                        return;
                    }
                    Ok(n) => n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        eprintln!("bloomery-serve: live view: stderr pipe: {e}");
                        return;
                    }
                };
                let mut spill = spill();
                if spill.holding {
                    spill.take(&buf[..n]);
                } else {
                    let written = if sys::TEXT_WRITES {
                        carry.extend_from_slice(&buf[..n]);
                        let end = complete_len(&carry);
                        let result = draw(&carry[..end]);
                        carry.drain(..end);
                        result
                    } else {
                        draw(&buf[..n])
                    };
                    if let Err(e) = written {
                        drop(spill);
                        eprintln!("bloomery-serve: live view: stderr: {e}");
                        return;
                    }
                }
            }
        },
    )
    .map_err(io::Error::other)?;
    Ok(Capture { w, drained })
}

/// Opens the view on `cap`: stderr becomes its pipe, and the terminal shows
/// the alternate screen.
pub(super) fn enter(cap: &Capture) -> io::Result<()> {
    spill().holding = true;
    OPEN.store(true, Ordering::SeqCst);
    sys::redirect_stderr(&cap.w)?;
    draw(ENTER)
}

/// Closes the view: stderr and the main screen back, then the lines stderr
/// carried meanwhile, in order, below a rule (`utf8` draws it in UTF-8).
/// Writers to stderr wait until those lines are out, so none comes before
/// them.
pub(super) fn leave(cap: Capture, utf8: bool) -> io::Result<()> {
    let stderr = io::stderr();
    let _writers = stderr.lock();
    let tty = TTY
        .get()
        .ok_or_else(|| io::Error::other("no terminal armed"))?;
    sys::redirect_stderr(tty)?;
    draw(LEAVE)?;
    OPEN.store(false, Ordering::SeqCst);
    // With its last write end closed the drain reads what the pipe holds and
    // ends; a child that inherited the pipe keeps it open, and what it
    // writes later is forwarded.
    let Capture { w, drained } = cap;
    drop(w);
    let _ = drained.recv_timeout(DRAIN_WAIT);
    let mut spill = spill();
    spill.holding = false;
    let text = spill.flush(utf8);
    draw(text.as_bytes())
}

/// Puts the terminal back for good, the server's last act on it: the view
/// closed as [`leave`] does, the settings as they were.
pub(super) fn restore(cap: Option<Capture>, utf8: bool) -> io::Result<()> {
    GONE.store(true, Ordering::SeqCst);
    let left = match cap {
        Some(cap) => leave(cap, utf8),
        None => Ok(()),
    };
    restore_raw();
    left
}

/// The terminal back for a signal handler and a panic, on Unix without a lock
/// or an allocation: stderr and the main screen when the view is open, then the
/// settings. The lines the view held stay held.
pub(super) fn restore_raw() {
    let Some(tty) = TTY.get() else {
        return;
    };
    if OPEN.load(Ordering::SeqCst) {
        sys::redirect_stderr_raw(tty);
        sys::write_raw(tty, LEAVE);
    }
    sys::restore_settings();
}

/// The most lines [`Spill`] keeps; an older one is dropped for a newer.
const SPILL_LINES: usize = 2000;
/// The longest line it keeps whole: a longer run without a newline is kept
/// as lines of this many bytes.
const SPILL_LINE_BYTES: usize = 64 * 1024;

/// What stderr carried while the view was open.
#[derive(Default)]
pub(super) struct Spill {
    /// Whether the drain keeps what arrives, or writes it on.
    holding: bool,
    lines: VecDeque<String>,
    partial: Vec<u8>,
    /// Lines dropped for newer ones.
    dropped: usize,
}

static SPILL: Mutex<Spill> = Mutex::new(Spill {
    holding: false,
    lines: VecDeque::new(),
    partial: Vec::new(),
    dropped: 0,
});

fn spill() -> MutexGuard<'static, Spill> {
    SPILL.lock().unwrap_or_else(|e| e.into_inner())
}

/// A non-destructive copy of stderr lines captured while the live view is open,
/// together with the count of earlier lines dropped past [`SPILL_LINES`].
pub(super) fn spill_snapshot() -> (Vec<String>, usize) {
    let s = spill();
    let mut lines: Vec<String> = s.lines.iter().cloned().collect();
    if !s.partial.is_empty() {
        lines.push(String::from_utf8_lossy(&s.partial).into_owned());
    }
    (lines, s.dropped)
}

impl Spill {
    /// Keeps `bytes`, line by line.
    pub(super) fn take(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if b == b'\n' || self.partial.len() == SPILL_LINE_BYTES {
                let line = String::from_utf8_lossy(&self.partial).into_owned();
                self.partial.clear();
                if self.lines.len() == SPILL_LINES {
                    self.lines.pop_front();
                    self.dropped += 1;
                }
                self.lines.push_back(line);
            }
            if b != b'\n' {
                self.partial.push(b);
            }
        }
    }

    /// What it kept, emptied: nothing when it kept nothing, else a rule,
    /// the count of lines dropped, then the lines.
    pub(super) fn flush(&mut self, utf8: bool) -> String {
        if self.lines.is_empty() && self.partial.is_empty() && self.dropped == 0 {
            return String::new();
        }
        let rule = if utf8 { "──" } else { "--" };
        let mut out = format!("{rule} stderr while the live view was open {rule}\n");
        if self.dropped > 0 {
            out.push_str(&format!(
                "({} earlier lines were dropped: the view keeps the last {SPILL_LINES})\n",
                self.dropped
            ));
        }
        for line in self.lines.drain(..) {
            out.push_str(&line);
            out.push('\n');
        }
        if !self.partial.is_empty() {
            out.push_str(&String::from_utf8_lossy(&self.partial));
            out.push('\n');
            self.partial.clear();
        }
        self.dropped = 0;
        out
    }
}

/// Puts the terminal back from the panic hook: [`restore_raw`], then the
/// held lines when their lock is free.
pub(super) fn restore_on_panic(utf8: bool) {
    GONE.store(true, Ordering::SeqCst);
    let open = OPEN.load(Ordering::SeqCst);
    restore_raw();
    OPEN.store(false, Ordering::SeqCst);
    if open && let Ok(mut spill) = SPILL.try_lock() {
        spill.holding = false;
        let text = spill.flush(utf8);
        if let Err(e) = draw(text.as_bytes()) {
            eprintln!("bloomery-serve: live view: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{SPILL_LINE_BYTES, SPILL_LINES, Seen, Spill, complete_len};

    /// The keys are taken only with the screen on, both stdin and stderr
    /// terminals, the process in the foreground and a terminal not `dumb`.
    #[test]
    fn keys_need_every_condition() {
        let all = Seen {
            on: true,
            stdin_tty: true,
            stderr_tty: true,
            foreground: true,
            term: Some("xterm"),
        };
        assert!(all.takes_keys());
        assert!(Seen { term: None, ..all }.takes_keys());
        for seen in [
            Seen { on: false, ..all },
            Seen {
                stdin_tty: false,
                ..all
            },
            Seen {
                stderr_tty: false,
                ..all
            },
            Seen {
                foreground: false,
                ..all
            },
            Seen {
                term: Some("dumb"),
                ..all
            },
        ] {
            assert!(!seen.takes_keys(), "{seen:?}");
        }
    }

    /// The held lines come back in order below the rule, a line without its
    /// newline last; past the bound the oldest go and one line counts them.
    #[test]
    fn the_spill_keeps_order_and_names_what_it_dropped() {
        let mut s = Spill::default();
        assert_eq!(s.flush(true), "", "nothing held, nothing written");
        s.take(b"one\ntw");
        s.take(b"o\nthree");
        assert_eq!(
            s.flush(false),
            "-- stderr while the live view was open --\none\ntwo\nthree\n"
        );
        for i in 0..SPILL_LINES + 3 {
            s.take(format!("{i}\n").as_bytes());
        }
        let text = s.flush(true);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[1],
            format!("(3 earlier lines were dropped: the view keeps the last {SPILL_LINES})")
        );
        assert_eq!(lines[2], "3");
        assert_eq!(
            lines.last().copied(),
            Some(&*format!("{}", SPILL_LINES + 2))
        );
        assert_eq!(lines.len(), SPILL_LINES + 2);
        assert_eq!(s.flush(true), "", "a flush empties it");

        s.take(&vec![b'x'; SPILL_LINE_BYTES]);
        assert!(s.lines.is_empty(), "the exact bound stays one partial line");
        assert_eq!(s.flush(false).lines().count(), 2, "the rule and one line");
        s.take(&vec![b'x'; SPILL_LINE_BYTES + 1]);
        let text = s.flush(false);
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 3, "the rule and two lines");
        assert_eq!(lines[1], "x".repeat(SPILL_LINE_BYTES));
        assert_eq!(lines[2], "x");
    }

    /// A read cut inside a character holds that character's start back; text
    /// that ends on a boundary, or bytes that are not UTF-8, are all taken.
    #[test]
    fn a_read_that_cuts_a_character_holds_its_start_back() {
        let text = "a\u{e9}\u{20ac}\u{1f600}".as_bytes();
        assert_eq!(text.len(), 1 + 2 + 3 + 4);
        assert_eq!(complete_len(text), text.len());
        for cut in 0..=text.len() {
            let kept = complete_len(&text[..cut]);
            assert!(kept <= cut && cut - kept < 4, "cut {cut} kept {kept}");
            assert!(
                std::str::from_utf8(&text[..kept]).is_ok(),
                "cut {cut} kept {kept}"
            );
        }
        assert_eq!(complete_len(b""), 0);
        assert_eq!(complete_len(b"plain"), 5);
        assert_eq!(complete_len(&[0x61, 0xff, 0xfe]), 3, "not UTF-8: taken");
        assert_eq!(
            complete_len(&[0x80, 0x80, 0x80, 0x80]),
            4,
            "stray continuation bytes"
        );
    }

    /// Standard RFC 4648 base64 test vectors used for OSC 52 clipboard payloads.
    #[test]
    fn base64_matches_rfc4648_vectors() {
        assert_eq!(super::base64_encode(b""), "");
        assert_eq!(super::base64_encode(b"f"), "Zg==");
        assert_eq!(super::base64_encode(b"fo"), "Zm8=");
        assert_eq!(super::base64_encode(b"foo"), "Zm9v");
        assert_eq!(super::base64_encode(b"foobar"), "Zm9vYmFy");
    }
}
