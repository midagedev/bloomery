//! The live view: while the server serves, `d` opens a view of what it is
//! doing on the terminal's alternate screen, and `q` or `Esc` closes it; the
//! server serves on throughout, and `Ctrl+C` stops it from either screen.
//!
//! It takes keys only where a person can press them and nothing else is
//! disturbed ([`term::Seen::takes_keys`]): `BLOOMERY_SCREEN` on ([`enable`]), stdin
//! and stderr terminals, the process in the terminal's foreground group,
//! and a terminal that is not `dumb`. Elsewhere it changes nothing and no
//! screen names its key. While it is closed its thread waits on stdin and
//! does nothing else; while it is open it draws a frame every
//! [`ACTIVE_REDRAW_MS`] while active ([`IDLE_REDRAW_MS`] while idle) from a
//! copy of the server's state, every lock held only to copy ([`view::Now`]).
//!
//! The terminal is the view's to put back on every way out ([`term`]):
//! `q`, the orderly stop ([`restore`], first thing in its exit), an error that
//! ends the server, a second interrupt ([`restore_from_signal`]), a stop and
//! continue (`Ctrl+Z`, `fg`), and a panic. Any panic disables the view and
//! its keys for the rest of the process, even when the server catches it
//! and keeps serving.

mod parts;
#[cfg(all(test, unix))]
#[path = "../../tests/common/process.rs"]
mod process;
mod ring;
mod term;
mod view;

use std::collections::VecDeque;
use std::io::{self, IsTerminal};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

pub(crate) use ring::{Ending, Finished, Ring};
pub(crate) use view::{Now, Phase, Slot, Status};

use crate::screen::{self, Marks, Style};
use term::Capture;
use view::{Fixed, ViewState};

/// How often the open view draws a frame when active or idle, in milliseconds.
const ACTIVE_REDRAW_MS: i32 = 200;
const IDLE_REDRAW_MS: i32 = 500;
/// How far back a decoding slot's rate looks: long enough to span several
/// steps of a draft that adds a few tokens at a time.
const RATE_WINDOW: Duration = Duration::from_secs(2);
/// How many live decode throughput samples to keep for the sparkline.
const SPARK_SAMPLES: usize = 48;
/// How long a transient confirmation toast stays visible in the header.
const NOTICE_TTL: Duration = Duration::from_secs(3);
/// Lines scrolled by Page Up / Page Down (or Ctrl+U / Ctrl+D).
const PAGE_STEP: usize = 10;
/// Requests jumped by Page Up / Page Down on the Requests tab.
const REQ_PAGE_STEP: usize = 5;

/// Parsed escape sequence after an initial `Esc` (`0x1b`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seq {
    Up,
    Down,
    Right,
    Left,
    ShiftTab,
    PageUp,
    PageDown,
    Home,
    End,
    Other,
}
/// How long an `Esc` waits for the rest of an arrow key's sequence.
const ESC_MS: i32 = 30;
/// How long the view's thread waits before it looks again while the process
/// is in the background.
const BACKGROUND: Duration = Duration::from_millis(300);

/// `BLOOMERY_SCREEN` as the seat read it.
static ON: AtomicBool = AtomicBool::new(false);

/// Whether the keys were armed ([`start`]): what [`restore`] puts back.
static ARMED: AtomicBool = AtomicBool::new(false);

/// The pipe stderr is while the view is open; its lock also orders the
/// frames, the view's opening and closing, and [`restore`].
static CAPTURE: Mutex<Option<Capture>> = Mutex::new(None);

fn capture() -> MutexGuard<'static, Option<Capture>> {
    CAPTURE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Turns the live view on or off for this process: a seat's
/// `BLOOMERY_SCREEN`, which the start screen's arming also passes here.
pub fn enable(on: bool) {
    ON.store(on, Ordering::SeqCst);
}

/// Whether the server takes the view's keys ([`term::Seen::takes_keys`]).
pub(crate) fn keys() -> bool {
    let term = Style::term();
    term::Seen {
        on: ON.load(Ordering::SeqCst),
        stdin_tty: io::stdin().is_terminal(),
        stderr_tty: io::stderr().is_terminal(),
        foreground: term::foreground(),
        term: term.as_deref(),
    }
    .takes_keys()
}

/// Arms the keys and starts the view's thread for the server listening on
/// `addr` serving `model`, which lists `routes`, checks API keys when
/// `keyed` and reads its state from `now`. Called once [`keys`] said yes; a
/// failure leaves the terminal as it was.
pub(crate) fn start(
    addr: SocketAddr,
    model: String,
    routes: Vec<(&'static str, &'static str)>,
    keyed: bool,
    now: Box<dyn Fn() -> Now + Send>,
) -> io::Result<()> {
    let style = Style::of_terminal();
    let records = screen::records();
    let fixed = Fixed {
        addr,
        model,
        keyed,
        since: Instant::now(),
        facts: screen::facts(&records, Marks::of(style)),
        records,
        routes,
    };
    term::arm()?;
    ARMED.store(true, Ordering::SeqCst);
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        term::restore_on_panic(style.utf8);
        previous(info);
    }));
    let mut v = Live {
        fixed,
        now,
        style,
        state: ViewState {
            log_follow: true,
            ..ViewState::default()
        },
        stops: 0,
        active: false,
        seen: VecDeque::new(),
        decode_ring: VecDeque::with_capacity(SPARK_SAMPLES),
        frozen: None,
        notice_until: None,
    };
    threads::helper::spawn_helper("serve-live", threads::helper::Placement::Float, move || {
        v.run();
    })
    .map_err(io::Error::other)
    .inspect_err(|_| restore())?;
    Ok(())
}

/// Puts the terminal back for good: the view closed (stderr back, the lines
/// it held written below a rule) and the settings as they were. Nothing in a
/// process whose keys were never armed.
pub(crate) fn restore() {
    if !ARMED.load(Ordering::SeqCst) {
        return;
    }
    let utf8 = Style::of_terminal().utf8;
    // Held through the restore, so a `d` pressed meanwhile cannot open the
    // view after it.
    let mut slot = capture();
    if let Err(e) = term::restore(slot.take(), utf8) {
        eprintln!("bloomery-serve: live view: putting the terminal back: {e}");
    }
}

/// [`restore`] for a signal handler: async-signal-safe, the lines the view
/// held left unwritten.
pub(crate) fn restore_from_signal() {
    term::restore_raw();
}

/// Page scroll step for `tab`: requests move by [`REQ_PAGE_STEP`], other
/// tabs by [`PAGE_STEP`].
fn page_step(tab: view::Tab) -> usize {
    if tab == view::Tab::Requests {
        REQ_PAGE_STEP
    } else {
        PAGE_STEP
    }
}

/// The view's thread: the keys, and the frames while the view is open.
struct Live {
    fixed: Fixed,
    now: Box<dyn Fn() -> Now + Send>,
    style: Style,
    state: ViewState,
    /// The stops ([`term::STOPS`]) the view entered again after.
    stops: u64,
    /// Whether any slot was actively running on the last drawn frame.
    active: bool,
    /// The slots at the frames of the last [`RATE_WINDOW`] and when they
    /// were copied, oldest first: what a decoding slot's rate is measured from.
    seen: VecDeque<(Instant, Vec<Slot>)>,
    /// Recent aggregate decode throughput samples (tok/s) for the sparkline.
    decode_ring: VecDeque<f64>,
    /// Frozen state snapshot held while the user paused the live view.
    frozen: Option<Now>,
    /// When the transient status notice should clear.
    notice_until: Option<Instant>,
}

impl Live {
    fn run(&mut self) {
        loop {
            if term::GONE.load(Ordering::SeqCst) {
                return;
            }
            if !term::foreground() {
                std::thread::sleep(BACKGROUND);
                continue;
            }
            term::apply();
            let open = capture().is_some();
            let timeout = if !open {
                -1
            } else if self.active && !self.state.paused {
                ACTIVE_REDRAW_MS
            } else {
                IDLE_REDRAW_MS
            };
            match term::key(timeout) {
                Ok(Some(b)) => self.press(b),
                Ok(None) => {}
                Err(_) if !term::foreground() => continue,
                Err(e) => {
                    restore();
                    eprintln!("bloomery-serve: live view: keys: {e}; the view is off");
                    return;
                }
            }
            self.draw();
        }
    }

    /// Acts on the key `b`: `d` opens the view; while open, supports tab
    /// switching, scrolling, Requests cursor selection, Logs auto-follow,
    /// pause/resume, OSC 52 copy on Connect, and `?` shortcut help.
    fn press(&mut self, b: u8) {
        let open = capture().is_some();
        if !open {
            if b == screen::LIVE_KEY.as_bytes()[0] {
                self.open();
            }
            return;
        }
        if self.state.help {
            match b {
                b'?' | b'q' => self.state.help = false,
                0x1b if self.sequence().is_none() => self.state.help = false,
                _ => {}
            }
            return;
        }
        let tabs = self.fixed.tabs();
        let n_tabs = tabs.len();
        let current_tab = tabs[self.state.tab.min(n_tabs - 1)];
        match b {
            b'q' => self.close(),
            b'?' => self.state.help = true,
            b'p' | b' ' => {
                self.state.paused = !self.state.paused;
                if !self.state.paused {
                    self.frozen = None;
                }
            }
            0x1b => match self.sequence() {
                None => self.close(),
                Some(Seq::Up) => self.move_up(current_tab, 1),
                Some(Seq::Down) => self.move_down(current_tab, 1),
                Some(Seq::PageUp) => self.move_up(current_tab, page_step(current_tab)),
                Some(Seq::PageDown) => self.move_down(current_tab, page_step(current_tab)),
                Some(Seq::Home) => self.jump_top(current_tab),
                Some(Seq::End) => self.jump_bottom(current_tab),
                Some(Seq::Right) => self.pick((self.state.tab + 1) % n_tabs),
                Some(Seq::Left) | Some(Seq::ShiftTab) => {
                    self.pick((self.state.tab + n_tabs - 1) % n_tabs);
                }
                Some(Seq::Other) => {}
            },
            b'k' => self.move_up(current_tab, 1),
            b'j' => self.move_down(current_tab, 1),
            0x15 => self.move_up(current_tab, page_step(current_tab)),
            0x04 => self.move_down(current_tab, page_step(current_tab)),
            b'g' => self.jump_top(current_tab),
            b'G' => self.jump_bottom(current_tab),
            b'f' if current_tab == view::Tab::Logs => {
                self.state.log_follow = !self.state.log_follow;
            }
            b'c' if current_tab == view::Tab::Connect => {
                self.copy_text(&self.fixed.curl_command(), "copied curl command");
            }
            b'C' if current_tab == view::Tab::Connect => {
                let url = format!("{}/v1", self.fixed.url());
                self.copy_text(&url, "copied base URL");
            }
            b'l' | b'\t' => self.pick((self.state.tab + 1) % n_tabs),
            b'h' => self.pick((self.state.tab + n_tabs - 1) % n_tabs),
            b'1'..=b'9' if usize::from(b - b'1') < n_tabs => self.pick(usize::from(b - b'1')),
            _ => {}
        }
    }

    fn move_up(&mut self, tab: view::Tab, step: usize) {
        if tab == view::Tab::Requests {
            self.state.req_selected = self.state.req_selected.saturating_sub(step);
            self.state.req_pinned = None;
        } else {
            self.state.scroll = self.state.scroll.saturating_sub(step);
            if tab == view::Tab::Logs {
                self.state.log_follow = false;
            }
        }
    }

    fn move_down(&mut self, tab: view::Tab, step: usize) {
        if tab == view::Tab::Requests {
            self.state.req_selected = self.state.req_selected.saturating_add(step);
            self.state.req_pinned = None;
        } else {
            self.state.scroll = self.state.scroll.saturating_add(step);
        }
    }

    fn jump_top(&mut self, tab: view::Tab) {
        if tab == view::Tab::Requests {
            self.state.req_selected = 0;
            self.state.req_pinned = None;
        } else {
            self.state.scroll = 0;
            if tab == view::Tab::Logs {
                self.state.log_follow = false;
            }
        }
    }

    fn jump_bottom(&mut self, tab: view::Tab) {
        if tab == view::Tab::Requests {
            self.state.req_selected = usize::MAX;
            self.state.req_pinned = None;
        } else {
            self.state.scroll = usize::MAX;
            if tab == view::Tab::Logs {
                self.state.log_follow = true;
            }
        }
    }

    fn copy_text(&mut self, text: &str, label: &str) {
        match term::copy_osc52(text) {
            Ok(()) => {
                self.state.notice = Some(label.to_owned());
                self.notice_until = Some(Instant::now() + NOTICE_TTL);
            }
            Err(e) => {
                eprintln!("bloomery-serve: live view: clipboard copy: {e}");
                self.state.notice = Some(format!("copy failed: {e}"));
                self.notice_until = Some(Instant::now() + NOTICE_TTL);
            }
        }
    }

    /// Parses the CSI or SS3 sequence following an initial `Esc` byte,
    /// returning `None` for a lone `Esc`.
    fn sequence(&self) -> Option<Seq> {
        parse_sequence(|| term::key(ESC_MS).ok().flatten())
    }

    fn pick(&mut self, tab: usize) {
        self.state.tab = tab;
        self.state.scroll = 0;
    }

    fn open(&mut self) {
        let mut slot = capture();
        if term::GONE.load(Ordering::SeqCst) {
            return;
        }
        let cap = match term::capture() {
            Ok(cap) => cap,
            Err(e) => {
                eprintln!("bloomery-serve: live view: cannot open: {e}");
                return;
            }
        };
        self.stops = term::STOPS.load(Ordering::SeqCst);
        self.seen.clear();
        self.decode_ring.clear();
        self.frozen = None;
        self.notice_until = None;
        self.state.decode_history.clear();
        self.state.paused = false;
        self.state.help = false;
        self.state.notice = None;
        self.state.req_selected = 0;
        self.state.req_pinned = None;
        self.state.logs_count = 0;
        self.state.logs.clear();
        self.state.logs_dropped = 0;
        self.state.log_follow = true;
        match term::enter(&cap) {
            Ok(()) => *slot = Some(cap),
            Err(e) => {
                if let Err(back) = term::leave(cap, self.style.utf8) {
                    eprintln!("bloomery-serve: live view: closing: {back}");
                }
                eprintln!("bloomery-serve: live view: cannot open: {e}");
            }
        }
    }

    fn close(&mut self) {
        let Some(cap) = capture().take() else {
            return;
        };
        if let Err(e) = term::leave(cap, self.style.utf8) {
            eprintln!("bloomery-serve: live view: closing: {e}");
        }
    }

    /// Samples a frame's state (filling live decode rates and sparkline
    /// history); when paused, freezes the first sampled frame with its rates
    /// intact instead of dropping them.
    fn sample_now(&mut self, at: Instant) -> Now {
        if self.state.paused
            && let Some(snap) = &self.frozen
        {
            return snap.clone();
        }
        let mut now = (self.now)();
        while self
            .seen
            .front()
            .is_some_and(|(then, _)| at.duration_since(*then) > RATE_WINDOW)
        {
            self.seen.pop_front();
        }
        if let Some((then, before)) = self.seen.front() {
            now.rates = view::rates(before, &now.slots, at.duration_since(*then));
            let total: f64 = now.rates.iter().flatten().sum();
            if total > 0.0 || !self.decode_ring.is_empty() {
                if self.decode_ring.len() == SPARK_SAMPLES {
                    self.decode_ring.pop_front();
                }
                self.decode_ring.push_back(total);
                self.state.decode_history = self.decode_ring.iter().copied().collect();
            }
        }
        self.seen.push_back((at, now.slots.clone()));
        self.state.tick = self.state.tick.wrapping_add(1);
        if self.state.paused {
            self.frozen = Some(now.clone());
        }
        now
    }

    /// A frame of the open view, after entering again when a stop put the
    /// terminal back meanwhile.
    fn draw(&mut self) {
        if !term::foreground() || capture().is_none() {
            return;
        }
        let at = Instant::now();
        if self.notice_until.is_some_and(|until| at >= until) {
            self.notice_until = None;
            self.state.notice = None;
        }
        let now = self.sample_now(at);
        let tabs = self.fixed.tabs();
        let current_tab = tabs[self.state.tab.min(tabs.len() - 1)];
        if !self.state.paused {
            if current_tab == view::Tab::Logs {
                let (logs, logs_dropped) = term::spill_snapshot();
                self.state.logs_count = logs.len();
                self.state.logs = logs;
                self.state.logs_dropped = logs_dropped;
            } else {
                self.state.logs_count = term::spill_len();
            }
        } else if current_tab == view::Tab::Logs && self.state.logs.is_empty() {
            let (logs, logs_dropped) = term::spill_snapshot();
            self.state.logs_count = logs.len();
            self.state.logs = logs;
            self.state.logs_dropped = logs_dropped;
        }
        let slot = capture();
        let Some(cap) = slot.as_ref() else {
            return;
        };
        let stops = term::STOPS.load(Ordering::SeqCst);
        if stops != self.stops {
            self.stops = stops;
            if let Err(e) = term::enter(cap) {
                eprintln!("bloomery-serve: live view: entering again: {e}");
            }
        }
        let Some((columns, rows)) = term::size() else {
            if let Err(e) = term::draw(b"\x1b[H\x1b[Jterminal size unavailable\r\n") {
                eprintln!("bloomery-serve: live view: drawing: {e}");
            }
            return;
        };
        self.active = now
            .slots
            .iter()
            .any(|s| matches!(s.phase, Phase::Prefill | Phase::Decode));
        let rendered = view::frame(&now, &self.fixed, &self.state, self.style, columns, rows);
        self.state.scroll = rendered.scroll;
        self.state.req_selected = rendered.req_selected;
        self.state.req_pinned = rendered.req_pinned;
        if let Err(e) = term::draw_frame(rendered.ansi.as_bytes()) {
            eprintln!("bloomery-serve: live view: drawing: {e}");
        }
    }
}

/// Parses a CSI (`ESC [ ...`) or SS3 (`ESC O ...`) sequence from `next`,
/// returning `None` for a lone `Esc`. Only exact tilde key codes (`1~`/`7~`
/// Home, `4~`/`8~` End, `5~` PgUp, `6~` PgDn) match; function keys such as
/// `[15~` or modified sequences such as `[1;5A` return `Some(Seq::Other)`.
fn parse_sequence(mut next: impl FnMut() -> Option<u8>) -> Option<Seq> {
    let lead = next()?;
    if lead == b'O' {
        return Some(match next() {
            Some(b'A') => Seq::Up,
            Some(b'B') => Seq::Down,
            Some(b'C') => Seq::Right,
            Some(b'D') => Seq::Left,
            Some(b'H') => Seq::Home,
            Some(b'F') => Seq::End,
            _ => Seq::Other,
        });
    }
    if lead != b'[' {
        return Some(Seq::Other);
    }
    let Some(first) = next() else {
        return Some(Seq::Other);
    };
    Some(match first {
        b'A' => Seq::Up,
        b'B' => Seq::Down,
        b'C' => Seq::Right,
        b'D' => Seq::Left,
        b'Z' => Seq::ShiftTab,
        b'H' => Seq::Home,
        b'F' => Seq::End,
        b'0'..=b'9' => {
            let mut params = [0u8; 8];
            params[0] = first;
            let mut len = 1usize;
            let mut final_byte = None;
            for _ in 0..8 {
                match next() {
                    Some(b @ (b'0'..=b'9' | b';')) => {
                        if len < params.len() {
                            params[len] = b;
                            len += 1;
                        }
                    }
                    Some(b) => {
                        final_byte = Some(b);
                        break;
                    }
                    None => break,
                }
            }
            if final_byte == Some(b'~') {
                match &params[..len] {
                    b"1" | b"7" => Seq::Home,
                    b"4" | b"8" => Seq::End,
                    b"5" => Seq::PageUp,
                    b"6" => Seq::PageDown,
                    _ => Seq::Other,
                }
            } else {
                Seq::Other
            }
        }
        _ => Seq::Other,
    })
}

#[cfg(test)]
mod unit_tests {
    use std::collections::VecDeque;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use super::{Live, Now, Phase, Seq, Slot, Status, parse_sequence};
    use crate::live::view::{Fixed, ViewState};
    use crate::screen::Style;

    fn parse(bytes: &[u8]) -> Option<Seq> {
        let mut it = bytes.iter().copied();
        parse_sequence(|| it.next())
    }

    /// Exact CSI/SS3 key sequences map to their actions while function keys
    /// (`[15~`) and modified arrows (`[1;5A`) stay `Seq::Other`.
    #[test]
    fn parse_sequence_matches_exact_keys_only() {
        assert_eq!(parse(b""), None);
        assert_eq!(parse(b"[A"), Some(Seq::Up));
        assert_eq!(parse(b"[B"), Some(Seq::Down));
        assert_eq!(parse(b"[C"), Some(Seq::Right));
        assert_eq!(parse(b"[D"), Some(Seq::Left));
        assert_eq!(parse(b"[Z"), Some(Seq::ShiftTab));
        assert_eq!(parse(b"[H"), Some(Seq::Home));
        assert_eq!(parse(b"[F"), Some(Seq::End));
        assert_eq!(parse(b"OA"), Some(Seq::Up));
        assert_eq!(parse(b"OH"), Some(Seq::Home));
        assert_eq!(parse(b"OF"), Some(Seq::End));
        assert_eq!(parse(b"[1~"), Some(Seq::Home));
        assert_eq!(parse(b"[7~"), Some(Seq::Home));
        assert_eq!(parse(b"[4~"), Some(Seq::End));
        assert_eq!(parse(b"[8~"), Some(Seq::End));
        assert_eq!(parse(b"[5~"), Some(Seq::PageUp));
        assert_eq!(parse(b"[6~"), Some(Seq::PageDown));
        assert_eq!(parse(b"[15~"), Some(Seq::Other), "F5 must not jump Home");
        assert_eq!(parse(b"[17~"), Some(Seq::Other), "F6 must not jump Home");
        assert_eq!(parse(b"[1;5A"), Some(Seq::Other), "Ctrl+Up stays Other");
        assert_eq!(parse(b"x"), Some(Seq::Other));
    }

    /// Pausing during decode freezes a snapshot that still carries live
    /// decode rates instead of replacing them with an empty `rates` vector.
    #[test]
    fn pause_freezes_snapshot_with_live_rates() {
        let decoded = Arc::new(AtomicUsize::new(10));
        let d_clone = Arc::clone(&decoded);
        let mut live = Live {
            fixed: Fixed {
                addr: "127.0.0.1:8080".parse().unwrap(),
                model: "mock".to_owned(),
                keyed: false,
                since: Instant::now(),
                records: Vec::new(),
                facts: None,
                routes: Vec::new(),
            },
            now: Box::new(move || Now {
                status: Status::Ready,
                slots: vec![Slot {
                    phase: Phase::Decode,
                    n_past: 100,
                    task: 1,
                    n_decoded: d_clone.load(Ordering::SeqCst),
                }],
                rates: Vec::new(),
                queued: 0,
                room: 1024,
                prompt_rate: 0.0,
                decode_rate: 0.0,
                cached: 0,
                evaluated: 0,
                requests: Vec::new(),
            }),
            style: Style {
                color: false,
                truecolor: false,
                utf8: true,
            },
            state: ViewState::default(),
            stops: 0,
            active: false,
            seen: VecDeque::new(),
            decode_ring: VecDeque::new(),
            frozen: None,
            notice_until: None,
        };
        let t0 = Instant::now();
        let _ = live.sample_now(t0);
        decoded.store(35, Ordering::SeqCst);
        live.state.paused = true;
        let frozen = live.sample_now(t0 + Duration::from_millis(500));
        assert_eq!(
            frozen.rates,
            vec![Some(50.0)],
            "first paused snapshot must preserve live decode rates"
        );
        decoded.store(99, Ordering::SeqCst);
        let again = live.sample_now(t0 + Duration::from_secs(1));
        assert_eq!(again.slots[0].n_decoded, 35, "snapshot remains frozen");
        assert_eq!(again.rates, vec![Some(50.0)], "frozen rates remain intact");
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::io::{Read, Write};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::process::CommandExt;
    use std::process::Command;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    /// The child's server: the mock engine, the live view on, run as a seat
    /// runs it.
    fn child() -> ! {
        // SAFETY: report is an `extern "C" fn()` that lives as long as the process.
        assert_eq!(unsafe { libc::atexit(report) }, 0);
        // A stop must leave cbreak in force without interrupting the key
        // wait, so `SIGTSTP` goes to a thread other than the keys' one: the
        // parked thread takes it, and every thread the server starts
        // inherits the block below.
        threads::helper::spawn_helper("live-test-stop", threads::helper::Placement::Float, || {
            loop {
                std::thread::park();
            }
        })
        .unwrap();
        let tstp = super::term::sys::only(libc::SIGTSTP);
        // SAFETY: tstp is read by the call; the old mask is not asked for.
        let rc = unsafe { libc::pthread_sigmask(libc::SIG_BLOCK, &tstp, std::ptr::null_mut()) };
        assert_eq!(rc, 0);
        super::enable(true);
        let config = crate::ServerConfig {
            model_alias: "mock".to_owned(),
            model_path: "mock.gguf".to_owned(),
            chat_template: "{%- for m in messages %}{{ m.content }}{%- endfor %}".to_owned(),
            chat_preparation: None,
            sampler: None,
            fatal_linger: crate::FATAL_LINGER,
            slot_save_path: None,
            api_keys: crate::flag::ApiKeys::default(),
        };
        let server =
            crate::Server::bind("127.0.0.1:0", Box::new(crate::MockEngine::new(64)), config)
                .expect("bind");
        let e = server.run();
        panic!("the server ended: {e}");
    }

    /// The terminal's settings as the process exits, on stdout: what the
    /// exit left them as, read before the terminal can go with the process.
    extern "C" fn report() {
        let t = termios(libc::STDIN_FILENO);
        let line = format!(
            "settings at exit: {:x} {:x} {:x} {:x} {:x?}\n",
            t.c_iflag, t.c_oflag, t.c_cflag, t.c_lflag, t.c_cc
        );
        // SAFETY: line is a live buffer of its length.
        unsafe { libc::write(libc::STDOUT_FILENO, line.as_ptr().cast(), line.len()) };
    }

    fn termios(fd: libc::c_int) -> libc::termios {
        // SAFETY: an all-zero termios is a valid value for tcgetattr to fill.
        let mut t: libc::termios = unsafe { std::mem::zeroed() };
        // SAFETY: fd is an open terminal and t a writable termios.
        assert_eq!(unsafe { libc::tcgetattr(fd, &mut t) }, 0);
        t
    }

    /// The live view on a terminal the server controls: the key named once
    /// the server listens (no start screen was drawn), cbreak in force, `d`
    /// opening the alternate screen with the Overview, a `Ctrl+Z` leaving and
    /// entering it again, `q` closing it, a `Ctrl+Z` with it closed, `d`
    /// again and `Ctrl+C` stopping the server the orderly way with the view
    /// closed first, and the terminal's settings at the exit as they were
    /// before the start.
    #[test]
    fn a_terminal_opens_and_closes_the_view_and_gets_its_settings_back() {
        if std::env::var_os("LIVE_PTY_CHILD").is_some() {
            child();
        }
        let (mut master, mut slave) = (-1, -1);
        let mut size = libc::winsize {
            ws_row: 40,
            ws_col: 100,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        // SAFETY: both fd outputs and the initialized window size live through the call; the
        // other pointers are null.
        let rc = unsafe {
            libc::openpty(
                &mut master,
                &mut slave,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &raw mut size,
            )
        };
        assert_eq!(rc, 0);
        // SAFETY: openpty succeeded and transferred ownership of this distinct master fd.
        let master = unsafe { std::fs::File::from_raw_fd(master) };
        // SAFETY: openpty succeeded and transferred ownership of this distinct slave fd.
        let slave = unsafe { std::fs::File::from_raw_fd(slave) };
        let before = termios(slave.as_raw_fd());
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args([
            "--exact",
            "live::tests::a_terminal_opens_and_closes_the_view_and_gets_its_settings_back",
            "--nocapture",
        ])
        .env("LIVE_PTY_CHILD", "1")
        .env("TERM", "xterm")
        .env("LC_ALL", "C")
        .stdin(slave.try_clone().unwrap())
        .stdout(slave.try_clone().unwrap())
        .stderr(slave.try_clone().unwrap());
        // SAFETY: between fork and exec the closure makes only async-signal-safe calls:
        // a new session, then the terminal on fd 0 its controlling terminal.
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() < 0 || libc::ioctl(0, libc::TIOCSCTTY as _, 0) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let mut child = super::process::Reaped(cmd.spawn().unwrap());

        let (tx, rx) = mpsc::channel();
        let mut reader = master.try_clone().unwrap();
        threads::helper::spawn_helper(
            "live-test-read",
            threads::helper::Placement::Float,
            move || {
                let mut buf = [0u8; 8192];
                while let Ok(n) = reader.read(&mut buf) {
                    if n == 0 || tx.send(buf[..n].to_vec()).is_err() {
                        return;
                    }
                }
            },
        )
        .unwrap();
        let mut seen = String::new();
        let mut wait_for = |what: &str, from: usize| -> usize {
            let until = Instant::now() + Duration::from_secs(20);
            loop {
                if let Some(at) = seen[from..].find(what) {
                    return from + at + what.len();
                }
                let left = until.saturating_duration_since(Instant::now());
                match rx.recv_timeout(left) {
                    Ok(b) => seen.push_str(&String::from_utf8_lossy(&b)),
                    Err(_) => panic!("no {what:?} after {from}:\n{seen}"),
                }
            }
        };
        let mut master = master;
        let at = wait_for("opens the live view", 0);
        let until = Instant::now() + Duration::from_secs(10);
        while termios(slave.as_raw_fd()).c_lflag & libc::ICANON != 0 {
            assert!(Instant::now() < until, "cbreak never applied");
            std::thread::sleep(Duration::from_millis(20));
        }
        let armed = termios(slave.as_raw_fd());
        assert_ne!(armed.c_lflag & libc::ISIG, 0, "ISIG stays");
        assert_eq!(armed.c_lflag & libc::ECHO, 0, "echo off");

        master.write_all(b"d").unwrap();
        let at = wait_for("\x1b[?1049h", at);
        let at = wait_for("Overview", at);
        let at = wait_for("Decode", at);
        // Exercise pause/resume, help overlay, Logs tab, and Connect OSC 52 copy live in the PTY.
        master.write_all(b"p").unwrap();
        let at = wait_for("PAUSED", at);
        master.write_all(b"p").unwrap();
        let at = wait_for("LIVE", at);
        master.write_all(b"?").unwrap();
        let at = wait_for("Keyboard shortcuts", at);
        master.write_all(b"?").unwrap();
        let at = wait_for("Slots", at);
        master.write_all(b"3").unwrap();
        let at = wait_for("Live stderr", at);
        master.write_all(b"4").unwrap();
        let at = wait_for("Try it", at);
        master.write_all(b"c").unwrap();
        let at = wait_for("\x1b]52;c;", at);
        let at = wait_for("copied curl command", at);
        master.write_all(b"1").unwrap();
        let at = wait_for("Decode", at);
        size.ws_col = 3;
        // SAFETY: slave is an open PTY and size is a readable winsize.
        let rc = unsafe { libc::ioctl(slave.as_raw_fd(), libc::TIOCSWINSZ, &size) };
        assert_eq!(rc, 0);
        let at = wait_for("terminal too small", at);
        size.ws_col = 100;
        // SAFETY: slave is an open PTY and size is a readable winsize.
        let rc = unsafe { libc::ioctl(slave.as_raw_fd(), libc::TIOCSWINSZ, &size) };
        assert_eq!(rc, 0);
        let at = wait_for("Overview", at);
        // The child leads its own session, so its group is orphaned and the
        // stop a Ctrl+Z asks for is discarded: the open view leaves and
        // enters again, and the closed one takes `d` without Enter.
        master.write_all(b"\x1a").unwrap();
        let at = wait_for("\x1b[?1049l", at);
        let at = wait_for("\x1b[?1049h", at);
        let at = wait_for("Overview", at);
        master.write_all(b"q").unwrap();
        let at = wait_for("\x1b[?1049l", at);
        // The closed view shows nothing of its key wait or of a stop: time
        // for its thread to reach the wait, then for the handler to run.
        std::thread::sleep(Duration::from_millis(300));
        master.write_all(b"\x1a").unwrap();
        std::thread::sleep(Duration::from_millis(300));
        master.write_all(b"d").unwrap();
        let at = wait_for("\x1b[?1049h", at);
        let at = wait_for("Overview", at);
        master.write_all(b"\x03").unwrap();
        let at = wait_for("\x1b[?1049l", at);
        let at = wait_for("shutdown (SIGINT)", at);
        let at = wait_for("settings at exit:", at);
        let end = wait_for("\n", at);
        let until = Instant::now() + Duration::from_secs(20);
        let status = loop {
            if let Some(status) = child.0.try_wait().unwrap() {
                break status;
            }
            assert!(Instant::now() < until, "the child did not exit");
            std::thread::sleep(Duration::from_millis(20));
        };
        assert!(status.success(), "{status:?}\n{seen}");
        let want = format!(
            " {:x} {:x} {:x} {:x} {:x?}",
            before.c_iflag, before.c_oflag, before.c_cflag, before.c_lflag, before.c_cc
        );
        assert_eq!(
            seen[at..end].trim_end(),
            want,
            "the settings at exit, then before the start"
        );
    }
}

/// The same view on a Windows console: a pseudoconsole stands for the terminal, the test binary
/// runs the server on it as a child, and the test types at it and reads what it draws. No job
/// control exists there, so no `Ctrl+Z` clause.
#[cfg(all(test, windows))]
mod windows_tests {
    use std::io::{Read, Write};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use os::console::{InputMode, OutputMode};
    use os::pty::Pty;

    /// The console's settings, one line: what the child prints at its start and at its exit.
    fn settings() -> String {
        format!(
            "{:?} {:?}",
            InputMode::current().expect("the input mode"),
            OutputMode::current().expect("the output mode")
        )
    }

    extern "C" fn report() {
        println!("settings at exit: {}", settings());
    }

    /// The child's server: the mock engine, the live view on, run as a seat runs it.
    fn child() -> ! {
        // A console started under a harness may have Ctrl-C ignored; the view's stop is
        // the one a person gets at a terminal.
        os::console::take_ctrl_c().expect("Ctrl-C is an event");
        println!("settings at start: {}", settings());
        // The exit handler runs on the thread that exits the process: the one that runs the server.
        os::at_exit(report).expect("the exit report");
        super::enable(true);
        let config = crate::ServerConfig {
            model_alias: "mock".to_owned(),
            model_path: "mock.gguf".to_owned(),
            chat_template: "{%- for m in messages %}{{ m.content }}{%- endfor %}".to_owned(),
            chat_preparation: None,
            sampler: None,
            fatal_linger: crate::FATAL_LINGER,
            slot_save_path: None,
            api_keys: crate::flag::ApiKeys::default(),
        };
        let server =
            crate::Server::bind("127.0.0.1:0", Box::new(crate::MockEngine::new(64)), config)
                .expect("bind");
        let e = server.run();
        panic!("the server ended: {e}");
    }

    /// The live view on a console the server controls, as the Unix clause of this name does it:
    /// the key named once the server listens, `d` opening the alternate screen with the
    /// Overview, a console too narrow for it said so and drawn again once wide, `q` closing it,
    /// `d` again and `Ctrl+C` stopping the server the orderly way with the view closed first,
    /// and the console's input and output settings at the exit as they were at the start.
    #[test]
    fn a_console_opens_and_closes_the_view_and_gets_its_settings_back() {
        if std::env::var_os("LIVE_PTY_CHILD").is_some() {
            child();
        }
        let exe = std::env::current_exe().unwrap();
        let mut pty = Pty::spawn(
            &exe,
            &[
                "--exact",
                "live::windows_tests::a_console_opens_and_closes_the_view_and_gets_its_settings_back",
                "--nocapture",
            ],
            &[("LIVE_PTY_CHILD", "1"), ("TERM", "xterm")],
            100,
            40,
        )
        .expect("a pseudoconsole and its program");

        let (tx, rx) = mpsc::channel();
        let mut output = pty.take_output();
        let mut reply = pty.input().try_clone().unwrap();
        threads::helper::spawn_helper(
            "live-test-read",
            threads::helper::Placement::Float,
            move || {
                let mut buf = [0u8; 8192];
                while let Ok(n) = output.read(&mut buf) {
                    if n == 0 {
                        return;
                    }
                    // The pseudoconsole asks where the cursor is and waits for the answer.
                    if buf[..n].windows(4).any(|w| w == b"\x1b[6n") {
                        let _ = reply.write_all(b"\x1b[1;1R");
                    }
                    if tx.send(buf[..n].to_vec()).is_err() {
                        return;
                    }
                }
            },
        )
        .unwrap();
        let seen = std::cell::RefCell::new(String::new());
        // The position after `what`, once it came after `from` and within `within`.
        let wait_within = |what: &str, from: usize, within: Duration| -> Option<usize> {
            let until = Instant::now() + within;
            loop {
                if let Some(at) = seen.borrow()[from..].find(what) {
                    return Some(from + at + what.len());
                }
                let left = until.saturating_duration_since(Instant::now());
                match rx.recv_timeout(left) {
                    Ok(b) => seen.borrow_mut().push_str(&String::from_utf8_lossy(&b)),
                    Err(_) => return None,
                }
            }
        };
        let wait_for = |what: &str, from: usize| -> usize {
            wait_within(what, from, Duration::from_secs(20))
                .unwrap_or_else(|| panic!("no {what:?} after {from}:\n{:?}", seen.borrow()))
        };
        // A key the view takes or ignores by its state (`d` opens, `q` closes) is typed again
        // when the pseudoconsole dropped it, as it does for a key typed as it resizes.
        let press_until = |pty: &mut Pty, key: &[u8], what: &str, from: usize| -> usize {
            for _ in 0..6 {
                pty.input().write_all(key).unwrap();
                if let Some(at) = wait_within(what, from, Duration::from_secs(3)) {
                    return at;
                }
            }
            panic!(
                "no {what:?} after {from}, typing {key:?}:\n{:?}",
                seen.borrow()
            );
        };
        // The text up to the first escape sequence: the pseudoconsole ends a line with one.
        let plain = |from: usize, to: usize| -> String {
            let text = &seen.borrow()[from..to];
            text.split('\x1b')
                .next()
                .unwrap_or_default()
                .trim_end()
                .to_owned()
        };
        let at = wait_for("settings at start: ", 0);
        let started = plain(at, wait_for("\n", at));
        let at = wait_for("opens the live view", at);
        let at = press_until(&mut pty, b"d", "\x1b[?1049h", at);
        let at = wait_for("Overview", at);
        let at = wait_for("Decode", at);
        pty.resize(3, 40).unwrap();
        let at = wait_for("terminal too small", at);
        pty.resize(100, 40).unwrap();
        let at = wait_for("Overview", at);
        let at = press_until(&mut pty, b"q", "\x1b[?1049l", at);
        let at = press_until(&mut pty, b"d", "\x1b[?1049h", at);
        let at = wait_for("Overview", at);
        pty.input().write_all(b"\x03").unwrap();
        let at = wait_for("\x1b[?1049l", at);
        let at = wait_for("shutdown (SIGINT)", at);
        let at = wait_for("settings at exit: ", at);
        let exited = plain(at, wait_for("\n", at));
        let until = Instant::now() + Duration::from_secs(20);
        let code = loop {
            if let Some(code) = pty.try_wait().unwrap() {
                break code;
            }
            assert!(Instant::now() < until, "the child did not exit");
            std::thread::sleep(Duration::from_millis(20));
        };
        let seen = seen.into_inner();
        assert_eq!(code, 0, "{seen:?}");
        assert_eq!(exited, started, "the settings at exit, then at the start");
    }
}
