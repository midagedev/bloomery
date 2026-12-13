//! The Unix terminal under the live view: termios for the keys, the job
//! control signals, and the descriptor swap that holds stderr back.

use std::fs::File;
use std::io;
use std::os::fd::{AsFd, AsRawFd, FromRawFd};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{OPEN, STOPS, restore_raw};

/// Writes to the terminal are bytes, whatever they hold.
pub(super) const TEXT_WRITES: bool = false;

/// The terminal's settings when the keys were armed, and those with
/// canonical input and echo off.
pub(super) struct Settings {
    orig: libc::termios,
    cbreak: libc::termios,
}

pub(super) static SETTINGS: OnceLock<Settings> = OnceLock::new();

/// Whether the cbreak settings are in force.
static APPLIED: AtomicBool = AtomicBool::new(false);
/// Self-pipe awakened by `SIGWINCH` so `poll` returns immediately on resize.
static WINCH_PIPE: OnceLock<[libc::c_int; 2]> = OnceLock::new();

impl Settings {
    /// The settings stdin has now, and those with canonical input and echo off.
    pub(super) fn read() -> io::Result<Settings> {
        // SAFETY: an all-zero termios is a valid value for tcgetattr to fill.
        let mut orig: libc::termios = unsafe { std::mem::zeroed() };
        // SAFETY: orig is a writable termios for the call.
        if unsafe { libc::tcgetattr(libc::STDIN_FILENO, &mut orig) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let mut cbreak = orig;
        cbreak.c_lflag &= !(libc::ICANON | libc::ECHO);
        cbreak.c_cc[libc::VMIN] = 1;
        cbreak.c_cc[libc::VTIME] = 0;
        Ok(Settings { orig, cbreak })
    }
}

/// Whether the cbreak settings are in force.
pub(super) fn applied() -> bool {
    APPLIED.load(Ordering::SeqCst)
}

/// A copy of stderr, close-on-exec: what the view draws on and what stderr is
/// put back to.
pub(super) fn duplicate_stderr() -> io::Result<File> {
    // SAFETY: fcntl duplicates fd 2 to a new close-on-exec fd; it takes no pointer.
    let fd = unsafe { libc::fcntl(libc::STDERR_FILENO, libc::F_DUPFD_CLOEXEC, 3) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fd is a new descriptor this call owns from here.
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// Whether this process's group is the terminal's foreground group; `false`
/// when stdin is not the controlling terminal (`tcgetpgrp` fails).
pub(super) fn foreground() -> bool {
    // SAFETY: tcgetpgrp reads the group of the fd; it takes no pointer.
    let fg = unsafe { libc::tcgetpgrp(libc::STDIN_FILENO) };
    // SAFETY: getpgrp takes no argument and cannot fail.
    let own = unsafe { libc::getpgrp() };
    fg >= 0 && fg == own
}

/// Ignores `SIGTTIN` (a read from the background then fails instead of
/// stopping the server) and takes the stop, continue and window-size signals.
pub(super) fn take_signals() -> io::Result<()> {
    init_winch_pipe()?;
    os::handle_signal(libc::SIGTTIN, libc::SIG_IGN);
    os::handle_signal(libc::SIGTSTP, on_tstp as *const () as usize);
    os::handle_signal(libc::SIGCONT, on_cont as *const () as usize);
    os::handle_signal(libc::SIGWINCH, on_winch as *const () as usize);
    Ok(())
}

/// Creates the non-blocking, close-on-exec self-pipe used by `on_winch`.
fn init_winch_pipe() -> io::Result<()> {
    if WINCH_PIPE.get().is_some() {
        return Ok(());
    }
    let mut fds = [-1; 2];
    // SAFETY: `fds` is a writable two-element `c_int` array for `pipe`.
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let configure = |fd: libc::c_int| -> io::Result<()> {
        // SAFETY: `fd` is an open pipe descriptor owned by this process.
        if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fd` is an open pipe descriptor; `F_GETFL` takes no pointer.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fd` is an open pipe descriptor and `flags | O_NONBLOCK` is valid.
        if unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    };
    for fd in fds {
        if let Err(e) = configure(fd) {
            for close_fd in fds {
                // SAFETY: this call owns both pipe fds because `WINCH_PIPE` has not taken them.
                let _ = unsafe { libc::close(close_fd) };
            }
            return Err(e);
        }
    }
    if WINCH_PIPE.set(fds).is_err() {
        for fd in fds {
            // SAFETY: this call owns `fds` because `OnceLock::set` did not take them.
            let _ = unsafe { libc::close(fd) };
        }
    }
    Ok(())
}

/// `SIGWINCH`: writes one byte to the non-blocking self-pipe to wake `poll`.
/// An `EAGAIN` return means a wakeup byte is already queued in the pipe.
extern "C" fn on_winch(_: libc::c_int) {
    if let Some(&[_, w]) = WINCH_PIPE.get() {
        let byte = 1u8;
        // SAFETY: `byte` is a one-byte buffer and `w` is a live non-blocking pipe fd.
        unsafe { libc::write(w, (&raw const byte).cast(), 1) };
    }
}

/// Applies cbreak when the process is in the foreground and the terminal
/// was not put back for good. Async-signal-safe.
pub(super) fn apply() {
    let Some(settings) = SETTINGS.get() else {
        return;
    };
    if super::GONE.load(Ordering::SeqCst) || APPLIED.load(Ordering::SeqCst) || !foreground() {
        return;
    }
    // SAFETY: cbreak is an initialized termios read by the call.
    if unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &settings.cbreak) } == 0 {
        APPLIED.store(true, Ordering::SeqCst);
    }
}

/// Whether `stdin` should be read after `poll`: any non-zero `revents`
/// (including `POLLHUP`/`POLLERR`/`POLLNVAL` without `POLLIN`) must reach
/// `read` so a hung-up terminal turns the view off instead of spinning.
fn stdin_ready(poll_n: libc::c_int, revents: libc::c_short, foreground: bool) -> bool {
    poll_n > 0 && revents != 0 && foreground
}

/// Waits up to `ms` (forever when negative) for a byte on stdin; `Ok(None)`
/// when none came or the terminal was resized. A read that fails (`EIO` in
/// the background) is an error.
pub(super) fn key(ms: i32) -> io::Result<Option<u8>> {
    let mut fds = [
        libc::pollfd {
            fd: libc::STDIN_FILENO,
            events: libc::POLLIN,
            revents: 0,
        },
        libc::pollfd {
            fd: WINCH_PIPE.get().map_or(-1, |&[r, _]| r),
            events: libc::POLLIN,
            revents: 0,
        },
    ];
    let nfds: libc::nfds_t = if fds[1].fd >= 0 { 2 } else { 1 };
    // SAFETY: `fds` holds `nfds` valid `pollfd` entries for the call.
    let n = unsafe { libc::poll(fds.as_mut_ptr(), nfds, ms) };
    if n < 0 {
        let e = io::Error::last_os_error();
        return if e.kind() == io::ErrorKind::Interrupted {
            Ok(None)
        } else {
            Err(e)
        };
    }
    if nfds == 2 && (fds[1].revents & libc::POLLIN) != 0 {
        let mut drain = [0u8; 64];
        // SAFETY: `drain` is a writable buffer and `fds[1].fd` is the non-blocking winch read end.
        while unsafe { libc::read(fds[1].fd, drain.as_mut_ptr().cast(), drain.len()) } > 0 {}
    }
    if !stdin_ready(n, fds[0].revents, foreground()) {
        return Ok(None);
    }
    let mut byte = [0u8; 1];
    // SAFETY: byte is a one-byte buffer the call may write.
    match unsafe { libc::read(libc::STDIN_FILENO, byte.as_mut_ptr().cast(), 1) } {
        1 => Ok(Some(byte[0])),
        0 => Err(io::Error::from(io::ErrorKind::UnexpectedEof)),
        _ => Err(io::Error::last_os_error()),
    }
}

/// Makes `to` the process's stderr: descriptor 2 is replaced by it.
pub(super) fn redirect_stderr(to: &impl AsFd) -> io::Result<()> {
    // SAFETY: both fds are open; dup2 replaces fd 2 atomically.
    if unsafe { libc::dup2(to.as_fd().as_raw_fd(), libc::STDERR_FILENO) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// [`redirect_stderr`] for a signal handler or a panic: async-signal-safe,
/// a failure not reported.
pub(super) fn redirect_stderr_raw(to: &File) {
    // SAFETY: both fds are open; dup2 replaces fd 2 atomically.
    unsafe { libc::dup2(to.as_raw_fd(), libc::STDERR_FILENO) };
}

/// Writes `bytes` to the terminal.
pub(super) fn write_tty(mut tty: &File, bytes: &[u8]) -> io::Result<()> {
    io::Write::write_all(&mut tty, bytes)
}

/// [`write_tty`] for a signal handler or a panic: async-signal-safe, a
/// failure not reported.
pub(super) fn write_raw(tty: &File, bytes: &[u8]) {
    // SAFETY: bytes is a live buffer of its length.
    unsafe { libc::write(tty.as_raw_fd(), bytes.as_ptr().cast(), bytes.len()) };
}

/// The settings back as they were, with `SIGTTOU` blocked, so a background
/// process may set them. Nothing when cbreak was not in force.
pub(super) fn restore_settings() {
    let Some(settings) = SETTINGS.get() else {
        return;
    };
    if !APPLIED.swap(false, Ordering::SeqCst) {
        return;
    }
    let ttou = only(libc::SIGTTOU);
    // SAFETY: an all-zero sigset_t is a valid set for pthread_sigmask to fill.
    let mut old: libc::sigset_t = unsafe { std::mem::zeroed() };
    // SAFETY: ttou is read and old written by the call.
    unsafe { libc::pthread_sigmask(libc::SIG_BLOCK, &ttou, &mut old) };
    // SAFETY: orig is an initialized termios read by the call.
    unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &settings.orig) };
    // SAFETY: old is the mask the block call wrote.
    unsafe { libc::pthread_sigmask(libc::SIG_SETMASK, &old, std::ptr::null_mut()) };
}

/// `SIGTSTP`: the terminal back as it was ([`restore_raw`]), then the stop
/// itself, on this thread so it takes effect before the call returns. Once
/// the process continues, or the stop is discarded (an orphaned group), the
/// handler and cbreak again, and only then may a view that was open enter
/// again from its thread ([`STOPS`]).
extern "C" fn on_tstp(_: libc::c_int) {
    restore_raw();
    os::handle_signal(libc::SIGTSTP, libc::SIG_DFL);
    let tstp = only(libc::SIGTSTP);
    // SAFETY: tstp is read by the call; the old mask is not asked for.
    unsafe { libc::pthread_sigmask(libc::SIG_UNBLOCK, &tstp, std::ptr::null_mut()) };
    // SAFETY: raise takes no pointer; the default action stops here.
    unsafe { libc::raise(libc::SIGTSTP) };
    os::handle_signal(libc::SIGTSTP, on_tstp as *const () as usize);
    apply();
    if OPEN.load(Ordering::SeqCst) {
        STOPS.fetch_add(1, Ordering::SeqCst);
    }
}

/// `SIGCONT`: cbreak again when the process continues in the foreground.
extern "C" fn on_cont(_: libc::c_int) {
    apply();
}

/// A signal set containing only `sig`. Async-signal-safe.
pub(in crate::live) fn only(sig: libc::c_int) -> libc::sigset_t {
    // SAFETY: an all-zero sigset_t is a valid value for sigemptyset to clear.
    let mut set: libc::sigset_t = unsafe { std::mem::zeroed() };
    // SAFETY: set is a writable sigset_t.
    unsafe { libc::sigemptyset(&mut set) };
    // SAFETY: set is an initialized set.
    unsafe { libc::sigaddset(&mut set, sig) };
    set
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_signal_set_contains_only_its_signal() {
        for sig in [libc::SIGTTOU, libc::SIGTSTP] {
            let set = super::only(sig);
            for member in [libc::SIGTTOU, libc::SIGTSTP, libc::SIGCONT, libc::SIGINT] {
                // SAFETY: set is initialized and the listed signals are valid.
                let present = unsafe { libc::sigismember(&set, member) };
                assert_eq!(present, i32::from(member == sig));
            }
        }
    }

    /// A hung-up or errored stdin (`POLLHUP`/`POLLERR`/`POLLNVAL` without
    /// `POLLIN`) still triggers `read` so the view exits instead of spinning,
    /// while a winch-only wakeup (`revents == 0`) returns `false`.
    #[test]
    fn hung_up_or_errored_stdin_stays_ready_for_read() {
        assert!(!super::stdin_ready(0, libc::POLLIN, true));
        assert!(!super::stdin_ready(1, 0, true), "winch-only wakeup");
        assert!(!super::stdin_ready(1, libc::POLLIN, false), "background");
        for ev in [libc::POLLIN, libc::POLLHUP, libc::POLLERR, libc::POLLNVAL] {
            assert!(
                super::stdin_ready(1, ev, true),
                "revents {ev:#x} must reach read"
            );
        }
    }
}
