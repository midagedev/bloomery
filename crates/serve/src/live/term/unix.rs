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
/// stopping the server) and takes the stop and continue signals.
pub(super) fn take_signals() {
    handle(libc::SIGTTIN, libc::SIG_IGN);
    handle(libc::SIGTSTP, on_tstp as *const () as usize);
    handle(libc::SIGCONT, on_cont as *const () as usize);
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

/// Waits up to `ms` (forever when negative) for a byte on stdin; `Ok(None)`
/// when none came. A read that fails (`EIO` in the background) is an error.
pub(super) fn key(ms: i32) -> io::Result<Option<u8>> {
    let mut fds = libc::pollfd {
        fd: libc::STDIN_FILENO,
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: fds is one valid pollfd for the call.
    let n = unsafe { libc::poll(&mut fds, 1, ms) };
    if n < 0 {
        let e = io::Error::last_os_error();
        return if e.kind() == io::ErrorKind::Interrupted {
            Ok(None)
        } else {
            Err(e)
        };
    }
    if n == 0 || !foreground() {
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

/// Registers `action` (a handler, `SIG_DFL` or `SIG_IGN`) for `sig` with
/// `SA_RESTART`, so a signal arriving mid-`read` restarts the call instead of
/// failing it. Async-signal-safe (`sigaction` only).
pub(super) fn handle(sig: libc::c_int, action: libc::sighandler_t) {
    // SAFETY: an all-zero `sigaction` is a valid value — a null handler, an
    // empty mask, no flags — and only the fields set below are changed.
    let mut act: libc::sigaction = unsafe { std::mem::zeroed() };
    act.sa_sigaction = action;
    act.sa_flags = libc::SA_RESTART;
    // SAFETY: `act` is fully initialized and a valid `sigaction` for the
    // call; the old action is not asked for.
    unsafe { libc::sigaction(sig, &act, std::ptr::null_mut()) };
}

/// `SIGTSTP`: the terminal back as it was ([`restore_raw`]), then the stop
/// itself, on this thread so it takes effect before the call returns. Once
/// the process continues, or the stop is discarded (an orphaned group), the
/// handler and cbreak again, and only then may a view that was open enter
/// again from its thread ([`STOPS`]).
extern "C" fn on_tstp(_: libc::c_int) {
    restore_raw();
    handle(libc::SIGTSTP, libc::SIG_DFL);
    let tstp = only(libc::SIGTSTP);
    // SAFETY: tstp is read by the call; the old mask is not asked for.
    unsafe { libc::pthread_sigmask(libc::SIG_UNBLOCK, &tstp, std::ptr::null_mut()) };
    // SAFETY: raise takes no pointer; the default action stops here.
    unsafe { libc::raise(libc::SIGTSTP) };
    handle(libc::SIGTSTP, on_tstp as *const () as usize);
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
}
