//! Stop requests: the orderly stop a terminal or a supervisor asks a server
//! for, the other side of that request, and the process end that skips the
//! exit handlers.
//!
//! Unix: `SIGINT` and `SIGTERM`. Windows: the console's control events. Ctrl-C
//! and Ctrl-Break are an [`StopCause::Interrupt`]; the console closing, a
//! logoff and the machine's shutdown (the event a service's console process
//! gets when its service stops) are a [`StopCause::Terminate`].

use std::io;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use crate::OsError;

/// What kind of stop was asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopCause {
    /// An interrupt from a terminal: `SIGINT`; Ctrl-C and Ctrl-Break.
    Interrupt,
    /// A request to end: `SIGTERM`; the console closing, a logoff, a shutdown.
    Terminate,
}

/// What the second stop request does: `before` runs, `line` is written to
/// stderr, and the process ends with `code` without its exit handlers. The
/// first request is the server's orderly stop; the second is the way out of a
/// stop that hangs.
pub struct SecondStop {
    /// Runs first. On Unix it runs inside a signal handler, so it makes
    /// async-signal-safe calls only.
    pub before: fn(),
    /// Written to stderr, whole, as the process ends.
    pub line: &'static [u8],
    /// The status the process ends with.
    pub code: i32,
}

/// Whether the stop handlers are installed: once a process.
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Installs the process's stop handlers: the first request runs
/// `first(cause)` on a thread of its own, never inside a handler; a second
/// request ends the process as `second` says.
///
/// Installed once a process; a second call is refused by name, and so is a
/// platform call that fails.
pub fn on_stop(
    first: impl Fn(StopCause) + Send + 'static,
    second: SecondStop,
) -> Result<(), OsError> {
    use std::sync::atomic::Ordering;
    if INSTALLED.swap(true, Ordering::SeqCst) {
        return Err(OsError::Io(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "the stop handlers are installed once a process",
        )));
    }
    sys::on_stop(first, second)
}

/// Ends the process at once with `code`, running no exit handler and no
/// destructor of a loaded library.
pub fn exit_now(code: i32) -> ! {
    sys::exit_now(code)
}

/// Registers `handler` to run when the process ends in an orderly way
/// (`std::process::exit`, the end of `main`), and not when it ends through
/// [`exit_now`]. For a program that must observe its own end, as a test of
/// that end does; each handler runs once, in the reverse of their
/// registration.
///
/// Windows: the handlers run as the registering thread's fiber-local storage
/// is torn down at the process end, so a program registers from the thread that
/// ends it.
pub fn at_exit(handler: extern "C" fn()) -> Result<(), OsError> {
    sys::at_exit(handler)
}

/// Registers `action` (a handler, `SIG_DFL` or `SIG_IGN`) for the signal `sig`
/// with `SA_RESTART`, so a signal arriving mid-`accept` or mid-`read` restarts
/// the call instead of failing it: a stop is carried by a pipe, not by an
/// `EINTR`. Async-signal-safe: `sigaction` only.
///
/// Unix only: Windows has console events instead, which [`on_stop`] takes.
#[cfg(unix)]
pub fn handle_signal(sig: libc::c_int, action: libc::sighandler_t) {
    // SAFETY: an all-zero `sigaction` is a valid value — a null handler, an
    // empty mask, no flags — and only the fields set below are changed.
    let mut act: libc::sigaction = unsafe { std::mem::zeroed() };
    act.sa_sigaction = action;
    act.sa_flags = libc::SA_RESTART;
    // SAFETY: `act` is fully initialized and a valid `sigaction` for the
    // call; the old action is not asked for.
    unsafe { libc::sigaction(sig, &act, std::ptr::null_mut()) };
}

/// Asks the process `pid` to stop the way a terminal does, as a supervisor
/// would.
///
/// Unix: `SIGINT` for an [`StopCause::Interrupt`], `SIGTERM` for a
/// [`StopCause::Terminate`]. Windows: a Ctrl-Break event to the process
/// group `pid` leads (the child must have been started as a group leader,
/// `CREATE_NEW_PROCESS_GROUP`) on a console this process is attached to;
/// Windows has no request that ends a process the orderly way but a console
/// event, so a `Terminate` is refused by name.
pub fn request_stop(pid: u32, cause: StopCause) -> Result<(), OsError> {
    if pid == 0 {
        return Err(OsError::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            "process id 0 names a group, not a process",
        )));
    }
    sys::request_stop(pid, cause)
}

/// Commits `code` as the process's exit status once the first stop request has
/// printed its final event: a second stop request then ends the process at
/// once with `code` instead of writing [`SecondStop::line`] and exiting with
/// [`SecondStop::code`].
pub fn commit_stop_exit(code: i32) {
    if let Some(t) = TAKEN.get() {
        t.committed_exit.store(code, Ordering::SeqCst);
    }
}

/// Blocks `SIGINT` and `SIGTERM` on the calling thread so a process-level stop
/// signal cannot preempt it (for example, a stop watchdog thread). No-op on
/// Windows, where console control events run on a system thread of their own.
pub fn block_stop_signals() {
    sys::block_stop_signals();
}

/// The stop's state both arms share, set once by [`on_stop`].
struct Taken {
    taken: AtomicBool,
    /// Non-negative once [`commit_stop_exit`] committed the exit status of the
    /// final event already printed.
    committed_exit: AtomicI32,
    second: SecondStop,
}

static TAKEN: OnceLock<Taken> = OnceLock::new();

#[cfg(unix)]
mod sys {
    use std::io;
    use std::sync::atomic::Ordering;
    use std::thread;

    use super::{SecondStop, StopCause, TAKEN, Taken};
    use crate::OsError;

    /// The pipe end a first signal writes one byte to.
    static WRITE_END: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);

    /// This thread's `errno` slot, async-signal-safe.
    #[cfg(target_os = "linux")]
    unsafe fn errno_ptr() -> *mut libc::c_int {
        // SAFETY: `__errno_location` returns a valid pointer to this thread's errno.
        unsafe { libc::__errno_location() }
    }

    /// This thread's `errno` slot, async-signal-safe.
    #[cfg(target_os = "macos")]
    unsafe fn errno_ptr() -> *mut libc::c_int {
        // SAFETY: `__error` returns a valid pointer to this thread's errno.
        unsafe { libc::__error() }
    }

    /// Creates a close-on-exec pipe so children spawned after [`on_stop`] do
    /// not inherit the signal pipe descriptors.
    fn cloexec_pipe() -> Result<[libc::c_int; 2], OsError> {
        let mut fds = [0 as libc::c_int; 2];
        #[cfg(target_os = "linux")]
        {
            // SAFETY: `fds` is a valid two-int array the call may write to.
            if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
                return Err(OsError::Io(io::Error::last_os_error()));
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            // SAFETY: `fds` is a valid two-int array the call may write to.
            if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
                return Err(OsError::Io(io::Error::last_os_error()));
            }
            for fd in fds {
                // SAFETY: `fd` is an open descriptor returned by `pipe`.
                if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } != 0 {
                    let err = io::Error::last_os_error();
                    // SAFETY: closing both descriptors opened by `pipe` on failure.
                    unsafe {
                        libc::close(fds[0]);
                        libc::close(fds[1]);
                    }
                    return Err(OsError::Io(err));
                }
            }
        }
        Ok(fds)
    }

    pub(super) fn block_stop_signals() {
        // SAFETY: `set` is initialized before `sigaddset` and `pthread_sigmask`.
        unsafe {
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&raw mut set);
            libc::sigaddset(&raw mut set, libc::SIGINT);
            libc::sigaddset(&raw mut set, libc::SIGTERM);
            libc::pthread_sigmask(libc::SIG_BLOCK, &raw const set, std::ptr::null_mut());
        }
    }

    pub(super) fn on_stop(
        first: impl Fn(StopCause) + Send + 'static,
        second: SecondStop,
    ) -> Result<(), OsError> {
        let [read_end, write_end] = cloexec_pipe()?;
        WRITE_END.store(write_end, Ordering::SeqCst);
        let _ = TAKEN.set(Taken {
            taken: std::sync::atomic::AtomicBool::new(false),
            committed_exit: std::sync::atomic::AtomicI32::new(-1),
            second,
        });
        if let Err(e) = thread::Builder::new()
            .name("os-stop".to_owned())
            .spawn(move || {
                let mut byte = [0u8; 1];
                loop {
                    // SAFETY: `byte` is a valid one-byte buffer the call may
                    // write to; the fd is this pair's read end, owned until
                    // the thread ends.
                    let read = unsafe { libc::read(read_end, byte.as_mut_ptr().cast(), 1) };
                    match read {
                        1 => match i32::from(byte[0]) {
                            libc::SIGINT => first(StopCause::Interrupt),
                            libc::SIGTERM => first(StopCause::Terminate),
                            _ => {}
                        },
                        // The pipe cannot fill (one byte a process), so a
                        // failed read is EINTR or a broken pipe: the former
                        // reads again, the latter leaves the signals to the
                        // default.
                        -1 if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted => {}
                        _ => return,
                    }
                }
            })
        {
            // SAFETY: thread spawn failed, so neither descriptor is used.
            unsafe {
                libc::close(read_end);
                libc::close(write_end);
            }
            return Err(OsError::Io(e));
        }
        super::handle_signal(libc::SIGINT, on_signal as *const () as usize);
        super::handle_signal(libc::SIGTERM, on_signal as *const () as usize);
        Ok(())
    }

    /// The handler: the first signal writes its number on the pipe for the
    /// reader thread; a second ends the process as [`SecondStop`] says, or
    /// with the status committed by [`super::commit_stop_exit`] once the final
    /// event is already printed. Async-signal-safe only: atomics, `errno`
    /// save/restore, `write` and `_exit`.
    extern "C" fn on_signal(sig: libc::c_int) {
        // SAFETY: reading this thread's errno slot is async-signal-safe.
        let saved_errno = unsafe { *errno_ptr() };
        let Some(t) = TAKEN.get() else {
            // SAFETY: restoring this thread's errno slot.
            unsafe { *errno_ptr() = saved_errno };
            return;
        };
        if t.taken.swap(true, Ordering::SeqCst) {
            let committed = t.committed_exit.load(Ordering::SeqCst);
            if committed >= 0 {
                // SAFETY: `_exit` is async-signal-safe and does not return.
                unsafe { libc::_exit(committed) };
            }
            (t.second.before)();
            // SAFETY: `write` and `_exit` are async-signal-safe; the line is
            // a static buffer, not touched again.
            unsafe {
                libc::write(
                    libc::STDERR_FILENO,
                    t.second.line.as_ptr().cast(),
                    t.second.line.len(),
                );
                libc::_exit(t.second.code);
            }
        }
        let byte = sig as u8;
        // SAFETY: `byte` is a valid one-byte buffer for the write; the fd is
        // the pipe's write end, which lives until the process ends. A failed
        // write (the reader thread gone) leaves this signal uncarried.
        unsafe {
            libc::write(
                WRITE_END.load(Ordering::SeqCst),
                std::ptr::from_ref(&byte).cast(),
                1,
            );
            *errno_ptr() = saved_errno;
        }
    }

    pub(super) fn exit_now(code: i32) -> ! {
        // SAFETY: `_exit` takes no pointer and does not return.
        unsafe { libc::_exit(code) }
    }

    pub(super) fn at_exit(handler: extern "C" fn()) -> Result<(), OsError> {
        // SAFETY: `handler` is a function of no arguments that lives as long
        // as the process.
        if unsafe { libc::atexit(handler) } != 0 {
            return Err(OsError::Io(io::Error::other("atexit refused the handler")));
        }
        Ok(())
    }

    pub(super) fn request_stop(pid: u32, cause: StopCause) -> Result<(), OsError> {
        let sig = match cause {
            StopCause::Interrupt => libc::SIGINT,
            StopCause::Terminate => libc::SIGTERM,
        };
        let pid = libc::pid_t::try_from(pid).map_err(|_| {
            OsError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{pid} is not a process id"),
            ))
        })?;
        // SAFETY: `kill` takes no pointer.
        if unsafe { libc::kill(pid, sig) } != 0 {
            return Err(OsError::Io(io::Error::last_os_error()));
        }
        Ok(())
    }
}

#[cfg(windows)]
mod sys {
    use std::io;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Mutex, OnceLock, mpsc};
    use std::thread;
    use std::time::Duration;

    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::Storage::FileSystem::WriteFile;
    use windows_sys::Win32::System::Console::{
        CTRL_BREAK_EVENT, CTRL_C_EVENT, CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT,
        GenerateConsoleCtrlEvent, GetStdHandle, STD_ERROR_HANDLE, SetConsoleCtrlHandler,
    };
    use windows_sys::Win32::System::Threading::{
        FLS_OUT_OF_INDEXES, FlsAlloc, FlsSetValue, GetCurrentProcess, TerminateProcess,
    };

    use super::{SecondStop, StopCause, TAKEN, Taken};
    use crate::OsError;

    /// How long a handler for an event that ends the process holds the event
    /// back: Windows ends the process when such a handler returns, and the
    /// system's own bound for the wait is shorter than this.
    const HOLD: Duration = Duration::from_secs(30);

    /// What the handler thread hands the reader thread.
    static TO_READER: OnceLock<Mutex<mpsc::Sender<StopCause>>> = OnceLock::new();

    /// The cause a console control event is, `None` for an event this does
    /// not stop on.
    pub(super) fn cause_of(event: u32) -> Option<StopCause> {
        match event {
            CTRL_C_EVENT | CTRL_BREAK_EVENT => Some(StopCause::Interrupt),
            CTRL_CLOSE_EVENT | CTRL_LOGOFF_EVENT | CTRL_SHUTDOWN_EVENT => {
                Some(StopCause::Terminate)
            }
            _ => None,
        }
    }

    pub(super) fn block_stop_signals() {}

    pub(super) fn on_stop(
        first: impl Fn(StopCause) + Send + 'static,
        second: SecondStop,
    ) -> Result<(), OsError> {
        let (tx, rx) = mpsc::channel();
        let _ = TAKEN.set(Taken {
            taken: AtomicBool::new(false),
            committed_exit: std::sync::atomic::AtomicI32::new(-1),
            second,
        });
        let _ = TO_READER.set(Mutex::new(tx));
        thread::Builder::new()
            .name("os-stop".to_owned())
            .spawn(move || {
                for cause in rx {
                    first(cause);
                }
            })
            .map_err(OsError::Io)?;
        // SAFETY: `on_ctrl` is a function of the handler type that lives as
        // long as the process.
        if unsafe { SetConsoleCtrlHandler(Some(on_ctrl), 1) } == 0 {
            return Err(OsError::Io(io::Error::last_os_error()));
        }
        Ok(())
    }

    /// The console control handler, run by the system on a thread of its own:
    /// the first event goes to the reader thread; a second ends the process as
    /// [`SecondStop`] says.
    unsafe extern "system" fn on_ctrl(event: u32) -> i32 {
        let Some(cause) = cause_of(event) else {
            return 0;
        };
        let Some(t) = TAKEN.get() else {
            return 0;
        };
        if t.taken.swap(true, Ordering::SeqCst) {
            let committed = t.committed_exit.load(Ordering::SeqCst);
            if committed >= 0 {
                exit_now(committed);
            }
            (t.second.before)();
            write_stderr(t.second.line);
            exit_now(t.second.code);
        }
        if let Some(tx) = TO_READER.get() {
            let tx = tx.lock().unwrap_or_else(|e| e.into_inner());
            let _ = tx.send(cause);
        }
        if cause == StopCause::Terminate {
            // The system ends the process when this returns; the orderly stop
            // ends it first, or the system's own bound does.
            thread::sleep(HOLD);
        }
        1
    }

    /// `bytes` on the process's stderr handle as it is now.
    fn write_stderr(bytes: &[u8]) {
        // SAFETY: the call takes no pointer.
        let handle: HANDLE = unsafe { GetStdHandle(STD_ERROR_HANDLE) };
        let mut written = 0u32;
        let len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
        // SAFETY: `bytes` is a live buffer of at least `len` bytes, `written`
        // a live u32, and the handle one the call may refuse.
        unsafe {
            WriteFile(
                handle,
                bytes.as_ptr(),
                len,
                &raw mut written,
                std::ptr::null_mut(),
            );
        }
    }

    pub(super) fn exit_now(code: i32) -> ! {
        // SAFETY: the pseudo handle of this process is always valid; the call
        // ends the process without its exit handlers and library detach.
        unsafe { TerminateProcess(GetCurrentProcess(), code as u32) };
        std::process::abort()
    }

    /// The handlers [`at_exit`] registered, in registration order; the first
    /// run takes them all, so each runs once.
    static EXIT_HANDLERS: Mutex<Vec<extern "C" fn()>> = Mutex::new(Vec::new());

    /// The fiber-local storage slot whose callback runs the handlers, taken
    /// by the first registration.
    static EXIT_SLOT: AtomicU32 = AtomicU32::new(FLS_OUT_OF_INDEXES);

    /// The fiber-local storage callback that runs the handlers, in the reverse
    /// of their registration. It runs for each registering thread that ends;
    /// the first run takes the list, so a later one finds it empty.
    unsafe extern "system" fn run_exit_handlers(_: *const std::ffi::c_void) {
        let handlers =
            std::mem::take(&mut *EXIT_HANDLERS.lock().unwrap_or_else(|e| e.into_inner()));
        for handler in handlers.into_iter().rev() {
            handler();
        }
    }

    pub(super) fn at_exit(handler: extern "C" fn()) -> Result<(), OsError> {
        let mut handlers = EXIT_HANDLERS.lock().unwrap_or_else(|e| e.into_inner());
        let mut slot = EXIT_SLOT.load(Ordering::SeqCst);
        if slot == FLS_OUT_OF_INDEXES {
            // SAFETY: `run_exit_handlers` is a function of the callback's type
            // that lives as long as the process.
            slot = unsafe { FlsAlloc(Some(run_exit_handlers)) };
            if slot == FLS_OUT_OF_INDEXES {
                return Err(OsError::Io(io::Error::last_os_error()));
            }
            EXIT_SLOT.store(slot, Ordering::SeqCst);
        }
        // A non-null value makes the slot's callback run when this thread's
        // storage is torn down.
        // SAFETY: the slot is the one allocated above.
        if unsafe { FlsSetValue(slot, std::ptr::dangling()) } == 0 {
            return Err(OsError::Io(io::Error::last_os_error()));
        }
        handlers.push(handler);
        Ok(())
    }

    pub(super) fn request_stop(pid: u32, cause: StopCause) -> Result<(), OsError> {
        if cause == StopCause::Terminate {
            return Err(OsError::Unsupported {
                call: "a terminate request to another process",
            });
        }
        // SAFETY: the call takes no pointer.
        if unsafe { GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pid) } == 0 {
            return Err(OsError::Io(io::Error::last_os_error()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::StopCause;

    #[cfg(windows)]
    #[test]
    fn a_console_event_maps_to_the_cause_it_stands_for() {
        use windows_sys::Win32::System::Console::{
            CTRL_BREAK_EVENT, CTRL_C_EVENT, CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT,
            CTRL_SHUTDOWN_EVENT,
        };
        let cause = super::sys::cause_of;
        assert_eq!(cause(CTRL_C_EVENT), Some(StopCause::Interrupt));
        assert_eq!(cause(CTRL_BREAK_EVENT), Some(StopCause::Interrupt));
        assert_eq!(cause(CTRL_CLOSE_EVENT), Some(StopCause::Terminate));
        assert_eq!(cause(CTRL_LOGOFF_EVENT), Some(StopCause::Terminate));
        assert_eq!(cause(CTRL_SHUTDOWN_EVENT), Some(StopCause::Terminate));
        assert_eq!(cause(99), None, "an event that is not a stop");
    }

    #[cfg(windows)]
    #[test]
    fn windows_refuses_a_terminate_request_by_name() {
        let e = super::request_stop(1, StopCause::Terminate).expect_err("refused");
        assert!(
            matches!(e, crate::OsError::Unsupported { .. }),
            "named, not a kernel error: {e}"
        );
    }

    /// A child that waits is ended by the request, as a signal ends it. The
    /// child takes the signal's default action whatever the test run holds:
    /// a run started in the background of a shell holds SIGINT ignored, and a
    /// child inherits that.
    #[cfg(unix)]
    #[test]
    fn a_request_reaches_a_child_as_the_signal_it_names() {
        use std::os::unix::process::{CommandExt, ExitStatusExt};
        for (cause, sig) in [
            (StopCause::Interrupt, libc::SIGINT),
            (StopCause::Terminate, libc::SIGTERM),
        ] {
            let mut sleep = std::process::Command::new("sleep");
            sleep.arg("30");
            // SAFETY: the closure runs in the child between fork and exec and
            // calls only signal(2), which is async-signal-safe.
            unsafe {
                sleep.pre_exec(move || {
                    if libc::signal(sig, libc::SIG_DFL) == libc::SIG_ERR {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
            let mut child = sleep.spawn().expect("sleep starts");
            super::request_stop(child.id(), cause).expect("the request");
            let status = child.wait().expect("the child ends");
            assert_eq!(status.signal(), Some(sig), "{cause:?}");
        }
    }

    /// Each exit handler runs once, in the reverse of their registration,
    /// when a process ends in an orderly way.
    #[test]
    fn exit_handlers_run_once_in_the_reverse_of_their_registration() {
        const NAME: &str =
            "stop::tests::exit_handlers_run_once_in_the_reverse_of_their_registration";
        extern "C" fn first() {
            eprintln!("first handler");
        }
        extern "C" fn second() {
            eprintln!("second handler");
        }
        if crate::fresh::case().is_some() {
            super::at_exit(first).expect("the first handler");
            super::at_exit(second).expect("the second handler");
            std::process::exit(0);
        }
        let out = crate::fresh::run(NAME, "orderly end");
        let err = String::from_utf8_lossy(&out.stderr);
        let ran: Vec<&str> = err.lines().filter(|l| l.ends_with(" handler")).collect();
        assert!(out.status.success(), "{}: {err}", out.status);
        assert_eq!(ran, ["second handler", "first handler"], "{err}");
    }

    #[test]
    fn process_id_zero_is_refused_before_any_signal() {
        let e = super::request_stop(0, StopCause::Interrupt).expect_err("refused");
        assert!(
            matches!(e, crate::OsError::Io(ref io) if io.kind() == std::io::ErrorKind::InvalidInput),
            "{e}"
        );
    }

    /// The pipe `on_stop` opens carries `FD_CLOEXEC`, so children spawned after
    /// the handlers are armed do not inherit it.
    #[cfg(unix)]
    #[test]
    fn on_stop_pipe_is_close_on_exec() {
        const NAME: &str = "stop::tests::on_stop_pipe_is_close_on_exec";
        if crate::fresh::case().is_some() {
            let open_fds = || -> Vec<libc::c_int> {
                (3..64)
                    .filter(|&fd| {
                        // SAFETY: `fcntl(F_GETFD)` inspects whether `fd` is open.
                        unsafe { libc::fcntl(fd, libc::F_GETFD) != -1 }
                    })
                    .collect()
            };
            let before = open_fds();
            let second = super::SecondStop {
                before: || {},
                line: b"",
                code: 1,
            };
            super::on_stop(|_| {}, second).expect("on_stop");
            let added: Vec<libc::c_int> = open_fds()
                .into_iter()
                .filter(|fd| !before.contains(fd))
                .collect();
            assert!(
                added.len() >= 2,
                "expected the stop pipe's two descriptors, saw {added:?}"
            );
            for fd in added {
                // SAFETY: `fd` is open (observed by `open_fds` above).
                let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
                assert!(
                    flags >= 0 && (flags & libc::FD_CLOEXEC) != 0,
                    "descriptor {fd} lacks FD_CLOEXEC (flags={flags:#x})"
                );
            }
            return;
        }
        let out = crate::fresh::run(NAME, "cloexec");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{}: {err}", out.status);
    }
}
