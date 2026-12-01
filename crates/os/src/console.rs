//! The Windows console under a terminal program: the escape sequences it
//! takes, the keys it reads and the text it writes.
//!
//! These are calls Unix has no counterpart of here: a Unix terminal is a file
//! descriptor with its own settings, which the caller reaches through `termios`.

use std::io;
use std::os::windows::io::{AsHandle, AsRawHandle, OwnedHandle};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows_sys::Win32::System::Console::{
    ENABLE_ECHO_INPUT, ENABLE_EXTENDED_FLAGS, ENABLE_LINE_INPUT, ENABLE_PROCESSED_OUTPUT,
    ENABLE_VIRTUAL_TERMINAL_PROCESSING, GetConsoleMode, GetStdHandle, INPUT_RECORD, KEY_EVENT,
    ReadConsoleInputW, STD_ERROR_HANDLE, STD_INPUT_HANDLE, SetConsoleCtrlHandler, SetConsoleMode,
    SetStdHandle, WriteConsoleW,
};
use windows_sys::Win32::System::Threading::{INFINITE, WaitForSingleObject};

use crate::OsError;

fn last() -> OsError {
    OsError::Io(io::Error::last_os_error())
}

/// Whether `handle` is a console's.
pub fn is_console(handle: &impl AsHandle) -> bool {
    let mut mode = 0;
    // SAFETY: the handle is live for the call, which rejects one that is not
    // a console's, and `mode` is writable.
    unsafe { GetConsoleMode(handle.as_handle().as_raw_handle().cast(), &raw mut mode) != 0 }
}

/// The settings of a console's output before [`enable_virtual_terminal`]
/// changed them.
#[derive(Clone, Copy, Debug)]
pub struct OutputMode(u32);

impl OutputMode {
    /// The settings of the process's console output now.
    pub fn current() -> Result<OutputMode, OsError> {
        let out = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open("CONOUT$")
            .map_err(OsError::Io)?;
        let mut mode = 0;
        // SAFETY: `out` is a live handle for the call, which rejects one that
        // is not a console's; `mode` is writable.
        if unsafe { GetConsoleMode(out.as_raw_handle().cast(), &raw mut mode) } == 0 {
            return Err(last());
        }
        Ok(OutputMode(mode))
    }

    /// Puts these settings back on the process's console output (`CONOUT$`,
    /// whatever the standard handles have become).
    pub fn restore(self) -> Result<(), OsError> {
        let out = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open("CONOUT$")
            .map_err(OsError::Io)?;
        let raw: HANDLE = out.as_raw_handle().cast();
        // SAFETY: `out` is a live console handle for the call.
        if unsafe { SetConsoleMode(raw, self.0) } == 0 {
            return Err(last());
        }
        Ok(())
    }
}

/// Makes the console of `handle` (an output handle) take virtual terminal
/// sequences: colours, the alternate screen, cursor moves. Windows Terminal
/// has it on already; the classic console host has it off until a program
/// asks. A console that refuses is an error. Returns the settings it had, to
/// put back.
pub fn enable_virtual_terminal(handle: &impl AsHandle) -> Result<OutputMode, OsError> {
    let raw: HANDLE = handle.as_handle().as_raw_handle().cast();
    let mut mode = 0;
    // SAFETY: as in `is_console`.
    if unsafe { GetConsoleMode(raw, &raw mut mode) } == 0 {
        return Err(last());
    }
    let want = mode | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
    // SAFETY: the handle is the live one above.
    if want != mode && unsafe { SetConsoleMode(raw, want) } == 0 {
        return Err(last());
    }
    Ok(OutputMode(mode))
}

/// Makes Ctrl-C an event for this process again. A process inherits that
/// Ctrl-C is ignored from a parent that ignores it or that started it as the
/// leader of a group of its own; a program that wants the event whatever its
/// parent did asks here, and a server that must stay as it was started does
/// not.
pub fn take_ctrl_c() -> Result<(), OsError> {
    // SAFETY: a null handler with `FALSE` clears the process's ignore flag.
    if unsafe { SetConsoleCtrlHandler(None, 0) } == 0 {
        return Err(last());
    }
    Ok(())
}

/// The console input's line settings: what to leave and what to take away
/// for a program that reads single keys.
#[derive(Clone, Copy, Debug)]
pub struct InputMode(u32);

impl InputMode {
    /// The settings of the process's console input now.
    pub fn current() -> Result<InputMode, OsError> {
        let mut mode = 0;
        // SAFETY: the call takes the process's input handle, which it rejects
        // when it is not a console's; `mode` is writable.
        if unsafe { GetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), &raw mut mode) } == 0 {
            return Err(last());
        }
        Ok(InputMode(mode))
    }

    /// These settings without line editing and echo: keys arrive as they are
    /// pressed. Ctrl-C stays a console event for the stop handlers.
    #[must_use]
    pub fn single_keys(self) -> InputMode {
        InputMode(self.0 & !(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT))
    }

    /// Puts these settings on the process's console input.
    pub fn apply(self) -> Result<(), OsError> {
        // `ENABLE_EXTENDED_FLAGS` makes the call keep the quick-edit bit this
        // value carries, as read, instead of clearing it.
        let mode = self.0 | ENABLE_EXTENDED_FLAGS;
        // SAFETY: the call takes the process's input handle.
        if unsafe { SetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), mode) } == 0 {
            return Err(last());
        }
        Ok(())
    }
}

/// A key press as a program that reads text and arrows sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    /// A key that makes a character: a letter, `Enter`, `Tab`, `Esc`.
    Char(char),
    Up,
    Down,
    Left,
    Right,
}

const VK_LEFT: u16 = 0x25;
const VK_UP: u16 = 0x26;
const VK_RIGHT: u16 = 0x27;
const VK_DOWN: u16 = 0x28;

/// The key a key-down event stands for: its character when it makes one, else
/// an arrow; `None` for a key this does not name (a modifier, a function key,
/// half of a character outside the basic plane).
pub fn key_of(unit: u16, virtual_key: u16) -> Option<Key> {
    if unit != 0 {
        return char::from_u32(u32::from(unit)).map(Key::Char);
    }
    match virtual_key {
        VK_UP => Some(Key::Up),
        VK_DOWN => Some(Key::Down),
        VK_LEFT => Some(Key::Left),
        VK_RIGHT => Some(Key::Right),
        _ => None,
    }
}

/// Waits up to `timeout` (for ever when `None`) for a key press on the
/// process's console input; `Ok(None)` when none came. Events that are not a
/// key press (a key release, the mouse, the window's size) are consumed and
/// do not end the wait.
pub fn read_key(timeout: Option<Duration>) -> Result<Option<Key>, OsError> {
    // SAFETY: the call takes no pointer.
    let input = unsafe { GetStdHandle(STD_INPUT_HANDLE) };
    let deadline = timeout.map(|t| Instant::now() + t);
    loop {
        let wait = match deadline {
            None => INFINITE,
            Some(d) => {
                let left = d.saturating_duration_since(Instant::now());
                // Rounded up, so a wait never ends before its time; one
                // millisecond short of `INFINITE` at the most.
                u32::try_from(left.as_nanos().div_ceil(1_000_000))
                    .unwrap_or(INFINITE - 1)
                    .min(INFINITE - 1)
            }
        };
        // SAFETY: the handle is the process's input; the call takes no pointer.
        match unsafe { WaitForSingleObject(input, wait) } {
            WAIT_OBJECT_0 => {}
            WAIT_TIMEOUT => return Ok(None),
            _ => return Err(last()),
        }
        // SAFETY: INPUT_RECORD is a C struct of integers; all-zero bytes are a
        // value of it.
        let mut record: INPUT_RECORD = unsafe { std::mem::zeroed() };
        let mut read = 0;
        // SAFETY: the buffer is one live record and `read` a live count.
        if unsafe { ReadConsoleInputW(input, &raw mut record, 1, &raw mut read) } == 0 {
            return Err(last());
        }
        if read == 1 && u32::from(record.EventType) == KEY_EVENT {
            // SAFETY: `EventType` says the event is a key event, the union's
            // member that is read.
            let key = unsafe { record.Event.KeyEvent };
            if key.bKeyDown != 0 {
                // SAFETY: `UnicodeChar` is the union member the console fills.
                let unit = unsafe { key.uChar.UnicodeChar };
                if let Some(k) = key_of(unit, key.wVirtualKeyCode) {
                    return Ok(Some(k));
                }
            }
        }
    }
}

/// Writes `text` to the console of `handle` (an output handle), as the
/// console reads text, so that characters outside the code page arrive whole.
/// Escape sequences are taken as the console's mode says
/// ([`enable_virtual_terminal`]).
pub fn write(handle: &impl AsHandle, text: &str) -> Result<(), OsError> {
    let raw: HANDLE = handle.as_handle().as_raw_handle().cast();
    let wide: Vec<u16> = text.encode_utf16().collect();
    let mut left = wide.as_slice();
    while !left.is_empty() {
        let len = u32::try_from(left.len()).unwrap_or(u32::MAX);
        let mut done = 0;
        // SAFETY: `left` is a live buffer of at least `len` units and `done` a
        // live count.
        let ok = unsafe { WriteConsoleW(raw, left.as_ptr(), len, &raw mut done, std::ptr::null()) };
        if ok == 0 {
            return Err(last());
        }
        left = &left[done as usize..];
    }
    Ok(())
}

/// The duplicate of a handle that [`set_stderr`] made the process's standard
/// error, owned here until the next call replaces it.
static STDERR_OWNED: Mutex<Option<OwnedHandle>> = Mutex::new(None);

/// Makes `handle` (an output handle) the process's standard error: what
/// `io::stderr()` and a child's inherited stderr write to from now on.
///
/// The process takes its own duplicate of `handle` for it, so `handle` may be
/// closed as soon as the call returns, whether or not the call succeeded. The
/// duplicate stays open until the next call replaces it, and the standard error
/// the process started with is never closed.
pub fn set_stderr(handle: &impl AsHandle) -> Result<(), OsError> {
    let own = handle
        .as_handle()
        .try_clone_to_owned()
        .map_err(OsError::Io)?;
    let mut held = STDERR_OWNED.lock().unwrap_or_else(PoisonError::into_inner);
    // SAFETY: `own` stays open: it is stored in `held` below until a later call
    // replaces it, after that call has made its own duplicate the standard error.
    if unsafe { SetStdHandle(STD_ERROR_HANDLE, own.as_raw_handle().cast()) } == 0 {
        return Err(last());
    }
    *held = Some(own);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Key, VK_DOWN, VK_LEFT, VK_RIGHT, VK_UP, key_of};

    #[test]
    fn a_key_with_a_character_is_that_character_and_an_arrow_is_an_arrow() {
        assert_eq!(key_of(u16::from(b'd'), 0x44), Some(Key::Char('d')));
        assert_eq!(key_of(0x1b, 0x1b), Some(Key::Char('\u{1b}')), "Esc");
        assert_eq!(key_of(u16::from(b'\t'), 0x09), Some(Key::Char('\t')));
        assert_eq!(key_of(0, VK_UP), Some(Key::Up));
        assert_eq!(key_of(0, VK_DOWN), Some(Key::Down));
        assert_eq!(key_of(0, VK_LEFT), Some(Key::Left));
        assert_eq!(key_of(0, VK_RIGHT), Some(Key::Right));
        assert_eq!(key_of(0, 0x10), None, "Shift alone");
        assert_eq!(key_of(0xd83d, 0), None, "half of a pair");
    }

    /// The standard error set from a handle outlives that handle: what the
    /// process writes to it after the handle is closed still arrives. It runs
    /// in a process of its own, whose standard error it changes.
    #[test]
    fn the_standard_error_outlives_the_handle_it_was_set_from() {
        use std::io::Read;
        const NAME: &str = "console::tests::the_standard_error_outlives_the_handle_it_was_set_from";
        if crate::fresh::case().is_some() {
            let (mut read, write) = std::io::pipe().expect("a pipe");
            super::set_stderr(&write).expect("the standard error is set");
            drop(write);
            eprintln!("through the duplicate");
            let mut got = [0u8; 64];
            let n = read.read(&mut got).expect("the pipe reads");
            println!("arrived: {}", String::from_utf8_lossy(&got[..n]).trim_end());
            return;
        }
        let out = crate::fresh::run(NAME, "stderr");
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "{}: {said}", out.status);
        assert!(said.contains("arrived: through the duplicate"), "{said}");
    }
}
