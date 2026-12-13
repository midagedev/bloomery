//! The Windows console under the live view: the input mode for single keys,
//! virtual terminal output, key events read through the console API, and the
//! standard error handle swapped for the pipe that holds stderr back.
//!
//! Windows has no job control, so the process is always in the foreground of
//! its console, and no signal stops it: `Ctrl+C` is the console event the
//! server's stop handlers take. Text reaches the console as text
//! ([`os::console::write`]), so a character outside the code page arrives
//! whole.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, IsTerminal};
use std::os::windows::io::{AsHandle, OwnedHandle};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use os::console::{self, InputMode, Key, OutputMode};

/// Writes to the terminal are text: a read's end that cuts a character is
/// held back for the next read.
pub(super) const TEXT_WRITES: bool = true;

/// The console input's settings when the keys were armed, and those for
/// single keys.
pub(super) struct Settings {
    orig: InputMode,
    cbreak: InputMode,
}

pub(super) static SETTINGS: OnceLock<Settings> = OnceLock::new();

/// Whether the single-key settings are in force.
static APPLIED: AtomicBool = AtomicBool::new(false);

/// The bytes of a key press not yet handed out: an arrow is the three bytes
/// of its escape sequence, as the view reads them from a terminal.
static PENDING: Mutex<VecDeque<u8>> = Mutex::new(VecDeque::new());

fn pending() -> std::sync::MutexGuard<'static, VecDeque<u8>> {
    PENDING.lock().unwrap_or_else(|e| e.into_inner())
}

impl Settings {
    /// The settings the console input has now, and those for single keys.
    pub(super) fn read() -> io::Result<Settings> {
        let orig = InputMode::current()?;
        Ok(Settings {
            orig,
            cbreak: orig.single_keys(),
        })
    }
}

/// Whether the single-key settings are in force.
pub(super) fn applied() -> bool {
    APPLIED.load(Ordering::SeqCst)
}

/// The console output's settings before the view made it take virtual
/// terminal sequences.
static OUTPUT: Mutex<Option<OutputMode>> = Mutex::new(None);

/// A copy of stderr that a child does not inherit: what the view draws on and
/// what stderr is put back to. Its console takes virtual terminal sequences
/// from here on, until [`restore_settings`].
pub(super) fn duplicate_stderr() -> io::Result<File> {
    let stderr = io::stderr();
    let own: OwnedHandle = stderr.as_handle().try_clone_to_owned()?;
    let tty = File::from(own);
    let before = console::enable_virtual_terminal(&tty)?;
    OUTPUT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert(before);
    Ok(tty)
}

/// Windows has no foreground group: the process reads its console whenever it
/// has one.
pub(super) fn foreground() -> bool {
    io::stdin().is_terminal()
}

/// The platform's signals for the view: none.
pub(super) fn take_signals() -> io::Result<()> {
    Ok(())
}

/// Puts the single-key settings on the console input unless the terminal was
/// put back for good.
pub(super) fn apply() {
    let Some(settings) = SETTINGS.get() else {
        return;
    };
    if super::GONE.load(Ordering::SeqCst) || APPLIED.load(Ordering::SeqCst) {
        return;
    }
    if settings.cbreak.apply().is_ok() {
        APPLIED.store(true, Ordering::SeqCst);
    }
}

/// Waits up to `ms` (forever when negative) for a byte of a key press;
/// `Ok(None)` when none came.
pub(super) fn key(ms: i32) -> io::Result<Option<u8>> {
    if let Some(b) = pending().pop_front() {
        return Ok(Some(b));
    }
    let timeout = u64::try_from(ms).ok().map(Duration::from_millis);
    let Some(pressed) = console::read_key(timeout)? else {
        return Ok(None);
    };
    let mut bytes = pending();
    bytes.extend(bytes_of(pressed));
    Ok(bytes.pop_front())
}

/// The bytes a terminal sends for `key`: its character in UTF-8, an arrow as
/// its escape sequence.
fn bytes_of(key: Key) -> Vec<u8> {
    match key {
        Key::Char(c) => c.to_string().into_bytes(),
        Key::Up => b"\x1b[A".to_vec(),
        Key::Down => b"\x1b[B".to_vec(),
        Key::Right => b"\x1b[C".to_vec(),
        Key::Left => b"\x1b[D".to_vec(),
    }
}

/// Makes `to` the process's stderr: what `io::stderr()` writes to, and what a
/// child started from now on inherits.
pub(super) fn redirect_stderr(to: &impl AsHandle) -> io::Result<()> {
    console::set_stderr(to)?;
    Ok(())
}

/// [`redirect_stderr`] for a panic or a second interrupt: a failure not reported.
pub(super) fn redirect_stderr_raw(to: &File) {
    let _ = console::set_stderr(to);
}

/// Writes `bytes`, UTF-8 text, to the console.
pub(super) fn write_tty(tty: &File, bytes: &[u8]) -> io::Result<()> {
    console::write(tty, &String::from_utf8_lossy(bytes))?;
    Ok(())
}

/// [`write_tty`] for a panic or a second interrupt: a failure not reported.
pub(super) fn write_raw(tty: &File, bytes: &[u8]) {
    let _ = write_tty(tty, bytes);
}

/// The console's settings back as they were: the output's, and the input's
/// when the single-key settings were in force.
pub(super) fn restore_settings() {
    if let Ok(mut before) = OUTPUT.try_lock()
        && let Some(mode) = before.take()
    {
        let _ = mode.restore();
    }
    let Some(settings) = SETTINGS.get() else {
        return;
    };
    if !APPLIED.swap(false, Ordering::SeqCst) {
        return;
    }
    let _ = settings.orig.apply();
}

#[cfg(test)]
mod tests {
    use super::{Key, bytes_of};

    /// What the view reads of an arrow is what a terminal sends for it.
    #[test]
    fn an_arrow_is_its_terminal_sequence_and_a_character_its_utf8() {
        assert_eq!(bytes_of(Key::Up), b"\x1b[A");
        assert_eq!(bytes_of(Key::Down), b"\x1b[B");
        assert_eq!(bytes_of(Key::Right), b"\x1b[C");
        assert_eq!(bytes_of(Key::Left), b"\x1b[D");
        assert_eq!(bytes_of(Key::Char('d')), b"d");
        assert_eq!(bytes_of(Key::Char('\u{1b}')), b"\x1b");
        assert_eq!(bytes_of(Key::Char('\u{e9}')), "\u{e9}".as_bytes());
    }
}
