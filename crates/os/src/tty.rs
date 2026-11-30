//! The terminal a process is attached to.

use crate::OsError;

/// What names a terminal: a file descriptor on Unix, a handle on Windows.
#[cfg(unix)]
pub use std::os::fd::AsFd as Terminal;
/// What names a terminal: a file descriptor on Unix, a handle on Windows.
#[cfg(windows)]
pub use std::os::windows::io::AsHandle as Terminal;

/// The columns and rows of the terminal `terminal` names (on Windows the
/// console's visible window, not its buffer). A stream that is not a terminal
/// is an error.
pub fn terminal_size(terminal: &impl Terminal) -> Result<(u16, u16), OsError> {
    sys::terminal_size(terminal)
}

/// Makes the terminal `terminal` names take escape sequences (colours, the
/// alternate screen, cursor moves). A Unix terminal does; a Windows console
/// takes them once asked, and one that refuses is an error. A stream that is
/// not a terminal is an error on Windows.
pub fn take_escape_sequences(terminal: &impl Terminal) -> Result<(), OsError> {
    sys::take_escape_sequences(terminal)
}

#[cfg(unix)]
mod sys {
    use std::os::fd::{AsFd, AsRawFd};

    pub(super) fn take_escape_sequences(_terminal: &impl AsFd) -> Result<(), crate::OsError> {
        Ok(())
    }

    use crate::OsError;

    pub(super) fn terminal_size(terminal: &impl AsFd) -> Result<(u16, u16), OsError> {
        let mut size = libc::winsize {
            ws_row: 0,
            ws_col: 0,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        // SAFETY: size is a writable winsize for this ioctl, which rejects a
        // descriptor that is not a terminal.
        if unsafe { libc::ioctl(terminal.as_fd().as_raw_fd(), libc::TIOCGWINSZ, &mut size) } != 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok((size.ws_col, size.ws_row))
    }
}

#[cfg(windows)]
mod sys {
    use std::os::windows::io::{AsHandle, AsRawHandle};

    use windows_sys::Win32::System::Console::{
        CONSOLE_SCREEN_BUFFER_INFO, GetConsoleScreenBufferInfo,
    };

    use crate::OsError;

    pub(super) fn take_escape_sequences(terminal: &impl AsHandle) -> Result<(), OsError> {
        crate::console::enable_virtual_terminal(terminal).map(drop)
    }

    pub(super) fn terminal_size(terminal: &impl AsHandle) -> Result<(u16, u16), OsError> {
        // SAFETY: the struct is of integers; all-zero bytes are a value of it.
        let mut info: CONSOLE_SCREEN_BUFFER_INFO = unsafe { std::mem::zeroed() };
        // SAFETY: the handle is live for the call, which rejects one that is
        // not a console screen buffer, and `info` is writable.
        let ok = unsafe {
            GetConsoleScreenBufferInfo(terminal.as_handle().as_raw_handle().cast(), &raw mut info)
        };
        if ok == 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        let w = &info.srWindow;
        let columns = i32::from(w.Right) - i32::from(w.Left) + 1;
        let rows = i32::from(w.Bottom) - i32::from(w.Top) + 1;
        let fit = |v: i32| {
            u16::try_from(v).map_err(|_| {
                OsError::Io(std::io::Error::other(format!(
                    "the console window is {columns} by {rows}"
                )))
            })
        };
        Ok((fit(columns)?, fit(rows)?))
    }
}

#[cfg(test)]
mod tests {
    use std::io::IsTerminal;

    /// Unix terminals take escape sequences as they are; a Windows stream that is not a console
    /// is refused by name.
    #[test]
    fn escape_sequences_are_taken_where_a_terminal_is() {
        let (reader, _writer) = std::io::pipe().expect("a pipe");
        let taken = super::take_escape_sequences(&reader);
        assert_eq!(taken.is_ok(), cfg!(unix), "{taken:?}");
    }

    /// A stream that is not a terminal is refused, and one that is reports a
    /// size with room for a character.
    #[test]
    fn a_terminal_has_a_size_and_a_pipe_has_none() {
        let (reader, _writer) = std::io::pipe().expect("a pipe");
        assert!(super::terminal_size(&reader).is_err());
        let stderr = std::io::stderr();
        if stderr.is_terminal() {
            let (columns, rows) = super::terminal_size(&stderr).expect("a terminal's size");
            assert!(columns > 0 && rows > 0, "{columns} x {rows}");
        }
    }
}
