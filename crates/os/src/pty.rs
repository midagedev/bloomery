//! A pseudoconsole: a terminal that a test drives a console program through,
//! the Windows counterpart of a Unix pty pair.
//!
//! The program started on it sees a console of its own: its input is what the
//! test writes (keys, `\x03` for Ctrl-C), its output what it draws, escape
//! sequences included.

use std::ffi::{OsStr, OsString, c_void};
use std::fs::File;
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};
use std::path::Path;

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE, WAIT_OBJECT_0};
use windows_sys::Win32::System::Console::{
    COORD, ClosePseudoConsole, CreatePseudoConsole, HPCON, ResizePseudoConsole,
};
use windows_sys::Win32::System::Threading::{
    CREATE_UNICODE_ENVIRONMENT, CreateProcessW, DeleteProcThreadAttributeList,
    EXTENDED_STARTUPINFO_PRESENT, GetExitCodeProcess, InitializeProcThreadAttributeList,
    PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE, PROCESS_INFORMATION, STARTF_USESTDHANDLES, STARTUPINFOEXW,
    TerminateProcess, UpdateProcThreadAttribute, WaitForSingleObject,
};

/// A program running on a pseudoconsole.
pub struct Pty {
    console: HPCON,
    input: Option<File>,
    output: Option<File>,
    process: OwnedHandle,
}

fn size_of_console(cols: u16, rows: u16) -> io::Result<COORD> {
    let side = |n: u16| {
        i16::try_from(n).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "size too big"))
    };
    Ok(COORD {
        X: side(cols)?,
        Y: side(rows)?,
    })
}

/// A `HRESULT` as the error it is: zero and above succeeded.
fn hresult(code: i32) -> io::Result<()> {
    if code >= 0 {
        Ok(())
    } else {
        Err(io::Error::from_raw_os_error(code))
    }
}

/// `arg` as one argument of a command line: quoted when it holds a space or
/// is empty. An argument with a double quote is refused: the programs a test
/// starts take none.
fn quoted(arg: &OsStr) -> io::Result<Vec<u16>> {
    let wide: Vec<u16> = arg.encode_wide().collect();
    if wide.contains(&u16::from(b'"')) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "an argument with a double quote",
        ));
    }
    if wide.is_empty()
        || wide
            .iter()
            .any(|&c| c == u16::from(b' ') || c == u16::from(b'\t'))
    {
        let mut q = vec![u16::from(b'"')];
        q.extend(wide);
        q.push(u16::from(b'"'));
        return Ok(q);
    }
    Ok(wide)
}

/// This process's environment with `extra` set, as the block `CreateProcessW`
/// takes: `NAME=value` entries sorted by name, each ended by a nul, and a nul
/// more.
fn environment(extra: &[(&str, &str)]) -> Vec<u16> {
    let mut vars: Vec<(String, OsString)> = std::env::vars_os()
        .map(|(k, v)| (k.to_string_lossy().into_owned(), v))
        .filter(|(k, _)| !extra.iter().any(|(e, _)| e.eq_ignore_ascii_case(k)))
        .collect();
    vars.extend(
        extra
            .iter()
            .map(|(k, v)| ((*k).to_owned(), OsString::from(v))),
    );
    vars.sort_by_key(|(k, _)| k.to_uppercase());
    let mut block = Vec::new();
    for (k, v) in vars {
        block.extend(OsStr::new(&k).encode_wide());
        block.push(u16::from(b'='));
        block.extend(v.encode_wide());
        block.push(0);
    }
    block.push(0);
    block
}

impl Pty {
    /// Starts `exe` with `args` on a pseudoconsole of `cols` by `rows`, in this
    /// process's environment with `env` set.
    pub fn spawn(
        exe: &Path,
        args: &[&str],
        env: &[(&str, &str)],
        cols: u16,
        rows: u16,
    ) -> io::Result<Pty> {
        let (to_child, input) = io::pipe()?;
        let (output, from_child) = io::pipe()?;
        // Everything a caller can get wrong is checked before the console
        // exists, so a refused command leaves nothing to close.
        let size = size_of_console(cols, rows)?;
        let mut line: Vec<u16> = quoted(exe.as_os_str())?;
        for arg in args {
            line.push(u16::from(b' '));
            line.extend(quoted(OsStr::new(arg))?);
        }
        line.push(0);
        let env = environment(env);
        let mut console: HPCON = 0 as HPCON;
        // SAFETY: both pipe ends are live for the call, which takes its own
        // references to them; `console` is writable.
        hresult(unsafe {
            CreatePseudoConsole(
                size,
                to_child.as_raw_handle().cast(),
                from_child.as_raw_handle().cast(),
                0,
                &raw mut console,
            )
        })?;

        let mut bytes = 0usize;
        // SAFETY: the sizing call takes no list and writes the size needed.
        unsafe { InitializeProcThreadAttributeList(std::ptr::null_mut(), 1, 0, &raw mut bytes) };
        // Aligned for the list's pointers.
        let mut storage = vec![0u64; bytes.div_ceil(8)];
        let list = storage.as_mut_ptr().cast::<c_void>();
        // SAFETY: `list` holds the `bytes` the sizing call asked for.
        if unsafe { InitializeProcThreadAttributeList(list, 1, 0, &raw mut bytes) } == 0 {
            let e = io::Error::last_os_error();
            // SAFETY: the console is the one created above.
            unsafe { ClosePseudoConsole(console) };
            return Err(e);
        }
        // SAFETY: the list is initialized for one attribute; the pseudoconsole
        // is the attribute's value itself, and outlives the process creation.
        let set = unsafe {
            UpdateProcThreadAttribute(
                list,
                0,
                PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE as usize,
                console as *const c_void,
                size_of::<HPCON>(),
                std::ptr::null_mut(),
                std::ptr::null(),
            )
        };
        let spawned = if set == 0 {
            Err(io::Error::last_os_error())
        } else {
            // SAFETY: an all-zero startup info is a valid empty one.
            let mut startup: STARTUPINFOEXW = unsafe { std::mem::zeroed() };
            startup.StartupInfo.cb = size_of::<STARTUPINFOEXW>() as u32;
            startup.lpAttributeList = list;
            // Named as none: left unset, a program started from a process whose
            // standard handles are redirected would be given those, and not the
            // pseudoconsole's.
            startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
            startup.StartupInfo.hStdInput = INVALID_HANDLE_VALUE;
            startup.StartupInfo.hStdOutput = INVALID_HANDLE_VALUE;
            startup.StartupInfo.hStdError = INVALID_HANDLE_VALUE;
            // SAFETY: an all-zero record is what the call fills in.
            let mut info: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: `line` is a writable nul-ended string, `env` a
            // nul-ended block, `startup` carries the live list, and `info`
            // is writable.
            let ok = unsafe {
                CreateProcessW(
                    std::ptr::null(),
                    line.as_mut_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT,
                    env.as_ptr().cast(),
                    std::ptr::null(),
                    &raw const startup.StartupInfo,
                    &raw mut info,
                )
            };
            if ok == 0 {
                Err(io::Error::last_os_error())
            } else {
                // SAFETY: the thread handle is the call's, owned here.
                unsafe { CloseHandle(info.hThread) };
                Ok(info.hProcess)
            }
        };
        // SAFETY: the list was initialized above and is no longer used.
        unsafe { DeleteProcThreadAttributeList(list) };
        let process = match spawned {
            Ok(h) => h,
            Err(e) => {
                // SAFETY: the console is the one created above.
                unsafe { ClosePseudoConsole(console) };
                return Err(e);
            }
        };
        // The pseudoconsole holds its own references to its pipe ends.
        drop((to_child, from_child));
        Ok(Pty {
            console,
            input: Some(File::from(OwnedHandle::from(input))),
            output: Some(File::from(OwnedHandle::from(output))),
            // SAFETY: the process handle is the call's, owned here.
            process: unsafe { OwnedHandle::from_raw_handle(process as RawHandle) },
        })
    }

    /// What the program reads: writing here is typing at it.
    ///
    /// # Panics
    /// If the input was closed by [`Pty::close_input`].
    pub fn input(&mut self) -> &mut File {
        self.input.as_mut().expect("the input is open")
    }

    /// What the program draws, to read from a thread of its own: the output
    /// ends when the program and the pseudoconsole are gone. Taken once.
    ///
    /// # Panics
    /// If it was taken already.
    pub fn take_output(&mut self) -> File {
        self.output.take().expect("the output is taken once")
    }

    /// Gives the pseudoconsole a new size.
    pub fn resize(&self, cols: u16, rows: u16) -> io::Result<()> {
        // SAFETY: the console is live until the drop.
        hresult(unsafe { ResizePseudoConsole(self.console, size_of_console(cols, rows)?) })
    }

    /// The program's exit code once it ended, `None` while it runs.
    pub fn try_wait(&self) -> io::Result<Option<u32>> {
        let h: HANDLE = self.process.as_raw_handle().cast();
        // SAFETY: the process handle is live.
        if unsafe { WaitForSingleObject(h, 0) } != WAIT_OBJECT_0 {
            return Ok(None);
        }
        let mut code = 0;
        // SAFETY: as above, and `code` is writable.
        if unsafe { GetExitCodeProcess(h, &raw mut code) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Some(code))
    }
}

impl Drop for Pty {
    fn drop(&mut self) {
        if matches!(self.try_wait(), Ok(None)) {
            // SAFETY: the process handle is live; a program a test no longer
            // wants ends here.
            unsafe { TerminateProcess(self.process.as_raw_handle().cast(), 1) };
        }
        // The pipes first: the pseudoconsole's close waits for its output to
        // be drained on some Windows, and a reader that stopped would hold it.
        self.input = None;
        self.output = None;
        // SAFETY: the console is the one `spawn` made, closed once.
        unsafe { ClosePseudoConsole(self.console) };
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::Pty;

    /// A command line that cannot be built is refused before a pseudoconsole
    /// is made: refusing it again and again opens no handle. It runs in a
    /// process of its own, whose handle count no other test moves.
    #[test]
    fn a_refused_command_line_makes_no_console() {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessHandleCount};
        const NAME: &str = "pty::tests::a_refused_command_line_makes_no_console";
        const TRIES: u32 = 32;
        if crate::fresh::case().is_some() {
            let handles = || {
                let mut count = 0u32;
                // SAFETY: the pseudo handle of this process is always valid and
                // `count` is writable.
                let ok = unsafe { GetProcessHandleCount(GetCurrentProcess(), &raw mut count) };
                assert_ne!(ok, 0, "the handle count reads");
                count
            };
            let before = handles();
            for _ in 0..TRIES {
                let e = Pty::spawn(Path::new("cmd.exe"), &["a\"b"], &[], 80, 24)
                    .err()
                    .expect("an argument with a double quote is refused");
                assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput, "{e}");
            }
            println!("handles opened: {}", handles().saturating_sub(before));
            return;
        }
        let out = crate::fresh::run(NAME, "refused");
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "{}: {said}", out.status);
        let opened: u32 = said
            .lines()
            .find_map(|l| l.strip_prefix("handles opened: "))
            .and_then(|n| n.trim().parse().ok())
            .expect("the fresh process counts its handles");
        assert!(
            opened < TRIES,
            "{opened} handles opened by {TRIES} refused spawns"
        );
    }
}
