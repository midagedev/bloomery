//! The names of this process's threads.

use crate::OsError;

/// The names of the threads this process runs now, one entry a thread, an
/// empty string for a thread without a name.
///
/// Linux: each thread's `comm`, which the kernel cuts to fifteen bytes.
/// Windows: each thread's description, which the standard library sets from
/// the name a thread is built with. macOS: refused by name.
pub fn thread_names() -> Result<Vec<String>, OsError> {
    sys::thread_names()
}

#[cfg(target_os = "linux")]
mod sys {
    use crate::OsError;

    pub(super) fn thread_names() -> Result<Vec<String>, OsError> {
        let tasks = std::fs::read_dir("/proc/self/task")?;
        // A thread that ends between the listing and its read is no thread now.
        Ok(tasks
            .filter_map(|t| std::fs::read_to_string(t.ok()?.path().join("comm")).ok())
            .map(|comm| comm.trim_end().to_owned())
            .collect())
    }
}

#[cfg(target_os = "macos")]
mod sys {
    use crate::OsError;

    pub(super) fn thread_names() -> Result<Vec<String>, OsError> {
        Err(OsError::Unsupported {
            call: "the names of the process's threads",
        })
    }
}

#[cfg(windows)]
mod sys {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE, LocalFree};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcessId, GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION,
    };

    use crate::OsError;

    pub(super) fn thread_names() -> Result<Vec<String>, OsError> {
        // SAFETY: the call takes no pointer.
        let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
        if snapshot == INVALID_HANDLE_VALUE {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        // SAFETY: `THREADENTRY32` is a C struct of integers; all-zero bytes are
        // a value of it.
        let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
        entry.dwSize = u32::try_from(size_of::<THREADENTRY32>())
            .expect("a THREADENTRY32 is smaller than a u32 holds");
        // SAFETY: the call takes no pointer.
        let me = unsafe { GetCurrentProcessId() };
        let mut names = Vec::new();
        // SAFETY: `snapshot` is the live snapshot above and `entry` a live
        // `THREADENTRY32` whose `dwSize` is set.
        let mut more = unsafe { Thread32First(snapshot, &raw mut entry) };
        while more != 0 {
            if entry.th32OwnerProcessID == me {
                // A thread that ended since the snapshot is no thread now.
                if let Some(name) = description(entry.th32ThreadID) {
                    names.push(name);
                }
            }
            // SAFETY: as above.
            more = unsafe { Thread32Next(snapshot, &raw mut entry) };
        }
        // SAFETY: `snapshot` is the live handle above, closed once.
        unsafe { CloseHandle(snapshot) };
        Ok(names)
    }

    /// The description of thread `id`, empty when it has none; `None` when the
    /// thread cannot be opened.
    fn description(id: u32) -> Option<String> {
        // SAFETY: the call takes no pointer.
        let thread = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, id) };
        if thread.is_null() {
            return None;
        }
        let mut text: *mut u16 = std::ptr::null_mut();
        // SAFETY: `thread` is the live handle above and `text` a live pointer
        // slot the call fills.
        let hr = unsafe { GetThreadDescription(thread, &raw mut text) };
        // SAFETY: `thread` is the live handle above, closed once.
        unsafe { CloseHandle(thread) };
        if hr < 0 || text.is_null() {
            return None;
        }
        let mut len = 0;
        // SAFETY: the call filled `text` with a NUL-terminated wide string.
        while unsafe { *text.add(len) } != 0 {
            len += 1;
        }
        // SAFETY: `text` holds `len` wide characters before its terminator.
        let name = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(text, len) });
        // SAFETY: the description is a `LocalAlloc` block the caller frees, once.
        unsafe { LocalFree(text.cast()) };
        Some(name)
    }
}

#[cfg(test)]
mod tests {
    /// A thread built with a name is listed under it while it runs and gone
    /// once it ends; macOS has no such list and refuses the call by name.
    #[test]
    fn a_named_thread_is_listed_while_it_runs() {
        #[cfg(any(target_os = "linux", windows))]
        {
            use std::sync::mpsc;
            use std::time::{Duration, Instant};

            // The kernel keeps 15 bytes of a thread name; a 7-digit pid (pid_max 4194304) must still fit.
            let name = format!("osn-{}", std::process::id());
            let (stop, stopped) = mpsc::channel::<()>();
            let (up, started) = mpsc::channel::<()>();
            let thread = std::thread::Builder::new()
                .name(name.clone())
                .spawn(move || {
                    up.send(()).expect("up");
                    let _ = stopped.recv();
                })
                .expect("spawn");
            started.recv().expect("the thread runs");
            let count = || {
                super::thread_names()
                    .expect("the names")
                    .iter()
                    .filter(|n| **n == name)
                    .count()
            };
            assert_eq!(count(), 1);
            stop.send(()).expect("stop");
            thread.join().expect("join");
            let until = Instant::now() + Duration::from_secs(5);
            while count() != 0 {
                assert!(Instant::now() < until, "the ended thread is still listed");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        #[cfg(target_os = "macos")]
        assert!(matches!(
            super::thread_names(),
            Err(crate::OsError::Unsupported { .. })
        ));
    }
}
