//! bloomery-os: the one owner of the operating-system calls the host chain
//! makes, so that what Linux and macOS do differently is written once.
//!
//! Every call here has a Linux body — the call the kernel has — a macOS
//! body and a Windows body: the call that platform has, or a named refusal
//! ([`OsError::Unsupported`]) when it has none. A platform with none of the
//! three is a compile error, never a silent fallback: a caller that gets a
//! refusal handles it by name, as it already handles the kernel's.
//!
//! The Linux bodies are the ones the callers had before this crate existed,
//! moved here unchanged; the macOS bodies are the forms the Mac port map
//! names; the Windows bodies call Win32 through `windows-sys`. A type the
//! platforms shape differently (a `mincore` vector, a `statvfs` field, a
//! file descriptor against a handle) is settled here, so every caller sees
//! one signature and writes no `cfg`.

use std::fs::File;
use std::path::Path;

#[cfg(unix)]
use std::ffi::CString;

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
compile_error!(
    "bloomery-os has a body for Linux, macOS and Windows only; add this platform's calls here"
);

/// A refusal by the platform: a call it does not have, or one the kernel
/// refused.
#[derive(Debug)]
pub enum OsError {
    /// The platform has no such call; `call` names it.
    Unsupported { call: &'static str },
    /// The kernel refused the call.
    Io(std::io::Error),
}

impl OsError {
    /// Whether the call is one the platform does not have, or one the kernel
    /// does not know: the two refusals the populate fallback stands for.
    fn is_no_advice(&self) -> bool {
        match self {
            Self::Unsupported { .. } => true,
            #[cfg(unix)]
            Self::Io(e) => e.raw_os_error() == Some(libc::EINVAL),
            #[cfg(windows)]
            Self::Io(e) => e.kind() == std::io::ErrorKind::InvalidInput,
        }
    }
}

impl std::fmt::Display for OsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported { call } => write!(f, "unsupported on this platform: {call}"),
            Self::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for OsError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Unsupported { .. } => None,
        }
    }
}

impl From<std::io::Error> for OsError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<OsError> for std::io::Error {
    fn from(e: OsError) -> Self {
        match e {
            OsError::Unsupported { call } => std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                format!("unsupported on this platform: {call}"),
            ),
            OsError::Io(e) => e,
        }
    }
}

/// `p` as a C string; a path holding a NUL is refused.
#[cfg(unix)]
fn c_path(p: &Path) -> Result<CString, OsError> {
    use std::os::unix::ffi::OsStrExt;
    CString::new(p.as_os_str().as_bytes())
        .map_err(|e| OsError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, e)))
}

// ------------------------------------------------------------------- affinity

/// Whether a thread starts with the affinity mask of the thread that spawned
/// it: Linux does. Windows starts a new thread on the process's own mask, so
/// a pin of the spawner reaches no thread it spawns.
pub const THREAD_INHERITS_AFFINITY: bool = cfg!(not(windows));

/// The cpus the calling thread may run on, ascending.
///
/// Linux: the kernel's mask for the calling thread, read into a buffer that
/// grows until the mask fits. macOS: every logical cpu of the machine, for
/// the platform has no per-thread mask. Windows: the cpus of the thread's
/// group affinity; a machine with more than one processor group (over 64
/// logical cpus, split) is refused by name, never cut to its first group.
#[cfg(target_os = "linux")]
pub fn mask_cpus() -> Result<Vec<u32>, OsError> {
    let mut words = 16usize;
    loop {
        let mut set = vec![0u64; words];
        let bytes = words * std::mem::size_of::<u64>();
        // SAFETY: `set` is `bytes` writable bytes, and `sched_getaffinity`
        // writes at most that many.
        let rc = unsafe { libc::sched_getaffinity(0, bytes, set.as_mut_ptr().cast()) };
        if rc == 0 {
            return Ok(set
                .iter()
                .enumerate()
                .flat_map(|(w, &bits)| {
                    (0..64u32)
                        .filter(move |b| bits >> b & 1 == 1)
                        .map(move |b| w as u32 * 64 + b)
                })
                .collect());
        }
        let e = std::io::Error::last_os_error();
        // EINVAL: the mask is wider than the buffer.
        if e.raw_os_error() != Some(libc::EINVAL) || words >= 1 << 14 {
            return Err(OsError::Io(e));
        }
        words *= 2;
    }
}

/// The cpus the calling thread may run on, ascending.
///
/// Linux: the kernel's mask for the calling thread, read into a buffer that
/// grows until the mask fits. macOS: every logical cpu of the machine, for
/// the platform has no per-thread mask. Windows: the cpus of the thread's
/// group affinity; a machine with more than one processor group (over 64
/// logical cpus, split) is refused by name, never cut to its first group.
#[cfg(target_os = "macos")]
pub fn mask_cpus() -> Result<Vec<u32>, OsError> {
    let n = logical_cpus()?;
    Ok((0..n).collect())
}

/// The cpus the calling thread may run on, ascending.
///
/// Linux: the kernel's mask for the calling thread, read into a buffer that
/// grows until the mask fits. macOS: every logical cpu of the machine, for
/// the platform has no per-thread mask. Windows: the cpus of the thread's
/// group affinity; a machine with more than one processor group (over 64
/// logical cpus, split) is refused by name, never cut to its first group.
#[cfg(windows)]
pub fn mask_cpus() -> Result<Vec<u32>, OsError> {
    use windows_sys::Win32::System::SystemInformation::GROUP_AFFINITY;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadGroupAffinity};
    win::one_group()?;
    let mut affinity = GROUP_AFFINITY {
        Mask: 0,
        Group: 0,
        Reserved: [0; 3],
    };
    // SAFETY: the pseudo handle of the calling thread is always valid, and
    // `affinity` is storage for one `GROUP_AFFINITY`, which the call fills.
    if unsafe { GetThreadGroupAffinity(GetCurrentThread(), &raw mut affinity) } == 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    Ok((0..usize::BITS)
        .filter(|b| affinity.Mask >> b & 1 == 1)
        .collect())
}

/// The machine's logical cpu count (`hw.logicalcpu`).
#[cfg(target_os = "macos")]
fn logical_cpus() -> Result<u32, OsError> {
    sysctl_u32("hw.logicalcpu")
}

/// Set the calling thread's mask to `cpus`.
///
/// Linux: the kernel's mask for the calling thread. macOS: the platform has
/// no per-thread mask, so the call is refused by name. Windows: the thread's
/// affinity mask in its one processor group; a cpu past the group's 64, an
/// empty set, or a machine with several groups is refused by name.
#[cfg(target_os = "linux")]
pub fn set_mask(cpus: &[u32]) -> Result<(), OsError> {
    let named = 8 * std::mem::size_of::<libc::cpu_set_t>();
    for &c in cpus {
        if c as usize >= named {
            return Err(OsError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("cpu {c} is past the {named} a cpu_set_t names"),
            )));
        }
    }
    // SAFETY: `set` is a zeroed cpu_set_t only written through CPU_SET with
    // indices below its own bit count, and sched_setaffinity reads it with
    // the matching size.
    let rc = unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &c in cpus {
            libc::CPU_SET(c as usize, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set)
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(OsError::Io(std::io::Error::last_os_error()))
    }
}

/// Set the calling thread's mask to `cpus`.
///
/// Linux: the kernel's mask for the calling thread. macOS: the platform has
/// no per-thread mask, so the call is refused by name. Windows: the thread's
/// affinity mask in its one processor group; a cpu past the group's 64, an
/// empty set, or a machine with several groups is refused by name.
#[cfg(target_os = "macos")]
pub fn set_mask(_cpus: &[u32]) -> Result<(), OsError> {
    Err(OsError::Unsupported {
        call: "sched_setaffinity",
    })
}

/// Set the calling thread's mask to `cpus`.
///
/// Linux: the kernel's mask for the calling thread. macOS: the platform has
/// no per-thread mask, so the call is refused by name. Windows: the thread's
/// affinity mask in its one processor group; a cpu past the group's 64, an
/// empty set, or a machine with several groups is refused by name.
#[cfg(windows)]
pub fn set_mask(cpus: &[u32]) -> Result<(), OsError> {
    win::one_group()?;
    let mut mask = 0usize;
    for &c in cpus {
        if c >= usize::BITS {
            return Err(OsError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "cpu {c} is past the {} a processor group names",
                    usize::BITS
                ),
            )));
        }
        mask |= 1usize << c;
    }
    win::set_thread_mask(mask)
}

/// Pin the calling thread to one logical cpu.
///
/// Linux: the kernel's mask, set to that one cpu. macOS: the platform has no
/// per-thread mask, so the call is refused by name and the pool floats.
/// Windows: the thread's affinity mask, set to that one cpu.
#[cfg(target_os = "linux")]
pub fn pin(cpu: u32) -> Result<(), OsError> {
    set_mask(&[cpu])
}

/// Pin the calling thread to one logical cpu.
///
/// Linux: the kernel's mask, set to that one cpu. macOS: the platform has no
/// per-thread mask, so the call is refused by name and the pool floats.
/// Windows: the thread's affinity mask, set to that one cpu.
#[cfg(target_os = "macos")]
pub fn pin(_cpu: u32) -> Result<(), OsError> {
    Err(OsError::Unsupported {
        call: "sched_setaffinity",
    })
}

/// Pin the calling thread to one logical cpu.
///
/// Linux: the kernel's mask, set to that one cpu. macOS: the platform has no
/// per-thread mask, so the call is refused by name and the pool floats.
/// Windows: the thread's affinity mask, set to that one cpu.
#[cfg(windows)]
pub fn pin(cpu: u32) -> Result<(), OsError> {
    set_mask(&[cpu])
}

/// Widen the calling thread's mask to every cpu the set can name.
///
/// Linux: the kernel's mask, set to every cpu it names. macOS: the platform
/// has no per-thread mask to widen — a thread there runs on every cpu — so
/// the call has nothing to do and says so. Windows: the thread's affinity
/// mask, set to the process's own.
#[cfg(target_os = "linux")]
pub fn float_everywhere() -> Result<(), OsError> {
    let max = u32::try_from(8 * std::mem::size_of::<libc::cpu_set_t>())
        .expect("a cpu_set_t names fewer cpus than a u32 holds");
    let cpus: Vec<u32> = (0..max).collect();
    set_mask(&cpus)
}

/// Widen the calling thread's mask to every cpu the set can name.
///
/// Linux: the kernel's mask, set to every cpu it names. macOS: the platform
/// has no per-thread mask to widen — a thread there runs on every cpu — so
/// the call has nothing to do and says so. Windows: the thread's affinity
/// mask, set to the process's own.
#[cfg(target_os = "macos")]
pub fn float_everywhere() -> Result<(), OsError> {
    Ok(())
}

/// Widen the calling thread's mask to every cpu the set can name.
///
/// Linux: the kernel's mask, set to every cpu it names. macOS: the platform
/// has no per-thread mask to widen — a thread there runs on every cpu — so
/// the call has nothing to do and says so. Windows: the thread's affinity
/// mask, set to the process's own.
#[cfg(windows)]
pub fn float_everywhere() -> Result<(), OsError> {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
    win::one_group()?;
    let (mut process, mut system) = (0usize, 0usize);
    // SAFETY: the pseudo handle of this process is always valid, and both
    // masks are live `usize`s the call writes.
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &raw mut process, &raw mut system) }
        == 0
    {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    win::set_thread_mask(process)
}

/// The logical cpu the calling thread is running on this instant.
///
/// Linux: `sched_getcpu`. macOS: the platform names no cpu a thread is on, so
/// the call is refused by name. Windows: the processor number of the thread's
/// group; a machine with more than one processor group is refused by name.
#[cfg(target_os = "linux")]
pub fn running_cpu() -> Result<u32, OsError> {
    // SAFETY: the call takes no pointer.
    let cpu = unsafe { libc::sched_getcpu() };
    u32::try_from(cpu).map_err(|_| OsError::Io(std::io::Error::last_os_error()))
}

/// The logical cpu the calling thread is running on this instant.
///
/// Linux: `sched_getcpu`. macOS: the platform names no cpu a thread is on, so
/// the call is refused by name. Windows: the processor number of the thread's
/// group; a machine with more than one processor group is refused by name.
#[cfg(target_os = "macos")]
pub fn running_cpu() -> Result<u32, OsError> {
    Err(OsError::Unsupported {
        call: "sched_getcpu",
    })
}

/// The logical cpu the calling thread is running on this instant.
///
/// Linux: `sched_getcpu`. macOS: the platform names no cpu a thread is on, so
/// the call is refused by name. Windows: the processor number of the thread's
/// group; a machine with more than one processor group is refused by name.
#[cfg(windows)]
pub fn running_cpu() -> Result<u32, OsError> {
    use windows_sys::Win32::System::Threading::GetCurrentProcessorNumber;
    win::one_group()?;
    // SAFETY: the call takes no pointer.
    Ok(unsafe { GetCurrentProcessorNumber() })
}

// -------------------------------------------------------------------- rusage

/// The page faults the calling thread has taken, minor and major.
///
/// Linux: the kernel's count for the calling thread. macOS and Windows: the
/// platform counts a process, not a thread, so the call is refused by name.
#[cfg(target_os = "linux")]
pub fn thread_faults() -> Result<u64, OsError> {
    // SAFETY: `rusage` is a C struct of integers; all-zero bytes are a value of it.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `usage` is a live, writable `rusage` for the duration of the call.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut usage) };
    assert_eq!(rc, 0, "getrusage(RUSAGE_THREAD)");
    Ok(u64::try_from(usage.ru_minflt + usage.ru_majflt).expect("a fault count is not negative"))
}

/// The page faults the calling thread has taken, minor and major.
///
/// Linux: the kernel's count for the calling thread. macOS and Windows: the
/// platform counts a process, not a thread, so the call is refused by name.
#[cfg(any(target_os = "macos", windows))]
pub fn thread_faults() -> Result<u64, OsError> {
    Err(OsError::Unsupported {
        call: "getrusage(RUSAGE_THREAD)",
    })
}

// ---------------------------------------------------------------------- file

/// The open flag a direct read carries, where the platform has one: Linux's
/// `O_DIRECT`, Windows' `FILE_FLAG_NO_BUFFERING`. macOS turns the cache off
/// with a descriptor command (`F_NOCACHE`), not an open flag, so it has none.
#[cfg(target_os = "linux")]
pub const DIRECT_FLAG: Option<u32> = Some(libc::O_DIRECT as u32);

/// The open flag a direct read carries, where the platform has one: Linux's
/// `O_DIRECT`, Windows' `FILE_FLAG_NO_BUFFERING`. macOS turns the cache off
/// with a descriptor command (`F_NOCACHE`), not an open flag, so it has none.
#[cfg(target_os = "macos")]
pub const DIRECT_FLAG: Option<u32> = None;

/// The open flag a direct read carries, where the platform has one: Linux's
/// `O_DIRECT`, Windows' `FILE_FLAG_NO_BUFFERING`. macOS turns the cache off
/// with a descriptor command (`F_NOCACHE`), not an open flag, so it has none.
#[cfg(windows)]
pub const DIRECT_FLAG: Option<u32> =
    Some(windows_sys::Win32::Storage::FileSystem::FILE_FLAG_NO_BUFFERING);

/// `path` opened for reads that bypass the page cache.
///
/// Linux: the `O_DIRECT` flag. macOS: the flag has no counterpart, so the
/// file is opened and its cache turned off with `F_NOCACHE`. Windows:
/// `FILE_FLAG_NO_BUFFERING`. On Linux and Windows the caller owes the
/// device's alignment: every read's offset and length a multiple of the
/// logical sector size (4096 covers every drive) and the buffer's address on
/// that boundary; a read that is not is the kernel's refusal, by name.
#[cfg(target_os = "linux")]
pub fn open_direct(path: &Path) -> Result<File, OsError> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .map_err(OsError::Io)
}

/// `path` opened for reads that bypass the page cache.
///
/// Linux: the `O_DIRECT` flag. macOS: the flag has no counterpart, so the
/// file is opened and its cache turned off with `F_NOCACHE`. Windows:
/// `FILE_FLAG_NO_BUFFERING`. On Linux and Windows the caller owes the
/// device's alignment: every read's offset and length a multiple of the
/// logical sector size (4096 covers every drive) and the buffer's address on
/// that boundary; a read that is not is the kernel's refusal, by name.
#[cfg(target_os = "macos")]
pub fn open_direct(path: &Path) -> Result<File, OsError> {
    use std::os::fd::AsRawFd;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .open(path)
        .map_err(OsError::Io)?;
    // SAFETY: the descriptor is this file's own and lives across the call.
    let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
    if rc != 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    Ok(file)
}

/// `path` opened for reads that bypass the page cache.
///
/// Linux: the `O_DIRECT` flag. macOS: the flag has no counterpart, so the
/// file is opened and its cache turned off with `F_NOCACHE`. Windows:
/// `FILE_FLAG_NO_BUFFERING`. On Linux and Windows the caller owes the
/// device's alignment: every read's offset and length a multiple of the
/// logical sector size (4096 covers every drive) and the buffer's address on
/// that boundary; a read that is not is the kernel's refusal, by name.
#[cfg(windows)]
pub fn open_direct(path: &Path) -> Result<File, OsError> {
    use std::os::windows::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(windows_sys::Win32::Storage::FileSystem::FILE_FLAG_NO_BUFFERING)
        .open(path)
        .map_err(OsError::Io)
}

/// Rename `from` to `to`, refused when `to` exists.
///
/// Linux: `renameat2` with `RENAME_NOREPLACE`. macOS: `renamex_np` with
/// `RENAME_EXCL`. Windows: `MoveFileExW` without `MOVEFILE_REPLACE_EXISTING`,
/// which refuses an existing target with `ERROR_ALREADY_EXISTS`.
#[cfg(target_os = "linux")]
pub fn rename_noreplace(from: &Path, to: &Path) -> Result<(), OsError> {
    let (a, b) = (c_path(from)?, c_path(to)?);
    // SAFETY: both are NUL-terminated paths that live across the call.
    let rc = unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            a.as_ptr(),
            libc::AT_FDCWD,
            b.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(OsError::Io(std::io::Error::last_os_error()))
    }
}

/// Rename `from` to `to`, refused when `to` exists.
///
/// Linux: `renameat2` with `RENAME_NOREPLACE`. macOS: `renamex_np` with
/// `RENAME_EXCL`. Windows: `MoveFileExW` without `MOVEFILE_REPLACE_EXISTING`,
/// which refuses an existing target with `ERROR_ALREADY_EXISTS`.
#[cfg(target_os = "macos")]
pub fn rename_noreplace(from: &Path, to: &Path) -> Result<(), OsError> {
    let (a, b) = (c_path(from)?, c_path(to)?);
    // SAFETY: both are NUL-terminated paths that live across the call.
    let rc = unsafe { libc::renamex_np(a.as_ptr(), b.as_ptr(), libc::RENAME_EXCL) };
    if rc == 0 {
        Ok(())
    } else {
        Err(OsError::Io(std::io::Error::last_os_error()))
    }
}

/// Rename `from` to `to`, refused when `to` exists.
///
/// Linux: `renameat2` with `RENAME_NOREPLACE`. macOS: `renamex_np` with
/// `RENAME_EXCL`. Windows: `MoveFileExW` without `MOVEFILE_REPLACE_EXISTING`,
/// which refuses an existing target with `ERROR_ALREADY_EXISTS`.
#[cfg(windows)]
pub fn rename_noreplace(from: &Path, to: &Path) -> Result<(), OsError> {
    use windows_sys::Win32::Storage::FileSystem::MoveFileExW;
    let (a, b) = (win::wide_path(from)?, win::wide_path(to)?);
    // SAFETY: both are NUL-terminated wide strings that live across the call.
    if unsafe { MoveFileExW(a.as_ptr(), b.as_ptr(), 0) } == 0 {
        Err(OsError::Io(std::io::Error::last_os_error()))
    } else {
        Ok(())
    }
}

/// Bytes free to this process on the filesystem that holds `dir`.
///
/// Linux: the `statvfs` fields as they are. macOS: the same fields, whose
/// widths that platform sets differently, widened to the same numbers.
/// Windows: `GetDiskFreeSpaceExW`'s bytes available to the caller, which
/// counts the caller's disk quota.
#[cfg(target_os = "linux")]
pub fn free_bytes(dir: &Path) -> Result<u64, OsError> {
    let c = c_path(dir)?;
    let mut st = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `c` is a NUL-terminated path that lives across the call, and
    // `st` is storage for one `statvfs`, which the call fills on success.
    if unsafe { libc::statvfs(c.as_ptr(), st.as_mut_ptr()) } != 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    // SAFETY: the call returned 0, so it wrote every field of `st`.
    let st = unsafe { st.assume_init() };
    Ok(st.f_bavail.saturating_mul(st.f_frsize))
}

/// Bytes free to this process on the filesystem that holds `dir`.
///
/// Linux: the `statvfs` fields as they are. macOS: the same fields, whose
/// widths that platform sets differently, widened to the same numbers.
/// Windows: `GetDiskFreeSpaceExW`'s bytes available to the caller, which
/// counts the caller's disk quota.
#[cfg(target_os = "macos")]
pub fn free_bytes(dir: &Path) -> Result<u64, OsError> {
    let c = c_path(dir)?;
    let mut st = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: as in the Linux body: `c` is a NUL-terminated path that lives
    // across the call, and `st` is storage for one `statvfs`.
    if unsafe { libc::statvfs(c.as_ptr(), st.as_mut_ptr()) } != 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    // SAFETY: the call returned 0, so it wrote every field of `st`.
    let st = unsafe { st.assume_init() };
    // `f_bavail` is a 32-bit count on macOS and `f_frsize` a 64-bit one: the
    // same numbers Linux's fields hold, widened once.
    Ok(u64::from(st.f_bavail).saturating_mul(st.f_frsize))
}

/// Bytes free to this process on the filesystem that holds `dir`.
///
/// Linux: the `statvfs` fields as they are. macOS: the same fields, whose
/// widths that platform sets differently, widened to the same numbers.
/// Windows: `GetDiskFreeSpaceExW`'s bytes available to the caller, which
/// counts the caller's disk quota.
#[cfg(windows)]
pub fn free_bytes(dir: &Path) -> Result<u64, OsError> {
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let w = win::wide_path(dir)?;
    let mut available = 0u64;
    // SAFETY: `w` is a NUL-terminated wide string that lives across the call,
    // `available` a live `u64`, and the two null pointers say the totals are
    // not asked for.
    let rc = unsafe {
        GetDiskFreeSpaceExW(
            w.as_ptr(),
            &raw mut available,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if rc == 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    Ok(available)
}

/// The file offset or length `v` as the page-cache calls take it.
#[cfg(target_os = "linux")]
fn off(v: u64) -> Result<libc::off_t, OsError> {
    libc::off_t::try_from(v).map_err(|_| {
        OsError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{v} passes off_t"),
        ))
    })
}

/// Drop the clean pages of `file` over `at .. at + len` from the page cache.
///
/// Linux: `posix_fadvise(DONTNEED)`. macOS and Windows: the platform has no
/// such call (Windows keeps its cache's pages until the cache manager trims
/// them), so it is refused by name.
#[cfg(target_os = "linux")]
pub fn fadvise_dontneed(file: &File, at: u64, len: u64) -> Result<(), OsError> {
    use std::os::fd::AsRawFd;
    let (at, len) = (off(at)?, off(len)?);
    // SAFETY: the descriptor is the file's own and lives across the call;
    // fadvise reads and writes no memory of ours.
    let rc = unsafe { libc::posix_fadvise(file.as_raw_fd(), at, len, libc::POSIX_FADV_DONTNEED) };
    if rc == 0 {
        Ok(())
    } else {
        Err(OsError::Io(std::io::Error::from_raw_os_error(rc)))
    }
}

/// Drop the clean pages of `file` over `at .. at + len` from the page cache.
///
/// Linux: `posix_fadvise(DONTNEED)`. macOS and Windows: the platform has no
/// such call (Windows keeps its cache's pages until the cache manager trims
/// them), so it is refused by name.
#[cfg(any(target_os = "macos", windows))]
pub fn fadvise_dontneed(_file: &File, _at: u64, _len: u64) -> Result<(), OsError> {
    Err(OsError::Unsupported {
        call: "posix_fadvise",
    })
}

/// Write the bytes of `file` over `at .. at + len` out to the drive.
///
/// Linux: `sync_file_range` over the range. macOS: the platform has no
/// ranged write-out, so the whole file is synced with `F_FULLFSYNC`.
/// Windows: no ranged write-out either, so the whole file is flushed with
/// `FlushFileBuffers`, which needs the file open for writing.
#[cfg(target_os = "linux")]
pub fn sync_range(file: &File, at: u64, len: u64) -> Result<(), OsError> {
    use std::os::fd::AsRawFd;
    let (fd, at, len) = (file.as_raw_fd(), off(at)?, off(len)?);
    let flags = libc::SYNC_FILE_RANGE_WAIT_BEFORE
        | libc::SYNC_FILE_RANGE_WRITE
        | libc::SYNC_FILE_RANGE_WAIT_AFTER;
    // SAFETY: the descriptor is the caller's own and lives across the call; the
    // call reads no memory of ours.
    if unsafe { libc::sync_file_range(fd, at, len, flags) } != 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    Ok(())
}

/// Write the bytes of `file` over `at .. at + len` out to the drive.
///
/// Linux: `sync_file_range` over the range. macOS: the platform has no
/// ranged write-out, so the whole file is synced with `F_FULLFSYNC`.
/// Windows: no ranged write-out either, so the whole file is flushed with
/// `FlushFileBuffers`, which needs the file open for writing.
#[cfg(target_os = "macos")]
pub fn sync_range(file: &File, _at: u64, _len: u64) -> Result<(), OsError> {
    use std::os::fd::AsRawFd;
    // SAFETY: the descriptor is the file's own and lives across the call.
    let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_FULLFSYNC, 0) };
    if rc != 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    Ok(())
}

/// Write the bytes of `file` over `at .. at + len` out to the drive.
///
/// Linux: `sync_file_range` over the range. macOS: the platform has no
/// ranged write-out, so the whole file is synced with `F_FULLFSYNC`.
/// Windows: no ranged write-out either, so the whole file is flushed with
/// `FlushFileBuffers`, which needs the file open for writing.
#[cfg(windows)]
pub fn sync_range(file: &File, _at: u64, _len: u64) -> Result<(), OsError> {
    file.sync_all().map_err(OsError::Io)
}

// --------------------------------------------------------------------- host

/// The smallest base page a row room can count in, in bytes.
const MIN_PAGE: u64 = 4096;

/// The host's base page size in bytes: the unit every page-aligned mapping
/// and every row-room count holds.
///
/// Linux and macOS: `sysconf(_SC_PAGESIZE)`. Windows: `GetSystemInfo`'s
/// `dwPageSize`. A host whose base page is not a power of two, or is under
/// [`MIN_PAGE`] bytes, is refused by name: the row room counts pages, and a
/// page it cannot count in is a page it cannot size a room in.
pub fn page_bytes() -> Result<u64, OsError> {
    counted_page(base_page()?)
}

/// The host's base page as the platform reports it, before it is judged.
#[cfg(unix)]
fn base_page() -> Result<u64, OsError> {
    // SAFETY: `sysconf` reads no memory of ours and writes none.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page <= 0 {
        return Err(OsError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "sysconf(_SC_PAGESIZE) is not a page size",
        )));
    }
    Ok(page as u64)
}

/// The host's base page as the platform reports it, before it is judged.
#[cfg(windows)]
fn base_page() -> Result<u64, OsError> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
    // SAFETY: `SYSTEM_INFO` is a C struct of integers and pointers; all-zero
    // bytes are a value of it.
    let mut info: SYSTEM_INFO = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is storage for one `SYSTEM_INFO`, which the call fills.
    unsafe { GetSystemInfo(&raw mut info) };
    Ok(u64::from(info.dwPageSize))
}

/// A base page size the row room can count in: a power of two of at least
/// [`MIN_PAGE`] bytes.
fn counted_page(page: u64) -> Result<u64, OsError> {
    if page < MIN_PAGE || !page.is_power_of_two() {
        return Err(OsError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "the base page is {page} B: a power of two of at least {MIN_PAGE} B is what the \
                 row room counts in"
            ),
        )));
    }
    Ok(page)
}

/// The host's memory: what it has, and what this process may use of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostMemory {
    /// The machine's total memory in bytes.
    pub total_bytes: u64,
    /// The memory available to this process, in bytes.
    pub available_bytes: u64,
}

/// The host's total and available memory.
///
/// Linux: `/proc/meminfo`'s `MemTotal` and `MemAvailable`. macOS: the
/// machine's `hw.memsize` and its host statistics' free and inactive
/// pages. Windows: `GlobalMemoryStatusEx`'s physical total and available
/// bytes. A field the platform does not report is refused by name, never
/// read as 0.
#[cfg(target_os = "linux")]
pub fn host_memory() -> Result<HostMemory, OsError> {
    let text = std::fs::read_to_string("/proc/meminfo").map_err(|e| {
        OsError::Io(std::io::Error::new(
            e.kind(),
            format!("read /proc/meminfo: {e}"),
        ))
    })?;
    let (total, available) = meminfo_bytes(&text)?;
    Ok(HostMemory {
        total_bytes: total,
        available_bytes: available,
    })
}

/// The host's total and available memory.
///
/// Linux: `/proc/meminfo`'s `MemTotal` and `MemAvailable`. macOS: the
/// machine's `hw.memsize` and its host statistics' free and inactive
/// pages. Windows: `GlobalMemoryStatusEx`'s physical total and available
/// bytes. A field the platform does not report is refused by name, never
/// read as 0.
#[cfg(target_os = "macos")]
pub fn host_memory() -> Result<HostMemory, OsError> {
    let total_bytes = sysctl_u64("hw.memsize")?;
    let page = page_bytes()?;
    let mut statistics = std::mem::MaybeUninit::<libc::vm_statistics64>::uninit();
    let mut count = libc::HOST_VM_INFO64_COUNT;
    // The libc crate marks `mach_host_self` deprecated in favour of the
    // `mach2` crate, which this workspace does not carry; the host's
    // statistics come through it.
    #[allow(deprecated)]
    // SAFETY: `mach_host_self` takes no arguments and touches no memory of
    // ours; it returns the host port this task may query.
    let host = unsafe { libc::mach_host_self() };
    // SAFETY: `statistics` is storage for one `vm_statistics64` and `count`
    // the number of fields the call writes; the call fills them on success.
    let rc = unsafe {
        libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            (&raw mut statistics).cast(),
            &raw mut count,
        )
    };
    if rc != libc::KERN_SUCCESS {
        return Err(OsError::Io(std::io::Error::other(format!(
            "host_statistics64(HOST_VM_INFO64) returned kern_return {rc}"
        ))));
    }
    // SAFETY: the call returned `KERN_SUCCESS`, so it wrote the statistics.
    let statistics = unsafe { statistics.assume_init() };
    // Purgeable pages sit on the active and inactive queues too, so they are
    // not added again.
    let pages = statistics
        .free_count
        .saturating_add(statistics.inactive_count);
    Ok(HostMemory {
        total_bytes,
        available_bytes: u64::from(pages).saturating_mul(page),
    })
}

/// The host's total and available memory.
///
/// Linux: `/proc/meminfo`'s `MemTotal` and `MemAvailable`. macOS: the
/// machine's `hw.memsize` and its host statistics' free and inactive
/// pages. Windows: `GlobalMemoryStatusEx`'s physical total and available
/// bytes. A field the platform does not report is refused by name, never
/// read as 0.
#[cfg(windows)]
pub fn host_memory() -> Result<HostMemory, OsError> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: `MEMORYSTATUSEX` is a C struct of integers; all-zero bytes are
    // a value of it.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = u32::try_from(size_of::<MEMORYSTATUSEX>())
        .expect("a MEMORYSTATUSEX is smaller than a u32 holds");
    // SAFETY: `status` is a live `MEMORYSTATUSEX` whose `dwLength` is set.
    if unsafe { GlobalMemoryStatusEx(&raw mut status) } == 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    Ok(HostMemory {
        total_bytes: status.ullTotalPhys,
        available_bytes: status.ullAvailPhys,
    })
}

/// The `MemTotal` and `MemAvailable` of a `/proc/meminfo` text, in bytes.
#[cfg(target_os = "linux")]
fn meminfo_bytes(text: &str) -> Result<(u64, u64), OsError> {
    let kib = |name: &str| {
        let prefix = format!("{name}:");
        let value = text
            .lines()
            .find_map(|l| l.strip_prefix(&prefix))
            .ok_or_else(|| {
                OsError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("the meminfo text has no {name} line"),
                ))
            })?;
        value
            .trim()
            .strip_suffix("kB")
            .map(str::trim_end)
            .filter(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|d| d.parse::<u64>().ok())
            .and_then(|kb| kb.checked_mul(1024))
            .ok_or_else(|| {
                OsError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("the meminfo text's {name} is {value:?}, not a whole number of kB"),
                ))
            })
    };
    Ok((kib("MemTotal")?, kib("MemAvailable")?))
}

/// One performance level of the machine: its cores, its threads and the
/// cache its cores share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerfLevel {
    /// The level's physical cores.
    pub physical_cpus: u32,
    /// The level's logical cpus.
    pub logical_cpus: u32,
    /// The cache the level's cores share, in bytes.
    pub l2_bytes: u64,
}

/// The machine's performance levels, the fastest first.
///
/// macOS: the `hw.perflevel*` sysctls, one entry a level. Linux and
/// Windows: the platform has no such levels — Linux reads its cpu topology
/// from sysfs, Windows from [`l3_groups`] — so the call is refused by name.
#[cfg(target_os = "macos")]
pub fn perf_levels() -> Result<Vec<PerfLevel>, OsError> {
    let count = sysctl_u32("hw.nperflevels")?;
    let mut levels = Vec::with_capacity(count as usize);
    for level in 0..count {
        levels.push(PerfLevel {
            physical_cpus: sysctl_u32(&format!("hw.perflevel{level}.physicalcpu"))?,
            logical_cpus: sysctl_u32(&format!("hw.perflevel{level}.logicalcpu"))?,
            l2_bytes: sysctl_u64(&format!("hw.perflevel{level}.l2cachesize"))?,
        });
    }
    Ok(levels)
}

/// The machine's performance levels, the fastest first.
///
/// macOS: the `hw.perflevel*` sysctls, one entry a level. Linux and
/// Windows: the platform has no such levels — Linux reads its cpu topology
/// from sysfs, Windows from [`l3_groups`] — so the call is refused by name.
#[cfg(any(target_os = "linux", windows))]
pub fn perf_levels() -> Result<Vec<PerfLevel>, OsError> {
    Err(OsError::Unsupported {
        call: "sysctl(hw.perflevel*)",
    })
}

/// This process's peak resident set size, in bytes.
///
/// Linux: `getrusage`'s `ru_maxrss`, in kibibytes, in bytes. macOS: the
/// same field, in bytes as that platform reports it. Windows:
/// `GetProcessMemoryInfo`'s `PeakWorkingSetSize`.
#[cfg(unix)]
pub fn max_rss_bytes() -> Result<u64, OsError> {
    max_rss_of(libc::RUSAGE_SELF)
}

/// This process's peak resident set size, in bytes.
///
/// Linux: `getrusage`'s `ru_maxrss`, in kibibytes, in bytes. macOS: the
/// same field, in bytes as that platform reports it. Windows:
/// `GetProcessMemoryInfo`'s `PeakWorkingSetSize`.
#[cfg(windows)]
pub fn max_rss_bytes() -> Result<u64, OsError> {
    use windows_sys::Win32::System::ProcessStatus::{
        GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: `PROCESS_MEMORY_COUNTERS` is a C struct of integers; all-zero
    // bytes are a value of it.
    let mut counters: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    let size = u32::try_from(size_of::<PROCESS_MEMORY_COUNTERS>())
        .expect("a PROCESS_MEMORY_COUNTERS is smaller than a u32 holds");
    counters.cb = size;
    // SAFETY: the pseudo handle of this process is always valid, and
    // `counters` is a live `PROCESS_MEMORY_COUNTERS` of `size` bytes.
    if unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &raw mut counters, size) } == 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    Ok(counters.PeakWorkingSetSize as u64)
}

/// The peak resident set size of the largest child this process has waited
/// for, in bytes, read as [`max_rss_bytes`] reads its own.
///
/// Windows keeps no total of the children a process has waited for, so the
/// call is refused by name there.
#[cfg(unix)]
pub fn children_max_rss_bytes() -> Result<u64, OsError> {
    max_rss_of(libc::RUSAGE_CHILDREN)
}

/// The peak resident set size of the largest child this process has waited
/// for, in bytes, read as [`max_rss_bytes`] reads its own.
///
/// Windows keeps no total of the children a process has waited for, so the
/// call is refused by name there.
#[cfg(windows)]
pub fn children_max_rss_bytes() -> Result<u64, OsError> {
    Err(OsError::Unsupported {
        call: "getrusage(RUSAGE_CHILDREN)",
    })
}

#[cfg(unix)]
fn max_rss_of(who: libc::c_int) -> Result<u64, OsError> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: `usage` is storage for one `rusage`, which the call fills.
    if unsafe { libc::getrusage(who, usage.as_mut_ptr()) } != 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    // SAFETY: the call returned 0, so it wrote every field of `usage`.
    let usage = unsafe { usage.assume_init() };
    Ok(rss_bytes(usage.ru_maxrss))
}

/// The peak resident set `maxrss` holds, in bytes: Linux counts it in
/// kibibytes, macOS in bytes.
#[cfg(target_os = "linux")]
fn rss_bytes(maxrss: libc::c_long) -> u64 {
    u64::try_from(maxrss)
        .expect("getrusage peak RSS must be nonnegative")
        .checked_mul(1024)
        .expect("getrusage peak RSS in bytes exceeds u64")
}

/// The peak resident set `maxrss` holds, in bytes: Linux counts it in
/// kibibytes, macOS in bytes.
#[cfg(target_os = "macos")]
fn rss_bytes(maxrss: libc::c_long) -> u64 {
    u64::try_from(maxrss).expect("getrusage peak RSS must be nonnegative")
}

/// The `u32` the named sysctl holds.
#[cfg(target_os = "macos")]
fn sysctl_u32(name: &str) -> Result<u32, OsError> {
    let invalid = || {
        OsError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{name} is not a count"),
        ))
    };
    let value = i32::try_from(sysctl_u64(name)?).map_err(|_| invalid())?;
    u32::try_from(value).map_err(|_| invalid())
}

/// The `u64` the named sysctl holds.
#[cfg(target_os = "macos")]
fn sysctl_u64(name: &str) -> Result<u64, OsError> {
    let mut value: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let c = std::ffi::CString::new(name)
        .map_err(|e| OsError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, e)))?;
    // SAFETY: `value` is a live `u64` and `len` its size; the call writes at
    // most that many bytes into it.
    let rc = unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            (&raw mut value).cast(),
            (&raw mut len),
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return Err(sysctl_refused(name));
    }
    // A 4-byte value fills the low half of the zeroed `u64`, which is the
    // same number on this little-endian platform.
    if len != std::mem::size_of::<u64>() && len != std::mem::size_of::<u32>() {
        return Err(sysctl_width(name, len));
    }
    Ok(value)
}

/// The named sysctl's refusal, with the call's errno.
#[cfg(target_os = "macos")]
fn sysctl_refused(name: &str) -> OsError {
    let e = std::io::Error::last_os_error();
    OsError::Io(std::io::Error::new(
        e.kind(),
        format!("sysctlbyname({name}): {e}"),
    ))
}

/// A sysctl whose value has a width the reader does not take.
#[cfg(target_os = "macos")]
fn sysctl_width(name: &str, len: usize) -> OsError {
    OsError::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        format!("sysctlbyname({name}) wrote {len} B, not an integer this reader takes"),
    ))
}

// ------------------------------------------------------------------- memory

/// How a span's pages were faulted in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Populated {
    /// The platform's populate advice.
    Advised,
    /// A read of one byte a page.
    Touched,
}

/// The platform's populate advice: fault the pages of `addr .. addr + len` in.
///
/// Linux: `madvise(MADV_POPULATE_READ)`. macOS and Windows: the platform has
/// no such advice, so the call is refused by name and the pages are read in
/// instead.
///
/// # Safety
/// `addr .. addr + len` must be whole pages inside one live mapping.
#[cfg(target_os = "linux")]
pub unsafe fn advise_populate(addr: *mut std::ffi::c_void, len: usize) -> Result<(), OsError> {
    // SAFETY: the caller's contract above; MADV_POPULATE_READ faults the
    // pages in and never writes them.
    let rc = unsafe { libc::madvise(addr, len, libc::MADV_POPULATE_READ) };
    if rc == 0 {
        Ok(())
    } else {
        Err(OsError::Io(std::io::Error::last_os_error()))
    }
}

/// The platform's populate advice: fault the pages of `addr .. addr + len` in.
///
/// Linux: `madvise(MADV_POPULATE_READ)`. macOS and Windows: the platform has
/// no such advice, so the call is refused by name and the pages are read in
/// instead.
///
/// # Safety
/// `addr .. addr + len` must be whole pages inside one live mapping.
#[cfg(any(target_os = "macos", windows))]
pub unsafe fn advise_populate(_addr: *mut std::ffi::c_void, _len: usize) -> Result<(), OsError> {
    Err(OsError::Unsupported {
        call: "madvise(MADV_POPULATE_READ)",
    })
}

/// The platform's huge-page advice for `addr .. addr + len`: back it with
/// huge pages where the kernel can, so that its first writes fault once a
/// huge page instead of once a base page.
///
/// Linux: `madvise(MADV_HUGEPAGE)`. macOS and Windows: the platform has no
/// such advice (a Windows large page is a different allocation, not advice
/// on an existing one), so the call is refused by name.
///
/// # Safety
/// `addr .. addr + len` must be whole pages of private anonymous memory the
/// caller owns.
#[cfg(target_os = "linux")]
pub unsafe fn advise_huge(addr: *mut std::ffi::c_void, len: usize) -> Result<(), OsError> {
    // SAFETY: the caller's contract above; MADV_HUGEPAGE changes how the
    // pages are backed, never what they hold.
    let rc = unsafe { libc::madvise(addr, len, libc::MADV_HUGEPAGE) };
    if rc == 0 {
        Ok(())
    } else {
        Err(OsError::Io(std::io::Error::last_os_error()))
    }
}

/// The platform's huge-page advice for `addr .. addr + len`: back it with
/// huge pages where the kernel can, so that its first writes fault once a
/// huge page instead of once a base page.
///
/// Linux: `madvise(MADV_HUGEPAGE)`. macOS and Windows: the platform has no
/// such advice (a Windows large page is a different allocation, not advice
/// on an existing one), so the call is refused by name.
///
/// # Safety
/// `addr .. addr + len` must be whole pages of private anonymous memory the
/// caller owns.
#[cfg(any(target_os = "macos", windows))]
pub unsafe fn advise_huge(_addr: *mut std::ffi::c_void, _len: usize) -> Result<(), OsError> {
    Err(OsError::Unsupported {
        call: "madvise(MADV_HUGEPAGE)",
    })
}

/// Collapse `addr .. addr + len` into huge pages now, where [`advise_huge`]
/// only asks for them at the next fault.
///
/// Linux: `madvise(MADV_COLLAPSE)`. macOS and Windows: refused by name, as
/// [`advise_huge`] is.
///
/// # Safety
/// `addr .. addr + len` must be whole huge pages of private anonymous memory
/// the caller owns.
#[cfg(target_os = "linux")]
pub unsafe fn advise_collapse(addr: *mut std::ffi::c_void, len: usize) -> Result<(), OsError> {
    // SAFETY: the caller's contract above; the collapse moves the range's
    // contents into huge pages and changes no byte of it.
    let rc = unsafe { libc::madvise(addr, len, libc::MADV_COLLAPSE) };
    if rc == 0 {
        Ok(())
    } else {
        Err(OsError::Io(std::io::Error::last_os_error()))
    }
}

/// Collapse `addr .. addr + len` into huge pages now, where [`advise_huge`]
/// only asks for them at the next fault.
///
/// Linux: `madvise(MADV_COLLAPSE)`. macOS and Windows: refused by name, as
/// [`advise_huge`] is.
///
/// # Safety
/// `addr .. addr + len` must be whole huge pages of private anonymous memory
/// the caller owns.
#[cfg(any(target_os = "macos", windows))]
pub unsafe fn advise_collapse(_addr: *mut std::ffi::c_void, _len: usize) -> Result<(), OsError> {
    Err(OsError::Unsupported {
        call: "madvise(MADV_COLLAPSE)",
    })
}

/// The most bytes one `madvise(MADV_WILLNEED)` of [`advise_willneed`] asks for: the read-ahead window
/// the kernel defaults to (128 KiB). A call reads at most the larger of the window and the device's
/// I/O size and drops the rest without a word (a 1 MiB call read 512 KiB on a drive whose I/O size is
/// 512 KiB), so a longer span is asked for in calls of this size, each of which only queues its reads.
#[cfg(unix)]
const WILLNEED_CHUNK: usize = 128 << 10;

/// Queue the pages `span` touches for reading into the page cache, ahead of the reads that will need
/// them: `madvise(MADV_WILLNEED)` over those whole pages, in calls of at most 128 KiB. The bytes the
/// calls covered. The advice reads and writes no byte any borrow of `span` sees and maps no page, so
/// it needs no more of the caller than a live slice; a page of the range that is in no mapping is
/// the kernel's refusal (`ENOMEM`), which names the call, the address and length it refused and the
/// span's length. Every platform has the advice: Windows queues the pages
/// with `PrefetchVirtualMemory`, one call over the whole pages.
pub fn advise_willneed(span: &[u8]) -> Result<u64, OsError> {
    if span.is_empty() {
        return Ok(0);
    }
    let page = usize::try_from(page_bytes()?).map_err(|_| {
        OsError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "the base page does not fit usize",
        ))
    })?;
    let head = span.as_ptr().addr() % page;
    let start = span.as_ptr().wrapping_sub(head);
    let len = (head + span.len()).div_ceil(page) * page;
    queue_willneed(span, start, len)?;
    Ok(len as u64)
}

/// The queueing of [`advise_willneed`]: `madvise(MADV_WILLNEED)` over the `len` bytes from `start`,
/// in calls of at most [`WILLNEED_CHUNK`].
#[cfg(unix)]
fn queue_willneed(span: &[u8], start: *const u8, len: usize) -> Result<(), OsError> {
    let mut at = 0;
    while at < len {
        let n = (len - at).min(WILLNEED_CHUNK);
        // SAFETY: MADV_WILLNEED reads and writes no memory of ours; a range in no mapping is
        // refused by the kernel, never touched.
        let rc = unsafe {
            libc::madvise(
                start.wrapping_add(at).cast_mut().cast(),
                n,
                libc::MADV_WILLNEED,
            )
        };
        if rc != 0 {
            let e = std::io::Error::last_os_error();
            return Err(OsError::Io(std::io::Error::new(
                e.kind(),
                format!(
                    "madvise(MADV_WILLNEED) of {n} bytes at {:#x} (the span: {} bytes at {:#x}): {e}",
                    start.addr() + at,
                    span.len(),
                    span.as_ptr().addr()
                ),
            )));
        }
        at += n;
    }
    Ok(())
}

/// The queueing of [`advise_willneed`]: `PrefetchVirtualMemory` over the `len` bytes from `start`.
#[cfg(windows)]
fn queue_willneed(span: &[u8], start: *const u8, len: usize) -> Result<(), OsError> {
    use windows_sys::Win32::System::Memory::{PrefetchVirtualMemory, WIN32_MEMORY_RANGE_ENTRY};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let range = WIN32_MEMORY_RANGE_ENTRY {
        VirtualAddress: start.cast_mut().cast(),
        NumberOfBytes: len,
    };
    // SAFETY: the pseudo handle of this process is always valid, `range` is
    // one live entry, and the call reads and writes no memory of ours; a range
    // in no mapping is refused by the system, never touched.
    if unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &raw const range, 0) } == 0 {
        let e = std::io::Error::last_os_error();
        return Err(OsError::Io(std::io::Error::new(
            e.kind(),
            format!(
                "PrefetchVirtualMemory of {len} bytes at {:#x} (the span: {} bytes at {:#x}): {e}",
                start.addr(),
                span.len(),
                span.as_ptr().addr()
            ),
        )));
    }
    Ok(())
}

/// The huge page [`advise_huge_within`] asks for.
const HUGE_PAGE: usize = 2 << 20;

/// The size from which a new allocation is memory nothing has written:
/// below it glibc's allocator mostly hands back heap memory it has written
/// before, which the advice does not change.
pub const ADVISE_FROM: usize = 32 << 20;

/// Huge pages for the whole huge pages inside `span`, a new heap allocation
/// of at least [`ADVISE_FROM`] bytes nothing has written yet (a vector's
/// spare capacity, or a new zeroed vector), so that its first writes fault
/// once each huge page instead of once each base page, and its free unmaps
/// huge pages. A refusal (a kernel without transparent huge pages, or a
/// platform without the advice) leaves base pages, which the writes fill
/// the same.
pub fn advise_huge_within<T>(span: &mut [T]) {
    let bytes = size_of_val(span);
    if bytes < ADVISE_FROM {
        return;
    }
    let at = span.as_mut_ptr().addr();
    let (first, end) = (
        at.next_multiple_of(HUGE_PAGE),
        (at + bytes) / HUGE_PAGE * HUGE_PAGE,
    );
    if end > first {
        // SAFETY: `first..end` is whole pages inside the allocation `span`
        // borrows, private anonymous memory its owner holds.
        let advised = unsafe { advise_huge(first as *mut std::ffi::c_void, end - first) };
        drop(advised);
    }
}

/// Fault the pages of `addr .. addr + len` in.
///
/// `advise` is the platform's populate advice call. A refusal that names the
/// advice as unknown (EINVAL) or absent ([`OsError::Unsupported`]) gets the
/// same pages faulted by a read of one byte each `page` bytes instead; any
/// other refusal is the caller's, by name.
///
/// # Safety
/// `addr .. addr + len` must be inside one live mapping: the pages are read
/// one byte a page when the advice is not there.
pub unsafe fn populate_span(
    addr: *mut std::ffi::c_void,
    len: usize,
    page: u64,
    advise: impl Fn() -> Result<(), OsError>,
) -> Result<Populated, OsError> {
    match advise() {
        Ok(()) => Ok(Populated::Advised),
        Err(e) if e.is_no_advice() => {
            // SAFETY: the caller's contract above.
            unsafe { touch(addr, len, page)? };
            Ok(Populated::Touched)
        }
        Err(e) => Err(e),
    }
}

/// The pages of `addr .. addr + len` faulted in by a read of one byte a page.
///
/// # Safety
/// `addr .. addr + len` must be inside one live mapping.
unsafe fn touch(addr: *mut std::ffi::c_void, len: usize, page: u64) -> Result<(), OsError> {
    let step = usize::try_from(page).map_err(|_| {
        OsError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("a page of {page} bytes"),
        ))
    })?;
    for at in (0..len).step_by(step) {
        // SAFETY: `at` is below `len`, so the byte is inside the caller's live
        // range; the read is volatile so that it is made.
        let _ = unsafe { std::ptr::read_volatile(addr.cast::<u8>().add(at)) };
    }
    Ok(())
}

/// The kernel's `mincore` vector for `vec`: a byte a page.
#[cfg(target_os = "linux")]
fn mincore_vec(vec: &mut [u8]) -> *mut libc::c_uchar {
    vec.as_mut_ptr()
}

/// The kernel's `mincore` vector for `vec`: a `c_char` a page.
#[cfg(target_os = "macos")]
fn mincore_vec(vec: &mut [u8]) -> *mut libc::c_char {
    vec.as_mut_ptr().cast()
}

/// The address `mincore` takes: a mutable pointer on Linux, a constant one
/// on macOS.
#[cfg(target_os = "linux")]
fn mincore_addr(addr: *mut std::ffi::c_void) -> *mut std::ffi::c_void {
    addr
}

/// The address `mincore` takes: a mutable pointer on Linux, a constant one
/// on macOS.
#[cfg(target_os = "macos")]
fn mincore_addr(addr: *mut std::ffi::c_void) -> *const std::ffi::c_void {
    addr.cast_const()
}

/// The resident pages of `addr .. addr + len`, one byte a page in `vec`.
///
/// Linux: the kernel's `mincore`, whose vector is a byte a page. macOS: the
/// same call, whose vector is a `c_char` a page; the shapes are settled here.
/// Windows: `QueryWorkingSetEx`'s `Valid` bit of each page, which is whether
/// the page is in this process's working set; a page the system's cache holds
/// that this process has not touched reads as absent.
///
/// # Safety
/// `addr .. addr + len` must be inside one live mapping, and `vec` must hold
/// one byte for each of the pages of that range.
#[cfg(unix)]
pub unsafe fn mincore(
    addr: *mut std::ffi::c_void,
    len: usize,
    vec: &mut [u8],
) -> Result<(), OsError> {
    // SAFETY: the caller's contract above; mincore only reads the page tables
    // and writes nothing through `addr`.
    let rc = unsafe { libc::mincore(mincore_addr(addr), len, mincore_vec(vec)) };
    if rc != 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    Ok(())
}

/// The resident pages of `addr .. addr + len`, one byte a page in `vec`.
///
/// Linux: the kernel's `mincore`, whose vector is a byte a page. macOS: the
/// same call, whose vector is a `c_char` a page; the shapes are settled here.
/// Windows: `QueryWorkingSetEx`'s `Valid` bit of each page, which is whether
/// the page is in this process's working set; a page the system's cache holds
/// that this process has not touched reads as absent.
///
/// # Safety
/// `addr .. addr + len` must be inside one live mapping, and `vec` must hold
/// one byte for each of the pages of that range.
#[cfg(windows)]
pub unsafe fn mincore(
    addr: *mut std::ffi::c_void,
    len: usize,
    vec: &mut [u8],
) -> Result<(), OsError> {
    use windows_sys::Win32::System::ProcessStatus::{
        PSAPI_WORKING_SET_EX_INFORMATION, QueryWorkingSetEx,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let page = usize::try_from(page_bytes()?).expect("a base page fits usize");
    let pages = len.div_ceil(page);
    if vec.len() < pages {
        return Err(OsError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "{pages} pages need {pages} bytes of vector, not {}",
                vec.len()
            ),
        )));
    }
    // SAFETY: `PSAPI_WORKING_SET_EX_INFORMATION` is a pointer and a union of
    // integers; all-zero bytes are a value of it.
    let zero: PSAPI_WORKING_SET_EX_INFORMATION = unsafe { std::mem::zeroed() };
    let mut query = vec![zero; pages];
    for (i, entry) in query.iter_mut().enumerate() {
        entry.VirtualAddress = addr.wrapping_byte_add(i * page);
    }
    let bytes = u32::try_from(size_of_val(query.as_slice())).map_err(|_| {
        OsError::Io(std::io::Error::other(
            "the span has too many pages for one query",
        ))
    })?;
    // SAFETY: the pseudo handle of this process is always valid, and `query`
    // is `bytes` writable bytes of entries; the call only reads the working
    // set and writes nothing through `addr`.
    if unsafe { QueryWorkingSetEx(GetCurrentProcess(), query.as_mut_ptr().cast(), bytes) } == 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    for (out, entry) in vec.iter_mut().zip(&query) {
        // SAFETY: the call wrote the `Flags` view of every entry's union.
        *out = u8::from(unsafe { entry.VirtualAttributes.Flags } & 1 == 1);
    }
    Ok(())
}

// ----------------------------------------------------------- positional io

/// Reads and writes at a file offset, whatever the cursor holds: on Linux and
/// macOS the standard library's own `FileExt`, on Windows the same four calls
/// over `seek_read` and `seek_write`, so one `use os::FileExt` serves every
/// platform. On Windows the file's cursor ends where the last call left it,
/// which a caller of positional calls does not read.
#[cfg(unix)]
pub use std::os::unix::fs::FileExt;

/// Reads and writes at a file offset, whatever the cursor holds: on Linux and
/// macOS the standard library's own `FileExt`, on Windows the same four calls
/// over `seek_read` and `seek_write`, so one `use os::FileExt` serves every
/// platform. On Windows the file's cursor ends where the last call left it,
/// which a caller of positional calls does not read.
#[cfg(windows)]
pub trait FileExt {
    /// One read of up to `buf.len()` bytes at `offset`; the bytes read.
    fn read_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<usize>;

    /// Reads exactly `buf.len()` bytes at `offset`, or fails with
    /// `UnexpectedEof` when the file ends first.
    fn read_exact_at(&self, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
        while !buf.is_empty() {
            match self.read_at(buf, offset) {
                Ok(0) => break,
                Ok(n) => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        if buf.is_empty() {
            Ok(())
        } else {
            Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "failed to fill whole buffer",
            ))
        }
    }

    /// One write of up to `buf.len()` bytes at `offset`; the bytes written.
    fn write_at(&self, buf: &[u8], offset: u64) -> std::io::Result<usize>;

    /// Writes all of `buf` at `offset`.
    fn write_all_at(&self, mut buf: &[u8], mut offset: u64) -> std::io::Result<()> {
        while !buf.is_empty() {
            match self.write_at(buf, offset) {
                Ok(0) => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::WriteZero,
                        "failed to write whole buffer",
                    ));
                }
                Ok(n) => {
                    buf = &buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

#[cfg(windows)]
impl FileExt for File {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
        std::os::windows::fs::FileExt::seek_read(self, buf, offset)
    }

    fn write_at(&self, buf: &[u8], offset: u64) -> std::io::Result<usize> {
        std::os::windows::fs::FileExt::seek_write(self, buf, offset)
    }
}

// ------------------------------------------------------------- mapped advice

/// What a caller tells the system about the pages of a file mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Advice {
    /// A fault reads its own page and nothing around it.
    Random,
    /// The system's own read-around.
    Normal,
    /// Queue the pages for reading ahead of the reads that will need them.
    WillNeed,
    /// Drop the pages from this process's page tables; the next touch reads
    /// the file's bytes again.
    DontNeed,
}

#[cfg(windows)]
impl Advice {
    /// The Linux call that names this advice, which a refusal by name carries.
    fn call(self) -> &'static str {
        match self {
            Advice::Random => "madvise(MADV_RANDOM)",
            Advice::Normal => "madvise(MADV_NORMAL)",
            Advice::WillNeed => "madvise(MADV_WILLNEED)",
            Advice::DontNeed => "madvise(MADV_DONTNEED)",
        }
    }
}

/// Advise the system about `addr .. addr + len` of a read-only file mapping.
///
/// Linux and macOS: `madvise` with the advice's flag. Windows: `WillNeed` is
/// `PrefetchVirtualMemory`, `DontNeed` is [`drop_mapped_pages`]; the system
/// has no advice for the read pattern of a live mapping, so `Random` and
/// `Normal` are refused by name, and an advice is a hint a caller may go
/// without.
///
/// # Safety
/// `addr .. addr + len` must be inside one live read-only file mapping: the
/// `DontNeed` advice on an anonymous mapping would zero it.
#[cfg(unix)]
pub unsafe fn advise_mapped(
    addr: *mut std::ffi::c_void,
    len: usize,
    advice: Advice,
) -> Result<(), OsError> {
    let flag = match advice {
        Advice::Random => libc::MADV_RANDOM,
        Advice::Normal => libc::MADV_NORMAL,
        Advice::WillNeed => libc::MADV_WILLNEED,
        Advice::DontNeed => libc::MADV_DONTNEED,
    };
    // SAFETY: the caller's contract above; on a read-only file mapping the
    // advice changes how the pages are read and held, never what they hold.
    if unsafe { libc::madvise(addr, len, flag) } == 0 {
        Ok(())
    } else {
        Err(OsError::Io(std::io::Error::last_os_error()))
    }
}

/// Advise the system about `addr .. addr + len` of a read-only file mapping.
///
/// Linux and macOS: `madvise` with the advice's flag. Windows: `WillNeed` is
/// `PrefetchVirtualMemory`, `DontNeed` is [`drop_mapped_pages`]; the system
/// has no advice for the read pattern of a live mapping, so `Random` and
/// `Normal` are refused by name, and an advice is a hint a caller may go
/// without.
///
/// # Safety
/// `addr .. addr + len` must be inside one live read-only file mapping: the
/// `DontNeed` advice on an anonymous mapping would zero it.
#[cfg(windows)]
pub unsafe fn advise_mapped(
    addr: *mut std::ffi::c_void,
    len: usize,
    advice: Advice,
) -> Result<(), OsError> {
    match advice {
        Advice::WillNeed => {
            // SAFETY: the caller's contract above: the span is live mapped memory.
            let span = unsafe { std::slice::from_raw_parts(addr.cast::<u8>().cast_const(), len) };
            queue_willneed(span, span.as_ptr(), len)
        }
        // SAFETY: the caller's contract above.
        Advice::DontNeed => unsafe { drop_mapped_pages(addr, len) },
        Advice::Random | Advice::Normal => Err(OsError::Unsupported {
            call: advice.call(),
        }),
    }
}

/// Read the bytes of `file` at `offset` into `dst` once, as `pread` does: the
/// bytes placed, fewer than asked at the end of the file, 0 past it.
/// The buffer is written as it stands, so memory never written is read into
/// in place.
///
/// Windows: `ReadFile` with the offset in its overlapped block. A read of more
/// than `u32::MAX` bytes is one read of that many.
#[cfg(unix)]
pub fn read_at_uninit(
    file: &File,
    dst: &mut [std::mem::MaybeUninit<u8>],
    offset: u64,
) -> std::io::Result<usize> {
    use std::os::fd::AsRawFd;
    let off = libc::off_t::try_from(offset)
        .map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
    // SAFETY: `dst` is `dst.len()` bytes this call borrows mutably, and `pread`
    // writes at most that many into it.
    let n = unsafe { libc::pread(file.as_raw_fd(), dst.as_mut_ptr().cast(), dst.len(), off) };
    usize::try_from(n).map_err(|_| std::io::Error::last_os_error())
}

/// Read the bytes of `file` at `offset` into `dst` once, as `pread` does: the
/// bytes placed, fewer than asked at the end of the file, 0 past it.
/// The buffer is written as it stands, so memory never written is read into
/// in place.
///
/// Windows: `ReadFile` with the offset in its overlapped block. A read of more
/// than `u32::MAX` bytes is one read of that many.
#[cfg(windows)]
pub fn read_at_uninit(
    file: &File,
    dst: &mut [std::mem::MaybeUninit<u8>],
    offset: u64,
) -> std::io::Result<usize> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{ERROR_HANDLE_EOF, ERROR_INVALID_PARAMETER};
    use windows_sys::Win32::Storage::FileSystem::ReadFile;
    use windows_sys::Win32::System::IO::OVERLAPPED;
    // SAFETY: `OVERLAPPED` is a C struct of integers and a handle; all-zero
    // bytes are a value of it.
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    overlapped.Anonymous.Anonymous.Offset = offset as u32;
    overlapped.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
    let want = u32::try_from(dst.len()).unwrap_or(u32::MAX);
    let mut read = 0u32;
    // SAFETY: the handle is the file's own and lives across the call, `dst` is
    // at least `want` bytes this call borrows mutably, and the handle is
    // synchronous, so the call has finished with both blocks when it returns.
    let ok = unsafe {
        ReadFile(
            file.as_raw_handle(),
            dst.as_mut_ptr().cast(),
            want,
            &raw mut read,
            &raw mut overlapped,
        )
    };
    if ok != 0 {
        return Ok(read as usize);
    }
    let e = std::io::Error::last_os_error();
    let code = e.raw_os_error();
    // An unbuffered handle refuses an unaligned offset as an invalid parameter,
    // which at or past the end of the file is the answer `pread` gives, 0: the
    // loop that continues a short read at the end reads there.
    let at_end = code == i32::try_from(ERROR_INVALID_PARAMETER).ok()
        && file.metadata().is_ok_and(|m| offset >= m.len());
    if at_end || code == i32::try_from(ERROR_HANDLE_EOF).ok() {
        Ok(0)
    } else {
        Err(e)
    }
}

/// The page faults a process or a thread has taken.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaultCounts {
    /// Faults that waited for the drive.
    pub major: u64,
    /// Faults the page cache answered.
    pub minor: u64,
}

/// Whose page faults [`fault_counts`] counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultScope {
    /// The whole process.
    Process,
    /// The calling thread.
    Thread,
}

/// The major and minor page faults of `scope`.
///
/// Linux: `getrusage` over the process or the thread. macOS: the process
/// only; the thread's count is refused by name. Windows keeps one count with
/// no major and minor split, so both are refused by name.
#[cfg(unix)]
pub fn fault_counts(scope: FaultScope) -> Result<FaultCounts, OsError> {
    #[cfg(target_os = "linux")]
    // glibc's `RUSAGE_THREAD`, which the `libc` crate does not name for linux-gnu.
    const RUSAGE_THREAD: libc::c_int = 1;
    let who = match scope {
        FaultScope::Process => libc::RUSAGE_SELF,
        #[cfg(target_os = "linux")]
        FaultScope::Thread => RUSAGE_THREAD,
        #[cfg(target_os = "macos")]
        FaultScope::Thread => {
            return Err(OsError::Unsupported {
                call: "getrusage(RUSAGE_THREAD)",
            });
        }
    };
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: `usage` is storage for one `rusage`, which the call fills.
    if unsafe { libc::getrusage(who, usage.as_mut_ptr()) } != 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    // SAFETY: the call returned 0, so it wrote every field of `usage`.
    let usage = unsafe { usage.assume_init() };
    Ok(FaultCounts {
        major: u64::try_from(usage.ru_majflt).expect("a fault count is not negative"),
        minor: u64::try_from(usage.ru_minflt).expect("a fault count is not negative"),
    })
}

/// The major and minor page faults of `scope`.
///
/// Linux: `getrusage` over the process or the thread. macOS: the process
/// only; the thread's count is refused by name. Windows keeps one count with
/// no major and minor split, so both are refused by name.
#[cfg(windows)]
pub fn fault_counts(_scope: FaultScope) -> Result<FaultCounts, OsError> {
    Err(OsError::Unsupported {
        call: "getrusage(ru_majflt, ru_minflt)",
    })
}

// ------------------------------------------------------------- file identity

/// Which file a handle or a path is: the volume it lives on and its number
/// there. Two names of one file (a hard link) have one id; a file replaced by
/// another of the same name has a different one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FileId {
    volume: u64,
    index: u64,
}

/// The id of the open `file`.
///
/// Linux and macOS: the device and inode of `fstat`. Windows: the volume
/// serial number and file index of `GetFileInformationByHandle`.
#[cfg(unix)]
pub fn file_id(file: &File) -> Result<FileId, OsError> {
    use std::os::unix::fs::MetadataExt;
    let m = file.metadata().map_err(OsError::Io)?;
    Ok(FileId {
        volume: m.dev(),
        index: m.ino(),
    })
}

/// The id of the open `file`.
///
/// Linux and macOS: the device and inode of `fstat`. Windows: the volume
/// serial number and file index of `GetFileInformationByHandle`.
#[cfg(windows)]
pub fn file_id(file: &File) -> Result<FileId, OsError> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };
    // SAFETY: `BY_HANDLE_FILE_INFORMATION` is a C struct of integers; all-zero
    // bytes are a value of it.
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: the handle is the file's own and lives across the call, and
    // `info` is storage for one `BY_HANDLE_FILE_INFORMATION`.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &raw mut info) } == 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    Ok(FileId {
        volume: u64::from(info.dwVolumeSerialNumber),
        index: u64::from(info.nFileIndexHigh) << 32 | u64::from(info.nFileIndexLow),
    })
}

/// The id of the file `path` names, a symbolic link followed.
pub fn path_id(path: &Path) -> Result<FileId, OsError> {
    #[cfg(unix)]
    let file = File::open(path).map_err(OsError::Io)?;
    #[cfg(windows)]
    let file = {
        use std::os::windows::fs::OpenOptionsExt;
        // No access asked: the handle only names the file, and the backup
        // flag lets a directory open as well.
        std::fs::OpenOptions::new()
            .access_mode(0)
            .custom_flags(windows_sys::Win32::Storage::FileSystem::FILE_FLAG_BACKUP_SEMANTICS)
            .open(path)
            .map_err(OsError::Io)?
    };
    file_id(&file)
}

/// Write the directory `dir`'s entries out to the drive, after a file was
/// created, linked or renamed in it.
///
/// Linux and macOS: `fsync` of the directory, opened with `O_DIRECTORY` so a
/// path that is no directory is refused instead of synced as a file. Windows:
/// there is no directory handle to flush, the file system journals its
/// entries, so the call has nothing to do beyond checking the path is one.
#[cfg(unix)]
pub fn sync_dir(dir: &Path) -> Result<(), OsError> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY)
        .open(dir)
        .and_then(|d| d.sync_all())
        .map_err(OsError::Io)
}

/// Write the directory `dir`'s entries out to the drive, after a file was
/// created, linked or renamed in it.
///
/// Linux and macOS: `fsync` of the directory, opened with `O_DIRECTORY` so a
/// path that is no directory is refused instead of synced as a file. Windows:
/// there is no directory handle to flush, the file system journals its
/// entries, so the call has nothing to do beyond checking the path is one.
#[cfg(windows)]
pub fn sync_dir(dir: &Path) -> Result<(), OsError> {
    if dir.is_dir() {
        Ok(())
    } else {
        Err(OsError::Io(std::io::Error::new(
            std::io::ErrorKind::NotADirectory,
            format!("{} is not a directory", dir.display()),
        )))
    }
}

/// Size `file` to `len` bytes with the new bytes a hole: nothing is stored
/// for them until they are written, so a file far larger than the drive's
/// free space can be made to hold a few written ranges.
///
/// Linux and macOS: `ftruncate`, whose new bytes are a hole already. Windows:
/// the file is marked sparse first (`FSCTL_SET_SPARSE`), since `SetEndOfFile`
/// alone reserves the space; a volume that cannot hold a sparse file refuses
/// with the system's own error.
pub fn set_len_sparse(file: &File, len: u64) -> Result<(), OsError> {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::IO::DeviceIoControl;
        use windows_sys::Win32::System::Ioctl::FSCTL_SET_SPARSE;
        let mut returned = 0u32;
        // SAFETY: the handle is the open `file`'s; the control code takes no
        // buffers, so every pointer is null with a zero length.
        let marked = unsafe {
            DeviceIoControl(
                file.as_raw_handle(),
                FSCTL_SET_SPARSE,
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                0,
                &raw mut returned,
                std::ptr::null_mut(),
            )
        };
        if marked == 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
    }
    file.set_len(len).map_err(OsError::Io)
}

/// A symbolic link at `link` that names `target`.
///
/// Linux and macOS: `symlink`. Windows: a file or a directory link as
/// `target` is one (a `target` that does not exist is a file link), made
/// without the privilege a developer-mode machine does not ask for; a machine
/// that asks for it refuses with the system's own error.
pub fn symlink(target: &Path, link: &Path) -> Result<(), OsError> {
    #[cfg(unix)]
    let made = std::os::unix::fs::symlink(target, link);
    #[cfg(windows)]
    let made = if target.is_dir() {
        std::os::windows::fs::symlink_dir(target, link)
    } else {
        std::os::windows::fs::symlink_file(target, link)
    };
    made.map_err(OsError::Io)
}

/// Remove the symbolic link `link`, not what it names.
///
/// Linux and macOS: `unlink`. Windows: a link to a directory is removed as a
/// directory, any other as a file.
pub fn remove_symlink(link: &Path) -> Result<(), OsError> {
    #[cfg(unix)]
    let gone = std::fs::remove_file(link);
    #[cfg(windows)]
    let gone = match std::fs::symlink_metadata(link) {
        Ok(m) if std::os::windows::fs::FileTypeExt::is_symlink_dir(&m.file_type()) => {
            std::fs::remove_dir(link)
        }
        _ => std::fs::remove_file(link),
    };
    gone.map_err(OsError::Io)
}

// ---------------------------------------------------------------- page lock

/// The call [`lock_pages`] makes, as a refusal's text names it.
#[cfg(unix)]
pub const LOCK_CALL: &str = "mlock";

/// The call [`lock_pages`] makes, as a refusal's text names it.
#[cfg(windows)]
pub const LOCK_CALL: &str = "VirtualLock";

/// The call [`unlock_pages`] makes, as a refusal's text names it.
#[cfg(unix)]
pub const UNLOCK_CALL: &str = "munlock";

/// The call [`unlock_pages`] makes, as a refusal's text names it.
#[cfg(windows)]
pub const UNLOCK_CALL: &str = "VirtualUnlock";

/// The call [`drop_mapped_pages`] makes, as a refusal's text names it.
#[cfg(unix)]
pub const DROP_CALL: &str = "madvise(MADV_DONTNEED)";

/// The call [`drop_mapped_pages`] makes, as a refusal's text names it.
#[cfg(windows)]
pub const DROP_CALL: &str = "VirtualUnlock";

/// Pin the pages of `addr .. addr + len` in physical memory, faulting in the
/// ones not there.
///
/// Linux and macOS: `mlock`. Windows: `VirtualLock`; when the process's
/// working-set minimum is too small for the span, it is raised by the span's
/// length once and the lock is tried again.
///
/// # Safety
/// `addr .. addr + len` must be inside one live mapping.
#[cfg(unix)]
pub unsafe fn lock_pages(addr: *const std::ffi::c_void, len: usize) -> Result<(), OsError> {
    // SAFETY: the caller's contract above; mlock faults the pages in and pins
    // them, and never writes them.
    if unsafe { libc::mlock(addr, len) } == 0 {
        Ok(())
    } else {
        Err(OsError::Io(std::io::Error::last_os_error()))
    }
}

/// Pin the pages of `addr .. addr + len` in physical memory, faulting in the
/// ones not there.
///
/// Linux and macOS: `mlock`. Windows: `VirtualLock`; when the process's
/// working-set minimum is too small for the span, it is raised by the span's
/// length once and the lock is tried again.
///
/// # Safety
/// `addr .. addr + len` must be inside one live mapping.
#[cfg(windows)]
pub unsafe fn lock_pages(addr: *const std::ffi::c_void, len: usize) -> Result<(), OsError> {
    use windows_sys::Win32::Foundation::ERROR_WORKING_SET_QUOTA;
    use windows_sys::Win32::System::Memory::VirtualLock;
    let lock = || {
        // SAFETY: the caller's contract above; VirtualLock pins the pages and
        // never writes them.
        if unsafe { VirtualLock(addr.cast_mut(), len) } == 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(())
        }
    };
    match lock() {
        Err(e) if e.raw_os_error() == i32::try_from(ERROR_WORKING_SET_QUOTA).ok() => {
            win::raise_working_set(len)?;
            lock().map_err(OsError::Io)
        }
        other => other.map_err(OsError::Io),
    }
}

/// Release the lock [`lock_pages`] took on `addr .. addr + len`.
///
/// # Safety
/// `addr .. addr + len` must be inside one live mapping.
#[cfg(unix)]
pub unsafe fn unlock_pages(addr: *const std::ffi::c_void, len: usize) -> Result<(), OsError> {
    // SAFETY: the caller's contract above; munlock reads no memory through
    // `addr`, it clears the lock bit of the pages mapped there.
    if unsafe { libc::munlock(addr, len) } == 0 {
        Ok(())
    } else {
        Err(OsError::Io(std::io::Error::last_os_error()))
    }
}

/// Release the lock [`lock_pages`] took on `addr .. addr + len`.
///
/// # Safety
/// `addr .. addr + len` must be inside one live mapping.
#[cfg(windows)]
pub unsafe fn unlock_pages(addr: *const std::ffi::c_void, len: usize) -> Result<(), OsError> {
    use windows_sys::Win32::System::Memory::VirtualUnlock;
    // SAFETY: the caller's contract above; VirtualUnlock reads no memory
    // through `addr`, it clears the lock of the pages there.
    if unsafe { VirtualUnlock(addr.cast_mut(), len) } == 0 {
        Err(OsError::Io(std::io::Error::last_os_error()))
    } else {
        Ok(())
    }
}

/// The limit on locked memory this process runs under, as the sentence a
/// refused [`lock_pages`] adds to its error.
///
/// Linux and macOS: `RLIMIT_MEMLOCK`, soft and hard. Windows: the working
/// set's minimum and maximum, which bound what `VirtualLock` may pin.
#[cfg(unix)]
pub fn lock_limit() -> String {
    let mut lim = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: getrlimit writes one `rlimit` into `lim`, which lives here.
    if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &raw mut lim) } != 0 {
        return "RLIMIT_MEMLOCK unreadable; see `ulimit -l`".into();
    }
    let show = |v: libc::rlim_t| {
        if v == libc::RLIM_INFINITY {
            "unlimited".to_string()
        } else {
            format!("{v} B")
        }
    };
    format!(
        "RLIMIT_MEMLOCK soft {} hard {}; raise `ulimit -l` or run with CAP_IPC_LOCK",
        show(lim.rlim_cur),
        show(lim.rlim_max)
    )
}

/// The limit on locked memory this process runs under, as the sentence a
/// refused [`lock_pages`] adds to its error.
///
/// Linux and macOS: `RLIMIT_MEMLOCK`, soft and hard. Windows: the working
/// set's minimum and maximum, which bound what `VirtualLock` may pin.
#[cfg(windows)]
pub fn lock_limit() -> String {
    match win::working_set() {
        Ok((min, max, _)) => format!(
            "working set minimum {min} B maximum {max} B; VirtualLock pins within the minimum, \
             which the process may raise to the physical memory it has"
        ),
        Err(e) => format!("the working set's limits are unreadable: {e}"),
    }
}

/// Drop `addr .. addr + len` of a read-only file mapping from this process's
/// page tables; the next touch reads the same file bytes again.
///
/// Linux and macOS: `madvise(MADV_DONTNEED)`. Windows: `VirtualUnlock` over
/// pages that are not locked, which removes them from the working set (the
/// system answers `ERROR_NOT_LOCKED` for that, which is the success here).
///
/// # Safety
/// `addr .. addr + len` must be whole pages of a read-only file mapping: the
/// advice on an anonymous mapping would zero it.
#[cfg(unix)]
pub unsafe fn drop_mapped_pages(addr: *const std::ffi::c_void, len: usize) -> Result<(), OsError> {
    // SAFETY: the caller's contract above; MADV_DONTNEED on a file mapping
    // drops page-table entries only.
    if unsafe { libc::madvise(addr.cast_mut(), len, libc::MADV_DONTNEED) } == 0 {
        Ok(())
    } else {
        Err(OsError::Io(std::io::Error::last_os_error()))
    }
}

/// Drop `addr .. addr + len` of a read-only file mapping from this process's
/// page tables; the next touch reads the same file bytes again.
///
/// Linux and macOS: `madvise(MADV_DONTNEED)`. Windows: `VirtualUnlock` over
/// pages that are not locked, which removes them from the working set (the
/// system answers `ERROR_NOT_LOCKED` for that, which is the success here).
///
/// # Safety
/// `addr .. addr + len` must be whole pages of a read-only file mapping: the
/// advice on an anonymous mapping would zero it.
#[cfg(windows)]
pub unsafe fn drop_mapped_pages(addr: *const std::ffi::c_void, len: usize) -> Result<(), OsError> {
    use windows_sys::Win32::Foundation::ERROR_NOT_LOCKED;
    use windows_sys::Win32::System::Memory::VirtualUnlock;
    // SAFETY: the caller's contract above; on pages that are not locked
    // VirtualUnlock reads and writes no memory, it takes them off the
    // working set.
    if unsafe { VirtualUnlock(addr.cast_mut(), len) } != 0 {
        return Ok(());
    }
    let e = std::io::Error::last_os_error();
    if e.raw_os_error() == i32::try_from(ERROR_NOT_LOCKED).ok() {
        Ok(())
    } else {
        Err(OsError::Io(e))
    }
}

// --------------------------------------------------------- shared libraries

/// A shared library loaded into the process and never unloaded, so every
/// symbol taken from it stays valid for the process's life.
#[derive(Debug)]
pub struct Library {
    handle: *mut std::ffi::c_void,
}

// SAFETY: the handle names a library the process keeps for good; looking a
// symbol up in it reads the loader's tables, which the loader orders.
unsafe impl Send for Library {}
// SAFETY: as for Send.
unsafe impl Sync for Library {}

impl Library {
    /// Load the library `name` (a file name the platform's loader searches
    /// for: `libibverbs.so.1`, `kernel32.dll`).
    ///
    /// Unix: `dlopen(RTLD_NOW)`. Windows: `LoadLibraryA`. The refusal is the
    /// loader's own text.
    ///
    /// # Safety
    /// The library's initializers run in this process; the caller vouches
    /// that loading `name` is safe to do.
    #[cfg(unix)]
    pub unsafe fn open(name: &std::ffi::CStr) -> Result<Library, OsError> {
        // SAFETY: `name` is NUL-terminated; initializers are the caller's contract.
        let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW) };
        if handle.is_null() {
            // SAFETY: `dlerror` returns the text of this thread's last refusal,
            // or null; the text is read before any other loader call.
            let text = unsafe { libc::dlerror() };
            let why = if text.is_null() {
                "no reason given".to_owned()
            } else {
                // SAFETY: non-null, NUL-terminated, valid until the next loader call.
                unsafe { std::ffi::CStr::from_ptr(text) }
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(OsError::Io(std::io::Error::other(why)));
        }
        Ok(Library { handle })
    }

    /// Load the library `name` (a file name the platform's loader searches
    /// for: `libibverbs.so.1`, `kernel32.dll`).
    ///
    /// Unix: `dlopen(RTLD_NOW)`. Windows: `LoadLibraryA`. The refusal is the
    /// loader's own text.
    ///
    /// # Safety
    /// The library's initializers run in this process; the caller vouches
    /// that loading `name` is safe to do.
    #[cfg(windows)]
    pub unsafe fn open(name: &std::ffi::CStr) -> Result<Library, OsError> {
        use windows_sys::Win32::System::LibraryLoader::LoadLibraryA;
        // SAFETY: `name` is NUL-terminated; initializers are the caller's contract.
        let handle = unsafe { LoadLibraryA(name.as_ptr().cast()) };
        if handle.is_null() {
            let e = std::io::Error::last_os_error();
            return Err(OsError::Io(std::io::Error::new(
                e.kind(),
                format!("LoadLibraryA({name:?}): {e}"),
            )));
        }
        Ok(Library {
            handle: handle.cast(),
        })
    }

    /// The address of the exported symbol `name`; a name the library does not
    /// export is refused by name.
    ///
    /// Unix: `dlsym`. Windows: `GetProcAddress`.
    #[cfg(unix)]
    pub fn symbol(&self, name: &std::ffi::CStr) -> Result<*mut std::ffi::c_void, OsError> {
        // SAFETY: `handle` is a live library handle and `name` NUL-terminated.
        let p = unsafe { libc::dlsym(self.handle, name.as_ptr()) };
        if p.is_null() {
            return Err(OsError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("dlsym: the library exports no {name:?}"),
            )));
        }
        Ok(p)
    }

    /// The address of the exported symbol `name`; a name the library does not
    /// export is refused by name.
    ///
    /// Unix: `dlsym`. Windows: `GetProcAddress`.
    #[cfg(windows)]
    pub fn symbol(&self, name: &std::ffi::CStr) -> Result<*mut std::ffi::c_void, OsError> {
        use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
        // SAFETY: `handle` is a live module handle and `name` NUL-terminated.
        match unsafe { GetProcAddress(self.handle.cast(), name.as_ptr().cast()) } {
            Some(f) => Ok(f as usize as *mut std::ffi::c_void),
            None => Err(OsError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("GetProcAddress: the library exports no {name:?}"),
            ))),
        }
    }
}

// ------------------------------------------------------------------ threads

/// The threads this process runs now.
///
/// Linux: the entries of `/proc/self/task`. Windows: the threads of a
/// Toolhelp snapshot that this process owns. macOS: refused by name.
#[cfg(target_os = "linux")]
pub fn thread_count() -> Result<usize, OsError> {
    std::fs::read_dir("/proc/self/task")
        .map(Iterator::count)
        .map_err(OsError::Io)
}

/// The threads this process runs now.
///
/// Linux: the entries of `/proc/self/task`. Windows: the threads of a
/// Toolhelp snapshot that this process owns. macOS: refused by name.
#[cfg(target_os = "macos")]
pub fn thread_count() -> Result<usize, OsError> {
    Err(OsError::Unsupported {
        call: "/proc/self/task",
    })
}

/// The threads this process runs now.
///
/// Linux: the entries of `/proc/self/task`. Windows: the threads of a
/// Toolhelp snapshot that this process owns. macOS: refused by name.
#[cfg(windows)]
pub fn thread_count() -> Result<usize, OsError> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    // SAFETY: the call takes no pointer.
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snapshot == INVALID_HANDLE_VALUE {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    // SAFETY: `THREADENTRY32` is a C struct of integers; all-zero bytes are a
    // value of it.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = u32::try_from(size_of::<THREADENTRY32>())
        .expect("a THREADENTRY32 is smaller than a u32 holds");
    // SAFETY: the call takes no pointer.
    let me = unsafe { GetCurrentProcessId() };
    let mut count = 0;
    // SAFETY: `snapshot` is the live snapshot above and `entry` a live
    // `THREADENTRY32` whose `dwSize` is set.
    let mut more = unsafe { Thread32First(snapshot, &raw mut entry) };
    while more != 0 {
        count += usize::from(entry.th32OwnerProcessID == me);
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &raw mut entry) };
    }
    // SAFETY: `snapshot` is the live handle above, closed once.
    unsafe { CloseHandle(snapshot) };
    Ok(count)
}

/// One last-level cache of the machine and the cores that share it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheGroup {
    /// The cores that share the cache, each as its logical cpus, ascending;
    /// the cores ascend by their first cpu.
    pub cores: Vec<Vec<u32>>,
    /// The cache's size in bytes.
    pub bytes: u64,
}

/// The machine's L3 caches, each with the cores that share it, ascending by
/// the first cpu of the group; empty when the system reports no L3.
///
/// Windows: `GetLogicalProcessorInformationEx`'s core and cache relations.
/// Linux and macOS: the platform's own sources are read elsewhere (sysfs,
/// [`perf_levels`]), so the call is refused by name.
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub fn l3_groups() -> Result<Vec<CacheGroup>, OsError> {
    Err(OsError::Unsupported {
        call: "GetLogicalProcessorInformationEx",
    })
}

/// The machine's L3 caches, each with the cores that share it, ascending by
/// the first cpu of the group; empty when the system reports no L3.
///
/// Windows: `GetLogicalProcessorInformationEx`'s core and cache relations.
/// Linux and macOS: the platform's own sources are read elsewhere (sysfs,
/// [`perf_levels`]), so the call is refused by name.
#[cfg(windows)]
pub fn l3_groups() -> Result<Vec<CacheGroup>, OsError> {
    win::one_group()?;
    let (cores, caches) = win::processor_relations()?;
    let cpus =
        |mask: usize| -> Vec<u32> { (0..usize::BITS).filter(|b| mask >> b & 1 == 1).collect() };
    let mut groups: Vec<CacheGroup> = caches
        .into_iter()
        .map(|(shared, bytes)| {
            let mut cores: Vec<Vec<u32>> = cores
                .iter()
                .filter(|&&core| core & shared != 0)
                .map(|&core| cpus(core))
                .collect();
            cores.sort_by_key(|c| c.first().copied());
            CacheGroup { cores, bytes }
        })
        .collect();
    groups.sort_by_key(|g| g.cores.first().and_then(|c| c.first().copied()));
    Ok(groups)
}

// ------------------------------------------------------------------ windows

/// The Win32 helpers the Windows bodies above share.
#[cfg(windows)]
mod win {
    use super::OsError;
    use std::path::{Component, Path, Prefix};
    use std::sync::Mutex;

    /// Refuses a machine whose cpus span more than one processor group: a
    /// mask names the cpus of one group, and a mask cut to the first group
    /// would be wrong without saying so.
    pub(super) fn one_group() -> Result<(), OsError> {
        use windows_sys::Win32::System::Threading::GetActiveProcessorGroupCount;
        // SAFETY: the call takes no pointer.
        let groups = unsafe { GetActiveProcessorGroupCount() };
        if groups == 1 {
            return Ok(());
        }
        Err(OsError::Io(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            format!(
                "this machine has {groups} processor groups; a cpu mask names the cpus of one \
                 group"
            ),
        )))
    }

    /// Set the calling thread's affinity mask.
    pub(super) fn set_thread_mask(mask: usize) -> Result<(), OsError> {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask};
        if mask == 0 {
            return Err(OsError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "an empty cpu set",
            )));
        }
        // SAFETY: the pseudo handle of the calling thread is always valid.
        if unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) } == 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }

    /// `p` as the NUL-terminated wide string Win32 takes, made absolute. A
    /// path holding a NUL is refused; a path past the classic 260-character
    /// limit takes the verbatim prefix that lifts it.
    pub(super) fn wide_path(p: &Path) -> Result<Vec<u16>, OsError> {
        use std::os::windows::ffi::OsStrExt;
        let abs = std::path::absolute(p).map_err(OsError::Io)?;
        let mut wide: Vec<u16> = abs.as_os_str().encode_wide().collect();
        if wide.contains(&0) {
            return Err(OsError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "a path holds a NUL",
            )));
        }
        const SHORT: usize = 240;
        if wide.len() >= SHORT {
            match abs.components().next() {
                Some(Component::Prefix(prefix)) if matches!(prefix.kind(), Prefix::Disk(_)) => {
                    let mut long: Vec<u16> = r"\\?\".encode_utf16().collect();
                    long.append(&mut wide);
                    wide = long;
                }
                Some(Component::Prefix(prefix)) if matches!(prefix.kind(), Prefix::UNC(..)) => {
                    // `\\server\share` becomes `\\?\UNC\server\share`.
                    let rest = wide.split_off(2);
                    wide = std::ffi::OsString::from(r"\\?\UNC\")
                        .encode_wide()
                        .collect();
                    wide.extend(rest);
                }
                _ => {}
            }
        }
        wide.push(0);
        Ok(wide)
    }

    /// The working set's minimum, maximum and flags.
    pub(super) fn working_set() -> Result<(usize, usize, u32), OsError> {
        use windows_sys::Win32::System::Memory::GetProcessWorkingSetSizeEx;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let (mut min, mut max, mut flags) = (0usize, 0usize, 0u32);
        // SAFETY: the pseudo handle of this process is always valid, and the
        // three outputs are live values the call writes.
        let rc = unsafe {
            GetProcessWorkingSetSizeEx(
                GetCurrentProcess(),
                &raw mut min,
                &raw mut max,
                &raw mut flags,
            )
        };
        if rc == 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok((min, max, flags))
    }

    /// Raise the working set's minimum by `bytes`, and its maximum with it.
    /// Threads that lock in parallel raise it one after another.
    pub(super) fn raise_working_set(bytes: usize) -> Result<(), OsError> {
        use windows_sys::Win32::System::Memory::SetProcessWorkingSetSizeEx;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        static RAISE: Mutex<()> = Mutex::new(());
        let _held = RAISE.lock().unwrap_or_else(|e| e.into_inner());
        let (min, max, flags) = working_set()?;
        let min = min.saturating_add(bytes);
        let max = max.max(min.saturating_add(bytes));
        // SAFETY: the pseudo handle of this process is always valid.
        if unsafe { SetProcessWorkingSetSizeEx(GetCurrentProcess(), min, max, flags) } == 0 {
            let e = std::io::Error::last_os_error();
            return Err(OsError::Io(std::io::Error::new(
                e.kind(),
                format!("SetProcessWorkingSetSizeEx(minimum {min} B, maximum {max} B): {e}"),
            )));
        }
        Ok(())
    }

    /// The cpu masks of the machine's cores, and of its L3 caches with their
    /// sizes, from one `GetLogicalProcessorInformationEx` call.
    pub(super) fn processor_relations() -> Result<(Vec<usize>, Vec<(usize, u64)>), OsError> {
        use windows_sys::Win32::System::SystemInformation::{
            GetLogicalProcessorInformationEx, RelationAll, RelationCache, RelationProcessorCore,
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
        };
        let mut bytes = 0u32;
        // SAFETY: a null buffer asks for the size the call needs, which it
        // writes to `bytes`.
        unsafe {
            GetLogicalProcessorInformationEx(RelationAll, std::ptr::null_mut(), &raw mut bytes)
        };
        let mut words = vec![0u64; (bytes as usize).div_ceil(size_of::<u64>())];
        bytes = u32::try_from(words.len() * size_of::<u64>()).map_err(|_| {
            OsError::Io(std::io::Error::other(
                "the processor information is too large",
            ))
        })?;
        // SAFETY: `words` is `bytes` writable bytes, aligned to 8.
        let rc = unsafe {
            GetLogicalProcessorInformationEx(RelationAll, words.as_mut_ptr().cast(), &raw mut bytes)
        };
        if rc == 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        let base = words.as_ptr().cast::<u8>();
        let (mut cores, mut caches) = (Vec::new(), Vec::new());
        let mut at = 0usize;
        while at < bytes as usize {
            // SAFETY: the records are laid end to end from the start of the
            // buffer, each `Size` bytes, and the buffer is 8-aligned as the
            // records are; `at` is inside the `bytes` the call wrote.
            let record = unsafe { base.add(at) }.cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
            // SAFETY: `record` points at a record the call wrote; the union
            // member read is the one `Relationship` names.
            let (relationship, size) = unsafe { ((*record).Relationship, (*record).Size) };
            if size == 0 {
                return Err(OsError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "a processor information record of size 0",
                )));
            }
            if relationship == RelationProcessorCore {
                // SAFETY: as above, the `Processor` member.
                cores.push(unsafe { (*record).Anonymous.Processor.GroupMask[0].Mask });
            } else if relationship == RelationCache {
                // SAFETY: as above, the `Cache` member.
                let (level, mask, size) = unsafe {
                    let cache = &(*record).Anonymous.Cache;
                    (cache.Level, cache.Anonymous.GroupMask.Mask, cache.CacheSize)
                };
                if level == 3 {
                    caches.push((mask, u64::from(size)));
                }
            }
            at += size as usize;
        }
        Ok((cores, caches))
    }
}

#[cfg(test)]
mod tests {
    use super::{OsError, Populated};
    use std::path::PathBuf;

    /// A scratch file of this process's own making, removed when the test
    /// ends.
    fn scratch(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("bloomery-os-{name}-{}", std::process::id()));
        let _ = std::fs::remove_file(&p);
        p
    }

    /// `len` bytes on a page boundary, zeroed: the mapping the populate
    /// advice and the resident-page count take.
    struct Page {
        ptr: *mut u8,
        len: usize,
        layout: std::alloc::Layout,
    }

    impl Page {
        fn new(len: usize) -> Page {
            let layout =
                std::alloc::Layout::from_size_align(len, 4096).expect("a page-aligned layout");
            // SAFETY: `layout` has a non-zero size; the memory is zeroed below
            // before anything reads it.
            let ptr = unsafe { std::alloc::alloc(layout) };
            assert!(!ptr.is_null(), "the page-aligned memory is there");
            // SAFETY: `ptr` is `len` writable bytes of the allocation above.
            unsafe { std::ptr::write_bytes(ptr, 0, len) };
            Page { ptr, len, layout }
        }

        fn addr(&self) -> *mut std::ffi::c_void {
            self.ptr.cast()
        }
    }

    impl Drop for Page {
        fn drop(&mut self) {
            // SAFETY: `ptr` came from `alloc` with this layout, and nothing
            // uses it after the drop.
            unsafe { std::alloc::dealloc(self.ptr, self.layout) };
        }
    }

    /// The cpus the calling thread may run on: at least one, ascending.
    #[test]
    fn the_mask_names_the_cpus_the_thread_may_run_on() {
        let cpus = super::mask_cpus().expect("the mask reads");
        assert!(!cpus.is_empty(), "the mask names a cpu");
        assert!(
            cpus.windows(2).all(|w| w[0] < w[1]),
            "the mask is ascending: {cpus:?}"
        );
    }

    /// The mask the caller sets is the mask the thread then has; the platform
    /// with no per-thread mask refuses the call by name.
    #[test]
    fn the_mask_is_the_one_the_caller_sets() {
        #[cfg(any(target_os = "linux", windows))]
        {
            let cpus = super::mask_cpus().expect("the mask reads");
            let one = &cpus[..1];
            super::set_mask(one).expect("the mask is set");
            assert_eq!(super::mask_cpus().expect("the mask reads back"), one);
        }
        #[cfg(target_os = "macos")]
        {
            let e = super::set_mask(&[0]).expect_err("the platform has no mask");
            assert!(
                matches!(e, OsError::Unsupported { call } if call == "sched_setaffinity"),
                "{e}"
            );
        }
    }

    /// A pin of a cpu the mask does not name is refused.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn a_pin_past_the_mask_is_refused() {
        let e = super::pin(u32::MAX).expect_err("the cpu is past the mask");
        assert!(
            matches!(&e, OsError::Io(e) if e.kind() == std::io::ErrorKind::InvalidInput),
            "{e}"
        );
    }

    /// A pin of a cpu the mask names holds the thread on it; the platform with
    /// no per-thread mask refuses the pin by name.
    #[test]
    fn a_pin_holds_the_thread_on_its_cpu() {
        #[cfg(any(target_os = "linux", windows))]
        {
            let cpus = super::mask_cpus().expect("the mask reads");
            let cpu = cpus[0];
            super::pin(cpu).expect("the pin holds");
            assert_eq!(super::mask_cpus().expect("the mask reads back"), vec![cpu]);
        }
        #[cfg(target_os = "macos")]
        {
            let e = super::pin(0).expect_err("the platform has no mask");
            assert!(
                matches!(e, OsError::Unsupported { call } if call == "sched_setaffinity"),
                "{e}"
            );
        }
    }

    /// A thread pinned to a cpu reads that cpu as the one it runs on; the
    /// platform that names no running cpu refuses by name.
    #[test]
    fn a_pinned_thread_reads_its_running_cpu() {
        #[cfg(any(target_os = "linux", windows))]
        {
            let cpus = super::mask_cpus().expect("the mask reads");
            let cpu = cpus[0];
            super::pin(cpu).expect("the pin holds");
            assert_eq!(super::running_cpu().expect("the cpu reads"), cpu);
        }
        #[cfg(target_os = "macos")]
        {
            let e = super::running_cpu().expect_err("the platform names no cpu");
            assert!(
                matches!(e, OsError::Unsupported { call } if call == "sched_getcpu"),
                "{e}"
            );
        }
    }

    /// Floating widens a narrow mask back to the cpus the process may run on;
    /// the platform with no mask has nothing to widen and says so.
    #[test]
    fn floating_widens_the_mask() {
        #[cfg(any(target_os = "linux", windows))]
        {
            let cpus = super::mask_cpus().expect("the mask reads");
            super::set_mask(&cpus[..1]).expect("the mask is set");
            super::float_everywhere().expect("the mask widens");
            let after = super::mask_cpus().expect("the mask reads back");
            assert!(
                after.len() >= cpus.len(),
                "the mask widened: {cpus:?} then {after:?}"
            );
        }
        #[cfg(target_os = "macos")]
        super::float_everywhere().expect("there is no mask to widen");
    }

    /// The page faults of the calling thread are a count that does not go
    /// back; the platform that counts a process, not a thread, refuses the
    /// per-thread count by name.
    #[test]
    fn the_thread_faults_are_counted() {
        #[cfg(target_os = "linux")]
        {
            let before = super::thread_faults().expect("the fault count reads");
            let after = super::thread_faults().expect("the fault count reads");
            assert!(
                after >= before,
                "the count does not go back: {before} then {after}"
            );
        }
        #[cfg(not(target_os = "linux"))]
        {
            let e = super::thread_faults().expect_err("the platform counts a process");
            assert!(
                matches!(e, OsError::Unsupported { call } if call == "getrusage(RUSAGE_THREAD)"),
                "{e}"
            );
        }
    }

    /// A direct open of a file the process wrote is the handle of that file;
    /// the flag the platform has for it is named.
    #[test]
    fn a_direct_open_is_the_handle_of_the_file() {
        let p = scratch("direct");
        std::fs::write(&p, vec![7u8; 4096]).expect("the file is written");
        let file = super::open_direct(&p).expect("the file opens for direct reads");
        let len = file.metadata().expect("the file has a size").len();
        let _ = std::fs::remove_file(&p);
        assert_eq!(len, 4096, "the handle is the file that was written");
        #[cfg(any(target_os = "linux", windows))]
        assert!(super::DIRECT_FLAG.is_some(), "the platform has the flag");
        #[cfg(target_os = "macos")]
        assert!(super::DIRECT_FLAG.is_none(), "the platform has no flag");
    }

    /// A direct read bypasses the cache: the platform takes a sector-aligned
    /// read and refuses one that is not, which a buffered handle would take.
    #[cfg(windows)]
    #[test]
    fn a_direct_read_owes_the_sector_alignment() {
        use super::FileExt;
        let p = scratch("direct-align");
        std::fs::write(&p, vec![7u8; 8192]).expect("the file is written");
        let file = super::open_direct(&p).expect("the file opens for direct reads");
        let span = Page::new(4096);
        // SAFETY: the span is `len` writable, initialised bytes owned by `span`.
        let buf = unsafe { std::slice::from_raw_parts_mut(span.ptr, span.len) };
        let aligned = file.read_exact_at(buf, 4096);
        let ragged = file.read_exact_at(&mut buf[..100], 0);
        let _ = std::fs::remove_file(&p);
        aligned.expect("a sector-aligned read is taken");
        assert!(buf.iter().all(|&b| b == 7), "the bytes are the file's");
        ragged.expect_err("a read of 100 bytes is not a whole sector");
    }

    /// A direct read that starts inside the file and runs past its end gets
    /// the bytes up to the end, and one that starts at or past the end, at
    /// any offset, gets 0, as `pread` does.
    #[cfg(windows)]
    #[test]
    fn a_direct_read_stops_at_the_end_of_the_file() {
        let p = scratch("direct-eof");
        let data: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&p, &data).expect("the file is written");
        let file = super::open_direct(&p).expect("the file opens for direct reads");
        let span = Page::new(8192);
        // SAFETY: the span is `len` writable bytes owned by `span`, and the read
        // only writes into them.
        let buf = unsafe {
            std::slice::from_raw_parts_mut(span.ptr.cast::<std::mem::MaybeUninit<u8>>(), span.len)
        };
        let inside = super::read_at_uninit(&file, buf, 8192);
        let at_end = super::read_at_uninit(&file, buf, 12_288);
        // The offsets a short read leaves a retry at: unaligned, at the end and past it.
        let far =
            [10_000u64, 16_384, 20_001, 1 << 30].map(|at| super::read_at_uninit(&file, buf, at));
        let _ = std::fs::remove_file(&p);
        assert_eq!(inside.expect("a read across the end is taken"), 1808);
        assert_eq!(at_end.expect("a read past the end is taken"), 0);
        for (at, got) in [10_000u64, 16_384, 20_001, 1 << 30].into_iter().zip(far) {
            assert_eq!(got.unwrap_or_else(|e| panic!("at {at}: {e}")), 0);
        }
    }

    /// A rename that replaces nothing moves the file; a rename onto an
    /// existing file is refused.
    #[test]
    fn a_rename_onto_an_existing_file_is_refused() {
        let from = scratch("rename-from");
        let to = scratch("rename-to");
        let there = scratch("rename-there");
        std::fs::write(&from, b"a").expect("the file is written");
        std::fs::write(&there, b"b").expect("the file is written");
        super::rename_noreplace(&from, &to).expect("the rename moves the file");
        assert!(to.exists(), "the file is at its new name");
        let e = super::rename_noreplace(&there, &to).expect_err("the target exists");
        assert!(
            matches!(&e, OsError::Io(e) if e.kind() == std::io::ErrorKind::AlreadyExists),
            "{e}"
        );
        let _ = std::fs::remove_file(&to);
        let _ = std::fs::remove_file(&there);
    }

    /// The free bytes of a directory are its free blocks times their size, so
    /// the count is a whole number of 512-byte sectors (every filesystem's
    /// fragment size is one); a count of blocks without their size is not.
    #[test]
    fn the_free_bytes_of_a_directory_are_counted() {
        let dir = std::env::temp_dir();
        let free = super::free_bytes(&dir).expect("the filesystem answers");
        assert!(free > 0, "the filesystem has room: {free}");
        assert_eq!(
            free % 512,
            0,
            "free_bytes {free} is not blocks times their size"
        );
    }

    /// The page cache drops the clean pages of a file; the platform with no
    /// `posix_fadvise` refuses the drop by name.
    #[test]
    fn the_page_cache_drops_a_files_clean_pages() {
        let p = scratch("fadvise");
        std::fs::write(&p, b"bloomery").expect("the file is written");
        let file = std::fs::File::open(&p).expect("the file opens");
        let dropped = super::fadvise_dontneed(&file, 0, 8);
        let _ = std::fs::remove_file(&p);
        #[cfg(target_os = "linux")]
        {
            dropped.expect("the pages drop");
            // An offset the kernel's offset type cannot hold is refused by name.
            let e = super::fadvise_dontneed(&file, u64::MAX, 8).expect_err("the offset is too big");
            assert!(
                matches!(&e, OsError::Io(io) if io.kind() == std::io::ErrorKind::InvalidInput),
                "{e}"
            );
        }
        #[cfg(not(target_os = "linux"))]
        {
            let e = dropped.expect_err("the platform has no call");
            assert!(
                matches!(e, OsError::Unsupported { call } if call == "posix_fadvise"),
                "{e}"
            );
        }
    }

    /// A file's bytes are written out.
    #[test]
    fn a_files_bytes_are_written_out() {
        let p = scratch("sync");
        std::fs::write(&p, b"bloomery").expect("the file is written");
        // Windows flushes through a handle that can write.
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(&p)
            .expect("the file opens");
        super::sync_range(&file, 0, 8).expect("the bytes are written out");
        // An offset the kernel's offset type cannot hold is refused by name.
        #[cfg(unix)]
        {
            let e = super::sync_range(&file, u64::MAX, 8).expect_err("the offset is too big");
            assert!(
                matches!(&e, OsError::Io(io) if io.kind() == std::io::ErrorKind::InvalidInput),
                "{e}"
            );
        }
        let _ = std::fs::remove_file(&p);
    }

    /// The pages of a span are faulted in: by the platform's advice where it
    /// has one, by a read of one byte a page where it has none.
    #[test]
    fn a_span_is_faulted_in() {
        let span = Page::new(8192);
        let addr = span.addr();
        // SAFETY: the span is the page-aligned allocation above, so its pages
        // are inside one live mapping.
        let got = unsafe {
            super::populate_span(addr, span.len, 4096, || {
                super::advise_populate(addr, span.len)
            })
        }
        .expect("the pages fault in");
        #[cfg(target_os = "linux")]
        assert_eq!(got, Populated::Advised);
        #[cfg(not(target_os = "linux"))]
        assert_eq!(got, Populated::Touched);
    }

    /// Linux takes the huge-page advice for whole pages of anonymous memory;
    /// macOS and Windows, which have no such advice, refuse it by name.
    #[test]
    fn the_huge_page_advice_is_taken_where_the_platform_has_it() {
        let span = Page::new(4 << 20);
        // SAFETY: the span is the page-aligned allocation above, whole pages
        // of this process's anonymous memory.
        let got = unsafe { super::advise_huge(span.addr(), span.len) };
        #[cfg(target_os = "linux")]
        {
            assert!(
                got.is_ok()
                    || matches!(&got, Err(OsError::Io(e)) if e.raw_os_error() == Some(libc::EINVAL)),
                "{got:?}"
            );
            if got.is_ok() {
                let smaps = std::fs::read_to_string("/proc/self/smaps").expect("the mapping flags");
                let at = span.addr().addr();
                let flags = smaps
                    .lines()
                    .skip_while(|line| {
                        let Some((first, last)) = line
                            .split_whitespace()
                            .next()
                            .and_then(|range| range.split_once('-'))
                        else {
                            return true;
                        };
                        let first = usize::from_str_radix(first, 16).expect("the mapping start");
                        let last = usize::from_str_radix(last, 16).expect("the mapping end");
                        !(first <= at && at < last)
                    })
                    .find(|line| line.starts_with("VmFlags:"))
                    .expect("the advised mapping's flags");
                assert!(flags.split_whitespace().any(|flag| flag == "hg"), "{flags}");
            }
        }
        #[cfg(not(target_os = "linux"))]
        assert!(
            matches!(&got, Err(OsError::Unsupported { call }) if *call == "madvise(MADV_HUGEPAGE)"),
            "{got:?}"
        );
    }

    /// The read-ahead advice queues a dropped file's pages: after the page cache let go of a mapped
    /// file's clean pages, the advice over its mapping brings every page back (the bytes it covers
    /// are whole pages over the span, in calls of at most [`super::WILLNEED_CHUNK`]), and an empty
    /// span is none.
    #[test]
    fn willneed_brings_a_dropped_files_pages_back() {
        assert_eq!(super::advise_willneed(&[]).expect("an empty span"), 0);
        // Windows: the prefetch takes whole pages over a committed span and
        // answers with their bytes.
        #[cfg(windows)]
        {
            let span = Page::new(5 << 20);
            // SAFETY: the span is `len` initialised bytes owned by `span`.
            let bytes = unsafe { std::slice::from_raw_parts(span.ptr, span.len) };
            let covered = super::advise_willneed(&bytes[100..bytes.len() - 100])
                .expect("the advice is taken");
            assert_eq!(covered, span.len as u64, "whole pages over the span");
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            let p = scratch("willneed");
            let len = 5 * (1 << 20) + 123;
            std::fs::write(&p, vec![7u8; len]).expect("the file is written");
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&p)
                .expect("the file opens");
            file.sync_all().expect("the pages are written out");
            let fd = file.as_raw_fd();
            // SAFETY: a read-only shared mapping of the open file over its length; it is unmapped
            // below, after the last use of `span`.
            let map = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    fd,
                    0,
                )
            };
            assert_ne!(map, libc::MAP_FAILED, "{}", std::io::Error::last_os_error());
            let pages = len.div_ceil(4096);
            let resident = |vec: &mut Vec<u8>| {
                vec.clear();
                vec.resize(pages, 0);
                // SAFETY: the mapping above holds `len` bytes, and `vec` a byte a page of them.
                unsafe { super::mincore(map.cast(), len, vec) }.expect("the pages are counted");
                vec.iter().filter(|b| **b & 1 == 1).count()
            };
            let mut vec = Vec::new();
            super::fadvise_dontneed(&file, 0, 0).expect("the clean pages drop");
            let before = resident(&mut vec);
            assert!(
                before < pages,
                "the cache dropped no page of the file ({before} of {pages} resident): this \
                 filesystem keeps its pages, so the advice has nothing to bring back"
            );
            // SAFETY: the whole mapping, live until the unmap below.
            let span = unsafe { std::slice::from_raw_parts(map.cast::<u8>().cast_const(), len) };
            let covered = super::advise_willneed(span).expect("the advice is taken");
            assert_eq!(covered, (pages * 4096) as u64, "whole pages over the span");
            let t0 = std::time::Instant::now();
            let mut now = resident(&mut vec);
            while now < pages && t0.elapsed() < std::time::Duration::from_secs(10) {
                std::thread::sleep(std::time::Duration::from_millis(5));
                now = resident(&mut vec);
            }
            // SAFETY: `map` and `len` are the mapping above; `span` is not used past this point.
            unsafe { libc::munmap(map, len) };
            let _ = std::fs::remove_file(&p);
            assert_eq!(
                now, pages,
                "the advice queued the file's pages: {before} resident before, {now} of {pages} after"
            );
        }
    }

    /// The resident pages of a span are counted, a byte a page.
    #[test]
    fn a_span_s_resident_pages_are_counted() {
        let span = Page::new(8192);
        let mut vec = [0u8; 2];
        // SAFETY: the span is the page-aligned allocation above, so its pages
        // are inside one live mapping, and `vec` holds a byte for each.
        unsafe { super::mincore(span.addr(), span.len, &mut vec) }.expect("the pages are counted");
        // Linux answers for every page of the range; macOS answers for the
        // first page of it, and Windows for the pages in the working set, so
        // the claim all make is the first page.
        #[cfg(target_os = "linux")]
        assert!(
            vec.iter().all(|b| b & 1 == 1),
            "the pages are resident: {vec:?}"
        );
        #[cfg(not(target_os = "linux"))]
        assert_eq!(vec[0] & 1, 1, "the first page is resident: {vec:?}");
    }

    /// The base page is a power of two of at least 4 KiB: the row room counts
    /// pages, and a page it cannot count in is a page it cannot size a room
    /// in.
    #[test]
    fn the_base_page_is_a_power_of_two_of_at_least_four_kibibytes() {
        let page = super::page_bytes().expect("the base page reads");
        assert!(page >= 4096, "the base page is {page} B");
        assert!(page.is_power_of_two(), "the base page is {page} B");
        // x86_64 Linux: the base page is 4 KiB (aarch64 kernels may take 16
        // or 64 KiB).
        #[cfg(all(any(target_os = "linux", windows), target_arch = "x86_64"))]
        assert_eq!(page, 4096, "the kernel's base page");
        // macOS: the kernel's base page is 16 KiB on Apple silicon.
        #[cfg(target_os = "macos")]
        assert!(page >= 16384, "the base page is {page} B");
        // A page the row room cannot count in is refused by name.
        assert_eq!(super::counted_page(4096).expect("4 KiB counts"), 4096);
        assert_eq!(super::counted_page(16384).expect("16 KiB counts"), 16384);
        assert_eq!(super::counted_page(65536).expect("64 KiB counts"), 65536);
        for bad in [0u64, 1, 3000, 4095, 5000] {
            let why = super::counted_page(bad).expect_err("the page cannot be counted in");
            assert!(why.to_string().contains(&bad.to_string()), "{why}");
        }
    }

    /// The host's total and available memory, in bytes: the platform's own
    /// reading, with the total the machine has and the available no more
    /// than it.
    #[test]
    fn the_host_memory_names_its_total_and_its_available_bytes() {
        let memory = super::host_memory().expect("the host memory reads");
        assert!(memory.total_bytes > 0, "the host has memory");
        assert!(memory.available_bytes > 0, "the host has memory available");
        // Linux: the reading is `/proc/meminfo`'s own lines.
        #[cfg(target_os = "linux")]
        {
            // `MemAvailable` moves between two reads; `MemTotal` does not.
            assert!(memory.available_bytes <= memory.total_bytes);
            let text = std::fs::read_to_string("/proc/meminfo").expect("meminfo reads");
            let (total, _) = super::meminfo_bytes(&text).expect("the meminfo lines read");
            assert_eq!(memory.total_bytes, total);
        }
        // Windows: what is available is part of what the machine has.
        #[cfg(windows)]
        assert!(memory.available_bytes <= memory.total_bytes);
        // macOS: the total is the machine's `hw.memsize`.
        #[cfg(target_os = "macos")]
        assert_eq!(
            memory.total_bytes,
            super::sysctl_u64("hw.memsize").expect("hw.memsize reads")
        );
    }

    /// The `MemTotal` and `MemAvailable` of a `/proc/meminfo` text, in
    /// bytes; a text without the line, or with a value that is not a whole
    /// number of kB, is refused.
    #[cfg(target_os = "linux")]
    #[test]
    fn meminfo_reads_its_lines_in_kb() {
        let text = "MemTotal:       263741212 kB\nMemFree:         1234567 kB\n\
                    MemAvailable:   257300180 kB\nBuffers:            1234 kB\n";
        assert_eq!(
            super::meminfo_bytes(text).expect("the lines read"),
            (263_741_212 * 1024, 257_300_180 * 1024)
        );
        assert!(super::meminfo_bytes("MemTotal: 1 kB\n").is_err());
        assert!(super::meminfo_bytes("MemAvailable: 1 kB\n").is_err());
        for value in ["12x kB", "12 MB", "kB"] {
            let text = format!("MemTotal: 1 kB\nMemAvailable: {value}\n");
            assert!(super::meminfo_bytes(&text).is_err(), "{value}");
        }
    }

    /// The machine's performance levels: their cores, their threads and the
    /// cache they share. The platform with no such levels refuses the call
    /// by name.
    #[test]
    fn the_machine_names_its_performance_levels() {
        // Linux and Windows: the platform has no performance levels.
        #[cfg(any(target_os = "linux", windows))]
        {
            let e = super::perf_levels().expect_err("the platform has no performance levels");
            assert!(
                matches!(e, OsError::Unsupported { call } if call == "sysctl(hw.perflevel*)"),
                "{e}"
            );
        }
        // macOS: the machine names its levels, their cores and their cache.
        #[cfg(target_os = "macos")]
        {
            let levels = super::perf_levels().expect("the performance levels read");
            assert!(!levels.is_empty(), "the machine names a level");
            for level in levels {
                assert!(level.physical_cpus > 0, "the level has cores");
                assert!(level.logical_cpus >= level.physical_cpus);
                assert!(level.l2_bytes > 0, "the level has a cache");
            }
        }
    }

    /// This process's peak resident set, in bytes: the platform's own unit
    /// widened to bytes.
    #[test]
    fn the_peak_resident_set_is_in_bytes() {
        let bytes = super::max_rss_bytes().expect("the peak resident set reads");
        assert!(bytes > 0, "the process holds memory");
        // Linux: `ru_maxrss` counts kibibytes, so the bytes are a whole
        // number of them.
        #[cfg(target_os = "linux")]
        assert_eq!(bytes % 1024, 0, "the bytes are whole kibibytes: {bytes}");
        // Both: a test process holds more than a mebibyte and less than the
        // machine, so a count left in kibibytes, or multiplied once more, is
        // out of range.
        let total = super::host_memory()
            .expect("the host memory reads")
            .total_bytes;
        assert!(
            (1 << 20..=total).contains(&bytes),
            "the peak is {bytes} B on a {total} B host"
        );
        #[cfg(target_os = "linux")]
        assert_eq!(super::rss_bytes(2048), 2_097_152);
        #[cfg(target_os = "macos")]
        assert_eq!(super::rss_bytes(2048), 2048);
        #[cfg(unix)]
        {
            let children = super::children_max_rss_bytes().expect("the children's peak reads");
            assert!(children <= total, "the children's peak is {children} B");
        }
        #[cfg(windows)]
        {
            let e = super::children_max_rss_bytes().expect_err("Windows keeps no children's peak");
            assert!(
                matches!(e, OsError::Unsupported { call } if call == "getrusage(RUSAGE_CHILDREN)"),
                "{e}"
            );
        }
    }

    /// Bytes written at an offset are the bytes read at it, whatever the
    /// cursor holds; a read past the end of the file is `UnexpectedEof`.
    #[test]
    fn positional_io_reads_and_writes_at_offsets() {
        use super::FileExt;
        let p = scratch("positional");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&p)
            .expect("the file opens");
        file.write_all_at(b"tail", 4).expect("the tail is written");
        file.write_all_at(b"head", 0).expect("the head is written");
        let mut all = [0u8; 8];
        file.read_exact_at(&mut all, 0).expect("the bytes are read");
        let mut mid = [0u8; 4];
        file.read_exact_at(&mut mid, 2).expect("the middle is read");
        let mut past = [0u8; 4];
        let e = file
            .read_exact_at(&mut past, 6)
            .expect_err("the file ends first");
        let _ = std::fs::remove_file(&p);
        assert_eq!(&all, b"headtail");
        assert_eq!(&mid, b"adta");
        assert_eq!(e.kind(), std::io::ErrorKind::UnexpectedEof, "{e}");
    }

    /// The machine's L3 groups: every core's cpus are cpus the thread's mask
    /// names, no cpu is in two groups, and each cache has a size; the
    /// platforms that read their topology elsewhere refuse by name.
    #[test]
    fn the_l3_groups_cover_the_cpus() {
        #[cfg(windows)]
        {
            let groups = super::l3_groups().expect("the topology reads");
            let mask = super::mask_cpus().expect("the mask reads");
            let mut seen = Vec::new();
            for group in &groups {
                assert!(group.bytes > 0, "the cache has a size");
                assert!(!group.cores.is_empty(), "the cache is shared by a core");
                for core in &group.cores {
                    assert!(core.windows(2).all(|w| w[0] < w[1]), "{core:?}");
                    seen.extend(core.iter().copied());
                }
            }
            seen.sort_unstable();
            let all = seen.len();
            seen.dedup();
            assert_eq!(seen.len(), all, "a cpu is in two groups");
            if !groups.is_empty() {
                assert_eq!(seen, mask, "the groups hold the cpus the mask names");
            }
        }
        #[cfg(unix)]
        {
            let e = super::l3_groups().expect_err("the platform reads its topology elsewhere");
            assert!(
                matches!(e, OsError::Unsupported { call } if call == "GetLogicalProcessorInformationEx"),
                "{e}"
            );
        }
    }

    /// The thread count includes the threads this process has started and not
    /// ended; macOS refuses it by name.
    #[test]
    fn the_thread_count_follows_the_threads() {
        #[cfg(any(target_os = "linux", windows))]
        {
            let (stop, parked) = std::sync::mpsc::channel::<()>();
            let parked = std::sync::Arc::new(std::sync::Mutex::new(parked));
            let started = std::sync::Arc::new(std::sync::Barrier::new(4));
            let threads: Vec<_> = (0..3)
                .map(|_| {
                    let (parked, started) = (parked.clone(), started.clone());
                    std::thread::spawn(move || {
                        started.wait();
                        let _ = parked.lock().expect("the lock").recv();
                    })
                })
                .collect();
            started.wait();
            let count = super::thread_count().expect("the threads are counted");
            drop(stop);
            for t in threads {
                t.join().expect("the thread ends");
            }
            // The three threads above and the one this test runs on.
            assert!(count >= 4, "{count} threads counted");
        }
        #[cfg(target_os = "macos")]
        assert!(matches!(
            super::thread_count(),
            Err(OsError::Unsupported {
                call: "/proc/self/task"
            })
        ));
    }

    /// Pages are locked and unlocked, and a limit sentence is there for a
    /// refusal to carry.
    #[test]
    fn pages_are_locked_and_unlocked() {
        let span = Page::new(4 * 4096);
        // SAFETY: the span is the page-aligned allocation above, inside one
        // live mapping.
        unsafe { super::lock_pages(span.addr(), span.len) }.expect("the pages lock");
        // SAFETY: as above; the pages are the ones locked.
        unsafe { super::unlock_pages(span.addr(), span.len) }.expect("the pages unlock");
        assert!(!super::lock_limit().is_empty(), "the limit has a sentence");
    }

    /// Dropping a span's pages from the process keeps what the pages hold:
    /// the next read gets the same bytes.
    #[cfg(any(windows, unix))]
    #[test]
    fn dropped_pages_are_read_again() {
        #[cfg(windows)]
        {
            let span = Page::new(8 * 4096);
            // SAFETY: the span is `len` writable bytes owned by `span`.
            unsafe { std::ptr::write_bytes(span.ptr, 0xAB, span.len) };
            // SAFETY: the span is whole pages of this process's memory.
            unsafe { super::drop_mapped_pages(span.addr(), span.len) }.expect("the pages drop");
            // SAFETY: the span is `len` initialised bytes owned by `span`.
            let bytes = unsafe { std::slice::from_raw_parts(span.ptr, span.len) };
            assert!(bytes.iter().all(|&b| b == 0xAB), "the bytes came back");
        }
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            let p = scratch("drop-mapped");
            std::fs::write(&p, vec![0xCDu8; 8 * 4096]).expect("the file is written");
            let file = std::fs::File::open(&p).expect("the file opens");
            // SAFETY: a read-only shared mapping of the open file over its
            // length; it is unmapped below, after the last use.
            let map = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    8 * 4096,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            assert_ne!(map, libc::MAP_FAILED, "{}", std::io::Error::last_os_error());
            // SAFETY: the whole of a read-only file mapping.
            let dropped = unsafe { super::drop_mapped_pages(map, 8 * 4096) };
            // SAFETY: the mapping above, live until the unmap below.
            let bytes =
                unsafe { std::slice::from_raw_parts(map.cast::<u8>().cast_const(), 8 * 4096) };
            let same = bytes.iter().all(|&b| b == 0xCD);
            // SAFETY: `map` is the mapping above; `bytes` is not used past here.
            unsafe { libc::munmap(map, 8 * 4096) };
            let _ = std::fs::remove_file(&p);
            dropped.expect("the pages drop");
            assert!(same, "the bytes came back");
        }
    }

    /// A path past the classic 260-character limit is renamed and measured:
    /// the wide path takes the verbatim prefix.
    #[cfg(windows)]
    #[test]
    fn a_path_past_the_classic_limit_is_renamed() {
        let mut dir = scratch("long");
        for _ in 0..4 {
            dir.push("a".repeat(80));
        }
        assert!(dir.as_os_str().len() > 260, "the path is past the limit");
        std::fs::create_dir_all(&dir).expect("the directory is made");
        let (from, to) = (dir.join("from"), dir.join("to"));
        std::fs::write(&from, b"a").expect("the file is written");
        let renamed = super::rename_noreplace(&from, &to);
        let free = super::free_bytes(&dir);
        let there = to.exists();
        let _ = std::fs::remove_dir_all(scratch("long"));
        renamed.expect("the rename moves the file");
        free.expect("the filesystem answers");
        assert!(there, "the file is at its new name");
    }

    /// A file's id is the same through its handle and its path, and through a
    /// second name of it; another file has another id.
    #[test]
    fn a_file_has_one_id_through_every_name() {
        let (a, b, link) = (scratch("id-a"), scratch("id-b"), scratch("id-link"));
        std::fs::write(&a, b"a").expect("the file is written");
        std::fs::write(&b, b"b").expect("the file is written");
        let _ = std::fs::remove_file(&link);
        std::fs::hard_link(&a, &link).expect("the link is made");
        let file = std::fs::File::open(&a).expect("the file opens");
        let by_handle = super::file_id(&file).expect("the handle's id reads");
        let by_path = super::path_id(&a).expect("the path's id reads");
        let by_link = super::path_id(&link).expect("the link's id reads");
        let other = super::path_id(&b).expect("the other file's id reads");
        let dir = super::path_id(&std::env::temp_dir()).expect("a directory has an id");
        for p in [&a, &b, &link] {
            let _ = std::fs::remove_file(p);
        }
        assert_eq!(by_handle, by_path);
        assert_eq!(by_path, by_link);
        assert_ne!(by_path, other);
        assert_ne!(by_path, dir);
    }

    /// A directory's entries are written out; a path that is no directory is
    /// refused.
    #[test]
    fn a_directory_is_synced() {
        super::sync_dir(&std::env::temp_dir()).expect("the directory syncs");
        let p = scratch("sync-dir");
        std::fs::write(&p, b"a").expect("the file is written");
        let e = super::sync_dir(&p);
        let _ = std::fs::remove_file(&p);
        e.expect_err("a file is no directory");
    }

    /// A link reads as its target, and a link made over an existing name is
    /// refused.
    #[test]
    fn a_symlink_reads_as_its_target() {
        let (target, link) = (scratch("link-target"), scratch("link"));
        std::fs::write(&target, b"bloomery").expect("the file is written");
        let _ = std::fs::remove_file(&link);
        let made = super::symlink(&target, &link);
        let read = std::fs::read(&link);
        let again = super::symlink(&target, &link);
        let _ = std::fs::remove_file(&link);
        let _ = std::fs::remove_file(&target);
        made.expect("the link is made");
        assert_eq!(read.expect("the link reads"), b"bloomery");
        assert!(
            matches!(&again, Err(OsError::Io(e)) if e.kind() == std::io::ErrorKind::AlreadyExists),
            "{again:?}"
        );
    }

    /// A file sized far past the drive's free space is made, and a byte inside
    /// the hole and the last byte read as zero.
    #[test]
    fn a_file_far_past_the_free_space_is_a_hole() {
        let path = scratch("sparse");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .expect("the file is made");
        let len = 1u64 << 42;
        let sized = super::set_len_sparse(&file, len);
        let mut byte = [1u8; 1];
        let middle = super::FileExt::read_exact_at(&file, &mut byte, len / 2).map(|()| byte[0]);
        let last = super::FileExt::read_exact_at(&file, &mut byte, len - 1).map(|()| byte[0]);
        let size = file.metadata().map(|m| m.len());
        drop(file);
        let _ = std::fs::remove_file(&path);
        sized.expect("the file is sized");
        assert_eq!(size.expect("the file has a size"), len);
        assert_eq!(middle.expect("the hole reads"), 0);
        assert_eq!(last.expect("the last byte reads"), 0);
    }

    /// A link to a directory and a link to a file are each removed as the link,
    /// and what they name stays.
    #[test]
    fn a_symlink_is_removed_and_its_target_stays() {
        let (dir, file) = (scratch("rmlink-dir"), scratch("rmlink-file"));
        let (dir_link, file_link) = (scratch("rmlink-dirlink"), scratch("rmlink-filelink"));
        std::fs::create_dir_all(&dir).expect("the directory is made");
        std::fs::write(&file, b"kept").expect("the file is written");
        let made = (
            super::symlink(&dir, &dir_link),
            super::symlink(&file, &file_link),
        );
        let listed = std::fs::read_dir(&dir_link).map(|d| d.count());
        let removed = (
            super::remove_symlink(&dir_link),
            super::remove_symlink(&file_link),
        );
        let stays = (dir.is_dir(), std::fs::read(&file));
        let gone = (
            dir_link.symlink_metadata().is_err(),
            file_link.symlink_metadata().is_err(),
        );
        let _ = std::fs::remove_dir(&dir);
        let _ = std::fs::remove_file(&file);
        made.0.expect("the directory link is made");
        made.1.expect("the file link is made");
        assert_eq!(listed.expect("the directory link lists"), 0);
        removed.0.expect("the directory link is removed");
        removed.1.expect("the file link is removed");
        assert_eq!(gone, (true, true));
        assert!(stays.0, "the directory stays");
        assert_eq!(stays.1.expect("the file stays"), b"kept");
    }

    /// A mapped file's pages take the advice the platform has for them and
    /// still read the file's bytes; the platform with no advice for a read
    /// pattern refuses it by name.
    #[test]
    fn mapped_pages_take_advice() {
        use super::Advice;
        let p = scratch("advise-mapped");
        std::fs::write(&p, vec![0x5Au8; 4 * 4096]).expect("the file is written");
        let file = std::fs::File::open(&p).expect("the file opens");
        #[cfg(unix)]
        let (map, len) = {
            use std::os::fd::AsRawFd;
            // SAFETY: a read-only shared mapping of the open file over its
            // length; it is unmapped below, after the last use.
            let map = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    4 * 4096,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            assert_ne!(map, libc::MAP_FAILED, "{}", std::io::Error::last_os_error());
            (map, 4 * 4096)
        };
        // An owned span of pages stands for a mapping on Windows: its advice
        // takes the pages off the working set and never zeroes them.
        #[cfg(windows)]
        let page = Page::new(4 * 4096);
        #[cfg(windows)]
        let (map, len) = (page.addr(), page.len);
        let took = |advice| {
            // SAFETY: the whole of a read-only mapping (an owned page-aligned
            // span on Windows, whose advice does not zero it), live here.
            unsafe { super::advise_mapped(map, len, advice) }
        };
        for advice in [Advice::WillNeed, Advice::DontNeed] {
            took(advice).unwrap_or_else(|e| panic!("{advice:?}: {e}"));
        }
        for advice in [Advice::Random, Advice::Normal] {
            #[cfg(unix)]
            took(advice).unwrap_or_else(|e| panic!("{advice:?}: {e}"));
            #[cfg(windows)]
            assert!(
                matches!(took(advice), Err(OsError::Unsupported { .. })),
                "{advice:?}"
            );
        }
        #[cfg(unix)]
        {
            // SAFETY: the mapping above, live until the unmap below.
            let bytes = unsafe { std::slice::from_raw_parts(map.cast::<u8>().cast_const(), len) };
            assert!(
                bytes.iter().all(|&b| b == 0x5A),
                "the file's bytes read again"
            );
            // SAFETY: `map` and `len` are the mapping above; `bytes` is not used past here.
            unsafe { libc::munmap(map, len) };
        }
        drop(file);
        let _ = std::fs::remove_file(&p);
    }

    /// A positional read into memory nothing has written places the file's
    /// bytes there, stops short at the end of the file and reads 0 past it.
    #[test]
    fn a_read_into_unwritten_memory_places_the_files_bytes() {
        let p = scratch("read-uninit");
        std::fs::write(&p, b"0123456789").expect("the file is written");
        let file = std::fs::File::open(&p).expect("the file opens");
        let mut dst = [std::mem::MaybeUninit::<u8>::uninit(); 8];
        let got = super::read_at_uninit(&file, &mut dst, 4).expect("the read is taken");
        // SAFETY: the call wrote `got` bytes at the front of `dst`.
        let head: Vec<u8> = dst[..got]
            .iter()
            .map(|b| unsafe { b.assume_init() })
            .collect();
        let past = super::read_at_uninit(&file, &mut dst, 10).expect("the read past the end");
        let _ = std::fs::remove_file(&p);
        assert_eq!(head, b"456789");
        assert_eq!(past, 0);
    }

    /// The fault counts of a process do not go back; the platform that keeps
    /// no major and minor split refuses by name.
    #[test]
    fn the_fault_counts_are_counted() {
        use super::FaultScope;
        #[cfg(unix)]
        {
            let before = super::fault_counts(FaultScope::Process).expect("the counts read");
            let after = super::fault_counts(FaultScope::Process).expect("the counts read");
            assert!(after.major >= before.major && after.minor >= before.minor);
        }
        #[cfg(windows)]
        assert!(matches!(
            super::fault_counts(FaultScope::Process),
            Err(OsError::Unsupported { .. })
        ));
    }

    /// A library the platform always has loads, gives the address of a symbol
    /// it exports, and a symbol or a library that is not there is refused.
    #[test]
    fn a_library_gives_its_symbols_and_refuses_what_is_absent() {
        use std::ffi::CStr;
        #[cfg(target_os = "linux")]
        let (lib, sym): (&CStr, &CStr) = (c"libc.so.6", c"getpid");
        #[cfg(target_os = "macos")]
        let (lib, sym): (&CStr, &CStr) = (c"libSystem.B.dylib", c"getpid");
        #[cfg(windows)]
        let (lib, sym): (&CStr, &CStr) = (c"kernel32.dll", c"GetCurrentProcessId");
        // SAFETY: a system library every process of the platform already maps.
        let library = unsafe { super::Library::open(lib) }.expect("the system library loads");
        let at = library.symbol(sym).expect("the symbol is exported");
        assert!(!at.is_null());
        assert!(library.symbol(c"bloomery_no_such_symbol").is_err());
        // SAFETY: the load of a name no library has fails before it runs anything.
        assert!(unsafe { super::Library::open(c"bloomery-no-such-library.so.9") }.is_err());
    }
}
