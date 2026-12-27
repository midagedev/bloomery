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

mod clock;
#[cfg(windows)]
pub mod console;
mod drive;
#[cfg(test)]
mod fresh;
mod home;
mod names;
mod net;
mod process;
#[cfg(windows)]
pub mod pty;
mod random;
mod stop;
mod tty;

pub use clock::{LocalTime, local_time};
pub use drive::{Drive, SeekingDisk};
pub use home::{HOME_VAR, home_dir};
pub use names::thread_names;
pub use net::{Peer, peer, reset_on_close, try_clone};
pub use process::{output, own_group, spawn};
pub use random::random_bytes;
#[cfg(unix)]
pub use stop::handle_signal;
pub use stop::{
    SecondStop, StopCause, at_exit, block_stop_signals, commit_stop_exit, exit_now, on_stop,
    request_stop,
};
pub use tty::{Terminal, take_escape_sequences, terminal_size};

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

/// The existing file `path` opened for writes that bypass the page cache.
///
/// Linux: the `O_DIRECT` flag. macOS: the file is opened and its cache turned
/// off with `F_NOCACHE`. Windows: `FILE_FLAG_NO_BUFFERING`. The caller owes
/// the alignment [`open_direct`] names, for every write.
#[cfg(target_os = "linux")]
pub fn open_direct_write(path: &Path) -> Result<File, OsError> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .write(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .map_err(OsError::Io)
}

/// The existing file `path` opened for writes that bypass the page cache.
///
/// Linux: the `O_DIRECT` flag. macOS: the file is opened and its cache turned
/// off with `F_NOCACHE`. Windows: `FILE_FLAG_NO_BUFFERING`. The caller owes
/// the alignment [`open_direct`] names, for every write.
#[cfg(target_os = "macos")]
pub fn open_direct_write(path: &Path) -> Result<File, OsError> {
    use std::os::fd::AsRawFd;
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(OsError::Io)?;
    // SAFETY: the descriptor is this file's own and lives across the call.
    let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
    if rc != 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    Ok(file)
}

/// The existing file `path` opened for writes that bypass the page cache.
///
/// Linux: the `O_DIRECT` flag. macOS: the file is opened and its cache turned
/// off with `F_NOCACHE`. Windows: `FILE_FLAG_NO_BUFFERING`. The caller owes
/// the alignment [`open_direct`] names, for every write.
#[cfg(windows)]
pub fn open_direct_write(path: &Path) -> Result<File, OsError> {
    use std::os::windows::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .write(true)
        .custom_flags(windows_sys::Win32::Storage::FileSystem::FILE_FLAG_NO_BUFFERING)
        .open(path)
        .map_err(OsError::Io)
}

/// `path` opened for reads and writes as a file of its owner's alone, a
/// symbolic link at `path` refused rather than followed; `create` makes a new
/// file and is refused when one exists.
///
/// Linux and macOS: mode 0600 and `O_NOFOLLOW`. Windows: the new file takes
/// the access list its folder passes down, and the open does not follow a
/// link (`FILE_FLAG_OPEN_REPARSE_POINT`), so a link it meets is refused by
/// name.
#[cfg(unix)]
pub fn open_private(path: &Path, create: bool) -> Result<File, OsError> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(create)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .map_err(OsError::Io)
}

/// `path` opened for reads and writes as a file of its owner's alone, a
/// symbolic link at `path` refused rather than followed; `create` makes a new
/// file and is refused when one exists.
///
/// Linux and macOS: mode 0600 and `O_NOFOLLOW`. Windows: the new file takes
/// the access list its folder passes down, and the open does not follow a
/// link (`FILE_FLAG_OPEN_REPARSE_POINT`), so a link it meets is refused by
/// name.
#[cfg(windows)]
pub fn open_private(path: &Path, create: bool) -> Result<File, OsError> {
    use std::os::windows::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(create)
        .custom_flags(windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .map_err(OsError::Io)?;
    if file
        .metadata()
        .map_err(OsError::Io)?
        .file_type()
        .is_symlink()
    {
        return Err(OsError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{} is a symbolic link", path.display()),
        )));
    }
    Ok(file)
}

/// Why [`open_regular`] refused a path: a link, a file that is no regular
/// file, or a call the system refused.
#[derive(Debug)]
pub enum OpenRefused {
    /// A symbolic link stands at `path`; it was not followed.
    Symlink,
    /// What the open reached is no regular file (a folder, a pipe, a socket,
    /// a device).
    NotRegular,
    /// The system refused the call (no such file, no permission).
    Failed(OsError),
}

impl std::fmt::Display for OpenRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Symlink => f.write_str("is a symbolic link, which is not followed"),
            Self::NotRegular => f.write_str("is not a regular file"),
            Self::Failed(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for OpenRefused {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Failed(e) => Some(e),
            Self::Symlink | Self::NotRegular => None,
        }
    }
}

/// `path` opened for reads as a regular file that no link was followed to:
/// the check is made on the open handle, so a name swapped for a link or a
/// pipe between a look at the path and the open cannot get through.
///
/// Linux and macOS: `O_NOFOLLOW | O_NONBLOCK` (a pipe opens at once instead
/// of waiting for a writer), then `fstat` on the handle, a regular file
/// only, then `O_NONBLOCK` is cleared. Windows: see the Windows body.
///
/// # Errors
/// [`OpenRefused::Symlink`], [`OpenRefused::NotRegular`] and
/// [`OpenRefused::Failed`].
#[cfg(unix)]
pub fn open_regular(path: &Path) -> Result<File, OpenRefused> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;
    let failed = |e: std::io::Error| OpenRefused::Failed(OsError::Io(e));
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .map_err(|e| {
            if e.raw_os_error() == Some(libc::ELOOP) {
                OpenRefused::Symlink
            } else {
                failed(e)
            }
        })?;
    if !file.metadata().map_err(failed)?.is_file() {
        return Err(OpenRefused::NotRegular);
    }
    let fd = file.as_raw_fd();
    // SAFETY: `fd` is the descriptor of `file`, which lives across both calls.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(failed(std::io::Error::last_os_error()));
    }
    // SAFETY: as above; the new flags are the old ones less `O_NONBLOCK`.
    if unsafe { libc::fcntl(fd, libc::F_SETFL, flags & !libc::O_NONBLOCK) } < 0 {
        return Err(failed(std::io::Error::last_os_error()));
    }
    Ok(file)
}

/// `path` opened for reads as a regular file that no link was followed to:
/// the check is made on the open handle, so a name swapped for a link or a
/// pipe between a look at the path and the open cannot get through.
///
/// Windows: the open carries `FILE_FLAG_OPEN_REPARSE_POINT` (a reparse point
/// is opened as itself, not followed) and `FILE_FLAG_BACKUP_SEMANTICS` (the
/// flag without which `CreateFileW` refuses to open a directory at all, with
/// access denied; with it a directory opens, and the handle says what it is,
/// so a folder is [`OpenRefused::NotRegular`] and not `Failed(PermissionDenied)`).
/// What the handle is is then read from the handle: a reparse point that is a
/// name surrogate (a symbolic link or a junction, the tags std calls symlinks)
/// is [`OpenRefused::Symlink`], a directory [`OpenRefused::NotRegular`], and a
/// handle `GetFileType` does not call a disk file (a device, a pipe) is
/// [`OpenRefused::NotRegular`]. A reparse point of another tag (a OneDrive
/// placeholder, a deduplicated or compressed file) is no name surrogate and is
/// opened as the file it stands for, not followed anywhere: it is classified a
/// regular file, and what its bytes are is its filter driver's: a reader that
/// checks what it reads (the cache file's checksums) refuses a stub by name.
/// The share mode is std's default, read, write and delete, so a writer that
/// replaces the file by a rename is not held up by this handle; whether
/// `MoveFileExW` replaces a file that is open here is the system's answer, not
/// this function's.
///
/// Nothing has run this body: it is checked by `cargo check --target
/// x86_64-pc-windows-msvc` only, and its tests are Windows-only.
///
/// # Errors
/// [`OpenRefused::Symlink`], [`OpenRefused::NotRegular`] and
/// [`OpenRefused::Failed`].
#[cfg(windows)]
pub fn open_regular(path: &Path) -> Result<File, OpenRefused> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_TYPE_DISK, GetFileType,
    };
    let failed = |e: std::io::Error| OpenRefused::Failed(OsError::Io(e));
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .map_err(failed)?;
    let meta = file.metadata().map_err(failed)?;
    if meta.file_type().is_symlink() {
        return Err(OpenRefused::Symlink);
    }
    if !meta.is_file() {
        return Err(OpenRefused::NotRegular);
    }
    // SAFETY: the handle is `file`'s own, open for the length of the call.
    if unsafe { GetFileType(file.as_raw_handle()) } != FILE_TYPE_DISK {
        return Err(OpenRefused::NotRegular);
    }
    Ok(file)
}

/// The directory whose files are host memory that processes of this machine
/// map shared, with no drive behind them.
///
/// Linux: `/dev/shm`. macOS names its shared memory through `shm_open` and
/// Windows through named file mappings, neither a directory of files, so
/// both are refused by name.
#[cfg(target_os = "linux")]
pub fn shared_memory_dir() -> Result<&'static Path, OsError> {
    Ok(Path::new("/dev/shm"))
}

/// The directory whose files are host memory that processes of this machine
/// map shared, with no drive behind them.
///
/// Linux: `/dev/shm`. macOS names its shared memory through `shm_open` and
/// Windows through named file mappings, neither a directory of files, so
/// both are refused by name.
#[cfg(any(target_os = "macos", windows))]
pub fn shared_memory_dir() -> Result<&'static Path, OsError> {
    Err(OsError::Unsupported {
        call: "a directory of shared-memory files (/dev/shm)",
    })
}

/// Rename `from` to `to`, refused when `to` exists.
///
/// Linux: `renameat2` with `RENAME_NOREPLACE`. macOS: `renamex_np` with
/// `RENAME_EXCL`. Windows: `MoveFileExW` without `MOVEFILE_REPLACE_EXISTING`,
/// which refuses an existing target with `ERROR_ALREADY_EXISTS`, and with
/// `MOVEFILE_WRITE_THROUGH`, so the call returns once the new name is on the
/// drive. On Linux and macOS the new name reaches the drive with the
/// directory's [`sync_dir`].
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
/// which refuses an existing target with `ERROR_ALREADY_EXISTS`, and with
/// `MOVEFILE_WRITE_THROUGH`, so the call returns once the new name is on the
/// drive. On Linux and macOS the new name reaches the drive with the
/// directory's [`sync_dir`].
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
/// which refuses an existing target with `ERROR_ALREADY_EXISTS`, and with
/// `MOVEFILE_WRITE_THROUGH`, so the call returns once the new name is on the
/// drive. On Linux and macOS the new name reaches the drive with the
/// directory's [`sync_dir`].
#[cfg(windows)]
pub fn rename_noreplace(from: &Path, to: &Path) -> Result<(), OsError> {
    use windows_sys::Win32::Storage::FileSystem::{MOVEFILE_WRITE_THROUGH, MoveFileExW};
    let (a, b) = (win::wide_path(from)?, win::wide_path(to)?);
    // SAFETY: both are NUL-terminated wide strings that live across the call.
    if unsafe { MoveFileExW(a.as_ptr(), b.as_ptr(), MOVEFILE_WRITE_THROUGH) } == 0 {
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

/// Read the bytes of `file` at `offset` into `buf` if the page cache holds all
/// of them; whether it did. `false` leaves `buf` in part written, and no read
/// of the device was started.
///
/// Linux: `preadv2(RWF_NOWAIT)`; a kernel or a file system without it answers
/// `false`.
#[cfg(target_os = "linux")]
pub fn read_cached_at(file: &File, buf: &mut [u8], offset: u64) -> Result<bool, OsError> {
    use std::os::fd::AsRawFd;
    let (fd, at) = (file.as_raw_fd(), off(offset)?);
    let iov = libc::iovec {
        iov_base: buf.as_mut_ptr().cast(),
        iov_len: buf.len(),
    };
    loop {
        // SAFETY: the one iovec is `buf`, which this call borrows mutably, and
        // the call writes at most its length into it.
        let n = unsafe { libc::preadv2(fd, &raw const iov, 1, at, libc::RWF_NOWAIT) };
        if let Ok(n) = usize::try_from(n) {
            return Ok(n == buf.len());
        }
        let e = std::io::Error::last_os_error();
        match e.raw_os_error() {
            Some(libc::EINTR) => {}
            Some(libc::EAGAIN | libc::EOPNOTSUPP | libc::ENOSYS) => return Ok(false),
            _ => return Err(OsError::Io(e)),
        }
    }
}

/// Read the bytes of `file` at `offset` into `buf` if the page cache holds all
/// of them; whether it did. `false` leaves `buf` in part written, and no read
/// of the device was started.
///
/// macOS and Windows: the platform has no such read, so it answers `false`.
#[cfg(any(target_os = "macos", windows))]
pub fn read_cached_at(_file: &File, _buf: &mut [u8], _offset: u64) -> Result<bool, OsError> {
    Ok(false)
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
    let mut info = SYSTEM_INFO::default();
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
    let mut status = MEMORYSTATUSEX {
        dwLength: u32::try_from(size_of::<MEMORYSTATUSEX>())
            .expect("a MEMORYSTATUSEX is smaller than a u32 holds"),
        ..Default::default()
    };
    // SAFETY: `status` is a live `MEMORYSTATUSEX` whose `dwLength` is set.
    if unsafe { GlobalMemoryStatusEx(&raw mut status) } == 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    Ok(HostMemory {
        total_bytes: status.ullTotalPhys,
        available_bytes: status.ullAvailPhys,
    })
}

/// The memory limit of the job object this process runs in, and the
/// committed bytes charged against it. A job limit counts committed memory
/// only: the pages of a file mapping are not charged to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobMemory {
    /// The limit's bytes.
    pub limit: u64,
    /// The committed bytes charged against it.
    pub committed: u64,
    /// Whether the limit is the whole job's (`JobMemoryLimit`, charged with
    /// every process of the job) or each process's own (`ProcessMemoryLimit`,
    /// charged with this process's private bytes).
    pub whole_job: bool,
}

impl JobMemory {
    /// The bytes left under the limit; a charge over it leaves none.
    pub fn room(&self) -> u64 {
        self.limit.saturating_sub(self.committed)
    }
}

/// Of the job's two memory limits, the one that leaves the less room: `job`
/// is the job-wide limit and the job's committed bytes, `process` the
/// per-process limit and this process's private bytes, each `None` where
/// the job does not set it; a tie names the job-wide one.
#[cfg(any(windows, test))]
fn binding_job_limit(job: Option<(u64, u64)>, process: Option<(u64, u64)>) -> Option<JobMemory> {
    let job = job.map(|(limit, committed)| JobMemory {
        limit,
        committed,
        whole_job: true,
    });
    let process = process.map(|(limit, committed)| JobMemory {
        limit,
        committed,
        whole_job: false,
    });
    match (job, process) {
        (Some(j), Some(p)) => Some(if p.room() < j.room() { p } else { j }),
        (j, p) => j.or(p),
    }
}

/// The memory limit of the job object this process runs in
/// ([`JobMemory`]): `Ok(None)` when the process runs in no job, or in one
/// that sets no memory limit; where the job sets both its own limit and a
/// per-process one, the one that leaves the less room.
///
/// Windows: `IsProcessInJob`, then `QueryInformationJobObject`'s extended
/// limits, the job's committed bytes from its limit-violation record, and
/// this process's private bytes from `GetProcessMemoryInfo`. Linux and macOS
/// have no job objects (a Linux limit is a cgroup's) and refuse by name.
#[cfg(unix)]
pub fn job_memory() -> Result<Option<JobMemory>, OsError> {
    Err(OsError::Unsupported {
        call: "QueryInformationJobObject",
    })
}

/// The memory limit of the job object this process runs in
/// ([`JobMemory`]): `Ok(None)` when the process runs in no job, or in one
/// that sets no memory limit; where the job sets both its own limit and a
/// per-process one, the one that leaves the less room.
///
/// Windows: `IsProcessInJob`, then `QueryInformationJobObject`'s extended
/// limits, the job's committed bytes from its limit-violation record, and
/// this process's private bytes from `GetProcessMemoryInfo`. Linux and macOS
/// have no job objects (a Linux limit is a cgroup's) and refuse by name.
#[cfg(windows)]
pub fn job_memory() -> Result<Option<JobMemory>, OsError> {
    use windows_sys::Win32::System::JobObjects::{
        IsProcessInJob, JOB_OBJECT_LIMIT_JOB_MEMORY, JOB_OBJECT_LIMIT_PROCESS_MEMORY,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOBOBJECT_LIMIT_VIOLATION_INFORMATION,
        JobObjectExtendedLimitInformation, JobObjectLimitViolationInformation,
        QueryInformationJobObject,
    };
    use windows_sys::Win32::System::ProcessStatus::{
        GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let refused = |call| refused_by(call, std::io::Error::last_os_error());
    let mut in_job = 0;
    let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    let mut violation = JOBOBJECT_LIMIT_VIOLATION_INFORMATION::default();
    let mut counters = PROCESS_MEMORY_COUNTERS_EX {
        cb: u32::try_from(size_of::<PROCESS_MEMORY_COUNTERS_EX>()).expect("fits u32"),
        ..Default::default()
    };
    let size = |bytes: usize| u32::try_from(bytes).expect("a job record fits u32");
    // SAFETY: the pseudo handle of this process is always valid; a null job
    // handle names the job this process runs in; every output is a live value
    // of the type and size each call is told.
    unsafe {
        if IsProcessInJob(GetCurrentProcess(), std::ptr::null_mut(), &raw mut in_job) == 0 {
            return Err(refused("IsProcessInJob"));
        }
        if in_job == 0 {
            return Ok(None);
        }
        let query = |class, out: *mut std::ffi::c_void, bytes| {
            QueryInformationJobObject(
                std::ptr::null_mut(),
                class,
                out,
                bytes,
                std::ptr::null_mut(),
            ) != 0
        };
        if !query(
            JobObjectExtendedLimitInformation,
            (&raw mut limits).cast(),
            size(size_of_val(&limits)),
        ) || !query(
            JobObjectLimitViolationInformation,
            (&raw mut violation).cast(),
            size(size_of_val(&violation)),
        ) {
            return Err(refused("QueryInformationJobObject"));
        }
        if GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut counters).cast(), counters.cb) == 0 {
            return Err(refused("GetProcessMemoryInfo"));
        }
    }
    let flags = limits.BasicLimitInformation.LimitFlags;
    let job = (flags & JOB_OBJECT_LIMIT_JOB_MEMORY != 0)
        .then_some((limits.JobMemoryLimit as u64, violation.JobMemory));
    let process = (flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY != 0).then_some((
        limits.ProcessMemoryLimit as u64,
        counters.PrivateUsage as u64,
    ));
    Ok(binding_job_limit(job, process))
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
    let size = u32::try_from(size_of::<PROCESS_MEMORY_COUNTERS>())
        .expect("a PROCESS_MEMORY_COUNTERS is smaller than a u32 holds");
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size,
        ..Default::default()
    };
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

/// This process's resident pages that are off the host's available memory,
/// in bytes: what a card's context and its pinned staging take from the room
/// [`host_memory`] reads.
///
/// Linux: `/proc/self/status`'s `RssAnon` and `RssShmem` (its file pages stay
/// available as page cache). Windows: `GetProcessMemoryInfo`'s
/// `WorkingSetSize` (a working set's pages, its image pages among them, are
/// on no available list). macOS: refused by name.
#[cfg(target_os = "linux")]
pub fn held_pages_bytes() -> Result<u64, OsError> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let field = |key: &str| -> Result<u64, OsError> {
        let kib = status
            .lines()
            .find_map(|l| l.strip_prefix(key)?.strip_prefix(':'))
            .and_then(|v| v.trim().strip_suffix(" kB")?.parse::<u64>().ok())
            .ok_or_else(|| {
                OsError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("/proc/self/status has no {key} line in kB"),
                ))
            })?;
        Ok(kib << 10)
    };
    Ok(field("RssAnon")? + field("RssShmem")?)
}

/// This process's resident pages that are off the host's available memory,
/// in bytes: what a card's context and its pinned staging take from the room
/// [`host_memory`] reads.
///
/// Linux: `/proc/self/status`'s `RssAnon` and `RssShmem` (its file pages stay
/// available as page cache). Windows: `GetProcessMemoryInfo`'s
/// `WorkingSetSize` (a working set's pages, its image pages among them, are
/// on no available list). macOS: refused by name.
#[cfg(windows)]
pub fn held_pages_bytes() -> Result<u64, OsError> {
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
    Ok(counters.WorkingSetSize as u64)
}

/// This process's resident pages that are off the host's available memory,
/// in bytes: what a card's context and its pinned staging take from the room
/// [`host_memory`] reads.
///
/// Linux: `/proc/self/status`'s `RssAnon` and `RssShmem` (its file pages stay
/// available as page cache). Windows: `GetProcessMemoryInfo`'s
/// `WorkingSetSize` (a working set's pages, its image pages among them, are
/// on no available list). macOS: refused by name.
#[cfg(target_os = "macos")]
pub fn held_pages_bytes() -> Result<u64, OsError> {
    Err(OsError::Unsupported {
        call: "the process's anonymous resident pages",
    })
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

/// The CPU time the calling thread has run for: the wall time a copy took past it, the thread slept,
/// which for a copy out of a file's mapping is the wait for pages the page cache did not hold.
/// `None` where the platform's clock is not read (Windows).
#[cfg(unix)]
#[must_use]
pub fn thread_cpu() -> Option<std::time::Duration> {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: the call writes the one timespec it is handed.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut t) };
    let (s, ns) = (
        u64::try_from(t.tv_sec).ok()?,
        u32::try_from(t.tv_nsec).ok()?,
    );
    (rc == 0).then(|| std::time::Duration::new(s, ns))
}

/// See the Unix one: not read here.
#[cfg(windows)]
#[must_use]
pub fn thread_cpu() -> Option<std::time::Duration> {
    None
}

/// What [`advise_absent`] did over a span: the bytes of the whole pages it queued for reading, and
/// those of the whole pages the page cache already held, which it left alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Absent {
    pub queued: u64,
    pub resident: u64,
}

/// The pages one `mincore` call of [`advise_absent`] covers: 2 MiB of base pages, a stack vector.
#[cfg(unix)]
const ABSENT_CHUNK: usize = 512;

/// Queue for reading the pages of `span` the page cache does not hold, and only those: `mincore`
/// over the span's whole pages, [`ABSENT_CHUNK`] pages a call, then [`advise_willneed`]'s queueing
/// over each run of absent pages. A span the cache holds whole costs the `mincore` calls alone (a
/// page-table walk), where the advice over it would look each page up in the cache. A page being
/// read in is not yet resident, so its run is queued again, which the kernel skips. A refusal names
/// the call; the runs before it stay queued.
#[cfg(unix)]
pub fn advise_absent(span: &[u8]) -> Result<Absent, OsError> {
    let mut out = Absent::default();
    if span.is_empty() {
        return Ok(out);
    }
    let page = usize::try_from(page_bytes()?).map_err(|_| {
        OsError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "the base page does not fit usize",
        ))
    })?;
    let head = span.as_ptr().addr() % page;
    let start = span.as_ptr().wrapping_sub(head);
    let pages = (head + span.len()).div_ceil(page);
    let queue = |from: usize, to: usize, out: &mut Absent| -> Result<(), OsError> {
        let len = (to - from) * page;
        queue_willneed(span, start.wrapping_add(from * page), len)?;
        out.queued += len as u64;
        Ok(())
    };
    let mut vec = [0u8; ABSENT_CHUNK];
    let mut run: Option<usize> = None;
    let mut at = 0;
    while at < pages {
        let n = (pages - at).min(ABSENT_CHUNK);
        // SAFETY: every page of the span's page-rounded range holds a byte of `span`, a live
        // borrow, so the range lies in live mappings; `vec` holds a byte for each of its `n`
        // pages, and mincore writes only `vec`.
        unsafe {
            mincore(
                start.wrapping_add(at * page).cast_mut().cast(),
                n * page,
                &mut vec[..n],
            )
        }
        .map_err(|e| {
            OsError::Io(std::io::Error::other(format!(
                "mincore of {} bytes at {:#x} (the span: {} bytes at {:#x}): {e}",
                n * page,
                start.addr() + at * page,
                span.len(),
                span.as_ptr().addr()
            )))
        })?;
        for (k, b) in vec[..n].iter().enumerate() {
            if b & 1 == 1 {
                out.resident += page as u64;
                if let Some(from) = run.take() {
                    queue(from, at + k, &mut out)?;
                }
            } else if run.is_none() {
                run = Some(at + k);
            }
        }
        at += n;
    }
    if let Some(from) = run {
        queue(from, pages, &mut out)?;
    }
    Ok(out)
}

/// Whether Linux answers `mincore` over a mapping of a file from what the page cache holds, for
/// a process that is the file's owner (`owner`), holds `CAP_FOWNER` (`fowner`) or may open the
/// file for writing (`may_write`); a process that is none of the three is told every page is
/// resident. The kernel's rule (torvalds/linux master, fetched 2026-12-05, `mm/mincore.c:229`:
/// `return file_owner_or_capable(vma->vm_file) || file_permission(vma->vm_file, MAY_WRITE) == 0;`,
/// and its refusal at 254-257: `memset(vec, 1, pages)`), kept as one function so a test can hold
/// it; the live check is the test `mincore_lies_to_a_process_the_rule_leaves_out`.
#[cfg(target_os = "linux")]
#[must_use]
pub fn mincore_answers(owner: bool, fowner: bool, may_write: bool) -> bool {
    owner || fowner || may_write
}

/// Whether `mincore` over a mapping of the file at `path` tells this process the truth
/// ([`mincore_answers`]): the file's owner is the effective user, the effective capabilities hold
/// `CAP_FOWNER` (`/proc/self/status`), or `faccessat(W_OK, AT_EACCESS)` says the file may be
/// written. A process the rule leaves out (a model directory owned by root, a read-only container
/// volume of another user's files) reads every page as resident, so [`advise_absent`] over its
/// mappings finds nothing to queue and says nothing. A refusal to read the file's owner or the
/// capabilities is the caller's, by name. Other platforms answer for any mapping: `true`.
#[cfg(target_os = "linux")]
pub fn mincore_truthful(path: &Path) -> Result<bool, OsError> {
    use std::os::unix::fs::MetadataExt;
    let uid = std::fs::metadata(path)
        .map_err(|e| {
            OsError::Io(std::io::Error::new(
                e.kind(),
                format!("the owner of {}: {e}", path.display()),
            ))
        })?
        .uid();
    // SAFETY: geteuid reads this process's effective user id.
    let owner = uid == unsafe { libc::geteuid() };
    let c = c_path(path)?;
    // SAFETY: `c` is a NUL-terminated path that outlives the call; faccessat writes nothing.
    let may_write =
        unsafe { libc::faccessat(libc::AT_FDCWD, c.as_ptr(), libc::W_OK, libc::AT_EACCESS) } == 0;
    let status = std::fs::read_to_string("/proc/self/status").map_err(|e| {
        OsError::Io(std::io::Error::new(
            e.kind(),
            format!("the capabilities in /proc/self/status: {e}"),
        ))
    })?;
    Ok(mincore_answers(owner, cap_eff_has(&status, 3), may_write))
}

/// Whether the `CapEff` line of a `/proc/<pid>/status` text holds capability number `cap` (3 is
/// `CAP_FOWNER`); a text with no such line holds none.
#[cfg(target_os = "linux")]
fn cap_eff_has(status: &str, cap: u32) -> bool {
    status
        .lines()
        .find_map(|l| l.strip_prefix("CapEff:"))
        .and_then(|hex| u64::from_str_radix(hex.trim(), 16).ok())
        .is_some_and(|set| (set >> cap) & 1 == 1)
}

/// Whether `mincore` over a mapping of the file at `path` tells this process the truth: every
/// other platform answers for any mapping.
#[cfg(not(target_os = "linux"))]
pub fn mincore_truthful(_path: &Path) -> Result<bool, OsError> {
    Ok(true)
}

/// Queue for reading the pages of `span` the page cache does not hold: Windows has no answer for
/// the cache of a mapping this process has not touched (its `mincore` reads the working set), so
/// the whole pages are queued ([`advise_willneed`]), which the system skips where it holds them.
#[cfg(windows)]
pub fn advise_absent(span: &[u8]) -> Result<Absent, OsError> {
    Ok(Absent {
        queued: advise_willneed(span)?,
        resident: 0,
    })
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
/// that this process has not touched reads as absent; an address that is not
/// on a page boundary is refused (`InvalidInput`), as Linux refuses it.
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
/// that this process has not touched reads as absent; an address that is not
/// on a page boundary is refused (`InvalidInput`), as Linux refuses it.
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
    let page = usize::try_from(page_bytes()?).expect("a base page fits usize");
    let pages = len.div_ceil(page);
    if !addr.addr().is_multiple_of(page) || vec.len() < pages {
        return Err(OsError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "the {pages} pages at {:#x} need a page-aligned address and {pages} bytes of \
                 vector, not {}",
                addr.addr(),
                vec.len()
            ),
        )));
    }
    let mut out = vec.iter_mut();
    win::page_flags(addr, len, |_, flags| {
        if let Some(byte) = out.next() {
            *byte = u8::from(flags & 1 == 1);
        }
    })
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
        Err(refused_by(advice.call(), std::io::Error::last_os_error()))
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
    // SAFETY: the caller's contract above: the span is live mapped memory,
    // which the queueing only names, and the drop gets the range its own
    // contract asks for.
    unsafe {
        match advice {
            Advice::WillNeed => {
                let span = std::slice::from_raw_parts(addr.cast::<u8>().cast_const(), len);
                queue_willneed(span, span.as_ptr(), len)
            }
            Advice::DontNeed => drop_mapped_pages(addr, len),
            Advice::Random | Advice::Normal => Err(OsError::Unsupported {
                call: advice.call(),
            }),
        }
    }
}

/// The most bytes one [`read_at_uninit`] places: Linux's own cap on one
/// `pread`, a whole number of 4096-byte sectors, so a handle that reads only
/// whole sectors takes it, and under the `i32` a macOS read refuses past.
pub const MAX_READ: usize = 0x7fff_f000;

/// Read the bytes of `file` at `offset` into `dst` once, as `pread` does: the
/// bytes placed, fewer than asked at the end of the file or past
/// [`MAX_READ`], 0 past the end. The buffer is written as it stands, so
/// memory never written is read into in place.
///
/// Windows: `ReadFile` with the offset in its overlapped block, whose event
/// is the calling thread's own, and the call waits for the read to end
/// (`GetOverlappedResult`), so a handle opened for overlapped reads, which
/// several threads may read at once, reads as a synchronous one does.
#[cfg(unix)]
pub fn read_at_uninit(
    file: &File,
    dst: &mut [std::mem::MaybeUninit<u8>],
    offset: u64,
) -> std::io::Result<usize> {
    use std::os::fd::AsRawFd;
    let off = libc::off_t::try_from(offset)
        .map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
    let want = dst.len().min(MAX_READ);
    // SAFETY: `dst` is at least `want` bytes this call borrows mutably, and
    // `pread` writes at most that many into it.
    let n = unsafe { libc::pread(file.as_raw_fd(), dst.as_mut_ptr().cast(), want, off) };
    usize::try_from(n).map_err(|_| std::io::Error::last_os_error())
}

/// Read the bytes of `file` at `offset` into `dst` once, as `pread` does: the
/// bytes placed, fewer than asked at the end of the file or past
/// [`MAX_READ`], 0 past the end. The buffer is written as it stands, so
/// memory never written is read into in place.
///
/// Windows: `ReadFile` with the offset in its overlapped block, whose event
/// is the calling thread's own, and the call waits for the read to end
/// (`GetOverlappedResult`), so a handle opened for overlapped reads, which
/// several threads may read at once, reads as a synchronous one does.
#[cfg(windows)]
pub fn read_at_uninit(
    file: &File,
    dst: &mut [std::mem::MaybeUninit<u8>],
    offset: u64,
) -> std::io::Result<usize> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{
        ERROR_HANDLE_EOF, ERROR_INVALID_PARAMETER, ERROR_IO_PENDING,
    };
    use windows_sys::Win32::Storage::FileSystem::ReadFile;
    use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
    let mut overlapped = OVERLAPPED {
        // The low bit keeps the read's end off any completion port the
        // handle belongs to: this call is the one that waits for it.
        hEvent: win::read_event()?.map_addr(|a| a | 1),
        ..Default::default()
    };
    overlapped.Anonymous.Anonymous.Offset = offset as u32;
    overlapped.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
    let want = u32::try_from(dst.len().min(MAX_READ)).expect("MAX_READ fits u32");
    let handle = file.as_raw_handle();
    let mut read = 0u32;
    // SAFETY: the handle is the file's own and lives across the call, and
    // `dst` is at least `want` bytes this call borrows mutably. The read
    // writes `dst` and `overlapped` until it ends, which may be after
    // `ReadFile` returns on an overlapped handle; `GetOverlappedResult` waits
    // for that end, on this thread's own event, before either goes out of
    // scope, and the count comes only from it.
    let ended = unsafe {
        let queued = ReadFile(
            handle,
            dst.as_mut_ptr().cast(),
            want,
            std::ptr::null_mut(),
            &raw mut overlapped,
        ) != 0
            || std::io::Error::last_os_error().raw_os_error()
                == i32::try_from(ERROR_IO_PENDING).ok();
        queued && GetOverlappedResult(handle, &raw const overlapped, &raw mut read, 1) != 0
    };
    if ended {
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

/// `path` opened to be read by several threads at once through the page cache, by [`read_at_uninit`].
///
/// Windows: a handle opened for overlapped I/O, because I/O on a synchronous handle takes the file
/// object's lock, so the reads of any number of threads on one such handle run one at a time. Other
/// platforms: the plain read-only open, whose `pread` is concurrent as it stands. Private: the
/// handle is [`MappedFile`]'s and is read only through [`read_at_uninit`], which waits out each
/// read on the calling thread's own event; no other reader of it is vouched for.
#[cfg(windows)]
fn open_parallel_reads(path: &Path) -> Result<File, OsError> {
    use std::os::windows::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OVERLAPPED)
        .open(path)
        .map_err(OsError::Io)
}

/// `path` opened to be read by several threads at once through the page cache, by [`read_at_uninit`].
///
/// Windows: a handle opened for overlapped I/O, because I/O on a synchronous handle takes the file
/// object's lock, so the reads of any number of threads on one such handle run one at a time. Other
/// platforms: the plain read-only open, whose `pread` is concurrent as it stands. Private: the
/// handle is [`MappedFile`]'s and is read only through [`read_at_uninit`].
#[cfg(not(windows))]
fn open_parallel_reads(path: &Path) -> Result<File, OsError> {
    File::open(path).map_err(OsError::Io)
}

/// A file read-only mapped in memory, with a second way to the same bytes: positioned reads into a
/// buffer of the caller's. Where first touches of the mapping's pages are the slow part of moving a
/// file's bytes somewhere else, a reader of a span of the mapping takes its bytes by
/// [`MappedFile::read_exact_at`] at the span's file offset ([`MappedFile::offset_of`]) and the
/// pages stay untouched.
///
/// The mapping is named by its address range and nothing keeps it alive: this value is for reads
/// made while the mapping it was made over stands.
#[derive(Debug)]
pub struct MappedFile {
    base: usize,
    len: usize,
    file: File,
}

impl MappedFile {
    /// The file at `path` whose whole mapping is `map` (file offset `o` at index `o`), opened for
    /// the reads of several threads: on Windows a handle for overlapped I/O, whose reads are
    /// [`MappedFile::read_exact_at`]'s alone.
    pub fn new(map: &[u8], path: &Path) -> Result<MappedFile, OsError> {
        Ok(MappedFile {
            base: map.as_ptr().addr(),
            len: map.len(),
            file: open_parallel_reads(path)?,
        })
    }

    /// The file offset of `span`, a non-empty sub-slice of the mapping this value was made over;
    /// `None` for an empty span, or one that is not wholly inside it.
    #[must_use]
    pub fn offset_of(&self, span: &[u8]) -> Option<u64> {
        let from = span.as_ptr().addr().checked_sub(self.base)?;
        let end = from.checked_add(span.len())?;
        (!span.is_empty() && end <= self.len)
            .then(|| u64::try_from(from).ok())
            .flatten()
    }

    /// Fill `dst` with the file's bytes from `offset`; a file that ends before `dst` is full is
    /// refused by name, with how far it got.
    pub fn read_exact_at(&self, dst: &mut [u8], offset: u64) -> Result<(), OsError> {
        let want = dst.len();
        // SAFETY: `MaybeUninit<u8>` has the layout of `u8` and the callee only writes through the
        // slice, so initialized bytes stay initialized.
        let spare: &mut [std::mem::MaybeUninit<u8>] =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), want) };
        let mut got = 0usize;
        while got < want {
            let at = offset
                .checked_add(got as u64)
                .ok_or_else(|| OsError::Io(std::io::ErrorKind::InvalidInput.into()))?;
            match read_at_uninit(&self.file, &mut spare[got..], at).map_err(OsError::Io)? {
                0 => {
                    return Err(OsError::Io(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        format!(
                            "the file ends {got} bytes into a read of {want} at offset {offset}"
                        ),
                    )));
                }
                n => got += n,
            }
        }
        Ok(())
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
    let who = match scope {
        FaultScope::Process => libc::RUSAGE_SELF,
        #[cfg(target_os = "linux")]
        FaultScope::Thread => libc::RUSAGE_THREAD,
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
    file.metadata().map(|m| unix_id(&m)).map_err(OsError::Io)
}

/// The id a Unix `stat` names: its device and inode.
#[cfg(unix)]
fn unix_id(m: &std::fs::Metadata) -> FileId {
    use std::os::unix::fs::MetadataExt;
    FileId {
        volume: m.dev(),
        index: m.ino(),
    }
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
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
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
///
/// Linux and macOS: a `stat`, so a file the process may not open still has an
/// id. Windows: a handle opened with no access, the one call that reads an
/// id.
#[cfg(unix)]
pub fn path_id(path: &Path) -> Result<FileId, OsError> {
    std::fs::metadata(path)
        .map(|m| unix_id(&m))
        .map_err(OsError::Io)
}

/// The id of the file `path` names, a symbolic link followed.
///
/// Linux and macOS: a `stat`, so a file the process may not open still has an
/// id. Windows: a handle opened with no access, the one call that reads an
/// id.
#[cfg(windows)]
pub fn path_id(path: &Path) -> Result<FileId, OsError> {
    use std::os::windows::fs::OpenOptionsExt;
    // No access asked: the handle only names the file, and the backup flag
    // lets a directory open as well.
    let file = std::fs::OpenOptions::new()
        .access_mode(0)
        .custom_flags(windows_sys::Win32::Storage::FileSystem::FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)
        .map_err(OsError::Io)?;
    file_id(&file)
}

impl FileId {
    /// The volume the file lives on: the device number on Linux and macOS,
    /// the volume serial number on Windows.
    pub fn volume(&self) -> u64 {
        self.volume
    }

    /// The file's number on its volume: the inode on Linux and macOS, the
    /// file index on Windows.
    pub fn index(&self) -> u64 {
        self.index
    }
}

/// When a file last changed, and which file it is: what a record of checked
/// files compares to take a file as unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileStamp {
    /// Its length in bytes.
    pub len: u64,
    /// When its bytes last changed: seconds since the Unix epoch and the
    /// nanoseconds past them.
    pub modified: (i64, i64),
    /// When its bytes or its record (name, links, permissions) last changed,
    /// in the same units.
    pub changed: (i64, i64),
    pub id: FileId,
}

/// The stamp of the file `path` names, a symbolic link followed.
///
/// Linux and macOS: `stat`'s size, `mtime`, `ctime`, device and inode.
/// Windows: the size, `LastWriteTime` and `ChangeTime` of
/// `GetFileInformationByHandleEx` (`FileBasicInfo`), and [`file_id`].
#[cfg(unix)]
pub fn file_stamp(path: &Path) -> Result<FileStamp, OsError> {
    use std::os::unix::fs::MetadataExt;
    let m = std::fs::metadata(path).map_err(OsError::Io)?;
    Ok(FileStamp {
        len: m.len(),
        modified: (m.mtime(), m.mtime_nsec()),
        changed: (m.ctime(), m.ctime_nsec()),
        id: FileId {
            volume: m.dev(),
            index: m.ino(),
        },
    })
}

/// The stamp of the file `path` names, a symbolic link followed.
///
/// Linux and macOS: `stat`'s size, `mtime`, `ctime`, device and inode.
/// Windows: the size, `LastWriteTime` and `ChangeTime` of
/// `GetFileInformationByHandleEx` (`FileBasicInfo`), and [`file_id`].
#[cfg(windows)]
pub fn file_stamp(path: &Path) -> Result<FileStamp, OsError> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_BASIC_INFO, FileBasicInfo, GetFileInformationByHandleEx,
    };
    /// FILETIME ticks (tenths of a microsecond) from 1601-01-01 to the Unix epoch.
    const EPOCH_TICKS: i64 = 116_444_736_000_000_000;
    let unix = |ticks: i64| {
        let t = ticks - EPOCH_TICKS;
        (t.div_euclid(10_000_000), t.rem_euclid(10_000_000) * 100)
    };
    let file = File::open(path).map_err(OsError::Io)?;
    // SAFETY: `FILE_BASIC_INFO` is a C struct of integers; all-zero bytes are
    // a value of it.
    let mut info: FILE_BASIC_INFO = unsafe { std::mem::zeroed() };
    let size = u32::try_from(size_of::<FILE_BASIC_INFO>()).expect("the struct's size fits u32");
    // SAFETY: the handle is the file's own and lives across the call, and
    // `info` is storage for one `FILE_BASIC_INFO` of `size` bytes.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileBasicInfo,
            (&raw mut info).cast(),
            size,
        )
    };
    if ok == 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    Ok(FileStamp {
        len: file.metadata().map_err(OsError::Io)?.len(),
        modified: unix(info.LastWriteTime),
        changed: unix(info.ChangeTime),
        id: file_id(&file)?,
    })
}

/// Write the directory `dir`'s entries out to the drive, after a file was
/// created, linked or renamed in it.
///
/// A path that is no directory is refused (`NotADirectory`) on all three.
/// Linux and macOS: `fsync` of the directory, opened with `O_DIRECTORY`, so
/// the open itself refuses a path that is no directory (a FIFO or a device
/// is never opened). Windows: `FlushFileBuffers` of the directory, opened
/// for writing with `FILE_FLAG_BACKUP_SEMANTICS` (the flag that opens a
/// directory; it asks for no privilege), then held to be one; a directory
/// the process may not write is refused by the system's own error.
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
/// A path that is no directory is refused (`NotADirectory`) on all three.
/// Linux and macOS: `fsync` of the directory, opened with `O_DIRECTORY`, so
/// the open itself refuses a path that is no directory (a FIFO or a device
/// is never opened). Windows: `FlushFileBuffers` of the directory, opened
/// for writing with `FILE_FLAG_BACKUP_SEMANTICS` (the flag that opens a
/// directory; it asks for no privilege), then held to be one; a directory
/// the process may not write is refused by the system's own error.
#[cfg(windows)]
pub fn sync_dir(dir: &Path) -> Result<(), OsError> {
    use std::os::windows::fs::OpenOptionsExt;
    let handle = std::fs::OpenOptions::new()
        .write(true)
        .custom_flags(windows_sys::Win32::Storage::FileSystem::FILE_FLAG_BACKUP_SEMANTICS)
        .open(dir)
        .map_err(OsError::Io)?;
    if !handle.metadata().map_err(OsError::Io)?.is_dir() {
        return Err(OsError::Io(std::io::Error::new(
            std::io::ErrorKind::NotADirectory,
            format!("{} is not a directory", dir.display()),
        )));
    }
    handle.sync_all().map_err(OsError::Io)
}

/// The bytes the drive holds for the data of the file `path` names, which
/// for a file with holes is less than its length.
///
/// Linux and macOS: `st_blocks`, in 512-byte units. Windows:
/// `GetCompressedFileSizeW`, the bytes a sparse or compressed file holds.
pub fn allocated_bytes(path: &Path) -> Result<u64, OsError> {
    #[cfg(unix)]
    let held = std::fs::metadata(path)
        .map(|m| std::os::unix::fs::MetadataExt::blocks(&m).saturating_mul(512))
        .map_err(OsError::Io)?;
    #[cfg(windows)]
    let held = {
        use windows_sys::Win32::Storage::FileSystem::{GetCompressedFileSizeW, INVALID_FILE_SIZE};
        let wide = win::wide_path(path)?;
        let mut high = 0u32;
        // SAFETY: `wide` is a NUL-terminated wide string that lives across the
        // call, and `high` a live `u32` the call writes.
        let low = unsafe { GetCompressedFileSizeW(wide.as_ptr(), &raw mut high) };
        // The low word can be all ones for a real size: the last error tells.
        let e = std::io::Error::last_os_error();
        if low == INVALID_FILE_SIZE && e.raw_os_error() != Some(0) {
            return Err(refused_by("GetCompressedFileSizeW", e));
        }
        u64::from(high) << 32 | u64::from(low)
    };
    Ok(held)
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

/// A symbolic link at `link` that names `target`; a relative `target` is
/// read from the link's own directory, as Unix reads it.
///
/// Linux and macOS: `symlink`. Windows: a directory link when `target`, read
/// from the link's directory, is a directory, else a file link (a `target`
/// that does not exist is a file link); the call asks for a privilege that
/// Developer Mode or an elevated process holds, and is refused without it
/// by the system's own error ([`may_symlink`] says which).
pub fn symlink(target: &Path, link: &Path) -> Result<(), OsError> {
    #[cfg(unix)]
    let made = std::os::unix::fs::symlink(target, link);
    #[cfg(windows)]
    let made = if link.parent().unwrap_or(Path::new("")).join(target).is_dir() {
        std::os::windows::fs::symlink_dir(target, link)
    } else {
        std::os::windows::fs::symlink_file(target, link)
    };
    made.map_err(OsError::Io)
}

/// Whether this process may make a symbolic link with [`symlink`]: always on
/// Linux and macOS; on Windows, a probe link made once in the temp directory
/// says, and a refusal other than the missing privilege is returned.
pub fn may_symlink() -> Result<bool, OsError> {
    #[cfg(unix)]
    let may = true;
    #[cfg(windows)]
    let may = {
        use std::sync::OnceLock;
        use std::sync::atomic::{AtomicU64, Ordering};
        use windows_sys::Win32::Foundation::ERROR_PRIVILEGE_NOT_HELD;
        static MAY: OnceLock<bool> = OnceLock::new();
        static PROBE: AtomicU64 = AtomicU64::new(0);
        match MAY.get() {
            Some(&may) => may,
            None => {
                let link = std::env::temp_dir().join(format!(
                    "bloomery-os-link-probe-{}-{}",
                    std::process::id(),
                    PROBE.fetch_add(1, Ordering::Relaxed)
                ));
                let may = match std::os::windows::fs::symlink_file("absent", &link) {
                    Ok(()) => {
                        std::fs::remove_file(&link).map_err(OsError::Io)?;
                        true
                    }
                    Err(e) if e.raw_os_error() == i32::try_from(ERROR_PRIVILEGE_NOT_HELD).ok() => {
                        false
                    }
                    Err(e) => return Err(refused_by("CreateSymbolicLinkW", e)),
                };
                *MAY.get_or_init(|| may)
            }
        }
    };
    Ok(may)
}

/// For a test that makes symbolic links: `true` where this process may make
/// them ([`may_symlink`]); `false` where it may not, after a line that names
/// `test` as skipped and why, so the test returns early instead of failing on
/// a Windows machine without Developer Mode or elevation. A probe that fails
/// for another reason panics with it.
pub fn symlinks_or_skip(test: &str) -> bool {
    let may = may_symlink().unwrap_or_else(|e| panic!("{test}: the symbolic-link probe: {e}"));
    if !may {
        eprintln!(
            "{test}: skipped, this process may not make symbolic links (Windows without \
             Developer Mode or elevation)"
        );
    }
    may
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

/// `e`, the refusal of `call`, with the call named in its text; its kind stays.
fn refused_by(call: &str, e: std::io::Error) -> OsError {
    OsError::Io(std::io::Error::new(e.kind(), format!("{call}: {e}")))
}

/// Pin the pages of `addr .. addr + len` in physical memory, faulting in the
/// ones not there. A refusal names the call (`mlock`, `VirtualLock`);
/// [`lock_limit`] reads the limit it ran into.
///
/// Linux and macOS: `mlock`. Windows: `VirtualLock`; when the process's
/// working set is short of room for the span, the lock is tried again with
/// no other lock of this process running, then once more after the minimum
/// is raised by the span's length, so threads that lock at once each keep
/// the room they raised.
///
/// # Safety
/// `addr .. addr + len` must be inside one live mapping.
pub unsafe fn lock_pages(addr: *const std::ffi::c_void, len: usize) -> Result<(), OsError> {
    #[cfg(unix)]
    // SAFETY: the caller's contract above; mlock faults the pages in and pins
    // them, and never writes them.
    let locked = match unsafe { libc::mlock(addr, len) } {
        0 => Ok(()),
        _ => Err(refused_by("mlock", std::io::Error::last_os_error())),
    };
    #[cfg(windows)]
    let locked = {
        use std::sync::PoisonError;
        use windows_sys::Win32::Foundation::{ERROR_NO_SYSTEM_RESOURCES, ERROR_WORKING_SET_QUOTA};
        use windows_sys::Win32::System::Memory::VirtualLock;
        let lock = || {
            // SAFETY: the caller's contract above; VirtualLock pins the pages
            // and never writes them.
            if unsafe { VirtualLock(addr.cast_mut(), len) } == 0 {
                Err(std::io::Error::last_os_error())
            } else {
                Ok(())
            }
        };
        // The working set's room is short: the system answers the quota error,
        // or, while other locks run, the resources error.
        let short = |e: &std::io::Error| {
            [ERROR_WORKING_SET_QUOTA, ERROR_NO_SYSTEM_RESOURCES]
                .iter()
                .any(|&code| e.raw_os_error() == i32::try_from(code).ok())
        };
        let first = {
            let _beside_others = win::LOCKS.read().unwrap_or_else(PoisonError::into_inner);
            lock()
        };
        match first {
            Err(e) if short(&e) => {
                let _alone = win::LOCKS.write().unwrap_or_else(PoisonError::into_inner);
                // Another thread's raise may have made the room already.
                match lock() {
                    Err(e) if short(&e) => {
                        win::raise_working_set(len)?;
                        lock()
                    }
                    other => other,
                }
            }
            other => other,
        }
        .map_err(|e| refused_by("VirtualLock", e))
    };
    locked
}

/// Release the lock [`lock_pages`] took on the pages of `addr .. addr + len`
/// that hold one; a page that holds none is left as it is, so a range only
/// part of which is locked unlocks that part and succeeds. A refusal names
/// the call.
///
/// Linux and macOS: `munlock`, which does that. Windows: `VirtualUnlock` over
/// each run of the range's locked pages (the working set's `Locked` flag);
/// over a page that holds no lock the call would take the page off the
/// working set and refuse.
///
/// # Safety
/// `addr .. addr + len` must be inside one live mapping.
pub unsafe fn unlock_pages(addr: *const std::ffi::c_void, len: usize) -> Result<(), OsError> {
    #[cfg(unix)]
    // SAFETY: the caller's contract above; munlock reads no memory through
    // `addr`, it clears the lock bit of the pages mapped there.
    let unlocked = match unsafe { libc::munlock(addr, len) } {
        0 => Ok(()),
        _ => Err(refused_by("munlock", std::io::Error::last_os_error())),
    };
    #[cfg(windows)]
    let unlocked = {
        use windows_sys::Win32::System::Memory::VirtualUnlock;
        let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
        win::page_flags(addr, len, |at, flags| {
            if win::locked(flags) {
                match runs.last_mut() {
                    Some(run) if run.end == at.start => run.end = at.end,
                    _ => runs.push(at),
                }
            }
        })?;
        runs.into_iter().try_for_each(|run| {
            let start = addr.cast_mut().with_addr(run.start);
            // SAFETY: the caller's contract above: the run is locked pages of
            // the live range; VirtualUnlock reads no memory there, it clears
            // their lock.
            match unsafe { VirtualUnlock(start, run.len()) } {
                0 => Err(refused_by("VirtualUnlock", std::io::Error::last_os_error())),
                _ => Ok(()),
            }
        })
    };
    unlocked
}

/// The limit on locked memory this process runs under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LockLimit {
    /// `RLIMIT_MEMLOCK`, soft and hard, in bytes; `None` is no limit.
    Rlimit {
        soft: Option<u64>,
        hard: Option<u64>,
    },
    /// The working set's minimum and maximum in bytes: `VirtualLock` pins
    /// within the minimum, which [`lock_pages`] raises when a lock needs it.
    WorkingSet { minimum: u64, maximum: u64 },
}

/// The limit a refused [`lock_pages`] ran into.
///
/// Linux and macOS: `RLIMIT_MEMLOCK` ([`LockLimit::Rlimit`]). Windows: the
/// working set's minimum and maximum ([`LockLimit::WorkingSet`]).
#[cfg(unix)]
pub fn lock_limit() -> Result<LockLimit, OsError> {
    let mut lim = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: getrlimit writes one `rlimit` into `lim`, which lives here.
    if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &raw mut lim) } != 0 {
        return Err(refused_by(
            "getrlimit(RLIMIT_MEMLOCK)",
            std::io::Error::last_os_error(),
        ));
    }
    let bytes = |v: libc::rlim_t| (v != libc::RLIM_INFINITY).then_some(v);
    Ok(LockLimit::Rlimit {
        soft: bytes(lim.rlim_cur),
        hard: bytes(lim.rlim_max),
    })
}

/// The limit a refused [`lock_pages`] ran into.
///
/// Linux and macOS: `RLIMIT_MEMLOCK` ([`LockLimit::Rlimit`]). Windows: the
/// working set's minimum and maximum ([`LockLimit::WorkingSet`]).
#[cfg(windows)]
pub fn lock_limit() -> Result<LockLimit, OsError> {
    let (minimum, maximum, _) = win::working_set()?;
    Ok(LockLimit::WorkingSet {
        minimum: minimum as u64,
        maximum: maximum as u64,
    })
}

/// Drop `addr .. addr + len` of a read-only file mapping from this process's
/// page tables; the next touch reads the same file bytes again. A refusal
/// names the call. A range that holds a locked page is refused
/// (`InvalidInput`) and nothing is dropped: Linux refuses it (`EINVAL`) and
/// Windows checks for one first; macOS's advice takes the range.
///
/// Linux and macOS: `madvise(MADV_DONTNEED)`. Windows: `VirtualUnlock` over
/// pages that hold no lock, which takes them off the working set (the system
/// answers `ERROR_NOT_LOCKED` for that, which is the success here), once the
/// working set's `Locked` flags show no page of the range holds one; a lock
/// another thread takes between that check and the drop is refused after it.
///
/// # Safety
/// `addr .. addr + len` must be whole pages of a read-only file mapping: the
/// advice on an anonymous mapping would zero it.
pub unsafe fn drop_mapped_pages(addr: *const std::ffi::c_void, len: usize) -> Result<(), OsError> {
    #[cfg(unix)]
    // SAFETY: the caller's contract above; MADV_DONTNEED on a file mapping
    // drops page-table entries only.
    let dropped = unsafe { advise_mapped(addr.cast_mut(), len, Advice::DontNeed) };
    #[cfg(windows)]
    let dropped = {
        use windows_sys::Win32::Foundation::ERROR_NOT_LOCKED;
        use windows_sys::Win32::System::Memory::VirtualUnlock;
        let locked = |what: String| {
            OsError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "VirtualUnlock: {what} of the {len} bytes at {:#x}, and a range that holds a \
                     locked page is not dropped",
                    addr.addr()
                ),
            ))
        };
        let mut held = None;
        win::page_flags(addr, len, |at, flags| {
            if held.is_none() && win::locked(flags) {
                held = Some(at.start);
            }
        })?;
        if let Some(at) = held {
            return Err(locked(format!("the page at {at:#x} is locked")));
        }
        // SAFETY: the caller's contract above; on pages that hold no lock
        // VirtualUnlock reads and writes no memory, it takes them off the
        // working set.
        if unsafe { VirtualUnlock(addr.cast_mut(), len) } != 0 {
            return Err(locked(
                "a lock was taken during the drop, which released it".into(),
            ));
        }
        let e = std::io::Error::last_os_error();
        if e.raw_os_error() == i32::try_from(ERROR_NOT_LOCKED).ok() {
            Ok(())
        } else {
            Err(refused_by("VirtualUnlock", e))
        }
    };
    dropped
}

// ----------------------------------------------------------- anonymous memory

/// Anonymous read-write memory of this process: zeroed at the start, on a
/// page boundary, at an address that never moves, freed on drop. Its pages
/// leave only over the ranges its owner names ([`AnonPages::release`]).
#[derive(Debug)]
pub struct AnonPages {
    base: std::ptr::NonNull<u8>,
    len: usize,
}

// SAFETY: the value owns its memory, which belongs to no thread.
unsafe impl Send for AnonPages {}
// SAFETY: `&AnonPages` reads only the address and the length; the bytes
// behind the address are reached through raw pointers whose accesses the
// callers order.
unsafe impl Sync for AnonPages {}

impl AnonPages {
    /// `len` zeroed bytes.
    ///
    /// Linux and macOS: `mmap` of a private anonymous mapping. Windows:
    /// `VirtualAlloc` reserving and committing the range. A length of 0 is
    /// refused by name.
    pub fn new(len: usize) -> Result<AnonPages, OsError> {
        if len == 0 {
            return Err(OsError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "anonymous memory of 0 bytes",
            )));
        }
        Ok(AnonPages {
            base: anon_map(len)?,
            len,
        })
    }

    /// The first byte.
    pub fn as_ptr(&self) -> *mut u8 {
        self.base.as_ptr()
    }

    /// The length in bytes.
    pub fn bytes(&self) -> usize {
        self.len
    }

    /// Give the pages of `at .. at + len` back to the system: the next touch
    /// of the range reads zeroes, and every byte outside it keeps its value.
    ///
    /// Linux: `madvise(MADV_DONTNEED)`. macOS: a fixed anonymous mapping over
    /// the range (its `MADV_DONTNEED` may leave the bytes in place). Windows:
    /// `VirtualFree(MEM_DECOMMIT)`, then `VirtualAlloc(MEM_COMMIT)` of the
    /// range. A range off the base page's boundaries ([`page_bytes`]) or past
    /// the memory is refused by name, and nothing is released.
    ///
    /// # Safety
    /// Nothing reads or writes the range while the call runs (on Windows the
    /// range has no pages between its two calls), and no reference into the
    /// range lives across the call.
    pub unsafe fn release(&self, at: usize, len: usize) -> Result<(), OsError> {
        let page = page_bytes()?;
        let whole = |n: usize| u64::try_from(n).is_ok_and(|n| n.is_multiple_of(page));
        if !whole(at) || !whole(len) || at.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(OsError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "bytes {at}..+{len} of {} B of anonymous memory: a release takes whole \
                     {page} B pages inside it",
                    self.len
                ),
            )));
        }
        if len == 0 {
            return Ok(());
        }
        // SAFETY: `at .. at + len` is whole pages inside this value's memory
        // (checked above); the caller's contract keeps every access off it.
        unsafe { anon_release(self.base.as_ptr().add(at), len) }
    }
}

impl Drop for AnonPages {
    fn drop(&mut self) {
        // SAFETY: the memory is this value's own, made by `anon_map` with
        // `len` bytes, and no reference into it outlives the value.
        unsafe { anon_unmap(self.base.as_ptr(), self.len) };
    }
}

/// `len` bytes of a new private anonymous mapping, zeroed.
#[cfg(unix)]
fn anon_map(len: usize) -> Result<std::ptr::NonNull<u8>, OsError> {
    // SAFETY: a new mapping at an address the kernel picks; no memory of
    // ours is read or written.
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    std::ptr::NonNull::new(p.cast()).ok_or_else(|| {
        OsError::Io(std::io::Error::other(
            "mmap placed anonymous memory at address 0",
        ))
    })
}

/// `len` bytes committed in a new reservation, zeroed.
#[cfg(windows)]
fn anon_map(len: usize) -> Result<std::ptr::NonNull<u8>, OsError> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    // SAFETY: a new reservation at an address the system picks; no memory of
    // ours is read or written.
    let p = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            len,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    std::ptr::NonNull::new(p.cast()).ok_or_else(|| OsError::Io(std::io::Error::last_os_error()))
}

/// Free the pages of `at .. at + len`; the next touch reads zeroes.
///
/// # Safety
/// Whole pages of one private anonymous mapping of this process, which
/// nothing reads or writes during the call.
#[cfg(target_os = "linux")]
unsafe fn anon_release(at: *mut u8, len: usize) -> Result<(), OsError> {
    // SAFETY: the caller's contract; on a private anonymous mapping
    // MADV_DONTNEED frees the pages and the next touch maps zeroed ones.
    if unsafe { libc::madvise(at.cast(), len, libc::MADV_DONTNEED) } == 0 {
        Ok(())
    } else {
        Err(OsError::Io(std::io::Error::last_os_error()))
    }
}

/// Free the pages of `at .. at + len`; the next touch reads zeroes.
///
/// # Safety
/// Whole pages of one private anonymous mapping of this process, which
/// nothing reads or writes during the call.
#[cfg(target_os = "macos")]
unsafe fn anon_release(at: *mut u8, len: usize) -> Result<(), OsError> {
    // SAFETY: the caller's contract; a fixed mapping replaces exactly the
    // range's pages with new zeroed ones, at the same address.
    let p = unsafe {
        libc::mmap(
            at.cast(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_FIXED | libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        Err(OsError::Io(std::io::Error::last_os_error()))
    } else {
        Ok(())
    }
}

/// Free the pages of `at .. at + len`; the next touch reads zeroes. A commit
/// that fails after the decommit leaves the range without pages: the error
/// says so, and a touch of the range then faults.
///
/// # Safety
/// Whole pages inside one reservation of [`anon_map`]'s, which nothing reads
/// or writes during the call.
#[cfg(windows)]
unsafe fn anon_release(at: *mut u8, len: usize) -> Result<(), OsError> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    // SAFETY: the caller's contract: whole committed pages of our own
    // reservation, untouched while their storage goes.
    if unsafe { VirtualFree(at.cast(), len, MEM_DECOMMIT) } == 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    // SAFETY: the same pages, reserved and uncommitted now; a commit gives
    // them storage that reads zeroes on the next touch.
    if unsafe { VirtualAlloc(at.cast(), len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        let e = std::io::Error::last_os_error();
        return Err(OsError::Io(std::io::Error::new(
            e.kind(),
            format!("the range was decommitted and its commit failed, so it has no pages: {e}"),
        )));
    }
    Ok(())
}

/// Unmap [`anon_map`]'s `len` bytes at `base`.
///
/// # Safety
/// `base` and `len` are one live mapping of [`anon_map`]'s, used no more.
#[cfg(unix)]
unsafe fn anon_unmap(base: *mut u8, len: usize) {
    // SAFETY: the caller's contract.
    let rc = unsafe { libc::munmap(base.cast(), len) };
    assert!(
        rc == 0,
        "munmap of anonymous memory: {}",
        std::io::Error::last_os_error()
    );
}

/// Release [`anon_map`]'s reservation at `base`.
///
/// # Safety
/// `base` is one live reservation of [`anon_map`]'s, used no more.
#[cfg(windows)]
unsafe fn anon_unmap(base: *mut u8, _len: usize) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    // SAFETY: the caller's contract; a release takes the whole reservation.
    let ok = unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    assert!(
        ok != 0,
        "VirtualFree of anonymous memory: {}",
        std::io::Error::last_os_error()
    );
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
// SAFETY: a symbol lookup through a shared handle reads the loader's tables,
// which the loader orders, and the library is never unloaded under a reader.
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
        call: "readdir(/proc/self/task)",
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
    let mut entry = THREADENTRY32 {
        dwSize: u32::try_from(size_of::<THREADENTRY32>())
            .expect("a THREADENTRY32 is smaller than a u32 holds"),
        ..Default::default()
    };
    let me = std::process::id();
    // SAFETY: the snapshot call takes no pointer; the walk writes `entry`, a
    // live `THREADENTRY32` whose `dwSize` is set, through the live snapshot,
    // which is closed once at its end and never used after.
    unsafe {
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snapshot == INVALID_HANDLE_VALUE {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        let mut count = 0;
        let mut more = Thread32First(snapshot, &raw mut entry);
        while more != 0 {
            count += usize::from(entry.th32OwnerProcessID == me);
            more = Thread32Next(snapshot, &raw mut entry);
        }
        CloseHandle(snapshot);
        Ok(count)
    }
}

/// The machine's online logical cpus, whatever this thread's mask holds.
///
/// Linux and macOS: `sysconf(_SC_NPROCESSORS_ONLN)`. Windows:
/// `GetActiveProcessorCount` over every processor group. A count of zero is
/// refused by name.
#[cfg(unix)]
pub fn online_cpus() -> Result<u32, OsError> {
    // SAFETY: `sysconf` reads no memory of ours and writes none.
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    if n <= 0 {
        return Err(OsError::Io(std::io::Error::other(format!(
            "sysconf(_SC_NPROCESSORS_ONLN) = {n}"
        ))));
    }
    u32::try_from(n).map_err(|e| OsError::Io(std::io::Error::other(e)))
}

/// The machine's online logical cpus, whatever this thread's mask holds.
///
/// Linux and macOS: `sysconf(_SC_NPROCESSORS_ONLN)`. Windows:
/// `GetActiveProcessorCount` over every processor group. A count of zero is
/// refused by name.
#[cfg(windows)]
pub fn online_cpus() -> Result<u32, OsError> {
    use windows_sys::Win32::System::Threading::{ALL_PROCESSOR_GROUPS, GetActiveProcessorCount};
    // SAFETY: the call takes no pointer.
    let n = unsafe { GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) };
    if n == 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    Ok(n)
}

/// The host CPU's model, as the platform names it.
///
/// Linux: `/proc/cpuinfo`'s first `model name` (x86), else its cores'
/// distinct `CPU implementer` and `CPU part` pairs in order, each
/// `implementer:part`, joined by commas (aarch64, which names no model).
/// macOS: the `machdep.cpu.brand_string` sysctl. Windows on x86_64: the
/// processor's brand string (`cpuid` leaves `0x80000002` to `0x80000004`);
/// on another architecture refused by name. A host that names no CPU is
/// refused by name.
#[cfg(target_os = "linux")]
pub fn cpu_name() -> Result<String, OsError> {
    const CPUINFO: &str = "/proc/cpuinfo";
    let text = std::fs::read_to_string(CPUINFO).map_err(|e| {
        OsError::Io(std::io::Error::new(
            e.kind(),
            format!("read {CPUINFO}: {e}"),
        ))
    })?;
    cpuinfo_name(&text).ok_or_else(|| no_cpu_name(CPUINFO))
}

/// The host CPU's model, as the platform names it.
///
/// Linux: `/proc/cpuinfo`'s first `model name` (x86), else its cores'
/// distinct `CPU implementer` and `CPU part` pairs in order, each
/// `implementer:part`, joined by commas (aarch64, which names no model).
/// macOS: the `machdep.cpu.brand_string` sysctl. Windows on x86_64: the
/// processor's brand string (`cpuid` leaves `0x80000002` to `0x80000004`);
/// on another architecture refused by name. A host that names no CPU is
/// refused by name.
#[cfg(target_os = "macos")]
pub fn cpu_name() -> Result<String, OsError> {
    const NAME: &str = "machdep.cpu.brand_string";
    let c = CString::new(NAME).expect("a sysctl name holds no NUL");
    let mut len = 0usize;
    // SAFETY: a null buffer asks the value's length alone, written to `len`.
    let rc = unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            std::ptr::null_mut(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return Err(sysctl_refused(NAME));
    }
    let mut buf = vec![0u8; len];
    // SAFETY: `buf` is `len` writable bytes, and the call writes at most `len`.
    let rc = unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            buf.as_mut_ptr().cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return Err(sysctl_refused(NAME));
    }
    buf.truncate(len);
    named_cpu(&buf, NAME)
}

/// The host CPU's model, as the platform names it.
///
/// Linux: `/proc/cpuinfo`'s first `model name` (x86), else its cores'
/// distinct `CPU implementer` and `CPU part` pairs in order, each
/// `implementer:part`, joined by commas (aarch64, which names no model).
/// macOS: the `machdep.cpu.brand_string` sysctl. Windows on x86_64: the
/// processor's brand string (`cpuid` leaves `0x80000002` to `0x80000004`);
/// on another architecture refused by name. A host that names no CPU is
/// refused by name.
#[cfg(all(windows, target_arch = "x86_64"))]
pub fn cpu_name() -> Result<String, OsError> {
    use std::arch::x86_64::__cpuid;
    const LEAVES: &str = "cpuid(0x80000002..=0x80000004)";
    if __cpuid(0x8000_0000).eax < 0x8000_0004 {
        return Err(no_cpu_name(LEAVES));
    }
    let mut brand = Vec::with_capacity(48);
    for leaf in 0x8000_0002..=0x8000_0004 {
        let r = __cpuid(leaf);
        for word in [r.eax, r.ebx, r.ecx, r.edx] {
            brand.extend_from_slice(&word.to_le_bytes());
        }
    }
    named_cpu(&brand, LEAVES)
}

/// The host CPU's model, as the platform names it.
///
/// Linux: `/proc/cpuinfo`'s first `model name` (x86), else its cores'
/// distinct `CPU implementer` and `CPU part` pairs in order, each
/// `implementer:part`, joined by commas (aarch64, which names no model).
/// macOS: the `machdep.cpu.brand_string` sysctl. Windows on x86_64: the
/// processor's brand string (`cpuid` leaves `0x80000002` to `0x80000004`);
/// on another architecture refused by name. A host that names no CPU is
/// refused by name.
#[cfg(all(windows, not(target_arch = "x86_64")))]
pub fn cpu_name() -> Result<String, OsError> {
    Err(OsError::Unsupported {
        call: "the processor's brand string (cpuid)",
    })
}

/// The CPU model `cpuinfo` (a `/proc/cpuinfo` text) names: its first
/// `model name`, else its cores' distinct `implementer:part` pairs in order,
/// joined by commas; each value trimmed. `None` when it names neither.
#[cfg(target_os = "linux")]
fn cpuinfo_name(cpuinfo: &str) -> Option<String> {
    let field = |l: &str, name: &str| {
        l.strip_prefix(name)
            .and_then(|l| l.split_once(':'))
            .map(|(_, v)| v.trim().to_owned())
            .filter(|v| !v.is_empty())
    };
    if let Some(m) = cpuinfo.lines().find_map(|l| field(l, "model name")) {
        return Some(m);
    }
    let mut parts: Vec<String> = Vec::new();
    let mut implementer = None;
    for l in cpuinfo.lines() {
        if let Some(v) = field(l, "CPU implementer") {
            implementer = Some(v);
        } else if let (Some(i), Some(p)) = (&implementer, field(l, "CPU part")) {
            let pair = format!("{i}:{p}");
            if !parts.contains(&pair) {
                parts.push(pair);
            }
        }
    }
    (!parts.is_empty()).then(|| parts.join(","))
}

/// The name a NUL-padded brand string `raw`, read from `source`, holds: up
/// to its first NUL, trimmed. Refused by name when it is not UTF-8 or holds
/// nothing.
#[cfg(any(target_os = "macos", all(windows, target_arch = "x86_64")))]
fn named_cpu(raw: &[u8], source: &str) -> Result<String, OsError> {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let name = std::str::from_utf8(&raw[..end]).map_err(|e| {
        OsError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{source}: the CPU's name is not UTF-8: {e}"),
        ))
    })?;
    let name = name.trim();
    if name.is_empty() {
        return Err(no_cpu_name(source));
    }
    Ok(name.to_owned())
}

/// The refusal of a host whose `source` names no CPU model.
fn no_cpu_name(source: &str) -> OsError {
    OsError::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        format!("{source} names no CPU model"),
    ))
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

// ------------------------------------------------------------------ network

/// Have a blocking read on `stream` busy-poll its device queue for `us`
/// microseconds before it sleeps.
///
/// Linux: `SO_BUSY_POLL` (raising it past `net.core.busy_read` needs
/// `CAP_NET_ADMIN`, and the kernel refuses it otherwise). macOS and Windows:
/// the sockets have no such option, refused by name.
#[cfg(target_os = "linux")]
pub fn socket_busy_poll(stream: &std::net::TcpStream, us: u32) -> Result<(), OsError> {
    use std::os::fd::AsRawFd;
    let us = libc::c_int::try_from(us)
        .map_err(|e| OsError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, e)))?;
    let len = libc::socklen_t::try_from(size_of::<libc::c_int>())
        .expect("an int's size fits a socklen_t");
    // SAFETY: the descriptor is `stream`'s, open for the call; the value is a
    // live `c_int` and `len` its size.
    let rc = unsafe {
        libc::setsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_BUSY_POLL,
            (&raw const us).cast(),
            len,
        )
    };
    if rc != 0 {
        return Err(OsError::Io(std::io::Error::last_os_error()));
    }
    Ok(())
}

/// Have a blocking read on `stream` busy-poll its device queue for `us`
/// microseconds before it sleeps.
///
/// Linux: `SO_BUSY_POLL` (raising it past `net.core.busy_read` needs
/// `CAP_NET_ADMIN`, and the kernel refuses it otherwise). macOS and Windows:
/// the sockets have no such option, refused by name.
#[cfg(not(target_os = "linux"))]
pub fn socket_busy_poll(_stream: &std::net::TcpStream, _us: u32) -> Result<(), OsError> {
    Err(OsError::Unsupported {
        call: "SO_BUSY_POLL",
    })
}

/// The kernel's IPv4 main routing table as text, one route a line.
///
/// Linux: `/proc/net/route`. macOS and Windows: the routes are not a file
/// in that format, refused by name.
#[cfg(target_os = "linux")]
pub fn route_table() -> Result<String, OsError> {
    std::fs::read_to_string("/proc/net/route").map_err(OsError::Io)
}

/// The kernel's IPv4 main routing table as text, one route a line.
///
/// Linux: `/proc/net/route`. macOS and Windows: the routes are not a file
/// in that format, refused by name.
#[cfg(not(target_os = "linux"))]
pub fn route_table() -> Result<String, OsError> {
    Err(OsError::Unsupported {
        call: "the IPv4 routing table as text",
    })
}

// ---------------------------------------------------------------- processes

/// Have the child `cmd` spawns killed when the process that spawns it dies,
/// even while the child is stopped.
///
/// Linux: the child sets `PR_SET_PDEATHSIG` to `SIGKILL` before it runs, then
/// checks that its parent is still the spawner (one that died first fails
/// the spawn with `ESRCH`). macOS and Windows: no signal on a parent's death,
/// refused by name.
#[cfg(target_os = "linux")]
pub fn kill_with_parent(cmd: &mut std::process::Command) -> Result<(), OsError> {
    use std::os::unix::process::CommandExt;

    let parent = std::process::id();
    let setup = move || {
        // SAFETY: prctl changes only this child's parent-death signal.
        let rc = unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: getppid reads this child's parent PID.
        let ppid = unsafe { libc::getppid() };
        if u32::try_from(ppid) != Ok(parent) {
            return Err(std::io::Error::from_raw_os_error(libc::ESRCH));
        }
        Ok(())
    };
    // SAFETY: setup uses only async-signal-safe calls and no allocation.
    unsafe { cmd.pre_exec(setup) };
    Ok(())
}

/// Have the child `cmd` spawns killed when the process that spawns it dies,
/// even while the child is stopped.
///
/// Linux: the child sets `PR_SET_PDEATHSIG` to `SIGKILL` before it runs, then
/// checks that its parent is still the spawner (one that died first fails
/// the spawn with `ESRCH`). macOS and Windows: no signal on a parent's death,
/// refused by name.
#[cfg(not(target_os = "linux"))]
pub fn kill_with_parent(_cmd: &mut std::process::Command) -> Result<(), OsError> {
    Err(OsError::Unsupported {
        call: "prctl(PR_SET_PDEATHSIG)",
    })
}

// -------------------------------------------------------------------- paths

/// A path as the bytes a file records it by, read back by
/// [`path_from_bytes`].
///
/// Linux and macOS: the path's bytes as they are. Windows: its UTF-8; a
/// path that is not Unicode is refused by name.
#[cfg(unix)]
pub fn path_bytes(path: &Path) -> Result<&[u8], OsError> {
    use std::os::unix::ffi::OsStrExt;
    Ok(path.as_os_str().as_bytes())
}

/// A path as the bytes a file records it by, read back by
/// [`path_from_bytes`].
///
/// Linux and macOS: the path's bytes as they are. Windows: its UTF-8; a
/// path that is not Unicode is refused by name.
#[cfg(windows)]
pub fn path_bytes(path: &Path) -> Result<&[u8], OsError> {
    path.to_str().map(str::as_bytes).ok_or_else(|| {
        OsError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("the path {} is not Unicode", path.display()),
        ))
    })
}

/// The path a file's recorded bytes name ([`path_bytes`]).
///
/// Linux and macOS: the bytes as they are. Windows: UTF-8; other bytes are
/// refused by name.
#[cfg(unix)]
pub fn path_from_bytes(bytes: &[u8]) -> Result<std::path::PathBuf, OsError> {
    use std::os::unix::ffi::OsStrExt;
    Ok(std::ffi::OsStr::from_bytes(bytes).into())
}

/// The path a file's recorded bytes name ([`path_bytes`]).
///
/// Linux and macOS: the bytes as they are. Windows: UTF-8; other bytes are
/// refused by name.
#[cfg(windows)]
pub fn path_from_bytes(bytes: &[u8]) -> Result<std::path::PathBuf, OsError> {
    std::str::from_utf8(bytes).map(Into::into).map_err(|e| {
        OsError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("a recorded path that is not UTF-8: {e}"),
        ))
    })
}

/// Refuses a machine whose cpus span `groups` processor groups when that is
/// more than one: a Windows mask names the cpus of one group, and a mask cut
/// to the first group would be wrong without saying so. The count is the
/// caller's, so the refusal is tested on every platform.
#[cfg(any(windows, test))]
fn one_group_of(groups: u16) -> Result<(), OsError> {
    if groups == 1 {
        return Ok(());
    }
    Err(OsError::Io(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        format!(
            "this machine has {groups} processor groups; a cpu mask names the cpus of one group"
        ),
    )))
}

// ------------------------------------------------------------------ windows

/// The Win32 helpers the Windows bodies above share.
#[cfg(windows)]
mod win {
    use super::OsError;
    use std::ops::Range;
    use std::path::{Component, Path, Prefix};
    use std::sync::RwLock;

    /// The page locks of this process: a lock runs holding it for reading, a
    /// raise of the working set and the lock that raised it hold it for
    /// writing, so the room a raise makes is taken by the lock it was made for.
    pub(super) static LOCKS: RwLock<()> = RwLock::new(());

    /// Refuses a machine whose cpus span more than one processor group
    /// ([`super::one_group_of`] of the system's count).
    pub(super) fn one_group() -> Result<(), OsError> {
        use windows_sys::Win32::System::Threading::GetActiveProcessorGroupCount;
        // SAFETY: the call takes no pointer.
        super::one_group_of(unsafe { GetActiveProcessorGroupCount() })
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

    /// The calling thread's event for the reads it waits on: a manual-reset
    /// event made on the thread's first read and closed when the thread ends.
    pub(super) fn read_event() -> Result<windows_sys::Win32::Foundation::HANDLE, OsError> {
        use std::cell::OnceCell;
        use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
        use windows_sys::Win32::System::Threading::CreateEventW;
        thread_local! {
            static EVENT: OnceCell<OwnedHandle> = const { OnceCell::new() };
        }
        EVENT.with(|event| {
            if let Some(made) = event.get() {
                return Ok(made.as_raw_handle());
            }
            // SAFETY: no attributes and no name make a new unnamed event,
            // whose handle the call returns and nothing else holds.
            let made = unsafe {
                let raw = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
                (!raw.is_null()).then(|| OwnedHandle::from_raw_handle(raw))
            };
            let made = made.ok_or_else(|| {
                super::refused_by("CreateEventW", std::io::Error::last_os_error())
            })?;
            Ok(event.get_or_init(|| made).as_raw_handle())
        })
    }

    /// Raise the working set's minimum by `bytes`, and its maximum with it.
    /// The caller holds [`LOCKS`] for writing.
    pub(super) fn raise_working_set(bytes: usize) -> Result<(), OsError> {
        use windows_sys::Win32::System::Memory::SetProcessWorkingSetSizeEx;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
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

    /// The working-set flags of each page from the one holding `addr` to the
    /// one holding `addr + len - 1`, as `each(the page's addresses, its
    /// flags)`, read by `QueryWorkingSetEx` a bounded number of pages at a
    /// time. The call reads the working set, never the pages.
    pub(super) fn page_flags(
        addr: *const std::ffi::c_void,
        len: usize,
        mut each: impl FnMut(Range<usize>, usize),
    ) -> Result<(), OsError> {
        use windows_sys::Win32::System::ProcessStatus::{
            PSAPI_WORKING_SET_EX_INFORMATION, QueryWorkingSetEx,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const CHUNK: usize = 1 << 16;
        let page = usize::try_from(super::page_bytes()?).expect("a base page fits usize");
        let first = addr.addr() / page * page;
        let end = addr.addr().checked_add(len).ok_or_else(|| {
            OsError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "{len} bytes at {:#x} run past the address space",
                    addr.addr()
                ),
            ))
        })?;
        let pages = (end - first).div_ceil(page);
        let mut query = Vec::with_capacity(pages.min(CHUNK));
        for start in (0..pages).step_by(CHUNK) {
            let at = |i: usize| first + (start + i) * page;
            query.clear();
            query.extend(
                (0..CHUNK.min(pages - start)).map(|i| PSAPI_WORKING_SET_EX_INFORMATION {
                    VirtualAddress: addr.cast_mut().with_addr(at(i)),
                    ..Default::default()
                }),
            );
            let bytes = u32::try_from(size_of_val(query.as_slice())).expect("a chunk fits u32");
            // SAFETY: the pseudo handle of this process is always valid, and
            // `query` is `bytes` writable bytes of entries; the call reads the
            // working set, writes nothing through their addresses, and on
            // success has written the `Flags` view of every entry.
            unsafe {
                if QueryWorkingSetEx(GetCurrentProcess(), query.as_mut_ptr().cast(), bytes) == 0 {
                    let e = std::io::Error::last_os_error();
                    return Err(super::refused_by("QueryWorkingSetEx", e));
                }
                for (i, entry) in query.iter().enumerate() {
                    each(at(i)..at(i) + page, entry.VirtualAttributes.Flags);
                }
            }
        }
        Ok(())
    }

    /// Whether working-set flags read by [`page_flags`] are a page's in the
    /// working set and locked there (`Valid`, bit 0, and `Locked`, bit 22).
    pub(super) fn locked(flags: usize) -> bool {
        flags & 1 == 1 && flags >> 22 & 1 == 1
    }

    /// The cpu masks of the machine's cores, and the cpu mask and bytes of
    /// each of its L3 caches.
    type Relations = (Vec<usize>, Vec<(usize, u64)>);

    /// The cpu masks of the machine's cores, and of its L3 caches with their
    /// sizes, from one `GetLogicalProcessorInformationEx` call.
    pub(super) fn processor_relations() -> Result<Relations, OsError> {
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
            // records are; `at` is inside the `bytes` the call wrote, so
            // `record` points at a record the call wrote, and the union
            // member read is the one its `Relationship` names.
            // The fields are read in place: a record may be shorter than the
            // struct, whose union is sized for its largest member.
            let size = unsafe {
                let record = base
                    .add(at)
                    .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
                let (relationship, size) = ((*record).Relationship, (*record).Size);
                if size != 0 && relationship == RelationProcessorCore {
                    cores.push((*record).Anonymous.Processor.GroupMask[0].Mask);
                } else if size != 0 && relationship == RelationCache {
                    let cache = &(*record).Anonymous.Cache;
                    if cache.Level == 3 {
                        caches.push((cache.Anonymous.GroupMask.Mask, u64::from(cache.CacheSize)));
                    }
                }
                size
            };
            if size == 0 {
                return Err(OsError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "a processor information record of size 0",
                )));
            }
            at += size as usize;
        }
        Ok((cores, caches))
    }
}

#[cfg(test)]
mod tests {
    use super::{OsError, Populated};
    #[cfg(target_os = "linux")]
    use std::path::Path;
    use std::path::PathBuf;

    /// A scratch file of this process's own making, removed when the test
    /// ends.
    fn scratch(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("bloomery-os-{name}-{}", std::process::id()));
        let _ = std::fs::remove_file(&p);
        p
    }

    /// `len` zeroed bytes on a page boundary, inside one live mapping: the
    /// span the lock, populate and resident-page calls take.
    struct Page {
        buf: Vec<u8>,
        at: usize,
        len: usize,
    }

    impl Page {
        fn new(len: usize) -> Page {
            let buf = vec![0u8; len + 4096];
            let at = buf.as_ptr().align_offset(4096);
            Page { buf, at, len }
        }

        fn bytes(&mut self) -> &mut [u8] {
            &mut self.buf[self.at..self.at + self.len]
        }

        fn addr(&mut self) -> *mut std::ffi::c_void {
            self.bytes().as_mut_ptr().cast()
        }
    }

    /// `len` bytes of `v`'s spare room on a page boundary, never written: the
    /// buffer a direct read fills.
    fn aligned_uninit(v: &mut Vec<u8>, len: usize) -> &mut [std::mem::MaybeUninit<u8>] {
        v.reserve_exact(len + 4096);
        let spare = v.spare_capacity_mut();
        let at = spare.as_ptr().align_offset(4096);
        &mut spare[at..at + len]
    }

    /// Whether the affinity calls run on this machine: Windows refuses them by
    /// name on a machine of several processor groups, and a test of them then
    /// returns early and says so instead of failing.
    fn affinity_here(test: &str) -> bool {
        #[cfg(windows)]
        if let Err(e) = super::win::one_group() {
            eprintln!("{test}: skipped, {e}");
            return false;
        }
        let _ = test;
        true
    }

    /// One processor group is what a cpu mask names; a machine of more is
    /// refused by name, whatever machine the test runs on.
    #[test]
    fn a_machine_of_several_processor_groups_is_refused() {
        super::one_group_of(1).expect("one group");
        for groups in [2u16, 4] {
            let e = super::one_group_of(groups).expect_err("several groups");
            assert!(
                matches!(&e, OsError::Io(io) if io.kind() == std::io::ErrorKind::Unsupported)
                    && e.to_string()
                        .contains(&format!("{groups} processor groups")),
                "{e}"
            );
        }
    }

    /// The cpus the calling thread may run on: at least one, ascending.
    #[test]
    fn the_mask_names_the_cpus_the_thread_may_run_on() {
        if !affinity_here("the_mask_names_the_cpus_the_thread_may_run_on") {
            return;
        }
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
        if !affinity_here("the_mask_is_the_one_the_caller_sets") {
            return;
        }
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
        if !affinity_here("a_pin_past_the_mask_is_refused") {
            return;
        }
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
        if !affinity_here("a_pin_holds_the_thread_on_its_cpu") {
            return;
        }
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
        if !affinity_here("a_pinned_thread_reads_its_running_cpu") {
            return;
        }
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
        if !affinity_here("floating_widens_the_mask") {
            return;
        }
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
    /// macOS's `F_NOCACHE` owes no alignment, so it has no such clause.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn a_direct_read_owes_the_sector_alignment() {
        use super::FileExt;
        let p = scratch("direct-align");
        std::fs::write(&p, vec![7u8; 8192]).expect("the file is written");
        let file = super::open_direct(&p).expect("the file opens for direct reads");
        let mut span = Page::new(4096);
        let buf = span.bytes();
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
    #[test]
    fn a_direct_read_stops_at_the_end_of_the_file() {
        let p = scratch("direct-eof");
        let data: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&p, &data).expect("the file is written");
        let file = super::open_direct(&p).expect("the file opens for direct reads");
        let mut room = Vec::new();
        let buf = aligned_uninit(&mut room, 8192);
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

    /// A cached read answers from the page cache or not at all: the bytes where the cache holds
    /// them, `false` where it holds none (and still `false` on a second call, so the first started
    /// no read of the device), past the file's end, and on a file that has no such read (procfs).
    /// The scratch file lies beside the test's binary: a build tree is on a disk file system, which
    /// drops its pages, and a temporary directory may be memory.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_cached_read_answers_from_the_page_cache_alone() {
        let exe = std::env::current_exe().expect("this binary");
        let p = exe.with_file_name(format!("cached-read-{}", std::process::id()));
        let bytes: Vec<u8> = (0..3 * 65536u32).map(|i| (i * 31 % 251) as u8).collect();
        std::fs::write(&p, &bytes).expect("the file is written");
        let file = std::fs::File::open(&p).expect("the file opens");
        let _ = std::fs::remove_file(&p);
        let mut buf = vec![0u8; 5000];
        let mut read = |file: &std::fs::File, at: u64| {
            buf.fill(0);
            super::read_cached_at(file, &mut buf, at).map(|held| (held, buf.clone()))
        };
        let (held, got) = read(&file, 65_537).expect("the pages were just written");
        assert!(held, "the page cache holds what was just written");
        assert_eq!(got, bytes[65_537..65_537 + 5000]);
        let (held, _) = read(&file, bytes.len() as u64 - 4999).expect("the tail reads");
        assert!(!held, "one byte past the end is not held");

        file.sync_all().expect("the pages are written out");
        super::fadvise_dontneed(&file, 0, 0).expect("the pages drop");
        for call in 0..2 {
            let (held, _) = read(&file, 65_537).expect("an absent page is no error");
            assert!(!held, "call {call}: the dropped pages are absent");
        }

        let proc = std::fs::File::open("/proc/self/status").expect("procfs");
        let (held, _) = read(&proc, 0).expect("a refused flag is no error");
        assert!(!held, "procfs has no read of the cache alone");
        let e = read(&file, u64::MAX).expect_err("the offset is too big");
        assert!(
            matches!(&e, OsError::Io(io) if io.kind() == std::io::ErrorKind::InvalidInput),
            "{e}"
        );
    }

    /// The platform without such a read answers `false`, whatever the cache holds.
    #[cfg(not(target_os = "linux"))]
    #[test]
    fn a_cached_read_is_never_held_here() {
        let p = scratch("cached");
        std::fs::write(&p, b"bloomery").expect("the file is written");
        let file = std::fs::File::open(&p).expect("the file opens");
        let held = super::read_cached_at(&file, &mut [0u8; 8], 0);
        let _ = std::fs::remove_file(&p);
        assert!(!held.expect("no error"));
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
        // Linux writes out the range: an offset the kernel's offset type
        // cannot hold is refused by name. macOS and Windows sync the whole file,
        // so the range is not read and the call takes it.
        let far = super::sync_range(&file, u64::MAX, 8);
        let _ = std::fs::remove_file(&p);
        #[cfg(target_os = "linux")]
        {
            let e = far.expect_err("the offset is too big");
            assert!(
                matches!(&e, OsError::Io(io) if io.kind() == std::io::ErrorKind::InvalidInput),
                "{e}"
            );
        }
        #[cfg(not(target_os = "linux"))]
        far.expect("the whole file is written out");
    }

    /// The pages of a span are faulted in: by the platform's advice where it
    /// has one, by a read of one byte a page where it has none.
    #[test]
    fn a_span_is_faulted_in() {
        let mut span = Page::new(8192);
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
        let mut span = Page::new(4 << 20);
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
            let (p, map) = mapped("willneed", 5 << 20, 7);
            let covered = super::advise_willneed(&map[100..map.len() - 100]);
            let len = map.len() as u64;
            drop(map);
            let _ = std::fs::remove_file(&p);
            assert_eq!(
                covered.expect("the advice is taken"),
                len,
                "whole pages over the span"
            );
        }
        #[cfg(target_os = "linux")]
        {
            let p = scratch("willneed");
            let len = 5 * (1 << 20) + 123;
            std::fs::write(&p, vec![7u8; len]).expect("the file is written");
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&p)
                .expect("the file opens");
            file.sync_all().expect("the pages are written out");
            // SAFETY: the file is this test's own, and nothing writes it while the mapping lives.
            let map = unsafe { memmap2::Mmap::map(&file) }.expect("the file maps");
            let at = map.as_ptr().cast_mut().cast();
            let pages = len.div_ceil(4096);
            let resident = |vec: &mut Vec<u8>| {
                vec.clear();
                vec.resize(pages, 0);
                // SAFETY: the mapping above holds `len` bytes, and `vec` a byte a page of them.
                unsafe { super::mincore(at, len, vec) }.expect("the pages are counted");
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
            let covered = super::advise_willneed(&map).expect("the advice is taken");
            assert_eq!(covered, (pages * 4096) as u64, "whole pages over the span");
            let t0 = std::time::Instant::now();
            let mut now = resident(&mut vec);
            while now < pages && t0.elapsed() < std::time::Duration::from_secs(10) {
                std::thread::sleep(std::time::Duration::from_millis(5));
                now = resident(&mut vec);
            }
            drop(map);
            let _ = std::fs::remove_file(&p);
            assert_eq!(
                now, pages,
                "the advice queued the file's pages: {before} resident before, {now} of {pages} after"
            );
        }
    }

    /// The absent-page advice queues only what the cache does not hold: an empty span is none; a
    /// mapped file whose every page was read is resident whole and queues nothing (the count the
    /// step hint's cost on a warm cache rests on, `bloomery_gpu`'s page hint); on Linux, once the
    /// cache let go of the file, it queues the dropped pages and they come back. Mutant: a run
    /// queued on every page (queued over a resident span), or the resident count dropped.
    #[cfg(unix)]
    #[test]
    fn absent_advice_queues_only_what_the_cache_lacks() {
        assert_eq!(
            super::advise_absent(&[]).expect("an empty span"),
            super::Absent::default()
        );
        let page = super::page_bytes().expect("the base page") as usize;
        let len = 3 * (1 << 20) + 123;
        let (p, map) = mapped("absent", len, 9);
        let whole = (len.div_ceil(page) * page) as u64;
        let sum: u64 = map.iter().step_by(page).map(|&b| u64::from(b)).sum();
        assert_eq!(sum, 9 * len.div_ceil(page) as u64, "every page is read");
        let warm = super::advise_absent(&map[10..]).expect("the advice is taken");
        assert_eq!(
            warm,
            super::Absent {
                queued: 0,
                resident: whole
            },
            "a span the cache holds whole queues nothing"
        );
        #[cfg(target_os = "linux")]
        {
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&p)
                .expect("the file opens");
            // A page the write left dirty does not drop: write them out first.
            file.sync_all().expect("the pages are written out");
            // The pages are mapped: drop them from the mapping, then from the cache.
            // SAFETY: the whole of the live read-only file mapping, whose bytes no borrow reads.
            unsafe {
                super::advise_mapped(
                    map.as_ptr().cast_mut().cast(),
                    map.len(),
                    super::Advice::DontNeed,
                )
            }
            .expect("the mapping lets go");
            super::fadvise_dontneed(&file, 0, 0).expect("the clean pages drop");
            let cold = super::advise_absent(&map).expect("the advice is taken");
            assert!(
                cold.queued > 0 && cold.queued + cold.resident == whole,
                "the dropped pages are queued and every page is counted once: {cold:?} of {whole}"
            );
            let t0 = std::time::Instant::now();
            let mut again = super::advise_absent(&map).expect("the advice is taken");
            while again.resident < whole && t0.elapsed() < std::time::Duration::from_secs(10) {
                std::thread::sleep(std::time::Duration::from_millis(5));
                again = super::advise_absent(&map).expect("the advice is taken");
            }
            assert_eq!(
                again.resident, whole,
                "the queued pages came back: {again:?}"
            );
        }
        drop(map);
        let _ = std::fs::remove_file(&p);
    }

    /// The kernel's rule for answering `mincore` over a file mapping is the owner, `CAP_FOWNER` or
    /// write access, and a process with none reads every page as resident: the table, the
    /// capability bit read from a `/proc/<pid>/status` text, and a file this process wrote itself
    /// (its owner is the effective user, so it is told the truth). Mutant (FAIL-first, round
    /// q4pagefix): `mincore_answers` returning `true`, or the capability bit read at another
    /// position.
    #[cfg(target_os = "linux")]
    #[test]
    fn mincore_is_answered_to_the_owner_the_capable_and_the_writer_alone() {
        for (owner, fowner, may_write, truth) in [
            (false, false, false, false),
            (true, false, false, true),
            (false, true, false, true),
            (false, false, true, true),
        ] {
            assert_eq!(
                super::mincore_answers(owner, fowner, may_write),
                truth,
                "owner {owner}, CAP_FOWNER {fowner}, may write {may_write}"
            );
        }
        let status =
            |cap_eff: &str| format!("Name:\tx\nCapEff:\t{cap_eff}\nCapBnd:\tffffffffffffffff\n");
        assert!(super::cap_eff_has(&status("0000000000000008"), 3));
        assert!(!super::cap_eff_has(&status("fffffffffffffff7"), 3));
        assert!(
            !super::cap_eff_has("Name:\tx\n", 3),
            "no CapEff line holds none"
        );
        let (p, _map) = mapped("truthful", 4096, 1);
        assert!(
            super::mincore_truthful(&p).expect("this process's own file reads"),
            "the file's owner is told the truth"
        );
        let missing = std::env::temp_dir().join("bloomery-os-no-such-file");
        let e = super::mincore_truthful(&missing).expect_err("a missing file is refused by name");
        assert!(e.to_string().contains("bloomery-os-no-such-file"), "{e}");
        let _ = std::fs::remove_file(&p);
    }

    /// The live kernel agrees with the rule (round q4pagefix, the review's M1): a process that
    /// neither owns a file nor may write it (uid 65534 on a root-owned file of mode 0644) reads
    /// every page of its mapping as resident after the cache let the pages go, where the root
    /// that wrote it reads them as absent, and [`super::mincore_truthful`] says so for that
    /// process. The probe is this test's binary, copied where that user can run it, started as
    /// that user with the file named in the environment; a run that is not root cannot start it
    /// and prints that it did not (the rule's table above is the part that always runs).
    #[cfg(target_os = "linux")]
    #[test]
    fn mincore_lies_to_a_process_the_rule_leaves_out() {
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::process::CommandExt;
        const NAME: &str = "mincore_lies_to_a_process_the_rule_leaves_out";
        const FILE: &str = "BLOOMERY_OS_MINCORE_PROBE";
        let resident = |p: &Path| {
            let file = std::fs::File::open(p).expect("the file opens");
            // SAFETY: the file is this test's own, and nothing writes it while the mapping lives.
            let map = unsafe { memmap2::Mmap::map(&file) }.expect("the file maps");
            let pages = map.len().div_ceil(4096);
            let mut vec = vec![0u8; pages];
            // SAFETY: `map` is a live mapping of whole pages and `vec` holds a byte for each.
            unsafe { super::mincore(map.as_ptr().cast_mut().cast(), map.len(), &mut vec) }
                .expect("the pages are counted");
            (vec.iter().filter(|b| **b & 1 == 1).count(), pages)
        };
        // The probe half: runs as the stranger, reports what it saw on one line, ends.
        if let Ok(path) = std::env::var(FILE) {
            let path = PathBuf::from(path);
            let truthful = super::mincore_truthful(&path).expect("the file reads");
            let (seen, pages) = resident(&path);
            println!("PROBE truthful={truthful} resident={seen} pages={pages}");
            std::process::exit(0);
        }
        // SAFETY: geteuid reads this process's effective user id.
        if unsafe { libc::geteuid() } != 0 {
            eprintln!("{NAME}: not run: starting a probe as another user needs root");
            return;
        }
        let dir = std::env::temp_dir().join(format!("bloomery-os-mincore-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).expect("the directory is made");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).expect("0755");
        let data = dir.join("data");
        std::fs::write(&data, vec![5u8; 1 << 20]).expect("the file is written");
        std::fs::set_permissions(&data, std::fs::Permissions::from_mode(0o644)).expect("0644");
        let probe = dir.join("probe");
        std::fs::copy(std::env::current_exe().expect("this binary"), &probe).expect("the copy");
        let drop_pages = || {
            let file = std::fs::File::open(&data).expect("the file opens");
            file.sync_all().expect("the pages are written out");
            super::fadvise_dontneed(&file, 0, 0).expect("the clean pages drop");
        };
        drop_pages();
        let (root_sees, pages) = resident(&data);
        drop_pages();
        let out = std::process::Command::new(&probe)
            .args([NAME, "--nocapture", "--test-threads=1"])
            .env(FILE, &data)
            .current_dir(&dir)
            .uid(65534)
            .gid(65534)
            .output()
            .expect("the probe starts");
        let said = String::from_utf8_lossy(&out.stdout);
        // The harness prints `test <name> ... ` without a newline before the body runs, so the
        // probe's line follows that text on the same line: take it from its marker on.
        let line = said
            .lines()
            .find_map(|l| l.find("PROBE ").map(|at| &l[at..]))
            .unwrap_or_else(|| {
                panic!(
                    "the probe printed no line: rc {:?}, stdout {said}, stderr {}",
                    out.status,
                    String::from_utf8_lossy(&out.stderr)
                )
            });
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            root_sees < pages,
            "the owner reads the dropped pages as absent: {root_sees} of {pages} resident (a cache that does not drop, as tmpfs, proves nothing)"
        );
        assert_eq!(
            line,
            format!("PROBE truthful=false resident={pages} pages={pages}"),
            "a stranger is told every page is resident, and the rule says so"
        );
    }

    /// The resident pages of a span are counted, a byte a page.
    #[test]
    fn a_span_s_resident_pages_are_counted() {
        let mut span = Page::new(8192);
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
        if !affinity_here("the_l3_groups_cover_the_cpus") {
            return;
        }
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

    /// `f(0) .. f(n - 1)`, each on a thread of its own, all running at once;
    /// their results in that order. The tests' one thread spawn.
    #[cfg(any(target_os = "linux", windows))]
    fn at_once<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        let f = &f;
        std::thread::scope(|scope| {
            let threads: Vec<_> = (0..n).map(|i| scope.spawn(move || f(i))).collect();
            threads
                .into_iter()
                .map(|t| t.join().expect("the thread ends"))
                .collect()
        })
    }

    /// A file of `len` bytes of `byte` and its read-only mapping; the caller
    /// drops the mapping and then removes the file.
    fn mapped(name: &str, len: usize, byte: u8) -> (PathBuf, memmap2::Mmap) {
        let p = scratch(name);
        std::fs::write(&p, vec![byte; len]).expect("the file is written");
        let file = std::fs::File::open(&p).expect("the file opens");
        // SAFETY: the file is this test's own, and nothing writes it while
        // the mapping lives.
        let map = unsafe { memmap2::Mmap::map(&file) }.expect("the file maps");
        (p, map)
    }

    /// The thread count includes the threads this process has started and not
    /// ended; macOS refuses it by name.
    #[test]
    fn the_thread_count_follows_the_threads() {
        #[cfg(any(target_os = "linux", windows))]
        {
            // Every thread is alive while the first one counts: they all wait
            // for the count before they end.
            let (counted, ended) = (std::sync::Barrier::new(4), std::sync::Barrier::new(4));
            let counts = at_once(4, |i| {
                counted.wait();
                let count = (i == 0).then(super::thread_count);
                ended.wait();
                count
            });
            let count = counts[0]
                .as_ref()
                .expect("the first thread counts")
                .as_ref()
                .expect("the threads are counted");
            // The four threads above and the one this test runs on.
            assert!(*count >= 5, "{count} threads counted");
        }
        #[cfg(target_os = "macos")]
        assert!(matches!(
            super::thread_count(),
            Err(OsError::Unsupported {
                call: "readdir(/proc/self/task)"
            })
        ));
    }

    /// Pages are locked and unlocked, and the limit the lock runs under reads.
    #[test]
    fn pages_are_locked_and_unlocked() {
        let mut span = Page::new(4 * 4096);
        let (at, len) = (span.addr(), span.len);
        // SAFETY: the span is the page-aligned allocation above, inside one
        // live mapping; the unlock is of the pages locked.
        unsafe {
            super::lock_pages(at, len).expect("the pages lock");
            super::unlock_pages(at, len).expect("the pages unlock");
        }
        super::lock_limit().expect("the lock's limit reads");
    }

    /// Threads that lock at once all get their pages: on Windows, where each
    /// span is past the room the working set leaves, each raise of it is taken
    /// by the lock that asked for it, not spent by another thread first. On
    /// Linux the spans together take half the soft `RLIMIT_MEMLOCK`, the other
    /// half left to the other tests' locks.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn pages_lock_from_several_threads_at_once() {
        const THREADS: usize = 16;
        #[cfg(windows)]
        let span: usize = 16 << 20;
        #[cfg(target_os = "linux")]
        let span: usize = match super::lock_limit().expect("the lock's limit reads") {
            super::LockLimit::Rlimit {
                soft: Some(soft), ..
            } => {
                let page =
                    usize::try_from(super::page_bytes().expect("the base page")).expect("usize");
                let each = usize::try_from(soft).unwrap_or(usize::MAX) / (2 * THREADS);
                (each / page * page).min(16 << 20)
            }
            _ => 16 << 20,
        };
        if span == 0 {
            println!(
                "SKIP pages_lock_from_several_threads_at_once: RLIMIT_MEMLOCK leaves no page per thread"
            );
            return;
        }
        let mut spans: Vec<Page> = (0..THREADS).map(|_| Page::new(span)).collect();
        let at: Vec<usize> = spans.iter_mut().map(|s| s.addr().addr()).collect();
        let locked = at_once(THREADS, |i| {
            // Starts spread over a few milliseconds, so a thread's first lock
            // can fall between another thread's raise and its retry.
            let start = std::time::Instant::now();
            while start.elapsed() < std::time::Duration::from_micros(200 * i as u64) {
                std::hint::spin_loop();
            }
            // SAFETY: `at[i]` is the start of `spans[i]`, live until the end
            // of the test.
            unsafe { super::lock_pages(at[i] as *const std::ffi::c_void, span) }
        });
        for (i, got) in locked.iter().enumerate() {
            if got.is_ok() {
                // SAFETY: as above; these pages are the ones locked.
                unsafe { super::unlock_pages(at[i] as *const std::ffi::c_void, span) }
                    .expect("the pages unlock");
            }
        }
        for (i, got) in locked.into_iter().enumerate() {
            got.unwrap_or_else(|e| panic!("thread {i}: {e}"));
        }
    }

    /// One lock contract on Linux and Windows: a drop of a range that holds a
    /// locked page is refused (`InvalidInput`, Linux's `EINVAL`) and drops
    /// nothing; an unlock of a range only part of which is locked unlocks that
    /// part and succeeds; and the range then drops. macOS's drop takes a
    /// locked range, so its arm skips the refusal.
    #[test]
    fn a_partly_locked_range_unlocks_and_refuses_a_drop_until_then() {
        let page = usize::try_from(super::page_bytes().expect("the base page")).expect("usize");
        let (p, map) = mapped("lock-contract", 4 * page, 0x3C);
        let at = map.as_ptr().cast::<std::ffi::c_void>();
        // SAFETY: the first two pages and then the whole of the live
        // read-only file mapping.
        let (locked, refused, unlocked, dropped) = unsafe {
            (
                super::lock_pages(at, 2 * page),
                super::drop_mapped_pages(at, 4 * page),
                super::unlock_pages(at, 4 * page),
                super::drop_mapped_pages(at, 4 * page),
            )
        };
        let same = map.iter().all(|&b| b == 0x3C);
        drop(map);
        let _ = std::fs::remove_file(&p);
        locked.expect("the front pages lock");
        #[cfg(not(target_os = "macos"))]
        {
            let e = refused.expect_err("a range with a locked page is not dropped");
            assert!(
                matches!(&e, OsError::Io(io) if io.kind() == std::io::ErrorKind::InvalidInput),
                "{e}"
            );
            #[cfg(target_os = "linux")]
            assert!(e.to_string().contains("madvise(MADV_DONTNEED)"), "{e}");
        }
        #[cfg(target_os = "macos")]
        drop(refused);
        unlocked.expect("a partly locked range unlocks");
        dropped.expect("the unlocked range drops");
        assert!(same, "the file's bytes read through every call");
    }

    /// Dropping a mapped file's pages takes them out of this process (on
    /// Windows its working set, on Linux its page tables, so reading them
    /// again faults) and keeps what they hold: the next read gets the file's
    /// bytes.
    #[test]
    fn dropped_pages_are_read_again() {
        const PAGES: usize = 8;
        let page = usize::try_from(super::page_bytes().expect("the base page")).expect("usize");
        let (p, map) = mapped("drop-mapped", PAGES * page, 0xCD);
        let at = map.as_ptr().cast::<std::ffi::c_void>();
        // Every page in, so a drop that drops nothing leaves them there.
        let read: u64 = map.iter().map(|&b| u64::from(b)).sum();
        assert_eq!(read, 0xCD * (PAGES * page) as u64);
        // SAFETY: the whole of the live read-only file mapping.
        let dropped = unsafe { super::drop_mapped_pages(at, PAGES * page) };
        #[cfg(windows)]
        let resident = {
            let mut vec = [0u8; PAGES];
            // SAFETY: as above, with a byte for each of its pages.
            unsafe { super::mincore(at.cast_mut(), PAGES * page, &mut vec) }
                .expect("the pages are counted");
            vec.iter().filter(|&&b| b & 1 == 1).count()
        };
        #[cfg(target_os = "linux")]
        let before = super::fault_counts(super::FaultScope::Thread).expect("the faults read");
        let same = map.iter().all(|&b| b == 0xCD);
        #[cfg(target_os = "linux")]
        let after = super::fault_counts(super::FaultScope::Thread).expect("the faults read");
        drop(map);
        let _ = std::fs::remove_file(&p);
        dropped.expect("the pages drop");
        #[cfg(windows)]
        assert_eq!(resident, 0, "the pages left the working set");
        #[cfg(target_os = "linux")]
        assert!(
            after.minor + after.major > before.minor + before.major,
            "the read after the drop faulted: {before:?} then {after:?}"
        );
        assert!(same, "the bytes came back");
    }

    /// A path past Windows' classic 260-character limit is renamed and
    /// measured: on Windows the wide path takes the verbatim prefix.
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
    /// refused as one.
    #[test]
    fn a_directory_is_synced() {
        super::sync_dir(&std::env::temp_dir()).expect("the directory syncs");
        let p = scratch("sync-dir");
        std::fs::write(&p, b"a").expect("the file is written");
        let e = super::sync_dir(&p);
        let _ = std::fs::remove_file(&p);
        let e = e.expect_err("a file is no directory");
        assert!(
            matches!(&e, OsError::Io(io) if io.kind() == std::io::ErrorKind::NotADirectory),
            "{e}"
        );
    }

    /// A link's relative target is read from the link's own directory, as
    /// Unix reads it, whatever the working directory holds: a link to a
    /// directory there is a directory link, so it lists.
    #[test]
    fn a_relative_link_names_its_target_from_its_own_directory() {
        if !super::symlinks_or_skip("a_relative_link_names_its_target_from_its_own_directory") {
            return;
        }
        let root = scratch("rel-link");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("real")).expect("the directory is made");
        std::fs::create_dir_all(root.join("links")).expect("the directory is made");
        std::fs::write(root.join("real").join("a"), b"a").expect("the file is written");
        let link = root.join("links").join("real");
        let made = super::symlink(&std::path::Path::new("..").join("real"), &link);
        let listed = std::fs::read_dir(&link).map(|d| d.count());
        let removed = super::remove_symlink(&link);
        let _ = std::fs::remove_dir_all(&root);
        made.expect("the link is made");
        assert_eq!(listed.expect("the link lists its directory"), 1);
        removed.expect("the link is removed");
    }

    /// A link reads as its target, and a link made over an existing name is
    /// refused.
    #[test]
    fn a_symlink_reads_as_its_target() {
        if !super::symlinks_or_skip("a_symlink_reads_as_its_target") {
            return;
        }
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
        let held = super::allocated_bytes(&path);
        let _ = std::fs::remove_file(&path);
        sized.expect("the file is sized");
        assert_eq!(size.expect("the file has a size"), len);
        let held = held.expect("the drive's bytes for the file read");
        assert!(
            held < 1 << 20,
            "{held} bytes held on the drive for a hole of {len}"
        );
        assert_eq!(middle.expect("the hole reads"), 0);
        assert_eq!(last.expect("the last byte reads"), 0);
    }

    /// A link to a directory and a link to a file are each removed as the link,
    /// and what they name stays.
    #[test]
    fn a_symlink_is_removed_and_its_target_stays() {
        if !super::symlinks_or_skip("a_symlink_is_removed_and_its_target_stays") {
            return;
        }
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
    /// pattern refuses it by name, and a refused advice names its call.
    #[test]
    fn mapped_pages_take_advice() {
        use super::Advice;
        let (p, map) = mapped("advise-mapped", 4 * 4096, 0x5A);
        let (at, len) = (map.as_ptr().cast_mut().cast(), map.len());
        let took_over = |len, advice| {
            // SAFETY: the whole of the live read-only file mapping, or a
            // range that wraps the address space, which is refused before any
            // page is touched.
            unsafe { super::advise_mapped(at, len, advice) }
        };
        let took = |advice| took_over(len, advice);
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
            let e = took_over(usize::MAX - 4095, Advice::DontNeed)
                .expect_err("a range that wraps the address space is refused");
            assert!(e.to_string().contains("madvise(MADV_DONTNEED)"), "{e}");
        }
        let same = map.iter().all(|&b| b == 0x5A);
        drop(map);
        let _ = std::fs::remove_file(&p);
        assert!(same, "the file's bytes read again");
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

    /// A span of the mapping is found at its file offset, and a span outside it, straddling its
    /// end or empty is not found; the positioned read of that offset gives the span's bytes.
    #[test]
    fn a_span_of_the_mapping_is_read_at_its_file_offset() {
        let p = scratch("mapped-file");
        let bytes: Vec<u8> = (0..20_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&p, &bytes).expect("the file is written");
        // The span arithmetic reads an address range and the reads read the file, so the file's
        // own bytes in memory stand for the mapping here.
        let map = std::fs::read(&p).expect("the file reads");
        let found = super::MappedFile::new(&map, &p).expect("the file opens for reads");
        let span = &map[4097..9000];
        let at = found.offset_of(span);
        let mut got = vec![0u8; span.len()];
        let read = found.read_exact_at(&mut got, at.unwrap_or(0));
        let elsewhere = [0u8; 16];
        let outcome = (
            at,
            found.offset_of(&map[..1]),
            found.offset_of(&map[bytes.len() - 5..]),
            found.offset_of(&elsewhere),
            found.offset_of(&map[7..7]),
            read.is_ok() && got == span,
        );
        let _ = std::fs::remove_file(&p);
        assert_eq!(
            outcome,
            (Some(4097), Some(0), Some(19_995), None, None, true)
        );
    }

    /// A positioned read past the end of the file is refused by name, with the offset it asked.
    #[test]
    fn a_positioned_read_past_the_end_is_refused_by_name() {
        let p = scratch("mapped-file-short");
        std::fs::write(&p, [7u8; 100]).expect("the file is written");
        // The span arithmetic reads an address range and the reads read the file, so the file's
        // own bytes in memory stand for the mapping here.
        let map = std::fs::read(&p).expect("the file reads");
        let found = super::MappedFile::new(&map, &p).expect("the file opens for reads");
        let mut dst = [0u8; 64];
        let err = found
            .read_exact_at(&mut dst, 80)
            .expect_err("64 bytes from 80 of 100");
        let _ = std::fs::remove_file(&p);
        let text = err.to_string();
        assert!(
            text.contains("20 bytes into a read of 64 at offset 80"),
            "{text}"
        );
    }

    /// Of a job's two memory limits the one that leaves the less room binds,
    /// a tie names the job-wide one, and a job that sets neither has none.
    #[test]
    fn the_job_limit_that_leaves_the_less_room_binds() {
        use super::{JobMemory, binding_job_limit};
        assert_eq!(binding_job_limit(None, None), None);
        let job = JobMemory {
            limit: 10,
            committed: 4,
            whole_job: true,
        };
        let process = JobMemory {
            limit: 8,
            committed: 1,
            whole_job: false,
        };
        assert_eq!(binding_job_limit(Some((10, 4)), None), Some(job));
        assert_eq!(binding_job_limit(None, Some((8, 1))), Some(process));
        assert_eq!(
            binding_job_limit(Some((10, 4)), Some((8, 1))),
            Some(job),
            "6 left beside 7"
        );
        assert_eq!(
            binding_job_limit(Some((10, 4)), Some((8, 2))).map(|m| m.whole_job),
            Some(true),
            "a tie"
        );
        let over = binding_job_limit(Some((10, 4)), Some((8, 9))).expect("a limit");
        assert_eq!(
            (over.whole_job, over.room()),
            (false, 0),
            "a charge over its limit leaves none"
        );
        // The reading itself: Windows reads this process's job, which may set
        // no limit; Linux and macOS have no job objects.
        #[cfg(windows)]
        super::job_memory().expect("the job's limits read");
        #[cfg(unix)]
        assert!(matches!(
            super::job_memory(),
            Err(OsError::Unsupported {
                call: "QueryInformationJobObject"
            })
        ));
    }

    /// A read into 4 GiB or more is one read of at most [`super::MAX_READ`]
    /// bytes, a whole number of 4 KiB sectors, as Linux's `pread` reads; an
    /// unbuffered handle, which refuses a length that is no sector multiple,
    /// takes it too. A read across the end gets the bytes up to it, and a read
    /// of a file past the cap gets the cap, for the caller's loop to go on.
    #[test]
    fn a_read_of_four_gibibytes_takes_a_sector_multiple() {
        const FILE: u64 = 3 << 30;
        const BUF: usize = 4 << 30;
        let p = scratch("read-4g");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&p)
            .expect("the file is made");
        super::set_len_sparse(&file, FILE).expect("the file is sized");
        drop(file);
        let direct = super::open_direct(&p).expect("the file opens for direct reads");
        let mut room = Vec::new();
        let dst = aligned_uninit(&mut room, BUF);
        let tail = super::read_at_uninit(&direct, dst, FILE - 8192);
        let whole = super::read_at_uninit(&direct, dst, 0);
        drop((room, direct));
        let _ = std::fs::remove_file(&p);
        assert_eq!(tail.expect("a read across the end is taken"), 8192);
        assert_eq!(whole.expect("a read of 4 GiB is taken"), super::MAX_READ);
    }

    /// A span written for the first time faults its pages in: the process's
    /// minor count, and on Linux the calling thread's, moves by at least one,
    /// so a count that never moves fails. macOS refuses the thread's count by
    /// name; Windows, which keeps no major and minor split, refuses both.
    #[test]
    fn the_fault_counts_are_counted() {
        use super::{FaultCounts, FaultScope};
        // 64 MiB is past every malloc's mapping threshold, so the span is
        // fresh pages, not heap this process has touched.
        let touched = |scope| -> Result<(FaultCounts, FaultCounts), OsError> {
            let before = super::fault_counts(scope)?;
            std::hint::black_box(vec![1u8; 64 << 20]);
            Ok((before, super::fault_counts(scope)?))
        };
        #[cfg(unix)]
        let moved = |(before, after): (FaultCounts, FaultCounts)| {
            assert!(
                after.minor > before.minor && after.major >= before.major,
                "{before:?} then {after:?}"
            );
        };
        #[cfg(unix)]
        moved(touched(FaultScope::Process).expect("the process's counts read"));
        #[cfg(target_os = "linux")]
        moved(touched(FaultScope::Thread).expect("the thread's counts read"));
        #[cfg(target_os = "macos")]
        assert!(
            matches!(
                touched(FaultScope::Thread),
                Err(OsError::Unsupported {
                    call: "getrusage(RUSAGE_THREAD)"
                })
            ),
            "the thread's count is refused by name"
        );
        #[cfg(windows)]
        for scope in [FaultScope::Process, FaultScope::Thread] {
            assert!(
                matches!(touched(scope), Err(OsError::Unsupported { .. })),
                "{scope:?}"
            );
        }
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

    /// A direct write lands in the file: a whole aligned page written through
    /// the direct handle reads back through a plain one.
    #[test]
    fn a_direct_write_lands_in_the_file() {
        use super::FileExt;
        let p = scratch("direct-write");
        std::fs::write(&p, vec![0u8; 8192]).expect("the file is written");
        let mut span = Page::new(4096);
        let buf = span.bytes();
        buf.fill(9);
        let wrote = super::open_direct_write(&p)
            .map_err(std::io::Error::from)
            .and_then(|file| file.write_all_at(buf, 4096));
        let read = std::fs::read(&p);
        let _ = std::fs::remove_file(&p);
        wrote.expect("a page-aligned direct write is taken");
        let read = read.expect("the file reads back");
        assert!(read[..4096].iter().all(|&b| b == 0), "the first page stays");
        assert!(
            read[4096..].iter().all(|&b| b == 9),
            "the second page is the write"
        );
    }

    /// A private open makes a new file once, opens it again without
    /// creating, and refuses a symbolic link to it.
    #[test]
    fn a_private_open_refuses_a_link() {
        let (file, link) = (scratch("private"), scratch("private-link"));
        let _ = std::fs::remove_file(&link);
        let made = super::open_private(&file, true).map(drop);
        let again = super::open_private(&file, true).map(drop);
        let reopened = super::open_private(&file, false).map(drop);
        let linked = super::symlink(&file, &link);
        let through = super::open_private(&link, false).map(drop);
        let _ = super::remove_symlink(&link);
        let _ = std::fs::remove_file(&file);
        made.expect("a new private file is made");
        let e = again.expect_err("a second create of one name is refused");
        assert!(
            matches!(&e, OsError::Io(e) if e.kind() == std::io::ErrorKind::AlreadyExists),
            "{e}"
        );
        reopened.expect("the file opens again");
        linked.expect("the link is made");
        through.expect_err("a link is refused, not followed");
    }

    /// A read open takes a regular file and nothing else: a folder is no regular file (named so, on Windows too,
    /// where a folder only opens with `FILE_FLAG_BACKUP_SEMANTICS` and would otherwise be a permission error),
    /// a name that is not there is the system's refusal, and a file it opens reads in blocking mode.
    #[test]
    fn a_regular_open_takes_a_file_and_names_a_folder() {
        use super::OpenRefused;
        use std::io::Read;
        let (file, dir) = (scratch("regular"), scratch("regular-dir"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::write(&file, b"bloomery").expect("the file is written");
        std::fs::create_dir(&dir).expect("the folder is made");
        let opened = super::open_regular(&file);
        let folder = super::open_regular(&dir);
        let missing = super::open_regular(&dir.join("not-there"));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_file(&file);
        let mut text = String::new();
        opened
            .expect("a regular file opens")
            .read_to_string(&mut text)
            .expect("it reads");
        assert_eq!(text, "bloomery");
        assert!(matches!(folder, Err(OpenRefused::NotRegular)), "{folder:?}");
        assert!(
            matches!(&missing, Err(OpenRefused::Failed(OsError::Io(e))) if e.kind() == std::io::ErrorKind::NotFound),
            "{missing:?}"
        );
    }

    /// A link is named as a link and never followed, to a file or to a folder (a link made where this process
    /// may make one: `symlinks_or_skip`).
    #[test]
    fn a_regular_open_names_a_link_and_does_not_follow_it() {
        use super::OpenRefused;
        if !super::symlinks_or_skip("a_regular_open_names_a_link_and_does_not_follow_it") {
            return;
        }
        let (file, link, dir, dir_link) = (
            scratch("regular-l"),
            scratch("regular-l-link"),
            scratch("regular-l-dir"),
            scratch("regular-l-dirlink"),
        );
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::write(&file, b"bloomery").expect("the file is written");
        std::fs::create_dir(&dir).expect("the folder is made");
        let made = super::symlink(&file, &link).and(super::symlink(&dir, &dir_link));
        let through = super::open_regular(&link);
        let through_dir = super::open_regular(&dir_link);
        let _ = super::remove_symlink(&link);
        let _ = super::remove_symlink(&dir_link);
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_file(&file);
        made.expect("the links are made");
        assert!(matches!(through, Err(OpenRefused::Symlink)), "{through:?}");
        assert!(
            matches!(through_dir, Err(OpenRefused::Symlink)),
            "{through_dir:?}"
        );
    }

    /// Windows only, and run by nothing yet: a junction (a reparse point that is a name surrogate and needs no
    /// privilege to make) is named as a link, not opened as the folder it leads to. Made with `mklink /J`.
    #[cfg(windows)]
    #[test]
    fn a_regular_open_names_a_junction() {
        use super::OpenRefused;
        let (dir, junction) = (scratch("regular-j-dir"), scratch("regular-j"));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir(&junction);
        std::fs::create_dir(&dir).expect("the folder is made");
        let made = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&junction)
            .arg(&dir)
            .output();
        let through = super::open_regular(&junction);
        let _ = std::fs::remove_dir(&junction);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(made.expect("cmd runs").status.success(), "mklink /J");
        assert!(matches!(through, Err(OpenRefused::Symlink)), "{through:?}");
    }

    /// A pipe in the place of a file does not hold the open: an open that waits for a writer would never return.
    #[cfg(unix)]
    #[test]
    fn a_regular_open_does_not_wait_on_a_pipe() {
        use super::OpenRefused;
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let p = scratch("regular-fifo");
        let c = CString::new(p.as_os_str().as_bytes()).expect("a path with no NUL");
        // SAFETY: `c` is a NUL-terminated path that lives across the call.
        let made = unsafe { libc::mkfifo(c.as_ptr(), 0o600) };
        assert_eq!(made, 0, "the pipe is made");
        let (tx, rx) = std::sync::mpsc::channel();
        let path = p.clone();
        std::thread::spawn(move || {
            let r = super::open_regular(&path).map(drop);
            let _ = tx.send(r);
        });
        let got = rx.recv_timeout(std::time::Duration::from_secs(10));
        let _ = std::fs::remove_file(&p);
        let got = got.expect("the open returned: it did not wait for a writer");
        assert!(matches!(got, Err(OpenRefused::NotRegular)), "{got:?}");
    }

    /// A stamp names the file its path id names, its length, and two times:
    /// the bytes' (which a set modification time moves) and the record's
    /// (which that same set moves to now).
    #[test]
    fn a_stamp_reads_the_two_times_and_the_file() {
        let p = scratch("stamp");
        std::fs::write(&p, b"bloomery").expect("the file is written");
        let old = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1000);
        let set = std::fs::File::options()
            .write(true)
            .open(&p)
            .and_then(|f| f.set_modified(old));
        let stamp = super::file_stamp(&p);
        let id = super::path_id(&p);
        let _ = std::fs::remove_file(&p);
        set.expect("the modification time is set");
        let stamp = stamp.expect("the file is stamped");
        assert_eq!(stamp.id, id.expect("the file has an id"));
        assert_eq!(stamp.len, 8);
        assert_eq!(stamp.modified, (1000, 0), "the bytes' time is the one set");
        assert!(
            stamp.changed.0 > 1000,
            "the record's time is the set's own: {:?}",
            stamp.changed
        );
    }

    /// The online cpus are at least the cpus this process may run on.
    #[test]
    fn the_online_cpus_hold_the_process() {
        let online = super::online_cpus().expect("the cpus are counted");
        let usable = std::thread::available_parallelism().expect("the process's cpus");
        assert!(
            usize::try_from(online).expect("a count fits usize") >= usable.get(),
            "{online} online, {usable} usable"
        );
    }

    /// Busy polling is Linux's: a socket there takes it or the kernel refuses
    /// it, and every other platform refuses it by name.
    #[test]
    fn busy_polling_is_linux_s_alone() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a loopback listener");
        let stream = std::net::TcpStream::connect(listener.local_addr().expect("its address"))
            .expect("a loopback connection");
        let got = super::socket_busy_poll(&stream, 50);
        #[cfg(target_os = "linux")]
        assert!(!matches!(got, Err(OsError::Unsupported { .. })), "{got:?}");
        #[cfg(not(target_os = "linux"))]
        assert!(
            matches!(got, Err(OsError::Unsupported { call }) if call == "SO_BUSY_POLL"),
            "{got:?}"
        );
    }

    /// The route table is Linux's `/proc/net/route`, whose first line is its
    /// header; every other platform refuses it by name.
    #[test]
    fn the_route_table_is_linux_s_alone() {
        let got = super::route_table();
        #[cfg(target_os = "linux")]
        assert!(
            got.as_deref()
                .expect("the table reads")
                .starts_with("Iface"),
            "{got:?}"
        );
        #[cfg(not(target_os = "linux"))]
        assert!(
            matches!(got, Err(OsError::Unsupported { call }) if call == "the IPv4 routing table as text"),
            "{got:?}"
        );
    }

    /// A path read back from its recorded bytes is the path; a path the
    /// platform cannot record is refused by name.
    #[test]
    fn a_path_reads_back_from_its_bytes() {
        let path = std::path::Path::new("models/Inkling-2-Mini/ü.gguf");
        let bytes = super::path_bytes(path).expect("a Unicode path is recorded");
        assert_eq!(
            super::path_from_bytes(bytes).expect("its bytes read back"),
            path
        );
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let odd = std::path::Path::new(std::ffi::OsStr::from_bytes(b"a\xffb"));
            let bytes = super::path_bytes(odd).expect("any path's bytes are recorded");
            assert_eq!(super::path_from_bytes(bytes).expect("they read back"), odd);
        }
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStringExt;
            let odd = std::path::PathBuf::from(std::ffi::OsString::from_wide(&[0x61, 0xd800]));
            super::path_bytes(&odd).expect_err("an unpaired surrogate is refused");
            super::path_from_bytes(b"a\xffb").expect_err("bytes that are not UTF-8 are refused");
        }
    }

    /// Linux arms a child to die with its spawner and the child runs; every
    /// other platform refuses by name.
    #[test]
    fn a_child_dies_with_its_parent_on_linux_alone() {
        let mut cmd = std::process::Command::new(if cfg!(windows) { "cmd" } else { "true" });
        if cfg!(windows) {
            cmd.args(["/C", "exit 0"]);
        }
        let got = super::kill_with_parent(&mut cmd);
        #[cfg(target_os = "linux")]
        {
            got.expect("the child is armed");
            let status = cmd.status().expect("the armed child runs");
            assert!(status.success(), "{status}");
        }
        #[cfg(not(target_os = "linux"))]
        assert!(
            matches!(got, Err(OsError::Unsupported { call }) if call == "prctl(PR_SET_PDEATHSIG)"),
            "{got:?}"
        );
    }

    /// A block the process writes adds its pages to the held count where the
    /// platform counts them, and macOS refuses the read by name.
    #[test]
    fn a_written_block_adds_its_held_pages() {
        const BLOCK: usize = 64 << 20;
        if cfg!(target_os = "macos") {
            assert!(matches!(
                super::held_pages_bytes(),
                Err(OsError::Unsupported { .. })
            ));
            return;
        }
        let before = super::held_pages_bytes().expect("the held pages");
        let block = std::hint::black_box(vec![1u8; BLOCK]);
        let after = super::held_pages_bytes().expect("the held pages");
        assert!(
            after >= before + (BLOCK as u64) / 4 * 3,
            "{before} B before a {BLOCK} B block, {after} B after"
        );
        drop(block);
    }

    /// Anonymous memory reads zeroes at the start; a release of whole pages
    /// reads zeroes there next, leaves every other byte as it was and keeps
    /// the range writable; a range off the page boundaries or past the
    /// memory, and memory of no bytes, are refused by name with nothing
    /// released. Mutants: a release that leaves the bytes (an advice that
    /// keeps them) fails the zero read; one that rounds its range out to
    /// pages fails the neighbours' bytes.
    #[test]
    fn released_anonymous_pages_read_zeroes() {
        let page = usize::try_from(super::page_bytes().expect("the base page")).unwrap();
        let len = 4 * page;
        let m = super::AnonPages::new(len).expect("four pages");
        assert_eq!(m.bytes(), len);
        let base = m.as_ptr();
        let read = || {
            // SAFETY: the four pages are this test's alone and live with `m`;
            // the copy is made before any later call touches them.
            unsafe { std::slice::from_raw_parts(base, len) }.to_vec()
        };
        assert!(read().iter().all(|&b| b == 0), "new memory reads zeroes");
        // SAFETY: as above; no reference to the bytes is held.
        unsafe { std::ptr::write_bytes(base, 0xA5, len) };
        // SAFETY: nothing touches the pages during the call.
        unsafe { m.release(page, 2 * page) }.expect("a release of the middle pages");
        let got = read();
        assert!(
            got[..page].iter().all(|&b| b == 0xA5),
            "the first page kept"
        );
        assert!(
            got[page..3 * page].iter().all(|&b| b == 0),
            "the released pages read zeroes"
        );
        assert!(
            got[3 * page..].iter().all(|&b| b == 0xA5),
            "the last page kept"
        );
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(base.add(page), 0x5A, 2 * page) };
        assert!(
            read()[page..3 * page].iter().all(|&b| b == 0x5A),
            "released pages take writes"
        );
        for (at, n) in [
            (1, page),
            (page, page + 1),
            (3 * page, 2 * page),
            (usize::MAX, page),
        ] {
            // SAFETY: as above; a refused range touches nothing.
            match unsafe { m.release(at, n) } {
                Err(OsError::Io(e)) if e.kind() == std::io::ErrorKind::InvalidInput => {}
                other => panic!("a release of {at}..+{n}: {other:?}"),
            }
        }
        let got = read();
        assert!(
            got[page..3 * page].iter().all(|&b| b == 0x5A)
                && got[..page].iter().all(|&b| b == 0xA5),
            "a refused release left the bytes"
        );
        assert!(matches!(
            super::AnonPages::new(0),
            Err(OsError::Io(e)) if e.kind() == std::io::ErrorKind::InvalidInput
        ));
    }

    /// The host names its CPU: a name with nothing to trim and no NUL.
    #[test]
    fn the_host_names_its_cpu() {
        let name = super::cpu_name().expect("the host's CPU name");
        assert!(
            !name.is_empty() && name.trim() == name && !name.contains('\0'),
            "{name:?}"
        );
    }

    /// A `/proc/cpuinfo` text names its first `model name` (x86), else its
    /// cores' distinct implementer and part pairs (aarch64), and a text that
    /// names neither names nothing (mutant: a fallback name in place of
    /// `None`).
    #[cfg(target_os = "linux")]
    #[test]
    fn cpuinfo_names_a_model_or_its_parts() {
        let x86 = "processor\t: 0\nmodel name\t: AMD Ryzen 9 9950X\n\
                   processor\t: 1\nmodel name\t: AMD Ryzen 9 9950X\n";
        let arm = "processor\t: 0\nCPU implementer\t: 0x41\nCPU part\t: 0xd87\n\
                   processor\t: 1\nCPU implementer\t: 0x41\nCPU part\t: 0xd87\n\
                   processor\t: 2\nCPU implementer\t: 0x41\nCPU part\t: 0xd85\n";
        assert_eq!(
            super::cpuinfo_name(x86).as_deref(),
            Some("AMD Ryzen 9 9950X")
        );
        assert_eq!(
            super::cpuinfo_name(arm).as_deref(),
            Some("0x41:0xd87,0x41:0xd85")
        );
        for text in [
            "",
            "processor: 0\n",
            "model name: \n",
            "CPU implementer: \nCPU part: \n",
        ] {
            assert_eq!(super::cpuinfo_name(text), None, "{text:?}");
        }
    }

    /// Linux names `/dev/shm` as the directory of shared-memory files; macOS
    /// and Windows have none and refuse by name.
    #[test]
    fn the_shared_memory_directory_is_named_or_refused() {
        let got = super::shared_memory_dir();
        #[cfg(target_os = "linux")]
        assert!(
            matches!(got, Ok(dir) if dir == std::path::Path::new("/dev/shm") && dir.is_dir()),
            "{got:?}"
        );
        #[cfg(not(target_os = "linux"))]
        assert!(
            matches!(got, Err(OsError::Unsupported { call }) if call.contains("/dev/shm")),
            "{got:?}"
        );
    }
}
