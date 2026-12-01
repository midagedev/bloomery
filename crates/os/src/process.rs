//! Creating a process.

use std::io;
use std::process::{Child, Command, Output, Stdio};

/// Creates the process `command` describes, as [`Command::spawn`] does.
///
/// Windows: a process is created while no thread of this one duplicates a
/// socket ([`try_clone`](crate::try_clone)), so it inherits none of them.
/// Unix: this is `spawn`.
pub fn spawn(command: &mut Command) -> io::Result<Child> {
    #[cfg(windows)]
    let _creating = CREATING
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    command.spawn()
}

/// Runs `command` to its end and returns what it wrote, as [`Command::output`]
/// does, with the process created through [`spawn`]: its standard input is
/// null and its output and error are captured, whatever `command` set.
pub fn output(command: &mut Command) -> io::Result<Output> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    spawn(command)?.wait_with_output()
}

/// Makes the process `command` creates the leader of a process group of its
/// own, which [`request_stop`](crate::request_stop) can address alone.
///
/// Windows: `CREATE_NEW_PROCESS_GROUP`, which also turns off the child's own
/// Ctrl-C, so a Ctrl-C aimed at this process's console does not reach it. The
/// call sets the command's creation flags to that one flag: the standard
/// library gives no read of flags set before, so they cannot be added to, and a
/// command that needs other flags too sets all of them itself
/// (`CommandExt::creation_flags`, `0x200` among them) instead of calling this.
/// Unix: a stop request names a process, and this changes nothing.
pub fn own_group(command: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        /// `CREATE_NEW_PROCESS_GROUP` of `CreateProcess`.
        const NEW_GROUP: u32 = 0x0000_0200;
        command.creation_flags(NEW_GROUP);
    }
    command
}

/// Held shared while a socket is duplicated and exclusive while a process is
/// created.
#[cfg(windows)]
pub(crate) static CREATING: std::sync::RwLock<()> = std::sync::RwLock::new(());
