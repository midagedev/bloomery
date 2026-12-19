//! Socket options a connection's owner sets.

use std::io;
use std::net::TcpStream;

use crate::OsError;

/// Makes closing `stream` reset the connection: the peer's next read or
/// write fails with a reset, not an orderly end. The way a test stands in for
/// a client that vanishes mid-answer.
pub fn reset_on_close(stream: &TcpStream) -> Result<(), OsError> {
    sys::reset_on_close(stream)
}

/// What a connection's peer has done, as [`peer`] finds it.
#[derive(Debug)]
pub enum Peer {
    /// The connection stands: the peer is quiet or has bytes pending, which stay
    /// to be read.
    Present,
    /// The peer closed its sending side in order and sends nothing more. A peer
    /// that quit looks the same as one that only shut its write side and still
    /// reads, so a caller that waits to answer takes it as gone.
    Closed,
    /// The error that ended the connection: a reset or an abort the peer or the
    /// network caused.
    Failed(std::io::Error),
}

/// Asks what `stream`'s peer has done. Nothing is read: bytes the peer sent
/// stay to be read, and the socket's blocking mode is as it was, so another
/// thread may be reading it meanwhile.
///
/// Unix: the socket's pending error, which the call takes, so a second ask
/// does not find it again, then a non-blocking peek. Windows has no pending
/// error to take, so the call asks whether the socket has anything to report
/// and, if it has, peeks at it: a reset is the peek's error, and every ask
/// reports it.
pub fn peer(stream: &TcpStream) -> Result<Peer, OsError> {
    sys::peer(stream)
}

/// A second handle on the connection `stream` stands for, as
/// [`TcpStream::try_clone`] makes, that no process this one starts holds a copy
/// of.
///
/// Windows: the standard library's clone is inheritable from its creation,
/// and a process created before the handle is made private holds the
/// connection open until that process ends, so the client sees no end of the
/// answer, and then a reset. The clone is made private here, and
/// [`spawn`](crate::spawn) creates no process meanwhile. Unix: a socket is
/// close-on-exec and this is `try_clone`.
pub fn try_clone(stream: &TcpStream) -> io::Result<TcpStream> {
    sys::try_clone(stream)
}

#[cfg(unix)]
mod sys {
    use std::net::TcpStream;
    use std::os::fd::AsRawFd;

    use super::Peer;
    use crate::OsError;

    pub(super) fn peer(stream: &TcpStream) -> Result<Peer, OsError> {
        if let Some(e) = stream.take_error().map_err(OsError::Io)? {
            return Ok(Peer::Failed(e));
        }
        let mut byte = 0u8;
        // SAFETY: the socket is live and `byte` is one writable byte, the length asked.
        let n = unsafe {
            libc::recv(
                stream.as_raw_fd(),
                (&raw mut byte).cast(),
                1,
                libc::MSG_PEEK | libc::MSG_DONTWAIT,
            )
        };
        match n {
            0 => Ok(Peer::Closed),
            1.. => Ok(Peer::Present),
            _ => {
                let e = std::io::Error::last_os_error();
                match e.kind() {
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted => {
                        Ok(Peer::Present)
                    }
                    _ => Ok(Peer::Failed(e)),
                }
            }
        }
    }

    pub(super) fn try_clone(stream: &TcpStream) -> std::io::Result<TcpStream> {
        stream.try_clone()
    }

    pub(super) fn reset_on_close(stream: &TcpStream) -> Result<(), OsError> {
        let linger = libc::linger {
            l_onoff: 1,
            l_linger: 0,
        };
        // SAFETY: the socket is live and `linger` is a value of the stated size.
        let rc = unsafe {
            libc::setsockopt(
                stream.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_LINGER,
                (&raw const linger).cast(),
                size_of::<libc::linger>() as libc::socklen_t,
            )
        };
        if rc != 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }
}

#[cfg(windows)]
mod sys {
    use std::net::TcpStream;
    use std::os::windows::io::AsRawSocket;
    use std::sync::PoisonError;

    use windows_sys::Win32::Foundation::{HANDLE, HANDLE_FLAG_INHERIT, SetHandleInformation};
    use windows_sys::Win32::Networking::WinSock::{
        LINGER, POLLRDNORM, SO_LINGER, SOCKET, SOL_SOCKET, WSAGetLastError, WSAPOLLFD, WSAPoll,
        setsockopt,
    };

    use super::Peer;
    use crate::OsError;

    pub(super) fn try_clone(stream: &TcpStream) -> std::io::Result<TcpStream> {
        let _creating = crate::process::CREATING
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        let clone = stream.try_clone()?;
        // SAFETY: the socket is live for the call; a socket is a kernel handle.
        let ok = unsafe {
            SetHandleInformation(clone.as_raw_socket() as HANDLE, HANDLE_FLAG_INHERIT, 0)
        };
        if ok == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(clone)
    }

    pub(super) fn peer(stream: &TcpStream) -> Result<Peer, OsError> {
        let mut ask = WSAPOLLFD {
            fd: stream.as_raw_socket() as SOCKET,
            events: POLLRDNORM,
            revents: 0,
        };
        // SAFETY: `ask` is one live entry for the call, which waits for nothing.
        let ready = unsafe { WSAPoll(&raw mut ask, 1, 0) };
        if ready < 0 {
            // SAFETY: the call takes no pointer.
            let code = unsafe { WSAGetLastError() };
            return Err(OsError::Io(std::io::Error::from_raw_os_error(code)));
        }
        if ready == 0 {
            return Ok(Peer::Present);
        }
        // Something is ready: bytes, an orderly end or an error. A peek
        // answers at once for each, and says which.
        match stream.peek(&mut [0u8; 1]) {
            Ok(0) => Ok(Peer::Closed),
            Ok(_) => Ok(Peer::Present),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                Ok(Peer::Present)
            }
            Err(e) => Ok(Peer::Failed(e)),
        }
    }

    pub(super) fn reset_on_close(stream: &TcpStream) -> Result<(), OsError> {
        let linger = LINGER {
            l_onoff: 1,
            l_linger: 0,
        };
        // SAFETY: the socket is live and `linger` is a value of the stated size.
        let rc = unsafe {
            setsockopt(
                stream.as_raw_socket() as SOCKET,
                SOL_SOCKET,
                SO_LINGER,
                (&raw const linger).cast(),
                size_of::<LINGER>() as i32,
            )
        };
        if rc != 0 {
            // SAFETY: the call takes no pointer.
            let code = unsafe { WSAGetLastError() };
            return Err(OsError::Io(std::io::Error::from_raw_os_error(code)));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::io::{ErrorKind, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::time::{Duration, Instant};

    /// A connected pair: the client, and the server's side of it.
    fn pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let client = TcpStream::connect(listener.local_addr().expect("addr")).expect("connect");
        let (server, _) = listener.accept().expect("accept");
        server
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("timeout");
        (client, server)
    }

    /// The server's side of a connection that was closed after the option: its
    /// read fails with a reset where an orderly close reads end-of-file.
    #[test]
    fn a_closed_connection_with_the_option_is_a_reset_not_an_end() {
        for reset in [false, true] {
            let (client, mut server) = pair();
            if reset {
                super::reset_on_close(&client).expect("the option");
            }
            drop(client);
            let read = server.read(&mut [0u8; 8]);
            if reset {
                let e = read.expect_err("a reset");
                assert!(
                    matches!(
                        e.kind(),
                        ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted
                    ),
                    "{e}"
                );
            } else {
                assert_eq!(read.expect("an orderly end"), 0);
            }
        }
    }

    /// Waits until `ok` holds, so a test of a state the peer's close brings
    /// about does not race it.
    fn until(what: &str, mut ok: impl FnMut() -> bool) {
        let by = Instant::now() + Duration::from_secs(5);
        while !ok() {
            assert!(Instant::now() < by, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// A quiet peer and one with bytes pending are present, and the check reads
    /// nothing; a peer that closed in order is closed, and one that reset is
    /// failed, as many times as it is asked on Windows.
    #[test]
    fn a_quiet_or_pending_peer_is_present_a_closed_one_is_closed_and_a_reset_one_failed() {
        let (mut client, mut server) = pair();
        assert!(matches!(
            super::peer(&server).expect("ask"),
            super::Peer::Present
        ));
        client.write_all(b"hi").expect("write");
        until("the bytes", || server.peek(&mut [0u8; 1]).is_ok());
        assert!(
            matches!(super::peer(&server).expect("ask"), super::Peer::Present),
            "pending bytes are a client"
        );
        let mut got = [0u8; 2];
        server.read_exact(&mut got).expect("read");
        assert_eq!(&got, b"hi", "the check consumed nothing");
        drop(client);
        until("the end", || server.peek(&mut [0u8; 1]).is_ok());
        // PIN(2026-12-20): an orderly close is Closed (#1392); #742 had it permit an answer.
        assert!(
            matches!(super::peer(&server).expect("ask"), super::Peer::Closed),
            "an orderly close is the peer's end"
        );

        let (mut client, server) = pair();
        client.write_all(b"hi").expect("write");
        until("the bytes", || server.peek(&mut [0u8; 1]).is_ok());
        drop(client);
        assert!(
            matches!(super::peer(&server).expect("ask"), super::Peer::Present),
            "bytes the peer sent before it closed are still to read"
        );

        let (client, server) = pair();
        super::reset_on_close(&client).expect("the option");
        drop(client);
        let mut seen = None;
        until("the reset", || {
            if let super::Peer::Failed(e) = super::peer(&server).expect("ask") {
                seen = Some(e);
            }
            seen.is_some()
        });
        let kind = seen.expect("an error").kind();
        assert!(
            matches!(
                kind,
                ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted
            ),
            "{kind:?}"
        );
        #[cfg(windows)]
        assert!(
            matches!(
                super::peer(&server).expect("ask again"),
                super::Peer::Failed(_)
            ),
            "a reset is reported on every ask"
        );
    }

    /// The clone is the same connection: what either side writes the other
    /// reads, and one end's close does not end the connection while the other
    /// stands.
    #[test]
    fn a_clone_is_the_same_connection() {
        let (mut client, server) = pair();
        let mut clone = super::try_clone(&server).expect("clone");
        clone.write_all(b"ab").expect("write");
        let mut got = [0u8; 2];
        client.read_exact(&mut got).expect("read");
        assert_eq!(&got, b"ab");
        client.write_all(b"cd").expect("write");
        (&server).read_exact(&mut got).expect("read");
        assert_eq!(&got, b"cd");
        drop(server);
        clone.write_all(b"ef").expect("the clone still stands");
        client.read_exact(&mut got).expect("read");
        assert_eq!(&got, b"ef");
    }

    /// The handle `try_clone` returns is private, where the standard
    /// library's is not: the flag is the fact the child test below relies on.
    #[cfg(windows)]
    #[test]
    fn a_clone_is_not_inheritable() {
        use std::os::windows::io::AsRawSocket;
        use windows_sys::Win32::Foundation::{GetHandleInformation, HANDLE, HANDLE_FLAG_INHERIT};
        let inheritable = |s: &TcpStream| {
            let mut flags = 0u32;
            // SAFETY: the socket is live and `flags` is writable.
            let ok = unsafe { GetHandleInformation(s.as_raw_socket() as HANDLE, &raw mut flags) };
            assert_ne!(ok, 0, "the handle's flags");
            flags & HANDLE_FLAG_INHERIT != 0
        };
        let (_client, server) = pair();
        assert!(!inheritable(&super::try_clone(&server).expect("clone")));
    }

    /// The child's side of the test below: the sockets this process holds,
    /// before it has made one.
    #[cfg(windows)]
    #[test]
    fn child_of_the_clone_test_reports_its_sockets() {
        use windows_sys::Win32::Networking::WinSock::{
            SO_TYPE, SOL_SOCKET, WSADATA, WSAStartup, getsockopt,
        };
        if std::env::var_os(CHILD).is_none() {
            return;
        }
        // SAFETY: a writable `WSADATA`; the sockets API must be up to ask.
        unsafe { WSAStartup(0x0202, &mut std::mem::zeroed::<WSADATA>()) };
        let held = (4..65536usize)
            .step_by(4)
            .filter(|&h| {
                let (mut kind, mut len) = (0i32, 4i32);
                // SAFETY: `getsockopt` refuses a value that is no socket.
                let rc = unsafe {
                    getsockopt(h, SOL_SOCKET, SO_TYPE, (&raw mut kind).cast(), &raw mut len)
                };
                rc == 0
            })
            .count();
        println!("{CHILD} {held}");
    }

    #[cfg(windows)]
    const CHILD: &str = "OS_CLONE_TEST_CHILD";

    /// The sockets a child of this test binary holds at its start, counted by
    /// the child.
    #[cfg(windows)]
    fn sockets_a_child_holds() -> usize {
        use std::process::{Command, Stdio};
        let mut command = Command::new(std::env::current_exe().expect("this test binary"));
        command
            .env(CHILD, "1")
            .args([
                "--exact",
                "net::tests::child_of_the_clone_test_reports_its_sockets",
                "--nocapture",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let out = crate::spawn(&mut command)
            .and_then(std::process::Child::wait_with_output)
            .expect("the child");
        let text = String::from_utf8_lossy(&out.stdout);
        text.lines()
            .find_map(|l| l.strip_prefix(CHILD))
            .unwrap_or_else(|| panic!("the child reported nothing: {text}"))
            .trim()
            .parse()
            .expect("a count")
    }

    /// A process created while other threads clone sockets holds none of
    /// them: each child holds what a child holds with no clone in progress.
    #[cfg(windows)]
    #[test]
    fn a_child_started_among_clones_holds_none() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        if std::env::var_os(CHILD).is_some() {
            return;
        }
        let own = sockets_a_child_holds();
        let (_client, server) = pair();
        let server = Arc::new(server);
        let done = Arc::new(AtomicBool::new(false));
        let cloners: Vec<_> = (0..6)
            .map(|_| {
                let (server, done) = (Arc::clone(&server), Arc::clone(&done));
                std::thread::spawn(move || {
                    while !done.load(Ordering::Relaxed) {
                        drop(super::try_clone(&server).expect("clone"));
                    }
                })
            })
            .collect();
        let held: Vec<usize> = (0..40).map(|_| sockets_a_child_holds()).collect();
        done.store(true, Ordering::Relaxed);
        for c in cloners {
            c.join().expect("cloner");
        }
        assert!(
            held.iter().all(|&n| n == own),
            "sockets each child held at its start, a child alone holds {own}: {held:?}"
        );
    }
}
