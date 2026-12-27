//! Bytes from the operating system's random source.

use crate::OsError;

/// Fills `bytes` from the source the operating system keeps for secrets: the clock, the process and
/// the bytes drawn before say nothing of them.
///
/// Linux and macOS: `getentropy`, which opens no file, so a process out of descriptors still draws.
/// Windows: the system's preferred generator (`BCryptGenRandom`).
pub fn random_bytes(bytes: &mut [u8]) -> Result<(), OsError> {
    sys::random_bytes(bytes)
}

#[cfg(unix)]
mod sys {
    use crate::OsError;

    /// The most bytes one `getentropy` call fills.
    const MOST: usize = 256;

    pub(super) fn random_bytes(bytes: &mut [u8]) -> Result<(), OsError> {
        for part in bytes.chunks_mut(MOST) {
            // SAFETY: `part` is live and writable for its length, which is within the call's bound.
            if unsafe { libc::getentropy(part.as_mut_ptr().cast(), part.len()) } != 0 {
                return Err(OsError::Io(std::io::Error::last_os_error()));
            }
        }
        Ok(())
    }
}

#[cfg(windows)]
mod sys {
    use std::io;

    use windows_sys::Win32::Security::Cryptography::{
        BCRYPT_USE_SYSTEM_PREFERRED_RNG, BCryptGenRandom,
    };

    use crate::OsError;

    pub(super) fn random_bytes(bytes: &mut [u8]) -> Result<(), OsError> {
        let len = u32::try_from(bytes.len())
            .map_err(|e| OsError::Io(io::Error::new(io::ErrorKind::InvalidInput, e)))?;
        // SAFETY: `bytes` is live and writable for `len` bytes; no algorithm handle is what the
        // flag asks for.
        let status = unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                bytes.as_mut_ptr(),
                len,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(OsError::Io(io::Error::other(format!(
                "BCryptGenRandom answered NTSTATUS {status:#010x}"
            ))))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::random_bytes;

    /// A draw fills the whole slice and no two are alike. Mutant: a body that answers `Ok` and
    /// writes nothing.
    #[test]
    fn a_draw_fills_the_slice_and_none_repeats() {
        let mut seen = std::collections::HashSet::new();
        for _ in 0..64 {
            let mut bytes = [0u8; 32];
            random_bytes(&mut bytes).expect("the random source");
            assert_ne!(bytes[..16], [0; 16], "the first half is drawn");
            assert_ne!(bytes[16..], [0; 16], "the second half is drawn");
            assert!(seen.insert(bytes), "{bytes:?} came twice");
        }
        let mut long = [0u8; 600];
        random_bytes(&mut long).expect("the random source");
        assert_ne!(long[584..], [0; 16], "a long slice's end is drawn");
        random_bytes(&mut []).expect("no bytes asked, none missing");
    }
}
