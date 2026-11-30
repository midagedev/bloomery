//! The wall clock in the machine's time zone.

use std::time::SystemTime;

use crate::OsError;

/// A time of day.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalTime {
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

/// The time of day `at` is in the machine's time zone, under the zone's rule
/// for that day (summer time included).
///
/// A time before 1970 and one the zone code cannot place are refused.
pub fn local_time(at: SystemTime) -> Result<LocalTime, OsError> {
    let since = at
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_err(|e| invalid(format!("a time before 1970: {e}")))?;
    sys::local_time(since.as_secs())
}

fn invalid(what: String) -> OsError {
    OsError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, what))
}

#[cfg(unix)]
mod sys {
    use super::{LocalTime, invalid};
    use crate::OsError;

    pub(super) fn local_time(secs: u64) -> Result<LocalTime, OsError> {
        let secs = libc::time_t::try_from(secs)
            .map_err(|_| invalid(format!("{secs} s does not fit a time_t")))?;
        // SAFETY: an all-zero tm is a valid value for localtime_r to fill.
        let mut tm: libc::tm = unsafe { std::mem::zeroed() };
        // SAFETY: secs and tm are valid for the call, which fills tm.
        if unsafe { libc::localtime_r(&secs, &mut tm) }.is_null() {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        let part =
            |v: libc::c_int| u8::try_from(v).map_err(|_| invalid(format!("localtime_r gave {v}")));
        Ok(LocalTime {
            hour: part(tm.tm_hour)?,
            minute: part(tm.tm_min)?,
            second: part(tm.tm_sec)?,
        })
    }
}

#[cfg(windows)]
mod sys {
    use windows_sys::Win32::Foundation::{FILETIME, SYSTEMTIME};
    use windows_sys::Win32::System::Time::{FileTimeToSystemTime, SystemTimeToTzSpecificLocalTime};

    use super::{LocalTime, invalid};
    use crate::OsError;

    /// FILETIME ticks (a ten-millionth of a second) from its epoch, 1601-01-01,
    /// to 1970-01-01.
    const UNIX_EPOCH_TICKS: u64 = 116_444_736_000_000_000;

    pub(super) fn local_time(secs: u64) -> Result<LocalTime, OsError> {
        let ticks = secs
            .checked_mul(10_000_000)
            .and_then(|t| t.checked_add(UNIX_EPOCH_TICKS))
            .ok_or_else(|| invalid(format!("{secs} s does not fit a FILETIME")))?;
        let file = FILETIME {
            dwLowDateTime: ticks as u32,
            dwHighDateTime: (ticks >> 32) as u32,
        };
        // SAFETY: SYSTEMTIME is a struct of integers; all-zero bytes are a value.
        let mut utc: SYSTEMTIME = unsafe { std::mem::zeroed() };
        // SAFETY: both pointers are live for the call.
        if unsafe { FileTimeToSystemTime(&raw const file, &raw mut utc) } == 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        // SAFETY: as above.
        let mut local: SYSTEMTIME = unsafe { std::mem::zeroed() };
        // SAFETY: a null zone is the machine's own; both times are live.
        if unsafe {
            SystemTimeToTzSpecificLocalTime(std::ptr::null(), &raw const utc, &raw mut local)
        } == 0
        {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        let part = |v: u16| u8::try_from(v).map_err(|_| invalid(format!("the zone code gave {v}")));
        Ok(LocalTime {
            hour: part(local.wHour)?,
            minute: part(local.wMinute)?,
            second: part(local.wSecond)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, SystemTime};

    use super::local_time;

    /// The seconds into the UTC day of `secs`.
    fn utc_second_of_day(secs: u64) -> i64 {
        i64::try_from(secs % 86_400).expect("a day's seconds fit")
    }

    /// The local time of day differs from the UTC one by a zone offset: a
    /// multiple of fifteen minutes within the offsets the world uses, whatever
    /// zone and day the machine is on.
    #[test]
    fn the_local_time_is_the_utc_time_under_a_zone_offset() {
        for secs in [
            0u64,
            1_700_000_000,
            1_720_000_000,
            1_735_000_000,
            4_000_000_000,
        ] {
            let t = local_time(SystemTime::UNIX_EPOCH + Duration::from_secs(secs)).expect("a time");
            assert!(t.hour < 24 && t.minute < 60 && t.second < 61, "{t:?}");
            let local = i64::from(t.hour) * 3600 + i64::from(t.minute) * 60 + i64::from(t.second);
            let mut offset = local - utc_second_of_day(secs);
            if offset > 14 * 3600 {
                offset -= 86_400;
            }
            if offset < -12 * 3600 {
                offset += 86_400;
            }
            assert_eq!(offset % 900, 0, "{t:?} at {secs}: offset {offset} s");
            assert!(
                (-12 * 3600..=14 * 3600).contains(&offset),
                "{t:?} at {secs}"
            );
        }
    }

    #[test]
    fn a_time_before_1970_is_refused() {
        let before = SystemTime::UNIX_EPOCH - Duration::from_secs(1);
        assert!(local_time(before).is_err());
    }
}
