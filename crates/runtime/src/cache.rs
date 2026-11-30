//! Where the engine keeps what it writes for later runs: `.cache/bloomery/<leaf>` under the user's home folder,
//! or the folder an override variable names. One rule for every store, so the stores agree on an empty value and
//! on a missing home folder.

use std::ffi::OsString;
use std::path::PathBuf;

/// `.cache/bloomery/<leaf>` below the home folder `home` (as `os::home_dir` gives it); `None` for a home folder
/// that is absent or empty.
#[must_use]
pub fn under_home(home: Option<OsString>, leaf: &str) -> Option<PathBuf> {
    home.filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".cache").join("bloomery").join(leaf))
}

/// The folder of the store `leaf`: `over` (the value of the store's override variable) when it is not empty,
/// else [`under_home`].
#[must_use]
pub fn dir(over: Option<OsString>, home: Option<OsString>, leaf: &str) -> Option<PathBuf> {
    over.filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .or_else(|| under_home(home, leaf))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The override wins when it is not empty, the home folder gives `.cache/bloomery/<leaf>` otherwise, and with
    /// neither there is no folder: an empty value is no value, for the override and for the home folder alike.
    #[test]
    fn the_folder_is_the_override_else_below_the_home() {
        let (home, want) = if cfg!(windows) {
            ("C:\\Users\\u", "C:\\Users\\u\\.cache\\bloomery\\leaf")
        } else {
            ("/h", "/h/.cache/bloomery/leaf")
        };
        let of = |over: Option<&str>, home: Option<&str>| {
            dir(over.map(OsString::from), home.map(OsString::from), "leaf")
        };
        assert_eq!(of(None, Some(home)), Some(PathBuf::from(want)));
        assert_eq!(of(Some(""), Some(home)), Some(PathBuf::from(want)));
        assert_eq!(of(Some("/o"), Some(home)), Some(PathBuf::from("/o")));
        assert_eq!(of(Some("/o"), None), Some(PathBuf::from("/o")));
        assert_eq!(of(None, Some("")), None);
        assert_eq!(of(None, None), None);
        assert_eq!(
            under_home(Some(home.into()), "leaf"),
            Some(PathBuf::from(want))
        );
        assert_eq!(under_home(Some("".into()), "leaf"), None);
    }
}
