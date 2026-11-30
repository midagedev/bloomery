//! The user's home folder: the one owner of which variable names it, so the
//! stores below it (the hub cache, the scale and cost stores, the hub token)
//! find it the same way on every platform.

use std::ffi::OsString;

/// The variable an error that asks for a home folder names: `USERPROFILE` on
/// Windows, `HOME` elsewhere.
pub const HOME_VAR: &str = if cfg!(windows) { "USERPROFILE" } else { "HOME" };

/// The user's home folder: `$HOME` when it is set and not empty and, on
/// Windows, `%USERPROFILE%` after it. A Windows desktop session sets only the
/// second, which is the folder `huggingface_hub` puts `~/.cache/huggingface`
/// under, so the token a user saved with `hf auth login` is found. `None`
/// when neither is set; nothing else is guessed.
#[must_use]
pub fn home_dir() -> Option<OsString> {
    pick(
        std::env::var_os("HOME"),
        || std::env::var_os("USERPROFILE"),
        cfg!(windows),
    )
}

/// `home` when it is not empty; else, on `windows` alone, what `profile` gives
/// when that is not empty. `profile` is not called on any other platform.
fn pick(
    home: Option<OsString>,
    profile: impl FnOnce() -> Option<OsString>,
    windows: bool,
) -> Option<OsString> {
    home.filter(|h| !h.is_empty()).or_else(|| {
        if windows {
            profile().filter(|p| !p.is_empty())
        } else {
            None
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn os(s: &str) -> Option<OsString> {
        Some(OsString::from(s))
    }

    /// `pick` on `windows` with the two values, and whether it read the profile.
    fn run(home: Option<&str>, profile: Option<&str>, windows: bool) -> (Option<OsString>, bool) {
        let read = Cell::new(false);
        let got = pick(
            home.and_then(os),
            || {
                read.set(true);
                profile.and_then(os)
            },
            windows,
        );
        (got, read.get())
    }

    /// `HOME` wins where it is set; `USERPROFILE` answers on Windows alone and is not
    /// even read elsewhere; an empty value is an absent one; with neither there is no
    /// home.
    #[test]
    fn the_home_is_home_then_the_profile_on_windows_only() {
        assert_eq!(run(Some("/h"), Some("C:\\u"), false), (os("/h"), false));
        assert_eq!(run(None, Some("C:\\u"), false), (None, false));
        assert_eq!(run(Some(""), Some("C:\\u"), false), (None, false));
        assert_eq!(run(Some("/h"), Some("C:\\u"), true), (os("/h"), false));
        assert_eq!(run(None, Some("C:\\u"), true), (os("C:\\u"), true));
        assert_eq!(run(Some(""), Some("C:\\u"), true), (os("C:\\u"), true));
        assert_eq!(run(Some(""), Some(""), true), (None, true));
        assert_eq!(run(None, None, true), (None, true));
        assert_eq!(run(None, None, false), (None, false));
    }

    /// The name an error gives is the one `home_dir` reads first on this OS.
    #[test]
    fn the_named_variable_is_the_one_this_os_sets() {
        assert_eq!(HOME_VAR, if cfg!(windows) { "USERPROFILE" } else { "HOME" });
    }
}
