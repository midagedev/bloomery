//! The slot file: what `POST /slots/0?action=save` writes and `restore` reads.
//!
//! Little-endian throughout:
//!
//! | bytes | field |
//! |---|---|
//! | 8 | [`MAGIC`] |
//! | 4 | [`VERSION`] (u32) |
//! | 4 | `n_vocab` of the server that wrote it (u32) |
//! | 8 | `n_ids`, the slot's positions (u64) |
//! | 4 · `n_ids` | the slot's ids, one u32 per position |
//! | 8 | `n_media`, the image spans among the ids (u64) |
//! | 48 · `n_media` | each span in order: `at` (u64), `len` (u64), the image's sha256 |
//! | rest | the engine's state ([`crate::Engine::save_state`]), to the end of the file |
//!
//! A file of version 1 ([`V1`]) has no `n_media` and no spans: it reads as a
//! slot that holds no image. llama.cpp's sequence file has the same shape
//! (magic, version, the token count, the tokens, then the context state to the
//! end) and keeps an image as its key alone too. A file whose magic, version or
//! vocabulary differs, whose count passes the context, whose id passes the
//! vocabulary, or whose span is empty, overlaps the one before or passes the
//! ids is refused by name before the engine reads a byte.

use std::io::{self, Read, Write};

use crate::cachefile;
use crate::engine::StateError;
use crate::media::{Held, ImageKey, MediaSpan};

/// The file's first eight bytes.
pub(crate) const MAGIC: [u8; 8] = *b"BLMSLOT\0";
/// The layout above. A file of a version other than this and [`V1`] is
/// refused, never read.
pub(crate) const VERSION: u32 = 2;
/// The layout before images: the ids alone.
pub(crate) const V1: u32 = 1;

pub(crate) fn write_u32(w: &mut dyn Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

pub(crate) fn write_u64(w: &mut dyn Write, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

pub(crate) fn read_u32(r: &mut dyn Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

pub(crate) fn read_u64(r: &mut dyn Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

/// `ids` as u32s, in order.
pub(crate) fn write_ids(w: &mut dyn Write, ids: &[u32]) -> io::Result<()> {
    ids.iter().try_for_each(|&id| write_u32(w, id))
}

/// `n` ids, each below `n_vocab`; an id at or past it is refused by position.
pub(crate) fn read_ids(r: &mut dyn Read, n: usize, n_vocab: usize) -> Result<Vec<u32>, StateError> {
    let mut ids = Vec::with_capacity(n);
    for i in 0..n {
        let id = read_u32(r)?;
        if !usize::try_from(id).is_ok_and(|v| v < n_vocab) {
            return Err(StateError::Format(format!(
                "id {id} at position {i} is past the vocabulary of {n_vocab}"
            )));
        }
        ids.push(id);
    }
    Ok(ids)
}

/// The spans `n_ids` ids can hold: each at least one position, after the one
/// before it, and inside the ids. The writer and the reader hold a table to the
/// same rule.
fn check_spans(spans: &[MediaSpan], n_ids: usize) -> Result<(), StateError> {
    let mut free = 0;
    for (i, s) in spans.iter().enumerate() {
        let end = s.at.checked_add(s.len);
        let why = if s.len == 0 {
            "holds no position"
        } else if s.at < free {
            "overlaps the span before it"
        } else if end.is_none_or(|e| e > n_ids) {
            "passes the ids"
        } else {
            free = s.at + s.len;
            continue;
        };
        return Err(StateError::Format(format!(
            "image span {i} (at {}, {} positions) {why}, of {n_ids} positions",
            s.at, s.len
        )));
    }
    Ok(())
}

/// Writes the header: the slot's ids and its image spans.
pub(crate) fn write_header(
    w: &mut dyn Write,
    n_vocab: usize,
    held: &Held,
) -> Result<(), StateError> {
    let vocab = u32::try_from(n_vocab)
        .map_err(|_| StateError::Format(format!("a vocabulary of {n_vocab} passes u32")))?;
    check_spans(&held.media, held.ids.len())?;
    let fits = |n: usize| u64::try_from(n).expect("a length fits u64");
    w.write_all(&MAGIC)?;
    write_u32(w, VERSION)?;
    write_u32(w, vocab)?;
    write_u64(w, fits(held.ids.len()))?;
    write_ids(w, &held.ids)?;
    write_u64(w, fits(held.media.len()))?;
    for s in &held.media {
        write_u64(w, fits(s.at))?;
        write_u64(w, fits(s.len))?;
        w.write_all(&s.key.0)?;
    }
    Ok(())
}

/// Reads the header a file carries: at most `ctx_max` ids, each below
/// `n_vocab`, written by a server of the same vocabulary, and the image spans
/// among them (none in a file of version 1).
pub(crate) fn read_header(
    r: &mut dyn Read,
    n_vocab: usize,
    ctx_max: usize,
) -> Result<Held, StateError> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if magic != MAGIC {
        return Err(StateError::Format(format!(
            "not a slot file: magic {magic:02x?}, a slot file starts with {MAGIC:02x?}"
        )));
    }
    let version = read_u32(r)?;
    if version != VERSION && version != V1 {
        return Err(StateError::Format(format!(
            "slot file version {version}; this server reads versions {V1} and {VERSION}"
        )));
    }
    let vocab = read_u32(r)?;
    if usize::try_from(vocab).ok() != Some(n_vocab) {
        return Err(StateError::Format(format!(
            "the file was saved with a vocabulary of {vocab}; this model's is {n_vocab}"
        )));
    }
    let n = read_u64(r)?;
    let n = usize::try_from(n)
        .ok()
        .filter(|&n| n <= ctx_max)
        .ok_or_else(|| {
            StateError::Format(format!(
                "the file holds {n} positions; the context holds {ctx_max}"
            ))
        })?;
    let ids = read_ids(r, n, n_vocab)?;
    if version == V1 {
        return Ok(Held::from(ids));
    }
    // A span holds a position at least, so no more spans than ids.
    let m = read_u64(r)?;
    let m = usize::try_from(m).ok().filter(|&m| m <= n).ok_or_else(|| {
        StateError::Format(format!("the file holds {m} image spans in {n} positions"))
    })?;
    let mut media = Vec::with_capacity(m);
    for _ in 0..m {
        let at = read_u64(r)?;
        let len = read_u64(r)?;
        let mut key = [0u8; 32];
        r.read_exact(&mut key)?;
        // A value past usize passes the ids, which check_spans names.
        let fit = |v: u64| usize::try_from(v).unwrap_or(usize::MAX);
        media.push(MediaSpan {
            at: fit(at),
            len: fit(len),
            key: ImageKey(key),
        });
    }
    check_spans(&media, n)?;
    Ok(Held { ids, media })
}

/// A writer that counts the bytes it passed on.
pub(crate) struct Counting<T> {
    pub inner: T,
    pub bytes: u64,
}

impl<T> Counting<T> {
    pub(crate) fn new(inner: T) -> Self {
        Counting { inner, bytes: 0 }
    }
}

impl<T: Write> Write for Counting<T> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.bytes += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

impl<T: Read> Read for Counting<T> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.bytes += n as u64;
        Ok(n)
    }
}

/// The names Windows may open as a device whatever directory they are in, each
/// with or without an extension (`NUL.bin` and `NUL.tar.gz` are `NUL`: the
/// stem is what comes before the first dot), in any letter case: the list of
/// Microsoft's "Naming Files, Paths, and Namespaces", and the console handles
/// `CONIN$` and `CONOUT$`.
const WINDOWS_DEVICE_NAMES: &[&str] = &[
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "COM0",
    "COM1",
    "COM2",
    "COM3",
    "COM4",
    "COM5",
    "COM6",
    "COM7",
    "COM8",
    "COM9",
    "COM\u{B9}",
    "COM\u{B2}",
    "COM\u{B3}",
    "LPT0",
    "LPT1",
    "LPT2",
    "LPT3",
    "LPT4",
    "LPT5",
    "LPT6",
    "LPT7",
    "LPT8",
    "LPT9",
    "LPT\u{B9}",
    "LPT\u{B2}",
    "LPT\u{B3}",
    "CONIN$",
    "CONOUT$",
];

/// Whether `name` is one of [`WINDOWS_DEVICE_NAMES`], before its first dot.
fn is_windows_device_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name);
    WINDOWS_DEVICE_NAMES
        .iter()
        .any(|device| stem.eq_ignore_ascii_case(device))
}

/// Whether `name` is a cache file's in the folder the slot files share with them
/// ([`cachefile::SUFFIX`], the restart file's too), in any letter case: `A.BCACHE` is `a.bcache` on
/// macOS and Windows. A slot save under such a name would rename its file over the cache.
pub(crate) fn names_a_cache_file(name: &str) -> bool {
    let (name, suffix) = (name.as_bytes(), cachefile::SUFFIX.as_bytes());
    name.len() >= suffix.len() && name[name.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
}

/// Whether `name` has a `~` with a digit behind it, as the short (8.3) name Windows gives a file
/// beside its own does (`WORK~1.BIN`): a volume that makes such names opens and replaces the file by
/// either, so on Windows the name does not say which file of the folder it is.
pub(crate) fn may_be_a_short_name(name: &str) -> bool {
    name.as_bytes()
        .windows(2)
        .any(|pair| pair[0] == b'~' && pair[1].is_ascii_digit())
}

/// llama.cpp's `fs_validate_filename` without subdirectories: a non-empty base
/// name of at most 255 bytes, no path separator, no control character, none of
/// `: * ? " < > |` nor their look-alikes, no `..`, not `.`, and no leading or
/// trailing space or trailing dot. On Windows a device name
/// ([`WINDOWS_DEVICE_NAMES`]) is no file name either: the open or the rename
/// would reach the device, not a file in the slot folder.
pub(crate) fn valid_filename(name: &str) -> bool {
    if name.is_empty() || name.len() > 255 || (cfg!(windows) && is_windows_device_name(name)) {
        return false;
    }
    let forbidden = |c: char| {
        let u = u32::from(c);
        u <= 0x1F
            || u == 0x7F
            || (0x80..=0x9F).contains(&u)
            || matches!(
                c,
                '\u{FF0E}'
                    | '\u{2215}'
                    | '\u{2216}'
                    | '\u{FFFD}'
                    | '\u{FEFF}'
                    | '/'
                    | '\\'
                    | ':'
                    | '*'
                    | '?'
                    | '"'
                    | '<'
                    | '>'
                    | '|'
            )
    };
    !(name.chars().any(forbidden)
        || name.starts_with(' ')
        || name.ends_with(' ')
        || name.ends_with('.')
        || name.contains(".."))
}

/// The longest name a cache takes, in bytes.
pub(crate) const CACHE_NAME_MAX: usize = 128;

/// The characters of Unicode general category Cf (format), as inclusive
/// ranges (Unicode 16.0): zero-width spaces and joiners, bidi controls, the
/// byte order mark, soft hyphen, tag characters. They print as nothing or
/// reorder what is around them, so two names that read the same may differ.
const FORMAT_CHARS: [(u32, u32); 21] = [
    (0x00AD, 0x00AD),
    (0x0600, 0x0605),
    (0x061C, 0x061C),
    (0x06DD, 0x06DD),
    (0x070F, 0x070F),
    (0x0890, 0x0891),
    (0x08E2, 0x08E2),
    (0x180E, 0x180E),
    (0x200B, 0x200F),
    (0x202A, 0x202E),
    (0x2060, 0x2064),
    (0x2066, 0x206F),
    (0xFEFF, 0xFEFF),
    (0xFFF9, 0xFFFB),
    (0x110BD, 0x110BD),
    (0x110CD, 0x110CD),
    (0x13430, 0x1343F),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0001, 0xE0001),
    (0xE0020, 0xE007F),
];

/// Whether `c` is of category Cf ([`FORMAT_CHARS`]).
fn is_format_char(c: char) -> bool {
    in_ranges(c, &FORMAT_CHARS)
}

/// The invisible characters that are not of category Cf, as inclusive ranges
/// (Unicode 16.0; all Mn, Lo or So): the combining grapheme joiner, the
/// Hangul fillers, the Khmer inherent vowels, the Mongolian and the
/// ordinary variation selectors, the blank Braille pattern. They print as
/// nothing (or as a blank cell), so two names that read the same may differ.
const INVISIBLE_CHARS: [(u32, u32); 10] = [
    (0x034F, 0x034F),
    (0x115F, 0x1160),
    (0x17B4, 0x17B5),
    (0x180B, 0x180D),
    (0x180F, 0x180F),
    (0x2800, 0x2800),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0F),
    (0xFFA0, 0xFFA0),
    (0xE0100, 0xE01EF),
];

/// The characters a composed (NFC) name cannot hold, as inclusive ranges: the
/// combining diacritical marks and the conjoining Hangul jamo (the three
/// blocks). A decomposed `é` (`e` and U+0301) or `한` (three jamo) reads as
/// the composed one and is another string, so two names that read the same
/// would be two caches. The check is one of ranges, not of normalization: no
/// dependency, and a letter that has no composed form is refused with them.
const DECOMPOSED_CHARS: [(u32, u32); 4] = [
    (0x0300, 0x036F),
    (0x1100, 0x11FF),
    (0xA960, 0xA97F),
    (0xD7B0, 0xD7FF),
];

fn in_ranges(c: char, ranges: &[(u32, u32)]) -> bool {
    let u = u32::from(c);
    ranges.iter().any(|&(a, b)| (a..=b).contains(&u))
}

/// Why a name is no cache's ([`valid_cache_name`]): one variant a clause, and
/// the message says it to the client.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NameError {
    /// Empty, or past [`CACHE_NAME_MAX`] bytes.
    Length,
    /// A space (any Unicode white space) at either end.
    Space,
    /// A leading dot.
    LeadingDot,
    /// A format character ([`FORMAT_CHARS`]).
    Format,
    /// An invisible character that is not a format character
    /// ([`INVISIBLE_CHARS`]).
    Invisible,
    /// A combining mark or a conjoining jamo: a name is composed
    /// ([`DECOMPOSED_CHARS`]).
    Decomposed,
    /// Not a base file name ([`valid_filename`]), or a Windows device name.
    Filename,
    /// White space inside the name that is not the space U+0020.
    InnerSpace,
    /// Spelled as an id, `p<digits>` or `s<digits>`.
    IdLike,
}

impl std::fmt::Display for NameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.text())
    }
}

impl NameError {
    /// The rule the name broke, in the words the client reads.
    pub(crate) fn text(&self) -> &'static str {
        match self {
            NameError::Length => "a name is 1 to 128 bytes",
            NameError::Space => "a name has no space at either end",
            NameError::LeadingDot => "a name does not begin with a dot",
            NameError::Format => {
                "a name has no formatting character (zero-width, bidi, U+FEFF, ...)"
            }
            NameError::Invisible => {
                "a name has no invisible character (combining grapheme joiner, Hangul filler, \
                 variation selector, Khmer inherent vowel, blank Braille pattern, ...)"
            }
            NameError::Decomposed => {
                "a name is composed: no combining mark (U+0300 to U+036F) and no conjoining \
                 Hangul jamo, so send it in Unicode normalization form NFC (\"\u{e9}\" as U+00E9, \
                 not \"e\" and U+0301); a letter that has no composed form is not a name"
            }
            NameError::Filename => {
                "a name is a plain file name: no path separator, none of : * ? \" < > |, no \
                 control character, no \"..\", no trailing dot or space, not U+FFFD, no Windows \
                 device name (NUL, CON, COM1, ...)"
            }
            NameError::InnerSpace => {
                "inside a name the only white space is the space U+0020 (no no-break space, \
                 em space, ideographic space or line separator)"
            }
            NameError::IdLike => "a name is not spelled as an id (p<n> or s<n>)",
        }
    }
}

/// The one rule for the name of a cache, which the prompt cache's named states
/// and the cache files' names both follow: 1 to [`CACHE_NAME_MAX`] bytes; no
/// space at either end (any Unicode white space); no leading dot; no format
/// character (every category Cf one, the zero-width joiner and non-joiner
/// included: an emoji sequence joined by ZWJ is not a name); no other invisible
/// character ([`INVISIBLE_CHARS`]); no combining mark and no conjoining jamo
/// ([`DECOMPOSED_CHARS`]: a name is composed, NFC); a base file name
/// ([`valid_filename`]: no separator, no `..`, no reserved character, no
/// control character, not U+FFFD, no trailing dot) that is no Windows device
/// name on any host, since a name made on one machine is a file name on
/// another; inside it no white space but U+0020; and not spelled as an id
/// (`p<digits>`, `s<digits>`), so a name and an id never name two things. The
/// first clause that fails is the error.
pub(crate) fn valid_cache_name(name: &str) -> Result<(), NameError> {
    if name.is_empty() || name.len() > CACHE_NAME_MAX {
        return Err(NameError::Length);
    }
    if name.trim() != name {
        return Err(NameError::Space);
    }
    if name.starts_with('.') {
        return Err(NameError::LeadingDot);
    }
    if name.chars().any(is_format_char) {
        return Err(NameError::Format);
    }
    if name.chars().any(|c| in_ranges(c, &INVISIBLE_CHARS)) {
        return Err(NameError::Invisible);
    }
    if name.chars().any(|c| in_ranges(c, &DECOMPOSED_CHARS)) {
        return Err(NameError::Decomposed);
    }
    if !valid_filename(name) || is_windows_device_name(name) {
        return Err(NameError::Filename);
    }
    if name.chars().any(|c| c.is_whitespace() && c != ' ') {
        return Err(NameError::InnerSpace);
    }
    let digits = name.get(1..).filter(|d| !d.is_empty());
    if matches!(name.as_bytes()[0], b'p' | b's')
        && digits.is_some_and(|d| d.bytes().all(|c| c.is_ascii_digit()))
    {
        return Err(NameError::IdLike);
    }
    Ok(())
}

/// What two cache names are compared by: letter case folded, as the cache keeps names (`Base` and `base` are
/// one name: they are one file on macOS and Windows). A lookup by name stays exact; this is for uniqueness,
/// the one owner of the fold for the cache (`promptcache.rs`), `POST /cache/fork` and the cache files' name
/// lists.
pub(crate) fn cache_name_key(name: &str) -> String {
    name.to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One name rule: each clause of [`valid_cache_name`] refuses what it
    /// names, as its own error, and an ordinary name (any script, inner spaces
    /// and dots, 128 bytes) passes. Mutants, one a clause: the length bounds
    /// (`>` for `>=` at 128, empty allowed), ASCII-only trimming, the leading
    /// dot, the format table (a range dropped), the file-name rule (no
    /// separator, `..`, reserved character, control character, U+FFFD), the
    /// device names, the id spelling.
    #[test]
    fn a_cache_name_follows_one_rule_a_clause_at_a_time() {
        for ok in [
            "base",
            "a",
            "p",
            "s",
            "p1x",
            "sx1",
            "P7",
            "my cache v2",
            "a.b",
            "한국어 캐시",
            "é",
            "console",
            "nulx",
            "com10",
            "x.con",
            "-dash_",
        ] {
            assert_eq!(valid_cache_name(ok), Ok(()), "{ok:?} refused");
        }
        assert_eq!(valid_cache_name(&"x".repeat(128)), Ok(()));
        let long_3_byte = "한".repeat(42);
        assert_eq!(long_3_byte.len(), 126);
        assert_eq!(valid_cache_name(&long_3_byte), Ok(()));
        let clauses: [(NameError, &[&str]); 6] = [
            (
                NameError::Length,
                &["", &"x".repeat(129), &"한".repeat(43), &"é".repeat(65)],
            ),
            (
                NameError::Space,
                &[
                    " a",
                    "a ",
                    "\u{A0}a",
                    "a\u{A0}",
                    "\u{2003}a",
                    "a\u{3000}",
                    "a\u{2028}",
                    "\u{1680}a",
                    " ",
                ],
            ),
            (NameError::LeadingDot, &[".", "..", ".hidden", ".a.b"]),
            (
                NameError::Format,
                &[
                    "a\u{200B}b",
                    "a\u{200D}b",
                    "a\u{200E}b",
                    "a\u{202E}b",
                    "a\u{2066}b",
                    "a\u{FEFF}b",
                    "a\u{AD}b",
                    "a\u{61C}b",
                    "a\u{180E}b",
                    "a\u{1D173}b",
                    "a\u{E0020}b",
                    "a\u{E007F}b",
                    "\u{200B}",
                ],
            ),
            (
                NameError::Filename,
                &[
                    "a/b",
                    "a\\b",
                    "a:b",
                    "a*b",
                    "a?b",
                    "a\"b",
                    "a<b",
                    "a>b",
                    "a|b",
                    "a..b",
                    "trail.",
                    "a\u{0}b",
                    "a\u{1}b",
                    "a\nb",
                    "a\tb",
                    "a\u{7F}b",
                    "a\u{80}b",
                    "a\u{85}b",
                    "a\u{9F}b",
                    "a\u{FFFD}b",
                    "a\u{2215}b",
                    "a\u{FF0E}b",
                    "NUL",
                    "con",
                    "Aux.txt",
                    "COM1",
                    "lpt9.x",
                    "COM\u{B2}",
                ],
            ),
            (
                NameError::IdLike,
                &[
                    "p0",
                    "p7",
                    "p007",
                    "s0",
                    "s12",
                    "p123456789012345678901234567890",
                ],
            ),
        ];
        for (error, names) in clauses {
            for name in names {
                assert_eq!(valid_cache_name(name), Err(error), "{name:?}");
            }
        }
    }

    /// Every clause's message says what it refuses, so a client reads why.
    #[test]
    fn a_name_error_says_its_clause() {
        for (e, part) in [
            (NameError::Length, "1 to 128 bytes"),
            (NameError::Space, "space"),
            (NameError::LeadingDot, "dot"),
            (NameError::Format, "formatting"),
            (NameError::Filename, "plain file name"),
            (NameError::IdLike, "spelled as an id"),
        ] {
            assert!(e.to_string().contains(part), "{e:?}: {e}");
        }
    }

    #[test]
    fn filenames_are_base_names_only() {
        for ok in ["a", "slot-0.bin", "prompt v2.bin", "é.bin", ".hidden"] {
            assert!(valid_filename(ok), "{ok:?} refused");
        }
        let long = "x".repeat(256);
        for bad in [
            "",
            ".",
            "..",
            "a/b",
            "/abs",
            "a\\b",
            "a..b",
            "trail.",
            " lead",
            "trail ",
            "a:b",
            "a*b",
            "a?b",
            "a\"b",
            "a<b",
            "a>b",
            "a|b",
            "a\nb",
            "a\u{7F}b",
            "a\u{85}b",
            "a\u{2215}b",
            "a\u{FF0E}b",
            "a\u{FEFF}b",
            long.as_str(),
        ] {
            assert!(!valid_filename(bad), "{bad:?} accepted");
        }
        assert!(valid_filename(&"x".repeat(255)));
    }

    /// A cache file's name is one that ends as they all do, the restart file's too, in any letter
    /// case; a name that only holds the ending inside is a slot file's. Mutant: the ending compared
    /// with its case.
    #[test]
    fn a_cache_files_name_is_known_by_its_ending() {
        for cache in [
            "work.bcache",
            "restart.bcache",
            "restart-0123456789ab.bcache",
            "WORK.BCACHE",
            "work.bCache",
            ".bcache",
            "\u{e9}.bcache",
        ] {
            assert!(names_a_cache_file(cache), "{cache:?}");
        }
        for slot in [
            "",
            "bcache",
            "work.bcache.bin",
            "work.bcach",
            "work.bin",
            "\u{e9}",
        ] {
            assert!(!names_a_cache_file(slot), "{slot:?}");
        }
    }

    /// A short name's mark is a `~` with a digit behind it, anywhere in the name; a `~` alone, with
    /// anything else behind it, or with the digit before it is none. Mutants: the digit not asked for;
    /// `~1` alone looked for; the end of the stem alone looked at.
    #[test]
    fn a_short_names_mark_is_a_tilde_and_a_digit() {
        for short in [
            "WORK~1.BIN",
            "work~1.bin",
            "RESTAR~2.BCA",
            "WO1A2B~9",
            "A~0",
            "WORK~12.BIN",
            "a.b~3",
            "~~4",
            "\u{e9}~5.bin",
        ] {
            assert!(may_be_a_short_name(short), "{short:?}");
        }
        for file in [
            "",
            "~",
            "work.bin",
            "work.bin~",
            "work~.1",
            "~work",
            "1~a",
            "work~\u{ff11}.bin",
        ] {
            assert!(!may_be_a_short_name(file), "{file:?}");
        }
    }

    /// A Windows device name, with or without an extension, is no slot file
    /// there and an ordinary name elsewhere; a name that only starts or ends
    /// like one is a file everywhere.
    #[test]
    fn a_windows_device_name_is_no_slot_file_on_windows() {
        for device in [
            "NUL",
            "nul",
            "Con",
            "AUX",
            "prn",
            "COM1",
            "com9",
            "COM0",
            "LPT1",
            "lpt0",
            "COM\u{B2}",
            "lpt\u{B3}",
            "NUL.bin",
            "con.tar.gz",
            "aux.txt",
            "COM1.x",
        ] {
            assert_eq!(valid_filename(device), !cfg!(windows), "{device:?}");
        }
        for file in [
            "nulx",
            "console",
            "com10",
            "COM",
            "LPT",
            "lpt1x.bin",
            "a.nul",
            "null",
            "con-1",
            "x.con",
        ] {
            assert!(valid_filename(file), "{file:?} refused");
        }
    }

    fn span(at: usize, len: usize, key: u8) -> MediaSpan {
        MediaSpan {
            at,
            len,
            key: ImageKey([key; 32]),
        }
    }

    /// Seven ids holding two images, the spans 1..3 and 3..6.
    fn imaged() -> Held {
        Held {
            ids: vec![0, 7, 7, 7, 7, 7, 1],
            media: vec![span(1, 2, 4), span(3, 3, 5)],
        }
    }

    fn header(held: &Held) -> Vec<u8> {
        let mut bytes = Vec::new();
        write_header(&mut bytes, 8, held).expect("a header");
        bytes
    }

    fn read(bytes: &[u8]) -> Result<Held, StateError> {
        read_header(&mut &bytes[..], 8, 64)
    }

    /// A header carries the ids and the span table whole, and nothing past
    /// it is read: magic, version, vocabulary and count (24 bytes), four bytes
    /// an id, the span count, 48 bytes a span.
    #[test]
    fn a_header_round_trips_the_ids_and_the_spans() {
        let mut bytes = header(&imaged());
        assert_eq!(bytes.len(), 24 + 4 * 7 + 8 + 48 * 2);
        bytes.extend_from_slice(b"engine");
        let mut r = &bytes[..];
        assert_eq!(read_header(&mut r, 8, 64).expect("a header"), imaged());
        assert_eq!(r, b"engine", "the engine's part is left unread");
        let text = Held::from(vec![1, 2, 3]);
        assert_eq!(header(&text).len(), 24 + 4 * 3 + 8);
        assert_eq!(read(&header(&text)).expect("a header"), text);
    }

    /// A version 1 file is the ids alone: it reads as a slot that holds no
    /// image, and the engine's part starts right after the ids.
    #[test]
    fn a_v1_file_reads_with_no_image() {
        let v2 = header(&imaged());
        let mut v1 = v2[..24 + 4 * 7].to_vec();
        v1[8..12].copy_from_slice(&V1.to_le_bytes());
        v1.extend_from_slice(b"engine");
        let mut r = &v1[..];
        assert_eq!(
            read_header(&mut r, 8, 64).expect("a v1 file"),
            Held::from(imaged().ids)
        );
        assert_eq!(r, b"engine");
        let mut v3 = v2;
        v3[8..12].copy_from_slice(&3u32.to_le_bytes());
        let e = read(&v3).expect_err("version 3").to_string();
        assert!(e.contains("reads versions 1 and 2"), "{e}");
    }

    /// A span that holds no position, overlaps the one before it or passes
    /// the ids is refused by name on the way out and on the way in, as is a
    /// span count past the ids.
    #[test]
    fn a_broken_span_table_is_refused_by_name() {
        for (bad, why) in [
            (span(3, 0, 5), "holds no position"),
            (span(2, 3, 5), "overlaps the span before it"),
            (span(5, 3, 5), "passes the ids"),
        ] {
            let mut held = imaged();
            held.media[1] = bad;
            let e = write_header(&mut Vec::new(), 8, &held)
                .expect_err("the writer refuses the table")
                .to_string();
            assert!(e.contains(why), "{why}: {e}");
            let mut bytes = header(&imaged());
            let at = bytes.len() - 48;
            bytes[at..at + 8].copy_from_slice(&(bad.at as u64).to_le_bytes());
            bytes[at + 8..at + 16].copy_from_slice(&(bad.len as u64).to_le_bytes());
            let e = read(&bytes)
                .expect_err("the reader refuses the table")
                .to_string();
            assert!(e.contains(why), "{why}: {e}");
        }
        let mut bytes = header(&imaged());
        let count = 24 + 4 * 7;
        bytes[count..count + 8].copy_from_slice(&8u64.to_le_bytes());
        let e = read(&bytes).expect_err("8 spans in 7 ids").to_string();
        assert!(e.contains("8 image spans in 7 positions"), "{e}");
        let mut cut = header(&imaged());
        cut.truncate(cut.len() - 1);
        assert!(matches!(read(&cut), Err(StateError::Io(_))), "a cut table");
    }
}

/// The clauses a name rule gained after the first review: composed names, inner white space, invisible
/// characters, the console devices, and the format table pinned range by range.
#[cfg(test)]
#[path = "slotfile_name_tests.rs"]
mod name_tests;
