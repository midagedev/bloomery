//! Output-language script filter: suppresses or bans tokens whose text carries
//! characters outside the chosen writing systems, at inference time and across
//! every backend. It acts on the tokens the model draws; text a constrained
//! program fixes (forced runs, or a pick whose every allowed id is blocked) is
//! the program's, not the filter's ([`Strength::Hard`]).
//!
//! Each vocabulary is classified once per requested [`ScriptSet`] (never per
//! step):
//! - Special tokens ([`Tokenizer::is_special`]) and stop tokens
//!   ([`Tokenizer::stops`]) are never penalized.
//! - Every ordinary token's raw bytes ([`Tokenizer::piece_bytes`]) are split
//!   into any leading UTF-8 continuation bytes, its complete characters, and
//!   any trailing incomplete UTF-8 prefix.
//! - A token that carries a disallowed character, invalid UTF-8, or a trailing
//!   prefix that cannot complete into any allowed character (for example
//!   `0xE4..=0xE9`, which covers only CJK ideographs, under Korean) enters the
//!   static penalty set ([`CompiledFilter`]).
//! - Tokens starting with UTF-8 continuation bytes (`0x80..=0xBF`) are held
//!   aside as a small continuation table. When the generated stream sits on a
//!   character boundary (`pending` empty), they stay penalized; mid-character
//!   (`pending` non-empty, 1–3 bytes), any continuation that validly extends
//!   `pending` into an allowed character — or cleanly finishes a character that
//!   already paid a soft penalty on its lead byte — is exempted so multi-byte
//!   BPE sequences neither bypass the filter nor break into U+FFFD.
//! - Under [`Strength::Hard`] a stream that stands inside a character keeps only
//!   those exempted continuations: every other id (ASCII, a whole character, a
//!   stop or special id) would cut the character into U+FFFD, and a lead byte the
//!   set allows (`0xE3`, shared by `ㅋ`, `「` and `。`) whose continuations the
//!   set bans left nothing else for the draw to take. Soft leaves such ids alone:
//!   its penalty moves the draw, it never leaves a row with nothing else in it.
//!   A vocabulary with no piece that finishes the character keeps its row.
//! - A sequence the stream left broken (an invalid byte run, a special id or the end
//!   of the generation inside a character) is counted ([`ScriptGuard::cuts`]) and
//!   named by the request's `timings.script_cut` and its finish line.

use std::fmt;
use std::sync::{Arc, Mutex};

use crate::constrain::Bits;
use crate::engine::{Decoder, Tokenizer};
use crate::reasoning::{ThinkEntry, ThinkSplit, ThinkTags};

/// Default soft-bias logit penalty applied to disallowed tokens
/// (see `docs/research/output-lang-filter.md` for the calibration sweep).
pub(crate) const DEFAULT_SOFT_BIAS: f32 = -5.0;

/// How strongly a disallowed token is penalized.
#[derive(Clone, Copy, Debug)]
pub enum Strength {
    /// Adds a finite negative bias (`< 0.0`) to disallowed tokens' logits:
    /// suppresses accidental script mixing while letting explicit foreign-text
    /// requests break through when the model is overwhelmingly confident.
    Soft(f32),
    /// Sets disallowed tokens' logits to `-inf`: a token the model draws from its own
    /// row never carries a character outside the set, and inside a character it never
    /// leaves one cut (only an id that continues it keeps its logit). It is a ban on
    /// the draw, not on the output. Text a constrained program fixes is written as the
    /// program says: forced runs (a schema's keys and literals, a forced call) take their
    /// ids without a row (`Gen::take_lead`, `Gen::plan_span`), and where every id the
    /// program allows here is blocked the program wins and takes one (`Walk::pick`).
    Hard,
}

impl Default for Strength {
    fn default() -> Self {
        Strength::Soft(DEFAULT_SOFT_BIAS)
    }
}

impl PartialEq for Strength {
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Strength::Hard, Strength::Hard) => true,
            (Strength::Soft(a), Strength::Soft(b)) => a.total_cmp(&b).is_eq(),
            (Strength::Hard, Strength::Soft(_)) | (Strength::Soft(_), Strength::Hard) => false,
        }
    }
}

impl Strength {
    /// Parses a CLI flag or API string (`"hard"`, `"-inf"`, or a finite
    /// negative number such as `"-5"`).
    pub(crate) fn parse(raw: &str) -> Result<Strength, String> {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("hard") || s.eq_ignore_ascii_case("-inf") {
            return Ok(Strength::Hard);
        }
        let v: f32 = s.parse().map_err(|_| {
            format!("invalid bias {raw:?}: expected \"hard\" or a finite negative number")
        })?;
        Strength::soft(v)
    }

    /// Builds a finite negative soft bias, refusing `>= 0`, `NaN`, or `-inf`.
    pub(crate) fn soft(bias: f32) -> Result<Strength, String> {
        if bias.is_finite() && bias < 0.0 {
            Ok(Strength::Soft(bias))
        } else {
            Err(format!(
                "bias {bias} must be a finite negative number (or \"hard\" for -inf)"
            ))
        }
    }
}

/// Which portion of a generation the script filter acts on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scope {
    /// Active outside `<think>...</think>` reasoning spans (the default):
    /// reasoning models keep their native thinking quality while the final
    /// answer stays in the requested script.
    #[default]
    Answer,
    /// Active on every generated token, reasoning included.
    All,
}

impl Scope {
    /// Parses `"answer"` or `"all"` (case-insensitive).
    pub(crate) fn parse(raw: &str) -> Result<Scope, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "answer" => Ok(Scope::Answer),
            "all" => Ok(Scope::All),
            _ => Err(format!(
                "invalid scope {raw:?}: expected \"answer\" or \"all\""
            )),
        }
    }

    /// The canonical wire name of this scope.
    #[must_use]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Scope::Answer => "answer",
            Scope::All => "all",
        }
    }
}

/// A set of allowed writing systems beyond ASCII and common symbols.
///
/// ASCII (`U+0000..=U+007F`), common typography, mathematical operators,
/// Greek letters (`α..ω`, `Α..Ω`), arrows, box-drawing characters, emoji, and
/// the letterless unit and number symbols of the CJK blocks (`㎡`, `㎏`, `㉑`)
/// are always allowed regardless of the chosen set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScriptSet(u32);

impl ScriptSet {
    const HANGUL: u32 = 1 << 0;
    const HAN: u32 = 1 << 1;
    const KANA: u32 = 1 << 2;
    const LATIN: u32 = 1 << 3;
    const CYRILLIC: u32 = 1 << 4;
    const ARABIC: u32 = 1 << 5;
    const THAI: u32 = 1 << 6;
    const DEVANAGARI: u32 = 1 << 7;
    const HEBREW: u32 = 1 << 8;
    /// Corner brackets (`「」『』`), angle and double-angle brackets (`〈〉《》`), wave dash
    /// (`〜`), fullwidth tilde (`～`), and Katakana middot (`・`): the marks Korean, Japanese
    /// and Chinese text share.
    const CORNER_BRACKETS: u32 = 1 << 9;
    /// Chinese/Japanese fullwidth and ideographic punctuation (`，`, `。`, `、`, `：`, `（）`, …).
    const CJK_PUNCT: u32 = 1 << 10;

    /// Korean preset: Hangul (with its parenthesized and circled forms) + the marks
    /// Korean text shares with Japanese and Chinese (`「」『』〈〉《》`, `～`), blocking CJK
    /// ideographs (the parenthesized and circled ones included), Japanese kana, Chinese
    /// fullwidth punctuation, and other foreign scripts while keeping ASCII and
    /// math/Greek/emoji/unit symbols.
    pub const KOREAN: ScriptSet = ScriptSet(Self::HANGUL | Self::CORNER_BRACKETS);
    /// Japanese preset: Hiragana, Katakana, Kanji (Han), and CJK punctuation.
    pub(crate) const JAPANESE: ScriptSet =
        ScriptSet(Self::KANA | Self::HAN | Self::CORNER_BRACKETS | Self::CJK_PUNCT);
    /// Chinese preset: Han ideographs and CJK punctuation.
    pub(crate) const CHINESE: ScriptSet =
        ScriptSet(Self::HAN | Self::CORNER_BRACKETS | Self::CJK_PUNCT);

    /// Parses a comma-separated list of language codes or script names
    /// (e.g. `"ko"`, `"ja"`, `"zh"`, `"en"`, `"ko,hanja"`, `"ko,ja"`).
    /// Returns `Ok(None)` for `"off"`, `"none"`, or empty input.
    pub(crate) fn parse_opt(raw: &str) -> Result<Option<ScriptSet>, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("off")
            || trimmed.eq_ignore_ascii_case("none")
        {
            return Ok(None);
        }
        let mut bits = 0u32;
        for part in trimmed.split(',') {
            let name = part.trim().to_ascii_lowercase();
            let add = match name.as_str() {
                "ko" | "korean" => Self::HANGUL | Self::CORNER_BRACKETS,
                "ja" | "jp" | "japanese" => {
                    Self::KANA | Self::HAN | Self::CORNER_BRACKETS | Self::CJK_PUNCT
                }
                "zh" | "cn" | "chinese" => Self::HAN | Self::CORNER_BRACKETS | Self::CJK_PUNCT,
                "en" | "english" | "latin" => Self::LATIN,
                "ru" | "russian" | "cyrillic" => Self::CYRILLIC,
                "ar" | "arabic" => Self::ARABIC,
                "th" | "thai" => Self::THAI,
                "hi" | "hindi" | "devanagari" => Self::DEVANAGARI,
                "he" | "hebrew" => Self::HEBREW,
                "hangul" => Self::HANGUL,
                "han" | "hanja" | "cjk" => Self::HAN,
                "kana" => Self::KANA,
                "cjk_punct" => Self::CJK_PUNCT | Self::CORNER_BRACKETS,
                "" => {
                    return Err(format!(
                        "invalid output language {raw:?}: empty entry in comma-separated list"
                    ));
                }
                other => {
                    return Err(format!(
                        "unknown output language {other:?}: expected ko, ja, zh, en, ru, ar, th, \
                         hi, he, hangul, hanja, kana, cjk_punct, or \"off\""
                    ));
                }
            };
            bits |= add;
        }
        Ok(Some(ScriptSet(bits)))
    }

    /// Whether `ch` is permitted under this script set.
    #[must_use]
    pub(crate) fn allows(self, ch: char) -> bool {
        let cp = u32::from(ch);
        self.allows_any_in(cp, cp)
    }

    /// Whether any valid scalar value in `min..=max` is permitted under this
    /// script set. Every range table excludes the UTF-16 surrogate gap
    /// (`U+D800..=U+DFFF`), so interval overlap is exact and O(1).
    #[must_use]
    fn allows_any_in(self, min: u32, max: u32) -> bool {
        if overlaps(ALWAYS_ALLOWED_RANGES, min, max) {
            return true;
        }
        let b = self.0;
        for &(bit, ranges) in SCRIPT_RANGE_TABLES {
            if (b & bit) != 0 && overlaps(ranges, min, max) {
                return true;
            }
        }
        false
    }

    /// Returns a canonical comma-separated name for diagnostics and settings.
    #[must_use]
    pub(crate) fn describe(self) -> String {
        if self == Self::KOREAN {
            return "ko".to_owned();
        }
        if self == Self::JAPANESE {
            return "ja".to_owned();
        }
        if self == Self::CHINESE {
            return "zh".to_owned();
        }
        if self.0 == Self::LATIN {
            return "en".to_owned();
        }
        let mut parts = Vec::new();
        let b = self.0;
        if (b & Self::KOREAN.0) == Self::KOREAN.0 {
            parts.push("ko");
        } else if (b & Self::HANGUL) != 0 {
            parts.push("hangul");
        }
        if (b & Self::HAN) != 0 {
            parts.push("hanja");
        }
        if (b & Self::KANA) != 0 {
            parts.push("kana");
        }
        if (b & Self::LATIN) != 0 {
            parts.push("latin");
        }
        if (b & Self::CYRILLIC) != 0 {
            parts.push("cyrillic");
        }
        if (b & Self::ARABIC) != 0 {
            parts.push("arabic");
        }
        if (b & Self::THAI) != 0 {
            parts.push("thai");
        }
        if (b & Self::DEVANAGARI) != 0 {
            parts.push("devanagari");
        }
        if (b & Self::HEBREW) != 0 {
            parts.push("hebrew");
        }
        if (b & Self::CJK_PUNCT) != 0 {
            parts.push("cjk_punct");
        }
        parts.join(",")
    }
}

/// Complete configuration for an active output-language script filter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScriptFilter {
    /// Allowed writing systems.
    pub scripts: ScriptSet,
    /// Soft negative bias or hard `-inf` ban.
    pub strength: Strength,
    /// Whether the filter pauses inside `<think>...</think>` spans.
    pub scope: Scope,
}

impl ScriptFilter {
    /// Builds a filter over `scripts` with the default soft bias (`-5.0`) and
    /// answer-only scope.
    #[must_use]
    pub fn new(scripts: ScriptSet) -> ScriptFilter {
        ScriptFilter {
            scripts,
            strength: Strength::default(),
            scope: Scope::default(),
        }
    }

    /// Sets the suppression strength.
    #[must_use]
    pub fn with_strength(mut self, strength: Strength) -> ScriptFilter {
        self.strength = strength;
        self
    }
}

fn overlaps(ranges: &[(u32, u32)], min: u32, max: u32) -> bool {
    ranges.iter().any(|&(lo, hi)| lo <= max && hi >= min)
}

/// Language-neutral characters always allowed regardless of script policy:
/// ASCII, Latin-1 non-letter symbols (`±`, `×`, `÷`, `°`, `·`, …), Greek
/// letters for math/science (`α..ω`, `Α..Ω`), general punctuation, math and
/// technical symbols, arrows, box drawing, emoji, the Won sign (`₩`, `￦`), and
/// the letterless symbols of the CJK blocks: circled numbers past twenty,
/// squared unit abbreviations (`㎡`, `㎏`, `㎞`, `㏄`, …) and the partnership,
/// limited-liability and gal signs. These carry no letter of a writing system, and
/// text in every language writes them (`84㎡`).
const ALWAYS_ALLOWED_RANGES: &[(u32, u32)] = &[
    (0x0000, 0x007F),   // ASCII
    (0x00A0, 0x00BF),   // Latin-1 symbols & punctuation (NBSP, °, ±, ·, «, », …)
    (0x00D7, 0x00D7),   // ×
    (0x00F7, 0x00F7),   // ÷
    (0x0370, 0x03FF),   // Greek & Coptic (math/science symbols α, β, π, Σ, Ω, …)
    (0x2000, 0x2BFF),   // General Punctuation, Currency (₩), Arrows, Math, Box Drawing, Dingbats
    (0x3248, 0x325F), // Circled numbers on black square (10..80), partnership sign, circled 21..35
    (0x32B1, 0x32BF), // Circled numbers 36..50
    (0x32CC, 0x32CF), // Squared Hg, erg, eV; limited liability sign
    (0x3371, 0x337A), // Squared hPa, da, AU, bar, oV, pc, dm, dm², dm³, IU
    (0x3380, 0x33DF), // Squared SI and CGS unit abbreviations (㎏, ㎡, ㎞, ㏄, …)
    (0x33FF, 0x33FF), // Square gal
    (0xFE00, 0xFE0F), // Variation Selectors (emoji presentation)
    (0xFFE6, 0xFFE6), // Fullwidth Won sign ￦
    (0x1D400, 0x1D7FF), // Mathematical Alphanumeric Symbols
    (0x1F000, 0x1FAFF), // Emoji & Pictographs
];

const HANGUL_RANGES: &[(u32, u32)] = &[
    (0x1100, 0x11FF), // Hangul Jamo
    (0x3130, 0x318F), // Hangul Compatibility Jamo (ㄱ..ㅎ, ㅏ..ㅣ)
    (0x3200, 0x321E), // Parenthesized Hangul and Korean characters (㈀..㈞, ㈜)
    (0x3260, 0x327F), // Circled Hangul and Korean characters (㉠..㉾), Korean standard symbol ㉿
    (0xA960, 0xA97F), // Hangul Jamo Extended-A
    (0xAC00, 0xD7A3), // Hangul Syllables (가..힣)
    (0xD7B0, 0xD7FF), // Hangul Jamo Extended-B
];

const HAN_RANGES: &[(u32, u32)] = &[
    (0x2E80, 0x2FDF),   // CJK Radicals Supplement & Kangxi Radicals
    (0x3100, 0x312F),   // Bopomofo
    (0x31A0, 0x31BF),   // Bopomofo Extended
    (0x31C0, 0x31EF),   // CJK Strokes
    (0x3220, 0x3247),   // Parenthesized ideographs (㈠..㉃, ㈱), circled ideographs question..koto
    (0x3280, 0x32B0),   // Circled ideographs (㊀..㊰)
    (0x32C0, 0x32CB),   // Telegraph symbols for the months (㋀..㋋)
    (0x32FF, 0x32FF),   // Square era name Reiwa (㋿)
    (0x3358, 0x3370),   // Telegraph symbols for the hours (㍘..㍰)
    (0x337B, 0x337F),   // Square era names Heisei..Meiji (㍻..㍾) and corporation (㍿)
    (0x33E0, 0x33FE),   // Telegraph symbols for the days (㏠..㏾)
    (0x3400, 0x4DBF),   // CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),   // CJK Unified Ideographs
    (0xF900, 0xFAFF),   // CJK Compatibility Ideographs
    (0x20000, 0x2FA1F), // CJK Extensions B–F & Compatibility Supplement
    (0x30000, 0x323AF), // CJK Extensions G–I
];

const KANA_RANGES: &[(u32, u32)] = &[
    (0x3040, 0x309F), // Hiragana
    (0x30A0, 0x30FF), // Katakana
    (0x31F0, 0x31FF), // Katakana Phonetic Extensions
    (0x32D0, 0x32FE), // Circled Katakana (㋐..㋾)
    (0x3300, 0x3357), // Square Katakana words (㌀..㍗)
    (0xFF65, 0xFF9F), // Halfwidth Katakana
];

const LATIN_EXT_RANGES: &[(u32, u32)] = &[
    (0x00C0, 0x00D6),
    (0x00D8, 0x00F6),
    (0x00F8, 0x024F), // Latin-1 letters, Latin Extended-A/B
    (0x1E00, 0x1EFF), // Latin Extended Additional
];

const CYRILLIC_RANGES: &[(u32, u32)] = &[(0x0400, 0x052F), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)];

const ARABIC_RANGES: &[(u32, u32)] = &[
    (0x0600, 0x06FF),
    (0x0750, 0x077F),
    (0x08A0, 0x08FF),
    (0xFB50, 0xFDFF),
    (0xFE70, 0xFEFF),
];

const THAI_RANGES: &[(u32, u32)] = &[(0x0E00, 0x0E7F)];
const DEVANAGARI_RANGES: &[(u32, u32)] = &[(0x0900, 0x097F)];
const HEBREW_RANGES: &[(u32, u32)] = &[(0x0590, 0x05FF)];

/// Marks Korean, Japanese and Chinese text share: angle and double-angle brackets
/// (`〈〉《》`, Korean titles), corner brackets (`「」『』`), wave dash (`〜`), middot
/// (`・`), and the fullwidth tilde (`～`, Korean ranges: `1～3`).
const CORNER_BRACKET_RANGES: &[(u32, u32)] = &[
    (0x3008, 0x300F),
    (0x301C, 0x301C),
    (0x30FB, 0x30FB),
    (0xFF5E, 0xFF5E),
];

/// CJK fullwidth and ideographic punctuation (`　`, `、`, `。`, `【】`,
/// `，`, `：`, `；`, `？`, `！`, `（）`, …). The shared marks of
/// [`CORNER_BRACKET_RANGES`] are not repeated here: every range has one owner.
const CJK_PUNCT_RANGES: &[(u32, u32)] = &[
    (0x3000, 0x3007),
    (0x3010, 0x301B),
    (0x301D, 0x303F),
    (0xFE10, 0xFE1F),
    (0xFE30, 0xFE6F),
    (0xFF01, 0xFF5D),
    (0xFF5F, 0xFF64),
];

const SCRIPT_RANGE_TABLES: &[(u32, &[(u32, u32)])] = &[
    (ScriptSet::HANGUL, HANGUL_RANGES),
    (ScriptSet::HAN, HAN_RANGES),
    (ScriptSet::KANA, KANA_RANGES),
    (ScriptSet::LATIN, LATIN_EXT_RANGES),
    (ScriptSet::CYRILLIC, CYRILLIC_RANGES),
    (ScriptSet::ARABIC, ARABIC_RANGES),
    (ScriptSet::THAI, THAI_RANGES),
    (ScriptSet::DEVANAGARI, DEVANAGARI_RANGES),
    (ScriptSet::HEBREW, HEBREW_RANGES),
    (ScriptSet::CORNER_BRACKETS, CORNER_BRACKET_RANGES),
    (ScriptSet::CJK_PUNCT, CJK_PUNCT_RANGES),
];

/// Expected UTF-8 sequence length from a lead byte, or 0 if not a valid lead byte.
fn utf8_lead_len(b: u8) -> usize {
    match b {
        0x00..=0x7F => 1,
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => 0,
    }
}

/// Whether `b` is a UTF-8 continuation byte (`10xxxxxx`).
fn is_utf8_cont(b: u8) -> bool {
    (b & 0xC0) == 0x80
}

/// Exact inclusive Unicode scalar range `[min, max]` reachable by completing a
/// valid 1..=3 byte incomplete UTF-8 prefix; `None` if `prefix` is not a valid
/// incomplete UTF-8 prefix.
fn utf8_prefix_range(prefix: &[u8]) -> Option<(u32, u32)> {
    match *prefix {
        [b0] => match b0 {
            0xC2..=0xDF => {
                let min = u32::from(b0 & 0x1F) << 6;
                Some((min, min | 0x3F))
            }
            0xE0 => Some((0x0800, 0x0FFF)),
            0xE1..=0xEC | 0xEE..=0xEF => {
                let min = u32::from(b0 & 0x0F) << 12;
                Some((min, min | 0x0FFF))
            }
            0xED => Some((0xD000, 0xD7FF)),
            0xF0 => Some((0x1_0000, 0x3_FFFF)),
            0xF1..=0xF3 => {
                let min = u32::from(b0 & 0x07) << 18;
                Some((min, min | 0x3_FFFF))
            }
            0xF4 => Some((0x10_0000, 0x10_FFFF)),
            _ => None,
        },
        [b0, b1] if is_utf8_cont(b1) => match b0 {
            0xE0 if b1 >= 0xA0 => {
                let min = u32::from(b1 & 0x3F) << 6;
                Some((min, min | 0x3F))
            }
            0xED if b1 <= 0x9F => {
                let min = (0xD << 12) | (u32::from(b1 & 0x3F) << 6);
                Some((min, min | 0x3F))
            }
            0xE1..=0xEC | 0xEE..=0xEF => {
                let min = (u32::from(b0 & 0x0F) << 12) | (u32::from(b1 & 0x3F) << 6);
                Some((min, min | 0x3F))
            }
            0xF0 if b1 >= 0x90 => {
                let min = u32::from(b1 & 0x3F) << 12;
                Some((min, min | 0x0FFF))
            }
            0xF4 if b1 <= 0x8F => {
                let min = (4 << 18) | (u32::from(b1 & 0x3F) << 12);
                Some((min, min | 0x0FFF))
            }
            0xF1..=0xF3 => {
                let min = (u32::from(b0 & 0x07) << 18) | (u32::from(b1 & 0x3F) << 12);
                Some((min, min | 0x0FFF))
            }
            _ => None,
        },
        [b0, b1, b2] if is_utf8_cont(b1) && is_utf8_cont(b2) => {
            let valid = match b0 {
                0xF0 => b1 >= 0x90,
                0xF1..=0xF3 => true,
                0xF4 => b1 <= 0x8F,
                _ => false,
            };
            if !valid {
                return None;
            }
            let min = (u32::from(b0 & 0x07) << 18)
                | (u32::from(b1 & 0x3F) << 12)
                | (u32::from(b2 & 0x3F) << 6);
            Some((min, min | 0x3F))
        }
        _ => None,
    }
}

/// Whether `prefix` (1..=3 bytes) can complete into at least one `char`
/// allowed by `scripts`.
fn prefix_can_allow(prefix: &[u8], scripts: ScriptSet) -> bool {
    utf8_prefix_range(prefix).is_some_and(|(min, max)| scripts.allows_any_in(min, max))
}

/// Inspects a byte slice starting on a UTF-8 character boundary: returns `true`
/// if any complete character is disallowed, if any invalid UTF-8 byte sequence
/// occurs, or if a trailing incomplete UTF-8 prefix cannot complete into any
/// allowed character.
fn tail_is_bad(bytes: &[u8], scripts: ScriptSet) -> bool {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.chars().any(|ch| !scripts.allows(ch)),
        Err(e) => {
            let valid = e.valid_up_to();
            if valid > 0 {
                let prefix = std::str::from_utf8(&bytes[..valid])
                    .expect("utf8::valid_up_to guarantees valid UTF-8");
                if prefix.chars().any(|ch| !scripts.allows(ch)) {
                    return true;
                }
            }
            match e.error_len() {
                Some(_) => true, // invalid UTF-8 byte sequence
                None => !prefix_can_allow(&bytes[valid..], scripts),
            }
        }
    }
}

/// One token whose raw piece starts with 1..=3 UTF-8 continuation bytes
/// (`0x80..=0xBF`).
#[derive(Clone, Copy, Debug)]
struct ContToken {
    id: u32,
    lead: [u8; 3],
    lead_len: u8,
    has_rest: bool,
    rest_bad: bool,
}

impl ContToken {
    /// Whether this token is exempted from penalty when the stream currently
    /// holds incomplete UTF-8 prefix `pending` (1..=3 bytes).
    fn exempt_for(&self, pending: &[u8], scripts: ScriptSet, already_disallowed: bool) -> bool {
        if self.rest_bad {
            return false;
        }
        let expected = utf8_lead_len(pending[0]);
        if expected <= pending.len() {
            return false;
        }
        let need = expected - pending.len();
        let lead_len = usize::from(self.lead_len);
        if lead_len > need {
            return false;
        }
        let mut buf = [0u8; 4];
        let p = pending.len();
        buf[..p].copy_from_slice(pending);
        buf[p..p + lead_len].copy_from_slice(&self.lead[..lead_len]);
        let combined = &buf[..p + lead_len];
        if lead_len < need {
            if self.has_rest {
                return false;
            }
            if already_disallowed {
                utf8_prefix_range(combined).is_some()
            } else {
                prefix_can_allow(combined, scripts)
            }
        } else {
            let Ok(s) = std::str::from_utf8(combined) else {
                return false;
            };
            let Some(ch) = s.chars().next() else {
                return false;
            };
            already_disallowed || scripts.allows(ch)
        }
    }
}

/// Precomputed per-vocabulary script classification for one [`ScriptSet`].
/// Built once on first use and shared across every request of the server.
pub(crate) struct CompiledFilter {
    scripts: ScriptSet,
    /// Bitset of statically disallowed tokens (including continuation tokens
    /// when `pending` is empty).
    bad_bits: Bits,
    /// Sorted list of ids set in `bad_bits`, for fast application to a logit row.
    bad_ids: Vec<u32>,
    /// Tokens starting with 1..=3 UTF-8 continuation bytes.
    continuations: Vec<ContToken>,
}

impl CompiledFilter {
    /// Scans `tok` once and builds the filter tables for `scripts`.
    pub(crate) fn build(tok: &dyn Tokenizer, scripts: ScriptSet) -> CompiledFilter {
        let n = tok.n_vocab();
        let stops = tok.stops();
        let mut bad_bits = Bits::new(n);
        let mut bad_ids = Vec::new();
        let mut continuations = Vec::new();

        for id in 0..n {
            let id32 = u32::try_from(id).expect("a vocabulary fits u32");
            if tok.is_special(id32) || stops.contains(&id32) {
                continue;
            }
            let bytes = tok.piece_bytes(id32);
            if bytes.is_empty() {
                continue;
            }
            let lead_cont = bytes.iter().take_while(|&&b| is_utf8_cont(b)).count();
            if lead_cont == 0 {
                if tail_is_bad(&bytes, scripts) {
                    bad_bits.set(id);
                    bad_ids.push(id32);
                }
            } else {
                // Always disallowed on a clean character boundary (invalid UTF-8).
                bad_bits.set(id);
                bad_ids.push(id32);
                if lead_cont <= 3 {
                    let mut lead = [0u8; 3];
                    lead[..lead_cont].copy_from_slice(&bytes[..lead_cont]);
                    let rest = &bytes[lead_cont..];
                    continuations.push(ContToken {
                        id: id32,
                        lead,
                        lead_len: u8::try_from(lead_cont).expect("lead_cont <= 3"),
                        has_rest: !rest.is_empty(),
                        rest_bad: tail_is_bad(rest, scripts),
                    });
                }
            }
        }

        CompiledFilter {
            scripts,
            bad_bits,
            bad_ids,
            continuations,
        }
    }

    /// Whether `id` is penalized given the stream's incomplete UTF-8 tail `pending`:
    /// a statically bad id unless it is a continuation that finishes the character, and
    /// under [`Strength::Hard`] every id that is not such a continuation, where the
    /// vocabulary holds one ([`CompiledFilter::apply`] reads the row for it).
    fn is_penalized(&self, id: u32, pending: &[u8], strength: Strength) -> bool {
        if pending.is_empty() {
            return self.bad_bits.has(id);
        }
        let already_disallowed = !prefix_can_allow(pending, self.scripts);
        let exempt = |ct: &ContToken| ct.exempt_for(pending, self.scripts, already_disallowed);
        let continues = self
            .continuations
            .binary_search_by_key(&id, |c| c.id)
            .ok()
            .is_some_and(|i| exempt(&self.continuations[i]));
        if continues {
            return false;
        }
        self.bad_bits.has(id)
            || (matches!(strength, Strength::Hard) && self.continuations.iter().any(exempt))
    }

    /// Applies `strength` in place to `row`, honoring `pending` for mid-char
    /// continuation tokens. `saved` is reused scratch.
    ///
    /// Inside a character (`pending` non-empty) the continuations that finish it
    /// keep their logit under either strength. Under [`Strength::Hard`] every other
    /// id goes to `-inf` as well when one of them has a finite logit in `row`: a
    /// token that does not continue the character writes U+FFFD, whether the set bans
    /// it or not, and the draw has the continuations to take instead. With none in
    /// the vocabulary or none finite in the row, the row is banned as outside a character
    /// (an all `-inf` row is an error, a cut the lesser one; [`ScriptGuard::cuts`] counts it).
    fn apply(
        &self,
        row: &mut [f32],
        strength: Strength,
        pending: &[u8],
        saved: &mut Vec<(u32, f32)>,
    ) {
        saved.clear();
        if !pending.is_empty() {
            let already_disallowed = !prefix_can_allow(pending, self.scripts);
            for ct in &self.continuations {
                if ct.exempt_for(pending, self.scripts, already_disallowed)
                    && let Some(&orig) = row.get(ct.id as usize)
                {
                    saved.push((ct.id, orig));
                }
            }
        }
        let seals = matches!(strength, Strength::Hard)
            && saved.iter().any(|&(_, orig)| orig > f32::NEG_INFINITY);
        match strength {
            Strength::Hard if seals => row.fill(f32::NEG_INFINITY),
            Strength::Hard => {
                for &id in &self.bad_ids {
                    if let Some(l) = row.get_mut(id as usize) {
                        *l = f32::NEG_INFINITY;
                    }
                }
            }
            Strength::Soft(delta) => {
                for &id in &self.bad_ids {
                    if let Some(l) = row.get_mut(id as usize) {
                        *l += delta;
                    }
                }
            }
        }
        for &(id, orig) in saved.iter() {
            row[id as usize] = orig;
        }
    }
}

/// How many compiled filters a server keeps. A request may name any of the 2,047
/// non-empty combinations of the script bits, and a table costs up to 4 bytes a blocked
/// token (`bad_ids`) plus one bit a token (`bad_bits`): about 0.6 MB on a 150,000-token
/// vocabulary when every token is blocked (derived, not measured). Unbounded, a client
/// could pin about 1.3 GB in the cache; at 16 the worst case is about 10 MB. Sixteen
/// holds the nine single-language presets and seven combinations of them, the sets a
/// deployment actually serves; a set past it compiles again on its next request (one
/// scan of the vocabulary) and costs nothing else.
pub(crate) const FILTER_CACHE_CAP: usize = 16;

/// Server-wide cache of [`CompiledFilter`]s, keyed by [`ScriptSet`], built lazily on
/// first use and bounded to [`FILTER_CACHE_CAP`] tables, the least recently used
/// dropped first. A request holds its table by `Arc`, so a dropped table lives on
/// until its last request ends.
#[derive(Default)]
pub(crate) struct FilterCache {
    /// Most recently used first.
    entries: Mutex<Vec<(ScriptSet, Arc<CompiledFilter>)>>,
}

impl FilterCache {
    /// Returns the compiled filter for `scripts`, compiling it when it is not held
    /// and making it the most recently used.
    pub(crate) fn get(&self, tok: &dyn Tokenizer, scripts: ScriptSet) -> Arc<CompiledFilter> {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = entries.iter().position(|(held, _)| *held == scripts) {
            let hit = entries.remove(at);
            let compiled = Arc::clone(&hit.1);
            entries.insert(0, hit);
            return compiled;
        }
        let compiled = Arc::new(CompiledFilter::build(tok, scripts));
        entries.insert(0, (scripts, Arc::clone(&compiled)));
        entries.truncate(FILTER_CACHE_CAP);
        compiled
    }
}

/// Per-request compiled script filter passed into the generation loop.
#[derive(Clone)]
pub(crate) struct ActiveScript {
    pub(crate) compiled: Arc<CompiledFilter>,
    pub(crate) strength: Strength,
    pub(crate) scope: Scope,
}

impl fmt::Debug for ActiveScript {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ActiveScript")
            .field("scripts", &self.compiled.scripts.describe())
            .field("strength", &self.strength)
            .field("scope", &self.scope)
            .finish()
    }
}

/// Per-generation stateful guard inside `Pick`: tracks incomplete UTF-8 bytes
/// and (when `scope == Scope::Answer`) whether the output is currently inside
/// a `<think>...</think>` reasoning span.
pub(crate) struct ScriptGuard {
    compiled: Arc<CompiledFilter>,
    strength: Strength,
    vocab: Arc<dyn Tokenizer>,
    /// Incomplete UTF-8 prefix carried from the previous token (`0..=3` bytes).
    pending: [u8; 3],
    pending_len: usize,
    /// Present only for `Scope::Answer`: pauses the filter while `split.in_span()`.
    think: Option<ThinkTracker>,
    /// Reused scratch for mid-character continuation exemptions.
    saved: Vec<(u32, f32)>,
    /// Reused scratch for concatenating `pending` with the next token's bytes.
    utf8_buf: Vec<u8>,
    /// Sequences the stream left broken: bytes the decoder writes as U+FFFD ([`ScriptGuard::cuts`]).
    cuts: usize,
}

struct ThinkTracker {
    dec: Box<dyn Decoder>,
    split: ThinkSplit,
}

impl ScriptGuard {
    /// Creates a guard for one request.
    pub(crate) fn new(
        active: &ActiveScript,
        vocab: Arc<dyn Tokenizer>,
        think_entry: ThinkEntry,
        think_tags: ThinkTags,
        think_split: Option<ThinkSplit>,
    ) -> ScriptGuard {
        let think = match active.scope {
            Scope::All => None,
            Scope::Answer => {
                if think_entry == ThinkEntry::Closed && think_split.is_none() {
                    None
                } else {
                    let split = think_split.unwrap_or_else(|| {
                        ThinkSplit::for_entry_with(think_entry, think_tags)
                            .reading_specials(&*vocab)
                    });
                    Some(ThinkTracker {
                        dec: vocab.decoder(),
                        split,
                    })
                }
            }
        };
        ScriptGuard {
            compiled: Arc::clone(&active.compiled),
            strength: active.strength,
            vocab,
            pending: [0; 3],
            pending_len: 0,
            think,
            saved: Vec::new(),
            utf8_buf: Vec::new(),
            cuts: 0,
        }
    }

    /// Whether the script filter is currently active on the next token.
    #[must_use]
    pub(crate) fn active(&self) -> bool {
        !self.think.as_ref().is_some_and(|t| t.split.in_span())
    }

    /// Whether this guard can move the engine's argmax `g` (only possible when
    /// active and `g` itself is penalized, since every script bias is `< 0`).
    #[must_use]
    pub(crate) fn moves(&self, g: u32) -> bool {
        self.active() && self.compiled.is_penalized(g, self.pending(), self.strength)
    }

    /// How many sequences the stream left broken so far: an invalid byte run the
    /// answer carries, or a special id taken inside a character. Each is bytes the
    /// decoder writes as U+FFFD. Under `hard` it stays 0 except where the vocabulary
    /// holds no piece that finishes a character (the row is then left as it was) or a
    /// forced run ends mid-character; a generation that ends inside a character
    /// is [`ScriptGuard::mid_char`] besides.
    #[must_use]
    pub(crate) fn cuts(&self) -> usize {
        self.cuts
    }

    /// Whether the stream stands inside a character: the generation ending now (the
    /// token limit, the context) leaves a partial sequence, which the decoder writes
    /// as U+FFFD.
    #[must_use]
    pub(crate) fn mid_char(&self) -> bool {
        self.pending_len > 0
    }

    /// Applies the filter in place to `row` when active.
    pub(crate) fn apply(&mut self, row: &mut [f32]) {
        if !self.active() {
            return;
        }
        let pending = &self.pending[..self.pending_len];
        self.compiled
            .apply(row, self.strength, pending, &mut self.saved);
    }

    /// Advances the UTF-8 byte buffer and `<think>` tracker with the taken `id`.
    pub(crate) fn observe(&mut self, id: u32) {
        if let Some(t) = self.think.as_mut() {
            let piece = t.dec.push(id);
            if let Some(text) = piece.as_deref() {
                let special = if self.vocab.is_special(id) {
                    let sp = self.vocab.decode(&[id]);
                    text.strip_suffix(sp.as_str())
                        .map(|pre| (pre.len(), sp.len()))
                } else {
                    None
                };
                let s = t.split.push(text, special.as_slice());
                if s.closed {
                    // Span closed; retire tracker and advance UTF-8 on any bytes after the tag.
                    self.think = None;
                    self.pending_len = 0;
                    self.advance_utf8(id);
                    return;
                }
                if !t.split.in_span() && !s.content.is_empty() {
                    // Model wrote answer content without opening a think span; retire tracker.
                    self.think = None;
                }
            }
            if self.think.as_ref().is_some_and(|t| t.split.in_span()) {
                self.pending_len = 0;
                return;
            }
        }
        self.advance_utf8(id);
    }

    fn pending(&self) -> &[u8] {
        &self.pending[..self.pending_len]
    }

    fn advance_utf8(&mut self, id: u32) {
        if self.vocab.is_special(id) {
            // A special id written inside a character leaves the character cut.
            self.cuts += usize::from(self.pending_len > 0);
            self.pending_len = 0;
            return;
        }
        let bytes = self.vocab.piece_bytes(id);
        if bytes.is_empty() {
            return;
        }
        // Fast path: empty pending and token is valid complete UTF-8.
        if self.pending_len == 0 && std::str::from_utf8(&bytes).is_ok() {
            return;
        }
        self.utf8_buf.clear();
        self.utf8_buf
            .extend_from_slice(&self.pending[..self.pending_len]);
        self.utf8_buf.extend_from_slice(&bytes);
        let mut i = 0;
        self.pending_len = 0;
        while i < self.utf8_buf.len() {
            match std::str::from_utf8(&self.utf8_buf[i..]) {
                Ok(_) => break,
                Err(e) => {
                    let valid = e.valid_up_to();
                    i += valid;
                    match e.error_len() {
                        Some(bad) => {
                            i += bad;
                            self.cuts += 1;
                        }
                        None => {
                            let rem = &self.utf8_buf[i..];
                            if rem.len() <= 3 && utf8_prefix_range(rem).is_some() {
                                self.pending[..rem.len()].copy_from_slice(rem);
                                self.pending_len = rem.len();
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use super::*;

    /// A tiny tokenizer whose vocabulary carries arbitrary raw byte pieces,
    /// including partial UTF-8 bytes and special/stop tokens.
    struct ByteTok {
        pieces: Vec<Vec<u8>>,
        specials: Vec<u32>,
        eos: u32,
    }

    impl Tokenizer for ByteTok {
        fn encode(&self, _: &str) -> Vec<u32> {
            Vec::new()
        }
        fn guard<'a>(&self, text: &'a str, _: &str) -> Cow<'a, str> {
            Cow::Borrowed(text)
        }
        fn encode_marked(&self, _: &str, _: &str) -> Vec<u32> {
            Vec::new()
        }
        fn decode(&self, ids: &[u32]) -> String {
            let mut raw = Vec::new();
            for &id in ids {
                if let Some(p) = self.pieces.get(id as usize) {
                    raw.extend_from_slice(p);
                }
            }
            String::from_utf8_lossy(&raw).into_owned()
        }
        fn piece_bytes(&self, id: u32) -> Cow<'_, [u8]> {
            Cow::Borrowed(self.pieces.get(id as usize).map_or(&[], Vec::as_slice))
        }
        fn decoder(&self) -> Box<dyn Decoder> {
            struct D {
                pieces: Vec<Vec<u8>>,
                pending: Vec<u8>,
            }
            impl Decoder for D {
                fn push(&mut self, id: u32) -> Option<String> {
                    if let Some(p) = self.pieces.get(id as usize) {
                        self.pending.extend_from_slice(p);
                    }
                    let mut out = String::new();
                    loop {
                        match std::str::from_utf8(&self.pending) {
                            Ok(s) => {
                                out.push_str(s);
                                self.pending.clear();
                                break;
                            }
                            Err(e) => {
                                let v = e.valid_up_to();
                                out.push_str(
                                    std::str::from_utf8(&self.pending[..v]).unwrap_or_default(),
                                );
                                match e.error_len() {
                                    None => {
                                        self.pending.drain(..v);
                                        break;
                                    }
                                    Some(bad) => {
                                        out.push(char::REPLACEMENT_CHARACTER);
                                        self.pending.drain(..v + bad);
                                    }
                                }
                            }
                        }
                    }
                    (!out.is_empty()).then_some(out)
                }
                fn flush(&mut self) -> String {
                    let s = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    s
                }
            }
            Box::new(D {
                pieces: self.pieces.clone(),
                pending: Vec::new(),
            })
        }
        fn bos(&self) -> Option<u32> {
            None
        }
        fn eos(&self) -> u32 {
            self.eos
        }
        fn add_bos(&self) -> bool {
            false
        }
        fn n_vocab(&self) -> usize {
            self.pieces.len()
        }
        fn is_special(&self, id: u32) -> bool {
            self.specials.contains(&id)
        }
    }

    #[test]
    fn korean_preset_character_policy() {
        let ko = ScriptSet::KOREAN;
        for ch in [
            '한', '글', 'ㄱ', 'ㅋ', 'ㅏ', 'A', 'z', '0', '{', '}', '\n', 'α', 'π', 'Σ', '±', '×',
            '→', '₩', '「', '」', '『', '』', '😀',
        ] {
            assert!(ko.allows(ch), "Korean preset should allow {ch:?}");
        }
        for ch in [
            '中', '国', '的', 'あ', 'カ', '，', '。', '：', '（', '）', '【', '】', 'Д', 'ж', 'ع',
            'ก', 'अ',
        ] {
            assert!(!ko.allows(ch), "Korean preset should disallow {ch:?}");
        }
    }

    /// U+3200..=U+33FF holds four kinds of symbol, and each kind has one owner: Hangul
    /// forms are Korean's, ideograph and kana forms are Han's and Kana's (never Korean's),
    /// and letterless symbols (units, circled numbers) are language-neutral.
    #[test]
    fn enclosed_and_compatibility_symbols_follow_what_they_hold() {
        // (character, what it is, allowed under ko, ja, zh)
        let table: [(char, &str, bool, bool, bool); 36] = [
            (
                '\u{3200}',
                "parenthesized hangul kiyeok",
                true,
                false,
                false,
            ),
            ('㈜', "parenthesized hangul cieuc u", true, false, false),
            (
                '\u{321E}',
                "parenthesized korean character o hu",
                true,
                false,
                false,
            ),
            ('\u{3260}', "circled hangul kiyeok", true, false, false),
            ('\u{327F}', "korean standard symbol", true, false, false),
            (
                '\u{3248}',
                "circled number ten on black square",
                true,
                true,
                true,
            ),
            ('\u{3250}', "partnership sign", true, true, true),
            ('\u{3251}', "circled number twenty one", true, true, true),
            ('\u{32B1}', "circled number thirty six", true, true, true),
            ('\u{32BF}', "circled number fifty", true, true, true),
            ('\u{32CC}', "square hg", true, true, true),
            ('\u{32CF}', "limited liability sign", true, true, true),
            ('\u{3371}', "square hpa", true, true, true),
            ('\u{337A}', "square iu", true, true, true),
            ('㎏', "square kg", true, true, true),
            ('㎡', "square m squared", true, true, true),
            ('\u{33DF}', "square a over m", true, true, true),
            ('\u{33FF}', "square gal", true, true, true),
            ('\u{3220}', "parenthesized ideograph one", false, true, true),
            ('㈱', "parenthesized ideograph stock", false, true, true),
            ('\u{3247}', "circled ideograph koto", false, true, true),
            ('\u{3280}', "circled ideograph one", false, true, true),
            ('\u{32B0}', "circled ideograph night", false, true, true),
            (
                '\u{32C0}',
                "telegraph symbol for january",
                false,
                true,
                true,
            ),
            ('\u{32FF}', "square era name reiwa", false, true, true),
            (
                '\u{3358}',
                "telegraph symbol for hour zero",
                false,
                true,
                true,
            ),
            ('\u{337B}', "square era name heisei", false, true, true),
            ('\u{337F}', "square corporation", false, true, true),
            (
                '\u{33E0}',
                "telegraph symbol for day one",
                false,
                true,
                true,
            ),
            (
                '\u{33FE}',
                "telegraph symbol for day thirty one",
                false,
                true,
                true,
            ),
            ('\u{32D0}', "circled katakana a", false, true, false),
            ('\u{32FE}', "circled katakana wo", false, true, false),
            ('\u{3300}', "square apaato", false, true, false),
            ('\u{3357}', "square watto", false, true, false),
            ('〈', "left angle bracket", true, true, true),
            ('》', "right double angle bracket", true, true, true),
        ];
        for (ch, what, ko, ja, zh) in table {
            for (name, set, want) in [
                ("ko", ScriptSet::KOREAN, ko),
                ("ja", ScriptSet::JAPANESE, ja),
                ("zh", ScriptSet::CHINESE, zh),
            ] {
                assert_eq!(
                    set.allows(ch),
                    want,
                    "{what} U+{:04X} under {name}",
                    u32::from(ch)
                );
            }
        }
        // Han and Kana as composable scripts: the ideograph forms follow `hanja`, the kana
        // forms `kana`, and neither opens the other.
        let ko_hanja = ScriptSet::parse_opt("ko,hanja").unwrap().unwrap();
        assert!(ko_hanja.allows('㈱') && !ko_hanja.allows('㋐'));
        let ko_kana = ScriptSet::parse_opt("ko,kana").unwrap().unwrap();
        assert!(ko_kana.allows('㋐') && !ko_kana.allows('㈱'));
        let hangul_only = ScriptSet::parse_opt("hangul").unwrap().unwrap();
        assert!(hangul_only.allows('㈜') && hangul_only.allows('㎡'));
    }

    /// The symbols a Korean text carries (`84㎡`, `㈜`, `《책》`, `～`) pass `ko` hard as whole
    /// tokens and as split bytes, and a Han character still does not.
    #[test]
    fn korean_symbols_pass_the_hard_korean_filter_and_han_does_not() {
        // 0: EOS; 1..=4 whole tokens that must pass; 5..=7 whole tokens that must not.
        // 8: [E3] (shared lead of ㎡ E3 8E A1 and 《 E3 80 8A), 9: [8E A1] (㎡), 10: [80 8A] (《),
        // 11: [81 82] (あ), 12: [EF] (lead of ～ EF BD 9E and ， EF BC 8C), 13: [BD 9E] (～),
        // 14: [BC 8C] (，).
        let tok = Arc::new(ByteTok {
            pieces: vec![
                b"<|eos|>".to_vec(),
                "84㎡".as_bytes().to_vec(),
                "㈜".as_bytes().to_vec(),
                "《책》".as_bytes().to_vec(),
                "～".as_bytes().to_vec(),
                "中".as_bytes().to_vec(),
                "㈱".as_bytes().to_vec(),
                "㌀".as_bytes().to_vec(),
                vec![0xE3],
                vec![0x8E, 0xA1],
                vec![0x80, 0x8A],
                vec![0x81, 0x82],
                vec![0xEF],
                vec![0xBD, 0x9E],
                vec![0xBC, 0x8C],
            ],
            specials: vec![0],
            eos: 0,
        });
        let compiled = Arc::new(CompiledFilter::build(&*tok, ScriptSet::KOREAN));
        for id in 1..=4 {
            assert!(!compiled.bad_bits.has(id), "token {id} passes ko");
        }
        for id in 5..=7 {
            assert!(compiled.bad_bits.has(id), "token {id} is blocked under ko");
        }
        let active = ActiveScript {
            compiled,
            strength: Strength::Hard,
            scope: Scope::All,
        };
        let mut guard = ScriptGuard::new(
            &active,
            Arc::clone(&tok) as Arc<dyn Tokenizer>,
            ThinkEntry::Closed,
            ThinkTags::THINK,
            None,
        );
        let mut row = vec![1.0f32; 15];
        guard.apply(&mut row);
        assert_eq!(row[8], 1.0, "[E3] stays open: it leads ㎡ and 《");
        assert_eq!(row[12], 1.0, "[EF] stays open: it leads ～");
        guard.observe(8);
        let mut row = vec![1.0f32; 15];
        guard.apply(&mut row);
        assert_eq!(row[9], 1.0, "[8E A1] completes ㎡");
        assert_eq!(row[10], 1.0, "[80 8A] completes 《");
        assert!(row[11].is_infinite(), "[81 82] would complete あ");
        guard.observe(9);
        guard.observe(12);
        let mut row = vec![1.0f32; 15];
        guard.apply(&mut row);
        assert_eq!(row[13], 1.0, "[BD 9E] completes ～");
        assert!(row[14].is_infinite(), "[BC 8C] would complete ，");
    }

    #[test]
    fn japanese_and_chinese_presets_allow_their_scripts_and_punct() {
        let ja = ScriptSet::JAPANESE;
        for ch in ['あ', 'カ', '漢', '。', '、', '，', '「', '」', 'A', 'π'] {
            assert!(ja.allows(ch), "Japanese preset should allow {ch:?}");
        }
        for ch in ['한', '글', 'Д', 'ع'] {
            assert!(!ja.allows(ch), "Japanese preset should disallow {ch:?}");
        }

        let zh = ScriptSet::CHINESE;
        for ch in ['中', '文', '，', '。', '：', 'A'] {
            assert!(zh.allows(ch), "Chinese preset should allow {ch:?}");
        }
        for ch in ['한', 'あ', 'カ', 'Д'] {
            assert!(!zh.allows(ch), "Chinese preset should disallow {ch:?}");
        }
    }

    #[test]
    fn byte_level_bpe_blocks_cjk_and_kana_split_bytes_while_allowing_hangul_jamo() {
        // 0: EOS (special)
        // 1: "안녕" (allowed Hangul)
        // 2: "问题" (disallowed CJK)
        // 3: [0xE6] (unambiguous CJK lead byte: '是' = E6 98 AF)
        // 4: [0x98, 0xAF] (continuation completing '是')
        // 5: [0xE3] (ambiguous lead: shared by ㅋ E3 85 8B, あ E3 81 82, 。 E3 80 82, 「 E3 80 8C)
        // 6: [0x85, 0x8B] (continuation completing Hangul 'ㅋ')
        // 7: [0x81, 0x82] (continuation completing Hiragana 'あ')
        // 8: [0x80, 0x82] (continuation completing Chinese '。')
        // 9: [0x80, 0x8C] (continuation completing Korean corner bracket '「')
        let tok = Arc::new(ByteTok {
            pieces: vec![
                b"<|eos|>".to_vec(),
                "안녕".as_bytes().to_vec(),
                "问题".as_bytes().to_vec(),
                vec![0xE6],
                vec![0x98, 0xAF],
                vec![0xE3],
                vec![0x85, 0x8B],
                vec![0x81, 0x82],
                vec![0x80, 0x82],
                vec![0x80, 0x8C],
            ],
            specials: vec![0],
            eos: 0,
        });
        let compiled = Arc::new(CompiledFilter::build(&*tok, ScriptSet::KOREAN));
        let active = ActiveScript {
            compiled,
            strength: Strength::Hard,
            scope: Scope::All,
        };
        let mut guard = ScriptGuard::new(
            &active,
            Arc::clone(&tok) as Arc<dyn Tokenizer>,
            ThinkEntry::Closed,
            ThinkTags::THINK,
            None,
        );

        // On clean boundary: EOS(0), 안녕(1), [0xE3](5) are allowed; CJK(2), [0xE6](3), and
        // stray continuations(4,6,7,8,9) are -inf.
        let mut row = vec![1.0f32; 10];
        guard.apply(&mut row);
        assert_eq!(row[0], 1.0, "EOS is never masked");
        assert_eq!(row[1], 1.0, "Hangul is allowed");
        assert!(
            row[2].is_infinite() && row[2].is_sign_negative(),
            "CJK banned"
        );
        assert!(
            row[3].is_infinite() && row[3].is_sign_negative(),
            "0xE6 lead banned"
        );
        assert_eq!(
            row[5], 1.0,
            "ambiguous 0xE3 lead allowed for Hangul jamo and corner brackets"
        );
        for i in [4, 6, 7, 8, 9] {
            assert!(
                row[i].is_infinite(),
                "stray continuation {i} banned on clean boundary"
            );
        }

        // Now model emits [0xE3](5). Next step must allow 'ㅋ'(6) and '「'(9),
        // while banning Hiragana 'あ'(7), Chinese '。'(8), and '是' cont(4).
        guard.observe(5);
        let mut row2 = vec![1.0f32; 10];
        guard.apply(&mut row2);
        assert_eq!(row2[6], 1.0, "Hangul compat jamo ㅋ continuation allowed");
        assert_eq!(
            row2[9], 1.0,
            "Korean corner bracket 「 continuation allowed"
        );
        assert!(
            row2[7].is_infinite(),
            "Hiragana continuation banned after 0xE3"
        );
        assert!(
            row2[8].is_infinite(),
            "Chinese period continuation banned after 0xE3"
        );
        assert!(
            row2[4].is_infinite(),
            "invalid/disallowed continuation banned after 0xE3"
        );
    }

    #[test]
    fn soft_bias_penalizes_cjk_lead_once_without_corrupting_utf8_continuation() {
        let tok = Arc::new(ByteTok {
            pieces: vec![
                b"<|eos|>".to_vec(),
                vec![0xE6],       // 1: CJK lead byte
                vec![0x98, 0xAF], // 2: completes '是'
            ],
            specials: vec![0],
            eos: 0,
        });
        let compiled = Arc::new(CompiledFilter::build(&*tok, ScriptSet::KOREAN));
        let active = ActiveScript {
            compiled,
            strength: Strength::Soft(-12.0),
            scope: Scope::All,
        };
        let mut guard = ScriptGuard::new(
            &active,
            Arc::clone(&tok) as Arc<dyn Tokenizer>,
            ThinkEntry::Closed,
            ThinkTags::THINK,
            None,
        );

        let mut row = vec![20.0f32; 3];
        guard.apply(&mut row);
        assert_eq!(row[1], 8.0, "0xE6 pays soft bias once");

        // Model still chose 0xE6 (explicit user request for Chinese): continuation must NOT
        // pay the penalty again so UTF-8 finishes cleanly.
        guard.observe(1);
        let mut row2 = vec![5.0f32; 3];
        guard.apply(&mut row2);
        assert_eq!(
            row2[2], 5.0,
            "continuation of already-penalized CJK lead stays unpenalized"
        );
    }

    #[test]
    fn answer_scope_pauses_inside_think_span_and_activates_after_close() {
        let tok = Arc::new(ByteTok {
            pieces: vec![
                b"<|eos|>".to_vec(),
                b"<think>".to_vec(),
                b"</think>".to_vec(),
                "问题".as_bytes().to_vec(), // 3: CJK
                "안녕".as_bytes().to_vec(), // 4: Hangul
            ],
            specials: vec![0, 1, 2],
            eos: 0,
        });
        let compiled = Arc::new(CompiledFilter::build(&*tok, ScriptSet::KOREAN));
        let active = ActiveScript {
            compiled,
            strength: Strength::Hard,
            scope: Scope::Answer,
        };
        let mut guard = ScriptGuard::new(
            &active,
            Arc::clone(&tok) as Arc<dyn Tokenizer>,
            ThinkEntry::Open,
            ThinkTags::THINK,
            None,
        );

        assert!(!guard.active(), "inactive inside open think span");
        let mut row = vec![1.0f32; 5];
        guard.apply(&mut row);
        assert_eq!(row[3], 1.0, "CJK allowed inside think span");

        guard.observe(3);
        assert!(!guard.active(), "still inside think span");
        guard.observe(2); // </think>
        assert!(guard.active(), "active immediately after </think>");

        let mut row2 = vec![1.0f32; 5];
        guard.apply(&mut row2);
        assert!(row2[3].is_infinite(), "CJK banned in answer after </think>");
        assert_eq!(row2[4], 1.0, "Hangul allowed in answer");
    }

    #[test]
    fn may_open_think_filters_direct_answer_and_pauses_when_think_opens() {
        let tok = Arc::new(ByteTok {
            pieces: vec![
                b"<|eos|>".to_vec(),
                b"<think>".to_vec(),
                b"</think>".to_vec(),
                "问题".as_bytes().to_vec(),
                "안녕".as_bytes().to_vec(),
            ],
            specials: vec![0, 1, 2],
            eos: 0,
        });
        let compiled = Arc::new(CompiledFilter::build(&*tok, ScriptSet::KOREAN));
        let active = ActiveScript {
            compiled,
            strength: Strength::Hard,
            scope: Scope::Answer,
        };
        let mut guard = ScriptGuard::new(
            &active,
            Arc::clone(&tok) as Arc<dyn Tokenizer>,
            ThinkEntry::MayOpen,
            ThinkTags::THINK,
            None,
        );

        // Before <think> opens, guard is active so an immediate non-thinking answer is filtered,
        // while <think> itself is special/ASCII and remains unpenalized.
        assert!(guard.active(), "active before model opens think");
        let mut row0 = vec![1.0f32; 5];
        guard.apply(&mut row0);
        assert_eq!(row0[1], 1.0, "<think> stays unpenalized");
        assert!(row0[3].is_infinite(), "CJK banned on direct token 0");

        // Model opens <think>: guard pauses until </think>.
        guard.observe(1);
        assert!(!guard.active(), "paused once model opens <think>");
        let mut row1 = vec![1.0f32; 5];
        guard.apply(&mut row1);
        assert_eq!(row1[3], 1.0, "CJK allowed inside model-opened think span");

        guard.observe(2);
        assert!(guard.active(), "resumes after </think>");
    }

    #[test]
    fn four_byte_utf8_allows_emoji_and_blocks_cjk_ext_b() {
        // 😀 = U+1F600 = F0 9F 98 80
        // 𠀀 = U+20000 (CJK Ext B) = F0 A0 80 80
        let tok = Arc::new(ByteTok {
            pieces: vec![
                b"<|eos|>".to_vec(),
                vec![0xF0],
                vec![0x9F],
                vec![0x98, 0x80],
                vec![0xA0],
                vec![0x80, 0x80],
            ],
            specials: vec![0],
            eos: 0,
        });
        let compiled = Arc::new(CompiledFilter::build(&*tok, ScriptSet::KOREAN));
        let active = ActiveScript {
            compiled,
            strength: Strength::Hard,
            scope: Scope::All,
        };
        let mut guard = ScriptGuard::new(
            &active,
            Arc::clone(&tok) as Arc<dyn Tokenizer>,
            ThinkEntry::Closed,
            ThinkTags::THINK,
            None,
        );

        let mut row0 = vec![1.0f32; 6];
        guard.apply(&mut row0);
        assert_eq!(
            row0[1], 1.0,
            "0xF0 lead allowed because emoji lives under 0xF0"
        );

        guard.observe(1); // pending = [0xF0]
        let mut row1 = vec![1.0f32; 6];
        guard.apply(&mut row1);
        assert_eq!(row1[2], 1.0, "0x9F emoji second byte allowed");
        assert!(row1[4].is_infinite(), "0xA0 CJK Ext B second byte banned");

        guard.observe(2); // pending = [0xF0, 0x9F]
        let mut row2 = vec![1.0f32; 6];
        guard.apply(&mut row2);
        assert_eq!(row2[3], 1.0, "0x98 0x80 completes emoji 😀");
    }

    #[test]
    fn parse_languages_strength_and_scope() {
        assert_eq!(ScriptSet::parse_opt("ko").unwrap(), Some(ScriptSet::KOREAN));
        assert_eq!(ScriptSet::parse_opt("off").unwrap(), None);
        assert_eq!(ScriptSet::parse_opt("none").unwrap(), None);
        assert_eq!(ScriptSet::parse_opt("").unwrap(), None);
        assert!(
            ScriptSet::parse_opt("klingon").is_err(),
            "unknown lang fails"
        );
        let ko_hanja = ScriptSet::parse_opt("ko,hanja").unwrap().unwrap();
        assert!(ko_hanja.allows('한'), "ko,hanja allows Hangul");
        assert!(ko_hanja.allows('韓'), "ko,hanja allows Hanja");
        assert!(ko_hanja.allows('「'), "ko,hanja preserves Korean brackets");
        assert!(!ko_hanja.allows('あ'), "ko,hanja still blocks Kana");
        assert_eq!(ko_hanja.describe(), "ko,hanja");
        assert_eq!(
            ScriptSet::parse_opt(&ko_hanja.describe()).unwrap(),
            Some(ko_hanja),
            "describe round-trips composite presets"
        );

        assert_eq!(Strength::parse("hard").unwrap(), Strength::Hard);
        assert_eq!(Strength::parse("-inf").unwrap(), Strength::Hard);
        assert_eq!(Strength::parse("-15").unwrap(), Strength::Soft(-15.0));
        assert!(Strength::parse("0").is_err(), "zero bias refused");
        assert!(Strength::parse("3.5").is_err(), "positive bias refused");
        assert!(Strength::parse("NaN").is_err(), "NaN bias refused");

        assert_eq!(Scope::parse("answer").unwrap(), Scope::Answer);
        assert_eq!(Scope::parse("ALL").unwrap(), Scope::All);
        assert!(Scope::parse("think").is_err(), "unknown scope refused");
    }

    #[test]
    fn may_open_retires_on_direct_answer_without_think() {
        // 0: eos, 1: "안녕", 2: "问题"
        let tok = Arc::new(ByteTok {
            pieces: vec![
                b"<|eos|>".to_vec(),
                "안녕".as_bytes().to_vec(),
                "问题".as_bytes().to_vec(),
            ],
            specials: vec![0],
            eos: 0,
        });
        let compiled = Arc::new(CompiledFilter::build(&*tok, ScriptSet::KOREAN));
        let active = ActiveScript {
            compiled,
            strength: Strength::Hard,
            scope: Scope::Answer,
        };
        let mut guard = ScriptGuard::new(
            &active,
            Arc::clone(&tok) as Arc<dyn Tokenizer>,
            ThinkEntry::MayOpen,
            ThinkTags::THINK,
            None,
        );
        assert!(guard.think.is_some());
        assert!(guard.active());
        guard.observe(1); // direct answer without opening <think>
        assert!(
            guard.think.is_none(),
            "tracker retires once answer content arrives without <think>"
        );
        assert!(guard.active());
        let mut row = vec![1.0, 2.0, 10.0];
        guard.apply(&mut row);
        assert!(row[2].is_infinite(), "CJK stays banned after retirement");
    }

    /// A client that picks `output_lang` per request can name any of the 2,047 non-empty
    /// combinations of the script bits (2,048 with the empty set): the cache holds
    /// at most its bound of tables whatever it is asked, and drops the least recently
    /// used first.
    #[test]
    fn filter_cache_holds_its_bound_and_drops_the_least_recently_used() {
        let tok = ByteTok {
            pieces: vec![
                b"<|eos|>".to_vec(),
                "안녕".as_bytes().to_vec(),
                "问题".as_bytes().to_vec(),
            ],
            specials: vec![0],
            eos: 0,
        };
        let held = |c: &FilterCache| c.entries.lock().unwrap().len();
        let cache = FilterCache::default();
        for bits in 0..(1u32 << 11) {
            cache.get(&tok, ScriptSet(bits));
            assert!(
                held(&cache) <= FILTER_CACHE_CAP,
                "{} tables after set {bits}",
                held(&cache)
            );
        }
        assert_eq!(
            held(&cache),
            FILTER_CACHE_CAP,
            "2,048 distinct sets leave the bound's worth"
        );

        let cache = FilterCache::default();
        let cap = u32::try_from(FILTER_CACHE_CAP).unwrap();
        let first: Vec<_> = (1..=cap)
            .map(|bits| cache.get(&tok, ScriptSet(bits)))
            .collect();
        let again = cache.get(&tok, ScriptSet(1));
        assert!(Arc::ptr_eq(&again, &first[0]), "a hit is the cached table");
        cache.get(&tok, ScriptSet(cap + 1));
        assert!(
            Arc::ptr_eq(&cache.get(&tok, ScriptSet(1)), &first[0]),
            "the set used last survives one past the bound"
        );
        assert!(
            !Arc::ptr_eq(&cache.get(&tok, ScriptSet(2)), &first[1]),
            "the least recently used set was dropped and compiles again"
        );
        assert_eq!(
            first[1].scripts,
            ScriptSet(2),
            "a table held elsewhere stays valid"
        );
    }

    #[test]
    fn prefix_can_allow_matches_exhaustive_scalar_scan() {
        for scripts in [ScriptSet::KOREAN, ScriptSet::JAPANESE, ScriptSet::CHINESE] {
            for b0 in 0u8..=255 {
                let fast = prefix_can_allow(&[b0], scripts);
                let slow = utf8_prefix_range(&[b0]).is_some_and(|(min, max)| {
                    (min..=max).any(|cp| char::from_u32(cp).is_some_and(|ch| scripts.allows(ch)))
                });
                assert_eq!(fast, slow, "1-byte prefix 0x{b0:02X} for {scripts:?}");
            }
            for b0 in [0xC2u8, 0xD0, 0xE0, 0xE3, 0xE4, 0xEA, 0xED, 0xEF, 0xF0, 0xF4] {
                for b1 in 0x80u8..=0xBF {
                    let p = [b0, b1];
                    let fast = prefix_can_allow(&p, scripts);
                    let slow = utf8_prefix_range(&p).is_some_and(|(min, max)| {
                        (min..=max)
                            .any(|cp| char::from_u32(cp).is_some_and(|ch| scripts.allows(ch)))
                    });
                    assert_eq!(fast, slow, "2-byte prefix {p:02X?} for {scripts:?}");
                }
            }
        }
    }

    /// A byte-level BPE vocabulary: two specials (0 `<|eos|>`, 1 `<|im_end|>`), every byte
    /// alone (id `2 + byte`), and the pieces that cut a character in the places a real
    /// vocabulary does: a character whole (`안`, `理`, `。`), a lead with its next byte
    /// (`E3 80`, `E7 90`), a lead behind an ASCII byte (`(` `E7`), and a continuation with
    /// an ASCII byte behind it (`86` `P`).
    fn byte_level_vocab(with_continuations: bool) -> ByteTok {
        let mut pieces: Vec<Vec<u8>> = vec![b"<|eos|>".to_vec(), b"<|im_end|>".to_vec()];
        pieces.extend((0..=255u8).map(|b| vec![b]));
        pieces.extend([
            "안".as_bytes().to_vec(),
            "理".as_bytes().to_vec(),
            "。".as_bytes().to_vec(),
            vec![0xE3, 0x80],
            vec![0xE7, 0x90],
            vec![b'(', 0xE7],
            vec![0x86, b'P'],
        ]);
        if !with_continuations {
            // A vocabulary that holds no piece starting on a continuation byte: a lead
            // byte taken there can only be followed by a piece that cuts it.
            pieces = pieces
                .into_iter()
                .map(|p| if is_utf8_cont(p[0]) { b"~".to_vec() } else { p })
                .collect();
        }
        ByteTok {
            pieces,
            specials: vec![0, 1],
            eos: 0,
        }
    }

    /// The id of the single-byte piece `b` in [`byte_level_vocab`].
    fn byte_id(b: u8) -> u32 {
        2 + u32::from(b)
    }

    fn guard_with(
        tok: &Arc<ByteTok>,
        compiled: &Arc<CompiledFilter>,
        strength: Strength,
    ) -> ScriptGuard {
        let active = ActiveScript {
            compiled: Arc::clone(compiled),
            strength,
            scope: Scope::All,
        };
        ScriptGuard::new(
            &active,
            Arc::clone(tok) as Arc<dyn Tokenizer>,
            ThinkEntry::Closed,
            ThinkTags::THINK,
            None,
        )
    }

    fn guard_over(tok: &Arc<ByteTok>, scripts: ScriptSet, strength: Strength) -> ScriptGuard {
        guard_with(
            tok,
            &Arc::new(CompiledFilter::build(&**tok, scripts)),
            strength,
        )
    }

    /// The row of `guard` with every logit 0 after the filter, its finite ids.
    fn finite_ids(guard: &mut ScriptGuard, n: usize) -> Vec<u32> {
        let mut row = vec![0.0f32; n];
        guard.apply(&mut row);
        (0..n)
            .filter(|&i| row[i] > f32::NEG_INFINITY)
            .map(|i| u32::try_from(i).expect("a vocabulary fits u32"))
            .collect()
    }

    /// Hard promises that a drawn token leaves the answer valid UTF-8 with no character
    /// outside the set, also when the stream stands inside a character: a lead byte the
    /// set allows (`E3` for `ㅋ`, `「`), then every id the row keeps must continue it, or
    /// the next piece cuts it into U+FFFD (`(�PHY)`, the Hy4 answer that wrote `理`).
    /// Walks every stream state a hard row leads to (the pending bytes of each) on a
    /// byte-level vocabulary and checks every finite id against the stream.
    ///
    /// FAIL-first: a row with a lead byte pending kept every id that is not a banned
    /// continuation finite, `P`, `<|eos|>` and `안` among them.
    #[test]
    fn hard_never_cuts_a_character_the_stream_stands_in() {
        let tok = Arc::new(byte_level_vocab(true));
        let n = tok.n_vocab();
        let presets = ["ko", "ja", "zh", "en", "ru", "th", "hi", "he", "ko,ja"];
        for preset in presets {
            let scripts = ScriptSet::parse_opt(preset)
                .expect("a preset parses")
                .expect("a preset names a set");
            let compiled = Arc::new(CompiledFilter::build(&*tok, scripts));
            let mut seen: Vec<Vec<u8>> = vec![Vec::new()];
            let mut queue: Vec<Vec<u32>> = vec![Vec::new()];
            while let Some(path) = queue.pop() {
                let mut guard = guard_with(&tok, &compiled, Strength::Hard);
                for &id in &path {
                    guard.observe(id);
                }
                let pending = guard.pending().to_vec();
                let finite = finite_ids(&mut guard, n);
                assert!(
                    !finite.is_empty(),
                    "{preset}: no id left after {pending:02X?}"
                );
                for id in finite {
                    let joined = [pending.as_slice(), &tok.piece_bytes(id)].concat();
                    assert!(
                        !tail_is_bad(&joined, scripts),
                        "{preset}: id {id} ({:02X?}) stays finite after {pending:02X?} and \
                         leaves {joined:02X?}, a cut or foreign character",
                        tok.piece_bytes(id)
                    );
                    let mut next = path.clone();
                    next.push(id);
                    let mut after = guard_with(&tok, &compiled, Strength::Hard);
                    for &i in &next {
                        after.observe(i);
                    }
                    let state = after.pending().to_vec();
                    if !seen.contains(&state) {
                        seen.push(state);
                        queue.push(next);
                    }
                }
            }
            assert!(
                seen.len() > 1,
                "{preset}: the walk reached no state inside a character"
            );
        }
    }

    /// The Hy4 case, by mechanism: `E3 80` is taken (the Korean set allows `〈` and `「`
    /// there), the model's mass is on `82` (`。`, banned) and then on ASCII `P`; the draw
    /// must come from the continuations the set allows, and the greedy path's argmax `P`
    /// must be seen as moved.
    ///
    /// FAIL-first: `P` stayed finite and was the pick, `E3 80 P` is a cut character.
    #[test]
    fn hard_after_a_lead_the_pick_is_a_continuation_the_set_allows() {
        let tok = Arc::new(byte_level_vocab(true));
        let n = tok.n_vocab();
        let mut guard = guard_over(&tok, ScriptSet::KOREAN, Strength::Hard);
        guard.observe(byte_id(0xE3));
        guard.observe(byte_id(0x80));
        let (banned, ascii, allowed) = (byte_id(0x82), byte_id(b'P'), byte_id(0x88));
        let mut row = vec![-50.0f32; n];
        row[banned as usize] = 12.0;
        row[ascii as usize] = 8.0;
        row[allowed as usize] = 1.0;
        assert!(guard.moves(ascii), "the argmax P cuts the character");
        assert!(guard.moves(banned), "the argmax 。 is banned");
        assert!(!guard.moves(allowed), "the argmax 〈 stands");
        guard.apply(&mut row);
        let pick = (0..n).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
        assert_eq!(pick, allowed as usize, "the draw finishes 〈");
        let bytes = [0xE3, 0x80, 0x88];
        assert_eq!(std::str::from_utf8(&bytes), Ok("〈"));
    }

    /// Soft keeps what it was: a penalty on the drawn token, so a lead the model took is
    /// still followed by the continuation it wants, and `P` pays nothing.
    #[test]
    fn soft_after_a_lead_leaves_a_token_that_is_not_banned_alone() {
        let tok = Arc::new(byte_level_vocab(true));
        let n = tok.n_vocab();
        let mut guard = guard_over(&tok, ScriptSet::KOREAN, Strength::Soft(-5.0));
        guard.observe(byte_id(0xE3));
        guard.observe(byte_id(0x80));
        let ascii = byte_id(b'P');
        assert!(!guard.moves(ascii), "soft does not move a token it keeps");
        let mut row = vec![0.0f32; n];
        guard.apply(&mut row);
        assert_eq!(row[ascii as usize], 0.0, "P pays nothing under soft");
        assert_eq!(row[byte_id(0x82) as usize], -5.0, "。 pays the soft bias");
    }

    /// A vocabulary with no piece that continues the lead cannot finish the character
    /// whatever the filter does: the row keeps what it had (a row of -inf would be an
    /// error where a cut is the lesser one) and the guard counts the cut.
    #[test]
    fn hard_in_a_vocabulary_with_no_continuation_keeps_its_row() {
        let tok = Arc::new(byte_level_vocab(false));
        let n = tok.n_vocab();
        let mut guard = guard_over(&tok, ScriptSet::KOREAN, Strength::Hard);
        guard.observe(byte_id(0xE3));
        let mut row = vec![0.0f32; n];
        guard.apply(&mut row);
        assert_eq!(row[byte_id(b'P') as usize], 0.0, "nothing finishes E3");
        assert!(row.iter().any(|l| l.is_finite()));
    }

    /// What the guard counts as a cut: an id that does not continue a character the
    /// stream stands in, a special id inside one, a continuation byte on a boundary.
    /// A character that is only unfinished (the stream stands in it) is `mid_char`.
    #[test]
    fn the_guard_counts_what_it_leaves_broken() {
        let tok = Arc::new(byte_level_vocab(true));
        let mut guard = guard_over(&tok, ScriptSet::KOREAN, Strength::Soft(-5.0));
        let eos = 0;
        assert_eq!((guard.cuts(), guard.mid_char()), (0, false));
        guard.observe(byte_id(0xE3));
        assert_eq!((guard.cuts(), guard.mid_char()), (0, true), "unfinished");
        guard.observe(byte_id(b'P'));
        assert_eq!((guard.cuts(), guard.mid_char()), (1, false), "P cut it");
        guard.observe(byte_id(0xE3));
        guard.observe(eos);
        assert_eq!((guard.cuts(), guard.mid_char()), (2, false), "EOS cut it");
        guard.observe(byte_id(0x80));
        assert_eq!(guard.cuts(), 3, "a continuation byte on a boundary");
        for id in [byte_id(0xEC), byte_id(0x9D), byte_id(0xB4)] {
            guard.observe(id);
        }
        assert_eq!((guard.cuts(), guard.mid_char()), (3, false), "이 is whole");
    }
}
