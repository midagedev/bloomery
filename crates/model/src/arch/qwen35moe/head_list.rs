//! Qwen3.8's MTP draft head: the one rule that picks the head a drafted load
//! scores with from `BLOOMERY_MTP_HEAD_ROWS`, and the row list the crate
//! ships for it unset.
//!
//! Unset, the head is [`SHIPPED`] — the Korean, Chinese and Japanese list
//! at 76,000 rows, `crates/model/data/` built in, so a load finds it with no
//! working directory and no data directory — read through the same reader
//! and the same refusals as a list given by path ([`parse_head_rows`]). Its bytes
//! are pinned ([`ListDef::sha256`]): a list whose bytes are not the pinned
//! ones is refused by name before it is read. On a target whose tokenizer is
//! not the one the list's first line names (another vocabulary size or
//! another digest), or whose `output` is of a type no row-list launch reads
//! ([`kernels::head_rows`]), the head is the full head, and the pick says why.
//! Beside the shipped list the unset pick names [`LEAD`], the part of it that English, code and
//! Korean use: a head read through a row map scores that one while the text keeps to it, and goes
//! to the shipped list for a text that does not (`runtime::reach`).
//! `full` is the full head; `wide` the shipped list widened ([`WIDE_BELOW`]); a path is that list,
//! any refusal of it by name, an `output` no row-list launch reads among them.
//!
//! The shipped list leaves out one id in ten of a technical English answer (`furnace`,
//! `limestone`, ` gases`), and a draft ends at an id outside its list. The widened list adds every
//! id below [`WIDE_BELOW`], where the merges of English and code are: 132,956 rows, under one id
//! in two hundred outside. What a row costs is the same launch whatever the round around it, so
//! unset picks by the `output`'s type ([`unset_wide`]).

use std::fmt;

use bloomery_levers::MtpHead;
use gguf::{GgmlType, Split};
use models::headpick::{
    HeadRowsError, HeadSet, ListDef, parse_head_rows, read_head_rows, vocab_sha256,
};

use super::place::PlaceError;
use crate::arch::draft::HEAD;
use crate::placement::{PlacementError, kernels};
use gguf::digest::sha256_hex;

/// The shipped list: Qwen3.8's Korean, Chinese and Japanese list at 76,000 rows.
pub const SHIPPED: ListDef = ListDef {
    name: "cjk-76000",
    path: "crates/model/data/mtp-head-rows-qwen38-cjk-76000.txt",
    text: include_str!("../../../data/mtp-head-rows-qwen38-cjk-76000.txt"),
    sha256: "e20c786dd2c1471343273c74794d93ae000f74efb844626d9fd9dc5a566a2cea",
};

/// The list that leads [`SHIPPED`]: the 45,829 of its rows that Korean, English and code use. What
/// it leaves out is Chinese and Japanese, and it costs 60 % of the rows a round.
pub const LEAD: ListDef = ListDef {
    name: "cd-45829",
    path: "crates/model/data/mtp-head-rows-qwen38-cd-45829.txt",
    text: include_str!("../../../data/mtp-head-rows-qwen38-cd-45829.txt"),
    sha256: "f93f388dc0f724ed046c84864535e424b2c95cbd019bc79c37916797d37ae829",
};

/// The ids the widened list adds to [`SHIPPED`]: every one below this.
pub const WIDE_BELOW: u32 = 100_000;

/// Whether an unset head over an `output` of type `ty` is the widened list. The types a file
/// carries whose round is 12 ms or longer (Qwen3.8-27B's IQ4_XS and Q4_K, Flash-Next's Q5_K): the
/// added rows are 1 % of it, the ids they catch 2 to 8 % of its tokens. Over the other types the
/// round is Qwen4-35B-A3B's, a third as long, and the shipped list stands.
fn unset_wide(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::IQ4_XS)
}

/// `pick` with every id below [`WIDE_BELOW`] in its list; the full head as it is.
fn widened(pick: HeadPick, why: HeadWhy) -> HeadPick {
    match pick.rows {
        HeadSet::Full => pick,
        HeadSet::List { ids, digest, .. } => HeadPick {
            rows: HeadSet::List {
                ids: (0..WIDE_BELOW)
                    .chain(ids.iter().copied().filter(|&id| id >= WIDE_BELOW))
                    .collect(),
                digest,
                lead: None,
            },
            why,
        },
    }
}

/// `pick` with the list in `text`, [`LEAD`]'s bytes, leading its own; the full head as it is. The
/// pick's tokenizer is the shipped list's by now and [`LEAD`] is that tokenizer's too, so every
/// refusal is of the crate's own bytes, and an error.
fn led(pick: HeadPick, text: &str, vocab: u32) -> Result<HeadPick, ShippedError> {
    let HeadSet::List { ids, digest, .. } = pick.rows else {
        return Ok(pick);
    };
    pinned(&LEAD, text)?;
    let what = format!("the shipped list {}", LEAD.name);
    let rows = match parse_head_rows(&what, text, vocab, &digest)? {
        HeadSet::Full => HeadSet::Full,
        HeadSet::List { ids: lead, .. } => HeadSet::List {
            ids,
            digest,
            lead: Some(lead),
        },
    };
    Ok(HeadPick {
        rows,
        why: pick.why,
    })
}

/// `text` refused by name when its SHA-256 is not `list`'s pin ([`ListDef::sha256`]).
fn pinned(list: &ListDef, text: &str) -> Result<(), ShippedError> {
    let got = sha256_hex(text.as_bytes());
    if got != list.sha256 {
        return Err(ShippedError::Pinned {
            path: list.path,
            want: list.sha256,
            got,
        });
    }
    Ok(())
}

/// Why a shipped list is not read.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ShippedError {
    #[error(
        "the shipped head list ({path}): its bytes digest to {got}, not the {want} the crate pins"
    )]
    Pinned {
        path: &'static str,
        want: &'static str,
        got: String,
    },
    #[error(transparent)]
    Rows(#[from] HeadRowsError),
}

/// Why a load's head was picked: the record's `from` and `why`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HeadWhy {
    /// Unset, and the target's tokenizer is the shipped list's.
    Shipped,
    /// Unset, the tokenizer the shipped list's, over an `output` whose type takes the
    /// widened list.
    Wide,
    /// Unset, and the target's tokenizer is not the shipped list's: the
    /// full head, with the reader's sentence.
    OtherTokenizer(String),
    /// Unset, and no row-list launch reads the target's `output`, of this type:
    /// the full head.
    WholeOutput(GgmlType),
    /// `BLOOMERY_MTP_HEAD_ROWS=full`.
    SetFull,
    /// `BLOOMERY_MTP_HEAD_ROWS=wide`.
    SetWide,
    /// `BLOOMERY_MTP_HEAD_ROWS=<path>`.
    SetList(String),
}

impl HeadWhy {
    /// The record's `from`: `shipped`, `shipped-wide`, `other-tokenizer`, `whole-output`
    /// or `set`.
    #[must_use]
    pub fn from_word(&self) -> &'static str {
        match self {
            HeadWhy::Shipped => "shipped",
            HeadWhy::Wide => "shipped-wide",
            HeadWhy::OtherTokenizer(_) => "other-tokenizer",
            HeadWhy::WholeOutput(_) => "whole-output",
            HeadWhy::SetFull | HeadWhy::SetWide | HeadWhy::SetList(_) => "set",
        }
    }
}

impl fmt::Display for HeadWhy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HeadWhy::Shipped => write!(
                f,
                "BLOOMERY_MTP_HEAD_ROWS unset: the shipped list {}, the target's \
                 tokenizer its own",
                SHIPPED.name
            ),
            HeadWhy::Wide => write!(
                f,
                "BLOOMERY_MTP_HEAD_ROWS unset: the shipped list {} and every id below \
                 {WIDE_BELOW}, the target's tokenizer its own",
                SHIPPED.name
            ),
            HeadWhy::OtherTokenizer(why) => write!(
                f,
                "BLOOMERY_MTP_HEAD_ROWS unset: the full head, the shipped list {} \
                 is another tokenizer's ({why})",
                SHIPPED.name
            ),
            HeadWhy::WholeOutput(ty) => write!(
                f,
                "BLOOMERY_MTP_HEAD_ROWS unset: the full head, no row-list launch reads the \
                 target's {ty} output"
            ),
            HeadWhy::SetFull => write!(f, "BLOOMERY_MTP_HEAD_ROWS=full"),
            HeadWhy::SetWide => write!(f, "BLOOMERY_MTP_HEAD_ROWS=wide"),
            HeadWhy::SetList(path) => write!(f, "BLOOMERY_MTP_HEAD_ROWS={path}"),
        }
    }
}

/// The head a drafted load scores with, and why.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadPick {
    pub rows: HeadSet,
    pub why: HeadWhy,
}

impl HeadPick {
    /// The record's `head`: `list` or `full`.
    #[must_use]
    pub fn head_word(&self) -> &'static str {
        match self.rows {
            HeadSet::Full => "full",
            HeadSet::List { .. } => "list",
        }
    }

    /// The rows of the list that leads the head's own ([`HeadSet::List`]'s `lead`).
    #[must_use]
    pub fn lead_of(&self) -> Option<usize> {
        match &self.rows {
            HeadSet::List {
                lead: Some(lead), ..
            } => Some(lead.len()),
            _ => None,
        }
    }

    /// The rows the head scores: the list's, or `vocab` for the full head.
    #[must_use]
    pub fn rows_of(&self, vocab: u32) -> usize {
        match &self.rows {
            HeadSet::Full => vocab as usize,
            HeadSet::List { ids, .. } => ids.len(),
        }
    }
}

/// The head `set` (`BLOOMERY_MTP_HEAD_ROWS` as `Levers::mtp_head_rows`
/// reads it) picks for the target file `target`, of `vocab` tokens: the
/// module doc's rule.
pub fn head_rows_of(
    set: Option<MtpHead<'_>>,
    target: &Split,
    vocab: u32,
) -> Result<HeadPick, HeadListError> {
    let whole = target.find(HEAD).map(|(_, t)| t.ty);
    let whole = whole.filter(|&ty| !kernels::head_rows(ty));
    match set {
        Some(MtpHead::Full) => Ok(HeadPick {
            rows: HeadSet::Full,
            why: HeadWhy::SetFull,
        }),
        Some(MtpHead::Wide) => {
            if let Some(ty) = whole {
                return Err(PlaceError::from(no_row_list(ty)).into());
            }
            let pick = tokenizer_rows(target, vocab)?;
            match &pick.why {
                HeadWhy::OtherTokenizer(why) => Err(HeadListError::WideTokenizer(why.clone())),
                _ => Ok(widened(pick, HeadWhy::SetWide)),
            }
        }
        Some(MtpHead::List(path)) => {
            if let Some(ty) = whole {
                return Err(PlaceError::from(no_row_list(ty)).into());
            }
            Ok(HeadPick {
                rows: read_head_rows(path, target, vocab).map_err(PlaceError::from)?,
                why: HeadWhy::SetList(path.display().to_string()),
            })
        }
        None => match whole {
            Some(ty) => Ok(HeadPick {
                rows: HeadSet::Full,
                why: HeadWhy::WholeOutput(ty),
            }),
            None => {
                let pick = tokenizer_rows(target, vocab)?;
                match target.find(HEAD) {
                    Some((_, t)) if unset_wide(t.ty) => Ok(widened(pick, HeadWhy::Wide)),
                    _ => Ok(led(pick, LEAD.text, vocab)?),
                }
            }
        },
    }
}

/// The shipped list where `target`'s tokenizer, of `vocab` tokens, is the list's, else the full
/// head: the tokenizer's half of [`head_rows_of`]'s unset rule, for a draft whose head is not the
/// target's `output`. No list leads it.
pub fn tokenizer_rows(target: &Split, vocab: u32) -> Result<HeadPick, HeadListError> {
    let digest = vocab_sha256(target).map_err(PlaceError::from)?;
    Ok(shipped_rows(SHIPPED.text, vocab, &digest)?)
}

/// The refusal of a row list over a target `output` of type `ty`
/// ([`kernels::head_rows`]).
pub(super) fn no_row_list(ty: GgmlType) -> PlacementError {
    PlacementError::Tensor {
        name: HEAD.to_string(),
        detail: format!(
            "is {ty}, which no row-list launch of the MTP draft's head reads: its head is the \
             full one (BLOOMERY_MTP_HEAD_ROWS=full)"
        ),
    }
}

/// The shipped list's bytes `text` read for a target of `vocab` tokens whose
/// tokenizer digests to `digest`: refused by name when `text`'s SHA-256 is
/// not [`SHIPPED`]'s pin ([`ListDef::sha256`]), the full head when the
/// list's vocabulary or digest is not the target's, else the list; any
/// other refusal of the reader is the error.
pub fn shipped_rows(text: &str, vocab: u32, digest: &[u8; 32]) -> Result<HeadPick, ShippedError> {
    pinned(&SHIPPED, text)?;
    let what = format!("the shipped list {}", SHIPPED.name);
    match parse_head_rows(&what, text, vocab, digest) {
        Ok(rows) => Ok(HeadPick {
            rows,
            why: HeadWhy::Shipped,
        }),
        Err(e @ (HeadRowsError::Vocab { .. } | HeadRowsError::Digest { .. })) => Ok(HeadPick {
            rows: HeadSet::Full,
            why: HeadWhy::OtherTokenizer(e.to_string()),
        }),
        Err(e) => Err(e.into()),
    }
}

/// Why [`head_rows_of`] picked no head.
#[derive(Debug, thiserror::Error)]
pub enum HeadListError {
    #[error(
        "BLOOMERY_MTP_HEAD_ROWS=wide: the widened list is the shipped one's, of another tokenizer \
         than the target's ({0})"
    )]
    WideTokenizer(String),
    #[error(transparent)]
    Shipped(#[from] ShippedError),
    #[error(transparent)]
    Place(#[from] PlaceError),
}

#[cfg(test)]
mod tests {
    use super::{
        HeadWhy, LEAD, SHIPPED, ShippedError, WIDE_BELOW, led, shipped_rows, unset_wide, widened,
    };
    use models::headpick::{HEAD_ROWS_FORMAT, HeadRowsError, HeadSet};

    /// The digest the shipped list's first line names, as bytes.
    fn named_digest() -> [u8; 32] {
        let first = SHIPPED.text.lines().next().expect("a first line");
        let hexs = first
            .split_whitespace()
            .find_map(|w| w.strip_prefix("vocab_sha256="))
            .expect("a vocab_sha256 field");
        let mut d = [0u8; 32];
        for (i, b) in d.iter_mut().enumerate() {
            *b = u8::from_str_radix(&hexs[2 * i..2 * i + 2], 16).expect("hex");
        }
        d
    }

    /// The shipped list reads as its first line says: Qwen3.8's vocabulary,
    /// 76,000 ascending ids, on a target of the digest it names.
    #[test]
    fn shipped_list_reads_on_its_own_tokenizer() {
        let first = SHIPPED.text.lines().next().expect("a first line");
        assert!(first.starts_with(HEAD_ROWS_FORMAT), "{first}");
        assert!(first.contains(" vocab=248320 rows=76000 "), "{first}");
        let pick = shipped_rows(SHIPPED.text, 248_320, &named_digest()).expect("the shipped list");
        assert_eq!(pick.why, HeadWhy::Shipped);
        match pick.rows {
            HeadSet::List { ids, digest, lead } => {
                assert_eq!(ids.len(), 76_000);
                assert_eq!(digest, named_digest());
                assert_eq!(lead, None, "a pick by the tokenizer alone");
            }
            HeadSet::Full => panic!("the full head"),
        }
    }

    /// The leading list is of the shipped one's tokenizer and a part of it, in its order: 45,829
    /// ids. A target of another tokenizer keeps the full head, and no other list is led by it.
    #[test]
    fn the_leading_list_is_a_part_of_the_shipped_one() {
        let first = |l: &super::ListDef| l.text.lines().next().expect("a first line").to_string();
        assert_eq!(
            first(&LEAD).replace("rows=45829", "rows=76000"),
            first(&SHIPPED)
        );
        let pick = shipped_rows(SHIPPED.text, 248_320, &named_digest()).expect("the shipped list");
        let pick = led(pick, LEAD.text, 248_320).expect("the two lists");
        assert_eq!(
            (pick.lead_of(), pick.rows_of(248_320)),
            (Some(45_829), 76_000)
        );
        assert_eq!(pick.why, HeadWhy::Shipped);
        let HeadSet::List {
            ids,
            digest,
            lead: Some(lead),
        } = pick.rows.clone()
        else {
            panic!("no leading list");
        };
        assert_eq!(digest, named_digest());
        assert!(lead.iter().all(|id| ids.binary_search(id).is_ok()));
        assert_eq!(widened(pick, HeadWhy::Wide).lead_of(), None);

        let mut other = named_digest();
        other[0] ^= 1;
        let full = shipped_rows(SHIPPED.text, 248_320, &other).expect("a pick");
        assert_eq!(led(full.clone(), LEAD.text, 248_320), Ok(full));
    }

    /// The leading list's bytes are pinned, and one over another tokenizer than the list it leads
    /// is refused by name, never read as no list.
    #[test]
    fn a_changed_leading_list_is_refused_by_name() {
        let pick = shipped_rows(SHIPPED.text, 248_320, &named_digest()).expect("the shipped list");
        let id = LEAD.text.replacen("\n7\n", "\n8\n", 1);
        let err = led(pick.clone(), &id, 248_320).expect_err("refused");
        assert!(matches!(err, ShippedError::Pinned { .. }), "{err}");
        assert!(err.to_string().contains(LEAD.path), "{err}");
        let mut other = pick;
        if let HeadSet::List { digest, .. } = &mut other.rows {
            digest[0] ^= 1;
        }
        let err = led(other, LEAD.text, 248_320).expect_err("refused");
        assert!(
            matches!(err, ShippedError::Rows(HeadRowsError::Digest { .. })),
            "{err}"
        );
    }

    /// The widened list is ascending, holds the shipped one and every id below
    /// [`WIDE_BELOW`], and nothing else; the full head stays whole.
    #[test]
    fn the_widened_list_is_the_shipped_one_and_every_low_id() {
        let pick = shipped_rows(SHIPPED.text, 248_320, &named_digest()).expect("the shipped list");
        let HeadSet::List { ids: shipped, .. } = pick.rows.clone() else {
            panic!("the full head");
        };
        let wide = widened(pick, HeadWhy::Wide);
        assert_eq!(wide.why, HeadWhy::Wide);
        let HeadSet::List { ids, digest, lead } = wide.rows else {
            panic!("the full head");
        };
        assert_eq!(lead, None);
        assert_eq!((ids.len(), digest), (132_956, named_digest()));
        assert!(ids.windows(2).all(|w| w[0] < w[1]), "ascending");
        assert!(shipped.iter().all(|id| ids.binary_search(id).is_ok()));
        let low = ids.iter().take_while(|&&id| id < WIDE_BELOW).count();
        assert_eq!(low, WIDE_BELOW as usize);
        let mut other = named_digest();
        other[0] ^= 1;
        let full = shipped_rows(SHIPPED.text, 248_320, &other).expect("a pick");
        assert_eq!(widened(full.clone(), HeadWhy::Wide), full);
    }

    /// The types of the files whose round is long take the widened list unset,
    /// the ones the shipped list was picked on do not.
    #[test]
    fn the_long_rounds_outputs_take_the_widened_list_unset() {
        use gguf::GgmlType as T;
        assert!([T::Q4_K, T::Q5_K, T::IQ4_XS].into_iter().all(unset_wide));
        assert!(
            ![T::Q8_0, T::BF16, T::MXFP8, T::Q6_K]
                .into_iter()
                .any(unset_wide)
        );
    }

    /// Another tokenizer's target, by digest or by vocabulary size, gets the
    /// full head and the reader's sentence; the bytes are still pinned.
    #[test]
    fn shipped_list_on_another_tokenizer_is_the_full_head() {
        let mut other = named_digest();
        other[0] ^= 1;
        let pick = shipped_rows(SHIPPED.text, 248_320, &other).expect("a pick");
        assert_eq!(pick.rows, HeadSet::Full);
        assert!(
            matches!(&pick.why, HeadWhy::OtherTokenizer(w) if w.contains("vocab_sha256")),
            "{:?}",
            pick.why
        );
        let pick = shipped_rows(SHIPPED.text, 151_936, &named_digest()).expect("a pick");
        assert_eq!(pick.rows, HeadSet::Full);
        assert!(
            matches!(&pick.why, HeadWhy::OtherTokenizer(w) if w.contains("vocabulary of 248320")),
            "{:?}",
            pick.why
        );
    }

    /// One byte of the list changed — a hex digit of its digest line, still
    /// a well-formed line, or an id — is refused by name by the pin, before
    /// the reader could take it for another tokenizer's list.
    #[test]
    fn a_changed_byte_of_the_shipped_list_is_refused_by_name() {
        let at = SHIPPED.text.find("vocab_sha256=").expect("the field") + "vocab_sha256=".len();
        let mut bytes = SHIPPED.text.as_bytes().to_vec();
        bytes[at] = if bytes[at] == b'0' { b'1' } else { b'0' };
        let line = String::from_utf8(bytes).expect("ascii");
        let err = shipped_rows(&line, 248_320, &named_digest()).expect_err("refused");
        assert!(matches!(err, ShippedError::Pinned { .. }), "{err}");
        assert!(err.to_string().contains("the crate pins"), "{err}");
        let id = SHIPPED.text.replacen("\n7\n", "\n8\n", 1);
        let err = shipped_rows(&id, 248_320, &named_digest()).expect_err("refused");
        assert!(matches!(err, ShippedError::Pinned { .. }), "{err}");
        assert!(!matches!(
            err,
            ShippedError::Rows(HeadRowsError::Digest { .. })
        ));
    }
}
