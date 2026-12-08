//! Architectures on this backend: each one's token count, host arithmetic
//! that builds on every OS, and on macOS the session that runs its tokens.
//!
//! This file is the table that tells a model file's architecture string from
//! the family that serves it: the one place where a start's fit check
//! ([`fit_at`]) and the flags a family takes ([`takes`]) pick a family. A
//! string no row names is the qwen3moe session's ([`DEFAULT`]), whose check
//! refuses by name what it does not run.

pub mod inkling2;
pub mod qwen3moe;
pub mod qwen4exp;

#[cfg(target_os = "macos")]
use std::path::Path;

#[cfg(target_os = "macos")]
use gguf::Split;

#[cfg(target_os = "macos")]
use crate::plan::{Fits, Unfit};

/// What a family takes of the start's flags: the optional parts of its session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Takes {
    /// The architecture string of the files the row is about.
    pub arch: &'static str,
    /// `--draft lookup`: the session verifies an n-gram lookup drafted window.
    pub draft_lookup: bool,
    /// `--draft mtp`: the session takes an MTP draft sidecar.
    pub draft_mtp: bool,
    /// `BLOOMERY_METAL_MX8`: the files hold an MXFP8 coda whose layout it picks.
    pub mx8: bool,
    /// `--mmproj`: the session takes images (`session::media`).
    pub image: bool,
    /// `--cache-ram` and `--slot-save-path`: the session keeps a byte form of its sequence
    /// ([`runtime::seqbytes::SeqBytes`], what the target's `seq_bytes` answers), which the prompt
    /// cache and the cache files hold. A family with none is refused both flags by name, before
    /// anything is fetched ([`crate::agent::fit::of_path`]).
    pub cache: bool,
}

/// The families that are not the default session, a row each.
pub const FAMILIES: &[Takes] = &[
    Takes {
        arch: inkling2::ARCH,
        draft_lookup: true,
        draft_mtp: false,
        mx8: true,
        image: true,
        cache: true,
    },
    Takes {
        arch: qwen4exp::ARCH,
        draft_lookup: true,
        draft_mtp: true,
        mx8: false,
        image: true,
        cache: true,
    },
    Takes {
        arch: inkling2::ARCH_LOOP,
        draft_lookup: true,
        draft_mtp: false,
        mx8: true,
        image: true,
        cache: true,
    },
];

/// What the session every other architecture string goes to takes: lookup and MTP drafts and a
/// byte form of its sequence (`arch::qwen3moe::session::state`, `qwen3moe-seq-v1`), and no MXFP8
/// coda and no image.
pub const DEFAULT: Takes = Takes {
    arch: "",
    draft_lookup: true,
    draft_mtp: true,
    mx8: false,
    image: false,
    cache: true,
};

/// What the family of a file of architecture `arch` takes of the flags.
#[must_use]
pub fn takes(arch: Option<&str>) -> Takes {
    FAMILIES
        .iter()
        .find(|row| Some(row.arch) == arch)
        .copied()
        .unwrap_or(DEFAULT)
}

/// What the file `split` asks of the device, read from its header alone, by the family that
/// serves its architecture: its check at `asked` cache rows (unasked: the rows an open takes by
/// default, at most `cap`, cut to `free`) and the open's room rule at `free` bytes. `model` names
/// the file in a refusal.
///
/// # Errors
/// [`Unfit`], in the class a start ends in.
#[cfg(target_os = "macos")]
pub fn fit_at(
    split: &Split,
    model: &Path,
    asked: Option<usize>,
    cap: usize,
    free: u64,
) -> Result<Fits, Unfit> {
    match split.architecture() {
        Some(inkling2::ARCH | inkling2::ARCH_LOOP) => {
            inkling2::plan::fit_at(split, model, asked, cap, free)
        }
        Some(qwen4exp::ARCH) => qwen4exp::plan::fit_at(split, model, asked, cap, free),
        _ => qwen3moe::plan::fit_at(split, model, asked, cap, free),
    }
}

/// A GGUF file for a test of the start's fit check: the bytes of the header and tensor table of the
/// family the open takes for any file no other row names, and the length of the file with its
/// tensor data.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn synthetic_header() -> (Vec<u8>, u64) {
    qwen3moe::check::tests::synthetic_header()
}

/// The open's room rule ([`crate::agent::fit::room_at_open`]) at the session of `rows` cache rows
/// of the synthetic file `split`, as a test of the start's hand-over reads it: `judged` is the
/// start's figure, `read` the census an open no start judged takes, the refusal its words.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn synthetic_room_at_open(
    split: &Split,
    rows: usize,
    judged: Option<&crate::agent::fit::Judged>,
    read: impl FnOnce() -> u64,
) -> Result<(), String> {
    let checked = qwen3moe::check::check(split, rows)
        .checked
        .expect("the synthetic file checks at these rows");
    crate::agent::fit::room_at_open(
        judged,
        split,
        &checked,
        qwen3moe::session::CHECKPOINT_EVERY,
        || Ok(read()),
    )
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A family is told by its architecture string, and a string no row names is the open's
    /// default session: the one that takes a draft and no MXFP8 coda. Mutant: a lookup that
    /// returns the first row for every string.
    #[test]
    fn a_file_takes_the_flags_of_the_family_its_architecture_names() {
        for arch in [inkling2::ARCH, inkling2::ARCH_LOOP] {
            let ink = takes(Some(arch));
            assert_eq!(
                (ink.draft_lookup, ink.draft_mtp, ink.mx8),
                (true, false, true),
                "{arch}"
            );
        }
        let q4 = takes(Some(qwen4exp::ARCH));
        assert_eq!(
            (q4.draft_lookup, q4.draft_mtp, q4.mx8, q4.image),
            (true, true, false, true)
        );
        for arch in [Some("qwen35moe"), Some("qwen3moe"), Some("llama"), None] {
            let other = takes(arch);
            assert_eq!(
                (other.draft_lookup, other.draft_mtp, other.mx8),
                (true, true, false),
                "{arch:?}"
            );
        }
    }
}
