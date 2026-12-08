//! The prompt cache's budget of a Mac server when `--cache-ram` is not given, and the line a start
//! prints for it.
//!
//! The saved sequences of the prompt cache live in the host's RAM, which on this machine is the
//! one pool of unified memory the weights and the K/V rows are in. An unset `--cache-ram` is
//! therefore not "off" and not "as much as the common default", but the least of three bounds:
//!
//! 1. the common default, [`serve::cachepolicy::CACHE_RAM_DEFAULT`] (8 GiB);
//! 2. one eighth of this Mac's physical memory ([`PHYSICAL_DIVISOR`]);
//! 3. half of what the open's room rule leaves free after the load ([`ROOM_DIVISOR`],
//!    [`crate::agent::fit::Judged::left_after_load`]).
//!
//! The divisors are design values, not measured ones: a cache that may take a whole eighth of the
//! memory and half of the room the load left stays clear of the weights and the K/V rows the
//! session already holds. A budget of 0 is off, never an error: a start with no prompt cache still
//! serves correctly (every state is computed again), and the line names the bound that set it.
//! `--cache-ram N` is taken as given, and `--cache-ram 0` is off. A family with no byte form of its
//! sequence starts with the cache off and says so; its explicit flag keeps the named refusal
//! ([`crate::agent::flags::hold_cache`]).
//!
//! A drafting server keeps the cache like any other: `--draft` changes neither the default's rule
//! nor the flag's meaning (the draft's side rides in the saved state, `serve::target_seq`).

use serve::cachepolicy::CACHE_RAM_DEFAULT;

/// The physical memory's share the cache may take at most: one eighth. A design value.
pub const PHYSICAL_DIVISOR: u64 = 8;

/// The share of the room the load leaves the cache may take at most: one half. A design value.
pub const ROOM_DIVISOR: u64 = 2;

/// The bound that set a default budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    /// The common default.
    Default,
    /// One eighth of the physical memory.
    Physical,
    /// Half of what the room rule leaves after the load.
    Room,
}

/// A default budget: the bytes, the bound that set them and the three terms they were read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// The cache's bytes; 0 is off.
    pub bytes: u64,
    /// The bound that set `bytes`: where two bounds are equal, the earlier of [`Bound`]'s order.
    pub bound: Bound,
    /// The physical memory it was read at.
    pub physical: u64,
    /// The bytes the room rule left after the load.
    pub left: u64,
    /// The common default it was cut from.
    pub default: u64,
}

/// The default budget at `physical` bytes of memory, `left` bytes of room after the load and the
/// common `default`: the least of `default`, `physical / 8` and `left / 2`, with the bound that
/// held it. Pure: the three terms are the whole input.
#[must_use]
pub fn budget(physical: u64, left: u64, default: u64) -> Budget {
    let bounds = [
        (default, Bound::Default),
        (physical / PHYSICAL_DIVISOR, Bound::Physical),
        (left / ROOM_DIVISOR, Bound::Room),
    ];
    // The first of equal terms wins (`min_by_key` keeps the first minimum), so a tie names the
    // earlier bound, always the same one.
    let (bytes, bound) = bounds
        .into_iter()
        .min_by_key(|&(bytes, _)| bytes)
        .expect("three bounds");
    Budget {
        bytes,
        bound,
        physical,
        left,
        default,
    }
}

/// This Mac's physical memory, in bytes.
#[cfg(target_os = "macos")]
#[must_use]
pub fn physical_memory() -> u64 {
    objc2_foundation::NSProcessInfo::processInfo().physicalMemory()
}

/// What a start holds of the prompt cache's budget: how it came to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ram {
    /// `--cache-ram` was given: the bytes, 0 for off.
    Asked(u64),
    /// No flag: the default's rule read the terms.
    Default(Budget),
    /// No flag, and the family's session keeps no byte form of its sequence: the cache is off.
    NoByteForm,
}

impl Ram {
    /// The start's budget: the flag as given, else [`budget`] of the terms `read` gives (not
    /// called where the flag is given or where the family keeps no byte form (`keeps` false)).
    /// A draft beside the cache changes nothing here.
    pub fn of(asked: Option<u64>, keeps: bool, read: impl FnOnce() -> Budget) -> Ram {
        match asked {
            Some(bytes) => Ram::Asked(bytes),
            None if !keeps => Ram::NoByteForm,
            None => Ram::Default(read()),
        }
    }

    /// The bytes the engine's cache may hold.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        match self {
            Ram::Asked(bytes) => *bytes,
            Ram::Default(b) => b.bytes,
            Ram::NoByteForm => 0,
        }
    }

    /// The start's line for `family`: the budget and what set it, so that a cache that is off says
    /// why and a cache that is on says how large and by which bound.
    #[must_use]
    pub fn line(&self, family: &str) -> String {
        let head = "bloomery-serve-metal: prompt cache";
        match self {
            Ram::Asked(0) => format!("{head} off (--cache-ram 0)"),
            Ram::Asked(bytes) => format!("{head} of up to {bytes} bytes (--cache-ram)"),
            Ram::NoByteForm => format!(
                "{head} off: a {family} session keeps no byte form of its sequence (--cache-ram \
                 and --slot-save-path are refused by name)"
            ),
            Ram::Default(b) => {
                let why = match b.bound {
                    Bound::Default => format!(
                        "the common default {} bytes was the least of the three bounds",
                        b.default
                    ),
                    Bound::Physical => format!(
                        "one eighth of this Mac's {} bytes of memory was the least of the three \
                         bounds",
                        b.physical
                    ),
                    Bound::Room => format!(
                        "half of the {} bytes the room leaves after the load was the least of \
                         the three bounds",
                        b.left
                    ),
                };
                if b.bytes == 0 {
                    format!("{head} off (default of 0 bytes: {why})")
                } else {
                    format!("{head} of up to {} bytes (default: {why})", b.bytes)
                }
            }
        }
    }
}

/// The budget of a start: the flag as given, else the default's rule at this Mac's memory and the
/// `left` bytes the room rule leaves after the load; `keeps` is whether the family's session keeps
/// a byte form of its sequence ([`Ram::of`]).
#[cfg(target_os = "macos")]
#[must_use]
pub fn start_ram(asked: Option<u64>, keeps: bool, left: u64) -> Ram {
    Ram::of(asked, keeps, || {
        budget(physical_memory(), left, CACHE_RAM_DEFAULT)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// Each bound decides once, and the budget names it: a Mac of 128 GiB with 100 GiB left takes
    /// the common 8 GiB (an eighth is 16 GiB, half the room 50 GiB); a Mac of 32 GiB takes 4 GiB,
    /// an eighth; a tight room of 6 GiB takes 3 GiB, half of it; equal terms name the earlier bound. Mutants: a divisor changed, the bound named by the wrong
    /// order, the `min` as a `max`.
    #[test]
    fn each_bound_decides_once_and_is_named() {
        let b = budget(128 * GIB, 100 * GIB, 8 * GIB);
        assert_eq!((b.bytes, b.bound), (8 * GIB, Bound::Default), "{b:?}");
        let b = budget(32 * GIB, 100 * GIB, 8 * GIB);
        assert_eq!((b.bytes, b.bound), (4 * GIB, Bound::Physical), "{b:?}");
        let b = budget(128 * GIB, 6 * GIB, 8 * GIB);
        assert_eq!((b.bytes, b.bound), (3 * GIB, Bound::Room), "{b:?}");
        // The terms ride with the answer.
        assert_eq!(
            (b.physical, b.left, b.default),
            (128 * GIB, 6 * GIB, 8 * GIB)
        );
        // A tie names the earlier bound: 64 GiB is 8 GiB an eighth, the default's own figure.
        let b = budget(64 * GIB, 100 * GIB, 8 * GIB);
        assert_eq!((b.bytes, b.bound), (8 * GIB, Bound::Default));
        let b = budget(64 * GIB, 16 * GIB, 8 * GIB);
        assert_eq!((b.bytes, b.bound), (8 * GIB, Bound::Default));
        let b = budget(1000 * GIB, 16 * GIB, 100 * GIB);
        assert_eq!((b.bytes, b.bound), (8 * GIB, Bound::Room));
    }

    /// A room the load left nothing of, or none the census read, is a budget of 0 that names the
    /// room: the cache is off and the line says which bound made it so, never an error. A default
    /// of 0 and a Mac that reports no memory are 0 by their own bounds. Mutant: a saturating
    /// subtraction missing upstream, or 0 reported as the default.
    #[test]
    fn a_bound_of_zero_is_off_and_names_its_bound() {
        let b = budget(64 * GIB, 0, 8 * GIB);
        assert_eq!((b.bytes, b.bound), (0, Bound::Room));
        let b = budget(64 * GIB, 1, 8 * GIB);
        assert_eq!(
            (b.bytes, b.bound),
            (0, Bound::Room),
            "half of one byte is none"
        );
        let b = budget(0, 10 * GIB, 8 * GIB);
        assert_eq!((b.bytes, b.bound), (0, Bound::Physical));
        let b = budget(64 * GIB, 10 * GIB, 0);
        assert_eq!((b.bytes, b.bound), (0, Bound::Default));
    }

    /// The flag as given wins over every bound and the rule's terms are not read for it: `N` is
    /// taken as given even where it passes the three bounds, and 0 is off. A family with no byte
    /// form starts off, and its terms are not read either. Mutants: the flag capped by the
    /// bounds, the terms read when the flag is given.
    #[test]
    fn the_flag_as_given_wins_and_a_family_with_no_byte_form_is_off() {
        let never = || -> Budget { panic!("the terms are read only for a default") };
        for asked in [0, 1, 10 * GIB, 1000 * GIB] {
            let r = Ram::of(Some(asked), true, never);
            assert_eq!((r, r.bytes()), (Ram::Asked(asked), asked));
            let r = Ram::of(Some(asked), false, never);
            assert_eq!(
                r,
                Ram::Asked(asked),
                "an explicit flag keeps its named refusal"
            );
        }
        assert_eq!(
            Ram::of(None, false, never),
            Ram::NoByteForm,
            "no byte form, no flag"
        );
        assert_eq!(Ram::NoByteForm.bytes(), 0);
        let r = Ram::of(None, true, || budget(32 * GIB, 100 * GIB, 8 * GIB));
        assert_eq!(r.bytes(), 4 * GIB);
    }

    /// The start line names the budget and which bound set it, or why the cache is off: a flag
    /// given, a flag 0, each of the three bounds, a bound of 0, and a family with no byte form.
    /// The figures in each line are the inputs'. Mutants: a line that never says why, a bound
    /// named for another's figure.
    #[test]
    fn the_start_line_says_the_budget_and_what_set_it() {
        let line = |r: Ram| r.line("qwen35moe");
        assert_eq!(
            line(Ram::Asked(256 << 20)),
            "bloomery-serve-metal: prompt cache of up to 268435456 bytes (--cache-ram)"
        );
        assert_eq!(
            line(Ram::Asked(0)),
            "bloomery-serve-metal: prompt cache off (--cache-ram 0)"
        );
        assert_eq!(
            line(Ram::NoByteForm),
            "bloomery-serve-metal: prompt cache off: a qwen35moe session keeps no byte form of \
             its sequence (--cache-ram and --slot-save-path are refused by name)"
        );
        let on = |b: Budget| line(Ram::Default(b));
        assert_eq!(
            on(budget(128 * GIB, 100 * GIB, 8 * GIB)),
            "bloomery-serve-metal: prompt cache of up to 8589934592 bytes (default: the common \
             default 8589934592 bytes was the least of the three bounds)"
        );
        assert_eq!(
            on(budget(32 * GIB, 100 * GIB, 8 * GIB)),
            "bloomery-serve-metal: prompt cache of up to 4294967296 bytes (default: one eighth of \
             this Mac's 34359738368 bytes of memory was the least of the three bounds)"
        );
        assert_eq!(
            on(budget(128 * GIB, 6 * GIB, 8 * GIB)),
            "bloomery-serve-metal: prompt cache of up to 3221225472 bytes (default: half of the \
             6442450944 bytes the room leaves after the load was the least of the three bounds)"
        );
        assert_eq!(
            on(budget(128 * GIB, 0, 8 * GIB)),
            "bloomery-serve-metal: prompt cache off (default of 0 bytes: half of the 0 bytes the \
             room leaves after the load was the least of the three bounds)"
        );
    }
}
