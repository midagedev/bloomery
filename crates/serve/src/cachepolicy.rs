//! The cache options, one owner every seat reads: how much a server keeps ([`CACHE_RAM`], the
//! prompt cache's host RAM; [`KV_FLOOR`], the card's K/V positions before routed experts give way;
//! [`CHECKPOINT_BUDGET`], the host bytes one sequence's checkpoints may hold), for how long
//! ([`CACHE_TTL`]), and whether a long request's K/V room goes back when the sequence ends
//! ([`KV_GIVEBACK`]). [`CachePolicy`] parses the five flags (the pattern of
//! [`ScriptFlags`](crate::flag::ScriptFlags)): the CUDA seats (`SeatFlags::parse`), `bloomery-serve`
//! and `bloomery-serve-metal` all take it from here, so a flag has one spelling, one grammar and
//! one refusal text in every server.
//!
//! A seat that cannot honour a flag refuses it by name at the start and never ignores it:
//! [`CachePolicy::refuse`] holds the seat's [`Owns`] (what the support table says it attaches)
//! against the flags given. A server started with none of the five behaves as it did before they
//! existed: the default policy is today's values ([`CachePolicy::default`]).

use std::fmt;
use std::time::Duration;

use crate::flag::number;

/// `--cache-ram MIB`: the host RAM the prompt cache may hold saved states in, llama-server's flag.
pub const CACHE_RAM: &str = "--cache-ram";
/// `--cache-ttl SECONDS`: how long a cached state may sit idle before it is dropped: a prompt-cache
/// entry, and the sequence a free slot holds (`serve::SlotConfig::cache_ttl`). The next request
/// that needed it prefills again.
pub const CACHE_TTL: &str = "--cache-ttl";
/// `--kv-floor POSITIONS|off`: the K/V positions a plan holds on the card before routed experts
/// give way (the spelling of `BLOOMERY_KV_FLOOR`).
pub const KV_FLOOR: &str = "--kv-floor";
/// `--kv-giveback off|reset`: whether a sequence's K/V room goes back when the sequence ends.
pub const KV_GIVEBACK: &str = "--kv-giveback";
/// `--checkpoint-budget SIZE`: the host bytes one sequence's checkpoints may hold (the spelling of
/// `BLOOMERY_CKPT_BUDGET`).
pub const CHECKPOINT_BUDGET: &str = "--checkpoint-budget";

/// The most the prompt cache holds when `--cache-ram` is not given, in bytes: llama-server's
/// `--cache-ram` default, 8 GiB. A design value (the cap every seat's default rule starts from
/// and a Mac's rule cuts further, `bloomery-metal` `agent::cacheram`), not a measured one.
pub const CACHE_RAM_DEFAULT: u64 = 8192 << 20;

/// The five flags, in the order the usage lists them.
pub const FLAGS: [&str; 5] = [
    CACHE_RAM,
    CACHE_TTL,
    KV_FLOOR,
    KV_GIVEBACK,
    CHECKPOINT_BUDGET,
];

/// The lever [`KV_FLOOR`] stands for. A CUDA start does not read the flag through [`CachePolicy`]:
/// the launcher takes it out of the arguments with the placement flags and hands the lever over in
/// place of the environment's (`llama_place::Flags::levers`, one `override_with`), so a seat's own
/// parser that is handed the flag is refused ([`CachePolicy::refuse`]).
pub const KV_FLOOR_LEVER: &str = "BLOOMERY_KV_FLOOR";

/// The longest `--cache-ttl`: a year, past which 0 says never. A larger figure is refused by name,
/// so that no clock sum made from it overflows.
pub const TTL_MAX: u64 = 365 * 24 * 3600;

/// The usage of each flag and what it sets, one line each.
const HELP: [(&str, &str); 5] = [
    (
        "--cache-ram MIB",
        "host RAM, in MiB, the prompt cache may hold saved states in; 0 turns it off; unset, the seat's own rule",
    ),
    (
        "--cache-ttl SECONDS",
        "drop a prompt-cache state and an idle slot's sequence after this many idle seconds, the next request prefills again; 0, the default, keeps them until room is needed",
    ),
    (
        "--kv-floor POSITIONS|off",
        "K/V positions the card holds before routed experts give way; off, the whole context; replaces BLOOMERY_KV_FLOOR",
    ),
    (
        "--kv-giveback off|reset",
        "reset restores the card experts a long request demoted for its K/V when its sequence ends, on a seat whose support row attaches it (docs/support.tsv giveback); off, the default, leaves them demoted until the load ends",
    ),
    (
        "--checkpoint-budget SIZE",
        "host bytes one sequence's checkpoints may hold, 512M, 4G or a byte count; default 4G; replaces BLOOMERY_CKPT_BUDGET",
    ),
];

/// The five flags' usage, one line each, for a `--help` that lists them: the flag and its value,
/// then what it sets.
#[must_use]
pub fn help() -> String {
    HELP.iter()
        .map(|(usage, what)| format!("  {usage:<26}{what}\n"))
        .collect()
}

/// What `--kv-floor` says: the load's own default, the whole context, or a count of positions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Floor {
    /// Not given: the load's own default (the lever, else the seat's).
    #[default]
    Unset,
    /// `off`: the spread runs at the whole context.
    Off,
    /// This many positions.
    At(u64),
}

impl Floor {
    /// The largest floor: what `BLOOMERY_KV_FLOOR` takes.
    pub const MAX: u64 = u32::MAX as u64;

    /// `value` as the flag's: `off`, or a whole number from 1 to [`Floor::MAX`], digits only with
    /// no leading zero, as the lever reads it.
    fn parse(flag: &str, value: &str) -> Result<Floor, String> {
        if value == "off" {
            return Ok(Floor::Off);
        }
        let whole = !value.is_empty()
            && value.bytes().all(|b| b.is_ascii_digit())
            && (value.len() == 1 || !value.starts_with('0'));
        match value.parse::<u64>() {
            Ok(n) if whole && (1..=Floor::MAX).contains(&n) => Ok(Floor::At(n)),
            _ => Err(format!(
                "{flag} {value:?}: it takes off, or a whole number from 1 to {} (base 10, no sign \
                 or leading zero)",
                Floor::MAX
            )),
        }
    }
}

impl fmt::Display for Floor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Floor::Unset => f.write_str("unset"),
            Floor::Off => f.write_str("off"),
            Floor::At(n) => write!(f, "{n}"),
        }
    }
}

/// What `--kv-giveback` says.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Giveback {
    /// `off`: a sequence's K/V room stays as it grew.
    #[default]
    Off,
    /// `reset`: the room goes back when a request that cannot reuse the held prefix resets the
    /// sequence.
    Reset,
}

impl Giveback {
    fn parse(flag: &str, value: &str) -> Result<Giveback, String> {
        match value {
            "off" => Ok(Giveback::Off),
            "reset" => Ok(Giveback::Reset),
            _ => Err(format!("{flag} {value:?}: it takes off or reset")),
        }
    }
}

/// Whether a seat attaches an owner a flag stands on, as `docs/support.tsv` states its cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Has {
    /// The seat attaches it.
    Yes,
    /// The owner applies and the seat does not attach it.
    Missing,
    /// The owner has nothing to do on this seat.
    Na,
}

impl Has {
    /// The state's word in the table.
    const fn state(self) -> &'static str {
        match self {
            Has::Yes => "attached",
            Has::Missing => "missing",
            Has::Na => "na",
        }
    }
}

/// The owners the cache flags stand on, as a seat attaches them: the prompt cache behind
/// [`CACHE_RAM`], the K/V floor behind [`KV_FLOOR`], the K/V floor's give-back behind
/// [`KV_GIVEBACK`], and the prefix checkpoints behind [`CHECKPOINT_BUDGET`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Owns {
    pub prompt_cache: Has,
    pub ctx_floor: Has,
    pub kv_giveback: Has,
    pub checkpoint: Has,
}

impl Owns {
    /// A seat that attaches none of them.
    pub const NONE: Owns = Owns {
        prompt_cache: Has::Missing,
        ctx_floor: Has::Missing,
        kv_giveback: Has::Missing,
        checkpoint: Has::Missing,
    };
}

/// The cache options a command line gave, each `None` or unset where it gave none. The default is
/// today's behaviour: the prompt cache's own rule, no expiry, the load's own floor, no give-back
/// and the 4 GiB checkpoint budget ([`CachePolicy::ttl`], [`CachePolicy::giveback`],
/// [`CachePolicy::checkpoint_budget`]). A flag given again replaces its earlier value, as
/// llama-server's do.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CachePolicy {
    /// `--cache-ram`, in bytes as given; `None` leaves the prompt cache's budget to its rule.
    pub ram: Option<u64>,
    /// `--cache-ttl`, in whole seconds as given; `None` and 0 are both never.
    pub ttl: Option<u64>,
    /// `--kv-floor`.
    pub floor: Floor,
    /// `--kv-giveback`; `None` is off.
    pub giveback: Option<Giveback>,
    /// `--checkpoint-budget`, in bytes as given; `None` leaves it to the lever, then
    /// [`runtime::seqstate::HOST_BUDGET`].
    pub ckpt_budget: Option<u64>,
    /// `--no-keep-cache` was given: a server with a cache folder keeps nothing across a restart
    /// ([`CachePolicy::keeps`]). Not one of the five [`FLAGS`], which every parser hands a value
    /// to: it takes none ([`CachePolicy::take_keep`]).
    pub keep_off: bool,
}

impl CachePolicy {
    /// Takes `--no-keep-cache`, the one cache flag that has no value: `true` when `flag` is it,
    /// which a parser then skips past without reading a value, `false` for any other flag. The
    /// server keeps its cache across a restart unless this was taken ([`CachePolicy::keeps`]).
    pub fn take_keep(&mut self, flag: &str) -> bool {
        let is = flag == crate::flag::NO_KEEP_CACHE;
        self.keep_off |= is;
        is
    }

    /// Whether the server keeps its cache across a restart (with a cache folder, and no
    /// `--no-keep-cache`): the argument of [`Server::with_cache_keep`](crate::Server::with_cache_keep).
    #[must_use]
    pub fn keeps(&self) -> bool {
        !self.keep_off
    }

    /// `--no-keep-cache` held against whether the server has a cache folder: with none there is
    /// nothing kept to turn off, and a flag that did nothing is refused by name.
    pub fn hold_keep(&self, folder: bool) -> Result<(), String> {
        if self.keep_off && !folder {
            return Err(crate::flag::no_keep_without_folder());
        }
        Ok(())
    }

    /// Takes one flag of [`FLAGS`] and its `value`, refusing an unknown flag or a value its
    /// grammar does not take by name.
    pub fn add(&mut self, flag: &str, value: &str) -> Result<(), String> {
        match flag {
            CACHE_RAM => self.ram = Some(mib_bytes(flag, value)?),
            CACHE_TTL => self.ttl = Some(ttl_seconds(flag, value)?),
            KV_FLOOR => self.floor = Floor::parse(flag, value)?,
            KV_GIVEBACK => self.giveback = Some(Giveback::parse(flag, value)?),
            CHECKPOINT_BUDGET => {
                self.ckpt_budget = Some(runtime::seqstate::budget_bytes(value).ok_or_else(|| {
                    format!(
                        "{flag} {value:?}: expected bytes above 0, a count with an optional M or G"
                    )
                })?);
            }
            other => return Err(format!("{other} is not one of the cache flags")),
        }
        Ok(())
    }

    /// Whether no flag was given: the policy of a server started with none of the five.
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == CachePolicy::default()
    }

    /// The expiry of an idle cached state; `None` is never (`--cache-ttl` unset or 0).
    #[must_use]
    pub fn ttl(&self) -> Option<Duration> {
        self.ttl.filter(|&s| s > 0).map(Duration::from_secs)
    }

    /// What `--kv-giveback` asks; `None` leaves it to the seat's default.
    #[must_use]
    pub fn giveback_set(&self) -> Option<Giveback> {
        self.giveback
    }

    /// The give-back in force: off unless `--kv-giveback reset`.
    #[must_use]
    pub fn giveback(&self) -> Giveback {
        self.giveback.unwrap_or_default()
    }

    /// The checkpoint budget the flag asks for, in bytes; `None` leaves it to the lever, then the
    /// default.
    #[must_use]
    pub fn checkpoint_budget(&self) -> Option<u64> {
        self.ckpt_budget
    }

    /// Fixes the process's checkpoint budget at the flag's figure before the first price reads it
    /// ([`runtime::seqstate::set_host_budget`]). A budget already fixed at another figure is
    /// refused by name. With no flag, `BLOOMERY_CKPT_BUDGET` is read now
    /// ([`runtime::seqstate::check_lever`]), so a value the lever's own check let through and the
    /// price cannot read ends the start by name, not the first price read.
    pub fn apply_budget(&self) -> Result<(), String> {
        self.apply_budget_with(
            runtime::seqstate::set_host_budget,
            runtime::seqstate::check_lever,
        )
    }

    /// [`CachePolicy::apply_budget`] for the seat `seat`, which attaches `owns`. A seat that runs
    /// no checkpoint (`owns.checkpoint` not attached) prices none, so with no flag it does not
    /// read `BLOOMERY_CKPT_BUDGET` either: a value the lever's kind takes and the budget's read
    /// does not (a 0) no longer ends its start. The variable being set is no silent ignore: the
    /// start names it on stderr and says it is not read. A seat with checkpoints, and any seat
    /// given `--checkpoint-budget` (refused earlier on a seat with none, [`CachePolicy::refuse`]),
    /// is held as [`CachePolicy::apply_budget`] holds it.
    pub fn apply_budget_for(&self, seat: &str, owns: Owns) -> Result<(), String> {
        self.apply_budget_for_with(
            seat,
            owns,
            std::env::var(runtime::seqstate::CKPT_BUDGET).ok(),
            |line| eprintln!("{line}"),
            runtime::seqstate::set_host_budget,
            runtime::seqstate::check_lever,
        )
    }

    /// [`CachePolicy::apply_budget_for`] with `set`, `lever` as in [`CachePolicy::apply_budget_with`],
    /// `env` the variable's value and `log` where the not-read line goes.
    fn apply_budget_for_with(
        &self,
        seat: &str,
        owns: Owns,
        env: Option<String>,
        log: impl FnOnce(String),
        set: impl FnOnce(u64) -> Result<(), String>,
        lever: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        if self.ckpt_budget.is_none() && owns.checkpoint != Has::Yes {
            if let Some(v) = env {
                log(format!(
                    "{}={v:?} is set and not read: the {seat} seat runs no checkpoint \
                     (docs/support.tsv: checkpoint {})",
                    runtime::seqstate::CKPT_BUDGET,
                    owns.checkpoint.state()
                ));
            }
            return Ok(());
        }
        self.apply_budget_with(set, lever)
    }

    /// [`CachePolicy::apply_budget`] with `set` the one that fixes the figure and `lever` the
    /// one that reads the variable.
    fn apply_budget_with(
        &self,
        set: impl FnOnce(u64) -> Result<(), String>,
        lever: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        match self.ckpt_budget {
            Some(bytes) => set(bytes).map_err(|e| format!("{CHECKPOINT_BUDGET}: {e}")),
            None => lever(),
        }
    }

    /// Holds the flags given against the seat `seat` and what it attaches: the first flag the
    /// seat cannot honour is refused by name. A flag that asks for what the seat does without it
    /// (`--cache-ttl 0`, `--kv-giveback off`) is no refusal.
    ///
    /// The refusals, in the order of [`FLAGS`]: `--cache-ram` on a seat with no prompt cache,
    /// `--kv-floor` on a seat with no K/V floor and, on one with a floor, in any parser the
    /// launcher did not take it out for ([`KV_FLOOR_LEVER`]), `--kv-giveback reset` on a seat that
    /// does not attach the give-back, and `--checkpoint-budget` on a seat with no checkpoints. `--cache-ttl`
    /// is no refusal on any seat: every server's slots act on it ([`CachePolicy::ttl`]).
    pub fn refuse(&self, seat: &str, owns: Owns) -> Result<(), String> {
        let unowned = |flag: &str, owner: &str, has: Has| {
            format!(
                "{flag}: the {seat} seat runs no {owner} (docs/support.tsv: {owner} {})",
                has.state()
            )
        };
        if self.ram.is_some() && owns.prompt_cache != Has::Yes {
            return Err(unowned(CACHE_RAM, "prompt_cache", owns.prompt_cache));
        }
        if self.floor != Floor::Unset {
            if owns.ctx_floor != Has::Yes {
                return Err(unowned(KV_FLOOR, "ctx_floor", owns.ctx_floor));
            }
            return Err(format!(
                "{KV_FLOOR}: the {seat} seat's parser was handed it past the launcher, which takes \
                 it as {KV_FLOOR_LEVER} before any seat reads its arguments; set {KV_FLOOR_LEVER}"
            ));
        }
        if self.giveback() == Giveback::Reset && owns.kv_giveback != Has::Yes {
            return Err(unowned(KV_GIVEBACK, "giveback", owns.kv_giveback));
        }
        if self.ckpt_budget.is_some() && owns.checkpoint != Has::Yes {
            return Err(unowned(CHECKPOINT_BUDGET, "checkpoint", owns.checkpoint));
        }
        Ok(())
    }
}

/// `mib` as the bytes of a `--cache-ram` MiB count, refused by name past `u64`: the grammar the
/// prompt cache's flag has always had.
pub fn mib_bytes(flag: &str, mib: &str) -> Result<u64, String> {
    let n: u64 = number(flag, mib)?;
    n.checked_mul(1 << 20)
        .ok_or_else(|| format!("{flag} {n} MiB passes u64 bytes"))
}

/// `value` as the whole seconds of `--cache-ttl`, 0 to [`TTL_MAX`].
fn ttl_seconds(flag: &str, value: &str) -> Result<u64, String> {
    let n: u64 = number(flag, value)?;
    if n > TTL_MAX {
        return Err(format!(
            "{flag} {n}: past {TTL_MAX} seconds, a year; 0 keeps a cached state until room is needed"
        ));
    }
    Ok(n)
}

/// The seat a usage line names: the word after its `--model` (`usage: bloomery-serve --model
/// inkling2 [-m PATH ...`), which the support table's rows share. `None` for a usage that names
/// none.
#[must_use]
pub fn seat_word(usage: &str) -> Option<&str> {
    let (_, rest) = usage.split_once("--model ")?;
    let word = rest
        .split(|c: char| c.is_whitespace() || matches!(c, '[' | '|' | ']'))
        .next()?;
    (!word.is_empty()).then_some(word)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(args: &[(&str, &str)]) -> Result<CachePolicy, String> {
        let mut p = CachePolicy::default();
        for (flag, value) in args {
            p.add(flag, value)?;
        }
        Ok(p)
    }

    /// A server started with none of the five behaves as before they existed: the default policy
    /// is today's values, and nothing in it refuses on any seat. Mutants: a default changed (a TTL
    /// of 1, give-back reset, a floor), a refusal that fires on an unset flag.
    #[test]
    fn the_default_policy_is_todays_values() {
        let p = CachePolicy::default();
        assert!(p.is_default());
        assert_eq!(p.ram, None, "the prompt cache's own rule");
        assert_eq!(p.ttl(), None, "no expiry");
        assert_eq!(p.floor, Floor::Unset, "the load's own floor");
        assert_eq!(p.giveback(), Giveback::Off, "the room stays");
        assert_eq!(p.checkpoint_budget(), None, "the lever, then the default");
        assert_eq!(
            runtime::seqstate::HOST_BUDGET,
            4 << 30,
            "the default the unset flag leaves"
        );
        assert_eq!(
            p.apply_budget_with(|_| panic!("no flag, no setting"), || Ok(())),
            Ok(())
        );
        for seat in [
            Owns::NONE,
            Owns {
                prompt_cache: Has::Yes,
                ctx_floor: Has::Yes,
                kv_giveback: Has::Yes,
                checkpoint: Has::Yes,
            },
        ] {
            assert_eq!(p.refuse("any", seat), Ok(()));
        }
        assert_eq!(policy(&[]), Ok(p), "no flag parses to the default");
    }

    /// `--no-keep-cache` takes no value and turns the keep off, any other flag is left alone, and
    /// it is refused by name where there is no cache folder. Mutants: the flag taken as a value
    /// flag, a flag taken that is not it, the default off, the folder check skipped.
    #[test]
    fn no_keep_cache_is_a_flag_with_no_value_held_against_the_folder() {
        let mut p = CachePolicy::default();
        assert!(p.keeps(), "kept unless told otherwise");
        assert!(!p.take_keep(CACHE_RAM), "another flag is not taken");
        assert!(!p.take_keep("--slot-save-path"));
        assert!(p.keeps() && p.is_default());
        assert_eq!(p.hold_keep(false), Ok(()), "nothing asked, nothing refused");
        assert!(p.take_keep(crate::flag::NO_KEEP_CACHE));
        assert!(!p.keeps() && !p.is_default());
        assert_eq!(p.hold_keep(true), Ok(()));
        let e = p.hold_keep(false).expect_err("no folder");
        assert!(
            e.starts_with("--no-keep-cache:") && e.contains("--slot-save-path"),
            "{e}"
        );
        assert!(
            policy(&[(crate::flag::NO_KEEP_CACHE, "1")]).is_err(),
            "a flag without a value is no flag of `add`"
        );
    }

    /// Each flag's grammar. Mutants: a unit dropped, `+5` or a leading zero taken, the cap or the
    /// floor's bounds moved, a word swapped.
    #[test]
    fn each_flag_takes_its_grammar() {
        let p = policy(&[
            (CACHE_RAM, "1024"),
            (CACHE_TTL, "600"),
            (KV_FLOOR, "8192"),
            (KV_GIVEBACK, "reset"),
            (CHECKPOINT_BUDGET, "512M"),
        ])
        .unwrap();
        assert_eq!(p.ram, Some(1024 << 20), "MiB to bytes");
        assert_eq!(p.ttl(), Some(Duration::from_secs(600)));
        assert_eq!(p.floor, Floor::At(8192));
        assert_eq!(p.giveback(), Giveback::Reset);
        assert_eq!(p.checkpoint_budget(), Some(512 << 20));
        assert!(!p.is_default());

        assert_eq!(
            policy(&[(CACHE_RAM, "0")]).unwrap().ram,
            Some(0),
            "0 turns the cache off"
        );
        assert_eq!(
            policy(&[(CACHE_TTL, "0")]).unwrap().ttl(),
            None,
            "0 is never"
        );
        assert_eq!(
            policy(&[(CACHE_TTL, "0")]).unwrap().ttl,
            Some(0),
            "and was given"
        );
        assert_eq!(policy(&[(KV_FLOOR, "off")]).unwrap().floor, Floor::Off);
        assert_eq!(policy(&[(KV_FLOOR, "1")]).unwrap().floor, Floor::At(1));
        assert_eq!(
            policy(&[(KV_FLOOR, "4294967295")]).unwrap().floor,
            Floor::At(u64::from(u32::MAX))
        );
        assert_eq!(
            policy(&[(KV_GIVEBACK, "off")]).unwrap().giveback,
            Some(Giveback::Off)
        );
        assert_eq!(
            policy(&[(CHECKPOINT_BUDGET, "4G")]).unwrap().ckpt_budget,
            Some(4 << 30)
        );
        assert_eq!(
            policy(&[(CHECKPOINT_BUDGET, "4096")]).unwrap().ckpt_budget,
            Some(4096)
        );
        assert_eq!(
            policy(&[(CACHE_TTL, &TTL_MAX.to_string())]).unwrap().ttl,
            Some(TTL_MAX)
        );
    }

    /// A value a flag does not take is refused naming the flag and the value, and the policy keeps
    /// what it had.
    #[test]
    fn a_value_the_grammar_refuses_is_named() {
        for (flag, value, said) in [
            (
                CACHE_RAM,
                "",
                "--cache-ram \"\": cannot parse integer from empty string",
            ),
            (
                CACHE_RAM,
                "-1",
                "--cache-ram \"-1\": invalid digit found in string",
            ),
            (
                CACHE_RAM,
                "1.5",
                "--cache-ram \"1.5\": invalid digit found in string",
            ),
            (
                CACHE_RAM,
                "17592186044416",
                "--cache-ram 17592186044416 MiB passes u64 bytes",
            ),
            (
                CACHE_TTL,
                "10m",
                "--cache-ttl \"10m\": invalid digit found in string",
            ),
            (
                CACHE_TTL,
                "-5",
                "--cache-ttl \"-5\": invalid digit found in string",
            ),
            (
                CACHE_TTL,
                "31536001",
                "--cache-ttl 31536001: past 31536000 seconds, a year; 0 keeps a cached state until room is needed",
            ),
            (
                KV_FLOOR,
                "0",
                "--kv-floor \"0\": it takes off, or a whole number from 1 to 4294967295 (base 10, no sign or leading zero)",
            ),
            (
                KV_FLOOR,
                "4294967296",
                "--kv-floor \"4294967296\": it takes off, or a whole number from 1 to 4294967295 (base 10, no sign or leading zero)",
            ),
            (
                KV_FLOOR,
                "+8192",
                "--kv-floor \"+8192\": it takes off, or a whole number from 1 to 4294967295 (base 10, no sign or leading zero)",
            ),
            (
                KV_FLOOR,
                "08192",
                "--kv-floor \"08192\": it takes off, or a whole number from 1 to 4294967295 (base 10, no sign or leading zero)",
            ),
            (
                KV_FLOOR,
                "Off",
                "--kv-floor \"Off\": it takes off, or a whole number from 1 to 4294967295 (base 10, no sign or leading zero)",
            ),
            (
                KV_GIVEBACK,
                "on",
                "--kv-giveback \"on\": it takes off or reset",
            ),
            (KV_GIVEBACK, "", "--kv-giveback \"\": it takes off or reset"),
            (
                CHECKPOINT_BUDGET,
                "0",
                "--checkpoint-budget \"0\": expected bytes above 0, a count with an optional M or G",
            ),
            (
                CHECKPOINT_BUDGET,
                "1.5G",
                "--checkpoint-budget \"1.5G\": expected bytes above 0, a count with an optional M or G",
            ),
            (
                CHECKPOINT_BUDGET,
                "1T",
                "--checkpoint-budget \"1T\": expected bytes above 0, a count with an optional M or G",
            ),
            (
                CHECKPOINT_BUDGET,
                "",
                "--checkpoint-budget \"\": expected bytes above 0, a count with an optional M or G",
            ),
            (
                "--cache-size",
                "1",
                "--cache-size is not one of the cache flags",
            ),
        ] {
            let mut p = CachePolicy::default();
            assert_eq!(p.add(flag, value), Err(said.to_owned()), "{flag} {value:?}");
            assert!(p.is_default(), "{flag} {value:?} left a value behind");
        }
    }

    /// The prompt cache's `--cache-ram` grammar is the one the seats have always had: MiB as a
    /// `u64`, bytes past it refused by name.
    #[test]
    fn cache_ram_is_the_seats_mib_grammar() {
        assert_eq!(mib_bytes("--cache-ram", "8192"), Ok(8192 << 20));
        assert_eq!(mib_bytes("--park-ram", "1"), Ok(1 << 20));
        assert_eq!(
            mib_bytes("--cache-ram", "18446744073709551615"),
            Err("--cache-ram 18446744073709551615 MiB passes u64 bytes".to_owned())
        );
    }

    /// A flag given again replaces its earlier value, as llama-server's do; the flags are
    /// independent of one another. Mutant: the first value kept.
    #[test]
    fn a_flag_given_again_replaces_its_earlier_value() {
        let p = policy(&[
            (KV_FLOOR, "4096"),
            (CACHE_TTL, "60"),
            (KV_FLOOR, "off"),
            (CACHE_TTL, "0"),
        ])
        .unwrap();
        assert_eq!(p.floor, Floor::Off);
        assert_eq!(p.ttl, Some(0));
        assert_eq!(p.ram, None);
    }

    /// A seat that attaches an owner takes its flag; one that does not refuses it in the table's
    /// words. Mutants: a refusal skipped for any one of the three owners, the wrong owner named,
    /// the seat's name left out.
    #[test]
    fn a_flag_the_seat_cannot_honour_is_refused_by_name() {
        let all = Owns {
            prompt_cache: Has::Yes,
            ctx_floor: Has::Yes,
            kv_giveback: Has::Yes,
            checkpoint: Has::Yes,
        };
        assert_eq!(
            policy(&[(CACHE_RAM, "256")]).unwrap().refuse("mimo2", all),
            Ok(())
        );
        assert_eq!(
            policy(&[(CHECKPOINT_BUDGET, "1G")])
                .unwrap()
                .refuse("mimo2", all),
            Ok(())
        );
        assert_eq!(
            policy(&[(CACHE_RAM, "256")]).unwrap().refuse("inkling2", Owns { prompt_cache: Has::Missing, ..all }),
            Err("--cache-ram: the inkling2 seat runs no prompt_cache (docs/support.tsv: prompt_cache missing)".to_owned())
        );
        assert_eq!(
            policy(&[(KV_FLOOR, "off")]).unwrap().refuse(
                "metal",
                Owns {
                    ctx_floor: Has::Na,
                    ..all
                }
            ),
            Err(
                "--kv-floor: the metal seat runs no ctx_floor (docs/support.tsv: ctx_floor na)"
                    .to_owned()
            )
        );
        assert_eq!(
            policy(&[(CHECKPOINT_BUDGET, "1G")]).unwrap().refuse("ergo", Owns { checkpoint: Has::Missing, ..all }),
            Err("--checkpoint-budget: the ergo seat runs no checkpoint (docs/support.tsv: checkpoint missing)".to_owned())
        );
        // The give-back: a seat whose row attaches it takes `reset`; one that does not is refused in
        // the table's words, whatever else it owns, and `off` is no refusal anywhere.
        for (has, state) in [(Has::Missing, "missing"), (Has::Na, "na")] {
            assert_eq!(
                policy(&[(KV_GIVEBACK, "reset")]).unwrap().refuse(
                    "qwen3",
                    Owns {
                        kv_giveback: has,
                        ..all
                    }
                ),
                Err(format!(
                    "--kv-giveback: the qwen3 seat runs no giveback (docs/support.tsv: giveback {state})"
                ))
            );
        }
        assert_eq!(
            policy(&[(KV_GIVEBACK, "reset")])
                .unwrap()
                .refuse("inkling2", all),
            Ok(())
        );
        for has in [Has::Missing, Has::Na] {
            assert_eq!(
                policy(&[(KV_GIVEBACK, "off")]).unwrap().refuse(
                    "qwen3",
                    Owns {
                        kv_giveback: has,
                        ..all
                    }
                ),
                Ok(())
            );
        }
        // A given flag of an owner the seat lacks is refused whatever else is given.
        assert_eq!(
            policy(&[(CHECKPOINT_BUDGET, "1G"), (CACHE_RAM, "1")]).unwrap().refuse("x", Owns::NONE),
            Err("--cache-ram: the x seat runs no prompt_cache (docs/support.tsv: prompt_cache missing)".to_owned())
        );
    }

    /// `--cache-ttl` is acted on by every server's slots, so no seat refuses it, whatever it
    /// attaches; `--kv-giveback reset` goes by the seat's own cell, and a request for what the
    /// seat does without is no refusal. Mutants: the old refusal of a TTL above 0 restored, a
    /// refusal that fires on `--cache-ttl 0`.
    #[test]
    fn the_ttl_is_no_refusal_and_the_give_back_goes_by_the_seats_cell() {
        let all = Owns {
            prompt_cache: Has::Yes,
            ctx_floor: Has::Yes,
            kv_giveback: Has::Yes,
            checkpoint: Has::Yes,
        };
        let refused = |pairs: &[(&str, &str)]| policy(pairs).unwrap().refuse("mimo2", all);
        for owns in [Owns::NONE, all] {
            for ttl in ["1", "60", "31536000"] {
                assert_eq!(
                    policy(&[(CACHE_TTL, ttl)]).unwrap().refuse("any", owns),
                    Ok(()),
                    "--cache-ttl {ttl} is acted on by the slots, not refused"
                );
            }
        }
        assert_eq!(
            refused(&[(KV_GIVEBACK, "reset")]),
            Ok(()),
            "a seat that attaches it"
        );
        assert_eq!(
            policy(&[(KV_GIVEBACK, "reset")])
                .unwrap()
                .refuse("mimo2", Owns::NONE),
            Err("--kv-giveback: the mimo2 seat runs no giveback (docs/support.tsv: giveback missing)"
                .to_owned()),
            "a seat that does not"
        );
        // What the seat does without the flag is no refusal: no expiry, the room kept.
        assert_eq!(refused(&[(CACHE_TTL, "0")]), Ok(()));
        assert_eq!(refused(&[(KV_GIVEBACK, "off")]), Ok(()));
        // Which owner is named first: a floor on a seat with none says so, not "later".
        assert!(
            policy(&[(KV_FLOOR, "off")])
                .unwrap()
                .refuse(
                    "metal",
                    Owns {
                        ctx_floor: Has::Na,
                        ..all
                    }
                )
                .unwrap_err()
                .contains("runs no ctx_floor")
        );
    }

    /// The launcher takes `--kv-floor` out of a CUDA start's arguments and hands the lever over, so
    /// a seat's parser that is handed the flag is refused by name, whatever the seat owns, and the
    /// other flags are no part of it. Mutants: the flag accepted past the launcher, the lever's
    /// name left out of the line.
    #[test]
    fn a_floor_flag_that_reaches_a_seat_parser_is_refused() {
        let all = Owns {
            prompt_cache: Has::Yes,
            ctx_floor: Has::Yes,
            kv_giveback: Has::Yes,
            checkpoint: Has::Yes,
        };
        for value in ["8192", "off"] {
            assert_eq!(
                policy(&[(KV_FLOOR, value)]).unwrap().refuse("inkling2", all),
                Err("--kv-floor: the inkling2 seat's parser was handed it past the launcher, which \
                     takes it as BLOOMERY_KV_FLOOR before any seat reads its arguments; set \
                     BLOOMERY_KV_FLOOR"
                    .to_owned()),
                "{value}"
            );
        }
        assert_eq!(
            policy(&[(CACHE_RAM, "1"), (CHECKPOINT_BUDGET, "1G")])
                .unwrap()
                .refuse("inkling2", all),
            Ok(())
        );
    }

    /// The budget flag fixes the process budget through the one setter, and a refusal there is
    /// named by the flag. Mutants: the figure not passed on, the flag's name dropped, a setting
    /// made without the flag.
    #[test]
    fn the_budget_flag_goes_to_the_setter() {
        let p = policy(&[(CHECKPOINT_BUDGET, "2G")]).unwrap();
        let mut seen = None;
        assert_eq!(
            p.apply_budget_with(
                |b| {
                    seen = Some(b);
                    Ok(())
                },
                || panic!("the flag replaces the lever"),
            ),
            Ok(())
        );
        assert_eq!(seen, Some(2 << 30));
        assert_eq!(
            p.apply_budget_with(
                |_| Err("the checkpoint budget is 1 bytes already".to_owned()),
                || panic!("the flag replaces the lever"),
            ),
            Err("--checkpoint-budget: the checkpoint budget is 1 bytes already".to_owned())
        );
        // No flag: the lever is read at the start, and its refusal ends it.
        let none = CachePolicy::default();
        let attached = Owns {
            checkpoint: Has::Yes,
            ..Owns::NONE
        };
        let held = |owns: Owns, env: Option<&str>, lever: Result<(), String>| {
            let mut said = Vec::new();
            let r = none.apply_budget_for_with(
                "nemotron",
                owns,
                env.map(str::to_owned),
                |l| said.push(l),
                |_| panic!("no flag"),
                || lever,
            );
            (r, said)
        };
        // A seat with checkpoints reads the lever and is stopped by its refusal, as before.
        assert_eq!(
            held(
                attached,
                Some("0"),
                Err("BLOOMERY_CKPT_BUDGET=\"0\": x".to_owned())
            ),
            (Err("BLOOMERY_CKPT_BUDGET=\"0\": x".to_owned()), vec![])
        );
        // A seat with none is not stopped by a variable it never reads, and says so by name; no
        // variable, no line. The lever's closure is not called (a mutant that calls it fails).
        for (has, state) in [(Has::Missing, "missing"), (Has::Na, "na")] {
            let owns = Owns {
                checkpoint: has,
                ..Owns::NONE
            };
            assert_eq!(
                held(owns, Some("0"), Err("the lever is read".to_owned())),
                (
                    Ok(()),
                    vec![format!(
                        "BLOOMERY_CKPT_BUDGET=\"0\" is set and not read: the nemotron seat runs no \
                         checkpoint (docs/support.tsv: checkpoint {state})"
                    )]
                )
            );
            assert_eq!(
                held(owns, None, Err("the lever is read".to_owned())),
                (Ok(()), vec![])
            );
        }
        assert_eq!(
            none.apply_budget_with(|_| panic!("no flag"), || Ok(())),
            Ok(())
        );
        assert_eq!(
            none.apply_budget_with(
                |_| panic!("no flag"),
                || Err("BLOOMERY_CKPT_BUDGET=\"0\": x".to_owned())
            ),
            Err("BLOOMERY_CKPT_BUDGET=\"0\": x".to_owned())
        );
    }

    /// The flag list and the usage agree: every flag has one usage line, and the lines name the
    /// flags in order.
    #[test]
    fn the_help_lists_the_five_flags_one_line_each() {
        let help = help();
        let lines: Vec<&str> = help.lines().collect();
        assert_eq!(lines.len(), FLAGS.len(), "{help}");
        for (line, flag) in lines.iter().zip(FLAGS) {
            assert!(line.trim_start().starts_with(flag), "{line:?} names {flag}");
        }
        // Every flag is acted on: no line carries a refusal mark (the floor is the launcher's
        // lever now, the give-back goes by the seat's cell).
        assert!(lines.iter().all(|l| !l.contains("(refused")), "{help}");
        // The TTL's line says what expires and what the next request does.
        assert!(
            lines[1].contains("prompt-cache state")
                && lines[1].contains("slot's sequence")
                && lines[1].contains("prefills again"),
            "{}",
            lines[1]
        );
    }

    /// The seat a usage line names is the word after `--model`, in every spelling the seats'
    /// usages take.
    #[test]
    fn the_seat_is_the_word_after_model() {
        for (usage, seat) in [
            (
                "usage: bloomery-serve --model inkling2 [-m PATH | --hf <repo>]",
                Some("inkling2"),
            ),
            ("usage: bloomery-serve --model host [-m PATH]", Some("host")),
            ("usage: bloomery-serve --model mimo2", Some("mimo2")),
            ("usage: bloomery-serve --model [x]", None),
            ("usage: bloomery-serve-qwen38 [--host H]", None),
            ("", None),
        ] {
            assert_eq!(seat_word(usage), seat, "{usage:?}");
        }
    }
}
