//! The serve gates' side of the seats' context choice (`placement::ctx_ask`,
//! `generate::choose_ctx`): the contexts an unset `--ctx` can take,
//! recomputed from this module's own literals, and the one `ctx` line a seat
//! prints, read and held to its word. Every serve gate reads a seat's choice
//! through here, so a change of the rule is one edit on the gate side too.
//!
//! A default that fitted under its target is, since e1babd764 (2026-12-05,
//! round ctxfit), no more the largest context its plan holds: the chooser
//! rounds that largest down to a coarse cell
//! (`placement::ctx_ask::coarse_step`). So the largest is the plan's own word,
//! read back from its refusal ([`holds_most`], asked for by [`largest_ask`]) or
//! walked from the default ([`walk_up`]), the default is held to it
//! ([`is_cell_of`], [`fit_of`]), and the step that is short is the one above
//! the largest, not the one above the default.

/// The least context an unset `--ctx` searches, the base a slot
/// (`generate::SEAT_STEPS`' floor).
pub const FLOOR: u64 = 4096;

/// The rounding of every context an unset `--ctx` searches
/// (`generate::CTX_GRAN`).
pub const STEP: u64 = 1024;

/// The most an unset `--ctx` asks a slot first, whatever the model's limit
/// (`generate::CTX_BAR`): the 256k context every model serves by default; a
/// larger one is the user's `--ctx-size`.
///
/// PIN(2026-12-05): round ctxfit. The default used to ask the model's limit
/// (1,048,576 for V4.1 and Qwen4). One RTX 5090's default read 10-27 % under
/// the same binary at `--ctx-size 32768`, and a 12 GB card's fitted ~1M default
/// started with its residency off (41.3 tok/s against 53.8 at 262,144).
pub const BAR: u64 = 262_144;

/// The context an unset `--ctx` asks a slot first under the model's `limit`:
/// the least of the limit and [`BAR`] down to a [`STEP`], never under
/// [`FLOOR`] a limit past it holds.
#[must_use]
pub fn target_of(limit: u64) -> u64 {
    let asked = limit.min(BAR);
    (asked / STEP * STEP).max(FLOOR.min(asked))
}

/// The least context an unset `--ctx` takes under `limit`: [`FLOOR`], or
/// the target where that is less.
#[must_use]
pub fn floor_of(limit: u64) -> u64 {
    FLOOR.min(target_of(limit))
}

/// Whether an unset `--ctx` can take `ctx` a slot under `limit`: the target
/// ([`target_of`]), or a multiple of [`STEP`] from the floor ([`floor_of`])
/// up to the target, the grid the chooser searches. A default that fitted
/// takes one of those contexts: the largest whose plan holds, or that
/// largest's coarse cell ([`is_cell_of`]).
#[must_use]
pub fn fits(limit: u64, ctx: u64) -> bool {
    let target = target_of(limit);
    ctx == target || (ctx.is_multiple_of(STEP) && floor_of(limit) <= ctx && ctx < target)
}

/// The context one [`STEP`] above `ctx`, where there is one under `limit`
/// (the next step of [`fits`]' grid under the target); `None` when `ctx` is
/// the target or no context the default takes.
///
/// The plan there is short only where `ctx` is the largest context the plan
/// holds: the chooser's fit stops one step over that largest
/// (`placement::ctx_ask::largest_held`). A fitted default is that largest or
/// its coarse cell ([`fit_of`]), so above a coarse cell the plan at this
/// context holds, and the short step is the one above the largest.
///
/// PIN(2026-12-06): the contract said this was "the one whose plan was short
/// when an unset `--ctx` fitted to `ctx`". That stopped holding at e1babd764
/// (2026-12-05), which rounds a fit under the bar down to a coarse cell: on
/// the inkling2 fixture the 8-row plan holds 118,784 positions and defaults
/// to 114,688, so the plan at 115,712 holds and the one at 119,808 is short.
#[must_use]
pub fn step_above(limit: u64, ctx: u64) -> Option<u64> {
    (fits(limit, ctx) && ctx < target_of(limit)).then_some(ctx + STEP)
}

/// The parts of a context's octave one cell of the coarse grid is: the gate
/// side's literal of `placement::ctx_ask`'s `COARSE_PARTS`.
const COARSE_PARTS: u64 = 8;

/// The widest cell, in positions: the gate side's literal of
/// `placement::ctx_ask`'s `COARSE_MAX`. Both are held to the chooser's own
/// by a test.
const COARSE_MAX: u64 = 65_536;

/// The cell a fitted context rounds its default down to: a power of two of at
/// most an eighth of the context (`COARSE_PARTS`), never under [`STEP`] and
/// never over `COARSE_MAX`. The gate side's mirror of
/// `placement::ctx_ask::coarse_step`, which e1babd764 (2026-12-05) added.
#[must_use]
pub fn coarse_cell(ctx: u64) -> u64 {
    let part = (ctx / COARSE_PARTS).max(1);
    (1u64 << part.ilog2()).clamp(STEP, COARSE_MAX.max(STEP))
}

/// Whether a default `ctx` is where its plan's largest context `largest`
/// puts it: the largest itself, or the coarse cell under it
/// ([`coarse_cell`]) where that cell is not under [`FLOOR`] — the two a
/// fitted default takes (`placement::ctx_ask::coarsen`: the cell where its
/// plan holds, the largest where the cell is the largest, is under the floor,
/// or its plan came short).
///
/// PIN(2026-12-06): before e1babd764 (2026-12-05) a default was its plan's
/// largest context, so `ctx == largest` was the whole of this.
#[must_use]
pub fn is_cell_of(ctx: u64, largest: u64) -> bool {
    if ctx == largest {
        return true;
    }
    let cell = coarse_cell(largest);
    let under = largest / cell * cell;
    under >= FLOOR && ctx == under
}

/// The ask that reads the largest context a slot's plan holds under the
/// model's `limit`: the limit down to a [`STEP`], the limit itself where that
/// is under [`FLOOR`] (a limit that holds less than a step). A set `--ctx`
/// there is planned, so it is refused by name with that largest where the
/// card bounds the fit ([`holds_most`]) and holds where the limit is the
/// largest.
#[must_use]
pub fn largest_ask(limit: u64) -> u64 {
    let asked = limit / STEP * STEP;
    if asked >= FLOOR { asked } else { limit }
}

/// The largest context a slot's plan holds, as a refused `--ctx`'s text names
/// it (`… asks N positions a slot, and the card holds … bytes that takes: a
/// slot holds at most M here`, `placement::ctx_ask::AskError::DoesNotFit`: the
/// chooser's own search for the largest step that holds); `None` where the
/// text names none (no refusal, or the refusal of a card that holds not even
/// the floor).
#[must_use]
pub fn holds_most(text: &str) -> Option<u64> {
    text.split_once("a slot holds at most ")
        .and_then(|(_, rest)| rest.split_once(" here"))
        .and_then(|(most, _)| most.parse().ok())
}

/// [`holds_most`] of a `--plan` at [`largest_ask`], from what that run did:
/// the largest where the plan was refused (it exited non-zero and printed no
/// plan record) and its text names one; `None` where the plan held the ask —
/// nothing above it to ask — or the refusal names no largest.
#[must_use]
pub fn largest_of(exits: bool, planned: bool, text: &str) -> Option<u64> {
    if exits || planned {
        None
    } else {
        holds_most(text)
    }
}

/// Where a default `ctx` under the model's `limit` stands to the largest
/// context its plan holds ([`fit_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// `ctx` is the target ([`target_of`]): the plan holds the most an unset
    /// `--ctx` asks, and nothing above it is the default's to ask.
    Target,
    /// The plan's own largest is not named: it holds the whole ask, or its
    /// refusal names no largest.
    Unnamed,
    /// `ctx` is neither the plan's largest context nor that largest's coarse
    /// cell.
    OffCell {
        /// The largest context the plan holds.
        largest: u64,
    },
    /// `ctx` is the plan's largest context or its coarse cell
    /// ([`is_cell_of`]): the plan at `largest` holds, and the step above it
    /// is the short one.
    Cell {
        /// The largest context the plan holds.
        largest: u64,
    },
}

/// How a default `ctx` stands to the largest context its plan holds (read by
/// [`largest_of`] or [`walk_up`]): the [`Fit::Target`] needs nothing more;
/// a [`Fit::Cell`] holds where the plan at `largest` stands and the step
/// above it, `largest +` [`STEP`], is refused naming `largest`;
/// [`Fit::Unnamed`] and [`Fit::OffCell`] hold nowhere.
#[must_use]
pub fn fit_of(limit: u64, ctx: u64, largest: Option<u64>) -> Fit {
    if ctx == target_of(limit) {
        return Fit::Target;
    }
    match largest {
        None => Fit::Unnamed,
        Some(largest) if is_cell_of(ctx, largest) => Fit::Cell { largest },
        Some(largest) => Fit::OffCell { largest },
    }
}

/// One `--plan` of a seat at a context, as the seat answered it: whether it
/// exited 0, the context its plan record names (`None` where it printed no
/// plan record), and its stderr.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Asked {
    /// The run exited 0.
    pub exits: bool,
    /// The `ctx_max` of the run's plan record; `None` without one.
    pub planned: Option<u64>,
    /// The run's stderr.
    pub text: String,
}

impl Asked {
    /// Whether the run planned `ctx`: it exited 0 and its plan record names
    /// that context.
    #[must_use]
    pub fn plans(&self, ctx: u64) -> bool {
        self.exits && self.planned == Some(ctx)
    }

    /// The largest context the plan holds, where this run was the refused
    /// `--plan` at [`largest_ask`] ([`largest_of`]).
    #[must_use]
    pub fn holds_most(&self) -> Option<u64> {
        largest_of(self.exits, self.planned.is_some(), &self.text)
    }
}

/// What the asks above a default found ([`above_default`]): where the default
/// stands to its plan's largest context, and the two asks a [`Fit::Cell`]
/// owes the plan — whether the plan at the largest stands (asked where the
/// largest is not the default itself, whose own plan the caller asked) and
/// whether the step above the largest is refused naming it. Each is `None`
/// where nothing was asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Above {
    /// Where the default stands to its plan's largest context.
    pub fit: Fit,
    /// The plan at the largest context stands.
    pub stands: Option<bool>,
    /// The plan at the step above the largest is refused, its text naming the
    /// largest.
    pub refused: Option<bool>,
    /// The context the plan was asked at for its largest ([`largest_ask`] under the
    /// limit); `None` where nothing was asked (the default is the target).
    pub asked_at: Option<u64>,
}

impl Above {
    /// Whether every ask the default owed held.
    #[must_use]
    pub fn held(&self) -> bool {
        self.stands.unwrap_or(true) && self.refused.unwrap_or(self.fit == Fit::Target)
    }

    /// What the asks found, for a default `ctx`: the serve gates' one line
    /// above a default, each red cause named, and the one ask that read the
    /// largest where there was one.
    #[must_use]
    pub fn say(&self, ctx: u64) -> String {
        // The coarse cell under a largest context.
        let cell = |largest: u64| largest / coarse_cell(largest) * coarse_cell(largest);
        let said = match self.fit {
            Fit::Target => format!("the default {ctx} is the target, none above it"),
            Fit::Cell { largest } => {
                let stands = self
                    .stands
                    .map_or("not asked (the default is the largest)", |s| {
                        if s { "true" } else { "false" }
                    });
                let refused = self
                    .refused
                    .map_or("not asked", |r| if r { "true" } else { "false" });
                format!(
                    "above the default {ctx}: the plan holds at most {largest} positions (its \
                     refusal's own; the coarse cell under it {}), the default is that largest or \
                     its cell; the plan at the largest stands {stands}; the step above it, {}, is \
                     refused naming the largest {refused}; held {}",
                    cell(largest),
                    largest + STEP,
                    self.held()
                )
            }
            Fit::Unnamed => format!(
                "above the default {ctx}: the plan holds the trained context, or its refusal \
                 names no largest context; held false"
            ),
            Fit::OffCell { largest } => format!(
                "the default {ctx} is neither its plan's largest {largest} nor that largest's \
                 coarse cell {}; held false",
                cell(largest)
            ),
        };
        match self.asked_at {
            Some(asked) => format!("{said}; the plan asked for its largest at --ctx {asked}"),
            None => said,
        }
    }
}

/// The asks a default `ctx` owes its plan under the model's `limit`, made by
/// `ask` (a seat's `--plan` at a context, by the name of its run): the
/// default's line already holds its word ([`default_line_held`]) and its own
/// plan stands, so what is left is above it. A default at the target owes
/// nothing ([`Fit::Target`]). Another is the largest context its plan holds or
/// that largest's coarse cell, and the largest is the plan's own word: the
/// refused `--plan` at [`largest_ask`] names it ([`largest_of`]); then the plan
/// at the largest stands, and the plan one [`STEP`] above it is refused naming
/// the largest. A plan that holds the whole ask, a refusal that names no
/// largest, a default off its cell, a largest that does not stand or a step
/// above it that plans or names another largest each leave the clause red
/// ([`Above::held`]).
///
/// PIN(2026-12-06): the one ask above the default used to be the default's
/// next step, `--ctx <default + STEP>`: the short plan. Since e1babd764
/// (2026-12-05) rounds a fit under the bar down to a coarse cell, that plan
/// holds wherever the default is a cell: on the box's RTX 5090 (2026-12-06)
/// the inkling2 fixture's default 114,688 plans at 115,712 while 119,808 is
/// refused naming 118,784, and the nemotron_h fixture's default 98,304 plans
/// at 99,328.
///
/// # Errors
/// The first error `ask` returns.
pub fn above_default<E>(
    limit: u64,
    ctx: u64,
    mut ask: impl FnMut(&'static str, u64) -> Result<Asked, E>,
) -> Result<Above, E> {
    if ctx == target_of(limit) {
        return Ok(Above {
            fit: Fit::Target,
            stands: None,
            refused: None,
            asked_at: None,
        });
    }
    let asked_at = largest_ask(limit);
    let largest = ask("plan-most", asked_at)?.holds_most();
    let fit = fit_of(limit, ctx, largest);
    let Fit::Cell { largest } = fit else {
        return Ok(Above {
            fit,
            stands: None,
            refused: None,
            asked_at: Some(asked_at),
        });
    };
    let stands = if largest == ctx {
        None
    } else {
        Some(ask("plan-at-largest", largest)?.plans(largest))
    };
    let above = ask("plan-past-largest", largest + STEP)?;
    let refused =
        !above.exits && above.planned.is_none() && holds_most(&above.text) == Some(largest);
    Ok(Above {
        fit,
        stands,
        refused: Some(refused),
        asked_at: Some(asked_at),
    })
}

/// The largest context a plan holds on the steps above a default `ctx`, to
/// the target under `limit`: each [`STEP`] above the last context that holds
/// ([`step_above`]) is asked of `holds` in turn until one is short, so the
/// walk ends on the largest step that holds — `ctx` where the next step is
/// short or `ctx` is the target. A plan holds below a point (the chooser's
/// own rule, `placement::ctx_ask::largest_held`), so the first short step ends
/// it; `ctx` itself is not asked (its plan is the default's). The walk asks
/// the cell's steps and the short one: at most 65 at the widest cell
/// (`COARSE_MAX` over [`STEP`], and one), where the default is its largest's
/// cell; a default that is no cell walks to the target, at most
/// ([`BAR`] − [`FLOOR`]) / [`STEP`] asks from the floor.
///
/// # Errors
/// The first error `holds` returns.
pub fn walk_up<E>(
    limit: u64,
    ctx: u64,
    mut holds: impl FnMut(u64) -> Result<bool, E>,
) -> Result<u64, E> {
    let mut at = ctx;
    while let Some(next) = step_above(limit, at) {
        if !holds(next)? {
            break;
        }
        at = next;
    }
    Ok(at)
}

/// The one `ctx` line of a seat's stderr (`ctx rule=… ctx=… slots=… total=…
/// limit=… (…)[ from=… <memory>-short need=… room=…][ bar=… max=…]`,
/// `placement::ctx_ask::Chosen::line`); `None` when there is none or more
/// than one.
#[must_use]
pub fn ctx_line(log: &str) -> Option<&str> {
    let mut lines = log.lines().filter(|l| l.starts_with("ctx rule="));
    let one = lines.next()?;
    lines.next().is_none().then_some(one)
}

/// The whole-number field `name` of a line of `name=value` words.
#[must_use]
pub fn field(line: &str, name: &str) -> Option<u64> {
    line.split_whitespace()
        .find_map(|w| w.strip_prefix(name)?.strip_prefix('='))?
        .parse()
        .ok()
}

/// The memory a `fitted` line was short of (`card` or `host`).
#[must_use]
pub fn short_of(line: &str) -> Option<&str> {
    line.split_whitespace()
        .find_map(|w| w.strip_suffix("-short"))
}

/// Whether the `ctx` line of an unset `--ctx` on `slots` slots under the
/// model's `limit`, named `source`, holds its word: `target` asks the target
/// and took it; `fitted` asked it (`from`), found the machine short above the
/// largest context its plan holds (`need` past `room`: the least short plan
/// the chooser asked, on the card or the host) and took a context under the
/// target ([`fits`]): that largest or, since e1babd764 (2026-12-05), its
/// coarse cell ([`is_cell_of`]). The line names the default alone, so where it
/// stands to the largest is [`fit_of`]'s, on the plan's own word; the slots
/// are `slots`, the total their sum, the limit `limit (source)`. `None` when
/// the line or one of its terms is missing.
#[must_use]
pub fn default_line_held(line: &str, slots: u64, (limit, source): (u64, &str)) -> Option<bool> {
    let rule = line
        .split_whitespace()
        .find_map(|w| w.strip_prefix("rule="))?;
    let num = |k: &str| field(line, k);
    let (ctx, n, total) = (num("ctx")?, num("slots")?, num("total")?);
    let by_word = match rule {
        "target" => {
            let max_ok = if limit > BAR {
                field(line, "bar") == Some(BAR)
                    && field(line, "max")
                        .is_some_and(|m| m.is_multiple_of(STEP) && ctx <= m && m <= limit)
            } else {
                !line.contains(" bar=") && !line.contains(" max=")
            };
            ctx == target_of(limit) && !line.contains(" from=") && max_ok
        }
        "fitted" => {
            let (from, need, room) = (num("from")?, num("need")?, num("room")?);
            from == target_of(limit)
                && fits(limit, ctx)
                && ctx < target_of(limit)
                && short_of(line).is_some_and(|m| m == "card" || m == "host")
                && need > room
        }
        _ => false,
    };
    Some(
        by_word
            && n == slots
            && total == slots * ctx
            && line.contains(&format!(" limit={limit} ({source})")),
    )
}

/// Whether `line` is the seat's `ctx` line once an image-encoder reserve of
/// `bytes` is weighed ([`bloomery_levers::RungCost`]): a reserve that lowers
/// the context (`with` under `without`) holds only when the line is the bare
/// choice plus that cost in parentheses; the same context holds only when the
/// line names no reserve.
#[must_use]
pub fn reserve_named(line: &str, with: u64, without: u64, bytes: u64) -> bool {
    const MARK: &str = " (the image encoder's";
    let bare = line.split_once(MARK).map(|(head, _)| head).unwrap_or(line);
    let image = bloomery_levers::Reserve::ImageEncoder;
    match bloomery_levers::RungCost::of(image, with, without, bytes) {
        Some(note) => line == format!("{bare} ({note})"),
        None => !line.contains(MARK),
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::{
        Above, Asked, BAR, Fit, above_default, coarse_cell, default_line_held, fit_of, fits,
        floor_of, holds_most, is_cell_of, largest_ask, largest_of, step_above, target_of, walk_up,
    };
    use crate::ctx_ladder::STEP;

    /// The target is the limit down to a step; the contexts under it are
    /// the steps down to the floor; a limit under the floor is its own one
    /// context.
    ///
    /// PIN(2026-10-27): replaces `the_ladder_ends_on_the_floor`; an unset
    /// context is fitted to the largest step that holds, not halved.
    #[test]
    fn the_default_takes_the_steps_under_the_limit() {
        assert_eq!(target_of(1_048_576), 262_144);
        assert_eq!(target_of(262_144 + 1000), 262_144);
        assert_eq!(target_of(131_072 + 100), 131_072);
        assert_eq!((target_of(2048), floor_of(2048)), (2048, 2048));
        assert_eq!(floor_of(262_144), 4096);
        assert!(fits(262_144, 262_144) && fits(262_144, 69_632) && fits(262_144, 4096));
        assert!(!fits(262_144, 69_000) && !fits(262_144, 3072) && !fits(262_144, 263_168));
        assert_eq!(step_above(262_144, 69_632), Some(70_656));
        assert_eq!(step_above(262_144, 261_120), Some(262_144));
        assert_eq!(step_above(262_144, 262_144), None);
        assert_eq!(step_above(262_144, 5000), None);
        assert_eq!(step_above(2048, 2048), None);
    }

    /// A line holds its word, and a line off the steps or of other slots
    /// does not.
    #[test]
    fn a_line_holds_its_word() {
        let limit = (262_144, "trained");
        let target = "ctx rule=target ctx=262144 slots=1 total=262144 limit=262144 (trained)";
        assert_eq!(default_line_held(target, 1, limit), Some(true));
        assert_eq!(default_line_held(target, 2, limit), Some(false));
        let fitted = "ctx rule=fitted ctx=69632 slots=1 total=69632 limit=262144 (trained) \
                      from=262144 host-short need=9 room=8";
        assert_eq!(default_line_held(fitted, 1, limit), Some(true));
        let off = "ctx rule=fitted ctx=65000 slots=1 total=65000 limit=262144 (trained) \
                   from=262144 card-short need=9 room=8";
        assert_eq!(default_line_held(off, 1, limit), Some(false));
        let halved = "ctx rule=halved ctx=65536 slots=1 total=65536 limit=262144 (trained) \
                      from=262144 card-short need=9 room=8";
        assert_eq!(default_line_held(halved, 1, limit), Some(false));
        assert_eq!(default_line_held("ctx rule=target", 1, limit), None);
    }

    /// The bar caps the target: a line of a limit past it holds only with the
    /// bar and a `max` it names, and a line of a limit at or under it only
    /// bare. FAIL-first: a `target_of` that asks the limit (the old rule)
    /// turns the first assertion red.
    ///
    /// PIN(2026-12-05): round ctxfit (see [`BAR`]).
    #[test]
    fn the_bar_caps_the_target_and_the_line_names_it() {
        let limit = (1_048_576, "trained");
        assert_eq!(target_of(limit.0), BAR, "a limit past the bar asks the bar");
        let capped = "ctx rule=target ctx=262144 slots=1 total=262144 limit=1048576 (trained) \
                      bar=262144 max=399360";
        assert_eq!(default_line_held(capped, 1, limit), Some(true));
        // The lines `bloomery-serve --plan` printed on the box's one RTX 5090 (ctxfit probe4, 2026-12-05) for files whose
        // limit is past the bar: Qwen4-35B-A3B (the whole model on the card, max at the limit), MiMo-V2.6-Flash and Inkling 2
        // Mini (the card bounds max below it).
        for (line, limit) in [
            (
                "ctx rule=target ctx=262144 slots=1 total=262144 limit=1048576 (trained) bar=262144 max=1048576",
                1_048_576,
            ),
            (
                "ctx rule=target ctx=262144 slots=1 total=262144 limit=1048576 (trained) bar=262144 max=960512",
                1_048_576,
            ),
            (
                "ctx rule=target ctx=262144 slots=1 total=262144 limit=1048576 (trained) bar=262144 max=289792",
                1_048_576,
            ),
        ] {
            assert_eq!(
                default_line_held(line, 1, (limit, "trained")),
                Some(true),
                "{line}"
            );
        }
        let old = "ctx rule=target ctx=1048576 slots=1 total=1048576 limit=1048576 (trained)";
        assert_eq!(default_line_held(old, 1, limit), Some(false));
        let bare = "ctx rule=target ctx=262144 slots=1 total=262144 limit=1048576 (trained)";
        assert_eq!(
            default_line_held(bare, 1, limit),
            Some(false),
            "no bar, no max"
        );
        let past = "ctx rule=target ctx=262144 slots=1 total=262144 limit=1048576 (trained) \
                    bar=262144 max=2097152";
        assert_eq!(
            default_line_held(past, 1, limit),
            Some(false),
            "max past the limit"
        );
        let low = (262_144, "trained");
        let named = "ctx rule=target ctx=262144 slots=1 total=262144 limit=262144 (trained) \
                     bar=262144 max=262144";
        assert_eq!(
            default_line_held(named, 1, low),
            Some(false),
            "a limit at the bar has none"
        );
        // A fitted line is under the bar's target: `from` is the bar.
        let fitted = "ctx rule=fitted ctx=196608 slots=1 total=196608 limit=1048576 (trained) \
                      from=262144 card-short need=9 room=8";
        assert_eq!(default_line_held(fitted, 1, limit), Some(true));
        let from_limit = "ctx rule=fitted ctx=196608 slots=1 total=196608 limit=1048576 (trained) \
                          from=1048576 card-short need=9 room=8";
        assert_eq!(default_line_held(from_limit, 1, limit), Some(false));
    }

    /// The serve clause's predicate ([`super::reserve_named`]): a context the
    /// reserve lowers holds only with the cost named, a bare line does not;
    /// the same context holds only bare.
    ///
    /// PIN(2026-10-27): replaces `a_dropped_rung_names_the_reserve`; the
    /// default has no rungs.
    #[test]
    fn a_lowered_context_names_the_reserve() {
        let bytes = 111;
        let bare = "ctx rule=fitted ctx=16384 slots=1 total=16384 limit=32768 (CTX_MAX) \
                    from=32768 card-short need=9 room=8";
        let image = bloomery_levers::Reserve::ImageEncoder;
        let note = bloomery_levers::RungCost::of(image, 16_384, 32_768, bytes)
            .expect("the reserve lowers the context");
        let full = format!("{bare} ({note})");
        assert!(super::reserve_named(&full, 16_384, 32_768, bytes));
        // The clause leaves the line's fields readable.
        assert_eq!(super::field(&full, "room"), Some(8), "{full}");
        assert!(
            !super::reserve_named(bare, 16_384, 32_768, bytes),
            "a dropped reason"
        );
        assert!(
            super::reserve_named(bare, 32_768, 32_768, bytes),
            "the same context, bare"
        );
        assert!(
            !super::reserve_named(&full, 32_768, 32_768, bytes),
            "a reason with no drop"
        );
    }

    /// The coarse cell is the chooser's own ([`coarse_cell`], the gate side's mirror of
    /// `placement::ctx_ask::coarse_step`) at every seventh position to 4M and at the octave's
    /// edges. The inkling2 fixture's two plans on the box's RTX 5090 (2026-12-06, round inkplan):
    /// the 32-row plan holds 116,736 positions and the 8-row plan 118,784; their cell is 8,192
    /// [derived: the power of two under an eighth of 116,736] and both round down to 114,688. A
    /// largest under 16,384 is its own cell: the mistral-large4 fixture's default is 14,336, its
    /// next step short.
    ///
    /// FAIL-first: a mirror of another octave (`COARSE_PARTS` of 2 gives 118,784 the cell 32,768)
    /// or with no cap (4M's cell 524,288) is red here.
    ///
    /// PIN(2026-12-06): the cell is e1babd764's (2026-12-05).
    #[test]
    fn the_coarse_cell_is_the_choosers_own() {
        let mut asked = 0;
        for ctx in (1..=1 << 22).step_by(7) {
            assert_eq!(
                coarse_cell(ctx),
                model::placement::ctx_ask::coarse_step(ctx, STEP),
                "ctx {ctx}"
            );
            asked += 1;
        }
        assert!(asked > 500_000, "{asked} contexts asked");
        for ctx in [
            1_024,
            2_047,
            2_048,
            16_383,
            16_384,
            20_479,
            20_480,
            65_535,
            65_536,
            131_072,
            262_144,
            1_048_576,
            1 << 22,
        ] {
            assert_eq!(
                coarse_cell(ctx),
                model::placement::ctx_ask::coarse_step(ctx, STEP),
                "ctx {ctx}"
            );
        }
        assert_eq!((coarse_cell(1), coarse_cell(14_336)), (STEP, STEP));
        assert_eq!((coarse_cell(116_736), coarse_cell(118_784)), (8_192, 8_192));
        assert_eq!(
            (116_736 / 8_192 * 8_192, 118_784 / 8_192 * 8_192),
            (114_688, 114_688)
        );
        assert_eq!(coarse_cell(1 << 22), 65_536, "the widest cell");
    }

    /// A fitted default is its plan's largest context or that largest's coarse cell, and no
    /// other step of the grid: the `ctx` lines and refusals the seats printed on the box's RTX
    /// 5090 (2026-12-06, the fixture tier, `bloomery-serve … --plan`).
    ///
    /// FAIL-first: the premise before e1babd764, a default its plan's largest, is red on the
    /// inkling2 line (114,688 is neither 116,736 nor 118,784); a default a step low (117,760
    /// under 118,784) or a step above its cell (115,712) is red on `is_cell_of`.
    ///
    /// PIN(2026-12-06): e1babd764 (2026-12-05) rounded the fit down to the cell.
    #[test]
    fn a_fitted_default_is_its_largest_or_its_cell() {
        // The inkling2 fixture, its lines held by `default_line_held` at the cell.
        let ink = "ctx rule=fitted ctx=114688 slots=1 total=114688 limit=1048576 (trained) \
                   from=262144 card-short need=3538944000 room=3535183872";
        assert_eq!(
            default_line_held(ink, 1, (1_048_576, "trained")),
            Some(true)
        );
        assert!(is_cell_of(114_688, 116_736) && is_cell_of(114_688, 118_784));
        assert!(is_cell_of(116_736, 116_736), "the largest itself");
        assert!(is_cell_of(118_784, 118_784));
        assert!(!is_cell_of(117_760, 118_784), "a step low");
        assert!(!is_cell_of(115_712, 118_784), "a step above the cell");
        assert!(!is_cell_of(114_688, 122_880), "another largest's cell");
        // A cell under the floor is no default: the fit stands.
        assert!(!is_cell_of(2_048, 6_144) && is_cell_of(6_144, 6_144));
        // The nemotron_h fixture: its default 98,304 is a cell of 8,192 (12 × 8,192 [derived]).
        let nano = "ctx rule=fitted ctx=98304 slots=1 total=98304 limit=1048576 (trained) \
                    from=262144 card-short need=3221391360 room=3221225472";
        assert_eq!(
            default_line_held(nano, 1, (1_048_576, "trained")),
            Some(true)
        );
        assert_eq!(coarse_cell(98_304), 8_192);
        assert!(is_cell_of(98_304, 98_304) && is_cell_of(98_304, 106_495));
        // The mistral-large4 fixture: its largest is under 16,384, its own cell.
        let ml4 = "ctx rule=fitted ctx=14336 slots=1 total=14336 limit=1048576 (trained) \
                   from=262144 card-short need=2147835708 room=2147483648";
        assert_eq!(
            default_line_held(ml4, 1, (1_048_576, "trained")),
            Some(true)
        );
        assert!(is_cell_of(14_336, 14_336) && !is_cell_of(13_312, 14_336));
        // The mimo2 fixture under a 3,800,000,000 B card budget (a plan-only probe): its plan
        // holds 233,472 positions and defaults to 229,376, the cell of 16,384 [derived: the
        // power of two under an eighth of 233,472].
        let mimo = "ctx rule=fitted ctx=229376 slots=1 total=229376 limit=1048576 (trained) \
                    from=262144 card-short need=3801075712 room=3800000000";
        assert_eq!(
            default_line_held(mimo, 1, (1_048_576, "trained")),
            Some(true)
        );
        assert_eq!(coarse_cell(233_472), 16_384);
        assert!(is_cell_of(229_376, 233_472) && !is_cell_of(230_400, 233_472));
        // The qwen38 fixture under a 6,395,000,000 B card budget (a plan-only probe): its plan
        // holds 67,584 and defaults to 65,536.
        let q38 = "ctx rule=fitted ctx=65536 slots=1 total=65536 limit=262144 (trained) \
                   from=262144 card-short need=6396638760 room=6395000000";
        assert_eq!(default_line_held(q38, 1, (262_144, "trained")), Some(true));
        assert!(is_cell_of(65_536, 67_584) && !is_cell_of(66_560, 67_584));
        // The cell's ask is one step, and the short one is above the largest.
        assert_eq!(step_above(1_048_576, 114_688), Some(115_712));
        assert_eq!(118_784 + STEP, 119_808);
    }

    /// A refusal names the largest its plan holds ([`holds_most`]) and only a refused plan
    /// with no plan record reads as one ([`largest_of`]); the ask that reads it is the limit
    /// down to a step ([`largest_ask`]). The lines are the seats' on the box's RTX 5090
    /// (2026-12-06, the fixture tier).
    #[test]
    fn a_refusal_names_the_largest_it_holds() {
        let ink8 = "bloomery-serve: --ctx 1048576 over 1 slot(s) asks 1048576 positions a slot, \
                    and the card holds 8589934592 of the 20267038300 bytes that takes: a slot \
                    holds at most 118784 here; ask 118784 or less, or fewer slots";
        assert_eq!(holds_most(ink8), Some(118_784));
        let ink = "bloomery-serve: --ctx 119808 over 1 slot(s) asks 119808 positions a slot, and \
                   the card holds 3499573248 of the 3538944000 bytes that takes: a slot holds at \
                   most 118784 here; ask 118784 or less, or fewer slots";
        assert_eq!(holds_most(ink), Some(118_784));
        let nano = "bloomery-serve: --ctx 1048576 over 1 slot(s) asks 1048576 positions a slot, \
                    and the card holds 3221225472 of the 10938910720 bytes that takes: a slot \
                    holds at most 105472 here; ask 105472 or less, or fewer slots";
        assert_eq!(holds_most(nano), Some(105_472));
        let mimo = "bloomery-serve: --ctx 234496 over 1 slot(s) asks 234496 positions a slot, and \
                    the card holds 3800000000 of the 3801075712 bytes that takes: a slot holds at \
                    most 233472 here; ask 233472 or less, or fewer slots";
        assert_eq!(holds_most(mimo), Some(233_472));
        // A card that holds not even the floor names none, nor does a text with no refusal.
        let floor = "bloomery-serve: --ctx 8192 over 1 slot(s) asks 8192 positions a slot, and \
                     the card holds 1 of the 2 bytes that takes: not even 4096 positions a slot \
                     fit; ask fewer slots or a smaller model file";
        assert_eq!(holds_most(floor), None);
        assert_eq!(holds_most("ctx rule=target ctx=262144"), None);
        assert_eq!(holds_most("a slot holds at most x here"), None);
        // Only the refused plan with no plan record is the reading.
        assert_eq!(largest_of(false, false, ink), Some(118_784));
        assert_eq!(largest_of(true, true, ink), None, "the plan held the ask");
        assert_eq!(
            largest_of(false, true, ink),
            None,
            "refused, yet a plan record"
        );
        let asked = Asked {
            exits: false,
            planned: None,
            text: ink.to_owned(),
        };
        assert_eq!(asked.holds_most(), Some(118_784));
        assert!(!asked.plans(118_784));
        let held = Asked {
            exits: true,
            planned: Some(118_784),
            text: String::new(),
        };
        assert_eq!(held.holds_most(), None);
        assert!(held.plans(118_784) && !held.plans(116_736));
        // The ask: the limit down to a step, itself under the floor.
        assert_eq!(
            [
                largest_ask(1_048_576),
                largest_ask(262_144),
                largest_ask(163_840),
                largest_ask(202_753),
                largest_ask(4_096),
                largest_ask(1_000)
            ],
            [1_048_576, 262_144, 163_840, 202_752, 4_096, 1_000]
        );
    }

    /// Where a default stands to its plan's largest ([`fit_of`]): the target; the largest or its
    /// cell ([`Fit::Cell`]); no largest named; a default off its cell.
    #[test]
    fn a_default_stands_to_its_largest() {
        let limit = 1_048_576;
        assert_eq!(fit_of(limit, 262_144, None), Fit::Target);
        assert_eq!(fit_of(limit, 262_144, Some(262_144)), Fit::Target);
        assert_eq!(
            fit_of(limit, 114_688, Some(118_784)),
            Fit::Cell { largest: 118_784 }
        );
        assert_eq!(
            fit_of(limit, 118_784, Some(118_784)),
            Fit::Cell { largest: 118_784 }
        );
        assert_eq!(fit_of(limit, 114_688, None), Fit::Unnamed);
        assert_eq!(
            fit_of(limit, 117_760, Some(118_784)),
            Fit::OffCell { largest: 118_784 }
        );
        assert_eq!(
            fit_of(limit, 122_880, Some(118_784)),
            Fit::OffCell { largest: 118_784 },
            "a default over its plan's largest"
        );
    }

    /// The asks above a default ([`above_default`]) on a seat scripted as the inkling2 fixture's
    /// 8-row plan (round inkplan, the box's RTX 5090, 2026-12-06): the default 114,688 is the
    /// coarse cell of a plan that holds 118,784 and not 119,808.
    ///
    /// FAIL-first: the ask above the default under the old premise, `--ctx 115712`, plans on this
    /// seat, so the old clause is red on a healthy seat; a default a step low, a seat that plans
    /// above its largest, a refusal naming another largest, a largest that does not stand and a
    /// plan that holds the whole ask are each red on the asks they owe.
    ///
    /// PIN(2026-12-06): e1babd764 (2026-12-05).
    #[test]
    fn the_asks_above_a_default_read_its_largest() {
        /// A seat whose plan holds `ctx` up to `most`, refused by name above it, with its own
        /// deviations; every ask is recorded.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Seat {
            most: u64,
            /// The plan records this context whatever it was asked for (`Some`), or the ask.
            records: Option<u64>,
            /// The refusal names this largest wherever it is refused (`Some`).
            names: Option<u64>,
        }
        impl Seat {
            fn plan(
                self,
                asks: &RefCell<Vec<(&'static str, u64)>>,
            ) -> impl FnMut(&'static str, u64) -> Result<Asked, &'static str> {
                move |name, ctx| {
                    asks.borrow_mut().push((name, ctx));
                    if ctx <= self.most {
                        return Ok(Asked {
                            exits: true,
                            planned: Some(self.records.unwrap_or(ctx)),
                            text: String::new(),
                        });
                    }
                    Ok(Asked {
                        exits: false,
                        planned: None,
                        text: format!(
                            "bloomery-serve: --ctx {ctx} over 1 slot(s) asks {ctx} positions a \
                             slot, and the card holds 1 of the 2 bytes that takes: a slot holds \
                             at most {} here; ask {} or less, or fewer slots",
                            self.names.unwrap_or(self.most),
                            self.names.unwrap_or(self.most)
                        ),
                    })
                }
            }
        }
        let healthy = Seat {
            most: 118_784,
            records: None,
            names: None,
        };
        let run = |seat: Seat, ctx: u64| {
            let asks = RefCell::new(Vec::new());
            let above = above_default(1_048_576, ctx, seat.plan(&asks)).expect("no ask fails");
            (above, asks.into_inner())
        };
        let (above, asks) = run(healthy, 114_688);
        assert_eq!(
            above,
            Above {
                fit: Fit::Cell { largest: 118_784 },
                stands: Some(true),
                refused: Some(true),
                asked_at: Some(1_048_576),
            }
        );
        assert!(above.held());
        assert_eq!(
            above.say(114_688),
            "above the default 114688: the plan holds at most 118784 positions (its refusal's \
             own; the coarse cell under it 114688), the default is that largest or its cell; the \
             plan at the largest stands true; the step above it, 119808, is refused naming the \
             largest true; held true; the plan asked for its largest at --ctx 1048576"
        );
        assert_eq!(
            asks,
            [
                ("plan-most", 1_048_576),
                ("plan-at-largest", 118_784),
                ("plan-past-largest", 119_808)
            ],
            "the old clause asked the default's next step, which this seat plans"
        );
        // The largest itself as the default: its own plan is the caller's ask.
        let (above, asks) = run(healthy, 118_784);
        assert_eq!((above.held(), above.stands), (true, None));
        assert_eq!(
            asks,
            [("plan-most", 1_048_576), ("plan-past-largest", 119_808)]
        );
        // The target owes nothing, and its line names no ask.
        let (above, asks) = run(healthy, 262_144);
        assert_eq!((above.held(), above.fit), (true, Fit::Target));
        assert!(asks.is_empty());
        assert_eq!(above.asked_at, None);
        assert_eq!(
            above.say(262_144),
            "the default 262144 is the target, none above it"
        );
        // A plan that holds the whole ask names no largest.
        let (above, asks) = run(
            Seat {
                most: 1_048_576,
                ..healthy
            },
            114_688,
        );
        assert_eq!((above.held(), above.fit), (false, Fit::Unnamed));
        assert_eq!(asks, [("plan-most", 1_048_576)]);
        // Each red line names its cause and the ask that read the largest.
        assert_eq!(
            above.say(114_688),
            "above the default 114688: the plan holds the trained context, or its refusal names \
             no largest context; held false; the plan asked for its largest at --ctx 1048576"
        );
        // A default a step low, a step above its cell, or over its plan's largest.
        for ctx in [117_760, 115_712, 122_880] {
            let (above, asks) = run(healthy, ctx);
            assert_eq!(
                (above.held(), above.fit),
                (false, Fit::OffCell { largest: 118_784 }),
                "default {ctx}"
            );
            assert_eq!(
                asks,
                [("plan-most", 1_048_576)],
                "default {ctx}: no more asked"
            );
        }
        let (above, _) = run(healthy, 117_760);
        assert_eq!(
            above.say(117_760),
            "the default 117760 is neither its plan's largest 118784 nor that largest's coarse \
             cell 114688; held false; the plan asked for its largest at --ctx 1048576"
        );
        // A seat that plans above its largest: the step above it is not refused.
        let (above, asks) = run(
            Seat {
                most: 122_880,
                names: Some(118_784),
                ..healthy
            },
            114_688,
        );
        assert_eq!((above.held(), above.refused), (false, Some(false)));
        assert_eq!(
            asks[..2],
            [("plan-most", 1_048_576), ("plan-at-largest", 118_784)]
        );
        // A refusal above the largest that names another largest.
        let no_asks = RefCell::new(Vec::new());
        let mut seat = healthy.plan(&no_asks);
        let other = |name: &'static str, ctx: u64| {
            let mut a = seat(name, ctx)?;
            if name == "plan-past-largest" {
                a.text = a.text.replace("118784", "116736");
            }
            Ok::<_, &'static str>(a)
        };
        let above = above_default(1_048_576, 114_688, other).expect("no ask fails");
        assert_eq!(
            (above.held(), above.stands, above.refused),
            (false, Some(true), Some(false))
        );
        // A largest whose plan does not stand.
        let (above, _) = run(
            Seat {
                records: Some(114_688),
                ..healthy
            },
            114_688,
        );
        assert_eq!((above.held(), above.stands), (false, Some(false)));
        // An ask's error is the clause's.
        let err = above_default::<&'static str>(1_048_576, 114_688, |_, _| Err("the seat"))
            .expect_err("the ask fails");
        assert_eq!(err, "the seat");
    }

    /// The walk up from a default ends on the largest step a plan holds ([`walk_up`]): a plan
    /// that holds to 118,784 (the inkling2 fixture's 8-row plan, round inkplan) is walked from
    /// its default's cell 114,688 over five asks — the four that hold and the short one — to
    /// 118,784 and from a step low in two, and never past the first short step; a plan that
    /// holds nothing above the default is asked its next step only, a default that is the
    /// target not at all; an ask's error is the walk's.
    #[test]
    fn the_walk_up_ends_on_the_largest_step_a_plan_holds() {
        let below = |top: u64| move |c: u64| Ok::<_, &'static str>(c <= top);
        let asked = RefCell::new(Vec::new());
        let mut counting = |c: u64| {
            asked.borrow_mut().push(c);
            Ok::<_, &'static str>(c <= 118_784)
        };
        assert_eq!(walk_up(1_048_576, 114_688, &mut counting), Ok(118_784));
        assert_eq!(
            *asked.borrow(),
            [115_712, 116_736, 117_760, 118_784, 119_808]
        );
        asked.borrow_mut().clear();
        assert_eq!(walk_up(1_048_576, 117_760, &mut counting), Ok(118_784));
        assert_eq!(*asked.borrow(), [118_784, 119_808]);
        asked.borrow_mut().clear();
        assert_eq!(walk_up(1_048_576, 118_784, &mut counting), Ok(118_784));
        assert_eq!(
            *asked.borrow(),
            [119_808],
            "the first short step ends the walk"
        );
        asked.borrow_mut().clear();
        assert_eq!(walk_up(1_048_576, 262_144, &mut counting), Ok(262_144));
        assert!(asked.borrow().is_empty(), "the target owes no ask");
        assert_eq!(walk_up(1_048_576, 114_688, below(0)), Ok(114_688));
        // A plan that holds again above a short step: the walk stops at the short one.
        assert_eq!(
            walk_up(1_048_576, 114_688, |c| Ok::<_, &'static str>(c != 116_736)),
            Ok(115_712)
        );
        assert_eq!(
            walk_up::<&'static str>(1_048_576, 114_688, |_| Err("no plan")),
            Err("no plan")
        );
    }
}
