//! Whether a model file fits this Mac, read from its header alone: the flags a start gives it
//! ([`Wants`]) held against what its family takes ([`crate::arch::takes`]), then the family's
//! check of its shape and the open's room rule at the device's free bytes, asked of the family
//! that serves the file's architecture ([`crate::arch::fit_at`]). The pick plans a row with it
//! (`fit: planned`), and a start by `-m` or `--hf` asks it before the load, so that a file the
//! server cannot run, or cannot hold, ends in its class (`unsupported`, `usage`, `lever`,
//! `no-fit`) and not in the unnamed refusal, and a dry run and a real start reach one verdict.

use std::path::Path;

use gguf::Split;
use serve::exit::Code;

use super::refuse::Refusal;
use crate::plan::{Unasked, open_plan_header};
use crate::session::room::{self, SessionBytes};

pub use crate::plan::{Fits, Unfit};

/// The cache rows an open takes by default, at most.
pub const CTX_DEFAULT: usize = 32768;

/// What the flags of a start ask of the file it runs, the ones that can refuse it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wants {
    /// `--ctx`: the cache rows; none asks for the open's default.
    pub ctx: Option<usize>,
    /// `--draft`: the speculative draft mode, when asked.
    pub draft: Option<super::flags::Draft>,
    /// `--mmproj`: the bytes the image tower takes on the device beside the session
    /// ([`crate::vision::seat::device_bytes`]); `None` takes no image.
    pub image: Option<u64>,
    /// `BLOOMERY_METAL_MX8`, the value the process holds: the layout of an MXFP8 coda.
    pub mx8: Option<&'static str>,
    /// `--cache-ram` and `--slot-save-path`: the flags given, as the words a refusal names them in
    /// ([`super::flags::cache_asked`]); `None` asks for no saved sequence state.
    pub cache: Option<&'static str>,
    /// `--image-min-tokens` and `--image-max-tokens`: the flags given, as the words a refusal
    /// names them in ([`super::flags::ImageBounds::named`]); they bound the tower of a family that
    /// takes images, so a family that takes none refuses them. `None` asks for no bound.
    pub bounds: Option<&'static str>,
    /// `--parallel`: the slots that take the session in turns, as given (none, or 1: the one slot
    /// of every start before the flag). Each slot's state waits parked on the host while another
    /// has the session, so the room must hold the states ([`parked`]).
    pub parallel: Option<usize>,
}

impl Wants {
    /// The room a session is judged against when the device has `free` bytes: less the bytes the
    /// image tower of `--mmproj` asks beside it ([`room_beside`]). The one owner of the figure:
    /// a pick's room, the plan of each row, a start's fit check and its refusal all take it from
    /// here.
    #[must_use]
    pub fn room_in(&self, free: u64) -> u64 {
        room_beside(free, self.image.unwrap_or(0))
    }
}

/// The bytes of the device's `free` room left once `beside` bytes are taken first by what the
/// session serves beside it (the image tower, [`crate::vision::seat::device_bytes`]).
#[must_use]
pub fn room_beside(free: u64, beside: u64) -> u64 {
    free.saturating_sub(beside)
}

/// The classes a start gives a fit refusal. The type is the plan's ([`crate::plan::Unfit`]); the
/// class of a refusal is the start's.
impl Unfit {
    /// The class the start ends in.
    #[must_use]
    pub fn code(&self) -> Code {
        match self {
            Unfit::Unsupported(_) => Code::Unsupported,
            Unfit::Usage(_) | Unfit::PastLimit { .. } => Code::Usage,
            Unfit::Lever(_) => Code::Lever,
            Unfit::NoFit { .. } => Code::NoFit,
        }
    }

    /// The bytes the plan asked, where it says.
    #[must_use]
    pub fn need(&self) -> Option<u64> {
        match self {
            Unfit::NoFit { need, .. } => *need,
            Unfit::Unsupported(_) | Unfit::Usage(_) | Unfit::Lever(_) | Unfit::PastLimit { .. } => {
                None
            }
        }
    }

    /// The cache rows to offer instead: the count the file was trained to, or the most that fit
    /// the room. `None` when no count of rows would hold, or the refusal is not about rows.
    #[must_use]
    pub fn ctx_offer(&self) -> Option<usize> {
        match self {
            Unfit::PastLimit { limit, .. } => Some(*limit),
            Unfit::NoFit { largest_ctx, .. } => *largest_ctx,
            Unfit::Unsupported(_) | Unfit::Usage(_) | Unfit::Lever(_) => None,
        }
    }

    /// The refusal of a start: the class, the words, and `--ctx N` where a count of rows would
    /// hold ([`Unfit::ctx_offer`]).
    #[must_use]
    pub fn refusal(&self) -> Refusal {
        let refusal = Refusal::new(self.code(), self.to_string());
        match self.ctx_offer() {
            Some(rows) => refusal.offering(&["--ctx", &rows.to_string()]),
            None => refusal,
        }
    }
}

/// The cache flags of `wants` held against a family `takes` of a file `named`: refused in the usage
/// class, naming the flags, where the family's session keeps no byte form of its sequence. Every
/// row of [`crate::arch`] keeps one today, so a test hands it a [`crate::arch::Takes`] of its own.
///
/// # Errors
/// [`Unfit::Usage`].
fn refuse_cache(
    path: &Path,
    named: &str,
    takes: crate::arch::Takes,
    wants: &Wants,
) -> Result<(), Unfit> {
    match wants.cache {
        Some(flags) if !takes.cache => Err(Unfit::Usage(format!(
            "{}: a {named} file keeps no saved sequence state on Metal yet: its session has no byte \
             form of its sequence, which {flags} would hold",
            path.display()
        ))),
        _ => Ok(()),
    }
}

/// `--parallel` of `slots` held against what a family `takes`: the slots take the session in
/// turns, and a turn parks the state the session leaves as the byte form of its sequence, so a
/// family whose session keeps none serves one slot. The words, where it does not; the caller names
/// the file and gives the class (the usage class).
///
/// # Errors
/// The refusal's words.
pub fn refuse_turns(named: &str, takes: crate::arch::Takes, slots: usize) -> Result<(), String> {
    if slots > 1 && !takes.cache {
        return Err(format!(
            "--parallel {slots}: a {named} file serves one slot on Metal: the slots take the session \
             in turns, parking each slot's sequence as its byte form, which its session has none of"
        ));
    }
    Ok(())
}

/// [`refuse_turns`] for the file at `path` of the family `named`, as the plan's check of a start:
/// the usage class, naming the file.
///
/// # Errors
/// [`Unfit::Usage`].
fn refuse_slots(
    path: &Path,
    named: &str,
    takes: crate::arch::Takes,
    wants: &Wants,
) -> Result<(), Unfit> {
    refuse_turns(named, takes, wants.parallel.unwrap_or(1))
        .map_err(|why| Unfit::Usage(format!("{}: {why}", path.display())))
}

/// What the file at `path` asks of the Mac under `wants` (its `ctx` unasked: the open's default
/// under `cap`), against `free` bytes of room: the device's less the image tower's
/// ([`Wants::room_in`], the caller's to take). A GGUF's first shard or a checkpoint folder, read
/// by its header and tensor table alone. A file the reader refuses is `unsupported`.
///
/// # Errors
/// [`Unfit`], in the class a start ends in.
pub fn of_path(path: &Path, wants: &Wants, cap: usize, free: u64) -> Result<Fits, Unfit> {
    let header = open_plan_header(path).map_err(|e| Unfit::Unsupported(e.to_string()))?;
    let split = header.split();
    let takes = crate::arch::takes(split.architecture());
    let named = split
        .architecture()
        .unwrap_or("a file that names no architecture");
    match wants.draft {
        Some(super::flags::Draft::Lookup) if !takes.draft_lookup => {
            return Err(Unfit::Usage(format!(
                "{}: a {named} file serves no lookup draft (--draft lookup)",
                path.display()
            )));
        }
        Some(super::flags::Draft::Mtp) if !takes.draft_mtp => {
            return Err(Unfit::Usage(format!(
                "{}: a {named} file serves no MTP draft (--draft mtp, --mtp)",
                path.display()
            )));
        }
        _ => {}
    }
    if wants.image.is_some() && !takes.image {
        return Err(Unfit::Usage(format!(
            "{}: a {named} file takes no image input on Metal (--mmproj)",
            path.display()
        )));
    }
    if let Some(flags) = wants.bounds
        && !takes.image
    {
        return Err(Unfit::Usage(format!(
            "{}: a {named} file takes no image input on Metal, so {flags} bound nothing (--mmproj)",
            path.display()
        )));
    }
    refuse_cache(path, named, takes, wants)?;
    refuse_slots(path, named, takes, wants)?;
    if let Some(value) = wants.mx8
        && !takes.mx8
    {
        return Err(Unfit::Lever(format!(
            "{}: {}={value} picks the layout of an MXFP8 coda; a {named} file has none",
            path.display(),
            bloomery_levers::METAL_MX8
        )));
    }
    fit_slots(
        split,
        path,
        wants.ctx,
        cap,
        free,
        wants.parallel.unwrap_or(1),
    )
}

/// The fit of the file `split` for a start of `slots` slots: the family's fit at `asked` cache
/// rows (unasked: the default under `cap`, cut to the room the load asks) held to `free` bytes,
/// then the room the slots' parked states ask ([`parked`]) out of what the load leaves. The one
/// owner of the slots' share of a fit: the plan of a start ([`of_path`]) and the open of a start
/// ([`at_open`]) both read it, so they agree on the rows.
///
/// - With no `--ctx` the rows are cut until the load and the states fit, as the load alone is cut
///   to the room; the cut is stamped as the unasked rule's ([`Fits::unasked`]), so the start names
///   it. A room no count of rows holds the states in is refused by name.
/// - With an asked `--ctx` that the states do not fit, the refusal names the most slots that fit
///   at that count and the most rows that hold the slots, `--ctx R` offered.
///
/// One slot parks nothing and is the family's fit as it is. The room the load itself lacks is the
/// family's refusal, its offer of rows narrowed to the rows that hold the states too.
///
/// # Errors
/// [`Unfit`], in the class a start ends in.
fn fit_slots(
    split: &Split,
    path: &Path,
    asked: Option<usize>,
    cap: usize,
    free: u64,
    slots: usize,
) -> Result<Fits, Unfit> {
    let fit = |rows| crate::arch::fit_at(split, path, rows, cap, free);
    let first = fit(asked);
    if slots <= 1 {
        return first;
    }
    let states = |at: &Fits| parked(free.saturating_sub(at.held_bytes), at.seq_bytes, 0, slots);
    // The load and the states hold up to some count of rows and not past it: every class that
    // scales with the rows never shrinks as they grow.
    let holds = |rows: usize| fit(Some(rows)).is_ok_and(|at| states(&at).is_ok());
    match first {
        Ok(at) => {
            let Err(many) = states(&at) else {
                return Ok(at);
            };
            match (asked, largest_below(at.ctx, holds)) {
                (None, Some(rows)) => {
                    let cut = fit(Some(rows))?;
                    Ok(Fits {
                        unasked: at.unasked.map(|u| Unasked { ctx: rows, ..u }),
                        ..cut
                    })
                }
                (_, largest_ctx) => {
                    let tail = match largest_ctx {
                        Some(rows) => format!("; --ctx {rows} holds {slots} slots"),
                        None => format!("; no --ctx holds {slots} slots"),
                    };
                    Err(Unfit::NoFit {
                        message: format!("{}: {}{tail}", path.display(), many.words(at.ctx)),
                        need: Some(at.held_bytes.saturating_add(many.need())),
                        largest_ctx,
                    })
                }
            }
        }
        // The load alone does not fit: the rows offered are the ones that hold the states too.
        Err(Unfit::NoFit {
            message,
            need,
            largest_ctx,
        }) => Err(Unfit::NoFit {
            message,
            need,
            largest_ctx: largest_ctx.and_then(|most| largest_below(most.saturating_add(1), holds)),
        }),
        Err(other) => Err(other),
    }
}

/// The slack a parked state takes beyond the sequence's own bytes ([`Fits::seq_bytes`]): its
/// header and the rows a draft waits on. A header is under a kilobyte and a draft's waiting rows
/// at most a pass's rows of the hidden width in f32 [derived], so one MiB holds them.
pub const PARK_SLACK: u64 = 1 << 20;

/// What `--parallel N` takes of the room the load left: N slots over a session that holds one
/// sequence give it in turns, and the state of a slot the session left waits parked on the host
/// (`serve::Park::States`). Taken before the prompt cache's budget: the parked states and the
/// cache must not both count the same bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parked {
    /// The slots.
    pub slots: usize,
    /// The bytes one parked state takes at most: the sequence's at the open's rows, a draft's
    /// side and [`PARK_SLACK`].
    pub per_slot: u64,
    /// The parked states' budget: every slot's state at its most, since a turn parks the state
    /// it leaves before it takes its successor's out of the table. 0 for one slot, which parks
    /// nothing.
    pub budget: u64,
    /// What the room leaves the prompt cache's rule after the parked states.
    pub left: u64,
}

impl Parked {
    /// The start line for a start of several slots: the words the slots, the park budget and what
    /// is left for the prompt cache are read from.
    #[must_use]
    pub fn line(&self) -> String {
        format!(
            "bloomery-serve-metal: slots {}, in turns (one sequence on the session, the others \
             parked): park budget {} bytes ({} states of up to {} bytes each), taken from the \
             room before the prompt cache; {} bytes left for the cache's rule",
            self.slots, self.budget, self.slots, self.per_slot, self.left
        )
    }
}

/// `--parallel N` slots the room cannot hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TooMany {
    pub slots: usize,
    pub per_slot: u64,
    /// The room the load left.
    pub left: u64,
    /// The most slots that fit at these rows: 1 where not even two do.
    pub largest: usize,
}

impl TooMany {
    /// The bytes the slots' parked states ask.
    #[must_use]
    pub fn need(&self) -> u64 {
        self.per_slot.saturating_mul(self.slots as u64)
    }

    /// The refusal's words at `ctx` cache rows.
    #[must_use]
    pub fn words(&self, ctx: usize) -> String {
        format!(
            "--parallel {}: the slots take the session in turns and each slot's state waits \
             parked on the host: {} states of up to {} bytes at --ctx {ctx} are {} bytes, and the \
             room the load leaves is {} bytes; at most --parallel {} fits at this --ctx-size \
             (fewer cache rows make each state smaller)",
            self.slots,
            self.slots,
            self.per_slot,
            self.need(),
            self.left,
            self.largest
        )
    }
}

/// The slots' share of the room: `slots` states of the sequence's `seq_bytes` and a draft's
/// `side`, each with [`PARK_SLACK`], against `left`, the room the load left. One slot parks
/// nothing and takes none of it. Pure: the four terms are the whole input.
///
/// # Errors
/// [`TooMany`], naming the most slots that fit.
pub fn parked(left: u64, seq_bytes: u64, side: u64, slots: usize) -> Result<Parked, TooMany> {
    let per_slot = seq_bytes.saturating_add(side).saturating_add(PARK_SLACK);
    if slots <= 1 {
        return Ok(Parked {
            slots: 1,
            per_slot,
            budget: 0,
            left,
        });
    }
    let budget = per_slot.saturating_mul(slots as u64);
    if budget > left {
        let fit = usize::try_from(left / per_slot).unwrap_or(usize::MAX);
        return Err(TooMany {
            slots,
            per_slot,
            left,
            largest: fit.max(1),
        });
    }
    Ok(Parked {
        slots,
        per_slot,
        budget,
        left: left - budget,
    })
}

/// The largest count of rows below `rows` for which `holds` says yes, `holds` true up to some
/// count and false past it; `None` when no count of at least 1 holds.
fn largest_below(rows: usize, holds: impl Fn(usize) -> bool) -> Option<usize> {
    let (mut low, mut high) = (0, rows);
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if holds(mid) {
            low = mid;
        } else {
            high = mid;
        }
    }
    (low >= 1).then_some(low)
}

/// What an open is judged at: the file's fit and the device's free bytes it was judged at, the
/// figure the session's own room rule is held to ([`room_at_open`]). Only [`at_open`] builds one,
/// and a session of a start opens on it, so the rows it serves and the figure it is held to are one
/// reading of the census, and no figure of another origin reaches the room rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Judged {
    fits: Fits,
    free: u64,
    /// The slots the start serves ([`Wants::parallel`]); the rows were cut to hold their parked
    /// states ([`fit_slots`]).
    slots: usize,
}

impl Judged {
    /// The cache rows the start serves.
    #[must_use]
    pub fn ctx(&self) -> usize {
        self.fits.ctx
    }

    /// The device's free bytes the open's room rule leaves after the load: the figure the start
    /// was judged at less the bytes the session asks of the driver at the rows it serves
    /// ([`Fits::held_bytes`], the copies among them), 0 when the ask passes it (a load that
    /// passed the rule leaves none past it). One reading of the census, the rule's own.
    #[must_use]
    pub fn left_after_load(&self) -> u64 {
        self.free.saturating_sub(self.fits.held_bytes)
    }

    /// The parked states of the start's slots, `side` bytes of a draft's side beside each, taken
    /// out of the room the load left ([`parked`]); what remains is the prompt cache's to divide
    /// ([`Parked::left`]). The rows were cut and judged for the states of the sequence alone
    /// ([`fit_slots`]), so a refusal here is a draft's side the rows left no room for: `no-fit`,
    /// naming the most slots that fit at these rows (it cannot name the rows that would hold the
    /// side: the draft's bytes are known once it is open).
    ///
    /// # Errors
    /// The refusal, naming the most slots that fit at these rows.
    pub fn parked(&self, side: u64) -> Result<Parked, Refusal> {
        parked(
            self.left_after_load(),
            self.fits.seq_bytes,
            side,
            self.slots,
        )
        .map_err(|many| {
            Refusal::new(Code::NoFit, many.words(self.fits.ctx)).lacking(
                self.fits.held_bytes.saturating_add(many.need()),
                self.free,
                None,
            )
        })
    }

    /// The bytes of the sequence at the rows served ([`Fits::seq_bytes`]).
    #[must_use]
    pub fn seq_bytes(&self) -> u64 {
        self.fits.seq_bytes
    }

    /// The line naming the room's cut of an unset `--ctx`, the slots' parked states among what
    /// the cut counts; none when the default stands or a count was asked.
    #[must_use]
    pub fn note(&self) -> Option<String> {
        self.fits
            .unasked
            .and_then(|unasked| unasked.note_slots(self.slots))
    }
}

/// The open's room rule for the session `checked` of `file` (checkpoints every `every` positions):
/// held to the figure the start `judged` it at, the census not read again, so a reading that moved
/// after the cut cannot refuse the cut's own session (the cut leaves less than a row's bytes of
/// room); an open no start judged (`None`, a gate's) takes the one reading `read` gives.
///
/// # Errors
/// The family's refusal of a load past the figure, naming the bytes and the rows that fit, or the
/// error of `read`.
pub fn room_at_open<F: SessionBytes>(
    judged: Option<&Judged>,
    file: &F,
    checked: &F::Checked,
    every: u32,
    read: impl FnOnce() -> Result<u64, F::Error>,
) -> Result<(), F::Error> {
    let free = match judged {
        Some(judged) => judged.free,
        None => read()?,
    };
    room::room(file, checked, every, free)
}

/// The fit of the file `split` at the open, `asked` cache rows or the default under `cap`, at one
/// reading of the device's free bytes ([`at_open_with`] on the device's census). Every caller that
/// opens a session takes its rows from this and opens on what it returns: the cut of an unset
/// count, the room rule and the session's own check ([`room_at_open`]) hold to one figure.
///
/// # Errors
/// The refusal of a start, in the class of its [`Unfit`]: a memory the session does not fit is
/// `no-fit` offering `--ctx N`; a census that cannot be read is the unnamed class, by name.
pub fn at_open(
    split: &Split,
    model: &Path,
    asked: Option<usize>,
    cap: usize,
) -> Result<Judged, Refusal> {
    at_open_beside(split, model, asked, cap, 0, 1)
}

/// [`at_open`] with `beside` bytes of the device's room taken first by what the session serves
/// beside it (the image tower, [`crate::vision::seat::device_bytes`]): the session is judged at
/// what is left; and for `slots` slots that take it in turns, whose parked states take their room
/// out of what the load leaves ([`fit_slots`]: an unset count of rows is cut to hold them too).
///
/// # Errors
/// As [`at_open`].
pub fn at_open_beside(
    split: &Split,
    model: &Path,
    asked: Option<usize>,
    cap: usize,
    beside: u64,
    slots: usize,
) -> Result<Judged, Refusal> {
    at_open_with(split, model, asked, cap, slots, || {
        crate::plan::device_room().map(|d| room_beside(d.free, beside))
    })
}

/// [`at_open`] with the census as `read` gives it: read once, here.
fn at_open_with(
    split: &Split,
    model: &Path,
    asked: Option<usize>,
    cap: usize,
    slots: usize,
    read: impl FnOnce() -> Result<u64, String>,
) -> Result<Judged, Refusal> {
    let free = read().map_err(|e| {
        Refusal::new(
            Code::Refused,
            format!("the device's free bytes could not be read: {e}"),
        )
    })?;
    // A room that cannot hold the file says the bytes it took, the room and the context that holds.
    let fits = fit_slots(split, model, asked, cap, free, slots).map_err(|e| e.refusal_at(free))?;
    Ok(Judged { fits, free, slots })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use gguf::write::{Layout as FileLayout, TensorDecl};

    use super::*;
    use crate::arch::synthetic_room_at_open;

    /// A file the reader cannot take is `unsupported`, named with its path, and a missing file
    /// too: the plan never says it fits what it did not read. Mutant: an `of_path` that maps the
    /// reader's refusal to a fit.
    #[test]
    fn a_file_the_reader_refuses_is_unsupported() {
        let dir = std::env::temp_dir().join(format!("bloomery-fit-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("a scratch dir");
        let junk = dir.join("junk.gguf");
        fs::write(&junk, b"not a model file").expect("a file");
        for path in [junk.as_path(), dir.join("missing.gguf").as_path()] {
            let e = of_path(path, &Wants::default(), 4096, u64::MAX).unwrap_err();
            assert_eq!(e.code(), Code::Unsupported, "{e}");
            assert!(
                e.to_string().contains("junk") || e.to_string().contains("missing"),
                "{e}"
            );
            assert_eq!(e.need(), None);
        }
        fs::remove_dir_all(dir).expect("cleaned");
    }

    /// A scratch directory of the test's own.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bloomery-fit-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("a scratch dir");
        dir
    }

    /// A GGUF file of one tensor and `arch` for its architecture, cut short before the tensor's
    /// data: a header the reader takes and no family's check accepts.
    fn bare_file(dir: &Path, arch: &str) -> PathBuf {
        let kvs = vec![(
            gguf::GENERAL_ARCHITECTURE.to_owned(),
            gguf::Value::String(arch.to_owned()),
        )];
        let tensor = TensorDecl {
            name: "x.weight".to_owned(),
            dims: vec![4],
            type_id: gguf::GgmlType::F32.as_u32(),
            nbytes: 16,
        };
        let layout = FileLayout::new(&kvs, vec![tensor]).expect("the header lays out");
        let path = dir.join(format!("{arch}.gguf"));
        fs::write(&path, layout.header_bytes()).expect("a file");
        path
    }

    /// A flag a family does not take is refused in its own class before the shape is read: a draft
    /// of a file whose family serves none is a usage refusal, the MXFP8 lever beside a file with no
    /// such coda a lever's, the cache flags of a family with no byte form of its sequence a usage
    /// refusal too; where the family takes the flag, the flag refuses nothing and the file's shape
    /// is judged. Mutant: `takes` swapped, or the gate dropped.
    #[test]
    fn a_flag_the_family_does_not_take_is_refused_in_its_class() {
        let dir = scratch("flags");
        let no_draft = crate::arch::FAMILIES[0].arch;
        let other = "unregistered";
        let draft_mtp = Wants {
            draft: Some(crate::agent::flags::Draft::Mtp),
            ..Wants::default()
        };
        let draft_lookup = Wants {
            draft: Some(crate::agent::flags::Draft::Lookup),
            ..Wants::default()
        };
        let mx8 = Wants {
            mx8: Some("rows"),
            ..Wants::default()
        };
        let image = Wants {
            image: Some(1 << 30),
            ..Wants::default()
        };
        let cache = Wants {
            cache: Some("--cache-ram and --slot-save-path"),
            ..Wants::default()
        };
        let bounds = Wants {
            bounds: Some("--image-max-tokens"),
            ..Wants::default()
        };
        let a = bare_file(&dir, no_draft);
        let b = bare_file(&dir, other);
        // The image flag: the default session takes none (an unregistered family's file is its),
        // so `--mmproj` is refused in the usage class, naming the flag; a family that takes images
        // (the Inkling 2 row, since 2026-12-08) is refused nothing by the flag and its shape is
        // judged. Mutant: `takes.image` read the wrong way.
        assert!(
            !crate::arch::DEFAULT.image && crate::arch::FAMILIES[0].image,
            "the default session takes no image and the Inkling 2 row takes images"
        );
        let refused = of_path(&b, &image, 4096, u64::MAX).unwrap_err();
        assert_eq!(refused.code(), Code::Usage, "{refused}");
        assert!(refused.to_string().contains("--mmproj"), "{refused}");
        assert_eq!(
            of_path(&a, &image, 4096, u64::MAX).unwrap_err().code(),
            Code::Unsupported,
            "a family that takes images is refused nothing by the flag"
        );
        // The image bounds go with the image input: a family that takes none is refused them by
        // name (they bound nothing), one that takes images is refused nothing by the flags.
        // Mutant: the gate dropped, so a text-only start ignores the flags in silence.
        let refused = of_path(&b, &bounds, 4096, u64::MAX).unwrap_err();
        assert_eq!(refused.code(), Code::Usage, "{refused}");
        assert!(
            refused.to_string().contains("--image-max-tokens"),
            "{refused}"
        );
        assert_eq!(
            of_path(&a, &bounds, 4096, u64::MAX).unwrap_err().code(),
            Code::Unsupported,
            "a family that takes images is refused nothing by the bounds"
        );
        let refused = of_path(&a, &draft_mtp, 4096, u64::MAX).unwrap_err();
        assert_eq!(refused.code(), Code::Usage, "{refused}");
        assert!(refused.to_string().contains("--draft"), "{refused}");
        // `inkling2` accepts `--draft lookup`, so shape checking runs (Unsupported on bare file).
        assert_eq!(
            of_path(&a, &draft_lookup, 4096, u64::MAX)
                .unwrap_err()
                .code(),
            Code::Unsupported
        );
        let refused = of_path(&b, &mx8, 4096, u64::MAX).unwrap_err();
        assert_eq!(refused.code(), Code::Lever, "{refused}");
        assert!(
            refused.to_string().contains("BLOOMERY_METAL_MX8=rows"),
            "{refused}"
        );
        // The cache flags: every family a start serves keeps a byte form of its sequence (the
        // Inkling 2, Qwen4 and default sessions), so a file of any of them is refused nothing by
        // the flags and its shape is judged; a family that keeps none (a `Takes` of the test's own)
        // is refused in the usage class, naming the flags, before the shape is read. Mutants:
        // `takes.cache` read the wrong way, the gate dropped.
        let qwen4 = bare_file(&dir, crate::arch::qwen4exp::ARCH);
        assert!(
            crate::arch::FAMILIES.iter().all(|f| f.cache) && crate::arch::DEFAULT.cache,
            "every row keeps a byte form: the refusal below is held on a family of the test's own"
        );
        for path in [&a, &b, &qwen4] {
            assert_eq!(
                of_path(path, &cache, 4096, u64::MAX).unwrap_err().code(),
                Code::Unsupported,
                "a family that keeps a byte form is refused nothing by the flags"
            );
        }
        let no_form = crate::arch::Takes {
            cache: false,
            ..crate::arch::DEFAULT
        };
        let refused = refuse_cache(&b, "fake", no_form, &cache).unwrap_err();
        assert_eq!(refused.code(), Code::Usage, "{refused}");
        assert!(
            refused
                .to_string()
                .contains("--cache-ram and --slot-save-path"),
            "{refused}"
        );
        assert!(
            refused.to_string().contains("no saved sequence state"),
            "{refused}"
        );
        assert!(refuse_cache(&b, "fake", no_form, &Wants::default()).is_ok());
        assert!(refuse_cache(&b, "fake", crate::arch::DEFAULT, &cache).is_ok());
        for (path, wants) in [
            (&a, &mx8),
            (&b, &draft_mtp),
            (&b, &draft_lookup),
            (&a, &Wants::default()),
        ] {
            let judged = of_path(path, wants, 4096, u64::MAX).unwrap_err();
            assert_eq!(judged.code(), Code::Unsupported, "{judged}");
        }
        // `qwen4exp` refuses both lookup and MTP drafts as Usage.
        for wants in [&draft_lookup, &draft_mtp] {
            let refused = of_path(&qwen4, wants, 4096, u64::MAX).unwrap_err();
            assert_eq!(refused.code(), Code::Usage, "{refused}");
            assert!(refused.to_string().contains("--draft"), "{refused}");
        }
        fs::remove_dir_all(dir).expect("cleaned");
    }

    /// A file is judged at the rows asked, and what a refusal offers holds: a count past the
    /// file's training is `usage` offering the count it was trained to, a count the room cannot
    /// hold is `no-fit` offering the most rows that do, that count starts, and one more does not;
    /// unasked, the open takes that same count. Mutant: a limit compared with `>=`, or an offer
    /// one row over.
    #[test]
    fn a_file_is_judged_at_the_rows_asked_and_the_offer_holds() {
        let dir = scratch("rows");
        let path = dir.join("synthetic.gguf");
        fs::write(&path, crate::arch::synthetic_header().0).expect("a file");
        let at = |ctx: Option<usize>, free: u64| {
            of_path(
                &path,
                &Wants {
                    ctx,
                    ..Wants::default()
                },
                4096,
                free,
            )
        };
        let whole = at(Some(4096), u64::MAX).expect("the file holds at 4096 rows");
        assert_eq!(whole.ctx, 4096);
        assert_eq!(at(None, u64::MAX).expect("unasked").ctx, 4096, "the cap");
        let train = 262_144;
        assert_eq!(at(Some(train), u64::MAX).expect("trained").ctx, train);
        let past = at(Some(train + 1), u64::MAX).unwrap_err();
        assert_eq!(past.code(), Code::Usage, "{past}");
        assert_eq!(past.refusal().next, [["--ctx", "262144"]]);

        let tight = whole.held_bytes - 1;
        let short = at(Some(4096), tight).unwrap_err();
        assert_eq!(short.code(), Code::NoFit, "{short}");
        assert_eq!(short.need(), Some(whole.held_bytes));
        let most = short.ctx_offer().expect("fewer rows fit");
        assert!(most < 4096, "{most}");
        assert_eq!(
            short.refusal().next,
            [["--ctx".to_owned(), most.to_string()]]
        );
        assert_eq!(at(Some(most), tight).expect("the offer starts").ctx, most);
        assert!(at(Some(most + 1), tight).is_err(), "one more row does not");
        assert_eq!(
            at(None, tight).expect("unasked is cut to the room").ctx,
            most
        );
        fs::remove_dir_all(dir).expect("cleaned");
    }

    /// The classes of a file that does not fit: its shape, which no room cures; a flag its family
    /// does not take; a count of rows past its training; and the room, which a smaller context or
    /// file does. A count that would hold is offered as `--ctx N`; the rest offer none.
    #[test]
    fn an_unfit_file_is_its_class_and_offers_the_rows_that_hold() {
        let shape = Unfit::Unsupported("a shape".to_owned());
        let flag = Unfit::Usage("a flag".to_owned());
        let lever = Unfit::Lever("a lever".to_owned());
        let past = Unfit::PastLimit {
            message: "past".to_owned(),
            limit: 4096,
        };
        let room = Unfit::NoFit {
            message: "the load asks 9 bytes".to_owned(),
            need: Some(9),
            largest_ctx: Some(512),
        };
        let none = Unfit::NoFit {
            message: "not one row".to_owned(),
            need: Some(9),
            largest_ctx: None,
        };
        assert_eq!((shape.code(), shape.need()), (Code::Unsupported, None));
        assert_eq!((flag.code(), lever.code()), (Code::Usage, Code::Lever));
        assert_eq!((past.code(), past.need()), (Code::Usage, None));
        assert_eq!((room.code(), room.need()), (Code::NoFit, Some(9)));
        assert_eq!(room.refusal().message, "the load asks 9 bytes");
        let nothing: [[&str; 2]; 0] = [];
        assert_eq!(shape.refusal().next, nothing);
        assert_eq!(flag.refusal().next, nothing);
        assert_eq!(past.refusal().next, [["--ctx", "4096"]]);
        assert_eq!(room.refusal().next, [["--ctx", "512"]]);
        assert_eq!(none.refusal().next, nothing);
    }

    /// The synthetic file at `dir`, whose header and tensor table the plan reads.
    fn synthetic(dir: &Path) -> (PathBuf, crate::plan::Header) {
        let path = dir.join("synthetic.gguf");
        fs::write(&path, crate::arch::synthetic_header().0).expect("a file");
        let header = open_plan_header(&path).expect("the header reads");
        (path, header)
    }

    /// The room beside an image tower is the device's less the tower's bytes, never below 0, and
    /// the device's own with no tower: the one figure a pick, a plan and a start's fit check take.
    /// Mutant: the tower left in the room, or a room past the device's.
    #[test]
    fn the_room_beside_a_tower_is_the_devices_less_its_bytes() {
        let none = Wants::default();
        let tower = Wants {
            image: Some(2),
            ..Wants::default()
        };
        assert_eq!((none.room_in(20), tower.room_in(20)), (20, 18));
        assert_eq!(tower.room_in(1), 0, "a room below the tower is none");
        assert_eq!(room_beside(20, 0), 20);
    }

    /// An open with no `--ctx` is cut and judged at one reading of the free bytes: the census is
    /// read once, the rows are the largest that fit that figure, the figure is what the start
    /// holds on to, and the line naming the cut states it. Mutant: the figure kept one byte under
    /// the one the cut used.
    #[test]
    fn an_unasked_start_cuts_and_hands_on_the_one_reading() {
        let dir = scratch("one-reading");
        let (path, header) = synthetic(&dir);
        let split = header.split();
        let held = |rows: usize| {
            at_open_with(split, &path, Some(rows), 4096, 1, || Ok(u64::MAX))
                .expect("the rows hold")
                .fits
                .held_bytes
        };
        let rows = 48;
        let row = held(rows + 1) - held(rows);
        assert!(row >= 4, "a row of the cache costs bytes: {row}");
        // The room the cut fills to within a fraction of a row, as a census leaves it.
        let free = held(rows) + row / 4;
        let mut reads = 0;
        let judged = at_open_with(split, &path, None, 4096, 1, || {
            reads += 1;
            Ok(free)
        })
        .expect("the cut's own session fits the reading it was cut at");
        assert_eq!(
            (reads, judged.free, judged.fits.ctx, judged.fits.held_bytes),
            (1, free, rows, held(rows)),
            "one reading, kept as read, at the rows it cut"
        );
        assert!(
            judged.note().is_some_and(|n| n.contains(&free.to_string())),
            "the note names the figure: {:?}",
            judged.note()
        );
        fs::remove_dir_all(dir).expect("cleaned");
    }

    /// An open is held to the figure its start cut the rows at. The cut leaves less than a row of
    /// room, so a census read again after it can fall under the cut's own session: an open given
    /// the `Judged` passes whatever the census says next (a byte under the session's bytes, none,
    /// more), does not read it, and refuses a session of one row more at that figure; an open no
    /// start judged takes its own reading and meets the lower figure by name. Mutant:
    /// `room_at_open` reading the census whatever `judged` is (the old open), or holding to a
    /// figure a byte under it, or to none.
    #[test]
    fn an_open_is_held_to_the_figure_its_rows_were_cut_at() {
        let dir = scratch("held");
        let (path, header) = synthetic(&dir);
        let split = header.split();
        let held = |rows: usize| {
            at_open_with(split, &path, Some(rows), 4096, 1, || Ok(u64::MAX))
                .expect("the rows hold")
                .fits
                .held_bytes
        };
        let rows = 48;
        // A byte short of one more row: the most room the cut can leave.
        let free = held(rows + 1) - 1;
        let judged = at_open_with(split, &path, None, 4096, 1, || Ok(free)).expect("the cut");
        assert_eq!(judged.ctx(), rows, "the cut leaves a byte short of one row");
        let asked = held(rows);
        assert!(asked <= free && free - asked < asked, "{asked} {free}");
        let at = |rows, judged, census| synthetic_room_at_open(split, rows, judged, || census);
        for later in [asked - 1, 0, asked / 2, free, free + asked] {
            at(rows, Some(&judged), later)
                .unwrap_or_else(|e| panic!("a census of {later} refused the cut's session: {e}"));
        }
        let past = at(rows + 1, Some(&judged), u64::MAX)
            .expect_err("a session of one row more is past the figure, whatever the census says");
        assert!(
            past.contains(&format!(
                "the device's free bytes are {free}; a cache of {rows} rows fits"
            )),
            "{past}"
        );
        let lower = at(rows, None, asked - 1)
            .expect_err("an open that reads the census again meets the lower figure");
        assert!(
            lower.contains(&format!(
                "the device's free bytes are {}; a cache of {} rows fits",
                asked - 1,
                rows - 1
            )),
            "{lower}"
        );
        fs::remove_dir_all(dir).expect("cleaned");
    }

    /// A refusal at the open is the start's class, and a census that cannot be read is named: the
    /// room's refusal is `no-fit` (80) offering the most rows that hold, through [`Unfit::refusal`]
    /// and not as its words alone; a census that fails is the unnamed class with the reason.
    /// Mutant: the refusal taken as its words alone (`Refusal::from`), which is the unnamed class
    /// with no `next`; or `refusal()` for `refusal_at(free)`, which drops the bytes.
    #[test]
    fn an_open_refusal_is_the_starts_class_and_an_unread_census_is_named() {
        let dir = scratch("open-class");
        let (path, header) = synthetic(&dir);
        let split = header.split();
        let held = |rows: usize| {
            at_open_with(split, &path, Some(rows), 4096, 1, || Ok(u64::MAX))
                .expect("the rows hold")
                .fits
                .held_bytes
        };
        let free = held(1_000) - 1;
        let refused = at_open_with(split, &path, Some(1_000), 4096, 1, || Ok(free))
            .expect_err("a count the free bytes cannot hold");
        assert_eq!(refused.code, Code::NoFit, "{refused}");
        assert_eq!(refused.code.status(), 80);
        assert_eq!(refused.next, [["--ctx", "999"]]);
        // The refusal says the bytes the plan took, the room it had and the count that holds.
        let short = refused.short.expect("a lack of room says its bytes");
        assert_eq!(
            (short.need, short.room, short.ctx_fits),
            (held(1_000), free, Some(999))
        );

        let unread = at_open_with(split, &path, None, 4096, 1, || Err("no census".to_owned()))
            .expect_err("no free bytes");
        assert_eq!(unread.code, Code::Refused);
        assert!(
            unread
                .message
                .contains("the device's free bytes could not be read: no census"),
            "{unread}"
        );
        fs::remove_dir_all(dir).expect("cleaned");
    }

    /// The slots' parked states take their room before the prompt cache's rule reads what is left:
    /// one slot takes none; N slots take N states of the sequence's bytes, a draft's side and the
    /// slack each (a turn parks the state it leaves before it takes the next one's out, so every
    /// slot's state is in the table at once); the cache's default budget then reads the room less
    /// that, so the two never count the same bytes. Mutants: the budget N - 1 states; the side or
    /// the slack left out; the room handed on whole.
    #[test]
    fn the_parked_states_take_their_room_before_the_prompt_cache() {
        const GIB: u64 = 1 << 30;
        let one = parked(10 * GIB, 2 * GIB, 0, 1).expect("one slot");
        assert_eq!((one.slots, one.budget, one.left), (1, 0, 10 * GIB));
        let two = parked(10 * GIB, 2 * GIB, 0, 2).expect("two slots");
        assert_eq!(two.per_slot, 2 * GIB + PARK_SLACK);
        assert_eq!(two.budget, 2 * two.per_slot);
        assert_eq!(two.left, 10 * GIB - two.budget);
        let drafted = parked(10 * GIB, 2 * GIB, 64 << 20, 2).expect("two slots");
        assert_eq!(drafted.per_slot, 2 * GIB + (64 << 20) + PARK_SLACK);
        // The cache's rule reads what the states left: the states and half of the cache's room
        // are no more than the room.
        let cache = |left| crate::agent::cacheram::budget(128 * GIB, left, 8 * GIB).bytes;
        assert!(cache(two.left) < cache(10 * GIB));
        assert!(two.budget + 2 * cache(two.left) <= 10 * GIB);
        // The room that holds exactly N states holds them; a byte less names the most that fit.
        let exact = 3 * (2 * GIB + PARK_SLACK);
        assert_eq!(parked(exact, 2 * GIB, 0, 3).expect("exactly").left, 0);
        let short = parked(exact - 1, 2 * GIB, 0, 3).unwrap_err();
        assert_eq!((short.slots, short.largest, short.left), (3, 2, exact - 1));
        assert_eq!(short.need(), exact);
        // Not even two fit: one always does.
        assert_eq!(parked(GIB, 2 * GIB, 0, 2).unwrap_err().largest, 1);
        assert_eq!(parked(0, 2 * GIB, 0, 2).unwrap_err().largest, 1);
    }

    /// A start's refusal of slots the room cannot hold is `no-fit`, naming the flag, the states'
    /// bytes against the room, the most slots that fit and the cache rows; a room that holds them
    /// hands on what is left. Mutants: the class `refused`; the largest left out.
    #[test]
    fn slots_the_room_cannot_hold_are_refused_by_name_with_the_most_that_fit() {
        let judged = |slots, free, held_bytes, seq_bytes| Judged {
            fits: Fits {
                ctx: 32768,
                held_bytes,
                seq_bytes,
                unasked: None,
            },
            free,
            slots,
        };
        let seven = judged(7, 10_000_000_000, 4_000_000_000, 1_000_000_000);
        let e = seven.parked(0).unwrap_err();
        assert_eq!(e.code, Code::NoFit);
        for words in [
            "--parallel 7",
            "7 states of up to 1001048576 bytes at --ctx 32768",
            "the room the load leaves is 6000000000 bytes",
            "at most --parallel 5 fits",
        ] {
            assert!(e.message.contains(words), "{words}: {}", e.message);
        }
        let five = judged(5, 10_000_000_000, 4_000_000_000, 1_000_000_000);
        let ok = five.parked(0).expect("five fit");
        assert_eq!(ok.left, 6_000_000_000 - 5 * 1_001_048_576);
        assert!(ok.line().contains("slots 5, in turns"), "{}", ok.line());
        assert!(
            ok.line()
                .contains(&format!("park budget {} bytes", ok.budget)),
            "{}",
            ok.line()
        );
        // A draft's side counts: the same five slots with 250 MB of side a state do not.
        assert!(five.parked(250_000_000).is_err());
        // One slot is never refused, whatever the room.
        assert_eq!(
            judged(1, 0, 4_000_000_000, 1 << 40)
                .parked(0)
                .expect("one")
                .budget,
            0
        );
    }

    /// `--parallel N` of a family whose session keeps no byte form of its sequence is refused by
    /// name in the usage class, naming the flag, the family and the file: the slots park their
    /// sequences as that form. One slot, or a family that keeps one, is refused nothing. Every row
    /// of [`crate::arch`] keeps one today, so the test hands it a [`crate::arch::Takes`] of its
    /// own. Mutants: `takes.cache` read the wrong way; the count compared with `>= 1`; the guard
    /// dropped.
    #[test]
    fn slots_of_a_family_with_no_byte_form_of_its_sequence_are_refused_by_name() {
        let no_form = crate::arch::Takes {
            cache: false,
            ..crate::arch::DEFAULT
        };
        let path = Path::new("/models/fake.gguf");
        let wants = |parallel| Wants {
            parallel,
            ..Wants::default()
        };
        let refused = refuse_slots(path, "fake", no_form, &wants(Some(2))).unwrap_err();
        assert_eq!(refused.code(), Code::Usage, "{refused}");
        for words in [
            "/models/fake.gguf",
            "--parallel 2",
            "a fake file serves one slot",
            "byte form",
        ] {
            assert!(refused.to_string().contains(words), "{words}: {refused}");
        }
        assert_eq!(
            refuse_turns("fake", no_form, 3).unwrap_err(),
            "--parallel 3: a fake file serves one slot on Metal: the slots take the session in \
             turns, parking each slot's sequence as its byte form, which its session has none of"
        );
        for one in [None, Some(1)] {
            assert!(
                refuse_slots(path, "fake", no_form, &wants(one)).is_ok(),
                "{one:?}"
            );
        }
        assert!(refuse_turns("fake", no_form, 1).is_ok());
        assert!(refuse_turns("fake", crate::arch::DEFAULT, 8).is_ok());
        assert!(
            crate::arch::FAMILIES.iter().all(|f| f.cache),
            "every row keeps a byte form: the refusal is held on a family of the test's own"
        );
    }

    /// What `--parallel 2` asks of a synthetic file at `rows` cache rows: the session's bytes and
    /// the two parked states', the figure the cut and the refusal hold to `free`.
    fn need_of(at: &Fits, slots: u64) -> u64 {
        at.held_bytes + slots * (at.seq_bytes + PARK_SLACK)
    }

    /// With no `--ctx`, `--parallel N` cuts the rows until the load and the N parked states fit:
    /// the start is not refused at the default for lack of the states' room, it opens at the
    /// largest rows whose session and states fit, one more row does not, and the cache the plan of
    /// one slot would take (the rows that fill the room) is more. The parked states fit the rows
    /// the cut left. Mutant: the cut left to the load's room alone (the unasked rule of one slot).
    #[test]
    fn slots_with_no_ctx_cut_the_rows_until_the_load_and_the_states_fit() {
        let dir = scratch("slots-cut");
        let (path, _) = synthetic(&dir);
        let at = |ctx: Option<usize>, parallel: Option<usize>, free: u64| {
            of_path(
                &path,
                &Wants {
                    ctx,
                    parallel,
                    ..Wants::default()
                },
                4096,
                free,
            )
        };
        let rows = 48;
        let (a, b) = (
            at(Some(rows), None, u64::MAX).expect("rows hold"),
            at(Some(rows + 1), None, u64::MAX).expect("one more holds"),
        );
        let per_row = (b.held_bytes - a.held_bytes) + 2 * (b.seq_bytes - a.seq_bytes);
        assert!(
            per_row >= 4,
            "a row costs bytes in the load and in each state: {per_row}"
        );
        // The room the cut fills to within a fraction of a row.
        let free = need_of(&a, 2) + per_row / 4;
        let cut = at(None, Some(2), free)
            .expect("no --ctx: the rows are cut until the load and the two states fit");
        assert_eq!(cut.ctx, rows, "the largest rows that hold both");
        assert!(
            need_of(&cut, 2) <= free,
            "the states fit what the load left"
        );
        assert!(need_of(&b, 2) > free, "one more row would not");
        assert!(
            parked(free - cut.held_bytes, cut.seq_bytes, 0, 2).is_ok(),
            "the states' own rule agrees"
        );
        let unasked = cut.unasked.expect("the cut is named");
        assert_eq!((unasked.ctx, unasked.default), (rows, 4096));
        // One slot, or the flag unset or 1, takes the room the load alone leaves: the rows that
        // fill it, which is past the cut.
        for one in [None, Some(1)] {
            let alone = at(None, one, free).expect("one slot");
            assert!(alone.ctx > cut.ctx, "{one:?}: {} rows", alone.ctx);
        }
        fs::remove_dir_all(dir).expect("cleaned");
    }

    /// With an asked `--ctx` the slots are refused by name: `no-fit`, naming the flag, the most
    /// slots that fit at that count and the most rows that hold N, `--ctx R` offered. That count
    /// starts and one more row is refused; where no count of rows holds N the refusal offers none
    /// and says so. Mutant: the offer left out, or the largest rows searched over the load alone.
    #[test]
    fn slots_with_an_asked_ctx_that_cannot_hold_them_are_refused_with_the_rows_that_do() {
        let dir = scratch("slots-asked");
        let (path, _) = synthetic(&dir);
        let at = |ctx: Option<usize>, parallel: usize, free: u64| {
            of_path(
                &path,
                &Wants {
                    ctx,
                    parallel: Some(parallel),
                    ..Wants::default()
                },
                4096,
                free,
            )
        };
        let rows = 48;
        let (a, b) = (
            at(Some(rows), 1, u64::MAX).expect("rows hold"),
            at(Some(rows + 1), 1, u64::MAX).expect("one more holds"),
        );
        let per_row = (b.held_bytes - a.held_bytes) + 2 * (b.seq_bytes - a.seq_bytes);
        let free = need_of(&a, 2) + per_row / 4;
        // Rows the load holds and the states do not: the slots are refused, by name.
        let load_holds = at(Some(100), 1, free).expect("the load alone holds 100 rows");
        assert_eq!(load_holds.ctx, 100);
        let refused = at(Some(100), 2, free).expect_err("100 rows with two states");
        assert_eq!(refused.code(), Code::NoFit, "{refused}");
        assert_eq!(refused.ctx_offer(), Some(rows), "{refused}");
        assert_eq!(refused.refusal().next, [["--ctx", "48"]]);
        for words in [
            "--parallel 2",
            "at most --parallel",
            "--ctx 48 holds 2 slots",
        ] {
            assert!(refused.to_string().contains(words), "{words}: {refused}");
        }
        // Rows the load itself does not hold offer the rows that hold both, not the load's.
        let past = at(Some(4096), 2, free).expect_err("4096 rows past the load");
        assert_eq!(
            (past.code(), past.ctx_offer()),
            (Code::NoFit, Some(rows)),
            "{past}"
        );
        assert_eq!(past.refusal().next, [["--ctx", "48"]]);
        assert_eq!(at(Some(rows), 2, free).expect("the offer starts").ctx, rows);
        assert!(
            at(Some(rows + 1), 2, free).is_err(),
            "one more row does not"
        );
        // A room whose load fits at the rows asked and whose states do not at any: no offer.
        let none = at(Some(rows), 1_000_000, free).expect_err("a million states");
        assert_eq!(none.code(), Code::NoFit, "{none}");
        assert_eq!(none.ctx_offer(), None, "{none}");
        assert_eq!(none.refusal().next, [] as [[&str; 2]; 0]);
        assert!(
            none.to_string().contains("no --ctx holds 1000000 slots"),
            "{none}"
        );
        // A load that does not fit the rows asked offers the rows that hold the load and the
        // states, not the load's alone: a room that holds the load at 48 rows and no state's
        // slack offers 48 for one slot and none for two.
        let tight = a.held_bytes + (b.held_bytes - a.held_bytes) / 4;
        let one = at(Some(4096), 1, tight).expect_err("a load past the room");
        assert_eq!(
            (one.code(), one.ctx_offer()),
            (Code::NoFit, Some(rows)),
            "{one}"
        );
        let two = at(Some(4096), 2, tight).expect_err("a load past the room");
        assert_eq!((two.code(), two.ctx_offer()), (Code::NoFit, None), "{two}");
        fs::remove_dir_all(dir).expect("cleaned");
    }

    /// The start's open reads the same cut as the plan: a start of `--parallel N` with no `--ctx`
    /// is judged at the rows the plan's check cut to, its parked states fit what the load left
    /// (`Judged::parked` is no refusal at the cut), the note names the cut and the slots, and the
    /// census is read once; an asked count the states do not fit is refused with the rows that
    /// hold them, as the plan refuses it. Mutant: `at_open_with` cutting for the load alone.
    #[test]
    fn a_start_of_slots_is_judged_at_the_rows_the_plan_cut() {
        let dir = scratch("slots-open");
        let (path, header) = synthetic(&dir);
        let split = header.split();
        let held = |rows: usize| {
            of_path(
                &path,
                &Wants {
                    ctx: Some(rows),
                    ..Wants::default()
                },
                4096,
                u64::MAX,
            )
            .expect("the rows hold")
        };
        let rows = 48;
        let (a, b) = (held(rows), held(rows + 1));
        let per_row = (b.held_bytes - a.held_bytes) + 2 * (b.seq_bytes - a.seq_bytes);
        let free = need_of(&a, 2) + per_row / 4;
        let mut reads = 0;
        let judged = at_open_with(split, &path, None, 4096, 2, || {
            reads += 1;
            Ok(free)
        })
        .expect("a start of two slots with no --ctx");
        assert_eq!(reads, 1);
        let planned = of_path(
            &path,
            &Wants {
                parallel: Some(2),
                ..Wants::default()
            },
            4096,
            free,
        )
        .expect("the plan's check of the same start");
        assert_eq!(
            judged.ctx(),
            planned.ctx,
            "the plan and the open agree on the rows"
        );
        assert_eq!(judged.ctx(), rows);
        let states = judged
            .parked(0)
            .expect("the states fit what the load left at the cut");
        assert_eq!(states.slots, 2);
        // An asked count the states do not fit is refused at the open as the plan refuses it:
        // `no-fit`, with the rows that hold the slots offered and their bytes said.
        let refused = at_open_with(split, &path, Some(100), 4096, 2, || Ok(free))
            .expect_err("100 rows with two states");
        assert_eq!(refused.code, Code::NoFit, "{refused}");
        assert_eq!(refused.next, [["--ctx", "48"]]);
        let short = refused.short.expect("a lack of room says its bytes");
        assert_eq!((short.room, short.ctx_fits), (free, Some(48)));
        let note = judged.note().expect("the cut is named");
        for words in [
            "--ctx unset",
            &format!("a cache of {rows} rows"),
            "2 slots",
            &free.to_string(),
        ] {
            assert!(note.contains(words), "{words}: {note}");
        }
        fs::remove_dir_all(dir).expect("cleaned");
    }

    /// The most rows that hold, searched below the count asked: monotone holds find the edge, no
    /// row holding is `None`, and the count asked is never offered back.
    #[test]
    fn the_largest_count_of_rows_that_holds_is_found_below_the_asked() {
        for edge in [1usize, 2, 777, 4095] {
            assert_eq!(
                largest_below(4096, |rows| rows <= edge),
                Some(edge),
                "{edge}"
            );
        }
        assert_eq!(largest_below(4096, |_| false), None);
        assert_eq!(largest_below(4096, |_| true), Some(4095));
        assert_eq!(largest_below(1, |_| true), None);
    }

    /// What the room leaves after the load is the judged figure less the plan's ask, and 0 where
    /// the ask passes it. Mutants: the ask left out of the subtraction; the subtraction not
    /// saturating.
    #[test]
    fn the_room_left_after_the_load_is_the_judged_free_less_the_ask() {
        let judged = |free, held_bytes| Judged {
            fits: Fits {
                ctx: 4096,
                held_bytes,
                seq_bytes: 0,
                unasked: None,
            },
            free,
            slots: 1,
        };
        assert_eq!(judged(10_000, 3_000).left_after_load(), 7_000);
        assert_eq!(judged(10_000, 10_000).left_after_load(), 0);
        assert_eq!(judged(10_000, 12_000).left_after_load(), 0);
    }
}
