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
use crate::plan::open_plan_header;

pub use crate::plan::{Fits, Unfit};

/// The cache rows an open takes by default, at most.
pub const CTX_DEFAULT: usize = 32768;

/// What the flags of a start ask of the file it runs, the ones that can refuse it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wants {
    /// `--ctx`: the cache rows; none asks for the open's default.
    pub ctx: Option<usize>,
    /// `--draft`: the session verifies a drafted window.
    pub draft: bool,
    /// `BLOOMERY_METAL_MX8`, the value the process holds: the layout of an MXFP8 coda.
    pub mx8: Option<&'static str>,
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

/// What the file at `path` asks of the Mac under `wants` (its `ctx` unasked: the open's default
/// under `cap`), against `free` bytes of the device's room: a GGUF's first shard or a checkpoint
/// folder, read by its header and tensor table alone. A file the reader refuses is `unsupported`.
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
    if wants.draft && !takes.draft {
        return Err(Unfit::Usage(format!(
            "{}: a {named} file serves no draft (--draft, --mtp)",
            path.display()
        )));
    }
    if let Some(value) = wants.mx8
        && !takes.mx8
    {
        return Err(Unfit::Lever(format!(
            "{}: {}={value} picks the layout of an MXFP8 coda; a {named} file has none",
            path.display(),
            bloomery_levers::METAL_MX8
        )));
    }
    crate::arch::fit_at(split, path, wants.ctx, cap, free)
}

/// What an open is judged at: the file's fit and the device's free bytes it was judged at, the
/// figure the session's own room rule is held to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Judged {
    pub fits: Fits,
    pub free: u64,
}

impl Judged {
    /// The line naming the room's cut of an unset `--ctx`; none when the default stands or a
    /// count was asked.
    #[must_use]
    pub fn note(&self) -> Option<String> {
        self.fits.unasked.and_then(|unasked| unasked.note())
    }
}

/// The fit of the file `split` at the open, `asked` cache rows or the default under `cap`, at one
/// reading of the device's free bytes ([`at_open_with`] on the device's census). Every caller that
/// opens a session takes its rows from this: the cut of an unset count, the room rule and the
/// session's own check (`Session::open_model_as`'s `judged`) hold to the figure it returns.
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
    at_open_with(split, model, asked, cap, || {
        crate::plan::device_room().map(|d| d.free)
    })
}

/// [`at_open`] with the census as `read` gives it: read once, here.
///
/// # Errors
/// As [`at_open`].
pub fn at_open_with(
    split: &Split,
    model: &Path,
    asked: Option<usize>,
    cap: usize,
    read: impl FnOnce() -> Result<u64, String>,
) -> Result<Judged, Refusal> {
    let free = read().map_err(|e| {
        Refusal::new(
            Code::Refused,
            format!("the device's free bytes could not be read: {e}"),
        )
    })?;
    let fits = crate::arch::fit_at(split, model, asked, cap, free).map_err(|e| e.refusal())?;
    Ok(Judged { fits, free })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use gguf::write::{Layout as FileLayout, TensorDecl};

    use super::*;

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
    /// such coda a lever's; where the family takes the flag, the flag refuses nothing and the file's
    /// shape is judged. Mutant: `takes` swapped, or the gate dropped.
    #[test]
    fn a_flag_the_family_does_not_take_is_refused_in_its_class() {
        let dir = scratch("flags");
        let no_draft = crate::arch::FAMILIES[0].arch;
        let other = "unregistered";
        let draft = Wants {
            draft: true,
            ..Wants::default()
        };
        let mx8 = Wants {
            mx8: Some("rows"),
            ..Wants::default()
        };
        let a = bare_file(&dir, no_draft);
        let b = bare_file(&dir, other);
        let refused = of_path(&a, &draft, 4096, u64::MAX).unwrap_err();
        assert_eq!(refused.code(), Code::Usage, "{refused}");
        assert!(refused.to_string().contains("--draft"), "{refused}");
        let refused = of_path(&b, &mx8, 4096, u64::MAX).unwrap_err();
        assert_eq!(refused.code(), Code::Lever, "{refused}");
        assert!(
            refused.to_string().contains("BLOOMERY_METAL_MX8=rows"),
            "{refused}"
        );
        for (path, wants) in [(&a, &mx8), (&b, &draft), (&a, &Wants::default())] {
            let judged = of_path(path, wants, 4096, u64::MAX).unwrap_err();
            assert_eq!(judged.code(), Code::Unsupported, "{judged}");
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

    /// An open with no `--ctx` is cut, checked and handed on at one reading of the free bytes: the
    /// census is read once, the rows are the largest that fit that figure (the cut leaves less than
    /// a row's bytes of room), the figure is what the open's own room rule is given, and the line
    /// naming the cut states it. Mutant: the figure handed on one byte under the one the cut used.
    #[test]
    fn an_unasked_start_cuts_and_hands_on_the_one_reading() {
        let dir = scratch("one-reading");
        let (path, header) = synthetic(&dir);
        let split = header.split();
        let held = |rows: usize| {
            at_open_with(split, &path, Some(rows), 4096, || Ok(u64::MAX))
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
        let judged = at_open_with(split, &path, None, 4096, || {
            reads += 1;
            Ok(free)
        })
        .expect("the cut's own session fits the reading it was cut at");
        assert_eq!((reads, judged.free, judged.fits.ctx), (1, free, rows));
        assert_eq!(judged.fits.held_bytes, held(rows));
        assert!(judged.fits.held_bytes <= judged.free);
        assert!(judged.note().is_some_and(|n| n.contains(&free.to_string())));
        fs::remove_dir_all(dir).expect("cleaned");
    }

    /// A memory refusal at the open ends as the start's fit check ends the same refusal: `no-fit`
    /// (80) offering the most rows that hold, a count past the file's training `usage` (64)
    /// offering its limit, and a census that cannot be read the unnamed class, by name. The count
    /// offered starts and one more does not. Mutant: the refusal taken as its words alone
    /// (`Refusal::from`), which is the unnamed class with no `next`.
    #[test]
    fn a_memory_refusal_at_the_open_is_no_fit_offering_the_rows_that_hold() {
        let dir = scratch("open-class");
        let (path, header) = synthetic(&dir);
        let split = header.split();
        let held = |rows: usize| {
            at_open_with(split, &path, Some(rows), 4096, || Ok(u64::MAX))
                .expect("the rows hold")
                .fits
                .held_bytes
        };
        let free = held(1_000) - 1;
        let refused = at_open_with(split, &path, Some(1_000), 4096, || Ok(free))
            .expect_err("a count the free bytes cannot hold");
        assert_eq!(refused.code, Code::NoFit, "{refused}");
        assert_eq!(refused.code.status(), 80);
        assert_eq!(refused.next, [["--ctx", "999"]]);
        let offered = at_open_with(split, &path, Some(999), 4096, || Ok(free)).expect("it starts");
        assert_eq!(offered.fits.ctx, 999);
        assert!(at_open_with(split, &path, Some(1_000), 4096, || Ok(free)).is_err());

        let past = at_open_with(split, &path, Some(262_145), 4096, || Ok(u64::MAX))
            .expect_err("past the file's training");
        assert_eq!(
            (past.code, past.next),
            (
                Code::Usage,
                vec![vec!["--ctx".to_owned(), "262144".to_owned()]]
            )
        );

        let unread = at_open_with(split, &path, None, 4096, || Err("no census".to_owned()))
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
}
