//! Whether a model file fits this Mac, read from its header alone: the family's check of the file's
//! shape and the open's room rule at the device's free bytes. The pick plans a cached row with it
//! (`fit: planned`), and a start by `-m` or `--hf` asks it before the load so that a file the
//! server cannot run, or cannot hold, ends in its class (`unsupported`, `no-fit`) and not in the
//! unnamed refusal.

use std::fmt;
use std::path::Path;

use gguf::Split;
use serve::exit::Code;

use super::refuse::Refusal;
use crate::arch::inkling2;
use crate::arch::qwen3moe::check;
use crate::arch::qwen3moe::plan::unasked_ctx_at;
use crate::arch::qwen3moe::session::CHECKPOINT_EVERY;
use crate::plan::open_plan_header;
use crate::session::room;

/// The cache rows an open takes by default, at most.
pub const CTX_DEFAULT: usize = 32768;

/// What a file asks of the Mac, when it fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fits {
    /// The cache rows the start serves.
    pub ctx: usize,
    /// The bytes the session asks of the driver at those rows, the copies it makes later among
    /// them.
    pub held_bytes: u64,
}

/// Why a file does not fit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unfit {
    /// The file's shape is one the server does not run, or its header cannot be read.
    Unsupported(String),
    /// The shape is served and the session asks more than the device's free bytes; `need` is
    /// what it asks, where the plan says.
    NoFit { message: String, need: Option<u64> },
}

impl Unfit {
    /// The class the start ends in.
    #[must_use]
    pub fn code(&self) -> Code {
        match self {
            Unfit::Unsupported(_) => Code::Unsupported,
            Unfit::NoFit { .. } => Code::NoFit,
        }
    }

    /// The bytes the plan asked, where it says.
    #[must_use]
    pub fn need(&self) -> Option<u64> {
        match self {
            Unfit::Unsupported(_) => None,
            Unfit::NoFit { need, .. } => *need,
        }
    }

    /// The refusal of a start.
    #[must_use]
    pub fn refusal(&self) -> Refusal {
        Refusal::new(self.code(), self.to_string())
    }
}

impl fmt::Display for Unfit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Unfit::Unsupported(message) | Unfit::NoFit { message, .. } => f.write_str(message),
        }
    }
}

/// The plan of the file whose header is `split`, at `asked` cache rows or, with none asked, the
/// rows an open takes by default (at most `cap`, cut to the room), against `free` bytes of the
/// device's room. `model` names the file in a refusal. `None` for a family that plans in its own
/// open (Inkling 2): the start goes on to the open, which refuses by name what it cannot hold.
pub fn of_split(
    split: &Split,
    model: &Path,
    asked: Option<usize>,
    cap: usize,
    free: u64,
) -> Result<Option<Fits>, Unfit> {
    if split.architecture() == Some(inkling2::ARCH) {
        return Ok(None);
    }
    let ctx = match asked {
        Some(ctx) => ctx,
        None => {
            unasked_ctx_at(split, cap, model, Some(free))
                .map_err(Unfit::Unsupported)?
                .ctx
        }
    };
    let outcome = check::check(split, ctx);
    let Some(checked) = outcome.checked else {
        let first = outcome.items.first().map_or_else(
            || {
                format!(
                    "{}: the file was refused with no item named",
                    model.display()
                )
            },
            |item| item.error.to_string(),
        );
        return Err(Unfit::Unsupported(format!("{}: {first}", model.display())));
    };
    let held_bytes = checked
        .bytes()
        .map_err(|e| Unfit::Unsupported(format!("{}: {e}", model.display())))?
        .held()
        .requested;
    match room::room(split, &checked, CHECKPOINT_EVERY, free) {
        Ok(()) => Ok(Some(Fits { ctx, held_bytes })),
        Err(e) => Err(Unfit::NoFit {
            message: format!("{}: {e}", model.display()),
            need: Some(held_bytes),
        }),
    }
}

/// [`of_split`] over the file at `path`: a GGUF's first shard or a checkpoint folder, read by its
/// header and tensor table alone. A file the reader refuses is `unsupported`.
pub fn of_path(
    path: &Path,
    asked: Option<usize>,
    cap: usize,
    free: u64,
) -> Result<Option<Fits>, Unfit> {
    let header = open_plan_header(path).map_err(|e| Unfit::Unsupported(e.to_string()))?;
    of_split(header.split(), path, asked, cap, free)
}

#[cfg(test)]
mod tests {
    use std::fs;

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
            let e = of_path(path, None, 4096, u64::MAX).unwrap_err();
            assert_eq!(e.code(), Code::Unsupported, "{e}");
            assert!(
                e.to_string().contains("junk") || e.to_string().contains("missing"),
                "{e}"
            );
            assert_eq!(e.need(), None);
        }
        fs::remove_dir_all(dir).expect("cleaned");
    }

    /// The two classes of a file that does not fit: its shape, which no room cures, and the room,
    /// which a smaller context or file does.
    #[test]
    fn an_unfit_file_is_unsupported_or_no_fit() {
        let shape = Unfit::Unsupported("a shape".to_owned());
        let room = Unfit::NoFit {
            message: "the load asks 9 bytes".to_owned(),
            need: Some(9),
        };
        assert_eq!((shape.code(), shape.need()), (Code::Unsupported, None));
        assert_eq!((room.code(), room.need()), (Code::NoFit, Some(9)));
        assert_eq!(room.refusal().message, "the load asks 9 bytes");
        assert_eq!(room.refusal().code, Code::NoFit);
    }
}
