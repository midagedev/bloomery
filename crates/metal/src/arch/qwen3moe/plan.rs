//! `generate_metal --plan` for a qwen35moe file: what it asks of this Mac,
//! read from its header and tensor table alone.
//!
//! The frame — the header read (whole file or header alone), the device's and
//! the host's room, the byte lines, the render and its exit codes — is the
//! crate's own [`crate::plan`], generic over the family's verdict; this
//! module states the qwen3moe family's ([`Verdict` for `Outcome`]: the arch
//! line from the description the check read, the refusals, the checked
//! file's bytes), the cache rows of an open that asked for none, which
//! the family's room rule cuts, and what a start's fit check asks of the file
//! ([`fit_at`]).

use std::path::Path;

use gguf::Split;

use super::check::{Bytes, Outcome, check};
use super::session::{CHECKPOINT_EVERY, SessionError};
use crate::session::room;

pub use crate::plan::*;

/// The cache rows of an open of `model` that asked for none, at `free` bytes of the device's room
/// (`None` when the census could not be read: the default stands): the smaller of `cap` and the
/// file's `context_length`, cut to the largest cache whose session fits `free` when that default's
/// does not ([`super::check::unasked_ctx`]). A file with no `context_length` count is refused by
/// name. The caller reads the census once and holds everything it judges to that figure.
pub fn unasked_ctx_at(
    split: &Split,
    cap: usize,
    model: &Path,
    free: Option<u64>,
) -> Result<Unasked, String> {
    let default = cap.min(trained_ctx(split, model)?);
    let ctx = free.map_or(default, |free| {
        super::check::unasked_ctx(split, default, free)
    });
    Ok(Unasked { ctx, default, free })
}

/// What the file `split` asks of the device, read from its header and tensor table alone: the
/// family's check at `asked` cache rows (unasked: the rows an open takes by default, at most `cap`,
/// cut to `free`), then the open's room rule at `free` bytes. `model` names the file in a refusal.
///
/// # Errors
/// [`Unfit`], in the class a start ends in: the shape, the rows past the file's training, or the
/// room.
pub fn fit_at(
    split: &Split,
    model: &Path,
    asked: Option<usize>,
    cap: usize,
    free: u64,
) -> Result<Fits, Unfit> {
    let train = trained_ctx(split, model).map_err(Unfit::Unsupported)?;
    let (ctx, unasked) = match asked {
        Some(ctx) if ctx > train => return Err(past_limit(model, ctx, train)),
        Some(ctx) => (ctx, None),
        None => {
            let unasked =
                unasked_ctx_at(split, cap, model, Some(free)).map_err(Unfit::Unsupported)?;
            (unasked.ctx, Some(unasked))
        }
    };
    let outcome = check(split, ctx);
    let Some(checked) = outcome.checked else {
        let first = outcome.items.first().map_or_else(
            || "the file was refused with no item named".to_owned(),
            |item| item.error.to_string(),
        );
        return Err(Unfit::Unsupported(format!("{}: {first}", model.display())));
    };
    let bytes = checked
        .bytes()
        .map_err(|e| Unfit::Unsupported(format!("{}: {e}", model.display())))?;
    let held_bytes = bytes.held().requested;
    match room::room(split, &checked, CHECKPOINT_EVERY, free) {
        Ok(()) => Ok(Fits {
            ctx,
            held_bytes,
            seq_bytes: bytes.sequence(),
            unasked,
        }),
        Err(e) => Err(Unfit::NoFit {
            message: format!("{}: {e}", model.display()),
            need: Some(held_bytes),
            largest_ctx: room::largest_ctx_of(split, ctx, CHECKPOINT_EVERY, free),
        }),
    }
}

/// The qwen3moe family's plan verdict: the arch line from the description
/// the check read, its refusals, and the checked file's bytes.
impl crate::plan::Verdict for Outcome {
    type Error = SessionError;

    fn spec_line(&self) -> Option<String> {
        let trust = self.trust_tier();
        self.spec.as_ref().map(|s| {
            format!(
                "arch={} trust={} layers={} (delta {}, conv {}, attention {}) hidden={} vocab={} \
                 experts={} picks={} trained_ctx={}",
                s.arch,
                trust.as_str(),
                s.layers,
                s.delta,
                s.conv,
                s.attention,
                s.hidden,
                s.vocab,
                s.experts,
                s.picks,
                s.ctx_train
            )
        })
    }

    fn items(&self) -> &[crate::plan::Item<SessionError>] {
        &self.items
    }

    fn checked_bytes(&self) -> Option<Result<Bytes, String>> {
        self.checked
            .as_ref()
            .map(|checked| checked.bytes().map_err(|e| e.to_string()))
    }
}
