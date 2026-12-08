//! `generate_metal --plan` for an Inkling 2 file: what it asks of this Mac,
//! read from its header and tensor table alone. The frame (the header read,
//! the device's and the host's room, the render and its exit codes) is the
//! crate's own [`crate::plan`]; this module states the family's verdict, the
//! cache rows of an open that asked for none and what a start's fit check
//! asks of the file ([`fit_at`]).

use std::path::Path;

use gguf::Split;

use super::check::{Checked, Outcome, Refusal, check, check_room};
use super::session::CHECKPOINT_EVERY;
use crate::plan::{
    Fits, Header, HostMemory, Item, Printed, Unasked, Unfit, Verdict, device_room, past_limit,
    render, trained_ctx,
};
use crate::session::room::{self, Bytes, SessionBytes};

impl Verdict for Outcome {
    type Error = Refusal;

    fn spec_line(&self) -> Option<String> {
        self.spec_line.clone()
    }

    fn items(&self) -> &[Item<Refusal>] {
        &self.items
    }

    fn checked_bytes(&self) -> Option<Result<Bytes, String>> {
        self.checked
            .as_ref()
            .map(|c| c.bytes_at(CHECKPOINT_EVERY).map_err(|e| e.to_string()))
    }
}

/// An Inkling 2 file as the room rule reads it.
pub struct File<'a>(pub &'a Split);

impl SessionBytes for File<'_> {
    type Checked = Checked;
    type Error = Refusal;

    fn check_at(&self, rows: usize) -> Option<Checked> {
        check(self.0, rows).checked
    }

    fn bytes_at(checked: &Checked, every: u32) -> Result<Bytes, Refusal> {
        checked.bytes_at(every)
    }

    fn ctx(checked: &Checked) -> usize {
        checked.ctx
    }

    fn refuse_room(detail: String) -> Refusal {
        Refusal(detail)
    }
}

/// The cache rows of an open that asked for none, at `free` bytes of the device's room (`None`
/// when the census could not be read: the default stands): the smaller of `cap` and the file's
/// `context_length`, cut to the largest cache whose session fits `free`. A file with no
/// `context_length` count is refused by name. The caller reads the census once and holds
/// everything it judges to that figure.
///
/// # Errors
/// The missing count, by its key.
pub fn unasked_ctx_at(
    split: &Split,
    cap: usize,
    model: &Path,
    free: Option<u64>,
) -> Result<Unasked, String> {
    let default = cap.min(trained_ctx(split, model)?);
    let ctx = free.map_or(default, |free| {
        crate::session::room::unasked_ctx(&File(split), default, CHECKPOINT_EVERY, free)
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
    let checked = check(split, ctx)
        .checked_or_first()
        .map_err(|e| Unfit::Unsupported(format!("{}: {e}", model.display())))?;
    let bytes = checked
        .bytes_at(CHECKPOINT_EVERY)
        .map_err(|e| Unfit::Unsupported(format!("{}: {e}", model.display())))?;
    let held_bytes = bytes.held().requested;
    match room::room(&File(split), &checked, CHECKPOINT_EVERY, free) {
        Ok(()) => Ok(Fits {
            ctx,
            held_bytes,
            seq_bytes: bytes.sequence(),
            unasked,
        }),
        Err(e) => Err(Unfit::NoFit {
            message: format!("{}: {e}", model.display()),
            need: Some(held_bytes),
            largest_ctx: room::largest_ctx_of(&File(split), ctx, CHECKPOINT_EVERY, free),
        }),
    }
}

/// The plan of `model`, whose header `header` holds, at `ctx` rows (`None`:
/// the unasked default under `cap`): its lines and its exit code.
///
/// # Errors
/// A file with no `context_length`.
pub fn plan_of(
    model: &Path,
    header: &Header,
    ctx: Option<usize>,
    cap: usize,
) -> Result<Printed, String> {
    let device = device_room();
    let free = device.as_ref().map(|d| d.free).map_err(Clone::clone);
    let (ctx, unasked) = match ctx {
        Some(c) => (c, None),
        None => {
            let unasked = unasked_ctx_at(header.split(), cap, model, free.as_ref().ok().copied())?;
            (unasked.ctx, Some(unasked))
        }
    };
    let outcome = check_room(header.split(), ctx, free);
    let mut printed = render(
        model,
        header.data,
        ctx,
        &outcome,
        &device,
        &HostMemory::probe(),
    );
    printed.note_cut(unasked);
    Ok(printed)
}
