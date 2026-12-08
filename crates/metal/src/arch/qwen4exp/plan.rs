//! `generate_metal --plan` and fit check for Qwen4 (`qwen4exp`) on Metal.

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

/// A Qwen4 file as the room rule reads it.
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
