//! The Inkling 2 session: [`Body`] behind the session's traits — its prompt as the rows passes
//! ([`GpuModel::prompt_pass`]: the stores left where the ids' steps leave them, the head's argmax
//! after the last row the call's; a load with no pass steps its ids) and the call's checkpoints,
//! and its keep rule ([`Body::kept`]). The whole-card body opens by its own constructor
//! ([`GpuModel::open`]), so the session plans nothing. The body lives in the gpu crate's own
//! inkling2 arch, so it needs no feature.
//!
//! Every store is positional except the visits' conv rings, so a cut keeps `n` from the body's
//! floor up ([`Body::rollback_floor`]), the empty model, or a checkpoint: each prompt call takes
//! one at its end ([`prompt_marked`]), and the server's marks (where a user message opens) cut a
//! call so a mark is one, which a request that shares the conversation up to it restarts from. A
//! checkpoint holds the conv rings and, of each windowed visit's K/V ring (1,536 rows over a
//! 1,024-key window), the rows of the 1,023 keys a pass at the point reads
//! (`Body::checkpoint`), so it serves however far the written end moved past it: a turn that
//! generated thousands of ids leaves the conversation's mark as good as it was.
//!
//! A block draft reads the rows entering the visits its file names and the final normed row
//! ([`Tapped`], [`TappedPrompt`]): the seat attaches the body's draft taps at the open, before
//! the first capture, and the session hands the walks' rows back.

use bloomery_gpu::arch::inkling2::Body;
use bloomery_gpu::checkpoint::prompt_marked;
use bloomery_gpu::{GpuError, GpuModel};

use super::cut_checkpointed;
use crate::{Keep, Prompt, Session, SessionError};
use runtime::seqstate::Kept;
use runtime::{TapSink, Tapped, TappedPrompt};

const WHAT: &str = "inkling2 session";

impl Prompt for Body {
    /// The ids as passes of rows ([`GpuModel::prompt_pass`]), one readback after the last, and
    /// the call's checkpoints ([`prompt_marked`]); a load with no pass (a placed one the card had
    /// no room for the pass's buffers beside) steps the ids one at a time.
    fn prompt(m: &mut GpuModel<Body>, ids: &[u32]) -> Result<u32, GpuError> {
        prompt_marked(m, ids, |m, seg| {
            if m.body(WHAT)?.pass_rows() == 0 {
                return m.step(seg);
            }
            m.prompt_pass(seg)
        })
    }
}

impl Keep for Body {
    /// [`Body::kept`]: every position from the floor up, the empty model, or the nearest
    /// checkpoint at or below `n`.
    fn keepable(m: &GpuModel<Body>, n: u32) -> u32 {
        <Body as Keep>::kept(m, n).at
    }

    /// [`Body::kept`].
    fn kept(m: &GpuModel<Body>, n: u32) -> Kept {
        m.body(WHAT)
            .map_or_else(|_| Kept::rule(n, m.pos(), 0), |b| b.kept(n, m.pos()))
    }

    /// [`Body::past`].
    fn past(m: &GpuModel<Body>, n: u32) -> Option<u32> {
        m.body(WHAT).ok()?.past(n, m.pos())
    }

    /// [`cut_checkpointed`]: back to empty at 0 — a reset; else the model's rollback, which the
    /// body takes by position or from a checkpoint and refuses by name elsewhere.
    fn cut(m: &mut GpuModel<Body>, n: u32) -> Result<(), GpuError> {
        cut_checkpointed(m, n)
    }
}

impl Tapped for Session<Body> {
    /// The tapped visits ([`TappedPrompt::set_taps`]) times the stream's width; 0 with no taps
    /// set.
    fn tap_width(&self) -> usize {
        self.model().draft_tap_width().unwrap_or(0)
    }

    /// The last walk's first `rows` positions' rows entering the tapped visits, then the final
    /// normed row, in the order the taps were named: a verify's rows, a prompt pass's, a step's
    /// one. Blocking. Refused by name for more rows than the last walk laid in.
    fn taps(&mut self, rows: usize) -> Result<&[f32], SessionError> {
        self.tapped = self.model_mut().draft_taps_rows(rows)?;
        Ok(&self.tapped)
    }
}

impl TappedPrompt for Session<Body> {
    /// The taps are attached at the open for the draft's visits (`set_draft_taps`), before the
    /// target's first capture, since setting them drops the captures; a different set is refused
    /// by name.
    fn set_taps(&mut self, visits: &[usize]) -> Result<(), SessionError> {
        match self.model().draft_layers()? {
            Some(held) if held == visits => Ok(()),
            Some(held) => Err(SessionError::Refused(format!(
                "{WHAT}: the draft's taps read the visits {held:?}, not {visits:?}"
            ))),
            None => Err(SessionError::Refused(format!(
                "{WHAT}: no draft taps: the open attaches them before the target's first capture"
            ))),
        }
    }

    /// [`Target::prompt`](runtime::Target::prompt)'s passes with the tapped rows of each pass's
    /// last `window` positions handed to `sink` (the first position they hold, then one row a
    /// position) as the pass ends: the stores and the argmax are the plain call's, bit for bit,
    /// and so are its checkpoints. The body spaces no inner mark, so the call is one segment and
    /// `window` counts from its end.
    fn prompt_tapped(
        &mut self,
        ids: &[u32],
        window: usize,
        sink: TapSink<'_, SessionError>,
    ) -> Result<u32, SessionError> {
        self.idle("prompt_tapped")?;
        let _busy = self.model.prompt_busy();
        let mut refused = None;
        let ran = prompt_marked(&mut self.model, ids, |m, seg| {
            m.prompt_pass_tapped(seg, window, &mut |first, rows| {
                sink(first, rows).map_err(|e| {
                    refused = Some(e);
                    GpuError::State {
                        what: WHAT,
                        missing: "a tap sink that takes the rows (its error follows)",
                    }
                })
            })
        });
        // The sink's own error first: the call's echo of it is a placeholder.
        if let Some(e) = refused {
            return Err(e);
        }
        Ok(ran?)
    }
}
