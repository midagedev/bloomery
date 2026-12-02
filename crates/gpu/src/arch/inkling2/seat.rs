//! Inkling 2's body behind the traits the common seats drive a draft through: [`Rollback`], which
//! takes back the positions its conv ring and window rings still hold or a checkpoint stands at, and
//! [`Marked`], which takes the checkpoints a prompt call's marks name, and [`Slots`], which the
//! serve seats' draft owners ask of every body they serve — this one holds a single sequence, so
//! a second is refused by name.

use super::body::Body;
use crate::Gpu;
use crate::GpuError;
use crate::checkpoint::Marked;
use crate::model::{Rollback, Slots};
use runtime::seqstate::Take;

const SLOTS: &str = "inkling2::Body::slots";

impl Rollback for Body {
    /// Back to `pos`, no device work down to [`Body::rollback_floor`]: every store is positional
    /// (a visit's K and V by position, its conv ring by `position mod rows`, the rest per token),
    /// and the next step or pass writes a position's rows before any launch reads them. The depth
    /// is measured from the written end: the conv ring holds [`Body::rollback_reach`] positions
    /// below it ([`runtime::stores::PASS_ROWS`], or the verify window a wider load's ring was
    /// built for), and the written end stays, so a second rollback is as deep as the first and
    /// the span between. Below it a checkpoint at `pos` puts the conv rings back at the next
    /// device call ([`Body::cut_to`]); any other position is refused by name.
    fn rollback(&mut self, pos: u32) -> Result<(), GpuError> {
        self.cut_to(pos)
    }
}

impl Marked for Body {
    fn marks(&self, from: u32, to: u32) -> Vec<u32> {
        self.ckpt.marks(from, to)
    }

    fn call(&mut self, from: u32) {
        self.ckpt.call(from);
    }

    fn checkpoint(&mut self, gpu: &Gpu, pos: u32) -> Result<Take, GpuError> {
        Body::checkpoint(self, gpu, pos)
    }
}

/// The body holds one sequence: its visits' stores are one context's. The serve seats' draft
/// owners ([`Slots`]) select and count slots of every body; here slot 0 is the only one, so a
/// select of it is a no-op and a second resident sequence is refused by name.
impl Slots for Body {
    type Seq = ();

    /// Refused by name: a second resident sequence is never made. The seat refuses `--parallel`
    /// above one before any plan.
    fn new_seq(&mut self, _gpu: &Gpu) -> Result<(), GpuError> {
        Err(GpuError::shape(
            SLOTS,
            "the inkling2 body holds one sequence: no second resident sequence is made",
        ))
    }

    /// Refused by name: no sequence is ever parked ([`Slots::new_seq`]), so there is nothing to
    /// exchange.
    fn swap_seq(&mut self, _gpu: &Gpu, _seq: &mut ()) -> Result<(), GpuError> {
        Err(GpuError::shape(
            SLOTS,
            "the inkling2 body holds one sequence: nothing to exchange",
        ))
    }

    /// The one sequence's stores.
    fn seq_bytes(&self) -> usize {
        self.store_bytes()
    }
}
