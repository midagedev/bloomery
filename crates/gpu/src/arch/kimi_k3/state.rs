//! The state book of Kimi K3's step: what a decode leaves on the card for the next one.
//!
//! - A delta layer's recurrent store ([`KdaStore`]): one lane of the `[heads][head_dim][head_dim]`
//!   f32 state matrices, the conv ring of the last [`RING_ROWS`](crate::linear::RING_ROWS)
//!   positions' q·k·v inputs, and the lane's stamp, which the delta step checks against the
//!   position it stands at (a store a reset missed, or a step out of order, raises the fault word
//!   instead of reading another position's state). Every step runs in place on lane 0; the lane
//!   word ([`Lane`]) is one device word that never moves.
//! - A latent layer's cache: `[ctx][row]` f16, indexed by position and read only below the live
//!   count, in a room whose pages are backed as far as the sequence's positions reach
//!   ([`Body::fit_rooms`](super::Body)); a reset gives the pages back ([`crate::KvBackings`]'s rooms
//!   settle) and every row below the live count is written by its own step before any launch
//!   reads it. A K3.1 latent layer's index key rows (`[ctx][128]` f16, `body::index`) are the same
//!   on a load that selects: each row is written by its own step or pass row, and the score reads
//!   only below the live count.
//! - On a load that selects, the selection's count words (`body::index::Sel::words`): the live
//!   rows, the list's width and the list's live length, rewritten by every refresh.
//! - The position and the token ([`StepIn`]): the one refresh before each step. The embedding
//!   writes the row's position and live key count from them.
//!
//! [`KdaStore::clear`] puts a store back to a fresh one in place (a captured chain keeps its
//! addresses).

use crate::GpuError;
use cuda_core::{CudaStream, DeviceBuffer};

pub(super) use crate::linear::kda_book::{KdaStore, Lane};

/// The step's input, rewritten by every refresh: the token, the position, and the embedding's
/// outputs for the one row, its position and its live key count.
pub(super) struct StepIn {
    pub(super) ids: DeviceBuffer<u32>,
    pub(super) pos0: DeviceBuffer<u32>,
    pub(super) pos: DeviceBuffer<u32>,
    pub(super) n_keys: DeviceBuffer<u32>,
}

impl StepIn {
    pub(super) fn new(stream: &CudaStream) -> Result<StepIn, GpuError> {
        let one = || DeviceBuffer::<u32>::zeroed(stream, 1);
        Ok(StepIn {
            ids: one()?,
            pos0: one()?,
            pos: one()?,
            n_keys: one()?,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        [&self.ids, &self.pos0, &self.pos, &self.n_keys]
            .into_iter()
            .map(DeviceBuffer::num_bytes)
            .sum()
    }
}
