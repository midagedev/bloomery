//! The prompt call's frame: one owner for the part of a family's batched prompt that is the same
//! in every family. A call of `ids` from the model's position is cut into units of up to the
//! load's rows, each unit at its position, the head on the last row of the last unit; the family
//! keeps only what its architecture forces, the launches of one unit.
//!
//! Two frames, by the fault-read mode the body runs ([`GpuModel::run_rows`]):
//! - [`Passes`]: one `run_rows` a unit, the last enqueueing the head, a fault any unit raised read
//!   behind the last head (the call-end read). A body with no stores that stand between calls
//!   (nemotron_h, nemotron_h_moe, musespark).
//! - [`PassCall`]: one `run_rows` for the whole call, its units inside, over stores that stand at
//!   one position between calls ([`CallStores`]: the waiting cut, the position check, the rooms'
//!   fit, the stores marked part-way while the units write them), and the call's host streaming
//!   around it ([`CallStream`]) (ernie55, hy4).

use cuda_core::CudaStream;

use crate::head::Head;
use crate::model::{ChainBody, GpuModel};
use crate::weights::Weights;
use crate::{Gpu, GpuError, launch_u32};

/// One unit of a prompt call: its ids, the position of its first, and whether it is the call's
/// last (the one that runs the head).
#[derive(Clone, Copy, Debug)]
pub struct Unit<'a> {
    /// The unit's ids.
    pub ids: &'a [u32],
    /// The position of the unit's first id.
    pub at: u32,
    /// Whether the unit holds the call's last id.
    pub last: bool,
}

/// The units of `ids` in runs of up to `rows`: each one's row offset into the call, its ids, and
/// whether it is the last. `rows` is not 0 (each frame refuses it first).
fn cuts(ids: &[u32], rows: usize) -> impl Iterator<Item = (usize, &[u32], bool)> {
    let n = ids.len().div_ceil(rows);
    ids.chunks(rows)
        .enumerate()
        .map(move |(i, chunk)| (i * rows, chunk, i + 1 == n))
}

/// A prompt call of eager passes ([`Passes::run`]), its refusals read before anything runs.
pub(crate) struct Passes<'a> {
    what: &'static str,
    ids: &'a [u32],
    rows: usize,
}

impl<'a> Passes<'a> {
    /// The call of `ids` from `model`'s position in passes of up to `rows` ids, on prompt buffers of
    /// `cap` rows. Refused by name: an empty `ids`, `rows` of 0 or past `cap`, a call whose last
    /// position the resident cache does not hold.
    pub(crate) fn new<B: ChainBody>(
        model: &GpuModel<B>,
        what: &'static str,
        ids: &'a [u32],
        (rows, cap): (usize, usize),
    ) -> Result<Self, GpuError> {
        if ids.is_empty() {
            return Err(GpuError::shape(what, "empty token slice"));
        }
        if rows == 0 || rows > cap {
            return Err(GpuError::shape(
                what,
                format!("passes of {rows} ids; the prompt buffers hold 1..={cap}"),
            ));
        }
        let pos0 = model.pos();
        model.check_pos(pos0 + launch_u32(what, "ids", ids.len())? - 1, what)?;
        Ok(Self { what, ids, rows })
    }

    /// Run the passes, each one [`GpuModel::run_rows`] whose `enqueue` launches its ids at its first
    /// position, the last one handed the head; the greedy id after the last. A fault any pass raised
    /// is read behind the last pass's head (the call-end read).
    pub(crate) fn run<B: ChainBody>(
        &self,
        model: &mut GpuModel<B>,
        mut enqueue: impl FnMut(
            &Gpu,
            &Weights,
            &mut B,
            (&[u32], u32),
            Option<&mut Head>,
        ) -> Result<(), GpuError>,
    ) -> Result<u32, GpuError> {
        let mut next = None;
        for (_, pass, last) in cuts(self.ids, self.rows) {
            next = model.run_rows(pass.len(), self.what, |gpu, w, body, head, pos| {
                enqueue(gpu, w, body, (pass, pos), last.then_some(head))?;
                Ok(last)
            })?;
        }
        next.ok_or(GpuError::state(
            self.what,
            "a token read after the last pass",
        ))
    }
}

/// A body whose stores stand at one position between prompt calls: the hooks [`PassCall::held`]
/// reads.
pub trait CallStores: ChainBody {
    /// The position the stores stand at: the next call's start, `u32::MAX` while a call writes
    /// them.
    fn held_mut(&mut self) -> &mut u32;

    /// The waiting cut carried out, nothing when none waits: the call's first device work.
    fn apply_cut(&mut self, stream: &CudaStream) -> Result<(), GpuError>;

    /// The cache rooms backed through `rows` positions from `pos`, before any unit launches.
    /// Nothing on a body whose rooms are whole from the load.
    fn fit(&mut self, pos: usize, rows: usize) -> Result<(), GpuError> {
        let _ = (pos, rows);
        Ok(())
    }
}

/// A body whose prompt call streams host experts: the hooks [`PassCall::streamed`] reads.
pub trait CallStream: ChainBody {
    /// Open the call's streaming over `n` ids from `start`: whether the call returns to its start
    /// (a call that continues a sequence holding decode heat). `false` and nothing more where
    /// nothing streams.
    fn stream_begin(&mut self, stream: &CudaStream, n: usize, start: u32)
    -> Result<bool, GpuError>;

    /// End the call's streaming, its placement `kept` for the decode after it.
    fn stream_end(&mut self, stream: &CudaStream, kept: bool) -> Result<(), GpuError>;
}

/// A prompt call over stores that stand at one position ([`PassCall::held`]), inside its host
/// streaming where the body streams ([`PassCall::streamed`]).
#[derive(Clone, Copy, Debug)]
pub struct PassCall<'a> {
    what: &'static str,
    ids: &'a [u32],
    n: u32,
}

impl<'a> PassCall<'a> {
    /// The call of `ids`, its refusals named `what`. Refused by name: no id, ids past `u32`.
    pub fn new(what: &'static str, ids: &'a [u32]) -> Result<Self, GpuError> {
        if ids.is_empty() {
            return Err(GpuError::shape(what, "a prompt of no id"));
        }
        let n = u32::try_from(ids.len()).map_err(|_| GpuError::shape(what, "ids past u32"))?;
        Ok(Self { what, ids, n })
    }

    /// `run`, the call from `model`'s position, inside the call's host streaming
    /// ([`CallStream::stream_begin`], [`CallStream::stream_end`]): the placement is kept for the
    /// decode after a call that succeeded and does not return to its start. The call's own error
    /// first: an end refused after a failed call is its echo.
    pub fn streamed<B: CallStream, T>(
        &self,
        model: &mut GpuModel<B>,
        run: impl FnOnce(&mut GpuModel<B>) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        let start = model.pos();
        let history = {
            let (gpu, _, body) = model.body_parts(self.what)?;
            body.stream_begin(gpu.stream(), self.ids.len(), start)?
        };
        let r = run(model);
        let (gpu, _, body) = model.body_parts(self.what)?;
        let ended = body.stream_end(gpu.stream(), r.is_ok() && !history);
        let v = r?;
        ended?;
        Ok(v)
    }

    /// The call as one [`GpuModel::run_rows`] from `model`'s position, in units of up to `rows`
    /// ids, each launched by `unit` (the last one runs the head): the waiting cut carried out, the
    /// position checked against the stores', the rooms fitted through the call's last position,
    /// then the units, the stores marked part-way until the last has launched. The head's token, a
    /// fault read behind it (the call-end read). Refused by name: `rows` of 0, a call at a position
    /// the stores do not stand at; a call that fails part-way leaves the stores to a reset.
    pub fn held<B: CallStores>(
        &self,
        model: &mut GpuModel<B>,
        rows: usize,
        mut unit: impl FnMut(&Gpu, &Weights, &mut B, &mut Head, Unit<'a>) -> Result<(), GpuError>,
    ) -> Result<Option<u32>, GpuError> {
        let Self { what, ids, n } = *self;
        if rows == 0 {
            return Err(GpuError::shape(what, "units of 0 rows"));
        }
        model.run_rows(ids.len(), what, |gpu, w, body, head, pos| {
            body.apply_cut(gpu.stream())?;
            let held = *body.held_mut();
            if pos != held {
                return Err(GpuError::shape(
                    what,
                    format!(
                        "a call at position {pos}; the stores stand at {held} (reset after a call \
                         that failed part-way)"
                    ),
                ));
            }
            // The cache rooms backed through the call's last position before any unit launches.
            body.fit(pos as usize, ids.len())?;
            // Anything past this point that fails leaves the stores part-way.
            *body.held_mut() = u32::MAX;
            for (first, ids, last) in cuts(ids, rows) {
                let first =
                    u32::try_from(first).map_err(|_| GpuError::shape(what, "a unit past u32"))?;
                let at = pos + first;
                unit(gpu, w, body, head, Unit { ids, at, last })?;
            }
            *body.held_mut() = pos + n;
            Ok(true)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::cuts;

    /// The units every frame walks: offsets a whole unit apart, the last short one flagged, and a
    /// call of one unit its own last.
    #[test]
    fn cuts_are_whole_units_and_flag_the_last() {
        let ids: Vec<u32> = (0..10).collect();
        let got: Vec<(usize, usize, bool)> = cuts(&ids, 4)
            .map(|(first, u, last)| (first, u.len(), last))
            .collect();
        assert_eq!(
            got,
            [(0, 4, false), (4, 4, false), (8, 2, true)],
            "10 ids in units of 4: two whole units, then the 2 left as the last"
        );
        let got: Vec<(usize, usize, bool)> = cuts(&ids[..8], 4)
            .map(|(first, u, last)| (first, u.len(), last))
            .collect();
        assert_eq!(
            got,
            [(0, 4, false), (4, 4, true)],
            "8 ids in units of 4: the second whole unit is the last, no empty unit after it"
        );
        let got: Vec<(usize, usize, bool)> = cuts(&ids[..3], 512)
            .map(|(first, u, last)| (first, u.len(), last))
            .collect();
        assert_eq!(
            got,
            [(0, 3, true)],
            "a call under one unit is one last unit"
        );
        let joined: Vec<u32> = cuts(&ids, 3)
            .flat_map(|(_, u, _)| u.iter().copied())
            .collect();
        assert_eq!(joined, ids, "the units cover the call's ids once, in order");
    }
}
