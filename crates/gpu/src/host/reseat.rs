//! The card's experts chosen again behind a prompt call's last row, by what the call's own rows routed to
//! ([`runtime::reseat`], which says what a move is worth): one residency call behind the prompt's walks, a
//! pick a layer, its placement kept for the decode.
//!
//! A walk that knows a layer's last read of the call is behind it need not leave the layer's moves to the call's
//! end: [`HostTier::reseat_layer`] picks it there, and its copies run under the launches of the layers after it.
//!
//! The counts come from the walk. A walk whose host sees each layer's ids counts them there; one that
//! reads every expert on the card leaves the host none, and [`RowTail`] copies the ids of the call's last
//! rows down behind each layer's router.

use std::ops::Range;
use std::time::Instant;

use cuda_core::{CudaEvent, CudaStream, DeviceBuffer, PinnedHostBuffer, sys};
use runtime::reseat::{Policy, ROWS, hold, tail_bytes};

use super::slots::Slot;
use super::swap::{CallCfg, Victims};
use super::{HostExperts, HostTier, await_done};
use crate::graph::cu;
use crate::{Gpu, GpuError};

/// What one pick behind a call did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reseated {
    /// The most rows a layer counted.
    pub rows: u32,
    /// Experts that took a seat on the card.
    pub moved: usize,
    /// Moves chosen and not made, the host not holding their victims' pages.
    pub dropped: usize,
    /// Victims sent to the host without their pages ([`Victims::Reached`]).
    pub unread: usize,
    /// Bytes copied to the card.
    pub bytes: u64,
    /// Whether a decode before the sequence had its say.
    pub prior: bool,
    /// The host's wall, the wait for the last copy's staging with it.
    pub us: u64,
}

/// A pick under way: a residency call that is open from [`HostTier::reseat_open`] to
/// [`HostTier::reseat_close`], the layers picked one at a time between them.
pub struct Reseating {
    policy: Policy,
    /// A word an expert of a layer, reused.
    counts: Vec<u32>,
    did: Reseated,
}

impl Reseating {
    /// What the layers picked so far came to.
    #[must_use]
    pub fn did(&self) -> &Reseated {
        &self.did
    }
}

fn micros(t0: Instant) -> u64 {
    u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX)
}

impl<E: HostExperts> HostTier<E> {
    /// The pick of `layers` behind a call's last launch on the engine stream `stream`, by `policy`:
    /// `count` counts a layer's routed ids into a word an expert, all 0 as handed, and says over how many
    /// rows; a layer of none is left as it is. The moves stay for the passes after. `None` without a
    /// machine.
    ///
    /// The slots the call lent hold their experts again before this (the caller's wait), and no call is
    /// open.
    ///
    /// # Errors
    /// The counter's, and the machine's of a pick, behind which every layer returns to the set it had.
    pub fn reseat(
        &mut self,
        stream: &CudaStream,
        (layers, experts): (impl IntoIterator<Item = usize>, usize),
        policy: Policy,
        mut count: impl FnMut(usize, &mut [u32]) -> Result<u32, GpuError>,
    ) -> Result<Option<Reseated>, GpuError> {
        let Some(mut open) = self.reseat_open(stream, experts, policy)? else {
            return Ok(None);
        };
        let picked = layers.into_iter().try_for_each(|layer| {
            self.reseat_layer(stream, &mut open, layer, |_| false, |c| count(layer, c))
        });
        let ended = self.reseat_close(stream, open, picked.is_ok());
        picked?;
        ended.map(Some)
    }

    /// Open the residency call a pick by `policy` moves in, over layers of `experts` experts. `None`
    /// without a machine. No call is open before it, and [`HostTier::reseat_close`] ends it whatever
    /// happens between them: a machine with a call open makes no boundary and no reset.
    ///
    /// # Errors
    /// The machine's.
    pub fn reseat_open(
        &mut self,
        stream: &CudaStream,
        experts: usize,
        policy: Policy,
    ) -> Result<Option<Reseating>, GpuError> {
        let t0 = Instant::now();
        // Any expert a counted row reached may move in; what a move has to clear is in the counts.
        if !self.call_begin(stream, CallCfg { floor: 1 })? {
            return Ok(None);
        }
        Ok(Some(Reseating {
            policy,
            counts: vec![0; experts],
            did: Reseated {
                us: micros(t0),
                ..Reseated::default()
            },
        }))
    }

    /// The pick of `layer` in the open call `open`, every launch that has read the layer's slots so far
    /// enqueued on `stream`: the copies wait for them, and nothing on `stream` waits for the copies before
    /// the layer is picked again or the call ends. `count` as [`HostTier::reseat`]'s.
    ///
    /// The expert of a card slot `stays` names is not moved: a slot whose bytes are the caller's for now.
    /// A later pick of the layer with the same counts that names none leaves the experts one pick of all the
    /// slots would ([`runtime::reseat::hold`]).
    ///
    /// # Errors
    /// The counter's, and the machine's of a pick.
    pub fn reseat_layer(
        &mut self,
        stream: &CudaStream,
        open: &mut Reseating,
        layer: usize,
        stays: impl Fn(u32) -> bool,
        count: impl FnOnce(&mut [u32]) -> Result<u32, GpuError>,
    ) -> Result<(), GpuError> {
        let t0 = Instant::now();
        let Reseating {
            policy,
            counts,
            did,
        } = open;
        counts.fill(0);
        let rows = count(counts)?;
        if rows == 0 {
            return Ok(());
        }
        let victims = match policy {
            Policy::Replace => Victims::Reached,
            Policy::Pays { .. } => Victims::Held,
        };
        self.call_reader(layer, stream)?;
        let prior = self.swap.as_ref().map(|m| m.prior(layer)).transpose()?;
        let prior = prior.flatten();
        did.prior |= prior.is_some() && *policy != Policy::Replace;
        did.rows = did.rows.max(rows);
        let slots = &self.slots;
        let seated = |id| matches!(slots.slot(layer, id), Some(Slot::Card(_)));
        policy.worth(counts, rows, prior, seated);
        hold(counts, seated, |id| match slots.slot(layer, id) {
            Some(Slot::Card(s)) => stays(s),
            _ => false,
        });
        let pick = self.call_pick_after(stream, layer, counts, victims)?;
        did.moved += pick.admitted;
        did.dropped += pick.dropped;
        did.unread += pick.unread;
        did.bytes += pick.bytes;
        did.us += micros(t0);
        Ok(())
    }

    /// End the call of `open` on `stream`, which waits for its copies before any later read, the host
    /// waiting for the last one's staging: the moves `kept` for the passes after, or every layer back at
    /// the set it had when the call opened.
    ///
    /// # Errors
    /// The machine's: a copy that failed.
    pub fn reseat_close(
        &mut self,
        stream: &CudaStream,
        open: Reseating,
        kept: bool,
    ) -> Result<Reseated, GpuError> {
        let (t0, mut did) = (Instant::now(), open.did);
        self.call_end(stream, kept)?;
        did.us += micros(t0);
        Ok(did)
    }
}

/// The routed ids of a call's last [`ROWS`] rows, a plane a visit of a layer, in pinned host memory: a row
/// lies at its position modulo the rows, so a call that goes on where the last one ended adds to its rows.
pub struct RowTail {
    ids: PinnedHostBuffer<u32>,
    planes: usize,
    used: usize,
    /// The positions whose rows are down, or on their way in the open call.
    held: Range<u32>,
    /// The last call came to its end: every row of `held` is down.
    whole: bool,
    /// Recorded behind every copy.
    landed: CudaEvent,
    /// Copies were enqueued that nothing waited for.
    flying: bool,
}

const TAIL: &str = "the routed ids of a call's last rows";

impl RowTail {
    /// Room for `planes` visits of `used` ids a row. Load-time only.
    pub fn new(gpu: &Gpu, planes: usize, used: usize) -> Result<RowTail, GpuError> {
        let ctx = gpu.context();
        Ok(RowTail {
            ids: crate::tensor::pinned_zeroed(
                ctx,
                tail_bytes(planes, used) / size_of::<u32>(),
                "cuMemAllocHost (the last rows' ids)",
            )?,
            planes,
            used,
            held: 0..0,
            whole: false,
            landed: ctx.new_event_with_flags(None)?,
            flying: false,
        })
    }

    /// The host bytes held.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.ids.len() * size_of::<u32>()
    }

    /// A call over the positions `run`: the rows of a call that ended at its first stay.
    pub fn open(&mut self, run: Range<u32>) -> Result<(), GpuError> {
        // A failed call left some of its rows, and may have left copies on their way.
        let goes_on = self.whole && self.held.end == run.start;
        self.wait()?;
        self.whole = false;
        let last = run.end.saturating_sub(ROWS as u32);
        let from = if goes_on { self.held.start } else { run.start };
        self.held = from.max(last)..run.end;
        Ok(())
    }

    /// Enqueue on `stream` the copy of those of the unit's rows, `t` from position `at`, whose picks at
    /// visit `plane`, `ids`, the open call keeps.
    pub fn keep(
        &mut self,
        stream: &CudaStream,
        (plane, at, t): (usize, u32, usize),
        ids: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let end = at + t as u32;
        if plane >= self.planes || t * self.used > ids.len() || end > self.held.end {
            return Err(GpuError::shape(
                TAIL,
                format!(
                    "visit {plane} of {}, rows {at}..{end} of a call to {}, {} ids of {} a row",
                    self.planes,
                    self.held.end,
                    ids.len(),
                    self.used
                ),
            ));
        }
        for (from, row, n) in spans(at.max(self.held.start)..end) {
            let dst = (plane * ROWS + row) * self.used;
            let src = (from - at) as usize * self.used;
            let words = n * self.used;
            // SAFETY: `spans` stays inside the plane's `ROWS` rows and inside the unit's `t`, both
            // checked above against their buffers. The host reads `ids` behind a wait for `landed`
            // alone, recorded behind this copy, and the drop waits for it too.
            let rc = unsafe {
                sys::cuMemcpyDtoHAsync_v2(
                    self.ids.as_mut_ptr().add(dst).cast(),
                    ids.cu_deviceptr() + (src * size_of::<u32>()) as u64,
                    words * size_of::<u32>(),
                    stream.cu_stream(),
                )
            };
            cu(rc, "cuMemcpyDtoHAsync_v2 (a prompt's routed ids)")?;
            self.flying = true;
        }
        if self.flying {
            self.landed.record(stream)?;
        }
        Ok(())
    }

    /// The open call's last unit has routed: wait until every copy has landed.
    pub fn close(&mut self) -> Result<(), GpuError> {
        self.wait()?;
        self.whole = true;
        Ok(())
    }

    fn wait(&mut self) -> Result<(), GpuError> {
        if self.flying {
            await_done(TAIL, || self.landed.query())?;
            self.flying = false;
        }
        Ok(())
    }

    /// Add to `counts` the picks of the rows held at the visits `planes` of one layer; the rows. A row
    /// that visits the layer twice routes twice, as a step does.
    ///
    /// # Errors
    /// By name: a call still open, a visit past the planes and an id past the counts.
    pub fn count(&self, planes: &[usize], counts: &mut [u32]) -> Result<u32, GpuError> {
        if !self.whole {
            return Err(GpuError::state(TAIL, "the call's end (RowTail::close)"));
        }
        for &plane in planes {
            for (_, row, n) in spans(self.held.clone()) {
                let from = (plane * ROWS + row) * self.used;
                let ids = self.ids.as_slice().get(from..from + n * self.used);
                let ids = ids.ok_or_else(|| GpuError::shape(TAIL, format!("visit {plane}")))?;
                tally(ids, counts)?;
            }
        }
        Ok(self.held.end - self.held.start)
    }
}

impl Drop for RowTail {
    fn drop(&mut self) {
        // The pinned page is the copies' until they have landed.
        if self.flying
            && let Err(e) = self.landed.synchronize()
        {
            eprintln!("{TAIL}: a copy did not finish before the drop: {e}");
        }
    }
}

/// `ids` added to `counts`, a word an expert.
pub fn tally(ids: &[u32], counts: &mut [u32]) -> Result<(), GpuError> {
    for &id in ids {
        let experts = counts.len();
        let count = counts
            .get_mut(id as usize)
            .ok_or_else(|| GpuError::shape(TAIL, format!("expert {id} of a layer of {experts}")))?;
        *count += 1;
    }
    Ok(())
}

/// The positions `run`, [`ROWS`] at most, as stretches of a ring of [`ROWS`] rows: the first position of
/// each, its row, and its rows.
fn spans(run: Range<u32>) -> impl Iterator<Item = (u32, usize, usize)> {
    let mut at = run.start;
    std::iter::from_fn(move || {
        let row = at as usize % ROWS;
        let n = (run.end.saturating_sub(at) as usize).min(ROWS - row);
        let from = at;
        at += n as u32;
        (n > 0).then_some((from, row, n))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stretch ends at the ring's last row and goes on at its first; no position, no stretch.
    #[test]
    fn a_run_wraps_once_in_the_ring() {
        let all = |run| spans(run).collect::<Vec<_>>();
        let rows = ROWS as u32;
        assert_eq!(all(5..5), []);
        assert_eq!(all(10..14), [(10, 10, 4)]);
        assert_eq!(all(0..rows), [(0, 0, ROWS)]);
        assert_eq!(
            all(rows + 2000..2 * rows + 100),
            [(rows + 2000, 2000, 48), (2 * rows, 0, 100)]
        );
        // A full tail that starts inside the ring: every row once.
        assert_eq!(
            all(100..rows + 100),
            [(100, 100, ROWS - 100), (rows, 0, 100)]
        );
    }

    #[test]
    fn an_id_past_the_layers_experts_is_named() {
        let mut counts = [0; 4];
        tally(&[1, 3, 1], &mut counts).expect("four experts");
        assert_eq!(counts, [0, 2, 0, 1]);
        let said = tally(&[4], &mut counts).expect_err("a fifth").to_string();
        assert!(said.contains("expert 4 of a layer of 4"), "{said}");
    }
}
