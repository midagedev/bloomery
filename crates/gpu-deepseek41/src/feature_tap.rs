//! The feature tap a block draft reads: the rows entering the layers the draft's file names (the last
//! layer's output where it names the layer count), laid by a body's walks and read back by its session. The
//! common owner of a tap's buffer is [`DraftTaps`] (a slot a tapped layer, a row a position); a body of the
//! common prompt walk holds one for each of the two kinds of walk it lays rows in ([`FeatureTap`]):
//!
//! - the step and a verify's rows: one copy node a tapped layer a row, in the chain's launches, so they are
//!   captured with it and replayed with it. The buffer is made before the first capture and holds a pass's
//!   rows: row `r` is position `pos + r`'s;
//! - a prompt call's units: the same copies, one a tapped layer a unit, in the walk ([`Entering`]), into a
//!   buffer of the group's rows, and handed to the caller's sink after each group ([`FeatureRows`]). It is
//!   remade with the group ([`FeatureTap::set_group`]).
//!
//! A tapped layer's rows are copies of the running row the walk already holds, so a tapped call is the plain
//! call's launches and the copies: its stores and its logits are bit for bit the plain call's.

use std::ops::Range;

use bloomery_gpu::draft_taps::{DraftTaps, TapRowsSink};
use bloomery_gpu::{Gpu, GpuError};
use cuda_core::{CudaStream, DeviceBuffer};

use crate::prompt_walk::{Entering, group_sets};

/// What the tap's refusals name.
const WHAT: &str = "a draft's feature tap";

/// The rows a body's tap holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeatureShape {
    /// The hidden states the body lays in: the row entering each layer, and the last layer's output.
    pub states: usize,
    /// The values of a row.
    pub hidden: usize,
    /// The most rows of a step or a verify.
    pub pass_rows: usize,
    /// The most rows of a prompt unit.
    pub unit_rows: usize,
}

/// The tapped layers' buffers: the step's and the prompt group's.
pub struct FeatureTap {
    /// The step's and a verify's rows, [`FeatureShape::pass_rows`] a slot.
    pub step: DraftTaps,
    /// A prompt group's units' rows, `group_sets(g)` units of [`FeatureShape::unit_rows`] a slot;
    /// `None` while the group is being remade.
    pub batch: Option<DraftTaps>,
    shape: FeatureShape,
    /// The units a group walks the prompt buffer was made for.
    sets: usize,
}

impl FeatureShape {
    fn taps(self, gpu: &Gpu, layers: &[usize], rows: usize) -> Result<DraftTaps, GpuError> {
        let row = (self.hidden, rows);
        DraftTaps::new(gpu.stream(), layers, self.states, row, gpu.alloc_room()?)
    }
}

impl FeatureTap {
    /// The buffers for `layers` of a body of `shape`, the prompt buffer for a group of `group`
    /// units. Refused by name: layers out of order or past the layer count (the count itself taps
    /// the last layer's output), and bytes the card's free room does not hold. Load-time only.
    pub fn new(
        gpu: &Gpu,
        layers: &[usize],
        shape: FeatureShape,
        group: usize,
    ) -> Result<FeatureTap, GpuError> {
        let mut step = shape.taps(gpu, layers, shape.pass_rows)?;
        step.warm_host(shape.pass_rows)?;
        let sets = group_sets(group);
        Ok(FeatureTap {
            step,
            batch: Some(shape.taps(gpu, layers, sets * shape.unit_rows)?),
            shape,
            sets,
        })
    }

    /// The prompt buffer remade for a group of `group` units (between calls); nothing when it
    /// holds that many already.
    pub fn set_group(&mut self, gpu: &Gpu, group: usize) -> Result<(), GpuError> {
        let sets = group_sets(group);
        if sets == self.sets && self.batch.is_some() {
            return Ok(());
        }
        let layers = self.step.layers().to_vec();
        // The old buffer is freed first: the new one is sized against the room that leaves.
        self.batch = None;
        self.batch = Some(self.shape.taps(gpu, &layers, sets * self.shape.unit_rows)?);
        self.sets = sets;
        Ok(())
    }

    /// The device bytes of both buffers.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.step.bytes() + self.batch.as_ref().map_or(0, DraftTaps::bytes)
    }
}

/// The feature rows a tapped prompt call hands over: those of its last `window` positions (all
/// of them when the call is shorter), as `(first position, rows)` after each group of units that
/// holds any of them, one [`DraftTaps::width`] row a position, in order, no position twice or
/// missed.
pub struct FeatureRows<'a, 'b> {
    /// The trailing positions of the call whose rows are handed over.
    pub window: usize,
    /// Where the rows go: the first position they hold, then the rows.
    pub sink: &'a mut TapRowsSink<'b>,
}

impl<'a, 'b> FeatureRows<'a, 'b> {
    /// The reader of a call of `n` ids from position `at`, laying its rows in `taps`. Refused by
    /// name for positions past a u32.
    pub fn reader<'t>(
        self,
        taps: &'t mut DraftTaps,
        (at, n): (u32, usize),
    ) -> Result<Call<'t, 'a, 'b>, GpuError> {
        let shape = |detail: String| GpuError::Shape { what: WHAT, detail };
        let len = u32::try_from(n).map_err(|_| shape(format!("{n} ids past a u32")))?;
        let kept = u32::try_from(self.window.min(n))
            .map_err(|_| shape("a window past a u32".to_string()))?;
        let end = at
            .checked_add(len)
            .ok_or_else(|| shape(format!("{n} ids from position {at} past a u32")))?;
        Ok(Call {
            taps,
            held: end - kept,
            sink: self.sink,
            units: Vec::new(),
        })
    }
}

/// A tapped call's reader of the walk's rows ([`Entering`]): each unit's rows copied into the
/// tap at the layers it names, and the kept positions handed to the sink once the group's
/// launches are enqueued.
pub struct Call<'t, 'a, 'b> {
    taps: &'t mut DraftTaps,
    /// The first position the sink is handed.
    held: u32,
    sink: &'a mut TapRowsSink<'b>,
    /// The group's units: their positions and the row each one's rows begin at in the tap.
    units: Vec<(Range<u32>, usize)>,
}

impl Entering for Call<'_, '_, '_> {
    fn group(&mut self, runs: &[Range<u32>]) -> Result<(), GpuError> {
        self.units.clear();
        let mut at = 0usize;
        for run in runs {
            self.units.push((run.clone(), at));
            at += (run.end - run.start) as usize;
        }
        self.taps.plan(at);
        Ok(())
    }

    fn enter(
        &mut self,
        stream: &CudaStream,
        l: usize,
        u: usize,
        (x, t): (&DeviceBuffer<f32>, usize),
    ) -> Result<(), GpuError> {
        let Some(slot) = self.taps.slot(l) else {
            return Ok(());
        };
        let (run, at) = self.units.get(u).ok_or_else(|| GpuError::Shape {
            what: WHAT,
            detail: format!("unit {u} of a group of {}", self.units.len()),
        })?;
        // A unit wholly before the window has nothing to hand over.
        if run.end <= self.held {
            return Ok(());
        }
        self.taps.enter_at(stream, slot, x, (*at, t))
    }

    fn done(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        for (run, at) in &self.units {
            if run.end <= self.held {
                continue;
            }
            let from = run.start.max(self.held);
            let skip = (from - run.start) as usize;
            let rows = (run.end - from) as usize;
            let tapped = self.taps.read_into(stream, at + skip, rows)?;
            (self.sink)(from, tapped)?;
        }
        Ok(())
    }
}
