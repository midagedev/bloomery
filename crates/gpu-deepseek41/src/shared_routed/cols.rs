//! The routed block of a verify: units of a few consecutive rows, two of them one layer apart, each unit's
//! rows the columns of one host image ([`bloomery_gpu::hybrid::Chain::Units`]). A trunk weight is read once
//! a unit and an expert two of its rows pick once on the host, where rows walked apart read them again.
//!
//! Every launch is the step's over the rows as columns, or once a row, so a row is the step's bits:
//! - the front norms the rows into the boundary's region, scores and picks them, hands every column's picks
//!   and row over in one launch and raises the unit's go;
//! - the shadow is the shared expert, then the card's slots of the rows;
//! - the back waits for the unit's go, then adds the host's rows to the shadow's.
//!
//! What a unit's back reads outlives the other unit's front and shadow, so those rows are a unit's own
//! ([`Unit`]); everything else is written and read inside one front and shadow, and shared.

use bloomery_gpu::card_experts::{CardBatch, CardExperts};
use bloomery_gpu::host::handoff::Handoff;
use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::hybrid::{Boundary, Hybrid};
use bloomery_gpu::routed_block::{HandoffSide, RoutedRows, RouterEntry, RowsOf};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError};
use cuda_core::{CudaStream, DeviceBuffer};

use super::{Routed, layer_of, shared_launch};
use crate::block::{Block, BlockIo, BlockKernels, enqueue_block_cols_act};
use crate::span::{span, span_mut};

const WHAT: &str = "shared routed block (a verify's columns)";

/// What a unit's back reads of its shadow: the base, and the card's sum with it.
struct Unit {
    x1s: DeviceBuffer<f32>,
    card: Option<CardBatch>,
}

/// The buffers of a load's verify ([module doc](self)).
pub(super) struct ColBufs {
    cols: usize,
    probs: DeviceBuffer<f32>,
    logits: Option<DeviceBuffer<f32>>,
    ids: DeviceBuffer<u32>,
    weights: DeviceBuffer<f32>,
    sel: DeviceBuffer<u32>,
    /// The normed rows and the output of a dense block.
    xn: DeviceBuffer<f32>,
    out: DeviceBuffer<f32>,
    /// The blocks' SwiGLU rows.
    h: DeviceBuffer<f32>,
    units: Vec<Unit>,
}

/// The sizes of a verify's buffers: `units` units of up to `cols` rows, over rows of `embd` values and blocks
/// as wide as `ff`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColShape {
    pub units: usize,
    pub cols: usize,
    pub embd: usize,
    pub ff: usize,
}

impl ColShape {
    /// The bytes of the buffers but the card experts' ([`CardExperts::batch_bytes`]) under a router that
    /// scores `experts` and picks `used`, its logits apart from its scores with `logits`.
    #[must_use]
    pub const fn bytes(self, (experts, used): (usize, usize), logits: bool) -> usize {
        let scores = if logits { 2 * experts } else { experts };
        let shared = scores + 3 * used + 2 * self.embd + self.ff;
        4 * self.cols * (shared + self.units * self.embd)
    }
}

impl ColBufs {
    fn new<R: RouterEntry>(
        gpu: &Gpu,
        card: &CardExperts,
        d: ColShape,
    ) -> Result<ColBufs, GpuError> {
        let stream: &CudaStream = gpu.stream();
        let f = |n: usize| DeviceBuffer::<f32>::zeroed(stream, d.cols * n);
        let u = |n: usize| DeviceBuffer::<u32>::zeroed(stream, d.cols * n);
        let unit = || {
            Ok(Unit {
                x1s: f(d.embd)?,
                card: card.any().then(|| card.batch(gpu, d.cols)).transpose()?,
            })
        };
        Ok(ColBufs {
            cols: d.cols,
            probs: f(R::N_EXPERT)?,
            logits: R::ROW_LOGITS.then(|| f(R::N_EXPERT)).transpose()?,
            ids: u(R::N_USED)?,
            weights: f(R::N_USED)?,
            sel: u(R::N_USED)?,
            xn: f(d.embd)?,
            out: f(d.embd)?,
            h: f(d.ff)?,
            units: (0..d.units)
                .map(|_| unit())
                .collect::<Result<_, GpuError>>()?,
        })
    }

    fn bytes(&self) -> usize {
        let floats = [&self.probs, &self.weights, &self.xn, &self.out, &self.h];
        let units = self.units.iter();
        floats
            .into_iter()
            .map(DeviceBuffer::num_bytes)
            .sum::<usize>()
            + self.logits.as_ref().map_or(0, DeviceBuffer::num_bytes)
            + self.ids.num_bytes()
            + self.sel.num_bytes()
            + units
                .map(|u| u.x1s.num_bytes() + u.card.as_ref().map_or(0, CardBatch::bytes))
                .sum::<usize>()
    }
}

/// A unit's place in a walk: its layer, its index and its rows.
#[derive(Clone, Copy, Debug)]
pub struct UnitAt {
    pub l: usize,
    pub unit: usize,
    pub m: usize,
}

fn unarmed() -> GpuError {
    GpuError::state(WHAT, "the verify's buffers (Routed::arm_cols)")
}

/// The buffers and unit `at` names, refused by name past what the load armed.
fn unit_of(cols: &Option<ColBufs>, at: UnitAt) -> Result<&Unit, GpuError> {
    let b = cols.as_ref().ok_or_else(unarmed)?;
    let fits = (1..=b.cols).contains(&at.m);
    b.units.get(at.unit).filter(|_| fits).ok_or_else(|| {
        GpuError::shape(
            WHAT,
            format!(
                "layer {}: unit {} of {} rows; the load holds {} units of up to {}",
                at.l,
                at.unit,
                at.m,
                b.units.len(),
                b.cols
            ),
        )
    })
}

impl<R: RouterEntry> Routed<R> {
    /// Make the buffers of a verify of `units` units of up to `cols` rows, one layer apart. Refused by name:
    /// a load with an expert tier card, whose join runs one row a go, and one that keeps the residual apart.
    /// Load-time only, before any capture.
    pub fn arm_cols(&mut self, gpu: &Gpu, (units, cols): (usize, usize)) -> Result<(), GpuError> {
        if self.tier.is_some() || self.k.residual.is_some() {
            return Err(GpuError::shape(
                WHAT,
                "a load with an expert tier card or a residual joined last: a verify's columns join the \
                 host's and the card's rows alone",
            ));
        }
        let d = self.col_shape((units, cols));
        let bufs = ColBufs::new::<R>(gpu, &self.card, d)?;
        let counted =
            d.bytes((R::N_EXPERT, R::N_USED), R::ROW_LOGITS) + units * self.card_cols_bytes(cols);
        if bufs.bytes() != counted {
            return Err(GpuError::shape(
                WHAT,
                format!("{} bytes made; the shape counts {counted}", bufs.bytes()),
            ));
        }
        self.cols = Some(bufs);
        Ok(())
    }

    fn col_shape(&self, (units, cols): (usize, usize)) -> ColShape {
        let dense = self.dense.iter().flatten().map(|b| b.ff);
        ColShape {
            units,
            cols,
            embd: self.d.embd,
            ff: dense.fold(self.shared_ff, usize::max),
        }
    }

    /// The card experts' bytes of a unit of `cols` rows.
    fn card_cols_bytes(&self, cols: usize) -> usize {
        if self.card.any() {
            self.card.batch_bytes(cols)
        } else {
            0
        }
    }

    /// Device bytes of the verify's buffers, 0 on a load that armed none.
    #[must_use]
    pub fn cols_bytes(&self) -> usize {
        self.cols.as_ref().map_or(0, ColBufs::bytes)
    }

    /// Unit `at`'s rows `x1` up to its go ([module doc](self)).
    pub fn front_cols(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        at: UnitAt,
        x1: &DeviceBuffer<f32>,
        hybrid: &mut Hybrid<HostRun>,
    ) -> Result<(), GpuError> {
        unit_of(&self.cols, at)?;
        let UnitAt { l, unit, m } = at;
        let b = self.cols.as_mut().ok_or_else(unarmed)?;
        let rows = RoutedRows {
            probs: &mut b.probs,
            logits: b.logits.as_mut(),
            ids: &mut b.ids,
            weights: &mut b.weights,
        };
        let normed = hybrid.boundary_mut().normed_mut();
        self.route
            .route_rows((gpu, w), (l, m, RowsOf::Decode), x1, (normed, rows))?;
        let HandoffSide {
            kernels,
            map,
            row_off,
            n_expert,
        } = self.route.handoff_of(l)?;
        let h = Handoff {
            ids: &b.ids,
            weights: &b.weights,
            map,
            row_off,
            n_expert,
        };
        let (stream, fault) = (gpu.stream(), gpu.layer_sink(l)?);
        let target = hybrid.boundary_mut().handoff_target_of(unit)?;
        if m == 1 {
            kernels.enqueue_handoff(stream, &h, target, fault, &mut b.sel)?;
        } else {
            kernels.enqueue_handoff_cols(stream, &h, R::N_USED, m, target, fault, &mut b.sel)?;
        }
        hybrid.boundary().enqueue_go_of(stream, l, unit)
    }

    /// The unit's shared expert and card slots, after its [`Routed::front_cols`], under the host's work.
    pub fn shadow_cols(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        at: UnitAt,
        x1: &DeviceBuffer<f32>,
        boundary: &Boundary,
    ) -> Result<(), GpuError> {
        unit_of(&self.cols, at)?;
        let UnitAt { l, unit, m } = at;
        let (routed, shared) = self.acts_at(l)?;
        let layer = layer_of(&self.layers, l)?;
        let (kernels, blk) = shared_launch(&self.k, layer, (self.shared_ff, shared, l));
        let b = self.cols.as_mut().ok_or_else(unarmed)?;
        let n = self.d.embd;
        let u = &mut b.units[unit];
        {
            let xs = span(WHAT, boundary.normed(), 0, m * n)?;
            let mut ys = span_mut(WHAT, &mut b.out, 0, m * n)?;
            let io = BlockIo {
                x: &xs,
                h: &mut b.h,
                y: &mut ys,
            };
            enqueue_block_cols_act(gpu, w, &kernels, &mut self.block, (&blk, shared), m, io)?;
        }
        gpu.elem()
            .enqueue_add(gpu.stream(), x1, &b.out, m * n, &mut u.x1s)?;
        let rows = (boundary.normed(), &b.weights, &b.ids);
        let card = (&self.card, u.card.as_mut());
        self.route
            .card_rows((gpu, w), card, (l, m), (&u.x1s, routed), rows)
    }

    /// The wait for the unit's go, then the host's rows added to its [`Routed::shadow_cols`]' into `dest`.
    pub fn back_cols(
        &self,
        gpu: &Gpu,
        at: UnitAt,
        hybrid: &Hybrid<HostRun>,
        dest: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let u = unit_of(&self.cols, at)?;
        let UnitAt { l, unit, m } = at;
        let shadowed = match u.card.as_ref().filter(|_| self.card.has(l)) {
            Some(card) => card.pre(),
            None => &u.x1s,
        };
        let rows = (shadowed, m * self.d.embd);
        bloomery_gpu::routed_block::wait_add(gpu, hybrid, (l, unit), rows, dest)
    }

    /// Dense layer `at.l`'s block over the unit's rows: `dest = x1 + block(rms_norm(x1))`.
    pub fn dense_cols(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        at: UnitAt,
        x1: &DeviceBuffer<f32>,
        dest: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        unit_of(&self.cols, at)?;
        let UnitAt { l, m, .. } = at;
        let layer = self
            .dense
            .get(l)
            .and_then(Option::as_ref)
            .ok_or_else(|| GpuError::shape(WHAT, format!("layer {l}: not a dense block")))?;
        let b = self.cols.as_mut().ok_or_else(unarmed)?;
        let (stream, n) = (gpu.stream(), self.d.embd);
        let norm = w.f32_buf(WHAT, &layer.norm)?;
        gpu.elem()
            .enqueue_rms_norm(stream, x1, norm, self.d.rms_eps, n, m, &mut b.xn)?;
        let kernels = BlockKernels {
            experts: &self.k.experts,
            kquant: self.k.block.as_ref(),
        };
        let blk = Block {
            plan: layer.plan,
            names: layer.names.each_ref().map(String::as_str),
            ff: layer.ff,
            limit: super::limit_of(layer.rule),
            layer: l,
        };
        {
            let xs = span(WHAT, &b.xn, 0, m * n)?;
            let mut ys = span_mut(WHAT, &mut b.out, 0, m * n)?;
            let io = BlockIo {
                x: &xs,
                h: &mut b.h,
                y: &mut ys,
            };
            let rule = (&blk, layer.rule);
            enqueue_block_cols_act(gpu, w, &kernels, &mut self.block, rule, m, io)?;
        }
        gpu.elem().enqueue_add(stream, x1, &b.out, m * n, dest)
    }

    /// The last unit's picks, [`RouterEntry::N_USED`] a row in rank order.
    #[must_use]
    pub fn col_route_ids(&self) -> Option<&DeviceBuffer<u32>> {
        self.cols.as_ref().map(|b| &b.ids)
    }
}

#[cfg(test)]
mod tests {
    use super::ColShape;

    /// The count is the buffers': a row of the scores, the picks' ids, weights and places, the normed row, the
    /// output and the SwiGLU row once a column, and a base row a column of each unit.
    #[test]
    fn the_shape_counts_a_column_once_and_a_base_a_unit() {
        let d = ColShape {
            units: 2,
            cols: 2,
            embd: 4096,
            ff: 12_288,
        };
        let row = 512 + 3 * 8 + 2 * 4096 + 12_288;
        assert_eq!(d.bytes((512, 8), false), 4 * 2 * (row + 2 * 4096));
        assert_eq!(
            d.bytes((512, 8), true) - d.bytes((512, 8), false),
            4 * 2 * 512
        );
    }
}
