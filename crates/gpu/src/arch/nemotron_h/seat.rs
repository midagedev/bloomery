//! The nemotron_h body behind the checkpoint traits: [`Scans`] (the stores a checkpoint copies),
//! [`Marked`] (the points a prompt call takes) and [`Rollback`] (a cut to one). A Mamba-2 state
//! cannot step back, so a position the model took back to is a position a checkpoint holds, or 0.

use super::body::Body;
use super::step::Layer;
use crate::arch::hybrid::{self, MambaLayer, Scans, scan_stores};
use crate::checkpoint::{Checkpoints, Marked};
use crate::model::Rollback;
use crate::{Gpu, GpuError};
use cuda_core::DeviceBuffer;
use runtime::seqstate::Take;

/// The Mamba-2 layers of `layers`, in order.
pub(super) fn mambas(layers: &mut [Layer]) -> impl Iterator<Item = &mut MambaLayer> {
    layers.iter_mut().filter_map(|layer| match layer {
        Layer::Mamba(m) => Some(m),
        Layer::Attn(_) | Layer::Mlp(_) => None,
    })
}

impl Body {
    /// The checkpoints: their positions, their slots, what they have done.
    #[must_use]
    pub fn checkpoints(&self) -> &Checkpoints {
        &self.ckpt
    }
}

impl Scans for Body {
    fn scans(&mut self) -> (&mut Checkpoints, Vec<&mut DeviceBuffer<f32>>) {
        let Body { layers, ckpt, .. } = self;
        (ckpt, scan_stores(mambas(layers)))
    }

    fn checkpoints_of(&self) -> &Checkpoints {
        &self.ckpt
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
        hybrid::checkpoint(self, gpu, pos)
    }
}

impl Rollback for Body {
    /// Refused by name: the restore is a copy onto the card ([`Rollback::rollback_on`]).
    fn rollback(&mut self, pos: u32) -> Result<(), GpuError> {
        Err(GpuError::shape(
            "nemotron_h::Body::rollback",
            format!("a cut to position {pos} copies a checkpoint onto the card: rollback_on"),
        ))
    }

    /// The scan stores back to the checkpoint at `pos` ([`hybrid::restore`]): a position that
    /// holds none is refused by name. The model refuses a position past the one it stands at,
    /// and a cut to the position it stands at is not asked of the body.
    fn rollback_on(&mut self, gpu: &Gpu, pos: u32) -> Result<(), GpuError> {
        hybrid::restore(self, gpu, pos)
    }
}
