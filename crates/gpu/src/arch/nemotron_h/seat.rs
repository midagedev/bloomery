//! The nemotron_h body behind the checkpoint traits: [`Scans`] (the stores a checkpoint copies), which
//! gives it [`Marked`] (the points a prompt call takes) and [`Rollback`] (a cut to one) through
//! `hybrid`'s one implementation. A Mamba-2 state cannot step back, so a position the model took
//! back to is a position a checkpoint holds, or 0.

use super::body::Body;
use super::step::Layer;
use crate::arch::hybrid::{MambaLayer, Scans, scan_stores};
use crate::checkpoint::Checkpoints;
use cuda_core::DeviceBuffer;

/// The Mamba-2 layers of `layers`, in order.
pub(super) fn mambas(layers: &mut [Layer]) -> impl Iterator<Item = &mut MambaLayer> {
    layers.iter_mut().filter_map(|layer| match layer {
        Layer::Mamba(m) => Some(m),
        Layer::Attn(_) | Layer::Mlp(_) => None,
    })
}

impl Scans for Body {
    fn scans(&mut self) -> (&mut Checkpoints, Vec<&mut DeviceBuffer<f32>>) {
        let Body { layers, ckpt, .. } = self;
        (ckpt, scan_stores(mambas(layers).map(|m| &mut m.store)))
    }

    fn checkpoints_of(&self) -> &Checkpoints {
        &self.ckpt
    }

    fn checkpoints_mut(&mut self) -> &mut Checkpoints {
        &mut self.ckpt
    }
}
