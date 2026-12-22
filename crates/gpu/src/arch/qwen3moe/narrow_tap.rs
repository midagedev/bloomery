//! A gate's record of the narrow arm's launches ([`GpuModel::set_narrow_taps`]): for each dense
//! site the arm runs, the rows its last step read and wrote. Each launch can then be held to a host product over its own operands, where the
//! layer outputs hold only what every launch before them added up to. Allocated when armed;
//! unarmed, a walk copies nothing.
//!
//! [`GpuModel::set_narrow_taps`]: crate::model::GpuModel::set_narrow_taps

use cuda_core::{CudaStream, DeviceBuffer};

use super::plan38::{Layer38, Mixer38};
use crate::raw_async::DeviceBufferRaw;
use crate::site;
use crate::tensor::{Window, WindowMut};
use crate::weights::Weights;
use crate::{Gpu, GpuError};

const WHAT: &str = "qwen4exp narrow taps";

/// One narrow launch of the last step, read back ([`super::Body38::narrow_taps`]).
#[derive(Clone, Debug)]
pub struct NarrowSite {
    pub layer: usize,
    /// The resident weight the launch read.
    pub name: String,
    /// The row the pairs were packed from, `k` values; `None` where the SwiGLU wrote the pairs
    /// itself and no f32 row stands.
    pub x: Option<Vec<f32>>,
    /// The row as the launch read it: `k` BF16 values.
    pub xb: Vec<f32>,
    /// What it wrote, one value a weight row.
    pub y: Vec<f32>,
}

/// Where one site's rows stand in the record's buffers.
struct Slot {
    layer: usize,
    name: String,
    k: usize,
    rows: usize,
    x_at: usize,
    y_at: usize,
    /// Whether the last write copied f32 rows beside the pairs; `None` before any.
    wide: Option<bool>,
}

/// The armed record.
pub(super) struct NarrowTaps38 {
    slots: Vec<Slot>,
    x: DeviceBuffer<f32>,
    xb: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
}

impl NarrowTaps38 {
    /// Room for one row of every dense site of `plans` the arm runs ([`site::narrow_fits`]).
    pub(super) fn new(
        stream: &CudaStream,
        w: &Weights,
        plans: &[Layer38],
    ) -> Result<NarrowTaps38, GpuError> {
        let (mut slots, mut x_at, mut y_at) = (Vec::new(), 0, 0);
        for (layer, p) in plans.iter().enumerate() {
            let mut names = match &p.mixer {
                Mixer38::Gdn(g) => g.input_sites().to_vec(),
                Mixer38::Qsa(q) => q.input_sites().to_vec(),
            };
            names.push(p.attn_site());
            names.extend(p.ffn.shared_inputs());
            names.push(&p.ffn.down_sh);
            for name in names {
                if !site::narrow_fits(w, name)? {
                    continue;
                }
                let weight = w.resident(WHAT, name)?;
                let (k, rows) = (weight.k(), weight.rows());
                slots.push(Slot {
                    layer,
                    name: name.to_owned(),
                    k,
                    rows,
                    x_at,
                    y_at,
                    wide: None,
                });
                x_at += k;
                y_at += rows;
            }
        }
        if slots.is_empty() {
            return Err(GpuError::state(WHAT, "a dense site the narrow arm runs"));
        }
        Ok(NarrowTaps38 {
            slots,
            x: DeviceBuffer::zeroed(stream, x_at)?,
            xb: DeviceBuffer::zeroed(stream, x_at / 2)?,
            y: DeviceBuffer::zeroed(stream, y_at)?,
        })
    }

    /// Copy what site `name`'s launch of `m` columns just read and wrote, enqueued behind it on
    /// `stream`. `x` is the pairs' own buffer where the SwiGLU wrote them.
    pub(super) fn record(
        &mut self,
        stream: &CudaStream,
        name: &str,
        (x, xb): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
        m: usize,
        y: &DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        if m != 1 {
            return Err(GpuError::shape(
                WHAT,
                format!("{name}: a launch of {m} columns; the taps hold a step's one row"),
            ));
        }
        let s = self
            .slots
            .iter_mut()
            .find(|s| s.name == name)
            .ok_or_else(|| GpuError::tensor(WHAT, name, "a tapped site"))?;
        let wide = !std::ptr::eq(x, xb);
        let copy = |to: &mut DeviceBuffer<f32>, at: usize, from: &DeviceBuffer<f32>, n: usize| {
            let from = Window::<f32>::of(from, 0, n)?;
            WindowMut::<f32>::of_mut(to, at * size_of::<f32>(), n)?
                .copy_from_device_raw(&from, stream)
                .map_err(GpuError::from)
        };
        if wide {
            copy(&mut self.x, s.x_at, x, s.k)?;
        }
        copy(&mut self.xb, s.x_at / 2, xb, s.k / 2)?;
        copy(&mut self.y, s.y_at, y, s.rows)?;
        s.wide = Some(wide);
        Ok(())
    }

    /// The record read back, in the plan's order. Blocking; a site no launch
    /// wrote is a named error.
    pub(super) fn read(&self, gpu: &Gpu) -> Result<Vec<NarrowSite>, GpuError> {
        let stream = gpu.stream();
        let (x, xb, y) = (
            self.x.to_host_vec(stream)?,
            self.xb.to_host_vec(stream)?,
            self.y.to_host_vec(stream)?,
        );
        self.slots
            .iter()
            .map(|s| {
                let wide = s.wide.ok_or_else(|| {
                    GpuError::tensor(WHAT, &s.name, "a narrow launch since armed")
                })?;
                let pairs = &xb[s.x_at / 2..][..s.k / 2];
                Ok(NarrowSite {
                    layer: s.layer,
                    name: s.name.clone(),
                    x: wide.then(|| x[s.x_at..][..s.k].to_vec()),
                    xb: pairs
                        .iter()
                        .flat_map(|p| {
                            let b = p.to_bits();
                            [f32::from_bits(b << 16), f32::from_bits(b & 0xffff_0000)]
                        })
                        .collect(),
                    y: y[s.y_at..][..s.rows].to_vec(),
                })
            })
            .collect()
    }
}
