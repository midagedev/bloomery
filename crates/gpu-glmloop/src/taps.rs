//! Copies of what each visit and each walk of the loop leaves, for a gate to read after a step. They
//! are launches of the chain, so a chain captured with them holds them.

use bloomery_gpu::{DeviceBufferRaw, Gpu, GpuError, GpuModel, copy_row};
use cuda_core::{CudaStream, DeviceBuffer};

use crate::body::Body;
use crate::ffn::N_USED;

const WHAT: &str = "glm_loop taps";

/// The armed copies.
pub(crate) struct Taps {
    /// A row a visit, before a walk's exit.
    outs: Vec<DeviceBuffer<f32>>,
    /// The router's picks of each visit, the ones of a dense layer never written.
    picks: Vec<DeviceBuffer<u32>>,
    /// Each walk's committed row and damp value.
    exits: Vec<DeviceBuffer<f32>>,
    betas: Vec<DeviceBuffer<f32>>,
}

/// One step's values, read back.
#[derive(Clone, Debug)]
pub struct StepTaps {
    /// The row after each visit's layer.
    pub outs: Vec<Vec<f32>>,
    /// The experts each routed visit picked, ascending; empty on a dense layer's.
    pub picks: Vec<Vec<u32>>,
    /// Each walk's damp value and the row it committed.
    pub betas: Vec<f32>,
    pub exits: Vec<Vec<f32>>,
    /// Each visit's list where the visit ran an indexer, ascending.
    pub lists: Vec<Option<Vec<u32>>>,
}

impl Taps {
    fn new(stream: &CudaStream, visits: usize, walks: usize, n: usize) -> Result<Taps, GpuError> {
        let rows = |count: usize, len: usize| {
            (0..count)
                .map(|_| DeviceBuffer::zeroed(stream, len))
                .collect::<Result<Vec<DeviceBuffer<f32>>, _>>()
        };
        Ok(Taps {
            outs: rows(visits, n)?,
            picks: (0..visits)
                .map(|_| DeviceBuffer::zeroed(stream, N_USED))
                .collect::<Result<_, _>>()?,
            exits: rows(walks, n)?,
            betas: rows(walks, 1)?,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        [&self.outs, &self.exits, &self.betas]
            .into_iter()
            .flatten()
            .map(DeviceBuffer::num_bytes)
            .sum::<usize>()
            + self
                .picks
                .iter()
                .map(DeviceBuffer::num_bytes)
                .sum::<usize>()
    }

    /// Visit `k`'s output, and the router's picks where its layer routes.
    pub(crate) fn visit(
        &mut self,
        stream: &CudaStream,
        k: usize,
        out: &DeviceBuffer<f32>,
        picks: Option<&DeviceBuffer<u32>>,
    ) -> Result<(), GpuError> {
        let n = self.outs[k].len();
        copy_row(stream, out, &mut self.outs[k], n)?;
        if let Some(ids) = picks {
            self.picks[k].copy_from_device_raw(ids, stream)?;
        }
        Ok(())
    }

    /// Walk `cycle`'s damp value and committed row.
    pub(crate) fn exit(
        &mut self,
        stream: &CudaStream,
        cycle: usize,
        (beta, out): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
    ) -> Result<(), GpuError> {
        let n = self.exits[cycle].len();
        copy_row(stream, beta, &mut self.betas[cycle], 1)?;
        copy_row(stream, out, &mut self.exits[cycle], n)
    }
}

impl Body {
    /// Arm or disarm the taps of `m`. A captured chain holds the copies it was taken with, so the
    /// caller arms them before the first capture.
    ///
    /// # Errors
    /// A device allocation's.
    pub fn arm_taps(m: &mut GpuModel<Body>, on: bool) -> Result<(), GpuError> {
        let (gpu, _, body) = m.body_parts(WHAT)?;
        let (visits, walks) = (body.visits.len(), body.looped.gates.len());
        body.taps = if on {
            Some(Taps::new(gpu.stream(), visits, walks, body.sh.hidden)?)
        } else {
            None
        };
        Ok(())
    }

    /// Each walk's damp value of the last step. Blocking.
    ///
    /// # Errors
    /// Taps that are not armed, by name.
    pub fn step_betas(&self, gpu: &Gpu) -> Result<Vec<f32>, GpuError> {
        let mut betas = Vec::new();
        for b in &self.armed()?.betas {
            betas.extend(b.to_host_vec(gpu.stream())?);
        }
        Ok(betas)
    }

    fn armed(&self) -> Result<&Taps, GpuError> {
        self.taps.as_ref().ok_or(GpuError::State {
            what: WHAT,
            missing: "armed taps (Body::arm_taps)",
        })
    }

    /// The last step's tapped values and lists. Blocking.
    ///
    /// # Errors
    /// Taps that are not armed, by name.
    pub fn step_taps(&self, gpu: &Gpu) -> Result<StepTaps, GpuError> {
        let taps = self.armed()?;
        let stream = gpu.stream();
        let rows = |of: &[DeviceBuffer<f32>]| {
            of.iter()
                .map(|b| Ok(b.to_host_vec(stream)?))
                .collect::<Result<Vec<_>, GpuError>>()
        };
        let listed = self.words.listed.to_host_vec(stream)?[0] as usize;
        let ascending = |buf: &DeviceBuffer<u32>, n: usize| {
            let mut ids = buf.to_host_vec(stream)?;
            ids.truncate(n);
            ids.sort_unstable();
            Ok::<_, GpuError>(ids)
        };
        let (mut picks, mut lists) = (Vec::new(), Vec::new());
        for (k, v) in self.visits.iter().enumerate() {
            let l = v.layer as usize;
            picks.push(if self.kinds[l].host_leg() {
                ascending(&taps.picks[k], N_USED)?
            } else {
                Vec::new()
            });
            let own = self.stores[l].index.as_ref().filter(|_| v.pass == 0);
            lists.push(own.map(|i| ascending(&i.list, listed)).transpose()?);
        }
        Ok(StepTaps {
            outs: rows(&taps.outs)?,
            picks,
            betas: self.step_betas(gpu)?,
            exits: rows(&taps.exits)?,
            lists,
        })
    }
}
