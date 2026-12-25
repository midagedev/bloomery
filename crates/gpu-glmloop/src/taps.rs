//! Copies of what each visit and each walk of the loop leaves, for a gate to read after a step or a
//! prompt unit. They are launches of the chain, so a chain captured with them holds them.

use bloomery_gpu::{DeviceBufferRaw, Gpu, GpuError, GpuModel, copy_row};
use bloomery_gpu_deepseek41::span::{span, span_mut};
use cuda_core::{CudaStream, DeviceBuffer};

use crate::body::Body;
use crate::ffn::N_USED;
use crate::prefill::T_MAX;

const WHAT: &str = "glm_loop taps";

/// The armed copies, of one row for the step and of a unit's for the prompt batch.
pub(crate) struct Taps {
    /// The rows of the last pass.
    held: usize,
    /// The rows each routed visit's block read, the ones of a dense layer never written.
    ins: Vec<DeviceBuffer<f32>>,
    /// The rows a visit, before a walk's exit.
    outs: Vec<DeviceBuffer<f32>>,
    /// The router's picks of each visit, the ones of a dense layer never written.
    picks: Vec<DeviceBuffer<u32>>,
    /// Each walk's committed row and damp value.
    exits: Vec<DeviceBuffer<f32>>,
    betas: Vec<DeviceBuffer<f32>>,
    /// A unit's lists where the visit ran an indexer; the step's own stay in its stores.
    lists: Vec<Option<DeviceBuffer<u32>>>,
}

/// One row's values, read back.
#[derive(Clone, Debug)]
pub struct StepTaps {
    /// The row each routed visit's block read, so `outs` less it is the visit's expert sum; empty on a
    /// dense layer's.
    pub ins: Vec<Vec<f32>>,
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
    /// Copies for passes of up to `rows` rows of `n` values, with the lists of the visits `listed`
    /// names, `top_k` cells a row.
    fn new(
        stream: &CudaStream,
        (visits, walks): (usize, usize),
        (rows, n): (usize, usize),
        (listed, top_k): (&[bool], usize),
    ) -> Result<Taps, GpuError> {
        let floats = |count: usize, len: usize| {
            (0..count)
                .map(|_| DeviceBuffer::zeroed(stream, len))
                .collect::<Result<Vec<DeviceBuffer<f32>>, _>>()
        };
        Ok(Taps {
            held: 0,
            ins: floats(visits, rows * n)?,
            outs: floats(visits, rows * n)?,
            picks: (0..visits)
                .map(|_| DeviceBuffer::zeroed(stream, rows * N_USED))
                .collect::<Result<_, _>>()?,
            exits: floats(walks, rows * n)?,
            betas: floats(walks, rows)?,
            lists: listed
                .iter()
                .map(|&own| {
                    own.then(|| DeviceBuffer::zeroed(stream, rows * top_k))
                        .transpose()
                })
                .collect::<Result<_, _>>()?,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        let floats = [&self.ins, &self.outs, &self.exits, &self.betas];
        let words = self.picks.iter().chain(self.lists.iter().flatten());
        floats
            .into_iter()
            .flatten()
            .map(DeviceBuffer::num_bytes)
            .sum::<usize>()
            + words.map(DeviceBuffer::num_bytes).sum::<usize>()
    }

    /// The `m` rows of `n` values routed visit `k`'s block reads.
    pub(crate) fn block_in(
        &mut self,
        stream: &CudaStream,
        (k, m, n): (usize, usize, usize),
        x1: &DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        copy_row(stream, x1, &mut self.ins[k], m * n)
    }

    /// Visit `k`'s `m` rows of `n` values, and the router's picks where its layer routes.
    pub(crate) fn visit(
        &mut self,
        stream: &CudaStream,
        (k, m, n): (usize, usize, usize),
        out: &DeviceBuffer<f32>,
        picks: Option<&DeviceBuffer<u32>>,
    ) -> Result<(), GpuError> {
        self.held = m;
        copy_row(stream, out, &mut self.outs[k], m * n)?;
        match picks {
            Some(ids) => self.picks(stream, (k, m), ids),
            None => Ok(()),
        }
    }

    /// The router's picks of visit `k`'s `m` rows.
    pub(crate) fn picks(
        &mut self,
        stream: &CudaStream,
        (k, m): (usize, usize),
        ids: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let ids = span(WHAT, ids, 0, m * N_USED)?;
        Ok(
            span_mut(WHAT, &mut self.picks[k], 0, m * N_USED)?
                .copy_from_device_raw(&ids, stream)?,
        )
    }

    /// Visit `k`'s lists of a unit's `m` rows.
    pub(crate) fn list(
        &mut self,
        stream: &CudaStream,
        (k, cells): (usize, usize),
        lists: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let Some(own) = self.lists.get_mut(k).and_then(Option::as_mut) else {
            return Ok(());
        };
        let lists = span(WHAT, lists, 0, cells)?;
        Ok(span_mut(WHAT, own, 0, cells)?.copy_from_device_raw(&lists, stream)?)
    }

    /// Walk `cycle`'s damp values and committed rows, `m` of `n` values.
    pub(crate) fn exit(
        &mut self,
        stream: &CudaStream,
        (cycle, m, n): (usize, usize, usize),
        (beta, out): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
    ) -> Result<(), GpuError> {
        copy_row(stream, beta, &mut self.betas[cycle], m)?;
        copy_row(stream, out, &mut self.exits[cycle], m * n)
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
            let row = (1, body.sh.hidden);
            Some(Taps::new(gpu.stream(), (visits, walks), row, (&[], 0))?)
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
        let (mut ins, mut picks, mut lists) = (Vec::new(), Vec::new(), Vec::new());
        for (k, v) in self.visits.iter().enumerate() {
            let l = v.layer as usize;
            if self.kinds[l].host_leg() {
                ins.push(taps.ins[k].to_host_vec(stream)?);
                picks.push(ascending(&taps.picks[k], N_USED)?);
            } else {
                ins.push(Vec::new());
                picks.push(Vec::new());
            }
            let own = self.stores[l].index.as_ref().filter(|_| v.pass == 0);
            lists.push(own.map(|i| ascending(&i.list, listed)).transpose()?);
        }
        Ok(StepTaps {
            ins,
            outs: rows(&taps.outs)?,
            picks,
            betas: self.step_betas(gpu)?,
            exits: rows(&taps.exits)?,
            lists,
        })
    }

    /// The stored layer of each routed visit, in the walk's order.
    #[must_use]
    pub fn routed_visits(&self) -> Vec<usize> {
        let layers = self.visits.iter().map(|v| v.layer as usize);
        layers.filter(|&l| self.kinds[l].host_leg()).collect()
    }

    /// The experts each routed visit picked, `N_USED` a row, over the rows of the last step or, with
    /// `unit`, of the last prompt unit: the routed visits alone, in the walk's order. Blocking.
    ///
    /// # Errors
    /// By name: taps that are not armed, and armed ones no pass has written since.
    pub fn picks(&self, gpu: &Gpu, unit: bool) -> Result<Vec<Vec<u32>>, GpuError> {
        let taps = match (unit, self.unit_taps.as_ref()) {
            (false, _) => self.armed()?,
            (true, Some(taps)) => taps,
            (true, None) => {
                return Err(GpuError::State {
                    what: WHAT,
                    missing: "armed unit taps (Body::arm_unit_taps)",
                });
            }
        };
        if taps.held == 0 {
            return Err(GpuError::State {
                what: WHAT,
                missing: "a pass that wrote the armed taps (a step writes them under StepMode::Eager alone)",
            });
        }
        let routed = |v: &&models::Visit| self.kinds[v.layer as usize].host_leg();
        let visits = self.visits.iter().zip(&taps.picks);
        visits
            .filter(|(v, _)| routed(v))
            .map(|(_, ids)| Ok(span(WHAT, ids, 0, taps.held * N_USED)?.to_host_vec(gpu.stream())?))
            .collect()
    }

    /// Arm or disarm the taps of `m`'s prompt units, which hold the rows of the last unit fed.
    ///
    /// # Errors
    /// A device allocation's.
    pub fn arm_unit_taps(m: &mut GpuModel<Body>, on: bool) -> Result<(), GpuError> {
        let (gpu, _, body) = m.body_parts(WHAT)?;
        let (visits, walks) = (body.visits.len(), body.looped.gates.len());
        let listed: Vec<bool> = body
            .visits
            .iter()
            .map(|v| v.pass == 0 && body.stores[v.layer as usize].index.is_some())
            .collect();
        body.unit_taps = if on {
            let rows = (T_MAX, body.sh.hidden);
            let lists = (listed.as_slice(), body.sh.top_k);
            Some(Taps::new(gpu.stream(), (visits, walks), rows, lists)?)
        } else {
            None
        };
        Ok(())
    }

    /// Of the last prompt unit, which started at position `first`: every row's damp value of each
    /// walk, and the tapped values and lists of the rows `rows` names. Blocking.
    ///
    /// # Errors
    /// Taps that are not armed and a row past the unit, by name.
    pub fn unit_taps(
        &self,
        gpu: &Gpu,
        first: u32,
        rows: &[usize],
    ) -> Result<(Vec<Vec<f32>>, Vec<StepTaps>), GpuError> {
        let taps = self.unit_taps.as_ref().ok_or(GpuError::State {
            what: WHAT,
            missing: "armed unit taps (Body::arm_unit_taps)",
        })?;
        let (stream, n, top_k) = (gpu.stream(), self.sh.hidden, self.sh.top_k);
        if let Some(r) = rows.iter().find(|&&r| r >= taps.held) {
            return Err(GpuError::shape(
                WHAT,
                format!("row {r} of a unit of {}", taps.held),
            ));
        }
        let betas = taps
            .betas
            .iter()
            .map(|b| Ok(span(WHAT, b, 0, taps.held)?.to_host_vec(stream)?))
            .collect::<Result<Vec<_>, GpuError>>()?;
        let row_of = |b: &DeviceBuffer<f32>, r: usize| {
            Ok::<_, GpuError>(span(WHAT, b, r * n, n)?.to_host_vec(stream)?)
        };
        let ascending = |b: &DeviceBuffer<u32>, (at, len): (usize, usize)| {
            let mut ids = span(WHAT, b, at, len)?.to_host_vec(stream)?;
            ids.sort_unstable();
            Ok::<_, GpuError>(ids)
        };
        let mut out = Vec::with_capacity(rows.len());
        for &r in rows {
            let listed = (first as usize + r + 1).min(top_k);
            let mut one = StepTaps {
                ins: Vec::new(),
                outs: Vec::new(),
                picks: Vec::new(),
                betas: betas.iter().map(|b| b[r]).collect(),
                exits: Vec::new(),
                lists: Vec::new(),
            };
            for (k, v) in self.visits.iter().enumerate() {
                one.outs.push(row_of(&taps.outs[k], r)?);
                if self.kinds[v.layer as usize].host_leg() {
                    one.ins.push(row_of(&taps.ins[k], r)?);
                    one.picks
                        .push(ascending(&taps.picks[k], (r * N_USED, N_USED))?);
                } else {
                    one.ins.push(Vec::new());
                    one.picks.push(Vec::new());
                }
                let own = taps.lists[k].as_ref();
                one.lists
                    .push(own.map(|b| ascending(b, (r * top_k, listed))).transpose()?);
            }
            for exit in &taps.exits {
                one.exits.push(row_of(exit, r)?);
            }
            out.push(one);
        }
        Ok((betas, out))
    }

    /// Every store's name and the bytes a later step may read once `pos` positions are held: a layer's
    /// cache rows, their latents in [`Body::latent_kv`]'s form, and index keys by position, and behind a
    /// looped layer's the ring rows of the window.
    /// Blocking.
    ///
    /// # Errors
    /// Positions past the context, by name.
    pub fn store_rows(&self, gpu: &Gpu, pos: usize) -> Result<Vec<(String, Vec<u16>)>, GpuError> {
        if pos > self.sh.ctx {
            return Err(GpuError::shape(
                WHAT,
                format!("{pos} positions of a context of {}", self.sh.ctx),
            ));
        }
        let mut out = Vec::new();
        for (l, st) in self.stores.iter().enumerate() {
            let (all, n) = (st.latent.buf().to_host_vec(gpu.stream())?, st.latent.cols());
            out.push((format!("blk.{l}.latent"), all[..pos * n].to_vec()));
            if self.looped.layers.contains(&l) {
                let window = pos.saturating_sub(self.sh.window)..pos;
                let rows = window.flat_map(|q| {
                    let at = self.sh.ring.row(q as u32) as usize * n;
                    all[at..at + n].iter().copied()
                });
                out.push((format!("blk.{l}.ring"), rows.collect()));
            }
            if let Some(index) = &st.index {
                let keys = index.keys.buf().to_host_vec(gpu.stream())?;
                let held = keys[..pos * index.keys.cols()].to_vec();
                out.push((format!("blk.{l}.index_keys"), held));
            }
        }
        Ok(out)
    }
}
