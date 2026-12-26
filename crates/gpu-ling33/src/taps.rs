//! Copies of what each layer of a pass leaves, for a gate to read after a step or a prompt unit. They are
//! launches of the chain, so a chain captured with them holds them.

use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::{DeviceBufferRaw, Gpu, GpuError, GpuModel, Window, WindowMut};
use cuda_core::{CudaStream, DeviceBuffer, DeviceCopy};
use model::arch::ling33::hparams::Kind;

use crate::body::Body;
use crate::mix::Store;
use crate::prefill::T_MAX;

const WHAT: &str = "ling33 taps";
/// The bytes of a tapped cell, f32 or u32.
const WORD: usize = 4;

/// The armed copies, of one row for the step and of a unit's for the prompt batch.
pub(crate) struct Taps {
    /// The rows of the last pass.
    held: usize,
    /// The values of a row, the picks of a routed row and the cells of a list.
    widths: (usize, usize, usize),
    layers: Vec<LayerTaps>,
}

struct LayerTaps {
    /// The mixer's update, then the row as the layer left it; none where the picks alone are kept.
    rows: Option<[DeviceBuffer<f32>; 2]>,
    /// The router's picks; none of a dense layer.
    picks: Option<DeviceBuffer<u32>>,
    /// A latent layer's lists; none where the picks alone are kept.
    lists: Option<DeviceBuffer<u32>>,
}

/// What the armed copies keep of a layer.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Keep {
    /// Everything a [`RowTaps`] holds.
    Rows,
    /// The router's picks, for a run beside a full card: a unit's rows of every layer are over a GB.
    Picks,
}

/// One row's values, read back, a layer each.
#[derive(Clone, Debug, Default)]
pub struct RowTaps {
    /// The mixer's update.
    pub mixed: Vec<Vec<f32>>,
    /// The row after the layer.
    pub outs: Vec<Vec<f32>>,
    /// The experts a routed layer picked, ascending; empty on a dense layer.
    pub picks: Vec<Vec<u32>>,
    /// The cache rows a latent layer's list names, ascending.
    pub lists: Vec<Option<Vec<u32>>>,
}

/// `n` cells of `from`, whole, over `to`'s from cell `at`.
fn put<T: DeviceCopy>(
    stream: &CudaStream,
    from: &DeviceBuffer<T>,
    to: &mut DeviceBuffer<T>,
    (at, n): (usize, usize),
) -> Result<(), GpuError> {
    let from = Window::<T>::of(from, 0, n)?;
    WindowMut::of_mut(to, at * WORD, n)?.copy_from_device_raw(&from, stream)?;
    Ok(())
}

impl Taps {
    pub(crate) fn bytes(&self) -> usize {
        let own = |b: &Option<DeviceBuffer<u32>>| b.as_ref().map_or(0, DeviceBuffer::num_bytes);
        self.layers
            .iter()
            .map(|t| {
                let rows = t.rows.iter().flatten().map(DeviceBuffer::num_bytes);
                rows.sum::<usize>() + own(&t.picks) + own(&t.lists)
            })
            .sum()
    }

    /// Layer `l`'s update of the pass's rows from row `t`, `m` of them.
    pub(crate) fn mixed(
        &mut self,
        stream: &CudaStream,
        (l, t, m): (usize, usize, usize),
        rows: &DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let n = self.widths.0;
        match &mut self.layers[l].rows {
            Some([mixed, _]) => put(stream, rows, mixed, (t * n, m * n)),
            None => Ok(()),
        }
    }

    /// Their lists, of a latent layer.
    pub(crate) fn lists(
        &mut self,
        stream: &CudaStream,
        (l, t, m): (usize, usize, usize),
        lists: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let n = self.widths.2;
        match &mut self.layers[l].lists {
            Some(own) => put(stream, lists, own, (t * n, m * n)),
            None => Ok(()),
        }
    }

    /// Layer `l`'s `m` rows as it left them, with the router's picks where the caller has them.
    pub(crate) fn out(
        &mut self,
        stream: &CudaStream,
        (l, m): (usize, usize),
        rows: &DeviceBuffer<f32>,
        picks: Option<&DeviceBuffer<u32>>,
    ) -> Result<(), GpuError> {
        self.held = m;
        if let Some([_, out]) = &mut self.layers[l].rows {
            put(stream, rows, out, (0, m * self.widths.0))?;
        }
        match picks {
            Some(ids) => self.picks(stream, (l, m), ids),
            None => Ok(()),
        }
    }

    /// The router's picks of layer `l`'s `m` rows.
    pub(crate) fn picks(
        &mut self,
        stream: &CudaStream,
        (l, m): (usize, usize),
        ids: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        match &mut self.layers[l].picks {
            Some(own) => put(stream, ids, own, (0, m * self.widths.1)),
            None => Ok(()),
        }
    }
}

impl<R: RouterEntry> Body<R> {
    /// Arm or disarm the taps of `m`'s steps. A captured chain holds the copies it was taken with, so the
    /// caller arms them before the first capture.
    ///
    /// # Errors
    /// A device allocation's.
    pub fn arm_taps(m: &mut GpuModel<Body<R>>, on: bool) -> Result<(), GpuError> {
        let (gpu, _, body) = m.body_parts(WHAT)?;
        body.taps = on.then(|| body.new_taps(gpu, 1, Keep::Rows)).transpose()?;
        Ok(())
    }

    /// Arm the taps of `m`'s steps and of its prompt units for the router's picks alone ([`Body::picks`]).
    ///
    /// # Errors
    /// A device allocation's.
    pub fn arm_picks(m: &mut GpuModel<Body<R>>) -> Result<(), GpuError> {
        let (gpu, _, body) = m.body_parts(WHAT)?;
        body.taps = Some(body.new_taps(gpu, 1, Keep::Picks)?);
        body.unit_taps = Some(body.new_taps(gpu, T_MAX, Keep::Picks)?);
        Ok(())
    }

    /// Arm or disarm the taps of `m`'s prompt units, which hold the rows of the last unit fed.
    ///
    /// # Errors
    /// A device allocation's.
    pub fn arm_unit_taps(m: &mut GpuModel<Body<R>>, on: bool) -> Result<(), GpuError> {
        let (gpu, _, body) = m.body_parts(WHAT)?;
        body.unit_taps = on
            .then(|| body.new_taps(gpu, T_MAX, Keep::Rows))
            .transpose()?;
        Ok(())
    }

    fn new_taps(&self, gpu: &Gpu, rows: usize, keep: Keep) -> Result<Taps, GpuError> {
        let (stream, hidden, listed) = (gpu.stream(), self.hp.n_embd, self.hp.listed());
        let whole = keep == Keep::Rows;
        let floats = || DeviceBuffer::zeroed(stream, rows * hidden);
        let words = |own: bool, n: usize| {
            own.then(|| DeviceBuffer::zeroed(stream, rows * n))
                .transpose()
        };
        let layers = (0..self.mixers.len())
            .map(|l| {
                Ok(LayerTaps {
                    rows: if whole {
                        Some([floats()?, floats()?])
                    } else {
                        None
                    },
                    picks: words(self.kinds[l].host_leg(), R::N_USED)?,
                    lists: words(whole && self.hp.kind(l) == Kind::Csa, listed)?,
                })
            })
            .collect::<Result<_, GpuError>>()?;
        Ok(Taps {
            held: 0,
            widths: (hidden, R::N_USED, listed),
            layers,
        })
    }

    /// The armed taps of the steps or, with `unit`, of the prompt units.
    fn armed(&self, unit: bool) -> Result<&Taps, GpuError> {
        let (taps, missing) = if unit {
            (&self.unit_taps, "armed unit taps (Body::arm_unit_taps)")
        } else {
            (&self.taps, "armed taps (Body::arm_taps)")
        };
        taps.as_ref().ok_or(GpuError::state(WHAT, missing))
    }

    /// The routed layers, ascending: those [`Body::picks`] names.
    #[must_use]
    pub fn routed_layers(&self) -> Vec<usize> {
        let layers = 0..self.kinds.len();
        layers.filter(|&l| self.kinds[l].host_leg()).collect()
    }

    /// The experts each routed layer picked, `R::N_USED` a row in the router's order, over the rows of the
    /// last step or, with `unit`, of the last prompt unit. Blocking.
    ///
    /// # Errors
    /// By name: taps that are not armed, and armed ones no pass has written since.
    pub fn picks(&self, gpu: &Gpu, unit: bool) -> Result<Vec<Vec<u32>>, GpuError> {
        let taps = self.armed(unit)?;
        if taps.held == 0 {
            return Err(GpuError::state(
                WHAT,
                "a pass that wrote the armed taps (a step writes them under StepMode::Eager alone)",
            ));
        }
        let own = taps.layers.iter().filter_map(|t| t.picks.as_ref());
        own.map(|ids| Ok(Window::of(ids, 0, taps.held * R::N_USED)?.to_host_vec(gpu.stream())?))
            .collect()
    }

    /// The rows `rows` of the last step or, with `unit`, of the last prompt unit, whose first position was
    /// `first`. Blocking.
    ///
    /// # Errors
    /// By name: taps that are not armed or keep the picks alone, and a row past the pass.
    pub fn row_taps(
        &self,
        gpu: &Gpu,
        (unit, first): (bool, u32),
        rows: &[usize],
    ) -> Result<Vec<RowTaps>, GpuError> {
        let taps = self.armed(unit)?;
        let (hidden, used, cells) = taps.widths;
        let stream = gpu.stream();
        let floats = |b: &DeviceBuffer<f32>, r: usize| -> Result<Vec<f32>, GpuError> {
            Ok(Window::of(b, r * hidden * WORD, hidden)?.to_host_vec(stream)?)
        };
        let words = |b: &DeviceBuffer<u32>, at: usize, n: usize| -> Result<Vec<u32>, GpuError> {
            Ok(Window::of(b, at * WORD, n)?.to_host_vec(stream)?)
        };
        let mut out = Vec::with_capacity(rows.len());
        for &r in rows {
            if r >= taps.held {
                return Err(GpuError::shape(
                    WHAT,
                    format!("row {r} of a pass of {}", taps.held),
                ));
            }
            let listed = self.hp.listed_at(first as usize + r + 1);
            let mut one = RowTaps::default();
            for t in &taps.layers {
                let [mixed, layer_out] = t.rows.as_ref().ok_or(GpuError::state(
                    WHAT,
                    "taps that keep the rows (Body::arm_picks keeps the picks alone)",
                ))?;
                one.mixed.push(floats(mixed, r)?);
                one.outs.push(floats(layer_out, r)?);
                let ascending = |b: &DeviceBuffer<u32>, at: usize, n: usize| {
                    let mut ids = words(b, at, n)?;
                    ids.sort_unstable();
                    Ok::<_, GpuError>(ids)
                };
                let picks = t.picks.as_ref().map(|b| ascending(b, r * used, used));
                one.picks.push(picks.transpose()?.unwrap_or_default());
                let lists = t.lists.as_ref();
                let lists = lists.map(|b| ascending(b, r * cells, listed));
                one.lists.push(lists.transpose()?);
            }
            out.push(one);
        }
        Ok(out)
    }
}

/// A part of a layer's store as a later step reads it.
pub struct StoreRows {
    pub name: String,
    /// The rows `bits` holds: positions, pools, or one for a state that has none.
    pub rows: usize,
    /// The rows' bits, an f32 as two halves.
    pub bits: Vec<u16>,
}

impl<R: RouterEntry> Body<R> {
    /// What a later step reads of a sequence of `pos` positions: a delta layer's state and conv ring; a latent
    /// layer's cached rows, the raw index rows of the pool not yet complete, and the complete pools' keys.
    /// Blocking.
    ///
    /// # Errors
    /// By name: positions past the context, and a failed read.
    pub fn store_rows(&self, gpu: &Gpu, pos: usize) -> Result<Vec<StoreRows>, GpuError> {
        if pos > self.ctx {
            return Err(GpuError::shape(
                WHAT,
                format!("{pos} positions of a context of {}", self.ctx),
            ));
        }
        let stream = gpu.stream();
        let mut out = Vec::new();
        let mut keep = |name: String, rows: usize, bits: Vec<u16>| {
            out.push(StoreRows { name, rows, bits });
        };
        for (l, store) in self.stores.iter().enumerate() {
            match store {
                Store::Kda(k) => {
                    for (part, b) in ["state", "conv"].into_iter().zip(k.parts()) {
                        let halves = |v: f32| {
                            let v = v.to_bits();
                            [(v & 0xffff) as u16, (v >> 16) as u16]
                        };
                        let bits = b.to_host_vec(stream)?.into_iter().flat_map(halves);
                        keep(format!("blk.{l}.{part}"), 1, bits.collect());
                    }
                }
                Store::Csa { latent, index } => {
                    let (all, n) = (latent.buf().to_host_vec(stream)?, latent.cols());
                    keep(format!("blk.{l}.latent"), pos, all[..pos * n].to_vec());
                    let (raw, n) = (index.ring.buf().to_host_vec(stream)?, index.ring.cols());
                    let (ring, pools) = (raw.len() / n, pos / self.hp.indexer.kpool);
                    let open = pools * self.hp.indexer.kpool..pos;
                    let rows = open.len();
                    let bits = open.flat_map(|q| &raw[q % ring * n..][..n]).copied();
                    keep(format!("blk.{l}.index_raw"), rows, bits.collect());
                    let (keys, n) = (index.pooled.buf().to_host_vec(stream)?, index.pooled.cols());
                    keep(format!("blk.{l}.pools"), pools, keys[..pools * n].to_vec());
                }
            }
        }
        Ok(out)
    }
}
