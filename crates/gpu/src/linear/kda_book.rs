//! What a body with KDA layers holds beside their weights, whatever its family: each layer's
//! recurrent store on one lane ([`KdaStore`]) with the lane word every launch reads ([`Lane`]), the
//! rows between a layer's launches ([`KdaRows`]), and a batch's projections over the typed sites
//! ([`UnitKda`]). [`step`] and [`unit`] run a layer's rows over them.
//!
//! A store is one lane of the `[heads][128][128]` f32 state, the ring of the last
//! [`RING_ROWS`](crate::linear::RING_ROWS) positions' q, k and v inputs, and the lane's stamp, which
//! the delta launch checks against the position it stands at: a store a reset missed, or rows out of
//! order, raise the fault word instead of reading another position's state. It does not grow with
//! the context, and it holds the last position only: a sequence goes back to an earlier one through a
//! copy taken there.

use crate::arch::hybrid::{Acts, GqaCx};
use crate::arch::site_rows::{SiteRows, UnitSites};
use crate::heads_gemm::{HeadRowsCopy, HeadRowsKernels};
use crate::linear::kda_records::Stamped;
use crate::linear::kda_sites::{self, KdaSites};
use crate::linear::mixer_kda::{self, KdaBufs, KdaDims, KdaIn, KdaProj, KdaState};
use crate::linear::{HEAD, LinearKernels, LinearShape};
use crate::recur::RecStore;
use crate::{Gpu, GpuError};
use cuda_core::{CudaStream, DeviceBuffer};

/// What the refusals of this file name.
const WHAT: &str = "kda_book";

/// One KDA layer's recurrent store ([module doc](self)).
pub struct KdaStore(RecStore);

impl KdaStore {
    /// A zeroed store at `shape`, stamped at position 0. Load-time only.
    pub fn new(stream: &CudaStream, shape: LinearShape) -> Result<KdaStore, GpuError> {
        Ok(KdaStore(RecStore::stamped(stream, shape.lens(1), 1)?))
    }

    /// Back to a fresh store in place: the state and the ring zero, the stamp at position 0. A
    /// captured chain keeps its addresses. Never inside a capture.
    pub fn clear(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        self.0.clear(stream)?;
        self.0.restamp(stream)
    }

    /// The stamp at position `at`, where a copy put back into the state and the ring was taken.
    /// Never inside a capture.
    pub fn stand_at(&mut self, stream: &CudaStream, at: u32) -> Result<(), GpuError> {
        self.0.restamp_at(stream, 0, at)
    }

    /// The state and the ring: what a copy of the store holds, the stamp being its position.
    #[must_use]
    pub fn parts(&self) -> [&DeviceBuffer<f32>; 2] {
        [&self.0.state, &self.0.ring]
    }

    /// [`KdaStore::parts`], to write a copy back into.
    pub fn parts_mut(&mut self) -> [&mut DeviceBuffer<f32>; 2] {
        [&mut self.0.state, &mut self.0.ring]
    }

    /// The store's state and stamp beside its conv ring, for the launches of a verify that keeps its rows
    /// as records ([`kda_records`](super::kda_records)).
    pub fn stamped(&mut self) -> Result<(Stamped<'_>, &mut DeviceBuffer<f32>), GpuError> {
        let RecStore {
            state, ring, stamp, ..
        } = &mut self.0;
        let stamp = stamp
            .as_mut()
            .ok_or(GpuError::state(WHAT, "the store's stamps"))?;
        Ok((Stamped { state, stamp }, ring))
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        self.0.bytes()
    }
}

/// The lane word every KDA layer's launch reads: lane 0, the only lane. One word serves every layer.
pub struct Lane(DeviceBuffer<u32>);

impl Lane {
    /// The word at lane 0. Load-time only.
    pub fn new(stream: &CudaStream) -> Result<Lane, GpuError> {
        Ok(Lane(DeviceBuffer::from_host(stream, &[0u32])?))
    }

    /// The store a layer's rows run on, in place on lane 0.
    pub fn state<'a>(&'a self, store: &'a mut KdaStore) -> Result<KdaState<'a>, GpuError> {
        let RecStore {
            state,
            ring,
            lanes,
            stamp,
            ..
        } = &mut store.0;
        let stamp = stamp
            .as_mut()
            .ok_or(GpuError::state(WHAT, "the store's stamps"))?;
        Ok(KdaState {
            state,
            stamp,
            ring,
            lane: &self.0,
            lanes: *lanes,
            each: false,
            row: 0,
        })
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        self.0.num_bytes()
    }
}

/// The rows between the launches of one KDA layer, for a rule without a write gate.
pub struct KdaRows {
    xn: DeviceBuffer<f32>,
    qkv: DeviceBuffer<f32>,
    fa: DeviceBuffer<f32>,
    ga: DeviceBuffer<f32>,
    beta_raw: DeviceBuffer<f32>,
    f: DeviceBuffer<f32>,
    z: DeviceBuffer<f32>,
    conv: DeviceBuffer<f32>,
    beta: DeviceBuffer<f32>,
    decay: DeviceBuffer<f32>,
    o: DeviceBuffer<f32>,
    gated: DeviceBuffer<f32>,
}

impl KdaRows {
    /// The values a row takes across the buffers, a batch's stage of q, k and v ([`kda_stage`])
    /// beside them: what a plan counts, times 4 bytes and the rows.
    #[must_use]
    pub fn values(d: &KdaDims) -> [usize; 2] {
        let (v, joined) = (d.shape.n_v * HEAD, d.shape.channels());
        [
            d.embd + 2 * joined + 2 * HEAD + 2 * d.shape.n_v + 5 * v,
            joined,
        ]
    }

    /// The buffers of up to `rows` rows. Load-time only.
    pub fn new(stream: &CudaStream, d: &KdaDims, rows: usize) -> Result<KdaRows, GpuError> {
        let z = |n: usize| DeviceBuffer::zeroed(stream, rows * n);
        let (v, joined) = (d.shape.n_v * HEAD, d.shape.channels());
        Ok(KdaRows {
            xn: z(d.embd)?,
            qkv: z(joined)?,
            fa: z(HEAD)?,
            ga: z(HEAD)?,
            beta_raw: z(d.shape.n_v)?,
            f: z(v)?,
            z: z(v)?,
            conv: z(joined)?,
            beta: z(d.shape.n_v)?,
            decay: z(v)?,
            o: z(v)?,
            gated: z(v)?,
        })
    }

    /// The buffers lent to one layer's launches over the rows `x` at positions `pos`, its update into
    /// `out`.
    pub fn lend<'a>(
        &'a mut self,
        (x, pos): (&'a DeviceBuffer<f32>, &'a DeviceBuffer<u32>),
        out: &'a mut DeviceBuffer<f32>,
    ) -> KdaBufs<'a> {
        KdaBufs {
            x,
            pos,
            xn: &mut self.xn,
            qkv: &mut self.qkv,
            fa: &mut self.fa,
            ga: &mut self.ga,
            beta_raw: &mut self.beta_raw,
            write_raw: None,
            f: &mut self.f,
            z: &mut self.z,
            conv: &mut self.conv,
            beta: &mut self.beta,
            decay: &mut self.decay,
            o: &mut self.o,
            gated: &mut self.gated,
            out,
        }
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        [
            &self.xn,
            &self.qkv,
            &self.fa,
            &self.ga,
            &self.beta_raw,
            &self.f,
            &self.z,
            &self.conv,
            &self.beta,
            &self.decay,
            &self.o,
            &self.gated,
        ]
        .into_iter()
        .map(DeviceBuffer::num_bytes)
        .sum()
    }
}

/// A delta layer's projections over a batch's rows: every site that reads the normed row in one call
/// ([`KdaSites::batch_input`]), q, k and v into `stage`'s three runs, then laid into the joined rows by a
/// copy each.
pub struct UnitKda<'a, 'u> {
    pub rows: &'u mut UnitSites<'a>,
    pub sites: &'u KdaSites,
    pub dims: &'u KdaDims,
    pub copy: &'u HeadRowsKernels,
    /// The projections of q, k and v, `m` rows each of its width.
    pub stage: &'u mut [DeviceBuffer<f32>; 3],
}

/// The values of a batch's stage of one of q, k and v.
pub fn kda_stage(
    stream: &CudaStream,
    d: &KdaDims,
    rows: usize,
) -> Result<[DeviceBuffer<f32>; 3], GpuError> {
    let [q, k, v] = KdaSites::joined_widths(d.shape);
    let z = |n: usize| DeviceBuffer::zeroed(stream, rows * n);
    Ok([z(q)?, z(k)?, z(v)?])
}

impl KdaProj for UnitKda<'_, '_> {
    fn input(
        &mut self,
        gpu: &Gpu,
        l: usize,
        m: usize,
        xn: &DeviceBuffer<f32>,
        y: KdaIn<'_>,
    ) -> Result<(), GpuError> {
        let KdaIn {
            qkv,
            fa,
            ga,
            beta_raw,
            f,
            z,
            ..
        } = y;
        let (rows, widths) = (&mut *self.rows, KdaSites::joined_widths(self.dims.shape));
        let channels: usize = widths.iter().sum();
        self.sites.batch_input(
            self.dims.shape,
            (self.stage, beta_raw),
            ((f, fa), (z, ga)),
            |x, outs| rows.project((l, m), x.unwrap_or(xn), outs),
        )?;
        let mut at = 0;
        for (part, width) in self.stage.iter().zip(widths) {
            self.copy.enqueue_copy(
                gpu.stream(),
                HeadRowsCopy {
                    x: part,
                    x_stride: width,
                    x_off: 0,
                    y: &mut *qkv,
                    y_stride: channels,
                    y_off: at,
                    rows: m,
                    width,
                },
            )?;
            at += width;
        }
        Ok(())
    }

    fn output(
        &mut self,
        _gpu: &Gpu,
        l: usize,
        m: usize,
        gated: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (site, rows) = (self.sites.output_site(), self.dims.embd);
        self.rows.project((l, m), gated, &mut [(site, rows, out)])
    }
}

/// A step's row of one KDA layer ([`kda_sites::step`]): `at` its index, its one row and its widths.
pub fn step(
    (cx, acts): (&GqaCx<'_>, &mut Acts),
    k: &LinearKernels,
    (sites, (l, m, d)): (&KdaSites, (usize, usize, &KdaDims)),
    st: KdaState<'_>,
    bufs: KdaBufs<'_>,
) -> Result<(), GpuError> {
    if m != 1 {
        return Err(GpuError::shape(
            WHAT,
            format!("layer {l}: a step of {m} rows"),
        ));
    }
    kda_sites::step(cx, k, acts, sites, (l, d), st, bufs)
}

/// A batch's `m` rows of one KDA layer in position order: the step's launches over the wide
/// projections ([`UnitKda`]), `stage` q, k and v's ([`kda_stage`]).
pub fn unit(
    rows: &mut UnitSites<'_>,
    k: &LinearKernels,
    (copy, stage): (&HeadRowsKernels, &mut [DeviceBuffer<f32>; 3]),
    (sites, (l, m, d)): (&KdaSites, (usize, usize, &KdaDims)),
    st: KdaState<'_>,
    bufs: KdaBufs<'_>,
) -> Result<(), GpuError> {
    let gpu = rows.gpu;
    let vecs = sites.vecs(rows.what, rows.w)?;
    let mut proj = UnitKda {
        rows,
        sites,
        dims: d,
        copy,
        stage,
    };
    mixer_kda::enqueue(gpu, gpu.stream(), k, &mut proj, (l, m, d), &vecs, st, bufs)
}
