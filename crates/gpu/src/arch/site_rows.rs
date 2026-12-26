//! Rows of a layer through its typed sites, one or many at a time, behind one interface: a mixer
//! written over [`SiteRows`] runs a step's row and a prompt batch's rows by the same launches of its
//! own, and only the projections differ.
//!
//! - [`StepSites`]: one row, each site its gemv ([`Site::project`]), the sites of one normed row over
//!   one q8_1 form of it, which the norm's launch writes where a site reads it;
//! - [`ColSites`]: a verify's few rows, each site the step's gemv with the rows as its columns, so its
//!   weights are read once and every row is the step's bit for bit ([`crate::arch::rows_kit`]);
//! - [`UnitSites`]: up to the rows it was made for, each site one GEMM on the batch's one-expert table
//!   ([`project_wide`]), the sites of one input over one quantization.
//!
//! Outputs are token-major. The importance collector is fed each site's input here, once a launch.

use crate::arch::hybrid::{Acts, GqaCx, Site, WideCx, project_wide, wide_acts_at};
use crate::arch::rows_kit::{RowsKit, collect_rows, has_columns, kgemv_rows, project_rows};
use crate::fused::FusedKernels;
use crate::gemm::{Gemm32Kernels, GemmKernels, GemmRoute};
use crate::site::{Form, WideActs, WideKernels};
use crate::weights::Weights;
use crate::{Gpu, GpuError};
use cuda_core::DeviceBuffer;

/// A site, its outputs a row and where they land.
pub type SiteOut<'s, 'y> = (&'s Site, usize, &'y mut DeviceBuffer<f32>);

/// `m` rows of layer `l` through sites that read one input.
pub trait SiteRows {
    /// `y = rms_norm(x)` under the gain named `gain`, then each of `outs` over `y`.
    fn normed(
        &mut self,
        at: (usize, usize),
        x: &DeviceBuffer<f32>,
        gain: &str,
        y: &mut DeviceBuffer<f32>,
        outs: &mut [SiteOut<'_, '_>],
    ) -> Result<(), GpuError>;

    /// Each of `outs` over the rows `x`.
    fn project(
        &mut self,
        at: (usize, usize),
        x: &DeviceBuffer<f32>,
        outs: &mut [SiteOut<'_, '_>],
    ) -> Result<(), GpuError>;
}

/// The collector's hook for a site whose launch does not feed it itself.
fn collect(gpu: &Gpu, t: &Site, x: &DeviceBuffer<f32>, m: usize) -> Result<(), GpuError> {
    match crate::imatrix::collector() {
        Some(c) => c.feed_dense(gpu, t.name(), x, (m, t.k())),
        None => Ok(()),
    }
}

/// The width the sites of `outs` read, one for all of them.
fn width(what: &'static str, outs: &[SiteOut<'_, '_>]) -> Result<usize, GpuError> {
    let k = outs.first().map_or(0, |o| o.0.k());
    match outs.iter().find(|o| o.0.k() != k) {
        Some((t, ..)) => Err(GpuError::shape(
            what,
            format!(
                "sites of one input read one width: {} reads {}, not {k}",
                t.name(),
                t.k()
            ),
        )),
        None => Ok(k),
    }
}

/// One row at a time ([module doc](self)).
pub struct StepSites<'a> {
    pub cx: GqaCx<'a>,
    pub acts: &'a mut Acts,
    pub fused: &'a FusedKernels,
}

impl StepSites<'_> {
    fn one(&self, (l, m): (usize, usize)) -> Result<(), GpuError> {
        if m == 1 {
            return Ok(());
        }
        Err(GpuError::shape(
            self.cx.what,
            format!("layer {l}: {m} rows through the step's gemvs"),
        ))
    }
}

impl SiteRows for StepSites<'_> {
    fn normed(
        &mut self,
        at: (usize, usize),
        x: &DeviceBuffer<f32>,
        gain: &str,
        y: &mut DeviceBuffer<f32>,
        outs: &mut [SiteOut<'_, '_>],
    ) -> Result<(), GpuError> {
        self.one(at)?;
        let (cx, l) = (&self.cx, at.0);
        let (gpu, stream) = (cx.gpu, cx.gpu.stream());
        let k = width(cx.what, outs)?;
        let gain = cx.w.f32_buf(cx.what, gain)?;
        let packed = outs.iter().any(|o| o.0.reads() == Form::Q8x128);
        if packed {
            let act = self.acts.q8_1_at(cx.what, k, 1)?;
            let fault = gpu.layer_sink(l)?;
            self.fused
                .enqueue_norm_quant(stream, x, gain, cx.eps, act, y, fault)?;
        } else {
            gpu.elem()
                .enqueue_rms_norm(stream, x, gain, cx.eps, k, 1, y)?;
        }
        for (t, _, out) in outs.iter_mut() {
            if t.reads() == Form::Q8x128 {
                collect(gpu, t, y, 1)?;
                let act = self.acts.q8_1_at(cx.what, k, 1)?;
                t.kgemv(cx, act, l, out)?;
            } else {
                t.project(cx, self.acts, l, y, out)?;
            }
        }
        Ok(())
    }

    fn project(
        &mut self,
        at: (usize, usize),
        x: &DeviceBuffer<f32>,
        outs: &mut [SiteOut<'_, '_>],
    ) -> Result<(), GpuError> {
        self.one(at)?;
        for (t, _, out) in outs.iter_mut() {
            t.project(&self.cx, self.acts, at.0, x, out)?;
        }
        Ok(())
    }
}

/// What a batch's projections keep between launches: each input width's quantized forms and the
/// one-expert table. Made once at the load, for launches of at most `rows` rows.
pub struct UnitForms {
    wide: Vec<(usize, WideActs)>,
    route: GemmRoute,
    /// The columns the table was last filled for.
    filled: usize,
    rows: usize,
    gemm: GemmKernels,
}

impl UnitForms {
    /// The forms the types of `sites` read, by width. Load-time only.
    pub fn new<'s>(
        gpu: &Gpu,
        sites: impl Iterator<Item = &'s Site> + Clone,
        rows: usize,
    ) -> Result<UnitForms, GpuError> {
        let stream = gpu.stream();
        let mut widths: Vec<usize> = sites.clone().map(Site::k).collect();
        widths.sort_unstable();
        widths.dedup();
        Ok(UnitForms {
            wide: widths
                .into_iter()
                .map(|k| Ok((k, wide_acts_at(stream, sites.clone(), (rows, k))?)))
                .collect::<Result<_, GpuError>>()?,
            route: GemmRoute::new(stream, rows, 1)?,
            filled: 0,
            rows,
            gemm: GemmKernels::load(gpu.context())?,
        })
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        self.wide.iter().map(|w| w.1.bytes()).sum::<usize>() + self.route.bytes()
    }
}

/// A verify's rows, 1 to [`PASS_ROWS`](crate::linear::PASS_ROWS) ([module doc](self)).
pub struct ColSites<'a, 'k> {
    pub cx: GqaCx<'a>,
    /// The one-row forms, and those of every width of rows a call takes
    /// ([`add_row_forms`](crate::arch::rows_kit::add_row_forms)).
    pub acts: &'a mut Acts,
    pub kit: RowsKit<'k>,
}

impl SiteRows for ColSites<'_, '_> {
    fn normed(
        &mut self,
        (l, m): (usize, usize),
        x: &DeviceBuffer<f32>,
        gain: &str,
        y: &mut DeviceBuffer<f32>,
        outs: &mut [SiteOut<'_, '_>],
    ) -> Result<(), GpuError> {
        let k = width(self.cx.what, outs)?;
        let gain = self.cx.w.f32_buf(self.cx.what, gain)?;
        let (stream, elem) = (self.cx.gpu.stream(), self.cx.gpu.elem());
        elem.enqueue_rms_norm(stream, x, gain, self.cx.eps, k, m, y)?;
        self.project((l, m), y, outs)
    }

    fn project(
        &mut self,
        (l, m): (usize, usize),
        x: &DeviceBuffer<f32>,
        outs: &mut [SiteOut<'_, '_>],
    ) -> Result<(), GpuError> {
        let (cx, k) = (&self.cx, width(self.cx.what, outs)?);
        let shared = |t: &Site| m > 1 && t.reads() == Form::Q8x128 && has_columns(t);
        if outs.iter().any(|o| shared(o.0)) {
            let act = self.acts.q8_1_at(cx.what, k, m)?;
            cx.gpu.enqueue_quantize_q8_1_layer(x, act, l)?;
            for (t, rows, y) in outs.iter_mut().filter(|o| shared(o.0)) {
                collect_rows(cx, t, x, m)?;
                kgemv_rows(cx, &mut self.kit, (t, *rows), act, l, y)?;
            }
        }
        for (t, rows, y) in outs.iter_mut().filter(|o| !shared(o.0)) {
            project_rows(cx, &mut self.kit, self.acts, (l, m), (t, *rows), x, y)?;
        }
        Ok(())
    }
}

/// A batch's rows ([module doc](self)).
pub struct UnitSites<'a> {
    pub what: &'static str,
    pub gpu: &'a Gpu,
    pub w: &'a Weights,
    pub g32: &'a Gemm32Kernels,
    pub eps: f32,
    pub forms: &'a mut UnitForms,
}

impl SiteRows for UnitSites<'_> {
    fn normed(
        &mut self,
        (l, m): (usize, usize),
        x: &DeviceBuffer<f32>,
        gain: &str,
        y: &mut DeviceBuffer<f32>,
        outs: &mut [SiteOut<'_, '_>],
    ) -> Result<(), GpuError> {
        let k = width(self.what, outs)?;
        let gain = self.w.f32_buf(self.what, gain)?;
        let (stream, elem) = (self.gpu.stream(), self.gpu.elem());
        elem.enqueue_rms_norm(stream, x, gain, self.eps, k, m, y)?;
        self.project((l, m), y, outs)
    }

    fn project(
        &mut self,
        (l, m): (usize, usize),
        x: &DeviceBuffer<f32>,
        outs: &mut [SiteOut<'_, '_>],
    ) -> Result<(), GpuError> {
        let k = width(self.what, outs)?;
        let UnitForms {
            wide,
            route,
            filled,
            rows,
            gemm,
        } = &mut *self.forms;
        if m == 0 || m > *rows {
            return Err(GpuError::shape(
                self.what,
                format!("layer {l}: {m} rows through forms made for 1 to {rows}"),
            ));
        }
        if *filled != m {
            // The table is a function of the columns alone and no layer's: a fault of it names none.
            let sink = self.gpu.unlabelled_sink();
            gemm.enqueue_route_dense(self.gpu.stream(), m, route, sink)?;
            *filled = m;
        }
        let acts = wide.iter_mut().find(|w| w.0 == k).ok_or_else(|| {
            GpuError::shape(self.what, format!("no wide forms of inputs of {k} values"))
        })?;
        for (t, ..) in outs.iter() {
            collect(self.gpu, t, x, m)?;
        }
        let cx = WideCx {
            what: self.what,
            gpu: self.gpu,
            w: self.w,
            wk: WideKernels {
                gemm,
                g32: Some(self.g32),
            },
            m,
        };
        project_wide(&cx, (&mut acts.1, route), l, x, outs)
    }
}
