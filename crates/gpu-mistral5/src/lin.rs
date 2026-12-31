//! A dense projection by the name of its resident weight, `y = W · x` over `m` token-major f32
//! rows: up to [`GEMV_COLS`] tokens the m-column gemv of the weight's resident form
//! ([`site::resident_gemv_cols`]); more the wide GEMM on the pass's one-expert route table
//! ([`site::resident_gemm`]). Every dense site of the block (the latent down and up, the shared
//! expert, the dense sublayer, the stand-in mixers of the gates) goes through here, so a site type
//! the load holds is the common site's. A site that reads quantized rows (Q8_0, a K-quant, an
//! i-quant) and a joined site whose parts the file holds in several types run through
//! [`JoinedSites`], which holds the quantized rows; a load with neither (a checkpoint folder's
//! MXFP8, MXFP6, FP8, BF16 and F32 sites) makes none.

use bloomery_gpu::gemm::{Gemm32Kernels, GemmKernels, GemmRoute};
use bloomery_gpu::joined::{JoinedSites, Joins, WideRows, WideSites, WideUnit};
use bloomery_gpu::site::{self, WideIn, WideKernels};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{FaultSink, Gpu, GpuError};
use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::mistral5::names;

/// Whether `name` is a dense site of a loaded file: neither a routed stack nor the embedding or the
/// head, which their own launches read.
fn is_site(name: &str) -> bool {
    !name.ends_with("_exps.weight") && name != names::token_embd() && name != names::output()
}

/// Tokens the gemv covers; past them the wide GEMM runs.
pub const GEMV_COLS: usize = 8;

/// The GEMM kernels of the wide arm and its one-expert route table for `cap` tokens.
pub struct Lin {
    gemm: GemmKernels,
    g32: Gemm32Kernels,
    route: GemmRoute,
    /// Tokens the route table was last filled for.
    filled: Option<usize>,
    /// The sites that read quantized rows or lie in several weights; `None` in a load with none.
    joined: Option<JoinedSites>,
    /// The same sites of a [`Lin::lent`], whose passes bring the rows ([`Lin::enqueue_over`]).
    lent: Option<WideSites>,
}

impl Lin {
    /// Load the kernels, a route table for up to `cap` tokens and the rows the dense sites of `w`
    /// need, `joins` the joined ones the load holds in several weights. Load-time only.
    pub fn new(gpu: &Gpu, w: &Weights, joins: Joins, cap: usize) -> Result<Lin, GpuError> {
        let sites = w.names().filter(|n| is_site(n));
        Ok(Lin {
            gemm: GemmKernels::load(gpu.context())?,
            g32: Gemm32Kernels::load(gpu.context())?,
            route: GemmRoute::new(gpu.stream(), cap, 1)?,
            filled: None,
            joined: JoinedSites::new(gpu, w, joins, sites, cap)?,
            lent: None,
        })
    }

    /// The wide GEMM over a route table for up to `cap` tokens, for the sites `wide` of other
    /// [`Lin`]s ([`Lin::wide`]): it holds no rows and runs no pass of [`GEMV_COLS`] tokens or
    /// fewer over a site that needs them. Load-time only.
    pub fn lent(gpu: &Gpu, wide: Option<WideSites>, cap: usize) -> Result<Lin, GpuError> {
        Ok(Lin {
            gemm: GemmKernels::load(gpu.context())?,
            g32: Gemm32Kernels::load(gpu.context())?,
            route: GemmRoute::new(gpu.stream(), cap, 1)?,
            filled: None,
            joined: None,
            lent: wide,
        })
    }

    /// Device bytes of the quantized rows and their kernels' tables, 0 in a load with none.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.joined.as_ref().map_or(0, JoinedSites::bytes)
    }

    /// The wide side of the sites that read quantized rows or lie in several weights, for a
    /// [`Lin::lent`]; `None` in a load with none.
    #[must_use]
    pub fn wide(&self) -> Option<&WideSites> {
        match &self.joined {
            Some(j) => Some(j.wide()),
            None => self.lent.as_ref(),
        }
    }

    /// The 32-value GEMM kernels (the router's batch logits read them).
    #[must_use]
    pub fn g32(&self) -> &Gemm32Kernels {
        &self.g32
    }

    /// The grouped GEMM (the routed i-quants' prompt products read it).
    #[must_use]
    pub fn gemm(&self) -> &GemmKernels {
        &self.gemm
    }

    /// Fill the route table for a pass of `m` tokens past [`GEMV_COLS`], once per `m`: one launch
    /// the first time, none after. Asynchronous.
    pub fn prepare(&mut self, gpu: &Gpu, m: usize, fault: FaultSink) -> Result<(), GpuError> {
        if m > GEMV_COLS && self.filled != Some(m) {
            self.gemm
                .enqueue_route_dense(gpu.stream(), m, &mut self.route, fault)?;
            self.filled = Some(m);
        }
        Ok(())
    }

    /// Enqueue `y = W · x` for the resident weight or joined site `name` over `m` rows: one launch
    /// for a site that reads the f32 rows, its quantization beside it for one that does not, and a
    /// joined site's by the part. Past [`GEMV_COLS`] the route table must have been filled for `m`
    /// ([`Lin::prepare`]), else a named refusal. A fault of a quantization raises into `fault`.
    /// Asynchronous, allocation-free.
    pub fn enqueue(
        &self,
        gpu: &Gpu,
        (w, name): (&Weights, &str),
        fault: FaultSink,
        x: &DeviceBuffer<f32>,
        m: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.enqueue_on((gpu, gpu.stream()), (w, name), fault, x, m, y)
    }

    /// [`Lin::enqueue`] of a [`Lin::lent`] past [`GEMV_COLS`] rows: a site that needs them writes its
    /// quantized rows and a joined site's parts into `rows`, which the caller cut for
    /// [`Lin::wide`]'s sites and at least `m` rows. Asynchronous, allocation-free.
    #[allow(
        clippy::too_many_arguments,
        reason = "the card, the site, the sink, the rows, their count, the output and the scratch (rust-quality R8)"
    )]
    pub fn enqueue_over(
        &self,
        gpu: &Gpu,
        (w, name): (&Weights, &str),
        fault: FaultSink,
        x: &DeviceBuffer<f32>,
        m: usize,
        y: &mut DeviceBuffer<f32>,
        rows: Option<&mut WideRows>,
    ) -> Result<(), GpuError> {
        let (Some(wide), Some(rows)) = (&self.lent, rows) else {
            return self.enqueue(gpu, (w, name), fault, x, m, y);
        };
        self.check_filled(m)?;
        let unit = WideUnit {
            gemm: &self.gemm,
            g32: &self.g32,
            route: &self.route,
        };
        wide.enqueue(gpu, &unit, (w, name), fault, x, m, y, rows)
    }

    /// The route table holds a pass of `m` tokens' slots.
    fn check_filled(&self, m: usize) -> Result<(), GpuError> {
        if self.filled == Some(m) {
            return Ok(());
        }
        Err(GpuError::State {
            what: "mistral5::Lin::enqueue",
            missing: "the route table filled for this pass's token count (Lin::prepare)",
        })
    }

    /// [`Lin::enqueue`] on `stream`, ordered by the caller before its readers. The wide GEMM runs
    /// on the card's stream alone: a pass past [`GEMV_COLS`] on another is refused by name.
    pub fn enqueue_on(
        &self,
        (gpu, stream): (&Gpu, &CudaStream),
        (w, name): (&Weights, &str),
        fault: FaultSink,
        x: &DeviceBuffer<f32>,
        m: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let unit = WideUnit {
            gemm: &self.gemm,
            g32: &self.g32,
            route: &self.route,
        };
        if m <= GEMV_COLS {
            if let Some(j) = &self.joined {
                return j.enqueue_on((gpu, stream), &unit, (w, name), fault, x, m, y);
            }
            return site::resident_gemv_cols_on(gpu, stream, None, (w, name), x, m, y);
        }
        if stream.cu_stream() != gpu.stream().cu_stream() {
            return Err(GpuError::shape(
                "mistral5::Lin::enqueue_on",
                format!("{m} rows on a second stream: at most {GEMV_COLS}"),
            ));
        }
        self.check_filled(m)?;
        if let Some(j) = &self.joined {
            return j.enqueue_on((gpu, stream), &unit, (w, name), fault, x, m, y);
        }
        if self.lent.is_some() {
            return Err(GpuError::State {
                what: "mistral5::Lin::enqueue_on",
                missing: "the rows a lent pass brings (Lin::enqueue_over)",
            });
        }
        let kernels = WideKernels {
            gemm: &self.gemm,
            g32: Some(&self.g32),
        };
        let input = WideIn {
            q128: None,
            q32: None,
            f32: Some(x),
        };
        site::resident_gemm(gpu, &kernels, (w, name), &input, &self.route, m, y)
    }
}
