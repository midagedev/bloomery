//! A long append's products over all its rows at once: fc over the tapped rows, then every layer's K and V
//! over the context rows, each one Q8_0-plane GEMM ([`Gemm32Kernels`]). It reads a weight once for up to
//! [`WIDE`] rows, where the row kernel of a [`super::DraftLayers::APPEND_GROUP`] append reads it once for
//! every eight. The rows enter as q8 blocks of 32, so a context row is one rounding (fc) and then another
//! (K, V) away from the row kernel's; the ids a target keeps are its own argmax over either context.
//!
//! The steps between passes append a few rows and stay on the captured graphs: a wide append is a prompt
//! call's ([`runtime::dspark::append_cut`]).

use cuda_core::{CudaStream, DeviceBuffer};

use super::Q8Rows;
use crate::gemm::{
    Gemm32Args, Gemm32Kernels, Gemm32Weight, GemmAct32, GemmInput, GemmKernels, GemmRoute,
};
use crate::{Gpu, GpuError};

/// The most rows one wide append takes: a prompt batch's.
pub const WIDE: usize = runtime::stores::PROMPT_BATCH as usize;

/// The GEMM and the quantized rows of a wide append.
pub struct WideAppend {
    gemm: GemmKernels,
    g32: Gemm32Kernels,
    /// The one-expert table, filled for the append's rows.
    route: GemmRoute,
    /// The q8 blocks of the tapped rows.
    feats: GemmAct32,
    /// Of the context rows, every layer's K and V input.
    x: GemmAct32,
}

impl WideAppend {
    /// Room for `rows` rows of `feat` tapped and `hidden` context values. Load-time only.
    pub fn new(
        gpu: &Gpu,
        rows: usize,
        (feat, hidden): (usize, usize),
    ) -> Result<WideAppend, GpuError> {
        let stream = gpu.stream();
        Ok(WideAppend {
            gemm: GemmKernels::load(gpu.context())?,
            g32: Gemm32Kernels::load(gpu.context())?,
            route: GemmRoute::new(stream, rows, 1)?,
            feats: GemmAct32::new(stream, rows, feat)?,
            x: GemmAct32::new(stream, rows, hidden)?,
        })
    }

    /// The device bytes held.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        (self.route.bytes() + self.feats.bytes() + self.x.bytes()) as u64
    }

    /// The bytes [`WideAppend::new`] allocates, before it is made; 0 for no rows.
    #[must_use]
    pub fn bytes_at(rows: usize, (feat, hidden): (usize, usize)) -> u64 {
        if rows == 0 {
            return 0;
        }
        (GemmRoute::bytes_at(rows, 1)
            + GemmAct32::bytes_at(rows, feat)
            + GemmAct32::bytes_at(rows, hidden)) as u64
    }

    /// `y = fc · feats` over `n` tapped rows, token-major. Asynchronous.
    pub(super) fn fc(
        &mut self,
        gpu: &Gpu,
        fc: &Q8Rows,
        (feats, n): (&DeviceBuffer<f32>, usize),
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (stream, fault) = (gpu.stream(), gpu.unlabelled_sink());
        self.route(gpu, n)?;
        self.g32
            .enqueue_quantize_gemm32(stream, feats, n, &mut self.feats, fault)?;
        self.g32
            .enqueue_gemm32(stream, args(fc, &self.route, &self.feats, y))
    }

    /// Fill the table for an append of `n` rows; no launch where it stands for them.
    pub(super) fn route(&mut self, gpu: &Gpu, n: usize) -> Result<(), GpuError> {
        self.gemm
            .enqueue_route_dense(gpu.stream(), n, &mut self.route, gpu.unlabelled_sink())
    }

    /// Quantize the append's `n` context rows for [`WideAppend::product`]. Asynchronous.
    pub(super) fn quantize(
        &mut self,
        gpu: &Gpu,
        x: &DeviceBuffer<f32>,
        n: usize,
    ) -> Result<(), GpuError> {
        let fault = gpu.unlabelled_sink();
        self.g32
            .enqueue_quantize_gemm32(gpu.stream(), x, n, &mut self.x, fault)
    }

    /// `y = w · x` over the context rows [`WideAppend::quantize`] left, token-major, as many as the last
    /// [`WideAppend::fc`] ran. Asynchronous.
    pub(super) fn product(
        &self,
        stream: &CudaStream,
        w: &Q8Rows,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.g32
            .enqueue_gemm32(stream, args(w, &self.route, &self.x, y))
    }
}

/// The dense product `y = w · act` over `route`'s columns.
fn args<'a>(
    w: &'a Q8Rows,
    route: &'a GemmRoute,
    act: &'a GemmAct32,
    y: &'a mut DeviceBuffer<f32>,
) -> Gemm32Args<'a> {
    Gemm32Args {
        w: Gemm32Weight::Q8_0Plane { qs: &w.qs, d: &w.d },
        rows_per_expert: w.qs.rows(),
        act,
        route,
        input: GemmInput::PerSlot,
        y,
    }
}

/// `row` as the GEMM's quantizer rounds it, in f64: a block of 32 values' scale is its largest magnitude
/// over 127, a value the nearest whole number of scales.
#[cfg(test)]
pub(super) fn q8_rounded(row: &[f32]) -> Vec<f64> {
    let block = |b: &[f32]| {
        let top = b.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let d = if top > 0.0 { top / 127.0 } else { 1.0 };
        let round = |v: &f32| f64::from(d) * f64::from((v / d).round().clamp(-127.0, 127.0));
        b.iter().map(round).collect::<Vec<f64>>()
    };
    row.chunks(32).flat_map(block).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dspark::dense::upload_blocks;
    use gguf::quant::Q8Block;
    use model::quant::quantize_q8_0;

    /// fc and a layer's product of 40 rows, then of 9, against the f64 products of the rows as the quantizer
    /// rounds them, within `8 · u · sqrt(k)` of a row's largest value; the rows past the append's stay as
    /// they were. Mutants: fc over the context rows' blocks; the route filled for one row fewer.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_wide_appends_products_are_the_host_products() {
        const ROWS: usize = 40;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let s = gpu.stream();
        let values = |n: usize, seed: u32| -> Vec<f32> {
            let mut x = seed;
            (0..n)
                .map(|_| {
                    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (x >> 8) as f32 / 8_388_608.0 - 1.0
                })
                .collect()
        };
        // (rows, k): fc over five taps of 256, then a layer's K of two heads of 128.
        let (fc, kv) = ((256usize, 1280usize), (256usize, 256usize));
        let matrix = |(rows, k): (usize, usize), seed: u32| {
            let v = values(rows * k, seed);
            let blocks: Vec<Q8Block> = v
                .as_chunks::<32>()
                .0
                .iter()
                .map(|c| quantize_q8_0(c))
                .collect();
            let host: Vec<f64> = blocks
                .iter()
                .flat_map(|b| {
                    let d = f64::from(gguf::quant::half_to_f32(b.d));
                    b.q.map(|q| d * f64::from(q))
                })
                .collect();
            let card = upload_blocks(&gpu, &blocks, rows, k).expect("the rows");
            (card, host)
        };
        let ((fc_w, fc_h), (k_w, k_h)) = (matrix(fc, 7), matrix(kv, 11));
        let mut wide = WideAppend::new(&gpu, ROWS, (fc.1, kv.1)).expect("the append");
        assert_eq!(wide.bytes(), WideAppend::bytes_at(ROWS, (fc.1, kv.1)));
        for n in [ROWS, 9] {
            let mut run = |fc_of: bool, (w, host): (&Q8Rows, &[f64]), (rows, k): (usize, usize)| {
                let x = values(n * k, 100 + n as u32 + k as u32);
                let dx = DeviceBuffer::from_host(s, &x).expect("the rows");
                let mut y = DeviceBuffer::from_host(s, &vec![77.0f32; ROWS * rows]).expect("y");
                if fc_of {
                    wide.fc(&gpu, w, (&dx, n), &mut y).expect("fc");
                } else {
                    wide.quantize(&gpu, &dx, n).expect("the rows' blocks");
                    wide.product(s, w, &mut y).expect("the product");
                }
                let y = y.to_host_vec(s).expect("y back");
                assert!(
                    y[n * rows..].iter().all(|&v| v == 77.0),
                    "a row past the append's"
                );
                let band = 8.0 / 16_777_216.0 * (k as f64).sqrt();
                for (t, (got, x)) in y.chunks(rows).zip(x.chunks(k)).enumerate() {
                    let x = q8_rounded(x);
                    let dot = |w: &[f64]| w.iter().zip(&x).map(|(w, x)| w * x).sum::<f64>();
                    let want: Vec<f64> = host.chunks(k).map(dot).collect();
                    let top = want.iter().fold(0.0f64, |a, v| a.max(v.abs()));
                    for (r, (g, h)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (f64::from(*g) - h).abs() <= band * top,
                            "k {k}, {n} rows: row {t}, value {r}: {g} against {h}"
                        );
                    }
                }
            };
            run(true, (&fc_w, &fc_h), fc);
            run(false, (&k_w, &k_h), kv);
        }
    }

    /// Muse Glimmer's draft: rows of 33,280 tapped and 6,656 context values.
    #[test]
    fn the_bytes_are_the_rows_blocks() {
        let act = |k: usize| WIDE * (k / 64) * 80;
        let route = GemmRoute::bytes_at(WIDE, 1);
        assert_eq!(
            WideAppend::bytes_at(WIDE, (33_280, 6_656)),
            (act(33_280) + act(6_656) + route) as u64
        );
        assert_eq!(WideAppend::bytes_at(0, (33_280, 6_656)), 0);
    }
}
