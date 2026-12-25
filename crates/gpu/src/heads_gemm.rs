//! A per-head matrix over a whole chunk of a prompt pass, as one grouped GEMM.
//!
//! A latent attention holds a small matrix a head (the key's up and the value's up: `heads · rows`
//! rows of K values, stacked head after head). Over a chunk of `m` tokens that is a stack of
//! `heads` experts where slot `t · heads + h` reads its own column and runs on expert `h`: the
//! grouped GEMM's per-slot input ([`GemmInput::PerSlot`]) over a route table that is a function
//! of the shape alone.
//! [`HeadsGemm`] holds that table a head count and the quantized columns a K. A table stays as it
//! was filled for as long as the chunks have one length; the columns are read where they lie in a
//! wider row.
//!
//! The products follow the 32-value GEMM's contract (`gemm32.rs`: each column's values as signed
//! bytes a block of 32, the row's f16 scales), so a slot's outputs are a function of its column and
//! its head's rows alone, whatever the chunk. The per-head gemv
//! (`Q8F32Kernels::enqueue_q8_0_gemv_heads_mcol`) keeps the column in f32: the two differ by the
//! activations' rounding.
//!
//! [`HeadRowsKernels::enqueue_copy`] moves a run of values a row between two strided layouts: a
//! head's leading part out of a wider row, or its products into a wider row after.

use crate::fault::FaultSite;
use crate::gemm::{
    GEMM_SLOT_CAP, Gemm32Args, Gemm32Kernels, Gemm32Weight, GemmAct32, GemmInput, GemmKernels,
    GemmRoute, quant32_group,
};
use crate::tensor::{DeviceTensor, check_alignment};
use crate::{FaultSink, GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::vector::F32x4;
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, warp};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Values one thread of the copy moves.
const QUAD: usize = 4;
/// The copy's block width.
const COPY_THREADS: u32 = 256;

#[cuda_module]
mod head_rows_kernels {
    use super::*;

    /// `y[r · y_stride + y_off + j] = x[r · x_stride + x_off + j]` for `r < rows` and `j < 4 ·
    /// quads`, four values a thread. Every stride and offset is a multiple of four and both buffers
    /// are 16-byte aligned (the launcher checks both), so each access is one aligned vector. A
    /// thread whose four values would leave either buffer moves nothing.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            x.len() >= 1,
            y.len() >= 1,
            quads >= 1
        )
    )]
    pub fn copy_head_rows(
        x: &[f32],
        rows: u32,
        quads: u32,
        x_stride: u32,
        x_off: u32,
        y_stride: u32,
        y_off: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get() as u32;
        if i >= rows * quads {
            return;
        }
        let r = i / quads;
        let at = 4 * (i - r * quads);
        let s = (r * x_stride + x_off + at) as usize;
        let d = (r * y_stride + y_off + at) as usize;
        if s + 4 <= x.len() && d + 4 <= y.len() {
            // SAFETY: the four values from `s` and to `d` are inside their buffers, 16-byte aligned
            // by the launcher's checks; the launcher holds `y_off + 4 · quads <= y_stride`, so no two
            // threads name one destination.
            unsafe {
                let v = *x.as_ptr().add(s).cast::<F32x4>();
                *y.as_mut_ptr().add(d).cast::<F32x4>() = v;
            }
        }
    }

    /// The 32-value quantization (`gemm::kernels32`'s `quantize_gemm32`, its planes and its rule)
    /// of `slots` columns of `32 · blocks` values, column `s` at `x[s · stride + off ..]`: a warp a
    /// column and group of four blocks. A block holding a non-finite value is refused and raises
    /// [`FaultSite::QuantColumn`].
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            slots >= 1,
            blocks >= 1,
            stride >= off + 32 * blocks,
            x.len() >= slots * stride,
            2 * steps >= blocks,
            q.len() >= slots * 16 * steps,
            d.len() >= slots * 2 * steps,
            s.len() >= slots * 2 * steps
        )
    )]
    pub fn quantize_head_rows(
        x: &[f32],
        slots: u32,
        blocks: u32,
        groups: u32,
        steps: u32,
        stride: u32,
        off: u32,
        mut q: DisjointSlice<u32>,
        mut d: DisjointSlice<f32>,
        mut s: DisjointSlice<i32>,
        fault: FaultSink,
    ) {
        let grp = thread::index_1d().get() / 32;
        let groups = groups as usize;
        if grp >= slots as usize * groups {
            return; // warp-uniform
        }
        let col = grp / groups;
        let g = grp - col * groups;
        let lane = warp::lane_id() as usize;
        let blocks = blocks as usize;
        let b = (4 * g + (lane >> 3)).min(blocks - 1);
        let base = col * stride as usize + off as usize + 32 * b + 4 * (lane & 7);
        // SAFETY: b < blocks and off + 32 · blocks <= stride, so base + 3 < (col + 1) · stride <=
        // x.len() (launch contract).
        let v = unsafe {
            [
                *x.get_unchecked(base),
                *x.get_unchecked(base + 1),
                *x.get_unchecked(base + 2),
                *x.get_unchecked(base + 3),
            ]
        };
        // SAFETY: the warp enters with one (col, g), col < slots and g < groups = ceil(blocks / 4)
        // (the launcher's); the planes' bounds are the launch contract's.
        let refused = unsafe {
            quant32_group(
                v,
                col,
                g,
                blocks,
                steps as usize,
                lane,
                &mut q,
                &mut d,
                &mut s,
            )
        };
        if refused && lane & 7 == 0 {
            fault.raise(FaultSite::QuantColumn);
        }
    }
}

/// [`HeadRowsKernels::enqueue_copy`]'s arguments: `rows` rows of `width` values, row `r` from
/// `x[r · x_stride + x_off ..]` to `y[r · y_stride + y_off ..]`.
pub struct HeadRowsCopy<'a> {
    pub x: &'a DeviceBuffer<f32>,
    pub x_stride: usize,
    pub x_off: usize,
    pub width: usize,
    pub rows: usize,
    pub y_stride: usize,
    pub y_off: usize,
    pub y: &'a mut DeviceBuffer<f32>,
}

impl HeadRowsCopy<'_> {
    /// The copy's launch: its blocks, then `rows` and the quads a row as the kernel takes them.
    fn launch(&self) -> Result<(u32, u32, u32), GpuError> {
        const WHAT: &str = "heads_gemm::enqueue_copy";
        let HeadRowsCopy {
            x_stride,
            x_off,
            width,
            rows,
            y_stride,
            y_off,
            ..
        } = *self;
        let quad = [x_stride, x_off, width, y_stride, y_off]
            .iter()
            .all(|v| v.is_multiple_of(QUAD));
        let end = |stride: usize, off: usize| rows.saturating_sub(1) * stride + off + width;
        let (x_end, y_end) = (end(x_stride, x_off), end(y_stride, y_off));
        if rows == 0
            || width == 0
            || !quad
            || x_off + width > x_stride
            || y_off + width > y_stride
            || self.x.len() < x_end
            || self.y.len() < y_end
        {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{rows} rows of {width} values from {x_off} of {x_stride} to {y_off} of \
                     {y_stride}: x holds {} of {x_end}, y {} of {y_end}, and every width, offset \
                     and stride is a multiple of {QUAD}",
                    self.x.len(),
                    self.y.len()
                ),
            ));
        }
        // Every index the kernel forms in u32 is below these.
        launch_u32(WHAT, "x values", x_end)?;
        launch_u32(WHAT, "y values", y_end)?;
        let quads = width / QUAD;
        let threads = launch_u32(WHAT, "threads", rows * quads)?;
        Ok((
            threads.div_ceil(COPY_THREADS),
            launch_u32(WHAT, "rows", rows)?,
            launch_u32(WHAT, "quads", quads)?,
        ))
    }
}

/// The strided rows' quantizer and copy, loaded into a context.
pub struct HeadRowsKernels {
    module: head_rows_kernels::LoadedModule,
}

impl HeadRowsKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<HeadRowsKernels, GpuError> {
        // SAFETY: this crate owns the embedded device bundle produced for the module above; the
        // launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(head_rows_kernels, ctx)? };
        Ok(HeadRowsKernels { module })
    }

    /// Enqueue the copy. Refused by name: a row, offset or stride that is not whole quads, a run
    /// that leaves its row, a buffer short of the last row or not 16-byte aligned. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_copy(&self, stream: &CudaStream, a: HeadRowsCopy<'_>) -> Result<(), GpuError> {
        const WHAT: &str = "heads_gemm::enqueue_copy";
        let (grid, rows, quads) = a.launch()?;
        check_alignment::<F32x4, _>(WHAT, "x", a.x)?;
        check_alignment::<F32x4, _>(WHAT, "y", a.y)?;
        let prep =
            self.module
                .prepare_copy_head_rows(LaunchConfig1D::new(grid, COPY_THREADS, 0))?;
        self.module.copy_head_rows(
            stream,
            &prep,
            a.x,
            rows,
            quads,
            a.x_stride as u32,
            a.x_off as u32,
            a.y_stride as u32,
            a.y_off as u32,
            a.y,
        )?;
        Ok(())
    }
}

/// The columns a per-head product reads: `slots` of them, slot `s` at `x[s · stride + off ..]`.
#[derive(Clone, Copy)]
pub struct HeadCols<'a> {
    pub x: &'a DeviceBuffer<f32>,
    pub stride: usize,
    pub off: usize,
}

impl HeadRowsKernels {
    /// Enqueue the 32-value quantization of `slots` columns into `act`, the bytes
    /// [`Gemm32Kernels::enqueue_quantize_gemm32`] leaves of the same columns packed. Refused by
    /// name: a column that leaves its row, a short buffer, and what
    /// `GemmAct32::planes_mut` refuses.
    fn enqueue_quantize(
        &self,
        stream: &CudaStream,
        c: HeadCols<'_>,
        slots: usize,
        act: &mut GemmAct32,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "heads_gemm::enqueue_quantize";
        let k = act.k();
        if c.off + k > c.stride || c.x.len() < slots * c.stride {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{slots} columns of {k} values from {} of rows of {}: x holds {}",
                    c.off,
                    c.stride,
                    c.x.len()
                ),
            ));
        }
        let (blocks, steps) = (act.blocks(), act.steps());
        let groups = blocks.div_ceil(4);
        let warps = launch_u32(WHAT, "warps", slots * groups)?;
        let p = act.planes_mut(WHAT, slots)?;
        let prep = self.module.prepare_quantize_head_rows(LaunchConfig1D::new(
            warps.div_ceil(8),
            256,
            0,
        ))?;
        self.module.quantize_head_rows(
            stream,
            &prep,
            c.x,
            launch_u32(WHAT, "slots", slots)?,
            launch_u32(WHAT, "blocks", blocks)?,
            launch_u32(WHAT, "groups", groups)?,
            launch_u32(WHAT, "steps", steps)?,
            launch_u32(WHAT, "stride", c.stride)?,
            launch_u32(WHAT, "off", c.off)?,
            p.q,
            p.d,
            p.s,
            fault,
        )?;
        Ok(())
    }
}

/// One head count's route table: slot `t · heads + h` on expert `h`.
struct Table {
    heads: usize,
    ids: DeviceBuffer<u32>,
    route: GemmRoute,
    /// The slots the table holds and the stream that filled it. `None` before a fill, and for good
    /// once a graph capture has recorded one: a replay refills it behind the host's back.
    ready: Option<(usize, usize)>,
    captured: bool,
}

impl Table {
    /// The table for `slots` slots, filled where the last fill was for another count.
    fn fill(
        &mut self,
        stream: &CudaStream,
        gemm: &GemmKernels,
        slots: usize,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let capturing = crate::graph::capturing(stream)?;
        self.captured |= capturing;
        let key = (slots, stream.cu_stream() as usize);
        if !self.captured && self.ready == Some(key) {
            return Ok(());
        }
        self.ready = None;
        gemm.enqueue_route(stream, &self.ids, slots, &mut self.route, fault)?;
        self.ready = (!self.captured).then_some(key);
        Ok(())
    }
}

/// The tables and quantized columns of the per-head products of a prompt pass's chunks
/// (the module doc). Held for the load's life.
pub struct HeadsGemm {
    /// The most tokens a chunk holds.
    tokens: usize,
    tables: Vec<Table>,
    /// The columns' scratch at each K, for the most slots a chunk has.
    acts: Vec<GemmAct32>,
}

/// A per-head product's columns: rows to quantize, or what a launch wrote into
/// [`HeadsGemm::columns`].
#[derive(Clone, Copy)]
pub enum HeadInput<'a> {
    Rows(HeadCols<'a>),
    Filled,
}

/// Where a per-head product stores its outputs: F32, or f16 bits
/// ([`Gemm32Kernels::enqueue_gemm32_f16`]).
pub enum HeadOut<'a> {
    F32(&'a mut DeviceBuffer<f32>),
    F16(&'a mut DeviceBuffer<u16>),
}

/// [`HeadsGemm::enqueue`]'s arguments: the stack's Q8_0 planes (`heads · rows_per_head` rows of
/// `d.cols() · 32` values), and `m` tokens' columns and outputs, an output each slot (`t · heads +
/// h`) after the last with no gap.
pub struct HeadsGemmArgs<'a> {
    pub qs: &'a DeviceTensor<u32>,
    pub d: &'a DeviceTensor<u16>,
    pub heads: usize,
    pub rows_per_head: usize,
    pub m: usize,
    pub x: HeadInput<'a>,
    pub y: HeadOut<'a>,
    pub fault: FaultSink,
}

/// The distinct values of `v` in ascending order.
fn distinct(v: &[usize]) -> Vec<usize> {
    let mut v = v.to_vec();
    v.sort_unstable();
    v.dedup();
    v
}

impl HeadsGemm {
    /// Tables for chunks of up to `tokens` tokens at each head count of `counts`, and columns of
    /// each K of `ks`. Refused by name: a chunk whose slots pass [`GEMM_SLOT_CAP`]. Load-time only.
    pub fn new(
        stream: &CudaStream,
        tokens: usize,
        counts: &[usize],
        ks: &[usize],
    ) -> Result<HeadsGemm, GpuError> {
        let counts = distinct(counts);
        let slots = tokens * counts.last().copied().unwrap_or(0);
        if slots == 0 || slots > GEMM_SLOT_CAP || ks.is_empty() {
            return Err(GpuError::shape(
                "HeadsGemm::new",
                format!(
                    "{tokens} tokens at {counts:?} heads over K {ks:?}: 1..={GEMM_SLOT_CAP} slots"
                ),
            ));
        }
        let tables = counts
            .into_iter()
            .map(|heads| {
                let n = tokens * heads;
                // heads <= n <= GEMM_SLOT_CAP, inside u32.
                let ids: Vec<u32> = (0..n).map(|s| (s % heads) as u32).collect();
                Ok(Table {
                    heads,
                    ids: DeviceBuffer::from_host(stream, &ids)?,
                    route: GemmRoute::new(stream, n, heads)?,
                    ready: None,
                    captured: false,
                })
            })
            .collect::<Result<_, GpuError>>()?;
        let acts = distinct(ks)
            .into_iter()
            .map(|k| GemmAct32::new(stream, slots, k))
            .collect::<Result<_, _>>()?;
        Ok(HeadsGemm {
            tokens,
            tables,
            acts,
        })
    }

    /// The device bytes [`HeadsGemm::new`] allocates: a plan's count before the load makes them.
    #[must_use]
    pub fn bytes_at(tokens: usize, counts: &[usize], ks: &[usize]) -> usize {
        let counts = distinct(counts);
        let slots = tokens * counts.last().copied().unwrap_or(0);
        let tables: usize = counts
            .iter()
            .map(|&h| tokens * h * size_of::<u32>() + GemmRoute::bytes_at(tokens * h, h))
            .sum();
        let acts: usize = distinct(ks)
            .into_iter()
            .map(|k| GemmAct32::bytes_at(slots, k))
            .sum();
        tables + acts
    }

    /// The device bytes held.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.tables
            .iter()
            .map(|t| t.ids.num_bytes() + t.route.bytes())
            .sum::<usize>()
            + self.acts.iter().map(GemmAct32::bytes).sum::<usize>()
    }

    /// The columns' scratch at K = `k`, for a launch that writes a chunk's columns itself
    /// ([`HeadInput::Filled`]). Refused by name: a K the scratch was not made for.
    pub fn columns(&mut self, k: usize) -> Result<&mut GemmAct32, GpuError> {
        self.acts
            .iter_mut()
            .find(|x| x.k() == k)
            .ok_or_else(|| GpuError::shape("HeadsGemm::columns", format!("no columns of K = {k}")))
    }

    /// Enqueue `y[s][r] = Σ_k w[h][r][k] · x[s][k]` for the slots `s = t · heads + h` of `m` tokens:
    /// the columns quantized (or read as a launch left them), the table held for `m` tokens, one GEMM. Refused by name: a head
    /// count or K the scratch was not made for, and more tokens than it holds. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue(
        &mut self,
        stream: &CudaStream,
        (rows, gemm, g32): (&HeadRowsKernels, &GemmKernels, &Gemm32Kernels),
        a: HeadsGemmArgs<'_>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "HeadsGemm::enqueue";
        let k = 32 * a.d.cols();
        let table = self.tables.iter_mut().find(|t| t.heads == a.heads);
        let act = self.acts.iter_mut().find(|x| x.k() == k);
        let (Some(t), Some(act)) = (table, act) else {
            return Err(GpuError::shape(
                WHAT,
                format!("no table of {} heads or no columns of K = {k}", a.heads),
            ));
        };
        if a.m == 0 || a.m > self.tokens {
            return Err(GpuError::shape(
                WHAT,
                format!("{} tokens in tables of {}", a.m, self.tokens),
            ));
        }
        let slots = a.m * a.heads;
        if let HeadInput::Rows(x) = a.x {
            rows.enqueue_quantize(stream, x, slots, act, a.fault)?;
        }
        t.fill(stream, gemm, slots, a.fault)?;
        macro_rules! args {
            ($y:expr) => {
                Gemm32Args {
                    w: Gemm32Weight::Q8_0Plane { qs: a.qs, d: a.d },
                    rows_per_expert: a.rows_per_head,
                    act,
                    route: &t.route,
                    input: GemmInput::PerSlot,
                    y: $y,
                }
            };
        }
        match a.y {
            HeadOut::F32(y) => g32.enqueue_gemm32(stream, args!(y)),
            HeadOut::F16(y) => g32.enqueue_gemm32_f16(stream, args!(y)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gpu;
    use crate::span_test::Lcg;
    use gguf::quant::f32_to_f16_bits;

    const SENTINEL: f32 = 7.5;

    fn values(rng: &mut Lcg, n: usize) -> Vec<f32> {
        (0..n).map(|_| rng.half_to_one_and_a_half() - 1.0).collect()
    }

    /// The copy is the host's double loop at the two sites' layouts and at runs that end a block
    /// early; every value outside the runs keeps what it held.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_head_rows_copy_is_the_host_loop() {
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let kernels = HeadRowsKernels::load(gpu.context()).expect("module");
        let mut rng = Lcg(0x5eed_0101);
        // (x stride, x offset, width, y stride, y offset, rows)
        for (xs, xo, w, ys, yo, rows) in [
            (256usize, 0usize, 192usize, 192usize, 0usize, 97usize),
            (512, 0, 512, 576, 64, 33),
            (256, 192, 64, 576, 0, 131),
            (4, 0, 4, 8, 4, 1),
        ] {
            let x = values(&mut rng, rows * xs);
            let mut want = vec![SENTINEL; rows * ys + 4];
            for r in 0..rows {
                want[r * ys + yo..][..w].copy_from_slice(&x[r * xs + xo..][..w]);
            }
            let dx = DeviceBuffer::from_host(stream, &x).expect("x");
            let mut y = DeviceBuffer::from_host(stream, &vec![SENTINEL; rows * ys + 4]).expect("y");
            kernels
                .enqueue_copy(
                    stream,
                    HeadRowsCopy {
                        x: &dx,
                        x_stride: xs,
                        x_off: xo,
                        width: w,
                        rows,
                        y_stride: ys,
                        y_off: yo,
                        y: &mut y,
                    },
                )
                .expect("copy");
            stream.synchronize().expect("sync");
            let got = y.to_host_vec(stream).expect("y");
            let bad = (0..want.len())
                .filter(|&i| want[i].to_bits() != got[i].to_bits())
                .count();
            println!(
                "copy {xs}+{xo} -> {ys}+{yo}, {w} x {rows}: {bad} of {} differ",
                want.len()
            );
            assert_eq!(
                bad, 0,
                "copy {xs}+{xo} -> {ys}+{yo}, {w} values, {rows} rows"
            );
            // A run past its row and an odd offset are refused before a launch.
            for (width, y_off) in [(ys + 4, 0), (w, 2)] {
                let refused = kernels.enqueue_copy(
                    stream,
                    HeadRowsCopy {
                        x: &dx,
                        x_stride: xs,
                        x_off: 0,
                        width,
                        rows,
                        y_stride: ys,
                        y_off,
                        y: &mut y,
                    },
                );
                assert!(
                    refused.is_err(),
                    "{width} values at {y_off} of {ys} went through"
                );
            }
        }
    }

    /// The two sites' stacks over chunks of one token, a part tile a head and several tiles a head:
    /// each slot's outputs are the bits the GEMM gives when the slot's head runs alone through a
    /// one-expert table, and stand by the exact product within the activation rounding's bound. A
    /// table that sent a slot to a neighbour's head, or a chunk that read another chunk's table,
    /// breaks the first; nothing past the chunk's slots is written.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_heads_gemm_is_each_head_alone() {
        const TOKENS: usize = 130;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let fault = gpu.unlabelled_sink();
        let gemm = GemmKernels::load(gpu.context()).expect("gemm");
        let g32 = Gemm32Kernels::load(gpu.context()).expect("gemm32");
        let rows_of = HeadRowsKernels::load(gpu.context()).expect("rows");
        let mut rng = Lcg(0x5eed_0102);
        // (heads, rows a head, K)
        let shapes = [(8usize, 512usize, 192usize), (8, 256, 512), (4, 512, 192)];
        let mut per_head =
            HeadsGemm::new(stream, TOKENS, &[8, 4], &[192, 512]).expect("tables and columns");
        assert_eq!(
            per_head.bytes(),
            HeadsGemm::bytes_at(TOKENS, &[8, 4], &[192, 512])
        );
        for (heads, rows, k) in shapes {
            let n = heads * rows;
            let qs: Vec<u32> = (0..n * k / 4).map(|_| rng.next_u32()).collect();
            // Scales near 2^-7, normal f16s.
            let d: Vec<u16> = (0..n * k / 32)
                .map(|_| 0x1c00 | (rng.next_u32() & 0x3ff) as u16)
                .collect();
            let (dq, dd) = (
                DeviceTensor::upload(stream, &qs, n, k / 4).expect("qs"),
                DeviceTensor::upload(stream, &d, n, k / 32).expect("d"),
            );
            // The larger chunk first and each length twice: a table left as it was filled would show
            // at the next length, and a kept one is read again. The columns lie in wider rows whose
            // other values are NaN: a column read outside itself is refused and its scale is NaN.
            for (m, off) in [
                (TOKENS, 0),
                (TOKENS, 64),
                (1, 32),
                (67, 64),
                (67, 0),
                (TOKENS, 32),
            ] {
                let slots = m * heads;
                let stride = k + 64;
                let x = values(&mut rng, slots * k);
                let mut wide = vec![f32::NAN; slots * stride];
                for s in 0..slots {
                    wide[s * stride + off..][..k].copy_from_slice(&x[s * k..][..k]);
                }
                let dx = DeviceBuffer::from_host(stream, &wide).expect("x");
                let mut y =
                    DeviceBuffer::from_host(stream, &vec![SENTINEL; slots * rows + 16]).expect("y");
                let mut half = DeviceBuffer::from_host(stream, &vec![0x4780u16; slots * rows + 16])
                    .expect("y");
                let mut run = |x: HeadInput<'_>, y: HeadOut<'_>| {
                    per_head
                        .enqueue(
                            stream,
                            (&rows_of, &gemm, &g32),
                            HeadsGemmArgs {
                                qs: &dq,
                                d: &dd,
                                heads,
                                rows_per_head: rows,
                                m,
                                x,
                                y,
                                fault,
                            },
                        )
                        .expect("per-head products");
                };
                let cols = HeadCols {
                    x: &dx,
                    stride,
                    off,
                };
                run(HeadInput::Rows(cols), HeadOut::F32(&mut y));
                run(HeadInput::Filled, HeadOut::F16(&mut half));
                stream.synchronize().expect("sync");
                let got = y.to_host_vec(stream).expect("y");
                // The f16 store: each value the F32 one's rounded, nothing past the chunk's slots.
                let half = half.to_host_vec(stream).expect("y");
                assert!(
                    half.iter().enumerate().all(|(i, &h)| h
                        == if i < slots * rows {
                            f32_to_f16_bits(got[i])
                        } else {
                            0x4780
                        }),
                    "an f16 output is not the F32 one's rounded"
                );
                assert!(
                    got[slots * rows..].iter().all(|v| *v == SENTINEL),
                    "a value past the chunk's slots was written"
                );
                let (mut bits, mut far) = (0usize, 0usize);
                for h in 0..heads {
                    let qh = &qs[h * rows * k / 4..][..rows * k / 4];
                    let sh = &d[h * rows * k / 32..][..rows * k / 32];
                    let xh: Vec<f32> = (0..m)
                        .flat_map(|t| x[(t * heads + h) * k..][..k].iter().copied())
                        .collect();
                    let (aq, ad) = (
                        DeviceTensor::upload(stream, qh, rows, k / 4).expect("qs"),
                        DeviceTensor::upload(stream, sh, rows, k / 32).expect("d"),
                    );
                    let ax = DeviceBuffer::from_host(stream, &xh).expect("x");
                    let mut act = GemmAct32::new(stream, m, k).expect("columns");
                    let mut one = GemmRoute::new(stream, m, 1).expect("table");
                    let mut ay = DeviceBuffer::<f32>::zeroed(stream, m * rows).expect("y");
                    g32.enqueue_quantize_gemm32(stream, &ax, m, &mut act, fault)
                        .expect("quantize");
                    gemm.enqueue_route_dense(stream, m, &mut one, fault)
                        .expect("table");
                    g32.enqueue_gemm32(
                        stream,
                        Gemm32Args {
                            w: Gemm32Weight::Q8_0Plane { qs: &aq, d: &ad },
                            rows_per_expert: rows,
                            act: &act,
                            route: &one,
                            input: GemmInput::PerSlot,
                            y: &mut ay,
                        },
                    )
                    .expect("one head");
                    stream.synchronize().expect("sync");
                    let want = ay.to_host_vec(stream).expect("y");
                    for t in 0..m {
                        for r in 0..rows {
                            let g = got[(t * heads + h) * rows + r];
                            bits += usize::from(g.to_bits() != want[t * rows + r].to_bits());
                        }
                        // One row a token against the exact product: each value of the column is
                        // off by at most half a step of its block's scale, amax/254.
                        let r = (31 * t + 7 * h) % rows;
                        let (mut exact, mut band) = (0f64, 0f64);
                        for b in 0..k / 32 {
                            let col = &xh[t * k + 32 * b..][..32];
                            let amax = col.iter().fold(0f64, |a, v| a.max(f64::from(v.abs())));
                            let s = f64::from(f16_value(sh[r * k / 32 + b]));
                            for (i, v) in col.iter().enumerate() {
                                let w = qh[r * k / 4 + 8 * b + i / 4] >> (8 * (i % 4));
                                let w = f64::from(w as u8 as i8);
                                exact += s * w * f64::from(*v);
                                band += (s * w).abs() * (amax / 254.0);
                            }
                        }
                        let g = f64::from(got[(t * heads + h) * rows + r]);
                        far += usize::from((g - exact).abs() > 1.01 * band + 1e-6);
                    }
                }
                println!("heads {heads} rows {rows} k {k} m {m}: {bits} bits differ, {far} far");
                assert_eq!(
                    (bits, far),
                    (0, 0),
                    "{heads} heads, {rows} rows, K {k}, {m} tokens"
                );
            }
        }
        // A head count, a K and a chunk the scratch was not made for are named refusals.
        let dq = DeviceTensor::<u32>::zeroed(stream, 16 * 16, 48).expect("qs");
        let dd = DeviceTensor::<u16>::zeroed(stream, 16 * 16, 6).expect("d");
        let x = DeviceBuffer::<f32>::zeroed(stream, 16 * 192).expect("x");
        let mut y = DeviceBuffer::<f32>::zeroed(stream, 16 * 16).expect("y");
        // So is a column that leaves its row.
        for (heads, m, off) in [
            (16usize, 1usize, 0usize),
            (8, TOKENS + 1, 0),
            (8, 0, 0),
            (8, 1, 32),
        ] {
            let refused = per_head.enqueue(
                stream,
                (&rows_of, &gemm, &g32),
                HeadsGemmArgs {
                    qs: &dq,
                    d: &dd,
                    heads,
                    rows_per_head: 16,
                    m,
                    x: HeadInput::Rows(HeadCols {
                        x: &x,
                        stride: 192,
                        off,
                    }),
                    y: HeadOut::F32(&mut y),
                    fault,
                },
            );
            assert!(
                refused.is_err(),
                "{heads} heads, {m} tokens from {off} went through"
            );
        }
    }

    /// A normal f16's value.
    fn f16_value(bits: u16) -> f32 {
        let (e, m) = (i32::from(bits >> 10 & 0x1f), f32::from(bits & 0x3ff));
        (1.0 + m / 1024.0) * 2f32.powi(e - 15)
    }
}
