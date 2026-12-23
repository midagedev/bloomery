//! The bulk prompt's routed expert products: an MXFP4 stack against MXFP8
//! activation rows over a route table ([`GemmRoute`]), 64 slots by 128 weight
//! rows a block, two blocks an SM, on block-scaled tensor cores (sm_120a,
//! sm_121a).
//!
//! The int8 tile of `gemm32.rs` decodes each code to int8 for an integer MMA
//! and stores every up row in f32, which a second launch squares and quantizes
//! for the down. Here the tensor cores read the file's E2M1 codes and E8M0
//! scales as they are, and the up's epilogue applies the activation and writes
//! the down's MXFP8 rows itself. The tile's decode of the 17-byte blocks (a
//! 68-byte line a row and stage, copied as five aligned 16-byte chunks, its
//! codes read through a funnel shift) and the epilogue's block layout are
//! adapted from Basalt's `src/prefill/moe_mxfp8.cu` (MIT); the route table, its
//! host slots and its refused slots are this engine's.
//!
//! Numeric contract. An up output is the chain of its `K / 32` block products
//! in increasing K from zero, one `mma.m16n8k32` a step; a down output the same
//! over the slot's own row. The activation is [`clamped_relu2`] at
//! [`CLAMP_SCALE`] in f32, its row quantized as [`BulkForm`] quantizes a row
//! (32 values a scale). So an output's bits depend on its expert's rows and
//! its token's row alone. A non-finite up output makes its block's codes NaN,
//! which the down carries to every output of the slot, and raises
//! [`FaultSite::F32Product`].
//!
//! [`FaultSite::F32Product`]: crate::fault::FaultSite::F32Product

use super::GemmRoute;
use super::bulk::{BULK_LINE, BulkForm, BulkKernels};
use crate::fault::FaultSink;
use crate::relu2_clamp::CLAMP_SCALE;
use crate::{GpuError, launch_u32};
use cuda_core::{CudaStream, DeviceBuffer};

/// Weight rows of a block.
const TILE_ROWS: usize = 128;
/// Bytes of a weight row's 128 values: four 17-byte blocks.
const LINE_BYTES: usize = 68;

/// An MXFP4 stack as the file's 17-byte blocks, expert after expert of `rows`
/// rows of `k` values: the experts of the route it runs under, or more.
#[derive(Clone, Copy)]
pub struct BulkStack<'a> {
    pub w: &'a DeviceBuffer<u32>,
    pub rows: usize,
    pub k: usize,
}

/// The checked sizes of one expert launch.
#[cfg_attr(
    not(bloomery_nvfp4_mma),
    allow(dead_code, reason = "the native build's launch reads them")
)]
struct ExpertSizes {
    grid: u32,
    rows: u32,
    lines: u32,
    slots: u32,
    row_tiles: u32,
}

impl BulkStack<'_> {
    /// The launch over `route`'s last fill.
    fn sizes(self, what: &'static str, route: &GemmRoute) -> Result<ExpertSizes, GpuError> {
        let BulkStack { w, rows, k } = self;
        let slots = route
            .filled
            .ok_or_else(|| GpuError::state(what, "a filled route table (enqueue_route first)"))?;
        if rows == 0
            || !rows.is_multiple_of(TILE_ROWS)
            || k == 0
            || !k.is_multiple_of(BULK_LINE)
            || w.len() * 4 < route.n_experts() * rows * (k / BULK_LINE) * LINE_BYTES
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "a stack of {} words for {} experts of {rows} rows of {k} values: rows a \
                     multiple of {TILE_ROWS}, values of {BULK_LINE}, {LINE_BYTES} bytes a {BULK_LINE}",
                    w.len(),
                    route.n_experts()
                ),
            ));
        }
        crate::tensor::check_alignment::<cuda_device::vector::U32x4, _>(what, "w", w)?;
        let row_tiles = rows / TILE_ROWS;
        let tiles = super::route::gemm_max_tiles(slots, route.n_experts());
        Ok(ExpertSizes {
            grid: launch_u32(what, "grid", tiles * row_tiles)?,
            rows: launch_u32(what, "rows", rows)?,
            lines: launch_u32(what, "lines", k / BULK_LINE)?,
            slots: launch_u32(what, "slots", slots)?,
            row_tiles: launch_u32(what, "row_tiles", row_tiles)?,
        })
    }
}

impl BulkKernels {
    /// The up product of a clamped relu² expert and its activation: slot `s`
    /// of `route` reads row `s / top_k` of `x`, and row `s` of `out` becomes
    /// the MXFP8 form of `relu(16 · tanh(up / 16))²` over the slot's `rows`
    /// outputs. A slot in no tile (a host's) and a refused one keep what `out`
    /// held. One launch, asynchronous, allocation-free, capturable. Refused by
    /// name: a stack short of the route's experts, a form of another K or of fewer
    /// rows than the slots read, an `out` short of the slots.
    #[cfg_attr(
        not(bloomery_nvfp4_mma),
        allow(unused_variables, reason = "the native build's launch reads them")
    )]
    pub fn enqueue_expert_up(
        &self,
        stream: &CudaStream,
        (w, route): (BulkStack<'_>, &GemmRoute),
        (x, top_k): (&BulkForm, usize),
        out: &mut BulkForm,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "BulkKernels::enqueue_expert_up";
        let t = w.sizes(WHAT, route)?;
        let slots = t.slots as usize;
        if top_k == 0
            || x.k() != w.k
            || x.filled() * top_k < slots
            || out.k() != w.rows
            || out.cols() < slots
        {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{slots} slots, {top_k} a row, over {} filled rows of {} (the stack's K {}) into \
                     {} rows of {} (its rows {})",
                    x.filled(),
                    x.k(),
                    w.k,
                    out.cols(),
                    out.k(),
                    w.rows
                ),
            ));
        }
        #[cfg(bloomery_nvfp4_mma)]
        {
            let cfg = cuda_core::LaunchConfig1D::new(t.grid, native::THREADS, 0);
            let top_k = launch_u32(WHAT, "top_k", top_k)?;
            let prep = self.experts.prepare_bulk_expert_up(cfg)?;
            let (codes, scales) = x.planes();
            let (oq, oe) = out.planes_mut(slots);
            self.experts.bulk_expert_up(
                stream,
                &prep,
                w.w,
                codes,
                scales,
                &route.cols,
                &route.tiles,
                &route.n_tiles,
                t.rows,
                t.lines,
                t.slots,
                top_k,
                t.row_tiles,
                fault,
                oq,
                oe,
            )?;
            Ok(())
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        Err(GpuError::state(WHAT, super::bulk::NATIVE))
    }

    /// The down product: row `s` of `h` through slot `s`'s expert, `y[s · rows
    /// + r]` in f32. A slot in no tile (a host's) keeps what `y` held; a
    /// refused one (an expert past the stack) is NaN. One launch,
    /// asynchronous, allocation-free, capturable. Refused by name: a stack
    /// short of the route's experts, a form of another K or of fewer rows than the
    /// slots, a short `y`.
    #[cfg_attr(
        not(bloomery_nvfp4_mma),
        allow(unused_variables, reason = "the native build's launch reads them")
    )]
    pub fn enqueue_expert_down(
        &self,
        stream: &CudaStream,
        (w, route): (BulkStack<'_>, &GemmRoute),
        h: &BulkForm,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "BulkKernels::enqueue_expert_down";
        let t = w.sizes(WHAT, route)?;
        let slots = t.slots as usize;
        if h.k() != w.k || h.filled() < slots || y.len() < slots * w.rows {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{slots} slots over {} filled rows of {} (the stack's K {}) into {} values of {} a slot",
                    h.filled(),
                    h.k(),
                    w.k,
                    y.len(),
                    w.rows
                ),
            ));
        }
        #[cfg(bloomery_nvfp4_mma)]
        {
            let cfg = cuda_core::LaunchConfig1D::new(t.grid, native::THREADS, 0);
            let prep = self.experts.prepare_bulk_expert_down(cfg)?;
            let (codes, scales) = h.planes();
            self.experts.bulk_expert_down(
                stream,
                &prep,
                w.w,
                codes,
                scales,
                &route.cols,
                &route.tiles,
                &route.n_tiles,
                t.rows,
                t.lines,
                t.slots,
                t.row_tiles,
                y,
            )?;
            Ok(())
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        Err(GpuError::state(WHAT, super::bulk::NATIVE))
    }
}

const _: () = assert!(CLAMP_SCALE == 16.0);

#[cfg(bloomery_nvfp4_mma)]
use cuda_host::cuda_module;

#[cfg(bloomery_nvfp4_mma)]
#[cuda_module]
pub(super) mod native {
    use super::super::GEMM_BN;
    use super::super::nvfp4mma::ue8m0_block;
    use super::super::route::tile_parts;
    use super::{BULK_LINE, CLAMP_SCALE, LINE_BYTES, TILE_ROWS};
    use crate::fault::{FaultSink, FaultSite};
    use crate::relu2_clamp::clamped_relu2;
    use cuda_device::async_copy::{
        cp_async_ca_4, cp_async_cg_16, cp_async_commit_group, cp_async_wait_group,
    };
    use cuda_device::shared::cvta_generic_to_shared_u32;
    use cuda_device::wmma::ldmatrix_x4_shared_u32;
    use cuda_device::{
        DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, ptx_asm, thread, warp,
    };

    /// Threads of a block: 2 × 4 warps of 32 slots by 32 weight rows.
    pub(super) const THREADS: u32 = 256;
    const WARP_SLOTS: usize = 32;
    const WARP_ROWS: usize = 32;
    const _: () = assert!(GEMM_BN == 2 * WARP_SLOTS && TILE_ROWS == 4 * WARP_ROWS);
    /// Words from one staged activation row to the next: 32 of codes, the
    /// row's scale word at [`scale_at`] (`bulk.rs`'s pitch).
    const PITCH: usize = 36;
    /// Words from one staged weight row to the next: the five 16-byte chunks
    /// that cover a 68-byte line at any 4-byte offset.
    const W_PITCH: usize = 20;
    const W_CHUNKS: usize = 5;
    const _: () = assert!(W_PITCH == 4 * W_CHUNKS && LINE_BYTES + 12 <= 16 * W_CHUNKS);
    const A_STAGE: usize = GEMM_BN * PITCH;
    const STAGE: usize = A_STAGE + TILE_ROWS * W_PITCH;
    /// A thread's activation chunks a stage, and its weight chunks.
    const A_COPIES: usize = GEMM_BN * 8 / THREADS as usize;
    const W_COPIES: usize = (TILE_ROWS * W_CHUNKS).div_ceil(THREADS as usize);
    /// Accumulators of a thread: 2 × 4 fragments of 16 × 8 outputs, four each.
    const CELLS: usize = 32;

    /// Where staged activation row `r` keeps its scale word: rows `r` and `r +
    /// 8` one bank apart.
    #[inline(always)]
    const fn scale_at(r: usize) -> usize {
        r * PITCH + 32 + ((r >> 3) & 1)
    }

    /// The stack's words, the activation planes and the route table.
    #[derive(Clone, Copy)]
    struct Operands<'a> {
        w: &'a [u32],
        codes: &'a [u32],
        scales: &'a [u32],
        cols: &'a [u32],
        tiles: &'a [u32],
        n_tiles: &'a [u32],
    }

    /// A launch's sizes: rows an expert, stages of K, slots an activation row
    /// serves, and an expert's row tiles.
    #[derive(Clone, Copy)]
    struct Span {
        rows: usize,
        lines: usize,
        slot_div: usize,
        row_tiles: usize,
    }

    /// The block's route tile: its expert, the first index of its slots in the
    /// list, their count, and its weight row tile.
    #[derive(Clone, Copy)]
    struct Tile {
        expert: usize,
        start: usize,
        len: usize,
        first_row: usize,
    }

    /// The addresses one thread copies from at line 0, and whether each copy
    /// is live.
    #[derive(Clone, Copy)]
    struct Copies {
        /// Word index of each activation chunk's row; `usize::MAX` for a slot
        /// past the tile.
        a_row: [usize; A_COPIES],
        /// Byte offset in the stack of each weight chunk's row.
        w_row: [usize; W_COPIES],
        /// The activation row whose scale word this thread copies.
        s_row: usize,
    }

    /// This thread's copies of line `line` into the stage at `to`, one
    /// `cp.async` group.
    ///
    /// # Safety
    /// `to` addresses a stage no thread reads before this group completes and
    /// the block meets a barrier; `line < s.lines`; `c` is this thread's
    /// [`Copies`] over operands that hold the launch's spans.
    #[inline(always)]
    unsafe fn copy_line(
        to: *mut u32,
        tid: usize,
        c: &Copies,
        line: usize,
        o: Operands<'_>,
        s: Span,
    ) {
        for j in 0..A_COPIES {
            thread::__unroll_config::<0>();
            if c.a_row[j] != usize::MAX {
                let chunk = 4 * (tid % 8);
                // SAFETY: a live activation row's line, inside the plane;
                // chunk tid % 8 of staged row 32 j + tid / 8 is this thread's.
                unsafe {
                    cp_async_cg_16(
                        to.add((32 * j + tid / 8) * PITCH + chunk),
                        o.codes
                            .as_ptr()
                            .add((c.a_row[j] * s.lines + line) * 32 + chunk),
                    );
                }
            }
        }
        for j in 0..W_COPIES {
            thread::__unroll_config::<0>();
            let i = tid + THREADS as usize * j;
            if i < TILE_ROWS * W_CHUNKS {
                let (row, chunk) = (i / W_CHUNKS, i % W_CHUNKS);
                // The line's bytes start 4-byte aligned; the chunk is the
                // 16-byte aligned one that holds its share of them.
                let from = ((c.w_row[j] + LINE_BYTES * line) & !15) / 4 + 4 * chunk;
                // SAFETY: the chunk holds bytes of a live line, so it lies in
                // the stack's allocation, whose size is a multiple of 16;
                // staged chunk (row, chunk) is this thread's.
                unsafe {
                    cp_async_cg_16(
                        to.add(A_STAGE + row * W_PITCH + 4 * chunk),
                        o.w.as_ptr().add(from),
                    );
                }
            }
        }
        if tid < GEMM_BN && c.s_row != usize::MAX {
            // SAFETY: the row's scale word of this line; staged row tid's word
            // is this thread's.
            unsafe {
                cp_async_ca_4(
                    to.add(scale_at(tid)),
                    o.scales.as_ptr().add(c.s_row * s.lines + line),
                );
            }
        }
        // SAFETY: commits this thread's copies above as one group.
        unsafe { cp_async_commit_group() };
    }

    /// One block product a warp: 16 slots by 8 weight rows over 32 values of
    /// K: byte `$ks` of the slots' scale words `$sa`, and the scale byte lane
    /// `$ks` of each quad holds of its weight row, `$sb`.
    macro_rules! w4a8_mma {
        ($ks:literal, $c:expr, $a:expr, $b0:expr, $b1:expr, $sa:expr, $sb:expr) => {{
            let (c, a): ([f32; 4], [u32; 4]) = ($c, $a);
            let (d0, d1, d2, d3): (f32, f32, f32, f32);
            // SAFETY: every lane of the converged warp executes this
            // register-only instruction.
            unsafe {
                ptx_asm!(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {%16,0}, %15, {0,%16};",
                    out("=f") d0, out("=f") d1, out("=f") d2, out("=f") d3,
                    in("r") a[0], in("r") a[1], in("r") a[2], in("r") a[3],
                    in("r") $b0, in("r") $b1,
                    in("f") c[0], in("f") c[1], in("f") c[2], in("f") c[3],
                    in("r") $sa, in("r") $sb, in("C") $ks,
                );
            }
            [d0, d1, d2, d3]
        }};
    }

    /// The products of one published stage over the warp's 32 slots by 32
    /// weight rows, its first `live` fragments of 16 slots alone.
    ///
    /// # Safety
    /// The whole warp calls it converged, over a stage the block's barrier
    /// published; `pad` holds this lane's weight rows' word offsets in their
    /// staged chunks at line 0.
    #[inline(always)]
    unsafe fn products(
        from: *mut u32,
        tid: usize,
        (line, live): (usize, usize),
        pad: [usize; 4],
        acc: &mut [f32; CELLS],
    ) {
        let (lane, warp) = (tid & 31, tid >> 5);
        let (group, quad) = (lane >> 2, lane & 3);
        let col0 = (warp >> 2) * WARP_SLOTS;
        let row0 = (warp & 3) * WARP_ROWS;
        let mut sa = [0u32; 2];
        for m in 0..2 {
            thread::__unroll_config::<0>();
            // SAFETY: a scale word of the warp's slots, in the stage.
            sa[m] = unsafe { *from.add(scale_at(col0 + 16 * m + group + 8 * (lane & 1))) };
        }
        // Each weight row's line, and the scale byte of its block `quad`.
        let mut at = [0usize; 4];
        let mut sb = [0u32; 4];
        for r in 0..4 {
            thread::__unroll_config::<0>();
            at[r] = A_STAGE + (row0 + 8 * r + group) * W_PITCH + ((pad[r] + line) & 3);
            // SAFETY: byte 17 · quad of the staged line, inside its chunks.
            sb[r] = u32::from(unsafe { *from.add(at[r]).cast::<u8>().add(17 * quad) });
        }
        // `$word`, `$shift`: the word of the line that holds the first code
        // byte of block `$ks` (byte 17 · ks + 1), and that byte's bit in it.
        macro_rules! step {
            ($ks:literal, $k:literal, $word:literal, $shift:literal) => {{
                let mut a = [[0u32; 4]; 2];
                for m in 0..2 {
                    thread::__unroll_config::<0>();
                    if m < live {
                        let at = (col0 + 16 * m + (lane & 15)) * PITCH + 8 * $k + 4 * (lane >> 4);
                        // SAFETY: every lane issues the load; its four sets of
                        // eight rows lie in the stage at aligned chunks.
                        a[m] = unsafe {
                            ldmatrix_x4_shared_u32(cvta_generic_to_shared_u32(
                                from.add(at).cast_const().cast::<u8>(),
                            ))
                        };
                    }
                }
                for r in 0..4 {
                    thread::__unroll_config::<0>();
                    // SAFETY: code words of the staged line, inside its chunks.
                    let lo = unsafe { *from.add(at[r] + $word + quad) };
                    let codes = if $shift == 0 {
                        lo
                    } else {
                        // SAFETY: as above; the block's last code byte is in it.
                        let hi = unsafe { *from.add(at[r] + $word + quad + 1) };
                        (lo >> $shift) | (hi << ((32 - $shift) & 31))
                    };
                    // Value j < 16 is byte j's low nibble, j + 16 its high one;
                    // the tensor cores read a code in bits 5..2 of its byte.
                    let (b0, b1) = ((codes & 0x0f0f_0f0f) << 2, (codes >> 2) & 0x3c3c_3c3c);
                    for m in 0..2 {
                        thread::__unroll_config::<0>();
                        if m < live {
                            let i = (m * 4 + r) * 4;
                            let c = [acc[i], acc[i + 1], acc[i + 2], acc[i + 3]];
                            let d = w4a8_mma!($ks, c, a[m], b0, b1, sa[m], sb[r]);
                            acc[i] = d[0];
                            acc[i + 1] = d[1];
                            acc[i + 2] = d[2];
                            acc[i + 3] = d[3];
                        }
                    }
                }
            }};
        }
        step!(b"0\0", 0, 0, 8);
        step!(b"1\0", 1, 4, 16);
        step!(b"2\0", 2, 8, 24);
        step!(b"3\0", 3, 13, 0);
    }

    /// The K walk of a block: `None` for a block past the table's tiles, else
    /// its tile and this thread's accumulators.
    ///
    /// # Safety
    /// [`THREADS`] converged threads over `gemm_max_tiles · row_tiles` blocks;
    /// the operands hold the launch contract's spans, `w` 16-byte aligned; `sh`
    /// the block's two stages.
    #[inline(always)]
    unsafe fn walk(o: Operands<'_>, s: Span, sh: *mut u32) -> Option<(Tile, [f32; CELLS])> {
        let block = thread::blockIdx_x() as usize;
        let tile = block / s.row_tiles;
        if tile >= o.n_tiles[0] as usize {
            return None;
        }
        let tid = thread::threadIdx_x() as usize;
        let (lane, warp) = (tid & 31, tid >> 5);
        let (start, len) = tile_parts(o.tiles[2 * tile + 1]);
        let t = Tile {
            expert: o.tiles[2 * tile] as usize,
            start: start as usize,
            len: len as usize,
            first_row: block % s.row_tiles * TILE_ROWS,
        };
        let row_bytes = s.lines * LINE_BYTES;
        let base = (t.expert * s.rows + t.first_row) * row_bytes;
        let act_row = |c: usize| {
            if c < t.len {
                o.cols[t.start + c] as usize / s.slot_div
            } else {
                usize::MAX
            }
        };
        let mut c = Copies {
            a_row: [usize::MAX; A_COPIES],
            w_row: [0; W_COPIES],
            s_row: act_row(tid),
        };
        for j in 0..A_COPIES {
            thread::__unroll_config::<0>();
            c.a_row[j] = act_row(32 * j + tid / 8);
        }
        for j in 0..W_COPIES {
            thread::__unroll_config::<0>();
            c.w_row[j] = base + (tid + THREADS as usize * j) / W_CHUNKS * row_bytes;
        }
        let mut pad = [0usize; 4];
        for r in 0..4 {
            thread::__unroll_config::<0>();
            let row = (warp & 3) * WARP_ROWS + 8 * r + (lane >> 2);
            pad[r] = ((base + row * row_bytes) / 4) & 3;
        }
        let live = t
            .len
            .saturating_sub((warp >> 2) * WARP_SLOTS)
            .div_ceil(16)
            .min(2);
        let mut acc = [0.0f32; CELLS];
        // SAFETY: stage 0 is read after the first barrier below; line 0 exists.
        unsafe { copy_line(sh, tid, &c, 0, o, s) };
        let mut stage = 0;
        let mut line = 0;
        while line < s.lines {
            // SAFETY: completes this thread's copies of this line.
            unsafe { cp_async_wait_group(0) };
            // Publishes this line's stage and ends the reads of the last
            // one's, which the next copies fill.
            thread::sync_threads();
            if line + 1 < s.lines {
                // SAFETY: the other stage: its readers are past the barrier
                // above, and its next ones wait for the next.
                unsafe { copy_line(sh.add((stage ^ 1) * STAGE), tid, &c, line + 1, o, s) };
            }
            if live > 0 {
                // SAFETY: the published stage; `live` is one value a warp.
                unsafe { products(sh.add(stage * STAGE), tid, (line, live), pad, &mut acc) };
            }
            stage ^= 1;
            line += 1;
        }
        Some((t, acc))
    }

    /// A quad's 4 × 4 words transposed: lane `q`'s word `j` becomes lane `j`'s
    /// word `q`.
    #[inline(always)]
    fn quad_transpose(mut w: [u32; 4], q: usize) -> [u32; 4] {
        macro_rules! swap {
            ($a:literal, $b:literal, $x:literal) => {{
                let hi = q & $x != 0;
                let got = warp::shuffle_xor(if hi { w[$a] } else { w[$b] }, $x);
                if hi {
                    w[$a] = got;
                } else {
                    w[$b] = got;
                }
            }};
        }
        swap!(0, 2, 2);
        swap!(1, 3, 2);
        swap!(0, 1, 1);
        swap!(2, 3, 1);
        w
    }

    /// [`super::BulkKernels::enqueue_expert_up`]'s launch.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            lines >= 1,
            top_k >= 1,
            row_tiles >= 1,
            rows == row_tiles * 128,
            n_tiles.len() >= 2,
            cols.len() >= slots,
            4 * oq.len() >= slots * rows,
            128 * oe.len() >= slots * rows
        )
    )]
    pub fn bulk_expert_up(
        w: &[u32],
        aq: &[u32],
        ae: &[u32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        rows: u32,
        lines: u32,
        slots: u32,
        top_k: u32,
        row_tiles: u32,
        fault: FaultSink,
        mut oq: DisjointSlice<u32>,
        mut oe: DisjointSlice<u32>,
    ) {
        static mut SH: SharedArray<u32, { 2 * STAGE }, 16> = SharedArray::UNINIT;
        // SAFETY: this block's shared stages, accessed without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SH) };
        let _ = slots;
        let o = Operands {
            w,
            codes: aq,
            scales: ae,
            cols,
            tiles,
            n_tiles,
        };
        let s = Span {
            rows: rows as usize,
            lines: lines as usize,
            slot_div: top_k as usize,
            row_tiles: row_tiles as usize,
        };
        // SAFETY: the launch contract's threads and spans; the launcher checked
        // the stack, the forms and the route against them.
        let Some((t, acc)) = (unsafe { walk(o, s, sh) }) else {
            return;
        };
        let tid = thread::threadIdx_x() as usize;
        let (lane, warp) = (tid & 31, tid >> 5);
        let (group, quad) = (lane >> 2, lane & 3);
        // The warp's 32 weight rows are one block of the slot's row: eight
        // values a lane of the four that share a slot.
        let at = t.first_row + (warp & 3) * WARP_ROWS;
        let mut finite = true;
        for i in 0..4 {
            thread::__unroll_config::<0>();
            let (m, half) = (i / 2, i % 2);
            let col = (warp >> 2) * WARP_SLOTS + 16 * m + 8 * half + group;
            let mut v = [0.0f32; 8];
            let mut amax = 0.0f32;
            for r in 0..8 {
                thread::__unroll_config::<0>();
                // Fragment r / 2's rows 2 · quad and 2 · quad + 1.
                v[r] = clamped_relu2(acc[(m * 4 + r / 2) * 4 + 2 * half + r % 2], CLAMP_SCALE);
                amax = amax.max(v[r]);
            }
            amax = amax.max(warp::shuffle_xor_f32(amax, 1));
            amax = amax.max(warp::shuffle_xor_f32(amax, 2));
            let (exp, inv) = ue8m0_block(amax);
            let live = col < t.len;
            let mut pairs = [0u32; 4];
            for r in 0..4 {
                thread::__unroll_config::<0>();
                finite &= !live | (v[2 * r].is_finite() & v[2 * r + 1].is_finite());
                pairs[r] = u32::from(cuda_device::convert::cvt_rn_satfinite_e4m3x2_f32(
                    v[2 * r] * inv,
                    v[2 * r + 1] * inv,
                ));
            }
            // Lane q then holds bytes 8q .. 8q + 8 of the block.
            let bytes = quad_transpose(pairs, quad);
            if live {
                let slot = cols[t.start + col] as usize;
                let word = (slot * s.rows + at) / 4 + 2 * quad;
                // SAFETY: the slot's own row, inside oq (the launch contract);
                // these two words are this lane's.
                unsafe {
                    *oq.as_mut_ptr().add(word).cast::<u64>() = u64::from(bytes[0] | bytes[1] << 16)
                        | u64::from(bytes[2] | bytes[3] << 16) << 32;
                }
                if quad == 0 {
                    // SAFETY: byte at / 32 of the slot's scale row, inside oe;
                    // one lane writes it.
                    unsafe {
                        *oe.as_mut_ptr().cast::<u8>().add((slot * s.rows + at) / 32) = exp as u8;
                    }
                }
            }
        }
        if !finite {
            fault.raise(FaultSite::F32Product);
        }
    }

    /// [`super::BulkKernels::enqueue_expert_down`]'s launch.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            lines >= 1,
            row_tiles >= 1,
            rows == row_tiles * 128,
            n_tiles.len() >= 2,
            cols.len() >= slots,
            aq.len() >= slots * lines * 32,
            ae.len() >= slots * lines,
            y.len() >= slots * rows
        )
    )]
    pub fn bulk_expert_down(
        w: &[u32],
        aq: &[u32],
        ae: &[u32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        rows: u32,
        lines: u32,
        slots: u32,
        row_tiles: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut SH: SharedArray<u32, { 2 * STAGE }, 16> = SharedArray::UNINIT;
        // SAFETY: this block's shared stages, accessed without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SH) };
        let o = Operands {
            w,
            codes: aq,
            scales: ae,
            cols,
            tiles,
            n_tiles,
        };
        let s = Span {
            rows: rows as usize,
            lines: lines as usize,
            slot_div: 1,
            row_tiles: row_tiles as usize,
        };
        let tid = thread::threadIdx_x() as usize;
        let block = thread::blockIdx_x() as usize;
        if block < s.row_tiles {
            // The refused slots, at the end of the list: this row tile's NaNs.
            let refused = n_tiles[1] as usize;
            let mut i = tid;
            while i < refused * TILE_ROWS {
                let slot = cols[slots as usize - refused + i / TILE_ROWS] as usize;
                // SAFETY: a refused slot is in no tile, and this thread alone
                // owns the row; the slot is below the launch's slots.
                unsafe {
                    *y.get_unchecked_mut(slot * s.rows + block * TILE_ROWS + i % TILE_ROWS) =
                        f32::NAN;
                }
                i += THREADS as usize;
            }
        }
        // SAFETY: as `bulk_expert_up`'s.
        let Some((t, acc)) = (unsafe { walk(o, s, sh) }) else {
            return;
        };
        let (lane, warp) = (tid & 31, tid >> 5);
        let (group, quad) = (lane >> 2, lane & 3);
        let at = t.first_row + (warp & 3) * WARP_ROWS + 2 * quad;
        for i in 0..4 {
            thread::__unroll_config::<0>();
            let (m, half) = (i / 2, i % 2);
            let col = (warp >> 2) * WARP_SLOTS + 16 * m + 8 * half + group;
            if col < t.len {
                let slot = cols[t.start + col] as usize;
                for r in 0..8 {
                    thread::__unroll_config::<0>();
                    // SAFETY: the slot's own row, inside y (the launch
                    // contract); one lane owns each cell.
                    unsafe {
                        *y.get_unchecked_mut(slot * s.rows + at + 8 * (r / 2) + r % 2) =
                            acc[(m * 4 + r / 2) * 4 + 2 * half + r % 2];
                    }
                }
            }
        }
    }

    const _: () = assert!(BULK_LINE == 128);
}
