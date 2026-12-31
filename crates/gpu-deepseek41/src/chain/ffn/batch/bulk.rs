//! The routed experts of a bulk prompt pass: one layer's block over every
//! batch of the pass at once, every expert on the card.
//!
//! A batch's route writes its normed rows, picks and weights into the batch's
//! block buffers, which the next batch's route overwrites; a pass keeps them
//! here, batch after batch ([`FfnPiece::enqueue_bulk_take`]). The layer's
//! experts then run stack by stack ([`FfnPiece::enqueue_bulk_experts`]): the
//! resident stack, then each streamed segment, over the pass's rows in runs
//! of [`WIDE`] tokens — the common grouped GEMM batch
//! ([`enqueue_gemm_batch`]), whose route lists only the slots the stack's map
//! names — and each stack's weighted down rows are added into the pass's sums
//! (`ds41_ffn_card_acc_add`). A batch's rows of the sums are then its card
//! sum ([`FfnPiece::enqueue_bulk_put`]), beside the host's sum of the slots
//! the pass left there, and its shared expert runs batch-wide ([`FfnPiece::enqueue_bulk_shadow`]).
//!
//! **Bits.** A slot's down row is the GEMM's, as the default block's card
//! experts are. The sum over a token's six slots runs in stack order, slots
//! ascending inside a stack, where the default block sums its card slots and
//! its host slots apart and adds the two: the same six products in another
//! order. The shared expert's rows are the GEMM's too, whose f32 sum runs
//! over a row's blocks in ascending order where the default gemv folds partial
//! sums; a Q5_K down reads its input in q8_1 there, not in f32.

use super::*;
use bloomery_gpu::gemm::{GemmArgs, GemmInput, GemmRoute};
use bloomery_gpu::hc::HcPreScratch;
use bloomery_gpu::{DeviceBufferRaw, WindowMut};
use model::arch::deepseek41::batch::{CHUNKS_MAX, T_MAX};

/// Tokens a GEMM run of a bulk pass holds at most: six slots a token stay
/// under the grouped GEMM's slot cap.
pub const WIDE: usize = model::arch::deepseek41::batch::BULK_WIDE;

#[cuda_module]
mod bulk_kernels {
    use super::*;

    /// One stack's share of `m` tokens' expert sums, added in place: thread
    /// `i < m·n` (token `t = i / n`, value `d = i % n`) folds `acc[i] =
    /// fma(down[(6t + j)·n + d], w[6t + j], acc[i])` over the slots `j` whose
    /// place `sel[6t + j]` is below `n_card`, ascending. No other slot's row
    /// or weight is read, and a token with none keeps its sum unread.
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
            down.len() >= 6 * n * m,
            w.len() >= 6 * m,
            sel.len() >= 6 * m,
            acc.len() >= n * m
        )
    )]
    pub fn ds41_ffn_card_acc_add(
        down: &[f32],
        w: &[f32],
        sel: &[u32],
        n: u32,
        m: u32,
        n_card: u32,
        mut acc: DisjointSlice<f32>,
    ) {
        let (n, m) = (n as usize, m as usize);
        let i = thread::index_1d().get();
        if i >= n * m {
            return;
        }
        let (t, d) = (i / n, i % n);
        let mut sum = 0.0f32;
        let mut any = false;
        let mut j = 0usize;
        while j < N_USED {
            let s = t * N_USED + j;
            // SAFETY: s < 6m <= sel.len() by the launch contract.
            if unsafe { *sel.get_unchecked(s) } < n_card {
                if !any {
                    any = true;
                    // SAFETY: i < n·m <= acc.len(); thread i alone reads and
                    // writes acc[i].
                    sum = unsafe { *acc.get_unchecked_mut(i) };
                }
                // SAFETY: s < 6m <= w.len(), and d < n, so s·n + d < 6nm <=
                // down.len().
                let (x, y) = unsafe { (*down.get_unchecked(s * n + d), *w.get_unchecked(s)) };
                sum = x.mul_add(y, sum);
            }
            j += 1;
        }
        if any {
            // SAFETY: as the read's.
            unsafe { *acc.get_unchecked_mut(i) = sum };
        }
    }
}

/// Chunks of a layer whose host sums the card holds at once: the down rows
/// have a part for each slot of a token.
pub const HOST_SUMS: usize = N_USED;

/// The chunk a block's host sums come from: which of the layer's chunks with
/// rows it is, and the pass's token it starts at.
#[derive(Clone, Copy, Debug)]
pub struct HostChunk {
    pub c: usize,
    pub first: usize,
}

/// One stack of a layer's experts a bulk pass runs, resident or streamed:
/// its gate, up and down with their types in that order, each one the grouped
/// GEMM reads, the experts it holds, and the layer's map row into it (an
/// expert's place in the stack, [`HOST`] for one it does not hold).
pub struct BulkStack<'a> {
    pub gate: &'a DeviceTensor<u32>,
    pub up: &'a DeviceTensor<u32>,
    pub down: &'a DeviceTensor<u32>,
    pub types: [GgmlType; 3],
    pub experts: usize,
    /// The map row; `None` reads the row the layer's route copied, the
    /// resident stack's.
    pub map: Option<&'a DeviceBuffer<u32>>,
}

/// A run's rows as the router left them: the normed input, the ids and their
/// weights.
pub(crate) type RoutedRows<'a> = (Window<'a, f32>, Window<'a, u32>, Window<'a, f32>);

/// A bulk pass's rows and the scratch of its GEMM runs: views of the room a
/// prompt call holds, every one written before it is read.
struct PassRows {
    x: DeviceBuffer<f32>,
    ids: DeviceBuffer<u32>,
    w: DeviceBuffer<f32>,
    acc: DeviceBuffer<f32>,
    sel: DeviceBuffer<u32>,
    gemm: GemmScratch,
    /// The down rows by slot, and between two layers' runs the host's sums, a
    /// chunk of up to [`WIDE`] tokens in each of its [`HOST_SUMS`] parts
    /// ([`FfnBulk::host_sums`]).
    down: DeviceBuffer<f32>,
    /// A batch's HC_PRE as one grouped launch, and its scaled mixes.
    hc: HcPreScratch,
    mixes: DeviceBuffer<f32>,
}

/// A bulk pass's runs: what a load keeps for them, and in a prompt call the
/// pass's rows ([`FfnBulk::open`]).
pub struct FfnBulk {
    module: bulk_kernels::LoadedModule,
    /// Tokens the open call's rows hold; 0 between calls.
    rows: usize,
    n_embd: usize,
    ff: usize,
    room: Option<PassRows>,
    routes: RouteSet,
    /// The shared expert's one-expert table with the tokens it was last
    /// filled for.
    dense: GemmRoute,
    dense_n: usize,
}

impl FfnBulk {
    /// The route tables of runs of [`WIDE`] tokens through experts of `ff`,
    /// over stacks of the expert counts `counts`, for passes of up to `rows`
    /// tokens of `n_embd`. Load-time only.
    pub fn new(
        gpu: &Gpu,
        rows: usize,
        [n_embd, ff]: [usize; 2],
        counts: impl IntoIterator<Item = usize>,
    ) -> Result<FfnBulk, GpuError> {
        let (ctx, stream) = (gpu.context(), gpu.stream());
        // SAFETY: this crate owns the embedded device bundle produced for the
        // module above; the launcher checks its launch contract.
        let module = unsafe { bloomery_gpu::shared_module!(bulk_kernels, ctx)? };
        Ok(FfnBulk {
            module,
            rows: 0,
            n_embd,
            ff,
            room: None,
            routes: RouteSet::new(stream, WIDE.min(rows) * N_USED, counts)?,
            dense: GemmRoute::new(stream, T_MAX, 1)?,
            dense_n: 0,
        })
    }

    /// Cut the rows of a pass of up to `rows` tokens, at most the load's, and
    /// its runs' scratch from `room`, the call's until [`FfnBulk::close`].
    pub fn open(
        &mut self,
        stream: &CudaStream,
        room: &mut Rooms,
        rows: usize,
    ) -> Result<(), GpuError> {
        let n = self.n_embd;
        let wide = WIDE.min(rows);
        let slots = wide * N_USED;
        self.room = Some(PassRows {
            x: room.take(rows * n)?,
            ids: room.take(rows * N_USED)?,
            w: room.take(rows * N_USED)?,
            acc: room.take(rows * n)?,
            sel: room.take(slots)?,
            gemm: GemmScratch::cut(room, (wide, n, self.ff))?,
            down: room.take(slots * n)?,
            hc: HcPreScratch::cut(room, stream, HC_STREAMS * n, CHUNKS_MAX)?,
            mixes: room.take(HC_MIX * T_MAX)?,
        });
        self.rows = rows;
        Ok(())
    }

    /// Let go of the rows. The room's next user follows every launch over
    /// them.
    pub fn close(&mut self) {
        self.room = None;
        self.rows = 0;
    }

    fn held(&self) -> Result<&PassRows, GpuError> {
        self.room.as_ref().ok_or(NO_ROOM)
    }

    /// Device bytes the load keeps for the runs.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.routes.bytes() + self.dense.bytes()
    }

    /// The normed rows, picks and weights of `n` tokens from token `at`.
    pub fn routed(&self, at: usize, n: usize) -> Result<RoutedRows<'_>, GpuError> {
        self.check(at, n)?;
        let (r, k) = (self.held()?, self.n_embd);
        Ok((
            span(WHAT, &r.x, at * k, n * k)?,
            span(WHAT, &r.ids, at * N_USED, n * N_USED)?,
            span(WHAT, &r.w, at * N_USED, n * N_USED)?,
        ))
    }

    /// Windows over the parts of the down rows a layer's host sums go to:
    /// chunk `c`'s into part `c % HOST_SUMS`, its first token's row first.
    ///
    /// # Safety
    /// The windows are gone before the rows are ([`FfnBulk::close`]), and a write through one runs
    /// on the card behind the layer's last stack
    /// ([`FfnPiece::enqueue_bulk_experts`]) and the last put
    /// ([`FfnPiece::enqueue_bulk_put`]) of the chunk whose part it takes, and
    /// before its own chunk's first put and the next layer's stacks.
    pub unsafe fn host_sums(&self, gpu: &Gpu) -> Result<Vec<WindowMut<'static, f32>>, GpuError> {
        let down = &self.held()?.down;
        let part = down.len() / HOST_SUMS;
        let at = |c: usize| down.cu_deviceptr() + (c * part * size_of::<f32>()) as u64;
        Ok((0..HOST_SUMS)
            // SAFETY: part `c` lies inside the down rows; the rest is the
            // caller's contract.
            .map(|c| unsafe { WindowMut::from_raw(at(c), part, gpu.context()) })
            .collect())
    }

    /// Whether the pass's rows hold `n` tokens from token `at`.
    fn check(&self, at: usize, n: usize) -> Result<(), GpuError> {
        if n > 0 && at + n <= self.rows {
            return Ok(());
        }
        Err(GpuError::Shape {
            what: "FfnBulk",
            detail: format!("{n} tokens from {at} of a pass of at most {}", self.rows),
        })
    }
}

const NO_ROOM: GpuError = GpuError::State {
    what: "FfnBulk",
    missing: "the pass's rows (FfnBulk::open)",
};

impl FfnPiece {
    /// The experts layer `layer`'s resident stacks hold, by the slot map the
    /// piece was made with.
    pub fn bulk_resident(&self, layer: usize) -> Result<usize, GpuError> {
        Ok(self.cfg[self.layer_index(layer, WHAT)?].n_card)
    }

    /// Token `t0`'s run of `u - at` normed rows, picks and weights of the
    /// batch block `at .. u` that the last route wrote, kept in the pass's
    /// rows. Three copies. Asynchronous, allocation-free.
    pub fn enqueue_bulk_take(
        &self,
        gpu: &Gpu,
        b: &FfnBatch,
        k: &mut FfnBulk,
        [at, u]: [usize; 2],
        t0: usize,
    ) -> Result<(), GpuError> {
        let (stream, n, t) = (gpu.stream(), self.n_embd, u.saturating_sub(at));
        k.check(t0, t)?;
        let r = k.room.as_mut().ok_or(NO_ROOM)?;
        let x = span(WHAT, &b.x, at * n, t * n)?;
        let ids = span(WHAT, &b.ids, at * N_USED, t * N_USED)?;
        let w = span(WHAT, &b.weights, at * N_USED, t * N_USED)?;
        // SAFETY: the copies read the block's rows behind the route that
        // wrote them and write the pass's, which only this stream's launches
        // read, all in stream order.
        unsafe {
            dtod(stream, &mut r.x, t0 * n, &x, t * n)?;
            dtod(stream, &mut r.ids, t0 * N_USED, &ids, t * N_USED)?;
            dtod(stream, &mut r.w, t0 * N_USED, &w, t * N_USED)
        }
    }

    /// Zero the sums of the pass's first `rows` tokens. Asynchronous.
    pub fn enqueue_bulk_begin(
        &self,
        gpu: &Gpu,
        k: &mut FfnBulk,
        rows: usize,
    ) -> Result<(), GpuError> {
        k.check(0, rows)?;
        let r = k.room.as_mut().ok_or(NO_ROOM)?;
        let mut acc = span_mut(WHAT, &mut r.acc, 0, rows * self.n_embd)?;
        Ok(acc.zero_raw(gpu.stream())?)
    }

    /// Layer `layer`'s stack `s` over the pass's first `rows` tokens, its
    /// slots' weighted down rows added into the sums, in runs of [`WIDE`]
    /// tokens. Asynchronous, allocation-free.
    pub fn enqueue_bulk_experts(
        &mut self,
        gpu: &Gpu,
        b: &FfnBatch,
        k: &mut FfnBulk,
        layer: usize,
        s: &BulkStack<'_>,
        rows: usize,
    ) -> Result<(), GpuError> {
        let what = "ds41_ffn_card_acc_add";
        k.check(0, rows)?;
        let i = self.layer_index(layer, WHAT)?;
        let limit = self.cfg[i].limit;
        let (stream, n, ff) = (gpu.stream(), self.n_embd, self.ff);
        let map = s.map.unwrap_or(&b.map_row);
        let [gty, uty, dty] = s.types.map(GemmWeight::from_ggml);
        let (gate_up_ty, dty) = ([gty?, uty?], dty?);
        let sink = gpu.layer_sink(layer)?;
        let FfnBulk {
            module,
            room,
            routes,
            ..
        } = k;
        let r = room.as_mut().ok_or(NO_ROOM)?;
        let route = routes.of_mut("FfnPiece::enqueue_bulk_experts", layer, s.experts)?;
        for at in (0..rows).step_by(WIDE) {
            let t = (rows - at).min(WIDE);
            let slots = t * N_USED;
            let x = span(WHAT, &r.x, at * n, t * n)?;
            let ids = span(WHAT, &r.ids, at * N_USED, slots)?;
            let w = span(WHAT, &r.w, at * N_USED, slots)?;
            let places = Places {
                ids: &ids,
                n: slots,
                map,
                row_off: 0,
                n_expert: self.n_expert,
            };
            b.kernels
                .enqueue_places(stream, &places, sink, &mut r.sel)?;
            gpu.enqueue_quantize_gemm(&x, t, &mut r.gemm.act_x, sink)?;
            enqueue_gemm_batch(
                (&b.kernels.gemm, &b.kernels.g32),
                stream,
                &ids,
                map,
                GateUp::Grouped(gate_up_ty, [s.gate, s.up], &r.gemm.act_x),
                DownW::Grouped(
                    dty,
                    s.down,
                    Act::SwigluClamp { limit },
                    &mut r.gemm.act_down,
                    &mut r.down,
                ),
                (t, s.experts),
                (N_USED, ff, n),
                sink,
                (&mut r.gemm.g, &mut r.gemm.u),
                (&r.sel, &mut *route),
            )?;
            let mut acc = span_mut(WHAT, &mut r.acc, at * n, t * n)?;
            let grid = launch_u32(what, "grid", (t * n).div_ceil(THREADS as usize))?;
            let prep =
                module.prepare_ds41_ffn_card_acc_add(LaunchConfig1D::new(grid, THREADS, 0))?;
            module.ds41_ffn_card_acc_add(
                stream,
                &prep,
                &r.down,
                &w,
                &r.sel,
                launch_u32(what, "n", n)?,
                launch_u32(what, "m", t)?,
                launch_u32(what, "n_card", s.experts)?,
                &mut acc,
            )?;
        }
        Ok(())
    }

    /// The shadow of the batch block `io` whose rows are the pass's from
    /// token `t0`, a launch a step where the default shadow launches each
    /// chunk ([`FfnPiece::enqueue_batch_shadow_chunks`]): HC_PRE in token
    /// groups, the same bits, and the shared expert on the one-expert GEMM
    /// over the pass's normed rows — the quantizer, the gate and up, the
    /// clamped SwiGLU's q8_1 form and the down — into the block's shared
    /// outputs. The entries it enqueued, or 0 with nothing enqueued where the
    /// layer's shared expert is no K-quant or an importance collector reads
    /// the chunks' launches: the caller runs the default shadow then.
    /// Asynchronous, allocation-free.
    pub fn enqueue_bulk_shadow(
        &mut self,
        gpu: &Gpu,
        bl: &BatchLayer<'_>,
        b: &mut FfnBatch,
        k: &mut FfnBulk,
        io: &BlockIo<'_>,
        t0: usize,
    ) -> Result<u64, GpuError> {
        let (layer, lw) = (bl.layer, &bl.lw);
        let (i, at, u) = self.batch_block(layer, b, io)?;
        let (stream, n, ff, t) = (gpu.stream(), self.n_embd, self.ff, u - at);
        k.check(t0, t)?;
        let kquant = |w: &DevWeight| match w {
            DevWeight::KQuant { ty, .. } => GemmWeight::from_ggml(*ty).ok(),
            _ => None,
        };
        let (
            Some(gty),
            Some(uty),
            Some((dty, down)),
            DevWeight::KQuant { w: gate, .. },
            DevWeight::KQuant { w: up, .. },
            None,
        ) = (
            kquant(lw.sh_gate),
            kquant(lw.sh_up),
            lw.sh_down.grouped(),
            lw.sh_gate,
            lw.sh_up,
            bloomery_gpu::imatrix::collector(),
        )
        else {
            return Ok(0);
        };
        let limit = self.cfg[i].limit_shared;
        let fault = gpu.layer_sink(layer)?;
        let mut entries = 0;
        {
            let streams = span(WHAT, io.streams, at * HC_STREAMS * n, t * HC_STREAMS * n)?;
            let pre = HcFnArgs {
                params: &lw.hc,
                x: &streams,
                tokens: t,
                rms_eps: self.rms_eps,
                fault,
            };
            let set = hc_set_mut(&mut b.hc, io.set)?;
            let mut hc = span_mut(WHAT, set, at * HC_MIX, t * HC_MIX)?;
            let r = k.room.as_mut().ok_or(NO_ROOM)?;
            self.hc.enqueue_pre_fn_groups(
                stream,
                &pre,
                io.chunks[0].len(),
                &mut r.hc,
                &mut r.mixes,
                &mut hc,
            )?;
            entries += 1;
        }
        let gemm = &b.kernels.gemm;
        if k.dense_n != t {
            k.dense_n = 0;
            gemm.enqueue_route_dense(stream, t, &mut k.dense, fault)?;
            k.dense_n = t;
            entries += 1;
        }
        let FfnBulk { room, dense, .. } = k;
        let r = room.as_mut().ok_or(NO_ROOM)?;
        let x = span(WHAT, &r.x, t0 * n, t * n)?;
        gpu.enqueue_quantize_gemm(&x, t, &mut r.gemm.act_x, fault)?;
        for (ty, w, y) in [(gty, gate, &mut r.gemm.g), (uty, up, &mut r.gemm.u)] {
            gemm.enqueue_gemm(
                stream,
                GemmArgs {
                    ty,
                    w,
                    rows_per_expert: ff,
                    act: &r.gemm.act_x,
                    route: dense,
                    input: GemmInput::Shared { top_k: 1 },
                    y,
                },
            )?;
        }
        gemm.enqueue_swiglu_act_quant(
            stream,
            &r.gemm.g,
            &r.gemm.u,
            Act::SwigluClamp { limit },
            t,
            &mut r.gemm.act_down,
            fault,
        )?;
        let mut shexp = span_mut(WHAT, &mut b.shexp, at * n, t * n)?;
        gemm.enqueue_gemm(
            stream,
            GemmArgs {
                ty: dty,
                w: down,
                rows_per_expert: n,
                act: &r.gemm.act_down,
                route: dense,
                input: GemmInput::PerSlot,
                y: &mut shexp,
            },
        )?;
        // The quantizer, the gate, the up, the SwiGLU and the down.
        Ok(entries + 5)
    }

    /// Token `t0`'s run of the pass's normed rows back into the batch block
    /// `at .. u`, which the block's shadow reads beside its own norm.
    /// Asynchronous, allocation-free.
    pub fn enqueue_bulk_rows(
        &self,
        gpu: &Gpu,
        b: &mut FfnBatch,
        k: &FfnBulk,
        [at, u]: [usize; 2],
        t0: usize,
    ) -> Result<(), GpuError> {
        let (n, t) = (self.n_embd, u.saturating_sub(at));
        k.check(t0, t)?;
        let x = span(WHAT, &k.held()?.x, t0 * n, t * n)?;
        // SAFETY: as `enqueue_bulk_take`'s, the other way.
        unsafe { dtod(gpu.stream(), &mut b.x, at * n, &x, t * n) }
    }

    /// Token `t0`'s run of the pass's sums as the card sum of the batch block
    /// `at .. u`, and beside it for the block's join the host's: zeros, or
    /// with `host` the rows of the layer's chunk `c` whose first token it is
    /// ([`FfnBulk::host_sums`]). Asynchronous, allocation-free.
    pub fn enqueue_bulk_put(
        &self,
        gpu: &Gpu,
        b: &mut FfnBatch,
        k: &FfnBulk,
        [at, u]: [usize; 2],
        (t0, host): (usize, Option<HostChunk>),
    ) -> Result<(), GpuError> {
        let (stream, n, t) = (gpu.stream(), self.n_embd, u.saturating_sub(at));
        k.check(t0, t)?;
        let r = k.held()?;
        let acc = span(WHAT, &r.acc, t0 * n, t * n)?;
        // SAFETY: as `enqueue_bulk_take`'s, the other way.
        unsafe { dtod(stream, &mut b.acc, at * n, &acc, t * n)? };
        let Some(HostChunk { c, first }) = host else {
            let mut hsum = span_mut(WHAT, &mut b.hsum, at * n, t * n)?;
            return Ok(hsum.zero_raw(stream)?);
        };
        let part = r.down.len() / HOST_SUMS;
        let from = t0
            .checked_sub(first)
            .map(|rows| rows * n)
            .filter(|at| at + t * n <= part)
            .ok_or(GpuError::State {
                what: WHAT,
                missing: "a block inside its chunk",
            })?;
        let sums = span(WHAT, &r.down, c % HOST_SUMS * part + from, t * n)?;
        // SAFETY: as above.
        unsafe { dtod(stream, &mut b.hsum, at * n, &sums, t * n) }
    }
}
