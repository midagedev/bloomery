//! Q3_K routed experts over slots selected on the device, all `n_slots` of them
//! in one launch:
//! - `q3k_down_sel`, the down projection, a column a slot: slot `s` dots the
//!   rows of expert `sel[s]` with activation column `s`, the shape of
//!   `q4k_gemv_sel` and `q6k_gemv_sel`.
//! - `q3k_gate_up_sel`, the gate and up in one launch: slot `s` dots the rows
//!   of expert `sel[s]` of both stacks with column `s / slots_per_col` and
//!   stores the activation rule over each pair, the shape of `q6k_gate_up_sel`.
//!
//! [`crate::Gpu::enqueue_gemv_q3k_sel`] is a gate's or an up's alone, whose
//! slots share one column and which applies no rule.
//!
//! The per-row body of both is `cores::q3k_row_dot_1col`, `q3k_gemv`'s
//! one-column walk, so a slot's dots are bit-identical to `q3k_gemv` run over
//! that expert's rows against that column alone. Rows are addressed by byte
//! offset in the stack's word stream, so any super-block count serves, odd ones
//! included (a row of an odd count is 2 mod 4 bytes and every other row starts
//! there).

use crate::cores::q3k_row_dot_1col;
use crate::fault::{FaultSink, FaultSite};
use crate::hybrid::HOST;
use crate::kquant::sel::{check_down_slots, gate_up_stream_dims};
use crate::kquant::{GateUpAct, SelDown, act};
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, warp};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Bytes of one Q3_K super-block of 256 values (ggml's `block_q3_K`).
const SB_BYTES: usize = 110;

#[cuda_module]
mod q3k_sel_kernels {
    use super::*;

    /// Q3_K gemv over expert slots selected on the device: one warp per output
    /// row, eight rows per 256-thread block; thread row `n = slot ·
    /// rows_per_expert + r` stores `y[n]` from weight row `sel[slot] ·
    /// rows_per_expert + r` (`110 · n_sb` bytes at byte `row · 110 · n_sb` of
    /// the stack) against q8_1 column `slot` in the q3 permutation. An id `>=
    /// n_experts` returns the slot's warps before their first weight load
    /// (warp-uniform), leaving that slot of `y` untouched; one that is not
    /// [`HOST`] (a slot the host tier serves, skipped by contract) raises
    /// [`FaultSite::ExpertId`] on `fault` first.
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
            4 * w.len() >= n_experts * rows_per_expert * 110 * n_sb,
            q.len() >= n_slots * 64 * iters,
            d8.len() >= n_slots * 2 * n_sb,
            sel.len() >= n_slots,
            y.len() >= n_slots * rows_per_expert
        )
    )]
    pub fn q3k_down_sel(
        w: &[u32],
        q: &[u64],
        d8: &[f32],
        sel: &[u32],
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        n_sb: u32,
        iters: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        let slot = row / rows_per_expert as usize;
        // SAFETY: slot < n_slots <= sel.len() by the launch contract; the
        // load is warp-uniform (all 32 lanes share `row`, hence `slot`).
        let id = unsafe { *sel.get_unchecked(slot) };
        let lane = warp::lane_id() as usize;
        if id >= n_experts {
            if id != HOST && lane == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            return;
        }
        let row_abs = id as usize * rows_per_expert as usize + row % rows_per_expert as usize;
        // The core's contract: row_abs < n_experts · rows_per_expert is a row
        // of `w` and column `slot` < n_slots is in `q` and `d8`, both by the
        // launch contract; the host passes iters = ceil(n_sb / 2); the returns
        // above are warp-uniform, so all 32 lanes are here.
        let f = q3k_row_dot_1col(w, q, d8, n_sb as usize, iters, row_abs, slot, lane);
        let s0 = warp::reduce_sum_f32(f);
        if lane == 0 {
            // SAFETY: row < n_slots·rows_per_expert <= y.len() by the launch
            // contract; only lane 0 of the warp writes y[row].
            unsafe {
                *y.get_unchecked_mut(row) = s0;
            }
        }
    }

    /// Q3_K gate·up over expert slots selected on the device: one warp per
    /// output row, eight rows per 256-thread block; thread row `n = slot ·
    /// rows_per_expert + r` stores `h[n]`, the activation rule `act` over the
    /// dots of weight row `sel[slot] · rows_per_expert + r` of the gate and of
    /// the up stack (`110 · n_sb` bytes at byte `row · 110 · n_sb` of each)
    /// against q8_1 column `slot / slots_per_col` in the q3 permutation. Each
    /// dot is `q3k_down_sel`'s row walk, so the sums are the down launch's of
    /// the same column bit for bit. An id `>= n_experts` returns the slot's
    /// warps before their first weight load (warp-uniform); one that is not
    /// [`HOST`] (a slot the host tier serves, skipped by contract) raises
    /// [`FaultSite::ExpertId`] on `fault` first and writes NaN into its rows,
    /// as the common leg's other gate·up entries. `m_cols` only bounds the
    /// activation in the launch contract.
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
            4 * wg.len() >= n_experts * rows_per_expert * 110 * n_sb,
            4 * wu.len() >= n_experts * rows_per_expert * 110 * n_sb,
            slots_per_col >= 1,
            n_slots <= m_cols * slots_per_col,
            q.len() >= m_cols * 64 * iters,
            d8.len() >= m_cols * 2 * n_sb,
            sel.len() >= n_slots,
            h.len() >= n_slots * rows_per_expert
        )
    )]
    pub fn q3k_gate_up_sel(
        wg: &[u32],
        wu: &[u32],
        q: &[u64],
        d8: &[f32],
        sel: &[u32],
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        m_cols: u32,
        slots_per_col: u32,
        n_sb: u32,
        iters: u32,
        act: u32,
        limit: f32,
        fault: FaultSink,
        mut h: DisjointSlice<f32>,
    ) {
        let _ = m_cols;
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        let slot = row / rows_per_expert as usize;
        // SAFETY: slot < n_slots <= sel.len() by the launch contract; the
        // load is warp-uniform (all 32 lanes share `row`, hence `slot`).
        let id = unsafe { *sel.get_unchecked(slot) };
        let lane = warp::lane_id() as usize;
        if id >= n_experts {
            if id != HOST && lane == 0 {
                fault.raise(FaultSite::ExpertId);
                // SAFETY: row < n_slots·rows_per_expert <= h.len() by the
                // launch contract; only lane 0 of the warp writes h[row].
                unsafe { *h.get_unchecked_mut(row) = f32::NAN };
            }
            return;
        }
        let row_abs = id as usize * rows_per_expert as usize + row % rows_per_expert as usize;
        let col = slot / slots_per_col as usize;
        let n_sb = n_sb as usize;
        // The core's contract, for both stacks: row_abs < n_experts ·
        // rows_per_expert is a row of each and col < m_cols a column of `q` and
        // `d8` (slot < n_slots <= m_cols · slots_per_col), by the launch
        // contract; the host passes iters = ceil(n_sb / 2); the returns above
        // are warp-uniform, so all 32 lanes are here.
        let fg = q3k_row_dot_1col(wg, q, d8, n_sb, iters, row_abs, col, lane);
        let fu = q3k_row_dot_1col(wu, q, d8, n_sb, iters, row_abs, col, lane);
        let g = warp::reduce_sum_f32(fg);
        let u = warp::reduce_sum_f32(fu);
        if lane == 0 {
            // SAFETY: row < n_slots·rows_per_expert <= h.len() by the launch
            // contract; only lane 0 of the warp writes h[row].
            unsafe {
                *h.get_unchecked_mut(row) = act::apply_checked(act, limit, g, u, fault);
            }
        }
    }
}

/// The loaded Q3_K expert-select module. Owns no stream: each enqueue takes the
/// engine stream.
pub struct Q3kSelKernels {
    module: q3k_sel_kernels::LoadedModule,
}

impl Q3kSelKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Q3kSelKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(q3k_sel_kernels, ctx)? };
        Ok(Q3kSelKernels { module })
    }

    /// Enqueue the device-indirect MoE down projection for a Q3_K expert
    /// stack (`q3k_down_sel`): slot `s` writes `y[s·rows_per_expert ..][..
    /// rows_per_expert]` as expert `sel[s]`'s rows against `a.act` column `s`.
    /// `a.w` is the whole stack as its byte stream in u32 words (`w.rows()`
    /// rows, a positive multiple of `rows_per_expert`, row `r` at byte `r · 110
    /// · n_sb`, the tail zero-padded). An id `>= n_experts` leaves its slot of
    /// `y` untouched, and one that is not [`HOST`] raises
    /// [`FaultSite::ExpertId`] on `fault`. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_down(
        &self,
        stream: &CudaStream,
        a: &SelDown<'_>,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "enqueue_down_q3k";
        let (n_sb, rpe, rows) = (a.act.n_sb(), a.rows_per_expert, a.w.rows());
        if rpe == 0 || rows == 0 || !rows.is_multiple_of(rpe) {
            return Err(GpuError::shape(
                what,
                format!("w.rows() {rows} must be a positive multiple of rows_per_expert {rpe}"),
            ));
        }
        // The widest reach is the scales window of the last row's last
        // super-block: its fourth word holds the super-block's `d`, the
        // stream's last bytes, so the stream's own words suffice.
        let need = (rows * SB_BYTES * n_sb).div_ceil(4);
        if a.w.buf().len() < need {
            return Err(GpuError::shape(
                what,
                format!(
                    "{rows} rows of {SB_BYTES}*{n_sb} bytes need {need} words, got {}",
                    a.w.buf().len()
                ),
            ));
        }
        let slot_rows = check_down_slots(what, a.n_slots, rpe, a.act.m(), a.sel.len(), y.len())?;
        let grid = launch_u32(what, "grid", slot_rows.div_ceil(8))?;
        let prep = self
            .module
            .prepare_q3k_down_sel(LaunchConfig1D::new(grid, 256, 0))?;
        self.module.q3k_down_sel(
            stream,
            &prep,
            a.w.buf(),
            &a.act.q3,
            &a.act.d8,
            a.sel,
            launch_u32(what, "n_experts", rows / rpe)?,
            launch_u32(what, "rows_per_expert", rpe)?,
            launch_u32(what, "n_slots", a.n_slots)?,
            launch_u32(what, "n_sb", n_sb)?,
            launch_u32(what, "iters", n_sb.div_ceil(2))?,
            fault,
            y,
        )?;
        Ok(())
    }

    /// Enqueue the device-indirect MoE gate·up for Q3_K expert stacks
    /// (`q3k_gate_up_sel`): slot `s` writes `h[s·rows_per_expert ..][..
    /// rows_per_expert]`, `a.rule` over expert `sel[s]`'s rows of the gate and
    /// up stacks against `a.act` column `s / slots_per_col`. The stacks are the
    /// byte streams [`Self::enqueue_down`] reads, both of one shape; `a.act`
    /// holds at least `ceil(n_slots / slots_per_col)` columns. An id `>=
    /// n_experts` writes nothing, and one that is not [`HOST`] raises
    /// [`FaultSite::ExpertId`] on `fault` and writes NaN into its rows.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_gate_up(
        &self,
        stream: &CudaStream,
        a: &GateUpAct<'_>,
        fault: FaultSink,
        h: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "enqueue_gate_up_q3k";
        let d = gate_up_stream_dims(what, SB_BYTES, a, h.len())?;
        let prep = self
            .module
            .prepare_q3k_gate_up_sel(LaunchConfig1D::new(d.grid, 256, 0))?;
        self.module.q3k_gate_up_sel(
            stream,
            &prep,
            a.wg.buf(),
            a.wu.buf(),
            &a.act.q3,
            &a.act.d8,
            a.sel,
            d.n_experts,
            d.rows_per_expert,
            d.n_slots,
            d.m_cols,
            d.slots_per_col,
            d.n_sb,
            launch_u32(what, "iters", a.act.n_sb().div_ceil(2))?,
            d.act,
            d.limit,
            fault,
            h,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gpu;
    use crate::card_leg::tests::{stack_bytes, words_of};
    use crate::fault::Fault;
    use crate::kquant::Act;
    use crate::q4k_sel::QuantSel;
    use crate::tensor::{DeviceTensor, Q8Act};
    use gguf::quant::GgmlType;
    use qdot::{card_q3k_dot_row, card_q8_1};

    /// Experts of the stack, and rows of one.
    const EXPERTS: usize = 4;
    const RPE: usize = 40;
    /// The slots' places: every expert, two of them twice, and two slots the
    /// host serves.
    const SEL: [u32; 9] = [2, 0, HOST, 3, 3, 1, 0, HOST, 2];
    /// What a slot the launch leaves alone still holds.
    const SENT: f32 = 1.0e30;

    /// Slot `s`'s input value `j`: another column for each slot.
    fn value(s: usize, j: usize) -> f32 {
        ((s * 7919 + j * 104_729 + 13) % 4001) as f32 / 1000.0 - 2.0
    }

    /// Every card slot's rows are the CPU's product of the same blocks bit for bit: the file's
    /// row bytes (`stack_bytes`, random codes and block scales) dotted by `card_q3k_dot_row`, the
    /// host's walk of the card's arithmetic, with `card_q8_1` of that slot's own column. Over rows
    /// of eight super-blocks (GLM-5.4's expert width) and of five, an odd count whose every other
    /// row starts between two words. A host slot keeps its sentinel and raises nothing; a slot
    /// naming no expert raises `ExpertId` and keeps its sentinel. Mutants: the sub-block scale of
    /// one field dropped from the row core's chain, column 0 read for every slot, the raise of the
    /// id guard dropped.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_down_is_the_cpus_product_of_each_slots_own_column() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let kern = Q3kSelKernels::load(gpu.context()).expect("the q3k module");
        let slots = SEL.len();
        let mut failures = Vec::new();
        for k in [2048usize, 1280] {
            let rows = EXPERTS * RPE;
            let bytes = stack_bytes(GgmlType::Q3_K, rows, k, 0x5133_6b00 + k as u64);
            let words = words_of(&bytes, rows);
            let w =
                DeviceTensor::upload(stream, &words, rows, words.len() / rows).expect("the stack");
            let x: Vec<Vec<f32>> = (0..slots)
                .map(|s| (0..k).map(|j| value(s, j)).collect())
                .collect();
            let h = DeviceBuffer::from_host(stream, &x.concat()).expect("the inputs");
            let sel = DeviceBuffer::from_host(stream, &SEL).expect("the places");
            let mut act = Q8Act::with_slots(stream, slots, k).expect("the columns");
            let sink = gpu.layer_sink(0).expect("a sink");
            let q = QuantSel {
                x: &h,
                cols: 0..slots,
                sel: &sel,
                n_card: EXPERTS,
            };
            gpu.q4k_sel()
                .enqueue_quantize_sel(stream, &q, sink, &mut act)
                .expect("the quantizer");
            let run = |sel: &DeviceBuffer<u32>| {
                let mut y =
                    DeviceBuffer::from_host(stream, &vec![SENT; slots * RPE]).expect("the rows");
                let a = SelDown {
                    w: &w,
                    act: &act,
                    sel,
                    n_slots: slots,
                    rows_per_expert: RPE,
                };
                kern.enqueue_down(stream, &a, sink, &mut y)
                    .expect("the down");
                let y = y.to_host_vec(stream).expect("the rows");
                (y, gpu.take_fault().expect("the fault word"))
            };
            let (y, fault) = run(&sel);
            assert_eq!(fault, None, "k {k}");
            let row_bytes = bytes.len() / rows;
            for (s, &place) in SEL.iter().enumerate() {
                let got = &y[s * RPE..(s + 1) * RPE];
                if place == HOST {
                    assert!(got.iter().all(|v| *v == SENT), "k {k}: host slot {s}");
                    continue;
                }
                let col = card_q8_1(&x[s]);
                let bad: Vec<_> = (0..RPE)
                    .filter_map(|r| {
                        let at = (place as usize * RPE + r) * row_bytes;
                        let want = card_q3k_dot_row(&bytes[at..at + row_bytes], &col)
                            .expect("the CPU's dot");
                        assert!(
                            want.is_finite() && want != 0.0,
                            "k {k}: a row that says nothing"
                        );
                        (got[r].to_bits() != want.to_bits()).then_some((r, got[r], want))
                    })
                    .collect();
                if let Some((r, got, want)) = bad.first() {
                    failures.push(format!(
                        "k {k}, slot {s} (expert {place}): {} of {RPE} rows part from the CPU's; \
                         first row {r}: {got:e}, the CPU's {want:e}",
                        bad.len()
                    ));
                }
            }
            let mut stray = SEL;
            stray[1] = EXPERTS as u32 + 3;
            let (y, fault) = run(&DeviceBuffer::from_host(stream, &stray).expect("the places"));
            assert_eq!(fault, Some(Fault::at(0, FaultSite::ExpertId)), "k {k}");
            assert!(
                y[RPE..2 * RPE].iter().all(|v| *v == SENT),
                "k {k}: the stray slot"
            );
        }
        assert!(failures.is_empty(), "\n{}", failures.join("\n"));
    }

    /// Slots of one token in the gate·up test: three tokens of [`SEL`]'s nine.
    const SPC: usize = 3;

    /// Every card slot's rows are the activation rule over the CPU's gate and up dots of the same
    /// blocks bit for bit: the two stacks' rows (`stack_bytes`, other bytes each) dotted by
    /// `card_q3k_dot_row` with `card_q8_1` of the slot's token's column, then `act::apply` under
    /// `SwigluClamp`, which rounds alike on both sides. Over rows of ten super-blocks (Qwen3.8's
    /// hidden width), of eight (Qwen4's) and of five, an odd count. A host slot keeps its sentinel
    /// and raises nothing; a slot naming no expert raises `ExpertId` and holds NaN. Mutants: the
    /// gate and up stacks swapped, column `slot` read for column `slot / slots_per_col`, the id
    /// guard's NaN dropped.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_gate_up_is_the_rule_over_the_cpus_dots() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let kern = Q3kSelKernels::load(gpu.context()).expect("the q3k module");
        let (slots, rows) = (SEL.len(), EXPERTS * RPE);
        let m = slots / SPC;
        let rule = Act::SwigluClamp { limit: 0.0 };
        let (code, limit) = rule.code("the gate·up test").expect("a rule");
        let mut failures = Vec::new();
        for k in [2560usize, 2048, 1280] {
            let [gate, up] = [0x5133_6b10u64, 0x5133_6b20]
                .map(|seed| stack_bytes(GgmlType::Q3_K, rows, k, seed + k as u64));
            let load = |bytes: &[u8]| {
                let words = words_of(bytes, rows);
                DeviceTensor::upload(stream, &words, rows, words.len() / rows).expect("a stack")
            };
            let (wg, wu) = (load(&gate), load(&up));
            let x: Vec<Vec<f32>> = (0..m)
                .map(|t| (0..k).map(|j| value(t, j)).collect())
                .collect();
            let xd = DeviceBuffer::from_host(stream, &x.concat()).expect("the inputs");
            let mut act = Q8Act::with_k(stream, m, k).expect("the columns");
            gpu.enqueue_quantize_q8_1_cols(&xd, &mut act, m, 0)
                .expect("the quantizer");
            let run = |sel: &[u32]| {
                let sel = DeviceBuffer::from_host(stream, sel).expect("the places");
                let mut h =
                    DeviceBuffer::from_host(stream, &vec![SENT; slots * RPE]).expect("the rows");
                let a = GateUpAct {
                    wg: &wg,
                    wu: &wu,
                    act: &act,
                    sel: &sel,
                    n_slots: slots,
                    rows_per_expert: RPE,
                    slots_per_col: SPC,
                    rule,
                };
                kern.enqueue_gate_up(stream, &a, gpu.layer_sink(0).expect("a sink"), &mut h)
                    .expect("the gate and up");
                let h = h.to_host_vec(stream).expect("the rows");
                (h, gpu.take_fault().expect("the fault word"))
            };
            let (h, fault) = run(&SEL);
            assert_eq!(fault, None, "k {k}");
            let cols: Vec<_> = x.iter().map(|x| card_q8_1(x)).collect();
            let row_bytes = gate.len() / rows;
            for (s, &place) in SEL.iter().enumerate() {
                let got = &h[s * RPE..(s + 1) * RPE];
                if place == HOST {
                    assert!(got.iter().all(|v| *v == SENT), "k {k}: host slot {s}");
                    continue;
                }
                let bad: Vec<_> = (0..RPE)
                    .filter_map(|r| {
                        let at = (place as usize * RPE + r) * row_bytes;
                        let [g, u] = [&gate, &up].map(|w| {
                            card_q3k_dot_row(&w[at..at + row_bytes], &cols[s / SPC])
                                .expect("the CPU's dot")
                        });
                        let want = act::apply(code, limit, g, u);
                        (got[r].to_bits() != want.to_bits()).then_some((r, got[r], want))
                    })
                    .collect();
                if let Some((r, got, want)) = bad.first() {
                    failures.push(format!(
                        "k {k}, slot {s} (expert {place}): {} of {RPE} rows part from the CPU's; \
                         first row {r}: {got:e}, the CPU's {want:e}",
                        bad.len()
                    ));
                }
            }
            let mut stray = SEL;
            stray[1] = EXPERTS as u32 + 3;
            let (h, fault) = run(&stray);
            assert_eq!(fault, Some(Fault::at(0, FaultSite::ExpertId)), "k {k}");
            assert!(
                h[RPE..2 * RPE].iter().all(|v| v.is_nan()),
                "k {k}: the stray slot"
            );
        }
        assert!(failures.is_empty(), "\n{}", failures.join("\n"));
    }
}
