//! The card's gate·up `_sel` over raw i-quant blocks where a layer's gate and up are of two types:
//! `iq_sel.rs`'s gate·up body with a decoder a stack, one entry a pair of types
//! ([`kernels::gate_up_pair`], which published mixes hold; a gate and an up of one type run
//! `quant_sel.rs`'s entries). A row of `h` is the rule over the two dots the types' own `_sel`
//! entries compute, as there: what the entry says of its slots, ids and faults is the same.
//!
//! The module is its own, so a program that loads no such layer loads none of it.

use crate::GpuError;
use crate::fault::FaultSink;
use crate::iq::{IQ2XXS_TAB_WORDS, Iq2XxsTab};
use crate::iq_sel::{
    Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, IqGateUp, RawSb, gate_up_sel_body, raw_gate_up_launch,
};
use crate::quant_sel::{ROWS_PER_BLOCK, THREADS};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;
use gguf::quant::GgmlType;
use model::placement::kernels::{self, GateUpPair};
use std::sync::Arc;

// The entries' launch contracts spell each stack's super-block bytes as literals.
const _: () = assert!(Iq2Xxs::BB == 66 && Iq2S::BB == 82 && Iq2Xs::BB == 74);
const _: () = assert!(Iq1M::BB == 56 && Iq1S::BB == 50);

#[allow(
    dead_code,
    reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
)]
#[cuda_module]
mod gate_up_pairs {
    use super::*;

    /// An IQ2_XXS gate and an IQ1_M up (module doc). `m_cols` only bounds the activation in the launch
    /// contract.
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
            4 * wg.len() >= n_experts * rows_per_expert * 66 * n_sb,
            4 * wu.len() >= n_experts * rows_per_expert * 56 * n_sb,
            slots_per_col >= 1,
            n_slots <= m_cols * slots_per_col,
            q.len() >= m_cols * 256 * n_grp,
            d8.len() >= m_cols * 2 * n_sb,
            sel.len() >= n_slots,
            h.len() >= n_slots * rows_per_expert
        )
    )]
    pub fn iq2_xxs_iq1_m_gate_up_sel(
        wg: &[u32],
        wu: &[u32],
        q: &[u32],
        d8: &[f32],
        sel: &[u32],
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        m_cols: u32,
        slots_per_col: u32,
        n_sb: u32,
        n_grp: u32,
        act: u32,
        limit: f32,
        fault: FaultSink,
        mut h: DisjointSlice<f32>,
    ) {
        static mut TAB: SharedArray<u32, IQ2XXS_TAB_WORDS> = SharedArray::UNINIT;
        // SAFETY: TAB is this block's alone; every thread of the 256-thread block fills it here,
        // before any return.
        let tab = unsafe { Iq2XxsTab::fill(SharedArray::as_raw_mut_ptr(&raw mut TAB)) };
        let _ = m_cols;
        let t = thread::index_1d().get() % THREADS as usize;
        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        // The launch contract is the body's; the host passes n_grp = ceil(n_sb / 4) and one of
        // Act::code's codes; the return above is warp-uniform and keeps row in range.
        gate_up_sel_body::<Iq2Xxs, Iq1M>(
            wg,
            wu,
            q,
            d8,
            sel,
            n_experts,
            rows_per_expert,
            slots_per_col,
            n_sb,
            n_grp,
            act,
            limit,
            fault,
            row,
            &mut h,
            (tab, ()),
        );
    }

    /// An IQ2_S gate and an IQ2_XS up (module doc). `m_cols` only bounds the activation in the launch
    /// contract.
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
            4 * wg.len() >= n_experts * rows_per_expert * 82 * n_sb,
            4 * wu.len() >= n_experts * rows_per_expert * 74 * n_sb,
            slots_per_col >= 1,
            n_slots <= m_cols * slots_per_col,
            q.len() >= m_cols * 256 * n_grp,
            d8.len() >= m_cols * 2 * n_sb,
            sel.len() >= n_slots,
            h.len() >= n_slots * rows_per_expert
        )
    )]
    pub fn iq2_s_iq2_xs_gate_up_sel(
        wg: &[u32],
        wu: &[u32],
        q: &[u32],
        d8: &[f32],
        sel: &[u32],
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        m_cols: u32,
        slots_per_col: u32,
        n_sb: u32,
        n_grp: u32,
        act: u32,
        limit: f32,
        fault: FaultSink,
        mut h: DisjointSlice<f32>,
    ) {
        let _ = m_cols;
        let t = thread::index_1d().get() % THREADS as usize;
        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        // The launch contract is the body's; the host passes n_grp = ceil(n_sb / 4) and one of
        // Act::code's codes; the return above is warp-uniform and keeps row in range.
        gate_up_sel_body::<Iq2S, Iq2Xs>(
            wg,
            wu,
            q,
            d8,
            sel,
            n_experts,
            rows_per_expert,
            slots_per_col,
            n_sb,
            n_grp,
            act,
            limit,
            fault,
            row,
            &mut h,
            ((), ()),
        );
    }

    /// An IQ1_M gate and an IQ1_S up (module doc). `m_cols` only bounds the activation in the launch
    /// contract.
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
            4 * wg.len() >= n_experts * rows_per_expert * 56 * n_sb,
            4 * wu.len() >= n_experts * rows_per_expert * 50 * n_sb,
            slots_per_col >= 1,
            n_slots <= m_cols * slots_per_col,
            q.len() >= m_cols * 256 * n_grp,
            d8.len() >= m_cols * 2 * n_sb,
            sel.len() >= n_slots,
            h.len() >= n_slots * rows_per_expert
        )
    )]
    pub fn iq1_m_iq1_s_gate_up_sel(
        wg: &[u32],
        wu: &[u32],
        q: &[u32],
        d8: &[f32],
        sel: &[u32],
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        m_cols: u32,
        slots_per_col: u32,
        n_sb: u32,
        n_grp: u32,
        act: u32,
        limit: f32,
        fault: FaultSink,
        mut h: DisjointSlice<f32>,
    ) {
        let _ = m_cols;
        let t = thread::index_1d().get() % THREADS as usize;
        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        // The launch contract is the body's; the host passes n_grp = ceil(n_sb / 4) and one of
        // Act::code's codes; the return above is warp-uniform and keeps row in range.
        gate_up_sel_body::<Iq1M, Iq1S>(
            wg,
            wu,
            q,
            d8,
            sel,
            n_experts,
            rows_per_expert,
            slots_per_col,
            n_sb,
            n_grp,
            act,
            limit,
            fault,
            row,
            &mut h,
            ((), ()),
        );
    }
}

/// The pairs' launchers.
pub struct GateUpPairKernels {
    module: gate_up_pairs::LoadedModule,
    /// The fault word of the `Gpu` that owns the context, kept alive for the launches' sinks.
    _fault: Arc<DeviceBuffer<u32>>,
}

impl GateUpPairKernels {
    /// Load the module into `ctx`, whose launches raise into `word`
    /// ([`Gpu::fault_word`](crate::Gpu::fault_word)). Load-time only.
    pub fn load(
        ctx: &Arc<CudaContext>,
        word: &Arc<DeviceBuffer<u32>>,
    ) -> Result<GateUpPairKernels, GpuError> {
        let fault = crate::module_fault_word(ctx, word, "GateUpPairKernels::load")?;
        // SAFETY: this package owns gate_up_pairs' embedded bundle; its launchers check their
        // launch contracts.
        let module = unsafe { crate::shared_module!(gate_up_pairs, ctx)? };
        Ok(GateUpPairKernels {
            module,
            _fault: fault,
        })
    }

    /// [`QuantSelKernels::enqueue_gate_up`](crate::quant_sel::QuantSelKernels::enqueue_gate_up) for
    /// a gate of `a.ty` and an up of `up`, with that call's refusals and one more: a pair no entry
    /// reads. Asynchronous, allocation-free, capturable.
    pub fn enqueue_gate_up(
        &self,
        stream: &CudaStream,
        (a, up): (&IqGateUp<'_>, GgmlType),
        fault: FaultSink,
        h: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "GateUpPairKernels::enqueue_gate_up";
        let Some(pair) = kernels::gate_up_pair(a.ty, up) else {
            return Err(GpuError::shape(
                what,
                format!(
                    "no gate·up entry reads a gate of {} and an up of {up}",
                    a.ty
                ),
            ));
        };
        let stacks = match pair {
            GateUpPair::Iq2xxsIq1m => [("IQ2_XXS", Iq2Xxs::BB), ("IQ1_M", Iq1M::BB)],
            GateUpPair::Iq2sIq2xs => [("IQ2_S", Iq2S::BB), ("IQ2_XS", Iq2Xs::BB)],
            GateUpPair::Iq1mIq1s => [("IQ1_M", Iq1M::BB), ("IQ1_S", Iq1S::BB)],
        };
        let (l, grid) = raw_gate_up_launch(what, stacks, a, h.len())?;
        let cfg = LaunchConfig1D::new(grid, THREADS, 0);
        macro_rules! launch {
            ($prepare:ident, $entry:ident) => {{
                let prep = self.module.$prepare(cfg)?;
                self.module.$entry(
                    stream,
                    &prep,
                    l.wg,
                    l.wu,
                    l.q,
                    l.d8,
                    l.sel,
                    l.n_experts,
                    l.rows_per_expert,
                    l.n_slots,
                    l.m_cols,
                    l.slots_per_col,
                    l.n_sb,
                    l.n_grp,
                    l.act,
                    l.limit,
                    fault,
                    h,
                )?
            }};
        }
        match pair {
            GateUpPair::Iq2xxsIq1m => {
                launch!(prepare_iq2_xxs_iq1_m_gate_up_sel, iq2_xxs_iq1_m_gate_up_sel);
            }
            GateUpPair::Iq2sIq2xs => {
                launch!(prepare_iq2_s_iq2_xs_gate_up_sel, iq2_s_iq2_xs_gate_up_sel);
            }
            GateUpPair::Iq1mIq1s => {
                launch!(prepare_iq1_m_iq1_s_gate_up_sel, iq1_m_iq1_s_gate_up_sel);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card_leg::tests::{stack_bytes, words_of};
    use crate::fault::{FaultSite, LAYER_NONE};
    use crate::hybrid::HOST;
    use crate::kquant::{Act, SelDown};
    use crate::quant_sel::QuantSelKernels;
    use crate::{DeviceTensor, Gpu, Q8Act};

    const PAIRS: [(GgmlType, GgmlType); 3] = [
        (GgmlType::IQ2_XXS, GgmlType::IQ1_M),
        (GgmlType::IQ2_S, GgmlType::IQ2_XS),
        (GgmlType::IQ1_M, GgmlType::IQ1_S),
    ];
    /// The row width: a full group of four super-blocks and one of two.
    const N: usize = 1536;
    const FF: usize = 40;
    const EXPERTS: usize = 5;
    const SPC: usize = 4;
    const SEL: [u32; 3 * SPC] = [0, 4, HOST, 2, 3, 3, 1, 0, HOST, 2, 4, 1];
    /// What a slot the launch leaves alone still holds.
    const SENT: f32 = 1.0e30;

    fn stack(gpu: &Gpu, ty: GgmlType, seed: u64) -> DeviceTensor<u32> {
        let rows = EXPERTS * FF;
        let words = words_of(&stack_bytes(ty, rows, N, seed), rows);
        DeviceTensor::upload(gpu.stream(), &words, rows, words.len() / rows).expect("a stack")
    }

    /// Token `t`'s activation row.
    fn row(t: usize) -> impl Iterator<Item = f32> {
        (0..N).map(move |i| ((i * 37 + t * 101) % 211) as f32 / 97.0 - 1.0)
    }

    /// Each pair's `h` is the rule over the dots the two types' own `_sel` entries write for the same
    /// slots, within the device's fused multiply-adds of the host's transcription; a slot the card
    /// does not serve keeps its sentinel, and an id past the stack's experts raises
    /// [`FaultSite::ExpertId`] and writes NaN into its rows alone. The stacks turned round, a pair
    /// with no entry and an up of other rows are refused before the launch. Mutants: the up's
    /// super-blocks stepped by the gate's bytes; the two decoders exchanged.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_pair_is_its_two_dots_and_the_rule() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let pairs = GateUpPairKernels::load(gpu.context(), gpu.fault_word()).expect("the pairs");
        let one = QuantSelKernels::load(gpu.context(), gpu.fault_word()).expect("the module");
        let (code, limit) = Act::SiluMul.code("test").expect("the rule's code");
        let upload = |v: &[f32]| DeviceBuffer::from_host(stream, v).expect("a buffer");
        let tokens = SEL.len() / SPC;
        let normed = upload(&(0..tokens).flat_map(row).collect::<Vec<_>>());
        let by_slot = upload(
            &(0..SEL.len())
                .flat_map(|s| row(s / SPC))
                .collect::<Vec<_>>(),
        );
        let mut act = Q8Act::with_tier_cols(stream, tokens, N).expect("a column a token");
        let mut act_s = Q8Act::with_slots(stream, SEL.len(), N).expect("a column a slot");
        gpu.enqueue_quantize_q8_1_cols(&normed, &mut act, tokens, 0)
            .expect("q8_1");
        gpu.enqueue_quantize_q8_1_cols(&by_slot, &mut act_s, SEL.len(), 0)
            .expect("q8_1 a slot");
        let sel = DeviceBuffer::from_host(stream, &SEL).expect("the places");
        for (i, (gate, up)) in PAIRS.into_iter().enumerate() {
            let case = format!("{gate}/{up}");
            let (wg, wu) = (
                stack(&gpu, gate, 0x9e37 + i as u64),
                stack(&gpu, up, 0x7f4a_7c15 + i as u64),
            );
            let run = |ty, wg, wu, sel: &DeviceBuffer<u32>, n_slots| {
                let a = IqGateUp {
                    ty,
                    wg,
                    wu,
                    act: &act,
                    sel,
                    n_slots,
                    rows_per_expert: FF,
                    slots_per_col: SPC,
                    rule: Act::SiluMul,
                };
                let up = if ty == gate { up } else { gate };
                let mut h = upload(&vec![SENT; n_slots * FF]);
                let sink = gpu.unlabelled_sink();
                pairs.enqueue_gate_up(stream, (&a, up), sink, &mut h)?;
                Ok::<_, GpuError>(h.to_host_vec(stream).expect("h"))
            };
            let h = run(gate, &wg, &wu, &sel, SEL.len()).unwrap_or_else(|e| panic!("{case}: {e}"));
            let dots = |ty, w| {
                let d = SelDown {
                    w,
                    act: &act_s,
                    sel: &sel,
                    n_slots: SEL.len(),
                    rows_per_expert: FF,
                };
                let mut y = upload(&vec![SENT; SEL.len() * FF]);
                one.enqueue_gemv_sel(stream, ty, &d, gpu.unlabelled_sink(), &mut y)
                    .unwrap_or_else(|e| panic!("{case}: {ty}'s dots: {e}"));
                y.to_host_vec(stream).expect("the dots")
            };
            let (g, u) = (dots(gate, &wg), dots(up, &wu));
            assert!(gpu.take_fault().expect("the word").is_none(), "{case}");
            for (r, (&h, (&g, &u))) in h.iter().zip(g.iter().zip(&u)).enumerate() {
                if SEL[r / FF] == HOST {
                    assert_eq!(h.to_bits(), SENT.to_bits(), "{case}: host row {r}");
                    continue;
                }
                let want = crate::kquant::act::apply(code, limit, g, u);
                assert!(
                    want.is_finite() && (h - want).abs() <= 2e-6 * (1.0 + want.abs()),
                    "{case}: row {r}: kernel {h}, the rule over the two dots {want}"
                );
            }

            let bad = DeviceBuffer::from_host(stream, &[EXPERTS as u32, 1]).expect("the places");
            let h = run(gate, &wg, &wu, &bad, 2).expect("the launch");
            let fault = gpu.take_fault().expect("the word");
            assert!(
                fault
                    .is_some_and(|f| f.code == FaultSite::ExpertId as u32 && f.layer == LAYER_NONE),
                "{case}: an id past the stack raises ExpertId, got {fault:?}"
            );
            assert!(h[..FF].iter().all(|v| v.is_nan()), "{case}: the bad slot");
            assert!(
                h[FF..].iter().all(|v| v.is_finite() && *v != SENT),
                "{case}: the good slot"
            );

            let e = run(up, &wu, &wg, &sel, SEL.len()).expect_err("no entry reads the pair so");
            assert!(e.to_string().contains("no gate·up entry"), "{case}: {e}");
            let e = run(gate, &wg, &wg, &sel, SEL.len()).expect_err("an up of the gate's bytes");
            assert!(
                e.to_string().contains(&up.to_string().to_uppercase()),
                "{case}: {e}"
            );
        }
    }
}
